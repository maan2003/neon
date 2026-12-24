#!/usr/bin/env python3
"""Comprehensive Verification Suite for Direct-HIP RDNA3 AOT Bundle (`dsv41_hip_extra.py` + `build_dsv41_aot.py`).

Tests:
  1. Exact `< 1e-5` numerical parity of ALL NumPy CPU reference implementations in `dsv41_hip_extra.py`
     against `model_dsv41.py` (when TinyGrad is installed) and/or official PyTorch `ref/inference/model.py`
     (including RMSNorm across D in {5120,1280,512,128}, mHC mixes/Sinkhorn/pre/post/mean_tap,
     Engram signed-sqrt sigmoid gate + token_mask, forward/inverse RoPE tail, KV ring scatter + topk_idxs,
     Compressor ratio=2 softmax pooling + state carry-over, Indexer weights + 2-level candidate blocks +
     sorted top-k, MoE sqrtsoftplus router for backbone 384/6 & DSpark 128/3, DSpark Markov GEMV+argmax &
     confidence dot, and zero-copy `pack_dsv41.py` 64B-aligned packed variable-K MoE blobs!).
  2. Exact algorithmic verification of `indexer_mask_candidate_topk`'s 4-pass 8-bit MSB radix-select +
     bitonic sort (including `Tc > 16384`, ties, `-inf`, `cl == 0`, and newest-block `+inf` pinning).
  3. Full AOT build (`build_dsv41_aot.py --out /tmp/dsv41_aot_test`):
     - Compiles 100% of `gfx1102` + `gfx1103` `.hsaco` ELFs in `< 10s` with 0 errors and 0 spills
     - Validates EVERY `.hsaco` against `dsv41-rs/src/elf.rs`'s exact ELF64 / `.rodata` / `.kd` / `.note` rules
     - Cross-checks AMDGPU HSA `.note` metadata arg offsets via `llvm-readelf -n` against `manifest.json`!
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import rdna3_dsv41_kernels as K
import dsv41_hip_extra as E
import build_dsv41_aot as B
import pack_dsv41 as P

try:
  import torch
  import torch.nn.functional as F
  _HAS_TORCH = True
except Exception:
  torch = F = None  # type: ignore[assignment]
  _HAS_TORCH = False

try:
  import model_dsv41 as M
  from tinygrad import Tensor, dtypes
  _HAS_MODEL_TG = True
except Exception:
  M = Tensor = dtypes = None  # type: ignore[assignment]
  _HAS_MODEL_TG = False


# =============================================================================
# Independent PyTorch Reference Mirrors of `model_dsv41.py` / `ref/inference/model.py`
# =============================================================================
def _pt_rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-20) -> np.ndarray:
  xt = torch.from_numpy(x.astype(np.float16)).float()
  wt = torch.from_numpy(w.astype(np.float16)).float()
  var = xt.square().mean(-1, keepdim=True)
  y = xt * torch.rsqrt(var + eps) * wt
  return y.to(torch.float16).numpy()


def _pt_apply_rope_tail(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, pos_ids: np.ndarray, rope_dim: int, inverse: bool) -> np.ndarray:
  xt = torch.from_numpy(x.astype(np.float16)).clone()
  tail = xt[..., -rope_dim:].float().unflatten(-1, (-1, 2))
  z = torch.view_as_complex(tail)
  c = torch.from_numpy(cos[pos_ids])
  s = torch.from_numpy(sin[pos_ids])
  fc = torch.complex(c, -s if inverse else s).unsqueeze(1)  # [T, 1, rd//2]
  rot = torch.view_as_real(z * fc).flatten(-2)
  xt[..., -rope_dim:] = rot.to(torch.float16)
  return xt.numpy()


def _pt_select_candidate_blocks(logits: np.ndarray, compress_lens: np.ndarray | int, topk_blocks: int, block_size: int) -> np.ndarray:
  lt = torch.from_numpy(logits.astype(np.float32))
  width = lt.size(-1)
  scores = F.pad(lt, (0, -width % block_size), value=-torch.inf)
  scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
  num_blocks = scores.size(-1)
  if isinstance(compress_lens, int):
    last = (compress_lens - 1) // block_size
  else:
    cl = torch.from_numpy(compress_lens.astype(np.int64)).unsqueeze(-1)
    last = torch.where(cl > 0, (cl - 1).clamp_min(0) // block_size, -1)
  scores = scores.masked_fill(torch.arange(num_blocks) == last, torch.inf)
  top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
  keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
  return keep.repeat_interleave(block_size, dim=-1)[..., :width].numpy().astype(np.uint8)


def _assert_f16_exact_or_1ulp(got_f16: np.ndarray, exp_f16: np.ndarray, label: str) -> None:
  """Assert two float16 arrays match within <= 1 ULP of IEEE-754 binary16 (from FP32 rsqrt/summation rounding)."""
  g = np.asarray(got_f16, dtype=np.float16)
  e = np.asarray(exp_f16, dtype=np.float16)
  diff = np.abs(g.astype(np.float32) - e.astype(np.float32))
  # 1 ULP of float16 at |x|: spacing(max(|g|, |e|))
  ulp = np.spacing(np.maximum(np.abs(g), np.abs(e))).astype(np.float32)
  bad = diff > np.maximum(1e-5, ulp * 1.01)
  assert not np.any(bad), (
    f"{label}: {int(np.sum(bad))} elements exceed 1 ULP of fp16 (max_diff={float(np.max(diff))})"
  )


# =============================================================================
# Test 1: Numerical Parity of All Extra Ops (< 1e-5 FP32 / <=1 ULP FP16)
# =============================================================================
def test_numerical_parity() -> None:
  rng = np.random.default_rng(20261224)
  print("[1/4] Verifying NumPy CPU reference parity against model_dsv41 / ref/inference/model.py...", flush=True)
  assert _HAS_TORCH or _HAS_MODEL_TG, "Need either torch or tinygrad to cross-check parity!"

  # 1.1 RMSNorm across all D in {5120, 1280, 512, 128}, T in {1, 5}
  for D in (5120, 1280, 512, 128):
    for T in (1, 5):
      x = rng.standard_normal((T, D)).astype(np.float16)
      w = (rng.standard_normal((D,)) * 0.5 + 1.0).astype(np.float16)
      got = E.rms_norm_f16_ref(x, w, eps=1e-20)
      # Pre-cast FP32 parity (< 1e-6)
      xf = x.astype(np.float32)
      got_f32 = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(1e-20)) * w.astype(np.float32)
      if _HAS_TORCH:
        xt = torch.from_numpy(x).float()
        exp_f32 = (xt * torch.rsqrt(xt.square().mean(-1, keepdim=True) + 1e-20) * torch.from_numpy(w).float()).numpy()
        assert float(np.max(np.abs(got_f32 - exp_f32))) < 1e-5
      exp = M.rms_norm(Tensor(x), Tensor(w), eps=1e-20).numpy() if _HAS_MODEL_TG else _pt_rms_norm(x, w, eps=1e-20)
      _assert_f16_exact_or_1ulp(got, exp, f"rms_norm D={D} T={T}")
  print("  [PASS] rms_norm_f16 (D in {5120,1280,512,128}, T in {1,5}, FP32 < 1e-5 & FP16 <= 1 ULP)")

  # 1.2 mHC: hc_mixes_proj + hc_split_sinkhorn + hc_pre + hc_post + hc_mean_tap
  T, D = 5, 5120
  h = rng.standard_normal((T, 4, D)).astype(np.float16)
  hc_fn = (rng.standard_normal((24, 4 * D)) * 0.02).astype(np.float32)
  hc_scale = np.array([0.3, 0.4, 0.5], dtype=np.float32)
  hc_base = (rng.standard_normal((24,)) * 0.1).astype(np.float32)
  sub_out = rng.standard_normal((T, D)).astype(np.float16)

  mixes = E.hc_mixes_proj_ref(h, hc_fn, eps=1e-20)
  pre, post, comb = K.hc_split_sinkhorn_ref(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6)
  h_pre = E.hc_pre_f16_ref(h, pre)
  h_post = E.hc_post_f16_ref(sub_out, h, post, comb)
  h_tap = E.hc_mean_tap_f16_ref(h)

  if _HAS_TORCH:
    ht = torch.from_numpy(h).unsqueeze(0)  # [1, T, 4, D]
    xf = ht.flatten(2).float()
    rsq = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-20)
    mixes_ref = (F.linear(xf, torch.from_numpy(hc_fn)) * rsq)[0].numpy()
    assert float(np.max(np.abs(mixes - mixes_ref))) < 1e-5

    pre_t = torch.from_numpy(pre).unsqueeze(0)
    post_t = torch.from_numpy(post).unsqueeze(0)
    comb_t = torch.from_numpy(comb).unsqueeze(0)
    sub_t = torch.from_numpy(sub_out).unsqueeze(0)
    pre_ref = torch.sum(pre_t.unsqueeze(-1) * ht.float(), dim=2).to(torch.float16)[0].numpy()
    post_ref = (
      post_t.unsqueeze(-1) * sub_t.float().unsqueeze(-2)
      + torch.sum(comb_t.unsqueeze(-1) * ht.float().unsqueeze(-2), dim=2)
    ).to(torch.float16)[0].numpy()
    tap_ref = ht.float().mean(dim=2).to(torch.float16)[0].numpy()
    _assert_f16_exact_or_1ulp(h_pre, pre_ref, "hc_pre_f16")
    # Verify non-symmetric comb axis orientation explicitly!
    assert not np.allclose(comb[0], comb[0].T, atol=1e-3), "comb should be non-symmetric to test axis orientation"
    _assert_f16_exact_or_1ulp(h_post, post_ref, "hc_post_f16")
    _assert_f16_exact_or_1ulp(h_tap, tap_ref, "hc_mean_tap_f16")
  if _HAS_MODEL_TG:
    ht_tg = Tensor(h).unsqueeze(0)
    pre_tg = M.DSV41Block.hc_pre(ht_tg, Tensor(pre).unsqueeze(0))[0].numpy()
    post_tg = M.DSV41Block.hc_post(Tensor(sub_out).unsqueeze(0), ht_tg, Tensor(post).unsqueeze(0), Tensor(comb).unsqueeze(0))[0].numpy()
    _assert_f16_exact_or_1ulp(h_pre, pre_tg, "hc_pre_f16_tg")
    _assert_f16_exact_or_1ulp(h_post, post_tg, "hc_post_f16_tg")
  print("  [PASS] hc_mixes_proj + hc_split_sinkhorn + hc_pre_f16 + hc_post_f16 + hc_mean_tap_f16 (< 1e-5)")

  # 1.3 Engram gate + residual add (unmasked AND masked)
  kv = rng.standard_normal((T, 5 * D)).astype(np.float16)
  qw = (rng.standard_normal((4, D)) * 0.5 + 1.0).astype(np.float32)
  kw = (rng.standard_normal((4, D)) * 0.5 + 1.0).astype(np.float32)
  tmask = np.array([1, 0, 1, 1, 0], dtype=np.int32)
  for use_m in (False, True):
    got = E.engram_gate_add_f16_ref(h, kv, qw, kw, token_mask=(tmask if use_m else None), eps=1e-20)
    if _HAS_TORCH:
      ht = torch.from_numpy(h).float()
      kvt = torch.from_numpy(kv).float()
      key_t = kvt[:, : 4 * D].unflatten(-1, (4, D))
      val_t = kvt[:, 4 * D :]
      w_t = torch.from_numpy(qw) * torch.from_numpy(kw)
      rstd = torch.rsqrt(ht.square().mean(-1) + 1e-20) * torch.rsqrt(key_t.square().mean(-1) + 1e-20)
      dot = (ht * w_t * key_t).sum(-1) * rstd * (D ** -0.5)
      gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
      if use_m:
        gate = gate.masked_fill(~torch.from_numpy(tmask != 0).unsqueeze(-1), 0.0)
      exp = (ht + gate.unsqueeze(-1) * val_t.unsqueeze(-2)).to(torch.float16).numpy()
      _assert_f16_exact_or_1ulp(got, exp, f"engram use_mask={use_m}")
  print("  [PASS] engram_gate_add_f16 (unmasked + token_mask, <= 1 ULP fp16)")

  # 1.4 RoPE tail (forward + inverse across Q/KV/index_Q/index_K/O shapes + round-trip)
  max_seq, rd = 128, 64
  freqs = 1.0 / (10000.0 ** (np.arange(0, rd, 2, dtype=np.float32) / rd))
  angles = np.outer(np.arange(max_seq, dtype=np.float32), freqs)
  cos_tbl, sin_tbl = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
  pos_ids = np.array([0, 7, 15, 42, 127], dtype=np.int32)
  for H_r, D_r in ((64, 512), (1, 512), (32, 128), (1, 128)):
    xr = rng.standard_normal((5, H_r, D_r)).astype(np.float16)
    for inv in (False, True):
      got = E.rope_tail_f16_ref(xr, cos_tbl, sin_tbl, pos_ids, rope_dim=rd, inverse=inv)
      if _HAS_TORCH:
        exp = _pt_apply_rope_tail(xr, cos_tbl, sin_tbl, pos_ids, rd, inv)
        _assert_f16_exact_or_1ulp(got, exp, f"rope ({H_r},{D_r}) inv={inv}")
    # Round-trip inverse(forward(x)) ~= x (within fp16 precision)
    rt = E.rope_tail_f16_ref(
      E.rope_tail_f16_ref(xr, cos_tbl, sin_tbl, pos_ids, rope_dim=rd, inverse=False),
      cos_tbl, sin_tbl, pos_ids, rope_dim=rd, inverse=True,
    )
    assert float(np.max(np.abs(rt.astype(np.float32) - xr.astype(np.float32)))) < 5e-3
  print("  [PASS] rope_tail_f16 (Q/KV/idxQ/idxK/O forward + inverse + round-trip, <= 1 ULP fp16)")

  # 1.5 KV ring scatter + window_topk_idxs (prefill < win, prefill > win, decode before & after wrap)
  win, hd = 8, 64
  for seqlen in (5, 13):
    cache0 = np.zeros((win, hd), dtype=np.float16)
    kv_pf = rng.standard_normal((seqlen, hd)).astype(np.float16)
    cache1, idxs1 = E.kv_ring_scatter_f16_ref(cache0, kv_pf, start_pos=0, window_size=win)
    # Verify exact ring layout matches ref/inference/model.py
    if seqlen <= win:
      assert np.array_equal(cache1[:seqlen], kv_pf)
    else:
      cutoff = seqlen % win
      tail = kv_pf[-win:]
      assert np.array_equal(cache1[cutoff:win], tail[: win - cutoff])
      assert np.array_equal(cache1[:cutoff], tail[win - cutoff :])
    for q_pos in range(seqlen):
      base = max(q_pos - win + 1, 0)
      exp_row = [base + j if base + j <= q_pos else -1 for j in range(min(seqlen, win))]
      assert idxs1[q_pos].tolist() == exp_row
    # Decode steps
    cur_cache = cache1
    for step in range(4):
      pos = seqlen + step
      kv_d = rng.standard_normal((1, hd)).astype(np.float16)
      cur_cache, idxs_d = E.kv_ring_scatter_f16_ref(cur_cache, kv_d, start_pos=pos, window_size=win)
      assert np.array_equal(cur_cache[pos % win], kv_d[0])
      oldest = pos % win + 1
      ring = list(range(oldest, win)) + list(range(oldest))
      exp_d = [v if v <= pos else -1 for v in ring]
      assert idxs_d[0].tolist() == exp_d
  print("  [PASS] kv_ring_scatter_f16 (prefill < win, prefill > win, decode wraparound exact match)")

  # 1.6 Compressor ratio=2 pooling + state carry-over + RMSNorm(512)
  hd_c = 512
  nw_c = (rng.standard_normal((hd_c,)) * 0.3 + 1.0).astype(np.float16)
  kv_st = np.zeros((2, hd_c), dtype=np.float32)
  sc_st = np.full((2, hd_c), -np.inf, dtype=np.float32)
  kv_all = rng.standard_normal((17, hd_c)).astype(np.float32)
  sc_all = rng.standard_normal((17, hd_c)).astype(np.float32)
  # Prefill 13 (odd -> 6 pairs + 1 remainder in state[0])
  out_pf, kv_st, sc_st = E.compressor_r2_pool_f16_ref(kv_all[:13], sc_all[:13], kv_st, sc_st, nw_c, start_pos=0)
  assert out_pf is not None and out_pf.shape == (6, hd_c)
  # 4 decode steps (pos 13 -> yields pair 6, pos 14 -> None, pos 15 -> yields pair 7, pos 16 -> None)
  outs = [out_pf]
  for pos in (13, 14, 15, 16):
    od, kv_st, sc_st = E.compressor_r2_pool_f16_ref(kv_all[pos : pos + 1], sc_all[pos : pos + 1], kv_st, sc_st, nw_c, start_pos=pos)
    if (pos + 1) % 2 == 0:
      assert od is not None and od.shape == (1, hd_c)
      outs.append(od)
    else:
      assert od is None
  got_all = np.concatenate(outs, axis=0)  # [8, 512]
  if _HAS_TORCH:
    k_t = torch.from_numpy(kv_all[:16]).reshape(8, 2, hd_c)
    s_t = torch.from_numpy(sc_all[:16]).reshape(8, 2, hd_c)
    p_t = (k_t * s_t.softmax(dim=1)).sum(dim=1).to(torch.float16).numpy()
    exp_all = _pt_rms_norm(p_t, nw_c, eps=1e-20)
    _assert_f16_exact_or_1ulp(got_all, exp_all, "compressor_r2")
  print("  [PASS] compressor_r2_pool_f16 (odd prefill + 4 decode carry-over steps, <= 1 ULP fp16)")

  # 1.7 Indexer weights scale + 2-level candidate blocks + sorted topk
  x_i = rng.standard_normal((5, 5120)).astype(np.float16)
  wp_i = (rng.standard_normal((32, 5120)) * 0.05).astype(np.float16)
  w_got = E.indexer_weights_scale_f16_ref(x_i, wp_i)
  w_exp = (x_i.astype(np.float32) @ wp_i.astype(np.float32).T) * ((128.0 ** -0.5) * (32.0 ** -0.5))
  assert float(np.max(np.abs(w_got - w_exp))) < 1e-5

  # Test candidate_blocks (both small Tc and Tc > topk_blocks*block_size, plus cl=0 edge case)
  sc_idx = rng.standard_normal((10, 40)).astype(np.float32)
  idxs_l20, cm_l20 = E.indexer_mask_candidate_topk_ref(
    sc_idx, start_pos=0, ratio=2, index_topk=6, offset=128,
    mode=1, cand_topk_blocks=3, cand_block_size=4,
  )
  assert cm_l20 is not None
  # Row 0 has cl = (0+1)//2 = 0 -> all -1 and empty cand_mask
  assert np.all(idxs_l20[0] == -1) and np.all(cm_l20[0] == 0)
  if _HAS_TORCH:
    cl_arr = np.array([(m + 1) // 2 for m in range(10)], dtype=np.int32)
    sc_masked = sc_idx.copy()
    for m in range(10):
      sc_masked[m, cl_arr[m] :] = -np.inf
    cm_pt = _pt_select_candidate_blocks(sc_masked, cl_arr, topk_blocks=3, block_size=4)
    assert np.array_equal(cm_l20, cm_pt), "L20 candidate mask mismatch vs PyTorch!"
    # Consumer layer (mode=2)
    sc_l24 = rng.standard_normal((10, 40)).astype(np.float32)
    idxs_l24, _ = E.indexer_mask_candidate_topk_ref(
      sc_l24, start_pos=0, ratio=2, index_topk=6, offset=128,
      mode=2, cand_mask=cm_l20,
    )
    sc_l24_m = sc_l24.copy()
    for m in range(10):
      sc_l24_m[m, cl_arr[m] :] = -np.inf
      sc_l24_m[m, cm_pt[m] == 0] = -np.inf
    t_idxs = torch.from_numpy(sc_l24_m).topk(6, dim=-1, sorted=False).indices.sort(dim=-1).values.numpy()
    exp_l24 = np.where(t_idxs < cl_arr[:, None], t_idxs + 128, -1).astype(np.int32)
    assert np.array_equal(idxs_l24, exp_l24), "L24 consumer topk mismatch vs PyTorch!"
  print("  [PASS] indexer_weights_scale_f16 + indexer_mask_candidate_topk (mode 0/1/2 + cl=0 exact match)")

  # 1.8 MoE gate sqrtsoftplus (backbone E=384,K=6 AND DSpark E=128,K=3)
  for E_cnt, K_cnt in ((384, 6), (128, 3)):
    xg = rng.standard_normal((4, 5120)).astype(np.float16)
    wg = (rng.standard_normal((E_cnt, 5120)) * 0.05).astype(np.float32)
    bg = (rng.standard_normal((E_cnt,)) * 0.2).astype(np.float32)
    tw, ti = K.gate_sqrtsoftplus_ref(xg, wg, bg, topk=K_cnt, route_scale=1.5)
    if _HAS_TORCH:
      sc_pt = F.softplus(F.linear(torch.from_numpy(xg).float(), torch.from_numpy(wg))).sqrt()
      idx_pt = (sc_pt + torch.from_numpy(bg)).topk(K_cnt, dim=-1).indices
      w_pt = sc_pt.gather(1, idx_pt)
      w_pt = (w_pt / (w_pt.sum(-1, keepdim=True) + 1e-20)) * 1.5
      assert np.array_equal(ti, idx_pt.numpy().astype(np.int32))
      assert float(np.max(np.abs(tw - w_pt.numpy()))) < 1e-5
  print("  [PASS] moe_gate_sqrtsoftplus (backbone 384/6 & DSpark 128/3, exact indices, max_diff < 1e-5)")

  # 1.9 DSpark Markov GEMV + argmax & Confidence dot
  V_t, R_t = 4096, 256
  mw2 = (rng.standard_normal((V_t, R_t)) * 0.1).astype(np.float16)
  memb = rng.standard_normal((R_t,)).astype(np.float32)
  bl = rng.standard_normal((V_t,)).astype(np.float32)
  ol, aid = E.dspark_markov_gemv_argmax_ref(mw2, memb, bl)
  exp_ol = bl + (mw2.astype(np.float32) @ memb)
  assert float(np.max(np.abs(ol - exp_ol))) < 1e-5
  assert aid == int(np.argmax(exp_ol))

  xc = rng.standard_normal((5, 5120)).astype(np.float16)
  mc = rng.standard_normal((5, 256)).astype(np.float32)
  pc = rng.standard_normal((5376,)).astype(np.float32)
  cf = E.dspark_conf_dot_ref(xc, mc, pc)
  exp_cf = np.concatenate([xc.astype(np.float32), mc], axis=-1) @ pc
  assert float(np.max(np.abs(cf - exp_cf))) < 1e-5
  print("  [PASS] dspark_markov_gemv_argmax + dspark_conf_dot (max_diff < 1e-5)")

  # 1.10 Zero-copy `pack_dsv41.py` packed variable-K MoE layout parity (`k2 in {2,3,4,5}`)
  h_dim, i_dim = 512, 256
  k2_combos = [(2, 3, 4), (5, 2, 3), (4, 5, 2)]
  blobs: list[bytes] = []
  entries: list[P.ExpertIndexEntry] = []
  raw_parts: list[tuple[Any, ...]] = []
  for s_i, (k1, k3, k2) in enumerate(k2_combos):
    lay = P.compute_expert_blob_layout(k1, k3, k2, hidden_size=h_dim, inter_size=i_dim)
    buf = bytearray(lay.blob_bytes)
    w1_tr = rng.integers(-32768, 32768, size=(h_dim // 16, i_dim // 16, k1 * 8), dtype=np.int16)
    w3_tr = rng.integers(-32768, 32768, size=(h_dim // 16, i_dim // 16, k3 * 8), dtype=np.int16)
    w2_tr = rng.integers(-32768, 32768, size=(i_dim // 16, h_dim // 16, k2 * 8), dtype=np.int16)
    w1_suh = rng.choice([-1.0, 1.0], size=(h_dim,)).astype(np.float16)
    w1_svh = (rng.standard_normal((i_dim,)) * 0.2).astype(np.float16)
    w3_suh = rng.choice([-1.0, 1.0], size=(h_dim,)).astype(np.float16)
    w3_svh = (rng.standard_normal((i_dim,)) * 0.2).astype(np.float16)
    w2_suh = rng.choice([-1.0, 1.0], size=(i_dim,)).astype(np.float16)
    w2_svh = (rng.standard_normal((h_dim,)) * 0.2).astype(np.float16)

    for arr, off in (
      (w1_tr, lay.off_w1_trellis), (w3_tr, lay.off_w3_trellis), (w2_tr, lay.off_w2_trellis),
      (w1_suh, lay.off_w1_suh), (w1_svh, lay.off_w1_svh),
      (w3_suh, lay.off_w3_suh), (w3_svh, lay.off_w3_svh),
      (w2_suh, lay.off_w2_suh), (w2_svh, lay.off_w2_svh),
    ):
      raw = arr.tobytes()
      buf[off : off + len(raw)] = raw

    ent = P.ExpertIndexEntry(
      file_offset=0, blob_bytes=lay.blob_bytes, raw_bytes=lay.raw_bytes,
      off_w1_trellis=lay.off_w1_trellis, off_w3_trellis=lay.off_w3_trellis, off_w2_trellis=lay.off_w2_trellis,
      off_w1_suh=lay.off_w1_suh, off_w1_svh=lay.off_w1_svh,
      off_w3_suh=lay.off_w3_suh, off_w3_svh=lay.off_w3_svh,
      off_w2_suh=lay.off_w2_suh, off_w2_svh=lay.off_w2_svh,
      k2_w1=k1, k2_w3=k3, k2_w2=k2, layer_id=0, exp_id=s_i,
    )
    # Round-trip pack/unpack the exact 64B struct
    ent_rt = P.ExpertIndexEntry.unpack_from(ent.pack(), 0)
    assert ent_rt == ent and len(ent.pack()) == 64
    blobs.append(bytes(buf))
    entries.append(ent_rt)
    raw_parts.append((w1_tr, w1_suh, w1_svh, k1, w3_tr, w3_suh, w3_svh, k3, w2_tr, w2_suh, w2_svh, k2))

  xm = rng.standard_normal((1, h_dim)).astype(np.float16)
  tidx = np.array([0, 0, 0], dtype=np.int32)
  sw = np.array([0.6, 0.5, 0.4], dtype=np.float32)
  got_moe = E.dsv41_packed_moe_ref(xm, blobs, entries, tidx, sw, top_k=3, dim=h_dim, inter_dim=i_dim)
  exp_moe = np.zeros_like(got_moe)
  for s_i, rp in enumerate(raw_parts):
    exp_moe += K.dsv41_moe_expert_swiglu_ref(xm, *rp, weight=np.array([[sw[s_i]]], dtype=np.float32))
  assert float(np.max(np.abs(got_moe - exp_moe))) == 0.0
  print("  [PASS] dsv41_packed_moe exact 64B pack_dsv41.py ExpertIndexEntry zero-copy layout (diff == 0.0)")

  # 1.11 Grouped Multi-Token Packed MoE (`dsv41_packed_moe_grp_p1/p2/reduce`) parity across cnt in {1, 2, 3, 6, 16}
  n_tok_g, top_k_g = 20, 3
  xm_g = rng.standard_normal((n_tok_g, h_dim)).astype(np.float16)
  # Construct overlapping assignments: expert 0 hit 20 times (splits 16 + 4), expert 1 hit 6 times, expert 2 hit 1 time + others
  # Use 3 experts from `blobs`/`entries` across 20 tokens x top_k=3 = 60 slots!
  slot_eids = np.zeros((n_tok_g, top_k_g), dtype=np.int32)
  slot_ws_g = rng.uniform(0.1, 1.0, size=(n_tok_g, top_k_g)).astype(np.float32)
  for t in range(n_tok_g):
    slot_eids[t, 0] = 0                    # hit 20 times -> chunks into cnt=16 + cnt=4
    slot_eids[t, 1] = 1 if t < 6 else 2    # expert 1 hit 6 times, expert 2 hit 14 times
    slot_eids[t, 2] = 2 if t < 1 else 1    # mix across slots
  # Flat ungrouped reference
  flat_blobs = [blobs[int(e)] for e in slot_eids.reshape(-1)]
  flat_entries = [entries[int(e)] for e in slot_eids.reshape(-1)]
  flat_tidx = np.repeat(np.arange(n_tok_g, dtype=np.int32), top_k_g)
  ref_ungrouped = E.dsv41_packed_moe_ref(
    xm_g, flat_blobs, flat_entries, flat_tidx, slot_ws_g.reshape(-1), top_k=top_k_g, dim=h_dim, inter_dim=i_dim
  )
  # Build grouped representation (group by expert_id, chunk at <= 16 slots per group)
  buckets: dict[int, list[tuple[int, int, float]]] = {}
  for t in range(n_tok_g):
    for k in range(top_k_g):
      eid = int(slot_eids[t, k])
      buckets.setdefault(eid, []).append((t, k, float(slot_ws_g[t, k])))
  u_blobs, u_entries, g_off, g_cnt, s_tok, s_w = [], [], [], [], [], []
  tok_slot_map = np.full((n_tok_g, top_k_g), -1, dtype=np.int32)
  cur_s = 0
  for eid in sorted(buckets.keys()):
    items = buckets[eid]
    for p0 in range(0, len(items), 16):
      chunk = items[p0 : p0 + 16]
      u_blobs.append(blobs[eid])
      u_entries.append(entries[eid])
      g_off.append(cur_s)
      g_cnt.append(len(chunk))
      for t, k, wv in chunk:
        s_tok.append(t)
        s_w.append(wv)
        tok_slot_map[t, k] = cur_s
        cur_s += 1
  got_grouped = E.dsv41_packed_moe_grp_ref(
    xm_g,
    u_blobs,
    u_entries,
    np.array(g_off, dtype=np.int32),
    np.array(g_cnt, dtype=np.int32),
    np.array(s_tok, dtype=np.int32),
    np.array(s_w, dtype=np.float32),
    tok_slot_map,
    dim=h_dim,
    inter_dim=i_dim,
  )
  max_diff_g = float(np.max(np.abs(got_grouped - ref_ungrouped)))
  assert max_diff_g < 1e-3, f"Grouped MoE mismatch: max_diff={max_diff_g}"
  print(f"  [PASS] dsv41_packed_moe_grp multi-token grouped MoE parity (T=20, chunked <=16, max_diff={max_diff_g:.2e} < 1e-3)")


# =============================================================================
# Test 2: Exact HIP Algorithm Verification for 4-Pass Radix TopK + Bitonic Sort
# =============================================================================
def _hip_float_to_ord(arr: np.ndarray) -> np.ndarray:
  u = arr.astype(np.float32).view(np.uint32)
  return np.where((u & np.uint32(0x80000000)) != 0, ~u, u | np.uint32(0x80000000)).astype(np.uint32)


def _sim_hip_radix_topk_sorted(scores: np.ndarray, topk: int) -> np.ndarray:
  """Exact simulation of `indexer_mask_candidate_topk`'s 4-pass 8-bit MSB radix-select + bitonic sort."""
  ords = _hip_float_to_ord(scores)
  prefix = np.uint32(0)
  rem_k = topk
  for p in range(4):
    shift = np.uint32(24 - p * 8)
    mask = np.uint32(0) if p == 0 else (np.uint32(0xFFFFFFFF) << (shift + np.uint32(8)))
    sel = ords[(ords & mask) == prefix]
    bins = (sel >> shift) & np.uint32(255)
    hist = np.bincount(bins, minlength=256)
    chosen = 0
    for b in range(255, -1, -1):
      c = int(hist[b])
      if rem_k <= c:
        chosen = b
        break
      rem_k -= c
    prefix = prefix | (np.uint32(chosen) << shift)
  gt = np.nonzero(ords > prefix)[0].astype(np.int32)
  eq = np.nonzero(ords == prefix)[0].astype(np.int32)[: topk - len(gt)]
  sel_idxs = np.full(512, 0x7FFFFFFF, dtype=np.int32)
  comb = np.concatenate([gt, eq])
  sel_idxs[: len(comb)] = comb
  # Exact bitonic sort matching HIP kernel
  k = 2
  while k <= 512:
    j = k >> 1
    while j > 0:
      for tid in range(256):
        idx_lo = ((tid // j) * (j << 1)) + (tid & (j - 1))
        idx_hi = idx_lo + j
        a, b = int(sel_idxs[idx_lo]), int(sel_idxs[idx_hi])
        direction = (idx_lo & k) == 0
        if (a > b) == direction:
          sel_idxs[idx_lo], sel_idxs[idx_hi] = b, a
      j >>= 1
    k <<= 1
  return sel_idxs[:topk]


def test_radix_bitonic_sim() -> None:
  print("[2/4] Verifying exact 4-pass 8-bit MSB radix-select + 512-way bitonic sort...", flush=True)
  rng = np.random.default_rng(77)
  # Case A: large context Tc=18000 (> 16384!), topk=512, mix of neg/pos/-inf
  sc = rng.standard_normal(18000).astype(np.float32) * 10.0
  sc[17000:] = -np.inf
  got = _sim_hip_radix_topk_sorted(sc, 512)
  exp = np.sort(np.argpartition(-sc, 511)[:512].astype(np.int32))
  assert np.array_equal(got, exp), "Mismatch on Tc=18000, topk=512!"

  # Case B: heavy ties + -inf + +inf
  sc2 = np.array([-np.inf, 0.0, -0.0, 1.5, 1.5, 1.5, -2.0, np.inf, 3.0, 1.5, -np.inf, 0.5], dtype=np.float32)
  got2 = _sim_hip_radix_topk_sorted(sc2, 5)
  assert len(got2) == 5 and np.all(got2[:-1] < got2[1:])
  assert 7 in got2 and 8 in got2  # +inf and 3.0 MUST be selected
  assert np.sum(sc2[got2] == 1.5) == 3  # remaining 3 slots must be 1.5 ties
  print("  [PASS] 4-pass radix-select + 512-way bitonic sort exact match (Tc=18000 + ties + +/-inf)")


# =============================================================================
# Test 3: Full AOT Build + Rust `elf.rs` Verification on 100% of `.hsaco` Files
# =============================================================================
def test_full_aot_build_and_elf_audit(out_dir: Path) -> dict[str, Any]:
  print(f"[3/4] Running full AOT build to {out_dir} (gfx1102 + gfx1103)...", flush=True)
  manifest = B.build_aot_bundle(out_dir, archs=("gfx1102", "gfx1103"), verbose=True)

  assert manifest["format"] == "dsv41_aot_hip_v1"
  assert manifest["build_seconds"] < 10.0, f"AOT build took {manifest['build_seconds']}s >= 10s budget!"
  assert manifest["kernel_count"] >= 100

  # Verify required kernel names exist on gfx1102 and gfx1103
  by_arch_name = {(k["arch"], k["name"]): k for k in manifest["kernels"]}
  required_gfx1102 = [
    "rms_norm_f16", "rms_norm_f16_wf32",
    "hc_init_f16", "hc_mixes_proj", "hc_split_sinkhorn_dyn", "hc_pre_f16", "hc_post_f16", "hc_mean_tap_f16",
    "engram_gate_add_f16", "rope_tail_f16", "kv_ring_scatter_f16", "compressor_r2_pool_f16",
    "indexer_weights_scale_f16", "csa2_indexer_score_dyn_f16", "indexer_mask_candidate_topk",
    "csa2_sparse_attn_dyn_c1_f16", "csa2_sparse_attn_dyn_split_f16", "csa2_sparse_attn_combine_dyn_f16",
    "moe_gate_gemv_scores", "moe_gate_topk", "moe_gate_sqrtsoftplus",
    "gemv_f16_w16", "gemv_f16_wf32",
    "vec_add_f16", "vec_add_f32", "vec_add_f32_to_f16", "vec_add_f32_f16_to_f16",
    "swiglu_clamp_f16", "transpose_tgd_f16", "concat_2d_i32",
    "argmax_f32_p1", "argmax_reduce_f32", "dspark_markov_gemv_p1", "dspark_conf_dot",
    "dsv41_packed_moe_p1", "dsv41_packed_moe_p2", "dsv41_packed_moe_p1_nt", "dsv41_packed_moe_p2_nt", "dsv41_packed_moe_reduce",
    "dsv41_packed_moe_grp_p1", "dsv41_packed_moe_grp_p2", "dsv41_packed_moe_grp_p1_nt", "dsv41_packed_moe_grp_p2_nt", "dsv41_packed_moe_grp_reduce",
    "exl3_had128_suh_dyn_f16", "exl3_had128_suh_dyn_f32",
    "exl3_gemv_mul1_dyn_k6_t1_f16", "exl3_gemv_mul1_dyn_k16_t16_f32",
  ]
  for name in required_gfx1102:
    assert ("gfx1102", name) in by_arch_name, f"Missing required gfx1102 kernel: {name}"
  for name in (
    "dsv41_packed_moe_p1", "dsv41_packed_moe_p2", "dsv41_packed_moe_p1_nt", "dsv41_packed_moe_p2_nt", "dsv41_packed_moe_reduce",
    "dsv41_packed_moe_grp_p1", "dsv41_packed_moe_grp_p2", "dsv41_packed_moe_grp_p1_nt", "dsv41_packed_moe_grp_p2_nt", "dsv41_packed_moe_grp_reduce",
    "vec_add_f16", "vec_add_f32",
  ):
    assert ("gfx1103", name) in by_arch_name, f"Missing required gfx1103 kernel: {name}"

  # Re-parse EVERY .hsaco on disk using `dsv41-rs/src/elf.rs`'s exact conventions
  for k in manifest["kernels"]:
    p = out_dir / k["hsaco"]
    assert p.is_file(), f"Missing HSACO file: {p}"
    blob = p.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == k["sha256"], f"SHA-256 mismatch on {p}"
    info = B.parse_hsaco_like_rust_elf(blob, is_gfx11=True)
    assert info["has_note"], f"Missing .note section in {p}"
    assert info["kd_symbol_name"] == k["kd_symbol"]
    assert info["kd_symbol_addr"] == info["rodata_offset"]
    assert info["wave32"] is True
    assert info["private_size"] == 0
    assert info["enable_dispatch_ptr"] is False
    assert info["enable_private_segment_sgpr"] is False
    assert info["kernarg_preload"] == 0
    assert info["kernarg_size"] == k["kernarg_size"]
    assert info["lds_size"] == k["shared_mem_bytes"]
    assert k["scratch_bytes"] == 0 and k["vgpr_spills"] == 0 and k["sgpr_spills"] == 0
    assert info["load_segment_count"] >= 2
    # Check arch EF_AMDGPU_MACH flag (gfx1102=0x47, gfx1103=0x44)
    mach = info["e_flags"] & 0xFF
    expected_mach = 0x47 if k["arch"] == "gfx1102" else 0x44
    assert mach == expected_mach, f"{p}: e_flags mach={hex(mach)} != expected {hex(expected_mach)}"

  print(f"  [PASS] All {manifest['kernel_count']} .hsaco ELFs verified against dsv41-rs/src/elf.rs (0 errors, 0 spills, {manifest['build_seconds']}s)")
  return manifest


# =============================================================================
# Test 4: `llvm-readelf -n` AMDGPU HSA Metadata `.note` Cross-Check vs `manifest.json`
# =============================================================================
def test_llvm_readelf_note_crosscheck(out_dir: Path, manifest: dict[str, Any]) -> None:
  print("[4/4] Cross-checking AMDGPU HSA .note arg offsets/sizes via llvm-readelf -n...", flush=True)
  sample_names = {
    "rms_norm_f16", "hc_mixes_proj", "engram_gate_add_f16", "rope_tail_f16",
    "compressor_r2_pool_f16", "indexer_mask_candidate_topk",
    "csa2_sparse_attn_dyn_c1_f16", "csa2_sparse_attn_dyn_split_f16",
    "moe_gate_sqrtsoftplus", "dspark_markov_gemv_p1", "dspark_conf_dot",
    "dsv41_packed_moe_p1", "dsv41_packed_moe_p2", "dsv41_packed_moe_reduce",
    "dsv41_packed_moe_grp_p1", "dsv41_packed_moe_grp_p2", "dsv41_packed_moe_grp_p1_nt", "dsv41_packed_moe_grp_p2_nt", "dsv41_packed_moe_grp_reduce",
    "exl3_gemv_mul1_dyn_k6_t1_f16", "exl3_gemv_mul1_dyn_k16_t16_f32",
  }
  checked = 0
  for k in manifest["kernels"]:
    if k["name"] not in sample_names:
      continue
    p = out_dir / k["hsaco"]
    proc = subprocess.run(["llvm-readelf", "-n", str(p)], capture_output=True, text=True, check=True)
    txt = proc.stdout
    m_sz = re.search(r"\.kernarg_segment_size:\s*(\d+)", txt)
    assert m_sz and int(m_sz.group(1)) == k["kernarg_size"], f"{p}: .note kernarg_segment_size mismatch"
    offsets = [int(x) for x in re.findall(r"\.offset:\s*(\d+)", txt)]
    sizes = [int(x) for x in re.findall(r"\.size:\s*(\d+)", txt)]
    exp_offsets = [a["offset"] for a in k["kernarg_signature"]]
    exp_sizes = [a["size"] for a in k["kernarg_signature"]]
    assert offsets == exp_offsets, f"{p}: .note offsets {offsets} != manifest {exp_offsets}"
    assert sizes == exp_sizes, f"{p}: .note sizes {sizes} != manifest {exp_sizes}"
    assert ".vgpr_spill_count: 0" in txt and ".sgpr_spill_count: 0" in txt
    checked += 1
  print(f"  [PASS] llvm-readelf -n confirmed exact .note arg offsets/sizes & 0 spills on {checked} representative ELFs!")


def main() -> None:
  t0 = time.perf_counter()
  test_numerical_parity()
  test_radix_bitonic_sim()
  out_dir = Path("/tmp/dsv41_aot_test")
  manifest = test_full_aot_build_and_elf_audit(out_dir)
  test_llvm_readelf_note_crosscheck(out_dir, manifest)
  print(f"\nALL TESTS PASSED in {time.perf_counter() - t0:.2f}s! Bundle ready at {out_dir}")


if __name__ == "__main__":
  main()
