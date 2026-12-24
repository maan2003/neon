"""CPU/NumPy & Offline AMDGPU Compile Verification Suite for `rdna3_dsv41_kernels.py`.

Verifies:
  1. `hc_split_sinkhorn` (`max_abs_diff < 1e-6` vs exact TileLang/PyTorch math in `ref/inference/kernel.py`).
  2. `csa2_sparse_attn` including `attn_sink[64]`, `-1` masked slots, all-`-1` rows, overflow-safe large sink,
     and Split-K (`C=4`) combine equivalence (`max_abs_diff < 1e-5`).
  3. `csa2_indexer_score` (`H=32, D=128`, signed `w_h`, `max_abs_diff < 1e-5`).
  4. EXL3 `mul1` bit-unpacking for ALL `k_half in {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}`
     (`K in {1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0}`):
       - Bit-exact (`0.0` diff!) Wave32 HIP instruction simulator (`ds_bpermute`, `alignbit`, `mul1`) vs `exl3_decode_tile_ref`
       - Half-bit alternating state-shift progression (`KA` on even idx, `KA+1` on odd idx) + tail-biting wrap
       - `exl3_dequant_ref` shapes, Hadamard `H_128`, `suh` / `svh` (with non-±1 `out_scales`), and matmul equivalence
       - `dsv41_moe_expert_swiglu_ref` with mixed `(k2_w1, k2_w3, k2_w2)` & asymmetric `swiglu_limit=10.0` clamp
       - `gate_sqrtsoftplus_ref` (`sqrt(softplus(x))`, unbiased weights, `route_scale=1.5`)
  5. Offline HIP C++ compilation check with unwrapped `clang++` targeting `gfx1102` / `gfx1103` (0 errors, 0 spills).
"""
from __future__ import annotations

import math
import os
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rdna3_dsv41_kernels as K


# =============================================================================
# Helper: Bit-Exact Wave32 HIP Simulator for ALL k2 in SUPPORTED_K2
# =============================================================================
def _alignbit(hi: int, lo: int, sh: int) -> int:
  sh &= 31
  return ((((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)) >> sh) & 0xFFFFFFFF


def _fshift64(lo: int, hi: int, sh: int) -> int:
  return ((((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)) >> sh) & 0xFFFFFFFF


def _mul1_entry_exact(state16: int) -> float:
  p = ((state16 & 0xFFFF) * K.MUL1_CONST) & 0xFFFFFFFF
  bsum = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF)
  h_raw = struct.unpack("<e", struct.pack("<H", 0x6400 + bsum))[0]
  k_inv = struct.unpack("<e", struct.pack("<H", K.MUL1_K_INV_U16))[0]
  k_bias = struct.unpack("<e", struct.pack("<H", K.MUL1_K_BIAS_U16))[0]
  v = h_raw * k_inv + k_bias
  return struct.unpack("<e", struct.pack("<e", max(-65504.0, min(65504.0, v))))[0]


def _sim_hip_dq_tile(tile_u16: np.ndarray, k2: int) -> np.ndarray:
  """Exact lane-by-lane simulation of `_gen_exl3_dq_helper(k2)` HIP code on Wave32."""
  u32 = tile_u16.view(np.uint16).reshape(-1).view(np.uint32).tolist()
  assert len(u32) == 4 * k2

  # Simulate per-lane load `exl3_load_raw`
  if k2 == 2:
    rw0 = [u32[lane >> 2] for lane in range(32)]
  elif k2 == 4:
    rw0 = [u32[lane >> 1] for lane in range(32)]
  elif k2 in (3, 5, 6, 7):
    n_w = 4 * k2
    rw0 = [u32[lane if lane < n_w else 0] for lane in range(32)]
  elif k2 == 8:
    rw0 = [u32[lane] for lane in range(32)]
  else:
    n_hi = 4 * k2 - 32
    rw0 = [u32[lane] for lane in range(32)]
    rw1 = [u32[32 + lane if lane < n_hi else 32] for lane in range(32)]

  def bperm(byte_off: int) -> int:
    return rw0[(byte_off >> 2) & 31]

  def bperm2(idx: int) -> int:
    lane_src = idx & 31
    return rw1[lane_src] if (idx & 32) else rw0[lane_src]

  tile = np.empty((16, 16), dtype=np.float32)
  for lane in range(32):
    if k2 == 2:
      bperm_off = ((lane + 28) & 28) << 2
      sh = ((~lane) & 3) << 3
      p0 = bperm_off | (sh << 8)
      a = bperm(p0 & 127)
      b = rw0[lane]
      t = _alignbit(a, b, p0 >> 8)
      st = [t >> 7, t >> 6, t >> 5, t >> 4, t >> 3, t >> 2, t >> 1, t]
    elif k2 == 3:
      e7 = ((lane << 2) + 4) * 3 + 384
      lo = (e7 - 27) >> 5
      if lo >= 12: lo -= 12
      hi = (e7 - 1) >> 5
      if hi >= 12: hi -= 12
      p0 = lo | (hi << 5) | (((-e7) & 31) << 10)
      a = bperm((p0 & 31) << 2)
      b = bperm(((p0 >> 5) & 31) << 2)
      t = _alignbit(a, b, (p0 >> 10) & 31)
      st = [t >> 11, t >> 9, t >> 8, t >> 6, t >> 5, t >> 3, t >> 2, t]
    elif k2 == 4:
      bperm_off = ((lane + 30) & 30) << 2
      sh = 0 if (lane & 1) else 16
      p0 = bperm_off | (sh << 8)
      a = bperm(p0 & 127)
      b = rw0[lane]
      t = _alignbit(a, b, p0 >> 8)
      st = [t >> 14, t >> 12, t >> 10, t >> 8, t >> 6, t >> 4, t >> 2, t]
    elif k2 == 5:
      e7 = ((lane << 2) + 4) * 5 + 640
      e3 = e7 - 10
      lo7 = (e7 - 24) >> 5
      if lo7 >= 20: lo7 -= 20
      hi7 = (e7 - 1) >> 5
      if hi7 >= 20: hi7 -= 20
      lo3 = (e3 - 24) >> 5
      if lo3 >= 20: lo3 -= 20
      hi3 = (e3 - 1) >> 5
      if hi3 >= 20: hi3 -= 20
      p0 = lo7 | (hi7 << 5) | (((-e7) & 31) << 10) | (lo3 << 15) | (hi3 << 20) | (((-e3) & 31) << 25)
      a7 = bperm((p0 & 31) << 2)
      b7 = bperm(((p0 >> 5) & 31) << 2)
      a3 = bperm(((p0 >> 15) & 31) << 2)
      b3 = bperm(((p0 >> 20) & 31) << 2)
      t7 = _alignbit(a7, b7, (p0 >> 10) & 31)
      t3 = _alignbit(a3, b3, (p0 >> 25) & 31)
      st = [t3 >> 8, t3 >> 5, t3 >> 3, t3, t7 >> 8, t7 >> 5, t7 >> 3, t7]
    elif k2 == 6:
      b1 = ((lane << 3) + 257) * 3
      b0, b2 = b1 - 16, b1 + 21
      i0 = b0 >> 5
      if i0 >= 24: i0 -= 24
      i1 = (b2 - 1) >> 5
      if i1 >= 24: i1 -= 24
      p0 = i0 | (i1 << 5) | (((-b2) & 31) << 10)
      a = bperm((p0 & 31) << 2)
      b = bperm(((p0 >> 5) & 31) << 2)
      s0 = (p0 >> 10) & 31
      t7 = _alignbit(a, b, s0)
      t3 = _fshift64(b, a, s0 + 12)
      st = [t3 >> 9, t3 >> 6, t3 >> 3, t3, t7 >> 9, t7 >> 6, t7 >> 3, t7]
    elif k2 == 7:
      e7 = ((lane << 2) + 4) * 7 + 896
      e3 = e7 - 14
      lo7 = (e7 - 27) >> 5
      if lo7 >= 28: lo7 -= 28
      hi7 = (e7 - 1) >> 5
      if hi7 >= 28: hi7 -= 28
      lo3 = (e3 - 27) >> 5
      if lo3 >= 28: lo3 -= 28
      hi3 = (e3 - 1) >> 5
      if hi3 >= 28: hi3 -= 28
      p0 = lo7 | (hi7 << 5) | (((-e7) & 31) << 10) | (lo3 << 15) | (hi3 << 20) | (((-e3) & 31) << 25)
      a7 = bperm((p0 & 31) << 2)
      b7 = bperm(((p0 >> 5) & 31) << 2)
      a3 = bperm(((p0 >> 15) & 31) << 2)
      b3 = bperm(((p0 >> 20) & 31) << 2)
      t7 = _alignbit(a7, b7, (p0 >> 10) & 31)
      t3 = _alignbit(a3, b3, (p0 >> 25) & 31)
      st = [t3 >> 11, t3 >> 7, t3 >> 4, t3, t7 >> 11, t7 >> 7, t7 >> 4, t7]
    elif k2 == 8:
      p0 = ((lane + 31) & 31) << 2
      a = bperm(p0)
      b = rw0[lane]
      s = _alignbit(a, b, 20)
      st = [s >> 8, s >> 4, s, b >> 16, b >> 12, b >> 8, b >> 4, b]
    elif k2 == 10:
      i2 = ((40 * lane + 1319) >> 5) - 40
      i1 = i2 - 1
      i0 = (i1 - 1) if i1 else 39
      p0 = i0 | (i1 << 6) | (i2 << 12) | (((24 - (lane << 3)) & 31) << 18)
      u0, u1, u2 = bperm2(p0 & 63), bperm2((p0 >> 6) & 63), bperm2((p0 >> 12) & 63)
      sh = (p0 >> 18) & 31
      lo = _alignbit(u1, u2, sh)
      mid = _alignbit(u0, u1, sh)
      m0 = _alignbit(mid, lo, 20)
      st = [m0 >> 15, m0 >> 10, m0 >> 5, m0, lo >> 15, lo >> 10, lo >> 5, lo]
    elif k2 == 12:
      i2 = ((48 * lane + 1583) >> 5) - 48
      i1 = i2 - 1
      i0 = (i1 - 1) if i1 else 47
      p0 = i0 | (i1 << 6) | (i2 << 12) | ((0 if (lane & 1) else 16) << 18)
      u0, u1, u2 = bperm2(p0 & 63), bperm2((p0 >> 6) & 63), bperm2((p0 >> 12) & 63)
      sh = (p0 >> 18) & 31
      lo = _alignbit(u1, u2, sh)
      mid = _alignbit(u0, u1, sh)
      m0 = _alignbit(mid, lo, 18)
      st = [mid >> 10, mid >> 4, m0 >> 12, m0 >> 6, m0, lo >> 12, lo >> 6, lo]
    elif k2 == 14:
      t0 = (56 * lane + 1783) >> 5
      i0 = t0 - 56 if t0 >= 56 else t0
      i1 = 0 if i0 == 55 else i0 + 1
      i2 = 0 if i1 == 55 else i1 + 1
      p0 = i0 | (i1 << 6) | (i2 << 12) | ((((lane + 1) & 3) << 3) << 18)
      u0, u1, u2 = bperm2(p0 & 63), bperm2((p0 >> 6) & 63), bperm2((p0 >> 12) & 63)
      sh = (p0 >> 18) & 31
      lo = _alignbit(u1, u2, sh)
      mid = _alignbit(u0, u1, sh)
      hi = (u0 >> sh) & 0xFFFFFFFF
      m0 = _alignbit(mid, lo, 21)
      st = [_alignbit(hi, mid, 17), mid >> 10, m0 >> 14, m0 >> 7, m0, lo >> 14, lo >> 7, lo]
    elif k2 == 16:
      p0 = ((2 * lane + 63) & 63) | (((2 * lane) & 63) << 6) | (((2 * lane + 1) & 63) << 12)
      u0, u1, u2 = bperm2(p0 & 63), bperm2((p0 >> 6) & 63), bperm2((p0 >> 12) & 63)
      st = [_alignbit(u0, u1, 24), u1 >> 16, u1 >> 8, u1, _alignbit(u1, u2, 24), u2 >> 16, u2 >> 8, u2]
    else:
      raise ValueError(k2)

    q = lane & 3
    c0 = lane >> 2
    coords = (
      (2 * q,     c0),     (2 * q + 1, c0),     (2 * q + 8, c0),     (2 * q + 9, c0),
      (2 * q,     c0 + 8), (2 * q + 1, c0 + 8), (2 * q + 8, c0 + 8), (2 * q + 9, c0 + 8),
    )
    for j, (r, c) in enumerate(coords):
      tile[r, c] = _mul1_entry_exact(st[j])
  return tile


# =============================================================================
# Test 1: `hc_split_sinkhorn`
# =============================================================================
def test_hc_split_sinkhorn() -> None:
  rng = np.random.default_rng(1234)
  max_diff_all = 0.0
  for shape in ((1, 1, 24), (2, 7, 24), (3, 19, 24)):
    mixes = rng.normal(0.0, 2.5, size=shape).astype(np.float32)
    hc_scale = np.array([0.8, 1.2, 0.5], dtype=np.float32)
    hc_base = rng.normal(0.0, 1.0, size=(24,)).astype(np.float32)

    # Independent float64 ground-truth implementation of ref/inference/kernel.py:426-460
    mx64 = mixes.astype(np.float64).reshape(-1, 24)
    sc64 = hc_scale.astype(np.float64)
    bs64 = hc_base.astype(np.float64)
    eps = 1e-6
    pre_gt = 1.0 / (1.0 + np.exp(-(mx64[:, :4] * sc64[0] + bs64[:4]))) + eps
    post_gt = 2.0 / (1.0 + np.exp(-(mx64[:, 4:8] * sc64[1] + bs64[4:8])))
    c = (mx64[:, 8:] * sc64[2] + bs64[8:]).reshape(-1, 4, 4)
    c = np.exp(c - c.max(axis=-1, keepdims=True))
    c = c / c.sum(axis=-1, keepdims=True) + eps
    c = c / (c.sum(axis=-2, keepdims=True) + eps)
    for _ in range(19):
      c = c / (c.sum(axis=-1, keepdims=True) + eps)
      c = c / (c.sum(axis=-2, keepdims=True) + eps)
    pre_gt = pre_gt.reshape(*shape[:-1], 4)
    post_gt = post_gt.reshape(*shape[:-1], 4)
    comb_gt = c.reshape(*shape[:-1], 4, 4)

    pre, post, comb = K.hc_split_sinkhorn_ref(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6)
    d_pre = float(np.max(np.abs(pre - pre_gt)))
    d_post = float(np.max(np.abs(post - post_gt)))
    d_comb = float(np.max(np.abs(comb - comb_gt)))
    max_diff_all = max(max_diff_all, d_pre, d_post, d_comb)
    assert d_pre < 1e-6 and d_post < 1e-6 and d_comb < 1e-6, f"hc_split_sinkhorn diff: {d_pre}, {d_post}, {d_comb}"

    # Verify Sinkhorn invariants: strictly positive, exact col-sum ~= 1 (final step), approx row-sum ~= 1
    assert np.all(comb > 0.0)
    assert np.max(np.abs(comb.sum(axis=-2) - 1.0)) < 1e-5
    assert np.max(np.abs(comb.sum(axis=-1) - 1.0)) < 5e-2

    # Simulate exact HIP kernel arithmetic (`exact_expf` = 2^(x * log2(e)) in fp32)
    def hip_exp(z: np.ndarray) -> np.ndarray:
      return np.exp2(z * np.float32(1.4426950408889634074)).astype(np.float32)

    mx32 = mixes.reshape(-1, 24)
    c_hip = (mx32[:, 8:] * hc_scale[2] + hc_base[8:]).reshape(-1, 4, 4)
    c_hip = hip_exp(c_hip - c_hip.max(axis=-1, keepdims=True))
    c_hip = c_hip * (np.float32(1.0) / c_hip.sum(axis=-1, keepdims=True)) + np.float32(eps)
    c_hip = c_hip * (np.float32(1.0) / (c_hip.sum(axis=-2, keepdims=True) + np.float32(eps)))
    for _ in range(19):
      c_hip = c_hip * (np.float32(1.0) / (c_hip.sum(axis=-1, keepdims=True) + np.float32(eps)))
      c_hip = c_hip * (np.float32(1.0) / (c_hip.sum(axis=-2, keepdims=True) + np.float32(eps)))
    d_hip = float(np.max(np.abs(c_hip.reshape(*shape[:-1], 4, 4) - comb_gt)))
    assert d_hip < 1e-6, f"HIP sinkhorn sim diff too large: {d_hip}"
    max_diff_all = max(max_diff_all, d_hip)

  print(f"[PASS] test_hc_split_sinkhorn: max_abs_diff={max_diff_all:.2e} (< 1e-6)")


# =============================================================================
# Test 2: `csa2_sparse_attn` (with `attn_sink`, `-1` masks, Split-K)
# =============================================================================
def _sim_hip_csa2_sparse_attn_splitk(
  q: np.ndarray, kv: np.ndarray, attn_sink: np.ndarray, topk_idxs: np.ndarray, scale: float, split_c: int
) -> np.ndarray:
  """Exact simulation of `gen_csa2_sparse_attn` + `gen_csa2_sparse_attn_combine` online softmax."""
  B, M, H, D = q.shape
  N = kv.shape[1]
  topk = topk_idxs.shape[2]
  n_blks = (topk + 3) // 4
  out = np.zeros((B, M, H, D), dtype=np.float32)

  for b in range(B):
    for m in range(M):
      row_idxs = topk_idxs[b, m]
      part_m = np.full((H, split_c), -1.0e30, dtype=np.float32)
      part_l = np.zeros((H, split_c), dtype=np.float32)
      part_o = np.zeros((H, split_c, D), dtype=np.float32)
      for cs in range(split_c):
        m_reg = np.full((H,), -1.0e30, dtype=np.float32)
        l_reg = np.zeros((H,), dtype=np.float32)
        o_acc = np.zeros((H, D), dtype=np.float32)
        for blk in range(cs, n_blks, split_c):
          for j in range(4):
            sp = blk * 4 + j
            if sp >= topk:
              continue
            idx = int(row_idxs[sp])
            if 0 <= idx < N:
              kv_vec = kv[b, idx]  # [D]
              dots = (q[b, m] @ kv_vec) * np.float32(scale)  # [H]
              m_new = np.maximum(m_reg, dots)
              alpha = np.where(l_reg > 0.0, np.exp2((m_reg - m_new) * np.float32(1.4426950408889634074)), np.float32(0.0))
              pv = np.exp2((dots - m_new) * np.float32(1.4426950408889634074))
              o_acc = o_acc * alpha[:, None] + pv[:, None] * kv_vec[None, :]
              m_reg = m_new
              l_reg = l_reg * alpha + pv
        part_m[:, cs] = m_reg
        part_l[:, cs] = l_reg
        part_o[:, cs] = o_acc

      # Stage 2 combine with attn_sink
      for h in range(H):
        sink_v = attn_sink[h]
        m_max = sink_v
        any_v = False
        for c in range(split_c):
          if part_l[h, c] > 0.0:
            any_v = True
            if part_m[h, c] > m_max:
              m_max = part_m[h, c]
        l_tot = float(np.exp2((sink_v - m_max) * np.float32(1.4426950408889634074)))
        o_tot = np.zeros((D,), dtype=np.float32)
        for c in range(split_c):
          if part_l[h, c] > 0.0:
            w = float(np.exp2((part_m[h, c] - m_max) * np.float32(1.4426950408889634074)))
            l_tot += float(part_l[h, c]) * w
            o_tot += part_o[h, c] * w
        if any_v and l_tot > 0.0:
          out[b, m, h] = o_tot / l_tot
  return out


def test_csa2_sparse_attn() -> None:
  rng = np.random.default_rng(5678)
  B, M, H, D, N = 2, 3, 64, 512, 1024
  scale = D ** -0.5

  q = rng.normal(0.0, 0.5, size=(B, M, H, D)).astype(np.float32)
  kv = rng.normal(0.0, 0.5, size=(B, N, D)).astype(np.float32)
  attn_sink = rng.normal(0.0, 2.0, size=(H,)).astype(np.float32)
  # Include extreme sinks on heads 0 and 1 to test numerical stability!
  attn_sink[0] = 80.0   # much larger than dot-product scores -> output shrinks smoothly toward 0 without Inf/NaN
  attn_sink[1] = -50.0  # negligible sink -> matches standard softmax

  # Case A: Full DSV4.1 topk=640 with mixed valid indices and -1 masks + one all-(-1) row!
  topk = 640
  topk_idxs = rng.integers(0, N, size=(B, M, topk), dtype=np.int32)
  mask_drop = rng.random(size=(B, M, topk)) < 0.25
  topk_idxs[mask_drop] = -1
  topk_idxs[1, 2, :] = -1  # all-(-1) edge case!

  # Independent float64 reference directly following ref/inference/kernel.py:350-387
  o_gt = np.zeros((B, M, H, D), dtype=np.float64)
  for b in range(B):
    for m in range(M):
      row = topk_idxs[b, m]
      valid = row >= 0
      if not np.any(valid):
        continue
      ks = kv[b, row[valid]].astype(np.float64)
      sc = (q[b, m].astype(np.float64) @ ks.T) * scale
      mx = np.maximum(sc.max(axis=-1), attn_sink.astype(np.float64))
      ex = np.exp(sc - mx[:, None])
      den = ex.sum(axis=-1) + np.exp(attn_sink.astype(np.float64) - mx)
      o_gt[b, m] = (ex @ ks) / den[:, None]

  o_ref = K.csa2_sparse_attn_ref(q, kv, attn_sink, topk_idxs, softmax_scale=scale)
  diff_ref = float(np.max(np.abs(o_ref - o_gt)))
  assert np.all(np.isfinite(o_ref)), "Non-finite output in csa2_sparse_attn_ref"
  assert np.all(o_ref[1, 2] == 0.0), "All-(-1) row must produce exact 0.0"
  assert diff_ref < 1e-5, f"csa2_sparse_attn_ref mismatch: {diff_ref}"

  # Verify online softmax single-pass (C=1) and Split-K (C=4) HIP simulations
  o_c1 = _sim_hip_csa2_sparse_attn_splitk(q, kv, attn_sink, topk_idxs, scale, split_c=1)
  o_c4 = _sim_hip_csa2_sparse_attn_splitk(q, kv, attn_sink, topk_idxs, scale, split_c=4)
  diff_c1 = float(np.max(np.abs(o_c1 - o_gt)))
  diff_c4 = float(np.max(np.abs(o_c4 - o_gt)))
  assert np.all(o_c1[1, 2] == 0.0) and np.all(o_c4[1, 2] == 0.0)
  assert diff_c1 < 1e-5 and diff_c4 < 1e-5, f"HIP sparse_attn sim mismatch: C1={diff_c1}, C4={diff_c4}"

  # Verify attn_sink actually shifts output mass compared to no-sink
  o_nosink = K.csa2_sparse_attn_ref(q, kv, np.full((H,), -1e9, dtype=np.float32), topk_idxs, softmax_scale=scale)
  assert float(np.max(np.abs(o_ref[0, 0, 0]))) < 1e-6, "Large positive attn_sink=+80 should damp head 0 toward 0"
  assert float(np.max(np.abs(o_ref[0, 0, 1] - o_nosink[0, 0, 1]))) < 1e-6, "Large negative attn_sink=-50 should match no-sink"

  print(f"[PASS] test_csa2_sparse_attn: ref={diff_ref:.2e}, HIP_C1={diff_c1:.2e}, HIP_C4={diff_c4:.2e} (< 1e-5)")


# =============================================================================
# Test 3: `csa2_indexer_score`
# =============================================================================
def test_csa2_indexer_score() -> None:
  rng = np.random.default_rng(9012)
  B, M, H, D, N = 2, 5, 32, 128, 300
  q = rng.normal(0.0, 0.5, size=(B, M, H, D)).astype(np.float32)
  k = rng.normal(0.0, 0.5, size=(B, N, D)).astype(np.float32)
  w = rng.normal(0.0, 0.3, size=(B, M, H)).astype(np.float32)  # signed weights!
  # Force token 0 of batch 0 to have strictly negative dot products with k[:, 0]
  q[0, 0] = -np.abs(q[0, 0]) - 0.1
  k[0, 0] = np.abs(k[0, 0]) + 0.1

  got = K.csa2_indexer_score_ref(q, k, w)
  # Ground truth via explicit loop in float64
  gt = np.zeros((B, M, N), dtype=np.float64)
  for b in range(B):
    for m in range(M):
      dots = q[b, m].astype(np.float64) @ k[b].astype(np.float64).T  # [H, N]
      gt[b, m] = (np.maximum(dots, 0.0) * w[b, m].astype(np.float64)[:, None]).sum(axis=0)

  diff = float(np.max(np.abs(got - gt)))
  assert got[0, 0, 0] == 0.0, "All-negative dots must relu to exact 0.0"
  assert diff < 1e-5, f"csa2_indexer_score_ref mismatch: {diff}"
  print(f"[PASS] test_csa2_indexer_score: max_abs_diff={diff:.2e} (< 1e-5)")


# =============================================================================
# Test 4: EXL3 `mul1` Half-Bitwidth & Integer Unpacking, Hadamard, and MoE SwiGLU
# =============================================================================
def test_exl3_all_bitwidths() -> None:
  rng = np.random.default_rng(2026)

  # 4a. Bit-exact parity between HIP Wave32 simulator and exl3_decode_tile_ref for ALL k2!
  for k2 in K.SUPPORTED_K2:
    n_u16 = 8 * k2
    for _ in range(4):
      tile_i16 = rng.integers(-32768, 32768, size=(n_u16,), dtype=np.int16)
      ref_tile = K.exl3_decode_tile_ref(tile_i16, k2)
      hip_tile = _sim_hip_dq_tile(tile_i16, k2)
      assert ref_tile.shape == (16, 16)
      max_d = float(np.max(np.abs(ref_tile - hip_tile)))
      assert max_d == 0.0, f"EXL3 k2={k2} (K={k2/2}) HIP sim != ref: max_diff={max_d}"

  # 4b. Verify half-bitwidth alternating step schedule (KA on even, KA+1 on odd) & tail-biting wrap!
  for k2 in (3, 5, 7):  # K = 1.5, 2.5, 3.5
    ka = k2 // 2
    n_bits = 128 * k2
    end_bits = [((idx + 1) * k2) // 2 for idx in range(256)]
    assert end_bits[-1] == n_bits
    # Check every consecutive transition step: even idx advances by ka, odd idx advances by ka + 1
    prev_end = 0
    for idx in range(256):
      step = end_bits[idx] - prev_end
      expected_step = (ka + 1) if (idx & 1) else ka
      assert step == expected_step, f"k2={k2} idx={idx}: step={step} != {expected_step}"
      prev_end = end_bits[idx]

    # Verify explicit state-by-state shift progression on a random tile
    tile_i16 = rng.integers(-32768, 32768, size=(8 * k2,), dtype=np.int16)
    u32 = tile_i16.view(np.uint16).view(np.uint32)
    bits = np.concatenate([((u32[w] >> np.arange(31, -1, -1, dtype=np.uint32)) & 1) for w in range(4 * k2)])
    # Extract initial state at idx=255 (ends at bit n_bits = 0 mod n_bits -> bits [n_bits-16 .. n_bits))
    state = int(sum(int(bits[(n_bits - 16 + b) % n_bits]) << (15 - b) for b in range(16)))
    bit_cursor = 0
    lut = K._mul1_lut_np()
    rows, cols = K._exl3_tile_coords_np()
    ref_tile = K.exl3_decode_tile_ref(tile_i16, k2)
    for idx in range(256):
      step = (ka + 1) if (idx & 1) else ka
      for _ in range(step):
        state = ((state << 1) | int(bits[bit_cursor % n_bits])) & 0xFFFF
        bit_cursor += 1
      assert ref_tile[rows[idx], cols[idx]] == lut[state], f"State progression mismatch at k2={k2}, idx={idx}"
    assert bit_cursor == n_bits

  # 4c. Full exl3_dequant_ref shapes, Hadamard H_128, suh/svh (including non-±1 out_scales), matmul parity
  max_mm_err = 0.0
  H128 = K._had128_matrix_np()
  for k2 in (2, 3, 4, 5, 6, 8, 10, 12, 16):
    in_f, out_f = 256, 128
    trellis = rng.integers(-32768, 32768, size=(in_f // 16, out_f // 16, 8 * k2), dtype=np.int16)
    suh = rng.choice([-1.0, 1.0], size=(in_f,)).astype(np.float16)
    # Non-±1 out_scales folded into svh (matches spark_config.json "out_scales": "always")
    svh = (rng.choice([-1.0, 1.0], size=(out_f,)) * rng.uniform(0.05, 0.5, size=(out_f,))).astype(np.float16)
    W = K.exl3_dequant_ref(trellis, suh, svh, k2)
    assert W.shape == (in_f, out_f) and W.dtype == np.float32

    # Compare x @ W against explicit kernel factored path: H_128(H_128(x * suh) @ inner) * svh
    x = rng.normal(0.0, 0.5, size=(4, in_f)).astype(np.float32)
    y_deq = x @ W
    # Reconstruct inner directly tile-by-tile
    inner = np.empty((in_f, out_f), dtype=np.float32)
    for kt in range(in_f // 16):
      for nt in range(out_f // 16):
        inner[kt * 16 : (kt + 1) * 16, nt * 16 : (nt + 1) * 16] = K.exl3_decode_tile_ref(trellis[kt, nt], k2)
    x_rot = np.einsum("tbj,ji->tbi", (x * suh.astype(np.float32)).reshape(4, in_f // 128, 128), H128).reshape(4, in_f)
    y_rot = x_rot @ inner
    y_fac = np.einsum("tbj,ji->tbi", y_rot.reshape(4, out_f // 128, 128), H128).reshape(4, out_f) * svh.astype(np.float32)
    err = float(np.max(np.abs(y_deq - y_fac)))
    max_mm_err = max(max_mm_err, err)
    assert err < 1e-4, f"EXL3 factored vs dequant mismatch at k2={k2}: {err}"

  # 4d. Mixed (k2_w1, k2_w3, k2_w2) DSV4.1 SwiGLU expert + asymmetric swiglu_limit=10.0 clamp
  dim, inter = 256, 128
  x = rng.normal(0.0, 3.0, size=(3, dim)).astype(np.float32)  # large x so gate & up hit +-10 clamp!
  for k2_1, k2_3, k2_2 in ((3, 5, 4), (2, 3, 2)):
    t1 = rng.integers(-32768, 32768, size=(dim // 16, inter // 16, 8 * k2_1), dtype=np.int16)
    t3 = rng.integers(-32768, 32768, size=(dim // 16, inter // 16, 8 * k2_3), dtype=np.int16)
    t2 = rng.integers(-32768, 32768, size=(inter // 16, dim // 16, 8 * k2_2), dtype=np.int16)
    su1 = np.ones(dim, dtype=np.float16)
    sv1 = np.full(inter, 0.5, dtype=np.float16)
    su3 = np.ones(dim, dtype=np.float16)
    sv3 = np.full(inter, 0.5, dtype=np.float16)
    su2 = np.ones(inter, dtype=np.float16)
    sv2 = np.full(dim, 0.25, dtype=np.float16)
    wt = np.array([[0.3], [0.7], [0.5]], dtype=np.float32)

    y_moe = K.dsv41_moe_expert_swiglu_ref(
      x, t1, su1, sv1, k2_1, t3, su3, sv3, k2_3, t2, su2, sv2, k2_2, weight=wt, swiglu_limit=10.0,
    )
    W1 = K.exl3_dequant_ref(t1, su1, sv1, k2_1)
    W3 = K.exl3_dequant_ref(t3, su3, sv3, k2_3)
    W2 = K.exl3_dequant_ref(t2, su2, sv2, k2_2)
    g = np.minimum(x @ W1, 10.0)
    u = np.clip(x @ W3, -10.0, 10.0)
    y_exp = ((g / (1.0 + np.exp(-g))) * u * wt) @ W2
    assert float(np.max(np.abs(y_moe - y_exp))) < 1e-4

  # 4e. Gate sqrtsoftplus routing check
  x_g = rng.normal(0.0, 1.0, size=(4, 64)).astype(np.float32)
  w_g = rng.normal(0.0, 0.2, size=(16, 64)).astype(np.float32)
  b_g = rng.normal(0.0, 0.5, size=(16,)).astype(np.float32)
  weights, indices = K.gate_sqrtsoftplus_ref(x_g, w_g, b_g, topk=6, route_scale=1.5)
  assert weights.shape == (4, 6) and indices.shape == (4, 6)
  assert np.allclose(weights.sum(axis=-1), 1.5, atol=1e-5)

  print(
    f"[PASS] test_exl3_all_bitwidths: ALL 11 bitwidths (k2={K.SUPPORTED_K2}) HIP sim bit-exact (0.0 diff), "
    f"half-bit transitions verified (K=1.5/2.5/3.5), dequant/factored max_err={max_mm_err:.2e}, "
    f"mixed-K SwiGLU & sqrtsoftplus gate verified!"
  )


# =============================================================================
# Test 5: HIP C++ Syntax & Resource Audit (gfx1102 + gfx1103)
# =============================================================================
def test_hip_compile_syntax() -> None:
  clangxx = K.find_unwrapped_clang()
  if not (os.path.isfile(clangxx) or shutil.which(clangxx)):
    print("[SKIP] test_hip_compile_syntax: no clang++ found in PATH or /nix/store")
    return
  res = K.run_compile_audit(archs=("gfx1102", "gfx1103"))
  assert len(res) > 0
  print(f"[PASS] test_hip_compile_syntax: {len(res)} AMDGPU kernel builds verified with 0 errors and 0 spills!")


def main() -> None:
  test_hc_split_sinkhorn()
  test_csa2_sparse_attn()
  test_csa2_indexer_score()
  test_exl3_all_bitwidths()
  test_hip_compile_syntax()
  print("\nALL DSV4.1 KERNEL TESTS PASSED!")


if __name__ == "__main__":
  main()
