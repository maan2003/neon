"""Embedded blk.40 Multi-Token Prediction (MTP) speculative decoding for qwen4exp in tinygrad.

Architecture (matches llama.cpp qwen4exp.cpp::graph_mtp):
  Trunk output: h = pre-output_hc 4-stream residual (B, T, hc=4, D=2048).
  MTP head (blk.40):
    1. e = token_embd(tokens)                       # shared with base Transformer (0 extra VRAM)
    2. h_norm = GroupedRMSNorm(h, nextn.hnorm)      # (B, T, 4, 2048)
    3. e_norm = RMSNorm(e, nextn.enorm).expand(4)   # (B, T, 4, 2048)
    4. res_hc = nextn.eh_proj(cat(e_norm, h_norm))  # (B, T, 4, 2048)
    5. res_hc = blk40(res_hc)                       # full-attention QSA + MoE TransformerBlock
    6. h_next = res_hc                              # fed into next chained draft step (if n_draft >= 2)
    7. logits = output(nextn.hc_head.mix(res_hc))   # shared output.weight with base Transformer

Performance optimizations:
  - Fast QSA path (pos + T <= top_k = 2048): skips Indexer's 55-stage bitonic sort (scores.topk(512))
    on all 10 trunk QSA layers AND blk.40 while still updating cache_kg so crossing 2048 stays exact.
  - Fused greedy argmax inside verify_jit and mtp_step_jits (zero eager Python kernel scheduling/step).
  - Prefill catchup_kv skips MTP's 432 MiB MoE FFN; step() runs MTP MoE FFN + lm_head only on [:, -1:].
  - Optional MTP_PAD_SDOT4=1: pads 2 <= T <= 3 large dense Linear inputs to T=4 during verify so
    amd_gemv_quant_f32 dispatches sdot4_quant (1x weight read instead of Tx weight reads!).
  - Zero-trunk-replay DeltaNet + PLE rollback on reject (<1 ms across all 30 GDN layers + blk.1 PLE).
"""
from __future__ import annotations

import contextlib
import functools
import math
import os
import pathlib
import random
import re
import struct
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator

from tinygrad import Device, Tensor, TinyJit, UOp, dtypes, function, getenv, nn
from tinygrad.device import Buffer, BufferSpec
from tinygrad.helpers import ceildiv, prod, round_up, unwrap
from tinygrad.llm.gguf import ggml_data_to_tensor, gguf_parse
try:
  from rdna3_sampling_kernels import (
    is_rdna3_sampling_supported as _rdna3_samp_ok,
    rdna3_argmax_vocab as _rdna3_argmax,
    rdna3_compact_topk_topp_sample as _rdna3_topk_topp,
    rdna3_leviathan_verify as _rdna3_leviathan,
  )
except ImportError:
  def _rdna3_samp_ok(dev: str) -> bool: return False
from tinygrad.llm.model import (
  GatedDeltaNetBlock,
  GatedResidual,
  GroupedRMSNorm,
  Linear,
  StartPos,
  Transformer,
  TransformerBlock,
  _amd_target,
  _cache_prefix,
  _dequant_kv_q8_tensor,
  _run_kernel,
  _update_cache,
  _update_kv_cache_maybe_q8,
  amd_custom_kernels_supported,
  apply_rope,
  precompute_freqs_cis,
  rolling_window,
  sink_attention,
)


@dataclass
class MTPStats:
  """Optional mutable telemetry populated by mtp_generate()."""
  rounds: int = 0
  drafted: int = 0
  accepted: int = 0
  emitted: int = 0
  accept_hist: dict[int, int] = field(default_factory=dict)
  t_prefill: float = 0.0
  t_draft: float = 0.0
  t_verify: float = 0.0
  t_rewind: float = 0.0
  t_cache_ctrl: float = 0.0
  round_times: list[tuple[float, float, float, int]] = field(default_factory=list)
  cache_ctrl_times: list[float] = field(default_factory=list)

  @property
  def accept_rate(self) -> float:
    return self.accepted / self.drafted if self.drafted > 0 else 0.0

  @property
  def mean_tokens_per_round(self) -> float:
    return (self.accepted + self.rounds) / self.rounds if self.rounds > 0 else 0.0

  def summary(self) -> str:
    hist_str = ", ".join(f"{k}:{v}" for k, v in sorted(self.accept_hist.items()))
    steady_str = ""
    if len(self.round_times) >= 5:
      tail = self.round_times[3:]
      d_med = sorted(x[0] for x in tail)[len(tail) // 2] * 1000
      v_med = sorted(x[1] for x in tail)[len(tail) // 2] * 1000
      r_med = sorted(x[2] for x in tail)[len(tail) // 2] * 1000
      tot_tok = sum(x[3] + 1 for x in tail)
      c_tail = self.cache_ctrl_times[3:] if len(self.cache_ctrl_times) == len(self.round_times) else []
      c_med = (sorted(c_tail)[len(c_tail) // 2] * 1000) if c_tail else 0.0
      tot_s = sum(x[0] + x[1] + x[2] for x in tail) + sum(c_tail)
      steady_tps = tot_tok / max(tot_s, 1e-9)
      c_part = f" c={c_med:.2f}ms" if self.t_cache_ctrl > 0.0 else ""
      steady_str = f" | steady_rounds({len(tail)})={steady_tps:.2f} t/s med(d={d_med:.1f}ms v={v_med:.1f}ms r={r_med:.2f}ms{c_part})"
    return (
      f"rounds={self.rounds} emitted={self.emitted} "
      f"accepted={self.accepted}/{self.drafted} ({self.accept_rate*100:.1f}%) "
      f"tok/round={self.mean_tokens_per_round:.2f} hist=[{hist_str}] "
      f"time(prefill={self.t_prefill*1000:.1f}ms draft={self.t_draft*1000:.1f}ms "
      f"verify={self.t_verify*1000:.1f}ms rewind={self.t_rewind*1000:.1f}ms){steady_str}"
    )


def _model_device(model: Transformer) -> str:
  if hasattr(model, "_packed_tok_embd"):
    return str(model._packed_tok_embd[3])
  dev = model.output.weight.device
  return dev[0] if isinstance(dev, tuple) else str(dev)


def _token_input_device(model: Transformer) -> str:
  """Device where input token IDs should live to avoid AMD->CPU->AMD ping-pong."""
  if hasattr(model, "_packed_tok_embd"):
    return str(model._packed_tok_embd[0].device)
  dev = model.token_embd.weight.device
  return dev[0] if isinstance(dev, tuple) else str(dev)


class _StaticInt32Buf:
  """Preallocated (1, n) int32 Tensor directly on target device (AMD:0 host=True or CPU) with ~0.1 us CPU writes."""

  def __init__(self, n: int, device: str = "CPU"):
    self.n = n
    self._fmt = f"<{n}i"
    dev = Device.canonicalize(device)
    self.device = dev
    self._mv = None
    if dev.startswith("AMD"):
      buf = Buffer(dev, n * 4, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True)
      self._buf = buf
      self._mv = buf.host.mv
      self.tensor = Tensor(UOp.from_buffer(buf, dtypes.int32)).reshape(1, n)
      struct.pack_into(self._fmt, self._mv, 0, *([0] * n))
    elif dev == "CPU":
      self.tensor = Tensor.zeros(1, n, dtype=dtypes.int32, device="CPU").contiguous().realize()
      self._buf = self.tensor._buffer()
      self._mv = self._buf.as_memoryview(allow_zero_copy=True)
    else:
      self.tensor = Tensor.zeros(1, n, dtype=dtypes.int32, device=dev).contiguous().realize()
      self._buf = self.tensor._buffer()

  def write(self, vals: list[int]) -> Tensor:
    if self._mv is not None:
      struct.pack_into(self._fmt, self._mv, 0, *vals)
    return self.tensor


class _StaticFloat32Buf:
  """Preallocated (n,) float32 Tensor directly on target device (host=True on AMD) with ~0.1 us CPU writes.

  Living on `device` (with `host=True, cpu_access=True, nolru=True` on AMD GPUs) avoids introducing any
  extra `CPU <-> AMD:0` HCQ timeline copy edges inside fused draft/verify TinyJits!
  """

  def __init__(self, n: int, device: str = "CPU"):
    self.n = n
    self._fmt = f"<{n}f"
    dev = Device.canonicalize(device)
    self.device = dev
    self._mv = None
    if dev.startswith("AMD"):
      buf = Buffer(dev, n * 4, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True)
      self._buf = buf
      self._mv = buf.host.mv
      self.tensor = Tensor(UOp.from_buffer(buf, dtypes.float32))
      struct.pack_into(self._fmt, self._mv, 0, *([0.0] * n))
    elif dev == "CPU":
      self.tensor = Tensor.zeros(n, dtype=dtypes.float32, device="CPU").contiguous().realize()
      self._buf = self.tensor._buffer()
      self._mv = self._buf.as_memoryview(allow_zero_copy=True)
    else:
      # Fallback for NULL / non-AMD devices without pinned host buffers
      self.tensor = Tensor.zeros(n, dtype=dtypes.float32, device=dev).contiguous().realize()
      self._buf = self.tensor._buffer()

  def write(self, vals: list[float]) -> Tensor:
    if self._mv is not None:
      struct.pack_into(self._fmt, self._mv, 0, *vals)
    return self.tensor


def _filtered_probs_gpu(
  logits_2d: Tensor,
  inv_temp: Tensor,
  top_k_f: Tensor,
  top_p_f: Tensor,
  *,
  has_top_k: bool,
  has_top_p: bool,
) -> Tensor:
  """Exact GPU (temperature, top_k, top_p) distribution using 65-way (64-grid) parallel bracket search!

  Evaluates 64 evenly-spaced thresholds simultaneously in ONE reduction kernel per pass (reading
  logits once from L2), shrinking the bracket by 65x per pass:
    - top_k: 3 passes -> 65^3 = 274,625x (>18-bit precision, vs 16 serial binary passes!)
    - top_p: 2 passes when top_k is active (4,225x), 3 passes otherwise (274,625x), vs 14 serial passes!
    - Exploits max(z) == 0.0 so softmax & max(probs) == inv_sum skip 4 full-vocab reduction kernels!
  Total: 5 search passes instead of 30 (6x fewer kernel launches, <1e-6 max_abs_diff vs exact sort).
  """
  B = 65  # B - 1 = 64 interior grid points (exact power of 2 for RDNA3 wave32/64!)
  z_raw = logits_2d.float()
  z_max = z_raw.max(-1, keepdim=True)
  z = (z_raw - z_max) * inv_temp

  fracs: Tensor | None = None
  if has_top_k or has_top_p:
    fracs = (Tensor.arange(1, B, dtype=dtypes.float32) * (1.0 / B)).reshape(1, B - 1, 1)
    if Device.canonicalize(fracs.device) != Device.canonicalize(z.device):
      fracs = fracs.to(z.device)

  if has_top_k:
    assert fracs is not None
    hi = z_max * 0.0 + 1e-4
    lo = (z > -1e30).where(z, 0.0).min(-1, keepdim=True)
    z3 = z.unsqueeze(1)  # (N, 1, V)
    for _ in range(3):
      step = (hi - lo) * (1.0 / B)
      thresh = lo.unsqueeze(1) + (hi - lo).unsqueeze(1) * fracs
      cnt = (z3 >= thresh).float().sum(-1)  # (N, 64)
      k_idx = (cnt >= top_k_f).int().sum(-1, keepdim=True)  # (N, 1) in 0..64
      lo = lo + k_idx.float() * step
      hi = lo + step
    exps = (z >= lo).where(z.exp(), 0.0)
  else:
    exps = z.exp()

  # Fast softmax exploiting max(z) == 0.0 -> max(probs) == exp(0) * inv_sum == inv_sum!
  inv_sum = exps.sum(-1, keepdim=True).maximum(1e-30).reciprocal()
  probs = exps * inv_sum

  if has_top_p:
    assert fracs is not None
    n_p_passes = 2 if has_top_k else 3
    lo_p = inv_sum * 0.0
    hi_p = inv_sum + 1e-6
    p3 = probs.unsqueeze(1)  # (N, 1, V)
    for _ in range(n_p_passes):
      step = (hi_p - lo_p) * (1.0 / B)
      thresh = lo_p.unsqueeze(1) + (hi_p - lo_p).unsqueeze(1) * fracs
      mass = (p3 >= thresh).where(p3, 0.0).sum(-1)  # (N, 64)
      k_idx = (mass >= top_p_f).int().sum(-1, keepdim=True)  # (N, 1) in 0..64
      lo_p = lo_p + k_idx.float() * step
      hi_p = lo_p + step
    kept = (probs >= lo_p).where(probs, 0.0)
    probs = kept / kept.sum(-1, keepdim=True).maximum(1e-30)

  return probs.contiguous()


def _gpu_categorical(probs_1d: Tensor, u_scalar: Tensor) -> Tensor:
  """Exact 2-level inverse-CDF categorical sample on GPU (~0.04 ms for V=248320, ZERO CPU copy)."""
  n = int(probs_1d.numel())
  width = 256 if n >= 256 else n
  pad = -n % width
  p_flat = (probs_1d.float().pad((0, pad)) if pad else probs_1d.float()).contiguous()
  chunks = p_flat.reshape(-1, width)
  chunk_sums = chunks.sum(1).contiguous()
  ends = chunk_sums.cumsum(0).contiguous()
  total = ends[-1]
  cut = (total * u_scalar.float()).contiguous()
  group = (ends <= cut).int().sum().minimum(int(ends.numel()) - 1).contiguous()
  prev_end = (group > 0).where(ends[(group - 1).maximum(0)], 0.0).contiguous()
  local = (cut - prev_end).contiguous()
  row = chunks[group].contiguous()
  row_cdf = row.cumsum(0).contiguous()
  idx = group * width + (row_cdf <= local).int().sum().minimum(width - 1)
  return idx.minimum(n - 1).cast(dtypes.int32).contiguous()


def _fast_cumsum_2d(m_int: Tensor) -> Tensor:
  """Fast 2-level chunked cumsum along last dim (avoids deep 1D cumsum kernels on GPU)."""
  N, L = int(m_int.shape[0]), int(m_int.shape[1])
  if L <= 64:
    return m_int.cumsum(-1)
  w = 32 if L <= 1024 else 64
  pad = (-L) % w
  x = m_int.pad(((0, 0), (0, pad)), value=0) if pad else m_int
  nb = int(x.shape[1]) // w
  c = x.reshape(N, nb, w)
  local = c.cumsum(-1)
  bsums = local[:, :, -1]
  boffs = bsums.cumsum(-1) - bsums
  out = (local + boffs.unsqueeze(-1)).reshape(N, nb * w)
  return out[:, :L] if pad else out


def _select_top_m_lean(
  vals_2d: Tensor,
  m_slots: int,
  *,
  k_f: Tensor | None = None,
  n_passes: int = 2,
  fracs: Tensor | None = None,
) -> Tensor:
  """Exact top-K selection & compaction from (N, L) (L < 65536) into (N, m_slots) local indices.

  Uses 65-way parallel bracket search + single bit-packed 2-level cumsum for exact tie-breaking.
  """
  N, L = int(vals_2d.shape[0]), int(vals_2d.shape[1])
  dev = vals_2d.device
  k_target = float(m_slots) if k_f is None else k_f
  hi = vals_2d.max(-1, keepdim=True) + 1e-4
  lo = (vals_2d > -1e20).where(vals_2d, hi - 1.0).min(-1, keepdim=True) - 1e-4
  if fracs is None:
    fracs = (Tensor.arange(1, 65, dtype=dtypes.float32) * (1.0 / 65.0)).reshape(1, 64, 1)
    if Device.canonicalize(fracs.device) != Device.canonicalize(dev):
      fracs = fracs.to(dev)
  v3 = vals_2d.unsqueeze(1)
  for _ in range(n_passes):
    step = (hi - lo) * (1.0 / 65.0)
    th = lo.unsqueeze(1) + (hi - lo).unsqueeze(1) * fracs
    cnt = (v3 >= th).float().sum(-1)
    idx = (cnt >= k_target).int().sum(-1, keepdim=True)
    lo = lo + idx.float() * step
    hi = lo + step
  lo_safe = lo - (hi - lo) * 1e-3 - 1e-6
  above = vals_2d > hi
  eq_mask = (vals_2d >= lo_safe) & above.logical_not()
  csum = _fast_cumsum_2d(above.int() * 65536 + eq_mask.int())
  above_rank = (csum // 65536) - 1
  above_total = csum[:, -1:] // 65536
  eq_rank = (csum % 65536) - 1
  slot_idx = above.where(above_rank, above_total + eq_rank)
  k_int = int(m_slots) if k_f is None else k_f.cast(dtypes.int32)
  sel_mask = above | (eq_mask & (slot_idx < k_int))
  slots = Tensor.arange(m_slots, dtype=dtypes.int32).reshape(1, m_slots, 1)
  l_ids = Tensor.arange(L, dtype=dtypes.int32).reshape(1, 1, L)
  if Device.canonicalize(slots.device) != Device.canonicalize(dev):
    slots = slots.to(dev)
    l_ids = l_ids.to(dev)
  hit = sel_mask.unsqueeze(1) & (slot_idx.unsqueeze(1) == slots)
  return (hit.int() * l_ids).sum(-1).contiguous()


def _compact_filtered_probs_gpu(
  logits_2d: Tensor,
  inv_temp: Tensor,
  top_k_f: Tensor,
  top_p_f: Tensor,
  *,
  m_slots: int = 32,
  has_top_p: bool = True,
) -> tuple[Tensor, Tensor]:
  """100% MATHEMATICALLY EXACT sparse (top_k, top_p) distribution in (N, m_slots) using 1 full-vocab read!

  Theorem (pigeonhole principle): partitioning V into n_blks blocks of 243 and keeping the m_slots
  blocks with the largest block-max is guaranteed to contain 100% of global top-K for all K <= m_slots,
  regardless of token clustering. All subsequent top_k, softmax, exact M x M pairwise top_p,
  categorical sampling, and Leviathan residual verification operate on <=31 KB / 128 B in L1 cache!
  """
  N, V = int(logits_2d.shape[0]), int(logits_2d.shape[1])
  dev = logits_2d.device
  blk_size = 243 if V >= 1024 else max(1, (V + m_slots - 1) // m_slots)
  n_blks = (V + blk_size - 1) // blk_size
  fracs = (Tensor.arange(1, 65, dtype=dtypes.float32) * (1.0 / 65.0)).reshape(1, 64, 1)
  row_idx = Tensor.arange(N, dtype=dtypes.int32).reshape(N, 1)
  if Device.canonicalize(fracs.device) != Device.canonicalize(dev):
    fracs = fracs.to(dev)
    row_idx = row_idx.to(dev)

  x = logits_2d.float()
  if n_blks > m_slots:
    pad = n_blks * blk_size - V
    x_pad = x.pad(((0, 0), (0, pad)), value=-1e30) if pad else x
    x_blk = x_pad.reshape(N, n_blks, blk_size)
    bmax = x_blk.max(-1).contiguous()
    blk_ids = _select_top_m_lean(bmax, m_slots, n_passes=2, fracs=fracs)
    cand_logits = x_blk[row_idx, blk_ids].reshape(N, m_slots * blk_size)
    offs = Tensor.arange(blk_size, dtype=dtypes.int32).reshape(1, 1, blk_size)
    if Device.canonicalize(offs.device) != Device.canonicalize(dev):
      offs = offs.to(dev)
    cand_ids_virt = (blk_ids.unsqueeze(-1) * blk_size + offs).reshape(N, m_slots * blk_size)
    cand_logits = (cand_ids_virt < V).where(cand_logits, -1e30).contiguous()
    pos_m = _select_top_m_lean(cand_logits, m_slots, k_f=top_k_f, n_passes=3, fracs=fracs)
    top_logits = cand_logits[row_idx, pos_m]
    blk_i = pos_m // blk_size
    off_i = pos_m % blk_size
    raw_ids = blk_ids[row_idx, blk_i] * blk_size + off_i
  else:
    pos_m = _select_top_m_lean(x, m_slots, k_f=top_k_f, n_passes=3, fracs=fracs)
    top_logits = x[row_idx, pos_m]
    raw_ids = pos_m

  slot_1d = Tensor.arange(m_slots, dtype=dtypes.int32).reshape(1, m_slots)
  if Device.canonicalize(slot_1d.device) != Device.canonicalize(dev):
    slot_1d = slot_1d.to(dev)
  valid_m = (slot_1d < top_k_f.cast(dtypes.int32)) & (raw_ids < V)
  top_ids = valid_m.where(raw_ids, -1).contiguous()

  z_max = valid_m.where(top_logits, -1e30).max(-1, keepdim=True)
  z = (top_logits - z_max) * inv_temp
  exps = valid_m.where(z.exp(), 0.0)
  probs = exps / exps.sum(-1, keepdim=True).maximum(1e-30)

  if has_top_p:
    p_i = probs.unsqueeze(-1)
    p_j = probs.unsqueeze(-2)
    si = slot_1d.reshape(1, m_slots, 1)
    sj = slot_1d.reshape(1, 1, m_slots)
    strictly_before = (p_j > p_i) | ((p_j == p_i) & (sj < si))
    cdf_before = strictly_before.where(p_j, 0.0).sum(-1)
    kept = (valid_m & ((cdf_before < top_p_f) | (cdf_before <= 0.0))).where(probs, 0.0)
    probs = kept / kept.sum(-1, keepdim=True).maximum(1e-30)

  return top_ids.contiguous(), probs.contiguous()


def _gpu_categorical_compact(ids_1d: Tensor, probs_1d: Tensor, u_scalar: Tensor) -> Tensor:
  """Exact 1-kernel inverse-CDF categorical sample from compact (M,) sparse distribution (M <= 64)."""
  m = int(probs_1d.numel())
  dev = probs_1d.device
  p = probs_1d.float()
  cdf = p.cumsum(-1)
  total = cdf[-1]
  cut = total * u_scalar.float()
  arange_m = Tensor.arange(m, dtype=dtypes.int32)
  if Device.canonicalize(arange_m.device) != Device.canonicalize(dev):
    arange_m = arange_m.to(dev)
  last_pos = ((p > 0.0).int() * arange_m).max()
  slot = (cdf <= cut).int().sum().minimum(last_pos)
  return ids_1d[slot].cast(dtypes.int32).contiguous()


def _embed_tokens(model: Transformer, tokens: Tensor) -> Tensor:
  if hasattr(model, "_packed_tok_embd"):
    raw_2d, typ, dim, out_dev = model._packed_tok_embd
    t = tokens if tokens.device == raw_2d.device else tokens.to(raw_2d.device)
    rows = raw_2d[t]
    e = ggml_data_to_tensor(rows.flatten(), prod(t.shape) * dim, typ).reshape(*t.shape, dim)
    return (e if e.device == out_dev else e.to(out_dev)).float()
  t = tokens if tokens.device == model.token_embd.weight.device else tokens.to(model.token_embd.weight.device)
  return model.token_embd(t).float()


def _project_logits(model: Transformer, x: Tensor, out_device: str) -> Tensor:
  # x: (B, T, dim) -> logits: (B, T, padded_vocab_size) with padded columns masked to -inf
  logits = model.output(model.output_norm(x))
  if logits.device != out_device:
    logits = logits.to(out_device)
  if (cap := model.config.logit_softcap):
    logits = (logits / cap).tanh() * cap
  if (pad := int(logits.shape[-1]) - model.config.vocab_size) > 0:
    logits = logits[..., :model.config.vocab_size].pad(
      ((0, 0),) * (logits.ndim - 1) + ((0, pad),), value=float("-inf")
    )
  return logits


@functools.cache
def _uir_has_native_sdot4_t23() -> bool:
  """Return True if tinygrad's amd_gemv_quant_f32.uir natively dispatches sdot4_quant for T=2,3 (no pad-to-4 needed!)."""
  try:
    import tinygrad.llm.model as _lm
    uir = pathlib.Path(_lm.__file__).resolve().parent / "kernels" / "amd_gemv_quant_f32.uir"
    return uir.is_file() and ("%7227 = cmplt %7226 2" in uir.read_text(encoding="utf-8"))
  except Exception:
    return False


@contextlib.contextmanager
def _pad_sdot4_context(enabled: bool):
  """Pad 2 <= T <= 3 large dense Linear inputs to T=4 -> sdot4_quant (auto-skipped if UIR has native T=2,3!)."""
  if not enabled or _uir_has_native_sdot4_t23():
    yield
    return
  orig = Linear._custom_quant

  def _padded_custom_quant(self: Linear, x: Tensor, target: tuple[int, ...]) -> Tensor | None:
    if (
      self.groups == 1
      and isinstance(x.numel(), int)
      and x.ndim >= 2
      and self.in_features >= 512
      and self.out_features * self.in_features >= 512 * 2048
    ):
      x_toks = int(prod(x.shape[:-1]))
      if 2 <= x_toks <= 3:
        if target[0] == 11 and self.ggml_type is not None:
          try:
            from hcq_lab import rdna3_dense_t3 as _dt3
            if _dt3.can_dense_t3(self.ggml_type, self.out_features, self.in_features, x_toks, target[0]):
              return orig(self, x, target)
          except ImportError:
            pass
        x2d = x.reshape(x_toks, self.in_features)
        x4 = x2d.pad(((0, 4 - x_toks), (0, 0)))
        out4 = orig(self, x4, target)
        if out4 is not None:
          return out4[:x_toks].reshape(*x.shape[:-1], self.out_features)
    return orig(self, x, target)

  Linear._custom_quant = _padded_custom_quant  # type: ignore[method-assign]
  try:
    yield
  finally:
    Linear._custom_quant = orig  # type: ignore[method-assign]


def _default_mtp_expert_device(model: Transformer, primary_dev: str) -> tuple[str, bool]:
  """Match the trunk's tail MoE expert placement (e.g. AMD:1 host=True on no-plastic)."""
  for blk in reversed(model.blk):
    if hasattr(blk, "ffn_down_exps"):
      edev = blk.ffn_down_exps.weight.device
      if isinstance(edev, str) and edev != primary_dev:
        use_host = edev.startswith("AMD:") and edev != primary_dev
        return (edev, use_host)
      break
  return (primary_dev, False)


def _load_raw_entry(data: Tensor, dev: str, use_host: bool, name: str) -> tuple[Tensor, str, bool]:
  dev = Device.canonicalize(dev)
  if use_host:
    try:
      buf = Buffer(dev, data.nbytes(), options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True)
      tmp = data.to("CPU").realize()
      buf.host.mv[:] = tmp._buffer().as_memoryview(allow_zero_copy=True)
      del tmp
      return Tensor(UOp.from_buffer(buf, dtypes.uint8)), dev, True
    except BlockingIOError:
      print(f"[MTP] KFD pin EAGAIN on {name} ({data.nbytes()/1048576:.1f} MiB) -> falling back to CPU", flush=True)
      return data.to("CPU").realize(), "CPU", False
  return data.to(dev).realize(), dev, False


def _load_nommap_file_entry(f, off: int, nbytes: int, dev: str, use_host: bool, name: str) -> tuple[Tensor, str, bool]:
  """Read a tensor directly from an unbuffered file into target Buffer without mmap/DISK/io_uring."""
  dev = Device.canonicalize(dev)
  f.seek(off)

  def _read_exact(mv):
    pos = 0
    total = len(mv)
    while pos < total:
      r = f.readinto(mv[pos:])
      if not r:
        raise EOFError(f"unexpected EOF reading {name}")
      pos += r

  if dev == "CPU":
    buf = Buffer("CPU", nbytes, options=BufferSpec(nolru=True), preallocate=True)
    _read_exact(buf.host.mv)
    return Tensor(UOp.from_buffer(buf, dtypes.uint8)), "CPU", False
  if use_host:
    try:
      buf = Buffer(dev, nbytes, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True)
      _read_exact(buf.host.mv)
      return Tensor(UOp.from_buffer(buf, dtypes.uint8)), dev, True
    except BlockingIOError:
      print(f"[MTP] KFD pin EAGAIN on {name} ({nbytes/1048576:.1f} MiB) -> falling back to CPU", flush=True)
      f.seek(off)
      buf = Buffer("CPU", nbytes, options=BufferSpec(nolru=True), preallocate=True)
      _read_exact(buf.host.mv)
      return Tensor(UOp.from_buffer(buf, dtypes.uint8)), "CPU", False
  buf = Buffer(dev, nbytes, options=BufferSpec(host=False, cpu_access=True, nolru=True), preallocate=True)
  _read_exact(buf.host.mv)
  return Tensor(UOp.from_buffer(buf, dtypes.uint8)), dev, False


@function(precompile=True)
def _copy_state_buf(dst: Tensor, src: Tensor) -> Tensor:
  """Copy src -> dst in place, returning a 4-byte scalar AFTER anchor (avoids 2 MiB output copy!)."""
  copied = dst.uop.after(dst.uop.store(src.to(dst.device).uop))
  return Tensor(copied).reshape(-1)[:1].contiguous()


def _attend_fast_qsa(
  block: TransformerBlock,
  x: Tensor,
  start_pos: StartPos,
  *,
  last_only: bool = False,
) -> tuple[Tensor, Tensor | None]:
  """Exact QSA attention when pos + T <= top_k (2048): skips Indexer's 55-stage bitonic topk sort!

  Updates `indexer.cache_kg` (1 tiny matmul + store) so if generation ever exceeds top_k=2048,
  the full Indexer path reads exact keys for positions 0..2047.

  When `last_only=True` (used by blk.40 MTP step on T >= 1 catch-up + anchor tokens):
    - Updates `cache_kv` and `indexer.cache_kg` for ALL T positions.
    - Computes `attn_q`, SDPA (`amd_flash_decode` on AMD!), `attn_output_gate`, and `attn_output`
      ONLY for the final token `x[:, -1:]` -> output shape `(B, 1, D)`.
  """
  idx = block.indexer
  kv_dev = block.cache_kv.device
  cross_dev = isinstance(x.device, str) and isinstance(kv_dev, str) and Device.canonicalize(kv_dev) != Device.canonicalize(x.device)
  freqs_kv = getattr(block, "_kv_freqs_cis", None)

  kg_done: Tensor | None = None
  if idx is not None and block.config.max_context > idx.idx.top_k and hasattr(idx, "cache_kg"):
    if idx.idx.qsa and hasattr(idx, "cache_kp") and len(start_pos) == 1:
      kg_done = idx.update_qsa_cache(x, start_pos, block.freqs_cis, freqs_kv=freqs_kv)
    else:
      k_idx = idx.attn_k(x) if idx.idx.qsa else idx.k_norm(idx.attn_k(x))
      if cross_dev:
        k_idx = k_idx.half().to(kv_dev)
      kg_done = _update_cache(idx.cache_kg, k_idx, start_pos, 1)

  if not last_only:
    # Chain kg_done on kv_dev inside _attention BEFORE transferring attn back to x.device (0 extra cross-GPU sync!)
    attn_out = block._attention(x, start_pos, idx_mask=None, extra_kv_dep=kg_done)
    return attn_out, None

  cfg = block.config
  B, T, _ = x.shape
  x_last = x[:, -1:]
  q_raw = block.attn_q(x_last)
  k_raw, v_raw = block.attn_k(x), block.attn_v(x)
  _fused_qk = False
  if (
    B == 1 and not cross_dev and len(start_pos) == 1
    and cfg.qk_norm == cfg.head_dim
    and hasattr(block, "attn_q_norm") and block.attn_q_norm.weight is not None
    and hasattr(block, "attn_k_norm") and block.attn_k_norm.weight is not None
    and isinstance(T, int) and 1 <= T <= 8 and block.freqs_cis.ndim == 2
  ):
    try:
      from hcq_lab.amd_fused_microkernels import can_amd_qsa_qk_norm_rope_kv, run_amd_qsa_qk_norm_rope_kv
      if can_amd_qsa_qk_norm_rope_kv(
        kv_dev, cfg.n_heads, cfg.n_kv_heads, 1, T, cfg.head_dim,
        cfg.rope_dim, int(block.freqs_cis.shape[-1]), cfg.rope_interleave,
      ):
        q_kv, cache_kv_after = run_amd_qsa_qk_norm_rope_kv(
          q_raw, k_raw, v_raw, block.attn_q_norm.weight, block.attn_k_norm.weight,
          block.freqs_cis, block.cache_kv, start_pos[0],
          H=cfg.n_heads, H_KV=cfg.n_kv_heads, D=cfg.head_dim,
          rope_dim=cfg.rope_dim, eps=cfg.norm_eps,
          has_gate=bool(cfg.attn_output_gate), rope_interleave=cfg.rope_interleave,
        )
        sinks_kv = block.attn_sinks["weight"] if hasattr(block, "attn_sinks") else None
        assigned_kv = cache_kv_after.transpose(0, 1)
        _fused_qk = True
    except ImportError:
      pass

  if not _fused_qk:
    q, k, v = q_raw, k_raw, v_raw
    if cfg.qk_norm and cfg.qk_norm != cfg.head_dim:
      q, k = block.attn_q_norm(q), block.attn_k_norm(k)
    if cfg.attn_output_gate:
      qg = q.reshape(B, 1, cfg.n_heads, 2, cfg.head_dim)
      q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(B, 1, cfg.n_heads * cfg.head_dim)
    q = q.reshape(B, 1, cfg.n_heads, cfg.head_dim).transpose(1, 2)       # (B, H, 1, Hd)
    k = k.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)    # (B, KvH, T, Hd)
    v = v.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)    # (B, KvH, T, Hd)
    if cfg.qk_norm == cfg.head_dim:
      q, k = block.attn_q_norm(q), block.attn_k_norm(k)

    freqs_k = Tensor.stack(*(block.freqs_cis[p : p + T] for p in start_pos))
    freqs_q = freqs_k[:, -1:]
    q = apply_rope(q[..., : cfg.rope_dim], freqs_q, cfg.rope_interleave).cat(q[..., cfg.rope_dim :], dim=-1)
    k = apply_rope(k[..., : cfg.rope_dim], freqs_k, cfg.rope_interleave).cat(k[..., cfg.rope_dim :], dim=-1)

    if cross_dev:
      q_kv, k_kv, v_kv = q.half().to(kv_dev), k.half().to(kv_dev), v.half().to(kv_dev)
      sinks_kv = getattr(block, "_attn_sinks_kv", None)
      if sinks_kv is None and hasattr(block, "attn_sinks"):
        sinks_kv = block.attn_sinks["weight"].float().to(kv_dev).contiguous()
    else:
      q_kv, k_kv, v_kv = q, k, v
      sinks_kv = block.attn_sinks["weight"] if hasattr(block, "attn_sinks") else None

    assigned_kv, cache_kv_after = _update_kv_cache_maybe_q8(block.cache_kv, k_kv, v_kv, start_pos)

  attn: Tensor | None = None
  _gate_fused = False
  if not cfg.sliding_window and len(start_pos) == 1 and isinstance(T, int):
    try:
      from rdna3_sparse_flash_decode import can_sparse_flash_decode, run_rdna3_qsa_flash_decode
      if can_sparse_flash_decode(kv_dev, cfg.n_heads, cfg.n_kv_heads, 1, cfg.head_dim):
        sp_last = start_pos[0] + (T - 1) if T > 1 else start_pos[0]
        _can_fuse_gate = bool(cfg.attn_output_gate and not cross_dev and q_raw.dtype == dtypes.float32)
        attn = run_rdna3_qsa_flash_decode(
          q_kv, cache_kv_after, sp_last, sink_bias=sinks_kv, dense_mode=True,
          gate_qg=q_raw if _can_fuse_gate else None,
        )
        _gate_fused = _can_fuse_gate
    except ImportError:
      pass

  if (
    attn is None
    and not cfg.sliding_window
    and not hasattr(block, "attn_sinks")
    and len(start_pos) == 1
    and isinstance(T, int)
    and block.cache_kv.dtype != dtypes.uint8
    and (target := _amd_target(kv_dev)) is not None
  ):
    kv, sp = assigned_kv.transpose(0, 1), start_pos[0]
    q_in = q_kv.half()
    q_shard = tuple(int(d) for d in q_in.uop.max_shard_shape)
    sh_b, sh_h, sh_m, D = q_shard
    _, _, sh_hkv, N_phys, _ = (int(d) for d in kv.uop.max_shard_shape)
    q_axis = q_in.uop.axis
    valid_kv = sp if isinstance(sp, UOp) else UOp.const(int(sp))
    if (
      sh_m == 1
      and D % 64 == 0
      and 1 <= D <= 512
      and 1 <= (group := sh_h // sh_hkv) <= 8
      and N_phys % 64 == 0
    ):
      attn = _run_kernel(
        "amd_flash_decode",
        q_shard,
        q_in.device,
        q_in,
        kv,
        valid_kv,
        axis=q_axis,
        B=sh_b,
        H_KV=sh_hkv,
        G=group,
        d_blks=D // 64,
        n_blks=N_phys // 64,
        C=min(max(8, 64 // (sh_b * sh_hkv)), 64, ceildiv(N_phys, 64)),
        valid_kv_offset=T,
        arch=target[0],
      )

  if attn is None:
    pref = _cache_prefix(assigned_kv, start_pos, T, 3).transpose(0, 1)
    if pref.dtype == dtypes.uint8:
      pref = _dequant_kv_q8_tensor(pref, cfg.head_dim)
    k_all, v_all = pref[0], pref[1]
    # Single query is at the last position (sp + T - 1), so all sp + T keys are strictly causal -> mask=None!
    attn = sink_attention(
      q_kv,
      k_all,
      v_all,
      None,
      sinks_kv.reshape(1, -1, 1, 1) if sinks_kv is not None else None,
    )

  if _gate_fused:
    if kg_done is not None:
      attn = Tensor(attn.uop.after(kg_done.uop))
    return block.attn_output(attn), None
  if kg_done is not None:
    attn = Tensor(attn.contiguous().uop.after(kg_done.uop))
  if cross_dev:
    attn = attn.cast(x.dtype).to(x.device)
  attn = attn.transpose(1, 2).reshape(B, 1, -1)
  if cfg.attn_output_gate and _fused_qk:
    gate = q_raw.reshape(B, 1, cfg.n_heads, 2, cfg.head_dim)[:, :, :, 1, :].reshape(B, 1, cfg.n_heads * cfg.head_dim)
  attn_out = block.attn_output(attn if not cfg.attn_output_gate else (attn * gate.sigmoid()))
  return attn_out, None


def _qsa_block_fast(
  block: TransformerBlock,
  x: Tensor,
  start_pos: StartPos,
  tokens: Tensor | None,
  pre: Tensor | None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
  """TransformerBlock forward skipping Indexer's bitonic sort when pos + T <= top_k."""
  block._init_state(x)
  tok_arg = tokens if hasattr(block, "ffn_gate_tid2eid") else None

  @function(precompile=True, allow_implicit=True)
  def _run(x_: Tensor, sp_: StartPos, toks_: Tensor | None) -> Tensor:
    res_attn = block.hc_attn if block.config.hc is not None else (lambda xs, sub, p: (xs + (r := sub(xs))[0], r[1], p))
    res_ffn = block.hc_ffn if block.config.hc is not None else (lambda xs, sub, p: (xs + (r := sub(xs))[0], r[1], p))
    x_, _, _ = res_attn(x_, lambda h: _attend_fast_qsa(block, block.attn_norm(h), sp_), None)
    out_, _, _ = res_ffn(x_, lambda h: (block._feed_forward(block.ffn_norm(h), toks_), None), None)
    return out_.contiguous()

  return _run(x, start_pos, tok_arg), None, pre


def _compact_picked_2level(picked: Tensor, k_pools: int) -> Tensor:
  """Exact O(k_pools * (P/64 + 64)) 2-level prefix-sum inverse compaction: (B, T, P) bool -> (B, T, k_pools) int32.

  Strictly ascending pool indices with zero scatter/atomics/conflicts (~0.15 MB in L2 cache).
  """
  B, T, P = picked.shape
  w = 64
  pad = -P % w
  pi = picked.int()
  pp = pi.pad((0, pad)) if pad else pi
  n_chunks = int(pp.shape[-1]) // w
  chunks = pp.reshape(B, T, n_chunks, w)
  csums = chunks.sum(-1).contiguous()
  c_end = csums.cumsum(-1).contiguous()           # (B, T, n_chunks)
  cprev = (c_end - csums).contiguous()            # (B, T, n_chunks)
  local = chunks.cumsum(-1).contiguous()          # (B, T, n_chunks, w)
  r = Tensor.arange(k_pools, dtype=dtypes.int32).reshape(1, 1, k_pools, 1)
  if Device.canonicalize(r.device) != Device.canonicalize(picked.device):
    r = r.to(picked.device)
  c = (c_end.unsqueeze(-2) <= r).sum(-1).clip(0, n_chunks - 1).cast(dtypes.int32).contiguous()
  cprev_c = cprev.gather(2, c)
  rem_r = (r.squeeze(-1) - cprev_c).unsqueeze(-1)
  local_c = local.gather(2, c.unsqueeze(-1).expand(B, T, k_pools, w))
  j = (local_c <= rem_r).sum(-1).clip(0, w - 1).cast(dtypes.int32)
  return (c * w + j).clip(0, P - 1).contiguous()


def _attend_sparse_qsa(
  block: TransformerBlock,
  x: Tensor,
  start_pos: StartPos,
  qsa_tails: tuple[UOp | int, ...],
  *,
  last_only: bool = False,
) -> tuple[Tensor, Tensor | None]:
  """Exact O(top_k) sparse QSA attention when pos >= top_k (2048): gathers ONLY the 512 selected pools + tail pool
  into a compact 4.3 MiB L3-resident KV buffer and runs `amd_flash_decode` (constant O(1) memory up to 32K ctx!).

  When `last_only=True` (blk.40 MTP step), updates cache_kv/cache_kg/cache_kp for all T tokens but runs
  attn_q, Indexer query/scoring/topk, kv_513 gather, amd_flash_decode, and attn_output ONLY for x[:, -1:].
  """
  cfg = block.config
  idx_mod = unwrap(block.indexer)
  idx = idx_mod.idx
  B, T, _ = x.shape
  kpool = idx.kpool
  k_pools = idx.top_k // kpool
  assert isinstance(T, int) and len(start_pos) == 1
  sp = start_pos[0]

  kv_dev = block.cache_kv.device
  cross_dev = isinstance(x.device, str) and isinstance(kv_dev, str) and Device.canonicalize(kv_dev) != Device.canonicalize(x.device)
  freqs_kv = getattr(block, "_kv_freqs_cis", None)

  # 1. Incremental cache_kp update + exact top-k complete pool selection (returns picked, kp_done on kv_dev!)
  picked, kp_done = idx_mod.qsa_picked_pools(x, x, start_pos, block.freqs_cis, last_only=last_only, freqs_kv=freqs_kv)
  P = int(picked.shape[-1])
  T_q = 1 if last_only else T
  assert len(qsa_tails) == T_q

  # 2. QKV projection + RoPE on x.device -> single transfer to kv_dev -> cache_kv update on kv_dev
  x_q = x[:, -1:] if last_only else x
  q_raw, k_raw, v_raw = block.attn_q(x_q), block.attn_k(x), block.attn_v(x)
  _fused_qk = False
  if (
    B == 1 and not cross_dev and len(start_pos) == 1
    and cfg.qk_norm == cfg.head_dim
    and hasattr(block, "attn_q_norm") and block.attn_q_norm.weight is not None
    and hasattr(block, "attn_k_norm") and block.attn_k_norm.weight is not None
    and isinstance(T, int) and isinstance(T_q, int) and 1 <= T_q <= T <= 8
    and block.freqs_cis.ndim == 2
  ):
    try:
      from hcq_lab.amd_fused_microkernels import can_amd_qsa_qk_norm_rope_kv, run_amd_qsa_qk_norm_rope_kv
      if can_amd_qsa_qk_norm_rope_kv(
        kv_dev, cfg.n_heads, cfg.n_kv_heads, T_q, T, cfg.head_dim,
        cfg.rope_dim, int(block.freqs_cis.shape[-1]), cfg.rope_interleave,
      ):
        q_kv, cache_kv_after = run_amd_qsa_qk_norm_rope_kv(
          q_raw, k_raw, v_raw, block.attn_q_norm.weight, block.attn_k_norm.weight,
          block.freqs_cis, block.cache_kv, start_pos[0],
          H=cfg.n_heads, H_KV=cfg.n_kv_heads, D=cfg.head_dim,
          rope_dim=cfg.rope_dim, eps=cfg.norm_eps,
          has_gate=bool(cfg.attn_output_gate), rope_interleave=cfg.rope_interleave,
        )
        sinks_kv = block.attn_sinks["weight"] if hasattr(block, "attn_sinks") else None
        assigned_kv = cache_kv_after.transpose(0, 1)
        _fused_qk = True
    except ImportError:
      pass

  if not _fused_qk:
    q, k, v = q_raw, k_raw, v_raw
    if cfg.qk_norm and cfg.qk_norm != cfg.head_dim:
      q, k = block.attn_q_norm(q), block.attn_k_norm(k)
    if cfg.attn_output_gate:
      qg = q.reshape(B, T_q, cfg.n_heads, 2, cfg.head_dim)
      q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(B, T_q, cfg.n_heads * cfg.head_dim)
    q = q.reshape(B, T_q, cfg.n_heads, cfg.head_dim).transpose(1, 2)       # (B, H, T_q, Hd)
    k = k.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)      # (B, KvH, T, Hd)
    v = v.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)      # (B, KvH, T, Hd)
    if cfg.qk_norm == cfg.head_dim:
      q, k = block.attn_q_norm(q), block.attn_k_norm(k)

    freqs_k = Tensor.stack(*(block.freqs_cis[p : p + T] for p in start_pos))
    freqs_q = freqs_k[:, -1:] if last_only else freqs_k
    q = apply_rope(q[..., : cfg.rope_dim], freqs_q, cfg.rope_interleave).cat(q[..., cfg.rope_dim :], dim=-1)
    k = apply_rope(k[..., : cfg.rope_dim], freqs_k, cfg.rope_interleave).cat(k[..., cfg.rope_dim :], dim=-1)

    if cross_dev:
      q_kv, k_kv, v_kv = q.half().to(kv_dev), k.half().to(kv_dev), v.half().to(kv_dev)
      sinks_kv = getattr(block, "_attn_sinks_kv", None)
      if sinks_kv is None and hasattr(block, "attn_sinks"):
        sinks_kv = block.attn_sinks["weight"].float().to(kv_dev).contiguous()
    else:
      q_kv, k_kv, v_kv = q, k, v
      sinks_kv = block.attn_sinks["weight"] if hasattr(block, "attn_sinks") else None

    assigned_kv, cache_kv_after = _update_kv_cache_maybe_q8(block.cache_kv, k_kv, v_kv, start_pos)

  # 3. Direct-indexed RDNA3 T=1..6 union-masked Flash-Decode (0 gather buffer, fused tail OR + fused gate!)
  attn_kv: Tensor | None = None
  _gate_fused = False
  if not cfg.sliding_window and kpool == 4:
    try:
      from rdna3_sparse_flash_decode import (
        build_union_pools_and_mask,
        can_sparse_flash_decode,
        run_rdna3_qsa_flash_decode,
      )
      if can_sparse_flash_decode(kv_dev, cfg.n_heads, cfg.n_kv_heads, T_q, cfg.head_dim):
        sp_q = (sp + (T - 1) if T > 1 else sp) if last_only else sp
        # u_max = T_q * (k_pools + 1) guarantees 100% lossless union; kernel breaks immediately at p < 0 (~530 pools)!
        u_max = min(P, T_q * (k_pools + 1))
        union_pools, tok_mask = build_union_pools_and_mask(picked, u_max, tail_start_pos=sp_q, kpool=kpool)
        _can_fuse_gate = bool(cfg.attn_output_gate and not cross_dev and q_raw.dtype == dtypes.float32)
        attn_kv = run_rdna3_qsa_flash_decode(
          q_kv,
          cache_kv_after,
          sp_q,
          union_pools=union_pools,
          tok_mask=tok_mask,
          sink_bias=sinks_kv,
          dense_mode=False,
          gate_qg=q_raw if _can_fuse_gate else None,
        )
        _gate_fused = _can_fuse_gate
    except ImportError:
      pass

  # 4. Fallback path (CPU / non-RDNA3 / QWEN4_SPARSE_FLASH_DECODE=0): compact 512 pools + tail + gather
  if attn_kv is None:
    sel_k = _compact_picked_2level(picked.squeeze(1), k_pools)
    if last_only:
      p_tail = ((Tensor(sp, device=kv_dev) + T) // kpool).clip(0, P - 1).reshape(1, 1, 1).cast(dtypes.int32)
    else:
      p_tail = ((Tensor(sp, device=kv_dev) + Tensor.arange(T) + 1) // kpool).clip(0, P - 1).reshape(1, T, 1).cast(dtypes.int32)
    sel_all = sel_k.cat(p_tail.expand(B, T_q, 1), dim=-1).contiguous()  # (B, T_q, k_pools + 1)

    kv_row_d = int(assigned_kv.shape[-1])
    kv_pools = assigned_kv.transpose(0, 1).reshape(2, B, cfg.n_kv_heads, P, kpool, kv_row_d)
    n_sparse = (k_pools + 1) * kpool
    N_phys = round_up(n_sparse, 64)
    pad_kv = N_phys - n_sparse
    target = _amd_target(kv_dev)
    use_flash = (
      target is not None
      and not cfg.sliding_window
      and not hasattr(block, "attn_sinks")
      and cfg.head_dim % 64 == 0
      and 1 <= cfg.head_dim <= 512
      and 1 <= (cfg.n_heads // cfg.n_kv_heads) <= 8
    )
    q_in = q_kv.half() if use_flash else q_kv
    q_shard_1 = (int(B), cfg.n_heads, 1, cfg.head_dim)
    c_splits = min(max(8, 64 // (int(B) * cfg.n_kv_heads)), 64, ceildiv(N_phys, 64))

    outs: list[Tensor] = []
    for t in range(T_q):
      idx_t = sel_all[:, t].reshape(1, B, 1, k_pools + 1, 1, 1).expand(2, B, cfg.n_kv_heads, k_pools + 1, kpool, kv_row_d)
      kv_t = kv_pools.gather(3, idx_t).reshape(2, B, cfg.n_kv_heads, n_sparse, kv_row_d)
      if kv_t.dtype == dtypes.uint8:
        kv_t = _dequant_kv_q8_tensor(kv_t, cfg.head_dim)
      tv = qsa_tails[t]
      if use_flash:
        if pad_kv:
          kv_t = kv_t.pad((0, 0, 0, pad_kv))
        kv_t = kv_t.contiguous()
        valid_kv = tv if isinstance(tv, UOp) else UOp.const(int(tv))
        out_t = _run_kernel(
          "amd_flash_decode",
          q_shard_1,
          q_in.device,
          q_in[:, :, t : t + 1, :].contiguous(),
          kv_t,
          valid_kv,
          axis=q_in.uop.axis,
          B=int(B),
          H_KV=cfg.n_kv_heads,
          G=cfg.n_heads // cfg.n_kv_heads,
          d_blks=cfg.head_dim // 64,
          n_blks=N_phys // 64,
          C=c_splits,
          valid_kv_offset=idx.top_k,
          arch=target[0],
        )
        assert out_t is not None
      else:
        valid_len = (Tensor(tv, device=kv_dev) if isinstance(tv, UOp) else Tensor(int(tv), device=kv_dev)) + idx.top_k
        mask_t = (Tensor.arange(n_sparse) < valid_len).where(0.0, -math.inf).reshape(1, 1, 1, n_sparse).cast(q_kv.dtype)
        out_t = sink_attention(
          q_kv[:, :, t : t + 1, :],
          kv_t[0],
          kv_t[1],
          mask_t,
          sinks_kv.reshape(1, -1, 1, 1) if sinks_kv is not None else None,
        )
      outs.append(out_t)
    attn_kv = outs[0] if T_q == 1 else Tensor.cat(*outs, dim=2)

  # Chain kp_done on kv_dev BEFORE moving attn back to x.device (single cross-GPU hop!)
  if _gate_fused:
    attn_kv = Tensor(attn_kv.uop.after(kp_done.uop))
    return block.attn_output(attn_kv), None
  attn_kv = Tensor(attn_kv.contiguous().uop.after(kp_done.uop))
  attn = (attn_kv.cast(x.dtype).to(x.device) if cross_dev else attn_kv).transpose(1, 2).reshape(B, T_q, -1)
  if cfg.attn_output_gate and _fused_qk:
    gate = q_raw.reshape(B, T_q, cfg.n_heads, 2, cfg.head_dim)[:, :, :, 1, :].reshape(B, T_q, cfg.n_heads * cfg.head_dim)
  attn_out = block.attn_output(attn if not cfg.attn_output_gate else (attn * gate.sigmoid()))
  return attn_out, None


def _qsa_block_sparse(
  block: TransformerBlock,
  x: Tensor,
  start_pos: StartPos,
  qsa_tails: tuple[UOp, ...],
  tokens: Tensor | None,
  pre: Tensor | None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
  """TransformerBlock forward using O(top_k) sparse QSA + amd_flash_decode for pos >= top_k."""
  block._init_state(x)
  tok_arg = tokens if hasattr(block, "ffn_gate_tid2eid") else None

  @function(precompile=True, allow_implicit=True)
  def _run(x_: Tensor, sp_: StartPos, tails_: tuple[UOp, ...], toks_: Tensor | None) -> Tensor:
    res_attn = block.hc_attn if block.config.hc is not None else (lambda xs, sub, p: (xs + (r := sub(xs))[0], r[1], p))
    res_ffn = block.hc_ffn if block.config.hc is not None else (lambda xs, sub, p: (xs + (r := sub(xs))[0], r[1], p))
    x_, _, _ = res_attn(x_, lambda h: _attend_sparse_qsa(block, block.attn_norm(h), sp_, tails_), None)
    out_, _, _ = res_ffn(x_, lambda h: (block._feed_forward(block.ffn_norm(h), toks_), None), None)
    return out_.contiguous()

  return _run(x, start_pos, qsa_tails, tok_arg), None, pre


def _attend_sparse_qsa_prefill(
  block: TransformerBlock,
  x: Tensor,
  start_pos: StartPos,
) -> tuple[Tensor, Tensor | None]:
  """Exact O(top_k) zero-scratch RDNA3 sparse QSA prefill for pos + T > top_k (eliminates 3.11 GB Q@K^T!)."""
  cfg = block.config
  idx_mod = unwrap(block.indexer)
  B, T, _ = x.shape
  assert len(start_pos) == 1
  kv_dev = block.cache_kv.device
  cross_dev = isinstance(x.device, str) and isinstance(kv_dev, str) and Device.canonicalize(kv_dev) != Device.canonicalize(x.device)
  freqs_kv = getattr(block, "_kv_freqs_cis", None)

  # 1. Incremental cache_kp update + exact top-k complete pool selection (no 32K idx_mask!)
  picked, kp_done = idx_mod.qsa_picked_pools(x, x, start_pos, block.freqs_cis, last_only=False, freqs_kv=freqs_kv)

  # 2. QKV projection + RoPE + cache_kv update
  q_raw, k, v = block.attn_q(x), block.attn_k(x), block.attn_v(x)
  q = q_raw
  if cfg.qk_norm and cfg.qk_norm != cfg.head_dim:
    q, k = block.attn_q_norm(q), block.attn_k_norm(k)
  if cfg.attn_output_gate:
    qg = q.reshape(B, T, cfg.n_heads, 2, cfg.head_dim)
    q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(B, T, cfg.n_heads * cfg.head_dim)
  q = q.reshape(B, T, cfg.n_heads, cfg.head_dim).transpose(1, 2)
  k = k.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
  v = v.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
  if cfg.qk_norm == cfg.head_dim:
    q, k = block.attn_q_norm(q), block.attn_k_norm(k)

  freqs_k = Tensor.stack(*(block.freqs_cis[p : p + T] for p in start_pos))
  q = apply_rope(q[..., : cfg.rope_dim], freqs_k, cfg.rope_interleave).cat(q[..., cfg.rope_dim :], dim=-1)
  k = apply_rope(k[..., : cfg.rope_dim], freqs_k, cfg.rope_interleave).cat(k[..., cfg.rope_dim :], dim=-1)

  if cross_dev:
    q_kv, k_kv, v_kv = q.half().to(kv_dev), k.half().to(kv_dev), v.half().to(kv_dev)
    sinks_kv = getattr(block, "_attn_sinks_kv", None)
    if sinks_kv is None and hasattr(block, "attn_sinks"):
      sinks_kv = block.attn_sinks["weight"].float().to(kv_dev).contiguous()
  else:
    q_kv, k_kv, v_kv = q, k, v
    sinks_kv = block.attn_sinks["weight"] if hasattr(block, "attn_sinks") else None

  _, cache_kv_after = _update_kv_cache_maybe_q8(block.cache_kv, k_kv, v_kv, start_pos)

  # 3. Single-pass RDNA3 O(top_k) sparse prefill HIP kernel (0 MiB Q@K^T scratch, handles symbolic T!)
  # Only stage host KV prefix into VRAM when N_phys <= 32768 (<=34 MiB); at 128K (136 MiB/layer),
  # full-prefix staging wastes 136 MiB VRAM scratch and causes O(N^2) PCIe traffic for sparse top-2048 reads!
  from rdna3_sparse_flash_decode import run_rdna3_qsa_sparse_prefill
  _n_phys = int(cache_kv_after.shape[3])
  _stage_env = os.environ.get("QWEN4_STAGE_HOST_KV")
  _stage_kv = (
    bool(getattr(block, "_kv_host_pinned", False))
    and ((_stage_env == "1") if _stage_env is not None else (_n_phys <= 32768))
  )
  attn_kv = run_rdna3_qsa_sparse_prefill(
    q_kv,
    cache_kv_after,
    picked,
    start_pos[0],
    sink_bias=sinks_kv,
    stage_host_kv_to_vram=_stage_kv,
  )
  if (
    cfg.attn_output_gate and not cross_dev and int(B) == 1 and isinstance(T, UOp)
    and cfg.head_dim % 32 == 0 and cfg.head_dim <= 256
    and (_amd_target(x.device) or (0,))[0] == 11
    and os.environ.get("AMD_FUSED_HC_PREFILL", "1") != "0"
  ):
    from hcq_lab.amd_fused_microkernels import run_amd_attn_gate_f16_dyn
    ag_in = run_amd_attn_gate_f16_dyn(attn_kv, q_raw, cfg.n_heads, cfg.head_dim, extra_dep=kp_done.uop)
    return block.attn_output(ag_in), None
  attn_kv = Tensor(attn_kv.contiguous().uop.after(kp_done.uop))
  attn = (attn_kv.cast(x.dtype).to(x.device) if cross_dev else attn_kv.cast(x.dtype)).transpose(1, 2).reshape(B, T, -1)
  attn_out = block.attn_output(attn if not cfg.attn_output_gate else (attn * gate.sigmoid()))
  return attn_out, None


def _qsa_block_sparse_prefill(
  block: TransformerBlock,
  x: Tensor,
  start_pos: StartPos,
  tokens: Tensor | None,
  pre: Tensor | None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
  """TransformerBlock forward using O(top_k) zero-scratch RDNA3 sparse QSA prefill for pos + T > top_k."""
  block._init_state(x)
  tok_arg = tokens if hasattr(block, "ffn_gate_tid2eid") else None

  @function(precompile=True, allow_implicit=True)
  def _run(x_: Tensor, sp_: StartPos, toks_: Tensor | None) -> Tensor:
    res_attn = block.hc_attn if block.config.hc is not None else (lambda xs, sub, p: (xs + (r := sub(xs))[0], r[1], p))
    res_ffn = block.hc_ffn if block.config.hc is not None else (lambda xs, sub, p: (xs + (r := sub(xs))[0], r[1], p))
    x_, _, _ = res_attn(x_, lambda h: _attend_sparse_qsa_prefill(block, block.attn_norm(h), sp_), None)
    out_, _, _ = res_ffn(x_, lambda h: (block._feed_forward(block.ffn_norm(h), toks_), None), None)
    return out_.contiguous()

  return _run(x, start_pos, tok_arg), None, pre


class Qwen4MTPHead:
  """Embedded blk.40 Multi-Token Prediction (MTP) head for qwen4exp.

  Shares `token_embd` and `output.weight` from the base `Transformer` (zero extra VRAM) and places
  `blk.40.ffn_*_exps.weight` (432 MiB) on host-pinned `AMD:1` (or `AMD:0 host=True` / `CPU`), so
  total RX 7600S VRAM overhead is only ~41.5 MiB (~32.5 MiB dense weights + ~9 MiB QSA KV/indexer caches).
  """

  def __init__(self, model: Transformer, device: str | None = None):
    cfg = model.config
    if cfg.hc is None or not cfg.hc.low_rank:
      raise ValueError("Qwen4MTPHead requires a qwen4exp model with low-rank GatedResidual hyper-connections")
    self.config = replace(cfg, ple=None)
    self.hc = cfg.hc.count
    self.dim = cfg.dim
    self.device = Device.canonicalize(device or _model_device(model))

    self.enorm = nn.RMSNorm(cfg.dim, cfg.norm_eps)
    self.hnorm = GroupedRMSNorm(self.hc, cfg.dim, cfg.norm_eps)
    self.eh_proj = Linear(2 * cfg.dim, cfg.dim, bias=False)
    self.block = TransformerBlock(self.config)
    self.hc_head = GatedResidual(self.config, inject=False)

    # Attached AFTER strict load_state_dict() so shared weights stay out of head's own state_dict
    self._model: Transformer | None = None
    self._runners: dict[tuple, _MTPRunner] = {}

  def _attach_model(self, model: Transformer) -> None:
    self._model = model

  @staticmethod
  def _remap_key(full_name: str, prefix: str) -> str:
    sub = full_name[len(prefix):]
    if sub.startswith("nextn."):
      remapped = sub[len("nextn."):]
      if remapped.startswith("hc_head_"):
        remapped = "hc_head." + remapped[len("hc_head_"):]
      return remapped
    remapped = re.sub(r"^(hc_attn|hc_ffn)_", r"\1.", sub)
    remapped = remapped.replace("indexer.q_proj", "indexer.attn_q_b").replace("indexer.k_proj", "indexer.attn_k")
    return "block." + remapped

  @staticmethod
  def from_gguf(
    gguf: Tensor | str | pathlib.Path,
    model: Transformer,
    *,
    device_map: Callable[[str], tuple[str, bool]] | None = None,
    expert_device: tuple[str, bool] | None = None,
    verbose: bool = True,
  ) -> Qwen4MTPHead:
    """Load blk.<num_blocks>.* MTP tensors from the same GGUF checkpoint as `model`.

    Uses no-mmap direct file reads (`direct_loader_helper`) when `gguf` is a path so we never
    trigger `ops_disk.py` / `io_uring` or pollute Linux page cache with the 17 GiB GGUF shard.
    """
    use_nommap = False
    if isinstance(gguf, (str, pathlib.Path)):
      try:
        import direct_loader_helper as _dlh
        kv, raw_entries = _dlh.parse_gguf_header_nommap(gguf)
        use_nommap = True
      except ImportError:
        kv, raw_entries = gguf_parse(gguf)
    else:
      kv, raw_entries = gguf_parse(gguf.to(None).realize())

    arch = kv["general.architecture"]
    if arch != "qwen4exp":
      raise ValueError(f"Qwen4MTPHead expects architecture 'qwen4exp', got {arch!r}")
    n_nextn = int(kv.get(f"{arch}.nextn_predict_layers", 0))
    if n_nextn < 1:
      raise ValueError(f"GGUF checkpoint has no embedded MTP layer ({arch}.nextn_predict_layers={n_nextn})")
    mtp_layer = int(kv[f"{arch}.block_count"]) - n_nextn
    prefix = f"blk.{mtp_layer}."

    mtp_entries = {k: v for k, v in raw_entries.items() if k.startswith(prefix)}
    if not mtp_entries:
      raise ValueError(f"No tensors found with prefix {prefix!r} in {gguf}")

    primary_dev = Device.canonicalize(_model_device(model))
    exp_dev = expert_device if expert_device is not None else _default_mtp_expert_device(model, primary_dev)

    def _default_map(name: str) -> tuple[str, bool]:
      if re.search(r"\.ffn_(gate|up|down|gate_up)_exps\.weight$", name):
        return exp_dev
      return (primary_dev, False)

    dmap = device_map or _default_map

    head = Qwen4MTPHead(model, device=primary_dev)
    state_dict: dict[str, Tensor] = {}
    dev_bytes: dict[str, int] = {}

    if use_nommap:
      by_file: dict[str, list[tuple[int, str, int, tuple[int, ...], int]]] = {}
      for full_name, (fp, off, nbytes, shape, typ) in mtp_entries.items():
        by_file.setdefault(fp, []).append((off, full_name, nbytes, shape, typ))
      for fp, items in by_file.items():
        items.sort()
        with open(fp, "rb", buffering=0) as f:
          fd = f.fileno()
          for off, full_name, nbytes, shape, typ in items:
            dev, use_host = dmap(full_name)
            raw, actual_dev, actual_host = _load_nommap_file_entry(f, off, nbytes, dev, use_host, full_name)
            key_tag = f"{actual_dev}:host={int(actual_host)}"
            dev_bytes[key_tag] = dev_bytes.get(key_tag, 0) + nbytes
            t = ggml_data_to_tensor(raw.flatten(), prod(shape), typ).reshape(shape)
            if getenv("HALF", 1) and dtypes.is_float(t.dtype) and not full_name.endswith(".scale"):
              t = t.cast("float16")
            state_dict[Qwen4MTPHead._remap_key(full_name, prefix)] = t
          if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
              os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
              pass
    else:
      for full_name, (data, shape, typ) in mtp_entries.items():
        dev, use_host = dmap(full_name)
        raw, actual_dev, actual_host = _load_raw_entry(data, dev, use_host, full_name)
        key_tag = f"{actual_dev}:host={int(actual_host)}"
        dev_bytes[key_tag] = dev_bytes.get(key_tag, 0) + data.nbytes()
        t = ggml_data_to_tensor(raw.flatten(), prod(shape), typ).reshape(shape)
        if getenv("HALF", 1) and dtypes.is_float(t.dtype) and not full_name.endswith(".scale"):
          t = t.cast("float16")
        state_dict[Qwen4MTPHead._remap_key(full_name, prefix)] = t

    for d in {k.split(":host=")[0] for k in dev_bytes}:
      Device[d].allocator.free_cache()

    for k, placeholder in nn.state.get_state_dict(head).items():
      if k in state_dict and placeholder.device != state_dict[k].device:
        placeholder.replace(Tensor.empty(placeholder.shape, dtype=placeholder.dtype, device=state_dict[k].device))

    nn.state.load_state_dict(head, state_dict, strict=True, verbose=False, consume=True, realize=False)
    try:
      from exclusive_moe_cache import realize_lazy_fp16_linears
      realize_lazy_fp16_linears(head, verbose=verbose)
    except Exception:
      pass
    head._attach_model(model)

    if verbose:
      summary = {k: f"{v/1048576:.1f} MiB" for k, v in sorted(dev_bytes.items())}
      mode = "nommap" if use_nommap else "mmap"
      print(f"[MTP] Loaded blk.{mtp_layer} ({len(mtp_entries)} tensors, {mode}): {summary}", flush=True)
    return head

  def _combine_eh(self, tokens: Tensor, h: Tensor) -> Tensor:
    assert self._model is not None
    e = _embed_tokens(self._model, tokens)  # (B, T, D) on self.device
    e_norm = self.enorm(e).unsqueeze(2).expand(*h.shape)  # (B, T, hc, D)
    h_norm = self.hnorm(h)                                # (B, T, hc, D)
    return self.eh_proj(e_norm.cat(h_norm, dim=-1))       # (B, T, hc, D)

  def catchup_kv(self, tokens: Tensor, h: Tensor, start_pos: StartPos, *, fast_qsa: bool = False) -> Tensor:
    """Update MTP QSA cache_kv + indexer.cache_kg ONLY (zero attn_q, Indexer, SDPA, attn_output, or MoE FFN!).

    Works identically for pos <= 2048 and pos > 2048, eliminating blk.40's attn_q (9 MiB), Indexer,
    SDPA, and attn_output (4.5 MiB) on every prefill chunk!
    """
    res_hc = self._combine_eh(tokens, h)
    self.block._init_state(res_hc)
    blk = self.block
    cfg = blk.config

    @function(precompile=True, allow_implicit=True)
    def _run_kv(x: Tensor, sp: StartPos) -> Tensor:
      mixed, _ = blk.hc_attn.mix(x)
      h_in = blk.attn_norm(mixed)
      B, T, _ = h_in.shape
      k, v = blk.attn_k(h_in), blk.attn_v(h_in)
      if cfg.qk_norm and cfg.qk_norm != cfg.head_dim:
        k = blk.attn_k_norm(k)
      k = k.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
      v = v.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
      if cfg.qk_norm == cfg.head_dim:
        k = blk.attn_k_norm(k)
      freqs_k = Tensor.stack(*(blk.freqs_cis[p : p + T] for p in sp))
      k = apply_rope(k[..., : cfg.rope_dim], freqs_k, cfg.rope_interleave).cat(k[..., cfg.rope_dim :], dim=-1)
      kv_dev = blk.cache_kv.device
      cross_dev = isinstance(h_in.device, str) and isinstance(kv_dev, str) and Device.canonicalize(kv_dev) != Device.canonicalize(h_in.device)
      k_kv, v_kv = (k.half().to(kv_dev), v.half().to(kv_dev)) if cross_dev else (k, v)
      kv_done, _ = _update_kv_cache_maybe_q8(blk.cache_kv, k_kv, v_kv, sp)
      anchor = kv_done.reshape(-1)[:1].contiguous()
      idx = blk.indexer
      if idx is not None and cfg.max_context > idx.idx.top_k and hasattr(idx, "cache_kg"):
        if idx.idx.qsa and hasattr(idx, "cache_kp") and len(sp) == 1:
          kg_done = idx.update_qsa_cache(h_in, sp, blk.freqs_cis, freqs_kv=getattr(blk, "_kv_freqs_cis", None))
        else:
          k_idx = idx.attn_k(h_in) if idx.idx.qsa else idx.k_norm(idx.attn_k(h_in))
          if cross_dev:
            k_idx = k_idx.half().to(kv_dev)
          kg_done = _update_cache(idx.cache_kg, k_idx, sp, 1)
        return Tensor(anchor.uop.after(kg_done.uop))
      return anchor

    return _run_kv(res_hc, start_pos)

  def step(
    self,
    tokens: Tensor,
    h: Tensor,
    start_pos: StartPos,
    *,
    fast_qsa: bool = False,
    qsa_tail: UOp | int | None = None,
    greedy: bool = False,
  ) -> tuple[Tensor, Tensor]:
    """Run MTP on T tokens (T-1 catch-up prefix + 1 draft anchor).

    Returns (argmax_tok_i32, last_h_next) if `greedy=True`, else (last_logits, last_h_next).
    Attention updates cache_kv and indexer.cache_kg/cache_kp for all T positions; FFN, hc_head, and lm_head
    run ONLY on the last position [:, -1:], avoiding wasted MoE expert reads on catch-up tokens.
    """
    assert self._model is not None
    res_hc = self._combine_eh(tokens, h)
    self.block._init_state(res_hc)
    out_dev = self.device
    need_tok = hasattr(self.block, "ffn_gate_tid2eid")
    use_sparse = (
      not fast_qsa
      and qsa_tail is not None
      and self.block.indexer is not None
      and self.block.indexer.idx.qsa
      and self.block.config.max_context > self.block.indexer.idx.top_k
    )

    @function(precompile=True, allow_implicit=True)
    def _run_step(x: Tensor, sp: StartPos, tail_u: UOp | None, t_last: Tensor | None) -> tuple[Tensor, Tensor]:
      mixed, inject = self.block.hc_attn.mix(x)
      if fast_qsa:
        attn_last, _ = _attend_fast_qsa(self.block, self.block.attn_norm(mixed), sp, last_only=True)
      elif use_sparse:
        assert tail_u is not None
        attn_last, _ = _attend_sparse_qsa(self.block, self.block.attn_norm(mixed), sp, (tail_u,), last_only=True)
      else:
        attn_out, _ = self.block._attend(self.block.attn_norm(mixed), sp, None)
        attn_last = attn_out[:, -1:]
      # Only the last token needs FFN + output head; earlier tokens only needed their KV/indexer written
      res_last = x[:, -1:] + attn_last.unsqueeze(2) * inject[:, -1:].sigmoid().unsqueeze(-1) * 2
      h_next, _, _ = self.block.hc_ffn(
        res_last,
        lambda u: (self.block._feed_forward(self.block.ffn_norm(u), t_last), None),
        None,
      )
      h_next = h_next.contiguous()
      head_in = self.hc_head.mix(h_next)[0]
      logits = _project_logits(self._model, head_in, out_dev)[:, -1]
      if greedy:
        if _rdna3_samp_ok(out_dev) and int(logits.shape[-1]) >= 1024:
          return _rdna3_argmax(logits), h_next
        return logits.argmax(-1).cast(dtypes.int32).contiguous(), h_next
      return logits.contiguous(), h_next

    tail_arg = qsa_tail if isinstance(qsa_tail, UOp) else (UOp.const(int(qsa_tail)) if use_sparse and qsa_tail is not None else None)
    return _run_step(res_hc, start_pos, tail_arg, tokens[:, -1:].to(out_dev) if need_tok else None)


@dataclass
class _GDNBuffers:
  block_idx: int
  saved_S: Tensor         # (1, H, Dv, Dk) f32 on snap_dev
  saved_conv_win: Tensor  # (1, (K_conv - 1) + (n_draft + 1), C) f32 on dev
  saved_k: Tensor         # (1, H, n_draft, Dk) f32 on dev
  saved_v: Tensor         # (1, H, n_draft, Dv) f32 on dev
  saved_beta: Tensor      # (1, H, n_draft) f32 on dev
  saved_alpha: Tensor     # (1, H, n_draft, alpha_k) f32 on dev
  alpha_k: int


@dataclass
class _PLEBuffers:
  block_idx: int
  saved_conv_win: Tensor  # (1, hist + (n_draft + 1), hc * dim) f32 on dev


def _ensure_states_initialized(model: Transformer, mtp_head: Qwen4MTPHead, dev: str, max_t: int, kv_device: str | None = None) -> None:
  """Allocate & realize all stateful buffers + size freqs_cis before JIT capture."""
  hc_cnt = model.config.hc.count if model.config.hc is not None else 1
  dummy = Tensor.zeros(1, max_t, hc_cnt, model.config.dim, dtype=dtypes.float32, device=dev)
  min_freqs = model.max_context + max_t

  # Resolve optional QSA KV offload placement (e.g. --kv-device AMD:0:host:kpvram -> 128K DDR5 KV + VRAM cache_kp!)
  kv_target_dev: str | None = None
  kv_host_pinned = False
  kv_include_blk40 = False
  kp_vram = False
  if kv_device is not None and kv_device.strip():
    try:
      from exclusive_moe_cache import resolve_kv_device, resolve_kv_kp_vram
      kv_target_dev, kv_host_pinned, kv_include_blk40 = resolve_kv_device(kv_device, model.max_context)
      kp_vram = resolve_kv_kp_vram(kv_device, model.max_context)
    except ImportError:
      kv_target_dev = kv_device.strip()
      kv_host_pinned = kv_target_dev.upper().startswith("AMD:1")
      kv_include_blk40 = True
    # Only tag offload if device differs from model dev OR host_pinned=True (e.g. AMD:0:host)
    if Device.canonicalize(kv_target_dev) == Device.canonicalize(dev) and not kv_host_pinned:
      kv_target_dev = None

  to_realize: list[Tensor] = []
  shared_freqs: dict[tuple, Tensor] = {}
  shared_kv_freqs: dict[tuple, Tensor] = {}
  for blk in [*model.blk, mtp_head.block]:
    if isinstance(blk, TransformerBlock) and kv_target_dev is not None:
      if (blk is not mtp_head.block) or kv_include_blk40:
        if not hasattr(blk, "cache_kv"):
          blk._kv_device = kv_target_dev
          blk._kv_host_pinned = kv_host_pinned
          blk._kp_vram = kp_vram
    blk._init_state(dummy)
    if hasattr(blk, "ple"):
      blk.ple._init_state(dummy)
      if hasattr(blk.ple, "conv_state") and not blk.ple.conv_state.uop.is_realized:
        to_realize.append(blk.ple.conv_state)
    if isinstance(blk, GatedDeltaNetBlock):
      if not blk.recurrent_state.uop.is_realized:
        to_realize.append(blk.recurrent_state)
      if hasattr(blk, "conv_state") and not blk.conv_state.uop.is_realized:
        to_realize.append(blk.conv_state)
    if isinstance(blk, TransformerBlock):
      # Share 1x freqs_cis across all QSA layers (saves 10x16 MiB = +160 MiB VRAM @ 32K ctx!)
      fkey = (blk.config.rope_dim, min_freqs, blk.config.rope_theta, blk.config.yarn, str(blk.freqs_cis.device))
      if fkey not in shared_freqs:
        if int(blk.freqs_cis.shape[0]) < min_freqs:
          blk.freqs_cis = precompute_freqs_cis(
            blk.config.rope_dim, min_freqs, blk.config.rope_theta,
            device=blk.freqs_cis.device, yarn=blk.config.yarn,
          )
        shared_freqs[fkey] = blk.freqs_cis
        if not blk.freqs_cis.uop.is_realized:
          to_realize.append(blk.freqs_cis)
      else:
        blk.freqs_cis = shared_freqs[fkey]
      # Share 1x _kv_freqs_cis on kv_dev when cache_kv is offloaded to another device (USERPTR on AMD:1 = 0 carveout!)
      b_kv_dev = blk.cache_kv.device
      if isinstance(b_kv_dev, str) and Device.canonicalize(b_kv_dev) != Device.canonicalize(dev):
        kfkey = (blk.config.rope_dim, min_freqs, blk.config.rope_theta, blk.config.yarn, str(b_kv_dev))
        if kfkey not in shared_kv_freqs:
          b_kv_host = bool(getattr(blk, "_kv_host_pinned", False))
          if b_kv_host and b_kv_dev.split(":")[0] == "AMD":
            import ctypes as _ctypes
            from tinygrad.llm.model import _alloc_zero_buf
            fc_cpu = precompute_freqs_cis(
              blk.config.rope_dim, min_freqs, blk.config.rope_theta,
              device="CPU", yarn=blk.config.yarn,
            ).contiguous().realize()
            fc_kv = _alloc_zero_buf(tuple(int(d) for d in fc_cpu.shape), fc_cpu.dtype, b_kv_dev, host_pinned=True)
            _ctypes.memmove(fc_kv.uop.buffer.host.addr, bytes(fc_cpu.uop.buffer.as_memoryview()), fc_cpu.nbytes())
            shared_kv_freqs[kfkey] = fc_kv
          else:
            fc_kv = precompute_freqs_cis(
              blk.config.rope_dim, min_freqs, blk.config.rope_theta,
              device=b_kv_dev, yarn=blk.config.yarn,
            )
            shared_kv_freqs[kfkey] = fc_kv
            to_realize.append(fc_kv)
        blk._kv_freqs_cis = shared_kv_freqs[kfkey]
      if not blk.cache_kv.uop.is_realized:
        to_realize.append(blk.cache_kv)
      if hasattr(blk, "_attn_sinks_kv") and not blk._attn_sinks_kv.uop.is_realized:
        to_realize.append(blk._attn_sinks_kv)
      if blk.indexer is not None and hasattr(blk.indexer, "cache_kg") and not blk.indexer.cache_kg.uop.is_realized:
        to_realize.append(blk.indexer.cache_kg)
      if blk.indexer is not None and hasattr(blk.indexer, "cache_kp") and not blk.indexer.cache_kp.uop.is_realized:
        to_realize.append(blk.indexer.cache_kp)
      if blk.indexer is not None and hasattr(blk.indexer, "_k_norm_w_kv") and not blk.indexer._k_norm_w_kv.uop.is_realized:
        to_realize.append(blk.indexer._k_norm_w_kv)
  # Pre-realize tiny 1D norm/conv weights (~3 MiB) once at init so RDNA3 fused microkernels emit 0 runtime cast kernels!
  if int(os.environ.get("AMD_FUSED_MICROKERNELS", "1")) and (_amd_target(dev) or (0,))[0] == 11:
    for blk in [*model.blk, mtp_head.block]:
      for hcn in ("hc_attn", "hc_ffn"):
        hc = getattr(blk, hcn, None)
        if hc is not None and hasattr(hc, "norm") and (not hc.norm.weight.uop.is_realized or hc.norm.weight.dtype != dtypes.float32):
          hc.norm.weight = hc.norm.weight.float().contiguous()
          to_realize.append(hc.norm.weight)
      if isinstance(blk, GatedDeltaNetBlock):
        if not blk.ssm_norm.weight.uop.is_realized or blk.ssm_norm.weight.dtype != dtypes.float32:
          blk.ssm_norm.weight = blk.ssm_norm.weight.float().contiguous()
          to_realize.append(blk.ssm_norm.weight)
        if not blk.ssm_conv1d["weight"].uop.is_realized or blk.ssm_conv1d["weight"].dtype != dtypes.float32:
          blk.ssm_conv1d["weight"] = blk.ssm_conv1d["weight"].float().contiguous()
          to_realize.append(blk.ssm_conv1d["weight"])
        if not blk.ssm_dt["bias"].uop.is_realized or blk.ssm_dt["bias"].dtype != dtypes.float32:
          blk.ssm_dt["bias"] = blk.ssm_dt["bias"].float().contiguous()
          to_realize.append(blk.ssm_dt["bias"])
        if not blk.ssm_a.uop.is_realized or blk.ssm_a.dtype != dtypes.float32:
          blk.ssm_a = blk.ssm_a.float().contiguous()
          to_realize.append(blk.ssm_a)
    if hasattr(model, "output_hc") and hasattr(model.output_hc, "norm"):
      if not model.output_hc.norm.weight.uop.is_realized or model.output_hc.norm.weight.dtype != dtypes.float32:
        model.output_hc.norm.weight = model.output_hc.norm.weight.float().contiguous()
        to_realize.append(model.output_hc.norm.weight)
  if to_realize:
    Tensor.realize(*to_realize)


def _ple_forward_capture(ple, x: Tensor, start_pos: StartPos, ple_buf: _PLEBuffers | None) -> Tensor:
  """Exact PLELayer.__call__ with optional rolling-window capture for rollback."""
  assert len(start_pos) == 1
  pos = start_pos[0]
  (B, T), T_pad, n = x.shape[:2], x.max_shape[1], len(ple.ple.multipliers)
  emb = ple.table.read(pos, T_pad, x.device).reshape(B, T_pad, -1)[:, :T].float()
  k, v = (ple.key(emb), ple.value(emb)) if ple.ple.conv_kernel else ple.kv(emb).split([ple.count * ple.dim, ple.dim], dim=-1)
  k = k.reshape(x.shape)
  kq = ple.norm_key(k) * ple.norm_query(x) if ple.ple.conv_kernel else k.rmsnorm(eps=ple.eps) * ple.gate["weight"] * x.rmsnorm(eps=ple.eps)
  s = kq.sum(-1, keepdim=True) * ple.dim**-0.5
  gated = v.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()
  if not ple.ple.conv_kernel:
    return gated
  conv_in = ple.norm_conv(gated).flatten(2)
  window, conv_store = rolling_window(ple.conv_state, conv_in, Tensor(pos).eq(0))
  w = ple.conv1d["weight"]
  conv = functools.reduce(lambda a, b: a + b, (window[:, i * n : i * n + T_pad] * w[..., i] for i in range(w.shape[-1]))).silu()
  deps = [ple.conv_state.uop.after(conv_store)]
  if ple_buf is not None:
    deps.append(ple_buf.saved_conv_win.uop.after(ple_buf.saved_conv_win.uop.store(window.uop)))
  return Tensor((gated + conv[:, :T].reshape(gated.shape)).contiguous().uop.after(*deps))


def _gdn_attention_capture(
  block: GatedDeltaNetBlock,
  x: Tensor,
  start_pos: StartPos,
  buf: _GDNBuffers,
  snap_dep: Tensor | None,
  n_draft: int,
) -> Tensor:
  """Exact GatedDeltaNetBlock._attention for fixed T = n_draft + 1, capturing conv window + prefix inputs.

  `snap_dep` is the 4-byte AFTER anchor from `_copy_state_buf(buf.saved_S, block.recurrent_state)`
  executed strictly BEFORE this function starts, avoiding any read/write cycle on `block.recurrent_state`.
  """
  B, T, _ = x.shape
  assert isinstance(T, int) and T == n_draft + 1, f"expected static T={n_draft + 1}, got {T}"
  assert len(start_pos) == 1
  assert not unwrap(block.config.ssm).kda, "KDA variant not expected for qwen4exp"

  pos = start_pos[0]
  pos = pos if isinstance(pos, UOp) else UOp.variable("start_pos", 0, block.config.max_context - T).bind(pos)
  initial = Tensor(pos).eq(0)

  # RDNA3 single-pass fused GDN prep + norm-gate (cuts 10+ tiny GDN kernels -> 3 kernels / -60+ barriers!)
  if (
    int(os.environ.get("AMD_FUSED_MICROKERNELS", "1"))
    and (hasattr(block, "attn_qkv_gate") or hasattr(block, "attn_qkv"))
    and hasattr(block, "ssm_beta_alpha")
    and B == 1
    and block.head_k_dim % 32 == 0
    and block.head_v_dim % 32 == 0
    and (_amd_target(x.device) or (0,))[0] == 11
  ):
    from hcq_lab.amd_fused_microkernels import run_amd_gdn_conv_qkv, run_amd_gdn_ba, run_amd_ssm_norm_gate, run_amd_gated_delta_snap, run_amd_gated_delta_snap_ba
    if hasattr(block, "attn_qkv_gate"):
      qkv_gate = block.attn_qkv_gate(x)
      gate_src, gate_off = qkv_gate, block.conv_channels
    else:
      qkv_gate = block.attn_qkv(x)
      gate_src, gate_off = block.attn_gate(x), 0
    ba = block.ssm_beta_alpha(x)
    q, k, v, conv_done, conv_win_done = run_amd_gdn_conv_qkv(
      qkv_gate, block.conv_state, buf.saved_conv_win, block.ssm_conv1d["weight"], pos,
      block.num_k_heads, block.num_v_heads, block.head_k_dim, saved_k=buf.saved_k, saved_v=buf.saved_v,
      repeat_interleave=bool(unwrap(block.config.ssm).gdn_repeat_interleave),
    )
    use_fused_snap = (
      snap_dep is None
      and int(os.environ.get("AMD_FUSED_GDN_SNAP", "1"))
      and buf.saved_S.device == q.device
      and buf.saved_S.dtype == dtypes.float32
      and block.recurrent_state.dtype == dtypes.float32
      and block.head_k_dim == 128
      and block.head_v_dim % 4 == 0
      and buf.alpha_k == 1
      and T in (1, 2, 3, 4, 5, 6, 7, 8)
    )
    use_fused_ba = use_fused_snap and int(os.environ.get("AMD_FUSED_GDN_BA", "1")) and T in (4, 6, 8)
    if use_fused_ba:
      side_deps = (conv_done, conv_win_done, k.uop, v.uop)
      state_dep = Tensor(block.recurrent_state.uop.after(*side_deps))
      core_out = run_amd_gated_delta_snap_ba(
        q, k, v, ba, block.ssm_dt["bias"], block.ssm_a, state_dep, buf.saved_S, pos,
        gate_lower_bound=unwrap(block.config.ssm).gate_lower_bound,
        saved_beta=buf.saved_beta, saved_alpha=buf.saved_alpha,
      )
    elif use_fused_snap:
      beta, alpha_in = run_amd_gdn_ba(
        ba, block.ssm_dt["bias"], block.ssm_a, unwrap(block.config.ssm).gate_lower_bound,
        saved_beta=buf.saved_beta, saved_alpha=buf.saved_alpha,
      )
      side_deps = (conv_done, conv_win_done, k.uop, v.uop, beta.uop, alpha_in.uop)
      state_dep = Tensor(block.recurrent_state.uop.after(*side_deps))
      core_out = run_amd_gated_delta_snap(q, k, v, beta, alpha_in, state_dep, buf.saved_S, pos)
    else:
      beta, alpha_in = run_amd_gdn_ba(
        ba, block.ssm_dt["bias"], block.ssm_a, unwrap(block.config.ssm).gate_lower_bound,
        saved_beta=buf.saved_beta, saved_alpha=buf.saved_alpha,
      )
      if snap_dep is None:
        snap_dep = Tensor(buf.saved_S.uop.after(buf.saved_S.uop.store(block.recurrent_state.cast(buf.saved_S.dtype).uop)))
      side_deps = (snap_dep.uop, conv_done, conv_win_done, k.uop, v.uop, beta.uop, alpha_in.uop)
      state_dep = Tensor(block.recurrent_state.uop.after(*side_deps))
      core_out = unwrap(_run_kernel(
        "amd_gated_delta", (1, block.num_v_heads, T, block.head_v_dim), q.device,
        q, k, v, beta, alpha_in, state_dep, pos,
        batch=1, heads=block.num_v_heads, tokens=T, v_tiles=block.head_v_dim // 4,
        k_blks=block.head_k_dim // 32, alpha_k=buf.alpha_k, arch=11,
      ))
    z = run_amd_ssm_norm_gate(
      core_out, block.ssm_norm.weight, gate_src, gate_off,
      block.ssm_norm.eps, silu_gate=bool(unwrap(block.config.ssm).silu_gate),
    )
    return block.ssm_out(z.cast(x.dtype) if x.dtype != dtypes.float32 else z)

  if snap_dep is None:
    snap_dep = Tensor(buf.saved_S.uop.after(buf.saved_S.uop.store(block.recurrent_state.cast(buf.saved_S.dtype).uop)))
  if hasattr(block, "attn_qkv_gate"):
    qkv, out_gate = block.attn_qkv_gate(x).split([block.conv_channels, block.num_v_heads * block.head_v_dim], dim=-1)
  else:
    qkv, out_gate = block.attn_qkv(x), block.attn_gate(x)
  beta, alpha = (
    block.ssm_beta_alpha(x).chunk(2, dim=-1)
    if hasattr(block, "ssm_beta_alpha")
    else (block.ssm_beta(x), block.ssm_alpha(x))
  )
  out_gate = out_gate.reshape(B, T, block.num_v_heads, block.head_v_dim)
  beta = beta.sigmoid().reshape(B, T, block.num_v_heads)
  g = (alpha.float() + block.ssm_dt["bias"]).reshape(B, T, block.num_v_heads, -1)
  a = block.ssm_a.reshape(block.num_v_heads, -1)
  log_alpha = (
    g.softplus() * a
    if (lb := unwrap(block.config.ssm).gate_lower_bound) is None
    else (g * a.abs()).sigmoid() * lb
  )

  # Rolling conv window: save full window [old_conv_state | qkv_0..K] so any prefix n_keep in 1..K can slice it directly
  window, conv_store = rolling_window(block.conv_state, qkv, initial)
  conv_done = block.conv_state.uop.after(conv_store)
  conv_win_done = buf.saved_conv_win.uop.after(buf.saved_conv_win.uop.store(window.uop))
  w_conv = block.ssm_conv1d["weight"].flatten(1)
  conv_out = functools.reduce(lambda acc, b: acc + b, (window[:, i : i + T] * w_conv[..., i] for i in range(w_conv.shape[-1]))).silu()

  q, k, v = conv_out.split([block.q_dim, block.q_dim, block.conv_channels - 2 * block.q_dim], dim=-1)
  q, k = (z.reshape(B, T, block.num_k_heads, block.head_k_dim) for z in (q, k))
  _rep = block.num_v_heads // block.num_k_heads
  if unwrap(block.config.ssm).gdn_repeat_interleave:
    q, k = ((z.rmsnorm(eps=1e-6 / block.head_k_dim) / block.head_k_dim**0.5).repeat_interleave(_rep, dim=2) for z in (q, k))
  else:
    q, k = ((z.rmsnorm(eps=1e-6 / block.head_k_dim) / block.head_k_dim**0.5).repeat(1, 1, _rep, 1) for z in (q, k))
  v = v.reshape(B, T, block.num_v_heads, block.head_v_dim)
  q, k, v, beta = (z.transpose(1, 2).float() for z in (q, k, v, beta))
  q = q * block.head_k_dim**-0.5
  alpha_t = log_alpha.transpose(1, 2).exp()
  alpha_in = alpha_t.contiguous().reshape(int(B), block.num_v_heads, T, buf.alpha_k)

  # Save first n_draft steps of (k, v, beta, alpha) — each wrapped as dst.after(dst.store(...))
  k_done = buf.saved_k.uop.after(buf.saved_k.uop.store(k[:, :, :n_draft].contiguous().uop))
  v_done = buf.saved_v.uop.after(buf.saved_v.uop.store(v[:, :, :n_draft].contiguous().uop))
  beta_done = buf.saved_beta.uop.after(buf.saved_beta.uop.store(beta[:, :, :n_draft].contiguous().uop))
  alpha_done = buf.saved_alpha.uop.after(buf.saved_alpha.uop.store(alpha_in[:, :, :n_draft].contiguous().uop))
  side_deps = (snap_dep.uop, conv_done, conv_win_done, k_done, v_done, beta_done, alpha_done)

  core_out: Tensor | None = None
  if (
    q.uop.axis is None
    and block.recurrent_state.uop.axis is None
    and (target := _amd_target(q.device)) is not None
    and block.head_k_dim % 32 == 0
    and 32 <= block.head_k_dim <= 256
    and block.head_v_dim % 4 == 0
  ):
    state_dep = Tensor(block.recurrent_state.uop.after(*side_deps))
    core_out = _run_kernel(
      "amd_gated_delta",
      (int(B), block.num_v_heads, T, block.head_v_dim),
      q.device,
      q.contiguous(),
      k.contiguous(),
      v.contiguous(),
      beta.contiguous(),
      alpha_in,
      state_dep,
      pos,
      batch=int(B),
      heads=block.num_v_heads,
      tokens=T,
      v_tiles=block.head_v_dim // 4,
      k_blks=block.head_k_dim // 32,
      alpha_k=buf.alpha_k,
      arch=target[0],
    )
  if core_out is not None:
    core = core_out.transpose(1, 2)
  else:
    q_s = q.unsqueeze(-2)
    k_s = k.unsqueeze(-2)
    v_s = v.unsqueeze(-1)
    beta_s = beta.unsqueeze(-1).unsqueeze(-1)
    alpha_s = alpha_t.unsqueeze(-2)
    state = initial.where(0, Tensor(block.recurrent_state.uop.after(snap_dep.uop)).float())
    outs = []
    for t in range(T):
      s1 = state * alpha_s[:, :, t]
      delta = (v_s[:, :, t] - (s1 * k_s[:, :, t]).sum(-1, keepdim=True)) * beta_s[:, :, t]
      state = s1 + delta * k_s[:, :, t]
      outs.append((state * q_s[:, :, t]).sum(-1))
    state_done = block.recurrent_state.uop.after(block.recurrent_state.uop.store(state.cast(block.recurrent_state.dtype).uop))
    core = Tensor(Tensor.stack(*outs, dim=1).contiguous().uop.after(state_done, *side_deps))

  z = (block.ssm_norm(core) * (out_gate.silu() if unwrap(block.config.ssm).silu_gate else out_gate.sigmoid())).cast(x.dtype).contiguous()
  return block.ssm_out(z.reshape(B, T, -1))


def _verify_gdn_block(
  block: GatedDeltaNetBlock,
  x: Tensor,
  start_pos: StartPos,
  idx_mask: Tensor | None,
  tokens: Tensor | None,
  pre: Tensor | None,
  gdn_buf: _GDNBuffers,
  ple_buf: _PLEBuffers | None,
  n_draft: int,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
  # Snapshot recurrent_state strictly BEFORE _run mutates it in place (clean zero-cycle ordering)
  snap_dep = _copy_state_buf(gdn_buf.saved_S, block.recurrent_state)
  tok_arg = tokens if hasattr(block, "ffn_gate_tid2eid") else None

  # Pass idx_mask through outside @function so all plain GDN layers share one compiled function template
  @function(precompile=True, allow_implicit=True)
  def _run(x_: Tensor, sp_: StartPos, toks_: Tensor | None, snap_: Tensor) -> Tensor:
    if hasattr(block, "ple"):
      x_ = x_ + _ple_forward_capture(block.ple, x_, sp_, ple_buf)
    res_attn = block.hc_attn if block.config.hc is not None else (lambda xs, sub, p: (xs + (r := sub(xs))[0], r[1], p))
    res_ffn = block.hc_ffn if block.config.hc is not None else (lambda xs, sub, p: (xs + (r := sub(xs))[0], r[1], p))
    x_, _, _ = res_attn(
      x_, lambda h: (_gdn_attention_capture(block, block.attn_norm(h), sp_, gdn_buf, snap_, n_draft), None), None
    )
    out_, _, _ = res_ffn(
      x_, lambda h: (block._feed_forward(block.ffn_norm(h), toks_), None), None
    )
    return out_.contiguous()

  out = _run(x, start_pos, tok_arg, snap_dep)
  return out, idx_mask, pre


def _can_fused_hc_trunk(model: Transformer, dev: str) -> bool:
  if not int(os.environ.get("AMD_FUSED_MICROKERNELS", "1")):
    return False
  if (_amd_target(dev) or (0,))[0] != 11:
    return False
  hc = model.config.hc
  if hc is None or not hc.low_rank or model.config.dim % 128 != 0:
    return False
  if not hasattr(model, "output_hc") or not hasattr(model.output_hc, "norm"):
    return False
  return all(hasattr(b, "hc_attn") and hasattr(b, "hc_ffn") and hasattr(b.hc_attn, "down_inject") and hasattr(b.hc_ffn, "down_inject") for b in model.blk)


def _hc_mix_from_xn_fused(hc, xn: Tensor) -> tuple[Tensor, Tensor | None]:
  from hcq_lab.amd_fused_microkernels import run_amd_hc_mix
  xn_flat = xn.flatten(2)
  if hasattr(hc, "down_inject"):
    di = hc.down_inject(xn_flat)
    down_raw = di
  else:
    di = None
    down_raw = hc.down(xn_flat)
  try:
    from hcq_lab.rdna3_dense_t3 import try_dense_t3_q80_hcmix
    mixed = try_dense_t3_q80_hcmix(down_raw, hc.up, xn_flat, hc.count, hc.dim, hc.low_rank)
    if mixed is not None:
      return mixed, di
  except ImportError:
    pass
  down_silu = ((down_raw[:, :, : hc.low_rank] if di is not None else down_raw) * (1.0 / hc.count)).silu()
  up_out = hc.up(down_silu)
  mixed = run_amd_hc_mix(up_out, xn_flat, hc.count, hc.dim)
  return mixed, di


def _verify_trunk_fused_hc(
  model: Transformer,
  rb: _RecurrentRollback,
  toks_v: Tensor,
  sp: UOp,
  tails: tuple[UOp, ...],
  n_draft: int,
  fast_qsa: bool,
  sparse_qsa: bool,
) -> tuple[Tensor, Tensor]:
  """Fused 40L RDNA3 verify trunk chaining (xs, xn) through amd_hc_res{1,3}_rmsnorm + amd_hc_mix."""
  from hcq_lab.amd_fused_microkernels import run_amd_rmsnorm, run_amd_hc_residual_rmsnorm

  x = _embed_tokens(model, toks_v)
  need_tok = any(hasattr(blk, "ffn_gate_tid2eid") for blk in model.blk)
  t = (toks_v.to(x.device) if toks_v.device != x.device else toks_v) if need_tok else None
  if hasattr(model, "token_embd_norm"):
    x = model.token_embd_norm(x)
  hc_cfg = unwrap(model.config.hc)
  xs = x.unsqueeze(2).expand(*x.shape[:2], hc_cfg.count, x.shape[-1]).contiguous()
  xn: Tensor | None = None
  idx_mask = None

  for i, blk in enumerate(model.blk):
    if hasattr(blk, "ple"):
      xs = xs + _ple_forward_capture(blk.ple, xs, (sp,), rb.ple_bufs.get(i))
      xn = None
    if xn is None:
      xn = run_amd_rmsnorm(xs, blk.hc_attn.norm.weight, blk.hc_attn.norm.eps)

    # Sublayer 1: GDN or QSA attention
    mixed_a, di_a = _hc_mix_from_xn_fused(blk.hc_attn, xn)
    assert di_a is not None
    if isinstance(blk, GatedDeltaNetBlock):
      buf = rb.gdn_bufs[i]
      attn_out = _gdn_attention_capture(blk, blk.attn_norm(mixed_a), (sp,), buf, None, n_draft)
    elif fast_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None:
      attn_out, _ = _attend_fast_qsa(blk, blk.attn_norm(mixed_a), (sp,))
    elif sparse_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
      attn_out, _ = _attend_sparse_qsa(blk, blk.attn_norm(mixed_a), (sp,), tails)
    else:
      attn_out, idx_mask = blk._attend(blk.attn_norm(mixed_a), (sp,), idx_mask)
      if isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
        idx_mask = None

    # Fused residual add + hc_ffn GroupedRMSNorm!
    xs, xn = run_amd_hc_residual_rmsnorm(
      xs, attn_out, di_a, blk.hc_ffn.norm.weight, blk.hc_ffn.norm.eps,
      inject_off=blk.hc_attn.low_rank, inject_scale=1.0 / blk.hc_attn.count,
    )

    # Sublayer 2: MoE FFN (fuses out_gpu + shexp * sigmoid(shexp_gate) + out_ram directly into next HC res+rmsnorm!)
    mixed_f, di_f = _hc_mix_from_xn_fused(blk.hc_ffn, xn)
    assert di_f is not None
    tok_arg = t if hasattr(blk, "ffn_gate_tid2eid") else None
    ff_in = blk.ffn_norm(mixed_f)
    try:
      ffn_outs, sh_gl = blk._feed_forward(ff_in, tok_arg, return_parts=True)
    except TypeError:
      ffn_outs, sh_gl = blk._feed_forward(ff_in, tok_arg), None

    nxt_has_ple = (i + 1 < len(model.blk)) and hasattr(model.blk[i + 1], "ple")
    if nxt_has_ple:
      # Next layer runs PLE before hc_attn.norm -> compute xs_next without fusing next norm
      if isinstance(ffn_outs, tuple):
        if len(ffn_outs) == 3:
          shexp_t = ffn_outs[1] * sh_gl.unsqueeze(-1).sigmoid() if sh_gl is not None else ffn_outs[1]
          ffn_sum = ffn_outs[0] + shexp_t + ffn_outs[2]
        else:
          ffn_sum = ffn_outs[0] + ffn_outs[1]
      else:
        ffn_sum = ffn_outs
      inj = di_f[:, :, blk.hc_ffn.low_rank : blk.hc_ffn.low_rank + blk.hc_ffn.count] * (1.0 / blk.hc_ffn.count)
      xs = (xs + ffn_sum.unsqueeze(2) * inj.sigmoid().unsqueeze(-1) * 2).contiguous()
      xn = None
    else:
      nxt_hc = model.blk[i + 1].hc_attn if (i + 1 < len(model.blk)) else model.output_hc
      xs, xn = run_amd_hc_residual_rmsnorm(
        xs, ffn_outs, di_f, nxt_hc.norm.weight, nxt_hc.norm.eps,
        inject_off=blk.hc_ffn.low_rank, inject_scale=1.0 / blk.hc_ffn.count,
        gated_out_idx=1 if (isinstance(ffn_outs, tuple) and len(ffn_outs) == 3 and sh_gl is not None) else -1,
        gate_logit=sh_gl,
      )

  assert xn is not None
  mixed_out, _ = _hc_mix_from_xn_fused(model.output_hc, xn)
  return mixed_out, xs


class _RecurrentRollback:
  """Manages DeltaNet + PLE pre-verify snapshots and sub-millisecond prefix rewinds on MTP reject."""

  def __init__(self, model: Transformer, n_draft: int, dev: str, snapshot_device: str | None = None):
    self.model = model
    self.n_draft = n_draft
    self.dev = dev
    self.snap_dev = Device.canonicalize(snapshot_device) if snapshot_device is not None else dev
    self.gdn_bufs: dict[int, _GDNBuffers] = {}
    self.ple_bufs: dict[int, _PLEBuffers] = {}
    self._rewind_jits: dict[int, TinyJit] = {}

    T = n_draft + 1
    allocs: list[Tensor] = []
    for i, blk in enumerate(model.blk):
      if isinstance(blk, GatedDeltaNetBlock):
        alpha_k = blk.head_k_dim if unwrap(blk.config.ssm).kda else 1
        saved_S = Tensor.zeros(1, blk.num_v_heads, blk.head_v_dim, blk.head_k_dim, dtype=dtypes.float32, device=self.snap_dev).contiguous()
        saved_conv_win = Tensor.zeros(1, blk.ssm_conv_kernel - 1 + T, blk.conv_channels, dtype=dtypes.float32, device=dev).contiguous()
        saved_k = Tensor.zeros(1, blk.num_v_heads, T, blk.head_k_dim, dtype=dtypes.float32, device=dev).contiguous()
        saved_v = Tensor.zeros(1, blk.num_v_heads, T, blk.head_v_dim, dtype=dtypes.float32, device=dev).contiguous()
        saved_beta = Tensor.zeros(1, blk.num_v_heads, T, dtype=dtypes.float32, device=dev).contiguous()
        saved_alpha = Tensor.zeros(1, blk.num_v_heads, T, alpha_k, dtype=dtypes.float32, device=dev).contiguous()
        allocs.extend([saved_S, saved_conv_win, saved_k, saved_v, saved_beta, saved_alpha])
        self.gdn_bufs[i] = _GDNBuffers(i, saved_S, saved_conv_win, saved_k, saved_v, saved_beta, saved_alpha, alpha_k)
      if hasattr(blk, "ple") and blk.ple.ple.conv_kernel > 0:
        ple = blk.ple
        saved_ple_win = Tensor.zeros(1, ple.hist + T, ple.count * ple.dim, dtype=dtypes.float32, device=dev).contiguous()
        allocs.append(saved_ple_win)
        self.ple_bufs[i] = _PLEBuffers(i, saved_ple_win)
    if allocs:
      Tensor.realize(*allocs)

  def _make_rewind_jit(self, n_keep: int) -> TinyJit:
    assert 1 <= n_keep <= self.n_draft

    @function(precompile=True)
    def _rewind_one_gdn_amd(
      rec_state: Tensor,
      conv_state: Tensor,
      restore_anchor: Tensor,
      saved_conv_win: Tensor,
      saved_k: Tensor,
      saved_v: Tensor,
      saved_beta: Tensor,
      saved_alpha: Tensor,
    ) -> Tensor:
      hist = int(conv_state.shape[1])
      H, Dv, Dk = int(rec_state.shape[1]), int(rec_state.shape[2]), int(rec_state.shape[3])
      alpha_k = int(saved_alpha.shape[-1])
      conv_done = conv_state.uop.after(conv_state.uop.store(saved_conv_win[:, n_keep : n_keep + hist].contiguous().uop))
      # rec_state is the REAL persistent blk.recurrent_state buffer; restore_anchor is a distinct 4-byte scalar
      state_dep = Tensor(rec_state.uop.after(restore_anchor.uop, conv_done))
      k_sub = saved_k[:, :, :n_keep].contiguous()
      v_sub = saved_v[:, :, :n_keep].contiguous()
      beta_sub = saved_beta[:, :, :n_keep].contiguous()
      alpha_sub = saved_alpha[:, :, :n_keep].contiguous()
      target = unwrap(_amd_target(rec_state.device))
      # pos=1 (nonzero) ensures amd_gated_delta never zeros state_dep; q is dummy since only state update matters
      core_out = unwrap(_run_kernel(
        "amd_gated_delta",
        (1, H, n_keep, Dv),
        rec_state.device,
        k_sub,
        k_sub,
        v_sub,
        beta_sub,
        alpha_sub,
        state_dep,
        UOp.const(1),
        batch=1,
        heads=H,
        tokens=n_keep,
        v_tiles=Dv // 4,
        k_blks=Dk // 32,
        alpha_k=alpha_k,
        arch=target[0],
      ))
      return core_out[:, :1, :1, :1].reshape(1).contiguous()

    @function(precompile=True)
    def _rewind_one_gdn_generic(
      rec_state: Tensor,
      conv_state: Tensor,
      saved_S: Tensor,
      saved_conv_win: Tensor,
      saved_k: Tensor,
      saved_v: Tensor,
      saved_beta: Tensor,
      saved_alpha: Tensor,
    ) -> Tensor:
      hist = int(conv_state.shape[1])
      conv_done = conv_state.uop.after(conv_state.uop.store(saved_conv_win[:, n_keep : n_keep + hist].contiguous().uop))
      k_sub = saved_k[:, :, :n_keep]
      v_sub = saved_v[:, :, :n_keep]
      beta_sub = saved_beta[:, :, :n_keep]
      alpha_sub = saved_alpha[:, :, :n_keep]
      state = saved_S.to(rec_state.device).float()
      for t in range(n_keep):
        s1 = state * alpha_sub[:, :, t].unsqueeze(-2)
        kt = k_sub[:, :, t].unsqueeze(-2)
        vt = v_sub[:, :, t].unsqueeze(-1)
        bt = beta_sub[:, :, t].unsqueeze(-1).unsqueeze(-1)
        delta = (vt - (s1 * kt).sum(-1, keepdim=True)) * bt
        state = s1 + delta * kt
      st_done = rec_state.uop.after(rec_state.uop.store(state.cast(rec_state.dtype).uop))
      return Tensor(state[:, :1, :1, :1].reshape(1).contiguous().uop.after(st_done, conv_done))

    @TinyJit
    def _rewind_all() -> Tensor:
      anchors: list[Tensor] = []
      fused_deps: list[UOp] = []
      first_state_uop: UOp | None = None
      want_fused_rw = os.environ.get("RDNA3_GDN_SNAP", "1") != "0"
      for i, buf in self.gdn_bufs.items():
        blk = self.model.blk[i]
        assert isinstance(blk, GatedDeltaNetBlock)
        tgt = _amd_target(blk.recurrent_state.device)
        can_fused_rw = (
          want_fused_rw
          and tgt is not None and tgt[0] == 11
          and blk.recurrent_state.uop.axis is None
          and blk.recurrent_state.dtype == dtypes.float32
          and buf.saved_S.dtype == dtypes.float32
          and blk.conv_state.dtype == dtypes.float32
          and Device.canonicalize(str(buf.saved_S.device)) == Device.canonicalize(str(blk.recurrent_state.device))
          and blk.head_k_dim == 128
          and blk.head_v_dim % 4 == 0
          and int(buf.saved_alpha.shape[-1]) == 1
          and 1 <= n_keep <= int(buf.saved_k.shape[2]) <= 8
        )
        if can_fused_rw:
          from hcq_lab.amd_fused_microkernels import run_amd_gated_delta_rewind
          c_uop = run_amd_gated_delta_rewind(
            blk.recurrent_state,
            blk.conv_state,
            buf.saved_S,
            buf.saved_conv_win,
            buf.saved_k,
            buf.saved_v,
            buf.saved_beta,
            buf.saved_alpha,
            n_keep,
          )
          fused_deps.append(c_uop)
          if first_state_uop is None:
            first_state_uop = blk.conv_state.uop
          continue
        use_amd = (
          blk.recurrent_state.uop.axis is None
          and tgt is not None
          and blk.head_k_dim % 32 == 0
          and 32 <= blk.head_k_dim <= 256
          and blk.head_v_dim % 4 == 0
        )
        if use_amd:
          restore_anchor = _copy_state_buf(blk.recurrent_state, buf.saved_S)
          anchors.append(
            _rewind_one_gdn_amd(
              blk.recurrent_state,
              blk.conv_state,
              restore_anchor,
              buf.saved_conv_win,
              buf.saved_k,
              buf.saved_v,
              buf.saved_beta,
              buf.saved_alpha,
            )
          )
        else:
          anchors.append(
            _rewind_one_gdn_generic(
              blk.recurrent_state,
              blk.conv_state,
              buf.saved_S,
              buf.saved_conv_win,
              buf.saved_k,
              buf.saved_v,
              buf.saved_beta,
              buf.saved_alpha,
            )
          )
      for i, pbuf in self.ple_bufs.items():
        ple = self.model.blk[i].ple
        p_store = ple.conv_state.uop.store(pbuf.saved_conv_win[:, n_keep : n_keep + ple.hist].uop)
        if fused_deps and not anchors:
          fused_deps.append(p_store)
          if first_state_uop is None:
            first_state_uop = ple.conv_state.uop
        else:
          p_done = ple.conv_state.uop.after(p_store)
          anchors.append(Tensor(pbuf.saved_conv_win[:, :1, :1].reshape(1).contiguous().uop.after(p_done)))
      if fused_deps and not anchors:
        assert first_state_uop is not None
        return Tensor(first_state_uop.after(*fused_deps))
      if fused_deps:
        anchors[0] = Tensor(anchors[0].uop.after(*fused_deps))
      if not anchors:
        return Tensor.zeros(1, dtype=dtypes.float32, device=self.dev)
      return functools.reduce(lambda a, b: a + b, anchors)

    return _rewind_all

  def rewind(self, n_keep: int) -> None:
    """Rewind all DeltaNet + PLE recurrent/conv states to after the first `n_keep` verified tokens."""
    if not self.gdn_bufs and not self.ple_bufs:
      return
    jit = self._rewind_jits.get(n_keep)
    if jit is None:
      jit = self._make_rewind_jit(n_keep)
      self._rewind_jits[n_keep] = jit
    jit().realize()


class MTPSpeculativeRunner:
  """Cached TinyJit graphs & rollback buffers for a (model, mtp_head, n_draft, chunk_size) tuple."""

  def __init__(
    self,
    model: Transformer,
    mtp_head: Qwen4MTPHead,
    n_draft: int,
    chunk_size: int,
    snapshot_device: str | None = None,
    pad_sdot4: bool = False,
    fuse_draft: bool = True,
    kv_device: str | None = None,
  ):
    self.model = model
    self.mtp_head = mtp_head
    self.n_draft = n_draft
    self.chunk_size = chunk_size
    self.pad_sdot4 = pad_sdot4
    self.fuse_draft = fuse_draft
    self.kv_device = kv_device
    self.dev = _model_device(model)
    self.tok_dev = _token_input_device(model)
    self.max_context = model.max_context
    self.ple_pad = max(chunk_size, n_draft + 1)
    self.qsa_top_k = model.config.indexer.top_k if model.config.indexer is not None else 0
    self.qsa_kpool = model.config.indexer.kpool if model.config.indexer is not None else 1
    self.qsa_is_qsa = bool(model.config.indexer is not None and model.config.indexer.qsa)

    _ensure_states_initialized(model, mtp_head, self.dev, self.ple_pad, kv_device=kv_device)
    # Guard long-context (>top_k) sparse prefill across ALL kv_device modes (AMD:0, AMD:0:host, AMD:1):
    # - With RDNA3 O(top_k) sparse prefill kernel: 0 MiB Q@K^T scratch -> full cs=512 fits @ 32K (64 MiB iq@kp.T)!
    # - Without RDNA3 sparse prefill kernel (fallback sink_attention): cap to 64 @ 32K / 32 @ 64K-100K (0 OOM!)
    self.kv_offloaded_apu = any(
      isinstance(b, TransformerBlock) and hasattr(b, "cache_kv")
      and isinstance(b.cache_kv.device, str) and ":1" in b.cache_kv.device
      for b in model.blk
    )
    try:
      from rdna3_sparse_flash_decode import can_sparse_prefill as _can_sp_pref
      self.has_rdna3_sparse_prefill = any(
        isinstance(b, TransformerBlock) and b.indexer is not None and b.indexer.idx.qsa
        and hasattr(b, "cache_kv") and not b.config.sliding_window
        and _can_sp_pref(b.cache_kv.device, b.config.n_heads, b.config.n_kv_heads, b.config.head_dim, b.indexer.idx.kpool)
        for b in model.blk
      )
    except ImportError:
      self.has_rdna3_sparse_prefill = False
    if self.qsa_top_k > 0 and self.max_context > self.qsa_top_k:
      if self.has_rdna3_sparse_prefill:
        if self.kv_offloaded_apu:
          self.sparse_chunk_size = min(chunk_size, 128 if self.max_context <= 32768 else 64)
        else:
          self.sparse_chunk_size = min(chunk_size, int(os.environ.get("QWEN4_SPARSE_CHUNK_CAP", "1024" if self.max_context <= 32768 else "512")))
      else:
        if self.kv_offloaded_apu:
          self.sparse_chunk_size = min(chunk_size, 32 if self.max_context <= 32768 else 16)
        else:
          self.sparse_chunk_size = min(chunk_size, 64 if self.max_context <= 32768 else 32)
    else:
      self.sparse_chunk_size = chunk_size
    self.rollback = _RecurrentRollback(model, n_draft, self.dev, snapshot_device=snapshot_device)

    # Preallocated static CPU buffers (~0.1 us in-place write vs ~3.9 ms eager Tensor().realize())
    self.tok_verify_buf = _StaticInt32Buf(n_draft + 1, device=self.tok_dev)
    self.tok_mtp_bufs = {sl: _StaticInt32Buf(sl, device=self.tok_dev) for sl in range(1, n_draft + 2)}
    self.tok_single_buf = _StaticInt32Buf(1, device=self.tok_dev)
    # Stochastic sampling static buffers directly on self.dev (AMD:0 host=True -> ZERO CPU<->AMD:0 edges!)
    self.sample_params_buf = _StaticFloat32Buf(3, device=self.dev)
    self.u_draft_buf = _StaticFloat32Buf(n_draft, device=self.dev)
    self.u_verify_buf = _StaticFloat32Buf(n_draft + 1, device=self.dev)

    self.v_prefill_pos = UOp.variable("start_pos", 0, self.max_context - 1)
    self.v_prefill_toks = UOp.variable("toks", 1, chunk_size)
    self.v_prefill_toks_sparse = UOp.variable("toks_sp", 1, self.sparse_chunk_size)
    self.v_verify_pos = UOp.variable("start_pos", 0, self.max_context - (n_draft + 1))
    self.v_mtp_pos = {
      step_len: UOp.variable("start_pos", 0, self.max_context - step_len)
      for step_len in range(1, n_draft + 2)
    }
    self.v_draft_pos = [UOp.variable(f"draft_pos_{j}", 0, self.max_context - 1) for j in range(n_draft)]
    tail_max = max(self.qsa_kpool - 1, 1)
    self.v_verify_tails = [UOp.variable(f"qsa_tail_{t}", 0, tail_max) for t in range(n_draft + 1)]
    self.v_mtp_tail = UOp.variable("mtp_qsa_tail", 0, tail_max)
    self.v_draft_tails = [UOp.variable(f"draft_qsa_tail_{j}", 0, tail_max) for j in range(n_draft)]

    self.prefill_jits: dict[bool, TinyJit] = {}
    self.verify_jits: dict[tuple[bool, bool], TinyJit] = {}
    self.verify_stoch_jits: dict[tuple[bool, bool, bool], TinyJit] = {}
    self.mtp_step_jits: dict[tuple[int, int, bool, bool], TinyJit] = {}
    self.draft_all_jits: dict[tuple[int, bool], TinyJit] = {}
    self.draft_stoch_jits: dict[tuple[int, bool, bool, bool], TinyJit] = {}

    @TinyJit
    def _clone_h1(h_src: Tensor) -> Tensor:
      return h_src.clone().contiguous()
    self._clone_h1_jit = _clone_h1

  def can_fast_qsa(self, end_pos: int) -> bool:
    # Exact: for any q_pos = end_pos - 1 <= top_k + kpool - 2 (2050), n_complete = (q_pos + 1) // kpool <= top_k // kpool (512),
    # so topk_mask selects ALL complete pools + tail = 100% of causal tokens!
    return self.qsa_top_k > 0 and self.max_context > self.qsa_top_k and end_pos <= self.qsa_top_k + self.qsa_kpool - 1

  def can_sparse_qsa(self, first_q_pos: int, end_pos: int) -> bool:
    return (
      self.qsa_is_qsa
      and self.qsa_top_k > 0
      and self.max_context > self.qsa_top_k
      and not self.can_fast_qsa(end_pos)
      and (first_q_pos + 1) >= self.qsa_top_k
    )

  def prefill_step(self, tokens_chunk: Tensor, pending_h: Tensor, pos: int, n_toks: int) -> tuple[Tensor, Tensor, Tensor]:
    fast_qsa = self.can_fast_qsa(pos + n_toks)
    jit = self.prefill_jits.get(fast_qsa)
    if jit is None:
      model, mtp, dev = self.model, self.mtp_head, self.dev

      @TinyJit
      def _prefill(toks_c: Tensor, pend_h: Tensor, sp: UOp) -> tuple[Tensor, Tensor, Tensor]:
        x = _embed_tokens(model, toks_c)
        t = toks_c.to(x.device) if toks_c.device != x.device else toks_c
        if hasattr(model, "token_embd_norm"):
          x = model.token_embd_norm(x)
        if (hc := model.config.hc) is not None:
          x = x.unsqueeze(2).expand(*x.shape[:2], hc.count, x.shape[-1]).contiguous()
        idx_mask, pre = None, None
        use_rdna3_sp = self.has_rdna3_sparse_prefill and not fast_qsa
        for blk in model.blk:
          if fast_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None:
            x, idx_mask, pre = _qsa_block_fast(blk, x, (sp,), t, pre)
          elif use_rdna3_sp and isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa and not blk.config.sliding_window:
            x, idx_mask, pre = _qsa_block_sparse_prefill(blk, x, (sp,), t, pre)
          else:
            x, idx_mask, pre = blk(x, (sp,), idx_mask, t, pre)
            if isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
              idx_mask = None  # QSA layers own independent indexers; never carry (1,1,T,S) mask across 30 GDN blocks
        h_chunk = x  # (1, nt, hc, dim)
        nt = h_chunk.shape[1]

        # Pair tokens_chunk[k] with [pending_h, h_chunk[0], ..., h_chunk[nt-2]] without zero-length slices
        h_all = pend_h.cat(h_chunk, dim=1)
        h_shifted = h_all[:, :nt]
        mtp_anchor = mtp.catchup_kv(toks_c, h_shifted, (sp,), fast_qsa=fast_qsa)

        new_pending_h = h_chunk[:, -1:].contiguous()
        last_mixed = model.output_hc.mix(new_pending_h)[0] if hasattr(model, "output_hc") else new_pending_h.mean(2)
        last_logits = _project_logits(model, last_mixed, dev)[:, -1].contiguous()
        return last_logits, new_pending_h, mtp_anchor

      jit = _prefill
      self.prefill_jits[fast_qsa] = jit
    sp = self.v_prefill_pos.bind(pos)
    return jit(tokens_chunk, pending_h, sp)

  def verify_step(self, tokens_verify: Tensor, pos: int, *, greedy: bool) -> tuple[Tensor, Tensor]:
    end_pos = pos + self.n_draft + 1
    fast_qsa = self.can_fast_qsa(end_pos)
    sparse_qsa = self.can_sparse_qsa(pos, end_pos)
    key = (fast_qsa, sparse_qsa, greedy)
    jit = self.verify_jits.get(key)
    if jit is None:
      model, rb, n_draft, dev, pad_sdot4 = self.model, self.rollback, self.n_draft, self.dev, self.pad_sdot4

      @TinyJit
      def _verify(toks_v: Tensor, sp: UOp, *tails: UOp) -> tuple[Tensor, Tensor]:
        with _pad_sdot4_context(pad_sdot4):
          if _can_fused_hc_trunk(model, dev):
            mixed, h_verify = _verify_trunk_fused_hc(model, rb, toks_v, sp, tails, n_draft, fast_qsa, sparse_qsa)
          else:
            x = _embed_tokens(model, toks_v)
            need_tok = any(hasattr(blk, "ffn_gate_tid2eid") for blk in model.blk)
            t = (toks_v.to(x.device) if toks_v.device != x.device else toks_v) if need_tok else None
            if hasattr(model, "token_embd_norm"):
              x = model.token_embd_norm(x)
            if (hc := model.config.hc) is not None:
              x = x.unsqueeze(2).expand(*x.shape[:2], hc.count, x.shape[-1]).contiguous()
            idx_mask, pre = None, None
            for i, blk in enumerate(model.blk):
              if isinstance(blk, GatedDeltaNetBlock):
                x, idx_mask, pre = _verify_gdn_block(
                  blk, x, (sp,), idx_mask, t, pre, rb.gdn_bufs[i], rb.ple_bufs.get(i), n_draft
                )
              elif fast_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None:
                x, idx_mask, pre = _qsa_block_fast(blk, x, (sp,), t, pre)
              elif sparse_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
                x, idx_mask, pre = _qsa_block_sparse(blk, x, (sp,), tails, t, pre)
              else:
                x, idx_mask, pre = blk(x, (sp,), idx_mask, t, pre)
                if isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
                  idx_mask = None
            h_verify = x.contiguous()  # (1, n_draft + 1, hc, dim)
            mixed = model.output_hc.mix(h_verify)[0] if hasattr(model, "output_hc") else h_verify.mean(2)
          logits = _project_logits(model, mixed, dev)  # (1, n_draft + 1, vocab_padded)
          if greedy:
            if _rdna3_samp_ok(dev) and int(logits.shape[-1]) >= 1024:
              return _rdna3_argmax(logits[0]), h_verify
            return logits[0].argmax(-1).cast(dtypes.int32).contiguous(), h_verify
          return logits.contiguous(), h_verify

      jit = _verify
      self.verify_jits[key] = jit
    if sparse_qsa:
      t_binds = tuple(self.v_verify_tails[j].bind((pos + j + 1) % self.qsa_kpool) for j in range(self.n_draft + 1))
      return jit(tokens_verify, self.v_verify_pos.bind(pos), *t_binds)
    return jit(tokens_verify, self.v_verify_pos.bind(pos))

  def mtp_step(self, tokens_mtp: Tensor, h_mtp: Tensor, pos: int, *, greedy: bool) -> tuple[Tensor, Tensor]:
    step_len = int(tokens_mtp.shape[1])
    h_in_len = int(h_mtp.shape[1])
    end_pos = pos + step_len
    fast_qsa = self.can_fast_qsa(end_pos)
    sparse_qsa = self.can_sparse_qsa(end_pos - 1, end_pos)
    key = (step_len, h_in_len, fast_qsa, sparse_qsa, greedy)
    jit = self.mtp_step_jits.get(key)
    if jit is None:
      mtp, pad_sdot4 = self.mtp_head, self.pad_sdot4

      @TinyJit
      def _step(toks: Tensor, h_in: Tensor, sp: UOp, *tail_u: UOp) -> tuple[Tensor, Tensor]:
        with _pad_sdot4_context(pad_sdot4):
          h_use = h_in if h_in_len == step_len else h_in[:, :step_len]
          return mtp.step(toks, h_use, (sp,), fast_qsa=fast_qsa, qsa_tail=tail_u[0] if tail_u else None, greedy=greedy)

      jit = _step
      self.mtp_step_jits[key] = jit
    sp = self.v_mtp_pos[step_len].bind(pos)
    if sparse_qsa:
      return jit(tokens_mtp, h_mtp, sp, self.v_mtp_tail.bind(end_pos % self.qsa_kpool))
    return jit(tokens_mtp, h_mtp, sp)

  def draft_all_greedy(self, tokens_step0: list[int], h_full: Tensor, step0_pos: int, anchor_pos: int) -> Tensor:
    """Run ALL K = n_draft greedy draft steps in ONE single TinyJit with ZERO intermediate CPU syncs or clones!"""
    step_len = len(tokens_step0)
    end_pos = anchor_pos + self.n_draft
    fast_qsa = self.can_fast_qsa(end_pos)
    sparse_qsa = self.can_sparse_qsa(anchor_pos, end_pos)
    key = (step_len, fast_qsa, sparse_qsa)
    jit = self.draft_all_jits.get(key)
    if jit is None:
      mtp, n_draft, tok_dev, pad_sdot4 = self.mtp_head, self.n_draft, self.tok_dev, self.pad_sdot4

      @TinyJit
      def _draft_all(tok0: Tensor, h_src: Tensor, sp0: UOp, *rest: UOp) -> Tensor:
        with _pad_sdot4_context(pad_sdot4):
          sp_rest = rest[: n_draft - 1]
          tails = rest[n_draft - 1 :] if sparse_qsa else ()
          h0 = h_src[:, :step_len]
          d_tok, h_mtp = mtp.step(tok0, h0, (sp0,), fast_qsa=fast_qsa, qsa_tail=tails[0] if tails else None, greedy=True)
          if n_draft == 1:
            return d_tok.contiguous()
          Tensor.realize(d_tok, h_mtp)
          drafts = [d_tok]
          for j_idx, sp_j in enumerate(sp_rest, start=1):
            d_in = d_tok.reshape(1, 1)
            if d_in.device != tok_dev:
              d_in = d_in.to(tok_dev)
            d_tok, h_mtp = mtp.step(d_in, h_mtp, (sp_j,), fast_qsa=fast_qsa, qsa_tail=tails[j_idx] if tails else None, greedy=True)
            Tensor.realize(d_tok, h_mtp)
            drafts.append(d_tok)
          return Tensor.cat(*drafts, dim=0).contiguous()

      jit = _draft_all
      self.draft_all_jits[key] = jit

    tok0_t = self.tok_mtp_bufs[step_len].write(tokens_step0)
    sp0 = self.v_mtp_pos[step_len].bind(step0_pos)
    sp_rest = tuple(self.v_draft_pos[j].bind(anchor_pos + j) for j in range(1, self.n_draft))
    if sparse_qsa:
      t_binds = tuple(self.v_draft_tails[j].bind((anchor_pos + j + 1) % self.qsa_kpool) for j in range(self.n_draft))
      return jit(tok0_t, h_full, sp0, *sp_rest, *t_binds)
    return jit(tok0_t, h_full, sp0, *sp_rest)

  def draft_all_stochastic(
    self,
    tokens_step0: list[int],
    h_full: Tensor,
    step0_pos: int,
    anchor_pos: int,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    u_draws: list[float],
  ) -> tuple[Tensor, Tensor]:
    """Fused GPU stochastic draft: runs ALL K draft steps + (temp/top_k/top_p) sampling in ONE TinyJit!

    Returns:
      - draft_ids_t: (K,) int32 on dev (only 4*K bytes read back to CPU!)
      - q_probs:     (K, V) float32 KEPT ON GPU for exact lossless verification (zero 248k CPU copy!)
    """
    step_len = len(tokens_step0)
    end_pos = anchor_pos + self.n_draft
    fast_qsa = self.can_fast_qsa(end_pos)
    sparse_qsa = self.can_sparse_qsa(anchor_pos, end_pos)
    has_top_k = 0 < top_k < self.model.config.vocab_size
    has_top_p = 0.0 < top_p < 1.0
    compact_m = (32 if top_k <= 32 else 64) if (has_top_k and top_k <= 64 and self.model.config.vocab_size >= 64) else 0
    key = (step_len, fast_qsa, sparse_qsa, has_top_k, has_top_p, compact_m)
    jit = self.draft_stoch_jits.get(key)
    if jit is None:
      mtp, n_draft, dev, tok_dev, pad_sdot4 = self.mtp_head, self.n_draft, self.dev, self.tok_dev, self.pad_sdot4

      @TinyJit
      def _draft_stoch(
        tok0: Tensor, h_src: Tensor, params: Tensor, u_dev: Tensor, sp0: UOp, *rest: UOp
      ) -> tuple[Tensor, Tensor]:
        with _pad_sdot4_context(pad_sdot4):
          sp_rest = rest[: n_draft - 1]
          tails = rest[n_draft - 1 :] if sparse_qsa else ()
          inv_temp, top_k_f, top_p_f = params[0], params[1], params[2]

          h0 = h_src[:, :step_len]
          d_logits, h_mtp = mtp.step(tok0, h0, (sp0,), fast_qsa=fast_qsa, qsa_tail=tails[0] if tails else None, greedy=False)
          use_rdna3_samp = compact_m > 0 and _rdna3_samp_ok(dev) and int(d_logits.shape[-1]) >= 1024
          if use_rdna3_samp:
            q_pk0, d_tok = _rdna3_topk_topp(d_logits, params, u_dev, u_offset=0, m_slots=compact_m, has_top_p=has_top_p)
            assert d_tok is not None
            q_0 = q_pk0[0]
          elif compact_m > 0:
            q_ids_0, q_p_0 = _compact_filtered_probs_gpu(d_logits, inv_temp, top_k_f, top_p_f, m_slots=compact_m, has_top_p=has_top_p)
            d_tok = _gpu_categorical_compact(q_ids_0[0], q_p_0[0], u_dev[0]).reshape(1)
            q_0 = Tensor.stack(q_p_0[0], q_ids_0[0].cast(dtypes.float32), dim=0).contiguous()
          else:
            q_0 = _filtered_probs_gpu(d_logits, inv_temp, top_k_f, top_p_f, has_top_k=has_top_k, has_top_p=has_top_p)[0]
            d_tok = _gpu_categorical(q_0, u_dev[0]).reshape(1)
          if n_draft == 1:
            return d_tok.contiguous(), q_0.unsqueeze(0).contiguous()

          Tensor.realize(d_tok, h_mtp, q_0)
          drafts = [d_tok]
          q_list = [q_0]
          for j_idx, sp_j in enumerate(sp_rest, start=1):
            d_in = d_tok.reshape(1, 1)
            if d_in.device != tok_dev:
              d_in = d_in.to(tok_dev)
            d_logits, h_mtp = mtp.step(d_in, h_mtp, (sp_j,), fast_qsa=fast_qsa, qsa_tail=tails[j_idx] if tails else None, greedy=False)
            if use_rdna3_samp:
              q_pkj, d_tok = _rdna3_topk_topp(d_logits, params, u_dev, u_offset=j_idx, m_slots=compact_m, has_top_p=has_top_p)
              assert d_tok is not None
              q_j = q_pkj[0]
            elif compact_m > 0:
              q_ids_j, q_p_j = _compact_filtered_probs_gpu(d_logits, inv_temp, top_k_f, top_p_f, m_slots=compact_m, has_top_p=has_top_p)
              d_tok = _gpu_categorical_compact(q_ids_j[0], q_p_j[0], u_dev[j_idx]).reshape(1)
              q_j = Tensor.stack(q_p_j[0], q_ids_j[0].cast(dtypes.float32), dim=0).contiguous()
            else:
              q_j = _filtered_probs_gpu(d_logits, inv_temp, top_k_f, top_p_f, has_top_k=has_top_k, has_top_p=has_top_p)[0]
              d_tok = _gpu_categorical(q_j, u_dev[j_idx]).reshape(1)
            Tensor.realize(d_tok, h_mtp, q_j)
            drafts.append(d_tok)
            q_list.append(q_j)
          return Tensor.cat(*drafts, dim=0).contiguous(), Tensor.stack(*q_list, dim=0).contiguous()

      jit = _draft_stoch
      self.draft_stoch_jits[key] = jit

    tok0_t = self.tok_mtp_bufs[step_len].write(tokens_step0)
    params_t = self.sample_params_buf.write([1.0 / temperature, float(top_k), float(top_p)])
    u_t = self.u_draft_buf.write(u_draws)
    sp0 = self.v_mtp_pos[step_len].bind(step0_pos)
    sp_rest = tuple(self.v_draft_pos[j].bind(anchor_pos + j) for j in range(1, self.n_draft))
    if sparse_qsa:
      t_binds = tuple(self.v_draft_tails[j].bind((anchor_pos + j + 1) % self.qsa_kpool) for j in range(self.n_draft))
      return jit(tok0_t, h_full, params_t, u_t, sp0, *sp_rest, *t_binds)
    return jit(tok0_t, h_full, params_t, u_t, sp0, *sp_rest)

  def verify_step_stochastic(
    self,
    tokens_verify: Tensor,
    draft_ids_gpu: Tensor,
    q_probs: Tensor,
    pos: int,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    u_draws: list[float],
  ) -> tuple[Tensor, Tensor]:
    """Fused GPU lossless Leviathan et al. speculative verification (ZERO 248k CPU logit copies!).

    Computes filtered target distribution p(x) for all K+1 positions on GPU, checks acceptance
    u_j * q_j(d_j) < p_j(d_j) on GPU, and samples the exact bonus/residual token from
    norm(max(0, p_i - q_i)) (or p_K if all K accepted) on GPU.
    Returns (meta_i32=[n_acc, bonus_tok] (8 bytes!), h_verify).
    """
    end_pos = pos + self.n_draft + 1
    fast_qsa = self.can_fast_qsa(end_pos)
    sparse_qsa = self.can_sparse_qsa(pos, end_pos)
    has_top_k = 0 < top_k < self.model.config.vocab_size
    has_top_p = 0.0 < top_p < 1.0
    compact_m = (32 if top_k <= 32 else 64) if (has_top_k and top_k <= 64 and self.model.config.vocab_size >= 64) else 0
    key = (fast_qsa, sparse_qsa, has_top_k, has_top_p, compact_m)
    jit = self.verify_stoch_jits.get(key)
    if jit is None:
      model, rb, n_draft, dev, pad_sdot4 = self.model, self.rollback, self.n_draft, self.dev, self.pad_sdot4

      @TinyJit
      def _verify_stoch(
        toks_v: Tensor, d_ids: Tensor, q_p: Tensor, params: Tensor, u_dev: Tensor, sp: UOp, *tails: UOp
      ) -> tuple[Tensor, Tensor]:
        with _pad_sdot4_context(pad_sdot4):
          if _can_fused_hc_trunk(model, dev):
            mixed, h_verify = _verify_trunk_fused_hc(model, rb, toks_v, sp, tails, n_draft, fast_qsa, sparse_qsa)
          else:
            x = _embed_tokens(model, toks_v)
            need_tok = any(hasattr(blk, "ffn_gate_tid2eid") for blk in model.blk)
            t = (toks_v.to(x.device) if toks_v.device != x.device else toks_v) if need_tok else None
            if hasattr(model, "token_embd_norm"):
              x = model.token_embd_norm(x)
            if (hc := model.config.hc) is not None:
              x = x.unsqueeze(2).expand(*x.shape[:2], hc.count, x.shape[-1]).contiguous()
            idx_mask, pre = None, None
            for i, blk in enumerate(model.blk):
              if isinstance(blk, GatedDeltaNetBlock):
                x, idx_mask, pre = _verify_gdn_block(
                  blk, x, (sp,), idx_mask, t, pre, rb.gdn_bufs[i], rb.ple_bufs.get(i), n_draft
                )
              elif fast_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None:
                x, idx_mask, pre = _qsa_block_fast(blk, x, (sp,), t, pre)
              elif sparse_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
                x, idx_mask, pre = _qsa_block_sparse(blk, x, (sp,), tails, t, pre)
              else:
                x, idx_mask, pre = blk(x, (sp,), idx_mask, t, pre)
                if isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
                  idx_mask = None
            h_verify = x.contiguous()
            mixed = model.output_hc.mix(h_verify)[0] if hasattr(model, "output_hc") else h_verify.mean(2)
          logits = _project_logits(model, mixed, dev)[0]  # (K + 1, V) on dev

          inv_temp, top_k_f, top_p_f = params[0], params[1], params[2]
          prefix_ok = (d_ids[0] * 0 + 1).cast(dtypes.int32)
          n_acc = (d_ids[0] * 0).cast(dtypes.int32)
          if compact_m > 0 and _rdna3_samp_ok(dev) and int(logits.shape[-1]) >= 1024:
            p_packed, _ = _rdna3_topk_topp(logits, params, None, m_slots=compact_m, has_top_p=has_top_p)
            meta_i32 = _rdna3_leviathan(p_packed, q_p, d_ids, u_dev, n_draft=n_draft, m_slots=compact_m)
            return meta_i32, h_verify
          if compact_m > 0:
            # Compact M-slot exact Leviathan verification & residual (10x less VRAM traffic, <1e-6 exact!)
            p_ids, p_probs = _compact_filtered_probs_gpu(
              logits, inv_temp, top_k_f, top_p_f, m_slots=compact_m, has_top_p=has_top_p
            )
            q_probs_m = q_p[:, 0, :]
            q_ids_m = q_p[:, 1, :].cast(dtypes.int32)
            res_dists = []
            for j in range(n_draft):
              dj = d_ids[j]
              p_dj = (p_ids[j] == dj).where(p_probs[j], 0.0).sum()
              q_dj = (q_ids_m[j] == dj).where(q_probs_m[j], 0.0).sum()
              acc_j = (u_dev[j] * q_dj < p_dj).cast(dtypes.int32)
              prefix_ok = prefix_ok * acc_j
              n_acc = n_acc + prefix_ok
              # Exact residual max(0, p_j - q_j) supported strictly on p_ids[j] (M x M match!)
              match_pq = (p_ids[j].unsqueeze(-1) == q_ids_m[j].unsqueeze(-2)) & (p_ids[j].unsqueeze(-1) >= 0)
              q_at_p = match_pq.where(q_probs_m[j].unsqueeze(-2), 0.0).sum(-1)
              res_j = (p_probs[j] - q_at_p).maximum(0.0)
              res_sum = res_j.sum()
              dist_j = (res_sum > 0.0).where(res_j / res_sum.maximum(1e-30), p_probs[j])
              res_dists.append(dist_j)
            n_acc = n_acc.contiguous()
            bonus_dist = p_probs[n_draft]
            bonus_ids = p_ids[n_draft]
            for j in range(n_draft):
              is_j = (n_acc == j)
              bonus_dist = is_j.where(res_dists[j], bonus_dist)
              bonus_ids = is_j.where(p_ids[j], bonus_ids)
            bonus_tok = _gpu_categorical_compact(bonus_ids.contiguous(), bonus_dist.contiguous(), u_dev[n_draft])
          else:
            p_all = _filtered_probs_gpu(logits, inv_temp, top_k_f, top_p_f, has_top_k=has_top_k, has_top_p=has_top_p)
            for j in range(n_draft):
              dj = d_ids[j]
              p_dj = p_all[j][dj].contiguous()
              q_dj = q_p[j][dj].contiguous()
              acc_j = (u_dev[j] * q_dj < p_dj).cast(dtypes.int32)
              prefix_ok = prefix_ok * acc_j
              n_acc = n_acc + prefix_ok
            n_acc = n_acc.contiguous()

            bonus_dist = p_all[n_draft]
            for j in range(n_draft):
              res_j = (p_all[j] - q_p[j]).maximum(0.0).contiguous()
              res_sum = res_j.sum().contiguous()
              dist_j = (res_sum > 0.0).where(res_j, p_all[j])
              bonus_dist = (n_acc == j).where(dist_j, bonus_dist)
            bonus_dist = bonus_dist.contiguous()
            bonus_tok = _gpu_categorical(bonus_dist, u_dev[n_draft])
          meta_i32 = Tensor.stack(n_acc, bonus_tok).cast(dtypes.int32).contiguous()
          return meta_i32, h_verify

      jit = _verify_stoch
      self.verify_stoch_jits[key] = jit

    params_t = self.sample_params_buf.write([1.0 / temperature, float(top_k), float(top_p)])
    u_t = self.u_verify_buf.write(u_draws)
    if sparse_qsa:
      t_binds = tuple(self.v_verify_tails[j].bind((pos + j + 1) % self.qsa_kpool) for j in range(self.n_draft + 1))
      return jit(tokens_verify, draft_ids_gpu, q_probs, params_t, u_t, self.v_verify_pos.bind(pos), *t_binds)
    return jit(tokens_verify, draft_ids_gpu, q_probs, params_t, u_t, self.v_verify_pos.bind(pos))

  def prefill_range(
    self,
    seq: list[int],
    start_pos: int = 0,
    init_pending_h: Tensor | None = None,
    *,
    on_prefill_chunk: Callable[[], Any] | None = None,
  ) -> tuple[Tensor, Tensor]:
    """Prefill `seq[start_pos:]` in chunks, updating trunk + MTP KV caches, returning (last_logits, pending_h)."""
    model, mtp_head, dev, tok_dev = self.model, self.mtp_head, self.dev, self.tok_dev
    ple_layers = model.config.ple.layers if model.config.ple else ()
    prompt_len = len(seq)
    assert 0 <= start_pos < prompt_len <= model.max_context, f"invalid prefill range [{start_pos}, {prompt_len})"

    t_buf_len = model.max_context + self.chunk_size
    t_buf = Tensor(seq + [0] * (t_buf_len - prompt_len), dtype=dtypes.int32, device=tok_dev).reshape(1, t_buf_len).realize()
    if init_pending_h is not None:
      pending_h = init_pending_h.clone().contiguous().realize()
    else:
      pending_h = Tensor.zeros(1, 1, mtp_head.hc, mtp_head.dim, dtype=dtypes.float32, device=dev).contiguous().realize()

    # Per-chunk pipelined async QD=24 NVMe PLE prefetch (never mix 2 chunks in one batch future):
    # - Chunk 0 writes directly with 24 batched NVMe workers (~13ms), then BEFORE launching GPU
    #   prefill_step(chunk 0), we submit chunk 1 (and chunk 2 separately) so 24 NVMe workers run
    #   completely in parallel with GPU prefill -> ~1.3ms write + ~0.7ms submit on chunks 1..N!
    pos = start_pos
    last_logits: Tensor | None = None
    while pos < prompt_len:
      use_sparse_chunk = (
        self.sparse_chunk_size < self.chunk_size
        and not self.can_fast_qsa(pos + min(self.chunk_size, prompt_len - pos))
      )
      eff_chunk = self.sparse_chunk_size if use_sparse_chunk else self.chunk_size
      n_toks = min(eff_chunk, prompt_len - pos)
      for i in ple_layers:
        model.blk[i].ple.write_rows(seq, pos, n_toks, self.ple_pad)
      next_pos = pos + n_toks
      if ple_layers and next_pos < prompt_len:
        pf1 = min(eff_chunk, prompt_len - next_pos)
        next2_pos = next_pos + pf1
        pf2 = min(eff_chunk, prompt_len - next2_pos) if next2_pos < prompt_len else 0
        for i in ple_layers:
          ple_mod = model.blk[i].ple
          if hasattr(ple_mod.table, "prefetch_range"):
            ple_mod.table.prefetch_range(ple_mod.ple, seq, next_pos, pf1)
            if pf2 > 0:
              ple_mod.table.prefetch_range(ple_mod.ple, seq, next2_pos, pf2)
      sp = self.v_prefill_pos.bind(pos)
      nt = (self.v_prefill_toks_sparse if use_sparse_chunk else self.v_prefill_toks).bind(n_toks)
      last_logits, new_pending_h, _ = self.prefill_step(t_buf[:, sp : sp + nt].contiguous(), pending_h, pos, n_toks)
      pending_h = self._clone_h1_jit(new_pending_h)
      is_last = next_pos >= prompt_len
      if on_prefill_chunk is not None:
        Device[dev].synchronize()
        try:
          on_prefill_chunk(is_last)
        except TypeError:
          on_prefill_chunk()
      pos = next_pos

    assert last_logits is not None
    return last_logits, pending_h

  def commit_turn_prefix(
    self,
    prev_pos: int,
    kept_in_round: int,
    n_acc: int,
    emitted: list[int],
    h_verify: Tensor,
  ) -> tuple[int, Tensor]:
    """Leave trunk (GDN+QSA+PLE) and MTP (blk.40) KV caches 100% exact through `0 .. prev_pos + kept_in_round - 1`.

    Called once at the end of a turn (including early stop on `max_tokens` or `stop_ids` mid-round)
    so a subsequent turn whose prompt extends `committed_ids` can resume cleanly without re-prefilling.
    """
    assert 1 <= kept_in_round <= n_acc + 1
    if kept_in_round < n_acc + 1:
      # Rewind DeltaNet + PLE back from (n_acc + 1) to kept_in_round steps (sub-ms, zero trunk replay)
      self.rollback.rewind(kept_in_round)
    committed_len = prev_pos + kept_in_round
    pending_h = h_verify[:, kept_in_round - 1 : kept_in_round].clone().contiguous().realize()
    n_catch = kept_in_round - 1
    if n_catch > 0:
      toks_c = self.tok_mtp_bufs[n_catch].write(emitted[:n_catch])
      h_c = h_verify[:, :n_catch].clone().contiguous().realize()
      fast_qsa = self.can_fast_qsa(committed_len)
      sp_c = self.v_mtp_pos[n_catch].bind(prev_pos + 1)
      self.mtp_head.catchup_kv(toks_c, h_c, (sp_c,), fast_qsa=fast_qsa).realize()
    return committed_len, pending_h

  def generate_rounds(
    self,
    tokens: list[int],
    *,
    max_tokens: int | None = None,
    start_pos: int = 0,
    init_pending_h: Tensor | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    stop_ids: set[int] | frozenset[int] | None = None,
    seed: int = 0,
    stats: MTPStats | None = None,
    on_prefill_chunk: Callable[[], Any] | None = None,
    on_verify_step: Callable[[], Any] | None = None,
    on_before_verify: Callable[[], Any] | None = None,
  ) -> Iterator[tuple[list[int], dict[str, Any]]]:
    """Stream `(emitted_chunk, round_meta)` per round with hooks for ExclusiveMoECache & exact prefix commit."""
    model, mtp_head, dev, n_draft = self.model, self.mtp_head, self.dev, self.n_draft
    greedy = temperature <= 0.0
    rng = random.Random(seed)
    ple_layers = model.config.ple.layers if model.config.ple else ()
    seq = list(tokens)
    prompt_len = len(seq)
    if prompt_len >= model.max_context:
      self.last_committed_ids: list[int] = seq[:start_pos]
      self.last_pending_h: Tensor | None = init_pending_h
      return

    model._cached_tokens = []
    self.last_committed_ids = []
    self.last_pending_h = None

    # ---- Phase 1: Chunked prefill (full or suffix from start_pos) ----
    t0 = time.perf_counter()
    last_logits, pending_h = self.prefill_range(
      seq, start_pos=start_pos, init_pending_h=init_pending_h, on_prefill_chunk=on_prefill_chunk
    )
    anchor, _ = _sample_from_logits(last_logits[0], temperature, rng, top_p=top_p, top_k=top_k)
    dt_prefill = time.perf_counter() - t0
    if stats is not None:
      stats.t_prefill += dt_prefill
    pos = prompt_len
    seq.append(anchor)
    emitted_total = 1
    if stats is not None:
      stats.emitted += 1

    # Default prefix state right after prefill (trunk & MTP exact through 0..prompt_len-1)
    committed_len = prompt_len
    committed_h = pending_h
    stopped = (stop_ids is not None and anchor in stop_ids) or (max_tokens is not None and emitted_total >= max_tokens)

    try:
      yield [anchor], {
        "phase": "prefill",
        "prefill_ms": dt_prefill * 1000.0,
        "prefill_tokens": prompt_len - start_pos,
        "cached_prefix_tokens": start_pos,
      }
      if stopped:
        return

      h_init = pending_h.pad(((0, 0), (0, n_draft), (0, 0), (0, 0))).contiguous().realize()
      mtp_step0_tokens: list[int] = [anchor]
      mtp_step0_h_full: Tensor = h_init
      mtp_step0_pos: int = pos

      # ---- Phase 2: Speculative Draft + Verify Loop ----
      while pos + n_draft + 1 <= model.max_context:
        prev_pos = pos

        # 2a. Draft K = n_draft tokens with MTP head
        t_d0 = time.perf_counter()
        draft_probs: list[Tensor] = []
        draft_out_gpu: Tensor | None = None
        q_probs_gpu: Tensor | None = None
        if greedy and self.fuse_draft:
          draft_out = self.draft_all_greedy(mtp_step0_tokens, mtp_step0_h_full, mtp_step0_pos, pos)
          draft_ids = [int(x) for x in draft_out.tolist()]
        elif (not greedy) and self.fuse_draft:
          u_draft = [(rng.getrandbits(24) + 0.5) / (1 << 24) for _ in range(n_draft)]
          draft_out_gpu, q_probs_gpu = self.draft_all_stochastic(
            mtp_step0_tokens, mtp_step0_h_full, mtp_step0_pos, pos,
            temperature=temperature, top_k=top_k, top_p=top_p, u_draws=u_draft,
          )
          draft_ids = [int(x) for x in draft_out_gpu.tolist()]
        else:
          draft_ids = []
          tok0_t = self.tok_mtp_bufs[len(mtp_step0_tokens)].write(mtp_step0_tokens)
          d_out, h_mtp = self.mtp_step(tok0_t, mtp_step0_h_full, mtp_step0_pos, greedy=greedy)
          if greedy:
            d_tok = int(d_out[0].item())
          else:
            d_tok, d_q = _sample_from_logits(d_out[0], temperature, rng, top_p=top_p, top_k=top_k)
            if d_q is not None:
              draft_probs.append(d_q)
          draft_ids.append(d_tok)

          for j in range(1, n_draft):
            h_in = self._clone_h1_jit(h_mtp)
            tok_j_t = self.tok_single_buf.write([d_tok])
            d_out, h_mtp = self.mtp_step(tok_j_t, h_in, pos + j, greedy=greedy)
            if greedy:
              d_tok = int(d_out[0].item())
            else:
              d_tok, d_q = _sample_from_logits(d_out[0], temperature, rng, top_p=top_p, top_k=top_k)
              if d_q is not None:
                draft_probs.append(d_q)
            draft_ids.append(d_tok)
        dt_draft = time.perf_counter() - t_d0
        if stats is not None:
          stats.t_draft += dt_draft

        # 2a'. Finalize previous round's draft-overlapped cache step right before verify_step!
        dt_cache_fin = 0.0
        if on_before_verify is not None:
          t_cf0 = time.perf_counter()
          on_before_verify()
          dt_cache_fin = time.perf_counter() - t_cf0
          if stats is not None:
            stats.t_cache_ctrl += dt_cache_fin

        # 2b. Verify [anchor, d_0, ..., d_{K-1}] in a single T = K + 1 trunk forward pass
        t_v0 = time.perf_counter()
        verify_tokens = [anchor, *draft_ids]
        verify_seq = seq + draft_ids
        for i in ple_layers:
          model.blk[i].ple.write_rows(verify_seq, pos, n_draft + 1, self.ple_pad)
        v_tok_t = self.tok_verify_buf.write(verify_tokens)

        # 2c. Exact verification (greedy or GPU-fused lossless Leviathan et al. rejection sampling!)
        if greedy:
          verify_out, h_verify = self.verify_step(v_tok_t, pos, greedy=True)
          target_preds = verify_out.tolist()
          dt_verify = time.perf_counter() - t_v0
          n_acc = 0
          for j in range(n_draft):
            if target_preds[j] == draft_ids[j]:
              n_acc += 1
            else:
              break
          bonus = int(target_preds[n_acc])
        elif q_probs_gpu is not None and draft_out_gpu is not None:
          u_ver = [(rng.getrandbits(24) + 0.5) / (1 << 24) for _ in range(n_draft + 1)]
          meta_i32, h_verify = self.verify_step_stochastic(
            v_tok_t, draft_out_gpu, q_probs_gpu, pos, temperature=temperature, top_k=top_k, top_p=top_p, u_draws=u_ver
          )
          n_acc, bonus = (int(x) for x in meta_i32.tolist())
          dt_verify = time.perf_counter() - t_v0
        else:
          verify_out, h_verify = self.verify_step(v_tok_t, pos, greedy=False)
          n_acc = 0
          bonus = -1
          for j in range(n_draft):
            p_j = _softmax_probs(verify_out[0, j], temperature, top_p=top_p, top_k=top_k).realize()
            q_j = draft_probs[j]
            dj = draft_ids[j]
            u = (rng.getrandbits(24) + 0.5) / (1 << 24)
            p_d = float(p_j[dj].item())
            q_d = float(q_j[dj].item())
            if u * q_d < p_d:
              n_acc += 1
            else:
              residual = (p_j - q_j).maximum(0.0).realize()
              u_res = (rng.getrandbits(24) + 0.5) / (1 << 24)
              bonus = _sample_from_probs(residual if float(residual.sum().item()) > 0.0 else p_j, u_res)
              break
          if bonus < 0:
            p_last = _softmax_probs(verify_out[0, n_draft], temperature, top_p=top_p, top_k=top_k).realize()
            u_last = (rng.getrandbits(24) + 0.5) / (1 << 24)
            bonus = _sample_from_probs(p_last, u_last)
          dt_verify = time.perf_counter() - t_v0

        if stats is not None:
          stats.t_verify += dt_verify

        # 2c'. ExclusiveMoECache step hook (AMD:0 is ALREADY synced by target_preds readback!)
        dt_cache = dt_cache_fin
        cache_step_res = None
        if on_verify_step is not None:
          t_c0 = time.perf_counter()
          cache_step_res = on_verify_step()
          dt_sub = time.perf_counter() - t_c0
          dt_cache += dt_sub
          if stats is not None:
            stats.t_cache_ctrl += dt_sub

        # 2d. Rewind DeltaNet + PLE recurrent/conv states on reject (ZERO rewind if all K drafts accepted!)
        dt_rewind = 0.0
        if n_acc < n_draft:
          t_r0 = time.perf_counter()
          self.rollback.rewind(n_acc + 1)
          dt_rewind = time.perf_counter() - t_r0
          if stats is not None:
            stats.t_rewind += dt_rewind

        # 2e. Trim emitted chunk for stop_ids / max_tokens
        accepted_drafts = draft_ids[:n_acc]
        emitted = [*accepted_drafts, bonus]
        kept: list[int] = []
        hit_stop = False
        for tok in emitted:
          kept.append(tok)
          emitted_total += 1
          if (stop_ids is not None and tok in stop_ids) or (max_tokens is not None and emitted_total >= max_tokens):
            hit_stop = True
            break

        if stats is not None:
          stats.rounds += 1
          stats.drafted += n_draft
          stats.accepted += n_acc
          stats.emitted += len(kept)
          stats.accept_hist[n_acc] = stats.accept_hist.get(n_acc, 0) + 1
          stats.round_times.append((dt_draft, dt_verify, dt_rewind, n_acc))
          stats.cache_ctrl_times.append(dt_cache)

        seq.extend(kept)
        pos += len(kept)
        anchor = kept[-1]
        mtp_step0_tokens = [*accepted_drafts, bonus]
        mtp_step0_h_full = h_verify
        mtp_step0_pos = prev_pos + 1

        meta = {
          "phase": "decode",
          "draft_ms": dt_draft * 1000.0,
          "verify_ms": dt_verify * 1000.0,
          "rewind_ms": dt_rewind * 1000.0,
          "cache_ctrl_ms": dt_cache * 1000.0,
          "n_acc": n_acc,
          "n_draft": n_draft,
          "n_kept": len(kept),
          "cache_step": cache_step_res,
        }

        if hit_stop or (pos + n_draft + 1 > model.max_context):
          committed_len, committed_h = self.commit_turn_prefix(prev_pos, len(kept), n_acc, emitted, h_verify)
          yield kept, meta
          return

        # Track latest round state in case caller breaks early from generator
        last_round_info = (prev_pos, len(kept), n_acc, emitted, h_verify)
        yield kept, meta
        # Clear after resuming cleanly
        last_round_info = None
    finally:
      if on_before_verify is not None:
        try:
          on_before_verify()
        except Exception:
          pass
      # If caller broke out of generator early after a round yield, still commit exact prefix state!
      if "last_round_info" in locals() and last_round_info is not None:
        r_prev, r_kept, r_acc, r_emit, r_hv = last_round_info
        committed_len, committed_h = self.commit_turn_prefix(r_prev, r_kept, r_acc, r_emit, r_hv)
      self.last_committed_ids = seq[:committed_len]
      self.last_pending_h = committed_h


_MTPRunner = MTPSpeculativeRunner


def _softmax_probs(logits_1d: Tensor, temperature: float, top_p: float = 1.0, top_k: int = 0) -> Tensor:
  dev = logits_1d.device
  v = int(logits_1d.numel())
  inv_t = Tensor(1.0 / temperature, dtype=dtypes.float32, device=dev)
  tk = Tensor(float(top_k), dtype=dtypes.float32, device=dev)
  tp = Tensor(float(top_p), dtype=dtypes.float32, device=dev)
  return _filtered_probs_gpu(
    logits_1d.unsqueeze(0), inv_t, tk, tp, has_top_k=(0 < top_k < v), has_top_p=(0.0 < top_p < 1.0)
  )[0].contiguous()


def _sample_from_probs(probs_1d: Tensor, u: float) -> int:
  """Exact inverse-CDF categorical sample from positive (possibly unnormalized) 1D mass tensor."""
  return int(_gpu_categorical(probs_1d, Tensor(float(u), dtype=dtypes.float32, device=probs_1d.device)).item())


def _sample_from_logits(
  logits_1d: Tensor, temperature: float, rng: random.Random, *, top_p: float = 1.0, top_k: int = 0
) -> tuple[int, Tensor | None]:
  if temperature <= 0.0:
    return int(logits_1d.argmax(-1).item()), None
  probs = _softmax_probs(logits_1d, temperature, top_p=top_p, top_k=top_k).realize()
  u = (rng.getrandbits(24) + 0.5) / (1 << 24)
  return _sample_from_probs(probs, u), probs


def mtp_generate(
  model: Transformer,
  mtp_head: Qwen4MTPHead,
  tokens: list[int],
  n_draft: int = 1,
  chunk_size: int = 32,
  temperature: float = 0.0,
  top_p: float = 1.0,
  top_k: int = 0,
  seed: int = 0,
  snapshot_device: str | None = None,
  pad_sdot4: bool | None = None,
  fuse_draft: bool | None = None,
  stats: MTPStats | None = None,
  on_prefill_chunk: Callable[[], Any] | None = None,
  on_verify_step: Callable[[], Any] | None = None,
) -> Iterator[int]:
  """Speculative decoding generator using Qwen4's embedded blk.40 MTP head.

  Args:
    model: Loaded base `Transformer` (qwen4exp).
    mtp_head: Loaded `Qwen4MTPHead` attached to `model`.
    tokens: Prompt token IDs (len >= 1).
    n_draft: Number of speculative draft tokens K per round (K >= 1; K=1..3 typical).
    chunk_size: Prefill chunk size (forced to 1 if AMD custom GDN kernels are unavailable).
    temperature: 0.0 for greedy (bit-exact with base model.generate), >0.0 for exact rejection sampling.
    top_p: Nucleus sampling threshold when temperature > 0.0 (1.0 disables).
    seed: RNG seed for stochastic sampling.
    snapshot_device: Optional device for DeltaNet `saved_S` snapshots (e.g. "CPU" to save 60 MiB VRAM).
    pad_sdot4: Optional bool overriding MTP_PAD_SDOT4 env var (pads 2<=T<=3 large dense Linears to T=4).
    fuse_draft: Optional bool overriding MTP_FUSE_DRAFT env var (fuses all K greedy draft steps in 1 TinyJit).
    stats: Optional `MTPStats` populated in place.
    on_prefill_chunk: Optional callback invoked after each prefill chunk (e.g. `cache.step`).
    on_verify_step: Optional callback invoked after each verify pass (e.g. `lambda: cache.step(as_decode=True)`).
  """
  assert n_draft >= 1, f"n_draft must be >= 1, got {n_draft}"
  assert len(tokens) >= 1, "prompt must have at least 1 token"

  dev = _model_device(model)
  if model.has_recurrent_block and not amd_custom_kernels_supported(dev):
    chunk_size = 1

  use_pad_sdot4 = bool(getenv("MTP_PAD_SDOT4", 0)) if pad_sdot4 is None else bool(pad_sdot4)
  use_fuse_draft = bool(getenv("MTP_FUSE_DRAFT", 1)) if fuse_draft is None else bool(fuse_draft)
  runner_key = (id(model), n_draft, chunk_size, snapshot_device, use_pad_sdot4, use_fuse_draft)
  runner = mtp_head._runners.get(runner_key)
  if runner is None:
    runner = MTPSpeculativeRunner(
      model, mtp_head, n_draft=n_draft, chunk_size=chunk_size,
      snapshot_device=snapshot_device, pad_sdot4=use_pad_sdot4, fuse_draft=use_fuse_draft,
    )
    mtp_head._runners[runner_key] = runner

  for chunk, _meta in runner.generate_rounds(
    tokens,
    temperature=temperature,
    top_p=top_p,
    top_k=top_k,
    seed=seed,
    stats=stats,
    on_prefill_chunk=on_prefill_chunk,
    on_verify_step=on_verify_step,
  ):
    for tok in chunk:
      yield tok
