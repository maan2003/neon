"""Pure-TinyGrad DFlash-2 block-diffusion draft model for Qwen4-35B-A3B.

Implements ``RadixArk/Qwen4-35B-A3B-Dflash2`` (``DFlash2DraftModel``):
  - 5-layer causal sliding-window (W=2048) GQA transformer (H=16, Hkv=2, D=128, dim=2048, ffn=6144)
  - Per-sublayer grouped dynamic causal 2-tap depthwise convolutions (``kernel_size=2, group_size=16``)
  - 5-layer target context fusion (``fc: 10240 -> 2048``, ``hidden_norm``) from target layers
    ``target_layer_ids = [19, 23, 27, 31, 35]`` -> captured at Qwen4 ``blk[20, 24, 28, 32, 36]``
    after PLE (if any) and ``hc_attn.mix`` (exact match to ``radixark/sglang-day0-qwen4`` / PR #55182).
  - Low-rank bilinear CandidateSelector (``rank=256, top_k=16``) over target ``lm_head`` top-16
    unary candidates on proposal slots ``1..verify_k`` (``verify_k in 1..7``).
  - Constant 10.0 MiB FP16 sliding-window ring KV cache (2048 slots x 5 layers x 2 KV heads x 128).
  - Zero PyTorch and zero NumPy runtime dependency; supports FP16, BF16, and on-the-fly GGML Q8_0
    dense weights plus zero-VRAM ``AMD:0:host`` (or CPU/VRAM) codebooks.
"""

from __future__ import annotations

import array
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.model import Linear, Transformer

try:
  from dflash_lab.rdna3_dflash_kernels import (
    can_dflash_q5k_linear as _can_df_q5k,
    can_dflash_q6k_linear as _can_df_q6k,
    can_dflash_q8_linear as _can_df_q8,
    is_rdna3_dflash_supported as _df_rdna3_ok,
    rdna3_dflash_attn as _df_rdna3_attn,
    rdna3_dflash_conv_prep as _df_rdna3_conv_prep,
    rdna3_dflash_conv_res_rmsnorm as _df_rdna3_conv_res_rmsnorm,
    rdna3_dflash_dense_linear as _df_rdna3_dense,
    rdna3_dflash_kv_scatter as _df_rdna3_kv_scatter,
    rdna3_dflash_kv_scatter_tree as _df_rdna3_kv_scatter_tree,
    rdna3_dflash_q5k_convprep_linear as _df_rdna3_q5k_convprep,
    rdna3_dflash_q5k_linear as _df_rdna3_q5k,
    rdna3_dflash_q5k_swiglu_linear as _df_rdna3_q5k_swiglu,
    rdna3_dflash_q6k_linear as _df_rdna3_q6k,
    rdna3_dflash_q8_convprep_linear as _df_rdna3_q8_convprep,
    rdna3_dflash_q8_linear as _df_rdna3_q8,
    rdna3_dflash_q8_swiglu_linear as _df_rdna3_q8_swiglu,
    rdna3_dflash_qkv_norm_rope as _df_rdna3_qkv_norm_rope,
    rdna3_dflash_rmsnorm_f16 as _df_rdna3_rmsnorm_f16,
    rdna3_dflash_rope_cs as _df_rdna3_rope_cs,
    rdna3_dflash_selector as _df_rdna3_selector,
    rdna3_dflash_swiglu_f16 as _df_rdna3_swiglu_f16,
    rdna3_dflash_topk16 as _df_rdna3_topk16,
  )
except Exception:
  def _df_rdna3_ok(dev: str) -> bool: return False
  def _can_df_q5k(o: int, i: int, t: int, dev: str) -> bool: return False
  def _can_df_q8(o: int, i: int, t: int, dev: str) -> bool: return False
  def _can_df_q6k(o: int, i: int, t: int, dev: str) -> bool: return False
  _df_rdna3_q5k = _df_rdna3_q5k_convprep = _df_rdna3_q5k_swiglu = None  # type: ignore
  _df_rdna3_q8 = _df_rdna3_q6k = _df_rdna3_attn = _df_rdna3_topk16 = _df_rdna3_selector = None  # type: ignore
  _df_rdna3_q8_convprep = _df_rdna3_q8_swiglu = _df_rdna3_dense = _df_rdna3_rope_cs = None  # type: ignore
  _df_rdna3_rmsnorm_f16 = _df_rdna3_conv_prep = _df_rdna3_conv_res_rmsnorm = None  # type: ignore
  _df_rdna3_qkv_norm_rope = _df_rdna3_swiglu_f16 = _df_rdna3_kv_scatter = _df_rdna3_kv_scatter_tree = None  # type: ignore

try:
  from dflash_lab.rdna3_dflash_tree import (
    DDTree,
    build_ddtree_reference as _build_ddtree_ref,
    ddtree_packed_i32_len as _ddtree_packed_i32_len,
    rdna3_dflash_tree_selector as _df_rdna3_tree_selector,
    unpack_ddtree_packed as _unpack_ddtree_packed,
  )
except Exception:
  DDTree = None  # type: ignore
  _build_ddtree_ref = _ddtree_packed_i32_len = _df_rdna3_tree_selector = _unpack_ddtree_packed = None  # type: ignore


class _StaticScalarBuf:
  """Preallocated pinned host Tensor on ``device`` (0.1 us CPU write, 0 eager GPU allocs per round)."""

  def __init__(self, shape: tuple[int, ...], dtype: Any, fmt_char: str, device: str):
    n = 1
    for d in shape:
      n *= int(d)
    self.n = n
    self._fmt = f"<{n}{fmt_char}"
    dev = Device.canonicalize(device)
    self._mv = None
    if dev.startswith("AMD"):
      spec = BufferSpec(host=True, cpu_access=True, nolru=True)
      try:
        buf = Buffer(dev, n * dtype.itemsize, options=spec, preallocate=True)
      except BlockingIOError:
        buf = Buffer(dev, n * dtype.itemsize, options=BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True), preallocate=True)
      self._buf = buf
      self._mv = buf.host.mv
      self.tensor = Tensor(UOp.from_buffer(buf, dtype)).reshape(*shape)
      struct.pack_into(self._fmt, self._mv, 0, *([0] * n))
    elif dev == "CPU":
      self.tensor = Tensor.zeros(*shape, dtype=dtype, device="CPU").contiguous().realize()
      self._buf = self.tensor._buffer()
      self._mv = self._buf.as_memoryview(allow_zero_copy=True)
    else:
      self.tensor = Tensor.zeros(*shape, dtype=dtype, device=dev).contiguous().realize()
      self._buf = self.tensor._buffer()

  def write(self, vals: list[Any]) -> Tensor:
    if self._mv is not None:
      struct.pack_into(self._fmt, self._mv, 0, *vals)
    return self.tensor


DEFAULT_DFLASH2_DIR = os.path.expanduser("~/models/qwen4-35b-dflash2")
DFLASH2_MASK_TOKEN_ID = 248077
DFLASH2_BLOCK_SIZE = 8
DFLASH2_SLIDING_WINDOW = 2048
DFLASH2_TARGET_LAYER_IDS = (19, 23, 27, 31, 35)
# sglang Qwen4-Exp shifts target_layer_ids by +1 and captures attn_boundary.prepare (= hc_attn.mix)
DFLASH2_CAPTURE_BLK_IDS = (20, 24, 28, 32, 36)


@dataclass(frozen=True)
class DFlash2Config:
  hidden_size: int = 2048
  intermediate_size: int = 6144
  num_hidden_layers: int = 5
  num_attention_heads: int = 16
  num_key_value_heads: int = 2
  head_dim: int = 128
  vocab_size: int = 248320
  sliding_window: int = 2048
  is_causal: bool = True
  rope_theta: float = 10_000_000.0
  rms_norm_eps: float = 1e-6
  block_size: int = 8
  target_layer_ids: tuple[int, ...] = DFLASH2_TARGET_LAYER_IDS
  mask_token_id: int = DFLASH2_MASK_TOKEN_ID
  conv_kernel_size: int = 2
  conv_group_size: int = 16
  selector_rank: int = 256
  selector_top_k: int = 16
  output_multiplier: float = 1.0
  final_logit_softcapping: float | None = None

  @property
  def capture_blk_ids(self) -> tuple[int, ...]:
    return tuple(i + 1 for i in self.target_layer_ids)

  @property
  def num_context_features(self) -> int:
    return len(self.target_layer_ids)

  @property
  def num_conv_groups(self) -> int:
    return self.hidden_size // self.conv_group_size

  @classmethod
  def from_json(cls, path: str | Path) -> "DFlash2Config":
    with open(path, "r", encoding="utf-8") as f:
      raw = json.load(f)
    dc = raw.get("dflash_config", {})
    return cls(
      hidden_size=int(raw.get("hidden_size", 2048)),
      intermediate_size=int(raw.get("intermediate_size", 6144)),
      num_hidden_layers=int(raw.get("num_hidden_layers", 5)),
      num_attention_heads=int(raw.get("num_attention_heads", 16)),
      num_key_value_heads=int(raw.get("num_key_value_heads", 2)),
      head_dim=int(raw.get("head_dim", 128)),
      vocab_size=int(raw.get("vocab_size", 248320)),
      sliding_window=int(raw.get("sliding_window", 2048)),
      is_causal=bool(raw.get("is_causal", True)),
      rope_theta=float(raw.get("rope_theta", 10_000_000.0)),
      rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
      block_size=int(dc.get("block_size", raw.get("block_size", 8))),
      target_layer_ids=tuple(int(x) for x in dc.get("target_layer_ids", DFLASH2_TARGET_LAYER_IDS)),
      mask_token_id=int(dc.get("mask_token_id", DFLASH2_MASK_TOKEN_ID)),
      conv_kernel_size=int(dc.get("conv_kernel_size", 2)),
      conv_group_size=int(dc.get("conv_group_size", 16)),
      selector_rank=int(dc.get("selector_rank", 256)),
      selector_top_k=int(dc.get("selector_top_k", 16)),
      output_multiplier=float(dc.get("output_multiplier", 1.0)),
      final_logit_softcapping=(
        None if dc.get("final_logit_softcapping") is None else float(dc["final_logit_softcapping"])
      ),
    )


# ---------------------------------------------------------------------------
# Pure-Python Safetensors Reader + On-the-Fly GGML Q8_0 Quantizer
# ---------------------------------------------------------------------------

def parse_safetensors_header(path: str | Path) -> tuple[int, dict[str, dict[str, Any]], dict[str, Any]]:
  """Return ``(data_offset, tensor_entries, metadata)`` from a safetensors file."""
  with open(path, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hlen).decode("utf-8"))
  meta = hdr.pop("__metadata__", {})
  return 8 + hlen, hdr, meta


def _safetensors_dtype(dt: str):
  return {
    "BF16": dtypes.bfloat16,
    "F16": dtypes.float16,
    "F32": dtypes.float32,
    "I32": dtypes.int32,
    "I64": dtypes.int64,
    "U8": dtypes.uint8,
    "I8": dtypes.int8,
  }[dt]


def _quantize_to_ggml_q8_0_raw(w_f32: Tensor, dev: str) -> Tensor:
  """Quantize a 2D ``[out, in]`` FP32 tensor into packed GGML ``Q8_0`` uint8 bytes on ``dev``."""
  out_f, in_f = int(w_f32.shape[0]), int(w_f32.shape[1])
  assert in_f % 32 == 0, f"Q8_0 requires in_features % 32 == 0, got {in_f}"
  w_blk = w_f32.reshape(out_f, in_f // 32, 32)
  d = (w_blk.abs().max(-1, keepdim=True) / 127.0).cast(dtypes.float16)
  d_f32 = d.float()
  inv_d = (d_f32 > 0.0).where(1.0 / d_f32.clamp(min_=1e-12), 0.0)
  qs_u8 = (w_blk * inv_d).round().clamp(-127.0, 127.0).cast(dtypes.int8).bitcast(dtypes.uint8)
  d_u8 = d.bitcast(dtypes.uint8).reshape(out_f, in_f // 32, 2)
  return d_u8.cat(qs_u8, dim=-1).reshape(-1).contiguous().to(dev).realize()


def _q8_linear_from_raw(packed_u8: Tensor, out_f: int, in_f: int) -> Linear:
  lin = Linear(in_f, out_f, bias=False)
  lin.weight = ggml_data_to_tensor(packed_u8, out_f * in_f, 8).reshape(out_f, in_f)
  lin.packed = packed_u8
  lin.ggml_type = 8
  return lin


def _quantize_to_ggml_q8_0(w_f32: Tensor, dev: str) -> Linear:
  """Quantize a 2D ``[out, in]`` FP32 tensor into a TinyGrad ``Linear`` backed by GGML ``Q8_0``."""
  out_f, in_f = int(w_f32.shape[0]), int(w_f32.shape[1])
  return _q8_linear_from_raw(_quantize_to_ggml_q8_0_raw(w_f32, dev), out_f, in_f)


def _quantize_to_rdna3_q5k_raw(w_f32: Tensor, dev: str) -> Tensor:
  """Quantize ``[out, in]`` FP32 into RDNA3-native 16B-aligned SoA ``Q5_K`` (``176 B / 256`` = ``5.50 bpw``).

  Exact 176-byte superblock layout (8 sub-blocks of 32 = 16 lanes of 16):
    - ``[0..128)``   : ``ql[16]`` (``u2_a2`` per 16-elem lane: ``(q[b]&0xF) | ((q[b+4]&0xF)<<4)``)
    - ``[128..160)`` : ``qh[16]`` (``ushort`` per 16-elem lane: bit ``j`` = ``(q[j]>>4)&1``)
    - ``[160..168)`` : ``sc_b[8]`` (``(qsc[sb]&63) | ((qmn[sb]&3)<<6)``)
    - ``[168..172)`` : ``mn_b[4]`` (``((qmn[2k]>>2)&15) | (((qmn[2k+1]>>2)&15)<<4)``)
    - ``[172..176)`` : ``d_dm`` (``f16(d)`` + ``f16(dm)``)
  """
  out_f, in_f = int(w_f32.shape[0]), int(w_f32.shape[1])
  assert in_f % 256 == 0, f"Q5_K requires in_features % 256 == 0, got {in_f}"
  n_sb = in_f // 256
  ws = w_f32.reshape(out_f, n_sb, 8, 32)
  mn = ws.min(-1, keepdim=True).clamp(max_=0.0)
  mx = ws.max(-1, keepdim=True).clamp(min_=0.0)
  sc = (mx - mn) / 31.0
  neg_mn = -mn
  d_f16 = (sc.max(-2, keepdim=True) / 63.0).cast(dtypes.float16)
  dm_f16 = (neg_mn.max(-2, keepdim=True) / 63.0).cast(dtypes.float16)
  d = d_f16.float()
  dm = dm_f16.float()
  inv_d = (d > 0.0).where(1.0 / d.clamp(min_=1e-12), 0.0)
  inv_dm = (dm > 0.0).where(1.0 / dm.clamp(min_=1e-12), 0.0)
  qsc = (sc * inv_d).round().clamp(0.0, 63.0).cast(dtypes.uint8)     # [O, n_sb, 8, 1]
  qmn = (neg_mn * inv_dm).round().clamp(0.0, 63.0).cast(dtypes.uint8)
  eff_s = qsc.float() * d
  eff_m = -(qmn.float() * dm)
  inv_s = (eff_s > 0.0).where(1.0 / eff_s.clamp(min_=1e-12), 0.0)
  q = ((ws - eff_m) * inv_s).round().clamp(0.0, 31.0).cast(dtypes.uint8)  # [O, n_sb, 8, 32]

  # Pack [0..128): ql[16, 2, 4] u8
  q16 = q.reshape(out_f, n_sb, 16, 2, 2, 4)
  ql_lo = q16[:, :, :, :, 0, :] & 0x0F
  ql_hi = (q16[:, :, :, :, 1, :] & 0x0F) << 4
  ql_u8 = (ql_lo | ql_hi).reshape(out_f, n_sb, 128)

  # Pack [128..160): qh[16, 2] u8 (little-endian ushort per 16-elem lane)
  qh_bits = ((q.reshape(out_f, n_sb, 16, 2, 8) >> 4) & 1).cast(dtypes.uint8)
  bit_w = (Tensor.ones(8, dtype=dtypes.uint8, device=w_f32.device) << Tensor.arange(8, dtype=dtypes.uint8).to(w_f32.device)).reshape(1, 1, 1, 1, 8)
  qh_u8 = (qh_bits * bit_w).sum(-1).cast(dtypes.uint8).reshape(out_f, n_sb, 32)

  # Pack [160..168): sc_b[8] & [168..172): mn_b[4]
  qsc_8 = qsc.reshape(out_f, n_sb, 8)
  qmn_8 = qmn.reshape(out_f, n_sb, 8)
  sc_b = (qsc_8 & 63) | ((qmn_8 & 3) << 6)
  qmn_hi = ((qmn_8 >> 2) & 15).reshape(out_f, n_sb, 4, 2)
  mn_b = qmn_hi[:, :, :, 0] | (qmn_hi[:, :, :, 1] << 4)

  # Pack [172..176): d_f16 (2B) + dm_f16 (2B)
  d_u8 = d_f16.bitcast(dtypes.uint8).reshape(out_f, n_sb, 2)
  dm_u8 = dm_f16.bitcast(dtypes.uint8).reshape(out_f, n_sb, 2)
  return ql_u8.cat(qh_u8, sc_b, mn_b, d_u8, dm_u8, dim=-1).reshape(-1).contiguous().to(dev).realize()


def _q5k_data_to_tensor(packed_u8: Tensor, out_f: int, in_f: int) -> Tensor:
  """Pure-TinyGrad exact dequantizer for RDNA3 SoA ``Q5_K`` (used for ``T > 8`` prefill & CPU)."""
  n_sb = in_f // 256
  sb = packed_u8.reshape(out_f, n_sb, 176)
  ql = sb[:, :, :128].reshape(out_f, n_sb, 16, 2, 4)
  ql_lo = (ql & 0x0F).unsqueeze(4)
  ql_hi = ((ql >> 4) & 0x0F).unsqueeze(4)
  q_lo = ql_lo.cat(ql_hi, dim=4).reshape(out_f, n_sb, 16, 16)

  qh_b = sb[:, :, 128:160].reshape(out_f, n_sb, 16, 2, 1)
  shifts = Tensor.arange(8, dtype=dtypes.uint8).to(packed_u8.device).reshape(1, 1, 1, 1, 8)
  q_hi = (((qh_b >> shifts) & 1) << 4).reshape(out_f, n_sb, 16, 16)
  q = (q_lo | q_hi).reshape(out_f, n_sb, 8, 32).float()

  sc_b = sb[:, :, 160:168]
  mn_b = sb[:, :, 168:172]
  qsc = (sc_b & 63).float().unsqueeze(-1)
  mn_lo = (sc_b >> 6) & 3
  mn_hi = (mn_b & 15).unsqueeze(-1).cat(((mn_b >> 4) & 15).unsqueeze(-1), dim=-1).reshape(out_f, n_sb, 8)
  qmn = (mn_lo | (mn_hi << 2)).float().unsqueeze(-1)

  d = sb[:, :, 172:174].contiguous().bitcast(dtypes.float16).float().reshape(out_f, n_sb, 1, 1)
  dm = sb[:, :, 174:176].contiguous().bitcast(dtypes.float16).float().reshape(out_f, n_sb, 1, 1)
  return (q * (qsc * d) - (qmn * dm)).reshape(out_f, in_f)


def resolve_dflash_weight_quant(weight_dtype: str) -> str:
  """Resolve effective DFlash-2 linear weight quant from ``weight_dtype`` + ``DFLASH_WEIGHT_QUANT``.

  - Explicit ``DFLASH_WEIGHT_QUANT`` env overrides quantized mode (``q5``/``q5k``/``q5_k`` -> ``q5``,
    ``q8``/``q8_0`` -> ``q8``, ``fp16``/``bf16``/``fp32`` -> pass-through).
  - When ``weight_dtype == "q8"`` and ``DFLASH_WEIGHT_QUANT`` is unset, defaults to ``"q5"``
    (RDNA3-native 16B-aligned ``Q5_K``, ``-97.5 MiB`` VRAM + ``-0.45 ms/rnd`` faster draft).
  """
  wt = (weight_dtype or "fp16").strip().lower()
  env_q = os.environ.get("DFLASH_WEIGHT_QUANT", "").strip().lower()
  if env_q:
    wt = env_q
  elif wt in ("q8", "q8_0"):
    wt = "q5"
  if wt in ("q5", "q5k", "q5_k"):
    return "q5"
  if wt in ("q8", "q8_0"):
    return "q8"
  return wt


def _q5k_linear_from_raw(packed_u8: Tensor, out_f: int, in_f: int) -> Linear:
  lin = Linear(in_f, out_f, bias=False)
  lin.weight = _q5k_data_to_tensor(packed_u8, out_f, in_f)
  lin.packed = packed_u8
  lin.ggml_type = 505
  return lin


def _quantize_to_rdna3_q5k(w_f32: Tensor, dev: str) -> Linear:
  out_f, in_f = int(w_f32.shape[0]), int(w_f32.shape[1])
  return _q5k_linear_from_raw(_quantize_to_rdna3_q5k_raw(w_f32, dev), out_f, in_f)


class _DenseLinear:
  """Lightweight weight wrapper supporting FP16/BF16/FP32 dense matmul, GGML Q8_0, or RDNA3 Q5_K."""

  def __init__(
    self,
    weight: Tensor | None = None,
    q8_linear: Linear | None = None,
    q5k_linear: Linear | None = None,
    *,
    owns_vram: bool = True,
  ):
    self.weight = weight  # [out, in]
    self.q8_linear = q8_linear
    self.q5k_linear = q5k_linear
    self.owns_vram = owns_vram

  @property
  def nbytes(self) -> int:
    if not self.owns_vram:
      return 0
    if self.q5k_linear is not None:
      out_f, in_f = int(self.q5k_linear.weight.shape[0]), int(self.q5k_linear.weight.shape[1])
      return out_f * (in_f // 256) * 176
    if self.q8_linear is not None:
      out_f, in_f = int(self.q8_linear.weight.shape[0]), int(self.q8_linear.weight.shape[1])
      return out_f * (in_f // 32) * 34
    assert self.weight is not None
    return int(self.weight.numel()) * self.weight.dtype.itemsize

  def __call__(self, x: Tensor) -> Tensor:
    if self.q5k_linear is not None:
      out_f, in_f = int(self.q5k_linear.weight.shape[0]), int(self.q5k_linear.weight.shape[1])
      t_tot = 1
      for s in x.shape[:-1]:
        t_tot *= int(s)
      if _df_rdna3_q5k is not None and _can_df_q5k(out_f, in_f, t_tot, str(x.device)):
        return _df_rdna3_q5k(x, self.q5k_linear.packed, out_f, in_f)
      return self.q5k_linear(x.float()).float()
    if self.q8_linear is not None:
      out_f, in_f = int(self.q8_linear.weight.shape[0]), int(self.q8_linear.weight.shape[1])
      t_tot = 1
      for s in x.shape[:-1]:
        t_tot *= int(s)
      if _df_rdna3_q8 is not None and _can_df_q8(out_f, in_f, t_tot, str(x.device)):
        return _df_rdna3_q8(x, self.q8_linear.packed, out_f, in_f)
      return self.q8_linear(x.float()).float()
    assert self.weight is not None
    w = self.weight
    t_tot = 1
    for s in x.shape[:-1]:
      t_tot *= int(s)
    if (
      _df_rdna3_dense is not None
      and 1 <= t_tot <= 8
      and w.dtype in (dtypes.float16, dtypes.bfloat16)
      and int(w.shape[0]) <= 1024
      and int(w.shape[1]) == 2048
      and _df_rdna3_ok(str(x.device))
    ):
      return _df_rdna3_dense(x, w)
    # Cast input to weight dtype for fast hardware FP16/BF16 GEMM, accumulate in FP32 to prevent FP16 overflow!
    xin = x if x.dtype == w.dtype else x.cast(w.dtype)
    return xin.matmul(w.T, dtype=dtypes.float32)


# ---------------------------------------------------------------------------
# Core DFlash-2 Submodules
# ---------------------------------------------------------------------------

def _rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
  """Standard Qwen3/DFlash2 RMSNorm: FP32 variance, cast back to ``x.dtype``."""
  xf = x.float()
  rstd = (xf * xf).mean(-1, keepdim=True).add(eps).rsqrt()
  return (xf * rstd * weight.float()).cast(x.dtype)


def _apply_neox_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
  """NeoX split-half RoPE on ``x`` of shape ``[B, H, T, D]``, ``cos/sin`` of ``[1, 1, T, D//2]``."""
  half = int(x.shape[-1]) // 2
  x1 = x[..., :half].float()
  x2 = x[..., half:].float()
  o1 = x1 * cos - x2 * sin
  o2 = x2 * cos + x1 * sin
  return o1.cat(o2, dim=-1).cast(x.dtype)


class _GroupedCausalConv:
  """DFlash-2 grouped dynamic 2-tap causal depthwise convolution wrapping a sublayer."""

  def __init__(
    self,
    base_kernel: Tensor,        # [2, taps, H]
    kernel_proj: _DenseLinear,  # [2 * taps * G, H]
    *,
    kernel_size: int = 2,
    group_size: int = 16,
    hidden_size: int = 2048,
  ):
    self.base_kernel = base_kernel
    self.kernel_proj = kernel_proj
    self.kernel_size = kernel_size
    self.group_size = group_size
    self.hidden_size = hidden_size
    self.num_groups = hidden_size // group_size
    # Pre-reshaped base kernels [1, 1, taps, G, GS] for side 0 and side 1, plus flat FP32 [taps, H] for fused kernels
    self.base0 = base_kernel[0].reshape(1, 1, kernel_size, self.num_groups, group_size).contiguous()
    self.base1 = base_kernel[1].reshape(1, 1, kernel_size, self.num_groups, group_size).contiguous()
    self.base0_f32 = base_kernel[0].float().contiguous().realize()
    self.base1_f32 = base_kernel[1].float().contiguous().realize()

  def _convolve(self, x: Tensor, delta: Tensor, base_side: Tensor) -> Tensor:
    # x: [B, T, H], delta: [B, T, taps, G], base_side: [1, 1, taps, G, GS]
    b, t, h = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    xg = x.float().reshape(b, t, self.num_groups, self.group_size)
    coef = base_side.float() + delta.float().unsqueeze(-1)  # [B, T, taps, G, GS]
    out = coef[:, :, 0] * xg
    for tap in range(1, self.kernel_size):
      if t > tap:
        shifted = xg[:, : t - tap].pad((None, (tap, 0), None, None))
        out = out + coef[:, :, tap] * shifted
    return out.reshape(b, t, h).cast(x.dtype)

  def prepare(self, x: Tensor) -> tuple[Tensor, Tensor]:
    b, t = int(x.shape[0]), int(x.shape[1])
    coeffs = self.kernel_proj(x).reshape(b, t, 2, self.kernel_size, self.num_groups)
    d0 = coeffs[:, :, 0]
    d1 = coeffs[:, :, 1]
    return self._convolve(x, d0, self.base0), d1

  def finish(self, x: Tensor, d1: Tensor) -> Tensor:
    return self._convolve(x, d1, self.base1)


class _DFlash2Layer:
  def __init__(
    self,
    *,
    input_layernorm: Tensor,
    post_attention_layernorm: Tensor,
    attention_conv: _GroupedCausalConv,
    mlp_conv: _GroupedCausalConv,
    qkv_proj: _DenseLinear,
    kv_proj: _DenseLinear,
    o_proj: _DenseLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    gate_up_proj: _DenseLinear,
    down_proj: _DenseLinear,
    cfg: DFlash2Config,
  ):
    self.input_layernorm = input_layernorm
    self.post_attention_layernorm = post_attention_layernorm
    self.attention_conv = attention_conv
    self.mlp_conv = mlp_conv
    self.qkv_proj = qkv_proj
    self.kv_proj = kv_proj
    self.o_proj = o_proj
    self.q_norm = q_norm
    self.k_norm = k_norm
    self.gate_up_proj = gate_up_proj
    self.down_proj = down_proj
    self.cfg = cfg

  def project_context_kv(self, ctx_h: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Project normalized target context ``[1, N, H]`` -> ``(k, v)`` of shape ``[1, Hkv, N, D]``."""
    b, n = int(ctx_h.shape[0]), int(ctx_h.shape[1])
    hkv, hd = self.cfg.num_key_value_heads, self.cfg.head_dim
    kv_dim = hkv * hd
    kv = self.kv_proj(ctx_h)
    k = kv[:, :, :kv_dim].reshape(b, n, hkv, hd)
    v = kv[:, :, kv_dim:].reshape(b, n, hkv, hd).transpose(1, 2)
    k = _rms_norm(k, self.k_norm, self.cfg.rms_norm_eps).transpose(1, 2)
    k = _apply_neox_rope(k, cos, sin)
    return k, v

  def forward(
    self,
    x: Tensor,            # [1, B_blk=8, H]
    cos: Tensor,          # [1, 1, 8, D//2]
    sin: Tensor,          # [1, 1, 8, D//2]
    cache_k: Tensor,      # [1, Hkv, W, D]
    cache_v: Tensor,      # [1, Hkv, W, D]
    attn_bias: Tensor | None,  # [1, 1, 1, 8, W + 8] FP32 (None when fused RDNA3 attn used)
    *,
    cache_pos: Tensor | None = None,
    q_pos: Tensor | None = None,
    eff_win: int = 2048,
  ) -> Tensor:
    b, t = int(x.shape[0]), int(x.shape[1])
    hq, hkv, hd = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
    q_dim, kv_dim = hq * hd, hkv * hd
    gqa_group = hq // hkv

    # --- Attention sublayer ---
    h = _rms_norm(x, self.input_layernorm, self.cfg.rms_norm_eps)
    h, attn_d1 = self.attention_conv.prepare(h)

    qkv = self.qkv_proj(h)
    q = qkv[:, :, :q_dim].reshape(b, t, hq, hd)
    kb = qkv[:, :, q_dim : q_dim + kv_dim].reshape(b, t, hkv, hd)
    vb = qkv[:, :, q_dim + kv_dim :].reshape(b, t, hkv, hd).transpose(1, 2)

    q = _rms_norm(q, self.q_norm, self.cfg.rms_norm_eps).transpose(1, 2)  # [1, 16, 8, 128]
    q = _apply_neox_rope(q, cos, sin)
    kb = _rms_norm(kb, self.k_norm, self.cfg.rms_norm_eps).transpose(1, 2)  # [1, 2, 8, 128]
    kb = _apply_neox_rope(kb, cos, sin)

    if (
      _df_rdna3_attn is not None
      and b == 1
      and hd == 128
      and cache_pos is not None
      and q_pos is not None
      and _df_rdna3_ok(str(x.device))
    ):
      attn_out = _df_rdna3_attn(
        q, kb, vb, cache_k, cache_v, cache_pos, q_pos,
        eff_win=eff_win, is_causal=self.cfg.is_causal,
      )
    else:
      assert attn_bias is not None
      # Attend over [cached context KV || current draft block KV] without mutating cache!
      k_all = cache_k.cast(kb.dtype).cat(kb, dim=2)  # [1, 2, W+8, 128]
      v_all = cache_v.cast(vb.dtype).cat(vb, dim=2)  # [1, 2, W+8, 128]

      # GQA reshape trick: [1, 2, 8*8, 128] @ [1, 2, 128, W+8] avoids duplicating KV 8x!
      q_g = q.reshape(b, hkv, gqa_group * t, hd)
      scale = hd ** -0.5
      scores = (q_g.float() @ k_all.float().transpose(-1, -2)) * scale  # [1, 2, 64, W+8]
      scores = scores.reshape(b, hkv, gqa_group, t, int(k_all.shape[2])) + attn_bias
      probs = scores.softmax(-1).reshape(b, hkv, gqa_group * t, int(k_all.shape[2]))
      attn_out = (probs @ v_all.float()).cast(x.dtype)  # [1, 2, 64, 128]
      attn_out = attn_out.reshape(b, hq, t, hd).transpose(1, 2).reshape(b, t, q_dim)
    attn_out = self.o_proj(attn_out)
    attn_out = self.attention_conv.finish(attn_out, attn_d1)
    x = x.float() + attn_out.float()

    # --- MLP sublayer (FP32 SwiGLU + residual avoids FP16 >65504 overflow on T=8!) ---
    h = _rms_norm(x, self.post_attention_layernorm, self.cfg.rms_norm_eps)
    h, mlp_d1 = self.mlp_conv.prepare(h)
    gu = self.gate_up_proj(h).float()
    inter = self.cfg.intermediate_size
    mlp_act = gu[:, :, :inter].silu() * gu[:, :, inter:]
    mlp_out = self.down_proj(mlp_act)
    mlp_out = self.mlp_conv.finish(mlp_out, mlp_d1)
    return (x.float() + mlp_out.float())


# ---------------------------------------------------------------------------
# Fast Exact Top-K Extraction (No Full Vocab Sort!)
# ---------------------------------------------------------------------------

DFLASH_SHORTLIST_SPECIAL_BASE = 248040
DFLASH_SHORTLIST_SPECIAL_COUNT = 64  # [248040..248103] covers ALL 33 Qwen4 specials [248044..248076]


def resolve_dflash_vocab_shortlist(vocab_size: int) -> tuple[int, int, int]:
  """Resolve ``DFLASH_VOCAB_SHORTLIST`` -> ``(shortlist_prefix, special_base, eff_vocab)``.

  Defaults to ``98304`` (96K English/Code prefix + 64 specials = ``98,368`` rows = ``39.6%`` of
  248,320; ``100.00%`` tau assistant coverage & ``99.96%`` general code+English coverage,
  ``0.00 MiB`` extra VRAM, 100% lossless because target ``verify`` always runs full 248,320!).
  Set ``DFLASH_VOCAB_SHORTLIST=0`` to disable and evaluate full ``vocab_size``.
  """
  raw = os.environ.get("DFLASH_VOCAB_SHORTLIST", "98304").strip()
  sl = int(raw) if raw else 0
  sb = DFLASH_SHORTLIST_SPECIAL_BASE
  sn = DFLASH_SHORTLIST_SPECIAL_COUNT
  if sl > 0 and vocab_size >= sb + sn and sl < sb and (sl % 16) == 0:
    return sl, sb, sl + sn
  return 0, sb, vocab_size


def _exact_topk_2d(
  logits_f32: Tensor,
  k: int,
  *,
  shortlist_prefix: int = 0,
  special_base: int = DFLASH_SHORTLIST_SPECIAL_BASE,
) -> tuple[Tensor, Tensor]:
  """Return ``(top_vals [M, k] fp32, top_ids [M, k] int32)`` descending, ties to lower id.

  Uses the pigeonhole-principle 2-stage exact top-k (1 single full-vocab read!):
  partitioning ``V`` into blocks of 243 and keeping the ``k`` blocks with the largest
  block-max is 100% mathematically guaranteed to contain every global top-``k`` token,
  shrinking the exact selection pool from 248,320 down to ``k * 243 = 3,888`` elements!
  When ``shortlist_prefix > 0``, remaps shortlist IDs ``>= shortlist_prefix`` to
  ``special_base + (id - shortlist_prefix)`` so downstream always sees true global vocab IDs.
  """
  m, v = int(logits_f32.shape[0]), int(logits_f32.shape[1])
  dev = logits_f32.device
  neg_inf = -1e30

  if v > k * 256:
    if _df_rdna3_topk16 is not None and _df_rdna3_ok(str(dev)):
      return _df_rdna3_topk16(
        logits_f32, top_k=k, shortlist_prefix=shortlist_prefix, special_base=special_base
      )
    blk_size = 243
    n_blks = (v + blk_size - 1) // blk_size
    pad = n_blks * blk_size - v
    x_pad = logits_f32.pad(((0, 0), (0, pad)), value=neg_inf) if pad else logits_f32
    x_blk = x_pad.reshape(m, n_blks, blk_size)
    bmax = x_blk.max(-1).contiguous()  # [M, n_blks] — ONLY 1 full-vocab read!

    # Pick top-k blocks (exact, ties to lower block id)
    ar_b = Tensor.arange(n_blks, dtype=dtypes.int32).to(dev).reshape(1, n_blks)
    bwork = bmax
    top_blks: list[Tensor] = []
    for _ in range(k):
      mx = bwork.max(-1, keepdim=True)
      bi = (bwork == mx).where(ar_b, n_blks).min(-1, keepdim=True)  # [M, 1]
      top_blks.append(bi)
      bwork = (ar_b == bi).where(neg_inf, bwork)
    blk_ids = Tensor.cat(*top_blks, dim=-1)  # [M, k]

    # Gather [M, k, blk_size] -> [M, k * blk_size] (~3,888 elements in L1/L2 cache!)
    row_idx = Tensor.arange(m, dtype=dtypes.int32).to(dev).reshape(m, 1)
    pool_vals = x_blk[row_idx, blk_ids].reshape(m, k * blk_size).contiguous()
    in_blk = Tensor.arange(blk_size, dtype=dtypes.int32).to(dev).reshape(1, 1, blk_size)
    pool_ids = (blk_ids.unsqueeze(-1) * blk_size + in_blk).reshape(m, k * blk_size).contiguous()
    # Mask padded tail ids >= v
    pool_vals = (pool_ids < v).where(pool_vals, neg_inf)

    work = pool_vals
    vals_list: list[Tensor] = []
    ids_list: list[Tensor] = []
    for _ in range(k):
      mx = work.max(-1, keepdim=True)
      # Tie-break to lowest GLOBAL vocab id!
      cand_gid = (work == mx).where(pool_ids, v + 1).min(-1, keepdim=True)  # [M, 1]
      vals_list.append(mx)
      ids_list.append(cand_gid)
      work = (pool_ids == cand_gid).where(neg_inf, work)
    out_ids = Tensor.cat(*ids_list, dim=-1)
    if shortlist_prefix > 0:
      out_ids = (out_ids < shortlist_prefix).where(out_ids, special_base + (out_ids - shortlist_prefix))
    return Tensor.cat(*vals_list, dim=-1), out_ids

  # Direct exact top-k for small vocabularies
  ar = Tensor.arange(v, dtype=dtypes.int32).to(dev).reshape(1, v)
  work = logits_f32
  vals_list = []
  ids_list = []
  for _ in range(k):
    mx = work.max(-1, keepdim=True)
    idx = (work == mx).where(ar, v).min(-1, keepdim=True)
    vals_list.append(mx)
    ids_list.append(idx)
    work = (ar == idx).where(neg_inf, work)
  return Tensor.cat(*vals_list, dim=-1), Tensor.cat(*ids_list, dim=-1)


# ---------------------------------------------------------------------------
# Lossless Stochastic Verification (Block Verification & Token-by-Token)
# ---------------------------------------------------------------------------

def verify_stochastic_sparse(
  draft_tokens: list[int],
  candidate_ids: list[list[int]],    # [K][top_k]
  q_rows: list[list[float]],         # [K][top_k]
  target_ids: list[list[int]],       # [K+1][M_t] (compact non-zero target ids per slot)
  target_probs: list[list[float]],   # [K+1][M_t] (compact filtered target probs summing to 1)
  u_accept: list[float],             # [K] uniform(0, 1)
  u_final: float,                    # uniform(0, 1)
  *,
  block_verification: bool = True,
) -> tuple[int, int]:
  """100% lossless speculative verification over sparse top-K target & draft distributions.

  Implements BOTH:
    - ``block_verification=True``: Sun et al. (NeurIPS 2024, arXiv:2403.10444) Algorithm 2
      (exact match to SGLang ``--speculative-use-block-verification``).
    - ``block_verification=False``: classic Leviathan/Chen token-by-token rejection sampling.

  Returns ``(n_accepted, bonus_token)`` where ``n_accepted in 0..K``.
  """
  k = len(draft_tokens)
  assert len(target_ids) == k + 1 and len(target_probs) == k + 1
  p_maps = [dict(zip(tids, tps)) for tids, tps in zip(target_ids, target_probs)]
  q_maps = [dict(zip(cids, qps)) for cids, qps in zip(candidate_ids, q_rows)]

  def _sample_residual(slot: int, scale: float, use_pure_p: bool) -> int:
    pm = p_maps[slot]
    if use_pure_p:
      items = list(pm.items())
    else:
      qm = q_maps[slot]
      items = []
      for tid, pv in pm.items():
        val = scale * pv - qm.get(tid, 0.0)
        if val > 0.0:
          items.append((tid, val))
    if not items:
      # Degenerate fallback: pure target p
      items = list(pm.items())
    total = sum(v for _, v in items)
    if total <= 0.0:
      return items[0][0]
    thresh = u_final * total
    acc = 0.0
    for tid, v in items:
      acc += v
      if acc > thresh:
        return tid
    return items[-1][0]

  if block_verification:
    prefix_prob = 1.0
    prefix_probs: list[float] = []
    for step in range(1, k + 1):
      tok = draft_tokens[step - 1]
      pv = p_maps[step - 1].get(tok, 0.0)
      qv = q_maps[step - 1].get(tok, 0.0)
      if 0.0 < qv <= 1.0:
        prefix_prob = min(prefix_prob * pv / qv, 1.0)
      else:
        prefix_prob = 0.0
      prefix_probs.append(prefix_prob)

    n_accepted = 0
    residual_scale = 1.0
    for step in range(k, 0, -1):
      r_i = prefix_probs[step - 1]
      coin = u_accept[step - 1]
      if coin < r_i:
        accept_prob = r_i
        if step < k and 0.0 < r_i < 1.0:
          pm = p_maps[step]
          qm = q_maps[step]
          res_mass = 0.0
          for tid, pv in pm.items():
            diff = r_i * pv - qm.get(tid, 0.0)
            if diff > 0.0:
              res_mass += diff
          denom = res_mass + 1.0 - r_i
          accept_prob = (res_mass / denom) if denom > 0.0 else 0.0
        if coin < accept_prob:
          n_accepted = step
          residual_scale = r_i
          break
    bonus = _sample_residual(n_accepted, residual_scale, use_pure_p=(n_accepted == k))
    return n_accepted, bonus

  # Classic token-by-token rejection sampling
  n_accepted = 0
  for step in range(k):
    tok = draft_tokens[step]
    pv = p_maps[step].get(tok, 0.0)
    qv = q_maps[step].get(tok, 0.0)
    if 0.0 < qv <= 1.0 and u_accept[step] * qv < pv:
      n_accepted += 1
    else:
      break
  bonus = _sample_residual(n_accepted, 1.0, use_pure_p=(n_accepted == k))
  return n_accepted, bonus


def parse_dynamic_k(
  spec: str | tuple[int, ...] | list[int] | None,
  *,
  max_k: int = 7,
) -> tuple[int, ...] | None:
  """Parse a ``--dynamic-k`` spec (e.g. ``'3,5'`` or ``(3, 4)``) into a sorted tuple of >= 2 distinct K values."""
  if spec is None:
    return None
  if isinstance(spec, str):
    s = spec.strip()
    if not s:
      return None
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
  else:
    vals = [int(x) for x in spec]
  uniq = tuple(sorted(set(vals)))
  if not uniq:
    return None
  for k in uniq:
    if not (1 <= k <= max_k):
      raise ValueError(f"dynamic_k value {k} out of valid range 1..{max_k}")
  if len(uniq) < 2:
    return None
  return uniq


def choose_dynamic_k(
  k_choices: tuple[int, ...],
  draft_ids: list[int],
  cand_ids: list[list[int]],
  q_rows: list[list[float]],
  thresh: float,
  *,
  max_allowed: int | None = None,
) -> tuple[int, float]:
  """100% lossless confidence-gated dynamic K selection using ONLY draft prefix probabilities.

  Mathematical proof of exact losslessness:
    When deciding whether to extend from ``k_cur`` to ``k_next > k_cur``, the gate inspects ONLY
    ``prod_{i < k_cur} q(d_i | d_{<i})`` (strictly measurable with respect to the prefix
    ``(d_0, ..., d_{k_cur-1})`` and independent of ``d_{k_cur..}`` and target ``p``).
    Under Sun et al. (2024) Algorithm 2 (block verification) and classic token-by-token
    rejection sampling, ``P(n_acc >= k_cur | d_0..d_{k_cur-1}, K)`` equals ``r_{k_cur}``
    pointwise for EVERY ``K >= k_cur``, so the emitted token sequence matches target ``p``
    with ZERO distortion!

  Returns ``(chosen_k, prefix_conf_at_k_lo)``.
  """
  assert len(k_choices) >= 1
  lim = len(draft_ids) if max_allowed is None else min(len(draft_ids), int(max_allowed))
  valid = [k for k in k_choices if k <= lim]
  if not valid:
    return max(1, lim), 0.0

  # Lookup chosen draft token probability q_chosen[i] = q(d_i | d_{<i}) (already computed in q_rows!)
  q_chosen: list[float] = []
  for i in range(valid[-1]):
    tok = draft_ids[i]
    qi = 0.0
    for cid, qv in zip(cand_ids[i], q_rows[i]):
      if cid == tok:
        qi = float(qv)
        break
    q_chosen.append(qi)

  k_sel = valid[0]
  prefix_conf = 1.0
  for i in range(k_sel):
    prefix_conf *= q_chosen[i]
  conf_lo = prefix_conf

  for k_next in valid[1:]:
    if prefix_conf >= thresh:
      for i in range(k_sel, k_next):
        prefix_conf *= q_chosen[i]
      k_sel = k_next
    else:
      break
  return k_sel, conf_lo


# ---------------------------------------------------------------------------
# Main Qwen4DFlash2Head Class
# ---------------------------------------------------------------------------

class Qwen4DFlash2Head:
  """Pure-TinyGrad DFlash-2 draft head for ``Qwen4-35B-A3B``."""

  def __init__(
    self,
    cfg: DFlash2Config,
    *,
    device: str,
    weight_dtype: str = "fp16",      # "fp16" | "bf16" | "fp32" | "q8"
    codebooks_device: str = "host",  # "host" (AMD:0:host, 0 VRAM!) | "vram" | "cpu"
    kv_window: int | None = None,
  ):
    self.cfg = cfg
    self.device = device
    self.weight_dtype = weight_dtype
    self.codebooks_device = codebooks_device
    self.kv_window = int(kv_window if kv_window is not None else cfg.sliding_window)
    assert 1 <= self.kv_window <= cfg.sliding_window

    if weight_dtype == "fp32":
      self.compute_dtype = dtypes.float32
    elif weight_dtype == "bf16":
      self.compute_dtype = dtypes.bfloat16
    else:
      # Both "fp16" and "q8" compute activations & KV in float16
      self.compute_dtype = dtypes.float16

    self.fc: _DenseLinear | None = None
    self.hidden_norm: Tensor | None = None
    self.layers: list[_DFlash2Layer] = []
    self.norm: Tensor | None = None
    self.selector_hidden_proj: _DenseLinear | None = None

    # Codebooks: either TinyGrad Tensors (pinned host BufferSpec on dev, or VRAM) or CPU raw BF16 bytes
    self.predecessor_codebook: Tensor | None = None
    self.successor_codebook: Tensor | None = None
    self._pred_cb_u16: Tensor | None = None
    self._succ_cb_u16: Tensor | None = None
    self._host_bufs: list[Buffer] = []
    self._cpu_pred_bf16: bytes | None = None
    self._cpu_succ_bf16: bytes | None = None
    self._codebooks_on_cpu: bool = False

    # Precomputed RoPE inv_freq [D//2] FP32
    half = cfg.head_dim // 2
    inv_freq_vals = [1.0 / (cfg.rope_theta ** (2.0 * i / cfg.head_dim)) for i in range(half)]
    self.inv_freq = Tensor(inv_freq_vals, dtype=dtypes.float32, device=device).realize()

    # Sliding-window ring KV cache: [num_layers] of (1, Hkv, W, D) + cache_pos (W,) int32
    self.cache_k: list[Tensor] = []
    self.cache_v: list[Tensor] = []
    self.cache_pos: Tensor | None = None
    self.ctx_len: int = 0
    self._init_kv_cache()

    # Target model hooks (optional; needed for draft_block_greedy / draft_block_stochastic)
    self._embed_fn: Callable[[Tensor], Tensor] | None = None
    self._lm_head_fn: Callable[[Tensor], Tensor] | None = None
    # Optional FR-Spec drafter shortlist: (shortlist_prefix, special_base, eff_vocab)
    self._lm_head_shortlist: tuple[int, int, int] | None = None

    # Footprint accounting
    self.vram_weight_bytes: int = 0
    self.host_weight_bytes: int = 0
    self.kv_cache_bytes: int = (
      cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * self.kv_window * cfg.head_dim * self.compute_dtype.itemsize
      + self.kv_window * 4
    )

    # JIT caches (keyed by shape / verify_k / T_tree)
    self._commit_jits: dict[int, TinyJit] = {}
    self._commit_jit_fused: dict[int, bool] = {}
    self._commit_tree_jits: dict[int, TinyJit] = {}
    self._commit_tree_jit_fused: dict[int, bool] = {}
    self._draft_backbone_jit: TinyJit | None = None
    self._draft_greedy_jits: dict[int, TinyJit] = {}
    self._draft_stoch_jits: dict[int, TinyJit] = {}
    self._draft_tree_jits: dict[int, TinyJit] = {}
    self._static_pos_uop = UOp.variable("dflash_pos", 0, 1_048_575)
    self._static_ncommit_uop: dict[int, UOp] = {}

    # Preallocated pinned host input buffers (0.1 us CPU write vs ~3.5 ms eager Tensor() per round!)
    self._anchor_buf = _StaticScalarBuf((1,), dtypes.int32, "i", self.device)
    self._temp_buf = _StaticScalarBuf((1,), dtypes.float32, "f", self.device)
    self._commit_sp_buf = _StaticScalarBuf((1,), dtypes.int32, "i", self.device)
    self._commit_nc_buf = _StaticScalarBuf((1,), dtypes.int32, "i", self.device)
    self._u_bufs: dict[int, _StaticScalarBuf] = {}

  def _init_kv_cache(self) -> None:
    cfg = self.cfg
    self.cache_k = [
      Tensor.zeros(1, cfg.num_key_value_heads, self.kv_window, cfg.head_dim, dtype=self.compute_dtype, device=self.device).contiguous().realize()
      for _ in range(cfg.num_hidden_layers)
    ]
    self.cache_v = [
      Tensor.zeros(1, cfg.num_key_value_heads, self.kv_window, cfg.head_dim, dtype=self.compute_dtype, device=self.device).contiguous().realize()
      for _ in range(cfg.num_hidden_layers)
    ]
    self.cache_pos = Tensor.full((self.kv_window,), -1_000_000, dtype=dtypes.int32, device=self.device).contiguous().realize()
    self.ctx_len = 0

  def reset(self) -> None:
    """Clear the sliding-window KV cache (fast in-place reset, preserves buffer addresses for JIT)."""
    assert self.cache_pos is not None
    self.cache_pos.assign(Tensor.full((self.kv_window,), -1_000_000, dtype=dtypes.int32, device=self.device)).realize()
    self.ctx_len = 0

  def attach_target(
    self,
    model: Transformer | None = None,
    *,
    embed_fn: Callable[[Tensor], Tensor] | None = None,
    lm_head_fn: Callable[[Tensor], Tensor] | None = None,
    apply_target_output_norm: bool = False,
  ) -> None:
    """Attach target embedding & lm_head callables (either from a ``Transformer`` or custom fns)."""
    if model is not None:
      def _default_embed(toks: Tensor) -> Tensor:
        if hasattr(model, "_packed_tok_embd"):
          from tinygrad.llm.gguf import ggml_data_to_tensor as _g2t
          raw, qtype, shape, out_dev = model._packed_tok_embd
          ids = toks.to(raw.device) if toks.device != raw.device else toks
          n_cols = shape[1]
          row_bytes = (n_cols // 256) * 210 if qtype == 14 else (n_cols // 32) * 34
          # Fallback to model.token_embd if standard helper is available
          if hasattr(model, "token_embd"):
            x = model.token_embd(ids).to(self.device)
          else:
            x = _g2t(raw, shape, qtype)[ids].to(self.device)
        else:
          ids = toks.to(model.token_embd.weight.device) if toks.device != model.token_embd.weight.device else toks
          x = model.token_embd(ids).to(self.device)
        if hasattr(model, "token_embd_norm"):
          x = model.token_embd_norm(x)
        return x.cast(self.compute_dtype)

      def _default_lm_head(h: Tensor) -> Tensor:
        # h: [1, K, 2048] (ALREADY RMSNorm'd by DFlash-2 self.norm! Qwen4 output_norm is identity anyway.)
        if apply_target_output_norm and hasattr(model, "output_norm"):
          h = model.output_norm(h)
        out_mod = model.output
        out_f = int(out_mod.out_features) if hasattr(out_mod, "out_features") else int(out_mod.weight.shape[0])
        in_f = int(out_mod.in_features) if hasattr(out_mod, "in_features") else int(out_mod.weight.shape[1])
        t_tot = 1
        for s in h.shape[:-1]:
          t_tot *= int(s)
        packed = getattr(out_mod, "packed", None)
        qtype = getattr(out_mod, "ggml_type", None)
        if packed is None:
          try:
            from tinygrad.llm.gguf import find_packed
            found = find_packed(out_mod.weight)
            if found is not None:
              packed, qtype = found
          except Exception:
            pass
        vocab_sz = int(getattr(getattr(model, "config", None), "vocab_size", out_f))
        sl_p, sl_sb, sl_v = resolve_dflash_vocab_shortlist(vocab_sz)
        if (
          _df_rdna3_q6k is not None
          and packed is not None
          and qtype == 14
          and _can_df_q6k(sl_v if sl_p > 0 else out_f, in_f, t_tot, str(self.device))
        ):
          if sl_p > 0:
            out = _df_rdna3_q6k(h, packed, sl_v, in_f, shortlist_prefix=sl_p, special_base=sl_sb)
            self._lm_head_shortlist = (sl_p, sl_sb, sl_v)
          else:
            out = _df_rdna3_q6k(h, packed, out_f, in_f)
            self._lm_head_shortlist = None
        elif (
          hasattr(out_mod, "trellis")
          and hasattr(out_mod, "suh")
          and hasattr(out_mod, "svh")
          and sl_p > 0
          and (sl_p % 128) == 0
          and 1 <= t_tot <= 8
          and (in_f % 128) == 0
          and (out_f % 128) == 0
        ):
          from rdna3_exl3_kernels import exl3_dense_decode as _exl3_dense_decode
          out = _exl3_dense_decode(
            h.reshape(1, t_tot, in_f),
            out_mod.trellis, out_mod.suh, out_mod.svh,
            out_mod.K, sl_v, in_f,
            out_fp16=bool(getattr(out_mod, "out_fp16", False)),
            nt=bool(getattr(out_mod, "nt", False)),
            full_out_features=out_f,
            shortlist_prefix=sl_p,
            special_base=sl_sb,
          )
          self._lm_head_shortlist = (sl_p, sl_sb, sl_v)
        else:
          out = out_mod(h)
          self._lm_head_shortlist = None
        if str(out.device) != str(self.device):
          out = out.to(self.device)
        if self._lm_head_shortlist is None and (pad := int(out.shape[-1]) - vocab_sz) > 0:
          out = out[..., :vocab_sz].pad(((0, 0),) * (out.ndim - 1) + ((0, pad),), value=float("-inf"))
        return out.reshape(-1, int(out.shape[-1])).float()

      # Prefer mtp_qwen4's exact _embed_tokens for target token_embd (and direct target output.weight for lm_head!)
      if lm_head_fn is None:
        vocab_sz_m = int(getattr(getattr(model, "config", None), "vocab_size", self.cfg.vocab_size))
        sl_p0, sl_sb0, sl_v0 = resolve_dflash_vocab_shortlist(vocab_sz_m)
        if hasattr(model.output, "trellis"):
          self._lm_head_shortlist = (sl_p0, sl_sb0, sl_v0) if (sl_p0 > 0 and (sl_p0 % 128) == 0) else None
        else:
          self._lm_head_shortlist = (sl_p0, sl_sb0, sl_v0) if sl_p0 > 0 else None
      else:
        self._lm_head_shortlist = None
      try:
        from mtp_qwen4 import _embed_tokens as _mtp_embed
        def _fast_embed(toks: Tensor) -> Tensor:
          x = _mtp_embed(model, toks)
          if hasattr(model, "token_embd_norm"):
            x = model.token_embd_norm(x)
          return x.to(self.device).cast(self.compute_dtype)

        self._embed_fn = embed_fn or _fast_embed
        self._lm_head_fn = lm_head_fn or _default_lm_head
      except Exception:
        self._embed_fn = embed_fn or _default_embed
        self._lm_head_fn = lm_head_fn or _default_lm_head
    else:
      self._embed_fn = embed_fn
      self._lm_head_fn = lm_head_fn
      sl_p0, sl_sb0, sl_v0 = resolve_dflash_vocab_shortlist(self.cfg.vocab_size)
      self._lm_head_shortlist = (sl_p0, sl_sb0, sl_v0) if sl_p0 > 0 else None

  @classmethod
  def from_dir(
    cls,
    model_dir: str | Path = DEFAULT_DFLASH2_DIR,
    *,
    device: str | None = None,
    weight_dtype: str = "fp16",
    codebooks_device: str = "host",
    kv_window: int | None = None,
    verbose: bool = True,
  ) -> "Qwen4DFlash2Head":
    """Load ``RadixArk/Qwen4-35B-A3B-Dflash2`` directly from safetensors without PyTorch or NumPy."""
    model_dir = Path(model_dir)
    cfg = DFlash2Config.from_json(model_dir / "config.json")
    st_path = model_dir / "model.safetensors"
    dev = device if device is not None else Device.DEFAULT

    eff_wd = resolve_dflash_weight_quant(weight_dtype)

    # Resolve codebook placement cleanly for CPU (non-AMD devices keep pinned BufferSpec host=True when requested)
    eff_cb_dev = codebooks_device
    if eff_cb_dev == "host" and dev == "CPU":
      eff_cb_dev = "cpu"

    head = cls(
      cfg,
      device=dev,
      weight_dtype=eff_wd,
      codebooks_device=eff_cb_dev,
      kv_window=kv_window,
    )

    data_off, hdr, _ = parse_safetensors_header(st_path)
    file_size = st_path.stat().st_size
    disk_raw = Tensor.empty(file_size, dtype=dtypes.uint8, device=f"DISK:{st_path}")

    def _read_tensor(name: str, target_dev: str, target_dtype) -> Tensor:
      info = hdr[name]
      s, e = info["data_offsets"]
      src_dt = _safetensors_dtype(info["dtype"])
      shp = tuple(int(d) for d in info["shape"])
      t = disk_raw[data_off + s : data_off + e].bitcast(src_dt).reshape(shp)
      if target_dtype == src_dt:
        return t.to(target_dev).contiguous().realize()
      # Convert via float32 on CPU if casting BF16->FP16 for maximum safety/compatibility
      if target_dev == "CPU" or dev.startswith("NULL"):
        return t.to(target_dev).cast(target_dtype).contiguous().realize()
      return t.to(target_dev).cast(target_dtype).contiguous().realize()

    commit_q8 = (eff_wd == "q5") and (os.environ.get("DFLASH_COMMIT_Q8", "1") != "0")

    def _load_linear(name: str, quantize_ok: bool = True, *, force_q8: bool = False) -> _DenseLinear:
      if eff_wd == "q5" and quantize_ok and not force_q8:
        # Quantize BF16 -> FP32 -> RDNA3-native 16B-aligned Q5_K (176 B / 256 elems)
        w_f32 = _read_tensor(name, dev, dtypes.float32)
        ql = _quantize_to_rdna3_q5k(w_f32, dev)
        lin = _DenseLinear(q5k_linear=ql)
      elif (eff_wd == "q8" or force_q8) and quantize_ok:
        # Quantize BF16 -> FP32 -> GGML Q8_0 (34B / 32 elems)
        w_f32 = _read_tensor(name, dev, dtypes.float32)
        ql = _quantize_to_ggml_q8_0(w_f32, dev)
        lin = _DenseLinear(q8_linear=ql)
      else:
        w = _read_tensor(name, dev, head.compute_dtype)
        lin = _DenseLinear(weight=w)
      head.vram_weight_bytes += lin.nbytes
      return lin

    def _load_fused_linear(names: list[str], quantize_ok: bool = True) -> tuple[_DenseLinear, list[int]]:
      """Concatenate multiple ``[out_i, in]`` weights along rows into one fused GEMM."""
      row_counts = [int(hdr[nm]["shape"][0]) for nm in names]
      in_f = int(hdr[names[0]]["shape"][1])
      total_out = sum(row_counts)
      if eff_wd == "q5" and quantize_ok:
        raw_parts = [_quantize_to_rdna3_q5k_raw(_read_tensor(nm, dev, dtypes.float32), dev) for nm in names]
        packed = Tensor.cat(*raw_parts, dim=0).contiguous().realize()
        lin = _DenseLinear(q5k_linear=_q5k_linear_from_raw(packed, total_out, in_f))
      elif eff_wd == "q8" and quantize_ok:
        raw_parts = [_quantize_to_ggml_q8_0_raw(_read_tensor(nm, dev, dtypes.float32), dev) for nm in names]
        packed = Tensor.cat(*raw_parts, dim=0).contiguous().realize()
        lin = _DenseLinear(q8_linear=_q8_linear_from_raw(packed, total_out, in_f))
      else:
        w_parts = [_read_tensor(nm, dev, head.compute_dtype) for nm in names]
        w_cat = Tensor.cat(*w_parts, dim=0).contiguous().realize()
        lin = _DenseLinear(weight=w_cat)
      head.vram_weight_bytes += lin.nbytes
      return lin, row_counts

    def _slice_kv_from_qkv(qkv_lin: _DenseLinear, q_rows: int, kv_rows: int, in_f: int) -> _DenseLinear:
      """Zero-copy view of the ``[K; V]`` tail rows of a fused ``qkv_proj`` (0 extra VRAM!)."""
      if qkv_lin.q8_linear is not None:
        # Rebuild a Q8_0 view over the tail bytes of the packed QKV buffer!
        row_bytes = (in_f // 32) * 34
        # Extract underlying uint8 buffer by storing packed raw alongside when needed;
        # fallback: use qkv_lin directly if raw byte buffer isn't attached.
        raw_u8 = getattr(qkv_lin, "_raw_q8_u8", None)
        if raw_u8 is not None:
          kv_u8 = raw_u8[q_rows * row_bytes : (q_rows + kv_rows) * row_bytes].contiguous().realize()
          return _DenseLinear(q8_linear=_q8_linear_from_raw(kv_u8, kv_rows, in_f), owns_vram=False)
      assert qkv_lin.weight is not None
      return _DenseLinear(weight=qkv_lin.weight[q_rows : q_rows + kv_rows], owns_vram=False)

    def _load_param(name: str, dt=None) -> Tensor:
      t = _read_tensor(name, dev, dt if dt is not None else head.compute_dtype)
      head.vram_weight_bytes += int(t.numel()) * t.dtype.itemsize
      return t

    # Context fusion (keep tiny 1D norms & conv bases in FP32: 0.41 MiB total, lossless BF16->FP32, 0 runtime casts!)
    head.fc = _load_linear("fc.weight", quantize_ok=True, force_q8=commit_q8)
    head.hidden_norm = _load_param("hidden_norm.weight", dtypes.float32)
    head.norm = _load_param("norm.weight", dtypes.float32)

    # 5 DFlash-2 decoder layers (fused QKV + zero-copy KV slice + fused Gate+Up)
    layers: list[_DFlash2Layer] = []
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    for i in range(cfg.num_hidden_layers):
      p = f"layers.{i}"
      attn_conv = _GroupedCausalConv(
        base_kernel=_load_param(f"{p}.attention_conv.base_kernel", dtypes.float32),
        kernel_proj=_load_linear(f"{p}.attention_conv.kernel_projection.weight", quantize_ok=True),
        kernel_size=cfg.conv_kernel_size,
        group_size=cfg.conv_group_size,
        hidden_size=cfg.hidden_size,
      )
      mlp_conv = _GroupedCausalConv(
        base_kernel=_load_param(f"{p}.mlp_conv.base_kernel", dtypes.float32),
        kernel_proj=_load_linear(f"{p}.mlp_conv.kernel_projection.weight", quantize_ok=True),
        kernel_size=cfg.conv_kernel_size,
        group_size=cfg.conv_group_size,
        hidden_size=cfg.hidden_size,
      )
      if eff_wd == "q5":
        q_f32 = _read_tensor(f"{p}.self_attn.q_proj.weight", dev, dtypes.float32)
        k_f32 = _read_tensor(f"{p}.self_attn.k_proj.weight", dev, dtypes.float32)
        v_f32 = _read_tensor(f"{p}.self_attn.v_proj.weight", dev, dtypes.float32)
        q_u8 = _quantize_to_rdna3_q5k_raw(q_f32, dev)
        k_u8 = _quantize_to_rdna3_q5k_raw(k_f32, dev)
        v_u8 = _quantize_to_rdna3_q5k_raw(v_f32, dev)
        qkv_u8 = Tensor.cat(q_u8, k_u8, v_u8, dim=0).contiguous().realize()
        qkv_proj = _DenseLinear(q5k_linear=_q5k_linear_from_raw(qkv_u8, q_dim + 2 * kv_dim, cfg.hidden_size))
        if commit_q8:
          k_q8 = _quantize_to_ggml_q8_0_raw(k_f32, dev)
          v_q8 = _quantize_to_ggml_q8_0_raw(v_f32, dev)
          kv_q8 = Tensor.cat(k_q8, v_q8, dim=0).contiguous().realize()
          kv_proj = _DenseLinear(q8_linear=_q8_linear_from_raw(kv_q8, 2 * kv_dim, cfg.hidden_size))
        else:
          kv_u8 = Tensor.cat(k_u8, v_u8, dim=0).contiguous().realize()
          kv_proj = _DenseLinear(q5k_linear=_q5k_linear_from_raw(kv_u8, 2 * kv_dim, cfg.hidden_size))
        head.vram_weight_bytes += qkv_proj.nbytes + kv_proj.nbytes
      elif eff_wd == "q8":
        q_u8 = _quantize_to_ggml_q8_0_raw(_read_tensor(f"{p}.self_attn.q_proj.weight", dev, dtypes.float32), dev)
        k_u8 = _quantize_to_ggml_q8_0_raw(_read_tensor(f"{p}.self_attn.k_proj.weight", dev, dtypes.float32), dev)
        v_u8 = _quantize_to_ggml_q8_0_raw(_read_tensor(f"{p}.self_attn.v_proj.weight", dev, dtypes.float32), dev)
        kv_u8 = Tensor.cat(k_u8, v_u8, dim=0).contiguous().realize()
        qkv_u8 = Tensor.cat(q_u8, kv_u8, dim=0).contiguous().realize()
        qkv_proj = _DenseLinear(q8_linear=_q8_linear_from_raw(qkv_u8, q_dim + 2 * kv_dim, cfg.hidden_size))
        kv_proj = _DenseLinear(q8_linear=_q8_linear_from_raw(kv_u8, 2 * kv_dim, cfg.hidden_size))
        head.vram_weight_bytes += qkv_proj.nbytes + kv_proj.nbytes
      else:
        qkv_proj, _ = _load_fused_linear(
          [f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight", f"{p}.self_attn.v_proj.weight"],
          quantize_ok=False,
        )
        kv_proj = _slice_kv_from_qkv(qkv_proj, q_dim, 2 * kv_dim, cfg.hidden_size)
      gate_up_proj, _ = _load_fused_linear(
        [f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight"],
        quantize_ok=True,
      )
      layers.append(_DFlash2Layer(
        input_layernorm=_load_param(f"{p}.input_layernorm.weight", dtypes.float32),
        post_attention_layernorm=_load_param(f"{p}.post_attention_layernorm.weight", dtypes.float32),
        attention_conv=attn_conv,
        mlp_conv=mlp_conv,
        qkv_proj=qkv_proj,
        kv_proj=kv_proj,
        o_proj=_load_linear(f"{p}.self_attn.o_proj.weight", quantize_ok=True),
        q_norm=_load_param(f"{p}.self_attn.q_norm.weight", dtypes.float32),
        k_norm=_load_param(f"{p}.self_attn.k_norm.weight", dtypes.float32),
        gate_up_proj=gate_up_proj,
        down_proj=_load_linear(f"{p}.mlp.down_proj.weight", quantize_ok=True),
        cfg=cfg,
      ))
    head.layers = layers

    # Candidate selector
    head.selector_hidden_proj = _load_linear(
      "candidate_selector.hidden_projection.weight", quantize_ok=False
    )

    pred_name = "candidate_selector.predecessor_codebook"
    succ_name = "candidate_selector.successor_codebook"
    if eff_cb_dev == "cpu":
      head._codebooks_on_cpu = True
      with open(st_path, "rb") as f:
        for attr, nm in (("_cpu_pred_bf16", pred_name), ("_cpu_succ_bf16", succ_name)):
          s, e = hdr[nm]["data_offsets"]
          f.seek(data_off + s)
          raw_b = f.read(e - s)
          setattr(head, attr, raw_b)
          head.host_weight_bytes += len(raw_b)
    elif eff_cb_dev == "host":
      # Allocate pinned host/GTT memory on ``dev`` via BufferSpec(host=True, cpu_access=True, nolru=True):
      # 0.00 MiB GPU VRAM, direct zero-copy PCIe gather from AMD:0 kernels (matches exclusive_moe_cache.py!).
      canon_dev = Device.canonicalize(dev)
      def _load_pinned_host_bf16(nm: str) -> tuple[Tensor, Tensor]:
        info = hdr[nm]
        s, e = info["data_offsets"]
        nbytes = e - s
        shp = tuple(int(d) for d in info["shape"])
        spec = BufferSpec(host=True, cpu_access=True, nolru=True)
        try:
          buf = Buffer(canon_dev, nbytes, options=spec, preallocate=True)
        except BlockingIOError:
          gtt_spec = BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True)
          buf = Buffer(canon_dev, nbytes, options=gtt_spec, preallocate=True)
        with open(st_path, "rb") as f:
          f.seek(data_off + s)
          if not canon_dev.startswith("NULL"):
            host_obj = getattr(buf, "host", None)
            mv = getattr(host_obj, "mv", None) if host_obj is not None else None
            if mv is not None:
              mv_b = mv.cast("B")
              # Direct read from safetensors into pinned host/GTT memory (zero intermediate copy!)
              got = 0
              while got < nbytes:
                r = f.readinto(mv_b[got:nbytes])
                if not r:
                  raise EOFError(f"Short read for {nm}: {got}/{nbytes}")
                got += r
            else:
              buf.copyin(memoryview(f.read(nbytes)))
        head._host_bufs.append(buf)
        head.host_weight_bytes += nbytes
        # Raw uint16 base BUFFER tensor (ZERO bitcast copy when passed to rdna3_dflash_selector!)
        t_u16 = Tensor(UOp.from_buffer(buf, dtypes.uint16)).reshape(shp)
        t_bf16 = t_u16.bitcast(dtypes.bfloat16)
        return t_bf16, t_u16

      head.predecessor_codebook, head._pred_cb_u16 = _load_pinned_host_bf16(pred_name)
      head.successor_codebook, head._succ_cb_u16 = _load_pinned_host_bf16(succ_name)
    else:  # "vram"
      cb_dt = head.compute_dtype
      head.predecessor_codebook = _read_tensor(pred_name, dev, cb_dt)
      head.successor_codebook = _read_tensor(succ_name, dev, cb_dt)
      head.vram_weight_bytes += (
        int(head.predecessor_codebook.numel()) * cb_dt.itemsize
        + int(head.successor_codebook.numel()) * cb_dt.itemsize
      )

    if verbose:
      print(
        f"[DFlash2] Loaded {model_dir.name} ({eff_wd}, cb={eff_cb_dev}, W={head.kv_window}): "
        f"VRAM={head.vram_weight_bytes/1048576:.1f} MiB weights + {head.kv_cache_bytes/1048576:.1f} MiB KV = "
        f"{(head.vram_weight_bytes+head.kv_cache_bytes)/1048576:.1f} MiB | "
        f"Host={head.host_weight_bytes/1048576:.1f} MiB",
        flush=True,
      )
    return head

  # -------------------------------------------------------------------------
  # Context KV Materialization (Prefill & Decode Commit)
  # -------------------------------------------------------------------------

  def _rope_cos_sin(self, positions: Tensor) -> tuple[Tensor, Tensor]:
    # positions: [T] int32 -> cos, sin: [1, 1, T, D//2] FP32
    t_n = int(positions.shape[0])
    if (
      _df_rdna3_rope_cs is not None
      and 1 <= t_n <= 8
      and int(self.inv_freq.shape[0]) == 64
      and _df_rdna3_ok(str(self.device))
    ):
      return _df_rdna3_rope_cs(positions, self.inv_freq)
    freqs = positions.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
    return freqs.cos().reshape(1, 1, t_n, -1), freqs.sin().reshape(1, 1, t_n, -1)

  def _project_context_hidden(self, target_hiddens: Tensor) -> Tensor:
    # target_hiddens: [1, N, 5*H] -> [1, N, H]
    assert self.fc is not None and self.hidden_norm is not None
    x = target_hiddens
    if x.ndim == 2:
      x = x.unsqueeze(0)
    return _rms_norm(self.fc(x), self.hidden_norm, self.cfg.rms_norm_eps)

  def prefill_context(self, target_hiddens: Tensor, start_pos: int) -> None:
    """Append a prefill chunk of target 5-layer hidden states ``[1, N, 10240]`` at ``[start_pos .. start_pos+N-1]``.

    Handles arbitrary chunk lengths ``N`` and automatically retains the most recent
    ``min(N, kv_window)`` positions in the sliding-window ring KV cache.
    """
    x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
    n = int(x.shape[1])
    if n == 0:
      return
    # If chunk exceeds sliding window, only the tail kv_window entries remain visible
    if n > self.kv_window:
      drop = n - self.kv_window
      x = x[:, drop:, :].contiguous()
      start_pos += drop
      n = self.kv_window

    ctx_h = self._project_context_hidden(x)
    pos_t = Tensor.arange(start_pos, start_pos + n, dtype=dtypes.int32).to(self.device)
    cos, sin = self._rope_cos_sin(pos_t)

    assert self.cache_pos is not None
    # Update ring slots cleanly; if contiguous (no wrap), slice-assign; else split into 2 slices
    s0 = start_pos % self.kv_window
    updates: list[Tensor] = []
    if s0 + n <= self.kv_window:
      for l_idx, layer in enumerate(self.layers):
        k, v = layer.project_context_kv(ctx_h, cos, sin)
        updates.append(self.cache_k[l_idx][:, :, s0 : s0 + n, :].assign(k.cast(self.compute_dtype)))
        updates.append(self.cache_v[l_idx][:, :, s0 : s0 + n, :].assign(v.cast(self.compute_dtype)))
      updates.append(self.cache_pos[s0 : s0 + n].assign(pos_t))
    else:
      n1 = self.kv_window - s0
      n2 = n - n1
      for l_idx, layer in enumerate(self.layers):
        k, v = layer.project_context_kv(ctx_h, cos, sin)
        k, v = k.cast(self.compute_dtype), v.cast(self.compute_dtype)
        updates.append(self.cache_k[l_idx][:, :, s0 : self.kv_window, :].assign(k[:, :, :n1, :]))
        updates.append(self.cache_k[l_idx][:, :, 0:n2, :].assign(k[:, :, n1:, :]))
        updates.append(self.cache_v[l_idx][:, :, s0 : self.kv_window, :].assign(v[:, :, :n1, :]))
        updates.append(self.cache_v[l_idx][:, :, 0:n2, :].assign(v[:, :, n1:, :]))
      updates.append(self.cache_pos[s0 : self.kv_window].assign(pos_t[:n1]))
      updates.append(self.cache_pos[0:n2].assign(pos_t[n1:]))
    Tensor.realize(*updates)
    self.ctx_len = max(self.ctx_len, start_pos + n)

  def _get_commit_jit(self, max_t: int) -> TinyJit:
    """Single ``@TinyJit`` committing ``n_commit in 1..max_t`` rows of a ``[1, max_t, 10240]`` verify output.

    Uses the clamped-index trick: indices ``eff_i = min(i, n_commit - 1)`` write identical
    values for any duplicate tail slots, so ONE static graph handles EVERY ``n_commit in 1..max_t``
    and ring wrap-around with ZERO recompilations and ZERO draft KV rollback!
    """
    jit = self._commit_jits.get(max_t)
    if jit is not None:
      return jit

    self._static_ncommit_uop[max_t] = UOp.variable(f"dflash_ncommit_{max_t}", 1, max_t)
    w = self.kv_window
    ar_t = Tensor.arange(max_t, dtype=dtypes.int32).to(self.device).realize()

    use_fused_kv = (
      _df_rdna3_kv_scatter is not None
      and _df_rdna3_rmsnorm_f16 is not None
      and self.cfg.head_dim == 128
      and _df_rdna3_ok(str(self.device))
    )
    if use_fused_kv:
      @TinyJit
      def _commit_fn_fused(target_hiddens: Tensor, sp: UOp, sp_t: Tensor, nc_t: Tensor) -> tuple[Tensor, ...]:
        assert self.fc is not None and self.hidden_norm is not None and self.cache_pos is not None
        x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
        _, ctx_h = _df_rdna3_rmsnorm_f16(self.fc(x), self.hidden_norm, eps=self.cfg.rms_norm_eps)
        pos_full = Tensor(sp, dtype=dtypes.int32, device=self.device) + ar_t
        cos, sin = self._rope_cos_sin(pos_full)
        updates: list[Tensor] = []
        for l_idx, layer in enumerate(self.layers):
          kv = layer.kv_proj(ctx_h)
          res = _df_rdna3_kv_scatter(
            self.cache_k[l_idx], self.cache_v[l_idx], kv, layer.k_norm, cos, sin, sp_t, nc_t,
            cache_pos=(self.cache_pos if l_idx == 0 else None), eps=self.cfg.rms_norm_eps,
          )
          updates.extend(res)
        return tuple(updates)

      self._commit_jits[max_t] = _commit_fn_fused
      self._commit_jit_fused[max_t] = True
      return _commit_fn_fused

    ar_w = Tensor.arange(w, dtype=dtypes.int32).to(self.device).realize()

    @TinyJit
    def _commit_fn(target_hiddens: Tensor, sp: UOp, nc: UOp) -> Tensor:
      # target_hiddens: [1, max_t, 10240]
      ctx_h = self._project_context_hidden(target_hiddens)
      pos_full = Tensor(sp, dtype=dtypes.int32, device=self.device) + ar_t  # [max_t]
      cos, sin = self._rope_cos_sin(pos_full)

      sp_mod = Tensor(sp, dtype=dtypes.int32, device=self.device) % w
      nc_t = Tensor(nc, dtype=dtypes.int32, device=self.device)
      rel = (ar_w - sp_mod + w) % w  # [W] in 0..W-1
      valid = rel < nc_t             # [W] bool
      g_idx = rel.minimum(max_t - 1) # [W] in 0..max_t-1

      assert self.cache_pos is not None
      new_pos = valid.where(Tensor(sp, dtype=dtypes.int32, device=self.device) + rel, self.cache_pos)
      pos_upd = self.cache_pos.assign(new_pos)
      valid_4d = valid.reshape(1, 1, w, 1)

      updates: list[Tensor] = [pos_upd]
      for l_idx, layer in enumerate(self.layers):
        k, v = layer.project_context_kv(ctx_h, cos, sin)  # [1, 2, max_t, 128]
        k = k.cast(self.compute_dtype)
        v = v.cast(self.compute_dtype)
        k_gathered = k[:, :, g_idx, :]
        v_gathered = v[:, :, g_idx, :]
        updates.append(self.cache_k[l_idx].assign(valid_4d.where(k_gathered, self.cache_k[l_idx])))
        updates.append(self.cache_v[l_idx].assign(valid_4d.where(v_gathered, self.cache_v[l_idx])))
      Tensor.realize(*updates)
      return self.cache_pos

    self._commit_jits[max_t] = _commit_fn
    self._commit_jit_fused[max_t] = False
    return _commit_fn

  def commit_context(self, target_hiddens: Tensor, start_pos: int, n_commit: int) -> None:
    """Commit the first ``n_commit`` verified rows of ``target_hiddens [1, T, 10240]`` at ``start_pos``."""
    x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
    max_t = int(x.shape[1])
    if n_commit <= 0:
      return
    assert n_commit <= max_t, f"n_commit={n_commit} > target_hiddens.shape[1]={max_t}"
    if not x.uop.is_realized:
      x = x.contiguous().realize()
    jit = self._get_commit_jit(max_t)
    sp_u = self._static_pos_uop.bind(int(start_pos))
    if self._commit_jit_fused.get(max_t, False):
      sp_t = self._commit_sp_buf.write([int(start_pos)])
      nc_t = self._commit_nc_buf.write([int(n_commit)])
      jit(x, sp_u, sp_t, nc_t)
    else:
      nc_u = self._static_ncommit_uop[max_t].bind(int(n_commit))
      jit(x, sp_u, nc_u)
    self.ctx_len = start_pos + n_commit

  def _get_commit_tree_jit(self, max_t: int) -> TinyJit:
    """Single ``@TinyJit`` committing the winning DDTree path from ``[1, max_t, 10240]`` verify aux hidden.

    Reads ``win_len = commit_meta[0]`` (``1..min(max_t, 8)``) and
    ``win_path_pack = commit_meta[1]`` (4-bit DFS slot index per step ``i = 0..win_len-1``)
    from canonical 64-byte ``io_commit_meta`` (``[16] uint32``). Reuses the exact same 14
    dispatches and weights as linear ``commit_decode`` with ``0.00 MiB`` extra VRAM.
    """
    jit = self._commit_tree_jits.get(max_t)
    if jit is not None:
      return jit

    w = self.kv_window
    n_steps = min(max_t, 8)
    ar_step = Tensor.arange(n_steps, dtype=dtypes.int32).to(self.device).realize()

    use_fused_kv = (
      _df_rdna3_kv_scatter_tree is not None
      and _df_rdna3_rmsnorm_f16 is not None
      and self.cfg.head_dim == 128
      and _df_rdna3_ok(str(self.device))
    )
    if use_fused_kv:
      @TinyJit
      def _commit_tree_fn_fused(
        target_hiddens: Tensor, sp: UOp, sp_t: Tensor, commit_meta: Tensor
      ) -> tuple[Tensor, ...]:
        assert self.fc is not None and self.hidden_norm is not None and self.cache_pos is not None
        x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
        _, ctx_h = _df_rdna3_rmsnorm_f16(self.fc(x), self.hidden_norm, eps=self.cfg.rms_norm_eps)
        pos_full = Tensor(sp, dtype=dtypes.int32, device=self.device) + ar_step
        cos, sin = self._rope_cos_sin(pos_full)
        updates: list[Tensor] = []
        for l_idx, layer in enumerate(self.layers):
          kv = layer.kv_proj(ctx_h)
          res = _df_rdna3_kv_scatter_tree(
            self.cache_k[l_idx], self.cache_v[l_idx], kv, layer.k_norm, cos, sin, sp_t, commit_meta,
            cache_pos=(self.cache_pos if l_idx == 0 else None), eps=self.cfg.rms_norm_eps,
          )
          updates.extend(res)
        return tuple(updates)

      self._commit_tree_jits[max_t] = _commit_tree_fn_fused
      self._commit_tree_jit_fused[max_t] = True
      return _commit_tree_fn_fused

    ar_w = Tensor.arange(w, dtype=dtypes.int32).to(self.device).realize()
    shifts_u32 = Tensor([4 * i for i in range(n_steps)], dtype=dtypes.uint32, device=self.device).realize()

    @TinyJit
    def _commit_tree_fn_fallback(
      target_hiddens: Tensor, sp: UOp, sp_t: Tensor, commit_meta: Tensor
    ) -> Tensor:
      cm = commit_meta.bitcast(dtypes.uint32) if commit_meta.dtype == dtypes.int32 else commit_meta.cast(dtypes.uint32)
      win_len_t = cm[0].cast(dtypes.int32)
      path_pack = cm[1]
      src_idx = ((path_pack >> shifts_u32) & 0xF).cast(dtypes.int32).minimum(max_t - 1)  # [n_steps]

      x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
      x_win = x[:, src_idx, :]  # [1, n_steps, 10240]
      ctx_h = self._project_context_hidden(x_win)
      pos_full = Tensor(sp, dtype=dtypes.int32, device=self.device) + ar_step
      cos, sin = self._rope_cos_sin(pos_full)

      sp_mod = Tensor(sp, dtype=dtypes.int32, device=self.device) % w
      rel = (ar_w - sp_mod + w) % w
      valid = rel < win_len_t
      g_idx = rel.minimum(n_steps - 1)

      assert self.cache_pos is not None
      new_pos = valid.where(Tensor(sp, dtype=dtypes.int32, device=self.device) + rel, self.cache_pos)
      pos_upd = self.cache_pos.assign(new_pos)
      valid_4d = valid.reshape(1, 1, w, 1)

      updates: list[Tensor] = [pos_upd]
      for l_idx, layer in enumerate(self.layers):
        k, v = layer.project_context_kv(ctx_h, cos, sin)
        k = k.cast(self.compute_dtype)
        v = v.cast(self.compute_dtype)
        updates.append(self.cache_k[l_idx].assign(valid_4d.where(k[:, :, g_idx, :], self.cache_k[l_idx])))
        updates.append(self.cache_v[l_idx].assign(valid_4d.where(v[:, :, g_idx, :], self.cache_v[l_idx])))
      Tensor.realize(*updates)
      return self.cache_pos

    self._commit_tree_jits[max_t] = _commit_tree_fn_fallback
    self._commit_tree_jit_fused[max_t] = False
    return _commit_tree_fn_fallback

  def commit_decode_tree(
    self,
    aux_verify: Tensor,
    dflash_pos: int,
    commit_meta_buf: Tensor,
    *,
    win_len: int | None = None,
  ) -> None:
    """Gather & commit only the ``win_len`` winning DDTree rows from ``aux_verify [1, T_tree, 10240]``.

    Reads ``win_len = commit_meta_buf[0]`` and ``win_path_pack = commit_meta_buf[1]`` from the
    canonical 64-byte ``io_commit_meta`` (``[16] uint32``) buffer.
    """
    x = aux_verify if aux_verify.ndim == 3 else aux_verify.unsqueeze(0)
    max_t = int(x.shape[1])
    if not x.uop.is_realized:
      x = x.contiguous().realize()
    cm = commit_meta_buf
    if str(cm.device) != str(self.device):
      cm = cm.to(self.device).contiguous().realize()
    elif not cm.uop.is_realized:
      cm = cm.contiguous().realize()
    jit = self._get_commit_tree_jit(max_t)
    sp_u = self._static_pos_uop.bind(int(dflash_pos))
    sp_t = self._commit_sp_buf.write([int(dflash_pos)])
    jit(x, sp_u, sp_t, cm)
    if win_len is not None:
      self.ctx_len = int(dflash_pos) + int(win_len)

  # -------------------------------------------------------------------------
  # Draft Backbone Forward (Exact block_size=8, Causal + Sliding Window 2048)
  # -------------------------------------------------------------------------

  def forward_backbone(self, block_embeds: Tensor, pos: int | UOp, *, drop_first: bool = False) -> Tensor:
    """Run the 5-layer DFlash-2 backbone on ``block_embeds [1, T_blk, 2048]`` at ``pos .. pos+T_blk-1``.

    Returns final RMSNorm'd hidden states ``[1, T_blk, 2048]`` (or ``[1, T_blk-1, 2048]`` when
    ``drop_first=True``). Does NOT mutate the KV cache.
    """
    cfg = self.cfg
    bsz = int(block_embeds.shape[1])
    assert 1 <= bsz <= cfg.block_size
    assert self.cache_pos is not None and self.norm is not None

    ar_b = Tensor.arange(bsz, dtype=dtypes.int32).to(self.device)
    if isinstance(pos, UOp):
      q_pos = Tensor(pos, dtype=dtypes.int32, device=self.device) + ar_b
    else:
      q_pos = Tensor.arange(int(pos), int(pos) + bsz, dtype=dtypes.int32).to(self.device)

    cos, sin = self._rope_cos_sin(q_pos)

    eff_win = min(cfg.sliding_window, self.kv_window)
    use_fused_backbone = (
      _df_rdna3_attn is not None
      and _df_rdna3_rmsnorm_f16 is not None
      and _df_rdna3_conv_prep is not None
      and _df_rdna3_conv_res_rmsnorm is not None
      and _df_rdna3_qkv_norm_rope is not None
      and _df_rdna3_swiglu_f16 is not None
      and cfg.head_dim == 128
      and cfg.conv_kernel_size == 2
      and _df_rdna3_ok(str(self.device))
    )
    if use_fused_backbone:
      assert self.layers
      dev_s = str(self.device)
      x, h = _df_rdna3_rmsnorm_f16(block_embeds, self.layers[0].input_layernorm, eps=cfg.rms_norm_eps)
      n_layers = len(self.layers)
      can_fuse_cp = (_df_rdna3_q8_convprep is not None and cfg.conv_group_size == 16)
      can_fuse_sw = (_df_rdna3_q8_swiglu is not None)
      can_fuse_cp_q5 = (_df_rdna3_q5k_convprep is not None and cfg.conv_group_size == 16)
      can_fuse_sw_q5 = (_df_rdna3_q5k_swiglu is not None)
      for l_idx, layer in enumerate(self.layers):
        # Attention sublayer: fuse conv_prep into qkv_proj when Q5_K or Q8_0 (saves 5 dispatches + 5 barriers!)
        attn_coeffs = layer.attention_conv.kernel_proj(h)
        if (
          can_fuse_cp_q5
          and layer.qkv_proj.q5k_linear is not None
          and _can_df_q5k(int(layer.qkv_proj.q5k_linear.weight.shape[0]), int(layer.qkv_proj.q5k_linear.weight.shape[1]), bsz, dev_s)
        ):
          qkv = _df_rdna3_q5k_convprep(
            h, attn_coeffs, layer.attention_conv.base0_f32, layer.qkv_proj.q5k_linear.packed,
            int(layer.qkv_proj.q5k_linear.weight.shape[0]), int(layer.qkv_proj.q5k_linear.weight.shape[1]),
          )
        elif (
          can_fuse_cp
          and layer.qkv_proj.q8_linear is not None
          and _can_df_q8(int(layer.qkv_proj.q8_linear.weight.shape[0]), int(layer.qkv_proj.q8_linear.weight.shape[1]), bsz, dev_s)
        ):
          qkv = _df_rdna3_q8_convprep(
            h, attn_coeffs, layer.attention_conv.base0_f32, layer.qkv_proj.q8_linear.packed,
            int(layer.qkv_proj.q8_linear.weight.shape[0]), int(layer.qkv_proj.q8_linear.weight.shape[1]),
          )
        else:
          h_att = _df_rdna3_conv_prep(h, attn_coeffs, layer.attention_conv.base0_f32, cfg.conv_group_size)
          qkv = layer.qkv_proj(h_att)
        q, kb, vb = _df_rdna3_qkv_norm_rope(
          qkv, layer.q_norm, layer.k_norm, cos, sin,
          hq=cfg.num_attention_heads, hkv=cfg.num_key_value_heads, hd=cfg.head_dim, eps=cfg.rms_norm_eps,
        )
        attn_out = _df_rdna3_attn(
          q, kb, vb, self.cache_k[l_idx], self.cache_v[l_idx], self.cache_pos, q_pos,
          eff_win=eff_win, is_causal=cfg.is_causal, out_f16=True,
        )
        attn_out = layer.o_proj(attn_out)
        x, h = _df_rdna3_conv_res_rmsnorm(
          x, attn_out, attn_coeffs, layer.attention_conv.base1_f32, layer.post_attention_layernorm,
          group_size=cfg.conv_group_size, eps=cfg.rms_norm_eps, out_f16=True,
        )
        # MLP sublayer: fuse conv_prep into gate_up_proj + fuse swiglu into down_proj (-10 dispatches!)
        mlp_coeffs = layer.mlp_conv.kernel_proj(h)
        if (
          can_fuse_cp_q5
          and layer.gate_up_proj.q5k_linear is not None
          and _can_df_q5k(int(layer.gate_up_proj.q5k_linear.weight.shape[0]), int(layer.gate_up_proj.q5k_linear.weight.shape[1]), bsz, dev_s)
        ):
          gu = _df_rdna3_q5k_convprep(
            h, mlp_coeffs, layer.mlp_conv.base0_f32, layer.gate_up_proj.q5k_linear.packed,
            int(layer.gate_up_proj.q5k_linear.weight.shape[0]), int(layer.gate_up_proj.q5k_linear.weight.shape[1]),
          )
        elif (
          can_fuse_cp
          and layer.gate_up_proj.q8_linear is not None
          and _can_df_q8(int(layer.gate_up_proj.q8_linear.weight.shape[0]), int(layer.gate_up_proj.q8_linear.weight.shape[1]), bsz, dev_s)
        ):
          gu = _df_rdna3_q8_convprep(
            h, mlp_coeffs, layer.mlp_conv.base0_f32, layer.gate_up_proj.q8_linear.packed,
            int(layer.gate_up_proj.q8_linear.weight.shape[0]), int(layer.gate_up_proj.q8_linear.weight.shape[1]),
          )
        else:
          h_mlp = _df_rdna3_conv_prep(h, mlp_coeffs, layer.mlp_conv.base0_f32, cfg.conv_group_size)
          gu = layer.gate_up_proj(h_mlp)
        if (
          can_fuse_sw_q5
          and layer.down_proj.q5k_linear is not None
          and _can_df_q5k(int(layer.down_proj.q5k_linear.weight.shape[0]), int(layer.down_proj.q5k_linear.weight.shape[1]), bsz, dev_s)
        ):
          mlp_out = _df_rdna3_q5k_swiglu(
            gu, layer.down_proj.q5k_linear.packed,
            int(layer.down_proj.q5k_linear.weight.shape[0]), int(layer.down_proj.q5k_linear.weight.shape[1]),
          )
        elif (
          can_fuse_sw
          and layer.down_proj.q8_linear is not None
          and _can_df_q8(int(layer.down_proj.q8_linear.weight.shape[0]), int(layer.down_proj.q8_linear.weight.shape[1]), bsz, dev_s)
        ):
          mlp_out = _df_rdna3_q8_swiglu(
            gu, layer.down_proj.q8_linear.packed,
            int(layer.down_proj.q8_linear.weight.shape[0]), int(layer.down_proj.q8_linear.weight.shape[1]),
          )
        else:
          mlp_act = _df_rdna3_swiglu_f16(gu, cfg.intermediate_size)
          mlp_out = layer.down_proj(mlp_act)
        is_last = (l_idx + 1 == n_layers)
        next_norm = self.norm if is_last else self.layers[l_idx + 1].input_layernorm
        do_drop = (is_last and drop_first and bsz > 1)
        x, h = _df_rdna3_conv_res_rmsnorm(
          x, mlp_out, mlp_coeffs, layer.mlp_conv.base1_f32, next_norm,
          group_size=cfg.conv_group_size, eps=cfg.rms_norm_eps,
          out_f16=(True if do_drop else (not is_last)),
          drop_first=do_drop,
        )
      return h

    use_fused_attn = (
      _df_rdna3_attn is not None
      and cfg.head_dim == 128
      and _df_rdna3_ok(str(self.device))
    )
    if use_fused_attn:
      attn_bias = None
    else:
      # Exact causal + sliding-window mask over [cache_pos (W) || q_pos (8)]
      k_pos_all = self.cache_pos.cat(q_pos, dim=0)            # [W + 8]
      dist = q_pos.unsqueeze(1) - k_pos_all.unsqueeze(0)      # [8, W + 8]
      if cfg.is_causal:
        allowed = (dist >= 0) & (dist < eff_win)
      else:
        allowed = (dist < eff_win) & (dist > -eff_win)
      attn_bias = allowed.where(0.0, -1e9).cast(dtypes.float32).reshape(1, 1, 1, bsz, self.kv_window + bsz)

    x = block_embeds.cast(self.compute_dtype)
    for l_idx, layer in enumerate(self.layers):
      x = layer.forward(
        x, cos, sin, self.cache_k[l_idx], self.cache_v[l_idx], attn_bias,
        cache_pos=self.cache_pos, q_pos=q_pos, eff_win=eff_win,
      )
    out = _rms_norm(x, self.norm, cfg.rms_norm_eps)
    return out[:, 1:, :].contiguous() if (drop_first and bsz > 1) else out

  # -------------------------------------------------------------------------
  # CandidateSelector (GPU/Host Tensor Path & Zero-VRAM CPU Path)
  # -------------------------------------------------------------------------

  def _transform_unary_logits(self, logits_f32: Tensor) -> Tensor:
    out = logits_f32
    if self.cfg.output_multiplier != 1.0:
      out = out * self.cfg.output_multiplier
    if self.cfg.final_logit_softcapping is not None:
      cap = self.cfg.final_logit_softcapping
      out = (out / cap).tanh() * cap
    return out

  def _topk_unary(self, logits_f32: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
    sl_p, sl_sb = 0, DFLASH_SHORTLIST_SPECIAL_BASE
    if self._lm_head_shortlist is not None and int(logits_f32.shape[-1]) == self._lm_head_shortlist[2]:
      sl_p, sl_sb = self._lm_head_shortlist[0], self._lm_head_shortlist[1]
    return _exact_topk_2d(logits_f32, top_k, shortlist_prefix=sl_p, special_base=sl_sb)

  def _selector_walk_gpu(
    self,
    pred_hidden: Tensor,      # [1, K, 2048]
    candidate_ids: Tensor,    # [K, 16] int32
    unary_logits: Tensor,     # [K, 16] fp32
    anchor_token: Tensor,     # [1] int32
    *,
    greedy: bool,
    temperature: Tensor | None = None,  # scalar fp32
    rng_u: Tensor | None = None,        # [K] fp32
    pack_out: bool = False,
  ) -> tuple[Tensor, Tensor | None]:
    """Run DFlash-2 low-rank bilinear CandidateSelector walk inside the TinyGrad graph."""
    assert self.selector_hidden_proj is not None
    assert self.predecessor_codebook is not None and self.successor_codebook is not None
    k_slots = int(candidate_ids.shape[0])
    top_k = self.cfg.selector_top_k
    cb_dev = str(self.predecessor_codebook.device)

    h_proj = self.selector_hidden_proj(pred_hidden.reshape(k_slots, self.cfg.hidden_size)).float()  # [K, 256]

    if (
      _df_rdna3_selector is not None
      and self.cfg.selector_rank == 256
      and self.predecessor_codebook.dtype == dtypes.bfloat16
      and self.successor_codebook.dtype == dtypes.bfloat16
      and Device.canonicalize(cb_dev) == Device.canonicalize(str(self.device))
      and _df_rdna3_ok(str(self.device))
    ):
      pcb_in = self._pred_cb_u16 if self._pred_cb_u16 is not None else self.predecessor_codebook
      scb_in = self._succ_cb_u16 if self._succ_cb_u16 is not None else self.successor_codebook
      return _df_rdna3_selector(
        h_proj, candidate_ids, unary_logits,
        pcb_in, scb_in, anchor_token,
        greedy=greedy, temp_t=temperature, rng_u=rng_u, pack_out=pack_out,
      )

    # Gather successor codebook rows for all K * top_k candidates in one shot
    cand_on_cb = candidate_ids.to(cb_dev) if str(candidate_ids.device) != cb_dev else candidate_ids
    succ_keys = self.successor_codebook[cand_on_cb].to(self.device).float()  # [K, 16, 256]

    pred_tok = anchor_token.reshape(1)  # [1] int32
    chosen_toks: list[Tensor] = []
    q_rows_list: list[Tensor] = []
    tril_k = None if greedy else Tensor.ones(top_k, top_k, dtype=dtypes.float32, device=self.device).tril()

    for e in range(k_slots):
      pt_cb = pred_tok.to(cb_dev) if str(pred_tok.device) != cb_dev else pred_tok
      pred_vec = self.predecessor_codebook[pt_cb].to(self.device).float()  # [1, 256]
      ctx = pred_vec * h_proj[e : e + 1]                                   # [1, 256]
      trans = (ctx.unsqueeze(1) * succ_keys[e : e + 1]).sum(-1).squeeze(0) # [16]
      scores_e = unary_logits[e] + trans                                   # [16] fp32
      if greedy:
        sel_idx = scores_e.argmax()  # scalar int32
        pred_tok = candidate_ids[e, sel_idx].reshape(1)
        chosen_toks.append(pred_tok)
      else:
        assert temperature is not None and rng_u is not None and tril_k is not None
        q_e = (scores_e / temperature.clamp(min_=1e-5)).softmax(-1)        # [16] fp32
        cdf = (tril_k * q_e.unsqueeze(0)).sum(-1)                          # [16] exact cumsum in 1 op
        sel_idx = (rng_u[e] >= cdf).cast(dtypes.int32).sum().minimum(top_k - 1)
        pred_tok = candidate_ids[e, sel_idx].reshape(1)
        chosen_toks.append(pred_tok)
        q_rows_list.append(q_e.unsqueeze(0))

    draft_tokens = Tensor.cat(*chosen_toks, dim=0)  # [K] int32
    q_rows = Tensor.cat(*q_rows_list, dim=0) if not greedy else None  # [K, 16] fp32
    return draft_tokens, q_rows

  def _cpu_read_bf16_row(self, buf: bytes, row_idx: int) -> list[float]:
    r = self.cfg.selector_rank
    off = row_idx * r * 2
    u16 = struct.unpack_from(f"<{r}H", buf, off)
    u32 = array.array("I", (v << 16 for v in u16))
    return list(struct.unpack(f"<{r}f", u32.tobytes()))

  def _selector_walk_cpu(
    self,
    h_proj_list: list[list[float]],    # [K][256]
    cand_ids_list: list[list[int]],    # [K][16]
    unary_list: list[list[float]],     # [K][16]
    anchor_id: int,
    *,
    greedy: bool,
    temperature: float = 1.0,
    rng_u: list[float] | None = None,
  ) -> tuple[list[int], list[list[float]] | None]:
    """Pure-Python zero-VRAM CandidateSelector walk over CPU BF16 codebooks."""
    assert self._cpu_pred_bf16 is not None and self._cpu_succ_bf16 is not None
    k_slots = len(cand_ids_list)
    top_k = self.cfg.selector_top_k
    pred_id = int(anchor_id)
    chosen: list[int] = []
    q_rows: list[list[float]] = []

    for e in range(k_slots):
      p_vec = self._cpu_read_bf16_row(self._cpu_pred_bf16, pred_id)
      hp = h_proj_list[e]
      ctx = [a * b for a, b in zip(p_vec, hp)]
      scores_e: list[float] = []
      for c in range(top_k):
        cid = cand_ids_list[e][c]
        s_vec = self._cpu_read_bf16_row(self._cpu_succ_bf16, cid)
        dot = sum(a * b for a, b in zip(ctx, s_vec))
        scores_e.append(unary_list[e][c] + dot)
      if greedy:
        best_c = max(range(top_k), key=lambda c: scores_e[c])
        pred_id = cand_ids_list[e][best_c]
        chosen.append(pred_id)
      else:
        assert rng_u is not None
        t_eff = max(float(temperature), 1e-5)
        mx = max(scores_e)
        exps = [math.exp((s - mx) / t_eff) for s in scores_e]
        z = sum(exps)
        probs = [v / z for v in exps]
        u = float(rng_u[e])
        cdf = 0.0
        sel_c = top_k - 1
        for c, pv in enumerate(probs):
          cdf += pv
          if u < cdf:
            sel_c = c
            break
        pred_id = cand_ids_list[e][sel_c]
        chosen.append(pred_id)
        q_rows.append(probs)

    return chosen, (None if greedy else q_rows)

  # -------------------------------------------------------------------------
  # Public Single-Pass Draft API (Greedy & Stochastic, Supporting verify_k in 1..7)
  # -------------------------------------------------------------------------

  def _make_block_token_tensor(self, anchor_t: Tensor) -> Tensor:
    # anchor_t: [1] int32 on self.device -> [1, 8] int32 = [anchor, MASK x 7]
    masks = Tensor.full((self.cfg.block_size - 1,), self.cfg.mask_token_id, dtype=dtypes.int32, device=self.device)
    return anchor_t.reshape(1).cat(masks, dim=0).reshape(1, self.cfg.block_size)

  def _get_draft_greedy_jit(self, verify_k: int) -> TinyJit:
    jit = self._draft_greedy_jits.get(verify_k)
    if jit is not None:
      return jit
    assert self._embed_fn is not None and self._lm_head_fn is not None
    assert self.selector_hidden_proj is not None
    top_k = self.cfg.selector_top_k
    # When is_causal=True (Qwen4 DFlash-2) + causal 2-tap conv, positions > verify_k never affect
    # positions 0..verify_k! Trimming eff_bsz = verify_k + 1 (T=4 for K=3) is 100% mathematically
    # identical to T=8 while cutting backbone FLOPs 2x and keeping x 100% in VGPRs!
    eff_bsz = (verify_k + 1) if self.cfg.is_causal else self.cfg.block_size
    mask_row = self._embed_fn(Tensor([[self.cfg.mask_token_id]], dtype=dtypes.int32, device=self.device))
    mask_tail = mask_row.expand(1, eff_bsz - 1, int(mask_row.shape[-1])).contiguous().realize()

    if self._codebooks_on_cpu:
      @TinyJit
      def _run_cpu_cb(anchor_t: Tensor, sp: UOp) -> tuple[Tensor, Tensor, Tensor]:
        anchor_emb = self._embed_fn(anchor_t.reshape(1, 1))
        blk_emb = anchor_emb.cat(mask_tail, dim=1)
        h_all = self.forward_backbone(blk_emb, sp)
        pred_h = h_all[:, 1 : 1 + verify_k, :].contiguous()
        logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
        unary_vals, cand_ids = self._topk_unary(logits, top_k)
        h_proj = self.selector_hidden_proj(pred_h.reshape(verify_k, self.cfg.hidden_size)).float()
        return cand_ids.contiguous(), unary_vals.contiguous(), h_proj.contiguous()

      self._draft_greedy_jits[verify_k] = _run_cpu_cb
      return _run_cpu_cb

    @TinyJit
    def _run_gpu_cb(anchor_t: Tensor, sp: UOp) -> Tensor:
      anchor_emb = self._embed_fn(anchor_t.reshape(1, 1))
      blk_emb = anchor_emb.cat(mask_tail, dim=1)
      if eff_bsz == verify_k + 1:
        pred_h = self.forward_backbone(blk_emb, sp, drop_first=True)
      else:
        h_all = self.forward_backbone(blk_emb, sp)
        pred_h = h_all[:, 1 : 1 + verify_k, :].contiguous()
      logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
      unary_vals, cand_ids = self._topk_unary(logits, top_k)
      draft_toks, _ = self._selector_walk_gpu(
        pred_h, cand_ids, unary_vals, anchor_t, greedy=True
      )
      return draft_toks.contiguous()

    self._draft_greedy_jits[verify_k] = _run_gpu_cb
    return _run_gpu_cb

  def _get_draft_stoch_jit(self, verify_k: int) -> TinyJit:
    jit = self._draft_stoch_jits.get(verify_k)
    if jit is not None:
      return jit
    assert self._embed_fn is not None and self._lm_head_fn is not None
    assert self.selector_hidden_proj is not None
    top_k = self.cfg.selector_top_k
    eff_bsz = (verify_k + 1) if self.cfg.is_causal else self.cfg.block_size
    mask_row = self._embed_fn(Tensor([[self.cfg.mask_token_id]], dtype=dtypes.int32, device=self.device))
    mask_tail = mask_row.expand(1, eff_bsz - 1, int(mask_row.shape[-1])).contiguous().realize()

    if self._codebooks_on_cpu:
      # Same GPU portion as greedy!
      return self._get_draft_greedy_jit(verify_k)

    @TinyJit
    def _run_gpu_cb_stoch(
      anchor_t: Tensor, sp: UOp, temp_t: Tensor, u_t: Tensor
    ) -> Tensor:
      anchor_emb = self._embed_fn(anchor_t.reshape(1, 1))
      blk_emb = anchor_emb.cat(mask_tail, dim=1)
      if eff_bsz == verify_k + 1:
        pred_h = self.forward_backbone(blk_emb, sp, drop_first=True)
      else:
        h_all = self.forward_backbone(blk_emb, sp)
        pred_h = h_all[:, 1 : 1 + verify_k, :].contiguous()
      logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
      unary_vals, cand_ids = self._topk_unary(logits, top_k)
      # Pack (draft_toks [K], cand_ids [K*top_k], q_rows bitcast i32 [K*top_k]) into ONE single
      # int32 tensor so host readback is 1 single GPU->CPU sync instead of 3!
      # On RDNA3, pack_out=True writes packed_i32 directly inside sel_stoch (eliminates E_33_3!).
      can_pack_direct = (
        _df_rdna3_selector is not None
        and self.cfg.selector_rank == 256
        and self.predecessor_codebook is not None
        and self.successor_codebook is not None
        and self.predecessor_codebook.dtype == dtypes.bfloat16
        and self.successor_codebook.dtype == dtypes.bfloat16
        and Device.canonicalize(str(self.predecessor_codebook.device)) == Device.canonicalize(str(self.device))
        and _df_rdna3_ok(str(self.device))
      )
      draft_toks, q_rows = self._selector_walk_gpu(
        pred_h, cand_ids, unary_vals, anchor_t, greedy=False, temperature=temp_t, rng_u=u_t,
        pack_out=can_pack_direct,
      )
      if can_pack_direct:
        return draft_toks
      assert q_rows is not None
      return Tensor.cat(
        draft_toks.reshape(-1),
        cand_ids.reshape(-1),
        q_rows.bitcast(dtypes.int32).reshape(-1),
        dim=0,
      ).contiguous()

    self._draft_stoch_jits[verify_k] = _run_gpu_cb_stoch
    return _run_gpu_cb_stoch

  def draft_block_greedy(
    self,
    anchor_token: int | Tensor,
    pos: int,
    *,
    verify_k: int = 7,
  ) -> list[int]:
    """Run ONE single DFlash-2 forward pass (``block_size=8``) and propose ``verify_k`` greedy tokens."""
    assert 1 <= verify_k <= self.cfg.block_size - 1
    anchor_id = int(anchor_token.item()) if isinstance(anchor_token, Tensor) else int(anchor_token)
    anchor_t = self._anchor_buf.write([anchor_id])
    jit = self._get_draft_greedy_jit(verify_k)
    sp_u = self._static_pos_uop.bind(int(pos))
    if self._codebooks_on_cpu:
      cand_ids, unary_vals, h_proj = jit(anchor_t, sp_u)
      chosen, _ = self._selector_walk_cpu(
        h_proj.tolist(), cand_ids.tolist(), unary_vals.tolist(), anchor_id, greedy=True
      )
      return chosen
    draft_toks = jit(anchor_t, sp_u)
    return [int(x) for x in draft_toks.tolist()]

  def draft_block_stochastic(
    self,
    anchor_token: int | Tensor,
    pos: int,
    temperature: float,
    rng_u: list[float] | Tensor,
    *,
    verify_k: int = 7,
  ) -> tuple[list[int], list[list[int]], list[list[float]]]:
    """Run ONE single DFlash-2 forward pass and sample ``verify_k`` tokens + sparse ``q_rows``.

    Returns ``(draft_tokens [K], candidate_ids [K][16], q_rows [K][16])`` ready for
    ``verify_stochastic_sparse(..., block_verification=True)``.
    """
    assert 1 <= verify_k <= self.cfg.block_size - 1
    anchor_id = int(anchor_token.item()) if isinstance(anchor_token, Tensor) else int(anchor_token)
    anchor_t = self._anchor_buf.write([anchor_id])
    sp_u = self._static_pos_uop.bind(int(pos))
    if self._codebooks_on_cpu:
      jit = self._get_draft_greedy_jit(verify_k)
      cand_ids, unary_vals, h_proj = jit(anchor_t, sp_u)
      u_list = rng_u.tolist() if isinstance(rng_u, Tensor) else [float(v) for v in rng_u]
      cand_list = cand_ids.tolist()
      chosen, q_rows = self._selector_walk_cpu(
        h_proj.tolist(), cand_list, unary_vals.tolist(), anchor_id,
        greedy=False, temperature=temperature, rng_u=u_list,
      )
      assert q_rows is not None
      return chosen, cand_list, q_rows

    u_list = [float(v) for v in (rng_u.tolist() if isinstance(rng_u, Tensor) else rng_u)]
    assert len(u_list) >= verify_k
    u_buf = self._u_bufs.get(verify_k)
    if u_buf is None:
      u_buf = _StaticScalarBuf((verify_k,), dtypes.float32, "f", self.device)
      self._u_bufs[verify_k] = u_buf
    temp_t = self._temp_buf.write([max(float(temperature), 1e-5)])
    u_t = u_buf.write(u_list[:verify_k])
    jit = self._get_draft_stoch_jit(verify_k)
    packed_i32 = jit(anchor_t, sp_u, temp_t, u_t).tolist()
    tk = self.cfg.selector_top_k
    n_c = verify_k * tk
    draft_toks = [int(x) for x in packed_i32[:verify_k]]
    c_flat = [int(x) for x in packed_i32[verify_k : verify_k + n_c]]
    q_i32 = packed_i32[verify_k + n_c : verify_k + 2 * n_c]
    q_flat = struct.unpack(f"<{n_c}f", struct.pack(f"<{n_c}i", *q_i32))
    cand_ids = [c_flat[e * tk : (e + 1) * tk] for e in range(verify_k)]
    q_rows = [list(q_flat[e * tk : (e + 1) * tk]) for e in range(verify_k)]
    return draft_toks, cand_ids, q_rows

  # -------------------------------------------------------------------------
  # DDTree Single-Pass Tree Draft API (T_tree=4 / 6 / 8 / 12, Heavy-Light DFS Order)
  # -------------------------------------------------------------------------

  def _get_draft_tree_jit(self, T_tree: int = 8, *, verify_k: int | None = None, max_branch: int = 4) -> TinyJit:
    """JIT-captured DDTree drafter: existing ``K=verify_k`` backbone + ``lm_head`` + ``top16`` + 1-WG ``rdna3_dflash_tree_selector``.

    Defaults ``verify_k = min(T_tree - 1, block_size - 1)`` (``K=3`` for ``T_tree=4``, ``K=5`` for ``T_tree=6``, ``K=7`` for ``T_tree=8/12``).
    Output tensor ``io_df_tree_packed`` (``[5*T_tree + K*16 + T_tree*16] int32``;
    ``[132] i32 = 528 B`` for ``T_tree=4, K=3``; ``[206] i32 = 824 B`` for ``T_tree=6, K=5``;
    ``[280] i32 = 1120 B`` for ``T_tree=8, K=7``) is already in Heavy-Light DFS pre-order.
    """
    jit = self._draft_tree_jits.get(T_tree)
    if jit is not None:
      return jit
    assert self._embed_fn is not None and self._lm_head_fn is not None
    assert self.selector_hidden_proj is not None
    assert _df_rdna3_tree_selector is not None, "dflash_lab.rdna3_dflash_tree not available"
    eff_k = int(verify_k) if verify_k is not None else min(T_tree - 1, self.cfg.block_size - 1)
    assert 1 <= eff_k <= self.cfg.block_size - 1
    assert T_tree >= 2 and T_tree <= 15
    top_k = self.cfg.selector_top_k
    eff_bsz = (eff_k + 1) if self.cfg.is_causal else self.cfg.block_size
    mask_row = self._embed_fn(Tensor([[self.cfg.mask_token_id]], dtype=dtypes.int32, device=self.device))
    mask_tail = mask_row.expand(1, eff_bsz - 1, int(mask_row.shape[-1])).contiguous().realize()

    if self._codebooks_on_cpu:
      return self._get_draft_greedy_jit(eff_k)

    assert self.predecessor_codebook is not None and self.successor_codebook is not None
    assert self.cfg.selector_rank == 256
    assert self.predecessor_codebook.dtype == dtypes.bfloat16 and self.successor_codebook.dtype == dtypes.bfloat16
    assert Device.canonicalize(str(self.predecessor_codebook.device)) == Device.canonicalize(str(self.device))
    assert _df_rdna3_ok(str(self.device)), f"rdna3_dflash_tree_selector requires RDNA3/HIP device, got {self.device}"

    pcb_in = self._pred_cb_u16 if self._pred_cb_u16 is not None else self.predecessor_codebook
    scb_in = self._succ_cb_u16 if self._succ_cb_u16 is not None else self.successor_codebook

    @TinyJit
    def _run_gpu_cb_tree(
      anchor_t: Tensor, sp: UOp, temp_t: Tensor, u_t: Tensor
    ) -> Tensor:
      anchor_emb = self._embed_fn(anchor_t.reshape(1, 1))
      blk_emb = anchor_emb.cat(mask_tail, dim=1)
      if eff_bsz == eff_k + 1:
        pred_h = self.forward_backbone(blk_emb, sp, drop_first=True)
      else:
        h_all = self.forward_backbone(blk_emb, sp)
        pred_h = h_all[:, 1 : 1 + eff_k, :].contiguous()
      logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
      unary_vals, cand_ids = self._topk_unary(logits, top_k)
      h_proj = self.selector_hidden_proj(pred_h.reshape(eff_k, self.cfg.hidden_size)).float()
      return _df_rdna3_tree_selector(
        h_proj, cand_ids, unary_vals, pcb_in, scb_in,
        anchor_t, temp_t, u_t,
        T_tree=T_tree, max_branch=max_branch,
      )

    self._draft_tree_jits[T_tree] = _run_gpu_cb_tree
    return _run_gpu_cb_tree

  def draft_tree_step(
    self,
    anchor_tok: int | Tensor,
    pos: int,
    u_tree: list[float] | Tensor,
    temp: float = 1.0,
    *,
    T_tree: int = 8,
    verify_k: int | None = None,
    max_branch: int = 4,
    return_tensor: bool = False,
  ) -> Any:
    """Run ONE DFlash-2 forward pass + 1-WG DDTree selector -> Heavy-Light DFS ``DDTree`` (or packed Tensor).

    Defaults ``verify_k = min(T_tree - 1, block_size - 1)`` (``K=5`` for ``T_tree=6``, ``K=7`` for ``T_tree=8/12``).
    JIT-captured in ``self._draft_tree_jits[T_tree]`` with inputs
    ``(io_df_anchor [1] i32, dflash_pos UOp, io_df_temp [1] f32, io_df_u_{T_tree-1} [T_tree-1] f32)``
    and output ``io_df_tree_packed`` (``[206] i32 = 824 B`` for ``T_tree=6``; ``[280] i32 = 1120 B`` for ``T_tree=8``).
    """
    eff_k = int(verify_k) if verify_k is not None else min(T_tree - 1, self.cfg.block_size - 1)
    assert 1 <= eff_k <= self.cfg.block_size - 1
    u_len = T_tree - 1
    anchor_id = int(anchor_tok.item()) if isinstance(anchor_tok, Tensor) else int(anchor_tok)
    anchor_t = self._anchor_buf.write([anchor_id])
    sp_u = self._static_pos_uop.bind(int(pos))
    u_list = [float(v) for v in (u_tree.tolist() if isinstance(u_tree, Tensor) else u_tree)]
    assert len(u_list) >= u_len, f"u_tree needs >= {u_len} uniforms for T_tree={T_tree}, got {len(u_list)}"

    if self._codebooks_on_cpu:
      assert _build_ddtree_ref is not None
      assert self._cpu_pred_bf16 is not None and self._cpu_succ_bf16 is not None
      jit = self._get_draft_greedy_jit(eff_k)
      cand_ids, unary_vals, h_proj = jit(anchor_t, sp_u)
      c_list = cand_ids.tolist()
      u_vals = unary_vals.tolist()
      hp_list = h_proj.tolist()
      # Lazy slice reader adapter for CPU fallback
      class _CpuCbView:
        def __init__(self, head: "Qwen4DFlash2Head", raw: bytes):
          self._h, self._raw = head, raw
        def __getitem__(self, idx: int) -> list[float]:
          return self._h._cpu_read_bf16_row(self._raw, idx)
      return _build_ddtree_ref(
        hp_list, c_list, u_vals,
        _CpuCbView(self, self._cpu_pred_bf16), _CpuCbView(self, self._cpu_succ_bf16),  # type: ignore[arg-type]
        anchor_id, float(temp), u_list[:u_len], T_tree=T_tree, max_branch=max_branch,
      )

    u_buf = self._u_bufs.get(u_len)
    if u_buf is None:
      u_buf = _StaticScalarBuf((u_len,), dtypes.float32, "f", self.device)
      self._u_bufs[u_len] = u_buf
    temp_t = self._temp_buf.write([max(float(temp), 1e-5)])
    u_t = u_buf.write(u_list[:u_len])
    jit = self._get_draft_tree_jit(T_tree, verify_k=eff_k, max_branch=max_branch)
    packed = jit(anchor_t, sp_u, temp_t, u_t)
    if return_tensor:
      return packed
    assert _unpack_ddtree_packed is not None
    return _unpack_ddtree_packed(packed.tolist(), T_tree, eff_k, self.cfg.selector_top_k)
