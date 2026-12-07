"""EXL3 (`turboderp/Qwen4-35B-A3B-exl3`) Model Loader, Dense/Embed/MoE Dispatchers & Safetensors Bindings.

Wires `rdna3_exl3_kernels.py` + `exl3_safetensors.py` cleanly into TinyGrad's `Transformer`,
`ExclusiveMoECache`, `Qwen4Engine`, and `export_live_qwen4_aot.py`:
  - `Exl3Linear`: wraps `(trellis, suh, svh, K)` -> `exl3_dense_decode` (T <= 8) and
    `exl3_dense_prefill_wmma` (T > 8 or symbolic T with mult-32 pad/slice).
  - `Exl3SliceLinear`: lightweight slice wrapper for fused `indexer_qk` (`2048 -> 640 = [Q:512, K:128]`).
  - `Exl3TokenEmbedding`: zero-VRAM (`AMD:0:host` GTT) `K=6` `mul1` + `WHT_256` + `signs` RDNA3 Wave32 HIP
    kernel (preserves `io_tokens` / `io_verify_in_tokens` / `io_df_anchor` ABIs in `qwen4-rs` with 0 CPU ops!)
    plus `Exl3TokenEmbedTable` CPU fallback.
  - `Exl3NgramPLETable`: drop-in `blk.1.ple.table` backed by `Exl3NgramTable` (`ngram_embedding.safetensors`,
    `K=8`, 128 shards, decoded to `f32` rows matching `qwen4-rs/src/exl3.rs::Exl3NgramCache`).
  - `Exl3ExpertFileSource`: streams per-expert `(trellis, suh, svh)` straight into the locked
    `[trellis | suh | svh]` slot ABI (`463,872 B = 453 KiB` for `K=3.5`) of 1 uniform 40-layer `ExclusiveExpertBank`.
  - `exl3_moe_prefill_wmma_layer`: grouped `m_tile=16` RDNA3 EXL3 MoE WMMA prefill (`rdna3_moe_route_v2` +
    `_gen_exl3_moe_gu_wmma` + `_gen_exl3_moe_dn_wmma`, `slot_bound = max(n_slots, 8192)`).
  - `load_exclusive_exl3_model`: loads full Qwen4-35B-A3B EXL3 (or synthetic N-layer EXL3) directly onto
    `vram_device` + `ram_device`, packing `hc_dense` `F16 -> Q8_0` (`[272, 8192]` / `[8192, 256]`) and
    registering exact `"safetensors_binding"` metadata on every persistent GPU weight buffer.
"""
from __future__ import annotations

import array
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import functools
import math
import os
from pathlib import Path
import struct
import time
from typing import Any, Sequence

from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.model import (
  ExpertGating,
  HCConfig,
  IndexerConfig,
  Linear,
  PLEConfig,
  SSMConfig,
  Transformer,
  TransformerConfig,
)
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo

from exl3_safetensors import (
  Exl3LinearSpec,
  Exl3NgramTable,
  Exl3SafetensorsStore,
  Exl3TokenEmbedTable,
  GGML_TYPE_Q8_0,
  HcSiteSpec,
  Qwen4Exl3ModelSpec,
  bf16_bits_to_f32,
  map_qwen4_exl3_tensors,
  pack_f16_to_q8_0,
  pack_hc_down_inject_q8_0,
  pack_hc_up_q8_0,
)
from rdna3_exl3_kernels import (
  _HIP_EXL3_COMMON,
  _gen_exl3_moe_dn_wmma,
  _gen_exl3_moe_gu_wmma,
  _launch_hip,
  exl3_dense_decode,
  exl3_dense_prefill_wmma,
  exl3_moe_decode_layer,
  exl3_moe_slot_bytes,
  is_rdna4_device,
  k_to_k2,
)

# ---------------------------------------------------------------------------
# EXL3 Synthetic QType Encoding for ExclusiveMoECache (`1000 + round(2 * K)`)
# ---------------------------------------------------------------------------
EXL3_QTYPE_BASE = 1000


def exl3_qtype(K: int | float) -> int:
  """Encode EXL3 bitrate K (e.g. 3.0 -> 1006, 3.5 -> 1007, 4.0 -> 1008) as an int qtype >= 1000."""
  return EXL3_QTYPE_BASE + k_to_k2(K)


def is_exl3_qtype(qtype: int | None) -> bool:
  return qtype is not None and int(qtype) >= EXL3_QTYPE_BASE


def exl3_k_from_qtype(qtype: int) -> float:
  assert is_exl3_qtype(qtype), f"not an EXL3 qtype: {qtype}"
  return (int(qtype) - EXL3_QTYPE_BASE) / 2.0


def exl3_slot_bytes_for_qtype(qtype: int, out_f: int, in_f: int) -> int:
  return exl3_moe_slot_bytes(exl3_k_from_qtype(qtype), in_f, out_f)


def is_rdna3_hip_device(dev: str | tuple[str, ...] | None) -> bool:
  """Return True for live RDNA3/RDNA4 `AMD:*` and `DEV=NULL:HIP:gfx11*/gfx12*` targets."""
  if not isinstance(dev, str):
    return False
  try:
    tgt = str(Device.target_for(Device.canonicalize(dev))).lower()
    return ("gfx11" in tgt) or ("gfx12" in tgt) or ("(11," in tgt) or ("(12," in tgt)
  except Exception:
    try:
      tgt = str(Device[Device.canonicalize(dev)].renderer.target).lower()
      return ("gfx11" in tgt) or ("gfx12" in tgt) or ("(11," in tgt) or ("(12," in tgt)
    except Exception:
      return False


# ---------------------------------------------------------------------------
# 1. GPU `K=6` `embed_tokens` Kernel (`mul1` + `WHT_256` + `signs`, 0 MiB VRAM!)
# ---------------------------------------------------------------------------
@functools.cache
def _gen_exl3_embed_k6_256(
  n_tok: int,
  vocab_size: int,
  groups: int = 8,
  group_dim: int = 256,
  k_bits: int = 6,
  out_fp16: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Zero-VRAM RDNA3 Wave32 HIP kernel for `embed_tokens.trellis` (`K=6`, `dim=256`, `mul1` + `WHT_256` + `signs`).

  Grid = (groups, n_tok, 1), Block = (32, 1, 1):
    - 1 Wave32 per 256-dim ring (8 elements/lane), 192 B LDS for coalesced 96-u16 ring staging.
    - Bit-exact `0-ULP` match with `exl3_safetensors.Exl3TokenEmbedTable.decode_token` & `qwen4-rs/src/exl3.rs`.
  """
  assert group_dim == 256 and k_bits == 6 and n_tok >= 1 and groups >= 1
  n_payload_words = (group_dim * k_bits) // 16  # 96
  ring_words = 1 + n_payload_words              # 97
  row_words = groups * ring_words               # 776 for groups=8
  hidden_size = groups * group_dim              # 2048 for groups=8
  out_t = "half" if out_fp16 else "float"
  kname = f"rdna3_exl3_embed_k{k_bits}_g{groups}_t{n_tok}_{'f16' if out_fp16 else 'f32'}"

  if out_fp16:
    st_code = f"""
  h2_t* dst = (h2_t*)(out + (size_t)tok_i * {hidden_size}u + g * 256 + base_i);
  dst[0] = pack_f2_h2(v[0], v[1]);
  dst[1] = pack_f2_h2(v[2], v[3]);
  dst[2] = pack_f2_h2(v[4], v[5]);
  dst[3] = pack_f2_h2(v[6], v[7]);"""
  else:
    st_code = f"""
  float* dst = out + (size_t)tok_i * {hidden_size}u + g * 256 + base_i;
  #pragma unroll
  for (int k = 0; k < 8; k++) dst[k] = v[k];"""

  src = _HIP_EXL3_COMMON + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    {out_t}* __restrict__ out,
    const int* __restrict__ tokens,
    const unsigned short* __restrict__ trellis,
    const half* __restrict__ signs) {{
  SHARED_MEM unsigned short ring_w[{n_payload_words}];
  int g     = (int)__ockl_get_group_id(0);
  int tok_i = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);

  int tid = WAVE_UNIFORM(tokens[tok_i]);
  if (tid < 0) tid = 0;
  if (tid >= {vocab_size}) tid = {vocab_size - 1};

  const unsigned short* ring = trellis + (size_t)tid * {row_words}u + (size_t)g * {ring_words}u;
  float scale = (float)__builtin_bit_cast(half, (unsigned short)WAVE_UNIFORM((unsigned int)ring[0]));
  ring_w[lane]      = ring[1 + lane];
  ring_w[lane + 32] = ring[1 + lane + 32];
  ring_w[lane + 64] = ring[1 + lane + 64];
  __builtin_amdgcn_wave_barrier();

  // Unpack 10 consecutive 6-bit symbols covering [base_i - 2 .. base_i + 7] mod 256
  int base_i = lane * 8;
  unsigned int sym[10];
  #pragma unroll
  for (int k = 0; k < 10; k++) {{
    int idx = (base_i + k - 2) & 255;
    int bit = idx * 6;
    int w0 = bit >> 4;
    int w1 = (w0 + 1 == {n_payload_words}) ? 0 : (w0 + 1);
    unsigned int win = (unsigned int)ring_w[w0] | (((unsigned int)ring_w[w1]) << 16u);
    sym[k] = (win >> (bit & 15)) & 63u;
  }}

  float v[8];
  #pragma unroll
  for (int p = 0; p < 4; p++) {{
    int k0 = 2 * p;
    int k1 = k0 + 1;
    unsigned int st0 = (sym[k0 + 2] | (sym[k0 + 1] << 6u) | (sym[k0] << 12u)) & 0xFFFFu;
    unsigned int st1 = (sym[k1 + 2] | (sym[k1 + 1] << 6u) | (sym[k1] << 12u)) & 0xFFFFu;
    h2_t hp = exl3_mul1_pair(st0, st1);
    half2_v hv = __builtin_bit_cast(half2_v, hp);
    v[k0] = (float)hv[0] * scale;
    v[k1] = (float)hv[1] * scale;
  }}

  // Local 8-point WHT (strides 1, 2, 4) in registers
  {{
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
    v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
  }}

  // Wave32 XOR stages (strides 8, 16, 32, 64, 128) in registers (ZERO LDS!)
  #define EMB_HAD_STAGE(FN, BIT) do {{ \
    unsigned int neg = (lane & (BIT)) ? 0x80000000u : 0u; \
    for (int k = 0; k < 8; k++) {{ \
      float p = FN(v[k]); \
      v[k] = __builtin_bit_cast(float, __builtin_bit_cast(unsigned int, v[k]) ^ neg) + p; \
    }} \
  }} while (0)

  EMB_HAD_STAGE(shfl_xor1, 1);
  EMB_HAD_STAGE(shfl_xor2, 2);
  EMB_HAD_STAGE(shfl_xor4, 4);
  EMB_HAD_STAGE(shfl_xor8, 8);
  EMB_HAD_STAGE(shfl_xor16, 16);
  #undef EMB_HAD_STAGE

  const half* sp = signs + g * 256 + base_i;
  #pragma unroll
  for (int k = 0; k < 8; k++) {{
    v[k] = (v[k] * 0.0625f) * (float)sp[k];
  }}
  {st_code}
}}
"""
  return src, (groups, n_tok, 1), (32, 1, 1), kname


def exl3_embed_lookup(
  tokens: Tensor,
  trellis: Tensor,
  signs: Tensor,
  vocab_size: int,
  groups: int = 8,
  group_dim: int = 256,
  k_bits: int = 6,
  *,
  out_device: str | None = None,
  out_fp16: bool = False,
) -> Tensor:
  """GPU-accelerated EXL3 `embed_tokens` lookup (handles both concrete and symbolic `T`)."""
  dev = out_device or str(trellis.device)
  orig_shape = tokens.shape
  is_sym = any(not isinstance(s, int) for s in orig_shape)
  if is_sym:
    assert tokens.ndim == 2 and int(orig_shape[0]) == 1, f"expected (1, T_sym), got {orig_shape}"
    T_real = orig_shape[1]
    T_max = int(tokens.max_shape[1])
    tok_p = tokens.pad_to((1, T_max), value=0)
    n_tok = T_max
  else:
    T_real = None
    n_tok = 1
    for s in orig_shape:
      n_tok *= int(s)
    tok_p = tokens

  tok_i32 = (tok_p if tok_p.dtype == dtypes.int32 else tok_p.cast(dtypes.int32)).reshape(n_tok)
  if str(tok_i32.device) != dev:
    tok_i32 = tok_i32.to(dev)
  tok_i32 = tok_i32.contiguous()

  src, gs, ls, kn = _gen_exl3_embed_k6_256(n_tok, vocab_size, groups, group_dim, k_bits, out_fp16=out_fp16)
  out_dt = dtypes.float16 if out_fp16 else dtypes.float32
  out = _launch_hip((n_tok, groups * group_dim), out_dt, dev, kn, src, gs, ls, tok_i32, trellis, signs)
  if is_sym:
    return out.reshape(1, n_tok, groups * group_dim)[:, :T_real, :]
  return out.reshape(*orig_shape, groups * group_dim)


class Exl3TokenEmbedding:
  """Drop-in replacement for `model.token_embd` backed by EXL3 `K=6` trellis on `AMD:0:host` (0 MiB VRAM!)."""

  def __init__(
    self,
    trellis: Tensor,
    signs: Tensor,
    vocab_size: int,
    groups: int = 8,
    group_dim: int = 256,
    k_bits: int = 6,
    out_device: str = "AMD:0",
    cpu_table: Exl3TokenEmbedTable | None = None,
  ):
    self.trellis = trellis
    self.signs = signs
    self.weight = trellis  # Keeps `.token_embd.weight.device` compatible everywhere!
    self.vocab_size = int(vocab_size)
    self.groups = int(groups)
    self.group_dim = int(group_dim)
    self.hidden_size = self.groups * self.group_dim
    self.k_bits = int(k_bits)
    self.out_device = out_device
    self.cpu_table = cpu_table

  def __call__(self, tokens: Tensor) -> Tensor:
    if is_rdna3_hip_device(self.out_device) and self.k_bits == 6 and self.group_dim == 256:
      return exl3_embed_lookup(
        tokens, self.trellis, self.signs, self.vocab_size,
        self.groups, self.group_dim, self.k_bits, out_device=self.out_device,
      )
    assert self.cpu_table is not None, "CPU fallback requires cpu_table"
    ids = tokens.to("CPU").cast(dtypes.int32).tolist()
    flat_ids: list[int] = []
    def _flatten(x: Any) -> None:
      if isinstance(x, list):
        for v in x:
          _flatten(v)
      else:
        flat_ids.append(int(x))
    _flatten(ids)
    vals: list[float] = []
    for tid in flat_ids:
      vals.extend(self.cpu_table.decode_token(tid))
    t = Tensor(vals, dtype=dtypes.float32, device=self.out_device).reshape(*tokens.shape, self.hidden_size)
    return t


# ---------------------------------------------------------------------------
# 2. `Exl3Linear` & `Exl3SliceLinear` (Dense Decode + WMMA Prefill)
# ---------------------------------------------------------------------------
class Exl3Linear:
  """Drop-in `Linear` replacement for EXL3 `(trellis, suh, svh, K)` dense matrices on RDNA3."""

  def __init__(
    self,
    trellis: Tensor,
    suh: Tensor,
    svh: Tensor,
    K: float,
    out_features: int,
    in_features: int,
    *,
    name: str = "",
    nt: bool = False,
    out_fp16: bool = False,
  ):
    self.trellis = trellis
    self.suh = suh
    self.svh = svh
    self.weight = trellis  # Compatible with `.weight.device` checks without allocating an F16 weight!
    self.K = float(K)
    self.out_features = int(out_features)
    self.in_features = int(in_features)
    self.name = name
    self.nt = bool(nt)
    self.out_fp16 = bool(out_fp16)
    # Standard Linear sentinel attributes (keeps GGUF helpers cleanly no-op)
    self.bias = None
    self.groups = 1
    self.ggml_type = None
    self.packed = None
    self.shard_axis = None
    self.scale = None

  def __call__(self, x: Tensor) -> Tensor:
    in_f = self.in_features
    out_f = self.out_features
    orig_shape = x.shape
    assert int(orig_shape[-1]) == in_f, f"{self.name}: expected in_features={in_f}, got {orig_shape}"
    lead = orig_shape[:-1]
    is_sym = any(not isinstance(s, int) for s in lead)

    if is_sym:
      assert len(lead) == 2 and int(lead[0]) == 1, f"{self.name}: unsupported symbolic shape {orig_shape}"
      T_real = lead[1]
      T_max = int(x.max_shape[1])
      T_pad = ((T_max + 31) // 32) * 32
      x_p = None
      try:
        from hcq_lab.amd_fused_microkernels import unwrap_padded_tok_buf as _uwp_exl3
        _uw = _uwp_exl3(x, T_max, in_f)
        if _uw is not None and _uw[1] == in_f:
          x_p = Tensor(_uw[0]).reshape(1, T_max, in_f)
      except ImportError:
        pass
      if x_p is None:
        x_p = x.pad_to((1, T_max, in_f))
      if T_pad > T_max:
        x_p = x_p.pad(((0, 0), (0, T_pad - T_max), (0, 0)))
      y = exl3_dense_prefill_wmma(
        x_p, self.trellis, self.suh, self.svh, self.K, out_f, in_f,
        out_fp16=self.out_fp16, nt=self.nt, n_tok_sym=T_real,
      )
      return y[:, :T_real, :]

    n_tok = 1
    for s in lead:
      n_tok *= int(s)

    x_3d = x.reshape(1, n_tok, in_f)
    if n_tok in (1, 4, 6, 8):
      y = exl3_dense_decode(
        x_3d, self.trellis, self.suh, self.svh, self.K, out_f, in_f, out_fp16=self.out_fp16, nt=self.nt,
      )
    elif 1 < n_tok < 8:
      t_pad = 4 if n_tok <= 3 else (6 if n_tok == 5 else 8)
      x_pad = x_3d.pad(((0, 0), (0, t_pad - n_tok), (0, 0)))
      y = exl3_dense_decode(
        x_pad, self.trellis, self.suh, self.svh, self.K, out_f, in_f, out_fp16=self.out_fp16, nt=self.nt,
      )[:, :n_tok, :]
    else:
      t_pad = ((n_tok + 31) // 32) * 32
      x_pad = x_3d if t_pad == n_tok else x_3d.pad(((0, 0), (0, t_pad - n_tok), (0, 0)))
      y = exl3_dense_prefill_wmma(
        x_pad, self.trellis, self.suh, self.svh, self.K, out_f, in_f,
        out_fp16=self.out_fp16, nt=self.nt, n_tok_sym=(n_tok if t_pad != n_tok else None),
      )
      if t_pad != n_tok:
        y = y[:, :n_tok, :]
    return y.reshape(*lead, out_f)


class Exl3SliceLinear:
  """Fallback single-slice view over a fused `Exl3Linear` (e.g. `indexer_qk` -> `attn_q_b` [0:512] / `attn_k` [512:640])."""

  def __init__(self, parent: Exl3Linear, start: int, end: int):
    self._parent = parent
    self._start = int(start)
    self._end = int(end)
    self.in_features = parent.in_features
    self.out_features = self._end - self._start
    self.weight = parent.trellis
    self.bias = None
    self.groups = 1
    self.ggml_type = None
    self.packed = None
    self.shard_axis = None

  def __call__(self, x: Tensor) -> Tensor:
    return self._parent(x)[..., self._start : self._end].contiguous()


# ---------------------------------------------------------------------------
# 3. Grouped EXL3 MoE WMMA Prefill Layer (16 tokens/tile, locked slot ABI)
# ---------------------------------------------------------------------------
@functools.cache
def _gen_exl3_zero_f32(n_floats: int) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Dependency-tracked f32 zeroing kernel (takes unused `_dep` so TinyGrad never hoists across layers!)."""
  assert n_floats % 4 == 0
  n_vec4 = n_floats // 4
  n_wg = (n_vec4 + 255) // 256
  kname = f"rdna3_exl3_zero_f32_n{n_floats}"
  src = _HIP_EXL3_COMMON + f"""
typedef float f4_z_t __attribute__((ext_vector_type(4)));
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    float* __restrict__ dst,
    const int* __restrict__ _dep) {{
  (void)_dep;
  int idx = (int)__ockl_get_group_id(0) * 256 + (int)__ockl_get_local_id(0);
  if (idx < {n_vec4}) {{
    f4_z_t z = {{0.0f, 0.0f, 0.0f, 0.0f}};
    *((f4_z_t*)(dst + (size_t)idx * 4ull)) = z;
  }}
}}
"""
  return src, (n_wg, 1, 1), (256, 1, 1), kname


@functools.cache
def _gen_exl3_moe_reduce_slots(
  x_rows: int, slots: int = 8, out_features: int = 2048, out_fp16: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Deterministic coalesced slot reduction `[x_rows, slots, out_features] f32 -> [x_rows, out_features] f32|f16`.
  Masks `sel_flat[tok * slots + s] >= 0` so unrouted/padded slots contribute 0 without needing an `out_zero` pass."""
  assert out_features % 256 == 0
  n_wg_x = out_features // 256
  dt_tag = "f16" if out_fp16 else "f32"
  dst_t = "half" if out_fp16 else "float"
  store_stmt = (
    "half4 o4 = {(half)acc[0], (half)acc[1], (half)acc[2], (half)acc[3]};\n"
    f"  *((half4*)(dst + (size_t)tok * {out_features}u + col)) = o4;"
    if out_fp16
    else f"*((float4*)(dst + (size_t)tok * {out_features}u + col)) = acc;"
  )
  kname = f"rdna3_exl3_moe_reduce_r{x_rows}_s{slots}_o{out_features}_{dt_tag}"
  src = _HIP_EXL3_COMMON + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 64))) {kname}(
    {dst_t}* __restrict__ dst,
    const float* __restrict__ slot_out,
    const int* __restrict__ sel_flat) {{
  int col = ((int)__ockl_get_group_id(0) * 64 + (int)__ockl_get_local_id(0)) * 4;
  int tok = (int)__ockl_get_group_id(1);
  if (tok >= {x_rows}) return;
  float4 acc = {{0.0f, 0.0f, 0.0f, 0.0f}};
  const int* srow = sel_flat + (size_t)tok * {slots}u;
  const float* base = slot_out + (size_t)tok * {(slots * out_features)}u + col;
  #pragma unroll
  for (int s = 0; s < {slots}; s++) {{
    if (srow[s] >= 0) {{
      acc += *((const float4*)(base + (size_t)s * {out_features}u));
    }}
  }}
  {store_stmt}
}}
"""
  return src, (n_wg_x, x_rows, 1), (64, 1, 1), kname


def exl3_moe_prefill_wmma_layer(
  x: Tensor,
  wg_bank: Tensor,
  wu_bank: Tensor,
  wd_bank: Tensor,
  sel_local: Tensor,
  slot_map: Tensor,
  probs: Tensor,
  K: int | float,
  n_slots: int,
  num_experts: int,
  *,
  dev_is_apu: bool = False,
  m_tile: int = 32,
  out_fp16: bool = False,
) -> Tensor:
  """Full fused RDNA3 EXL3 MoE WMMA 16x16x16 prefill layer using locked `[trellis | suh | svh]` banks:
    1) `rdna3_moe_route_v2(m_tile=32)` (shared across GU + DN! `max_tiles = tokens_total // 32 + num_experts`)
    2) `_gen_exl3_moe_gu_wmma(..., m_tile=32)` -> `act_fp16` `[B*Tm*slots, 512]`
    3) `_gen_exl3_zero_f32` (dep on `mo` so zeroing stays in-layer!) -> `out_f32` `[B*Tm, 2048]`
    4) `_gen_exl3_moe_dn_wmma(..., m_tile=32)` (atomicAdd into `out_f32`, optional `.half()` for `AMD:1` FP16 IO)
  """
  import rdna3_moe_kernels as _rk

  dev = wg_bank.device
  assert isinstance(dev, str)
  T = sel_local.shape[1]
  is_sym = not isinstance(T, int)
  sel_p = sel_local.pad_to(sel_local.max_shape, value=-1) if is_sym else sel_local
  probs_p = probs.pad_to(probs.max_shape, value=0.0) if is_sym else probs

  B, Tm, slots = (int(s) for s in sel_p.shape[-3:])
  if is_sym:
    x_p = None
    try:
      from hcq_lab.amd_fused_microkernels import unwrap_padded_tok_buf as _uwp_moe
      _uw = _uwp_moe(x, B * Tm, 2048)
      if _uw is not None and _uw[1] == 2048:
        x_p = Tensor(_uw[0]).reshape(B * Tm, 2048)
    except ImportError:
      pass
    if x_p is None:
      x_p = x.pad_to(x.max_shape)
  else:
    x_p = x

  tokens_total = B * Tm * slots
  x_rows = B * Tm
  slot_bound = max(int(n_slots), 8192)
  in_fp16 = (x_p.dtype == dtypes.float16)

  sel_flat = (sel_p if sel_p.dtype == dtypes.int32 else sel_p.cast(dtypes.int32)).reshape(tokens_total).contiguous()
  probs_flat = (probs_p if probs_p.dtype == dtypes.float32 else probs_p.float()).reshape(tokens_total).contiguous()
  x_flat = x_p.reshape(x_rows, 2048).contiguous()

  rdna4 = is_rdna4_device(dev)
  eff_m_tile = 64 if (m_tile == 32 and Tm >= 1024 and os.environ.get("RDNA3_EXL3_MOE_M64", "1") != "0") else m_tile
  ss, tbs, ts, tc, mo, max_tiles = _rk.rdna3_moe_route_v2(
    sel_flat, slot_map, tokens_total, num_experts, slot_bound, m_tile=eff_m_tile,
  )
  gu_src, gu_gs, gu_ls, gu_kn = _gen_exl3_moe_gu_wmma(
    K, slot_bound, max_tiles, in_fp16=in_fp16, nt=dev_is_apu, m_tile=eff_m_tile, rdna4=rdna4,
  )
  act_fp16 = _launch_hip(
    (tokens_total, 512), dtypes.float16, dev, gu_kn, gu_src, gu_gs, gu_ls,
    wg_bank, wu_bank, x_flat, ss, tbs, ts, tc, mo,
  )
  ordered = (
    (rdna4 and os.environ.get("RDNA4_EXL3_MOE_ORDERED", "1") != "0")
    or (os.environ.get("RDNA3_EXL3_MOE_ORDERED", "0") == "1")
  )
  if ordered:
    dn_src, dn_gs, dn_ls, dn_kn = _gen_exl3_moe_dn_wmma(
      K, slot_bound, max_tiles, nt=dev_is_apu, m_tile=eff_m_tile, rdna4=rdna4, ordered=True,
    )
    slot_out = _launch_hip(
      (tokens_total, 2048), dtypes.float32, dev, dn_kn, dn_src, dn_gs, dn_ls,
      wd_bank, act_fp16, probs_flat, ss, tbs, ts, tc, mo,
    )
    red_src, red_gs, red_ls, red_kn = _gen_exl3_moe_reduce_slots(
      x_rows, slots=slots, out_features=2048, out_fp16=out_fp16,
    )
    out = _launch_hip(
      (x_rows, 2048), dtypes.float16 if out_fp16 else dtypes.float32, dev, red_kn, red_src, red_gs, red_ls,
      slot_out, sel_flat,
    )
    ret = out.reshape(B, Tm, 2048)
    return ret[:, :T, :] if is_sym else ret

  z_src, z_gs, z_ls, z_kn = _gen_exl3_zero_f32(x_rows * 2048)
  out_zero = _launch_hip((x_rows, 2048), dtypes.float32, dev, z_kn, z_src, z_gs, z_ls, mo)
  dn_src, dn_gs, dn_ls, dn_kn = _gen_exl3_moe_dn_wmma(
    K, slot_bound, max_tiles, nt=dev_is_apu, m_tile=eff_m_tile, rdna4=rdna4,
  )
  out_f32 = _rk._launch_hip_inplace(
    out_zero, dev, dn_kn, dn_src, dn_gs, dn_ls,
    wd_bank, act_fp16, probs_flat, ss, tbs, ts, tc, mo,
  )
  ret = out_f32.reshape(B, Tm, 2048)
  if out_fp16:
    ret = ret.half()
  return ret[:, :T, :] if is_sym else ret


# ---------------------------------------------------------------------------
# 4. `Exl3ExpertFileSource` (3-Part `[trellis | suh | svh]` Expert Streamer)
# ---------------------------------------------------------------------------
from exclusive_moe_cache import ExpertFileSource, _pread_into_buffer


@dataclass(frozen=True)
class Exl3ExpertFileSource(ExpertFileSource):
  """File-backed EXL3 expert projection source packing `[trellis | suh | svh]` per expert."""
  expert_parts: tuple[tuple[tuple[str, int, int], tuple[str, int, int], tuple[str, int, int]], ...] = ()

  def filepaths(self) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for parts in self.expert_parts:
      for fp, _, _ in parts:
        if fp:
          seen[fp] = None
    return tuple(seen.keys())

  def read_expert_into(
    self,
    fds: dict[str, int],
    expert_id: int,
    dst_addr: int,
    dst_mv: memoryview,
    dst_off: int,
  ) -> None:
    cur = dst_off
    for fp, off, nb in self.expert_parts[expert_id]:
      _pread_into_buffer(fds[fp], dst_addr, dst_mv, cur, nb, off)
      cur += nb
    assert cur - dst_off == self.expert_bytes, f"EXL3 slot write mismatch: {cur - dst_off} != {self.expert_bytes}"


# ---------------------------------------------------------------------------
# 5. `Exl3NgramPLETable` (Drop-In `blk.1.ple.table` for `ngram_embedding.safetensors`)
# ---------------------------------------------------------------------------
class Exl3NgramPLETable:
  """Drop-in `PLELayer.table` backed by `Exl3NgramTable` (`K=8`, 128 shards, decoded to `float32`)."""

  def __init__(self, ngram_path: str | Path, *, cache_slots: int = 65536, workers: int = 8):
    self.ngram = Exl3NgramTable(ngram_path)
    self.path = Path(ngram_path)
    self.num_heads = self.ngram.num_heads
    self.head_dim = self.ngram.head_dim
    self.width = self.head_dim
    self.row_bytes = self.ngram.row_bytes  # 130 B on disk
    self.decoded_row_bytes = self.head_dim * 4  # 512 B decoded f32
    self._cache: dict[tuple[int, int], bytes] = {}
    self._max_cache = max(1024, int(cache_slots))
    self._pool = ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="exl3-ple") if workers > 1 else None
    self._hits = 0
    self._misses = 0
    self.rows: Tensor | None = None

  def _decode_row_f32_bytes(self, rid: int, head_idx: int) -> bytes:
    vals = self.ngram.decode_row(rid, head_idx=head_idx, f16_out=False)
    return struct.pack(f"<{self.head_dim}f", *vals)

  def write(self, start: int, ids: list[list[int]], slots: int) -> None:
    if not ids:
      return
    n_heads = len(ids[0])
    assert n_heads == self.num_heads
    if self.rows is None or int(self.rows.shape[0]) < slots:
      self.rows = Tensor.empty(slots, n_heads, self.head_dim, dtype=dtypes.float32, device="CPU").realize()
    out_mv = self.rows._buffer().as_memoryview(allow_zero_copy=True)
    rb = self.decoded_row_bytes
    base_off = start * n_heads * rb

    misses: list[tuple[int, int, int]] = []  # (flat_idx, rid, head)
    for ti, row_ids in enumerate(ids):
      for h, rid in enumerate(row_ids):
        flat_idx = ti * n_heads + h
        cached = self._cache.get((rid, h))
        if cached is not None:
          self._hits += 1
          off = base_off + flat_idx * rb
          out_mv[off : off + rb] = cached
        else:
          self._misses += 1
          misses.append((flat_idx, rid, h))

    if misses:
      if len(self._cache) + len(misses) > self._max_cache:
        self._cache.clear()
      if self._pool is not None and len(misses) >= 16:
        uniq_keys = list(dict.fromkeys((rid, h) for _, rid, h in misses))
        decoded = list(self._pool.map(lambda kv: self._decode_row_f32_bytes(kv[0], kv[1]), uniq_keys))
        dec_map = dict(zip(uniq_keys, decoded))
        for flat_idx, rid, h in misses:
          b = dec_map[(rid, h)]
          self._cache[(rid, h)] = b
          off = base_off + flat_idx * rb
          out_mv[off : off + rb] = b
      else:
        for flat_idx, rid, h in misses:
          b = self._decode_row_f32_bytes(rid, h)
          self._cache[(rid, h)] = b
          off = base_off + flat_idx * rb
          out_mv[off : off + rb] = b

  def read(self, start: int | UOp, n: int, device: str | tuple[str, ...] | None) -> Tensor:
    assert self.rows is not None, "Exl3NgramPLETable.write() must be called before read()"
    return self.rows[start : start + n].to(device)

  def prefetch(self, ids: list[list[int]]) -> None:
    pass

  def stats(self) -> dict[str, Any]:
    tot = self._hits + self._misses
    return {
      "hits": self._hits,
      "misses": self._misses,
      "prefetch_hits": 0,
      "hit_rate": self._hits / tot if tot > 0 else 0.0,
      "slots": len(self._cache),
      "cache_mib": (len(self._cache) * self.decoded_row_bytes) / 1048576.0,
      "workers": 1,
      "pread": True,
    }

  def exl3_ple_meta(self, layers: Sequence[int], eos_token_id: int) -> dict[str, Any]:
    return {
      "format": "exl3_ngram_trellis",
      "file": self.path.name,
      "path": str(self.path.resolve()),
      "key": self.ngram.key,
      "layers": [int(x) for x in layers],
      "num_heads": int(self.ngram.num_heads),
      "head_dim": int(self.ngram.head_dim),
      "k_bits": int(self.ngram.k_bits),
      "multipliers": [int(x) for x in self.ngram.layer_multipliers],
      "vocab_sizes": [int(x) for x in self.ngram.head_vocab_sizes],
      "head_offsets": [int(x) for x in self.ngram.head_offsets],
      "offset": 0,
      "pad": int(eos_token_id),
      "cut_at_pad": True,
      "row_bytes": int(self.ngram.row_bytes),
      "decoded_dtype": "f32",
      "decoded_row_bytes": int(self.decoded_row_bytes),
      "has_token_map": False,
    }

  def close(self) -> None:
    if self._pool is not None:
      self._pool.shutdown(wait=False)
      self._pool = None
    self.ngram.close()


# ---------------------------------------------------------------------------
# 6. Exact Fast Tensor Upload + `safetensors_binding` Registration Helpers
# ---------------------------------------------------------------------------
def _bytes_to_device_tensor(
  raw: bytes | memoryview,
  shape: tuple[int, ...],
  dtype: Any,
  device: str,
  *,
  host_pinned: bool = False,
) -> Tensor:
  """Upload raw bytes directly into ONE `nolru=True` Buffer on `device` (0 temporary copies, 0 allocator.cache bloat!)."""
  raw_mv = memoryview(raw).cast("B")
  nbytes = raw_mv.nbytes
  numel = 1
  for d in shape:
    numel *= int(d)
  assert numel * int(dtype.itemsize) == nbytes, f"size mismatch: {shape}*{dtype}={numel * dtype.itemsize} != {nbytes}"
  dev_s = str(device)
  dev_c = dev_s if dev_s.startswith("NULL") else Device.canonicalize(dev_s)
  if dev_c == "CPU":
    buf = Buffer("CPU", nbytes, options=BufferSpec(nolru=True), preallocate=True)
    buf.host.mv[:nbytes] = raw_mv
    return Tensor(UOp.from_buffer(buf, dtype)).reshape(*shape)
  if host_pinned and not dev_c.startswith("NULL"):
    try:
      buf = Buffer(dev_c, nbytes, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True)
    except BlockingIOError:
      buf = Buffer(dev_c, nbytes, options=BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True), preallocate=True)
    buf.host.mv[:nbytes] = raw_mv
    return Tensor(UOp.from_buffer(buf, dtype)).reshape(*shape)
  # Direct ReBAR VRAM (or NULL MMIO) write: ZERO staging Tensor, ZERO LRU cache leak!
  buf = Buffer(dev_c, nbytes, options=BufferSpec(host=False, cpu_access=True, nolru=True), preallocate=True)
  buf.host.mv[:nbytes] = raw_mv
  return Tensor(UOp.from_buffer(buf, dtype)).reshape(*shape)


def _bf16_bytes_to_f32_bytes(raw: bytes | memoryview, *, add_one: bool = False, neg_exp: bool = False) -> bytes:
  n = len(raw) // 2
  u16 = struct.unpack(f"<{n}H", raw)
  if neg_exp:
    vals = [-math.exp(bf16_bits_to_f32(b)) for b in u16]
  elif add_one:
    vals = [bf16_bits_to_f32(b) + 1.0 for b in u16]
  else:
    vals = [bf16_bits_to_f32(b) for b in u16]
  return struct.pack(f"<{n}f", *vals)


def _f16_bytes_to_f32_bytes(raw: bytes | memoryview, *, add_one: bool = False) -> bytes:
  n = len(raw) // 2
  vals = struct.unpack(f"<{n}e", raw)
  if add_one:
    vals = tuple(v + 1.0 for v in vals)
  return struct.pack(f"<{n}f", *vals)


def _load_q8_0_linear(
  q8_bytes: bytes,
  out_features: int,
  in_features: int,
  device: str,
  *,
  orig_out_features: int | None = None,
) -> tuple[Linear, Tensor]:
  """Create a `Linear` (or `_PaddedOutLinear` if `orig_out_features < out_features`) backed by GGML `Q8_0`."""
  from exclusive_moe_cache import _PaddedOutLinear

  packed = _bytes_to_device_tensor(q8_bytes, (len(q8_bytes),), dtypes.uint8, device)
  w_lazy = ggml_data_to_tensor(packed, out_features * in_features, GGML_TYPE_Q8_0).reshape(out_features, in_features)
  lin = Linear(in_features, out_features, bias=False)
  lin.ggml_type = GGML_TYPE_Q8_0
  lin.packed = packed
  lin.weight = w_lazy
  if orig_out_features is not None and orig_out_features < out_features:
    lin = _PaddedOutLinear(lin, orig_out_features, out_features, packed, w_lazy)
  return lin, packed


def _resolve_embed_device(embed_device: str | tuple[str, bool], vram_dev: str) -> tuple[str, bool]:
  if isinstance(embed_device, tuple):
    dev, is_host = embed_device
    return (vram_dev if dev.startswith("NULL") else Device.canonicalize(dev), bool(is_host))
  s = str(embed_device)
  if s.endswith(":host"):
    return (Device.canonicalize(s[:-5]), True)
  if s.endswith(":vram"):
    return (Device.canonicalize(s[:-5]), False)
  return (vram_dev if s.startswith("NULL") else Device.canonicalize(s), False)


def compute_exl3_auto_vram_budget_mb(
  max_context: int,
  *,
  kv_device: str = "AMD:0",
  ram_device: str = "AMD:1",
  chunk_size: int = 128,
  kv_q8: bool = True,
  dflash_vram_mb: float = 0.0,
  vram_total_mb: float | None = None,
) -> float:
  """Compute safe AMD:0 VRAM budget for Qwen4-35B-A3B EXL3 (`3.65bpw_h5_ng8`, ~1,926 MiB static dense+HC)."""
  from exclusive_moe_cache import detect_discrete_vram_mb, resolve_kv_device, resolve_kv_kp_vram

  vtot = detect_discrete_vram_mb() if vram_total_mb is None else float(vram_total_mb)
  # Dense EXL3 (1,489 MiB) + HC Q8_0 (347 MiB) + other dense F16/F32 (90 MiB) = 1,926 MiB
  static_mb = 1926.0 + float(dflash_vram_mb)
  kv_dev, kv_host, _ = resolve_kv_device(kv_device, max_context, ram_device)
  kp_vram = resolve_kv_kp_vram(kv_device, max_context)
  kv_offloaded = kv_host or (kv_dev.upper() != "AMD:0")
  if kv_offloaded:
    kv_mb = 0.0
    kp_mb = (10 * (max_context // 4) * 128 * 2 / 1048576.0) if (kp_vram and kv_dev.upper() == "AMD:0" and max_context > 2048) else 0.0
  else:
    kv_row_b = 272 if kv_q8 else 512
    kv_mb = 10 * 2 * 2 * max_context * kv_row_b / 1048576.0
    kp_mb = (10 * (max_context // 4) * 128 * 2 / 1048576.0) if max_context > 2048 else 0.0
  # 1x shared freqs_cis (rope_dim=64 -> 256 B/pos: 8.25 MiB @ 32K, 32.25 MiB @ 128K)
  freqs_mb = (max_context + max(int(chunk_size), 32)) * 64 * 4 / 1048576.0
  gdn_ple_mb = 42.1
  scratch_mb = 450.0 if max_context <= 8192 else (650.0 + max(0, chunk_size - 128) * 0.4)
  budget = vtot - (static_mb + kv_mb + kp_mb + freqs_mb + gdn_ple_mb + scratch_mb)
  return round(max(512.0, budget), 1)


# ---------------------------------------------------------------------------
# 7. Main EXL3 Model Loader (`load_exclusive_exl3_model`)
# ---------------------------------------------------------------------------
def load_exclusive_exl3_model(
  model_dir: str | Path,
  max_context: int = 4096,
  config: Any | None = None,
  embed_device: str | tuple[str, bool] = ("AMD:0", True),
  hot_profile_path: str | Path | None = None,
  *,
  verbose: bool = True,
) -> tuple[Transformer, dict[str, Any], Any, list[Exl3NgramPLETable]]:
  """Load a Qwen4-35B-A3B EXL3 directory (`turboderp/Qwen4-35B-A3B-exl3`) into `Transformer` + `ExclusiveMoECache`.

  Returns `(model, meta_kv, cache, ple_tables)`.
  Registers `model._exl3_st_bindings` (`[(tensor, binding_dict), ...]`), `model._exl3_dir`,
  and `model._exl3_ple_meta` for zero-Python `export_live_qwen4_aot.py` export.
  """
  from exclusive_moe_cache import ExclusiveCacheConfig, ExclusiveMoECache

  t0 = time.perf_counter()
  mdir = Path(model_dir).resolve()
  cfg = config if config is not None else ExclusiveCacheConfig()
  if hot_profile_path is not None:
    cfg.hot_profile_path = hot_profile_path

  vram_dev = cfg.vram_device if str(cfg.vram_device).startswith("NULL") else Device.canonicalize(cfg.vram_device)
  emb_dev, emb_host = _resolve_embed_device(embed_device, vram_dev)
  if vram_dev.startswith("NULL"):
    emb_dev, emb_host = vram_dev, False

  store = Exl3SafetensorsStore(mdir, include_ngram=False)
  spec: Qwen4Exl3ModelSpec = map_qwen4_exl3_tensors(store)
  assert len(spec.unmapped_keys) == 0, f"EXL3 model has {len(spec.unmapped_keys)} unmapped keys: {spec.unmapped_keys[:10]}"
  assert spec.lm_head is not None and spec.output_hc is not None
  assert spec.embed_trellis is not None and spec.embed_signs is not None

  tc = store.config.get("text_config", store.config)
  n_layers = len(spec.layers)
  dim = int(tc.get("hidden_size", 2048))
  hidden_dim = int(tc.get("moe_intermediate_size", 512))
  shexp_dim = int(tc.get("shared_expert_intermediate_size", 512))
  n_heads = int(tc.get("num_attention_heads", 16))
  n_kv_heads = int(tc.get("num_key_value_heads", 2))
  head_dim = int(tc.get("head_dim", 256))
  norm_eps = float(tc.get("rms_norm_eps", 1e-6))
  vocab_size = int(tc.get("vocab_size", spec.lm_head.out_features))
  n_experts = int(tc.get("num_experts", spec.n_experts))
  k_active = int(tc.get("num_experts_per_tok", 8))
  eos_token_id = int(tc.get("eos_token_id", 248044))

  rope_params = tc.get("rope_parameters", {})
  rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 10000000.0)))
  partial_rotary = float(rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
  rope_dim = int(round(head_dim * partial_rotary))

  layer_ids = sorted(spec.layers.keys())
  assert layer_ids == list(range(n_layers)), f"expected contiguous layer_ids 0..{n_layers-1}, got {layer_ids}"
  ssm_layers = tuple(spec.layers[i].layer_type == "linear_attention" for i in range(n_layers))

  ssm_cfg = SSMConfig(
    conv_kernel=int(tc.get("linear_conv_kernel_dim", 4)),
    state_size=int(tc.get("linear_key_head_dim", 128)),
    group_count=int(tc.get("linear_num_key_heads", 16)),
    time_step_rank=int(tc.get("linear_num_value_heads", 32)),
    inner_size=int(tc.get("linear_num_value_heads", 32)) * int(tc.get("linear_value_head_dim", 128)),
    silu_gate=(str(tc.get("output_gate_type", "sigmoid")).lower() == "silu"),
    gdn_repeat_interleave=True,  # Native HF/EXL3 (16, 2) V-head ordering -> zero trellis permutation!
  )
  hc_cfg = HCConfig(
    count=int(tc.get("hc_count", 4)),
    sinkhorn_iters=0,
    eps=0.0,
    low_rank=int(tc.get("hc_lowrank", 256)),
    head=False,
    pre_delayed=False,
  )
  idx_cfg = IndexerConfig(
    n_heads=int(tc.get("indexer_n_heads", 4)),
    head_dim=int(tc.get("indexer_head_dim", 128)),
    top_k=int(tc.get("indexer_budget", 2048)),
    kpool=int(tc.get("indexer_compress_ratio", 4)),
    norm_eps=norm_eps,
    rope_dim=rope_dim,
    rope_interleave=False,
    qsa=True,
  )

  # Optional PLE (blk.1)
  ple_layers = tuple(i for i in range(n_layers) if "ple_key" in spec.layers[i].dense_tensors)
  ple_cfg: PLEConfig | None = None
  ple_tables: list[Exl3NgramPLETable] = []
  ple_meta: dict[str, Any] | None = None
  if ple_layers and spec.ngram_path is not None:
    ng_tbl = Exl3NgramPLETable(spec.ngram_path)
    ple_tables.append(ng_tbl)
    ple_cfg = PLEConfig(
      layers=ple_layers,
      head_dim=ng_tbl.head_dim,
      multipliers=tuple(ng_tbl.ngram.layer_multipliers),
      vocab_sizes=tuple(ng_tbl.ngram.head_vocab_sizes),
      pad=eos_token_id,
      conv_kernel=int(tc.get("ple_conv_kernel_size", 4)),
      token_map=(),
      cut_at_pad=True,
    )
    ple_meta = ng_tbl.exl3_ple_meta(ple_layers, eos_token_id)

  tcfg = TransformerConfig(
    num_blocks=n_layers,
    dim=dim,
    hidden_dim=hidden_dim,
    n_heads=n_heads,
    n_kv_heads=n_kv_heads,
    norm_eps=norm_eps,
    vocab_size=vocab_size,
    head_dim=head_dim,
    rope_theta=rope_theta,
    rope_dim=rope_dim,
    v_head_dim=head_dim,
    max_context=max_context,
    qk_norm=head_dim,
    num_experts=n_experts,
    num_experts_per_tok=k_active,
    norm_topk_prob=True,
    expert_gating_func=ExpertGating.SOFTMAX,
    shared_expert_dim=shexp_dim,
    shared_expert_gate=True,
    routed_scaling_factor=1.0,
    attn_output_gate=True,
    ssm=ssm_cfg,
    ssm_layers=ssm_layers,
    rope_interleave=False,
    hc=hc_cfg,
    indexer=idx_cfg,
    ple=ple_cfg,
    padded_vocab_size=vocab_size,
    # HC down+inject packed into Q8_0 [272, 8192]; ssm_beta_alpha fused into F16 [64, 2048]!
    fused=frozenset({"down_inject", "ssm_beta_alpha"}),
  )

  model = Transformer(tcfg)
  st_bindings: list[tuple[Tensor, dict[str, Any]]] = []

  def _bind(t: Tensor, tensors: list[str], transform: str = "none", **extra: Any) -> Tensor:
    meta: dict[str, Any] = {
      "tensors": list(tensors),
      "byte_offset": 0,
      "nbytes": int(t.nbytes()),
      "transform": transform,
    }
    meta.update(extra)
    st_bindings.append((t, meta))
    return t

  def _load_exl3_lin(lspec: Exl3LinearSpec, *, out_fp16: bool = False) -> Exl3Linear:
    tr_raw = store.get_view(lspec.trellis.name)
    suh_raw = store.get_view(lspec.suh.name)
    svh_raw = store.get_view(lspec.svh.name)
    tr_t = _bind(
      _bytes_to_device_tensor(tr_raw, (len(tr_raw) // 4,), dtypes.uint32, vram_dev),
      [lspec.trellis.name], "none",
    )
    suh_t = _bind(
      _bytes_to_device_tensor(suh_raw, (lspec.in_features,), dtypes.float16, vram_dev),
      [lspec.suh.name], "none",
    )
    svh_t = _bind(
      _bytes_to_device_tensor(svh_raw, (lspec.out_features,), dtypes.float16, vram_dev),
      [lspec.svh.name], "none",
    )
    return Exl3Linear(
      tr_t, suh_t, svh_t, lspec.bpw, lspec.out_features, lspec.in_features,
      name=lspec.internal_name, out_fp16=out_fp16,
    )

  def _load_norm_f32(entry_name: str, shape: tuple[int, ...], *, add_one: bool) -> Tensor:
    e = store.get_entry(entry_name)
    mv = store.get_view(entry_name)
    if e.dtype == "F16":
      raw_f32 = _f16_bytes_to_f32_bytes(mv, add_one=add_one)
      xform = "f16_to_f32_add1" if add_one else "f16_to_f32"
    elif e.dtype == "BF16":
      raw_f32 = _bf16_bytes_to_f32_bytes(mv, add_one=add_one)
      xform = "bf16_to_f32_add1" if add_one else "bf16_to_f32"
    else:
      raw_f32 = bytes(mv)
      xform = "none"
    return _bind(_bytes_to_device_tensor(raw_f32, shape, dtypes.float32, vram_dev), [entry_name], xform)

  def _load_hc_site(hc_mod: Any, hspec: HcSiteSpec, *, with_inject: bool) -> None:
    hc_mod.norm.weight = _load_norm_f32(hspec.hc_norm.name, (hc_cfg.count * dim,), add_one=True)
    if with_inject:
      assert hspec.inject is not None
      orig_out = hc_cfg.low_rank + hc_cfg.count  # 260
      pad_rows = ((orig_out + 15) // 16) * 16    # 272
      q8_di = pack_hc_down_inject_q8_0(
        store.get_view(hspec.down.name), store.get_view(hspec.inject.name),
        in_features=hc_cfg.count * dim, low_rank=hc_cfg.low_rank, hc_count=hc_cfg.count, pad_rows=pad_rows,
      )
      lin_di, packed_di = _load_q8_0_linear(q8_di, pad_rows, hc_cfg.count * dim, vram_dev, orig_out_features=orig_out)
      hc_mod.down_inject = lin_di
      _bind(packed_di, [hspec.down.name, hspec.inject.name], "f16_to_q8_0", pad_rows=pad_rows)
    else:
      q8_d = pack_f16_to_q8_0(store.get_view(hspec.down.name), hc_cfg.low_rank, hc_cfg.count * dim)
      lin_d, packed_d = _load_q8_0_linear(q8_d, hc_cfg.low_rank, hc_cfg.count * dim, vram_dev)
      hc_mod.down = lin_d
      _bind(packed_d, [hspec.down.name], "f16_to_q8_0")
    q8_u = pack_hc_up_q8_0(store.get_view(hspec.up.name), out_features=hc_cfg.count * dim, low_rank=hc_cfg.low_rank)
    lin_u, packed_u = _load_q8_0_linear(q8_u, hc_cfg.count * dim, hc_cfg.low_rank, vram_dev)
    hc_mod.up = lin_u
    _bind(packed_u, [hspec.up.name], "f16_to_q8_0")

  # 1. Embed tokens (`AMD:0:host` GTT = 0 MiB VRAM!) + CPU reference table
  cpu_emb_tbl = Exl3TokenEmbedTable(store)
  emb_tr_mv = store.get_view(spec.embed_trellis.name)
  emb_sg_mv = store.get_view(spec.embed_signs.name)
  emb_tr_t = _bind(
    _bytes_to_device_tensor(emb_tr_mv, spec.embed_trellis.shape, dtypes.uint16, emb_dev, host_pinned=emb_host),
    [spec.embed_trellis.name], "none", host=emb_host,
  )
  emb_sg_t = _bind(
    _bytes_to_device_tensor(emb_sg_mv, spec.embed_signs.shape, dtypes.float16, vram_dev),
    [spec.embed_signs.name], "none",
  )
  model.token_embd = Exl3TokenEmbedding(
    emb_tr_t, emb_sg_t, cpu_emb_tbl.vocab_size,
    groups=cpu_emb_tbl.groups, group_dim=cpu_emb_tbl.group_dim, k_bits=cpu_emb_tbl.k_bits,
    out_device=vram_dev, cpu_table=cpu_emb_tbl,
  )

  # 2. Output HC + LM Head (`K=5`)
  _load_hc_site(model.output_hc, spec.output_hc, with_inject=False)
  model.output = _load_exl3_lin(spec.lm_head, out_fp16=False)

  # 3. Per-layer weights + EXL3 ExpertFileSources
  expert_sources: dict[int, dict[str, ExpertFileSource]] = {}
  for li in range(n_layers):
    blk = model.blk[li]
    lspec = spec.layers[li]
    assert lspec.hc_attn is not None and lspec.hc_ffn is not None
    _load_hc_site(blk.hc_attn, lspec.hc_attn, with_inject=True)
    _load_hc_site(blk.hc_ffn, lspec.hc_ffn, with_inject=True)

    # Attention / GDN
    if ssm_layers[li]:
      blk.attn_qkv = _load_exl3_lin(lspec.exl3_linears["ssm_qkv"])
      blk.attn_gate = _load_exl3_lin(lspec.exl3_linears["ssm_z"])
      blk.ssm_out = _load_exl3_lin(lspec.exl3_linears["ssm_out"])

      # Fused ssm_beta_alpha = concat([ssm_beta, ssm_alpha]) F16 (64, 2048)
      e_beta = lspec.dense_tensors["ssm_beta"]
      e_alpha = lspec.dense_tensors["ssm_alpha"]
      ba_bytes = bytes(store.get_view(e_beta.name)) + bytes(store.get_view(e_alpha.name))
      blk.ssm_beta_alpha.weight = _bind(
        _bytes_to_device_tensor(ba_bytes, (2 * ssm_cfg.time_step_rank, dim), dtypes.float16, vram_dev),
        [e_beta.name, e_alpha.name], "concat_f16",
      )

      e_conv = lspec.dense_tensors["ssm_conv1d"]
      conv_shape = (blk.conv_channels, ssm_cfg.conv_kernel)
      blk.ssm_conv1d["weight"] = _load_norm_f32(e_conv.name, conv_shape, add_one=False)

      e_dt = lspec.dense_tensors["ssm_dt_bias"]
      blk.ssm_dt["bias"] = _load_norm_f32(e_dt.name, (ssm_cfg.time_step_rank,), add_one=False)

      e_a = lspec.dense_tensors["ssm_a"]
      a_raw = _bf16_bytes_to_f32_bytes(store.get_view(e_a.name), neg_exp=True)
      blk.ssm_a = _bind(
        _bytes_to_device_tensor(a_raw, (ssm_cfg.time_step_rank,), dtypes.float32, vram_dev),
        [e_a.name], "neg_exp_bf16_to_f32",
      )

      e_sn = lspec.dense_tensors["ssm_norm"]
      blk.ssm_norm.weight = _load_norm_f32(e_sn.name, (ssm_cfg.state_size,), add_one=False)
    else:
      blk.attn_q = _load_exl3_lin(lspec.exl3_linears["attn_q"])
      blk.attn_k = _load_exl3_lin(lspec.exl3_linears["attn_k"])
      blk.attn_v = _load_exl3_lin(lspec.exl3_linears["attn_v"])
      blk.attn_output = _load_exl3_lin(lspec.exl3_linears["attn_output"])
      blk.attn_q_norm.weight = _load_norm_f32(lspec.dense_tensors["attn_q_norm"].name, (head_dim,), add_one=True)
      blk.attn_k_norm.weight = _load_norm_f32(lspec.dense_tensors["attn_k_norm"].name, (head_dim,), add_one=True)

      idx_qk_lin = _load_exl3_lin(lspec.exl3_linears["indexer_qk"])
      q_out = idx_cfg.n_heads * idx_cfg.head_dim  # 512
      k_out = idx_cfg.head_dim                    # 128
      blk.indexer.indexer_qk = idx_qk_lin
      blk.indexer.attn_q_b = Exl3SliceLinear(idx_qk_lin, 0, q_out)
      blk.indexer.attn_k = Exl3SliceLinear(idx_qk_lin, q_out, q_out + k_out)
      blk.indexer.q_norm.weight = _load_norm_f32(lspec.dense_tensors["indexer_q_norm"].name, (idx_cfg.head_dim,), add_one=True)
      blk.indexer.k_norm.weight = _load_norm_f32(lspec.dense_tensors["indexer_k_norm"].name, (idx_cfg.head_dim,), add_one=True)

    # PLE (layer 1)
    if li in ple_layers and hasattr(blk, "ple"):
      e_pk = lspec.dense_tensors["ple_key"]
      e_pv = lspec.dense_tensors["ple_value"]
      e_pc = lspec.dense_tensors["ple_conv1d"]
      blk.ple.key.weight = _bind(
        _bytes_to_device_tensor(store.get_view(e_pk.name), e_pk.shape, dtypes.float16, vram_dev),
        [e_pk.name], "none",
      )
      blk.ple.value.weight = _bind(
        _bytes_to_device_tensor(store.get_view(e_pv.name), e_pv.shape, dtypes.float16, vram_dev),
        [e_pv.name], "none",
      )
      blk.ple.conv1d["weight"] = _bind(
        _bytes_to_device_tensor(store.get_view(e_pc.name), (hc_cfg.count * dim, ple_cfg.conv_kernel), dtypes.float16, vram_dev),
        [e_pc.name], "none",
      )
      blk.ple.norm_key.weight = _load_norm_f32(lspec.dense_tensors["ple_norm_key"].name, (hc_cfg.count * dim,), add_one=True)
      blk.ple.norm_query.weight = _load_norm_f32(lspec.dense_tensors["ple_norm_query"].name, (hc_cfg.count * dim,), add_one=True)
      blk.ple.norm_conv.weight = _load_norm_f32(lspec.dense_tensors["ple_norm_conv"].name, (hc_cfg.count * dim,), add_one=True)
      blk.ple.table = ple_tables[0]

    # MoE Router + Shared Expert
    e_gate_inp = lspec.dense_tensors["ffn_gate_inp"]
    blk.ffn_gate_inp.weight = _bind(
      _bytes_to_device_tensor(store.get_view(e_gate_inp.name), (n_experts, dim), dtypes.float16, vram_dev),
      [e_gate_inp.name], "none",
    )
    e_shexp_g = lspec.dense_tensors["ffn_gate_inp_shexp"]
    blk.ffn_gate_inp_shexp["weight"] = _load_norm_f32(e_shexp_g.name, (dim,), add_one=False)
    blk.ffn_gate_shexp = _load_exl3_lin(lspec.exl3_linears["ffn_gate_shexp"])
    blk.ffn_up_shexp = _load_exl3_lin(lspec.exl3_linears["ffn_up_shexp"])
    blk.ffn_down_shexp = _load_exl3_lin(lspec.exl3_linears["ffn_down_shexp"])

    # Drop tinygrad's default FFNBlock expert placeholders (will be owned by ExclusiveMoECache!)
    for attr in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
      if hasattr(blk, attr):
        setattr(blk, attr, None)

    # Routed EXL3 ExpertFileSources (`gate`, `up`, `down`)
    layer_src: dict[str, ExpertFileSource] = {}
    for pname, in_f, out_f in (("gate", dim, hidden_dim), ("up", dim, hidden_dim), ("down", hidden_dim, dim)):
      bpw0 = lspec.experts[0][pname].bpw
      qt = exl3_qtype(bpw0)
      eb = exl3_moe_slot_bytes(bpw0, in_f, out_f)
      parts_list: list[tuple[tuple[str, int, int], tuple[str, int, int], tuple[str, int, int]]] = []
      for eid in range(n_experts):
        el = lspec.experts[eid][pname]
        assert abs(el.bpw - bpw0) < 1e-6, f"mixed expert bpw in layer {li} {pname}: {el.bpw} vs {bpw0}"
        p3 = (
          (str(el.trellis.shard_path), int(el.trellis.data_offset), int(el.trellis.nbytes)),
          (str(el.suh.shard_path), int(el.suh.data_offset), int(el.suh.nbytes)),
          (str(el.svh.shard_path), int(el.svh.data_offset), int(el.svh.nbytes)),
        )
        assert p3[0][2] + p3[1][2] + p3[2][2] == eb
        parts_list.append(p3)
      first_fp, first_off, _ = parts_list[0][0]
      layer_src[pname] = Exl3ExpertFileSource(
        filepath=first_fp,
        base_offset=first_off,
        expert_bytes=eb,
        ggml_type=qt,
        in_features=in_f,
        out_features=out_f,
        expert_parts=tuple(parts_list),
      )
    expert_sources[li] = layer_src

  # Move precomputed freqs_cis onto vram_dev (shared across all QSA layers!)
  shared_freqs: Tensor | None = None
  for blk in model.blk:
    if hasattr(blk, "freqs_cis") and isinstance(blk.freqs_cis, Tensor):
      if shared_freqs is None:
        shared_freqs = blk.freqs_cis.to(vram_dev).contiguous().realize()
      blk.freqs_cis = shared_freqs

  # Attach EXL3 metadata to model for AOT exporter
  model._exl3_dir = str(mdir)
  model._exl3_st_bindings = st_bindings
  model._exl3_ple_meta = ple_meta
  model._exl3_store_ref = store  # Keeps CPU embed_table store alive until close()

  # Flush ReBAR WC writes and release any tinygrad LRU scratch before allocating ExclusiveMoECache!
  from moe_cache import _publish_vram_writes
  _publish_vram_writes()
  try:
    Device[vram_dev].allocator.free_cache()
  except Exception:
    pass

  # 4. Build 1 uniform ExclusiveMoECache bank across all layers!
  cache = ExclusiveMoECache(model, expert_sources, cfg)

  dt = time.perf_counter() - t0
  if verbose:
    print(
      f"[EXL3] Loaded {n_layers}L Qwen4 EXL3 from {mdir.name} in {dt:.2f}s | "
      f"bindings={len(st_bindings)} | banks={len(cache.banks)} | "
      f"moe_vram={cache.banks[0].n_vram_slots} moe_ram={cache.banks[0].n_ram_data_slots} "
      f"(slot={cache.banks[0].vram_projs['gate'].expert_bytes}B, K={exl3_k_from_qtype(cache.banks[0].vram_projs['gate'].ggml_type)})",
      flush=True,
    )

  meta_kv = {
    "weight_format": "exl3_safetensors",
    "exl3_dir": str(mdir),
    "eos_token_id": eos_token_id,
    "vocab_size": vocab_size,
    "n_layers": n_layers,
    "n_experts": n_experts,
  }
  return model, meta_kv, cache, ple_tables
