"""Extra Headerless RDNA3 HIP C++ Kernels + NumPy CPU References for DeepSeek-V4.1-Flash-1214
(`dsv41-rs` Pure-Rust `/dev/kfd` AOT Runtime, gfx1102 + gfx1103).

Reuses `_HIP_COMMON`, `_HIP_EXL3_EXT`, and `_gen_exl3_dq_helper` from `rdna3_dsv41_kernels.py`.
Every kernel:
  - Compiles standalone with `clang++ -x hip -O3 -nogpuinc -nogpulib --cuda-device-only --no-gpu-bundle-output`
  - Wave32, 0 VGPR/SGPR spills, 0 scratch bytes, 0 dynamic stack, 0 external library calls
  - Zero hidden kernargs (`dispatch_ptr=false`, `private_sgpr=false`, `kernarg_preload=0`)
  - Exact C-ABI kernarg metadata matching `.kd` `kernarg_size` byte-for-byte
  - All 64-bit pointers placed first, followed by 32-bit scalars -> zero internal struct padding!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

try:
  import numpy as np
  _HAS_NUMPY = True
except Exception:  # pragma: no cover
  np = None  # type: ignore[assignment]
  _HAS_NUMPY = False

import rdna3_dsv41_kernels as K


# =============================================================================
# Kernarg ABI Descriptor & KernelSpec
# =============================================================================
_ARG_TYPE_INFO: dict[str, tuple[int, int]] = {
  # type_tag -> (size_bytes, align_bytes)
  "ptr_f16": (8, 8),
  "ptr_f32": (8, 8),
  "ptr_i32": (8, 8),
  "ptr_u32": (8, 8),
  "ptr_u64": (8, 8),
  "ptr_u8": (8, 8),
  "ptr_expert_meta": (8, 8),
  "i32": (4, 4),
  "u32": (4, 4),
  "f32": (4, 4),
  "u64": (8, 8),
}


def build_kernarg_signature(args: list[tuple[str, str, str]]) -> tuple[list[dict[str, Any]], int]:
  """Compute exact AMDGPU C-ABI kernarg offsets and total `kernarg_size` from `(name, type, access)` tuples."""
  sig: list[dict[str, Any]] = []
  off = 0
  for name, ty, access in args:
    sz, al = _ARG_TYPE_INFO[ty]
    rem = off % al
    if rem != 0:
      off += al - rem
    sig.append({"name": name, "type": ty, "offset": off, "size": sz, "access": access})
    off += sz
  return sig, off


@dataclass(frozen=True)
class KernelSpec:
  name: str
  src: str
  block_dim: tuple[int, int, int]
  kernarg_signature: list[dict[str, Any]]
  kernarg_size: int
  grid_rule: str
  description: str


# =============================================================================
# Extra Headerless HIP Helpers (64-bit readfirstlane, exact softplus, PackedExpertMeta)
# =============================================================================
_HIP_EXTRA_HELPERS = r"""
typedef unsigned long long uint64_t;
typedef long long int64_t;

// Safe 64-bit readfirstlane: splits lo/hi 32-bit halves so 48-bit KFD GPU VAs are NEVER truncated!
static inline DEVICE_FN uint64_t wave_uniform_u64(uint64_t v) {
  unsigned int lo = (unsigned int)__builtin_amdgcn_readfirstlane((int)(unsigned int)(v & 0xffffffffull));
  unsigned int hi = (unsigned int)__builtin_amdgcn_readfirstlane((int)(unsigned int)(v >> 32));
  return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline DEVICE_FN float exact_rsqrtf(float x) {
  return 1.0f / __builtin_sqrtf(x);
}

static inline DEVICE_FN float exact_softplus(float z) {
  float az = (z < 0.0f) ? -z : z;
  float e = (az > 80.0f) ? 0.0f : exact_expf(-az);
  float lp = (e < 1e-4f) ? (e * (1.0f - 0.5f * e)) : (__builtin_log2f(1.0f + e) * 0.6931471805599453094f);
  return ((z > 0.0f) ? z : 0.0f) + lp;
}

static inline DEVICE_FN half clamp_f32_to_f16(float a) {
  float ca = (a > 65504.0f) ? 65504.0f : ((a < -65504.0f) ? -65504.0f : a);
  return (half)ca;
}

// IEEE-754 float -> strictly monotonic unsigned int order key (handles -inf, negatives, +0/-0, positives, +inf)
static inline DEVICE_FN unsigned int float_to_ord(float f) {
  unsigned int u = __builtin_bit_cast(unsigned int, f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static inline DEVICE_FN void wave32_argmax_step(float* bv, int* bi, float ov, int oi) {
  if (ov > *bv || (ov == *bv && oi >= 0 && (*bi < 0 || oi < *bi))) {
    *bv = ov;
    *bi = oi;
  }
}

static inline DEVICE_FN void wave32_argmax_f32(float* bv, int* bi) {
  #define W32_ARGMAX_SW(SW) do { \
    float ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, *bv), (SW))); \
    int   oi = __builtin_amdgcn_ds_swizzle(*bi, (SW)); \
    wave32_argmax_step(bv, bi, ov, oi); \
  } while (0)
  W32_ARGMAX_SW(0x401f);
  W32_ARGMAX_SW(0x201f);
  W32_ARGMAX_SW(0x101f);
  W32_ARGMAX_SW(0x081f);
  W32_ARGMAX_SW(0x041f);
  #undef W32_ARGMAX_SW
}

// Exact 64-byte match to `pack_dsv41.py` (`<Q11I4B2I`) and `dsv41-rs/src/experts_idx.rs::ExpertIndexEntry`
struct PackedExpertMeta {
  uint64_t     file_offset;     //  0
  unsigned int blob_bytes;      //  8
  unsigned int raw_bytes;       // 12
  unsigned int off_w1_trellis;  // 16
  unsigned int off_w3_trellis;  // 20
  unsigned int off_w2_trellis;  // 24
  unsigned int off_w1_suh;      // 28
  unsigned int off_w1_svh;      // 32
  unsigned int off_w3_suh;      // 36
  unsigned int off_w3_svh;      // 40
  unsigned int off_w2_suh;      // 44
  unsigned int off_w2_svh;      // 48
  uint8_t      k2_w1;           // 52
  uint8_t      k2_w3;           // 53
  uint8_t      k2_w2;           // 54
  uint8_t      reserved_u8;     // 55
  unsigned int layer_id;        // 56
  unsigned int exp_id;          // 60
};
static_assert(sizeof(PackedExpertMeta) == 64, "PackedExpertMeta must be 64 bytes");
"""

_PREAMBLE = K._HIP_COMMON + _HIP_EXTRA_HELPERS
_PREAMBLE_EXL3 = K._HIP_COMMON + K._HIP_EXL3_EXT + _HIP_EXTRA_HELPERS


# =============================================================================
# 1. RMSNorm (`rms_norm_f16`, `rms_norm_f16_wf32`)
# =============================================================================
def gen_rms_norm_f16(*, weight_fp32: bool = False) -> KernelSpec:
  """Generic F16 -> F16 RMSNorm (FP32 variance accumulation, eps=1e-20, D in {5120, 1280, 512, 128, ...}, any n_tok)."""
  kname = "rms_norm_f16_wf32" if weight_fp32 else "rms_norm_f16"
  w_ct = "float" if weight_fp32 else "half"
  w_ty = "ptr_f32" if weight_fp32 else "ptr_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("x", "ptr_f16", "read"),
    ("weight", w_ty, "read"),
    ("n_tok", "i32", "scalar"),
    ("dim", "i32", "scalar"),
    ("eps", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ x,
    const {w_ct}* __restrict__ weight,
    int n_tok,
    int dim,
    float eps) {{
  SHARED_MEM float wsum[8];
  const int tok = bid_x();
  if (tok >= n_tok) return;
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const half* xp = x + (size_t)tok * (size_t)dim;
  half* op = out + (size_t)tok * (size_t)dim;

  float sq = 0.0f;
  if ((dim & 3) == 0) {{
    const int n4 = dim >> 2;
    for (int i = tid; i < n4; i += 256) {{
      const int off = i << 2;
      const half4 xv = *((const half4*)(xp + off));
      const float x0 = (float)xv.x, x1 = (float)xv.y, x2 = (float)xv.z, x3 = (float)xv.w;
      sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    }}
  }} else {{
    for (int i = tid; i < dim; i += 256) {{
      float v = (float)xp[i];
      sq += v * v;
    }}
  }}
  sq = wave32_sum_f32(sq);
  if (lane == 0) wsum[wave] = sq;
  WG_BARRIER();

  float tot = 0.0f;
  if (wave == 0) {{
    float v = (lane < 8) ? wsum[lane] : 0.0f;
    tot = wave32_sum_f32(v);
    if (lane == 0) wsum[0] = exact_rsqrtf(tot / (float)dim + eps);
  }}
  WG_BARRIER();

  const float rstd = wsum[0];
  if ((dim & 3) == 0) {{
    const int n4 = dim >> 2;
    for (int i = tid; i < n4; i += 256) {{
      const int off = i << 2;
      const half4 xv = *((const half4*)(xp + off));
      const {w_ct}4 wv = *((const {w_ct}4*)(weight + off));
      half4 ov;
      ov.x = clamp_f32_to_f16((float)xv.x * rstd * (float)wv.x);
      ov.y = clamp_f32_to_f16((float)xv.y * rstd * (float)wv.y);
      ov.z = clamp_f32_to_f16((float)xv.z * rstd * (float)wv.z);
      ov.w = clamp_f32_to_f16((float)xv.w * rstd * (float)wv.w);
      *((half4*)(op + off)) = ov;
    }}
  }} else {{
    for (int i = tid; i < dim; i += 256) {{
      float y = (float)xp[i] * rstd * (float)weight[i];
      op[i] = clamp_f32_to_f16(y);
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[n_tok, 1, 1]",
    description=f"Generic F16 RMSNorm (weight={w_ct}, FP32 variance, safe in-place)",
  )


# =============================================================================
# 2. Hyper-Connections (mHC): init, mixes_proj, sinkhorn_dyn, pre, post, mean_tap
# =============================================================================
def gen_hc_init_f16() -> KernelSpec:
  """Expand `x_in [T, D]` f16 into 4-stream `h_out [T, 4, D]` f16 and initialize `pre_mix [T, 4] = [1,0,0,0]`."""
  kname = "hc_init_f16"
  sig, ksz = build_kernarg_signature([
    ("h_out", "ptr_f16", "write"),
    ("pre_mix_out", "ptr_f32", "write"),
    ("x_in", "ptr_f16", "read"),
    ("n_tok", "i32", "scalar"),
    ("dim", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ h_out,
    float* __restrict__ pre_mix_out,
    const half* __restrict__ x_in,
    int n_tok,
    int dim) {{
  const int d   = bid_x() * 256 + tid_x();
  const int tok = bid_y();
  if (tok >= n_tok) return;
  if (d < dim) {{
    half v = x_in[(size_t)tok * (size_t)dim + (size_t)d];
    size_t base = (size_t)tok * 4u * (size_t)dim + (size_t)d;
    h_out[base + 0u * (size_t)dim] = v;
    h_out[base + 1u * (size_t)dim] = v;
    h_out[base + 2u * (size_t)dim] = v;
    h_out[base + 3u * (size_t)dim] = v;
  }}
  if (bid_x() == 0 && tid_x() < 4) {{
    pre_mix_out[(size_t)tok * 4u + (size_t)tid_x()] = (tid_x() == 0) ? 1.0f : 0.0f;
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(dim + 255) / 256, n_tok, 1]",
    description="Broadcast token embedding f16[T,D] to 4-stream h[T,4,D] + identity pre_mix[T,4]",
  )


def gen_hc_mixes_proj() -> KernelSpec:
  """Fused `mixes[t, r] = (x[t] . hc_fn[r]) * rsqrt(mean(x[t]^2) + eps)` for `x: f16[T, 20480]`, `hc_fn: f32[24, 20480]`."""
  kname = "hc_mixes_proj"
  sig, ksz = build_kernarg_signature([
    ("mixes_out", "ptr_f32", "write"),
    ("x", "ptr_f16", "read"),
    ("hc_fn", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("hc_dim", "i32", "scalar"),
    ("mix_hc", "i32", "scalar"),
    ("eps", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ mixes_out,
    const half* __restrict__ x,
    const float* __restrict__ hc_fn,
    int n_tok,
    int hc_dim,
    int mix_hc,
    float eps) {{
  SHARED_MEM float wdot[8][8];
  SHARED_MEM float wsq[8][8];
  const int row  = bid_x();
  const int tok0 = bid_y() * 8;
  if (row >= mix_hc || tok0 >= n_tok) return;
  const int cnt  = ((n_tok - tok0) < 8) ? (n_tok - tok0) : 8;
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;

  const float* wp = hc_fn + (size_t)row * (size_t)hc_dim;
  const int n8 = hc_dim >> 3;
  const int n4 = hc_dim >> 2;
  const int vec8 = ((hc_dim & 7) == 0);
  const int vec4 = ((hc_dim & 3) == 0);

  #define HC_ACC8(XV, W0, W1, D, S) do {{ \\
    const float x0 = (float)(XV)[0], x1 = (float)(XV)[1], x2 = (float)(XV)[2], x3 = (float)(XV)[3]; \\
    const float x4 = (float)(XV)[4], x5 = (float)(XV)[5], x6 = (float)(XV)[6], x7 = (float)(XV)[7]; \\
    (D) += x0 * (W0).x + x1 * (W0).y + x2 * (W0).z + x3 * (W0).w \\
         + x4 * (W1).x + x5 * (W1).y + x6 * (W1).z + x7 * (W1).w; \\
    (S) += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 \\
         + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7; \\
  }} while (0)

  if (cnt == 1) {{
    const half* xp = x + (size_t)tok0 * (size_t)hc_dim;
    float dot = 0.0f;
    float sq  = 0.0f;
    if (vec8) {{
      for (int i = tid; i < n8; i += 256) {{
        const unsigned int off = (unsigned int)i << 3;
        const half8  xv = *((const half8*)(xp + off));
        const float4 w0 = *((const float4*)(wp + off));
        const float4 w1 = *((const float4*)(wp + off + 4));
        HC_ACC8(xv, w0, w1, dot, sq);
      }}
    }} else if (vec4) {{
      for (int i = tid; i < n4; i += 256) {{
        const unsigned int off = (unsigned int)i << 2;
        const half4 xv = *((const half4*)(xp + off));
        const float x0 = (float)xv.x, x1 = (float)xv.y, x2 = (float)xv.z, x3 = (float)xv.w;
        const float4 wv = *((const float4*)(wp + off));
        dot += x0 * wv.x + x1 * wv.y + x2 * wv.z + x3 * wv.w;
        sq  += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }}
    }} else {{
      for (int i = tid; i < n4; i += 256) {{
        const unsigned int off = (unsigned int)i << 2;
        const float x0 = (float)xp[off + 0], x1 = (float)xp[off + 1];
        const float x2 = (float)xp[off + 2], x3 = (float)xp[off + 3];
        const float4 wv = *((const float4*)(wp + off));
        dot += x0 * wv.x + x1 * wv.y + x2 * wv.z + x3 * wv.w;
        sq  += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }}
      for (int off = (n4 << 2) + tid; off < hc_dim; off += 256) {{
        const float xv = (float)xp[off];
        dot += xv * wp[off];
        sq  += xv * xv;
      }}
    }}
    dot = wave32_sum_f32(dot);
    sq  = wave32_sum_f32(sq);
    if (lane == 0) {{
      wdot[0][wave] = dot;
      wsq[0][wave]  = sq;
    }}
    WG_BARRIER();
    if (wave == 0) {{
      float tot_d = wave32_sum_f32((lane < 8) ? wdot[0][lane] : 0.0f);
      float tot_s = wave32_sum_f32((lane < 8) ? wsq[0][lane]  : 0.0f);
      if (lane == 0) {{
        float rstd = exact_rsqrtf(tot_s / (float)hc_dim + eps);
        mixes_out[(size_t)tok0 * (size_t)mix_hc + (size_t)row] = tot_d * rstd;
      }}
    }}
    return;
  }}

  // Multi-token path (2..8 tokens): hoist uniform SGPR row pointers + pure scalar 2048-elem loop -> 100% global_load_b128!
  const size_t x_stride = (size_t)hc_dim;
  const half* xp0 = x + (size_t)tok0 * x_stride;
  const half* xp1 = (1 < cnt) ? (xp0 + x_stride) : xp0;
  const half* xp2 = (2 < cnt) ? (xp1 + x_stride) : xp0;
  const half* xp3 = (3 < cnt) ? (xp2 + x_stride) : xp0;
  const half* xp4 = (4 < cnt) ? (xp3 + x_stride) : xp0;
  const half* xp5 = (5 < cnt) ? (xp4 + x_stride) : xp0;
  const half* xp6 = (6 < cnt) ? (xp5 + x_stride) : xp0;
  const half* xp7 = (7 < cnt) ? (xp6 + x_stride) : xp0;

  float dot[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  float sq[8]  = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

  if (vec8) {{
    const int n2048 = hc_dim >> 11;
    const int rem8  = n8 & 255;
    const unsigned int t_off = (unsigned int)tid << 3;
    if (cnt == 8) {{
      const float* w_cur = wp;
      const half* p0 = xp0; const half* p1 = xp1; const half* p2 = xp2; const half* p3 = xp3;
      const half* p4 = xp4; const half* p5 = xp5; const half* p6 = xp6; const half* p7 = xp7;
      #pragma nounroll
      for (int blk = 0; blk < n2048; blk++) {{
        const float4 w0 = *((const float4*)(w_cur + t_off));
        const float4 w1 = *((const float4*)(w_cur + t_off + 4u));
        const half8 v0 = *((const half8*)(p0 + t_off));
        const half8 v1 = *((const half8*)(p1 + t_off));
        const half8 v2 = *((const half8*)(p2 + t_off));
        const half8 v3 = *((const half8*)(p3 + t_off));
        HC_ACC8(v0, w0, w1, dot[0], sq[0]);
        HC_ACC8(v1, w0, w1, dot[1], sq[1]);
        HC_ACC8(v2, w0, w1, dot[2], sq[2]);
        HC_ACC8(v3, w0, w1, dot[3], sq[3]);
        __builtin_amdgcn_sched_barrier(0);
        const half8 v4 = *((const half8*)(p4 + t_off));
        const half8 v5 = *((const half8*)(p5 + t_off));
        const half8 v6 = *((const half8*)(p6 + t_off));
        const half8 v7 = *((const half8*)(p7 + t_off));
        HC_ACC8(v4, w0, w1, dot[4], sq[4]);
        HC_ACC8(v5, w0, w1, dot[5], sq[5]);
        HC_ACC8(v6, w0, w1, dot[6], sq[6]);
        HC_ACC8(v7, w0, w1, dot[7], sq[7]);
        w_cur += 2048;
        p0 += 2048; p1 += 2048; p2 += 2048; p3 += 2048;
        p4 += 2048; p5 += 2048; p6 += 2048; p7 += 2048;
      }}
      if (tid < rem8) {{
        const float4 w0 = *((const float4*)(w_cur + t_off));
        const float4 w1 = *((const float4*)(w_cur + t_off + 4u));
        HC_ACC8(*((const half8*)(p0 + t_off)), w0, w1, dot[0], sq[0]);
        HC_ACC8(*((const half8*)(p1 + t_off)), w0, w1, dot[1], sq[1]);
        HC_ACC8(*((const half8*)(p2 + t_off)), w0, w1, dot[2], sq[2]);
        HC_ACC8(*((const half8*)(p3 + t_off)), w0, w1, dot[3], sq[3]);
        HC_ACC8(*((const half8*)(p4 + t_off)), w0, w1, dot[4], sq[4]);
        HC_ACC8(*((const half8*)(p5 + t_off)), w0, w1, dot[5], sq[5]);
        HC_ACC8(*((const half8*)(p6 + t_off)), w0, w1, dot[6], sq[6]);
        HC_ACC8(*((const half8*)(p7 + t_off)), w0, w1, dot[7], sq[7]);
      }}
    }} else if (cnt == 6) {{
      const float* w_cur = wp;
      const half* p0 = xp0; const half* p1 = xp1; const half* p2 = xp2;
      const half* p3 = xp3; const half* p4 = xp4; const half* p5 = xp5;
      #pragma nounroll
      for (int blk = 0; blk < n2048; blk++) {{
        const float4 w0 = *((const float4*)(w_cur + t_off));
        const float4 w1 = *((const float4*)(w_cur + t_off + 4u));
        const half8 v0 = *((const half8*)(p0 + t_off));
        const half8 v1 = *((const half8*)(p1 + t_off));
        const half8 v2 = *((const half8*)(p2 + t_off));
        HC_ACC8(v0, w0, w1, dot[0], sq[0]);
        HC_ACC8(v1, w0, w1, dot[1], sq[1]);
        HC_ACC8(v2, w0, w1, dot[2], sq[2]);
        __builtin_amdgcn_sched_barrier(0);
        const half8 v3 = *((const half8*)(p3 + t_off));
        const half8 v4 = *((const half8*)(p4 + t_off));
        const half8 v5 = *((const half8*)(p5 + t_off));
        HC_ACC8(v3, w0, w1, dot[3], sq[3]);
        HC_ACC8(v4, w0, w1, dot[4], sq[4]);
        HC_ACC8(v5, w0, w1, dot[5], sq[5]);
        w_cur += 2048;
        p0 += 2048; p1 += 2048; p2 += 2048;
        p3 += 2048; p4 += 2048; p5 += 2048;
      }}
      if (tid < rem8) {{
        const float4 w0 = *((const float4*)(w_cur + t_off));
        const float4 w1 = *((const float4*)(w_cur + t_off + 4u));
        HC_ACC8(*((const half8*)(p0 + t_off)), w0, w1, dot[0], sq[0]);
        HC_ACC8(*((const half8*)(p1 + t_off)), w0, w1, dot[1], sq[1]);
        HC_ACC8(*((const half8*)(p2 + t_off)), w0, w1, dot[2], sq[2]);
        HC_ACC8(*((const half8*)(p3 + t_off)), w0, w1, dot[3], sq[3]);
        HC_ACC8(*((const half8*)(p4 + t_off)), w0, w1, dot[4], sq[4]);
        HC_ACC8(*((const half8*)(p5 + t_off)), w0, w1, dot[5], sq[5]);
      }}
    }} else if (cnt == 5) {{
      const float* w_cur = wp;
      const half* p0 = xp0; const half* p1 = xp1; const half* p2 = xp2;
      const half* p3 = xp3; const half* p4 = xp4;
      #pragma nounroll
      for (int blk = 0; blk < n2048; blk++) {{
        const float4 w0 = *((const float4*)(w_cur + t_off));
        const float4 w1 = *((const float4*)(w_cur + t_off + 4u));
        const half8 v0 = *((const half8*)(p0 + t_off));
        const half8 v1 = *((const half8*)(p1 + t_off));
        const half8 v2 = *((const half8*)(p2 + t_off));
        const half8 v3 = *((const half8*)(p3 + t_off));
        const half8 v4 = *((const half8*)(p4 + t_off));
        HC_ACC8(v0, w0, w1, dot[0], sq[0]);
        HC_ACC8(v1, w0, w1, dot[1], sq[1]);
        HC_ACC8(v2, w0, w1, dot[2], sq[2]);
        HC_ACC8(v3, w0, w1, dot[3], sq[3]);
        HC_ACC8(v4, w0, w1, dot[4], sq[4]);
        w_cur += 2048;
        p0 += 2048; p1 += 2048; p2 += 2048; p3 += 2048; p4 += 2048;
      }}
      if (tid < rem8) {{
        const float4 w0 = *((const float4*)(w_cur + t_off));
        const float4 w1 = *((const float4*)(w_cur + t_off + 4u));
        HC_ACC8(*((const half8*)(p0 + t_off)), w0, w1, dot[0], sq[0]);
        HC_ACC8(*((const half8*)(p1 + t_off)), w0, w1, dot[1], sq[1]);
        HC_ACC8(*((const half8*)(p2 + t_off)), w0, w1, dot[2], sq[2]);
        HC_ACC8(*((const half8*)(p3 + t_off)), w0, w1, dot[3], sq[3]);
        HC_ACC8(*((const half8*)(p4 + t_off)), w0, w1, dot[4], sq[4]);
      }}
    }} else {{
      const half* xps[8] = {{xp0, xp1, xp2, xp3, xp4, xp5, xp6, xp7}};
      for (int i = tid; i < n8; i += 256) {{
        const unsigned int off = (unsigned int)i << 3;
        const float4 w0 = *((const float4*)(wp + off));
        const float4 w1 = *((const float4*)(wp + off + 4u));
        #pragma unroll
        for (int t = 0; t < 8; t++) {{
          if (t < cnt) {{
            const half8 vt = *((const half8*)(xps[t] + off));
            HC_ACC8(vt, w0, w1, dot[t], sq[t]);
          }}
        }}
      }}
    }}
  }} else if (vec4) {{
    const half* xps[8] = {{xp0, xp1, xp2, xp3, xp4, xp5, xp6, xp7}};
    for (int i = tid; i < n4; i += 256) {{
      const unsigned int off = (unsigned int)i << 2;
      const float4 wv = *((const float4*)(wp + off));
      #pragma unroll
      for (int t = 0; t < 8; t++) {{
        if (t < cnt) {{
          const half4 xv = *((const half4*)(xps[t] + off));
          const float x0 = (float)xv.x, x1 = (float)xv.y, x2 = (float)xv.z, x3 = (float)xv.w;
          dot[t] += x0 * wv.x + x1 * wv.y + x2 * wv.z + x3 * wv.w;
          sq[t]  += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        }}
      }}
    }}
  }} else {{
    const half* xps[8] = {{xp0, xp1, xp2, xp3, xp4, xp5, xp6, xp7}};
    for (int i = tid; i < n4; i += 256) {{
      const unsigned int off = (unsigned int)i << 2;
      const float4 wv = *((const float4*)(wp + off));
      #pragma unroll
      for (int t = 0; t < 8; t++) {{
        if (t < cnt) {{
          const half* xp = xps[t] + off;
          const float x0 = (float)xp[0], x1 = (float)xp[1], x2 = (float)xp[2], x3 = (float)xp[3];
          dot[t] += x0 * wv.x + x1 * wv.y + x2 * wv.z + x3 * wv.w;
          sq[t]  += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        }}
      }}
    }}
    for (int off = (n4 << 2) + tid; off < hc_dim; off += 256) {{
      const float wf = wp[off];
      #pragma unroll
      for (int t = 0; t < 8; t++) {{
        if (t < cnt) {{
          const float xv = (float)xps[t][off];
          dot[t] += xv * wf;
          sq[t]  += xv * xv;
        }}
      }}
    }}
  }}
  #undef HC_ACC8

  #pragma unroll
  for (int t = 0; t < 8; t++) {{
    if (t < cnt) {{
      float d = wave32_sum_f32(dot[t]);
      float s = wave32_sum_f32(sq[t]);
      if (lane == 0) {{
        wdot[t][wave] = d;
        wsq[t][wave]  = s;
      }}
    }}
  }}
  WG_BARRIER();

  if (wave < cnt) {{
    float tot_d = wave32_sum_f32((lane < 8) ? wdot[wave][lane] : 0.0f);
    float tot_s = wave32_sum_f32((lane < 8) ? wsq[wave][lane]  : 0.0f);
    if (lane == 0) {{
      float rstd = exact_rsqrtf(tot_s / (float)hc_dim + eps);
      mixes_out[(size_t)(tok0 + wave) * (size_t)mix_hc + (size_t)row] = tot_d * rstd;
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[mix_hc, (n_tok + 7) / 8, 1]",
    description="Fused mHC mixes projection + exact rsqrt(mean(x^2)+1e-20), 8-tok batched weight reuse + half4",
  )


def gen_hc_split_sinkhorn_dyn(*, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6) -> KernelSpec:
  """Runtime `n_tok` Wave32 `hc_split_sinkhorn` (exact 20-iter Sinkhorn-Knopp on 4x4 matrices, 0 LDS, 0 spills)."""
  kname = "hc_split_sinkhorn_dyn"
  mix_hc = (2 + hc_mult) * hc_mult
  eps_lit = f"{float(eps):.9e}f"
  sig, ksz = build_kernarg_signature([
    ("pre_out", "ptr_f32", "write"),
    ("post_out", "ptr_f32", "write"),
    ("comb_out", "ptr_f32", "write"),
    ("mixes", "ptr_f32", "read"),
    ("hc_scale", "ptr_f32", "read"),
    ("hc_base", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
  ])
  src = _PREAMBLE + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int n_tok) {{
  const int i = bid_x() * 32 + tid_x();
  if (i >= n_tok) return;

  const float* mx = mixes + (size_t)i * {mix_hc}u;
  const float s0 = hc_scale[0];
  const float s1 = hc_scale[1];
  const float s2 = hc_scale[2];

  float* pre_p  = pre_out  + (size_t)i * {hc_mult}u;
  float* post_p = post_out + (size_t)i * {hc_mult}u;
  #pragma unroll
  for (int j = 0; j < {hc_mult}; j++) {{
    pre_p[j]  = exact_sigmoid(mx[j] * s0 + hc_base[j]) + {eps_lit};
    post_p[j] = 2.0f * exact_sigmoid(mx[j + {hc_mult}] * s1 + hc_base[j + {hc_mult}]);
  }}

  float c[{hc_mult}][{hc_mult}];
  #pragma unroll
  for (int j = 0; j < {hc_mult}; j++) {{
    float rmax = -3.402823466e+38f;
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      const int idx = {2 * hc_mult} + j * {hc_mult} + k;
      const float v = mx[idx] * s2 + hc_base[idx];
      c[j][k] = v;
      if (v > rmax) rmax = v;
    }}
    float rsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      const float e = exact_expf(c[j][k] - rmax);
      c[j][k] = e;
      rsum += e;
    }}
    const float inv_rs = 1.0f / rsum;
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      c[j][k] = c[j][k] * inv_rs + {eps_lit};
    }}
  }}

  #pragma unroll
  for (int k = 0; k < {hc_mult}; k++) {{
    float csum = 0.0f;
    #pragma unroll
    for (int j = 0; j < {hc_mult}; j++) csum += c[j][k];
    const float inv_cs = 1.0f / (csum + {eps_lit});
    #pragma unroll
    for (int j = 0; j < {hc_mult}; j++) c[j][k] *= inv_cs;
  }}

  #pragma unroll 1
  for (int it = 0; it < {sinkhorn_iters - 1}; it++) {{
    #pragma unroll
    for (int j = 0; j < {hc_mult}; j++) {{
      float rsum = 0.0f;
      #pragma unroll
      for (int k = 0; k < {hc_mult}; k++) rsum += c[j][k];
      const float inv_rs = 1.0f / (rsum + {eps_lit});
      #pragma unroll
      for (int k = 0; k < {hc_mult}; k++) c[j][k] *= inv_rs;
    }}
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      float csum = 0.0f;
      #pragma unroll
      for (int j = 0; j < {hc_mult}; j++) csum += c[j][k];
      const float inv_cs = 1.0f / (csum + {eps_lit});
      #pragma unroll
      for (int j = 0; j < {hc_mult}; j++) c[j][k] *= inv_cs;
    }}
  }}

  float* comb_p = comb_out + (size_t)i * {hc_mult * hc_mult}u;
  #pragma unroll
  for (int j = 0; j < {hc_mult}; j++) {{
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      comb_p[j * {hc_mult} + k] = c[j][k];
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(n_tok + 31) / 32, 1, 1]",
    description="Dynamic-n_tok 4x4 Sinkhorn-Knopp (20 iters, eps=1e-6) matching ref/inference/kernel.py",
  )


def gen_hc_pre_f16() -> KernelSpec:
  """`out[t, d] = f16(sum_{c=0..3} pre[t, c] * f32(x[t, c, d]))`."""
  kname = "hc_pre_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("x", "ptr_f16", "read"),
    ("pre", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("dim", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ x,
    const float* __restrict__ pre,
    int n_tok,
    int dim) {{
  const int d   = bid_x() * 256 + tid_x();
  const int tok = bid_y();
  if (tok >= n_tok || d >= dim) return;
  const float* p = pre + (size_t)tok * 4u;
  const size_t base = (size_t)tok * 4u * (size_t)dim + (size_t)d;
  float y = p[0] * (float)x[base + 0u * (size_t)dim]
          + p[1] * (float)x[base + 1u * (size_t)dim]
          + p[2] * (float)x[base + 2u * (size_t)dim]
          + p[3] * (float)x[base + 3u * (size_t)dim];
  out[(size_t)tok * (size_t)dim + (size_t)d] = clamp_f32_to_f16(y);
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(dim + 255) / 256, n_tok, 1]",
    description="mHC stream collapse: x[T,4,D] * pre[T,4] -> out[T,D] f16",
  )


def gen_hc_post_f16() -> KernelSpec:
  """`out[t, j, d] = f16(post[t, j] * sub_out[t, d] + sum_{i=0..3} comb[t, i, j] * res[t, i, d])`. Safe in-place (`out == res`)."""
  kname = "hc_post_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("sub_out", "ptr_f16", "read"),
    ("res", "ptr_f16", "read"),
    ("post", "ptr_f32", "read"),
    ("comb", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("dim", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ sub_out,
    const half* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    int n_tok,
    int dim) {{
  const int d   = bid_x() * 256 + tid_x();
  const int tok = bid_y();
  if (tok >= n_tok || d >= dim) return;

  const float sv = (float)sub_out[(size_t)tok * (size_t)dim + (size_t)d];
  const size_t rbase = (size_t)tok * 4u * (size_t)dim + (size_t)d;
  const float r0 = (float)res[rbase + 0u * (size_t)dim];
  const float r1 = (float)res[rbase + 1u * (size_t)dim];
  const float r2 = (float)res[rbase + 2u * (size_t)dim];
  const float r3 = (float)res[rbase + 3u * (size_t)dim];

  const float* pp = post + (size_t)tok * 4u;
  const float* cp = comb + (size_t)tok * 16u;

  #pragma unroll
  for (int j = 0; j < 4; j++) {{
    float y = pp[j] * sv
            + cp[0 * 4 + j] * r0
            + cp[1 * 4 + j] * r1
            + cp[2 * 4 + j] * r2
            + cp[3 * 4 + j] * r3;
    out[rbase + (size_t)j * (size_t)dim] = clamp_f32_to_f16(y);
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(dim + 255) / 256, n_tok, 1]",
    description="mHC stream expand+mix: post*sub_out + sum_i comb[i,j]*res[i] -> out[T,4,D] f16 (in-place safe)",
  )


def gen_hc_pre_rms_norm_f16() -> KernelSpec:
  """Fused `hc_pre_f16` + `rms_norm_f16` (`x[T,4,D] * pre[T,4] -> f16 -> RMSNorm(weight, eps) -> out[T,D]`).
  Caches collapsed `half4` values in VGPRs (5 regs for D=5120) so ZERO intermediate `x_sub` VRAM traffic occurs!"""
  kname = "hc_pre_rms_norm_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("x", "ptr_f16", "read"),
    ("pre", "ptr_f32", "read"),
    ("weight", "ptr_f16", "read"),
    ("n_tok", "i32", "scalar"),
    ("dim", "i32", "scalar"),
    ("eps", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ x,
    const float* __restrict__ pre,
    const half* __restrict__ weight,
    int n_tok,
    int dim,
    float eps) {{
  SHARED_MEM float wsum[8];
  const int tok = bid_x();
  if (tok >= n_tok) return;
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const float* pp = pre + (size_t)tok * 4u;
  const float p0 = pp[0], p1 = pp[1], p2 = pp[2], p3 = pp[3];
  const size_t tbase = (size_t)tok * 4u * (size_t)dim;
  const half* x0p = x + tbase + 0u * (size_t)dim;
  const half* x1p = x + tbase + 1u * (size_t)dim;
  const half* x2p = x + tbase + 2u * (size_t)dim;
  const half* x3p = x + tbase + 3u * (size_t)dim;
  half* op = out + (size_t)tok * (size_t)dim;

  // Fast path: dim divisible by 4 and <= 6144 (6 half4s per thread cached in VGPRs -> 0 VRAM round-trip for D=5376!)
  if ((dim & 3) == 0 && dim <= 6144) {{
    half4 cached[6];
    const int n4 = dim >> 2;
    float sq = 0.0f;
    int k = 0;
    for (int i = tid; i < n4; i += 256) {{
      const int off = i << 2;
      const half4 r0 = *((const half4*)(x0p + off));
      const half4 r1 = *((const half4*)(x1p + off));
      const half4 r2 = *((const half4*)(x2p + off));
      const half4 r3 = *((const half4*)(x3p + off));
      half4 s;
      s.x = clamp_f32_to_f16(p0 * (float)r0.x + p1 * (float)r1.x + p2 * (float)r2.x + p3 * (float)r3.x);
      s.y = clamp_f32_to_f16(p0 * (float)r0.y + p1 * (float)r1.y + p2 * (float)r2.y + p3 * (float)r3.y);
      s.z = clamp_f32_to_f16(p0 * (float)r0.z + p1 * (float)r1.z + p2 * (float)r2.z + p3 * (float)r3.z);
      s.w = clamp_f32_to_f16(p0 * (float)r0.w + p1 * (float)r1.w + p2 * (float)r2.w + p3 * (float)r3.w);
      cached[k++] = s;
      const float f0 = (float)s.x, f1 = (float)s.y, f2 = (float)s.z, f3 = (float)s.w;
      sq += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
    }}
    sq = wave32_sum_f32(sq);
    if (lane == 0) wsum[wave] = sq;
    WG_BARRIER();
    if (wave == 0) {{
      float v = (lane < 8) ? wsum[lane] : 0.0f;
      float tot = wave32_sum_f32(v);
      if (lane == 0) wsum[0] = exact_rsqrtf(tot / (float)dim + eps);
    }}
    WG_BARRIER();
    const float rstd = wsum[0];
    k = 0;
    for (int i = tid; i < n4; i += 256) {{
      const int off = i << 2;
      const half4 s = cached[k++];
      const half4 wv = *((const half4*)(weight + off));
      half4 ov;
      ov.x = clamp_f32_to_f16((float)s.x * rstd * (float)wv.x);
      ov.y = clamp_f32_to_f16((float)s.y * rstd * (float)wv.y);
      ov.z = clamp_f32_to_f16((float)s.z * rstd * (float)wv.z);
      ov.w = clamp_f32_to_f16((float)s.w * rstd * (float)wv.w);
      *((half4*)(op + off)) = ov;
    }}
  }} else {{
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {{
      half s = clamp_f32_to_f16(p0 * (float)x0p[i] + p1 * (float)x1p[i] + p2 * (float)x2p[i] + p3 * (float)x3p[i]);
      float f = (float)s;
      sq += f * f;
    }}
    sq = wave32_sum_f32(sq);
    if (lane == 0) wsum[wave] = sq;
    WG_BARRIER();
    if (wave == 0) {{
      float v = (lane < 8) ? wsum[lane] : 0.0f;
      float tot = wave32_sum_f32(v);
      if (lane == 0) wsum[0] = exact_rsqrtf(tot / (float)dim + eps);
    }}
    WG_BARRIER();
    const float rstd = wsum[0];
    for (int i = tid; i < dim; i += 256) {{
      half s = clamp_f32_to_f16(p0 * (float)x0p[i] + p1 * (float)x1p[i] + p2 * (float)x2p[i] + p3 * (float)x3p[i]);
      op[i] = clamp_f32_to_f16((float)s * rstd * (float)weight[i]);
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[n_tok, 1, 1]",
    description="Fused mHC stream collapse + F16 RMSNorm (0 intermediate VRAM traffic, bit-exact)",
  )


def gen_moe_merge_hc_post_f16() -> KernelSpec:
  """Fused multi-partial MoE reduction (`p0..p3` F32 + `se_out` F16 -> F16) + `hc_post_f16` (safe in-place `out == res`).
  Replaces up to 4 serial `vec_add` kernels + `hc_post_f16` with 1 single kernel & 1 barrier!"""
  kname = "moe_merge_hc_post_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("res", "ptr_f16", "read"),
    ("se_out", "ptr_f16", "read"),
    ("p0", "ptr_f32", "read"),
    ("p1", "ptr_f32", "read"),
    ("p2", "ptr_f32", "read"),
    ("p3", "ptr_f32", "read"),
    ("post", "ptr_f32", "read"),
    ("comb", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("dim", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ res,
    const half* __restrict__ se_out,
    const float* __restrict__ p0,
    const float* __restrict__ p1,
    const float* __restrict__ p2,
    const float* __restrict__ p3,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    int n_tok,
    int dim) {{
  const int d   = bid_x() * 256 + tid_x();
  const int tok = bid_y();
  if (tok >= n_tok || d >= dim) return;

  const size_t idx = (size_t)tok * (size_t)dim + (size_t)d;
  half ffn_h;
  if (p0) {{
    float acc = p0[idx];
    if (p1) acc += p1[idx];
    if (p2) acc += p2[idx];
    if (p3) acc += p3[idx];
    ffn_h = clamp_f32_to_f16(acc + (float)se_out[idx]);
  }} else {{
    ffn_h = se_out[idx];
  }}
  const float sv = (float)ffn_h;

  const size_t rbase = (size_t)tok * 4u * (size_t)dim + (size_t)d;
  const float r0 = (float)res[rbase + 0u * (size_t)dim];
  const float r1 = (float)res[rbase + 1u * (size_t)dim];
  const float r2 = (float)res[rbase + 2u * (size_t)dim];
  const float r3 = (float)res[rbase + 3u * (size_t)dim];

  const float* pp = post + (size_t)tok * 4u;
  const float* cp = comb + (size_t)tok * 16u;

  #pragma unroll
  for (int j = 0; j < 4; j++) {{
    float y = pp[j] * sv
            + cp[0 * 4 + j] * r0
            + cp[1 * 4 + j] * r1
            + cp[2 * 4 + j] * r2
            + cp[3 * 4 + j] * r3;
    out[rbase + (size_t)j * (size_t)dim] = clamp_f32_to_f16(y);
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(dim + 255) / 256, n_tok, 1]",
    description="Fused MoE 0..4 partial F32 merge + se_out + mHC post residual update (bit-exact)",
  )


def gen_hc_mean_tap_f16() -> KernelSpec:
  """`tap_out[t, out_col_offset + d] = f16(mean_{c=0..3} h[t, c, d])` (DSpark target tap for L37, L38, L39)."""
  kname = "hc_mean_tap_f16"
  sig, ksz = build_kernarg_signature([
    ("tap_out", "ptr_f16", "write"),
    ("h", "ptr_f16", "read"),
    ("n_tok", "i32", "scalar"),
    ("dim", "i32", "scalar"),
    ("out_stride", "i32", "scalar"),
    ("out_col_offset", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ tap_out,
    const half* __restrict__ h,
    int n_tok,
    int dim,
    int out_stride,
    int out_col_offset) {{
  const int d   = bid_x() * 256 + tid_x();
  const int tok = bid_y();
  if (tok >= n_tok || d >= dim) return;
  const size_t base = (size_t)tok * 4u * (size_t)dim + (size_t)d;
  float s = (float)h[base + 0u * (size_t)dim]
          + (float)h[base + 1u * (size_t)dim]
          + (float)h[base + 2u * (size_t)dim]
          + (float)h[base + 3u * (size_t)dim];
  tap_out[(size_t)tok * (size_t)out_stride + (size_t)(out_col_offset + d)] = clamp_f32_to_f16(s * 0.25f);
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(dim + 255) / 256, n_tok, 1]",
    description="DSpark tap: mean(h[T,4,D], dim=1) directly into main_hidden[T, out_stride] at out_col_offset",
  )


# =============================================================================
# 3. Engram Gated Residual Injection (`engram_gate_add_f16`)
# =============================================================================
def gen_engram_gate_add_f16() -> KernelSpec:
  """Exact `DSV41Engram` signed-sqrt sigmoid gate + value residual add across 4 mHC streams (safe in-place)."""
  kname = "engram_gate_add_f16"
  sig, ksz = build_kernarg_signature([
    ("h_out", "ptr_f16", "write"),
    ("h", "ptr_f16", "read"),
    ("kv", "ptr_f16", "read"),
    ("qw", "ptr_f32", "read"),
    ("kw", "ptr_f32", "read"),
    ("token_mask", "ptr_i32", "read"),
    ("n_tok", "i32", "scalar"),
    ("dim", "i32", "scalar"),
    ("use_mask", "i32", "scalar"),
    ("eps", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ h_out,
    const half* __restrict__ h,
    const half* __restrict__ kv,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const int* __restrict__ token_mask,
    int n_tok,
    int dim,
    int use_mask,
    float eps) {{
  SHARED_MEM float wh[8];
  SHARED_MEM float wk[8];
  SHARED_MEM float wd[8];
  SHARED_MEM float gate_s;

  const int c   = bid_x();  // 0..3
  const int tok = bid_y();
  if (c >= 4 || tok >= n_tok) return;
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;

  const size_t h_off = ((size_t)tok * 4u + (size_t)c) * (size_t)dim;
  const size_t kv_tok = (size_t)tok * 5u * (size_t)dim;
  const half* hp = h + h_off;
  const half* kp = kv + kv_tok + (size_t)c * (size_t)dim;
  const half* vp = kv + kv_tok + 4u * (size_t)dim;
  const float* qwp = qw + (size_t)c * (size_t)dim;
  const float* kwp = kw + (size_t)c * (size_t)dim;

  float sh = 0.0f, sk = 0.0f, sd = 0.0f;
  for (int i = tid; i < dim; i += 256) {{
    float hv = (float)hp[i];
    float kv_i = (float)kp[i];
    sh += hv * hv;
    sk += kv_i * kv_i;
    sd += hv * (qwp[i] * kwp[i]) * kv_i;
  }}
  sh = wave32_sum_f32(sh);
  sk = wave32_sum_f32(sk);
  sd = wave32_sum_f32(sd);
  if (lane == 0) {{
    wh[wave] = sh;
    wk[wave] = sk;
    wd[wave] = sd;
  }}
  WG_BARRIER();

  if (wave == 0) {{
    float th = wave32_sum_f32((lane < 8) ? wh[lane] : 0.0f);
    float tk = wave32_sum_f32((lane < 8) ? wk[lane] : 0.0f);
    float td = wave32_sum_f32((lane < 8) ? wd[lane] : 0.0f);
    if (lane == 0) {{
      float rstd = exact_rsqrtf(th / (float)dim + eps) * exact_rsqrtf(tk / (float)dim + eps);
      float dot = td * rstd * exact_rsqrtf((float)dim);
      float ad = (dot < 0.0f) ? -dot : dot;
      float mag = __builtin_sqrtf((ad > 1e-6f) ? ad : 1e-6f);
      float signed_v = (dot < 0.0f) ? -mag : mag;
      float g = exact_sigmoid(signed_v);
      if (use_mask && token_mask[tok] == 0) g = 0.0f;
      gate_s = g;
    }}
  }}
  WG_BARRIER();

  const float gate = gate_s;
  half* op = h_out + h_off;
  for (int i = tid; i < dim; i += 256) {{
    float y = (float)hp[i] + gate * (float)vp[i];
    op[i] = clamp_f32_to_f16(y);
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[4, n_tok, 1]",
    description="DSV41Engram gated residual injection (exact rstd, signed-sqrt sigmoid, in-place safe)",
  )


# =============================================================================
# 4. Interleaved Complex RoPE on Tail Dims (`rope_tail_f16`)
# =============================================================================
def gen_rope_tail_f16() -> KernelSpec:
  """In-place forward (`inverse=0`) or inverse (`inverse=1`) complex RoPE on last `rope_dim` dims of `[T, H, D]`."""
  kname = "rope_tail_f16"
  sig, ksz = build_kernarg_signature([
    ("x", "ptr_f16", "read_write"),
    ("cos_tbl", "ptr_f32", "read"),
    ("sin_tbl", "ptr_f32", "read"),
    ("pos_ids", "ptr_i32", "read"),
    ("n_tok", "i32", "scalar"),
    ("n_heads", "i32", "scalar"),
    ("head_dim", "i32", "scalar"),
    ("rope_dim", "i32", "scalar"),
    ("inverse", "i32", "scalar"),
  ])
  src = _PREAMBLE + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ x,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const int* __restrict__ pos_ids,
    int n_tok,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse) {{
  const int h    = bid_x();
  const int tok  = bid_y();
  const int lane = tid_x();
  if (h >= n_heads || tok >= n_tok) return;

  const int half_rd = rope_dim >> 1;
  const int nope_d  = head_dim - rope_dim;
  const int pos     = WAVE_UNIFORM(pos_ids[tok]);
  const float* cp   = cos_tbl + (size_t)pos * (size_t)half_rd;
  const float* sp   = sin_tbl + (size_t)pos * (size_t)half_rd;
  half* xp          = x + ((size_t)tok * (size_t)n_heads + (size_t)h) * (size_t)head_dim + (size_t)nope_d;

  for (int p = lane; p < half_rd; p += 32) {{
    const float re = (float)xp[2 * p + 0];
    const float im = (float)xp[2 * p + 1];
    const float c  = cp[p];
    const float s  = sp[p];
    float ore, oim;
    if (inverse) {{
      ore = re * c + im * s;
      oim = im * c - re * s;
    }} else {{
      ore = re * c - im * s;
      oim = re * s + im * c;
    }}
    xp[2 * p + 0] = clamp_f32_to_f16(ore);
    xp[2 * p + 1] = clamp_f32_to_f16(oim);
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[n_heads, n_tok, 1]",
    description="In-place forward/inverse interleaved RoPE on last rope_dim dims of f16[T,H,D] via pos_ids[T]",
  )


# =============================================================================
# 5. Sliding-Window KV Ring Scatter & Top-K Index Builder (`kv_ring_scatter_f16`)
# =============================================================================
def gen_kv_ring_scatter_f16() -> KernelSpec:
  """Scatter `kv[T, D]` into `window_kv_cache[win, D]` at `(start_pos+t)%win` + build `window_topk_idxs[T, win_k]`."""
  kname = "kv_ring_scatter_f16"
  sig, ksz = build_kernarg_signature([
    ("window_kv_cache", "ptr_f16", "write"),
    ("window_topk_idxs", "ptr_i32", "write"),
    ("kv", "ptr_f16", "read"),
    ("n_tok", "i32", "scalar"),
    ("start_pos", "i32", "scalar"),
    ("window_size", "i32", "scalar"),
    ("head_dim", "i32", "scalar"),
    ("win_k", "i32", "scalar"),
    ("write_idxs", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ window_kv_cache,
    int* __restrict__ window_topk_idxs,
    const half* __restrict__ kv,
    int n_tok,
    int start_pos,
    int window_size,
    int head_dim,
    int win_k,
    int write_idxs) {{
  const int col = bid_x() * 256 + tid_x();
  const int t   = bid_y();
  if (t >= n_tok) return;

  // 1. Ring scatter (only last min(n_tok, window_size) tokens write -> zero write races!)
  const int t_start = (n_tok > window_size) ? (n_tok - window_size) : 0;
  if (t >= t_start && col < head_dim) {{
    const int slot = (start_pos + t) % window_size;
    window_kv_cache[(size_t)slot * (size_t)head_dim + (size_t)col] =
        kv[(size_t)t * (size_t)head_dim + (size_t)col];
  }}

  // 2. Build window_topk_idxs[t, col] matching `get_window_topk_idxs`
  if (write_idxs && col < win_k) {{
    int val;
    if (start_pos == 0) {{
      const int base = (t - window_size + 1 > 0) ? (t - window_size + 1) : 0;
      const int idx  = base + col;
      val = (idx <= t) ? idx : -1;
    }} else {{
      const int pos    = start_pos + t;
      const int oldest = (pos % window_size) + 1;
      int slot = oldest + col;
      if (slot >= window_size) slot -= window_size;
      val = (slot <= pos) ? slot : -1;
    }}
    window_topk_idxs[(size_t)t * (size_t)win_k + (size_t)col] = val;
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[max((head_dim + 255) / 256, (win_k + 255) / 256), n_tok, 1]",
    description="Scatter kv[T,D] into ring cache[win,D] + build window_topk_idxs[T,win_k]",
  )


# =============================================================================
# 6. Compressor Ratio=2 Softmax Pooling + RMSNorm (`compressor_r2_pool_f16`)
# =============================================================================
def gen_compressor_r2_pool_f16() -> KernelSpec:
  """Exact `DSV41Compressor(ratio=2)` FP32 softmax pooling with `kv_state/score_state` carry-over + `RMSNorm(512)`."""
  kname = "compressor_r2_pool_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("kv_state", "ptr_f32", "read_write"),
    ("score_state", "ptr_f32", "read_write"),
    ("kv_in", "ptr_f32", "read"),
    ("score_in", "ptr_f32", "read"),
    ("norm_w", "ptr_f16", "read"),
    ("n_tok", "i32", "scalar"),
    ("start_pos", "i32", "scalar"),
    ("head_dim", "i32", "scalar"),
    ("eps", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    float* __restrict__ kv_state,
    float* __restrict__ score_state,
    const float* __restrict__ kv_in,
    const float* __restrict__ score_in,
    const half* __restrict__ norm_w,
    int n_tok,
    int start_pos,
    int head_dim,
    float eps) {{
  SHARED_MEM float wsum[8];
  const int g    = bid_x();
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;

  if (start_pos == 0) {{
    const int n_pairs = n_tok >> 1;
    const int rem     = n_tok & 1;
    if (g == n_pairs) {{
      // Trailing partial group -> store into state[0]
      if (rem) {{
        const int last_t = n_tok - 1;
        for (int d = tid; d < head_dim; d += 256) {{
          kv_state[d]    = kv_in[(size_t)last_t * (size_t)head_dim + (size_t)d];
          score_state[d] = score_in[(size_t)last_t * (size_t)head_dim + (size_t)d];
        }}
      }}
      return;
    }}
    if (g > n_pairs) return;

    const float* k0p = kv_in    + (size_t)(2 * g + 0) * (size_t)head_dim;
    const float* k1p = kv_in    + (size_t)(2 * g + 1) * (size_t)head_dim;
    const float* s0p = score_in + (size_t)(2 * g + 0) * (size_t)head_dim;
    const float* s1p = score_in + (size_t)(2 * g + 1) * (size_t)head_dim;

    // Pass 1: pool -> f16 round-trip (matches `self.norm(pooled.cast(orig_dtype))`), accumulate sq
    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += 256) {{
      const float s0 = s0p[d], s1 = s1p[d];
      const float m  = (s0 > s1) ? s0 : s1;
      const float e0 = exact_expf(s0 - m);
      const float e1 = exact_expf(s1 - m);
      const float p  = (k0p[d] * e0 + k1p[d] * e1) / (e0 + e1);
      const float ph = (float)clamp_f32_to_f16(p);
      out[(size_t)g * (size_t)head_dim + (size_t)d] = (half)ph;
      sq += ph * ph;
    }}
    sq = wave32_sum_f32(sq);
    if (lane == 0) wsum[wave] = sq;
    WG_BARRIER();
    if (wave == 0) {{
      float tot = wave32_sum_f32((lane < 8) ? wsum[lane] : 0.0f);
      if (lane == 0) wsum[0] = exact_rsqrtf(tot / (float)head_dim + eps);
    }}
    WG_BARRIER();
    const float rstd = wsum[0];
    for (int d = tid; d < head_dim; d += 256) {{
      float ph = (float)out[(size_t)g * (size_t)head_dim + (size_t)d];
      out[(size_t)g * (size_t)head_dim + (size_t)d] = clamp_f32_to_f16(ph * rstd * (float)norm_w[d]);
    }}
  }} else {{
    // Decode step (n_tok == 1, single WG g == 0)
    if (g != 0) return;
    const int slot = start_pos & 1;
    const int should_compress = ((start_pos + 1) & 1) == 0;
    for (int d = tid; d < head_dim; d += 256) {{
      kv_state[(size_t)slot * (size_t)head_dim + (size_t)d]    = kv_in[d];
      score_state[(size_t)slot * (size_t)head_dim + (size_t)d] = score_in[d];
    }}
    if (!should_compress) return;
    WG_BARRIER();

    const float* k0p = kv_state;
    const float* k1p = kv_state + (size_t)head_dim;
    const float* s0p = score_state;
    const float* s1p = score_state + (size_t)head_dim;
    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += 256) {{
      const float s0 = s0p[d], s1 = s1p[d];
      const float m  = (s0 > s1) ? s0 : s1;
      const float e0 = exact_expf(s0 - m);
      const float e1 = exact_expf(s1 - m);
      const float p  = (k0p[d] * e0 + k1p[d] * e1) / (e0 + e1);
      const float ph = (float)clamp_f32_to_f16(p);
      out[d] = (half)ph;
      sq += ph * ph;
    }}
    sq = wave32_sum_f32(sq);
    if (lane == 0) wsum[wave] = sq;
    WG_BARRIER();
    if (wave == 0) {{
      float tot = wave32_sum_f32((lane < 8) ? wsum[lane] : 0.0f);
      if (lane == 0) wsum[0] = exact_rsqrtf(tot / (float)head_dim + eps);
    }}
    WG_BARRIER();
    const float rstd = wsum[0];
    for (int d = tid; d < head_dim; d += 256) {{
      float ph = (float)out[d];
      out[d] = clamp_f32_to_f16(ph * rstd * (float)norm_w[d]);
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(n_tok / 2 + (n_tok % 2)) if start_pos == 0 else 1, 1, 1]",
    description="Compressor ratio=2 FP32 softmax pooling with kv_state/score_state carry-over + RMSNorm",
  )


# =============================================================================
# 7. Indexer Weights Scale, Dynamic Indexer Score, & Mask/Candidate/TopK
# =============================================================================
def gen_indexer_weights_scale_f16() -> KernelSpec:
  """`weights_out[t, h] = (x[t] . w_proj[h]) * scale` (`x: f16[T, 5120]`, `w_proj: f16[32, 5120]` -> `f32[T, 32]`)."""
  kname = "indexer_weights_scale_f16"
  sig, ksz = build_kernarg_signature([
    ("weights_out", "ptr_f32", "write"),
    ("x", "ptr_f16", "read"),
    ("w_proj", "ptr_f16", "read"),
    ("n_tok", "i32", "scalar"),
    ("n_heads", "i32", "scalar"),
    ("dim", "i32", "scalar"),
    ("scale", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ weights_out,
    const half* __restrict__ x,
    const half* __restrict__ w_proj,
    int n_tok,
    int n_heads,
    int dim,
    float scale) {{
  SHARED_MEM float wsum[8][8];
  const int h    = bid_x();
  const int tok0 = bid_y() * 8;
  if (h >= n_heads || tok0 >= n_tok) return;
  const int cnt  = ((n_tok - tok0) < 8) ? (n_tok - tok0) : 8;
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;

  const half* wp = w_proj + (size_t)h * (size_t)dim;
  const int n4 = dim >> 2;
  const int vec = ((dim & 3) == 0);

  if (cnt == 1) {{
    const half* xp = x + (size_t)tok0 * (size_t)dim;
    float acc = 0.0f;
    if (vec) {{
      for (int i = tid; i < n4; i += 256) {{
        const int off = i << 2;
        const half4 xv = *((const half4*)(xp + off));
        const half4 wv = *((const half4*)(wp + off));
        acc += (float)xv.x * (float)wv.x + (float)xv.y * (float)wv.y
             + (float)xv.z * (float)wv.z + (float)xv.w * (float)wv.w;
      }}
    }} else {{
      for (int i = tid; i < dim; i += 256) {{
        acc += (float)xp[i] * (float)wp[i];
      }}
    }}
    acc = wave32_sum_f32(acc);
    if (lane == 0) wsum[0][wave] = acc;
    WG_BARRIER();
    if (wave == 0) {{
      float tot = wave32_sum_f32((lane < 8) ? wsum[0][lane] : 0.0f);
      if (lane == 0) {{
        weights_out[(size_t)tok0 * (size_t)n_heads + (size_t)h] = tot * scale;
      }}
    }}
    return;
  }}

  float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  if (vec) {{
    for (int i = tid; i < n4; i += 256) {{
      const int off = i << 2;
      const half4 wv = *((const half4*)(wp + off));
      const float w0 = (float)wv.x, w1 = (float)wv.y, w2 = (float)wv.z, w3 = (float)wv.w;
      #pragma unroll
      for (int t = 0; t < 8; t++) {{
        if (t < cnt) {{
          const half4 xv = *((const half4*)(x + (size_t)(tok0 + t) * (size_t)dim + (size_t)off));
          acc[t] += (float)xv.x * w0 + (float)xv.y * w1 + (float)xv.z * w2 + (float)xv.w * w3;
        }}
      }}
    }}
  }} else {{
    for (int i = tid; i < dim; i += 256) {{
      const float wf = (float)wp[i];
      #pragma unroll
      for (int t = 0; t < 8; t++) {{
        if (t < cnt) {{
          acc[t] += (float)x[(size_t)(tok0 + t) * (size_t)dim + (size_t)i] * wf;
        }}
      }}
    }}
  }}
  #pragma unroll
  for (int t = 0; t < 8; t++) {{
    if (t < cnt) {{
      float a = wave32_sum_f32(acc[t]);
      if (lane == 0) wsum[t][wave] = a;
    }}
  }}
  WG_BARRIER();
  if (wave < cnt) {{
    float tot = wave32_sum_f32((lane < 8) ? wsum[wave][lane] : 0.0f);
    if (lane == 0) {{
      weights_out[(size_t)(tok0 + wave) * (size_t)n_heads + (size_t)h] = tot * scale;
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[n_heads, (n_tok + 7) / 8, 1]",
    description="Indexer head weights GEMV + scale (128^-0.5 * 32^-0.5 = 0.015625) -> f32[T,32], 8-tok batched",
  )


def gen_csa2_indexer_score_dyn_f16() -> KernelSpec:
  """Runtime `(M, N)` CSA2 Indexer score (`H=32, D=128`): `scores[m, t] = sum_h(relu(q[m,h] . k[t]) * w[m,h])`."""
  kname = "csa2_indexer_score_dyn_f16"
  sig, ksz = build_kernarg_signature([
    ("scores_out", "ptr_f32", "write"),
    ("q", "ptr_f16", "read"),
    ("k", "ptr_f16", "read"),
    ("w", "ptr_f32", "read"),
    ("M", "i32", "scalar"),
    ("N", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ scores_out,
    const half* __restrict__ q,
    const half* __restrict__ k,
    const float* __restrict__ w,
    int M,
    int N) {{
  SHARED_MEM half  q_lds[32][128];  // 8,192 B (2x CU occupancy vs float!)
  SHARED_MEM float w_lds[32];       // 128 B

  const int kv_blk = bid_x();
  const int m      = bid_y();
  if (m >= M) return;
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());

  const half* q_base  = q + (size_t)m * 4096u;
  const float* w_base = w + (size_t)m * 32u;
  #pragma unroll
  for (int h = 0; h < 4; h++) {{
    const int hh = wave * 4 + h;
    *((uint2*)(&q_lds[hh][lane * 4])) = *((const uint2*)(q_base + (size_t)hh * 128u + (size_t)(lane * 4)));
  }}
  if (wave == 0) w_lds[lane] = w_base[lane];
  WG_BARRIER();

  float* sc_row = scores_out + (size_t)m * (size_t)N;
  #pragma unroll
  for (int it = 0; it < 4; it++) {{
    const int t_pos = kv_blk * 32 + wave * 4 + it;
    if (t_pos < N) {{
      const uint2 kv = *((const uint2*)(k + (size_t)t_pos * 128u + (size_t)(lane * 4)));
      float acc = 0.0f;
      #pragma unroll 4
      for (int h = 0; h < 32; h++) {{
        const uint2 qv = *((const uint2*)(&q_lds[h][lane * 4]));
        float dot = fdot2_u32(qv.x, kv.x, 0.0f);
        dot = fdot2_u32(qv.y, kv.y, dot);
        dot = wave32_sum_f32(dot);
        if (dot > 0.0f) acc += dot * w_lds[h];
      }}
      if (lane == 0) sc_row[t_pos] = acc;
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(N + 31) / 32, M, 1]",
    description="Runtime-(M,N) CSA2 Indexer score (H=32, D=128): sum_h(relu(q_h.k_t)*w_h)",
  )


def gen_csa2_indexer_score_wmma_f16() -> KernelSpec:
  """RDNA3/RDNA4 WMMA (16x16x16 f16->f32) Runtime `(M, N)` CSA2 Indexer score (`H=32, D=128`) with 4-token `K` register reuse."""
  kname = "csa2_indexer_score_wmma_f16"
  sig, ksz = build_kernarg_signature([
    ("scores_out", "ptr_f32", "write"),
    ("q", "ptr_f16", "read"),
    ("k", "ptr_f16", "read"),
    ("w", "ptr_f32", "read"),
    ("M", "i32", "scalar"),
    ("N", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ scores_out,
    const half* __restrict__ q,
    const half* __restrict__ k,
    const float* __restrict__ w,
    int M,
    int N) {{
  // +8 half padding (= 16B = 4 LDS banks per row) eliminates 16-way ds_load_b128 bank conflicts!
  SHARED_MEM half  q_lds[32][136];  // 8,704 B
  SHARED_MEM float w_lds[32];       // 128 B

  const int kv_blk = bid_x();
  const int m0     = bid_y() * 4;
  if (m0 >= M) return;
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;

  const int t0    = kv_blk * 128 + wave * 16;
  const int t_pos = t0 + lane16;

  // Load K[t_pos, 0..127] ONCE into VGPRs and reuse across up to 4 query tokens!
  wmma_frag_t kf[8];
  if (t_pos < N) {{
    const half* k_ptr = k + (size_t)t_pos * 128u + (size_t)WMMA_K_OFF(half_w);
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {{
      kf[kt] = *((const wmma_frag_t*)(k_ptr + (size_t)(kt * 16)));
    }}
  }} else {{
    const wmma_frag_t zf = {{0}};
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) kf[kt] = zf;
  }}

  const int m_end = (m0 + 4 < M) ? (m0 + 4) : M;
  for (int m = m0; m < m_end; m++) {{
    const half* q_base  = q + (size_t)m * 4096u;
    const float* w_base = w + (size_t)m * 32u;
    #pragma unroll
    for (int h = 0; h < 4; h++) {{
      const int hh = wave * 4 + h;
      *((uint2*)(&q_lds[hh][lane * 4])) = *((const uint2*)(q_base + (size_t)hh * 128u + (size_t)(lane * 4)));
    }}
    if (wave == 0) w_lds[lane] = w_base[lane];
    WG_BARRIER();

    float8 acc0 = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    float8 acc1 = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    const int k_off = WMMA_K_OFF(half_w);
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {{
      const int kc = kt * 16 + k_off;
      wmma_frag_t af0 = *((const wmma_frag_t*)(&q_lds[lane16][kc]));
      wmma_frag_t af1 = *((const wmma_frag_t*)(&q_lds[16 + lane16][kc]));
      acc0 = WMMA_OP(af0, kf[kt], acc0);
      acc1 = WMMA_OP(af1, kf[kt], acc1);
    }}

    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      const int r0 = WMMA_Y_ROW(j, half_w);
      const float d0 = acc0[j];
      if (d0 > 0.0f) sum += d0 * w_lds[r0];
      const float d1 = acc1[j];
      if (d1 > 0.0f) sum += d1 * w_lds[16 + r0];
    }}
    sum += shfl_xor16(sum);
    if (half_w == 0 && t_pos < N) {{
      scores_out[(size_t)m * (size_t)N + (size_t)t_pos] = sum;
    }}
    WG_BARRIER();
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(N + 127) / 128, (M + 3) / 4, 1]",
    description="RDNA3/RDNA4 WMMA (16x16x16) runtime-(M,N) CSA2 Indexer score (H=32, D=128) with 4-token K register reuse",
  )


def gen_indexer_mask_candidate_topk() -> KernelSpec:
  """Exact GPU causal mask + L20 candidate block pre-filtering (pinning newest block `+inf`) + Top-K (`<=512`) sorted by position + offset!

  Modes:
    - `mode == 0`: normal indexer layer (L2, L8, L14) — causal mask + topk(K) sorted + offset
    - `mode == 1`: candidate source layer (L20) — causal mask + write `cand_mask[M, Tc]` (top `cand_topk_blocks` of size `cand_block_size`, pinning newest reachable block `+inf`) + topk(K) sorted + offset
    - `mode == 2`: candidate consumer layer (L24, L28, L32, L36) — causal mask + apply `cand_mask[M, Tc]` + topk(K) sorted + offset
  """
  kname = "indexer_mask_candidate_topk"
  sig, ksz = build_kernarg_signature([
    ("out_idxs", "ptr_i32", "write"),
    ("scores", "ptr_f32", "read_write"),
    ("cand_mask", "ptr_u8", "read_write"),
    ("M", "i32", "scalar"),
    ("Tc", "i32", "scalar"),
    ("start_pos", "i32", "scalar"),
    ("ratio", "i32", "scalar"),
    ("index_topk", "i32", "scalar"),
    ("offset", "i32", "scalar"),
    ("mode", "i32", "scalar"),
    ("cand_topk_blocks", "i32", "scalar"),
    ("cand_block_size", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    int* __restrict__ out_idxs,
    float* __restrict__ scores,
    uint8_t* __restrict__ cand_mask,
    int M,
    int Tc,
    int start_pos,
    int ratio,
    int index_topk,
    int offset,
    int mode,
    int cand_topk_blocks,
    int cand_block_size) {{
  SHARED_MEM unsigned int hist[8][256];
  SHARED_MEM int          sel_idxs[512];
  SHARED_MEM unsigned int s_prefix;
  SHARED_MEM unsigned int s_rem_k;
  SHARED_MEM unsigned int s_cnt;

  const int m = bid_x();
  if (m >= M || Tc <= 0 || index_topk <= 0) return;
  const int tid  = tid_x();
  const int wave = WAVE_UNIFORM(tid >> 5);
  const int lane = tid & 31;

  const int cl_raw = (start_pos >= 0) ? ((start_pos + m + 1) / ratio) : Tc;
  const int cl     = (cl_raw < Tc) ? cl_raw : Tc;
  const int topk = (index_topk < Tc) ? index_topk : Tc;
  float* sc      = scores + (size_t)m * (size_t)Tc;
  uint8_t* cm    = cand_mask + (size_t)m * (size_t)Tc;
  int* oi        = out_idxs + (size_t)m * (size_t)topk;
  const float neg_inf = __builtin_bit_cast(float, 0xff800000u);
  const float pos_inf = __builtin_bit_cast(float, 0x7f800000u);
  const unsigned int neg_inf_ord = float_to_ord(neg_inf);

  // 1. Causal mask (+ candidate consumer mask for mode == 2)
  for (int j = tid; j < Tc; j += 256) {{
    if (j >= cl || (mode == 2 && cm[j] == 0)) {{
      sc[j] = neg_inf;
    }}
  }}
  WG_BARRIER();

  // 2. Candidate source block pre-filtering (mode == 1, e.g. L20)
  if (mode == 1) {{
    const int num_blocks = (Tc + cand_block_size - 1) / cand_block_size;
    const int last_blk   = (cl > 0) ? ((cl - 1) / cand_block_size) : -1;
    const int k_blk      = (cand_topk_blocks < num_blocks) ? cand_topk_blocks : num_blocks;

    if (num_blocks <= cand_topk_blocks) {{
      // Fast path (Tc <= 16384 for prod 2048*8): every block with score > -inf is kept!
      for (int b = tid; b < num_blocks; b += 256) {{
        const int j0 = b * cand_block_size;
        const int j1 = (j0 + cand_block_size < Tc) ? (j0 + cand_block_size) : Tc;
        uint8_t keep = 0;
        if (b == last_blk) {{
          keep = 1;
        }} else {{
          for (int j = j0; j < j1; j++) {{
            if (sc[j] > neg_inf) {{ keep = 1; break; }}
          }}
        }}
        for (int j = j0; j < j1; j++) cm[j] = keep;
      }}
      WG_BARRIER();
    }} else {{
      // General path (num_blocks > cand_topk_blocks): exact 4-pass 8-bit MSB radix select!
      if (tid == 0) {{ s_prefix = 0u; s_rem_k = (unsigned int)k_blk; }}
      WG_BARRIER();

      for (int pass = 0; pass < 4; pass++) {{
        #pragma unroll
        for (int w = 0; w < 8; w++) hist[w][tid] = 0u;
        WG_BARRIER();
        const unsigned int shift = (unsigned int)(24 - pass * 8);
        const unsigned int mask  = (pass == 0) ? 0u : (0xffffffffu << (shift + 8u));
        const unsigned int pref  = s_prefix;

        for (int base = 0; base < num_blocks; base += 256) {{
          const int b = base + tid;
          int match = 0;
          unsigned int bin = 0u;
          if (b < num_blocks) {{
            float bmax;
            if (b == last_blk) {{
              bmax = pos_inf;
            }} else {{
              bmax = neg_inf;
              const int j0 = b * cand_block_size;
              const int j1 = (j0 + cand_block_size < Tc) ? (j0 + cand_block_size) : Tc;
              for (int j = j0; j < j1; j++) {{
                if (sc[j] > bmax) bmax = sc[j];
              }}
            }}
            const unsigned int ord = float_to_ord(bmax);
            match = ((ord & mask) == pref);
            bin   = (ord >> shift) & 255u;
          }}
          const unsigned int m_mask = (unsigned int)__builtin_amdgcn_ballot_w32(match);
          if (m_mask != 0u) {{
            const int fl = __builtin_ctz(m_mask);
            const unsigned int b0 = (unsigned int)__builtin_amdgcn_ds_bpermute(fl << 2, (int)bin);
            const unsigned int eq0 = (unsigned int)__builtin_amdgcn_ballot_w32(match && bin == b0);
            if (lane == fl) hist[wave][b0] += (unsigned int)__builtin_popcount(eq0);
            if (match && bin != b0) {{
              __atomic_fetch_add(&hist[wave][bin], 1u, __ATOMIC_RELAXED);
            }}
          }}
        }}
        WG_BARRIER();
        hist[0][tid] = hist[0][tid] + hist[1][tid] + hist[2][tid] + hist[3][tid]
                     + hist[4][tid] + hist[5][tid] + hist[6][tid] + hist[7][tid];
        WG_BARRIER();

        if (tid == 0) {{
          unsigned int rem = s_rem_k;
          unsigned int chosen = 0u;
          for (int bin = 255; bin >= 0; bin--) {{
            unsigned int c = hist[0][bin];
            if (rem <= c) {{
              chosen = (unsigned int)bin;
              break;
            }}
            rem -= c;
          }}
          s_prefix = pref | (chosen << shift);
          s_rem_k  = rem;
        }}
        WG_BARRIER();
      }}

      const unsigned int thresh = s_prefix;
      if (tid == 0) s_cnt = 0u;
      WG_BARRIER();

      // Write cand_mask: blocks with ord > thresh (and > -inf) definitely kept; ord == thresh take s_rem_k ties
      for (int b = tid; b < num_blocks; b += 256) {{
        float bmax;
        if (b == last_blk) {{
          bmax = pos_inf;
        }} else {{
          bmax = neg_inf;
          const int j0 = b * cand_block_size;
          const int j1 = (j0 + cand_block_size < Tc) ? (j0 + cand_block_size) : Tc;
          for (int j = j0; j < j1; j++) {{
            if (sc[j] > bmax) bmax = sc[j];
          }}
        }}
        const unsigned int ord = float_to_ord(bmax);
        uint8_t keep = 0;
        if (ord > neg_inf_ord) {{
          if (ord > thresh) {{
            keep = 1;
          }} else if (ord == thresh) {{
            unsigned int slot = __atomic_fetch_add(&s_cnt, 1u, __ATOMIC_RELAXED);
            if (slot < s_rem_k) keep = 1;
          }}
        }}
        const int j0 = b * cand_block_size;
        const int j1 = (j0 + cand_block_size < Tc) ? (j0 + cand_block_size) : Tc;
        for (int j = j0; j < j1; j++) cm[j] = keep;
      }}
      WG_BARRIER();
    }}
  }}

  // 3. Top-K (topk <= 512) + Sort ascending by position + offset
  if (Tc <= index_topk) {{
    // Fast path: all Tc positions are selected and ALREADY sorted!
    for (int i = tid; i < topk; i += 256) {{
      oi[i] = (i < cl) ? (i + offset) : -1;
    }}
    return;
  }}

  // 4-pass 8-bit MSB radix-select over sc[0..Tc-1] for topk-th largest float_to_ord(sc[j])
  if (tid == 0) {{ s_prefix = 0u; s_rem_k = (unsigned int)topk; }}
  WG_BARRIER();

  for (int pass = 0; pass < 4; pass++) {{
    #pragma unroll
    for (int w = 0; w < 8; w++) hist[w][tid] = 0u;
    WG_BARRIER();
    const unsigned int shift = (unsigned int)(24 - pass * 8);
    const unsigned int mask  = (pass == 0) ? 0u : (0xffffffffu << (shift + 8u));
    const unsigned int pref  = s_prefix;

    for (int base = 0; base < Tc; base += 256) {{
      const int j = base + tid;
      int match = 0;
      unsigned int bin = 0u;
      if (j < Tc) {{
        const unsigned int ord = float_to_ord(sc[j]);
        match = ((ord & mask) == pref);
        bin   = (ord >> shift) & 255u;
      }}
      const unsigned int m_mask = (unsigned int)__builtin_amdgcn_ballot_w32(match);
      if (m_mask != 0u) {{
        const int fl = __builtin_ctz(m_mask);
        const unsigned int b0 = (unsigned int)__builtin_amdgcn_ds_bpermute(fl << 2, (int)bin);
        const unsigned int eq0 = (unsigned int)__builtin_amdgcn_ballot_w32(match && bin == b0);
        if (lane == fl) hist[wave][b0] += (unsigned int)__builtin_popcount(eq0);
        if (match && bin != b0) {{
          __atomic_fetch_add(&hist[wave][bin], 1u, __ATOMIC_RELAXED);
        }}
      }}
    }}
    WG_BARRIER();
    hist[0][tid] = hist[0][tid] + hist[1][tid] + hist[2][tid] + hist[3][tid]
                 + hist[4][tid] + hist[5][tid] + hist[6][tid] + hist[7][tid];
    WG_BARRIER();

    if (tid == 0) {{
      unsigned int rem = s_rem_k;
      unsigned int chosen = 0u;
      for (int bin = 255; bin >= 0; bin--) {{
        unsigned int c = hist[0][bin];
        if (rem <= c) {{
          chosen = (unsigned int)bin;
          break;
        }}
        rem -= c;
      }}
      s_prefix = pref | (chosen << shift);
      s_rem_k  = rem;
    }}
    WG_BARRIER();
  }}

  const unsigned int thresh = s_prefix;
  if (tid == 0) s_cnt = 0u;
  sel_idxs[tid]       = 0x7fffffff;
  sel_idxs[tid + 256] = 0x7fffffff;
  WG_BARRIER();

  // Gather strictly-greater first
  for (int j = tid; j < Tc; j += 256) {{
    if (float_to_ord(sc[j]) > thresh) {{
      unsigned int pos = __atomic_fetch_add(&s_cnt, 1u, __ATOMIC_RELAXED);
      if (pos < (unsigned int)topk) sel_idxs[pos] = j;
    }}
  }}
  WG_BARRIER();

  // Gather exact ties up to topk
  for (int j = tid; j < Tc; j += 256) {{
    if (float_to_ord(sc[j]) == thresh) {{
      unsigned int pos = __atomic_fetch_add(&s_cnt, 1u, __ATOMIC_RELAXED);
      if (pos < (unsigned int)topk) sel_idxs[pos] = j;
    }}
  }}
  WG_BARRIER();

  // Bitonic sort sel_idxs[0..511] ascending (256 threads x 1 compare-swap/step = 45 steps in LDS!)
  for (int k = 2; k <= 512; k <<= 1) {{
    for (int j = k >> 1; j > 0; j >>= 1) {{
      const int idx_lo = ((tid / j) * (j << 1)) + (tid & (j - 1));
      const int idx_hi = idx_lo + j;
      const int a = sel_idxs[idx_lo];
      const int b = sel_idxs[idx_hi];
      const int dir = (idx_lo & k) == 0;
      if ((a > b) == dir) {{
        sel_idxs[idx_lo] = b;
        sel_idxs[idx_hi] = a;
      }}
      WG_BARRIER();
    }}
  }}

  // Write position-sorted output indices with causal validity check and window offset
  for (int i = tid; i < topk; i += 256) {{
    const int idx = sel_idxs[i];
    oi[i] = (idx < cl) ? (idx + offset) : -1;
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[M, 1, 1]",
    description="Causal mask + L20 candidate blocks (pin newest +inf) + exact radix Top-K (<=512) + bitonic position sort",
  )


# =============================================================================
# 8. Dynamic Zero-Copy Dual-KV CSA2 Sparse Attention (`c1`, `split`, `combine`)
# =============================================================================
def gen_csa2_sparse_attn_dyn(*, split_c_mode: bool = False, H: int = 64, D: int = 512) -> KernelSpec:
  """Runtime `(M, win_N, comp_N, topk)` CSA2 Sparse Attention with zero-copy dual KV (`kv_win` + `kv_comp`).

  Pass `kv_comp = kv_win, comp_N = 0` for single-buffer window-only attention.
  For compressed layers: `kv_win = window_kv [win_N, 512]`, `kv_comp = compress_kv [comp_N, 512]`.
  For DSpark: `kv_win = window_kv_cache [128, 512]`, `kv_comp = draft_kv [5, 512]`.
  """
  sc = D ** -0.5
  log2e = 1.4426950408889634
  ln2 = 0.6931471805599453
  sc2 = sc * log2e
  if not split_c_mode:
    kname = "csa2_sparse_attn_dyn_c1_f16"
    sig, ksz = build_kernarg_signature([
      ("o_out", "ptr_f16", "write"),
      ("q", "ptr_f16", "read"),
      ("kv_win", "ptr_f16", "read"),
      ("kv_comp", "ptr_f16", "read"),
      ("attn_sink", "ptr_f32", "read"),
      ("topk_idxs", "ptr_i32", "read"),
      ("M", "i32", "scalar"),
      ("win_N", "i32", "scalar"),
      ("comp_N", "i32", "scalar"),
      ("topk", "i32", "scalar"),
    ])
    params = """    half* __restrict__ o_out,
    const half* __restrict__ q,
    const half* __restrict__ kv_win,
    const half* __restrict__ kv_comp,
    const float* __restrict__ attn_sink,
    const int* __restrict__ topk_idxs,
    int M,
    int win_N,
    int comp_N,
    int topk"""
    loop_hdr = "for (int blk = 0; blk < n_blks; blk++)"
    epilogue = f"""  const float sink2 = attn_sink[h] * {log2e:.10e}f;
  const float m_fin = (l_reg > 0.0f) ? ((m_reg > sink2) ? m_reg : sink2) : sink2;
  const float alpha = (l_reg > 0.0f) ? fast_exp2(m_reg - m_fin) : 0.0f;
  const float denom = l_reg * alpha + fast_exp2(sink2 - m_fin);
  const float inv_l = (l_reg > 0.0f && denom > 0.0f) ? (alpha / denom) : 0.0f;
  const size_t o_base = ((size_t)m * {H}u + (size_t)h) * 512u;
  #pragma unroll
  for (int g = 0; g < 4; g++) {{
    const int d0 = g * 128 + lane * 4;
    h2_t* dst = (h2_t*)(o_out + o_base + (size_t)d0);
    dst[0] = pack_f2_h2(o_acc[g * 4 + 0] * inv_l, o_acc[g * 4 + 1] * inv_l);
    dst[1] = pack_f2_h2(o_acc[g * 4 + 2] * inv_l, o_acc[g * 4 + 3] * inv_l);
  }}"""
    grid_rule = f"[{H // 8}, 1, M]"
    desc = "Runtime-(M,win_N,comp_N,topk) fused C=1 CSA2 sparse attention (H=64, D=512, 4-KV block softmax + fast_exp2)"
  else:
    kname = "csa2_sparse_attn_dyn_split_f16"
    sig, ksz = build_kernarg_signature([
      ("part_o", "ptr_f32", "write"),
      ("part_ml", "ptr_f32", "write"),
      ("q", "ptr_f16", "read"),
      ("kv_win", "ptr_f16", "read"),
      ("kv_comp", "ptr_f16", "read"),
      ("topk_idxs", "ptr_i32", "read"),
      ("M", "i32", "scalar"),
      ("win_N", "i32", "scalar"),
      ("comp_N", "i32", "scalar"),
      ("topk", "i32", "scalar"),
      ("split_c", "i32", "scalar"),
    ])
    params = """    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const half* __restrict__ q,
    const half* __restrict__ kv_win,
    const half* __restrict__ kv_comp,
    const int* __restrict__ topk_idxs,
    int M,
    int win_N,
    int comp_N,
    int topk,
    int split_c"""
    loop_hdr = "for (int blk = cs; blk < n_blks; blk += split_c)"
    epilogue = f"""  const size_t ml_base = (((size_t)m * {H}u + (size_t)h) * (size_t)split_c + (size_t)cs) * 2u;
  if (lane == 0) {{ part_ml[ml_base + 0] = (l_reg > 0.0f) ? (m_reg * {ln2:.10e}f) : -1.0e30f; part_ml[ml_base + 1] = l_reg; }}
  const size_t po_base = (((size_t)m * {H}u + (size_t)h) * (size_t)split_c + (size_t)cs) * 512u;
  #pragma unroll
  for (int g = 0; g < 4; g++) {{
    const int d0 = g * 128 + lane * 4;
    *((float4*)(part_o + po_base + (size_t)d0)) = (float4){{
      o_acc[g * 4 + 0], o_acc[g * 4 + 1], o_acc[g * 4 + 2], o_acc[g * 4 + 3],
    }};
  }}"""
    grid_rule = f"[{H // 8}, split_c, M]"
    desc = "Runtime-(M,win_N,comp_N,topk,split_c) Split-K CSA2 sparse attention (H=64, D=512, 4-KV block softmax + fast_exp2)"

  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
{params}) {{
  SHARED_MEM half kv_lds[4][512];  // 4,096 B (shared across 8 Q heads -> max occupancy!)

  const int h_grp = bid_x();
  const int cs    = bid_y();
  const int m     = bid_z();
  if (m >= M) return;
  const int lane  = tid_x();
  const int wave  = WAVE_UNIFORM(tid_y());
  const int tid   = wave * 32 + lane;
  const int h     = h_grp * 8 + wave;
  const int ld_d  = tid * 2;
  const int tot_N = win_N + comp_N;

  const half* q_ptr = q + ((size_t)m * {H}u + (size_t)h) * 512u;
  h2_t q_h2[8];
  #pragma unroll
  for (int g = 0; g < 4; g++) {{
    const int d0 = g * 128 + lane * 4;
    const uint2 qv = *((const uint2*)(q_ptr + d0));
    q_h2[g * 2 + 0] = qv.x;
    q_h2[g * 2 + 1] = qv.y;
  }}

  float o_acc[16] = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
  float m_reg = -1.0e30f;
  float l_reg = 0.0f;

  const int* idx_row = topk_idxs + (size_t)m * (size_t)topk;
  const int n_blks   = (topk + 3) >> 2;

  #pragma nounroll
  {loop_hdr} {{
    const int s0 = blk * 4;
    const int i0 = (s0 + 0 < topk) ? WAVE_UNIFORM(idx_row[s0 + 0]) : -1;
    const int i1 = (s0 + 1 < topk) ? WAVE_UNIFORM(idx_row[s0 + 1]) : -1;
    const int i2 = (s0 + 2 < topk) ? WAVE_UNIFORM(idx_row[s0 + 2]) : -1;
    const int i3 = (s0 + 3 < topk) ? WAVE_UNIFORM(idx_row[s0 + 3]) : -1;
    const int iv[4] = {{i0, i1, i2, i3}};

    // Load 4 KV vectors cooperatively (0 idx_lds, 0 pre-barrier!)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      const int idx_j = iv[j];
      if (idx_j >= 0 && idx_j < tot_N) {{
        const half* src_k = (idx_j < win_N)
            ? (kv_win  + (size_t)idx_j * 512u + (size_t)ld_d)
            : (kv_comp + (size_t)(idx_j - win_N) * 512u + (size_t)ld_d);
        *((h2_t*)(&kv_lds[j][ld_d])) = *((const h2_t*)(src_k));
      }}
    }}
    WG_BARRIER();

    // Pass 1: compute all 4 Q.K dots (in log2 scale) -> 1 block max -> 1 single o_acc rescale per 4 KV!
    float dots[4];
    float m_blk = m_reg;
    int any_v = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      const int idx_j = iv[j];
      if (idx_j >= 0 && idx_j < tot_N) {{
        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; g++) {{
          const uint2 kv4 = *((const uint2*)(&kv_lds[j][g * 128 + lane * 4]));
          dot = fdot2_u32(q_h2[g * 2 + 0], kv4.x, dot);
          dot = fdot2_u32(q_h2[g * 2 + 1], kv4.y, dot);
        }}
        dot = wave32_sum_f32(dot) * {sc2:.10e}f;
        dots[j] = dot;
        if (dot > m_blk) m_blk = dot;
        any_v = 1;
      }} else {{
        dots[j] = -1.0e30f;
      }}
    }}

    if (any_v) {{
      const float alpha = (l_reg > 0.0f) ? fast_exp2(m_reg - m_blk) : 0.0f;
      if (l_reg > 0.0f) {{
        #pragma unroll
        for (int k = 0; k < 16; k++) o_acc[k] *= alpha;
        l_reg *= alpha;
      }}
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        const int idx_j = iv[j];
        if (idx_j >= 0 && idx_j < tot_N) {{
          const float pv = fast_exp2(dots[j] - m_blk);
          l_reg += pv;
          #pragma unroll
          for (int g = 0; g < 4; g++) {{
            const half4 kh = __builtin_bit_cast(half4, *((const uint2*)(&kv_lds[j][g * 128 + lane * 4])));
            o_acc[g * 4 + 0] += pv * (float)kh.x;
            o_acc[g * 4 + 1] += pv * (float)kh.y;
            o_acc[g * 4 + 2] += pv * (float)kh.z;
            o_acc[g * 4 + 3] += pv * (float)kh.w;
          }}
        }}
      }}
      m_reg = m_blk;
    }}
    WG_BARRIER();
  }}

{epilogue}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=grid_rule,
    description=desc,
  )


def gen_csa2_sparse_attn_wmma(*, split_c_mode: bool = False, H: int = 64, D: int = 512) -> KernelSpec:
  """RDNA3/RDNA4 WMMA (16x16x16) CSA2 Sparse Attention: 16 Q heads x 16 KV positions per tile,
  8 waves partition D=512 (64 cols/wave), Q kept in registers, 40 iterations for topk=640, 0 wave32_sum!"""
  sc = D ** -0.5
  log2e = 1.4426950408889634
  ln2 = 0.6931471805599453
  sc2 = sc * log2e
  if not split_c_mode:
    kname = "csa2_sparse_attn_wmma_c1_f16"
    sig, ksz = build_kernarg_signature([
      ("o_out", "ptr_f16", "write"),
      ("q", "ptr_f16", "read"),
      ("kv_win", "ptr_f16", "read"),
      ("kv_comp", "ptr_f16", "read"),
      ("attn_sink", "ptr_f32", "read"),
      ("topk_idxs", "ptr_i32", "read"),
      ("M", "i32", "scalar"),
      ("win_N", "i32", "scalar"),
      ("comp_N", "i32", "scalar"),
      ("topk", "i32", "scalar"),
    ])
    params = """    half* __restrict__ o_out,
    const half* __restrict__ q,
    const half* __restrict__ kv_win,
    const half* __restrict__ kv_comp,
    const float* __restrict__ attn_sink,
    const int* __restrict__ topk_idxs,
    int M,
    int win_N,
    int comp_N,
    int topk"""
    loop_hdr = "for (int blk = 0; blk < n_blks; blk++)"
    epilogue = f"""  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    const int hl = WMMA_Y_ROW(j, half_w);
    const int h  = h0 + hl;
    const float mr = m_lds[hl];
    const float lr = l_lds[hl];
    const float sink2 = attn_sink[h] * {log2e:.10e}f;
    const float m_fin = (lr > 0.0f) ? ((mr > sink2) ? mr : sink2) : sink2;
    const float alpha = (lr > 0.0f) ? fast_exp2(mr - m_fin) : 0.0f;
    const float denom = lr * alpha + fast_exp2(sink2 - m_fin);
    const float inv_l = (lr > 0.0f && denom > 0.0f) ? (alpha / denom) : 0.0f;
    const size_t o_base = ((size_t)m * {H}u + (size_t)h) * 512u + (size_t)d_base + (size_t)lane16;
    #pragma unroll
    for (int dc = 0; dc < 4; dc++) {{
      o_out[o_base + (size_t)(dc * 16)] = (half)(o_acc[dc][j] * inv_l);
    }}
  }}"""
    grid_rule = f"[{H // 16}, 1, M]"
    desc = "RDNA3/RDNA4 WMMA (16x16x16) fused C=1 CSA2 sparse attention (H=64, D=512, 16 heads/WG)"
  else:
    kname = "csa2_sparse_attn_wmma_split_f16"
    sig, ksz = build_kernarg_signature([
      ("part_o", "ptr_f32", "write"),
      ("part_ml", "ptr_f32", "write"),
      ("q", "ptr_f16", "read"),
      ("kv_win", "ptr_f16", "read"),
      ("kv_comp", "ptr_f16", "read"),
      ("topk_idxs", "ptr_i32", "read"),
      ("M", "i32", "scalar"),
      ("win_N", "i32", "scalar"),
      ("comp_N", "i32", "scalar"),
      ("topk", "i32", "scalar"),
      ("split_c", "i32", "scalar"),
    ])
    params = """    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const half* __restrict__ q,
    const half* __restrict__ kv_win,
    const half* __restrict__ kv_comp,
    const int* __restrict__ topk_idxs,
    int M,
    int win_N,
    int comp_N,
    int topk,
    int split_c"""
    loop_hdr = "for (int blk = cs; blk < n_blks; blk += split_c)"
    epilogue = f"""  if (wave == 0 && lane < 16) {{
    const int h = h0 + lane;
    const float lr = l_lds[lane];
    const size_t ml_base = (((size_t)m * {H}u + (size_t)h) * (size_t)split_c + (size_t)cs) * 2u;
    part_ml[ml_base + 0] = (lr > 0.0f) ? (m_lds[lane] * {ln2:.10e}f) : -1.0e30f;
    part_ml[ml_base + 1] = lr;
  }}
  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    const int hl = WMMA_Y_ROW(j, half_w);
    const int h  = h0 + hl;
    const size_t po_base = (((size_t)m * {H}u + (size_t)h) * (size_t)split_c + (size_t)cs) * 512u + (size_t)d_base + (size_t)lane16;
    #pragma unroll
    for (int dc = 0; dc < 4; dc++) {{
      part_o[po_base + (size_t)(dc * 16)] = o_acc[dc][j];
    }}
  }}"""
    grid_rule = f"[{H // 16}, split_c, M]"
    desc = "RDNA3/RDNA4 WMMA (16x16x16) Split-K CSA2 sparse attention (H=64, D=512, 16 heads/WG)"

  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
{params}) {{
  SHARED_MEM half  kv_lds[16][520];   // 16,640 B (+8 half pad = 0 bank conflicts on ds_load_b128!)
  SHARED_MEM float s_lds[8][16][16];  // 8,192 B
  SHARED_MEM half  p_lds[16][24];     // 768 B (+8 half pad = 0 bank conflicts!)
  SHARED_MEM float m_lds[16];
  SHARED_MEM float l_lds[16];
  SHARED_MEM float alpha_lds[16];

  const int h_grp  = bid_x();
  const int cs     = bid_y();
  const int m      = bid_z();
  if (m >= M) return;
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int tid    = wave * 32 + lane;
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int h0     = h_grp * 16;
  const int d_base = wave * 64;
  const int tot_N  = win_N + comp_N;
  const int ko     = WMMA_K_OFF(half_w);

  // Load Q[h0..h0+15, d_base..d_base+63] ONCE into registers!
  const half* q_ptr = q + ((size_t)m * {H}u + (size_t)(h0 + lane16)) * 512u + (size_t)d_base + (size_t)ko;
  wmma_frag_t qf[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) {{
    qf[k] = *((const wmma_frag_t*)(q_ptr + (size_t)(k * 16)));
  }}

  float8 o_acc[4];
  #pragma unroll
  for (int dc = 0; dc < 4; dc++) {{
    o_acc[dc] = (float8){{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  }}

  if (tid < 16) {{
    m_lds[tid] = -1.0e30f;
    l_lds[tid] = 0.0f;
  }}
  WG_BARRIER();

  const int* idx_row = topk_idxs + (size_t)m * (size_t)topk;
  const int n_blks   = (topk + 15) >> 4;
  const int p_sub    = tid >> 6;          // 0..3
  const int d8       = (tid & 63) * 8;    // 0..504 (16B aligned)

  #pragma nounroll
  {loop_hdr} {{
    const int s0 = blk * 16;
    // 1. Cooperative coalesced uint4 load of 16 KV vectors into kv_lds[16][520]
    #pragma unroll
    for (int g = 0; g < 4; g++) {{
      const int p     = g * 4 + p_sub;
      const int sp_i  = s0 + p;
      const int idx_p = (sp_i < topk) ? idx_row[sp_i] : -1;
      uint4 v = {{0u, 0u, 0u, 0u}};
      if (idx_p >= 0 && idx_p < tot_N) {{
        const half* src_k = (idx_p < win_N)
            ? (kv_win  + (size_t)idx_p * 512u + (size_t)d8)
            : (kv_comp + (size_t)(idx_p - win_N) * 512u + (size_t)d8);
        v = *((const uint4*)(src_k));
      }}
      *((uint4*)(&kv_lds[p][d8])) = v;
    }}
    WG_BARRIER();

    // 2. Phase A: Q[16, 64] @ K[16, 64]^T per wave (4 WMMA ops!)
    float8 s_part = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    #pragma unroll
    for (int k = 0; k < 4; k++) {{
      wmma_frag_t kf = *((const wmma_frag_t*)(&kv_lds[lane16][d_base + k * 16 + ko]));
      s_part = WMMA_OP(qf[k], kf, s_part);
    }}
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      s_lds[wave][WMMA_Y_ROW(j, half_w)][lane16] = s_part[j];
    }}
    WG_BARRIER();

    // 3. Phase B: 256 threads = 16 heads x 16 positions online softmax in registers!
    const int hl_b    = wave * 2 + half_w;
    const int p_b     = lane16;
    const int sp_b    = s0 + p_b;
    const int idx_b   = (sp_b < topk) ? idx_row[sp_b] : -1;
    const int valid_b = (idx_b >= 0 && idx_b < tot_N);
    float score = -1.0e30f;
    if (valid_b) {{
      score = (s_lds[0][hl_b][p_b] + s_lds[1][hl_b][p_b] + s_lds[2][hl_b][p_b] + s_lds[3][hl_b][p_b]
             + s_lds[4][hl_b][p_b] + s_lds[5][hl_b][p_b] + s_lds[6][hl_b][p_b] + s_lds[7][hl_b][p_b]) * {sc2:.10e}f;
    }}
    float m_cur = score;
    float ov;
    ov = shfl_xor1(m_cur); if (ov > m_cur) m_cur = ov;
    ov = shfl_xor2(m_cur); if (ov > m_cur) m_cur = ov;
    ov = shfl_xor4(m_cur); if (ov > m_cur) m_cur = ov;
    ov = shfl_xor8(m_cur); if (ov > m_cur) m_cur = ov;

    const float m_old = m_lds[hl_b];
    const float l_old = l_lds[hl_b];
    const int has_any = (m_cur > -1.0e29f);
    const float m_new = (m_cur > m_old) ? m_cur : m_old;
    const float alpha = (has_any && l_old > 0.0f) ? fast_exp2(m_old - m_new) : 1.0f;
    const float pv    = (valid_b && has_any) ? fast_exp2(score - m_new) : 0.0f;

    float l_blk = pv;
    l_blk += shfl_xor1(l_blk);
    l_blk += shfl_xor2(l_blk);
    l_blk += shfl_xor4(l_blk);
    l_blk += shfl_xor8(l_blk);

    p_lds[hl_b][p_b] = (half)pv;
    if (p_b == 0) {{
      alpha_lds[hl_b] = has_any ? ((l_old > 0.0f) ? alpha : 0.0f) : 1.0f;
      if (has_any) {{
        m_lds[hl_b] = m_new;
        l_lds[hl_b] = l_old * alpha + l_blk;
      }}
    }}
    WG_BARRIER();

    // 4. Phase C: O = alpha * O + P[16, 16] @ V[16, 64] (4 WMMA ops per wave!)
    float al_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) al_reg[j] = alpha_lds[WMMA_Y_ROW(j, half_w)];
    #pragma unroll
    for (int dc = 0; dc < 4; dc++) {{
      #pragma unroll
      for (int j = 0; j < 8; j++) o_acc[dc][j] *= al_reg[j];
    }}

    wmma_frag_t pf = *((const wmma_frag_t*)(&p_lds[lane16][ko]));
    #pragma unroll
    for (int dc = 0; dc < 4; dc++) {{
      const int d_col = d_base + dc * 16 + lane16;
      wmma_frag_t vf;
#if defined(__GFX12__)
      #pragma unroll
      for (int pp = 0; pp < 8; pp++) vf[pp] = kv_lds[half_w * 8 + pp][d_col];
#else
      #pragma unroll
      for (int pp = 0; pp < 16; pp++) vf[pp] = kv_lds[pp][d_col];
#endif
      o_acc[dc] = WMMA_OP(pf, vf, o_acc[dc]);
    }}
    WG_BARRIER();
  }}

{epilogue}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=grid_rule,
    description=desc,
  )


def gen_csa2_sparse_attn_combine_dyn_f16(*, H: int = 64) -> KernelSpec:
  """Runtime `(M, split_c)` Stage-2 Split-K combine + `attn_sink[64]` merge -> f16 `[M, 64, 512]`."""
  kname = "csa2_sparse_attn_combine_dyn_f16"
  sig, ksz = build_kernarg_signature([
    ("o_out", "ptr_f16", "write"),
    ("part_o", "ptr_f32", "read"),
    ("part_ml", "ptr_f32", "read"),
    ("attn_sink", "ptr_f32", "read"),
    ("M", "i32", "scalar"),
    ("split_c", "i32", "scalar"),
  ])
  src = _PREAMBLE + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ o_out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ attn_sink,
    int M,
    int split_c) {{
  const int h    = bid_x();
  const int m    = bid_y();
  const int lane = tid_x();
  if (h >= {H} || m >= M) return;

  const size_t ml_base = ((size_t)m * {H}u + (size_t)h) * (size_t)split_c * 2u;
  const size_t po_base = ((size_t)m * {H}u + (size_t)h) * (size_t)split_c * 512u;

  const float sink_v = attn_sink[h];
  float m_max = sink_v;
  int any_valid = 0;
  for (int c = 0; c < split_c; c++) {{
    const float lc = part_ml[ml_base + (size_t)c * 2u + 1u];
    if (lc > 0.0f) {{
      any_valid = 1;
      const float mc = part_ml[ml_base + (size_t)c * 2u + 0u];
      if (mc > m_max) m_max = mc;
    }}
  }}

  float l_tot = exact_expf(sink_v - m_max);
  float o_tot[16] = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
  for (int c = 0; c < split_c; c++) {{
    const float lc = part_ml[ml_base + (size_t)c * 2u + 1u];
    if (lc > 0.0f) {{
      const float mc = part_ml[ml_base + (size_t)c * 2u + 0u];
      const float w  = exact_expf(mc - m_max);
      l_tot += lc * w;
      const size_t oo = po_base + (size_t)c * 512u;
      #pragma unroll
      for (int g = 0; g < 4; g++) {{
        const float4 v = *((const float4*)(part_o + oo + (size_t)(g * 128 + lane * 4)));
        o_tot[g * 4 + 0] += v.x * w; o_tot[g * 4 + 1] += v.y * w;
        o_tot[g * 4 + 2] += v.z * w; o_tot[g * 4 + 3] += v.w * w;
      }}
    }}
  }}

  const float inv_l = (any_valid && l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  const size_t out_base = ((size_t)m * {H}u + (size_t)h) * 512u;
  #pragma unroll
  for (int g = 0; g < 4; g++) {{
    const int d0 = g * 128 + lane * 4;
    h2_t* dst = (h2_t*)(o_out + out_base + (size_t)d0);
    dst[0] = pack_f2_h2(o_tot[g * 4 + 0] * inv_l, o_tot[g * 4 + 1] * inv_l);
    dst[1] = pack_f2_h2(o_tot[g * 4 + 2] * inv_l, o_tot[g * 4 + 3] * inv_l);
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{H}, M, 1]",
    description="Runtime-(M,split_c) Stage-2 Split-K combine + attn_sink merge -> f16[M,64,512]",
  )


# =============================================================================
# 9. MoE Gate `sqrt(softplus(s))` + `noaux_tc` Top-K (2-Stage Fast + 1-Stage Fused)
# =============================================================================
def gen_moe_gate_gemv_scores() -> KernelSpec:
  """Fast zero-barrier Wave32-per-expert Stage-1 MoE Router (`block=(32,4,1)`, `grid=[ceil(E/4), ceil(T/16), 1]`):
  reads `gate_w` ONCE across up to 16 tokens (unrolled `T=1`, `T<=3`, `T<=6`, `T<=16`) with ZERO WG barriers & ZERO LDS!"""
  kname = "moe_gate_gemv_scores"
  sig, ksz = build_kernarg_signature([
    ("scores_out", "ptr_f32", "write"),
    ("biased_out", "ptr_f32", "write"),
    ("x", "ptr_f16", "read"),
    ("gate_w", "ptr_f32", "read"),
    ("bias", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("n_experts", "i32", "scalar"),
    ("dim", "i32", "scalar"),
    ("inv_gate_temp", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    float* __restrict__ scores_out,
    float* __restrict__ biased_out,
    const half* __restrict__ x,
    const float* __restrict__ gate_w,
    const float* __restrict__ bias,
    int n_tok,
    int n_experts,
    int dim,
    float inv_gate_temp) {{
  const int lane = tid_x();
  const int wave = tid_y();
  const int e    = bid_x() * 4 + wave;
  const int tok0 = bid_y() * 16;
  if (e >= n_experts || tok0 >= n_tok) return;
  const int cnt  = ((n_tok - tok0) < 16) ? (n_tok - tok0) : 16;

  const float* wp = gate_w + (size_t)e * (size_t)dim;
  const int n4 = dim >> 2;
  const int vec_x = ((dim & 3) == 0);

  #define MG_DOT4(XP, WV, ACC) do {{ \\
    const half4 xv = *((const half4*)(XP)); \\
    (ACC) += (float)xv.x * (WV).x + (float)xv.y * (WV).y \\
           + (float)xv.z * (WV).z + (float)xv.w * (WV).w; \\
  }} while (0)

  if (cnt == 1 && vec_x) {{
    const half* xp0 = x + (size_t)tok0 * (size_t)dim;
    float a0 = 0.0f;
    #pragma nounroll
    for (int i = lane; i < n4; i += 32) {{
      const int off = i << 2;
      const float4 wv = *((const float4*)(wp + off));
      MG_DOT4(xp0 + off, wv, a0);
    }}
    a0 = wave32_sum_f32(a0);
    if (lane == 0) {{
      float sc = __builtin_sqrtf(exact_softplus(a0 * inv_gate_temp));
      size_t idx = (size_t)tok0 * (size_t)n_experts + (size_t)e;
      scores_out[idx] = sc;
      biased_out[idx] = sc + bias[e];
    }}
    return;
  }}

  if (cnt <= 3 && vec_x) {{
    const size_t ds = (size_t)dim;
    const half* xp0 = x + (size_t)tok0 * ds;
    const half* xp1 = (1 < cnt) ? (xp0 + ds) : xp0;
    const half* xp2 = (2 < cnt) ? (xp1 + ds) : xp0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    #pragma nounroll
    for (int i = lane; i < n4; i += 32) {{
      const int off = i << 2;
      const float4 wv = *((const float4*)(wp + off));
      MG_DOT4(xp0 + off, wv, a0);
      MG_DOT4(xp1 + off, wv, a1);
      MG_DOT4(xp2 + off, wv, a2);
    }}
    a0 = wave32_sum_f32(a0);
    a1 = wave32_sum_f32(a1);
    a2 = wave32_sum_f32(a2);
    if (lane == 0) {{
      const float be = bias[e];
      const float av[3] = {{a0, a1, a2}};
      for (int t = 0; t < cnt; t++) {{
        float sc = __builtin_sqrtf(exact_softplus(av[t] * inv_gate_temp));
        size_t idx = (size_t)(tok0 + t) * (size_t)n_experts + (size_t)e;
        scores_out[idx] = sc;
        biased_out[idx] = sc + be;
      }}
    }}
    return;
  }}

  if (cnt <= 6 && vec_x) {{
    const size_t ds = (size_t)dim;
    const half* xp0 = x + (size_t)tok0 * ds;
    const half* xp1 = (1 < cnt) ? (xp0 + ds) : xp0;
    const half* xp2 = (2 < cnt) ? (xp1 + ds) : xp0;
    const half* xp3 = (3 < cnt) ? (xp2 + ds) : xp0;
    const half* xp4 = (4 < cnt) ? (xp3 + ds) : xp0;
    const half* xp5 = (5 < cnt) ? (xp4 + ds) : xp0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    #pragma nounroll
    for (int i = lane; i < n4; i += 32) {{
      const int off = i << 2;
      const float4 wv = *((const float4*)(wp + off));
      MG_DOT4(xp0 + off, wv, a0); MG_DOT4(xp1 + off, wv, a1); MG_DOT4(xp2 + off, wv, a2);
      __builtin_amdgcn_sched_barrier(0);
      MG_DOT4(xp3 + off, wv, a3); MG_DOT4(xp4 + off, wv, a4); MG_DOT4(xp5 + off, wv, a5);
    }}
    a0 = wave32_sum_f32(a0); a1 = wave32_sum_f32(a1); a2 = wave32_sum_f32(a2);
    a3 = wave32_sum_f32(a3); a4 = wave32_sum_f32(a4); a5 = wave32_sum_f32(a5);
    if (lane == 0) {{
      const float be = bias[e];
      const float av[6] = {{a0, a1, a2, a3, a4, a5}};
      for (int t = 0; t < cnt; t++) {{
        float sc = __builtin_sqrtf(exact_softplus(av[t] * inv_gate_temp));
        size_t idx = (size_t)(tok0 + t) * (size_t)n_experts + (size_t)e;
        scores_out[idx] = sc;
        biased_out[idx] = sc + be;
      }}
    }}
    return;
  }}

  if (cnt <= 8 && vec_x) {{
    const size_t ds = (size_t)dim;
    const half* xp0 = x + (size_t)tok0 * ds;
    const half* xp1 = (1 < cnt) ? (xp0 + ds) : xp0;
    const half* xp2 = (2 < cnt) ? (xp1 + ds) : xp0;
    const half* xp3 = (3 < cnt) ? (xp2 + ds) : xp0;
    const half* xp4 = (4 < cnt) ? (xp3 + ds) : xp0;
    const half* xp5 = (5 < cnt) ? (xp4 + ds) : xp0;
    const half* xp6 = (6 < cnt) ? (xp5 + ds) : xp0;
    const half* xp7 = (7 < cnt) ? (xp6 + ds) : xp0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    #pragma nounroll
    for (int i = lane; i < n4; i += 32) {{
      const int off = i << 2;
      const float4 wv = *((const float4*)(wp + off));
      MG_DOT4(xp0 + off, wv, a0); MG_DOT4(xp1 + off, wv, a1); MG_DOT4(xp2 + off, wv, a2); MG_DOT4(xp3 + off, wv, a3);
      __builtin_amdgcn_sched_barrier(0);
      MG_DOT4(xp4 + off, wv, a4); MG_DOT4(xp5 + off, wv, a5); MG_DOT4(xp6 + off, wv, a6); MG_DOT4(xp7 + off, wv, a7);
    }}
    a0 = wave32_sum_f32(a0); a1 = wave32_sum_f32(a1); a2 = wave32_sum_f32(a2); a3 = wave32_sum_f32(a3);
    a4 = wave32_sum_f32(a4); a5 = wave32_sum_f32(a5); a6 = wave32_sum_f32(a6); a7 = wave32_sum_f32(a7);
    if (lane == 0) {{
      const float be = bias[e];
      const float av[8] = {{a0, a1, a2, a3, a4, a5, a6, a7}};
      for (int t = 0; t < cnt; t++) {{
        float sc = __builtin_sqrtf(exact_softplus(av[t] * inv_gate_temp));
        size_t idx = (size_t)(tok0 + t) * (size_t)n_experts + (size_t)e;
        scores_out[idx] = sc;
        biased_out[idx] = sc + be;
      }}
    }}
    return;
  }}

  if (vec_x) {{
    // Unrolled T=9..16: 1 single pass over gate_w, 16 scalar VGPRs (0 dynamic array indexing!)
    const size_t ds = (size_t)dim;
    const half* xp0  = x + (size_t)tok0 * ds;
    const half* xp1  = xp0 + ds; const half* xp2  = xp1 + ds; const half* xp3  = xp2 + ds;
    const half* xp4  = xp3 + ds; const half* xp5  = xp4 + ds; const half* xp6  = xp5 + ds;
    const half* xp7  = xp6 + ds;
    const half* xp8  = (8  < cnt) ? (xp7  + ds) : xp0;
    const half* xp9  = (9  < cnt) ? (xp8  + ds) : xp0;
    const half* xp10 = (10 < cnt) ? (xp9  + ds) : xp0;
    const half* xp11 = (11 < cnt) ? (xp10 + ds) : xp0;
    const half* xp12 = (12 < cnt) ? (xp11 + ds) : xp0;
    const half* xp13 = (13 < cnt) ? (xp12 + ds) : xp0;
    const half* xp14 = (14 < cnt) ? (xp13 + ds) : xp0;
    const half* xp15 = (15 < cnt) ? (xp14 + ds) : xp0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
    #pragma nounroll
    for (int i = lane; i < n4; i += 32) {{
      const int off = i << 2;
      const float4 wv = *((const float4*)(wp + off));
      MG_DOT4(xp0  + off, wv, a0);  MG_DOT4(xp1  + off, wv, a1);  MG_DOT4(xp2  + off, wv, a2);  MG_DOT4(xp3  + off, wv, a3);
      __builtin_amdgcn_sched_barrier(0);
      MG_DOT4(xp4  + off, wv, a4);  MG_DOT4(xp5  + off, wv, a5);  MG_DOT4(xp6  + off, wv, a6);  MG_DOT4(xp7  + off, wv, a7);
      __builtin_amdgcn_sched_barrier(0);
      MG_DOT4(xp8  + off, wv, a8);  MG_DOT4(xp9  + off, wv, a9);  MG_DOT4(xp10 + off, wv, a10); MG_DOT4(xp11 + off, wv, a11);
      __builtin_amdgcn_sched_barrier(0);
      MG_DOT4(xp12 + off, wv, a12); MG_DOT4(xp13 + off, wv, a13); MG_DOT4(xp14 + off, wv, a14); MG_DOT4(xp15 + off, wv, a15);
    }}
    a0  = wave32_sum_f32(a0);  a1  = wave32_sum_f32(a1);  a2  = wave32_sum_f32(a2);  a3  = wave32_sum_f32(a3);
    a4  = wave32_sum_f32(a4);  a5  = wave32_sum_f32(a5);  a6  = wave32_sum_f32(a6);  a7  = wave32_sum_f32(a7);
    a8  = wave32_sum_f32(a8);  a9  = wave32_sum_f32(a9);  a10 = wave32_sum_f32(a10); a11 = wave32_sum_f32(a11);
    a12 = wave32_sum_f32(a12); a13 = wave32_sum_f32(a13); a14 = wave32_sum_f32(a14); a15 = wave32_sum_f32(a15);
    if (lane == 0) {{
      const float be = bias[e];
      const float av[16] = {{a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15}};
      for (int t = 0; t < cnt; t++) {{
        float sc = __builtin_sqrtf(exact_softplus(av[t] * inv_gate_temp));
        size_t idx = (size_t)(tok0 + t) * (size_t)n_experts + (size_t)e;
        scores_out[idx] = sc;
        biased_out[idx] = sc + be;
      }}
    }}
    return;
  }}

  // Unaligned dim fallback (dim % 4 != 0)
  float acc[16];
  #pragma unroll
  for (int t = 0; t < 16; t++) acc[t] = 0.0f;
  {{
    for (int i = lane; i < n4; i += 32) {{
      const int off = i << 2;
      const float4 wv = *((const float4*)(wp + off));
      for (int t = 0; t < cnt; t++) {{
        const half* xp = x + (size_t)(tok0 + t) * (size_t)dim + (size_t)off;
        acc[t] += (float)xp[0] * wv.x + (float)xp[1] * wv.y
                + (float)xp[2] * wv.z + (float)xp[3] * wv.w;
      }}
    }}
    for (int off = (n4 << 2) + lane; off < dim; off += 32) {{
      const float wf = wp[off];
      for (int t = 0; t < cnt; t++) {{
        acc[t] += (float)x[(size_t)(tok0 + t) * (size_t)dim + (size_t)off] * wf;
      }}
    }}
  }}
  #undef MG_DOT4

  const float be = bias[e];
  for (int t = 0; t < cnt; t++) {{
    float tot = wave32_sum_f32(acc[t]);
    if (lane == 0) {{
      float sc = __builtin_sqrtf(exact_softplus(tot * inv_gate_temp));
      size_t idx = (size_t)(tok0 + t) * (size_t)n_experts + (size_t)e;
      scores_out[idx] = sc;
      biased_out[idx] = sc + be;
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 4, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(n_experts + 3) / 4, (n_tok + 15) / 16, 1]",
    description="Zero-barrier Wave32-per-expert Stage-1 MoE gate GEMV (16-tok single-read weight reuse, 0 LDS)",
  )


def gen_moe_gate_topk() -> KernelSpec:
  """Stage-2 MoE Router: exact `noaux_tc` Top-K (`K=6` backbone or `K=3` DSpark) + `+1e-20` norm + `* route_scale`."""
  kname = "moe_gate_topk"
  sig, ksz = build_kernarg_signature([
    ("top_idx", "ptr_i32", "write"),
    ("top_w", "ptr_f32", "write"),
    ("scores", "ptr_f32", "read"),
    ("biased", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("n_experts", "i32", "scalar"),
    ("top_k", "i32", "scalar"),
    ("route_scale", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    int* __restrict__ top_idx,
    float* __restrict__ top_w,
    const float* __restrict__ scores,
    const float* __restrict__ biased,
    int n_tok,
    int n_experts,
    int top_k,
    float route_scale) {{
  SHARED_MEM float b_lds[512];  // supports up to 512 experts (backbone=384, DSpark=128)
  SHARED_MEM float w_max[8];
  SHARED_MEM int   w_idx[8];
  SHARED_MEM int   chosen_idx[16];
  SHARED_MEM float chosen_sc[16];

  const int tok = bid_x();
  if (tok >= n_tok) return;
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const float neg_inf = __builtin_bit_cast(float, 0xff800000u);

  const float* sc_p = scores + (size_t)tok * (size_t)n_experts;
  const float* bi_p = biased + (size_t)tok * (size_t)n_experts;

  for (int e = tid; e < n_experts; e += 256) b_lds[e] = bi_p[e];
  WG_BARRIER();

  for (int k = 0; k < top_k; k++) {{
    float best_v = neg_inf;
    int   best_i = -1;
    for (int e = tid; e < n_experts; e += 256) {{
      float v = b_lds[e];
      if (v > best_v || (v == best_v && (best_i < 0 || e < best_i))) {{
        best_v = v;
        best_i = e;
      }}
    }}
    // Wave32 argmax reduction via ds_swizzle
    wave32_argmax_f32(&best_v, &best_i);
    if (lane == 0) {{
      w_max[wave] = best_v;
      w_idx[wave] = best_i;
    }}
    WG_BARRIER();
    if (tid == 0) {{
      float gv = w_max[0];
      int   gi = w_idx[0];
      for (int w = 1; w < 8; w++) {{
        if (w_max[w] > gv || (w_max[w] == gv && w_idx[w] >= 0 && (gi < 0 || w_idx[w] < gi))) {{
          gv = w_max[w];
          gi = w_idx[w];
        }}
      }}
      chosen_idx[k] = gi;
      chosen_sc[k]  = sc_p[gi];
      b_lds[gi]     = neg_inf;
    }}
    WG_BARRIER();
  }}

  if (tid == 0) {{
    float sum_w = 0.0f;
    for (int k = 0; k < top_k; k++) sum_w += chosen_sc[k];
    const float inv_s = (top_k > 1) ? (route_scale / (sum_w + 1e-20f)) : route_scale;
    int*   oi = top_idx + (size_t)tok * (size_t)top_k;
    float* ow = top_w   + (size_t)tok * (size_t)top_k;
    for (int k = 0; k < top_k; k++) {{
      oi[k] = chosen_idx[k];
      ow[k] = chosen_sc[k] * inv_s;
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[n_tok, 1, 1]",
    description="Stage-2 MoE gate noaux_tc Top-K (E<=512, K<=16) + 1e-20 norm + route_scale",
  )


def gen_moe_gate_sqrtsoftplus() -> KernelSpec:
  """Single-launch fused MoE gate (`x: f16[T,D]`, `gate_w: f32[E,D]`, `bias: f32[E]` -> `top_idx: i32[T,K]`, `top_w: f32[T,K]`)."""
  kname = "moe_gate_sqrtsoftplus"
  sig, ksz = build_kernarg_signature([
    ("top_idx", "ptr_i32", "write"),
    ("top_w", "ptr_f32", "write"),
    ("x", "ptr_f16", "read"),
    ("gate_w", "ptr_f32", "read"),
    ("bias", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("n_experts", "i32", "scalar"),
    ("dim", "i32", "scalar"),
    ("top_k", "i32", "scalar"),
    ("inv_gate_temp", "f32", "scalar"),
    ("route_scale", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    int* __restrict__ top_idx,
    float* __restrict__ top_w,
    const half* __restrict__ x,
    const float* __restrict__ gate_w,
    const float* __restrict__ bias,
    int n_tok,
    int n_experts,
    int dim,
    int top_k,
    float inv_gate_temp,
    float route_scale) {{
  SHARED_MEM float sc_lds[512];
  SHARED_MEM float bi_lds[512];
  SHARED_MEM float w_max[8];
  SHARED_MEM int   w_idx[8];
  SHARED_MEM int   chosen_idx[16];
  SHARED_MEM float chosen_sc[16];

  const int tok = bid_x();
  if (tok >= n_tok) return;
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const float neg_inf = __builtin_bit_cast(float, 0xff800000u);

  const half* xp = x + (size_t)tok * (size_t)dim;
  // 8 waves process 8 experts in parallel per iteration (1 Wave32 per expert!)
  for (int e = wave; e < n_experts; e += 8) {{
    const float* wp = gate_w + (size_t)e * (size_t)dim;
    float acc = 0.0f;
    const int n4 = dim >> 2;
    if ((dim & 3) == 0) {{
      for (int i = lane; i < n4; i += 32) {{
        const int off = i << 2;
        const half4 xv = *((const half4*)(xp + off));
        const float4 wv = *((const float4*)(wp + off));
        acc += (float)xv.x * wv.x + (float)xv.y * wv.y
             + (float)xv.z * wv.z + (float)xv.w * wv.w;
      }}
    }} else {{
      for (int i = lane; i < n4; i += 32) {{
        const int off = i << 2;
        const float4 wv = *((const float4*)(wp + off));
        acc += (float)xp[off + 0] * wv.x + (float)xp[off + 1] * wv.y
             + (float)xp[off + 2] * wv.z + (float)xp[off + 3] * wv.w;
      }}
      for (int off = (n4 << 2) + lane; off < dim; off += 32) {{
        acc += (float)xp[off] * wp[off];
      }}
    }}
    acc = wave32_sum_f32(acc);
    if (lane == 0) {{
      float sc = __builtin_sqrtf(exact_softplus(acc * inv_gate_temp));
      sc_lds[e] = sc;
      bi_lds[e] = sc + bias[e];
    }}
  }}
  WG_BARRIER();

  for (int k = 0; k < top_k; k++) {{
    float best_v = neg_inf;
    int   best_i = -1;
    for (int e = tid; e < n_experts; e += 256) {{
      float v = bi_lds[e];
      if (v > best_v || (v == best_v && (best_i < 0 || e < best_i))) {{
        best_v = v;
        best_i = e;
      }}
    }}
    wave32_argmax_f32(&best_v, &best_i);
    if (lane == 0) {{
      w_max[wave] = best_v;
      w_idx[wave] = best_i;
    }}
    WG_BARRIER();
    if (tid == 0) {{
      float gv = w_max[0];
      int   gi = w_idx[0];
      for (int w = 1; w < 8; w++) {{
        if (w_max[w] > gv || (w_max[w] == gv && w_idx[w] >= 0 && (gi < 0 || w_idx[w] < gi))) {{
          gv = w_max[w];
          gi = w_idx[w];
        }}
      }}
      chosen_idx[k] = gi;
      chosen_sc[k]  = sc_lds[gi];
      bi_lds[gi]    = neg_inf;
    }}
    WG_BARRIER();
  }}

  if (tid == 0) {{
    float sum_w = 0.0f;
    for (int k = 0; k < top_k; k++) sum_w += chosen_sc[k];
    const float inv_s = (top_k > 1) ? (route_scale / (sum_w + 1e-20f)) : route_scale;
    int*   oi = top_idx + (size_t)tok * (size_t)top_k;
    float* ow = top_w   + (size_t)tok * (size_t)top_k;
    for (int k = 0; k < top_k; k++) {{
      oi[k] = chosen_idx[k];
      ow[k] = chosen_sc[k] * inv_s;
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[n_tok, 1, 1]",
    description="Single-launch fused MoE gate (sqrtsoftplus + noaux_tc + 1e-20 norm * route_scale) for E<=512, K<=16",
  )


# =============================================================================
# 10. Generic Small Native Dense GEMV (`gemv_f16_w16`, `gemv_f16_wf32`)
#     Covers `compressor.wkv`, `compressor.wgate`, `indexer.wk`, etc.
# =============================================================================
def gen_gemv_f16(*, weight_fp32: bool = False) -> KernelSpec:
  """Generic native GEMV `y[t, n] = sum_k x[t, k] * W[n, k]` (`w16`: f16->f16, `wf32`: f16->f32)."""
  kname = "gemv_f16_wf32" if weight_fp32 else "gemv_f16_w16"
  out_ct = "float" if weight_fp32 else "half"
  out_ty = "ptr_f32" if weight_fp32 else "ptr_f16"
  w_ct = "float" if weight_fp32 else "half"
  w_ty = "ptr_f32" if weight_fp32 else "ptr_f16"
  store_expr = (
    "out[(size_t)(tok0 + t_out) * (size_t)N + (size_t)row] = tot;"
    if weight_fp32
    else "out[(size_t)(tok0 + t_out) * (size_t)N + (size_t)row] = clamp_f32_to_f16(tot);"
  )
  w_vec_t = "float4" if weight_fp32 else "half4"
  sig, ksz = build_kernarg_signature([
    ("out", out_ty, "write"),
    ("x", "ptr_f16", "read"),
    ("W", w_ty, "read"),
    ("n_tok", "i32", "scalar"),
    ("N", "i32", "scalar"),
    ("K", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    {out_ct}* __restrict__ out,
    const half* __restrict__ x,
    const {w_ct}* __restrict__ W,
    int n_tok,
    int N,
    int K) {{
  // 8 waves per WG, 1 Wave32 per output row, up to 8 tokens per WG -> grid = [(N+7)/8, (n_tok+7)/8, 1]
  const int lane = tid_x();
  const int wave = WAVE_UNIFORM(tid_y());
  const int row  = bid_x() * 8 + wave;
  const int tok0 = bid_y() * 8;
  if (row >= N || tok0 >= n_tok) return;
  const int cnt  = ((n_tok - tok0) < 8) ? (n_tok - tok0) : 8;

  const {w_ct}* wp = W + (size_t)row * (size_t)K;
  const int k4 = K >> 2;
  const int vec = ((K & 3) == 0);

  if (cnt == 1) {{
    const half* xp = x + (size_t)tok0 * (size_t)K;
    float acc = 0.0f;
    if (vec) {{
      for (int i = lane; i < k4; i += 32) {{
        const int off = i << 2;
        const half4 xv = *((const half4*)(xp + off));
        const {w_vec_t} wv = *((const {w_vec_t}*)(wp + off));
        acc += (float)xv.x * (float)wv.x + (float)xv.y * (float)wv.y
             + (float)xv.z * (float)wv.z + (float)xv.w * (float)wv.w;
      }}
    }} else {{
      for (int i = lane; i < K; i += 32) {{
        acc += (float)xp[i] * (float)wp[i];
      }}
    }}
    const float tot = wave32_sum_f32(acc);
    if (lane == 0) {{
      const int t_out = 0;
      {store_expr}
    }}
    return;
  }}

  float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  if (vec) {{
    for (int i = lane; i < k4; i += 32) {{
      const int off = i << 2;
      const {w_vec_t} wv = *((const {w_vec_t}*)(wp + off));
      const float w0 = (float)wv.x, w1 = (float)wv.y, w2 = (float)wv.z, w3 = (float)wv.w;
      #pragma unroll
      for (int t = 0; t < 8; t++) {{
        if (t < cnt) {{
          const half4 xv = *((const half4*)(x + (size_t)(tok0 + t) * (size_t)K + (size_t)off));
          acc[t] += (float)xv.x * w0 + (float)xv.y * w1 + (float)xv.z * w2 + (float)xv.w * w3;
        }}
      }}
    }}
  }} else {{
    for (int i = lane; i < K; i += 32) {{
      const float wf = (float)wp[i];
      #pragma unroll
      for (int t = 0; t < 8; t++) {{
        if (t < cnt) {{
          acc[t] += (float)x[(size_t)(tok0 + t) * (size_t)K + (size_t)i] * wf;
        }}
      }}
    }}
  }}
  #pragma unroll
  for (int t_out = 0; t_out < 8; t_out++) {{
    if (t_out < cnt) {{
      const float tot = wave32_sum_f32(acc[t_out]);
      if (lane == 0) {{
        {store_expr}
      }}
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(N + 7) / 8, (n_tok + 7) / 8, 1]",
    description=f"Generic native GEMV x:f16[T,K] @ W:{w_ct}[N,K]^T -> out:{out_ct}[T,N] (8-tok batched + vectorized)",
  )


# =============================================================================
# 11. Elementwise Add, Shared-Expert Clamped SwiGLU, & Argmax
# =============================================================================
def gen_vec_add(mode: str = "f16") -> KernelSpec:
  """Vector add kernels: `f16` (f16+f16->f16), `f32` (f32+f32->f32), `f32_to_f16`, `f32_f16_to_f16`."""
  cfg = {
    "f16":            ("vec_add_f16",            "half",  "ptr_f16", "half",  "ptr_f16", "half",  "ptr_f16", True),
    "f32":            ("vec_add_f32",            "float", "ptr_f32", "float", "ptr_f32", "float", "ptr_f32", False),
    "f32_to_f16":     ("vec_add_f32_to_f16",     "half",  "ptr_f16", "float", "ptr_f32", "float", "ptr_f32", True),
    "f32_f16_to_f16": ("vec_add_f32_f16_to_f16", "half",  "ptr_f16", "float", "ptr_f32", "half",  "ptr_f16", True),
  }
  kname, oct_, oty, act, aty, bct, bty, clamp_out = cfg[mode]
  sig, ksz = build_kernarg_signature([
    ("out", oty, "write"),
    ("a", aty, "read"),
    ("b", bty, "read"),
    ("n", "i32", "scalar"),
  ])
  store = "out[i] = clamp_f32_to_f16((float)a[i] + (float)b[i]);" if clamp_out else "out[i] = a[i] + b[i];"
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    {oct_}* __restrict__ out,
    const {act}* __restrict__ a,
    const {bct}* __restrict__ b,
    int n) {{
  const int i = bid_x() * 256 + tid_x();
  if (i < n) {{
    {store}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(n + 255) / 256, 1, 1]",
    description=f"Elementwise vector add ({act} + {bct} -> {oct_})",
  )


def gen_swiglu_clamp_f16() -> KernelSpec:
  """Clamped SwiGLU for shared expert: `up = clamp(up, -L, L); gate = min(gate, L); out = f16(silu(gate) * up)`."""
  kname = "swiglu_clamp_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("gate", "ptr_f16", "read"),
    ("up", "ptr_f16", "read"),
    ("n", "i32", "scalar"),
    ("limit", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ gate,
    const half* __restrict__ up,
    int n,
    float limit) {{
  const int i = bid_x() * 256 + tid_x();
  if (i >= n) return;
  float g = (float)gate[i];
  float u = (float)up[i];
  if (limit > 0.0f) {{
    if (u > limit) u = limit;
    else if (u < -limit) u = -limit;
    if (g > limit) g = limit;
  }}
  float y = g * exact_sigmoid(g) * u;
  out[i] = clamp_f32_to_f16(y);
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(n + 255) / 256, 1, 1]",
    description="Clamped SwiGLU (up in [-L,L], gate <= L) for shared expert",
  )


def gen_transpose_tgd_f16() -> KernelSpec:
  """Transpose `[A, B, D] -> [B, A, D]` f16 (for multi-token grouped `wo_a.slice.0..7` pack/unpack)."""
  kname = "transpose_tgd_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("inp", "ptr_f16", "read"),
    ("A", "i32", "scalar"),
    ("B", "i32", "scalar"),
    ("D", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ inp,
    int A,
    int B,
    int D) {{
  const int d = bid_x() * 256 + tid_x();
  const int a = bid_y();
  const int b = bid_z();
  if (d >= D || a >= A || b >= B) return;
  out[((size_t)b * (size_t)A + (size_t)a) * (size_t)D + (size_t)d] =
      inp[((size_t)a * (size_t)B + (size_t)b) * (size_t)D + (size_t)d];
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(D + 255) / 256, A, B]",
    description="Transpose f16[A,B,D] -> f16[B,A,D] (for multi-token grouped wo_a.slice.0..7)",
  )


def gen_concat_2d_i32() -> KernelSpec:
  """Concatenate `a[M, Wa]` and `b[M, Wb]` along last dim -> `out[M, Wa + Wb]` (window + compressed topk_idxs)."""
  kname = "concat_2d_i32"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_i32", "write"),
    ("a", "ptr_i32", "read"),
    ("b", "ptr_i32", "read"),
    ("M", "i32", "scalar"),
    ("Wa", "i32", "scalar"),
    ("Wb", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    int* __restrict__ out,
    const int* __restrict__ a,
    const int* __restrict__ b,
    int M,
    int Wa,
    int Wb) {{
  const int col = bid_x() * 256 + tid_x();
  const int m   = bid_y();
  const int W   = Wa + Wb;
  if (m >= M || col >= W) return;
  int v = (col < Wa)
      ? a[(size_t)m * (size_t)Wa + (size_t)col]
      : b[(size_t)m * (size_t)Wb + (size_t)(col - Wa)];
  out[(size_t)m * (size_t)W + (size_t)col] = v;
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(Wa + Wb + 255) / 256, M, 1]",
    description="Concatenate i32[M,Wa] + i32[M,Wb] -> i32[M,Wa+Wb] (window + compressed topk_idxs)",
  )


def gen_argmax_f32_p1() -> KernelSpec:
  """Stage-1 parallel argmax over `logits[n]` f32 -> `part_val[num_wgs]`, `part_idx[num_wgs]` (num_wgs = (n+255)/256)."""
  kname = "argmax_f32_p1"
  sig, ksz = build_kernarg_signature([
    ("part_val", "ptr_f32", "write"),
    ("part_idx", "ptr_i32", "write"),
    ("logits", "ptr_f32", "read"),
    ("n", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    const float* __restrict__ logits,
    int n) {{
  SHARED_MEM float w_val[8];
  SHARED_MEM int   w_idx[8];
  const int wg   = bid_x();
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int idx  = wg * 256 + tid;
  const float neg_inf = __builtin_bit_cast(float, 0xff800000u);

  float bv = (idx < n) ? logits[idx] : neg_inf;
  int   bi = (idx < n) ? idx : -1;

  wave32_argmax_f32(&bv, &bi);
  if (lane == 0) {{ w_val[wave] = bv; w_idx[wave] = bi; }}
  WG_BARRIER();
  if (tid == 0) {{
    float gv = w_val[0];
    int   gi = w_idx[0];
    for (int w = 1; w < 8; w++) {{
      if (w_val[w] > gv || (w_val[w] == gv && w_idx[w] >= 0 && (gi < 0 || w_idx[w] < gi))) {{
        gv = w_val[w];
        gi = w_idx[w];
      }}
    }}
    part_val[wg] = gv;
    part_idx[wg] = gi;
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(n + 255) / 256, 1, 1]",
    description="Stage-1 parallel argmax over f32[n] (pair with argmax_reduce_f32)",
  )


def gen_argmax_reduce_f32() -> KernelSpec:
  """Stage-2 argmax reduction (`part_val[num_parts]`, `part_idx[num_parts]` -> `out_id[1]`). Shared by `argmax_f32_p1` & `dspark_markov_gemv_p1`."""
  kname = "argmax_reduce_f32"
  sig, ksz = build_kernarg_signature([
    ("out_id", "ptr_i32", "write"),
    ("part_val", "ptr_f32", "read"),
    ("part_idx", "ptr_i32", "read"),
    ("num_parts", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    int* __restrict__ out_id,
    const float* __restrict__ part_val,
    const int* __restrict__ part_idx,
    int num_parts) {{
  SHARED_MEM float w_val[8];
  SHARED_MEM int   w_idx[8];
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const float neg_inf = __builtin_bit_cast(float, 0xff800000u);

  float bv = neg_inf;
  int   bi = -1;
  for (int i = tid; i < num_parts; i += 256) {{
    float v = part_val[i];
    int   p = part_idx[i];
    if (v > bv || (v == bv && p >= 0 && (bi < 0 || p < bi))) {{
      bv = v;
      bi = p;
    }}
  }}
  wave32_argmax_f32(&bv, &bi);
  if (lane == 0) {{ w_val[wave] = bv; w_idx[wave] = bi; }}
  WG_BARRIER();
  if (tid == 0) {{
    float gv = w_val[0];
    int   gi = w_idx[0];
    for (int w = 1; w < 8; w++) {{
      if (w_val[w] > gv || (w_val[w] == gv && w_idx[w] >= 0 && (gi < 0 || w_idx[w] < gi))) {{
        gv = w_val[w];
        gi = w_idx[w];
      }}
    }}
    out_id[0] = gi;
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[1, 1, 1]",
    description="Stage-2 argmax reduction over partial blocks -> out_id[0]",
  )


# =============================================================================
# 12. DSpark Markov GEMV + Argmax (`dspark_markov_gemv_p1`) & Confidence (`dspark_conf_dot`)
# =============================================================================
def gen_dspark_markov_gemv_p1() -> KernelSpec:
  """DSpark Markov head fused GEMV + base_logits add + per-WG argmax (`markov_w2: f16[V, R]`, `markov_emb: f32[R]`, `base_logits: f32[V]`).

  Pair with `argmax_reduce_f32(out_id, part_val, part_idx, (vocab + 255) / 256)` for full `dspark_markov_gemv_argmax`!
  Each WG covers 256 vocab rows (8 waves x 32 rows/wave), caching `markov_emb[R]` (R=256 -> 1 KiB) ONCE in LDS.
  """
  kname = "dspark_markov_gemv_p1"
  sig, ksz = build_kernarg_signature([
    ("out_logits", "ptr_f32", "write"),
    ("part_val", "ptr_f32", "write"),
    ("part_idx", "ptr_i32", "write"),
    ("markov_w2", "ptr_f16", "read"),
    ("markov_emb", "ptr_f32", "read"),
    ("base_logits", "ptr_f32", "read"),
    ("vocab_size", "i32", "scalar"),
    ("rank", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_logits,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    const half* __restrict__ markov_w2,
    const float* __restrict__ markov_emb,
    const float* __restrict__ base_logits,
    int vocab_size,
    int rank) {{
  SHARED_MEM float emb_lds[256];  // supports rank <= 256 (prod rank=256)
  SHARED_MEM float w_val[8];
  SHARED_MEM int   w_idx[8];

  const int wg   = bid_x();
  const int lane = tid_x();
  const int wave = WAVE_UNIFORM(tid_y());
  const int tid  = wave * 32 + lane;
  const float neg_inf = __builtin_bit_cast(float, 0xff800000u);

  if (tid < rank) emb_lds[tid] = markov_emb[tid];
  WG_BARRIER();

  float bv = neg_inf;
  int   bi = -1;
  const int r_base = wg * 256 + wave * 32;
  const int k4     = rank >> 2;
  const int vec    = ((rank & 3) == 0);

  #pragma nounroll
  for (int k = 0; k < 32; k++) {{
    const int row = r_base + k;
    if (row < vocab_size) {{
      const half* wp = markov_w2 + (size_t)row * (size_t)rank;
      float acc = 0.0f;
      if (vec) {{
        for (int i = lane; i < k4; i += 32) {{
          const int off = i << 2;
          const half4 wv  = *((const half4*)(wp + off));
          const float4 ev = *((const float4*)(&emb_lds[off]));
          acc += (float)wv.x * ev.x + (float)wv.y * ev.y
               + (float)wv.z * ev.z + (float)wv.w * ev.w;
        }}
      }} else {{
        for (int i = lane; i < rank; i += 32) {{
          acc += (float)wp[i] * emb_lds[i];
        }}
      }}
      const float tot = wave32_sum_f32(acc);
      if (lane == 0) {{
        const float lv = base_logits[row] + tot;
        out_logits[row] = lv;
        if (lv > bv || (lv == bv && (bi < 0 || row < bi))) {{
          bv = lv;
          bi = row;
        }}
      }}
    }}
  }}

  if (lane == 0) {{
    w_val[wave] = bv;
    w_idx[wave] = bi;
  }}
  WG_BARRIER();

  if (tid == 0) {{
    float gv = w_val[0];
    int   gi = w_idx[0];
    for (int w = 1; w < 8; w++) {{
      if (w_val[w] > gv || (w_val[w] == gv && w_idx[w] >= 0 && (gi < 0 || w_idx[w] < gi))) {{
        gv = w_val[w];
        gi = w_idx[w];
      }}
    }}
    part_val[wg] = gv;
    part_idx[wg] = gi;
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(vocab_size + 255) / 256, 1, 1]",
    description="DSpark Markov GEMV + base_logits add + Stage-1 argmax (pair with argmax_reduce_f32)",
  )


def gen_dspark_conf_dot() -> KernelSpec:
  """DSpark confidence dot: `conf[t] = dot(x[t, :dim], proj[:dim]) + dot(markov_emb[t, :rank], proj[dim:])`."""
  kname = "dspark_conf_dot"
  sig, ksz = build_kernarg_signature([
    ("conf_out", "ptr_f32", "write"),
    ("x", "ptr_f16", "read"),
    ("markov_emb", "ptr_f32", "read"),
    ("proj", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("dim", "i32", "scalar"),
    ("rank", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ conf_out,
    const half* __restrict__ x,
    const float* __restrict__ markov_emb,
    const float* __restrict__ proj,
    int n_tok,
    int dim,
    int rank) {{
  SHARED_MEM float wsum[8];
  const int tok = bid_x();
  if (tok >= n_tok) return;
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;

  const half* xp  = x + (size_t)tok * (size_t)dim;
  const float* mp = markov_emb + (size_t)tok * (size_t)rank;
  float acc = 0.0f;
  for (int i = tid; i < dim; i += 256) {{
    acc += (float)xp[i] * proj[i];
  }}
  for (int j = tid; j < rank; j += 256) {{
    acc += mp[j] * proj[dim + j];
  }}
  acc = wave32_sum_f32(acc);
  if (lane == 0) wsum[wave] = acc;
  WG_BARRIER();
  if (wave == 0) {{
    float tot = wave32_sum_f32((lane < 8) ? wsum[lane] : 0.0f);
    if (lane == 0) conf_out[tok] = tot;
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[n_tok, 1, 1]",
    description="DSpark confidence linear projection over cat([x:f16[T,5120], markov_emb:f32[T,256]])",
  )


# =============================================================================
# 13. Runtime-Shaped EXL3 `mul1` Dense Linears (`had128_suh_dyn`, `gemv_mul1_dyn`)
# =============================================================================
def gen_exl3_had128_suh_dyn(*, in_fp16: bool = True) -> KernelSpec:
  """Runtime `(n_tok, in_features)` Wave32 pre-pass: `x_rot = H_128(x * suh)` -> f16 (0 LDS, 0 spills)."""
  in_t = "half" if in_fp16 else "float"
  in_ty = "ptr_f16" if in_fp16 else "ptr_f32"
  kname = f"exl3_had128_suh_dyn_{'f16' if in_fp16 else 'f32'}"
  sig, ksz = build_kernarg_signature([
    ("x_rot", "ptr_f16", "write"),
    ("x", in_ty, "read"),
    ("suh", "ptr_f16", "read"),
    ("n_tok", "i32", "scalar"),
    ("in_features", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ x_rot,
    const {in_t}* __restrict__ x,
    const half* __restrict__ suh,
    int n_tok,
    int in_features) {{
  const int chunk = bid_x();
  const int tok   = bid_y();
  const int lane  = tid_x();
  if (tok >= n_tok) return;
  const int off = chunk * 128 + lane * 4;
  if (off >= in_features) return;
  const {in_t}* xp = x + (size_t)tok * (size_t)in_features + (size_t)off;
  const half* sp   = suh + (size_t)off;
  float h0 = (float)xp[0] * (float)sp[0];
  float h1 = (float)xp[1] * (float)sp[1];
  float h2 = (float)xp[2] * (float)sp[2];
  float h3 = (float)xp[3] * (float)sp[3];
  had_128_wave32(&h0, &h1, &h2, &h3, lane);
  h2_t* dst = (h2_t*)(x_rot + (size_t)tok * (size_t)in_features + (size_t)off);
  dst[0] = pack_f2_h2(h0, h1);
  dst[1] = pack_f2_h2(h2, h3);
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[in_features / 128, n_tok, 1]",
    description=f"Runtime-(n_tok,in_features) EXL3 H_128(x * suh) pre-pass ({in_t} -> f16)",
  )


def gen_exl3_gemv_mul1_dyn(
  k_half: int,
  n_tok: int,
  *,
  out_fp16: bool = True,
  nt: bool = False,
) -> KernelSpec:
  """Runtime `(out_features, in_features, n_tok_actual)` EXL3 `mul1` GEMV/WMMA kernel.

  Works for ANY matrix `(out_features % 128 == 0, in_features % 128 == 0)`:
    - `n_tok in {1, 5, 6}`: Wave32 `fdot2` path (exact token count, zero wasted ops)
    - `n_tok == 16`: RDNA3 16x16x16 `WMMA` path supporting ANY runtime `n_tok_actual in 1..16`!
  """
  k2 = K.validate_k2(k_half)
  assert n_tok in (1, 3, 5, 6, 8, 16), f"Expected n_tok in (1, 3, 5, 6, 8, 16), got {n_tok}"
  tile_u32 = 4 * k2
  out_ct = "half" if out_fp16 else "float"
  out_ty = "ptr_f16" if out_fp16 else "ptr_f32"
  kname = f"exl3_gemv_mul1_dyn_k{k2}_t{n_tok}_{'f16' if out_fp16 else 'f32'}{'_nt' if nt else ''}"
  sig, ksz = build_kernarg_signature([
    ("out", out_ty, "write"),
    ("trellis", "ptr_u32", "read"),
    ("x_rot", "ptr_f16", "read"),
    ("svh", "ptr_f16", "read"),
    ("out_features", "i32", "scalar"),
    ("in_features", "i32", "scalar"),
    ("n_tok_actual", "i32", "scalar"),
  ])

  if n_tok == 16:
    ep_store = (
      """h2_t* dp = (h2_t*)(out + (size_t)row * (size_t)out_features + (size_t)(col_base + off));
      dp[0] = pack_f2_h2(h0, h1); dp[1] = pack_f2_h2(h2, h3);"""
      if out_fp16
      else """*((float4*)(out + (size_t)row * (size_t)out_features + (size_t)(col_base + off))) = (float4){h0, h1, h2, h3};"""
    )
    src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    {out_ct}* __restrict__ out,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh,
    int out_features,
    int in_features,
    int n_tok_actual) {{
  SHARED_MEM union {{
    struct {{
      half xrot[16][128];
      half b_lds[8][16][16];
    }} main;
    float y_lds[16][128];
  }} smem;

  const int gidx0  = bid_x();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int q      = lane & 3;
  const int c0     = lane >> 2;

  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int n_tiles  = out_features >> 4;
  const size_t row_stride_u32 = (size_t)n_tiles * {tile_u32}u;
  const int n_kb     = in_features >> 7;  // in_features / 128
  const exl3_Meta meta = exl3_make_meta(lane);

  // 16-byte (half8) XOR swizzle for xrot -> 0-conflict ds_load_b128 on af AND 0-conflict ds_store_b64!
  const int row0 = wave * 2;
  const int row1 = row0 + 1;
  const int cw0  = (((lane >> 1) ^ (row0 & 7)) << 3) | ((lane & 1) << 2);
  const int cw1  = (((lane >> 1) ^ (row1 & 7)) << 3) | ((lane & 1) << 2);
  const int v0_ok = (row0 < n_tok_actual);
  const int v1_ok = (row1 < n_tok_actual);
  const half* xr0 = x_rot + (size_t)row0 * (size_t)in_features;
  const half* xr1 = x_rot + (size_t)row1 * (size_t)in_features;

  // 16-byte (half8) XOR swizzle for b_lds[8][16][16] -> 8192 B total LDS, 2x ds_load_b128, 0 bank conflicts!
  const int b_sw_w = (c0 >> 2) & 1;
  const int b_sw_r = (lane16 >> 2) & 1;
  h2_t* b0_lo = (h2_t*)(&smem.main.b_lds[wave][c0][b_sw_w * 8]);
  h2_t* b0_hi = (h2_t*)(&smem.main.b_lds[wave][c0][(1 ^ b_sw_w) * 8]);
  h2_t* b1_lo = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][b_sw_w * 8]);
  h2_t* b1_hi = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][(1 ^ b_sw_w) * 8]);

  float8 acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  const unsigned int* tp = trellis + (size_t)n_tile * {tile_u32}u;

  struct WmmaFragPair {{ uint4 lo; uint4 hi; }};
  #if defined(__GFX12__)
  #define DENSE_WMMA_STEP(RAW_V, KT) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    b0_lo[q] = w[0]; b0_hi[q] = w[1]; \\
    b1_lo[q] = w[2]; b1_hi[q] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    wmma_frag_t bf = *((const wmma_frag_t*)(&smem.main.b_lds[wave][lane16][(half_w ^ b_sw_r) * 8])); \\
    wmma_frag_t af = *((const wmma_frag_t*)(&smem.main.xrot[lane16][(((KT) * 2 + half_w) ^ (lane16 & 7)) * 8])); \\
    acc = WMMA_OP(af, bf, acc); \\
  }} while (0)
  #else
  #define DENSE_WMMA_STEP(RAW_V, KT) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    b0_lo[q] = w[0]; b0_hi[q] = w[1]; \\
    b1_lo[q] = w[2]; b1_hi[q] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    WmmaFragPair bf_u; \\
    bf_u.lo = *((const uint4*)(&smem.main.b_lds[wave][lane16][b_sw_r * 8])); \\
    bf_u.hi = *((const uint4*)(&smem.main.b_lds[wave][lane16][(1 ^ b_sw_r) * 8])); \\
    const int a_c8 = ((KT) * 2) ^ (lane16 & 7); \\
    WmmaFragPair af_u; \\
    af_u.lo = *((const uint4*)(&smem.main.xrot[lane16][a_c8 * 8])); \\
    af_u.hi = *((const uint4*)(&smem.main.xrot[lane16][(a_c8 ^ 1) * 8])); \\
    acc = WMMA_OP(__builtin_bit_cast(wmma_frag_t, af_u), __builtin_bit_cast(wmma_frag_t, bf_u), acc); \\
  }} while (0)
  #endif

  #pragma nounroll
  for (int kb = 0; kb < n_kb; kb++) {{
    uint2 xv0 = v0_ok ? ((const uint2*)xr0)[lane] : (uint2){{0u, 0u}};
    uint2 xv1 = v1_ok ? ((const uint2*)xr1)[lane] : (uint2){{0u, 0u}};
    *((uint2*)(&smem.main.xrot[row0][cw0])) = xv0;
    *((uint2*)(&smem.main.xrot[row1][cw1])) = xv1;
    xr0 += 128;
    xr1 += 128;
    WG_BARRIER();

    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      DENSE_WMMA_STEP(r0, kt);
      r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      DENSE_WMMA_STEP(r1, kt + 1);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    __builtin_amdgcn_sched_barrier(0);
    DENSE_WMMA_STEP(r0, 6);
    __builtin_amdgcn_sched_barrier(0);
    DENSE_WMMA_STEP(r1, 7);
    WG_BARRIER();
  }}
  #undef DENSE_WMMA_STEP

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.y_lds[WMMA_Y_ROW(j, half_w)][wave * 16 + lane16] = acc[j];
  }}
  WG_BARRIER();

  const int off = lane * 4;
  const half* sp = svh + col_base + off;
  const float s0 = (float)sp[0], s1 = (float)sp[1], s2 = (float)sp[2], s3 = (float)sp[3];
  #pragma unroll
  for (int r = 0; r < 2; r++) {{
    const int row = wave * 2 + r;
    if (row < n_tok_actual) {{
      float h0 = smem.y_lds[row][off + 0];
      float h1 = smem.y_lds[row][off + 1];
      float h2 = smem.y_lds[row][off + 2];
      float h3 = smem.y_lds[row][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h0 *= s0; h1 *= s1; h2 *= s2; h3 *= s3;
      {ep_store}
    }}
  }}
}}
"""
    return KernelSpec(
      name=kname,
      src=src,
      block_dim=(32, 8, 1),
      kernarg_signature=sig,
      kernarg_size=ksz,
      grid_rule="[out_features / 128, 1, 1]",
      description=f"Runtime-shaped EXL3 mul1 k2={k2} WMMA GEMM (n_tok_actual in 1..16, out={out_ct})",
    )

  if n_tok == 1:
    # Fast T=1 path: 256-elem x_lds chunking (halves WG_BARRIER count vs 128-elem, handles odd-128 tail!)
    ep_store1 = (
      """h2_t* dp = (h2_t*)(out + (size_t)(col_base + off));
      dp[0] = pack_f2_h2(h0, h1); dp[1] = pack_f2_h2(h2, h3);"""
      if out_fp16
      else """*((float4*)(out + (size_t)(col_base + off))) = (float4){h0, h1, h2, h3};"""
    )
    src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    {out_ct}* __restrict__ out,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh,
    int out_features,
    int in_features,
    int n_tok_actual) {{
  (void)n_tok_actual;
  SHARED_MEM union {{
    half  x_lds[256];
    float lds_y[128];
  }} smem;

  const int gidx0    = bid_x();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int tid      = wave * 32 + lane;
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int n_tiles  = out_features >> 4;
  const size_t row_stride_u32 = (size_t)n_tiles * {tile_u32}u;
  const int n_ch256  = in_features >> 8;
  const int has_rem  = (in_features >> 7) & 1;
  const int q        = lane & 3;
  const int c0       = lane >> 2;
  const exl3_Meta meta = exl3_make_meta(lane);

  float a0 = 0.0f, a1 = 0.0f;
  const unsigned int* tp = trellis + (size_t)n_tile * {tile_u32}u;

  #define STEP_T1(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    const h2_t* xp = (const h2_t*)(&smem.x_lds[(K_LOC)]); \\
    h2_t x0 = xp[q], x1 = xp[q + 4]; \\
    a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0); \\
    a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); \\
  }} while (0)

  #pragma nounroll
  for (int ch = 0; ch < n_ch256; ch++) {{
    if (tid < 128) {{
      ((h2_t*)&smem.x_lds[0])[tid] = ((const h2_t*)(x_rot + (size_t)(ch * 256)))[tid];
    }}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int i = 0; i < 14; i += 2) {{
      r1 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_T1(r0, i * 16);
      tp += row_stride_u32;
      r0 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_T1(r1, (i + 1) * 16);
      tp += row_stride_u32;
    }}
    r1 = exl3_load_raw(tp, meta, lane);
    tp += row_stride_u32;
    STEP_T1(r0, 224);
    STEP_T1(r1, 240);
    WG_BARRIER();
  }}

  if (has_rem) {{
    if (tid < 64) {{
      ((h2_t*)&smem.x_lds[0])[tid] = ((const h2_t*)(x_rot + (size_t)(n_ch256 * 256)))[tid];
    }}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int i = 0; i < 6; i += 2) {{
      r1 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_T1(r0, i * 16);
      tp += row_stride_u32;
      r0 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_T1(r1, (i + 1) * 16);
      tp += row_stride_u32;
    }}
    r1 = exl3_load_raw(tp, meta, lane);
    STEP_T1(r0, 96);
    STEP_T1(r1, 112);
    WG_BARRIER();
  }}
  #undef STEP_T1

  {{ float s0 = quad_sum(a0), s1 = quad_sum(a1);
     if (q == 0) {{ smem.lds_y[wave * 16 + c0] = s0; smem.lds_y[wave * 16 + c0 + 8] = s1; }} }}
  WG_BARRIER();

  if (wave == 0) {{
    const int off = lane * 4;
    float h0 = smem.lds_y[off + 0], h1 = smem.lds_y[off + 1];
    float h2 = smem.lds_y[off + 2], h3 = smem.lds_y[off + 3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    const half4 sv = *((const half4*)(svh + col_base + off));
    h0 *= (float)sv.x; h1 *= (float)sv.y; h2 *= (float)sv.z; h3 *= (float)sv.w;
    {ep_store1}
  }}
}}
"""
    return KernelSpec(
      name=kname,
      src=src,
      block_dim=(32, 8, 1),
      kernarg_signature=sig,
      kernarg_size=ksz,
      grid_rule="[out_features / 128, 1, 1]",
      description=f"Runtime-shaped EXL3 mul1 k2={k2} fdot2 GEMV (T=1 256-chunk, out={out_ct})",
    )

  # Path A: fdot2 for T in {5, 6}, 256-elem x_lds chunking (matches lds_y size = 0 extra LDS, halves WG_BARRIERs!)
  # All n_tok waves load their own row in parallel with 1 single uint4 (256-chunk) or uint2 (128-rem)!
  acc_decls = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
  # Split dot_lines into groups of <= 3 tokens with sched_barrier(0) so LLVM keeps live VGPRs <= 64!
  dot_groups = []
  for g0 in range(0, n_tok, 3):
    g1 = min(n_tok, g0 + 3)
    dot_groups.append(" ".join(
      f"{{ const h2_t* xp = (const h2_t*)(&smem.x_lds[{t}][k_loc]); "
      f"h2_t x0 = xp[q], x1 = xp[q + 4]; "
      f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
      f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
      for t in range(g0, g1)
    ))
  dot_lines = " __builtin_amdgcn_sched_barrier(0); ".join(dot_groups)
  red_lines = "\n  ".join(
    f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
    f"if (q == 0) {{ smem.lds_y[{t}][wave * 16 + c0] = s0; smem.lds_y[{t}][wave * 16 + c0 + 8] = s1; }} }}"
    for t in range(n_tok)
  )
  ep_store = (
    """h2_t* dp = (h2_t*)(out + (size_t)wave * (size_t)out_features + (size_t)(col_base + off));
    dp[0] = pack_f2_h2(h0, h1); dp[1] = pack_f2_h2(h2, h3);"""
    if out_fp16
    else """*((float4*)(out + (size_t)wave * (size_t)out_features + (size_t)(col_base + off))) = (float4){h0, h1, h2, h3};"""
  )
  # Optional fast early-exit path inside t5 when n_tok_actual <= 2 (saves 60% fdot2 ops for T=2!)
  t2_fast = ""
  if n_tok == 5:
    t2_fast = f"""
  if (n_tok_actual <= 2) {{
    float a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;
    #define STEP_T2(RAW_V, K_LOC) do {{ \\
      h2_t w[4]; \\
      exl3_decode_raw((RAW_V), meta, w); \\
      int k_loc = (K_LOC); \\
      const h2_t* xp0 = (const h2_t*)(&smem.x_lds[0][k_loc]); \\
      const h2_t* xp1 = (const h2_t*)(&smem.x_lds[1][k_loc]); \\
      h2_t x00 = xp0[q], x01 = xp0[q + 4], x10 = xp1[q], x11 = xp1[q + 4]; \\
      a0_0 = fdot2_u32(w[0], x00, a0_0); a0_0 = fdot2_u32(w[1], x01, a0_0); \\
      a1_0 = fdot2_u32(w[2], x00, a1_0); a1_0 = fdot2_u32(w[3], x01, a1_0); \\
      a0_1 = fdot2_u32(w[0], x10, a0_1); a0_1 = fdot2_u32(w[1], x11, a0_1); \\
      a1_1 = fdot2_u32(w[2], x10, a1_1); a1_1 = fdot2_u32(w[3], x11, a1_1); \\
    }} while (0)
    #pragma nounroll
    for (int ch = 0; ch < n_ch256; ch++) {{
      if (wave < 2) {{
        uint4 xv = wave_valid ? ((const uint4*)x_rot_w)[lane] : (uint4){{0u, 0u, 0u, 0u}};
        ((uint4*)&smem.x_lds[wave][0])[lane] = xv;
        x_rot_w += 256;
      }}
      WG_BARRIER();
      exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      exl3_Raw r1;
      #pragma nounroll
      for (int i = 0; i < 14; i += 2) {{
        r1 = exl3_load_raw(tp, meta, lane);
        __builtin_amdgcn_sched_barrier(0);
        STEP_T2(r0, i * 16);
        tp += row_stride_u32;
        r0 = exl3_load_raw(tp, meta, lane);
        __builtin_amdgcn_sched_barrier(0);
        STEP_T2(r1, (i + 1) * 16);
        tp += row_stride_u32;
      }}
      r1 = exl3_load_raw(tp, meta, lane);
      tp += row_stride_u32;
      STEP_T2(r0, 224);
      STEP_T2(r1, 240);
      WG_BARRIER();
    }}
    if (has_rem) {{
      if (wave < 2) {{
        uint2 xv = wave_valid ? ((const uint2*)x_rot_w)[lane] : (uint2){{0u, 0u}};
        ((uint2*)&smem.x_lds[wave][0])[lane] = xv;
      }}
      WG_BARRIER();
      exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      exl3_Raw r1;
      #pragma nounroll
      for (int i = 0; i < 6; i += 2) {{
        r1 = exl3_load_raw(tp, meta, lane);
        __builtin_amdgcn_sched_barrier(0);
        STEP_T2(r0, i * 16);
        tp += row_stride_u32;
        r0 = exl3_load_raw(tp, meta, lane);
        __builtin_amdgcn_sched_barrier(0);
        STEP_T2(r1, (i + 1) * 16);
        tp += row_stride_u32;
      }}
      r1 = exl3_load_raw(tp, meta, lane);
      STEP_T2(r0, 96);
      STEP_T2(r1, 112);
      WG_BARRIER();
    }}
    #undef STEP_T2
    {{ float s0 = quad_sum(a0_0), s1 = quad_sum(a1_0);
       if (q == 0) {{ smem.lds_y[0][wave * 16 + c0] = s0; smem.lds_y[0][wave * 16 + c0 + 8] = s1; }} }}
    {{ float s0 = quad_sum(a0_1), s1 = quad_sum(a1_1);
       if (q == 0) {{ smem.lds_y[1][wave * 16 + c0] = s0; smem.lds_y[1][wave * 16 + c0 + 8] = s1; }} }}
    WG_BARRIER();
    if (wave < n_tok_actual && wave < 2) {{
      const int off = lane * 4;
      float h0 = smem.lds_y[wave][off + 0];
      float h1 = smem.lds_y[wave][off + 1];
      float h2 = smem.lds_y[wave][off + 2];
      float h3 = smem.lds_y[wave][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      const half4 sv = *((const half4*)(svh + col_base + off));
      h0 *= (float)sv.x; h1 *= (float)sv.y; h2 *= (float)sv.z; h3 *= (float)sv.w;
      {ep_store}
    }}
    return;
  }}"""
  src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    {out_ct}* __restrict__ out,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh,
    int out_features,
    int in_features,
    int n_tok_actual) {{
  SHARED_MEM union {{
    half  x_lds[{n_tok}][256];
    float lds_y[{n_tok}][128];
  }} smem;

  const int gidx0    = bid_x();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int n_tiles  = out_features >> 4;
  const size_t row_stride_u32 = (size_t)n_tiles * {tile_u32}u;
  const int n_ch256  = in_features >> 8;
  const int has_rem  = (in_features >> 7) & 1;
  const int q        = lane & 3;
  const int c0       = lane >> 2;
  const exl3_Meta meta = exl3_make_meta(lane);

  const unsigned int* tp = trellis + (size_t)n_tile * {tile_u32}u;
  const int wave_valid = (wave < n_tok_actual);
  const half* x_rot_w  = x_rot + (size_t)wave * (size_t)in_features;
{t2_fast}

  {acc_decls}

  #define STEP_DENSE(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    __builtin_amdgcn_sched_barrier(0); \\
    int k_loc = (K_LOC); \\
    {dot_lines} \\
  }} while (0)

  #pragma nounroll
  for (int ch = 0; ch < n_ch256; ch++) {{
    if (wave < {n_tok}) {{
      uint4 xv = wave_valid ? ((const uint4*)x_rot_w)[lane] : (uint4){{0u, 0u, 0u, 0u}};
      ((uint4*)&smem.x_lds[wave][0])[lane] = xv;
      x_rot_w += 256;
    }}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int i = 0; i < 14; i += 2) {{
      r1 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_DENSE(r0, i * 16);
      tp += row_stride_u32;
      r0 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_DENSE(r1, (i + 1) * 16);
      tp += row_stride_u32;
    }}
    r1 = exl3_load_raw(tp, meta, lane);
    tp += row_stride_u32;
    STEP_DENSE(r0, 224);
    STEP_DENSE(r1, 240);
    WG_BARRIER();
  }}

  if (has_rem) {{
    if (wave < {n_tok}) {{
      uint2 xv = wave_valid ? ((const uint2*)x_rot_w)[lane] : (uint2){{0u, 0u}};
      ((uint2*)&smem.x_lds[wave][0])[lane] = xv;
    }}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int i = 0; i < 6; i += 2) {{
      r1 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_DENSE(r0, i * 16);
      tp += row_stride_u32;
      r0 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_DENSE(r1, (i + 1) * 16);
      tp += row_stride_u32;
    }}
    r1 = exl3_load_raw(tp, meta, lane);
    STEP_DENSE(r0, 96);
    STEP_DENSE(r1, 112);
    WG_BARRIER();
  }}
  #undef STEP_DENSE

  {red_lines}
  WG_BARRIER();

  if (wave < n_tok_actual && wave < {n_tok}) {{
    const int off = lane * 4;
    float h0 = smem.lds_y[wave][off + 0];
    float h1 = smem.lds_y[wave][off + 1];
    float h2 = smem.lds_y[wave][off + 2];
    float h3 = smem.lds_y[wave][off + 3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    const half4 sv = *((const half4*)(svh + col_base + off));
    h0 *= (float)sv.x; h1 *= (float)sv.y; h2 *= (float)sv.z; h3 *= (float)sv.w;
    {ep_store}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[out_features / 128, 1, 1]",
    description=f"Runtime-shaped EXL3 mul1 k2={k2} fdot2 GEMV (T<={n_tok} 256-chunk parallel load, out={out_ct})",
  )


# =============================================================================
# 14. Zero-Copy `pack_dsv41.py` / `experts.idx` Routed MoE (`dsv41_packed_moe_p1/p2/reduce`)
#     Directly addresses 64B-aligned `[w1.tr | w3.tr | w2.tr | w1.suh | w1.svh | ...]`
#     via `blob_ptrs[slot]` (64-bit GPU VA) + `metas[slot]` (exact 64B `ExpertIndexEntry`)!
# =============================================================================
def gen_dsv41_packed_moe_p1(
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  swiglu_limit: float = K.DSV41_SWIGLU_LIMIT,
  nt: bool = False,
) -> KernelSpec:
  """Zero-copy `pack_dsv41.py` / `experts.idx` Routed MoE Pass 1 (`w1 + w3 + Clamped SwiGLU * slot_w`).

  Works on BOTH `gfx1102` (Tier-0 VRAM) and `gfx1103` (Tier-1 DDR5 RAM) across multi-size-class
  arenas with ZERO repacking and dynamic `n_slots = grid.y`!
  """
  assert dim % 512 == 0 and inter_dim % 128 == 0
  n_wg_x = inter_dim // 128
  n_tiles = inter_dim // 16
  n_subs = dim // 512
  lim_lit = f"{float(swiglu_limit):.6f}f"
  kname = f"dsv41_packed_moe_p1{'_nt' if nt else ''}"
  sig, ksz = build_kernarg_signature([
    ("mid_out", "ptr_f16", "write"),
    ("x_in", "ptr_f16", "read"),
    ("blob_ptrs", "ptr_u64", "read"),
    ("metas", "ptr_expert_meta", "read"),
    ("tok_idx", "ptr_i32", "read"),
    ("slot_w", "ptr_f32", "read"),
  ])

  decs = "".join(K._gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt, raw_sad=True) for k2 in K.ROUTED_MOE_K2)

  def _branch_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""    case {k2}: {{
      const k{k2}_Meta meta = k{k2}_make_meta(lane);
      const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
      const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
      #define P1_C1_STEP(RAW_V, KT) do {{ \\
        h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
        const h2_t* xp = (const h2_t*)(&smem.xrot[(KT) * 16]); \\
        h2_t x0 = xp[q], x1 = xp[q + 4]; \\
        a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0); \\
        a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); \\
      }} while (0)
      #pragma nounroll
      for (int sb = 0; sb < {n_subs}; sb++) {{
        if (wave < 4) {{
          const int loc_off = wave * 128 + lane * 4;
          const int k_off = sb * 512 + loc_off;
          const half4 xv = *((const half4*)(x_in + (size_t)tok * {dim}u + (size_t)k_off));
          const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
          float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
          float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
          had_128_wave32(&h0, &h1, &h2, &h3, lane);
          h2_t* dst = (h2_t*)(&smem.xrot[loc_off]);
          h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
          dst[0] = d0; dst[1] = d1;
          half2_v hv0 = __builtin_bit_cast(half2_v, d0);
          half2_v hv1 = __builtin_bit_cast(half2_v, d1);
          xsum_acc += (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
        }}
        WG_BARRIER();
        k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        k{k2}_Raw r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        k{k2}_Raw r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        #pragma nounroll
        for (int kt = 0; kt < 28; kt += 4) {{
          __builtin_amdgcn_sched_barrier(0);
          P1_C1_STEP(r0, kt);
          r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          __builtin_amdgcn_sched_barrier(0);
          P1_C1_STEP(r1, kt + 1);
          r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          __builtin_amdgcn_sched_barrier(0);
          P1_C1_STEP(r2, kt + 2);
          r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          __builtin_amdgcn_sched_barrier(0);
          P1_C1_STEP(r3, kt + 3);
          r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        }}
        __builtin_amdgcn_sched_barrier(0);
        P1_C1_STEP(r0, 28);
        P1_C1_STEP(r1, 29);
        P1_C1_STEP(r2, 30);
        P1_C1_STEP(r3, 31);
        WG_BARRIER();
      }}
      #undef P1_C1_STEP
      break;
    }}"""

  cases_code = "\n".join(_branch_case(k2) for k2 in K.ROUTED_MOE_K2)
  src = _PREAMBLE_EXL3 + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ mid_out,
    const half* __restrict__ x_in,
    const uint64_t* __restrict__ blob_ptrs,
    const PackedExpertMeta* __restrict__ metas,
    const int* __restrict__ tok_idx,
    const float* __restrict__ slot_w) {{
  SHARED_MEM float gate_lds[128];
  SHARED_MEM float xsum_w[4];
  SHARED_MEM union {{
    half  xrot[512];
    float yrot[128];
  }} smem;

  const int gidx0  = bid_x();
  const int slot   = bid_y();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int tok    = WAVE_UNIFORM(tok_idx[slot]);
  const uint64_t bva = wave_uniform_u64(blob_ptrs[slot]);
  if (tok < 0 || bva == 0ull) return;

  const PackedExpertMeta* mp = metas + slot;
  const int k2_1 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w1);
  const int k2_3 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w3);
  if (k2_1 <= 0 || k2_3 <= 0) return;

  const unsigned char __attribute__((address_space(1)))* blob = (const unsigned char __attribute__((address_space(1)))*)bva;
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int q        = lane & 3;
  const int c0       = lane >> 2;

  // Branch 1: w1 (gate)
  {{
    const unsigned int off_tr  = (unsigned int)WAVE_UNIFORM((int)mp->off_w1_trellis);
    const unsigned int off_suh = (unsigned int)WAVE_UNIFORM((int)mp->off_w1_suh);
    const unsigned int off_svh = (unsigned int)WAVE_UNIFORM((int)mp->off_w1_svh);
    float a0 = 0.0f, a1 = 0.0f, xsum_acc = 0.0f;
    switch (k2_1) {{
{cases_code}
      default: return;
    }}
    float s0 = quad_sum(a0), s1 = quad_sum(a1);
    if (q == 0) {{ smem.yrot[wave * 16 + c0] = s0; smem.yrot[wave * 16 + c0 + 8] = s1; }}
    if (wave < 4) {{
      xsum_acc += shfl_xor1(xsum_acc); xsum_acc += shfl_xor2(xsum_acc);
      xsum_acc += shfl_xor4(xsum_acc); xsum_acc += shfl_xor8(xsum_acc);
      xsum_acc += shfl_xor16(xsum_acc);
      if (lane == 0) xsum_w[wave] = xsum_acc;
    }}
    WG_BARRIER();
    if (wave == 0) {{
      const int off = lane * 4;
      const float xb = (-10.3828125f) * (xsum_w[0] + xsum_w[1] + xsum_w[2] + xsum_w[3]);
      float h0 = 0.00676727294921875f * smem.yrot[off + 0] + xb;
      float h1 = 0.00676727294921875f * smem.yrot[off + 1] + xb;
      float h2 = 0.00676727294921875f * smem.yrot[off + 2] + xb;
      float h3 = 0.00676727294921875f * smem.yrot[off + 3] + xb;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      const half4 sv = *((const half4 __attribute__((address_space(1)))*)((const half __attribute__((address_space(1)))*)(blob + (size_t)off_svh) + col_base + off));
      gate_lds[off + 0] = h0 * (float)sv.x; gate_lds[off + 1] = h1 * (float)sv.y;
      gate_lds[off + 2] = h2 * (float)sv.z; gate_lds[off + 3] = h3 * (float)sv.w;
    }}
    WG_BARRIER();
  }}

  // Branch 2: w3 (up) + Clamped SwiGLU * slot_w[slot]
  {{
    const unsigned int off_tr  = (unsigned int)WAVE_UNIFORM((int)mp->off_w3_trellis);
    const unsigned int off_suh = (unsigned int)WAVE_UNIFORM((int)mp->off_w3_suh);
    const unsigned int off_svh = (unsigned int)WAVE_UNIFORM((int)mp->off_w3_svh);
    float a0 = 0.0f, a1 = 0.0f, xsum_acc = 0.0f;
    switch (k2_3) {{
{cases_code}
      default: return;
    }}
    float s0 = quad_sum(a0), s1 = quad_sum(a1);
    if (q == 0) {{ smem.yrot[wave * 16 + c0] = s0; smem.yrot[wave * 16 + c0 + 8] = s1; }}
    if (wave < 4) {{
      xsum_acc += shfl_xor1(xsum_acc); xsum_acc += shfl_xor2(xsum_acc);
      xsum_acc += shfl_xor4(xsum_acc); xsum_acc += shfl_xor8(xsum_acc);
      xsum_acc += shfl_xor16(xsum_acc);
      if (lane == 0) xsum_w[wave] = xsum_acc;
    }}
    WG_BARRIER();
    if (wave == 0) {{
      const int off = lane * 4;
      const float xb = (-10.3828125f) * (xsum_w[0] + xsum_w[1] + xsum_w[2] + xsum_w[3]);
      float h0 = 0.00676727294921875f * smem.yrot[off + 0] + xb;
      float h1 = 0.00676727294921875f * smem.yrot[off + 1] + xb;
      float h2 = 0.00676727294921875f * smem.yrot[off + 2] + xb;
      float h3 = 0.00676727294921875f * smem.yrot[off + 3] + xb;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      const half4 sv = *((const half4 __attribute__((address_space(1)))*)((const half __attribute__((address_space(1)))*)(blob + (size_t)off_svh) + col_base + off));
      const float up0 = h0 * (float)sv.x, up1 = h1 * (float)sv.y;
      const float up2 = h2 * (float)sv.z, up3 = h3 * (float)sv.w;
      const float u0 = (up0 > {lim_lit}) ? {lim_lit} : ((up0 < -{lim_lit}) ? -{lim_lit} : up0);
      const float u1 = (up1 > {lim_lit}) ? {lim_lit} : ((up1 < -{lim_lit}) ? -{lim_lit} : up1);
      const float u2 = (up2 > {lim_lit}) ? {lim_lit} : ((up2 < -{lim_lit}) ? -{lim_lit} : up2);
      const float u3 = (up3 > {lim_lit}) ? {lim_lit} : ((up3 < -{lim_lit}) ? -{lim_lit} : up3);
      const float g0 = (gate_lds[off + 0] > {lim_lit}) ? {lim_lit} : gate_lds[off + 0];
      const float g1 = (gate_lds[off + 1] > {lim_lit}) ? {lim_lit} : gate_lds[off + 1];
      const float g2 = (gate_lds[off + 2] > {lim_lit}) ? {lim_lit} : gate_lds[off + 2];
      const float g3 = (gate_lds[off + 3] > {lim_lit}) ? {lim_lit} : gate_lds[off + 3];
      const float ew = slot_w[slot];
      h2_t* dst = (h2_t*)(mid_out + (size_t)slot * {inter_dim}u + (size_t)(col_base + off));
      dst[0] = pack_f2_h2(fast_silu(g0) * u0 * ew, fast_silu(g1) * u1 * ew);
      dst[1] = pack_f2_h2(fast_silu(g2) * u2 * ew, fast_silu(g3) * u3 * ew);
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, n_slots, 1]",
    description=f"Zero-copy pack_dsv41.py routed MoE Pass 1 (w1+w3+SwiGLU, dynamic n_slots, nt={nt})",
  )


def gen_dsv41_packed_moe_p2(
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  nt: bool = False,
) -> KernelSpec:
  """Zero-copy `pack_dsv41.py` / `experts.idx` Routed MoE Pass 2 (`w2`: `mid [n_slots, 2304] -> slot_out [n_slots, 5120]` f32)."""
  assert dim % 128 == 0 and inter_dim % 256 == 0
  n_wg_x = dim // 128
  n_tiles = dim // 16
  sub_kt = 16
  n_subs = inter_dim // 256
  kname = f"dsv41_packed_moe_p2{'_nt' if nt else ''}"
  sig, ksz = build_kernarg_signature([
    ("slot_out", "ptr_f32", "write"),
    ("mid_in", "ptr_f16", "read"),
    ("blob_ptrs", "ptr_u64", "read"),
    ("metas", "ptr_expert_meta", "read"),
    ("tok_idx", "ptr_i32", "read"),
  ])

  decs = "".join(K._gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt, raw_sad=True) for k2 in K.ROUTED_MOE_K2)

  def _w2_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""    case {k2}: {{
      const k{k2}_Meta meta = k{k2}_make_meta(lane);
      const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
      const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
      #define P2_C1_STEP(RAW_V, KT) do {{ \\
        h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
        const h2_t* xp = (const h2_t*)(&smem.xrot[(KT) * 16]); \\
        h2_t x0 = xp[q], x1 = xp[q + 4]; \\
        a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0); \\
        a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); \\
      }} while (0)
      #pragma nounroll
      for (int sb = 0; sb < {n_subs}; sb++) {{
        if (wave < 2) {{
          const int loc_off = wave * 128 + lane * 4;
          const int k_off = sb * 256 + loc_off;
          const half4 mv = *((const half4*)(mid_in + (size_t)slot * {inter_dim}u + (size_t)k_off));
          const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
          float h0 = (float)mv.x * (float)sp.x, h1 = (float)mv.y * (float)sp.y;
          float h2 = (float)mv.z * (float)sp.z, h3 = (float)mv.w * (float)sp.w;
          had_128_wave32(&h0, &h1, &h2, &h3, lane);
          h2_t* dst = (h2_t*)(&smem.xrot[loc_off]);
          h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
          dst[0] = d0; dst[1] = d1;
          half2_v hv0 = __builtin_bit_cast(half2_v, d0);
          half2_v hv1 = __builtin_bit_cast(half2_v, d1);
          xsum_acc += (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
        }}
        WG_BARRIER();
        k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        k{k2}_Raw r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        k{k2}_Raw r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        #pragma nounroll
        for (int kt = 0; kt < {sub_kt - 4}; kt += 4) {{
          __builtin_amdgcn_sched_barrier(0);
          P2_C1_STEP(r0, kt);
          r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          __builtin_amdgcn_sched_barrier(0);
          P2_C1_STEP(r1, kt + 1);
          r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          __builtin_amdgcn_sched_barrier(0);
          P2_C1_STEP(r2, kt + 2);
          r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          __builtin_amdgcn_sched_barrier(0);
          P2_C1_STEP(r3, kt + 3);
          r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
        }}
        __builtin_amdgcn_sched_barrier(0);
        P2_C1_STEP(r0, {sub_kt - 4});
        P2_C1_STEP(r1, {sub_kt - 3});
        P2_C1_STEP(r2, {sub_kt - 2});
        P2_C1_STEP(r3, {sub_kt - 1});
        WG_BARRIER();
      }}
      #undef P2_C1_STEP
      break;
    }}"""

  cases_code = "\n".join(_w2_case(k2) for k2 in K.ROUTED_MOE_K2)
  src = _PREAMBLE_EXL3 + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ slot_out,
    const half* __restrict__ mid_in,
    const uint64_t* __restrict__ blob_ptrs,
    const PackedExpertMeta* __restrict__ metas,
    const int* __restrict__ tok_idx) {{
  SHARED_MEM float xsum_w[2];
  SHARED_MEM union {{
    half  xrot[256];
    float yrot[128];
  }} smem;

  const int gidx0    = bid_x();
  const int slot     = bid_y();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int tok      = WAVE_UNIFORM(tok_idx[slot]);
  const uint64_t bva = wave_uniform_u64(blob_ptrs[slot]);
  const int col_base = gidx0 * 128;

  if (tok < 0 || bva == 0ull) {{
    if (wave == 0) {{
      *((float4*)(slot_out + (size_t)slot * {dim}u + (size_t)(col_base + lane * 4))) = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    }}
    return;
  }}

  const PackedExpertMeta* mp = metas + slot;
  const int k2_2 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w2);
  if (k2_2 <= 0) {{
    if (wave == 0) {{
      *((float4*)(slot_out + (size_t)slot * {dim}u + (size_t)(col_base + lane * 4))) = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    }}
    return;
  }}

  const unsigned char __attribute__((address_space(1)))* blob = (const unsigned char __attribute__((address_space(1)))*)bva;
  const unsigned int off_tr  = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_trellis);
  const unsigned int off_suh = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_suh);
  const unsigned int off_svh = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_svh);
  const int n_tile = gidx0 * 8 + wave;
  const int q      = lane & 3;
  const int c0     = lane >> 2;
  float a0 = 0.0f, a1 = 0.0f, xsum_acc = 0.0f;

  switch (k2_2) {{
{cases_code}
    default: return;
  }}

  float s0 = quad_sum(a0), s1 = quad_sum(a1);
  if (q == 0) {{ smem.yrot[wave * 16 + c0] = s0; smem.yrot[wave * 16 + c0 + 8] = s1; }}
  if (wave < 2) {{
    xsum_acc += shfl_xor1(xsum_acc); xsum_acc += shfl_xor2(xsum_acc);
    xsum_acc += shfl_xor4(xsum_acc); xsum_acc += shfl_xor8(xsum_acc);
    xsum_acc += shfl_xor16(xsum_acc);
    if (lane == 0) xsum_w[wave] = xsum_acc;
  }}
  WG_BARRIER();
  if (wave == 0) {{
    const int off = lane * 4;
    const float xb = (-10.3828125f) * (xsum_w[0] + xsum_w[1]);
    float h0 = 0.00676727294921875f * smem.yrot[off + 0] + xb;
    float h1 = 0.00676727294921875f * smem.yrot[off + 1] + xb;
    float h2 = 0.00676727294921875f * smem.yrot[off + 2] + xb;
    float h3 = 0.00676727294921875f * smem.yrot[off + 3] + xb;
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    const half4 sv = *((const half4 __attribute__((address_space(1)))*)((const half __attribute__((address_space(1)))*)(blob + (size_t)off_svh) + col_base + off));
    *((float4*)(slot_out + (size_t)slot * {dim}u + (size_t)(col_base + off))) = (float4){{
      h0 * (float)sv.x, h1 * (float)sv.y, h2 * (float)sv.z, h3 * (float)sv.w,
    }};
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, n_slots, 1]",
    description=f"Zero-copy pack_dsv41.py routed MoE Pass 2 (w2, dynamic n_slots, nt={nt})",
  )


def gen_dsv41_packed_moe_p1_par(
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  swiglu_limit: float = K.DSV41_SWIGLU_LIMIT,
  nt: bool = False,
) -> KernelSpec:
  """Parallel `w1` + `w3` Routed MoE Pass 1 (`grid = [18, n_slots, 2]`, `bid_z=0` -> w1 gate at `[slot]`,
  `bid_z=1` -> w3 up at `[48 + slot]`). Eliminates the `18 = 12 + 6` wave cliff on 1-miss iGPU T2 (`36 WGs = 3x12 CUs`)!"""
  assert dim % 512 == 0 and inter_dim % 128 == 0
  n_wg_x = inter_dim // 128
  n_tiles = inter_dim // 16
  n_subs = dim // 512
  lim_lit = f"{float(swiglu_limit):.6f}f"
  kname = f"dsv41_packed_moe_p1_par{'_nt' if nt else ''}"
  sig, ksz = build_kernarg_signature([
    ("mid_out", "ptr_f16", "write"),
    ("x_in", "ptr_f16", "read"),
    ("blob_ptrs", "ptr_u64", "read"),
    ("metas", "ptr_expert_meta", "read"),
    ("tok_idx", "ptr_i32", "read"),
    ("slot_w", "ptr_f32", "read"),
  ])
  decs = "".join(K._gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt) for k2 in K.ROUTED_MOE_K2)

  def _branch_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""    case {k2}: {{
      const k{k2}_Meta meta = k{k2}_make_meta(lane);
      const unsigned int* tp = (const unsigned int*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
      const half* suh_p = (const half*)(blob + (size_t)off_suh);
      #pragma nounroll
      for (int sb = 0; sb < {n_subs}; sb++) {{
        if (wave < 4) {{
          const int loc_off = wave * 128 + lane * 4;
          const int k_off = sb * 512 + loc_off;
          const half4 xv = *((const half4*)(x_in + (size_t)tok * {dim}u + (size_t)k_off));
          const half4 sp = *((const half4*)(suh_p + k_off));
          float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
          float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
          had_128_wave32(&h0, &h1, &h2, &h3, lane);
          h2_t* dst = (h2_t*)(&smem.xrot[loc_off]);
          dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
        }}
        WG_BARRIER();
        k{k2}_Raw r0 = k{k2}_load_raw(tp, meta, lane); tp += {stride}u;
        k{k2}_Raw r1;
        #pragma nounroll
        for (int kt = 0; kt < 30; kt += 2) {{
          r1 = k{k2}_load_raw(tp, meta, lane);
          __builtin_amdgcn_sched_barrier(0);
          {{ h2_t w[4]; k{k2}_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot[kt * 16]);
             h2_t x0 = xp[q], x1 = xp[q + 4];
             a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
             a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
          tp += {stride}u;
          r0 = k{k2}_load_raw(tp, meta, lane);
          __builtin_amdgcn_sched_barrier(0);
          {{ h2_t w[4]; k{k2}_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot[(kt + 1) * 16]);
             h2_t x0 = xp[q], x1 = xp[q + 4];
             a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
             a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
          tp += {stride}u;
        }}
        r1 = k{k2}_load_raw(tp, meta, lane);
        __builtin_amdgcn_sched_barrier(0);
        {{ h2_t w[4]; k{k2}_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot[480]);
           h2_t x0 = xp[q], x1 = xp[q + 4];
           a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
           a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
        {{ h2_t w[4]; k{k2}_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot[496]);
           h2_t x0 = xp[q], x1 = xp[q + 4];
           a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
           a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
        tp += {stride}u;
        WG_BARRIER();
      }}
      break;
    }}"""

  cases_code = "\n".join(_branch_case(k2) for k2 in K.ROUTED_MOE_K2)
  src = _PREAMBLE_EXL3 + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ mid_out,
    const half* __restrict__ x_in,
    const uint64_t* __restrict__ blob_ptrs,
    const PackedExpertMeta* __restrict__ metas,
    const int* __restrict__ tok_idx,
    const float* __restrict__ slot_w) {{
  (void)slot_w;
  SHARED_MEM union {{
    half  xrot[512];
    float yrot[128];
  }} smem;

  const int gidx0  = bid_x();
  const int slot   = bid_y();
  const int is_up  = bid_z();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int tok    = WAVE_UNIFORM(tok_idx[slot]);
  const uint64_t bva = wave_uniform_u64(blob_ptrs[slot]);
  if (tok < 0 || bva == 0ull) return;

  const PackedExpertMeta* mp = metas + slot;
  const int k2_m = (int)WAVE_UNIFORM((unsigned int)(is_up ? mp->k2_w3 : mp->k2_w1));
  if (k2_m <= 0) return;

  const unsigned char* blob = (const unsigned char*)bva;
  const unsigned int off_tr  = (unsigned int)WAVE_UNIFORM((int)(is_up ? mp->off_w3_trellis : mp->off_w1_trellis));
  const unsigned int off_suh = (unsigned int)WAVE_UNIFORM((int)(is_up ? mp->off_w3_suh : mp->off_w1_suh));
  const unsigned int off_svh = (unsigned int)WAVE_UNIFORM((int)(is_up ? mp->off_w3_svh : mp->off_w1_svh));
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int q        = lane & 3;
  const int c0       = lane >> 2;

  float a0 = 0.0f, a1 = 0.0f;
  switch (k2_m) {{
{cases_code}
    default: return;
  }}
  float s0 = quad_sum(a0), s1 = quad_sum(a1);
  if (q == 0) {{ smem.yrot[wave * 16 + c0] = s0; smem.yrot[wave * 16 + c0 + 8] = s1; }}
  WG_BARRIER();
  if (wave == 0) {{
    const int off = lane * 4;
    float h0 = smem.yrot[off + 0], h1 = smem.yrot[off + 1];
    float h2 = smem.yrot[off + 2], h3 = smem.yrot[off + 3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    const half4 sv = *((const half4*)(blob + (size_t)off_svh + (size_t)(col_base + off) * 2u));
    float y0 = h0 * (float)sv.x, y1 = h1 * (float)sv.y;
    float y2 = h2 * (float)sv.z, y3 = h3 * (float)sv.w;
    if (is_up) {{
      y0 = (y0 > {lim_lit}) ? {lim_lit} : ((y0 < -{lim_lit}) ? -{lim_lit} : y0);
      y1 = (y1 > {lim_lit}) ? {lim_lit} : ((y1 < -{lim_lit}) ? -{lim_lit} : y1);
      y2 = (y2 > {lim_lit}) ? {lim_lit} : ((y2 < -{lim_lit}) ? -{lim_lit} : y2);
      y3 = (y3 > {lim_lit}) ? {lim_lit} : ((y3 < -{lim_lit}) ? -{lim_lit} : y3);
    }} else {{
      y0 = (y0 > {lim_lit}) ? {lim_lit} : y0;
      y1 = (y1 > {lim_lit}) ? {lim_lit} : y1;
      y2 = (y2 > {lim_lit}) ? {lim_lit} : y2;
      y3 = (y3 > {lim_lit}) ? {lim_lit} : y3;
    }}
    const size_t dst_slot = (size_t)slot + (is_up ? 48u : 0u);
    h2_t* dst = (h2_t*)(mid_out + dst_slot * {inter_dim}u + (size_t)(col_base + off));
    dst[0] = pack_f2_h2(y0, y1);
    dst[1] = pack_f2_h2(y2, y3);
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, n_slots, 2]",
    description=f"Parallel w1+w3 Routed MoE Pass 1 (grid=[18, n_slots, 2], 36 WGs for 1-miss iGPU T2, nt={nt})",
  )


def gen_dsv41_packed_moe_p2_swiglu(
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  nt: bool = False,
) -> KernelSpec:
  """Routed MoE Pass 2 with fused inline `fast_silu(gate) * up * slot_w` on `mid_in` (`[slot]` & `[48+slot]`)."""
  assert dim % 128 == 0 and inter_dim % 256 == 0
  n_wg_x = dim // 128
  n_tiles = dim // 16
  sub_kt = 16
  n_subs = inter_dim // 256
  kname = f"dsv41_packed_moe_p2_swiglu{'_nt' if nt else ''}"
  sig, ksz = build_kernarg_signature([
    ("slot_out", "ptr_f32", "write"),
    ("mid_in", "ptr_f16", "read"),
    ("blob_ptrs", "ptr_u64", "read"),
    ("metas", "ptr_expert_meta", "read"),
    ("tok_idx", "ptr_i32", "read"),
    ("slot_w", "ptr_f32", "read"),
  ])
  decs = "".join(K._gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt) for k2 in K.ROUTED_MOE_K2)

  def _w2_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""    case {k2}: {{
      const k{k2}_Meta meta = k{k2}_make_meta(lane);
      const unsigned int* tp = (const unsigned int*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
      const half* suh_p = (const half*)(blob + (size_t)off_suh);
      #pragma nounroll
      for (int sb = 0; sb < {n_subs}; sb++) {{
        if (wave < 2) {{
          const int loc_off = wave * 128 + lane * 4;
          const int k_off = sb * 256 + loc_off;
          const half4 gv = *((const half4*)(mid_in + (size_t)slot * {inter_dim}u + (size_t)k_off));
          const half4 uv = *((const half4*)(mid_in + (size_t)(slot + 48) * {inter_dim}u + (size_t)k_off));
          const half4 sp = *((const half4*)(suh_p + k_off));
          float h0 = fast_silu((float)gv.x) * (float)uv.x * ew * (float)sp.x;
          float h1 = fast_silu((float)gv.y) * (float)uv.y * ew * (float)sp.y;
          float h2 = fast_silu((float)gv.z) * (float)uv.z * ew * (float)sp.z;
          float h3 = fast_silu((float)gv.w) * (float)uv.w * ew * (float)sp.w;
          had_128_wave32(&h0, &h1, &h2, &h3, lane);
          h2_t* dst = (h2_t*)(&smem.xrot[loc_off]);
          dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
        }}
        WG_BARRIER();
        k{k2}_Raw r0 = k{k2}_load_raw(tp, meta, lane); tp += {stride}u;
        k{k2}_Raw r1;
        #pragma nounroll
        for (int kt = 0; kt < {sub_kt - 2}; kt += 2) {{
          r1 = k{k2}_load_raw(tp, meta, lane);
          __builtin_amdgcn_sched_barrier(0);
          {{ h2_t w[4]; k{k2}_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot[kt * 16]);
             h2_t x0 = xp[q], x1 = xp[q + 4];
             a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
             a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
          tp += {stride}u;
          r0 = k{k2}_load_raw(tp, meta, lane);
          __builtin_amdgcn_sched_barrier(0);
          {{ h2_t w[4]; k{k2}_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot[(kt + 1) * 16]);
             h2_t x0 = xp[q], x1 = xp[q + 4];
             a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
             a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
          tp += {stride}u;
        }}
        r1 = k{k2}_load_raw(tp, meta, lane);
        __builtin_amdgcn_sched_barrier(0);
        {{ h2_t w[4]; k{k2}_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot[{(sub_kt - 2) * 16}]);
           h2_t x0 = xp[q], x1 = xp[q + 4];
           a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
           a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
        {{ h2_t w[4]; k{k2}_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot[{(sub_kt - 1) * 16}]);
           h2_t x0 = xp[q], x1 = xp[q + 4];
           a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
           a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
        tp += {stride}u;
        WG_BARRIER();
      }}
      break;
    }}"""

  cases_code = "\n".join(_w2_case(k2) for k2 in K.ROUTED_MOE_K2)
  src = _PREAMBLE_EXL3 + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ slot_out,
    const half* __restrict__ mid_in,
    const uint64_t* __restrict__ blob_ptrs,
    const PackedExpertMeta* __restrict__ metas,
    const int* __restrict__ tok_idx,
    const float* __restrict__ slot_w) {{
  SHARED_MEM union {{
    half  xrot[256];
    float yrot[128];
  }} smem;

  const int gidx0    = bid_x();
  const int slot     = bid_y();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int tok      = WAVE_UNIFORM(tok_idx[slot]);
  const uint64_t bva = wave_uniform_u64(blob_ptrs[slot]);
  const int col_base = gidx0 * 128;

  if (tok < 0 || bva == 0ull) {{
    if (wave == 0) {{
      *((float4*)(slot_out + (size_t)slot * {dim}u + (size_t)(col_base + lane * 4))) = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    }}
    return;
  }}

  const PackedExpertMeta* mp = metas + slot;
  const int k2_2 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w2);
  if (k2_2 <= 0) {{
    if (wave == 0) {{
      *((float4*)(slot_out + (size_t)slot * {dim}u + (size_t)(col_base + lane * 4))) = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    }}
    return;
  }}

  const unsigned char __attribute__((address_space(1)))* blob = (const unsigned char __attribute__((address_space(1)))*)bva;
  const unsigned int off_tr  = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_trellis);
  const unsigned int off_suh = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_suh);
  const unsigned int off_svh = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_svh);
  const float ew             = slot_w[slot];
  const int n_tile = gidx0 * 8 + wave;
  const int q      = lane & 3;
  const int c0     = lane >> 2;

  float a0 = 0.0f, a1 = 0.0f;
  switch (k2_2) {{
{cases_code}
    default: return;
  }}

  float s0 = quad_sum(a0), s1 = quad_sum(a1);
  if (q == 0) {{ smem.yrot[wave * 16 + c0] = s0; smem.yrot[wave * 16 + c0 + 8] = s1; }}
  WG_BARRIER();

  if (wave == 0) {{
    const int off = lane * 4;
    float h0 = smem.yrot[off + 0], h1 = smem.yrot[off + 1];
    float h2 = smem.yrot[off + 2], h3 = smem.yrot[off + 3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    const half4 sv = *((const half4*)(blob + (size_t)off_svh + (size_t)(col_base + off) * 2u));
    *((float4*)(slot_out + (size_t)slot * {dim}u + (size_t)(col_base + off))) = (float4){{
      h0 * (float)sv.x, h1 * (float)sv.y, h2 * (float)sv.z, h3 * (float)sv.w,
    }};
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, n_slots, 1]",
    description=f"Routed MoE Pass 2 with fused inline SwiGLU*slot_w (pairs with p1_par, nt={nt})",
  )


def gen_dsv41_packed_moe_reduce() -> KernelSpec:
  """Deterministic ordered slot reduction (`slot_out [T*top_k, dim] -> out [T, dim]` f32, dynamic `top_k` & `dim`, 0 atomics)."""
  kname = "dsv41_packed_moe_reduce"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f32", "write"),
    ("slot_out", "ptr_f32", "read"),
    ("tok_idx", "ptr_i32", "read"),
    ("top_k", "i32", "scalar"),
    ("dim", "i32", "scalar"),
  ])
  src = _PREAMBLE + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ out,
    const float* __restrict__ slot_out,
    const int* __restrict__ tok_idx,
    int top_k,
    int dim) {{
  const int col_blk = bid_x();
  const int tok     = bid_y();
  const int lane    = tid_x();
  const int col_off = col_blk * 128 + lane * 4;
  if (col_off >= dim) return;
  float4 acc = {{0.0f, 0.0f, 0.0f, 0.0f}};
  for (int k = 0; k < top_k; k++) {{
    const int sj = tok * top_k + k;
    if (WAVE_UNIFORM(tok_idx[sj]) >= 0) {{
      acc += *((const float4*)(slot_out + (size_t)sj * (size_t)dim + (size_t)col_off));
    }}
  }}
  *((float4*)(out + (size_t)tok * (size_t)dim + (size_t)col_off)) = acc;
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[dim / 128, n_tok, 1]",
    description="Deterministic ordered MoE slot reduction across dynamic top_k (6 backbone / 3 DSpark), 0 atomics",
  )


# =============================================================================
# 14b. Grouped Multi-Token Packed MoE (`dsv41_packed_moe_grp_p1/p2/reduce`)
#      Reads each unique expert's EXL3 weights ONCE across `cnt in 1..16` tokens:
#        - `cnt == 1`: fast Wave32 `fdot2` path (0 overhead vs single-token!)
#        - `cnt in 2..16`: RDNA3 16x16x16 `WMMA` path (8 waves x 2 rows/wave, 0 spills!)
# =============================================================================
def gen_dsv41_packed_moe_grp_p1(
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  swiglu_limit: float = K.DSV41_SWIGLU_LIMIT,
  nt: bool = False,
) -> KernelSpec:
  """Grouped Multi-Token zero-copy `pack_dsv41.py` Routed MoE Pass 1 (`w1 + w3 + Clamped SwiGLU * slot_w`)."""
  assert dim % 512 == 0 and inter_dim % 128 == 0
  n_wg_x = inter_dim // 128
  n_tiles = inter_dim // 16
  n_subs = dim // 512
  n_kb = dim // 128
  lim_lit = f"{float(swiglu_limit):.6f}f"
  kname = f"dsv41_packed_moe_grp_p1{'_nt' if nt else ''}"
  sig, ksz = build_kernarg_signature([
    ("mid_out", "ptr_f16", "write"),
    ("x_in", "ptr_f16", "read"),
    ("blob_ptrs", "ptr_u64", "read"),
    ("metas", "ptr_expert_meta", "read"),
    ("grp_tok_off", "ptr_i32", "read"),
    ("grp_tok_cnt", "ptr_i32", "read"),
    ("slot_tok_idx", "ptr_i32", "read"),
    ("slot_w", "ptr_f32", "read"),
  ])

  decs = "".join(K._gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt) for k2 in K.ROUTED_MOE_K2)

  def _c1_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""        case {k2}: {{
          int lane_k = lane;
          asm volatile ("" : "+v"(lane_k));
          const k{k2}_Meta meta = k{k2}_make_meta(lane_k);
          const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
          const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
          #pragma nounroll
          for (int sb = 0; sb < {n_subs}; sb++) {{
            if (wave < 4) {{
              const int loc_off = wave * 128 + lane_k * 4;
              const int k_off = sb * 512 + loc_off;
              const half4 xv = *((const half4*)(x_in + (size_t)tok0 * {dim}u + (size_t)k_off));
              const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
              float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
              float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
              had_128_wave32(&h0, &h1, &h2, &h3, lane_k);
              h2_t* dst = (h2_t*)(&smem.xrot1[loc_off]);
              dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
            }}
            WG_BARRIER();
            k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r1;
            #pragma nounroll
            for (int kt = 0; kt < 30; kt += 2) {{
              r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k);
              __builtin_amdgcn_sched_barrier(0);
              {{ h2_t w[4]; k{k2}_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[kt * 16]);
                 h2_t x0 = xp[q], x1 = xp[q + 4];
                 a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
                 a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
              tp += {stride}u;
              r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k);
              __builtin_amdgcn_sched_barrier(0);
              {{ h2_t w[4]; k{k2}_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[(kt + 1) * 16]);
                 h2_t x0 = xp[q], x1 = xp[q + 4];
                 a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
                 a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
              tp += {stride}u;
            }}
            r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k);
            __builtin_amdgcn_sched_barrier(0);
            {{ h2_t w[4]; k{k2}_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[480]);
               h2_t x0 = xp[q], x1 = xp[q + 4];
               a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
               a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
            {{ h2_t w[4]; k{k2}_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[496]);
               h2_t x0 = xp[q], x1 = xp[q + 4];
               a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
               a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
            tp += {stride}u;
            WG_BARRIER();
          }}
          break;
        }}"""

  def _wmma_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""        case {k2}: {{
          int lane_k = lane;
          asm volatile ("" : "+v"(lane_k));
          const k{k2}_Meta meta = k{k2}_make_meta(lane_k);
          const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
          const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
          const int c0_w = lane_k >> 2;
          const int q_w  = lane_k & 3;
          const int l16  = lane_k & 15;
          const int cw0_w = (((lane_k >> 1) ^ ((wave * 2 + 0) & 7)) << 3) | ((lane_k & 1) << 2);
          const int cw1_w = (((lane_k >> 1) ^ ((wave * 2 + 1) & 7)) << 3) | ((lane_k & 1) << 2);
          const int b_sw_w = (c0_w >> 2) & 1;
          const int b_sw_r = (l16 >> 2) & 1;
          h2_t* b0_lo = (h2_t*)(&smem.wmma.b_lds[wave][c0_w][b_sw_w * 8]);
          h2_t* b0_hi = (h2_t*)(&smem.wmma.b_lds[wave][c0_w][(1 ^ b_sw_w) * 8]);
          h2_t* b1_lo = (h2_t*)(&smem.wmma.b_lds[wave][c0_w + 8][b_sw_w * 8]);
          h2_t* b1_hi = (h2_t*)(&smem.wmma.b_lds[wave][c0_w + 8][(1 ^ b_sw_w) * 8]);
          #if defined(__GFX12__)
          #define GRP_P1_WMMA_STEP(RAW_V, KT) do {{ \\
            h2_t w[4]; \\
            k{k2}_decode_raw((RAW_V), meta, w); \\
            b0_lo[q_w] = w[0]; b0_hi[q_w] = w[1]; \\
            b1_lo[q_w] = w[2]; b1_hi[q_w] = w[3]; \\
            __builtin_amdgcn_wave_barrier(); \\
            wmma_frag_t bf = *((const wmma_frag_t*)(&smem.wmma.b_lds[wave][l16][(half_w ^ b_sw_r) * 8])); \\
            wmma_frag_t af = *((const wmma_frag_t*)(&smem.wmma.xrot[l16][(((KT) * 2 + half_w) ^ (l16 & 7)) * 8])); \\
            acc = WMMA_OP(af, bf, acc); \\
          }} while (0)
          #else
          #define GRP_P1_WMMA_STEP(RAW_V, KT) do {{ \\
            h2_t w[4]; \\
            k{k2}_decode_raw((RAW_V), meta, w); \\
            b0_lo[q_w] = w[0]; b0_hi[q_w] = w[1]; \\
            b1_lo[q_w] = w[2]; b1_hi[q_w] = w[3]; \\
            __builtin_amdgcn_wave_barrier(); \\
            WmmaFragPair bf_u; \\
            bf_u.lo = *((const uint4*)(&smem.wmma.b_lds[wave][l16][b_sw_r * 8])); \\
            bf_u.hi = *((const uint4*)(&smem.wmma.b_lds[wave][l16][(1 ^ b_sw_r) * 8])); \\
            const int a_c8 = ((KT) * 2) ^ (l16 & 7); \\
            WmmaFragPair af_u; \\
            af_u.lo = *((const uint4*)(&smem.wmma.xrot[l16][a_c8 * 8])); \\
            af_u.hi = *((const uint4*)(&smem.wmma.xrot[l16][(a_c8 ^ 1) * 8])); \\
            acc = WMMA_OP(__builtin_bit_cast(wmma_frag_t, af_u), __builtin_bit_cast(wmma_frag_t, bf_u), acc); \\
          }} while (0)
          #endif
          #pragma nounroll
          for (int kb = 0; kb < {n_kb}; kb++) {{
            const int k_off = kb * 128 + lane_k * 4;
            const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
            const float s0 = (float)sp.x, s1 = (float)sp.y, s2 = (float)sp.z, s3 = (float)sp.w;
            #pragma unroll
            for (int r = 0; r < 2; r++) {{
              const int row = wave * 2 + r;
              const int cw  = (r == 0) ? cw0_w : cw1_w;
              h2_t* dst = (h2_t*)(&smem.wmma.xrot[row][cw]);
              if (row < cnt) {{
                const int tok = WAVE_UNIFORM(tok_lds[row]);
                const half4 xv = *((const half4*)(x_in + (size_t)tok * {dim}u + (size_t)k_off));
                float h0 = (float)xv.x * s0, h1 = (float)xv.y * s1;
                float h2 = (float)xv.z * s2, h3 = (float)xv.w * s3;
                had_128_wave32(&h0, &h1, &h2, &h3, lane_k);
                dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
              }} else {{
                dst[0] = 0u; dst[1] = 0u;
              }}
            }}
            WG_BARRIER();
            k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r1;
            #pragma nounroll
            for (int kt = 0; kt < 6; kt += 2) {{
              r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP_P1_WMMA_STEP(r0, kt);
              r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP_P1_WMMA_STEP(r1, kt + 1);
            }}
            r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP_P1_WMMA_STEP(r0, 6);
            __builtin_amdgcn_sched_barrier(0);
            GRP_P1_WMMA_STEP(r1, 7);
            WG_BARRIER();
          }}
          #undef GRP_P1_WMMA_STEP
          break;
        }}"""

  c1_cases = "\n".join(_c1_case(k2) for k2 in K.ROUTED_MOE_K2)
  wmma_cases = "\n".join(_wmma_case(k2) for k2 in K.ROUTED_MOE_K2)

  src = _PREAMBLE_EXL3 + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ mid_out,
    const half* __restrict__ x_in,
    const uint64_t* __restrict__ blob_ptrs,
    const PackedExpertMeta* __restrict__ metas,
    const int* __restrict__ grp_tok_off,
    const int* __restrict__ grp_tok_cnt,
    const int* __restrict__ slot_tok_idx,
    const float* __restrict__ slot_w) {{
  SHARED_MEM union {{
    struct {{
      half xrot[16][128];
      half b_lds[8][16][16];
    }} wmma;
    float y_lds[16][128];
    half  xrot1[512];
  }} smem;
  SHARED_MEM float gate_lds[16][128];
  SHARED_MEM int   tok_lds[16];
  SHARED_MEM float sw_lds[16];

  const int gidx0  = bid_x();
  const int grp    = bid_y();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int cnt    = WAVE_UNIFORM(grp_tok_cnt[grp]);
  const int off_s  = WAVE_UNIFORM(grp_tok_off[grp]);
  const uint64_t bva = wave_uniform_u64(blob_ptrs[grp]);
  if (cnt <= 0 || cnt > 16 || bva == 0ull) return;

  const PackedExpertMeta* mp = metas + grp;
  const int k2_1 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w1);
  const int k2_3 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w3);
  if (k2_1 <= 0 || k2_3 <= 0) return;

  if (wave == 0 && lane < cnt) {{
    tok_lds[lane] = slot_tok_idx[off_s + lane];
    sw_lds[lane]  = slot_w[off_s + lane];
  }}
  WG_BARRIER();

  const unsigned char __attribute__((address_space(1)))* blob = (const unsigned char __attribute__((address_space(1)))*)bva;
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int lane16   = lane & 15;
  const int half_w   = lane >> 4;
  const int q        = lane & 3;
  const int c0       = lane >> 2;
  struct WmmaFragPair {{ uint4 lo; uint4 hi; }};

  #pragma nounroll
  for (int br = 0; br < 2; br++) {{
    const int k2               = (br == 0) ? k2_1 : k2_3;
    const unsigned int off_tr  = (unsigned int)WAVE_UNIFORM((int)((br == 0) ? mp->off_w1_trellis : mp->off_w3_trellis));
    const unsigned int off_suh = (unsigned int)WAVE_UNIFORM((int)((br == 0) ? mp->off_w1_suh : mp->off_w3_suh));

    if (cnt == 1) {{
      const int tok0 = WAVE_UNIFORM(tok_lds[0]);
      float a0 = 0.0f, a1 = 0.0f;
      switch (k2) {{
{c1_cases}
        default: return;
      }}
      float s0 = quad_sum(a0), s1 = quad_sum(a1);
      if (q == 0) {{ smem.y_lds[0][wave * 16 + c0] = s0; smem.y_lds[0][wave * 16 + c0 + 8] = s1; }}
    }} else {{
      float8 acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
      switch (k2) {{
{wmma_cases}
        default: return;
      }}
      #pragma unroll
      for (int j = 0; j < 8; j++) {{
        smem.y_lds[WMMA_Y_ROW(j, half_w)][wave * 16 + lane16] = acc[j];
      }}
    }}
    WG_BARRIER();

    int lane_ep = lane;
    asm volatile ("" : "+v"(lane_ep));
    const unsigned int off_svh = (unsigned int)WAVE_UNIFORM((int)((br == 0) ? mp->off_w1_svh : mp->off_w3_svh));
    const int off = lane_ep * 4;
    const half4 sv = *((const half4 __attribute__((address_space(1)))*)((const half __attribute__((address_space(1)))*)(blob + (size_t)off_svh) + col_base + off));
    const float sv0 = (float)sv.x, sv1 = (float)sv.y, sv2 = (float)sv.z, sv3 = (float)sv.w;
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      const int row = wave * 2 + r;
      if (row < cnt) {{
        float h0 = smem.y_lds[row][off + 0], h1 = smem.y_lds[row][off + 1];
        float h2 = smem.y_lds[row][off + 2], h3 = smem.y_lds[row][off + 3];
        had_128_wave32(&h0, &h1, &h2, &h3, lane_ep);
        if (br == 0) {{
          gate_lds[row][off + 0] = h0 * sv0;
          gate_lds[row][off + 1] = h1 * sv1;
          gate_lds[row][off + 2] = h2 * sv2;
          gate_lds[row][off + 3] = h3 * sv3;
        }} else {{
          const float up0 = h0 * sv0, up1 = h1 * sv1, up2 = h2 * sv2, up3 = h3 * sv3;
          const float u0 = (up0 > {lim_lit}) ? {lim_lit} : ((up0 < -{lim_lit}) ? -{lim_lit} : up0);
          const float u1 = (up1 > {lim_lit}) ? {lim_lit} : ((up1 < -{lim_lit}) ? -{lim_lit} : up1);
          const float u2 = (up2 > {lim_lit}) ? {lim_lit} : ((up2 < -{lim_lit}) ? -{lim_lit} : up2);
          const float u3 = (up3 > {lim_lit}) ? {lim_lit} : ((up3 < -{lim_lit}) ? -{lim_lit} : up3);
          const float g0 = (gate_lds[row][off + 0] > {lim_lit}) ? {lim_lit} : gate_lds[row][off + 0];
          const float g1 = (gate_lds[row][off + 1] > {lim_lit}) ? {lim_lit} : gate_lds[row][off + 1];
          const float g2 = (gate_lds[row][off + 2] > {lim_lit}) ? {lim_lit} : gate_lds[row][off + 2];
          const float g3 = (gate_lds[row][off + 3] > {lim_lit}) ? {lim_lit} : gate_lds[row][off + 3];
          const float ew = sw_lds[row];
          h2_t* dst = (h2_t*)(mid_out + (size_t)(off_s + row) * {inter_dim}u + (size_t)(col_base + off));
          dst[0] = pack_f2_h2(fast_silu(g0) * u0 * ew, fast_silu(g1) * u1 * ew);
          dst[1] = pack_f2_h2(fast_silu(g2) * u2 * ew, fast_silu(g3) * u3 * ew);
        }}
      }}
    }}
    if (br == 0) WG_BARRIER();
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, n_groups, 1]",
    description=f"Grouped multi-token (cnt in 1..16) pack_dsv41.py MoE P1 (cnt=1 fdot2, cnt>=2 WMMA, nt={nt})",
  )


def gen_dsv41_packed_moe_grp_p2(
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  nt: bool = False,
) -> KernelSpec:
  """Grouped Multi-Token zero-copy `pack_dsv41.py` Routed MoE Pass 2 (`w2`: `mid [n_active_slots, 2304] -> slot_out [n_active_slots, 5120]` f32)."""
  assert dim % 128 == 0 and inter_dim % 256 == 0
  n_wg_x = dim // 128
  n_tiles = dim // 16
  sub_kt = 16
  n_subs = inter_dim // 256
  n_kb = inter_dim // 128
  kname = f"dsv41_packed_moe_grp_p2{'_nt' if nt else ''}"
  sig, ksz = build_kernarg_signature([
    ("slot_out", "ptr_f32", "write"),
    ("mid_in", "ptr_f16", "read"),
    ("blob_ptrs", "ptr_u64", "read"),
    ("metas", "ptr_expert_meta", "read"),
    ("grp_tok_off", "ptr_i32", "read"),
    ("grp_tok_cnt", "ptr_i32", "read"),
  ])

  decs = "".join(K._gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt) for k2 in K.ROUTED_MOE_K2)

  def _c1_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""      case {k2}: {{
        const k{k2}_Meta meta = k{k2}_make_meta(lane);
        const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
        const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
        #pragma nounroll
        for (int sb = 0; sb < {n_subs}; sb++) {{
          if (wave < 2) {{
            const int loc_off = wave * 128 + lane * 4;
            const int k_off = sb * 256 + loc_off;
            const half4 mv = *((const half4*)(mid_in + (size_t)off_s * {inter_dim}u + (size_t)k_off));
            const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
            float h0 = (float)mv.x * (float)sp.x, h1 = (float)mv.y * (float)sp.y;
            float h2 = (float)mv.z * (float)sp.z, h3 = (float)mv.w * (float)sp.w;
            had_128_wave32(&h0, &h1, &h2, &h3, lane);
            h2_t* dst = (h2_t*)(&smem.xrot1[loc_off]);
            dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
          }}
          WG_BARRIER();
          k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          k{k2}_Raw r1;
          #pragma nounroll
          for (int kt = 0; kt < {sub_kt - 2}; kt += 2) {{
            r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane);
            __builtin_amdgcn_sched_barrier(0);
            {{ h2_t w[4]; k{k2}_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[kt * 16]);
               h2_t x0 = xp[q], x1 = xp[q + 4];
               a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
               a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
            tp += {stride}u;
            r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane);
            __builtin_amdgcn_sched_barrier(0);
            {{ h2_t w[4]; k{k2}_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[(kt + 1) * 16]);
               h2_t x0 = xp[q], x1 = xp[q + 4];
               a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
               a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
            tp += {stride}u;
          }}
          r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane);
          __builtin_amdgcn_sched_barrier(0);
          {{ h2_t w[4]; k{k2}_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[{(sub_kt - 2) * 16}]);
             h2_t x0 = xp[q], x1 = xp[q + 4];
             a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
             a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
          {{ h2_t w[4]; k{k2}_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[{(sub_kt - 1) * 16}]);
             h2_t x0 = xp[q], x1 = xp[q + 4];
             a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
             a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
          tp += {stride}u;
          WG_BARRIER();
        }}
        break;
      }}"""

  def _wmma_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""      case {k2}: {{
        int lane_k = lane;
        asm volatile ("" : "+v"(lane_k));
        const k{k2}_Meta meta = k{k2}_make_meta(lane_k);
        const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
        const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
        const int c0_w = lane_k >> 2;
        const int q_w  = lane_k & 3;
        const int l16  = lane_k & 15;
        const int b_sw_w = (c0_w >> 2) & 1;
        const int b_sw_r = (l16 >> 2) & 1;
        h2_t* b0_lo = (h2_t*)(&smem.wmma.b_lds[wave][c0_w][b_sw_w * 8]);
        h2_t* b0_hi = (h2_t*)(&smem.wmma.b_lds[wave][c0_w][(1 ^ b_sw_w) * 8]);
        h2_t* b1_lo = (h2_t*)(&smem.wmma.b_lds[wave][c0_w + 8][b_sw_w * 8]);
        h2_t* b1_hi = (h2_t*)(&smem.wmma.b_lds[wave][c0_w + 8][(1 ^ b_sw_w) * 8]);
        #if defined(__GFX12__)
        #define GRP_P2_WMMA_STEP(RAW_V, KT) do {{ \\
          h2_t w[4]; \\
          k{k2}_decode_raw((RAW_V), meta, w); \\
          b0_lo[q_w] = w[0]; b0_hi[q_w] = w[1]; \\
          b1_lo[q_w] = w[2]; b1_hi[q_w] = w[3]; \\
          __builtin_amdgcn_wave_barrier(); \\
          wmma_frag_t bf = *((const wmma_frag_t*)(&smem.wmma.b_lds[wave][l16][(half_w ^ b_sw_r) * 8])); \\
          wmma_frag_t af = *((const wmma_frag_t*)(&smem.wmma.xrot[l16][(((KT) * 2 + half_w) ^ (l16 & 7)) * 8])); \\
          acc = WMMA_OP(af, bf, acc); \\
        }} while (0)
        #else
        #define GRP_P2_WMMA_STEP(RAW_V, KT) do {{ \\
          h2_t w[4]; \\
          k{k2}_decode_raw((RAW_V), meta, w); \\
          b0_lo[q_w] = w[0]; b0_hi[q_w] = w[1]; \\
          b1_lo[q_w] = w[2]; b1_hi[q_w] = w[3]; \\
          __builtin_amdgcn_wave_barrier(); \\
          WmmaFragPair bf_u; \\
          bf_u.lo = *((const uint4*)(&smem.wmma.b_lds[wave][l16][b_sw_r * 8])); \\
          bf_u.hi = *((const uint4*)(&smem.wmma.b_lds[wave][l16][(1 ^ b_sw_r) * 8])); \\
          const int a_c8 = ((KT) * 2) ^ (l16 & 7); \\
          WmmaFragPair af_u; \\
          af_u.lo = *((const uint4*)(&smem.wmma.xrot[l16][a_c8 * 8])); \\
          af_u.hi = *((const uint4*)(&smem.wmma.xrot[l16][(a_c8 ^ 1) * 8])); \\
          acc = WMMA_OP(__builtin_bit_cast(wmma_frag_t, af_u), __builtin_bit_cast(wmma_frag_t, bf_u), acc); \\
        }} while (0)
        #endif
        #pragma nounroll
        for (int kb = 0; kb < {n_kb}; kb++) {{
          const int k_off = kb * 128 + lane_k * 4;
          const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
          const float s0 = (float)sp.x, s1 = (float)sp.y, s2 = (float)sp.z, s3 = (float)sp.w;
          #pragma unroll
          for (int r = 0; r < 2; r++) {{
            const int row = wave * 2 + r;
            const int cw  = (r == 0) ? cw0 : cw1;
            h2_t* dst = (h2_t*)(&smem.wmma.xrot[row][cw]);
            if (row < cnt) {{
              const half4 mv = *((const half4*)(mid_in + (size_t)(off_s + row) * {inter_dim}u + (size_t)k_off));
              float h0 = (float)mv.x * s0, h1 = (float)mv.y * s1;
              float h2 = (float)mv.z * s2, h3 = (float)mv.w * s3;
              had_128_wave32(&h0, &h1, &h2, &h3, lane_k);
              dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
            }} else {{
              dst[0] = 0u; dst[1] = 0u;
            }}
          }}
          WG_BARRIER();
          k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
          k{k2}_Raw r1;
          #pragma nounroll
          for (int kt = 0; kt < 6; kt += 2) {{
            r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP_P2_WMMA_STEP(r0, kt);
            r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP_P2_WMMA_STEP(r1, kt + 1);
          }}
          r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
          __builtin_amdgcn_sched_barrier(0);
          GRP_P2_WMMA_STEP(r0, 6);
          __builtin_amdgcn_sched_barrier(0);
          GRP_P2_WMMA_STEP(r1, 7);
          WG_BARRIER();
        }}
        #undef GRP_P2_WMMA_STEP
        break;
      }}"""

  c1_cases = "\n".join(_c1_case(k2) for k2 in K.ROUTED_MOE_K2)
  wmma_cases = "\n".join(_wmma_case(k2) for k2 in K.ROUTED_MOE_K2)

  src = _PREAMBLE_EXL3 + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ slot_out,
    const half* __restrict__ mid_in,
    const uint64_t* __restrict__ blob_ptrs,
    const PackedExpertMeta* __restrict__ metas,
    const int* __restrict__ grp_tok_off,
    const int* __restrict__ grp_tok_cnt) {{
  SHARED_MEM union {{
    struct {{
      half xrot[16][128];
      half b_lds[8][16][16];
    }} wmma;
    float y_lds[16][128];
    half  xrot1[256];
  }} smem;

  const int gidx0    = bid_x();
  const int grp      = bid_y();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int cnt      = WAVE_UNIFORM(grp_tok_cnt[grp]);
  const int off_s    = WAVE_UNIFORM(grp_tok_off[grp]);
  const uint64_t bva = wave_uniform_u64(blob_ptrs[grp]);
  const int col_base = gidx0 * 128;
  if (cnt <= 0 || cnt > 16 || bva == 0ull) return;

  const PackedExpertMeta* mp = metas + grp;
  const int k2_2 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w2);
  if (k2_2 <= 0) return;

  const unsigned char __attribute__((address_space(1)))* blob  = (const unsigned char __attribute__((address_space(1)))*)bva;
  const unsigned int off_tr  = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_trellis);
  const unsigned int off_suh = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_suh);
  const unsigned int off_svh = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_svh);
  const int n_tile = gidx0 * 8 + wave;
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int q      = lane & 3;
  const int c0     = lane >> 2;
  const int cw0    = (((lane >> 1) ^ ((wave * 2 + 0) & 7)) << 3) | ((lane & 1) << 2);
  const int cw1    = (((lane >> 1) ^ ((wave * 2 + 1) & 7)) << 3) | ((lane & 1) << 2);
  struct WmmaFragPair {{ uint4 lo; uint4 hi; }};

  if (cnt == 1) {{
    float a0 = 0.0f, a1 = 0.0f;
    switch (k2_2) {{
{c1_cases}
      default: return;
    }}
    float s0 = quad_sum(a0), s1 = quad_sum(a1);
    if (q == 0) {{ smem.y_lds[0][wave * 16 + c0] = s0; smem.y_lds[0][wave * 16 + c0 + 8] = s1; }}
  }} else {{
    float8 acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    switch (k2_2) {{
{wmma_cases}
      default: return;
    }}
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      smem.y_lds[WMMA_Y_ROW(j, half_w)][wave * 16 + lane16] = acc[j];
    }}
  }}
  WG_BARRIER();

  const int off = lane * 4;
  const half4 sv = *((const half4 __attribute__((address_space(1)))*)((const half __attribute__((address_space(1)))*)(blob + (size_t)off_svh) + col_base + off));
  const float sv0 = (float)sv.x, sv1 = (float)sv.y, sv2 = (float)sv.z, sv3 = (float)sv.w;
  #pragma unroll
  for (int r = 0; r < 2; r++) {{
    const int row = wave * 2 + r;
    if (row < cnt) {{
      float h0 = smem.y_lds[row][off + 0], h1 = smem.y_lds[row][off + 1];
      float h2 = smem.y_lds[row][off + 2], h3 = smem.y_lds[row][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      *((float4*)(slot_out + (size_t)(off_s + row) * {dim}u + (size_t)(col_base + off))) = (float4){{
        h0 * sv0, h1 * sv1, h2 * sv2, h3 * sv3,
      }};
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, n_groups, 1]",
    description=f"Grouped multi-token (cnt in 1..16) pack_dsv41.py MoE P2 (cnt=1 fdot2, cnt>=2 WMMA, nt={nt})",
  )


def gen_dsv41_packed_moe_grp_reduce() -> KernelSpec:
  """Deterministic ordered reduction from grouped `slot_out [n_active_slots, dim]` via `tok_slot_map [n_tok, top_k]` -> `out [n_tok, dim]` f32 (0 atomics)."""
  kname = "dsv41_packed_moe_grp_reduce"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f32", "write"),
    ("slot_out", "ptr_f32", "read"),
    ("tok_slot_map", "ptr_i32", "read"),
    ("top_k", "i32", "scalar"),
    ("dim", "i32", "scalar"),
  ])
  src = _PREAMBLE + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ out,
    const float* __restrict__ slot_out,
    const int* __restrict__ tok_slot_map,
    int top_k,
    int dim) {{
  const int col_blk = bid_x();
  const int tok     = bid_y();
  const int lane    = tid_x();
  const int col_off = col_blk * 128 + lane * 4;
  if (col_off >= dim) return;
  float4 acc = {{0.0f, 0.0f, 0.0f, 0.0f}};
  for (int k = 0; k < top_k; k++) {{
    const int s = WAVE_UNIFORM(tok_slot_map[(size_t)tok * (size_t)top_k + (size_t)k]);
    if (s >= 0) {{
      acc += *((const float4*)(slot_out + (size_t)s * (size_t)dim + (size_t)col_off));
    }}
  }}
  *((float4*)(out + (size_t)tok * (size_t)dim + (size_t)col_off)) = acc;
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[dim / 128, n_tok, 1]",
    description="Deterministic ordered grouped MoE reduction via tok_slot_map[T, top_k] (0 atomics)",
  )


# =============================================================================
# NumPy CPU Reference Implementations (Exact Ground Truth for All Extra Ops)
# =============================================================================
def rms_norm_f16_ref(x: np.ndarray, weight: np.ndarray, eps: float = 1e-20) -> np.ndarray:
  xf = np.asarray(x, dtype=np.float32)
  wf = np.asarray(weight, dtype=np.float32)
  var = np.mean(xf * xf, axis=-1, keepdims=True)
  y = xf / np.sqrt(var + np.float32(eps)) * wf
  return np.clip(y, -65504.0, 65504.0).astype(np.float16)


def hc_mixes_proj_ref(x: np.ndarray, hc_fn: np.ndarray, eps: float = 1e-20) -> np.ndarray:
  xf = np.asarray(x, dtype=np.float32)
  if xf.ndim == 3:
    xf = xf.reshape(xf.shape[0], -1)
  wf = np.asarray(hc_fn, dtype=np.float32)
  rstd = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
  return ((xf @ wf.T) * rstd).astype(np.float32)


def hc_pre_f16_ref(x: np.ndarray, pre: np.ndarray) -> np.ndarray:
  xf = np.asarray(x, dtype=np.float32)  # [T, 4, D]
  pf = np.asarray(pre, dtype=np.float32)  # [T, 4]
  y = np.sum(pf[..., None] * xf, axis=1)
  return np.clip(y, -65504.0, 65504.0).astype(np.float16)


def hc_post_f16_ref(sub_out: np.ndarray, res: np.ndarray, post: np.ndarray, comb: np.ndarray) -> np.ndarray:
  sf = np.asarray(sub_out, dtype=np.float32)  # [T, D]
  rf = np.asarray(res, dtype=np.float32)      # [T, 4, D]
  pf = np.asarray(post, dtype=np.float32)     # [T, 4]
  cf = np.asarray(comb, dtype=np.float32)     # [T, 4, 4]
  y = pf[..., None] * sf[:, None, :] + np.einsum("tij,tid->tjd", cf, rf)
  return np.clip(y, -65504.0, 65504.0).astype(np.float16)


def hc_mean_tap_f16_ref(h: np.ndarray) -> np.ndarray:
  hf = np.asarray(h, dtype=np.float32)
  return np.clip(np.mean(hf, axis=1), -65504.0, 65504.0).astype(np.float16)


def engram_gate_add_f16_ref(
  h: np.ndarray,
  kv: np.ndarray,
  qw: np.ndarray,
  kw: np.ndarray,
  token_mask: np.ndarray | None = None,
  eps: float = 1e-20,
) -> np.ndarray:
  hf = np.asarray(h, dtype=np.float32)       # [T, 4, D]
  T, hc, D = hf.shape
  kvf = np.asarray(kv, dtype=np.float32)     # [T, 5*D]
  key = kvf[:, : hc * D].reshape(T, hc, D)
  val = kvf[:, hc * D :]                     # [T, D]
  w = np.asarray(qw, dtype=np.float32) * np.asarray(kw, dtype=np.float32)  # [4, D]
  rstd = (
    1.0 / np.sqrt(np.mean(hf * hf, axis=-1) + np.float32(eps))
    * (1.0 / np.sqrt(np.mean(key * key, axis=-1) + np.float32(eps)))
  )
  dot = np.sum(hf * w[None, :, :] * key, axis=-1) * rstd * (D ** -0.5)
  mag = np.sqrt(np.maximum(np.abs(dot), 1e-6))
  signed = np.where(dot < 0.0, -mag, mag)
  gate = 1.0 / (1.0 + np.exp(-signed))
  if token_mask is not None:
    gate = np.where(np.asarray(token_mask)[:, None] != 0, gate, 0.0)
  out = hf + gate[..., None] * val[:, None, :]
  return np.clip(out, -65504.0, 65504.0).astype(np.float16)


def rope_tail_f16_ref(
  x: np.ndarray,
  cos_tbl: np.ndarray,
  sin_tbl: np.ndarray,
  pos_ids: np.ndarray,
  rope_dim: int = 64,
  inverse: bool = False,
) -> np.ndarray:
  xf = np.asarray(x, dtype=np.float32).copy()  # [T, H, D]
  D = xf.shape[-1]
  nope_d = D - rope_dim
  half_rd = rope_dim // 2
  pos = np.asarray(pos_ids, dtype=np.int32)
  c = np.asarray(cos_tbl, dtype=np.float32)[pos][:, None, :]  # [T, 1, half_rd]
  s = np.asarray(sin_tbl, dtype=np.float32)[pos][:, None, :]
  tail = xf[..., nope_d:].reshape(*xf.shape[:-1], half_rd, 2)
  re, im = tail[..., 0], tail[..., 1]
  if inverse:
    ore = re * c + im * s
    oim = im * c - re * s
  else:
    ore = re * c - im * s
    oim = re * s + im * c
  xf[..., nope_d:] = np.stack([ore, oim], axis=-1).reshape(*xf.shape[:-1], rope_dim)
  return np.clip(xf, -65504.0, 65504.0).astype(np.float16)


def kv_ring_scatter_f16_ref(
  window_kv_cache: np.ndarray,
  kv: np.ndarray,
  start_pos: int,
  window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
  cache = np.asarray(window_kv_cache, dtype=np.float16).copy()
  kv_h = np.asarray(kv, dtype=np.float16)
  n_tok = kv_h.shape[0]
  t_start = max(0, n_tok - window_size)
  for t in range(t_start, n_tok):
    cache[(start_pos + t) % window_size] = kv_h[t]

  win_k = min(n_tok, window_size) if start_pos == 0 else window_size
  idxs = np.empty((n_tok, win_k), dtype=np.int32)
  if start_pos == 0:
    for t in range(n_tok):
      base = max(t - window_size + 1, 0)
      for j in range(win_k):
        idxs[t, j] = base + j if base + j <= t else -1
  else:
    for t in range(n_tok):
      pos = start_pos + t
      oldest = (pos % window_size) + 1
      for j in range(win_k):
        slot = oldest + j
        if slot >= window_size:
          slot -= window_size
        idxs[t, j] = slot if slot <= pos else -1
  return cache, idxs


def compressor_r2_pool_f16_ref(
  kv_in: np.ndarray,
  score_in: np.ndarray,
  kv_state: np.ndarray,
  score_state: np.ndarray,
  norm_w: np.ndarray,
  start_pos: int,
  eps: float = 1e-20,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
  k_st = np.asarray(kv_state, dtype=np.float32).copy()
  s_st = np.asarray(score_state, dtype=np.float32).copy()
  kvf = np.asarray(kv_in, dtype=np.float32)
  scf = np.asarray(score_in, dtype=np.float32)
  n_tok, D = kvf.shape

  def _pool_pair(k0: np.ndarray, k1: np.ndarray, s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    m = np.maximum(s0, s1)
    e0 = np.exp(s0 - m)
    e1 = np.exp(s1 - m)
    p = (k0 * e0 + k1 * e1) / (e0 + e1)
    ph = np.clip(p, -65504.0, 65504.0).astype(np.float16)
    return rms_norm_f16_ref(ph, norm_w, eps=eps)

  if start_pos == 0:
    n_pairs = n_tok // 2
    if n_tok % 2 == 1:
      k_st[0] = kvf[-1]
      s_st[0] = scf[-1]
    if n_pairs == 0:
      return None, k_st, s_st
    k0 = kvf[0 : 2 * n_pairs : 2]
    k1 = kvf[1 : 2 * n_pairs : 2]
    s0 = scf[0 : 2 * n_pairs : 2]
    s1 = scf[1 : 2 * n_pairs : 2]
    return _pool_pair(k0, k1, s0, s1), k_st, s_st

  slot = start_pos % 2
  k_st[slot] = kvf[0]
  s_st[slot] = scf[0]
  if (start_pos + 1) % 2 != 0:
    return None, k_st, s_st
  out = _pool_pair(k_st[0:1], k_st[1:2], s_st[0:1], s_st[1:2])
  return out, k_st, s_st


def indexer_weights_scale_f16_ref(
  x: np.ndarray,
  w_proj: np.ndarray,
  scale: float = (128.0 ** -0.5) * (32.0 ** -0.5),
) -> np.ndarray:
  return ((np.asarray(x, dtype=np.float32) @ np.asarray(w_proj, dtype=np.float32).T) * np.float32(scale)).astype(np.float32)


def indexer_mask_candidate_topk_ref(
  scores: np.ndarray,
  start_pos: int,
  ratio: int,
  index_topk: int,
  offset: int,
  *,
  mode: int = 0,
  cand_mask: np.ndarray | None = None,
  cand_topk_blocks: int = 2048,
  cand_block_size: int = 8,
) -> tuple[np.ndarray, np.ndarray | None]:
  sc = np.asarray(scores, dtype=np.float32).copy()  # [M, Tc]
  M, Tc = sc.shape
  topk = min(index_topk, Tc)
  out_cm = None if mode != 1 else np.zeros((M, Tc), dtype=np.uint8)
  out_idxs = np.empty((M, topk), dtype=np.int32)

  for m in range(M):
    cl = ((m + 1) // ratio) if start_pos == 0 else Tc
    if cl < Tc:
      sc[m, cl:] = -np.inf
    if mode == 2:
      assert cand_mask is not None
      sc[m, cand_mask[m] == 0] = -np.inf
    elif mode == 1:
      assert out_cm is not None
      num_blocks = (Tc + cand_block_size - 1) // cand_block_size
      pad = num_blocks * cand_block_size - Tc
      row_p = np.pad(sc[m], (0, pad), constant_values=-np.inf).reshape(num_blocks, cand_block_size)
      bscores = row_p.max(axis=-1)
      last_blk = (cl - 1) // cand_block_size if cl > 0 else -1
      if 0 <= last_blk < num_blocks:
        bscores[last_blk] = np.inf
      k_blk = min(cand_topk_blocks, num_blocks)
      top_b = np.argpartition(-bscores, k_blk - 1)[:k_blk]
      for b in top_b:
        if bscores[b] > -np.inf:
          j0 = int(b) * cand_block_size
          j1 = min(j0 + cand_block_size, Tc)
          out_cm[m, j0:j1] = 1

    if Tc <= index_topk:
      idxs = np.arange(Tc, dtype=np.int32)
    else:
      sel = np.argpartition(-sc[m], topk - 1)[:topk]
      idxs = np.sort(sel.astype(np.int32))
    out_idxs[m] = np.where(idxs < cl, idxs + offset, -1).astype(np.int32)
  return out_idxs, out_cm


def dspark_markov_gemv_argmax_ref(
  markov_w2: np.ndarray,
  markov_emb: np.ndarray,
  base_logits: np.ndarray,
) -> tuple[np.ndarray, int]:
  bias = np.asarray(markov_w2, dtype=np.float32) @ np.asarray(markov_emb, dtype=np.float32)
  logits = np.asarray(base_logits, dtype=np.float32) + bias
  return logits.astype(np.float32), int(np.argmax(logits))


def dspark_conf_dot_ref(x: np.ndarray, markov_emb: np.ndarray, proj: np.ndarray) -> np.ndarray:
  cat = np.concatenate([np.asarray(x, dtype=np.float32), np.asarray(markov_emb, dtype=np.float32)], axis=-1)
  return (cat @ np.asarray(proj, dtype=np.float32)).astype(np.float32)


def dsv41_packed_moe_ref(
  x_in: np.ndarray,
  blobs: list[bytes],
  entries: list[Any],
  tok_idx: np.ndarray,
  slot_w: np.ndarray,
  top_k: int,
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  swiglu_limit: float = K.DSV41_SWIGLU_LIMIT,
) -> np.ndarray:
  """Exact NumPy reference reading directly from `pack_dsv41.py` 64B-aligned expert blobs + `ExpertIndexEntry`."""
  n_tok = x_in.shape[0]
  out = np.zeros((n_tok, dim), dtype=np.float32)
  for s, (blob, ent) in enumerate(zip(blobs, entries)):
    t = int(tok_idx[s])
    if t < 0:
      continue
    mv = memoryview(blob)
    w1_tr = np.frombuffer(mv[ent.off_w1_trellis : ent.off_w1_trellis + (dim // 16) * (inter_dim // 16) * (ent.k2_w1 * 8) * 2], dtype=np.int16).reshape(dim // 16, inter_dim // 16, ent.k2_w1 * 8)
    w3_tr = np.frombuffer(mv[ent.off_w3_trellis : ent.off_w3_trellis + (dim // 16) * (inter_dim // 16) * (ent.k2_w3 * 8) * 2], dtype=np.int16).reshape(dim // 16, inter_dim // 16, ent.k2_w3 * 8)
    w2_tr = np.frombuffer(mv[ent.off_w2_trellis : ent.off_w2_trellis + (inter_dim // 16) * (dim // 16) * (ent.k2_w2 * 8) * 2], dtype=np.int16).reshape(inter_dim // 16, dim // 16, ent.k2_w2 * 8)
    w1_suh = np.frombuffer(mv[ent.off_w1_suh : ent.off_w1_suh + dim * 2], dtype=np.float16)
    w1_svh = np.frombuffer(mv[ent.off_w1_svh : ent.off_w1_svh + inter_dim * 2], dtype=np.float16)
    w3_suh = np.frombuffer(mv[ent.off_w3_suh : ent.off_w3_suh + dim * 2], dtype=np.float16)
    w3_svh = np.frombuffer(mv[ent.off_w3_svh : ent.off_w3_svh + inter_dim * 2], dtype=np.float16)
    w2_suh = np.frombuffer(mv[ent.off_w2_suh : ent.off_w2_suh + inter_dim * 2], dtype=np.float16)
    w2_svh = np.frombuffer(mv[ent.off_w2_svh : ent.off_w2_svh + dim * 2], dtype=np.float16)
    y_e = K.dsv41_moe_expert_swiglu_ref(
      x_in[t : t + 1],
      w1_tr, w1_suh, w1_svh, ent.k2_w1,
      w3_tr, w3_suh, w3_svh, ent.k2_w3,
      w2_tr, w2_suh, w2_svh, ent.k2_w2,
      weight=np.array([[slot_w[s]]], dtype=np.float32),
      swiglu_limit=swiglu_limit,
    )
    out[t] += y_e[0]
  return out


def dsv41_packed_moe_grp_ref(
  x_in: np.ndarray,
  unique_blobs: list[bytes],
  unique_entries: list[Any],
  grp_tok_off: np.ndarray,
  grp_tok_cnt: np.ndarray,
  slot_tok_idx: np.ndarray,
  slot_w: np.ndarray,
  tok_slot_map: np.ndarray,
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  swiglu_limit: float = K.DSV41_SWIGLU_LIMIT,
) -> np.ndarray:
  """Exact NumPy reference for Grouped Multi-Token Packed MoE (`grp_p1 -> grp_p2 -> grp_reduce`)."""
  n_tok = x_in.shape[0]
  n_active_slots = int(slot_tok_idx.shape[0])
  slot_out = np.zeros((n_active_slots, dim), dtype=np.float32)
  for g, (blob, ent) in enumerate(zip(unique_blobs, unique_entries)):
    off = int(grp_tok_off[g])
    cnt = int(grp_tok_cnt[g])
    if cnt <= 0:
      continue
    mv = memoryview(blob)
    w1_tr = np.frombuffer(mv[ent.off_w1_trellis : ent.off_w1_trellis + (dim // 16) * (inter_dim // 16) * (ent.k2_w1 * 8) * 2], dtype=np.int16).reshape(dim // 16, inter_dim // 16, ent.k2_w1 * 8)
    w3_tr = np.frombuffer(mv[ent.off_w3_trellis : ent.off_w3_trellis + (dim // 16) * (inter_dim // 16) * (ent.k2_w3 * 8) * 2], dtype=np.int16).reshape(dim // 16, inter_dim // 16, ent.k2_w3 * 8)
    w2_tr = np.frombuffer(mv[ent.off_w2_trellis : ent.off_w2_trellis + (inter_dim // 16) * (dim // 16) * (ent.k2_w2 * 8) * 2], dtype=np.int16).reshape(inter_dim // 16, dim // 16, ent.k2_w2 * 8)
    w1_suh = np.frombuffer(mv[ent.off_w1_suh : ent.off_w1_suh + dim * 2], dtype=np.float16)
    w1_svh = np.frombuffer(mv[ent.off_w1_svh : ent.off_w1_svh + inter_dim * 2], dtype=np.float16)
    w3_suh = np.frombuffer(mv[ent.off_w3_suh : ent.off_w3_suh + dim * 2], dtype=np.float16)
    w3_svh = np.frombuffer(mv[ent.off_w3_svh : ent.off_w3_svh + inter_dim * 2], dtype=np.float16)
    w2_suh = np.frombuffer(mv[ent.off_w2_suh : ent.off_w2_suh + inter_dim * 2], dtype=np.float16)
    w2_svh = np.frombuffer(mv[ent.off_w2_svh : ent.off_w2_svh + dim * 2], dtype=np.float16)
    toks = slot_tok_idx[off : off + cnt]
    ws = slot_w[off : off + cnt].reshape(cnt, 1).astype(np.float32)
    y_grp = K.dsv41_moe_expert_swiglu_ref(
      x_in[toks],
      w1_tr, w1_suh, w1_svh, ent.k2_w1,
      w3_tr, w3_suh, w3_svh, ent.k2_w3,
      w2_tr, w2_suh, w2_svh, ent.k2_w2,
      weight=ws,
      swiglu_limit=swiglu_limit,
    )
    slot_out[off : off + cnt] = y_grp

  out = np.zeros((n_tok, dim), dtype=np.float32)
  top_k = tok_slot_map.shape[1]
  for t in range(n_tok):
    for k in range(top_k):
      s = int(tok_slot_map[t, k])
      if s >= 0:
        out[t] += slot_out[s]
  return out


def gen_dsv41_packed_moe_grp6_p1(
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  swiglu_limit: float = K.DSV41_SWIGLU_LIMIT,
  nt: bool = False,
) -> KernelSpec:
  """Lean register-only fdot2 Grouped MoE Pass 1 (`cnt in 1..6`, ZERO WMMA, ZERO b_lds, 6 KB LDS!)."""
  assert dim % 512 == 0 and inter_dim % 128 == 0
  n_wg_x = inter_dim // 128
  n_tiles = inter_dim // 16
  n_subs1 = dim // 512
  n_subs2 = dim // 256
  n_kb = dim // 128
  lim_lit = f"{float(swiglu_limit):.6f}f"
  kname = f"dsv41_packed_moe_grp6_p1{'_nt' if nt else ''}"
  sig, ksz = build_kernarg_signature([
    ("mid_out", "ptr_f16", "write"),
    ("x_in", "ptr_f16", "read"),
    ("blob_ptrs", "ptr_u64", "read"),
    ("metas", "ptr_expert_meta", "read"),
    ("grp_tok_off", "ptr_i32", "read"),
    ("grp_tok_cnt", "ptr_i32", "read"),
    ("slot_tok_idx", "ptr_i32", "read"),
    ("slot_w", "ptr_f32", "read"),
  ])

  decs = "".join(K._gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt, raw_sad=True) for k2 in K.ROUTED_MOE_K2)

  def _c1_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""        case {k2}: {{
          int lane_k = lane;
          asm volatile ("" : "+v"(lane_k));
          const k{k2}_Meta meta = k{k2}_make_meta(lane_k);
          const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
          const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
          #define GRP6_P1_C1_STEP(RAW_V, KT) do {{ \\
            h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
            const h2_t* xp = (const h2_t*)(&smem.xrot1[(KT) * 16]); \\
            h2_t x0 = xp[q], x1 = xp[q + 4]; \\
            a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0); \\
            a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); \\
          }} while (0)
          #pragma nounroll
          for (int sb = 0; sb < {n_subs1}; sb++) {{
            if (wave < 4) {{
              const int loc_off = wave * 128 + lane_k * 4;
              const int k_off = sb * 512 + loc_off;
              const half4 xv = *((const half4*)(x_in + (size_t)tok0 * {dim}u + (size_t)k_off));
              const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
              float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
              float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
              had_128_wave32(&h0, &h1, &h2, &h3, lane_k);
              h2_t* dst = (h2_t*)(&smem.xrot1[loc_off]);
              h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
              dst[0] = d0; dst[1] = d1;
              half2_v hv0 = __builtin_bit_cast(half2_v, d0);
              half2_v hv1 = __builtin_bit_cast(half2_v, d1);
              xsum_acc += (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
            }}
            WG_BARRIER();
            k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            #pragma nounroll
            for (int kt = 0; kt < 28; kt += 4) {{
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C1_STEP(r0, kt);
              r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C1_STEP(r1, kt + 1);
              r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C1_STEP(r2, kt + 2);
              r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C1_STEP(r3, kt + 3);
              r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            }}
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P1_C1_STEP(r0, 28);
            GRP6_P1_C1_STEP(r1, 29);
            GRP6_P1_C1_STEP(r2, 30);
            GRP6_P1_C1_STEP(r3, 31);
            WG_BARRIER();
          }}
          #undef GRP6_P1_C1_STEP
          break;
        }}"""

  def _c2_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""        case {k2}: {{
          int lane_k = lane;
          asm volatile ("" : "+v"(lane_k));
          const k{k2}_Meta meta = k{k2}_make_meta(lane_k);
          const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
          const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
          #define GRP6_P1_C2_STEP(RAW_V, KT) do {{ \\
            h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
            const h2_t* xp0 = (const h2_t*)(&smem.xrot2[0][(KT) * 16]); \\
            const h2_t* xp1 = (const h2_t*)(&smem.xrot2[1][(KT) * 16]); \\
            h2_t x00 = xp0[q], x01 = xp0[q + 4], x10 = xp1[q], x11 = xp1[q + 4]; \\
            a00 = fdot2_u32(w[0], x00, a00); a00 = fdot2_u32(w[1], x01, a00); \\
            a10 = fdot2_u32(w[2], x00, a10); a10 = fdot2_u32(w[3], x01, a10); \\
            a01 = fdot2_u32(w[0], x10, a01); a01 = fdot2_u32(w[1], x11, a01); \\
            a11 = fdot2_u32(w[2], x10, a11); a11 = fdot2_u32(w[3], x11, a11); \\
          }} while (0)
          #pragma nounroll
          for (int sb = 0; sb < {n_subs2}; sb++) {{
            if (wave < 4) {{
              const int r_id = wave >> 1;
              const int sub_h = wave & 1;
              const int loc_off = sub_h * 128 + lane_k * 4;
              const int k_off = sb * 256 + loc_off;
              const int tok = (r_id == 0) ? tok0 : tok1;
              const half4 xv = *((const half4*)(x_in + (size_t)tok * {dim}u + (size_t)k_off));
              const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
              float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
              float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
              had_128_wave32(&h0, &h1, &h2, &h3, lane_k);
              h2_t* dst = (h2_t*)(&smem.xrot2[r_id][loc_off]);
              h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
              dst[0] = d0; dst[1] = d1;
              half2_v hv0 = __builtin_bit_cast(half2_v, d0);
              half2_v hv1 = __builtin_bit_cast(half2_v, d1);
              xsum_acc += (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
            }}
            WG_BARRIER();
            k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            #pragma nounroll
            for (int kt = 0; kt < 12; kt += 4) {{
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C2_STEP(r0, kt);
              r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C2_STEP(r1, kt + 1);
              r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C2_STEP(r2, kt + 2);
              r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C2_STEP(r3, kt + 3);
              r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            }}
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P1_C2_STEP(r0, 12);
            GRP6_P1_C2_STEP(r1, 13);
            GRP6_P1_C2_STEP(r2, 14);
            GRP6_P1_C2_STEP(r3, 15);
            WG_BARRIER();
          }}
          #undef GRP6_P1_C2_STEP
          break;
        }}"""

  def _c3_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""        case {k2}: {{
          int lane_k = lane;
          asm volatile ("" : "+v"(lane_k));
          const k{k2}_Meta meta = k{k2}_make_meta(lane_k);
          const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
          const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
          #define GRP6_P1_C3_STEP(RAW_V, KT) do {{ \\
            h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
            const h2_t* xb = (const h2_t*)(&smem.xrot6[(KT)][0][0]) + q; \\
            h2_t x00 = xb[0], x01 = xb[4], x10 = xb[8], x11 = xb[12], x20 = xb[16], x21 = xb[20]; \\
            a00 = fdot2_u32(w[0], x00, a00); a00 = fdot2_u32(w[1], x01, a00); \\
            a10 = fdot2_u32(w[2], x00, a10); a10 = fdot2_u32(w[3], x01, a10); \\
            a01 = fdot2_u32(w[0], x10, a01); a01 = fdot2_u32(w[1], x11, a01); \\
            a11 = fdot2_u32(w[2], x10, a11); a11 = fdot2_u32(w[3], x11, a11); \\
            a02 = fdot2_u32(w[0], x20, a02); a02 = fdot2_u32(w[1], x21, a02); \\
            a12 = fdot2_u32(w[2], x20, a12); a12 = fdot2_u32(w[3], x21, a12); \\
          }} while (0)
          #pragma nounroll
          for (int sb = 0; sb < {n_subs2}; sb++) {{
            if (wave < 6) {{
              const int r_id = wave >> 1;
              const int sub_h = wave & 1;
              const int loc_off = sub_h * 128 + lane_k * 4;
              const int k_off = sb * 256 + loc_off;
              const int tok = WAVE_UNIFORM(tok_lds[r_id]);
              const half4 xv = *((const half4*)(x_in + (size_t)tok * {dim}u + (size_t)k_off));
              const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
              float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
              float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
              had_128_wave32(&h0, &h1, &h2, &h3, lane_k);
              h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
              const int kt_w = (sub_h << 3) | (lane_k >> 2);
              const int in_kt = (lane_k & 3) * 4;
              h2_t* dst = (h2_t*)(&smem.xrot6[kt_w][r_id][in_kt]);
              dst[0] = d0; dst[1] = d1;
              half2_v hv0 = __builtin_bit_cast(half2_v, d0);
              half2_v hv1 = __builtin_bit_cast(half2_v, d1);
              xsum_acc += (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
            }}
            WG_BARRIER();
            k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            #pragma nounroll
            for (int kt = 0; kt < 14; kt += 2) {{
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C3_STEP(r0, kt);
              r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C3_STEP(r1, kt + 1);
              r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            }}
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P1_C3_STEP(r0, 14);
            GRP6_P1_C3_STEP(r1, 15);
            WG_BARRIER();
          }}
          #undef GRP6_P1_C3_STEP
          break;
        }}"""

  def _c6_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""        case {k2}: {{
          int lane_k = lane;
          asm volatile ("" : "+v"(lane_k));
          const k{k2}_Meta meta = k{k2}_make_meta(lane_k);
          const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
          const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
          #define GRP6_P1_C6_STEP(RAW_V, KT) do {{ \\
            h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
            const h2_t* xb = (const h2_t*)(&smem.xrot6[(KT)][0][0]) + q; \\
            _Pragma("unroll") \\
            for (int r = 0; r < 6; r++) {{ \\
              if (r < 4 || r < cnt) {{ \\
                h2_t cx0 = xb[r * 8], cx1 = xb[r * 8 + 4]; \\
                a0[r] = fdot2_u32(w[0], cx0, a0[r]); a0[r] = fdot2_u32(w[1], cx1, a0[r]); \\
                a1[r] = fdot2_u32(w[2], cx0, a1[r]); a1[r] = fdot2_u32(w[3], cx1, a1[r]); \\
              }} \\
            }} \\
          }} while (0)
          #pragma nounroll
          for (int sb = 0; sb < {n_subs2}; sb++) {{
            #pragma nounroll
            for (int blk = wave; blk < cnt * 2; blk += 8) {{
              const int r_id = blk >> 1;
              const int sub_h = blk & 1;
              const int loc_off = sub_h * 128 + lane_k * 4;
              const int k_off = sb * 256 + loc_off;
              const int tok = WAVE_UNIFORM(tok_lds[r_id]);
              const half4 xv = *((const half4*)(x_in + (size_t)tok * {dim}u + (size_t)k_off));
              const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
              float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
              float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
              had_128_wave32(&h0, &h1, &h2, &h3, lane_k);
              h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
              const int kt_w = (sub_h << 3) | (lane_k >> 2);
              const int in_kt = (lane_k & 3) * 4;
              h2_t* dst = (h2_t*)(&smem.xrot6[kt_w][r_id][in_kt]);
              dst[0] = d0; dst[1] = d1;
              half2_v hv0 = __builtin_bit_cast(half2_v, d0);
              half2_v hv1 = __builtin_bit_cast(half2_v, d1);
              float ws = (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
              ws += shfl_xor1(ws); ws += shfl_xor2(ws); ws += shfl_xor4(ws); ws += shfl_xor8(ws); ws += shfl_xor16(ws);
              if (lane_k == 0) xsum_lds[r_id][sub_h] += ws;
            }}
            WG_BARRIER();
            k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            #pragma nounroll
            for (int kt = 0; kt < 14; kt += 2) {{
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C6_STEP(r0, kt);
              r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
              __builtin_amdgcn_sched_barrier(0);
              GRP6_P1_C6_STEP(r1, kt + 1);
              r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane_k); tp += {stride}u;
            }}
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P1_C6_STEP(r0, 14);
            GRP6_P1_C6_STEP(r1, 15);
            WG_BARRIER();
          }}
          #undef GRP6_P1_C6_STEP
          break;
        }}"""

  c1_cases = "\n".join(_c1_case(k2) for k2 in K.ROUTED_MOE_K2)
  c2_cases = "\n".join(_c2_case(k2) for k2 in K.ROUTED_MOE_K2)
  c3_cases = "\n".join(_c3_case(k2) for k2 in K.ROUTED_MOE_K2)
  c6_cases = "\n".join(_c6_case(k2) for k2 in K.ROUTED_MOE_K2)

  src = _PREAMBLE_EXL3 + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ mid_out,
    const half* __restrict__ x_in,
    const uint64_t* __restrict__ blob_ptrs,
    const PackedExpertMeta* __restrict__ metas,
    const int* __restrict__ grp_tok_off,
    const int* __restrict__ grp_tok_cnt,
    const int* __restrict__ slot_tok_idx,
    const float* __restrict__ slot_w) {{
  SHARED_MEM union {{
    half  xrot6[16][6][16];
    half  xrot2[2][256];
    half  xrot1[512];
    float y_lds[6][128];
  }} smem;
  SHARED_MEM float gate_lds[6][128];
  SHARED_MEM float xsum_lds[6][4];
  SHARED_MEM int   tok_lds[6];
  SHARED_MEM float sw_lds[6];

  const int gidx0  = bid_x();
  const int grp    = bid_y();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int cnt    = WAVE_UNIFORM(grp_tok_cnt[grp]);
  const int off_s  = WAVE_UNIFORM(grp_tok_off[grp]);
  const uint64_t bva = wave_uniform_u64(blob_ptrs[grp]);
  if (cnt <= 0 || cnt > 6 || bva == 0ull) return;

  const PackedExpertMeta* mp = metas + grp;
  const int k2_1 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w1);
  const int k2_3 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w3);
  if (k2_1 <= 0 || k2_3 <= 0) return;

  if (wave == 0) {{
    if (lane < cnt) {{
      tok_lds[lane] = slot_tok_idx[off_s + lane];
      sw_lds[lane]  = slot_w[off_s + lane];
    }}
    if (lane < 24) xsum_lds[lane >> 2][lane & 3] = 0.0f;
  }}
  WG_BARRIER();

  const unsigned char __attribute__((address_space(1)))* blob = (const unsigned char __attribute__((address_space(1)))*)bva;
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int q        = lane & 3;
  const int c0       = lane >> 2;

  #pragma nounroll
  for (int br = 0; br < 2; br++) {{
    const int k2               = (br == 0) ? k2_1 : k2_3;
    const unsigned int off_tr  = (unsigned int)WAVE_UNIFORM((int)((br == 0) ? mp->off_w1_trellis : mp->off_w3_trellis));
    const unsigned int off_suh = (unsigned int)WAVE_UNIFORM((int)((br == 0) ? mp->off_w1_suh : mp->off_w3_suh));

    if (cnt == 1) {{
      const int tok0 = WAVE_UNIFORM(tok_lds[0]);
      float a0 = 0.0f, a1 = 0.0f, xsum_acc = 0.0f;
      switch (k2) {{
{c1_cases}
        default: return;
      }}
      float s0 = quad_sum(a0), s1 = quad_sum(a1);
      if (q == 0) {{ smem.y_lds[0][wave * 16 + c0] = s0; smem.y_lds[0][wave * 16 + c0 + 8] = s1; }}
      if (wave < 4) {{
        xsum_acc += shfl_xor1(xsum_acc); xsum_acc += shfl_xor2(xsum_acc);
        xsum_acc += shfl_xor4(xsum_acc); xsum_acc += shfl_xor8(xsum_acc);
        xsum_acc += shfl_xor16(xsum_acc);
        if (lane == 0) xsum_lds[0][wave] = xsum_acc;
      }}
    }} else if (cnt == 2) {{
      const int tok0 = WAVE_UNIFORM(tok_lds[0]);
      const int tok1 = WAVE_UNIFORM(tok_lds[1]);
      float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f, xsum_acc = 0.0f;
      switch (k2) {{
{c2_cases}
        default: return;
      }}
      float s00 = quad_sum(a00), s10 = quad_sum(a10);
      float s01 = quad_sum(a01), s11 = quad_sum(a11);
      if (q == 0) {{
        smem.y_lds[0][wave * 16 + c0] = s00; smem.y_lds[0][wave * 16 + c0 + 8] = s10;
        smem.y_lds[1][wave * 16 + c0] = s01; smem.y_lds[1][wave * 16 + c0 + 8] = s11;
      }}
      if (wave < 4) {{
        xsum_acc += shfl_xor1(xsum_acc); xsum_acc += shfl_xor2(xsum_acc);
        xsum_acc += shfl_xor4(xsum_acc); xsum_acc += shfl_xor8(xsum_acc);
        xsum_acc += shfl_xor16(xsum_acc);
        if (lane == 0) xsum_lds[wave >> 1][wave & 1] = xsum_acc;
      }}
    }} else if (cnt == 3) {{
      float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f, a02 = 0.0f, a12 = 0.0f, xsum_acc = 0.0f;
      switch (k2) {{
{c3_cases}
        default: return;
      }}
      float s00 = quad_sum(a00), s10 = quad_sum(a10);
      float s01 = quad_sum(a01), s11 = quad_sum(a11);
      float s02 = quad_sum(a02), s12 = quad_sum(a12);
      if (q == 0) {{
        smem.y_lds[0][wave * 16 + c0] = s00; smem.y_lds[0][wave * 16 + c0 + 8] = s10;
        smem.y_lds[1][wave * 16 + c0] = s01; smem.y_lds[1][wave * 16 + c0 + 8] = s11;
        smem.y_lds[2][wave * 16 + c0] = s02; smem.y_lds[2][wave * 16 + c0 + 8] = s12;
      }}
      if (wave < 6) {{
        xsum_acc += shfl_xor1(xsum_acc); xsum_acc += shfl_xor2(xsum_acc);
        xsum_acc += shfl_xor4(xsum_acc); xsum_acc += shfl_xor8(xsum_acc);
        xsum_acc += shfl_xor16(xsum_acc);
        if (lane == 0) xsum_lds[wave >> 1][wave & 1] = xsum_acc;
      }}
    }} else {{
      float a0[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
      float a1[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
      switch (k2) {{
{c6_cases}
        default: return;
      }}
      #pragma unroll
      for (int r = 0; r < 6; r++) {{
        if (r < cnt) {{
          float s0 = quad_sum(a0[r]), s1 = quad_sum(a1[r]);
          if (q == 0) {{
            smem.y_lds[r][wave * 16 + c0] = s0;
            smem.y_lds[r][wave * 16 + c0 + 8] = s1;
          }}
        }}
      }}
    }}
    WG_BARRIER();

    if (wave < cnt) {{
      int lane_ep = lane;
      asm volatile ("" : "+v"(lane_ep));
      const unsigned int off_svh = (unsigned int)WAVE_UNIFORM((int)((br == 0) ? mp->off_w1_svh : mp->off_w3_svh));
      const int off = lane_ep * 4;
      const half4 sv = *((const half4 __attribute__((address_space(1)))*)((const half __attribute__((address_space(1)))*)(blob + (size_t)off_svh) + col_base + off));
      const float xb = (-10.3828125f) * (xsum_lds[wave][0] + xsum_lds[wave][1] + xsum_lds[wave][2] + xsum_lds[wave][3]);
      float h0 = 0.00676727294921875f * smem.y_lds[wave][off + 0] + xb;
      float h1 = 0.00676727294921875f * smem.y_lds[wave][off + 1] + xb;
      float h2 = 0.00676727294921875f * smem.y_lds[wave][off + 2] + xb;
      float h3 = 0.00676727294921875f * smem.y_lds[wave][off + 3] + xb;
      had_128_wave32(&h0, &h1, &h2, &h3, lane_ep);
      if (br == 0) {{
        gate_lds[wave][off + 0] = h0 * (float)sv.x;
        gate_lds[wave][off + 1] = h1 * (float)sv.y;
        gate_lds[wave][off + 2] = h2 * (float)sv.z;
        gate_lds[wave][off + 3] = h3 * (float)sv.w;
      }} else {{
        const float up0 = h0 * (float)sv.x, up1 = h1 * (float)sv.y;
        const float up2 = h2 * (float)sv.z, up3 = h3 * (float)sv.w;
        const float u0 = (up0 > {lim_lit}) ? {lim_lit} : ((up0 < -{lim_lit}) ? -{lim_lit} : up0);
        const float u1 = (up1 > {lim_lit}) ? {lim_lit} : ((up1 < -{lim_lit}) ? -{lim_lit} : up1);
        const float u2 = (up2 > {lim_lit}) ? {lim_lit} : ((up2 < -{lim_lit}) ? -{lim_lit} : up2);
        const float u3 = (up3 > {lim_lit}) ? {lim_lit} : ((up3 < -{lim_lit}) ? -{lim_lit} : up3);
        const float g0 = (gate_lds[wave][off + 0] > {lim_lit}) ? {lim_lit} : gate_lds[wave][off + 0];
        const float g1 = (gate_lds[wave][off + 1] > {lim_lit}) ? {lim_lit} : gate_lds[wave][off + 1];
        const float g2 = (gate_lds[wave][off + 2] > {lim_lit}) ? {lim_lit} : gate_lds[wave][off + 2];
        const float g3 = (gate_lds[wave][off + 3] > {lim_lit}) ? {lim_lit} : gate_lds[wave][off + 3];
        const float ew = sw_lds[wave];
        h2_t* dst = (h2_t*)(mid_out + (size_t)(off_s + wave) * {inter_dim}u + (size_t)(col_base + off));
        dst[0] = pack_f2_h2(fast_silu(g0) * u0 * ew, fast_silu(g1) * u1 * ew);
        dst[1] = pack_f2_h2(fast_silu(g2) * u2 * ew, fast_silu(g3) * u3 * ew);
      }}
    }}
    if (br == 0) {{
      WG_BARRIER();
      if (wave == 0 && lane < 24) xsum_lds[lane >> 2][lane & 3] = 0.0f;
      WG_BARRIER();
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, n_groups, 1]",
    description=f"Lean fdot2 Grouped MoE P1 (cnt in 1..6, 0 WMMA, 6 KB LDS, nt={nt})",
  )


def gen_dsv41_packed_moe_grp6_p2(
  *,
  dim: int = K.DSV41_DIM,
  inter_dim: int = K.DSV41_MOE_INTER_DIM,
  nt: bool = False,
) -> KernelSpec:
  """Lean register-only fdot2 Grouped MoE Pass 2 (`cnt in 1..6`, ZERO WMMA, ZERO b_lds, 3 KB LDS!)."""
  assert dim % 128 == 0 and inter_dim % 256 == 0
  n_wg_x = dim // 128
  n_tiles = dim // 16
  sub_kt = 16
  n_subs = inter_dim // 256
  n_kb = inter_dim // 128
  kname = f"dsv41_packed_moe_grp6_p2{'_nt' if nt else ''}"
  sig, ksz = build_kernarg_signature([
    ("slot_out", "ptr_f32", "write"),
    ("mid_in", "ptr_f16", "read"),
    ("blob_ptrs", "ptr_u64", "read"),
    ("metas", "ptr_expert_meta", "read"),
    ("grp_tok_off", "ptr_i32", "read"),
    ("grp_tok_cnt", "ptr_i32", "read"),
  ])

  decs = "".join(K._gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt, raw_sad=True) for k2 in K.ROUTED_MOE_K2)

  def _c1_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""      case {k2}: {{
        const k{k2}_Meta meta = k{k2}_make_meta(lane);
        const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
        const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
        #define GRP6_P2_C1_STEP(RAW_V, KT) do {{ \\
          h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
          const h2_t* xp = (const h2_t*)(&smem.xrot1[(KT) * 16]); \\
          h2_t x0 = xp[q], x1 = xp[q + 4]; \\
          a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0); \\
          a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); \\
        }} while (0)
        #pragma nounroll
        for (int sb = 0; sb < {n_subs}; sb++) {{
          if (wave < 2) {{
            const int loc_off = wave * 128 + lane * 4;
            const int k_off = sb * 256 + loc_off;
            const half4 mv = *((const half4*)(mid_in + (size_t)off_s * {inter_dim}u + (size_t)k_off));
            const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
            float h0 = (float)mv.x * (float)sp.x, h1 = (float)mv.y * (float)sp.y;
            float h2 = (float)mv.z * (float)sp.z, h3 = (float)mv.w * (float)sp.w;
            had_128_wave32(&h0, &h1, &h2, &h3, lane);
            h2_t* dst = (h2_t*)(&smem.xrot1[loc_off]);
            h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
            dst[0] = d0; dst[1] = d1;
            half2_v hv0 = __builtin_bit_cast(half2_v, d0);
            half2_v hv1 = __builtin_bit_cast(half2_v, d1);
            xsum_acc += (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
          }}
          WG_BARRIER();
          k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          k{k2}_Raw r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          k{k2}_Raw r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          #pragma nounroll
          for (int kt = 0; kt < {sub_kt - 4}; kt += 4) {{
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C1_STEP(r0, kt);
            r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C1_STEP(r1, kt + 1);
            r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C1_STEP(r2, kt + 2);
            r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C1_STEP(r3, kt + 3);
            r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          }}
          __builtin_amdgcn_sched_barrier(0);
          GRP6_P2_C1_STEP(r0, {sub_kt - 4});
          GRP6_P2_C1_STEP(r1, {sub_kt - 3});
          GRP6_P2_C1_STEP(r2, {sub_kt - 2});
          GRP6_P2_C1_STEP(r3, {sub_kt - 1});
          WG_BARRIER();
        }}
        #undef GRP6_P2_C1_STEP
        break;
      }}"""

  def _c2_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""      case {k2}: {{
        const k{k2}_Meta meta = k{k2}_make_meta(lane);
        const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
        const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
        #define GRP6_P2_C2_STEP(RAW_V, KT) do {{ \\
          h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
          const h2_t* xp0 = (const h2_t*)(&smem.xrot2[0][(KT) * 16]); \\
          const h2_t* xp1 = (const h2_t*)(&smem.xrot2[1][(KT) * 16]); \\
          h2_t x00 = xp0[q], x01 = xp0[q + 4], x10 = xp1[q], x11 = xp1[q + 4]; \\
          a00 = fdot2_u32(w[0], x00, a00); a00 = fdot2_u32(w[1], x01, a00); \\
          a10 = fdot2_u32(w[2], x00, a10); a10 = fdot2_u32(w[3], x01, a10); \\
          a01 = fdot2_u32(w[0], x10, a01); a01 = fdot2_u32(w[1], x11, a01); \\
          a11 = fdot2_u32(w[2], x10, a11); a11 = fdot2_u32(w[3], x11, a11); \\
        }} while (0)
        #pragma nounroll
        for (int sb = 0; sb < {n_subs}; sb++) {{
          if (wave < 4) {{
            const int r_id = wave >> 1;
            const int sub_h = wave & 1;
            const int loc_off = sub_h * 128 + lane * 4;
            const int k_off = sb * 256 + loc_off;
            const half4 mv = *((const half4*)(mid_in + (size_t)(off_s + r_id) * {inter_dim}u + (size_t)k_off));
            const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
            float h0 = (float)mv.x * (float)sp.x, h1 = (float)mv.y * (float)sp.y;
            float h2 = (float)mv.z * (float)sp.z, h3 = (float)mv.w * (float)sp.w;
            had_128_wave32(&h0, &h1, &h2, &h3, lane);
            h2_t* dst = (h2_t*)(&smem.xrot2[r_id][loc_off]);
            h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
            dst[0] = d0; dst[1] = d1;
            half2_v hv0 = __builtin_bit_cast(half2_v, d0);
            half2_v hv1 = __builtin_bit_cast(half2_v, d1);
            xsum_acc += (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
          }}
          WG_BARRIER();
          k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          k{k2}_Raw r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          k{k2}_Raw r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          #pragma nounroll
          for (int kt = 0; kt < 12; kt += 4) {{
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C2_STEP(r0, kt);
            r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C2_STEP(r1, kt + 1);
            r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C2_STEP(r2, kt + 2);
            r2 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C2_STEP(r3, kt + 3);
            r3 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          }}
          __builtin_amdgcn_sched_barrier(0);
          GRP6_P2_C2_STEP(r0, 12);
          GRP6_P2_C2_STEP(r1, 13);
          GRP6_P2_C2_STEP(r2, 14);
          GRP6_P2_C2_STEP(r3, 15);
          WG_BARRIER();
        }}
        #undef GRP6_P2_C2_STEP
        break;
      }}"""

  def _c3_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""      case {k2}: {{
        const k{k2}_Meta meta = k{k2}_make_meta(lane);
        const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
        const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
        #define GRP6_P2_C3_STEP(RAW_V, KT) do {{ \\
          h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
          const h2_t* xb = (const h2_t*)(&smem.xrot6[(KT)][0][0]) + q; \\
          h2_t x00 = xb[0], x01 = xb[4], x10 = xb[8], x11 = xb[12], x20 = xb[16], x21 = xb[20]; \\
          a00 = fdot2_u32(w[0], x00, a00); a00 = fdot2_u32(w[1], x01, a00); \\
          a10 = fdot2_u32(w[2], x00, a10); a10 = fdot2_u32(w[3], x01, a10); \\
          a01 = fdot2_u32(w[0], x10, a01); a01 = fdot2_u32(w[1], x11, a01); \\
          a11 = fdot2_u32(w[2], x10, a11); a11 = fdot2_u32(w[3], x11, a11); \\
          a02 = fdot2_u32(w[0], x20, a02); a02 = fdot2_u32(w[1], x21, a02); \\
          a12 = fdot2_u32(w[2], x20, a12); a12 = fdot2_u32(w[3], x21, a12); \\
        }} while (0)
        #pragma nounroll
        for (int sb = 0; sb < {n_subs}; sb++) {{
          if (wave < 6) {{
            const int r_id = wave >> 1;
            const int sub_h = wave & 1;
            const int loc_off = sub_h * 128 + lane * 4;
            const int k_off = sb * 256 + loc_off;
            const half4 mv = *((const half4*)(mid_in + (size_t)(off_s + r_id) * {inter_dim}u + (size_t)k_off));
            const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
            float h0 = (float)mv.x * (float)sp.x, h1 = (float)mv.y * (float)sp.y;
            float h2 = (float)mv.z * (float)sp.z, h3 = (float)mv.w * (float)sp.w;
            had_128_wave32(&h0, &h1, &h2, &h3, lane);
            h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
            const int kt_w = (sub_h << 3) | (lane >> 2);
            const int in_kt = (lane & 3) * 4;
            h2_t* dst = (h2_t*)(&smem.xrot6[kt_w][r_id][in_kt]);
            dst[0] = d0; dst[1] = d1;
            half2_v hv0 = __builtin_bit_cast(half2_v, d0);
            half2_v hv1 = __builtin_bit_cast(half2_v, d1);
            xsum_acc += (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
          }}
          WG_BARRIER();
          k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          #pragma nounroll
          for (int kt = 0; kt < 14; kt += 2) {{
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C3_STEP(r0, kt);
            r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C3_STEP(r1, kt + 1);
            r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          }}
          __builtin_amdgcn_sched_barrier(0);
          GRP6_P2_C3_STEP(r0, 14);
          GRP6_P2_C3_STEP(r1, 15);
          WG_BARRIER();
        }}
        #undef GRP6_P2_C3_STEP
        break;
      }}"""

  def _c6_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""      case {k2}: {{
        const k{k2}_Meta meta = k{k2}_make_meta(lane);
        const unsigned int __attribute__((address_space(1)))* tp = (const unsigned int __attribute__((address_space(1)))*)(blob + (size_t)off_tr) + (size_t)n_tile * {tile_u32}u;
        const half __attribute__((address_space(1)))* suh_p = (const half __attribute__((address_space(1)))*)(blob + (size_t)off_suh);
        #define GRP6_P2_C6_STEP(RAW_V, KT) do {{ \\
          h2_t w[4]; k{k2}_decode_raw((RAW_V), meta, w); \\
          const h2_t* xb = (const h2_t*)(&smem.xrot6[(KT)][0][0]) + q; \\
          _Pragma("unroll") \\
          for (int r = 0; r < 6; r++) {{ \\
            if (r < 4 || r < cnt) {{ \\
              h2_t cx0 = xb[r * 8], cx1 = xb[r * 8 + 4]; \\
              a0[r] = fdot2_u32(w[0], cx0, a0[r]); a0[r] = fdot2_u32(w[1], cx1, a0[r]); \\
              a1[r] = fdot2_u32(w[2], cx0, a1[r]); a1[r] = fdot2_u32(w[3], cx1, a1[r]); \\
            }} \\
          }} \\
        }} while (0)
        #pragma nounroll
        for (int sb = 0; sb < {n_subs}; sb++) {{
          #pragma nounroll
          for (int blk = wave; blk < cnt * 2; blk += 8) {{
            const int r_id = blk >> 1;
            const int sub_h = blk & 1;
            const int loc_off = sub_h * 128 + lane * 4;
            const int k_off = sb * 256 + loc_off;
            const half4 mv = *((const half4*)(mid_in + (size_t)(off_s + r_id) * {inter_dim}u + (size_t)k_off));
            const half4 sp = *((const half4 __attribute__((address_space(1)))*)(suh_p + k_off));
            float h0 = (float)mv.x * (float)sp.x, h1 = (float)mv.y * (float)sp.y;
            float h2 = (float)mv.z * (float)sp.z, h3 = (float)mv.w * (float)sp.w;
            had_128_wave32(&h0, &h1, &h2, &h3, lane);
            h2_t d0 = pack_f2_h2(h0, h1), d1 = pack_f2_h2(h2, h3);
            const int kt_w = (sub_h << 3) | (lane >> 2);
            const int in_kt = (lane & 3) * 4;
            h2_t* dst = (h2_t*)(&smem.xrot6[kt_w][r_id][in_kt]);
            dst[0] = d0; dst[1] = d1;
            half2_v hv0 = __builtin_bit_cast(half2_v, d0);
            half2_v hv1 = __builtin_bit_cast(half2_v, d1);
            float ws = (float)hv0.x + (float)hv0.y + (float)hv1.x + (float)hv1.y;
            ws += shfl_xor1(ws); ws += shfl_xor2(ws); ws += shfl_xor4(ws); ws += shfl_xor8(ws); ws += shfl_xor16(ws);
            if (lane == 0) xsum_lds[r_id][sub_h] += ws;
          }}
          WG_BARRIER();
          k{k2}_Raw r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          k{k2}_Raw r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          #pragma nounroll
          for (int kt = 0; kt < 14; kt += 2) {{
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C6_STEP(r0, kt);
            r0 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
            __builtin_amdgcn_sched_barrier(0);
            GRP6_P2_C6_STEP(r1, kt + 1);
            r1 = k{k2}_load_raw((const unsigned int*)tp, meta, lane); tp += {stride}u;
          }}
          __builtin_amdgcn_sched_barrier(0);
          GRP6_P2_C6_STEP(r0, 14);
          GRP6_P2_C6_STEP(r1, 15);
          WG_BARRIER();
        }}
        #undef GRP6_P2_C6_STEP
        break;
      }}"""

  c1_cases = "\n".join(_c1_case(k2) for k2 in K.ROUTED_MOE_K2)
  c2_cases = "\n".join(_c2_case(k2) for k2 in K.ROUTED_MOE_K2)
  c3_cases = "\n".join(_c3_case(k2) for k2 in K.ROUTED_MOE_K2)
  c6_cases = "\n".join(_c6_case(k2) for k2 in K.ROUTED_MOE_K2)

  src = _PREAMBLE_EXL3 + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ slot_out,
    const half* __restrict__ mid_in,
    const uint64_t* __restrict__ blob_ptrs,
    const PackedExpertMeta* __restrict__ metas,
    const int* __restrict__ grp_tok_off,
    const int* __restrict__ grp_tok_cnt) {{
  SHARED_MEM union {{
    half  xrot6[16][6][16];
    half  xrot2[2][256];
    half  xrot1[256];
    float y_lds[6][128];
  }} smem;
  SHARED_MEM float xsum_lds[6][2];

  const int gidx0  = bid_x();
  const int grp    = bid_y();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int cnt    = WAVE_UNIFORM(grp_tok_cnt[grp]);
  const int off_s  = WAVE_UNIFORM(grp_tok_off[grp]);
  const uint64_t bva = wave_uniform_u64(blob_ptrs[grp]);
  if (cnt <= 0 || cnt > 6 || bva == 0ull) return;

  const PackedExpertMeta* mp = metas + grp;
  const int k2 = (int)WAVE_UNIFORM((unsigned int)mp->k2_w2);
  if (k2 <= 0) return;

  if (wave == 0 && lane < 12) xsum_lds[lane >> 1][lane & 1] = 0.0f;
  WG_BARRIER();

  const unsigned char __attribute__((address_space(1)))* blob  = (const unsigned char __attribute__((address_space(1)))*)bva;
  const unsigned int off_tr  = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_trellis);
  const unsigned int off_suh = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_suh);
  const unsigned int off_svh = (unsigned int)WAVE_UNIFORM((int)mp->off_w2_svh);

  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int q        = lane & 3;
  const int c0       = lane >> 2;

  if (cnt == 1) {{
    float a0 = 0.0f, a1 = 0.0f, xsum_acc = 0.0f;
    switch (k2) {{
{c1_cases}
      default: return;
    }}
    float s0 = quad_sum(a0), s1 = quad_sum(a1);
    if (q == 0) {{ smem.y_lds[0][wave * 16 + c0] = s0; smem.y_lds[0][wave * 16 + c0 + 8] = s1; }}
    if (wave < 2) {{
      xsum_acc += shfl_xor1(xsum_acc); xsum_acc += shfl_xor2(xsum_acc);
      xsum_acc += shfl_xor4(xsum_acc); xsum_acc += shfl_xor8(xsum_acc);
      xsum_acc += shfl_xor16(xsum_acc);
      if (lane == 0) xsum_lds[0][wave] = xsum_acc;
    }}
  }} else if (cnt == 2) {{
    float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f, xsum_acc = 0.0f;
    switch (k2) {{
{c2_cases}
      default: return;
    }}
    float s00 = quad_sum(a00), s10 = quad_sum(a10);
    float s01 = quad_sum(a01), s11 = quad_sum(a11);
    if (q == 0) {{
      smem.y_lds[0][wave * 16 + c0] = s00; smem.y_lds[0][wave * 16 + c0 + 8] = s10;
      smem.y_lds[1][wave * 16 + c0] = s01; smem.y_lds[1][wave * 16 + c0 + 8] = s11;
    }}
    if (wave < 4) {{
      xsum_acc += shfl_xor1(xsum_acc); xsum_acc += shfl_xor2(xsum_acc);
      xsum_acc += shfl_xor4(xsum_acc); xsum_acc += shfl_xor8(xsum_acc);
      xsum_acc += shfl_xor16(xsum_acc);
      if (lane == 0) xsum_lds[wave >> 1][wave & 1] = xsum_acc;
    }}
  }} else if (cnt == 3) {{
    float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f, a02 = 0.0f, a12 = 0.0f, xsum_acc = 0.0f;
    switch (k2) {{
{c3_cases}
      default: return;
    }}
    float s00 = quad_sum(a00), s10 = quad_sum(a10);
    float s01 = quad_sum(a01), s11 = quad_sum(a11);
    float s02 = quad_sum(a02), s12 = quad_sum(a12);
    if (q == 0) {{
      smem.y_lds[0][wave * 16 + c0] = s00; smem.y_lds[0][wave * 16 + c0 + 8] = s10;
      smem.y_lds[1][wave * 16 + c0] = s01; smem.y_lds[1][wave * 16 + c0 + 8] = s11;
      smem.y_lds[2][wave * 16 + c0] = s02; smem.y_lds[2][wave * 16 + c0 + 8] = s12;
    }}
    if (wave < 6) {{
      xsum_acc += shfl_xor1(xsum_acc); xsum_acc += shfl_xor2(xsum_acc);
      xsum_acc += shfl_xor4(xsum_acc); xsum_acc += shfl_xor8(xsum_acc);
      xsum_acc += shfl_xor16(xsum_acc);
      if (lane == 0) xsum_lds[wave >> 1][wave & 1] = xsum_acc;
    }}
  }} else {{
    float a0[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    float a1[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    switch (k2) {{
{c6_cases}
      default: return;
    }}
    #pragma unroll
    for (int r = 0; r < 6; r++) {{
      if (r < cnt) {{
        float s0 = quad_sum(a0[r]), s1 = quad_sum(a1[r]);
        if (q == 0) {{
          smem.y_lds[r][wave * 16 + c0] = s0;
          smem.y_lds[r][wave * 16 + c0 + 8] = s1;
        }}
      }}
    }}
  }}
  WG_BARRIER();

  if (wave < cnt) {{
    const int off = lane * 4;
    const half4 sv = *((const half4 __attribute__((address_space(1)))*)((const half __attribute__((address_space(1)))*)(blob + (size_t)off_svh) + col_base + off));
    const float xb = (-10.3828125f) * (xsum_lds[wave][0] + xsum_lds[wave][1]);
    float h0 = 0.00676727294921875f * smem.y_lds[wave][off + 0] + xb;
    float h1 = 0.00676727294921875f * smem.y_lds[wave][off + 1] + xb;
    float h2 = 0.00676727294921875f * smem.y_lds[wave][off + 2] + xb;
    float h3 = 0.00676727294921875f * smem.y_lds[wave][off + 3] + xb;
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    *((float4*)(slot_out + (size_t)(off_s + wave) * {dim}u + (size_t)(col_base + off))) = (float4){{
      h0 * (float)sv.x, h1 * (float)sv.y, h2 * (float)sv.z, h3 * (float)sv.w
    }};
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, n_groups, 1]",
    description=f"Lean fdot2 Grouped MoE P2 (cnt in 1..6, 0 WMMA, 3 KB LDS, nt={nt})",
  )


def gen_dsv41_wo_a_grouped_k10_f16(
  *,
  o_groups: int = 8,
  group_in: int = 4096,
  group_out: int = 1024,
  k2: int = 10,
) -> KernelSpec:
  """1-launch fused 8-group `wo_a.slice.0..7` (k2=10, 4096->1024) reading `attn_o [M, 32768]`
  directly, applying inline `H_128(x * suh)` + EXL3 `fdot2` (M=1) / `WMMA` (M=2..16) +
  `H_128(y) * svh`, and writing `wo_a_out [M, 8192]` directly (eliminates 2x `transpose_tgd`
  + 8x `exl3_had128` + 8x `exl3_gemv` = 18 launches -> 1 single 64-WG launch!)."""
  assert group_in % 512 == 0 and group_out % 128 == 0
  total_in = o_groups * group_in
  total_out = o_groups * group_out
  n_wg_x = group_out // 128
  n_tiles = group_out // 16
  tile_u32 = 4 * k2
  stride = n_tiles * tile_u32
  n_subs = group_in // 512
  n_kb = group_in // 128
  kname = f"dsv41_wo_a_grouped_k{k2}_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("inp", "ptr_f16", "read"),
    ("trellis_ptrs", "ptr_u64", "read"),
    ("suh_ptrs", "ptr_u64", "read"),
    ("svh_ptrs", "ptr_u64", "read"),
    ("n_tok_actual", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, prefix="w10", nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ inp,
    const uint64_t* __restrict__ trellis_ptrs,
    const uint64_t* __restrict__ suh_ptrs,
    const uint64_t* __restrict__ svh_ptrs,
    int n_tok_actual) {{
  SHARED_MEM union {{
    struct {{
      half xrot[16][128];
      half b_lds[8][16][16];
    }} wmma;
    float y_lds[16][128];
    half  xrot1[512];
  }} smem;

  const int gidx0 = bid_x();
  const int grp   = bid_y();
  if (n_tok_actual <= 0 || n_tok_actual > 16 || grp >= {o_groups}) return;
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int q      = lane & 3;
  const int c0     = lane >> 2;

  const unsigned int* trellis = (const unsigned int*)wave_uniform_u64(trellis_ptrs[grp]);
  const half* suh_p           = (const half*)wave_uniform_u64(suh_ptrs[grp]);
  const half* svh_p           = (const half*)wave_uniform_u64(svh_ptrs[grp]);

  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const w10_Meta meta = w10_make_meta(lane);
  const unsigned int* tp = trellis + (size_t)n_tile * {tile_u32}u;

  if (n_tok_actual == 1) {{
    float a0 = 0.0f, a1 = 0.0f;
    const half* x_grp = inp + (size_t)grp * {group_in}u;
    #pragma nounroll
    for (int sb = 0; sb < {n_subs}; sb++) {{
      if (wave < 4) {{
        const int loc_off = wave * 128 + lane * 4;
        const int k_off   = sb * 512 + loc_off;
        const half4 xv = *((const half4*)(x_grp + k_off));
        const half4 sp = *((const half4*)(suh_p + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot1[loc_off]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
      WG_BARRIER();
      w10_Raw r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      w10_Raw r1;
      #pragma nounroll
      for (int kt = 0; kt < 30; kt += 2) {{
        r1 = w10_load_raw(tp, meta, lane);
        __builtin_amdgcn_sched_barrier(0);
        {{ h2_t w[4]; w10_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[kt * 16]);
           h2_t x0 = xp[q], x1 = xp[q + 4];
           a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
           a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
        tp += {stride}u;
        r0 = w10_load_raw(tp, meta, lane);
        __builtin_amdgcn_sched_barrier(0);
        {{ h2_t w[4]; w10_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[(kt + 1) * 16]);
           h2_t x0 = xp[q], x1 = xp[q + 4];
           a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
           a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
        tp += {stride}u;
      }}
      r1 = w10_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      {{ h2_t w[4]; w10_decode_raw(r0, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[480]);
         h2_t x0 = xp[q], x1 = xp[q + 4];
         a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
         a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
      {{ h2_t w[4]; w10_decode_raw(r1, meta, w); const h2_t* xp = (const h2_t*)(&smem.xrot1[496]);
         h2_t x0 = xp[q], x1 = xp[q + 4];
         a0 = fdot2_u32(w[0], x0, a0); a0 = fdot2_u32(w[1], x1, a0);
         a1 = fdot2_u32(w[2], x0, a1); a1 = fdot2_u32(w[3], x1, a1); }}
      tp += {stride}u;
      WG_BARRIER();
    }}
    float s0 = quad_sum(a0), s1 = quad_sum(a1);
    if (q == 0) {{ smem.y_lds[0][wave * 16 + c0] = s0; smem.y_lds[0][wave * 16 + c0 + 8] = s1; }}
    WG_BARRIER();
    if (wave == 0) {{
      const int off = lane * 4;
      const half4 sv = *((const half4*)(svh_p + col_base + off));
      float h0 = smem.y_lds[0][off + 0], h1 = smem.y_lds[0][off + 1];
      float h2 = smem.y_lds[0][off + 2], h3 = smem.y_lds[0][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dp = (h2_t*)(out + (size_t)grp * {group_out}u + (size_t)(col_base + off));
      dp[0] = pack_f2_h2(h0 * (float)sv.x, h1 * (float)sv.y);
      dp[1] = pack_f2_h2(h2 * (float)sv.z, h3 * (float)sv.w);
    }}
    return;
  }}

  const int row0 = wave * 2;
  const int row1 = row0 + 1;
  const int cw0  = (((lane >> 1) ^ (row0 & 7)) << 3) | ((lane & 1) << 2);
  const int cw1  = (((lane >> 1) ^ (row1 & 7)) << 3) | ((lane & 1) << 2);
  const int v0_ok = (row0 < n_tok_actual);
  const int v1_ok = (row1 < n_tok_actual);
  const half* xr0 = inp + (size_t)row0 * {total_in}u + (size_t)grp * {group_in}u;
  const half* xr1 = inp + (size_t)row1 * {total_in}u + (size_t)grp * {group_in}u;

  const int b_sw_w = (c0 >> 2) & 1;
  const int b_sw_r = (lane16 >> 2) & 1;
  h2_t* b0_lo = (h2_t*)(&smem.wmma.b_lds[wave][c0][b_sw_w * 8]);
  h2_t* b0_hi = (h2_t*)(&smem.wmma.b_lds[wave][c0][(1 ^ b_sw_w) * 8]);
  h2_t* b1_lo = (h2_t*)(&smem.wmma.b_lds[wave][c0 + 8][b_sw_w * 8]);
  h2_t* b1_hi = (h2_t*)(&smem.wmma.b_lds[wave][c0 + 8][(1 ^ b_sw_w) * 8]);

  float8 acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  struct WmmaFragPair {{ uint4 lo; uint4 hi; }};
  #if defined(__GFX12__)
  #define WOA_WMMA_STEP(RAW_V, KT) do {{ \\
    h2_t w[4]; \\
    w10_decode_raw((RAW_V), meta, w); \\
    b0_lo[q] = w[0]; b0_hi[q] = w[1]; \\
    b1_lo[q] = w[2]; b1_hi[q] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    wmma_frag_t bf = *((const wmma_frag_t*)(&smem.wmma.b_lds[wave][lane16][(half_w ^ b_sw_r) * 8])); \\
    wmma_frag_t af = *((const wmma_frag_t*)(&smem.wmma.xrot[lane16][(((KT) * 2 + half_w) ^ (lane16 & 7)) * 8])); \\
    acc = WMMA_OP(af, bf, acc); \\
  }} while (0)
  #else
  #define WOA_WMMA_STEP(RAW_V, KT) do {{ \\
    h2_t w[4]; \\
    w10_decode_raw((RAW_V), meta, w); \\
    b0_lo[q] = w[0]; b0_hi[q] = w[1]; \\
    b1_lo[q] = w[2]; b1_hi[q] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    WmmaFragPair bf_u; \\
    bf_u.lo = *((const uint4*)(&smem.wmma.b_lds[wave][lane16][b_sw_r * 8])); \\
    bf_u.hi = *((const uint4*)(&smem.wmma.b_lds[wave][lane16][(1 ^ b_sw_r) * 8])); \\
    const int a_c8 = ((KT) * 2) ^ (lane16 & 7); \\
    WmmaFragPair af_u; \\
    af_u.lo = *((const uint4*)(&smem.wmma.xrot[lane16][a_c8 * 8])); \\
    af_u.hi = *((const uint4*)(&smem.wmma.xrot[lane16][(a_c8 ^ 1) * 8])); \\
    acc = WMMA_OP(__builtin_bit_cast(wmma_frag_t, af_u), __builtin_bit_cast(wmma_frag_t, bf_u), acc); \\
  }} while (0)
  #endif

  #pragma nounroll
  for (int kb = 0; kb < {n_kb}; kb++) {{
    const int k_off = kb * 128 + lane * 4;
    const half4 sp = *((const half4*)(suh_p + k_off));
    const float s0 = (float)sp.x, s1 = (float)sp.y, s2 = (float)sp.z, s3 = (float)sp.w;
    if (v0_ok) {{
      const half4 xv = *((const half4*)(xr0 + k_off));
      float h0 = (float)xv.x * s0, h1 = (float)xv.y * s1, h2 = (float)xv.z * s2, h3 = (float)xv.w * s3;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.wmma.xrot[row0][cw0]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }} else {{
      *((uint2*)(&smem.wmma.xrot[row0][cw0])) = (uint2){{0u, 0u}};
    }}
    if (v1_ok) {{
      const half4 xv = *((const half4*)(xr1 + k_off));
      float h0 = (float)xv.x * s0, h1 = (float)xv.y * s1, h2 = (float)xv.z * s2, h3 = (float)xv.w * s3;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.wmma.xrot[row1][cw1]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }} else {{
      *((uint2*)(&smem.wmma.xrot[row1][cw1])) = (uint2){{0u, 0u}};
    }}
    WG_BARRIER();

    w10_Raw r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    w10_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOA_WMMA_STEP(r0, kt);
      r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOA_WMMA_STEP(r1, kt + 1);
    }}
    r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    __builtin_amdgcn_sched_barrier(0);
    WOA_WMMA_STEP(r0, 6);
    __builtin_amdgcn_sched_barrier(0);
    WOA_WMMA_STEP(r1, 7);
    WG_BARRIER();
  }}
  #undef WOA_WMMA_STEP

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.y_lds[WMMA_Y_ROW(j, half_w)][wave * 16 + lane16] = acc[j];
  }}
  WG_BARRIER();

  const int off = lane * 4;
  const half4 sv = *((const half4*)(svh_p + col_base + off));
  const float sv0 = (float)sv.x, sv1 = (float)sv.y, sv2 = (float)sv.z, sv3 = (float)sv.w;
  #pragma unroll
  for (int r = 0; r < 2; r++) {{
    const int row = wave * 2 + r;
    if (row < n_tok_actual) {{
      float h0 = smem.y_lds[row][off + 0], h1 = smem.y_lds[row][off + 1];
      float h2 = smem.y_lds[row][off + 2], h3 = smem.y_lds[row][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dp = (h2_t*)(out + (size_t)row * {total_out}u + (size_t)grp * {group_out}u + (size_t)(col_base + off));
      dp[0] = pack_f2_h2(h0 * sv0, h1 * sv1);
      dp[1] = pack_f2_h2(h2 * sv2, h3 * sv3);
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, {o_groups}, 1]",
    description=f"Fused 1-launch 8-group wo_a.slice.0..7 (k2={k2}, 4096->1024, M=1 fdot2 / M=2..16 WMMA, 0 transposes)",
  )


def gen_dsv41_wo_a_grouped_k10_t6_f16(
  *,
  o_groups: int = 8,
  group_in: int = 4096,
  group_out: int = 1024,
  k2: int = 10,
) -> KernelSpec:
  """Lean register-only fdot2 1-launch fused 8-group `wo_a.slice.0..7` for `M=1..6` (256-elem chunks,
  dedicated unrolled scalar-VGPR `M<=3` fast path for 2-wave DSpark + unrolled `M=4..6` path, 0 dynamic indexing!)."""
  assert group_in % 256 == 0 and group_out % 128 == 0
  total_in = o_groups * group_in
  total_out = o_groups * group_out
  n_wg_x = group_out // 128
  n_tiles = group_out // 16
  tile_u32 = 4 * k2
  stride = n_tiles * tile_u32
  n_ch256 = group_in // 256
  kname = f"dsv41_wo_a_grouped_k{k2}_t6_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("inp", "ptr_f16", "read"),
    ("trellis_ptrs", "ptr_u64", "read"),
    ("suh_ptrs", "ptr_u64", "read"),
    ("svh_ptrs", "ptr_u64", "read"),
    ("n_tok_actual", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, prefix="w10", nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ inp,
    const uint64_t* __restrict__ trellis_ptrs,
    const uint64_t* __restrict__ suh_ptrs,
    const uint64_t* __restrict__ svh_ptrs,
    int n_tok_actual) {{
  SHARED_MEM union {{
    half  xrot[6][256];
    float y_lds[6][128];
  }} smem;

  const int gidx0 = bid_x();
  const int grp   = bid_y();
  if (n_tok_actual <= 0 || n_tok_actual > 6 || grp >= {o_groups}) return;
  const int lane = tid_x();
  const int wave = WAVE_UNIFORM(tid_y());
  const int q    = lane & 3;
  const int c0   = lane >> 2;

  const unsigned int* trellis = (const unsigned int*)wave_uniform_u64(trellis_ptrs[grp]);
  const half* suh_p           = (const half*)wave_uniform_u64(suh_ptrs[grp]);
  const half* svh_p           = (const half*)wave_uniform_u64(svh_ptrs[grp]);

  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const w10_Meta meta = w10_make_meta(lane);
  const unsigned int* tp = trellis + (size_t)n_tile * {tile_u32}u;

  if (n_tok_actual <= 3) {{
    // Fast scalar-register path for M=1..3 (every 2-wave DSpark step!): 6 waves load 3x256 in parallel, 0 dynamic indexing!
    float a0_0 = 0.0f, a1_0 = 0.0f;
    float a0_1 = 0.0f, a1_1 = 0.0f;
    float a0_2 = 0.0f, a1_2 = 0.0f;
    const int l_tok = wave >> 1;
    const int l_hk  = wave & 1;
    const half* x_tok = inp + (size_t)l_tok * {total_in}u + (size_t)grp * {group_in}u;
    #define WOA_T3_STEP(RAW_V, K_LOC) do {{ \\
      h2_t w[4]; \\
      w10_decode_raw((RAW_V), meta, w); \\
      __builtin_amdgcn_sched_barrier(0); \\
      const int kl = (K_LOC); \\
      {{ const h2_t* xp = (const h2_t*)(&smem.xrot[0][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; \\
         a0_0 = fdot2_u32(w[0], x0, a0_0); a0_0 = fdot2_u32(w[1], x1, a0_0); \\
         a1_0 = fdot2_u32(w[2], x0, a1_0); a1_0 = fdot2_u32(w[3], x1, a1_0); }} \\
      {{ const h2_t* xp = (const h2_t*)(&smem.xrot[1][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; \\
         a0_1 = fdot2_u32(w[0], x0, a0_1); a0_1 = fdot2_u32(w[1], x1, a0_1); \\
         a1_1 = fdot2_u32(w[2], x0, a1_1); a1_1 = fdot2_u32(w[3], x1, a1_1); }} \\
      {{ const h2_t* xp = (const h2_t*)(&smem.xrot[2][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; \\
         a0_2 = fdot2_u32(w[0], x0, a0_2); a0_2 = fdot2_u32(w[1], x1, a0_2); \\
         a1_2 = fdot2_u32(w[2], x0, a1_2); a1_2 = fdot2_u32(w[3], x1, a1_2); }} \\
    }} while (0)

    #pragma nounroll
    for (int ch = 0; ch < {n_ch256}; ch++) {{
      if (l_tok < n_tok_actual && wave < 6) {{
        const int k_off = ch * 256 + l_hk * 128 + lane * 4;
        const half4 xv = *((const half4*)(x_tok + k_off));
        const half4 sp = *((const half4*)(suh_p + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot[l_tok][l_hk * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
      WG_BARRIER();
      w10_Raw r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      w10_Raw r1;
      #pragma nounroll
      for (int kt = 0; kt < 14; kt += 2) {{
        r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
        __builtin_amdgcn_sched_barrier(0);
        WOA_T3_STEP(r0, kt * 16);
        r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
        __builtin_amdgcn_sched_barrier(0);
        WOA_T3_STEP(r1, (kt + 1) * 16);
      }}
      r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOA_T3_STEP(r0, 224);
      __builtin_amdgcn_sched_barrier(0);
      WOA_T3_STEP(r1, 240);
      WG_BARRIER();
    }}
    #undef WOA_T3_STEP

    {{ float s0 = quad_sum(a0_0), s1 = quad_sum(a1_0); if (q == 0) {{ smem.y_lds[0][wave * 16 + c0] = s0; smem.y_lds[0][wave * 16 + c0 + 8] = s1; }} }}
    {{ float s0 = quad_sum(a0_1), s1 = quad_sum(a1_1); if (q == 0) {{ smem.y_lds[1][wave * 16 + c0] = s0; smem.y_lds[1][wave * 16 + c0 + 8] = s1; }} }}
    {{ float s0 = quad_sum(a0_2), s1 = quad_sum(a1_2); if (q == 0) {{ smem.y_lds[2][wave * 16 + c0] = s0; smem.y_lds[2][wave * 16 + c0 + 8] = s1; }} }}
    WG_BARRIER();
    if (wave < n_tok_actual) {{
      const int off = lane * 4;
      const half4 sv = *((const half4*)(svh_p + col_base + off));
      float h0 = smem.y_lds[wave][off + 0], h1 = smem.y_lds[wave][off + 1];
      float h2 = smem.y_lds[wave][off + 2], h3 = smem.y_lds[wave][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dp = (h2_t*)(out + (size_t)wave * {total_out}u + (size_t)grp * {group_out}u + (size_t)(col_base + off));
      dp[0] = pack_f2_h2(h0 * (float)sv.x, h1 * (float)sv.y);
      dp[1] = pack_f2_h2(h2 * (float)sv.z, h3 * (float)sv.w);
    }}
    return;
  }}

  // Unrolled scalar-register path for M=4..6 (256-elem chunking, 0 dynamic indexing!)
  float a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f, a0_2 = 0.0f, a1_2 = 0.0f;
  float a0_3 = 0.0f, a1_3 = 0.0f, a0_4 = 0.0f, a1_4 = 0.0f, a0_5 = 0.0f, a1_5 = 0.0f;
  const half* x_wave = inp + (size_t)wave * {total_in}u + (size_t)grp * {group_in}u;
  #define WOA_T6_STEP(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    w10_decode_raw((RAW_V), meta, w); \\
    __builtin_amdgcn_sched_barrier(0); \\
    const int kl = (K_LOC); \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[0][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_0 = fdot2_u32(w[0], x0, a0_0); a0_0 = fdot2_u32(w[1], x1, a0_0); a1_0 = fdot2_u32(w[2], x0, a1_0); a1_0 = fdot2_u32(w[3], x1, a1_0); }} \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[1][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_1 = fdot2_u32(w[0], x0, a0_1); a0_1 = fdot2_u32(w[1], x1, a0_1); a1_1 = fdot2_u32(w[2], x0, a1_1); a1_1 = fdot2_u32(w[3], x1, a1_1); }} \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[2][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_2 = fdot2_u32(w[0], x0, a0_2); a0_2 = fdot2_u32(w[1], x1, a0_2); a1_2 = fdot2_u32(w[2], x0, a1_2); a1_2 = fdot2_u32(w[3], x1, a1_2); }} \\
    __builtin_amdgcn_sched_barrier(0); \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[3][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_3 = fdot2_u32(w[0], x0, a0_3); a0_3 = fdot2_u32(w[1], x1, a0_3); a1_3 = fdot2_u32(w[2], x0, a1_3); a1_3 = fdot2_u32(w[3], x1, a1_3); }} \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[4][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_4 = fdot2_u32(w[0], x0, a0_4); a0_4 = fdot2_u32(w[1], x1, a0_4); a1_4 = fdot2_u32(w[2], x0, a1_4); a1_4 = fdot2_u32(w[3], x1, a1_4); }} \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[5][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_5 = fdot2_u32(w[0], x0, a0_5); a0_5 = fdot2_u32(w[1], x1, a0_5); a1_5 = fdot2_u32(w[2], x0, a1_5); a1_5 = fdot2_u32(w[3], x1, a1_5); }} \\
  }} while (0)

  #pragma nounroll
  for (int ch = 0; ch < {n_ch256}; ch++) {{
    if (wave < n_tok_actual) {{
      #pragma unroll
      for (int hk = 0; hk < 2; hk++) {{
        const int k_off = ch * 256 + hk * 128 + lane * 4;
        const half4 xv = *((const half4*)(x_wave + k_off));
        const half4 sp = *((const half4*)(suh_p + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot[wave][hk * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
    }}
    WG_BARRIER();
    w10_Raw r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    w10_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 14; kt += 2) {{
      r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOA_T6_STEP(r0, kt * 16);
      r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOA_T6_STEP(r1, (kt + 1) * 16);
    }}
    r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    __builtin_amdgcn_sched_barrier(0);
    WOA_T6_STEP(r0, 224);
    __builtin_amdgcn_sched_barrier(0);
    WOA_T6_STEP(r1, 240);
    WG_BARRIER();
  }}
  #undef WOA_T6_STEP

  {{ float s0 = quad_sum(a0_0), s1 = quad_sum(a1_0); if (q == 0) {{ smem.y_lds[0][wave * 16 + c0] = s0; smem.y_lds[0][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_1), s1 = quad_sum(a1_1); if (q == 0) {{ smem.y_lds[1][wave * 16 + c0] = s0; smem.y_lds[1][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_2), s1 = quad_sum(a1_2); if (q == 0) {{ smem.y_lds[2][wave * 16 + c0] = s0; smem.y_lds[2][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_3), s1 = quad_sum(a1_3); if (q == 0) {{ smem.y_lds[3][wave * 16 + c0] = s0; smem.y_lds[3][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_4), s1 = quad_sum(a1_4); if (q == 0) {{ smem.y_lds[4][wave * 16 + c0] = s0; smem.y_lds[4][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_5), s1 = quad_sum(a1_5); if (q == 0) {{ smem.y_lds[5][wave * 16 + c0] = s0; smem.y_lds[5][wave * 16 + c0 + 8] = s1; }} }}
  WG_BARRIER();

  if (wave < n_tok_actual) {{
    const int off = lane * 4;
    const half4 sv = *((const half4*)(svh_p + col_base + off));
    float h0 = smem.y_lds[wave][off + 0], h1 = smem.y_lds[wave][off + 1];
    float h2 = smem.y_lds[wave][off + 2], h3 = smem.y_lds[wave][off + 3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    h2_t* dp = (h2_t*)(out + (size_t)wave * {total_out}u + (size_t)grp * {group_out}u + (size_t)(col_base + off));
    dp[0] = pack_f2_h2(h0 * (float)sv.x, h1 * (float)sv.y);
    dp[1] = pack_f2_h2(h2 * (float)sv.z, h3 * (float)sv.w);
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, {o_groups}, 1]",
    description=f"Unrolled 256-chunk fdot2 1-launch 8-group wo_a.slice.0..7 for M=1..6 (k2={k2}, dedicated M<=3 scalar path)",
  )


def gen_exl3_gemv_mul1_sk_k10(n_tok: int) -> KernelSpec:
  """Split-K EXL3 mul1 k2=10 GEMV/WMMA (`grid = [out_features/128, k_splits, 1]`) -> `out_part [k_splits, M, out_features]` f32.
  Eliminates 28-CU wave-tail cliffs on low-WG dense projections (`wo_b` 40 WGs -> 160 WGs, `shared.w1/w3/w2`, `wq_a`, `wkv`)!"""
  assert n_tok in (3, 6, 16)
  k2 = 10
  tile_u32 = 4 * k2
  kname = f"exl3_gemv_mul1_sk_k{k2}_t{n_tok}_f32"
  sig, ksz = build_kernarg_signature([
    ("out_part", "ptr_f32", "write"),
    ("trellis", "ptr_u32", "read"),
    ("x_rot", "ptr_f16", "read"),
    ("svh", "ptr_f16", "read"),
    ("out_features", "i32", "scalar"),
    ("in_features", "i32", "scalar"),
    ("n_tok_actual", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  if n_tok == 16:
    src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_part,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh,
    int out_features,
    int in_features,
    int n_tok_actual,
    int k_splits) {{
  SHARED_MEM union {{
    struct {{
      half xrot[16][128];
      half b_lds[8][16][16];
    }} main;
    float y_lds[16][128];
  }} smem;

  const int gidx0  = bid_x();
  const int ks     = bid_y();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int q      = lane & 3;
  const int c0     = lane >> 2;

  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int n_tiles  = out_features >> 4;
  const size_t row_stride_u32 = (size_t)n_tiles * {tile_u32}u;
  const int n_kb     = in_features >> 7;
  const int kb0      = (ks * n_kb) / k_splits;
  const int kb1      = ((ks + 1) * n_kb) / k_splits;
  const exl3_Meta meta = exl3_make_meta(lane);

  const int row0 = wave * 2;
  const int row1 = row0 + 1;
  const int cw0  = (((lane >> 1) ^ (row0 & 7)) << 3) | ((lane & 1) << 2);
  const int cw1  = (((lane >> 1) ^ (row1 & 7)) << 3) | ((lane & 1) << 2);
  const int v0_ok = (row0 < n_tok_actual);
  const int v1_ok = (row1 < n_tok_actual);
  const half* xr0 = x_rot + (size_t)row0 * (size_t)in_features + (size_t)kb0 * 128u;
  const half* xr1 = x_rot + (size_t)row1 * (size_t)in_features + (size_t)kb0 * 128u;

  const int b_sw_w = (c0 >> 2) & 1;
  const int b_sw_r = (lane16 >> 2) & 1;
  h2_t* b0_lo = (h2_t*)(&smem.main.b_lds[wave][c0][b_sw_w * 8]);
  h2_t* b0_hi = (h2_t*)(&smem.main.b_lds[wave][c0][(1 ^ b_sw_w) * 8]);
  h2_t* b1_lo = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][b_sw_w * 8]);
  h2_t* b1_hi = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][(1 ^ b_sw_w) * 8]);

  float8 acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  const unsigned int* tp = trellis + (size_t)(kb0 * 8) * row_stride_u32 + (size_t)n_tile * {tile_u32}u;

  #define DENSE_SK_WMMA_STEP(RAW_V, KT) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    b0_lo[q] = w[0]; b0_hi[q] = w[1]; \\
    b1_lo[q] = w[2]; b1_hi[q] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    struct {{ uint4 lo, hi; }} bf_u, af_u; \\
    bf_u.lo = *((const uint4*)(&smem.main.b_lds[wave][lane16][b_sw_r * 8])); \\
    bf_u.hi = *((const uint4*)(&smem.main.b_lds[wave][lane16][(1 ^ b_sw_r) * 8])); \\
    const int a_c8 = ((KT) * 2) ^ (lane16 & 7); \\
    af_u.lo = *((const uint4*)(&smem.main.xrot[lane16][a_c8 * 8])); \\
    af_u.hi = *((const uint4*)(&smem.main.xrot[lane16][(a_c8 ^ 1) * 8])); \\
    acc = WMMA_OP(__builtin_bit_cast(wmma_frag_t, af_u), __builtin_bit_cast(wmma_frag_t, bf_u), acc); \\
  }} while (0)

  #pragma nounroll
  for (int kb = kb0; kb < kb1; kb++) {{
    uint2 xv0 = v0_ok ? ((const uint2*)xr0)[lane] : (uint2){{0u, 0u}};
    uint2 xv1 = v1_ok ? ((const uint2*)xr1)[lane] : (uint2){{0u, 0u}};
    *((uint2*)(&smem.main.xrot[row0][cw0])) = xv0;
    *((uint2*)(&smem.main.xrot[row1][cw1])) = xv1;
    xr0 += 128; xr1 += 128;
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      DENSE_SK_WMMA_STEP(r0, kt);
      r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      DENSE_SK_WMMA_STEP(r1, kt + 1);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    __builtin_amdgcn_sched_barrier(0);
    DENSE_SK_WMMA_STEP(r0, 6);
    __builtin_amdgcn_sched_barrier(0);
    DENSE_SK_WMMA_STEP(r1, 7);
    WG_BARRIER();
  }}
  #undef DENSE_SK_WMMA_STEP

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.y_lds[WMMA_Y_ROW(j, half_w)][wave * 16 + lane16] = acc[j];
  }}
  WG_BARRIER();

  const int off = lane * 4;
  const half4 sv = *((const half4*)(svh + col_base + off));
  const float s0 = (float)sv.x, s1 = (float)sv.y, s2 = (float)sv.z, s3 = (float)sv.w;
  const size_t ks_base = (size_t)ks * (size_t)n_tok_actual * (size_t)out_features;
  #pragma unroll
  for (int r = 0; r < 2; r++) {{
    const int row = wave * 2 + r;
    if (row < n_tok_actual) {{
      float h0 = smem.y_lds[row][off + 0], h1 = smem.y_lds[row][off + 1];
      float h2 = smem.y_lds[row][off + 2], h3 = smem.y_lds[row][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      *((float4*)(out_part + ks_base + (size_t)row * (size_t)out_features + (size_t)(col_base + off))) =
        (float4){{h0 * s0, h1 * s1, h2 * s2, h3 * s3}};
    }}
  }}
}}
"""
  else:
    acc_decls = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
    half_t = max(1, n_tok // 2)
    dot_g0 = " ".join(
      f"{{ const h2_t* xp = (const h2_t*)(&smem.x_lds[{t}][k_loc]); "
      f"h2_t x0 = xp[q], x1 = xp[q + 4]; "
      f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
      f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
      for t in range(half_t)
    )
    dot_g1 = " ".join(
      f"{{ const h2_t* xp = (const h2_t*)(&smem.x_lds[{t}][k_loc]); "
      f"h2_t x0 = xp[q], x1 = xp[q + 4]; "
      f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
      f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
      for t in range(half_t, n_tok)
    )
    dot_lines = dot_g0 + (" __builtin_amdgcn_sched_barrier(0); " + dot_g1 if dot_g1 else "")
    red_lines = "\n  ".join(
      f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
      f"if (q == 0) {{ smem.lds_y[{t}][wave * 16 + c0] = s0; smem.lds_y[{t}][wave * 16 + c0 + 8] = s1; }} }}"
      for t in range(n_tok)
    )
    src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_part,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh,
    int out_features,
    int in_features,
    int n_tok_actual,
    int k_splits) {{
  SHARED_MEM union {{
    half  x_lds[{n_tok}][128];
    float lds_y[{n_tok}][128];
  }} smem;

  const int gidx0    = bid_x();
  const int ks       = bid_y();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int n_tiles  = out_features >> 4;
  const size_t row_stride_u32 = (size_t)n_tiles * {tile_u32}u;
  const int n_kb     = in_features >> 7;
  const int kb0      = (ks * n_kb) / k_splits;
  const int kb1      = ((ks + 1) * n_kb) / k_splits;
  const int q        = lane & 3;
  const int c0       = lane >> 2;
  const exl3_Meta meta = exl3_make_meta(lane);

  const unsigned int* tp = trellis + (size_t)(kb0 * 8) * row_stride_u32 + (size_t)n_tile * {tile_u32}u;
  const int wave_valid = (wave < n_tok_actual);
  const half* x_rot_w  = x_rot + (size_t)wave * (size_t)in_features + (size_t)kb0 * 128u;
  {acc_decls}

  #define STEP_SK_DENSE(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    __builtin_amdgcn_sched_barrier(0); \\
    int k_loc = (K_LOC); \\
    {dot_lines} \\
  }} while (0)

  #pragma nounroll
  for (int kb = kb0; kb < kb1; kb++) {{
    if (wave < {n_tok}) {{
      uint2 xv = wave_valid ? ((const uint2*)x_rot_w)[lane] : (uint2){{0u, 0u}};
      ((uint2*)&smem.x_lds[wave][0])[lane] = xv;
      x_rot_w += 128;
    }}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int i = 0; i < 6; i += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SK_DENSE(r0, i * 16);
      r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SK_DENSE(r1, (i + 1) * 16);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    __builtin_amdgcn_sched_barrier(0);
    STEP_SK_DENSE(r0, 96);
    __builtin_amdgcn_sched_barrier(0);
    STEP_SK_DENSE(r1, 112);
    WG_BARRIER();
  }}
  #undef STEP_SK_DENSE

  {red_lines}
  WG_BARRIER();

  if (wave < n_tok_actual && wave < {n_tok}) {{
    const int off = lane * 4;
    float h0 = smem.lds_y[wave][off + 0], h1 = smem.lds_y[wave][off + 1];
    float h2 = smem.lds_y[wave][off + 2], h3 = smem.lds_y[wave][off + 3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    const half4 sv = *((const half4*)(svh + col_base + off));
    const size_t ks_base = (size_t)ks * (size_t)n_tok_actual * (size_t)out_features;
    *((float4*)(out_part + ks_base + (size_t)wave * (size_t)out_features + (size_t)(col_base + off))) =
      (float4){{h0 * (float)sv.x, h1 * (float)sv.y, h2 * (float)sv.z, h3 * (float)sv.w}};
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[out_features / 128, k_splits, 1]",
    description=f"Split-K EXL3 mul1 k2=10 t={n_tok} -> f32[k_splits, M, out_features]",
  )


def gen_sk_reduce_f16() -> KernelSpec:
  """Deterministic Split-K reduction: sums `part[0..k_splits-1, M, N]` f32 -> `out[M, N]` f16 (0 atomics)."""
  kname = "sk_reduce_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("part", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("out_features", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  src = _PREAMBLE + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ out,
    const float* __restrict__ part,
    int n_tok,
    int out_features,
    int k_splits) {{
  const int col_off = bid_x() * 128 + tid_x() * 4;
  const int tok     = bid_y();
  if (col_off >= out_features || tok >= n_tok) return;
  const size_t stride = (size_t)n_tok * (size_t)out_features;
  const size_t row_off = (size_t)tok * (size_t)out_features + (size_t)col_off;
  float4 acc = *((const float4*)(part + row_off));
  for (int ks = 1; ks < k_splits; ks++) {{
    const float4 v = *((const float4*)(part + (size_t)ks * stride + row_off));
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }}
  h2_t* dst = (h2_t*)(out + row_off);
  dst[0] = pack_f2_h2(acc.x, acc.y);
  dst[1] = pack_f2_h2(acc.z, acc.w);
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[out_features / 128, n_tok, 1]",
    description="Deterministic Split-K f32[k_splits, M, N] -> f16[M, N] reduction",
  )


def gen_hc_mixes_proj_sk() -> KernelSpec:
  """High-occupancy Split-K `hc_mixes_proj` (`grid = [mix_hc, k_splits, ceil(n_tok/8)]`, e.g. 24x5 = 120 WGs = 4.3 waves/CU!):
  writes `part_dot[k_splits, n_tok, mix_hc]` + `part_sq[k_splits, n_tok]` (computed ONLY by `row==0`!) into `part_buf`,
  reduced inline inside `hc_split_sinkhorn_sk` with ZERO extra launches or barriers!"""
  kname = "hc_mixes_proj_sk"
  sig, ksz = build_kernarg_signature([
    ("part_buf", "ptr_f32", "write"),
    ("x", "ptr_f16", "read"),
    ("hc_fn", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("hc_dim", "i32", "scalar"),
    ("mix_hc", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ part_buf,
    const half* __restrict__ x,
    const float* __restrict__ hc_fn,
    int n_tok,
    int hc_dim,
    int mix_hc,
    int k_splits) {{
  SHARED_MEM float wdot[8][8];
  SHARED_MEM float wsq[8][8];
  const int row  = bid_x();
  const int ks   = bid_y();
  const int tok0 = bid_z() * 8;
  if (row >= mix_hc || ks >= k_splits || tok0 >= n_tok) return;
  const int cnt  = ((n_tok - tok0) < 8) ? (n_tok - tok0) : 8;
  const int tid  = tid_x();
  const int lane = tid & 31;
  const int wave = tid >> 5;

  const int k_start = (ks * hc_dim) / k_splits;
  const int k_end   = ((ks + 1) * hc_dim) / k_splits;
  const int k_len   = k_end - k_start;
  const int n2048   = k_len >> 11;
  const int rem8    = (k_len >> 3) & 255;
  const unsigned int t_off = (unsigned int)tid << 3;

  const float* wp = hc_fn + (size_t)row * (size_t)hc_dim + (size_t)k_start;
  const size_t x_stride = (size_t)hc_dim;
  const half* xp0 = x + (size_t)tok0 * x_stride + (size_t)k_start;
  const size_t dot_ks_off = (size_t)ks * (size_t)n_tok * (size_t)mix_hc;
  const size_t sq_base    = (size_t)k_splits * (size_t)n_tok * (size_t)mix_hc + (size_t)ks * (size_t)n_tok;

  #define HCSK_DOT8(XV, W0, W1, D) do {{ \\
    (D) += (float)(XV)[0] * (W0).x + (float)(XV)[1] * (W0).y + (float)(XV)[2] * (W0).z + (float)(XV)[3] * (W0).w \\
         + (float)(XV)[4] * (W1).x + (float)(XV)[5] * (W1).y + (float)(XV)[6] * (W1).z + (float)(XV)[7] * (W1).w; \\
  }} while (0)
  #define HCSK_SQ8(XV, S) do {{ \\
    const float x0 = (float)(XV)[0], x1 = (float)(XV)[1], x2 = (float)(XV)[2], x3 = (float)(XV)[3]; \\
    const float x4 = (float)(XV)[4], x5 = (float)(XV)[5], x6 = (float)(XV)[6], x7 = (float)(XV)[7]; \\
    (S) += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7; \\
  }} while (0)

  if (cnt == 1) {{
    float d0 = 0.0f, s0 = 0.0f;
    const float* wc = wp;
    const half*  p0 = xp0;
    #pragma nounroll
    for (int blk = 0; blk < n2048; blk++) {{
      const float4 w0 = *((const float4*)(wc + t_off));
      const float4 w1 = *((const float4*)(wc + t_off + 4u));
      const half8  v0 = *((const half8*)(p0 + t_off));
      HCSK_DOT8(v0, w0, w1, d0);
      if (row == 0) {{ HCSK_SQ8(v0, s0); }}
      wc += 2048; p0 += 2048;
    }}
    if (tid < rem8) {{
      const float4 w0 = *((const float4*)(wc + t_off));
      const float4 w1 = *((const float4*)(wc + t_off + 4u));
      const half8  v0 = *((const half8*)(p0 + t_off));
      HCSK_DOT8(v0, w0, w1, d0);
      if (row == 0) {{ HCSK_SQ8(v0, s0); }}
    }}
    d0 = wave32_sum_f32(d0);
    if (lane == 0) wdot[0][wave] = d0;
    if (row == 0) {{
      s0 = wave32_sum_f32(s0);
      if (lane == 0) wsq[0][wave] = s0;
    }}
    WG_BARRIER();
    if (wave == 0) {{
      float td = wave32_sum_f32((lane < 8) ? wdot[0][lane] : 0.0f);
      if (lane == 0) part_buf[dot_ks_off + (size_t)tok0 * (size_t)mix_hc + (size_t)row] = td;
      if (row == 0) {{
        float ts = wave32_sum_f32((lane < 8) ? wsq[0][lane] : 0.0f);
        if (lane == 0) part_buf[sq_base + (size_t)tok0] = ts;
      }}
    }}
    return;
  }}

  if (cnt <= 3) {{
    const half* xp1 = (1 < cnt) ? (xp0 + x_stride) : xp0;
    const half* xp2 = (2 < cnt) ? (xp1 + x_stride) : xp0;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    const float* wc = wp;
    const half* p0 = xp0; const half* p1 = xp1; const half* p2 = xp2;
    #pragma nounroll
    for (int blk = 0; blk < n2048; blk++) {{
      const float4 w0 = *((const float4*)(wc + t_off));
      const float4 w1 = *((const float4*)(wc + t_off + 4u));
      const half8 v0 = *((const half8*)(p0 + t_off));
      const half8 v1 = *((const half8*)(p1 + t_off));
      const half8 v2 = *((const half8*)(p2 + t_off));
      HCSK_DOT8(v0, w0, w1, d0); HCSK_DOT8(v1, w0, w1, d1); HCSK_DOT8(v2, w0, w1, d2);
      if (row == 0) {{ HCSK_SQ8(v0, s0); HCSK_SQ8(v1, s1); HCSK_SQ8(v2, s2); }}
      wc += 2048; p0 += 2048; p1 += 2048; p2 += 2048;
    }}
    if (tid < rem8) {{
      const float4 w0 = *((const float4*)(wc + t_off));
      const float4 w1 = *((const float4*)(wc + t_off + 4u));
      const half8 v0 = *((const half8*)(p0 + t_off));
      const half8 v1 = *((const half8*)(p1 + t_off));
      const half8 v2 = *((const half8*)(p2 + t_off));
      HCSK_DOT8(v0, w0, w1, d0); HCSK_DOT8(v1, w0, w1, d1); HCSK_DOT8(v2, w0, w1, d2);
      if (row == 0) {{ HCSK_SQ8(v0, s0); HCSK_SQ8(v1, s1); HCSK_SQ8(v2, s2); }}
    }}
    d0 = wave32_sum_f32(d0); d1 = wave32_sum_f32(d1); d2 = wave32_sum_f32(d2);
    if (lane == 0) {{ wdot[0][wave] = d0; wdot[1][wave] = d1; wdot[2][wave] = d2; }}
    if (row == 0) {{
      s0 = wave32_sum_f32(s0); s1 = wave32_sum_f32(s1); s2 = wave32_sum_f32(s2);
      if (lane == 0) {{ wsq[0][wave] = s0; wsq[1][wave] = s1; wsq[2][wave] = s2; }}
    }}
    WG_BARRIER();
    if (wave < cnt) {{
      float td = wave32_sum_f32((lane < 8) ? wdot[wave][lane] : 0.0f);
      if (lane == 0) part_buf[dot_ks_off + (size_t)(tok0 + wave) * (size_t)mix_hc + (size_t)row] = td;
      if (row == 0) {{
        float ts = wave32_sum_f32((lane < 8) ? wsq[wave][lane] : 0.0f);
        if (lane == 0) part_buf[sq_base + (size_t)(tok0 + wave)] = ts;
      }}
    }}
    return;
  }}

  const half* xp1 = (1 < cnt) ? (xp0 + x_stride) : xp0;
  const half* xp2 = (2 < cnt) ? (xp1 + x_stride) : xp0;
  const half* xp3 = (3 < cnt) ? (xp2 + x_stride) : xp0;
  const half* xp4 = (4 < cnt) ? (xp3 + x_stride) : xp0;
  const half* xp5 = (5 < cnt) ? (xp4 + x_stride) : xp0;
  const half* xp6 = (6 < cnt) ? (xp5 + x_stride) : xp0;
  const half* xp7 = (7 < cnt) ? (xp6 + x_stride) : xp0;
  float dot[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  float sq[8]  = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  const float* wc = wp;
  const half* p0 = xp0; const half* p1 = xp1; const half* p2 = xp2; const half* p3 = xp3;
  const half* p4 = xp4; const half* p5 = xp5; const half* p6 = xp6; const half* p7 = xp7;
  #pragma nounroll
  for (int blk = 0; blk < n2048; blk++) {{
    const float4 w0 = *((const float4*)(wc + t_off));
    const float4 w1 = *((const float4*)(wc + t_off + 4u));
    const half8 v0 = *((const half8*)(p0 + t_off));
    const half8 v1 = *((const half8*)(p1 + t_off));
    const half8 v2 = *((const half8*)(p2 + t_off));
    const half8 v3 = *((const half8*)(p3 + t_off));
    HCSK_DOT8(v0, w0, w1, dot[0]); HCSK_DOT8(v1, w0, w1, dot[1]);
    HCSK_DOT8(v2, w0, w1, dot[2]); HCSK_DOT8(v3, w0, w1, dot[3]);
    if (row == 0) {{ HCSK_SQ8(v0, sq[0]); HCSK_SQ8(v1, sq[1]); HCSK_SQ8(v2, sq[2]); HCSK_SQ8(v3, sq[3]); }}
    __builtin_amdgcn_sched_barrier(0);
    const half8 v4 = *((const half8*)(p4 + t_off));
    const half8 v5 = *((const half8*)(p5 + t_off));
    const half8 v6 = *((const half8*)(p6 + t_off));
    const half8 v7 = *((const half8*)(p7 + t_off));
    HCSK_DOT8(v4, w0, w1, dot[4]); HCSK_DOT8(v5, w0, w1, dot[5]);
    HCSK_DOT8(v6, w0, w1, dot[6]); HCSK_DOT8(v7, w0, w1, dot[7]);
    if (row == 0) {{ HCSK_SQ8(v4, sq[4]); HCSK_SQ8(v5, sq[5]); HCSK_SQ8(v6, sq[6]); HCSK_SQ8(v7, sq[7]); }}
    wc += 2048;
    p0 += 2048; p1 += 2048; p2 += 2048; p3 += 2048;
    p4 += 2048; p5 += 2048; p6 += 2048; p7 += 2048;
  }}
  if (tid < rem8) {{
    const float4 w0 = *((const float4*)(wc + t_off));
    const float4 w1 = *((const float4*)(wc + t_off + 4u));
    const half8 v0 = *((const half8*)(p0 + t_off)); const half8 v1 = *((const half8*)(p1 + t_off));
    const half8 v2 = *((const half8*)(p2 + t_off)); const half8 v3 = *((const half8*)(p3 + t_off));
    const half8 v4 = *((const half8*)(p4 + t_off)); const half8 v5 = *((const half8*)(p5 + t_off));
    const half8 v6 = *((const half8*)(p6 + t_off)); const half8 v7 = *((const half8*)(p7 + t_off));
    HCSK_DOT8(v0, w0, w1, dot[0]); HCSK_DOT8(v1, w0, w1, dot[1]); HCSK_DOT8(v2, w0, w1, dot[2]); HCSK_DOT8(v3, w0, w1, dot[3]);
    HCSK_DOT8(v4, w0, w1, dot[4]); HCSK_DOT8(v5, w0, w1, dot[5]); HCSK_DOT8(v6, w0, w1, dot[6]); HCSK_DOT8(v7, w0, w1, dot[7]);
    if (row == 0) {{
      HCSK_SQ8(v0, sq[0]); HCSK_SQ8(v1, sq[1]); HCSK_SQ8(v2, sq[2]); HCSK_SQ8(v3, sq[3]);
      HCSK_SQ8(v4, sq[4]); HCSK_SQ8(v5, sq[5]); HCSK_SQ8(v6, sq[6]); HCSK_SQ8(v7, sq[7]);
    }}
  }}
  #undef HCSK_DOT8
  #undef HCSK_SQ8

  #pragma unroll
  for (int t = 0; t < 8; t++) {{
    if (t < cnt) {{
      float td = wave32_sum_f32(dot[t]);
      if (lane == 0) wdot[t][wave] = td;
      if (row == 0) {{
        float ts = wave32_sum_f32(sq[t]);
        if (lane == 0) wsq[t][wave] = ts;
      }}
    }}
  }}
  WG_BARRIER();
  if (wave < cnt) {{
    float td = wave32_sum_f32((lane < 8) ? wdot[wave][lane] : 0.0f);
    if (lane == 0) part_buf[dot_ks_off + (size_t)(tok0 + wave) * (size_t)mix_hc + (size_t)row] = td;
    if (row == 0) {{
      float ts = wave32_sum_f32((lane < 8) ? wsq[wave][lane] : 0.0f);
      if (lane == 0) part_buf[sq_base + (size_t)(tok0 + wave)] = ts;
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(256, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[mix_hc, k_splits, (n_tok + 7) / 8]",
    description="High-occupancy Split-K hc_mixes_proj (24x5=120 WGs, row==0 only sq, 0 atomics)",
  )


def gen_hc_split_sinkhorn_sk(*, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6) -> KernelSpec:
  """Fused Split-K reduction + exact 20-iter Sinkhorn-Knopp (`hc_mixes_proj_sk` consumer, 0 extra launches)."""
  kname = "hc_split_sinkhorn_sk"
  mix_hc = (2 + hc_mult) * hc_mult
  eps_lit = f"{float(eps):.9e}f"
  sig, ksz = build_kernarg_signature([
    ("pre_out", "ptr_f32", "write"),
    ("post_out", "ptr_f32", "write"),
    ("comb_out", "ptr_f32", "write"),
    ("part_buf", "ptr_f32", "read"),
    ("hc_scale", "ptr_f32", "read"),
    ("hc_base", "ptr_f32", "read"),
    ("n_tok", "i32", "scalar"),
    ("hc_dim", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
    ("rms_eps", "f32", "scalar"),
  ])
  src = _PREAMBLE + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    const float* __restrict__ part_buf,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int n_tok,
    int hc_dim,
    int k_splits,
    float rms_eps) {{
  const int i = bid_x() * 32 + tid_x();
  if (i >= n_tok) return;

  const size_t dot_stride = (size_t)n_tok * {mix_hc}u;
  const size_t sq_base    = (size_t)k_splits * dot_stride;
  float tot_sq = 0.0f;
  for (int ks = 0; ks < k_splits; ks++) {{
    tot_sq += part_buf[sq_base + (size_t)ks * (size_t)n_tok + (size_t)i];
  }}
  const float rstd = exact_rsqrtf(tot_sq / (float)hc_dim + rms_eps);

  float mx[{mix_hc}];
  #pragma unroll
  for (int m = 0; m < {mix_hc}; m++) {{
    float s = 0.0f;
    for (int ks = 0; ks < k_splits; ks++) {{
      s += part_buf[(size_t)ks * dot_stride + (size_t)i * {mix_hc}u + (size_t)m];
    }}
    mx[m] = s * rstd;
  }}

  const float s0 = hc_scale[0];
  const float s1 = hc_scale[1];
  const float s2 = hc_scale[2];

  float* pre_p  = pre_out  + (size_t)i * {hc_mult}u;
  float* post_p = post_out + (size_t)i * {hc_mult}u;
  #pragma unroll
  for (int j = 0; j < {hc_mult}; j++) {{
    pre_p[j]  = exact_sigmoid(mx[j] * s0 + hc_base[j]) + {eps_lit};
    post_p[j] = 2.0f * exact_sigmoid(mx[j + {hc_mult}] * s1 + hc_base[j + {hc_mult}]);
  }}

  float c[{hc_mult}][{hc_mult}];
  #pragma unroll
  for (int j = 0; j < {hc_mult}; j++) {{
    float rmax = -3.402823466e+38f;
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      const int idx = {2 * hc_mult} + j * {hc_mult} + k;
      const float v = mx[idx] * s2 + hc_base[idx];
      c[j][k] = v;
      if (v > rmax) rmax = v;
    }}
    float rsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      const float e = exact_expf(c[j][k] - rmax);
      c[j][k] = e;
      rsum += e;
    }}
    const float inv_rs = 1.0f / rsum;
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      c[j][k] = c[j][k] * inv_rs + {eps_lit};
    }}
  }}

  #pragma unroll
  for (int k = 0; k < {hc_mult}; k++) {{
    float csum = 0.0f;
    #pragma unroll
    for (int j = 0; j < {hc_mult}; j++) csum += c[j][k];
    const float inv_cs = 1.0f / (csum + {eps_lit});
    #pragma unroll
    for (int j = 0; j < {hc_mult}; j++) c[j][k] *= inv_cs;
  }}

  #pragma unroll 1
  for (int it = 0; it < {sinkhorn_iters - 1}; it++) {{
    #pragma unroll
    for (int j = 0; j < {hc_mult}; j++) {{
      float rsum = 0.0f;
      #pragma unroll
      for (int k = 0; k < {hc_mult}; k++) rsum += c[j][k];
      const float inv_rs = 1.0f / (rsum + {eps_lit});
      #pragma unroll
      for (int k = 0; k < {hc_mult}; k++) c[j][k] *= inv_rs;
    }}
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      float csum = 0.0f;
      #pragma unroll
      for (int j = 0; j < {hc_mult}; j++) csum += c[j][k];
      const float inv_cs = 1.0f / (csum + {eps_lit});
      #pragma unroll
      for (int j = 0; j < {hc_mult}; j++) c[j][k] *= inv_cs;
    }}
  }}

  float* comb_p = comb_out + (size_t)i * {hc_mult * hc_mult}u;
  #pragma unroll
  for (int j = 0; j < {hc_mult}; j++) {{
    #pragma unroll
    for (int k = 0; k < {hc_mult}; k++) {{
      comb_p[j * {hc_mult} + k] = c[j][k];
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[(n_tok + 31) / 32, 1, 1]",
    description="Fused Split-K reduction + 20-iter Sinkhorn-Knopp for hc_mixes_proj_sk",
  )


def gen_dsv41_wo_a_grouped_sk_k10_dyn(
  n_tok: int,
  *,
  o_groups: int = 8,
  group_in: int = 4096,
  group_out: int = 1024,
  k2: int = 10,
) -> KernelSpec:
  """Lean `<= 62 VGPR` Split-K 8-group `wo_a.slice.0..7` for `T=1`, `T=2..3`, or `T=4..8` (`grid=[8, 8, k_splits]`,
  supports ANY `k_splits` e.g. 2/3/4 via paired 256-chunk + optional odd-128 tail, ZERO `b_lds`!)."""
  assert n_tok in (1, 3, 8)
  assert group_in % 128 == 0 and group_out % 128 == 0
  total_in = o_groups * group_in
  total_out = o_groups * group_out
  n_wg_x = group_out // 128
  n_tiles = group_out // 16
  tile_u32 = 4 * k2
  stride = n_tiles * tile_u32
  n_kb = group_in // 128
  kname = f"dsv41_wo_a_grouped_sk_k{k2}_t{n_tok}_f32"
  sig, ksz = build_kernarg_signature([
    ("out_part", "ptr_f32", "write"),
    ("inp", "ptr_f16", "read"),
    ("trellis_ptrs", "ptr_u64", "read"),
    ("suh_ptrs", "ptr_u64", "read"),
    ("n_tok_actual", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  acc_decls = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
  dot_groups = []
  for g0 in range(0, n_tok, 3):
    g1 = min(n_tok, g0 + 3)
    dot_groups.append(" ".join(
      f"{{ const h2_t* xp = (const h2_t*)(&smem.xrot[{t}][kl]); "
      f"h2_t x0 = xp[q], x1 = xp[q + 4]; "
      f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
      f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
      for t in range(g0, g1)
    ))
  dot_lines = " __builtin_amdgcn_sched_barrier(0); ".join(dot_groups)
  red_lines = "\n  ".join(
    f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
    f"if (q == 0) {{ smem.y_lds[{t}][wave * 16 + c0] = s0; smem.y_lds[{t}][wave * 16 + c0 + 8] = s1; }} }}"
    for t in range(n_tok)
  )
  if n_tok <= 3:
    load_256 = f"""if (wave < 2 * {n_tok}) {{
      const int lt = wave >> 1;
      const int lh = wave & 1;
      if (lt < n_tok_actual) {{
        const int k_off = (kb + lh) * 128 + lane * 4;
        const half4 xv = *((const half4*)(inp + (size_t)lt * {total_in}u + (size_t)grp * {group_in}u + (size_t)k_off));
        const half4 sp = *((const half4*)(suh_p + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot[lt][lh * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
    }}"""
  else:
    load_256 = f"""if (wave < n_tok_actual) {{
      const half* xw = inp + (size_t)wave * {total_in}u + (size_t)grp * {group_in}u;
      #pragma unroll
      for (int lh = 0; lh < 2; lh++) {{
        const int k_off = (kb + lh) * 128 + lane * 4;
        const half4 xv = *((const half4*)(xw + k_off));
        const half4 sp = *((const half4*)(suh_p + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot[wave][lh * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
    }}"""
  src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, prefix="w10", nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_part,
    const half* __restrict__ inp,
    const uint64_t* __restrict__ trellis_ptrs,
    const uint64_t* __restrict__ suh_ptrs,
    int n_tok_actual,
    int k_splits) {{
  SHARED_MEM union {{
    half  xrot[{n_tok}][256];
    float y_lds[{n_tok}][128];
  }} smem;

  const int gidx0 = bid_x();
  const int grp   = bid_y();
  const int ks    = bid_z();
  if (n_tok_actual <= 0 || n_tok_actual > {n_tok} || grp >= {o_groups} || ks >= k_splits) return;
  const int lane = tid_x();
  const int wave = WAVE_UNIFORM(tid_y());
  const int q    = lane & 3;
  const int c0   = lane >> 2;

  const unsigned int* trellis = (const unsigned int*)wave_uniform_u64(trellis_ptrs[grp]);
  const half* suh_p           = (const half*)wave_uniform_u64(suh_ptrs[grp]);

  const int kb0     = (ks * {n_kb}) / k_splits;
  const int kb1     = ((ks + 1) * {n_kb}) / k_splits;
  const int kb_pair = kb0 + (((kb1 - kb0) >> 1) << 1);
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const w10_Meta meta = w10_make_meta(lane);
  const unsigned int* tp = trellis + (size_t)(kb0 * 8) * {stride}u + (size_t)n_tile * {tile_u32}u;
  const size_t ks_base = (size_t)ks * (size_t)n_tok_actual * {total_out}u;
  {acc_decls}

  #define WOASKD_STEP(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    w10_decode_raw((RAW_V), meta, w); \\
    __builtin_amdgcn_sched_barrier(0); \\
    const int kl = (K_LOC); \\
    {dot_lines} \\
  }} while (0)

  #pragma nounroll
  for (int kb = kb0; kb < kb_pair; kb += 2) {{
    {load_256}
    WG_BARRIER();
    w10_Raw r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    w10_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 14; kt += 2) {{
      r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOASKD_STEP(r0, kt * 16);
      r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOASKD_STEP(r1, (kt + 1) * 16);
    }}
    r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    __builtin_amdgcn_sched_barrier(0);
    WOASKD_STEP(r0, 224);
    __builtin_amdgcn_sched_barrier(0);
    WOASKD_STEP(r1, 240);
    WG_BARRIER();
  }}

  if (kb_pair < kb1) {{
    if (wave < n_tok_actual) {{
      const int k_off = kb_pair * 128 + lane * 4;
      const half4 xv = *((const half4*)(inp + (size_t)wave * {total_in}u + (size_t)grp * {group_in}u + (size_t)k_off));
      const half4 sp = *((const half4*)(suh_p + k_off));
      float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
      float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.xrot[wave][lane * 4]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }}
    WG_BARRIER();
    w10_Raw r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    w10_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOASKD_STEP(r0, kt * 16);
      r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOASKD_STEP(r1, (kt + 1) * 16);
    }}
    r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    __builtin_amdgcn_sched_barrier(0);
    WOASKD_STEP(r0, 96);
    __builtin_amdgcn_sched_barrier(0);
    WOASKD_STEP(r1, 112);
    WG_BARRIER();
  }}
  #undef WOASKD_STEP

  {red_lines}
  WG_BARRIER();
  if (wave < n_tok_actual) {{
    const int off = lane * 4;
    *((float4*)(out_part + ks_base + (size_t)wave * {total_out}u + (size_t)grp * {group_out}u + (size_t)(col_base + off))) =
      *((const float4*)(&smem.y_lds[wave][off]));
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, {o_groups}, k_splits]",
    description=f"Split-K 8-group wo_a.slice.0..7 T={n_tok} (k2={k2}, 256-chunk + odd-128 tail, pre-Hadamard f32 partials)",
  )


def gen_dsv41_wo_a_grouped_sk_k10_t6_f32(
  *,
  o_groups: int = 8,
  group_in: int = 4096,
  group_out: int = 1024,
  k2: int = 10,
) -> KernelSpec:
  """Split-K 8-group `wo_a.slice.0..7` for `M=1..6` (`grid=[8, 8, k_splits]`, 128-256 WGs -> eliminates 64-WG tail cliff!)."""
  assert group_in % 256 == 0 and group_out % 128 == 0
  total_in = o_groups * group_in
  total_out = o_groups * group_out
  n_wg_x = group_out // 128
  n_tiles = group_out // 16
  tile_u32 = 4 * k2
  stride = n_tiles * tile_u32
  n_ch256 = group_in // 256
  kname = f"dsv41_wo_a_grouped_sk_k{k2}_t6_f32"
  sig, ksz = build_kernarg_signature([
    ("out_part", "ptr_f32", "write"),
    ("inp", "ptr_f16", "read"),
    ("trellis_ptrs", "ptr_u64", "read"),
    ("suh_ptrs", "ptr_u64", "read"),
    ("n_tok_actual", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, prefix="w10", nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_part,
    const half* __restrict__ inp,
    const uint64_t* __restrict__ trellis_ptrs,
    const uint64_t* __restrict__ suh_ptrs,
    int n_tok_actual,
    int k_splits) {{
  SHARED_MEM union {{
    half  xrot[6][256];
    float y_lds[6][128];
  }} smem;

  const int gidx0 = bid_x();
  const int grp   = bid_y();
  const int ks    = bid_z();
  if (n_tok_actual <= 0 || n_tok_actual > 6 || grp >= {o_groups} || ks >= k_splits) return;
  const int lane = tid_x();
  const int wave = WAVE_UNIFORM(tid_y());
  const int q    = lane & 3;
  const int c0   = lane >> 2;

  const unsigned int* trellis = (const unsigned int*)wave_uniform_u64(trellis_ptrs[grp]);
  const half* suh_p           = (const half*)wave_uniform_u64(suh_ptrs[grp]);

  const int ch0 = (ks * {n_ch256}) / k_splits;
  const int ch1 = ((ks + 1) * {n_ch256}) / k_splits;
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const w10_Meta meta = w10_make_meta(lane);
  const unsigned int* tp = trellis + (size_t)(ch0 * 16) * {stride}u + (size_t)n_tile * {tile_u32}u;
  const size_t ks_base = (size_t)ks * (size_t)n_tok_actual * {total_out}u;

  if (n_tok_actual <= 3) {{
    float a0_0 = 0.0f, a1_0 = 0.0f;
    float a0_1 = 0.0f, a1_1 = 0.0f;
    float a0_2 = 0.0f, a1_2 = 0.0f;
    const int l_tok = wave >> 1;
    const int l_hk  = wave & 1;
    const half* x_tok = inp + (size_t)l_tok * {total_in}u + (size_t)grp * {group_in}u;
    #define WOASK_T3_STEP(RAW_V, K_LOC) do {{ \\
      h2_t w[4]; \\
      w10_decode_raw((RAW_V), meta, w); \\
      __builtin_amdgcn_sched_barrier(0); \\
      const int kl = (K_LOC); \\
      {{ const h2_t* xp = (const h2_t*)(&smem.xrot[0][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; \\
         a0_0 = fdot2_u32(w[0], x0, a0_0); a0_0 = fdot2_u32(w[1], x1, a0_0); \\
         a1_0 = fdot2_u32(w[2], x0, a1_0); a1_0 = fdot2_u32(w[3], x1, a1_0); }} \\
      {{ const h2_t* xp = (const h2_t*)(&smem.xrot[1][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; \\
         a0_1 = fdot2_u32(w[0], x0, a0_1); a0_1 = fdot2_u32(w[1], x1, a0_1); \\
         a1_1 = fdot2_u32(w[2], x0, a1_1); a1_1 = fdot2_u32(w[3], x1, a1_1); }} \\
      {{ const h2_t* xp = (const h2_t*)(&smem.xrot[2][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; \\
         a0_2 = fdot2_u32(w[0], x0, a0_2); a0_2 = fdot2_u32(w[1], x1, a0_2); \\
         a1_2 = fdot2_u32(w[2], x0, a1_2); a1_2 = fdot2_u32(w[3], x1, a1_2); }} \\
    }} while (0)

    #pragma nounroll
    for (int ch = ch0; ch < ch1; ch++) {{
      if (l_tok < n_tok_actual && wave < 6) {{
        const int k_off = ch * 256 + l_hk * 128 + lane * 4;
        const half4 xv = *((const half4*)(x_tok + k_off));
        const half4 sp = *((const half4*)(suh_p + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot[l_tok][l_hk * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
      WG_BARRIER();
      w10_Raw r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      w10_Raw r1;
      #pragma nounroll
      for (int kt = 0; kt < 14; kt += 2) {{
        r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
        __builtin_amdgcn_sched_barrier(0);
        WOASK_T3_STEP(r0, kt * 16);
        r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
        __builtin_amdgcn_sched_barrier(0);
        WOASK_T3_STEP(r1, (kt + 1) * 16);
      }}
      r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOASK_T3_STEP(r0, 224);
      __builtin_amdgcn_sched_barrier(0);
      WOASK_T3_STEP(r1, 240);
      WG_BARRIER();
    }}
    #undef WOASK_T3_STEP

    {{ float s0 = quad_sum(a0_0), s1 = quad_sum(a1_0); if (q == 0) {{ smem.y_lds[0][wave * 16 + c0] = s0; smem.y_lds[0][wave * 16 + c0 + 8] = s1; }} }}
    {{ float s0 = quad_sum(a0_1), s1 = quad_sum(a1_1); if (q == 0) {{ smem.y_lds[1][wave * 16 + c0] = s0; smem.y_lds[1][wave * 16 + c0 + 8] = s1; }} }}
    {{ float s0 = quad_sum(a0_2), s1 = quad_sum(a1_2); if (q == 0) {{ smem.y_lds[2][wave * 16 + c0] = s0; smem.y_lds[2][wave * 16 + c0 + 8] = s1; }} }}
    WG_BARRIER();
    if (wave < n_tok_actual) {{
      const int off = lane * 4;
      *((float4*)(out_part + ks_base + (size_t)wave * {total_out}u + (size_t)grp * {group_out}u + (size_t)(col_base + off))) =
        *((const float4*)(&smem.y_lds[wave][off]));
    }}
    return;
  }}

  float a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f, a0_2 = 0.0f, a1_2 = 0.0f;
  float a0_3 = 0.0f, a1_3 = 0.0f, a0_4 = 0.0f, a1_4 = 0.0f, a0_5 = 0.0f, a1_5 = 0.0f;
  const half* x_wave = inp + (size_t)wave * {total_in}u + (size_t)grp * {group_in}u;
  #define WOASK_T6_STEP(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    w10_decode_raw((RAW_V), meta, w); \\
    __builtin_amdgcn_sched_barrier(0); \\
    const int kl = (K_LOC); \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[0][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_0 = fdot2_u32(w[0], x0, a0_0); a0_0 = fdot2_u32(w[1], x1, a0_0); a1_0 = fdot2_u32(w[2], x0, a1_0); a1_0 = fdot2_u32(w[3], x1, a1_0); }} \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[1][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_1 = fdot2_u32(w[0], x0, a0_1); a0_1 = fdot2_u32(w[1], x1, a0_1); a1_1 = fdot2_u32(w[2], x0, a1_1); a1_1 = fdot2_u32(w[3], x1, a1_1); }} \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[2][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_2 = fdot2_u32(w[0], x0, a0_2); a0_2 = fdot2_u32(w[1], x1, a0_2); a1_2 = fdot2_u32(w[2], x0, a1_2); a1_2 = fdot2_u32(w[3], x1, a1_2); }} \\
    __builtin_amdgcn_sched_barrier(0); \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[3][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_3 = fdot2_u32(w[0], x0, a0_3); a0_3 = fdot2_u32(w[1], x1, a0_3); a1_3 = fdot2_u32(w[2], x0, a1_3); a1_3 = fdot2_u32(w[3], x1, a1_3); }} \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[4][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_4 = fdot2_u32(w[0], x0, a0_4); a0_4 = fdot2_u32(w[1], x1, a0_4); a1_4 = fdot2_u32(w[2], x0, a1_4); a1_4 = fdot2_u32(w[3], x1, a1_4); }} \\
    {{ const h2_t* xp = (const h2_t*)(&smem.xrot[5][kl]); h2_t x0 = xp[q], x1 = xp[q + 4]; a0_5 = fdot2_u32(w[0], x0, a0_5); a0_5 = fdot2_u32(w[1], x1, a0_5); a1_5 = fdot2_u32(w[2], x0, a1_5); a1_5 = fdot2_u32(w[3], x1, a1_5); }} \\
  }} while (0)

  #pragma nounroll
  for (int ch = ch0; ch < ch1; ch++) {{
    if (wave < n_tok_actual) {{
      #pragma unroll
      for (int hk = 0; hk < 2; hk++) {{
        const int k_off = ch * 256 + hk * 128 + lane * 4;
        const half4 xv = *((const half4*)(x_wave + k_off));
        const half4 sp = *((const half4*)(suh_p + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot[wave][hk * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
    }}
    WG_BARRIER();
    w10_Raw r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    w10_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 14; kt += 2) {{
      r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOASK_T6_STEP(r0, kt * 16);
      r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOASK_T6_STEP(r1, (kt + 1) * 16);
    }}
    r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    __builtin_amdgcn_sched_barrier(0);
    WOASK_T6_STEP(r0, 224);
    __builtin_amdgcn_sched_barrier(0);
    WOASK_T6_STEP(r1, 240);
    WG_BARRIER();
  }}
  #undef WOASK_T6_STEP

  {{ float s0 = quad_sum(a0_0), s1 = quad_sum(a1_0); if (q == 0) {{ smem.y_lds[0][wave * 16 + c0] = s0; smem.y_lds[0][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_1), s1 = quad_sum(a1_1); if (q == 0) {{ smem.y_lds[1][wave * 16 + c0] = s0; smem.y_lds[1][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_2), s1 = quad_sum(a1_2); if (q == 0) {{ smem.y_lds[2][wave * 16 + c0] = s0; smem.y_lds[2][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_3), s1 = quad_sum(a1_3); if (q == 0) {{ smem.y_lds[3][wave * 16 + c0] = s0; smem.y_lds[3][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_4), s1 = quad_sum(a1_4); if (q == 0) {{ smem.y_lds[4][wave * 16 + c0] = s0; smem.y_lds[4][wave * 16 + c0 + 8] = s1; }} }}
  {{ float s0 = quad_sum(a0_5), s1 = quad_sum(a1_5); if (q == 0) {{ smem.y_lds[5][wave * 16 + c0] = s0; smem.y_lds[5][wave * 16 + c0 + 8] = s1; }} }}
  WG_BARRIER();
  if (wave < n_tok_actual) {{
    const int off = lane * 4;
    *((float4*)(out_part + ks_base + (size_t)wave * {total_out}u + (size_t)grp * {group_out}u + (size_t)(col_base + off))) =
      *((const float4*)(&smem.y_lds[wave][off]));
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, {o_groups}, k_splits]",
    description=f"Split-K 8-group wo_a.slice.0..7 M=1..6 (k2={k2}, pre-Hadamard f32 partials)",
  )


def gen_dsv41_wo_a_grouped_sk_k10_t16_f32(
  *,
  o_groups: int = 8,
  group_in: int = 4096,
  group_out: int = 1024,
  k2: int = 10,
) -> KernelSpec:
  """Split-K 8-group `wo_a.slice.0..7` WMMA for `M=7..16` (`grid=[8, 8, k_splits]`, 128-256 WGs!)."""
  assert group_in % 128 == 0 and group_out % 128 == 0
  total_in = o_groups * group_in
  total_out = o_groups * group_out
  n_wg_x = group_out // 128
  n_tiles = group_out // 16
  tile_u32 = 4 * k2
  stride = n_tiles * tile_u32
  n_kb = group_in // 128
  kname = f"dsv41_wo_a_grouped_sk_k{k2}_t16_f32"
  sig, ksz = build_kernarg_signature([
    ("out_part", "ptr_f32", "write"),
    ("inp", "ptr_f16", "read"),
    ("trellis_ptrs", "ptr_u64", "read"),
    ("suh_ptrs", "ptr_u64", "read"),
    ("n_tok_actual", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, prefix="w10", nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_part,
    const half* __restrict__ inp,
    const uint64_t* __restrict__ trellis_ptrs,
    const uint64_t* __restrict__ suh_ptrs,
    int n_tok_actual,
    int k_splits) {{
  SHARED_MEM union {{
    struct {{
      half xrot[16][128];
      half b_lds[8][16][16];
    }} wmma;
    float y_lds[16][128];
  }} smem;

  const int gidx0 = bid_x();
  const int grp   = bid_y();
  const int ks    = bid_z();
  if (n_tok_actual <= 0 || n_tok_actual > 16 || grp >= {o_groups} || ks >= k_splits) return;
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int q      = lane & 3;
  const int c0     = lane >> 2;

  const unsigned int* trellis = (const unsigned int*)wave_uniform_u64(trellis_ptrs[grp]);
  const half* suh_p           = (const half*)wave_uniform_u64(suh_ptrs[grp]);

  const int kb0 = (ks * {n_kb}) / k_splits;
  const int kb1 = ((ks + 1) * {n_kb}) / k_splits;
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const w10_Meta meta = w10_make_meta(lane);
  const unsigned int* tp = trellis + (size_t)(kb0 * 8) * {stride}u + (size_t)n_tile * {tile_u32}u;

  const int row0 = wave * 2;
  const int row1 = row0 + 1;
  const int cw0  = (((lane >> 1) ^ (row0 & 7)) << 3) | ((lane & 1) << 2);
  const int cw1  = (((lane >> 1) ^ (row1 & 7)) << 3) | ((lane & 1) << 2);
  const int v0_ok = (row0 < n_tok_actual);
  const int v1_ok = (row1 < n_tok_actual);
  const half* xr0 = inp + (size_t)row0 * {total_in}u + (size_t)grp * {group_in}u;
  const half* xr1 = inp + (size_t)row1 * {total_in}u + (size_t)grp * {group_in}u;

  const int b_sw_w = (c0 >> 2) & 1;
  const int b_sw_r = (lane16 >> 2) & 1;
  h2_t* b0_lo = (h2_t*)(&smem.wmma.b_lds[wave][c0][b_sw_w * 8]);
  h2_t* b0_hi = (h2_t*)(&smem.wmma.b_lds[wave][c0][(1 ^ b_sw_w) * 8]);
  h2_t* b1_lo = (h2_t*)(&smem.wmma.b_lds[wave][c0 + 8][b_sw_w * 8]);
  h2_t* b1_hi = (h2_t*)(&smem.wmma.b_lds[wave][c0 + 8][(1 ^ b_sw_w) * 8]);

  float8 acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  struct WmmaFragPair {{ uint4 lo; uint4 hi; }};
  #define WOASK_WMMA_STEP(RAW_V, KT) do {{ \\
    h2_t w[4]; \\
    w10_decode_raw((RAW_V), meta, w); \\
    b0_lo[q] = w[0]; b0_hi[q] = w[1]; \\
    b1_lo[q] = w[2]; b1_hi[q] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    WmmaFragPair bf_u, af_u; \\
    bf_u.lo = *((const uint4*)(&smem.wmma.b_lds[wave][lane16][b_sw_r * 8])); \\
    bf_u.hi = *((const uint4*)(&smem.wmma.b_lds[wave][lane16][(1 ^ b_sw_r) * 8])); \\
    const int a_c8 = ((KT) * 2) ^ (lane16 & 7); \\
    af_u.lo = *((const uint4*)(&smem.wmma.xrot[lane16][a_c8 * 8])); \\
    af_u.hi = *((const uint4*)(&smem.wmma.xrot[lane16][(a_c8 ^ 1) * 8])); \\
    acc = WMMA_OP(__builtin_bit_cast(wmma_frag_t, af_u), __builtin_bit_cast(wmma_frag_t, bf_u), acc); \\
  }} while (0)

  #pragma nounroll
  for (int kb = kb0; kb < kb1; kb++) {{
    const int k_off = kb * 128 + lane * 4;
    const half4 sp = *((const half4*)(suh_p + k_off));
    const float s0 = (float)sp.x, s1 = (float)sp.y, s2 = (float)sp.z, s3 = (float)sp.w;
    if (v0_ok) {{
      const half4 xv = *((const half4*)(xr0 + k_off));
      float h0 = (float)xv.x * s0, h1 = (float)xv.y * s1, h2 = (float)xv.z * s2, h3 = (float)xv.w * s3;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.wmma.xrot[row0][cw0]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }} else {{
      *((uint2*)(&smem.wmma.xrot[row0][cw0])) = (uint2){{0u, 0u}};
    }}
    if (v1_ok) {{
      const half4 xv = *((const half4*)(xr1 + k_off));
      float h0 = (float)xv.x * s0, h1 = (float)xv.y * s1, h2 = (float)xv.z * s2, h3 = (float)xv.w * s3;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.wmma.xrot[row1][cw1]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }} else {{
      *((uint2*)(&smem.wmma.xrot[row1][cw1])) = (uint2){{0u, 0u}};
    }}
    WG_BARRIER();
    w10_Raw r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    w10_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOASK_WMMA_STEP(r0, kt);
      r0 = w10_load_raw(tp, meta, lane); tp += {stride}u;
      __builtin_amdgcn_sched_barrier(0);
      WOASK_WMMA_STEP(r1, kt + 1);
    }}
    r1 = w10_load_raw(tp, meta, lane); tp += {stride}u;
    __builtin_amdgcn_sched_barrier(0);
    WOASK_WMMA_STEP(r0, 6);
    __builtin_amdgcn_sched_barrier(0);
    WOASK_WMMA_STEP(r1, 7);
    WG_BARRIER();
  }}
  #undef WOASK_WMMA_STEP

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.y_lds[WMMA_Y_ROW(j, half_w)][wave * 16 + lane16] = acc[j];
  }}
  WG_BARRIER();

  const int off = lane * 4;
  const size_t ks_base = (size_t)ks * (size_t)n_tok_actual * {total_out}u;
  #pragma unroll
  for (int r = 0; r < 2; r++) {{
    const int row = wave * 2 + r;
    if (row < n_tok_actual) {{
      *((float4*)(out_part + ks_base + (size_t)row * {total_out}u + (size_t)grp * {group_out}u + (size_t)(col_base + off))) =
        *((const float4*)(&smem.y_lds[row][off]));
    }}
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_wg_x}, {o_groups}, k_splits]",
    description=f"Split-K 8-group wo_a.slice.0..7 WMMA M=7..16 (k2={k2}, pre-Hadamard f32 partials)",
  )


def gen_wo_a_sk_reduce_had_f16(*, o_groups: int = 8, group_out: int = 1024) -> KernelSpec:
  """Deterministic Split-K reduction + Hadamard H_128 + `* svh` for `wo_a_grouped_sk` (`grid=[64, n_tok, 1]`)."""
  total_out = o_groups * group_out
  n_blks = total_out // 128
  kname = "wo_a_sk_reduce_had_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("part", "ptr_f32", "read"),
    ("svh_ptrs", "ptr_u64", "read"),
    ("n_tok", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ out,
    const float* __restrict__ part,
    const uint64_t* __restrict__ svh_ptrs,
    int n_tok,
    int k_splits) {{
  const int blk  = bid_x();
  const int tok  = bid_y();
  const int lane = tid_x();
  if (blk >= {n_blks} || tok >= n_tok) return;
  const int grp        = blk >> 3;
  const int col_in_grp = ((blk & 7) << 7) + (lane << 2);
  const size_t row_off = (size_t)tok * {total_out}u + (size_t)grp * {group_out}u + (size_t)col_in_grp;
  const size_t stride  = (size_t)n_tok * {total_out}u;

  float4 acc = *((const float4*)(part + row_off));
  for (int ks = 1; ks < k_splits; ks++) {{
    const float4 v = *((const float4*)(part + (size_t)ks * stride + row_off));
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }}
  float h0 = acc.x, h1 = acc.y, h2 = acc.z, h3 = acc.w;
  had_128_wave32(&h0, &h1, &h2, &h3, lane);
  const half* svh_p = (const half*)wave_uniform_u64(svh_ptrs[grp]);
  const half4 sv = *((const half4*)(svh_p + col_in_grp));
  h2_t* dp = (h2_t*)(out + row_off);
  dp[0] = pack_f2_h2(h0 * (float)sv.x, h1 * (float)sv.y);
  dp[1] = pack_f2_h2(h2 * (float)sv.z, h3 * (float)sv.w);
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule=f"[{n_blks}, n_tok, 1]",
    description="Deterministic Split-K reduction + H_128 + svh epilogue for wo_a_grouped_sk",
  )


def gen_exl3_sk_had_k10(n_tok: int) -> KernelSpec:
  """Inline-Hadamard Split-K k2=10 GEMV/WMMA (`grid = [out_features/128, k_splits, 1]`) -> pre-Hadamard `f32[k_splits, M, N]`.
  Eliminates separate `exl3_had128` launch + `x_rot` VRAM traffic + per-split output Hadamard, with 256-elem chunking!"""
  assert n_tok in (1, 3, 6, 8, 16)
  k2 = 10
  tile_u32 = 4 * k2
  kname = f"dsv41_exl3_sk_had_k{k2}_t{n_tok}_f32"
  sig, ksz = build_kernarg_signature([
    ("out_part", "ptr_f32", "write"),
    ("trellis", "ptr_u32", "read"),
    ("x_in", "ptr_f16", "read"),
    ("suh", "ptr_f16", "read"),
    ("out_features", "i32", "scalar"),
    ("in_features", "i32", "scalar"),
    ("n_tok_actual", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  if n_tok == 16:
    src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_part,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_in,
    const half* __restrict__ suh,
    int out_features,
    int in_features,
    int n_tok_actual,
    int k_splits) {{
  SHARED_MEM union {{
    struct {{
      half xrot[16][128];
      half b_lds[8][16][16];
    }} main;
    float y_lds[16][128];
  }} smem;

  const int gidx0  = bid_x();
  const int ks     = bid_y();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int q      = lane & 3;
  const int c0     = lane >> 2;

  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int n_tiles  = out_features >> 4;
  const size_t row_stride_u32 = (size_t)n_tiles * {tile_u32}u;
  const int n_kb     = in_features >> 7;
  const int kb0      = (ks * n_kb) / k_splits;
  const int kb1      = ((ks + 1) * n_kb) / k_splits;
  const exl3_Meta meta = exl3_make_meta(lane);

  const int row0 = wave * 2;
  const int row1 = row0 + 1;
  const int cw0  = (((lane >> 1) ^ (row0 & 7)) << 3) | ((lane & 1) << 2);
  const int cw1  = (((lane >> 1) ^ (row1 & 7)) << 3) | ((lane & 1) << 2);
  const int v0_ok = (row0 < n_tok_actual);
  const int v1_ok = (row1 < n_tok_actual);
  const half* xr0 = x_in + (size_t)row0 * (size_t)in_features;
  const half* xr1 = x_in + (size_t)row1 * (size_t)in_features;

  const int b_sw_w = (c0 >> 2) & 1;
  const int b_sw_r = (lane16 >> 2) & 1;
  h2_t* b0_lo = (h2_t*)(&smem.main.b_lds[wave][c0][b_sw_w * 8]);
  h2_t* b0_hi = (h2_t*)(&smem.main.b_lds[wave][c0][(1 ^ b_sw_w) * 8]);
  h2_t* b1_lo = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][b_sw_w * 8]);
  h2_t* b1_hi = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][(1 ^ b_sw_w) * 8]);

  float8 acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  const unsigned int* tp = trellis + (size_t)(kb0 * 8) * row_stride_u32 + (size_t)n_tile * {tile_u32}u;

  #define SKHAD_WMMA_STEP(RAW_V, KT) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    b0_lo[q] = w[0]; b0_hi[q] = w[1]; \\
    b1_lo[q] = w[2]; b1_hi[q] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    struct {{ uint4 lo, hi; }} bf_u, af_u; \\
    bf_u.lo = *((const uint4*)(&smem.main.b_lds[wave][lane16][b_sw_r * 8])); \\
    bf_u.hi = *((const uint4*)(&smem.main.b_lds[wave][lane16][(1 ^ b_sw_r) * 8])); \\
    const int a_c8 = ((KT) * 2) ^ (lane16 & 7); \\
    af_u.lo = *((const uint4*)(&smem.main.xrot[lane16][a_c8 * 8])); \\
    af_u.hi = *((const uint4*)(&smem.main.xrot[lane16][(a_c8 ^ 1) * 8])); \\
    acc = WMMA_OP(__builtin_bit_cast(wmma_frag_t, af_u), __builtin_bit_cast(wmma_frag_t, bf_u), acc); \\
  }} while (0)

  #pragma nounroll
  for (int kb = kb0; kb < kb1; kb++) {{
    const int k_off = kb * 128 + lane * 4;
    const half4 sp = *((const half4*)(suh + k_off));
    const float s0 = (float)sp.x, s1 = (float)sp.y, s2 = (float)sp.z, s3 = (float)sp.w;
    if (v0_ok) {{
      const half4 xv = *((const half4*)(xr0 + k_off));
      float h0 = (float)xv.x * s0, h1 = (float)xv.y * s1, h2 = (float)xv.z * s2, h3 = (float)xv.w * s3;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.main.xrot[row0][cw0]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }} else {{
      *((uint2*)(&smem.main.xrot[row0][cw0])) = (uint2){{0u, 0u}};
    }}
    if (v1_ok) {{
      const half4 xv = *((const half4*)(xr1 + k_off));
      float h0 = (float)xv.x * s0, h1 = (float)xv.y * s1, h2 = (float)xv.z * s2, h3 = (float)xv.w * s3;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.main.xrot[row1][cw1]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }} else {{
      *((uint2*)(&smem.main.xrot[row1][cw1])) = (uint2){{0u, 0u}};
    }}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      SKHAD_WMMA_STEP(r0, kt);
      r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      SKHAD_WMMA_STEP(r1, kt + 1);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    __builtin_amdgcn_sched_barrier(0);
    SKHAD_WMMA_STEP(r0, 6);
    __builtin_amdgcn_sched_barrier(0);
    SKHAD_WMMA_STEP(r1, 7);
    WG_BARRIER();
  }}
  #undef SKHAD_WMMA_STEP

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.y_lds[WMMA_Y_ROW(j, half_w)][wave * 16 + lane16] = acc[j];
  }}
  WG_BARRIER();

  const int off = lane * 4;
  const size_t ks_base = (size_t)ks * (size_t)n_tok_actual * (size_t)out_features;
  #pragma unroll
  for (int r = 0; r < 2; r++) {{
    const int row = wave * 2 + r;
    if (row < n_tok_actual) {{
      *((float4*)(out_part + ks_base + (size_t)row * (size_t)out_features + (size_t)(col_base + off))) =
        *((const float4*)(&smem.y_lds[row][off]));
    }}
  }}
}}
"""
  else:
    acc_decls = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
    dot_groups = []
    for g0 in range(0, n_tok, 3):
      g1 = min(n_tok, g0 + 3)
      dot_groups.append(" ".join(
        f"{{ const h2_t* xp = (const h2_t*)(&smem.x_lds[{t}][k_loc]); "
        f"h2_t x0 = xp[q], x1 = xp[q + 4]; "
        f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
        f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
        for t in range(g0, g1)
      ))
    dot_lines = " __builtin_amdgcn_sched_barrier(0); ".join(dot_groups)
    red_lines = "\n  ".join(
      f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
      f"if (q == 0) {{ smem.lds_y[{t}][wave * 16 + c0] = s0; smem.lds_y[{t}][wave * 16 + c0 + 8] = s1; }} }}"
      for t in range(n_tok)
    )
    if n_tok <= 3:
      load_256 = f"""if (wave < 2 * {n_tok}) {{
      const int lt = wave >> 1;
      const int lh = wave & 1;
      if (lt < n_tok_actual) {{
        const int k_off = (kb + lh) * 128 + lane * 4;
        const half4 xv = *((const half4*)(x_in + (size_t)lt * (size_t)in_features + (size_t)k_off));
        const half4 sp = *((const half4*)(suh + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.x_lds[lt][lh * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
    }}"""
    else:
      load_256 = f"""if (wave < n_tok_actual) {{
      const half* xw = x_in + (size_t)wave * (size_t)in_features;
      #pragma unroll
      for (int lh = 0; lh < 2; lh++) {{
        const int k_off = (kb + lh) * 128 + lane * 4;
        const half4 xv = *((const half4*)(xw + k_off));
        const half4 sp = *((const half4*)(suh + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.x_lds[wave][lh * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
    }}"""
    src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_part,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_in,
    const half* __restrict__ suh,
    int out_features,
    int in_features,
    int n_tok_actual,
    int k_splits) {{
  SHARED_MEM union {{
    half  x_lds[{n_tok}][256];
    float lds_y[{n_tok}][128];
  }} smem;

  const int gidx0    = bid_x();
  const int ks       = bid_y();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int n_tiles  = out_features >> 4;
  const size_t row_stride_u32 = (size_t)n_tiles * {tile_u32}u;
  const int n_kb     = in_features >> 7;
  const int kb0      = (ks * n_kb) / k_splits;
  const int kb1      = ((ks + 1) * n_kb) / k_splits;
  const int kb_pair  = kb0 + (((kb1 - kb0) >> 1) << 1);
  const int q        = lane & 3;
  const int c0       = lane >> 2;
  const exl3_Meta meta = exl3_make_meta(lane);

  const unsigned int* tp = trellis + (size_t)(kb0 * 8) * row_stride_u32 + (size_t)n_tile * {tile_u32}u;
  {acc_decls}

  #define STEP_SK_HAD(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    __builtin_amdgcn_sched_barrier(0); \\
    int k_loc = (K_LOC); \\
    {dot_lines} \\
  }} while (0)

  #pragma nounroll
  for (int kb = kb0; kb < kb_pair; kb += 2) {{
    {load_256}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 14; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SK_HAD(r0, kt * 16);
      r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SK_HAD(r1, (kt + 1) * 16);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    __builtin_amdgcn_sched_barrier(0);
    STEP_SK_HAD(r0, 224);
    __builtin_amdgcn_sched_barrier(0);
    STEP_SK_HAD(r1, 240);
    WG_BARRIER();
  }}

  if (kb_pair < kb1) {{
    if (wave < n_tok_actual) {{
      const int k_off = kb_pair * 128 + lane * 4;
      const half4 xv = *((const half4*)(x_in + (size_t)wave * (size_t)in_features + (size_t)k_off));
      const half4 sp = *((const half4*)(suh + k_off));
      float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
      float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.x_lds[wave][lane * 4]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SK_HAD(r0, kt * 16);
      r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SK_HAD(r1, (kt + 1) * 16);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    __builtin_amdgcn_sched_barrier(0);
    STEP_SK_HAD(r0, 96);
    __builtin_amdgcn_sched_barrier(0);
    STEP_SK_HAD(r1, 112);
    WG_BARRIER();
  }}
  #undef STEP_SK_HAD

  {red_lines}
  WG_BARRIER();

  if (wave < n_tok_actual) {{
    const int off = lane * 4;
    const size_t ks_base = (size_t)ks * (size_t)n_tok_actual * (size_t)out_features;
    *((float4*)(out_part + ks_base + (size_t)wave * (size_t)out_features + (size_t)(col_base + off))) =
      *((const float4*)(&smem.lds_y[wave][off]));
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[out_features / 128, k_splits, 1]",
    description=f"Inline-Hadamard Split-K k2=10 GEMV/WMMA (T={n_tok}, 256-chunk, pre-Hadamard f32 partials)",
  )


def gen_sk_reduce_had_f16() -> KernelSpec:
  """Deterministic Split-K reduction + Hadamard H_128 + `* svh` -> `out[M, N]` f16 (consumer of `dsv41_exl3_sk_had_k10`)."""
  kname = "sk_reduce_had_f16"
  sig, ksz = build_kernarg_signature([
    ("out", "ptr_f16", "write"),
    ("part", "ptr_f32", "read"),
    ("svh", "ptr_f16", "read"),
    ("n_tok", "i32", "scalar"),
    ("out_features", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ out,
    const float* __restrict__ part,
    const half* __restrict__ svh,
    int n_tok,
    int out_features,
    int k_splits) {{
  const int lane    = tid_x();
  const int col_off = bid_x() * 128 + lane * 4;
  const int tok     = bid_y();
  if (col_off >= out_features || tok >= n_tok) return;
  const size_t stride  = (size_t)n_tok * (size_t)out_features;
  const size_t row_off = (size_t)tok * (size_t)out_features + (size_t)col_off;
  float4 acc = *((const float4*)(part + row_off));
  for (int ks = 1; ks < k_splits; ks++) {{
    const float4 v = *((const float4*)(part + (size_t)ks * stride + row_off));
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }}
  float h0 = acc.x, h1 = acc.y, h2 = acc.z, h3 = acc.w;
  had_128_wave32(&h0, &h1, &h2, &h3, lane);
  const half4 sv = *((const half4*)(svh + col_off));
  h2_t* dst = (h2_t*)(out + row_off);
  dst[0] = pack_f2_h2(h0 * (float)sv.x, h1 * (float)sv.y);
  dst[1] = pack_f2_h2(h2 * (float)sv.z, h3 * (float)sv.w);
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[out_features / 128, n_tok, 1]",
    description="Deterministic Split-K f32 -> H_128 * svh -> f16 reduction",
  )


def gen_shared_p1_sk_k10(n_tok: int) -> KernelSpec:
  """1-launch fused `shared.w1 + shared.w3` inline-Hadamard Split-K (`grid = [inter/128, 2, k_splits]`, 108 WGs @ ks=3 = 96.4% CU fill!)."""
  assert n_tok in (1, 3, 6, 8, 16)
  k2 = 10
  tile_u32 = 4 * k2
  kname = f"dsv41_shared_p1_sk_k{k2}_t{n_tok}_f32"
  sig, ksz = build_kernarg_signature([
    ("out_part", "ptr_f32", "write"),
    ("w1_trellis", "ptr_u32", "read"),
    ("w1_suh", "ptr_f16", "read"),
    ("w3_trellis", "ptr_u32", "read"),
    ("w3_suh", "ptr_f16", "read"),
    ("x_in", "ptr_f16", "read"),
    ("inter_dim", "i32", "scalar"),
    ("in_features", "i32", "scalar"),
    ("n_tok_actual", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
  ])
  # Reuse identical compute body as gen_exl3_sk_had_k10, just selecting branch (bid_y()==0 -> w1, bid_y()==1 -> w3)
  # and writing to out_part[(br * k_splits + ks) * n_tok_actual * inter_dim + ...]!
  if n_tok == 16:
    src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_part,
    const unsigned int* __restrict__ w1_trellis,
    const half* __restrict__ w1_suh,
    const unsigned int* __restrict__ w3_trellis,
    const half* __restrict__ w3_suh,
    const half* __restrict__ x_in,
    int inter_dim,
    int in_features,
    int n_tok_actual,
    int k_splits) {{
  SHARED_MEM union {{
    struct {{
      half xrot[16][128];
      half b_lds[8][16][16];
    }} main;
    float y_lds[16][128];
  }} smem;

  const int gidx0  = bid_x();
  const int br     = bid_y();
  const int ks     = bid_z();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int q      = lane & 3;
  const int c0     = lane >> 2;

  const unsigned int* trellis = (br == 0) ? w1_trellis : w3_trellis;
  const half* suh             = (br == 0) ? w1_suh     : w3_suh;
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int n_tiles  = inter_dim >> 4;
  const size_t row_stride_u32 = (size_t)n_tiles * {tile_u32}u;
  const int n_kb     = in_features >> 7;
  const int kb0      = (ks * n_kb) / k_splits;
  const int kb1      = ((ks + 1) * n_kb) / k_splits;
  const exl3_Meta meta = exl3_make_meta(lane);

  const int row0 = wave * 2;
  const int row1 = row0 + 1;
  const int cw0  = (((lane >> 1) ^ (row0 & 7)) << 3) | ((lane & 1) << 2);
  const int cw1  = (((lane >> 1) ^ (row1 & 7)) << 3) | ((lane & 1) << 2);
  const int v0_ok = (row0 < n_tok_actual);
  const int v1_ok = (row1 < n_tok_actual);
  const half* xr0 = x_in + (size_t)row0 * (size_t)in_features;
  const half* xr1 = x_in + (size_t)row1 * (size_t)in_features;

  const int b_sw_w = (c0 >> 2) & 1;
  const int b_sw_r = (lane16 >> 2) & 1;
  h2_t* b0_lo = (h2_t*)(&smem.main.b_lds[wave][c0][b_sw_w * 8]);
  h2_t* b0_hi = (h2_t*)(&smem.main.b_lds[wave][c0][(1 ^ b_sw_w) * 8]);
  h2_t* b1_lo = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][b_sw_w * 8]);
  h2_t* b1_hi = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][(1 ^ b_sw_w) * 8]);

  float8 acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  const unsigned int* tp = trellis + (size_t)(kb0 * 8) * row_stride_u32 + (size_t)n_tile * {tile_u32}u;

  #define SHP1_WMMA_STEP(RAW_V, KT) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    b0_lo[q] = w[0]; b0_hi[q] = w[1]; \\
    b1_lo[q] = w[2]; b1_hi[q] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    struct {{ uint4 lo, hi; }} bf_u, af_u; \\
    bf_u.lo = *((const uint4*)(&smem.main.b_lds[wave][lane16][b_sw_r * 8])); \\
    bf_u.hi = *((const uint4*)(&smem.main.b_lds[wave][lane16][(1 ^ b_sw_r) * 8])); \\
    const int a_c8 = ((KT) * 2) ^ (lane16 & 7); \\
    af_u.lo = *((const uint4*)(&smem.main.xrot[lane16][a_c8 * 8])); \\
    af_u.hi = *((const uint4*)(&smem.main.xrot[lane16][(a_c8 ^ 1) * 8])); \\
    acc = WMMA_OP(__builtin_bit_cast(wmma_frag_t, af_u), __builtin_bit_cast(wmma_frag_t, bf_u), acc); \\
  }} while (0)

  #pragma nounroll
  for (int kb = kb0; kb < kb1; kb++) {{
    const int k_off = kb * 128 + lane * 4;
    const half4 sp = *((const half4*)(suh + k_off));
    const float s0 = (float)sp.x, s1 = (float)sp.y, s2 = (float)sp.z, s3 = (float)sp.w;
    if (v0_ok) {{
      const half4 xv = *((const half4*)(xr0 + k_off));
      float h0 = (float)xv.x * s0, h1 = (float)xv.y * s1, h2 = (float)xv.z * s2, h3 = (float)xv.w * s3;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.main.xrot[row0][cw0]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }} else {{
      *((uint2*)(&smem.main.xrot[row0][cw0])) = (uint2){{0u, 0u}};
    }}
    if (v1_ok) {{
      const half4 xv = *((const half4*)(xr1 + k_off));
      float h0 = (float)xv.x * s0, h1 = (float)xv.y * s1, h2 = (float)xv.z * s2, h3 = (float)xv.w * s3;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.main.xrot[row1][cw1]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }} else {{
      *((uint2*)(&smem.main.xrot[row1][cw1])) = (uint2){{0u, 0u}};
    }}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      SHP1_WMMA_STEP(r0, kt);
      r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      SHP1_WMMA_STEP(r1, kt + 1);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    __builtin_amdgcn_sched_barrier(0);
    SHP1_WMMA_STEP(r0, 6);
    __builtin_amdgcn_sched_barrier(0);
    SHP1_WMMA_STEP(r1, 7);
    WG_BARRIER();
  }}
  #undef SHP1_WMMA_STEP

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.y_lds[WMMA_Y_ROW(j, half_w)][wave * 16 + lane16] = acc[j];
  }}
  WG_BARRIER();

  const int off = lane * 4;
  const size_t ks_base = (size_t)(br * k_splits + ks) * (size_t)n_tok_actual * (size_t)inter_dim;
  #pragma unroll
  for (int r = 0; r < 2; r++) {{
    const int row = wave * 2 + r;
    if (row < n_tok_actual) {{
      *((float4*)(out_part + ks_base + (size_t)row * (size_t)inter_dim + (size_t)(col_base + off))) =
        *((const float4*)(&smem.y_lds[row][off]));
    }}
  }}
}}
"""
  else:
    acc_decls = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
    dot_groups = []
    for g0 in range(0, n_tok, 3):
      g1 = min(n_tok, g0 + 3)
      dot_groups.append(" ".join(
        f"{{ const h2_t* xp = (const h2_t*)(&smem.x_lds[{t}][k_loc]); "
        f"h2_t x0 = xp[q], x1 = xp[q + 4]; "
        f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
        f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
        for t in range(g0, g1)
      ))
    dot_lines = " __builtin_amdgcn_sched_barrier(0); ".join(dot_groups)
    red_lines = "\n  ".join(
      f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
      f"if (q == 0) {{ smem.lds_y[{t}][wave * 16 + c0] = s0; smem.lds_y[{t}][wave * 16 + c0 + 8] = s1; }} }}"
      for t in range(n_tok)
    )
    if n_tok <= 3:
      load_256 = f"""if (wave < 2 * {n_tok}) {{
      const int lt = wave >> 1;
      const int lh = wave & 1;
      if (lt < n_tok_actual) {{
        const int k_off = (kb + lh) * 128 + lane * 4;
        const half4 xv = *((const half4*)(x_in + (size_t)lt * (size_t)in_features + (size_t)k_off));
        const half4 sp = *((const half4*)(suh + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.x_lds[lt][lh * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
    }}"""
    else:
      load_256 = f"""if (wave < n_tok_actual) {{
      const half* xw = x_in + (size_t)wave * (size_t)in_features;
      #pragma unroll
      for (int lh = 0; lh < 2; lh++) {{
        const int k_off = (kb + lh) * 128 + lane * 4;
        const half4 xv = *((const half4*)(xw + k_off));
        const half4 sp = *((const half4*)(suh + k_off));
        float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
        float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.x_lds[wave][lh * 128 + lane * 4]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
    }}"""
    src = _PREAMBLE_EXL3 + K._gen_exl3_dq_helper(k2, nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_part,
    const unsigned int* __restrict__ w1_trellis,
    const half* __restrict__ w1_suh,
    const unsigned int* __restrict__ w3_trellis,
    const half* __restrict__ w3_suh,
    const half* __restrict__ x_in,
    int inter_dim,
    int in_features,
    int n_tok_actual,
    int k_splits) {{
  SHARED_MEM union {{
    half  x_lds[{n_tok}][256];
    float lds_y[{n_tok}][128];
  }} smem;

  const int gidx0    = bid_x();
  const int br       = bid_y();
  const int ks       = bid_z();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const unsigned int* trellis = (br == 0) ? w1_trellis : w3_trellis;
  const half* suh             = (br == 0) ? w1_suh     : w3_suh;
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int n_tiles  = inter_dim >> 4;
  const size_t row_stride_u32 = (size_t)n_tiles * {tile_u32}u;
  const int n_kb     = in_features >> 7;
  const int kb0      = (ks * n_kb) / k_splits;
  const int kb1      = ((ks + 1) * n_kb) / k_splits;
  const int kb_pair  = kb0 + (((kb1 - kb0) >> 1) << 1);
  const int q        = lane & 3;
  const int c0       = lane >> 2;
  const exl3_Meta meta = exl3_make_meta(lane);

  const unsigned int* tp = trellis + (size_t)(kb0 * 8) * row_stride_u32 + (size_t)n_tile * {tile_u32}u;
  {acc_decls}

  #define STEP_SHP1(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    __builtin_amdgcn_sched_barrier(0); \\
    int k_loc = (K_LOC); \\
    {dot_lines} \\
  }} while (0)

  #pragma nounroll
  for (int kb = kb0; kb < kb_pair; kb += 2) {{
    {load_256}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 14; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SHP1(r0, kt * 16);
      r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SHP1(r1, (kt + 1) * 16);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    __builtin_amdgcn_sched_barrier(0);
    STEP_SHP1(r0, 224);
    __builtin_amdgcn_sched_barrier(0);
    STEP_SHP1(r1, 240);
    WG_BARRIER();
  }}

  if (kb_pair < kb1) {{
    if (wave < n_tok_actual) {{
      const int k_off = kb_pair * 128 + lane * 4;
      const half4 xv = *((const half4*)(x_in + (size_t)wave * (size_t)in_features + (size_t)k_off));
      const half4 sp = *((const half4*)(suh + k_off));
      float h0 = (float)xv.x * (float)sp.x, h1 = (float)xv.y * (float)sp.y;
      float h2 = (float)xv.z * (float)sp.z, h3 = (float)xv.w * (float)sp.w;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.x_lds[wave][lane * 4]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SHP1(r0, kt * 16);
      r0 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
      __builtin_amdgcn_sched_barrier(0);
      STEP_SHP1(r1, (kt + 1) * 16);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += row_stride_u32;
    __builtin_amdgcn_sched_barrier(0);
    STEP_SHP1(r0, 96);
    __builtin_amdgcn_sched_barrier(0);
    STEP_SHP1(r1, 112);
    WG_BARRIER();
  }}
  #undef STEP_SHP1

  {red_lines}
  WG_BARRIER();

  if (wave < n_tok_actual) {{
    const int off = lane * 4;
    const size_t ks_base = (size_t)(br * k_splits + ks) * (size_t)n_tok_actual * (size_t)inter_dim;
    *((float4*)(out_part + ks_base + (size_t)wave * (size_t)inter_dim + (size_t)(col_base + off))) =
      *((const float4*)(&smem.lds_y[wave][off]));
  }}
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 8, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[inter_dim / 128, 2, k_splits]",
    description=f"1-launch fused shared w1+w3 inline-Hadamard Split-K (T={n_tok}, 256-chunk)",
  )


def gen_shared_p1_reduce_had_swiglu_f16() -> KernelSpec:
  """Fused Split-K reduction + H_128 * svh + clamped SwiGLU for `shared_p1_sk` (`grid=[inter_dim/128, n_tok, 1]`)."""
  kname = "shared_p1_reduce_had_swiglu_f16"
  sig, ksz = build_kernarg_signature([
    ("mid_out", "ptr_f16", "write"),
    ("part", "ptr_f32", "read"),
    ("w1_svh", "ptr_f16", "read"),
    ("w3_svh", "ptr_f16", "read"),
    ("n_tok", "i32", "scalar"),
    ("inter_dim", "i32", "scalar"),
    ("k_splits", "i32", "scalar"),
    ("limit", "f32", "scalar"),
  ])
  src = _PREAMBLE_EXL3 + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ mid_out,
    const float* __restrict__ part,
    const half* __restrict__ w1_svh,
    const half* __restrict__ w3_svh,
    int n_tok,
    int inter_dim,
    int k_splits,
    float limit) {{
  const int lane    = tid_x();
  const int col_off = bid_x() * 128 + lane * 4;
  const int tok     = bid_y();
  if (col_off >= inter_dim || tok >= n_tok) return;
  const size_t stride  = (size_t)n_tok * (size_t)inter_dim;
  const size_t row_off = (size_t)tok * (size_t)inter_dim + (size_t)col_off;

  float4 ga = *((const float4*)(part + row_off));
  for (int ks = 1; ks < k_splits; ks++) {{
    const float4 v = *((const float4*)(part + (size_t)ks * stride + row_off));
    ga.x += v.x; ga.y += v.y; ga.z += v.z; ga.w += v.w;
  }}
  float g0 = ga.x, g1 = ga.y, g2 = ga.z, g3 = ga.w;
  had_128_wave32(&g0, &g1, &g2, &g3, lane);
  const half4 sv1 = *((const half4*)(w1_svh + col_off));
  g0 *= (float)sv1.x; g1 *= (float)sv1.y; g2 *= (float)sv1.z; g3 *= (float)sv1.w;

  const size_t u_base = (size_t)k_splits * stride + row_off;
  float4 ua = *((const float4*)(part + u_base));
  for (int ks = 1; ks < k_splits; ks++) {{
    const float4 v = *((const float4*)(part + u_base + (size_t)ks * stride));
    ua.x += v.x; ua.y += v.y; ua.z += v.z; ua.w += v.w;
  }}
  float u0 = ua.x, u1 = ua.y, u2 = ua.z, u3 = ua.w;
  had_128_wave32(&u0, &u1, &u2, &u3, lane);
  const half4 sv3 = *((const half4*)(w3_svh + col_off));
  u0 *= (float)sv3.x; u1 *= (float)sv3.y; u2 *= (float)sv3.z; u3 *= (float)sv3.w;

  if (limit > 0.0f) {{
    if (u0 > limit) u0 = limit; else if (u0 < -limit) u0 = -limit;
    if (u1 > limit) u1 = limit; else if (u1 < -limit) u1 = -limit;
    if (u2 > limit) u2 = limit; else if (u2 < -limit) u2 = -limit;
    if (u3 > limit) u3 = limit; else if (u3 < -limit) u3 = -limit;
    if (g0 > limit) g0 = limit;
    if (g1 > limit) g1 = limit;
    if (g2 > limit) g2 = limit;
    if (g3 > limit) g3 = limit;
  }}
  h2_t* dst = (h2_t*)(mid_out + row_off);
  dst[0] = pack_f2_h2(g0 * exact_sigmoid(g0) * u0, g1 * exact_sigmoid(g1) * u1);
  dst[1] = pack_f2_h2(g2 * exact_sigmoid(g2) * u2, g3 * exact_sigmoid(g3) * u3);
}}
"""
  return KernelSpec(
    name=kname,
    src=src,
    block_dim=(32, 1, 1),
    kernarg_signature=sig,
    kernarg_size=ksz,
    grid_rule="[inter_dim / 128, n_tok, 1]",
    description="Fused Split-K reduction + H_128 * svh + clamped SwiGLU for shared_p1_sk",
  )


# =============================================================================
# Kernel Catalog Builders for `build_dsv41_aot.py`
# =============================================================================
def collect_gfx1102_kernels() -> list[KernelSpec]:
  """Complete zero-TinyGrad kernel catalog for `AMD:0` (`gfx1102`, RX 7600S 8 GiB VRAM)."""
  specs: list[KernelSpec] = [
    # Norms
    gen_rms_norm_f16(weight_fp32=False),
    gen_rms_norm_f16(weight_fp32=True),
    # Hyper-Connections (mHC)
    gen_hc_init_f16(),
    gen_hc_mixes_proj(),
    gen_hc_mixes_proj_sk(),
    gen_hc_split_sinkhorn_dyn(),
    gen_hc_split_sinkhorn_sk(),
    gen_hc_pre_f16(),
    gen_hc_post_f16(),
    gen_hc_pre_rms_norm_f16(),
    gen_moe_merge_hc_post_f16(),
    gen_hc_mean_tap_f16(),
    # Engram
    gen_engram_gate_add_f16(),
    # CSA2 Attention, RoPE, Ring, Compressor, Indexer
    gen_rope_tail_f16(),
    gen_kv_ring_scatter_f16(),
    gen_compressor_r2_pool_f16(),
    gen_indexer_weights_scale_f16(),
    gen_csa2_indexer_score_dyn_f16(),
    gen_csa2_indexer_score_wmma_f16(),
    gen_indexer_mask_candidate_topk(),
    gen_csa2_sparse_attn_dyn(split_c_mode=False),
    gen_csa2_sparse_attn_dyn(split_c_mode=True),
    gen_csa2_sparse_attn_wmma(split_c_mode=False),
    gen_csa2_sparse_attn_wmma(split_c_mode=True),
    gen_csa2_sparse_attn_combine_dyn_f16(),
    # MoE Router + Native Dense GEMV
    gen_moe_gate_gemv_scores(),
    gen_moe_gate_topk(),
    gen_moe_gate_sqrtsoftplus(),
    gen_gemv_f16(weight_fp32=False),
    gen_gemv_f16(weight_fp32=True),
    # Elementwise / SwiGLU / Argmax / DSpark Heads
    gen_vec_add("f16"),
    gen_vec_add("f32"),
    gen_vec_add("f32_to_f16"),
    gen_vec_add("f32_f16_to_f16"),
    gen_swiglu_clamp_f16(),
    gen_transpose_tgd_f16(),
    gen_concat_2d_i32(),
    gen_argmax_f32_p1(),
    gen_argmax_reduce_f32(),
    gen_dspark_markov_gemv_p1(),
    gen_dspark_conf_dot(),
    # Zero-copy pack_dsv41.py Routed MoE (single-slot + grouped multi-token)
    gen_dsv41_packed_moe_p1(nt=False),
    gen_dsv41_packed_moe_p2(nt=False),
    gen_dsv41_packed_moe_p1(nt=True),
    gen_dsv41_packed_moe_p2(nt=True),
    gen_dsv41_packed_moe_p1_par(nt=False),
    gen_dsv41_packed_moe_p2_swiglu(nt=False),
    gen_dsv41_packed_moe_reduce(),
    gen_dsv41_packed_moe_grp_p1(nt=False),
    gen_dsv41_packed_moe_grp_p2(nt=False),
    gen_dsv41_packed_moe_grp_p1(nt=True),
    gen_dsv41_packed_moe_grp_p2(nt=True),
    gen_dsv41_packed_moe_grp6_p1(nt=False),
    gen_dsv41_packed_moe_grp6_p2(nt=False),
    gen_dsv41_packed_moe_grp6_p1(nt=True),
    gen_dsv41_packed_moe_grp6_p2(nt=True),
    gen_dsv41_packed_moe_grp_reduce(),
    # EXL3 Hadamard pre-pass
    gen_exl3_had128_suh_dyn(in_fp16=True),
    gen_exl3_had128_suh_dyn(in_fp16=False),
    # Fused 1-launch 8-group wo_a.slice.0..7 (eliminates 2x transpose_tgd + 8x had128 + 8x gemv!)
    gen_dsv41_wo_a_grouped_k10_f16(),
    gen_dsv41_wo_a_grouped_k10_t6_f16(),
    gen_dsv41_wo_a_grouped_sk_k10_dyn(1),
    gen_dsv41_wo_a_grouped_sk_k10_dyn(3),
    gen_dsv41_wo_a_grouped_sk_k10_dyn(8),
    gen_dsv41_wo_a_grouped_sk_k10_t6_f32(),
    gen_dsv41_wo_a_grouped_sk_k10_t16_f32(),
    gen_wo_a_sk_reduce_had_f16(),
    # Split-K k2=10 dense GEMV/WMMA + deterministic reduction (eliminates 28-CU wave-tail cliffs on wo_b/shared/wq_a!)
    gen_exl3_gemv_mul1_dyn(10, 3, out_fp16=True),
    gen_exl3_gemv_mul1_dyn(10, 8, out_fp16=True),
    gen_exl3_gemv_mul1_sk_k10(3),
    gen_exl3_gemv_mul1_sk_k10(6),
    gen_exl3_gemv_mul1_sk_k10(16),
    gen_sk_reduce_f16(),
    # Inline-Hadamard Split-K k2=10 linear + 1-launch fused shared w1+w3+swiglu
    gen_exl3_sk_had_k10(1),
    gen_exl3_sk_had_k10(3),
    gen_exl3_sk_had_k10(6),
    gen_exl3_sk_had_k10(8),
    gen_exl3_sk_had_k10(16),
    gen_sk_reduce_had_f16(),
    gen_shared_p1_sk_k10(1),
    gen_shared_p1_sk_k10(3),
    gen_shared_p1_sk_k10(6),
    gen_shared_p1_sk_k10(8),
    gen_shared_p1_sk_k10(16),
    gen_shared_p1_reduce_had_swiglu_f16(),
  ]

  # EXL3 mul1 runtime-shaped dense GEMV / WMMA kernels:
  #   - T=1 (backbone decode) & T=16 (WMMA generic T=1..16 prefill): ALL 11 supported k2
  #   - T=5 (DSpark draft) & T=6 (DSpark verify): dense/shared k2 in {4,5,6,7,8,10,12,14,16}
  #   - FP32 output (lm_head): k2 in {6,8,10,12,14,16} for T in {1, 5, 6, 16}
  dense_k2 = (4, 5, 6, 7, 8, 10, 12, 14, 16)
  head_k2 = (6, 8, 10, 12, 14, 16)
  for k2 in K.SUPPORTED_K2:
    specs.append(gen_exl3_gemv_mul1_dyn(k2, 1, out_fp16=True))
    specs.append(gen_exl3_gemv_mul1_dyn(k2, 16, out_fp16=True))
  for k2 in dense_k2:
    specs.append(gen_exl3_gemv_mul1_dyn(k2, 5, out_fp16=True))
    specs.append(gen_exl3_gemv_mul1_dyn(k2, 6, out_fp16=True))
  for k2 in head_k2:
    for t in (1, 5, 6, 16):
      specs.append(gen_exl3_gemv_mul1_dyn(k2, t, out_fp16=False))

  return specs


def collect_gfx1103_kernels() -> list[KernelSpec]:
  """Tier-1 RAM MoE + merge kernel catalog for `AMD:1` (`gfx1103`, Radeon 780M iGPU)."""
  return [
    gen_dsv41_packed_moe_p1(nt=False),
    gen_dsv41_packed_moe_p2(nt=False),
    gen_dsv41_packed_moe_p1(nt=True),
    gen_dsv41_packed_moe_p2(nt=True),
    gen_dsv41_packed_moe_p1_par(nt=False),
    gen_dsv41_packed_moe_p2_swiglu(nt=False),
    gen_dsv41_packed_moe_reduce(),
    gen_dsv41_packed_moe_grp_p1(nt=False),
    gen_dsv41_packed_moe_grp_p2(nt=False),
    gen_dsv41_packed_moe_grp_p1(nt=True),
    gen_dsv41_packed_moe_grp_p2(nt=True),
    gen_dsv41_packed_moe_grp6_p1(nt=False),
    gen_dsv41_packed_moe_grp6_p2(nt=False),
    gen_dsv41_packed_moe_grp6_p1(nt=True),
    gen_dsv41_packed_moe_grp6_p2(nt=True),
    gen_dsv41_packed_moe_grp_reduce(),
    gen_vec_add("f16"),
    gen_vec_add("f32"),
    gen_vec_add("f32_to_f16"),
    gen_vec_add("f32_f16_to_f16"),
  ]
