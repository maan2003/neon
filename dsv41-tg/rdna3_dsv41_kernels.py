"""Standalone RDNA3 (gfx1102 RX 7600M XT + gfx1103 Radeon 780M) & RDNA4 (gfx1201) Custom HIP Kernels
and NumPy Reference Implementations for DeepSeek-V4.1-Flash-1214 (EXL3 `mul1` codebook).

Targets `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`:
  - Adaptive EXL3 `mul1` trellis quantization across ALL integer & half-integer bitwidths:
      `k2 = int(round(2 * K)) in {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}`
      (`K in {1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0}`)
    - Routed MoE experts: adaptive `K in {1.0, 1.5, 2.0, 2.5}` (`k2 in {2, 3, 4, 5}`)
    - Dense / shared / MTP projections: `K in {3, 4, 5, 6, 7, 8}` (`k2 in {6, 8, 10, 12, 14, 16}`)
  - Headerless, zero-dependency Wave32 HIP C++ (native AMDGPU LLVM builtins only: no `#include`,
    no external `ockl`/`ocml` symbols -> compiles cleanly in both TinyGrad/comgr and standalone
    unwrapped `clang++ -nogpuinc -nogpulib` with 0 scratch spills across gfx1102, gfx1103, gfx1201,
    and drops straight into a future Rust AOT runtime).

Kernel families:
  1. Dense EXL3 `mul1` GEMV / small-batch GEMM (`T=1..16`, `k2 in {2,3,4,5,6,7,8,10,12,14,16}`):
       - `exl3_had128_suh`           : Wave32 pre-pass `x_rot = H_128(x * suh)` -> fp16 (+ optional zero)
       - `exl3_gemv_mul1_k{k2}`      : Wave32 `fdot2` (`T=1..8`) & 16x16x16 `WMMA` (`T=9..16`) with
                                       1-load/lane `ds_bpermute` trellis decode, ping-pong prefetch,
                                       fused `H_128 * svh` epilogue, optional Split-K.
  2. Fused DSV4.1 SwiGLU MoE Expert (`dim=5120`, `inter=2304`, `swiglu_limit=10.0`, mixed `k2`):
       - `dsv41_moe_w1w3_swiglu`     : fused `w1` (`k2_w1`) + `w3` (`k2_w3`) -> `up = clamp(up, -10, 10)`,
                                       `gate = min(gate, 10)`, `silu(gate) * up * weight` -> fp16 `mid`.
       - `dsv41_moe_w2`              : `mid -> out` (`k2_w2`), fused `suh + H_128` in LDS + `H_128 * svh`.
       - `dsv41_routed_moe_mixed_*`  : multi-expert routed batch where each active expert slot independently
                                       selects `(k2_w1, k2_w3, k2_w2) in {2, 3, 4, 5}^3`, ZERO global atomics.
  3. Hyper-Connections Sinkhorn (`hc_mult=4`, `iters=20`, `eps=1e-6`):
       - `hc_split_sinkhorn`         : exact 20-iter Sinkhorn-Knopp on 4x4 matrices matching `ref/inference/kernel.py`.
  4. CSA2 Sparse Attention with `attn_sink`:
       - `csa2_sparse_attn`          : `H=64`, `Hkv=1`, `D=512`, `topk <= 640`, `-1` masked out,
                                       `softmax_scale = 512**-0.5`, learnable `attn_sink[64]` (Split-K or fused C=1).
  5. CSA2 Lightning Indexer Score:
       - `csa2_indexer_score`        : `H_idx=32`, `D_idx=128`, `sum_h(relu(q_h . k_t) * w_h)` with signed `w_h`.

CLI offline verification:
  python3 rdna3_dsv41_kernels.py --compile-audit
"""
from __future__ import annotations

import argparse
from dataclasses import replace as _dc_replace
import functools
import glob
import math
import os
import re
import struct
import subprocess
import tempfile
from typing import Any

try:
  import numpy as np
  _HAS_NUMPY = True
except Exception:  # pragma: no cover
  np = None  # type: ignore[assignment]
  _HAS_NUMPY = False

try:
  from tinygrad import Device, Tensor, dtypes
  from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp
  _HAS_TINYGRAD = True
except Exception:  # pragma: no cover
  Device = Tensor = dtypes = KernelInfo = Ops = ProgramInfo = UOp = None  # type: ignore[assignment]
  _HAS_TINYGRAD = False


# =============================================================================
# Architecture & EXL3 Constants (DeepSeek-V4.1-Flash-1214 / spark_config.json)
# =============================================================================
SUPPORTED_K2: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
ROUTED_MOE_K2: tuple[int, ...] = (2, 3, 4, 5)
SUPPORTED_K: tuple[float, ...] = tuple(k2 / 2.0 for k2 in SUPPORTED_K2)

DSV41_DIM = 5120
DSV41_MOE_INTER_DIM = 2304
DSV41_N_ROUTED_EXPERTS = 384
DSV41_N_ACTIVATED_EXPERTS = 6
DSV41_SWIGLU_LIMIT = 10.0
DSV41_ROUTE_SCALE = 1.5
DSV41_HC_MULT = 4
DSV41_HC_SINKHORN_ITERS = 20
DSV41_HC_EPS = 1e-6
DSV41_N_HEADS = 64
DSV41_HEAD_DIM = 512
DSV41_ROPE_HEAD_DIM = 64
DSV41_WINDOW_SIZE = 128
DSV41_INDEX_TOPK = 512
DSV41_MAX_SPARSE_TOPK = DSV41_WINDOW_SIZE + DSV41_INDEX_TOPK  # 640
DSV41_INDEX_N_HEADS = 32
DSV41_INDEX_HEAD_DIM = 128

MUL1_CONST = 0x83DCD12D
MUL1_K_INV_U16 = 0x1EEE   # fp16(0.00676727294921875) ~= 1 / 147.77
MUL1_K_BIAS_U16 = 0xC931  # fp16(-10.3828125)         ~= (-1024 - 510) * k_inv


def k_to_k2(K: int | float) -> int:
  """Convert bitrate `K` (e.g. 1.0, 1.5, 2.5, 6) or integer `k_half` via `normalize_k2`."""
  k2 = int(round(float(K) * 2.0))
  if abs(k2 / 2.0 - float(K)) > 1e-6 or k2 not in SUPPORTED_K2:
    raise ValueError(f"Unsupported EXL3 bitrate K={K!r}; supported K: {SUPPORTED_K}")
  return k2


def validate_k2(k_half: int) -> int:
  k2 = int(k_half)
  if k2 not in SUPPORTED_K2:
    raise ValueError(f"Unsupported EXL3 k_half={k_half!r}; supported k2: {SUPPORTED_K2}")
  return k2


def trellis_u16_per_tile(k_half: int) -> int:
  return 8 * validate_k2(k_half)


def trellis_u32_per_tile(k_half: int) -> int:
  return 4 * validate_k2(k_half)


def trellis_bytes_per_tile(k_half: int) -> int:
  return 16 * validate_k2(k_half)


def is_rdna4_device(device: str | None) -> bool:
  if not isinstance(device, str):
    return False
  try:
    tgt = str(Device.target_for(Device.canonicalize(device))).lower()
    return ("gfx12" in tgt) or ("(12," in tgt)
  except Exception:
    return "gfx12" in device.lower()


# =============================================================================
# Shared Headerless RDNA3 / RDNA4 Wave32 HIP Preamble
# =============================================================================
_HIP_COMMON = r"""
typedef long unsigned int size_t;
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
#define half _Float16

#define DEVICE_FN __attribute__((device))
#define GLOBAL_FN extern "C" __attribute__((global))
#define SHARED_MEM __attribute__((shared, aligned(16)))
#define WAVE_UNIFORM(x) __builtin_amdgcn_readfirstlane(x)
#define WG_BARRIER() do { \
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); \
  __builtin_amdgcn_s_barrier(); \
  asm volatile("" ::: "memory"); \
} while (0)
#define ATOMIC_ADD_F32(ptr, val) __builtin_amdgcn_global_atomic_fadd_f32((ptr), (val))

typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef half half2_v __attribute__((ext_vector_type(2)));
typedef half half4 __attribute__((ext_vector_type(4)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef half half16 __attribute__((ext_vector_type(16)));
typedef unsigned int uint2 __attribute__((ext_vector_type(2)));
typedef unsigned int uint4 __attribute__((ext_vector_type(4)));
typedef unsigned int h2_t;

static inline DEVICE_FN int tid_x() { return (int)__builtin_amdgcn_workitem_id_x(); }
static inline DEVICE_FN int tid_y() { return (int)__builtin_amdgcn_workitem_id_y(); }
static inline DEVICE_FN int bid_x() { return (int)__builtin_amdgcn_workgroup_id_x(); }
static inline DEVICE_FN int bid_y() { return (int)__builtin_amdgcn_workgroup_id_y(); }
static inline DEVICE_FN int bid_z() { return (int)__builtin_amdgcn_workgroup_id_z(); }

static inline DEVICE_FN h2_t pack_f2_h2(float a, float b) {
  float ca = (a > 65504.0f) ? 65504.0f : ((a < -65504.0f) ? -65504.0f : a);
  float cb = (b > 65504.0f) ? 65504.0f : ((b < -65504.0f) ? -65504.0f : b);
  return ((unsigned int)__builtin_bit_cast(unsigned short, (half)ca)) |
         (((unsigned int)__builtin_bit_cast(unsigned short, (half)cb)) << 16u);
}

static inline DEVICE_FN float exact_expf(float x) {
  return __builtin_exp2f(x * 1.4426950408889634074f);
}

static inline DEVICE_FN float exact_sigmoid(float x) {
  return 1.0f / (1.0f + __builtin_exp2f(-1.4426950408889634074f * x));
}

static inline DEVICE_FN float fast_sigmoid(float x) {
  return __builtin_amdgcn_rcpf(1.0f + __builtin_exp2f(-1.4426950408889634f * x));
}

static inline DEVICE_FN float fast_silu(float x) {
  return x * fast_sigmoid(x);
}

static inline DEVICE_FN float fast_exp2(float x) {
  return __builtin_exp2f(x);
}

static inline DEVICE_FN float wave32_sum_f32(float x) {
  int xi = __builtin_bit_cast(int, x);
  xi = __builtin_bit_cast(int, x + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f)));
  return __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
}
"""

_HIP_EXL3_EXT = r"""
#if defined(__GFX12__)
typedef half8 wmma_frag_t;
#define WMMA_K_OFF(hw) ((hw) * 8)
#define WMMA_OP(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((a), (b), (c))
#define WMMA_Y_ROW(j, hw) ((hw) * 8 + (j))
#else
typedef half16 wmma_frag_t;
#define WMMA_K_OFF(hw) 0
#define WMMA_OP(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))
#define WMMA_Y_ROW(j, hw) ((j) * 2 + (hw))
#endif

static inline DEVICE_FN float fdot2_u32(unsigned int a, unsigned int b, float c) {
  return __builtin_amdgcn_fdot2(
    __builtin_bit_cast(decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)), a),
    __builtin_bit_cast(decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)), b),
    c, false);
}

// 1-cycle register-only Wave32 XOR shuffles (ZERO LDS, ZERO ds_bpermute)
static inline DEVICE_FN float shfl_xor1(float v) {
  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xB1, 15, 15, true));
}
static inline DEVICE_FN float shfl_xor2(float v) {
  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4E, 15, 15, true));
}
static inline DEVICE_FN float shfl_xor4(float v) {
  int vi = __builtin_bit_cast(int, v);
  return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xBA98FEDCu, false, false));
}
static inline DEVICE_FN float shfl_xor8(float v) {
  int vi = __builtin_bit_cast(int, v);
  return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(vi, vi, 0xFEDCBA98u, 0x76543210u, false, false));
}
static inline DEVICE_FN float shfl_xor16(float v) {
  int vi = __builtin_bit_cast(int, v);
  return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xFEDCBA98u, false, false));
}

static inline DEVICE_FN float quad_sum(float v) {
  v += shfl_xor1(v);
  v += shfl_xor2(v);
  return v;
}

// Orthonormal 128-element Walsh-Hadamard transform in-register across Wave32 (4 floats/lane)
static inline DEVICE_FN void had_128_wave32(float* h0p, float* h1p, float* h2p, float* h3p, int lane) {
  float v0 = *h0p, v1 = *h1p, v2 = *h2p, v3 = *h3p;
  float s0 = v0 + v1, d0 = v0 - v1;
  float s1 = v2 + v3, d1 = v2 - v3;
  float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;

  #define HAD_STEP(FN, BIT) do { \
    float p0 = FN(h0), p1 = FN(h1), p2 = FN(h2), p3 = FN(h3); \
    unsigned int neg = (lane & (BIT)) ? 0x80000000u : 0u; \
    h0 = __builtin_bit_cast(float, __builtin_bit_cast(unsigned int, h0) ^ neg) + p0; \
    h1 = __builtin_bit_cast(float, __builtin_bit_cast(unsigned int, h1) ^ neg) + p1; \
    h2 = __builtin_bit_cast(float, __builtin_bit_cast(unsigned int, h2) ^ neg) + p2; \
    h3 = __builtin_bit_cast(float, __builtin_bit_cast(unsigned int, h3) ^ neg) + p3; \
  } while (0)

  HAD_STEP(shfl_xor1, 1);
  HAD_STEP(shfl_xor2, 2);
  HAD_STEP(shfl_xor4, 4);
  HAD_STEP(shfl_xor8, 8);
  HAD_STEP(shfl_xor16, 16);
  #undef HAD_STEP

  const float sc = 0.08838834764831845f;  // 1 / sqrt(128)
  *h0p = h0 * sc; *h1p = h1 * sc; *h2p = h2 * sc; *h3p = h3 * sc;
}

// Full-rate RDNA3/RDNA4 mul1 (cb=2, 0x83DCD12D) pair decoder: 7 full-rate VALU ops / 2 weights (bit-exact)
static inline DEVICE_FN h2_t exl3_mul1_pair(unsigned int x0, unsigned int x1) {
  unsigned int r0, p0, r1, p1;
  const unsigned int k_hi = 0x83DC0000u;
  const unsigned int c_lo = 0xD12Du;
  asm ("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r0) : "v"(x0), "s"(k_hi));
  asm ("v_mad_u32_u16 %0, %1, %2, %3"               : "=v"(p0) : "v"(x0), "s"(c_lo), "v"(r0));
  asm ("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r1) : "v"(x1), "s"(k_hi));
  asm ("v_mad_u32_u16 %0, %1, %2, %3"               : "=v"(p1) : "v"(x1), "s"(c_lo), "v"(r1));
  unsigned int s = __builtin_amdgcn_sad_u8(p0, 0u, 0x64006400u);
  s = __builtin_amdgcn_sad_hi_u8(p1, 0u, s);
  half2_v hv = __builtin_bit_cast(half2_v, s);
  half2_v k_inv  = __builtin_bit_cast(half2_v, 0x1eee1eeeu);
  half2_v k_bias = __builtin_bit_cast(half2_v, 0xc931c931u);
  half2_v out = __builtin_elementwise_fma(hv, k_inv, k_bias);
  return __builtin_bit_cast(h2_t, out);
}

// Raw-SAD mul1 pair decoder (hoists v_pk_fma_f16 out of inner loop: 6 VALU ops / 2 weights, 20x higher f32 accuracy!)
// Caller scales final f32 dot product as: y = 0.00676727294921875f * acc + (-10.3828125f) * sum_k(x_rot_f16[k]).
static inline DEVICE_FN h2_t exl3_mul1_pair_raw(unsigned int x0, unsigned int x1) {
  unsigned int r0, p0, r1, p1;
  const unsigned int k_hi = 0x83DC0000u;
  const unsigned int c_lo = 0xD12Du;
  asm ("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r0) : "v"(x0), "s"(k_hi));
  asm ("v_mad_u32_u16 %0, %1, %2, %3"               : "=v"(p0) : "v"(x0), "s"(c_lo), "v"(r0));
  asm ("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r1) : "v"(x1), "s"(k_hi));
  asm ("v_mad_u32_u16 %0, %1, %2, %3"               : "=v"(p1) : "v"(x1), "s"(c_lo), "v"(r1));
  unsigned int s = __builtin_amdgcn_sad_u8(p0, 0u, 0x64006400u);
  s = __builtin_amdgcn_sad_hi_u8(p1, 0u, s);
  return s;
}

static inline DEVICE_FN unsigned int exl3_alignbit(unsigned int hi, unsigned int lo, unsigned int sh) {
  return __builtin_amdgcn_alignbit(hi, lo, sh);
}

static inline DEVICE_FN unsigned int exl3_fshift64(unsigned int lo, unsigned int hi, unsigned int sh) {
  unsigned long long v = (((unsigned long long)hi) << 32) | (unsigned long long)lo;
  return (unsigned int)(v >> sh);
}

static inline DEVICE_FN unsigned int exl3_bperm2(unsigned int idx, unsigned int w0, unsigned int w1) {
  int bo = (int)((idx & 31u) << 2);
  unsigned int lo = (unsigned int)__builtin_amdgcn_ds_bpermute(bo, (int)w0);
  unsigned int hi = (unsigned int)__builtin_amdgcn_ds_bpermute(bo, (int)w1);
  return (idx & 32u) ? hi : lo;
}
"""


# =============================================================================
# 1. EXL3 `mul1` Tile Decoders for ALL Integer & Half-Integer Bitwidths
#    k2 in {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16} -> K in {1.0..8.0}
#
#    Verified against `turboderp-org/exllamav3/exllamav3/exllamav3_ext/quant/exl3_dq.cuh`:
#      Universal MSB-first circular bitstream of length L = 128 * k2 bits
#      (stored as 4 * k2 little-endian uint32s = 8 * k2 int16s per 16x16 tile).
#      For linear trellis position idx = lane * 8 + j (lane in 0..31, j in 0..7):
#        end_bit(idx) = ((idx + 1) * k2) // 2  (mod L)
#        state16(idx) = bits_msb[(end_bit - 16) % L .. end_bit % L)
#      For half-integer K = KA + 0.5 (k2 = 2*KA + 1):
#        even positions advance by KA bits, odd positions advance by KA + 1 bits.
# =============================================================================
def _gen_exl3_dq_helper(k2: int, *, prefix: str = "exl3", nt: bool = False, raw_sad: bool = False) -> str:
  code = _gen_exl3_dq_helper_impl(k2, prefix=prefix, nt=nt)
  if raw_sad:
    code = code.replace("exl3_mul1_pair(", "exl3_mul1_pair_raw(")
  return code

def _gen_exl3_dq_helper_impl(k2: int, *, prefix: str = "exl3", nt: bool = False) -> str:
  """Emit Wave32 1-load/lane (k2<=8) or 2-load/lane (k2>=10) `ds_bpermute` tile decoder for `k2`."""
  k2 = validate_k2(k2)
  ld = (lambda p, idx: f"__builtin_nontemporal_load(({p}) + ({idx}))") if nt else (lambda p, idx: f"({p})[({idx})]")
  M = f"{prefix}_Meta"
  R = f"{prefix}_Raw"
  mk = f"{prefix}_make_meta"
  lr = f"{prefix}_load_raw"
  dr = f"{prefix}_decode_raw"

  if k2 == 2:  # K = 1.0 (8 u32 / tile, 1 load/lane, 1 ds_bpermute, 1 alignbit)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  unsigned int bperm = (((unsigned int)(lane + 28) & 28u) << 2);
  unsigned int sh    = (((unsigned int)(~lane) & 3u) << 3);
  {M} m; m.p0 = bperm | (sh << 8);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w = {ld('ptr', '(lane >> 2)')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int a = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(m.p0 & 127u), (int)r.w);
  unsigned int b = r.w;
  unsigned int t = exl3_alignbit(a, b, m.p0 >> 8);
  out[0] = exl3_mul1_pair(t >> 7, t >> 6);
  out[1] = exl3_mul1_pair(t >> 5, t >> 4);
  out[2] = exl3_mul1_pair(t >> 3, t >> 2);
  out[3] = exl3_mul1_pair(t >> 1, t);
}}
"""

  if k2 == 3:  # K = 1.5 (12 u32 / tile; all 8 windows span 27 <= 32 bits -> 1 load, 2 bperm, 1 alignbit!)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  int e7 = ((lane << 2) + 4) * 3 + 384;
  int lo = (e7 - 27) >> 5; if (lo >= 12) lo -= 12;
  int hi = (e7 - 1) >> 5;  if (hi >= 12) hi -= 12;
  {M} m; m.p0 = (unsigned int)lo | ((unsigned int)hi << 5) | ((unsigned int)((-e7) & 31) << 10);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w = {ld('ptr', '(lane < 12 ? lane : 0)')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int a = (unsigned int)__builtin_amdgcn_ds_bpermute((int)((m.p0 & 31u) << 2), (int)r.w);
  unsigned int b = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(((m.p0 >> 5) & 31u) << 2), (int)r.w);
  unsigned int t = exl3_alignbit(a, b, (m.p0 >> 10) & 31u);
  out[0] = exl3_mul1_pair(t >> 11, t >> 9);
  out[1] = exl3_mul1_pair(t >> 8,  t >> 6);
  out[2] = exl3_mul1_pair(t >> 5,  t >> 3);
  out[3] = exl3_mul1_pair(t >> 2,  t);
}}
"""

  if k2 == 4:  # K = 2.0 (16 u32 / tile, 1 load/lane, 1 ds_bpermute, 1 alignbit)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  unsigned int bperm = (((unsigned int)(lane + 30) & 30u) << 2);
  unsigned int sh    = (lane & 1) ? 0u : 16u;
  {M} m; m.p0 = bperm | (sh << 8);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w = {ld('ptr', '(lane >> 1)')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int a = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(m.p0 & 127u), (int)r.w);
  unsigned int b = r.w;
  unsigned int t = exl3_alignbit(a, b, m.p0 >> 8);
  out[0] = exl3_mul1_pair(t >> 14, t >> 12);
  out[1] = exl3_mul1_pair(t >> 10, t >> 8);
  out[2] = exl3_mul1_pair(t >> 6,  t >> 4);
  out[3] = exl3_mul1_pair(t >> 2,  t);
}}
"""

  if k2 == 5:  # K = 2.5 (20 u32 / tile, KA=2, gspan=24, 1 load/lane, 1-reg meta)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  int e7 = ((lane << 2) + 4) * 5 + 640;
  int e3 = e7 - 10;
  int lo7 = (e7 - 24) >> 5; if (lo7 >= 20) lo7 -= 20;
  int hi7 = (e7 - 1) >> 5;  if (hi7 >= 20) hi7 -= 20;
  int lo3 = (e3 - 24) >> 5; if (lo3 >= 20) lo3 -= 20;
  int hi3 = (e3 - 1) >> 5;  if (hi3 >= 20) hi3 -= 20;
  {M} m;
  m.p0 = (unsigned int)lo7 | ((unsigned int)hi7 << 5) | ((unsigned int)((-e7) & 31) << 10)
       | ((unsigned int)lo3 << 15) | ((unsigned int)hi3 << 20) | ((unsigned int)((-e3) & 31) << 25);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w = {ld('ptr', '(lane < 20 ? lane : 0)')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int a7 = (unsigned int)__builtin_amdgcn_ds_bpermute((int)((m.p0 & 31u) << 2), (int)r.w);
  unsigned int b7 = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(((m.p0 >> 5) & 31u) << 2), (int)r.w);
  unsigned int a3 = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(((m.p0 >> 15) & 31u) << 2), (int)r.w);
  unsigned int b3 = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(((m.p0 >> 20) & 31u) << 2), (int)r.w);
  unsigned int t7 = exl3_alignbit(a7, b7, (m.p0 >> 10) & 31u);
  unsigned int t3 = exl3_alignbit(a3, b3, (m.p0 >> 25) & 31u);
  out[0] = exl3_mul1_pair(t3 >> 8, t3 >> 5);
  out[1] = exl3_mul1_pair(t3 >> 3, t3);
  out[2] = exl3_mul1_pair(t7 >> 8, t7 >> 5);
  out[3] = exl3_mul1_pair(t7 >> 3, t7);
}}
"""

  if k2 == 6:  # K = 3.0 (24 u32 / tile, 1 load/lane, 1-reg meta)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  int b1 = ((lane << 3) + 257) * 3;
  int b0 = b1 - 16, b2 = b1 + 21;
  int i0 = b0 >> 5; if (i0 >= 24) i0 -= 24;
  int i1 = (b2 - 1) >> 5; if (i1 >= 24) i1 -= 24;
  {M} m; m.p0 = (unsigned int)i0 | ((unsigned int)i1 << 5) | ((unsigned int)((-b2) & 31) << 10);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w = {ld('ptr', '(lane < 24 ? lane : 0)')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int a = (unsigned int)__builtin_amdgcn_ds_bpermute((int)((m.p0 & 31u) << 2), (int)r.w);
  unsigned int b = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(((m.p0 >> 5) & 31u) << 2), (int)r.w);
  unsigned int s0 = (m.p0 >> 10) & 31u;
  unsigned int t7 = exl3_alignbit(a, b, s0);
  unsigned int t3 = exl3_fshift64(b, a, s0 + 12u);
  out[0] = exl3_mul1_pair(t3 >> 9, t3 >> 6);
  out[1] = exl3_mul1_pair(t3 >> 3, t3);
  out[2] = exl3_mul1_pair(t7 >> 9, t7 >> 6);
  out[3] = exl3_mul1_pair(t7 >> 3, t7);
}}
"""

  if k2 == 7:  # K = 3.5 (28 u32 / tile, KA=3, gspan=27, 1 load/lane, 1-reg meta)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  int e7 = ((lane << 2) + 4) * 7 + 896;
  int e3 = e7 - 14;
  int lo7 = (e7 - 27) >> 5; if (lo7 >= 28) lo7 -= 28;
  int hi7 = (e7 - 1) >> 5;  if (hi7 >= 28) hi7 -= 28;
  int lo3 = (e3 - 27) >> 5; if (lo3 >= 28) lo3 -= 28;
  int hi3 = (e3 - 1) >> 5;  if (hi3 >= 28) hi3 -= 28;
  {M} m;
  m.p0 = (unsigned int)lo7 | ((unsigned int)hi7 << 5) | ((unsigned int)((-e7) & 31) << 10)
       | ((unsigned int)lo3 << 15) | ((unsigned int)hi3 << 20) | ((unsigned int)((-e3) & 31) << 25);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w = {ld('ptr', '(lane < 28 ? lane : 0)')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int a7 = (unsigned int)__builtin_amdgcn_ds_bpermute((int)((m.p0 & 31u) << 2), (int)r.w);
  unsigned int b7 = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(((m.p0 >> 5) & 31u) << 2), (int)r.w);
  unsigned int a3 = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(((m.p0 >> 15) & 31u) << 2), (int)r.w);
  unsigned int b3 = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(((m.p0 >> 20) & 31u) << 2), (int)r.w);
  unsigned int t7 = exl3_alignbit(a7, b7, (m.p0 >> 10) & 31u);
  unsigned int t3 = exl3_alignbit(a3, b3, (m.p0 >> 25) & 31u);
  out[0] = exl3_mul1_pair(t3 >> 11, t3 >> 7);
  out[1] = exl3_mul1_pair(t3 >> 4,  t3);
  out[2] = exl3_mul1_pair(t7 >> 11, t7 >> 7);
  out[3] = exl3_mul1_pair(t7 >> 4,  t7);
}}
"""

  if k2 == 8:  # K = 4.0 (32 u32 / tile, 1 load/lane, 1 ds_bpermute)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  {M} m; m.p0 = (unsigned int)((lane + 31) & 31) << 2;
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w = {ld('ptr', 'lane')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int a = (unsigned int)__builtin_amdgcn_ds_bpermute((int)m.p0, (int)r.w);
  unsigned int b = r.w;
  unsigned int s = exl3_alignbit(a, b, 20u);
  out[0] = exl3_mul1_pair(s >> 8,  s >> 4);
  out[1] = exl3_mul1_pair(s,       b >> 16);
  out[2] = exl3_mul1_pair(b >> 12, b >> 8);
  out[3] = exl3_mul1_pair(b >> 4,  b);
}}
"""

  if k2 == 10:  # K = 5.0 (40 u32 / tile, 2 coalesced loads/lane + 1 dpp8 ZERO ds_bpermute, 1-VGPR meta!)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w0, w1; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  unsigned int ul = (unsigned int)lane;
  unsigned int i1 = ul + (ul >> 2);
  unsigned int i0 = i1 ? (i1 - 1u) : 39u;
  unsigned int i2 = i1 + 1u;
  unsigned int off1 = ((ul & 3u) == 0u) ? i0 : i2;
  unsigned int sh = (24u - (ul << 3)) & 31u;
  {M} m; m.p0 = i1 | (off1 << 6) | (sh << 12) | (((ul & 3u) == 0u ? 1u : 0u) << 17);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)lane;
  {R} r;
  r.w0 = {ld('ptr', '(m.p0 & 63u)')};
  r.w1 = {ld('ptr', '((m.p0 >> 6) & 63u)')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int nb = (unsigned int)__builtin_amdgcn_mov_dpp8((int)r.w0, 0x00d65441);
  int is_q0 = (int)((m.p0 >> 17) & 1u);
  unsigned int u0 = is_q0 ? r.w1 : nb;
  unsigned int u1 = r.w0;
  unsigned int u2 = is_q0 ? nb : r.w1;
  unsigned int sh = (m.p0 >> 12) & 31u;
  unsigned int lo = exl3_alignbit(u1, u2, sh);
  unsigned int mid = exl3_alignbit(u0, u1, sh);
  unsigned int m0 = exl3_alignbit(mid, lo, 20u);
  out[0] = exl3_mul1_pair(m0 >> 15, m0 >> 10);
  out[1] = exl3_mul1_pair(m0 >> 5,  m0);
  out[2] = exl3_mul1_pair(lo >> 15, lo >> 10);
  out[3] = exl3_mul1_pair(lo >> 5,  lo);
}}
"""

  if k2 == 12:  # K = 6.0 (48 u32 / tile, 2 coalesced loads/lane + bperm)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w0, w1; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  unsigned int i2 = (unsigned int)(((48 * lane + 1583) >> 5) - 48);
  unsigned int i1 = i2 - 1u;
  unsigned int i0 = i1 ? (i1 - 1u) : 47u;
  {M} m; m.p0 = i0 | (i1 << 6) | (i2 << 12) | (((lane & 1) ? 0u : 16u) << 18);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w0 = {ld('ptr', 'lane')};
  r.w1 = {ld('ptr', '(lane < 16 ? (32 + lane) : 32)')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int u0 = exl3_bperm2(m.p0 & 63u, r.w0, r.w1);
  unsigned int u1 = exl3_bperm2((m.p0 >> 6) & 63u, r.w0, r.w1);
  unsigned int u2 = exl3_bperm2((m.p0 >> 12) & 63u, r.w0, r.w1);
  unsigned int sh = (m.p0 >> 18) & 31u;
  unsigned int lo = exl3_alignbit(u1, u2, sh);
  unsigned int mid = exl3_alignbit(u0, u1, sh);
  unsigned int m0 = exl3_alignbit(mid, lo, 18u);
  out[0] = exl3_mul1_pair(mid >> 10, mid >> 4);
  out[1] = exl3_mul1_pair(m0 >> 12,  m0 >> 6);
  out[2] = exl3_mul1_pair(m0,        lo >> 12);
  out[3] = exl3_mul1_pair(lo >> 6,   lo);
}}
"""

  if k2 == 14:  # K = 7.0 (56 u32 / tile, 2 coalesced loads/lane + bperm)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w0, w1; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  int t0 = (56 * lane + 1783) >> 5;
  unsigned int i0 = (unsigned int)(t0 >= 56 ? t0 - 56 : t0);
  unsigned int i1 = (i0 == 55u) ? 0u : (i0 + 1u);
  unsigned int i2 = (i1 == 55u) ? 0u : (i1 + 1u);
  {M} m; m.p0 = i0 | (i1 << 6) | (i2 << 12) | ((unsigned int)(((lane + 1) & 3) << 3) << 18);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w0 = {ld('ptr', 'lane')};
  r.w1 = {ld('ptr', '(lane < 24 ? (32 + lane) : 32)')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int u0 = exl3_bperm2(m.p0 & 63u, r.w0, r.w1);
  unsigned int u1 = exl3_bperm2((m.p0 >> 6) & 63u, r.w0, r.w1);
  unsigned int u2 = exl3_bperm2((m.p0 >> 12) & 63u, r.w0, r.w1);
  unsigned int sh = (m.p0 >> 18) & 31u;
  unsigned int lo = exl3_alignbit(u1, u2, sh);
  unsigned int mid = exl3_alignbit(u0, u1, sh);
  unsigned int hi = u0 >> sh;
  unsigned int m0 = exl3_alignbit(mid, lo, 21u);
  out[0] = exl3_mul1_pair(exl3_alignbit(hi, mid, 17u), mid >> 10);
  out[1] = exl3_mul1_pair(m0 >> 14,                    m0 >> 7);
  out[2] = exl3_mul1_pair(m0,                          lo >> 14);
  out[3] = exl3_mul1_pair(lo >> 7,                     lo);
}}
"""

  if k2 == 16:  # K = 8.0 (64 u32 / tile, 2 loads/lane)
    return f"""
struct {M} {{ unsigned int p0; }};
struct {R} {{ unsigned int w0, w1; }};
static inline DEVICE_FN {M} {mk}(int lane) {{
  {M} m;
  m.p0 = (unsigned int)((2 * lane + 63) & 63)
       | ((unsigned int)((2 * lane) & 63) << 6)
       | ((unsigned int)((2 * lane + 1) & 63) << 12);
  return m;
}}
static inline DEVICE_FN {R} {lr}(const unsigned int* __restrict__ ptr, {M} m, int lane) {{
  (void)m;
  {R} r;
  r.w0 = {ld('ptr', 'lane')};
  r.w1 = {ld('ptr', '32 + lane')};
  return r;
}}
static inline DEVICE_FN void {dr}({R} r, {M} m, h2_t out[4]) {{
  unsigned int u0 = exl3_bperm2(m.p0 & 63u, r.w0, r.w1);
  unsigned int u1 = exl3_bperm2((m.p0 >> 6) & 63u, r.w0, r.w1);
  unsigned int u2 = exl3_bperm2((m.p0 >> 12) & 63u, r.w0, r.w1);
  out[0] = exl3_mul1_pair(exl3_alignbit(u0, u1, 24u), u1 >> 16);
  out[1] = exl3_mul1_pair(u1 >> 8,                    u1);
  out[2] = exl3_mul1_pair(exl3_alignbit(u1, u2, 24u), u2 >> 16);
  out[3] = exl3_mul1_pair(u2 >> 8,                    u2);
}}
"""

  raise ValueError(f"Unsupported k2={k2}")


# =============================================================================
# TinyGrad Custom HIP Launcher (matches rdna3_nemochonk_kernels.py ABI)
# =============================================================================
def _require_tinygrad() -> None:
  if not _HAS_TINYGRAD:
    raise RuntimeError("tinygrad is required to launch HIP kernels on GPU")


def _require_numpy() -> None:
  if not _HAS_NUMPY:
    raise RuntimeError("numpy is required for CPU reference implementations")


def _ensure_contig(t: Any, target_dtype: Any = None) -> Any:
  if target_dtype is not None and t.dtype != target_dtype:
    t = t.cast(target_dtype)
  u = t.uop
  while u.op in (Ops.RESHAPE, Ops.AFTER):
    u = u.src[0]
  if u.op in (Ops.BUFFER, Ops.ALLOC):
    return t
  return t.contiguous()


def _as_i32_scalar_uop(val: Any, name: str, vmax: int) -> Any:
  if isinstance(val, UOp):
    if val.op is Ops.CONST:
      return UOp.variable(name, 0, max(int(val.arg), vmax, 1)).bind(int(val.arg))
    return val
  iv = int(val)
  return UOp.variable(name, 0, max(iv, vmax, 1)).bind(iv)


def _launch_hip_ex(
  out_specs: list[tuple[tuple[int, ...], Any]],
  inplace_bufs: tuple[Any, ...],
  read_bufs: tuple[Any, ...],
  scalar_uops: tuple[Any, ...],
  device: str,
  kname: str,
  src: str,
  gsize: Any,
  lsize: tuple[int, int, int],
  *,
  inplace_read_mask: tuple[bool, ...] | None = None,
) -> tuple[Any, ...]:
  _require_tinygrad()
  dev_c = Device.canonicalize(device)
  new_outs = [Tensor(UOp.alloc(sh, dt, device=dev_c, bind_on_realize=False)) for sh, dt in out_specs]
  buf_tensors = [*new_outs, *inplace_bufs, *read_bufs]
  buf_uops = [t.uop for t in buf_tensors]
  n_new = len(new_outs)
  n_inp = len(inplace_bufs)
  n_bufs = len(buf_uops)
  rmask = inplace_read_mask if inplace_read_mask is not None else (True,) * n_inp

  outs_idx = tuple(range(n_new + n_inp))
  ins_list = [n_new + i for i in range(n_inp) if rmask[i]] + list(range(n_new + n_inp, n_bufs))
  ins_idx = tuple(ins_list)

  def fxn(*params: Any) -> Any:
    bparams = tuple(
      p.base if i < n_bufs else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
      for i, p in enumerate(params)
    )
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    gs_res = gsize(bparams) if callable(gsize) else gsize
    pinfo = ProgramInfo(
      global_size=gs_res,
      local_size=lsize,
      params=bparams,
      globals=tuple(range(n_bufs)),
      outs=outs_idx,
      ins=ins_idx,
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

  res = UOp.custom_kernel(*buf_uops, *scalar_uops, fxn=fxn)
  return tuple(Tensor(res[i]) for i in range(n_new + n_inp))


# =============================================================================
# FAMILY 1: Dense EXL3 `mul1` GEMV / Small-Batch GEMM (`T=1..16`, all `k2`)
# =============================================================================
@functools.cache
def gen_exl3_had128_suh(
  n_tok: int,
  in_features: int,
  *,
  in_fp16: bool = True,
  zero_out_features: int = 0,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Zero-LDS Wave32 pre-pass: `x_rot = H_128(x * suh)` -> fp16 (+ optional zeroing of fp32 Split-K output)."""
  assert n_tok >= 1 and in_features % 128 == 0 and zero_out_features % 128 == 0
  in_chunks = in_features // 128
  out_chunks = zero_out_features // 128
  n_chunks = max(in_chunks, out_chunks)
  in_t = "half" if in_fp16 else "float"
  ztag = f"_z{zero_out_features}" if zero_out_features > 0 else ""
  kname = f"exl3_had128_suh_t{n_tok}_i{in_features}_{'f16' if in_fp16 else 'f32'}{ztag}"

  if zero_out_features > 0:
    params = f"""half* __restrict__ x_rot,
    float* __restrict__ out_zero,
    const {in_t}* __restrict__ x,
    const half* __restrict__ suh"""
    body = f"""if (chunk < {in_chunks}) {{
    const int off = chunk * 128 + lane * 4;
    const {in_t}* xp = x + (size_t)tok * {in_features}u + off;
    const half* sp = suh + off;
    float h0 = (float)xp[0] * (float)sp[0];
    float h1 = (float)xp[1] * (float)sp[1];
    float h2 = (float)xp[2] * (float)sp[2];
    float h3 = (float)xp[3] * (float)sp[3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    h2_t* dst = (h2_t*)(x_rot + (size_t)tok * {in_features}u + off);
    dst[0] = pack_f2_h2(h0, h1);
    dst[1] = pack_f2_h2(h2, h3);
  }}
  if (chunk < {out_chunks}) {{
    const int off = chunk * 128 + lane * 4;
    *((float4*)(out_zero + (size_t)tok * {zero_out_features}u + off)) = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
  }}"""
  else:
    params = f"""half* __restrict__ x_rot,
    const {in_t}* __restrict__ x,
    const half* __restrict__ suh"""
    body = f"""const int off = chunk * 128 + lane * 4;
  const {in_t}* xp = x + (size_t)tok * {in_features}u + off;
  const half* sp = suh + off;
  float h0 = (float)xp[0] * (float)sp[0];
  float h1 = (float)xp[1] * (float)sp[1];
  float h2 = (float)xp[2] * (float)sp[2];
  float h3 = (float)xp[3] * (float)sp[3];
  had_128_wave32(&h0, &h1, &h2, &h3, lane);
  h2_t* dst = (h2_t*)(x_rot + (size_t)tok * {in_features}u + off);
  dst[0] = pack_f2_h2(h0, h1);
  dst[1] = pack_f2_h2(h2, h3);"""

  src = _HIP_COMMON + _HIP_EXL3_EXT + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    {params}) {{
  const int chunk = bid_x();
  const int tok   = bid_y();
  const int lane  = tid_x();
  {body}
}}
"""
  return src, (n_chunks, n_tok, 1), (32, 1, 1), kname


@functools.cache
def gen_exl3_gemv_mul1(
  k_half: int,
  n_tok: int,
  out_features: int,
  in_features: int,
  *,
  out_fp16: bool = False,
  nt: bool = False,
  k_splits: int = 1,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Generate RDNA3/RDNA4 EXL3 `mul1` GEMV/GEMM kernel `exl3_gemv_mul1_k{k2}_...` for `T in 1..16`.

  - `T in 1..8`: Wave32 `fdot2` path with LDS-cached `x_rot` + ping-pong `r0/r1` prefetch (0 padding waste).
  - `T in 9..16`: Wave32 RDNA3/RDNA4 16x16x16 `WMMA` path (<=8.5 KiB LDS, 0 spills, 2x higher throughput).
  Supports ALL `k_half in {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}` (`K in {1.0..8.0}`).
  """
  k2 = validate_k2(k_half)
  assert 1 <= n_tok <= 16, f"Expected n_tok in 1..16, got {n_tok}"
  assert in_features % 128 == 0 and out_features % 128 == 0 and k_splits >= 1
  k_tiles = in_features // 16
  assert k_tiles % k_splits == 0
  kt_per_split = k_tiles // k_splits
  if k_splits > 1:
    assert not out_fp16, "Split-K atomicAdd requires fp32 output"

  n_wg_x = out_features // 128
  n_tiles = out_features // 16
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  out_t = "half" if out_fp16 else "float"
  stag = f"_sk{k_splits}" if k_splits > 1 else ""
  kname = f"exl3_gemv_mul1_k{k2}_t{n_tok}_o{out_features}_i{in_features}{stag}_{'f16' if out_fp16 else 'f32'}{'_nt' if nt else ''}"

  # Path B: T in 9..16 -> RDNA3/RDNA4 16x16x16 WMMA (single 16-row tile, 0 VGPR spills!)
  if n_tok > 8:
    if k_splits > 1:
      ep_store = f"""float* dp = out + (size_t)row * {out_features}u + col_base + off;
      ATOMIC_ADD_F32(dp + 0, h0); ATOMIC_ADD_F32(dp + 1, h1);
      ATOMIC_ADD_F32(dp + 2, h2); ATOMIC_ADD_F32(dp + 3, h3);"""
    elif out_fp16:
      ep_store = f"""h2_t* dp = (h2_t*)(out + (size_t)row * {out_features}u + col_base + off);
      dp[0] = pack_f2_h2(h0, h1); dp[1] = pack_f2_h2(h2, h3);"""
    else:
      ep_store = f"""*((float4*)(out + (size_t)row * {out_features}u + col_base + off)) = (float4){{h0, h1, h2, h3}};"""

    assert kt_per_split % 8 == 0, f"WMMA path requires kt_per_split % 8 == 0, got {kt_per_split}"
    n_kb = kt_per_split // 8
    src = _HIP_COMMON + _HIP_EXL3_EXT + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    {out_t}* __restrict__ out,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh) {{
  SHARED_MEM union {{
    struct {{
      half xrot[16][128];     // 4,096 B (XOR-swizzled by row & 7)
      half b_lds[8][16][18];  // 4,608 B -> 8,704 B total
    }} main;
    float y_lds[16][128];     // 8,192 B (epilogue)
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
  const int kt0      = ks * {kt_per_split};
  const exl3_Meta meta = exl3_make_meta(lane);

  const int cw0 = (((lane >> 2) ^ ((wave * 2 + 0) & 7)) << 4) | ((lane & 3) << 2);
  const int cw1 = (((lane >> 2) ^ ((wave * 2 + 1) & 7)) << 4) | ((lane & 3) << 2);

  float8 acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  const unsigned int* tp = trellis + (size_t)kt0 * {row_stride_u32}u + (size_t)n_tile * {tile_u32}u;

  #define DENSE_WMMA_STEP(RAW_V, KT) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    h2_t* b0 = (h2_t*)(&smem.main.b_lds[wave][c0][0]); \\
    h2_t* b1 = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][0]); \\
    b0[q] = w[0]; b0[q + 4] = w[1]; \\
    b1[q] = w[2]; b1[q + 4] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    wmma_frag_t bf = *((const wmma_frag_t*)(&smem.main.b_lds[wave][lane16][WMMA_K_OFF(half_w)])); \\
    wmma_frag_t af = *((const wmma_frag_t*)(&smem.main.xrot[lane16][(((KT) ^ (lane16 & 7)) << 4) + WMMA_K_OFF(half_w)])); \\
    acc = WMMA_OP(af, bf, acc); \\
  }} while (0)

  #pragma nounroll
  for (int kb = 0; kb < {n_kb}; kb++) {{
    const int k_off = (kt0 + kb * 8) * 16 + lane * 4;
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      const int row = wave * 2 + r;
      const int cw = (r == 0) ? cw0 : cw1;
      h2_t* dst = (h2_t*)(&smem.main.xrot[row][cw]);
      if (row < {n_tok}) {{
        const h2_t* src_x = (const h2_t*)(x_rot + (size_t)row * {in_features}u + k_off);
        dst[0] = src_x[0]; dst[1] = src_x[1];
      }} else {{
        dst[0] = 0u; dst[1] = 0u;
      }}
    }}
    WG_BARRIER();

    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += {row_stride_u32}u;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane); tp += {row_stride_u32}u;
      __builtin_amdgcn_sched_barrier(0);
      DENSE_WMMA_STEP(r0, kt);
      r0 = exl3_load_raw(tp, meta, lane); tp += {row_stride_u32}u;
      __builtin_amdgcn_sched_barrier(0);
      DENSE_WMMA_STEP(r1, kt + 1);
    }}
    r1 = exl3_load_raw(tp, meta, lane); tp += {row_stride_u32}u;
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
    if (row < {n_tok}) {{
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
    return src, (n_wg_x, k_splits, 1), (32, 8, 1), kname

  # Path A: T in 1..8 -> Wave32 fdot2 with LDS x_rot & ping-pong r0/r1 prefetch
  acc_decls = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
  dot_lines = " ".join(
    f"{{ const h2_t* xp = (const h2_t*)(&smem.x_lds[{t}][k_loc]); "
    f"h2_t x0 = xp[q], x1 = xp[q + 4]; "
    f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
    f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
    for t in range(n_tok)
  )
  red_lines = "\n  ".join(
    f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
    f"if (q == 0) {{ smem.lds_y[{t}][wave * 16 + c0] = s0; smem.lds_y[{t}][wave * 16 + c0 + 8] = s1; }} }}"
    for t in range(n_tok)
  )
  if k_splits > 1:
    ep_store = f"""float* dp = out + (size_t)wave * {out_features}u + col_base + off;
    ATOMIC_ADD_F32(dp + 0, h0); ATOMIC_ADD_F32(dp + 1, h1);
    ATOMIC_ADD_F32(dp + 2, h2); ATOMIC_ADD_F32(dp + 3, h3);"""
  elif out_fp16:
    ep_store = f"""h2_t* dp = (h2_t*)(out + (size_t)wave * {out_features}u + col_base + off);
    dp[0] = pack_f2_h2(h0, h1); dp[1] = pack_f2_h2(h2, h3);"""
  else:
    ep_store = f"""*((float4*)(out + (size_t)wave * {out_features}u + col_base + off)) = (float4){{h0, h1, h2, h3}};"""

  chunk_kt = 32 if (kt_per_split % 32 == 0) else (16 if (kt_per_split % 16 == 0) else (8 if (kt_per_split % 8 == 0) else kt_per_split))
  assert chunk_kt >= 2 and chunk_kt % 2 == 0
  n_chunks = kt_per_split // chunk_kt
  chunk_elems = chunk_kt * 16
  chunk_h2 = chunk_elems // 2

  if n_tok >= 6:
    load_x_body = f"""#pragma nounroll
      for (int t = 0; t < {n_tok}; t++) {{
        ((h2_t*)&smem.x_lds[t][0])[tid] = ((const h2_t*)(x_rot + (size_t)t * {in_features}u + k_chunk_base))[tid];
      }}"""
  else:
    load_x_body = "\n      ".join(
      f"((h2_t*)&smem.x_lds[{t}][0])[tid] = ((const h2_t*)(x_rot + {t * in_features}u + k_chunk_base))[tid];"
      for t in range(n_tok)
    )
  load_x_code = (
    f"{{\n      {load_x_body}\n    }}"
    if chunk_h2 == 256
    else f"if (tid < {chunk_h2}) {{\n      {load_x_body}\n    }}"
  )
  pp_loop = (
    f"""    #pragma nounroll
    for (int i = 0; i < {chunk_kt - 2}; i += 2) {{
      r1 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_DENSE(r0, i * 16);
      tp += {row_stride_u32}u;
      r0 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_DENSE(r1, (i + 1) * 16);
      tp += {row_stride_u32}u;
    }}"""
    if chunk_kt > 2
    else ""
  )

  src = _HIP_COMMON + _HIP_EXL3_EXT + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    {out_t}* __restrict__ out,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh) {{
  SHARED_MEM union {{
    half  x_lds[{n_tok}][{chunk_elems}];
    float lds_y[{n_tok}][128];
  }} smem;

  const int gidx0    = bid_x();
  const int ks       = bid_y();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int tid      = wave * 32 + lane;
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int q        = lane & 3;
  const int c0       = lane >> 2;
  const exl3_Meta meta = exl3_make_meta(lane);

  {acc_decls}

  const int kt0 = ks * {kt_per_split};
  const unsigned int* tp = trellis + (size_t)kt0 * {row_stride_u32}u + (size_t)n_tile * {tile_u32}u;

  #define STEP_DENSE(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    int k_loc = (K_LOC); \\
    {dot_lines} \\
  }} while (0)

  #pragma nounroll
  for (int ch = 0; ch < {n_chunks}; ch++) {{
    const int k_chunk_base = (kt0 + ch * {chunk_kt}) * 16;
    {load_x_code}
    WG_BARRIER();
    exl3_Raw r0 = exl3_load_raw(tp, meta, lane);
    exl3_Raw r1;
    tp += {row_stride_u32}u;
{pp_loop}
    r1 = exl3_load_raw(tp, meta, lane);
    tp += {row_stride_u32}u;
    STEP_DENSE(r0, {(chunk_kt - 2) * 16});
    STEP_DENSE(r1, {(chunk_kt - 1) * 16});
    WG_BARRIER();
  }}
  #undef STEP_DENSE

  {red_lines}
  WG_BARRIER();

  if (wave < {n_tok}) {{
    const int off = lane * 4;
    float h0 = smem.lds_y[wave][off + 0];
    float h1 = smem.lds_y[wave][off + 1];
    float h2 = smem.lds_y[wave][off + 2];
    float h3 = smem.lds_y[wave][off + 3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    const half* sp = svh + col_base + off;
    h0 *= (float)sp[0]; h1 *= (float)sp[1]; h2 *= (float)sp[2]; h3 *= (float)sp[3];
    {ep_store}
  }}
}}
"""
  return src, (n_wg_x, k_splits, 1), (32, 8, 1), kname


def exl3_gemv_mul1(
  x: Any,
  trellis: Any,
  suh: Any,
  svh: Any,
  k_half: int,
  out_features: int,
  in_features: int,
  *,
  out_fp16: bool = False,
  nt: bool = False,
  k_splits: int = 1,
) -> Any:
  """TinyGrad launcher for EXL3 `mul1` dense GEMV/small-batch GEMM (`T in 1..16`, all `k2`)."""
  _require_tinygrad()
  k2 = validate_k2(k_half)
  dev = str(trellis.device)
  n_tok = int(x.numel()) // in_features
  assert int(x.numel()) == n_tok * in_features and 1 <= n_tok <= 16
  in_fp16 = (x.dtype == dtypes.float16)
  xf = _ensure_contig(x, dtypes.float16 if in_fp16 else dtypes.float32).reshape(n_tok, in_features)
  suh_c = _ensure_contig(suh, dtypes.float16)
  svh_c = _ensure_contig(svh, dtypes.float16)

  if k_splits > 1:
    h_src, h_gs, h_ls, h_kn = gen_exl3_had128_suh(n_tok, in_features, in_fp16=in_fp16, zero_out_features=out_features)
    x_rot, out_z = _launch_hip_ex(
      [((n_tok, in_features), dtypes.float16), ((n_tok, out_features), dtypes.float32)],
      (), (xf, suh_c), (), dev, h_kn, h_src, h_gs, h_ls,
    )
    d_src, d_gs, d_ls, d_kn = gen_exl3_gemv_mul1(
      k2, n_tok, out_features, in_features, out_fp16=False, nt=nt, k_splits=k_splits,
    )
    out = _launch_hip_ex(
      [], (out_z,), (trellis, x_rot, svh_c), (), dev, d_kn, d_src, d_gs, d_ls, inplace_read_mask=(True,),
    )[0]
    if out_fp16:
      out = out.cast(dtypes.float16)
    return out.reshape(1, n_tok, out_features)

  h_src, h_gs, h_ls, h_kn = gen_exl3_had128_suh(n_tok, in_features, in_fp16=in_fp16)
  x_rot = _launch_hip_ex([((n_tok, in_features), dtypes.float16)], (), (xf, suh_c), (), dev, h_kn, h_src, h_gs, h_ls)[0]
  d_src, d_gs, d_ls, d_kn = gen_exl3_gemv_mul1(
    k2, n_tok, out_features, in_features, out_fp16=out_fp16, nt=nt, k_splits=1,
  )
  out_dt = dtypes.float16 if out_fp16 else dtypes.float32
  out = _launch_hip_ex([((n_tok, out_features), out_dt)], (), (trellis, x_rot, svh_c), (), dev, d_kn, d_src, d_gs, d_ls)[0]
  return out.reshape(1, n_tok, out_features)


# =============================================================================
# FAMILY 2: Fused DSV4.1 MoE Expert SwiGLU (Mixed `(k2_w1, k2_w3, k2_w2)`)
#   Exact match to `ref/inference/model.py` Expert.forward:
#     gate = w1(x).float()
#     up   = w3(x).float()
#     up   = clamp(up, -10.0, 10.0)
#     gate = clamp(gate, max=10.0)   # upper clamp ONLY!
#     mid  = silu(gate) * up * weight
#     out  = w2(mid.to(fp16))
# =============================================================================
@functools.cache
def gen_dsv41_moe_w1w3_swiglu(
  k2_w1: int,
  k2_w3: int,
  n_tok: int,
  *,
  inter_dim: int = DSV41_MOE_INTER_DIM,
  dim: int = DSV41_DIM,
  swiglu_limit: float = DSV41_SWIGLU_LIMIT,
  in_fp16: bool = True,
  with_weight: bool = True,
  nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Fused `w1` (`k2_w1`) + `w3` (`k2_w3`) + clamped SwiGLU + routing weight for one expert (`T in 1..8`).

  Fuses `suh + H_128` directly in LDS (512-dim sub-chunks = 4 KiB/tok), sequential `w1` -> `smem.gate`
  then `w3` -> fused `clamp(up, -L, L); min(gate, L); silu(gate) * up * weight` -> `mid [T, inter_dim]` fp16.
  Supports ANY mixed `(k2_w1, k2_w3)` across all `SUPPORTED_K2` (including routed `{2,3,4,5}` & shared `{6..16}`).
  """
  k2_w1 = validate_k2(k2_w1)
  k2_w3 = validate_k2(k2_w3)
  assert 1 <= n_tok <= 8 and dim % 512 == 0 and inter_dim % 128 == 0
  n_wg_x = inter_dim // 128
  n_tiles = inter_dim // 16
  n_subs = dim // 512
  tile_u32_1 = 4 * k2_w1
  tile_u32_3 = 4 * k2_w3
  stride_1 = n_tiles * tile_u32_1
  stride_3 = n_tiles * tile_u32_3
  in_t = "half" if in_fp16 else "float"
  lim_lit = f"{float(swiglu_limit):.6f}f"
  w_param = ",\n    const float* __restrict__ expert_weight" if with_weight else ""
  w_load = "const float ew = expert_weight[wave];" if with_weight else "const float ew = 1.0f;"
  kname = (
    f"dsv41_moe_w1w3_swiglu_k{k2_w1}_k{k2_w3}_t{n_tok}_o{inter_dim}_i{dim}"
    f"_{'f16' if in_fp16 else 'f32'}{'_w' if with_weight else ''}{'_nt' if nt else ''}"
  )

  # Cap LDS xrot at <= 4 tokens per pass if n_tok > 4 (or direct [n_tok][512] <= 8 KiB for n_tok<=8!)
  # 8 * 512 * 2 B = 8,192 B (8 KiB!) -> fits easily for all T in 1..8!
  acc_decls_1 = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
  acc_zero = " ".join(f"a0_{t} = 0.0f; a1_{t} = 0.0f;" for t in range(n_tok))
  dot_lines = " ".join(
    f"{{ const h2_t* xp = (const h2_t*)(&smem.xrot[{t}][k_loc]); "
    f"h2_t x0 = xp[q], x1 = xp[q + 4]; "
    f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
    f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
    for t in range(n_tok)
  )
  red_y = "\n  ".join(
    f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
    f"if (q == 0) {{ smem.yrot[{t}][wave * 16 + c0] = s0; smem.yrot[{t}][wave * 16 + c0 + 8] = s1; }} }}"
    for t in range(n_tok)
  )

  # Separate decoders for w1 and w3 (handles mixed k2_w1 != k2_w3 cleanly)
  dec_src = _gen_exl3_dq_helper(k2_w1, prefix="w1", nt=nt)
  if k2_w3 != k2_w1:
    dec_src += _gen_exl3_dq_helper(k2_w3, prefix="w3", nt=nt)
    w3_pfx = "w3"
  else:
    w3_pfx = "w1"

  clamp_expr = (
    f"""const float u0 = (up0 > {lim_lit}) ? {lim_lit} : ((up0 < -{lim_lit}) ? -{lim_lit} : up0);
    const float u1 = (up1 > {lim_lit}) ? {lim_lit} : ((up1 < -{lim_lit}) ? -{lim_lit} : up1);
    const float u2 = (up2 > {lim_lit}) ? {lim_lit} : ((up2 < -{lim_lit}) ? -{lim_lit} : up2);
    const float u3 = (up3 > {lim_lit}) ? {lim_lit} : ((up3 < -{lim_lit}) ? -{lim_lit} : up3);
    const float g0 = (gt0 > {lim_lit}) ? {lim_lit} : gt0;
    const float g1 = (gt1 > {lim_lit}) ? {lim_lit} : gt1;
    const float g2 = (gt2 > {lim_lit}) ? {lim_lit} : gt2;
    const float g3 = (gt3 > {lim_lit}) ? {lim_lit} : gt3;"""
    if swiglu_limit > 0.0
    else """const float u0 = up0, u1 = up1, u2 = up2, u3 = up3;
    const float g0 = gt0, g1 = gt1, g2 = gt2, g3 = gt3;"""
  )

  src = _HIP_COMMON + _HIP_EXL3_EXT + dec_src + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ mid_out,
    const {in_t}* __restrict__ x_in,
    const unsigned int* __restrict__ w1_trellis,
    const half* __restrict__ w1_suh,
    const half* __restrict__ w1_svh,
    const unsigned int* __restrict__ w3_trellis,
    const half* __restrict__ w3_suh,
    const half* __restrict__ w3_svh{w_param}) {{
  SHARED_MEM float gate_lds[{n_tok}][128];
  SHARED_MEM union {{
    half  xrot[{n_tok}][512];
    float yrot[{n_tok}][128];
  }} smem;

  const int gidx0    = bid_x();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int q        = lane & 3;
  const int c0       = lane >> 2;
  const int chunk    = wave & 3;     // 4 H_128 chunks = 512 elems
  const int t_half   = wave >> 2;    // 2 wave groups

  {acc_decls_1}

  // ---- Branch 1: W1 (gate) with k2_w1 = {k2_w1} ----
  {{
    const w1_Meta meta1 = w1_make_meta(lane);
    const unsigned int* tp = w1_trellis + (size_t)n_tile * {tile_u32_1}u;

    #define STEP_W1(RAW_V, K_LOC) do {{ \\
      h2_t w[4]; \\
      w1_decode_raw((RAW_V), meta1, w); \\
      int k_loc = (K_LOC); \\
      {dot_lines} \\
    }} while (0)

    #pragma nounroll
    for (int sb = 0; sb < {n_subs}; sb++) {{
      const int loc_off = chunk * 128 + lane * 4;
      const int k_off   = sb * 512 + loc_off;
      const half* sp = w1_suh + k_off;
      const float sv0 = (float)sp[0], sv1 = (float)sp[1], sv2 = (float)sp[2], sv3 = (float)sp[3];
      for (int t = t_half; t < {n_tok}; t += 2) {{
        const {in_t}* xp = x_in + (size_t)t * {dim}u + k_off;
        float h0 = (float)xp[0] * sv0, h1 = (float)xp[1] * sv1;
        float h2 = (float)xp[2] * sv2, h3 = (float)xp[3] * sv3;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot[t][loc_off]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
      WG_BARRIER();

      w1_Raw r0 = w1_load_raw(tp, meta1, lane); tp += {stride_1}u;
      w1_Raw r1;
      #pragma nounroll
      for (int kt = 0; kt < 30; kt += 2) {{
        r1 = w1_load_raw(tp, meta1, lane);
        __builtin_amdgcn_sched_barrier(0);
        STEP_W1(r0, kt * 16);
        tp += {stride_1}u;
        r0 = w1_load_raw(tp, meta1, lane);
        __builtin_amdgcn_sched_barrier(0);
        STEP_W1(r1, (kt + 1) * 16);
        tp += {stride_1}u;
      }}
      r1 = w1_load_raw(tp, meta1, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_W1(r0, 480);
      STEP_W1(r1, 496);
      tp += {stride_1}u;
      WG_BARRIER();
    }}
    #undef STEP_W1

    {red_y}
    WG_BARRIER();

    if (wave < {n_tok}) {{
      const int off = lane * 4;
      float h0 = smem.yrot[wave][off + 0], h1 = smem.yrot[wave][off + 1];
      float h2 = smem.yrot[wave][off + 2], h3 = smem.yrot[wave][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      const half* sv = w1_svh + col_base + off;
      gate_lds[wave][off + 0] = h0 * (float)sv[0];
      gate_lds[wave][off + 1] = h1 * (float)sv[1];
      gate_lds[wave][off + 2] = h2 * (float)sv[2];
      gate_lds[wave][off + 3] = h3 * (float)sv[3];
    }}
    WG_BARRIER();
  }}

  // ---- Branch 2: W3 (up) with k2_w3 = {k2_w3} + Fused Clamped SwiGLU * weight ----
  {acc_zero}
  {{
    const {w3_pfx}_Meta meta3 = {w3_pfx}_make_meta(lane);
    const unsigned int* tp = w3_trellis + (size_t)n_tile * {tile_u32_3}u;

    #define STEP_W3(RAW_V, K_LOC) do {{ \\
      h2_t w[4]; \\
      {w3_pfx}_decode_raw((RAW_V), meta3, w); \\
      int k_loc = (K_LOC); \\
      {dot_lines} \\
    }} while (0)

    #pragma nounroll
    for (int sb = 0; sb < {n_subs}; sb++) {{
      const int loc_off = chunk * 128 + lane * 4;
      const int k_off   = sb * 512 + loc_off;
      const half* sp = w3_suh + k_off;
      const float sv0 = (float)sp[0], sv1 = (float)sp[1], sv2 = (float)sp[2], sv3 = (float)sp[3];
      for (int t = t_half; t < {n_tok}; t += 2) {{
        const {in_t}* xp = x_in + (size_t)t * {dim}u + k_off;
        float h0 = (float)xp[0] * sv0, h1 = (float)xp[1] * sv1;
        float h2 = (float)xp[2] * sv2, h3 = (float)xp[3] * sv3;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot[t][loc_off]);
        dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
      }}
      WG_BARRIER();

      {w3_pfx}_Raw r0 = {w3_pfx}_load_raw(tp, meta3, lane); tp += {stride_3}u;
      {w3_pfx}_Raw r1;
      #pragma nounroll
      for (int kt = 0; kt < 30; kt += 2) {{
        r1 = {w3_pfx}_load_raw(tp, meta3, lane);
        __builtin_amdgcn_sched_barrier(0);
        STEP_W3(r0, kt * 16);
        tp += {stride_3}u;
        r0 = {w3_pfx}_load_raw(tp, meta3, lane);
        __builtin_amdgcn_sched_barrier(0);
        STEP_W3(r1, (kt + 1) * 16);
        tp += {stride_3}u;
      }}
      r1 = {w3_pfx}_load_raw(tp, meta3, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_W3(r0, 480);
      STEP_W3(r1, 496);
      tp += {stride_3}u;
      WG_BARRIER();
    }}
    #undef STEP_W3

    {red_y}
    WG_BARRIER();

    if (wave < {n_tok}) {{
      const int off = lane * 4;
      float h0 = smem.yrot[wave][off + 0], h1 = smem.yrot[wave][off + 1];
      float h2 = smem.yrot[wave][off + 2], h3 = smem.yrot[wave][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      const half* sv = w3_svh + col_base + off;
      const float up0 = h0 * (float)sv[0], up1 = h1 * (float)sv[1];
      const float up2 = h2 * (float)sv[2], up3 = h3 * (float)sv[3];
      const float gt0 = gate_lds[wave][off + 0], gt1 = gate_lds[wave][off + 1];
      const float gt2 = gate_lds[wave][off + 2], gt3 = gate_lds[wave][off + 3];
      {clamp_expr}
      {w_load}
      const float m0 = fast_silu(g0) * u0 * ew;
      const float m1 = fast_silu(g1) * u1 * ew;
      const float m2 = fast_silu(g2) * u2 * ew;
      const float m3 = fast_silu(g3) * u3 * ew;
      h2_t* dst = (h2_t*)(mid_out + (size_t)wave * {inter_dim}u + col_base + off);
      dst[0] = pack_f2_h2(m0, m1);
      dst[1] = pack_f2_h2(m2, m3);
    }}
  }}
}}
"""
  return src, (n_wg_x, 1, 1), (32, 8, 1), kname


@functools.cache
def gen_dsv41_moe_w2(
  k2_w2: int,
  n_tok: int,
  *,
  dim: int = DSV41_DIM,
  inter_dim: int = DSV41_MOE_INTER_DIM,
  add_into: bool = False,
  nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Pass 2 (`w2`, `k2_w2`): `mid [T, inter_dim] fp16 -> out [T, dim] fp32` (fused `suh + H_128` in LDS).

  Handles `inter_dim = 2304` (`18 * 128` -> `144` k-tiles = `4 * 32 + 16` via `sub_kt=16`, 9 chunks of 256!).
  """
  k2_w2 = validate_k2(k2_w2)
  assert 1 <= n_tok <= 8 and dim % 128 == 0 and inter_dim % 256 == 0
  n_wg_x = dim // 128
  n_tiles = dim // 16
  sub_kt = 16  # 16 tiles = 256 elems = 2 H_128 chunks (divides 2304 evenly: 2304/256 = 9!)
  n_subs = inter_dim // 256
  tile_u32 = 4 * k2_w2
  row_stride_u32 = n_tiles * tile_u32
  kname = f"dsv41_moe_w2_k{k2_w2}_t{n_tok}_o{dim}_i{inter_dim}{'_add' if add_into else ''}{'_nt' if nt else ''}"

  acc_decls = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
  dot_lines = " ".join(
    f"{{ const h2_t* xp = (const h2_t*)(&smem.xrot[{t}][k_loc]); "
    f"h2_t x0 = xp[q], x1 = xp[q + 4]; "
    f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
    f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
    for t in range(n_tok)
  )
  red_y = "\n  ".join(
    f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
    f"if (q == 0) {{ smem.yrot[{t}][wave * 16 + c0] = s0; smem.yrot[{t}][wave * 16 + c0 + 8] = s1; }} }}"
    for t in range(n_tok)
  )
  store_ep = (
    f"""float4* dp = (float4*)(out + (size_t)wave * {dim}u + col_base + off);
    *dp += (float4){{h0, h1, h2, h3}};"""
    if add_into
    else f"""*((float4*)(out + (size_t)wave * {dim}u + col_base + off)) = (float4){{h0, h1, h2, h3}};"""
  )

  src = _HIP_COMMON + _HIP_EXL3_EXT + _gen_exl3_dq_helper(k2_w2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out,
    const half* __restrict__ mid_in,
    const unsigned int* __restrict__ w2_trellis,
    const half* __restrict__ w2_suh,
    const half* __restrict__ w2_svh) {{
  SHARED_MEM union {{
    half  xrot[{n_tok}][256];
    float yrot[{n_tok}][128];
  }} smem;

  const int gidx0    = bid_x();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int q        = lane & 3;
  const int c0       = lane >> 2;
  const int chunk    = wave & 1;   // 2 H_128 chunks = 256 elems
  const int t_grp    = wave >> 1;  // 4 wave groups
  const exl3_Meta meta = exl3_make_meta(lane);

  {acc_decls}

  const unsigned int* tp = w2_trellis + (size_t)n_tile * {tile_u32}u;

  #define STEP_W2(RAW_V, K_LOC) do {{ \\
    h2_t w[4]; \\
    exl3_decode_raw((RAW_V), meta, w); \\
    int k_loc = (K_LOC); \\
    {dot_lines} \\
  }} while (0)

  #pragma nounroll
  for (int sb = 0; sb < {n_subs}; sb++) {{
    const int loc_off = chunk * 128 + lane * 4;
    const int k_off   = sb * 256 + loc_off;
    const half* sp = w2_suh + k_off;
    const float sv0 = (float)sp[0], sv1 = (float)sp[1], sv2 = (float)sp[2], sv3 = (float)sp[3];
    for (int t = t_grp; t < {n_tok}; t += 4) {{
      const half* mp = mid_in + (size_t)t * {inter_dim}u + k_off;
      float h0 = (float)mp[0] * sv0, h1 = (float)mp[1] * sv1;
      float h2 = (float)mp[2] * sv2, h3 = (float)mp[3] * sv3;
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h2_t* dst = (h2_t*)(&smem.xrot[t][loc_off]);
      dst[0] = pack_f2_h2(h0, h1); dst[1] = pack_f2_h2(h2, h3);
    }}
    WG_BARRIER();

    exl3_Raw r0 = exl3_load_raw(tp, meta, lane); tp += {row_stride_u32}u;
    exl3_Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < {sub_kt - 2}; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_W2(r0, kt * 16);
      tp += {row_stride_u32}u;
      r0 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_W2(r1, (kt + 1) * 16);
      tp += {row_stride_u32}u;
    }}
    r1 = exl3_load_raw(tp, meta, lane);
    __builtin_amdgcn_sched_barrier(0);
    STEP_W2(r0, {(sub_kt - 2) * 16});
    STEP_W2(r1, {(sub_kt - 1) * 16});
    tp += {row_stride_u32}u;
    WG_BARRIER();
  }}
  #undef STEP_W2

  {red_y}
  WG_BARRIER();

  if (wave < {n_tok}) {{
    const int off = lane * 4;
    float h0 = smem.yrot[wave][off + 0], h1 = smem.yrot[wave][off + 1];
    float h2 = smem.yrot[wave][off + 2], h3 = smem.yrot[wave][off + 3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    const half* sv = w2_svh + col_base + off;
    h0 *= (float)sv[0]; h1 *= (float)sv[1]; h2 *= (float)sv[2]; h3 *= (float)sv[3];
    {store_ep}
  }}
}}
"""
  return src, (n_wg_x, 1, 1), (32, 8, 1), kname


@functools.cache
def gen_dsv41_routed_moe_mixed_p1(
  n_slots: int,
  *,
  dim: int = DSV41_DIM,
  inter_dim: int = DSV41_MOE_INTER_DIM,
  swiglu_limit: float = DSV41_SWIGLU_LIMIT,
  in_fp16: bool = True,
  nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Runtime-mixed `k2 in {2, 3, 4, 5}` (`K in {1.0, 1.5, 2.0, 2.5}`) batched routed MoE Pass 1 (`w1 + w3 + SwiGLU`).

  Processes `n_slots` active `(token, expert)` pairs in ONE launch even when EVERY slot has different
  `(k2_w1, k2_w3) in {2, 3, 4, 5}^2` (e.g. One-DGX-Spark adaptive EXL3 MoE).
  Descriptor buffers (length `n_slots`):
    - `tok_idx[s]`   : token row index in `x_in` (`< 0` skips slot -> exact 0 output)
    - `w1_off_u64[s]`, `w3_off_u64[s]` : byte offsets in `arena` to `[trellis | suh | svh]` of w1 and w3
    - `k2_w1_arr[s]`, `k2_w3_arr[s]`   : `k2 in {2, 3, 4, 5}` (`0` skips slot)
    - `slot_w[s]`    : routing weight fp32
  """
  assert n_slots >= 1 and dim % 512 == 0 and inter_dim % 128 == 0
  n_wg_x = inter_dim // 128
  n_tiles = inter_dim // 16
  n_subs = dim // 512
  in_t = "half" if in_fp16 else "float"
  lim_lit = f"{float(swiglu_limit):.6f}f"
  kname = f"dsv41_routed_moe_mixed_p1_s{n_slots}_o{inter_dim}_i{dim}_{'f16' if in_fp16 else 'f32'}{'_nt' if nt else ''}"

  decs = "".join(_gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt) for k2 in ROUTED_MOE_K2)

  def _branch_loop(k2: int, suh_bytes_off: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    return f"""    case {k2}: {{
      const k{k2}_Meta meta = k{k2}_make_meta(lane);
      const unsigned int* tp = (const unsigned int*)base + (size_t)n_tile * {tile_u32}u;
      const half* suh_p = (const half*)(base + {suh_bytes_off}ull);
      #pragma nounroll
      for (int sb = 0; sb < {n_subs}; sb++) {{
        if (wave < 4) {{
          const int loc_off = wave * 128 + lane * 4;
          const int k_off = sb * 512 + loc_off;
          const {in_t}* xp = x_in + (size_t)tok * {dim}u + k_off;
          const half* sp = suh_p + k_off;
          float h0 = (float)xp[0] * (float)sp[0], h1 = (float)xp[1] * (float)sp[1];
          float h2 = (float)xp[2] * (float)sp[2], h3 = (float)xp[3] * (float)sp[3];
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
      svh_p = (const half*)(base + {suh_bytes_off + dim * 2}ull);
      break;
    }}"""

  cases_code = "\n".join(
    _branch_loop(k2, (dim // 16) * (inter_dim // 16) * (16 * k2))
    for k2 in ROUTED_MOE_K2
  )

  src = _HIP_COMMON + _HIP_EXL3_EXT + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ mid_out,
    const unsigned char* __restrict__ arena,
    const {in_t}* __restrict__ x_in,
    const int* __restrict__ tok_idx,
    const unsigned long long* __restrict__ w1_off,
    const unsigned long long* __restrict__ w3_off,
    const int* __restrict__ k2_w1_arr,
    const int* __restrict__ k2_w3_arr,
    const float* __restrict__ slot_w) {{
  SHARED_MEM float gate_lds[128];
  SHARED_MEM union {{
    half  xrot[512];
    float yrot[128];
  }} smem;

  const int gidx0    = bid_x();
  const int slot     = bid_y();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int tok      = WAVE_UNIFORM(tok_idx[slot]);
  const int k2_1     = WAVE_UNIFORM(k2_w1_arr[slot]);
  const int k2_3     = WAVE_UNIFORM(k2_w3_arr[slot]);
  if (tok < 0 || k2_1 <= 0 || k2_3 <= 0) return;

  const int col_base = gidx0 * 128;
  const int n_tile   = gidx0 * 8 + wave;
  const int q        = lane & 3;
  const int c0       = lane >> 2;

  // Branch 1: w1
  {{
    const unsigned char* base = arena + (size_t)WAVE_UNIFORM((unsigned long long)w1_off[slot]);
    const half* svh_p = (const half*)base;
    float a0 = 0.0f, a1 = 0.0f;
    switch (k2_1) {{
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
      const half* sv = svh_p + col_base + off;
      gate_lds[off + 0] = h0 * (float)sv[0]; gate_lds[off + 1] = h1 * (float)sv[1];
      gate_lds[off + 2] = h2 * (float)sv[2]; gate_lds[off + 3] = h3 * (float)sv[3];
    }}
    WG_BARRIER();
  }}

  // Branch 2: w3 + Clamped SwiGLU * slot_w[slot]
  {{
    const unsigned char* base = arena + (size_t)WAVE_UNIFORM((unsigned long long)w3_off[slot]);
    const half* svh_p = (const half*)base;
    float a0 = 0.0f, a1 = 0.0f;
    switch (k2_3) {{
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
      const half* sv = svh_p + col_base + off;
      const float up0 = h0 * (float)sv[0], up1 = h1 * (float)sv[1];
      const float up2 = h2 * (float)sv[2], up3 = h3 * (float)sv[3];
      const float u0 = (up0 > {lim_lit}) ? {lim_lit} : ((up0 < -{lim_lit}) ? -{lim_lit} : up0);
      const float u1 = (up1 > {lim_lit}) ? {lim_lit} : ((up1 < -{lim_lit}) ? -{lim_lit} : up1);
      const float u2 = (up2 > {lim_lit}) ? {lim_lit} : ((up2 < -{lim_lit}) ? -{lim_lit} : up2);
      const float u3 = (up3 > {lim_lit}) ? {lim_lit} : ((up3 < -{lim_lit}) ? -{lim_lit} : up3);
      const float g0 = (gate_lds[off + 0] > {lim_lit}) ? {lim_lit} : gate_lds[off + 0];
      const float g1 = (gate_lds[off + 1] > {lim_lit}) ? {lim_lit} : gate_lds[off + 1];
      const float g2 = (gate_lds[off + 2] > {lim_lit}) ? {lim_lit} : gate_lds[off + 2];
      const float g3 = (gate_lds[off + 3] > {lim_lit}) ? {lim_lit} : gate_lds[off + 3];
      const float ew = slot_w[slot];
      h2_t* dst = (h2_t*)(mid_out + (size_t)slot * {inter_dim}u + col_base + off);
      dst[0] = pack_f2_h2(fast_silu(g0) * u0 * ew, fast_silu(g1) * u1 * ew);
      dst[1] = pack_f2_h2(fast_silu(g2) * u2 * ew, fast_silu(g3) * u3 * ew);
    }}
  }}
}}
"""
  return src, (n_wg_x, n_slots, 1), (32, 8, 1), kname


@functools.cache
def gen_dsv41_routed_moe_mixed_p2(
  n_slots: int,
  *,
  dim: int = DSV41_DIM,
  inter_dim: int = DSV41_MOE_INTER_DIM,
  nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Runtime-mixed `k2 in {2, 3, 4, 5}` batched routed MoE Pass 2 (`w2`: `mid [n_slots, 2304] -> slot_out [n_slots, 5120]`)."""
  assert n_slots >= 1 and dim % 128 == 0 and inter_dim % 256 == 0
  n_wg_x = dim // 128
  n_tiles = dim // 16
  sub_kt = 16
  n_subs = inter_dim // 256
  kname = f"dsv41_routed_moe_mixed_p2_s{n_slots}_o{dim}_i{inter_dim}{'_nt' if nt else ''}"

  decs = "".join(_gen_exl3_dq_helper(k2, prefix=f"k{k2}", nt=nt) for k2 in ROUTED_MOE_K2)

  def _w2_case(k2: int) -> str:
    tile_u32 = 4 * k2
    stride = n_tiles * tile_u32
    suh_off = (inter_dim // 16) * (dim // 16) * (16 * k2)
    svh_off = suh_off + inter_dim * 2
    return f"""    case {k2}: {{
      const k{k2}_Meta meta = k{k2}_make_meta(lane);
      const unsigned int* tp = (const unsigned int*)base + (size_t)n_tile * {tile_u32}u;
      const half* suh_p = (const half*)(base + {suh_off}ull);
      #pragma nounroll
      for (int sb = 0; sb < {n_subs}; sb++) {{
        if (wave < 2) {{
          const int loc_off = wave * 128 + lane * 4;
          const int k_off = sb * 256 + loc_off;
          const half* mp = mid_in + (size_t)slot * {inter_dim}u + k_off;
          const half* sp = suh_p + k_off;
          float h0 = (float)mp[0] * (float)sp[0], h1 = (float)mp[1] * (float)sp[1];
          float h2 = (float)mp[2] * (float)sp[2], h3 = (float)mp[3] * (float)sp[3];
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
      svh_p = (const half*)(base + {svh_off}ull);
      break;
    }}"""

  cases_code = "\n".join(_w2_case(k2) for k2 in ROUTED_MOE_K2)
  src = _HIP_COMMON + _HIP_EXL3_EXT + decs + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ slot_out,
    const unsigned char* __restrict__ arena,
    const half* __restrict__ mid_in,
    const int* __restrict__ tok_idx,
    const unsigned long long* __restrict__ w2_off,
    const int* __restrict__ k2_w2_arr) {{
  SHARED_MEM union {{
    half  xrot[256];
    float yrot[128];
  }} smem;

  const int gidx0    = bid_x();
  const int slot     = bid_y();
  const int lane     = tid_x();
  const int wave     = WAVE_UNIFORM(tid_y());
  const int tok      = WAVE_UNIFORM(tok_idx[slot]);
  const int k2_2     = WAVE_UNIFORM(k2_w2_arr[slot]);
  const int col_base = gidx0 * 128;
  if (tok < 0 || k2_2 <= 0) {{
    if (wave == 0) {{
      *((float4*)(slot_out + (size_t)slot * {dim}u + col_base + lane * 4)) = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    }}
    return;
  }}

  const int n_tile = gidx0 * 8 + wave;
  const int q      = lane & 3;
  const int c0     = lane >> 2;
  const unsigned char* base = arena + (size_t)WAVE_UNIFORM((unsigned long long)w2_off[slot]);
  const half* svh_p = (const half*)base;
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
    const half* sv = svh_p + col_base + off;
    *((float4*)(slot_out + (size_t)slot * {dim}u + col_base + off)) = (float4){{
      h0 * (float)sv[0], h1 * (float)sv[1], h2 * (float)sv[2], h3 * (float)sv[3],
    }};
  }}
}}
"""
  return src, (n_wg_x, n_slots, 1), (32, 8, 1), kname


@functools.cache
def gen_dsv41_routed_moe_reduce(
  n_tok: int,
  top_k: int = DSV41_N_ACTIVATED_EXPERTS,
  *,
  dim: int = DSV41_DIM,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Deterministic ordered reduction across `top_k` expert slots (`slot_out [T*top_k, dim] -> out [T, dim]`, ZERO atomics)."""
  assert n_tok >= 1 and top_k >= 1 and dim % 128 == 0
  n_col_blks = dim // 128
  kname = f"dsv41_routed_moe_reduce_t{n_tok}_tk{top_k}_d{dim}"
  src = _HIP_COMMON + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ out,
    const float* __restrict__ slot_out,
    const int* __restrict__ tok_idx) {{
  const int col_blk = bid_x();
  const int tok     = bid_y();
  const int lane    = tid_x();
  const int col_off = col_blk * 128 + lane * 4;
  float4 acc = {{0.0f, 0.0f, 0.0f, 0.0f}};
  #pragma unroll
  for (int k = 0; k < {top_k}; k++) {{
    const int sj = tok * {top_k} + k;
    if (WAVE_UNIFORM(tok_idx[sj]) >= 0) {{
      acc += *((const float4*)(slot_out + (size_t)sj * {dim}u + col_off));
    }}
  }}
  *((float4*)(out + (size_t)tok * {dim}u + col_off)) = acc;
}}
"""
  return src, (n_col_blks, n_tok, 1), (32, 1, 1), kname


def dsv41_moe_expert_swiglu(
  x: Any,
  w1_trellis: Any,
  w1_suh: Any,
  w1_svh: Any,
  k2_w1: int,
  w3_trellis: Any,
  w3_suh: Any,
  w3_svh: Any,
  k2_w3: int,
  w2_trellis: Any,
  w2_suh: Any,
  w2_svh: Any,
  k2_w2: int,
  *,
  weight: Any = None,
  swiglu_limit: float = DSV41_SWIGLU_LIMIT,
  inter_dim: int = DSV41_MOE_INTER_DIM,
  dim: int = DSV41_DIM,
  nt: bool = False,
) -> Any:
  """TinyGrad launcher for one fused DSV4.1 SwiGLU expert with arbitrary mixed `(k2_w1, k2_w3, k2_w2)`."""
  _require_tinygrad()
  dev = str(w1_trellis.device)
  n_tok = int(x.numel()) // dim
  assert int(x.numel()) == n_tok * dim and 1 <= n_tok <= 8
  in_fp16 = (x.dtype == dtypes.float16)
  xf = _ensure_contig(x, dtypes.float16 if in_fp16 else dtypes.float32).reshape(n_tok, dim)
  has_w = weight is not None
  p1_src, p1_gs, p1_ls, p1_kn = gen_dsv41_moe_w1w3_swiglu(
    k2_w1, k2_w3, n_tok, inter_dim=inter_dim, dim=dim,
    swiglu_limit=swiglu_limit, in_fp16=in_fp16, with_weight=has_w, nt=nt,
  )
  reads1 = [
    xf,
    w1_trellis, _ensure_contig(w1_suh, dtypes.float16), _ensure_contig(w1_svh, dtypes.float16),
    w3_trellis, _ensure_contig(w3_suh, dtypes.float16), _ensure_contig(w3_svh, dtypes.float16),
  ]
  if has_w:
    reads1.append(_ensure_contig(weight, dtypes.float32).reshape(n_tok))
  mid = _launch_hip_ex([((n_tok, inter_dim), dtypes.float16)], (), tuple(reads1), (), dev, p1_kn, p1_src, p1_gs, p1_ls)[0]

  p2_src, p2_gs, p2_ls, p2_kn = gen_dsv41_moe_w2(k2_w2, n_tok, dim=dim, inter_dim=inter_dim, add_into=False, nt=nt)
  out = _launch_hip_ex(
    [((n_tok, dim), dtypes.float32)], (),
    (mid, w2_trellis, _ensure_contig(w2_suh, dtypes.float16), _ensure_contig(w2_svh, dtypes.float16)),
    (), dev, p2_kn, p2_src, p2_gs, p2_ls,
  )[0]
  return out


# =============================================================================
# FAMILY 3: `hc_split_sinkhorn` (4x4 Sinkhorn-Knopp, 20 iters, eps=1e-6)
# =============================================================================
@functools.cache
def gen_hc_split_sinkhorn(
  n_tokens: int,
  *,
  hc_mult: int = DSV41_HC_MULT,
  sinkhorn_iters: int = DSV41_HC_SINKHORN_ITERS,
  eps: float = DSV41_HC_EPS,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Zero-LDS Wave32 `hc_split_sinkhorn` matching `ref/inference/kernel.py` bit-for-bit (`<1e-6` diff).

  1 thread per token (32 tokens/Wave32, `ceil(N/32)` WGs), 0 LDS, 0 barriers, ~24 VGPRs, 0 spills!
  """
  assert n_tokens >= 1 and hc_mult >= 1 and sinkhorn_iters >= 1
  mix_hc = (2 + hc_mult) * hc_mult
  n_wg = (n_tokens + 31) // 32
  eps_lit = f"{float(eps):.9e}f"
  kname = f"hc_split_sinkhorn_n{n_tokens}_hc{hc_mult}_it{sinkhorn_iters}"

  src = _HIP_COMMON + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base) {{
  const int i = bid_x() * 32 + tid_x();
  if (i >= {n_tokens}) return;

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

  // Iteration 0 column normalization: comb / (comb.sum(-2) + eps)
  #pragma unroll
  for (int k = 0; k < {hc_mult}; k++) {{
    float csum = 0.0f;
    #pragma unroll
    for (int j = 0; j < {hc_mult}; j++) csum += c[j][k];
    const float inv_cs = 1.0f / (csum + {eps_lit});
    #pragma unroll
    for (int j = 0; j < {hc_mult}; j++) c[j][k] *= inv_cs;
  }}

  // Remaining (sinkhorn_iters - 1) row + col normalizations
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
  return src, (n_wg, 1, 1), (32, 1, 1), kname


def hc_split_sinkhorn(
  mixes: Any,
  hc_scale: Any,
  hc_base: Any,
  hc_mult: int = DSV41_HC_MULT,
  sinkhorn_iters: int = DSV41_HC_SINKHORN_ITERS,
  eps: float = DSV41_HC_EPS,
) -> tuple[Any, Any, Any]:
  """TinyGrad launcher for `hc_split_sinkhorn` matching `ref/inference/kernel.py`."""
  _require_tinygrad()
  B, S, mix_hc = (int(x) for x in mixes.shape)
  assert mix_hc == (2 + hc_mult) * hc_mult
  N = B * S
  mf = _ensure_contig(mixes, dtypes.float32).reshape(N, mix_hc)
  sf = _ensure_contig(hc_scale, dtypes.float32).reshape(3)
  bf = _ensure_contig(hc_base, dtypes.float32).reshape(mix_hc)
  src, gs, ls, kn = gen_hc_split_sinkhorn(N, hc_mult=hc_mult, sinkhorn_iters=sinkhorn_iters, eps=eps)
  pre, post, comb = _launch_hip_ex(
    [((N, hc_mult), dtypes.float32), ((N, hc_mult), dtypes.float32), ((N, hc_mult, hc_mult), dtypes.float32)],
    (), (mf, sf, bf), (), str(mf.device), kn, src, gs, ls,
  )
  return pre.reshape(B, S, hc_mult), post.reshape(B, S, hc_mult), comb.reshape(B, S, hc_mult, hc_mult)


# =============================================================================
# FAMILY 4: `csa2_sparse_attn` (H=64, Hkv=1, D=512, topk<=640, attn_sink[64])
# =============================================================================
@functools.cache
def gen_csa2_sparse_attn(
  B: int,
  M: int,
  N: int,
  topk: int,
  *,
  H: int = DSV41_N_HEADS,
  D: int = DSV41_HEAD_DIM,
  softmax_scale: float | None = None,
  split_c: int = 1,
  io_fp16: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """RDNA3/RDNA4 Wave32 CSA2 Sparse Attention kernel (matches `ref/inference/kernel.py` `sparse_attn`).

  - `H=64` Q heads (8 waves/WG x 1 head/wave -> `H/8 = 8` WGs per query), `Hkv=1` shared KV head, `D=512`.
  - Cooperatively loads 4 KV vectors (4 x 512 fp32 = 8 KiB LDS) per outer step, shared across all 8 heads!
  - `-1` (or `< 0 || >= N`) slots masked out cleanly; all-`-1` rows produce exact 0.0 (no NaN!).
  - When `split_c == 1`: fuses `attn_sink[H]` + normalization directly into `o [B, M, H, D]` (1 launch!).
  - When `split_c > 1`: writes `part_o [B, M, H, C, D]` + `part_ml [B, M, H, C, 2]` for `gen_csa2_sparse_attn_combine`.
  """
  assert B >= 1 and M >= 1 and N >= 1 and topk >= 0 and H % 8 == 0 and D == 512 and split_c >= 1
  sc = (D ** -0.5) if softmax_scale is None else float(softmax_scale)
  io_ct = "half" if io_fp16 else "float"
  n_hgrp = H // 8
  kname = f"csa2_sparse_attn_B{B}_M{M}_N{N}_K{topk}_H{H}_C{split_c}_{'f16' if io_fp16 else 'f32'}"

  if io_fp16:
    q_load = """#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int d0 = g * 128 + lane * 4;
    q_reg[g * 4 + 0] = (float)q_ptr[d0 + 0]; q_reg[g * 4 + 1] = (float)q_ptr[d0 + 1];
    q_reg[g * 4 + 2] = (float)q_ptr[d0 + 2]; q_reg[g * 4 + 3] = (float)q_ptr[d0 + 3];
  }"""
    kv_load_lds = f"""if (idx_j >= 0 && idx_j < {N}) {{
        const half* src_k = kv_b + (size_t)idx_j * 512u + (size_t)ld_d;
        kv_lds[j][ld_d + 0] = (float)src_k[0]; kv_lds[j][ld_d + 1] = (float)src_k[1];
      }}"""
    store_c1 = """#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int d0 = g * 128 + lane * 4;
    h2_t* dst = (h2_t*)(o_out + o_base + (size_t)d0);
    dst[0] = pack_f2_h2(o_acc[g * 4 + 0] * inv_l, o_acc[g * 4 + 1] * inv_l);
    dst[1] = pack_f2_h2(o_acc[g * 4 + 2] * inv_l, o_acc[g * 4 + 3] * inv_l);
  }"""
  else:
    q_load = """#pragma unroll
  for (int g = 0; g < 4; g++) {
    const float4 qv = *((const float4*)(q_ptr + g * 128 + lane * 4));
    q_reg[g * 4 + 0] = qv.x; q_reg[g * 4 + 1] = qv.y;
    q_reg[g * 4 + 2] = qv.z; q_reg[g * 4 + 3] = qv.w;
  }"""
    kv_load_lds = f"""if (idx_j >= 0 && idx_j < {N}) {{
        const float* src_k = kv_b + (size_t)idx_j * 512u + (size_t)ld_d;
        kv_lds[j][ld_d + 0] = src_k[0]; kv_lds[j][ld_d + 1] = src_k[1];
      }}"""
    store_c1 = """#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int d0 = g * 128 + lane * 4;
    *((float4*)(o_out + o_base + (size_t)d0)) = (float4){
      o_acc[g * 4 + 0] * inv_l, o_acc[g * 4 + 1] * inv_l,
      o_acc[g * 4 + 2] * inv_l, o_acc[g * 4 + 3] * inv_l,
    };
  }"""

  if split_c == 1:
    sig_out = f"    {io_ct}* __restrict__ o_out,\n"
    sink_param = "    const float* __restrict__ attn_sink,\n"
    epilogue = f"""  const float sink_v = attn_sink[h];
  const float m_fin = (l_reg > 0.0f) ? ((m_reg > sink_v) ? m_reg : sink_v) : sink_v;
  const float alpha = (l_reg > 0.0f) ? exact_expf(m_reg - m_fin) : 0.0f;
  const float denom = l_reg * alpha + exact_expf(sink_v - m_fin);
  const float inv_l = (l_reg > 0.0f && denom > 0.0f) ? (alpha / denom) : 0.0f;
  const size_t o_base = (((size_t)b * {M}u + (size_t)m) * {H}u + (size_t)h) * 512u;
  {store_c1}"""
  else:
    sig_out = "    float* __restrict__ part_o,\n    float* __restrict__ part_ml,\n"
    sink_param = ""
    epilogue = f"""  const size_t ml_base = ((((size_t)b * {M}u + (size_t)m) * {H}u + (size_t)h) * {split_c}u + (size_t)cs) * 2u;
  if (lane == 0) {{ part_ml[ml_base + 0] = m_reg; part_ml[ml_base + 1] = l_reg; }}
  const size_t po_base = ((((size_t)b * {M}u + (size_t)m) * {H}u + (size_t)h) * {split_c}u + (size_t)cs) * 512u;
  #pragma unroll
  for (int g = 0; g < 4; g++) {{
    const int d0 = g * 128 + lane * 4;
    *((float4*)(part_o + po_base + (size_t)d0)) = (float4){{
      o_acc[g * 4 + 0], o_acc[g * 4 + 1], o_acc[g * 4 + 2], o_acc[g * 4 + 3],
    }};
  }}"""

  n_blks = (topk + 3) // 4
  src = _HIP_COMMON + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
{sig_out}    const {io_ct}* __restrict__ q,
    const {io_ct}* __restrict__ kv,
{sink_param}    const int* __restrict__ topk_idxs) {{
  SHARED_MEM float kv_lds[4][512];  // 8,192 B (shared across 8 Q heads!)
  SHARED_MEM int   idx_lds[4];

  const int h_grp = bid_x();
  const int cs    = bid_y();
  const int bm    = bid_z();
  const int b     = bm / {M};
  const int m     = bm % {M};
  const int lane  = tid_x();
  const int wave  = WAVE_UNIFORM(tid_y());
  const int tid   = wave * 32 + lane;
  const int h     = h_grp * 8 + wave;
  const int ld_d  = tid * 2;  // 256 threads x 2 floats = 512 dims per KV row

  const {io_ct}* q_ptr = q + (((size_t)b * {M}u + (size_t)m) * {H}u + (size_t)h) * 512u;
  float q_reg[16];
  {q_load}

  float o_acc[16] = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
  float m_reg = -1.0e30f;
  float l_reg = 0.0f;

  const int* idx_row = topk_idxs + ((size_t)b * {M}u + (size_t)m) * {topk}u;
  const {io_ct}* kv_b = kv + (size_t)b * {N}u * 512u;

  #pragma nounroll
  for (int blk = cs; blk < {n_blks}; blk += {split_c}) {{
    const int s0 = blk * 4;
    if (tid < 4) {{
      const int sp = s0 + tid;
      idx_lds[tid] = (sp < {topk}) ? idx_row[sp] : -1;
    }}
    WG_BARRIER();

    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      const int idx_j = WAVE_UNIFORM(idx_lds[j]);
      {kv_load_lds}
    }}
    WG_BARRIER();

    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      const int idx_j = WAVE_UNIFORM(idx_lds[j]);
      if (idx_j >= 0 && idx_j < {N}) {{
        float dot = 0.0f;
        float kv_v[16];
        #pragma unroll
        for (int g = 0; g < 4; g++) {{
          const float4 kv4 = *((const float4*)(&kv_lds[j][g * 128 + lane * 4]));
          kv_v[g * 4 + 0] = kv4.x; kv_v[g * 4 + 1] = kv4.y;
          kv_v[g * 4 + 2] = kv4.z; kv_v[g * 4 + 3] = kv4.w;
          dot += q_reg[g * 4 + 0] * kv4.x + q_reg[g * 4 + 1] * kv4.y
               + q_reg[g * 4 + 2] * kv4.z + q_reg[g * 4 + 3] * kv4.w;
        }}
        dot = wave32_sum_f32(dot) * {sc:.10e}f;
        const float m_new = (dot > m_reg) ? dot : m_reg;
        const float alpha = (l_reg > 0.0f) ? exact_expf(m_reg - m_new) : 0.0f;
        const float pv    = exact_expf(dot - m_new);
        #pragma unroll
        for (int i = 0; i < 16; i++) o_acc[i] = o_acc[i] * alpha + pv * kv_v[i];
        m_reg = m_new;
        l_reg = l_reg * alpha + pv;
      }}
    }}
    WG_BARRIER();
  }}

{epilogue}
}}
"""
  return src, (n_hgrp, split_c, B * M), (32, 8, 1), kname


@functools.cache
def gen_csa2_sparse_attn_combine(
  B: int,
  M: int,
  split_c: int,
  *,
  H: int = DSV41_N_HEADS,
  D: int = DSV41_HEAD_DIM,
  out_fp16: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Stage-2 Split-K combine + `attn_sink[H]` merge for `csa2_sparse_attn` (0 LDS, 0 spills)."""
  assert B >= 1 and M >= 1 and split_c >= 1 and D == 512
  out_ct = "half" if out_fp16 else "float"
  kname = f"csa2_sparse_attn_comb_B{B}_M{M}_H{H}_C{split_c}_{'f16' if out_fp16 else 'f32'}"
  if out_fp16:
    store_code = """#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int d0 = g * 128 + lane * 4;
    h2_t* dst = (h2_t*)(o_out + out_base + (size_t)d0);
    dst[0] = pack_f2_h2(o_tot[g * 4 + 0] * inv_l, o_tot[g * 4 + 1] * inv_l);
    dst[1] = pack_f2_h2(o_tot[g * 4 + 2] * inv_l, o_tot[g * 4 + 3] * inv_l);
  }"""
  else:
    store_code = """#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int d0 = g * 128 + lane * 4;
    *((float4*)(o_out + out_base + (size_t)d0)) = (float4){
      o_tot[g * 4 + 0] * inv_l, o_tot[g * 4 + 1] * inv_l,
      o_tot[g * 4 + 2] * inv_l, o_tot[g * 4 + 3] * inv_l,
    };
  }"""

  src = _HIP_COMMON + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    {out_ct}* __restrict__ o_out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ attn_sink) {{
  const int h    = bid_x();
  const int m    = bid_y();
  const int b    = bid_z();
  const int lane = tid_x();

  const size_t ml_base = (((size_t)b * {M}u + (size_t)m) * {H}u + (size_t)h) * {split_c}u * 2u;
  const size_t po_base = (((size_t)b * {M}u + (size_t)m) * {H}u + (size_t)h) * {split_c}u * 512u;

  const float sink_v = attn_sink[h];
  float m_max = sink_v;
  int any_valid = 0;
  for (int c = 0; c < {split_c}; c++) {{
    const float lc = part_ml[ml_base + (size_t)c * 2u + 1u];
    if (lc > 0.0f) {{
      any_valid = 1;
      const float mc = part_ml[ml_base + (size_t)c * 2u + 0u];
      if (mc > m_max) m_max = mc;
    }}
  }}

  float l_tot = exact_expf(sink_v - m_max);
  float o_tot[16] = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
  for (int c = 0; c < {split_c}; c++) {{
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
  const size_t out_base = (((size_t)b * {M}u + (size_t)m) * {H}u + (size_t)h) * 512u;
  {store_code}
}}
"""
  return src, (H, M, B), (32, 1, 1), kname


def csa2_sparse_attn(
  q: Any,
  kv: Any,
  attn_sink: Any,
  topk_idxs: Any,
  softmax_scale: float | None = None,
  *,
  split_c: int | None = None,
) -> Any:
  """TinyGrad launcher for `csa2_sparse_attn` (`H=64, Hkv=1, D=512, attn_sink[64]`)."""
  _require_tinygrad()
  B, M, H, D = (int(s) for s in q.shape)
  N = int(kv.shape[1])
  topk = int(topk_idxs.shape[2])
  io_fp16 = (q.dtype == dtypes.float16)
  dt = dtypes.float16 if io_fp16 else dtypes.float32
  qf = _ensure_contig(q, dt)
  kvf = _ensure_contig(kv, dt)
  sf = _ensure_contig(attn_sink, dtypes.float32).reshape(H)
  idxf = _ensure_contig(topk_idxs, dtypes.int32)
  dev = str(qf.device)
  C = (4 if (M == 1 and topk >= 64) else 1) if split_c is None else max(1, int(split_c))

  if C == 1:
    src, gs, ls, kn = gen_csa2_sparse_attn(B, M, N, topk, H=H, D=D, softmax_scale=softmax_scale, split_c=1, io_fp16=io_fp16)
    return _launch_hip_ex([((B, M, H, D), dt)], (), (qf, kvf, sf, idxf), (), dev, kn, src, gs, ls)[0]

  p_src, p_gs, p_ls, p_kn = gen_csa2_sparse_attn(B, M, N, topk, H=H, D=D, softmax_scale=softmax_scale, split_c=C, io_fp16=io_fp16)
  part_o, part_ml = _launch_hip_ex(
    [((B, M, H, C, D), dtypes.float32), ((B, M, H, C, 2), dtypes.float32)],
    (), (qf, kvf, idxf), (), dev, p_kn, p_src, p_gs, p_ls,
  )
  c_src, c_gs, c_ls, c_kn = gen_csa2_sparse_attn_combine(B, M, C, H=H, D=D, out_fp16=io_fp16)
  return _launch_hip_ex([((B, M, H, D), dt)], (), (part_o, part_ml, sf), (), dev, c_kn, c_src, c_gs, c_ls)[0]


# =============================================================================
# FAMILY 5: `csa2_indexer_score` (32 heads x 128 dim, sum_h(relu(q_h . k_t) * w_h))
# =============================================================================
@functools.cache
def gen_csa2_indexer_score(
  B: int,
  M: int,
  N: int,
  *,
  H: int = DSV41_INDEX_N_HEADS,
  D: int = DSV41_INDEX_HEAD_DIM,
  in_fp16: bool = True,
  kv_per_wg: int = 32,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """RDNA3/RDNA4 Wave32 CSA2 Indexer score kernel: `scores[b,m,t] = sum_h(relu(q[b,m,h] . k[b,t]) * w[b,m,h])`.

  Loads all `H=32` Q heads (`32 x 128` = 16 KiB fp32 LDS) + `w[32]` ONCE per WG, then 8 waves each
  score `kv_per_wg / 8` (= 4) KV positions with 32x register reuse of `k[b, t]`! 0 spills!
  """
  assert B >= 1 and M >= 1 and N >= 1 and H == 32 and D == 128 and kv_per_wg % 8 == 0
  in_ct = "half" if in_fp16 else "float"
  n_wg_x = (N + kv_per_wg - 1) // kv_per_wg
  t_per_wave = kv_per_wg // 8
  kname = f"csa2_indexer_score_B{B}_M{M}_N{N}_H{H}_D{D}_{'f16' if in_fp16 else 'f32'}"

  if in_fp16:
    load_q = """#pragma unroll
  for (int h = 0; h < 4; h++) {
    const int hh = wave * 4 + h;
    const half* qp = q_base + (size_t)hh * 128u + (size_t)(lane * 4);
    q_lds[hh][lane * 4 + 0] = (float)qp[0]; q_lds[hh][lane * 4 + 1] = (float)qp[1];
    q_lds[hh][lane * 4 + 2] = (float)qp[2]; q_lds[hh][lane * 4 + 3] = (float)qp[3];
  }"""
    load_k = """const half* kp = k_base + (size_t)t_pos * 128u + (size_t)(lane * 4);
      const float4 kv = (float4){(float)kp[0], (float)kp[1], (float)kp[2], (float)kp[3]};"""
  else:
    load_q = """#pragma unroll
  for (int h = 0; h < 4; h++) {
    const int hh = wave * 4 + h;
    const float4 qv = *((const float4*)(q_base + (size_t)hh * 128u + (size_t)(lane * 4)));
    *((float4*)(&q_lds[hh][lane * 4])) = qv;
  }"""
    load_k = """const float4 kv = *((const float4*)(k_base + (size_t)t_pos * 128u + (size_t)(lane * 4)));"""

  src = _HIP_COMMON + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ scores_out,
    const {in_ct}* __restrict__ q,
    const {in_ct}* __restrict__ k,
    const float* __restrict__ w) {{
  SHARED_MEM float q_lds[32][128];  // 16,384 B
  SHARED_MEM float w_lds[32];       // 128 B

  const int kv_blk = bid_x();
  const int m      = bid_y();
  const int b      = bid_z();
  const int lane   = tid_x();
  const int wave   = WAVE_UNIFORM(tid_y());

  const {in_ct}* q_base = q + ((size_t)b * {M}u + (size_t)m) * 4096u;
  const float*   w_base = w + ((size_t)b * {M}u + (size_t)m) * 32u;
  {load_q}
  if (wave == 0) w_lds[lane] = w_base[lane];
  WG_BARRIER();

  const {in_ct}* k_base = k + (size_t)b * {N}u * 128u;
  float* sc_row = scores_out + ((size_t)b * {M}u + (size_t)m) * {N}u;

  #pragma unroll
  for (int it = 0; it < {t_per_wave}; it++) {{
    const int t_pos = kv_blk * {kv_per_wg} + wave * {t_per_wave} + it;
    if (t_pos < {N}) {{
      {load_k}
      float acc = 0.0f;
      #pragma unroll 4
      for (int h = 0; h < 32; h++) {{
        const float4 qv = *((const float4*)(&q_lds[h][lane * 4]));
        const float dot = wave32_sum_f32(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
        if (dot > 0.0f) acc += dot * w_lds[h];
      }}
      if (lane == 0) sc_row[t_pos] = acc;
    }}
  }}
}}
"""
  return src, (n_wg_x, M, B), (32, 8, 1), kname


def csa2_indexer_score(q: Any, k: Any, w: Any) -> Any:
  """TinyGrad launcher for `csa2_indexer_score` (`[B, M, 32, 128]`, `[B, N, 128]`, `[B, M, 32]` -> `[B, M, N]` fp32)."""
  _require_tinygrad()
  B, M, H, D = (int(s) for s in q.shape)
  N = int(k.shape[1])
  in_fp16 = (q.dtype == dtypes.float16)
  dt = dtypes.float16 if in_fp16 else dtypes.float32
  qf = _ensure_contig(q, dt)
  kf = _ensure_contig(k, dt)
  wf = _ensure_contig(w, dtypes.float32)
  src, gs, ls, kn = gen_csa2_indexer_score(B, M, N, H=H, D=D, in_fp16=in_fp16)
  return _launch_hip_ex([((B, M, N), dtypes.float32)], (), (qf, kf, wf), (), str(qf.device), kn, src, gs, ls)[0]


# =============================================================================
# NumPy CPU Reference Implementations (Bit-Exact Ground Truth)
# =============================================================================
@functools.cache
def _mul1_lut_np() -> Any:
  """Exact 65,536-entry `mul1` (`0x83DCD12D`) FP16 codebook LUT (returned as float32 array)."""
  _require_numpy()
  states = np.arange(65536, dtype=np.uint32)
  prod = (states * np.uint32(MUL1_CONST)).astype(np.uint32)
  bsum = (
    (prod & np.uint32(0xFF))
    + ((prod >> np.uint32(8)) & np.uint32(0xFF))
    + ((prod >> np.uint32(16)) & np.uint32(0xFF))
    + ((prod >> np.uint32(24)) & np.uint32(0xFF))
  )
  h_u16 = (np.uint16(0x6400) + bsum.astype(np.uint16))
  h_f16 = h_u16.view(np.float16).astype(np.float32)
  k_inv = np.uint16(MUL1_K_INV_U16).view(np.float16).astype(np.float32)
  k_bias = np.uint16(MUL1_K_BIAS_U16).view(np.float16).astype(np.float32)
  # Match hardware FP16 FMA: single rounding from exact product + bias to binary16
  val_f16 = (h_f16 * k_inv + k_bias).astype(np.float16)
  return val_f16.astype(np.float32)


@functools.cache
def _had128_matrix_np() -> Any:
  """Exact orthonormal 128x128 Sylvester Walsh-Hadamard matrix (float32)."""
  _require_numpy()
  H = np.array([[1.0]], dtype=np.float64)
  for _ in range(7):
    H = np.block([[H, H], [H, -H]])
  return (H / math.sqrt(128.0)).astype(np.float32)


@functools.cache
def _exl3_tile_coords_np() -> tuple[Any, Any]:
  """Return `(rows[256], cols[256])` mapping linear trellis index `idx = lane*8 + j` -> `(r, c)` in 16x16 tile."""
  _require_numpy()
  rows = np.empty(256, dtype=np.int32)
  cols = np.empty(256, dtype=np.int32)
  for lane in range(32):
    q = lane & 3
    c0 = lane >> 2
    coords = (
      (2 * q,     c0),     (2 * q + 1, c0),     (2 * q + 8, c0),     (2 * q + 9, c0),
      (2 * q,     c0 + 8), (2 * q + 1, c0 + 8), (2 * q + 8, c0 + 8), (2 * q + 9, c0 + 8),
    )
    for j, (r, c) in enumerate(coords):
      rows[lane * 8 + j] = r
      cols[lane * 8 + j] = c
  return rows, cols


def exl3_decode_tile_ref(tile_u16: Any, k_half: int) -> Any:
  """Decode one 16x16 EXL3 `mul1` trellis tile (`[8*k_half]` int16/uint16) -> `[16, 16]` float32.

  Uses the exact universal `exl3_dq.cuh` MSB-first ring formula for ALL `k_half in SUPPORTED_K2`.
  """
  _require_numpy()
  k2 = validate_k2(k_half)
  arr = np.asarray(tile_u16).view(np.uint16).reshape(-1)
  assert arr.size == 8 * k2, f"Expected {8 * k2} uint16s for k_half={k2}, got {arr.size}"
  u32 = arr.view(np.uint32)  # little-endian pairs of uint16 -> 4*k2 uint32s
  n_bits = 128 * k2
  # Unpack MSB-first bits per uint32 word (matches __funnelshift_r / alignbit stream order)
  shifts = np.arange(31, -1, -1, dtype=np.uint32)
  bits = ((u32[:, None] >> shifts[None, :]) & np.uint32(1)).reshape(n_bits)
  idx = np.arange(256, dtype=np.int64)
  end_bits = ((idx + 1) * k2) // 2  # exact for both integer & half-integer K!
  offsets = np.arange(-16, 0, dtype=np.int64)
  bit_pos = (end_bits[:, None] + offsets[None, :]) % n_bits
  weights16 = (1 << np.arange(15, -1, -1, dtype=np.uint32)).astype(np.uint32)
  states = (bits[bit_pos] * weights16[None, :]).sum(axis=1)
  vals = _mul1_lut_np()[states]
  rows, cols = _exl3_tile_coords_np()
  out = np.empty((16, 16), dtype=np.float32)
  out[rows, cols] = vals
  return out


def exl3_dequant_ref(trellis: Any, suh: Any, svh: Any, k_half: int) -> Any:
  """Exact NumPy reference dequantization of an EXL3 `mul1` matrix.

  Inputs:
    trellis : `[in_features // 16, out_features // 16, 8 * k_half]` int16 or uint16
    suh     : `[in_features]` fp16/fp32 (input Hadamard sign/scale vector)
    svh     : `[out_features]` fp16/fp32 (output Hadamard sign/scale vector)
    k_half  : `int(round(2 * K))` in `{2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}`
  Returns:
    W       : `[in_features, out_features]` float32 such that `y = x @ W`.
              (`W = diag(suh) @ H_128 @ inner @ H_128 @ diag(svh)`).
  """
  _require_numpy()
  k2 = validate_k2(k_half)
  tr = np.asarray(trellis)
  assert tr.ndim == 3 and tr.shape[2] == 8 * k2, f"Expected [in/16, out/16, {8 * k2}], got {tr.shape}"
  kt, nt, _ = tr.shape
  in_f, out_f = kt * 16, nt * 16
  assert in_f % 128 == 0 and out_f % 128 == 0, f"EXL3 H_128 requires dims divisible by 128, got ({in_f}, {out_f})"

  # Vectorized tile decode across ALL (kt, nt) tiles simultaneously!
  u32 = tr.view(np.uint16).reshape(kt * nt, 8 * k2).view(np.uint32)  # [T_tot, 4*k2]
  n_bits = 128 * k2
  shifts = np.arange(31, -1, -1, dtype=np.uint32)
  bits = ((u32[:, :, None] >> shifts[None, None, :]) & np.uint32(1)).reshape(kt * nt, n_bits)
  idx = np.arange(256, dtype=np.int64)
  end_bits = ((idx + 1) * k2) // 2
  offsets = np.arange(-16, 0, dtype=np.int64)
  bit_pos = (end_bits[:, None] + offsets[None, :]) % n_bits  # [256, 16]
  weights16 = (1 << np.arange(15, -1, -1, dtype=np.uint32)).astype(np.uint32)
  states = (bits[:, bit_pos] * weights16[None, None, :]).sum(axis=-1)  # [T_tot, 256]
  vals = _mul1_lut_np()[states]  # [T_tot, 256]

  rows, cols = _exl3_tile_coords_np()
  tiles = np.empty((kt * nt, 16, 16), dtype=np.float32)
  tiles[:, rows, cols] = vals
  inner = tiles.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(in_f, out_f)

  # Apply orthonormal H_128 along both axes + diag(suh) / diag(svh)
  H = _had128_matrix_np()
  W = np.einsum("ij,bjc->bic", H, inner.reshape(in_f // 128, 128, out_f)).reshape(in_f, out_f)
  W = np.einsum("akj,jl->akl", W.reshape(in_f, out_f // 128, 128), H).reshape(in_f, out_f)
  suh_f = np.asarray(suh, dtype=np.float32).reshape(in_f)
  svh_f = np.asarray(svh, dtype=np.float32).reshape(out_f)
  return (suh_f[:, None] * W) * svh_f[None, :]


def exl3_matmul_ref(x: Any, trellis: Any, suh: Any, svh: Any, k_half: int) -> Any:
  """Reference `y = x @ exl3_dequant_ref(trellis, suh, svh, k_half)`."""
  _require_numpy()
  W = exl3_dequant_ref(trellis, suh, svh, k_half)
  return np.asarray(x, dtype=np.float32) @ W


def dsv41_moe_expert_swiglu_ref(
  x: Any,
  w1_trellis: Any, w1_suh: Any, w1_svh: Any, k2_w1: int,
  w3_trellis: Any, w3_suh: Any, w3_svh: Any, k2_w3: int,
  w2_trellis: Any, w2_suh: Any, w2_svh: Any, k2_w2: int,
  *,
  weight: Any = None,
  swiglu_limit: float = DSV41_SWIGLU_LIMIT,
) -> Any:
  """Exact NumPy reference matching `ref/inference/model.py` `Expert.forward` with mixed `(k2_w1, k2_w3, k2_w2)`."""
  _require_numpy()
  xf = np.asarray(x, dtype=np.float32)
  gate = exl3_matmul_ref(xf, w1_trellis, w1_suh, w1_svh, k2_w1)
  up = exl3_matmul_ref(xf, w3_trellis, w3_suh, w3_svh, k2_w3)
  if swiglu_limit > 0.0:
    up = np.clip(up, -swiglu_limit, swiglu_limit)
    gate = np.minimum(gate, swiglu_limit)
  silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -80.0, 80.0)))
  mid = silu_gate * up
  if weight is not None:
    mid = mid * np.asarray(weight, dtype=np.float32)
  return exl3_matmul_ref(mid, w2_trellis, w2_suh, w2_svh, k2_w2)


def gate_sqrtsoftplus_ref(
  x: Any,
  weight: Any,
  bias: Any,
  *,
  topk: int = DSV41_N_ACTIVATED_EXPERTS,
  gate_temp: float = 1.0,
  norm_topk_prob: bool = True,
  route_scale: float = DSV41_ROUTE_SCALE,
) -> tuple[Any, Any]:
  """Exact NumPy reference matching `ref/inference/model.py` `Gate.forward` (`sqrtsoftplus`)."""
  _require_numpy()
  logits = (np.asarray(x, dtype=np.float32) @ np.asarray(weight, dtype=np.float32).T) / float(gate_temp)
  # Numerically stable softplus: max(z, 0) + log1p(exp(-|z|))
  sp = np.maximum(logits, 0.0) + np.log1p(np.exp(-np.abs(logits)))
  scores = np.sqrt(sp)
  biased = scores + np.asarray(bias, dtype=np.float32)
  indices = np.argpartition(-biased, topk - 1, axis=-1)[..., :topk]
  row_idx = np.arange(scores.shape[0])[:, None]
  order = np.argsort(-biased[row_idx, indices], axis=-1)
  indices = indices[row_idx, order]
  weights = scores[row_idx, indices]
  if norm_topk_prob and topk > 1:
    weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
  weights = weights * float(route_scale)
  return weights.astype(np.float32), indices.astype(np.int32)


def hc_split_sinkhorn_ref(
  mixes: Any,
  hc_scale: Any,
  hc_base: Any,
  hc_mult: int = DSV41_HC_MULT,
  sinkhorn_iters: int = DSV41_HC_SINKHORN_ITERS,
  eps: float = DSV41_HC_EPS,
) -> tuple[Any, Any, Any]:
  """Exact NumPy reference matching `ref/inference/kernel.py` `hc_split_sinkhorn`."""
  _require_numpy()
  mx = np.asarray(mixes, dtype=np.float32)
  sc = np.asarray(hc_scale, dtype=np.float32).reshape(3)
  bs = np.asarray(hc_base, dtype=np.float32).reshape((2 + hc_mult) * hc_mult)
  orig_shape = mx.shape[:-1]
  mx2 = mx.reshape(-1, (2 + hc_mult) * hc_mult)

  def _sig(z: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-z))

  pre = _sig(mx2[:, :hc_mult] * sc[0] + bs[:hc_mult]) + np.float32(eps)
  post = np.float32(2.0) * _sig(mx2[:, hc_mult : 2 * hc_mult] * sc[1] + bs[hc_mult : 2 * hc_mult])
  comb = (mx2[:, 2 * hc_mult :] * sc[2] + bs[2 * hc_mult :]).reshape(-1, hc_mult, hc_mult)

  # Iteration 0: row softmax + eps, then col normalize
  rmax = comb.max(axis=-1, keepdims=True)
  e = np.exp(comb - rmax)
  comb = e / e.sum(axis=-1, keepdims=True) + np.float32(eps)
  comb = comb / (comb.sum(axis=-2, keepdims=True) + np.float32(eps))

  for _ in range(sinkhorn_iters - 1):
    comb = comb / (comb.sum(axis=-1, keepdims=True) + np.float32(eps))
    comb = comb / (comb.sum(axis=-2, keepdims=True) + np.float32(eps))

  return (
    pre.astype(np.float32).reshape(*orig_shape, hc_mult),
    post.astype(np.float32).reshape(*orig_shape, hc_mult),
    comb.astype(np.float32).reshape(*orig_shape, hc_mult, hc_mult),
  )


def csa2_sparse_attn_ref(
  q: Any,
  kv: Any,
  attn_sink: Any,
  topk_idxs: Any,
  softmax_scale: float | None = None,
) -> Any:
  """Exact NumPy reference matching `ref/inference/kernel.py` `sparse_attn` (with `attn_sink` & `-1` mask)."""
  _require_numpy()
  qf = np.asarray(q, dtype=np.float32)
  kvf = np.asarray(kv, dtype=np.float32)
  sink = np.asarray(attn_sink, dtype=np.float32)
  idxs = np.asarray(topk_idxs, dtype=np.int32)
  B, M, H, D = qf.shape
  N = kvf.shape[1]
  topk = idxs.shape[2]
  sc = (D ** -0.5) if softmax_scale is None else float(softmax_scale)
  out = np.zeros((B, M, H, D), dtype=np.float32)

  for b in range(B):
    for m in range(M):
      row_idxs = idxs[b, m]
      valid = (row_idxs >= 0) & (row_idxs < N)
      if not np.any(valid):
        # All-(-1) row yields exact 0.0 (matching TileLang kernel's finite -1e30 bound convention)
        continue
      v_idxs = row_idxs[valid]
      k_sel = kvf[b, v_idxs]                        # [K_v, D]
      scores = (qf[b, m] @ k_sel.T) * sc            # [H, K_v]
      m_max = np.maximum(scores.max(axis=-1), sink) # [H]
      w = np.exp(scores - m_max[:, None])           # [H, K_v]
      denom = w.sum(axis=-1) + np.exp(sink - m_max) # [H]
      out[b, m] = (w @ k_sel) / denom[:, None]
  return out


def csa2_indexer_score_ref(q: Any, k: Any, w: Any) -> Any:
  """Exact NumPy reference matching `ref/inference/model.py` `Indexer` scoring: `sum_h(relu(q_h . k_t) * w_h)`."""
  _require_numpy()
  qf = np.asarray(q, dtype=np.float32)  # [B, M, H, D]
  kf = np.asarray(k, dtype=np.float32)  # [B, N, D]
  wf = np.asarray(w, dtype=np.float32)  # [B, M, H]
  dots = np.einsum("bmhd,bnd->bmhn", qf, kf)
  return (np.maximum(dots, 0.0) * wf[..., None]).sum(axis=2).astype(np.float32)


# =============================================================================
# Offline Clang++ Compile Audit (gfx1102, gfx1103, gfx1201)
# =============================================================================
def find_unwrapped_clang() -> str:
  env_cc = os.environ.get("HIP_CLANGXX")
  if env_cc and os.path.isfile(env_cc):
    return env_cc
  for pat in ("/nix/store/*clang-21*/bin/clang++", "/nix/store/*clang-2*/bin/clang++", "/nix/store/*clang-*/bin/clang++"):
    unwrapped = [p for p in sorted(glob.glob(pat)) if "wrapper" not in p]
    if unwrapped:
      return unwrapped[-1]
  return "clang++"


def compile_audit_kernel(src: str, kname: str, arch: str, clangxx: str) -> dict[str, Any]:
  with tempfile.TemporaryDirectory(prefix="dsv41_hip_") as td:
    hip_p = os.path.join(td, f"{kname}.hip")
    obj_p = os.path.join(td, f"{kname}.o")
    with open(hip_p, "w", encoding="utf-8") as f:
      f.write(src)
    cmd = [
      clangxx, "-x", "hip", f"--offload-arch={arch}", "--cuda-device-only",
      "-O3", "-nogpuinc", "-nogpulib",
      "-Rpass-analysis=kernel-resource-usage",
      "-c", "-o", obj_p, hip_p,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
      raise RuntimeError(f"Compile failed for {kname} on {arch}:\n{proc.stderr}")
    out = proc.stderr
    def _grab(pat: str, default: int = -1) -> int:
      m = re.search(pat, out)
      return int(m.group(1)) if m else default
    return {
      "kernel": kname,
      "arch": arch,
      "vgpr": _grab(r"VGPRs:\s*(\d+)"),
      "sgpr": _grab(r"TotalSGPRs:\s*(\d+)"),
      "lds": _grab(r"LDS Size \[bytes/block\]:\s*(\d+)"),
      "scratch": _grab(r"ScratchSize \[bytes/lane\]:\s*(\d+)"),
      "vgpr_spill": _grab(r"VGPRs Spill:\s*(\d+)"),
      "sgpr_spill": _grab(r"SGPRs Spill:\s*(\d+)"),
      "occ": _grab(r"Occupancy \[waves/SIMD\]:\s*(\d+)"),
      "dyn_stack": ("Dynamic Stack: True" in out),
    }


def run_compile_audit(archs: tuple[str, ...] = ("gfx1102", "gfx1103", "gfx1201")) -> list[dict[str, Any]]:
  clangxx = find_unwrapped_clang()
  print(f"Using clang++: {clangxx}")
  cases: list[tuple[str, tuple[str, tuple[int, int, int], tuple[int, int, int], str]]] = [
    ("had128_suh_T1", gen_exl3_had128_suh(1, 5120, in_fp16=True)),
    ("had128_suh_T5_z", gen_exl3_had128_suh(5, 5120, in_fp16=False, zero_out_features=2304)),
  ]
  for k2 in (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16):
    cases.append((f"exl3_gemv_k{k2}_T1", gen_exl3_gemv_mul1(k2, 1, 5120, 5120)))
  cases.extend([
    ("exl3_gemv_k3_T5", gen_exl3_gemv_mul1(3, 5, 2304, 5120)),
    ("exl3_gemv_k5_T8_sk2", gen_exl3_gemv_mul1(5, 8, 1280, 5120, k_splits=2)),
    ("exl3_gemv_k3_T16_wmma", gen_exl3_gemv_mul1(3, 16, 2304, 5120)),
    ("exl3_gemv_k12_T12_wmma", gen_exl3_gemv_mul1(12, 12, 5120, 5120)),
    ("moe_w1w3_k3_k4_T1", gen_dsv41_moe_w1w3_swiglu(3, 4, 1)),
    ("moe_w1w3_k2_k5_T5", gen_dsv41_moe_w1w3_swiglu(2, 5, 5)),
    ("moe_w2_k3_T1", gen_dsv41_moe_w2(3, 1)),
    ("moe_w2_k5_T5_add", gen_dsv41_moe_w2(5, 5, add_into=True)),
    ("moe_mixed_p1_s6", gen_dsv41_routed_moe_mixed_p1(6)),
    ("moe_mixed_p2_s6", gen_dsv41_routed_moe_mixed_p2(6)),
    ("moe_mixed_red_T5", gen_dsv41_routed_moe_reduce(5, 6)),
    ("hc_sinkhorn_N1", gen_hc_split_sinkhorn(1)),
    ("hc_sinkhorn_N64", gen_hc_split_sinkhorn(64)),
    ("csa2_attn_T1_C1", gen_csa2_sparse_attn(1, 1, 4096, 640, split_c=1, io_fp16=True)),
    ("csa2_attn_T1_C4", gen_csa2_sparse_attn(1, 1, 4096, 640, split_c=4, io_fp16=True)),
    ("csa2_attn_comb_C4", gen_csa2_sparse_attn_combine(1, 1, 4, out_fp16=True)),
    ("csa2_attn_T5_f32", gen_csa2_sparse_attn(1, 5, 4096, 640, split_c=1, io_fp16=False)),
    ("csa2_indexer_T1_f16", gen_csa2_indexer_score(1, 1, 2048, in_fp16=True)),
    ("csa2_indexer_T5_f32", gen_csa2_indexer_score(1, 5, 2048, in_fp16=False)),
  ])
  results: list[dict[str, Any]] = []
  print(f"{'Tag':<25} {'Arch':<8} {'VGPR':>5} {'SGPR':>5} {'LDS':>7} {'Scratch':>8} {'Spill(V/S)':>11} {'Occ':>4}")
  print("-" * 80)
  for tag, (src, _gs, _ls, kname) in cases:
    for arch in archs:
      r = compile_audit_kernel(src, kname, arch, clangxx)
      r["tag"] = tag
      results.append(r)
      print(
        f"{tag:<25} {arch:<8} {r['vgpr']:>5} {r['sgpr']:>5} {r['lds']:>7} "
        f"{r['scratch']:>8} {r['vgpr_spill']:>5}/{r['sgpr_spill']:<5} {r['occ']:>4}"
      )
      assert r["scratch"] == 0, f"SCRATCH SPILL on {tag} ({arch}): {r}"
      assert r["vgpr_spill"] == 0 and r["sgpr_spill"] == 0, f"REG SPILL on {tag} ({arch}): {r}"
      assert not r["dyn_stack"], f"DYNAMIC STACK on {tag} ({arch}): {r}"
  print(f"\nALL {len(results)} kernel builds passed with 0 errors and 0 scratch/register spills!")
  return results


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="DSV4.1 RDNA3/RDNA4 HIP Kernels Audit")
  ap.add_argument("--compile-audit", action="store_true", help="Compile-verify all HIP kernels with unwrapped clang++")
  ap.add_argument("--archs", default="gfx1102,gfx1103,gfx1201", help="Comma-separated AMDGPU archs")
  args = ap.parse_args()
  run_compile_audit(tuple(a.strip() for a in args.archs.split(",") if a.strip()))
