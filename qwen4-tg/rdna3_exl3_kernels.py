"""
Standalone RDNA3 (gfx1102 RX 7600S + gfx1103 Radeon 780M) Custom HIP Kernels for EXL3 (QTIP trellis + H_128).

Targets turboderp/Qwen4-35B-A3B-exl3:
  - 3.17bpw_h4_ng8 : K=3.0 (MoE), K=4.0 (lm_head), K=7.0 (GDN/Attn/SharedExp), mul1 codebook
  - 3.65bpw_h5_ng8 : K=3.5 (MoE), K=5.0 (lm_head), K=7.0 (GDN/Attn/SharedExp), mul1 codebook
  - 4.17bpw_h5_ng8 : K=4.0 (MoE), K=5.0 (lm_head), K=8.0 (GDN/Attn/SharedExp), mul1 codebook
  - Also supports K=6.0 for full integer+half coverage: K in {3, 3.5, 4, 5, 6, 7, 8}.

Key RDNA3 engineering:
  - Full-rate 7-op mul1 (cb=2, 0x83DCD12D) pair decoder:
      v_pk_mul_lo_u16 + v_mad_u32_u16 + v_sad_u8 + v_sad_hi_u8 + v_pk_fma_f16
      (3.5 full-rate VALU cycles/weight = 13.8 TB/s on gfx1102, 6.9 TB/s on gfx1103 -> 100% DRAM-bound, ZERO LUTs!)
  - Zero-LDS register-only Wave32 H_128 butterfly:
      4-elem local WHT + DPP(0xB1, 0x4E) + v_permlane16(xor4, xor8) + v_permlanex16(xor16)
  - Zero-LDS direct quad v_dot2_f32_f16 decode (EXL3 tile permutation naturally pairs consecutive K elements!)
  - Native 16x16x16 RDNA3 WMMA prefill with fused in-register trellis dequant + fused H_128 epilogue
  - Strictly 2 launches/layer for MoE decode (1 GU + 1 DN), >= 64 WGs on gfx1103 APU, slot_bound = max(n_slots, 8192).
"""
from __future__ import annotations

import functools
import os
from typing import Any

from tinygrad import Device, Tensor, dtypes
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp

SUPPORTED_K = (3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)
RDNA3_EXL3_APU_GU_Y = int(os.environ.get("RDNA3_EXL3_APU_GU_Y", "16"))  # 4 * 16 = 64 WGs (>=64 DPM rule)
RDNA3_EXL3_APU_DN_PAD_Y = int(os.environ.get("RDNA3_EXL3_APU_DN_PAD_Y", "4"))  # 16 * 4 = 64 WGs (>=64 DPM rule, 0 atomics)


def k_to_k2(K: int | float) -> int:
  k2 = int(round(float(K) * 2.0))
  assert abs(k2 / 2.0 - float(K)) < 1e-6 and k2 in (6, 7, 8, 10, 12, 14, 16), (
    f"Unsupported EXL3 bitrate K={K!r}; supported: {SUPPORTED_K}"
  )
  return k2


def k2_tag(k2: int) -> str:
  return f"{k2 // 2}p5" if (k2 & 1) else f"{k2 // 2}"


def trellis_u16_per_tile(K: int | float) -> int:
  return 8 * k_to_k2(K)


def trellis_bytes_per_tile(K: int | float) -> int:
  return 16 * k_to_k2(K)


def exl3_moe_slot_bytes(K: int | float, in_features: int = 2048, out_features: int = 512) -> int:
  """Locked [trellis | suh | svh] slot byte stride (1024B-aligned for K in {3, 3.5, 4}):
     K=3.0 -> 398,336 B (389 KiB), K=3.5 -> 463,872 B (453 KiB), K=4.0 -> 529,408 B (517 KiB)."""
  trellis_b = (in_features // 16) * (out_features // 16) * trellis_bytes_per_tile(K)
  return trellis_b + (in_features + out_features) * 2


# =============================================================================
# 1. Shared HIP Preamble: Full-Rate RDNA3 mul1 + Register-Only Wave32 H_128
# =============================================================================
_HIP_EXL3_COMMON = r"""
typedef long unsigned int size_t;
#define half _Float16
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);
#define DEVICE_FN __attribute__((device))
#define GLOBAL_FN extern "C" __attribute__((global))
#define SHARED_MEM __attribute__((shared, aligned(16)))
#define WAVE_UNIFORM(x) __builtin_amdgcn_readfirstlane(x)
#define WG_BARRIER() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)
#define WMMA_F16_F32 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
#define ATOMIC_ADD_F32(ptr, val) __builtin_amdgcn_global_atomic_fadd_f32((ptr), (val))

typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef half half2_v __attribute__((ext_vector_type(2)));
typedef half half4 __attribute__((ext_vector_type(4)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef half half16 __attribute__((ext_vector_type(16)));
typedef unsigned int u2_a4 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned int u4_a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef unsigned int h2_t;

static inline DEVICE_FN h2_t pack_f2_h2(float a, float b) {
  return ((unsigned int)__builtin_bit_cast(unsigned short, (half)a)) |
         (((unsigned int)__builtin_bit_cast(unsigned short, (half)b)) << 16u);
}

static inline DEVICE_FN float fdot2_u32(unsigned int a, unsigned int b, float c) {
  return __builtin_amdgcn_fdot2(
    __builtin_bit_cast(decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)), a),
    __builtin_bit_cast(decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)), b),
    c, false);
}

static inline DEVICE_FN float fast_silu(float x) {
  return x / (1.0f + __builtin_exp2f(-x * 1.4426950408889634f));
}

// 1-cycle register-only Wave32 XOR shuffles (ZERO LDS, ZERO ds_bpermute!)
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

// Full-rate RDNA3 mul1 (cb=2, 0x83DCD12D) pair decoder: 7 full-rate VALU ops / 2 weights (bit-exact!)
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

static inline DEVICE_FN unsigned int exl3_alignbit(unsigned int hi, unsigned int lo, unsigned int sh) {
  return __builtin_amdgcn_alignbit(hi, lo, sh);
}

static inline DEVICE_FN unsigned int exl3_fshift64(unsigned int lo, unsigned int hi, unsigned int sh) {
  unsigned long long v = (((unsigned long long)hi) << 32) | (unsigned long long)lo;
  return (unsigned int)(v >> sh);
}
"""


def _gen_exl3_dq_helper(k2: int, nt: bool = False) -> str:
  """Generate hoisted per-lane Exl3Meta + exl3_dq8_tile(tile_u32, m, out[4]) for K in {3, 3.5, 4, 5, 6, 7, 8}."""
  ld = (lambda p, idx: f"__builtin_nontemporal_load(({p}) + ({idx}))") if nt else (lambda p, idx: f"({p})[({idx})]")
  if k2 == 6:  # K = 3.0 (24 u32 / tile, 2 loads/lane)
    return f"""
struct Exl3Meta {{ unsigned int i0, i1, s0; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  int b1 = ((lane << 3) + 257) * 3;
  int b0 = b1 - 16, b2 = b1 + 21;
  int i0 = b0 >> 5; if (i0 >= 24) i0 -= 24;
  int i1 = (b2 - 1) >> 5; if (i1 >= 24) i1 -= 24;
  Exl3Meta m; m.i0 = (unsigned int)i0; m.i1 = (unsigned int)i1; m.s0 = (unsigned int)((-b2) & 31);
  return m;
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, h2_t out[4]) {{
  unsigned int a = {ld('ptr', 'm.i0')};
  unsigned int b = {ld('ptr', 'm.i1')};
  unsigned int t7 = exl3_alignbit(a, b, m.s0);
  unsigned int t3 = exl3_fshift64(b, a, m.s0 + 12u);
  out[0] = exl3_mul1_pair(t3 >> 9, t3 >> 6);
  out[1] = exl3_mul1_pair(t3 >> 3, t3);
  out[2] = exl3_mul1_pair(t7 >> 9, t7 >> 6);
  out[3] = exl3_mul1_pair(t7 >> 3, t7);
}}
"""
  if k2 == 7:  # K = 3.5 (28 u32 / tile, 4 loads/lane)
    return f"""
struct Exl3Meta {{ unsigned int lo7, hi7, s7, lo3, hi3, s3; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  int e7 = ((lane << 2) + 4) * 7 + 896;
  int e3 = e7 - 14;
  int lo7 = (e7 - 27) >> 5; if (lo7 >= 28) lo7 -= 28;
  int hi7 = (e7 - 1) >> 5;  if (hi7 >= 28) hi7 -= 28;
  int lo3 = (e3 - 27) >> 5; if (lo3 >= 28) lo3 -= 28;
  int hi3 = (e3 - 1) >> 5;  if (hi3 >= 28) hi3 -= 28;
  Exl3Meta m;
  m.lo7 = (unsigned int)lo7; m.hi7 = (unsigned int)hi7; m.s7 = (unsigned int)((-e7) & 31);
  m.lo3 = (unsigned int)lo3; m.hi3 = (unsigned int)hi3; m.s3 = (unsigned int)((-e3) & 31);
  return m;
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, h2_t out[4]) {{
  unsigned int a7 = {ld('ptr', 'm.lo7')}, b7 = {ld('ptr', 'm.hi7')};
  unsigned int a3 = {ld('ptr', 'm.lo3')}, b3 = {ld('ptr', 'm.hi3')};
  unsigned int t7 = exl3_alignbit(a7, b7, m.s7);
  unsigned int t3 = exl3_alignbit(a3, b3, m.s3);
  out[0] = exl3_mul1_pair(t3 >> 11, t3 >> 7);
  out[1] = exl3_mul1_pair(t3 >> 4,  t3);
  out[2] = exl3_mul1_pair(t7 >> 11, t7 >> 7);
  out[3] = exl3_mul1_pair(t7 >> 4,  t7);
}}
"""
  if k2 == 8:  # K = 4.0 (32 u32 / tile, 2 loads/lane)
    return f"""
struct Exl3Meta {{ unsigned int i0, i1; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  Exl3Meta m; m.i1 = (unsigned int)lane; m.i0 = (unsigned int)((lane + 31) & 31);
  return m;
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, h2_t out[4]) {{
  unsigned int a = {ld('ptr', 'm.i0')};
  unsigned int b = {ld('ptr', 'm.i1')};
  unsigned int s = exl3_alignbit(a, b, 20u);
  out[0] = exl3_mul1_pair(s >> 8,  s >> 4);
  out[1] = exl3_mul1_pair(s,       b >> 16);
  out[2] = exl3_mul1_pair(b >> 12, b >> 8);
  out[3] = exl3_mul1_pair(b >> 4,  b);
}}
"""
  if k2 == 10:  # K = 5.0 (40 u32 / tile, 3 loads/lane)
    return f"""
struct Exl3Meta {{ unsigned int i0, i1, i2, sh; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  unsigned int i2 = (unsigned int)(((40 * lane + 1319) >> 5) - 40);
  unsigned int i1 = i2 - 1u;
  unsigned int i0 = i1 ? (i1 - 1u) : 39u;
  Exl3Meta m; m.i0 = i0; m.i1 = i1; m.i2 = i2; m.sh = (unsigned int)((24 - (lane << 3)) & 31);
  return m;
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, h2_t out[4]) {{
  unsigned int u0 = {ld('ptr', 'm.i0')}, u1 = {ld('ptr', 'm.i1')}, u2 = {ld('ptr', 'm.i2')};
  unsigned int lo = exl3_alignbit(u1, u2, m.sh);
  unsigned int mid = exl3_alignbit(u0, u1, m.sh);
  unsigned int m0 = exl3_alignbit(mid, lo, 20u);
  out[0] = exl3_mul1_pair(m0 >> 15, m0 >> 10);
  out[1] = exl3_mul1_pair(m0 >> 5,  m0);
  out[2] = exl3_mul1_pair(lo >> 15, lo >> 10);
  out[3] = exl3_mul1_pair(lo >> 5,  lo);
}}
"""
  if k2 == 12:  # K = 6.0 (48 u32 / tile, 3 loads/lane)
    return f"""
struct Exl3Meta {{ unsigned int i0, i1, i2, sh; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  unsigned int i2 = (unsigned int)(((48 * lane + 1583) >> 5) - 48);
  unsigned int i1 = i2 - 1u;
  unsigned int i0 = i1 ? (i1 - 1u) : 47u;
  Exl3Meta m; m.i0 = i0; m.i1 = i1; m.i2 = i2; m.sh = (lane & 1) ? 0u : 16u;
  return m;
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, h2_t out[4]) {{
  unsigned int u0 = {ld('ptr', 'm.i0')}, u1 = {ld('ptr', 'm.i1')}, u2 = {ld('ptr', 'm.i2')};
  unsigned int lo = exl3_alignbit(u1, u2, m.sh);
  unsigned int mid = exl3_alignbit(u0, u1, m.sh);
  unsigned int m0 = exl3_alignbit(mid, lo, 18u);
  out[0] = exl3_mul1_pair(mid >> 10, mid >> 4);
  out[1] = exl3_mul1_pair(m0 >> 12,  m0 >> 6);
  out[2] = exl3_mul1_pair(m0,        lo >> 12);
  out[3] = exl3_mul1_pair(lo >> 6,   lo);
}}
"""
  if k2 == 14:  # K = 7.0 (56 u32 / tile, 3 loads/lane)
    return f"""
struct Exl3Meta {{ unsigned int i0, i1, i2, sh; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  int t0 = (56 * lane + 1783) >> 5;
  unsigned int i0 = (unsigned int)(t0 >= 56 ? t0 - 56 : t0);
  unsigned int i1 = (i0 == 55u) ? 0u : (i0 + 1u);
  unsigned int i2 = (i1 == 55u) ? 0u : (i1 + 1u);
  Exl3Meta m; m.i0 = i0; m.i1 = i1; m.i2 = i2; m.sh = (unsigned int)(((lane + 1) & 3) << 3);
  return m;
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, h2_t out[4]) {{
  unsigned int u0 = {ld('ptr', 'm.i0')}, u1 = {ld('ptr', 'm.i1')}, u2 = {ld('ptr', 'm.i2')};
  unsigned int lo = exl3_alignbit(u1, u2, m.sh);
  unsigned int mid = exl3_alignbit(u0, u1, m.sh);
  unsigned int hi = u0 >> m.sh;
  unsigned int m0 = exl3_alignbit(mid, lo, 21u);
  out[0] = exl3_mul1_pair(exl3_alignbit(hi, mid, 17u), mid >> 10);
  out[1] = exl3_mul1_pair(m0 >> 14,                    m0 >> 7);
  out[2] = exl3_mul1_pair(m0,                          lo >> 14);
  out[3] = exl3_mul1_pair(lo >> 7,                     lo);
}}
"""
  if k2 == 16:  # K = 8.0 (64 u32 / tile, 3 loads/lane)
    return f"""
struct Exl3Meta {{ unsigned int i0, i1, i2; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  Exl3Meta m;
  m.i0 = (unsigned int)((2 * lane + 63) & 63);
  m.i1 = (unsigned int)((2 * lane) & 63);
  m.i2 = (unsigned int)((2 * lane + 1) & 63);
  return m;
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, h2_t out[4]) {{
  unsigned int u0 = {ld('ptr', 'm.i0')}, u1 = {ld('ptr', 'm.i1')}, u2 = {ld('ptr', 'm.i2')};
  out[0] = exl3_mul1_pair(exl3_alignbit(u0, u1, 24u), u1 >> 16);
  out[1] = exl3_mul1_pair(u1 >> 8,                    u1);
  out[2] = exl3_mul1_pair(exl3_alignbit(u1, u2, 24u), u2 >> 16);
  out[3] = exl3_mul1_pair(u2 >> 8,                    u2);
}}
"""
  raise ValueError(f"Unsupported k2={k2}")


def _gen_dedup_compact4_helper(n_tok: int) -> str:
  """1-Wave32 parallel ballot dedup capping each entry at <=4 slots + ballot==0 fast-exit (580 B LDS)."""
  assert n_tok in (4, 5, 6, 7, 8)
  rem = n_tok * 8 - 32
  if n_tok == 4:
    return r"""
struct DedupCompact {
  unsigned short u_exp[64];
  unsigned int   u_s4[64];
  unsigned char  u_m[64];
  int u_cnt;
};
static inline DEVICE_FN void dedup_compact4_wave0(const int* __restrict__ sel, int n_slots, int lane, DedupCompact* dt) {
  int v = sel[lane];
  int e = (v >= 0 && v < n_slots) ? v : -1;
  if (__builtin_amdgcn_ballot_w32(e >= 0) == 0u) { if (lane == 0) dt->u_cnt = 0; return; }
  int is_first = (e >= 0);
  unsigned int s4 = (unsigned int)lane;
  unsigned int cnt = (e >= 0) ? 1u : 0u;
  #pragma unroll
  for (int j = 0; j < 32; j++) {
    int ej = __builtin_amdgcn_readlane(e, j);
    if (e >= 0 && ej == e) {
      if (j < lane) is_first = 0;
      else if (j > lane && cnt < 4u) {
        s4 |= ((unsigned int)j) << (cnt * 8u);
        cnt++;
      }
    }
  }
  unsigned int mask = (unsigned int)__builtin_amdgcn_ballot_w32(is_first != 0);
  if (is_first) {
    unsigned int u = __builtin_amdgcn_mbcnt_lo(mask, 0u);
    dt->u_exp[u] = (unsigned short)e;
    dt->u_s4[u]  = s4;
    dt->u_m[u]   = (unsigned char)cnt;
  }
  if (lane == 0) dt->u_cnt = __builtin_popcount(mask);
}
"""
  e1_load = (
    "int v1 = sel[32 + lane]; e1 = (v1 >= 0 && v1 < n_slots) ? v1 : -1;"
    if rem == 32
    else f"if (lane < {rem}) {{ int v1 = sel[32 + lane]; e1 = (v1 >= 0 && v1 < n_slots) ? v1 : -1; }}"
  )
  return f"""
struct DedupCompact {{
  unsigned short u_exp[64];
  unsigned int   u_s4[64];
  unsigned char  u_m[64];
  int u_cnt;
}};
static inline DEVICE_FN void dedup_compact4_wave0(const int* __restrict__ sel, int n_slots, int lane, DedupCompact* dt) {{
  int v0 = sel[lane];
  int e0 = (v0 >= 0 && v0 < n_slots) ? v0 : -1;
  int e1 = -1;
  {e1_load}
  if ((__builtin_amdgcn_ballot_w32(e0 >= 0) | __builtin_amdgcn_ballot_w32(e1 >= 0)) == 0u) {{ if (lane == 0) dt->u_cnt = 0; return; }}
  int is_f0 = (e0 >= 0), is_f1 = (e1 >= 0);
  unsigned int s0_lo = (unsigned int)lane, s0_hi = 0u, cnt0 = (e0 >= 0) ? 1u : 0u;
  unsigned int s1_lo = (unsigned int)(32 + lane), cnt1 = (e1 >= 0) ? 1u : 0u;
  #pragma unroll
  for (int j = 0; j < 32; j++) {{
    int ej = __builtin_amdgcn_readlane(e0, j);
    if (e0 >= 0 && ej == e0) {{
      if (j < lane) is_f0 = 0;
      else if (j > lane) {{
        if (cnt0 < 4u) s0_lo |= ((unsigned int)j) << (cnt0 * 8u);
        else if (cnt0 < 8u) s0_hi |= ((unsigned int)j) << ((cnt0 - 4u) * 8u);
        cnt0++;
      }}
    }}
    if (e1 >= 0 && ej == e1) is_f1 = 0;
  }}
  #pragma unroll
  for (int j = 0; j < {rem}; j++) {{
    int ej = __builtin_amdgcn_readlane(e1, j);
    if (e0 >= 0 && ej == e0) {{
      if (cnt0 < 4u) s0_lo |= ((unsigned int)(32 + j)) << (cnt0 * 8u);
      else if (cnt0 < 8u) s0_hi |= ((unsigned int)(32 + j)) << ((cnt0 - 4u) * 8u);
      cnt0++;
    }}
    if (e1 >= 0 && ej == e1) {{
      if (j < lane) is_f1 = 0;
      else if (j > lane && cnt1 < 4u) {{
        s1_lo |= ((unsigned int)(32 + j)) << (cnt1 * 8u);
        cnt1++;
      }}
    }}
  }}
  unsigned int m0 = (unsigned int)__builtin_amdgcn_ballot_w32(is_f0 != 0);
  unsigned int c0 = (unsigned int)__builtin_popcount(m0);
  unsigned int m_ov = (unsigned int)__builtin_amdgcn_ballot_w32(is_f0 && cnt0 > 4u);
  unsigned int c_ov = (unsigned int)__builtin_popcount(m_ov);
  unsigned int m1 = (unsigned int)__builtin_amdgcn_ballot_w32(is_f1 != 0);
  unsigned int c1 = (unsigned int)__builtin_popcount(m1);
  if (is_f0) {{
    unsigned int u = __builtin_amdgcn_mbcnt_lo(m0, 0u);
    dt->u_exp[u] = (unsigned short)e0;
    dt->u_s4[u]  = s0_lo;
    dt->u_m[u]   = (unsigned char)(cnt0 > 4u ? 4u : cnt0);
    if (cnt0 > 4u) {{
      unsigned int uo = c0 + __builtin_amdgcn_mbcnt_lo(m_ov, 0u);
      dt->u_exp[uo] = (unsigned short)e0;
      dt->u_s4[uo]  = s0_hi;
      dt->u_m[uo]   = (unsigned char)(cnt0 - 4u);
    }}
  }}
  if (is_f1) {{
    unsigned int u = c0 + c_ov + __builtin_amdgcn_mbcnt_lo(m1, 0u);
    dt->u_exp[u] = (unsigned short)e1;
    dt->u_s4[u]  = s1_lo;
    dt->u_m[u]   = (unsigned char)cnt1;
  }}
  if (lane == 0) dt->u_cnt = (int)(c0 + c_ov + c1);
}}
"""


# =============================================================================
# 2. TinyGrad Custom HIP Launcher (standalone, @TinyJit + AOT-export safe)
# =============================================================================
def _launch_hip(
  out_shape: tuple[int, ...], out_dtype, device: str,
  kname: str, src: str, gsize: tuple[int, int, int], lsize: tuple[int, int, int],
  *inputs: Tensor,
) -> Tensor:
  out = Tensor.empty(*out_shape, dtype=out_dtype, device=device)

  def fxn(*params: UOp) -> UOp:
    bparams = tuple(p.base for p in params)
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize,
      params=bparams, globals=tuple(range(len(bparams))),
      outs=(0,), ins=tuple(range(1, len(bparams))),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

  return Tensor.custom_kernel(out, *inputs, fxn=fxn)[0]


# =============================================================================
# 3. Family 1: Dense EXL3 Decode (K in {3..8}, T in {1,4,6,8}, fused H_128 epilogue)
# =============================================================================
@functools.cache
def _gen_exl3_had128_suh(
  n_tok: int, in_features: int, *, in_fp16: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Zero-LDS Wave32 pre-pass: x_rot[t, :] = H_128(suh * x[t, :]) -> fp16."""
  assert in_features % 128 == 0 and n_tok >= 1
  n_chunks = in_features // 128
  in_t = "half" if in_fp16 else "float"
  kname = f"rdna3_exl3_had128_suh_t{n_tok}_i{in_features}_{'f16' if in_fp16 else 'f32'}"
  src = _HIP_EXL3_COMMON + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    half* __restrict__ x_rot,
    const {in_t}* __restrict__ x,
    const half* __restrict__ suh) {{
  int chunk = (int)__ockl_get_group_id(0);
  int tok   = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int off   = chunk * 128 + lane * 4;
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
"""
  return src, (n_chunks, n_tok, 1), (32, 1, 1), kname


@functools.cache
def _gen_exl3_dense_decode(
  n_tok: int, K: int | float, out_features: int, in_features: int, *,
  out_fp16: bool = False, nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  Zero-LDS-unswizzle RDNA3 Dense EXL3 decode kernel (T in {1,4,6,8}, K in {3..8}):
    - Grid = (out_features // 128, 1, 1), Block = (32, 8, 1): 8 waves cover 1 full 128-col H_128 block!
    - Each wave handles 1 N-tile (16 cols), each lane accumulates 2 cols x T tokens via direct quad v_dot2_f32_f16.
    - Fused epilogue: quad_sum -> 4KB LDS -> waves 0..T-1 run H_128 in parallel -> * svh -> store!
  """
  k2 = k_to_k2(K)
  assert n_tok in (1, 4, 6, 8), f"Unsupported decode n_tok={n_tok}"
  assert out_features % 128 == 0 and in_features % 128 == 0
  n_wg_x = out_features // 128
  n_tiles = out_features // 16
  k_tiles = in_features // 16
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  out_t = "half" if out_fp16 else "float"
  kname = f"rdna3_exl3_dense_t{n_tok}_k{k2_tag(k2)}_o{out_features}_i{in_features}_{'f16' if out_fp16 else 'f32'}{'_nt' if nt else ''}"

  acc_decls = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
  dot_lines = "\n    ".join(
    f"{{ const h2_t* xp = (const h2_t*)(x_rot + {t * in_features} + k_base); "
    f"h2_t x0 = xp[r0_h2]; h2_t x1 = xp[r0_h2 + 4]; "
    f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
    f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
    for t in range(n_tok)
  )
  red_lines = "\n  ".join(
    f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
    f"if (q == 0) {{ lds_y[{t}][wave * 16 + c0] = s0; lds_y[{t}][wave * 16 + c0 + 8] = s1; }} }}"
    for t in range(n_tok)
  )
  if out_fp16:
    ep_store = """h2_t* dp = (h2_t*)(out + (size_t)wave * {out_f}u + col_base + lane * 4);
    dp[0] = pack_f2_h2(h0, h1);
    dp[1] = pack_f2_h2(h2, h3);""".format(out_f=out_features)
  else:
    ep_store = """float* dp = out + (size_t)wave * {out_f}u + col_base + lane * 4;
    dp[0] = h0; dp[1] = h1; dp[2] = h2; dp[3] = h3;""".format(out_f=out_features)

  src = _HIP_EXL3_COMMON + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    {out_t}* __restrict__ out,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh) {{
  SHARED_MEM float lds_y[{n_tok}][128];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  int col_base = gidx0 * 128;
  int n_tile   = gidx0 * 8 + wave;
  int q        = lane & 3;
  int r0_h2    = q;        // k = 2*q in half2 units
  int c0       = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  {acc_decls}

  const unsigned int* tp = trellis + (size_t)n_tile * {tile_u32}u;
  #pragma nounroll
  for (int kt = 0; kt < {k_tiles}; kt++) {{
    h2_t w[4];
    exl3_dq8_tile(tp, meta, w);
    int k_base = kt * 16;
    {dot_lines}
    tp += {row_stride_u32}u;
  }}

  {red_lines}
  WG_BARRIER();

  if (wave < {n_tok}) {{
    int off = lane * 4;
    float h0 = lds_y[wave][off + 0];
    float h1 = lds_y[wave][off + 1];
    float h2 = lds_y[wave][off + 2];
    float h3 = lds_y[wave][off + 3];
    had_128_wave32(&h0, &h1, &h2, &h3, lane);
    const half* sp = svh + col_base + off;
    h0 *= (float)sp[0]; h1 *= (float)sp[1]; h2 *= (float)sp[2]; h3 *= (float)sp[3];
    {ep_store}
  }}
}}
"""
  return src, (n_wg_x, 1, 1), (32, 8, 1), kname


def exl3_dense_decode(
  x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
  K: int | float, out_features: int, in_features: int, *,
  out_fp16: bool = False, nt: bool = False,
) -> Tensor:
  """Drop-in EXL3 dense decode (T in {1, 4, 6, 8}) returning (1, T, out_features)."""
  dev = trellis.device
  assert isinstance(dev, str)
  n_tok = int(x.numel()) // in_features
  assert int(x.numel()) == n_tok * in_features
  in_fp16 = (x.dtype == dtypes.float16)
  x_flat = x.contiguous().reshape(n_tok, in_features)
  h_src, h_gs, h_ls, h_kn = _gen_exl3_had128_suh(n_tok, in_features, in_fp16=in_fp16)
  x_rot = _launch_hip((n_tok, in_features), dtypes.float16, dev, h_kn, h_src, h_gs, h_ls, x_flat, suh)
  d_src, d_gs, d_ls, d_kn = _gen_exl3_dense_decode(n_tok, K, out_features, in_features, out_fp16=out_fp16, nt=nt)
  out_dt = dtypes.float16 if out_fp16 else dtypes.float32
  out = _launch_hip((n_tok, out_features), out_dt, dev, d_kn, d_src, d_gs, d_ls, trellis, x_rot, svh)
  return out.reshape(1, n_tok, out_features)


# =============================================================================
# 4. Family 2: Dense EXL3 WMMA 16x16x16 Prefill (T=128, 512, fused H_128 epilogue)
# =============================================================================
@functools.cache
def _gen_exl3_dense_wmma(
  K: int | float, out_features: int, in_features: int, n_tok: int, *,
  out_fp16: bool = False, nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  RDNA3 WMMA 16x16x16 Dense EXL3 Prefill (M_TILE=32, N_TILE=128 = 8 waves x 16 cols):
    - ZERO intermediate FP16 weight matrix! Each wave dequantizes its 16x16 trellis tile directly into
      576B wave-private LDS (stride 18 halves = 0 bank conflicts, wave-sync -> 0 WG_BARRIER in K-loop!),
      reuses the decoded B-tile across 2x16=32 tokens via WMMA_F16_F32.
    - Fused epilogue: writes 16x128 floats at a time -> 8 waves run H_128 (2 rows/wave) -> * svh -> store!
  """
  k2 = k_to_k2(K)
  assert out_features % 128 == 0 and in_features % 128 == 0 and n_tok % 32 == 0
  n_wg_x = out_features // 128
  n_wg_y = n_tok // 32
  n_tiles = out_features // 16
  k_tiles = in_features // 16
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  out_t = "half" if out_fp16 else "float"
  kname = f"rdna3_exl3_wmma_t{n_tok}_k{k2_tag(k2)}_o{out_features}_i{in_features}_{'f16' if out_fp16 else 'f32'}{'_nt' if nt else ''}"

  if out_fp16:
    ep_store = """h2_t* dp = (h2_t*)(out + (size_t)(m_sub + row) * {out_f}u + col_base + lane * 4);
        dp[0] = pack_f2_h2(h0, h1); dp[1] = pack_f2_h2(h2, h3);""".format(out_f=out_features)
  else:
    ep_store = """float* dp = out + (size_t)(m_sub + row) * {out_f}u + col_base + lane * 4;
        dp[0] = h0; dp[1] = h1; dp[2] = h2; dp[3] = h3;""".format(out_f=out_features)

  src = _HIP_EXL3_COMMON + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    {out_t}* __restrict__ out,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh) {{
  SHARED_MEM union {{
    half b_lds[8][16][18];      // 4,608 B (stride 18 halves = 9 dwords -> 0 bank conflicts!)
    float y_lds[16][128];       // 8,192 B (epilogue 16 rows x 128 cols)
  }} smem;

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int lane16 = lane & 15;
  int half_w = lane >> 4;

  int col_base = gidx0 * 128;
  int m_base   = gidx1 * 32;
  int n_tile   = gidx0 * 8 + wave;
  int r0_h2    = lane & 3;
  int c0       = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  float8 c0_acc = {{0,0,0,0,0,0,0,0}};
  float8 c1_acc = {{0,0,0,0,0,0,0,0}};

  const unsigned int* tp = trellis + (size_t)n_tile * {tile_u32}u;
  const half* x0_row = x_rot + (size_t)(m_base + lane16) * {in_features}u;
  const half* x1_row = x_rot + (size_t)(m_base + 16 + lane16) * {in_features}u;

  #pragma nounroll
  for (int kt = 0; kt < {k_tiles}; kt++) {{
    h2_t w[4];
    exl3_dq8_tile(tp, meta, w);
    // Stage decoded 16x16 B tile into wave-private LDS (Wave32 synchronous -> NO WG_BARRIER!)
    h2_t* b0 = (h2_t*)(&smem.b_lds[wave][c0][0]);
    h2_t* b1 = (h2_t*)(&smem.b_lds[wave][c0 + 8][0]);
    b0[r0_h2]     = w[0];
    b0[r0_h2 + 4] = w[1];
    b1[r0_h2]     = w[2];
    b1[r0_h2 + 4] = w[3];
    __builtin_amdgcn_wave_barrier();

    half16 b_frag  = *((const half16*)(&smem.b_lds[wave][lane16][0]));
    half16 a0_frag = *((const half16*)(x0_row + kt * 16));
    half16 a1_frag = *((const half16*)(x1_row + kt * 16));
    c0_acc = WMMA_F16_F32(a0_frag, b_frag, c0_acc);
    c1_acc = WMMA_F16_F32(a1_frag, b_frag, c1_acc);
    tp += {row_stride_u32}u;
  }}

  // Fused H_128 + svh epilogue in two 16-row passes (keeps LDS <= 8 KB -> full 32/32 occ!)
  const half* sp = svh + col_base + lane * 4;
  float s0 = (float)sp[0], s1 = (float)sp[1], s2 = (float)sp[2], s3 = (float)sp[3];
  #pragma nounroll
  for (int sub = 0; sub < 2; sub++) {{
    WG_BARRIER();
    float8 acc = (sub == 0) ? c0_acc : c1_acc;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      smem.y_lds[j * 2 + half_w][wave * 16 + lane16] = acc[j];
    }}
    WG_BARRIER();
    int m_sub = m_base + sub * 16;
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r;
      float h0 = smem.y_lds[row][lane * 4 + 0];
      float h1 = smem.y_lds[row][lane * 4 + 1];
      float h2 = smem.y_lds[row][lane * 4 + 2];
      float h3 = smem.y_lds[row][lane * 4 + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h0 *= s0; h1 *= s1; h2 *= s2; h3 *= s3;
      {ep_store}
    }}
  }}
}}
"""
  return src, (n_wg_x, n_wg_y, 1), (32, 8, 1), kname


def exl3_dense_prefill_wmma(
  x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
  K: int | float, out_features: int, in_features: int, *,
  out_fp16: bool = False, nt: bool = False,
) -> Tensor:
  """Drop-in EXL3 dense WMMA prefill (T=128, 512, or any multiple of 32) returning (1, T, out_features)."""
  dev = trellis.device
  assert isinstance(dev, str)
  n_tok = int(x.numel()) // in_features
  assert int(x.numel()) == n_tok * in_features and n_tok % 32 == 0
  in_fp16 = (x.dtype == dtypes.float16)
  x_flat = x.contiguous().reshape(n_tok, in_features)
  h_src, h_gs, h_ls, h_kn = _gen_exl3_had128_suh(n_tok, in_features, in_fp16=in_fp16)
  x_rot = _launch_hip((n_tok, in_features), dtypes.float16, dev, h_kn, h_src, h_gs, h_ls, x_flat, suh)
  w_src, w_gs, w_ls, w_kn = _gen_exl3_dense_wmma(K, out_features, in_features, n_tok, out_fp16=out_fp16, nt=nt)
  out_dt = dtypes.float16 if out_fp16 else dtypes.float32
  out = _launch_hip((n_tok, out_features), out_dt, dev, w_kn, w_src, w_gs, w_ls, trellis, x_rot, svh)
  return out.reshape(1, n_tok, out_features)


# =============================================================================
# 5. Family 3: Fused EXL3 MoE Decode GU + DN (T=4,6,8, K in {3,3.5,4}, >=64 WGs!)
#    LOCKED SLOT ABI: [trellis | suh | svh] packed per expert slot (1024B-aligned!)
#      K=3.0: 393,216 + 4,096 + 1,024 = 398,336 B (389 KiB)
#      K=3.5: 458,752 + 4,096 + 1,024 = 463,872 B (453 KiB)
#      K=4.0: 524,288 + 4,096 + 1,024 = 529,408 B (517 KiB)
# =============================================================================
@functools.cache
def _gen_exl3_moe_gu_decode(
  n_tok: int, K: int | float, n_slots: int, *,
  out_features: int = 512, in_features: int = 2048,
  y_slices: int = 16, in_fp16: bool = True, nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  1-launch Fused EXL3 MoE GU+SwiGLU decode (T in {4,5,6,7,8}, K in {3,3.5,4}):
    - Locked [trellis | suh | svh] packed slot ABI (1 pointer per proj: W_gate, W_up -> plug-and-play with qwen4-rs!).
    - Grid = (out_features // 128, y_slices, 1) = (4, 16, 1) -> 64 WGs (>=64 Phoenix DPM boost rule!).
    - DedupCompact <= 4 + ballot==0 fast-exit + gidx1 >= U fast-exit!
    - Streaming 128-chunk H_128(suh_g[e]*x) + H_128(suh_u[e]*x) in parallel (waves 0..3 gate, 4..7 up)
      into ONLY 2 KB LDS -> total LDS ~4.7 KB (full 32/32 occ on gfx1102 & gfx1103!).
    - Fused epilogue: H_128(g)*svh_g and H_128(u)*svh_u -> fast_silu(g)*u -> out_act[slot, 512] fp16!
  """
  k2 = k_to_k2(K)
  assert n_tok in (4, 5, 6, 7, 8) and out_features == 512 and in_features == 2048
  n_wg_x = out_features // 128  # 4
  assert n_wg_x * y_slices >= 64 or not nt, f"Phoenix DPM rule: APU must launch >=64 WGs, got {n_wg_x * y_slices}"
  n_tiles = out_features // 16  # 32
  k_tiles = in_features // 16   # 128
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  trellis_bytes = k_tiles * row_stride_u32 * 4
  suh_off = trellis_bytes
  svh_off = trellis_bytes + in_features * 2
  slot_bytes = svh_off + out_features * 2
  in_t = "half" if in_fp16 else "float"
  kname = f"rdna3_exl3_moe_gu_t{n_tok}_k{k2_tag(k2)}_f16_s{n_slots}_y{y_slices}{'_nt' if nt else ''}_pk_{'if16' if in_fp16 else 'if32'}"

  src = _HIP_EXL3_COMMON + _gen_dedup_compact4_helper(n_tok) + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    half* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const {in_t}* __restrict__ x,
    const unsigned int* __restrict__ rr) {{
  const int* __restrict__ sel = (const int* __restrict__)rr;
  SHARED_MEM DedupCompact dt;
  SHARED_MEM union {{
    struct {{
      half xg[4][128];   // 1,024 B: H_128(suh_g[e] * x) for current 128-chunk
      half xu[4][128];   // 1,024 B: H_128(suh_u[e] * x) for current 128-chunk
    }} xrot;
    struct {{
      float yg[4][128];  // 2,048 B
      float yu[4][128];  // 2,048 B
    }} yrot;
  }} smem;

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  if (wave == 0) dedup_compact4_wave0(sel, {n_slots}, lane, &dt);
  WG_BARRIER();
  int U = WAVE_UNIFORM(dt.u_cnt);
  if (gidx1 >= U) return;

  int col_base = gidx0 * 128;
  int n_tile   = gidx0 * 8 + wave;
  int q        = lane & 3;
  int c0       = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  #pragma nounroll
  for (int u = gidx1; u < U; u += {y_slices}) {{
    int e = WAVE_UNIFORM((int)dt.u_exp[u]);
    int mc = WAVE_UNIFORM((int)dt.u_m[u]);
    unsigned int s4 = (unsigned int)WAVE_UNIFORM((int)dt.u_s4[u]);
    int s0 = (int)(s4 & 255u), s1 = (int)((s4 >> 8) & 255u), s2 = (int)((s4 >> 16) & 255u), s3 = (int)(s4 >> 24);
    int k0 = s0 >> 3, k1 = s1 >> 3, k2_i = s2 >> 3, k3 = s3 >> 3;

    float g0_0 = 0.0f, g0_1 = 0.0f, g1_0 = 0.0f, g1_1 = 0.0f, g2_0 = 0.0f, g2_1 = 0.0f, g3_0 = 0.0f, g3_1 = 0.0f;
    float u0_0 = 0.0f, u0_1 = 0.0f, u1_0 = 0.0f, u1_1 = 0.0f, u2_0 = 0.0f, u2_1 = 0.0f, u3_0 = 0.0f, u3_1 = 0.0f;

    const unsigned char* wg_slot = W_gate + (size_t)e * {slot_bytes}u;
    const unsigned char* wu_slot = W_up   + (size_t)e * {slot_bytes}u;
    const unsigned int* gp = (const unsigned int*)wg_slot + (size_t)n_tile * {tile_u32}u;
    const unsigned int* up = (const unsigned int*)wu_slot + (size_t)n_tile * {tile_u32}u;
    const half* suh_g = (const half*)(wg_slot + {suh_off}u);
    const half* suh_u = (const half*)(wu_slot + {suh_off}u);

    #pragma nounroll
    for (int kb = 0; kb < 16; kb++) {{
      int k_off = kb * 128 + lane * 4;
      // Waves 0..mc-1 compute H_128(suh_g * x), waves 4..4+mc-1 compute H_128(suh_u * x) in parallel!
      int jw = wave & 3;
      if (jw < mc) {{
        int kj = (jw == 0) ? k0 : ((jw == 1) ? k1 : ((jw == 2) ? k2_i : k3));
        const {in_t}* xp = x + (size_t)kj * {in_features}u + k_off;
        const half* sp = ((wave < 4) ? suh_g : suh_u) + k_off;
        float h0 = (float)xp[0] * (float)sp[0];
        float h1 = (float)xp[1] * (float)sp[1];
        float h2 = (float)xp[2] * (float)sp[2];
        float h3 = (float)xp[3] * (float)sp[3];
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(((wave < 4) ? &smem.xrot.xg[jw][0] : &smem.xrot.xu[jw][0]) + lane * 4);
        dst[0] = pack_f2_h2(h0, h1);
        dst[1] = pack_f2_h2(h2, h3);
      }}
      WG_BARRIER();

      #pragma nounroll
      for (int kt = 0; kt < 8; kt++) {{
        h2_t wg[4], wu[4];
        exl3_dq8_tile(gp, meta, wg);
        exl3_dq8_tile(up, meta, wu);
        int k_loc = kt * 16;
        #define DO_TOK(IDX, G0, G1, U0, U1) do {{ \
          const h2_t* xgp = (const h2_t*)(&smem.xrot.xg[IDX][k_loc]); \
          const h2_t* xup = (const h2_t*)(&smem.xrot.xu[IDX][k_loc]); \
          h2_t xg0 = xgp[q], xg1 = xgp[q + 4], xu0 = xup[q], xu1 = xup[q + 4]; \
          G0 = fdot2_u32(wg[0], xg0, G0); G0 = fdot2_u32(wg[1], xg1, G0); \
          G1 = fdot2_u32(wg[2], xg0, G1); G1 = fdot2_u32(wg[3], xg1, G1); \
          U0 = fdot2_u32(wu[0], xu0, U0); U0 = fdot2_u32(wu[1], xu1, U0); \
          U1 = fdot2_u32(wu[2], xu0, U1); U1 = fdot2_u32(wu[3], xu1, U1); \
        }} while (0)
        DO_TOK(0, g0_0, g0_1, u0_0, u0_1);
        if (mc > 1) DO_TOK(1, g1_0, g1_1, u1_0, u1_1);
        if (mc > 2) DO_TOK(2, g2_0, g2_1, u2_0, u2_1);
        if (mc > 3) DO_TOK(3, g3_0, g3_1, u3_0, u3_1);
        #undef DO_TOK
        gp += {row_stride_u32}u;
        up += {row_stride_u32}u;
      }}
      WG_BARRIER();
    }}

    // Quad reduce -> yrot LDS
    #define ST_QUAD(IDX, G0, G1, U0, U1) do {{ \
      float gs0 = quad_sum(G0), gs1 = quad_sum(G1), us0 = quad_sum(U0), us1 = quad_sum(U1); \
      if (q == 0) {{ \
        smem.yrot.yg[IDX][wave * 16 + c0]     = gs0; \
        smem.yrot.yg[IDX][wave * 16 + c0 + 8] = gs1; \
        smem.yrot.yu[IDX][wave * 16 + c0]     = us0; \
        smem.yrot.yu[IDX][wave * 16 + c0 + 8] = us1; \
      }} \
    }} while (0)
    ST_QUAD(0, g0_0, g0_1, u0_0, u0_1);
    if (mc > 1) ST_QUAD(1, g1_0, g1_1, u1_0, u1_1);
    if (mc > 2) ST_QUAD(2, g2_0, g2_1, u2_0, u2_1);
    if (mc > 3) ST_QUAD(3, g3_0, g3_1, u3_0, u3_1);
    #undef ST_QUAD
    WG_BARRIER();

    // Waves 0..mc-1 run H_128(g)*svh_g & H_128(u)*svh_u -> fast_silu(g)*u -> store out_act[slot, col]
    if (wave < mc) {{
      int off = lane * 4;
      float gh0 = smem.yrot.yg[wave][off + 0], gh1 = smem.yrot.yg[wave][off + 1], gh2 = smem.yrot.yg[wave][off + 2], gh3 = smem.yrot.yg[wave][off + 3];
      float uh0 = smem.yrot.yu[wave][off + 0], uh1 = smem.yrot.yu[wave][off + 1], uh2 = smem.yrot.yu[wave][off + 2], uh3 = smem.yrot.yu[wave][off + 3];
      had_128_wave32(&gh0, &gh1, &gh2, &gh3, lane);
      had_128_wave32(&uh0, &uh1, &uh2, &uh3, lane);
      const half* sg = (const half*)(wg_slot + {svh_off}u) + col_base + off;
      const half* su = (const half*)(wu_slot + {svh_off}u) + col_base + off;
      gh0 = fast_silu(gh0 * (float)sg[0]) * (uh0 * (float)su[0]);
      gh1 = fast_silu(gh1 * (float)sg[1]) * (uh1 * (float)su[1]);
      gh2 = fast_silu(gh2 * (float)sg[2]) * (uh2 * (float)su[2]);
      gh3 = fast_silu(gh3 * (float)sg[3]) * (uh3 * (float)su[3]);
      int sj = (wave == 0) ? s0 : ((wave == 1) ? s1 : ((wave == 2) ? s2 : s3));
      h2_t* dst = (h2_t*)(out_act + (size_t)sj * {out_features}u + col_base + off);
      dst[0] = pack_f2_h2(gh0, gh1);
      dst[1] = pack_f2_h2(gh2, gh3);
    }}
    WG_BARRIER();
  }}
}}
"""
  return src, (n_wg_x, y_slices, 1), (32, 8, 1), kname


@functools.cache
def _gen_exl3_moe_dn_decode(
  n_tok: int, K: int | float, n_slots: int, *,
  out_features: int = 2048, in_features: int = 512,
  pad_wg_y: int = 1, out_fp16: bool = True, nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  1-launch Fused EXL3 MoE Down+ProbsReduce decode (T in {4,5,6,7,8}, K in {3,3.5,4}):
    - Locked [trellis | suh | svh] packed slot ABI (1 pointer W_down -> plug-and-play with qwen4-rs!).
    - Grid = (16, pad_wg_y, 1): pad_wg_y=4 on gfx1103 APU launches 64 WGs (>=64 DPM rule, ZERO atomics!).
    - DedupCompact <= 4 + ballot==0 fast-exit (zeros out[0..T-1] and returns immediately!).
    - Total LDS ~10.6 KB (full 32/32 occ!), ZERO atomics!
  """
  k2 = k_to_k2(K)
  assert n_tok in (4, 5, 6, 7, 8) and out_features == 2048 and in_features == 512 and pad_wg_y >= 1
  n_wg_x = out_features // 128  # 16
  assert n_wg_x * pad_wg_y >= 64 or not nt, f"Phoenix DPM rule: APU must launch >=64 WGs, got {n_wg_x * pad_wg_y}"
  n_tiles = out_features // 16  # 128
  k_tiles = in_features // 16   # 32
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  trellis_bytes = k_tiles * row_stride_u32 * 4
  suh_off = trellis_bytes
  svh_off = trellis_bytes + in_features * 2
  slot_bytes = svh_off + out_features * 2
  out_t = "half" if out_fp16 else "float"
  kname = f"rdna3_exl3_moe_dn_t{n_tok}_k{k2_tag(k2)}_f16_s{n_slots}_py{pad_wg_y}{'_nt' if nt else ''}_pk_{'of16' if out_fp16 else 'of32'}"

  if out_fp16:
    zero_st = f"""if (wave < {n_tok}) {{
      h2_t* dp = (h2_t*)(out + (size_t)wave * {out_features}u + col_base + lane * 4);
      dp[0] = 0u; dp[1] = 0u;
    }}"""
    final_st = f"""if (wave < {n_tok}) {{
    int off = lane * 4;
    h2_t* dp = (h2_t*)(out + (size_t)wave * {out_features}u + col_base + off);
    dp[0] = pack_f2_h2(lds_out[wave][off + 0], lds_out[wave][off + 1]);
    dp[1] = pack_f2_h2(lds_out[wave][off + 2], lds_out[wave][off + 3]);
  }}"""
  else:
    zero_st = f"""if (wave < {n_tok}) {{
      float* dp = out + (size_t)wave * {out_features}u + col_base + lane * 4;
      dp[0] = 0.0f; dp[1] = 0.0f; dp[2] = 0.0f; dp[3] = 0.0f;
    }}"""
    final_st = f"""if (wave < {n_tok}) {{
    int off = lane * 4;
    float* dp = out + (size_t)wave * {out_features}u + col_base + off;
    dp[0] = lds_out[wave][off + 0]; dp[1] = lds_out[wave][off + 1];
    dp[2] = lds_out[wave][off + 2]; dp[3] = lds_out[wave][off + 3];
  }}"""

  pad_guard = "if ((int)__ockl_get_group_id(1) != 0) return;" if pad_wg_y > 1 else ""

  src = _HIP_EXL3_COMMON + _gen_dedup_compact4_helper(n_tok) + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    {out_t}* __restrict__ out,
    const unsigned char* __restrict__ W_down,
    const half* __restrict__ act,
    const unsigned int* __restrict__ rr) {{
  {pad_guard}
  const int* __restrict__ sel = (const int* __restrict__)rr;
  const float* __restrict__ probs = (const float* __restrict__)(rr + {n_tok * 8});
  SHARED_MEM DedupCompact dt;
  SHARED_MEM float lds_out[{n_tok}][128];   // <= 4,096 B
  SHARED_MEM union {{
    half arot[4][512];   // 4,096 B: H_128(suh_d[e] * act[sj]) for all 4 chunks of 128!
    float yrot[4][128];  // 2,048 B
  }} smem;

  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int col_base = gidx0 * 128;

  if (wave == 0) dedup_compact4_wave0(sel, {n_slots}, lane, &dt);
  WG_BARRIER();
  int U = WAVE_UNIFORM(dt.u_cnt);
  if (U == 0) {{
    {zero_st}
    return;
  }}

  if (wave < {n_tok}) {{
    int off = lane * 4;
    lds_out[wave][off + 0] = 0.0f; lds_out[wave][off + 1] = 0.0f;
    lds_out[wave][off + 2] = 0.0f; lds_out[wave][off + 3] = 0.0f;
  }}

  int n_tile = gidx0 * 8 + wave;
  int q      = lane & 3;
  int c0     = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  #pragma nounroll
  for (int u = 0; u < U; u++) {{
    int e = WAVE_UNIFORM((int)dt.u_exp[u]);
    int mc = WAVE_UNIFORM((int)dt.u_m[u]);
    unsigned int s4 = (unsigned int)WAVE_UNIFORM((int)dt.u_s4[u]);
    int s0 = (int)(s4 & 255u), s1 = (int)((s4 >> 8) & 255u), s2 = (int)((s4 >> 16) & 255u), s3 = (int)(s4 >> 24);

    const unsigned char* wd_slot = W_down + (size_t)e * {slot_bytes}u;
    const half* suh_d = (const half*)(wd_slot + {suh_off}u);
    int chunk = wave & 3;
    int slot_pair = wave >> 2;
    #pragma unroll
    for (int p = 0; p < 2; p++) {{
      int j = slot_pair + p * 2;
      if (j < mc) {{
        int sj = (j == 0) ? s0 : ((j == 1) ? s1 : ((j == 2) ? s2 : s3));
        int off = chunk * 128 + lane * 4;
        const half* ap = act + (size_t)sj * 512u + off;
        const half* sp = suh_d + off;
        float h0 = (float)ap[0] * (float)sp[0];
        float h1 = (float)ap[1] * (float)sp[1];
        float h2 = (float)ap[2] * (float)sp[2];
        float h3 = (float)ap[3] * (float)sp[3];
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.arot[j][off]);
        dst[0] = pack_f2_h2(h0, h1);
        dst[1] = pack_f2_h2(h2, h3);
      }}
    }}
    WG_BARRIER();

    float d0_0 = 0.0f, d0_1 = 0.0f, d1_0 = 0.0f, d1_1 = 0.0f, d2_0 = 0.0f, d2_1 = 0.0f, d3_0 = 0.0f, d3_1 = 0.0f;
    const unsigned int* dp_t = (const unsigned int*)wd_slot + (size_t)n_tile * {tile_u32}u;
    #pragma nounroll
    for (int kt = 0; kt < {k_tiles}; kt++) {{
      h2_t wd[4];
      exl3_dq8_tile(dp_t, meta, wd);
      int k_loc = kt * 16;
      #define DO_DN(IDX, A0, A1) do {{ \
        const h2_t* ap = (const h2_t*)(&smem.arot[IDX][k_loc]); \
        h2_t x0 = ap[q], x1 = ap[q + 4]; \
        A0 = fdot2_u32(wd[0], x0, A0); A0 = fdot2_u32(wd[1], x1, A0); \
        A1 = fdot2_u32(wd[2], x0, A1); A1 = fdot2_u32(wd[3], x1, A1); \
      }} while (0)
      DO_DN(0, d0_0, d0_1);
      if (mc > 1) DO_DN(1, d1_0, d1_1);
      if (mc > 2) DO_DN(2, d2_0, d2_1);
      if (mc > 3) DO_DN(3, d3_0, d3_1);
      #undef DO_DN
      dp_t += {row_stride_u32}u;
    }}

    WG_BARRIER();
    #define ST_DNQ(IDX, A0, A1) do {{ \
      float r0 = quad_sum(A0), r1 = quad_sum(A1); \
      if (q == 0) {{ smem.yrot[IDX][wave * 16 + c0] = r0; smem.yrot[IDX][wave * 16 + c0 + 8] = r1; }} \
    }} while (0)
    ST_DNQ(0, d0_0, d0_1);
    if (mc > 1) ST_DNQ(1, d1_0, d1_1);
    if (mc > 2) ST_DNQ(2, d2_0, d2_1);
    if (mc > 3) ST_DNQ(3, d3_0, d3_1);
    #undef ST_DNQ
    WG_BARRIER();

    if (wave < mc) {{
      int sj = (wave == 0) ? s0 : ((wave == 1) ? s1 : ((wave == 2) ? s2 : s3));
      int kj = sj >> 3;
      float pj = probs[sj];
      int off = lane * 4;
      float h0 = smem.yrot[wave][off + 0], h1 = smem.yrot[wave][off + 1], h2 = smem.yrot[wave][off + 2], h3 = smem.yrot[wave][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      const half* sv = (const half*)(wd_slot + {svh_off}u) + col_base + off;
      lds_out[kj][off + 0] += h0 * ((float)sv[0] * pj);
      lds_out[kj][off + 1] += h1 * ((float)sv[1] * pj);
      lds_out[kj][off + 2] += h2 * ((float)sv[2] * pj);
      lds_out[kj][off + 3] += h3 * ((float)sv[3] * pj);
    }}
    WG_BARRIER();
  }}

  {final_st}
}}
"""
  return src, (n_wg_x, pad_wg_y, 1), (32, 8, 1), kname


def exl3_moe_decode_layer(
  x: Tensor,
  wg_bank: Tensor, wu_bank: Tensor, wd_bank: Tensor,
  packed_route: Tensor,
  K: int | float, n_slots: int, *,
  dev_is_apu: bool = False,
  out_fp16: bool = True,
) -> Tensor:
  """Drop-in 2-launch EXL3 MoE decode layer using locked [trellis | suh | svh] slot banks returning (1, T, 2048)."""
  dev = wg_bank.device
  assert isinstance(dev, str)
  n_tok = int(packed_route.shape[2])
  n_slots_tot = n_tok * 8
  slot_bound = max(int(n_slots), 8192)
  in_fp16 = (x.dtype == dtypes.float16)
  x_flat = x.contiguous().reshape(n_tok, 2048)
  rr_flat = packed_route.reshape(2 * n_slots_tot)
  ys = RDNA3_EXL3_APU_GU_Y if dev_is_apu else 16
  py = RDNA3_EXL3_APU_DN_PAD_Y if dev_is_apu else 1
  g_src, g_gs, g_ls, g_kn = _gen_exl3_moe_gu_decode(n_tok, K, slot_bound, y_slices=ys, in_fp16=in_fp16, nt=dev_is_apu)
  act = _launch_hip(
    (n_slots_tot, 512), dtypes.float16, dev, g_kn, g_src, g_gs, g_ls,
    wg_bank, wu_bank, x_flat, rr_flat,
  )
  d_src, d_gs, d_ls, d_kn = _gen_exl3_moe_dn_decode(n_tok, K, slot_bound, pad_wg_y=py, out_fp16=out_fp16, nt=dev_is_apu)
  out_dt = dtypes.float16 if out_fp16 else dtypes.float32
  out = _launch_hip(
    (n_tok, 2048), out_dt, dev, d_kn, d_src, d_gs, d_ls,
    wd_bank, act, rr_flat,
  )
  return out.reshape(1, n_tok, 2048)


# =============================================================================
# 6. Family 4: Fused EXL3 MoE WMMA 16x16x16 Prefill (T=128, 512, K in {3,3.5,4})
#    Uses the exact same LOCKED [trellis | suh | svh] slot bank ABI!
# =============================================================================
@functools.cache
def _gen_exl3_moe_gu_wmma(
  K: int | float, n_slots: int, max_tiles: int, *,
  out_features: int = 512, in_features: int = 2048,
  in_fp16: bool = True, nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  Fused EXL3 MoE GU+SwiGLU WMMA 16x16x16 Prefill (16 tokens/tile, 8 waves = 128 output cols/WG):
    - Locked [trellis | suh | svh] slot ABI (1 pointer per proj: W_gate, W_up).
    - Consumes grouped-expert tile descriptors (tile_bank_slot, tile_start, tile_count, sorted_slots, meta_out).
    - Streaming 128-chunk H_128(suh_g[e]*x) + H_128(suh_u[e]*x) -> 8x WMMA_F16_F32 -> svh*H_128 -> fast_silu(g)*u!
  """
  k2 = k_to_k2(K)
  assert out_features == 512 and in_features == 2048
  n_wg_x = out_features // 128  # 4
  n_tiles = out_features // 16  # 32
  k_tiles = in_features // 16   # 128
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  trellis_bytes = k_tiles * row_stride_u32 * 4
  suh_off = trellis_bytes
  svh_off = trellis_bytes + in_features * 2
  slot_bytes = svh_off + out_features * 2
  in_t = "half" if in_fp16 else "float"
  kname = f"rdna3_exl3_moe_gu_wmma_k{k2_tag(k2)}_s{n_slots}_mt{max_tiles}{'_nt' if nt else ''}_{'if16' if in_fp16 else 'if32'}"

  src = _HIP_EXL3_COMMON + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    half* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const {in_t}* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_bank_slot,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ meta_out) {{
  SHARED_MEM int tile_slot[16];
  SHARED_MEM union {{
    struct {{
      half xg[16][128];       // 4,096 B
      half xu[16][128];       // 4,096 B
      half b_lds[8][16][18];  // 4,608 B
    }} main;
    struct {{
      float yg[16][128];      // 8,192 B
      float yu[16][128];      // 8,192 B
    }} ep;
  }} smem;

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  if (gidx1 >= WAVE_UNIFORM(meta_out[0])) return;
  int e = WAVE_UNIFORM(tile_bank_slot[gidx1]);
  int t_start = WAVE_UNIFORM(tile_start[gidx1]);
  int t_cnt   = WAVE_UNIFORM(tile_count[gidx1]);
  if (e < 0 || e >= {n_slots} || t_cnt <= 0) return;

  if (wave == 0 && lane < 16) {{
    tile_slot[lane] = (lane < t_cnt) ? sorted_slots[t_start + lane] : -1;
  }}
  WG_BARRIER();

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int col_base = gidx0 * 128;
  int n_tile   = gidx0 * 8 + wave;
  int r0_h2    = lane & 3;
  int c0       = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  float8 cg = {{0,0,0,0,0,0,0,0}};
  float8 cu = {{0,0,0,0,0,0,0,0}};

  const unsigned char* wg_slot = W_gate + (size_t)e * {slot_bytes}u;
  const unsigned char* wu_slot = W_up   + (size_t)e * {slot_bytes}u;
  const unsigned int* gp = (const unsigned int*)wg_slot + (size_t)n_tile * {tile_u32}u;
  const unsigned int* up = (const unsigned int*)wu_slot + (size_t)n_tile * {tile_u32}u;
  const half* suh_g = (const half*)(wg_slot + {suh_off}u);
  const half* suh_u = (const half*)(wu_slot + {suh_off}u);

  #pragma nounroll
  for (int kb = 0; kb < 16; kb++) {{
    int k_off = kb * 128 + lane * 4;
    float sg0 = (float)suh_g[k_off + 0], sg1 = (float)suh_g[k_off + 1], sg2 = (float)suh_g[k_off + 2], sg3 = (float)suh_g[k_off + 3];
    float su0 = (float)suh_u[k_off + 0], su1 = (float)suh_u[k_off + 1], su2 = (float)suh_u[k_off + 2], su3 = (float)suh_u[k_off + 3];
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r;
      int sl = WAVE_UNIFORM(tile_slot[row]);
      float gh0 = 0.0f, gh1 = 0.0f, gh2 = 0.0f, gh3 = 0.0f;
      float uh0 = 0.0f, uh1 = 0.0f, uh2 = 0.0f, uh3 = 0.0f;
      if (sl >= 0) {{
        const {in_t}* xp = x + (size_t)(sl >> 3) * {in_features}u + k_off;
        float x0 = (float)xp[0], x1 = (float)xp[1], x2 = (float)xp[2], x3 = (float)xp[3];
        gh0 = x0 * sg0; gh1 = x1 * sg1; gh2 = x2 * sg2; gh3 = x3 * sg3;
        uh0 = x0 * su0; uh1 = x1 * su1; uh2 = x2 * su2; uh3 = x3 * su3;
        had_128_wave32(&gh0, &gh1, &gh2, &gh3, lane);
        had_128_wave32(&uh0, &uh1, &uh2, &uh3, lane);
      }}
      h2_t* dg = (h2_t*)(&smem.main.xg[row][lane * 4]);
      h2_t* du = (h2_t*)(&smem.main.xu[row][lane * 4]);
      dg[0] = pack_f2_h2(gh0, gh1); dg[1] = pack_f2_h2(gh2, gh3);
      du[0] = pack_f2_h2(uh0, uh1); du[1] = pack_f2_h2(uh2, uh3);
    }}
    WG_BARRIER();

    #pragma nounroll
    for (int kt = 0; kt < 8; kt++) {{
      h2_t w[4];
      exl3_dq8_tile(gp, meta, w);
      h2_t* b0 = (h2_t*)(&smem.main.b_lds[wave][c0][0]);
      h2_t* b1 = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][0]);
      b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3];
      __builtin_amdgcn_wave_barrier();
      half16 bg = *((const half16*)(&smem.main.b_lds[wave][lane16][0]));
      half16 ag = *((const half16*)(&smem.main.xg[lane16][kt * 16]));
      cg = WMMA_F16_F32(ag, bg, cg);

      exl3_dq8_tile(up, meta, w);
      b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3];
      __builtin_amdgcn_wave_barrier();
      half16 bu = *((const half16*)(&smem.main.b_lds[wave][lane16][0]));
      half16 au = *((const half16*)(&smem.main.xu[lane16][kt * 16]));
      cu = WMMA_F16_F32(au, bu, cu);

      gp += {row_stride_u32}u;
      up += {row_stride_u32}u;
    }}
    WG_BARRIER();
  }}

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.ep.yg[j * 2 + half_w][wave * 16 + lane16] = cg[j];
    smem.ep.yu[j * 2 + half_w][wave * 16 + lane16] = cu[j];
  }}
  WG_BARRIER();

  const half* svg = (const half*)(wg_slot + {svh_off}u) + col_base + lane * 4;
  const half* svu = (const half*)(wu_slot + {svh_off}u) + col_base + lane * 4;
  float vg0 = (float)svg[0], vg1 = (float)svg[1], vg2 = (float)svg[2], vg3 = (float)svg[3];
  float vu0 = (float)svu[0], vu1 = (float)svu[1], vu2 = (float)svu[2], vu3 = (float)svu[3];
  #pragma unroll
  for (int r = 0; r < 2; r++) {{
    int row = wave * 2 + r;
    int sl = WAVE_UNIFORM(tile_slot[row]);
    if (sl >= 0) {{
      int off = lane * 4;
      float gh0 = smem.ep.yg[row][off + 0], gh1 = smem.ep.yg[row][off + 1], gh2 = smem.ep.yg[row][off + 2], gh3 = smem.ep.yg[row][off + 3];
      float uh0 = smem.ep.yu[row][off + 0], uh1 = smem.ep.yu[row][off + 1], uh2 = smem.ep.yu[row][off + 2], uh3 = smem.ep.yu[row][off + 3];
      had_128_wave32(&gh0, &gh1, &gh2, &gh3, lane);
      had_128_wave32(&uh0, &uh1, &uh2, &uh3, lane);
      gh0 = fast_silu(gh0 * vg0) * (uh0 * vu0);
      gh1 = fast_silu(gh1 * vg1) * (uh1 * vu1);
      gh2 = fast_silu(gh2 * vg2) * (uh2 * vu2);
      gh3 = fast_silu(gh3 * vg3) * (uh3 * vu3);
      h2_t* dst = (h2_t*)(out_act + (size_t)sl * {out_features}u + col_base + off);
      dst[0] = pack_f2_h2(gh0, gh1);
      dst[1] = pack_f2_h2(gh2, gh3);
    }}
  }}
}}
"""
  return src, (n_wg_x, max_tiles, 1), (32, 8, 1), kname


@functools.cache
def _gen_exl3_moe_dn_wmma(
  K: int | float, n_slots: int, max_tiles: int, *,
  out_features: int = 2048, in_features: int = 512, nt: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  Fused EXL3 MoE Down+Probs+AtomicAdd WMMA 16x16x16 Prefill (16 tokens/tile, 8 waves = 128 output cols/WG):
    - Locked [trellis | suh | svh] slot ABI (1 pointer W_down).
    - Streaming 128-chunk H_128(suh_d[e]*act) -> 8x WMMA_F16_F32 -> svh_d*H_128(y)*probs -> ATOMIC_ADD_F32!
  """
  k2 = k_to_k2(K)
  assert out_features == 2048 and in_features == 512
  n_wg_x = out_features // 128  # 16
  n_tiles = out_features // 16  # 128
  k_tiles = in_features // 16   # 32
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  trellis_bytes = k_tiles * row_stride_u32 * 4
  suh_off = trellis_bytes
  svh_off = trellis_bytes + in_features * 2
  slot_bytes = svh_off + out_features * 2
  kname = f"rdna3_exl3_moe_dn_wmma_k{k2_tag(k2)}_s{n_slots}_mt{max_tiles}{'_nt' if nt else ''}"

  src = _HIP_EXL3_COMMON + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    float* __restrict__ out,
    const unsigned char* __restrict__ W_down,
    const half* __restrict__ act,
    const float* __restrict__ probs,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_bank_slot,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ meta_out) {{
  SHARED_MEM int tile_slot[16];
  SHARED_MEM union {{
    struct {{
      half xa[16][128];       // 4,096 B
      half b_lds[8][16][18];  // 4,608 B
    }} main;
    float y_lds[16][128];     // 8,192 B
  }} smem;

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  if (gidx1 >= WAVE_UNIFORM(meta_out[0])) return;
  int e = WAVE_UNIFORM(tile_bank_slot[gidx1]);
  int t_start = WAVE_UNIFORM(tile_start[gidx1]);
  int t_cnt   = WAVE_UNIFORM(tile_count[gidx1]);
  if (e < 0 || e >= {n_slots} || t_cnt <= 0) return;

  if (wave == 0 && lane < 16) {{
    tile_slot[lane] = (lane < t_cnt) ? sorted_slots[t_start + lane] : -1;
  }}
  WG_BARRIER();

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int col_base = gidx0 * 128;
  int n_tile   = gidx0 * 8 + wave;
  int r0_h2    = lane & 3;
  int c0       = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  float8 cd = {{0,0,0,0,0,0,0,0}};
  const unsigned char* wd_slot = W_down + (size_t)e * {slot_bytes}u;
  const unsigned int* dp = (const unsigned int*)wd_slot + (size_t)n_tile * {tile_u32}u;
  const half* suh_d = (const half*)(wd_slot + {suh_off}u);

  #pragma nounroll
  for (int kb = 0; kb < 4; kb++) {{
    int k_off = kb * 128 + lane * 4;
    float sd0 = (float)suh_d[k_off + 0], sd1 = (float)suh_d[k_off + 1], sd2 = (float)suh_d[k_off + 2], sd3 = (float)suh_d[k_off + 3];
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r;
      int sl = WAVE_UNIFORM(tile_slot[row]);
      float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
      if (sl >= 0) {{
        const half* ap = act + (size_t)sl * {in_features}u + k_off;
        h0 = (float)ap[0] * sd0; h1 = (float)ap[1] * sd1; h2 = (float)ap[2] * sd2; h3 = (float)ap[3] * sd3;
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
      }}
      h2_t* da = (h2_t*)(&smem.main.xa[row][lane * 4]);
      da[0] = pack_f2_h2(h0, h1); da[1] = pack_f2_h2(h2, h3);
    }}
    WG_BARRIER();

    #pragma nounroll
    for (int kt = 0; kt < 8; kt++) {{
      h2_t w[4];
      exl3_dq8_tile(dp, meta, w);
      h2_t* b0 = (h2_t*)(&smem.main.b_lds[wave][c0][0]);
      h2_t* b1 = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][0]);
      b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3];
      __builtin_amdgcn_wave_barrier();
      half16 bd = *((const half16*)(&smem.main.b_lds[wave][lane16][0]));
      half16 ad = *((const half16*)(&smem.main.xa[lane16][kt * 16]));
      cd = WMMA_F16_F32(ad, bd, cd);
      dp += {row_stride_u32}u;
    }}
    WG_BARRIER();
  }}

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.y_lds[j * 2 + half_w][wave * 16 + lane16] = cd[j];
  }}
  WG_BARRIER();

  const half* svd = (const half*)(wd_slot + {svh_off}u) + col_base + lane * 4;
  float v0 = (float)svd[0], v1 = (float)svd[1], v2 = (float)svd[2], v3 = (float)svd[3];
  #pragma unroll
  for (int r = 0; r < 2; r++) {{
    int row = wave * 2 + r;
    int sl = WAVE_UNIFORM(tile_slot[row]);
    if (sl >= 0) {{
      int off = lane * 4;
      float h0 = smem.y_lds[row][off + 0], h1 = smem.y_lds[row][off + 1], h2 = smem.y_lds[row][off + 2], h3 = smem.y_lds[row][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      float pj = probs[sl];
      float* dst = out + (size_t)(sl >> 3) * {out_features}u + col_base + off;
      ATOMIC_ADD_F32(dst + 0, h0 * (v0 * pj));
      ATOMIC_ADD_F32(dst + 1, h1 * (v1 * pj));
      ATOMIC_ADD_F32(dst + 2, h2 * (v2 * pj));
      ATOMIC_ADD_F32(dst + 3, h3 * (v3 * pj));
    }}
  }}
}}
"""
  return src, (n_wg_x, max_tiles, 1), (32, 8, 1), kname


# =============================================================================
# 7. CPU Reference Helpers (for bit-exact unit tests / Safetensors loader)
# =============================================================================
def decode_mul1_table_py() -> list[float]:
  """Bit-exact 65,536-entry mul1 codebook table (for CPU ngram/embed_tokens decoding & tests)."""
  import struct
  k_inv = struct.unpack("<e", struct.pack("<H", 0x1eee))[0]
  k_bias = struct.unpack("<e", struct.pack("<H", 0xc931))[0]
  out = [0.0] * 65536
  for s in range(65536):
    p = (s * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + ((p >> 24) & 255)
    h_raw = struct.unpack("<e", struct.pack("<H", 0x6400 + bsum))[0]
    out[s] = struct.unpack("<e", struct.pack("<e", h_raw * k_inv + k_bias))[0]
  return out
