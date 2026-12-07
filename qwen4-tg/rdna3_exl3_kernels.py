"""
Standalone RDNA3 (gfx1102 RX 7600S + gfx1103 Radeon 780M) Custom HIP Kernels for EXL3 (QTIP trellis + H_128).

Targets turboderp/Qwen4-35B-A3B-exl3:
  - 3.17bpw_h4_ng8 : K=3.0 (MoE), K=4.0 (lm_head), K=7.0 (GDN/Attn/SharedExp), mul1 codebook
  - 3.65bpw_h5_ng8 : K=3.5 (MoE), K=5.0 (lm_head), K=7.0 (GDN/Attn/SharedExp), mul1 codebook
  - 4.17bpw_h5_ng8 : K=4.0 (MoE), K=5.0 (lm_head), K=8.0 (GDN/Attn/SharedExp), mul1 codebook
  - Full coverage  : K in {3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0}.

v2 Bandwidth & Occupancy Optimizations:
  1. Split-K Dense EXL3 decode (linear H_128 -> atomicAdd in epilogue + fused had128_suh_and_zero = strictly 2 launches!)
     saturates all 28 CUs on small/medium shapes (512x2048, 640x2048, 2048x4096, 8192x2048).
  2. Split exl3_load_raw + exl3_decode_raw -> 2-stage software prefetching (cur/nxt tile) overlaps DRAM loads with
     7-op full-rate mul1 decode + RDNA3 dual-issue v_dual_dot2acc_f32_f16!
  3. 1-register packed Exl3Meta for K=3.5 (-5 VGPRs), split gate/up 32-tile pipelined passes (4x fewer WG_BARRIERs,
     V<=64 EFF=32/32 on K=3.5!), compact non-unrolled DedupCompact (-1,100 ins I-cache on T=6/8!), and
     4x-parallel y_slices=4 MoE DN on AMD:0 (64 WGs, zeroing fused into GU -> still 2 launches!).
  4. Locked [trellis | suh | svh] MoE slot ABI (1024B-aligned: 389 / 453 / 517 KiB for K=3 / 3.5 / 4) and
     slot_bound = max(n_slots, 8192) (_s8192_) preserved on all MoE kernels!
"""
from __future__ import annotations

import functools
import os
from typing import Any

from tinygrad import Device, Tensor, dtypes
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp

SUPPORTED_K = (3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)
RDNA3_EXL3_APU_GU_Y = int(os.environ.get("RDNA3_EXL3_APU_GU_Y", "8"))   # 32 * 8 = 256 WGs (32 WGs/exp, 0% tail U<=8!)
RDNA3_EXL3_APU_DN_Y = int(os.environ.get("RDNA3_EXL3_APU_DN_Y", "8"))   # 16 * 8 = 128 REAL working WGs (0% tail U<=8!)
RDNA3_EXL3_DGPU_GU_Y = int(os.environ.get("RDNA3_EXL3_DGPU_GU_Y", "8")) # 32 * 8 = 256 WGs on 28-CU AMD:0!
RDNA3_EXL3_DGPU_DN_Y = int(os.environ.get("RDNA3_EXL3_DGPU_DN_Y", "8")) # 16 * 8 = 128 WGs on 28-CU AMD:0!


def k_to_k2(K: int | float) -> int:
  k2 = int(round(float(K) * 2.0))
  assert abs(k2 / 2.0 - float(K)) < 1e-6 and k2 in (6, 7, 8, 10, 12, 14, 16), (
    f"Unsupported EXL3 bitrate K={K!r}; supported: {SUPPORTED_K}"
  )
  return k2


def k2_tag(k2: int) -> str:
  return f"{k2 // 2}p5" if (k2 & 1) else f"{k2 // 2}"


def is_rdna4_device(device: str | None) -> bool:
  """Return True if `device` targets RDNA4 / gfx12 (e.g. Radeon AI PRO R9700 gfx1201)."""
  if not isinstance(device, str):
    return False
  try:
    tgt = str(Device.target_for(Device.canonicalize(device))).lower()
    return ("gfx12" in tgt) or ("(12," in tgt)
  except Exception:
    try:
      tgt = str(Device[Device.canonicalize(device)].renderer.target).lower()
      return ("gfx12" in tgt) or ("(12," in tgt)
    except Exception:
      return "gfx12" in device.lower()


def trellis_u16_per_tile(K: int | float) -> int:
  return 8 * k_to_k2(K)


def trellis_bytes_per_tile(K: int | float) -> int:
  return 16 * k_to_k2(K)


def exl3_moe_slot_bytes(K: int | float, in_features: int = 2048, out_features: int = 512) -> int:
  """Locked [trellis | suh | svh] slot byte stride (1024B-aligned for K in {3, 3.5, 4}):
     K=3.0 -> 398,336 B (389 KiB), K=3.5 -> 463,872 B (453 KiB), K=4.0 -> 529,408 B (517 KiB)."""
  trellis_b = (in_features // 16) * (out_features // 16) * trellis_bytes_per_tile(K)
  return trellis_b + (in_features + out_features) * 2


def _default_dense_k_splits(out_features: int, in_features: int, n_tok: int = 4) -> int:
  """Live-verified v4 Split-K policy for AMD:0 (28 CUs):
     - out_features >= 16384 (248320 lm_head): sk=1 (1940 WGs, 0 atomics -> 191 GB/s!)
     - out_features in {4096, 8192}: sk=4 (o8192: 64->256 WGs, o4096: 32->128 WGs, kills 28-CU tail wave!)
     - out_features == 2048 @ T=8: sk=4 (64 WGs, halves atomic contention at T=8)
     - out_features <= 2048 @ T<=6: sk=8 (2048 -> 128 WGs, 179 GB/s) / sk=16 (512/640 -> 64/80 WGs, 6-13x win!)"""
  if out_features >= 16384:
    return 1
  if out_features >= 4096:
    k_tiles = in_features // 16
    return 4 if (k_tiles % 4 == 0 and k_tiles // 4 >= 8) else 1
  n_wg_x = out_features // 128
  k_tiles = in_features // 16
  target = 64 if (n_tok >= 8 or n_wg_x < 16) else 128
  s = 1
  while n_wg_x * s < target and (k_tiles % (s * 2) == 0) and (k_tiles // (s * 2) >= 8):
    s *= 2
  return s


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
  float ca = (a > 65504.0f) ? 65504.0f : ((a < -65504.0f) ? -65504.0f : a);
  float cb = (b > 65504.0f) ? 65504.0f : ((b < -65504.0f) ? -65504.0f : b);
  return ((unsigned int)__builtin_bit_cast(unsigned short, (half)ca)) |
         (((unsigned int)__builtin_bit_cast(unsigned short, (half)cb)) << 16u);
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

static inline DEVICE_FN unsigned int exl3_bperm2(unsigned int idx, unsigned int w0, unsigned int w1) {
  int bo = (int)((idx & 31u) << 2);
  unsigned int lo = (unsigned int)__builtin_amdgcn_ds_bpermute(bo, (int)w0);
  unsigned int hi = (unsigned int)__builtin_amdgcn_ds_bpermute(bo, (int)w1);
  return (idx & 32u) ? hi : lo;
}
"""


def _gen_exl3_dq_helper(k2: int, nt: bool = False) -> str:
  """Generate compact 1-reg Exl3Meta + split exl3_load_raw / exl3_decode_raw / exl3_dq8_tile for K in {3..8}.

  For K in {3.0, 3.5, 4.0} (<=32 u32/tile): 1 SINGLE perfectly coalesced global_load_b32 per tile across Wave32
  + zero-LDS ds_bpermute_b32 broadcast (4x fewer global loads & -6 VGPRs on K=3.5, 0% nt overfetch on AMD:1!).
  """
  ld = (lambda p, idx: f"__builtin_nontemporal_load(({p}) + ({idx}))") if nt else (lambda p, idx: f"({p})[({idx})]")
  if k2 == 6:  # K = 3.0 (24 u32 / tile, 1 coalesced load/lane, 1-reg raw, 1-reg meta)
    return f"""
struct Exl3Meta {{ unsigned int p0; }};
struct Exl3Raw  {{ unsigned int w; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  int b1 = ((lane << 3) + 257) * 3;
  int b0 = b1 - 16, b2 = b1 + 21;
  int i0 = b0 >> 5; if (i0 >= 24) i0 -= 24;
  int i1 = (b2 - 1) >> 5; if (i1 >= 24) i1 -= 24;
  Exl3Meta m; m.p0 = (unsigned int)i0 | ((unsigned int)i1 << 5) | ((unsigned int)((-b2) & 31) << 10);
  return m;
}}
static inline DEVICE_FN Exl3Raw exl3_load_raw(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane) {{
  (void)m;
  Exl3Raw r;
  r.w = {ld('ptr', '(lane < 24 ? lane : 0)')};
  return r;
}}
static inline DEVICE_FN void exl3_decode_raw(Exl3Raw r, Exl3Meta m, h2_t out[4]) {{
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
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane, h2_t out[4]) {{
  exl3_decode_raw(exl3_load_raw(ptr, m, lane), m, out);
}}
"""
  if k2 == 7:  # K = 3.5 (28 u32 / tile, 1 coalesced load/lane [was 4!], 1-reg raw [-6 VGPRs!], 1-reg meta)
    return f"""
struct Exl3Meta {{ unsigned int p0; }};
struct Exl3Raw  {{ unsigned int w; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  int e7 = ((lane << 2) + 4) * 7 + 896;
  int e3 = e7 - 14;
  int lo7 = (e7 - 27) >> 5; if (lo7 >= 28) lo7 -= 28;
  int hi7 = (e7 - 1) >> 5;  if (hi7 >= 28) hi7 -= 28;
  int lo3 = (e3 - 27) >> 5; if (lo3 >= 28) lo3 -= 28;
  int hi3 = (e3 - 1) >> 5;  if (hi3 >= 28) hi3 -= 28;
  Exl3Meta m;
  m.p0 = (unsigned int)lo7 | ((unsigned int)hi7 << 5) | ((unsigned int)((-e7) & 31) << 10)
       | ((unsigned int)lo3 << 15) | ((unsigned int)hi3 << 20) | ((unsigned int)((-e3) & 31) << 25);
  return m;
}}
static inline DEVICE_FN Exl3Raw exl3_load_raw(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane) {{
  (void)m;
  Exl3Raw r;
  r.w = {ld('ptr', '(lane < 28 ? lane : 0)')};
  return r;
}}
static inline DEVICE_FN void exl3_decode_raw(Exl3Raw r, Exl3Meta m, h2_t out[4]) {{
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
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane, h2_t out[4]) {{
  exl3_decode_raw(exl3_load_raw(ptr, m, lane), m, out);
}}
"""
  if k2 == 8:  # K = 4.0 (32 u32 / tile, 1 coalesced 128B load/lane, 1-reg raw, 1 ds_bpermute!)
    return f"""
struct Exl3Meta {{ unsigned int p0; }};
struct Exl3Raw  {{ unsigned int w; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  Exl3Meta m; m.p0 = (unsigned int)((lane + 31) & 31) << 2;
  return m;
}}
static inline DEVICE_FN Exl3Raw exl3_load_raw(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane) {{
  (void)m;
  Exl3Raw r;
  r.w = {ld('ptr', 'lane')};
  return r;
}}
static inline DEVICE_FN void exl3_decode_raw(Exl3Raw r, Exl3Meta m, h2_t out[4]) {{
  unsigned int a = (unsigned int)__builtin_amdgcn_ds_bpermute((int)m.p0, (int)r.w);
  unsigned int b = r.w;
  unsigned int s = exl3_alignbit(a, b, 20u);
  out[0] = exl3_mul1_pair(s >> 8,    s >> 4);
  out[1] = exl3_mul1_pair(s,         b >> 16);
  out[2] = exl3_mul1_pair(b >> 12,   b >> 8);
  out[3] = exl3_mul1_pair(b >> 4,    b);
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane, h2_t out[4]) {{
  exl3_decode_raw(exl3_load_raw(ptr, m, lane), m, out);
}}
"""
  if k2 == 10:  # K = 5.0 (40 u32 / tile, 2 coalesced loads/lane [was 3!], 2-reg raw, 1-reg meta)
    return f"""
struct Exl3Meta {{ unsigned int p0; }};
struct Exl3Raw  {{ unsigned int w0, w1; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  unsigned int i2 = (unsigned int)(((40 * lane + 1319) >> 5) - 40);
  unsigned int i1 = i2 - 1u;
  unsigned int i0 = i1 ? (i1 - 1u) : 39u;
  Exl3Meta m; m.p0 = i0 | (i1 << 6) | (i2 << 12) | ((unsigned int)((24 - (lane << 3)) & 31) << 18);
  return m;
}}
static inline DEVICE_FN Exl3Raw exl3_load_raw(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane) {{
  (void)m;
  Exl3Raw r;
  r.w0 = {ld('ptr', 'lane')};
  r.w1 = {ld('ptr', '(lane < 8 ? (32 + lane) : 32)')};
  return r;
}}
static inline DEVICE_FN void exl3_decode_raw(Exl3Raw r, Exl3Meta m, h2_t out[4]) {{
  unsigned int u0 = exl3_bperm2(m.p0 & 63u, r.w0, r.w1);
  unsigned int u1 = exl3_bperm2((m.p0 >> 6) & 63u, r.w0, r.w1);
  unsigned int u2 = exl3_bperm2((m.p0 >> 12) & 63u, r.w0, r.w1);
  unsigned int sh = (m.p0 >> 18) & 31u;
  unsigned int lo = exl3_alignbit(u1, u2, sh);
  unsigned int mid = exl3_alignbit(u0, u1, sh);
  unsigned int m0 = exl3_alignbit(mid, lo, 20u);
  out[0] = exl3_mul1_pair(m0 >> 15, m0 >> 10);
  out[1] = exl3_mul1_pair(m0 >> 5,  m0);
  out[2] = exl3_mul1_pair(lo >> 15, lo >> 10);
  out[3] = exl3_mul1_pair(lo >> 5,  lo);
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane, h2_t out[4]) {{
  exl3_decode_raw(exl3_load_raw(ptr, m, lane), m, out);
}}
"""
  if k2 == 12:  # K = 6.0 (48 u32 / tile, 2 coalesced loads/lane [was 3!], 2-reg raw, 1-reg meta)
    return f"""
struct Exl3Meta {{ unsigned int p0; }};
struct Exl3Raw  {{ unsigned int w0, w1; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  unsigned int i2 = (unsigned int)(((48 * lane + 1583) >> 5) - 48);
  unsigned int i1 = i2 - 1u;
  unsigned int i0 = i1 ? (i1 - 1u) : 47u;
  Exl3Meta m; m.p0 = i0 | (i1 << 6) | (i2 << 12) | (((lane & 1) ? 0u : 16u) << 18);
  return m;
}}
static inline DEVICE_FN Exl3Raw exl3_load_raw(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane) {{
  (void)m;
  Exl3Raw r;
  r.w0 = {ld('ptr', 'lane')};
  r.w1 = {ld('ptr', '(lane < 16 ? (32 + lane) : 32)')};
  return r;
}}
static inline DEVICE_FN void exl3_decode_raw(Exl3Raw r, Exl3Meta m, h2_t out[4]) {{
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
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane, h2_t out[4]) {{
  exl3_decode_raw(exl3_load_raw(ptr, m, lane), m, out);
}}
"""
  if k2 == 14:  # K = 7.0 (56 u32 / tile, 2 coalesced loads/lane [was 3!], 2-reg raw, 1-reg meta)
    return f"""
struct Exl3Meta {{ unsigned int p0; }};
struct Exl3Raw  {{ unsigned int w0, w1; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  int t0 = (56 * lane + 1783) >> 5;
  unsigned int i0 = (unsigned int)(t0 >= 56 ? t0 - 56 : t0);
  unsigned int i1 = (i0 == 55u) ? 0u : (i0 + 1u);
  unsigned int i2 = (i1 == 55u) ? 0u : (i1 + 1u);
  Exl3Meta m; m.p0 = i0 | (i1 << 6) | (i2 << 12) | ((unsigned int)(((lane + 1) & 3) << 3) << 18);
  return m;
}}
static inline DEVICE_FN Exl3Raw exl3_load_raw(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane) {{
  (void)m;
  Exl3Raw r;
  r.w0 = {ld('ptr', 'lane')};
  r.w1 = {ld('ptr', '(lane < 24 ? (32 + lane) : 32)')};
  return r;
}}
static inline DEVICE_FN void exl3_decode_raw(Exl3Raw r, Exl3Meta m, h2_t out[4]) {{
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
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane, h2_t out[4]) {{
  exl3_decode_raw(exl3_load_raw(ptr, m, lane), m, out);
}}
"""
  if k2 == 16:  # K = 8.0 (64 u32 / tile, 2 coalesced 128B loads/lane [was 3!], 2-reg raw, 1-reg meta)
    return f"""
struct Exl3Meta {{ unsigned int p0; }};
struct Exl3Raw  {{ unsigned int w0, w1; }};
static inline DEVICE_FN Exl3Meta exl3_make_meta(int lane) {{
  Exl3Meta m;
  m.p0 = (unsigned int)((2 * lane + 63) & 63)
       | ((unsigned int)((2 * lane) & 63) << 6)
       | ((unsigned int)((2 * lane + 1) & 63) << 12);
  return m;
}}
static inline DEVICE_FN Exl3Raw exl3_load_raw(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane) {{
  (void)m;
  Exl3Raw r;
  r.w0 = {ld('ptr', 'lane')};
  r.w1 = {ld('ptr', '32 + lane')};
  return r;
}}
static inline DEVICE_FN void exl3_decode_raw(Exl3Raw r, Exl3Meta m, h2_t out[4]) {{
  unsigned int u0 = exl3_bperm2(m.p0 & 63u, r.w0, r.w1);
  unsigned int u1 = exl3_bperm2((m.p0 >> 6) & 63u, r.w0, r.w1);
  unsigned int u2 = exl3_bperm2((m.p0 >> 12) & 63u, r.w0, r.w1);
  out[0] = exl3_mul1_pair(exl3_alignbit(u0, u1, 24u), u1 >> 16);
  out[1] = exl3_mul1_pair(u1 >> 8,                    u1);
  out[2] = exl3_mul1_pair(exl3_alignbit(u1, u2, 24u), u2 >> 16);
  out[3] = exl3_mul1_pair(u2 >> 8,                    u2);
}}
static inline DEVICE_FN void exl3_dq8_tile(const unsigned int* __restrict__ ptr, Exl3Meta m, int lane, h2_t out[4]) {{
  exl3_decode_raw(exl3_load_raw(ptr, m, lane), m, out);
}}
"""
  raise ValueError(f"Unsupported k2={k2}")


def _gen_dedup_compact4_helper(n_tok: int) -> str:
  """1-Wave32 parallel ballot dedup capping each entry at <=4 slots + ballot==0 fast-exit (580 B LDS, I-cache compact!)."""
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
  #pragma unroll 4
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
  #pragma unroll 4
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
  #pragma unroll 4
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
# 2. TinyGrad Custom HIP Launchers (standalone, @TinyJit + AOT-export safe)
# =============================================================================
def _launch_hip(
  out_shape: tuple[int, ...], out_dtype, device: str,
  kname: str, src: str, gsize: tuple[int, int, int], lsize: tuple[int, int, int],
  *inputs: Tensor,
) -> Tensor:
  out = Tensor(UOp.alloc(out_shape, out_dtype, device=Device.canonicalize(device), bind_on_realize=False))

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


def _launch_hip_multi(
  out_specs: list[tuple[tuple[int, ...], Any]], device: str,
  kname: str, src: str, gsize: tuple[int, int, int], lsize: tuple[int, int, int],
  *inputs: Tensor,
) -> tuple[Tensor, ...]:
  dev_c = Device.canonicalize(device)
  outs = [Tensor(UOp.alloc(sh, dt, device=dev_c, bind_on_realize=False)) for sh, dt in out_specs]
  n_out = len(outs)

  def fxn(*params: UOp) -> UOp:
    bparams = tuple(p.base for p in params)
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize,
      params=bparams, globals=tuple(range(len(bparams))),
      outs=tuple(range(n_out)), ins=tuple(range(n_out, len(bparams))),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

  res = Tensor.custom_kernel(*outs, *inputs, fxn=fxn)
  return tuple(res[:n_out])


def _launch_hip_inplace(
  out_buf: Tensor, device: str,
  kname: str, src: str, gsize: tuple[int, int, int], lsize: tuple[int, int, int],
  *inputs: Tensor,
) -> Tensor:
  """Launch HIP kernel that modifies out_buf in-place (e.g., global_atomic_fadd_f32 after fused zeroing)."""
  def fxn(*params: UOp) -> UOp:
    bparams = tuple(p.base for p in params)
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize,
      params=bparams, globals=tuple(range(len(bparams))),
      outs=(0,), ins=tuple(range(len(bparams))),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

  return Tensor.custom_kernel(out_buf, *inputs, fxn=fxn)[0]


def _launch_hip_with_scratch(
  out_shape: tuple[int, ...], out_dtype, scratch_buf: Tensor, device: str,
  kname: str, src: str, gsize: tuple[int, int, int], lsize: tuple[int, int, int],
  *inputs: Tensor,
) -> Tensor:
  """Launch HIP kernel returning a new output tensor while reading+modifying scratch_buf in-place."""
  out = Tensor(UOp.alloc(out_shape, out_dtype, device=Device.canonicalize(device), bind_on_realize=False))

  def fxn(*params: UOp) -> UOp:
    bparams = tuple(p.base for p in params)
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize,
      params=bparams, globals=tuple(range(len(bparams))),
      outs=(0, 1), ins=tuple(range(1, len(bparams))),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

  return Tensor.custom_kernel(out, scratch_buf, *inputs, fxn=fxn)[0]


def _launch_hip_dyn(
  out_shape: tuple[int, ...], out_dtype, device: str,
  kname: str, src: str, gsize: Any, lsize: tuple[int, int, int],
  inputs: tuple[Tensor, ...],
  scalar_uops: tuple[UOp, ...] = (),
) -> Tensor:
  """Launch HIP kernel with dynamic int32 scalar UOp args (e.g. symbolic `toks`) & callable `gsize(bparams)`."""
  from dataclasses import replace as _dc_replace
  out = Tensor(UOp.alloc(out_shape, out_dtype, device=Device.canonicalize(device), bind_on_realize=False))
  buf_uops = [out.uop, *(t.uop for t in inputs)]
  n_bufs = len(buf_uops)

  def fxn(*params: UOp) -> UOp:
    bparams = tuple(
      p.base if i < n_bufs else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
      for i, p in enumerate(params)
    )
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    gs_res = gsize(bparams) if callable(gsize) else gsize
    pinfo = ProgramInfo(
      global_size=gs_res, local_size=lsize,
      params=bparams, globals=tuple(range(n_bufs)),
      outs=(0,), ins=tuple(range(1, n_bufs)),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

  return Tensor(UOp.custom_kernel(*buf_uops, *scalar_uops, fxn=fxn)[0])


# =============================================================================
# 3. Family 1: Dense EXL3 Decode (Split-K + 2-Stage Prefetch + Fused H_128 Epilogue)
# =============================================================================
@functools.cache
def _gen_exl3_had128_suh(
  n_tok: int, in_features: int, *, in_fp16: bool = True, zero_out_features: int = 0,
  dyn_tok: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Zero-LDS Wave32 pre-pass: x_rot = H_128(suh * x) -> fp16, optionally zeroing out_f32 in the SAME launch!"""
  assert in_features % 128 == 0 and n_tok >= 1 and zero_out_features % 128 == 0
  in_chunks = in_features // 128
  out_chunks = zero_out_features // 128
  n_chunks = max(in_chunks, out_chunks)
  in_t = "half" if in_fp16 else "float"
  ztag = f"_z{zero_out_features}" if zero_out_features > 0 else ""
  dtag = "_dyn" if dyn_tok else ""
  kname = f"rdna3_exl3_had128_suh_t{n_tok}_i{in_features}_{'f16' if in_fp16 else 'f32'}{ztag}{dtag}"
  if zero_out_features > 0:
    params = f"""half* __restrict__ x_rot,
    float* __restrict__ out_zero,
    const {in_t}* __restrict__ x,
    const half* __restrict__ suh"""
    body_code = f"""if (chunk < {in_chunks}) {{
    int off = chunk * 128 + lane * 4;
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
    int off = chunk * 128 + lane * 4;
    float* zp = out_zero + (size_t)tok * {zero_out_features}u + off;
    zp[0] = 0.0f; zp[1] = 0.0f; zp[2] = 0.0f; zp[3] = 0.0f;
  }}"""
  else:
    params = f"""half* __restrict__ x_rot,
    const {in_t}* __restrict__ x,
    const half* __restrict__ suh"""
    body_code = f"""int off = chunk * 128 + lane * 4;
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

  if dyn_tok:
    params += ",\n    int n_tok_real"
    dyn_guard = "  if (tok >= WAVE_UNIFORM(n_tok_real)) return;\n"
  else:
    dyn_guard = ""

  src = _HIP_EXL3_COMMON + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    {params}) {{
  int chunk = (int)__ockl_get_group_id(0);
  int tok   = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
{dyn_guard}  {body_code}
}}
"""
  return src, (n_chunks, n_tok, 1), (32, 1, 1), kname


@functools.cache
def _gen_exl3_dense_decode(
  n_tok: int, K: int | float, out_features: int, in_features: int, *,
  out_fp16: bool = False, nt: bool = False, k_splits: int = 1, prefetch: bool | None = None,
  full_out_features: int = 0, shortlist_prefix: int = 0, special_base: int = 0,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  v4 RDNA3 Dense EXL3 decode kernel (T in {1..8}, K in {3..8}) + FR-Spec Shortlist support:
    - out_features >= 4096 (sk=1, prefetch=False): v1 direct loop (lowest VGPRs, 0 atomics -> 164-203 GB/s!).
    - out_features <= 2048 (sk=4..16, prefetch=True for T<=6): linear Split-K + 2-stage prefetch (4-13x faster!).
    - shortlist_prefix > 0 (FR-Spec lm_head): evaluates exact 128-col H_128 blocks for [0..shortlist_prefix) AND
      the covering 128-col blocks of [special_base..special_base + (out_features - shortlist_prefix)), writing
      exact logits into [0..out_features) even when special_base (e.g. 248040) is NOT 128-aligned!
  """
  k2 = k_to_k2(K)
  assert n_tok in (1, 2, 3, 4, 5, 6, 7, 8), f"Unsupported decode n_tok={n_tok}"
  assert in_features % 128 == 0 and k_splits >= 1
  w_out_f = full_out_features if full_out_features > 0 else out_features
  assert w_out_f % 128 == 0
  if shortlist_prefix > 0:
    assert shortlist_prefix % 128 == 0 and out_features >= shortlist_prefix and k_splits == 1
    tail_count = out_features - shortlist_prefix
    prefix_blocks = shortlist_prefix // 128
    sb_blk0 = special_base // 128
    tail_blocks = ((special_base + tail_count - 1) // 128 - sb_blk0 + 1) if tail_count > 0 else 0
    assert (sb_blk0 + tail_blocks) * 128 <= w_out_f
    n_wg_x = prefix_blocks + tail_blocks
  else:
    assert out_features % 128 == 0 and w_out_f == out_features
    tail_count = 0
    prefix_blocks = out_features // 128
    sb_blk0 = 0
    n_wg_x = prefix_blocks

  k_tiles = in_features // 16
  assert k_tiles % k_splits == 0
  kt_per_split = k_tiles // k_splits
  if k_splits > 1:
    assert not out_fp16, "Split-K atomicAdd requires fp32 output buffer (cast after if fp16 desired)"
  use_pref = (out_features <= 8192 and n_tok < 8 and shortlist_prefix == 0) if prefetch is None else prefetch
  n_tiles = w_out_f // 16
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  out_t = "half" if out_fp16 else "float"
  stag = f"_sk{k_splits}" if k_splits > 1 else ""
  ptag = "_pf" if use_pref else ""
  sltag = f"_sl{shortlist_prefix}_sb{special_base}_fo{w_out_f}" if shortlist_prefix > 0 else ""
  kname = f"rdna3_exl3_dense_t{n_tok}_k{k2_tag(k2)}_o{out_features}_i{in_features}{stag}{ptag}{sltag}_{'f16' if out_fp16 else 'f32'}{'_nt' if nt else ''}"

  acc_decls = "\n  ".join(f"float a0_{t} = 0.0f, a1_{t} = 0.0f;" for t in range(n_tok))
  dot_lines_lds = "\n    ".join(
    f"{{ const h2_t* xp = (const h2_t*)(&smem.x_lds[{t}][k_loc]); "
    f"h2_t x0 = xp[r0_h2]; h2_t x1 = xp[r0_h2 + 4]; "
    f"a0_{t} = fdot2_u32(w[0], x0, a0_{t}); a0_{t} = fdot2_u32(w[1], x1, a0_{t}); "
    f"a1_{t} = fdot2_u32(w[2], x0, a1_{t}); a1_{t} = fdot2_u32(w[3], x1, a1_{t}); }}"
    for t in range(n_tok)
  )
  red_lines = "\n  ".join(
    f"{{ float s0 = quad_sum(a0_{t}), s1 = quad_sum(a1_{t}); "
    f"if (q == 0) {{ smem.lds_y[{t}][wave * 16 + c0] = s0; smem.lds_y[{t}][wave * 16 + c0 + 8] = s1; }} }}"
    for t in range(n_tok)
  )

  if shortlist_prefix > 0:
    blk_map = f"int w_blk = (gidx0 < {prefix_blocks}) ? gidx0 : ({sb_blk0} + (gidx0 - {prefix_blocks}));"
    col_init = "int col_base = w_blk * 128;\n  int n_tile   = w_blk * 8 + wave;"
    cast_v = "(half)" if out_fp16 else ""
    prefix_store = (
      f"h2_t* dp = (h2_t*)(out + (size_t)wave * {out_features}u + col_base + off);\n"
      f"      dp[0] = pack_f2_h2(h0, h1); dp[1] = pack_f2_h2(h2, h3);"
      if out_fp16
      else f"float* dp = out + (size_t)wave * {out_features}u + col_base + off;\n"
           f"      dp[0] = h0; dp[1] = h1; dp[2] = h2; dp[3] = h3;"
    )
    ep_store = f"""if (gidx0 < {prefix_blocks}) {{
      {prefix_store}
    }} else {{
      {out_t}* row_p = out + (size_t)wave * {out_features}u + {shortlist_prefix};
      int c0_v = col_base + off;
      if (c0_v + 0 >= {special_base} && c0_v + 0 < {special_base + tail_count}) row_p[c0_v + 0 - {special_base}] = {cast_v}h0;
      if (c0_v + 1 >= {special_base} && c0_v + 1 < {special_base + tail_count}) row_p[c0_v + 1 - {special_base}] = {cast_v}h1;
      if (c0_v + 2 >= {special_base} && c0_v + 2 < {special_base + tail_count}) row_p[c0_v + 2 - {special_base}] = {cast_v}h2;
      if (c0_v + 3 >= {special_base} && c0_v + 3 < {special_base + tail_count}) row_p[c0_v + 3 - {special_base}] = {cast_v}h3;
    }}"""
    kt_init = "int kt0 = 0;"
  else:
    blk_map = ""
    col_init = "int col_base = gidx0 * 128;\n  int n_tile   = gidx0 * 8 + wave;"
    if k_splits > 1:
      ep_store = f"""float* dp = out + (size_t)wave * {out_features}u + col_base + off;
    ATOMIC_ADD_F32(dp + 0, h0); ATOMIC_ADD_F32(dp + 1, h1);
    ATOMIC_ADD_F32(dp + 2, h2); ATOMIC_ADD_F32(dp + 3, h3);"""
      kt_init = f"int kt0 = (int)__ockl_get_group_id(1) * {kt_per_split};"
    elif out_fp16:
      ep_store = f"""h2_t* dp = (h2_t*)(out + (size_t)wave * {out_features}u + col_base + off);
    dp[0] = pack_f2_h2(h0, h1);
    dp[1] = pack_f2_h2(h2, h3);"""
      kt_init = "int kt0 = 0;"
    else:
      ep_store = f"""float* dp = out + (size_t)wave * {out_features}u + col_base + off;
    dp[0] = h0; dp[1] = h1; dp[2] = h2; dp[3] = h3;"""
      kt_init = "int kt0 = 0;"

  # LDS-cached x_rot (decouples x_rot onto lgkmcnt + frees 2*T VGPRs!) + PING-PONG r0/r1 (i+=2) software pipeline!
  # Zero `cur = nxt` register copy -> ZERO s_waitcnt vmcnt(0) inside hot K-loop + -2 VGPRs!
  chunk_kt = 32 if (kt_per_split % 32 == 0) else (16 if (kt_per_split % 16 == 0) else (8 if (kt_per_split % 8 == 0) else kt_per_split))
  assert chunk_kt >= 2 and chunk_kt % 2 == 0, f"Expected even chunk_kt >= 2, got {chunk_kt}"
  n_chunks = kt_per_split // chunk_kt
  chunk_elems = chunk_kt * 16
  chunk_h2 = chunk_elems // 2
  if n_tok >= 8:
    load_x_body = f"""#pragma nounroll
      for (int t = 0; t < {n_tok}; t++) {{
        ((h2_t*)&smem.x_lds[t][0])[tid] = ((const h2_t*)(x_rot + t * {in_features} + k_chunk_base))[tid];
      }}"""
  else:
    load_x_body = "\n      ".join(
      f"((h2_t*)&smem.x_lds[{t}][0])[tid] = ((const h2_t*)(x_rot + {t * in_features} + k_chunk_base))[tid];"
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
  inner_chunk_loop = f"""#define STEP_DENSE(RAW_V, K_LOC) do {{ \\
      h2_t w[4]; \\
      exl3_decode_raw((RAW_V), meta, w); \\
      int k_loc = (K_LOC); \\
      {dot_lines_lds.replace(chr(10), ' ')} \\
    }} while (0)
    Exl3Raw r0 = exl3_load_raw(tp, meta, lane);
    Exl3Raw r1;
    tp += {row_stride_u32}u;
{pp_loop}
    r1 = exl3_load_raw(tp, meta, lane);
    tp += {row_stride_u32}u;
    STEP_DENSE(r0, {(chunk_kt - 2) * 16});
    STEP_DENSE(r1, {(chunk_kt - 1) * 16});
    #undef STEP_DENSE"""
  if n_chunks > 1:
    k_loop_code = f"""int tid = wave * 32 + lane;
  #pragma nounroll
  for (int ch = 0; ch < {n_chunks}; ch++) {{
    int k_chunk_base = (kt0 + ch * {chunk_kt}) * 16;
    {load_x_code}
    WG_BARRIER();
    {inner_chunk_loop}
    WG_BARRIER();
  }}"""
  else:
    k_loop_code = f"""int tid = wave * 32 + lane;
  int k_chunk_base = kt0 * 16;
  {load_x_code}
  WG_BARRIER();
  {inner_chunk_loop}
  WG_BARRIER();"""

  src = _HIP_EXL3_COMMON + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    {out_t}* __restrict__ out,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh) {{
  SHARED_MEM union {{
    half  x_lds[{n_tok}][{chunk_elems}];
    float lds_y[{n_tok}][128];
  }} smem;
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  {blk_map}
  {col_init}
  int q        = lane & 3;
  int r0_h2    = q;
  int c0       = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  {acc_decls}

  {kt_init}
  const unsigned int* tp = trellis + (size_t)kt0 * {row_stride_u32}u + (size_t)n_tile * {tile_u32}u;
  {k_loop_code}

  {red_lines}
  WG_BARRIER();

  if (wave < {n_tok}) {{
    int off = lane * 4;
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


def exl3_dense_decode(
  x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
  K: int | float, out_features: int, in_features: int, *,
  out_fp16: bool = False, nt: bool = False, k_splits: int | None = None,
  full_out_features: int = 0, shortlist_prefix: int = 0, special_base: int = 0,
) -> Tensor:
  """Drop-in EXL3 dense decode (T in {1..8}) returning (1, T, out_features) — strictly 2 launches!"""
  dev = trellis.device
  assert isinstance(dev, str)
  n_tok = int(x.numel()) // in_features
  assert int(x.numel()) == n_tok * in_features
  in_fp16 = (x.dtype == dtypes.float16)
  x_flat = x.contiguous().reshape(n_tok, in_features)
  if shortlist_prefix > 0:
    full_out_f = full_out_features if full_out_features > 0 else int(svh.numel())
    h_src, h_gs, h_ls, h_kn = _gen_exl3_had128_suh(n_tok, in_features, in_fp16=in_fp16)
    x_rot = _launch_hip((n_tok, in_features), dtypes.float16, dev, h_kn, h_src, h_gs, h_ls, x_flat, suh)
    d_src, d_gs, d_ls, d_kn = _gen_exl3_dense_decode(
      n_tok, K, out_features, in_features, out_fp16=out_fp16, nt=nt, k_splits=1,
      full_out_features=full_out_f, shortlist_prefix=shortlist_prefix, special_base=special_base,
    )
    out_dt = dtypes.float16 if out_fp16 else dtypes.float32
    out = _launch_hip((n_tok, out_features), out_dt, dev, d_kn, d_src, d_gs, d_ls, trellis, x_rot, svh)
    return out.reshape(1, n_tok, out_features)
  ks = _default_dense_k_splits(out_features, in_features, n_tok) if k_splits is None else k_splits
  if ks > 1:
    h_src, h_gs, h_ls, h_kn = _gen_exl3_had128_suh(n_tok, in_features, in_fp16=in_fp16, zero_out_features=out_features)
    x_rot, out_z = _launch_hip_multi(
      [((n_tok, in_features), dtypes.float16), ((n_tok, out_features), dtypes.float32)],
      dev, h_kn, h_src, h_gs, h_ls, x_flat, suh,
    )
    d_src, d_gs, d_ls, d_kn = _gen_exl3_dense_decode(
      n_tok, K, out_features, in_features, out_fp16=False, nt=nt, k_splits=ks,
    )
    out = _launch_hip_inplace(out_z, dev, d_kn, d_src, d_gs, d_ls, trellis, x_rot, svh)
    if out_fp16:
      out = out.cast(dtypes.float16)
    return out.reshape(1, n_tok, out_features)
  h_src, h_gs, h_ls, h_kn = _gen_exl3_had128_suh(n_tok, in_features, in_fp16=in_fp16)
  x_rot = _launch_hip((n_tok, in_features), dtypes.float16, dev, h_kn, h_src, h_gs, h_ls, x_flat, suh)
  d_src, d_gs, d_ls, d_kn = _gen_exl3_dense_decode(n_tok, K, out_features, in_features, out_fp16=out_fp16, nt=nt, k_splits=1)
  out_dt = dtypes.float16 if out_fp16 else dtypes.float32
  out = _launch_hip((n_tok, out_features), out_dt, dev, d_kn, d_src, d_gs, d_ls, trellis, x_rot, svh)
  return out.reshape(1, n_tok, out_features)


# =============================================================================
# 4. Family 2: Dense EXL3 WMMA 16x16x16 Prefill (M_TILE=64/32, 2-stage prefetch, dynamic toks)
# =============================================================================
@functools.cache
def _gen_exl3_dense_wmma(
  K: int | float, out_features: int, in_features: int, n_tok: int, *,
  out_fp16: bool = False, nt: bool = False, m_tile: int = 64, dyn_tok: bool = False,
  rdna4: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  Pipelined RDNA3/RDNA4 WMMA 16x16x16 Dense EXL3 Prefill (M_TILE=64 or 32, N_TILE=128 = 8 waves x 16 cols):
    - 2-stage software prefetching (cur/nxt via exl3_load_raw/exl3_decode_raw) overlaps global trellis loads
      with mul1 decode + 4x WMMA (M_TILE=64 -> 2x fewer trellis reads & decodes, V<=80, 0B spills, EFF=32/32!).
    - Optional `dyn_tok=True`: takes trailing `int n_tok_real` arg for dynamic Y-grid + OOB-safe load/store!
    - ZERO intermediate FP16 weight matrix, ZERO WG_BARRIER in K-loop, fused H_128 + svh epilogue!
  """
  k2 = k_to_k2(K)
  assert m_tile in (32, 64), f"unsupported m_tile={m_tile}"
  assert out_features % 128 == 0 and in_features % 128 == 0 and n_tok % m_tile == 0
  n_wg_x = out_features // 128
  n_wg_y = n_tok // m_tile
  n_tiles = out_features // 16
  k_tiles = in_features // 16
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  out_t = "half" if out_fp16 else "float"
  mtag = "_m64" if m_tile == 64 else ""
  dtag = "_dyn" if dyn_tok else ""
  arch_pfx = "rdna4" if rdna4 else "rdna3"
  kname = f"{arch_pfx}_exl3_wmma_t{n_tok}{mtag}_k{k2_tag(k2)}_o{out_features}_i{in_features}_{'f16' if out_fp16 else 'f32'}{'_nt' if nt else ''}{dtag}"

  if out_fp16:
    ep_store = f"""h2_t* dp = (h2_t*)(out + (size_t)(m_sub + row) * {out_features}u + col_base + lane * 4);
        dp[0] = pack_f2_h2(h0, h1); dp[1] = pack_f2_h2(h2, h3);"""
  else:
    ep_store = f"""float* dp = out + (size_t)(m_sub + row) * {out_features}u + col_base + lane * 4;
        dp[0] = h0; dp[1] = h1; dp[2] = h2; dp[3] = h3;"""

  params = f"""{out_t}* __restrict__ out,
    const unsigned int* __restrict__ trellis,
    const half* __restrict__ x_rot,
    const half* __restrict__ svh"""
  if dyn_tok:
    params += ",\n    int n_tok_real"

  n_subs = m_tile // 16
  if m_tile == 64:
    a_type = "u2_a4"
    a_step = 4  # 4 x u2_a4 = 16 halves = 1 k-tile
    a_lrow_expr = "wave * 8 + (lane >> 2)"
    a_col_expr = "(lane & 3) * 4"
  else:
    a_type = "h2_t"
    a_step = 8  # 8 x h2_t = 16 halves = 1 k-tile
    a_lrow_expr = "wave * 4 + (lane >> 3)"
    a_col_expr = "(lane & 7) * 2"

  if dyn_tok:
    dyn_entry = f"""  int m_base   = gidx1 * {m_tile};
  int n_real   = WAVE_UNIFORM(n_tok_real);
  if (m_base >= n_real) return;
  int rmax     = (n_real > 0) ? (n_real - 1) : 0;"""
    a_row_clamp = "  if (a_r > rmax) a_r = rmax;\n"
    ep_guard_open = "if (m_sub + row < n_real) {"
    ep_guard_close = "}"
  else:
    dyn_entry = f"  int m_base   = gidx1 * {m_tile};"
    a_row_clamp = ""
    ep_guard_open = ""
    ep_guard_close = ""

  frag_t = "half8" if rdna4 else "half16"
  k_sub_off = "half_w * 8" if rdna4 else "0"
  wmma_op = "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12" if rdna4 else "WMMA_F16_F32"
  y_row_expr = "half_w * 8 + j" if rdna4 else "j * 2 + half_w"

  acc_decls = "\n".join(f"  float8 c{s}_acc = {{0,0,0,0,0,0,0,0}};" for s in range(n_subs))
  wmma_a_loads = "\n".join(
    f"    {frag_t} a{s}_frag = *((const {frag_t}*)(&smem.main.a_lds[{s * 16} + lane16][{k_sub_off}])); \\"
    for s in range(n_subs)
  )
  wmma_ops = "\n".join(
    f"    c{s}_acc = {wmma_op}(a{s}_frag, b_frag, c{s}_acc); \\"
    for s in range(n_subs)
  )
  if n_subs == 4:
    acc_sel = "(sub == 0) ? c0_acc : ((sub == 1) ? c1_acc : ((sub == 2) ? c2_acc : c3_acc))"
  else:
    acc_sel = "(sub == 0) ? c0_acc : c1_acc"

  src = _HIP_EXL3_COMMON + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    {params}) {{
  SHARED_MEM union {{
    struct {{
      half a_lds[{m_tile}][24];   // 3,072 B (m64) / 1,536 B (m32), 16B-aligned -> ds_load_b128!
      half b_lds[8][16][18];      // 4,608 B -> 7,680 B <= 8,192 B (EFF=32/32!)
    }} main;
    float y_lds[16][128];         // 8,192 B (epilogue 16 rows x 128 cols)
  }} smem;

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
{dyn_entry}
  int lane16 = lane & 15;
  int half_w = lane >> 4;

  int col_base = gidx0 * 128;
  int n_tile   = gidx0 * 8 + wave;
  int r0_h2    = lane & 3;
  int c0       = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

{acc_decls}

  int a_lrow = {a_lrow_expr};
  int a_r    = m_base + a_lrow;
{a_row_clamp}  int a_col  = {a_col_expr};
  const {a_type}* a_src = (const {a_type}*)(x_rot + (size_t)a_r * {in_features}u + a_col);
  {a_type}* a_dst = ({a_type}*)(&smem.main.a_lds[a_lrow][a_col]);
  const unsigned int* tp = trellis + (size_t)n_tile * {tile_u32}u;

  #define DENSE_WMMA_STEP(CUR_W, CUR_A) do {{ \\
    *a_dst = (CUR_A); \\
    h2_t w[4]; \\
    exl3_decode_raw((CUR_W), meta, w); \\
    h2_t* b0 = (h2_t*)(&smem.main.b_lds[wave][c0][0]); \\
    h2_t* b1 = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][0]); \\
    b0[r0_h2]     = w[0]; \\
    b0[r0_h2 + 4] = w[1]; \\
    b1[r0_h2]     = w[2]; \\
    b1[r0_h2 + 4] = w[3]; \\
    WG_BARRIER(); \\
    {frag_t} b_frag = *((const {frag_t}*)(&smem.main.b_lds[wave][lane16][{k_sub_off}])); \\
{wmma_a_loads}
{wmma_ops}
    WG_BARRIER(); \\
  }} while (0)

  // Peeled unconditional 2-stage software pipeline (cur/nxt trellis + a_cur/a_nxt cooperative a_lds!)
  Exl3Raw cur = exl3_load_raw(tp, meta, lane);
  {a_type} a_cur = *a_src;
  tp += {row_stride_u32}u;
  a_src += {a_step};
  #pragma nounroll
  for (int kt = 0; kt < {k_tiles - 1}; kt++) {{
    Exl3Raw nxt = exl3_load_raw(tp, meta, lane);
    {a_type} a_nxt = *a_src;
    DENSE_WMMA_STEP(cur, a_cur);
    cur = nxt;
    a_cur = a_nxt;
    tp += {row_stride_u32}u;
    a_src += {a_step};
  }}
  DENSE_WMMA_STEP(cur, a_cur);
  #undef DENSE_WMMA_STEP

  const half* sp = svh + col_base + lane * 4;
  float s0 = (float)sp[0], s1 = (float)sp[1], s2 = (float)sp[2], s3 = (float)sp[3];
  #pragma nounroll
  for (int sub = 0; sub < {n_subs}; sub++) {{
    WG_BARRIER();
    float8 acc = {acc_sel};
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      smem.y_lds[{y_row_expr}][wave * 16 + lane16] = acc[j];
    }}
    WG_BARRIER();
    int m_sub = m_base + sub * 16;
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r;
      {ep_guard_open}
      float h0 = smem.y_lds[row][lane * 4 + 0];
      float h1 = smem.y_lds[row][lane * 4 + 1];
      float h2 = smem.y_lds[row][lane * 4 + 2];
      float h3 = smem.y_lds[row][lane * 4 + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      h0 *= s0; h1 *= s1; h2 *= s2; h3 *= s3;
      {ep_store}
      {ep_guard_close}
    }}
  }}
}}
"""
  return src, (n_wg_x, n_wg_y, 1), (32, 8, 1), kname


def exl3_dense_prefill_wmma(
  x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
  K: int | float, out_features: int, in_features: int, *,
  out_fp16: bool = False, nt: bool = False,
  n_tok_sym: int | UOp | None = None,
) -> Tensor:
  """Drop-in EXL3 dense WMMA prefill (T=128, 512, or any multiple of 32) returning (1, T, out_features).

  When `n_tok_sym` is provided (TinyGrad symbolic `Variable("toks", 1, T)` or int), both `had128_suh` and
  `rdna3_exl3_wmma` launch with dynamic Y-grids sized to `n_tok_sym` and guard OOB rows safely.
  """
  dev = trellis.device
  assert isinstance(dev, str)
  rdna4 = is_rdna4_device(dev)
  n_tok = int(x.numel()) // in_features
  assert int(x.numel()) == n_tok * in_features and n_tok % 32 == 0
  in_fp16 = (x.dtype == dtypes.float16)
  x_flat = x.contiguous().reshape(n_tok, in_features)
  m_tile = 64 if (n_tok >= 64 and n_tok % 64 == 0) else 32
  out_dt = dtypes.float16 if out_fp16 else dtypes.float32

  if n_tok_sym is not None:
    if isinstance(n_tok_sym, UOp):
      tr_uop = UOp.variable("toks", 0, max(n_tok, 1)).bind(int(n_tok_sym.arg)) if n_tok_sym.op is Ops.CONST else n_tok_sym
    else:
      tr_uop = UOp.variable("toks", 0, max(n_tok, 1)).bind(int(n_tok_sym))
    h_src, _, h_ls, h_kn = _gen_exl3_had128_suh(n_tok, in_features, in_fp16=in_fp16, dyn_tok=True)
    h_gs_dyn = lambda bp, _ic=in_features // 128: (_ic, bp[-1], 1)
    x_rot = _launch_hip_dyn(
      (n_tok, in_features), dtypes.float16, dev, h_kn, h_src, h_gs_dyn, h_ls,
      (x_flat, suh), (tr_uop,),
    )
    w_src, _, w_ls, w_kn = _gen_exl3_dense_wmma(
      K, out_features, in_features, n_tok, out_fp16=out_fp16, nt=nt, m_tile=m_tile, dyn_tok=True, rdna4=rdna4,
    )
    w_gs_dyn = lambda bp, _nx=out_features // 128, _mt=m_tile: (_nx, (bp[-1] + (_mt - 1)) // _mt, 1)
    out = _launch_hip_dyn(
      (n_tok, out_features), out_dt, dev, w_kn, w_src, w_gs_dyn, w_ls,
      (trellis, x_rot, svh), (tr_uop,),
    )
  else:
    h_src, h_gs, h_ls, h_kn = _gen_exl3_had128_suh(n_tok, in_features, in_fp16=in_fp16)
    x_rot = _launch_hip((n_tok, in_features), dtypes.float16, dev, h_kn, h_src, h_gs, h_ls, x_flat, suh)
    w_src, w_gs, w_ls, w_kn = _gen_exl3_dense_wmma(
      K, out_features, in_features, n_tok, out_fp16=out_fp16, nt=nt, m_tile=m_tile, rdna4=rdna4,
    )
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
  y_slices: int = 8, in_fp16: bool = True, nt: bool = False,
  zero_dn_out: bool = False, zero_dn_done: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  v5 Pipelined Split-K=4 + Split-G/U=2 (32 WGs/expert) EXL3 MoE GU decode (T in {4..8}, K in {3,3.5,4}, hot-patch ABI!):
    - FULL 32 WGs/expert (4 col_blks x 4 K-splits x 2 gate/up), Grid=(32, 8, 1) = 256 WGs on BOTH AMD:0 & AMD:1!
    - UNCONDITIONAL 3-ahead software pipeline (p0/p1/p2/p3 + clamped loads -> true s_waitcnt vmcnt(2/3), ZERO vmcnt(0)!).
    - ZERO kb outer loop (32 k_tiles/WG = identical to DN!), 4.5 KB LDS, only 3 WG_BARRIERs/expert!
    - Writes 2x-smaller coalesced fp16 partials gu_h[n_slots_tot, 2, 4, 512] (256 KB @ T=4, 512 KB @ T=8)
      inside existing gu_part buffer (100% hot-patch ABI compatible!).
  """
  k2 = k_to_k2(K)
  assert n_tok in (4, 5, 6, 7, 8) and out_features == 512 and in_features == 2048
  n_wg_x = (out_features // 128) * 4 * 2  # 4 col_blks * 4 k_splits * 2 (gate/up) = 32 WGs/expert!
  eff_y = max(y_slices, 16) if not nt else max(y_slices, 8)
  assert n_wg_x * eff_y >= 64 or not nt, f"Phoenix DPM rule: APU must launch >=64 WGs, got {n_wg_x * eff_y}"
  n_tiles = out_features // 16  # 32
  k_tiles = in_features // 16   # 128 -> 32 per k_split
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  trellis_bytes = k_tiles * row_stride_u32 * 4
  suh_off = trellis_bytes
  svh_off = trellis_bytes + in_features * 2
  slot_bytes = svh_off + out_features * 2
  in_t = "half" if in_fp16 else "float"
  ztag = ("_zdnd" if zero_dn_done else "_zdn") if zero_dn_out else ""
  kname = f"rdna3_exl3_moe_gu32_t{n_tok}_k{k2_tag(k2)}_f32p_s{n_slots}_y{eff_y}{ztag}{'_nt' if nt else ''}_pk_{'if16' if in_fp16 else 'if32'}"

  out_params = "float* __restrict__ gu_part,\n    float* __restrict__ out_dn_zero," if zero_dn_out else "float* __restrict__ gu_part,"
  done_zero_stmt = f"\n    if (gidx0 == 0 && wave == 0 && lane < 16) out_dn_zero[{n_tok * 2048}u + lane] = 0.0f;" if zero_dn_done else ""
  zero_dn_code = f"""if (gidx1 == 0 && gidx0 < 8) {{
    // 8 WGs x 8 waves x 32 lanes = 2048 cols/tok zeroed in 1 coalesced pass (0 extra launch!)
    int zcol = gidx0 * 256 + wave * 32 + lane;
    #pragma unroll
    for (int t = 0; t < {n_tok}; t++) {{
      out_dn_zero[t * 2048 + zcol] = 0.0f;
    }}{done_zero_stmt}
  }}""" if zero_dn_out else ""

  src = _HIP_EXL3_COMMON + _gen_dedup_compact4_helper(n_tok) + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    {out_params}
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const {in_t}* __restrict__ x,
    const unsigned int* __restrict__ rr) {{
  const int* __restrict__ sel = (const int* __restrict__)rr;
  half* __restrict__ gu_h = (half* __restrict__)gu_part;
  SHARED_MEM DedupCompact dt;
  SHARED_MEM union {{
    half  xrot[4][512];  // 4,096 B: 4x128-chunks of H_128(suh[e] * x) for our ks split
    float yrot[4][128];  // 2,048 B
  }} smem;

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  {zero_dn_code}

  if (wave == 0) dedup_compact4_wave0(sel, {n_slots}, lane, &dt);
  WG_BARRIER();
  int U = WAVE_UNIFORM(dt.u_cnt);
  if (gidx1 >= U) return;

  int col_blk   = gidx0 & 3;
  int ks        = (gidx0 >> 2) & 3;
  int is_up     = (gidx0 >> 4) & 1;
  int col_base  = col_blk * 128;
  int n_tile    = col_blk * 8 + wave;
  int k_base_s  = ks * 512;
  int kt0       = ks * 32;
  int q         = lane & 3;
  int c0        = lane >> 2;
  int chunk     = wave & 3;
  int slot_pair = wave >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  const unsigned char* W_bank = is_up ? W_up : W_gate;

  #pragma nounroll
  for (int u = gidx1; u < U; u += {eff_y}) {{
    int e = WAVE_UNIFORM((int)dt.u_exp[u]);
    int mc = WAVE_UNIFORM((int)dt.u_m[u]);
    unsigned int s4 = (unsigned int)WAVE_UNIFORM((int)dt.u_s4[u]);
    int s0 = (int)(s4 & 255u), s1 = (int)((s4 >> 8) & 255u), s2 = (int)((s4 >> 16) & 255u), s3 = (int)(s4 >> 24);
    int k0 = s0 >> 3, k1 = s1 >> 3, k2_i = s2 >> 3, k3 = s3 >> 3;

    const unsigned char* w_slot = W_bank + (size_t)e * {slot_bytes}u;
    const half* suh_p = (const half*)(w_slot + {suh_off}u);

    // 8 waves compute H_128(suh * x) in parallel for our single 512-elem split!
    #pragma unroll
    for (int p = 0; p < 2; p++) {{
      int j = slot_pair + p * 2;
      if (j < mc) {{
        int kj = (j == 0) ? k0 : ((j == 1) ? k1 : ((j == 2) ? k2_i : k3));
        int loc_off = chunk * 128 + lane * 4;
        int k_off = k_base_s + loc_off;
        const {in_t}* xp = x + (size_t)kj * {in_features}u + k_off;
        const half* sp = suh_p + k_off;
        float h0 = (float)xp[0] * (float)sp[0];
        float h1 = (float)xp[1] * (float)sp[1];
        float h2 = (float)xp[2] * (float)sp[2];
        float h3 = (float)xp[3] * (float)sp[3];
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.xrot[j][loc_off]);
        dst[0] = pack_f2_h2(h0, h1);
        dst[1] = pack_f2_h2(h2, h3);
      }}
    }}
    WG_BARRIER();

    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f, a2_0 = 0.0f, a2_1 = 0.0f, a3_0 = 0.0f, a3_1 = 0.0f;
    const unsigned int* tp = (const unsigned int*)w_slot + (size_t)kt0 * {row_stride_u32}u + (size_t)n_tile * {tile_u32}u;

    #define DO_GU(IDX, A0, A1) do {{ \
      const h2_t* xp = (const h2_t*)(&smem.xrot[IDX][k_loc]); \
      h2_t x0 = xp[q], x1 = xp[q + 4]; \
      A0 = fdot2_u32(w[0], x0, A0); A0 = fdot2_u32(w[1], x1, A0); \
      A1 = fdot2_u32(w[2], x0, A1); A1 = fdot2_u32(w[3], x1, A1); \
    }} while (0)
    #define STEP_GU(RAW_V, K_LOC) do {{ \
      int k_loc = (K_LOC); \
      const h2_t* xp0 = (const h2_t*)(&smem.xrot[0][k_loc]); \
      h2_t x0_0 = xp0[q], x1_0 = xp0[q + 4]; \
      h2_t w[4]; \
      exl3_decode_raw((RAW_V), meta, w); \
      a0_0 = fdot2_u32(w[0], x0_0, a0_0); a0_0 = fdot2_u32(w[1], x1_0, a0_0); \
      a0_1 = fdot2_u32(w[2], x0_0, a0_1); a0_1 = fdot2_u32(w[3], x1_0, a0_1); \
      if (mc > 1) DO_GU(1, a1_0, a1_1); \
      if (mc > 2) DO_GU(2, a2_0, a2_1); \
      if (mc > 3) DO_GU(3, a3_0, a3_1); \
    }} while (0)

    // PING-PONG r0/r1 (kt += 2, ZERO cur=nxt!) -> true s_waitcnt vmcnt(1), ZERO vmcnt(0), V<=64 (32/32 occ)!
    Exl3Raw r0 = exl3_load_raw(tp, meta, lane);
    Exl3Raw r1;
    tp += {row_stride_u32}u;
    #pragma nounroll
    for (int kt = 0; kt < 30; kt += 2) {{
      r1 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_GU(r0, kt * 16);
      tp += {row_stride_u32}u;
      r0 = exl3_load_raw(tp, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_GU(r1, (kt + 1) * 16);
      tp += {row_stride_u32}u;
    }}
    r1 = exl3_load_raw(tp, meta, lane);
    __builtin_amdgcn_sched_barrier(0);
    STEP_GU(r0, 30 * 16);
    STEP_GU(r1, 31 * 16);
    #undef STEP_GU
    #undef DO_GU

    WG_BARRIER();
    #define ST_GUQ(IDX, A0, A1) do {{ \
      float r0 = quad_sum(A0), r1 = quad_sum(A1); \
      if (q == 0) {{ smem.yrot[IDX][wave * 16 + c0] = r0; smem.yrot[IDX][wave * 16 + c0 + 8] = r1; }} \
    }} while (0)
    ST_GUQ(0, a0_0, a0_1);
    if (mc > 1) ST_GUQ(1, a1_0, a1_1);
    if (mc > 2) ST_GUQ(2, a2_0, a2_1);
    if (mc > 3) ST_GUQ(3, a3_0, a3_1);
    #undef ST_GUQ
    WG_BARRIER();

    if (wave < mc) {{
      int off = lane * 4;
      float h0 = smem.yrot[wave][off + 0], h1 = smem.yrot[wave][off + 1], h2 = smem.yrot[wave][off + 2], h3 = smem.yrot[wave][off + 3];
      had_128_wave32(&h0, &h1, &h2, &h3, lane);
      const half* sv = (const half*)(w_slot + {svh_off}u) + col_base + off;
      h0 *= (float)sv[0]; h1 *= (float)sv[1]; h2 *= (float)sv[2]; h3 *= (float)sv[3];
      int sj = (wave == 0) ? s0 : ((wave == 1) ? s1 : ((wave == 2) ? s2 : s3));
      h2_t* dst = (h2_t*)(gu_h + ((size_t)sj * 8u + (size_t)is_up * 4u + (size_t)ks) * {out_features}u + col_base + off);
      dst[0] = pack_f2_h2(h0, h1);
      dst[1] = pack_f2_h2(h2, h3);
    }}
    WG_BARRIER();
  }}
}}
"""
  return src, (n_wg_x, eff_y, 1), (32, 8, 1), kname


@functools.cache
def _gen_exl3_moe_dn_decode(
  n_tok: int, K: int | float, n_slots: int, *,
  out_features: int = 2048, in_features: int = 512,
  y_slices: int = 8, pad_wg_y: int = 1, out_fp16: bool = True, nt: bool = False,
  fused_fp16_ep: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """
  v4 Pipelined Fused SwiGLU + Down + ProbsReduce EXL3 MoE decode (T in {4..8}, K in {3,3.5,4}, 100% hot-patch ABI!):
    - Reads 8x-smaller L2-hot fp16 gu_h[sj, 2, 512] (64 KB @ T=4, 128 KB @ T=8 -> ZERO split-K reduction loop!).
    - UNCONDITIONAL 3-ahead software pipeline (p0/p1/p2/p3 -> true s_waitcnt vmcnt(3)!! Kills SIInsertWaitcnts vmcnt(0)!).
    - 1 single coalesced global_load_b32 per tile via ds_bpermute (4x fewer loads on K=3.5, 0% nt overfetch!).
    - Promoted eff_y=8 when y_slices>1: Grid=(16, 8, 1) = 128 REAL working WGs (0% tail wave for U<=8 on AMD:1!).
    - AMD:1 mode (y_slices>1, out_fp16=True, fused_fp16_ep=True): race-free last-WG atomic counter -> strictly 2 launches!
  """
  k2 = k_to_k2(K)
  assert n_tok in (4, 5, 6, 7, 8) and out_features == 2048 and in_features == 512
  assert y_slices >= 1 and pad_wg_y >= 1
  if y_slices > 1 and out_fp16:
    assert fused_fp16_ep and pad_wg_y == 1, "y_slices > 1 with out_fp16 requires fused_fp16_ep=True"
  elif y_slices > 1:
    assert not fused_fp16_ep and pad_wg_y == 1
  eff_y = (max(y_slices, 16) if (not nt and not fused_fp16_ep) else max(y_slices, 8)) if y_slices > 1 else 1
  n_wg_x = out_features // 128  # 16
  grid_y = eff_y * pad_wg_y
  assert n_wg_x * grid_y >= 64 or not nt, f"Phoenix DPM rule: APU must launch >=64 WGs, got {n_wg_x * grid_y}"
  n_tiles = out_features // 16  # 128
  k_tiles = in_features // 16   # 32
  tile_u32 = 4 * k2
  row_stride_u32 = n_tiles * tile_u32
  trellis_bytes = k_tiles * row_stride_u32 * 4
  suh_off = trellis_bytes
  svh_off = trellis_bytes + in_features * 2
  slot_bytes = svh_off + out_features * 2
  out_t = "half" if out_fp16 else "float"
  ytag = f"y{eff_y}{'f16' if fused_fp16_ep else ''}" if eff_y > 1 else f"py{pad_wg_y}"
  kname = f"rdna3_exl3_moe_dn32_t{n_tok}_k{k2_tag(k2)}_f16_s{n_slots}_{ytag}{'_nt' if nt else ''}_pk_{'of16' if out_fp16 else 'of32'}"

  if fused_fp16_ep:
    sig_out = "half* __restrict__ out_f16,\n    float* __restrict__ accum_buf,"
    pad_guard = ""
    lds_out_decl = "SHARED_MEM int is_last_wg;"
    lds_out_init = ""
    u_exit = f"""if (U == 0) {{
    if (gidx1 == 0 && wave < {n_tok}) {{
      h2_t* dp = (h2_t*)(out_f16 + (size_t)wave * {out_features}u + col_base + lane * 4);
      dp[0] = 0u; dp[1] = 0u;
    }}
    return;
  }}
  int n_active = (U < {eff_y}) ? U : {eff_y};
  if (gidx1 >= n_active) return;"""
    u_loop = f"for (int u = gidx1; u < U; u += {eff_y})"
    ep_accum = f"""float* dp = accum_buf + (size_t)kj * {out_features}u + col_base + off;
      ATOMIC_ADD_F32(dp + 0, h0 * ((float)sv[0] * pj));
      ATOMIC_ADD_F32(dp + 1, h1 * ((float)sv[1] * pj));
      ATOMIC_ADD_F32(dp + 2, h2 * ((float)sv[2] * pj));
      ATOMIC_ADD_F32(dp + 3, h3 * ((float)sv[3] * pj));"""
    final_st = f"""__builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  WG_BARRIER();
  if (wave == 0 && lane == 0) {{
    unsigned int* done_ptr = (unsigned int*)(accum_buf + {n_tok * out_features}u);
    unsigned int prev = __atomic_fetch_add(done_ptr + gidx0, 1u, __ATOMIC_ACQ_REL);
    is_last_wg = (prev == (unsigned int)(n_active - 1));
  }}
  WG_BARRIER();
  if (WAVE_UNIFORM(is_last_wg)) {{
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (wave < {n_tok}) {{
      int off = lane * 4;
      const unsigned int* sp = (const unsigned int*)(accum_buf + (size_t)wave * {out_features}u + col_base + off);
      float v0 = __builtin_bit_cast(float, __atomic_load_n(sp + 0, __ATOMIC_RELAXED));
      float v1 = __builtin_bit_cast(float, __atomic_load_n(sp + 1, __ATOMIC_RELAXED));
      float v2 = __builtin_bit_cast(float, __atomic_load_n(sp + 2, __ATOMIC_RELAXED));
      float v3 = __builtin_bit_cast(float, __atomic_load_n(sp + 3, __ATOMIC_RELAXED));
      h2_t* dp = (h2_t*)(out_f16 + (size_t)wave * {out_features}u + col_base + off);
      dp[0] = pack_f2_h2(v0, v1);
      dp[1] = pack_f2_h2(v2, v3);
    }}
  }}"""
  elif eff_y > 1:
    sig_out = f"{out_t}* __restrict__ out,"
    pad_guard = ""
    u_exit = "if (gidx1 >= U) return;"
    u_loop = f"for (int u = gidx1; u < U; u += {eff_y})"
    lds_out_decl = ""
    lds_out_init = ""
    ep_accum = f"""float* dp = out + (size_t)kj * {out_features}u + col_base + off;
      ATOMIC_ADD_F32(dp + 0, h0 * ((float)sv[0] * pj));
      ATOMIC_ADD_F32(dp + 1, h1 * ((float)sv[1] * pj));
      ATOMIC_ADD_F32(dp + 2, h2 * ((float)sv[2] * pj));
      ATOMIC_ADD_F32(dp + 3, h3 * ((float)sv[3] * pj));"""
    final_st = ""
  else:
    sig_out = f"{out_t}* __restrict__ out,"
    pad_guard = "if (gidx1 != 0) return;" if pad_wg_y > 1 else ""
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
    u_exit = f"if (U == 0) {{ {zero_st} return; }}"
    u_loop = "for (int u = 0; u < U; u++)"
    lds_out_decl = f"SHARED_MEM float lds_out[{n_tok}][128];"
    lds_out_init = f"""if (wave < {n_tok}) {{
    int off = lane * 4;
    lds_out[wave][off + 0] = 0.0f; lds_out[wave][off + 1] = 0.0f;
    lds_out[wave][off + 2] = 0.0f; lds_out[wave][off + 3] = 0.0f;
  }}"""
    ep_accum = """lds_out[kj][off + 0] += h0 * ((float)sv[0] * pj);
      lds_out[kj][off + 1] += h1 * ((float)sv[1] * pj);
      lds_out[kj][off + 2] += h2 * ((float)sv[2] * pj);
      lds_out[kj][off + 3] += h3 * ((float)sv[3] * pj);"""

  src = _HIP_EXL3_COMMON + _gen_dedup_compact4_helper(n_tok) + _gen_exl3_dq_helper(k2, nt=nt) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    {sig_out}
    const unsigned char* __restrict__ W_down,
    const float* __restrict__ gu_part,
    const unsigned int* __restrict__ rr) {{
  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  {pad_guard}
  const int* __restrict__ sel = (const int* __restrict__)rr;
  const float* __restrict__ probs = (const float* __restrict__)(rr + {n_tok * 8});
  const half* __restrict__ gu_h = (const half* __restrict__)gu_part;
  SHARED_MEM DedupCompact dt;
  {lds_out_decl}
  SHARED_MEM union {{
    half arot[4][512];   // 4,096 B: H_128(suh_d[e] * fast_silu(g) * u)
    float yrot[4][128];  // 2,048 B
  }} smem;

  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int col_base = gidx0 * 128;

  if (wave == 0) dedup_compact4_wave0(sel, {n_slots}, lane, &dt);
  WG_BARRIER();
  int U = WAVE_UNIFORM(dt.u_cnt);
  {u_exit}
  {lds_out_init}

  int n_tile = gidx0 * 8 + wave;
  int q      = lane & 3;
  int c0     = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  #pragma nounroll
  {u_loop} {{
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
        const half* gp = gu_h + ((size_t)sj * 8u) * 512u + off;
        const half* up = gp + 2048;
        const half* sp = suh_d + off;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        #pragma nounroll
        for (int ks = 0; ks < 4; ks++) {{
          const half* gpk = gp + ks * 512;
          const half* upk = up + ks * 512;
          g0 += (float)gpk[0]; g1 += (float)gpk[1]; g2 += (float)gpk[2]; g3 += (float)gpk[3];
          u0 += (float)upk[0]; u1 += (float)upk[1]; u2 += (float)upk[2]; u3 += (float)upk[3];
        }}
        float h0 = fast_silu(g0) * u0 * (float)sp[0];
        float h1 = fast_silu(g1) * u1 * (float)sp[1];
        float h2 = fast_silu(g2) * u2 * (float)sp[2];
        float h3 = fast_silu(g3) * u3 * (float)sp[3];
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        h2_t* dst = (h2_t*)(&smem.arot[j][off]);
        dst[0] = pack_f2_h2(h0, h1);
        dst[1] = pack_f2_h2(h2, h3);
      }}
    }}
    WG_BARRIER();

    float d0_0 = 0.0f, d0_1 = 0.0f, d1_0 = 0.0f, d1_1 = 0.0f, d2_0 = 0.0f, d2_1 = 0.0f, d3_0 = 0.0f, d3_1 = 0.0f;
    const unsigned int* dp_t = (const unsigned int*)wd_slot + (size_t)n_tile * {tile_u32}u;
    #define DO_DN(IDX, A0, A1) do {{ \
      const h2_t* ap = (const h2_t*)(&smem.arot[IDX][k_loc]); \
      h2_t x0 = ap[q], x1 = ap[q + 4]; \
      A0 = fdot2_u32(wd[0], x0, A0); A0 = fdot2_u32(wd[1], x1, A0); \
      A1 = fdot2_u32(wd[2], x0, A1); A1 = fdot2_u32(wd[3], x1, A1); \
    }} while (0)
    #define STEP_DN(RAW_V, K_LOC) do {{ \
      int k_loc = (K_LOC); \
      const h2_t* ap0 = (const h2_t*)(&smem.arot[0][k_loc]); \
      h2_t x0_0 = ap0[q], x1_0 = ap0[q + 4]; \
      h2_t wd[4]; \
      exl3_decode_raw((RAW_V), meta, wd); \
      d0_0 = fdot2_u32(wd[0], x0_0, d0_0); d0_0 = fdot2_u32(wd[1], x1_0, d0_0); \
      d0_1 = fdot2_u32(wd[2], x0_0, d0_1); d0_1 = fdot2_u32(wd[3], x1_0, d0_1); \
      if (mc > 1) DO_DN(1, d1_0, d1_1); \
      if (mc > 2) DO_DN(2, d2_0, d2_1); \
      if (mc > 3) DO_DN(3, d3_0, d3_1); \
    }} while (0)

    // PING-PONG r0/r1 (kt += 2, ZERO cur=nxt!) -> true s_waitcnt vmcnt(1), ZERO vmcnt(0), V<=64 (32/32 occ)!
    Exl3Raw r0 = exl3_load_raw(dp_t, meta, lane);
    Exl3Raw r1;
    dp_t += {row_stride_u32}u;
    #pragma nounroll
    for (int kt = 0; kt < {k_tiles - 2}; kt += 2) {{
      r1 = exl3_load_raw(dp_t, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_DN(r0, kt * 16);
      dp_t += {row_stride_u32}u;
      r0 = exl3_load_raw(dp_t, meta, lane);
      __builtin_amdgcn_sched_barrier(0);
      STEP_DN(r1, (kt + 1) * 16);
      dp_t += {row_stride_u32}u;
    }}
    r1 = exl3_load_raw(dp_t, meta, lane);
    __builtin_amdgcn_sched_barrier(0);
    STEP_DN(r0, {(k_tiles - 2) * 16});
    STEP_DN(r1, {(k_tiles - 1) * 16});
    #undef STEP_DN
    #undef DO_DN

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
      {ep_accum}
    }}
    WG_BARRIER();
  }}

  {final_st}
}}
"""
  return src, (n_wg_x, grid_y, 1), (32, 8, 1), kname


def exl3_moe_decode_layer(
  x: Tensor,
  wg_bank: Tensor, wu_bank: Tensor, wd_bank: Tensor,
  packed_route: Tensor,
  K: int | float, n_slots: int, *,
  dev_is_apu: bool = False,
  out_fp16: bool = True,
) -> Tensor:
  """Drop-in strictly-2-launch v3 EXL3 MoE decode layer using locked [trellis | suh | svh] slot banks -> (1, T, 2048)."""
  dev = wg_bank.device
  assert isinstance(dev, str)
  n_tok = int(packed_route.shape[2])
  n_slots_tot = n_tok * 8
  slot_bound = max(int(n_slots), 8192)
  in_fp16 = (x.dtype == dtypes.float16)
  x_flat = x.contiguous().reshape(n_tok, 2048)
  rr_flat = packed_route.reshape(2 * n_slots_tot)
  gu_part_shape = (n_slots_tot, 2, 4, 512)

  if dev_is_apu:
    gy = RDNA3_EXL3_APU_GU_Y
    dy = RDNA3_EXL3_APU_DN_Y
    if dy > 1:
      use_fused_f16 = bool(out_fp16)
      accum_shape = (n_tok * 2048 + 64,) if use_fused_f16 else (n_tok, 2048)
      g_src, g_gs, g_ls, g_kn = _gen_exl3_moe_gu_decode(
        n_tok, K, slot_bound, y_slices=gy, in_fp16=in_fp16, nt=True,
        zero_dn_out=True, zero_dn_done=use_fused_f16,
      )
      gu_part, out_z = _launch_hip_multi(
        [(gu_part_shape, dtypes.float32), (accum_shape, dtypes.float32)],
        dev, g_kn, g_src, g_gs, g_ls, wg_bank, wu_bank, x_flat, rr_flat,
      )
      d_src, d_gs, d_ls, d_kn = _gen_exl3_moe_dn_decode(
        n_tok, K, slot_bound, y_slices=dy, pad_wg_y=1, out_fp16=use_fused_f16, nt=True,
        fused_fp16_ep=use_fused_f16,
      )
      if use_fused_f16:
        out = _launch_hip_with_scratch((n_tok, 2048), dtypes.float16, out_z, dev, d_kn, d_src, d_gs, d_ls, wd_bank, gu_part, rr_flat)
      else:
        out = _launch_hip_inplace(out_z, dev, d_kn, d_src, d_gs, d_ls, wd_bank, gu_part, rr_flat)
      return out.reshape(1, n_tok, 2048)

    g_src, g_gs, g_ls, g_kn = _gen_exl3_moe_gu_decode(n_tok, K, slot_bound, y_slices=gy, in_fp16=in_fp16, nt=True, zero_dn_out=False)
    gu_part = _launch_hip(gu_part_shape, dtypes.float32, dev, g_kn, g_src, g_gs, g_ls, wg_bank, wu_bank, x_flat, rr_flat)
    d_src, d_gs, d_ls, d_kn = _gen_exl3_moe_dn_decode(n_tok, K, slot_bound, y_slices=1, pad_wg_y=4, out_fp16=out_fp16, nt=True)
    out_dt = dtypes.float16 if out_fp16 else dtypes.float32
    out = _launch_hip((n_tok, 2048), out_dt, dev, d_kn, d_src, d_gs, d_ls, wd_bank, gu_part, rr_flat)
    return out.reshape(1, n_tok, 2048)

  # AMD:0 (28 CUs): 256-WG Split-K/GU (with fused DN out zeroing!) -> 64-WG y_slices=4 DN (fused SwiGLU!)
  gy = RDNA3_EXL3_DGPU_GU_Y
  dy = RDNA3_EXL3_DGPU_DN_Y
  if dy > 1:
    use_fused_f16 = bool(out_fp16)
    accum_shape = (n_tok * 2048 + 64,) if use_fused_f16 else (n_tok, 2048)
    g_src, g_gs, g_ls, g_kn = _gen_exl3_moe_gu_decode(
      n_tok, K, slot_bound, y_slices=gy, in_fp16=in_fp16, nt=False,
      zero_dn_out=True, zero_dn_done=use_fused_f16,
    )
    gu_part, out_z = _launch_hip_multi(
      [(gu_part_shape, dtypes.float32), (accum_shape, dtypes.float32)],
      dev, g_kn, g_src, g_gs, g_ls, wg_bank, wu_bank, x_flat, rr_flat,
    )
    d_src, d_gs, d_ls, d_kn = _gen_exl3_moe_dn_decode(
      n_tok, K, slot_bound, y_slices=dy, pad_wg_y=1, out_fp16=use_fused_f16, nt=False,
      fused_fp16_ep=use_fused_f16,
    )
    if use_fused_f16:
      out = _launch_hip_with_scratch((n_tok, 2048), dtypes.float16, out_z, dev, d_kn, d_src, d_gs, d_ls, wd_bank, gu_part, rr_flat)
    else:
      out = _launch_hip_inplace(out_z, dev, d_kn, d_src, d_gs, d_ls, wd_bank, gu_part, rr_flat)
    return out.reshape(1, n_tok, 2048)

  g_src, g_gs, g_ls, g_kn = _gen_exl3_moe_gu_decode(n_tok, K, slot_bound, y_slices=gy, in_fp16=in_fp16, nt=False, zero_dn_out=False)
  gu_part = _launch_hip(gu_part_shape, dtypes.float32, dev, g_kn, g_src, g_gs, g_ls, wg_bank, wu_bank, x_flat, rr_flat)
  d_src, d_gs, d_ls, d_kn = _gen_exl3_moe_dn_decode(n_tok, K, slot_bound, y_slices=1, pad_wg_y=1, out_fp16=out_fp16, nt=False)
  out_dt = dtypes.float16 if out_fp16 else dtypes.float32
  out = _launch_hip((n_tok, 2048), out_dt, dev, d_kn, d_src, d_gs, d_ls, wd_bank, gu_part, rr_flat)
  return out.reshape(1, n_tok, 2048)


# =============================================================================
# 6. Family 4: Fused EXL3 MoE WMMA 16x16x16 Prefill (T=128, 512, K in {3,3.5,4})
#    Uses the exact same LOCKED [trellis | suh | svh] slot bank ABI!
# =============================================================================
@functools.cache
def _gen_exl3_moe_gu_wmma(
  K: int | float, n_slots: int, max_tiles: int, *,
  out_features: int = 512, in_features: int = 2048,
  in_fp16: bool = True, nt: bool = False, m_tile: int = 16,
  rdna4: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Fused EXL3 MoE GU+SwiGLU WMMA 16x16x16 Prefill (m_tile in {16, 32, 64}, RDNA3 & RDNA4, locked [trellis | suh | svh] slot ABI).

  When `m_tile == 32`: sequential `W_gate` then sequential `W_up` (2-stage software prefetch via `exl3_load_raw`),
  `12,928 B` LDS (+62.5% occ vs m_tile=16), `V<=81`, `priv=0B / sp=0`, exact FP32 SwiGLU epilogue (1 single
  `out_act` store), and uniform `t_cnt > 16` fast-path so sparse tiles skip the second M-subtile!
  """
  k2 = k_to_k2(K)
  assert m_tile in (16, 32, 64), f"unsupported m_tile={m_tile}"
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
  mtag = f"_m{m_tile}" if m_tile in (32, 64) else ""
  arch_pfx = "rdna4" if rdna4 else "rdna3"
  kname = f"{arch_pfx}_exl3_moe_gu_wmma{mtag}_k{k2_tag(k2)}_s{n_slots}_mt{max_tiles}{'_nt' if nt else ''}_{'if16' if in_fp16 else 'if32'}"
  frag_t = "half8" if rdna4 else "half16"
  k_sub_off = "half_w * 8" if rdna4 else "0"
  wmma_op = "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12" if rdna4 else "WMMA_F16_F32"
  y_row_expr = "half_w * 8 + j" if rdna4 else "j * 2 + half_w"
  swiz_load_def = (
    "#define LOAD_SWIZ_H16(XBUF, ROW, KT) (*((const half8*)(&(XBUF)[(ROW)][(((KT) ^ ((ROW) & 7)) << 4) + (half_w << 3)])))"
    if rdna4
    else "#define LOAD_SWIZ_H16(XBUF, ROW, KT) (*((const half16*)(&(XBUF)[(ROW)][((KT) ^ ((ROW) & 7)) << 4])))"
  )

  if m_tile in (32, 64):
    if in_fp16:
      xv_type = "half4"
      xv_zero = "{(half)0.0f, (half)0.0f, (half)0.0f, (half)0.0f}"
      xv_unpack = lambda v: f"float x0 = (float)({v})[0], x1 = (float)({v})[1], x2 = (float)({v})[2], x3 = (float)({v})[3];"
    else:
      xv_type = "float4"
      xv_zero = "{0.0f, 0.0f, 0.0f, 0.0f}"
      xv_unpack = lambda v: f"float x0 = ({v})[0], x1 = ({v})[1], x2 = ({v})[2], x3 = ({v})[3];"

    # Keep `_nt` in `kname` for ABI/hotpatch matching, disable `slc dlc` (`nt=False`) in
    # `_gen_exl3_dq_helper`: K=3.5 tiles are 112 B, so `slc dlc` caused 2.0x DDR5 overfetch on AMD:1!
    wpe = "amdgpu_waves_per_eu(10, 10)"
    tslot_load = (
      "    tile_slot[lane] = (lane < t_cnt) ? sorted_slots[t_start + lane] : -1;"
      if m_tile == 32
      else "    tile_slot[lane] = (lane < t_cnt) ? sorted_slots[t_start + lane] : -1;\n"
           "    tile_slot[32 + lane] = (32 + lane < t_cnt) ? sorted_slots[t_start + 32 + lane] : -1;"
    )

    if m_tile == 32:
      path_c_code = f"""  // Path C (17 <= t_cnt <= 32): batched half4 x-load + r0/r1/r2 3-ahead (vmcnt(2), ZERO vmcnt(0)!)
  #define M32_GU_STEP(CUR_R, A0, A1, KT) do {{ \\
    h2_t w[4]; exl3_decode_raw((CUR_R), meta, w); \\
    h2_t* b0 = (h2_t*)(&smem.main.b_lds[wave][c0][0]); \\
    h2_t* b1 = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][0]); \\
    b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    {frag_t} bf = *((const {frag_t}*)(&smem.main.b_lds[wave][lane16][{k_sub_off}])); \\
    A0 = {wmma_op}(LOAD_SWIZ_H16(smem.main.xrot, lane16, KT), bf, A0); \\
    __builtin_amdgcn_sched_barrier(0); \\
    A1 = {wmma_op}(LOAD_SWIZ_H16(smem.main.xrot, 16 + lane16, KT), bf, A1); \\
  }} while (0)

  #define LOAD_XROT_4(SUH_P, K_OFF) do {{ \\
    half4 _sr = *((const half4*)((SUH_P) + (K_OFF))); \\
    float _s0 = (float)_sr[0], _s1 = (float)_sr[1], _s2 = (float)_sr[2], _s3 = (float)_sr[3]; \\
    _Pragma("nounroll") \\
    for (int _p = 0; _p < 2; _p++) {{ \\
      int _r0 = wave * 4 + _p * 2; \\
      int _sl0 = WAVE_UNIFORM(tile_slot[_r0 + 0]); \\
      int _sl1 = WAVE_UNIFORM(tile_slot[_r0 + 1]); \\
      {xv_type} _x0 = (_sl0 >= 0) ? *((const {xv_type}*)(x + (size_t)(_sl0 >> 3) * {in_features}u + (K_OFF))) : ({xv_type}){xv_zero}; \\
      {xv_type} _x1 = (_sl1 >= 0) ? *((const {xv_type}*)(x + (size_t)(_sl1 >> 3) * {in_features}u + (K_OFF))) : ({xv_type}){xv_zero}; \\
      __builtin_amdgcn_sched_barrier(0); \\
      {{ \\
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f; \\
        if (_sl0 >= 0) {{ {xv_unpack('_x0')} h0 = x0 * _s0; h1 = x1 * _s1; h2 = x2 * _s2; h3 = x3 * _s3; had_128_wave32(&h0, &h1, &h2, &h3, lane); }} \\
        int _cw = (((lane >> 2) ^ (_r0 & 7)) << 4) | ((lane & 3) << 2); \\
        h2_t* _d = (h2_t*)(&smem.main.xrot[_r0][_cw]); _d[0] = pack_f2_h2(h0, h1); _d[1] = pack_f2_h2(h2, h3); \\
      }} \\
      {{ \\
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f; \\
        if (_sl1 >= 0) {{ {xv_unpack('_x1')} h0 = x0 * _s0; h1 = x1 * _s1; h2 = x2 * _s2; h3 = x3 * _s3; had_128_wave32(&h0, &h1, &h2, &h3, lane); }} \\
        int _r1 = _r0 + 1; \\
        int _cw = (((lane >> 2) ^ (_r1 & 7)) << 4) | ((lane & 3) << 2); \\
        h2_t* _d = (h2_t*)(&smem.main.xrot[_r1][_cw]); _d[0] = pack_f2_h2(h0, h1); _d[1] = pack_f2_h2(h2, h3); \\
      }} \\
    }} \\
  }} while (0)

  #define RUN_KB_3AHEAD(WPTR, A0, A1) do {{ \\
    Exl3Raw r0 = exl3_load_raw((WPTR), meta, lane); (WPTR) += {row_stride_u32}u; \\
    Exl3Raw r1; \\
    _Pragma("nounroll") \\
    for (int kt = 0; kt < 6; kt += 2) {{ \\
      r1 = exl3_load_raw((WPTR), meta, lane); (WPTR) += {row_stride_u32}u; \\
      __builtin_amdgcn_sched_barrier(0); \\
      M32_GU_STEP(r0, A0, A1, kt); \\
      r0 = exl3_load_raw((WPTR), meta, lane); (WPTR) += {row_stride_u32}u; \\
      __builtin_amdgcn_sched_barrier(0); \\
      M32_GU_STEP(r1, A0, A1, kt + 1); \\
    }} \\
    r1 = exl3_load_raw((WPTR), meta, lane); (WPTR) += {row_stride_u32}u; \\
    __builtin_amdgcn_sched_barrier(0); \\
    M32_GU_STEP(r0, A0, A1, 6); \\
    __builtin_amdgcn_sched_barrier(0); \\
    M32_GU_STEP(r1, A0, A1, 7); \\
  }} while (0)

  Exl3Meta meta = exl3_make_meta(lane);
  const unsigned char* wg_slot = W_gate + (size_t)e * {slot_bytes}u;
  const unsigned char* wu_slot = W_up   + (size_t)e * {slot_bytes}u;
  float8 cg0 = {{0,0,0,0,0,0,0,0}};
  float8 cg1 = {{0,0,0,0,0,0,0,0}};
  {{
    const unsigned int* gp = (const unsigned int*)wg_slot + (size_t)n_tile * {tile_u32}u;
    const half* suh_g = (const half*)(wg_slot + {suh_off}u);
    #pragma nounroll
    for (int kb = 0; kb < 16; kb++) {{
      int k_off = kb * 128 + lane * 4;
      LOAD_XROT_4(suh_g, k_off);
      WG_BARRIER();
      RUN_KB_3AHEAD(gp, cg0, cg1);
      WG_BARRIER();
    }}
  }}

  float8 cu0 = {{0,0,0,0,0,0,0,0}};
  float8 cu1 = {{0,0,0,0,0,0,0,0}};
  {{
    const unsigned int* up = (const unsigned int*)wu_slot + (size_t)n_tile * {tile_u32}u;
    const half* suh_u = (const half*)(wu_slot + {suh_off}u);
    #pragma nounroll
    for (int kb = 0; kb < 16; kb++) {{
      int k_off = kb * 128 + lane * 4;
      LOAD_XROT_4(suh_u, k_off);
      WG_BARRIER();
      RUN_KB_3AHEAD(up, cu0, cu1);
      WG_BARRIER();
    }}
  }}
  #undef RUN_KB_3AHEAD
  #undef LOAD_XROT_4
  #undef M32_GU_STEP
  #undef LOAD_SWIZ_H16

  const half* svg = (const half*)(wg_slot + {svh_off}u) + col_base + lane * 4;
  const half* svu = (const half*)(wu_slot + {svh_off}u) + col_base + lane * 4;
  float vg0 = (float)svg[0], vg1 = (float)svg[1], vg2 = (float)svg[2], vg3 = (float)svg[3];
  float vu0 = (float)svu[0], vu1 = (float)svu[1], vu2 = (float)svu[2], vu3 = (float)svu[3];
  #pragma nounroll
  for (int sub = 0; sub < 2; sub++) {{
    float8 ag = (sub == 0) ? cg0 : cg1;
    #pragma unroll
    for (int j = 0; j < 8; j++) smem.y_lds[{y_row_expr}][wave * 16 + lane16] = ag[j];
    WG_BARRIER();
    float g0a[2], g1a[2], g2a[2], g3a[2];
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r;
      int off = lane * 4;
      g0a[r] = smem.y_lds[row][off + 0]; g1a[r] = smem.y_lds[row][off + 1];
      g2a[r] = smem.y_lds[row][off + 2]; g3a[r] = smem.y_lds[row][off + 3];
      had_128_wave32(&g0a[r], &g1a[r], &g2a[r], &g3a[r], lane);
      g0a[r] = fast_silu(g0a[r] * vg0); g1a[r] = fast_silu(g1a[r] * vg1);
      g2a[r] = fast_silu(g2a[r] * vg2); g3a[r] = fast_silu(g3a[r] * vg3);
    }}
    WG_BARRIER();
    float8 au = (sub == 0) ? cu0 : cu1;
    #pragma unroll
    for (int j = 0; j < 8; j++) smem.y_lds[{y_row_expr}][wave * 16 + lane16] = au[j];
    WG_BARRIER();
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r;
      int sl = WAVE_UNIFORM(tile_slot[sub * 16 + row]);
      if (sl >= 0) {{
        int off = lane * 4;
        float u0 = smem.y_lds[row][off + 0], u1 = smem.y_lds[row][off + 1];
        float u2 = smem.y_lds[row][off + 2], u3 = smem.y_lds[row][off + 3];
        had_128_wave32(&u0, &u1, &u2, &u3, lane);
        h2_t* dst = (h2_t*)(out_act + (size_t)sl * {out_features}u + col_base + off);
        dst[0] = pack_f2_h2(g0a[r] * (u0 * vu0), g1a[r] * (u1 * vu1));
        dst[1] = pack_f2_h2(g2a[r] * (u2 * vu2), g3a[r] * (u3 * vu3));
      }}
    }}
    WG_BARRIER();
  }}"""
    else:
      # m_tile == 64: loads W_gate once (writes L1/L2-hot half silu(g) -> out_act, freeing all 32 accum VGPRs!)
      # then loads W_up once (reads silu(g) * up -> out_act). Supports t_cnt in 17..64 (n_subs in 2..4)!
      path_c_code = f"""  // Path C (17 <= t_cnt <= 64, chunk=1024 single-load W_gate -> silu(g) -> W_up!):
  //   - Peak 32 accum VGPRs (c0..c3 reused across W_gate and W_up -> V<=96, 0B spills!)
  //   - r0/r1/r2 3-ahead (vmcnt(2), ZERO vmcnt(0)!), XOR-swizzled xrot[64][128] (21,248B LDS = 3 WGs/WGP!)
  int n_subs = WAVE_UNIFORM((t_cnt + 15) >> 4);
  #define M64_GU_STEP(CUR_R, A0, A1, A2, A3, KT) do {{ \\
    h2_t w[4]; exl3_decode_raw((CUR_R), meta, w); \\
    h2_t* b0 = (h2_t*)(&smem.main.b_lds[wave][c0][0]); \\
    h2_t* b1 = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][0]); \\
    b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    {frag_t} bf = *((const {frag_t}*)(&smem.main.b_lds[wave][lane16][{k_sub_off}])); \\
    A0 = {wmma_op}(LOAD_SWIZ_H16(smem.main.xrot, lane16, KT), bf, A0); \\
    __builtin_amdgcn_sched_barrier(0); \\
    A1 = {wmma_op}(LOAD_SWIZ_H16(smem.main.xrot, 16 + lane16, KT), bf, A1); \\
    __builtin_amdgcn_sched_barrier(0); \\
    A2 = {wmma_op}(LOAD_SWIZ_H16(smem.main.xrot, 32 + lane16, KT), bf, A2); \\
    __builtin_amdgcn_sched_barrier(0); \\
    A3 = {wmma_op}(LOAD_SWIZ_H16(smem.main.xrot, 48 + lane16, KT), bf, A3); \\
  }} while (0)

  #define LOAD_XROT_M64(SUH_P, K_OFF) do {{ \\
    half4 _sr = *((const half4*)((SUH_P) + (K_OFF))); \\
    _Pragma("nounroll") \\
    for (int _p = 0; _p < n_subs; _p++) {{ \\
      int _r0 = _p * 16 + wave * 2; \\
      int _sl0 = WAVE_UNIFORM(tile_slot[_r0 + 0]); \\
      int _sl1 = WAVE_UNIFORM(tile_slot[_r0 + 1]); \\
      {xv_type} _x0 = (_sl0 >= 0) ? *((const {xv_type}*)(x + (size_t)(_sl0 >> 3) * {in_features}u + (K_OFF))) : ({xv_type}){xv_zero}; \\
      {xv_type} _x1 = (_sl1 >= 0) ? *((const {xv_type}*)(x + (size_t)(_sl1 >> 3) * {in_features}u + (K_OFF))) : ({xv_type}){xv_zero}; \\
      __builtin_amdgcn_sched_barrier(0); \\
      {{ \\
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f; \\
        if (_sl0 >= 0) {{ {xv_unpack('_x0')} h0 = x0 * (float)_sr[0]; h1 = x1 * (float)_sr[1]; h2 = x2 * (float)_sr[2]; h3 = x3 * (float)_sr[3]; had_128_wave32(&h0, &h1, &h2, &h3, lane); }} \\
        int _cw = (((lane >> 2) ^ (_r0 & 7)) << 4) | ((lane & 3) << 2); \\
        h2_t* _d = (h2_t*)(&smem.main.xrot[_r0][_cw]); _d[0] = pack_f2_h2(h0, h1); _d[1] = pack_f2_h2(h2, h3); \\
      }} \\
      {{ \\
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f; \\
        if (_sl1 >= 0) {{ {xv_unpack('_x1')} h0 = x0 * (float)_sr[0]; h1 = x1 * (float)_sr[1]; h2 = x2 * (float)_sr[2]; h3 = x3 * (float)_sr[3]; had_128_wave32(&h0, &h1, &h2, &h3, lane); }} \\
        int _r1 = _r0 + 1; \\
        int _cw = (((lane >> 2) ^ (_r1 & 7)) << 4) | ((lane & 3) << 2); \\
        h2_t* _d = (h2_t*)(&smem.main.xrot[_r1][_cw]); _d[0] = pack_f2_h2(h0, h1); _d[1] = pack_f2_h2(h2, h3); \\
      }} \\
    }} \\
  }} while (0)

  #define RUN_KB_M64_3AHEAD(WPTR, A0, A1, A2, A3) do {{ \\
    Exl3Raw r0 = exl3_load_raw((WPTR), meta, lane); (WPTR) += {row_stride_u32}u; \\
    Exl3Raw r1; \\
    _Pragma("nounroll") \\
    for (int kt = 0; kt < 6; kt += 2) {{ \\
      r1 = exl3_load_raw((WPTR), meta, lane); (WPTR) += {row_stride_u32}u; \\
      __builtin_amdgcn_sched_barrier(0); \\
      M64_GU_STEP(r0, A0, A1, A2, A3, kt); \\
      r0 = exl3_load_raw((WPTR), meta, lane); (WPTR) += {row_stride_u32}u; \\
      __builtin_amdgcn_sched_barrier(0); \\
      M64_GU_STEP(r1, A0, A1, A2, A3, kt + 1); \\
    }} \\
    r1 = exl3_load_raw((WPTR), meta, lane); (WPTR) += {row_stride_u32}u; \\
    __builtin_amdgcn_sched_barrier(0); \\
    M64_GU_STEP(r0, A0, A1, A2, A3, 6); \\
    __builtin_amdgcn_sched_barrier(0); \\
    M64_GU_STEP(r1, A0, A1, A2, A3, 7); \\
  }} while (0)

  // Pass 1: W_gate -> fast_silu(gate * svg) -> out_act (L1/L2-hot!)
  {{
    Exl3Meta meta = exl3_make_meta(lane);
    const unsigned char* wg_slot = W_gate + (size_t)e * {slot_bytes}u;
    float8 c0_g = {{0,0,0,0,0,0,0,0}}, c1_g = {{0,0,0,0,0,0,0,0}};
    float8 c2_g = {{0,0,0,0,0,0,0,0}}, c3_g = {{0,0,0,0,0,0,0,0}};
    const unsigned int* gp = (const unsigned int*)wg_slot + (size_t)n_tile * {tile_u32}u;
    const half* suh_g = (const half*)(wg_slot + {suh_off}u);
    #pragma nounroll
    for (int kb = 0; kb < 16; kb++) {{
      int k_off = kb * 128 + lane * 4;
      LOAD_XROT_M64(suh_g, k_off);
      WG_BARRIER();
      RUN_KB_M64_3AHEAD(gp, c0_g, c1_g, c2_g, c3_g);
      WG_BARRIER();
    }}
    const half* svg = (const half*)(wg_slot + {svh_off}u) + col_base + lane * 4;
    half4 svgr = *((const half4*)svg);
    float vg0 = (float)svgr[0], vg1 = (float)svgr[1], vg2 = (float)svgr[2], vg3 = (float)svgr[3];
    #pragma nounroll
    for (int sub = 0; sub < n_subs; sub++) {{
      float8 ag = (sub == 0) ? c0_g : ((sub == 1) ? c1_g : ((sub == 2) ? c2_g : c3_g));
      #pragma unroll
      for (int j = 0; j < 8; j++) smem.y_lds[{y_row_expr}][wave * 16 + lane16] = ag[j];
      WG_BARRIER();
      #pragma unroll
      for (int r = 0; r < 2; r++) {{
        int row = wave * 2 + r;
        int sl = WAVE_UNIFORM(tile_slot[sub * 16 + row]);
        if (sl >= 0) {{
          int off = lane * 4;
          float g0 = smem.y_lds[row][off + 0], g1 = smem.y_lds[row][off + 1];
          float g2 = smem.y_lds[row][off + 2], g3 = smem.y_lds[row][off + 3];
          had_128_wave32(&g0, &g1, &g2, &g3, lane);
          h2_t* dst = (h2_t*)(out_act + (size_t)sl * {out_features}u + col_base + off);
          dst[0] = pack_f2_h2(fast_silu(g0 * vg0), fast_silu(g1 * vg1));
          dst[1] = pack_f2_h2(fast_silu(g2 * vg2), fast_silu(g3 * vg3));
        }}
      }}
      WG_BARRIER();
    }}
  }}

  // Pass 2: W_up -> (silu_gate_from_out_act) * (up * svu) -> out_act
  {{
    Exl3Meta meta = exl3_make_meta(lane);
    const unsigned char* wu_slot = W_up + (size_t)e * {slot_bytes}u;
    float8 c0_u = {{0,0,0,0,0,0,0,0}}, c1_u = {{0,0,0,0,0,0,0,0}};
    float8 c2_u = {{0,0,0,0,0,0,0,0}}, c3_u = {{0,0,0,0,0,0,0,0}};
    const unsigned int* up = (const unsigned int*)wu_slot + (size_t)n_tile * {tile_u32}u;
    const half* suh_u = (const half*)(wu_slot + {suh_off}u);
    #pragma nounroll
    for (int kb = 0; kb < 16; kb++) {{
      int k_off = kb * 128 + lane * 4;
      LOAD_XROT_M64(suh_u, k_off);
      WG_BARRIER();
      RUN_KB_M64_3AHEAD(up, c0_u, c1_u, c2_u, c3_u);
      WG_BARRIER();
    }}
    const half* svu = (const half*)(wu_slot + {svh_off}u) + col_base + lane * 4;
    half4 svur = *((const half4*)svu);
    float vu0 = (float)svur[0], vu1 = (float)svur[1], vu2 = (float)svur[2], vu3 = (float)svur[3];
    #pragma nounroll
    for (int sub = 0; sub < n_subs; sub++) {{
      float8 au = (sub == 0) ? c0_u : ((sub == 1) ? c1_u : ((sub == 2) ? c2_u : c3_u));
      #pragma unroll
      for (int j = 0; j < 8; j++) smem.y_lds[{y_row_expr}][wave * 16 + lane16] = au[j];
      WG_BARRIER();
      #pragma unroll
      for (int r = 0; r < 2; r++) {{
        int row = wave * 2 + r;
        int sl = WAVE_UNIFORM(tile_slot[sub * 16 + row]);
        if (sl >= 0) {{
          int off = lane * 4;
          float u0 = smem.y_lds[row][off + 0], u1 = smem.y_lds[row][off + 1];
          float u2 = smem.y_lds[row][off + 2], u3 = smem.y_lds[row][off + 3];
          had_128_wave32(&u0, &u1, &u2, &u3, lane);
          half* dp = out_act + (size_t)sl * {out_features}u + col_base + off;
          half4 sg = *((const half4*)dp);
          h2_t* dst = (h2_t*)dp;
          dst[0] = pack_f2_h2((float)sg[0] * (u0 * vu0), (float)sg[1] * (u1 * vu1));
          dst[1] = pack_f2_h2((float)sg[2] * (u2 * vu2), (float)sg[3] * (u3 * vu3));
        }}
      }}
      if (sub + 1 < n_subs) WG_BARRIER();
    }}
  }}
  #undef RUN_KB_M64_3AHEAD
  #undef LOAD_XROT_M64
  #undef M64_GU_STEP
  #undef LOAD_SWIZ_H16"""

    src = _HIP_EXL3_COMMON + _gen_exl3_dq_helper(k2, nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256), {wpe})) {kname}(
    half* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const {in_t}* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_bank_slot,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ meta_out) {{
  SHARED_MEM int tile_slot[{m_tile}];
  SHARED_MEM union {{
    struct {{
      half xrot[{m_tile}][128]; // 8,192 B (m32) / 16,384 B (m64) XOR-swizzled by row&7!
      half b_lds[8][16][18];    // 4,608 B -> 12,928 B (m32: 5 WGs/WGP) / 21,248 B (m64: 3 WGs/WGP!)
    }} main;
    struct {{
      half xg[16][128];         // 4,096 B (XOR-swizzled)
      half xu[16][128];         // 4,096 B (XOR-swizzled)
      half b_lds[8][16][18];    // 4,608 B
    }} p16;
    float y_lds[16][128];       // 8,192 B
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

  if (wave == 0) {{
{tslot_load}
  }}
  WG_BARRIER();

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int col_base = WAVE_UNIFORM(gidx0 * 128);
  int n_tile   = WAVE_UNIFORM(gidx0 * 8 + wave);
  int r0_h2    = lane & 3;
  int c0       = lane >> 2;

  {swiz_load_def}

  // Fast Path B (t_cnt <= 16): single batched x-load + interleaved 4-in-flight g0,u0,g1,u1 (vmcnt(3/2), 100% FP32 SwiGLU!)
  if (t_cnt <= 16) {{
    Exl3Meta meta = exl3_make_meta(lane);
    const unsigned char* wg_slot = W_gate + (size_t)e * {slot_bytes}u;
    const unsigned char* wu_slot = W_up   + (size_t)e * {slot_bytes}u;
    float8 cg0 = {{0,0,0,0,0,0,0,0}};
    float8 cu0 = {{0,0,0,0,0,0,0,0}};
    const unsigned int* gp = (const unsigned int*)wg_slot + (size_t)n_tile * {tile_u32}u;
    const unsigned int* up = (const unsigned int*)wu_slot + (size_t)n_tile * {tile_u32}u;
    const half* suh_g = (const half*)(wg_slot + {suh_off}u);
    const half* suh_u = (const half*)(wu_slot + {suh_off}u);
    int sl0 = WAVE_UNIFORM(tile_slot[wave * 2 + 0]);
    int sl1 = WAVE_UNIFORM(tile_slot[wave * 2 + 1]);
    int cw0 = (((lane >> 2) ^ ((wave * 2 + 0) & 7)) << 4) | ((lane & 3) << 2);
    int cw1 = (((lane >> 2) ^ ((wave * 2 + 1) & 7)) << 4) | ((lane & 3) << 2);
    #pragma nounroll
    for (int kb = 0; kb < 16; kb++) {{
      int k_off = kb * 128 + lane * 4;
      half4 sg_raw = *((const half4*)(suh_g + k_off));
      half4 su_raw = *((const half4*)(suh_u + k_off));
      {xv_type} xv0 = (sl0 >= 0) ? *((const {xv_type}*)(x + (size_t)(sl0 >> 3) * {in_features}u + k_off)) : ({xv_type}){xv_zero};
      {xv_type} xv1 = (sl1 >= 0) ? *((const {xv_type}*)(x + (size_t)(sl1 >> 3) * {in_features}u + k_off)) : ({xv_type}){xv_zero};
      __builtin_amdgcn_sched_barrier(0);
      float sg0 = (float)sg_raw[0], sg1 = (float)sg_raw[1], sg2 = (float)sg_raw[2], sg3 = (float)sg_raw[3];
      float su0 = (float)su_raw[0], su1 = (float)su_raw[1], su2 = (float)su_raw[2], su3 = (float)su_raw[3];
      {{
        float gh0 = 0.0f, gh1 = 0.0f, gh2 = 0.0f, gh3 = 0.0f, uh0 = 0.0f, uh1 = 0.0f, uh2 = 0.0f, uh3 = 0.0f;
        if (sl0 >= 0) {{
          {xv_unpack('xv0')}
          gh0 = x0 * sg0; gh1 = x1 * sg1; gh2 = x2 * sg2; gh3 = x3 * sg3;
          uh0 = x0 * su0; uh1 = x1 * su1; uh2 = x2 * su2; uh3 = x3 * su3;
          had_128_wave32(&gh0, &gh1, &gh2, &gh3, lane);
          had_128_wave32(&uh0, &uh1, &uh2, &uh3, lane);
        }}
        h2_t* dg = (h2_t*)(&smem.p16.xg[wave * 2 + 0][cw0]);
        h2_t* du = (h2_t*)(&smem.p16.xu[wave * 2 + 0][cw0]);
        dg[0] = pack_f2_h2(gh0, gh1); dg[1] = pack_f2_h2(gh2, gh3);
        du[0] = pack_f2_h2(uh0, uh1); du[1] = pack_f2_h2(uh2, uh3);
      }}
      {{
        float gh0 = 0.0f, gh1 = 0.0f, gh2 = 0.0f, gh3 = 0.0f, uh0 = 0.0f, uh1 = 0.0f, uh2 = 0.0f, uh3 = 0.0f;
        if (sl1 >= 0) {{
          {xv_unpack('xv1')}
          gh0 = x0 * sg0; gh1 = x1 * sg1; gh2 = x2 * sg2; gh3 = x3 * sg3;
          uh0 = x0 * su0; uh1 = x1 * su1; uh2 = x2 * su2; uh3 = x3 * su3;
          had_128_wave32(&gh0, &gh1, &gh2, &gh3, lane);
          had_128_wave32(&uh0, &uh1, &uh2, &uh3, lane);
        }}
        h2_t* dg = (h2_t*)(&smem.p16.xg[wave * 2 + 1][cw1]);
        h2_t* du = (h2_t*)(&smem.p16.xu[wave * 2 + 1][cw1]);
        dg[0] = pack_f2_h2(gh0, gh1); dg[1] = pack_f2_h2(gh2, gh3);
        du[0] = pack_f2_h2(uh0, uh1); du[1] = pack_f2_h2(uh2, uh3);
      }}
      WG_BARRIER();
      #define P16_STEP(CUR_R, XBUF, ACC, KT) do {{ \\
        h2_t w[4]; exl3_decode_raw((CUR_R), meta, w); \\
        h2_t* b0 = (h2_t*)(&smem.p16.b_lds[wave][c0][0]); \\
        h2_t* b1 = (h2_t*)(&smem.p16.b_lds[wave][c0 + 8][0]); \\
        b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3]; \\
        __builtin_amdgcn_wave_barrier(); \\
        {frag_t} bf = *((const {frag_t}*)(&smem.p16.b_lds[wave][lane16][{k_sub_off}])); \\
        {frag_t} af = LOAD_SWIZ_H16(XBUF, lane16, KT); \\
        ACC = {wmma_op}(af, bf, ACC); \\
      }} while (0)
      Exl3Raw g0 = exl3_load_raw(gp, meta, lane); gp += {row_stride_u32}u;
      Exl3Raw u0 = exl3_load_raw(up, meta, lane); up += {row_stride_u32}u;
      Exl3Raw g1, u1;
      #pragma nounroll
      for (int kt = 0; kt < 6; kt += 2) {{
        g1 = exl3_load_raw(gp, meta, lane); gp += {row_stride_u32}u;
        u1 = exl3_load_raw(up, meta, lane); up += {row_stride_u32}u;
        __builtin_amdgcn_sched_barrier(0);
        P16_STEP(g0, smem.p16.xg, cg0, kt);
        __builtin_amdgcn_sched_barrier(0);
        P16_STEP(u0, smem.p16.xu, cu0, kt);
        g0 = exl3_load_raw(gp, meta, lane); gp += {row_stride_u32}u;
        u0 = exl3_load_raw(up, meta, lane); up += {row_stride_u32}u;
        __builtin_amdgcn_sched_barrier(0);
        P16_STEP(g1, smem.p16.xg, cg0, kt + 1);
        __builtin_amdgcn_sched_barrier(0);
        P16_STEP(u1, smem.p16.xu, cu0, kt + 1);
      }}
      g1 = exl3_load_raw(gp, meta, lane); gp += {row_stride_u32}u;
      u1 = exl3_load_raw(up, meta, lane); up += {row_stride_u32}u;
      __builtin_amdgcn_sched_barrier(0);
      P16_STEP(g0, smem.p16.xg, cg0, 6);
      __builtin_amdgcn_sched_barrier(0);
      P16_STEP(u0, smem.p16.xu, cu0, 6);
      __builtin_amdgcn_sched_barrier(0);
      P16_STEP(g1, smem.p16.xg, cg0, 7);
      __builtin_amdgcn_sched_barrier(0);
      P16_STEP(u1, smem.p16.xu, cu0, 7);
      #undef P16_STEP
      WG_BARRIER();
    }}
    const half* svg = (const half*)(wg_slot + {svh_off}u) + col_base + lane * 4;
    const half* svu = (const half*)(wu_slot + {svh_off}u) + col_base + lane * 4;
    float vg0 = (float)svg[0], vg1 = (float)svg[1], vg2 = (float)svg[2], vg3 = (float)svg[3];
    float vu0 = (float)svu[0], vu1 = (float)svu[1], vu2 = (float)svu[2], vu3 = (float)svu[3];
    #pragma unroll
    for (int j = 0; j < 8; j++) smem.y_lds[{y_row_expr}][wave * 16 + lane16] = cg0[j];
    WG_BARRIER();
    float g0a[2], g1a[2], g2a[2], g3a[2];
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r, off = lane * 4;
      g0a[r] = smem.y_lds[row][off + 0]; g1a[r] = smem.y_lds[row][off + 1];
      g2a[r] = smem.y_lds[row][off + 2]; g3a[r] = smem.y_lds[row][off + 3];
      had_128_wave32(&g0a[r], &g1a[r], &g2a[r], &g3a[r], lane);
      g0a[r] = fast_silu(g0a[r] * vg0); g1a[r] = fast_silu(g1a[r] * vg1);
      g2a[r] = fast_silu(g2a[r] * vg2); g3a[r] = fast_silu(g3a[r] * vg3);
    }}
    WG_BARRIER();
    #pragma unroll
    for (int j = 0; j < 8; j++) smem.y_lds[{y_row_expr}][wave * 16 + lane16] = cu0[j];
    WG_BARRIER();
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r;
      int sl = WAVE_UNIFORM(tile_slot[row]);
      if (sl >= 0) {{
        int off = lane * 4;
        float u0 = smem.y_lds[row][off + 0], u1 = smem.y_lds[row][off + 1];
        float u2 = smem.y_lds[row][off + 2], u3 = smem.y_lds[row][off + 3];
        had_128_wave32(&u0, &u1, &u2, &u3, lane);
        h2_t* dst = (h2_t*)(out_act + (size_t)sl * {out_features}u + col_base + off);
        dst[0] = pack_f2_h2(g0a[r] * (u0 * vu0), g1a[r] * (u1 * vu1));
        dst[1] = pack_f2_h2(g2a[r] * (u2 * vu2), g3a[r] * (u3 * vu3));
      }}
    }}
    return;
  }}

{path_c_code}
}}
"""
    return src, (n_wg_x, max_tiles, 1), (32, 8, 1), kname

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
      exl3_dq8_tile(gp, meta, lane, w);
      h2_t* b0 = (h2_t*)(&smem.main.b_lds[wave][c0][0]);
      h2_t* b1 = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][0]);
      b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3];
      __builtin_amdgcn_wave_barrier();
      {frag_t} bg = *((const {frag_t}*)(&smem.main.b_lds[wave][lane16][{k_sub_off}]));
      {frag_t} ag = *((const {frag_t}*)(&smem.main.xg[lane16][kt * 16 + {k_sub_off}]));
      cg = {wmma_op}(ag, bg, cg);

      exl3_dq8_tile(up, meta, lane, w);
      b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3];
      __builtin_amdgcn_wave_barrier();
      {frag_t} bu = *((const {frag_t}*)(&smem.main.b_lds[wave][lane16][{k_sub_off}]));
      {frag_t} au = *((const {frag_t}*)(&smem.main.xu[lane16][kt * 16 + {k_sub_off}]));
      cu = {wmma_op}(au, bu, cu);

      gp += {row_stride_u32}u;
      up += {row_stride_u32}u;
    }}
    WG_BARRIER();
  }}

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.ep.yg[{y_row_expr}][wave * 16 + lane16] = cg[j];
    smem.ep.yu[{y_row_expr}][wave * 16 + lane16] = cu[j];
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
  out_features: int = 2048, in_features: int = 512, nt: bool = False, m_tile: int = 16,
  rdna4: bool = False, ordered: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Fused EXL3 MoE Down+Probs WMMA 16x16x16 Prefill (m_tile in {16, 32, 64}, RDNA3 & RDNA4, locked slot ABI).
  When `ordered=True`, writes one coalesced non-atomic `float4` per routed slot `(sl, col)` to `[tokens_total, out_features]`
  for deterministic 8-way reduction (eliminates `out_zero` and RDNA4 multi-SE L2 `global_atomic_add_f32` non-determinism)."""
  k2 = k_to_k2(K)
  assert m_tile in (16, 32, 64), f"unsupported m_tile={m_tile}"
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
  mtag = f"_m{m_tile}" if m_tile in (32, 64) else ""
  arch_pfx = "rdna4" if rdna4 else "rdna3"
  ord_tag = "_ord" if ordered else ""
  kname = f"{arch_pfx}_exl3_moe_dn_wmma{mtag}_k{k2_tag(k2)}_s{n_slots}_mt{max_tiles}{'_nt' if nt else ''}{ord_tag}"
  store_emit = (
    f"float* dst = out + (size_t)sl * {out_features}u + col_base + off;\n"
    "        float4 o4 = {h0 * (v0 * pj), h1 * (v1 * pj), h2 * (v2 * pj), h3 * (v3 * pj)};\n"
    "        *((float4*)dst) = o4;"
    if ordered
    else f"float* dst = out + (size_t)(sl >> 3) * {out_features}u + col_base + off;\n"
         "        ATOMIC_ADD_F32(dst + 0, h0 * (v0 * pj));\n"
         "        ATOMIC_ADD_F32(dst + 1, h1 * (v1 * pj));\n"
         "        ATOMIC_ADD_F32(dst + 2, h2 * (v2 * pj));\n"
         "        ATOMIC_ADD_F32(dst + 3, h3 * (v3 * pj));"
  )
  frag_t = "half8" if rdna4 else "half16"
  k_sub_off = "half_w * 8" if rdna4 else "0"
  wmma_op = "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12" if rdna4 else "WMMA_F16_F32"
  y_row_expr = "half_w * 8 + j" if rdna4 else "j * 2 + half_w"
  swiz_xa_def = (
    "#define LOAD_SWIZ_XA(ROW, KT) (*((const half8*)(&smem.main.xa[(ROW)][(((KT) ^ ((ROW) & 7)) << 4) + (half_w << 3)])))"
    if rdna4
    else "#define LOAD_SWIZ_XA(ROW, KT) (*((const half16*)(&smem.main.xa[(ROW)][((KT) ^ ((ROW) & 7)) << 4])))"
  )
  p16_af_expr = (
    "(*((const half8*)(&smem.p16.xa[lane16][(((KT) ^ (lane16 & 7)) << 4) + (half_w << 3)])))"
    if rdna4
    else "(*((const half16*)(&smem.p16.xa[lane16][((KT) ^ (lane16 & 7)) << 4])))"
  )

  if m_tile in (32, 64):
    wpe = "amdgpu_waves_per_eu(10, 10)"
    tslot_load = (
      "    tile_slot[lane] = (lane < t_cnt) ? sorted_slots[t_start + lane] : -1;"
      if m_tile == 32
      else "    tile_slot[lane] = (lane < t_cnt) ? sorted_slots[t_start + lane] : -1;\n"
           "    tile_slot[32 + lane] = (32 + lane < t_cnt) ? sorted_slots[t_start + 32 + lane] : -1;"
    )
    if m_tile == 32:
      hi_acc_decls = "  float8 cd0 = {0,0,0,0,0,0,0,0}, cd1 = {0,0,0,0,0,0,0,0};\n  int n_subs = 2;"
      hi_wmma_extra = ""
      hi_acc_sel = "(sub == 0) ? cd0 : cd1"
    else:
      hi_acc_decls = (
        "  float8 cd0 = {0,0,0,0,0,0,0,0}, cd1 = {0,0,0,0,0,0,0,0};\n"
        "  float8 cd2 = {0,0,0,0,0,0,0,0}, cd3 = {0,0,0,0,0,0,0,0};\n"
        "  int n_subs = WAVE_UNIFORM((t_cnt + 15) >> 4);"
      )
      hi_wmma_extra = f"""\n    __builtin_amdgcn_sched_barrier(0); \\
    cd2 = {wmma_op}(LOAD_SWIZ_XA(32 + lane16, KT), bd, cd2); \\
    __builtin_amdgcn_sched_barrier(0); \\
    cd3 = {wmma_op}(LOAD_SWIZ_XA(48 + lane16, KT), bd, cd3); \\"""
      hi_acc_sel = "(sub == 0) ? cd0 : ((sub == 1) ? cd1 : ((sub == 2) ? cd2 : cd3))"

    # Keep `_nt` in `kname` for ABI/hotpatch matching, disable `slc dlc` (`nt=False`) to eliminate
    # 2.0x K=3.5 112B cache-line overfetch on AMD:1 DDR5!
    src = _HIP_EXL3_COMMON + _gen_exl3_dq_helper(k2, nt=False) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256), {wpe})) {kname}(
    float* __restrict__ out,
    const unsigned char* __restrict__ W_down,
    const half* __restrict__ act,
    const float* __restrict__ probs,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_bank_slot,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ meta_out) {{
  SHARED_MEM int tile_slot[{m_tile}];
  SHARED_MEM union {{
    struct {{
      half xa[{m_tile}][128]; // 8,192 B (m32) / 16,384 B (m64) XOR-swizzled by row&7!
      half b_lds[8][16][18];  // 4,608 B -> 12,928 B (m32: 5 WGs/WGP) / 21,248 B (m64: 3 WGs/WGP!)
    }} main;
    struct {{
      half xa[16][256];       // 8,192 B (t_cnt <= 16: 2 kb2s x 16 tiles, r0/r1/r2 3-ahead vmcnt(2)!)
      half b_lds[8][16][18];  // 4,608 B -> 12,800 B!
    }} p16;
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

  if (wave == 0) {{
{tslot_load}
  }}
  WG_BARRIER();

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int col_base = gidx0 * 128;
  int n_tile   = gidx0 * 8 + wave;
  int r0_h2    = lane & 3;
  int c0       = lane >> 2;
  Exl3Meta meta = exl3_make_meta(lane);

  const unsigned char* wd_slot = W_down + (size_t)e * {slot_bytes}u;
  const unsigned int* dp = (const unsigned int*)wd_slot + (size_t)n_tile * {tile_u32}u;
  const half* suh_d = (const half*)(wd_slot + {suh_off}u);

  // Fast Path A (t_cnt <= 16): xa[16][256] (ONLY 2 kb2s, HALF the barriers!) + 16-tile r0/r1/r2 3-ahead (vmcnt(2)!)
  if (t_cnt <= 16) {{
    float8 cd0 = {{0,0,0,0,0,0,0,0}};
    int sl0 = WAVE_UNIFORM(tile_slot[wave * 2 + 0]);
    int sl1 = WAVE_UNIFORM(tile_slot[wave * 2 + 1]);
    int cw0 = (((lane >> 2) ^ ((wave * 2 + 0) & 7)) << 4) | ((lane & 3) << 2);
    int cw1 = (((lane >> 2) ^ ((wave * 2 + 1) & 7)) << 4) | ((lane & 3) << 2);
    #define P16_DN_STEP(CUR_R, KT) do {{ \\
      h2_t w[4]; exl3_decode_raw((CUR_R), meta, w); \\
      h2_t* b0 = (h2_t*)(&smem.p16.b_lds[wave][c0][0]); \\
      h2_t* b1 = (h2_t*)(&smem.p16.b_lds[wave][c0 + 8][0]); \\
      b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3]; \\
      __builtin_amdgcn_wave_barrier(); \\
      {frag_t} bd = *((const {frag_t}*)(&smem.p16.b_lds[wave][lane16][{k_sub_off}])); \\
      {frag_t} af = {p16_af_expr}; \\
      cd0 = {wmma_op}(af, bd, cd0); \\
    }} while (0)
    #pragma nounroll
    for (int kb2 = 0; kb2 < 2; kb2++) {{
      #pragma nounroll
      for (int ch = 0; ch < 2; ch++) {{
        int k_off = (kb2 * 2 + ch) * 128 + lane * 4;
        half4 sr  = *((const half4*)(suh_d + k_off));
        half4 av0 = (sl0 >= 0) ? *((const half4*)(act + (size_t)sl0 * {in_features}u + k_off)) : (half4){{(half)0.0f,(half)0.0f,(half)0.0f,(half)0.0f}};
        half4 av1 = (sl1 >= 0) ? *((const half4*)(act + (size_t)sl1 * {in_features}u + k_off)) : (half4){{(half)0.0f,(half)0.0f,(half)0.0f,(half)0.0f}};
        __builtin_amdgcn_sched_barrier(0);
        float sd0 = (float)sr[0], sd1 = (float)sr[1], sd2 = (float)sr[2], sd3 = (float)sr[3];
        {{
          float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
          if (sl0 >= 0) {{ h0 = (float)av0[0] * sd0; h1 = (float)av0[1] * sd1; h2 = (float)av0[2] * sd2; h3 = (float)av0[3] * sd3; had_128_wave32(&h0, &h1, &h2, &h3, lane); }}
          h2_t* da = (h2_t*)(&smem.p16.xa[wave * 2 + 0][(ch << 7) | cw0]);
          da[0] = pack_f2_h2(h0, h1); da[1] = pack_f2_h2(h2, h3);
        }}
        {{
          float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
          if (sl1 >= 0) {{ h0 = (float)av1[0] * sd0; h1 = (float)av1[1] * sd1; h2 = (float)av1[2] * sd2; h3 = (float)av1[3] * sd3; had_128_wave32(&h0, &h1, &h2, &h3, lane); }}
          h2_t* da = (h2_t*)(&smem.p16.xa[wave * 2 + 1][(ch << 7) | cw1]);
          da[0] = pack_f2_h2(h0, h1); da[1] = pack_f2_h2(h2, h3);
        }}
      }}
      WG_BARRIER();
      Exl3Raw r0 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
      Exl3Raw r1 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
      Exl3Raw r2 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
      #pragma nounroll
      for (int kt = 0; kt < 12; kt += 3) {{
        __builtin_amdgcn_sched_barrier(0);
        P16_DN_STEP(r0, kt + 0);
        r0 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
        __builtin_amdgcn_sched_barrier(0);
        P16_DN_STEP(r1, kt + 1);
        r1 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
        __builtin_amdgcn_sched_barrier(0);
        P16_DN_STEP(r2, kt + 2);
        r2 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
      }}
      __builtin_amdgcn_sched_barrier(0);
      P16_DN_STEP(r0, 12);
      r0 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
      __builtin_amdgcn_sched_barrier(0);
      P16_DN_STEP(r1, 13);
      __builtin_amdgcn_sched_barrier(0);
      P16_DN_STEP(r2, 14);
      __builtin_amdgcn_sched_barrier(0);
      P16_DN_STEP(r0, 15);
      WG_BARRIER();
    }}
    #undef P16_DN_STEP
    const half* svd = (const half*)(wd_slot + {svh_off}u) + col_base + lane * 4;
    half4 svdr = *((const half4*)svd);
    float v0 = (float)svdr[0], v1 = (float)svdr[1], v2 = (float)svdr[2], v3 = (float)svdr[3];
    #pragma unroll
    for (int j = 0; j < 8; j++) smem.y_lds[{y_row_expr}][wave * 16 + lane16] = cd0[j];
    WG_BARRIER();
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r;
      int sl = WAVE_UNIFORM(tile_slot[row]);
      if (sl >= 0) {{
        int off = lane * 4;
        float h0 = smem.y_lds[row][off + 0], h1 = smem.y_lds[row][off + 1];
        float h2 = smem.y_lds[row][off + 2], h3 = smem.y_lds[row][off + 3];
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        float pj = probs[sl];
        {store_emit}
      }}
    }}
    return;
  }}

  // Path B (17 <= t_cnt <= {m_tile}): batched half4 act-load + r0/r1/r2 3-ahead (vmcnt(2), ZERO vmcnt(0)!)
{hi_acc_decls}

  {swiz_xa_def}

  #define M32_DN_STEP(CUR_R, KT) do {{ \\
    h2_t w[4]; exl3_decode_raw((CUR_R), meta, w); \\
    h2_t* b0 = (h2_t*)(&smem.main.b_lds[wave][c0][0]); \\
    h2_t* b1 = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][0]); \\
    b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3]; \\
    __builtin_amdgcn_wave_barrier(); \\
    {frag_t} bd = *((const {frag_t}*)(&smem.main.b_lds[wave][lane16][{k_sub_off}])); \\
    cd0 = {wmma_op}(LOAD_SWIZ_XA(lane16, KT), bd, cd0); \\
    __builtin_amdgcn_sched_barrier(0); \\
    cd1 = {wmma_op}(LOAD_SWIZ_XA(16 + lane16, KT), bd, cd1); \\{hi_wmma_extra}
  }} while (0)

  #pragma nounroll
  for (int kb = 0; kb < 4; kb++) {{
    int k_off = kb * 128 + lane * 4;
    half4 sr = *((const half4*)(suh_d + k_off));
    float sd0 = (float)sr[0], sd1 = (float)sr[1], sd2 = (float)sr[2], sd3 = (float)sr[3];
    #pragma nounroll
    for (int p = 0; p < n_subs; p++) {{
      int r0 = p * 16 + wave * 2;
      int sl0 = WAVE_UNIFORM(tile_slot[r0 + 0]);
      int sl1 = WAVE_UNIFORM(tile_slot[r0 + 1]);
      half4 av0 = (sl0 >= 0) ? *((const half4*)(act + (size_t)sl0 * {in_features}u + k_off)) : (half4){{(half)0.0f,(half)0.0f,(half)0.0f,(half)0.0f}};
      half4 av1 = (sl1 >= 0) ? *((const half4*)(act + (size_t)sl1 * {in_features}u + k_off)) : (half4){{(half)0.0f,(half)0.0f,(half)0.0f,(half)0.0f}};
      __builtin_amdgcn_sched_barrier(0);
      {{
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        if (sl0 >= 0) {{ h0 = (float)av0[0] * sd0; h1 = (float)av0[1] * sd1; h2 = (float)av0[2] * sd2; h3 = (float)av0[3] * sd3; had_128_wave32(&h0, &h1, &h2, &h3, lane); }}
        int cw = (((lane >> 2) ^ (r0 & 7)) << 4) | ((lane & 3) << 2);
        h2_t* da = (h2_t*)(&smem.main.xa[r0][cw]); da[0] = pack_f2_h2(h0, h1); da[1] = pack_f2_h2(h2, h3);
      }}
      {{
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        if (sl1 >= 0) {{ h0 = (float)av1[0] * sd0; h1 = (float)av1[1] * sd1; h2 = (float)av1[2] * sd2; h3 = (float)av1[3] * sd3; had_128_wave32(&h0, &h1, &h2, &h3, lane); }}
        int r1 = r0 + 1;
        int cw = (((lane >> 2) ^ (r1 & 7)) << 4) | ((lane & 3) << 2);
        h2_t* da = (h2_t*)(&smem.main.xa[r1][cw]); da[0] = pack_f2_h2(h0, h1); da[1] = pack_f2_h2(h2, h3);
      }}
    }}
    WG_BARRIER();

    // Ping-pong r0/r1 (kt += 2, ZERO cur=nxt, ZERO vmcnt(0), V<=96, 0B spills!)
    Exl3Raw r0 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
    Exl3Raw r1;
    #pragma nounroll
    for (int kt = 0; kt < 6; kt += 2) {{
      r1 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
      __builtin_amdgcn_sched_barrier(0);
      M32_DN_STEP(r0, kt);
      r0 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
      __builtin_amdgcn_sched_barrier(0);
      M32_DN_STEP(r1, kt + 1);
    }}
    r1 = exl3_load_raw(dp, meta, lane); dp += {row_stride_u32}u;
    __builtin_amdgcn_sched_barrier(0);
    M32_DN_STEP(r0, 6);
    __builtin_amdgcn_sched_barrier(0);
    M32_DN_STEP(r1, 7);
    WG_BARRIER();
  }}
  #undef M32_DN_STEP
  #undef LOAD_SWIZ_XA

  const half* svd = (const half*)(wd_slot + {svh_off}u) + col_base + lane * 4;
  half4 svdr = *((const half4*)svd);
  float v0 = (float)svdr[0], v1 = (float)svdr[1], v2 = (float)svdr[2], v3 = (float)svdr[3];
  #pragma nounroll
  for (int sub = 0; sub < n_subs; sub++) {{
    float8 acc = {hi_acc_sel};
    #pragma unroll
    for (int j = 0; j < 8; j++) smem.y_lds[{y_row_expr}][wave * 16 + lane16] = acc[j];
    WG_BARRIER();
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int row = wave * 2 + r;
      int sl = WAVE_UNIFORM(tile_slot[sub * 16 + row]);
      if (sl >= 0) {{
        int off = lane * 4;
        float h0 = smem.y_lds[row][off + 0], h1 = smem.y_lds[row][off + 1];
        float h2 = smem.y_lds[row][off + 2], h3 = smem.y_lds[row][off + 3];
        had_128_wave32(&h0, &h1, &h2, &h3, lane);
        float pj = probs[sl];
        {store_emit}
      }}
    }}
    if (sub + 1 < n_subs) WG_BARRIER();
  }}
}}
"""
    return src, (n_wg_x, max_tiles, 1), (32, 8, 1), kname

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
      exl3_dq8_tile(dp, meta, lane, w);
      h2_t* b0 = (h2_t*)(&smem.main.b_lds[wave][c0][0]);
      h2_t* b1 = (h2_t*)(&smem.main.b_lds[wave][c0 + 8][0]);
      b0[r0_h2] = w[0]; b0[r0_h2 + 4] = w[1]; b1[r0_h2] = w[2]; b1[r0_h2 + 4] = w[3];
      __builtin_amdgcn_wave_barrier();
      {frag_t} bd = *((const {frag_t}*)(&smem.main.b_lds[wave][lane16][{k_sub_off}]));
      {frag_t} ad = *((const {frag_t}*)(&smem.main.xa[lane16][kt * 16 + {k_sub_off}]));
      cd = {wmma_op}(ad, bd, cd);
      dp += {row_stride_u32}u;
    }}
    WG_BARRIER();
  }}

  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    smem.y_lds[{y_row_expr}][wave * 16 + lane16] = cd[j];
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
      {store_emit}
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
