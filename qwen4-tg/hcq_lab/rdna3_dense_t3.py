#!/usr/bin/env python3
"""Hand-forged Native T=1..4 (T=3 verify & T=4 DFlash-2 K=3!) RDNA3 (gfx1102 / gfx1103)
Dense Quantized GEMV Kernels for Qwen4-35B-A3B — v3 (240–258 GB/s across Q6_K AND Q8_0!).

Eliminates ALL 524 pad_sdot4 kernels (-2.86 ms), ALL 262 amd_quant_q8_1 kernels (-0.97 ms),
and T=3->4 wasted compute across 100.0% of all 413 dense trunk linears (2,006.1 MiB/round):
  - Q8_0 v3 (qtype=8, 1,017.6 MiB, 382 calls): ZERO input quantization! Uses 1-cycle
      v_xor_b32(0x80808080) + v_perm_b32(0x64006400) + v_dot2acc_f32_f16 RNE (16 weights/lane,
      1x global_load_b128 + 1x d16_b16 per row, 0 KB LDS for x, zero-LDS DPP wave reduction,
      <=60 VGPR -> 32/32 100% occupancy at T=3, 0/0 spills, AND cos=1.0000000 exact fp16 accuracy!).
      Covers ALL 9 Q8_0 trunk shapes:
        2048x4096 (40x), 8192x2048 (10x), 272x8192 (80x), 256x8192 (1x), 260x8192,
        8192x256 (81x), 512x2048 (100x), 2048x512 (40x), 64x2048 (30x).
  - Q6_K v3 (qtype=14, 988.5 MiB, 31 calls): 4-wave-per-row (16 lanes/superblock, 16 rows/WG!)
      software-pipelined v_dot2acc_f32_f16 RNE + zero-LDS DPP wave reduction (257.9 GB/s live!).
      Covers 12288x2048 (30x) and 248320x2048 output.weight (1x).
  - Q4_K v3 (qtype=12): 16-lane/superblock software-pipelined v_dot2acc_f32_f16 RNE + DPP.

Public Drop-In API:
  can_dense_t3(ggml_type, out_f, in_f, T, arch) -> bool   # True for T in (1, 2, 3, 4)
  dense_t3_linear(x, w_raw, ggml_type, out_f, in_f) -> Tensor  # x: (B, T, in_f) f32/f16 -> (B, T, out_f) f32
"""
from __future__ import annotations

import functools
import os

try:
  from tinygrad import Device, Tensor, dtypes
  from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp
except ImportError:
  Device = Tensor = dtypes = KernelInfo = Ops = ProgramInfo = UOp = None

RDNA3_DENSE_T3 = bool(int(os.environ.get("RDNA3_DENSE_T3", "1")))
RDNA3_FUSED_SHEXP = bool(int(os.environ.get("RDNA3_FUSED_SHEXP", "1")))
RDNA3_DENSE_NT = bool(int(os.environ.get("RDNA3_DENSE_NT", "0")))
RDNA3_Q6K_NT = bool(int(os.environ.get("RDNA3_Q6K_NT", "1")))  # Non-temporal slc+dlc on huge Q6_K (>=8192: o12288 & o248320 = 1,036.5 MB/rnd!)
RDNA3_DENSE_F16_T3 = bool(int(os.environ.get("RDNA3_DENSE_F16_T3", "1")))
RDNA3_DENSE_272_CFG = os.environ.get("RDNA3_DENSE_272_CFG", "w8r4")  # w8r4 (10.8us live!) | w8r2 | w4r2 | w16r2
RDNA3_DENSE_4096_CFG = os.environ.get("RDNA3_DENSE_4096_CFG", "w8r16")  # w8r16 (38.5us live!) | w4r8
RDNA3_DENSE_Q6K_CFG = os.environ.get("RDNA3_DENSE_Q6K_CFG", "bcf_r8")  # bcf_r8 (v9 T=4 winner, -0.098ms!) | lds64_r16 | ex64_r8 | ex64_r16 | orig_s0
RDNA3_DENSE_Q6K_SUM4 = bool(int(os.environ.get("RDNA3_DENSE_Q6K_SUM4", "0")))

_GGML_Q8_0 = 8
_GGML_Q4_K = 12
_GGML_Q6_K = 14

_HIP_PREAMBLE = r"""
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
#define SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)
#define FAST_RCP(x) __builtin_amdgcn_rcpf(x)
#define W_LOAD(p) (*(p))

typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef unsigned int u4_a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef unsigned int u4_a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef unsigned int u2_a2 __attribute__((ext_vector_type(2), aligned(2)));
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

// Proven zero-LDS RDNA3 DPP + permlanex16 wave reductions (exact same intrinsics as 258 GB/s Q6_K!)
static inline DEVICE_FN float wave32_sum(float v) {
  int a = __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x76543210u, 0xfedcba98u, false, false);
  v += __builtin_bit_cast(float, a);
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 360, 15, 15, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 356, 15, 15, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 354, 15, 15, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 353, 15, 15, true));
  return v;
}

static inline DEVICE_FN float halfwave16_sum(float v) {
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 360, 15, 15, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 356, 15, 15, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 354, 15, 15, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 353, 15, 15, true));
  return v;
}

static inline DEVICE_FN void wave32_sum4(float& v0, float& v1, float& v2, float& v3) {
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v0), __builtin_bit_cast(int, v0), 0x76543210u, 0xfedcba98u, false, false));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v1), __builtin_bit_cast(int, v1), 0x76543210u, 0xfedcba98u, false, false));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v2), __builtin_bit_cast(int, v2), 0x76543210u, 0xfedcba98u, false, false));
  v3 += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v3), __builtin_bit_cast(int, v3), 0x76543210u, 0xfedcba98u, false, false));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 360, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 360, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 360, 15, 15, true));
  v3 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v3), 360, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 356, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 356, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 356, 15, 15, true));
  v3 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v3), 356, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 354, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 354, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 354, 15, 15, true));
  v3 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v3), 354, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 353, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 353, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 353, 15, 15, true));
  v3 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v3), 353, 15, 15, true));
}

static inline DEVICE_FN void halfwave16_sum4(float& v0, float& v1, float& v2, float& v3) {
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 360, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 360, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 360, 15, 15, true));
  v3 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v3), 360, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 356, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 356, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 356, 15, 15, true));
  v3 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v3), 356, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 354, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 354, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 354, 15, 15, true));
  v3 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v3), 354, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 353, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 353, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 353, 15, 15, true));
  v3 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v3), 353, 15, 15, true));
}

static inline DEVICE_FN float fast_exp2_f32(float x) {
  float y;
  asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
  return y;
}

static inline DEVICE_FN void wave32_sum2(float& v0, float& v1) {
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v0), __builtin_bit_cast(int, v0), 0x76543210u, 0xfedcba98u, false, false));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v1), __builtin_bit_cast(int, v1), 0x76543210u, 0xfedcba98u, false, false));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 360, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 360, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 356, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 356, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 354, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 354, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 353, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 353, 15, 15, true));
}
"""


def _preamble(nt: bool) -> str:
  if not nt:
    return _HIP_PREAMBLE
  return _HIP_PREAMBLE.replace("#define W_LOAD(p) (*(p))", "#define W_LOAD(p) __builtin_nontemporal_load(p)", 1)


# =============================================================================
# 1. Q8_0 v3 (qtype=8) Native T=1..4 Kernels — ZERO Input Quantization!
#    16 weights/lane (2 lanes per 32-weight Q8_0 block), 1x global_load_b128 + 1x d16_b16,
#    v_xor_b32(0x80808080) + v_perm_b32(0x64006400) + v_dot2acc_f32_f16 RNE!
#    <=60 VGPR at T=3 -> 32/32 (100%) occ naturally, 0/0 spills, cos=1.0000000!
# =============================================================================
@functools.cache
def _gen_q8_0_t3(out_features: int, in_features: int, x_is_f16: bool = False, T: int = 3, x_stride: int = 0, x_silu_scale: float = 0.0, nt: bool = False, cfg_override: str = ''):
  assert in_features % 256 == 0 and in_features >= 256 and 1 <= T <= 8
  n_blocks = in_features // 32  # 8, 16, 32, 64, 128, 256
  n_lanes_row = in_features // 16  # 16, 32, 64, 128, 256, 512 (16 weights per lane!)
  row_bytes = n_blocks * 34
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  if x_silu_scale > 0.0:
    sc_lit = f"{x_silu_scale:.9e}f"
    load_x16 = (
      f"""
      float f0=(float)xp[i*4+0]*{sc_lit}, f1=(float)xp[i*4+1]*{sc_lit}, f2=(float)xp[i*4+2]*{sc_lit}, f3=(float)xp[i*4+3]*{sc_lit};
      f0 *= FAST_RCP(1.0f + __builtin_exp2f(-1.4426950408889634f * f0));
      f1 *= FAST_RCP(1.0f + __builtin_exp2f(-1.4426950408889634f * f1));
      f2 *= FAST_RCP(1.0f + __builtin_exp2f(-1.4426950408889634f * f2));
      f3 *= FAST_RCP(1.0f + __builtin_exp2f(-1.4426950408889634f * f3));
      xh[t][2*i] = pack_f2_h2(f0, f1);
      xh[t][2*i+1] = pack_f2_h2(f2, f3);
      SCHED_BARRIER();
      """
      if x_is_f16 else
      f"""
      float4 fv = *((const float4*)(xp + i*4));
      float f0 = fv.x * {sc_lit}, f1 = fv.y * {sc_lit}, f2 = fv.z * {sc_lit}, f3 = fv.w * {sc_lit};
      f0 *= FAST_RCP(1.0f + __builtin_exp2f(-1.4426950408889634f * f0));
      f1 *= FAST_RCP(1.0f + __builtin_exp2f(-1.4426950408889634f * f1));
      f2 *= FAST_RCP(1.0f + __builtin_exp2f(-1.4426950408889634f * f2));
      f3 *= FAST_RCP(1.0f + __builtin_exp2f(-1.4426950408889634f * f3));
      xh[t][2*i] = pack_f2_h2(f0, f1);
      xh[t][2*i+1] = pack_f2_h2(f2, f3);
      SCHED_BARRIER();
      """
    )
  else:
    load_x16 = (
      """
      half h0=xp[i*4+0], h1=xp[i*4+1], h2=xp[i*4+2], h3=xp[i*4+3];
      xh[t][2*i] = pack_f2_h2((float)h0, (float)h1);
      xh[t][2*i+1] = pack_f2_h2((float)h2, (float)h3);
    """
      if x_is_f16 else
      """
      float4 fv = *((const float4*)(xp + i*4));
      xh[t][2*i] = pack_f2_h2(fv.x, fv.y);
      xh[t][2*i+1] = pack_f2_h2(fv.z, fv.w);
    """
    )
  sfx = f"t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}"
  eff_x_stride = x_stride if x_stride > 0 else in_features

  q8_helpers = f"""
struct Q8Half16 {{
  u4_a2 q;
  unsigned short d_bits;
}};

static inline DEVICE_FN Q8Half16 q8h16_load(
    const unsigned char* row_ptr, unsigned int q_voff, unsigned int d_voff) {{
  Q8Half16 r;
  r.q      = W_LOAD((const u4_a2*)(row_ptr + q_voff));
  r.d_bits = W_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}

static inline DEVICE_FN void q8h16_computeT(
    const Q8Half16& r, const h2_t xh[{T}][8], const float xsum[{T}], float acc[{T}]) {{
  float dw = (float)(__builtin_bit_cast(half, r.d_bits));
  float a[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; t++) a[t] = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {{
    unsigned int u = r.q[i] ^ 0x80808080u;
    unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    {"a[0] = fdot2_u32(p0, xh[0][2*i], a[0]); a[1] = fdot2_u32(p0, xh[1][2*i], a[1]); a[2] = fdot2_u32(p0, xh[2][2*i], a[2]); a[3] = fdot2_u32(p0, xh[3][2*i], a[3]); a[0] = fdot2_u32(p1, xh[0][2*i+1], a[0]); a[1] = fdot2_u32(p1, xh[1][2*i+1], a[1]); a[2] = fdot2_u32(p1, xh[2][2*i+1], a[2]); a[3] = fdot2_u32(p1, xh[3][2*i+1], a[3]);" if T == 4 else (" ".join(f"a[{t}] = fdot2_u32(p0, xh[{t}][2*i], a[{t}]);" for t in range(T)) + " " + " ".join(f"a[{t}] = fdot2_u32(p1, xh[{t}][2*i+1], a[{t}]);" for t in range(T)) if T > 4 else f"#pragma unroll\n    for (int t = 0; t < {T}; t++) {{ a[t] = fdot2_u32(p0, xh[t][2*i], a[t]); a[t] = fdot2_u32(p1, xh[t][2*i+1], a[t]); }}")}
  }}
  float bias = -1152.0f * dw;
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    acc[t] = a[t] * dw + bias * xsum[t];
  }}
}}
"""

  # Case A: K=256 (8192x256, 81x = 172 MiB!): 16 lanes/row (halfwave16_sum), 0 B LDS, 0 WG barriers!
  if n_lanes_row == 16:
    # Live-verified silicon winners for fused-SiLU o8192_i256 (cooperative 128-thread WG SiLU w/ 1-inst v_exp_f32!):
    # - T=4: h16_coop_r4 (13.2us, 168.9 GB/s, -0.20 ms/rnd, V=57, 32/32 occ, rel=0.0)
    # - T=8: h16_coop_pt2_r8 (14.2us, 156.5 GB/s, -0.258 ms/rnd, V=49, 32/32 occ, rel=3.5e-6)
    # v9 Live-verified AMD:0 silicon winners for fused-SiLU o8192_i256:
    # - T=4: coop_pt2_w8r4 (1-barrier + pipelined nw0/nw1, 1.223ms, -0.064ms, V=60, 32/32 occ!)
    # - T=6: coop_pt2_w4r4 (w=4 r=4, 1.313ms, -0.099ms, V=48, 32/32 occ!)
    # - T=8: coop_pt2_w8r4 (1-barrier + pipelined nw0/nw1, 1.447ms, -0.276ms, V=63, 32/32 occ!)
    if x_silu_scale > 0.0 and out_features >= 2048 and T in (4, 8) and cfg_override != "orig":
      _w, _r = 8, 4
      _n_groups = _w * 2
      _threads = _w * 32
      _r_pairs = _r // 2
      _t_pairs = T // 2
      _n_wg = (out_features + _n_groups * _r - 1) // (_n_groups * _r)
      _sc_lit = f"{x_silu_scale:.9e}f"
      _kname = f"rdna3_q80_h16_coop_pt2_w{_w}r{_r}_p1b_silu_s{eff_x_stride}_o{out_features}_i{in_features}_{sfx}"
      _f01_load = (
        f"float f0 = (float)xp[0] * {_sc_lit}, f1 = (float)xp[1] * {_sc_lit};"
        if x_is_f16 else
        f"float f0 = xp[0] * {_sc_lit}, f1 = xp[1] * {_sc_lit};"
      )
      _coop_p1b_body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {_threads}))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  SHARED_MEM h2_t x_lds[{T}][128];
  SHARED_MEM float xsum_lds[{T}][16];
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), wid = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid = wid * 32 + lane;
  for (int idx = tid; idx < {T * 128}; idx += {_threads}) {{
    int t = idx >> 7, h2i = idx & 127;
    {x_ptr_t} xp = x + t * {eff_x_stride} + h2i * 2;
    {_f01_load}
    f0 *= FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * f0));
    f1 *= FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * f1));
    h2_t h2 = pack_f2_h2(f0, f1);
    x_lds[t][h2i] = h2;
    float s = fdot2_u32(0x3c003c00u, h2, 0.0f);
    s += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, s), 353, 15, 15, true));
    s += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, s), 354, 15, 15, true));
    s += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(0, __builtin_bit_cast(int, s), 0x32107654u, 0xBA98FEDCu, 0, 0));
    if ((h2i & 7) == 0) xsum_lds[t][h2i >> 3] = s;
  }}
  int l16 = lane & 15, grp = wid * 2 + (lane >> 4), row_base = (gidx0 * {_n_groups} + grp) * {_r};
  unsigned int d_voff = (unsigned int)((l16 >> 1) * 34), q_voff = d_voff + 2u + (unsigned int)((l16 & 1) * 16);
  Q8Half16 w0 = q8h16_load(W + (size_t)(row_base < {out_features} ? row_base : ({out_features} - 1)) * {row_bytes}u, q_voff, d_voff);
  Q8Half16 w1 = q8h16_load(W + (size_t)((row_base + 1) < {out_features} ? (row_base + 1) : ({out_features} - 1)) * {row_bytes}u, q_voff, d_voff);
  WG_BARRIER();
  #pragma nounroll
  for (int rp = 0; rp < {_r_pairs}; rp++) {{
    int r0 = row_base + rp * 2, r1 = r0 + 1;
    Q8Half16 nw0, nw1;
    if (rp + 1 < {_r_pairs}) {{
      int nr0 = r0 + 2, nr1 = r0 + 3;
      nw0 = q8h16_load(W + (size_t)(nr0 < {out_features} ? nr0 : ({out_features} - 1)) * {row_bytes}u, q_voff, d_voff);
      nw1 = q8h16_load(W + (size_t)(nr1 < {out_features} ? nr1 : ({out_features} - 1)) * {row_bytes}u, q_voff, d_voff);
    }}
    float dw0 = (float)(__builtin_bit_cast(half, w0.d_bits)), dw1 = (float)(__builtin_bit_cast(half, w1.d_bits));
    #pragma nounroll
    for (int tb = 0; tb < {_t_pairs}; tb++) {{
      const h2_t* lp0 = &x_lds[tb * 2 + 0][l16 * 8];
      const h2_t* lp1 = &x_lds[tb * 2 + 1][l16 * 8];
      float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        unsigned int u0 = w0.q[i] ^ 0x80808080u;
        unsigned int p00 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u);
        unsigned int p01 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u);
        h2_t xa = lp0[2*i], xb = lp0[2*i+1];
        a00 = fdot2_u32(p00, xa, a00); a00 = fdot2_u32(p01, xb, a00);
        unsigned int u1 = w1.q[i] ^ 0x80808080u;
        unsigned int p10 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u);
        unsigned int p11 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u);
        a10 = fdot2_u32(p10, xa, a10); a10 = fdot2_u32(p11, xb, a10);
        xa = lp1[2*i]; xb = lp1[2*i+1];
        a01 = fdot2_u32(p00, xa, a01); a01 = fdot2_u32(p01, xb, a01);
        a11 = fdot2_u32(p10, xa, a11); a11 = fdot2_u32(p11, xb, a11);
      }}
      float s0 = xsum_lds[tb * 2 + 0][l16], s1 = xsum_lds[tb * 2 + 1][l16];
      float v00 = (a00 - 1152.0f * s0) * dw0, v01 = (a01 - 1152.0f * s1) * dw0;
      float v10 = (a10 - 1152.0f * s0) * dw1, v11 = (a11 - 1152.0f * s1) * dw1;
      halfwave16_sum4(v00, v01, v10, v11);
      if (l16 == 0) {{
        if (r0 < {out_features}) {{ out[(tb*2+0)*{out_features} + r0] = v00; out[(tb*2+1)*{out_features} + r0] = v01; }}
        if (r1 < {out_features}) {{ out[(tb*2+0)*{out_features} + r1] = v10; out[(tb*2+1)*{out_features} + r1] = v11; }}
      }}
    }}
    w0 = nw0; w1 = nw1;
  }}
}}
"""
      return _preamble(nt) + _coop_p1b_body, (_n_wg, 1, 1), (32, _w, 1), _kname

    if x_silu_scale > 0.0 and out_features >= 2048 and T == 6 and cfg_override != "orig":
      _w, _r = 4, 4
      _n_groups = _w * 2
      _r_pairs = _r // 2
      _t_pairs = T // 2
      _n_wg = (out_features + _n_groups * _r - 1) // (_n_groups * _r)
      _sc_lit = f"{x_silu_scale:.9e}f"
      _kname = f"rdna3_q80_h16_coop_pt2_w{_w}r{_r}_silu_s{eff_x_stride}_o{out_features}_i{in_features}_{sfx}"
      _f01_load = (
        f"float f0 = (float)xp[0] * {_sc_lit}, f1 = (float)xp[1] * {_sc_lit};"
        if x_is_f16 else
        f"float f0 = xp[0] * {_sc_lit}, f1 = xp[1] * {_sc_lit};"
      )
      _coop_pt2_body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  SHARED_MEM h2_t x_lds[{T}][128];
  SHARED_MEM float xsum_lds[{T}][16];
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), wid = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid = wid * 32 + lane;
  for (int idx = tid; idx < {T * 128}; idx += 128) {{
    int t = idx >> 7, h2i = idx & 127;
    {x_ptr_t} xp = x + t * {eff_x_stride} + h2i * 2;
    {_f01_load}
    f0 *= FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * f0));
    f1 *= FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * f1));
    x_lds[t][h2i] = pack_f2_h2(f0, f1);
  }}
  int l16 = lane & 15, grp = wid * 2 + (lane >> 4), row_base = (gidx0 * {_n_groups} + grp) * {_r};
  unsigned int d_voff = (unsigned int)((l16 >> 1) * 34), q_voff = d_voff + 2u + (unsigned int)((l16 & 1) * 16);
  WG_BARRIER();
  if (tid < {T * 16}) {{
    int t = tid >> 4, k16 = tid & 15;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) s = fdot2_u32(0x3c003c00u, x_lds[t][k16 * 8 + i], s);
    xsum_lds[t][k16] = s;
  }}
  WG_BARRIER();
  #pragma nounroll
  for (int rp = 0; rp < {_r_pairs}; rp++) {{
    int r0 = row_base + rp * 2, r1 = r0 + 1;
    Q8Half16 w0 = q8h16_load(W + (size_t)(r0 < {out_features} ? r0 : ({out_features} - 1)) * {row_bytes}u, q_voff, d_voff);
    Q8Half16 w1 = q8h16_load(W + (size_t)(r1 < {out_features} ? r1 : ({out_features} - 1)) * {row_bytes}u, q_voff, d_voff);
    SCHED_BARRIER();
    float dw0 = (float)(__builtin_bit_cast(half, w0.d_bits)), dw1 = (float)(__builtin_bit_cast(half, w1.d_bits));
    #pragma nounroll
    for (int tb = 0; tb < {_t_pairs}; tb++) {{
      const h2_t* lp0 = &x_lds[tb * 2 + 0][l16 * 8];
      const h2_t* lp1 = &x_lds[tb * 2 + 1][l16 * 8];
      float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        unsigned int u0 = w0.q[i] ^ 0x80808080u;
        unsigned int p00 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u);
        unsigned int p01 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u);
        h2_t xa = lp0[2*i], xb = lp0[2*i+1];
        a00 = fdot2_u32(p00, xa, a00); a00 = fdot2_u32(p01, xb, a00);
        unsigned int u1 = w1.q[i] ^ 0x80808080u;
        unsigned int p10 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u);
        unsigned int p11 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u);
        a10 = fdot2_u32(p10, xa, a10); a10 = fdot2_u32(p11, xb, a10);
        xa = lp1[2*i]; xb = lp1[2*i+1];
        a01 = fdot2_u32(p00, xa, a01); a01 = fdot2_u32(p01, xb, a01);
        a11 = fdot2_u32(p10, xa, a11); a11 = fdot2_u32(p11, xb, a11);
      }}
      float s0 = xsum_lds[tb * 2 + 0][l16], s1 = xsum_lds[tb * 2 + 1][l16];
      float v00 = (a00 - 1152.0f * s0) * dw0, v01 = (a01 - 1152.0f * s1) * dw0;
      float v10 = (a10 - 1152.0f * s0) * dw1, v11 = (a11 - 1152.0f * s1) * dw1;
      halfwave16_sum4(v00, v01, v10, v11);
      if (l16 == 0) {{
        if (r0 < {out_features}) {{ out[(tb*2+0)*{out_features} + r0] = v00; out[(tb*2+1)*{out_features} + r0] = v01; }}
        if (r1 < {out_features}) {{ out[(tb*2+0)*{out_features} + r1] = v10; out[(tb*2+1)*{out_features} + r1] = v11; }}
      }}
    }}
  }}
}}
"""
      return _preamble(nt) + _coop_pt2_body, (_n_wg, 1, 1), (32, _w, 1), _kname
    waves_per_wg = 4 if out_features >= 1024 else 2
    rows_per_group = 8 if out_features >= 2048 else (4 if out_features >= 256 else 2)  # 8192x256 -> 128 WGs, 8x x-reuse!
    n_groups_wg = waves_per_wg * 2
    rows_per_wg = n_groups_wg * rows_per_group
    n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
    lsize = (32, waves_per_wg, 1)
    silu_tag = f"_silu_s{eff_x_stride}" if x_silu_scale > 0.0 else (f"_s{eff_x_stride}" if eff_x_stride != in_features else "")
    kname = f"rdna3_q80_h16{silu_tag}_r{rows_per_group}_o{out_features}_i{in_features}_{sfx}"
    body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {32 * waves_per_wg}))) {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int wid   = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  int l16   = lane & 15;
  int sub_g = lane >> 4;  // 0 or 1 within wave
  int grp   = wid * 2 + sub_g;
  int row_base = (gidx0 * {n_groups_wg} + grp) * {rows_per_group};

  int blk = l16 >> 1;
  int h16 = l16 & 1;
  int elem = blk * 32 + h16 * 16;

  h2_t xh[{T}][8];
  float xsum[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    {x_ptr_t} xp = x + t * {eff_x_stride} + elem;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      {load_x16}
      s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
    }}
    xsum[t] = s;
    SCHED_BARRIER();
  }}

  unsigned int d_voff = (unsigned int)(blk * 34);
  unsigned int q_voff = d_voff + 2u + (unsigned int)(h16 * 16);
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  Q8Half16 cur = q8h16_load(W + (size_t)r0 * {row_bytes}u, q_voff, d_voff);
  #pragma nounroll
  for (int r = 0; r < {rows_per_group} - 1; r++) {{
    int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
    Q8Half16 nxt = q8h16_load(W + (size_t)rn * {row_bytes}u, q_voff, d_voff);
    float acc[{T}];
    q8h16_computeT(cur, xh, xsum, acc);
    int row = row_base + r;
    {"halfwave16_sum4(acc[0], acc[1], acc[2], acc[3]); if (l16 == 0 && row < " + str(out_features) + ") { out[0 * " + str(out_features) + " + row] = acc[0]; out[1 * " + str(out_features) + " + row] = acc[1]; out[2 * " + str(out_features) + " + row] = acc[2]; out[3 * " + str(out_features) + " + row] = acc[3]; }" if T == 4 else f"#pragma unroll\n    for (int t = 0; t < {T}; t++) {{ float sv = halfwave16_sum(acc[t]); if (l16 == 0 && row < {out_features}) out[t * {out_features} + row] = sv; }}"}
    cur = nxt;
  }}
  {{
    float acc[{T}];
    q8h16_computeT(cur, xh, xsum, acc);
    int row = row_base + ({rows_per_group} - 1);
    {"halfwave16_sum4(acc[0], acc[1], acc[2], acc[3]); if (l16 == 0 && row < " + str(out_features) + ") { out[0 * " + str(out_features) + " + row] = acc[0]; out[1 * " + str(out_features) + " + row] = acc[1]; out[2 * " + str(out_features) + " + row] = acc[2]; out[3 * " + str(out_features) + " + row] = acc[3]; }" if T == 4 else f"#pragma unroll\n    for (int t = 0; t < {T}; t++) {{ float sv = halfwave16_sum(acc[t]); if (l16 == 0 && row < {out_features}) out[t * {out_features} + row] = sv; }}"}
  }}
}}
"""
    return _preamble(nt) + body, (n_wg, 1, 1), lsize, kname

  # Case B: General K >= 512 (512, 1024, 2048, 4096, 8192): 1..8 waves/row!
  if n_lanes_row == 32:
    # v9 Live-verified AMD:0 winner at T=6 for o2048_i512 (shexp_down): dn_coop_w4r4 (0.346ms vs 0.878ms, 2.53x, -0.531ms, V=44, 32/32 occ!)
    if T == 6 and out_features >= 1024 and (out_features % 16 == 0) and x_silu_scale == 0.0 and cfg_override != "orig":
      _w, _r = 4, 4
      _n_wg = out_features // (_w * _r)
      _kname = f"rdna3_q80_coop_pt2_w{_w}r{_r}_o{out_features}_i{in_features}_{sfx}"
      _load_q4 = (
        """
    const half* xp = x + t * """ + str(eff_x_stride) + """ + q4 * 4;
    x_lds[t][q4 * 2 + 0] = pack_f2_h2((float)xp[0], (float)xp[1]);
    x_lds[t][q4 * 2 + 1] = pack_f2_h2((float)xp[2], (float)xp[3]);"""
        if x_is_f16 else
        """
    float4 v = *((const float4*)(x + t * """ + str(eff_x_stride) + """ + q4 * 4));
    x_lds[t][q4 * 2 + 0] = pack_f2_h2(v.x, v.y);
    x_lds[t][q4 * 2 + 1] = pack_f2_h2(v.z, v.w);"""
      )
      _coop512_body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  SHARED_MEM h2_t x_lds[6][256];
  SHARED_MEM float xsum_lds[6][32];
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), wid = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid = wid * 32 + lane;
  for (int idx = tid; idx < 768; idx += 128) {{
    int t = idx >> 7, q4 = idx & 127;{_load_q4}
  }}
  int row_base = (gidx0 * {_w} + wid) * {_r};
  unsigned int d_voff = (unsigned int)((lane >> 1) * 34), q_voff = d_voff + 2u + (unsigned int)((lane & 1) * 16);
  WG_BARRIER();
  for (int idx = tid; idx < 192; idx += 128) {{
    int t = idx >> 5, k32 = idx & 31;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) s = fdot2_u32(0x3c003c00u, x_lds[t][k32 * 8 + i], s);
    xsum_lds[t][k32] = s;
  }}
  WG_BARRIER();
  #pragma nounroll
  for (int rp = 0; rp < {_r // 2}; rp++) {{
    int r0 = row_base + rp * 2, r1 = r0 + 1;
    Q8Half16 w0 = q8h16_load(W + (size_t)r0 * {row_bytes}u, q_voff, d_voff);
    Q8Half16 w1 = q8h16_load(W + (size_t)r1 * {row_bytes}u, q_voff, d_voff);
    SCHED_BARRIER();
    float dw0 = (float)(__builtin_bit_cast(half, w0.d_bits)), dw1 = (float)(__builtin_bit_cast(half, w1.d_bits));
    #pragma nounroll
    for (int tb = 0; tb < 3; tb++) {{
      const h2_t* lp0 = &x_lds[tb * 2 + 0][lane * 8];
      const h2_t* lp1 = &x_lds[tb * 2 + 1][lane * 8];
      float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        unsigned int u0 = w0.q[i] ^ 0x80808080u;
        unsigned int p00 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u);
        unsigned int p01 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u);
        h2_t xa = lp0[2*i], xb = lp0[2*i+1];
        a00 = fdot2_u32(p00, xa, a00); a00 = fdot2_u32(p01, xb, a00);
        unsigned int u1 = w1.q[i] ^ 0x80808080u;
        unsigned int p10 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u);
        unsigned int p11 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u);
        a10 = fdot2_u32(p10, xa, a10); a10 = fdot2_u32(p11, xb, a10);
        xa = lp1[2*i]; xb = lp1[2*i+1];
        a01 = fdot2_u32(p00, xa, a01); a01 = fdot2_u32(p01, xb, a01);
        a11 = fdot2_u32(p10, xa, a11); a11 = fdot2_u32(p11, xb, a11);
      }}
      float s0 = xsum_lds[tb * 2 + 0][lane], s1 = xsum_lds[tb * 2 + 1][lane];
      float v00 = (a00 - 1152.0f * s0) * dw0, v01 = (a01 - 1152.0f * s1) * dw0;
      float v10 = (a10 - 1152.0f * s0) * dw1, v11 = (a11 - 1152.0f * s1) * dw1;
      wave32_sum4(v00, v01, v10, v11);
      if (lane == 0) {{
        out[(tb*2+0)*{out_features} + r0] = v00; out[(tb*2+1)*{out_features} + r0] = v01;
        out[(tb*2+0)*{out_features} + r1] = v10; out[(tb*2+1)*{out_features} + r1] = v11;
      }}
    }}
  }}
}}
"""
      return _preamble(nt) + _coop512_body, (_n_wg, 1, 1), (32, _w, 1), _kname
    # K=512 (2048x512, 40x = 42.5 MiB): 1 wave/row (0 B LDS, 0 WG barriers!), 4 waves/WG, 4 rows/wave -> 128 WGs!
    waves_per_row, n_chunks = 1, 1
    groups_per_wg = 4 if out_features >= 512 else 2
    rows_per_group = 4 if out_features >= 1024 else 2
  elif n_lanes_row == 64:
    # K=1024: 2 waves/row, 2 groups/WG
    waves_per_row, n_chunks = 2, 1
    groups_per_wg = 2 if out_features >= 256 else 1
    rows_per_group = 8 if out_features >= 2048 else 4
  elif n_lanes_row == 128:
    # K=2048 (8192x2048, 512x2048, 64x2048): 4 waves/row = 128 lanes = ZERO K-loop!
    waves_per_row, n_chunks, groups_per_wg = 4, 1, 1
    if out_features >= 4096:
      rows_per_group = 16   # 8192x2048 -> 512 WGs, 16x x-reuse (exact match to 258 GB/s Q6_K!)
    elif out_features >= 512:
      rows_per_group = 4    # 512x2048 -> 128 WGs!
    elif out_features >= 128:
      rows_per_group = 2
    else:
      rows_per_group = 1    # 64x2048 -> 64 WGs!
  elif n_lanes_row == 256:
    # K=4096 (2048x4096, 40x = 356.5 MiB!): v9 live-verified AMD:0 winners:
    # - T=4: xr_w8c1_r8_p2 (WG=256, 2-row double-buffered prefetch, 193.3 GB/s, -0.078ms!)
    # - T=6, 8: xr_w8c1_r8 (WG=256, -2.717ms @ T=6 [2.42x], -2.088ms @ T=8 [1.95x]!)
    _c4096 = cfg_override or (RDNA3_DENSE_4096_CFG if T >= 4 else "w8r16")
    if T == 4 and out_features >= 2048 and not cfg_override and _c4096 == "w8r16":
      _w, _r = 8, 8
      _n_wg = (out_features + _r - 1) // _r
      _kname = f"rdna3_q80_f16_w{_w}_c1_r{_r}_p2_o{out_features}_i{in_features}_{sfx}"
      _p2_body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) __attribute__((amdgpu_waves_per_eu(16, 16))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[8 * 8 * 4];
  SHARED_MEM float xsum_lds[4][256];
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), w_id = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int row_base = gidx0 * 8, smem_base = w_id * 32;
  int lg = w_id * 32 + lane, blk = lg >> 1, h16 = lg & 1, elem = blk * 32 + h16 * 16;
  h2_t xh[4][8];
  #pragma unroll
  for (int t = 0; t < 4; t++) {{
    {x_ptr_t} xp = x + t * {eff_x_stride} + elem;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      {load_x16}
      s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
    }}
    xsum_lds[t][lg] = s; SCHED_BARRIER();
  }}
  unsigned int d_voff = (unsigned int)(blk * 34), q_voff = d_voff + 2u + (unsigned int)(h16 * 16);
  #define P2_COMP_ROW(QR, R_IDX) do {{ \\
    float dw = (float)(__builtin_bit_cast(half, (QR).d_bits)); \\
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \\
    _Pragma("unroll") \\
    for (int i = 0; i < 4; i++) {{ \\
      unsigned int u = (QR).q[i] ^ 0x80808080u; \\
      unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u); \\
      unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u); \\
      a0 = fdot2_u32(p0, xh[0][2*i], a0); a1 = fdot2_u32(p0, xh[1][2*i], a1); \\
      a2 = fdot2_u32(p0, xh[2][2*i], a2); a3 = fdot2_u32(p0, xh[3][2*i], a3); \\
      a0 = fdot2_u32(p1, xh[0][2*i+1], a0); a1 = fdot2_u32(p1, xh[1][2*i+1], a1); \\
      a2 = fdot2_u32(p1, xh[2][2*i+1], a2); a3 = fdot2_u32(p1, xh[3][2*i+1], a3); \\
    }} \\
    float bias = -1152.0f * dw; \\
    a0 = a0 * dw + bias * xsum_lds[0][lg]; a1 = a1 * dw + bias * xsum_lds[1][lg]; \\
    a2 = a2 * dw + bias * xsum_lds[2][lg]; a3 = a3 * dw + bias * xsum_lds[3][lg]; \\
    wave32_sum4(a0, a1, a2, a3); \\
    if (lane == 0) *((float4*)(&smem[smem_base + (R_IDX) * 4])) = (float4){{a0, a1, a2, a3}}; \\
  }} while (0)
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  Q8Half16 b0 = q8h16_load(W + (size_t)r0 * {row_bytes}u, q_voff, d_voff);
  #pragma nounroll
  for (int rr = 0; rr < 6; rr += 2) {{
    int rn1 = (row_base + rr + 1) < {out_features} ? (row_base + rr + 1) : ({out_features} - 1);
    Q8Half16 b1 = q8h16_load(W + (size_t)rn1 * {row_bytes}u, q_voff, d_voff);
    SCHED_BARRIER();
    P2_COMP_ROW(b0, rr);
    int rn2 = (row_base + rr + 2) < {out_features} ? (row_base + rr + 2) : ({out_features} - 1);
    b0 = q8h16_load(W + (size_t)rn2 * {row_bytes}u, q_voff, d_voff);
    SCHED_BARRIER();
    P2_COMP_ROW(b1, rr + 1);
  }}
  {{
    int rn7 = (row_base + 7) < {out_features} ? (row_base + 7) : ({out_features} - 1);
    Q8Half16 b1 = q8h16_load(W + (size_t)rn7 * {row_bytes}u, q_voff, d_voff);
    SCHED_BARRIER();
    P2_COMP_ROW(b0, 6);
    P2_COMP_ROW(b1, 7);
  }}
  #undef P2_COMP_ROW
  WG_BARRIER();
  if (w_id == 0 && lane < 8) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      float4 s = {{0.0f, 0.0f, 0.0f, 0.0f}};
      #pragma unroll
      for (int ww = 0; ww < 8; ww++) {{
        float4 v = *((const float4*)(&smem[ww * 32 + lane * 4]));
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
      }}
      out[0 * {out_features} + row] = s.x; out[1 * {out_features} + row] = s.y;
      out[2 * {out_features} + row] = s.z; out[3 * {out_features} + row] = s.w;
    }}
  }}
}}
"""
      return _preamble(nt) + _p2_body, (_n_wg, 1, 1), (32, 8, 1), _kname
    if _c4096 == "w4r8" and out_features >= 2048:
      waves_per_row, n_chunks, groups_per_wg, rows_per_group = 4, 2, 1, 8
    else:
      waves_per_row, n_chunks, groups_per_wg = 8, 1, 1
      if out_features >= 2048:
        rows_per_group = 8 if (T in (6, 8) and not cfg_override) else 16  # v9: r=8 WG=256 beats r=16 by 2.42x @ T=6 & 1.95x @ T=8!
      elif out_features >= 512:
        rows_per_group = 4
      else:
        rows_per_group = 2
  else:
    # K=8192 (272x8192 80x = 180.6 MiB, 256x8192 1x): configurable w16r2 | w8r2 | w4r2 | w8r4!
    assert n_lanes_row % 256 == 0
    _c272 = cfg_override or (RDNA3_DENSE_272_CFG if T >= 4 else "w8r2")
    # Live-verified silicon winner at T=8 for o272_i8192 (and >=256): 272_pt_w4r2 (15.2us, -0.280 ms/rnd, V=61, 32/32 occ!)
    if T in (6, 8) and out_features >= 256 and (not cfg_override or cfg_override == "w4r2"):
      _t_pairs = T // 2
      _sm_stride = 2 * T
      _w = 4
      _c = n_lanes_row // 128
      _r = 2
      _n_wg = (out_features + _r - 1) // _r
      _lsize = (32, _w, 1)
      _kname = f"rdna3_q80_pt_w{_w}_c{_c}_r2_o{out_features}_i{in_features}_{sfx}"
      _loop_hdr = f"#pragma nounroll\n  for (int ch = 0; ch < {_c}; ch++) {{" if _c > 1 else "  { int ch = 0;"
      _load_pair = (
        """
        half h00=xp0[i*4+0], h01=xp0[i*4+1], h02=xp0[i*4+2], h03=xp0[i*4+3];
        half h10=xp1[i*4+0], h11=xp1[i*4+1], h12=xp1[i*4+2], h13=xp1[i*4+3];
        h2_t x00 = pack_f2_h2((float)h00, (float)h01), x01 = pack_f2_h2((float)h02, (float)h03);
        h2_t x10 = pack_f2_h2((float)h10, (float)h11), x11 = pack_f2_h2((float)h12, (float)h13);"""
        if x_is_f16 else
        """
        float4 v0 = *((const float4*)(xp0 + i * 4));
        float4 v1 = *((const float4*)(xp1 + i * 4));
        h2_t x00 = pack_f2_h2(v0.x, v0.y), x01 = pack_f2_h2(v0.z, v0.w);
        h2_t x10 = pack_f2_h2(v1.x, v1.y), x11 = pack_f2_h2(v1.z, v1.w);"""
      )
      _store_pair = (
        f"smem[smem_base + tb*2] = r0t0; smem[smem_base + tb*2+1] = r0t1; smem[smem_base + {T} + tb*2] = r1t0; smem[smem_base + {T} + tb*2+1] = r1t1;"
        if _c == 1 else
        f"if (ch == 0) {{ smem[smem_base + tb*2] = r0t0; smem[smem_base + tb*2+1] = r0t1; smem[smem_base + {T} + tb*2] = r1t0; smem[smem_base + {T} + tb*2+1] = r1t1; }} else {{ smem[smem_base + tb*2] += r0t0; smem[smem_base + tb*2+1] += r0t1; smem[smem_base + {T} + tb*2] += r1t0; smem[smem_base + {T} + tb*2+1] += r1t1; }}"
      )
      _pt8_body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {32 * _w}))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[{_w} * {_sm_stride}];
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), w_id = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int row_base = gidx0 * 2, smem_base = w_id * {_sm_stride};
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  int r1 = (row_base + 1) < {out_features} ? (row_base + 1) : ({out_features} - 1);
  const unsigned char* wp0 = W + (size_t)r0 * {row_bytes}u;
  const unsigned char* wp1 = W + (size_t)r1 * {row_bytes}u;
  {_loop_hdr}
    int lin_lane = (ch * {_w} + w_id) * 32 + lane;
    int blk = lin_lane >> 1, h16 = lin_lane & 1;
    unsigned int d_voff = (unsigned int)(blk * 34), q_voff = d_voff + 2u + (unsigned int)(h16 * 16);
    u4_a2 q0 = W_LOAD((const u4_a2*)(wp0 + q_voff)); unsigned short d0 = W_LOAD((const unsigned short*)(wp0 + d_voff));
    u4_a2 q1 = W_LOAD((const u4_a2*)(wp1 + q_voff)); unsigned short d1 = W_LOAD((const unsigned short*)(wp1 + d_voff));
    SCHED_BARRIER();
    int elem = blk * 32 + h16 * 16;
    float dw0 = (float)(__builtin_bit_cast(half, d0)), dw1 = (float)(__builtin_bit_cast(half, d1));
    #pragma nounroll
    for (int tb = 0; tb < {_t_pairs}; tb++) {{
      {x_ptr_t} xp0 = x + (tb * 2 + 0) * {eff_x_stride} + elem;
      {x_ptr_t} xp1 = x + (tb * 2 + 1) * {eff_x_stride} + elem;
      float s0 = 0.0f, s1 = 0.0f, a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{{_load_pair}
        s0 = fdot2_u32(0x3c003c00u, x00, fdot2_u32(0x3c003c00u, x01, s0));
        s1 = fdot2_u32(0x3c003c00u, x10, fdot2_u32(0x3c003c00u, x11, s1));
        unsigned int u0 = q0[i] ^ 0x80808080u;
        unsigned int p00 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u);
        unsigned int p01 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u);
        a00 = fdot2_u32(p00, x00, a00); a01 = fdot2_u32(p00, x10, a01);
        a00 = fdot2_u32(p01, x01, a00); a01 = fdot2_u32(p01, x11, a01);
        unsigned int u1 = q1[i] ^ 0x80808080u;
        unsigned int p10 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u);
        unsigned int p11 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u);
        a10 = fdot2_u32(p10, x00, a10); a11 = fdot2_u32(p10, x10, a11);
        a10 = fdot2_u32(p11, x01, a10); a11 = fdot2_u32(p11, x11, a11);
      }}
      float r0t0 = (a00 - 1152.0f * s0) * dw0, r0t1 = (a01 - 1152.0f * s1) * dw0;
      float r1t0 = (a10 - 1152.0f * s0) * dw1, r1t1 = (a11 - 1152.0f * s1) * dw1;
      wave32_sum4(r0t0, r0t1, r1t0, r1t1);
      if (lane == 0) {{ {_store_pair} }}
      SCHED_BARRIER();
    }}
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < 2) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float s = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < {_w}; ww++) s += smem[ww * {_sm_stride} + lane * {T} + t];
        out[t * {out_features} + row] = s;
      }}
    }}
  }}
}}
"""
      return _preamble(nt) + _pt8_body, (_n_wg, 1, 1), _lsize, _kname

    # Native T=4 W-in-regs Paired-T fast path (V=61<=64 -> 32/32 100% occ, 0 spills, vm0=0/2, dual=81/96!)
    if T == 4 and out_features >= 256 and _c272 in ("w16r2", "w8r2", "w4r2"):
      if _c272 == "w16r2" and n_lanes_row % 512 == 0:
        _w, _c = 16, n_lanes_row // 512
      elif _c272 == "w4r2":
        _w, _c = 4, n_lanes_row // 128
      else:
        _w, _c = 8, n_lanes_row // 256
      _r = 2
      _n_wg = (out_features + _r - 1) // _r
      _lsize = (32, _w, 1)
      _kname = f"rdna3_q80_pt_w{_w}_c{_c}_r2_o{out_features}_i{in_features}_{sfx}"
      _loop_hdr = f"#pragma nounroll\n  for (int ch = 0; ch < {_c}; ch++) {{" if _c > 1 else "  { int ch = 0;"
      _load_pair = (
        """
        half h00=xp0[i*4+0], h01=xp0[i*4+1], h02=xp0[i*4+2], h03=xp0[i*4+3];
        half h10=xp1[i*4+0], h11=xp1[i*4+1], h12=xp1[i*4+2], h13=xp1[i*4+3];
        h2_t x00 = pack_f2_h2((float)h00, (float)h01), x01 = pack_f2_h2((float)h02, (float)h03);
        h2_t x10 = pack_f2_h2((float)h10, (float)h11), x11 = pack_f2_h2((float)h12, (float)h13);"""
        if x_is_f16 else
        """
        float4 v0 = *((const float4*)(xp0 + i * 4));
        float4 v1 = *((const float4*)(xp1 + i * 4));
        h2_t x00 = pack_f2_h2(v0.x, v0.y), x01 = pack_f2_h2(v0.z, v0.w);
        h2_t x10 = pack_f2_h2(v1.x, v1.y), x11 = pack_f2_h2(v1.z, v1.w);"""
      )
      _store_pair = (
        "smem[smem_base + tb*2] = r0t0; smem[smem_base + tb*2+1] = r0t1; smem[smem_base + 4 + tb*2] = r1t0; smem[smem_base + 4 + tb*2+1] = r1t1;"
        if _c == 1 else
        "if (ch == 0) { smem[smem_base + tb*2] = r0t0; smem[smem_base + tb*2+1] = r0t1; smem[smem_base + 4 + tb*2] = r1t0; smem[smem_base + 4 + tb*2+1] = r1t1; } else { smem[smem_base + tb*2] += r0t0; smem[smem_base + tb*2+1] += r0t1; smem[smem_base + 4 + tb*2] += r1t0; smem[smem_base + 4 + tb*2+1] += r1t1; }"
      )
      _pt_body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {32 * _w}))) __attribute__((amdgpu_waves_per_eu(16, 16))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[{_w} * 8];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int row_base = gidx0 * 2;
  int smem_base = w_id * 8;
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  int r1 = (row_base + 1) < {out_features} ? (row_base + 1) : ({out_features} - 1);
  const unsigned char* wp0 = W + (size_t)r0 * {row_bytes}u;
  const unsigned char* wp1 = W + (size_t)r1 * {row_bytes}u;
  {_loop_hdr}
    int lin_lane = (ch * {_w} + w_id) * 32 + lane;
    int blk = lin_lane >> 1;
    int h16 = lin_lane & 1;
    unsigned int d_voff = (unsigned int)(blk * 34);
    unsigned int q_voff = d_voff + 2u + (unsigned int)(h16 * 16);
    u4_a2 q0 = W_LOAD((const u4_a2*)(wp0 + q_voff));
    unsigned short d0 = W_LOAD((const unsigned short*)(wp0 + d_voff));
    u4_a2 q1 = W_LOAD((const u4_a2*)(wp1 + q_voff));
    unsigned short d1 = W_LOAD((const unsigned short*)(wp1 + d_voff));
    SCHED_BARRIER();
    int elem = blk * 32 + h16 * 16;
    #pragma unroll
    for (int tb = 0; tb < 2; tb++) {{
      {x_ptr_t} xp0 = x + (tb * 2 + 0) * {eff_x_stride} + elem;
      {x_ptr_t} xp1 = x + (tb * 2 + 1) * {eff_x_stride} + elem;
      float s0 = 0.0f, s1 = 0.0f;
      float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{{_load_pair}
        s0 = fdot2_u32(0x3c003c00u, x00, fdot2_u32(0x3c003c00u, x01, s0));
        s1 = fdot2_u32(0x3c003c00u, x10, fdot2_u32(0x3c003c00u, x11, s1));
        unsigned int u0 = q0[i] ^ 0x80808080u;
        unsigned int p00 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u);
        unsigned int p01 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u);
        a00 = fdot2_u32(p00, x00, a00); a01 = fdot2_u32(p00, x10, a01);
        a00 = fdot2_u32(p01, x01, a00); a01 = fdot2_u32(p01, x11, a01);
        unsigned int u1 = q1[i] ^ 0x80808080u;
        unsigned int p10 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u);
        unsigned int p11 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u);
        a10 = fdot2_u32(p10, x00, a10); a11 = fdot2_u32(p10, x10, a11);
        a10 = fdot2_u32(p11, x01, a10); a11 = fdot2_u32(p11, x11, a11);
      }}
      float dw0 = (float)(__builtin_bit_cast(half, d0));
      float dw1 = (float)(__builtin_bit_cast(half, d1));
      float r0t0 = wave32_sum((a00 - 1152.0f * s0) * dw0);
      float r0t1 = wave32_sum((a01 - 1152.0f * s1) * dw0);
      float r1t0 = wave32_sum((a10 - 1152.0f * s0) * dw1);
      float r1t1 = wave32_sum((a11 - 1152.0f * s1) * dw1);
      if (lane == 0) {{ {_store_pair} }}
      SCHED_BARRIER();
    }}
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < 2) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      float4 s = {{0.0f, 0.0f, 0.0f, 0.0f}};
      #pragma unroll
      for (int ww = 0; ww < {_w}; ww++) {{
        float4 v = *((const float4*)(&smem[ww * 8 + lane * 4]));
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
      }}
      out[0 * {out_features} + row] = s.x; out[1 * {out_features} + row] = s.y;
      out[2 * {out_features} + row] = s.z; out[3 * {out_features} + row] = s.w;
    }}
  }}
}}
"""
      return _preamble(nt) + _pt_body, (_n_wg, 1, 1), _lsize, _kname
    if T == 4 and out_features >= 256 and not cfg_override and _c272 == "w8r4":
      # v9 Live-verified AMD:0 T=4 winner: xr_w8c2_r2 (WG=136, 1.228ms vs 2.311ms, 1.88x, -1.083ms!)
      waves_per_row, n_chunks, groups_per_wg, rows_per_group = 8, n_lanes_row // 256, 1, 4
    elif _c272 == "w4r2" and out_features >= 256:
      waves_per_row, n_chunks, groups_per_wg, rows_per_group = 4, n_lanes_row // 128, 1, 2
    elif _c272 == "w8r4" and out_features >= 256:
      waves_per_row, n_chunks, groups_per_wg, rows_per_group = 8, n_lanes_row // 256, 1, 4
    else:
      waves_per_row, n_chunks, groups_per_wg = 8, n_lanes_row // 256, 1
      rows_per_group = 2 if out_features >= 256 else 1

  rows_per_wg = groups_per_wg * rows_per_group
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, groups_per_wg)
  total_threads = 32 * waves_per_row * groups_per_wg
  _use_t8_v4 = (T == 8 and n_lanes_row == 256 and out_features >= 2048 and n_chunks == 1 and groups_per_wg == 1 and rows_per_group >= 16)
  kname = f"rdna3_q80_f16_w{waves_per_row}_c{n_chunks}_r{rows_per_group}_g{groups_per_wg}{'_v4' if _use_t8_v4 else ''}_o{out_features}_i{in_features}_{sfx}"
  direct_out = (waves_per_row == 1 and n_chunks == 1)
  acc_op = "=" if n_chunks == 1 else "+="
  smem_decl = "" if direct_out else f"SHARED_MEM float smem[{groups_per_wg} * {waves_per_row} * {rows_per_group} * {T}];"
  smem_base_decl = "" if direct_out else f"int smem_base = (grp * {waves_per_row} + w_id) * ({rows_per_group} * {T});"
  init_smem = "" if n_chunks == 1 else f"""
  if (lane == 0) {{
    #pragma unroll
    for (int r = 0; r < {rows_per_group}; r++) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) smem[smem_base + r * {T} + t] = 0.0f;
    }}
  }}"""
  def _q8_emit(row_expr: str) -> str:
    if _use_t8_v4:
      return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      wave32_sum4(acc[4], acc[5], acc[6], acc[7]);
      if (lane == 0) {{
        *((float4*)(&smem[smem_base + ({row_expr}) * 8 + 0])) = (float4){{acc[0], acc[1], acc[2], acc[3]}};
        *((float4*)(&smem[smem_base + ({row_expr}) * 8 + 4])) = (float4){{acc[4], acc[5], acc[6], acc[7]}};
      }}"""
    if T == 4:
      if direct_out:
        return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      if (lane == 0 && (row_base + {row_expr}) < {out_features}) {{
        int _rr = row_base + {row_expr};
        out[0 * {out_features} + _rr] = acc[0]; out[1 * {out_features} + _rr] = acc[1];
        out[2 * {out_features} + _rr] = acc[2]; out[3 * {out_features} + _rr] = acc[3];
      }}"""
      if n_chunks == 1:
        return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      if (lane == 0) *((float4*)(&smem[smem_base + ({row_expr}) * 4])) = (float4){{acc[0], acc[1], acc[2], acc[3]}};"""
      return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      if (lane == 0) {{
        float4 _pv = *((float4*)(&smem[smem_base + ({row_expr}) * 4]));
        *((float4*)(&smem[smem_base + ({row_expr}) * 4])) = (float4){{_pv.x + acc[0], _pv.y + acc[1], _pv.z + acc[2], _pv.w + acc[3]}};
      }}"""
    if direct_out:
      return f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0 && (row_base + {row_expr}) < {out_features}) out[t * {out_features} + (row_base + {row_expr})] = sv;
      }}"""
    if T == 6 and n_chunks == 1:
      return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      wave32_sum2(acc[4], acc[5]);
      if (lane == 0) {{
        *((float2*)(&smem[smem_base + ({row_expr}) * 6 + 0])) = (float2){{acc[0], acc[1]}};
        *((float2*)(&smem[smem_base + ({row_expr}) * 6 + 2])) = (float2){{acc[2], acc[3]}};
        *((float2*)(&smem[smem_base + ({row_expr}) * 6 + 4])) = (float2){{acc[4], acc[5]}};
      }}"""
    return f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0) smem[smem_base + ({row_expr}) * {T} + t] {acc_op} sv;
      }}"""
  emit_r = _q8_emit("r")
  emit_last = _q8_emit(str(rows_per_group - 1))
  epilogue = "" if direct_out else (
    f"""WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_group}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      float4 s0 = {{0.0f, 0.0f, 0.0f, 0.0f}}, s1 = {{0.0f, 0.0f, 0.0f, 0.0f}};
      #pragma unroll
      for (int w = 0; w < {waves_per_row}; w++) {{
        float4 v0 = *((const float4*)(&smem[(grp * {waves_per_row} + w) * ({rows_per_group} * 8) + lane * 8 + 0]));
        float4 v1 = *((const float4*)(&smem[(grp * {waves_per_row} + w) * ({rows_per_group} * 8) + lane * 8 + 4]));
        s0.x += v0.x; s0.y += v0.y; s0.z += v0.z; s0.w += v0.w;
        s1.x += v1.x; s1.y += v1.y; s1.z += v1.z; s1.w += v1.w;
      }}
      out[0 * {out_features} + row] = s0.x; out[1 * {out_features} + row] = s0.y;
      out[2 * {out_features} + row] = s0.z; out[3 * {out_features} + row] = s0.w;
      out[4 * {out_features} + row] = s1.x; out[5 * {out_features} + row] = s1.y;
      out[6 * {out_features} + row] = s1.z; out[7 * {out_features} + row] = s1.w;
    }}
  }}"""
    if _use_t8_v4 else
    f"""WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_group}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      float4 s = {{0.0f, 0.0f, 0.0f, 0.0f}};
      #pragma unroll
      for (int w = 0; w < {waves_per_row}; w++) {{
        float4 v = *((const float4*)(&smem[(grp * {waves_per_row} + w) * ({rows_per_group} * 4) + lane * 4]));
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
      }}
      out[0 * {out_features} + row] = s.x; out[1 * {out_features} + row] = s.y;
      out[2 * {out_features} + row] = s.z; out[3 * {out_features} + row] = s.w;
    }}
  }}"""
    if T == 4 else
    f"""WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_group}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[(grp * {waves_per_row} + w) * ({rows_per_group} * {T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}"""
  )
  body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))) {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  {smem_decl}
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int grp   = WAVE_UNIFORM((int)__ockl_get_local_id(2));

  int row_base = (gidx0 * {groups_per_wg} + grp) * {rows_per_group};
  {smem_base_decl}
  {init_smem}

  #pragma nounroll
  for (int ch = 0; ch < {n_chunks}; ch++) {{
    int lg  = ch * {32 * waves_per_row} + w_id * 32 + lane;
    int blk = lg >> 1;
    int h16 = lg & 1;
    int elem = blk * 32 + h16 * 16;
    {"unsigned int d_voff = (unsigned int)(blk * 34); unsigned int q_voff = d_voff + 2u + (unsigned int)(h16 * 16); int r0 = row_base < " + str(out_features) + " ? row_base : (" + str(out_features) + " - 1); Q8Half16 cur = q8h16_load(W + (size_t)r0 * " + str(row_bytes) + "u, q_voff, d_voff); SCHED_BARRIER();" if ((T >= 4 and n_chunks > 1 and rows_per_group > 2) or _use_t8_v4) else ""}

    h2_t xh[{T}][8];
    float xsum[{T}];
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp = x + t * {in_features} + elem;
      float s = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        {load_x16}
        s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
      }}
      xsum[t] = s;
      SCHED_BARRIER();
    }}

    {"" if ((T >= 4 and n_chunks > 1 and rows_per_group > 2) or _use_t8_v4) else "unsigned int d_voff = (unsigned int)(blk * 34); unsigned int q_voff = d_voff + 2u + (unsigned int)(h16 * 16); int r0 = row_base < " + str(out_features) + " ? row_base : (" + str(out_features) + " - 1); Q8Half16 cur = q8h16_load(W + (size_t)r0 * " + str(row_bytes) + "u, q_voff, d_voff);"}
    #pragma nounroll
    for (int r = 0; r < {rows_per_group} - 1; r++) {{
      int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      Q8Half16 nxt = q8h16_load(W + (size_t)rn * {row_bytes}u, q_voff, d_voff);
      float acc[{T}];
      q8h16_computeT(cur, xh, xsum, acc);
      {emit_r}
      cur = nxt;
    }}
    {{
      float acc[{T}];
      q8h16_computeT(cur, xh, xsum, acc);
      {emit_last}
    }}
    {"SCHED_BARRIER();" if n_chunks > 1 else ""}
  }}

  {epilogue}
}}
"""
  return _preamble(nt) + body, (n_wg, 1, 1), lsize, kname


# =============================================================================
# 2. Q6_K v3 (qtype=14) Native T=1..4 Kernel (4-wave-per-row, 16 lanes/superblock)
#    rows_per_wg=16 for out_features>=8192 (12288x2048 -> 768 WGs, 248320x2048 -> 15520 WGs!)
# =============================================================================
@functools.cache
def _gen_q6k_t3(out_features: int, in_features: int = 2048, x_is_f16: bool = False, T: int = 3, nt: bool = False, cfg_override: str = ''):
  assert in_features % 256 == 0 and 1 <= T <= 8
  n_sb = in_features // 256
  # Live-verified silicon winner for Q6_K (o12288 & o248320) at T=6, 8: q6k_bcf_r16
  # Transposed bank-conflict-free xsum_lds[2*T][128] + chunked 4-tok hi + wave32_sum4/2 + float4/2 smem!
  # - T=6: -0.189 ms/rnd (rel=2.5e-8, V=92, 0/0 spill) | T=8: -0.943 ms/rnd (rel=4.5e-8, V=116, 0/0 spill)
  if T in (6, 8) and n_sb == 8 and out_features >= 8192:
    _r = 16
    _n_wg = (out_features + _r - 1) // _r
    _lsize = (32, 4, 1)
    _row_bytes = n_sb * 210
    _sfx = f"t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}"
    _kname = f"rdna3_q6k_bcf_r{_r}_o{out_features}_i{in_features}_{_sfx}"
    _x_ptr_t = "const half*" if x_is_f16 else "const float*"
    _load_lh = (
      """
      half hl0=xp_lo[i*4+0], hl1=xp_lo[i*4+1], hl2=xp_lo[i*4+2], hl3=xp_lo[i*4+3];
      half hh0=xp_hi[i*4+0], hh1=xp_hi[i*4+1], hh2=xp_hi[i*4+2], hh3=xp_hi[i*4+3];
      x_lo[t][2*i] = pack_f2_h2((float)hl0, (float)hl1); x_lo[t][2*i+1] = pack_f2_h2((float)hl2, (float)hl3);
      x_hi[t][2*i] = pack_f2_h2((float)hh0, (float)hh1); x_hi[t][2*i+1] = pack_f2_h2((float)hh2, (float)hh3);"""
      if x_is_f16 else
      """
      float4 vl = *((const float4*)(xp_lo + i*4)), vh = *((const float4*)(xp_hi + i*4));
      x_lo[t][2*i] = pack_f2_h2(vl.x, vl.y); x_lo[t][2*i+1] = pack_f2_h2(vl.z, vl.w);
      x_hi[t][2*i] = pack_f2_h2(vh.x, vh.y); x_hi[t][2*i+1] = pack_f2_h2(vh.z, vh.w);"""
    )
    _lo_dots = " ".join(f"acc[{t}] = fdot2_u32(p0, x_lo[{t}][2*i], acc[{t}]);" for t in range(T)) + " " + " ".join(f"acc[{t}] = fdot2_u32(p1, x_lo[{t}][2*i+1], acc[{t}]);" for t in range(T))
    _lo_scale = "\n    ".join(f"acc[{t}] = (acc[{t}] - 1056.0f * xsum_lds[{t}][tid128]) * s_lo;" for t in range(T))
    _hi_chunks = []
    for _c0 in range(0, T, 4):
      _c1 = min(T, _c0 + 4); _cn = _c1 - _c0
      _hd = " ".join(f"ah[{k}] = fdot2_u32(p0, x_hi[{_c0+k}][2*i], ah[{k}]);" for k in range(_cn)) + " " + " ".join(f"ah[{k}] = fdot2_u32(p1, x_hi[{_c0+k}][2*i+1], ah[{k}]);" for k in range(_cn))
      _hs = "\n      ".join(f"acc[{_c0+k}] += (ah[{k}] - 1056.0f * xsum_lds[{T + _c0 + k}][tid128]) * s_hi;" for k in range(_cn))
      _hi_chunks.append(f"""    {{
      float ah[{_cn}];
      #pragma unroll
      for (int k = 0; k < {_cn}; k++) ah[k] = 0.0f;
      #pragma unroll
      for (int i = 0; i < 2; i++) {{
        unsigned int q_hi = ((cur.ql[i] >> 4) & 0x0F0F0F0Fu) | (((cur.qh[i] >> qh_sh_hi) & 0x03030303u) << 4);
        unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u);
        unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u);
        {_hd}
      }}
      {_hs}
    }}""")
    _hi_body = "\n".join(_hi_chunks)
    if T == 8:
      _emit = """
    wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
    wave32_sum4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
      *((float4*)(&smem[smem_base + rr * 8 + 0])) = (float4){acc[0], acc[1], acc[2], acc[3]};
      *((float4*)(&smem[smem_base + rr * 8 + 4])) = (float4){acc[4], acc[5], acc[6], acc[7]};
    }"""
      _epi = f"""
      float4 s0 = {{0,0,0,0}}, s1 = {{0,0,0,0}};
      #pragma unroll
      for (int ww = 0; ww < 4; ww++) {{
        float4 v0 = *((const float4*)(&smem[ww * ({_r} * 8) + lane * 8 + 0]));
        float4 v1 = *((const float4*)(&smem[ww * ({_r} * 8) + lane * 8 + 4]));
        s0.x += v0.x; s0.y += v0.y; s0.z += v0.z; s0.w += v0.w;
        s1.x += v1.x; s1.y += v1.y; s1.z += v1.z; s1.w += v1.w;
      }}
      out[0*{out_features}+row]=s0.x; out[1*{out_features}+row]=s0.y; out[2*{out_features}+row]=s0.z; out[3*{out_features}+row]=s0.w;
      out[4*{out_features}+row]=s1.x; out[5*{out_features}+row]=s1.y; out[6*{out_features}+row]=s1.z; out[7*{out_features}+row]=s1.w;"""
    else:
      _emit = """
    wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
    wave32_sum2(acc[4], acc[5]);
    if (lane == 0) {
      *((float2*)(&smem[smem_base + rr * 6 + 0])) = (float2){acc[0], acc[1]};
      *((float2*)(&smem[smem_base + rr * 6 + 2])) = (float2){acc[2], acc[3]};
      *((float2*)(&smem[smem_base + rr * 6 + 4])) = (float2){acc[4], acc[5]};
    }"""
      _epi = f"""
      float2 s0 = {{0,0}}, s1 = {{0,0}}, s2 = {{0,0}};
      #pragma unroll
      for (int ww = 0; ww < 4; ww++) {{
        float2 v0 = *((const float2*)(&smem[ww * ({_r} * 6) + lane * 6 + 0]));
        float2 v1 = *((const float2*)(&smem[ww * ({_r} * 6) + lane * 6 + 2]));
        float2 v2 = *((const float2*)(&smem[ww * ({_r} * 6) + lane * 6 + 4]));
        s0.x+=v0.x; s0.y+=v0.y; s1.x+=v1.x; s1.y+=v1.y; s2.x+=v2.x; s2.y+=v2.y;
      }}
      out[0*{out_features}+row]=s0.x; out[1*{out_features}+row]=s0.y; out[2*{out_features}+row]=s1.x;
      out[3*{out_features}+row]=s1.y; out[4*{out_features}+row]=s2.x; out[5*{out_features}+row]=s2.y;"""
    _q6_bcf = f"""
struct Q6kLoaded16 {{ u2_a2 ql; u2_a2 qh; signed char sc_lo; signed char sc_hi; unsigned short d_bits; }};
static inline DEVICE_FN Q6kLoaded16 q6k16_load(
    const unsigned char* row_ptr, unsigned int ql_voff, unsigned int qh_voff, unsigned int sc_voff, unsigned int d_voff) {{
  Q6kLoaded16 r;
  r.ql     = W_LOAD((const u2_a2*)(row_ptr + ql_voff));
  r.qh     = W_LOAD((const u2_a2*)(row_ptr + qh_voff));
  r.sc_lo  = W_LOAD((const signed char*)(row_ptr + sc_voff));
  r.sc_hi  = W_LOAD((const signed char*)(row_ptr + sc_voff + 4u));
  r.d_bits = W_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {_x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[4 * {_r} * {T}];
  SHARED_MEM float xsum_lds[{2 * T}][128];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid128 = w_id * 32 + lane;
  int t16 = lane & 15, sb_in_w = lane >> 4, half_id = t16 >> 3, sub = (t16 >> 1) & 3, half8 = t16 & 1;
  int qh_sh_lo = (sub >> 1) * 2, qh_sh_hi = qh_sh_lo + 4;
  int row_base = gidx0 * {_r}, smem_base = w_id * ({_r} * {T}), blk = w_id * 2 + sb_in_w;
  unsigned int blk_off = (unsigned int)(blk * 210);
  unsigned int ql_voff = blk_off + (unsigned int)(half_id * 64 + sub * 16 + half8 * 8);
  unsigned int qh_voff = blk_off + (unsigned int)(128 + half_id * 32 + (sub & 1) * 16 + half8 * 8);
  unsigned int sc_voff = blk_off + (unsigned int)(192 + half_id * 8 + sub);
  unsigned int d_voff  = blk_off + 208u;
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  Q6kLoaded16 cur = q6k16_load(W + (size_t)r0 * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
  SCHED_BARRIER();
  int elem_lo = blk * 256 + half_id * 128 + sub * 16 + half8 * 8, elem_hi = elem_lo + 64;
  h2_t x_lo[{T}][4], x_hi[{T}][4];
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    {_x_ptr_t} xp_lo = x + t * {in_features} + elem_lo;
    {_x_ptr_t} xp_hi = x + t * {in_features} + elem_hi;
    #pragma unroll
    for (int i = 0; i < 2; i++) {{{_load_lh}
    }}
    float slo = 0.0f, shi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; i++) {{
      slo = fdot2_u32(0x3c003c00u, x_lo[t][2*i], fdot2_u32(0x3c003c00u, x_lo[t][2*i+1], slo));
      shi = fdot2_u32(0x3c003c00u, x_hi[t][2*i], fdot2_u32(0x3c003c00u, x_hi[t][2*i+1], shi));
    }}
    xsum_lds[t][tid128] = slo; xsum_lds[{T} + t][tid128] = shi;
    SCHED_BARRIER();
  }}
  #pragma nounroll
  for (int rr = 0; rr < {_r}; rr++) {{
    Q6kLoaded16 nxt;
    if (rr < {_r} - 1) {{
      int rn = (row_base + rr + 1) < {out_features} ? (row_base + rr + 1) : ({out_features} - 1);
      nxt = q6k16_load(W + (size_t)rn * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
    }}
    float d = (float)(__builtin_bit_cast(half, cur.d_bits));
    float s_lo = (float)cur.sc_lo * d;
    float acc[{T}];
    #pragma unroll
    for (int t = 0; t < {T}; t++) acc[t] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; i++) {{
      unsigned int q_lo = (cur.ql[i] & 0x0F0F0F0Fu) | (((cur.qh[i] >> qh_sh_lo) & 0x03030303u) << 4);
      unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05010500u);
      unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05030502u);
      {_lo_dots}
    }}
    {_lo_scale}
    float s_hi = (float)cur.sc_hi * d;
{_hi_body}
{_emit}
    cur = nxt;
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < {_r}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{ {_epi} }}
  }}
}}
"""
    return _preamble(nt) + _q6_bcf, (_n_wg, 1, 1), _lsize, _kname

  # Native T in (5, 7) bit-exact fp32 LDS-xsum + sequential lo-then-hi + W-cur-first fast path
  if T > 4 and n_sb == 8 and out_features >= 8192:
    _r = 16
    _n_wg = (out_features + _r - 1) // _r
    _lsize = (32, 4, 1)
    _row_bytes = n_sb * 210
    _sfx = f"t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}"
    _kname = f"rdna3_q6k_lds_r{_r}_o{out_features}_i{in_features}_{_sfx}"
    _x_ptr_t = "const half*" if x_is_f16 else "const float*"
    _load_lh = (
      """
      half hl0=xp_lo[i*4+0], hl1=xp_lo[i*4+1], hl2=xp_lo[i*4+2], hl3=xp_lo[i*4+3];
      half hh0=xp_hi[i*4+0], hh1=xp_hi[i*4+1], hh2=xp_hi[i*4+2], hh3=xp_hi[i*4+3];
      x_lo[t][2*i] = pack_f2_h2((float)hl0, (float)hl1); x_lo[t][2*i+1] = pack_f2_h2((float)hl2, (float)hl3);
      x_hi[t][2*i] = pack_f2_h2((float)hh0, (float)hh1); x_hi[t][2*i+1] = pack_f2_h2((float)hh2, (float)hh3);"""
      if x_is_f16 else
      """
      float4 vl = *((const float4*)(xp_lo + i*4));
      float4 vh = *((const float4*)(xp_hi + i*4));
      x_lo[t][2*i] = pack_f2_h2(vl.x, vl.y); x_lo[t][2*i+1] = pack_f2_h2(vl.z, vl.w);
      x_hi[t][2*i] = pack_f2_h2(vh.x, vh.y); x_hi[t][2*i+1] = pack_f2_h2(vh.z, vh.w);"""
    )
    _lo_dots = " ".join(f"alo[{t}] = fdot2_u32(p0, x_lo[{t}][2*i], alo[{t}]);" for t in range(T)) + " " + " ".join(f"alo[{t}] = fdot2_u32(p1, x_lo[{t}][2*i+1], alo[{t}]);" for t in range(T))
    _hi_dots = " ".join(f"ahi[{t}] = fdot2_u32(p0, x_hi[{t}][2*i], ahi[{t}]);" for t in range(T)) + " " + " ".join(f"ahi[{t}] = fdot2_u32(p1, x_hi[{t}][2*i+1], ahi[{t}]);" for t in range(T))
    _q6_t56 = f"""
struct Q6kLoaded16 {{ u2_a2 ql; u2_a2 qh; signed char sc_lo; signed char sc_hi; unsigned short d_bits; }};
static inline DEVICE_FN Q6kLoaded16 q6k16_load(
    const unsigned char* row_ptr, unsigned int ql_voff, unsigned int qh_voff, unsigned int sc_voff, unsigned int d_voff) {{
  Q6kLoaded16 r;
  r.ql     = W_LOAD((const u2_a2*)(row_ptr + ql_voff));
  r.qh     = W_LOAD((const u2_a2*)(row_ptr + qh_voff));
  r.sc_lo  = W_LOAD((const signed char*)(row_ptr + sc_voff));
  r.sc_hi  = W_LOAD((const signed char*)(row_ptr + sc_voff + 4u));
  r.d_bits = W_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}
static inline DEVICE_FN void q6k16_computeT_lds(
    const Q6kLoaded16& r, int qh_sh_lo, int qh_sh_hi,
    const h2_t x_lo[{T}][4], const h2_t x_hi[{T}][4], const float* xsum_p, float acc[{T}]) {{
  float d = (float)(__builtin_bit_cast(half, r.d_bits));
  float s_lo = (float)r.sc_lo * d;
  float alo[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; t++) alo[t] = 0.0f;
  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    unsigned int q_lo = (r.ql[i] & 0x0F0F0F0Fu) | (((r.qh[i] >> qh_sh_lo) & 0x03030303u) << 4);
    unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05010500u);
    unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05030502u);
    {_lo_dots}
  }}
  #pragma unroll
  for (int t = 0; t < {T}; t++) acc[t] = (alo[t] - 1056.0f * xsum_p[t]) * s_lo;
  float s_hi = (float)r.sc_hi * d;
  float ahi[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; t++) ahi[t] = 0.0f;
  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    unsigned int q_hi = ((r.ql[i] >> 4) & 0x0F0F0F0Fu) | (((r.qh[i] >> qh_sh_hi) & 0x03030303u) << 4);
    unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u);
    unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u);
    {_hi_dots}
  }}
  #pragma unroll
  for (int t = 0; t < {T}; t++) acc[t] += (ahi[t] - 1056.0f * xsum_p[{T} + t]) * s_hi;
}}
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {_x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[4 * {_r} * {T}];
  SHARED_MEM float xsum_lds[128 * {2 * T}];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid_lds = (w_id * 32 + lane) * {2 * T};
  int t16 = lane & 15;
  int sb_in_w = lane >> 4;
  int half_id = t16 >> 3;
  int sub = (t16 >> 1) & 3;
  int half8 = t16 & 1;
  int qh_sh_lo = (sub >> 1) * 2;
  int qh_sh_hi = qh_sh_lo + 4;
  int row_base = gidx0 * {_r};
  int smem_base = w_id * ({_r} * {T});
  int blk = w_id * 2 + sb_in_w;
  unsigned int blk_off = (unsigned int)(blk * 210);
  unsigned int ql_voff = blk_off + (unsigned int)(half_id * 64 + sub * 16 + half8 * 8);
  unsigned int qh_voff = blk_off + (unsigned int)(128 + half_id * 32 + (sub & 1) * 16 + half8 * 8);
  unsigned int sc_voff = blk_off + (unsigned int)(192 + half_id * 8 + sub);
  unsigned int d_voff  = blk_off + 208u;
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  Q6kLoaded16 cur = q6k16_load(W + (size_t)r0 * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
  SCHED_BARRIER();
  int elem_lo = blk * 256 + half_id * 128 + sub * 16 + half8 * 8;
  int elem_hi = elem_lo + 64;
  h2_t x_lo[{T}][4], x_hi[{T}][4];
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    {_x_ptr_t} xp_lo = x + t * {in_features} + elem_lo;
    {_x_ptr_t} xp_hi = x + t * {in_features} + elem_hi;
    float slo = 0.0f, shi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; i++) {{{_load_lh}
      slo = fdot2_u32(0x3c003c00u, x_lo[t][2*i], fdot2_u32(0x3c003c00u, x_lo[t][2*i+1], slo));
      shi = fdot2_u32(0x3c003c00u, x_hi[t][2*i], fdot2_u32(0x3c003c00u, x_hi[t][2*i+1], shi));
    }}
    xsum_lds[tid_lds + t] = slo; xsum_lds[tid_lds + {T} + t] = shi;
    SCHED_BARRIER();
  }}
  #pragma nounroll
  for (int rr = 0; rr < {_r} - 1; rr++) {{
    int rn = (row_base + rr + 1) < {out_features} ? (row_base + rr + 1) : ({out_features} - 1);
    Q6kLoaded16 nxt = q6k16_load(W + (size_t)rn * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
    float acc[{T}];
    q6k16_computeT_lds(cur, qh_sh_lo, qh_sh_hi, x_lo, x_hi, xsum_lds + tid_lds, acc);
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      float sv = wave32_sum(acc[t]);
      if (lane == 0) smem[smem_base + rr * {T} + t] = sv;
    }}
    cur = nxt;
  }}
  {{
    float acc[{T}];
    q6k16_computeT_lds(cur, qh_sh_lo, qh_sh_hi, x_lo, x_hi, xsum_lds + tid_lds, acc);
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      float sv = wave32_sum(acc[t]);
      if (lane == 0) smem[smem_base + ({_r} - 1) * {T} + t] = sv;
    }}
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < {_r}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < 4; ww++) sum += smem[ww * ({_r} * {T}) + lane * {T} + t];
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
    return _preamble(nt) + _q6_t56, (_n_wg, 1, 1), _lsize, _kname
  # v9 Live-verified AMD:0 T=4 Q6_K winner: bcf_r8 (12288 nt=True -0.046ms, 248320 lm_head nt=False -0.051ms -> -0.098ms total!)
  _cq6_t4 = cfg_override or (RDNA3_DENSE_Q6K_CFG if T == 4 else "orig_s0")
  if T == 4 and n_sb == 8 and out_features >= 8192 and _cq6_t4 == "bcf_r8":
    _r = 8
    _nt_eff = False if (out_features >= 100000 and not cfg_override) else nt
    _n_wg = (out_features + _r - 1) // _r
    _lsize = (32, 4, 1)
    _row_bytes = n_sb * 210
    _sfx = f"t4_{'h' if x_is_f16 else 'f'}{'_nt' if _nt_eff else ''}"
    _kname = f"rdna3_q6k_bcf_r{_r}_o{out_features}_i{in_features}_{_sfx}"
    _x_ptr_t = "const half*" if x_is_f16 else "const float*"
    _load_lh = (
      """
      half hl0=xp_lo[i*4+0], hl1=xp_lo[i*4+1], hl2=xp_lo[i*4+2], hl3=xp_lo[i*4+3];
      half hh0=xp_hi[i*4+0], hh1=xp_hi[i*4+1], hh2=xp_hi[i*4+2], hh3=xp_hi[i*4+3];
      x_lo[t][2*i] = pack_f2_h2((float)hl0, (float)hl1); x_lo[t][2*i+1] = pack_f2_h2((float)hl2, (float)hl3);
      x_hi[t][2*i] = pack_f2_h2((float)hh0, (float)hh1); x_hi[t][2*i+1] = pack_f2_h2((float)hh2, (float)hh3);"""
      if x_is_f16 else
      """
      float4 vl = *((const float4*)(xp_lo + i*4));
      float4 vh = *((const float4*)(xp_hi + i*4));
      x_lo[t][2*i] = pack_f2_h2(vl.x, vl.y); x_lo[t][2*i+1] = pack_f2_h2(vl.z, vl.w);
      x_hi[t][2*i] = pack_f2_h2(vh.x, vh.y); x_hi[t][2*i+1] = pack_f2_h2(vh.z, vh.w);"""
    )
    _q6_t4_r8 = f"""
struct Q6kLoaded16 {{ u2_a2 ql; u2_a2 qh; signed char sc_lo; signed char sc_hi; unsigned short d_bits; }};
static inline DEVICE_FN Q6kLoaded16 q6k16_load(
    const unsigned char* row_ptr, unsigned int ql_voff, unsigned int qh_voff, unsigned int sc_voff, unsigned int d_voff) {{
  Q6kLoaded16 r;
  r.ql     = W_LOAD((const u2_a2*)(row_ptr + ql_voff));
  r.qh     = W_LOAD((const u2_a2*)(row_ptr + qh_voff));
  r.sc_lo  = W_LOAD((const signed char*)(row_ptr + sc_voff));
  r.sc_hi  = W_LOAD((const signed char*)(row_ptr + sc_voff + 4u));
  r.d_bits = W_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) __attribute__((amdgpu_waves_per_eu(16, 16))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {_x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[4 * {_r} * 4];
  SHARED_MEM float xsum_lds[8][128];
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), w_id = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid128 = w_id * 32 + lane;
  int t16 = lane & 15, sb_in_w = lane >> 4, half_id = t16 >> 3, sub = (t16 >> 1) & 3, half8 = t16 & 1;
  int qh_sh_lo = (sub >> 1) * 2;
  int row_base = gidx0 * {_r}, smem_base = w_id * ({_r} * 4);
  int blk = w_id * 2 + sb_in_w;
  unsigned int blk_off = (unsigned int)(blk * 210);
  unsigned int ql_voff = blk_off + (unsigned int)(half_id * 64 + sub * 16 + half8 * 8);
  unsigned int qh_voff = blk_off + (unsigned int)(128 + half_id * 32 + (sub & 1) * 16 + half8 * 8);
  unsigned int sc_voff = blk_off + (unsigned int)(192 + half_id * 8 + sub);
  unsigned int d_voff  = blk_off + 208u;
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  Q6kLoaded16 b0 = q6k16_load(W + (size_t)r0 * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
  SCHED_BARRIER();
  int elem_lo = blk * 256 + half_id * 128 + sub * 16 + half8 * 8, elem_hi = elem_lo + 64;
  h2_t x_lo[4][4], x_hi[4][4];
  #pragma unroll
  for (int t = 0; t < 4; t++) {{
    {_x_ptr_t} xp_lo = x + t * {in_features} + elem_lo;
    {_x_ptr_t} xp_hi = x + t * {in_features} + elem_hi;
    float slo = 0.0f, shi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; i++) {{{_load_lh}
      slo = fdot2_u32(0x3c003c00u, x_lo[t][2*i], fdot2_u32(0x3c003c00u, x_lo[t][2*i+1], slo));
      shi = fdot2_u32(0x3c003c00u, x_hi[t][2*i], fdot2_u32(0x3c003c00u, x_hi[t][2*i+1], shi));
    }}
    xsum_lds[t][tid128] = slo; xsum_lds[4 + t][tid128] = shi;
    SCHED_BARRIER();
  }}
  #define Q6K_T4_STEP(QR, R_IDX) do {{ \\
    float dv = (float)(__builtin_bit_cast(half, (QR).d_bits)); \\
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; \\
    _Pragma("unroll") \\
    for (int i = 0; i < 2; i++) {{ \\
      unsigned int q_lo = ((QR).ql[i] & 0x0F0F0F0Fu) | ((((QR).qh[i] >> qh_sh_lo) & 0x03030303u) << 4); \\
      unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05010500u); \\
      unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05030502u); \\
      acc0 = fdot2_u32(p0, x_lo[0][2*i], acc0); acc1 = fdot2_u32(p0, x_lo[1][2*i], acc1); \\
      acc2 = fdot2_u32(p0, x_lo[2][2*i], acc2); acc3 = fdot2_u32(p0, x_lo[3][2*i], acc3); \\
      acc0 = fdot2_u32(p1, x_lo[0][2*i+1], acc0); acc1 = fdot2_u32(p1, x_lo[1][2*i+1], acc1); \\
      acc2 = fdot2_u32(p1, x_lo[2][2*i+1], acc2); acc3 = fdot2_u32(p1, x_lo[3][2*i+1], acc3); \\
    }} \\
    {{ \\
      float s_lo = (float)(QR).sc_lo * dv; \\
      acc0 = (acc0 - 1056.0f * xsum_lds[0][tid128]) * s_lo; \\
      acc1 = (acc1 - 1056.0f * xsum_lds[1][tid128]) * s_lo; \\
      acc2 = (acc2 - 1056.0f * xsum_lds[2][tid128]) * s_lo; \\
      acc3 = (acc3 - 1056.0f * xsum_lds[3][tid128]) * s_lo; \\
    }} \\
    {{ \\
      float s_hi = (float)(QR).sc_hi * dv; \\
      float ah0 = 0.0f, ah1 = 0.0f; \\
      _Pragma("unroll") \\
      for (int i = 0; i < 2; i++) {{ \\
        unsigned int q_hi = (((QR).ql[i] >> 4) & 0x0F0F0F0Fu) | ((((QR).qh[i] >> (qh_sh_lo + 4)) & 0x03030303u) << 4); \\
        unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u); \\
        unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u); \\
        ah0 = fdot2_u32(p0, x_hi[0][2*i], ah0); ah1 = fdot2_u32(p0, x_hi[1][2*i], ah1); \\
        ah0 = fdot2_u32(p1, x_hi[0][2*i+1], ah0); ah1 = fdot2_u32(p1, x_hi[1][2*i+1], ah1); \\
      }} \\
      acc0 += (ah0 - 1056.0f * xsum_lds[4][tid128]) * s_hi; \\
      acc1 += (ah1 - 1056.0f * xsum_lds[5][tid128]) * s_hi; \\
      ah0 = 0.0f; ah1 = 0.0f; \\
      _Pragma("unroll") \\
      for (int i = 0; i < 2; i++) {{ \\
        unsigned int q_hi = (((QR).ql[i] >> 4) & 0x0F0F0F0Fu) | ((((QR).qh[i] >> (qh_sh_lo + 4)) & 0x03030303u) << 4); \\
        unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u); \\
        unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u); \\
        ah0 = fdot2_u32(p0, x_hi[2][2*i], ah0); ah1 = fdot2_u32(p0, x_hi[3][2*i], ah1); \\
        ah0 = fdot2_u32(p1, x_hi[2][2*i+1], ah0); ah1 = fdot2_u32(p1, x_hi[3][2*i+1], ah1); \\
      }} \\
      acc2 += (ah0 - 1056.0f * xsum_lds[6][tid128]) * s_hi; \\
      acc3 += (ah1 - 1056.0f * xsum_lds[7][tid128]) * s_hi; \\
    }} \\
    wave32_sum4(acc0, acc1, acc2, acc3); \\
    if (lane == 0) *((float4*)(&smem[smem_base + (R_IDX) * 4])) = (float4){{acc0, acc1, acc2, acc3}}; \\
  }} while (0)
  // Ping-pong 2-stage row prefetch (rr += 2): ZERO if(rr<7), ZERO cur=nxt copy, ZERO vmcnt(0) in hot loop!
  #pragma nounroll
  for (int rr = 0; rr < {_r - 2}; rr += 2) {{
    int rn1 = (row_base + rr + 1) < {out_features} ? (row_base + rr + 1) : ({out_features} - 1);
    Q6kLoaded16 b1 = q6k16_load(W + (size_t)rn1 * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
    SCHED_BARRIER();
    Q6K_T4_STEP(b0, rr);
    int rn2 = (row_base + rr + 2) < {out_features} ? (row_base + rr + 2) : ({out_features} - 1);
    b0 = q6k16_load(W + (size_t)rn2 * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
    SCHED_BARRIER();
    Q6K_T4_STEP(b1, rr + 1);
  }}
  {{
    int rn7 = (row_base + {_r - 1}) < {out_features} ? (row_base + {_r - 1}) : ({out_features} - 1);
    Q6kLoaded16 b1 = q6k16_load(W + (size_t)rn7 * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
    SCHED_BARRIER();
    Q6K_T4_STEP(b0, {_r - 2});
    Q6K_T4_STEP(b1, {_r - 1});
  }}
  #undef Q6K_T4_STEP
  WG_BARRIER();
  if (w_id == 0 && lane < {_r}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      float4 s0 = {{0,0,0,0}};
      #pragma unroll
      for (int ww = 0; ww < 4; ww++) {{
        float4 v0 = *((const float4*)(&smem[ww * ({_r} * 4) + lane * 4]));
        s0.x += v0.x; s0.y += v0.y; s0.z += v0.z; s0.w += v0.w;
      }}
      out[0*{out_features}+row]=s0.x; out[1*{out_features}+row]=s0.y; out[2*{out_features}+row]=s0.z; out[3*{out_features}+row]=s0.w;
    }}
  }}
}}
"""
    return _preamble(_nt_eff) + _q6_t4_r8, (_n_wg, 1, 1), _lsize, _kname

  # Native T=4 bit-exact fp32 V<=64 (32/32 100% occupancy, 0 spills, W-cur-first vm0_preW=0!) fast path for K=2048!
  _cq6 = cfg_override or (RDNA3_DENSE_Q6K_CFG if T == 4 else "orig_s0")
  if T == 4 and n_sb == 8 and out_features >= 8192 and _cq6 in ("ex64_r16", "ex64_r8", "lds64_r16"):
    _r = 8 if _cq6 == "ex64_r8" else 16
    _use_lds = (_cq6 == "lds64_r16")
    _n_wg = (out_features + _r - 1) // _r
    _lsize = (32, 4, 1)
    _row_bytes = n_sb * 210
    _sfx = f"t4_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}"
    _kname = f"rdna3_q6k_{_cq6}_o{out_features}_i{in_features}_{_sfx}"
    _x_ptr_t = "const half*" if x_is_f16 else "const float*"
    _load_lh = (
      """
      half hl0=xp_lo[i*4+0], hl1=xp_lo[i*4+1], hl2=xp_lo[i*4+2], hl3=xp_lo[i*4+3];
      half hh0=xp_hi[i*4+0], hh1=xp_hi[i*4+1], hh2=xp_hi[i*4+2], hh3=xp_hi[i*4+3];
      x_lo[t][2*i] = pack_f2_h2((float)hl0, (float)hl1); x_lo[t][2*i+1] = pack_f2_h2((float)hl2, (float)hl3);
      x_hi[t][2*i] = pack_f2_h2((float)hh0, (float)hh1); x_hi[t][2*i+1] = pack_f2_h2((float)hh2, (float)hh3);"""
      if x_is_f16 else
      """
      float4 vl = *((const float4*)(xp_lo + i*4));
      float4 vh = *((const float4*)(xp_hi + i*4));
      x_lo[t][2*i] = pack_f2_h2(vl.x, vl.y); x_lo[t][2*i+1] = pack_f2_h2(vl.z, vl.w);
      x_hi[t][2*i] = pack_f2_h2(vh.x, vh.y); x_hi[t][2*i+1] = pack_f2_h2(vh.z, vh.w);"""
    )
    _xsum_decl = "SHARED_MEM float xsum_lds[128 * 8]; int tid_lds = (w_id * 32 + lane) * 8;" if _use_lds else ""
    _xsum_init = "float slo = 0.0f, shi = 0.0f;" if _use_lds else ""
    _xsum_acc  = "slo = fdot2_u32(0x3c003c00u, x_lo[t][2*i], fdot2_u32(0x3c003c00u, x_lo[t][2*i+1], slo)); shi = fdot2_u32(0x3c003c00u, x_hi[t][2*i], fdot2_u32(0x3c003c00u, x_hi[t][2*i+1], shi));" if _use_lds else ""
    _xsum_st   = "xsum_lds[tid_lds + t] = slo; xsum_lds[tid_lds + 4 + t] = shi;" if _use_lds else ""
    _xsum_param = ", const float* xsum_p" if _use_lds else ""
    _xsum_arg   = ", xsum_lds + tid_lds" if _use_lds else ""
    _xsl_expr = "xsum_p[t]" if _use_lds else "fdot2_u32(0x3c003c00u, x_lo[t][0], fdot2_u32(0x3c003c00u, x_lo[t][1], fdot2_u32(0x3c003c00u, x_lo[t][2], fdot2_u32(0x3c003c00u, x_lo[t][3], 0.0f))))"
    _xsh_expr = "xsum_p[4 + t]" if _use_lds else "fdot2_u32(0x3c003c00u, x_hi[t][0], fdot2_u32(0x3c003c00u, x_hi[t][1], fdot2_u32(0x3c003c00u, x_hi[t][2], fdot2_u32(0x3c003c00u, x_hi[t][3], 0.0f))))"
    _q6_body = f"""
struct Q6kLoaded16 {{ u2_a2 ql; u2_a2 qh; signed char sc_lo; signed char sc_hi; unsigned short d_bits; }};
static inline DEVICE_FN Q6kLoaded16 q6k16_load(
    const unsigned char* row_ptr, unsigned int ql_voff, unsigned int qh_voff, unsigned int sc_voff, unsigned int d_voff) {{
  Q6kLoaded16 r;
  r.ql     = W_LOAD((const u2_a2*)(row_ptr + ql_voff));
  r.qh     = W_LOAD((const u2_a2*)(row_ptr + qh_voff));
  r.sc_lo  = W_LOAD((const signed char*)(row_ptr + sc_voff));
  r.sc_hi  = W_LOAD((const signed char*)(row_ptr + sc_voff + 4u));
  r.d_bits = W_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}
static inline DEVICE_FN void q6k16_compute4_ex64(
    const Q6kLoaded16& r, int qh_sh_lo, int qh_sh_hi,
    const h2_t x_lo[4][4], const h2_t x_hi[4][4]{_xsum_param}, float acc[4]) {{
  float d = (float)(__builtin_bit_cast(half, r.d_bits));
  float s_lo = (float)r.sc_lo * d;
  float alo[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    unsigned int q_lo = (r.ql[i] & 0x0F0F0F0Fu) | (((r.qh[i] >> qh_sh_lo) & 0x03030303u) << 4);
    unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05010500u);
    unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05030502u);
    alo[0] = fdot2_u32(p0, x_lo[0][2*i], alo[0]); alo[1] = fdot2_u32(p0, x_lo[1][2*i], alo[1]);
    alo[2] = fdot2_u32(p0, x_lo[2][2*i], alo[2]); alo[3] = fdot2_u32(p0, x_lo[3][2*i], alo[3]);
    alo[0] = fdot2_u32(p1, x_lo[0][2*i+1], alo[0]); alo[1] = fdot2_u32(p1, x_lo[1][2*i+1], alo[1]);
    alo[2] = fdot2_u32(p1, x_lo[2][2*i+1], alo[2]); alo[3] = fdot2_u32(p1, x_lo[3][2*i+1], alo[3]);
  }}
  #pragma unroll
  for (int t = 0; t < 4; t++) acc[t] = (alo[t] - 1056.0f * ({_xsl_expr})) * s_lo;
  float s_hi = (float)r.sc_hi * d;
  float ahi[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    unsigned int q_hi = ((r.ql[i] >> 4) & 0x0F0F0F0Fu) | (((r.qh[i] >> qh_sh_hi) & 0x03030303u) << 4);
    unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u);
    unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u);
    ahi[0] = fdot2_u32(p0, x_hi[0][2*i], ahi[0]); ahi[1] = fdot2_u32(p0, x_hi[1][2*i], ahi[1]);
    ahi[2] = fdot2_u32(p0, x_hi[2][2*i], ahi[2]); ahi[3] = fdot2_u32(p0, x_hi[3][2*i], ahi[3]);
    ahi[0] = fdot2_u32(p1, x_hi[0][2*i+1], ahi[0]); ahi[1] = fdot2_u32(p1, x_hi[1][2*i+1], ahi[1]);
    ahi[2] = fdot2_u32(p1, x_hi[2][2*i+1], ahi[2]); ahi[3] = fdot2_u32(p1, x_hi[3][2*i+1], ahi[3]);
  }}
  #pragma unroll
  for (int t = 0; t < 4; t++) acc[t] += (ahi[t] - 1056.0f * ({_xsh_expr})) * s_hi;
}}
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) __attribute__((amdgpu_waves_per_eu(16, 16))) {_kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {_x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[4 * {_r} * 4];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int t16 = lane & 15;
  int sb_in_w = lane >> 4;
  int half_id = t16 >> 3;
  int sub = (t16 >> 1) & 3;
  int half8 = t16 & 1;
  int qh_sh_lo = (sub >> 1) * 2;
  int qh_sh_hi = qh_sh_lo + 4;
  int row_base = gidx0 * {_r};
  int smem_base = w_id * ({_r} * 4);
  int blk = w_id * 2 + sb_in_w;
  unsigned int blk_off = (unsigned int)(blk * 210);
  unsigned int ql_voff = blk_off + (unsigned int)(half_id * 64 + sub * 16 + half8 * 8);
  unsigned int qh_voff = blk_off + (unsigned int)(128 + half_id * 32 + (sub & 1) * 16 + half8 * 8);
  unsigned int sc_voff = blk_off + (unsigned int)(192 + half_id * 8 + sub);
  unsigned int d_voff  = blk_off + 208u;
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  Q6kLoaded16 cur = q6k16_load(W + (size_t)r0 * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
  SCHED_BARRIER();
  int elem_lo = blk * 256 + half_id * 128 + sub * 16 + half8 * 8;
  int elem_hi = elem_lo + 64;
  h2_t x_lo[4][4], x_hi[4][4];
  {_xsum_decl}
  #pragma unroll
  for (int t = 0; t < 4; t++) {{
    {_x_ptr_t} xp_lo = x + t * {in_features} + elem_lo;
    {_x_ptr_t} xp_hi = x + t * {in_features} + elem_hi;
    {_xsum_init}
    #pragma unroll
    for (int i = 0; i < 2; i++) {{{_load_lh}
      {_xsum_acc}
    }}
    {_xsum_st}
    SCHED_BARRIER();
  }}
  #pragma nounroll
  for (int rr = 0; rr < {_r} - 1; rr++) {{
    int rn = (row_base + rr + 1) < {out_features} ? (row_base + rr + 1) : ({out_features} - 1);
    Q6kLoaded16 nxt = q6k16_load(W + (size_t)rn * {_row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
    float acc[4];
    q6k16_compute4_ex64(cur, qh_sh_lo, qh_sh_hi, x_lo, x_hi{_xsum_arg}, acc);
    wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
    if (lane == 0) *((float4*)(&smem[smem_base + rr * 4])) = (float4){{acc[0], acc[1], acc[2], acc[3]}};
    cur = nxt;
  }}
  {{
    float acc[4];
    q6k16_compute4_ex64(cur, qh_sh_lo, qh_sh_hi, x_lo, x_hi{_xsum_arg}, acc);
    wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
    if (lane == 0) *((float4*)(&smem[smem_base + ({_r} - 1) * 4])) = (float4){{acc[0], acc[1], acc[2], acc[3]}};
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < {_r}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      float4 s = {{0.0f, 0.0f, 0.0f, 0.0f}};
      #pragma unroll
      for (int ww = 0; ww < 4; ww++) {{
        float4 v = *((const float4*)(&smem[ww * ({_r} * 4) + lane * 4]));
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
      }}
      out[0 * {out_features} + row] = s.x; out[1 * {out_features} + row] = s.y;
      out[2 * {out_features} + row] = s.z; out[3 * {out_features} + row] = s.w;
    }}
  }}
}}
"""
    return _preamble(nt) + _q6_body, (_n_wg, 1, 1), _lsize, _kname
  if n_sb >= 8 and n_sb % 8 == 0:
    waves_per_row, n_chunks = 4, n_sb // 8
    rows_per_wg = 16 if out_features >= 8192 else (8 if out_features >= 2048 else 4)
  elif n_sb == 4:
    waves_per_row, n_chunks = 2, 1
    rows_per_wg = 16 if out_features >= 8192 else (8 if out_features >= 2048 else 4)
  else:
    waves_per_row, n_chunks = 1, max(1, n_sb // 2)
    rows_per_wg = 4
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, 1)
  row_bytes = n_sb * 210
  sfx = f"t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}"
  kname = f"rdna3_q6k_w{waves_per_row}_c{n_chunks}_r{rows_per_wg}_o{out_features}_i{in_features}_{sfx}"
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  load_lo_hi = (
    """
      half hl0=xp_lo[i*4+0], hl1=xp_lo[i*4+1], hl2=xp_lo[i*4+2], hl3=xp_lo[i*4+3];
      half hh0=xp_hi[i*4+0], hh1=xp_hi[i*4+1], hh2=xp_hi[i*4+2], hh3=xp_hi[i*4+3];
      x_lo[t][2*i] = pack_f2_h2((float)hl0, (float)hl1); x_lo[t][2*i+1] = pack_f2_h2((float)hl2, (float)hl3);
      x_hi[t][2*i] = pack_f2_h2((float)hh0, (float)hh1); x_hi[t][2*i+1] = pack_f2_h2((float)hh2, (float)hh3);
    """
    if x_is_f16 else
    """
      float4 vl = *((const float4*)(xp_lo + i*4));
      float4 vh = *((const float4*)(xp_hi + i*4));
      x_lo[t][2*i] = pack_f2_h2(vl.x, vl.y); x_lo[t][2*i+1] = pack_f2_h2(vl.z, vl.w);
      x_hi[t][2*i] = pack_f2_h2(vh.x, vh.y); x_hi[t][2*i+1] = pack_f2_h2(vh.z, vh.w);
    """
  )
  direct_out = (waves_per_row == 1 and n_chunks == 1)
  acc_op = "=" if n_chunks == 1 else "+="
  smem_decl = "" if direct_out else f"SHARED_MEM float smem[{waves_per_row} * {rows_per_wg} * {T}];"
  smem_base_decl = "" if direct_out else f"int smem_base = w_id * ({rows_per_wg} * {T});"
  init_smem = "" if n_chunks == 1 else f"""
  if (lane == 0) {{
    #pragma unroll
    for (int r = 0; r < {rows_per_wg}; r++) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) smem[smem_base + r * {T} + t] = 0.0f;
    }}
  }}"""
  def _q6_emit(row_expr: str) -> str:
    if T == 4 and RDNA3_DENSE_Q6K_SUM4:
      if direct_out:
        return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      if (lane == 0 && (row_base + {row_expr}) < {out_features}) {{
        int _rr = row_base + {row_expr};
        out[0 * {out_features} + _rr] = acc[0]; out[1 * {out_features} + _rr] = acc[1];
        out[2 * {out_features} + _rr] = acc[2]; out[3 * {out_features} + _rr] = acc[3];
      }}"""
      if n_chunks == 1:
        return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      if (lane == 0) *((float4*)(&smem[smem_base + ({row_expr}) * 4])) = (float4){{acc[0], acc[1], acc[2], acc[3]}};"""
      return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      if (lane == 0) {{
        float4 _pv = *((float4*)(&smem[smem_base + ({row_expr}) * 4]));
        *((float4*)(&smem[smem_base + ({row_expr}) * 4])) = (float4){{_pv.x + acc[0], _pv.y + acc[1], _pv.z + acc[2], _pv.w + acc[3]}};
      }}"""
    if direct_out:
      return f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0 && (row_base + {row_expr}) < {out_features}) out[t * {out_features} + (row_base + {row_expr})] = sv;
      }}"""
    return f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0) smem[smem_base + ({row_expr}) * {T} + t] {acc_op} sv;
      }}"""
  emit_r = _q6_emit("r")
  emit_last = _q6_emit(str(rows_per_wg - 1))
  epilogue = "" if direct_out else (
    f"""WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      float4 s = {{0.0f, 0.0f, 0.0f, 0.0f}};
      #pragma unroll
      for (int w = 0; w < {waves_per_row}; w++) {{
        float4 v = *((const float4*)(&smem[w * ({rows_per_wg} * 4) + lane * 4]));
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
      }}
      out[0 * {out_features} + row] = s.x; out[1 * {out_features} + row] = s.y;
      out[2 * {out_features} + row] = s.z; out[3 * {out_features} + row] = s.w;
    }}
  }}"""
    if (T == 4 and RDNA3_DENSE_Q6K_SUM4) else
    f"""WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[w * ({rows_per_wg} * {T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}"""
  )
  body = f"""
struct Q6kLoaded16 {{
  u2_a2 ql;
  u2_a2 qh;
  signed char sc_lo;
  signed char sc_hi;
  unsigned short d_bits;
}};

static inline DEVICE_FN Q6kLoaded16 q6k16_load(
    const unsigned char* row_ptr,
    unsigned int ql_voff, unsigned int qh_voff, unsigned int sc_voff, unsigned int d_voff) {{
  Q6kLoaded16 r;
  r.ql     = W_LOAD((const u2_a2*)(row_ptr + ql_voff));
  r.qh     = W_LOAD((const u2_a2*)(row_ptr + qh_voff));
  r.sc_lo  = W_LOAD((const signed char*)(row_ptr + sc_voff));
  r.sc_hi  = W_LOAD((const signed char*)(row_ptr + sc_voff + 4u));
  r.d_bits = W_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}

static inline DEVICE_FN void q6k16_computeT(
    const Q6kLoaded16& r, int qh_sh_lo, int qh_sh_hi,
    const h2_t x_lo[{T}][4], const h2_t x_hi[{T}][4],
    const float xsum_lo[{T}], const float xsum_hi[{T}],
    float acc[{T}]) {{
  float d = (float)(__builtin_bit_cast(half, r.d_bits));
  float s_lo = (float)r.sc_lo * d;
  float s_hi = (float)r.sc_hi * d;
  float alo[{T}], ahi[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{ alo[t] = 0.0f; ahi[t] = 0.0f; }}
  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    unsigned int qlw = r.ql[i];
    unsigned int qhw = r.qh[i];
    unsigned int q_lo = (qlw & 0x0F0F0F0Fu) | (((qhw >> qh_sh_lo) & 0x03030303u) << 4);
    unsigned int q_hi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> qh_sh_hi) & 0x03030303u) << 4);
    unsigned int p_lo0 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05010500u);
    unsigned int p_lo1 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05030502u);
    unsigned int p_hi0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u);
    unsigned int p_hi1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u);
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      alo[t] = fdot2_u32(p_lo0, x_lo[t][2*i], alo[t]);
      alo[t] = fdot2_u32(p_lo1, x_lo[t][2*i+1], alo[t]);
      ahi[t] = fdot2_u32(p_hi0, x_hi[t][2*i], ahi[t]);
      ahi[t] = fdot2_u32(p_hi1, x_hi[t][2*i+1], ahi[t]);
    }}
  }}
  float b_lo = -1056.0f * s_lo;
  float b_hi = -1056.0f * s_hi;
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    acc[t] = alo[t] * s_lo + ahi[t] * s_hi + b_lo * xsum_lo[t] + b_hi * xsum_hi[t];
  }}
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {32 * waves_per_row}))) {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  {smem_decl}
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  int t16     = lane & 15;
  int sb_in_w = lane >> 4;
  int half_id = t16 >> 3;
  int sub     = (t16 >> 1) & 3;
  int half8   = t16 & 1;
  int qh_sh_lo = (sub >> 1) * 2;
  int qh_sh_hi = qh_sh_lo + 4;

  int row_base = gidx0 * {rows_per_wg};
  {smem_base_decl}
  {init_smem}

  #pragma nounroll
  for (int ch = 0; ch < {n_chunks}; ch++) {{
    int blk = ch * {2 * waves_per_row} + w_id * 2 + sb_in_w;
    int elem_lo = blk * 256 + half_id * 128 + sub * 16 + half8 * 8;
    int elem_hi = elem_lo + 64;
    h2_t x_lo[{T}][4], x_hi[{T}][4];
    float xsum_lo[{T}], xsum_hi[{T}];
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp_lo = x + t * {in_features} + elem_lo;
      {x_ptr_t} xp_hi = x + t * {in_features} + elem_hi;
      float slo = 0.0f, shi = 0.0f;
      #pragma unroll
      for (int i = 0; i < 2; i++) {{
        {load_lo_hi}
        slo = fdot2_u32(0x3c003c00u, x_lo[t][2*i], fdot2_u32(0x3c003c00u, x_lo[t][2*i+1], slo));
        shi = fdot2_u32(0x3c003c00u, x_hi[t][2*i], fdot2_u32(0x3c003c00u, x_hi[t][2*i+1], shi));
      }}
      xsum_lo[t] = slo; xsum_hi[t] = shi;
      SCHED_BARRIER();
    }}
    unsigned int blk_off = (unsigned int)(blk * 210);
    unsigned int ql_voff = blk_off + (unsigned int)(half_id * 64 + sub * 16 + half8 * 8);
    unsigned int qh_voff = blk_off + (unsigned int)(128 + half_id * 32 + (sub & 1) * 16 + half8 * 8);
    unsigned int sc_voff = blk_off + (unsigned int)(192 + half_id * 8 + sub);
    unsigned int d_voff  = blk_off + 208u;
    int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
    Q6kLoaded16 cur = q6k16_load(W + (size_t)r0 * {row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
    #pragma nounroll
    for (int r = 0; r < {rows_per_wg} - 1; r++) {{
      int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      Q6kLoaded16 nxt = q6k16_load(W + (size_t)rn * {row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
      float acc[{T}];
      q6k16_computeT(cur, qh_sh_lo, qh_sh_hi, x_lo, x_hi, xsum_lo, xsum_hi, acc);
      {emit_r}
      cur = nxt;
    }}
    {{
      float acc[{T}];
      q6k16_computeT(cur, qh_sh_lo, qh_sh_hi, x_lo, x_hi, xsum_lo, xsum_hi, acc);
      {emit_last}
    }}
  }}
  {epilogue}
}}
"""
  return _preamble(nt) + body, (n_wg, 1, 1), lsize, kname


# =============================================================================
# 3. Q4_K v3 (qtype=12) Native T=1..4 Kernel (16 lanes/superblock, v_dot2_f32_f16 RNE)
# =============================================================================
@functools.cache
def _gen_q4k_t3(out_features: int, in_features: int, x_is_f16: bool = False, T: int = 3, nt: bool = False):
  assert in_features % 256 == 0 and in_features >= 512 and 1 <= T <= 8
  n_sb = in_features // 256
  if n_sb >= 8 and n_sb % 8 == 0:
    waves_per_row, n_chunks, groups_per_wg, rows_per_group = 4, n_sb // 8, 1, (16 if out_features >= 8192 else (8 if out_features >= 2048 else 4))
  elif n_sb == 4:
    waves_per_row, n_chunks, groups_per_wg, rows_per_group = 2, 1, 2, 4
  else:
    waves_per_row, n_chunks, groups_per_wg, rows_per_group = 1, 1, 4, 4
  rows_per_wg = groups_per_wg * rows_per_group
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, groups_per_wg)
  row_bytes = n_sb * 144
  sfx = f"t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}"
  kname = f"rdna3_q4k_w{waves_per_row}_c{n_chunks}_r{rows_per_group}_g{groups_per_wg}_o{out_features}_i{in_features}_{sfx}"
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  load_lo_hi = (
    """
      half hl0=xp_lo[i*4+0], hl1=xp_lo[i*4+1], hl2=xp_lo[i*4+2], hl3=xp_lo[i*4+3];
      half hh0=xp_hi[i*4+0], hh1=xp_hi[i*4+1], hh2=xp_hi[i*4+2], hh3=xp_hi[i*4+3];
      x_lo[t][2*i] = pack_f2_h2((float)hl0, (float)hl1); x_lo[t][2*i+1] = pack_f2_h2((float)hl2, (float)hl3);
      x_hi[t][2*i] = pack_f2_h2((float)hh0, (float)hh1); x_hi[t][2*i+1] = pack_f2_h2((float)hh2, (float)hh3);
    """
    if x_is_f16 else
    """
      float4 vl = *((const float4*)(xp_lo + i*4));
      float4 vh = *((const float4*)(xp_hi + i*4));
      x_lo[t][2*i] = pack_f2_h2(vl.x, vl.y); x_lo[t][2*i+1] = pack_f2_h2(vl.z, vl.w);
      x_hi[t][2*i] = pack_f2_h2(vh.x, vh.y); x_hi[t][2*i+1] = pack_f2_h2(vh.z, vh.w);
    """
  )
  direct_out = (waves_per_row == 1 and n_chunks == 1)
  acc_op = "=" if n_chunks == 1 else "+="
  smem_decl = "" if direct_out else f"SHARED_MEM float smem[{groups_per_wg} * {waves_per_row} * {rows_per_group} * {T}];"
  smem_base_decl = "" if direct_out else f"int smem_base = (grp * {waves_per_row} + w_id) * ({rows_per_group} * {T});"
  init_smem = "" if n_chunks == 1 else f"""
  if (lane == 0) {{
    #pragma unroll
    for (int r = 0; r < {rows_per_group}; r++) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) smem[smem_base + r * {T} + t] = 0.0f;
    }}
  }}"""
  emit_r = (
    f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0 && (row_base + r) < {out_features}) out[t * {out_features} + (row_base + r)] = sv;
      }}"""
    if direct_out else
    f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0) smem[smem_base + r * {T} + t] {acc_op} sv;
      }}"""
  )
  emit_last = (
    f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0 && (row_base + {rows_per_group - 1}) < {out_features}) out[t * {out_features} + (row_base + {rows_per_group - 1})] = sv;
      }}"""
    if direct_out else
    f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0) smem[smem_base + ({rows_per_group} - 1) * {T} + t] {acc_op} sv;
      }}"""
  )
  epilogue = "" if direct_out else f"""WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_group}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[(grp * {waves_per_row} + w) * ({rows_per_group} * {T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}"""
  body = f"""
struct Q4kLoaded16 {{
  u2_a2 qs;
  unsigned short d_bits;
  unsigned short dmin_bits;
  unsigned int sc_lo_m;
}};

static inline DEVICE_FN Q4kLoaded16 q4k16_load(
    const unsigned char* row_ptr, unsigned int blk_off, int chunk, int sub) {{
  const unsigned char* bp = row_ptr + blk_off;
  Q4kLoaded16 r;
  r.d_bits    = W_LOAD((const unsigned short*)(bp + 0u));
  r.dmin_bits = W_LOAD((const unsigned short*)(bp + 2u));
  r.qs        = W_LOAD((const u2_a2*)(bp + 16u + (unsigned int)(chunk * 32 + sub * 8)));
  const unsigned char* sc = bp + 4u;
  unsigned int s_lo, m_lo, s_hi, m_hi;
  if (chunk < 2) {{
    int j0 = chunk * 2, j1 = chunk * 2 + 1;
    s_lo = sc[j0] & 63u; m_lo = sc[j0 + 4] & 63u;
    s_hi = sc[j1] & 63u; m_hi = sc[j1 + 4] & 63u;
  }} else {{
    int j0 = chunk * 2, j1 = chunk * 2 + 1;
    s_lo = (sc[j0 + 4] & 0xFu) | ((sc[j0 - 4] >> 6) << 4);
    m_lo = (sc[j0 + 4] >> 4)   | ((sc[j0]     >> 6) << 4);
    s_hi = (sc[j1 + 4] & 0xFu) | ((sc[j1 - 4] >> 6) << 4);
    m_hi = (sc[j1 + 4] >> 4)   | ((sc[j1]     >> 6) << 4);
  }}
  r.sc_lo_m = s_lo | (m_lo << 8u) | (s_hi << 16u) | (m_hi << 24u);
  return r;
}}

static inline DEVICE_FN void q4k16_computeT(
    const Q4kLoaded16& r,
    const h2_t x_lo[{T}][4], const h2_t x_hi[{T}][4],
    const float xsum_lo[{T}], const float xsum_hi[{T}],
    float acc[{T}]) {{
  float d    = (float)(__builtin_bit_cast(half, r.d_bits));
  float dmin = (float)(__builtin_bit_cast(half, r.dmin_bits));
  float s_lo = d    * (float)(r.sc_lo_m & 0xFFu);
  float m_lo = dmin * (float)((r.sc_lo_m >> 8u) & 0xFFu);
  float s_hi = d    * (float)((r.sc_lo_m >> 16u) & 0xFFu);
  float m_hi = dmin * (float)((r.sc_lo_m >> 24u) & 0xFFu);

  float alo[{T}], ahi[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{ alo[t] = 0.0f; ahi[t] = 0.0f; }}
  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    unsigned int qw = r.qs[i];
    unsigned int q_lo = qw & 0x0F0F0F0Fu;
    unsigned int q_hi = (qw >> 4) & 0x0F0F0F0Fu;
    unsigned int p_lo0 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05010500u);
    unsigned int p_lo1 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05030502u);
    unsigned int p_hi0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u);
    unsigned int p_hi1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u);
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      alo[t] = fdot2_u32(p_lo0, x_lo[t][2*i], alo[t]);
      alo[t] = fdot2_u32(p_lo1, x_lo[t][2*i+1], alo[t]);
      ahi[t] = fdot2_u32(p_hi0, x_hi[t][2*i], ahi[t]);
      ahi[t] = fdot2_u32(p_hi1, x_hi[t][2*i+1], ahi[t]);
    }}
  }}
  float b_lo = -(1024.0f * s_lo + m_lo);
  float b_hi = -(1024.0f * s_hi + m_hi);
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    acc[t] = alo[t] * s_lo + ahi[t] * s_hi + b_lo * xsum_lo[t] + b_hi * xsum_hi[t];
  }}
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {32 * waves_per_row * groups_per_wg}))) {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  {smem_decl}
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int grp   = WAVE_UNIFORM((int)__ockl_get_local_id(2));

  int t16     = lane & 15;
  int sb_in_w = lane >> 4;
  int chunk   = t16 >> 2;
  int sub     = t16 & 3;

  int row_base = (gidx0 * {groups_per_wg} + grp) * {rows_per_group};
  {smem_base_decl}
  {init_smem}

  #pragma nounroll
  for (int ch = 0; ch < {n_chunks}; ch++) {{
    int blk = ch * {2 * waves_per_row} + w_id * 2 + sb_in_w;
    int elem_lo = blk * 256 + chunk * 64 + sub * 8;
    int elem_hi = elem_lo + 32;

    h2_t x_lo[{T}][4], x_hi[{T}][4];
    float xsum_lo[{T}], xsum_hi[{T}];
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp_lo = x + t * {in_features} + elem_lo;
      {x_ptr_t} xp_hi = x + t * {in_features} + elem_hi;
      float slo = 0.0f, shi = 0.0f;
      #pragma unroll
      for (int i = 0; i < 2; i++) {{
        {load_lo_hi}
        slo = fdot2_u32(0x3c003c00u, x_lo[t][2*i], fdot2_u32(0x3c003c00u, x_lo[t][2*i+1], slo));
        shi = fdot2_u32(0x3c003c00u, x_hi[t][2*i], fdot2_u32(0x3c003c00u, x_hi[t][2*i+1], shi));
      }}
      xsum_lo[t] = slo;
      xsum_hi[t] = shi;
      SCHED_BARRIER();
    }}

    unsigned int blk_off = (unsigned int)(blk * 144);
    int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
    Q4kLoaded16 cur = q4k16_load(W + (size_t)r0 * {row_bytes}u, blk_off, chunk, sub);
    #pragma nounroll
    for (int r = 0; r < {rows_per_group} - 1; r++) {{
      int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      Q4kLoaded16 nxt = q4k16_load(W + (size_t)rn * {row_bytes}u, blk_off, chunk, sub);
      float acc[{T}];
      q4k16_computeT(cur, x_lo, x_hi, xsum_lo, xsum_hi, acc);
      {emit_r}
      cur = nxt;
    }}
    {{
      float acc[{T}];
      q4k16_computeT(cur, x_lo, x_hi, xsum_lo, xsum_hi, acc);
      {emit_last}
    }}
  }}

  {epilogue}
}}
"""
  return _preamble(nt) + body, (n_wg, 1, 1), lsize, kname


# =============================================================================
# 4. Fused Q8_0 Gate + Up + SwiGLU (40L shared expert: 120 -> 40 kernels, -40 barriers!)
#    Reads x ONCE into VGPRs, software-pipelines W_gate[0..R-1] -> W_up[0..R-1],
#    computes silu(gate) * up in the single-barrier epilogue!
# =============================================================================
@functools.cache
def _gen_q8_0_gate_up_swiglu_t3(
  out_features: int, in_features: int, x_is_f16: bool = False, T: int = 3,
  with_gl: bool = False, gl_is_f16: bool = False, nt: bool = False, has_dep: bool = False,
  gl_raw_u8: bool = False,
):
  assert in_features in (512, 1024, 2048, 4096) and 1 <= T <= 8
  n_blocks = in_features // 32
  n_lanes_row = in_features // 16
  row_bytes = n_blocks * 34
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  gl_ptr_t = "const unsigned char*" if gl_raw_u8 else ("const half*" if gl_is_f16 else "const float*")
  load_x16 = (
    """
      half h0=xp[i*4+0], h1=xp[i*4+1], h2=xp[i*4+2], h3=xp[i*4+3];
      xh[t][2*i] = pack_f2_h2((float)h0, (float)h1);
      xh[t][2*i+1] = pack_f2_h2((float)h2, (float)h3);
    """
    if x_is_f16 else
    """
      float4 fv = *((const float4*)(xp + i*4));
      xh[t][2*i] = pack_f2_h2(fv.x, fv.y);
      xh[t][2*i+1] = pack_f2_h2(fv.z, fv.w);
    """
  )
  sfx = f"t{T}_{'h' if x_is_f16 else 'f'}{('_glu' if gl_raw_u8 else ('_glh' if gl_is_f16 else '_glf')) if with_gl else ''}{'_nt' if nt else ''}"
  if n_lanes_row == 32:
    waves_per_row, groups_per_wg = 1, (4 if out_features >= 512 else 2)
    rows_per_group = 4 if out_features >= 512 else 2
  elif n_lanes_row == 64:
    waves_per_row, groups_per_wg = 2, (2 if out_features >= 256 else 1)
    rows_per_group = 4
  elif n_lanes_row == 128:
    # 512x2048 (40x shared expert!): 4 waves/row = 128 lanes (ZERO K-loop!), v9: T=4 r=2 (WG=256, -0.356ms!), T=6 r=4!
    waves_per_row, groups_per_wg = 4, 1
    rows_per_group = 8 if out_features >= 2048 else (2 if (T == 4 and out_features >= 256) else (4 if out_features >= 256 else 2))
  else:
    waves_per_row, groups_per_wg = 8, 1
    rows_per_group = 8 if out_features >= 1024 else 4

  rows_per_wg = groups_per_wg * rows_per_group
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, groups_per_wg)
  total_threads = 32 * waves_per_row * groups_per_wg
  dep_sig = ", const int* __restrict__ _dep" if has_dep else ""
  kname = f"rdna3_q80_swiglu_w{waves_per_row}_r{rows_per_group}_g{groups_per_wg}_o{out_features}_i{in_features}_{sfx}{'_d' if has_dep else ''}"
  direct_out = (waves_per_row == 1)
  assert not (with_gl and (direct_out or groups_per_wg != 1)), "with_gl requires waves_per_row>=2, groups_per_wg==1"

  q8_helpers = f"""
struct Q8Half16 {{
  u4_a2 q;
  unsigned short d_bits;
}};

static inline DEVICE_FN Q8Half16 q8h16_load(
    const unsigned char* row_ptr, unsigned int q_voff, unsigned int d_voff) {{
  Q8Half16 r;
  r.q      = W_LOAD((const u4_a2*)(row_ptr + q_voff));
  r.d_bits = W_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}

static inline DEVICE_FN void q8h16_computeT(
    const Q8Half16& r, const h2_t xh[{T}][8], const float xsum[{T}], float acc[{T}]) {{
  float dw = (float)(__builtin_bit_cast(half, r.d_bits));
  float a[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; t++) a[t] = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {{
    unsigned int u = r.q[i] ^ 0x80808080u;
    unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    {"a[0] = fdot2_u32(p0, xh[0][2*i], a[0]); a[1] = fdot2_u32(p0, xh[1][2*i], a[1]); a[2] = fdot2_u32(p0, xh[2][2*i], a[2]); a[3] = fdot2_u32(p0, xh[3][2*i], a[3]); a[0] = fdot2_u32(p1, xh[0][2*i+1], a[0]); a[1] = fdot2_u32(p1, xh[1][2*i+1], a[1]); a[2] = fdot2_u32(p1, xh[2][2*i+1], a[2]); a[3] = fdot2_u32(p1, xh[3][2*i+1], a[3]);" if T == 4 else (" ".join(f"a[{t}] = fdot2_u32(p0, xh[{t}][2*i], a[{t}]);" for t in range(T)) + " " + " ".join(f"a[{t}] = fdot2_u32(p1, xh[{t}][2*i+1], a[{t}]);" for t in range(T)) if T > 4 else f"#pragma unroll\n    for (int t = 0; t < {T}; t++) {{ a[t] = fdot2_u32(p0, xh[t][2*i], a[t]); a[t] = fdot2_u32(p1, xh[t][2*i+1], a[t]); }}")}
  }}
  float bias = -1152.0f * dw;
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    acc[t] = a[t] * dw + bias * xsum[t];
  }}
}}

static inline DEVICE_FN float swiglu_f32(float g, float u) {{
  return (g / (1.0f + __builtin_exp2f(-1.4426950408889634f * g))) * u;
}}
"""

  # v9/v11 Live-verified AMD:0 T=6, 8 winner for shexp_gu_gl (o512_i2048): pt2 2-token streaming (V<=64, 32/32 occ, 0 spills!)
  if T in (6, 8) and n_lanes_row == 128 and 256 <= out_features < 2048:
    _r = 4
    _n_wg = (out_features + _r - 1) // _r
    _t_pairs = T // 2
    _sm_stride = _r * T * 2
    _kname = kname if T == 6 else f"rdna3_q80_swiglu_pt2_w4_r{_r}_g1_o{out_features}_i{in_features}_{sfx}{'_d' if has_dep else ''}"
    _gl_sig_out = "float* __restrict__ out_gl, " if with_gl else ""
    _gl_sig_in = (f", {gl_ptr_t} __restrict__ w_gl_raw" if gl_raw_u8 else f", {gl_ptr_t} __restrict__ w_gl") if with_gl else ""
    _load_pair = (
      """
        half h00=xp0[i*4+0], h01=xp0[i*4+1], h02=xp0[i*4+2], h03=xp0[i*4+3];
        half h10=xp1[i*4+0], h11=xp1[i*4+1], h12=xp1[i*4+2], h13=xp1[i*4+3];
        h2_t x00 = pack_f2_h2((float)h00, (float)h01), x01 = pack_f2_h2((float)h02, (float)h03);
        h2_t x10 = pack_f2_h2((float)h10, (float)h11), x11 = pack_f2_h2((float)h12, (float)h13);"""
      if x_is_f16 else
      """
        float4 v0 = *((const float4*)(xp0 + i * 4));
        float4 v1 = *((const float4*)(xp1 + i * 4));
        h2_t x00 = pack_f2_h2(v0.x, v0.y), x01 = pack_f2_h2(v0.z, v0.w);
        h2_t x10 = pack_f2_h2(v1.x, v1.y), x11 = pack_f2_h2(v1.z, v1.w);"""
    )
    _load_gl_x4 = (
      """
        half h0=xp[i*4+0], h1=xp[i*4+1], h2=xp[i*4+2], h3=xp[i*4+3];
        dd = fdot2_u32(wg8[2*i], pack_f2_h2((float)h0, (float)h1), fdot2_u32(wg8[2*i+1], pack_f2_h2((float)h2, (float)h3), dd));"""
      if x_is_f16 else
      """
        float4 v = *((const float4*)(xp + i * 4));
        dd = fdot2_u32(wg8[2*i], pack_f2_h2(v.x, v.y), fdot2_u32(wg8[2*i+1], pack_f2_h2(v.z, v.w), dd));"""
    )
    _gl_epi = "" if not with_gl else f"""
  if (gidx0 == 0) {{
    WG_BARRIER();{"\n    const float* w_gl = (const float*)w_gl_raw;" if gl_raw_u8 else ""}
    h2_t wg8[8];
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      wg8[2*i]   = pack_f2_h2((float)w_gl[elem + i*4 + 0], (float)w_gl[elem + i*4 + 1]);
      wg8[2*i+1] = pack_f2_h2((float)w_gl[elem + i*4 + 2], (float)w_gl[elem + i*4 + 3]);
    }}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp = x + t * {in_features} + elem;
      float dd = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{{_load_gl_x4}
      }}
      float ws = wave32_sum(dd);
      if (lane == 0) smem[w_id * {T} + t] = ws;
    }}
    WG_BARRIER();
    if (w_id == 0 && lane < {T}) {{
      float tot = 0.0f;
      #pragma unroll
      for (int ww = 0; ww < 4; ww++) tot += smem[ww * {T} + lane];
      out_gl[lane] = tot;
    }}
  }}"""
    _pt2_gu_body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) __attribute__((amdgpu_waves_per_eu(16, 16))) {_kname}(
    float* __restrict__ out, {_gl_sig_out}const unsigned char* __restrict__ Wg, const unsigned char* __restrict__ Wu,
    {x_ptr_t} __restrict__ x{_gl_sig_in}{dep_sig}) {{
  SHARED_MEM float smem[4 * {_sm_stride}];
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), w_id = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int row_base = gidx0 * {_r}, smem_base = w_id * {_sm_stride};
  int lg = w_id * 32 + lane, blk = lg >> 1, h16 = lg & 1, elem = blk * 32 + h16 * 16;
  unsigned int d_voff = (unsigned int)(blk * 34), q_voff = d_voff + 2u + (unsigned int)(h16 * 16);
  #pragma nounroll
  for (int rr = 0; rr < {_r}; rr++) {{
    int row = (row_base + rr) < {out_features} ? (row_base + rr) : ({out_features} - 1);
    Q8Half16 wg = q8h16_load(Wg + (size_t)row * {row_bytes}u, q_voff, d_voff);
    Q8Half16 wu = q8h16_load(Wu + (size_t)row * {row_bytes}u, q_voff, d_voff);
    SCHED_BARRIER();
    float dwg = (float)(__builtin_bit_cast(half, wg.d_bits)), dwu = (float)(__builtin_bit_cast(half, wu.d_bits));
    #pragma nounroll
    for (int tb = 0; tb < {_t_pairs}; tb++) {{
      {x_ptr_t} xp0 = x + (tb * 2 + 0) * {in_features} + elem;
      {x_ptr_t} xp1 = x + (tb * 2 + 1) * {in_features} + elem;
      float s0 = 0.0f, s1 = 0.0f, g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{{_load_pair}
        s0 = fdot2_u32(0x3c003c00u, x00, fdot2_u32(0x3c003c00u, x01, s0));
        s1 = fdot2_u32(0x3c003c00u, x10, fdot2_u32(0x3c003c00u, x11, s1));
        unsigned int qg = wg.q[i] ^ 0x80808080u;
        unsigned int pg0 = __builtin_amdgcn_perm(0x64006400u, qg, 0x05010500u);
        unsigned int pg1 = __builtin_amdgcn_perm(0x64006400u, qg, 0x05030502u);
        g0 = fdot2_u32(pg0, x00, g0); g1 = fdot2_u32(pg0, x10, g1);
        g0 = fdot2_u32(pg1, x01, g0); g1 = fdot2_u32(pg1, x11, g1);
        unsigned int qu = wu.q[i] ^ 0x80808080u;
        unsigned int pu0 = __builtin_amdgcn_perm(0x64006400u, qu, 0x05010500u);
        unsigned int pu1 = __builtin_amdgcn_perm(0x64006400u, qu, 0x05030502u);
        u0 = fdot2_u32(pu0, x00, u0); u1 = fdot2_u32(pu0, x10, u1);
        u0 = fdot2_u32(pu1, x01, u0); u1 = fdot2_u32(pu1, x11, u1);
      }}
      float rg0 = (g0 - 1152.0f * s0) * dwg, rg1 = (g1 - 1152.0f * s1) * dwg;
      float ru0 = (u0 - 1152.0f * s0) * dwu, ru1 = (u1 - 1152.0f * s1) * dwu;
      wave32_sum4(rg0, rg1, ru0, ru1);
      if (lane == 0) {{
        smem[smem_base + rr * {T} + tb * 2] = rg0;
        smem[smem_base + rr * {T} + tb * 2 + 1] = rg1;
        smem[smem_base + ({_r} + rr) * {T} + tb * 2] = ru0;
        smem[smem_base + ({_r} + rr) * {T} + tb * 2 + 1] = ru1;
      }}
      SCHED_BARRIER();
    }}
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < {_r}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < 4; ww++) {{
          int bw = ww * {_sm_stride};
          sg += smem[bw + lane * {T} + t]; su += smem[bw + ({_r} + lane) * {T} + t];
        }}
        out[t * {out_features} + row] = swiglu_f32(sg, su);
      }}
    }}
  }}{_gl_epi}
}}
"""
    return _preamble(nt) + _pt2_gu_body, (_n_wg, 1, 1), (32, 4, 1), _kname

  if direct_out:
    # 1 wave/row: compute gate & up per row in registers -> ZERO LDS, ZERO WG barriers!
    body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))) {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ Wg, const unsigned char* __restrict__ Wu, {x_ptr_t} __restrict__ x{dep_sig}) {{
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int grp   = WAVE_UNIFORM((int)__ockl_get_local_id(2));
  int row_base = (gidx0 * {groups_per_wg} + grp) * {rows_per_group};

  int blk = lane >> 1;
  int h16 = lane & 1;
  int elem = blk * 32 + h16 * 16;

  h2_t xh[{T}][8];
  float xsum[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    {x_ptr_t} xp = x + t * {in_features} + elem;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      {load_x16}
      s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
    }}
    xsum[t] = s;
    SCHED_BARRIER();
  }}

  unsigned int d_voff = (unsigned int)(blk * 34);
  unsigned int q_voff = d_voff + 2u + (unsigned int)(h16 * 16);
  #pragma nounroll
  for (int r = 0; r < {rows_per_group}; r++) {{
    int row = row_base + r;
    int rs = row < {out_features} ? row : ({out_features} - 1);
    Q8Half16 rg = q8h16_load(Wg + (size_t)rs * {row_bytes}u, q_voff, d_voff);
    Q8Half16 ru = q8h16_load(Wu + (size_t)rs * {row_bytes}u, q_voff, d_voff);
    float ag[{T}], au[{T}];
    q8h16_computeT(rg, xh, xsum, ag);
    q8h16_computeT(ru, xh, xsum, au);
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      float gv = wave32_sum(ag[t]);
      float uv = wave32_sum(au[t]);
      if (lane == 0 && row < {out_features}) out[t * {out_features} + row] = swiglu_f32(gv, uv);
    }}
  }}
}}
"""
  else:
    smem_stride = rows_per_group * T * 2  # [gate(R*T), up(R*T)] per wave
    gl_sig_out = "float* __restrict__ out_gl, " if with_gl else ""
    gl_sig_in = (f", {gl_ptr_t} __restrict__ w_gl_raw" if gl_raw_u8 else f", {gl_ptr_t} __restrict__ w_gl") if with_gl else ""
    gl_epilogue = "" if not with_gl else (
      f"""
  if (gidx0 == 0) {{
    WG_BARRIER();{"\n    const float* w_gl = (const float*)w_gl_raw;" if gl_raw_u8 else ""}
    h2_t wg8[8];
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      wg8[2*i]   = pack_f2_h2((float)w_gl[elem + i*4 + 0], (float)w_gl[elem + i*4 + 1]);
      wg8[2*i+1] = pack_f2_h2((float)w_gl[elem + i*4 + 2], (float)w_gl[elem + i*4 + 3]);
    }}
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      d0 = fdot2_u32(wg8[i], xh[0][i], d0); d1 = fdot2_u32(wg8[i], xh[1][i], d1);
      d2 = fdot2_u32(wg8[i], xh[2][i], d2); d3 = fdot2_u32(wg8[i], xh[3][i], d3);
    }}
    wave32_sum4(d0, d1, d2, d3);
    if (lane == 0) *((float4*)(&smem[w_id * 4])) = (float4){{d0, d1, d2, d3}};
    WG_BARRIER();
    if (w_id == 0 && lane < 4) {{
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < {waves_per_row}; w++) tot += smem[w * 4 + lane];
      out_gl[lane] = tot;
    }}
  }}"""
      if T == 4 else (
      f"""
  if (gidx0 == 0) {{
    WG_BARRIER();{"\n    const float* w_gl = (const float*)w_gl_raw;" if gl_raw_u8 else ""}
    h2_t wg8[8];
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      wg8[2*i]   = pack_f2_h2((float)w_gl[elem + i*4 + 0], (float)w_gl[elem + i*4 + 1]);
      wg8[2*i+1] = pack_f2_h2((float)w_gl[elem + i*4 + 2], (float)w_gl[elem + i*4 + 3]);
    }}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      float d = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; i++) d = fdot2_u32(wg8[i], xh[t][i], d);
      float wsum = wave32_sum(d);
      if (lane == 0) smem[w_id * {T} + t] = wsum;
    }}
    WG_BARRIER();
    if (w_id == 0 && lane < {T}) {{
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < {waves_per_row}; w++) tot += smem[w * {T} + lane];
      out_gl[lane] = tot;
    }}
  }}"""
      if T > 4 else
      f"""
  if (gidx0 == 0) {{
    WG_BARRIER();{"\n    const float* w_gl = (const float*)w_gl_raw;" if gl_raw_u8 else ""}
    float wg16[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) wg16[i] = (float)w_gl[elem + i];
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp = x + t * {in_features} + elem;
      float d = 0.0f;
      #pragma unroll
      for (int i = 0; i < 16; i++) d += (float)xp[i] * wg16[i];
      float wsum = wave32_sum(d);
      if (lane == 0) smem[w_id * {T} + t] = wsum;
    }}
    WG_BARRIER();
    if (w_id == 0 && lane < {T}) {{
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < {waves_per_row}; w++) tot += smem[w * {T} + lane];
      out_gl[lane] = tot;
    }}
  }}""")
    )
    if T == 4:
      _gl_epilogue_t4 = "" if not with_gl else f"""
  if (gidx0 == 0) {{
    WG_BARRIER();{"\n    const float* w_gl = (const float*)w_gl_raw;" if gl_raw_u8 else ""}
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      h2_t w0 = pack_f2_h2((float)w_gl[elem + i*4 + 0], (float)w_gl[elem + i*4 + 1]);
      h2_t w1 = pack_f2_h2((float)w_gl[elem + i*4 + 2], (float)w_gl[elem + i*4 + 3]);
      d0 = fdot2_u32(w0, xh[0][2*i], fdot2_u32(w1, xh[0][2*i+1], d0));
      d1 = fdot2_u32(w0, xh[1][2*i], fdot2_u32(w1, xh[1][2*i+1], d1));
      d2 = fdot2_u32(w0, xh[2][2*i], fdot2_u32(w1, xh[2][2*i+1], d2));
      d3 = fdot2_u32(w0, xh[3][2*i], fdot2_u32(w1, xh[3][2*i+1], d3));
    }}
    wave32_sum4(d0, d1, d2, d3);
    if (lane == 0) *((float4*)(&smem[w_id * 4])) = (float4){{d0, d1, d2, d3}};
    WG_BARRIER();
    if (w_id == 0 && lane < 4) {{
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < {waves_per_row}; w++) tot += smem[w * 4 + lane];
      out_gl[lane] = tot;
    }}
  }}"""
      body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))) __attribute__((amdgpu_waves_per_eu(16, 16))) {kname}(
    float* __restrict__ out, {gl_sig_out}const unsigned char* __restrict__ Wg, const unsigned char* __restrict__ Wu, {x_ptr_t} __restrict__ x{gl_sig_in}{dep_sig}) {{
  SHARED_MEM float smem[{groups_per_wg} * {waves_per_row} * {smem_stride}];
  SHARED_MEM float xsum_lds[4][{total_threads}];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int grp   = WAVE_UNIFORM((int)__ockl_get_local_id(2));
  int row_base = (gidx0 * {groups_per_wg} + grp) * {rows_per_group};
  int smem_base = (grp * {waves_per_row} + w_id) * {smem_stride};

  int lg  = w_id * 32 + lane;
  int tid = (grp * {waves_per_row} + w_id) * 32 + lane;
  int blk = lg >> 1;
  int h16 = lg & 1;
  int elem = blk * 32 + h16 * 16;

  h2_t xh[4][8];
  #pragma unroll
  for (int t = 0; t < 4; t++) {{
    {x_ptr_t} xp = x + t * {in_features} + elem;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      {load_x16}
      s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
    }}
    xsum_lds[t][tid] = s;
    SCHED_BARRIER();
  }}

  unsigned int d_voff = (unsigned int)(blk * 34);
  unsigned int q_voff = d_voff + 2u + (unsigned int)(h16 * 16);
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  #define SWIGLU_T4_COMP(QR, DST_IDX) do {{ \\
    float dw = (float)(__builtin_bit_cast(half, (QR).d_bits)); \\
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \\
    _Pragma("unroll") \\
    for (int i = 0; i < 4; i++) {{ \\
      unsigned int u = (QR).q[i] ^ 0x80808080u; \\
      unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u); \\
      unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u); \\
      a0 = fdot2_u32(p0, xh[0][2*i], a0); a1 = fdot2_u32(p0, xh[1][2*i], a1); \\
      a2 = fdot2_u32(p0, xh[2][2*i], a2); a3 = fdot2_u32(p0, xh[3][2*i], a3); \\
      a0 = fdot2_u32(p1, xh[0][2*i+1], a0); a1 = fdot2_u32(p1, xh[1][2*i+1], a1); \\
      a2 = fdot2_u32(p1, xh[2][2*i+1], a2); a3 = fdot2_u32(p1, xh[3][2*i+1], a3); \\
    }} \\
    float bias = -1152.0f * dw; \\
    a0 = a0 * dw + bias * xsum_lds[0][tid]; a1 = a1 * dw + bias * xsum_lds[1][tid]; \\
    a2 = a2 * dw + bias * xsum_lds[2][tid]; a3 = a3 * dw + bias * xsum_lds[3][tid]; \\
    wave32_sum4(a0, a1, a2, a3); \\
    if (lane == 0) *((float4*)(&smem[smem_base + (DST_IDX) * 4])) = (float4){{a0, a1, a2, a3}}; \\
  }} while (0)
  Q8Half16 cur = q8h16_load(Wg + (size_t)r0 * {row_bytes}u, q_voff, d_voff);
  #pragma nounroll
  for (int r = 0; r < {rows_per_group} - 1; r++) {{
    int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
    Q8Half16 nxt = q8h16_load(Wg + (size_t)rn * {row_bytes}u, q_voff, d_voff);
    SWIGLU_T4_COMP(cur, r);
    cur = nxt;
  }}
  {{
    Q8Half16 nxt = q8h16_load(Wu + (size_t)r0 * {row_bytes}u, q_voff, d_voff);
    SWIGLU_T4_COMP(cur, {rows_per_group - 1});
    cur = nxt;
  }}
  #pragma nounroll
  for (int r = 0; r < {rows_per_group} - 1; r++) {{
    int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
    Q8Half16 nxt = q8h16_load(Wu + (size_t)rn * {row_bytes}u, q_voff, d_voff);
    SWIGLU_T4_COMP(cur, {rows_per_group} + r);
    cur = nxt;
  }}
  SWIGLU_T4_COMP(cur, {2 * rows_per_group - 1});
  #undef SWIGLU_T4_COMP

  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_group}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < 4; t++) {{
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int w = 0; w < {waves_per_row}; w++) {{
          int base_w = (grp * {waves_per_row} + w) * {smem_stride};
          sg += smem[base_w + lane * 4 + t];
          su += smem[base_w + ({rows_per_group} + lane) * 4 + t];
        }}
        out[t * {out_features} + row] = swiglu_f32(sg, su);
      }}
    }}
  }}{_gl_epilogue_t4}
}}
"""
    else:
      body = q8_helpers + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))){" __attribute__((amdgpu_waves_per_eu(12, 12)))" if T in (5, 6) else ""} {kname}(
    float* __restrict__ out, {gl_sig_out}const unsigned char* __restrict__ Wg, const unsigned char* __restrict__ Wu, {x_ptr_t} __restrict__ x{gl_sig_in}{dep_sig}) {{
  SHARED_MEM float smem[{groups_per_wg} * {waves_per_row} * {smem_stride}];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int grp   = WAVE_UNIFORM((int)__ockl_get_local_id(2));
  int row_base = (gidx0 * {groups_per_wg} + grp) * {rows_per_group};
  int smem_base = (grp * {waves_per_row} + w_id) * {smem_stride};

  int lg  = w_id * 32 + lane;
  int blk = lg >> 1;
  int h16 = lg & 1;
  int elem = blk * 32 + h16 * 16;

  h2_t xh[{T}][8];
  float xsum[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    {x_ptr_t} xp = x + t * {in_features} + elem;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      {load_x16}
      s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
    }}
    xsum[t] = s;
    SCHED_BARRIER();
  }}

  unsigned int d_voff = (unsigned int)(blk * 34);
  unsigned int q_voff = d_voff + 2u + (unsigned int)(h16 * 16);
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  // Seamless software-pipelined 2*R loop: Wg[0..R-1] -> Wu[0..R-1] with ZERO bubble at transition!
  Q8Half16 cur = q8h16_load(Wg + (size_t)r0 * {row_bytes}u, q_voff, d_voff);
  #pragma nounroll
  for (int r = 0; r < {rows_per_group} - 1; r++) {{
    int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
    Q8Half16 nxt = q8h16_load(Wg + (size_t)rn * {row_bytes}u, q_voff, d_voff);
    float acc[{T}];
    q8h16_computeT(cur, xh, xsum, acc);
    {"wave32_sum4(acc[0], acc[1], acc[2], acc[3]); if (lane == 0) *((float4*)(&smem[smem_base + r * 4])) = (float4){acc[0], acc[1], acc[2], acc[3]};" if T == 4 else f"#pragma unroll\n    for (int t = 0; t < {T}; t++) {{ float sv = wave32_sum(acc[t]); if (lane == 0) smem[smem_base + r * {T} + t] = sv; }}"}
    cur = nxt;
  }}
  {{
    Q8Half16 nxt = q8h16_load(Wu + (size_t)r0 * {row_bytes}u, q_voff, d_voff);
    float acc[{T}];
    q8h16_computeT(cur, xh, xsum, acc);
    {"wave32_sum4(acc[0], acc[1], acc[2], acc[3]); if (lane == 0) *((float4*)(&smem[smem_base + " + str(rows_per_group - 1) + " * 4])) = (float4){acc[0], acc[1], acc[2], acc[3]};" if T == 4 else f"#pragma unroll\n    for (int t = 0; t < {T}; t++) {{ float sv = wave32_sum(acc[t]); if (lane == 0) smem[smem_base + ({rows_per_group} - 1) * {T} + t] = sv; }}"}
    cur = nxt;
  }}
  #pragma nounroll
  for (int r = 0; r < {rows_per_group} - 1; r++) {{
    int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
    Q8Half16 nxt = q8h16_load(Wu + (size_t)rn * {row_bytes}u, q_voff, d_voff);
    float acc[{T}];
    q8h16_computeT(cur, xh, xsum, acc);
    {"wave32_sum4(acc[0], acc[1], acc[2], acc[3]); if (lane == 0) *((float4*)(&smem[smem_base + (" + str(rows_per_group) + " + r) * 4])) = (float4){acc[0], acc[1], acc[2], acc[3]};" if T == 4 else f"#pragma unroll\n    for (int t = 0; t < {T}; t++) {{ float sv = wave32_sum(acc[t]); if (lane == 0) smem[smem_base + ({rows_per_group} + r) * {T} + t] = sv; }}"}
    cur = nxt;
  }}
  {{
    float acc[{T}];
    q8h16_computeT(cur, xh, xsum, acc);
    {"wave32_sum4(acc[0], acc[1], acc[2], acc[3]); if (lane == 0) *((float4*)(&smem[smem_base + " + str(2 * rows_per_group - 1) + " * 4])) = (float4){acc[0], acc[1], acc[2], acc[3]};" if T == 4 else f"#pragma unroll\n    for (int t = 0; t < {T}; t++) {{ float sv = wave32_sum(acc[t]); if (lane == 0) smem[smem_base + (2 * {rows_per_group} - 1) * {T} + t] = sv; }}"}
  }}

  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_group}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int w = 0; w < {waves_per_row}; w++) {{
          int base_w = (grp * {waves_per_row} + w) * {smem_stride};
          sg += smem[base_w + lane * {T} + t];
          su += smem[base_w + ({rows_per_group} + lane) * {T} + t];
        }}
        out[t * {out_features} + row] = swiglu_f32(sg, su);
      }}
    }}
  }}{gl_epilogue}
}}
"""
  return _preamble(nt) + body, (n_wg, 1, 1), lsize, kname


# =============================================================================
# TinyGrad Custom Kernel Launcher & Public Drop-In API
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


def _launch_hip2(
  out0_shape: tuple[int, ...], out1_shape: tuple[int, ...], out_dtype, device: str,
  kname: str, src: str, gsize: tuple[int, int, int], lsize: tuple[int, int, int],
  *inputs: Tensor,
) -> tuple[Tensor, Tensor]:
  o0 = Tensor.empty(*out0_shape, dtype=out_dtype, device=device)
  o1 = Tensor.empty(*out1_shape, dtype=out_dtype, device=device)
  def fxn(*params: UOp) -> UOp:
    bparams = tuple(p.base for p in params)
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize,
      params=bparams, globals=tuple(range(len(bparams))),
      outs=(0, 1), ins=tuple(range(2, len(bparams))),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)
  res = Tensor.custom_kernel(o0, o1, *inputs, fxn=fxn)
  return res[0], res[1]


def can_dense_t3(ggml_type: int, out_features: int, in_features: int, T: int, arch: int | None) -> bool:
  """Returns True for RDNA3 (arch==11), native T in (1, 2, 3, 4), and any supported Q8_0 / Q6_K / Q4_K shape."""
  if not RDNA3_DENSE_T3 or arch != 11 or T not in (1, 2, 3, 4, 5, 6, 7, 8):
    return False
  if ggml_type == _GGML_Q8_0:
    return in_features in (256, 512, 1024, 2048, 4096, 8192) or (in_features >= 4096 and in_features % 4096 == 0)
  if ggml_type == _GGML_Q6_K:
    return in_features % 256 == 0 and (in_features in (256, 512, 1024, 2048) or in_features % 2048 == 0)
  if ggml_type == _GGML_Q4_K:
    return in_features >= 512 and (in_features in (512, 1024, 2048) or in_features % 2048 == 0)
  return False


def _is_contig_buf(u: UOp) -> bool:
  while u.op in (Ops.RESHAPE, Ops.AFTER):
    u = u.src[0]
  return u.op in (Ops.BUFFER, Ops.ALLOC)


def _const_f32(u: UOp) -> float | None:
  while u.op in (Ops.EXPAND, Ops.RESHAPE):
    u = u.src[0]
  return float(u.arg) if u.op is Ops.CONST else None


def _unwrap_zero_prefix_view(u: UOp, T: int, in_features: int) -> tuple[UOp, int] | None:
  """Unwrap nested RESHAPE / zero-start trailing-dim SHRINK down to a contiguous (T, stride) buffer."""
  cur = u
  while cur.op in (Ops.RESHAPE, Ops.SHRINK):
    if cur.op is Ops.SHRINK:
      # Verify every shrunk dimension starts at 0 and non-last dims keep full extent
      marg = getattr(cur, "marg", None)
      if marg is None:
        return None
      src = cur.src[0]
      if len(marg) != len(src.shape):
        return None
      for ax, (lo, hi) in enumerate(marg):
        if lo != 0:
          return None
        if ax < len(marg) - 1 and hi != int(src.shape[ax]):
          return None
      cur = src
    else:
      cur = cur.src[0]
  if not _is_contig_buf(cur) or cur.dtype not in (dtypes.float32, dtypes.float16):
    return None
  stride = int(cur.shape[-1])
  if stride < in_features or stride % 4 != 0:
    return None
  tot_rows = 1
  for s in cur.shape[:-1]:
    tot_rows *= int(s)
  if tot_rows != T:
    return None
  return cur, stride


def _match_scaled_silu_view(x: Tensor, T: int, in_features: int) -> tuple[Tensor, int, float] | None:
  """Match `(di[:, :, :256] * scale).silu()` on a contiguous (T, stride) buffer to fuse 80x E_4_3_16_4 into hc.up!"""
  u = x.uop
  if u.op is not Ops.MUL or len(u.src) != 2:
    return None
  a, b = u.src
  if a.op is Ops.RECIP and b.op is not Ops.RECIP:
    z, rec = b, a
  elif b.op is Ops.RECIP:
    z, rec = a, b
  else:
    return None
  add_u = rec.src[0]
  if add_u.op is not Ops.ADD or len(add_u.src) != 2:
    return None
  c0, c1 = _const_f32(add_u.src[0]), _const_f32(add_u.src[1])
  if c0 == 1.0 and add_u.src[1].op is Ops.EXP2:
    exp_u = add_u.src[1]
  elif c1 == 1.0 and add_u.src[0].op is Ops.EXP2:
    exp_u = add_u.src[0]
  else:
    return None
  emul = exp_u.src[0]
  if emul.op is not Ops.MUL or len(emul.src) != 2:
    return None
  ec0, ec1 = _const_f32(emul.src[0]), _const_f32(emul.src[1])
  if ec0 is not None and abs(ec0 + 1.4426950408889634) < 1e-5 and emul.src[1] is z:
    pass
  elif ec1 is not None and abs(ec1 + 1.4426950408889634) < 1e-5 and emul.src[0] is z:
    pass
  else:
    return None
  # Optional scale: z = MUL(view, const_scale)
  scale = 1.0
  view_u = z
  if z.op is Ops.MUL and len(z.src) == 2:
    s0, s1 = _const_f32(z.src[0]), _const_f32(z.src[1])
    if s0 is not None and s0 > 0.0:
      scale, view_u = s0, z.src[1]
    elif s1 is not None and s1 > 0.0:
      scale, view_u = s1, z.src[0]
  unwrapped = _unwrap_zero_prefix_view(view_u, T, in_features)
  if unwrapped is None:
    return None
  raw_u, stride = unwrapped
  return Tensor(raw_u).reshape(T, stride), stride, scale


def dense_t3_linear(x: Tensor, w_raw: Tensor, ggml_type: int, out_features: int, in_features: int) -> Tensor:
  """Native T=1..4 quantized dense linear: x (*, T, in_f) f32/f16 -> (*, T, out_f) f32."""
  orig_shape = x.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == in_features, f"Expected (*,1..8,{in_features}), got {orig_shape}"
  w_u8 = w_raw.flatten() if w_raw.dtype == dtypes.uint8 else w_raw.bitcast(dtypes.uint8).flatten()
  nt = RDNA3_DENSE_NT
  # Auto-fuse `(di[:, :, :256] * scale).silu()` directly into Q8_0 K=256 (eliminates 80x E_4_3_16_4 + 80 barriers!)
  if ggml_type == _GGML_Q8_0 and in_features == 256:
    matched = _match_scaled_silu_view(x, T, in_features)
    if matched is not None:
      xc_raw, x_stride, x_scale = matched
      x_is_f16 = (xc_raw.dtype == dtypes.float16)
      src, gsize, lsize, kname = _gen_q8_0_t3(out_features, in_features, x_is_f16=x_is_f16, T=T, x_stride=x_stride, x_silu_scale=x_scale, nt=nt)
      out = _launch_hip((T, out_features), dtypes.float32, xc_raw.device, kname, src, gsize, lsize, w_u8, xc_raw)
      return out.reshape(*orig_shape[:-1], out_features)
  x_is_f16 = (x.dtype == dtypes.float16)
  if not x_is_f16 and x.dtype != dtypes.float32:
    x = x.float()
  xc = x.reshape(T, in_features) if _is_contig_buf(x.uop) else x.reshape(T, in_features).contiguous()
  if ggml_type == _GGML_Q8_0:
    src, gsize, lsize, kname = _gen_q8_0_t3(out_features, in_features, x_is_f16=x_is_f16, T=T, nt=nt)
  elif ggml_type == _GGML_Q6_K:
    src, gsize, lsize, kname = _gen_q6k_t3(out_features, in_features, x_is_f16=x_is_f16, T=T, nt=(nt or (RDNA3_Q6K_NT and out_features >= 8192)))
  elif ggml_type == _GGML_Q4_K:
    src, gsize, lsize, kname = _gen_q4k_t3(out_features, in_features, x_is_f16=x_is_f16, T=T, nt=nt)
  else:
    raise ValueError(f"Unsupported ggml_type={ggml_type}")
  out = _launch_hip((T, out_features), dtypes.float32, xc.device, kname, src, gsize, lsize, w_u8, xc)
  return out.reshape(*orig_shape[:-1], out_features)


dense_tn_linear = dense_t3_linear


def can_dense_t3_q80_swiglu(gate_qt: int | None, up_qt: int | None, out_features: int, in_features: int, T: int, arch: int | None) -> bool:
  return (
    RDNA3_DENSE_T3 and RDNA3_FUSED_SHEXP and arch == 11
    and gate_qt == _GGML_Q8_0 and up_qt == _GGML_Q8_0
    and T in (1, 2, 3, 4, 5, 6, 7, 8) and in_features in (512, 1024, 2048, 4096)
  )


def dense_t3_q80_gate_up_swiglu(
  x: Tensor, w_gate: Tensor, w_up: Tensor, out_features: int, in_features: int,
  *, w_gl: Tensor | None = None, dep: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
  """Fused Q8_0 Gate + Up + SwiGLU (+ optional shared-expert gate logit `sh_gl` = (x*w_gl).sum(-1) in WG 0!)."""
  orig_shape = x.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == in_features, f"Expected (*,1..8,{in_features}), got {orig_shape}"
  x_is_f16 = (x.dtype == dtypes.float16)
  if not x_is_f16 and x.dtype != dtypes.float32:
    x = x.float()
  xc = x.reshape(T, in_features) if _is_contig_buf(x.uop) else x.reshape(T, in_features).contiguous()
  wg_u8 = w_gate.flatten() if w_gate.dtype == dtypes.uint8 else w_gate.bitcast(dtypes.uint8).flatten()
  wu_u8 = w_up.flatten() if w_up.dtype == dtypes.uint8 else w_up.bitcast(dtypes.uint8).flatten()
  nt = RDNA3_DENSE_NT
  dep_args: tuple[Tensor, ...] = (dep,) if (dep is not None and dep.device == xc.device) else ()
  has_dep = bool(dep_args)
  if w_gl is not None and in_features in (2048, 4096):
    # Unwrap lazy GGUF f32->f16 CAST(BITCAST(BUFFER(u8), f32), f16) so we bind the raw f32 GGUF buffer directly
    # with ZERO E_16_32_4 cast dispatch per round and 100% GGUF binding preservation in AOT export!
    gl_raw_u8 = False
    gl_u = w_gl.uop
    while gl_u.op in (Ops.RESHAPE, Ops.AFTER):
      gl_u = gl_u.src[0]
    if gl_u.op is Ops.CAST and gl_u.dtype == dtypes.float16 and gl_u.src[0].dtype == dtypes.float32:
      gl_u = gl_u.src[0]
      while gl_u.op in (Ops.RESHAPE, Ops.AFTER):
        gl_u = gl_u.src[0]
    if gl_u.op is Ops.BITCAST and gl_u.dtype == dtypes.float32:
      raw_u = gl_u.src[0]
      while raw_u.op in (Ops.RESHAPE, Ops.AFTER):
        raw_u = raw_u.src[0]
      if raw_u.op in (Ops.BUFFER, Ops.ALLOC) and raw_u.dtype == dtypes.uint8 and raw_u.max_numel() == in_features * 4:
        gl_raw_u8 = True
        gl_is_f16 = False
        gl_c = Tensor(raw_u)
    if not gl_raw_u8:
      gl_is_f16 = (w_gl.dtype == dtypes.float16)
      gl_t = w_gl if (gl_is_f16 or w_gl.dtype == dtypes.float32) else w_gl.float()
      gl_c = gl_t.reshape(in_features) if _is_contig_buf(gl_t.uop) else gl_t.reshape(in_features).contiguous()
    src, gsize, lsize, kname = _gen_q8_0_gate_up_swiglu_t3(
      out_features, in_features, x_is_f16=x_is_f16, T=T, with_gl=True,
      gl_is_f16=gl_is_f16, nt=nt, has_dep=has_dep, gl_raw_u8=gl_raw_u8,
    )
    o_act, o_gl = _launch_hip2((T, out_features), (T,), dtypes.float32, xc.device, kname, src, gsize, lsize, wg_u8, wu_u8, xc, gl_c, *dep_args)
    return o_act.reshape(*orig_shape[:-1], out_features), o_gl.reshape(*orig_shape[:-1])
  src, gsize, lsize, kname = _gen_q8_0_gate_up_swiglu_t3(out_features, in_features, x_is_f16=x_is_f16, T=T, nt=nt, has_dep=has_dep)
  out = _launch_hip((T, out_features), dtypes.float32, xc.device, kname, src, gsize, lsize, wg_u8, wu_u8, xc, *dep_args)
  return out.reshape(*orig_shape[:-1], out_features)



# =============================================================================
# 5. Native FP16 T=1..4 Dense Kernel (reads FP16 W ONCE across all T tokens!)
#    Replaces slow 1-token-per-WG amd_gemv_f16_f32 (40x ffn_gate_inp 256x2048 + 12x FP16 linears!)
#    Uses global_load_b128 (8 FP16 weights/load) + v_dual_dot2acc_f32_f16 + wave32_sum4!
# =============================================================================
@functools.cache
def _gen_f16_t3(out_features: int, in_features: int, x_is_f16: bool = False, T: int = 4, nt: bool = False):
  assert in_features >= 128 and in_features % 128 == 0 and 1 <= T <= 8
  n_lanes_row = in_features // 16  # 16 FP16 elements/lane = 2x global_load_b128!
  if n_lanes_row == 8:
    # K=128 (rare): 16 lanes -> pad/handle via 8 lanes? Fallback to K>=256 for clean halfwave/wave!
    raise ValueError("in_features must be >= 256")
  if n_lanes_row == 16:
    waves_per_row, n_chunks, groups_per_wg, rows_per_group = 1, 1, 2, 4
    use_h16 = True
  elif n_lanes_row == 32:
    waves_per_row, n_chunks, groups_per_wg = 1, 1, (4 if out_features >= 512 else 2)
    rows_per_group = 4 if out_features >= 1024 else 2
    use_h16 = False
  elif n_lanes_row == 64:
    waves_per_row, n_chunks, groups_per_wg = 2, 1, (2 if out_features >= 256 else 1)
    rows_per_group = 4 if out_features >= 512 else 2
    use_h16 = False
  elif n_lanes_row == 128:
    # K=2048 (40x ffn_gate_inp 256x2048 = 1 MiB, ple.key 8192x2048, ple.value 2048x2048!)
    waves_per_row, n_chunks, groups_per_wg = 4, 1, 1
    rows_per_group = 8 if out_features >= 2048 else (2 if out_features >= 256 else 1)
    use_h16 = False
  elif n_lanes_row == 256:
    waves_per_row, n_chunks, groups_per_wg = 8, 1, 1
    rows_per_group = 8 if out_features >= 1024 else 2
    use_h16 = False
  else:
    assert n_lanes_row % 256 == 0
    waves_per_row, n_chunks, groups_per_wg = 8, n_lanes_row // 256, 1
    rows_per_group = 2 if out_features >= 256 else 1
    use_h16 = False

  assert not use_h16, "K=256 FP16 handled by stock or halfwave"
  rows_per_wg = groups_per_wg * rows_per_group
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, groups_per_wg)
  total_threads = 32 * waves_per_row * groups_per_wg
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  sfx = f"t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}"
  kname = f"rdna3_f16_w{waves_per_row}_c{n_chunks}_r{rows_per_group}_g{groups_per_wg}_o{out_features}_i{in_features}_{sfx}"
  direct_out = (waves_per_row == 1 and n_chunks == 1)
  acc_op = "=" if n_chunks == 1 else "+="

  load_x16 = (
    """
      u4_a4 hv0 = *((const u4_a4*)(xp + 0));
      u4_a4 hv1 = *((const u4_a4*)(xp + 8));
      xh[t][0]=hv0[0]; xh[t][1]=hv0[1]; xh[t][2]=hv0[2]; xh[t][3]=hv0[3];
      xh[t][4]=hv1[0]; xh[t][5]=hv1[1]; xh[t][6]=hv1[2]; xh[t][7]=hv1[3];"""
    if x_is_f16 else
    """
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        float4 fv = *((const float4*)(xp + i*4));
        xh[t][2*i]   = pack_f2_h2(fv.x, fv.y);
        xh[t][2*i+1] = pack_f2_h2(fv.z, fv.w);
      }"""
  )
  dot_code = (
    """
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      a0 = fdot2_u32(c0[i], xh[0][i], a0); a1 = fdot2_u32(c0[i], xh[1][i], a1);
      a2 = fdot2_u32(c0[i], xh[2][i], a2); a3 = fdot2_u32(c0[i], xh[3][i], a3);
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      a0 = fdot2_u32(c1[i], xh[0][4+i], a0); a1 = fdot2_u32(c1[i], xh[1][4+i], a1);
      a2 = fdot2_u32(c1[i], xh[2][4+i], a2); a3 = fdot2_u32(c1[i], xh[3][4+i], a3);
    }
    acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;"""
    if T == 4 else (
    f"""
    #pragma unroll
    for (int t = 0; t < {T}; t++) acc[t] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      {" ".join(f"acc[{t}] = fdot2_u32(c0[i], xh[{t}][i], acc[{t}]);" for t in range(T))}
    }}
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      {" ".join(f"acc[{t}] = fdot2_u32(c1[i], xh[{t}][4+i], acc[{t}]);" for t in range(T))}
    }}"""
    if T > 4 else
    f"""
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      float a = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) a = fdot2_u32(c0[i], xh[t][i], a);
      #pragma unroll
      for (int i = 0; i < 4; i++) a = fdot2_u32(c1[i], xh[t][4+i], a);
      acc[t] = a;
    }}""")
  )
  def _emit(rexp: str) -> str:
    if T == 4:
      if direct_out:
        return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      if (lane == 0 && (row_base + {rexp}) < {out_features}) {{
        int _rr = row_base + {rexp};
        out[0 * {out_features} + _rr] = acc[0]; out[1 * {out_features} + _rr] = acc[1];
        out[2 * {out_features} + _rr] = acc[2]; out[3 * {out_features} + _rr] = acc[3];
      }}"""
      if n_chunks == 1:
        return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      if (lane == 0) *((float4*)(&smem[smem_base + ({rexp}) * 4])) = (float4){{acc[0], acc[1], acc[2], acc[3]}};"""
      return f"""
      wave32_sum4(acc[0], acc[1], acc[2], acc[3]);
      if (lane == 0) {{
        float4 _pv = *((float4*)(&smem[smem_base + ({rexp}) * 4]));
        *((float4*)(&smem[smem_base + ({rexp}) * 4])) = (float4){{_pv.x + acc[0], _pv.y + acc[1], _pv.z + acc[2], _pv.w + acc[3]}};
      }}"""
    if direct_out:
      return f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0 && (row_base + {rexp}) < {out_features}) out[t * {out_features} + (row_base + {rexp})] = sv;
      }}"""
    return f"""
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sv = wave32_sum(acc[t]);
        if (lane == 0) smem[smem_base + ({rexp}) * {T} + t] {acc_op} sv;
      }}"""

  smem_decl = "" if direct_out else f"SHARED_MEM float smem[{groups_per_wg} * {waves_per_row} * {rows_per_group} * {T}];"
  smem_base_decl = "" if direct_out else f"int smem_base = (grp * {waves_per_row} + w_id) * ({rows_per_group} * {T});"
  init_smem = "" if n_chunks == 1 else f"""
  if (lane == 0) {{
    #pragma unroll
    for (int r = 0; r < {rows_per_group}; r++)
      #pragma unroll
      for (int t = 0; t < {T}; t++) smem[smem_base + r * {T} + t] = 0.0f;
  }}"""
  epilogue = "" if direct_out else (
    f"""WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_group}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      float4 s = {{0.0f, 0.0f, 0.0f, 0.0f}};
      #pragma unroll
      for (int w = 0; w < {waves_per_row}; w++) {{
        float4 v = *((const float4*)(&smem[(grp * {waves_per_row} + w) * ({rows_per_group} * 4) + lane * 4]));
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
      }}
      out[0 * {out_features} + row] = s.x; out[1 * {out_features} + row] = s.y;
      out[2 * {out_features} + row] = s.z; out[3 * {out_features} + row] = s.w;
    }}
  }}"""
    if T == 4 else
    f"""WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_group}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < {waves_per_row}; w++) sum += smem[(grp * {waves_per_row} + w) * ({rows_per_group} * {T}) + lane * {T} + t];
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}"""
  )
  if T in (6, 8) and rows_per_group == 2 and n_chunks == 1 and not direct_out:
    # Pin both W rows in registers (16 VGPRs) and stream x in 2-token pairs -> V<=48 (32/32 occ vs V=108/140!), 0 spills!
    _t_pairs = T // 2
    _load_xp2 = (
      """
      u4_a4 hv00 = *((const u4_a4*)(xp0 + 0)), hv01 = *((const u4_a4*)(xp0 + 8));
      u4_a4 hv10 = *((const u4_a4*)(xp1 + 0)), hv11 = *((const u4_a4*)(xp1 + 8));
      h2_t x0[8] = {hv00[0],hv00[1],hv00[2],hv00[3],hv01[0],hv01[1],hv01[2],hv01[3]};
      h2_t x1[8] = {hv10[0],hv10[1],hv10[2],hv10[3],hv11[0],hv11[1],hv11[2],hv11[3]};"""
      if x_is_f16 else
      """
      h2_t x0[8], x1[8];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        float4 v0 = *((const float4*)(xp0 + i*4)), v1 = *((const float4*)(xp1 + i*4));
        x0[2*i] = pack_f2_h2(v0.x, v0.y); x0[2*i+1] = pack_f2_h2(v0.z, v0.w);
        x1[2*i] = pack_f2_h2(v1.x, v1.y); x1[2*i+1] = pack_f2_h2(v1.z, v1.w);
      }"""
    )
    body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))) __attribute__((amdgpu_waves_per_eu(16, 16))) {kname}(
    float* __restrict__ out, const half* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  {smem_decl}
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int grp   = WAVE_UNIFORM((int)__ockl_get_local_id(2));
  int row_base = (gidx0 * {groups_per_wg} + grp) * 2;
  {smem_base_decl}
  int elem = (w_id * 32 + lane) * 16;
  int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
  int r1 = (row_base + 1) < {out_features} ? (row_base + 1) : ({out_features} - 1);
  const u4_a4* wp0 = (const u4_a4*)(W + (size_t)r0 * {in_features}u + elem);
  const u4_a4* wp1 = (const u4_a4*)(W + (size_t)r1 * {in_features}u + elem);
  u4_a4 c0 = W_LOAD(&wp0[0]), c1 = W_LOAD(&wp0[1]);
  u4_a4 n0 = W_LOAD(&wp1[0]), n1 = W_LOAD(&wp1[1]);
  #pragma nounroll
  for (int tb = 0; tb < {_t_pairs}; tb++) {{
    {x_ptr_t} xp0 = x + (tb * 2 + 0) * {in_features} + elem;
    {x_ptr_t} xp1 = x + (tb * 2 + 1) * {in_features} + elem;
    {_load_xp2}
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      a00 = fdot2_u32(c0[i], x0[i], a00); a01 = fdot2_u32(c0[i], x1[i], a01);
      a10 = fdot2_u32(n0[i], x0[i], a10); a11 = fdot2_u32(n0[i], x1[i], a11);
    }}
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      a00 = fdot2_u32(c1[i], x0[4+i], a00); a01 = fdot2_u32(c1[i], x1[4+i], a01);
      a10 = fdot2_u32(n1[i], x0[4+i], a10); a11 = fdot2_u32(n1[i], x1[4+i], a11);
    }}
    wave32_sum4(a00, a01, a10, a11);
    if (lane == 0) {{
      smem[smem_base + tb * 2 + 0] = a00;
      smem[smem_base + tb * 2 + 1] = a01;
      smem[smem_base + {T} + tb * 2 + 0] = a10;
      smem[smem_base + {T} + tb * 2 + 1] = a11;
    }}
  }}
  {epilogue}
}}
"""
    return _preamble(nt) + body, (n_wg, 1, 1), lsize, kname

  wpe_f16 = " __attribute__((amdgpu_waves_per_eu(16, 16)))" if T <= 4 else ""
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))){wpe_f16} {kname}(
    float* __restrict__ out, const half* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  {smem_decl}
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int grp   = WAVE_UNIFORM((int)__ockl_get_local_id(2));
  int row_base = (gidx0 * {groups_per_wg} + grp) * {rows_per_group};
  {smem_base_decl}
  {init_smem}

  #pragma nounroll
  for (int ch = 0; ch < {n_chunks}; ch++) {{
    int elem = (ch * {32 * waves_per_row} + w_id * 32 + lane) * 16;
    h2_t xh[{T}][8];
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp = x + t * {in_features} + elem;
      {load_x16}
      SCHED_BARRIER();
    }}
    int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
    const u4_a4* wp0 = (const u4_a4*)(W + (size_t)r0 * {in_features}u + elem);
    u4_a4 c0 = W_LOAD(&wp0[0]), c1 = W_LOAD(&wp0[1]);
    #pragma nounroll
    for (int r = 0; r < {rows_per_group} - 1; r++) {{
      int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      const u4_a4* wpn = (const u4_a4*)(W + (size_t)rn * {in_features}u + elem);
      u4_a4 n0 = W_LOAD(&wpn[0]), n1 = W_LOAD(&wpn[1]);
      float acc[{T}];
      {dot_code}
      {_emit("r")}
      {"SCHED_BARRIER(); " if T > 4 else ""}c0 = n0; c1 = n1;
    }}
    {{
      float acc[{T}];
      {dot_code}
      {_emit(str(rows_per_group - 1))}
    }}
    {"SCHED_BARRIER();" if n_chunks > 1 else ""}
  }}
  {epilogue}
}}
"""
  return _preamble(nt) + body, (n_wg, 1, 1), lsize, kname


def can_dense_t3_f16(w_dtype: Any, x_dtype: Any, out_features: int, in_features: int, T: int, arch: int | None) -> bool:
  return (
    RDNA3_DENSE_T3 and RDNA3_DENSE_F16_T3 and arch == 11
    and w_dtype == dtypes.float16
    and x_dtype in (dtypes.float16, dtypes.float32)
    and T in (2, 3, 4, 5, 6, 7, 8)
    and in_features >= 512 and in_features % 512 == 0
    and out_features >= 1
  )


def dense_t3_f16_linear(x: Tensor, w: Tensor, out_features: int, in_features: int) -> Tensor:
  """Native T=2..4 FP16 dense linear (reads W ONCE across all T tokens!): (*, T, in_f) -> (*, T, out_f) f32."""
  orig_shape = x.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == in_features
  x_is_f16 = (x.dtype == dtypes.float16)
  if not x_is_f16 and x.dtype != dtypes.float32:
    x = x.float()
  xc = x.reshape(T, in_features) if _is_contig_buf(x.uop) else x.reshape(T, in_features).contiguous()
  wc = w.reshape(out_features, in_features) if _is_contig_buf(w.uop) else w.reshape(out_features, in_features).contiguous()
  src, gsize, lsize, kname = _gen_f16_t3(out_features, in_features, x_is_f16=x_is_f16, T=T, nt=RDNA3_DENSE_NT)
  out = _launch_hip((T, out_features), dtypes.float32, xc.device, kname, src, gsize, lsize, wc, xc)
  return out.reshape(*orig_shape[:-1], out_features)



RDNA3_FUSED_HCMIX = bool(int(os.environ.get("RDNA3_FUSED_HCMIX", "1")))


@functools.cache
def _gen_q8_0_hcmix_t3(
  count: int, dim: int, in_features: int, T: int, x_stride: int, x_silu_scale: float,
  x_is_f16: bool = False, nt: bool = False, mode: str = "",
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Fused Q8_0 (C*D, 256) with SiLU input + GatedResidual hc_mix epilogue:
     out[t, d] = (1/C) * sum_{c=0..C-1} sigmoid(dot(W[c*D + d], silu(x[t, :256] * scale))) * xn[t, c, d].
     Eliminates 81x amd_hc_mix + 81x exec_barrier + 20.7-41.5 MB/rnd `up` traffic (live -0.981 ms/rnd @ T=4)!
  """
  assert count == 4 and in_features == 256 and dim % 16 == 0 and T in (4, 6, 8)
  out_features = count * dim
  row_bytes = (in_features // 32) * 34  # 272 B
  eff_x_stride = x_stride if x_stride > 0 else in_features
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  sc_lit = f"{x_silu_scale:.9e}f"
  inv_c_lit = f"{1.0 / count:.9e}f"
  sfx = f"t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}"
  f01_load = (
    f"float f0 = (float)xp[0] * {sc_lit}, f1 = (float)xp[1] * {sc_lit};"
    if x_is_f16 else
    f"float f0 = xp[0] * {sc_lit}, f1 = xp[1] * {sc_lit};"
  )
  use_mode = mode or os.environ.get("RDNA3_HCMIX_MODE", "pt2_w8")

  q8_struct = f"""
struct Q8Half16 {{ u4_a2 q; unsigned short d_bits; }};
static inline DEVICE_FN Q8Half16 q8h16_load(const unsigned char* row_ptr, unsigned int q_voff, unsigned int d_voff) {{
  Q8Half16 r;
  r.q      = W_LOAD((const u4_a2*)(row_ptr + q_voff));
  r.d_bits = W_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}
"""

  if T == 4 and use_mode == "coop_r4":
    # Live-verified AMD:0 winner for T=4: 12.44us (1.008ms vs 1.989ms = -0.981 ms/rnd!), V=72, LDS=2048B, 0 spills!
    n_wg = dim // 8
    kname = f"rdna3_q80_h16_coop_silu_hcmix_s{eff_x_stride}_o{out_features}_i{in_features}_{sfx}"
    body = q8_struct + f"""
static inline DEVICE_FN void q8h16_compute4(
    const Q8Half16& r, const h2_t xh[4][8], const float xsum[4], float acc[4]) {{
  float dw = (float)(__builtin_bit_cast(half, r.d_bits));
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {{
    unsigned int u = r.q[i] ^ 0x80808080u;
    unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    a0 = fdot2_u32(p0, xh[0][2*i], a0); a1 = fdot2_u32(p0, xh[1][2*i], a1);
    a2 = fdot2_u32(p0, xh[2][2*i], a2); a3 = fdot2_u32(p0, xh[3][2*i], a3);
    a0 = fdot2_u32(p1, xh[0][2*i+1], a0); a1 = fdot2_u32(p1, xh[1][2*i+1], a1);
    a2 = fdot2_u32(p1, xh[2][2*i+1], a2); a3 = fdot2_u32(p1, xh[3][2*i+1], a3);
  }}
  float bias = -1152.0f * dw;
  acc[0] = a0 * dw + bias * xsum[0]; acc[1] = a1 * dw + bias * xsum[1];
  acc[2] = a2 * dw + bias * xsum[2]; acc[3] = a3 * dw + bias * xsum[3];
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {kname}(
    float* __restrict__ out,
    const unsigned char* __restrict__ W,
    {x_ptr_t} __restrict__ x,
    const float* __restrict__ xn) {{
  SHARED_MEM h2_t x_lds[4][128];
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), wid = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid = wid * 32 + lane;
  for (int idx = tid; idx < 512; idx += 128) {{
    int t = idx >> 7, h2i = idx & 127;
    {x_ptr_t} xp = x + t * {eff_x_stride} + h2i * 2;
    {f01_load}
    f0 *= FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * f0));
    f1 *= FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * f1));
    x_lds[t][h2i] = pack_f2_h2(f0, f1);
  }}
  int l16 = lane & 15, grp = wid * 2 + (lane >> 4), d = gidx0 * 8 + grp;
  unsigned int d_voff = (unsigned int)((l16 >> 1) * 34), q_voff = d_voff + 2u + (unsigned int)((l16 & 1) * 16);
  Q8Half16 cur = q8h16_load(W + (size_t)d * {row_bytes}u, q_voff, d_voff);
  WG_BARRIER();
  h2_t xh[4][8]; float xsum[4];
  #pragma unroll
  for (int t = 0; t < 4; t++) {{
    float s = 0.0f; const h2_t* lp = &x_lds[t][l16 * 8];
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      xh[t][2*i] = lp[2*i]; xh[t][2*i+1] = lp[2*i+1];
      s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
    }}
    xsum[t] = s;
  }}
  float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;
  #pragma nounroll
  for (int c = 0; c < 4; c++) {{
    Q8Half16 nxt;
    if (c < 3) nxt = q8h16_load(W + (size_t)((c + 1) * {dim} + d) * {row_bytes}u, q_voff, d_voff);
    float acc[4];
    q8h16_compute4(cur, xh, xsum, acc);
    halfwave16_sum4(acc[0], acc[1], acc[2], acc[3]);
    if (l16 == 0) {{
      int xoff = c * {dim} + d;
      mix0 += FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * acc[0])) * xn[0 * {out_features} + xoff];
      mix1 += FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * acc[1])) * xn[1 * {out_features} + xoff];
      mix2 += FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * acc[2])) * xn[2 * {out_features} + xoff];
      mix3 += FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * acc[3])) * xn[3 * {out_features} + xoff];
    }}
    cur = nxt;
  }}
  if (l16 == 0) {{
    out[0 * {dim} + d] = mix0 * {inv_c_lit};
    out[1 * {dim} + d] = mix1 * {inv_c_lit};
    out[2 * {dim} + d] = mix2 * {inv_c_lit};
    out[3 * {dim} + d] = mix3 * {inv_c_lit};
  }}
}}
"""
    return _preamble(nt) + body, (n_wg, 1, 1), (32, 4, 1), kname

  # 1-barrier cooperative DPP+permlane16 + 2x2 register-tiled pt2 (V<=64, 32/32 occ, 0 spills across T=4, 6, 8!)
  w = 4 if use_mode == "pt2_w4" else 8
  n_groups = w * 2
  threads = w * 32
  t_pairs = T // 2
  n_wg = dim // n_groups
  kname = f"rdna3_q80_h16_coop_pt2_w{w}r4_p1b_hcmix_s{eff_x_stride}_o{out_features}_i{in_features}_{sfx}"
  body = q8_struct + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {threads}))) __attribute__((amdgpu_waves_per_eu(16, 16))) {kname}(
    float* __restrict__ out,
    const unsigned char* __restrict__ W,
    {x_ptr_t} __restrict__ x,
    const float* __restrict__ xn) {{
  SHARED_MEM h2_t x_lds[{T}][128];
  SHARED_MEM float xsum_lds[{T}][16];
  SHARED_MEM float mix_lds[{n_groups}][{T}];
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), wid = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid = wid * 32 + lane;
  for (int idx = tid; idx < {T * 128}; idx += {threads}) {{
    int t = idx >> 7, h2i = idx & 127;
    {x_ptr_t} xp = x + t * {eff_x_stride} + h2i * 2;
    {f01_load}
    f0 *= FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * f0));
    f1 *= FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * f1));
    h2_t h2 = pack_f2_h2(f0, f1);
    x_lds[t][h2i] = h2;
    float s = fdot2_u32(0x3c003c00u, h2, 0.0f);
    s += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, s), 353, 15, 15, true));
    s += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, s), 354, 15, 15, true));
    s += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(0, __builtin_bit_cast(int, s), 0x32107654u, 0xBA98FEDCu, 0, 0));
    if ((h2i & 7) == 0) xsum_lds[t][h2i >> 3] = s;
  }}
  int l16 = lane & 15, grp = wid * 2 + (lane >> 4), d = gidx0 * {n_groups} + grp;
  unsigned int d_voff = (unsigned int)((l16 >> 1) * 34), q_voff = d_voff + 2u + (unsigned int)((l16 & 1) * 16);
  Q8Half16 w0 = q8h16_load(W + (size_t)(0 * {dim} + d) * {row_bytes}u, q_voff, d_voff);
  Q8Half16 w1 = q8h16_load(W + (size_t)(1 * {dim} + d) * {row_bytes}u, q_voff, d_voff);
  WG_BARRIER();
  Q8Half16 nw0 = q8h16_load(W + (size_t)(2 * {dim} + d) * {row_bytes}u, q_voff, d_voff);
  Q8Half16 nw1 = q8h16_load(W + (size_t)(3 * {dim} + d) * {row_bytes}u, q_voff, d_voff);
  SCHED_BARRIER();
  #define HCMIX_PASS(WA, WB, RP_IDX) do {{ \\
    float dw0 = (float)(__builtin_bit_cast(half, (WA).d_bits)), dw1 = (float)(__builtin_bit_cast(half, (WB).d_bits)); \\
    _Pragma("nounroll") \\
    for (int tb = 0; tb < {t_pairs}; tb++) {{ \\
      const h2_t* lp0 = &x_lds[tb * 2 + 0][l16 * 8]; \\
      const h2_t* lp1 = &x_lds[tb * 2 + 1][l16 * 8]; \\
      float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f; \\
      _Pragma("unroll") \\
      for (int i = 0; i < 4; i++) {{ \\
        unsigned int u0 = (WA).q[i] ^ 0x80808080u; \\
        unsigned int p00 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u); \\
        unsigned int p01 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u); \\
        h2_t xa = lp0[2*i], xb = lp0[2*i+1]; \\
        a00 = fdot2_u32(p00, xa, a00); a00 = fdot2_u32(p01, xb, a00); \\
        unsigned int u1 = (WB).q[i] ^ 0x80808080u; \\
        unsigned int p10 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u); \\
        unsigned int p11 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u); \\
        a10 = fdot2_u32(p10, xa, a10); a10 = fdot2_u32(p11, xb, a10); \\
        xa = lp1[2*i]; xb = lp1[2*i+1]; \\
        a01 = fdot2_u32(p00, xa, a01); a01 = fdot2_u32(p01, xb, a01); \\
        a11 = fdot2_u32(p10, xa, a11); a11 = fdot2_u32(p11, xb, a11); \\
      }} \\
      float s0 = xsum_lds[tb * 2 + 0][l16], s1 = xsum_lds[tb * 2 + 1][l16]; \\
      float v00 = (a00 - 1152.0f * s0) * dw0, v01 = (a01 - 1152.0f * s1) * dw0; \\
      float v10 = (a10 - 1152.0f * s0) * dw1, v11 = (a11 - 1152.0f * s1) * dw1; \\
      halfwave16_sum4(v00, v01, v10, v11); \\
      if (l16 == 0) {{ \\
        int t0 = tb * 2 + 0, t1 = tb * 2 + 1; \\
        int r0 = ((RP_IDX) * 2) * {dim} + d; \\
        float m0 = FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * v00)) * xn[t0 * {out_features} + r0] \\
                 + FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * v10)) * xn[t0 * {out_features} + r0 + {dim}]; \\
        float m1 = FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * v01)) * xn[t1 * {out_features} + r0] \\
                 + FAST_RCP(1.0f + fast_exp2_f32(-1.4426950408889634f * v11)) * xn[t1 * {out_features} + r0 + {dim}]; \\
        if ((RP_IDX) == 0) {{ \\
          mix_lds[grp][t0] = m0; \\
          mix_lds[grp][t1] = m1; \\
        }} else {{ \\
          out[t0 * {dim} + d] = (mix_lds[grp][t0] + m0) * {inv_c_lit}; \\
          out[t1 * {dim} + d] = (mix_lds[grp][t1] + m1) * {inv_c_lit}; \\
        }} \\
      }} \\
    }} \\
  }} while (0)
  HCMIX_PASS(w0, w1, 0);
  HCMIX_PASS(nw0, nw1, 1);
  #undef HCMIX_PASS
}}
"""
  return _preamble(nt) + body, (n_wg, 1, 1), (32, w, 1), kname


def try_dense_t3_q80_hcmix(
  di_or_down: Tensor, up_lin: Any, xn_flat: Tensor, count: int, dim: int, low_rank: int,
) -> Tensor | None:
  """Try fused single-kernel Q8_0 up(silu(down/C)) + hc_mix for T in (4, 6, 8). Returns None to fall back."""
  if not (RDNA3_DENSE_T3 and RDNA3_FUSED_HCMIX):
    return None
  if count != 4 or low_rank != 256 or dim % 16 != 0:
    return None
  if not isinstance(xn_flat.shape[0], int) or not isinstance(xn_flat.shape[1], int):
    return None
  B, T = int(xn_flat.shape[0]), int(xn_flat.shape[1])
  BT = B * T
  if BT not in (4, 6, 8) or not isinstance(xn_flat.device, str):
    return None
  if getattr(up_lin, "ggml_type", None) is None and hasattr(up_lin, "set_quantized"):
    up_lin.set_quantized(up_lin.weight)
  if (
    getattr(up_lin, "ggml_type", None) != _GGML_Q8_0
    or getattr(up_lin, "packed", None) is None
    or getattr(up_lin, "bias", None) is not None
    or getattr(up_lin, "shard_axis", None) is not None
    or getattr(up_lin, "out_features", None) != count * dim
    or getattr(up_lin, "in_features", None) != low_rank
  ):
    return None
  from tinygrad.llm.model import _amd_target_cached
  tgt = _amd_target_cached(xn_flat.device)
  if tgt is None:
    try:
      _ts = str(Device.target_for(xn_flat.device)).lower()
      if not ("gfx11" in _ts or "(11," in _ts):
        return None
    except Exception:
      return None
  elif tgt[0] != 11:
    return None
  # Unwrap trailing-dim SHRINK (e.g. down_inject 272 -> 260) for ZERO copy kernel!
  cur_u = di_or_down.uop
  while cur_u.op is Ops.SHRINK:
    marg = getattr(cur_u, "marg", None)
    src_u = cur_u.src[0]
    if marg is None or len(marg) != len(src_u.shape):
      break
    if any(lo != 0 or (ax < len(marg) - 1 and hi != int(src_u.shape[ax])) for ax, (lo, hi) in enumerate(marg)):
      break
    cur_u = src_u
  if _is_contig_buf(cur_u) and int(cur_u.shape[-1]) >= low_rank and int(cur_u.shape[-1]) % 4 == 0:
    x_stride = int(cur_u.shape[-1])
    tot_r = 1
    for _s in cur_u.shape[:-1]:
      tot_r *= int(_s)
    if tot_r == BT:
      xc_raw = Tensor(cur_u).reshape(BT, x_stride)
    else:
      xc_raw = di_or_down[:, :, :low_rank].contiguous().reshape(BT, low_rank)
      x_stride = low_rank
  else:
    xc_raw = (di_or_down[:, :, :low_rank] if int(di_or_down.shape[-1]) > low_rank else di_or_down).contiguous().reshape(BT, low_rank)
    x_stride = low_rank
  x_is_f16 = (xc_raw.dtype == dtypes.float16)
  if not x_is_f16 and xc_raw.dtype != dtypes.float32:
    xc_raw = xc_raw.float().contiguous()
  xn_c = xn_flat.reshape(BT, count * dim) if (xn_flat.dtype == dtypes.float32 and _is_contig_buf(xn_flat.uop)) else xn_flat.float().contiguous().reshape(BT, count * dim)
  w_u8 = up_lin.packed.flatten() if up_lin.packed.dtype == dtypes.uint8 else up_lin.packed.bitcast(dtypes.uint8).flatten()
  src, gsize, lsize, kname = _gen_q8_0_hcmix_t3(
    count, dim, low_rank, BT, x_stride, 1.0 / count, x_is_f16=x_is_f16, nt=RDNA3_DENSE_NT,
  )
  out = _launch_hip((BT, dim), dtypes.float32, xc_raw.device, kname, src, gsize, lsize, w_u8, xc_raw, xn_c)
  return out.reshape(B, T, dim)


if __name__ == "__main__":
  import struct, time
  os.environ["DEV"] = "NULL:HIP:gfx1102"
  from tinygrad import TinyJit
  comp = Device["NULL:0"].compiler

  def parse_amdhsa_meta(elf: bytes):
    def find_mp_int(key: bytes):
      idx = elf.find(key)
      if idx < 0: return -1
      b = elf[idx + len(key)]
      if b <= 0x7f: return b
      if b == 0xcc: return elf[idx + len(key) + 1]
      if b == 0xcd: return struct.unpack(">H", elf[idx + len(key) + 1 : idx + len(key) + 3])[0]
      if b == 0xce: return struct.unpack(">I", elf[idx + len(key) + 1 : idx + len(key) + 5])[0]
      return -1
    vgpr = find_mp_int(b".vgpr_count")
    sgpr = find_mp_int(b".sgpr_count")
    lds = find_mp_int(b".group_segment_fixed_size")
    priv = find_mp_int(b".private_segment_fixed_size")
    vspill = find_mp_int(b".vgpr_spill_count")
    sspill = find_mp_int(b".sgpr_spill_count")
    vgpr_alloc = ((vgpr + 15) // 16) * 16 if vgpr > 0 else 16
    waves_per_simd = min(16, 1024 // vgpr_alloc)
    return vgpr, sgpr, lds, priv, vspill, sspill, waves_per_simd

  print("=== v3 COMPILING ALL 48 QWEN4-35B-A3B NATIVE T=3 & T=4 DENSE KERNELS (ZERO-QUANT Q8_0 fdot2!) ===")
  shapes = [
    ("Q8_0  8192x256  (hc_up)",       _GGML_Q8_0,   8192,  256),
    ("Q8_0  2048x512  (shexp_dn)",    _GGML_Q8_0,   2048,  512),
    ("Q8_0    64x2048 (gdn_ba)",      _GGML_Q8_0,     64, 2048),
    ("Q8_0   512x2048 (shexp/kv)",    _GGML_Q8_0,    512, 2048),
    ("Q8_0  8192x2048 (qsa_q)",       _GGML_Q8_0,   8192, 2048),
    ("Q8_0  2048x4096 (ssm/attn_o)",  _GGML_Q8_0,   2048, 4096),
    ("Q8_0   272x8192 (hc_di_pad)",   _GGML_Q8_0,    272, 8192),
    ("Q8_0   256x8192 (out_hc_dn)",   _GGML_Q8_0,    256, 8192),
    ("Q6_K 12288x2048 (gdn_qkvg)",    _GGML_Q6_K,  12288, 2048),
    ("Q6_K 248320x2048 (output)",     _GGML_Q6_K, 248320, 2048),
    ("Q4_K   512x2048 (q4k_512)",     _GGML_Q4_K,    512, 2048),
    ("Q4_K  2048x512  (q4k_2048)",    _GGML_Q4_K,   2048,  512),
  ]
  for T in (3, 4):
    for x_is_f16 in (False, True):
      tag = f"T={T} x={'f16' if x_is_f16 else 'f32'}"
      print(f"\n--- {tag} ---")
      for label, qt, out_f, in_f in shapes:
        t0 = time.perf_counter()
        if qt == _GGML_Q8_0: src, g, l, kn = _gen_q8_0_t3(out_f, in_f, x_is_f16, T=T)
        elif qt == _GGML_Q6_K: src, g, l, kn = _gen_q6k_t3(out_f, in_f, x_is_f16, T=T)
        else: src, g, l, kn = _gen_q4k_t3(out_f, in_f, x_is_f16, T=T)
        elf = comp.compile(src)
        vg, sg, lds, priv, vsp, ssp, wps = parse_amdhsa_meta(elf)
        dt = (time.perf_counter() - t0) * 1000
        print(f"  {label:28s} | g={str(g):14s} l={str(l):11s} | VGPR={vg:3d} SGPR={sg:2d} LDS={lds:4d}B priv={priv} spills={vsp}/{ssp} | {wps*2:2d}/32 occ | {dt:4.0f}ms")
        assert vsp <= 0 and ssp <= 0 and priv == 0, f"SPILL DETECTED in {kn}: priv={priv} spills={vsp}/{ssp}!"

  print("\n=== @TinyJit CAPTURE + REPLAY TEST (DEV=NULL:HIP:gfx1102, T=3 & T=4) ===")
  w_q8 = Tensor.empty(2048 * (4096 // 32) * 34, dtype=dtypes.uint8, device="NULL:0").realize()
  w_q6 = Tensor.empty(248320 * (2048 // 256) * 210, dtype=dtypes.uint8, device="NULL:0").realize()
  w_q4 = Tensor.empty(512 * (2048 // 256) * 144, dtype=dtypes.uint8, device="NULL:0").realize()
  x4_t3 = Tensor.empty(1, 3, 4096, dtype=dtypes.float32, device="NULL:0").realize()
  x2_t3 = Tensor.empty(1, 3, 2048, dtype=dtypes.float32, device="NULL:0").realize()
  x2h_t4 = Tensor.empty(1, 4, 2048, dtype=dtypes.float16, device="NULL:0").realize()

  @TinyJit
  def run_all(a, b, bh):
    o1 = dense_t3_linear(a, w_q8, _GGML_Q8_0, 2048, 4096)
    o2 = dense_t3_linear(b, w_q6, _GGML_Q6_K, 248320, 2048)
    o3 = dense_t3_linear(bh, w_q4, _GGML_Q4_K, 512, 2048)
    return o1, o2, o3

  for step in range(3):
    o1, o2, o3 = run_all(x4_t3, x2_t3, x2h_t4)
    assert o1.shape == (1, 3, 2048) and o2.shape == (1, 3, 248320) and o3.shape == (1, 4, 512)
  print("  @TinyJit capture + 2 replays PASS 100%!")
