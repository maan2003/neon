"""
Drop-in RDNA3 (gfx1102 RX 7600S + gfx1103 Radeon 780M) Custom HIP Kernels for Qwen4-35B-A3B-UD-IQ3_XXS.

Exports:
  - fused_moe_t3_layer(...):
      Replaces 5 MoE kernels (gate + up + SwiGLU + down + (sel>=0)*probs*down.sum) with 2 fused RDNA3 kernels:
        1) fused_moe_gu_swiglu  (IQ3_XXS=18, IQ3_S=21, IQ4_XS=23, Q4_K=12) -> fp16 act (24x512 = 24KB, fits in L1)
        2) fused_moe_down_reduce (IQ3_S=21, IQ4_XS=23, Q4_K=12)            -> fp32 out (1x3x2048)
      Live RX 7600S hardware speedup: 2.08x across 41 layers (9.67 ms -> 4.65 ms, -240 kernel launches/round!).
  - q6k_gemv_rdna3(...):
      Software-pipelined 2-wave-per-row Q6_K GEMV (q6k_2w_pipe_r16_g2) for T=1 output.weight (248320x2048).
      Live RX 7600S hardware speed: 1.714 ms (243.3 GB/s = 95.0% of 256 GB/s GDDR6 peak, vs 1.98 ms stock!).

Env toggles (instant A/B with zero code changes):
  - RDNA3_FUSED_MOE=1          (default 1; set 0 to fall back to stock amd_gemv_quant_f32)
  - RDNA3_FUSED_MOE_APU=1      (default 1; set 0 to run fused MoE on dGPU AMD:0 only)
  - RDNA3_APU_Y_SLICES=1       (default 1 on gfx1103 APU -> 64 WGs, 4x less x/LUT L2 traffic, sequential DDR5 sweep)
  - RDNA3_APU_RPW=1            (default 1; set 2 for 32 WGs x 16 rows/WG on APU)
  - RDNA3_APU_DN_WAVES=8       (default 8 on gfx1103 APU -> 128 WGs x 16 rows/WG, 2x fewer LUT/dedup loads)
  - RDNA3_Q6K_GEMV=1           (default 1; set 0 to fall back to stock Q6_K GEMV)
"""
from __future__ import annotations

import functools
import os
from typing import Any

from tinygrad import Device, Tensor, dtypes
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp

RDNA3_FUSED_MOE = bool(int(os.environ.get("RDNA3_FUSED_MOE", "1")))
RDNA3_FUSED_MOE_APU = bool(int(os.environ.get("RDNA3_FUSED_MOE_APU", "1")))
RDNA3_FUSED_MOE_MAX_T = int(os.environ.get("RDNA3_FUSED_MOE_MAX_T", "8"))
RDNA3_Q6K_GEMV = bool(int(os.environ.get("RDNA3_Q6K_GEMV", "1")))
RDNA3_APU_Y_SLICES = int(os.environ.get("RDNA3_APU_Y_SLICES", "1"))
RDNA3_APU_RPW = int(os.environ.get("RDNA3_APU_RPW", "2"))
RDNA3_APU_DN_WAVES = int(os.environ.get("RDNA3_APU_DN_WAVES", "8"))
RDNA3_MOE_T4_GU_Y = int(os.environ.get("RDNA3_MOE_T4_GU_Y", "4"))
RDNA3_MOE_T6_GU_Y = int(os.environ.get("RDNA3_MOE_T6_GU_Y", "2"))
RDNA3_MOE_T8_GU_Y = int(os.environ.get("RDNA3_MOE_T8_GU_Y", "2"))
RDNA3_MOE_T8_APU_Y = int(os.environ.get("RDNA3_MOE_T8_APU_Y", "2"))
RDNA3_MOE_T8_APU_RPW = int(os.environ.get("RDNA3_MOE_T8_APU_RPW", "2"))
RDNA3_MOE_T8_APU_DN_W = int(os.environ.get("RDNA3_MOE_T8_APU_DN_W", "4"))
RDNA3_MOE_TN_APU_DN_W = int(os.environ.get("RDNA3_MOE_TN_APU_DN_W", "4"))
RDNA3_MOE_TN_APU_DN_R = int(os.environ.get("RDNA3_MOE_TN_APU_DN_R", "2"))
RDNA3_MOE_T4_GU_RPW = int(os.environ.get("RDNA3_MOE_T4_GU_RPW", "1"))
RDNA3_MOE_T4_DN_W = int(os.environ.get("RDNA3_MOE_T4_DN_W", "2"))
RDNA3_MOE_T4_DN_R = int(os.environ.get("RDNA3_MOE_T4_DN_R", "1"))
RDNA3_MOE_L0H = bool(int(os.environ.get("RDNA3_MOE_L0H", "1")))  # L0-cached f16 X + compact <=4-tok dedup on AMD:0 dGPU
RDNA3_APU_V10_GU = bool(int(os.environ.get("RDNA3_APU_V10_GU", "1")))  # Live-verified gfx1103 APU T=4 (l0h_w8_y4r2_nt) & T=6 (l0h_w4_y2r2_nt) GU
RDNA3_APU_V10_DN = bool(int(os.environ.get("RDNA3_APU_V10_DN", "1")))  # Live-verified gfx1103 APU T=4 (cmp_w4r4_nt) DN
RDNA3_WMMA_PREFILL = bool(int(os.environ.get("RDNA3_WMMA_PREFILL", "1")))
RDNA3_WMMA_PREFILL_APU_IQ3XXS = bool(int(os.environ.get("RDNA3_WMMA_PREFILL_APU_IQ3XXS", "0")))
RDNA3_WMMA_PREFILL_MIN_T = int(os.environ.get("RDNA3_WMMA_PREFILL_MIN_T", "64"))
RDNA3_FUSED_WMMA_PREFILL = bool(int(os.environ.get("RDNA3_FUSED_WMMA_PREFILL", "1")))
RDNA3_DENSE_F16_WMMA = bool(int(os.environ.get("RDNA3_DENSE_F16_WMMA", "1")))
RDNA3_WMMA_V3 = bool(int(os.environ.get("RDNA3_WMMA_V3", "1")))
RDNA3_WMMA_V3_MTILE = int(os.environ.get("RDNA3_WMMA_V3_MTILE", "0"))
RDNA3_WMMA_V3_GU_NC = int(os.environ.get("RDNA3_WMMA_V3_GU_NC", "0"))
RDNA3_WMMA_V3_DN_NC = int(os.environ.get("RDNA3_WMMA_V3_DN_NC", "0"))

# Supported GGML quant formats: qtype -> (name, bytes_per_256_block, uses_lut)
_MOE_GU_QTYPES = {
  18: ("iq3xxs", 98,  True),
  21: ("iq3s",   110, True),
  23: ("iq4xs",  136, False),
  12: ("q4k",    144, False),
}
_MOE_DN_QTYPES = {
  21: ("iq3s",   110, True),
  23: ("iq4xs",  136, False),
  12: ("q4k",    144, False),
}

# =============================================================================
# Shared HIP Preamble (RNE fp16 packing, DPP wave32/halfwave16, Q6_K + 4 MoE formats)
# =============================================================================
_HIP_COMMON = r"""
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
typedef float float4 __attribute__((ext_vector_type(4)));
typedef unsigned int u4_a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef unsigned int u4_a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef unsigned int u2_a2 __attribute__((ext_vector_type(2), aligned(2)));
typedef unsigned int u2_a4 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned int u1_a2 __attribute__((aligned(2)));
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
"""

_HIP_MOE_HELPERS = _HIP_COMMON + r"""
static inline DEVICE_FN float fast_silu(float x) {
  return x / (1.0f + __builtin_exp2f(-x * 1.4426950408889634f));
}

struct DedupTable {
  int u_exp[24];
  int u_s0[24];
  int u_s1[24];
  int u_s2[24];
  int u_cnt;
};

static inline DEVICE_FN void dedup_sel24_thread0(const int* __restrict__ sel, int n_slots, DedupTable* dt) {
  int s[24];
  #pragma unroll
  for (int i = 0; i < 24; i++) {
    int v = sel[i];
    s[i] = (v >= 0 && v < n_slots) ? v : -1;
  }
  int cnt = 0;
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    int e = s[i];
    if (e >= 0) {
      int m1 = -1, m2 = -1;
      #pragma unroll
      for (int j = 8; j < 16; j++) if (s[j] == e) { m1 = j; s[j] = -2; }
      #pragma unroll
      for (int j = 16; j < 24; j++) if (s[j] == e) { m2 = j; s[j] = -2; }
      dt->u_exp[cnt] = e;
      dt->u_s0[cnt] = i;
      dt->u_s1[cnt] = m1;
      dt->u_s2[cnt] = m2;
      cnt++;
    }
  }
  #pragma unroll
  for (int i = 8; i < 16; i++) {
    int e = s[i];
    if (e >= 0) {
      int m2 = -1;
      #pragma unroll
      for (int j = 16; j < 24; j++) if (s[j] == e) { m2 = j; s[j] = -2; }
      dt->u_exp[cnt] = e;
      dt->u_s0[cnt] = -1;
      dt->u_s1[cnt] = i;
      dt->u_s2[cnt] = m2;
      cnt++;
    }
  }
  #pragma unroll
  for (int i = 16; i < 24; i++) {
    int e = s[i];
    if (e >= 0) {
      dt->u_exp[cnt] = e;
      dt->u_s0[cnt] = -1;
      dt->u_s1[cnt] = -1;
      dt->u_s2[cnt] = i;
      cnt++;
    }
  }
  dt->u_cnt = cnt;
}

static inline DEVICE_FN void dequant32_iq3xxs(
    const unsigned char* blk_ptr, int t, const u2_a4* lds_lut,
    h2_t w_h2[16], float* out_scale) {
  unsigned short d_bits = *((const unsigned short*)(blk_ptr));
  u2_a2 qs = *((const u2_a2*)(blk_ptr + 2 + t * 8));
  unsigned int sc_word = *((const u1_a2*)(blk_ptr + 66 + t * 4));
  *out_scale = (float)(__builtin_bit_cast(half, d_bits)) * ((float)(sc_word >> 28) + 0.5f) * 32.0f;
  #pragma unroll
  for (int g = 0; g < 4; g++) {
    unsigned int idx7 = (sc_word >> (g * 7)) & 127u;
    unsigned int p = idx7 ^ (idx7 >> 4);
    p ^= (p >> 2);
    unsigned int signs8 = idx7 | (((p ^ (p >> 1)) & 1u) << 7);
    unsigned int qw = (g < 2) ? qs.x : qs.y;
    unsigned int sh = (g & 1) * 16;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
      unsigned int byte_idx = (qw >> (sh + j * 8)) & 255u;
      u2_a4 gv = lds_lut[byte_idx];
      unsigned int s4 = signs8 >> (j * 4);
      unsigned int s2 = s4 >> 2;
      w_h2[g * 4 + j * 2]     = gv.x ^ (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
      w_h2[g * 4 + j * 2 + 1] = gv.y ^ (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
    }
  }
}

static inline DEVICE_FN float dot32_h2_x(const h2_t w_h2[16], const h2_t* x_ptr, float scale) {
  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    a0 = fdot2_u32(w_h2[i],     x_ptr[i],     a0);
    a1 = fdot2_u32(w_h2[i + 8], x_ptr[i + 8], a1);
  }
  return (a0 + a1) * scale;
}

static inline DEVICE_FN void dequant32_iq3s(
    const unsigned char* blk_ptr, int t, const unsigned int* lds_lut512,
    unsigned int q4[8], float* out_scale, float* out_bias) {
  unsigned short d_bits = *((const unsigned short*)(blk_ptr));
  u2_a2 qs = *((const u2_a2*)(blk_ptr + 2 + t * 8));
  unsigned char qh_byte = blk_ptr[66 + t];
  unsigned int signs = *((const u1_a2*)(blk_ptr + 74 + t * 4));
  unsigned char sc_byte = blk_ptr[106 + (t >> 1)];
  unsigned int sc4 = (sc_byte >> ((t & 1) * 4)) & 15u;
  float sc = (float)(__builtin_bit_cast(half, d_bits)) * (float)(1u + (sc4 << 1));
  *out_scale = sc;
  *out_bias = -1152.0f * sc;
  #pragma unroll
  for (int k = 0; k < 8; k++) {
    unsigned int qw = (k < 4) ? qs.x : qs.y;
    unsigned int b = (qw >> ((k & 3) * 8)) & 255u;
    unsigned int idx9 = b | ((((unsigned int)qh_byte >> k) & 1u) << 8);
    unsigned int gv = lds_lut512[idx9];
    unsigned int sm = (((signs >> (k * 4)) & 15u) * 2113665u) & 16843009u;
    q4[k] = ((gv ^ (sm * 255u)) + sm) ^ 2155905152u;
  }
}

static inline DEVICE_FN void dequant32_iq4xs(
    const unsigned char* blk_ptr, int t,
    unsigned int q4[8], float* out_scale, float* out_bias) {
  u2_a4 hdr = *((const u2_a4*)(blk_ptr));
  unsigned short d_bits = (unsigned short)(hdr.x & 0xFFFFu);
  unsigned int scales_h = (hdr.x >> 16);
  unsigned int scales_l = hdr.y;
  int sc6 = (int)(((scales_l >> (t * 4)) & 15u) | (((scales_h >> (t * 2)) & 3u) << 4)) - 32;
  float sc = (float)(__builtin_bit_cast(half, d_bits)) * (float)sc6;
  *out_scale = sc;
  *out_bias = -1152.0f * sc;
  u4_a4 qs = *((const u4_a4*)(blk_ptr + 8 + t * 16));
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    unsigned int lo = qs[i];
    unsigned int lo_m = lo & 0x07070707u;
    q4[i] = __builtin_amdgcn_perm(
      __builtin_amdgcn_perm(4057580981u, 2795081089u, lo_m),
      __builtin_amdgcn_perm(1986682191u, 1059919873u, lo_m),
      50462976u | ((lo & 0x08080808u) >> 1));
    unsigned int hi = lo >> 4;
    unsigned int hi_m = hi & 0x07070707u;
    q4[i + 4] = __builtin_amdgcn_perm(
      __builtin_amdgcn_perm(4057580981u, 2795081089u, hi_m),
      __builtin_amdgcn_perm(1986682191u, 1059919873u, hi_m),
      50462976u | ((hi & 0x08080808u) >> 1));
  }
}

static inline DEVICE_FN void dequant32_q4k(
    const unsigned char* blk_ptr, int t,
    unsigned int q4[8], float* out_scale, float* out_bias) {
  u4_a4 hdr = *((const u4_a4*)(blk_ptr));
  unsigned short d_bits = (unsigned short)(hdr[0] & 0xFFFFu);
  unsigned short dmin_bits = (unsigned short)(hdr[0] >> 16);
  unsigned int sc_sh = (unsigned int)((t & 3) * 8);
  unsigned int sc6, mn6;
  if (t < 4) {
    sc6 = (hdr[1] >> sc_sh) & 63u;
    mn6 = (hdr[2] >> sc_sh) & 63u;
  } else {
    sc6 = ((hdr[3] >> sc_sh) & 15u) | ((((hdr[1] >> sc_sh) & 255u) >> 6) << 4);
    mn6 = (((hdr[3] >> sc_sh) & 255u) >> 4) | ((((hdr[2] >> sc_sh) & 255u) >> 6) << 4);
  }
  float s = (float)(__builtin_bit_cast(half, d_bits)) * (float)sc6;
  float b = -((float)(__builtin_bit_cast(half, dmin_bits)) * (float)mn6 + 1024.0f * s);
  *out_scale = s;
  *out_bias = b;

  // Scalar rb[4] avoids LLVM 21 ext_vector_type element-bitcast miscompile in update_dpp!
  int chunk = t >> 1;
  int hi = t & 1;
  unsigned int rb[4];
  *((u4_a4*)rb) = *((const u4_a4*)(blk_ptr + 16 + chunk * 32 + hi * 16));
  unsigned int r0 = rb[0], r1 = rb[1], r2 = rb[2], r3 = rb[3];
  unsigned int p0 = (unsigned int)__builtin_amdgcn_update_dpp(0, (int)r0, 353, 15, 15, true);
  unsigned int p1 = (unsigned int)__builtin_amdgcn_update_dpp(0, (int)r1, 353, 15, 15, true);
  unsigned int p2 = (unsigned int)__builtin_amdgcn_update_dpp(0, (int)r2, 353, 15, 15, true);
  unsigned int p3 = (unsigned int)__builtin_amdgcn_update_dpp(0, (int)r3, 353, 15, 15, true);
  unsigned int sh = (unsigned int)(hi * 4);
  q4[0] = ((hi ? p0 : r0) >> sh) & 0x0F0F0F0Fu;
  q4[1] = ((hi ? p1 : r1) >> sh) & 0x0F0F0F0Fu;
  q4[2] = ((hi ? p2 : r2) >> sh) & 0x0F0F0F0Fu;
  q4[3] = ((hi ? p3 : r3) >> sh) & 0x0F0F0F0Fu;
  q4[4] = ((hi ? r0 : p0) >> sh) & 0x0F0F0F0Fu;
  q4[5] = ((hi ? r1 : p1) >> sh) & 0x0F0F0F0Fu;
  q4[6] = ((hi ? r2 : p2) >> sh) & 0x0F0F0F0Fu;
  q4[7] = ((hi ? r3 : p3) >> sh) & 0x0F0F0F0Fu;
}

static inline DEVICE_FN float dot32_q4_x(
    const unsigned int q4[8], const h2_t* x_ptr, float xsum, float scale, float bias) {
  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    unsigned int w0 = q4[i];
    unsigned int w1 = q4[i + 4];
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w0, 0x05010500u), x_ptr[2*i],     a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w0, 0x05030502u), x_ptr[2*i + 1], a0);
    a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w1, 0x05010500u), x_ptr[2*i + 8], a1);
    a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w1, 0x05030502u), x_ptr[2*i + 9], a1);
  }
  return (a0 + a1) * scale + bias * xsum;
}
"""

# =============================================================================
# Kernel Source Generators (Cached per specialization!)
# =============================================================================
@functools.cache
def _gen_fused_gu_swiglu(
  qtype: int, n_slots: int, out_features: int = 512, in_features: int = 2048,
  out_fp16: bool = True, y_slices: int = 4, rows_per_wave: int = 1, packed_route: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  assert in_features == 2048 and out_features % (8 * rows_per_wave) == 0
  qname, bpb, _ = _MOE_GU_QTYPES[qtype]
  row_bytes = (in_features // 256) * bpb
  exp_bytes = out_features * row_bytes
  waves_per_wg = 8
  n_wg_x = out_features // (waves_per_wg * rows_per_wave)
  kname = f"rdna3_moe_gu_{qname}_{'f16' if out_fp16 else 'f32'}_s{n_slots}_y{y_slices}_r{rows_per_wave}{'_pk' if packed_route else ''}"
  out_ctype = "half" if out_fp16 else "float"
  store_expr = "(half)(fast_silu(g) * uv)" if out_fp16 else "(fast_silu(g) * uv)"

  if qtype == 18:
    lut_decl = "SHARED_MEM u2_a4 lds_lut[256];"
    lut_load = """
  {
    unsigned int v = lut[tid];
    lds_lut[tid].x = pack_f2_h2((float)(v & 255u) * 0.015625f, (float)((v >> 8) & 255u) * 0.015625f);
    lds_lut[tid].y = pack_f2_h2((float)((v >> 16) & 255u) * 0.015625f, (float)((v >> 24) & 255u) * 0.015625f);
  }"""
    need_xsum = False
    dequant_dot_code = """
        h2_t wh2[16]; float sc;
        dequant32_iq3xxs(ptr, t, lds_lut, wh2, &sc);
        if (s0 >= 0) acc0 += dot32_h2_x(wh2, sx0, sc);
        if (s1 >= 0) acc1 += dot32_h2_x(wh2, sx1, sc);
        if (s2 >= 0) acc2 += dot32_h2_x(wh2, sx2, sc);"""
  elif qtype == 21:
    lut_decl = "SHARED_MEM unsigned int lds_lut[512];"
    lut_load = """
  lds_lut[tid] = lut[tid];
  lds_lut[tid + 256] = lut[tid + 256];"""
    need_xsum = True
    dequant_dot_code = """
        unsigned int q4[8]; float sc, bi;
        dequant32_iq3s(ptr, t, lds_lut, q4, &sc, &bi);
        if (s0 >= 0) acc0 += dot32_q4_x(q4, sx0, xsum0, sc, bi);
        if (s1 >= 0) acc1 += dot32_q4_x(q4, sx1, xsum1, sc, bi);
        if (s2 >= 0) acc2 += dot32_q4_x(q4, sx2, xsum2, sc, bi);"""
  elif qtype == 23:
    lut_decl = ""
    lut_load = ""
    need_xsum = True
    dequant_dot_code = """
        unsigned int q4[8]; float sc, bi;
        dequant32_iq4xs(ptr, t, q4, &sc, &bi);
        if (s0 >= 0) acc0 += dot32_q4_x(q4, sx0, xsum0, sc, bi);
        if (s1 >= 0) acc1 += dot32_q4_x(q4, sx1, xsum1, sc, bi);
        if (s2 >= 0) acc2 += dot32_q4_x(q4, sx2, xsum2, sc, bi);"""
  else:
    lut_decl = ""
    lut_load = ""
    need_xsum = True
    dequant_dot_code = """
        unsigned int q4[8]; float sc, bi;
        dequant32_q4k(ptr, t, q4, &sc, &bi);
        if (s0 >= 0) acc0 += dot32_q4_x(q4, sx0, xsum0, sc, bi);
        if (s1 >= 0) acc1 += dot32_q4_x(q4, sx1, xsum1, sc, bi);
        if (s2 >= 0) acc2 += dot32_q4_x(q4, sx2, xsum2, sc, bi);"""

  xsum_prep = ""
  if need_xsum:
    xsum_prep = """
  float xsum_h0[3], xsum_h1[3];
  #pragma unroll
  for (int tk = 0; tk < 3; tk++) {
    float s0_tmp = 0.0f, s1_tmp = 0.0f;
    const h2_t* p0 = &sx[tk * 1024 + lane * 16];
    const h2_t* p1 = p0 + 512;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
      s0_tmp = fdot2_u32(0x3c003c00u, p0[i], s0_tmp);
      s1_tmp = fdot2_u32(0x3c003c00u, p1[i], s1_tmp);
    }
    xsum_h0[tk] = s0_tmp;
    xsum_h1[tk] = s1_tmp;
  }"""

  def make_proj_pass(w_name: str, a0: str, a1: str, a2: str) -> str:
    xsum_bind = """
      float xsum0 = (kh == 0) ? xsum_h0[0] : xsum_h1[0];
      float xsum1 = (kh == 0) ? xsum_h0[1] : xsum_h1[1];
      float xsum2 = (kh == 0) ? xsum_h0[2] : xsum_h1[2];""" if need_xsum else ""
    code = dequant_dot_code.replace("acc0", a0).replace("acc1", a1).replace("acc2", a2)
    return f"""
      {{
        const unsigned char* base_ptr = {w_name} + (size_t)exp_id * {exp_bytes}u + (size_t)row * {row_bytes}u;
        #pragma unroll
        for (int kh = 0; kh < 2; kh++) {{
          const unsigned char* ptr = base_ptr + (unsigned int)(kh * {4 * bpb} + blk0 * {bpb});
          const h2_t* sx0 = &sx[0 * 1024 + kh * 512 + lane * 16];
          const h2_t* sx1 = &sx[1 * 1024 + kh * 512 + lane * 16];
          const h2_t* sx2 = &sx[2 * 1024 + kh * 512 + lane * 16];{xsum_bind}{code}
        }}
      }}"""

  row_loop_hdr = f"for (int ri = 0; ri < {rows_per_wave}; ri++) {{ int row = row_base + ri;" if rows_per_wave > 1 else "{ int row = row_base;"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    {out_ctype}* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const float* __restrict__ x,
    {"const unsigned int* __restrict__ rr," if packed_route else "const int* __restrict__ sel,"}
    const unsigned int* __restrict__ lut) {{
  {"const int* __restrict__ sel = (const int* __restrict__)rr;" if packed_route else ""}
  SHARED_MEM DedupTable dt;
  SHARED_MEM h2_t sx[3 * 1024];
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  if (tid == 0) dedup_sel24_thread0(sel, {n_slots}, &dt);

  #pragma unroll
  for (int i = 0; i < 6; i++) {{
    int idx4 = i * 256 + tid;
    float4 v = *((const float4*)(x + idx4 * 4));
    sx[idx4 * 2]     = pack_f2_h2(v.x, v.y);
    sx[idx4 * 2 + 1] = pack_f2_h2(v.z, v.w);
  }}
  {lut_load}
  WG_BARRIER();

  int U = WAVE_UNIFORM(dt.u_cnt);
  if (gidx1 >= U) return;

  int row_base = (gidx0 * {waves_per_wg} + wave) * {rows_per_wave};
  int t = lane & 7;
  int blk0 = lane >> 3;
  {xsum_prep}

  for (int u = gidx1; u < U; u += {y_slices}) {{
    int exp_id = WAVE_UNIFORM(dt.u_exp[u]);
    int s0 = WAVE_UNIFORM(dt.u_s0[u]);
    int s1 = WAVE_UNIFORM(dt.u_s1[u]);
    int s2 = WAVE_UNIFORM(dt.u_s2[u]);

    {row_loop_hdr}
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
      {make_proj_pass("W_gate", "g0", "g1", "g2")}
      {make_proj_pass("W_up",   "u0", "u1", "u2")}

      if (s0 >= 0) {{
        float g = wave32_sum(g0), uv = wave32_sum(u0);
        if (lane == 0) out_act[s0 * {out_features} + row] = {store_expr};
      }}
      if (s1 >= 0) {{
        float g = wave32_sum(g1), uv = wave32_sum(u1);
        if (lane == 0) out_act[s1 * {out_features} + row] = {store_expr};
      }}
      if (s2 >= 0) {{
        float g = wave32_sum(g2), uv = wave32_sum(u2);
        if (lane == 0) out_act[s2 * {out_features} + row] = {store_expr};
      }}
    }}
  }}
}}
"""
  return _HIP_MOE_HELPERS + body, (n_wg_x, y_slices, 1), (32, waves_per_wg, 1), kname


@functools.cache
def _gen_fused_down_reduce(
  qtype: int, n_slots: int, out_features: int = 2048, in_features: int = 512,
  in_fp16: bool = True, waves_per_wg: int = 4, packed_route: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  assert in_features == 512 and out_features % (waves_per_wg * 2) == 0 and waves_per_wg in (4, 8)
  qname, bpb, _ = _MOE_DN_QTYPES[qtype]
  row_bytes = (in_features // 256) * bpb
  exp_bytes = out_features * row_bytes
  rows_per_wg = waves_per_wg * 2
  n_wg_x = out_features // rows_per_wg
  threads_per_wg = 32 * waves_per_wg
  kname = f"rdna3_moe_dn_{qname}_{'f16' if in_fp16 else 'f32'}_s{n_slots}_w{waves_per_wg}{'_pk' if packed_route else ''}"
  act_ctype = "half" if in_fp16 else "float"

  if qtype == 21:
    lut_decl = "SHARED_MEM unsigned int lds_lut[512];"
    iters_lut = 512 // threads_per_wg
    lut_load = f"""
  #pragma unroll
  for (int i = 0; i < {iters_lut}; i++) lds_lut[i * {threads_per_wg} + tid] = lut[i * {threads_per_wg} + tid];"""
    dequant_code = "unsigned int q4[8]; float sc, bi; dequant32_iq3s(ptr, t, lds_lut, q4, &sc, &bi);"
  elif qtype == 23:
    lut_decl = ""
    lut_load = ""
    dequant_code = "unsigned int q4[8]; float sc, bi; dequant32_iq4xs(ptr, t, q4, &sc, &bi);"
  else:
    lut_decl = ""
    lut_load = ""
    dequant_code = "unsigned int q4[8]; float sc, bi; dequant32_q4k(ptr, t, q4, &sc, &bi);"

  if in_fp16:
    load_act_dot = """
static inline DEVICE_FN float load_act32_and_dot(
    const unsigned int q4[8], const half* __restrict__ act_slot, int lane16, float sc, float bi) {
  h2_t xh[16];
  const u4_a4* p = (const u4_a4*)(act_slot + lane16 * 32);
  u4_a4 v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
  xh[0]=v0[0]; xh[1]=v0[1]; xh[2]=v0[2]; xh[3]=v0[3];
  xh[4]=v1[0]; xh[5]=v1[1]; xh[6]=v1[2]; xh[7]=v1[3];
  xh[8]=v2[0]; xh[9]=v2[1]; xh[10]=v2[2]; xh[11]=v2[3];
  xh[12]=v3[0]; xh[13]=v3[1]; xh[14]=v3[2]; xh[15]=v3[3];
  float xs = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; i++) xs = fdot2_u32(0x3c003c00u, xh[i], xs);
  return dot32_q4_x(q4, xh, xs, sc, bi);
}"""
  else:
    load_act_dot = """
static inline DEVICE_FN float load_act32_and_dot(
    const unsigned int q4[8], const float* __restrict__ act_slot, int lane16, float sc, float bi) {
  h2_t xh[16];
  float xs = 0.0f;
  const float* p = act_slot + lane16 * 32;
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    float4 v = *((const float4*)(p + i * 4));
    h2_t h0 = pack_f2_h2(v.x, v.y);
    h2_t h1 = pack_f2_h2(v.z, v.w);
    xh[2*i] = h0; xh[2*i + 1] = h1;
    xs = fdot2_u32(0x3c003c00u, h0, fdot2_u32(0x3c003c00u, h1, xs));
  }
  return dot32_q4_x(q4, xh, xs, sc, bi);
}"""

  body = f"""
{load_act_dot}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {threads_per_wg}))) {kname}(
    float* __restrict__ out,
    const unsigned char* __restrict__ W_down,
    const {act_ctype}* __restrict__ act,
    {"const unsigned int* __restrict__ rr," if packed_route else "const int* __restrict__ sel,\n    const float* __restrict__ probs,"}
    const unsigned int* __restrict__ lut) {{
  {"const int* __restrict__ sel = (const int* __restrict__)rr;\n  const float* __restrict__ probs = (const float* __restrict__)(rr + 24);" if packed_route else ""}
  SHARED_MEM DedupTable dt;
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  if (tid == 0) dedup_sel24_thread0(sel, {n_slots}, &dt);
  {lut_load}
  WG_BARRIER();

  int half_w = lane >> 4;
  int lane16 = lane & 15;
  int blk    = lane16 >> 3;
  int t      = lane16 & 7;
  int row    = gidx0 * {rows_per_wg} + wave * 2 + half_w;

  int U = WAVE_UNIFORM(dt.u_cnt);
  float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f;

  unsigned int row_blk_off = (unsigned int)(row * {row_bytes} + blk * {bpb});
  for (int u = 0; u < U; u++) {{
    int exp_id = WAVE_UNIFORM(dt.u_exp[u]);
    int s0 = WAVE_UNIFORM(dt.u_s0[u]);
    int s1 = WAVE_UNIFORM(dt.u_s1[u]);
    int s2 = WAVE_UNIFORM(dt.u_s2[u]);

    const unsigned char* ptr = W_down + (size_t)exp_id * {exp_bytes}u + row_blk_off;
    {dequant_code}

    if (s0 >= 0) {{
      float p0 = probs[s0];
      out0 += p0 * load_act32_and_dot(q4, act + s0 * {in_features}, lane16, sc, bi);
    }}
    if (s1 >= 0) {{
      float p1 = probs[s1];
      out1 += p1 * load_act32_and_dot(q4, act + s1 * {in_features}, lane16, sc, bi);
    }}
    if (s2 >= 0) {{
      float p2 = probs[s2];
      out2 += p2 * load_act32_and_dot(q4, act + s2 * {in_features}, lane16, sc, bi);
    }}
  }}

  float r0 = halfwave16_sum(out0);
  float r1 = halfwave16_sum(out1);
  float r2 = halfwave16_sum(out2);
  if (lane16 == 0) {{
    out[0 * {out_features} + row] = r0;
    out[1 * {out_features} + row] = r1;
    out[2 * {out_features} + row] = r2;
  }}
}}
"""
  return _HIP_MOE_HELPERS + body, (n_wg_x, 1, 1), (32, waves_per_wg, 1), kname



_HIP_MOE_TN_HELPERS = r"""
static inline DEVICE_FN float dot32_h2_x_b128(const h2_t w_h2[16], const h2_t* x_ptr, float scale) {
  const u4_a4* xp = (const u4_a4*)x_ptr;
  u4_a4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
  float a0 = 0.0f, a1 = 0.0f;
  a0 = fdot2_u32(w_h2[0],  x0[0], a0); a1 = fdot2_u32(w_h2[8],  x2[0], a1);
  a0 = fdot2_u32(w_h2[1],  x0[1], a0); a1 = fdot2_u32(w_h2[9],  x2[1], a1);
  a0 = fdot2_u32(w_h2[2],  x0[2], a0); a1 = fdot2_u32(w_h2[10], x2[2], a1);
  a0 = fdot2_u32(w_h2[3],  x0[3], a0); a1 = fdot2_u32(w_h2[11], x2[3], a1);
  a0 = fdot2_u32(w_h2[4],  x1[0], a0); a1 = fdot2_u32(w_h2[12], x3[0], a1);
  a0 = fdot2_u32(w_h2[5],  x1[1], a0); a1 = fdot2_u32(w_h2[13], x3[1], a1);
  a0 = fdot2_u32(w_h2[6],  x1[2], a0); a1 = fdot2_u32(w_h2[14], x3[2], a1);
  a0 = fdot2_u32(w_h2[7],  x1[3], a0); a1 = fdot2_u32(w_h2[15], x3[3], a1);
  return (a0 + a1) * scale;
}

static inline DEVICE_FN float dot32_q4_x_b128(
    const unsigned int q4[8], const h2_t* x_ptr, float xsum, float scale, float bias) {
  const u4_a4* xp = (const u4_a4*)x_ptr;
  u4_a4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
  float a0 = 0.0f, a1 = 0.0f;
  a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[0], 0x05010500u), x0[0], a0);
  a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[0], 0x05030502u), x0[1], a0);
  a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[4], 0x05010500u), x2[0], a1);
  a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[4], 0x05030502u), x2[1], a1);
  a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[1], 0x05010500u), x0[2], a0);
  a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[1], 0x05030502u), x0[3], a0);
  a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[5], 0x05010500u), x2[2], a1);
  a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[5], 0x05030502u), x2[3], a1);
  a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[2], 0x05010500u), x1[0], a0);
  a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[2], 0x05030502u), x1[1], a0);
  a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[6], 0x05010500u), x3[0], a1);
  a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[6], 0x05030502u), x3[1], a1);
  a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[3], 0x05010500u), x1[2], a0);
  a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[3], 0x05030502u), x1[3], a0);
  a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[7], 0x05010500u), x3[2], a1);
  a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[7], 0x05030502u), x3[3], a1);
  return (a0 + a1) * scale + bias * xsum;
}

static inline DEVICE_FN float dot32_q4_x_lds_s4(
    const unsigned int q4[8], const h2_t* xh, float xsum, float scale, float bias) {
  const u4_a4* xp = (const u4_a4*)xh;
  float a0 = 0.0f;
  {
    u4_a4 x0 = xp[0];
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[0], 0x05010500u), x0[0], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[0], 0x05030502u), x0[1], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[1], 0x05010500u), x0[2], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[1], 0x05030502u), x0[3], a0);
  }
  {
    u4_a4 x1 = xp[1];
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[2], 0x05010500u), x1[0], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[2], 0x05030502u), x1[1], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[3], 0x05010500u), x1[2], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[3], 0x05030502u), x1[3], a0);
  }
  {
    u4_a4 x2 = xp[2];
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[4], 0x05010500u), x2[0], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[4], 0x05030502u), x2[1], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[5], 0x05010500u), x2[2], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[5], 0x05030502u), x2[3], a0);
  }
  {
    u4_a4 x3 = xp[3];
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[6], 0x05010500u), x3[0], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[6], 0x05030502u), x3[1], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[7], 0x05010500u), x3[2], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, q4[7], 0x05030502u), x3[3], a0);
  }
  return a0 * scale + bias * xsum;
}

struct RawIQ3XXS { unsigned int d; u2_a2 qs; unsigned int sc_word; };
static inline DEVICE_FN RawIQ3XXS load_raw_iq3xxs(const unsigned char* blk_ptr, int t) {
  RawIQ3XXS r;
  r.d       = *((const u1_a2*)(blk_ptr));
  r.qs      = *((const u2_a2*)(blk_ptr + 2 + t * 8));
  r.sc_word = *((const u1_a2*)(blk_ptr + 66 + t * 4));
  return r;
}
static inline DEVICE_FN void dequant_raw_iq3xxs(const RawIQ3XXS& r, const u2_a4* lds_lut, h2_t w_h2[16], float* out_scale) {
  unsigned int d32 = r.d;
  asm("" : "+v"(d32));
  *out_scale = (float)(__builtin_bit_cast(half, (unsigned short)(d32 & 0xFFFFu))) * ((float)(r.sc_word >> 28) + 0.5f) * 32.0f;
  #pragma unroll
  for (int g = 0; g < 4; g++) {
    unsigned int idx7 = (r.sc_word >> (g * 7)) & 127u;
    unsigned int signs8 = idx7 | (((unsigned int)__builtin_popcount(idx7) & 1u) << 7);
    unsigned int qw = (g < 2) ? r.qs.x : r.qs.y;
    unsigned int sh = (g & 1) * 16;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
      u2_a4 gv = lds_lut[(qw >> (sh + j * 8)) & 255u];
      unsigned int s4 = signs8 >> (j * 4);
      unsigned int s2 = s4 >> 2;
      w_h2[g * 4 + j * 2]     = gv.x ^ (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
      w_h2[g * 4 + j * 2 + 1] = gv.y ^ (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
    }
  }
}

struct RawIQ3S { unsigned int d; u2_a2 qs; unsigned int qh; unsigned int signs; unsigned int sc; };
static inline DEVICE_FN RawIQ3S load_raw_iq3s(const unsigned char* blk_ptr, int t) {
  RawIQ3S r;
  r.d     = *((const u1_a2*)(blk_ptr));
  r.qs    = *((const u2_a2*)(blk_ptr + 2 + t * 8));
  r.qh    = blk_ptr[66 + t];
  r.signs = *((const u1_a2*)(blk_ptr + 74 + t * 4));
  r.sc    = blk_ptr[106 + (t >> 1)];
  return r;
}
static inline DEVICE_FN void dequant_raw_iq3s(const RawIQ3S& r, int t, const unsigned int* lds_lut512, unsigned int q4[8], float* out_scale, float* out_bias) {
  unsigned int d32 = r.d;
  asm("" : "+v"(d32));
  unsigned int sc4 = (r.sc >> ((t & 1) * 4)) & 15u;
  float sc = (float)(__builtin_bit_cast(half, (unsigned short)(d32 & 0xFFFFu))) * (float)(1u + (sc4 << 1));
  *out_scale = sc; *out_bias = -1152.0f * sc;
  #pragma unroll
  for (int k = 0; k < 8; k++) {
    unsigned int qw = (k < 4) ? r.qs.x : r.qs.y;
    unsigned int b = (qw >> ((k & 3) * 8)) & 255u;
    unsigned int gv = lds_lut512[b | ((((unsigned int)r.qh >> k) & 1u) << 8)];
    unsigned int sm = (((r.signs >> (k * 4)) & 15u) * 2113665u) & 16843009u;
    q4[k] = ((gv ^ (sm * 255u)) + sm) ^ 2155905152u;
  }
}

struct RawIQ4XS { u2_a4 hdr; u4_a4 qs; };
static inline DEVICE_FN RawIQ4XS load_raw_iq4xs(const unsigned char* blk_ptr, int t) {
  RawIQ4XS r;
  r.hdr = *((const u2_a4*)(blk_ptr));
  r.qs  = *((const u4_a4*)(blk_ptr + 8 + t * 16));
  return r;
}
static inline DEVICE_FN void dequant_raw_iq4xs(const RawIQ4XS& r, int t, unsigned int q4[8], float* out_scale, float* out_bias) {
  unsigned short d_bits = (unsigned short)(r.hdr.x & 0xFFFFu);
  int sc6 = (int)(((r.hdr.y >> (t * 4)) & 15u) | ((((r.hdr.x >> 16) >> (t * 2)) & 3u) << 4)) - 32;
  float sc = (float)(__builtin_bit_cast(half, d_bits)) * (float)sc6;
  *out_scale = sc; *out_bias = -1152.0f * sc;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    unsigned int lo = r.qs[i], lo_m = lo & 0x07070707u;
    q4[i] = __builtin_amdgcn_perm(__builtin_amdgcn_perm(4057580981u, 2795081089u, lo_m), __builtin_amdgcn_perm(1986682191u, 1059919873u, lo_m), 50462976u | ((lo & 0x08080808u) >> 1));
    unsigned int hi = lo >> 4, hi_m = hi & 0x07070707u;
    q4[i + 4] = __builtin_amdgcn_perm(__builtin_amdgcn_perm(4057580981u, 2795081089u, hi_m), __builtin_amdgcn_perm(1986682191u, 1059919873u, hi_m), 50462976u | ((hi & 0x08080808u) >> 1));
  }
}

struct RawQ4K { u4_a4 hdr; unsigned int r0, r1, r2, r3; };
static inline DEVICE_FN RawQ4K load_raw_q4k(const unsigned char* blk_ptr, int t) {
  RawQ4K r;
  r.hdr = *((const u4_a4*)(blk_ptr));
  unsigned int rb[4];
  *((u4_a4*)rb) = *((const u4_a4*)(blk_ptr + 16 + (t >> 1) * 32 + (t & 1) * 16));
  r.r0 = rb[0]; r.r1 = rb[1]; r.r2 = rb[2]; r.r3 = rb[3];
  return r;
}
static inline DEVICE_FN void dequant_raw_q4k(const RawQ4K& r, int t, unsigned int q4[8], float* out_scale, float* out_bias) {
  unsigned short d_bits = (unsigned short)(r.hdr[0] & 0xFFFFu);
  unsigned short dmin_bits = (unsigned short)(r.hdr[0] >> 16);
  unsigned int sc_sh = (unsigned int)((t & 3) * 8);
  unsigned int sc6, mn6;
  if (t < 4) { sc6 = (r.hdr[1] >> sc_sh) & 63u; mn6 = (r.hdr[2] >> sc_sh) & 63u; }
  else { sc6 = ((r.hdr[3] >> sc_sh) & 15u) | ((((r.hdr[1] >> sc_sh) & 255u) >> 6) << 4); mn6 = (((r.hdr[3] >> sc_sh) & 255u) >> 4) | ((((r.hdr[2] >> sc_sh) & 255u) >> 6) << 4); }
  float s = (float)(__builtin_bit_cast(half, d_bits)) * (float)sc6;
  *out_scale = s; *out_bias = -((float)(__builtin_bit_cast(half, dmin_bits)) * (float)mn6 + 1024.0f * s);
  int hi = t & 1;
  unsigned int p0 = (unsigned int)__builtin_amdgcn_update_dpp(0, (int)r.r0, 353, 15, 15, true);
  unsigned int p1 = (unsigned int)__builtin_amdgcn_update_dpp(0, (int)r.r1, 353, 15, 15, true);
  unsigned int p2 = (unsigned int)__builtin_amdgcn_update_dpp(0, (int)r.r2, 353, 15, 15, true);
  unsigned int p3 = (unsigned int)__builtin_amdgcn_update_dpp(0, (int)r.r3, 353, 15, 15, true);
  unsigned int sh = (unsigned int)(hi * 4);
  q4[0] = ((hi ? p0 : r.r0) >> sh) & 0x0F0F0F0Fu; q4[1] = ((hi ? p1 : r.r1) >> sh) & 0x0F0F0F0Fu;
  q4[2] = ((hi ? p2 : r.r2) >> sh) & 0x0F0F0F0Fu; q4[3] = ((hi ? p3 : r.r3) >> sh) & 0x0F0F0F0Fu;
  q4[4] = ((hi ? r.r0 : p0) >> sh) & 0x0F0F0F0Fu; q4[5] = ((hi ? r.r1 : p1) >> sh) & 0x0F0F0F0Fu;
  q4[6] = ((hi ? r.r2 : p2) >> sh) & 0x0F0F0F0Fu; q4[7] = ((hi ? r.r3 : p3) >> sh) & 0x0F0F0F0Fu;
}
"""


def _gen_dedup_tn_helper(n_tok: int) -> str:
  n_slots_tot = n_tok * 8
  if n_tok == 4:
    # 1-Wave32 register-only parallel ballot dedup (~40 cycles instead of ~10,000 serial LDS cycles!)
    return """
struct DedupTableT4 {
  int u_exp[32];
  signed char u_s[4][32];
  int u_cnt;
};

static inline DEVICE_FN void dedup_sel_t4_wave0(const int* __restrict__ sel, int n_slots, int lane, DedupTableT4* dt) {
  int v = sel[lane];
  int e = (v >= 0 && v < n_slots) ? v : -1;
  if (__builtin_amdgcn_ballot_w32(e >= 0) == 0u) { if (lane == 0) dt->u_cnt = 0; return; }
  int tk = lane >> 3;
  int is_first = (e >= 0);
  int s0 = (tk == 0) ? lane : -1;
  int s1 = (tk == 1) ? lane : -1;
  int s2 = (tk == 2) ? lane : -1;
  int s3 = (tk == 3) ? lane : -1;
  #pragma unroll
  for (int j = 0; j < 32; j++) {
    int ej = __builtin_amdgcn_readlane(e, j);
    if (e >= 0 && ej == e) {
      int jtk = j >> 3;
      if (j < lane) is_first = 0;
      else if (jtk == 1 && s1 < 0) s1 = j;
      else if (jtk == 2 && s2 < 0) s2 = j;
      else if (jtk == 3 && s3 < 0) s3 = j;
    }
  }
  unsigned int mask = (unsigned int)__builtin_amdgcn_ballot_w32(is_first != 0);
  if (is_first) {
    unsigned int u = __builtin_amdgcn_mbcnt_lo(mask, 0u);
    dt->u_exp[u] = e;
    dt->u_s[0][u] = (signed char)s0; dt->u_s[1][u] = (signed char)s1; dt->u_s[2][u] = (signed char)s2; dt->u_s[3][u] = (signed char)s3;
  }
  if (lane == 0) dt->u_cnt = __builtin_popcount(mask);
}
"""
  # T in (5, 6, 7, 8): 2-pass Wave32 register-only parallel ballot dedup (slots 0..31 in e0, 32..n_slots_tot-1 in e1)!
  # Slot indices are in [-1, 63] -> signed char u_s saves 1.5 KB LDS!
  rem = n_slots_tot - 32
  s_type = "signed char"
  s_inits0 = "\n  ".join(f"int s0_{k} = (tk0 == {k}) ? lane : -1;" for k in range(min(4, n_tok))) + "\n  " + "\n  ".join(f"int s0_{k} = -1;" for k in range(4, n_tok))
  s_inits1 = "\n  ".join(f"int s1_{k} = (tk1 == {k}) ? (32 + lane) : -1;" for k in range(4, n_tok))
  s_upd0_a = " ".join(f"else if (jtk == {k} && s0_{k} < 0) s0_{k} = j;" for k in range(1, min(4, n_tok)))
  s_upd0_b = " ".join(f"else if (jtk == {k} && s0_{k} < 0) s0_{k} = 32 + j;" for k in range(4, n_tok))
  s_upd1_b = " ".join(f"else if (jtk == {k} && s1_{k} < 0) s1_{k} = 32 + j;" for k in range(5, n_tok))
  s_st0 = " ".join(f"dt->u_s[{k}][u] = ({s_type})s0_{k};" for k in range(n_tok))
  s_st1 = " ".join(f"dt->u_s[{k}][u] = ({s_type})-1;" for k in range(min(4, n_tok))) + " " + " ".join(f"dt->u_s[{k}][u] = ({s_type})s1_{k};" for k in range(4, n_tok))
  e1_load = f"int v1 = sel[32 + lane]; e1 = (v1 >= 0 && v1 < n_slots) ? v1 : -1;" if rem == 32 else f"if (lane < {rem}) {{ int v1 = sel[32 + lane]; e1 = (v1 >= 0 && v1 < n_slots) ? v1 : -1; }}"
  return f"""
struct DedupTableT{n_tok} {{
  int u_exp[{n_slots_tot}];
  {s_type} u_s[{n_tok}][{n_slots_tot}];
  int u_cnt;
}};

static inline DEVICE_FN void dedup_sel_t{n_tok}_wave0(const int* __restrict__ sel, int n_slots, int lane, DedupTableT{n_tok}* dt) {{
  int v0 = sel[lane];
  int e0 = (v0 >= 0 && v0 < n_slots) ? v0 : -1;
  int e1 = -1;
  {e1_load}
  if ((__builtin_amdgcn_ballot_w32(e0 >= 0) | __builtin_amdgcn_ballot_w32(e1 >= 0)) == 0u) {{ if (lane == 0) dt->u_cnt = 0; return; }}
  int tk0 = lane >> 3;
  int tk1 = (32 + lane) >> 3;
  int is_f0 = (e0 >= 0);
  int is_f1 = (e1 >= 0);
  {s_inits0}
  {s_inits1}
  #pragma unroll
  for (int j = 0; j < 32; j++) {{
    int ej = __builtin_amdgcn_readlane(e0, j);
    int jtk = j >> 3;
    if (e0 >= 0 && ej == e0) {{
      if (j < lane) is_f0 = 0;
      {s_upd0_a}
    }}
    if (e1 >= 0 && ej == e1) is_f1 = 0;
  }}
  #pragma unroll
  for (int j = 0; j < {rem}; j++) {{
    int ej = __builtin_amdgcn_readlane(e1, j);
    int jtk = (32 + j) >> 3;
    if (e0 >= 0 && ej == e0) {{
      if (0) {{}} {s_upd0_b}
    }}
    if (e1 >= 0 && ej == e1) {{
      if (j < lane) is_f1 = 0;
      {s_upd1_b}
    }}
  }}
  unsigned int m0 = (unsigned int)__builtin_amdgcn_ballot_w32(is_f0 != 0);
  unsigned int c0 = (unsigned int)__builtin_popcount(m0);
  if (is_f0) {{
    unsigned int u = __builtin_amdgcn_mbcnt_lo(m0, 0u);
    dt->u_exp[u] = e0;
    {s_st0}
  }}
  unsigned int m1 = (unsigned int)__builtin_amdgcn_ballot_w32(is_f1 != 0);
  if (is_f1) {{
    unsigned int u = c0 + __builtin_amdgcn_mbcnt_lo(m1, 0u);
    dt->u_exp[u] = e1;
    {s_st1}
  }}
  if (lane == 0) dt->u_cnt = (int)(c0 + (unsigned int)__builtin_popcount(m1));
}}
"""


@functools.cache
def _gen_fused_gu_swiglu_tn(
  n_tok: int, qtype: int, n_slots: int, out_features: int = 512, in_features: int = 2048,
  out_fp16: bool = True, y_slices: int = 4, rows_per_wave: int = 1, packed_route: bool = False,
  use_half_sx: bool | None = None, in_fp16: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  assert n_tok in (4, 5, 6, 7, 8) and in_features == 2048 and out_features % (8 * rows_per_wave) == 0
  qname, bpb, _ = _MOE_GU_QTYPES[qtype]
  row_bytes = (in_features // 256) * bpb
  exp_bytes = out_features * row_bytes
  waves_per_wg = 8
  n_wg_x = out_features // (waves_per_wg * rows_per_wave)
  default_half_sx = (y_slices >= 8) or (n_tok >= 7)
  half_sx = default_half_sx if use_half_sx is None else use_half_sx
  hsx_tag = "_8k" if (half_sx and not default_half_sx) else ("_16k" if (not half_sx and default_half_sx) else "")
  kname = f"rdna3_moe_gu_t{n_tok}_{qname}_{'f16' if out_fp16 else 'f32'}_s{n_slots}_y{y_slices}_r{rows_per_wave}{hsx_tag}{'_pk' if packed_route else ''}{'_if16' if in_fp16 else ''}"
  out_ctype = "half" if out_fp16 else "float"
  store_expr = "(half)(fast_silu(g) * uv)" if out_fp16 else "(fast_silu(g) * uv)"

  raw_t = {18: "RawIQ3XXS", 21: "RawIQ3S", 23: "RawIQ4XS", 12: "RawQ4K"}[qtype]
  ld_fn = {18: "load_raw_iq3xxs", 21: "load_raw_iq3s", 23: "load_raw_iq4xs", 12: "load_raw_q4k"}[qtype]
  if qtype == 18:
    lut_decl = "SHARED_MEM u2_a4 lds_lut[256];"
    lut_load = """
  {
    unsigned int v = lut[tid];
    lds_lut[tid].x = pack_f2_h2((float)(v & 255u) * 0.015625f, (float)((v >> 8) & 255u) * 0.015625f);
    lds_lut[tid].y = pack_f2_h2((float)((v >> 16) & 255u) * 0.015625f, (float)((v >> 24) & 255u) * 0.015625f);
  }"""
    need_xsum = False
    dq_stmt = "h2_t wh2[16]; float sc; dequant_raw_iq3xxs({raw}, lds_lut, wh2, &sc);"
    dot_h = lambda k, acc, sx_expr, xs_expr: f"if (s{k} >= 0) {acc} += dot32_h2_x_b128(wh2, {sx_expr}, sc);"
  elif qtype == 21:
    lut_decl = "SHARED_MEM unsigned int lds_lut[512];"
    lut_load = "lds_lut[tid] = lut[tid]; lds_lut[tid + 256] = lut[tid + 256];"
    need_xsum = True
    dq_stmt = "unsigned int q4[8]; float sc, bi; dequant_raw_iq3s({raw}, t, lds_lut, q4, &sc, &bi);"
    dot_h = lambda k, acc, sx_expr, xs_expr: f"if (s{k} >= 0) {acc} += dot32_q4_x_b128(q4, {sx_expr}, {xs_expr}, sc, bi);"
  elif qtype == 23:
    lut_decl = ""; lut_load = ""; need_xsum = True
    dq_stmt = "unsigned int q4[8]; float sc, bi; dequant_raw_iq4xs({raw}, t, q4, &sc, &bi);"
    dot_h = lambda k, acc, sx_expr, xs_expr: f"if (s{k} >= 0) {acc} += dot32_q4_x_b128(q4, {sx_expr}, {xs_expr}, sc, bi);"
  else:
    lut_decl = ""; lut_load = ""; need_xsum = True
    dq_stmt = "unsigned int q4[8]; float sc, bi; dequant_raw_q4k({raw}, t, q4, &sc, &bi);"
    dot_h = lambda k, acc, sx_expr, xs_expr: f"if (s{k} >= 0) {acc} += dot32_q4_x_b128(q4, {sx_expr}, {xs_expr}, sc, bi);"

  # Fast Path A (half_sx=True): 8..16 KB sx_h (kh=0 then kh=1) + fused DPP xsum + unrolled r2 ping-pong -> ZERO vmcnt(0) on weights & V <= 64!
  if half_sx or (use_half_sx is None and n_tok in (4, 6)):
    eff_r = 2 if (not packed_route and rows_per_wave == 1 and out_features == 512) else rows_per_wave
    eff_y = 8 if (not packed_route and rows_per_wave == 1 and out_features == 512) else y_slices
    eff_n_wg_x = out_features // (waves_per_wg * eff_r)
    single_u = (eff_y >= n_tok * 8)
    if n_tok == 4 and qtype != 21:
      wpe_attr = " __attribute__((amdgpu_waves_per_eu(16, 16)))"
    elif n_tok == 6 and qtype == 18:
      wpe_attr = " __attribute__((amdgpu_waves_per_eu(16, 16)))"
    elif n_tok >= 7 and qtype == 21:
      wpe_attr = ""
    else:
      wpe_attr = " __attribute__((amdgpu_waves_per_eu(12, 12)))"
    u_var = "gidx1" if single_u else "u"
    s_loads = "\n    ".join(f"int s{k} = WAVE_UNIFORM((int)dt.u_s[{k}][{u_var}]);" for k in range(n_tok))
    use_lds_xsum = need_xsum
    xsum_lds_decl = f"SHARED_MEM float xsum_lds[{n_tok}][32];" if use_lds_xsum else ""
    if use_lds_xsum:
      dpp_xsum_tail = lambda k, h0, h1: (
        f"float xs = fdot2_u32(0x3c003c00u, {h0}, fdot2_u32(0x3c003c00u, {h1}, 0.0f)); "
        f"xs += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, xs), 353, 15, 15, true)); "
        f"xs += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, xs), 354, 15, 15, true)); "
        f"xs += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, xs), 356, 15, 15, true)); "
        f"if ((tid & 7) == 0) xsum_lds[{k}][tid >> 3] = xs;"
      )
      x_active_loads = "\n      ".join(
        (f"if (s{k} >= 0) {{ u2_a4 vv = *((const u2_a4*)(((const h2_t*)x) + {k} * 1024 + kh * 512 + tid * 2)); *((u2_a4*)(&sx_h[{k} * 512 + tid * 2])) = vv; {dpp_xsum_tail(k, 'vv.x', 'vv.y')} }}"
         if in_fp16 else
         f"if (s{k} >= 0) {{ float4 v = *((const float4*)(x + {k} * 2048 + x_off)); h2_t h0 = pack_f2_h2(v.x, v.y), h1 = pack_f2_h2(v.z, v.w); sx_h[{k} * 512 + tid * 2] = h0; sx_h[{k} * 512 + tid * 2 + 1] = h1; {dpp_xsum_tail(k, 'h0', 'h1')} }}")
        for k in range(n_tok)
      )
      xs_arg = lambda k: f"xsum_lds[{k}][lane]"
    else:
      x_active_loads = "\n      ".join(
        (f"if (s{k} >= 0) {{ *((u2_a4*)(&sx_h[{k} * 512 + tid * 2])) = *((const u2_a4*)(((const h2_t*)x) + {k} * 1024 + kh * 512 + tid * 2)); }}"
         if in_fp16 else
         f"if (s{k} >= 0) {{ float4 v = *((const float4*)(x + {k} * 2048 + x_off)); sx_h[{k} * 512 + tid * 2] = pack_f2_h2(v.x, v.y); sx_h[{k} * 512 + tid * 2 + 1] = pack_f2_h2(v.z, v.w); }}")
        for k in range(n_tok)
      )
      xs_arg = lambda k: "0.0f"
    g_decls = ", ".join(f"g{k} = 0.0f" for k in range(n_tok))
    u_decls = ", ".join(f"u{k} = 0.0f" for k in range(n_tok))
    dot_h_s4 = (
      (lambda k, acc, sx_expr, xs_expr: f"if (s{k} >= 0) {acc} += dot32_h2_x_b128(wh2, {sx_expr}, sc);")
      if qtype == 18 else
      (lambda k, acc, sx_expr, xs_expr: f"if (s{k} >= 0) {acc} += dot32_q4_x_lds_s4(q4, {sx_expr}, {xs_expr}, sc, bi);")
    )
    def mk_dq(raw_name, acc_pfx):
      return "{ " + dq_stmt.format(raw=raw_name) + " " + " ".join(dot_h_s4(k, f"{acc_pfx}{k}", f"&sx_h[{k} * 512 + lane * 16]", xs_arg(k)) for k in range(n_tok)) + " }"
    def mk_red_g(ri_expr):
      return "\n          ".join(
        f"if (s{k} >= 0) {{ float g = wave32_sum(g{k}); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_expr}][0][{k}] = g; else acc_lds[wave][{ri_expr}][0][{k}] += g; }} }}"
        for k in range(n_tok)
      )
    def mk_red_u(ri_expr, row_expr):
      return "\n          ".join(
        f"if (s{k} >= 0) {{ float uv = wave32_sum(u{k}); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_expr}][1][{k}] = uv; else {{ float g = acc_lds[wave][{ri_expr}][0][{k}]; uv += acc_lds[wave][{ri_expr}][1][{k}]; out_act[s{k} * {out_features} + ({row_expr})] = {store_expr}; }} }} }}"
        for k in range(n_tok)
      )
    if eff_r == 2:
      row_compute = f"""
      size_t r1_off = r0_off + {row_bytes}u;
      {raw_t} u0_w = {ld_fn}(W_up + r0_off, t);
      __builtin_amdgcn_sched_barrier(0);
      {{
        float {g_decls};
        {mk_dq("g0_w", "g")}
        {mk_red_g("0")}
      }}
      {raw_t} g1_w = {ld_fn}(W_gate + r1_off, t);
      __builtin_amdgcn_sched_barrier(0);
      {{
        float {u_decls};
        {mk_dq("u0_w", "u")}
        {mk_red_u("0", "row_base")}
      }}
      {raw_t} u1_w = {ld_fn}(W_up + r1_off, t);
      __builtin_amdgcn_sched_barrier(0);
      {{
        float {g_decls};
        {mk_dq("g1_w", "g")}
        {mk_red_g("1")}
      }}
      {{
        float {u_decls};
        {mk_dq("u1_w", "u")}
        {mk_red_u("1", "row_base + 1")}
      }}"""
    else:
      row_compute = f"""
      #pragma nounroll
      for (int ri = 0; ri < {eff_r}; ri++) {{
        int row = row_base + ri;
        size_t ro = e_off + (size_t)row * {row_bytes}u + blk_off;
        {raw_t} nxt_u = {ld_fn}(W_up + ro, t);
        __builtin_amdgcn_sched_barrier(0);
        {{
          float {g_decls};
          {mk_dq("g0_w", "g")}
          {mk_red_g("ri")}
        }}
        if (ri + 1 < {eff_r}) {{
          g0_w = {ld_fn}(W_gate + ro + {row_bytes}u, t);
          __builtin_amdgcn_sched_barrier(0);
        }}
        {{
          float {u_decls};
          {mk_dq("nxt_u", "u")}
          {mk_red_u("ri", "row")}
        }}
      }}"""
    u_loop_open = "{" if single_u else f"for (int u = gidx1; u < U; u += {eff_y}) {{"
    u_tail_bar = "" if single_u else f"if (u + {eff_y} < U) WG_BARRIER();"
    body = _gen_dedup_tn_helper(n_tok) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))){wpe_attr} {kname}(
    {out_ctype}* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    {"const half* __restrict__ x," if in_fp16 else "const float* __restrict__ x,"}
    {"const unsigned int* __restrict__ rr," if packed_route else "const int* __restrict__ sel,"}
    const unsigned int* __restrict__ lut) {{
  {"const int* __restrict__ sel = (const int* __restrict__)rr;" if packed_route else ""}
  SHARED_MEM DedupTableT{n_tok} dt;
  SHARED_MEM h2_t sx_h[{n_tok} * 512];
  SHARED_MEM float acc_lds[8][{eff_r}][2][{n_tok}];
  {xsum_lds_decl}
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  if (wave == 0) dedup_sel_t{n_tok}_wave0(sel, {n_slots}, lane, &dt);
  WG_BARRIER();

  int U = WAVE_UNIFORM(dt.u_cnt);
  if (gidx1 >= U) return;

  {lut_load}
  int row_base = (gidx0 * {waves_per_wg} + wave) * {eff_r};
  int t = lane & 7;
  int blk0 = lane >> 3;

  {u_loop_open}
    int exp_id = WAVE_UNIFORM(dt.u_exp[{u_var}]);
    {s_loads}
    size_t e_off = (size_t)exp_id * {exp_bytes}u;

    #pragma nounroll
    for (int kh = 0; kh < 2; kh++) {{
      int x_off = kh * 1024 + tid * 4;
      {x_active_loads}
      unsigned int blk_off = (unsigned int)((kh * 4 + blk0) * {bpb});
      size_t r0_off = e_off + (size_t)row_base * {row_bytes}u + blk_off;
      __builtin_amdgcn_sched_barrier(0);
      {raw_t} g0_w = {ld_fn}(W_gate + r0_off, t);
      WG_BARRIER();
      {row_compute}
      if (kh == 0) WG_BARRIER();
    }}
    {u_tail_bar}
  }}
}}
"""
    return _HIP_MOE_HELPERS + _HIP_MOE_TN_HELPERS + body, (eff_n_wg_x, eff_y, 1), (32, waves_per_wg, 1), kname

  # Fast Path B (default for y_slices < 8 on dGPU & APU!):
  # Load 16 KB sx ONCE per WG (ZERO reload per expert!) + shared 1 KB xsum_lds[2][T][32] (parallel across waves 0..T-1!)
  # + continuous cross-half/cross-row/cross-expert 2-stage RawW software pipelining (ZERO exposed GDDR6 stalls!) + ds_load_b128!
  wpe_attr = " __attribute__((amdgpu_waves_per_eu(12, 12)))" if n_tok == 4 else ""
  xsum_decl = f"SHARED_MEM float xsum_lds[2][{n_tok}][32];" if need_xsum else ""
  xsum_prep = f"""
  if (wave < {n_tok}) {{
    float s0_tmp = 0.0f, s1_tmp = 0.0f;
    const u4_a4* p0 = (const u4_a4*)(&sx[wave * 1024 + lane * 16]);
    const u4_a4* p1 = (const u4_a4*)(&sx[wave * 1024 + 512 + lane * 16]);
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      u4_a4 a0 = p0[i], a1 = p1[i];
      s0_tmp = fdot2_u32(0x3c003c00u, a0[0], fdot2_u32(0x3c003c00u, a0[1], fdot2_u32(0x3c003c00u, a0[2], fdot2_u32(0x3c003c00u, a0[3], s0_tmp))));
      s1_tmp = fdot2_u32(0x3c003c00u, a1[0], fdot2_u32(0x3c003c00u, a1[1], fdot2_u32(0x3c003c00u, a1[2], fdot2_u32(0x3c003c00u, a1[3], s1_tmp))));
    }}
    xsum_lds[0][wave][lane] = s0_tmp;
    xsum_lds[1][wave][lane] = s1_tmp;
  }}
  WG_BARRIER();""" if need_xsum else ""

  def _dq_b(raw_v, acc, kh):
    return "{ " + dq_stmt.format(raw=raw_v) + " " + " ".join(
      dot_h(k, f"{acc}{k}", f"&sx[{k} * 1024 + {kh} * 512 + lane * 16]", f"xsum_lds[{kh}][{k}][lane]")
      for k in range(n_tok)
    ) + " }"

  s_loads = "\n    ".join(f"int s{k} = WAVE_UNIFORM((int)dt.u_s[{k}][u]);" for k in range(n_tok))
  g_decls = ", ".join(f"g{k} = 0.0f" for k in range(n_tok))
  u_decls = ", ".join(f"u{k} = 0.0f" for k in range(n_tok))
  epilogue = "\n      ".join(
    f"if (s{k} >= 0) {{ float g = wave32_sum(g{k}), uv = wave32_sum(u{k}); if (lane == 0) out_act[s{k} * {out_features} + row] = {store_expr}; }}"
    for k in range(n_tok)
  )
  x_load_iters = n_tok * 2
  body = _gen_dedup_tn_helper(n_tok) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))){wpe_attr} {kname}(
    {out_ctype}* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    {"const half* __restrict__ x," if in_fp16 else "const float* __restrict__ x,"}
    {"const unsigned int* __restrict__ rr," if packed_route else "const int* __restrict__ sel,"}
    const unsigned int* __restrict__ lut) {{
  {"const int* __restrict__ sel = (const int* __restrict__)rr;" if packed_route else ""}
  SHARED_MEM DedupTableT{n_tok} dt;
  SHARED_MEM h2_t sx[{n_tok} * 1024];
  {xsum_decl}
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  if (wave == 0) dedup_sel_t{n_tok}_wave0(sel, {n_slots}, lane, &dt);
  WG_BARRIER();

  int U = WAVE_UNIFORM(dt.u_cnt);
  if (gidx1 >= U) return;

  {("#pragma unroll\n  for (int i = 0; i < " + str(n_tok) + "; i++) { int idx4 = i * 256 + tid; *((u4_a4*)(&sx[idx4 * 4])) = *((const u4_a4*)(((const h2_t*)x) + idx4 * 4)); }") if in_fp16 else ("#pragma unroll\n  for (int i = 0; i < " + str(x_load_iters) + "; i++) { int idx4 = i * 256 + tid; float4 v = *((const float4*)(x + idx4 * 4)); sx[idx4 * 2] = pack_f2_h2(v.x, v.y); sx[idx4 * 2 + 1] = pack_f2_h2(v.z, v.w); }")}
  {lut_load}

  int row_base = (gidx0 * {waves_per_wg} + wave) * {rows_per_wave};
  int t = lane & 7;
  int blk0 = lane >> 3;
  unsigned int b0_off = (unsigned int)(blk0 * {bpb});
  unsigned int b1_off = (unsigned int)((4 + blk0) * {bpb});
  int e0 = WAVE_UNIFORM(dt.u_exp[gidx1]);
  size_t ro_cur = (size_t)e0 * {exp_bytes}u + (size_t)row_base * {row_bytes}u;
  {raw_t} cur = {ld_fn}(W_gate + ro_cur + b0_off, t);
  WG_BARRIER();
  {xsum_prep}

  #pragma nounroll
  for (int u = gidx1; u < U; u += {y_slices}) {{
    {s_loads}
    #pragma nounroll
    for (int ri = 0; ri < {rows_per_wave}; ri++) {{
      int row = row_base + ri;
      float {g_decls};
      float {u_decls};
      {raw_t} nxt = {ld_fn}(W_up + ro_cur + b0_off, t);
      {_dq_b("cur", "g", 0)}
      cur = {ld_fn}(W_gate + ro_cur + b1_off, t);
      {_dq_b("nxt", "u", 0)}
      nxt = {ld_fn}(W_up + ro_cur + b1_off, t);
      {_dq_b("cur", "g", 1)}
      if (ri + 1 < {rows_per_wave}) {{
        ro_cur += {row_bytes}u;
        cur = {ld_fn}(W_gate + ro_cur + b0_off, t);
      }} else if (u + {y_slices} < U) {{
        int e_nxt = WAVE_UNIFORM(dt.u_exp[u + {y_slices}]);
        ro_cur = (size_t)e_nxt * {exp_bytes}u + (size_t)row_base * {row_bytes}u;
        cur = {ld_fn}(W_gate + ro_cur + b0_off, t);
      }}
      {_dq_b("nxt", "u", 1)}
      {epilogue}
    }}
  }}
}}
"""
  return _HIP_MOE_HELPERS + _HIP_MOE_TN_HELPERS + body, (n_wg_x, y_slices, 1), (32, waves_per_wg, 1), kname



@functools.cache
def _gen_prep_x_h2_tn(n_tok: int, with_xsum: bool = True, with_dep: bool = False) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Convert x (T, 2048) f32 -> x_h2 (T, 1024) u32 (L0-resident f16 pairs) + optional xsum (T, 2, 32) f32.
  Widened across 28 CUs: Grid=(16, T, 1) for with_xsum=False (64..128 WGs, 1 float4/lane!),
  Grid=(8, T, 1) for with_xsum=True (32..64 WGs, 4 lanes/xsum via 2-step DPP quad-sum, 0 LDS, 0 barriers!)."""
  assert n_tok in (4, 5, 6, 7, 8)
  dep_suf = "_d" if with_dep else ""
  dep_arg = ",\n    const int* __restrict__ _dep" if with_dep else ""
  if not with_xsum:
    kname = f"rdna3_moe_prep_xh2_w16_t{n_tok}{dep_suf}"
    src = _HIP_MOE_HELPERS + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    h2_t* __restrict__ out_h2,
    const float* __restrict__ x{dep_arg}) {{
  int gidx0 = (int)__ockl_get_group_id(0);
  int tok   = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int elem4 = gidx0 * 32 + lane;
  float4 v = *((const float4*)(x + tok * 2048 + elem4 * 4));
  u2_a4 h2p;
  h2p.x = pack_f2_h2(v.x, v.y);
  h2p.y = pack_f2_h2(v.z, v.w);
  *((u2_a4*)(out_h2 + tok * 1024 + elem4 * 2)) = h2p;
}}
"""
    return src, (16, n_tok, 1), (32, 1, 1), kname

  kname = f"rdna3_moe_prep_xh2_w8_t{n_tok}_xs{dep_suf}"
  src = _HIP_MOE_HELPERS + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    h2_t* __restrict__ out_h2,
    float* __restrict__ out_xsum,
    const float* __restrict__ x{dep_arg}) {{
  int gidx0 = (int)__ockl_get_group_id(0);
  int tok   = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int blk32 = gidx0 * 8 + (lane >> 2);
  int sub   = lane & 3;
  const float* xp = x + tok * 2048 + blk32 * 32 + sub * 8;
  float4 v0 = *((const float4*)(xp + 0));
  float4 v1 = *((const float4*)(xp + 4));
  u4_a4 h4;
  h4[0] = pack_f2_h2(v0.x, v0.y);
  h4[1] = pack_f2_h2(v0.z, v0.w);
  h4[2] = pack_f2_h2(v1.x, v1.y);
  h4[3] = pack_f2_h2(v1.z, v1.w);
  *((u4_a4*)(out_h2 + tok * 1024 + blk32 * 16 + sub * 4)) = h4;
  float xs = fdot2_u32(0x3c003c00u, h4[0], fdot2_u32(0x3c003c00u, h4[1], fdot2_u32(0x3c003c00u, h4[2], fdot2_u32(0x3c003c00u, h4[3], 0.0f))));
  xs += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, xs), 353, 15, 15, true));
  xs += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, xs), 354, 15, 15, true));
  if (sub == 0) out_xsum[tok * 64 + blk32] = xs;
}}
"""
  return src, (8, n_tok, 1), (32, 1, 1), kname


def _gen_dedup_compact4_helper(n_tok: int) -> str:
  """1-Wave32 parallel ballot dedup capping each entry at <=4 active slots (580 B LDS, V<=59..70, 0 spills for T=4..8!)."""
  n_slots_tot = n_tok * 8
  rem = n_slots_tot - 32
  if n_tok == 4:
    return """
struct DedupCompact {
  unsigned short u_exp[64];
  unsigned int   u_s4[64];
  unsigned char  u_m[64];
  int u_cnt;
};

static inline DEVICE_FN void dedup_compact4_wave0(const int* __restrict__ sel, int n_slots, int lane, DedupCompact* dt) {
  int v = sel[lane];
  int e = (v >= 0 && v < n_slots) ? v : -1;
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
  e1_load = f"int v1 = sel[32 + lane]; e1 = (v1 >= 0 && v1 < n_slots) ? v1 : -1;" if rem == 32 else f"if (lane < {rem}) {{ int v1 = sel[32 + lane]; e1 = (v1 >= 0 && v1 < n_slots) ? v1 : -1; }}"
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
  int is_f0 = (e0 >= 0);
  int is_f1 = (e1 >= 0);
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
  if (is_f0) {{
    unsigned int u = __builtin_amdgcn_mbcnt_lo(m0, 0u);
    dt->u_exp[u] = (unsigned short)e0;
    dt->u_s4[u]  = s0_lo;
    dt->u_m[u]   = (unsigned char)(cnt0 > 4u ? 4u : cnt0);
  }}
  unsigned int m1 = (unsigned int)__builtin_amdgcn_ballot_w32(is_f1 != 0);
  unsigned int c1 = (unsigned int)__builtin_popcount(m1);
  if (is_f1) {{
    unsigned int u = c0 + __builtin_amdgcn_mbcnt_lo(m1, 0u);
    dt->u_exp[u] = (unsigned short)e1;
    dt->u_s4[u]  = s1_lo;
    dt->u_m[u]   = (unsigned char)cnt1;
  }}
  unsigned int m_hi = (unsigned int)__builtin_amdgcn_ballot_w32(is_f0 && cnt0 > 4u);
  unsigned int c_hi = (unsigned int)__builtin_popcount(m_hi);
  if (is_f0 && cnt0 > 4u) {{
    unsigned int u = c0 + c1 + __builtin_amdgcn_mbcnt_lo(m_hi, 0u);
    dt->u_exp[u] = (unsigned short)e0;
    dt->u_s4[u]  = s0_hi;
    dt->u_m[u]   = (unsigned char)(cnt0 - 4u);
  }}
  if (lane == 0) dt->u_cnt = (int)(c0 + c1 + c_hi);
}}
"""


@functools.cache
def _gen_fused_gu_l0h_tn(
  n_tok: int, qtype: int, n_slots: int, out_features: int = 512, in_features: int = 2048,
  out_fp16: bool = True, waves_per_wg: int = 4, y_slices: int = 4, rows_per_wave: int = 1, packed_route: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Compact <=4-token dedup Fused MoE GU with 8KB cooperative sx_u LDS + unrolled r2 g0/u0/g1/u1 ping-pong (ZERO vmcnt(0) on weights, V<=64, 0 spills, T=4..8!)."""
  assert n_tok in (4, 5, 6, 7, 8) and in_features == 2048 and qtype in (18, 21, 23)
  assert waves_per_wg in (2, 4, 8) and out_features % (waves_per_wg * rows_per_wave) == 0
  qname, bpb, _ = _MOE_GU_QTYPES[qtype]
  row_bytes = (in_features // 256) * bpb
  exp_bytes = out_features * row_bytes
  out_ctype = "half" if out_fp16 else "float"
  store_expr = "(half)(fast_silu(g) * uv)" if out_fp16 else "(fast_silu(g) * uv)"
  kname = f"rdna3_moe_gu_l0h_t{n_tok}_{qname}_{'f16' if out_fp16 else 'f32'}_s{n_slots}_w{waves_per_wg}_y{y_slices}_r{rows_per_wave}{'_pk' if packed_route else ''}"

  # Upgrade AMD:0 VRAM geometry to w8, r2, y8 (g=[32,8,1], l=[32,8,1], 256 WGs, 8 waves/WG, 8 concurrent experts!)
  eff_w = 8 if (not packed_route and out_features == 512) else waves_per_wg
  eff_r = 2 if (not packed_route and out_features == 512) else rows_per_wave
  eff_y = 8 if (not packed_route and out_features == 512) else y_slices
  n_wg_x = out_features // (eff_w * eff_r)
  threads_per_wg = 32 * eff_w

  raw_t = {18: "RawIQ3XXS", 21: "RawIQ3S", 23: "RawIQ4XS"}[qtype]
  ld_fn = {18: "load_raw_iq3xxs", 21: "load_raw_iq3s", 23: "load_raw_iq4xs"}[qtype]
  need_xsum = (qtype != 18)
  if qtype == 18:
    lut_decl = "SHARED_MEM u2_a4 lds_lut[256];"
    iters_lut = 256 // threads_per_wg
    lut_load = f"""
  #pragma unroll
  for (int i = 0; i < {iters_lut}; i++) {{
    int li = i * {threads_per_wg} + tid;
    unsigned int v = lut[li];
    lds_lut[li].x = pack_f2_h2((float)(v & 255u) * 0.015625f, (float)((v >> 8) & 255u) * 0.015625f);
    lds_lut[li].y = pack_f2_h2((float)((v >> 16) & 255u) * 0.015625f, (float)((v >> 24) & 255u) * 0.015625f);
  }}"""
    dq_stmt = "h2_t wh2[16]; float sc; dequant_raw_iq3xxs({raw}, lds_lut, wh2, &sc);"
    dot_j = lambda j, acc: f"{acc}{j} += dot32_h2_x_b128(wh2, &sx_u[{j}][lane * 16], sc);"
  elif qtype == 21:
    lut_decl = "SHARED_MEM unsigned int lds_lut[512];"
    iters_lut = 512 // threads_per_wg
    lut_load = f"""
  #pragma unroll
  for (int i = 0; i < {iters_lut}; i++) lds_lut[i * {threads_per_wg} + tid] = lut[i * {threads_per_wg} + tid];"""
    dq_stmt = "unsigned int q4[8]; float sc, bi; dequant_raw_iq3s({raw}, t, lds_lut, q4, &sc, &bi);"
    dot_j = lambda j, acc: f"{acc}{j} += dot32_q4_x_lds_s4(q4, &sx_u[{j}][lane * 16], xs_u[{j}][lane], sc, bi);"
  else:
    lut_decl = ""; lut_load = ""
    dq_stmt = "unsigned int q4[8]; float sc, bi; dequant_raw_iq4xs({raw}, t, q4, &sc, &bi);"
    dot_j = lambda j, acc: f"{acc}{j} += dot32_q4_x_lds_s4(q4, &sx_u[{j}][lane * 16], xs_u[{j}][lane], sc, bi);"

  xs_param = "\n    const float* __restrict__ xsum," if need_xsum else ""
  xs_decl = "SHARED_MEM float xs_u[4][32];" if need_xsum else ""
  xs_load = """if (wave < mc) {
        int kw = (wave == 0) ? k0 : ((wave == 1) ? k1 : ((wave == 2) ? k2 : k3));
        xs_u[wave][lane] = xsum[kw * 64 + kh * 32 + lane];
      }""" if need_xsum else ""

  def mk_dq(raw_v: str, acc: str) -> str:
    return f"""{{
          {dq_stmt.format(raw=raw_v)}
          {dot_j(0, acc)}
          if (mc > 1) {dot_j(1, acc)}
          if (mc > 2) {dot_j(2, acc)}
          if (mc > 3) {dot_j(3, acc)}
        }}"""

  def mk_red_g(ri_s: str) -> str:
    return f"""{{ float g = wave32_sum(g0); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_s}][0][0] = g; else acc_lds[wave][{ri_s}][0][0] += g; }} }}
        if (mc > 1) {{ float g = wave32_sum(g1); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_s}][0][1] = g; else acc_lds[wave][{ri_s}][0][1] += g; }} }}
        if (mc > 2) {{ float g = wave32_sum(g2); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_s}][0][2] = g; else acc_lds[wave][{ri_s}][0][2] += g; }} }}
        if (mc > 3) {{ float g = wave32_sum(g3); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_s}][0][3] = g; else acc_lds[wave][{ri_s}][0][3] += g; }} }}"""

  def mk_red_u(ri_s: str, row_s: str) -> str:
    return f"""{{ float uv = wave32_sum(u0); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_s}][1][0] = uv; else {{ float g = acc_lds[wave][{ri_s}][0][0]; uv += acc_lds[wave][{ri_s}][1][0]; out_act[s0 * {out_features} + ({row_s})] = {store_expr}; }} }} }}
        if (mc > 1) {{ float uv = wave32_sum(u1); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_s}][1][1] = uv; else {{ float g = acc_lds[wave][{ri_s}][0][1]; uv += acc_lds[wave][{ri_s}][1][1]; out_act[s1 * {out_features} + ({row_s})] = {store_expr}; }} }} }}
        if (mc > 2) {{ float uv = wave32_sum(u2); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_s}][1][2] = uv; else {{ float g = acc_lds[wave][{ri_s}][0][2]; uv += acc_lds[wave][{ri_s}][1][2]; out_act[s2 * {out_features} + ({row_s})] = {store_expr}; }} }} }}
        if (mc > 3) {{ float uv = wave32_sum(u3); if (lane == 0) {{ if (kh == 0) acc_lds[wave][{ri_s}][1][3] = uv; else {{ float g = acc_lds[wave][{ri_s}][0][3]; uv += acc_lds[wave][{ri_s}][1][3]; out_act[s3 * {out_features} + ({row_s})] = {store_expr}; }} }} }}"""

  # Cooperative sx_u[j][512] load (256 threads => 1x u2_a4 per thread per active token; if threads_per_wg < 256, loop)
  sx_iters = 256 // threads_per_wg
  sx_load_one = lambda j, kj: (
    f"*((u2_a4*)(&sx_u[{j}][tid * 2])) = *((const u2_a4*)(x_h2 + {kj} * 1024 + kh * 512 + tid * 2));"
    if sx_iters == 1 else
    f"for (int si = 0; si < {sx_iters}; si++) {{ int ti = si * {threads_per_wg} + tid; *((u2_a4*)(&sx_u[{j}][ti * 2])) = *((const u2_a4*)(x_h2 + {kj} * 1024 + kh * 512 + ti * 2)); }}"
  )

  if eff_r == 2:
    row_compute = f"""
      size_t r1_off = r0_off + {row_bytes}u;
      {raw_t} u0_w = {ld_fn}(W_up + r0_off, t);
      __builtin_amdgcn_sched_barrier(0);
      {{
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        {mk_dq("g0_w", "g")}
        {mk_red_g("0")}
      }}
      {raw_t} g1_w = {ld_fn}(W_gate + r1_off, t);
      __builtin_amdgcn_sched_barrier(0);
      {{
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        {mk_dq("u0_w", "u")}
        {mk_red_u("0", "row_base")}
      }}
      {raw_t} u1_w = {ld_fn}(W_up + r1_off, t);
      __builtin_amdgcn_sched_barrier(0);
      {{
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        {mk_dq("g1_w", "g")}
        {mk_red_g("1")}
      }}
      {{
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        {mk_dq("u1_w", "u")}
        {mk_red_u("1", "row_base + 1")}
      }}"""
  else:
    row_compute = f"""
      {raw_t} u0_w = {ld_fn}(W_up + r0_off, t);
      __builtin_amdgcn_sched_barrier(0);
      {{
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        {mk_dq("g0_w", "g")}
        {mk_red_g("0")}
      }}
      {{
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        {mk_dq("u0_w", "u")}
        {mk_red_u("0", "row_base")}
      }}"""

  l0h_wpe = " __attribute__((amdgpu_waves_per_eu(10, 10)))" if qtype == 21 else " __attribute__((amdgpu_waves_per_eu(12, 12)))"
  body = _gen_dedup_compact4_helper(n_tok) + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {threads_per_wg}))){l0h_wpe} {kname}(
    {out_ctype}* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const h2_t* __restrict__ x_h2,{xs_param}
    {"const unsigned int* __restrict__ rr," if packed_route else "const int* __restrict__ sel,"}
    const unsigned int* __restrict__ lut) {{
  {"const int* __restrict__ sel = (const int* __restrict__)rr;" if packed_route else ""}
  SHARED_MEM DedupCompact dt;
  SHARED_MEM h2_t sx_u[4][512];
  SHARED_MEM float acc_lds[{eff_w}][{eff_r}][2][4];
  {xs_decl}
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  if (wave == 0) dedup_compact4_wave0(sel, {n_slots}, lane, &dt);
  {lut_load}
  WG_BARRIER();

  int U = WAVE_UNIFORM(dt.u_cnt);
  if (gidx1 >= U) return;

  int row_base = (gidx0 * {eff_w} + wave) * {eff_r};
  int t = lane & 7;
  int blk0 = lane >> 3;

  #pragma nounroll
  for (int u = gidx1; u < U; u += {eff_y}) {{
    int exp_id = WAVE_UNIFORM((int)dt.u_exp[u]);
    int mc = WAVE_UNIFORM((int)dt.u_m[u]);
    unsigned int s4 = (unsigned int)WAVE_UNIFORM((int)dt.u_s4[u]);
    int s0 = (int)(s4 & 255u), s1 = (int)((s4 >> 8) & 255u), s2 = (int)((s4 >> 16) & 255u), s3 = (int)(s4 >> 24);
    int k0 = s0 >> 3, k1 = s1 >> 3, k2 = s2 >> 3, k3 = s3 >> 3;
    size_t e_off = (size_t)exp_id * {exp_bytes}u;

    #pragma nounroll
    for (int kh = 0; kh < 2; kh++) {{
      {sx_load_one(0, "k0")}
      if (mc > 1) {{ {sx_load_one(1, "k1")} }}
      if (mc > 2) {{ {sx_load_one(2, "k2")} }}
      if (mc > 3) {{ {sx_load_one(3, "k3")} }}
      {xs_load}
      unsigned int blk_off = (unsigned int)((kh * 4 + blk0) * {bpb});
      size_t r0_off = e_off + (size_t)row_base * {row_bytes}u + blk_off;
      __builtin_amdgcn_sched_barrier(0);
      {raw_t} g0_w = {ld_fn}(W_gate + r0_off, t);
      WG_BARRIER();
      {row_compute}
      if (kh == 0) WG_BARRIER();
    }}
    if (u + {eff_y} < U) WG_BARRIER();
  }}
}}
"""
  return _HIP_MOE_HELPERS + _HIP_MOE_TN_HELPERS + body, (n_wg_x, eff_y, 1), (32, eff_w, 1), kname



_HIP_MOE_APU_V10_HELPERS = r"""
static inline DEVICE_FN RawIQ3XXS v10_load_raw_iq3xxs_nt(const unsigned char* blk_ptr, int t) {
  RawIQ3XXS r;
  r.d       = __builtin_nontemporal_load((const unsigned short*)(blk_ptr));
  r.qs      = __builtin_nontemporal_load((const u2_a2*)(blk_ptr + 2 + t * 8));
  r.sc_word = __builtin_nontemporal_load((const u1_a2*)(blk_ptr + 66 + t * 4));
  return r;
}
static inline DEVICE_FN RawIQ3S v10_load_raw_iq3s_nt(const unsigned char* blk_ptr, int t) {
  RawIQ3S r;
  r.d     = __builtin_nontemporal_load((const unsigned short*)(blk_ptr));
  r.qs    = __builtin_nontemporal_load((const u2_a2*)(blk_ptr + 2 + t * 8));
  r.qh    = __builtin_nontemporal_load(blk_ptr + 66 + t);
  r.signs = __builtin_nontemporal_load((const u1_a2*)(blk_ptr + 74 + t * 4));
  r.sc    = __builtin_nontemporal_load(blk_ptr + 106 + (t >> 1));
  return r;
}
static inline DEVICE_FN RawIQ4XS v10_load_raw_iq4xs_nt(const unsigned char* blk_ptr, int t) {
  RawIQ4XS r;
  r.hdr = __builtin_nontemporal_load((const u2_a4*)(blk_ptr));
  r.qs  = __builtin_nontemporal_load((const u4_a4*)(blk_ptr + 8 + t * 16));
  return r;
}
static inline DEVICE_FN RawQ4K v10_load_raw_q4k_nt(const unsigned char* blk_ptr, int t) {
  RawQ4K r;
  r.hdr = __builtin_nontemporal_load((const u4_a4*)(blk_ptr));
  u4_a4 rb = __builtin_nontemporal_load((const u4_a4*)(blk_ptr + 16 + (t >> 1) * 32 + (t & 1) * 16));
  r.r0 = rb[0]; r.r1 = rb[1]; r.r2 = rb[2]; r.r3 = rb[3];
  return r;
}

// Direct L0/L1/L2 fp16 (h2_t) dot32 streamed 1x b128 (4 VGPRs!) at a time — ZERO prep_xh2, ZERO LDS sx!
static inline DEVICE_FN float dot32_h2_xh2_lv(const h2_t w_h2[16], const half* __restrict__ xp, float scale) {
  const u4_a4* p = (const u4_a4*)xp;
  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    u4_a4 xv = p[i];
    a0 = fdot2_u32(w_h2[4*i + 0], xv[0], a0);
    a1 = fdot2_u32(w_h2[4*i + 1], xv[1], a1);
    a0 = fdot2_u32(w_h2[4*i + 2], xv[2], a0);
    a1 = fdot2_u32(w_h2[4*i + 3], xv[3], a1);
  }
  return (a0 + a1) * scale;
}

static inline DEVICE_FN float dot32_q4_xh2_lv(
    const unsigned int q4[8], const half* __restrict__ xp, float scale, float bias) {
  const u4_a4* p = (const u4_a4*)xp;
  float a0 = 0.0f, a1 = 0.0f, xs = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    u4_a4 xv = p[i];
    xs = fdot2_u32(0x3c003c00u, xv[0], fdot2_u32(0x3c003c00u, xv[1], fdot2_u32(0x3c003c00u, xv[2], fdot2_u32(0x3c003c00u, xv[3], xs))));
    unsigned int wa = q4[2*i], wb = q4[2*i + 1];
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, wa, 0x05010500u), xv[0], a0);
    a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, wa, 0x05030502u), xv[1], a1);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, wb, 0x05010500u), xv[2], a0);
    a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, wb, 0x05030502u), xv[3], a1);
  }
  return (a0 + a1) * scale + bias * xs;
}

// Shared act load + xsum across BOTH rows in DN (4 VGPRs streamed!)
static inline DEVICE_FN void load_act32_dot2_lv(
    const unsigned int q0[8], float sc0, float bi0,
    const unsigned int q1[8], float sc1, float bi1,
    const half* __restrict__ act_slot, int lane16,
    float* out0, float* out1) {
  const u4_a4* p = (const u4_a4*)(act_slot + lane16 * 32);
  float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, xs = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    u4_a4 xv = p[i];
    xs = fdot2_u32(0x3c003c00u, xv[0], fdot2_u32(0x3c003c00u, xv[1], fdot2_u32(0x3c003c00u, xv[2], fdot2_u32(0x3c003c00u, xv[3], xs))));
    unsigned int w0a = q0[2*i], w0b = q0[2*i + 1];
    unsigned int w1a = q1[2*i], w1b = q1[2*i + 1];
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w0a, 0x05010500u), xv[0], a0);
    a0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w0a, 0x05030502u), xv[1], a0);
    b0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w0b, 0x05010500u), xv[2], b0);
    b0 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w0b, 0x05030502u), xv[3], b0);
    a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w1a, 0x05010500u), xv[0], a1);
    a1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w1a, 0x05030502u), xv[1], a1);
    b1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w1b, 0x05010500u), xv[2], b1);
    b1 = fdot2_u32(__builtin_amdgcn_perm(0x64006400u, w1b, 0x05030502u), xv[3], b1);
  }
  *out0 = (a0 + b0) * sc0 + bi0 * xs;
  *out1 = (a1 + b1) * sc1 + bi1 * xs;
}
"""


@functools.cache
def _gen_apu_gu_l0h_if16_tn(
  n_tok: int, qtype: int, n_slots: int, *,
  out_features: int = 512, in_features: int = 2048,
  waves_per_wg: int = 4, y_slices: int = 2, rows_per_wave: int = 2,
  nt: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """1-launch gfx1103 APU GU (native fp16 x -> ZERO prep_xh2, <=2.5KB LDS, >=64 WGs, NT streaming weights)."""
  assert n_tok in (4, 6) and qtype in (18, 21, 23) and waves_per_wg in (2, 4, 8)
  assert out_features == 512 and in_features == 2048
  assert out_features % (waves_per_wg * rows_per_wave) == 0
  qname, bpb, _ = _MOE_GU_QTYPES[qtype]
  row_bytes = (in_features // 256) * bpb
  exp_bytes = out_features * row_bytes
  n_wg_x = out_features // (waves_per_wg * rows_per_wave)
  assert n_wg_x * y_slices >= 64, f"Phoenix DPM rule: must launch >=64 WGs, got {n_wg_x * y_slices}"
  threads_per_wg = 32 * waves_per_wg
  kname = f"rdna3_moe_gu_apu_l0h_t{n_tok}_{qname}_f16_s{n_slots}_w{waves_per_wg}_y{y_slices}_r{rows_per_wave}{'_nt' if nt else ''}_pk_if16"

  raw_t = {18: "RawIQ3XXS", 21: "RawIQ3S", 23: "RawIQ4XS"}[qtype]
  ld_fn = ("v10_" if nt else "") + {18: "load_raw_iq3xxs", 21: "load_raw_iq3s", 23: "load_raw_iq4xs"}[qtype] + ("_nt" if nt else "")
  if qtype == 18:
    lut_decl = "SHARED_MEM u2_a4 lds_lut[256];"
    iters_lut = 256 // threads_per_wg
    lut_load = f"""
  #pragma unroll
  for (int i = 0; i < {iters_lut}; i++) {{
    int li = i * {threads_per_wg} + tid;
    unsigned int v = lut[li];
    lds_lut[li].x = pack_f2_h2((float)(v & 255u) * 0.015625f, (float)((v >> 8) & 255u) * 0.015625f);
    lds_lut[li].y = pack_f2_h2((float)((v >> 16) & 255u) * 0.015625f, (float)((v >> 24) & 255u) * 0.015625f);
  }}"""
    dq_stmt = "h2_t wh2[16]; float sc; dequant_raw_iq3xxs({raw}, lds_lut, wh2, &sc);"
    dot_expr = "dot32_h2_xh2_lv(wh2, x + (kj * 2048 + kh * 1024 + lane * 32), sc)"
  elif qtype == 21:
    lut_decl = "SHARED_MEM unsigned int lds_lut[512];"
    iters_lut = 512 // threads_per_wg
    lut_load = f"""
  #pragma unroll
  for (int i = 0; i < {iters_lut}; i++) lds_lut[i * {threads_per_wg} + tid] = lut[i * {threads_per_wg} + tid];"""
    dq_stmt = "unsigned int q4[8]; float sc, bi; dequant_raw_iq3s({raw}, t, lds_lut, q4, &sc, &bi);"
    dot_expr = "dot32_q4_xh2_lv(q4, x + (kj * 2048 + kh * 1024 + lane * 32), sc, bi)"
  else:
    lut_decl = ""
    lut_load = ""
    dq_stmt = "unsigned int q4[8]; float sc, bi; dequant_raw_iq4xs({raw}, t, q4, &sc, &bi);"
    dot_expr = "dot32_q4_xh2_lv(q4, x + (kj * 2048 + kh * 1024 + lane * 32), sc, bi)"

  def dq_loop(raw_v: str, acc: str) -> str:
    return f"""{{
        {dq_stmt.format(raw=raw_v)}
        #pragma nounroll
        for (int j = 0; j < mc; j++) {{
          int kj = WAVE_UNIFORM((int)((s4 >> (j * 8)) & 255u)) >> 3;
          float dv = {dot_expr};
          if (j == 0) {acc}0 += dv; else if (j == 1) {acc}1 += dv; else if (j == 2) {acc}2 += dv; else {acc}3 += dv;
        }}
      }}"""

  row_loop_hdr = f"#pragma nounroll\n    for (int ri = 0; ri < {rows_per_wave}; ri++) {{" if rows_per_wave > 1 else "{ int ri = 0;"
  next_parts = []
  if rows_per_wave > 1:
    next_parts.append(f"""if (ri + 1 < {rows_per_wave}) {{
          ro_cur += {row_bytes}u;
          cur = {ld_fn}(W_gate + ro_cur + b0_off, t);
        }}""")
  kw_if = "else if" if rows_per_wave > 1 else "if"
  next_parts.append(f"""{kw_if} (u + {y_slices} < U) {{
          int e_nxt = WAVE_UNIFORM((int)dt.u_exp[u + {y_slices}]);
          ro_cur = (size_t)e_nxt * {exp_bytes}u + (size_t)row_base * {row_bytes}u;
          cur = {ld_fn}(W_gate + ro_cur + b0_off, t);
        }}""")
  kh1_pref = " ".join(next_parts)
  kh_pref = f"""if (kh == 0) {{
          cur = {ld_fn}(W_gate + ro_cur + b1_off, t);
        }} else {{ {kh1_pref} }}"""

  dc_src = _gen_dedup_compact4_helper(n_tok)
  if n_tok == 4:
    dc_src = dc_src.replace(
      "  int is_first = (e >= 0);",
      "  if (__builtin_amdgcn_ballot_w32(e >= 0) == 0u) { if (lane == 0) dt->u_cnt = 0; return; }\n  int is_first = (e >= 0);",
      1,
    )
  else:
    dc_src = dc_src.replace(
      "  int is_f0 = (e0 >= 0);",
      "  if ((__builtin_amdgcn_ballot_w32(e0 >= 0) | __builtin_amdgcn_ballot_w32(e1 >= 0)) == 0u) { if (lane == 0) dt->u_cnt = 0; return; }\n  int is_f0 = (e0 >= 0);",
      1,
    )

  body = dc_src + _HIP_MOE_APU_V10_HELPERS + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {threads_per_wg}))) {kname}(
    half* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const half* __restrict__ x,
    const unsigned int* __restrict__ rr,
    const unsigned int* __restrict__ lut) {{
  const int* __restrict__ sel = (const int* __restrict__)rr;
  SHARED_MEM DedupCompact dt;
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  if (wave == 0) dedup_compact4_wave0(sel, {n_slots}, lane, &dt);
  WG_BARRIER();
  int U = WAVE_UNIFORM(dt.u_cnt);
  if (gidx1 >= U) return;
  {lut_load}
  {"WG_BARRIER();" if lut_load else ""}

  int row_base = (gidx0 * {waves_per_wg} + wave) * {rows_per_wave};
  int t = lane & 7;
  int blk0 = lane >> 3;
  unsigned int b0_off = (unsigned int)(blk0 * {bpb});
  unsigned int b1_off = (unsigned int)((4 + blk0) * {bpb});
  int e0 = WAVE_UNIFORM((int)dt.u_exp[gidx1]);
  size_t ro_cur = (size_t)e0 * {exp_bytes}u + (size_t)row_base * {row_bytes}u;
  {raw_t} cur = {ld_fn}(W_gate + ro_cur + b0_off, t);

  #pragma nounroll
  for (int u = gidx1; u < U; u += {y_slices}) {{
    int mc = WAVE_UNIFORM((int)dt.u_m[u]);
    unsigned int s4 = (unsigned int)WAVE_UNIFORM((int)dt.u_s4[u]);
    {row_loop_hdr}
      int row = row_base + ri;
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
      #pragma nounroll
      for (int kh = 0; kh < 2; kh++) {{
        unsigned int bo = (kh == 0) ? b0_off : b1_off;
        {raw_t} nxt = {ld_fn}(W_up + ro_cur + bo, t);
        {dq_loop("cur", "g")}
        {kh_pref}
        {dq_loop("nxt", "u")}
      }}
      int s0 = (int)(s4 & 255u), s1 = (int)((s4 >> 8) & 255u), s2 = (int)((s4 >> 16) & 255u), s3 = (int)(s4 >> 24);
      {{ float g = wave32_sum(g0), uv = wave32_sum(u0); if (lane == 0) out_act[s0 * {out_features} + row] = (half)(fast_silu(g) * uv); }}
      if (mc > 1) {{ float g = wave32_sum(g1), uv = wave32_sum(u1); if (lane == 0) out_act[s1 * {out_features} + row] = (half)(fast_silu(g) * uv); }}
      if (mc > 2) {{ float g = wave32_sum(g2), uv = wave32_sum(u2); if (lane == 0) out_act[s2 * {out_features} + row] = (half)(fast_silu(g) * uv); }}
      if (mc > 3) {{ float g = wave32_sum(g3), uv = wave32_sum(u3); if (lane == 0) out_act[s3 * {out_features} + row] = (half)(fast_silu(g) * uv); }}
    }}
  }}
}}
"""
  return _HIP_MOE_HELPERS + _HIP_MOE_TN_HELPERS + body, (n_wg_x, y_slices, 1), (32, waves_per_wg, 1), kname


@functools.cache
def _gen_apu_dn_cmp_of16_tn(
  n_tok: int, qtype: int, n_slots: int, *,
  out_features: int = 2048, in_features: int = 512,
  waves_per_wg: int = 4, rows_per_hw: int = 4,
  nt: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """1-launch gfx1103 APU compact-dedup DN with shared 1x act load across row pairs + NT weights + fp16 out."""
  assert n_tok == 4 and qtype in (21, 23, 12) and waves_per_wg in (2, 4, 8) and rows_per_hw in (2, 4)
  assert out_features == 2048 and in_features == 512
  qname, bpb, _ = _MOE_DN_QTYPES[qtype]
  row_bytes = 2 * bpb
  exp_bytes = out_features * row_bytes
  rows_per_wg = waves_per_wg * 2 * rows_per_hw
  n_wg_x = out_features // rows_per_wg
  assert n_wg_x >= 64, f"Phoenix DPM rule: must launch >=64 WGs, got {n_wg_x}"
  threads = 32 * waves_per_wg
  kname = f"rdna3_moe_dn_apu_cmp_t{n_tok}_{qname}_f16_s{n_slots}_w{waves_per_wg}_r{rows_per_hw}{'_nt' if nt else ''}_pk_of16"
  raw_t = {21: "RawIQ3S", 23: "RawIQ4XS", 12: "RawQ4K"}[qtype]
  ld_fn = ("v10_" if nt else "") + {21: "load_raw_iq3s", 23: "load_raw_iq4xs", 12: "load_raw_q4k"}[qtype] + ("_nt" if nt else "")
  if qtype == 21:
    lut_decl = "SHARED_MEM unsigned int lds_lut[512];"
    lut_load = f"#pragma unroll\n  for (int i = 0; i < {512 // threads}; i++) lds_lut[i * {threads} + tid] = lut[i * {threads} + tid];\n  WG_BARRIER();"
    dq_fn = lambda rv, qv, sv, bv: f"unsigned int {qv}[8]; float {sv}, {bv}; dequant_raw_iq3s({rv}, t, lds_lut, {qv}, &{sv}, &{bv});"
  elif qtype == 23:
    lut_decl = ""
    lut_load = ""
    dq_fn = lambda rv, qv, sv, bv: f"unsigned int {qv}[8]; float {sv}, {bv}; dequant_raw_iq4xs({rv}, t, {qv}, &{sv}, &{bv});"
  else:
    lut_decl = ""
    lut_load = ""
    dq_fn = lambda rv, qv, sv, bv: f"unsigned int {qv}[8]; float {sv}, {bv}; dequant_raw_q4k({rv}, t, {qv}, &{sv}, &{bv});"

  dc_src = _gen_dedup_compact4_helper(n_tok).replace(
    "  int is_first = (e >= 0);",
    "  if (__builtin_amdgcn_ballot_w32(e >= 0) == 0u) { if (lane == 0) dt->u_cnt = 0; return; }\n  int is_first = (e >= 0);",
    1,
  )

  zero_lines = " ".join(f"for (int r = 0; r < {rows_per_hw}; r++) out[{k}*2048 + row_b + r] = (half)0.0f;" for k in range(n_tok))
  out_d0 = ", ".join(f"o0_{k} = 0.0f" for k in range(n_tok))
  out_d1 = ", ".join(f"o1_{k} = 0.0f" for k in range(n_tok))
  upd_tok = " ".join(f"{'if' if k == 0 else 'else if'} (kj == {k}) {{ o0_{k} += pj * d0; o1_{k} += pj * d1; }}" for k in range(n_tok))
  red_st = "\n    ".join(
    f"{{ float r0 = halfwave16_sum(o0_{k}), r1 = halfwave16_sum(o1_{k}); if (lane16 == 0) {{ out[{k}*2048 + row0] = (half)r0; out[{k}*2048 + row0 + 1] = (half)r1; }} }}"
    for k in range(n_tok)
  )
  rp_open = f"#pragma nounroll\n  for (int rp = 0; rp < {rows_per_hw // 2}; rp++) {{" if rows_per_hw > 2 else "{ int rp = 0;"
  body = dc_src + _HIP_MOE_APU_V10_HELPERS + f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {threads}))) {kname}(
    half* __restrict__ out, const unsigned char* __restrict__ W_down, const half* __restrict__ act,
    const unsigned int* __restrict__ rr, const unsigned int* __restrict__ lut) {{
  const int* __restrict__ sel = (const int* __restrict__)rr;
  const float* __restrict__ probs = (const float* __restrict__)(rr + {n_tok * 8});
  SHARED_MEM DedupCompact dt;
  {lut_decl}
  int gidx0 = (int)__ockl_get_group_id(0), lane = (int)__ockl_get_local_id(0), wave = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid = wave * 32 + lane;
  if (wave == 0) dedup_compact4_wave0(sel, {n_slots}, lane, &dt);
  WG_BARRIER();
  int half_w = lane >> 4, lane16 = lane & 15, blk = lane16 >> 3, t = lane16 & 7;
  int row_b = gidx0 * {rows_per_wg} + (wave * 2 + half_w) * {rows_per_hw};
  int U = WAVE_UNIFORM(dt.u_cnt);
  if (U == 0) {{ if (lane16 == 0) {{ {zero_lines} }} return; }}
  {lut_load}
  {rp_open}
    int row0 = row_b + rp * 2;
    float {out_d0}; float {out_d1};
    unsigned int row0_off = (unsigned int)(row0 * {row_bytes} + blk * {bpb});
    int e_cur = WAVE_UNIFORM((int)dt.u_exp[0]);
    const unsigned char* bp = W_down + (size_t)e_cur * {exp_bytes}u + row0_off;
    {raw_t} cur0 = {ld_fn}(bp, t);
    {raw_t} cur1 = {ld_fn}(bp + {row_bytes}u, t);
    #pragma nounroll
    for (int u = 0; u < U; u++) {{
      {raw_t} nxt0, nxt1;
      if (u + 1 < U) {{
        int e_nxt = WAVE_UNIFORM((int)dt.u_exp[u + 1]);
        bp = W_down + (size_t)e_nxt * {exp_bytes}u + row0_off;
        nxt0 = {ld_fn}(bp, t);
        nxt1 = {ld_fn}(bp + {row_bytes}u, t);
      }}
      int mc = WAVE_UNIFORM((int)dt.u_m[u]);
      unsigned int s4 = (unsigned int)WAVE_UNIFORM((int)dt.u_s4[u]);
      {dq_fn("cur0", "q0", "sc0", "bi0")}
      {dq_fn("cur1", "q1", "sc1", "bi1")}
      #pragma nounroll
      for (int j = 0; j < mc; j++) {{
        int sj = WAVE_UNIFORM((int)((s4 >> (j * 8)) & 255u));
        int kj = sj >> 3;
        float pj = probs[sj];
        float d0, d1;
        load_act32_dot2_lv(q0, sc0, bi0, q1, sc1, bi1, act + sj * 512, lane16, &d0, &d1);
        {upd_tok}
      }}
      cur0 = nxt0; cur1 = nxt1;
    }}
    {red_st}
  }}
}}
"""
  return _HIP_MOE_HELPERS + _HIP_MOE_TN_HELPERS + body, (n_wg_x, 1, 1), (32, waves_per_wg, 1), kname


def _l0h_cfg(n_tok: int, qt_gu: int, apu: bool) -> tuple[int, int, int] | None:
  """Proven live RX 7600S (AMD:0) L0-f16 GU winners (APU AMD:1 stays 100% on orig_apu to avoid Phoenix FCLK collapse!)."""
  if apu:
    return None
  if n_tok == 4:
    if qt_gu == 18: return (4, 4, 1)    # dGPU IQ3_XXS: 59.7 vs 62.2 us (1.04x)
    if qt_gu == 23: return (2, 2, 1)    # dGPU IQ4_XS:  73.1 vs 155.5 us (2.13x!! -0.66ms!)
    return None                         # dGPU IQ3_S:   keep orig (64.5 us)
  if n_tok in (5, 6):
    if qt_gu == 18: return (4, 4, 1)    # dGPU IQ3_XXS: 82.8 vs 92.3 us (1.11x)
    if qt_gu == 21: return (2, 2, 1)    # dGPU IQ3_S:   96.6 vs 97.9 us (1.01x)
    return None                         # dGPU IQ4_XS:  keep orig (97.1 us)
  if n_tok in (7, 8):
    if qt_gu == 18: return (4, 4, 1)    # dGPU IQ3_XXS: 133.2 vs 181.9 us warm (1.37x!! -1.17ms!)
    if qt_gu == 21: return (2, 2, 1)    # dGPU IQ3_S:   153.1 vs 188.8 us warm (1.23x! -0.29ms!)
    if qt_gu == 23: return (2, 2, 1)    # dGPU IQ4_XS:  153.4 vs 160.5 us warm (174.3 GB/s!)
  return None


@functools.cache
def _gen_fused_down_reduce_tn(
  n_tok: int, qtype: int, n_slots: int, out_features: int = 2048, in_features: int = 512,
  in_fp16: bool = True, waves_per_wg: int = 2, packed_route: bool = False, rows_per_hw: int = 1,
  out_fp16: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  assert n_tok in (4, 5, 6, 7, 8) and in_features == 512 and waves_per_wg in (2, 4, 8) and rows_per_hw in (1, 2)
  assert out_features % (waves_per_wg * 2 * rows_per_hw) == 0
  qname, bpb, _ = _MOE_DN_QTYPES[qtype]
  row_bytes = (in_features // 256) * bpb
  exp_bytes = out_features * row_bytes
  r_sfx = f"_r{rows_per_hw}" if rows_per_hw > 1 else ""
  kname = f"rdna3_moe_dn_t{n_tok}_{qname}_{'f16' if in_fp16 else 'f32'}_s{n_slots}_w{waves_per_wg}{r_sfx}{'_pk' if packed_route else ''}{'_of16' if out_fp16 else ''}"
  # Upgrade AMD:0 VRAM w2_r1 -> w8_r1 (128 WGs x 8 waves = 1024 waves, 64 waves/WGP @ T=4, 4-way parallel sa load, 2x unrolled r0/r1 ping-pong!)
  eff_w = 8 if (in_fp16 and not packed_route and waves_per_wg == 2 and rows_per_hw == 1 and out_features % 16 == 0) else waves_per_wg
  rows_per_wg = eff_w * 2 * rows_per_hw
  n_wg_x = out_features // rows_per_wg
  threads_per_wg = 32 * eff_w
  out_ctype = "half" if out_fp16 else "float"
  act_ctype = "half" if in_fp16 else "float"

  raw_t = {21: "RawIQ3S", 23: "RawIQ4XS", 12: "RawQ4K"}[qtype]
  ld_fn = {21: "load_raw_iq3s", 23: "load_raw_iq4xs", 12: "load_raw_q4k"}[qtype]
  if qtype == 21:
    lut_decl = "SHARED_MEM unsigned int lds_lut[512];"
    iters_lut = 512 // threads_per_wg
    lut_load = f"""
  #pragma unroll
  for (int i = 0; i < {iters_lut}; i++) lds_lut[i * {threads_per_wg} + tid] = lut[i * {threads_per_wg} + tid];"""
    dq_tpl = "unsigned int q4[8]; float sc, bi; dequant_raw_iq3s({raw}, t, lds_lut, q4, &sc, &bi);"
  elif qtype == 23:
    lut_decl = ""; lut_load = ""
    dq_tpl = "unsigned int q4[8]; float sc, bi; dequant_raw_iq4xs({raw}, t, q4, &sc, &bi);"
  else:
    lut_decl = ""; lut_load = ""
    dq_tpl = "unsigned int q4[8]; float sc, bi; dequant_raw_q4k({raw}, t, q4, &sc, &bi);"

  if in_fp16:
    load_act_dot = """
static inline DEVICE_FN float load_act32_and_dot(
    const unsigned int q4[8], const half* __restrict__ act_slot, int lane16, float sc, float bi) {
  h2_t xh[16];
  const u4_a4* p = (const u4_a4*)(act_slot + lane16 * 32);
  u4_a4 v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
  xh[0]=v0[0]; xh[1]=v0[1]; xh[2]=v0[2]; xh[3]=v0[3];
  xh[4]=v1[0]; xh[5]=v1[1]; xh[6]=v1[2]; xh[7]=v1[3];
  xh[8]=v2[0]; xh[9]=v2[1]; xh[10]=v2[2]; xh[11]=v2[3];
  xh[12]=v3[0]; xh[13]=v3[1]; xh[14]=v3[2]; xh[15]=v3[3];
  float xs = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; i++) xs = fdot2_u32(0x3c003c00u, xh[i], xs);
  return dot32_q4_x(q4, xh, xs, sc, bi);
}"""
  else:
    load_act_dot = """
static inline DEVICE_FN float load_act32_and_dot(
    const unsigned int q4[8], const float* __restrict__ act_slot, int lane16, float sc, float bi) {
  h2_t xh[16];
  float xs = 0.0f;
  const float* p = act_slot + lane16 * 32;
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    float4 v = *((const float4*)(p + i * 4));
    h2_t h0 = pack_f2_h2(v.x, v.y);
    h2_t h1 = pack_f2_h2(v.z, v.w);
    xh[2*i] = h0; xh[2*i + 1] = h1;
    xs = fdot2_u32(0x3c003c00u, h0, fdot2_u32(0x3c003c00u, h1, xs));
  }
  return dot32_q4_x(q4, xh, xs, sc, bi);
}"""

  def mk_s_loads(u_expr: str) -> str:
    return "\n      ".join(f"int s{k} = WAVE_UNIFORM((int)dt.u_s[{k}][{u_expr}]);" for k in range(n_tok))
  s_loads = mk_s_loads("u")
  lut_after = f"{lut_load}\n  WG_BARRIER();" if lut_load else ""

  if in_fp16:
    # Parallel multi-group cooperative LDS act[512] + probs + xsum[16] loader (4-way @ w8, 2-way @ w4, 1-way @ w2)!
    sa_decls = f"""SHARED_MEM h2_t sa[{n_tok}][256];
  SHARED_MEM float s_xsum[{n_tok}][16];
  SHARED_MEM float sp[{n_tok}];"""
    n_grps = eff_w // 2  # 4 @ w8, 2 @ w4, 1 @ w2
    def mk_sa_load_block(u_expr: str) -> str:
      if n_grps >= 2:
        passes = []
        for base in range(0, n_tok, n_grps):
          rem = n_tok - base
          cond = "" if rem >= n_grps else f"if (grp < {rem}) "
          k_expr = "grp" if base == 0 else f"(grp + {base})"
          passes.append(f"""{cond}{{
        int kk = {k_expr};
        int sk = WAVE_UNIFORM((int)dt.u_s[kk][{u_expr}]);
        if (sk >= 0) {{
          u4_a4 v = ((const u4_a4*)(act + sk * {in_features}))[ltid];
          ((u4_a4*)sa[kk])[ltid] = v;
          float xs = fdot2_u32(0x3c003c00u, v[0], fdot2_u32(0x3c003c00u, v[1], fdot2_u32(0x3c003c00u, v[2], fdot2_u32(0x3c003c00u, v[3], 0.0f))));
          xs += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, xs), 353, 15, 15, true));
          xs += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, xs), 354, 15, 15, true));
          if ((ltid & 3) == 0) s_xsum[kk][ltid >> 2] = xs;
          if (ltid == 0) sp[kk] = probs[sk];
        }}
      }}""")
        return "\n      ".join(passes) + "\n    WG_BARRIER();"
      else:
        per_k = "\n      ".join(
          f"""if (s{k} >= 0) {{
        u4_a4 v = ((const u4_a4*)(act + s{k} * {in_features}))[tid];
        ((u4_a4*)sa[{k}])[tid] = v;
        float xs = fdot2_u32(0x3c003c00u, v[0], fdot2_u32(0x3c003c00u, v[1], fdot2_u32(0x3c003c00u, v[2], fdot2_u32(0x3c003c00u, v[3], 0.0f))));
        xs += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, xs), 353, 15, 15, true));
        xs += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, xs), 354, 15, 15, true));
        if ((tid & 3) == 0) s_xsum[{k}][tid >> 2] = xs;
        if (tid == 0) sp[{k}] = probs[s{k}];
      }}"""
          for k in range(n_tok)
        )
        return f"""if (tid < 64) {{
      {per_k}
    }}
    WG_BARRIER();"""

    grp_init = "int grp = WAVE_UNIFORM(wave >> 1);\n  int ltid = ((wave & 1) << 5) | lane;" if n_grps >= 2 else ""
    if rows_per_hw == 1:
      wpe_attr = " __attribute__((amdgpu_waves_per_eu(16, 16)))"
      out_decls = ", ".join(f"out{k} = 0.0f" for k in range(n_tok))
      zero_lines = " ".join(f"out[{k} * {out_features} + row] = ({out_ctype})0.0f;" for k in range(n_tok))
      dot_loops = "\n      ".join(
        f"if (s{k} >= 0) out{k} += sp[{k}] * dot32_q4_x_lds_s4(q4, &sa[{k}][lane16 * 16], s_xsum[{k}][lane16], sc, bi);"
        for k in range(n_tok)
      )
      red_lines = "\n  ".join(f"float r{k} = halfwave16_sum(out{k});" for k in range(n_tok))
      st_lines = "\n    ".join(f"out[{k} * {out_features} + row] = ({out_ctype})r{k};" for k in range(n_tok))
      main_compute = f"""
  int row = gidx0 * {rows_per_wg} + wave * 2 + half_w;
  int U = WAVE_UNIFORM(dt.u_cnt);
  if (U == 0) {{
    if (lane16 == 0) {{ {zero_lines} }}
    return;
  }}
  {grp_init}
  {lut_after}
  float {out_decls};
  unsigned int row_blk_off = (unsigned int)(row * {row_bytes} + blk * {bpb});
  int e0 = WAVE_UNIFORM(dt.u_exp[0]);
  {raw_t} w0 = {ld_fn}(W_down + (size_t)e0 * {exp_bytes}u + row_blk_off, t);
  #pragma nounroll
  for (int u = 0; u < U; u += 2) {{
    {mk_sa_load_block("u")}
    int e_n1 = WAVE_UNIFORM(dt.u_exp[(u + 1 < U) ? (u + 1) : u]);
    {raw_t} w1 = {ld_fn}(W_down + (size_t)e_n1 * {exp_bytes}u + row_blk_off, t);
    __builtin_amdgcn_sched_barrier(0);
    {{
      {mk_s_loads("u")}
      {dq_tpl.format(raw="w0")}
      {dot_loops}
    }}
    if (u + 1 >= U) break;
    WG_BARRIER();
    {mk_sa_load_block("u + 1")}
    int e_n2 = WAVE_UNIFORM(dt.u_exp[(u + 2 < U) ? (u + 2) : (u + 1)]);
    w0 = {ld_fn}(W_down + (size_t)e_n2 * {exp_bytes}u + row_blk_off, t);
    __builtin_amdgcn_sched_barrier(0);
    {{
      {mk_s_loads("u + 1")}
      {dq_tpl.format(raw="w1")}
      {dot_loops}
    }}
    if (u + 2 < U) WG_BARRIER();
  }}
  {red_lines}
  if (lane16 == 0) {{
    {st_lines}
  }}"""
    else:
      # rows_per_hw == 2: 2-way parallel LDS sa/sp/s_xsum + clamped unconditional row0/row1/u+1 W_down prefetch (ZERO vmcnt(0) on weights!)
      wpe_attr = " __attribute__((amdgpu_waves_per_eu(16, 16)))" if n_tok == 4 else " __attribute__((amdgpu_waves_per_eu(12, 12)))"
      out_decls0 = ", ".join(f"o0_{k} = 0.0f" for k in range(n_tok))
      out_decls1 = ", ".join(f"o1_{k} = 0.0f" for k in range(n_tok))
      zero_lines = " ".join(f"out[{k} * {out_features} + row0] = ({out_ctype})0.0f; out[{k} * {out_features} + row0 + 1] = ({out_ctype})0.0f;" for k in range(n_tok))
      dot0 = "\n        ".join(f"if (s{k} >= 0) o0_{k} += sp[{k}] * dot32_q4_x_lds_s4(q4, &sa[{k}][lane16 * 16], s_xsum[{k}][lane16], sc, bi);" for k in range(n_tok))
      dot1 = "\n        ".join(f"if (s{k} >= 0) o1_{k} += sp[{k}] * dot32_q4_x_lds_s4(q4, &sa[{k}][lane16 * 16], s_xsum[{k}][lane16], sc, bi);" for k in range(n_tok))
      red_lines = "\n  ".join(f"o0_{k} = halfwave16_sum(o0_{k}); o1_{k} = halfwave16_sum(o1_{k});" for k in range(n_tok))
      st_lines = "\n    ".join(f"out[{k} * {out_features} + row0] = ({out_ctype})o0_{k}; out[{k} * {out_features} + row0 + 1] = ({out_ctype})o1_{k};" for k in range(n_tok))
      main_compute = f"""
  int row0 = gidx0 * {rows_per_wg} + (wave * 2 + half_w) * 2;
  int U = WAVE_UNIFORM(dt.u_cnt);
  if (U == 0) {{
    if (lane16 == 0) {{ {zero_lines} }}
    return;
  }}
  {grp_init}
  {lut_after}
  float {out_decls0};
  float {out_decls1};
  unsigned int row0_off = (unsigned int)(row0 * {row_bytes} + blk * {bpb});
  int e_cur = WAVE_UNIFORM(dt.u_exp[0]);
  const unsigned char* bp = W_down + (size_t)e_cur * {exp_bytes}u + row0_off;
  {raw_t} cur = {ld_fn}(bp, t);
  #pragma nounroll
  for (int u = 0; u < U; u++) {{
    {mk_sa_load_block("u")}
    {raw_t} nxt1 = {ld_fn}(bp + {row_bytes}u, t);
    __builtin_amdgcn_sched_barrier(0);
    {s_loads}
    {{
      {dq_tpl.format(raw="cur")}
      {dot0}
    }}
    int e_nxt = WAVE_UNIFORM(dt.u_exp[(u + 1 < U) ? (u + 1) : u]);
    bp = W_down + (size_t)e_nxt * {exp_bytes}u + row0_off;
    cur = {ld_fn}(bp, t);
    __builtin_amdgcn_sched_barrier(0);
    {{
      {dq_tpl.format(raw="nxt1")}
      {dot1}
    }}
    if (u + 1 < U) WG_BARRIER();
  }}
  {red_lines}
  if (lane16 == 0) {{
    {st_lines}
  }}"""
  else:
    sa_decls = ""
    if rows_per_hw == 1:
      wpe_attr = ""
      out_decls = ", ".join(f"out{k} = 0.0f" for k in range(n_tok))
      zero_lines = " ".join(f"out[{k} * {out_features} + row] = ({out_ctype})0.0f;" for k in range(n_tok))
      dot_loops = "\n      ".join(
        f"if (s{k} >= 0) {{ float p{k} = probs[s{k}]; out{k} += p{k} * load_act32_and_dot(q4, act + s{k} * {in_features}, lane16, sc, bi); }}"
        for k in range(n_tok)
      )
      red_lines = "\n  ".join(f"float r{k} = halfwave16_sum(out{k});" for k in range(n_tok))
      st_lines = "\n    ".join(f"out[{k} * {out_features} + row] = ({out_ctype})r{k};" for k in range(n_tok))
      main_compute = f"""
  int row = gidx0 * {rows_per_wg} + wave * 2 + half_w;
  int U = WAVE_UNIFORM(dt.u_cnt);
  if (U == 0) {{
    if (lane16 == 0) {{ {zero_lines} }}
    return;
  }}
  {lut_after}
  float {out_decls};
  unsigned int row_blk_off = (unsigned int)(row * {row_bytes} + blk * {bpb});
  int e_cur = WAVE_UNIFORM(dt.u_exp[0]);
  {raw_t} cur = {ld_fn}(W_down + (size_t)e_cur * {exp_bytes}u + row_blk_off, t);
  #pragma nounroll
  for (int u = 0; u < U; u++) {{
    {raw_t} nxt;
    if (u + 1 < U) {{
      int e_nxt = WAVE_UNIFORM(dt.u_exp[u + 1]);
      nxt = {ld_fn}(W_down + (size_t)e_nxt * {exp_bytes}u + row_blk_off, t);
    }}
    {s_loads}
    {dq_tpl.format(raw="cur")}
    {dot_loops}
    cur = nxt;
  }}
  {red_lines}
  if (lane16 == 0) {{
    {st_lines}
  }}"""
    else:
      wpe_attr = " __attribute__((amdgpu_waves_per_eu(16, 16)))" if n_tok == 4 else ""
      out_decls0 = ", ".join(f"o0_{k} = 0.0f" for k in range(n_tok))
      out_decls1 = ", ".join(f"o1_{k} = 0.0f" for k in range(n_tok))
      zero_lines = " ".join(f"out[{k} * {out_features} + row0] = ({out_ctype})0.0f; out[{k} * {out_features} + row0 + 1] = ({out_ctype})0.0f;" for k in range(n_tok))
      dot0 = "\n        ".join(f"if (s{k} >= 0) o0_{k} += probs[s{k}] * load_act32_and_dot(q4, act + s{k} * {in_features}, lane16, sc, bi);" for k in range(n_tok))
      dot1 = "\n        ".join(f"if (s{k} >= 0) o1_{k} += probs[s{k}] * load_act32_and_dot(q4, act + s{k} * {in_features}, lane16, sc, bi);" for k in range(n_tok))
      red_lines = "\n  ".join(f"o0_{k} = halfwave16_sum(o0_{k}); o1_{k} = halfwave16_sum(o1_{k});" for k in range(n_tok))
      st_lines = "\n    ".join(f"out[{k} * {out_features} + row0] = ({out_ctype})o0_{k}; out[{k} * {out_features} + row0 + 1] = ({out_ctype})o1_{k};" for k in range(n_tok))
      main_compute = f"""
  int row0 = gidx0 * {rows_per_wg} + (wave * 2 + half_w) * 2;
  int U = WAVE_UNIFORM(dt.u_cnt);
  if (U == 0) {{
    if (lane16 == 0) {{ {zero_lines} }}
    return;
  }}
  {lut_after}
  float {out_decls0};
  float {out_decls1};
  unsigned int row0_off = (unsigned int)(row0 * {row_bytes} + blk * {bpb});
  int e_cur = WAVE_UNIFORM(dt.u_exp[0]);
  const unsigned char* bp = W_down + (size_t)e_cur * {exp_bytes}u + row0_off;
  {raw_t} cur = {ld_fn}(bp, t);
  #pragma nounroll
  for (int u = 0; u < U; u++) {{
    {raw_t} nxt1 = {ld_fn}(bp + {row_bytes}u, t);
    {s_loads}
    {{
      {dq_tpl.format(raw="cur")}
      {dot0}
    }}
    if (u + 1 < U) {{
      int e_nxt = WAVE_UNIFORM(dt.u_exp[u + 1]);
      bp = W_down + (size_t)e_nxt * {exp_bytes}u + row0_off;
      cur = {ld_fn}(bp, t);
    }}
    {{
      {dq_tpl.format(raw="nxt1")}
      {dot1}
    }}
  }}
  {red_lines}
  if (lane16 == 0) {{
    {st_lines}
  }}"""

  body = _gen_dedup_tn_helper(n_tok) + f"""
{load_act_dot}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {threads_per_wg}))){wpe_attr} {kname}(
    {out_ctype}* __restrict__ out,
    const unsigned char* __restrict__ W_down,
    const {act_ctype}* __restrict__ act,
    {"const unsigned int* __restrict__ rr," if packed_route else "const int* __restrict__ sel,\n    const float* __restrict__ probs,"}
    const unsigned int* __restrict__ lut) {{
  {f"const int* __restrict__ sel = (const int* __restrict__)rr;\n  const float* __restrict__ probs = (const float* __restrict__)(rr + {n_tok * 8});" if packed_route else ""}
  SHARED_MEM DedupTableT{n_tok} dt;
  {sa_decls}
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  if (wave == 0) dedup_sel_t{n_tok}_wave0(sel, {n_slots}, lane, &dt);
  WG_BARRIER();

  int half_w = lane >> 4;
  int lane16 = lane & 15;
  int blk    = lane16 >> 3;
  int t      = lane16 & 7;
{main_compute}
}}
"""
  return _HIP_MOE_HELPERS + _HIP_MOE_TN_HELPERS + body, (n_wg_x, 1, 1), (32, eff_w, 1), kname


@functools.cache
def _gen_q6k_2w_pipe(out_features: int, in_features: int = 2048, rows_per_group: int = 16, groups_per_wg: int = 2):
  """243.3 GB/s (95.0% peak on RX 7600S) Q6_K GEMV for T=1 output.weight."""
  assert in_features == 2048 and rows_per_group % 2 == 0 and out_features % (rows_per_group * groups_per_wg) == 0
  n_wg = out_features // (rows_per_group * groups_per_wg)
  kname = f"rdna3_q6k_2w_pipe_r{rows_per_group}_g{groups_per_wg}_o{out_features}"
  body = f"""
struct Q6kLoaded {{
  u4_a2 ql;
  u4_a2 qh;
  signed char sc_lo;
  signed char sc_hi;
  unsigned short d_bits;
}};

static inline DEVICE_FN Q6kLoaded q6k_load(
    const unsigned char* row_ptr,
    unsigned int ql_voff, unsigned int qh_voff, unsigned int sclo_voff, unsigned int d_voff) {{
  Q6kLoaded r;
  r.ql     = *((const u4_a2*)(row_ptr + ql_voff));
  r.qh     = *((const u4_a2*)(row_ptr + qh_voff));
  r.sc_lo  = *((const signed char*)(row_ptr + sclo_voff));
  r.sc_hi  = *((const signed char*)(row_ptr + sclo_voff + 4u));
  r.d_bits = *((const unsigned short*)(row_ptr + d_voff));
  return r;
}}

static inline DEVICE_FN float q6k_compute(
    const Q6kLoaded& r, int qh_sh_lo, int qh_sh_hi,
    const h2_t x_lo[8], const h2_t x_hi[8], float xsum_lo, float xsum_hi) {{
  float d = (float)(__builtin_bit_cast(half, r.d_bits));
  float s_lo = (float)r.sc_lo * d;
  float s_hi = (float)r.sc_hi * d;
  float acc_lo = 0.0f, acc_hi = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {{
    unsigned int qlw = r.ql[i];
    unsigned int qhw = r.qh[i];
    unsigned int q_lo = (qlw & 0x0F0F0F0Fu) | (((qhw >> qh_sh_lo) & 0x03030303u) << 4);
    unsigned int q_hi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> qh_sh_hi) & 0x03030303u) << 4);
    unsigned int p_lo0 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05010500u);
    unsigned int p_lo1 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05030502u);
    unsigned int p_hi0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u);
    unsigned int p_hi1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u);
    acc_lo = fdot2_u32(p_lo0, x_lo[2*i], acc_lo);
    acc_lo = fdot2_u32(p_lo1, x_lo[2*i + 1], acc_lo);
    acc_hi = fdot2_u32(p_hi0, x_hi[2*i], acc_hi);
    acc_hi = fdot2_u32(p_hi1, x_hi[2*i + 1], acc_hi);
  }}
  return acc_lo * s_lo + acc_hi * s_hi + (-1056.0f * s_lo) * xsum_lo + (-1056.0f * s_hi) * xsum_hi;
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {64 * groups_per_wg}))) {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, const float* __restrict__ x) {{
  SHARED_MEM float smem[{groups_per_wg} * 2 * {rows_per_group}];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int halfw = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int grp   = WAVE_UNIFORM((int)__ockl_get_local_id(2));

  int t = lane & 7;
  int blk = (lane >> 3) + halfw * 4;
  int half_id = t >> 2;
  int sub = t & 3;
  int elem_lo = blk * 256 + half_id * 128 + sub * 16;
  int elem_hi = elem_lo + 64;

  h2_t x_lo[8], x_hi[8];
  float s_lo = 0.0f, s_hi = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {{
    float4 vl = *((const float4*)(x + elem_lo + i * 4));
    float4 vh = *((const float4*)(x + elem_hi + i * 4));
    x_lo[2*i] = pack_f2_h2(vl.x, vl.y); x_lo[2*i+1] = pack_f2_h2(vl.z, vl.w);
    x_hi[2*i] = pack_f2_h2(vh.x, vh.y); x_hi[2*i+1] = pack_f2_h2(vh.z, vh.w);
    s_lo = fdot2_u32(0x3c003c00u, x_lo[2*i], fdot2_u32(0x3c003c00u, x_lo[2*i+1], s_lo));
    s_hi = fdot2_u32(0x3c003c00u, x_hi[2*i], fdot2_u32(0x3c003c00u, x_hi[2*i+1], s_hi));
  }}

  unsigned int blk_off = (unsigned int)(blk * 210);
  unsigned int ql_voff = blk_off + (unsigned int)(t * 16);
  unsigned int qh_voff = blk_off + (unsigned int)(128 + half_id * 32 + (sub & 1) * 16);
  unsigned int sc_voff = blk_off + (unsigned int)(192 + half_id * 8 + sub);
  unsigned int d_voff  = blk_off + 208u;
  int qh_sh_lo = (sub >> 1) * 2;
  int qh_sh_hi = qh_sh_lo + 4;

  int row_base = (gidx0 * {groups_per_wg} + grp) * {rows_per_group};
  const unsigned char* row_ptr = W + (size_t)row_base * 1680u;
  int smem_base = (grp * 2 + halfw) * {rows_per_group};

  Q6kLoaded cur = q6k_load(row_ptr, ql_voff, qh_voff, sc_voff, d_voff);
  for (int r = 0; r < {rows_per_group} - 1; r++) {{
    row_ptr += 1680u;
    Q6kLoaded nxt = q6k_load(row_ptr, ql_voff, qh_voff, sc_voff, d_voff);
    float psum = wave32_sum(q6k_compute(cur, qh_sh_lo, qh_sh_hi, x_lo, x_hi, s_lo, s_hi));
    if (lane == 0) smem[smem_base + r] = psum;
    cur = nxt;
  }}
  float plast = wave32_sum(q6k_compute(cur, qh_sh_lo, qh_sh_hi, x_lo, x_hi, s_lo, s_hi));
  if (lane == 0) smem[smem_base + ({rows_per_group} - 1)] = plast;

  WG_BARRIER();
  if (halfw == 0 && lane < {rows_per_group}) {{
    int b0 = (grp * 2) * {rows_per_group};
    int b1 = (grp * 2 + 1) * {rows_per_group};
    out[row_base + lane] = smem[b0 + lane] + smem[b1 + lane];
  }}
}}
"""
  return _HIP_COMMON + body, (n_wg, 1, 1), (32, 2, groups_per_wg), kname


# =============================================================================
# Tinygrad Custom Kernel Launcher & Public Drop-In API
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


_IS_APU_CACHE: dict[str, bool] = {}


def _target_is_gfx1103(obj: Any) -> bool:
  if obj is None:
    return False
  if isinstance(obj, (tuple, list)) and len(obj) >= 3:
    try:
      if tuple(int(x) for x in obj[:3]) == (11, 0, 3):
        return True
    except Exception:
      pass
  arch = getattr(obj, "arch", None)
  if arch is not None and "gfx1103" in str(arch).lower():
    return True
  s = str(obj).lower()
  return ("gfx1103" in s) or ("(11, 0, 3)" in s)


def _is_apu_device(dev: str) -> bool:
  key = str(dev)
  if key in _IS_APU_CACHE:
    return _IS_APU_CACHE[key]
  if "gfx1103" in key.lower():
    _IS_APU_CACHE[key] = True
    return True
  # 1. Use Device.target_for(dev) FIRST (safe inside @function(precompile=True) under ALLOW_DEVICE_USAGE=0,
  #    and reads Device._opened_devices[canonicalize(dev)] to distinguish AMD:0=gfx1102 vs AMD:1=gfx1103!)
  try:
    tgt = Device.target_for(dev)
    if tgt is not None and (getattr(tgt, "arch", None) or "gfx" in str(tgt).lower()):
      res = _target_is_gfx1103(tgt)
      _IS_APU_CACHE[key] = res
      return res
  except Exception:
    pass
  # 2. Check already-opened per-device instance only when it carries explicit arch/target metadata
  try:
    cdev = Device.canonicalize(dev)
    d = getattr(Device, "_opened_devices", {}).get(cdev)
    if d is not None:
      cand = (getattr(d, "arch", None), getattr(d, "target", None), getattr(getattr(d, "renderer", None), "target", None))
      if any(c for c in cand):
        res = any(_target_is_gfx1103(c) for c in cand)
        _IS_APU_CACHE[key] = res
        return res
  except Exception:
    pass
  # 3. Last-resort fallback when ALLOW_DEVICE_USAGE=1 (never cache an exception!)
  try:
    d = Device[dev]
    cand = (getattr(d, "arch", None), getattr(d, "target", None), getattr(getattr(d, "renderer", None), "target", None))
    if any(c for c in cand):
      res = any(_target_is_gfx1103(c) for c in cand)
      _IS_APU_CACHE[key] = res
      return res
  except Exception:
    pass
  return False


_LUT_CACHE: dict[tuple[int, str], Tensor] = {}

def _get_lut_tensor(qtype: int, dev: str) -> Tensor:
  key = (qtype, dev)
  if key not in _LUT_CACHE:
    from tinygrad.llm.model import _iq_lut
    _LUT_CACHE[key] = Tensor(_iq_lut(qtype, dev)).contiguous().realize()
  return _LUT_CACHE[key]


def is_standard_swiglu(config: Any) -> bool:
  return (
    getattr(config, "situ", None) is None
    and (getattr(config, "swiglu_limit", None) is None or config.swiglu_limit <= 0)
    and getattr(config, "swiglu_alpha", 1.0) == 1.0
    and getattr(config, "swiglu_up_bias", 0.0) == 0.0
  )


def can_fused_moe_t3(
  qt_gu: int, qt_up: int, qt_dn: int,
  B: int, T: Any, slots: int, inter_f: int, hidden_f: int,
  arch: int | None, is_std_swiglu: bool = True, dev_is_apu: bool = False,
) -> bool:
  if not RDNA3_FUSED_MOE or (dev_is_apu and not RDNA3_FUSED_MOE_APU):
    return False
  return (
    arch == 11
    and is_std_swiglu
    and isinstance(T, int) and 3 <= T <= min(8, RDNA3_FUSED_MOE_MAX_T) and B == 1 and slots == 8
    and inter_f == 512 and hidden_f == 2048
    and qt_gu == qt_up
    and qt_gu in _MOE_GU_QTYPES
    and qt_dn in _MOE_DN_QTYPES
  )


def fused_moe_t3_layer(
  x: Tensor,
  wg_raw: Tensor,
  wu_raw: Tensor,
  wd_raw: Tensor,
  sel: Tensor,
  probs: Tensor,
  qt_gu: int,
  qt_dn: int,
  n_slots: int,
  *,
  lut_gu: Tensor | None = None,
  lut_dn: Tensor | None = None,
  dev_is_apu: bool | None = None,
  out_fp16: bool = True,
  y_slices: int | None = None,
  rows_per_wave: int | None = None,
  dn_waves: int | None = None,
  packed_route: Tensor | None = None,
  gu_in_fp16: bool = False,
  dn_out_fp16: bool = False,
  pre_xh2: Tensor | None = None,
) -> Tensor:
  """Drop-in fused T=3..8 MoE layer (gate+up+SwiGLU + down+probs*sum) returning (1, T, 2048) float32."""
  dev = wg_raw.device
  assert isinstance(dev, str), f"Expected single device, got {dev!r}"
  apu = _is_apu_device(dev) if dev_is_apu is None else dev_is_apu

  use_pk = packed_route is not None
  n_tok = int(packed_route.shape[2]) if use_pk else int(sel.shape[1])
  if n_tok == 3:
    ys = (RDNA3_APU_Y_SLICES if apu else 4) if y_slices is None else y_slices
    rpw = (RDNA3_APU_RPW if apu else 1) if rows_per_wave is None else rows_per_wave
    dw = (RDNA3_APU_DN_WAVES if apu else 4) if dn_waves is None else dn_waves
    dr = 1
  elif n_tok >= 7:
    ys = (RDNA3_MOE_T8_APU_Y if apu else RDNA3_MOE_T8_GU_Y) if y_slices is None else y_slices
    rpw = (RDNA3_MOE_T8_APU_RPW if apu else RDNA3_MOE_T4_GU_RPW) if rows_per_wave is None else rows_per_wave
    dw = (RDNA3_MOE_TN_APU_DN_W if apu else RDNA3_MOE_T4_DN_W) if dn_waves is None else dn_waves
    dr = RDNA3_MOE_TN_APU_DN_R if apu else RDNA3_MOE_T4_DN_R
  else:
    dgpu_y = RDNA3_MOE_T6_GU_Y if n_tok >= 6 else RDNA3_MOE_T4_GU_Y
    ys = (RDNA3_APU_Y_SLICES if apu else dgpu_y) if y_slices is None else y_slices
    rpw = (RDNA3_APU_RPW if apu else RDNA3_MOE_T4_GU_RPW) if rows_per_wave is None else rows_per_wave
    dw = (RDNA3_MOE_TN_APU_DN_W if apu else RDNA3_MOE_T4_DN_W) if dn_waves is None else dn_waves
    dr = RDNA3_MOE_TN_APU_DN_R if apu else RDNA3_MOE_T4_DN_R
  assert n_tok in (3, 4, 5, 6, 7, 8), f"Unsupported n_tok={n_tok} in fused_moe_t3_layer"
  n_slots_tot = n_tok * 8

  use_in_f16 = bool(gu_in_fp16 and n_tok >= 4 and x.dtype == dtypes.float16)
  use_dn_f16 = bool(dn_out_fp16 and n_tok >= 4)
  _xu = x.uop
  while _xu.op in (Ops.RESHAPE, Ops.AFTER): _xu = _xu.src[0]
  if use_in_f16:
    x_flat = (x if _xu.op in (Ops.BUFFER, Ops.ALLOC) else x.contiguous()).reshape(n_tok, 2048)
  else:
    x_flat = (x if (x.dtype == dtypes.float32 and _xu.op in (Ops.BUFFER, Ops.ALLOC)) else (x if x.dtype == dtypes.float32 else x.float()).contiguous()).reshape(n_tok, 2048)
  if use_pk:
    assert packed_route is not None and packed_route.dtype == dtypes.uint32
    rr_flat = packed_route.reshape(2 * n_slots_tot)
    sel_flat = None
    probs_flat = None
  else:
    rr_flat = None
    sel_flat = (sel if sel.dtype == dtypes.int32 else sel.cast(dtypes.int32)).contiguous().reshape(n_slots_tot)
    probs_flat = (probs if probs.dtype == dtypes.float32 else probs.float()).contiguous().reshape(n_slots_tot)
  l_gu = lut_gu if lut_gu is not None else _get_lut_tensor(qt_gu, dev)
  l_dn = lut_dn if lut_dn is not None else _get_lut_tensor(qt_dn, dev)

  # Decouple compiled .hsaco slot upper bound from export-time bank size (max 24L*256=6144 <= 8192)
  # so qwen4-rs can dynamically expand moe_vram_bank_{0,1,2} at startup without re-exporting!
  slot_bound = max(int(n_slots), 8192)

  l0h_cfg = _l0h_cfg(n_tok, qt_gu, apu) if (RDNA3_MOE_L0H and n_tok >= 4 and y_slices is None and rows_per_wave is None) else None
  if n_tok == 3:
    src_gu, gs_gu, ls_gu, kn_gu = _gen_fused_gu_swiglu(
      qt_gu, slot_bound, out_features=512, in_features=2048, out_fp16=out_fp16, y_slices=ys, rows_per_wave=rpw, packed_route=use_pk,
    )
    src_dn, gs_dn, ls_dn, kn_dn = _gen_fused_down_reduce(
      qt_dn, slot_bound, out_features=2048, in_features=512, in_fp16=out_fp16, waves_per_wg=dw, packed_route=use_pk,
    )
  else:
    apu_v10_gu_cfg = (
      (8, 4, 2) if n_tok == 4 else ((4, 2, 2) if n_tok == 6 else None)
    ) if (
      RDNA3_APU_V10_GU and apu and use_pk and use_in_f16 and out_fp16
      and qt_gu in (18, 21, 23) and y_slices is None and rows_per_wave is None
    ) else None
    use_apu_v10_dn = bool(
      RDNA3_APU_V10_DN and apu and use_pk and use_dn_f16 and out_fp16
      and n_tok == 4 and qt_dn in (21, 23, 12) and dn_waves is None
    )
    if l0h_cfg is not None:
      lw, ly, lr = l0h_cfg
      src_gu, gs_gu, ls_gu, kn_gu = _gen_fused_gu_l0h_tn(
        n_tok, qt_gu, slot_bound, out_features=512, in_features=2048, out_fp16=out_fp16,
        waves_per_wg=lw, y_slices=ly, rows_per_wave=lr, packed_route=use_pk,
      )
    elif apu_v10_gu_cfg is not None:
      aw, ay, ar = apu_v10_gu_cfg
      src_gu, gs_gu, ls_gu, kn_gu = _gen_apu_gu_l0h_if16_tn(
        n_tok, qt_gu, slot_bound, out_features=512, in_features=2048,
        waves_per_wg=aw, y_slices=ay, rows_per_wave=ar, nt=True,
      )
    else:
      src_gu, gs_gu, ls_gu, kn_gu = _gen_fused_gu_swiglu_tn(
        n_tok, qt_gu, slot_bound, out_features=512, in_features=2048, out_fp16=out_fp16, y_slices=ys, rows_per_wave=rpw, packed_route=use_pk, in_fp16=use_in_f16,
      )
    if use_apu_v10_dn:
      src_dn, gs_dn, ls_dn, kn_dn = _gen_apu_dn_cmp_of16_tn(
        n_tok, qt_dn, slot_bound, out_features=2048, in_features=512,
        waves_per_wg=4, rows_per_hw=4, nt=True,
      )
    else:
      src_dn, gs_dn, ls_dn, kn_dn = _gen_fused_down_reduce_tn(
        n_tok, qt_dn, slot_bound, out_features=2048, in_features=512, in_fp16=out_fp16, waves_per_wg=dw, packed_route=use_pk, rows_per_hw=dr, out_fp16=use_dn_f16,
      )

  act_dt = dtypes.float16 if out_fp16 else dtypes.float32
  route_arg = rr_flat if use_pk else sel_flat
  assert route_arg is not None
  if l0h_cfg is not None:
    need_xs = (qt_gu != 18)
    psrc, pgs, pls, pkn = _gen_prep_x_h2_tn(n_tok, with_xsum=need_xs, with_dep=True)
    if need_xs:
      x_h2, x_xs = _launch_hip_multi([((n_tok * 1024,), dtypes.uint32), ((n_tok * 64,), dtypes.float32)], dev, pkn, psrc, pgs, pls, x_flat, route_arg)
      act = _launch_hip((n_slots_tot, 512), act_dt, dev, kn_gu, src_gu, gs_gu, ls_gu, wg_raw, wu_raw, x_h2, x_xs, route_arg, l_gu)
    else:
      if pre_xh2 is not None and pre_xh2.dtype == dtypes.float16 and int(pre_xh2.numel()) == n_tok * 2048:
        x_h2 = pre_xh2.reshape(n_tok * 2048)
      else:
        x_h2 = _launch_hip((n_tok * 1024,), dtypes.uint32, dev, pkn, psrc, pgs, pls, x_flat, route_arg)
      act = _launch_hip((n_slots_tot, 512), act_dt, dev, kn_gu, src_gu, gs_gu, ls_gu, wg_raw, wu_raw, x_h2, route_arg, l_gu)
  else:
    act = _launch_hip((n_slots_tot, 512), act_dt, dev, kn_gu, src_gu, gs_gu, ls_gu, wg_raw, wu_raw, x_flat, route_arg, l_gu)

  dn_out_dt = dtypes.float16 if use_dn_f16 else dtypes.float32
  if use_pk:
    assert rr_flat is not None
    out = _launch_hip((n_tok, 2048), dn_out_dt, dev, kn_dn, src_dn, gs_dn, ls_dn, wd_raw, act, rr_flat, l_dn)
  else:
    assert sel_flat is not None and probs_flat is not None
    out = _launch_hip((n_tok, 2048), dn_out_dt, dev, kn_dn, src_dn, gs_dn, ls_dn, wd_raw, act, sel_flat, probs_flat, l_dn)
  return out.reshape(1, n_tok, 2048)


def prep_x_f16_tn(x: Tensor) -> Tensor:
  """Coalesced 16xT-WG Wave32 FP32->FP16 converter for T=4..8 MoE (16/24/32 KB h_r + reusable by AMD:0 l0h!)."""
  n_tok = int(x.numel()) // 2048
  assert n_tok in (4, 5, 6, 7, 8) and int(x.numel()) == n_tok * 2048
  _xu = x.uop
  while _xu.op in (Ops.RESHAPE, Ops.AFTER): _xu = _xu.src[0]
  xf = (x if (x.dtype == dtypes.float32 and _xu.op in (Ops.BUFFER, Ops.ALLOC)) else x.float().contiguous()).reshape(n_tok, 2048)
  psrc, pgs, pls, pkn = _gen_prep_x_h2_tn(n_tok, with_xsum=False)
  return _launch_hip((1, n_tok, 2048), dtypes.float16, xf.device, pkn, psrc, pgs, pls, xf)


def can_q6k_gemv_rdna3(
  qtype: int | None, tokens: int, out_f: int, in_f: int, arch: int | None, groups: int = 1, ndev: int = 1,
) -> bool:
  if not RDNA3_Q6K_GEMV:
    return False
  return (
    arch == 11
    and qtype == 14
    and groups == 1
    and ndev == 1
    and tokens == 1
    and in_f == 2048
    and out_f >= 32 and out_f % 32 == 0
  )


def q6k_gemv_rdna3(x: Tensor, w_raw: Tensor, out_f: int, in_f: int = 2048) -> Tensor:
  """Drop-in 243.3 GB/s (95% peak) Q6_K GEMV for T=1 output.weight returning (1, out_f) float32."""
  dev = w_raw.device
  assert isinstance(dev, str), f"Expected single device, got {dev!r}"
  x_flat = (x if x.dtype == dtypes.float32 else x.float()).contiguous().reshape(1, in_f)
  src, gsize, lsize, kname = _gen_q6k_2w_pipe(out_f, in_f, rows_per_group=16, groups_per_wg=2)
  return _launch_hip((1, out_f), dtypes.float32, dev, kname, src, gsize, lsize, w_raw, x_flat)


# =============================================================================
# RDNA3 WMMA v2 Grouped MoE Prefill (IQ3_XXS=18 & IQ3_S=21, M_TILE=32, 16/32 occ)
# Live silicon speedups (T=256, perf_level=high):
#   AMD:0 (RX 7600S): IQ3_XXS gu 1.77x | IQ3_S gu 2.33x | IQ3_S dn 3.73x | route 0.059 ms
#   AMD:1 (780M APU): IQ3_S   gu 3.14x | IQ3_S dn 7.89x (-507 ms/chunk!)
# =============================================================================
_WMMA_HIP_COMMON = r"""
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
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef half half4 __attribute__((ext_vector_type(4)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef half half16 __attribute__((ext_vector_type(16)));
typedef unsigned int u2_a2 __attribute__((ext_vector_type(2), aligned(2)));
typedef unsigned int u2_a4 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned int u1_a2 __attribute__((aligned(2)));
#define WMMA_F16_F32 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
static inline DEVICE_FN unsigned int pack_h2_rne(float a, float b) {
  return ((unsigned int)__builtin_bit_cast(unsigned short, (half)a)) |
         (((unsigned int)__builtin_bit_cast(unsigned short, (half)b)) << 16u);
}
static inline DEVICE_FN half4 u2_to_half4(u2_a4 v) {
  union { u2_a4 u; half4 h; } c;
  c.u = v;
  return c.h;
}
static inline DEVICE_FN u2_a4 make_u2(unsigned int a, unsigned int b) {
  u2_a4 r = {a, b};
  return r;
}
"""


def _launch_hip_multi(
  out_specs: list[tuple[tuple[int, ...], Any]], device: str,
  kname: str, src: str, gsize: tuple[int, int, int], lsize: tuple[int, int, int],
  *inputs: Tensor,
) -> tuple[Tensor, ...]:
  outs = [Tensor.empty(*sh, dtype=dt, device=device) for sh, dt in out_specs]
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


@functools.cache
def _gen_moe_route_v2(tokens_total: int, num_experts: int, n_slots: int, m_tile: int = 32):
  assert 1 <= num_experts <= 512 and m_tile in (16, 32, 64) and n_slots >= 1
  max_tiles = tokens_total // m_tile + num_experts
  kname = f"rdna3_moe_route_v2_t{tokens_total}_e{num_experts}_s{n_slots}_m{m_tile}"
  m_shift = {16: 4, 32: 5, 64: 6}[m_tile]
  assert (1 << m_shift) == m_tile
  m_mask_add = m_tile - 1
  chunk = (num_experts + 7) // 8
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(
    int* __restrict__ sorted_slots,
    int* __restrict__ tile_bank_slot,
    int* __restrict__ tile_start,
    int* __restrict__ tile_count,
    int* __restrict__ meta_out,
    const int* __restrict__ sel_local,
    const int* __restrict__ slot_map) {{
  SHARED_MEM int counts[512];
  SHARED_MEM int offsets[512];
  SHARED_MEM int tile_offs[512];
  SHARED_MEM int write_pos[512];
  SHARED_MEM int wave_tok_tot[8];
  SHARED_MEM int wave_tile_tot[8];

  int tid = (int)__ockl_get_local_id(0);
  for (int e = tid; e < {num_experts}; e += 256) counts[e] = 0;
  WG_BARRIER();

  for (int i = tid; i < {tokens_total}; i += 256) {{
    int e = sel_local[i];
    if (e >= 0 && e < {num_experts}) {{
      __atomic_fetch_add(&counts[e], 1, __ATOMIC_RELAXED);
    }}
  }}
  WG_BARRIER();

  if (tid < 8) {{
    int b0 = tid * {chunk};
    int b1 = b0 + {chunk};
    if (b1 > {num_experts}) b1 = {num_experts};
    int ta = 0, tia = 0;
    for (int e = b0; e < b1; e++) {{
      int c = counts[e];
      offsets[e] = ta;
      tile_offs[e] = tia;
      ta += c;
      tia += (c + {m_mask_add}) >> {m_shift};
    }}
    wave_tok_tot[tid] = ta;
    wave_tile_tot[tid] = tia;
  }}
  WG_BARRIER();

  if (tid == 0) {{
    int ta = 0, tia = 0;
    #pragma unroll
    for (int w = 0; w < 8; w++) {{
      int wt = wave_tok_tot[w];
      int wti = wave_tile_tot[w];
      wave_tok_tot[w] = ta;
      wave_tile_tot[w] = tia;
      ta += wt;
      tia += wti;
    }}
    meta_out[0] = (tia > {max_tiles}) ? {max_tiles} : tia;
    meta_out[1] = ta;
  }}
  WG_BARRIER();

  for (int e = tid; e < {num_experts}; e += 256) {{
    int w = e / {chunk};
    int o = offsets[e] + wave_tok_tot[w];
    offsets[e] = o;
    write_pos[e] = o;
    tile_offs[e] += wave_tile_tot[w];
  }}
  WG_BARRIER();

  for (int i = tid; i < {tokens_total}; i += 256) {{
    int e = sel_local[i];
    if (e >= 0 && e < {num_experts}) {{
      int pos = __atomic_fetch_add(&write_pos[e], 1, __ATOMIC_RELAXED);
      sorted_slots[pos] = i;
    }}
  }}

  for (int e = tid; e < {num_experts}; e += 256) {{
    int c = counts[e];
    if (c > 0) {{
      int bank_slot = slot_map[e];
      if (bank_slot < 0) bank_slot = 0;
      if (bank_slot >= {n_slots}) bank_slot = {n_slots - 1};
      int t0 = tile_offs[e];
      int base_off = offsets[e];
      int nt = (c + {m_mask_add}) >> {m_shift};
      for (int k = 0; k < nt; k++) {{
        int tidx = t0 + k;
        if (tidx < {max_tiles}) {{
          int rem = c - (k << {m_shift});
          tile_bank_slot[tidx] = bank_slot;
          tile_start[tidx]     = base_off + (k << {m_shift});
          tile_count[tidx]     = (rem > {m_tile}) ? {m_tile} : rem;
        }}
      }}
    }}
  }}
}}
"""
  return _WMMA_HIP_COMMON + body, (1, 1, 1), (256, 1, 1), kname, max_tiles


@functools.cache
def _gen_moe_wmma_iq3_v2(
  qtype: int, tokens_total: int, x_rows: int, x_share: int,
  out_features: int, in_features: int, max_tiles: int, m_tile: int = 32,
):
  assert qtype in (18, 21) and m_tile in (16, 32)
  assert out_features % 64 == 0 and in_features % 256 == 0
  assert x_share >= 1 and (x_share & (x_share - 1)) == 0
  bpb = 98 if qtype == 18 else 110
  qstr = "iq3xxs" if qtype == 18 else "iq3s"
  row_bytes = (in_features // 256) * bpb
  exp_bytes = out_features * row_bytes
  n_wg_x = out_features // 64
  n_blks = in_features // 256
  x_shift = x_share.bit_length() - 1
  kname = f"rdna3_moe_wmma_v2_{qstr}_m{m_tile}_o{out_features}_i{in_features}_t{tokens_total}_xs{x_share}_mt{max_tiles}"

  full_x32 = (m_tile == 32 and qtype == 18)
  x_lds_rows = 32 if full_x32 else 16

  if qtype == 18:
    lut_decl = "SHARED_MEM u2_a4 lds_lut[256];"
    lut_load = """
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    int idx = i * 128 + tid;
    unsigned int v = lut[idx];
    lds_lut[idx].x = pack_h2_rne((float)(v & 255u) * 0.015625f, (float)((v >> 8) & 255u) * 0.015625f);
    lds_lut[idx].y = pack_h2_rne((float)((v >> 16) & 255u) * 0.015625f, (float)((v >> 24) & 255u) * 0.015625f);
  }"""
    load_superblock = """
    const unsigned char* blk_ptr = row_ptr + (size_t)blk * 98ull;
    float d32 = (float)(__builtin_bit_cast(half, *((const unsigned short*)(blk_ptr)))) * 32.0f;
    u2_a2 qs_arr[4];
    unsigned int sc_arr[4];
    #pragma unroll
    for (int s = 0; s < 4; s++) {
      int ts = s * 2 + p_half;
      qs_arr[s] = *((const u2_a2*)(blk_ptr + 2 + ts * 8));
      sc_arr[s] = *((const u1_a2*)(blk_ptr + 66 + ts * 4));
    }"""
    dequant_one_sub32 = """
      u2_a2 qs = qs_arr[s];
      unsigned int sc_word = sc_arr[s];
      half sc_h = (half)(d32 * ((float)(sc_word >> 28) + 0.5f));
      half4 sc4 = {sc_h, sc_h, sc_h, sc_h};
      half* dst_row = &W_lds[w_row * 72 + p_half * 32];
      #pragma unroll
      for (int g = 0; g < 4; g++) {
        unsigned int idx7 = (sc_word >> (g * 7)) & 127u;
        unsigned int p = idx7 ^ (idx7 >> 4);
        p ^= (p >> 2);
        unsigned int signs8 = idx7 | (((p ^ (p >> 1)) & 1u) << 7);
        unsigned int qw = (g < 2) ? qs.x : qs.y;
        unsigned int sh = (g & 1) * 16;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
          unsigned int b = (qw >> (sh + j * 8)) & 255u;
          u2_a4 gv = lds_lut[b];
          unsigned int s4 = signs8 >> (j * 4);
          unsigned int s2 = s4 >> 2;
          gv.x ^= (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
          gv.y ^= (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
          *((half4*)(dst_row + g * 8 + j * 4)) = u2_to_half4(gv) * sc4;
        }
      }"""
  else:
    lut_decl = "SHARED_MEM u2_a4 lds_lut[512];"
    lut_load = """
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    int idx = i * 128 + tid;
    unsigned int v = lut[idx];
    lds_lut[idx].x = pack_h2_rne((float)(v & 255u), (float)((v >> 8) & 255u));
    lds_lut[idx].y = pack_h2_rne((float)((v >> 16) & 255u), (float)((v >> 24) & 255u));
  }"""
    load_superblock = """
    const unsigned char* blk_ptr = row_ptr + (size_t)blk * 110ull;
    float d_f = (float)(__builtin_bit_cast(half, *((const unsigned short*)(blk_ptr))));
    u2_a2 qs_arr[4];
    unsigned int sg_arr[4];
    #pragma unroll
    for (int s = 0; s < 4; s++) {
      int ts = s * 2 + p_half;
      qs_arr[s] = *((const u2_a2*)(blk_ptr + 2 + ts * 8));
      sg_arr[s] = *((const u1_a2*)(blk_ptr + 74 + ts * 4));
    }
    unsigned int qh_lo = *((const u1_a2*)(blk_ptr + 66));
    unsigned int qh_hi = *((const u1_a2*)(blk_ptr + 70));
    unsigned int sc_all = *((const u1_a2*)(blk_ptr + 106));"""
    dequant_one_sub32 = """
      u2_a2 qs = qs_arr[s];
      unsigned int signs = sg_arr[s];
      int ts = s * 2 + p_half;
      unsigned int qh_byte = ((ts < 4 ? qh_lo : qh_hi) >> ((ts & 3) * 8)) & 255u;
      unsigned int sc4_i = (sc_all >> (ts * 4)) & 15u;
      half sc_h = (half)(d_f * (float)(1u + (sc4_i << 1)));
      half4 sc4 = {sc_h, sc_h, sc_h, sc_h};
      half* dst_row = &W_lds[w_row * 72 + p_half * 32];
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        unsigned int qw = (k < 4) ? qs.x : qs.y;
        unsigned int b = (qw >> ((k & 3) * 8)) & 255u;
        unsigned int idx9 = b | ((((unsigned int)qh_byte >> k) & 1u) << 8);
        u2_a4 gv = lds_lut[idx9];
        unsigned int s4 = (signs >> (k * 4)) & 15u;
        unsigned int s2 = s4 >> 2;
        gv.x ^= (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
        gv.y ^= (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
        *((half4*)(dst_row + k * 4)) = u2_to_half4(gv) * sc4;
      }"""

  acc1_decl = "float8 acc1 = {0,0,0,0,0,0,0,0};" if m_tile == 32 else ""

  if full_x32:
    load_x_sub1 = f"""
      if (tile_cnt > 16) {{
        int m_abs = 16 + m_loc;
        half4 h0 = {{0,0,0,0}}, h1 = {{0,0,0,0}};
        if (m_abs < tile_cnt) {{
          int xrow = tile_xrow[m_abs];
          const float* xp = x + (size_t)xrow * {in_features}ull + k_base + k_vec;
          float4 v0 = *((const float4*)(xp));
          float4 v1 = *((const float4*)(xp + 4));
          h0 = {{(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w}};
          h1 = {{(half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w}};
        }}
        *((half4*)(&X_lds[(16 + m_loc) * 72 + k_vec]))     = h0;
        *((half4*)(&X_lds[(16 + m_loc) * 72 + k_vec + 4])) = h1;
      }}"""
    wmma_block = """
      if (tile_cnt > 16) {
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {
          half16 a_frag  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b0_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          half16 b1_frag = *((const half16*)(&X_lds[(16 + lane16) * 72 + kk * 16]));
          acc0 = WMMA_F16_F32(a_frag, b0_frag, acc0);
          acc1 = WMMA_F16_F32(a_frag, b1_frag, acc1);
        }
      } else {
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {
          half16 a_frag  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b0_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          acc0 = WMMA_F16_F32(a_frag, b0_frag, acc0);
        }
      }"""
  elif m_tile == 32:
    load_x_sub1 = ""
    wmma_block = f"""
      #pragma unroll 1
      for (int kk = 0; kk < 4; kk++) {{
        half16 a_frag = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
        half16 b_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
        acc0 = WMMA_F16_F32(a_frag, b_frag, acc0);
      }}
      if (tile_cnt > 16) {{
        WG_BARRIER();
        int m_abs = 16 + m_loc;
        half4 h0 = {{0,0,0,0}}, h1 = {{0,0,0,0}};
        if (m_abs < tile_cnt) {{
          int xrow = tile_xrow[m_abs];
          const float* xp = x + (size_t)xrow * {in_features}ull + k_base + k_vec;
          float4 v0 = *((const float4*)(xp));
          float4 v1 = *((const float4*)(xp + 4));
          h0 = {{(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w}};
          h1 = {{(half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w}};
        }}
        *((half4*)(&X_lds[m_loc * 72 + k_vec]))     = h0;
        *((half4*)(&X_lds[m_loc * 72 + k_vec + 4])) = h1;
        WG_BARRIER();
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {{
          half16 a_frag = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          acc1 = WMMA_F16_F32(a_frag, b_frag, acc1);
        }}
      }}"""
  else:
    load_x_sub1 = ""
    wmma_block = """
      #pragma unroll 1
      for (int kk = 0; kk < 4; kk++) {
        half16 a_frag = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
        half16 b_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
        acc0 = WMMA_F16_F32(a_frag, b_frag, acc0);
      }"""

  store1_block = f"""
  if (tile_cnt > 16 && (16 + lane16) < tile_cnt) {{
    int slot_out = tile_slot[16 + lane16];
    float* dst = out + (size_t)slot_out * {out_features}ull + gidx0 * 64 + wave * 16 + half_w;
    #pragma unroll
    for (int j = 0; j < 8; j++) dst[j * 2] = acc1[j];
  }}""" if m_tile == 32 else ""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {kname}(
    float* __restrict__ out,
    const unsigned char* __restrict__ W,
    const float* __restrict__ x,
    const int* __restrict__ sel_local,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_bank_slot,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ meta_out,
    const unsigned int* __restrict__ lut) {{
  SHARED_MEM half W_lds[64 * 72];
  SHARED_MEM half X_lds[{x_lds_rows} * 72];
  SHARED_MEM int  tile_slot[{m_tile}];
  SHARED_MEM int  tile_xrow[{m_tile}];
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  // Zero invalid (sel < 0, including symbolic T padding & uncached slots) for arbitrary tokens_total!
  if (meta_out[1] < {tokens_total}) {{
    for (int sl = gidx1; sl < {tokens_total}; sl += {max_tiles}) {{
      if (sel_local[sl] < 0 && tid < 64) {{
        out[(size_t)sl * {out_features}ull + gidx0 * 64 + tid] = 0.0f;
      }}
    }}
  }}

  int n_tiles = WAVE_UNIFORM(meta_out[0]);
  if (gidx1 >= n_tiles) return;

  int bank_slot = WAVE_UNIFORM(tile_bank_slot[gidx1]);
  int t_start   = WAVE_UNIFORM(tile_start[gidx1]);
  int tile_cnt  = WAVE_UNIFORM(tile_count[gidx1]);

  {lut_load}
  if (tid < {m_tile}) {{
    int sl = (tid < tile_cnt) ? sorted_slots[t_start + tid] : 0;
    tile_slot[tid] = sl;
    int xr = sl >> {x_shift};
    tile_xrow[tid] = (xr < {x_rows}) ? xr : 0;
  }}
  WG_BARRIER();

  float8 acc0 = {{0,0,0,0,0,0,0,0}};
  {acc1_decl}

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int w_row  = tid >> 1;
  int p_half = tid & 1;
  int m_loc  = tid >> 3;
  int k_vec  = (tid & 7) * 8;
  const unsigned char* row_ptr = W + (size_t)(unsigned int)bank_slot * {exp_bytes}ull + (size_t)(gidx0 * 64 + w_row) * {row_bytes}ull;

  for (int blk = 0; blk < {n_blks}; blk++) {{
    {load_superblock}

    #pragma unroll 1
    for (int s = 0; s < 4; s++) {{
      int k_base = blk * 256 + s * 64;
      {dequant_one_sub32}

      half4 h0 = {{0,0,0,0}}, h1 = {{0,0,0,0}};
      if (m_loc < tile_cnt) {{
        int xrow = tile_xrow[m_loc];
        const float* xp = x + (size_t)xrow * {in_features}ull + k_base + k_vec;
        float4 v0 = *((const float4*)(xp));
        float4 v1 = *((const float4*)(xp + 4));
        h0 = {{(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w}};
        h1 = {{(half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w}};
      }}
      *((half4*)(&X_lds[m_loc * 72 + k_vec]))     = h0;
      *((half4*)(&X_lds[m_loc * 72 + k_vec + 4])) = h1;
      {load_x_sub1}
      WG_BARRIER();

      {wmma_block}
      WG_BARRIER();
    }}
  }}

  if (lane16 < tile_cnt) {{
    int slot_out = tile_slot[lane16];
    float* dst = out + (size_t)slot_out * {out_features}ull + gidx0 * 64 + wave * 16 + half_w;
    #pragma unroll
    for (int j = 0; j < 8; j++) dst[j * 2] = acc0[j];
  }}
  {store1_block}
}}
"""
  return _WMMA_HIP_COMMON + body, (n_wg_x, max_tiles, 1), (32, 4, 1), kname


def can_wmma_prefill_proj(
  qtype: int | None, Tm: int, out_f: int, in_f: int, x_share: int,
  num_experts: int, arch: int | None, dev: str | tuple[str, ...] | None,
) -> bool:
  if not RDNA3_WMMA_PREFILL or arch != 11 or not isinstance(dev, str):
    return False
  if Tm < RDNA3_WMMA_PREFILL_MIN_T:
    return False
  if out_f < 64 or out_f % 64 != 0 or in_f < 256 or in_f % 256 != 0:
    return False
  if x_share < 1 or (x_share & (x_share - 1)) != 0:
    return False
  if num_experts < 1 or num_experts > 512:
    return False
  if _is_apu_device(dev):
    return qtype == 21 or (RDNA3_WMMA_PREFILL_APU_IQ3XXS and qtype == 18)
  return qtype in (18, 21)


def rdna3_moe_route_v2(
  sel_flat: Tensor, slot_map: Tensor, tokens_total: int, num_experts: int, n_slots: int, m_tile: int = 32,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
  dev = sel_flat.device
  assert isinstance(dev, str)
  smap_c = (slot_map if slot_map.dtype == dtypes.int32 else slot_map.cast(dtypes.int32)).reshape(num_experts).contiguous()
  slot_bound = max(int(n_slots), 8192)
  r_src, r_gs, r_ls, r_kn, max_tiles = _gen_moe_route_v2(tokens_total, num_experts, slot_bound, m_tile)
  ss, tbs, ts, tc, mo = _launch_hip_multi(
    [((tokens_total,), dtypes.int32), ((max_tiles,), dtypes.int32), ((max_tiles,), dtypes.int32),
     ((max_tiles,), dtypes.int32), ((2,), dtypes.int32)],
    dev, r_kn, r_src, r_gs, r_ls, sel_flat, smap_c,
  )
  return ss, tbs, ts, tc, mo, max_tiles


def wmma_prefill_proj(
  w_raw: Tensor,
  sel_p: Tensor,
  slot_map: Tensor,
  x_p: Tensor,
  qtype: int,
  n_slots: int,
  out_features: int,
  in_features: int,
  B: int,
  Tm: int,
  slots: int,
  x_slots: int,
  num_experts: int,
  *,
  lut: Tensor | None = None,
  route_cache: dict[Any, Any] | None = None,
  quant_cache: dict[Any, Any] | None = None,
  orig_x_id: int | None = None,
  m_tile: int = 32,
) -> Tensor:
  """Drop-in RDNA3 WMMA v2 (M32, 16/32 occ) grouped MoE prefill projection returning (B, Tm, slots, out_features) fp32."""
  dev = w_raw.device
  assert isinstance(dev, str), f"Expected single device, got {dev!r}"
  tokens_total = B * Tm * slots
  x_rows = B * Tm * x_slots
  x_share = slots // x_slots

  # Share ONE sel_flat + rdna3_moe_route_v2(M32) across gate, up, AND down!
  rkey = ("wmma_v2", m_tile, tokens_total, num_experts, n_slots)
  if route_cache is not None and rkey in route_cache:
    sel_flat, ss, tbs, ts, tc, mo, max_tiles = route_cache[rkey]
  else:
    sel_flat = (sel_p if sel_p.dtype == dtypes.int32 else sel_p.cast(dtypes.int32)).reshape(tokens_total).contiguous()
    ss, tbs, ts, tc, mo, max_tiles = rdna3_moe_route_v2(sel_flat, slot_map, tokens_total, num_experts, n_slots, m_tile=m_tile)
    if route_cache is not None:
      route_cache[rkey] = (sel_flat, ss, tbs, ts, tc, mo, max_tiles)

  # Share ONE contiguous padded fp32 x_flat across gate & up when identical x is passed!
  xkey = ("wmma_x_f32", orig_x_id if orig_x_id is not None else id(x_p), x_rows, in_features)
  if quant_cache is not None and xkey in quant_cache:
    x_flat = quant_cache[xkey]
  else:
    x_flat = (x_p if x_p.dtype == dtypes.float32 else x_p.float()).reshape(x_rows, in_features).contiguous()
    if quant_cache is not None:
      quant_cache[xkey] = x_flat

  if lut is None:
    lut_t = _get_lut_tensor(qtype, dev)
  else:
    lut_t = (lut if isinstance(lut, Tensor) else Tensor(lut)).contiguous()

  w_src, w_gs, w_ls, w_kn = _gen_moe_wmma_iq3_v2(
    qtype, tokens_total, x_rows, x_share, out_features, in_features, max_tiles, m_tile=m_tile,
  )
  out = _launch_hip_multi(
    [((tokens_total, out_features), dtypes.float32)],
    dev, w_kn, w_src, w_gs, w_ls, w_raw, x_flat, sel_flat, ss, tbs, ts, tc, mo, lut_t,
  )[0]
  return out.reshape(B, Tm, slots, out_features)


# =============================================================================
# PP TURBO: Dense FP16 WMMA + Fused gate+up+SwiGLU(fp16) + Fused down+atomicAdd
# Supports ALL 4 Qwen4 quant formats (IQ3_XXS=18, IQ3_S=21, IQ4_XS=23, Q4_K=12)!
# =============================================================================
_PP_TURBO_HIP_COMMON = r"""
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
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef half half4 __attribute__((ext_vector_type(4)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef half half16 __attribute__((ext_vector_type(16)));
typedef unsigned int u2_a2 __attribute__((ext_vector_type(2), aligned(2)));
typedef unsigned int u2_a4 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned int u4_a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef unsigned int u4_a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef unsigned int u1_a2 __attribute__((aligned(2)));
#define WMMA_F16_F32 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
#define ATOMIC_ADD_F32(ptr, val) __builtin_amdgcn_global_atomic_fadd_f32((ptr), (val))
#define DPP_XOR1(v) __builtin_amdgcn_mov_dpp((v), 0xb1, 0xf, 0xf, true)
static inline DEVICE_FN unsigned int pack_h2_rne(float a, float b) {
  return ((unsigned int)__builtin_bit_cast(unsigned short, (half)a)) |
         (((unsigned int)__builtin_bit_cast(unsigned short, (half)b)) << 16u);
}
static inline DEVICE_FN half4 u2_to_half4(u2_a4 v) {
  union { u2_a4 u; half4 h; } c;
  c.u = v;
  return c.h;
}
static inline DEVICE_FN u2_a4 make_u2(unsigned int a, unsigned int b) {
  u2_a4 r = {a, b};
  return r;
}
"""


def _launch_hip_inplace(
  out_buf: Tensor, device: str,
  kname: str, src: str, gsize: tuple[int, int, int], lsize: tuple[int, int, int],
  *inputs: Tensor,
) -> Tensor:
  """Launch HIP kernel that modifies out_buf in-place (e.g., global_atomic_add_f32 after zero kernel)."""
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


@functools.cache
def _gen_dense_f16_wmma(m_pad: int, out_features: int, in_features: int, x_fp16: bool = True, out_fp16: bool = False):
  assert in_features % 64 == 0 and m_pad % 16 == 0 and m_pad >= 16
  n_wg_x = (out_features + 63) // 64
  n_wg_y = (m_pad + 31) // 32
  k_steps = in_features // 64
  xf_tag = "h" if x_fp16 else "f"
  of_tag = "h" if out_fp16 else "f"
  kname = f"rdna3_dense_f16_wmma_m{m_pad}_n{out_features}_k{in_features}_{xf_tag}{of_tag}"
  x_ctype = "half" if x_fp16 else "float"
  o_ctype = "half" if out_fp16 else "float"

  if x_fp16:
    load_x_code = f"""
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int m_loc = r * 16 + (tid >> 3);
      int k_vec = (tid & 7) * 8;
      int m_glob = gidx1 * 32 + m_loc;
      half8 hv = {{0,0,0,0,0,0,0,0}};
      if (m_glob < {m_pad}) {{
        hv = *((const half8*)(x + (size_t)m_glob * {in_features}ull + k_base + k_vec));
      }}
      *((half8*)(&X_lds[m_loc * 72 + k_vec])) = hv;
    }}"""
  else:
    load_x_code = f"""
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      int m_loc = r * 16 + (tid >> 3);
      int k_vec = (tid & 7) * 8;
      int m_glob = gidx1 * 32 + m_loc;
      half4 h0 = {{0,0,0,0}}, h1 = {{0,0,0,0}};
      if (m_glob < {m_pad}) {{
        const float* xp = x + (size_t)m_glob * {in_features}ull + k_base + k_vec;
        float4 v0 = *((const float4*)(xp));
        float4 v1 = *((const float4*)(xp + 4));
        h0 = {{(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w}};
        h1 = {{(half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w}};
      }}
      *((half4*)(&X_lds[m_loc * 72 + k_vec]))     = h0;
      *((half4*)(&X_lds[m_loc * 72 + k_vec + 4])) = h1;
    }}"""

  store_val0 = "(half)acc0[j]" if out_fp16 else "acc0[j]"
  store_val1 = "(half)acc1[j]" if out_fp16 else "acc1[j]"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {kname}(
    {o_ctype}* __restrict__ out,
    const half* __restrict__ W,
    const {x_ctype}* __restrict__ x) {{
  SHARED_MEM half W_lds[64 * 72];
  SHARED_MEM half X_lds[32 * 72];

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  float8 acc0 = {{0,0,0,0,0,0,0,0}};
  float8 acc1 = {{0,0,0,0,0,0,0,0}};

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int m0 = gidx1 * 32 + lane16;
  int m1 = m0 + 16;

  for (int ks = 0; ks < {k_steps}; ks++) {{
    int k_base = ks * 64;
    #pragma unroll
    for (int r = 0; r < 4; r++) {{
      int w_loc = r * 16 + (tid >> 3);
      int k_vec = (tid & 7) * 8;
      int n_glob = gidx0 * 64 + w_loc;
      half8 wv = {{0,0,0,0,0,0,0,0}};
      if (n_glob < {out_features}) {{
        wv = *((const half8*)(W + (size_t)n_glob * {in_features}ull + k_base + k_vec));
      }}
      *((half8*)(&W_lds[w_loc * 72 + k_vec])) = wv;
    }}
    {load_x_code}
    WG_BARRIER();

    #pragma unroll 1
    for (int kk = 0; kk < 4; kk++) {{
      half16 a_frag  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
      half16 b0_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
      half16 b1_frag = *((const half16*)(&X_lds[(16 + lane16) * 72 + kk * 16]));
      acc0 = WMMA_F16_F32(a_frag, b0_frag, acc0);
      acc1 = WMMA_F16_F32(a_frag, b1_frag, acc1);
    }}
    WG_BARRIER();
  }}

  int n_base = gidx0 * 64 + wave * 16 + half_w;
  if (m0 < {m_pad}) {{
    {o_ctype}* dst0 = out + (size_t)m0 * {out_features}ull;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      int nr = n_base + j * 2;
      if (nr < {out_features}) dst0[nr] = {store_val0};
    }}
  }}
  if (m1 < {m_pad}) {{
    {o_ctype}* dst1 = out + (size_t)m1 * {out_features}ull;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      int nr = n_base + j * 2;
      if (nr < {out_features}) dst1[nr] = {store_val1};
    }}
  }}
}}
"""
  return _PP_TURBO_HIP_COMMON + body, (n_wg_x, n_wg_y, 1), (32, 4, 1), kname


def can_dense_f16_wmma(
  w_dtype: Any, x_dtype: Any, tokens_max: int, out_f: int, in_f: int, arch: int | None,
  groups: int = 1, w_axis: Any = None, x_axis: Any = None,
) -> bool:
  if not RDNA3_DENSE_F16_WMMA or arch != 11 or groups != 1 or w_axis is not None or x_axis is not None:
    return False
  return (
    w_dtype == dtypes.float16
    and x_dtype in (dtypes.float16, dtypes.float32)
    and tokens_max >= 16
    and in_f >= 64 and in_f % 64 == 0
    and out_f >= 16
  )


def dense_f16_wmma(x: Tensor, w: Tensor, bias: Tensor | None = None, out_dt: Any = None) -> Tensor:
  """Drop-in 16/32-occ RDNA3 FP16 WMMA GEMM supporting symbolic T_var (kills ple.key/value & 40x ffn_gate_inp!)."""
  from tinygrad.helpers import prod
  dev = w.device
  assert isinstance(dev, str)
  out_f, in_f = int(w.shape[0]), int(w.shape[1])
  is_sym = not isinstance(x.numel(), int)
  x_p = x.pad_to(x.max_shape) if is_sym else x
  m_raw = int(prod(int(d) for d in x_p.shape[:-1]))
  m_pad = ((m_raw + 15) // 16) * 16
  x_flat = x_p.reshape(m_raw, in_f)
  if m_pad > m_raw:
    x_flat = x_flat.pad(((0, m_pad - m_raw), (0, 0)))
  x_fp16 = (x_flat.dtype == dtypes.float16)
  x_c = (x_flat if x_fp16 or x_flat.dtype == dtypes.float32 else x_flat.float()).contiguous()
  w_c = w.contiguous()
  use_out_fp16 = (out_dt == dtypes.float16 and bias is None)
  src, gs, ls, kn = _gen_dense_f16_wmma(m_pad, out_f, in_f, x_fp16=x_fp16, out_fp16=use_out_fp16)
  out = _launch_hip((m_pad, out_f), dtypes.float16 if use_out_fp16 else dtypes.float32, dev, kn, src, gs, ls, w_c, x_c)
  if m_pad > m_raw:
    out = out[:m_raw]
  if bias is not None:
    out = out + bias.float()
  if out_dt is not None and out.dtype != out_dt:
    out = out.cast(out_dt)
  out = out.reshape(*x_p.shape[:-1], out_f)
  if is_sym:
    out = out.shrink(tuple((0, s) for s in (*x.shape[:-1], out_f)))
  return out


@functools.cache
def _gen_zero_f32(n_floats: int):
  assert n_floats % 4 == 0
  n_vec4 = n_floats // 4
  n_wg = (n_vec4 + 255) // 256
  kname = f"rdna3_zero_f32_n{n_floats}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 256))) {kname}(float* __restrict__ dst) {{
  int idx = (int)__ockl_get_group_id(0) * 256 + (int)__ockl_get_local_id(0);
  if (idx < {n_vec4}) {{
    float4 z = {{0.0f, 0.0f, 0.0f, 0.0f}};
    *((float4*)(dst + (size_t)idx * 4ull)) = z;
  }}
}}
"""
  return _PP_TURBO_HIP_COMMON + body, (n_wg, 1, 1), (256, 1, 1), kname


def _wmma_quant_snippets(qtype: int):
  if qtype == 18:
    lut_decl = "SHARED_MEM u2_a4 lds_lut[256];"
    lut_load = """
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    int idx = i * 128 + tid;
    unsigned int v = lut[idx];
    lds_lut[idx].x = pack_h2_rne((float)(v & 255u) * 0.015625f, (float)((v >> 8) & 255u) * 0.015625f);
    lds_lut[idx].y = pack_h2_rne((float)((v >> 16) & 255u) * 0.015625f, (float)((v >> 24) & 255u) * 0.015625f);
  }"""
    def load_sb(row_ptr_var: str):
      return f"""
      const unsigned char* blk_ptr = {row_ptr_var} + (size_t)blk * 98ull;
      float d32 = (float)(__builtin_bit_cast(half, *((const unsigned short*)(blk_ptr)))) * 32.0f;
      u2_a2 qs_arr[4];
      unsigned int sc_arr[4];
      #pragma unroll
      for (int s = 0; s < 4; s++) {{
        int ts = s * 2 + p_half;
        qs_arr[s] = *((const u2_a2*)(blk_ptr + 2 + ts * 8));
        sc_arr[s] = *((const u1_a2*)(blk_ptr + 66 + ts * 4));
      }}"""
    dequant = """
      u2_a2 qs = qs_arr[s];
      unsigned int sc_word = sc_arr[s];
      half sc_h = (half)(d32 * ((float)(sc_word >> 28) + 0.5f));
      half4 sc4 = {sc_h, sc_h, sc_h, sc_h};
      half* dst_row = &W_lds[w_row * 72 + p_half * 32];
      #pragma unroll
      for (int g = 0; g < 4; g++) {
        unsigned int idx7 = (sc_word >> (g * 7)) & 127u;
        unsigned int signs8 = idx7 | (((unsigned int)__builtin_popcount(idx7) & 1u) << 7);
        unsigned int qw = (g < 2) ? qs.x : qs.y;
        unsigned int sh = (g & 1) * 16;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
          unsigned int b = (qw >> (sh + j * 8)) & 255u;
          u2_a4 gv = lds_lut[b];
          unsigned int s4 = signs8 >> (j * 4);
          unsigned int s2 = s4 >> 2;
          gv.x ^= (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
          gv.y ^= (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
          *((half4*)(dst_row + g * 8 + j * 4)) = u2_to_half4(gv) * sc4;
        }
      }"""
    return "iq3xxs", 98, lut_decl, lut_load, load_sb, dequant

  if qtype == 21:
    lut_decl = "SHARED_MEM u2_a4 lds_lut[512];"
    lut_load = """
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    int idx = i * 128 + tid;
    unsigned int v = lut[idx];
    lds_lut[idx].x = pack_h2_rne((float)(v & 255u), (float)((v >> 8) & 255u));
    lds_lut[idx].y = pack_h2_rne((float)((v >> 16) & 255u), (float)((v >> 24) & 255u));
  }"""
    def load_sb(row_ptr_var: str):
      return f"""
      const unsigned char* blk_ptr = {row_ptr_var} + (size_t)blk * 110ull;
      float d_f = (float)(__builtin_bit_cast(half, *((const unsigned short*)(blk_ptr))));
      u2_a2 qs_arr[4];
      unsigned int sg_arr[4];
      #pragma unroll
      for (int s = 0; s < 4; s++) {{
        int ts = s * 2 + p_half;
        qs_arr[s] = *((const u2_a2*)(blk_ptr + 2 + ts * 8));
        sg_arr[s] = *((const u1_a2*)(blk_ptr + 74 + ts * 4));
      }}
      unsigned int qh_lo = *((const u1_a2*)(blk_ptr + 66));
      unsigned int qh_hi = *((const u1_a2*)(blk_ptr + 70));
      unsigned int sc_all = *((const u1_a2*)(blk_ptr + 106));"""
    dequant = """
      u2_a2 qs = qs_arr[s];
      unsigned int signs = sg_arr[s];
      int ts = s * 2 + p_half;
      unsigned int qh_byte = ((ts < 4 ? qh_lo : qh_hi) >> ((ts & 3) * 8)) & 255u;
      unsigned int sc4_i = (sc_all >> (ts * 4)) & 15u;
      half sc_h = (half)(d_f * (float)(1u + (sc4_i << 1)));
      half4 sc4 = {sc_h, sc_h, sc_h, sc_h};
      half* dst_row = &W_lds[w_row * 72 + p_half * 32];
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        unsigned int qw = (k < 4) ? qs.x : qs.y;
        unsigned int b = (qw >> ((k & 3) * 8)) & 255u;
        unsigned int idx9 = b | ((((unsigned int)qh_byte >> k) & 1u) << 8);
        u2_a4 gv = lds_lut[idx9];
        unsigned int s4 = (signs >> (k * 4)) & 15u;
        unsigned int s2 = s4 >> 2;
        gv.x ^= (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
        gv.y ^= (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
        *((half4*)(dst_row + k * 4)) = u2_to_half4(gv) * sc4;
      }"""
    return "iq3s", 110, lut_decl, lut_load, load_sb, dequant

  if qtype == 23:
    lut_decl = "SHARED_MEM half iq4_lut[16];"
    lut_load = """
  if (tid < 16) {
    const short kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    iq4_lut[tid] = (half)kv[tid];
  }"""
    def load_sb(row_ptr_var: str):
      return f"""
      const unsigned char* blk_ptr = {row_ptr_var} + (size_t)blk * 136ull;
      u2_a4 hdr = *((const u2_a4*)(blk_ptr));
      float d_f = (float)(__builtin_bit_cast(half, (unsigned short)(hdr.x & 0xFFFFu)));
      unsigned int scales_h = hdr.x >> 16;
      unsigned int scales_l = hdr.y;
      u4_a4 qs_arr[4];
      #pragma unroll
      for (int s = 0; s < 4; s++) {{
        int ts = s * 2 + p_half;
        qs_arr[s] = *((const u4_a4*)(blk_ptr + 8 + ts * 16));
      }}"""
    dequant = """
      int ts = s * 2 + p_half;
      int sc6 = (int)(((scales_l >> (ts * 4)) & 15u) | (((scales_h >> (ts * 2)) & 3u) << 4)) - 32;
      half sc_h = (half)(d_f * (float)sc6);
      half4 sc4 = {sc_h, sc_h, sc_h, sc_h};
      u4_a4 qs = qs_arr[s];
      half* dst_row = &W_lds[w_row * 72 + p_half * 32];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        unsigned int w = qs[i];
        half4 lo_h = {iq4_lut[w & 15u], iq4_lut[(w >> 8) & 15u], iq4_lut[(w >> 16) & 15u], iq4_lut[(w >> 24) & 15u]};
        half4 hi_h = {iq4_lut[(w >> 4) & 15u], iq4_lut[(w >> 12) & 15u], iq4_lut[(w >> 20) & 15u], iq4_lut[(w >> 28) & 15u]};
        *((half4*)(dst_row + i * 4))      = lo_h * sc4;
        *((half4*)(dst_row + 16 + i * 4)) = hi_h * sc4;
      }"""
    return "iq4xs", 136, lut_decl, lut_load, load_sb, dequant

  if qtype == 12:
    lut_decl = ""
    lut_load = ""
    def load_sb(row_ptr_var: str):
      return f"""
      const unsigned char* blk_ptr = {row_ptr_var} + (size_t)blk * 144ull;
      u4_a4 hdr = *((const u4_a4*)(blk_ptr));
      float d_f = (float)(__builtin_bit_cast(half, (unsigned short)(hdr[0] & 0xFFFFu)));
      float dmin_f = (float)(__builtin_bit_cast(half, (unsigned short)(hdr[0] >> 16)));
      u4_a4 q0_arr[4], q1_arr[4];
      #pragma unroll
      for (int s = 0; s < 4; s++) {{
        q0_arr[s] = *((const u4_a4*)(blk_ptr + 16 + s * 32));
        q1_arr[s] = *((const u4_a4*)(blk_ptr + 16 + s * 32 + 16));
      }}"""
    dequant = """
      int ts = s * 2 + p_half;
      unsigned int sc_sh = (unsigned int)((ts & 3) * 8);
      unsigned int sc6, mn6;
      if (ts < 4) {
        sc6 = (hdr[1] >> sc_sh) & 63u;
        mn6 = (hdr[2] >> sc_sh) & 63u;
      } else {
        sc6 = ((hdr[3] >> sc_sh) & 15u) | ((((hdr[1] >> sc_sh) & 255u) >> 6) << 4);
        mn6 = (((hdr[3] >> sc_sh) & 255u) >> 4) | ((((hdr[2] >> sc_sh) & 255u) >> 6) << 4);
      }
      half sc_h = (half)(d_f * (float)sc6);
      half mn_h = (half)(-(dmin_f * (float)mn6));
      half4 sc4 = {sc_h, sc_h, sc_h, sc_h};
      half4 mn4 = {mn_h, mn_h, mn_h, mn_h};
      unsigned int nsh = (unsigned int)(p_half * 4);
      half* dst_row = &W_lds[w_row * 72 + p_half * 32];
      u4_a4 qa = q0_arr[s], qb = q1_arr[s];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        unsigned int w0 = qa[i] >> nsh;
        half4 h0 = {(half)(float)(w0 & 15u), (half)(float)((w0 >> 8) & 15u), (half)(float)((w0 >> 16) & 15u), (half)(float)((w0 >> 24) & 15u)};
        *((half4*)(dst_row + i * 4)) = h0 * sc4 + mn4;
        unsigned int w1 = qb[i] >> nsh;
        half4 h1 = {(half)(float)(w1 & 15u), (half)(float)((w1 >> 8) & 15u), (half)(float)((w1 >> 16) & 15u), (half)(float)((w1 >> 24) & 15u)};
        *((half4*)(dst_row + 16 + i * 4)) = h1 * sc4 + mn4;
      }"""
    return "q4k", 144, lut_decl, lut_load, load_sb, dequant

  raise ValueError(f"Unsupported qtype {qtype}")


@functools.cache
def _gen_moe_wmma_v2_gu_swiglu(
  qtype: int, tokens_total: int, x_rows: int, x_share: int,
  out_features: int, in_features: int, max_tiles: int,
):
  assert qtype in (18, 21, 23, 12) and out_features % 64 == 0 and in_features % 256 == 0
  qstr, bpb, lut_decl, lut_load, load_sb, dequant = _wmma_quant_snippets(qtype)
  row_bytes = (in_features // 256) * bpb
  exp_bytes = out_features * row_bytes
  n_wg_x = out_features // 64
  n_blks = in_features // 256
  x_shift = x_share.bit_length() - 1
  kname = f"rdna3_moe_wmma_v2_gu_swiglu_{qstr}_m32_o{out_features}_i{in_features}_t{tokens_total}_mt{max_tiles}"
  full_x32 = (qtype in (18, 23, 12))
  x_lds_rows = 32 if full_x32 else 16

  if full_x32:
    def wmma_pair(a0, a1):
      return f"""
      if (tile_cnt > 16) {{
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {{
          half16 a_frag  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b0_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          half16 b1_frag = *((const half16*)(&X_lds[(16 + lane16) * 72 + kk * 16]));
          {a0} = WMMA_F16_F32(a_frag, b0_frag, {a0});
          {a1} = WMMA_F16_F32(a_frag, b1_frag, {a1});
        }}
      }} else {{
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {{
          half16 a_frag  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b0_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          {a0} = WMMA_F16_F32(a_frag, b0_frag, {a0});
        }}
      }}"""
    x_sub1_load = f"""
      if (tile_cnt > 16) {{
        int m_abs = 16 + m_loc;
        half4 h0 = {{0,0,0,0}}, h1 = {{0,0,0,0}};
        if (m_abs < tile_cnt) {{
          int xrow = tile_xrow[m_abs];
          const float* xp = x + (size_t)xrow * {in_features}ull + k_base + k_vec;
          float4 v0 = *((const float4*)(xp));
          float4 v1 = *((const float4*)(xp + 4));
          h0 = {{(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w}};
          h1 = {{(half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w}};
        }}
        *((half4*)(&X_lds[(16 + m_loc) * 72 + k_vec]))     = h0;
        *((half4*)(&X_lds[(16 + m_loc) * 72 + k_vec + 4])) = h1;
      }}"""
    def one_pass(ptr_v, a0, a1):
      return f"""
    {{
      {load_sb(ptr_v)}
      #pragma unroll 1
      for (int s = 0; s < 4; s++) {{
        int k_base = blk * 256 + s * 64;
        {dequant}
        half4 h0 = {{0,0,0,0}}, h1 = {{0,0,0,0}};
        if (m_loc < tile_cnt) {{
          int xrow = tile_xrow[m_loc];
          const float* xp = x + (size_t)xrow * {in_features}ull + k_base + k_vec;
          float4 v0 = *((const float4*)(xp));
          float4 v1 = *((const float4*)(xp + 4));
          h0 = {{(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w}};
          h1 = {{(half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w}};
        }}
        *((half4*)(&X_lds[m_loc * 72 + k_vec]))     = h0;
        *((half4*)(&X_lds[m_loc * 72 + k_vec + 4])) = h1;
        {x_sub1_load}
        WG_BARRIER();
        {wmma_pair(a0, a1)}
        WG_BARRIER();
      }}
    }}"""
    blk_loop_body = one_pass("row_ptr_g", "acc_g0", "acc_g1") + one_pass("row_ptr_u", "acc_u0", "acc_u1")
  else:
    def half_pass(ptr_v, a0, a1):
      return f"""
    {{
      {load_sb(ptr_v)}
      #pragma unroll 1
      for (int s = 0; s < 4; s++) {{
        int k_base = blk * 256 + s * 64;
        {dequant}
        half4 h0 = {{0,0,0,0}}, h1 = {{0,0,0,0}};
        if (m_loc < tile_cnt) {{
          int xrow = tile_xrow[m_loc];
          const float* xp = x + (size_t)xrow * {in_features}ull + k_base + k_vec;
          float4 v0 = *((const float4*)(xp));
          float4 v1 = *((const float4*)(xp + 4));
          h0 = {{(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w}};
          h1 = {{(half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w}};
        }}
        *((half4*)(&X_lds[m_loc * 72 + k_vec]))     = h0;
        *((half4*)(&X_lds[m_loc * 72 + k_vec + 4])) = h1;
        WG_BARRIER();
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {{
          half16 a_frag = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          {a0} = WMMA_F16_F32(a_frag, b_frag, {a0});
        }}
        if (tile_cnt > 16) {{
          WG_BARRIER();
          int m_abs = 16 + m_loc;
          half4 h2 = {{0,0,0,0}}, h3 = {{0,0,0,0}};
          if (m_abs < tile_cnt) {{
            int xrow = tile_xrow[m_abs];
            const float* xp = x + (size_t)xrow * {in_features}ull + k_base + k_vec;
            float4 v0 = *((const float4*)(xp));
            float4 v1 = *((const float4*)(xp + 4));
            h2 = {{(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w}};
            h3 = {{(half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w}};
          }}
          *((half4*)(&X_lds[m_loc * 72 + k_vec]))     = h2;
          *((half4*)(&X_lds[m_loc * 72 + k_vec + 4])) = h3;
          WG_BARRIER();
          #pragma unroll 1
          for (int kk = 0; kk < 4; kk++) {{
            half16 a_frag = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
            half16 b_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
            {a1} = WMMA_F16_F32(a_frag, b_frag, {a1});
          }}
        }}
        WG_BARRIER();
      }}
    }}"""
    blk_loop_body = half_pass("row_ptr_g", "acc_g0", "acc_g1") + half_pass("row_ptr_u", "acc_u0", "acc_u1")

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {kname}(
    half* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const float* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_bank_slot,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ meta_out,
    const unsigned int* __restrict__ lut) {{
  SHARED_MEM half W_lds[64 * 72];
  SHARED_MEM half X_lds[{x_lds_rows} * 72];
  SHARED_MEM int  tile_slot[32];
  SHARED_MEM int  tile_xrow[32];
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  int n_tiles = WAVE_UNIFORM(meta_out[0]);
  if (gidx1 >= n_tiles) return;

  int bank_slot = WAVE_UNIFORM(tile_bank_slot[gidx1]);
  int t_start   = WAVE_UNIFORM(tile_start[gidx1]);
  int tile_cnt  = WAVE_UNIFORM(tile_count[gidx1]);

  {lut_load}
  if (tid < 32) {{
    int sl = (tid < tile_cnt) ? sorted_slots[t_start + tid] : 0;
    tile_slot[tid] = sl;
    int xr = sl >> {x_shift};
    tile_xrow[tid] = (xr < {x_rows}) ? xr : 0;
  }}
  WG_BARRIER();

  float8 acc_g0 = {{0,0,0,0,0,0,0,0}};
  float8 acc_g1 = {{0,0,0,0,0,0,0,0}};
  float8 acc_u0 = {{0,0,0,0,0,0,0,0}};
  float8 acc_u1 = {{0,0,0,0,0,0,0,0}};

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int w_row  = tid >> 1;
  int p_half = tid & 1;
  int m_loc  = tid >> 3;
  int k_vec  = (tid & 7) * 8;
  size_t row_off = (size_t)(unsigned int)bank_slot * {exp_bytes}ull + (size_t)(gidx0 * 64 + w_row) * {row_bytes}ull;
  const unsigned char* row_ptr_g = W_gate + row_off;
  const unsigned char* row_ptr_u = W_up + row_off;

  for (int blk = 0; blk < {n_blks}; blk++) {{
    {blk_loop_body}
  }}

  if (lane16 < tile_cnt) {{
    int slot_out = tile_slot[lane16];
    half* dst = out_act + (size_t)slot_out * {out_features}ull + gidx0 * 64 + wave * 16 + half_w;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      float g = acc_g0[j];
      float sig = 1.0f / (1.0f + __builtin_exp2f(g * -1.4426950408889634f));
      dst[j * 2] = (half)(g * sig * acc_u0[j]);
    }}
  }}
  if (tile_cnt > 16 && (16 + lane16) < tile_cnt) {{
    int slot_out = tile_slot[16 + lane16];
    half* dst = out_act + (size_t)slot_out * {out_features}ull + gidx0 * 64 + wave * 16 + half_w;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      float g = acc_g1[j];
      float sig = 1.0f / (1.0f + __builtin_exp2f(g * -1.4426950408889634f));
      dst[j * 2] = (half)(g * sig * acc_u1[j]);
    }}
  }}
}}
"""
  return _PP_TURBO_HIP_COMMON + body, (n_wg_x, max_tiles, 1), (32, 4, 1), kname


@functools.cache
def _gen_moe_wmma_v2_down_reduce(
  qtype: int, tokens_total: int, slots_per_tok: int,
  out_features: int, in_features: int, max_tiles: int,
):
  assert qtype in (21, 23, 12) and out_features % 64 == 0 and in_features % 256 == 0
  qstr, bpb, lut_decl, lut_load, load_sb, dequant = _wmma_quant_snippets(qtype)
  row_bytes = (in_features // 256) * bpb
  exp_bytes = out_features * row_bytes
  n_wg_x = out_features // 64
  n_blks = in_features // 256
  tok_shift = slots_per_tok.bit_length() - 1
  kname = f"rdna3_moe_wmma_v2_dn_red_{qstr}_m32_o{out_features}_i{in_features}_t{tokens_total}_mt{max_tiles}"
  full_x32 = (qtype in (23, 12))
  x_lds_rows = 32 if full_x32 else 16

  if full_x32:
    load_x1 = f"""
      if (tile_cnt > 16) {{
        int m_abs = 16 + m_loc;
        half8 hv = {{0,0,0,0,0,0,0,0}};
        if (m_abs < tile_cnt) {{
          int sl = tile_slot[m_abs];
          hv = *((const half8*)(act_fp16 + (size_t)sl * {in_features}ull + k_base + k_vec));
        }}
        *((half8*)(&X_lds[(16 + m_loc) * 72 + k_vec])) = hv;
      }}"""
    wmma_body = """
      if (tile_cnt > 16) {
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {
          half16 a_frag  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b0_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          half16 b1_frag = *((const half16*)(&X_lds[(16 + lane16) * 72 + kk * 16]));
          acc0 = WMMA_F16_F32(a_frag, b0_frag, acc0);
          acc1 = WMMA_F16_F32(a_frag, b1_frag, acc1);
        }
      } else {
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {
          half16 a_frag  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b0_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          acc0 = WMMA_F16_F32(a_frag, b0_frag, acc0);
        }
      }"""
  else:
    load_x1 = ""
    wmma_body = f"""
      #pragma unroll 1
      for (int kk = 0; kk < 4; kk++) {{
        half16 a_frag = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
        half16 b_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
        acc0 = WMMA_F16_F32(a_frag, b_frag, acc0);
      }}
      if (tile_cnt > 16) {{
        WG_BARRIER();
        int m_abs = 16 + m_loc;
        half8 hv = {{0,0,0,0,0,0,0,0}};
        if (m_abs < tile_cnt) {{
          int sl = tile_slot[m_abs];
          hv = *((const half8*)(act_fp16 + (size_t)sl * {in_features}ull + k_base + k_vec));
        }}
        *((half8*)(&X_lds[m_loc * 72 + k_vec])) = hv;
        WG_BARRIER();
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {{
          half16 a_frag = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b_frag = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          acc1 = WMMA_F16_F32(a_frag, b_frag, acc1);
        }}
      }}"""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {kname}(
    float* __restrict__ out_sum,
    const unsigned char* __restrict__ W_dn,
    const half* __restrict__ act_fp16,
    const float* __restrict__ probs,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_bank_slot,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ meta_out,
    const unsigned int* __restrict__ lut) {{
  SHARED_MEM half W_lds[64 * 72];
  SHARED_MEM half X_lds[{x_lds_rows} * 72];
  SHARED_MEM int  tile_slot[32];
  SHARED_MEM float tile_prob[32];
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  int n_tiles = WAVE_UNIFORM(meta_out[0]);
  if (gidx1 >= n_tiles) return;

  int bank_slot = WAVE_UNIFORM(tile_bank_slot[gidx1]);
  int t_start   = WAVE_UNIFORM(tile_start[gidx1]);
  int tile_cnt  = WAVE_UNIFORM(tile_count[gidx1]);

  {lut_load}
  if (tid < 32) {{
    int sl = (tid < tile_cnt) ? sorted_slots[t_start + tid] : 0;
    tile_slot[tid] = sl;
    tile_prob[tid] = (tid < tile_cnt) ? probs[sl] : 0.0f;
  }}
  WG_BARRIER();

  float8 acc0 = {{0,0,0,0,0,0,0,0}};
  float8 acc1 = {{0,0,0,0,0,0,0,0}};

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int w_row  = tid >> 1;
  int p_half = tid & 1;
  int m_loc  = tid >> 3;
  int k_vec  = (tid & 7) * 8;
  const unsigned char* row_ptr = W_dn + (size_t)(unsigned int)bank_slot * {exp_bytes}ull + (size_t)(gidx0 * 64 + w_row) * {row_bytes}ull;

  for (int blk = 0; blk < {n_blks}; blk++) {{
    {load_sb("row_ptr")}

    #pragma unroll 1
    for (int s = 0; s < 4; s++) {{
      int k_base = blk * 256 + s * 64;
      {dequant}

      half8 hv = {{0,0,0,0,0,0,0,0}};
      if (m_loc < tile_cnt) {{
        int sl = tile_slot[m_loc];
        hv = *((const half8*)(act_fp16 + (size_t)sl * {in_features}ull + k_base + k_vec));
      }}
      *((half8*)(&X_lds[m_loc * 72 + k_vec])) = hv;
      {load_x1}
      WG_BARRIER();

      {wmma_body}
      WG_BARRIER();
    }}
  }}

  if (lane16 < tile_cnt) {{
    int tok_out = tile_slot[lane16] >> {tok_shift};
    float p = tile_prob[lane16];
    float* dst = out_sum + (size_t)tok_out * {out_features}ull + gidx0 * 64 + wave * 16 + half_w;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      ATOMIC_ADD_F32(&dst[j * 2], acc0[j] * p);
    }}
  }}
  if (tile_cnt > 16 && (16 + lane16) < tile_cnt) {{
    int tok_out = tile_slot[16 + lane16] >> {tok_shift};
    float p = tile_prob[16 + lane16];
    float* dst = out_sum + (size_t)tok_out * {out_features}ull + gidx0 * 64 + wave * 16 + half_w;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      ATOMIC_ADD_F32(&dst[j * 2], acc1[j] * p);
    }}
  }}
}}
"""
  return _PP_TURBO_HIP_COMMON + body, (n_wg_x, max_tiles, 1), (32, 4, 1), kname


def can_fused_wmma_prefill_layer(
  qt_g: int | None, qt_u: int | None, qt_d: int | None,
  Tm: int, slots: int, inter_f: int, hid_f: int, num_experts: int,
  arch: int | None, std_swiglu: bool, dev: str | tuple[str, ...] | None,
) -> bool:
  if not RDNA3_FUSED_WMMA_PREFILL or not RDNA3_WMMA_PREFILL or not std_swiglu:
    return False
  if arch != 11 or not isinstance(dev, str) or Tm < RDNA3_WMMA_PREFILL_MIN_T:
    return False
  if qt_g != qt_u or qt_g not in (18, 21, 23, 12) or qt_d not in (21, 23, 12):
    return False
  if slots < 1 or (slots & (slots - 1)) != 0:
    return False
  if inter_f < 256 or inter_f % 256 != 0 or hid_f < 256 or hid_f % 256 != 0:
    return False
  return 1 <= num_experts <= 512




# =============================================================================
# PP TURBO v3+: Coalesced b128+DPP_XOR1 IQ3_XXS/IQ3_S + fp16 X + Non-Interleaved
# W_gate/W_up + Multi-N-Chunk (APU 2/4, dGPU 1/2) + Dynamic M_TILE=64 (cs>=512)!
# =============================================================================
def _v3_quant_snippets(qtype: int):
  if qtype == 18:  # IQ3_XXS: 98 B/sb -> 4 loads/sb (1xb16 + 3xb128) + 6 DPP_XOR1!
    lut_decl = "SHARED_MEM u2_a4 lds_lut[256];"
    lut_load = """
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    int idx = i * 128 + tid;
    unsigned int v = lut[idx];
    lds_lut[idx].x = pack_h2_rne((float)(v & 255u) * 0.015625f, (float)((v >> 8) & 255u) * 0.015625f);
    lds_lut[idx].y = pack_h2_rne((float)((v >> 16) & 255u) * 0.015625f, (float)((v >> 24) & 255u) * 0.015625f);
  }"""
    def load_sb(row_ptr_var: str):
      return f"""
      const unsigned char* blk_ptr = {row_ptr_var} + (size_t)blk * 98ull;
      float d32 = (float)(__builtin_bit_cast(half, *((const unsigned short*)(blk_ptr)))) * 32.0f;
      u4_a2 q0 = *((const u4_a2*)(blk_ptr + 2 + p_half * 32));
      u4_a2 q1 = *((const u4_a2*)(blk_ptr + 18 + p_half * 32));
      u4_a2 sc = *((const u4_a2*)(blk_ptr + 66 + p_half * 16));
      unsigned int rx0a = DPP_XOR1(p_half ? q0[0] : q0[2]);
      unsigned int rx0b = DPP_XOR1(p_half ? q0[1] : q0[3]);
      unsigned int rx1a = DPP_XOR1(p_half ? q1[0] : q1[2]);
      unsigned int rx1b = DPP_XOR1(p_half ? q1[1] : q1[3]);
      unsigned int rsc0 = DPP_XOR1(p_half ? sc[0] : sc[1]);
      unsigned int rsc1 = DPP_XOR1(p_half ? sc[2] : sc[3]);
      u2_a4 qs_arr[4];
      unsigned int sc_arr[4];
      qs_arr[0] = p_half ? make_u2(rx0a, rx0b) : make_u2(q0[0], q0[1]);
      qs_arr[1] = p_half ? make_u2(rx1a, rx1b) : make_u2(q1[0], q1[1]);
      qs_arr[2] = p_half ? make_u2(q0[2], q0[3]) : make_u2(rx0a, rx0b);
      qs_arr[3] = p_half ? make_u2(q1[2], q1[3]) : make_u2(rx1a, rx1b);
      sc_arr[0] = p_half ? rsc0 : sc[0];
      sc_arr[1] = p_half ? rsc1 : sc[2];
      sc_arr[2] = p_half ? sc[1] : rsc0;
      sc_arr[3] = p_half ? sc[3] : rsc1;"""
    dequant = """
      u2_a4 qs = qs_arr[s];
      unsigned int sc_word = sc_arr[s];
      half sc_h = (half)(d32 * ((float)(sc_word >> 28) + 0.5f));
      half4 sc4 = {sc_h, sc_h, sc_h, sc_h};
      half* dst_row = &W_lds[w_row * 72 + p_half * 32];
      #pragma unroll
      for (int g = 0; g < 4; g++) {
        unsigned int idx7 = (sc_word >> (g * 7)) & 127u;
        unsigned int signs8 = idx7 | (((unsigned int)__builtin_popcount(idx7) & 1u) << 7);
        unsigned int qw = (g < 2) ? qs.x : qs.y;
        unsigned int sh = (g & 1) * 16;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
          unsigned int b = (qw >> (sh + j * 8)) & 255u;
          u2_a4 gv = lds_lut[b];
          unsigned int s4 = signs8 >> (j * 4);
          unsigned int s2 = s4 >> 2;
          gv.x ^= (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
          gv.y ^= (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
          *((half4*)(dst_row + g * 8 + j * 4)) = u2_to_half4(gv) * sc4;
        }
      }"""
    return "iq3xxs", 98, 2048, lut_decl, lut_load, load_sb, dequant

  if qtype == 21:  # IQ3_S: 110 B/sb -> 6 loads/sb (1xb16 + 3xb128 + 1xb64 + 1xb32) + 6 DPP_XOR1!
    lut_decl = "SHARED_MEM u2_a4 lds_lut[512];"
    lut_load = """
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    int idx = i * 128 + tid;
    unsigned int v = lut[idx];
    lds_lut[idx].x = pack_h2_rne((float)(v & 255u), (float)((v >> 8) & 255u));
    lds_lut[idx].y = pack_h2_rne((float)((v >> 16) & 255u), (float)((v >> 24) & 255u));
  }"""
    def load_sb(row_ptr_var: str):
      return f"""
      const unsigned char* blk_ptr = {row_ptr_var} + (size_t)blk * 110ull;
      float d_f = (float)(__builtin_bit_cast(half, *((const unsigned short*)(blk_ptr))));
      u4_a2 q0 = *((const u4_a2*)(blk_ptr + 2 + p_half * 32));
      u4_a2 q1 = *((const u4_a2*)(blk_ptr + 18 + p_half * 32));
      u2_a2 qh = *((const u2_a2*)(blk_ptr + 66));
      u4_a2 sg = *((const u4_a2*)(blk_ptr + 74 + p_half * 16));
      unsigned int sc_all = *((const u1_a2*)(blk_ptr + 106));
      unsigned int rx0a = DPP_XOR1(p_half ? q0[0] : q0[2]);
      unsigned int rx0b = DPP_XOR1(p_half ? q0[1] : q0[3]);
      unsigned int rx1a = DPP_XOR1(p_half ? q1[0] : q1[2]);
      unsigned int rx1b = DPP_XOR1(p_half ? q1[1] : q1[3]);
      unsigned int rsg0 = DPP_XOR1(p_half ? sg[0] : sg[1]);
      unsigned int rsg1 = DPP_XOR1(p_half ? sg[2] : sg[3]);
      u2_a4 qs_arr[4];
      unsigned int sg_arr[4];
      qs_arr[0] = p_half ? make_u2(rx0a, rx0b) : make_u2(q0[0], q0[1]);
      qs_arr[1] = p_half ? make_u2(rx1a, rx1b) : make_u2(q1[0], q1[1]);
      qs_arr[2] = p_half ? make_u2(q0[2], q0[3]) : make_u2(rx0a, rx0b);
      qs_arr[3] = p_half ? make_u2(q1[2], q1[3]) : make_u2(rx1a, rx1b);
      sg_arr[0] = p_half ? rsg0 : sg[0];
      sg_arr[1] = p_half ? rsg1 : sg[2];
      sg_arr[2] = p_half ? sg[1] : rsg0;
      sg_arr[3] = p_half ? sg[3] : rsg1;
      unsigned int qh_lo = qh.x, qh_hi = qh.y;"""
    dequant = """
      u2_a4 qs = qs_arr[s];
      unsigned int signs = sg_arr[s];
      int ts = s * 2 + p_half;
      unsigned int qh_byte = ((ts < 4 ? qh_lo : qh_hi) >> ((ts & 3) * 8)) & 255u;
      unsigned int sc4_i = (sc_all >> (ts * 4)) & 15u;
      half sc_h = (half)(d_f * (float)(1u + (sc4_i << 1)));
      half4 sc4 = {sc_h, sc_h, sc_h, sc_h};
      half* dst_row = &W_lds[w_row * 72 + p_half * 32];
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        unsigned int qw = (k < 4) ? qs.x : qs.y;
        unsigned int b = (qw >> ((k & 3) * 8)) & 255u;
        unsigned int idx9 = b | ((((unsigned int)qh_byte >> k) & 1u) << 8);
        u2_a4 gv = lds_lut[idx9];
        unsigned int s4 = (signs >> (k * 4)) & 15u;
        unsigned int s2 = s4 >> 2;
        gv.x ^= (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
        gv.y ^= (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
        *((half4*)(dst_row + k * 4)) = u2_to_half4(gv) * sc4;
      }"""
    return "iq3s", 110, 4096, lut_decl, lut_load, load_sb, dequant

  if qtype == 23:
    qname, sb_bytes, lut_decl, lut_load, load_sb, dequant = _wmma_quant_snippets(23)
    return qname, sb_bytes, 32, lut_decl, lut_load, load_sb, dequant

  if qtype == 12:
    qname, sb_bytes, lut_decl, lut_load, load_sb, dequant = _wmma_quant_snippets(12)
    return qname, sb_bytes, 0, lut_decl, lut_load, load_sb, dequant

  raise ValueError(f"unsupported qtype {qtype}")


def _build_v3_wmma_sweep(
  acc_prefix: str, n_blks: int, load_sb_code: str, dequant_code: str,
  x_buf: str, x_idx_expr_fn, in_features: int, m_tile: int, x_lds_rows: int,
):
  assert m_tile in (16, 32, 64) and x_lds_rows in (16, 32)
  if m_tile == 32 and x_lds_rows == 32:
    return f"""
    for (int blk = 0; blk < {n_blks}; blk++) {{
      {load_sb_code}
      #pragma unroll 1
      for (int s = 0; s < 4; s++) {{
        int k_base = blk * 256 + s * 64;
        {dequant_code}
        half8 hv0 = {{0,0,0,0,0,0,0,0}};
        if (m_loc < tile_cnt) {{
          int idx0 = {x_idx_expr_fn("m_loc")};
          hv0 = *((const half8*)({x_buf} + (size_t)idx0 * {in_features}ull + k_base + k_vec));
        }}
        *((half8*)(&X_lds[m_loc * 72 + k_vec])) = hv0;
        if (tile_cnt > 16) {{
          int m1 = 16 + m_loc;
          half8 hv1 = {{0,0,0,0,0,0,0,0}};
          if (m1 < tile_cnt) {{
            int idx1 = {x_idx_expr_fn("m1")};
            hv1 = *((const half8*)({x_buf} + (size_t)idx1 * {in_features}ull + k_base + k_vec));
          }}
          *((half8*)(&X_lds[m1 * 72 + k_vec])) = hv1;
        }}
        WG_BARRIER();
        if (tile_cnt > 16) {{
          #pragma unroll 1
          for (int kk = 0; kk < 4; kk++) {{
            half16 a_f  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
            half16 b0_f = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
            half16 b1_f = *((const half16*)(&X_lds[(16 + lane16) * 72 + kk * 16]));
            {acc_prefix}0 = WMMA_F16_F32(a_f, b0_f, {acc_prefix}0);
            {acc_prefix}1 = WMMA_F16_F32(a_f, b1_f, {acc_prefix}1);
          }}
        }} else {{
          #pragma unroll 1
          for (int kk = 0; kk < 4; kk++) {{
            half16 a_f  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
            half16 b0_f = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
            {acc_prefix}0 = WMMA_F16_F32(a_f, b0_f, {acc_prefix}0);
          }}
        }}
        WG_BARRIER();
      }}
    }}"""
  if m_tile == 64 and x_lds_rows == 32:
    return f"""
    for (int blk = 0; blk < {n_blks}; blk++) {{
      {load_sb_code}
      #pragma unroll 1
      for (int s = 0; s < 4; s++) {{
        int k_base = blk * 256 + s * 64;
        {dequant_code}
        half8 hv0 = {{0,0,0,0,0,0,0,0}};
        if (m_loc < tile_cnt) {{
          int idx0 = {x_idx_expr_fn("m_loc")};
          hv0 = *((const half8*)({x_buf} + (size_t)idx0 * {in_features}ull + k_base + k_vec));
        }}
        *((half8*)(&X_lds[m_loc * 72 + k_vec])) = hv0;
        if (tile_cnt > 16) {{
          int m1 = 16 + m_loc;
          half8 hv1 = {{0,0,0,0,0,0,0,0}};
          if (m1 < tile_cnt) {{
            int idx1 = {x_idx_expr_fn("m1")};
            hv1 = *((const half8*)({x_buf} + (size_t)idx1 * {in_features}ull + k_base + k_vec));
          }}
          *((half8*)(&X_lds[m1 * 72 + k_vec])) = hv1;
        }}
        WG_BARRIER();
        if (tile_cnt > 16) {{
          #pragma unroll 1
          for (int kk = 0; kk < 4; kk++) {{
            half16 a_f  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
            half16 b0_f = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
            half16 b1_f = *((const half16*)(&X_lds[(16 + lane16) * 72 + kk * 16]));
            {acc_prefix}0 = WMMA_F16_F32(a_f, b0_f, {acc_prefix}0);
            {acc_prefix}1 = WMMA_F16_F32(a_f, b1_f, {acc_prefix}1);
          }}
        }} else {{
          #pragma unroll 1
          for (int kk = 0; kk < 4; kk++) {{
            half16 a_f  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
            half16 b0_f = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
            {acc_prefix}0 = WMMA_F16_F32(a_f, b0_f, {acc_prefix}0);
          }}
        }}
        if (tile_cnt > 32) {{
          WG_BARRIER();
          int m2 = 32 + m_loc;
          half8 hv2 = {{0,0,0,0,0,0,0,0}};
          if (m2 < tile_cnt) {{
            int idx2 = {x_idx_expr_fn("m2")};
            hv2 = *((const half8*)({x_buf} + (size_t)idx2 * {in_features}ull + k_base + k_vec));
          }}
          *((half8*)(&X_lds[m_loc * 72 + k_vec])) = hv2;
          if (tile_cnt > 48) {{
            int m3 = 48 + m_loc;
            half8 hv3 = {{0,0,0,0,0,0,0,0}};
            if (m3 < tile_cnt) {{
              int idx3 = {x_idx_expr_fn("m3")};
              hv3 = *((const half8*)({x_buf} + (size_t)idx3 * {in_features}ull + k_base + k_vec));
            }}
            *((half8*)(&X_lds[(16 + m_loc) * 72 + k_vec])) = hv3;
          }}
          WG_BARRIER();
          if (tile_cnt > 48) {{
            #pragma unroll 1
            for (int kk = 0; kk < 4; kk++) {{
              half16 a_f  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
              half16 b2_f = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
              half16 b3_f = *((const half16*)(&X_lds[(16 + lane16) * 72 + kk * 16]));
              {acc_prefix}2 = WMMA_F16_F32(a_f, b2_f, {acc_prefix}2);
              {acc_prefix}3 = WMMA_F16_F32(a_f, b3_f, {acc_prefix}3);
            }}
          }} else {{
            #pragma unroll 1
            for (int kk = 0; kk < 4; kk++) {{
              half16 a_f  = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
              half16 b2_f = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
              {acc_prefix}2 = WMMA_F16_F32(a_f, b2_f, {acc_prefix}2);
            }}
          }}
        }}
        WG_BARRIER();
      }}
    }}"""
  n_msub = m_tile // 16
  extra = ""
  for ms in range(1, n_msub):
    extra += f"""
        if (tile_cnt > {ms * 16}) {{
          WG_BARRIER();
          int m_abs = {ms * 16} + m_loc;
          half8 hvm = {{0,0,0,0,0,0,0,0}};
          if (m_abs < tile_cnt) {{
            int idxm = {x_idx_expr_fn("m_abs")};
            hvm = *((const half8*)({x_buf} + (size_t)idxm * {in_features}ull + k_base + k_vec));
          }}
          *((half8*)(&X_lds[m_loc * 72 + k_vec])) = hvm;
          WG_BARRIER();
          #pragma unroll 1
          for (int kk = 0; kk < 4; kk++) {{
            half16 a_f = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
            half16 b_f = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
            {acc_prefix}{ms} = WMMA_F16_F32(a_f, b_f, {acc_prefix}{ms});
          }}
        }}"""
  return f"""
    for (int blk = 0; blk < {n_blks}; blk++) {{
      {load_sb_code}
      #pragma unroll 1
      for (int s = 0; s < 4; s++) {{
        int k_base = blk * 256 + s * 64;
        {dequant_code}
        half8 hv0 = {{0,0,0,0,0,0,0,0}};
        if (m_loc < tile_cnt) {{
          int idx0 = {x_idx_expr_fn("m_loc")};
          hv0 = *((const half8*)({x_buf} + (size_t)idx0 * {in_features}ull + k_base + k_vec));
        }}
        *((half8*)(&X_lds[m_loc * 72 + k_vec])) = hv0;
        WG_BARRIER();
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {{
          half16 a_f = *((const half16*)(&W_lds[(wave * 16 + lane16) * 72 + kk * 16]));
          half16 b_f = *((const half16*)(&X_lds[lane16 * 72 + kk * 16]));
          {acc_prefix}0 = WMMA_F16_F32(a_f, b_f, {acc_prefix}0);
        }}
        {extra}
        WG_BARRIER();
      }}
    }}"""


@functools.cache
def _gen_moe_wmma_v3_gu_swiglu(
  qtype: int, tokens_total: int, x_rows: int, x_share: int,
  out_features: int, in_features: int, max_tiles: int,
  m_tile: int = 32, n_chunks: int = 2,
):
  assert qtype in (18, 21, 23, 12) and m_tile in (16, 32, 64)
  assert out_features % (64 * n_chunks) == 0 and in_features % 256 == 0
  assert x_share >= 1 and (x_share & (x_share - 1)) == 0
  x_shift = x_share.bit_length() - 1
  qname, sb_bytes, lut_bytes, lut_decl, lut_load, load_sb, dequant = _v3_quant_snippets(qtype)
  n_blks = in_features // 256
  row_bytes = n_blks * sb_bytes
  exp_bytes = out_features * row_bytes
  n_wg_x = out_features // (64 * n_chunks)
  n_msub = m_tile // 16
  base_lds = 64 * 72 * 2 + lut_bytes + m_tile * 8
  x_lds_rows = 32 if (m_tile >= 32 and base_lds + 32 * 72 * 2 <= 16384) else 16
  kname = f"rdna3_moe_v3_gu_{qname}_m{m_tile}_nc{n_chunks}_o{out_features}_i{in_features}_t{tokens_total}_xs{x_share}_mt{max_tiles}"

  sweep_g = _build_v3_wmma_sweep(
    "acc_g", n_blks, load_sb("row_g"), dequant,
    "x_fp16", lambda idx: f"tile_xrow[{idx}]", in_features, m_tile, x_lds_rows,
  )
  sweep_u = _build_v3_wmma_sweep(
    "acc_u", n_blks, load_sb("row_u"), dequant,
    "x_fp16", lambda idx: f"tile_xrow[{idx}]", in_features, m_tile, x_lds_rows,
  )
  acc_decls = "\n".join(
    f"    float8 acc_g{ms} = {{0,0,0,0,0,0,0,0}}; float8 acc_u{ms} = {{0,0,0,0,0,0,0,0}};"
    for ms in range(n_msub)
  )
  epilogue = ""
  for ms in range(n_msub):
    cond = "lane16 < tile_cnt" if ms == 0 else f"tile_cnt > {ms * 16} && ({ms * 16} + lane16) < tile_cnt"
    epilogue += f"""
    if ({cond}) {{
      int slot_out = tile_slot[{ms * 16} + lane16];
      half* dst = out_act + (size_t)slot_out * {out_features}ull + row_chunk_base + wave * 16 + half_w;
      #pragma unroll
      for (int j = 0; j < 8; j++) {{
        float g = acc_g{ms}[j];
        float sig = 1.0f / (1.0f + __builtin_exp2f(g * -1.4426950408889634f));
        dst[j * 2] = (half)(g * sig * acc_u{ms}[j]);
      }}
    }}"""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {kname}(
    half* __restrict__ out_act,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const half* __restrict__ x_fp16,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_bank_slot,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ meta_out,
    const unsigned int* __restrict__ lut) {{
  SHARED_MEM half W_lds[64 * 72];
  SHARED_MEM half X_lds[{x_lds_rows} * 72];
  SHARED_MEM int  tile_slot[{m_tile}];
  SHARED_MEM int  tile_xrow[{m_tile}];
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  int n_tiles = WAVE_UNIFORM(meta_out[0]);
  if (gidx1 >= n_tiles) return;

  int bank_slot = WAVE_UNIFORM(tile_bank_slot[gidx1]);
  int t_start   = WAVE_UNIFORM(tile_start[gidx1]);
  int tile_cnt  = WAVE_UNIFORM(tile_count[gidx1]);

  {lut_load}
  if (tid < {m_tile}) {{
    int sl = (tid < tile_cnt) ? sorted_slots[t_start + tid] : 0;
    tile_slot[tid] = sl;
    int xr = sl >> {x_shift};
    tile_xrow[tid] = (xr < {x_rows}) ? xr : 0;
  }}
  WG_BARRIER();

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int w_row  = tid >> 1;
  int p_half = tid & 1;
  int m_loc  = tid >> 3;
  int k_vec  = (tid & 7) * 8;
  size_t exp_off = (size_t)(unsigned int)bank_slot * {exp_bytes}ull;

  #pragma unroll 1
  for (int nc = 0; nc < {n_chunks}; nc++) {{
    int row_chunk_base = (gidx0 * {n_chunks} + nc) * 64;
    size_t row_off = exp_off + (size_t)(row_chunk_base + w_row) * {row_bytes}ull;
    const unsigned char* row_g = W_gate + row_off;
    const unsigned char* row_u = W_up + row_off;
{acc_decls}
    {sweep_g}
    {sweep_u}
    {epilogue}
  }}
}}
"""
  return _PP_TURBO_HIP_COMMON + body, (n_wg_x, max_tiles, 1), (32, 4, 1), kname


@functools.cache
def _gen_moe_wmma_v3_down_reduce(
  qtype: int, tokens_total: int, slots_per_tok: int,
  out_features: int, in_features: int, max_tiles: int,
  m_tile: int = 32, n_chunks: int = 4,
):
  assert qtype in (21, 23, 12) and m_tile in (16, 32, 64)
  assert out_features % (64 * n_chunks) == 0 and in_features % 256 == 0
  assert slots_per_tok >= 1 and (slots_per_tok & (slots_per_tok - 1)) == 0
  tok_shift = slots_per_tok.bit_length() - 1
  qname, sb_bytes, lut_bytes, lut_decl, lut_load, load_sb, dequant = _v3_quant_snippets(qtype)
  n_blks = in_features // 256
  row_bytes = n_blks * sb_bytes
  exp_bytes = out_features * row_bytes
  n_wg_x = out_features // (64 * n_chunks)
  n_msub = m_tile // 16
  base_lds = 64 * 72 * 2 + lut_bytes + m_tile * 8
  x_lds_rows = 32 if (m_tile >= 32 and base_lds + 32 * 72 * 2 <= 16384) else 16
  kname = f"rdna3_moe_v3_dn_{qname}_m{m_tile}_nc{n_chunks}_o{out_features}_i{in_features}_t{tokens_total}_s{slots_per_tok}_mt{max_tiles}"

  sweep = _build_v3_wmma_sweep(
    "acc", n_blks, load_sb("row_ptr"), dequant,
    "act_fp16", lambda idx: f"tile_slot[{idx}]", in_features, m_tile, x_lds_rows,
  )
  acc_decls = "\n".join(f"    float8 acc{ms} = {{0,0,0,0,0,0,0,0}};" for ms in range(n_msub))
  epilogue = ""
  for ms in range(n_msub):
    cond = "lane16 < tile_cnt" if ms == 0 else f"tile_cnt > {ms * 16} && ({ms * 16} + lane16) < tile_cnt"
    epilogue += f"""
    if ({cond}) {{
      int tok_out = tile_slot[{ms * 16} + lane16] >> {tok_shift};
      float p = tile_prob[{ms * 16} + lane16];
      float* dst = out_sum + (size_t)tok_out * {out_features}ull + row_chunk_base + wave * 16 + half_w;
      #pragma unroll
      for (int j = 0; j < 8; j++) ATOMIC_ADD_F32(&dst[j * 2], acc{ms}[j] * p);
    }}"""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, 128))) {kname}(
    float* __restrict__ out_sum,
    const unsigned char* __restrict__ W_dn,
    const half* __restrict__ act_fp16,
    const float* __restrict__ probs,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_bank_slot,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ meta_out,
    const unsigned int* __restrict__ lut) {{
  SHARED_MEM half W_lds[64 * 72];
  SHARED_MEM half X_lds[{x_lds_rows} * 72];
  SHARED_MEM int  tile_slot[{m_tile}];
  SHARED_MEM float tile_prob[{m_tile}];
  {lut_decl}

  int gidx0 = (int)__ockl_get_group_id(0);
  int gidx1 = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);
  int wave  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = wave * 32 + lane;

  int n_tiles = WAVE_UNIFORM(meta_out[0]);
  if (gidx1 >= n_tiles) return;

  int bank_slot = WAVE_UNIFORM(tile_bank_slot[gidx1]);
  int t_start   = WAVE_UNIFORM(tile_start[gidx1]);
  int tile_cnt  = WAVE_UNIFORM(tile_count[gidx1]);

  {lut_load}
  if (tid < {m_tile}) {{
    int sl = (tid < tile_cnt) ? sorted_slots[t_start + tid] : 0;
    tile_slot[tid] = sl;
    tile_prob[tid] = (tid < tile_cnt) ? probs[sl] : 0.0f;
  }}
  WG_BARRIER();

  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int w_row  = tid >> 1;
  int p_half = tid & 1;
  int m_loc  = tid >> 3;
  int k_vec  = (tid & 7) * 8;
  size_t exp_off = (size_t)(unsigned int)bank_slot * {exp_bytes}ull;

  #pragma unroll 1
  for (int nc = 0; nc < {n_chunks}; nc++) {{
    int row_chunk_base = (gidx0 * {n_chunks} + nc) * 64;
    const unsigned char* row_ptr = W_dn + exp_off + (size_t)(row_chunk_base + w_row) * {row_bytes}ull;
{acc_decls}
    {sweep}
    {epilogue}
  }}
}}
"""
  return _PP_TURBO_HIP_COMMON + body, (n_wg_x, max_tiles, 1), (32, 4, 1), kname


def _pick_n_chunks(out_f: int, target: int) -> int:
  n64 = out_f // 64
  nc = max(1, target)
  while nc > 1 and (n64 % nc != 0):
    nc -= 1
  return nc


def fused_wmma_prefill_layer(
  x: Tensor,
  wg_raw: Tensor,
  wu_raw: Tensor,
  wd_raw: Tensor,
  sel_local: Tensor,
  slot_map: Tensor,
  probs: Tensor,
  qt_gu: int,
  qt_dn: int,
  n_slots: int,
  inter_f: int,
  hid_f: int,
  num_experts: int,
  *,
  lut_gu: Tensor | None = None,
  lut_dn: Tensor | None = None,
) -> Tensor:
  """
  Full fused RDNA3 WMMAv3+ MoE prefill layer (ALL 4 Qwen4 quant combos on AMD:0 & AMD:1!):
    1) rdna3_moe_route_v2 (M32 for Tm<512, M64 for Tm>=512 — shared across gate+up+down!)
    2) rdna3_moe_v3_gu (b128+DPP_XOR1 IQ3_XXS/IQ3_S, fp16 X, non-interleaved W_gate then W_up, nc=2 APU / nc=1 dGPU)
    3) rdna3_zero_f32 -> zero [B*Tm, hid_f]
    4) rdna3_moe_v3_dn (b128+DPP_XOR1 IQ3_S, fp16 act_s, nc=4 APU / nc=2 dGPU + global_atomic_add_f32!)
  Toggle RDNA3_WMMA_V3=0 to fall back to v2 for instant A/B.
  """
  dev = wg_raw.device
  assert isinstance(dev, str)
  T = sel_local.shape[1]
  is_sym = not isinstance(T, int)
  sel_p = sel_local.pad_to(sel_local.max_shape, value=-1) if is_sym else sel_local
  x_p = x.pad_to(x.max_shape) if is_sym else x
  probs_p = probs.pad_to(probs.max_shape, value=0.0) if is_sym else probs

  B, Tm, slots = (int(s) for s in sel_p.shape[-3:])
  tokens_total = B * Tm * slots
  x_rows = B * Tm

  sel_flat = (sel_p if sel_p.dtype == dtypes.int32 else sel_p.cast(dtypes.int32)).reshape(tokens_total).contiguous()
  probs_flat = (probs_p if probs_p.dtype == dtypes.float32 else probs_p.float()).reshape(tokens_total).contiguous()

  l_gu = _get_lut_tensor(qt_gu, dev) if lut_gu is None else (lut_gu if isinstance(lut_gu, Tensor) else Tensor(lut_gu)).contiguous()
  l_dn = _get_lut_tensor(qt_dn, dev) if lut_dn is None else (lut_dn if isinstance(lut_dn, Tensor) else Tensor(lut_dn)).contiguous()

  if RDNA3_WMMA_V3:
    is_apu = _is_apu_device(dev)
    m_tile = RDNA3_WMMA_V3_MTILE if RDNA3_WMMA_V3_MTILE in (16, 32, 64) else (64 if Tm >= 512 else 32)
    gu_nc = _pick_n_chunks(inter_f, RDNA3_WMMA_V3_GU_NC or (2 if is_apu else 1))
    dn_nc = _pick_n_chunks(hid_f, RDNA3_WMMA_V3_DN_NC or (4 if is_apu else 2))
    x_fp16 = (x_p if x_p.dtype == dtypes.float16 else x_p.half()).reshape(x_rows, hid_f).contiguous()

    ss, tbs, ts, tc, mo, max_tiles = rdna3_moe_route_v2(sel_flat, slot_map, tokens_total, num_experts, n_slots, m_tile=m_tile)
    gu_src, gu_gs, gu_ls, gu_kn = _gen_moe_wmma_v3_gu_swiglu(
      qt_gu, tokens_total, x_rows, slots, inter_f, hid_f, max_tiles, m_tile=m_tile, n_chunks=gu_nc,
    )
    act_fp16 = _launch_hip((tokens_total, inter_f), dtypes.float16, dev, gu_kn, gu_src, gu_gs, gu_ls,
                           wg_raw, wu_raw, x_fp16, ss, tbs, ts, tc, mo, l_gu)
    z_src, z_gs, z_ls, z_kn = _gen_zero_f32(x_rows * hid_f)
    out_zero = _launch_hip((x_rows, hid_f), dtypes.float32, dev, z_kn, z_src, z_gs, z_ls)
    dn_src, dn_gs, dn_ls, dn_kn = _gen_moe_wmma_v3_down_reduce(
      qt_dn, tokens_total, slots, hid_f, inter_f, max_tiles, m_tile=m_tile, n_chunks=dn_nc,
    )
    out_sum = _launch_hip_inplace(out_zero, dev, dn_kn, dn_src, dn_gs, dn_ls,
                                  wd_raw, act_fp16, probs_flat, ss, tbs, ts, tc, mo, l_dn)
    ret = out_sum.reshape(B, Tm, hid_f)
    return ret if not is_sym else ret[:, :T, :]

  x_flat = (x_p if x_p.dtype == dtypes.float32 else x_p.float()).reshape(x_rows, hid_f).contiguous()
  ss, tbs, ts, tc, mo, max_tiles = rdna3_moe_route_v2(sel_flat, slot_map, tokens_total, num_experts, n_slots, m_tile=32)
  gu_src, gu_gs, gu_ls, gu_kn = _gen_moe_wmma_v2_gu_swiglu(qt_gu, tokens_total, x_rows, slots, inter_f, hid_f, max_tiles)
  act_fp16 = _launch_hip((tokens_total, inter_f), dtypes.float16, dev, gu_kn, gu_src, gu_gs, gu_ls,
                         wg_raw, wu_raw, x_flat, ss, tbs, ts, tc, mo, l_gu)
  z_src, z_gs, z_ls, z_kn = _gen_zero_f32(x_rows * hid_f)
  out_zero = _launch_hip((x_rows, hid_f), dtypes.float32, dev, z_kn, z_src, z_gs, z_ls)
  dn_src, dn_gs, dn_ls, dn_kn = _gen_moe_wmma_v2_down_reduce(qt_dn, tokens_total, slots, hid_f, inter_f, max_tiles)
  out_sum = _launch_hip_inplace(out_zero, dev, dn_kn, dn_src, dn_gs, dn_ls,
                                wd_raw, act_fp16, probs_flat, ss, tbs, ts, tc, mo, l_dn)
  ret = out_sum.reshape(B, Tm, hid_f)
  return ret if not is_sym else ret[:, :T, :]
