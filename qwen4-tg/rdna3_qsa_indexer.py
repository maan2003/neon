"""Ultra-fast 2-Kernel Zero-Spill RDNA3 (gfx1102 / gfx1103) QSA Indexer (Score + Exact Radix Top-K Mask).

Replaces the 16-17 serial TinyGrad kernels in `Indexer.qsa_picked_pools` (which burn ~1.5-1.8 ms/layer
= ~15.6 ms/round at pos >= 2048, P = 8192) with 2 zero-spill Wave32 HIP kernels:

  1. `rdna3_idx_score`:
       - Reads `cache_kp[b, 0..n_valid_max-1, 0..D-1]` (FP16) ONCE across all T_q <= 4 queries & H heads
         using coalesced wave32 vector loads (zero LDS, zero barriers, dynamic early-exit at n_valid_max!).
       - Computes exact `score[b, t, p] = sum_h (ReLU(dot(iq[b, t, h], kp[b, p])) * D^-0.5) >= 0.0f`
         and writes ordered IEEE-754 uint32 (`float_to_nonneg_u32(score)`).
       - Early-returns immediately when `n_valid_max <= k_pools` (pos < 2048).
  2. `rdna3_idx_topk_mask`:
       - 1 WG (256 threads) per (b, t).
       - When `n_valid <= k_pools`: fast path sets `picked[p] = (p < n_valid)` without reading scores.
       - When `n_valid > k_pools`: loads `scores[0..n_valid-1]` ONCE into registers (for P <= 8192: 32 VGPRs)
         and runs an exact 3-pass 11+10+10 = 31-bit IEEE-754 radix selection in 8 KiB LDS -> finds the
         100% bit-exact uint32 threshold & exact remaining tie count `rem`, then writes `picked[b, 1, t, p]`
         (bool) with exact ascending-index tie-breaking via RDNA3 `ballot_w32`.

Env toggle:
  - RDNA3_QSA_INDEXER=1 (default 1; set 0 to fall back to stock TinyGrad `qsa_picked_pools`)

CPU-only verification (ZERO GPU runs):
  PYTHONPATH=tinygrad:. DEV=NULL:HIP:gfx1102 python3 rdna3_qsa_indexer.py --verify-all
"""
from __future__ import annotations

import argparse
import functools
import math
import os
import struct
import shutil
import subprocess
import tempfile
from dataclasses import replace as _dc_replace
from typing import Any


def is_rdna3_qsa_indexer_enabled() -> bool:
  return os.environ.get("RDNA3_QSA_INDEXER", "1") != "0"


def is_rdna3_idx_score_wmma_enabled() -> bool:
  return os.environ.get("RDNA3_IDX_SCORE_WMMA", "1") != "0"


def can_rdna3_qsa_indexer(
  device: Any,
  H: int,
  D: int,
  T_q: Any,
  P: int,
  kpool: int,
  k_pools: int,
) -> bool:
  if not is_rdna3_qsa_indexer_enabled():
    return False
  if not isinstance(device, str):
    return False
  if not (device.startswith("AMD") or device.startswith("NULL")):
    return False
  if isinstance(T_q, int):
    if T_q < 1:
      return False
  else:
    vmax = getattr(T_q, "vmax", None)
    if not isinstance(vmax, int) or vmax < 1:
      return False
  if D not in (64, 128, 256) or H < 1 or H > 16:
    return False
  if P < 1 or kpool < 1 or k_pools < 1:
    return False
  try:
    from tinygrad import Device
    # IMPORTANT: Use `Device.target_for(device)` (NOT `Device[device]`!) so this works inside
    # `@function(precompile=True)` where `ALLOW_DEVICE_USAGE=0` would otherwise raise AssertionError!
    tgt = str(Device.target_for(device)).lower()
    return ("gfx11" in tgt) or ("gfx12" in tgt) or ("(11," in tgt) or ("(12," in tgt)
  except Exception:
    return False


_HIP_PREAMBLE = r"""#ifndef __CPU_WAVE32_SIM__
typedef long unsigned int size_t;
typedef unsigned int uint32_t;
typedef unsigned char uint8_t;
typedef unsigned int uint2 __attribute__((ext_vector_type(2)));
typedef unsigned int uint4 __attribute__((ext_vector_type(4)));
typedef _Float16 half2 __attribute__((ext_vector_type(2)));
typedef _Float16 half4 __attribute__((ext_vector_type(4)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
#define IDX_HALF _Float16
#define IDX_GLOBAL __attribute__((global))
#define IDX_DEVICE __attribute__((device))
#define IDX_LAUNCH_BOUNDS(n) __attribute__((amdgpu_flat_work_group_size(n, n)))
#define IDX_SHARED __attribute__((shared, aligned(16)))
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
static inline IDX_DEVICE int idx_tid() { return (int)__ockl_get_local_id(0); }
static inline IDX_DEVICE int idx_bid_x() { return (int)__ockl_get_group_id(0); }
static inline IDX_DEVICE int idx_bid_y() { return (int)__ockl_get_group_id(1); }
static inline IDX_DEVICE int idx_bid_z() { return (int)__ockl_get_group_id(2); }
static inline IDX_DEVICE void idx_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
static inline IDX_DEVICE float idx_wave32_sum_f32(float v) {
  int a = __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x76543210u, 0xfedcba98u, false, false);
  v += __builtin_bit_cast(float, a);
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 360, 15, 15, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 356, 15, 15, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 354, 15, 15, true));
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 353, 15, 15, true));
  return v;
}
static inline IDX_DEVICE uint32_t idx_ballot_w32(int pred) {
  return (uint32_t)__builtin_amdgcn_ballot_w32(pred != 0);
}
static inline IDX_DEVICE uint32_t idx_popcnt32(uint32_t x) {
  return (uint32_t)__builtin_popcount(x);
}
static inline IDX_DEVICE uint32_t idx_f32_to_nonneg_u32(float v) {
  // Normalize -0.0f and NaN to +0.0f; every valid QSA score is >= 0.0f so bit-cast is monotone!
  float clean = (v > 0.0f) ? v : 0.0f;
  return __builtin_bit_cast(uint32_t, clean);
}
static inline IDX_DEVICE float idx_shfl_xor8_f32(float v) {
  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 360, 15, 15, true));
}
static inline IDX_DEVICE float idx_rsqf(float x) {
  return __builtin_amdgcn_rsqf(x);
}
static inline IDX_DEVICE int idx_tree_parent(uint32_t parent_pack, int node) {
  int p = (int)((parent_pack >> ((unsigned int)node << 2)) & 0xFu);
  return (p == 0xF) ? -1 : p;
}
static inline IDX_DEVICE void idx_lds_inc(uint32_t* addr) {
  __atomic_fetch_add(addr, 1u, __ATOMIC_RELAXED);
}
#endif
"""


# ---------------------------------------------------------------------------
# Kernel 1: Coalesced Wave32 QSA Score Projection (`iq @ kp^T -> ReLU * D^-0.5 -> sum_h`)
# ---------------------------------------------------------------------------
@functools.cache
def render_qsa_idx_score_hip(
  B: int,
  T_q: int,
  H: int,
  D: int,
  P: int,
  kpool: int,
  k_pools: int,
  pos_offset: int = 0,
  grid_x: int = 128,
  dynamic_t: bool = False,
  tree_mode: bool = False,
  N_kg: int = 32768,
  freqs_dim: int = 64,
  eps: float = 1e-6,
  rope_interleave: bool = False,
  kw_u8: bool = False,
  fn_name: str | None = None,
  include_preamble: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  assert D in (64, 128, 256), f"Unsupported D={D}"
  dpl = D // 32  # 2, 4, or 8 dims per wave32 lane
  qt = min(T_q, 4)  # handle up to 4 queries per single read of cache_kp!
  n_qt = (T_q + qt - 1) // qt
  scale = 1.0 / math.sqrt(float(D))
  off_tag = f"_O{pos_offset}" if pos_offset else ""
  dyn_tag = "_dynT" if dynamic_t else ""
  tree_tag = f"_tree_i{1 if rope_interleave else 0}_u{1 if kw_u8 else 0}" if tree_mode else ""
  if fn_name is None:
    fn_name = f"rdna3_idx_score_B{B}_T{T_q}_H{H}_D{D}_P{P}_kp{kpool}_K{k_pools}_gx{grid_x}{off_tag}{dyn_tag}{tree_tag}"

  if dpl == 2:
    load_kp = (
      "uint32_t kr = *(const uint32_t*)(kp_row + d_off);\n"
      "    half2 kh = __builtin_bit_cast(half2, kr);\n"
      "    float k0 = (float)kh[0], k1 = (float)kh[1];"
    )
    dot_expr = "qreg[tl][h][0] * k0 + qreg[tl][h][1] * k1"
  elif dpl == 4:
    load_kp = (
      "uint2 kr = *(const uint2*)(kp_row + d_off);\n"
      "    half4 kh = __builtin_bit_cast(half4, kr);\n"
      "    float k0 = (float)kh[0], k1 = (float)kh[1], k2 = (float)kh[2], k3 = (float)kh[3];"
    )
    dot_expr = (
      "qreg[tl][h][0] * k0 + qreg[tl][h][1] * k1 + "
      "qreg[tl][h][2] * k2 + qreg[tl][h][3] * k3"
    )
  else:  # dpl == 8
    load_kp = (
      "uint4 kr = *(const uint4*)(kp_row + d_off);\n"
      "    half8 kh = __builtin_bit_cast(half8, kr);\n"
      "    float k0 = (float)kh[0], k1 = (float)kh[1], k2 = (float)kh[2], k3 = (float)kh[3];\n"
      "    float k4 = (float)kh[4], k5 = (float)kh[5], k6 = (float)kh[6], k7 = (float)kh[7];"
    )
    dot_expr = (
      "qreg[tl][h][0] * k0 + qreg[tl][h][1] * k1 + qreg[tl][h][2] * k2 + qreg[tl][h][3] * k3 + "
      "qreg[tl][h][4] * k4 + qreg[tl][h][5] * k5 + qreg[tl][h][6] * k6 + qreg[tl][h][7] * k7"
    )

  pre = _HIP_PREAMBLE if include_preamble else ""
  t_param = ",\n    const int t_real_in" if dynamic_t else ""
  t_setup = (
    "  const int t_lim = (t_real_in < 0) ? 0 : ((t_real_in > kT) ? kT : t_real_in);\n"
    "  if (t0 >= t_lim) return;"
    if dynamic_t
    else "  const int t_lim = kT;"
  )
  if tree_mode:
    assert D == 128 and kpool == 4 and B == 1 and not dynamic_t
    kw_arg = "const uint8_t* __restrict__ kw_raw," if kw_u8 else "const float* __restrict__ kw,"
    kw_cast = "const float* kw = (const float*)kw_raw;" if kw_u8 else ""
    tree_params = f"""
    const IDX_HALF* __restrict__ cache_kg,
    {kw_arg}
    const float* __restrict__ freqs,
    const uint32_t* __restrict__ tree_meta,"""
    half_r = freqs_dim // 2
    if not rope_interleave:
      tree_rope = f"""
        const float* fr = freqs + (size_t)(p * kPool) * {freqs_dim};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {{
          float partner = idx_shfl_xor8_f32(mv[r]);
          if (lane < 8) {{
            int fi = lane * 4 + r;
            mv[r] = mv[r] * fr[fi] - partner * fr[fi + {half_r}];
          }} else if (lane < 16) {{
            int fi = (lane - 8) * 4 + r;
            mv[r] = mv[r] * fr[fi] + partner * fr[fi + {half_r}];
          }}
        }}"""
    else:
      tree_rope = f"""
        const float* fr = freqs + (size_t)(p * kPool) * {freqs_dim};
        if (lane < 16) {{
          int fi0 = lane * 2;
          float c0 = fr[fi0], s0 = fr[fi0 + {half_r}], a0 = mv[0], b0 = mv[1];
          mv[0] = a0 * c0 - b0 * s0; mv[1] = b0 * c0 + a0 * s0;
          float c1 = fr[fi0 + 1], s1 = fr[fi0 + 1 + {half_r}], a1 = mv[2], b1 = mv[3];
          mv[2] = a1 * c1 - b1 * s1; mv[3] = b1 * c1 + a1 * s1;
        }}"""
    tree_valid_init = f"""  const int sp = start_pos_in + {int(pos_offset)};
  const uint32_t parent_pack = tree_meta[0];
  const uint32_t depth_pack = tree_meta[1];
  const int p_commit = (sp > 0) ? (sp / kPool) : 0;
  int max_d = 0;
  #pragma unroll
  for (int tl = 0; tl < kQT; ++tl) {{
    if (t0 + tl < t_lim) {{
      int td = (int)((depth_pack >> ((unsigned int)(t0 + tl) << 2)) & 0xFu);
      if (td > max_d) max_d = td;
    }}
  }}
  const int max_qp1 = sp + max_d + 1;"""
    tree_pool_loop = f"""  {kw_cast}
  const int p_stride = kGridX * 8;
  for (int p = wg_x * 8 + wave; p < n_valid_max; p += p_stride) {{
    if (p < p_commit) {{
      const IDX_HALF* kp_row = kp_b + (size_t)p * kD;
      {load_kp}
      #pragma unroll
      for (int tl = 0; tl < kQT; ++tl) {{
        if (t0 + tl < t_lim) {{
          float acc = 0.0f;
          #pragma unroll
          for (int h = 0; h < kH; ++h) {{
            float partial = {dot_expr};
            float dot = idx_wave32_sum_f32(partial);
            if (dot > 0.0f) acc += dot * kScale;
          }}
          if (lane == 0) sc_b[(size_t)(t0 + tl) * kP + p] = idx_f32_to_nonneg_u32(acc);
        }}
      }}
    }} else {{
      // Branch-exact on-the-fly scoring for <= 2 newly-completed tree-straddling pools!
      #pragma unroll
      for (int tl = 0; tl < kQT; ++tl) {{
        const int t = t0 + tl;
        if (t >= t_lim) continue;
        const int dt = (int)((depth_pack >> ((unsigned int)t << 2)) & 0xFu);
        if ((sp + dt + 1) / kPool <= p) continue;
        float mv[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {{
          int pos_j = p * 4 + j;
          int kg_pos = pos_j;
          if (pos_j >= sp) {{
            int steps = dt - (pos_j - sp);
            int anc = t;
            for (int s = 0; s < steps; ++s) anc = idx_tree_parent(parent_pack, anc);
            kg_pos = sp + anc;
          }}
          if (kg_pos >= 0 && kg_pos < {N_kg}) {{
            uint2 kr = *(const uint2*)(cache_kg + (size_t)kg_pos * kD + d_off);
            half4 kh = __builtin_bit_cast(half4, kr);
            mv[0] += (float)kh[0]; mv[1] += (float)kh[1]; mv[2] += (float)kh[2]; mv[3] += (float)kh[3];
          }}
        }}
        mv[0] *= 0.25f; mv[1] *= 0.25f; mv[2] *= 0.25f; mv[3] *= 0.25f;
        float ss = idx_wave32_sum_f32(mv[0]*mv[0] + mv[1]*mv[1] + mv[2]*mv[2] + mv[3]*mv[3]);
        float inv = idx_rsqf(ss * (1.0f / 128.0f) + {eps:.9e}f);
        mv[0] *= inv * kw[d_off + 0]; mv[1] *= inv * kw[d_off + 1];
        mv[2] *= inv * kw[d_off + 2]; mv[3] *= inv * kw[d_off + 3];
        {tree_rope}
        float k0 = (float)(IDX_HALF)mv[0], k1 = (float)(IDX_HALF)mv[1];
        float k2 = (float)(IDX_HALF)mv[2], k3 = (float)(IDX_HALF)mv[3];
        float acc = 0.0f;
        #pragma unroll
        for (int h = 0; h < kH; ++h) {{
          float partial = {dot_expr};
          float dot = idx_wave32_sum_f32(partial);
          if (dot > 0.0f) acc += dot * kScale;
        }}
        if (lane == 0) sc_b[(size_t)t * kP + p] = idx_f32_to_nonneg_u32(acc);
      }}
    }}
  }}"""
  else:
    tree_params = ""
    tree_valid_init = f"  const int max_qp1 = start_pos_in + {int(pos_offset)} + (t0 + t_cnt - 1) + 1;"
    tree_pool_loop = f"""  const int p_stride = kGridX * 8;
  for (int p = wg_x * 8 + wave; p < n_valid_max; p += p_stride) {{
    const IDX_HALF* kp_row = kp_b + (size_t)p * kD;
    {load_kp}
    #pragma unroll
    for (int tl = 0; tl < kQT; ++tl) {{
      if (t0 + tl < t_lim) {{
        float acc = 0.0f;
        #pragma unroll
        for (int h = 0; h < kH; ++h) {{
          float partial = {dot_expr};
          float dot = idx_wave32_sum_f32(partial);
          if (dot > 0.0f) acc += dot * kScale;
        }}
        if (lane == 0) {{
          sc_b[(size_t)(t0 + tl) * kP + p] = idx_f32_to_nonneg_u32(acc);
        }}
      }}
    }}
  }}"""

  body = f"""{pre}
extern "C" IDX_GLOBAL void IDX_LAUNCH_BOUNDS(256) {fn_name}(
    uint32_t* __restrict__ out_scores,
    const float* __restrict__ iq,
    const IDX_HALF* __restrict__ kp,{tree_params}
    const int start_pos_in{t_param}
) {{
  constexpr int kT = {T_q};
  constexpr int kQT = {qt};
  constexpr int kH = {H};
  constexpr int kD = {D};
  constexpr int kDPL = {dpl};
  constexpr int kP = {P};
  constexpr int kPool = {kpool};
  constexpr int kK = {k_pools};
  constexpr int kGridX = {grid_x};
  constexpr float kScale = {scale:.10f}f;

  const int wg_x = idx_bid_x();
  const int qt_idx = idx_bid_y();
  const int b = idx_bid_z();
  const int t0 = qt_idx * kQT;
{t_setup}
  const int t_rem = t_lim - t0;
  const int t_cnt = (t_rem < kQT) ? t_rem : kQT;

{tree_valid_init}
  int n_valid_max = (max_qp1 > 0) ? (max_qp1 / kPool) : 0;
  if (n_valid_max > kP) n_valid_max = kP;
  // Fast exit: when every query in this tile has <= k_pools valid pools, Kernel 2 skips scores completely!
  if (n_valid_max <= kK) return;

  const int tid = idx_tid();
  const int wave = tid >> 5;   // 0..7 (8 waves/WG, 1 pool per wave!)
  const int lane = tid & 31;   // 0..31 (kDPL dims per lane -> coalesced 128B/256B loads!)
  const int d_off = lane * kDPL;

  // Load this tile queries into registers ONCE (0 LDS, 0 barriers!)
  float qreg[kQT][kH][kDPL];
  #pragma unroll
  for (int tl = 0; tl < kQT; ++tl) {{
    const int t = t0 + tl;
    const bool t_ok = (t < t_lim);
    const float* q_t = iq + (((size_t)b * kT + (t_ok ? t : 0)) * kH) * kD + d_off;
    #pragma unroll
    for (int h = 0; h < kH; ++h) {{
      const float* q_th = q_t + (size_t)h * kD;
      #pragma unroll
      for (int j = 0; j < kDPL; ++j) {{
        qreg[tl][h][j] = t_ok ? q_th[j] : 0.0f;
      }}
    }}
  }}

  const IDX_HALF* kp_b = kp + (size_t)b * kP * kD;
  uint32_t* sc_b = out_scores + (size_t)b * kT * kP;

{tree_pool_loop}
}}
"""
  return body, (grid_x, n_qt, B), (256, 1, 1), fn_name



# ---------------------------------------------------------------------------
# Kernel 1b: RDNA3 Wave32 FP16 WMMA QSA Score Projection (`iq @ kp^T -> ReLU * D^-0.5 -> sum_h`)
#   64 queries (4 waves x 16) x 32 pools (2 WMMA N-tiles) per iteration ->
#   16x fewer cache_kp reads vs scalar kQT=4, 100% Tensor-Core WMMA, V=90 (20/32 occ), 0/0 spills!
# ---------------------------------------------------------------------------
def _is_rdna4_device(dev: str | None) -> bool:
  if not isinstance(dev, str):
    return False
  try:
    from tinygrad import Device
    tgt = str(Device.target_for(Device.canonicalize(dev))).lower()
    return ("gfx12" in tgt) or ("(12," in tgt)
  except Exception:
    try:
      from tinygrad import Device
      tgt = str(Device[Device.canonicalize(dev)].renderer.target).lower()
      return ("gfx12" in tgt) or ("(12," in tgt)
    except Exception:
      return "gfx12" in dev.lower()


@functools.cache
def render_qsa_idx_score_wmma_hip(
  B: int,
  T_q: int,
  H: int,
  D: int,
  P: int,
  kpool: int,
  k_pools: int,
  pos_offset: int = 0,
  grid_x: int = 8,
  dynamic_t: bool = False,
  fn_name: str | None = None,
  rdna4: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  assert D == 128 and H == 4, f"WMMA idx_score requires H=4, D=128 (got H={H}, D={D})"
  scale = 1.0 / math.sqrt(float(D))
  off_tag = f"_O{pos_offset}" if pos_offset else ""
  dyn_tag = "_dynT" if dynamic_t else ""
  arch_pfx = "rdna4" if rdna4 else "rdna3"
  if fn_name is None:
    fn_name = f"{arch_pfx}_idx_score_wmma_B{B}_T{T_q}_H{H}_D{D}_P{P}_kp{kpool}_K{k_pools}_gx{grid_x}{off_tag}{dyn_tag}"
  t_param = ",\n    const int t_real_in" if dynamic_t else ""
  t_setup = (
    "  const int t_lim = (t_real_in < 0) ? 0 : ((t_real_in > kT) ? kT : t_real_in);\n"
    "  if (q_base >= t_lim) return;"
    if dynamic_t else "  const int t_lim = kT;"
  )
  wmma_macro = (
    "#define IDX_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((a), (b), (c))"
    if rdna4
    else "#define IDX_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))"
  )
  if rdna4:
    wmma_k_body = """        half8 a_frag = {0,0,0,0,0,0,0,0};
        if (q_lane_ok) {
          const float* qp = iq_h + kk * 16 + half_w * 8;
          float4 v0 = *reinterpret_cast<const float4*>(qp + 0);
          float4 v1 = *reinterpret_cast<const float4*>(qp + 4);
          a_frag = (half8){
            (IDX_HALF)v0[0], (IDX_HALF)v0[1], (IDX_HALF)v0[2], (IDX_HALF)v0[3],
            (IDX_HALF)v1[0], (IDX_HALF)v1[1], (IDX_HALF)v1[2], (IDX_HALF)v1[3],
          };
        }
        half8 b0_frag = *reinterpret_cast<const half8*>(&K_lds[lane16 * 136 + kk * 16 + half_w * 8]);
        half8 b1_frag = *reinterpret_cast<const half8*>(&K_lds[(16 + lane16) * 136 + kk * 16 + half_w * 8]);
        h0 = IDX_WMMA(a_frag, b0_frag, h0);
        h1 = IDX_WMMA(a_frag, b1_frag, h1);"""
    q_out_expr = "q_base + wave * 16 + half_w * 8 + j"
  else:
    wmma_k_body = """        half16 a_frag = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        if (q_lane_ok) {
          const float* qp = iq_h + kk * 16;
          float4 v0 = *reinterpret_cast<const float4*>(qp + 0);
          float4 v1 = *reinterpret_cast<const float4*>(qp + 4);
          float4 v2 = *reinterpret_cast<const float4*>(qp + 8);
          float4 v3 = *reinterpret_cast<const float4*>(qp + 12);
          a_frag = (half16){
            (IDX_HALF)v0[0], (IDX_HALF)v0[1], (IDX_HALF)v0[2], (IDX_HALF)v0[3],
            (IDX_HALF)v1[0], (IDX_HALF)v1[1], (IDX_HALF)v1[2], (IDX_HALF)v1[3],
            (IDX_HALF)v2[0], (IDX_HALF)v2[1], (IDX_HALF)v2[2], (IDX_HALF)v2[3],
            (IDX_HALF)v3[0], (IDX_HALF)v3[1], (IDX_HALF)v3[2], (IDX_HALF)v3[3],
          };
        }
        half16 b0_frag = *reinterpret_cast<const half16_a16*>(&K_lds[lane16 * 136 + kk * 16]);
        half16 b1_frag = *reinterpret_cast<const half16_a16*>(&K_lds[(16 + lane16) * 136 + kk * 16]);
        h0 = IDX_WMMA(a_frag, b0_frag, h0);
        h1 = IDX_WMMA(a_frag, b1_frag, h1);"""
    q_out_expr = "q_base + wave * 16 + j * 2 + half_w"
  body = f"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
typedef unsigned long size_t;
#define IDX_HALF _Float16
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef _Float16 half16_a16 __attribute__((ext_vector_type(16), aligned(16)));
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
#define IDX_GLOBAL __attribute__((global))
#define IDX_DEVICE __attribute__((device))
#define IDX_LAUNCH_BOUNDS(n) __attribute__((amdgpu_flat_work_group_size(1, n)))
#define IDX_SHARED __attribute__((shared, aligned(16)))
{wmma_macro}
static inline IDX_DEVICE int idx_tid() {{ return (int)__ockl_get_local_id(0); }}
static inline IDX_DEVICE int idx_bid_x() {{ return (int)__ockl_get_group_id(0); }}
static inline IDX_DEVICE int idx_bid_y() {{ return (int)__ockl_get_group_id(1); }}
static inline IDX_DEVICE int idx_bid_z() {{ return (int)__ockl_get_group_id(2); }}
static inline IDX_DEVICE void idx_barrier() {{
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}}
static inline IDX_DEVICE uint32_t idx_f32_to_nonneg_u32(float v) {{
  float clean = (v > 0.0f) ? v : 0.0f;
  return __builtin_bit_cast(uint32_t, clean);
}}

extern "C" IDX_GLOBAL void IDX_LAUNCH_BOUNDS(128) {fn_name}(
    uint32_t* __restrict__ out_scores,
    const float* __restrict__ iq,
    const IDX_HALF* __restrict__ kp,
    const int start_pos_in{t_param}
) {{
  constexpr int kT = {T_q};
  constexpr int kH = {H};
  constexpr int kD = {D};
  constexpr int kP = {P};
  constexpr int kPool = {kpool};
  constexpr int kK = {k_pools};
  constexpr int kGridX = {grid_x};
  constexpr float kScale = {scale:.10f}f;

  // 4 waves (128 threads): 64 queries (16/wave) x 32 pools (2 WMMA N-tiles) per iteration!
  // LDS: K_lds[32][136] = 8,704 B (<=10.9 KiB -> 20/32 occ, 0/0 spills!), ZERO Q_lds!
  IDX_SHARED IDX_HALF K_lds[32 * 136];

  const int wg_x = idx_bid_x();
  const int wg_y = idx_bid_y();
  const int b    = idx_bid_z();
  const int q_base = wg_y * 64;
{t_setup}
  const int q_rem = t_lim - q_base;
  const int q_cnt = (q_rem < 64) ? q_rem : 64;

  const int max_qp1 = start_pos_in + {int(pos_offset)} + (q_base + q_cnt - 1) + 1;
  int n_valid_max = (max_qp1 > 0) ? (max_qp1 / kPool) : 0;
  if (n_valid_max > kP) n_valid_max = kP;
  if (n_valid_max <= kK) return;

  const int tid    = idx_tid();
  const int wave   = tid >> 5;
  const int lane   = tid & 31;
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;

  const IDX_HALF* kp_b = kp + (size_t)b * kP * kD;
  uint32_t* sc_b = out_scores + (size_t)b * kT * kP;

  const int q_lane = q_base + wave * 16 + lane16;
  const bool q_lane_ok = (q_lane < t_lim);
  const float* iq_row_base = iq + (((size_t)b * kT + (q_lane_ok ? q_lane : 0)) * kH) * kD;

  const int n_pblks = (n_valid_max + 31) >> 5;
  for (int pb = wg_x; pb < n_pblks; pb += kGridX) {{
    const int p_base = pb * 32;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {{
      const int idx8 = tid + it * 128;
      const int pr = idx8 >> 4;
      const int pc = (idx8 & 15) * 8;
      const int p_glob = p_base + pr;
      half8 kv = {{0,0,0,0,0,0,0,0}};
      if (p_glob < n_valid_max) {{
        kv = *reinterpret_cast<const half8*>(kp_b + (size_t)p_glob * kD + pc);
      }}
      *reinterpret_cast<half8*>(&K_lds[pr * 136 + pc]) = kv;
    }}
    idx_barrier();

    float8 tot0 = {{0,0,0,0,0,0,0,0}};
    float8 tot1 = {{0,0,0,0,0,0,0,0}};

    const float* iq_cur = iq_row_base;
    asm volatile("" : "+v"(iq_cur));
    #pragma nounroll
    for (int h = 0; h < kH; ++h) {{
      const float* iq_h = iq_cur + (size_t)h * kD;
      float8 h0 = {{0,0,0,0,0,0,0,0}};
      float8 h1 = {{0,0,0,0,0,0,0,0}};
      #pragma unroll 1
      for (int kk = 0; kk < 8; ++kk) {{
{wmma_k_body}
      }}
      #pragma unroll
      for (int j = 0; j < 8; ++j) {{
        if (h0[j] > 0.0f) tot0[j] += h0[j] * kScale;
        if (h1[j] > 0.0f) tot1[j] += h1[j] * kScale;
      }}
    }}

    const int p0 = p_base + lane16;
    const int p1 = p_base + 16 + lane16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {{
      const int q_out = {q_out_expr};
      if (q_out < t_lim) {{
        uint32_t* dst = sc_b + (size_t)q_out * kP;
        if (p0 < n_valid_max) dst[p0] = idx_f32_to_nonneg_u32(tot0[j]);
        if (p1 < n_valid_max) dst[p1] = idx_f32_to_nonneg_u32(tot1[j]);
      }}
    }}
    idx_barrier();
  }}
}}
"""
  n_qy = (T_q + 63) // 64
  return body, (grid_x, n_qy, B), (128, 1, 1), fn_name


# ---------------------------------------------------------------------------
# Kernel 2: Exact 3-Pass 11+10+10 = 31-bit IEEE-754 Radix Top-K Bool Mask in 8 KiB LDS
# ---------------------------------------------------------------------------
@functools.cache
def render_qsa_idx_topk_mask_hip(
  B: int,
  T_q: int,
  P: int,
  kpool: int,
  k_pools: int,
  pos_offset: int = 0,
  dynamic_t: bool = False,
  tree_mode: bool = False,
  fn_name: str | None = None,
  include_preamble: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  n_chunks = (P + 255) // 256
  # Cache all scores in registers when P <= 8192 (<= 32 VGPRs/thread, 0B scratch, 0 L2 re-reads!)
  use_reg_cache = (P <= 8192)
  off_tag = f"_O{pos_offset}" if pos_offset else ""
  dyn_tag = "_dynT" if dynamic_t else ""
  tree_tag = "_tree" if tree_mode else ""
  if fn_name is None:
    fn_name = f"rdna3_idx_topk_B{B}_T{T_q}_P{P}_kp{kpool}_K{k_pools}{off_tag}{dyn_tag}{tree_tag}"

  if use_reg_cache:
    load_sv = f"""
  uint32_t sv[{n_chunks}];
  #pragma unroll
  for (int c = 0; c < {n_chunks}; ++c) {{
    int p = c * 256 + tid;
    sv[c] = (p < n_valid) ? sc_row[p] : 0u;
  }}"""
    pass1_loop = f"""
  #pragma unroll
  for (int c = 0; c < {n_chunks}; ++c) {{
    int p = c * 256 + tid;
    if (p < n_valid) idx_lds_inc(&lds_hist[sv[c] >> 20]);
  }}"""
    pass2_loop = f"""
  #pragma unroll
  for (int c = 0; c < {n_chunks}; ++c) {{
    int p = c * 256 + tid;
    if (p < n_valid && (sv[c] >> 20) == tb1) idx_lds_inc(&lds_hist[(sv[c] >> 10) & 1023u]);
  }}"""
    pass3_loop = f"""
  #pragma unroll
  for (int c = 0; c < {n_chunks}; ++c) {{
    int p = c * 256 + tid;
    if (p < n_valid && (sv[c] >> 10) == top21) idx_lds_inc(&lds_hist[sv[c] & 1023u]);
  }}"""
    stage4_loop = f"""
  #pragma unroll
  for (int c = 0; c < {n_chunks}; ++c) {{
    int p = c * 256 + tid;
    bool valid = (p < n_valid);
    uint32_t u = sv[c];
    bool is_gt = valid && (u > u_thresh);
    if (tie_rem == 0u) {{
      if (p < kP) out_row[p] = is_gt ? (uint8_t)1 : (uint8_t)0;
    }} else {{
      bool is_eq = valid && (u == u_thresh);
      uint32_t wmask = idx_ballot_w32(is_eq ? 1 : 0);
      uint32_t w_cnt = idx_popcnt32(wmask);
      uint32_t l_off = idx_popcnt32(wmask & ((1u << lane) - 1u));
      if (lane == 0) lds_wsum[wave] = w_cnt;
      idx_barrier();
      uint32_t w_off = 0u, chunk_tot = 0u;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {{
        if (w < wave) w_off += lds_wsum[w];
        chunk_tot += lds_wsum[w];
      }}
      bool take_tie = is_eq && ((w_off + l_off) < tie_rem);
      if (p < kP) out_row[p] = (is_gt || take_tie) ? (uint8_t)1 : (uint8_t)0;
      tie_rem = (tie_rem > chunk_tot) ? (tie_rem - chunk_tot) : 0u;
      idx_barrier();
    }}
  }}"""
  else:
    load_sv = ""
    pass1_loop = """
  for (int p = tid; p < n_valid; p += 256) {
    idx_lds_inc(&lds_hist[sc_row[p] >> 20]);
  }"""
    pass2_loop = """
  for (int p = tid; p < n_valid; p += 256) {
    uint32_t u = sc_row[p];
    if ((u >> 20) == tb1) idx_lds_inc(&lds_hist[(u >> 10) & 1023u]);
  }"""
    pass3_loop = """
  for (int p = tid; p < n_valid; p += 256) {
    uint32_t u = sc_row[p];
    if ((u >> 10) == top21) idx_lds_inc(&lds_hist[u & 1023u]);
  }"""
    stage4_loop = """
  for (int base = 0; base < kP; base += 256) {
    int p = base + tid;
    bool valid = (p < n_valid);
    uint32_t u = valid ? sc_row[p] : 0u;
    bool is_gt = valid && (u > u_thresh);
    if (tie_rem == 0u) {
      if (p < kP) out_row[p] = is_gt ? (uint8_t)1 : (uint8_t)0;
    } else {
      bool is_eq = valid && (u == u_thresh);
      uint32_t wmask = idx_ballot_w32(is_eq ? 1 : 0);
      uint32_t w_cnt = idx_popcnt32(wmask);
      uint32_t l_off = idx_popcnt32(wmask & ((1u << lane) - 1u));
      if (lane == 0) lds_wsum[wave] = w_cnt;
      idx_barrier();
      uint32_t w_off = 0u, chunk_tot = 0u;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w < wave) w_off += lds_wsum[w];
        chunk_tot += lds_wsum[w];
      }
      bool take_tie = is_eq && ((w_off + l_off) < tie_rem);
      if (p < kP) out_row[p] = (is_gt || take_tie) ? (uint8_t)1 : (uint8_t)0;
      tie_rem = (tie_rem > chunk_tot) ? (tie_rem - chunk_tot) : 0u;
      idx_barrier();
    }
  }"""

  def _find_bin_block(nbins: int, out_bin_var: str, need_var: str) -> str:
    bpt = nbins // 256
    return f"""
  // Parallel descending bin scan over {nbins} bins ({bpt} bins/thread)
  {{
    uint32_t my_sum = 0u;
    #pragma unroll
    for (int j = 0; j < {bpt}; ++j) {{
      my_sum += lds_hist[({nbins} - 1) - (tid * {bpt} + j)];
    }}
    lds_tsum[tid] = my_sum;
    idx_barrier();
    if (lane == 0) {{
      uint32_t ws = 0u;
      int wbase = wave << 5;
      #pragma unroll
      for (int i = 0; i < 32; ++i) ws += lds_tsum[wbase + i];
      lds_wsum[wave] = ws;
    }}
    idx_barrier();
    if (tid == 0) {{
      uint32_t acc = 0u;
      uint32_t target = {need_var};
      int win_w = 7;
      for (int w = 0; w < 8; ++w) {{
        if (acc + lds_wsum[w] >= target) {{ win_w = w; break; }}
        acc += lds_wsum[w];
      }}
      int win_t = (win_w << 5) + 31;
      for (int i = 0; i < 32; ++i) {{
        int tt = (win_w << 5) + i;
        if (acc + lds_tsum[tt] >= target) {{ win_t = tt; break; }}
        acc += lds_tsum[tt];
      }}
      int win_b = 0;
      for (int j = 0; j < {bpt}; ++j) {{
        int b_idx = ({nbins} - 1) - (win_t * {bpt} + j);
        uint32_t c = lds_hist[b_idx];
        if (acc + c >= target) {{ win_b = b_idx; break; }}
        acc += c;
      }}
      lds_out[0] = (uint32_t)win_b;
      lds_out[1] = target - acc;
    }}
    idx_barrier();
  }}
  const uint32_t {out_bin_var} = lds_out[0];
  {need_var} = lds_out[1];"""

  pre = _HIP_PREAMBLE if include_preamble else ""
  t_param = ",\n    const int t_real_in" if dynamic_t else ""
  t_guard = (
    "  const int t_lim = (t_real_in < 0) ? 0 : ((t_real_in > kT) ? kT : t_real_in);\n"
    "  if (t >= t_lim) return;\n"
    if dynamic_t
    else ""
  )
  tm_param = "\n    const uint32_t* __restrict__ tree_meta," if tree_mode else ""
  qp1_expr = (
    f"const int qp1 = start_pos_in + {int(pos_offset)} + (int)((tree_meta[1] >> ((unsigned int)t << 2)) & 0xFu) + 1;"
    if tree_mode else
    f"const int qp1 = start_pos_in + {int(pos_offset)} + t + 1;"
  )
  body = f"""{pre}
extern "C" IDX_GLOBAL void IDX_LAUNCH_BOUNDS(256) {fn_name}(
    uint8_t* __restrict__ out_picked,
    const uint32_t* __restrict__ scores,{tm_param}
    const int start_pos_in{t_param}
) {{
  constexpr int kT = {T_q};
  constexpr int kP = {P};
  constexpr int kPool = {kpool};
  constexpr int kK = {k_pools};

  const int t = idx_bid_x();
  const int b = idx_bid_y();
{t_guard}  const int tid = idx_tid();
  const int wave = tid >> 5;
  const int lane = tid & 31;

  {qp1_expr}
  int n_valid = (qp1 > 0) ? (qp1 / kPool) : 0;
  if (n_valid > kP) n_valid = kP;

  uint8_t* out_row = out_picked + ((size_t)b * kT + t) * kP;
  // Fast path: <= k_pools valid complete pools -> select all valid pools directly!
  if (n_valid <= kK) {{
    for (int p = tid; p < kP; p += 256) {{
      out_row[p] = (p < n_valid) ? (uint8_t)1 : (uint8_t)0;
    }}
    return;
  }}

  const uint32_t* sc_row = scores + ((size_t)b * kT + t) * kP;
  IDX_SHARED uint32_t lds_hist[2048];
  IDX_SHARED uint32_t lds_tsum[256];
  IDX_SHARED uint32_t lds_wsum[8];
  IDX_SHARED uint32_t lds_out[2];

  {load_sv}

  // ---- Pass 1: Top 11 bits (2048 bins, 8 KiB LDS) ----
  #pragma unroll
  for (int i = 0; i < 8; ++i) lds_hist[tid + i * 256] = 0u;
  idx_barrier();
  {pass1_loop}
  idx_barrier();
  uint32_t need = (uint32_t)kK;
  {_find_bin_block(2048, "tb1", "need")}

  // ---- Pass 2: Middle 10 bits (1024 bins, 4 KiB LDS) ----
  #pragma unroll
  for (int i = 0; i < 4; ++i) lds_hist[tid + i * 256] = 0u;
  idx_barrier();
  {pass2_loop}
  idx_barrier();
  {_find_bin_block(1024, "tb2", "need")}

  // ---- Pass 3: Low 10 bits (1024 bins, 4 KiB LDS) ----
  const uint32_t top21 = (tb1 << 10) | tb2;
  #pragma unroll
  for (int i = 0; i < 4; ++i) lds_hist[tid + i * 256] = 0u;
  idx_barrier();
  {pass3_loop}
  idx_barrier();
  {_find_bin_block(1024, "tb3", "need")}

  // ---- Stage 4: Exact uint32 threshold + ascending-index tie-breaking via ballot_w32 ----
  const uint32_t u_thresh = (tb1 << 20) | (tb2 << 10) | tb3;
  uint32_t tie_rem = need;  // exact count of (u == u_thresh) elements to accept!
  {stage4_loop}
}}
"""
  return body, (T_q, B, 1), (256, 1, 1), fn_name


# ---------------------------------------------------------------------------
# TinyGrad Custom Kernel Launcher (Exact `ops_amd.py:432` int32 Scalar Kernargs!)
# ---------------------------------------------------------------------------
def _split_start_pos(start_pos: Any, max_pos: int, var_name: str = "start_pos") -> tuple[Any, int]:
  """Split `start_pos` into `(bare_bound_var_uop, const_pos_offset)` for exact 4-byte int32 kernarg."""
  from tinygrad import UOp
  from tinygrad.uop.ops import Ops

  pos_off = 0
  cur = start_pos
  if isinstance(cur, UOp) and cur.op is Ops.ADD and len(cur.src) == 2:
    a, b = cur.src
    if b.op is Ops.CONST:
      cur, pos_off = a, int(b.arg)
    elif a.op is Ops.CONST:
      cur, pos_off = b, int(a.arg)
  if isinstance(cur, UOp):
    if cur.op is Ops.CONST:
      return UOp.variable(var_name, 0, max(max_pos, 1)).bind(int(cur.arg)), pos_off
    return cur, pos_off
  return UOp.variable(var_name, 0, max(max_pos, 1)).bind(int(cur)), pos_off


def _launch_hip_custom_kernel(
  fn_name: str,
  src: str,
  global_size: Any,
  local_size: tuple[int, int, int],
  out_tensors: list[Any],
  in_tensors: list[Any],
  scalar_uops: list[Any] | None = None,
) -> list[Any]:
  from tinygrad import Tensor, UOp, dtypes
  from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo

  buf_uops = [t.uop for t in (*out_tensors, *in_tensors)]
  n_outs = len(out_tensors)
  n_bufs = len(buf_uops)
  s_uops = list(scalar_uops) if scalar_uops else []
  all_uops = (*buf_uops, *s_uops)

  def _fxn(*params: UOp) -> UOp:
    bparams = tuple(
      p.base if i < n_bufs else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
      for i, p in enumerate(params)
    )
    sink = UOp.sink(*bparams, arg=KernelInfo(fn_name))
    gsize_resolved = global_size(bparams) if callable(global_size) else global_size
    pinfo = ProgramInfo(
      global_size=gsize_resolved,
      local_size=local_size,
      params=bparams,
      globals=tuple(range(n_bufs)),
      outs=tuple(range(n_outs)),
      ins=tuple(range(n_outs, n_bufs)),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

  res = UOp.custom_kernel(*all_uops, fxn=_fxn)
  return [Tensor(res[i]) for i in range(n_outs)]


def run_rdna3_qsa_indexer(
  iq: Any,
  kp: Any,
  start_pos: Any,
  *,
  kpool: int = 4,
  k_pools: int = 512,
  last_only: bool = False,
  x_len: int | None = None,
  tree_meta: Any | None = None,
  cache_kg: Any | None = None,
  k_norm_w: Any | None = None,
  freqs_cis: Any | None = None,
  eps: float = 1e-6,
  rope_interleave: bool = False,
) -> Any:
  """Execute 2-kernel RDNA3 QSA Indexer -> `picked (B, 1, T_q, P)` bool on `kp.device`.

  Args:
    iq: `(B, T_q, H, D)` float32/half query tensor on `kp.device`.
    kp: `(B, P, D)` half pooled key cache on `kp.device`.
    start_pos: int or symbolic `UOp` (`start_pos[0]` from `Indexer.qsa_picked_pools`).
    kpool: keys per pool (4 for Qwen4).
    k_pools: top-k pools to select (`idx.top_k // idx.kpool`, 512 for Qwen4).
    last_only: if True, `iq` has `T_q = 1` corresponding to position `start_pos + (x_len - 1)`.
    x_len: original `x.shape[1]` when `last_only=True`.
    tree_meta: optional `(16,) uint32` `io_tree_meta` slot for branch-exact tree scoring!
  """
  from tinygrad import Tensor, UOp, dtypes

  T_real = iq.shape[1]
  dynamic_t = isinstance(T_real, UOp)
  B, T_max, H, D = (int(d) for d in iq.max_shape)
  P = int(kp.shape[1])
  dev = kp.device
  iq_in = iq.pad_to((B, T_max, H, D)) if dynamic_t else iq
  iq_f = (iq_in if iq_in.dtype == dtypes.float32 else iq_in.float()).contiguous()
  kp_h = (kp if kp.dtype == dtypes.half else kp.half()).contiguous()

  sp_uop, sp_off = _split_start_pos(start_pos, P * kpool, var_name="start_pos")
  extra_off = ((int(x_len) - 1) if (last_only and isinstance(x_len, int)) else 0)
  total_off = sp_off + extra_off
  if dynamic_t:
    tr_uop, tr_off = _split_start_pos(T_real, T_max + 1, var_name="t_real")
    assert tr_off == 0, f"rdna3_qsa_indexer expects bare symbolic T_real, got offset {tr_off}"
    scalars = [sp_uop, tr_uop]
  else:
    scalars = [sp_uop]

  n_qt = (T_max + min(T_max, 4) - 1) // min(T_max, 4)
  max_gx = 4 if n_qt >= 32 else (16 if n_qt >= 8 else 128)
  grid_x = min(max_gx, max(1, (P + 7) // 8))
  tree_mode = tree_meta is not None
  if tree_mode:
    assert cache_kg is not None and k_norm_w is not None and freqs_cis is not None
    from hcq_lab.rdna3_tree_kernels import _unwrap_norm_w, _contig_f32, _contig_u32_meta
    kg_h = cache_kg if cache_kg.dtype == dtypes.half else cache_kg.half().contiguous()
    if kg_h.device != dev: kg_h = kg_h.to(dev)
    kw_t, kw_u8 = _unwrap_norm_w(k_norm_w, D)
    if kw_t.device != dev: kw_t = kw_t.to(dev)
    f_in = _contig_f32(freqs_cis)
    if f_in.device != dev: f_in = f_in.to(dev)
    tm = _contig_u32_meta(tree_meta)
    if tm.device != dev: tm = tm.to(dev)
    src1, g1, l1, kn1 = render_qsa_idx_score_hip(
      B=B, T_q=T_max, H=H, D=D, P=P, kpool=kpool, k_pools=k_pools,
      pos_offset=total_off, grid_x=grid_x, dynamic_t=False,
      tree_mode=True, N_kg=int(kg_h.shape[1]), freqs_dim=int(f_in.shape[-1]),
      eps=float(eps), rope_interleave=rope_interleave, kw_u8=kw_u8,
    )
    ins1 = [iq_f, kp_h, kg_h, kw_t, f_in, tm]
  elif is_rdna3_idx_score_wmma_enabled() and H == 4 and D == 128 and T_max >= 64:
    wmma_gx = 8 if T_max >= 256 else 16
    wmma_gx = min(wmma_gx, max(1, (P + 31) // 32))
    src1, g1, l1, kn1 = render_qsa_idx_score_wmma_hip(
      B=B, T_q=T_max, H=H, D=D, P=P, kpool=kpool, k_pools=k_pools,
      pos_offset=total_off, grid_x=wmma_gx, dynamic_t=dynamic_t, rdna4=_is_rdna4_device(dev),
    )
    if dynamic_t and os.environ.get("RDNA3_QSA_DYN_GS", "1") != "0":
      g1 = lambda bp, _gx=g1[0], _b=B: (_gx, (bp[-1] + 63) // 64, _b)
    ins1 = [iq_f, kp_h]
  else:
    src1, g1, l1, kn1 = render_qsa_idx_score_hip(
      B=B, T_q=T_max, H=H, D=D, P=P, kpool=kpool, k_pools=k_pools,
      pos_offset=total_off, grid_x=grid_x, dynamic_t=dynamic_t,
    )
    if dynamic_t and os.environ.get("RDNA3_QSA_DYN_GS", "1") != "0":
      g1 = lambda bp, _gx=g1[0], _b=B, _qt=min(T_max, 4): (_gx, (bp[-1] + (_qt - 1)) // _qt, _b)
    ins1 = [iq_f, kp_h]
  scores_u32 = Tensor.empty(B, T_max, P, dtype=dtypes.uint32, device=dev)
  (scores_u32,) = _launch_hip_custom_kernel(
    kn1, src1, global_size=g1, local_size=l1,
    out_tensors=[scores_u32], in_tensors=ins1, scalar_uops=scalars,
  )

  src2, g2, l2, kn2 = render_qsa_idx_topk_mask_hip(
    B=B, T_q=T_max, P=P, kpool=kpool, k_pools=k_pools, pos_offset=total_off, dynamic_t=dynamic_t,
    tree_mode=tree_mode,
  )
  if dynamic_t and not tree_mode and os.environ.get("RDNA3_QSA_DYN_GS", "1") != "0":
    g2 = lambda bp, _b=B: (bp[-1], _b, 1)
  picked = Tensor.empty(B, 1, T_max, P, dtype=dtypes.bool, device=dev)
  ins2 = [scores_u32, tm] if tree_mode else [scores_u32]
  (picked,) = _launch_hip_custom_kernel(
    kn2, src2, global_size=g2, local_size=l2,
    out_tensors=[picked], in_tensors=ins2, scalar_uops=scalars,
  )
  return picked[:, :, :T_real, :] if dynamic_t else picked


# ---------------------------------------------------------------------------
# Offline Verification Suite (ZERO GPU RUNS: comgr ELF + ops_amd kernarg + C++ Wave32 Sim + NULL:HIP)
# ---------------------------------------------------------------------------
_WAVE32_SIM_HARNESS = r"""
#define __CPU_WAVE32_SIM__
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

typedef uint16_t IDX_HALF;
#define IDX_GLOBAL
#define IDX_DEVICE
#define IDX_LAUNCH_BOUNDS(n)
#define IDX_SHARED static

struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };

static inline float fp16_to_f32(uint16_t h) {
  uint32_t s = (uint32_t)(h >> 15) << 31;
  uint32_t e = (h >> 10) & 0x1f;
  uint32_t m = h & 0x3ff;
  uint32_t f;
  if (e == 0) {
    if (m == 0) f = s;
    else {
      e = 1;
      while (!(m & 0x400)) { m <<= 1; --e; }
      m &= 0x3ff;
      f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
  } else if (e == 31) {
    f = s | 0x7f800000u | (m << 13);
  } else {
    f = s | ((e + 127 - 15) << 23) | (m << 13);
  }
  float out;
  memcpy(&out, &f, 4);
  return out;
}

struct half2 {
  uint16_t v[2];
  float operator[](int i) const { return fp16_to_f32(v[i]); }
};
struct half4 {
  uint16_t v[4];
  float operator[](int i) const { return fp16_to_f32(v[i]); }
};
struct half8 {
  uint16_t v[8];
  float operator[](int i) const { return fp16_to_f32(v[i]); }
};

static __thread int g_tid = 0, g_bx = 0, g_by = 0, g_bz = 0;
static pthread_barrier_t g_bar;
static pthread_barrier_t g_wbar[8];
static float g_wreduce[8][32];
static uint32_t g_wballot[8][32];

static inline int idx_tid() { return g_tid; }
static inline int idx_bid_x() { return g_bx; }
static inline int idx_bid_y() { return g_by; }
static inline int idx_bid_z() { return g_bz; }
static inline void idx_barrier() { pthread_barrier_wait(&g_bar); }
static inline float idx_wave32_sum_f32(float v) {
  int w = g_tid >> 5, l = g_tid & 31;
  g_wreduce[w][l] = v;
  pthread_barrier_wait(&g_wbar[w]);
  float buf[32];
  for (int i = 0; i < 32; ++i) buf[i] = g_wreduce[w][i];
  const int steps[5] = {16, 8, 4, 2, 1};
  for (int si = 0; si < 5; ++si) {
    int step = steps[si];
    float nxt[32];
    for (int i = 0; i < 32; ++i) nxt[i] = buf[i] + buf[i ^ step];
    for (int i = 0; i < 32; ++i) buf[i] = nxt[i];
  }
  pthread_barrier_wait(&g_wbar[w]);
  return buf[l];
}
static inline uint32_t idx_ballot_w32(int pred) {
  int w = g_tid >> 5, l = g_tid & 31;
  g_wballot[w][l] = (pred != 0) ? (1u << l) : 0u;
  pthread_barrier_wait(&g_wbar[w]);
  uint32_t m = 0u;
  for (int i = 0; i < 32; ++i) m |= g_wballot[w][i];
  pthread_barrier_wait(&g_wbar[w]);
  return m;
}
static inline uint32_t idx_popcnt32(uint32_t x) { return (uint32_t)__builtin_popcount(x); }
static inline uint32_t idx_f32_to_nonneg_u32(float v) {
  float clean = (v > 0.0f) ? v : 0.0f;
  uint32_t u;
  memcpy(&u, &clean, 4);
  return u;
}
static inline void idx_lds_inc(uint32_t* addr) {
  __atomic_fetch_add(addr, 1u, __ATOMIC_RELAXED);
}

// --- VERBATIM GENERATED KERNELS ---
__KERNELS_PLACEHOLDER__

struct TaskArg {
  int tid, bx, by, bz, kind, start_pos;
  uint32_t* scores;
  uint8_t* picked;
  const float* iq;
  const IDX_HALF* kp;
};

static void* worker_fn(void* p) {
  TaskArg* a = (TaskArg*)p;
  g_tid = a->tid; g_bx = a->bx; g_by = a->by; g_bz = a->bz;
  if (a->kind == 0) {
    __SCORE_KN__(a->scores, a->iq, a->kp, a->start_pos);
  } else {
    __TOPK_KN__(a->picked, a->scores, a->start_pos);
  }
  return nullptr;
}

static void launch_grid(int gx, int gy, int gz, int kind, uint32_t* scores, uint8_t* picked,
                        const float* iq, const IDX_HALF* kp, int start_pos) {
  const int lx = 256;
  pthread_t ths[256];
  TaskArg args[256];
  for (int bz = 0; bz < gz; ++bz) {
    for (int by = 0; by < gy; ++by) {
      for (int bx = 0; bx < gx; ++bx) {
        pthread_barrier_init(&g_bar, nullptr, lx);
        for (int w = 0; w < 8; ++w) pthread_barrier_init(&g_wbar[w], nullptr, 32);
        for (int t = 0; t < lx; ++t) {
          args[t] = {t, bx, by, bz, kind, start_pos, scores, picked, iq, kp};
          pthread_create(&ths[t], nullptr, worker_fn, &args[t]);
        }
        for (int t = 0; t < lx; ++t) pthread_join(ths[t], nullptr);
        pthread_barrier_destroy(&g_bar);
        for (int w = 0; w < 8; ++w) pthread_barrier_destroy(&g_wbar[w]);
      }
    }
  }
}

static uint8_t* read_all(const char* path, size_t* out_sz) {
  FILE* f = fopen(path, "rb");
  fseek(f, 0, SEEK_END);
  size_t sz = (size_t)ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t* buf = (uint8_t*)malloc(sz ? sz : 1);
  if (sz) fread(buf, 1, sz, f);
  fclose(f);
  *out_sz = sz;
  return buf;
}

int main(int argc, char** argv) {
  const char* iq_p = argv[1];
  const char* kp_p = argv[2];
  const char* sc_p = argv[3];
  const char* pk_p = argv[4];
  int start_pos = atoi(argv[5]);
  int gx = atoi(argv[6]), gy = atoi(argv[7]), gz = atoi(argv[8]);
  int Tq = atoi(argv[9]), B = atoi(argv[10]), P = atoi(argv[11]);

  size_t iq_sz = 0, kp_sz = 0;
  uint8_t* iq_b = read_all(iq_p, &iq_sz);
  uint8_t* kp_b = read_all(kp_p, &kp_sz);
  size_t total = (size_t)B * Tq * P;
  uint32_t* scores = (uint32_t*)malloc(total * sizeof(uint32_t));
  uint8_t* picked = (uint8_t*)malloc(total * sizeof(uint8_t));
  for (size_t i = 0; i < total; ++i) { scores[i] = 0xdeadbeefu; picked[i] = 0xaa; }

  launch_grid(gx, gy, gz, 0, scores, picked, (const float*)iq_b, (const IDX_HALF*)kp_b, start_pos);
  launch_grid(Tq, B, 1, 1, scores, picked, (const float*)iq_b, (const IDX_HALF*)kp_b, start_pos);

  FILE* fs = fopen(sc_p, "wb");
  fwrite(scores, 4, total, fs);
  fclose(fs);
  FILE* fp = fopen(pk_p, "wb");
  fwrite(picked, 1, total, fp);
  fclose(fp);
  free(iq_b); free(kp_b); free(scores); free(picked);
  return 0;
}
"""


def _verify_comgr_and_kernargs() -> None:
  from tinygrad import UOp, dtypes
  from tinygrad.runtime.ops_amd import layout_args, pack_args
  from tinygrad.runtime.support.compiler_amd import HIPCompiler
  from tinygrad.runtime.support.elf import elf_loader

  print("=== 1. comgr ELF (gfx1102 & gfx1103) scratch=0B + ops_amd.py:432 kernarg diff=+0 ===")
  for arch in ("gfx1102", "gfx1103"):
    comp = HIPCompiler(arch)
    cases = [
      (1, 1, 4, 128, 8192, 4, 512, 0, False),
      (1, 3, 4, 128, 8192, 4, 512, 0, False),
      (1, 4, 4, 128, 8192, 4, 512, 0, False),
      (1, 1, 4, 128, 8192, 4, 512, 2, False),   # last_only=True, T=3
      (1, 64, 4, 128, 8192, 4, 512, 0, False),  # static prefill
      (1, 512, 4, 128, 8192, 4, 512, 0, True),  # symbolic prefill D=128!
      (1, 512, 4, 64, 8192, 4, 512, 0, True),   # symbolic prefill D=64!
      (1, 3, 4, 128, 16384, 4, 512, 0, False),  # 64K ctx (non-reg-cache path!)
      (1, 256, 4, 128, 25000, 4, 512, 0, True), # 100K ctx symbolic prefill!
      (1, 3, 4, 64, 8192, 4, 512, 0, False),    # D=64
    ]
    for B, Tq, H, D, P, kpool, k_pools, off, dyn_t in cases:
      n_qt = (Tq + min(Tq, 4) - 1) // min(Tq, 4)
      max_gx = 4 if n_qt >= 32 else (16 if n_qt >= 8 else 128)
      gx = min(max_gx, max(1, (P + 7) // 8))
      src1, g1, l1, kn1 = render_qsa_idx_score_hip(B, Tq, H, D, P, kpool, k_pools, off, gx, dynamic_t=dyn_t)
      src2, g2, l2, kn2 = render_qsa_idx_topk_mask_hip(B, Tq, P, kpool, k_pools, off, dynamic_t=dyn_t)
      for tag, src, kn, n_ptrs in (("score", src1, kn1, 3), ("topk ", src2, kn2, 2)):
        import ctypes
        from tinygrad.runtime.ops_amd import amdgpu_kd
        elf = comp.compile(src)
        image, sections, _ = elf_loader(elf)
        rodata = next(sh.header.sh_addr for sh in sections if sh.name == ".rodata")
        desc = amdgpu_kd.llvm_amdhsa_kernel_descriptor_t.from_buffer_copy(
          bytes(image[rodata:rodata + ctypes.sizeof(amdgpu_kd.llvm_amdhsa_kernel_descriptor_t)])
        )
        lds_v = int(desc.group_segment_fixed_size)
        sc_v = int(desc.private_segment_fixed_size)
        kernarg_sz = int(desc.kernarg_size)
        vg_v = ((int(desc.compute_pgm_rsrc1) & 0x3f) + 1) * 8
        dummy_scalars = [UOp.const(4744, dtypes.int32), UOp.const(Tq, dtypes.int32)] if dyn_t else [UOp.const(4744, dtypes.int32)]
        dummy_args = [UOp.const(0x1000 * (i + 1), dtypes.uint64) for i in range(n_ptrs)] + dummy_scalars
        layout = layout_args(dummy_args)
        packed = pack_args(layout, kernarg_sz)
        packed_bytes = layout[-1][0] + layout[-1][1].dtype.itemsize
        diff = kernarg_sz - packed_bytes
        assert sc_v == 0, f"{arch} {kn}: non-zero scratch={sc_v}B!"
        assert diff == 0, f"{arch} {kn}: kernarg size diff={diff} (elf={kernarg_sz}, packed={packed_bytes})!"
        if arch == "gfx1102":
          print(f"  [{arch}] {tag} T={Tq:2d} D={D:3d} P={P:5d} off={off}: scratch={sc_v}B lds={lds_v:5d}B vgpr={vg_v:3d} kernarg={kernarg_sz}B (diff=+0)")
    print(f"  [{arch}] ALL {len(cases)*2} ELFs verified: scratch=0B, ops_amd.py:432 kernarg diff=+0!")


def _verify_wave32_sim_exact() -> None:
  import array
  import random
  from tinygrad import Tensor, dtypes
  from tinygrad.llm.model import topk_mask

  print("\n=== 2. Verbatim C++ Wave32 Simulator vs Exact Reference & TinyGrad DEV=CPU topk_mask ===")
  sim_configs = [
    dict(B=1, Tq=3, H=4, D=128, P=8192, kpool=4, k_pools=512, off=0, positions=[0, 3, 100, 2044, 2048, 2052, 4744, 32764]),
    dict(B=1, Tq=1, H=4, D=128, P=8192, kpool=4, k_pools=512, off=2, positions=[2046, 4744, 32765]),
    dict(B=1, Tq=4, H=4, D=128, P=8192, kpool=4, k_pools=512, off=0, positions=[4744]),
    dict(B=1, Tq=3, H=4, D=128, P=16384, kpool=4, k_pools=512, off=0, positions=[40000]),
  ]
  rng = random.Random(12345)

  with tempfile.TemporaryDirectory() as td:
    for ci, cfg in enumerate(sim_configs):
      B, Tq, H, D, P, kpool, k_pools, off = (
        cfg["B"], cfg["Tq"], cfg["H"], cfg["D"], cfg["P"], cfg["kpool"], cfg["k_pools"], cfg["off"]
      )
      gx = min(16, max(1, (P + 7) // 8))
      src1, g1, _, kn1 = render_qsa_idx_score_hip(B, Tq, H, D, P, kpool, k_pools, off, gx, include_preamble=False)
      src2, _, _, kn2 = render_qsa_idx_topk_mask_hip(B, Tq, P, kpool, k_pools, off, include_preamble=False)
      cpp = (
        _WAVE32_SIM_HARNESS
        .replace("__KERNELS_PLACEHOLDER__", src1 + "\n" + src2)
        .replace("__SCORE_KN__", kn1)
        .replace("__TOPK_KN__", kn2)
      )
      cpp_path = os.path.join(td, f"sim_{ci}.cpp")
      bin_path = os.path.join(td, f"sim_{ci}")
      with open(cpp_path, "w") as f:
        f.write(cpp)
      import glob; cands = [os.environ.get("CXX"), shutil.which("g++"), *sorted(glob.glob("/nix/store/*-gcc-wrapper-*/bin/g++")), shutil.which("clang++")]; cxx = next((c for c in cands if c and os.path.exists(c)), None); assert cxx; subprocess.check_call([cxx, "-O2", "-std=c++17", "-pthread", cpp_path, "-o", bin_path])

      scenarios = [("gaussian_llm", None)]
      if ci == 0:
        scenarios += [("all_zeros", "zero"), ("1000way_ties", "ties"), ("extreme_exp", "extreme")]

      for sname, smode in scenarios:
        pos_list = cfg["positions"] if smode is None else [4744]
        for pos in pos_list:
          if smode == "zero":
            iq_list = [0.0] * (B * Tq * H * D)
            kp_list = [0.0] * (B * P * D)
          elif smode == "ties":
            iq_list = [1.0] * (B * Tq * H * D)
            kp_list = ([2.0] * (100 * D)) + ([1.0] * (1000 * D)) + ([0.25] * ((P - 1100) * D))
          elif smode == "extreme":
            iq_list = [rng.gauss(0.0, 1e-4) for _ in range(B * Tq * H * D)]
            kp_list = [rng.gauss(0.0, 0.5) for _ in range(B * P * D)]
            for p_i in range(5, 15):
              for d_i in range(D):
                kp_list[p_i * D + d_i] = 200.0
          else:
            iq_list = [rng.gauss(0.0, 0.5) for _ in range(B * Tq * H * D)]
            kp_list = [rng.gauss(0.0, 0.5) for _ in range(B * P * D)]

          # Quantize kp through TinyGrad CPU half so FP16 bytes are 100% IEEE-754 exact!
          iq_t = Tensor(iq_list, dtype=dtypes.float32, device="CPU").reshape(B, Tq, H, D).contiguous().realize()
          kp_t = Tensor(kp_list, dtype=dtypes.float32, device="CPU").reshape(B, P, D).half().contiguous().realize()

          iq_p = os.path.join(td, "iq.bin")
          kp_p = os.path.join(td, "kp.bin")
          sc_p = os.path.join(td, "sc.bin")
          pk_p = os.path.join(td, "pk.bin")
          with open(iq_p, "wb") as f: f.write(bytes(iq_t.data()))
          with open(kp_p, "wb") as f: f.write(bytes(kp_t.data()))
          subprocess.check_call([
            bin_path, iq_p, kp_p, sc_p, pk_p,
            str(pos), str(g1[0]), str(g1[1]), str(g1[2]), str(Tq), str(B), str(P),
          ])
          with open(pk_p, "rb") as f:
            got_bytes = f.read()
          got_pk = [b != 0 for b in got_bytes]

          # Exact TinyGrad DEV=CPU reference matching model.py:1073-1081!
          ref_sc_t = iq_t @ kp_t.float().transpose(-1, -2).unsqueeze(1)
          ref_sc_t = (ref_sc_t.relu() * (D ** -0.5)).sum(2).unsqueeze(1).contiguous().realize()
          ref_sc_flat = array.array("f", bytes(ref_sc_t.data()))

          ref_pk = [False] * (Tq * P)
          for t in range(Tq):
            n_val = max(0, min(P, (pos + off + t + 1) // kpool))
            base = t * P
            if n_val <= k_pools:
              for p_i in range(n_val):
                ref_pk[base + p_i] = True
            else:
              s_row = ref_sc_flat[base : base + n_val]
              order = sorted(range(n_val), key=lambda p_i: (-s_row[p_i], p_i))[:k_pools]
              for p_i in order:
                ref_pk[base + p_i] = True

          diff = sum(1 for a, b in zip(got_pk, ref_pk) if a != b)
          pops = [sum(got_pk[t * P : (t + 1) * P]) for t in range(Tq)]
          for t in range(Tq):
            n_val = max(0, min(P, (pos + off + t + 1) // kpool))
            expected_pop = min(n_val, k_pools)
            assert pops[t] == expected_pop, f"Popcount mismatch {pops[t]} != {expected_pop}"
          if smode is None and diff > 0:
            # Verify any diff is purely <1e-5 FMA vs add order at exact 512th boundary
            for t in range(Tq):
              n_val = max(0, min(P, (pos + off + t + 1) // kpool))
              if n_val > k_pools:
                base = t * P
                got_sum = sum(ref_sc_flat[base + p_i] for p_i in range(n_val) if got_pk[base + p_i])
                ref_sum = sum(ref_sc_flat[base + p_i] for p_i in range(n_val) if ref_pk[base + p_i])
                assert abs(got_sum - ref_sum) < 1e-4, f"Score sum diff {abs(got_sum - ref_sum)}"
            assert diff <= 2, f"Too many diffs ({diff}) on {sname} pos={pos}"
          else:
            assert diff == 0, f"Mismatch ({diff}) on {sname} T={Tq} P={P} pos={pos}!"

          if ci == 0 and sname == "gaussian_llm" and pos == 4744:
            q_pos_tg = Tensor(pos, device="CPU").reshape(1, 1, 1, 1) + Tensor.arange(Tq).to("CPU").reshape(1, 1, Tq, 1)
            tg_sc = ((Tensor.arange(P).to("CPU") + 1) * kpool <= q_pos_tg + 1).where(ref_sc_t, -math.inf)
            tg_pk = [b != 0 for b in bytes(topk_mask(tg_sc, k_pools).contiguous().realize().data())]
            tg_diff = sum(1 for a, b in zip(got_pk, tg_pk) if a != b)
            print(f"  [PASS] {sname:14s} T={Tq} P={P:5d} off={off} pos={pos:5d} diff_vs_exact={diff} diff_vs_tg_topk_mask={tg_diff} pops={pops}")
            assert tg_diff <= 2
          else:
            print(f"  [PASS] {sname:14s} T={Tq} P={P:5d} off={off} pos={pos:5d} diff_vs_exact={diff} pops={pops}")


def _verify_null_hip_jit() -> None:
  from tinygrad import Device, Tensor, TinyJit, UOp, dtypes

  if not str(Device.DEFAULT).startswith("NULL"):
    print("\n=== 3. Skipping NULL:HIP TinyJit check (run with DEV=NULL:HIP:gfx1102) ===")
    return
  print("\n=== 3. DEV=NULL:HIP:gfx1102 TinyJit Dynamic start_pos Capture + Replay ===")
  assert can_rdna3_qsa_indexer("NULL", 4, 128, 3, 8192, 4, 512) is True
  for Tq in (1, 3, 4):
    iq = Tensor.ones(1, Tq, 4, 128, dtype=dtypes.float32, device="NULL").contiguous().realize()
    kp = Tensor.ones(1, 8192, 128, dtype=dtypes.half, device="NULL").contiguous().realize()
    v_sp = UOp.variable("start_pos", 0, 32767)
    def run_fn(iq_in, kp_in, sp):
      return run_rdna3_qsa_indexer(iq_in, kp_in, sp, kpool=4, k_pools=512).realize()
    jit = TinyJit(run_fn)
    for pos in (2048, 3000, 4744, 12000):
      out = jit(iq, kp, v_sp.bind(pos))
      assert out.shape == (1, 1, Tq, 8192) and out.dtype == dtypes.bool
    print(f"  [PASS] TinyJit T={Tq}, P=8192 dynamic pos=(2048->3000->4744->12000) shape={out.shape} dtype={out.dtype}")

  # Symbolic prefill T_real inside @function(precompile=True) + @TinyJit!
  from tinygrad import function
  v_t = UOp.variable("toks", 1, 512)
  assert can_rdna3_qsa_indexer("NULL", 4, 128, v_t, 8192, 4, 512) is True
  iq_full = Tensor.ones(1, 512, 4, 128, dtype=dtypes.float32, device="NULL").contiguous().clone().realize()
  kp_full = Tensor.ones(1, 8192, 128, dtype=dtypes.half, device="NULL").contiguous().clone().realize()
  v_sp = UOp.variable("start_pos", 0, 32767)

  @function(precompile=True, allow_implicit=True)
  def _precomp(iq_in, kp_in, sp):
    return run_rdna3_qsa_indexer(iq_in, kp_in, sp, kpool=4, k_pools=512).contiguous()

  @TinyJit
  def _jit_sym(iq_in, kp_in, sp):
    return _precomp(iq_in, kp_in, sp)

  for pos, nt in ((2048, 512), (2560, 512), (3072, 128), (3200, 37)):
    out = _jit_sym(iq_full[:, :v_t.bind(nt), :, :].contiguous().realize(), kp_full, v_sp.bind(pos))
    assert out.dtype == dtypes.bool and int(out.max_shape[2]) == 512
  print("  [PASS] TinyJit+@function(precompile=True) symbolic T=(512->512->128->37), P=8192 dynamic pos OK!")


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--verify-all", action="store_true")
  args = ap.parse_args()
  if args.verify_all:
    _verify_comgr_and_kernargs()
    _verify_wave32_sim_exact()
    _verify_null_hip_jit()
    print("\nALL RDNA3 QSA INDEXER VERIFICATION CHECKS PASSED!")
