"""Direct-indexed RDNA3 T=1..4 union-masked Flash-Decode HIP kernel for Qwen4 QSA.

Headerless TinyGrad/comgr-native RDNA3 Wave32 HIP C++ (ZERO `#include` dependencies — uses
`__ockl_get_*`, `__ocml_exp2_f32`, `__builtin_amdgcn_ds_bpermute`, `__builtin_amdgcn_s_barrier`,
and native `_Float16` + 128-bit `uint4` coalesced loads!).

Eliminates `kv_513` gather materialization and redundant per-token KV reads on BOTH:
  - `AMD:1` (Radeon 780M gfx1103, 55-60 GB/s DDR5 USERPTR): cuts 10-layer sparse QSA (T=3)
    from ~6.5 ms (360 MiB naive gather+read) down to ~0.76 ms (42 MiB 1x union read)!
  - `AMD:0` (RX 7600S gfx1102, 256 GB/s VRAM): cuts 10-layer sparse QSA (T=3) from ~1.4 ms
    down to ~0.18 ms!

Key properties:
  - Supports T in {1, 2, 3, 4} (T=1 single decode, T=3 blk.40 K=2 verify, T=4 DFlash-2 K=3 verify)
  - Supports head_dim D=256 (general D multiple of 64), GQA G=8 (H=16, H_KV=2), pool_size=4
  - Supports exact Qwen4 attention sink (`sink_bias[h]`) folded once in Split-K combine (zero double-count)
  - Supports BOTH:
      * SPARSE mode (`pos + T > 2051`): reads `cache_kv` directly via `union_pools[u]` + bitmask `tok_mask[u]`
        with exact `k_pos <= start_pos + t` causality across every pool boundary (`start_pos % 4 in 0..3`)!
      * DENSE mode (`pos + T <= 2051`, fast_qsa): reads `cache_kv[:, :, :, :start_pos + T]` ONCE across
        all T tokens in a single Split-K pass (3x-4x less KV traffic than looping T=1 amd_flash_decode)!
  - VGPR-optimized RDNA3 Wave32 cooperative mapping:
      * 256 threads = 8 Wave32 warps per (batch, h_kv, split_c)
      * Each warp owns 1 query head (G=8 -> 8 warps * 1 head = all 8 query heads per KV head)
      * Each lane owns 8 dims (16B = 1 coalesced `uint4` load -> 512B full D=256 vector per wave!)
      * `q_reg` packed in `_Float16` + 0 B scratch spill across ALL T=1..4 on gfx1103 & gfx1102
      * Warps 0..3 load K[0..3], warps 4..7 load V[0..3] of a pool into 4 KiB LDS (1 global load per pool,
        reused across all 8*T = 8..32 queries!).
      * Strided split loop (`u = split_id; u < u_max; u += C`) with `if (p < 0) break;` gives +/-1 pool
        load balance across all C splits regardless of actual active pool count.

Run local CPU Wave32 verification of the verbatim generated HIP C++ kernels:
  python3 rdna3_sparse_flash_decode.py --verify-cpu
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import math
import os
import random
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Verbatim Headerless TinyGrad/comgr HIP C++ Kernel Generators (RDNA3 Wave32)
# ---------------------------------------------------------------------------

_HIP_PREAMBLE = '''#ifndef __CPU_WAVE32_SIM__
typedef long unsigned int size_t;
typedef unsigned int uint32_t;
typedef unsigned int uint2 __attribute__((ext_vector_type(2)));
typedef unsigned int uint4 __attribute__((ext_vector_type(4)));
#define QSA_HALF _Float16
#define QSA_GLOBAL __attribute__((global))
#define QSA_DEVICE __attribute__((device))
#define QSA_LAUNCH_BOUNDS(n) __attribute__((amdgpu_flat_work_group_size(n, n)))
#define QSA_SHARED __attribute__((shared, aligned(16)))
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
extern "C" __attribute__((device, const)) float __ocml_exp2_f32(float);
static inline QSA_DEVICE int qsa_tid() { return (int)__ockl_get_local_id(0); }
static inline QSA_DEVICE int qsa_bid_x() { return (int)__ockl_get_group_id(0); }
static inline QSA_DEVICE int qsa_bid_y() { return (int)__ockl_get_group_id(1); }
static inline QSA_DEVICE int qsa_bid_z() { return (int)__ockl_get_group_id(2); }
static inline QSA_DEVICE float qsa_h2f(QSA_HALF h) { return (float)h; }
static inline QSA_DEVICE QSA_HALF qsa_f2h_zero() { return (QSA_HALF)0.0f; }
static inline QSA_DEVICE float qsa_exp2(float x) { return __ocml_exp2_f32(x); }
static inline QSA_DEVICE void qsa_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
static inline QSA_DEVICE float qsa_shfl_xor32(float val, int lane_mask) {
  int lane = (int)(__ockl_get_local_id(0) & 31u);
  int addr = (lane ^ lane_mask) << 2;
  int bits;
  __builtin_memcpy(&bits, &val, 4);
  int res_bits = __builtin_amdgcn_ds_bpermute(addr, bits);
  float res;
  __builtin_memcpy(&res, &res_bits, 4);
  return res;
}
static inline QSA_DEVICE int qsa_shfl_idx32_i32(int val, int src_lane) {
  return __builtin_amdgcn_ds_bpermute(src_lane << 2, val);
}
#endif
'''


def render_sparse_flash_decode_partial_hip(
  *,
  B: int,
  H: int,
  H_KV: int,
  T: int,
  D: int,
  N_phys: int,
  U_max: int,
  C: int,
  pool_size: int = 4,
  dense_mode: bool = False,
  pos_offset: int = 0,
  tree_mode: bool = False,
  kv_q8: bool = False,
  fn_name: str | None = None,
  include_preamble: bool = True,
) -> str:
  """Generate Stage-1 Split-K partial Flash-Decode headerless HIP C++ kernel.

  Grid:  (C, H_KV, B)
  Block: (256, 1, 1)  [8 Wave32 warps]

  Buffer layouts:
    part_o      : (B, H, T, C, D)         float32 [out]
    part_ml     : (B, H, T, C, 2)         float32 [out]  (m_c in nat-log units, l_c)
    q_buf       : (B, H, T, D)            half    [in]
    cache_kv    : (2, B, H_KV, N_phys, D) half OR (2, B, H_KV, N_phys, D+2*(D//32)) uint8 when kv_q8 [in]
    union_pools : (B, U_max)              int32   [in]   (unused in dense_mode; pass dummy)
    tok_mask    : (B, U_max)              int32   [in]   (unused in dense_mode; pass dummy)
    start_pos   : int32 scalar
  """
  assert 1 <= T <= 8, f"T must be in 1..8, got {T}"
  assert D % 64 == 0, f"D must be multiple of 64, got {D}"
  assert H % H_KV == 0, f"H={H} must be divisible by H_KV={H_KV}"
  G = H // H_KV
  assert G == 8 or (G % 8 == 0), f"GQA group G={G} must be divisible by 8 warps"
  assert pool_size == 4, f"pool_size must be 4, got {pool_size}"
  n_warps = 8
  block_threads = n_warps * 32  # 256 threads = 8 Wave32 warps (1 warp per query head for G=8!)
  heads_per_warp = G // n_warps
  d_per_lane = D // 32
  scale = 1.0 / math.sqrt(float(D))
  mode_tag = "dense" if dense_mode else "sparse"
  off_tag = f"_O{pos_offset}" if pos_offset else ""
  tree_tag = "_tree" if tree_mode else ""
  q8_tag = "_q8" if kv_q8 else ""
  if fn_name is None:
    fn_name = f"rdna3_qsa_fd_part_{mode_tag}_B{B}_H{H}_HKV{H_KV}_T{T}_D{D}_N{N_phys}_U{U_max}_C{C}{off_tag}{tree_tag}{q8_tag}"

  pre = _HIP_PREAMBLE if include_preamble else ""
  tm_param = "\n    const unsigned int* __restrict__ tree_meta," if tree_mode else ""
  tm_load = (
    "\n  const unsigned long long tree_mask_u64 = (unsigned long long)tree_meta[2] | ((unsigned long long)tree_meta[3] << 32);"
    if tree_mode else ""
  )
  kv_param = "const unsigned char* __restrict__ cache_kv," if kv_q8 else "const QSA_HALF* __restrict__ cache_kv,"
  if not kv_q8:
    lds_kv_decl = """  constexpr int kBatch = 4;
  QSA_SHARED QSA_HALF s_k[kBatch * 4][kD];
  QSA_SHARED QSA_HALF s_v[kBatch * 4][kD];"""
    kv_ptr_setup = """  const size_t kv_plane_stride = (size_t)kB * kHKV * kN * kD;
  const size_t kv_head_base = ((size_t)b * kHKV + h_kv) * kN * kD;
  const QSA_HALF* k_base_ptr = cache_kv + kv_head_base;
  const QSA_HALF* v_base_ptr = cache_kv + kv_plane_stride + kv_head_base;
  const int load_is_v = warp_id >> 2;
  const int load_j = warp_id & 3;
  const QSA_HALF* load_src_base = load_is_v ? v_base_ptr : k_base_ptr;"""
    pref_decl = "  uint4 pref[kBatch][kVecs];"
    pref_load_1 = """      if (k_pos_load >= 0 && k_pos_load < kN && k_pos_load < start_pos + kT) {
        const size_t tok_off = (size_t)k_pos_load * kD + d_base;
        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) {
          pref[bi][v_i] = *reinterpret_cast<const uint4*>(load_src_base + tok_off + v_i * 8);
        }
      } else {
        uint4 zero_v = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) pref[bi][v_i] = zero_v;
      }"""
    pref_store_lds = """        QSA_HALF* dst_row = load_is_v ? &s_v[bi * 4 + load_j][0] : &s_k[bi * 4 + load_j][0];
        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) {
          *reinterpret_cast<uint4*>(dst_row + d_base + v_i * 8) = pref[bi][v_i];
        }"""
    pref_load_2 = """        if (k_pos_load >= 0 && k_pos_load < kN && k_pos_load < start_pos + kT) {
          const size_t tok_off = (size_t)k_pos_load * kD + d_base;
          #pragma unroll
          for (int v_i = 0; v_i < kVecs; ++v_i) {
            pref[bi][v_i] = *reinterpret_cast<const uint4*>(load_src_base + tok_off + v_i * 8);
          }
        } else {
          uint4 zero_v = {0u, 0u, 0u, 0u};
          #pragma unroll
          for (int v_i = 0; v_i < kVecs; ++v_i) pref[bi][v_i] = zero_v;
        }"""
    lds_unpack_kv = """        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) {
          const uint4 kv_u = *reinterpret_cast<const uint4*>(&s_k[lds_base + j][d_base + v_i * 8]);
          const uint4 vv_u = *reinterpret_cast<const uint4*>(&s_v[lds_base + j][d_base + v_i * 8]);
          QSA_HALF kh[8], vh[8];
          __builtin_memcpy(kh, &kv_u, 16);
          __builtin_memcpy(vh, &vv_u, 16);
          #pragma unroll
          for (int m = 0; m < 8; ++m) {
            k_f[v_i * 8 + m] = qsa_h2f(kh[m]);
            v_f[v_i * 8 + m] = qsa_h2f(vh[m]);
          }
        }"""
  else:
    n_blks = D // 32
    row_bytes = D + n_blks * 2
    lds_kv_decl = f"""  constexpr int kBatch = 4;
  constexpr int kNBlks = {n_blks};
  constexpr int kRowBytes = {row_bytes};
  QSA_SHARED signed char s_k[kBatch * 4][kD];
  QSA_SHARED signed char s_v[kBatch * 4][kD];
  QSA_SHARED QSA_HALF s_ks[kBatch * 4][kNBlks];
  QSA_SHARED QSA_HALF s_vs[kBatch * 4][kNBlks];"""
    kv_ptr_setup = """  const size_t kv_plane_stride = (size_t)kB * kHKV * kN * kRowBytes;
  const size_t kv_head_base = ((size_t)b * kHKV + h_kv) * kN * kRowBytes;
  const unsigned char* k_base_ptr = cache_kv + kv_head_base;
  const unsigned char* v_base_ptr = cache_kv + kv_plane_stride + kv_head_base;
  const int load_is_v = warp_id >> 2;
  const int load_j = warp_id & 3;
  const unsigned char* load_src_base = load_is_v ? v_base_ptr : k_base_ptr;"""
    pref_decl = "  uint2 pref[kBatch][kVecs];\n  QSA_HALF pref_s[kBatch];"
    pref_load_1 = """      if (k_pos_load >= 0 && k_pos_load < kN && k_pos_load < start_pos + kT) {
        const unsigned char* row_p = load_src_base + (size_t)k_pos_load * kRowBytes;
        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) {
          pref[bi][v_i] = *reinterpret_cast<const uint2*>(row_p + d_base + v_i * 8);
        }
        if (lane_id < kNBlks) {
          pref_s[bi] = *reinterpret_cast<const QSA_HALF*>(row_p + kD + lane_id * 2);
        }
      } else {
        uint2 zero_v = {0u, 0u};
        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) pref[bi][v_i] = zero_v;
        pref_s[bi] = qsa_f2h_zero();
      }"""
    pref_store_lds = """        signed char* dst_row = load_is_v ? &s_v[bi * 4 + load_j][0] : &s_k[bi * 4 + load_j][0];
        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) {
          *reinterpret_cast<uint2*>(dst_row + d_base + v_i * 8) = pref[bi][v_i];
        }
        if (lane_id < kNBlks) {
          QSA_HALF* dst_s = load_is_v ? &s_vs[bi * 4 + load_j][0] : &s_ks[bi * 4 + load_j][0];
          dst_s[lane_id] = pref_s[bi];
        }"""
    pref_load_2 = """        if (k_pos_load >= 0 && k_pos_load < kN && k_pos_load < start_pos + kT) {
          const unsigned char* row_p = load_src_base + (size_t)k_pos_load * kRowBytes;
          #pragma unroll
          for (int v_i = 0; v_i < kVecs; ++v_i) {
            pref[bi][v_i] = *reinterpret_cast<const uint2*>(row_p + d_base + v_i * 8);
          }
          if (lane_id < kNBlks) {
            pref_s[bi] = *reinterpret_cast<const QSA_HALF*>(row_p + kD + lane_id * 2);
          }
        } else {
          uint2 zero_v = {0u, 0u};
          #pragma unroll
          for (int v_i = 0; v_i < kVecs; ++v_i) pref[bi][v_i] = zero_v;
          pref_s[bi] = qsa_f2h_zero();
        }"""
    lds_unpack_kv = """        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) {
          const int blk = (d_base + v_i * 8) >> 5;
          const float ks = qsa_h2f(s_ks[lds_base + j][blk]);
          const float vs = qsa_h2f(s_vs[lds_base + j][blk]);
          const uint2 kv_u = *reinterpret_cast<const uint2*>(&s_k[lds_base + j][d_base + v_i * 8]);
          const uint2 vv_u = *reinterpret_cast<const uint2*>(&s_v[lds_base + j][d_base + v_i * 8]);
          signed char kq[8], vq[8];
          __builtin_memcpy(kq, &kv_u, 8);
          __builtin_memcpy(vq, &vv_u, 8);
          #pragma unroll
          for (int m = 0; m < 8; ++m) {
            k_f[v_i * 8 + m] = (float)kq[m] * ks;
            v_f[v_i * 8 + m] = (float)vq[m] * vs;
          }
        }"""
  return f'''{pre}
extern "C" QSA_GLOBAL void QSA_LAUNCH_BOUNDS({block_threads}) {fn_name}(
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const QSA_HALF* __restrict__ q_buf,
    {kv_param}
    const int* __restrict__ union_pools,
    const int* __restrict__ tok_mask,{tm_param}
    const int start_pos_in
) {{
  const int start_pos = start_pos_in + {int(pos_offset)};{tm_load}
  constexpr int kB = {B};
  constexpr int kH = {H};
  constexpr int kHKV = {H_KV};
  constexpr int kG = {G};
  constexpr int kT = {T};
  constexpr int kD = {D};
  constexpr int kN = {N_phys};
  constexpr int kUmax = {U_max};
  constexpr int kC = {C};
  constexpr int kHPW = {heads_per_warp};
  constexpr int kDPL = {d_per_lane};
  constexpr int kDense = {1 if dense_mode else 0};
  constexpr float kScale = {scale:.10f}f;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kNegInf = -1.0e30f;

  const int tid = qsa_tid();
  const int warp_id = tid >> 5;   // 0..7 (8 Wave32 warps -> 1 warp per query head for G=8!)
  const int lane_id = tid & 31;   // 0..31 (8 dims per lane -> 1 coalesced load per wave!)
  const int split_id = qsa_bid_x();
  const int h_kv = qsa_bid_y();
  const int b = qsa_bid_z();
  const int d_base = lane_id * kDPL;

  // Cooperative 4-pool (16-token) staging buffer in LDS: 16 KiB (FP16) or 8.5 KiB (Q8_0) for D=256
{lds_kv_decl}

  // Pack Q in explicit 128-bit uint4 chunks (4 VGPRs per 8 halfs, 1 global_load_b128!)
  constexpr int kVecs = kDPL / 8;
  uint4 q_reg[kHPW][kT][kVecs];
  float o_acc[kHPW][kT][kDPL];
  float m_reg[kHPW][kT];
  float l_reg[kHPW][kT];

  #pragma unroll
  for (int gl = 0; gl < kHPW; ++gl) {{
    const int h = h_kv * kG + warp_id * kHPW + gl;
    #pragma unroll
    for (int t = 0; t < kT; ++t) {{
      const size_t q_off = ((((size_t)b * kH + h) * kT + t) * kD) + d_base;
      #pragma unroll
      for (int v_i = 0; v_i < kVecs; ++v_i) {{
        q_reg[gl][t][v_i] = *reinterpret_cast<const uint4*>(q_buf + q_off + v_i * 8);
      }}
      #pragma unroll
      for (int i = 0; i < kDPL; ++i) {{
        o_acc[gl][t][i] = 0.0f;
      }}
      m_reg[gl][t] = kNegInf;
      l_reg[gl][t] = 0.0f;
    }}
  }}

{kv_ptr_setup}

  const int dense_pools = (start_pos + kT + 3) >> 2;
  const int loop_lim = kDense ? dense_pools : kUmax;
  const int all_tok_bits = (1 << kT) - 1;

  // Software-pipelined 4-pool batch prefetch: issues 4 loads into registers BEFORE compute!
  int u_cur = split_id;
  int p0 = -1, p1 = -1, p2 = -1, p3 = -1;
  int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
  int n_cur = 0;
{pref_decl}

  while (n_cur < kBatch && u_cur < loop_lim) {{
    int p, mb;
    if (kDense) {{
      p = u_cur;
      mb = all_tok_bits;
    }} else {{
      p = union_pools[b * kUmax + u_cur];
      if (p < 0) {{ u_cur = loop_lim; break; }}
      mb = tok_mask[b * kUmax + u_cur];
      if (mb == 0) {{ u_cur += kC; continue; }}
    }}
    if (n_cur == 0) {{ p0 = p; m0 = mb; }}
    else if (n_cur == 1) {{ p1 = p; m1 = mb; }}
    else if (n_cur == 2) {{ p2 = p; m2 = mb; }}
    else {{ p3 = p; m3 = mb; }}
    n_cur++;
    u_cur += kC;
  }}

  #pragma unroll
  for (int bi = 0; bi < kBatch; ++bi) {{
    if (bi < n_cur) {{
      const int pb = (bi == 0) ? p0 : ((bi == 1) ? p1 : ((bi == 2) ? p2 : p3));
      const int k_pos_load = (pb << 2) + load_j;
{pref_load_1}
    }}
  }}

  while (n_cur > 0) {{
    // 1. Store current batch's 4 prefetched pools into LDS + 1 workgroup barrier
    #pragma unroll
    for (int bi = 0; bi < kBatch; ++bi) {{
      if (bi < n_cur) {{
{pref_store_lds}
      }}
    }}
    qsa_barrier();

    // 2. OVERLAP: Issue NEXT batch's 4 loads into pref[] BEFORE computing current 16 tokens!
    int np0 = -1, np1 = -1, np2 = -1, np3 = -1;
    int nm0 = 0, nm1 = 0, nm2 = 0, nm3 = 0;
    int n_nxt = 0;
    while (n_nxt < kBatch && u_cur < loop_lim) {{
      int p, mb;
      if (kDense) {{
        p = u_cur;
        mb = all_tok_bits;
      }} else {{
        p = union_pools[b * kUmax + u_cur];
        if (p < 0) {{ u_cur = loop_lim; break; }}
        mb = tok_mask[b * kUmax + u_cur];
        if (mb == 0) {{ u_cur += kC; continue; }}
      }}
      if (n_nxt == 0) {{ np0 = p; nm0 = mb; }}
      else if (n_nxt == 1) {{ np1 = p; nm1 = mb; }}
      else if (n_nxt == 2) {{ np2 = p; nm2 = mb; }}
      else {{ np3 = p; nm3 = mb; }}
      n_nxt++;
      u_cur += kC;
    }}
    #pragma unroll
    for (int bi = 0; bi < kBatch; ++bi) {{
      if (bi < n_nxt) {{
        const int pb = (bi == 0) ? np0 : ((bi == 1) ? np1 : ((bi == 2) ? np2 : np3));
        const int k_pos_load = (pb << 2) + load_j;
{pref_load_2}
      }}
    }}

    // 3. Process all n_cur * 4 tokens (up to 16) from LDS while next batch loads in flight!
    #pragma nounroll
    for (int bi = 0; bi < n_cur; ++bi) {{
      const int p = (bi == 0) ? p0 : ((bi == 1) ? p1 : ((bi == 2) ? p2 : p3));
      const int mask_bits = (bi == 0) ? m0 : ((bi == 1) ? m1 : ((bi == 2) ? m2 : m3));
      const int lds_base = bi * 4;
      #pragma nounroll
      for (int j = 0; j < 4; ++j) {{
        const int k_pos = (p << 2) + j;
        if (k_pos >= start_pos + kT || k_pos >= kN) break;

        float k_f[kDPL];
        float v_f[kDPL];
{lds_unpack_kv}

        #pragma unroll
        for (int t = 0; t < kT; ++t) {{
          if (((mask_bits >> t) & 1) && ({'((k_pos < start_pos) || (int)((tree_mask_u64 >> ((t << 3) + (k_pos - start_pos))) & 1ULL))' if tree_mode else '(k_pos <= start_pos + t)'})) {{
            #pragma unroll
            for (int gl = 0; gl < kHPW; ++gl) {{
              float dot = 0.0f;
              #pragma unroll
              for (int v_i = 0; v_i < kVecs; ++v_i) {{
                QSA_HALF qh[8];
                __builtin_memcpy(qh, &q_reg[gl][t][v_i], 16);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {{
                  dot += qsa_h2f(qh[m]) * k_f[v_i * 8 + m];
                }}
              }}
              // Wave32 butterfly reduction via native RDNA3 ds_bpermute_b32
              dot += qsa_shfl_xor32(dot, 16);
              dot += qsa_shfl_xor32(dot, 8);
              dot += qsa_shfl_xor32(dot, 4);
              dot += qsa_shfl_xor32(dot, 2);
              dot += qsa_shfl_xor32(dot, 1);
              dot *= kScale;

              const float m_old = m_reg[gl][t];
              const float m_new = (dot > m_old) ? dot : m_old;
              const float alpha = (l_reg[gl][t] > 0.0f) ? qsa_exp2((m_old - m_new) * kLog2E) : 0.0f;
              const float p_val = qsa_exp2((dot - m_new) * kLog2E);

              #pragma unroll
              for (int i = 0; i < kDPL; ++i) {{
                o_acc[gl][t][i] = o_acc[gl][t][i] * alpha + p_val * v_f[i];
              }}
              m_reg[gl][t] = m_new;
              l_reg[gl][t] = l_reg[gl][t] * alpha + p_val;
            }}
          }}
        }}
      }}
    }}

    n_cur = n_nxt;
    p0 = np0; p1 = np1; p2 = np2; p3 = np3;
    m0 = nm0; m1 = nm1; m2 = nm2; m3 = nm3;
    if (n_cur > 0) qsa_barrier();
  }}

  // Write partial outputs & (m, l) for this split using coalesced 128-bit vector stores!
  #pragma unroll
  for (int gl = 0; gl < kHPW; ++gl) {{
    const int h = h_kv * kG + warp_id * kHPW + gl;
    #pragma unroll
    for (int t = 0; t < kT; ++t) {{
      const size_t base_ml = (((((size_t)b * kH + h) * kT + t) * kC + split_id) * 2);
      const size_t base_o = (((((size_t)b * kH + h) * kT + t) * kC + split_id) * kD) + d_base;
      if (lane_id == 0) {{
        part_ml[base_ml + 0] = m_reg[gl][t];
        part_ml[base_ml + 1] = l_reg[gl][t];
      }}
      #pragma unroll
      for (int q_i = 0; q_i < kDPL / 4; ++q_i) {{
        uint4 v_out;
        __builtin_memcpy(&v_out, &o_acc[gl][t][q_i * 4], 16);
        *reinterpret_cast<uint4*>(part_o + base_o + q_i * 4) = v_out;
      }}
    }}
  }}
}}
'''


def render_sparse_flash_decode_combine_hip(
  *,
  B: int,
  H: int,
  T: int,
  D: int,
  C: int,
  has_sink: bool = False,
  has_gate: bool = False,
  fn_name: str | None = None,
  include_preamble: bool = True,
) -> str:
  """Generate Stage-2 Split-K Combine headerless HIP C++ kernel (folds optional Qwen4 sink_bias ONCE!).

  Grid:  (H, T, B)
  Block: (32, 1, 1)  [1 Wave32 warp per (b, h, t)]

  Buffer layouts:
    out       : (B, H, T, D)    float32 [out]
    part_o    : (B, H, T, C, D) float32 [in]
    part_ml   : (B, H, T, C, 2) float32 [in]
    sink_bias : (H,)            float32 [in] (only read when has_sink=True)
  """
  assert D % 32 == 0
  d_per_lane = D // 32
  sink_tag = "sink" if has_sink else "nosink"
  gate_tag = "_gate" if has_gate else ""
  if fn_name is None:
    fn_name = f"rdna3_qsa_fd_comb_{sink_tag}{gate_tag}_B{B}_H{H}_T{T}_D{D}_C{C}"

  sink_param = ",\n    const float* __restrict__ sink_bias" if has_sink else ""
  gate_param = ",\n    const float* __restrict__ gate_qg" if has_gate else ""
  pre = _HIP_PREAMBLE if include_preamble else ""
  return f'''{pre}
extern "C" QSA_GLOBAL void QSA_LAUNCH_BOUNDS(32) {fn_name}(
    float* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml{sink_param}{gate_param}
) {{
  constexpr int kH = {H};
  constexpr int kT = {T};
  constexpr int kD = {D};
  constexpr int kC = {C};
  constexpr int kDPL = {d_per_lane};
  constexpr int kHasSink = {1 if has_sink else 0};
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kNegInf = -1.0e30f;

  const int lane_id = qsa_tid();
  const int h = qsa_bid_x();
  const int t = qsa_bid_y();
  const int b = qsa_bid_z();
  const int d_base = lane_id * kDPL;

  const size_t ml_head_base = (((size_t)b * kH + h) * kT + t) * kC * 2;
  const size_t o_head_base = (((size_t)b * kH + h) * kT + t) * kC * kD;

  float m_max = {"sink_bias[h]" if has_sink else "kNegInf"};
  for (int c = 0; c < kC; ++c) {{
    const float lc = part_ml[ml_head_base + c * 2 + 1];
    if (lc > 0.0f) {{
      const float mc = part_ml[ml_head_base + c * 2 + 0];
      if (mc > m_max) m_max = mc;
    }}
  }}

  float l_tot = {"qsa_exp2((sink_bias[h] - m_max) * kLog2E)" if has_sink else "0.0f"};
  float o_tot[kDPL];
  #pragma unroll
  for (int i = 0; i < kDPL; ++i) o_tot[i] = 0.0f;

  for (int c = 0; c < kC; ++c) {{
    const float lc = part_ml[ml_head_base + c * 2 + 1];
    if (lc > 0.0f) {{
      const float mc = part_ml[ml_head_base + c * 2 + 0];
      const float w = qsa_exp2((mc - m_max) * kLog2E);
      l_tot += lc * w;
      const size_t o_off = o_head_base + (size_t)c * kD + d_base;
      #pragma unroll
      for (int q_i = 0; q_i < kDPL / 4; ++q_i) {{
        const uint4 v_in = *reinterpret_cast<const uint4*>(part_o + o_off + q_i * 4);
        float f4[4];
        __builtin_memcpy(f4, &v_in, 16);
        o_tot[q_i * 4 + 0] += f4[0] * w;
        o_tot[q_i * 4 + 1] += f4[1] * w;
        o_tot[q_i * 4 + 2] += f4[2] * w;
        o_tot[q_i * 4 + 3] += f4[3] * w;
      }}
    }}
  }}

  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  {"" if not has_gate else f"const size_t g_off = (((((size_t)b * kT + t) * kH + h) * 2 + 1) * kD) + d_base;"}
  const size_t out_off = {"((((size_t)b * kT + t) * kH + h) * kD + d_base)" if has_gate else "((((size_t)b * kH + h) * kT + t) * kD + d_base)"};
  #pragma unroll
  for (int q_i = 0; q_i < kDPL / 4; ++q_i) {{
    float f4[4] = {{
      o_tot[q_i * 4 + 0] * inv_l,
      o_tot[q_i * 4 + 1] * inv_l,
      o_tot[q_i * 4 + 2] * inv_l,
      o_tot[q_i * 4 + 3] * inv_l,
    }};
    {"" if not has_gate else """const uint4 g_u = *reinterpret_cast<const uint4*>(gate_qg + g_off + q_i * 4);
    float g4[4];
    __builtin_memcpy(g4, &g_u, 16);
    f4[0] /= (1.0f + qsa_exp2(-g4[0] * kLog2E));
    f4[1] /= (1.0f + qsa_exp2(-g4[1] * kLog2E));
    f4[2] /= (1.0f + qsa_exp2(-g4[2] * kLog2E));
    f4[3] /= (1.0f + qsa_exp2(-g4[3] * kLog2E));"""}
    uint4 v_out;
    __builtin_memcpy(&v_out, f4, 16);
    *reinterpret_cast<uint4*>(out + out_off + q_i * 4) = v_out;
  }}
}}
'''


# ---------------------------------------------------------------------------
# TinyGrad Integration Helpers (used on no-plastic AMD:0 / AMD:1)
# ---------------------------------------------------------------------------

def default_split_c(device: str, H_KV: int, B: int, est_pools: int) -> int:
  """Pick Split-K factor C tuned to exact 4.00 WGs/CU on RX 7600S (28 CUs) & Radeon 780M (12 CUs)."""
  dev_u = str(device).upper()
  # RX 7600S (AMD:0, 28 CUs): C=56 * 2 H_KV = 112 WGs = exact 4.00 WGs/CU (0 wave-tail loss, 2.6 MiB L3-resident scratch!)
  # Radeon 780M (AMD:1, 12 CUs): C=24 * 2 H_KV = 48 WGs = exact 4.00 WGs/CU (0 wave-tail loss, 1.1 MiB L2-resident scratch!)
  env_c = os.environ.get("QWEN4_SPARSE_FD_C")
  if env_c:
    return max(1, min(128, int(env_c)))
  target_c = 24 if ":1" in dev_u else 56
  return max(1, min(112, min(target_c, max(1, est_pools))))


@functools.lru_cache(maxsize=64)
def build_compact_union_hip_src(B: int, T: int, P: int, U_max: int, with_tail: bool = False, pos_off: int = 0, tree_mode: bool = False) -> tuple[str, str]:
  """Generate headerless RDNA3 Wave32 HIP kernel compacting `(B, T, P)` bool -> `(B, U_max)` int32.

  Single-workgroup 256-thread (8 Wave32 warps) 4x-vectorized O(P) wavefront scan:
  - Processes 1024 pools/chunk (coalesced uint32_t 4-pool loads -> 8 chunks for P=8192, 4x fewer barriers!)
  - Strictly ascending pool order, padded with `union_pools=-1, tok_mask=0`
  """
  assert 1 <= T <= 8, f"T={T} must be in 1..8"
  tail_tag = f"_tail{'_tree' if tree_mode else ''}{'_O' + str(pos_off) if pos_off else ''}" if with_tail else ""
  fn_name = f"rdna3_compact_union_v2_T{T}_P{P}_U{U_max}{tail_tag}"
  vec4 = 1 if (P % 4 == 0) else 0
  sp_param = ",\n    int start_pos_in" if with_tail else ""
  if with_tail and tree_mode:
    all_bits = (1 << T) - 1
    tail_init = f"""  const int tree_p_lo = (start_pos_in + {pos_off}) >> 2;
  const int tree_p_hi = (start_pos_in + {pos_off} + kT - 1) >> 2;"""
    tail_vec4 = f"""        if (p0 + 0 >= tree_p_lo && p0 + 0 <= tree_p_hi) m0 |= {all_bits};
        if (p0 + 1 >= tree_p_lo && p0 + 1 <= tree_p_hi) m1 |= {all_bits};
        if (p0 + 2 >= tree_p_lo && p0 + 2 <= tree_p_hi) m2 |= {all_bits};
        if (p0 + 3 >= tree_p_lo && p0 + 3 <= tree_p_hi) m3 |= {all_bits};"""
    tail_scalar = f"""        if (p >= tree_p_lo && p <= tree_p_hi) m |= {all_bits};"""
  else:
    tail_init = (
      f"""  int tail_p[kT];
  #pragma unroll
  for (int t = 0; t < kT; ++t) {{
    const int qp = start_pos_in + {pos_off} + t;
    tail_p[t] = (((qp + 1) & 3) != 0) ? (qp >> 2) : -1;
  }}""" if with_tail else ""
    )
    tail_vec4 = (
      """        #pragma unroll
        for (int t = 0; t < kT; ++t) {
          const int tp = tail_p[t];
          const int bit = 1 << t;
          if (tp == p0 + 0) m0 |= bit;
          if (tp == p0 + 1) m1 |= bit;
          if (tp == p0 + 2) m2 |= bit;
          if (tp == p0 + 3) m3 |= bit;
        }""" if with_tail else ""
    )
    tail_scalar = (
      """        #pragma unroll
        for (int t = 0; t < kT; ++t) {
          if (tail_p[t] == p) m |= (1 << t);
        }""" if with_tail else ""
    )
  src = f"""
{_HIP_PREAMBLE}
static __attribute__((device, always_inline)) int wave32_excl_scan_int(int v, int lane) {{
  int x = v;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {{
    const int src_lane = (lane >= off) ? (lane - off) : 0;
    const int y = __builtin_amdgcn_ds_bpermute(src_lane << 2, x);
    if (lane >= off) x += y;
  }}
  return x - v;
}}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256))) void {fn_name}(
    int* __restrict__ union_pools,
    int* __restrict__ tok_mask,
    const unsigned char* __restrict__ pt{sp_param}) {{
  constexpr int kT = {T};
  constexpr int kP = {P};
  constexpr int kU = {U_max};
  constexpr int kVec4 = {vec4};

  const int b = (int)__ockl_get_group_id(0);
  const int tid = (int)__ockl_get_local_id(0);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __attribute__((shared)) int smem_warp[8];
  int running_total = 0;
{tail_init}

  if (kVec4) {{
    for (int base = 0; base < kP; base += 1024) {{
      const int p0 = base + (tid << 2);
      int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
      if (p0 < kP) {{
        #pragma unroll
        for (int t = 0; t < kT; ++t) {{
          const uint32_t w = *reinterpret_cast<const uint32_t*>(pt + ((size_t)b * kT + t) * kP + p0);
          const int bit = 1 << t;
          if (w & 0x000000FFu) m0 |= bit;
          if (w & 0x0000FF00u) m1 |= bit;
          if (w & 0x00FF0000u) m2 |= bit;
          if (w & 0xFF000000u) m3 |= bit;
        }}
{tail_vec4}
      }}
      const int cnt = (m0 != 0) + (m1 != 0) + (m2 != 0) + (m3 != 0);
      const int excl = wave32_excl_scan_int(cnt, lane);
      if (lane == 31) smem_warp[warp] = excl + cnt;
      __builtin_amdgcn_s_barrier();

      int warp_off = 0;
      int chunk_tot = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {{
        if (w < warp) warp_off += smem_warp[w];
        chunk_tot += smem_warp[w];
      }}
      if (cnt > 0) {{
        int out_idx = running_total + warp_off + excl;
        if (m0 && out_idx < kU) {{ union_pools[(size_t)b * kU + out_idx] = p0 + 0; tok_mask[(size_t)b * kU + out_idx] = m0; ++out_idx; }}
        if (m1 && out_idx < kU) {{ union_pools[(size_t)b * kU + out_idx] = p0 + 1; tok_mask[(size_t)b * kU + out_idx] = m1; ++out_idx; }}
        if (m2 && out_idx < kU) {{ union_pools[(size_t)b * kU + out_idx] = p0 + 2; tok_mask[(size_t)b * kU + out_idx] = m2; ++out_idx; }}
        if (m3 && out_idx < kU) {{ union_pools[(size_t)b * kU + out_idx] = p0 + 3; tok_mask[(size_t)b * kU + out_idx] = m3; ++out_idx; }}
      }}
      running_total += chunk_tot;
      __builtin_amdgcn_s_barrier();
      if (running_total >= kU) break;
    }}
  }} else {{
    for (int base = 0; base < kP; base += 256) {{
      const int p = base + tid;
      int m = 0;
      if (p < kP) {{
        #pragma unroll
        for (int t = 0; t < kT; ++t) {{
          if (pt[((size_t)b * kT + t) * kP + p]) m |= (1 << t);
        }}
{tail_scalar}
      }}
      const int active = (m != 0) ? 1 : 0;
      const int excl = wave32_excl_scan_int(active, lane);
      if (lane == 31) smem_warp[warp] = excl + active;
      __builtin_amdgcn_s_barrier();

      int warp_off = 0;
      int chunk_tot = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {{
        if (w < warp) warp_off += smem_warp[w];
        chunk_tot += smem_warp[w];
      }}
      if (active) {{
        const int out_idx = running_total + warp_off + excl;
        if (out_idx < kU) {{
          union_pools[(size_t)b * kU + out_idx] = p;
          tok_mask[(size_t)b * kU + out_idx] = m;
        }}
      }}
      running_total += chunk_tot;
      __builtin_amdgcn_s_barrier();
      if (running_total >= kU) break;
    }}
  }}

  for (int i = running_total + tid; i < kU; i += 256) {{
    union_pools[(size_t)b * kU + i] = -1;
    tok_mask[(size_t)b * kU + i] = 0;
  }}
}}
"""
  return fn_name, src


@functools.lru_cache(maxsize=16)
def _hip_rdna3_supported(device: str) -> bool:
  """Return True if `device` targets RDNA3/RDNA4 HIP (real `AMD:*` or `DEV=NULL:HIP:gfx11xx`)."""
  try:
    from tinygrad import Device
    from tinygrad.helpers import Context
    from tinygrad.renderer.cstyle import HIPRenderer

    with Context(ALLOW_DEVICE_USAGE=1):
      d = Device[device]
      if not isinstance(d.renderer, HIPRenderer):
        return False
      t = getattr(d, "target", None)
      if isinstance(t, (tuple, list)) and len(t) >= 1 and int(t[0]) in (11, 12):
        return True
      rt = getattr(d.renderer, "target", None)
      arch = str(getattr(rt, "arch", "") or rt or "").lower()
      return "gfx11" in arch or "gfx12" in arch
  except Exception:
    return False


def _can_hip_compact(device: Any, T: Any) -> bool:
  if os.environ.get("QWEN4_SPARSE_FLASH_DECODE", "1") == "0":
    return False
  if not isinstance(device, str) or not isinstance(T, int) or not (1 <= T <= 8):
    return False
  return _hip_rdna3_supported(device)


def build_union_pools_and_mask(picked: Any, u_max: int, *, tail_start_pos: Any | None = None, kpool: int = 4, tree_mode: bool = False) -> tuple[Any, Any]:
  """Compact (B, 1, T, P) bool `picked` into `(union_pools (B, u_max) int32, tok_mask (B, u_max) int32)`.

  On RDNA3/4 (`AMD:0` / `AMD:1`), runs a single 256-thread O(P) wavefront scan HIP kernel (~3 us,
  zero intermediate O(u_max * P) tensors), optionally folding incomplete tail-pool OR (`tail_start_pos`).
  Inactive slots are padded with `union_pools = -1`, `tok_mask = 0` so the decode kernel breaks early.
  """
  from tinygrad import Device, Tensor, dtypes

  pt = picked.squeeze(1)
  B, T, P = int(pt.shape[0]), int(pt.shape[1]), int(pt.shape[2])

  if _can_hip_compact(pt.device, T):
    if pt.dtype == dtypes.bool:
      pt_u8 = pt if pt.uop.op in (pt.uop.op.__class__.BUFFER, pt.uop.op.__class__.AFTER, pt.uop.op.__class__.RESHAPE) else pt.contiguous()
    else:
      pt_u8 = pt.cast(dtypes.uint8).contiguous()
    if tail_start_pos is not None and kpool == 4 and B == 1:
      sp_uop, pos_off = _split_start_pos(tail_start_pos, P * kpool)
      fn_name, src = build_compact_union_hip_src(B, T, P, u_max, with_tail=True, pos_off=pos_off, tree_mode=tree_mode)
      scalar_uops = [sp_uop]
    else:
      fn_name, src = build_compact_union_hip_src(B, T, P, u_max)
      scalar_uops = None
    out_pools = Tensor.empty(B, u_max, dtype=dtypes.int32, device=pt.device)
    out_masks = Tensor.empty(B, u_max, dtype=dtypes.int32, device=pt.device)
    packed_pools, packed_masks = _launch_hip_custom_kernel(
      fn_name, src,
      global_size=(B, 1, 1),
      local_size=(256, 1, 1),
      out_tensors=[out_pools, out_masks],
      in_tensors=[pt_u8],
      scalar_uops=scalar_uops,
    )
    return packed_pools, packed_masks
  if tail_start_pos is not None:
    q_pos_kv = Tensor(tail_start_pos, device=pt.device).reshape(1, 1, 1) + Tensor.arange(T).reshape(1, T, 1)
    p_cur = q_pos_kv // kpool
    has_tail = ((q_pos_kv + 1) % kpool) != 0
    pt = pt | ((Tensor.arange(P).reshape(1, 1, P) == p_cur) & has_tail)

  union_i = pt.any(axis=1).int()  # (B, P) in {0, 1}

  if P >= 128:
    w = 64
    pad = -P % w
    up = union_i.pad((0, pad)) if pad else union_i
    chunks = up.reshape(B, -1, w)
    csums = chunks.sum(-1).contiguous()
    cprev = (csums.cumsum(-1) - csums).contiguous()
    local = chunks.cumsum(-1).contiguous()
    rank1 = (cprev.unsqueeze(-1) + local).reshape(B, -1)[:, :P]
  else:
    rank1 = union_i.cumsum(-1)
  rank0 = (rank1 - 1).maximum(0)

  bits = pt[:, 0].int()
  for t in range(1, T):
    bits = bits + (pt[:, t].int() * (1 << t))

  active_ok = (union_i > 0) & (rank0 < u_max)
  dst_idx = active_ok.where(rank0, u_max).cast(dtypes.int32).contiguous()
  p_arange_1d = Tensor.arange(1, P + 1, dtype=dtypes.int32)
  if Device.canonicalize(p_arange_1d.device) != Device.canonicalize(pt.device):
    p_arange_1d = p_arange_1d.to(pt.device)
  p_arange = p_arange_1d.reshape(1, P).expand(B, P)
  src_pool = active_ok.where(p_arange, 0).contiguous()
  src_mask = active_ok.where(bits.cast(dtypes.int32), 0).contiguous()

  zeros_buf = Tensor.zeros(B, u_max + 1, dtype=dtypes.int32, device=pt.device)
  packed_pools = (zeros_buf.scatter_reduce(-1, dst_idx, src_pool, reduce="sum")[:, :u_max] - 1).contiguous()
  packed_masks = zeros_buf.scatter_reduce(-1, dst_idx, src_mask, reduce="sum")[:, :u_max].contiguous()
  return packed_pools, packed_masks


def can_sparse_flash_decode(device: Any, H: int, H_KV: int, T: Any, D: int) -> bool:
  """Return True if the RDNA3 direct-indexed flash-decode HIP kernel supports this shape & device."""
  if os.environ.get("QWEN4_SPARSE_FLASH_DECODE", "1") == "0":
    return False
  if not isinstance(device, str) or not isinstance(T, int):
    return False
  if not (1 <= T <= 8):
    return False
  if D % 256 != 0 or D < 256 or D > 512:
    return False
  if H % H_KV != 0 or (H // H_KV) % 8 != 0:
    return False
  return _hip_rdna3_supported(device)


def _launch_hip_custom_kernel(
  fn_name: str,
  src: str,
  global_size: Any,
  local_size: tuple[int, int, int],
  out_tensors: list[Any],
  in_tensors: list[Any],
  scalar_uops: list[Any] | None = None,
) -> list[Any]:
  """Invoke a headerless HIP C++ kernel via TinyGrad's `UOp.custom_kernel` + `ProgramInfo`."""
  from dataclasses import replace as _dc_replace
  from tinygrad import Tensor, UOp, dtypes
  from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo

  buf_uops = [t.uop for t in (*out_tensors, *in_tensors)]
  n_outs = len(out_tensors)
  n_bufs = len(buf_uops)
  s_uops = list(scalar_uops) if scalar_uops else []
  all_uops = (*buf_uops, *s_uops)

  def _fxn(*params: UOp) -> UOp:
    # Buffer args use `p.base`; scalar UOp args (Ops.PARAM with AddrSpace.ALU) MUST have concrete
    # `dtypes.int32` so `ops_amd.py:kernargs` packs an exact 4-byte int32 matching the ELF descriptor!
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


def _split_start_pos(start_pos: Any, N_phys: int, var_name: str = "start_pos") -> tuple[Any, int]:
  """Split `start_pos` into `(bare_bound_var_uop, const_pos_offset)` for exact int32 scalar kernarg."""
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
      return UOp.variable(var_name, 0, max(N_phys, 1)).bind(int(cur.arg)), pos_off
    return cur, pos_off
  return UOp.variable(var_name, 0, max(N_phys, 1)).bind(int(cur)), pos_off


_DENSE_DUMMY_I32_CACHE: dict[tuple[int, str], Any] = {}
_DENSE_DUMMY_U8_CACHE: dict[tuple[int, str], Any] = {}


def run_rdna3_qsa_flash_decode(
  q: Any,
  cache_kv: Any,
  start_pos: Any,
  *,
  union_pools: Any | None = None,
  tok_mask: Any | None = None,
  sink_bias: Any | None = None,
  dense_mode: bool = False,
  split_c: int | None = None,
  gate_qg: Any | None = None,
  tree_meta: Any | None = None,
) -> Any:
  """Execute 2-stage RDNA3 direct-indexed QSA Flash-Decode on `q.device` (`AMD:0` or `AMD:1`)."""
  from tinygrad import Tensor, dtypes

  B, H, T, D = (int(d) for d in q.shape)
  _, _, H_KV, N_phys, _ = (int(d) for d in cache_kv.shape)
  dev = q.device
  q_h = q.half().contiguous() if q.dtype != dtypes.half else q.contiguous()
  kv_h = cache_kv.contiguous()

  if dense_mode:
    U_max = 1
    _zbuf = Tensor.zeros(B, 1, dtype=dtypes.int32, device=dev).contiguous()
    up_t = _zbuf
    tm_t = _zbuf
    est_pools = 513
  else:
    assert union_pools is not None and tok_mask is not None
    U_max = int(union_pools.shape[1])
    up_t = union_pools.cast(dtypes.int32).contiguous()
    tm_t = tok_mask.cast(dtypes.int32).contiguous()
    est_pools = min(U_max, 576)

  C = split_c if split_c is not None else default_split_c(dev, H_KV, B, est_pools)
  has_sink = sink_bias is not None
  sb_t = sink_bias.float().reshape(H).contiguous() if has_sink else None
  sp_uop, pos_off = _split_start_pos(start_pos, N_phys)

  part_o = Tensor.empty(B, H, T, C, D, dtype=dtypes.float32, device=dev)
  part_ml = Tensor.empty(B, H, T, C, 2, dtype=dtypes.float32, device=dev)

  off_tag = f"_O{pos_off}" if pos_off else ""
  tree_mode = tree_meta is not None
  tree_tag = "_tree" if tree_mode else ""
  kv_q8 = (cache_kv.dtype == dtypes.uint8)
  q8_tag = "_q8" if kv_q8 else ""
  part_name = f"rdna3_qsa_fd_part_{'dense' if dense_mode else 'sparse'}_B{B}_H{H}_HKV{H_KV}_T{T}_D{D}_N{N_phys}_U{U_max}_C{C}{off_tag}{tree_tag}{q8_tag}"
  part_src = render_sparse_flash_decode_partial_hip(
    B=B, H=H, H_KV=H_KV, T=T, D=D, N_phys=N_phys, U_max=U_max, C=C,
    dense_mode=dense_mode, pos_offset=pos_off, tree_mode=tree_mode, kv_q8=kv_q8, fn_name=part_name,
  )
  part_ins = [q_h, kv_h, up_t, tm_t]
  if tree_mode:
    tm_meta = tree_meta.cast(dtypes.uint32) if tree_meta.dtype != dtypes.uint32 else tree_meta
    if tm_meta.device != dev: tm_meta = tm_meta.to(dev)
    part_ins.append(tm_meta if tm_meta.uop.op in (tm_meta.uop.op.__class__.BUFFER, tm_meta.uop.op.__class__.AFTER, tm_meta.uop.op.__class__.RESHAPE) else tm_meta.contiguous())
  part_o, part_ml = _launch_hip_custom_kernel(
    part_name, part_src,
    global_size=(C, H_KV, B), local_size=(256, 1, 1),
    out_tensors=[part_o, part_ml],
    in_tensors=part_ins,
    scalar_uops=[sp_uop],
  )

  has_gate = gate_qg is not None
  out = Tensor.empty(B, T, H * D, dtype=dtypes.float32, device=dev) if has_gate else Tensor.empty(B, H, T, D, dtype=dtypes.float32, device=dev)
  comb_name = f"rdna3_qsa_fd_comb_{'sink' if has_sink else 'nosink'}{'_gate' if has_gate else ''}_B{B}_H{H}_T{T}_D{D}_C{C}"
  comb_src = render_sparse_flash_decode_combine_hip(
    B=B, H=H, T=T, D=D, C=C, has_sink=has_sink, has_gate=has_gate, fn_name=comb_name,
  )
  comb_ins = [part_o, part_ml] + ([sb_t] if has_sink else [])
  if has_gate:
    gq = gate_qg.float().contiguous() if gate_qg.dtype != dtypes.float32 else gate_qg
    comb_ins.append(gq)
  out = _launch_hip_custom_kernel(
    comb_name, comb_src,
    global_size=(H, T, B), local_size=(32, 1, 1),
    out_tensors=[out],
    in_tensors=comb_ins,
  )[0]
  return out


def is_rdna3_qsa_sp_prefill_wmma_enabled() -> bool:
  return os.environ.get("RDNA3_QSA_SP_PREFILL_WMMA", "1") != "0"


def rdna3_qsa_sp_prefill_kqt() -> int:
  try:
    v = int(os.environ.get("RDNA3_QSA_SP_PREFILL_KQT", "8"))
  except ValueError:
    v = 8
  return v if v in (2, 8, 16) else 8


def can_sparse_prefill(device: Any, H: int, H_KV: int, D: int, kpool: int = 4) -> bool:
  """Return True if RDNA3 O(top_k) zero-scratch sparse prefill kernel supports this shape & device."""
  if os.environ.get("QWEN4_SPARSE_FLASH_DECODE", "1") == "0":
    return False
  if os.environ.get("QWEN4_SPARSE_PREFILL", "1") == "0":
    return False
  if not isinstance(device, str) or kpool != 4:
    return False
  if D % 256 != 0 or D < 256 or D > 512:
    return False
  if H % H_KV != 0 or (H // H_KV) % 8 != 0:
    return False
  return _hip_rdna3_supported(device)


@functools.lru_cache(maxsize=64)
def render_sparse_prefill_hip(
  *,
  B: int,
  H: int,
  H_KV: int,
  T_max: int,
  D: int,
  N_phys: int,
  P: int,
  has_sink: bool = False,
  kv_q8: bool = False,
  dense_mode: bool = False,
  fn_name: str | None = None,
  include_preamble: bool = True,
) -> str:
  """Generate single-pass RDNA3 O(top_k) sparse/dense QSA prefill HIP C++ kernel (ZERO 3.1 GB Q@K^T scratch!)."""
  assert D % 64 == 0 and H % H_KV == 0
  G = H // H_KV
  assert G % 8 == 0
  heads_per_warp = G // 8
  d_per_lane = D // 32
  scale = 1.0 / math.sqrt(float(D))
  sink_tag = "sink" if has_sink else "nosink"
  q8_tag = "_q8" if kv_q8 else ""
  mode_tag = "dn" if dense_mode else "sp"
  if fn_name is None:
    fn_name = f"rdna3_qsa_{mode_tag}_prefill_{sink_tag}_B{B}_H{H}_HKV{H_KV}_TM{T_max}_D{D}_N{N_phys}_P{P}{q8_tag}"

  pre = _HIP_PREAMBLE if include_preamble else ""
  kv_param = "const unsigned char* __restrict__ cache_kv," if kv_q8 else "const QSA_HALF* __restrict__ cache_kv,"
  if not kv_q8:
    lds_kv_decl = """  QSA_SHARED QSA_HALF s_k[kBatch * 4][kD];
  QSA_SHARED QSA_HALF s_v[kBatch * 4][kD];"""
    kv_ptr_setup = """  const size_t kv_plane_stride = (size_t)kB * kHKV * kN * kD;
  const size_t kv_head_base = ((size_t)b * kHKV + h_kv) * kN * kD;
  const QSA_HALF* k_base_ptr = cache_kv + kv_head_base;
  const QSA_HALF* v_base_ptr = cache_kv + kv_plane_stride + kv_head_base;
  const int load_is_v = warp_id >> 2;
  const int load_j = warp_id & 3;
  const QSA_HALF* load_src_base = load_is_v ? v_base_ptr : k_base_ptr;"""
    batch_load_store = """      uint4 pref[kBatch][kVecs];
      #pragma unroll
      for (int bi = 0; bi < kBatch; ++bi) {
        if (bi < n_b) {
          const int pb = (bi == 0) ? p0 : p1;
          const int k_pos_load = (pb << 2) + load_j;
          if (k_pos_load >= 0 && k_pos_load < q_end_tok) {
            const size_t tok_off = (size_t)k_pos_load * kD + d_base;
            #pragma unroll
            for (int v_i = 0; v_i < kVecs; ++v_i) {
              pref[bi][v_i] = *reinterpret_cast<const uint4*>(load_src_base + tok_off + v_i * 8);
            }
          } else {
            uint4 zv = {0u, 0u, 0u, 0u};
            #pragma unroll
            for (int v_i = 0; v_i < kVecs; ++v_i) pref[bi][v_i] = zv;
          }
        }
      }
      #pragma unroll
      for (int bi = 0; bi < kBatch; ++bi) {
        if (bi < n_b) {
          QSA_HALF* dst_row = load_is_v ? &s_v[bi * 4 + load_j][0] : &s_k[bi * 4 + load_j][0];
          #pragma unroll
          for (int v_i = 0; v_i < kVecs; ++v_i) {
            *reinterpret_cast<uint4*>(dst_row + d_base + v_i * 8) = pref[bi][v_i];
          }
        }
      }"""
    lds_unpack_kv = """          #pragma unroll
          for (int v_i = 0; v_i < kVecs; ++v_i) {
            const uint4 kv_u = *reinterpret_cast<const uint4*>(&s_k[lds_base + j][d_base + v_i * 8]);
            const uint4 vv_u = *reinterpret_cast<const uint4*>(&s_v[lds_base + j][d_base + v_i * 8]);
            QSA_HALF kh[8], vh[8];
            __builtin_memcpy(kh, &kv_u, 16);
            __builtin_memcpy(vh, &vv_u, 16);
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
              k_f[v_i * 8 + mi] = qsa_h2f(kh[mi]);
              v_f[v_i * 8 + mi] = qsa_h2f(vh[mi]);
            }
          }"""
  else:
    n_blks = D // 32
    row_bytes = D + n_blks * 2
    lds_kv_decl = f"""  constexpr int kNBlks = {n_blks};
  constexpr int kRowBytes = {row_bytes};
  QSA_SHARED signed char s_k[kBatch * 4][kD];
  QSA_SHARED signed char s_v[kBatch * 4][kD];
  QSA_SHARED QSA_HALF s_ks[kBatch * 4][kNBlks];
  QSA_SHARED QSA_HALF s_vs[kBatch * 4][kNBlks];"""
    kv_ptr_setup = """  const size_t kv_plane_stride = (size_t)kB * kHKV * kN * kRowBytes;
  const size_t kv_head_base = ((size_t)b * kHKV + h_kv) * kN * kRowBytes;
  const unsigned char* k_base_ptr = cache_kv + kv_head_base;
  const unsigned char* v_base_ptr = cache_kv + kv_plane_stride + kv_head_base;
  const int load_is_v = warp_id >> 2;
  const int load_j = warp_id & 3;
  const unsigned char* load_src_base = load_is_v ? v_base_ptr : k_base_ptr;"""
    batch_load_store = """      uint2 pref[kBatch][kVecs];
      QSA_HALF pref_s[kBatch];
      #pragma unroll
      for (int bi = 0; bi < kBatch; ++bi) {
        if (bi < n_b) {
          const int pb = (bi == 0) ? p0 : p1;
          const int k_pos_load = (pb << 2) + load_j;
          if (k_pos_load >= 0 && k_pos_load < q_end_tok) {
            const unsigned char* row_p = load_src_base + (size_t)k_pos_load * kRowBytes;
            #pragma unroll
            for (int v_i = 0; v_i < kVecs; ++v_i) {
              pref[bi][v_i] = *reinterpret_cast<const uint2*>(row_p + d_base + v_i * 8);
            }
            if (lane_id < kNBlks) {
              pref_s[bi] = *reinterpret_cast<const QSA_HALF*>(row_p + kD + lane_id * 2);
            }
          } else {
            uint2 zv = {0u, 0u};
            #pragma unroll
            for (int v_i = 0; v_i < kVecs; ++v_i) pref[bi][v_i] = zv;
            pref_s[bi] = qsa_f2h_zero();
          }
        }
      }
      #pragma unroll
      for (int bi = 0; bi < kBatch; ++bi) {
        if (bi < n_b) {
          signed char* dst_row = load_is_v ? &s_v[bi * 4 + load_j][0] : &s_k[bi * 4 + load_j][0];
          #pragma unroll
          for (int v_i = 0; v_i < kVecs; ++v_i) {
            *reinterpret_cast<uint2*>(dst_row + d_base + v_i * 8) = pref[bi][v_i];
          }
          if (lane_id < kNBlks) {
            QSA_HALF* dst_s = load_is_v ? &s_vs[bi * 4 + load_j][0] : &s_ks[bi * 4 + load_j][0];
            dst_s[lane_id] = pref_s[bi];
          }
        }
      }"""
    lds_unpack_kv = """          #pragma unroll
          for (int v_i = 0; v_i < kVecs; ++v_i) {
            const int blk = (d_base + v_i * 8) >> 5;
            const float ks = qsa_h2f(s_ks[lds_base + j][blk]);
            const float vs = qsa_h2f(s_vs[lds_base + j][blk]);
            const uint2 kv_u = *reinterpret_cast<const uint2*>(&s_k[lds_base + j][d_base + v_i * 8]);
            const uint2 vv_u = *reinterpret_cast<const uint2*>(&s_v[lds_base + j][d_base + v_i * 8]);
            signed char kq[8], vq[8];
            __builtin_memcpy(kq, &kv_u, 8);
            __builtin_memcpy(vq, &vv_u, 8);
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
              k_f[v_i * 8 + mi] = (float)kq[mi] * ks;
              v_f[v_i * 8 + mi] = (float)vq[mi] * vs;
            }
          }"""
  return f'''{pre}
extern "C" QSA_GLOBAL void QSA_LAUNCH_BOUNDS(256) {fn_name}(
    float* __restrict__ out,
    const QSA_HALF* __restrict__ q_buf,
    {kv_param}
    const unsigned char* __restrict__ picked,
    const float* __restrict__ sink_bias,
    const int start_pos,
    const int t_real
) {{
  constexpr int kB = {B};
  constexpr int kH = {H};
  constexpr int kHKV = {H_KV};
  constexpr int kG = {G};
  constexpr int kTmax = {T_max};
  constexpr int kD = {D};
  constexpr int kN = {N_phys};
  constexpr int kP = {P};
  constexpr int kHPW = {heads_per_warp};
  constexpr int kDPL = {d_per_lane};
  constexpr int kVecs = kDPL / 8;
  constexpr int kHasSink = {1 if has_sink else 0};
  constexpr int kQT = 4;
  constexpr int kBatch = 2;
  constexpr float kScale = {scale:.10f}f;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kNegInf = -1.0e30f;

  const int sp_safe = (start_pos < 0) ? 0 : ((start_pos > kN) ? kN : start_pos);
  const int tr_safe = (t_real < 0) ? 0 : ((t_real > kTmax) ? kTmax : t_real);
  const int t_base = qsa_bid_x() * kQT;
  if (t_base >= tr_safe) return;
  const int t_cnt = ((tr_safe - t_base) < kQT) ? (tr_safe - t_base) : kQT;

  const int tid = qsa_tid();
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int h_kv = qsa_bid_y();
  const int b = qsa_bid_z();
  const int d_base = lane_id * kDPL;

  struct alignas(8) QsaPoolMask {{ int pool; int mask; }};
{lds_kv_decl}
  QSA_SHARED QsaPoolMask s_q_pm[256];
  QSA_SHARED int s_warp[8];

  uint4 q_reg[kHPW][kQT][kVecs];
  float o_acc[kHPW][kQT][kDPL];
  float m_reg[kHPW][kQT];
  float l_reg[kHPW][kQT];

  #pragma unroll
  for (int gl = 0; gl < kHPW; ++gl) {{
    const int h = h_kv * kG + warp_id * kHPW + gl;
    #pragma unroll
    for (int t = 0; t < kQT; ++t) {{
      if (t < t_cnt) {{
        const size_t q_off = ((((size_t)b * kH + h) * kTmax + (t_base + t)) * kD) + d_base;
        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) {{
          q_reg[gl][t][v_i] = *reinterpret_cast<const uint4*>(q_buf + q_off + v_i * 8);
        }}
      }} else {{
        uint4 zv = {{0u, 0u, 0u, 0u}};
        #pragma unroll
        for (int v_i = 0; v_i < kVecs; ++v_i) q_reg[gl][t][v_i] = zv;
      }}
      #pragma unroll
      for (int i = 0; i < kDPL; ++i) o_acc[gl][t][i] = 0.0f;
      m_reg[gl][t] = kNegInf;
      l_reg[gl][t] = 0.0f;
    }}
  }}

{kv_ptr_setup}

  const int q_end_tok_raw = sp_safe + t_base + t_cnt;
  const int q_end_tok = (q_end_tok_raw < kN) ? q_end_tok_raw : kN;
  const int max_pool_raw = (q_end_tok + 3) >> 2;
  const int max_pool = {"max_pool_raw" if dense_mode else "((max_pool_raw < kP) ? max_pool_raw : kP)"};

  for (int base = 0; base < max_pool; base += 256) {{
    const int p = base + tid;
    int m = 0;
    if (p < max_pool) {{
      {"m = (1 << t_cnt) - 1;" if dense_mode else '''#pragma unroll
      for (int t = 0; t < kQT; ++t) {
        if (t < t_cnt) {
          const int q_pos_t = sp_safe + t_base + t;
          const int is_tail = (((q_pos_t + 1) & 3) != 0) && (p == (q_pos_t >> 2));
          if (is_tail || picked[((size_t)b * kTmax + (t_base + t)) * kP + p]) {
            m |= (1 << t);
          }
        }
      }'''}
    }}
    const int active = (m != 0) ? 1 : 0;
    // Wave32 exclusive prefix sum of active via ds_bpermute
    int scan_x = active;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {{
      const int src_lane = (lane_id >= off) ? (lane_id - off) : 0;
      const int y = qsa_shfl_idx32_i32(scan_x, src_lane);
      if (lane_id >= off) scan_x += y;
    }}
    const int excl = scan_x - active;
    if (lane_id == 31) s_warp[warp_id] = scan_x;
    qsa_barrier();

    int warp_off = 0;
    int chunk_tot = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {{
      if (w < warp_id) warp_off += s_warp[w];
      chunk_tot += s_warp[w];
    }}
    if (active) {{
      const int out_idx = warp_off + excl;
      if (out_idx >= 0 && out_idx < 256) {{
        s_q_pm[out_idx] = QsaPoolMask{{p, m}};
      }}
    }}
    qsa_barrier();

    if (chunk_tot == 0) continue;

    // Process active pools in this 256-pool window in kBatch=2 (8-token) LDS batches
    for (int ci = 0; ci < chunk_tot; ci += kBatch) {{
      const int n_b = ((chunk_tot - ci) < kBatch) ? (chunk_tot - ci) : kBatch;
      const QsaPoolMask pm0 = s_q_pm[ci + 0];
      const QsaPoolMask pm1 = (n_b > 1) ? s_q_pm[ci + 1] : QsaPoolMask{{-1, 0}};
      const int p0 = pm0.pool, m0 = pm0.mask;
      const int p1 = pm1.pool, m1 = pm1.mask;

{batch_load_store}
      qsa_barrier();

      #pragma nounroll
      for (int bi = 0; bi < n_b; ++bi) {{
        const int pb = (bi == 0) ? p0 : p1;
        const int mb = (bi == 0) ? m0 : m1;
        const int lds_base = bi * 4;
        #pragma nounroll
        for (int j = 0; j < 4; ++j) {{
          const int k_pos = (pb << 2) + j;
          if (k_pos >= q_end_tok) break;

          float k_f[kDPL];
          float v_f[kDPL];
{lds_unpack_kv}

          #pragma unroll
          for (int t = 0; t < kQT; ++t) {{
            if (((mb >> t) & 1) && (k_pos <= sp_safe + t_base + t)) {{
              #pragma unroll
              for (int gl = 0; gl < kHPW; ++gl) {{
                float dot = 0.0f;
                #pragma unroll
                for (int v_i = 0; v_i < kVecs; ++v_i) {{
                  QSA_HALF qh[8];
                  __builtin_memcpy(qh, &q_reg[gl][t][v_i], 16);
                  #pragma unroll
                  for (int mi = 0; mi < 8; ++mi) {{
                    dot += qsa_h2f(qh[mi]) * k_f[v_i * 8 + mi];
                  }}
                }}
                dot += qsa_shfl_xor32(dot, 16);
                dot += qsa_shfl_xor32(dot, 8);
                dot += qsa_shfl_xor32(dot, 4);
                dot += qsa_shfl_xor32(dot, 2);
                dot += qsa_shfl_xor32(dot, 1);
                dot *= kScale;

                const float m_old = m_reg[gl][t];
                const float m_new = (dot > m_old) ? dot : m_old;
                const float alpha = (l_reg[gl][t] > 0.0f) ? qsa_exp2((m_old - m_new) * kLog2E) : 0.0f;
                const float p_val = qsa_exp2((dot - m_new) * kLog2E);

                #pragma unroll
                for (int i = 0; i < kDPL; ++i) {{
                  o_acc[gl][t][i] = o_acc[gl][t][i] * alpha + p_val * v_f[i];
                }}
                m_reg[gl][t] = m_new;
                l_reg[gl][t] = l_reg[gl][t] * alpha + p_val;
              }}
            }}
          }}
        }}
      }}
      qsa_barrier();
    }}
  }}

  // Fold optional sink_bias ONCE, normalize, and store coalesced 128-bit float4 outputs!
  #pragma unroll
  for (int gl = 0; gl < kHPW; ++gl) {{
    const int h = h_kv * kG + warp_id * kHPW + gl;
    const float sb = kHasSink ? sink_bias[h] : kNegInf;
    #pragma unroll
    for (int t = 0; t < kQT; ++t) {{
      if (t < t_cnt) {{
        float l_tot = l_reg[gl][t];
        if (kHasSink) {{
          const float m_old = m_reg[gl][t];
          const float m_new = (sb > m_old) ? sb : m_old;
          const float alpha = (l_tot > 0.0f) ? qsa_exp2((m_old - m_new) * kLog2E) : 0.0f;
          const float p_sink = qsa_exp2((sb - m_new) * kLog2E);
          #pragma unroll
          for (int i = 0; i < kDPL; ++i) o_acc[gl][t][i] *= alpha;
          l_tot = l_tot * alpha + p_sink;
        }}
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const size_t out_off = ((((size_t)b * kH + h) * kTmax + (t_base + t)) * kD) + d_base;
        #pragma unroll
        for (int q_i = 0; q_i < kDPL / 4; ++q_i) {{
          float f4[4] = {{
            o_acc[gl][t][q_i * 4 + 0] * inv_l,
            o_acc[gl][t][q_i * 4 + 1] * inv_l,
            o_acc[gl][t][q_i * 4 + 2] * inv_l,
            o_acc[gl][t][q_i * 4 + 3] * inv_l,
          }};
          uint4 v_out;
          __builtin_memcpy(&v_out, f4, 16);
          *reinterpret_cast<uint4*>(out + out_off + q_i * 4) = v_out;
        }}
      }}
    }}
  }}
}}
'''



def _is_rdna4_device(device: str | None) -> bool:
  if not isinstance(device, str):
    return False
  try:
    from tinygrad import Device
    tgt = str(Device.target_for(Device.canonicalize(device))).lower()
    return ("gfx12" in tgt) or ("(12," in tgt)
  except Exception:
    try:
      from tinygrad import Device
      tgt = str(Device[Device.canonicalize(device)].renderer.target).lower()
      return ("gfx12" in tgt) or ("(12," in tgt)
    except Exception:
      return "gfx12" in device.lower()


@functools.lru_cache(maxsize=64)
def render_sparse_prefill_wmma_hip(
  *,
  B: int,
  H: int,
  H_KV: int,
  T_max: int,
  D: int,
  N_phys: int,
  P: int,
  has_sink: bool = False,
  kv_q8: bool = False,
  dense_mode: bool = False,
  fn_name: str | None = None,
  rdna4: bool = False,
) -> str:
  """Generate RDNA3/RDNA4 Wave32 FP16 WMMA sparse/dense prefill FlashAttention kernel (V=128, 16/32 occ, 0/0 spills!)."""
  assert H % H_KV == 0
  G = H // H_KV
  assert G == 8 and D == 256, f"WMMA sparse prefill requires G=8, D=256 (got G={G}, D={D})"
  scale = 1.0 / math.sqrt(float(D))
  sink_tag = "sink" if has_sink else "nosink"
  q8_tag = "_q8" if kv_q8 else ""
  mode_tag = "dn" if dense_mode else "sp"
  arch_pfx = "rdna4" if rdna4 else "rdna3"
  if fn_name is None:
    fn_name = f"{arch_pfx}_qsa_{mode_tag}_prefill_wmma_{sink_tag}_B{B}_H{H}_HKV{H_KV}_TM{T_max}_D{D}_N{N_phys}_P{P}{q8_tag}"

  wmma_macro = (
    "#define QSA_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((a), (b), (c))"
    if rdna4
    else "#define QSA_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))"
  )
  frag_t = "half8" if rdna4 else "half16"
  frag_load_t = "half8" if rdna4 else "half16_a16"
  frag_zero = "{0,0,0,0,0,0,0,0}" if rdna4 else "{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}"
  k_sub_off = " + half_w * 8" if rdna4 else ""
  s_red_row = "half_w * 8 + j" if rdna4 else "j * 2 + half_w"

  softmax_blocks = []
  for j in range(8):
    q_row_expr = f"half_w * 8 + {j}" if rdna4 else f"{j * 2} + half_w"
    softmax_blocks.append(f"""      {{
        const int q_row = {q_row_expr};
        const int t_loc = q_row >> 3;
        const bool valid_kv = (t_loc < t_cnt) && (((kv_mask >> t_loc) & 1) != 0) && (kv_pos <= (sp_safe + t_base + t_loc));
        float sv = kNegInf;
        if (valid_kv) {{
          sv = (sh.s_red[0][q_row][lane16] + sh.s_red[1][q_row][lane16]
              + sh.s_red[2][q_row][lane16] + sh.s_red[3][q_row][lane16]
              + sh.s_red[4][q_row][lane16] + sh.s_red[5][q_row][lane16]
              + sh.s_red[6][q_row][lane16] + sh.s_red[7][q_row][lane16]) * kScale;
        }}
        float m_tile = sv, tmp;
        tmp = qsa_shfl_xor16(m_tile, 8); m_tile = (tmp > m_tile) ? tmp : m_tile;
        tmp = qsa_shfl_xor16(m_tile, 4); m_tile = (tmp > m_tile) ? tmp : m_tile;
        tmp = qsa_shfl_xor16(m_tile, 2); m_tile = (tmp > m_tile) ? tmp : m_tile;
        tmp = qsa_shfl_xor16(m_tile, 1); m_tile = (tmp > m_tile) ? tmp : m_tile;
        float p_val = 0.0f;
        if (m_tile > -1.0e29f) {{
          const float m_old = m_reg[{j}];
          const float m_new = (m_tile > m_old) ? m_tile : m_old;
          const float alpha = (l_reg[{j}] > 0.0f) ? qsa_exp2((m_old - m_new) * kLog2E) : 0.0f;
          p_val = valid_kv ? qsa_exp2((sv - m_new) * kLog2E) : 0.0f;
          float l_tile = p_val;
          l_tile += qsa_shfl_xor16(l_tile, 8);
          l_tile += qsa_shfl_xor16(l_tile, 4);
          l_tile += qsa_shfl_xor16(l_tile, 2);
          l_tile += qsa_shfl_xor16(l_tile, 1);
          o_acc0[{j}] *= alpha;
          o_acc1[{j}] *= alpha;
          l_reg[{j}] = l_reg[{j}] * alpha + l_tile;
          m_reg[{j}] = m_new;
        }}
        if (wave == 0) s_p[q_row][lane16] = (QSA_HALF)p_val;
      }}""")
  softmax_s = "\n".join(softmax_blocks)

  epi_blocks = []
  for j in range(8):
    q_row_expr = f"half_w * 8 + {j}" if rdna4 else f"{j * 2} + half_w"
    epi_blocks.append(f"""  {{
    const int q_row = {q_row_expr};
    const int t_loc = q_row >> 3;
    const int g_loc = q_row & 7;
    if (t_loc < t_cnt) {{
      const int h = h_kv * kG + g_loc;
      float l_tot = l_reg[{j}];
      if (kHasSink) {{
        const float sb = sink_bias[h];
        const float m_old = m_reg[{j}];
        const float m_new = (sb > m_old) ? sb : m_old;
        const float alpha = (l_tot > 0.0f) ? qsa_exp2((m_old - m_new) * kLog2E) : 0.0f;
        const float p_sink = qsa_exp2((sb - m_new) * kLog2E);
        o_acc0[{j}] *= alpha;
        o_acc1[{j}] *= alpha;
        l_tot = l_tot * alpha + p_sink;
      }}
      const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      const size_t out_base = ((((size_t)b * kH + h) * kTmax + (t_base + t_loc)) * kD) + wave * 32;
      out[out_base + 0  + lane16] = o_acc0[{j}] * inv_l;
      out[out_base + 16 + lane16] = o_acc1[{j}] * inv_l;
    }}
  }}""")
  epi_s = "\n".join(epi_blocks)

  kv_param = "const unsigned char* __restrict__ cache_kv," if kv_q8 else "const QSA_HALF* __restrict__ cache_kv,"
  if not kv_q8:
    kv_ptrs = """  const size_t kv_plane_stride = (size_t)kB * kHKV * kN * kD;
  const size_t kv_head_base = ((size_t)b * kHKV + h_kv) * kN * kD;
  const QSA_HALF* k_base_ptr = cache_kv + kv_head_base;
  const QSA_HALF* v_base_ptr = cache_kv + kv_plane_stride + kv_head_base;"""
    k_load_body = """        if (k_pos >= 0 && k_pos < q_end_tok) {
          kv = *reinterpret_cast<const half8*>(k_base_ptr + (size_t)k_pos * kD + kc);
        }"""
    v_load_body = """        if (v_pos >= 0 && v_pos < q_end_tok) {
          vv = *reinterpret_cast<const half8*>(v_base_ptr + (size_t)v_pos * kD + vc);
        }"""
  else:
    row_bytes = D + (D // 32) * 2
    kv_ptrs = f"""  constexpr int kRowBytes = {row_bytes};
  const size_t kv_plane_stride = (size_t)kB * kHKV * kN * kRowBytes;
  const size_t kv_head_base = ((size_t)b * kHKV + h_kv) * kN * kRowBytes;
  const unsigned char* k_base_ptr = cache_kv + kv_head_base;
  const unsigned char* v_base_ptr = cache_kv + kv_plane_stride + kv_head_base;"""
    k_load_body = """        if (k_pos >= 0 && k_pos < q_end_tok) {
          const unsigned char* k_row = k_base_ptr + (size_t)k_pos * kRowBytes;
          const uint2 kq_u = *reinterpret_cast<const uint2*>(k_row + kc);
          const float ks = (float)(*reinterpret_cast<const QSA_HALF*>(k_row + kD + (kc >> 5) * 2));
          signed char kq[8];
          __builtin_memcpy(kq, &kq_u, 8);
          #pragma unroll
          for (int e = 0; e < 8; ++e) kv[e] = (QSA_HALF)((float)kq[e] * ks);
        }"""
    v_load_body = """        if (v_pos >= 0 && v_pos < q_end_tok) {
          const unsigned char* v_row = v_base_ptr + (size_t)v_pos * kRowBytes;
          const uint2 vq_u = *reinterpret_cast<const uint2*>(v_row + vc);
          const float vs = (float)(*reinterpret_cast<const QSA_HALF*>(v_row + kD + (vc >> 5) * 2));
          signed char vq[8];
          __builtin_memcpy(vq, &vq_u, 8);
          #pragma unroll
          for (int e = 0; e < 8; ++e) vv[e] = (QSA_HALF)((float)vq[e] * vs);
        }"""

  return f"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
typedef unsigned long size_t;
typedef unsigned int uint2 __attribute__((ext_vector_type(2)));
#define QSA_HALF _Float16
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef _Float16 half16_a16 __attribute__((ext_vector_type(16), aligned(16)));
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
#define QSA_GLOBAL __attribute__((global))
#define QSA_DEVICE __attribute__((device))
#define QSA_LAUNCH_BOUNDS(n) __attribute__((amdgpu_flat_work_group_size(1, n)))
#define QSA_SHARED __attribute__((shared, aligned(16)))
{wmma_macro}
static inline QSA_DEVICE int qsa_tid() {{ return (int)__ockl_get_local_id(0); }}
static inline QSA_DEVICE int qsa_bid_x() {{ return (int)__ockl_get_group_id(0); }}
static inline QSA_DEVICE int qsa_bid_y() {{ return (int)__ockl_get_group_id(1); }}
static inline QSA_DEVICE int qsa_bid_z() {{ return (int)__ockl_get_group_id(2); }}
static inline QSA_DEVICE void qsa_barrier() {{
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}}
static inline QSA_DEVICE float qsa_exp2(float x) {{
  float y;
  asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
  return y;
}}
static inline QSA_DEVICE float qsa_shfl_xor16(float v, int mask) {{
  int lane = (int)__ockl_get_local_id(0) & 31;
  int src = (lane ^ mask) << 2;
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, v)));
}}
static inline QSA_DEVICE int qsa_shfl_idx32_i32(int v, int src_lane) {{
  return __builtin_amdgcn_ds_bpermute(src_lane << 2, v);
}}

extern "C" QSA_GLOBAL void QSA_LAUNCH_BOUNDS(256) {fn_name}(
    float* __restrict__ out,
    const QSA_HALF* __restrict__ q_buf,
    {kv_param}
    const unsigned char* __restrict__ picked,
    const float* __restrict__ sink_bias,
    const int start_pos,
    const int t_real
) {{
  constexpr int kB = {B};
  constexpr int kH = {H};
  constexpr int kHKV = {H_KV};
  constexpr int kG = {G};
  constexpr int kTmax = {T_max};
  constexpr int kD = {D};
  constexpr int kN = {N_phys};
  constexpr int kP = {P};
  constexpr int kHasSink = {1 if has_sink else 0};
  constexpr int kQT = 2;
  constexpr int kBatch = 4;
  constexpr float kScale = {scale:.10f}f;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kNegInf = -1.0e30f;

  const int sp_safe = (start_pos < 0) ? 0 : ((start_pos > kN) ? kN : start_pos);
  const int tr_safe = (t_real < 0) ? 0 : ((t_real > kTmax) ? kTmax : t_real);
  const int t_base = qsa_bid_x() * kQT;
  if (t_base >= tr_safe) return;
  const int t_cnt = ((tr_safe - t_base) < kQT) ? (tr_safe - t_base) : kQT;

  const int tid    = qsa_tid();
  const int wave   = tid >> 5;
  const int lane   = tid & 31;
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int h_kv   = qsa_bid_y();
  const int b      = qsa_bid_z();

  struct alignas(8) QsaPoolMask {{ int pool; int mask; }};
  union SharedKV {{
    QSA_HALF s_k[16][264];
    float    s_red[8][16][17];
    QSA_HALF s_vt[256][24];
  }};
  QSA_SHARED SharedKV sh;
  QSA_SHARED QSA_HALF s_p[16][24];
  QSA_SHARED QsaPoolMask s_q_pm[256];
  QSA_SHARED int s_warp[8];

  {frag_t} q_reg0 = {frag_zero};
  {frag_t} q_reg1 = {frag_zero};
  {{
    const int t_loc = lane16 >> 3;
    const int g_loc = lane16 & 7;
    const int h_q   = h_kv * kG + g_loc;
    if (t_loc < t_cnt) {{
      const size_t q_off = ((((size_t)b * kH + h_q) * kTmax + (t_base + t_loc)) * kD) + wave * 32;
      q_reg0 = *reinterpret_cast<const {frag_load_t}*>(q_buf + q_off + 0{k_sub_off});
      q_reg1 = *reinterpret_cast<const {frag_load_t}*>(q_buf + q_off + 16{k_sub_off});
    }}
  }}

  float8 o_acc0 = {{0,0,0,0,0,0,0,0}};
  float8 o_acc1 = {{0,0,0,0,0,0,0,0}};
  float m_reg[8], l_reg[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {{ m_reg[j] = kNegInf; l_reg[j] = 0.0f; }}

{kv_ptrs}

  const int q_end_tok_raw = sp_safe + t_base + t_cnt;
  const int q_end_tok = (q_end_tok_raw < kN) ? q_end_tok_raw : kN;
  const int max_pool_raw = (q_end_tok + 3) >> 2;
  const int max_pool = {"max_pool_raw" if dense_mode else "((max_pool_raw < kP) ? max_pool_raw : kP)"};

  for (int base = 0; base < max_pool; base += 256) {{
    const int p = base + tid;
    int m = 0;
    if (p < max_pool) {{
      {"m = (1 << t_cnt) - 1;" if dense_mode else '''#pragma unroll
      for (int t = 0; t < kQT; ++t) {
        if (t < t_cnt) {
          const int q_pos_t = sp_safe + t_base + t;
          const int is_tail = (((q_pos_t + 1) & 3) != 0) && (p == (q_pos_t >> 2));
          if (is_tail || picked[((size_t)b * kTmax + (t_base + t)) * kP + p]) {
            m |= (1 << t);
          }
        }
      }'''}
    }}
    const int active = (m != 0) ? 1 : 0;
    int scan_x = active;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {{
      const int src_lane = (lane >= off) ? (lane - off) : 0;
      const int y = qsa_shfl_idx32_i32(scan_x, src_lane);
      if (lane >= off) scan_x += y;
    }}
    const int excl = scan_x - active;
    if (lane == 31) s_warp[wave] = scan_x;
    qsa_barrier();

    int warp_off = 0, chunk_tot = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {{
      if (w < wave) warp_off += s_warp[w];
      chunk_tot += s_warp[w];
    }}
    if (active) {{
      const int out_idx = warp_off + excl;
      if (out_idx >= 0 && out_idx < 256) s_q_pm[out_idx] = QsaPoolMask{{p, m}};
    }}
    qsa_barrier();

    if (chunk_tot == 0) continue;

    #pragma nounroll
    for (int ci = 0; ci < chunk_tot; ci += kBatch) {{
      const int n_b = ((chunk_tot - ci) < kBatch) ? (chunk_tot - ci) : kBatch;
      int p0 = (0 < n_b) ? s_q_pm[ci + 0].pool : -1;
      int m0 = (0 < n_b) ? s_q_pm[ci + 0].mask : 0;
      int p1 = (1 < n_b) ? s_q_pm[ci + 1].pool : -1;
      int m1 = (1 < n_b) ? s_q_pm[ci + 1].mask : 0;
      int p2 = (2 < n_b) ? s_q_pm[ci + 2].pool : -1;
      int m2 = (2 < n_b) ? s_q_pm[ci + 2].mask : 0;
      int p3 = (3 < n_b) ? s_q_pm[ci + 3].pool : -1;
      int m3 = (3 < n_b) ? s_q_pm[ci + 3].mask : 0;

      #pragma unroll
      for (int it = 0; it < 2; ++it) {{
        const int idx8 = tid + it * 256;
        const int kr = idx8 >> 5;
        const int kc = (idx8 & 31) * 8;
        const int grp = kr >> 2;
        const int pb = (grp == 0) ? p0 : ((grp == 1) ? p1 : ((grp == 2) ? p2 : p3));
        const int k_pos = (pb >= 0) ? ((pb << 2) + (kr & 3)) : -1;
        half8 kv = {{0,0,0,0,0,0,0,0}};
{k_load_body}
        *reinterpret_cast<half8*>(&sh.s_k[kr][kc]) = kv;
      }}
      qsa_barrier();

      float8 s_part = {{0,0,0,0,0,0,0,0}};
      {frag_t} k_frag0 = *reinterpret_cast<const {frag_load_t}*>(&sh.s_k[lane16][wave * 32 + 0{k_sub_off}]);
      {frag_t} k_frag1 = *reinterpret_cast<const {frag_load_t}*>(&sh.s_k[lane16][wave * 32 + 16{k_sub_off}]);
      s_part = QSA_WMMA(q_reg0, k_frag0, s_part);
      s_part = QSA_WMMA(q_reg1, k_frag1, s_part);
      qsa_barrier();

      #pragma unroll
      for (int j = 0; j < 8; ++j) sh.s_red[wave][{s_red_row}][lane16] = s_part[j];
      qsa_barrier();

      const int lgrp    = lane16 >> 2;
      const int kv_pb   = (lgrp == 0) ? p0 : ((lgrp == 1) ? p1 : ((lgrp == 2) ? p2 : p3));
      const int kv_mask = (lgrp == 0) ? m0 : ((lgrp == 1) ? m1 : ((lgrp == 2) ? m2 : m3));
      const int kv_pos  = (kv_pb >= 0) ? ((kv_pb << 2) + (lane16 & 3)) : 0x3FFFFFFF;
{softmax_s}
      qsa_barrier();

      #pragma unroll
      for (int it = 0; it < 2; ++it) {{
        const int idx8 = tid + it * 256;
        const int vr = idx8 >> 5;
        const int vc = (idx8 & 31) * 8;
        const int grp = vr >> 2;
        const int pb = (grp == 0) ? p0 : ((grp == 1) ? p1 : ((grp == 2) ? p2 : p3));
        const int v_pos = (pb >= 0) ? ((pb << 2) + (vr & 3)) : -1;
        half8 vv = {{0,0,0,0,0,0,0,0}};
{v_load_body}
        #pragma unroll
        for (int e = 0; e < 8; ++e) sh.s_vt[vc + e][vr] = vv[e];
      }}
      qsa_barrier();

      {frag_t} p_frag  = *reinterpret_cast<const {frag_load_t}*>(&s_p[lane16][0{k_sub_off}]);
      {frag_t} vt0     = *reinterpret_cast<const {frag_load_t}*>(&sh.s_vt[wave * 32 + 0  + lane16][0{k_sub_off}]);
      {frag_t} vt1     = *reinterpret_cast<const {frag_load_t}*>(&sh.s_vt[wave * 32 + 16 + lane16][0{k_sub_off}]);
      o_acc0 = QSA_WMMA(p_frag, vt0, o_acc0);
      o_acc1 = QSA_WMMA(p_frag, vt1, o_acc1);
      qsa_barrier();
    }}
  }}

{epi_s}
}}
"""


@functools.lru_cache(maxsize=64)
def render_sparse_prefill_wmma_kqt_hip(
  *,
  B: int,
  H: int,
  H_KV: int,
  T_max: int,
  D: int,
  N_phys: int,
  P: int,
  kqt: int = 8,
  has_sink: bool = False,
  kv_q8: bool = False,
  dense_mode: bool = False,
  fn_name: str | None = None,
  rdna4: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """RDNA3/RDNA4 Wave32 FP16 WMMA Sparse/Dense Prefill Attention with kQT=8 (256 thr) or kQT=16 (512 thr)."""
  assert kqt in (8, 16)
  G = H // H_KV
  assert G == 8 and D == 256
  n_qw = kqt // 2        # 4 for kQT=8, 8 for kQT=16
  n_waves = n_qw * 2     # 8 waves (256 thr) or 16 waves (512 thr)
  nth = n_waves * 32     # 256 or 512
  win_p = nth            # scan 256 or 512 pools per window (1 thread/pool!)
  kv_iters = 512 // nth  # 2 half8 loads/thr for 256 thr, 1 half8 load/thr for 512 thr!
  scale = 1.0 / math.sqrt(float(D))
  sink_tag = "sink" if has_sink else "nosink"
  q8_tag = "_q8" if kv_q8 else ""
  mode_tag = "dn" if dense_mode else "sp"
  arch_pfx = "rdna4" if rdna4 else "rdna3"
  if fn_name is None:
    fn_name = f"{arch_pfx}_qsa_{mode_tag}_prefill_wmma_kqt{kqt}_{sink_tag}_B{B}_H{H}_HKV{H_KV}_TM{T_max}_D{D}_N{N_phys}_P{P}{q8_tag}"

  wmma_macro = (
    "#define QSA_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((a), (b), (c))"
    if rdna4
    else "#define QSA_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))"
  )
  frag_t = "half8" if rdna4 else "half16"
  frag_load_t = "half8" if rdna4 else "half16_a16"
  frag_zero = "{0,0,0,0,0,0,0,0}" if rdna4 else "{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}"
  k_sub_off = " + half_w * 8" if rdna4 else ""
  s_red_row = "half_w * 8 + j" if rdna4 else "j * 2 + half_w"

  # Explicit unrolled softmax for j = 0..7 so o_acc0..o_acc7 use CONSTANT indices (0 scratch spill!)
  softmax_blocks = []
  for j in range(8):
    q_row_expr = f"half_w * 8 + {j}" if rdna4 else f"{j * 2} + half_w"
    softmax_blocks.append(f"""        {{
          const int q_row = {q_row_expr};
          const int t_loc = q_row >> 3;
          const int t_in_wg = qw * 2 + t_loc;
          const bool valid_kv = (t_in_wg < t_cnt) && (((kv_mask >> t_in_wg) & 1) != 0) && (kv_pos <= (sp_safe + t_base + t_in_wg));
          float sv = kNegInf;
          if (valid_kv) {{
            sv = (S_RED(qw, 0, q_row, lane16) + S_RED(qw, 1, q_row, lane16)) * kScale;
          }}
          float m_tile = sv, tmp;
          tmp = qsa_shfl_xor16(m_tile, 8); m_tile = (tmp > m_tile) ? tmp : m_tile;
          tmp = qsa_shfl_xor16(m_tile, 4); m_tile = (tmp > m_tile) ? tmp : m_tile;
          tmp = qsa_shfl_xor16(m_tile, 2); m_tile = (tmp > m_tile) ? tmp : m_tile;
          tmp = qsa_shfl_xor16(m_tile, 1); m_tile = (tmp > m_tile) ? tmp : m_tile;
          float p_val = 0.0f;
          if (m_tile > -1.0e29f) {{
            const float m_old = s_m[qw][dw][q_row];
            const float l_old = s_l[qw][dw][q_row];
            const float m_new = (m_tile > m_old) ? m_tile : m_old;
            const float alpha = (l_old > 0.0f) ? qsa_exp2((m_old - m_new) * kLog2E) : 0.0f;
            p_val = valid_kv ? qsa_exp2((sv - m_new) * kLog2E) : 0.0f;
            float l_tile = p_val;
            l_tile += qsa_shfl_xor16(l_tile, 8);
            l_tile += qsa_shfl_xor16(l_tile, 4);
            l_tile += qsa_shfl_xor16(l_tile, 2);
            l_tile += qsa_shfl_xor16(l_tile, 1);
            o_acc0[{j}] *= alpha; o_acc1[{j}] *= alpha; o_acc2[{j}] *= alpha; o_acc3[{j}] *= alpha;
            o_acc4[{j}] *= alpha; o_acc5[{j}] *= alpha; o_acc6[{j}] *= alpha; o_acc7[{j}] *= alpha;
            if (lane16 == 0) {{
              s_l[qw][dw][q_row] = l_old * alpha + l_tile;
              s_m[qw][dw][q_row] = m_new;
            }}
          }}
          if (dw == 0) s_p[qw][q_row][lane16] = (QSA_HALF)p_val;
          QSA_SCHED();
        }}""")
  softmax_s = "\n".join(softmax_blocks)

  epi_blocks = []
  for j in range(8):
    q_row_expr = f"half_w * 8 + {j}" if rdna4 else f"{j * 2} + half_w"
    epi_blocks.append(f"""  {{
    const int q_row = {q_row_expr};
    const int t_loc = q_row >> 3;
    const int g_loc = q_row & 7;
    const int t_in_wg = qw * 2 + t_loc;
    if (t_in_wg < t_cnt) {{
      const int h = h_kv * kG + g_loc;
      float l_tot = s_l[qw][dw][q_row];
      if (kHasSink) {{
        const float sb = sink_bias[h];
        const float m_old = s_m[qw][dw][q_row];
        const float m_new = (sb > m_old) ? sb : m_old;
        const float alpha = (l_tot > 0.0f) ? qsa_exp2((m_old - m_new) * kLog2E) : 0.0f;
        const float p_sink = qsa_exp2((sb - m_new) * kLog2E);
        o_acc0[{j}] *= alpha; o_acc1[{j}] *= alpha; o_acc2[{j}] *= alpha; o_acc3[{j}] *= alpha;
        o_acc4[{j}] *= alpha; o_acc5[{j}] *= alpha; o_acc6[{j}] *= alpha; o_acc7[{j}] *= alpha;
        l_tot = l_tot * alpha + p_sink;
      }}
      const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      const size_t out_base = ((((size_t)b * kH + h) * kTmax + (t_base + t_in_wg)) * kD) + dw * 128;
      out[out_base +   0 + lane16] = o_acc0[{j}] * inv_l;
      out[out_base +  16 + lane16] = o_acc1[{j}] * inv_l;
      out[out_base +  32 + lane16] = o_acc2[{j}] * inv_l;
      out[out_base +  48 + lane16] = o_acc3[{j}] * inv_l;
      out[out_base +  64 + lane16] = o_acc4[{j}] * inv_l;
      out[out_base +  80 + lane16] = o_acc5[{j}] * inv_l;
      out[out_base +  96 + lane16] = o_acc6[{j}] * inv_l;
      out[out_base + 112 + lane16] = o_acc7[{j}] * inv_l;
    }}
  }}""")
  epi_s = "\n".join(epi_blocks)

  # LDS layout:
  # - kQT=16 (512 thr, 1 WG/CU = 16/32 occ, 64 KiB budget): keep s_k, s_vt, s_red ALL SEPARATE -> load K & V in parallel, only 2 barriers/batch!
  # - kQT=8  (256 thr, 2 WGs/CU = 16/32 occ, 32 KiB budget): union s_k & s_red (8,704 B) + separate s_vt (12,288 B) -> 26,144 B <= 32 KiB, K & V STILL loaded in parallel!
  if kqt == 16:
    lds_decl = f"""  QSA_SHARED QSA_HALF s_k[16][264];
  QSA_SHARED QSA_HALF s_vt[256][24];
  QSA_SHARED float    s_red[{n_qw}][2][16][17];
  #define S_K(r, c) s_k[(r)][(c)]
  #define S_RED(q, d, r, c) s_red[(q)][(d)][(r)][(c)]"""
    bar_after_qk = ""
    bar_after_pv = "      qsa_barrier();"  # sync before next batch overwrites s_k / s_vt / s_red
  else:
    lds_decl = f"""  union SharedKR {{
    QSA_HALF s_k[16][264];
    float    s_red[{n_qw}][2][16][17];
  }};
  QSA_SHARED SharedKR sh_kr;
  QSA_SHARED QSA_HALF s_vt[256][24];
  #define S_K(r, c) sh_kr.s_k[(r)][(c)]
  #define S_RED(q, d, r, c) sh_kr.s_red[(q)][(d)][(r)][(c)]"""
    bar_after_qk = "      qsa_barrier();"  # done reading s_k -> reuse union for s_red
    bar_after_pv = "      qsa_barrier();"

  # Notice in Stage 1c, dw==0 writes s_p[qw] and dw==1 reads s_p[qw] in Stage 2b, so we need a barrier between Stage 1c and Stage 2b!
  # Total barriers per 16-KV batch:
  #   kQT=16: (1) after K+V load, (2) after s_red write, (3) after s_p write -> 3 barriers (and 0 barrier after Q@K^T, 0 separate V load barrier!)
  #   Wait: we also need a barrier before next batch overwrites s_k/s_vt/s_red -> that's right after P@V (4 for kQT=16, 5 for kQT=8).
  #   Wait: if we put K+V load at top of loop, barrier (1) after K+V load, barrier (2) after s_red write, barrier (3) after s_p write, barrier (4) after P@V!
  #   AND for kQT=16, we can merge barrier (1) with (4)? No, K+V load writes s_k/s_vt while prev P@V reads s_vt — so 4 barriers (vs 5 for kQT=8).
  #   AND because kQT=16 does 8x more Q-work per batch, barrier overhead per Q-row is 10x smaller!

  kv_param = "const unsigned char* __restrict__ cache_kv," if kv_q8 else "const QSA_HALF* __restrict__ cache_kv,"
  if not kv_q8:
    kv_ptrs = """  const size_t kv_plane_stride = (size_t)kB * kHKV * kN * kD;
  const size_t kv_head_base = ((size_t)b * kHKV + h_kv) * kN * kD;
  const QSA_HALF* k_base_ptr = cache_kv + kv_head_base;
  const QSA_HALF* v_base_ptr = cache_kv + kv_plane_stride + kv_head_base;"""
    kv_load_body = """        if (kv_pos_ld >= 0 && kv_pos_ld < q_end_tok) {
          const size_t off = (size_t)kv_pos_ld * kD + kc;
          kv = *reinterpret_cast<const half8*>(k_base_ptr + off);
          vv = *reinterpret_cast<const half8*>(v_base_ptr + off);
        }"""
  else:
    row_bytes = D + (D // 32) * 2
    kv_ptrs = f"""  constexpr int kRowBytes = {row_bytes};
  const size_t kv_plane_stride = (size_t)kB * kHKV * kN * kRowBytes;
  const size_t kv_head_base = ((size_t)b * kHKV + h_kv) * kN * kRowBytes;
  const unsigned char* k_base_ptr = cache_kv + kv_head_base;
  const unsigned char* v_base_ptr = cache_kv + kv_plane_stride + kv_head_base;"""
    kv_load_body = """        if (kv_pos_ld >= 0 && kv_pos_ld < q_end_tok) {
          const unsigned char* k_row = k_base_ptr + (size_t)kv_pos_ld * kRowBytes;
          const unsigned char* v_row = v_base_ptr + (size_t)kv_pos_ld * kRowBytes;
          const int blk = kc >> 5;
          const uint2 kq_u = *reinterpret_cast<const uint2*>(k_row + kc);
          const uint2 vq_u = *reinterpret_cast<const uint2*>(v_row + kc);
          const float ks = (float)(*reinterpret_cast<const QSA_HALF*>(k_row + kD + blk * 2));
          const float vs = (float)(*reinterpret_cast<const QSA_HALF*>(v_row + kD + blk * 2));
          signed char kq[8], vq[8];
          __builtin_memcpy(kq, &kq_u, 8);
          __builtin_memcpy(vq, &vq_u, 8);
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            kv[e] = (QSA_HALF)((float)kq[e] * ks);
            vv[e] = (QSA_HALF)((float)vq[e] * vs);
          }
        }"""

  src = f"""
#ifndef __CPU_WMMA_SIM__
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
typedef unsigned long size_t;
typedef unsigned int uint2 __attribute__((ext_vector_type(2)));
#define QSA_HALF _Float16
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef _Float16 half16_a16 __attribute__((ext_vector_type(16), aligned(16)));
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
#define QSA_GLOBAL __attribute__((global))
#define QSA_DEVICE __attribute__((device))
#define QSA_LAUNCH_BOUNDS(n) __attribute__((amdgpu_flat_work_group_size(1, n)))
#define QSA_WPE8 __attribute__((amdgpu_waves_per_eu(8, 8)))
#define QSA_SHARED __attribute__((shared, aligned(16)))
{wmma_macro}
#define QSA_SCHED() __builtin_amdgcn_sched_barrier(0)
#define QSA_UNIFORM(x) __builtin_amdgcn_readfirstlane(x)
static inline QSA_DEVICE int qsa_tid() {{ return (int)__ockl_get_local_id(0); }}
static inline QSA_DEVICE int qsa_bid_x() {{ return (int)__ockl_get_group_id(0); }}
static inline QSA_DEVICE int qsa_bid_y() {{ return (int)__ockl_get_group_id(1); }}
static inline QSA_DEVICE int qsa_bid_z() {{ return (int)__ockl_get_group_id(2); }}
static inline QSA_DEVICE void qsa_barrier() {{
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}}
static inline QSA_DEVICE float qsa_exp2(float x) {{
  float y;
  asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
  return y;
}}
static inline QSA_DEVICE float qsa_shfl_xor16(float v, int mask) {{
  int lane = (int)__ockl_get_local_id(0) & 31;
  int src = (lane ^ mask) << 2;
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, v)));
}}
static inline QSA_DEVICE int qsa_shfl_idx32_i32(int v, int src_lane) {{
  return __builtin_amdgcn_ds_bpermute(src_lane << 2, v);
}}
#endif

extern "C" QSA_GLOBAL void QSA_LAUNCH_BOUNDS({nth}) QSA_WPE8 {fn_name}(
    float* __restrict__ out,
    const QSA_HALF* __restrict__ q_buf,
    {kv_param}
    const unsigned char* __restrict__ picked,
    const float* __restrict__ sink_bias,
    const int start_pos,
    const int t_real
) {{
  constexpr int kB = {B};
  constexpr int kH = {H};
  constexpr int kHKV = {H_KV};
  constexpr int kG = {G};
  constexpr int kTmax = {T_max};
  constexpr int kD = {D};
  constexpr int kN = {N_phys};
  constexpr int kP = {P};
  constexpr int kHasSink = {1 if has_sink else 0};
  constexpr int kQT = {kqt};
  constexpr int kBatch = 4;
  constexpr float kScale = {scale:.10f}f;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kNegInf = -1.0e30f;

  const int sp_safe = (start_pos < 0) ? 0 : ((start_pos > kN) ? kN : start_pos);
  const int tr_safe = (t_real < 0) ? 0 : ((t_real > kTmax) ? kTmax : t_real);
  const int t_base = qsa_bid_x() * kQT;
  if (t_base >= tr_safe) return;
  const int t_cnt = ((tr_safe - t_base) < kQT) ? (tr_safe - t_base) : kQT;

  const int tid    = qsa_tid();
  const int wave   = QSA_UNIFORM(tid >> 5);
  const int qw     = wave >> 1;  // 0..n_qw-1 (query pair within WG!)
  const int dw     = wave & 1;   // 0 or 1 (128-dim half!)
  const int lane   = tid & 31;
  const int lane16 = lane & 15;
  const int half_w = lane >> 4;
  const int h_kv   = qsa_bid_y();
  const int b      = qsa_bid_z();

  struct alignas(8) QsaPoolMask {{ int pool; int mask; }};
{lds_decl}
  QSA_SHARED QSA_HALF s_p[{n_qw}][16][24];
  QSA_SHARED QsaPoolMask s_q_pm[{win_p}];
  QSA_SHARED int s_warp[{n_waves}];
  QSA_SHARED float s_m[{n_qw}][2][16];
  QSA_SHARED float s_l[{n_qw}][2][16];

  // Precompute L0/L1-streamed Q pointer for this lane's row (lane16 -> (t_loc, g_loc))!
  const int q_t_in_wg = qw * 2 + (lane16 >> 3);
  const int q_g_loc   = lane16 & 7;
  const bool q_row_ok = (q_t_in_wg < t_cnt);
  const QSA_HALF* q_row_ptr = q_buf
      + ((((size_t)b * kH + (h_kv * kG + q_g_loc)) * kTmax + (q_row_ok ? (t_base + q_t_in_wg) : 0)) * kD)
      + dw * 128;

  // Persistent FP32 O_acc (8 x float8 = 64 VGPRs) + m_reg[8], l_reg[8] (16 VGPRs)!
  float8 o_acc0 = {{0,0,0,0,0,0,0,0}}, o_acc1 = {{0,0,0,0,0,0,0,0}};
  float8 o_acc2 = {{0,0,0,0,0,0,0,0}}, o_acc3 = {{0,0,0,0,0,0,0,0}};
  float8 o_acc4 = {{0,0,0,0,0,0,0,0}}, o_acc5 = {{0,0,0,0,0,0,0,0}};
  float8 o_acc6 = {{0,0,0,0,0,0,0,0}}, o_acc7 = {{0,0,0,0,0,0,0,0}};
  if (tid < {n_waves * 16}) {{
    s_m[tid >> 5][(tid >> 4) & 1][tid & 15] = kNegInf;
    s_l[tid >> 5][(tid >> 4) & 1][tid & 15] = 0.0f;
  }}
  qsa_barrier();

{kv_ptrs}

  const int q_end_tok_raw = sp_safe + t_base + t_cnt;
  const int q_end_tok = (q_end_tok_raw < kN) ? q_end_tok_raw : kN;
  const int max_pool_raw = (q_end_tok + 3) >> 2;
  const int max_pool = {"max_pool_raw" if dense_mode else "((max_pool_raw < kP) ? max_pool_raw : kP)"};
  const int qw_mask_bits = 3 << (qw * 2);

  for (int base = 0; base < max_pool; base += {win_p}) {{
    const int p = base + tid;
    int m = 0;
    if (p < max_pool) {{
      {"m = (1 << t_cnt) - 1;" if dense_mode else '''for (int t = 0; t < t_cnt; ++t) {
        const int q_pos_t = sp_safe + t_base + t;
        const int is_tail = (((q_pos_t + 1) & 3) != 0) && (p == (q_pos_t >> 2));
        if (is_tail || picked[((size_t)b * kTmax + (t_base + t)) * kP + p]) {
          m |= (1 << t);
        }
      }'''}
    }}
    const int active = (m != 0) ? 1 : 0;
    int scan_x = active;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {{
      const int src_lane = (lane >= off) ? (lane - off) : 0;
      const int y = qsa_shfl_idx32_i32(scan_x, src_lane);
      if (lane >= off) scan_x += y;
    }}
    const int excl = scan_x - active;
    if (lane == 31) s_warp[wave] = scan_x;
    qsa_barrier();

    int warp_off = 0, chunk_tot = 0;
    #pragma unroll
    for (int w = 0; w < {n_waves}; ++w) {{
      if (w < wave) warp_off += s_warp[w];
      chunk_tot += s_warp[w];
    }}
    if (active) {{
      const int out_idx = warp_off + excl;
      if (out_idx >= 0 && out_idx < {win_p}) s_q_pm[out_idx] = QsaPoolMask{{p, m}};
    }}
    qsa_barrier();

    if (chunk_tot == 0) continue;

    #pragma nounroll
    for (int ci = 0; ci < chunk_tot; ci += kBatch) {{
      const int n_b = ((chunk_tot - ci) < kBatch) ? (chunk_tot - ci) : kBatch;
      int p0 = QSA_UNIFORM((0 < n_b) ? s_q_pm[ci + 0].pool : -1);
      int m0 = QSA_UNIFORM((0 < n_b) ? s_q_pm[ci + 0].mask : 0);
      int p1 = QSA_UNIFORM((1 < n_b) ? s_q_pm[ci + 1].pool : -1);
      int m1 = QSA_UNIFORM((1 < n_b) ? s_q_pm[ci + 1].mask : 0);
      int p2 = QSA_UNIFORM((2 < n_b) ? s_q_pm[ci + 2].pool : -1);
      int m2 = QSA_UNIFORM((2 < n_b) ? s_q_pm[ci + 2].mask : 0);
      int p3 = QSA_UNIFORM((3 < n_b) ? s_q_pm[ci + 3].pool : -1);
      int m3 = QSA_UNIFORM((3 < n_b) ? s_q_pm[ci + 3].mask : 0);

      // Stage 1a: Cooperative load of BOTH K[16][256] AND V[16][256] in flight simultaneously!
      #pragma unroll
      for (int it = 0; it < {kv_iters}; ++it) {{
        const int idx8 = tid + it * {nth};
        const int kr = idx8 >> 5;        // 0..15
        const int kc = (idx8 & 31) * 8;  // 0,8..248
        const int grp = kr >> 2;
        const int pb = (grp == 0) ? p0 : ((grp == 1) ? p1 : ((grp == 2) ? p2 : p3));
        const int kv_pos_ld = (pb >= 0) ? ((pb << 2) + (kr & 3)) : -1;
        half8 kv = {{0,0,0,0,0,0,0,0}};
        half8 vv = {{0,0,0,0,0,0,0,0}};
{kv_load_body}
        *reinterpret_cast<half8*>(&S_K(kr, kc)) = kv;
        #pragma unroll
        for (int e = 0; e < 8; ++e) s_vt[kc + e][kr] = vv[e];
        QSA_SCHED();
      }}
      qsa_barrier();

      const bool qw_active = (((m0 | m1 | m2 | m3) & qw_mask_bits) != 0);

      // Stage 1b: Q @ K^T via 8x WMMA per wave (Q streamed from L0/L1 -> 0 persistent Q VGPRs!)
      float8 s_part = {{0,0,0,0,0,0,0,0}};
      if (qw_active) {{
        const QSA_HALF* q_cur = q_row_ptr;
#ifndef __CPU_WMMA_SIM__
        asm volatile("" : "+v"(q_cur));
#endif
        #pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {{
          {frag_t} q_frag = {frag_zero};
          if (q_row_ok) q_frag = *reinterpret_cast<const {frag_load_t}*>(q_cur + kk * 16{k_sub_off});
          {frag_t} k_frag = *reinterpret_cast<const {frag_load_t}*>(&S_K(lane16, dw * 128 + kk * 16{k_sub_off}));
          s_part = QSA_WMMA(q_frag, k_frag, s_part);
          QSA_SCHED();
        }}
      }}
{bar_after_qk}
      if (qw_active) {{
        #pragma unroll
        for (int j = 0; j < 8; ++j) S_RED(qw, dw, {s_red_row}, lane16) = s_part[j];
      }}
      qsa_barrier();

      // Stage 1c: Online tile-softmax (only 2 D-waves summed, skipped completely if !qw_active!)
      if (qw_active) {{
        const int lgrp    = lane16 >> 2;
        const int kv_pb   = (lgrp == 0) ? p0 : ((lgrp == 1) ? p1 : ((lgrp == 2) ? p2 : p3));
        const int kv_mask = (lgrp == 0) ? m0 : ((lgrp == 1) ? m1 : ((lgrp == 2) ? m2 : m3));
        const int kv_pos  = (kv_pb >= 0) ? ((kv_pb << 2) + (lane16 & 3)) : 0x3FFFFFFF;
{softmax_s}
      }}
      qsa_barrier();

      // Stage 2b: P @ V via 8x WMMA per wave (skipped completely if !qw_active!)
      if (qw_active) {{
        {frag_t} p_frag = *reinterpret_cast<const {frag_load_t}*>(&s_p[qw][lane16][0{k_sub_off}]);
        const int d_off = dw * 128 + lane16;
        o_acc0 = QSA_WMMA(p_frag, *reinterpret_cast<const {frag_load_t}*>(&s_vt[d_off +   0][0{k_sub_off}]), o_acc0); QSA_SCHED();
        o_acc1 = QSA_WMMA(p_frag, *reinterpret_cast<const {frag_load_t}*>(&s_vt[d_off +  16][0{k_sub_off}]), o_acc1); QSA_SCHED();
        o_acc2 = QSA_WMMA(p_frag, *reinterpret_cast<const {frag_load_t}*>(&s_vt[d_off +  32][0{k_sub_off}]), o_acc2); QSA_SCHED();
        o_acc3 = QSA_WMMA(p_frag, *reinterpret_cast<const {frag_load_t}*>(&s_vt[d_off +  48][0{k_sub_off}]), o_acc3); QSA_SCHED();
        o_acc4 = QSA_WMMA(p_frag, *reinterpret_cast<const {frag_load_t}*>(&s_vt[d_off +  64][0{k_sub_off}]), o_acc4); QSA_SCHED();
        o_acc5 = QSA_WMMA(p_frag, *reinterpret_cast<const {frag_load_t}*>(&s_vt[d_off +  80][0{k_sub_off}]), o_acc5); QSA_SCHED();
        o_acc6 = QSA_WMMA(p_frag, *reinterpret_cast<const {frag_load_t}*>(&s_vt[d_off +  96][0{k_sub_off}]), o_acc6); QSA_SCHED();
        o_acc7 = QSA_WMMA(p_frag, *reinterpret_cast<const {frag_load_t}*>(&s_vt[d_off + 112][0{k_sub_off}]), o_acc7); QSA_SCHED();
      }}
{bar_after_pv}
    }}
  }}

{epi_s}
  #undef S_K
  #undef S_RED
}}
"""
  return src, ((T_max + kqt - 1) // kqt, H_KV, B), (nth, 1, 1), fn_name


def render_stage_kv_prefix_hip(
  *,
  B: int,
  H_KV: int,
  N_phys: int,
  D: int,
  grid_x: int = 128,
  kv_q8: bool = False,
  fn_name: str | None = None,
  include_preamble: bool = True,
) -> str:
  """Generate coalesced 128-bit PCIe->VRAM active-prefix KV staging kernel (0 B LDS, 0 B spill!)."""
  assert D % 256 == 0 and D >= 256
  if not kv_q8:
    vecs_row = D // 8
    vecs_per_lane = D // 256
    ptr_ty = "QSA_HALF"
  else:
    row_bytes = D + (D // 32) * 2
    assert row_bytes % 16 == 0
    vecs_row = row_bytes // 16
    vecs_per_lane = (vecs_row + 31) // 32
    ptr_ty = "unsigned char"
  q8_tag = "_q8" if kv_q8 else ""
  if fn_name is None:
    fn_name = f"rdna3_stage_kv_pref_B{B}_HKV{H_KV}_N{N_phys}_D{D}_gx{grid_x}{q8_tag}"
  pre = _HIP_PREAMBLE if include_preamble else ""
  copy_body = (
    """    const size_t row_off = (size_t)tok * kVecsRow + lane;
    #pragma unroll
    for (int vi = 0; vi < kVPL; ++vi) {
      dst_u4[row_off + vi * 32] = src_u4[row_off + vi * 32];
    }"""
    if not kv_q8
    else """    const size_t row_base = (size_t)tok * kVecsRow;
    #pragma unroll
    for (int vi = 0; vi < kVPL; ++vi) {
      const int c = vi * 32 + lane;
      if (c < kVecsRow) dst_u4[row_base + c] = src_u4[row_base + c];
    }"""
  )
  return f'''{pre}
extern "C" QSA_GLOBAL void QSA_LAUNCH_BOUNDS(256) {fn_name}(
    {ptr_ty}* __restrict__ dst_vram,
    const {ptr_ty}* __restrict__ src_host,
    const int start_pos,
    const int t_real
) {{
  constexpr int kN = {N_phys};
  constexpr int kVecsRow = {vecs_row};
  constexpr int kVPL = {vecs_per_lane};
  constexpr int kGridX = {grid_x};

  const int sp_safe = (start_pos < 0) ? 0 : ((start_pos > kN) ? kN : start_pos);
  const int tr_safe = (t_real < 0) ? 0 : t_real;
  const int q_end_raw = sp_safe + tr_safe;
  const int q_end = (q_end_raw < kN) ? q_end_raw : kN;
  if (q_end <= 0) return;

  const int tid = qsa_tid();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int plane = qsa_bid_y();
  const int tok_stride = kGridX * 8;

  const uint4* src_u4 = reinterpret_cast<const uint4*>(src_host) + ((size_t)plane * kN) * kVecsRow;
  uint4* dst_u4 = reinterpret_cast<uint4*>(dst_vram) + ((size_t)plane * kN) * kVecsRow;

  for (int tok = qsa_bid_x() * 8 + wave; tok < q_end; tok += tok_stride) {{
{copy_body}
  }}
}}
'''


def run_rdna3_qsa_sparse_prefill(
  q: Any,
  cache_kv: Any,
  picked: Any | None,
  start_pos: Any,
  *,
  sink_bias: Any | None = None,
  stage_host_kv_to_vram: bool = False,
  dense_mode: bool = False,
) -> Any:
  """Execute single-pass RDNA3 O(top_k) sparse or dense QSA prefill (handles static OR symbolic T_real!)."""
  from tinygrad import Tensor, UOp, dtypes

  T_real = q.shape[2]
  q_max_shape = tuple(int(d) for d in q.max_shape)
  B, H, T_max, D = q_max_shape
  _, _, H_KV, N_phys, _ = (int(d) for d in cache_kv.shape)
  dev = q.device
  kv_q8 = (cache_kv.dtype == dtypes.uint8)
  q8_tag = "_q8" if kv_q8 else ""
  mode_tag = "dn" if dense_mode else "sp"

  q_pad = (q.pad_to((B, H, T_max, D)) if isinstance(T_real, UOp) else q).half().contiguous()
  if dense_mode:
    P = 1
    p_pad = Tensor.zeros(B, 1, dtype=dtypes.uint8, device=dev).contiguous()
  else:
    assert picked is not None
    P = int(picked.max_shape[-1])
    p_pad = (picked.pad_to((B, 1, T_max, P)) if isinstance(T_real, UOp) else picked).cast(dtypes.uint8).contiguous()
  kv_h = cache_kv.contiguous()

  has_sink = sink_bias is not None
  sb_t = sink_bias.float().reshape(H).contiguous() if has_sink else Tensor.zeros(H, dtype=dtypes.float32, device=dev).contiguous()

  sp_uop, sp_off = _split_start_pos(start_pos, N_phys, var_name="start_pos")
  assert sp_off == 0, f"sparse_prefill expects bare start_pos, got offset {sp_off}"
  tr_uop, tr_off = _split_start_pos(T_real, T_max + 1, var_name="t_real")
  assert tr_off == 0, f"sparse_prefill expects bare T_real, got offset {tr_off}"

  kv_for_attn = kv_h
  _stage_env = os.environ.get("QWEN4_STAGE_HOST_KV")
  eff_stage_kv = stage_host_kv_to_vram and ((_stage_env == "1") if _stage_env is not None else (N_phys <= 32768))
  if eff_stage_kv:
    grid_x = min(128, max(1, (N_phys + 7) // 8))
    st_name = f"rdna3_stage_kv_pref_B{B}_HKV{H_KV}_N{N_phys}_D{D}_gx{grid_x}{q8_tag}"
    st_src = render_stage_kv_prefix_hip(B=B, H_KV=H_KV, N_phys=N_phys, D=D, grid_x=grid_x, kv_q8=kv_q8, fn_name=st_name)
    if kv_q8:
      kv_stage = Tensor.empty(2, B, H_KV, N_phys, D + (D // 32) * 2, dtype=dtypes.uint8, device=dev)
    else:
      kv_stage = Tensor.empty(2, B, H_KV, N_phys, D, dtype=dtypes.float16, device=dev)
    kv_for_attn = _launch_hip_custom_kernel(
      st_name, st_src,
      global_size=(grid_x, 2 * B * H_KV, 1),
      local_size=(256, 1, 1),
      out_tensors=[kv_stage],
      in_tensors=[kv_h],
      scalar_uops=[sp_uop, tr_uop],
    )[0]

  out_pad = Tensor(UOp.alloc((B, H, T_max, D), dtypes.float32, device=dev, bind_on_realize=False))
  is_dyn_t = isinstance(T_real, UOp)
  dyn_gs_en = os.environ.get("RDNA3_QSA_DYN_GS", "1") != "0"
  if is_rdna3_qsa_sp_prefill_wmma_enabled() and (H // H_KV) == 8 and D == 256 and T_max >= 16:
    rdna4 = _is_rdna4_device(dev)
    arch_pfx = "rdna4" if rdna4 else "rdna3"
    kqt = rdna3_qsa_sp_prefill_kqt()
    if kqt in (8, 16):
      fn_name = f"{arch_pfx}_qsa_{mode_tag}_prefill_wmma_kqt{kqt}_{'sink' if has_sink else 'nosink'}_B{B}_H{H}_HKV{H_KV}_TM{T_max}_D{D}_N{N_phys}_P{P}{q8_tag}"
      src, gsize_static, lsize, fn_name = render_sparse_prefill_wmma_kqt_hip(
        B=B, H=H, H_KV=H_KV, T_max=T_max, D=D, N_phys=N_phys, P=P,
        kqt=kqt, has_sink=has_sink, kv_q8=kv_q8, dense_mode=dense_mode, fn_name=fn_name, rdna4=rdna4,
      )
      gsize = (lambda bp, _k=kqt, _h=H_KV, _b=B: ((bp[-1] + (_k - 1)) // _k, _h, _b)) if (is_dyn_t and dyn_gs_en) else gsize_static
    else:
      fn_name = f"{arch_pfx}_qsa_{mode_tag}_prefill_wmma_{'sink' if has_sink else 'nosink'}_B{B}_H{H}_HKV{H_KV}_TM{T_max}_D{D}_N{N_phys}_P{P}{q8_tag}"
      src = render_sparse_prefill_wmma_hip(
        B=B, H=H, H_KV=H_KV, T_max=T_max, D=D, N_phys=N_phys, P=P,
        has_sink=has_sink, kv_q8=kv_q8, dense_mode=dense_mode, fn_name=fn_name, rdna4=rdna4,
      )
      lsize = (256, 1, 1)
      gsize = (lambda bp, _h=H_KV, _b=B: ((bp[-1] + 1) // 2, _h, _b)) if (is_dyn_t and dyn_gs_en) else ((T_max + 1) // 2, H_KV, B)
  else:
    fn_name = f"rdna3_qsa_{mode_tag}_prefill_{'sink' if has_sink else 'nosink'}_B{B}_H{H}_HKV{H_KV}_TM{T_max}_D{D}_N{N_phys}_P{P}{q8_tag}"
    src = render_sparse_prefill_hip(
      B=B, H=H, H_KV=H_KV, T_max=T_max, D=D, N_phys=N_phys, P=P,
      has_sink=has_sink, kv_q8=kv_q8, dense_mode=dense_mode, fn_name=fn_name,
    )
    lsize = (256, 1, 1)
    gsize = (lambda bp, _h=H_KV, _b=B: ((bp[-1] + 3) // 4, _h, _b)) if (is_dyn_t and dyn_gs_en) else ((T_max + 3) // 4, H_KV, B)
  out_pad = _launch_hip_custom_kernel(
    fn_name, src,
    global_size=gsize,
    local_size=lsize,
    out_tensors=[out_pad],
    in_tensors=[q_pad, kv_for_attn, p_pad, sb_t],
    scalar_uops=[sp_uop, tr_uop],
  )[0]
  return out_pad[:, :, :T_real, :] if isinstance(T_real, UOp) else out_pad


# ---------------------------------------------------------------------------
# Local CPU Wave32 Verification Harness (compiles VERBATIM HIP C++ with clang++!)
# ---------------------------------------------------------------------------

_CPU_WAVE32_SIM_HEADER = r'''
// Exact RDNA3 Wave32 + 128-thread workgroup simulator for CPU verification of verbatim HIP C++ kernels!
#define __CPU_WAVE32_SIM__
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <pthread.h>
#include <thread>
#include <vector>
#include <algorithm>

#define QSA_GLOBAL
#define QSA_DEVICE
#define QSA_LAUNCH_BOUNDS(n)
#define QSA_SHARED static
#define __restrict__

struct dim3_sim { int x, y, z; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };

// IEEE 754 binary16 exact software conversion
struct QSA_HALF { uint16_t raw; };
static inline QSA_HALF qsa_f2h_zero() { return QSA_HALF{0}; }

static inline float qsa_h2f(QSA_HALF h) {
  uint32_t s = (uint32_t)(h.raw >> 15) << 31;
  uint32_t e = (h.raw >> 10) & 0x1Fu;
  uint32_t m = h.raw & 0x3FFu;
  uint32_t bits;
  if (e == 0) {
    if (m == 0) {
      bits = s;
    } else {
      e = 1;
      while ((m & 0x400u) == 0) { m <<= 1; e--; }
      m &= 0x3FFu;
      bits = s | ((e + 112) << 23) | (m << 13);
    }
  } else if (e == 31) {
    bits = s | 0x7F800000u | (m << 13);
  } else {
    bits = s | ((e + 112) << 23) | (m << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

static inline float qsa_exp2(float x) { return std::exp2(x); }

static thread_local dim3_sim g_tid{0, 0, 0};
static thread_local dim3_sim g_bid{0, 0, 0};
static inline int qsa_tid() { return g_tid.x; }
static inline int qsa_bid_x() { return g_bid.x; }
static inline int qsa_bid_y() { return g_bid.y; }
static inline int qsa_bid_z() { return g_bid.z; }

struct SimBarrier {
  pthread_barrier_t bar{};
  bool inited{false};
  void init(int n) {
    if (inited) pthread_barrier_destroy(&bar);
    pthread_barrier_init(&bar, nullptr, (unsigned)n);
    inited = true;
  }
  void wait() { pthread_barrier_wait(&bar); }
};

static SimBarrier g_block_bar;
static SimBarrier g_warp_bar[8];
static float g_warp_shfl[8][32];

static inline void qsa_barrier() { g_block_bar.wait(); }

static inline float qsa_shfl_xor32(float val, int lane_mask) {
  int wid = g_tid.x >> 5;
  int lid = g_tid.x & 31;
  g_warp_shfl[wid][lid] = val;
  g_warp_bar[wid].wait();
  float res = g_warp_shfl[wid][lid ^ lane_mask];
  g_warp_bar[wid].wait();
  return res;
}

static int g_warp_shfl_i32[8][32];
static inline int qsa_shfl_idx32_i32(int val, int src_lane) {
  int wid = g_tid.x >> 5;
  int lid = g_tid.x & 31;
  g_warp_shfl_i32[wid][lid] = val;
  g_warp_bar[wid].wait();
  int res = g_warp_shfl_i32[wid][src_lane & 31];
  g_warp_bar[wid].wait();
  return res;
}

template <typename Fn>
static void launch_sim(dim3_sim grid, int block_x, Fn&& fn) {
  g_block_bar.init(block_x);
  for (int w = 0; w < 8; ++w) g_warp_bar[w].init(32);
  for (int bz = 0; bz < grid.z; ++bz) {
    for (int by = 0; by < grid.y; ++by) {
      for (int bx = 0; bx < grid.x; ++bx) {
        std::vector<std::thread> threads;
        threads.reserve(block_x);
        for (int tx = 0; tx < block_x; ++tx) {
          threads.emplace_back([&, bx, by, bz, tx]() {
            g_bid = dim3_sim{bx, by, bz};
            g_tid = dim3_sim{tx, 0, 0};
            fn();
          });
        }
        for (auto& th : threads) th.join();
      }
    }
  }
}
'''


def _f32_to_f16_bits(x: float) -> int:
  bits = struct.unpack("<I", struct.pack("<f", x))[0]
  s = (bits >> 16) & 0x8000
  e = ((bits >> 23) & 0xFF) - 112
  m = bits & 0x7FFFFF
  if e <= 0:
    if e < -10:
      return s
    m = (m | 0x800000) >> (1 - e)
    return s | ((m + 0x1000 + ((m >> 13) & 1)) >> 13)
  if e >= 31:
    return s | 0x7C00
  rm = m + 0xFFF + ((m >> 13) & 1)
  if rm & 0x800000:
    rm = 0
    e += 1
  if e >= 31:
    return s | 0x7C00
  return s | (e << 10) | (rm >> 13)


def _f16_bits_to_f64(raw: int) -> float:
  s = ((raw >> 15) & 1) << 31
  e = (raw >> 10) & 0x1F
  m = raw & 0x3FF
  if e == 0:
    if m == 0:
      bits = s
    else:
      e = 1
      while (m & 0x400) == 0:
        m <<= 1
        e -= 1
      m &= 0x3FF
      bits = s | ((e + 112) << 23) | (m << 13)
  elif e == 31:
    bits = s | 0x7F800000 | (m << 13)
  else:
    bits = s | ((e + 112) << 23) | (m << 13)
  return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def _ref_sink_attention_f64(
  q_f64: list[float],
  k_f64: list[float],
  v_f64: list[float],
  B: int, H: int, H_KV: int, T: int, D: int, N_phys: int,
  start_pos: int,
  picked_pools: list[list[set[int]]] | None,
  sink_bias: list[float] | None,
) -> list[float]:
  """Exact IEEE float64 reference matching model.py:sink_attention + QSA pool selection."""
  G = H // H_KV
  scale = 1.0 / math.sqrt(float(D))
  out = [0.0] * (B * H * T * D)
  for b in range(B):
    for h in range(H):
      h_kv = h // G
      kv_base = (b * H_KV + h_kv) * N_phys * D
      for t in range(T):
        q_pos = start_pos + t
        q_off = ((b * H + h) * T + t) * D
        valid_pos: list[int] = []
        if picked_pools is None:
          end_k = min(q_pos + 1, N_phys)
          valid_pos = list(range(end_k))
        else:
          for p in sorted(picked_pools[b][t]):
            for j in range(4):
              kp = p * 4 + j
              if 0 <= kp <= q_pos and kp < N_phys:
                valid_pos.append(kp)

        logits: list[float] = []
        for kp in valid_pos:
          ko = kv_base + kp * D
          dot = 0.0
          for i in range(D):
            dot += q_f64[q_off + i] * k_f64[ko + i]
          logits.append(dot * scale)

        m_max = sink_bias[h] if sink_bias is not None else (-1e300)
        for s in logits:
          if s > m_max:
            m_max = s
        l_tot = math.exp(sink_bias[h] - m_max) if sink_bias is not None else 0.0
        ws: list[float] = []
        for s in logits:
          w = math.exp(s - m_max)
          ws.append(w)
          l_tot += w

        inv_l = (1.0 / l_tot) if l_tot > 0.0 else 0.0
        for idx_k, kp in enumerate(valid_pos):
          w = ws[idx_k] * inv_l
          vo = kv_base + kp * D
          for i in range(D):
            out[q_off + i] += w * v_f64[vo + i]
  return out


def verify_cpu_wave32() -> None:
  """Compile VERBATIM generated HIP C++ with local clang++/g++ Wave32 simulator and test against float64 reference!"""
  cxx = shutil.which("clang++") or shutil.which("g++")
  assert cxx is not None, "Need clang++ or g++ to run CPU Wave32 verification"
  print(f"Using C++ compiler: {cxx}")

  cases = [
    ("SPARSE_T3_K2_SINK_STRADDLE0", 1, 16, 2, 3, 256, 4096, 64, 8, 2048, False, True, 20, 0.90),
    ("SPARSE_T3_K2_SINK_STRADDLE1", 1, 16, 2, 3, 256, 4096, 64, 8, 2049, False, True, 20, 0.90),
    ("SPARSE_T3_K2_SINK_STRADDLE2", 1, 16, 2, 3, 256, 4096, 64, 8, 2050, False, True, 20, 0.90),
    ("SPARSE_T3_K2_SINK_STRADDLE3", 1, 16, 2, 3, 256, 4096, 64, 8, 2051, False, True, 20, 0.90),
    ("SPARSE_T4_DFLASH_NOSINK",     1, 16, 2, 4, 256, 4096, 96, 8, 3117, False, False, 24, 0.85),
    ("SPARSE_T4_DFLASH_DOMSINK",    1, 16, 2, 4, 256, 4096, 128, 16, 3119, False, True, 30, 0.00),
    ("SPARSE_T1_SINGLE_SINK",       1, 16, 2, 1, 256, 4096, 64, 16, 2503, False, True, 35, 1.00),
    ("SPARSE_T2_NOSINK_NON4N",      1, 16, 2, 2, 256, 2055, 64, 8, 2053, False, False, 16, 0.50),
    ("DENSE_FASTQSA_T3_POS0_EMPTY", 1, 16, 2, 3, 256, 2056, 1, 16, 0, True, True, 0, 1.0),
    ("DENSE_FASTQSA_T1_POS0_NOSINK",1, 16, 2, 1, 256, 2056, 1, 16, 0, True, False, 0, 1.0),
    ("DENSE_FASTQSA_T4_POS77_SINK", 1, 16, 2, 4, 256, 2056, 1, 8, 77, True, True, 0, 1.0),
    ("DENSE_FASTQSA_T3_POS2047",    1, 16, 2, 3, 256, 2056, 1, 16, 2047, True, False, 0, 1.0),
    ("SPARSE_T3_B2_MULTIBATCH",     2, 16, 2, 3, 256, 512, 48, 8, 301, False, True, 12, 0.50),
    ("SPARSE_T5_DYNK_SINK_STRAD1",  1, 16, 2, 5, 256, 4096, 128, 8, 2049, False, True, 24, 0.85),
    ("SPARSE_T6_DYNK_NOSINK_STRAD3",1, 16, 2, 6, 256, 4096, 160, 8, 3119, False, False, 24, 0.80),
    ("DENSE_FASTQSA_T6_DYNK_SINK",  1, 16, 2, 6, 256, 2056, 1, 8, 129, True, True, 0, 1.0),
  ]

  with tempfile.TemporaryDirectory(prefix="rdna3_fd_cpu_sim_") as td:
    tdp = Path(td)
    cpp_parts = [_CPU_WAVE32_SIM_HEADER]
    wrappers = []

    for idx, (label, B, H, H_KV, T, D, N_phys, U_max, C, start_pos, dense, has_sink, n_pick, overlap) in enumerate(cases):
      p_fn = f"part_case_{idx}"
      c_fn = f"comb_case_{idx}"
      cpp_parts.append(
        render_sparse_flash_decode_partial_hip(
          B=B, H=H, H_KV=H_KV, T=T, D=D, N_phys=N_phys, U_max=U_max, C=C,
          dense_mode=dense, fn_name=p_fn, include_preamble=True,
        )
      )
      cpp_parts.append(
        render_sparse_flash_decode_combine_hip(
          B=B, H=H, T=T, D=D, C=C, has_sink=has_sink, fn_name=c_fn, include_preamble=True,
        )
      )
      wrappers.append(f'''
extern "C" void run_case_{idx}(
    float* out,
    const uint16_t* q_raw,
    const uint16_t* kv_raw,
    const int* union_pools,
    const int* tok_mask,
    const float* sink_bias,
    int start_pos
) {{
  std::vector<float> part_o((size_t){B} * {H} * {T} * {C} * {D}, 0.0f);
  std::vector<float> part_ml((size_t){B} * {H} * {T} * {C} * 2, 0.0f);
  launch_sim(dim3_sim{{{C}, {H_KV}, {B}}}, 256, [&]() {{
    {p_fn}(part_o.data(), part_ml.data(),
           reinterpret_cast<const QSA_HALF*>(q_raw),
           reinterpret_cast<const QSA_HALF*>(kv_raw),
           union_pools, tok_mask, start_pos);
  }});
  launch_sim(dim3_sim{{{H}, {T}, {B}}}, 32, [&]() {{
    {c_fn}(out, part_o.data(), part_ml.data(), sink_bias);
  }});
}}
''')

    cpp_path = tdp / "sim_all.cpp"
    so_path = tdp / "libsim_all.so"
    cpp_path.write_text("\n".join(cpp_parts + wrappers), encoding="utf-8")
    subprocess.check_call([cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread", str(cpp_path), "-o", str(so_path)])
    lib = ctypes.CDLL(str(so_path))

    rng = random.Random(2026)
    worst_global = 0.0

    for idx, (label, B, H, H_KV, T, D, N_phys, U_max, C, start_pos, dense, has_sink, n_pick, overlap) in enumerate(cases):
      q_n = B * H * T * D
      kv_plane = B * H_KV * N_phys * D
      q_u16 = (ctypes.c_uint16 * q_n)()
      kv_u16 = (ctypes.c_uint16 * (2 * kv_plane))()
      q_f64 = [0.0] * q_n
      k_f64 = [0.0] * kv_plane
      v_f64 = [0.0] * kv_plane

      for i in range(q_n):
        raw = _f32_to_f16_bits(rng.gauss(0.0, 0.7))
        q_u16[i] = raw
        q_f64[i] = _f16_bits_to_f64(raw)

      valid_end = min(start_pos + T, N_phys)
      for b in range(B):
        for h_kv in range(H_KV):
          head_off = (b * H_KV + h_kv) * N_phys * D
          for pos in range(N_phys):
            off = head_off + pos * D
            if pos < valid_end:
              for d in range(D):
                rk = _f32_to_f16_bits(rng.gauss(0.0, 0.7))
                rv = _f32_to_f16_bits(rng.gauss(0.0, 0.7))
                kv_u16[off + d] = rk
                kv_u16[kv_plane + off + d] = rv
                k_f64[off + d] = _f16_bits_to_f64(rk)
                v_f64[off + d] = _f16_bits_to_f64(rv)
            else:
              for d in range(D):
                kv_u16[off + d] = 0x7E00  # FP16 qNaN poison!
                kv_u16[kv_plane + off + d] = 0x7E00

      sink_list = None
      sb_arr = (ctypes.c_float * H)()
      if has_sink:
        sink_list = [rng.uniform(-4.0, 6.0) if "DOMSINK" not in label else rng.uniform(2.0, 9.0) for _ in range(H)]
        for h in range(H):
          sb_arr[h] = sink_list[h]

      up_arr = (ctypes.c_int32 * (B * U_max))(*([-1] * (B * U_max)))
      tm_arr = (ctypes.c_int32 * (B * U_max))(*([0] * (B * U_max)))
      picked_pools: list[list[set[int]]] | None = None

      if not dense:
        picked_pools = []
        for b in range(B):
          b_sets: list[set[int]] = []
          max_complete_p = start_pos // 4
          base_pool = rng.sample(range(max_complete_p), min(n_pick, max_complete_p))
          for t in range(T):
            n_shared = int(len(base_pool) * overlap)
            pset = set(base_pool[:n_shared])
            rem_need = len(base_pool) - len(pset)
            while len(pset) < len(base_pool) and rem_need > 0:
              cand = rng.randrange(max_complete_p)
              if cand not in pset:
                pset.add(cand)
                rem_need -= 1
            for p_cur in range(start_pos // 4, (start_pos + t) // 4 + 1):
              if p_cur * 4 < N_phys:
                pset.add(p_cur)
            b_sets.append(pset)
          picked_pools.append(b_sets)

          union_sorted = sorted(set().union(*b_sets))
          assert len(union_sorted) <= U_max
          for u_i, p_val in enumerate(union_sorted):
            up_arr[b * U_max + u_i] = p_val
            mb = 0
            for t in range(T):
              if p_val in b_sets[t]:
                mb |= (1 << t)
            tm_arr[b * U_max + u_i] = mb

      out_arr = (ctypes.c_float * q_n)()
      fn = getattr(lib, f"run_case_{idx}")
      fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
      ]
      fn(
        ctypes.addressof(out_arr),
        ctypes.addressof(q_u16),
        ctypes.addressof(kv_u16),
        ctypes.addressof(up_arr),
        ctypes.addressof(tm_arr),
        ctypes.addressof(sb_arr),
        start_pos,
      )

      ref = _ref_sink_attention_f64(
        q_f64, k_f64, v_f64, B, H, H_KV, T, D, N_phys, start_pos, picked_pools, sink_list
      )
      max_err = 0.0
      for i in range(q_n):
        v = float(out_arr[i])
        assert math.isfinite(v), f"{label}: non-finite output {v} at idx {i} (NaN leak!)"
        err = abs(v - ref[i])
        if err > max_err:
          max_err = err
      worst_global = max(worst_global, max_err)
      status = "PASS" if max_err < 5e-4 else "FAIL"
      print(f"  [{status}] {label:30s} (B={B} T={T} pos={start_pos:4d} C={C:2d} sink={int(has_sink)}): max_abs_err = {max_err:.3e}")
      assert max_err < 5e-4, f"{label} exceeded 5e-4 tolerance: {max_err}"

    print(f"\nALL {len(cases)} VERBATIM HEADERLESS HIP C++ WAVE32 TESTS PASSED! (worst max_abs_err = {worst_global:.3e} < 5e-4)")


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--verify-cpu", action="store_true", help="Compile & verify verbatim HIP C++ kernels on CPU Wave32 simulator")
  args = ap.parse_args()
  if args.verify_cpu:
    verify_cpu_wave32()
  else:
    ap.print_help()
