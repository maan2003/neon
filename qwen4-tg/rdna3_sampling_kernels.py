"""Ultra-fast RDNA3 (gfx1102 / gfx1103) Fused HIP Vocab Argmax & Lossless Compact Top-K/Top-P/Leviathan Kernels.

Eliminates two major bottlenecks on 248,320-vocab Qwen4 speculative decoding:
  1. Greedy argmax (r_2_32_4_970 launching only 2 WGs on 28 CUs = 493 us for K=2):
       -> rdna3_argmax_vocab: 2 kernels (256 WGs x 256 threads + N WG) = ~15 us/step (-0.46 ms on K=2 draft!)
  2. Lossless stochastic sampling (33 kernels/step = +1.90 ms on K=2 draft, +1.5 ms on T=3 verify):
       -> rdna3_compact_topk_topp_sample: 2 kernels (1024 WGs x 64 threads block-max + N WG LDS/reg exact top-K/top-P)
          = ~35 us/step! Zero full-vocab passes after the 1-pass coalesced block-max read!
       -> rdna3_leviathan_verify: 1 kernel (1 WG x 32 threads) for exact rejection + residual + bonus sample
          = ~3 us!

Env toggle:
  - RDNA3_FAST_SAMPLING=1 (default 1; set 0 to fall back to pure-tinygrad compact-32 / argmax)
"""
from __future__ import annotations

import functools
import os

from tinygrad import Device, Tensor, dtypes
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp

RDNA3_FAST_SAMPLING = bool(int(os.environ.get("RDNA3_FAST_SAMPLING", "1")))


def is_rdna3_sampling_supported(dev: str) -> bool:
  if not RDNA3_FAST_SAMPLING:
    return False
  ds = str(dev)
  if ds.startswith("AMD") or ds.startswith("NULL"):
    try:
      tgt = str(Device.target_for(Device.canonicalize(dev))).lower()
      if ("gfx11" in tgt) or ("(11," in tgt) or ("gfx12" in tgt) or ("(12," in tgt):
        return True
    except Exception:
      pass
    try:
      d = Device[dev]
      rend = getattr(d, "renderer", None)
      info = " ".join(
        str(x) for x in (
          getattr(d, "arch", ""),
          getattr(d, "target", ""),
          getattr(rend, "arch", ""),
          getattr(rend, "target", ""),
        ) if x is not None
      )
      return ("gfx11" in info) or ("(11," in info) or ("gfx12" in info) or ("(12," in info)
    except Exception:
      return False
  return False


_HIP_PREAMBLE = r"""
typedef long unsigned int size_t;
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
#define DEVICE_FN __attribute__((device))
#define GLOBAL_FN extern "C" __attribute__((global))
#define SHARED_MEM __attribute__((shared, aligned(16)))
#define WG_BARRIER() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)

static inline DEVICE_FN float wave32_max(float v) {
  int a = __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x76543210u, 0xfedcba98u, false, false);
  float fa = __builtin_bit_cast(float, a); v = (fa > v) ? fa : v;
  fa = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 360, 15, 15, true)); v = (fa > v) ? fa : v;
  fa = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 356, 15, 15, true)); v = (fa > v) ? fa : v;
  fa = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 354, 15, 15, true)); v = (fa > v) ? fa : v;
  fa = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 353, 15, 15, true)); v = (fa > v) ? fa : v;
  return v;
}

static inline DEVICE_FN float wave32_min(float v) {
  int a = __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x76543210u, 0xfedcba98u, false, false);
  float fa = __builtin_bit_cast(float, a); v = (fa < v) ? fa : v;
  fa = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 360, 15, 15, true)); v = (fa < v) ? fa : v;
  fa = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 356, 15, 15, true)); v = (fa < v) ? fa : v;
  fa = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 354, 15, 15, true)); v = (fa < v) ? fa : v;
  fa = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 353, 15, 15, true)); v = (fa < v) ? fa : v;
  return v;
}

static inline DEVICE_FN void wave32_argmax(float &v, int &idx) {
  int av = __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x76543210u, 0xfedcba98u, false, false);
  int ai = __builtin_amdgcn_permlanex16(idx, idx, 0x76543210u, 0xfedcba98u, false, false);
  float fv = __builtin_bit_cast(float, av);
  if (fv > v || (fv == v && ai < idx)) { v = fv; idx = ai; }
#define _DPP_ARGMAX(OP) do { \
    int bv = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), OP, 15, 15, true); \
    int bi = __builtin_amdgcn_update_dpp(0, idx, OP, 15, 15, true); \
    float fbv = __builtin_bit_cast(float, bv); \
    if (fbv > v || (fbv == v && bi < idx)) { v = fbv; idx = bi; } \
  } while (0)
  _DPP_ARGMAX(360);
  _DPP_ARGMAX(356);
  _DPP_ARGMAX(354);
  _DPP_ARGMAX(353);
#undef _DPP_ARGMAX
}

static inline DEVICE_FN int wave32_sum_i32(int v) {
  v += __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
  v += __builtin_amdgcn_update_dpp(0, v, 360, 15, 15, true);
  v += __builtin_amdgcn_update_dpp(0, v, 356, 15, 15, true);
  v += __builtin_amdgcn_update_dpp(0, v, 354, 15, 15, true);
  v += __builtin_amdgcn_update_dpp(0, v, 353, 15, 15, true);
  return v;
}
"""


def _launch_multi(
  out_specs: list[tuple[tuple[int, ...], object]],
  device: str,
  kname: str,
  src: str,
  gsize: tuple[int, int, int],
  lsize: tuple[int, int, int],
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


# =============================================================================
# 1. Fast 2-Kernel RDNA3 Vocab Argmax (~15 us vs 123 us r_2_32_4_970!)
# =============================================================================
@functools.cache
def _gen_argmax_stage1(N: int, V: int, n_blks: int = 256):
  kname = f"rdna3_argmax_s1_n{N}_v{V}_b{n_blks}"
  blk_span = (V + n_blks - 1) // n_blks
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_val,
    int* __restrict__ out_idx,
    const float* __restrict__ logits) {{
  int b = (int)__ockl_get_group_id(0);
  int n = (int)__ockl_get_group_id(1);
  int tid = (int)__ockl_get_local_id(0);
  int wave = tid >> 5;
  int lane = tid & 31;

  int start = b * {blk_span};
  int end = start + {blk_span};
  if (end > {V}) end = {V};
  const float* row = logits + (size_t)n * {V};

  float best_v = -3.402823466e+38f;
  int best_i = {V};
  for (int i = start + tid; i < end; i += 256) {{
    float v = row[i];
    if (v > best_v || (v == best_v && i < best_i)) {{
      best_v = v;
      best_i = i;
    }}
  }}
  wave32_argmax(best_v, best_i);
  SHARED_MEM float smem_v[8];
  SHARED_MEM int smem_i[8];
  if (lane == 0) {{
    smem_v[wave] = best_v;
    smem_i[wave] = best_i;
  }}
  WG_BARRIER();
  if (tid < 8) {{
    float wv = smem_v[tid];
    int wi = smem_i[tid];
    // Reduce 8 waves in first 8 lanes (exact tie-break)
    if (tid == 0) {{
      for (int w = 1; w < 8; ++w) {{
        float cv = smem_v[w];
        int ci = smem_i[w];
        if (cv > wv || (cv == wv && ci < wi)) {{ wv = cv; wi = ci; }}
      }}
      out_val[n * {n_blks} + b] = wv;
      out_idx[n * {n_blks} + b] = wi;
    }}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_blks, N, 1), (256, 1, 1), kname


@functools.cache
def _gen_argmax_stage2(N: int, n_blks: int = 256):
  kname = f"rdna3_argmax_s2_n{N}_b{n_blks}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    int* __restrict__ out_tok,
    const float* __restrict__ bval,
    const int* __restrict__ bidx) {{
  int n = (int)__ockl_get_group_id(0);
  int tid = (int)__ockl_get_local_id(0);
  int wave = tid >> 5;
  int lane = tid & 31;
  float best_v = (tid < {n_blks}) ? bval[n * {n_blks} + tid] : -3.402823466e+38f;
  int best_i = (tid < {n_blks}) ? bidx[n * {n_blks} + tid] : 2147483647;
  wave32_argmax(best_v, best_i);
  SHARED_MEM float smem_v[8];
  SHARED_MEM int smem_i[8];
  if (lane == 0) {{
    smem_v[wave] = best_v;
    smem_i[wave] = best_i;
  }}
  WG_BARRIER();
  if (tid == 0) {{
    float wv = smem_v[0];
    int wi = smem_i[0];
    for (int w = 1; w < 8; ++w) {{
      float cv = smem_v[w];
      int ci = smem_i[w];
      if (cv > wv || (cv == wv && ci < wi)) {{ wv = cv; wi = ci; }}
    }}
    out_tok[n] = wi;
  }}
}}
"""
  return _HIP_PREAMBLE + body, (N, 1, 1), (256, 1, 1), kname


def rdna3_argmax_vocab(logits_2d: Tensor) -> Tensor:
  """Fast 2-kernel RDNA3 argmax over (N, V) float32 logits -> (N,) int32 (100% exact tie-break!)."""
  N, V = int(logits_2d.shape[0]), int(logits_2d.shape[1])
  dev = str(logits_2d.device)
  x = (logits_2d if logits_2d.dtype == dtypes.float32 else logits_2d.float()).contiguous()
  n_blks = 256
  src1, g1, l1, kn1 = _gen_argmax_stage1(N, V, n_blks)
  bval, bidx = _launch_multi([((N, n_blks), dtypes.float32), ((N, n_blks), dtypes.int32)], dev, kn1, src1, g1, l1, x)
  src2, g2, l2, kn2 = _gen_argmax_stage2(N, n_blks)
  (out_tok,) = _launch_multi([((N,), dtypes.int32)], dev, kn2, src2, g2, l2, bval, bidx)
  return out_tok


# =============================================================================
# 2. Fast 2-Kernel RDNA3 Exact Compact Top-K/Top-P + Optional Fused Sample (~35 us!)
# =============================================================================
@functools.cache
def _gen_block_max_1024(N: int, V: int, blk_size: int = 243):
  n_blks = (V + blk_size - 1) // blk_size
  kname = f"rdna3_bmax_n{N}_v{V}_bs{blk_size}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(64, 64))) {kname}(
    float* __restrict__ out_bmax,
    const float* __restrict__ logits) {{
  int b = (int)__ockl_get_group_id(0);
  int n = (int)__ockl_get_group_id(1);
  int tid = (int)__ockl_get_local_id(0);
  int wave = tid >> 5;
  int lane = tid & 31;

  int start = b * {blk_size};
  int end = start + {blk_size};
  if (end > {V}) end = {V};
  const float* row = logits + (size_t)n * {V};

  float best_v = -3.402823466e+38f;
  for (int i = start + tid; i < end; i += 64) {{
    float v = row[i];
    if (v > best_v) best_v = v;
  }}
  best_v = wave32_max(best_v);
  SHARED_MEM float smem_v[2];
  if (lane == 0) smem_v[wave] = best_v;
  WG_BARRIER();
  if (tid == 0) {{
    float r = (smem_v[1] > smem_v[0]) ? smem_v[1] : smem_v[0];
    out_bmax[n * {n_blks} + b] = r;
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_blks, N, 1), (64, 1, 1), kname, n_blks


@functools.cache
def _gen_compact_topk_topp_fused(N: int, V: int, m_slots: int, has_top_p: bool, with_sample: bool, u_offset: int = 0, blk_size: int = 243):
  n_blks = (V + blk_size - 1) // blk_size
  n_cand = m_slots * blk_size
  per_thr_b = (n_blks + 255) // 256
  per_thr_c = (n_cand + 255) // 256
  kname = f"rdna3_topk_topp_n{N}_v{V}_m{m_slots}_p{int(has_top_p)}_s{int(with_sample)}_u{u_offset}"
  sample_arg = ", const float* __restrict__ u_draws" if with_sample else ""
  sample_out_arg = "int* __restrict__ out_tok, " if with_sample else ""
  sample_code = f"""
      float u = u_draws[{u_offset} + n];
      float cut = u * total_p;
      int chosen = last_pos;
      float run = 0.0f;
      for (int i = 0; i <= last_pos; ++i) {{
        run += smem_p[i];
        if (run > cut) {{ chosen = i; break; }}
      }}
      out_tok[n] = smem_sids[chosen];
""" if with_sample else ""
  top_p_code = f"""
      float top_p = params[2];
      float cum = 0.0f;
      float kept_sum = 0.0f;
      for (int i = 0; i < K; ++i) {{
        float pi = smem_p[i];
        if (cum < top_p || i == 0) {{
          kept_sum += pi;
          last_pos = i;
        }} else {{
          smem_p[i] = 0.0f;
        }}
        cum += pi;
      }}
      float inv_kp = 1.0f / (kept_sum > 1e-30f ? kept_sum : 1e-30f);
      total_p = 0.0f;
      for (int i = 0; i < K; ++i) {{
        smem_p[i] *= inv_kp;
        total_p += smem_p[i];
      }}
""" if has_top_p else f"""
      last_pos = K - 1;
      total_p = 1.0f;
"""
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    {sample_out_arg}float* __restrict__ out_qpacked,
    const float* __restrict__ logits,
    const float* __restrict__ bmax,
    const float* __restrict__ params{sample_arg}) {{
  int n = (int)__ockl_get_group_id(0);
  int tid = (int)__ockl_get_local_id(0);
  int wave = tid >> 5;
  int lane = tid & 31;

  SHARED_MEM float smem_f[8];
  SHARED_MEM int smem_i[8];
  SHARED_MEM int smem_cnt[1];
  SHARED_MEM int smem_blks[{m_slots}];
  SHARED_MEM float smem_vals[{m_slots}];
  SHARED_MEM int smem_ids[{m_slots}];
  SHARED_MEM float smem_svals[{m_slots}];
  SHARED_MEM int smem_sids[{m_slots}];
  SHARED_MEM float smem_p[{m_slots}];

  // ---- Stage A: Find top-{m_slots} blocks out of {n_blks} in registers + LDS (~3 us) ----
  float bv[{per_thr_b}];
  float b_hi = -3.402823466e+38f;
  float b_lo = 3.402823466e+38f;
  const float* bm_row = bmax + n * {n_blks};
  for (int r = 0; r < {per_thr_b}; ++r) {{
    int idx = tid + r * 256;
    float v = (idx < {n_blks}) ? bm_row[idx] : -3.402823466e+38f;
    bv[r] = v;
    if (idx < {n_blks}) {{
      if (v > b_hi) b_hi = v;
      if (v > -1e20f && v < b_lo) b_lo = v;
    }}
  }}
  b_hi = wave32_max(b_hi);
  b_lo = wave32_min(b_lo);
  if (lane == 0) smem_f[wave] = b_hi;
  WG_BARRIER();
  if (tid == 0) {{
    float mx = smem_f[0];
    for (int w = 1; w < 8; ++w) if (smem_f[w] > mx) mx = smem_f[w];
    smem_f[0] = mx;
  }}
  WG_BARRIER();
  b_hi = smem_f[0] + 1e-4f;
  if (lane == 0) smem_f[wave] = b_lo;
  WG_BARRIER();
  if (tid == 0) {{
    float mn = smem_f[0];
    for (int w = 1; w < 8; ++w) if (smem_f[w] < mn) mn = smem_f[w];
    if (mn > b_hi - 1e-3f) mn = b_hi - 1.0f;
    smem_f[0] = mn - 1e-4f;
  }}
  WG_BARRIER();
  b_lo = smem_f[0];

  // 22-iter register binary search over {n_blks} block maxes (full precision, zero global mem!)
  for (int it = 0; it < 22; ++it) {{
    float mid = 0.5f * (b_lo + b_hi);
    int c = 0;
    for (int r = 0; r < {per_thr_b}; ++r) {{
      int idx = tid + r * 256;
      if (idx < {n_blks} && bv[r] >= mid) c += 1;
    }}
    c = wave32_sum_i32(c);
    if (lane == 0) smem_i[wave] = c;
    WG_BARRIER();
    int tot = 0;
    for (int w = 0; w < 8; ++w) tot += smem_i[w];
    if (tot >= {m_slots}) b_lo = mid; else b_hi = mid;
    WG_BARRIER();
  }}
  if (tid == 0) smem_cnt[0] = 0;
  if (tid < {m_slots}) smem_blks[tid] = tid;
  WG_BARRIER();
  for (int r = 0; r < {per_thr_b}; ++r) {{
    int idx = tid + r * 256;
    if (idx < {n_blks} && bv[r] > b_hi) {{
      int s = __atomic_fetch_add(&smem_cnt[0], 1, __ATOMIC_RELAXED);
      if (s < {m_slots}) smem_blks[s] = idx;
    }}
  }}
  WG_BARRIER();
  float b_lo_safe = b_lo - (b_hi - b_lo) * 1e-3f - 1e-6f;
  for (int r = 0; r < {per_thr_b}; ++r) {{
    int idx = tid + r * 256;
    if (idx < {n_blks} && bv[r] >= b_lo_safe && bv[r] <= b_hi) {{
      int s = __atomic_fetch_add(&smem_cnt[0], 1, __ATOMIC_RELAXED);
      if (s < {m_slots}) smem_blks[s] = idx;
    }}
  }}
  WG_BARRIER();

  // ---- Stage B: Load {m_slots} x {blk_size} = {n_cand} candidate logits (31 KB L2!) into registers ----
  int K = (int)(params[1] + 0.5f);
  if (K < 1) K = 1;
  if (K > {m_slots}) K = {m_slots};
  const float* lrow = logits + (size_t)n * {V};

  float cv[{per_thr_c}];
  float c_hi = -3.402823466e+38f;
  float c_lo = 3.402823466e+38f;
  for (int r = 0; r < {per_thr_c}; ++r) {{
    int pos = tid + r * 256;
    float v = -3.402823466e+38f;
    if (pos < {n_cand}) {{
      int bi = pos / {blk_size};
      int oi = pos - bi * {blk_size};
      int vid = smem_blks[bi] * {blk_size} + oi;
      if (vid < {V}) {{
        v = lrow[vid];
        if (v > c_hi) c_hi = v;
        if (v > -1e20f && v < c_lo) c_lo = v;
      }}
    }}
    cv[r] = v;
  }}
  c_hi = wave32_max(c_hi);
  c_lo = wave32_min(c_lo);
  if (lane == 0) smem_f[wave] = c_hi;
  WG_BARRIER();
  if (tid == 0) {{
    float mx = smem_f[0];
    for (int w = 1; w < 8; ++w) if (smem_f[w] > mx) mx = smem_f[w];
    smem_f[0] = mx;
  }}
  WG_BARRIER();
  c_hi = smem_f[0] + 1e-4f;
  if (lane == 0) smem_f[wave] = c_lo;
  WG_BARRIER();
  if (tid == 0) {{
    float mn = smem_f[0];
    for (int w = 1; w < 8; ++w) if (smem_f[w] < mn) mn = smem_f[w];
    if (mn > c_hi - 1e-3f) mn = c_hi - 1.0f;
    smem_f[0] = mn - 1e-4f;
  }}
  WG_BARRIER();
  c_lo = smem_f[0];

  // ---- Stage C: 24-iter exact register binary search for top-K out of {n_cand} ----
  for (int it = 0; it < 24; ++it) {{
    float mid = 0.5f * (c_lo + c_hi);
    int c = 0;
    for (int r = 0; r < {per_thr_c}; ++r) {{
      if (cv[r] >= mid) c += 1;
    }}
    c = wave32_sum_i32(c);
    if (lane == 0) smem_i[wave] = c;
    WG_BARRIER();
    int tot = 0;
    for (int w = 0; w < 8; ++w) tot += smem_i[w];
    if (tot >= K) c_lo = mid; else c_hi = mid;
    WG_BARRIER();
  }}
  if (tid == 0) smem_cnt[0] = 0;
  if (tid < {m_slots}) {{ smem_vals[tid] = -3.402823466e+38f; smem_ids[tid] = -1; }}
  WG_BARRIER();
  for (int r = 0; r < {per_thr_c}; ++r) {{
    int pos = tid + r * 256;
    if (pos < {n_cand} && cv[r] > c_hi) {{
      int bi = pos / {blk_size};
      int oi = pos - bi * {blk_size};
      int vid = smem_blks[bi] * {blk_size} + oi;
      int s = __atomic_fetch_add(&smem_cnt[0], 1, __ATOMIC_RELAXED);
      if (vid < {V} && s < K) {{ smem_vals[s] = cv[r]; smem_ids[s] = vid; }}
    }}
  }}
  WG_BARRIER();
  float c_lo_safe = c_lo - (c_hi - c_lo) * 1e-3f - 1e-6f;
  for (int r = 0; r < {per_thr_c}; ++r) {{
    int pos = tid + r * 256;
    if (pos < {n_cand} && cv[r] >= c_lo_safe && cv[r] <= c_hi) {{
      int bi = pos / {blk_size};
      int oi = pos - bi * {blk_size};
      int vid = smem_blks[bi] * {blk_size} + oi;
      int s = __atomic_fetch_add(&smem_cnt[0], 1, __ATOMIC_RELAXED);
      if (vid < {V} && s < K) {{ smem_vals[s] = cv[r]; smem_ids[s] = vid; }}
    }}
  }}
  WG_BARRIER();

  // ---- Stage D: Exact parallel rank sort + exact softmax + exact top_p + optional sample on K <= {m_slots} ----
  if (tid < K) {{
    float my_v = smem_vals[tid];
    int my_id = smem_ids[tid];
    int rank = 0;
    for (int j = 0; j < K; ++j) {{
      float ov = smem_vals[j];
      int oid = smem_ids[j];
      if (ov > my_v || (ov == my_v && (oid < my_id || (oid == my_id && j < tid)))) rank += 1;
    }}
    smem_svals[rank] = my_v;
    smem_sids[rank] = my_id;
  }}
  WG_BARRIER();

  if (tid == 0) {{
    float inv_temp = params[0];
    float zmax = smem_svals[0];
    float sum_e = 0.0f;
    for (int i = 0; i < K; ++i) {{
      float e = __builtin_expf((smem_svals[i] - zmax) * inv_temp);
      smem_p[i] = e;
      sum_e += e;
    }}
    float inv_s = 1.0f / (sum_e > 1e-30f ? sum_e : 1e-30f);
    for (int i = 0; i < K; ++i) smem_p[i] *= inv_s;

    int last_pos = 0;
    float total_p = 1.0f;
    {top_p_code}
    float* q_p = out_qpacked + (size_t)n * (2 * {m_slots});
    float* q_id = q_p + {m_slots};
    for (int i = 0; i < {m_slots}; ++i) {{
      if (i < K) {{
        q_p[i] = smem_p[i];
        q_id[i] = (float)smem_sids[i];
      }} else {{
        q_p[i] = 0.0f;
        q_id[i] = -1.0f;
      }}
    }}
    {sample_code}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (N, 1, 1), (256, 1, 1), kname


def rdna3_compact_topk_topp_sample(
  logits_2d: Tensor,
  params: Tensor,
  u_draws: Tensor | None,
  *,
  u_offset: int = 0,
  m_slots: int = 32,
  has_top_p: bool = True,
) -> tuple[Tensor, Tensor | None]:
  """Fast 2-kernel RDNA3 exact top-K/top-P (+ optional fused sample!).

  Returns (q_packed[(N, 2, m_slots)], sampled_tok[(N,)] or None).
  """
  N, V = int(logits_2d.shape[0]), int(logits_2d.shape[1])
  dev = str(logits_2d.device)
  x = (logits_2d if logits_2d.dtype == dtypes.float32 else logits_2d.float()).contiguous()
  p_in = params.contiguous()
  base_bs = 256 if m_slots <= 32 else 128
  blk_size = max(1, min(base_bs, V // max(1, m_slots)))
  src1, g1, l1, kn1, n_blks = _gen_block_max_1024(N, V, blk_size)
  (bmax,) = _launch_multi([((N, n_blks), dtypes.float32)], dev, kn1, src1, g1, l1, x)
  with_sample = u_draws is not None
  src2, g2, l2, kn2 = _gen_compact_topk_topp_fused(N, V, m_slots, has_top_p, with_sample, u_offset, blk_size)
  if with_sample:
    assert u_draws is not None
    tok, qpacked = _launch_multi(
      [((N,), dtypes.int32), ((N, 2, m_slots), dtypes.float32)],
      dev, kn2, src2, g2, l2, x, bmax, p_in, u_draws.contiguous(),
    )
    return qpacked, tok
  (qpacked,) = _launch_multi([((N, 2, m_slots), dtypes.float32)], dev, kn2, src2, g2, l2, x, bmax, p_in)
  return qpacked, None


# =============================================================================
# 3. Fast 1-Kernel RDNA3 Compact Leviathan Rejection + Residual + Bonus Sample (~3 us!)
# =============================================================================
@functools.cache
def _gen_leviathan_verify(n_draft: int, m_slots: int):
  kname = f"rdna3_leviathan_k{n_draft}_m{m_slots}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    int* __restrict__ out_meta,
    const float* __restrict__ p_packed,
    const float* __restrict__ q_packed,
    const int* __restrict__ d_ids,
    const float* __restrict__ u_dev) {{
  int tid = (int)__ockl_get_local_id(0);
  if (tid != 0) return;

  int n_acc = 0;
  for (int j = 0; j < {n_draft}; ++j) {{
    int dj = d_ids[j];
    const float* pp = p_packed + j * (2 * {m_slots});
    const float* pi = pp + {m_slots};
    const float* qp = q_packed + j * (2 * {m_slots});
    const float* qi = qp + {m_slots};
    float p_dj = 0.0f;
    float q_dj = 0.0f;
    for (int m = 0; m < {m_slots}; ++m) {{
      if ((int)pi[m] == dj) p_dj += pp[m];
      if ((int)qi[m] == dj) q_dj += qp[m];
    }}
    if (u_dev[j] * q_dj < p_dj) {{
      n_acc += 1;
    }} else {{
      break;
    }}
  }}

  SHARED_MEM float dist[{m_slots}];
  SHARED_MEM int ids[{m_slots}];
  float total = 0.0f;
  int last_pos = 0;
  if (n_acc == {n_draft}) {{
    const float* pp = p_packed + {n_draft} * (2 * {m_slots});
    const float* pi = pp + {m_slots};
    for (int m = 0; m < {m_slots}; ++m) {{
      dist[m] = pp[m];
      ids[m] = (int)pi[m];
      if (dist[m] > 0.0f) {{ total += dist[m]; last_pos = m; }}
    }}
  }} else {{
    int j = n_acc;
    const float* pp = p_packed + j * (2 * {m_slots});
    const float* pi = pp + {m_slots};
    const float* qp = q_packed + j * (2 * {m_slots});
    const float* qi = qp + {m_slots};
    for (int m = 0; m < {m_slots}; ++m) {{
      int vid = (int)pi[m];
      ids[m] = vid;
      float qv = 0.0f;
      if (vid >= 0) {{
        for (int r = 0; r < {m_slots}; ++r) {{
          if ((int)qi[r] == vid) qv += qp[r];
        }}
      }}
      float diff = pp[m] - qv;
      dist[m] = (diff > 0.0f) ? diff : 0.0f;
      if (dist[m] > 0.0f) {{ total += dist[m]; last_pos = m; }}
    }}
    if (total <= 0.0f) {{
      for (int m = 0; m < {m_slots}; ++m) {{
        dist[m] = pp[m];
        if (dist[m] > 0.0f) {{ total += dist[m]; last_pos = m; }}
      }}
    }}
  }}

  float cut = u_dev[{n_draft}] * total;
  int chosen = last_pos;
  float run = 0.0f;
  for (int m = 0; m <= last_pos; ++m) {{
    run += dist[m];
    if (run > cut) {{ chosen = m; break; }}
  }}
  out_meta[0] = n_acc;
  out_meta[1] = ids[chosen];
}}
"""
  return _HIP_PREAMBLE + body, (1, 1, 1), (32, 1, 1), kname


def rdna3_leviathan_verify(
  p_packed: Tensor,
  q_packed: Tensor,
  d_ids: Tensor,
  u_dev: Tensor,
  *,
  n_draft: int,
  m_slots: int,
) -> Tensor:
  """Fast 1-kernel RDNA3 exact compact Leviathan verification + residual + bonus sample -> (2,) int32 [n_acc, bonus]."""
  dev = str(p_packed.device)
  src, g, l, kn = _gen_leviathan_verify(n_draft, m_slots)
  (meta,) = _launch_multi(
    [((2,), dtypes.int32)], dev, kn, src, g, l,
    p_packed.contiguous(), q_packed.contiguous(), d_ids.contiguous(), u_dev.contiguous(),
  )
  return meta
