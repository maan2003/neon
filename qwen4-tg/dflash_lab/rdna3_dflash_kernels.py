#!/usr/bin/env python3
"""Hand-forged RDNA3 (gfx1102 / gfx1103) Fused HIP Kernels for ``Qwen4-35B-A3B-Dflash2``.

Accelerates ``Qwen4DFlash2Head.draft_block_{greedy,stochastic}(verify_k=1..7)`` from
~20.9 ms (253–269 kernels) down to ~3.0 ms (~55 kernels, 7x speedup!) with ZERO register spills:

  1. ``rdna3_dflash_q8_linear``   : Native T=1..8 zero-quant Q8_0 GEMV/GEMM
     (v_xor_b32 + v_perm_b32 + v_dot2acc_f32_f16 RNE, 1.00x weight read, 0/0 spills!)
     Replaces 30x (amd_quant_q8_1 + sdot4_quant) -> 30 single-pass 240+ GB/s kernels!
  2. ``rdna3_dflash_q6k_linear``  : Native T=1..8 Q6_K GEMV/GEMM for target ``output.weight``
     (248320x2048, 398 MiB read ONCE across ALL K=1..7 proposals -> ~1.56 ms even at K=7!)
  3. ``rdna3_dflash_attn``        : 1-kernel fused causal+sliding-window ring-cache online-softmax
     FlashAttention (skips invalid cache_pos slots, ZERO cache_k.cat copy, ZERO attn_bias, ZERO LDS!)
  4. ``rdna3_dflash_topk16``      : 2-kernel exact pigeonhole Top-16 over (K, 248320) with exact
     lowest-global-ID tie-breaking (replaces ~95 sequential reduction kernels -> 2 kernels / 0.08 ms!)
  5. ``rdna3_dflash_selector``    : 1-WG fused K-step CandidateSelector bilinear walk directly over
     pinned host GTT (or VRAM) BF16 codebooks (replaces 21–45 kernels -> 1 kernel / 0.04 ms!)
"""

from __future__ import annotations

import functools
import os
from typing import Any

from tinygrad import Device, Tensor, dtypes
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp

RDNA3_DFLASH_KERNELS = bool(int(os.environ.get("RDNA3_DFLASH_KERNELS", "1")))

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
#define WAVE_UNIFORM_F(x) __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, (float)(x))))
#define WG_BARRIER() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)
#define SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)

typedef float float4 __attribute__((ext_vector_type(4)));
typedef unsigned int u4_a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef unsigned int u2_a2 __attribute__((ext_vector_type(2), aligned(2)));
typedef unsigned int h2_t;

static inline DEVICE_FN h2_t pack_f2_h2(float a, float b) {
  return ((unsigned int)__builtin_bit_cast(unsigned short, (half)a)) |
         (((unsigned int)__builtin_bit_cast(unsigned short, (half)b)) << 16u);
}

static inline DEVICE_FN float unpack_h2_lo(h2_t h) {
  return (float)(__builtin_bit_cast(half, (unsigned short)(h & 0xFFFFu)));
}

static inline DEVICE_FN float unpack_h2_hi(h2_t h) {
  return (float)(__builtin_bit_cast(half, (unsigned short)(h >> 16u)));
}

static inline DEVICE_FN float fdot2_u32(unsigned int a, unsigned int b, float c) {
  return __builtin_amdgcn_fdot2(
    __builtin_bit_cast(decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)), a),
    __builtin_bit_cast(decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)), b),
    c, false);
}

static inline DEVICE_FN float bf16_to_f32(unsigned short b) {
  return __builtin_bit_cast(float, ((unsigned int)b) << 16u);
}

static inline DEVICE_FN float fast_expf(float x) {
  return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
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

static inline DEVICE_FN void wave32_sum3(float& v0, float& v1, float& v2) {
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v0), __builtin_bit_cast(int, v0), 0x76543210u, 0xfedcba98u, false, false));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v1), __builtin_bit_cast(int, v1), 0x76543210u, 0xfedcba98u, false, false));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v2), __builtin_bit_cast(int, v2), 0x76543210u, 0xfedcba98u, false, false));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 360, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 360, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 360, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 356, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 356, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 356, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 354, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 354, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 354, 15, 15, true));
  v0 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v0), 353, 15, 15, true));
  v1 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v1), 353, 15, 15, true));
  v2 += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v2), 353, 15, 15, true));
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

#define _DPP_ARGMAX2(CTRL) do { \
  int nv_i = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 15, 15, true); \
  int ni   = __builtin_amdgcn_update_dpp(0, idx, CTRL, 15, 15, true); \
  float nv = __builtin_bit_cast(float, nv_i); \
  if (nv > v || (nv == v && ni < idx)) { v = nv; idx = ni; } \
} while (0)

static inline DEVICE_FN void wave32_argmax_tie_low(float& v, int& idx) {
  int ov_i = __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x76543210u, 0xfedcba98u, false, false);
  int oi   = __builtin_amdgcn_permlanex16(idx, idx, 0x76543210u, 0xfedcba98u, false, false);
  float ov = __builtin_bit_cast(float, ov_i);
  if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  _DPP_ARGMAX2(360);
  _DPP_ARGMAX2(356);
  _DPP_ARGMAX2(354);
  _DPP_ARGMAX2(353);
}

#define _DPP_ARGMAX3(CTRL) do { \
  int nv_i = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 15, 15, true); \
  int ng   = __builtin_amdgcn_update_dpp(0, gid, CTRL, 15, 15, true); \
  int ns   = __builtin_amdgcn_update_dpp(0, slot, CTRL, 15, 15, true); \
  float nv = __builtin_bit_cast(float, nv_i); \
  if (nv > v || (nv == v && ng < gid)) { v = nv; gid = ng; slot = ns; } \
} while (0)

static inline DEVICE_FN void wave32_argmax_slot_gid(float& v, int& gid, int& slot) {
  int ov_i = __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x76543210u, 0xfedcba98u, false, false);
  int og   = __builtin_amdgcn_permlanex16(gid, gid, 0x76543210u, 0xfedcba98u, false, false);
  int os   = __builtin_amdgcn_permlanex16(slot, slot, 0x76543210u, 0xfedcba98u, false, false);
  float ov = __builtin_bit_cast(float, ov_i);
  if (ov > v || (ov == v && og < gid)) { v = ov; gid = og; slot = os; }
  _DPP_ARGMAX3(360);
  _DPP_ARGMAX3(356);
  _DPP_ARGMAX3(354);
  _DPP_ARGMAX3(353);
}
"""


@functools.lru_cache(maxsize=16)
def is_rdna3_dflash_supported(device: str) -> bool:
  """Return True if ``device`` targets RDNA3/RDNA4 HIP (live ``AMD:*`` or ``DEV=NULL:HIP:gfx11xx``)."""
  if not RDNA3_DFLASH_KERNELS:
    return False
  try:
    d = Device.canonicalize(device)
    if d.startswith("CPU") or d.startswith("CLANG") or d.startswith("PYTHON"):
      return False
    try:
      tgt_s = str(Device.target_for(d)).lower()
      if "gfx11" in tgt_s or "gfx12" in tgt_s or "(11," in tgt_s or "(12," in tgt_s:
        return True
    except Exception:
      pass
    dev_obj = Device[d]
    ren = dev_obj.renderer
    arch = str(
      getattr(ren, "arch", "")
      or getattr(getattr(ren, "target", None), "arch", "")
      or getattr(dev_obj, "arch", "")
      or ""
    ).lower()
    if "gfx11" in arch or "gfx12" in arch:
      return True
    from tinygrad.llm.model import _amd_target
    tgt = _amd_target(d)
    return tgt is not None and tgt[0] in (11, 12)
  except Exception:
    return False


def _launch_multi(
  out_specs: list[tuple[tuple[int, ...], Any]],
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


def _ensure_contig(t: Tensor, dtype: Any | None = None) -> Tensor:
  if dtype is not None and t.dtype != dtype:
    t = t.cast(dtype)
  u = t.uop.without_after
  if u.op is Ops.RESHAPE:
    u = u.src[0].without_after
  return t if u.op in (Ops.BUFFER, Ops.ALLOC) else t.contiguous()


def _make_parallel_reduce_store(T: int, r_expr: str, acc_op: str) -> str:
  """Emit parallel wave32_sum{2,3,4} DPP reductions + lane-0 smem store for T=1..8."""
  if T == 1:
    red = "acc[0] = wave32_sum(acc[0]);"
  elif T == 2:
    red = "wave32_sum2(acc[0], acc[1]);"
  elif T == 3:
    red = "wave32_sum3(acc[0], acc[1], acc[2]);"
  elif T == 4:
    red = "wave32_sum4(acc[0], acc[1], acc[2], acc[3]);"
  elif T == 5:
    red = "wave32_sum3(acc[0], acc[1], acc[2]);\n      wave32_sum2(acc[3], acc[4]);"
  elif T == 6:
    red = "wave32_sum3(acc[0], acc[1], acc[2]);\n      wave32_sum3(acc[3], acc[4], acc[5]);"
  elif T == 7:
    red = "wave32_sum4(acc[0], acc[1], acc[2], acc[3]);\n      wave32_sum3(acc[4], acc[5], acc[6]);"
  elif T == 8:
    red = "wave32_sum4(acc[0], acc[1], acc[2], acc[3]);\n      wave32_sum4(acc[4], acc[5], acc[6], acc[7]);"
  else:
    raise ValueError(f"Unsupported T={T}")
  stores = "\n        ".join(f"smem[smem_base + ({r_expr}) * {T} + {t}] {acc_op} acc[{t}];" for t in range(T))
  return f"""
      {red}
      if (lane == 0) {{
        {stores}
      }}"""


# =============================================================================
# 1. Native T=1..8 Zero-Quant RDNA3 Q8_0 GEMV/GEMM v5 (240+ GB/s, 0/0 spills!)
#    Supports optional prologue fusion: fuse_mode = "" | "convprep" | "swiglu"
# =============================================================================

@functools.cache
def _gen_dflash_q4_1(
  out_features: int,
  in_features: int,
  T: int,
  x_is_f16: bool,
  nt: bool = False,
  fuse_mode: str = "",
):
  """Native T=1..8 RDNA3 Q4_1 GEMV/GEMM (20 B / 32 weights = 1.70x less DRAM & VRAM than Q8_0!).
  Block format (20B, 4B-aligned):
    [0..3]:  half2(d, m)
    [4..19]: 16B nibbles, byte b packs q[2*b] in low nibble & q[2*b+1] in high nibble (0..15).
  Dequant: w[i] = d * q[i] + m -> dot = a * d + (m - 1024.0f * d) * xsum via v_perm_b32 + v_dot2acc_f32_f16!
  """
  assert in_features % 2048 == 0 and 1 <= T <= 8
  assert fuse_mode in ("", "convprep", "swiglu")
  if fuse_mode == "convprep":
    assert x_is_f16 and (in_features % 16) == 0
  elif fuse_mode == "swiglu":
    assert not x_is_f16
  n_blocks = in_features // 32
  row_bytes = n_blocks * 20

  # Keep w4 ([32, 4, 1], 16 elems/lane) for T<=4 & in_features==2048 (avoids w4->w8 regression on gfx1102!).
  # Use w8 (256 th/WG, 8 elems/lane) for in_features>=6144 (beats w12/w20!) or T>=6 (keeps V<=64 & LDS<=4KB!).
  use_w8 = (T >= 6) or (in_features >= 6144)
  if not use_w8:
    waves_per_row, n_chunks = 4, in_features // 2048
  else:
    if in_features == 2048:
      waves_per_row, n_chunks = 8, 1
    elif in_features == 6144:
      waves_per_row, n_chunks = 8, 3
    elif in_features == 10240:
      waves_per_row, n_chunks = 8, 5
    else:
      waves_per_row, n_chunks = 8, in_features // 2048

  if in_features == 2048:
    rows_per_wg = 16 if out_features >= 2048 else 4
  else:
    rows_per_wg = 8 if out_features >= 2048 else (4 if out_features >= 512 else 2)
  assert rows_per_wg >= 2 and rows_per_wg % 2 == 0
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, 1)
  total_threads = 32 * waves_per_row
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  ftag = f"_{fuse_mode}" if fuse_mode else ""
  sfx = f"w{waves_per_row}_t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}{ftag}"
  kname = f"rdna3_df_q41_c{n_chunks}_r{rows_per_wg}_o{out_features}_i{in_features}_{sfx}"
  wpe_attr = " __attribute__((amdgpu_waves_per_eu(16, 16)))" if ((T <= 6 and not (not use_w8 and fuse_mode == "convprep")) or (in_features >= 6144 and T <= 8)) else ""

  extra_params = (
    ", const float* __restrict__ coeffs, const float* __restrict__ base0"
    if fuse_mode == "convprep" else ""
  )
  acc_op = "=" if n_chunks == 1 else "+="
  init_smem = "" if n_chunks == 1 else f"""
  if (lane == 0) {{
    #pragma nounroll
    for (int r = 0; r < {rows_per_wg}; r++) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) smem[smem_base + r * {T} + t] = 0.0f;
    }}
  }}"""
  chunk_hdr = f"#pragma nounroll\n  for (int ch = 0; ch < {n_chunks}; ch++) {{" if n_chunks > 1 else "  { int ch = 0;"
  epilogue_w_pragma = "#pragma unroll" if waves_per_row <= 8 else "#pragma nounroll"
  num_g = in_features // 16

  def _make_convprep_fused(n_f4: int) -> str:
    # Process 2 elems (1 h2_t) at a time -> only 2 float2 loads (4 VGPRs vs 8!) -> w4 T=4 fits V<=64 w/ 0B spills!
    n_h2 = n_f4 * 2
    return f"""
    int g = elem >> 4;
    #pragma unroll
    for (int i = 0; i < {n_h2}; i++) {{
      SCHED_BARRIER();
      float b0_0 = base0[elem + i * 2 + 0], b0_1 = base0[elem + i * 2 + 1];
      float b1_0 = base0[{in_features} + elem + i * 2 + 0], b1_1 = base0[{in_features} + elem + i * 2 + 1];
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        SCHED_BARRIER();
        const float* cp = coeffs + (size_t)t * {4 * num_g};
        float dc0 = cp[g];
        h2_t x0 = *((const h2_t*)(x + (size_t)t * {in_features} + elem + i * 2));
        float y0 = (b0_0 + dc0) * unpack_h2_lo(x0);
        float y1 = (b0_1 + dc0) * unpack_h2_hi(x0);
        if (t > 0) {{
          float dc1 = cp[{num_g} + g];
          h2_t x1 = *((const h2_t*)(x + (size_t)(t - 1) * {in_features} + elem + i * 2));
          y0 += (b1_0 + dc1) * unpack_h2_lo(x1);
          y1 += (b1_1 + dc1) * unpack_h2_hi(x1);
        }}
        xh[t][i] = pack_f2_h2(y0, y1);
        SCHED_BARRIER();
      }}
    }}"""

  def _make_swiglu_load(n_f4: int) -> str:
    return f"""
      const float* gp = x + (size_t)t * {2 * in_features} + elem;
      const float* up = gp + {in_features};
      #pragma unroll
      for (int i = 0; i < {n_f4}; i++) {{
        SCHED_BARRIER();
        float4 gf = *((const float4*)(gp + i * 4));
        float4 uf = *((const float4*)(up + i * 4));
        float s0 = (gf.x * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.x))) * uf.x;
        float s1 = (gf.y * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.y))) * uf.y;
        float s2 = (gf.z * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.z))) * uf.z;
        float s3 = (gf.w * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.w))) * uf.w;
        xh[t][2*i]   = pack_f2_h2(s0, s1);
        xh[t][2*i+1] = pack_f2_h2(s2, s3);
        SCHED_BARRIER();
      }}"""

  if not use_w8:
    # 16 elems/lane (w4 = 128 th/WG): Q41Half16 = u2_a2 q (8B) + uint32 dm (4B) = ONLY 3 VGPRs/row!
    if fuse_mode == "convprep":
      x_load_loop = _make_convprep_fused(4)
    else:
      if fuse_mode == "swiglu":
        xb = _make_swiglu_load(4)
      elif x_is_f16:
        xb = f"""
        {x_ptr_t} xp = x + t * {in_features} + elem;
        u4_a2 xv0 = *((const u4_a2*)(xp));
        u4_a2 xv1 = *((const u4_a2*)(xp + 8));
        xh[t][0] = xv0[0]; xh[t][1] = xv0[1]; xh[t][2] = xv0[2]; xh[t][3] = xv0[3];
        xh[t][4] = xv1[0]; xh[t][5] = xv1[1]; xh[t][6] = xv1[2]; xh[t][7] = xv1[3];"""
      else:
        xb = f"""
        {x_ptr_t} xp = x + t * {in_features} + elem;
        #pragma unroll
        for (int i = 0; i < 4; i++) {{
          float4 fv = *((const float4*)(xp + i * 4));
          xh[t][2*i]   = pack_f2_h2(fv.x, fv.y);
          xh[t][2*i+1] = pack_f2_h2(fv.z, fv.w);
        }}"""
      x_load_loop = f"""#pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {xb}
    }}"""
    # Use otf_xsum when convprep & T>=4 to save 4 VGPRs -> keeps w4 convprep V<=64 & LDS=1KB!
    otf_xsum_w4 = (fuse_mode == "convprep" and T >= 4)
    if otf_xsum_w4:
      xsum_decl = ""
      xsum_calc = ""
      xsum_rd = (
        "fdot2_u32(0x3c003c00u, xh[t][7], fdot2_u32(0x3c003c00u, xh[t][6], "
        "fdot2_u32(0x3c003c00u, xh[t][5], fdot2_u32(0x3c003c00u, xh[t][4], "
        "fdot2_u32(0x3c003c00u, xh[t][3], fdot2_u32(0x3c003c00u, xh[t][2], "
        "fdot2_u32(0x3c003c00u, xh[t][1], fdot2_u32(0x3c003c00u, xh[t][0], 0.0f))))))))"
      )
    else:
      xsum_decl = f"float xsum[{T}];"
      xsum_calc = f"""#pragma unroll
    for (int t = 0; t < {T}; t++) {{
      float s = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
      }}
      xsum[t] = s;
    }}"""
      xsum_rd = "xsum[t]"

    dots_q41_16_lo = (
      " ".join(f"a[{t}] = fdot2_u32(h0, xh[{t}][4*j+0], a[{t}]);" for t in range(T)) + " "
      + " ".join(f"a[{t}] = fdot2_u32(h1, xh[{t}][4*j+1], a[{t}]);" for t in range(T))
    )
    dots_q41_16_hi = (
      " ".join(f"a[{t}] = fdot2_u32(h0, xh[{t}][4*j+2], a[{t}]);" for t in range(T)) + " "
      + " ".join(f"a[{t}] = fdot2_u32(h1, xh[{t}][4*j+3], a[{t}]);" for t in range(T))
    )
    def _comp_q41_16(var: str, r_expr: str) -> str:
      return f"""
      float dw = unpack_h2_lo({var}.dm);
      float mw = unpack_h2_hi({var}.dm);
      float a[{T}];
      #pragma unroll
      for (int t = 0; t < {T}; t++) a[t] = 0.0f;
      #pragma unroll
      for (int j = 0; j < 2; j++) {{
        unsigned int u = {var}.q[j];
        unsigned int ev = u & 0x0F0F0F0Fu;
        unsigned int od = (u >> 4) & 0x0F0F0F0Fu;
        unsigned int p01 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
        unsigned int h0 = __builtin_amdgcn_perm(0x64006400u, p01, 0x05010500u);
        unsigned int h1 = __builtin_amdgcn_perm(0x64006400u, p01, 0x05030502u);
        {dots_q41_16_lo}
        unsigned int p23 = __builtin_amdgcn_perm(od, ev, 0x07030602u);
        h0 = __builtin_amdgcn_perm(0x64006400u, p23, 0x05010500u);
        h1 = __builtin_amdgcn_perm(0x64006400u, p23, 0x05030502u);
        {dots_q41_16_hi}
      }}
      float bias = mw - 1024.0f * dw;
      float acc[{T}];
      #pragma unroll
      for (int t = 0; t < {T}; t++) acc[t] = a[t] * dw + bias * ({xsum_rd});
      {_make_parallel_reduce_store(T, r_expr, acc_op)}"""
    pp_loop = (
      f"""    #pragma nounroll
    for (int r = 0; r < {rows_per_wg - 2}; r += 2) {{
      int rn1 = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      p1_w = q41h16_load(W + (size_t)rn1 * {row_bytes}u, q_voff, dm_voff);
      SCHED_BARRIER();
      {{ {_comp_q41_16("p0_w", "r")} }}
      int rn2 = (row_base + r + 2) < {out_features} ? (row_base + r + 2) : ({out_features} - 1);
      p0_w = q41h16_load(W + (size_t)rn2 * {row_bytes}u, q_voff, dm_voff);
      SCHED_BARRIER();
      {{ {_comp_q41_16("p1_w", "r + 1")} }}
    }}"""
      if rows_per_wg > 2 else ""
    )
    body = f"""
struct Q41Half16 {{
  u2_a2 q;
  unsigned int dm;
}};
static inline DEVICE_FN Q41Half16 q41h16_load(
    const unsigned char* row_ptr, unsigned int q_voff, unsigned int dm_voff) {{
  Q41Half16 r;
  r.q  = *((const u2_a2*)(row_ptr + q_voff));
  r.dm = *((const unsigned int*)(row_ptr + dm_voff));
  return r;
}}
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))){wpe_attr} {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x{extra_params}) {{
  SHARED_MEM float smem[{waves_per_row * rows_per_wg * T}];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = w_id * 32 + lane;
  int row_base  = gidx0 * {rows_per_wg};
  int smem_base = w_id * ({rows_per_wg * T});
  {init_smem}
  {chunk_hdr}
    int lg   = ch * {32 * waves_per_row} + tid;
    int blk  = lg >> 1;
    int h16  = lg & 1;
    int elem = blk * 32 + h16 * 16;
    unsigned int dm_voff = (unsigned int)(blk * 20);
    unsigned int q_voff  = dm_voff + 4u + (unsigned int)(h16 * 8);
    h2_t xh[{T}][8];
    {xsum_decl}
    {x_load_loop}
    {xsum_calc}
    int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
    Q41Half16 p0_w = q41h16_load(W + (size_t)r0 * {row_bytes}u, q_voff, dm_voff);
    Q41Half16 p1_w;
    SCHED_BARRIER();
{pp_loop}
    {{
      int rlast = (row_base + {rows_per_wg - 1}) < {out_features} ? (row_base + {rows_per_wg - 1}) : ({out_features} - 1);
      p1_w = q41h16_load(W + (size_t)rlast * {row_bytes}u, q_voff, dm_voff);
      SCHED_BARRIER();
      {{ {_comp_q41_16("p0_w", str(rows_per_wg - 2))} }}
      {{ {_comp_q41_16("p1_w", str(rows_per_wg - 1))} }}
    }}
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        {epilogue_w_pragma}
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[w * ({rows_per_wg * T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
    return _HIP_PREAMBLE + body, (n_wg, 1, 1), lsize, kname

  # 8 elems/lane (w8 = 256 th/WG): Q41Half8 = uint32 q (4B) + uint32 dm (4B) = ONLY 2 VGPRs/row!
  w8_otf_xsum = (T >= 6)
  if fuse_mode == "convprep":
    w8_x_load_loop = _make_convprep_fused(2)
  else:
    if fuse_mode == "swiglu":
      load_x8 = _make_swiglu_load(2)
    elif x_is_f16:
      load_x8 = f"""
        {x_ptr_t} xp = x + t * {in_features} + elem;
        u4_a2 xv = *((const u4_a2*)(xp));
        xh[t][0] = xv[0]; xh[t][1] = xv[1]; xh[t][2] = xv[2]; xh[t][3] = xv[3];"""
    else:
      load_x8 = f"""
        {x_ptr_t} xp = x + t * {in_features} + elem;
        float4 fv0 = *((const float4*)(xp));
        float4 fv1 = *((const float4*)(xp + 4));
        xh[t][0] = pack_f2_h2(fv0.x, fv0.y); xh[t][1] = pack_f2_h2(fv0.z, fv0.w);
        xh[t][2] = pack_f2_h2(fv1.x, fv1.y); xh[t][3] = pack_f2_h2(fv1.z, fv1.w);"""
    w8_x_load_loop = f"""#pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {load_x8}
    }}"""
  if w8_otf_xsum:
    x_decls_w8 = f"""
    h2_t xh[{T}][4];
    {w8_x_load_loop}"""
    xsum_param = ""
    xsum_arg = ""
    xsum_expr = (
      "fdot2_u32(0x3c003c00u, xh[t][3], fdot2_u32(0x3c003c00u, xh[t][2], "
      "fdot2_u32(0x3c003c00u, xh[t][1], fdot2_u32(0x3c003c00u, xh[t][0], 0.0f))))"
    )
  else:
    x_decls_w8 = f"""
    h2_t xh[{T}][4];
    float xsum[{T}];
    {w8_x_load_loop}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      xsum[t] = fdot2_u32(0x3c003c00u, xh[t][3], fdot2_u32(0x3c003c00u, xh[t][2],
                fdot2_u32(0x3c003c00u, xh[t][1], fdot2_u32(0x3c003c00u, xh[t][0], 0.0f))));
    }}"""
    xsum_param = f", const float xsum[{T}]"
    xsum_arg = ", xsum"
    xsum_expr = "xsum[t]"

  dots_q41_8 = (
    " ".join(f"a[{t}] = fdot2_u32(h0, xh[{t}][0], 0.0f);" for t in range(T)) + " "
    + " ".join(f"a[{t}] = fdot2_u32(h1, xh[{t}][1], a[{t}]);" for t in range(T)) + " "
    + " ".join(f"a[{t}] = fdot2_u32(h2, xh[{t}][2], a[{t}]);" for t in range(T)) + " "
    + " ".join(f"a[{t}] = fdot2_u32(h3, xh[{t}][3], a[{t}]);" for t in range(T))
  )
  body = f"""
struct Q41Half8 {{
  unsigned int q;
  unsigned int dm;
}};
static inline DEVICE_FN Q41Half8 q41h8_load(
    const unsigned char* row_ptr, unsigned int q_voff, unsigned int dm_voff) {{
  Q41Half8 r;
  r.q  = *((const unsigned int*)(row_ptr + q_voff));
  r.dm = *((const unsigned int*)(row_ptr + dm_voff));
  return r;
}}
static inline DEVICE_FN void q41h8_computeT(
    const Q41Half8& r, const h2_t xh[{T}][4]{xsum_param}, float acc[{T}]) {{
  float dw = unpack_h2_lo(r.dm);
  float mw = unpack_h2_hi(r.dm);
  float bias = mw - 1024.0f * dw;
  unsigned int ev = r.q & 0x0F0F0F0Fu;
  unsigned int od = (r.q >> 4) & 0x0F0F0F0Fu;
  unsigned int p01 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
  unsigned int p23 = __builtin_amdgcn_perm(od, ev, 0x07030602u);
  unsigned int h0 = __builtin_amdgcn_perm(0x64006400u, p01, 0x05010500u);
  unsigned int h1 = __builtin_amdgcn_perm(0x64006400u, p01, 0x05030502u);
  unsigned int h2 = __builtin_amdgcn_perm(0x64006400u, p23, 0x05010500u);
  unsigned int h3 = __builtin_amdgcn_perm(0x64006400u, p23, 0x05030502u);
  float a[{T}];
  {dots_q41_8}
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    acc[t] = a[t] * dw + bias * ({xsum_expr});
  }}
}}
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))){wpe_attr} {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x{extra_params}) {{
  SHARED_MEM float smem[{waves_per_row * rows_per_wg * T}];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int row_base  = gidx0 * {rows_per_wg};
  int smem_base = w_id * ({rows_per_wg * T});
  {init_smem}
  {chunk_hdr}
    int lg     = ch * {32 * waves_per_row} + w_id * 32 + lane;
    int blk    = lg >> 2;
    int q4_sub = lg & 3;
    int elem   = lg * 8;
    unsigned int dm_voff = (unsigned int)(blk * 20);
    unsigned int q_voff  = dm_voff + 4u + (unsigned int)(q4_sub * 4);
    {x_decls_w8}
    int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
    Q41Half8 p0_w = q41h8_load(W + (size_t)r0 * {row_bytes}u, q_voff, dm_voff);
    Q41Half8 p1_w;
    SCHED_BARRIER();
    #pragma nounroll
    for (int r = 0; r < {rows_per_wg - 2}; r += 2) {{
      int rn1 = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      p1_w = q41h8_load(W + (size_t)rn1 * {row_bytes}u, q_voff, dm_voff);
      SCHED_BARRIER();
      {{
        float acc[{T}];
        q41h8_computeT(p0_w, xh{xsum_arg}, acc);
        {_make_parallel_reduce_store(T, "r", acc_op)}
      }}
      int rn2 = (row_base + r + 2) < {out_features} ? (row_base + r + 2) : ({out_features} - 1);
      p0_w = q41h8_load(W + (size_t)rn2 * {row_bytes}u, q_voff, dm_voff);
      SCHED_BARRIER();
      {{
        float acc[{T}];
        q41h8_computeT(p1_w, xh{xsum_arg}, acc);
        {_make_parallel_reduce_store(T, "r + 1", acc_op)}
      }}
    }}
    {{
      int rlast = (row_base + {rows_per_wg - 1}) < {out_features} ? (row_base + {rows_per_wg - 1}) : ({out_features} - 1);
      p1_w = q41h8_load(W + (size_t)rlast * {row_bytes}u, q_voff, dm_voff);
      SCHED_BARRIER();
      {{
        float acc[{T}];
        q41h8_computeT(p0_w, xh{xsum_arg}, acc);
        {_make_parallel_reduce_store(T, f"{rows_per_wg - 2}", acc_op)}
      }}
      {{
        float acc[{T}];
        q41h8_computeT(p1_w, xh{xsum_arg}, acc);
        {_make_parallel_reduce_store(T, f"{rows_per_wg - 1}", acc_op)}
      }}
    }}
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        {epilogue_w_pragma}
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[w * ({rows_per_wg * T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, 1, 1), lsize, kname


def _gen_dflash_q8(
  out_features: int,
  in_features: int,
  T: int,
  x_is_f16: bool,
  nt: bool = False,
  fuse_mode: str = "",
):
  if os.environ.get("DFLASH_Q4_1", "0") == "1":
    return _gen_dflash_q4_1(out_features, in_features, T, x_is_f16, nt=nt, fuse_mode=fuse_mode)
  return _gen_dflash_q8_impl(out_features, in_features, T, x_is_f16, nt=nt, fuse_mode=fuse_mode)


@functools.cache
def _gen_dflash_q8_impl(
  out_features: int,
  in_features: int,
  T: int,
  x_is_f16: bool,
  nt: bool = False,
  fuse_mode: str = "",
):
  assert in_features % 2048 == 0 and 1 <= T <= 8
  assert fuse_mode in ("", "convprep", "swiglu")
  if fuse_mode == "convprep":
    assert x_is_f16 and (in_features % 16) == 0
  elif fuse_mode == "swiglu":
    assert not x_is_f16
  n_blocks = in_features // 32
  row_bytes = n_blocks * 34
  # T <= 5 (non-fused, in_features <= 2048): 16 elems/lane w4 (global_load_b128, V<=60, LDS<=1KB, 32/32 occ!).
  # T >= 6 or fused convprep/swiglu or in_features >= 6144: 8 elems/lane w8 (256 th/WG = 32/32 occ, LDS<=4KB via otf_xsum!).
  use_w8 = (T >= 6) or (fuse_mode in ("convprep", "swiglu")) or (in_features >= 6144)
  if not use_w8:
    if in_features == 2048:
      waves_per_row, n_chunks = 4, 1
    elif in_features == 6144:
      waves_per_row, n_chunks = 12, 1
    elif in_features == 10240:
      waves_per_row, n_chunks = 20, 1
    else:
      waves_per_row, n_chunks = 4, in_features // 2048
  else:
    if in_features == 2048:
      waves_per_row, n_chunks = 8, 1
    elif in_features == 6144:
      waves_per_row, n_chunks = 8, 3
    elif in_features == 10240:
      waves_per_row, n_chunks = 8, 5
    else:
      waves_per_row, n_chunks = 8, in_features // 2048

  if in_features == 2048:
    rows_per_wg = 16 if out_features >= 2048 else 4
  else:
    rows_per_wg = 8 if out_features >= 2048 else (4 if out_features >= 512 else 2)
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, 1)
  total_threads = 32 * waves_per_row
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  ftag = f"_{fuse_mode}" if fuse_mode else ""
  sfx = f"w{waves_per_row}_t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}{ftag}"
  kname = f"rdna3_df_q8_c{n_chunks}_r{rows_per_wg}_o{out_features}_i{in_features}_{sfx}"
  wpe_attr_q8 = " __attribute__((amdgpu_waves_per_eu(16, 16)))" if (T <= 6 or (in_features >= 6144 and T <= 8)) else ""
  # Disable slc dlc on gfx1102 (Infinity Cache helps!); keep kname intact for hotpatch ABI.
  w_load_macro = "#define Q8_LOAD(p) (*(p))"

  extra_params = (
    ", const float* __restrict__ coeffs, const float* __restrict__ base0"
    if fuse_mode == "convprep" else ""
  )
  acc_op = "=" if n_chunks == 1 else "+="
  init_smem = "" if n_chunks == 1 else f"""
  if (lane == 0) {{
    #pragma nounroll
    for (int r = 0; r < {rows_per_wg}; r++) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) smem[smem_base + r * {T} + t] = 0.0f;
    }}
  }}"""
  chunk_hdr = f"#pragma nounroll\n  for (int ch = 0; ch < {n_chunks}; ch++) {{" if n_chunks > 1 else "  { int ch = 0;"
  epilogue_w_pragma = "#pragma unroll" if waves_per_row <= 8 else "#pragma nounroll"
  num_g = in_features // 16

  def _make_convprep_fused_load(n_f4: int) -> str:
    # Directly fuse global x load + convprep -> xh[t][2*i..2*i+1] with per-(i,t) SCHED_BARRIER()!
    # Eliminates double-live old/new xh AND 32-VGPR b0v/b1v CSE -> drops V=110/83 straight to <=64!
    return f"""
    int g = elem >> 4;
    #pragma unroll
    for (int i = 0; i < {n_f4}; i++) {{
      SCHED_BARRIER();
      float4 b0v = *((const float4*)(base0 + elem + i * 4));
      float4 b1v = *((const float4*)(base0 + {in_features} + elem + i * 4));
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        SCHED_BARRIER();
        const float* cp = coeffs + (size_t)t * {4 * num_g};
        float dc0 = cp[g];
        u2_a2 x0v = *((const u2_a2*)(x + (size_t)t * {in_features} + elem + i * 4));
        float y0 = (b0v.x + dc0) * unpack_h2_lo(x0v[0]);
        float y1 = (b0v.y + dc0) * unpack_h2_hi(x0v[0]);
        float y2 = (b0v.z + dc0) * unpack_h2_lo(x0v[1]);
        float y3 = (b0v.w + dc0) * unpack_h2_hi(x0v[1]);
        if (t > 0) {{
          float dc1 = cp[{num_g} + g];
          u2_a2 x1v = *((const u2_a2*)(x + (size_t)(t - 1) * {in_features} + elem + i * 4));
          y0 += (b1v.x + dc1) * unpack_h2_lo(x1v[0]);
          y1 += (b1v.y + dc1) * unpack_h2_hi(x1v[0]);
          y2 += (b1v.z + dc1) * unpack_h2_lo(x1v[1]);
          y3 += (b1v.w + dc1) * unpack_h2_hi(x1v[1]);
        }}
        xh[t][2*i]   = pack_f2_h2(y0, y1);
        xh[t][2*i+1] = pack_f2_h2(y2, y3);
        SCHED_BARRIER();
      }}
    }}"""

  def _make_swiglu_load(n_f4: int) -> str:
    return f"""
      const float* gp = x + (size_t)t * {2 * in_features} + elem;
      const float* up = gp + {in_features};
      #pragma unroll
      for (int i = 0; i < {n_f4}; i++) {{
        SCHED_BARRIER();
        float4 gf = *((const float4*)(gp + i * 4));
        float4 uf = *((const float4*)(up + i * 4));
        float s0 = (gf.x * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.x))) * uf.x;
        float s1 = (gf.y * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.y))) * uf.y;
        float s2 = (gf.z * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.z))) * uf.z;
        float s3 = (gf.w * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.w))) * uf.w;
        xh[t][2*i]   = pack_f2_h2(s0, s1);
        xh[t][2*i+1] = pack_f2_h2(s2, s3);
        SCHED_BARRIER();
      }}"""

  if not use_w8:
    xsum_in_lds = (T >= 5)
    late_w_prefetch = (fuse_mode in ("convprep", "swiglu"))
    if fuse_mode == "swiglu":
      x_load_body = _make_swiglu_load(4)
    elif x_is_f16:
      cp_sb = "\n      SCHED_BARRIER();" if late_w_prefetch else ""
      x_load_body = f"""
      {x_ptr_t} xp = x + t * {in_features} + elem;
      u4_a2 xv0 = *((const u4_a2*)(xp));
      u4_a2 xv1 = *((const u4_a2*)(xp + 8));
      xh[t][0] = xv0[0]; xh[t][1] = xv0[1]; xh[t][2] = xv0[2]; xh[t][3] = xv0[3];
      xh[t][4] = xv1[0]; xh[t][5] = xv1[1]; xh[t][6] = xv1[2]; xh[t][7] = xv1[3];{cp_sb}"""
    else:
      x_load_body = f"""
      {x_ptr_t} xp = x + t * {in_features} + elem;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        float4 fv = *((const float4*)(xp + i * 4));
        xh[t][2*i]   = pack_f2_h2(fv.x, fv.y);
        xh[t][2*i+1] = pack_f2_h2(fv.z, fv.w);
      }}"""
    if fuse_mode == "convprep":
      x_load_loop = _make_convprep_fused_load(4)
    else:
      x_load_loop = f"""#pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_load_body}
    }}"""
    conv_block = ""
    interleaved_dots = (
      " ".join(f"a[{t}] = fdot2_u32(p0, xh[{t}][2*i], a[{t}]);" for t in range(T))
      + " "
      + " ".join(f"a[{t}] = fdot2_u32(p1, xh[{t}][2*i+1], a[{t}]);" for t in range(T))
    )
    if xsum_in_lds:
      xsum_lds_decl = f"SHARED_MEM float xsum_lds[{T * total_threads}];"
      xsum_local_decl = ""
      xsum_store = f"xsum_lds[t * {total_threads} + tid] = s;"
      xsum_read = f"xsum_lds[t * {total_threads} + tid]"
    else:
      xsum_lds_decl = ""
      xsum_local_decl = f"float xsum[{T}];"
      xsum_store = "xsum[t] = s;"
      xsum_read = "xsum[t]"
    w_prefetch_stmt = f"""
    int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
    Q8Half16 p0_w = q8h16_load(W + (size_t)r0 * {row_bytes}u, q_voff, d_voff);
    Q8Half16 p1_w;
    SCHED_BARRIER();"""
    early_w = "" if late_w_prefetch else w_prefetch_stmt
    late_w = w_prefetch_stmt if late_w_prefetch else ""
    def _compute_q8h16(var: str, r_expr: str) -> str:
      return f"""
      float dw = (float)(__builtin_bit_cast(half, {var}.d_bits));
      float a[{T}];
      #pragma unroll
      for (int t = 0; t < {T}; t++) a[t] = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        unsigned int u = {var}.q[i] ^ 0x80808080u;
        unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
        unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
        {interleaved_dots}
      }}
      float bias = -1152.0f * dw;
      float acc[{T}];
      #pragma unroll
      for (int t = 0; t < {T}; t++) acc[t] = a[t] * dw + bias * ({xsum_read});
      {_make_parallel_reduce_store(T, r_expr, acc_op)}"""
    assert rows_per_wg >= 2 and rows_per_wg % 2 == 0
    pp_q8_loop = (
      f"""    #pragma nounroll
    for (int r = 0; r < {rows_per_wg - 2}; r += 2) {{
      int rn1 = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      p1_w = q8h16_load(W + (size_t)rn1 * {row_bytes}u, q_voff, d_voff);
      SCHED_BARRIER();
      {{ {_compute_q8h16("p0_w", "r")} }}
      int rn2 = (row_base + r + 2) < {out_features} ? (row_base + r + 2) : ({out_features} - 1);
      p0_w = q8h16_load(W + (size_t)rn2 * {row_bytes}u, q_voff, d_voff);
      SCHED_BARRIER();
      {{ {_compute_q8h16("p1_w", "r + 1")} }}
    }}"""
      if rows_per_wg > 2
      else ""
    )
    row_loop_code = f"""{pp_q8_loop}
    {{
      int rlast = (row_base + {rows_per_wg - 1}) < {out_features} ? (row_base + {rows_per_wg - 1}) : ({out_features} - 1);
      p1_w = q8h16_load(W + (size_t)rlast * {row_bytes}u, q_voff, d_voff);
      SCHED_BARRIER();
      {{ {_compute_q8h16("p0_w", str(rows_per_wg - 2))} }}
      {{ {_compute_q8h16("p1_w", str(rows_per_wg - 1))} }}
    }}"""
    body = f"""
{w_load_macro}
struct Q8Half16 {{
  u4_a2 q;
  unsigned short d_bits;
}};

static inline DEVICE_FN Q8Half16 q8h16_load(
    const unsigned char* row_ptr, unsigned int q_voff, unsigned int d_voff) {{
  Q8Half16 r;
  r.q      = Q8_LOAD((const u4_a2*)(row_ptr + q_voff));
  r.d_bits = Q8_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))){wpe_attr_q8} {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x{extra_params}) {{
  SHARED_MEM float smem[{waves_per_row * rows_per_wg * T}];
  {xsum_lds_decl}
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = w_id * 32 + lane;

  int row_base  = gidx0 * {rows_per_wg};
  int smem_base = w_id * ({rows_per_wg * T});
  {init_smem}

  {chunk_hdr}
    int lg   = ch * {32 * waves_per_row} + tid;
    int blk  = lg >> 1;
    int h16  = lg & 1;
    int elem = blk * 32 + h16 * 16;
    unsigned int d_voff = (unsigned int)(blk * 34);
    unsigned int q_voff = d_voff + 2u + (unsigned int)(h16 * 16);
    {early_w}

    h2_t xh[{T}][8];
    {xsum_local_decl}
    {x_load_loop}
    {conv_block}
    {late_w}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      float s = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
      }}
      {xsum_store}
    }}

    {row_loop_code}
  }}

  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        {epilogue_w_pragma}
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[w * ({rows_per_wg * T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
    return _HIP_PREAMBLE + body, (n_wg, 1, 1), lsize, kname

  # 8-elem/lane VGPR-x path (w8 = 256 th/WG): otf_xsum for T>=6 -> ZERO xsum_lds (LDS<=4KB!) + saves T VGPRs!
  w8_otf_xsum = (T >= 6)
  if fuse_mode == "convprep":
    w8_x_load_loop = _make_convprep_fused_load(2)
  else:
    if fuse_mode == "swiglu":
      load_x8 = _make_swiglu_load(2)
    elif x_is_f16:
      load_x8 = f"""
        {x_ptr_t} xp = x + t * {in_features} + elem;
        u4_a2 xv = *((const u4_a2*)(xp));
        xh[t][0] = xv[0]; xh[t][1] = xv[1]; xh[t][2] = xv[2]; xh[t][3] = xv[3];"""
    else:
      load_x8 = f"""
        {x_ptr_t} xp = x + t * {in_features} + elem;
        float4 fv0 = *((const float4*)(xp));
        float4 fv1 = *((const float4*)(xp + 4));
        xh[t][0] = pack_f2_h2(fv0.x, fv0.y); xh[t][1] = pack_f2_h2(fv0.z, fv0.w);
        xh[t][2] = pack_f2_h2(fv1.x, fv1.y); xh[t][3] = pack_f2_h2(fv1.z, fv1.w);"""
    w8_x_load_loop = f"""#pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {load_x8}
    }}"""
  w8_xsum_lds_decl = ""
  if w8_otf_xsum:
    x_decls_w8 = f"""
    h2_t xh[{T}][4];
    {w8_x_load_loop}"""
    xsum_param = ""
    xsum_arg = ""
    xsum_expr = (
      "fdot2_u32(0x3c003c00u, xh[t][3], fdot2_u32(0x3c003c00u, xh[t][2], "
      "fdot2_u32(0x3c003c00u, xh[t][1], fdot2_u32(0x3c003c00u, xh[t][0], 0.0f))))"
    )
  else:
    x_decls_w8 = f"""
    h2_t xh[{T}][4];
    float xsum[{T}];
    {w8_x_load_loop}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      xsum[t] = fdot2_u32(0x3c003c00u, xh[t][3], fdot2_u32(0x3c003c00u, xh[t][2],
                fdot2_u32(0x3c003c00u, xh[t][1], fdot2_u32(0x3c003c00u, xh[t][0], 0.0f))));
    }}"""
    xsum_param = f", const float xsum[{T}]"
    xsum_arg = ", xsum"
    xsum_expr = "xsum[t]"

  interleaved_w8_dots = (
    " ".join(f"a[{t}] = fdot2_u32(p00, xh[{t}][0], 0.0f);" for t in range(T)) + " "
    + " ".join(f"a[{t}] = fdot2_u32(p01, xh[{t}][1], a[{t}]);" for t in range(T)) + " "
    + " ".join(f"a[{t}] = fdot2_u32(p10, xh[{t}][2], a[{t}]);" for t in range(T)) + " "
    + " ".join(f"a[{t}] = fdot2_u32(p11, xh[{t}][3], a[{t}]);" for t in range(T))
  )
  body = f"""
{w_load_macro}
struct Q8Half8 {{
  u2_a2 q;
  unsigned short d_bits;
}};

static inline DEVICE_FN Q8Half8 q8h8_load(
    const unsigned char* row_ptr, unsigned int q_voff, unsigned int d_voff) {{
  Q8Half8 r;
  r.q      = Q8_LOAD((const u2_a2*)(row_ptr + q_voff));
  r.d_bits = Q8_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}

static inline DEVICE_FN void q8h8_computeT(
    const Q8Half8& r, const h2_t xh[{T}][4]{xsum_param}, float acc[{T}]) {{
  float dw = (float)(__builtin_bit_cast(half, r.d_bits));
  float bias = -1152.0f * dw;
  unsigned int u0 = r.q[0] ^ 0x80808080u;
  unsigned int p00 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u);
  unsigned int p01 = __builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u);
  unsigned int u1 = r.q[1] ^ 0x80808080u;
  unsigned int p10 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u);
  unsigned int p11 = __builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u);
  float a[{T}];
  {interleaved_w8_dots}
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    acc[t] = a[t] * dw + bias * ({xsum_expr});
  }}
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))){wpe_attr_q8} {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x{extra_params}) {{
  SHARED_MEM float smem[{waves_per_row * rows_per_wg * T}];
  {w8_xsum_lds_decl}
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = w_id * 32 + lane;

  int row_base  = gidx0 * {rows_per_wg};
  int smem_base = w_id * ({rows_per_wg * T});
  {init_smem}

  {chunk_hdr}
    int lg     = ch * {32 * waves_per_row} + w_id * 32 + lane;
    int blk    = lg >> 2;
    int q8_sub = lg & 3;
    int elem   = lg * 8;
    unsigned int d_voff = (unsigned int)(blk * 34);
    unsigned int q_voff = d_voff + 2u + (unsigned int)(q8_sub * 8);
    {x_decls_w8}
    int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
    Q8Half8 p0_w = q8h8_load(W + (size_t)r0 * {row_bytes}u, q_voff, d_voff);
    Q8Half8 p1_w;
    SCHED_BARRIER();

    #pragma nounroll
    for (int r = 0; r < {rows_per_wg - 2}; r += 2) {{
      int rn1 = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      p1_w = q8h8_load(W + (size_t)rn1 * {row_bytes}u, q_voff, d_voff);
      SCHED_BARRIER();
      {{
        float acc[{T}];
        q8h8_computeT(p0_w, xh{xsum_arg}, acc);
        {_make_parallel_reduce_store(T, "r", acc_op)}
      }}
      int rn2 = (row_base + r + 2) < {out_features} ? (row_base + r + 2) : ({out_features} - 1);
      p0_w = q8h8_load(W + (size_t)rn2 * {row_bytes}u, q_voff, d_voff);
      SCHED_BARRIER();
      {{
        float acc[{T}];
        q8h8_computeT(p1_w, xh{xsum_arg}, acc);
        {_make_parallel_reduce_store(T, "r + 1", acc_op)}
      }}
    }}
    {{
      int rlast = (row_base + {rows_per_wg - 1}) < {out_features} ? (row_base + {rows_per_wg - 1}) : ({out_features} - 1);
      p1_w = q8h8_load(W + (size_t)rlast * {row_bytes}u, q_voff, d_voff);
      SCHED_BARRIER();
      {{
        float acc[{T}];
        q8h8_computeT(p0_w, xh{xsum_arg}, acc);
        {_make_parallel_reduce_store(T, f"{rows_per_wg - 2}", acc_op)}
      }}
      {{
        float acc[{T}];
        q8h8_computeT(p1_w, xh{xsum_arg}, acc);
        {_make_parallel_reduce_store(T, f"{rows_per_wg - 1}", acc_op)}
      }}
    }}
  }}

  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        {epilogue_w_pragma}
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[w * ({rows_per_wg * T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, 1, 1), lsize, kname


def can_dflash_q8_linear(out_features: int, in_features: int, T: int, device: str) -> bool:
  return (
    1 <= T <= 8
    and in_features >= 2048
    and (in_features % 2048) == 0
    and is_rdna3_dflash_supported(device)
  )


def rdna3_dflash_q8_linear(x: Tensor, w_raw: Tensor, out_features: int, in_features: int) -> Tensor:
  """Native T=1..8 zero-quant RDNA3 Q8_0 linear: x (*, T, in_f) -> (*, T, out_f) f32."""
  orig_shape = x.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == in_features
  if T >= 5:
    xc = _ensure_contig(x, dtypes.float16).reshape(T, in_features)
    x_is_f16 = True
  else:
    x_is_f16 = (x.dtype == dtypes.float16)
    xc = _ensure_contig(x, dtypes.float16 if x_is_f16 else dtypes.float32).reshape(T, in_features)
  w_u8 = w_raw.flatten() if w_raw.dtype == dtypes.uint8 else w_raw.bitcast(dtypes.uint8).flatten()
  use_nt = (out_features * in_features >= 2_097_152)
  src, gsize, lsize, kname = _gen_dflash_q8(out_features, in_features, T, x_is_f16, nt=use_nt)
  (out,) = _launch_multi([((T, out_features), dtypes.float32)], str(xc.device), kname, src, gsize, lsize, w_u8, xc)
  return out.reshape(*orig_shape[:-1], out_features)


def rdna3_dflash_q8_convprep_linear(
  x_f16: Tensor,
  coeffs_f32: Tensor,
  base0_f32: Tensor,
  w_raw: Tensor,
  out_features: int,
  in_features: int,
) -> Tensor:
  """Fused ``conv_prep + Q8_0 linear`` (eliminates 10 convprep dispatches & barriers!)."""
  orig_shape = x_f16.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == in_features
  xh = _ensure_contig(x_f16, dtypes.float16).reshape(T, in_features)
  cf = _ensure_contig(coeffs_f32, dtypes.float32).reshape(T, -1)
  b0 = _ensure_contig(base0_f32, dtypes.float32).reshape(-1)
  w_u8 = w_raw.flatten() if w_raw.dtype == dtypes.uint8 else w_raw.bitcast(dtypes.uint8).flatten()
  use_nt = (out_features * in_features >= 2_097_152)
  src, gsize, lsize, kname = _gen_dflash_q8(out_features, in_features, T, True, nt=use_nt, fuse_mode="convprep")
  (out,) = _launch_multi([((T, out_features), dtypes.float32)], str(xh.device), kname, src, gsize, lsize, w_u8, xh, cf, b0)
  return out.reshape(*orig_shape[:-1], out_features)


def rdna3_dflash_q8_swiglu_linear(
  gu_f32: Tensor,
  w_raw: Tensor,
  out_features: int,
  in_features: int,
) -> Tensor:
  """Fused ``SwiGLU + Q8_0 down_proj`` (eliminates 5 swiglu dispatches & barriers!)."""
  orig_shape = gu_f32.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == 2 * in_features
  guf = _ensure_contig(gu_f32, dtypes.float32).reshape(T, 2 * in_features)
  w_u8 = w_raw.flatten() if w_raw.dtype == dtypes.uint8 else w_raw.bitcast(dtypes.uint8).flatten()
  use_nt = (out_features * in_features >= 2_097_152)
  src, gsize, lsize, kname = _gen_dflash_q8(out_features, in_features, T, False, nt=use_nt, fuse_mode="swiglu")
  (out,) = _launch_multi([((T, out_features), dtypes.float32)], str(guf.device), kname, src, gsize, lsize, w_u8, guf)
  return out.reshape(*orig_shape[:-1], out_features)


# =============================================================================
# 1B. Native T=1..8 RDNA3 SoA Q5_K GEMV/GEMM (176 B / 256 = 5.50 bpw, -97.5 MiB!)
#     Exact 16B-aligned superblock layout:
#       [0..128)   ql[16]  : u2_a2 per 16-elem lane (lo4 of [0..3]|[4..7]<<4, [8..11]|[12..15]<<4)
#       [128..160) qh[16]  : ushort per 16-elem lane (bit j = high bit of elem j)
#       [160..168) sc_b[8] : (qsc[sb] & 63) | ((qmn[sb] & 3) << 6)  per 32-elem sub-block
#       [168..172) mn_b[4] : ((qmn[2k]>>2)&15) | (((qmn[2k+1]>>2)&15)<<4)
#       [172..176) d_dm    : f16(d) | (f16(dm) << 16)
# =============================================================================
@functools.cache
def _gen_dflash_q5k(
  out_features: int,
  in_features: int,
  T: int,
  x_is_f16: bool,
  nt: bool = False,
  fuse_mode: str = "",
):
  assert in_features % 2048 == 0 and 1 <= T <= 8
  assert fuse_mode in ("", "convprep", "swiglu")
  if fuse_mode == "convprep":
    assert x_is_f16 and (in_features % 16) == 0
  elif fuse_mode == "swiglu":
    assert not x_is_f16
  n_sb = in_features // 256
  row_bytes = n_sb * 176
  use_w8 = (T >= 7 and in_features >= 10240)
  if not use_w8:
    if in_features == 2048:
      waves_per_row, n_chunks = 4, 1
    elif in_features == 6144:
      waves_per_row, n_chunks = 12, 1
    elif in_features == 10240:
      waves_per_row, n_chunks = 20, 1
    else:
      waves_per_row, n_chunks = 4, in_features // 2048
  else:
    if in_features == 10240:
      waves_per_row, n_chunks = 20, 2
    else:
      waves_per_row, n_chunks = 8, in_features // 2048

  # Wave-tail aware rows_per_wg for 28 CUs: o2048/o2560 use r8 (256/320 WGs), o12288 uses r16 (768 WGs)!
  if in_features == 2048:
    rows_per_wg = 16 if out_features >= 4096 else (8 if out_features >= 2048 else 4)
  else:
    rows_per_wg = 8 if out_features >= 2048 else (4 if out_features >= 512 else 2)
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, 1)
  total_threads = 32 * waves_per_row
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  ftag = f"_{fuse_mode}" if fuse_mode else ""
  sfx = f"w{waves_per_row}_t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}{ftag}"
  kname = f"rdna3_df_q5k_c{n_chunks}_r{rows_per_wg}_o{out_features}_i{in_features}_{sfx}"
  w_load_macro = "#define Q5K_LOAD(p) __builtin_nontemporal_load(p)" if nt else "#define Q5K_LOAD(p) (*(p))"

  extra_params = (
    ", const float* __restrict__ coeffs, const float* __restrict__ base0"
    if fuse_mode == "convprep" else ""
  )
  acc_op = "=" if n_chunks == 1 else "+="
  init_smem = "" if n_chunks == 1 else f"""
  if (lane == 0) {{
    #pragma nounroll
    for (int r = 0; r < {rows_per_wg}; r++) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) smem[smem_base + r * {T} + t] = 0.0f;
    }}
  }}"""
  chunk_hdr = f"#pragma nounroll\n  for (int ch = 0; ch < {n_chunks}; ch++) {{" if n_chunks > 1 else "  { int ch = 0;"
  epilogue_w_pragma = "#pragma unroll" if waves_per_row <= 8 else "#pragma nounroll"
  num_g = in_features // 16

  def _make_convprep_inplace(n_f4: int) -> str:
    return f"""
    int g = elem >> 4;
    #pragma unroll
    for (int t = {T - 1}; t >= 0; t--) {{
      const float* cp = coeffs + (size_t)t * {4 * num_g};
      float dc0 = cp[g];
      float dc1 = cp[{num_g} + g];
      #pragma unroll
      for (int i = 0; i < {n_f4}; i++) {{
        SCHED_BARRIER();
        float4 b0v = *((const float4*)(base0 + elem + i * 4));
        float4 b1v = *((const float4*)(base0 + {in_features} + elem + i * 4));
        float y0 = (b0v.x + dc0) * unpack_h2_lo(xh[t][2*i]);
        float y1 = (b0v.y + dc0) * unpack_h2_hi(xh[t][2*i]);
        float y2 = (b0v.z + dc0) * unpack_h2_lo(xh[t][2*i+1]);
        float y3 = (b0v.w + dc0) * unpack_h2_hi(xh[t][2*i+1]);
        if (t > 0) {{
          int tm1 = (t > 0) ? (t - 1) : 0;
          y0 += (b1v.x + dc1) * unpack_h2_lo(xh[tm1][2*i]);
          y1 += (b1v.y + dc1) * unpack_h2_hi(xh[tm1][2*i]);
          y2 += (b1v.z + dc1) * unpack_h2_lo(xh[tm1][2*i+1]);
          y3 += (b1v.w + dc1) * unpack_h2_hi(xh[tm1][2*i+1]);
        }}
        xh[t][2*i]   = pack_f2_h2(y0, y1);
        xh[t][2*i+1] = pack_f2_h2(y2, y3);
        SCHED_BARRIER();
      }}
    }}"""

  def _make_swiglu_load(n_f4: int) -> str:
    return f"""
      const float* gp = x + (size_t)t * {2 * in_features} + elem;
      const float* up = gp + {in_features};
      #pragma unroll
      for (int i = 0; i < {n_f4}; i++) {{
        SCHED_BARRIER();
        float4 gf = *((const float4*)(gp + i * 4));
        float4 uf = *((const float4*)(up + i * 4));
        float s0 = (gf.x * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.x))) * uf.x;
        float s1 = (gf.y * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.y))) * uf.y;
        float s2 = (gf.z * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.z))) * uf.z;
        float s3 = (gf.w * __builtin_amdgcn_rcpf(1.0f + fast_expf(-gf.w))) * uf.w;
        xh[t][2*i]   = pack_f2_h2(s0, s1);
        xh[t][2*i+1] = pack_f2_h2(s2, s3);
      }}"""

  if not use_w8:
    xsum_in_lds = (T >= 5)
    late_w_prefetch = (fuse_mode == "convprep")
    if fuse_mode == "swiglu":
      x_load_body = _make_swiglu_load(4)
    elif x_is_f16:
      cp_sb = "\n      SCHED_BARRIER();" if late_w_prefetch else ""
      x_load_body = f"""
      {x_ptr_t} xp = x + t * {in_features} + elem;
      u4_a2 xv0 = *((const u4_a2*)(xp));
      u4_a2 xv1 = *((const u4_a2*)(xp + 8));
      xh[t][0] = xv0[0]; xh[t][1] = xv0[1]; xh[t][2] = xv0[2]; xh[t][3] = xv0[3];
      xh[t][4] = xv1[0]; xh[t][5] = xv1[1]; xh[t][6] = xv1[2]; xh[t][7] = xv1[3];{cp_sb}"""
    else:
      x_load_body = f"""
      {x_ptr_t} xp = x + t * {in_features} + elem;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        float4 fv = *((const float4*)(xp + i * 4));
        xh[t][2*i]   = pack_f2_h2(fv.x, fv.y);
        xh[t][2*i+1] = pack_f2_h2(fv.z, fv.w);
      }}"""
    conv_block = _make_convprep_inplace(4) if fuse_mode == "convprep" else ""
    if xsum_in_lds:
      xsum_lds_decl = f"SHARED_MEM float xsum_lds[{T * total_threads}];"
      xsum_local_decl = ""
      xsum_store = f"xsum_lds[t * {total_threads} + tid] = s;"
      xsum_read = f"xsum_lds[t * {total_threads} + tid]"
    else:
      xsum_lds_decl = ""
      xsum_local_decl = f"float xsum[{T}];"
      xsum_store = "xsum[t] = s;"
      xsum_read = "xsum[t]"

    def _dot_pair(q_expr: str, idx: int) -> str:
      il = (
        " ".join(f"a[{t}] = fdot2_u32(p0, xh[{t}][{2*idx}], a[{t}]);" for t in range(T))
        + " "
        + " ".join(f"a[{t}] = fdot2_u32(p1, xh[{t}][{2*idx+1}], a[{t}]);" for t in range(T))
      )
      return f"""
      {{
        unsigned int qv = {q_expr};
        unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, qv, 0x05010500u);
        unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, qv, 0x05030502u);
        {il}
      }}"""

    q_dots = (
      _dot_pair("(cur.ql[0] & 0x0F0F0F0Fu) | (((((unsigned int)cur.qh) & 0xFu) * 0x02040810u) & 0x10101010u)", 0)
      + _dot_pair("((cur.ql[0] >> 4) & 0x0F0F0F0Fu) | (((((unsigned int)cur.qh >> 4) & 0xFu) * 0x02040810u) & 0x10101010u)", 1)
      + _dot_pair("(cur.ql[1] & 0x0F0F0F0Fu) | (((((unsigned int)cur.qh >> 8) & 0xFu) * 0x02040810u) & 0x10101010u)", 2)
      + _dot_pair("((cur.ql[1] >> 4) & 0x0F0F0F0Fu) | (((((unsigned int)cur.qh >> 12) & 0xFu) * 0x02040810u) & 0x10101010u)", 3)
    )
    w_prefetch_stmt = f"""
    int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
    Q5kHalf16 cur = q5kh16_load(W + (size_t)r0 * {row_bytes}u, ql_voff, qh_voff, sc_voff, mn_voff, d_voff);
    SCHED_BARRIER();"""
    early_w = "" if late_w_prefetch else w_prefetch_stmt
    late_w = w_prefetch_stmt if late_w_prefetch else ""
    compute_inline = f"""
      float d  = (float)(__builtin_bit_cast(half, (unsigned short)(cur.d_dm & 0xFFFFu)));
      float dm = (float)(__builtin_bit_cast(half, (unsigned short)(cur.d_dm >> 16)));
      unsigned int qsc = (unsigned int)(cur.sc_b & 63u);
      unsigned int qmn = ((unsigned int)(cur.sc_b >> 6)) | ((((unsigned int)(cur.mn_b >> mn_sh)) & 15u) << 2);
      float s = (float)qsc * d;
      float bias = -((float)qmn * dm) - 1024.0f * s;
      float a[{T}];
      #pragma unroll
      for (int t = 0; t < {T}; t++) a[t] = 0.0f;
      {q_dots}
      #pragma unroll
      for (int t = 0; t < {T}; t++) acc[t] = a[t] * s + bias * ({xsum_read});"""

    body = f"""
{w_load_macro}
struct Q5kHalf16 {{
  u2_a2 ql;
  unsigned short qh;
  unsigned char sc_b;
  unsigned char mn_b;
  unsigned int d_dm;
}};

static inline DEVICE_FN Q5kHalf16 q5kh16_load(
    const unsigned char* row_ptr,
    unsigned int ql_voff, unsigned int qh_voff, unsigned int sc_voff, unsigned int mn_voff, unsigned int d_voff) {{
  Q5kHalf16 r;
  r.ql   = Q5K_LOAD((const u2_a2*)(row_ptr + ql_voff));
  r.qh   = Q5K_LOAD((const unsigned short*)(row_ptr + qh_voff));
  r.sc_b = Q5K_LOAD((const unsigned char*)(row_ptr + sc_voff));
  r.mn_b = Q5K_LOAD((const unsigned char*)(row_ptr + mn_voff));
  r.d_dm = Q5K_LOAD((const unsigned int*)(row_ptr + d_voff));
  return r;
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))) {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x{extra_params}) {{
  SHARED_MEM float smem[{waves_per_row * rows_per_wg * T}];
  {xsum_lds_decl}
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = w_id * 32 + lane;

  int sb_in_w = lane >> 4;
  int lk      = lane & 15;
  int sub32   = lk >> 1;
  int mn_sh   = (sub32 & 1) * 4;
  int row_base  = gidx0 * {rows_per_wg};
  int smem_base = w_id * ({rows_per_wg * T});
  {init_smem}

  {chunk_hdr}
    int sb256 = ch * {2 * waves_per_row} + w_id * 2 + sb_in_w;
    int elem  = sb256 * 256 + lk * 16;
    unsigned int sb_off  = (unsigned int)(sb256 * 176);
    unsigned int ql_voff = sb_off + (unsigned int)(lk * 8);
    unsigned int qh_voff = sb_off + 128u + (unsigned int)(lk * 2);
    unsigned int sc_voff = sb_off + 160u + (unsigned int)sub32;
    unsigned int mn_voff = sb_off + 168u + (unsigned int)(sub32 >> 1);
    unsigned int d_voff  = sb_off + 172u;
    {early_w}

    h2_t xh[{T}][8];
    {xsum_local_decl}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_load_body}
    }}
    {conv_block}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      float s = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        s = fdot2_u32(0x3c003c00u, xh[t][2*i], fdot2_u32(0x3c003c00u, xh[t][2*i+1], s));
      }}
      {xsum_store}
    }}
    {late_w}

    #pragma nounroll
    for (int r = 0; r < {rows_per_wg} - 1; r++) {{
      int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      Q5kHalf16 nxt = q5kh16_load(W + (size_t)rn * {row_bytes}u, ql_voff, qh_voff, sc_voff, mn_voff, d_voff);
      float acc[{T}];
      {compute_inline}
      {_make_parallel_reduce_store(T, "r", acc_op)}
      cur = nxt;
    }}
    {{
      float acc[{T}];
      {compute_inline}
      {_make_parallel_reduce_store(T, f"{rows_per_wg} - 1", acc_op)}
    }}
  }}

  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        {epilogue_w_pragma}
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[w * ({rows_per_wg * T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
    return _HIP_PREAMBLE + body, (n_wg, 1, 1), lsize, kname

  # 8-elem/lane fallback for fc (in_features=10240, T>=7): w20 c2, 0/0 spills!
  x_load_body = (
    f"""
      {x_ptr_t} xp = x + t * {in_features} + elem;
      u4_a2 xv = *((const u4_a2*)(xp));
      xh[t][0] = xv[0]; xh[t][1] = xv[1]; xh[t][2] = xv[2]; xh[t][3] = xv[3];"""
    if x_is_f16 else
    f"""
      {x_ptr_t} xp = x + t * {in_features} + elem;
      #pragma unroll
      for (int i = 0; i < 2; i++) {{
        float4 fv = *((const float4*)(xp + i * 4));
        xh[t][2*i]   = pack_f2_h2(fv.x, fv.y);
        xh[t][2*i+1] = pack_f2_h2(fv.z, fv.w);
      }}"""
  )
  def _dot_pair8(q_expr: str, idx: int) -> str:
    il = (
      " ".join(f"a[{t}] = fdot2_u32(p0, xh[{t}][{2*idx}], a[{t}]);" for t in range(T))
      + " "
      + " ".join(f"a[{t}] = fdot2_u32(p1, xh[{t}][{2*idx+1}], a[{t}]);" for t in range(T))
    )
    return f"""
      {{
        unsigned int qv = {q_expr};
        unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, qv, 0x05010500u);
        unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, qv, 0x05030502u);
        {il}
      }}"""
  q_dots8 = (
    _dot_pair8("(cur.ql & 0x0F0F0F0Fu) | (((((unsigned int)cur.qh) & 0xFu) * 0x02040810u) & 0x10101010u)", 0)
    + _dot_pair8("((cur.ql >> 4) & 0x0F0F0F0Fu) | (((((unsigned int)cur.qh >> 4) & 0xFu) * 0x02040810u) & 0x10101010u)", 1)
  )
  compute_inline8 = f"""
      float d  = (float)(__builtin_bit_cast(half, (unsigned short)(cur.d_dm & 0xFFFFu)));
      float dm = (float)(__builtin_bit_cast(half, (unsigned short)(cur.d_dm >> 16)));
      unsigned int qsc = (unsigned int)(cur.sc_b & 63u);
      unsigned int qmn = ((unsigned int)(cur.sc_b >> 6)) | ((((unsigned int)(cur.mn_b >> mn_sh)) & 15u) << 2);
      float s = (float)qsc * d;
      float bias = -((float)qmn * dm) - 1024.0f * s;
      float a[{T}];
      #pragma unroll
      for (int t = 0; t < {T}; t++) a[t] = 0.0f;
      {q_dots8}
      #pragma unroll
      for (int t = 0; t < {T}; t++) acc[t] = a[t] * s + bias * xsum[t];"""
  body = f"""
{w_load_macro}
struct Q5kQuad8 {{
  unsigned int ql;
  unsigned char qh;
  unsigned char sc_b;
  unsigned char mn_b;
  unsigned int d_dm;
}};

static inline DEVICE_FN Q5kQuad8 q5kq8_load(
    const unsigned char* row_ptr,
    unsigned int ql_voff, unsigned int qh_voff, unsigned int sc_voff, unsigned int mn_voff, unsigned int d_voff) {{
  Q5kQuad8 r;
  r.ql   = Q5K_LOAD((const unsigned int*)(row_ptr + ql_voff));
  r.qh   = Q5K_LOAD((const unsigned char*)(row_ptr + qh_voff));
  r.sc_b = Q5K_LOAD((const unsigned char*)(row_ptr + sc_voff));
  r.mn_b = Q5K_LOAD((const unsigned char*)(row_ptr + mn_voff));
  r.d_dm = Q5K_LOAD((const unsigned int*)(row_ptr + d_voff));
  return r;
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))) {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x{extra_params}) {{
  SHARED_MEM float smem[{waves_per_row * rows_per_wg * T}];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  int sub32 = lane >> 2;
  int mn_sh = (sub32 & 1) * 4;
  int row_base  = gidx0 * {rows_per_wg};
  int smem_base = w_id * ({rows_per_wg * T});
  {init_smem}

  {chunk_hdr}
    int sb256 = ch * {waves_per_row} + w_id;
    int elem  = sb256 * 256 + lane * 8;
    unsigned int sb_off  = (unsigned int)(sb256 * 176);
    unsigned int ql_voff = sb_off + (unsigned int)(lane * 4);
    unsigned int qh_voff = sb_off + 128u + (unsigned int)lane;
    unsigned int sc_voff = sb_off + 160u + (unsigned int)sub32;
    unsigned int mn_voff = sb_off + 168u + (unsigned int)(sub32 >> 1);
    unsigned int d_voff  = sb_off + 172u;

    int r0 = row_base < {out_features} ? row_base : ({out_features} - 1);
    Q5kQuad8 cur = q5kq8_load(W + (size_t)r0 * {row_bytes}u, ql_voff, qh_voff, sc_voff, mn_voff, d_voff);
    SCHED_BARRIER();

    h2_t xh[{T}][4];
    float xsum[{T}];
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_load_body}
      xsum[t] = fdot2_u32(0x3c003c00u, xh[t][3], fdot2_u32(0x3c003c00u, xh[t][2],
                fdot2_u32(0x3c003c00u, xh[t][1], fdot2_u32(0x3c003c00u, xh[t][0], 0.0f))));
    }}

    #pragma nounroll
    for (int r = 0; r < {rows_per_wg} - 1; r++) {{
      int rn = (row_base + r + 1) < {out_features} ? (row_base + r + 1) : ({out_features} - 1);
      Q5kQuad8 nxt = q5kq8_load(W + (size_t)rn * {row_bytes}u, ql_voff, qh_voff, sc_voff, mn_voff, d_voff);
      float acc[{T}];
      {compute_inline8}
      {_make_parallel_reduce_store(T, "r", acc_op)}
      cur = nxt;
    }}
    {{
      float acc[{T}];
      {compute_inline8}
      {_make_parallel_reduce_store(T, f"{rows_per_wg} - 1", acc_op)}
    }}
  }}

  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        {epilogue_w_pragma}
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[w * ({rows_per_wg * T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, 1, 1), lsize, kname


def can_dflash_q5k_linear(out_features: int, in_features: int, T: int, device: str) -> bool:
  return (
    1 <= T <= 8
    and in_features >= 2048
    and (in_features % 2048) == 0
    and is_rdna3_dflash_supported(device)
  )


def rdna3_dflash_q5k_linear(x: Tensor, w_raw: Tensor, out_features: int, in_features: int) -> Tensor:
  """Native T=1..8 RDNA3 SoA Q5_K linear (176 B/256): x (*, T, in_f) -> (*, T, out_f) f32."""
  orig_shape = x.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == in_features
  if T >= 5:
    xc = _ensure_contig(x, dtypes.float16).reshape(T, in_features)
    x_is_f16 = True
  else:
    x_is_f16 = (x.dtype == dtypes.float16)
    xc = _ensure_contig(x, dtypes.float16 if x_is_f16 else dtypes.float32).reshape(T, in_features)
  w_u8 = w_raw.flatten() if w_raw.dtype == dtypes.uint8 else w_raw.bitcast(dtypes.uint8).flatten()
  use_nt = (out_features * in_features >= 2_097_152)
  src, gsize, lsize, kname = _gen_dflash_q5k(out_features, in_features, T, x_is_f16, nt=use_nt)
  (out,) = _launch_multi([((T, out_features), dtypes.float32)], str(xc.device), kname, src, gsize, lsize, w_u8, xc)
  return out.reshape(*orig_shape[:-1], out_features)


def rdna3_dflash_q5k_convprep_linear(
  x_f16: Tensor,
  coeffs_f32: Tensor,
  base0_f32: Tensor,
  w_raw: Tensor,
  out_features: int,
  in_features: int,
) -> Tensor:
  """Fused ``conv_prep + RDNA3 Q5_K linear``."""
  orig_shape = x_f16.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == in_features
  xh = _ensure_contig(x_f16, dtypes.float16).reshape(T, in_features)
  cf = _ensure_contig(coeffs_f32, dtypes.float32).reshape(T, -1)
  b0 = _ensure_contig(base0_f32, dtypes.float32).reshape(-1)
  w_u8 = w_raw.flatten() if w_raw.dtype == dtypes.uint8 else w_raw.bitcast(dtypes.uint8).flatten()
  use_nt = (out_features * in_features >= 2_097_152)
  src, gsize, lsize, kname = _gen_dflash_q5k(out_features, in_features, T, True, nt=use_nt, fuse_mode="convprep")
  (out,) = _launch_multi([((T, out_features), dtypes.float32)], str(xh.device), kname, src, gsize, lsize, w_u8, xh, cf, b0)
  return out.reshape(*orig_shape[:-1], out_features)


def rdna3_dflash_q5k_swiglu_linear(
  gu_f32: Tensor,
  w_raw: Tensor,
  out_features: int,
  in_features: int,
) -> Tensor:
  """Fused ``SwiGLU + RDNA3 Q5_K down_proj``."""
  orig_shape = gu_f32.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == 2 * in_features
  guf = _ensure_contig(gu_f32, dtypes.float32).reshape(T, 2 * in_features)
  w_u8 = w_raw.flatten() if w_raw.dtype == dtypes.uint8 else w_raw.bitcast(dtypes.uint8).flatten()
  use_nt = (out_features * in_features >= 2_097_152)
  src, gsize, lsize, kname = _gen_dflash_q5k(out_features, in_features, T, False, nt=use_nt, fuse_mode="swiglu")
  (out,) = _launch_multi([((T, out_features), dtypes.float32)], str(guf.device), kname, src, gsize, lsize, w_u8, guf)
  return out.reshape(*orig_shape[:-1], out_features)


# =============================================================================
# 2. Native T=1..8 RDNA3 Q6_K GEMV/GEMM (output.weight 248320x2048 -> ~1.56 ms!)
# =============================================================================
@functools.cache
def _gen_dflash_q6k(
  out_features: int,
  in_features: int,
  T: int,
  x_is_f16: bool,
  nt: bool = False,
  shortlist_prefix: int = 0,
  special_base: int = 248040,
):
  assert in_features % 2048 == 0 and 1 <= T <= 8
  n_sb = in_features // 256
  row_bytes = n_sb * 210
  n_chunks = in_features // 2048
  # T <= 4: 4 waves/row (global_load_b64, V<=59 = 32/32 occ, LDS<=1KB!).
  # T >= 5: 8 waves/row (4 lo + 4 hi elems/lane, otf_xsum -> V<=64 32/32 occ, LDS<=4KB, 0/0 spills!).
  use_w8 = (T >= 5)
  waves_per_row = 8 if use_w8 else 4
  rows_per_wg = 16 if out_features >= 32768 else (8 if out_features >= 2048 else 4)
  if shortlist_prefix > 0:
    assert (shortlist_prefix % rows_per_wg) == 0 and ((out_features - shortlist_prefix) % rows_per_wg) == 0, (
      f"FR-Spec shortlist requires prefix ({shortlist_prefix}) & special count ({out_features - shortlist_prefix}) "
      f"to be multiples of rows_per_wg={rows_per_wg}"
    )
    w_base_decl = f"int w_row_base = (row_base < {shortlist_prefix}) ? row_base : ({special_base} + (row_base - {shortlist_prefix}));"
    sl_sfx = f"_sl{shortlist_prefix}"
  else:
    w_base_decl = "int w_row_base = row_base;"
    sl_sfx = ""
  _act_sl = int(os.environ.get("DFLASH_Q6K_ACTIVE_PREFIX", "0"))
  if shortlist_prefix > 0 and 0 < _act_sl < shortlist_prefix:
    _active_sl_guard = (
      f"if (row_base >= {_act_sl} && row_base < {shortlist_prefix}) {{\n"
      f"    if (w_id == 0 && lane < {rows_per_wg}) {{\n"
      f"      int row = row_base + lane;\n"
      f"      #pragma unroll\n"
      f"      for (int t = 0; t < {T}; t++) out[t * {out_features} + row] = -1e4f;\n"
      f"    }}\n"
      f"    return;\n"
      f"  }}"
    )
  else:
    _active_sl_guard = ""
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, 1)
  total_threads = 32 * waves_per_row
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  sfx = f"w{waves_per_row}_t{T}_{'h' if x_is_f16 else 'f'}{'_nt' if nt else ''}{sl_sfx}"
  kname = f"rdna3_df_q6k_c{n_chunks}_r{rows_per_wg}_o{out_features}_i{in_features}_{sfx}"
  wpe_attr_q6 = " __attribute__((amdgpu_waves_per_eu(16, 16)))" if (T <= 6) else ""
  # Disable slc dlc on gfx1102 (Infinity Cache helps!); keep kname intact for hotpatch ABI.
  w_load_macro = "#define Q6K_LOAD(p) (*(p))"

  acc_op = "=" if n_chunks == 1 else "+="
  epilogue_w_pragma = "#pragma unroll"
  init_smem = "" if n_chunks == 1 else f"""
  if (lane == 0) {{
    #pragma nounroll
    for (int r = 0; r < {rows_per_wg}; r++) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) smem[smem_base + r * {T} + t] = 0.0f;
    }}
  }}"""
  chunk_hdr = f"#pragma nounroll\n  for (int ch = 0; ch < {n_chunks}; ch++) {{" if n_chunks > 1 else "  { int ch = 0;"

  if not use_w8:
    xsum_in_lds = (T >= 5)
    load_lo_hi = (
      """
      u4_a2 vlo = *((const u4_a2*)(xp_lo));
      u4_a2 vhi = *((const u4_a2*)(xp_hi));
      xl[0] = vlo[0]; xl[1] = vlo[1]; xl[2] = vlo[2]; xl[3] = vlo[3];
      xh[0] = vhi[0]; xh[1] = vhi[1]; xh[2] = vhi[2]; xh[3] = vhi[3];
      """
      if x_is_f16 else
      """
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        float4 vl = *((const float4*)(xp_lo + i * 4));
        float4 vh = *((const float4*)(xp_hi + i * 4));
        xl[2*i] = pack_f2_h2(vl.x, vl.y); xl[2*i+1] = pack_f2_h2(vl.z, vl.w);
        xh[2*i] = pack_f2_h2(vh.x, vh.y); xh[2*i+1] = pack_f2_h2(vh.z, vh.w);
      }
      """
    )
    if xsum_in_lds:
      xsum_lds_decl = f"SHARED_MEM float xsum_lds[{2 * T * total_threads}];"
      xsum_local_decl = ""
      xsum_store = f"xsum_lds[t * {total_threads} + tid] = slo; xsum_lds[({T} + t) * {total_threads} + tid] = shi;"
      xsum_lo_rd = f"xsum_lds[t * {total_threads} + tid]"
      xsum_hi_rd = f"xsum_lds[({T} + t) * {total_threads} + tid]"
    else:
      xsum_lds_decl = ""
      xsum_local_decl = f"float xsum_lo[{T}], xsum_hi[{T}];"
      xsum_store = "xsum_lo[t] = slo; xsum_hi[t] = shi;"
      xsum_lo_rd = "xsum_lo[t]"
      xsum_hi_rd = "xsum_hi[t]"
    il_lo = (
      " ".join(f"alo[{t}] = fdot2_u32(p_lo0, x_lo[{t}][2*i], alo[{t}]);" for t in range(T))
      + " "
      + " ".join(f"alo[{t}] = fdot2_u32(p_lo1, x_lo[{t}][2*i+1], alo[{t}]);" for t in range(T))
    )
    il_hi = (
      " ".join(f"ahi[{t}] = fdot2_u32(p_hi0, x_hi[{t}][2*i], ahi[{t}]);" for t in range(T))
      + " "
      + " ".join(f"ahi[{t}] = fdot2_u32(p_hi1, x_hi[{t}][2*i+1], ahi[{t}]);" for t in range(T))
    )
    def _q6k16_compute(var: str, r_expr: str) -> str:
      return f"""
      float d = (float)(__builtin_bit_cast(half, (unsigned short){var}.d_bits));
      float s_lo = (float){var}.sc_lo * d;
      float b_lo = -1056.0f * s_lo;
      float alo[{T}];
      #pragma unroll
      for (int t = 0; t < {T}; t++) alo[t] = 0.0f;
      #pragma unroll
      for (int i = 0; i < 2; i++) {{
        unsigned int q_lo = ({var}.ql[i] & 0x0F0F0F0Fu) | ((({var}.qh[i] >> qh_sh_lo) & 0x03030303u) << 4);
        unsigned int p_lo0 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05010500u);
        unsigned int p_lo1 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05030502u);
        {il_lo}
      }}
      float acc[{T}];
      #pragma unroll
      for (int t = 0; t < {T}; t++) acc[t] = alo[t] * s_lo + b_lo * ({xsum_lo_rd});
      float s_hi = (float){var}.sc_hi * d;
      float b_hi = -1056.0f * s_hi;
      float ahi[{T}];
      #pragma unroll
      for (int t = 0; t < {T}; t++) ahi[t] = 0.0f;
      #pragma unroll
      for (int i = 0; i < 2; i++) {{
        unsigned int q_hi = (({var}.ql[i] >> 4) & 0x0F0F0F0Fu) | ((({var}.qh[i] >> qh_sh_hi) & 0x03030303u) << 4);
        unsigned int p_hi0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u);
        unsigned int p_hi1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u);
        {il_hi}
      }}
      #pragma unroll
      for (int t = 0; t < {T}; t++) acc[t] += ahi[t] * s_hi + b_hi * ({xsum_hi_rd});
      {_make_parallel_reduce_store(T, r_expr, acc_op)}"""
    assert rows_per_wg >= 2 and rows_per_wg % 2 == 0
    pp_q6k16_loop = (
      f"""    #pragma nounroll
    for (int r = 0; r < {rows_per_wg - 2}; r += 2) {{
      int rn1 = (row_base + r + 1) < {out_features} ? (r + 1) : r;
      p1_w = q6k16_load(W_wg + (size_t)rn1 * {row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
      SCHED_BARRIER();
      {{ {_q6k16_compute("p0_w", "r")} }}
      int rn2 = (row_base + r + 2) < {out_features} ? (r + 2) : rn1;
      p0_w = q6k16_load(W_wg + (size_t)rn2 * {row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
      SCHED_BARRIER();
      {{ {_q6k16_compute("p1_w", "r + 1")} }}
    }}"""
      if rows_per_wg > 2
      else ""
    )
    q6k16_row_loop = f"""Q6kLoaded16 p1_w;
{pp_q6k16_loop}
    {{
      int rlast = (row_base + {rows_per_wg - 1}) < {out_features} ? {rows_per_wg - 1} : ({rows_per_wg - 2});
      p1_w = q6k16_load(W_wg + (size_t)rlast * {row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
      SCHED_BARRIER();
      {{ {_q6k16_compute("p0_w", str(rows_per_wg - 2))} }}
      {{ {_q6k16_compute("p1_w", str(rows_per_wg - 1))} }}
    }}"""
    body = f"""
{w_load_macro}
struct Q6kLoaded16 {{
  u2_a2 ql;
  u2_a2 qh;
  int sc_lo;
  int sc_hi;
  unsigned int d_bits;
}};

static inline DEVICE_FN Q6kLoaded16 q6k16_load(
    const unsigned char* row_ptr,
    unsigned int ql_voff, unsigned int qh_voff, unsigned int sc_voff, unsigned int d_voff) {{
  Q6kLoaded16 r;
  r.ql     = Q6K_LOAD((const u2_a2*)(row_ptr + ql_voff));
  r.qh     = Q6K_LOAD((const u2_a2*)(row_ptr + qh_voff));
  r.sc_lo  = Q6K_LOAD((const signed char*)(row_ptr + sc_voff));
  r.sc_hi  = Q6K_LOAD((const signed char*)(row_ptr + sc_voff + 4u));
  r.d_bits = (unsigned int)Q6K_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))){wpe_attr_q6} {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[{waves_per_row * rows_per_wg * T}];
  {xsum_lds_decl}
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int tid   = w_id * 32 + lane;

  int t16     = lane & 15;
  int sb_in_w = lane >> 4;
  int half_id = t16 >> 3;
  int sub     = (t16 >> 1) & 3;
  int half8   = t16 & 1;
  int qh_sh_lo = (sub >> 1) * 2;
  int qh_sh_hi = qh_sh_lo + 4;

  int row_base  = gidx0 * {rows_per_wg};
  {_active_sl_guard}
  {w_base_decl}
  const unsigned char* W_wg = W + (size_t)w_row_base * {row_bytes}u;
  int smem_base = w_id * ({rows_per_wg * T});
  {init_smem}

  {chunk_hdr}
    int blk = ch * {2 * waves_per_row} + w_id * 2 + sb_in_w;
    int elem_lo = blk * 256 + half_id * 128 + sub * 16 + half8 * 8;
    int elem_hi = elem_lo + 64;
    unsigned int blk_off = (unsigned int)(blk * 210);
    unsigned int ql_voff = blk_off + (unsigned int)(half_id * 64 + sub * 16 + half8 * 8);
    unsigned int qh_voff = blk_off + (unsigned int)(128 + half_id * 32 + (sub & 1) * 16 + half8 * 8);
    unsigned int sc_voff = blk_off + (unsigned int)(192 + half_id * 8 + sub);
    unsigned int d_voff  = blk_off + 208u;

    Q6kLoaded16 p0_w = q6k16_load(W_wg, ql_voff, qh_voff, sc_voff, d_voff);
    SCHED_BARRIER();

    h2_t x_lo[{T}][4], x_hi[{T}][4];
    {xsum_local_decl}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp_lo = x + t * {in_features} + elem_lo;
      {x_ptr_t} xp_hi = x + t * {in_features} + elem_hi;
      h2_t xl[4], xh[4];
      {load_lo_hi}
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        x_lo[t][i] = xl[i];
        x_hi[t][i] = xh[i];
      }}
    }}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      float slo = 0.0f, shi = 0.0f;
      #pragma unroll
      for (int i = 0; i < 2; i++) {{
        slo = fdot2_u32(0x3c003c00u, x_lo[t][2*i], fdot2_u32(0x3c003c00u, x_lo[t][2*i+1], slo));
        shi = fdot2_u32(0x3c003c00u, x_hi[t][2*i], fdot2_u32(0x3c003c00u, x_hi[t][2*i+1], shi));
      }}
      {xsum_store}
    }}

    {q6k16_row_loop}
  }}

  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        {epilogue_w_pragma}
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[w * ({rows_per_wg * T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
    return _HIP_PREAMBLE + body, (n_wg, 1, 1), lsize, kname

  # 8-wave-per-row (1 full wave/superblock) VGPR-x fallback for T in 7..8:
  # 4 lo + 4 hi elems/lane -> only 4 VGPRs/token for x! ALL T=7..8 tokens fit in VGPRs with 0/0 spills!
  otf_xsum = (T >= 5)
  load_lo_hi4 = (
    """
      u2_a2 vlo = *((const u2_a2*)(xp_lo));
      u2_a2 vhi = *((const u2_a2*)(xp_hi));
      x_lo[t][0] = vlo[0]; x_lo[t][1] = vlo[1];
      x_hi[t][0] = vhi[0]; x_hi[t][1] = vhi[1];
    """
    if x_is_f16 else
    """
      float4 vl = *((const float4*)(xp_lo));
      float4 vh = *((const float4*)(xp_hi));
      x_lo[t][0] = pack_f2_h2(vl.x, vl.y); x_lo[t][1] = pack_f2_h2(vl.z, vl.w);
      x_hi[t][0] = pack_f2_h2(vh.x, vh.y); x_hi[t][1] = pack_f2_h2(vh.z, vh.w);
    """
  )
  if otf_xsum:
    x_decls_w8 = f"""
    h2_t x_lo[{T}][2], x_hi[{T}][2];
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp_lo = x + t * {in_features} + elem_lo;
      {x_ptr_t} xp_hi = x + t * {in_features} + elem_hi;
      {load_lo_hi4}
    }}"""
    xsum_params = ""
    xsum_args = ""
    slo_expr = "fdot2_u32(0x3c003c00u, x_lo[t][1], fdot2_u32(0x3c003c00u, x_lo[t][0], 0.0f))"
    shi_expr = "fdot2_u32(0x3c003c00u, x_hi[t][1], fdot2_u32(0x3c003c00u, x_hi[t][0], 0.0f))"
  else:
    x_decls_w8 = f"""
    h2_t x_lo[{T}][2], x_hi[{T}][2];
    float xsum_lo[{T}], xsum_hi[{T}];
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp_lo = x + t * {in_features} + elem_lo;
      {x_ptr_t} xp_hi = x + t * {in_features} + elem_hi;
      {load_lo_hi4}
    }}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      xsum_lo[t] = fdot2_u32(0x3c003c00u, x_lo[t][1], fdot2_u32(0x3c003c00u, x_lo[t][0], 0.0f));
      xsum_hi[t] = fdot2_u32(0x3c003c00u, x_hi[t][1], fdot2_u32(0x3c003c00u, x_hi[t][0], 0.0f));
    }}"""
    xsum_params = f", const float xsum_lo[{T}], const float xsum_hi[{T}]"
    xsum_args = ", xsum_lo, xsum_hi"
    slo_expr = "xsum_lo[t]"
    shi_expr = "xsum_hi[t]"

  body = f"""
{w_load_macro}
struct Q6kLoaded8 {{
  unsigned int ql;
  unsigned int qh;
  signed char sc_lo;
  signed char sc_hi;
  unsigned short d_bits;
}};

static inline DEVICE_FN Q6kLoaded8 q6k8_load(
    const unsigned char* row_ptr,
    unsigned int ql_voff, unsigned int qh_voff, unsigned int sc_voff, unsigned int d_voff) {{
  Q6kLoaded8 r;
  r.ql     = Q6K_LOAD((const unsigned int*)(row_ptr + ql_voff));
  r.qh     = Q6K_LOAD((const unsigned int*)(row_ptr + qh_voff));
  r.sc_lo  = Q6K_LOAD((const signed char*)(row_ptr + sc_voff));
  r.sc_hi  = Q6K_LOAD((const signed char*)(row_ptr + sc_voff + 4u));
  r.d_bits = (unsigned int)Q6K_LOAD((const unsigned short*)(row_ptr + d_voff));
  return r;
}}

static inline DEVICE_FN void q6k8_computeT(
    const Q6kLoaded8& r, int qh_sh_lo, int qh_sh_hi,
    const h2_t x_lo[{T}][2], const h2_t x_hi[{T}][2]{xsum_params},
    float acc[{T}]) {{
  float d = (float)(__builtin_bit_cast(half, r.d_bits));
  float s_lo = (float)r.sc_lo * d;
  unsigned int q_lo = (r.ql & 0x0F0F0F0Fu) | (((r.qh >> qh_sh_lo) & 0x03030303u) << 4);
  unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05010500u);
  unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, q_lo, 0x05030502u);
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    float alo = fdot2_u32(p1, x_lo[t][1], fdot2_u32(p0, x_lo[t][0], 0.0f));
    acc[t] = (alo - 1056.0f * ({slo_expr})) * s_lo;
  }}
  float s_hi = (float)r.sc_hi * d;
  unsigned int q_hi = ((r.ql >> 4) & 0x0F0F0F0Fu) | (((r.qh >> qh_sh_hi) & 0x03030303u) << 4);
  p0 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05010500u);
  p1 = __builtin_amdgcn_perm(0x64006400u, q_hi, 0x05030502u);
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    float ahi = fdot2_u32(p1, x_hi[t][1], fdot2_u32(p0, x_hi[t][0], 0.0f));
    acc[t] += (ahi - 1056.0f * ({shi_expr})) * s_hi;
  }}
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))){wpe_attr_q6} {kname}(
    float* __restrict__ out, const unsigned char* __restrict__ W, {x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[{waves_per_row * rows_per_wg * T}];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));

  int half_id  = lane >> 4;
  int sub      = (lane >> 2) & 3;
  int q4       = lane & 3;
  int qh_sh_lo = (sub >> 1) * 2;
  int qh_sh_hi = qh_sh_lo + 4;

  int row_base  = gidx0 * {rows_per_wg};
  {_active_sl_guard}
  {w_base_decl}
  const unsigned char* W_wg = W + (size_t)w_row_base * {row_bytes}u;
  int smem_base = w_id * ({rows_per_wg * T});
  {init_smem}

  {chunk_hdr}
    int blk = ch * {waves_per_row} + w_id;
    int elem_lo = blk * 256 + half_id * 128 + sub * 16 + q4 * 4;
    int elem_hi = elem_lo + 64;
    unsigned int blk_off = (unsigned int)(blk * 210);
    unsigned int ql_voff = blk_off + (unsigned int)(half_id * 64 + sub * 16 + q4 * 4);
    unsigned int qh_voff = blk_off + (unsigned int)(128 + half_id * 32 + (sub & 1) * 16 + q4 * 4);
    unsigned int sc_voff = blk_off + (unsigned int)(192 + half_id * 8 + sub);
    unsigned int d_voff  = blk_off + 208u;

    {x_decls_w8}
    Q6kLoaded8 p0_w = q6k8_load(W_wg, ql_voff, qh_voff, sc_voff, d_voff);
    Q6kLoaded8 p1_w;
    SCHED_BARRIER();

    #pragma nounroll
    for (int r = 0; r < {rows_per_wg - 2}; r += 2) {{
      int rn1 = (row_base + r + 1) < {out_features} ? (r + 1) : r;
      p1_w = q6k8_load(W_wg + (size_t)rn1 * {row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
      SCHED_BARRIER();
      {{
        float acc[{T}];
        q6k8_computeT(p0_w, qh_sh_lo, qh_sh_hi, x_lo, x_hi{xsum_args}, acc);
        {_make_parallel_reduce_store(T, "r", acc_op)}
      }}
      int rn2 = (row_base + r + 2) < {out_features} ? (r + 2) : rn1;
      p0_w = q6k8_load(W_wg + (size_t)rn2 * {row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
      SCHED_BARRIER();
      {{
        float acc[{T}];
        q6k8_computeT(p1_w, qh_sh_lo, qh_sh_hi, x_lo, x_hi{xsum_args}, acc);
        {_make_parallel_reduce_store(T, "r + 1", acc_op)}
      }}
    }}
    {{
      int rlast = (row_base + {rows_per_wg - 1}) < {out_features} ? {rows_per_wg - 1} : ({rows_per_wg - 2});
      p1_w = q6k8_load(W_wg + (size_t)rlast * {row_bytes}u, ql_voff, qh_voff, sc_voff, d_voff);
      SCHED_BARRIER();
      {{
        float acc[{T}];
        q6k8_computeT(p0_w, qh_sh_lo, qh_sh_hi, x_lo, x_hi{xsum_args}, acc);
        {_make_parallel_reduce_store(T, f"{rows_per_wg - 2}", acc_op)}
      }}
      {{
        float acc[{T}];
        q6k8_computeT(p1_w, qh_sh_lo, qh_sh_hi, x_lo, x_hi{xsum_args}, acc);
        {_make_parallel_reduce_store(T, f"{rows_per_wg - 1}", acc_op)}
      }}
    }}
  }}

  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        {epilogue_w_pragma}
        for (int w = 0; w < {waves_per_row}; w++) {{
          sum += smem[w * ({rows_per_wg * T}) + lane * {T} + t];
        }}
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, 1, 1), lsize, kname


def can_dflash_q6k_linear(out_features: int, in_features: int, T: int, device: str) -> bool:
  return (
    1 <= T <= 8
    and in_features >= 2048
    and (in_features % 2048) == 0
    and is_rdna3_dflash_supported(device)
  )


def rdna3_dflash_q6k_linear(
  x: Tensor,
  w_raw: Tensor,
  out_features: int,
  in_features: int,
  *,
  shortlist_prefix: int = 0,
  special_base: int = 248040,
) -> Tensor:
  """Native T=1..8 RDNA3 Q6_K linear (target ``output.weight``): x (*, T, in_f) -> (*, T, out_f) f32.

  When ``shortlist_prefix > 0``, evaluates only ``[0..shortlist_prefix)`` + special rows
  ``[special_base..special_base + (out_features - shortlist_prefix))`` directly from the
  untouched full ``output.weight`` buffer (``0.00 MiB`` extra VRAM!).
  """
  orig_shape = x.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  assert 1 <= T <= 8 and int(orig_shape[-1]) == in_features
  if T >= 5:
    xc = _ensure_contig(x, dtypes.float16).reshape(T, in_features)
    x_is_f16 = True
  else:
    x_is_f16 = (x.dtype == dtypes.float16)
    xc = _ensure_contig(x, dtypes.float16 if x_is_f16 else dtypes.float32).reshape(T, in_features)
  w_u8 = w_raw.flatten() if w_raw.dtype == dtypes.uint8 else w_raw.bitcast(dtypes.uint8).flatten()
  src, gsize, lsize, kname = _gen_dflash_q6k(
    out_features, in_features, T, x_is_f16,
    nt=(out_features >= 49152),
    shortlist_prefix=shortlist_prefix,
    special_base=special_base,
  )
  (out,) = _launch_multi([((T, out_features), dtypes.float32)], str(xc.device), kname, src, gsize, lsize, w_u8, xc)
  return out.reshape(*orig_shape[:-1], out_features)


# =============================================================================
# 3. 1-Kernel Fused DFlash-2 Ring-Cache Online-Softmax FlashAttention (ZERO LDS!)
# =============================================================================
@functools.cache
def _gen_dflash_attn(hq: int, hkv: int, t_blk: int, hd: int, kv_win: int, eff_win: int, is_causal: bool, kv_kind: str, out_f16: bool = False):
  assert hd == 128 and (hq % hkv) == 0
  gqa_shift = (hq // hkv).bit_length() - 1
  assert (1 << gqa_shift) == (hq // hkv)
  scale = hd ** -0.5
  out_t = "half" if out_f16 else "float"
  kname = f"rdna3_df_attn_h{hq}_kv{hkv}_t{t_blk}_w{kv_win}_ew{eff_win}_c{int(is_causal)}_{kv_kind}_{'h' if out_f16 else 'f'}"

  if kv_kind == "f16":
    kv_ptr_t = "const half*"
    load_kv4 = "float v0=(float)kp[0], v1=(float)kp[1], v2=(float)kp[2], v3=(float)kp[3];"
    load_vv4 = "float u0=(float)vp[0], u1=(float)vp[1], u2=(float)vp[2], u3=(float)vp[3];"
  elif kv_kind == "bf16":
    kv_ptr_t = "const unsigned short*"
    load_kv4 = "float v0=bf16_to_f32(kp[0]), v1=bf16_to_f32(kp[1]), v2=bf16_to_f32(kp[2]), v3=bf16_to_f32(kp[3]);"
    load_vv4 = "float u0=bf16_to_f32(vp[0]), u1=bf16_to_f32(vp[1]), u2=bf16_to_f32(vp[2]), u3=bf16_to_f32(vp[3]);"
  else:
    kv_ptr_t = "const float*"
    load_kv4 = "float4 kf = *((const float4*)kp); float v0=kf.x, v1=kf.y, v2=kf.z, v3=kf.w;"
    load_vv4 = "float4 vf = *((const float4*)vp); float u0=vf.x, u1=vf.y, u2=vf.z, u3=vf.w;"

  cond_cache = f"(dist < 0 || dist >= {eff_win})" if is_causal else f"(dist >= {eff_win} || dist <= -{eff_win})"
  bt_end = "qt + 1" if is_causal else f"{t_blk}"
  if out_f16:
    store_out = f"""
  half* op = out + (size_t)qt * {hq * hd} + (size_t)hq * {hd} + d0;
  op[0] = (half)(o0 * inv_l);
  op[1] = (half)(o1 * inv_l);
  op[2] = (half)(o2 * inv_l);
  op[3] = (half)(o3 * inv_l);"""
  else:
    store_out = f"""
  float* op = out + (size_t)qt * {hq * hd} + (size_t)hq * {hd} + d0;
  float4 res;
  res.x = o0 * inv_l; res.y = o1 * inv_l; res.z = o2 * inv_l; res.w = o3 * inv_l;
  *((float4*)op) = res;"""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    {out_t}* __restrict__ out,
    const float* __restrict__ Q,
    const float* __restrict__ KB,
    const float* __restrict__ VB,
    {kv_ptr_t} __restrict__ CK,
    {kv_ptr_t} __restrict__ CV,
    const int* __restrict__ cache_pos,
    const int* __restrict__ q_pos_arr) {{
  int hq   = (int)__ockl_get_group_id(0);
  int qt   = (int)__ockl_get_group_id(1);
  int lane = (int)__ockl_get_local_id(0);
  int hkv  = hq >> {gqa_shift};
  int d0   = lane * 4;

  int qpos = WAVE_UNIFORM(q_pos_arr[qt]);
  const float* qp = Q + (((size_t)hq * {t_blk} + qt) * {hd}) + d0;
  float4 qf = *((const float4*)qp);
  const float sc = {scale:.10f}f;
  float q0 = qf.x * sc, q1 = qf.y * sc, q2 = qf.z * sc, q3 = qf.w * sc;

  float m = -3.4028234e38f;
  float l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const size_t ck_head_off = (size_t)hkv * {kv_win * hd};
  int qpos0 = WAVE_UNIFORM(q_pos_arr[0]);
  int j_lim = (qpos0 < {kv_win}) ? qpos0 : {kv_win};
  for (int j = 0; j < j_lim; j++) {{
    int cp = WAVE_UNIFORM(cache_pos[j]);
    int dist = qpos - cp;
    if {cond_cache} continue;
    {kv_ptr_t} kp = CK + ck_head_off + (size_t)j * {hd} + d0;
    {load_kv4}
    float dot = wave32_sum(q0 * v0 + q1 * v1 + q2 * v2 + q3 * v3);
    float m_new = __builtin_fmaxf(m, dot);
    float alpha = (l > 0.0f) ? fast_expf(m - m_new) : 0.0f;
    float p = fast_expf(dot - m_new);
    {kv_ptr_t} vp = CV + ck_head_off + (size_t)j * {hd} + d0;
    {load_vv4}
    o0 = o0 * alpha + p * u0;
    o1 = o1 * alpha + p * u1;
    o2 = o2 * alpha + p * u2;
    o3 = o3 * alpha + p * u3;
    l = l * alpha + p;
    m = m_new;
  }}

  const size_t kb_head_off = (size_t)hkv * {t_blk * hd};
  int bt_lim = {bt_end};
  for (int bt = 0; bt < bt_lim; bt++) {{
    const float* kbp = KB + kb_head_off + (size_t)bt * {hd} + d0;
    float4 kf = *((const float4*)kbp);
    float dot = wave32_sum(q0 * kf.x + q1 * kf.y + q2 * kf.z + q3 * kf.w);
    float m_new = __builtin_fmaxf(m, dot);
    float alpha = (l > 0.0f) ? fast_expf(m - m_new) : 0.0f;
    float p = fast_expf(dot - m_new);
    const float* vbp = VB + kb_head_off + (size_t)bt * {hd} + d0;
    float4 vf = *((const float4*)vbp);
    o0 = o0 * alpha + p * vf.x;
    o1 = o1 * alpha + p * vf.y;
    o2 = o2 * alpha + p * vf.z;
    o3 = o3 * alpha + p * vf.w;
    l = l * alpha + p;
    m = m_new;
  }}

  float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  {store_out}
}}
"""
  return _HIP_PREAMBLE + body, (hq, t_blk, 1), (32, 1, 1), kname


@functools.cache
def _gen_dflash_attn_part(
  hq: int, hkv: int, t_blk: int, hd: int, kv_win: int, eff_win: int, is_causal: bool, kv_kind: str, n_splits: int
):
  assert hd == 128 and (hq % hkv) == 0 and 1 <= t_blk <= 8 and n_splits >= 2
  gqa_shift = (hq // hkv).bit_length() - 1
  assert (1 << gqa_shift) == (hq // hkv)
  chunk = (kv_win + n_splits - 1) // n_splits
  scale = hd ** -0.5
  kname = f"rdna3_df_attn_p_h{hq}_kv{hkv}_t{t_blk}_w{kv_win}_ew{eff_win}_c{int(is_causal)}_{kv_kind}_s{n_splits}"

  # Keep 100% bit-exact FP32 Q in VGPRs across ALL T=1..8 (0/0 spills, max_diff < 5e-5 vs FP64!).
  # (f16 fdot2 Q*K can amplify ~1e-3 rounding through peaky softmax exp() up to ~3e-2 on randn.)
  use_fdot2 = False

  if kv_kind == "f16":
    kv_ptr_t = "const half*"
    kv_vec_t = "u2_a2"
    unpack_k = "float v0=unpack_h2_lo(cur_k[0]), v1=unpack_h2_hi(cur_k[0]), v2=unpack_h2_lo(cur_k[1]), v3=unpack_h2_hi(cur_k[1]);"
    unpack_v = "float u0=unpack_h2_lo(cur_v[0]), u1=unpack_h2_hi(cur_v[0]), u2=unpack_h2_lo(cur_v[1]), u3=unpack_h2_hi(cur_v[1]);"
  elif kv_kind == "bf16":
    kv_ptr_t = "const unsigned short*"
    kv_vec_t = "u2_a2"
    unpack_k = (
      "float v0=bf16_to_f32((unsigned short)(cur_k[0] & 0xFFFFu)), v1=bf16_to_f32((unsigned short)(cur_k[0] >> 16u)), "
      "v2=bf16_to_f32((unsigned short)(cur_k[1] & 0xFFFFu)), v3=bf16_to_f32((unsigned short)(cur_k[1] >> 16u));"
    )
    unpack_v = (
      "float u0=bf16_to_f32((unsigned short)(cur_v[0] & 0xFFFFu)), u1=bf16_to_f32((unsigned short)(cur_v[0] >> 16u)), "
      "u2=bf16_to_f32((unsigned short)(cur_v[1] & 0xFFFFu)), u3=bf16_to_f32((unsigned short)(cur_v[1] >> 16u));"
    )
  else:
    kv_ptr_t = "const float*"
    kv_vec_t = "float4"
    unpack_k = "float v0=cur_k.x, v1=cur_k.y, v2=cur_k.z, v3=cur_k.w;"
    unpack_v = "float u0=cur_v.x, u1=cur_v.y, u2=cur_v.z, u3=cur_v.w;"

  skip_all_cond = (
    f"(qpos[{t_blk - 1}] < cp || (qpos[0] - cp) >= {eff_win})"
    if is_causal else
    f"((qpos[0] - cp) >= {eff_win} || (qpos[{t_blk - 1}] - cp) <= -{eff_win})"
  )
  valid_t_cond = f"(dist >= 0 && dist < {eff_win})" if is_causal else f"(dist < {eff_win} && dist > -{eff_win})"
  blk_t_start = "bt" if is_causal else "0"

  # Group tokens in chunks of <=4 for parallel wave32_sum{2,3,4} while capping d[] at <=4 VGPRs!
  if t_blk <= 4:
    groups = [(0, t_blk)]
  elif t_blk == 5:
    groups = [(0, 3), (3, 5)]
  elif t_blk == 6:
    groups = [(0, 3), (3, 6)]
  elif t_blk == 7:
    groups = [(0, 4), (4, 7)]
  else:
    groups = [(0, 4), (4, 8)]

  def _red_grp(n: int) -> str:
    if n == 4: return "wave32_sum4(d[0], d[1], d[2], d[3]);"
    if n == 3: return "wave32_sum3(d[0], d[1], d[2]);"
    if n == 2: return "wave32_sum2(d[0], d[1]);"
    return "d[0] = wave32_sum(d[0]);"

  if use_fdot2:
    q_decl = f"h2_t qh[{t_blk}][2];"
    q_init = f"""
    const float* qp = Q + (((size_t)hq * {t_blk} + t) * {hd}) + d0;
    float4 qf = *((const float4*)qp);
    qh[t][0] = pack_f2_h2(qf.x, qf.y);
    qh[t][1] = pack_f2_h2(qf.z, qf.w);"""
    scale_mul = "* sc"
    fast_k_unpack = ""
    slow_k_unpack = ""
    def _dot_grp(a: int, b: int) -> str:
      return "\n        ".join(
        f"d[{t - a}] = fdot2_u32(qh[{t}][1], cur_k[1], fdot2_u32(qh[{t}][0], cur_k[0], 0.0f));"
        for t in range(a, b)
      )
    q_dot_cache = "float dot = WAVE_UNIFORM_F(wave32_sum(fdot2_u32(qh[t][1], cur_k[1], fdot2_u32(qh[t][0], cur_k[0], 0.0f))) * sc);"
    q_dot_blk = (
      "h2_t kbh0 = pack_f2_h2(kf.x, kf.y), kbh1 = pack_f2_h2(kf.z, kf.w);\n        "
      "float dot = WAVE_UNIFORM_F(wave32_sum(fdot2_u32(qh[t][1], kbh1, fdot2_u32(qh[t][0], kbh0, 0.0f))) * sc);"
    )
  else:
    q_decl = f"float q0[{t_blk}], q1[{t_blk}], q2[{t_blk}], q3[{t_blk}];"
    q_init = f"""
    const float* qp = Q + (((size_t)hq * {t_blk} + t) * {hd}) + d0;
    float4 qf = *((const float4*)qp);
    q0[t] = qf.x * sc; q1[t] = qf.y * sc; q2[t] = qf.z * sc; q3[t] = qf.w * sc;"""
    scale_mul = ""
    fast_k_unpack = unpack_k
    slow_k_unpack = unpack_k
    def _dot_grp(a: int, b: int) -> str:
      return "\n        ".join(
        f"d[{t - a}] = q0[{t}] * v0 + q1[{t}] * v1 + q2[{t}] * v2 + q3[{t}] * v3;"
        for t in range(a, b)
      )
    q_dot_cache = "float dot = WAVE_UNIFORM_F(wave32_sum(q0[t] * v0 + q1[t] * v1 + q2[t] * v2 + q3[t] * v3));"
    q_dot_blk = "float dot = WAVE_UNIFORM_F(wave32_sum(q0[t] * kf.x + q1[t] * kf.y + q2[t] * kf.z + q3[t] * kf.w));"

  def _make_fast_step(first_iter: bool) -> str:
    parts = [fast_k_unpack, unpack_v]
    for a, b in groups:
      n = b - a
      parts.append(f"{{ float d[{n}];\n        {_dot_grp(a, b)}\n        {_red_grp(n)}")
      for t in range(a, b):
        if first_iter:
          parts.append(
            f"m[{t}] = WAVE_UNIFORM_F(d[{t - a}] {scale_mul}); l[{t}] = 1.0f; "
            f"o0[{t}] = u0; o1[{t}] = u1; o2[{t}] = u2; o3[{t}] = u3;"
          )
        else:
          parts.append(f"""{{
          float dot = WAVE_UNIFORM_F(d[{t - a}] {scale_mul});
          float m_new = (dot > m[{t}]) ? dot : m[{t}];
          float alpha = fast_expf(m[{t}] - m_new);
          float p = fast_expf(dot - m_new);
          o0[{t}] = o0[{t}] * alpha + p * u0;
          o1[{t}] = o1[{t}] * alpha + p * u1;
          o2[{t}] = o2[{t}] * alpha + p * u2;
          o3[{t}] = o3[{t}] * alpha + p * u3;
          l[{t}] = WAVE_UNIFORM_F(l[{t}] * alpha + p);
          m[{t}] = WAVE_UNIFORM_F(m_new);
        }}""")
      parts.append("}")
    return "\n      ".join(p for p in parts if p)

  can_ballot_fast = (chunk >= 32 and (chunk % 32) == 0)
  if can_ballot_fast:
    n_cp_w = chunk // 32
    def _cp_ok(cp_var: str) -> str:
      if is_causal:
        return f"({cp_var} >= 0 && {cp_var} <= qpos[0] && (qpos[{t_blk - 1}] - {cp_var}) < {eff_win})"
      return f"({cp_var} >= 0 && (qpos[{t_blk - 1}] - {cp_var}) < {eff_win} && (qpos[0] - {cp_var}) > -{eff_win})"
    cp_checks = "\n    ".join(
      f"int cp{i} = cache_pos[j_start + {i * 32} + lane]; ok = ok && {_cp_ok(f'cp{i}')};"
      for i in range(n_cp_w)
    )
    fast_cache_block = f"""
  // Coalesced 1-ballot check across all {chunk} slots of this split (true on ~97% of splits at W=2048!):
  bool split_all_valid = false;
  if (j_end == j_start + {chunk}) {{
    bool ok = true;
    {cp_checks}
    split_all_valid = (__builtin_amdgcn_ballot_w32(ok) == 0xFFFFFFFFu);
  }}
  if (split_all_valid) {{
    // FAST PATH: ZERO cache_pos loads, ZERO branches in j=1..{chunk-2}, software-pipelined K/V prefetch, parallel DPP!
    {kv_ptr_t} ck_ptr = CK + ck_head_off + (size_t)j_start * {hd} + d0;
    {kv_ptr_t} cv_ptr = CV + ck_head_off + (size_t)j_start * {hd} + d0;
    {kv_vec_t} cur_k = *((const {kv_vec_t}*)ck_ptr);
    {kv_vec_t} cur_v = *((const {kv_vec_t}*)cv_ptr);
    {kv_vec_t} nxt_k = *((const {kv_vec_t}*)(ck_ptr + {hd}));
    {kv_vec_t} nxt_v = *((const {kv_vec_t}*)(cv_ptr + {hd}));
    {{
      {_make_fast_step(True)}
    }}
    cur_k = nxt_k; cur_v = nxt_v;
    #pragma nounroll
    for (int j = 1; j < {chunk - 1}; j++) {{
      nxt_k = *((const {kv_vec_t}*)(ck_ptr + (size_t)(j + 1) * {hd}));
      nxt_v = *((const {kv_vec_t}*)(cv_ptr + (size_t)(j + 1) * {hd}));
      {_make_fast_step(False)}
      cur_k = nxt_k; cur_v = nxt_v;
    }}
    {{
      {_make_fast_step(False)}
    }}
  }} else {{
    for (int j = j_start; j < j_end; j++) {{
      int cp = WAVE_UNIFORM(cache_pos[j]);
      if {skip_all_cond} continue;
      {kv_vec_t} cur_k = *((const {kv_vec_t}*)(CK + ck_head_off + (size_t)j * {hd} + d0));
      {kv_vec_t} cur_v = *((const {kv_vec_t}*)(CV + ck_head_off + (size_t)j * {hd} + d0));
      {slow_k_unpack}
      {unpack_v}
      #pragma unroll
      for (int t = 0; t < {t_blk}; t++) {{
        int dist = qpos[t] - cp;
        if {valid_t_cond} {{
          {q_dot_cache}
          float m_new = (dot > m[t]) ? dot : m[t];
          float alpha = (l[t] > 0.0f) ? fast_expf(m[t] - m_new) : 0.0f;
          float p = fast_expf(dot - m_new);
          o0[t] = o0[t] * alpha + p * u0;
          o1[t] = o1[t] * alpha + p * u1;
          o2[t] = o2[t] * alpha + p * u2;
          o3[t] = o3[t] * alpha + p * u3;
          l[t] = WAVE_UNIFORM_F(l[t] * alpha + p);
          m[t] = WAVE_UNIFORM_F(m_new);
        }}
      }}
    }}
  }}"""
  else:
    fast_cache_block = f"""
  for (int j = j_start; j < j_end; j++) {{
    int cp = WAVE_UNIFORM(cache_pos[j]);
    if {skip_all_cond} continue;
    {kv_vec_t} cur_k = *((const {kv_vec_t}*)(CK + ck_head_off + (size_t)j * {hd} + d0));
    {kv_vec_t} cur_v = *((const {kv_vec_t}*)(CV + ck_head_off + (size_t)j * {hd} + d0));
    {slow_k_unpack}
    {unpack_v}
    #pragma unroll
    for (int t = 0; t < {t_blk}; t++) {{
      int dist = qpos[t] - cp;
      if {valid_t_cond} {{
        {q_dot_cache}
        float m_new = (dot > m[t]) ? dot : m[t];
        float alpha = (l[t] > 0.0f) ? fast_expf(m[t] - m_new) : 0.0f;
        float p = fast_expf(dot - m_new);
        o0[t] = o0[t] * alpha + p * u0;
        o1[t] = o1[t] * alpha + p * u1;
        o2[t] = o2[t] * alpha + p * u2;
        o3[t] = o3[t] * alpha + p * u3;
        l[t] = WAVE_UNIFORM_F(l[t] * alpha + p);
        m[t] = WAVE_UNIFORM_F(m_new);
      }}
    }}
  }}"""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const float* __restrict__ Q,
    const float* __restrict__ KB,
    const float* __restrict__ VB,
    {kv_ptr_t} __restrict__ CK,
    {kv_ptr_t} __restrict__ CV,
    const int* __restrict__ cache_pos,
    const int* __restrict__ q_pos_arr) {{
  int hq   = (int)__ockl_get_group_id(0);
  int sp   = (int)__ockl_get_group_id(1);
  int lane = (int)__ockl_get_local_id(0);
  int hkv  = hq >> {gqa_shift};
  int d0   = lane * 4;

  int qpos0 = WAVE_UNIFORM(q_pos_arr[0]);
  int j_lim = (qpos0 < {kv_win}) ? qpos0 : {kv_win};
  int j_start = sp * {chunk};
  int j_end   = j_start + {chunk};
  if (j_end > j_lim) j_end = j_lim;

  size_t ml_base = ((size_t)hq * {n_splits} + (size_t)sp) * {t_blk * 2};
  if (sp > 0 && j_start >= j_lim) {{
    if (lane == 0) {{
      #pragma unroll
      for (int t = 0; t < {t_blk}; t++) {{
        part_ml[ml_base + t * 2 + 0] = -3.4028234e38f;
        part_ml[ml_base + t * 2 + 1] = 0.0f;
      }}
    }}
    return;
  }}

  const float sc = {scale:.10f}f;
  int qpos[{t_blk}];
  {q_decl}
  float m[{t_blk}], l[{t_blk}];
  float o0[{t_blk}], o1[{t_blk}], o2[{t_blk}], o3[{t_blk}];

  #pragma unroll
  for (int t = 0; t < {t_blk}; t++) {{
    qpos[t] = WAVE_UNIFORM(q_pos_arr[t]);
    {q_init}
    m[t] = -3.4028234e38f;
    l[t] = 0.0f;
    o0[t] = 0.0f; o1[t] = 0.0f; o2[t] = 0.0f; o3[t] = 0.0f;
  }}

  const size_t ck_head_off = (size_t)hkv * {kv_win * hd};
  {fast_cache_block}

  // Split 0 folds the T_blk intra-block KV keys directly (zero extra combine pass!)
  if (sp == 0) {{
    const size_t kb_head_off = (size_t)hkv * {t_blk * hd};
    #pragma unroll
    for (int bt = 0; bt < {t_blk}; bt++) {{
      const float* kbp = KB + kb_head_off + (size_t)bt * {hd} + d0;
      float4 kf = *((const float4*)kbp);
      const float* vbp = VB + kb_head_off + (size_t)bt * {hd} + d0;
      float4 vf = *((const float4*)vbp);
      #pragma unroll
      for (int t = {blk_t_start}; t < {t_blk}; t++) {{
        {q_dot_blk}
        float m_new = (dot > m[t]) ? dot : m[t];
        float alpha = (l[t] > 0.0f) ? fast_expf(m[t] - m_new) : 0.0f;
        float p = fast_expf(dot - m_new);
        o0[t] = o0[t] * alpha + p * vf.x;
        o1[t] = o1[t] * alpha + p * vf.y;
        o2[t] = o2[t] * alpha + p * vf.z;
        o3[t] = o3[t] * alpha + p * vf.w;
        l[t] = WAVE_UNIFORM_F(l[t] * alpha + p);
        m[t] = WAVE_UNIFORM_F(m_new);
      }}
    }}
  }}

  size_t o_base = ((size_t)hq * {n_splits} + (size_t)sp) * {t_blk * hd};
  #pragma unroll
  for (int t = 0; t < {t_blk}; t++) {{
    if (lane == 0) {{
      part_ml[ml_base + t * 2 + 0] = m[t];
      part_ml[ml_base + t * 2 + 1] = l[t];
    }}
    if (l[t] > 0.0f) {{
      float4 po;
      po.x = o0[t]; po.y = o1[t]; po.z = o2[t]; po.w = o3[t];
      *((float4*)(part_o + o_base + (size_t)t * {hd} + d0)) = po;
    }}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (hq, n_splits, 1), (32, 1, 1), kname


@functools.cache
def _gen_dflash_attn_comb(hq: int, t_blk: int, hd: int, n_splits: int, out_f16: bool = False):
  assert hd == 128 and n_splits >= 2
  out_t = "half" if out_f16 else "float"
  kname = f"rdna3_df_attn_c_h{hq}_t{t_blk}_s{n_splits}_{'h' if out_f16 else 'f'}"
  if out_f16:
    store_out = f"""
  half* op = out + (size_t)qt * {hq * hd} + (size_t)hq * {hd} + d0;
  op[0] = (half)(o0 * inv_l);
  op[1] = (half)(o1 * inv_l);
  op[2] = (half)(o2 * inv_l);
  op[3] = (half)(o3 * inv_l);"""
  else:
    store_out = f"""
  float* op = out + (size_t)qt * {hq * hd} + (size_t)hq * {hd} + d0;
  float4 res;
  res.x = o0 * inv_l; res.y = o1 * inv_l; res.z = o2 * inv_l; res.w = o3 * inv_l;
  *((float4*)op) = res;"""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    {out_t}* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml) {{
  int hq   = (int)__ockl_get_group_id(0);
  int qt   = (int)__ockl_get_group_id(1);
  int lane = (int)__ockl_get_local_id(0);
  int d0   = lane * 4;

  float m_max = -3.4028234e38f;
  for (int sp = 0; sp < {n_splits}; sp++) {{
    size_t ml_idx = (((size_t)hq * {n_splits} + (size_t)sp) * {t_blk} + (size_t)qt) * 2;
    float ls = WAVE_UNIFORM(part_ml[ml_idx + 1]);
    if (ls > 0.0f) {{
      float ms = WAVE_UNIFORM(part_ml[ml_idx + 0]);
      m_max = __builtin_fmaxf(m_max, ms);
    }}
  }}

  float l_tot = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (int sp = 0; sp < {n_splits}; sp++) {{
    size_t ml_idx = (((size_t)hq * {n_splits} + (size_t)sp) * {t_blk} + (size_t)qt) * 2;
    float ls = WAVE_UNIFORM(part_ml[ml_idx + 1]);
    if (ls <= 0.0f) continue;
    float ms = WAVE_UNIFORM(part_ml[ml_idx + 0]);
    float w = fast_expf(ms - m_max);
    size_t o_idx = (((size_t)hq * {n_splits} + (size_t)sp) * {t_blk} + (size_t)qt) * {hd} + d0;
    float4 po = *((const float4*)(part_o + o_idx));
    o0 += w * po.x;
    o1 += w * po.y;
    o2 += w * po.z;
    o3 += w * po.w;
    l_tot += w * ls;
  }}

  float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  {store_out}
}}
"""
  return _HIP_PREAMBLE + body, (hq, t_blk, 1), (32, 1, 1), kname


def rdna3_dflash_attn(
  q: Tensor,          # [1, Hq, T_blk, D]
  kb: Tensor,         # [1, Hkv, T_blk, D]
  vb: Tensor,         # [1, Hkv, T_blk, D]
  cache_k: Tensor,    # [1, Hkv, W, D]
  cache_v: Tensor,    # [1, Hkv, W, D]
  cache_pos: Tensor,  # [W] int32
  q_pos: Tensor,      # [T_blk] int32
  *,
  eff_win: int,
  is_causal: bool = True,
  out_f16: bool = False,
) -> Tensor:
  """Split-K Flash-Decode causal+sliding-window ring-cache attention -> ``[1, T_blk, Hq * D]`` fp32/fp16."""
  _, hq, t_blk, hd = (int(d) for d in q.shape)
  hkv = int(kb.shape[1])
  kv_win = int(cache_k.shape[2])
  if cache_k.dtype == dtypes.float16:
    kv_kind = "f16"
  elif cache_k.dtype == dtypes.bfloat16:
    kv_kind = "bf16"
  else:
    kv_kind = "f32"
  qf = _ensure_contig(q, dtypes.float32).reshape(hq, t_blk, hd)
  kbf = _ensure_contig(kb, dtypes.float32).reshape(hkv, t_blk, hd)
  vbf = _ensure_contig(vb, dtypes.float32).reshape(hkv, t_blk, hd)
  ck_in = cache_k.bitcast(dtypes.uint16).reshape(hkv, kv_win, hd) if kv_kind == "bf16" else cache_k.reshape(hkv, kv_win, hd)
  cv_in = cache_v.bitcast(dtypes.uint16).reshape(hkv, kv_win, hd) if kv_kind == "bf16" else cache_v.reshape(hkv, kv_win, hd)
  cp_in = _ensure_contig(cache_pos, dtypes.int32).reshape(kv_win)
  qp_in = _ensure_contig(q_pos, dtypes.int32).reshape(t_blk)
  out_dt = dtypes.float16 if out_f16 else dtypes.float32

  env_splits = int(os.environ.get("RDNA3_DFLASH_ATTN_SPLITS", "0"))
  if env_splits > 0:
    n_splits = env_splits
  elif kv_win >= 1024:
    n_splits = 32
  elif kv_win >= 256:
    n_splits = 16
  elif kv_win >= 64:
    n_splits = 4
  else:
    n_splits = 1

  if n_splits >= 2 and 1 <= t_blk <= 8:
    src_p, gs_p, ls_p, kn_p = _gen_dflash_attn_part(hq, hkv, t_blk, hd, kv_win, eff_win, is_causal, kv_kind, n_splits)
    part_o, part_ml = _launch_multi(
      [((hq, n_splits, t_blk, hd), dtypes.float32), ((hq, n_splits, t_blk, 2), dtypes.float32)],
      str(qf.device), kn_p, src_p, gs_p, ls_p,
      qf, kbf, vbf, ck_in, cv_in, cp_in, qp_in,
    )
    src_c, gs_c, ls_c, kn_c = _gen_dflash_attn_comb(hq, t_blk, hd, n_splits, out_f16)
    (out,) = _launch_multi(
      [((1, t_blk, hq * hd), out_dt)], str(qf.device), kn_c, src_c, gs_c, ls_c,
      part_o, part_ml,
    )
    return out

  src, gsize, lsize, kname = _gen_dflash_attn(hq, hkv, t_blk, hd, kv_win, eff_win, is_causal, kv_kind, out_f16)
  (out,) = _launch_multi(
    [((1, t_blk, hq * hd), out_dt)], str(qf.device), kname, src, gsize, lsize,
    qf, kbf, vbf, ck_in, cv_in, cp_in, qp_in,
  )
  return out


# =============================================================================
# 4. 2-Kernel Exact Pigeonhole Top-16 (Replaces ~95 Sequential Kernels -> 2!)
# =============================================================================
@functools.cache
def _gen_dflash_bmax(K: int, V: int, blk_size: int = 243):
  n_blks = (V + blk_size - 1) // blk_size
  kname = f"rdna3_df_bmax_k{K}_v{V}_bs{blk_size}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(64, 64))) {kname}(
    float* __restrict__ out_bmax,
    const float* __restrict__ logits) {{
  int b = (int)__ockl_get_group_id(0);
  int k = (int)__ockl_get_group_id(1);
  int tid = (int)__ockl_get_local_id(0);
  int wave = tid >> 5;
  int lane = tid & 31;

  int start = b * {blk_size};
  int end = start + {blk_size};
  if (end > {V}) end = {V};
  const float* row = logits + (size_t)k * {V};

  float mv = -3.4028234e38f;
  for (int i = start + tid; i < end; i += 64) {{
    float x = row[i];
    if (x > mv) mv = x;
  }}
  int dummy_idx = 0;
  wave32_argmax_tie_low(mv, dummy_idx);
  SHARED_MEM float sw[2];
  if (lane == 0) sw[wave] = mv;
  WG_BARRIER();
  if (tid == 0) {{
    float mx = sw[0] > sw[1] ? sw[0] : sw[1];
    out_bmax[k * {n_blks} + b] = mx;
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_blks, K, 1), (64, 1, 1), kname


@functools.cache
def _gen_dflash_top16(
  K: int,
  V: int,
  top_k: int = 16,
  blk_size: int = 243,
  shortlist_prefix: int = 0,
  special_base: int = 248040,
):
  n_blks = (V + blk_size - 1) // blk_size
  pool_sz = top_k * blk_size
  assert n_blks <= pool_sz
  sl_sfx = f"_sl{shortlist_prefix}" if shortlist_prefix > 0 else ""
  kname = f"rdna3_df_top{top_k}_k{K}_v{V}_bs{blk_size}{sl_sfx}"
  map_id_expr = (
    f"((best_g < {shortlist_prefix}) ? best_g : ({special_base} + (best_g - {shortlist_prefix})))"
    if shortlist_prefix > 0
    else "best_g"
  )
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    const float* __restrict__ bmax,
    const float* __restrict__ logits) {{
  int k = (int)__ockl_get_group_id(0);
  int tid = (int)__ockl_get_local_id(0);
  int wave = tid >> 5;
  int lane = tid & 31;

  SHARED_MEM float sv[{pool_sz}];
  SHARED_MEM int si[{pool_sz}];
  SHARED_MEM int s_blks[{top_k}];
  SHARED_MEM float w_v[8];
  SHARED_MEM int w_g[8];
  SHARED_MEM int w_s[8];

  // Phase 1: Load bmax[k, 0..n_blks-1] into sv[0..n_blks-1] and select exact top-k blocks
  const float* brow = bmax + (size_t)k * {n_blks};
  for (int i = tid; i < {n_blks}; i += 256) sv[i] = brow[i];
  WG_BARRIER();

  for (int r = 0; r < {top_k}; r++) {{
    float bv = -3.4028234e38f;
    int bi = {n_blks};
    for (int i = tid; i < {n_blks}; i += 256) {{
      float x = sv[i];
      if (x > bv || (x == bv && i < bi)) {{ bv = x; bi = i; }}
    }}
    wave32_argmax_tie_low(bv, bi);
    if (lane == 0) {{ w_v[wave] = bv; w_g[wave] = bi; }}
    WG_BARRIER();
    if (tid == 0) {{
      float best_v = w_v[0];
      int best_b = w_g[0];
      #pragma unroll
      for (int w = 1; w < 8; w++) {{
        if (w_v[w] > best_v || (w_v[w] == best_v && w_g[w] < best_b)) {{
          best_v = w_v[w]; best_b = w_g[w];
        }}
      }}
      s_blks[r] = best_b;
      sv[best_b] = -3.4028234e38f;
    }}
    WG_BARRIER();
  }}

  // Phase 2: Gather top_k * blk_size elements into (sv, si) in LDS
  const float* lrow = logits + (size_t)k * {V};
  for (int idx = tid; idx < {pool_sz}; idx += 256) {{
    int b_slot = idx / {blk_size};
    int off = idx - b_slot * {blk_size};
    int gid = s_blks[b_slot] * {blk_size} + off;
    sv[idx] = (gid < {V}) ? lrow[gid] : -3.4028234e38f;
    si[idx] = (gid < {V}) ? gid : {V + 1};
  }}
  WG_BARRIER();

  // Phase 3: Exact top_k extraction with lowest GLOBAL vocab ID tie-breaking!
  for (int r = 0; r < {top_k}; r++) {{
    float bv = -3.4028234e38f;
    int bg = {V + 1};
    int bs = 0;
    for (int idx = tid; idx < {pool_sz}; idx += 256) {{
      float x = sv[idx];
      int g = si[idx];
      if (x > bv || (x == bv && g < bg)) {{ bv = x; bg = g; bs = idx; }}
    }}
    wave32_argmax_slot_gid(bv, bg, bs);
    if (lane == 0) {{ w_v[wave] = bv; w_g[wave] = bg; w_s[wave] = bs; }}
    WG_BARRIER();
    if (tid == 0) {{
      float best_v = w_v[0];
      int best_g = w_g[0];
      int best_s = w_s[0];
      #pragma unroll
      for (int w = 1; w < 8; w++) {{
        if (w_v[w] > best_v || (w_v[w] == best_v && w_g[w] < best_g)) {{
          best_v = w_v[w]; best_g = w_g[w]; best_s = w_s[w];
        }}
      }}
      out_vals[k * {top_k} + r] = best_v;
      out_ids[k * {top_k} + r]  = {map_id_expr};
      sv[best_s] = -3.4028234e38f;
    }}
    WG_BARRIER();
  }}
}}
"""
  return _HIP_PREAMBLE + body, (K, 1, 1), (256, 1, 1), kname


def rdna3_dflash_topk16(
  logits_2d: Tensor,
  top_k: int = 16,
  *,
  shortlist_prefix: int = 0,
  special_base: int = 248040,
) -> tuple[Tensor, Tensor]:
  """2-kernel exact pigeonhole top-``k`` over ``(K, V)`` -> ``(top_vals [K, k] f32, top_ids [K, k] i32)``.

  When ``shortlist_prefix > 0``, remaps shortlist indices ``>= shortlist_prefix`` to
  ``special_base + (id - shortlist_prefix)`` at store time so downstream sees true global vocab IDs.
  """
  K, V = int(logits_2d.shape[0]), int(logits_2d.shape[1])
  dev = str(logits_2d.device)
  lf = _ensure_contig(logits_2d, dtypes.float32).reshape(K, V)
  blk_size = 243
  n_blks = (V + blk_size - 1) // blk_size
  src1, g1, l1, kn1 = _gen_dflash_bmax(K, V, blk_size)
  (bmax,) = _launch_multi([((K, n_blks), dtypes.float32)], dev, kn1, src1, g1, l1, lf)
  src2, g2, l2, kn2 = _gen_dflash_top16(K, V, top_k, blk_size, shortlist_prefix=shortlist_prefix, special_base=special_base)
  top_vals, top_ids = _launch_multi(
    [((K, top_k), dtypes.float32), ((K, top_k), dtypes.int32)], dev, kn2, src2, g2, l2, bmax, lf
  )
  return top_vals, top_ids


# =============================================================================
# 5. 1-WG Fused K-Step CandidateSelector Walk (Greedy & Stochastic, ~0.04 ms!)
# =============================================================================
@functools.cache
def _gen_dflash_selector(K: int, top_k: int, rank: int, greedy: bool, pack_out: bool = False):
  assert rank == 256 and top_k <= 32
  if pack_out:
    assert not greedy
  kname = f"rdna3_df_sel_{'greedy' if greedy else ('stoch_pk' if pack_out else 'stoch')}_k{K}_tk{top_k}_r{rank}"
  out_q_param = "" if (greedy or pack_out) else "float* __restrict__ out_q,"
  in_stoch_params = "" if greedy else """,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ rng_u_ptr"""

  if greedy:
    pick_code = f"""
      int best_c = 0;
      float best_s = s_scores[0];
      #pragma unroll
      for (int c = 1; c < {top_k}; c++) {{
        if (s_scores[c] > best_s) {{ best_s = s_scores[c]; best_c = c; }}
      }}
      int chosen = cand_ids[e * {top_k} + best_c];
      out_toks[e] = chosen;
      s_pred_tok = chosen;
    """
  else:
    q_store = (
      f"out_toks[{K} + e * {top_k} + c] = cand_ids[e * {top_k} + c]; out_toks[{K + K * top_k} + e * {top_k} + c] = __builtin_bit_cast(int, qv);"
      if pack_out else
      f"out_q[e * {top_k} + c] = qv;"
    )
    pick_code = f"""
      float temp = temp_ptr[0];
      if (temp < 1e-5f) temp = 1e-5f;
      float inv_t = 1.0f / temp;
      float mx = s_scores[0];
      #pragma unroll
      for (int c = 1; c < {top_k}; c++) {{
        if (s_scores[c] > mx) mx = s_scores[c];
      }}
      float exps[{top_k}];
      float z = 0.0f;
      #pragma unroll
      for (int c = 0; c < {top_k}; c++) {{
        float ev = fast_expf((s_scores[c] - mx) * inv_t);
        exps[c] = ev;
        z += ev;
      }}
      float inv_z = 1.0f / z;
      float u = rng_u_ptr[e];
      float cdf = 0.0f;
      int sel_c = {top_k - 1};
      int picked = 0;
      #pragma unroll
      for (int c = 0; c < {top_k}; c++) {{
        float qv = exps[c] * inv_z;
        {q_store}
        cdf += qv;
        if (!picked && u < cdf) {{ sel_c = c; picked = 1; }}
      }}
      int chosen = cand_ids[e * {top_k} + sel_c];
      out_toks[e] = chosen;
      s_pred_tok = chosen;
    """

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    int* __restrict__ out_toks,
    {out_q_param}
    const float* __restrict__ h_proj,
    const int* __restrict__ cand_ids,
    const float* __restrict__ unary_vals,
    const unsigned short* __restrict__ pred_cb,
    const unsigned short* __restrict__ succ_cb,
    const int* __restrict__ anchor_ptr{in_stoch_params}) {{
  int tid  = (int)__ockl_get_local_id(0);  // 0..255 == rank dim r
  int wave = tid >> 5;
  int lane = tid & 31;

  SHARED_MEM int s_pred_tok;
  SHARED_MEM float s_wsum[{top_k}][8];
  SHARED_MEM float s_scores[{top_k}];

  if (tid == 0) s_pred_tok = anchor_ptr[0];
  WG_BARRIER();

  for (int e = 0; e < {K}; e++) {{
    int ptok = WAVE_UNIFORM(s_pred_tok);
    float pv = bf16_to_f32(pred_cb[(size_t)ptok * {rank} + tid]);
    float ctx = pv * h_proj[e * {rank} + tid];

    #pragma unroll
    for (int c = 0; c < {top_k}; c++) {{
      int cid = WAVE_UNIFORM(cand_ids[e * {top_k} + c]);
      float sv = bf16_to_f32(succ_cb[(size_t)cid * {rank} + tid]);
      float wsum = wave32_sum(ctx * sv);
      if (lane == 0) s_wsum[c][wave] = wsum;
    }}
    WG_BARRIER();

    if (tid < {top_k}) {{
      float dot = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
      s_scores[tid] = unary_vals[e * {top_k} + tid] + dot;
    }}
    WG_BARRIER();

    if (tid == 0) {{
      {pick_code}
    }}
    WG_BARRIER();
  }}
}}
"""
  return _HIP_PREAMBLE + body, (1, 1, 1), (256, 1, 1), kname


def rdna3_dflash_selector(
  h_proj: Tensor,       # [K, 256] f32
  cand_ids: Tensor,     # [K, 16] i32
  unary_vals: Tensor,   # [K, 16] f32
  pred_cb: Tensor,      # [V, 256] bf16 (pinned host GTT or VRAM)
  succ_cb: Tensor,      # [V, 256] bf16 (pinned host GTT or VRAM)
  anchor_t: Tensor,     # [1] i32
  *,
  greedy: bool,
  temp_t: Tensor | None = None,  # [1] f32
  rng_u: Tensor | None = None,   # [K] f32
  pack_out: bool = False,
) -> tuple[Tensor, Tensor | None]:
  """1-WG fused K-step CandidateSelector walk -> ``(draft_toks [K] i32, q_rows [K, 16] f32 | None)``.

  When ``pack_out=True`` (stochastic), writes ``[K + 2*K*top_k]`` int32 packed directly
  (``draft_toks || cand_ids || q_rows.bitcast(i32)``) and returns ``(packed, None)``.
  """
  K, top_k = int(cand_ids.shape[0]), int(cand_ids.shape[1])
  rank = int(h_proj.shape[1])
  dev = str(h_proj.device)
  hp = _ensure_contig(h_proj, dtypes.float32).reshape(K, rank)
  ci = _ensure_contig(cand_ids, dtypes.int32).reshape(K, top_k)
  uv = _ensure_contig(unary_vals, dtypes.float32).reshape(K, top_k)
  # Zero-copy uint16 view of BF16 codebooks (avoids materializing 242.5 MiB PCIe bitcast copy!)
  pcb = pred_cb.reshape(-1) if pred_cb.dtype == dtypes.uint16 else pred_cb.bitcast(dtypes.uint16).reshape(-1)
  scb = succ_cb.reshape(-1) if succ_cb.dtype == dtypes.uint16 else succ_cb.bitcast(dtypes.uint16).reshape(-1)
  anc = _ensure_contig(anchor_t, dtypes.int32).reshape(1)
  src, gsize, lsize, kname = _gen_dflash_selector(K, top_k, rank, greedy, pack_out=pack_out)
  if greedy:
    (toks,) = _launch_multi([((K,), dtypes.int32)], dev, kname, src, gsize, lsize, hp, ci, uv, pcb, scb, anc)
    return toks, None
  assert temp_t is not None and rng_u is not None
  tp = _ensure_contig(temp_t, dtypes.float32).reshape(1)
  ru = _ensure_contig(rng_u, dtypes.float32).reshape(K)
  if pack_out:
    (packed,) = _launch_multi(
      [((K + 2 * K * top_k,), dtypes.int32)], dev, kname, src, gsize, lsize,
      hp, ci, uv, pcb, scb, anc, tp, ru,
    )
    return packed, None
  toks, q_rows = _launch_multi(
    [((K,), dtypes.int32), ((K, top_k), dtypes.float32)], dev, kname, src, gsize, lsize,
    hp, ci, uv, pcb, scb, anc, tp, ru,
  )
  return toks, q_rows


# =============================================================================
# 6. Fused DFlash-2 Backbone Microkernels (Cuts ~60 Tiny Kernels -> ~25!)
#    - rdna3_dflash_conv_prep        : 2-tap grouped causal conv -> fp16
#    - rdna3_dflash_conv_res_rmsnorm : conv.finish + residual_add + RMSNorm -> (f32, f16/f32)
#    - rdna3_dflash_qkv_norm_rope    : Q/K RMSNorm + NeoX RoPE + Q/K/V transpose (1 kernel!)
#    - rdna3_dflash_swiglu_f16       : FP32 SiLU(gate)*up -> fp16 directly!
# =============================================================================
@functools.cache
def _gen_dflash_conv_prep(T: int, hidden: int, group_size: int):
  assert hidden % group_size == 0 and T <= 8
  num_g = hidden // group_size
  gs_shift = group_size.bit_length() - 1
  assert (1 << gs_shift) == group_size
  kname = f"rdna3_df_convprep_t{T}_h{hidden}_g{group_size}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size({T * group_size}, {T * group_size}))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ x,
    const float* __restrict__ coeffs,
    const float* __restrict__ base0) {{
  int g   = (int)__ockl_get_group_id(0);
  int tid = (int)__ockl_get_local_id(0);
  int t   = tid >> {gs_shift};
  int gs  = tid & {group_size - 1};
  int h   = g * {group_size} + gs;

  // coeffs layout: [T, side=2, tap=2, G] -> side 0 tap 0 at t*(4*G)+g, tap 1 at t*(4*G)+G+g
  const float* cp = coeffs + (size_t)t * {4 * num_g};
  float c0 = base0[0 * {hidden} + h] + cp[g];
  float c1 = base0[1 * {hidden} + h] + cp[{num_g} + g];
  float x0 = (float)x[(size_t)t * {hidden} + h];
  float y  = c0 * x0;
  if (t > 0) {{
    float xm1 = (float)x[(size_t)(t - 1) * {hidden} + h];
    y += c1 * xm1;
  }}
  out[(size_t)t * {hidden} + h] = (half)y;
}}
"""
  return _HIP_PREAMBLE + body, (num_g, 1, 1), (T * group_size, 1, 1), kname


def rdna3_dflash_conv_prep(x_f16: Tensor, coeffs_f32: Tensor, base0_f32: Tensor, group_size: int = 16) -> Tensor:
  """1-kernel 2-tap grouped causal conv ``prepare``: ``[1, T, H] f16 -> [1, T, H] f16``."""
  B, T, H = (int(s) for s in x_f16.shape)
  assert B == 1
  xh = _ensure_contig(x_f16, dtypes.float16).reshape(T, H)
  cf = _ensure_contig(coeffs_f32, dtypes.float32).reshape(T, -1)
  b0 = _ensure_contig(base0_f32, dtypes.float32).reshape(-1)
  src, g, l, kn = _gen_dflash_conv_prep(T, H, group_size)
  (out,) = _launch_multi([((1, T, H), dtypes.float16)], str(xh.device), kn, src, g, l, xh, cf, b0)
  return out


@functools.cache
def _gen_dflash_conv_res_rmsnorm(
  T: int, hidden: int, group_size: int, eps: float, out_f16: bool, drop_first: bool = False
):
  assert hidden % 512 == 0 and hidden % group_size == 0 and (group_size % 4) == 0
  num_g = hidden // group_size
  n_v4 = hidden // 512  # 128 threads x 4 floats = 512 elems/iter -> 4 iters for H=2048!
  inv_h = 1.0 / float(hidden)
  out_t = "half" if out_f16 else "float"
  n_out_t = (T - 1) if drop_first else T
  assert n_out_t >= 1
  kname = f"rdna3_df_convresnorm_t{T}_h{hidden}_g{group_size}_{'h' if out_f16 else 'f'}{'_df1' if drop_first else ''}"
  t_expr = "((int)__ockl_get_group_id(0) + 1)" if drop_first else "(int)__ockl_get_group_id(0)"
  x_next_param = "" if drop_first else "float* __restrict__ x_next,"
  x_next_store = "" if drop_first else f"*((float4*)(x_next + (size_t)t * {hidden} + h)) = xn;"
  h_store = (
    f"""
    u2_a2 hpack;
    hpack[0] = pack_f2_h2(vals[k].x * rstd * nw.x, vals[k].y * rstd * nw.y);
    hpack[1] = pack_f2_h2(vals[k].z * rstd * nw.z, vals[k].w * rstd * nw.w);
    *((u2_a2*)(h_next + (size_t)out_t * {hidden} + h)) = hpack;"""
    if out_f16 else
    f"""
    float4 ho;
    ho.x = vals[k].x * rstd * nw.x; ho.y = vals[k].y * rstd * nw.y;
    ho.z = vals[k].z * rstd * nw.z; ho.w = vals[k].w * rstd * nw.w;
    *((float4*)(h_next + (size_t)out_t * {hidden} + h)) = ho;"""
  )
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    {x_next_param}
    {out_t}* __restrict__ h_next,
    const float* __restrict__ x_res,
    const float* __restrict__ sub_out,
    const float* __restrict__ coeffs,
    const float* __restrict__ base1,
    const float* __restrict__ norm_w) {{
  int out_t = (int)__ockl_get_group_id(0);
  int t     = {t_expr};
  int tid   = (int)__ockl_get_local_id(0);
  int wave  = tid >> 5;
  int lane  = tid & 31;

  // coeffs side 1: tap 0 at t*(4*G) + 2*G + g, tap 1 at t*(4*G) + 3*G + g
  const float* cp = coeffs + (size_t)t * {4 * num_g} + {2 * num_g};
  float4 vals[{n_v4}];
  float ss = 0.0f;
  if (t > 0) {{
    #pragma unroll
    for (int k = 0; k < {n_v4}; k++) {{
      int h = tid * 4 + k * 512;
      int g = h / {group_size};
      float dc0 = cp[g];
      float dc1 = cp[{num_g} + g];
      float4 b0  = *((const float4*)(base1 + h));
      float4 b1  = *((const float4*)(base1 + {hidden} + h));
      float4 s0  = *((const float4*)(sub_out + (size_t)t * {hidden} + h));
      float4 sm1 = *((const float4*)(sub_out + (size_t)(t - 1) * {hidden} + h));
      float4 xr  = *((const float4*)(x_res + (size_t)t * {hidden} + h));
      float4 xn;
      xn.x = xr.x + (b0.x + dc0) * s0.x + (b1.x + dc1) * sm1.x;
      xn.y = xr.y + (b0.y + dc0) * s0.y + (b1.y + dc1) * sm1.y;
      xn.z = xr.z + (b0.z + dc0) * s0.z + (b1.z + dc1) * sm1.z;
      xn.w = xr.w + (b0.w + dc0) * s0.w + (b1.w + dc1) * sm1.w;
      vals[k] = xn;
      {x_next_store}
      ss += xn.x * xn.x + xn.y * xn.y + xn.z * xn.z + xn.w * xn.w;
    }}
  }} else {{
    #pragma unroll
    for (int k = 0; k < {n_v4}; k++) {{
      int h = tid * 4 + k * 512;
      int g = h / {group_size};
      float dc0 = cp[g];
      float4 b0 = *((const float4*)(base1 + h));
      float4 s0 = *((const float4*)(sub_out + h));
      float4 xr = *((const float4*)(x_res + h));
      float4 xn;
      xn.x = xr.x + (b0.x + dc0) * s0.x;
      xn.y = xr.y + (b0.y + dc0) * s0.y;
      xn.z = xr.z + (b0.z + dc0) * s0.z;
      xn.w = xr.w + (b0.w + dc0) * s0.w;
      vals[k] = xn;
      {x_next_store}
      ss += xn.x * xn.x + xn.y * xn.y + xn.z * xn.z + xn.w * xn.w;
    }}
  }}

  float wsum = wave32_sum(ss);
  SHARED_MEM float sw[4];
  if (lane == 0) sw[wave] = wsum;
  WG_BARRIER();
  float tot = sw[0] + sw[1] + sw[2] + sw[3];
  float rstd = __builtin_amdgcn_rsqf(tot * {inv_h:.12e}f + {eps:.10e}f);

  #pragma unroll
  for (int k = 0; k < {n_v4}; k++) {{
    int h = tid * 4 + k * 512;
    float4 nw = *((const float4*)(norm_w + h));
    {h_store}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_out_t, 1, 1), (128, 1, 1), kname


def rdna3_dflash_conv_res_rmsnorm(
  x_res: Tensor,
  sub_out: Tensor,
  coeffs: Tensor,
  base1: Tensor,
  norm_w: Tensor,
  *,
  group_size: int = 16,
  eps: float = 1e-6,
  out_f16: bool = True,
  drop_first: bool = False,
) -> tuple[Tensor, Tensor]:
  """1-kernel vectorized ``conv.finish + residual_add + next RMSNorm`` -> ``(x_next f32, h_next f16|f32)``.

  When ``drop_first=True`` (last layer), skips ``t=0`` and ``x_next`` writes, returning
  ``(x_res, pred_h [1, T-1, H])`` directly (eliminates ``pred_h`` slice copy!).
  """
  B, T, H = (int(s) for s in x_res.shape)
  assert B == 1
  xr = _ensure_contig(x_res, dtypes.float32).reshape(T, H)
  so = _ensure_contig(sub_out, dtypes.float32).reshape(T, H)
  cf = _ensure_contig(coeffs, dtypes.float32).reshape(T, -1)
  b1 = _ensure_contig(base1, dtypes.float32).reshape(-1)
  nw = _ensure_contig(norm_w, dtypes.float32).reshape(H)
  src, g, l, kn = _gen_dflash_conv_res_rmsnorm(T, H, group_size, float(eps), out_f16, drop_first=drop_first)
  h_dt = dtypes.float16 if out_f16 else dtypes.float32
  if drop_first:
    (h_next,) = _launch_multi(
      [((1, T - 1, H), h_dt)], str(xr.device), kn, src, g, l,
      xr, so, cf, b1, nw,
    )
    return x_res, h_next
  x_next, h_next = _launch_multi(
    [((1, T, H), dtypes.float32), ((1, T, H), h_dt)], str(xr.device), kn, src, g, l,
    xr, so, cf, b1, nw,
  )
  return x_next, h_next


@functools.cache
def _gen_dflash_qkv_norm_rope(hq: int, hkv: int, T: int, hd: int, eps: float):
  assert hd == 128
  half_d = hd // 2
  q_dim = hq * hd
  kv_dim = hkv * hd
  tot_dim = q_dim + 2 * kv_dim
  tot_heads = hq + 2 * hkv
  inv_hd = 1.0 / float(hd)
  kname = f"rdna3_df_qkvnrope_hq{hq}_kv{hkv}_t{T}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ cos_arr,
    const float* __restrict__ sin_arr) {{
  int h_idx = (int)__ockl_get_group_id(0);
  int t     = (int)__ockl_get_group_id(1);
  int lane  = (int)__ockl_get_local_id(0);  // 0..31 -> handles pairs (lane, lane+64) and (lane+32, lane+96)

  const float* src = qkv + (size_t)t * {tot_dim} + (size_t)h_idx * {hd};
  float a0 = src[lane];
  float a1 = src[lane + 32];
  float b0 = src[lane + 64];
  float b1 = src[lane + 96];

  if (h_idx >= {hq + hkv}) {{
    int hv = h_idx - {hq + hkv};
    float* dst = v_out + ((size_t)hv * {T} + t) * {hd};
    dst[lane]      = a0;
    dst[lane + 32] = a1;
    dst[lane + 64] = b0;
    dst[lane + 96] = b1;
    return;
  }}

  float ss = wave32_sum(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
  float rstd = __builtin_amdgcn_rsqf(ss * {inv_hd:.12e}f + {eps:.10e}f);
  const float* nw = (h_idx < {hq}) ? q_norm : k_norm;
  a0 = a0 * rstd * nw[lane];
  a1 = a1 * rstd * nw[lane + 32];
  b0 = b0 * rstd * nw[lane + 64];
  b1 = b1 * rstd * nw[lane + 96];

  const float* cp = cos_arr + (size_t)t * {half_d};
  const float* sp = sin_arr + (size_t)t * {half_d};
  float c0 = cp[lane],      s0 = sp[lane];
  float c1 = cp[lane + 32], s1 = sp[lane + 32];

  float oa0 = a0 * c0 - b0 * s0;
  float ob0 = b0 * c0 + a0 * s0;
  float oa1 = a1 * c1 - b1 * s1;
  float ob1 = b1 * c1 + a1 * s1;

  float* dst = (h_idx < {hq})
    ? (q_out + ((size_t)h_idx * {T} + t) * {hd})
    : (k_out + ((size_t)(h_idx - {hq}) * {T} + t) * {hd});
  dst[lane]      = oa0;
  dst[lane + 32] = oa1;
  dst[lane + 64] = ob0;
  dst[lane + 96] = ob1;
}}
"""
  return _HIP_PREAMBLE + body, (tot_heads, T, 1), (32, 1, 1), kname


def rdna3_dflash_qkv_norm_rope(
  qkv: Tensor,      # [1, T, (Hq + 2*Hkv)*128] f32
  q_norm: Tensor,   # [128] f32
  k_norm: Tensor,   # [128] f32
  cos: Tensor,      # [1, 1, T, 64] f32
  sin: Tensor,      # [1, 1, T, 64] f32
  *,
  hq: int = 16,
  hkv: int = 2,
  hd: int = 128,
  eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
  """1-kernel fused Q/K RMSNorm + NeoX RoPE + Q/K/V transpose -> ``(q, k, v)`` f32."""
  B, T, _ = (int(s) for s in qkv.shape)
  assert B == 1 and hd == 128
  qf = _ensure_contig(qkv, dtypes.float32).reshape(T, -1)
  qn = _ensure_contig(q_norm, dtypes.float32).reshape(hd)
  kn_w = _ensure_contig(k_norm, dtypes.float32).reshape(hd)
  cf = _ensure_contig(cos, dtypes.float32).reshape(T, hd // 2)
  sf = _ensure_contig(sin, dtypes.float32).reshape(T, hd // 2)
  src, g, l, kn = _gen_dflash_qkv_norm_rope(hq, hkv, T, hd, float(eps))
  q_out, k_out, v_out = _launch_multi(
    [((1, hq, T, hd), dtypes.float32), ((1, hkv, T, hd), dtypes.float32), ((1, hkv, T, hd), dtypes.float32)],
    str(qf.device), kn, src, g, l, qf, qn, kn_w, cf, sf,
  )
  return q_out, k_out, v_out


@functools.cache
def _gen_dflash_swiglu_f16(T: int, inter: int):
  assert inter % 64 == 0
  n_wg = inter // 64
  kname = f"rdna3_df_swiglu_t{T}_i{inter}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(64, 64))) {kname}(
    half* __restrict__ out,
    const float* __restrict__ gu) {{
  int idx = (int)__ockl_get_group_id(0) * 64 + (int)__ockl_get_local_id(0);
  int t   = (int)__ockl_get_group_id(1);
  const float* row = gu + (size_t)t * {2 * inter};
  float g = row[idx];
  float u = row[{inter} + idx];
  float s = g / (1.0f + fast_expf(-g));
  out[(size_t)t * {inter} + idx] = (half)(s * u);
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, T, 1), (64, 1, 1), kname


def rdna3_dflash_swiglu_f16(gu: Tensor, inter: int) -> Tensor:
  """1-kernel FP32 ``SiLU(gate) * up`` -> ``[1, T, inter]`` fp16 directly ready for ``down_proj``."""
  B, T, _ = (int(s) for s in gu.shape)
  assert B == 1
  gf = _ensure_contig(gu, dtypes.float32).reshape(T, 2 * inter)
  src, g, l, kn = _gen_dflash_swiglu_f16(T, inter)
  (out,) = _launch_multi([((1, T, inter), dtypes.float16)], str(gf.device), kn, src, g, l, gf)
  return out


@functools.cache
def _gen_dflash_rmsnorm_f16(T: int, hidden: int, eps: float, in_f16: bool):
  assert hidden % 128 == 0
  epl = hidden // 128
  inv_h = 1.0 / float(hidden)
  in_t = "half" if in_f16 else "float"
  kname = f"rdna3_df_rmsnorm_t{T}_h{hidden}_{'h' if in_f16 else 'f'}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    float* __restrict__ x_out,
    half* __restrict__ h_out,
    const {in_t}* __restrict__ x_in,
    const float* __restrict__ norm_w) {{
  int t    = (int)__ockl_get_group_id(0);
  int tid  = (int)__ockl_get_local_id(0);
  int wave = tid >> 5;
  int lane = tid & 31;

  float vals[{epl}];
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < {epl}; k++) {{
    int h = tid + k * 128;
    float v = (float)x_in[(size_t)t * {hidden} + h];
    vals[k] = v;
    x_out[(size_t)t * {hidden} + h] = v;
    ss += v * v;
  }}
  float wsum = wave32_sum(ss);
  SHARED_MEM float sw[4];
  if (lane == 0) sw[wave] = wsum;
  WG_BARRIER();
  float tot = sw[0] + sw[1] + sw[2] + sw[3];
  float rstd = __builtin_amdgcn_rsqf(tot * {inv_h:.12e}f + {eps:.10e}f);
  #pragma unroll
  for (int k = 0; k < {epl}; k++) {{
    int h = tid + k * 128;
    h_out[(size_t)t * {hidden} + h] = (half)(vals[k] * rstd * norm_w[h]);
  }}
}}
"""
  return _HIP_PREAMBLE + body, (T, 1, 1), (128, 1, 1), kname


def rdna3_dflash_rmsnorm_f16(x: Tensor, norm_w: Tensor, *, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
  """1-kernel entry cast + RMSNorm -> ``(x_f32 [1, T, H], h_f16 [1, T, H])``."""
  B, T, H = (int(s) for s in x.shape)
  assert B == 1
  in_f16 = (x.dtype == dtypes.float16)
  xi = _ensure_contig(x, dtypes.float16 if in_f16 else dtypes.float32).reshape(T, H)
  nw = _ensure_contig(norm_w, dtypes.float32).reshape(H)
  src, g, l, kn = _gen_dflash_rmsnorm_f16(T, H, float(eps), in_f16)
  x_out, h_out = _launch_multi(
    [((1, T, H), dtypes.float32), ((1, T, H), dtypes.float16)], str(xi.device), kn, src, g, l, xi, nw
  )
  return x_out, h_out


def _launch_inplace(
  out_tensors: list[Tensor],
  kname: str,
  src: str,
  gsize: tuple[int, int, int],
  lsize: tuple[int, int, int],
  *inputs: Tensor,
) -> tuple[Tensor, ...]:
  n_out = len(out_tensors)
  def fxn(*params: UOp) -> UOp:
    bparams = tuple(p.base for p in params)
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize,
      params=bparams, globals=tuple(range(len(bparams))),
      outs=tuple(range(n_out)), ins=tuple(range(n_out, len(bparams))),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)
  res = Tensor.custom_kernel(*out_tensors, *inputs, fxn=fxn)
  return tuple(res[:n_out])


@functools.cache
def _gen_dflash_kv_scatter(hkv: int, max_t: int, hd: int, kv_win: int, eps: float, kv_kind: str, update_pos: bool):
  assert hd == 128
  half_d = hd // 2
  tot_dim = 2 * hkv * hd
  inv_hd = 1.0 / float(hd)
  kname = f"rdna3_df_kvscat_kv{hkv}_t{max_t}_w{kv_win}_{kv_kind}_p{int(update_pos)}"
  if kv_kind == "f16":
    kv_ptr_t = "half*"
    def cvt(v: str) -> str: return f"(half)({v})"
  elif kv_kind == "bf16":
    kv_ptr_t = "unsigned short*"
    def cvt(v: str) -> str: return f"(unsigned short)((__builtin_bit_cast(unsigned int, (float)({v})) + 0x7FFFu + ((__builtin_bit_cast(unsigned int, (float)({v})) >> 16u) & 1u)) >> 16u)"
  else:
    kv_ptr_t = "float*"
    def cvt(v: str) -> str: return f"(float)({v})"

  pos_param = "int* __restrict__ cache_pos," if update_pos else ""
  pos_write = "if (h == 0 && lane == 0) cache_pos[slot] = pos;" if update_pos else ""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    {kv_ptr_t} __restrict__ cache_k,
    {kv_ptr_t} __restrict__ cache_v,
    {pos_param}
    const float* __restrict__ kv,
    const float* __restrict__ k_norm,
    const float* __restrict__ cos_arr,
    const float* __restrict__ sin_arr,
    const int* __restrict__ sp_ptr,
    const int* __restrict__ nc_ptr) {{
  int h    = (int)__ockl_get_group_id(0);
  int t    = (int)__ockl_get_group_id(1);
  int lane = (int)__ockl_get_local_id(0);

  int nc = WAVE_UNIFORM(nc_ptr[0]);
  if (t >= nc) return;
  int sp   = WAVE_UNIFORM(sp_ptr[0]);
  int pos  = sp + t;
  int slot = pos % {kv_win};
  {pos_write}

  const float* ks = kv + (size_t)t * {tot_dim} + (size_t)h * {hd};
  float a0 = ks[lane], a1 = ks[lane + 32], b0 = ks[lane + 64], b1 = ks[lane + 96];
  float ss = wave32_sum(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
  float rstd = __builtin_amdgcn_rsqf(ss * {inv_hd:.12e}f + {eps:.10e}f);
  a0 = a0 * rstd * k_norm[lane];
  a1 = a1 * rstd * k_norm[lane + 32];
  b0 = b0 * rstd * k_norm[lane + 64];
  b1 = b1 * rstd * k_norm[lane + 96];

  const float* cp = cos_arr + (size_t)t * {half_d};
  const float* sp_sin = sin_arr + (size_t)t * {half_d};
  float c0 = cp[lane],      s0 = sp_sin[lane];
  float c1 = cp[lane + 32], s1 = sp_sin[lane + 32];
  float oa0 = a0 * c0 - b0 * s0, ob0 = b0 * c0 + a0 * s0;
  float oa1 = a1 * c1 - b1 * s1, ob1 = b1 * c1 + a1 * s1;

  size_t dst_off = ((size_t)h * {kv_win} + (size_t)slot) * {hd};
  {kv_ptr_t} dk = cache_k + dst_off;
  dk[lane]      = {cvt("oa0")};
  dk[lane + 32] = {cvt("oa1")};
  dk[lane + 64] = {cvt("ob0")};
  dk[lane + 96] = {cvt("ob1")};

  const float* vs = kv + (size_t)t * {tot_dim} + (size_t)({hkv} + h) * {hd};
  {kv_ptr_t} dv = cache_v + dst_off;
  dv[lane]      = {cvt("vs[lane]")};
  dv[lane + 32] = {cvt("vs[lane + 32]")};
  dv[lane + 64] = {cvt("vs[lane + 64]")};
  dv[lane + 96] = {cvt("vs[lane + 96]")};
}}
"""
  return _HIP_PREAMBLE + body, (hkv, max_t, 1), (32, 1, 1), kname


def rdna3_dflash_kv_scatter(
  cache_k: Tensor,    # [1, Hkv, W, D] persistent buffer
  cache_v: Tensor,    # [1, Hkv, W, D] persistent buffer
  kv: Tensor,         # [1, max_t, 2*Hkv*D] f32
  k_norm: Tensor,     # [D] f32
  cos: Tensor,        # [1, 1, max_t, D//2] f32
  sin: Tensor,        # [1, 1, max_t, D//2] f32
  sp_t: Tensor,       # [1] int32
  nc_t: Tensor,       # [1] int32
  *,
  cache_pos: Tensor | None = None,  # [W] int32 (pass on layer 0 only!)
  eps: float = 1e-6,
) -> tuple[Tensor, ...]:
  """1-kernel in-place ``k_norm + NeoX RoPE + ring scatter`` into ``cache_k/v[/pos]`` (touches only ``nc`` rows!)."""
  _, hkv, kv_win, hd = (int(d) for d in cache_k.shape)
  max_t = int(kv.shape[1])
  if cache_k.dtype == dtypes.float16:
    kv_kind = "f16"
  elif cache_k.dtype == dtypes.bfloat16:
    kv_kind = "bf16"
  else:
    kv_kind = "f32"
  kvf = _ensure_contig(kv, dtypes.float32).reshape(max_t, 2 * hkv * hd)
  knf = _ensure_contig(k_norm, dtypes.float32).reshape(hd)
  cf = _ensure_contig(cos, dtypes.float32).reshape(max_t, hd // 2)
  sf = _ensure_contig(sin, dtypes.float32).reshape(max_t, hd // 2)
  spt = _ensure_contig(sp_t, dtypes.int32).reshape(1)
  nct = _ensure_contig(nc_t, dtypes.int32).reshape(1)
  outs = [cache_k, cache_v] if cache_pos is None else [cache_k, cache_v, cache_pos]
  src, g, l, kn = _gen_dflash_kv_scatter(hkv, max_t, hd, kv_win, float(eps), kv_kind, cache_pos is not None)
  return _launch_inplace(outs, kn, src, g, l, kvf, knf, cf, sf, spt, nct)


@functools.cache
def _gen_dflash_kv_scatter_tree(hkv: int, max_t: int, hd: int, kv_win: int, eps: float, kv_kind: str, update_pos: bool):
  """Tree-path gather + k_norm + NeoX RoPE + ring scatter reading canonical ``io_commit_meta`` (``[16] u32``).

  ``commit_meta[0] = win_len (1..min(max_t, 8))``,
  ``commit_meta[1] = win_path_pack`` where nibble ``t`` (``(path_pack >> (4*t)) & 0xF``)
  gives the DFS slot ``src_row in 0..max_t-1`` committed to ring position ``sp + t``.
  """
  assert hd == 128
  half_d = hd // 2
  tot_dim = 2 * hkv * hd
  inv_hd = 1.0 / float(hd)
  n_steps = min(max_t, 8)
  kname = f"rdna3_df_kvscat_tree_kv{hkv}_t{max_t}_w{kv_win}_{kv_kind}_p{int(update_pos)}"
  if kv_kind == "f16":
    kv_ptr_t = "half*"
    def cvt(v: str) -> str: return f"(half)({v})"
  elif kv_kind == "bf16":
    kv_ptr_t = "unsigned short*"
    def cvt(v: str) -> str: return f"(unsigned short)((__builtin_bit_cast(unsigned int, (float)({v})) + 0x7FFFu + ((__builtin_bit_cast(unsigned int, (float)({v})) >> 16u) & 1u)) >> 16u)"
  else:
    kv_ptr_t = "float*"
    def cvt(v: str) -> str: return f"(float)({v})"

  pos_param = "int* __restrict__ cache_pos," if update_pos else ""
  pos_write = "if (h == 0 && lane == 0) cache_pos[slot] = pos;" if update_pos else ""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    {kv_ptr_t} __restrict__ cache_k,
    {kv_ptr_t} __restrict__ cache_v,
    {pos_param}
    const float* __restrict__ kv,
    const float* __restrict__ k_norm,
    const float* __restrict__ cos_arr,
    const float* __restrict__ sin_arr,
    const int* __restrict__ sp_ptr,
    const unsigned int* __restrict__ commit_meta) {{
  int h    = (int)__ockl_get_group_id(0);
  int t    = (int)__ockl_get_group_id(1);
  int lane = (int)__ockl_get_local_id(0);

  int win_len = (int)WAVE_UNIFORM(commit_meta[0]);
  if (t >= win_len) return;
  unsigned int path_pack = WAVE_UNIFORM(commit_meta[1]);
  int src_row = (int)((path_pack >> (unsigned int)(t << 2)) & 0xFu);
  if (src_row >= {max_t}) src_row = {max_t - 1};
  int sp   = WAVE_UNIFORM(sp_ptr[0]);
  int pos  = sp + t;
  int slot = pos % {kv_win};
  {pos_write}

  const float* ks = kv + (size_t)src_row * {tot_dim} + (size_t)h * {hd};
  float a0 = ks[lane], a1 = ks[lane + 32], b0 = ks[lane + 64], b1 = ks[lane + 96];
  float ss = wave32_sum(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
  float rstd = __builtin_amdgcn_rsqf(ss * {inv_hd:.12e}f + {eps:.10e}f);
  a0 = a0 * rstd * k_norm[lane];
  a1 = a1 * rstd * k_norm[lane + 32];
  b0 = b0 * rstd * k_norm[lane + 64];
  b1 = b1 * rstd * k_norm[lane + 96];

  const float* cp = cos_arr + (size_t)t * {half_d};
  const float* sp_sin = sin_arr + (size_t)t * {half_d};
  float c0 = cp[lane],      s0 = sp_sin[lane];
  float c1 = cp[lane + 32], s1 = sp_sin[lane + 32];
  float oa0 = a0 * c0 - b0 * s0, ob0 = b0 * c0 + a0 * s0;
  float oa1 = a1 * c1 - b1 * s1, ob1 = b1 * c1 + a1 * s1;

  size_t dst_off = ((size_t)h * {kv_win} + (size_t)slot) * {hd};
  {kv_ptr_t} dk = cache_k + dst_off;
  dk[lane]      = {cvt("oa0")};
  dk[lane + 32] = {cvt("oa1")};
  dk[lane + 64] = {cvt("ob0")};
  dk[lane + 96] = {cvt("ob1")};

  const float* vs = kv + (size_t)src_row * {tot_dim} + (size_t)({hkv} + h) * {hd};
  {kv_ptr_t} dv = cache_v + dst_off;
  dv[lane]      = {cvt("vs[lane]")};
  dv[lane + 32] = {cvt("vs[lane + 32]")};
  dv[lane + 64] = {cvt("vs[lane + 64]")};
  dv[lane + 96] = {cvt("vs[lane + 96]")};
}}
"""
  return _HIP_PREAMBLE + body, (hkv, n_steps, 1), (32, 1, 1), kname


def rdna3_dflash_kv_scatter_tree(
  cache_k: Tensor,      # [1, Hkv, W, D] persistent buffer
  cache_v: Tensor,      # [1, Hkv, W, D] persistent buffer
  kv: Tensor,           # [1, max_t, 2*Hkv*D] f32
  k_norm: Tensor,       # [D] f32
  cos: Tensor,          # [1, 1, min(max_t, 8), D//2] f32
  sin: Tensor,          # [1, 1, min(max_t, 8), D//2] f32
  sp_t: Tensor,         # [1] int32
  commit_meta: Tensor,  # [16] uint32 canonical io_commit_meta
  *,
  cache_pos: Tensor | None = None,  # [W] int32 (pass on layer 0 only!)
  eps: float = 1e-6,
) -> tuple[Tensor, ...]:
  """1-kernel tree-path gather + ``k_norm`` + NeoX RoPE + ring scatter reading ``io_commit_meta``."""
  _, hkv, kv_win, hd = (int(d) for d in cache_k.shape)
  max_t = int(kv.shape[1])
  n_steps = min(max_t, 8)
  if cache_k.dtype == dtypes.float16:
    kv_kind = "f16"
  elif cache_k.dtype == dtypes.bfloat16:
    kv_kind = "bf16"
  else:
    kv_kind = "f32"
  kvf = _ensure_contig(kv, dtypes.float32).reshape(max_t, 2 * hkv * hd)
  knf = _ensure_contig(k_norm, dtypes.float32).reshape(hd)
  cf = _ensure_contig(cos, dtypes.float32).reshape(n_steps, hd // 2)
  sf = _ensure_contig(sin, dtypes.float32).reshape(n_steps, hd // 2)
  spt = _ensure_contig(sp_t, dtypes.int32).reshape(1)
  cm = _ensure_contig(
    commit_meta.bitcast(dtypes.uint32) if commit_meta.dtype == dtypes.int32 else commit_meta,
    dtypes.uint32,
  ).reshape(-1)
  outs = [cache_k, cache_v] if cache_pos is None else [cache_k, cache_v, cache_pos]
  src, g, l, kn = _gen_dflash_kv_scatter_tree(hkv, max_t, hd, kv_win, float(eps), kv_kind, cache_pos is not None)
  return _launch_inplace(outs, kn, src, g, l, kvf, knf, cf, sf, spt, cm)


# =============================================================================
# 7. Fast 4/8-Wave FP16/BF16 Dense Linear (selector_hidden_proj 256x2048 -> ~8 us!)
#    + 1-Kernel Fused RoPE cos/sin (replaces 2x E_4_16_4 -> 1 kernel!)
# =============================================================================
@functools.cache
def _gen_dflash_dense(out_features: int, in_features: int, T: int, w_is_f16: bool, x_is_f16: bool):
  assert in_features % 2048 == 0 and 1 <= T <= 8
  use_w8 = (T >= 5)
  waves_per_row = 8 if use_w8 else 4
  n_chunks = in_features // 2048
  rows_per_wg = 4 if out_features >= 128 else 2
  n_wg = (out_features + rows_per_wg - 1) // rows_per_wg
  lsize = (32, waves_per_row, 1)
  total_threads = 32 * waves_per_row
  w_ptr_t = "const half*" if w_is_f16 else "const unsigned short*"
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  sfx = f"w{waves_per_row}_t{T}_{'h' if w_is_f16 else 'b'}{'h' if x_is_f16 else 'f'}"
  kname = f"rdna3_df_dense_c{n_chunks}_r{rows_per_wg}_o{out_features}_i{in_features}_{sfx}"
  epl = 8 if use_w8 else 16
  nh2 = epl // 2
  acc_op = "=" if n_chunks == 1 else "+="
  epilogue_w_pragma = "#pragma unroll"
  init_smem = "" if n_chunks == 1 else f"""
  if (lane == 0) {{
    #pragma nounroll
    for (int r = 0; r < {rows_per_wg}; r++) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) smem[smem_base + r * {T} + t] = 0.0f;
    }}
  }}"""
  chunk_hdr = f"#pragma nounroll\n  for (int ch = 0; ch < {n_chunks}; ch++) {{" if n_chunks > 1 else "  { int ch = 0;"

  if w_is_f16:
    load_x = (
      f"u4_a2 xv0 = *((const u4_a2*)(xp)); xh[t][0]=xv0[0]; xh[t][1]=xv0[1]; xh[t][2]=xv0[2]; xh[t][3]=xv0[3];"
      + ("" if use_w8 else " u4_a2 xv1 = *((const u4_a2*)(xp + 8)); xh[t][4]=xv1[0]; xh[t][5]=xv1[1]; xh[t][6]=xv1[2]; xh[t][7]=xv1[3];")
      if x_is_f16 else
      f"#pragma unroll\n      for (int i = 0; i < {epl // 4}; i++) {{ float4 fv = *((const float4*)(xp + i * 4)); xh[t][2*i] = pack_f2_h2(fv.x, fv.y); xh[t][2*i+1] = pack_f2_h2(fv.z, fv.w); }}"
    )
    load_w = (
      "u4_a2 wv0 = *((const u4_a2*)(wp));"
      + ("" if use_w8 else " u4_a2 wv1 = *((const u4_a2*)(wp + 8));")
    )
    dot_body = "\n".join(
      f"        a = fdot2_u32(wv{'0' if i < 4 else '1'}[{i % 4}], xh[t][{i}], a);"
      for i in range(nh2)
    )
    x_decl = f"h2_t xh[{T}][{nh2}];"
  else:
    load_x = (
      f"#pragma unroll\n      for (int i = 0; i < {epl}; i++) xf[t][i] = (float)xp[i];"
      if x_is_f16 else
      f"#pragma unroll\n      for (int i = 0; i < {epl}; i++) xf[t][i] = xp[i];"
    )
    load_w = f"float wf[{epl}];\n      #pragma unroll\n      for (int i = 0; i < {epl}; i++) wf[i] = bf16_to_f32(wp[i]);"
    dot_body = f"        #pragma unroll\n        for (int i = 0; i < {epl}; i++) a += wf[i] * xf[t][i];"
    x_decl = f"float xf[{T}][{epl}];"

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(1, {total_threads}))) {kname}(
    float* __restrict__ out, {w_ptr_t} __restrict__ W, {x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[{waves_per_row * rows_per_wg * T}];
  int gidx0 = (int)__ockl_get_group_id(0);
  int lane  = (int)__ockl_get_local_id(0);
  int w_id  = WAVE_UNIFORM((int)__ockl_get_local_id(1));
  int row_base  = gidx0 * {rows_per_wg};
  int smem_base = w_id * ({rows_per_wg * T});
  {init_smem}
  {chunk_hdr}
    int elem = (ch * {32 * waves_per_row} + w_id * 32 + lane) * {epl};
    {x_decl}
    #pragma unroll
    for (int t = 0; t < {T}; t++) {{
      {x_ptr_t} xp = x + (size_t)t * {in_features} + elem;
      {load_x}
    }}
    #pragma nounroll
    for (int r = 0; r < {rows_per_wg}; r++) {{
      int row = (row_base + r) < {out_features} ? (row_base + r) : ({out_features} - 1);
      {w_ptr_t} wp = W + (size_t)row * {in_features} + elem;
      {load_w}
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float a = 0.0f;
        {dot_body}
        float sv = wave32_sum(a);
        if (lane == 0) smem[smem_base + r * {T} + t] {acc_op} sv;
      }}
    }}
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_features}) {{
      #pragma unroll
      for (int t = 0; t < {T}; t++) {{
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < {waves_per_row}; w++) sum += smem[w * ({rows_per_wg * T}) + lane * {T} + t];
        out[t * {out_features} + row] = sum;
      }}
    }}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, 1, 1), lsize, kname


def rdna3_dflash_dense_linear(x: Tensor, w: Tensor) -> Tensor:
  """Fast 4/8-wave FP16/BF16 GEMV/GEMM for small DFlash-2 dense layers (e.g. ``selector_hidden_proj`` 256x2048)."""
  orig_shape = x.shape
  T = 1
  for s in orig_shape[:-1]:
    T *= int(s)
  out_features, in_features = int(w.shape[0]), int(w.shape[1])
  assert 1 <= T <= 8 and int(orig_shape[-1]) == in_features and (in_features % 2048) == 0
  w_is_f16 = (w.dtype == dtypes.float16)
  assert w_is_f16 or w.dtype == dtypes.bfloat16
  x_is_f16 = (x.dtype == dtypes.float16)
  xc = _ensure_contig(x, dtypes.float16 if x_is_f16 else dtypes.float32).reshape(T, in_features)
  wc = w.contiguous() if w_is_f16 else w.bitcast(dtypes.uint16).contiguous()
  src, gsize, lsize, kname = _gen_dflash_dense(out_features, in_features, T, w_is_f16, x_is_f16)
  (out,) = _launch_multi([((T, out_features), dtypes.float32)], str(xc.device), kname, src, gsize, lsize, wc, xc)
  return out.reshape(*orig_shape[:-1], out_features)


@functools.cache
def _gen_dflash_rope_cs(T: int, half_d: int):
  assert half_d == 64 and 1 <= T <= 8
  kname = f"rdna3_df_ropecs_t{T}_hd{half_d}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(64, 64))) {kname}(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    const int* __restrict__ pos_arr,
    const float* __restrict__ inv_freq) {{
  int tid = (int)__ockl_get_local_id(0);  // 0..63 == half_d
  double freq = (double)inv_freq[tid];
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    double ang = (double)pos_arr[t] * freq;
    double qf = ang * 0.63661977236758134308;
    long long q = (long long)(qf + (qf >= 0.0 ? 0.5 : -0.5));
    double r = ang - (double)q * 1.57079632679489661923;
    double r2 = r * r;
    double s = r * (1.0 + r2 * (-0.16666666666666666 + r2 * (0.008333333333333333 + r2 * (-0.0001984126984126984 + r2 * 2.7557319223985893e-6))));
    double c = 1.0 + r2 * (-0.5 + r2 * (0.041666666666666664 + r2 * (-0.001388888888888889 + r2 * 2.48015873015873e-5)));
    int quad = (int)(q & 3LL);
    double cv = (quad == 0) ? c : ((quad == 1) ? -s : ((quad == 2) ? -c : s));
    double sv = (quad == 0) ? s : ((quad == 1) ? c : ((quad == 2) ? -s : -c));
    cos_out[t * {half_d} + tid] = (float)cv;
    sin_out[t * {half_d} + tid] = (float)sv;
  }}
}}
"""
  return _HIP_PREAMBLE + body, (1, 1, 1), (64, 1, 1), kname


def rdna3_dflash_rope_cs(pos_i32: Tensor, inv_freq: Tensor) -> tuple[Tensor, Tensor]:
  """1-kernel exact fused NeoX RoPE ``(cos, sin)`` of shape ``[1, 1, T, 64]`` f32 (replaces 2x E_4_16_4)."""
  T = int(pos_i32.shape[0])
  half_d = int(inv_freq.shape[0])
  assert 1 <= T <= 8 and half_d == 64
  iv = _ensure_contig(inv_freq, dtypes.float32).reshape(half_d)
  pi = _ensure_contig(pos_i32.to(iv.device) if pos_i32.device != iv.device else pos_i32, dtypes.int32).reshape(T)
  src, g, l, kn = _gen_dflash_rope_cs(T, half_d)
  cos, sin = _launch_multi(
    [((1, 1, T, half_d), dtypes.float32), ((1, 1, T, half_d), dtypes.float32)],
    str(iv.device), kn, src, g, l, pi, iv,
  )
  return cos, sin


if __name__ == "__main__":
  import struct
  os.environ["DEV"] = "NULL:HIP:gfx1102"
  comp = Device["NULL:0"].compiler

  def parse_meta(elf: bytes):
    def fmp(key: bytes):
      idx = elf.find(key)
      if idx < 0: return -1
      b = elf[idx + len(key)]
      if b <= 0x7f: return b
      if b == 0xcc: return elf[idx + len(key) + 1]
      if b == 0xcd: return struct.unpack(">H", elf[idx + len(key) + 1 : idx + len(key) + 3])[0]
      if b == 0xce: return struct.unpack(">I", elf[idx + len(key) + 1 : idx + len(key) + 5])[0]
      return -1
    vg = fmp(b".vgpr_count")
    sg = fmp(b".sgpr_count")
    lds = fmp(b".group_segment_fixed_size")
    priv = fmp(b".private_segment_fixed_size")
    vsp = fmp(b".vgpr_spill_count")
    ssp = fmp(b".sgpr_spill_count")
    return vg, sg, lds, priv, vsp, ssp

  print("=== COMPILING ALL DFLASH-2 RDNA3 KERNELS (CHECKING 0/0 SPILLS!) ===")
  specs = [
    ("Q8   512x2048  T=4 f16",    *_gen_dflash_q8(512, 2048, 4, True, False)),
    ("Q8  2560x2048  T=4 cp",     *_gen_dflash_q8(2560, 2048, 4, True, True, "convprep")),
    ("Q8  2048x2048  T=4 nt",     *_gen_dflash_q8(2048, 2048, 4, True, True)),
    ("Q8 12288x2048  T=4 cp",     *_gen_dflash_q8(12288, 2048, 4, True, True, "convprep")),
    ("Q8  2048x6144  T=4 sw",     *_gen_dflash_q8(2048, 6144, 4, False, True, "swiglu")),
    ("Q8  2048x10240 T=4 nt",     *_gen_dflash_q8(2048, 10240, 4, True, True)),
    ("Q8   512x2048  T=6 f16",    *_gen_dflash_q8(512, 2048, 6, True, False)),
    ("Q8  2048x2048  T=6 nt",     *_gen_dflash_q8(2048, 2048, 6, True, True)),
    ("Q8  2560x2048  T=6 cp",     *_gen_dflash_q8(2560, 2048, 6, True, True, "convprep")),
    ("Q8 12288x2048  T=6 cp",     *_gen_dflash_q8(12288, 2048, 6, True, True, "convprep")),
    ("Q8  2048x6144  T=6 sw",     *_gen_dflash_q8(2048, 6144, 6, False, True, "swiglu")),
    ("Q8  2048x10240 T=6 nt",     *_gen_dflash_q8(2048, 10240, 6, True, True)),
    ("Q8   512x2048  T=8 f16",    *_gen_dflash_q8(512, 2048, 8, True, False)),
    ("Q8  2048x2048  T=8 nt",     *_gen_dflash_q8(2048, 2048, 8, True, True)),
    ("Q8  2560x2048  T=8 cp",     *_gen_dflash_q8(2560, 2048, 8, True, True, "convprep")),
    ("Q8 12288x2048  T=8 cp",     *_gen_dflash_q8(12288, 2048, 8, True, True, "convprep")),
    ("Q8  2048x6144  T=8 sw",     *_gen_dflash_q8(2048, 6144, 8, False, True, "swiglu")),
    ("Q8  2048x10240 T=8 nt",     *_gen_dflash_q8(2048, 10240, 8, True, True)),
    ("Q5K  512x2048  T=1 f16",    *_gen_dflash_q5k(512, 2048, 1, True, False)),
    ("Q5K 2048x10240 T=1 nt",     *_gen_dflash_q5k(2048, 10240, 1, True, True)),
    ("Q5K  512x2048  T=4 f16",    *_gen_dflash_q5k(512, 2048, 4, True, False)),
    ("Q5K 2560x2048  T=4 cp",     *_gen_dflash_q5k(2560, 2048, 4, True, True, "convprep")),
    ("Q5K 2048x2048  T=4 nt",     *_gen_dflash_q5k(2048, 2048, 4, True, True)),
    ("Q5K 12288x2048 T=4 cp",     *_gen_dflash_q5k(12288, 2048, 4, True, True, "convprep")),
    ("Q5K 2048x6144  T=4 sw",     *_gen_dflash_q5k(2048, 6144, 4, False, True, "swiglu")),
    ("Q5K 2048x10240 T=4 nt",     *_gen_dflash_q5k(2048, 10240, 4, True, True)),
    ("Q5K  512x2048  T=6 f16",    *_gen_dflash_q5k(512, 2048, 6, True, False)),
    ("Q5K 2560x2048  T=6 cp",     *_gen_dflash_q5k(2560, 2048, 6, True, True, "convprep")),
    ("Q5K 2048x2048  T=6 nt",     *_gen_dflash_q5k(2048, 2048, 6, True, True)),
    ("Q5K 12288x2048 T=6 cp",     *_gen_dflash_q5k(12288, 2048, 6, True, True, "convprep")),
    ("Q5K 2048x6144  T=6 sw",     *_gen_dflash_q5k(2048, 6144, 6, False, True, "swiglu")),
    ("Q5K 2048x10240 T=6 nt",     *_gen_dflash_q5k(2048, 10240, 6, True, True)),
    ("Q5K  512x2048  T=8 f16",    *_gen_dflash_q5k(512, 2048, 8, True, False)),
    ("Q5K 2560x2048  T=8 cp",     *_gen_dflash_q5k(2560, 2048, 8, True, True, "convprep")),
    ("Q5K 2048x2048  T=8 nt",     *_gen_dflash_q5k(2048, 2048, 8, True, True)),
    ("Q5K 12288x2048 T=8 cp",     *_gen_dflash_q5k(12288, 2048, 8, True, True, "convprep")),
    ("Q5K 2048x6144  T=8 sw",     *_gen_dflash_q5k(2048, 6144, 8, False, True, "swiglu")),
    ("Q5K 2048x10240 T=8 nt",     *_gen_dflash_q5k(2048, 10240, 8, True, True)),
    ("Q6K 248320x2048 T=3 h NT",  *_gen_dflash_q6k(248320, 2048, 3, True, True)),
    ("Q6K 248320x2048 T=4 h NT",  *_gen_dflash_q6k(248320, 2048, 4, True, True)),
    ("Q6K 248320x2048 T=5 h NT",  *_gen_dflash_q6k(248320, 2048, 5, True, True)),
    ("Q6K 248320x2048 T=6 h NT",  *_gen_dflash_q6k(248320, 2048, 6, True, True)),
    ("Q6K 248320x2048 T=7 h NT",  *_gen_dflash_q6k(248320, 2048, 7, True, True)),
    ("Q6K 248320x2048 T=8 h NT",  *_gen_dflash_q6k(248320, 2048, 8, True, True)),
    ("Q6K SL96K 98368 T=3 h NT",  *_gen_dflash_q6k(98368, 2048, 3, True, True, 98304, 248040)),
    ("Q6K SL96K 98368 T=5 h NT",  *_gen_dflash_q6k(98368, 2048, 5, True, True, 98304, 248040)),
    ("Q6K SL96K 98368 T=7 h NT",  *_gen_dflash_q6k(98368, 2048, 7, True, True, 98304, 248040)),
    ("Q6K SL80K 81984 T=5 h NT",  *_gen_dflash_q6k(81984, 2048, 5, True, True, 81920, 248040)),
    ("AttnP H16/KV2 T=4 s32",     *_gen_dflash_attn_part(16, 2, 4, 128, 2048, 2048, True, "f16", 32)),
    ("AttnP H16/KV2 T=6 s32",     *_gen_dflash_attn_part(16, 2, 6, 128, 2048, 2048, True, "f16", 32)),
    ("AttnP H16/KV2 T=8 s32",     *_gen_dflash_attn_part(16, 2, 8, 128, 2048, 2048, True, "f16", 32)),
    ("AttnC H16 T=4 s32 f16",     *_gen_dflash_attn_comb(16, 4, 128, 32, True)),
    ("AttnC H16 T=8 s32 f16",     *_gen_dflash_attn_comb(16, 8, 128, 32, True)),
    ("Bmax K=3 V=248320",         *_gen_dflash_bmax(3, 248320, 243)),
    ("Bmax K=7 V=248320",         *_gen_dflash_bmax(7, 248320, 243)),
    ("Bmax K=3 V=98368",          *_gen_dflash_bmax(3, 98368, 243)),
    ("Bmax K=5 V=98368",          *_gen_dflash_bmax(5, 98368, 243)),
    ("Bmax K=7 V=98368",          *_gen_dflash_bmax(7, 98368, 243)),
    ("Top16 K=3 V=248320",        *_gen_dflash_top16(3, 248320, 16, 243)),
    ("Top16 K=7 V=248320",        *_gen_dflash_top16(7, 248320, 16, 243)),
    ("Top16 K=3 V=98368 SL96K",   *_gen_dflash_top16(3, 98368, 16, 243, 98304, 248040)),
    ("Top16 K=5 V=98368 SL96K",   *_gen_dflash_top16(5, 98368, 16, 243, 98304, 248040)),
    ("Top16 K=7 V=98368 SL96K",   *_gen_dflash_top16(7, 98368, 16, 243, 98304, 248040)),
    ("Selector stoch_pk K=3",     *_gen_dflash_selector(3, 16, 256, False, True)),
    ("Selector stoch_pk K=5",     *_gen_dflash_selector(5, 16, 256, False, True)),
    ("Selector stoch_pk K=7",     *_gen_dflash_selector(7, 16, 256, False, True)),
    ("Dense 256x2048 T=3 hh",     *_gen_dflash_dense(256, 2048, 3, True, True)),
    ("Dense 256x2048 T=5 hh",     *_gen_dflash_dense(256, 2048, 5, True, True)),
    ("Dense 256x2048 T=7 hh",     *_gen_dflash_dense(256, 2048, 7, True, True)),
    ("RoPE_CS T=4 hd=64",         *_gen_dflash_rope_cs(4, 64)),
    ("RoPE_CS T=6 hd=64",         *_gen_dflash_rope_cs(6, 64)),
    ("RoPE_CS T=8 hd=64",         *_gen_dflash_rope_cs(8, 64)),
    ("RMSNorm f16 T=4 f16in",     *_gen_dflash_rmsnorm_f16(4, 2048, 1e-6, True)),
    ("RMSNorm f16 T=8 f16in",     *_gen_dflash_rmsnorm_f16(8, 2048, 1e-6, True)),
    ("ConvResNorm T=4 f16",       *_gen_dflash_conv_res_rmsnorm(4, 2048, 16, 1e-6, True, False)),
    ("ConvResNorm T=4 f16 df1",   *_gen_dflash_conv_res_rmsnorm(4, 2048, 16, 1e-6, True, True)),
    ("ConvResNorm T=6 f16 df1",   *_gen_dflash_conv_res_rmsnorm(6, 2048, 16, 1e-6, True, True)),
    ("ConvResNorm T=8 f16",       *_gen_dflash_conv_res_rmsnorm(8, 2048, 16, 1e-6, True, False)),
    ("ConvResNorm T=8 f16 df1",   *_gen_dflash_conv_res_rmsnorm(8, 2048, 16, 1e-6, True, True)),
    ("QKVNormRoPE H16/2 T=4",     *_gen_dflash_qkv_norm_rope(16, 2, 4, 128, 1e-6)),
    ("QKVNormRoPE H16/2 T=8",     *_gen_dflash_qkv_norm_rope(16, 2, 8, 128, 1e-6)),
    ("KVScatter T=4 f16 pos",     *_gen_dflash_kv_scatter(2, 4, 128, 2048, 1e-6, "f16", True)),
    ("KVScatter T=8 f16 pos",     *_gen_dflash_kv_scatter(2, 8, 128, 2048, 1e-6, "f16", True)),
    ("KVScatterTree T=4 f16 p1",  *_gen_dflash_kv_scatter_tree(2, 4, 128, 2048, 1e-6, "f16", True)),
    ("KVScatterTree T=4 f16 p0",  *_gen_dflash_kv_scatter_tree(2, 4, 128, 2048, 1e-6, "f16", False)),
    ("KVScatterTree T=6 f16 p1",  *_gen_dflash_kv_scatter_tree(2, 6, 128, 2048, 1e-6, "f16", True)),
    ("KVScatterTree T=6 f16 p0",  *_gen_dflash_kv_scatter_tree(2, 6, 128, 2048, 1e-6, "f16", False)),
    ("KVScatterTree T=8 f16 p1",  *_gen_dflash_kv_scatter_tree(2, 8, 128, 2048, 1e-6, "f16", True)),
    ("KVScatterTree T=8 f16 p0",  *_gen_dflash_kv_scatter_tree(2, 8, 128, 2048, 1e-6, "f16", False)),
    ("KVScatterTree T=12 f16 p1", *_gen_dflash_kv_scatter_tree(2, 12, 128, 2048, 1e-6, "f16", True)),
  ]
  for label, src, g, l, kn in specs:
    elf = comp.compile(src)
    vg, sg, lds, priv, vsp, ssp = parse_meta(elf)
    occ = min(32, (1536 // max(24, ((vg + 23) // 24) * 24)) * 2) if vg > 0 else 32
    print(f"  {label:26s} | g={str(g):14s} l={str(l):12s} | VGPR={vg:3d}({occ:2d}/32) SGPR={sg:2d} LDS={lds:5d}B priv={priv} spills={vsp}/{ssp}")
    assert vsp <= 0 and ssp <= 0 and priv == 0, f"SPILL in {kn}: priv={priv} spills={vsp}/{ssp}!"
  print(f"ALL {len(specs)} DFLASH-2 RDNA3 KERNELS COMPILED WITH ZERO SPILLS!")
