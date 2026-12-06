"""
Standalone RDNA3 (gfx1102/gfx1103) Lossless Tree Verification Kernels for Qwen4-35B-A3B DDTree.

Zero extra VRAM (0.00 MiB) over existing linear verify(T=8) + rollback buffers, and 100% static PM4
command buffers (zero PM4 kernarg patching for tree topology in `qwen4-rs`!):
  All tree/commit metadata is passed via two 64-byte (`(16,) uint32`) L0-cached runtime I/O slots:

  `io_tree_meta` (`(16,) uint32`, 64 B — written by host before `verify_tree_t8` / `verify_tree_sparse_t8`):
    [0]  parent_pack   : uint32 (4b/node, 0..7; 0xF for root -1)
    [1]  depth_pack    : uint32 (4b/node, 0..7; 0 for root)
    [2]  tree_mask_lo  : uint32 (bits [31:0]  of tree_mask_u64: nodes 0..3, 8b/node)
    [3]  tree_mask_hi  : uint32 (bits [63:32] of tree_mask_u64: nodes 4..7, 8b/node)
    [4]  gdn_ops_lo    : uint32 (4b/node, 0..7: (pslot << 2) | rslot; 0..1=fork slot, 3=none)
    [5]  gdn_ops_hi    : uint32 (reserved for T=9..14; 0 for T<=8)
    [6]  n_valid       : uint32 (active node count 1..T)
    [7]  flags         : uint32 (reserved 0)
    [8..15]            : reserved 0

  `io_commit_meta` (`(16,) uint32`, 64 B — written by host before `commit_leaf_t8` / `commit_leaf_sparse_t8`):
    [0]  win_len         : uint32 (L = depth[win_leaf] + 1 in 1..T)
    [1]  win_path_pack   : uint32 (4b/step i=0..L-1: strictly ascending DFS indices 0=path[0]<...<path[L-1]<T)
    [2]  gdn_conv_idx    : uint32 (3x5b indices into saved_conv_win[0..3+T-1])
    [3]  ple_conv_idx_lo : uint32 (bits [31:0]  of ple_conv_idx_u64, 9x5b=45b into saved_ple_win[0..9+T-1])
    [4]  ple_conv_idx_hi : uint32 (bits [63:32] of ple_conv_idx_u64)
    [5]  flags           : uint32 (bit 0 = can_skip_gdn_state)
    [6..15]              : reserved 0
"""
from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
import functools
from typing import Any, Sequence

from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp


TREE_META_WORDS = 16
COMMIT_META_WORDS = 16


# =============================================================================
# 1. Heavy-Light DFS Tree Packer & 64-Byte Slot Encoders
# =============================================================================
@dataclass(frozen=True)
class TreeMeta:
  """Compact Heavy-Light DFS tree topology packed for `io_tree_meta` (64B)."""
  T: int
  n_valid: int
  dfs_to_orig: tuple[int, ...]
  orig_to_dfs: tuple[int, ...]
  parents: tuple[int, ...]
  depths: tuple[int, ...]
  tree_masks: tuple[int, ...]
  gdn_ops: tuple[int, ...]
  max_stack_used: int
  parent_pack: int
  depth_pack: int
  tree_mask_u64: int
  gdn_ops_u32: int
  gdn_ops_u64: int


@dataclass(frozen=True)
class CommitMeta:
  """Compact winning-leaf commit metadata packed for `io_commit_meta` (64B)."""
  win_leaf_dfs: int
  win_len: int
  win_path: tuple[int, ...]
  win_path_pack: int
  gdn_conv_indices: tuple[int, ...]
  gdn_conv_idx_u32: int
  ple_conv_indices: tuple[int, ...]
  ple_conv_idx_u64: int
  can_skip_gdn_state: bool


def encode_tree_meta_u32(meta: TreeMeta, flags: int = 0) -> list[int]:
  """Encode `TreeMeta` into the canonical 16 x uint32 (64B) `io_tree_meta` layout."""
  return [
    meta.parent_pack & 0xFFFFFFFF,
    meta.depth_pack & 0xFFFFFFFF,
    meta.tree_mask_u64 & 0xFFFFFFFF,
    (meta.tree_mask_u64 >> 32) & 0xFFFFFFFF,
    meta.gdn_ops_u64 & 0xFFFFFFFF,
    (meta.gdn_ops_u64 >> 32) & 0xFFFFFFFF,
    meta.n_valid & 0xFFFFFFFF,
    flags & 0xFFFFFFFF,
    0, 0, 0, 0, 0, 0, 0, 0,
  ]


def encode_commit_meta_u32(cmeta: CommitMeta, flags: int | None = None) -> list[int]:
  """Encode `CommitMeta` into the canonical 16 x uint32 (64B) `io_commit_meta` layout."""
  fl = (1 if cmeta.can_skip_gdn_state else 0) if flags is None else int(flags)
  return [
    cmeta.win_len & 0xFFFFFFFF,
    cmeta.win_path_pack & 0xFFFFFFFF,
    cmeta.gdn_conv_idx_u32 & 0xFFFFFFFF,
    cmeta.ple_conv_idx_u64 & 0xFFFFFFFF,
    (cmeta.ple_conv_idx_u64 >> 32) & 0xFFFFFFFF,
    fl & 0xFFFFFFFF,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  ]


def pack_tree_meta_hl_dfs(orig_parents: Sequence[int], T: int = 8) -> TreeMeta:
  """Reorder any rooted tree (`orig_parents[0] == -1`) into Heavy-Light DFS pre-order.

  Guarantees active GDN fork stack depth <= 2 for ALL trees with T <= 14 (<= 1 for T <= 6, <= 3 for T <= 30).
  """
  n_valid = len(orig_parents)
  assert 1 <= n_valid <= T <= 14, f"Expected 1 <= n_valid({n_valid}) <= T({T}) <= 14"
  assert orig_parents[0] == -1, f"Root node 0 must have parent -1, got {orig_parents[0]}"

  full_orig_parents = list(orig_parents) + [0] * (T - n_valid)
  children: list[list[int]] = [[] for _ in range(T)]
  for i in range(1, T):
    p = int(full_orig_parents[i])
    assert 0 <= p < T and p != i, f"Invalid parent {p} for node {i}"
    children[p].append(i)

  sz = [0] * T
  visited = [False] * T
  def _dfs_size(u: int) -> int:
    assert not visited[u], f"Cycle detected at node {u}"
    visited[u] = True
    s = 1
    for c in children[u]:
      s += _dfs_size(c)
    sz[u] = s
    return s
  assert _dfs_size(0) == T, "Disconnected tree"

  for u in range(T):
    children[u].sort(key=lambda c: (sz[c], c))

  dfs_to_orig_raw: list[int] = []
  orig_to_dfs_full = [-1] * T
  def _emit(u: int) -> None:
    d_id = len(dfs_to_orig_raw)
    dfs_to_orig_raw.append(u)
    orig_to_dfs_full[u] = d_id
    for c in children[u]:
      _emit(c)
  _emit(0)

  dfs_to_orig_list = [u if u < n_valid else 0 for u in dfs_to_orig_raw]
  orig_to_dfs_list = orig_to_dfs_full[:n_valid]
  parents_list = [-1] * T
  for d_id in range(1, T):
    parents_list[d_id] = orig_to_dfs_full[full_orig_parents[dfs_to_orig_raw[d_id]]]
    assert 0 <= parents_list[d_id] < d_id

  depths_list = [0] * T
  masks_list = [0] * T
  dfs_children: list[list[int]] = [[] for _ in range(T)]
  for t in range(T):
    if t == 0:
      depths_list[0] = 0
      masks_list[0] = 1
    else:
      p = parents_list[t]
      dfs_children[p].append(t)
      depths_list[t] = depths_list[p] + 1
      masks_list[t] = masks_list[p] | (1 << t)

  max_slots = 2 if T <= 14 else 3
  stack_owner: list[int | None] = [None] * max_slots
  gdn_ops_list = [0] * T
  max_stack_used = 0

  for t in range(T):
    p = parents_list[t]
    rslot = 3
    if t > 0 and p != t - 1:
      found = next((sl for sl in range(max_slots) if stack_owner[sl] == p), -1)
      assert found >= 0, f"Parent {p} of node {t} missing from stack {stack_owner}"
      rslot = found
      if t == dfs_children[p][-1]:
        stack_owner[found] = None

    pslot = 3
    if len(dfs_children[t]) >= 2:
      free_sl = next((sl for sl in range(max_slots) if stack_owner[sl] is None), -1)
      assert free_sl >= 0, f"Stack overflow at node {t} (T={T}, stack={stack_owner})"
      stack_owner[free_sl] = t
      pslot = free_sl
      max_stack_used = max(max_stack_used, sum(1 for x in stack_owner if x is not None))

    gdn_ops_list[t] = (pslot << 2) | rslot

  parent_pack = 0
  depth_pack = 0
  tree_mask_u64 = 0
  gdn_ops_u64 = 0
  for t in range(T):
    pv = 0xF if parents_list[t] < 0 else (parents_list[t] & 0xF)
    parent_pack |= pv << (4 * t)
    depth_pack |= (depths_list[t] & 0xF) << (4 * t)
    if T <= 8:
      tree_mask_u64 |= (masks_list[t] & 0xFF) << (8 * t)
    gdn_ops_u64 |= (gdn_ops_list[t] & 0xF) << (4 * t)

  return TreeMeta(
    T=T, n_valid=n_valid,
    dfs_to_orig=tuple(dfs_to_orig_list), orig_to_dfs=tuple(orig_to_dfs_list),
    parents=tuple(parents_list), depths=tuple(depths_list),
    tree_masks=tuple(masks_list), gdn_ops=tuple(gdn_ops_list),
    max_stack_used=max_stack_used,
    parent_pack=parent_pack & 0xFFFFFFFF, depth_pack=depth_pack & 0xFFFFFFFF,
    tree_mask_u64=tree_mask_u64 & 0xFFFFFFFFFFFFFFFF,
    gdn_ops_u32=gdn_ops_u64 & 0xFFFFFFFF, gdn_ops_u64=gdn_ops_u64 & 0xFFFFFFFFFFFFFFFF,
  )


def pack_commit_meta(
  meta: TreeMeta,
  win_leaf_dfs: int,
  *,
  gdn_hist: int = 3,
  ple_hist: int = 9,
) -> CommitMeta:
  """Compute winning-path metadata for the single `commit_leaf` graph (GDN + PLE + QSA + DFlash-2)."""
  assert 0 <= win_leaf_dfs < meta.T
  rev_path: list[int] = []
  cur = win_leaf_dfs
  while cur >= 0:
    rev_path.append(cur)
    cur = meta.parents[cur]
  win_path = tuple(reversed(rev_path))
  L = len(win_path)
  assert win_path[0] == 0 and all(win_path[i] < win_path[i + 1] for i in range(L - 1))

  win_path_pack = 0
  for i, node in enumerate(win_path):
    win_path_pack |= (node & 0xF) << (4 * i)

  def _conv_indices(hist: int) -> tuple[int, ...]:
    idxs: list[int] = []
    for i in range(hist):
      steps = (hist - 1) - i
      idxs.append((hist + win_path[L - 1 - steps]) if (L - 1 - steps >= 0) else (i + L))
    return tuple(idxs)

  gdn_idx = _conv_indices(gdn_hist)
  ple_idx = _conv_indices(ple_hist)

  gdn_conv_u32 = sum((v & 0x1F) << (5 * i) for i, v in enumerate(gdn_idx))
  ple_conv_u64 = sum((v & 0x1F) << (5 * i) for i, v in enumerate(ple_idx))

  return CommitMeta(
    win_leaf_dfs=win_leaf_dfs, win_len=L, win_path=win_path,
    win_path_pack=win_path_pack & 0xFFFFFFFF,
    gdn_conv_indices=gdn_idx, gdn_conv_idx_u32=gdn_conv_u32 & 0xFFFFFFFF,
    ple_conv_indices=ple_idx, ple_conv_idx_u64=ple_conv_u64 & 0xFFFFFFFFFFFFFFFF,
    can_skip_gdn_state=(win_leaf_dfs == meta.T - 1) and (L == meta.T),
  )


def ple_tree_ngram_ids(
  committed_tokens: Sequence[int],
  tree_tokens_dfs: Sequence[int],
  meta: TreeMeta,
  *,
  multipliers: Sequence[int],
  vocab_sizes: Sequence[int],
  offset: int = 0,
  pad: int = 248044,
  cut_at_pad: bool = True,
  token_map: Sequence[int] = (),
) -> list[list[int]]:
  """Compute branch-exact PLE n-gram hash table row IDs for each DFS node `t = 0..T-1`."""
  n = len(multipliers)
  pos = len(committed_tokens)
  offsets: list[int] = []
  acc = offset
  for v in vocab_sizes:
    offsets.append(acc)
    acc += v

  rows: list[list[int]] = []
  for t in range(meta.T):
    seq: list[int] = []
    cur_t = t
    com_idx = pos - 1
    for _ in range(n):
      if cur_t >= 0:
        seq.append(int(tree_tokens_dfs[cur_t]))
        cur_t = meta.parents[cur_t]
      elif com_idx >= 0:
        seq.append(int(committed_tokens[com_idx]))
        com_idx -= 1
      else:
        seq.append(pad)

    ctx: list[int] = []
    seen_pad = False
    for i in range(n):
      if i > 0 and cut_at_pad and seq[i - 1] == pad:
        seen_pad = True
      tok = pad if seen_pad else seq[i]
      if token_map:
        tok = token_map[tok]
      ctx.append(tok)

    hashes: list[int] = []
    h_cur = 0
    for c, m in zip(ctx, multipliers):
      h_cur ^= c * m
      hashes.append(h_cur)
    hashes = hashes[1:]
    rows.append([hashes[j * (n - 1) // len(vocab_sizes)] % v + o for j, (v, o) in enumerate(zip(vocab_sizes, offsets))])
  return rows


# =============================================================================
# Shared HIP Preamble & Helpers
# =============================================================================
_HIP_TREE_COMMON = r"""
typedef long unsigned int size_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#define half _Float16
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
typedef float float4 __attribute__((ext_vector_type(4)));
typedef unsigned int uint4 __attribute__((ext_vector_type(4)));

static inline __attribute__((device)) float wave32_sum_f32(float x) {
  int xi = __builtin_bit_cast(int, x);
  xi = __builtin_bit_cast(int, x + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f)));
  return __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
}

static inline __attribute__((device)) float tree_fabsf(float x) {
  return (x < 0.0f) ? -x : x;
}

static inline __attribute__((device)) float wave32_max_f32(float x) {
  int xi = __builtin_bit_cast(int, x);
  float a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
  return (a > x) ? a : x;
}

static inline __attribute__((device)) float wave16_max_f32(float x) {
  int xi = __builtin_bit_cast(int, x);
  float a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
  return (a > x) ? a : x;
}

static inline __attribute__((device)) signed char tree_quant_i8(float x, float inv_s) {
  float s = x * inv_s;
  if (s > 127.0f) s = 127.0f;
  if (s < -127.0f) s = -127.0f;
  return (signed char)(int)(s + ((s >= 0.0f) ? 0.5f : -0.5f));
}

static inline __attribute__((device)) float fast_silu_f32(float x) {
  return x / (1.0f + __builtin_exp2f(-x * 1.4426950408889634f));
}

static inline __attribute__((device)) int tree_parent(uint32_t parent_pack, int node) {
  int p = (int)((parent_pack >> ((unsigned int)node << 2)) & 0xFu);
  return (p == 0xF) ? -1 : p;
}

static inline __attribute__((device)) int tree_ancestor_win_idx(
    uint32_t parent_pack, int node, int steps, int hist) {
  int cur = node;
  int past_root = 0;
  for (int s = 0; s < steps; ++s) {
    if (cur >= 0) {
      cur = tree_parent(parent_pack, cur);
      if (cur < 0) past_root = 1;
    } else {
      past_root++;
    }
  }
  return (cur >= 0) ? (hist + cur) : (hist - past_root);
}
"""


def _gen_rope_block_cpp(D: int, freqs_dim: int, rope_interleave: bool) -> tuple[str, str]:
  half_r = freqs_dim // 2
  if not rope_interleave:
    half_k = half_r // 32
    d_expr = "k * 32 + lane"
    rope_body = f"""
    const float* fr = freqs + (size_t)rope_pos * {freqs_dim};
    #pragma unroll
    for (int k = 0; k < {half_k}; ++k) {{
      const int fi = k * 32 + lane;
      const float c = fr[fi];
      const float s = fr[fi + {half_r}];
      const float a = v[k];
      const float b = v[k + {half_k}];
      v[k]          = a * c - b * s;
      v[k + {half_k}] = b * c + a * s;
    }}"""
    return d_expr, rope_body
  else:
    rot_pairs = freqs_dim // 64
    d_expr = "(k >> 1) * 64 + lane * 2 + (k & 1)"
    rope_body = f"""
    const float* fr = freqs + (size_t)rope_pos * {freqs_dim};
    #pragma unroll
    for (int p = 0; p < {rot_pairs}; ++p) {{
      const int fi = p * 32 + lane;
      const float c = fr[fi];
      const float s = fr[fi + {half_r}];
      const float a = v[2 * p];
      const float b = v[2 * p + 1];
      v[2 * p]     = a * c - b * s;
      v[2 * p + 1] = b * c + a * s;
    }}"""
    return d_expr, rope_body


def _split_sp_i32(start_pos, N_max: int) -> tuple[UOp, int]:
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
      return UOp.variable("start_pos", 0, max(N_max, 1)).bind(int(cur.arg)), pos_off
    return cur, pos_off
  return UOp.variable("start_pos", 0, max(N_max, 1)).bind(int(cur)), pos_off


def _unwrap_norm_w(w: Tensor, D: int) -> tuple[Tensor, bool]:
  if w.dtype == dtypes.float32:
    u = w.uop
    if u.op is Ops.BITCAST and u.src[0].op is Ops.RESHAPE and u.src[0].src[0].dtype == dtypes.uint8:
      raw = u.src[0].src[0]
      if raw.op in (Ops.BUFFER, Ops.AFTER, Ops.SHRINK) and raw.numel() == D * 4:
        return Tensor(raw), True
    return (w if w.uop.op in (Ops.BUFFER, Ops.AFTER, Ops.RESHAPE) else w.contiguous()), False
  return w.float().contiguous(), False


def _launch_tree_hip(
  kname: str,
  src: str,
  gsize: tuple[int, int, int],
  lsize: tuple[int, int, int],
  out_uops: Sequence[UOp],
  in_uops: Sequence[UOp],
  scalar_uops: Sequence[UOp] = (),
) -> tuple[UOp, ...]:
  n_outs = len(out_uops)
  n_bufs = n_outs + len(in_uops)
  all_uops = (*out_uops, *in_uops, *scalar_uops)

  def _fxn(*params: UOp) -> UOp:
    bparams = tuple(
      p.base if i < n_bufs else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
      for i, p in enumerate(params)
    )
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize,
      local_size=lsize,
      params=bparams,
      globals=tuple(range(n_bufs)),
      outs=tuple(range(n_outs)),
      ins=tuple(range(n_outs, n_bufs)),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

  return UOp.custom_kernel(*all_uops, fxn=_fxn)


# =============================================================================
# 2. GDN Tree Kernels (Conv1D + In-Register Heavy-Light Fork Stack + Commit)
# =============================================================================
@functools.cache
def _gen_amd_gdn_conv_qkv_tree(
  T: int = 8,
  K_conv: int = 4,
  num_k_heads: int = 16,
  num_v_heads: int = 32,
  head_dim: int = 128,
  qkv_stride: int = 8192,
  w_is_f16: bool = False,
  save_win: bool = True,
  pos_off: int = 0,
  repeat_interleave: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Tree-aware GDN width-4 Conv1D + SiLU + L2-norm Q/K + saved_conv_win (reads `tree_meta[0]`)."""
  assert 1 <= T <= 8 and head_dim % 32 == 0 and num_v_heads % num_k_heads == 0 and K_conv == 4
  hist = K_conv - 1
  win_len = hist + T
  rep = num_v_heads // num_k_heads
  epl = head_dim // 32
  conv_ch = (2 * num_k_heads + num_v_heads) * head_dim
  total_heads = 2 * num_k_heads + num_v_heads
  w_ctype = "half" if w_is_f16 else "float"
  tag = "f16" if w_is_f16 else "f32"
  off_tag = f"_o{pos_off}" if pos_off else ""
  ri_tag = "_ri" if repeat_interleave else ""
  q_h_expr = f"(hq * {rep} + r)" if repeat_interleave else f"(hq + r * {num_k_heads})"
  k_h_expr = f"(hk * {rep} + r)" if repeat_interleave else f"(hk + r * {num_k_heads})"
  kname = f"amd_gdn_conv_qkv_tree_T{T}_H{num_v_heads}_{tag}{'_sw' if save_win else ''}{off_tag}{ri_tag}"
  q_scale_lit = f"{head_dim ** -0.5:.9e}f"

  sw_param = "float* __restrict__ saved_win,\n    " if save_win else ""
  sw_store = (
    f"""
    #pragma unroll
    for (int j = 0; j < {win_len}; ++j) saved_win[(size_t)j * {conv_ch} + c] = wvals[j];"""
    if save_win else ""
  )

  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    {sw_param}const float* __restrict__ conv_state,
    const float* __restrict__ qkv_gate,
    const {w_ctype}* __restrict__ w_conv,
    const uint32_t* __restrict__ tree_meta,
    int start_pos_in) {{
  const int gh = (int)__ockl_get_group_id(0);
  const int lane = (int)__ockl_get_local_id(0);
  const int is_init = ((start_pos_in + {pos_off}) == 0);
  const uint32_t parent_pack = tree_meta[0];

  int tap[{T}][4];
  #pragma unroll
  for (int t = 0; t < {T}; ++t) {{
    int p1 = tree_parent(parent_pack, t);
    int p2 = (p1 >= 0) ? tree_parent(parent_pack, p1) : -2;
    int p3 = (p2 >= 0) ? tree_parent(parent_pack, p2) : (p2 - 1);
    tap[t][3] = {hist} + t;
    tap[t][2] = (p1 >= 0) ? ({hist} + p1) : ({hist} - 1);
    tap[t][1] = (p2 >= 0) ? ({hist} + p2) : ({hist} + p2);
    tap[t][0] = (p3 >= 0) ? ({hist} + p3) : ({hist} + p3);
  }}

  float co[{T}][{epl}];
  float ss[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; ++t) ss[t] = 0.0f;

  #pragma unroll
  for (int kr = 0; kr < {epl}; ++kr) {{
    const int d = lane + kr * 32;
    const int c = gh * {head_dim} + d;
    float wvals[{win_len}];
    #pragma unroll
    for (int i = 0; i < {hist}; ++i) {{
      wvals[i] = is_init ? 0.0f : conv_state[(size_t)i * {conv_ch} + c];
    }}
    #pragma unroll
    for (int t = 0; t < {T}; ++t) {{
      wvals[{hist} + t] = qkv_gate[(size_t)t * {qkv_stride} + c];
    }}
    {sw_store}
    const float cw0 = (float)w_conv[(size_t)c * 4 + 0];
    const float cw1 = (float)w_conv[(size_t)c * 4 + 1];
    const float cw2 = (float)w_conv[(size_t)c * 4 + 2];
    const float cw3 = (float)w_conv[(size_t)c * 4 + 3];
    #pragma unroll
    for (int t = 0; t < {T}; ++t) {{
      float acc = wvals[tap[t][0]] * cw0 + wvals[tap[t][1]] * cw1 + wvals[tap[t][2]] * cw2 + wvals[tap[t][3]] * cw3;
      float yv = fast_silu_f32(acc);
      co[t][kr] = yv;
      ss[t] += yv * yv;
    }}
  }}

  float inv_l2[{T}];
  #pragma unroll
  for (int t = 0; t < {T}; ++t) {{
    inv_l2[t] = __builtin_amdgcn_rsqf(wave32_sum_f32(ss[t]) + 1e-6f);
  }}

  if (gh < {num_k_heads}) {{
    const int hq = gh;
    #pragma unroll
    for (int kr = 0; kr < {epl}; ++kr) {{
      const int d = lane + kr * 32;
      #pragma unroll
      for (int t = 0; t < {T}; ++t) {{
        const float qv = co[t][kr] * inv_l2[t] * {q_scale_lit};
        #pragma unroll
        for (int r = 0; r < {rep}; ++r) {{
          q_out[(((size_t){q_h_expr} * {T} + t) * {head_dim}) + d] = qv;
        }}
      }}
    }}
  }} else if (gh < {2 * num_k_heads}) {{
    const int hk = gh - {num_k_heads};
    #pragma unroll
    for (int kr = 0; kr < {epl}; ++kr) {{
      const int d = lane + kr * 32;
      #pragma unroll
      for (int t = 0; t < {T}; ++t) {{
        const float kv = co[t][kr] * inv_l2[t];
        #pragma unroll
        for (int r = 0; r < {rep}; ++r) {{
          k_out[(((size_t){k_h_expr} * {T} + t) * {head_dim}) + d] = kv;
        }}
      }}
    }}
  }} else {{
    const int hv = gh - {2 * num_k_heads};
    #pragma unroll
    for (int kr = 0; kr < {epl}; ++kr) {{
      const int d = lane + kr * 32;
      #pragma unroll
      for (int t = 0; t < {T}; ++t) {{
        v_out[(((size_t)hv * {T} + t) * {head_dim}) + d] = co[t][kr];
      }}
    }}
  }}
}}
"""
  return src, (total_heads, 1, 1), (32, 1, 1), kname


@functools.cache
def _gen_rdna3_gated_delta_tree_snap(
  H: int = 32,
  T: int = 8,
  Dv: int = 128,
  Dk: int = 128,
  nt_snap: bool = True,
  max_stack: int = 2,
  pos_off: int = 0,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Single-pass RDNA3 GDN tree update with in-register Heavy-Light fork stack (reads `tree_meta[4..5]`)."""
  assert Dv % 4 == 0 and Dk == 128 and 1 <= T <= 14 and max_stack in (1, 2, 3)
  v_tiles = Dv // 4
  off_tag = f"_o{pos_off}" if pos_off else ""
  stk_tag = f"_s{max_stack}" if max_stack != 2 else ""
  kname = f"rdna3_gated_delta_tree_snap_H{H}_T{T}_Dv{Dv}_Dk{Dk}{stk_tag}{'_nt' if nt_snap else ''}{off_tag}"

  snap_st = (
    """  __builtin_nontemporal_store(s0, (float4*)(saved_S + s_base));
  __builtin_nontemporal_store(s1, (float4*)(saved_S + s_base + 128));
  __builtin_nontemporal_store(s2, (float4*)(saved_S + s_base + 256));
  __builtin_nontemporal_store(s3, (float4*)(saved_S + s_base + 384));"""
    if nt_snap else
    """  *((float4*)(saved_S + s_base))       = s0;
  *((float4*)(saved_S + s_base + 128)) = s1;
  *((float4*)(saved_S + s_base + 256)) = s2;
  *((float4*)(saved_S + s_base + 384)) = s3;"""
  )
  ops_load = (
    "const uint32_t gdn_ops = tree_meta[4];"
    if T <= 8 else
    "const uint64_t gdn_ops = (uint64_t)tree_meta[4] | ((uint64_t)tree_meta[5] << 32);"
  )

  stk_decls = "\n  ".join(
    f"float4 stk{sl}_0 = (float4){{0,0,0,0}}, stk{sl}_1 = (float4){{0,0,0,0}}, stk{sl}_2 = (float4){{0,0,0,0}}, stk{sl}_3 = (float4){{0,0,0,0}};"
    for sl in range(max_stack)
  )
  restore_chain = "\n    ".join(
    f"{'if' if sl == 0 else 'else if'} (rslot == {sl}) {{ s0 = stk{sl}_0; s1 = stk{sl}_1; s2 = stk{sl}_2; s3 = stk{sl}_3; }}"
    for sl in range(max_stack)
  )
  push_chain = "\n    ".join(
    f"{'if' if sl == 0 else 'else if'} (pslot == {sl}) {{ stk{sl}_0 = s0; stk{sl}_1 = s1; stk{sl}_2 = s2; stk{sl}_3 = s3; }}"
    for sl in range(max_stack)
  )

  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    float* __restrict__ out,
    float* __restrict__ state,
    float* __restrict__ saved_S,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const uint32_t* __restrict__ tree_meta,
    int start_pos_in) {{
  const int v_tile = (int)__ockl_get_group_id(0);
  const int head   = (int)__ockl_get_group_id(1);
  const int lane   = (int)__ockl_get_local_id(0);
  const int k_off  = lane << 2;
  const int s_base = (head << 14) + (v_tile << 9) + k_off;
  {ops_load}

  float4 s0 = *((const float4*)(state + s_base));
  float4 s1 = *((const float4*)(state + s_base + 128));
  float4 s2 = *((const float4*)(state + s_base + 256));
  float4 s3 = *((const float4*)(state + s_base + 384));
  if ((start_pos_in + {pos_off}) == 0) {{
    s0 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s1 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s2 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s3 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
  }}
{snap_st}

  {stk_decls}

  const int h_t_base = head * ({T} * 128);
  #pragma unroll
  for (int t = 0; t < {T}; ++t) {{
    const int op = (int)((gdn_ops >> ((unsigned int)t << 2)) & 0xFu);
    const int rslot = op & 3;
    const int pslot = (op >> 2) & 3;
    {restore_chain}

    const int ht = head * {T} + t;
    const float b = beta[ht];
    const float a = alpha[ht];
    const int qk_off = h_t_base + t * 128 + k_off;
    const float4 qv = *((const float4*)(q + qk_off));
    const float4 kv = *((const float4*)(k + qk_off));
    const int vo_off = h_t_base + t * 128 + (v_tile << 2);
    const float4 vv = *((const float4*)(v + vo_off));

    const float q0 = wave32_sum_f32((s0.x*qv.x + s0.y*qv.y + s0.z*qv.z + s0.w*qv.w) * a);
    const float k0 = wave32_sum_f32((s0.x*kv.x + s0.y*kv.y + s0.z*kv.z + s0.w*kv.w) * a);
    const float q1 = wave32_sum_f32((s1.x*qv.x + s1.y*qv.y + s1.z*qv.z + s1.w*qv.w) * a);
    const float k1 = wave32_sum_f32((s1.x*kv.x + s1.y*kv.y + s1.z*kv.z + s1.w*kv.w) * a);
    const float q2 = wave32_sum_f32((s2.x*qv.x + s2.y*qv.y + s2.z*qv.z + s2.w*qv.w) * a);
    const float k2 = wave32_sum_f32((s2.x*kv.x + s2.y*kv.y + s2.z*kv.z + s2.w*kv.w) * a);
    const float q3 = wave32_sum_f32((s3.x*qv.x + s3.y*qv.y + s3.z*qv.z + s3.w*qv.w) * a);
    const float k3 = wave32_sum_f32((s3.x*kv.x + s3.y*kv.y + s3.z*kv.z + s3.w*kv.w) * a);
    const float qk = wave32_sum_f32(kv.x*qv.x + kv.y*qv.y + kv.z*qv.z + kv.w*qv.w);

    const float d0 = (vv.x - k0) * b;
    const float d1 = (vv.y - k1) * b;
    const float d2 = (vv.z - k2) * b;
    const float d3 = (vv.w - k3) * b;

    s0 = s0 * a + kv * d0;
    s1 = s1 * a + kv * d1;
    s2 = s2 * a + kv * d2;
    s3 = s3 * a + kv * d3;

    if (lane == 0) {{
      *((float4*)(out + vo_off)) = (float4){{q0 + d0*qk, q1 + d1*qk, q2 + d2*qk, q3 + d3*qk}};
    }}
    {push_chain}
  }}
  *((float4*)(state + s_base))       = s0;
  *((float4*)(state + s_base + 128)) = s1;
  *((float4*)(state + s_base + 256)) = s2;
  *((float4*)(state + s_base + 384)) = s3;
}}
"""
  return src, (v_tiles, H, 1), (32, 1, 1), kname



@functools.cache
def _gen_rdna3_gated_delta_tree_snap_ba(
  H: int = 32,
  T: int = 8,
  Dv: int = 128,
  Dk: int = 128,
  nt_snap: bool = True,
  max_stack: int = 2,
  pos_off: int = 0,
  gate_lower_bound: float | None = None,
  bias_f16: bool = False,
  a_f16: bool = False,
  save_ba: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Single-pass RDNA3 GDN tree update + S_0 snapshot + fused beta/alpha prep (-30x amd_gdn_ba in tree!)."""
  assert Dv % 4 == 0 and Dk == 128 and 1 <= T <= 14 and max_stack in (1, 2, 3)
  v_tiles = Dv // 4
  b_ct = "_Float16" if bias_f16 else "float"
  a_ct = "_Float16" if a_f16 else "float"
  off_tag = f"_o{pos_off}" if pos_off else ""
  stk_tag = f"_s{max_stack}" if max_stack != 2 else ""
  lb_tag = "" if gate_lower_bound is None else f"_lb{abs(gate_lower_bound):.3f}".replace(".", "p")
  dt_tag = f"_{'h' if bias_f16 else 'f'}{'h' if a_f16 else 'f'}"
  sb_tag = "_sba" if save_ba else ""
  kname = f"rdna3_gated_delta_tree_snap_ba_H{H}_T{T}_Dv{Dv}_Dk{Dk}{stk_tag}{'_nt' if nt_snap else ''}{off_tag}{lb_tag}{dt_tag}{sb_tag}"

  snap_st = (
    """  __builtin_nontemporal_store(s0, (float4*)(saved_S + s_base));
  __builtin_nontemporal_store(s1, (float4*)(saved_S + s_base + 128));
  __builtin_nontemporal_store(s2, (float4*)(saved_S + s_base + 256));
  __builtin_nontemporal_store(s3, (float4*)(saved_S + s_base + 384));"""
    if nt_snap else
    """  *((float4*)(saved_S + s_base))       = s0;
  *((float4*)(saved_S + s_base + 128)) = s1;
  *((float4*)(saved_S + s_base + 256)) = s2;
  *((float4*)(saved_S + s_base + 384)) = s3;"""
  )
  ops_load = (
    "const uint32_t gdn_ops = tree_meta[4];"
    if T <= 8 else
    "const uint64_t gdn_ops = (uint64_t)tree_meta[4] | ((uint64_t)tree_meta[5] << 32);"
  )
  stk_decls = "\n  ".join(
    f"float4 stk{sl}_0 = (float4){{0,0,0,0}}, stk{sl}_1 = (float4){{0,0,0,0}}, stk{sl}_2 = (float4){{0,0,0,0}}, stk{sl}_3 = (float4){{0,0,0,0}};"
    for sl in range(max_stack)
  )
  restore_chain = "\n    ".join(
    f"{'if' if sl == 0 else 'else if'} (rslot == {sl}) {{ s0 = stk{sl}_0; s1 = stk{sl}_1; s2 = stk{sl}_2; s3 = stk{sl}_3; }}"
    for sl in range(max_stack)
  )
  push_chain = "\n    ".join(
    f"{'if' if sl == 0 else 'else if'} (pslot == {sl}) {{ stk{sl}_0 = s0; stk{sl}_1 = s1; stk{sl}_2 = s2; stk{sl}_3 = s3; }}"
    for sl in range(max_stack)
  )
  if gate_lower_bound is None:
    alpha_expr = f"""const float g = ba[t * {2 * H} + {H} + head] + bv;
    const float sp = (g > 20.0f) ? g : (__builtin_log2f(1.0f + __builtin_exp2f(1.4426950408889634f * g)) * 0.6931471805599453f);
    const float a = __builtin_exp2f(sp * av * 1.4426950408889634f);"""
  else:
    lb_lit = f"{float(gate_lower_bound):.9e}f"
    alpha_expr = f"""const float g = ba[t * {2 * H} + {H} + head] + bv;
    const float av_abs = (av >= 0.0f) ? av : -av;
    const float log_a = __builtin_amdgcn_rcpf(1.0f + __builtin_exp2f(-1.4426950408889634f * (g * av_abs))) * {lb_lit};
    const float a = __builtin_exp2f(log_a * 1.4426950408889634f);"""
  sb_params = (
    ",\n    float* __restrict__ saved_beta,\n    float* __restrict__ saved_alpha"
    if save_ba else ""
  )
  sb_store = (
    f"\n    if (v_tile == 0 && lane == 0) {{ saved_beta[head * {T} + t] = b; saved_alpha[head * {T} + t] = a; }}"
    if save_ba else ""
  )
  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    float* __restrict__ out,
    float* __restrict__ state,
    float* __restrict__ saved_S{sb_params},
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ ba,
    const {b_ct}* __restrict__ dt_bias,
    const {a_ct}* __restrict__ ssm_a,
    const uint32_t* __restrict__ tree_meta,
    int start_pos_in) {{
  const int v_tile = (int)__ockl_get_group_id(0);
  const int head   = (int)__ockl_get_group_id(1);
  const int lane   = (int)__ockl_get_local_id(0);
  const int k_off  = lane << 2;
  const int s_base = (head << 14) + (v_tile << 9) + k_off;
  {ops_load}

  float4 s0 = *((const float4*)(state + s_base));
  float4 s1 = *((const float4*)(state + s_base + 128));
  float4 s2 = *((const float4*)(state + s_base + 256));
  float4 s3 = *((const float4*)(state + s_base + 384));
  if ((start_pos_in + {pos_off}) == 0) {{
    s0 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s1 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s2 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s3 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
  }}
{snap_st}

  {stk_decls}

  const float bv = (float)dt_bias[head];
  const float av = (float)ssm_a[head];
  const int h_t_base = head * ({T} * 128);
  #pragma unroll
  for (int t = 0; t < {T}; ++t) {{
    const int op = (int)((gdn_ops >> ((unsigned int)t << 2)) & 0xFu);
    const int rslot = op & 3;
    const int pslot = (op >> 2) & 3;
    {restore_chain}

    const float b = __builtin_amdgcn_rcpf(1.0f + __builtin_exp2f(-1.4426950408889634f * ba[t * {2 * H} + head]));
    {alpha_expr}{sb_store}
    const int qk_off = h_t_base + t * 128 + k_off;
    const float4 qv = *((const float4*)(q + qk_off));
    const float4 kv = *((const float4*)(k + qk_off));
    const int vo_off = h_t_base + t * 128 + (v_tile << 2);
    const float4 vv = *((const float4*)(v + vo_off));

    const float q0 = wave32_sum_f32((s0.x*qv.x + s0.y*qv.y + s0.z*qv.z + s0.w*qv.w) * a);
    const float k0 = wave32_sum_f32((s0.x*kv.x + s0.y*kv.y + s0.z*kv.z + s0.w*kv.w) * a);
    const float q1 = wave32_sum_f32((s1.x*qv.x + s1.y*qv.y + s1.z*qv.z + s1.w*qv.w) * a);
    const float k1 = wave32_sum_f32((s1.x*kv.x + s1.y*kv.y + s1.z*kv.z + s1.w*kv.w) * a);
    const float q2 = wave32_sum_f32((s2.x*qv.x + s2.y*qv.y + s2.z*qv.z + s2.w*qv.w) * a);
    const float k2 = wave32_sum_f32((s2.x*kv.x + s2.y*kv.y + s2.z*kv.z + s2.w*kv.w) * a);
    const float q3 = wave32_sum_f32((s3.x*qv.x + s3.y*qv.y + s3.z*qv.z + s3.w*qv.w) * a);
    const float k3 = wave32_sum_f32((s3.x*kv.x + s3.y*kv.y + s3.z*kv.z + s3.w*kv.w) * a);
    const float qk = wave32_sum_f32(kv.x*qv.x + kv.y*qv.y + kv.z*qv.z + kv.w*qv.w);

    const float d0 = (vv.x - k0) * b;
    const float d1 = (vv.y - k1) * b;
    const float d2 = (vv.z - k2) * b;
    const float d3 = (vv.w - k3) * b;

    s0 = s0 * a + kv * d0;
    s1 = s1 * a + kv * d1;
    s2 = s2 * a + kv * d2;
    s3 = s3 * a + kv * d3;

    if (lane == 0) {{
      *((float4*)(out + vo_off)) = (float4){{q0 + d0*qk, q1 + d1*qk, q2 + d2*qk, q3 + d3*qk}};
    }}
    {push_chain}
  }}
  *((float4*)(state + s_base))       = s0;
  *((float4*)(state + s_base + 128)) = s1;
  *((float4*)(state + s_base + 256)) = s2;
  *((float4*)(state + s_base + 384)) = s3;
}}
"""
  return src, (v_tiles, H, 1), (32, 1, 1), kname


@functools.cache
def _gen_rdna3_gated_delta_commit_tree(
  H: int = 32,
  T_max: int = 8,
  Dv: int = 128,
  Dk: int = 128,
  hist: int = 3,
  C: int = 8192,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Single static commit kernel reading `commit_meta[0..2]` (replaces ALL 7 rewind_k7_1..7 graphs!)."""
  assert Dv % 4 == 0 and Dk == 128 and 1 <= T_max <= 8 and hist == 3
  v_tiles = Dv // 4
  tot_threads = v_tiles * H * 32
  kname = f"rdna3_gated_delta_commit_tree_H{H}_T{T_max}_Dv{Dv}_Dk{Dk}_hc{hist}x{C}"

  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    float* __restrict__ state,
    float* __restrict__ conv_state,
    const float* __restrict__ saved_S,
    const float* __restrict__ saved_cw,
    const float* __restrict__ saved_k,
    const float* __restrict__ saved_v,
    const float* __restrict__ saved_beta,
    const float* __restrict__ saved_alpha,
    const uint32_t* __restrict__ commit_meta) {{
  const int v_tile = (int)__ockl_get_group_id(0);
  const int head   = (int)__ockl_get_group_id(1);
  const int lane   = (int)__ockl_get_local_id(0);

  const int win_len = (int)commit_meta[0];
  const uint32_t win_path_pack = commit_meta[1];
  const uint32_t gdn_conv_idx  = commit_meta[2];

  const int ci0 = (int)((gdn_conv_idx >> 0) & 0x1Fu);
  const int ci1 = (int)((gdn_conv_idx >> 5) & 0x1Fu);
  const int ci2 = (int)((gdn_conv_idx >> 10) & 0x1Fu);
  const int gid = (head * {v_tiles} + v_tile) * 32 + lane;
  for (int c = gid; c < {C}; c += {tot_threads}) {{
    conv_state[0 * {C} + c] = saved_cw[(size_t)ci0 * {C} + c];
    conv_state[1 * {C} + c] = saved_cw[(size_t)ci1 * {C} + c];
    conv_state[2 * {C} + c] = saved_cw[(size_t)ci2 * {C} + c];
  }}

  const int k_off  = lane << 2;
  const int s_base = (head << 14) + (v_tile << 9) + k_off;
  float4 s0 = __builtin_nontemporal_load((const float4*)(saved_S + s_base));
  float4 s1 = __builtin_nontemporal_load((const float4*)(saved_S + s_base + 128));
  float4 s2 = __builtin_nontemporal_load((const float4*)(saved_S + s_base + 256));
  float4 s3 = __builtin_nontemporal_load((const float4*)(saved_S + s_base + 384));

  const int h_t_base = head * ({T_max} * 128);
  for (int step = 0; step < win_len; ++step) {{
    const int t = (int)((win_path_pack >> ((unsigned int)step << 2)) & 0xFu);
    const int ht = head * {T_max} + t;
    const float b = saved_beta[ht];
    const float a = saved_alpha[ht];
    const int k_idx = h_t_base + t * 128 + k_off;
    const float4 kv = *((const float4*)(saved_k + k_idx));
    const int v_idx = h_t_base + t * 128 + (v_tile << 2);
    const float4 vv = *((const float4*)(saved_v + v_idx));

    const float k0 = wave32_sum_f32((s0.x*kv.x + s0.y*kv.y + s0.z*kv.z + s0.w*kv.w) * a);
    const float k1 = wave32_sum_f32((s1.x*kv.x + s1.y*kv.y + s1.z*kv.z + s1.w*kv.w) * a);
    const float k2 = wave32_sum_f32((s2.x*kv.x + s2.y*kv.y + s2.z*kv.z + s2.w*kv.w) * a);
    const float k3 = wave32_sum_f32((s3.x*kv.x + s3.y*kv.y + s3.z*kv.z + s3.w*kv.w) * a);

    const float d0 = (vv.x - k0) * b;
    const float d1 = (vv.y - k1) * b;
    const float d2 = (vv.z - k2) * b;
    const float d3 = (vv.w - k3) * b;

    s0 = s0 * a + kv * d0;
    s1 = s1 * a + kv * d1;
    s2 = s2 * a + kv * d2;
    s3 = s3 * a + kv * d3;
  }}

  *((float4*)(state + s_base))       = s0;
  *((float4*)(state + s_base + 128)) = s1;
  *((float4*)(state + s_base + 256)) = s2;
  *((float4*)(state + s_base + 384)) = s3;
}}
"""
  return src, (v_tiles, H, 1), (32, 1, 1), kname


# =============================================================================
# 3. PLE Layer (`blk.1`) Tree Dilated short_conv + Commit Kernels
# =============================================================================
@functools.cache
def _gen_amd_ple_short_conv_tree(
  T: int = 8,
  K_conv: int = 4,
  dilation: int = 3,
  width: int = 8192,
  w_is_f16: bool = False,
  silu: bool = True,
  pos_off: int = 0,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Tree-aware dilated short_conv for blk.1 PLE (reads `tree_meta[0]`, saves `saved_ple_win`)."""
  assert 1 <= T <= 8 and K_conv == 4 and dilation >= 1 and width % 128 == 0
  hist = (K_conv - 1) * dilation
  win_len = hist + T
  n_wg = width // 128
  w_ctype = "half" if w_is_f16 else "float"
  tag = f"{'f16' if w_is_f16 else 'f32'}_{'silu' if silu else 'lin'}"
  off_tag = f"_o{pos_off}" if pos_off else ""
  kname = f"amd_ple_short_conv_tree_T{T}_K{K_conv}_D{dilation}_W{width}_{tag}{off_tag}"
  act_expr = "fast_silu_f32(acc)" if silu else "acc"

  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    float* __restrict__ out,
    float* __restrict__ saved_win,
    const float* __restrict__ conv_state,
    const float* __restrict__ x,
    const {w_ctype}* __restrict__ w_conv,
    const uint32_t* __restrict__ tree_meta,
    int start_pos_in) {{
  const int c = (int)__ockl_get_group_id(0) * 128 + (int)__ockl_get_local_id(0);
  const int is_init = ((start_pos_in + {pos_off}) == 0);
  const uint32_t parent_pack = tree_meta[0];

  float wvals[{win_len}];
  #pragma unroll
  for (int i = 0; i < {hist}; ++i) {{
    float v = is_init ? 0.0f : conv_state[(size_t)i * {width} + c];
    wvals[i] = v;
    saved_win[(size_t)i * {width} + c] = v;
  }}
  #pragma unroll
  for (int t = 0; t < {T}; ++t) {{
    float v = x[(size_t)t * {width} + c];
    wvals[{hist} + t] = v;
    saved_win[(size_t)({hist} + t) * {width} + c] = v;
  }}

  const float cw0 = (float)w_conv[(size_t)c * 4 + 0];
  const float cw1 = (float)w_conv[(size_t)c * 4 + 1];
  const float cw2 = (float)w_conv[(size_t)c * 4 + 2];
  const float cw3 = (float)w_conv[(size_t)c * 4 + 3];

  #pragma unroll
  for (int t = 0; t < {T}; ++t) {{
    const int i3 = {hist} + t;
    const int i2 = tree_ancestor_win_idx(parent_pack, t, {dilation}, {hist});
    const int i1 = tree_ancestor_win_idx(parent_pack, t, {2 * dilation}, {hist});
    const int i0 = tree_ancestor_win_idx(parent_pack, t, {3 * dilation}, {hist});
    const float acc = wvals[i0] * cw0 + wvals[i1] * cw1 + wvals[i2] * cw2 + wvals[i3] * cw3;
    out[(size_t)t * {width} + c] = {act_expr};
  }}
}}
"""
  return src, (n_wg, 1, 1), (128, 1, 1), kname


@functools.cache
def _gen_amd_ple_commit_tree(
  hist: int = 9,
  width: int = 8192,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Commit `blk.1` PLE `conv_state[0..hist-1]` reading `commit_meta[3..4]`."""
  assert hist == 9 and width % 128 == 0
  n_wg = width // 128
  kname = f"amd_ple_commit_tree_H{hist}_W{width}"

  copies = "\n  ".join(
    f"conv_state[(size_t){i} * {width} + c] = saved_win[(size_t)((ple_conv_idx >> {5 * i}) & 0x1Fu) * {width} + c];"
    for i in range(hist)
  )
  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    float* __restrict__ conv_state,
    const float* __restrict__ saved_win,
    const uint32_t* __restrict__ commit_meta) {{
  const int c = (int)__ockl_get_group_id(0) * 128 + (int)__ockl_get_local_id(0);
  const uint64_t ple_conv_idx = (uint64_t)commit_meta[3] | ((uint64_t)commit_meta[4] << 32);
  {copies}
}}
"""
  return src, (n_wg, 1, 1), (128, 1, 1), kname


# =============================================================================
# 4. QSA Layer Tree Kernels (Tree RoPE, Tree Indexer Prep, KV/Idx Commit)
# =============================================================================
@functools.cache
def _gen_amd_qsa_qk_norm_rope_kv_tree(
  H: int = 16,
  H_KV: int = 2,
  T: int = 8,
  D: int = 256,
  N_phys: int = 32768,
  freqs_dim: int = 64,
  eps: float = 1e-6,
  has_gate: bool = True,
  rope_interleave: bool = False,
  qw_u8: bool = False,
  kw_u8: bool = False,
  pos_off: int = 0,
  kv_q8: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Tree-aware QSA Q/K RMSNorm + RoPE(sp + depth[t]) + scratch KV at [sp + t] (reads `tree_meta[1]`)."""
  assert 1 <= T <= 8 and D % 32 == 0
  kDPL = D // 32
  q_wgs = H * T
  total_wgs = q_wgs + H_KV * T
  q_head_mul = 2 if has_gate else 1
  d_expr, rope_body = _gen_rope_block_cpp(D, freqs_dim, rope_interleave)
  qw_arg = "const unsigned char* __restrict__ qw_raw" if qw_u8 else "const float* __restrict__ qw"
  kw_arg = "const unsigned char* __restrict__ kw_raw" if kw_u8 else "const float* __restrict__ kw"
  qw_cast = "const float* qw = (const float*)qw_raw;" if qw_u8 else ""
  kw_cast = "const float* kw = (const float*)kw_raw;" if kw_u8 else ""
  q8_tag = "_q8" if kv_q8 else ""
  tag = f"g{1 if has_gate else 0}_i{1 if rope_interleave else 0}_u{1 if qw_u8 else 0}{1 if kw_u8 else 0}_o{pos_off}{q8_tag}"
  kname = f"amd_qsa_qk_norm_rope_kv_tree_H{H}_HKV{H_KV}_T{T}_D{D}_N{N_phys}_F{freqs_dim}_{tag}"
  inv_d_lit = f"{1.0 / D:.9e}f"
  eps_lit = f"{eps:.9e}f"
  kv_ptr_type = "unsigned char* __restrict__ cache_kv" if kv_q8 else "half* __restrict__ cache_kv"
  if not kv_q8:
    kv_store_body = f"""
      const size_t k_dst = ((size_t)hkv * {N_phys} + kv_slot) * {D};
      const size_t v_dst = ((size_t)({H_KV} + hkv) * {N_phys} + kv_slot) * {D};
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        cache_kv[k_dst + d] = (half)v[k];
        cache_kv[v_dst + d] = (half)v_raw[kv_src + d];
      }}"""
  elif not rope_interleave:
    row_bytes = D + (D // 32) * 2
    kv_store_body = f"""
      const size_t k_dst = ((size_t)hkv * {N_phys} + kv_slot) * {row_bytes};
      const size_t v_dst = ((size_t)({H_KV} + hkv) * {N_phys} + kv_slot) * {row_bytes};
      signed char* k_q = (signed char*)(cache_kv + k_dst);
      half* k_s = (half*)(cache_kv + k_dst + {D});
      signed char* v_q = (signed char*)(cache_kv + v_dst);
      half* v_s = (half*)(cache_kv + v_dst + {D});
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = k * 32 + lane;
        const float kf = v[k];
        const float kamax = wave32_max_f32(tree_fabsf(kf));
        float ks_raw = kamax * (1.0f / 127.0f);
        if (ks_raw > 65504.0f) ks_raw = 65504.0f;
        const half ksh = (kamax > 0.0f) ? (half)ks_raw : (half)0.0f;
        const float ksf = (float)ksh;
        const float kinv = (ksf > 0.0f) ? (1.0f / ksf) : 0.0f;
        k_q[d] = tree_quant_i8(kf, kinv);
        if (lane == 0) k_s[k] = ksh;

        const float vf = v_raw[kv_src + d];
        const float vamax = wave32_max_f32(tree_fabsf(vf));
        float vs_raw = vamax * (1.0f / 127.0f);
        if (vs_raw > 65504.0f) vs_raw = 65504.0f;
        const half vsh = (vamax > 0.0f) ? (half)vs_raw : (half)0.0f;
        const float vsf = (float)vsh;
        const float vinv = (vsf > 0.0f) ? (1.0f / vsf) : 0.0f;
        v_q[d] = tree_quant_i8(vf, vinv);
        if (lane == 0) v_s[k] = vsh;
      }}"""
  else:
    row_bytes = D + (D // 32) * 2
    n_pairs = kDPL // 2
    kv_store_body = f"""
      const size_t k_dst = ((size_t)hkv * {N_phys} + kv_slot) * {row_bytes};
      const size_t v_dst = ((size_t)({H_KV} + hkv) * {N_phys} + kv_slot) * {row_bytes};
      signed char* k_q = (signed char*)(cache_kv + k_dst);
      half* k_s = (half*)(cache_kv + k_dst + {D});
      signed char* v_q = (signed char*)(cache_kv + v_dst);
      half* v_s = (half*)(cache_kv + v_dst + {D});
      #pragma unroll
      for (int p = 0; p < {n_pairs}; ++p) {{
        const int d0 = p * 64 + lane * 2;
        const int d1 = d0 + 1;
        const float k0 = v[2 * p];
        const float k1 = v[2 * p + 1];
        const float ka0 = tree_fabsf(k0);
        const float ka1 = tree_fabsf(k1);
        const float kamax = wave16_max_f32((ka0 > ka1) ? ka0 : ka1);
        float ks_raw = kamax * (1.0f / 127.0f);
        if (ks_raw > 65504.0f) ks_raw = 65504.0f;
        const half ksh = (kamax > 0.0f) ? (half)ks_raw : (half)0.0f;
        const float ksf = (float)ksh;
        const float kinv = (ksf > 0.0f) ? (1.0f / ksf) : 0.0f;
        k_q[d0] = tree_quant_i8(k0, kinv);
        k_q[d1] = tree_quant_i8(k1, kinv);
        if ((lane & 15) == 0) k_s[2 * p + (lane >> 4)] = ksh;

        const float v0 = v_raw[kv_src + d0];
        const float v1 = v_raw[kv_src + d1];
        const float va0 = tree_fabsf(v0);
        const float va1 = tree_fabsf(v1);
        const float vamax = wave16_max_f32((va0 > va1) ? va0 : va1);
        float vs_raw = vamax * (1.0f / 127.0f);
        if (vs_raw > 65504.0f) vs_raw = 65504.0f;
        const half vsh = (vamax > 0.0f) ? (half)vs_raw : (half)0.0f;
        const float vsf = (float)vsh;
        const float vinv = (vsf > 0.0f) ? (1.0f / vsf) : 0.0f;
        v_q[d0] = tree_quant_i8(v0, vinv);
        v_q[d1] = tree_quant_i8(v1, vinv);
        if ((lane & 15) == 0) v_s[2 * p + (lane >> 4)] = vsh;
      }}"""

  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ q_out,
    {kv_ptr_type},
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    {qw_arg},
    {kw_arg},
    const float* __restrict__ freqs,
    const uint32_t* __restrict__ tree_meta,
    int start_pos_in) {{
  const int wid = (int)__ockl_get_group_id(0);
  const int lane = (int)__ockl_get_local_id(0);
  const int sp = start_pos_in + {pos_off};
  const uint32_t depth_pack = tree_meta[1];

  if (wid < {q_wgs}) {{
    {qw_cast}
    const int t = wid / {H};
    const int h = wid % {H};
    const int rope_pos = sp + (int)((depth_pack >> ((unsigned int)t << 2)) & 0xFu);
    const size_t q_src = (((size_t)t * {H} + h) * {q_head_mul}) * {D};
    float v[{kDPL}];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      const float x = q_raw[q_src + d];
      v[k] = x;
      ss += x * x;
    }}
    const float inv = __builtin_amdgcn_rsqf(wave32_sum_f32(ss) * {inv_d_lit} + {eps_lit});
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      v[k] = v[k] * inv * qw[d];
    }}
    {rope_body}
    const size_t q_dst = ((size_t)h * {T} + t) * {D};
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      q_out[q_dst + d] = (half)v[k];
    }}
  }} else {{
    {kw_cast}
    const int kv_idx = wid - {q_wgs};
    const int t = kv_idx / {H_KV};
    const int hkv = kv_idx % {H_KV};
    const int kv_slot = sp + t;
    const int rope_pos = sp + (int)((depth_pack >> ((unsigned int)t << 2)) & 0xFu);
    if (kv_slot >= 0 && kv_slot < {N_phys}) {{
      const size_t kv_src = ((size_t)t * {H_KV} + hkv) * {D};
      float v[{kDPL}];
      float ss = 0.0f;
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        const float x = k_raw[kv_src + d];
        v[k] = x;
        ss += x * x;
      }}
      const float inv = __builtin_amdgcn_rsqf(wave32_sum_f32(ss) * {inv_d_lit} + {eps_lit});
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        v[k] = v[k] * inv * kw[d];
      }}
      {rope_body}
      {kv_store_body}
    }}
  }}
}}
"""
  return src, (total_wgs, 1, 1), (32, 1, 1), kname


@functools.cache
def _gen_amd_qsa_idx_prep_tree(
  H_idx: int = 4,
  T: int = 8,
  D: int = 128,
  N_kg: int = 32768,
  freqs_dim: int = 64,
  eps: float = 1e-6,
  rope_interleave: bool = False,
  qw_u8: bool = False,
  pos_off: int = 0,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Tree-aware QSA Indexer prep: iq RMSNorm + RoPE(sp + depth[t]) + scratch cache_kg[sp + t] (NO cache_kp mutation!)."""
  assert 1 <= T <= 8 and D % 32 == 0
  kDPL = D // 32
  iq_wgs = H_idx * T
  total_wgs = iq_wgs + T
  d_expr, rope_body = _gen_rope_block_cpp(D, freqs_dim, rope_interleave)
  qw_arg = "const unsigned char* __restrict__ qw_raw" if qw_u8 else "const float* __restrict__ qw"
  qw_cast = "const float* qw = (const float*)qw_raw;" if qw_u8 else ""
  inv_d_lit = f"{1.0 / D:.9e}f"
  eps_lit = f"{eps:.9e}f"
  tag = f"i{1 if rope_interleave else 0}_u{1 if qw_u8 else 0}_o{pos_off}"
  kname = f"amd_qsa_idx_prep_tree_H{H_idx}_T{T}_D{D}_N{N_kg}_F{freqs_dim}_{tag}"

  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    float* __restrict__ iq_out,
    half* __restrict__ cache_kg,
    const float* __restrict__ iq_raw,
    const float* __restrict__ k_raw,
    {qw_arg},
    const float* __restrict__ freqs,
    const uint32_t* __restrict__ tree_meta,
    int start_pos_in) {{
  const int wid = (int)__ockl_get_group_id(0);
  const int lane = (int)__ockl_get_local_id(0);
  const int sp = start_pos_in + {pos_off};

  if (wid < {iq_wgs}) {{
    {qw_cast}
    const int t = wid / {H_idx};
    const int h = wid % {H_idx};
    const uint32_t depth_pack = tree_meta[1];
    const int rope_pos = sp + (int)((depth_pack >> ((unsigned int)t << 2)) & 0xFu);
    const size_t src_off = ((size_t)t * {H_idx} + h) * {D};
    float v[{kDPL}];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      const float x = iq_raw[src_off + d];
      v[k] = x;
      ss += x * x;
    }}
    const float inv = __builtin_amdgcn_rsqf(wave32_sum_f32(ss) * {inv_d_lit} + {eps_lit});
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      v[k] = v[k] * inv * qw[d];
    }}
    {rope_body}
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      iq_out[src_off + d] = v[k];
    }}
  }} else {{
    const int t = wid - {iq_wgs};
    const int pos = sp + t;
    if (pos >= 0 && pos < {N_kg}) {{
      const size_t src_off = (size_t)t * {D};
      const size_t dst_off = (size_t)pos * {D};
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        cache_kg[dst_off + d] = (half)k_raw[src_off + d];
      }}
    }}
  }}
}}
"""
  return src, (total_wgs, 1, 1), (32, 1, 1), kname


@functools.cache
def _gen_amd_qsa_idx_kwrite_tree(
  T: int = 8,
  D: int = 128,
  N_kg: int = 32768,
  pos_off: int = 0,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Fast-QSA (pos+T <= 2048) scratch cache_kg[sp + t] write only (leaves cache_kp untouched until commit_leaf)."""
  assert 1 <= T <= 8 and D % 32 == 0
  kDPL = D // 32
  kname = f"amd_qsa_idx_kwrite_tree_T{T}_D{D}_N{N_kg}_o{pos_off}"
  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ cache_kg,
    const float* __restrict__ k_raw,
    int start_pos_in) {{
  const int t = (int)__ockl_get_group_id(0);
  const int lane = (int)__ockl_get_local_id(0);
  const int pos = start_pos_in + {pos_off} + t;
  if (pos >= 0 && pos < {N_kg}) {{
    const size_t src_off = (size_t)t * {D};
    const size_t dst_off = (size_t)pos * {D};
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = k * 32 + lane;
      cache_kg[dst_off + d] = (half)k_raw[src_off + d];
    }}
  }}
}}
"""
  return src, (T, 1, 1), (32, 1, 1), kname


@functools.cache
def _gen_amd_qsa_kv_commit_tree(
  H_KV: int = 2,
  T_max: int = 8,
  D: int = 256,
  N_phys: int = 32768,
  pos_off: int = 0,
  kv_q8: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Overlap-safe streaming KV compaction reading `commit_meta[0..1]` (`V=8, LDS=0B, P=0B`!)."""
  assert 1 <= T_max <= 8 and D % 256 == 0
  total_wgs = 2 * H_KV
  off_tag = f"_o{pos_off}" if pos_off else ""
  q8_tag = "_q8" if kv_q8 else ""
  kname = f"amd_qsa_kv_commit_tree_HKV{H_KV}_T{T_max}_D{D}_N{N_phys}{off_tag}{q8_tag}"

  if not kv_q8:
    vecs = D // 256
    src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ cache_kv,
    const uint32_t* __restrict__ commit_meta,
    int start_pos_in) {{
  const int ph = (int)__ockl_get_group_id(0);
  const int lane = (int)__ockl_get_local_id(0);
  const int start_pos = start_pos_in + {pos_off};
  const int win_len = (int)commit_meta[0];
  const uint32_t win_path_pack = commit_meta[1];
  half* base = cache_kv + (size_t)ph * {N_phys} * {D};

  #pragma unroll
  for (int vi = 0; vi < {vecs}; ++vi) {{
    const int d_off = (vi * 32 + lane) * 8;
    for (int i = 0; i < win_len; ++i) {{
      const int src_t = (int)((win_path_pack >> ((unsigned int)i << 2)) & 0xFu);
      const int src_pos = start_pos + src_t;
      const int dst_pos = start_pos + i;
      if (src_t != i && src_pos >= 0 && src_pos < {N_phys} && dst_pos >= 0 && dst_pos < {N_phys}) {{
        const uint4 v = *reinterpret_cast<const uint4*>(base + (size_t)src_pos * {D} + d_off);
        *reinterpret_cast<uint4*>(base + (size_t)dst_pos * {D} + d_off) = v;
      }}
    }}
  }}
}}
"""
  else:
    row_bytes = D + (D // 32) * 2
    assert row_bytes % 16 == 0
    vecs_row = row_bytes // 16
    vecs = (vecs_row + 31) // 32
    src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    unsigned char* __restrict__ cache_kv,
    const uint32_t* __restrict__ commit_meta,
    int start_pos_in) {{
  const int ph = (int)__ockl_get_group_id(0);
  const int lane = (int)__ockl_get_local_id(0);
  const int start_pos = start_pos_in + {pos_off};
  const int win_len = (int)commit_meta[0];
  const uint32_t win_path_pack = commit_meta[1];
  uint4* base = reinterpret_cast<uint4*>(cache_kv + (size_t)ph * {N_phys} * {row_bytes});

  #pragma unroll
  for (int vi = 0; vi < {vecs}; ++vi) {{
    const int c = vi * 32 + lane;
    if (c < {vecs_row}) {{
      for (int i = 0; i < win_len; ++i) {{
        const int src_t = (int)((win_path_pack >> ((unsigned int)i << 2)) & 0xFu);
        const int src_pos = start_pos + src_t;
        const int dst_pos = start_pos + i;
        if (src_t != i && src_pos >= 0 && src_pos < {N_phys} && dst_pos >= 0 && dst_pos < {N_phys}) {{
          base[(size_t)dst_pos * {vecs_row} + c] = base[(size_t)src_pos * {vecs_row} + c];
        }}
      }}
    }}
  }}
}}
"""
  return src, (total_wgs, 1, 1), (32, 1, 1), kname


@functools.cache
def _gen_amd_qsa_idx_commit_tree(
  T_max: int = 8,
  D: int = 128,
  N_kg: int = 32768,
  P: int = 8192,
  kpool: int = 4,
  freqs_dim: int = 64,
  eps: float = 1e-6,
  rope_interleave: bool = False,
  kw_u8: bool = False,
  pos_off: int = 0,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Sparse QSA commit: compact `cache_kg` + refresh `<=3` touched `cache_kp` pools reading `commit_meta[0..1]`."""
  assert 1 <= T_max <= 8 and D == 128 and kpool == 4
  kDPL = D // 32
  n_upd = (T_max + kpool - 1) // kpool + 1
  d_expr, rope_body = _gen_rope_block_cpp(D, freqs_dim, rope_interleave)
  kw_arg = "const unsigned char* __restrict__ kw_raw" if kw_u8 else "const float* __restrict__ kw"
  kw_cast = "const float* kw = (const float*)kw_raw;" if kw_u8 else ""
  inv_d_lit = f"{1.0 / D:.9e}f"
  inv_kp_lit = f"{1.0 / kpool:.9e}f"
  eps_lit = f"{eps:.9e}f"
  tag = f"i{1 if rope_interleave else 0}_u{1 if kw_u8 else 0}_o{pos_off}"
  kname = f"amd_qsa_idx_commit_tree_T{T_max}_D{D}_N{N_kg}_P{P}_{tag}"

  src = _HIP_TREE_COMMON + f"""
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ cache_kg,
    half* __restrict__ cache_kp,
    {kw_arg},
    const float* __restrict__ freqs,
    const uint32_t* __restrict__ commit_meta,
    int start_pos_in) {{
  {kw_cast}
  const int lane = (int)__ockl_get_local_id(0);
  const int start_pos = start_pos_in + {pos_off};
  const int win_len = (int)commit_meta[0];
  const uint32_t win_path_pack = commit_meta[1];

  half win_k[{T_max}][{kDPL}];
  #pragma unroll
  for (int i = 0; i < {T_max}; ++i) {{
    if (i < win_len) {{
      const int src_t = (int)((win_path_pack >> ((unsigned int)i << 2)) & 0xFu);
      const int src_pos = start_pos + src_t;
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        win_k[i][k] = (src_pos >= 0 && src_pos < {N_kg}) ? cache_kg[(size_t)src_pos * {D} + d] : (half)0.0f;
      }}
    }}
  }}
  #pragma unroll
  for (int i = 0; i < {T_max}; ++i) {{
    if (i < win_len) {{
      const int dst_pos = start_pos + i;
      if (dst_pos >= 0 && dst_pos < {N_kg}) {{
        #pragma unroll
        for (int k = 0; k < {kDPL}; ++k) {{
          const int d = {d_expr};
          cache_kg[(size_t)dst_pos * {D} + d] = win_k[i][k];
        }}
      }}
    }}
  }}

  const int p0 = start_pos / {kpool};
  const int p_last = (start_pos + win_len - 1) / {kpool};
  for (int u = 0; u < {n_upd}; ++u) {{
    const int p = p0 + u;
    if (p < 0 || p > p_last || p >= {P}) continue;
    float v[{kDPL}];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      float acc = 0.0f;
      #pragma unroll
      for (int j = 0; j < {kpool}; ++j) {{
        const int pos_j = p * {kpool} + j;
        float vj = 0.0f;
        if (pos_j >= start_pos && pos_j < start_pos + win_len) {{
          vj = (float)win_k[pos_j - start_pos][k];
        }} else if (pos_j >= 0 && pos_j < {N_kg}) {{
          vj = (float)cache_kg[(size_t)pos_j * {D} + d];
        }}
        acc += vj;
      }}
      const float m = acc * {inv_kp_lit};
      v[k] = m;
      ss += m * m;
    }}
    const float inv = __builtin_amdgcn_rsqf(wave32_sum_f32(ss) * {inv_d_lit} + {eps_lit});
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      v[k] = v[k] * inv * kw[d];
    }}
    const int rope_pos = p * {kpool};
    {rope_body}
    const size_t kp_dst = (size_t)p * {D};
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      cache_kp[kp_dst + d] = (half)v[k];
    }}
  }}
}}
"""
  return src, (1, 1, 1), (32, 1, 1), kname


# =============================================================================
# 5. Tinygrad Runtime Launch Wrappers (Pointer-Based `io_tree_meta` / `io_commit_meta`)
# =============================================================================
def _contig_f32(t: Tensor) -> Tensor:
  return t.float().contiguous() if t.dtype != dtypes.float32 else (t if t.uop.op in (Ops.BUFFER, Ops.AFTER, Ops.RESHAPE) else t.contiguous())


def _contig_u32_meta(t: Tensor) -> Tensor:
  t_u = t.cast(dtypes.uint32) if t.dtype != dtypes.uint32 else t
  return t_u if t_u.uop.op in (Ops.BUFFER, Ops.AFTER, Ops.RESHAPE) else t_u.contiguous()


def run_amd_gdn_conv_qkv_tree(
  qkv_gate: Tensor,
  conv_state: Tensor,
  saved_conv_win: Tensor | None,
  w_conv: Tensor,
  pos: UOp | int,
  tree_meta: Tensor,
  num_k_heads: int,
  num_v_heads: int,
  head_dim: int,
  *,
  saved_k: Tensor | None = None,
  saved_v: Tensor | None = None,
  repeat_interleave: bool = False,
) -> tuple[Tensor, Tensor, Tensor, UOp]:
  """Run tree-aware GDN conv1d+SiLU+L2norm; writes `saved_k`/`saved_v` directly when provided."""
  B, T, qkv_stride = (int(s) for s in qkv_gate.shape)
  K_conv = int(w_conv.shape[-1])
  dev = qkv_gate.device
  qf = _contig_f32(qkv_gate)
  cs = _contig_f32(conv_state)
  tm = _contig_u32_meta(tree_meta)
  w_is_f16 = (w_conv.dtype == dtypes.float16)
  wf = w_conv.contiguous() if w_is_f16 else _contig_f32(w_conv)
  sp_uop, pos_off = _split_sp_i32(pos, 1 << 20)
  save_win = saved_conv_win is not None
  src, gsize, lsize, kname = _gen_amd_gdn_conv_qkv_tree(
    T=T, K_conv=K_conv, num_k_heads=num_k_heads, num_v_heads=num_v_heads,
    head_dim=head_dim, qkv_stride=qkv_stride, w_is_f16=w_is_f16, save_win=save_win, pos_off=pos_off,
    repeat_interleave=repeat_interleave,
  )
  q_out = Tensor.empty(B, num_v_heads, T, head_dim, dtype=dtypes.float32, device=dev)
  k_out = saved_k if saved_k is not None else Tensor.empty(B, num_v_heads, T, head_dim, dtype=dtypes.float32, device=dev)
  v_out = saved_v if saved_v is not None else Tensor.empty(B, num_v_heads, T, head_dim, dtype=dtypes.float32, device=dev)
  outs = [q_out.uop, k_out.uop, v_out.uop] + ([saved_conv_win.uop] if save_win else [])
  res = _launch_tree_hip(kname, src, gsize, lsize, outs, [cs.uop, qf.uop, wf.uop, tm.uop], [sp_uop])
  sw_done = res[3] if save_win else res[0]
  return Tensor(res[0]), Tensor(res[1]), Tensor(res[2]), sw_done


def run_amd_gated_delta_tree_snap(
  q: Tensor, k: Tensor, v: Tensor, beta: Tensor, alpha: Tensor,
  state: Tensor, saved_S: Tensor, pos: UOp | int, tree_meta: Tensor,
  *, nt_snap: bool = True,
) -> Tensor:
  """Run single-pass RDNA3 GDN tree update with Heavy-Light register fork stack + S_0 snapshot."""
  B, H, T, Dv = (int(s) for s in q.shape)
  Dk = int(k.shape[-1])
  assert B == 1 and Dk == 128 and Dv % 4 == 0 and 1 <= T <= 14
  qf, kf, vf = _contig_f32(q), _contig_f32(k), _contig_f32(v)
  bf, af = _contig_f32(beta), _contig_f32(alpha)
  tm = _contig_u32_meta(tree_meta)
  sp_uop, pos_off = _split_sp_i32(pos, 1 << 20)
  max_stack = 1 if T <= 6 else 2
  src, gsize, lsize, kname = _gen_rdna3_gated_delta_tree_snap(
    H=H, T=T, Dv=Dv, Dk=Dk, nt_snap=nt_snap, max_stack=max_stack, pos_off=pos_off,
  )
  out_t = Tensor.empty(1, H, T, Dv, dtype=dtypes.float32, device=qf.device)
  res = _launch_tree_hip(
    kname, src, gsize, lsize,
    [out_t.uop, state.uop, saved_S.uop],
    [qf.uop, kf.uop, vf.uop, bf.uop, af.uop, tm.uop],
    [sp_uop],
  )
  return Tensor(res[0].after(res[1], res[2]))




def run_amd_gated_delta_tree_snap_ba(
  q: Tensor, k: Tensor, v: Tensor, ba: Tensor, dt_bias: Tensor, ssm_a: Tensor,
  state: Tensor, saved_S: Tensor, pos: UOp | int, tree_meta: Tensor,
  *, gate_lower_bound: float | None = None,
  saved_beta: Tensor | None = None, saved_alpha: Tensor | None = None,
  nt_snap: bool = True,
) -> Tensor:
  """Single-pass RDNA3 GDN tree update + S_0 snapshot + fused beta/alpha prep (-30x amd_gdn_ba!)."""
  from hcq_lab.amd_fused_microkernels import _ensure_contig_w
  B, H, T, Dv = (int(s) for s in q.shape)
  Dk = int(k.shape[-1])
  assert B == 1 and Dk == 128 and Dv % 4 == 0 and 1 <= T <= 14
  qf, kf, vf = _contig_f32(q), _contig_f32(k), _contig_f32(v)
  baf = _contig_f32(ba)
  bf, b_f16 = _ensure_contig_w(dt_bias.flatten())
  af, a_f16 = _ensure_contig_w(ssm_a.flatten())
  tm = _contig_u32_meta(tree_meta)
  sp_uop, pos_off = _split_sp_i32(pos, 1 << 20)
  max_stack = 1 if T <= 6 else 2
  save_ba = (
    saved_beta is not None and saved_alpha is not None
    and tuple(int(s) for s in saved_beta.shape) == (B, H, T)
    and tuple(int(s) for s in saved_alpha.shape) == (B, H, T, 1)
  )
  src, gsize, lsize, kname = _gen_rdna3_gated_delta_tree_snap_ba(
    H=H, T=T, Dv=Dv, Dk=Dk, nt_snap=nt_snap, max_stack=max_stack, pos_off=pos_off,
    gate_lower_bound=gate_lower_bound, bias_f16=b_f16, a_f16=a_f16, save_ba=save_ba,
  )
  out_t = Tensor.empty(1, H, T, Dv, dtype=dtypes.float32, device=qf.device)
  outs = [out_t.uop, state.uop, saved_S.uop] + ([saved_beta.uop, saved_alpha.uop] if save_ba else [])
  ins = [qf.uop, kf.uop, vf.uop, baf.uop, bf.uop, af.uop, tm.uop]
  res = _launch_tree_hip(kname, src, gsize, lsize, outs, ins, [sp_uop])
  return Tensor(res[0].after(*res[1:len(outs)]))


def run_amd_gated_delta_commit_tree(
  rec_state: Tensor, conv_state: Tensor,
  saved_S: Tensor, saved_conv_win: Tensor,
  saved_k: Tensor, saved_v: Tensor, saved_beta: Tensor, saved_alpha: Tensor,
  commit_meta: Tensor,
) -> UOp:
  """Single static commit kernel updating GDN `(rec_state, conv_state)` along winning path."""
  B, H, Dv, Dk = (int(s) for s in rec_state.shape)
  T_max = int(saved_k.shape[2])
  hist, C = int(conv_state.shape[1]), int(conv_state.shape[2])
  cm = _contig_u32_meta(commit_meta)
  src, gsize, lsize, kname = _gen_rdna3_gated_delta_commit_tree(H=H, T_max=T_max, Dv=Dv, Dk=Dk, hist=hist, C=C)
  res = _launch_tree_hip(
    kname, src, gsize, lsize,
    [rec_state.uop, conv_state.uop],
    [saved_S.uop, saved_conv_win.uop, saved_k.uop, saved_v.uop, saved_beta.uop, saved_alpha.uop, cm.uop],
  )
  return res[0].after(res[1])


def run_amd_ple_short_conv_tree(
  conv_state: Tensor, saved_ple_win: Tensor, x: Tensor, w_conv: Tensor,
  pos: UOp | int, tree_meta: Tensor, *, dilation: int = 3, silu: bool = True,
) -> tuple[Tensor, UOp]:
  """Run tree-aware dilated short_conv for blk.1 PLE; captures `saved_ple_win` without mutating `conv_state`."""
  B, T, width = (int(s) for s in x.shape)
  K_conv = int(w_conv.shape[-1])
  dev = x.device
  xf = _contig_f32(x)
  cs = _contig_f32(conv_state)
  tm = _contig_u32_meta(tree_meta)
  w_is_f16 = (w_conv.dtype == dtypes.float16)
  wf = w_conv.contiguous() if w_is_f16 else _contig_f32(w_conv)
  sp_uop, pos_off = _split_sp_i32(pos, 1 << 20)
  src, gsize, lsize, kname = _gen_amd_ple_short_conv_tree(
    T=T, K_conv=K_conv, dilation=dilation, width=width, w_is_f16=w_is_f16, silu=silu, pos_off=pos_off,
  )
  out_t = Tensor.empty(B, T, width, dtype=dtypes.float32, device=dev)
  res = _launch_tree_hip(
    kname, src, gsize, lsize,
    [out_t.uop, saved_ple_win.uop],
    [cs.uop, xf.uop, wf.uop, tm.uop],
    [sp_uop],
  )
  return Tensor(res[0]), res[1]


def run_amd_ple_commit_tree(conv_state: Tensor, saved_ple_win: Tensor, commit_meta: Tensor) -> UOp:
  """Commit `blk.1` PLE `conv_state` along winning leaf from `saved_ple_win`."""
  hist, width = int(conv_state.shape[1]), int(conv_state.shape[2])
  cm = _contig_u32_meta(commit_meta)
  src, gsize, lsize, kname = _gen_amd_ple_commit_tree(hist=hist, width=width)
  res = _launch_tree_hip(kname, src, gsize, lsize, [conv_state.uop], [saved_ple_win.uop, cm.uop])
  return res[0]


def run_amd_qsa_qk_norm_rope_kv_tree(
  q_raw: Tensor, k_raw: Tensor, v_raw: Tensor,
  qw: Tensor, kw: Tensor, freqs_cis: Tensor, cache_kv: Tensor,
  start_pos: UOp | int, tree_meta: Tensor,
  *, H: int, H_KV: int, D: int, rope_dim: int, eps: float, has_gate: bool, rope_interleave: bool,
) -> tuple[Tensor, Tensor]:
  """Tree-aware QSA Q/K RMSNorm + RoPE(sp + depth[t]) + scratch KV write at [sp + t]."""
  T = int(k_raw.shape[1])
  N_phys = int(cache_kv.shape[3])
  freqs_dim = int(freqs_cis.shape[-1])
  dev = cache_kv.device
  kv_q8 = (cache_kv.dtype == dtypes.uint8)
  q_in, k_in, v_in = _contig_f32(q_raw), _contig_f32(k_raw), _contig_f32(v_raw)
  qw_t, qw_u8 = _unwrap_norm_w(qw, D)
  kw_t, kw_u8 = _unwrap_norm_w(kw, D)
  f_in = _contig_f32(freqs_cis)
  tm = _contig_u32_meta(tree_meta)
  sp_uop, pos_off = _split_sp_i32(start_pos, N_phys)
  src, gsize, lsize, kname = _gen_amd_qsa_qk_norm_rope_kv_tree(
    H=H, H_KV=H_KV, T=T, D=D, N_phys=N_phys, freqs_dim=freqs_dim, eps=float(eps),
    has_gate=has_gate, rope_interleave=rope_interleave, qw_u8=qw_u8, kw_u8=kw_u8, pos_off=pos_off,
    kv_q8=kv_q8,
  )
  q_out = Tensor.empty(1, H, T, D, dtype=dtypes.half, device=dev)
  res = _launch_tree_hip(
    kname, src, gsize, lsize,
    [q_out.uop, cache_kv.uop],
    [q_in.uop, k_in.uop, v_in.uop, qw_t.uop, kw_t.uop, f_in.uop, tm.uop],
    [sp_uop],
  )
  return Tensor(res[0]), Tensor(res[1])


def run_amd_qsa_idx_prep_tree(
  iq_raw: Tensor, k_raw: Tensor, qw: Tensor, freqs_cis: Tensor, cache_kg: Tensor,
  start_pos: UOp | int, tree_meta: Tensor,
  *, H_idx: int, eps: float, rope_interleave: bool,
) -> tuple[Tensor, Tensor]:
  """Tree-aware QSA Indexer prep: iq RoPE(sp + depth[t]) + scratch cache_kg[sp + t] (leaves cache_kp untouched!)."""
  T = int(k_raw.shape[1])
  D = int(k_raw.shape[-1])
  N_kg = int(cache_kg.shape[1])
  freqs_dim = int(freqs_cis.shape[-1])
  dev = cache_kg.device
  iq_in, k_in = _contig_f32(iq_raw), _contig_f32(k_raw)
  qw_t, qw_u8 = _unwrap_norm_w(qw, D)
  f_in = _contig_f32(freqs_cis)
  tm = _contig_u32_meta(tree_meta)
  sp_uop, pos_off = _split_sp_i32(start_pos, N_kg)
  src, gsize, lsize, kname = _gen_amd_qsa_idx_prep_tree(
    H_idx=H_idx, T=T, D=D, N_kg=N_kg, freqs_dim=freqs_dim, eps=float(eps),
    rope_interleave=rope_interleave, qw_u8=qw_u8, pos_off=pos_off,
  )
  iq_out = Tensor.empty(1, T, H_idx, D, dtype=dtypes.float32, device=dev)
  res = _launch_tree_hip(
    kname, src, gsize, lsize,
    [iq_out.uop, cache_kg.uop],
    [iq_in.uop, k_in.uop, qw_t.uop, f_in.uop, tm.uop],
    [sp_uop],
  )
  return Tensor(res[0]), Tensor(res[1])


def run_amd_qsa_idx_kwrite_tree(
  k_raw: Tensor, cache_kg: Tensor, start_pos: UOp | int,
) -> Tensor:
  """Fast-QSA (pos+T <= 2048) scratch cache_kg[sp + t] write only (keeps cache_kg exact across pos=2048)."""
  T = int(k_raw.shape[1])
  D = int(k_raw.shape[-1])
  N_kg = int(cache_kg.shape[1])
  k_in = _contig_f32(k_raw)
  sp_uop, pos_off = _split_sp_i32(start_pos, N_kg)
  src, gsize, lsize, kname = _gen_amd_qsa_idx_kwrite_tree(T=T, D=D, N_kg=N_kg, pos_off=pos_off)
  res = _launch_tree_hip(kname, src, gsize, lsize, [cache_kg.uop], [k_in.uop], [sp_uop])
  return Tensor(res[0])


def run_amd_qsa_kv_commit_tree(
  cache_kv: Tensor, start_pos: UOp | int, commit_meta: Tensor, *, T_max: int = 8,
) -> UOp:
  """Compact winning KV slots `[sp + path[i]] -> [sp + i]` in-place."""
  _, _, H_KV, N_phys, raw_d = (int(s) for s in cache_kv.shape)
  kv_q8 = (cache_kv.dtype == dtypes.uint8)
  D = (raw_d * 32) // 34 if kv_q8 else raw_d
  assert (not kv_q8) or (D + (D // 32) * 2 == raw_d), f"Invalid Q8_0 KV row_bytes={raw_d}"
  cm = _contig_u32_meta(commit_meta)
  sp_uop, pos_off = _split_sp_i32(start_pos, N_phys)
  src, gsize, lsize, kname = _gen_amd_qsa_kv_commit_tree(
    H_KV=H_KV, T_max=T_max, D=D, N_phys=N_phys, pos_off=pos_off, kv_q8=kv_q8,
  )
  res = _launch_tree_hip(kname, src, gsize, lsize, [cache_kv.uop], [cm.uop], [sp_uop])
  return res[0]


def run_amd_qsa_idx_commit_tree(
  cache_kg: Tensor, cache_kp: Tensor, kw: Tensor, freqs_cis: Tensor,
  start_pos: UOp | int, commit_meta: Tensor,
  *, T_max: int = 8, kpool: int = 4, eps: float = 1e-6, rope_interleave: bool = False,
) -> UOp:
  """Compact winning `cache_kg` slots and refresh `<=3` touched `cache_kp` pools."""
  _, N_kg, D = (int(s) for s in cache_kg.shape)
  P = int(cache_kp.shape[1])
  freqs_dim = int(freqs_cis.shape[-1])
  kw_t, kw_u8 = _unwrap_norm_w(kw, D)
  f_in = _contig_f32(freqs_cis)
  cm = _contig_u32_meta(commit_meta)
  sp_uop, pos_off = _split_sp_i32(start_pos, N_kg)
  src, gsize, lsize, kname = _gen_amd_qsa_idx_commit_tree(
    T_max=T_max, D=D, N_kg=N_kg, P=P, kpool=kpool, freqs_dim=freqs_dim,
    eps=float(eps), rope_interleave=rope_interleave, kw_u8=kw_u8, pos_off=pos_off,
  )
  res = _launch_tree_hip(
    kname, src, gsize, lsize,
    [cache_kg.uop, cache_kp.uop],
    [kw_t.uop, f_in.uop, cm.uop],
    [sp_uop],
  )
  return res[0].after(res[1])
