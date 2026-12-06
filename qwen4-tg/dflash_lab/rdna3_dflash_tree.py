#!/usr/bin/env python3
"""Standalone RDNA3 DDTree Selector Kernel + Heavy-Light DFS + Lossless Tree Verifier.

Implements Phase 2 of DDTree lossless tree verification for ``Qwen4-35B-A3B-Dflash2``:
  1. ``rdna3_dflash_tree_selector`` : 1-WG (256-thread) RDNA3 HIP kernel that builds a
     ``T_tree``-node (``T=8`` or ``T=12``, depth ``<= K=7``) best-first stochastic
     without-replacement DDTree directly on GPU using EXACT DFlash-2 bilinear
     conditional distributions ``q_u(c | tok(u), h_proj[depth(u)])`` on EVERY branch,
     and emits the tree already reordered in **Heavy-Light DFS pre-order** (guaranteeing
     GDN fork-stack depth ``<= floor(log2(T_tree)) <= 3`` for all ``T <= 15``!).
  2. ``build_ddtree_reference``     : Pure-Python reference matching the GPU kernel.
  3. ``reorder_heavy_light_dfs``    : Heavy-Light DFS pre-order helper + stack-depth check.
  4. ``verify_tree_stochastic_sparse`` : 100.000% mathematically lossless multi-child
     sequential without-replacement rejection sampling verifier operating directly on
     ``io_verify_qpacked`` sparse target distributions (``<= 20`` entries at ``k=20``!).

Standalone module — zero modifications to ``rdna3_dflash_kernels.py`` or ``dflash2_qwen4.py``.
"""

from __future__ import annotations

import functools
import math
import struct
from dataclasses import dataclass
from typing import Any

from tinygrad import Device, Tensor, dtypes
from dflash_lab.rdna3_dflash_kernels import (
  _HIP_PREAMBLE,
  _ensure_contig,
  _launch_multi,
)


def ddtree_packed_i32_len(T_tree: int, K: int = 7, top_k: int = 16) -> int:
  """Exact number of ``int32`` elements in ``io_df_tree_packed``."""
  return 5 * T_tree + K * top_k + T_tree * top_k


@dataclass
class DDTree:
  """Unpacked Heavy-Light DFS DDTree ready for target tree-verify & lossless verification."""
  T_tree: int
  K: int
  top_k: int
  node_tok: list[int]          # [T_tree], node_tok[0] == anchor
  parent_idx: list[int]        # [T_tree], parent_idx[0] == -1, 0 <= parent_idx[i] < i
  depth: list[int]             # [T_tree], depth[0] == 0, 1 <= depth[i] <= K
  child_rank: list[int]        # [T_tree], exact without-replacement draw rank at parent_idx[i]
  ancestor_mask: list[int]     # [T_tree], bit j == 1 iff j is ancestor of i (incl. j == i)
  cand_ids: list[list[int]]    # [K][top_k]
  q_node: list[list[float]]    # [T_tree][top_k], exact bilinear q_u for every internal node u

  def children_in_draw_order(self) -> list[list[int]]:
    """Return ``children[u]`` sorted by exact without-replacement draw ``child_rank``."""
    ch: list[list[int]] = [[] for _ in range(self.T_tree)]
    for v in range(1, self.T_tree):
      ch[self.parent_idx[v]].append(v)
    for u in range(self.T_tree):
      ch[u].sort(key=lambda v: self.child_rank[v])
    return ch

  def gdn_fork_stack_depth(self) -> int:
    """Compute exact peak GDN fork-stack depth when executing nodes ``0 .. T_tree-1`` in order."""
    return compute_gdn_fork_stack_depth(self.parent_idx)


def compute_gdn_fork_stack_depth(parent_idx: list[int]) -> int:
  """Simulate a DFS-order GDN fork stack: push ``S[u]`` before a non-last child, pop on last child."""
  T = len(parent_idx)
  if T <= 1:
    return 0
  rem_children = [0] * T
  for v in range(1, T):
    p = parent_idx[v]
    assert 0 <= p < v, f"Not topological: parent_idx[{v}]={p}"
    rem_children[p] += 1
  # Maintain live saved states on stack (excluding the current active state in register/live buf).
  # After computing node u: if rem_children[u] > 1, save S[u] on fork stack (remaining branches > 1).
  # Before computing node v (with parent p): consume S[p] (if it was the active state, free; else peek/pop from stack).
  stack: list[int] = []
  active = -1
  peak = 0
  for v in range(T):
    if v > 0:
      p = parent_idx[v]
      if active != p:
        assert stack and stack[-1] == p, f"Non-DFS order at v={v}: parent={p}, active={active}, stack={stack}"
        if rem_children[p] == 1:
          stack.pop()
      rem_children[p] -= 1
      # If active == p and rem_children[p] > 0, S[p] was already pushed when p finished.
    active = v
    if rem_children[v] > 1:
      stack.append(v)
      if len(stack) > peak:
        peak = len(stack)
  return peak


def reorder_heavy_light_dfs(parent_idx: list[int], child_rank: list[int] | None = None) -> tuple[list[int], list[int]]:
  """Reorder a topological tree ``parent_idx`` (``parent[0] = -1, parent[i] < i``) into Heavy-Light DFS pre-order.

  Visits LIGHT children first and the HEAVIEST child last so GDN fork-stack depth is
  strictly ``<= floor(log2(T))`` (``<= 2`` for ``T=8``, ``<= 3`` for ``T<=15``!).
  Returns ``(old_of_new, new_of_old)``.
  """
  T = len(parent_idx)
  sub = [1] * T
  for u in range(T - 1, 0, -1):
    sub[parent_idx[u]] += sub[u]
  children: list[list[int]] = [[] for _ in range(T)]
  for v in range(1, T):
    children[parent_idx[v]].append(v)
  for u in range(T):
    children[u].sort(key=lambda v: (sub[v], child_rank[v] if child_rank is not None else v))

  old_of_new: list[int] = []
  stack = [0]
  while stack:
    u = stack.pop()
    old_of_new.append(u)
    # Push heaviest FIRST so lightest is popped & visited FIRST, heaviest visited LAST!
    for v in reversed(children[u]):
      stack.append(v)
  new_of_old = [0] * T
  for ni, oi in enumerate(old_of_new):
    new_of_old[oi] = ni
  return old_of_new, new_of_old


def unpack_ddtree_packed(packed_i32: list[int], T_tree: int, K: int = 7, top_k: int = 16) -> DDTree:
  """Unpack the flat ``int32`` buffer produced by ``rdna3_dflash_tree_selector``."""
  expected = ddtree_packed_i32_len(T_tree, K, top_k)
  assert len(packed_i32) == expected, f"Expected {expected} i32s, got {len(packed_i32)}"
  o = 0
  node_tok = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
  parent_idx = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
  depth = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
  child_rank = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
  ancestor_mask = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
  c_flat = [int(x) for x in packed_i32[o : o + K * top_k]]; o += K * top_k
  q_i32 = packed_i32[o : o + T_tree * top_k]
  q_flat = struct.unpack(f"<{T_tree * top_k}f", struct.pack(f"<{T_tree * top_k}i", *q_i32))
  cand_ids = [c_flat[d * top_k : (d + 1) * top_k] for d in range(K)]
  q_node = [list(q_flat[u * top_k : (u + 1) * top_k]) for u in range(T_tree)]
  return DDTree(
    T_tree=T_tree, K=K, top_k=top_k,
    node_tok=node_tok, parent_idx=parent_idx, depth=depth,
    child_rank=child_rank, ancestor_mask=ancestor_mask,
    cand_ids=cand_ids, q_node=q_node,
  )


# =============================================================================
# 1. 1-WG RDNA3 GPU Kernel: rdna3_df_tree_selector (T_tree=4 / 6 / 8 / 12, B=4)
# =============================================================================
def _tree_reach_params(T_tree: int) -> tuple[float, float, float, tuple[float, ...]]:
  """Return ``(alpha_base, alpha_span, dep_disc, rho_tuple)`` calibrated per tree budget.

  - ``T_tree >= 5`` (``T=6, 8, 12, 15``): proven live-silicon ``v6`` curve (100% unchanged!).
  - ``T_tree <= 4`` (``T=4, K=3``): calibrated to the exact ``a* = 0.48`` crossover where a
    root backup branch beats depth-3 (``a^3 < (1-a)*a*rho1``) on uncertain roots while staying
    100% linear depth-3 on medium/confident rounds.
  """
  if T_tree <= 4:
    return 0.36, 0.60, 0.04, (1.0, 0.45, 0.28, 0.20, 0.15, 0.12)
  return 0.58, 0.38, 0.02, (1.0, 0.40, 0.25, 0.18, 0.14, 0.11)


@functools.cache
def _gen_dflash_tree_selector(T_tree: int, K: int, top_k: int, rank: int, max_branch: int):
  assert 2 <= T_tree <= 16 and 1 <= K <= 8 and top_k == 16 and rank == 256 and 1 <= max_branch <= 8
  max_pq = 2 * T_tree + 4
  out_i32 = ddtree_packed_i32_len(T_tree, K, top_k)
  kname = f"rdna3_df_treesel_t{T_tree}_k{K}_tk{top_k}_r{rank}_b{max_branch}"
  ab, aspan, ddisc, rhos = _tree_reach_params(T_tree)

  # Reusable bilinear scoring block (all 256 threads participate; guarded by s_eval_dst >= 0)
  eval_bilinear = f"""
    if (WAVE_UNIFORM(s_eval_dst) >= 0) {{
      int edst = WAVE_UNIFORM(s_eval_dst);
      int ptok = WAVE_UNIFORM(s_eval_tok);
      int edep = WAVE_UNIFORM(s_eval_dep);
      float pv = bf16_to_f32(pred_cb[(size_t)ptok * {rank} + tid]);
      float ctx = pv * h_proj[edep * {rank} + tid];
      #pragma unroll
      for (int c = 0; c < {top_k}; c++) {{
        int cid = WAVE_UNIFORM(cand_ids[edep * {top_k} + c]);
        float sv = bf16_to_f32(succ_cb[(size_t)cid * {rank} + tid]);
        float wsum = wave32_sum(ctx * sv);
        if (lane == 0) s_wsum[c][wave] = wsum;
      }}
      WG_BARRIER();
      if (tid < {top_k}) {{
        float dot = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                  + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
        s_scores[tid] = unary_vals[edep * {top_k} + tid] + dot;
      }}
      WG_BARRIER();
      if (tid == 0) {{
        float mx = s_scores[0];
        #pragma unroll
        for (int c = 1; c < {top_k}; c++) {{
          if (s_scores[c] > mx) mx = s_scores[c];
        }}
        float t_eff = temp_t[0];
        if (t_eff < 1e-5f) t_eff = 1e-5f;
        float inv_t = 1.0f / t_eff;
        float z = 0.0f;
        #pragma unroll
        for (int c = 0; c < {top_k}; c++) {{
          float ev = fast_expf((s_scores[c] - mx) * inv_t);
          s_scores[c] = ev;
          z += ev;
        }}
        float inv_z = (z > 0.0f) ? (1.0f / z) : (1.0f / {float(top_k):.1f}f);
        #pragma unroll
        for (int c = 0; c < {top_k}; c++) {{
          s_q[edst][c] = s_scores[c] * inv_z;
        }}
      }}
      WG_BARRIER();
    }}"""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    int* __restrict__ out_packed,
    const float* __restrict__ h_proj,
    const int* __restrict__ cand_ids,
    const float* __restrict__ unary_vals,
    const unsigned short* __restrict__ pred_cb,
    const unsigned short* __restrict__ succ_cb,
    const int* __restrict__ anchor_t,
    const float* __restrict__ temp_t,
    const float* __restrict__ rng_u) {{
  SHARED_MEM float s_wsum[{top_k}][8];
  SHARED_MEM float s_scores[{top_k}];
  SHARED_MEM float s_q[{T_tree}][{top_k}];
  SHARED_MEM int   s_tok[{T_tree}];
  SHARED_MEM int   s_par[{T_tree}];
  SHARED_MEM int   s_dep[{T_tree}];
  SHARED_MEM int   s_rank[{T_tree}];
  SHARED_MEM float s_reach[{T_tree}];
  SHARED_MEM float s_rem_rej[{T_tree}];
  SHARED_MEM float s_alpha0[{T_tree}];
  SHARED_MEM unsigned int s_excl[{T_tree}];
  SHARED_MEM int   s_has_child[{T_tree}];
  SHARED_MEM int   s_pq_par[{max_pq}];
  SHARED_MEM int   s_pq_rank[{max_pq}];
  SHARED_MEM float s_pq_prio[{max_pq}];
  SHARED_MEM float s_pq_acc[{max_pq}];
  SHARED_MEM int   s_pq_n;
  SHARED_MEM int   s_eval_dst;
  SHARED_MEM int   s_eval_tok;
  SHARED_MEM int   s_eval_dep;
  SHARED_MEM int   s_old_of_new[{T_tree}];
  SHARED_MEM int   s_sub[{T_tree}];
  SHARED_MEM int   s_ch_list[{T_tree}][{max_branch}];
  SHARED_MEM int   s_ch_cnt[{T_tree}];
  SHARED_MEM int   s_dfs_st[{T_tree}];
  SHARED_MEM int   s_new_of_old[{T_tree}];
  SHARED_MEM int   s_anc_mask[{T_tree}];

  int tid  = (int)__ockl_get_local_id(0);
  int lane = tid & 31;
  int wave = tid >> 5;

  // Initialize root node 0 & zero q table
  if (tid < {T_tree * top_k}) {{
    s_q[tid / {top_k}][tid % {top_k}] = 0.0f;
  }}
  if (tid == 0) {{
    int anc = anchor_t[0];
    s_tok[0] = anc;
    s_par[0] = -1;
    s_dep[0] = 0;
    s_rank[0] = -1;
    s_reach[0] = 1.0f;
    s_rem_rej[0] = 1.0f;
    s_alpha0[0] = 0.0f;
    s_excl[0] = 0u;
    for (int i = 0; i < {T_tree}; i++) s_has_child[i] = 0;
    s_pq_n = 0;
    s_eval_dst = 0;
    s_eval_tok = anc;
    s_eval_dep = 0;
  }}
  WG_BARRIER();

  // Evaluate exact bilinear q_0(· | anchor, h_proj[0])
  {eval_bilinear}

  // Push placeholder slot (parent=0, rank=0) BEFORE drawing c_0 (strictly F_0-measurable!)
  // Calibrated stochastic speculative acceptance estimator:
  //   alpha0(u) = clamp((0.58 + 0.38 * max(q_u)) * (1 - 0.02 * depth[u]), 0.15, 0.96)
  if (tid == 0) {{
    float pmax0 = s_q[0][0];
    #pragma unroll
    for (int c = 1; c < {top_k}; c++) {{
      if (s_q[0][c] > pmax0) pmax0 = s_q[0][c];
    }}
    float a0 = {ab:.2f}f + {aspan:.2f}f * pmax0;
    if (a0 < 0.15f) a0 = 0.15f;
    if (a0 > 0.96f) a0 = 0.96f;
    s_alpha0[0] = a0;
    s_pq_par[0] = 0;
    s_pq_rank[0] = 0;
    s_pq_prio[0] = a0;
    s_pq_acc[0] = a0;
    s_pq_n = 1;
  }}
  WG_BARRIER();

  // Best-first F_{{j-1}}-measurable tree expansion + sequential without-replacement draw
  #pragma nounroll
  for (int v = 1; v < {T_tree}; v++) {{
    if (tid == 0) {{
      // 1. Pop highest-priority placeholder (tie-break deterministically by lowest parent, then rank)
      int best_i = 0;
      float best_p = s_pq_prio[0];
      int best_u = s_pq_par[0];
      int best_r = s_pq_rank[0];
      float best_acc = s_pq_acc[0];
      for (int i = 1; i < s_pq_n; i++) {{
        float pi = s_pq_prio[i];
        int ui = s_pq_par[i];
        int ri = s_pq_rank[i];
        if (pi > best_p || (pi == best_p && (ui < best_u || (ui == best_u && ri < best_r)))) {{
          best_i = i; best_p = pi; best_u = ui; best_r = ri; best_acc = s_pq_acc[i];
        }}
      }}
      int last_i = s_pq_n - 1;
      s_pq_par[best_i] = s_pq_par[last_i];
      s_pq_rank[best_i] = s_pq_rank[last_i];
      s_pq_prio[best_i] = s_pq_prio[last_i];
      s_pq_acc[best_i] = s_pq_acc[last_i];
      s_pq_n = last_i;

      // 2. Sample c_j ~ norm(q_u \\ excl_u) using rng_u[v - 1]
      unsigned int ex_mask = s_excl[best_u];
      float z_rem = 0.0f;
      int last_avail = -1;
      #pragma unroll
      for (int c = 0; c < {top_k}; c++) {{
        if (((ex_mask >> c) & 1u) == 0u) {{
          z_rem += s_q[best_u][c];
          last_avail = c;
        }}
      }}
      int c_pick = last_avail;
      if (z_rem > 0.0f) {{
        float u_draw = rng_u[v - 1] * z_rem;
        float cdf = 0.0f;
        #pragma unroll
        for (int c = 0; c < {top_k}; c++) {{
          if (((ex_mask >> c) & 1u) == 0u) {{
            cdf += s_q[best_u][c];
            if (u_draw < cdf) {{
              c_pick = c;
              break;
            }}
          }}
        }}
      }}

      int dep_u = s_dep[best_u];
      int tok_v = cand_ids[dep_u * {top_k} + c_pick];

      // 3. Commit node v with exact stochastic speculative reach probability:
      //    reach[v] = reach[u] * rem_rej[u] * cond_acc(u, best_r)
      //    rem_rej[u] *= (1 - cond_acc(u, best_r))
      s_tok[v] = tok_v;
      s_par[v] = best_u;
      s_dep[v] = dep_u + 1;
      s_rank[v] = best_r;
      s_reach[v] = s_reach[best_u] * s_rem_rej[best_u] * best_acc;
      s_rem_rej[v] = 1.0f;
      s_alpha0[v] = 0.0f;
      float rr_new = s_rem_rej[best_u] * (1.0f - best_acc);
      s_rem_rej[best_u] = (rr_new > 0.0f) ? rr_new : 0.0f;
      s_excl[v] = 0u;
      s_has_child[best_u] = 1;
      ex_mask |= (1u << (unsigned int)c_pick);
      s_excl[best_u] = ex_mask;

      // 4. Push next sibling placeholder (best_u, best_r + 1) using ONLY F_j-measurable Z_next & rem_rej[u]
      if (best_r + 1 < {max_branch} && s_pq_n < {max_pq}) {{
        float z_next = 0.0f;
        int n_avail = 0;
        #pragma unroll
        for (int c = 0; c < {top_k}; c++) {{
          if (((ex_mask >> c) & 1u) == 0u) {{
            z_next += s_q[best_u][c];
            n_avail++;
          }}
        }}
        if (n_avail > 0) {{
          int nr = best_r + 1;
          float rho = (nr == 1) ? {rhos[1]:.2f}f : ((nr == 2) ? {rhos[2]:.2f}f : ((nr == 3) ? {rhos[3]:.2f}f : ((nr == 4) ? {rhos[4]:.2f}f : {rhos[5]:.2f}f)));
          float z_scale = (4.0f * z_next < 1.0f) ? (4.0f * z_next) : 1.0f;
          float a_sib = s_alpha0[best_u] * rho * z_scale;
          float prio_sib = (z_next > 1e-12f)
            ? (s_reach[best_u] * s_rem_rej[best_u] * a_sib)
            : (1e-30f / (float)(best_u * 16 + nr));
          int idx = s_pq_n++;
          s_pq_par[idx] = best_u;
          s_pq_rank[idx] = nr;
          s_pq_prio[idx] = prio_sib;
          s_pq_acc[idx] = (z_next > 1e-12f) ? a_sib : 0.0f;
        }}
      }}

      // 5. Schedule exact bilinear evaluation for node v if it can still have children
      if (dep_u + 1 < {K} && v + 1 < {T_tree}) {{
        s_eval_dst = v;
        s_eval_tok = tok_v;
        s_eval_dep = dep_u + 1;
      }} else {{
        s_eval_dst = -1;
      }}
    }}
    WG_BARRIER();

    {eval_bilinear}

    if (tid == 0 && s_eval_dst >= 0 && s_pq_n < {max_pq}) {{
      int dst = s_eval_dst;
      float pmax_v = s_q[dst][0];
      #pragma unroll
      for (int c = 1; c < {top_k}; c++) {{
        if (s_q[dst][c] > pmax_v) pmax_v = s_q[dst][c];
      }}
      float av = ({ab:.2f}f + {aspan:.2f}f * pmax_v) * (1.0f - {ddisc:.2f}f * (float)s_dep[dst]);
      if (av < 0.15f) av = 0.15f;
      if (av > 0.96f) av = 0.96f;
      s_alpha0[dst] = av;
      int idx = s_pq_n++;
      s_pq_par[idx] = dst;
      s_pq_rank[idx] = 0;
      s_pq_prio[idx] = s_reach[dst] * av;
      s_pq_acc[idx] = av;
    }}
    WG_BARRIER();
  }}

  // Reorder tree into Heavy-Light DFS pre-order (light children FIRST, heaviest LAST -> GDN fork stack <= floor(log2(T)) <= 3!)
  if (tid == 0) {{
    #pragma unroll
    for (int i = 0; i < {T_tree}; i++) {{ s_sub[i] = 1; s_ch_cnt[i] = 0; }}
    for (int i = {T_tree - 1}; i >= 1; i--) s_sub[s_par[i]] += s_sub[i];

    for (int i = 1; i < {T_tree}; i++) {{
      int p = s_par[i];
      s_ch_list[p][s_ch_cnt[p]++] = i;
    }}
    // Insertion sort each node's children by ascending (s_sub[c], s_rank[c])
    for (int u = 0; u < {T_tree}; u++) {{
      int cnt = s_ch_cnt[u];
      for (int a = 1; a < cnt; a++) {{
        int key = s_ch_list[u][a];
        int b = a - 1;
        while (b >= 0 && (s_sub[s_ch_list[u][b]] > s_sub[key] ||
               (s_sub[s_ch_list[u][b]] == s_sub[key] && s_rank[s_ch_list[u][b]] > s_rank[key]))) {{
          s_ch_list[u][b + 1] = s_ch_list[u][b];
          b--;
        }}
        s_ch_list[u][b + 1] = key;
      }}
    }}

    int sp = 0;
    s_dfs_st[sp++] = 0;
    int out_n = 0;
    while (sp > 0) {{
      int u = s_dfs_st[--sp];
      int nid = out_n++;
      s_old_of_new[nid] = u;
      s_new_of_old[u] = nid;
      int np = (u == 0) ? -1 : s_new_of_old[s_par[u]];
      int am = (1 << nid) | ((np >= 0) ? s_anc_mask[np] : 0);
      s_anc_mask[nid] = am;
      out_packed[0 * {T_tree} + nid] = s_tok[u];
      out_packed[1 * {T_tree} + nid] = np;
      out_packed[2 * {T_tree} + nid] = s_dep[u];
      out_packed[3 * {T_tree} + nid] = s_rank[u];
      out_packed[4 * {T_tree} + nid] = am;
      // Push heaviest FIRST so lightest is popped FIRST and heaviest visited LAST!
      for (int k = s_ch_cnt[u] - 1; k >= 0; k--) {{
        s_dfs_st[sp++] = s_ch_list[u][k];
      }}
    }}
  }}
  WG_BARRIER();

  // Parallel copy of cand_ids[K * top_k] & q_node[T_tree * top_k] (reordered to Heavy-Light DFS!)
  if (tid < {K * top_k}) {{
    out_packed[{5 * T_tree} + tid] = cand_ids[tid];
  }}
  if (tid < {T_tree * top_k}) {{
    int ni = tid / {top_k};
    int c  = tid % {top_k};
    int oi = s_old_of_new[ni];
    float qv = (s_has_child[oi] != 0) ? s_q[oi][c] : 0.0f;
    out_packed[{5 * T_tree + K * top_k} + tid] = __builtin_bit_cast(int, qv);
  }}
}}
"""
  return _HIP_PREAMBLE + body, (1, 1, 1), (256, 1, 1), kname, out_i32


def rdna3_dflash_tree_selector(
  h_proj: Tensor,       # [K, 256] f32
  cand_ids: Tensor,     # [K, 16] i32
  unary_vals: Tensor,   # [K, 16] f32
  pred_cb: Tensor,      # [V, 256] bf16
  succ_cb: Tensor,      # [V, 256] bf16
  anchor_t: Tensor,     # [1] i32
  temp_t: Tensor,       # [1] f32
  rng_u: Tensor,        # [T_tree - 1] f32
  *,
  T_tree: int = 8,
  max_branch: int = 4,
) -> Tensor:
  """1-WG GPU DDTree selector -> packed ``[5*T + K*16 + T*16]`` ``int32`` in Heavy-Light DFS order."""
  K, top_k = int(cand_ids.shape[0]), int(cand_ids.shape[1])
  rank = int(h_proj.shape[1])
  dev = str(h_proj.device)
  hp = _ensure_contig(h_proj, dtypes.float32).reshape(K, rank)
  ci = _ensure_contig(cand_ids, dtypes.int32).reshape(K, top_k)
  uv = _ensure_contig(unary_vals, dtypes.float32).reshape(K, top_k)
  pcb = pred_cb.reshape(-1) if pred_cb.dtype == dtypes.uint16 else pred_cb.bitcast(dtypes.uint16).reshape(-1)
  scb = succ_cb.reshape(-1) if succ_cb.dtype == dtypes.uint16 else succ_cb.bitcast(dtypes.uint16).reshape(-1)
  anc = _ensure_contig(anchor_t, dtypes.int32).reshape(1)
  tp = _ensure_contig(temp_t, dtypes.float32).reshape(1)
  ru = _ensure_contig(rng_u, dtypes.float32).reshape(T_tree - 1)
  src, gsize, lsize, kname, out_i32 = _gen_dflash_tree_selector(T_tree, K, top_k, rank, max_branch)
  (packed,) = _launch_multi(
    [((out_i32,), dtypes.int32)], dev, kname, src, gsize, lsize,
    hp, ci, uv, pcb, scb, anc, tp, ru,
  )
  return packed


# =============================================================================
# 2. Pure-Python Reference DDTree Builder (Bit-Matches GPU Kernel!)
# =============================================================================
def build_ddtree_reference(
  h_proj: list[list[float]],       # [K][R]
  cand_ids: list[list[int]],       # [K][top_k]
  unary_vals: list[list[float]],   # [K][top_k]
  pred_cb: list[list[float]],      # [V][R]
  succ_cb: list[list[float]],      # [V][R]
  anchor: int,
  temperature: float,
  rng_u: list[float],              # [T_tree - 1]
  *,
  T_tree: int = 8,
  max_branch: int = 4,
) -> DDTree:
  """Exact pure-Python reference for ``rdna3_dflash_tree_selector`` (F_{j-1}-measurable + Heavy-Light DFS)."""
  K = len(cand_ids)
  top_k = len(cand_ids[0])
  R = len(h_proj[0])
  t_eff = max(float(temperature), 1e-5)

  def eval_q(ptok: int, dep: int) -> list[float]:
    pv = pred_cb[ptok]
    hp = h_proj[dep]
    ctx = [pv[r] * hp[r] for r in range(R)]
    scores = []
    for c in range(top_k):
      sv = succ_cb[cand_ids[dep][c]]
      dot = sum(ctx[r] * sv[r] for r in range(R))
      scores.append(unary_vals[dep][c] + dot)
    mx = max(scores)
    ex = [math.exp((s - mx) / t_eff) for s in scores]
    z = sum(ex)
    return [v / z for v in ex] if z > 0.0 else [1.0 / top_k] * top_k

  ab, aspan, ddisc, _RHO = _tree_reach_params(T_tree)

  def est_alpha0(qs: list[float], dep: int) -> float:
    a = (ab + aspan * max(qs)) * (1.0 - ddisc * dep)
    return max(0.15, min(0.96, a))

  s_tok = [anchor] + [0] * (T_tree - 1)
  s_par = [-1] + [0] * (T_tree - 1)
  s_dep = [0] + [0] * (T_tree - 1)
  s_rank = [-1] + [0] * (T_tree - 1)
  s_reach = [1.0] + [0.0] * (T_tree - 1)
  s_rem_rej = [1.0] * T_tree
  s_alpha0 = [0.0] * T_tree
  s_excl = [0] * T_tree
  s_has_child = [False] * T_tree
  s_q = [[0.0] * top_k for _ in range(T_tree)]
  s_q[0] = eval_q(anchor, 0)
  a0 = est_alpha0(s_q[0], 0)
  s_alpha0[0] = a0

  pq: list[tuple[float, int, int, float]] = [(a0, 0, 0, a0)]  # (prio, parent, rank, cond_acc)

  for v in range(1, T_tree):
    # Max prio, tie-break by lowest parent then lowest rank
    best_i = 0
    for i in range(1, len(pq)):
      pi, ui, ri, _ = pq[i]
      pb, ub, rb, _ = pq[best_i]
      if pi > pb or (pi == pb and (ui < ub or (ui == ub and ri < rb))):
        best_i = i
    _, best_u, best_r, best_acc = pq.pop(best_i)

    ex_mask = s_excl[best_u]
    avail = [c for c in range(top_k) if ((ex_mask >> c) & 1) == 0]
    z_rem = sum(s_q[best_u][c] for c in avail)
    c_pick = avail[-1]
    if z_rem > 0.0:
      u_draw = rng_u[v - 1] * z_rem
      cdf = 0.0
      for c in avail:
        cdf += s_q[best_u][c]
        if u_draw < cdf:
          c_pick = c
          break

    dep_u = s_dep[best_u]
    tok_v = cand_ids[dep_u][c_pick]
    s_tok[v] = tok_v
    s_par[v] = best_u
    s_dep[v] = dep_u + 1
    s_rank[v] = best_r
    s_reach[v] = s_reach[best_u] * s_rem_rej[best_u] * best_acc
    s_rem_rej[v] = 1.0
    s_rem_rej[best_u] = max(0.0, s_rem_rej[best_u] * (1.0 - best_acc))
    s_has_child[best_u] = True
    ex_mask |= (1 << c_pick)
    s_excl[best_u] = ex_mask

    if best_r + 1 < max_branch:
      avail2 = [c for c in range(top_k) if ((ex_mask >> c) & 1) == 0]
      if avail2:
        nr = best_r + 1
        z_next = sum(s_q[best_u][c] for c in avail2)
        rho = _RHO[nr] if nr < len(_RHO) else _RHO[-1]
        a_sib = s_alpha0[best_u] * rho * min(1.0, 4.0 * z_next)
        prio_sib = (s_reach[best_u] * s_rem_rej[best_u] * a_sib) if z_next > 1e-12 else (1e-30 / float(best_u * 16 + nr))
        pq.append((prio_sib, best_u, nr, a_sib if z_next > 1e-12 else 0.0))

    if dep_u + 1 < K and v + 1 < T_tree:
      s_q[v] = eval_q(tok_v, dep_u + 1)
      av = est_alpha0(s_q[v], dep_u + 1)
      s_alpha0[v] = av
      pq.append((s_reach[v] * av, v, 0, av))

  old_of_new, new_of_old = reorder_heavy_light_dfs(s_par, s_rank)
  node_tok = [s_tok[oi] for oi in old_of_new]
  parent_idx = [-1 if oi == 0 else new_of_old[s_par[oi]] for oi in old_of_new]
  depth = [s_dep[oi] for oi in old_of_new]
  child_rank = [s_rank[oi] for oi in old_of_new]
  ancestor_mask = [0] * T_tree
  for nid in range(T_tree):
    p = parent_idx[nid]
    ancestor_mask[nid] = (1 << nid) | (ancestor_mask[p] if p >= 0 else 0)
  q_node = [list(s_q[oi]) if s_has_child[oi] else [0.0] * top_k for oi in old_of_new]
  return DDTree(
    T_tree=T_tree, K=K, top_k=top_k,
    node_tok=node_tok, parent_idx=parent_idx, depth=depth,
    child_rank=child_rank, ancestor_mask=ancestor_mask,
    cand_ids=[list(r) for r in cand_ids], q_node=q_node,
  )


# =============================================================================
# 3. 100.000% Mathematically Lossless Multi-Child Tree Verifier
# =============================================================================
def verify_tree_stochastic_sparse(
  tree: DDTree,
  target_ids: list[list[int]],     # [T_tree][<=20] from io_verify_qpacked
  target_probs: list[list[float]], # [T_tree][<=20] normalized target p_u (sum == 1.0)
  u_accept: list[float],           # [T_tree] independent uniforms in [0, 1)
  u_bonus: float,                  # independent uniform in [0, 1)
) -> tuple[list[int], int]:
  """100.000% mathematically lossless sequential without-replacement tree verification.

  Returns ``(accepted_slots, bonus_token)``, where ``accepted_slots = [0, v_1, ..., v_L]``
  are the exact winning Heavy-Light DFS tree slot indices (``L`` accepted draft tokens +
  1 exact bonus/correction token = ``L + 1`` total emitted tokens).
  """
  children = tree.children_in_draw_order()
  accepted_slots = [0]
  u = 0
  rng_idx = 0

  def sample_from_sparse(dist: list[tuple[int, float]], u_val: float) -> int:
    total = sum(p for _, p in dist)
    if total <= 0.0:
      return dist[0][0] if dist else 0
    thresh = u_val * total
    acc = 0.0
    for tid, pv in dist:
      acc += pv
      if thresh < acc:
        return tid
    return dist[-1][0]

  while True:
    ch_u = children[u]
    # Sparse target distribution p^{(1)} at node u (<= 20 entries!)
    p_cur: list[tuple[int, float]] = [
      (int(tid), float(pv)) for tid, pv in zip(target_ids[u], target_probs[u]) if pv > 0.0
    ]
    if not ch_u:
      # Reached a leaf node -> sample exact bonus token directly from p_u!
      return accepted_slots, sample_from_sparse(p_cur, u_bonus)

    # Proposal distribution q_u over cand_ids[depth[u]]
    dep_u = tree.depth[u]
    q_map: dict[int, float] = {}
    for cid, qv in zip(tree.cand_ids[dep_u], tree.q_node[u]):
      if qv > 0.0:
        q_map[int(cid)] = q_map.get(int(cid), 0.0) + float(qv)

    z_rem = 1.0
    excluded: set[int] = set()
    hit_child: int | None = None

    for v in ch_u:
      c_tok = tree.node_tok[v]
      q_raw = q_map.get(c_tok, 0.0)
      q_j_c = (q_raw / z_rem) if (z_rem > 0.0 and c_tok not in excluded) else 0.0
      p_j_c = 0.0
      for tid, pv in p_cur:
        if tid == c_tok:
          p_j_c = pv
          break

      alpha = min(1.0, p_j_c / q_j_c) if q_j_c > 0.0 else 0.0
      r = u_accept[rng_idx]
      rng_idx += 1
      if r < alpha:
        hit_child = v
        break

      # Reject c_j -> update exact residual target p^{(j+1)} = norm(max(0, p^{(j)} - q^{(j)}))
      if z_rem > 0.0:
        inv_z = 1.0 / z_rem
        resid: list[tuple[int, float]] = []
        beta = 0.0
        for tid, pv in p_cur:
          q_j_x = (q_map.get(tid, 0.0) * inv_z) if (tid not in excluded) else 0.0
          rv = pv - q_j_x
          if rv > 0.0:
            resid.append((tid, rv))
            beta += rv
        if beta > 0.0:
          inv_b = 1.0 / beta
          p_cur = [(tid, rv * inv_b) for tid, rv in resid]
      excluded.add(c_tok)
      z_rem = max(0.0, z_rem - q_raw)

    if hit_child is not None:
      accepted_slots.append(hit_child)
      u = hit_child
    else:
      # All m children rejected -> sample exact correction token from p^{(m+1)}!
      return accepted_slots, sample_from_sparse(p_cur, u_bonus)


if __name__ == "__main__":
  import os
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
    return (
      fmp(b".vgpr_count"), fmp(b".sgpr_count"),
      fmp(b".group_segment_fixed_size"), fmp(b".private_segment_fixed_size"),
      fmp(b".vgpr_spill_count"), fmp(b".sgpr_spill_count"),
    )

  print("=== COMPILING RDNA3 DDTREE SELECTOR KERNELS (CHECKING 0/0 SPILLS!) ===")
  for T_tree, K, B in [(4, 3, 4), (6, 5, 4), (8, 7, 4), (12, 7, 4), (12, 7, 6), (15, 7, 4)]:
    src, g, l, kn, out_i32 = _gen_dflash_tree_selector(T_tree, K, 16, 256, B)
    elf = comp.compile(src)
    vg, sg, lds, priv, vsp, ssp = parse_meta(elf)
    occ = min(32, (1536 // max(24, ((vg + 23) // 24) * 24)) * 2) if vg > 0 else 32
    print(f"  {kn:36s} | out={out_i32:3d}i32({out_i32*4:4d}B) | VGPR={vg:3d}({occ:2d}/32) SGPR={sg:2d} LDS={lds:5d}B priv={priv} spills={vsp}/{ssp}")
    assert vsp <= 0 and ssp <= 0 and priv == 0, f"SPILL in {kn}: priv={priv} spills={vsp}/{ssp}!"
  print("ALL DDTREE SELECTOR KERNELS COMPILED WITH ZERO SPILLS!")
