//! Pure-stdlib Heavy-Light DFS DDTree representation, packed GPU output decoder,
//! dynamic Bayes-optimal tree sizing, subtree pruning, linear SAM tree construction,
//! and lossless greedy tree verification.
//!
//! Exact Rust port of `dflash2_nemochonk.py` (`DDTree`, `unpack_ddtree_packed`,
//! `compute_ddtree_reach`, `choose_dynamic_tree_size`, `prune_ddtree`,
//! `compute_gdn_fork_stack_depth`, `reorder_heavy_light_dfs`) and
//! `nemochonk_runner.py` (linear SAM tree & greedy tree walk).

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq)]
pub struct DDTree {
    pub t_tree: usize,
    pub k: usize,
    pub top_k: usize,
    pub node_tok: Vec<i32>,
    pub parent_idx: Vec<i32>,
    pub depth: Vec<usize>,
    pub child_rank: Vec<i32>,
    pub ancestor_mask: Vec<i32>,
    pub cand_ids: Vec<Vec<i32>>,
    pub q_node: Vec<Vec<f32>>,
    pub reach_override: Option<Vec<f64>>,
}

impl DDTree {
    #[inline]
    pub fn packed_i32_len(t_tree: usize, k: usize, top_k: usize) -> usize {
        5 * t_tree + k * top_k + t_tree * top_k
    }

    /// Return children of each node sorted in ascending `child_rank` (draw order).
    pub fn children_in_draw_order(&self) -> Vec<Vec<usize>> {
        let mut ch: Vec<Vec<usize>> = vec![Vec::new(); self.t_tree];
        for v in 1..self.t_tree {
            let p = self.parent_idx[v];
            if p >= 0 && (p as usize) < self.t_tree {
                ch[p as usize].push(v);
            }
        }
        for list in &mut ch {
            list.sort_by_key(|&v| self.child_rank[v]);
        }
        ch
    }

    /// Peak fork-stack depth required for single-pass DFS recurrent state snapshots.
    pub fn gdn_fork_stack_depth(&self) -> Result<usize, String> {
        compute_gdn_fork_stack_depth(&self.parent_idx)
    }
}

/// Compute peak fork-stack depth for DFS traversal of a rooted tree given `parent_idx`.
pub fn compute_gdn_fork_stack_depth(parent_idx: &[i32]) -> Result<usize, String> {
    let t = parent_idx.len();
    if t <= 1 {
        return Ok(0);
    }
    let mut rem_children = vec![0usize; t];
    for v in 1..t {
        let p = parent_idx[v];
        if p < 0 || (p as usize) >= v {
            return Err(format!("Not topological: parent_idx[{}]={}", v, p));
        }
        rem_children[p as usize] += 1;
    }
    let mut stack: Vec<usize> = Vec::new();
    let mut active: i32 = -1;
    let mut peak = 0usize;
    for v in 0..t {
        if v > 0 {
            let p = parent_idx[v] as usize;
            if active != p as i32 {
                if stack.last().copied() != Some(p) {
                    return Err(format!(
                        "Non-DFS order at v={}: parent={}, active={}, stack={:?}",
                        v, p, active, stack
                    ));
                }
                if rem_children[p] == 1 {
                    stack.pop();
                }
            }
            rem_children[p] -= 1;
        }
        active = v as i32;
        if rem_children[v] > 1 {
            stack.push(v);
            if stack.len() > peak {
                peak = stack.len();
            }
        }
    }
    Ok(peak)
}

/// Reorder a rooted tree into Heavy-Light DFS order (lightest subtrees visited first so fork stack <= log2(T)).
/// Returns `(old_of_new, new_of_old)`.
pub fn reorder_heavy_light_dfs(parent_idx: &[i32], child_rank: Option<&[i32]>) -> (Vec<usize>, Vec<usize>) {
    let t = parent_idx.len();
    if t == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut sub = vec![1usize; t];
    for u in (1..t).rev() {
        sub[parent_idx[u] as usize] += sub[u];
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); t];
    for v in 1..t {
        children[parent_idx[v] as usize].push(v);
    }
    for u in 0..t {
        children[u].sort_by_key(|&v| {
            let rk = child_rank.map_or(v as i32, |cr| cr[v]);
            (sub[v], rk)
        });
    }
    let mut old_of_new = Vec::with_capacity(t);
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        old_of_new.push(u);
        for &v in children[u].iter().rev() {
            stack.push(v);
        }
    }
    let mut new_of_old = vec![0usize; t];
    for (ni, &oi) in old_of_new.iter().enumerate() {
        new_of_old[oi] = ni;
    }
    (old_of_new, new_of_old)
}

/// Decode the packed `[5*T + K*top_k + T*top_k]` u32/i32 GPU DDTree selector output bit-for-bit.
pub fn unpack_ddtree_packed(
    packed_u32: &[u32],
    t_tree: usize,
    k: usize,
    top_k: usize,
) -> Result<DDTree, String> {
    let expected = DDTree::packed_i32_len(t_tree, k, top_k);
    if packed_u32.len() != expected {
        return Err(format!(
            "unpack_ddtree_packed: expected {} u32s (T={}, K={}, top_k={}), got {}",
            expected,
            t_tree,
            k,
            top_k,
            packed_u32.len()
        ));
    }
    let mut o = 0usize;
    let node_tok: Vec<i32> = packed_u32[o..o + t_tree].iter().map(|&x| x as i32).collect();
    o += t_tree;
    let parent_idx: Vec<i32> = packed_u32[o..o + t_tree].iter().map(|&x| x as i32).collect();
    o += t_tree;
    let depth: Vec<usize> = packed_u32[o..o + t_tree].iter().map(|&x| x as usize).collect();
    o += t_tree;
    let child_rank: Vec<i32> = packed_u32[o..o + t_tree].iter().map(|&x| x as i32).collect();
    o += t_tree;
    let ancestor_mask: Vec<i32> = packed_u32[o..o + t_tree].iter().map(|&x| x as i32).collect();
    o += t_tree;

    let mut cand_ids = Vec::with_capacity(k);
    for _ in 0..k {
        cand_ids.push(packed_u32[o..o + top_k].iter().map(|&x| x as i32).collect());
        o += top_k;
    }

    let mut q_node = Vec::with_capacity(t_tree);
    for _ in 0..t_tree {
        q_node.push(packed_u32[o..o + top_k].iter().map(|&x| f32::from_bits(x)).collect());
        o += top_k;
    }

    Ok(DDTree {
        t_tree,
        k,
        top_k,
        node_tok,
        parent_idx,
        depth,
        child_rank,
        ancestor_mask,
        cand_ids,
        q_node,
        reach_override: None,
    })
}

/// Convenience wrapper accepting `&[i32]`.
pub fn unpack_ddtree_packed_i32(
    packed_i32: &[i32],
    t_tree: usize,
    k: usize,
    top_k: usize,
) -> Result<DDTree, String> {
    let u32s: Vec<u32> = packed_i32.iter().map(|&x| x as u32).collect();
    unpack_ddtree_packed(&u32s, t_tree, k, top_k)
}

/// Compute exact conditional reach probability `reach[v]` for every node `v` in `tree`.
pub fn compute_ddtree_reach(tree: &DDTree) -> Vec<f64> {
    if let Some(ref ro) = tree.reach_override {
        if ro.len() == tree.t_tree {
            return ro.clone();
        }
    }
    let t = tree.t_tree;
    let mut reach = vec![1.0f64; t];
    for v in 1..t {
        let p = tree.parent_idx[v];
        if p < 0 || (p as usize) >= t {
            reach[v] = 0.0;
            continue;
        }
        let pu = p as usize;
        let dep_p = tree.depth[pu];
        let tok_v = tree.node_tok[v];
        let mut qv = 0.0f64;
        if dep_p < tree.cand_ids.len() && pu < tree.q_node.len() {
            for (&cid, &q_val) in tree.cand_ids[dep_p].iter().zip(tree.q_node[pu].iter()) {
                if cid == tok_v {
                    qv = q_val as f64;
                    break;
                }
            }
        }
        reach[v] = reach[pu] * qv;
    }
    reach
}

/// Bayes-optimal per-step dynamic tree size maximizing expected tok/s `E[acc(T)] / cost(T)`.
///
/// Matches `dflash2_nemochonk.py:choose_dynamic_tree_size` (default `alpha = 1.0`).
pub fn choose_dynamic_tree_size(
    tree: &DDTree,
    candidate_sizes: &[usize],
    cost_ema_ms: &HashMap<usize, f64>,
    alpha: f64,
) -> usize {
    let t_full = tree.t_tree;
    let mut valid: Vec<usize> = candidate_sizes
        .iter()
        .copied()
        .filter(|&t| t >= 2 && t <= t_full)
        .collect();
    valid.sort_unstable();
    valid.dedup();
    if valid.is_empty() {
        return t_full;
    }
    if valid.len() == 1 {
        return valid[0];
    }

    let reach = compute_ddtree_reach(tree);
    let mut non_root: Vec<f64> = reach[1..]
        .iter()
        .map(|&r| if r > 0.0 { r.powf(alpha) } else { 0.0 })
        .collect();
    non_root.sort_by(|a, b| b.total_cmp(a));

    let default_cost = |t: usize| -> f64 {
        match t {
            2 => 110.0,
            4 => 145.0,
            6 => 185.0,
            8 => 215.0,
            12 => 280.0,
            16 => 350.0,
            _ => 80.0 + 18.0 * (t as f64),
        }
    };

    let mut best_t = valid[0];
    let mut best_rate = -1.0f64;
    for &t in &valid {
        let e_acc = 1.0 + non_root[..(t - 1).min(non_root.len())].iter().sum::<f64>();
        let c_ms = cost_ema_ms.get(&t).copied().unwrap_or_else(|| default_cost(t));
        let rate = e_acc / c_ms.max(1.0);
        if rate > best_rate {
            best_rate = rate;
            best_t = t;
        }
    }
    best_t
}

/// Prune a `DDTree` to its top-`target_t` highest-reach nodes (guaranteed connected rooted subtree
/// preserving Heavy-Light DFS order).
pub fn prune_ddtree(tree: &DDTree, target_t: usize) -> DDTree {
    let t_full = tree.t_tree;
    if target_t >= t_full {
        return tree.clone();
    }
    assert!(target_t >= 2, "target_t must be >= 2, got {}", target_t);

    let reach = compute_ddtree_reach(tree);
    let mut order: Vec<usize> = (1..t_full).collect();
    order.sort_by(|&a, &b| {
        reach[b]
            .total_cmp(&reach[a])
            .then_with(|| tree.depth[a].cmp(&tree.depth[b]))
            .then_with(|| tree.child_rank[a].cmp(&tree.child_rank[b]))
            .then_with(|| a.cmp(&b))
    });

    let mut keep_set: HashSet<usize> = HashSet::with_capacity(target_t);
    keep_set.insert(0);
    for &v in order.iter().take(target_t - 1) {
        keep_set.insert(v);
    }

    // Defensive ancestor closure (always holds when reach[v] <= reach[parent[v]])
    let snapshot: Vec<usize> = keep_set.iter().copied().collect();
    for v in snapshot {
        let mut cur = v;
        while cur > 0 {
            let p = tree.parent_idx[cur] as usize;
            keep_set.insert(p);
            cur = p;
        }
    }

    let mut old_ids: Vec<usize> = keep_set.into_iter().collect();
    old_ids.sort_unstable();
    old_ids.truncate(target_t);

    let mut new_of_old: HashMap<usize, usize> = HashMap::with_capacity(old_ids.len());
    for (ni, &oi) in old_ids.iter().enumerate() {
        new_of_old.insert(oi, ni);
    }

    let n_new = old_ids.len();
    let new_tok: Vec<i32> = old_ids.iter().map(|&oi| tree.node_tok[oi]).collect();
    let mut new_par = Vec::with_capacity(n_new);
    new_par.push(-1i32);
    for &oi in &old_ids[1..] {
        new_par.push(new_of_old[&(tree.parent_idx[oi] as usize)] as i32);
    }
    let new_dep: Vec<usize> = old_ids.iter().map(|&oi| tree.depth[oi]).collect();
    let new_rank: Vec<i32> = old_ids.iter().map(|&oi| tree.child_rank[oi]).collect();
    let new_q: Vec<Vec<f32>> = old_ids.iter().map(|&oi| tree.q_node[oi].clone()).collect();

    let mut new_mask = vec![0i32; n_new];
    new_mask[0] = 1;
    for ni in 1..n_new {
        new_mask[ni] = (1 << ni) | new_mask[new_par[ni] as usize];
    }

    DDTree {
        t_tree: n_new,
        k: tree.k,
        top_k: tree.top_k,
        node_tok: new_tok,
        parent_idx: new_par,
        depth: new_dep,
        child_rank: new_rank,
        ancestor_mask: new_mask,
        cand_ids: tree.cand_ids.clone(),
        q_node: new_q,
        reach_override: tree.reach_override.as_ref().map(|ro| {
            old_ids.iter().map(|&oi| ro.get(oi).copied().unwrap_or(0.0)).collect()
        }),
    }
}

/// Construct a linear chain `DDTree` from `(anchor, draft_toks)` for zero-compile SAM tree reuse.
pub fn make_linear_ddtree(anchor: i32, draft_toks: &[i32]) -> DDTree {
    let t_tree = 1 + draft_toks.len();
    let mut node_tok = Vec::with_capacity(t_tree);
    node_tok.push(anchor);
    node_tok.extend_from_slice(draft_toks);

    let mut parent_idx = Vec::with_capacity(t_tree);
    parent_idx.push(-1i32);
    for i in 0..draft_toks.len() {
        parent_idx.push(i as i32);
    }

    let depth: Vec<usize> = (0..t_tree).collect();
    let mut child_rank = Vec::with_capacity(t_tree);
    child_rank.push(-1i32);
    child_rank.resize(t_tree, 0);

    let ancestor_mask: Vec<i32> = (0..t_tree).map(|i| ((1u32 << (i + 1)) - 1) as i32).collect();
    let cand_ids: Vec<Vec<i32>> = draft_toks.iter().map(|&t| vec![t]).collect();
    let q_node: Vec<Vec<f32>> = vec![vec![1.0f32]; t_tree];

    DDTree {
        t_tree,
        k: draft_toks.len(),
        top_k: 1,
        node_tok,
        parent_idx,
        depth,
        child_rank,
        ancestor_mask,
        cand_ids,
        q_node,
        reach_override: None,
    }
}

/// Construct a 2-branch Heavy-Light DFS `DDTree` of exact size `target_t` covering both
/// `primary` (most-recent SAM continuation) and `secondary` (2nd most-recent continuation)
/// after sharing any common prefix. Guarantees `gdn_fork_stack_depth <= 1`.
pub fn make_branching_sam_ddtree(
    anchor: i32,
    primary: &[i32],
    secondary: &[i32],
    target_t: usize,
) -> DDTree {
    if target_t <= 2 || secondary.is_empty() || primary.is_empty() {
        let take = target_t.saturating_sub(1).min(primary.len());
        return make_linear_ddtree(anchor, &primary[..take]);
    }
    // Find shared prefix length between primary and secondary
    let mut shared = 0usize;
    while shared < primary.len() && shared < secondary.len() && primary[shared] == secondary[shared] {
        shared += 1;
    }
    let budget = target_t - 1;
    if shared >= budget || shared >= secondary.len() {
        let take = budget.min(primary.len());
        return make_linear_ddtree(anchor, &primary[..take]);
    }

    // Allocate budget: shared prefix + split remaining (~65% primary, ~35% secondary, min 1 sec)
    let rem = budget - shared;
    let max_sec = (secondary.len() - shared).min(rem / 2).max(1);
    let max_pri = (primary.len() - shared).min(rem);
    let sec_len = if max_pri + max_sec <= rem {
        max_sec
    } else {
        (rem / 3).max(1).min(max_sec)
    };
    let pri_len = (rem - sec_len).min(primary.len() - shared);
    // If primary was shorter than allocated, give leftover to secondary
    let sec_len = (rem - pri_len).min(secondary.len() - shared);

    let mut raw_tok = Vec::with_capacity(target_t);
    let mut raw_par = Vec::with_capacity(target_t);
    let mut raw_dep = Vec::with_capacity(target_t);
    let mut raw_rank = Vec::with_capacity(target_t);
    let mut raw_reach = Vec::with_capacity(target_t);

    raw_tok.push(anchor);
    raw_par.push(-1i32);
    raw_dep.push(0usize);
    raw_rank.push(-1i32);
    raw_reach.push(1.0f64);

    let mut cur = 0usize;
    for i in 0..shared {
        let idx = raw_tok.len();
        raw_tok.push(primary[i]);
        raw_par.push(cur as i32);
        raw_dep.push(i + 1);
        raw_rank.push(0);
        raw_reach.push(0.88f64.powi((i + 1) as i32));
        cur = idx;
    }
    let fork_node = cur;
    let fork_reach = raw_reach[fork_node];

    // Primary tail (rank 0)
    let mut p_cur = fork_node;
    for j in 0..pri_len {
        let idx = raw_tok.len();
        raw_tok.push(primary[shared + j]);
        raw_par.push(p_cur as i32);
        raw_dep.push(shared + j + 1);
        raw_rank.push(0);
        raw_reach.push(fork_reach * 0.65 * 0.84f64.powi(j as i32));
        p_cur = idx;
    }

    // Secondary tail (rank 1 at fork_node, rank 0 below)
    let mut s_cur = fork_node;
    for j in 0..sec_len {
        let idx = raw_tok.len();
        raw_tok.push(secondary[shared + j]);
        raw_par.push(s_cur as i32);
        raw_dep.push(shared + j + 1);
        raw_rank.push(if j == 0 { 1 } else { 0 });
        raw_reach.push(fork_reach * 0.35 * 0.80f64.powi(j as i32));
        s_cur = idx;
    }

    let t = raw_tok.len();
    let (old_of_new, new_of_old) = reorder_heavy_light_dfs(&raw_par, Some(&raw_rank));
    let new_tok: Vec<i32> = old_of_new.iter().map(|&oi| raw_tok[oi]).collect();
    let mut new_par = Vec::with_capacity(t);
    new_par.push(-1i32);
    for &oi in &old_of_new[1..] {
        new_par.push(new_of_old[raw_par[oi] as usize] as i32);
    }
    let new_dep: Vec<usize> = old_of_new.iter().map(|&oi| raw_dep[oi]).collect();
    let new_rank: Vec<i32> = old_of_new.iter().map(|&oi| raw_rank[oi]).collect();
    let new_reach: Vec<f64> = old_of_new.iter().map(|&oi| raw_reach[oi]).collect();
    let mut new_mask = vec![0i32; t];
    new_mask[0] = 1;
    for ni in 1..t {
        new_mask[ni] = (1 << ni) | new_mask[new_par[ni] as usize];
    }
    let max_dep = new_dep.iter().copied().max().unwrap_or(0);
    DDTree {
        t_tree: t,
        k: max_dep,
        top_k: 1,
        node_tok: new_tok,
        parent_idx: new_par,
        depth: new_dep,
        child_rank: new_rank,
        ancestor_mask: new_mask,
        cand_ids: vec![vec![0]; max_dep],
        q_node: vec![vec![0.0]; t],
        reach_override: Some(new_reach),
    }
}

/// Losslessly graft up to `max_graft` SAM continuation tokens into an existing `DDTree` by
/// replacing the lowest-reach leaf(s) whose reach is below `max_victim_reach`.
///
/// Always preserves Heavy-Light DFS order, `ancestor_mask`, and `gdn_fork_stack_depth <= log2(T)`.
/// Returns `(updated_tree, n_grafted)`.
pub fn graft_sam_into_ddtree(
    tree: &DDTree,
    sam_toks: &[i32],
    max_graft: usize,
    max_victim_reach: f64,
) -> (DDTree, usize) {
    let t = tree.t_tree;
    if t <= 2 || sam_toks.is_empty() || max_graft == 0 {
        return (tree.clone(), 0);
    }
    let mut node_tok = tree.node_tok.clone();
    let mut parent_idx = tree.parent_idx.clone();
    let mut depth = tree.depth.clone();
    let mut child_rank = tree.child_rank.clone();
    let mut reach = compute_ddtree_reach(tree);

    // 1. Walk as far as `sam_toks` already exists in `tree` starting from root 0.
    let mut cur_u = 0usize;
    let mut matched = 0usize;
    while matched < sam_toks.len() && matched < max_graft {
        let want = sam_toks[matched];
        let mut found = None;
        for v in 1..t {
            if parent_idx[v] == cur_u as i32 && node_tok[v] == want {
                found = Some(v);
                break;
            }
        }
        if let Some(v) = found {
            cur_u = v;
            matched += 1;
        } else {
            break;
        }
    }
    if matched >= sam_toks.len() || matched >= max_graft {
        return (tree.clone(), 0);
    }

    // 2. Iteratively graft remaining SAM tokens by replacing the lowest-reach eligible leaf.
    let mut n_grafted = 0usize;
    let mut protected = vec![false; t];
    // Protect root and the entire path from root -> cur_u!
    {
        let mut x = cur_u as i32;
        while x >= 0 {
            protected[x as usize] = true;
            x = parent_idx[x as usize];
        }
    }

    while matched < sam_toks.len() && matched < max_graft {
        // Compute current child counts to identify leaves.
        let mut ch_cnt = vec![0usize; t];
        for v in 1..t {
            let p = parent_idx[v];
            if p >= 0 && (p as usize) < t {
                ch_cnt[p as usize] += 1;
            }
        }
        // Pick lowest-reach unprotected leaf below `max_victim_reach`.
        let mut best_vic: Option<usize> = None;
        let mut best_r = max_victim_reach;
        for v in 1..t {
            if protected[v] || ch_cnt[v] > 0 {
                continue;
            }
            if reach[v] < best_r {
                best_r = reach[v];
                best_vic = Some(v);
            }
        }
        let Some(vic) = best_vic else {
            break;
        };
        let mut next_rank = 0i32;
        for v in 1..t {
            if v != vic && parent_idx[v] == cur_u as i32 && child_rank[v] >= next_rank {
                next_rank = child_rank[v] + 1;
            }
        }
        node_tok[vic] = sam_toks[matched];
        parent_idx[vic] = cur_u as i32;
        depth[vic] = depth[cur_u] + 1;
        child_rank[vic] = next_rank;
        // Mark grafted node protected & give it realistic reach so it won't be re-evicted
        protected[vic] = true;
        reach[vic] = (max_victim_reach + 0.20).min(0.85);
        cur_u = vic;
        matched += 1;
        n_grafted += 1;
    }

    if n_grafted == 0 {
        return (tree.clone(), 0);
    }

    // 3. Reorder into canonical Heavy-Light DFS order (guarantees topological order + fork stack <= log2(T)!).
    // First sort into any topological order so `reorder_heavy_light_dfs` sees parent < child.
    let mut topo = Vec::with_capacity(t);
    topo.push(0usize);
    let mut idx = 0usize;
    while idx < topo.len() {
        let u = topo[idx];
        idx += 1;
        for v in 1..t {
            if parent_idx[v] == u as i32 {
                topo.push(v);
            }
        }
    }
    let mut inv_topo = vec![0usize; t];
    for (ni, &oi) in topo.iter().enumerate() {
        inv_topo[oi] = ni;
    }
    let topo_par: Vec<i32> = topo
        .iter()
        .enumerate()
        .map(|(ni, &oi)| if ni == 0 { -1 } else { inv_topo[parent_idx[oi] as usize] as i32 })
        .collect();
    let topo_rank: Vec<i32> = topo.iter().map(|&oi| child_rank[oi]).collect();
    let (hl_old_of_new, _) = reorder_heavy_light_dfs(&topo_par, Some(&topo_rank));
    let orig_of_final: Vec<usize> = hl_old_of_new.iter().map(|&ti| topo[ti]).collect();
    let mut final_of_orig = vec![0usize; t];
    for (fi, &oi) in orig_of_final.iter().enumerate() {
        final_of_orig[oi] = fi;
    }

    let new_tok: Vec<i32> = orig_of_final.iter().map(|&oi| node_tok[oi]).collect();
    let mut new_par = Vec::with_capacity(t);
    new_par.push(-1i32);
    for &oi in &orig_of_final[1..] {
        new_par.push(final_of_orig[parent_idx[oi] as usize] as i32);
    }
    let new_dep: Vec<usize> = orig_of_final.iter().map(|&oi| depth[oi]).collect();
    let new_rank: Vec<i32> = orig_of_final.iter().map(|&oi| child_rank[oi]).collect();
    let new_q: Vec<Vec<f32>> = orig_of_final.iter().map(|&oi| tree.q_node[oi].clone()).collect();
    let new_reach: Vec<f64> = orig_of_final.iter().map(|&oi| reach[oi]).collect();
    let mut new_mask = vec![0i32; t];
    new_mask[0] = 1;
    for fi in 1..t {
        new_mask[fi] = (1 << fi) | new_mask[new_par[fi] as usize];
    }

    (
        DDTree {
            t_tree: t,
            k: tree.k,
            top_k: tree.top_k,
            node_tok: new_tok,
            parent_idx: new_par,
            depth: new_dep,
            child_rank: new_rank,
            ancestor_mask: new_mask,
            cand_ids: tree.cand_ids.clone(),
            q_node: new_q,
            reach_override: Some(new_reach),
        },
        n_grafted,
    )
}

/// Exact lossless greedy verification walk down a Heavy-Light DFS `DDTree`.
///
/// Returns `(accepted_path_indices, emitted_tokens)` where `accepted_path_indices` always starts
/// with `0` (the anchor) and has length `== emitted_tokens.len()`.
pub fn verify_tree_greedy(tree: &DDTree, target_argmax: &[i32]) -> (Vec<usize>, Vec<i32>) {
    verify_tree_greedy_masked(tree, target_argmax, None)
}

/// Exact lossless greedy verification walk restricted to surviving nodes (`alive[v] == true`).
/// Because mid-pass cache-aware pruning always prunes whole subtrees and never prunes node 0,
/// every surviving node's causal ancestors are intact and greedy output is 100% bit-exact!
pub fn verify_tree_greedy_masked(
    tree: &DDTree,
    target_argmax: &[i32],
    alive: Option<&[bool]>,
) -> (Vec<usize>, Vec<i32>) {
    assert!(
        target_argmax.len() >= tree.t_tree && tree.t_tree >= 1,
        "target_argmax len {} < tree.t_tree {}",
        target_argmax.len(),
        tree.t_tree
    );
    let children = tree.children_in_draw_order();
    let mut accepted_nodes = vec![0usize];
    let mut emitted = Vec::new();
    let mut u = 0usize;

    loop {
        let tgt = target_argmax[u];
        emitted.push(tgt);
        let mut hit = None;
        for &v in &children[u] {
            if let Some(mask) = alive {
                if v >= mask.len() || !mask[v] {
                    continue;
                }
            }
            if tree.node_tok[v] == tgt {
                hit = Some(v);
                break;
            }
        }
        match hit {
            Some(v) => {
                accepted_nodes.push(v);
                u = v;
            }
            None => break,
        }
    }
    (accepted_nodes, emitted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_tree_for_test(tree: &DDTree) -> Vec<u32> {
        let mut out = Vec::with_capacity(DDTree::packed_i32_len(tree.t_tree, tree.k, tree.top_k));
        out.extend(tree.node_tok.iter().map(|&x| x as u32));
        out.extend(tree.parent_idx.iter().map(|&x| x as u32));
        out.extend(tree.depth.iter().map(|&x| x as u32));
        out.extend(tree.child_rank.iter().map(|&x| x as u32));
        out.extend(tree.ancestor_mask.iter().map(|&x| x as u32));
        for row in &tree.cand_ids {
            out.extend(row.iter().map(|&x| x as u32));
        }
        for row in &tree.q_node {
            out.extend(row.iter().map(|&x| x.to_bits()));
        }
        out
    }

    #[test]
    fn test_unpack_roundtrip_and_reach() {
        // Branching Heavy-Light DFS tree (T=6):
        //   0 (root, tok=10)
        //   |-- 1 (light child, tok=21, q=0.25)
        //   `-- 2 (heavy child, tok=20, q=0.70)
        //       |-- 3 (light child, tok=31, q=0.20)
        //       `-- 4 (heavy child, tok=30, q=0.75)
        //           `-- 5 (tok=40, q=0.80)
        let orig = DDTree {
            t_tree: 6,
            k: 3,
            top_k: 4,
            node_tok: vec![10, 21, 20, 31, 30, 40],
            parent_idx: vec![-1, 0, 0, 2, 2, 4],
            depth: vec![0, 1, 1, 2, 2, 3],
            child_rank: vec![-1, 1, 0, 1, 0, 0],
            ancestor_mask: vec![0b000001, 0b000011, 0b000101, 0b001101, 0b010101, 0b110101],
            cand_ids: vec![
                vec![20, 21, 22, 23],
                vec![30, 31, 32, 33],
                vec![40, 41, 42, 43],
            ],
            q_node: vec![
                vec![0.70, 0.25, 0.03, 0.02],
                vec![0.0, 0.0, 0.0, 0.0],
                vec![0.75, 0.20, 0.03, 0.02],
                vec![0.0, 0.0, 0.0, 0.0],
                vec![0.80, 0.10, 0.05, 0.05],
                vec![0.0, 0.0, 0.0, 0.0],
            ],
            reach_override: None,
        };

        let packed = pack_tree_for_test(&orig);
        let unpacked = unpack_ddtree_packed(&packed, 6, 3, 4).unwrap();
        assert_eq!(unpacked, orig);
        assert!(unpacked.gdn_fork_stack_depth().unwrap() <= 2);

        let reach = compute_ddtree_reach(&unpacked);
        assert!((reach[0] - 1.0).abs() < 1e-6);
        assert!((reach[1] - 0.25).abs() < 1e-6);
        assert!((reach[2] - 0.70).abs() < 1e-6);
        assert!((reach[3] - 0.70 * 0.20).abs() < 1e-6);
        assert!((reach[4] - 0.70 * 0.75).abs() < 1e-6);
        assert!((reach[5] - 0.70 * 0.75 * 0.80).abs() < 1e-6);
    }

    #[test]
    fn test_choose_dynamic_tree_size_and_prune_dfs() {
        // Matches dflash2_nemochonk.py self-test 3c!
        let mut cand_ids = Vec::new();
        for d in 0..7 {
            let mut row = vec![0i32; 16];
            row[0] = 11 + d as i32;
            cand_ids.push(row);
        }
        let mut q_node = Vec::new();
        for _ in 0..7 {
            let mut row = vec![0.0f32; 16];
            row[0] = 0.55;
            q_node.push(row);
        }
        q_node.push(vec![0.0f32; 16]);

        let cal_tree = DDTree {
            t_tree: 8,
            k: 7,
            top_k: 16,
            node_tok: vec![10, 11, 12, 13, 14, 15, 16, 17],
            parent_idx: vec![-1, 0, 1, 2, 3, 4, 5, 6],
            depth: vec![0, 1, 2, 3, 4, 5, 6, 7],
            child_rank: vec![-1, 0, 0, 0, 0, 0, 0, 0],
            ancestor_mask: (0..8).map(|i| ((1u32 << (i + 1)) - 1) as i32).collect(),
            cand_ids,
            q_node,
            reach_override: None,
        };

        let empty_costs = HashMap::new();
        let t_flat = choose_dynamic_tree_size(&cal_tree, &[2, 4, 8], &empty_costs, 1.0);
        let t_sharp = choose_dynamic_tree_size(&cal_tree, &[2, 4, 8], &empty_costs, 0.65);
        assert!(t_sharp >= t_flat);
        assert!(t_sharp == 4 || t_sharp == 8);

        // Prune branching Heavy-Light DFS tree from T=6 -> T=4 (keeps nodes 0, 2, 4, 5 -> reach 1.0, 0.70, 0.525, 0.42!)
        let branch = DDTree {
            t_tree: 6,
            k: 3,
            top_k: 4,
            node_tok: vec![10, 21, 20, 31, 30, 40],
            parent_idx: vec![-1, 0, 0, 2, 2, 4],
            depth: vec![0, 1, 1, 2, 2, 3],
            child_rank: vec![-1, 1, 0, 1, 0, 0],
            ancestor_mask: vec![0b000001, 0b000011, 0b000101, 0b001101, 0b010101, 0b110101],
            cand_ids: vec![
                vec![20, 21, 22, 23],
                vec![30, 31, 32, 33],
                vec![40, 41, 42, 43],
            ],
            q_node: vec![
                vec![0.70, 0.25, 0.03, 0.02],
                vec![0.0; 4],
                vec![0.75, 0.20, 0.03, 0.02],
                vec![0.0; 4],
                vec![0.80, 0.10, 0.05, 0.05],
                vec![0.0; 4],
            ],
            reach_override: None,
        };
        let pruned = prune_ddtree(&branch, 4);
        assert_eq!(pruned.t_tree, 4);
        assert_eq!(pruned.node_tok, vec![10, 20, 30, 40]);
        assert_eq!(pruned.parent_idx, vec![-1, 0, 1, 2]);
        assert_eq!(pruned.depth, vec![0, 1, 2, 3]);
        assert_eq!(pruned.ancestor_mask, vec![0b0001, 0b0011, 0b0111, 0b1111]);
        assert_eq!(pruned.gdn_fork_stack_depth().unwrap(), 0);
    }

    #[test]
    fn test_make_linear_and_verify_tree_greedy() {
        let lin = make_linear_ddtree(100, &[101, 102, 103]);
        assert_eq!(lin.t_tree, 4);
        assert_eq!(lin.node_tok, vec![100, 101, 102, 103]);
        assert_eq!(lin.parent_idx, vec![-1, 0, 1, 2]);
        assert_eq!(lin.ancestor_mask, vec![0b1, 0b11, 0b111, 0b1111]);

        // Accept 2 drafts + bonus 999 at slot 2
        let (acc, emit) = verify_tree_greedy(&lin, &[101, 102, 999, 888]);
        assert_eq!(acc, vec![0, 1, 2]);
        assert_eq!(emit, vec![101, 102, 999]);

        // Accept ALL 3 drafts + bonus 777 at leaf slot 3
        let (acc_all, emit_all) = verify_tree_greedy(&lin, &[101, 102, 103, 777]);
        assert_eq!(acc_all, vec![0, 1, 2, 3]);
        assert_eq!(emit_all, vec![101, 102, 103, 777]);

        // Branching tree verification picking non-linear path [0, 2, 4, 5] + bonus 55
        let branch = DDTree {
            t_tree: 6,
            k: 3,
            top_k: 4,
            node_tok: vec![10, 21, 20, 31, 30, 40],
            parent_idx: vec![-1, 0, 0, 2, 2, 4],
            depth: vec![0, 1, 1, 2, 2, 3],
            child_rank: vec![-1, 1, 0, 1, 0, 0],
            ancestor_mask: vec![0b000001, 0b000011, 0b000101, 0b001101, 0b010101, 0b110101],
            cand_ids: vec![vec![20, 21, 22, 23], vec![30, 31, 32, 33], vec![40, 41, 42, 43]],
            q_node: vec![vec![0.0; 4]; 6],
            reach_override: None,
        };
        let (acc_b, emit_b) = verify_tree_greedy(&branch, &[20, 99, 30, 88, 40, 55]);
        assert_eq!(acc_b, vec![0, 2, 4, 5]);
        assert_eq!(emit_b, vec![20, 30, 40, 55]);

        // Heavy-Light DFS reordering test
        let (old_of_new, new_of_old) = reorder_heavy_light_dfs(&[-1, 0, 0, 1, 1, 3], Some(&[-1, 0, 1, 0, 1, 0]));
        let mut new_par = vec![-1i32; 6];
        for (ni, &oi) in old_of_new.iter().enumerate() {
            if oi > 0 {
                new_par[ni] = new_of_old[[-1, 0, 0, 1, 1, 3][oi] as usize] as i32;
            }
        }
        assert!(compute_gdn_fork_stack_depth(&new_par).unwrap() <= 2);

        // 2-branch SAM tree covers BOTH primary and secondary continuations with fork_stack <= 1
        let bsam = make_branching_sam_ddtree(10, &[20, 30, 40, 50, 60], &[20, 91, 92, 93, 94], 6);
        assert_eq!(bsam.t_tree, 6);
        assert!(bsam.gdn_fork_stack_depth().unwrap() <= 1);
        let reach = compute_ddtree_reach(&bsam);
        assert!(reach.iter().all(|&r| r > 0.1));
        // Verify secondary branch hit [10 -> 20 -> 91 -> 92]
        let mut argmax = vec![999i32; 6];
        for v in 1..6 {
            let p = bsam.parent_idx[v] as usize;
            if bsam.node_tok[v] == 20 || bsam.node_tok[v] == 91 || bsam.node_tok[v] == 92 {
                argmax[p] = bsam.node_tok[v];
            }
        }
        let (acc_s, emit_s) = verify_tree_greedy(&bsam, &argmax);
        assert!(acc_s.len() >= 3 && emit_s[0] == 20 && emit_s[1] == 91);

        // Grafted SAM token preserves non-zero reach in compute_ddtree_reach!
        let (grafted, ng) = graft_sam_into_ddtree(&branch, &[777], 1, 0.30);
        assert_eq!(ng, 1);
        let gr = compute_ddtree_reach(&grafted);
        let idx_777 = grafted.node_tok.iter().position(|&t| t == 777).unwrap();
        assert!(gr[idx_777] >= 0.45, "grafted SAM node lost reach: {}", gr[idx_777]);
    }
}
