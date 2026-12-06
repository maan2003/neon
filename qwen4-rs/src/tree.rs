//! Pure-Rust DDTree (`v6`) lossless tree drafting, Heavy-Light DFS packing,
//! stochastic tree verification, and ancestor-path PLE n-gram hashing.
//!
//! Designed for zero-dependency, allocation-light execution on `T <= 14` trees
//! (with dedicated `u32`/`u64` packed metadata for `T = 8` RDNA3 kernels).

#![allow(dead_code)]

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Maximum tree nodes supported by 4-bit parent/depth/gdn-op packing (`T <= 14` guarantees
/// Heavy-Light DFS stack depth <= 2 by the Horton-Strahler theorem since `1 + 7 + 7 = 15`).
pub const MAX_TREE_NODES: usize = 14;

/// Packed Heavy-Light DFS representation of a rooted speculation tree (`parents[0] = -1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeTopology {
    pub num_nodes: usize,
    /// Mapping from new HL-DFS index -> original input index.
    pub perm_new_to_old: Vec<usize>,
    /// Mapping from original input index -> new HL-DFS index.
    pub perm_old_to_new: Vec<usize>,
    /// Parent index in HL-DFS numbering (`hl_parents[0] == -1`, `0 <= hl_parents[t] < t`).
    pub hl_parents: Vec<i32>,
    /// Depth of each node in HL-DFS numbering (`depths[0] == 0`).
    pub depths: Vec<u8>,
    /// Children of each node in HL-DFS execution order (ascending subtree size: light first, heavy last).
    pub children: Vec<Vec<usize>>,
    /// Children of each node in exact original without-replacement draw order (mapped to HL-DFS indices).
    /// MUST be passed to `verify_tree_stochastic_sparse` so sibling `j` matches its exact proposal `q_j`!
    pub verify_children: Vec<Vec<usize>>,
    /// Peak simultaneous saved GDN fork-stack slots needed during single-pass DFS (`<= 1` for `T <= 6`, `<= 2` for `T <= 14`).
    pub max_stack_depth: usize,
    /// 4 bits/node for `t in 0..8` (`0xF` for root `-1`).
    pub parent_pack: u32,
    /// 4 bits/node for `t in 0..14` (`0xF` for root `-1`).
    pub parent_pack_u64: u64,
    /// 4 bits/node depth for `t in 0..8`.
    pub depth_pack: u32,
    /// 4 bits/node depth for `t in 0..14`.
    pub depth_pack_u64: u64,
    /// 8 bits/node ancestor mask for `T <= 8`: bit `j` of byte `t` is `1` iff `j == t` or `j` is an ancestor of `t`.
    pub tree_mask_u64: u64,
    /// General 16-bit ancestor mask per node for `T <= 14`.
    pub tree_mask_rows: Vec<u16>,
    /// Per-node 4-bit GDN fork-stack instruction for `t in 0..14` (canonical `hcq_lab/rdna3_tree_kernels.py` ABI):
    /// - bits `[1:0]` = `rslot` (`3` = none / continue from current `S_cur`; `0..=2` = load `stack[rslot]`)
    /// - bits `[3:2]` = `pslot` (`3` = none / no push; `0..=2` = store `stack[pslot] = S_cur` after step `t`)
    pub gdn_ops_u64: u64,
}

/// Packed commit metadata for collapsing an accepted root-to-`win_leaf` path into linear KV/GDN/PLE state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitMeta {
    /// Strictly ascending node indices from root `0` to `win_leaf` (inclusive), length `win_len`.
    pub win_path: Vec<usize>,
    pub win_len: usize,
    /// 4 bits × `win_len` (for `win_len <= 8`).
    pub win_path_pack: u32,
    /// 4 bits × `win_len` (for `win_len <= 14`).
    pub win_path_pack_u64: u64,
    /// 3 × 5-bit indices into `saved_conv_win[0 .. 3 + T]` (`hist = 3`).
    pub gdn_conv_idx_u32: u32,
    /// 9 × 5-bit indices into `saved_ple_win[0 .. 9 + T]` (`hist = 9`).
    pub ple_conv_idx_u64: u64,
}

/// Reorder any rooted tree (`parents[0] = -1`, `0 <= parents[v] < v`, `1 <= T <= 14`) into
/// Heavy-Light DFS pre-order (lightest children first, heaviest child last) and pack all
/// GPU attention, GDN fork-stack, and topology metadata.
pub fn pack_tree_meta_hl_dfs(parents: &[i32]) -> Result<TreeTopology, String> {
    let t = parents.len();
    if t == 0 || t > MAX_TREE_NODES {
        return Err(format!(
            "tree size {} out of supported range 1..={}",
            t, MAX_TREE_NODES
        ));
    }
    if parents[0] != -1 {
        return Err(format!("root parents[0] must be -1, got {}", parents[0]));
    }
    let mut orig_children: Vec<Vec<usize>> = vec![Vec::new(); t];
    for v in 1..t {
        let p = parents[v];
        if p < 0 || (p as usize) >= v {
            return Err(format!(
                "invalid parent parents[{}] = {} (expected 0..{})",
                v, p, v
            ));
        }
        orig_children[p as usize].push(v);
    }

    // Bottom-up subtree sizes
    let mut sub_size = vec![1usize; t];
    for v in (1..t).rev() {
        sub_size[parents[v] as usize] += sub_size[v];
    }

    // Preserve exact original sibling draw order BEFORE sorting for Heavy-Light DFS!
    let orig_draw_children = orig_children.clone();

    // Sort children ascending by subtree size (light children first, heavy child last)
    for ch in &mut orig_children {
        ch.sort_by_key(|&c| (sub_size[c], c));
    }

    // Iterative DFS pre-order to build perm_new_to_old
    let mut perm_new_to_old = Vec::with_capacity(t);
    let mut dfs_stack = Vec::with_capacity(t);
    dfs_stack.push(0usize);
    while let Some(u) = dfs_stack.pop() {
        perm_new_to_old.push(u);
        for &c in orig_children[u].iter().rev() {
            dfs_stack.push(c);
        }
    }
    debug_assert_eq!(perm_new_to_old.len(), t);

    let mut perm_old_to_new = vec![0usize; t];
    for (new_i, &old_i) in perm_new_to_old.iter().enumerate() {
        perm_old_to_new[old_i] = new_i;
    }

    let mut hl_parents = vec![-1i32; t];
    let mut depths = vec![0u8; t];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); t];
    let mut verify_children: Vec<Vec<usize>> = vec![Vec::new(); t];
    for new_i in 1..t {
        let old_p = parents[perm_new_to_old[new_i]] as usize;
        let new_p = perm_old_to_new[old_p];
        debug_assert!(new_p < new_i);
        hl_parents[new_i] = new_p as i32;
        depths[new_i] = depths[new_p] + 1;
        children[new_p].push(new_i);
    }
    for new_u in 0..t {
        let old_u = perm_new_to_old[new_u];
        verify_children[new_u] = orig_draw_children[old_u]
            .iter()
            .map(|&old_c| perm_old_to_new[old_c])
            .collect();
    }

    // Pack parent_pack, depth_pack, tree_mask_u64, tree_mask_rows
    let mut parent_pack_u64 = 0u64;
    let mut depth_pack_u64 = 0u64;
    let mut tree_mask_u64 = 0u64;
    let mut tree_mask_rows = vec![0u16; t];
    for i in 0..t {
        let p_nib = if hl_parents[i] < 0 {
            0xFu64
        } else {
            (hl_parents[i] as u64) & 0xFu64
        };
        parent_pack_u64 |= p_nib << (4 * i);
        depth_pack_u64 |= ((depths[i] as u64) & 0xFu64) << (4 * i);

        let mask_row = if hl_parents[i] < 0 {
            1u16 << i
        } else {
            tree_mask_rows[hl_parents[i] as usize] | (1u16 << i)
        };
        tree_mask_rows[i] = mask_row;
        if i < 8 {
            tree_mask_u64 |= ((mask_row & 0xFF) as u64) << (8 * i);
        }
    }

    // Build exact Heavy-Light DFS GDN fork-stack schedule (`gdn_ops_u64`):
    // - Whenever node `u` has >= 2 children, push `S(u)` into the lowest free register slot `slot_idx`.
    // - Its 1st child immediately follows (`u + 1`) so it continues directly from `S_cur` (`restore = 0`).
    // - Each subsequent child `c` restores `stack[slot_idx]` (`restore = slot_idx + 1`), and the LAST
    //   child of `u` frees `slot_idx` so it can be immediately reused by `c`'s own subtree!
    let (gdn_ops_u64, max_stack_depth) = build_gdn_ops_u64(&hl_parents, &children)?;

    Ok(TreeTopology {
        num_nodes: t,
        perm_new_to_old,
        perm_old_to_new,
        hl_parents,
        depths,
        children,
        verify_children,
        max_stack_depth,
        parent_pack: (parent_pack_u64 & 0xFFFF_FFFF) as u32,
        parent_pack_u64,
        depth_pack: (depth_pack_u64 & 0xFFFF_FFFF) as u32,
        depth_pack_u64,
        tree_mask_u64,
        tree_mask_rows,
        gdn_ops_u64,
    })
}

/// Pack winning-path commit metadata (`win_path`, `win_path_pack`, `gdn_conv_idx_u32` for `hist=3`,
/// `ple_conv_idx_u64` for `hist=9`) given HL-DFS `hl_parents` and the accepted winning node `win_leaf`.
pub fn pack_commit_meta(hl_parents: &[i32], win_leaf: usize) -> Result<CommitMeta, String> {
    let t = hl_parents.len();
    if t == 0 || t > MAX_TREE_NODES {
        return Err(format!("invalid tree size {}", t));
    }
    if win_leaf >= t {
        return Err(format!("win_leaf {} out of range 0..{}", win_leaf, t));
    }
    let mut rev_path = Vec::with_capacity(t);
    let mut cur = win_leaf as i32;
    let mut guard = 0usize;
    while cur >= 0 {
        if guard >= t {
            return Err("cycle detected in hl_parents".to_string());
        }
        let u = cur as usize;
        rev_path.push(u);
        cur = hl_parents[u];
        guard += 1;
    }
    rev_path.reverse();
    if rev_path.first().copied() != Some(0) {
        return Err("win_leaf path does not reach root 0".to_string());
    }
    let win_len = rev_path.len();

    let mut win_path_pack_u64 = 0u64;
    for (i, &node) in rev_path.iter().enumerate() {
        win_path_pack_u64 |= ((node as u64) & 0xFu64) << (4 * i);
    }

    // Build last-H window index selector into `[0..H, H + win_path[0], ..., H + win_path[L-1]]`
    let pack_conv_window = |hist: usize| -> u64 {
        let mut seq = Vec::with_capacity(hist + win_len);
        for h in 0..hist {
            seq.push(h);
        }
        for &node in &rev_path {
            seq.push(hist + node);
        }
        let start = seq.len() - hist;
        let mut packed = 0u64;
        for (i, &idx) in seq[start..].iter().enumerate() {
            debug_assert!(idx < 32);
            packed |= ((idx as u64) & 0x1Fu64) << (5 * i);
        }
        packed
    };

    let gdn_conv_idx_u32 = pack_conv_window(3) as u32;
    let ple_conv_idx_u64 = pack_conv_window(9);

    Ok(CommitMeta {
        win_path: rev_path,
        win_len,
        win_path_pack: (win_path_pack_u64 & 0xFFFF_FFFF) as u32,
        win_path_pack_u64,
        gdn_conv_idx_u32,
        ple_conv_idx_u64,
    })
}

/// Canonical `hcq_lab/rdna3_tree_kernels.py` GDN fork-stack encoder (`(pslot << 2) | rslot`,
/// where `0..=2` is physical fork slot index and `3` means NONE).
fn build_gdn_ops_u64(hl_parents: &[i32], children: &[Vec<usize>]) -> Result<(u64, usize), String> {
    let t = hl_parents.len();
    let max_slots = if t <= 14 { 2usize } else { 3usize };
    let mut stack_owner: Vec<Option<usize>> = vec![None; max_slots];
    let mut gdn_ops_u64 = 0u64;
    let mut max_stack_depth = 0usize;

    for i in 0..t {
        let p = hl_parents[i];
        let mut rslot = 3u64;
        if i > 0 && p != (i as i32) - 1 {
            let pu = p as usize;
            let found = stack_owner
                .iter()
                .position(|&x| x == Some(pu))
                .ok_or_else(|| format!("parent {} of node {} missing from GDN stack {:?}", pu, i, stack_owner))?;
            rslot = found as u64;
            if children[pu].last().copied() == Some(i) {
                stack_owner[found] = None;
            }
        }

        let mut pslot = 3u64;
        if children[i].len() >= 2 {
            let free_sl = stack_owner
                .iter()
                .position(|x| x.is_none())
                .ok_or_else(|| format!("GDN stack overflow at node {} (T={}, stack={:?})", i, t, stack_owner))?;
            stack_owner[free_sl] = Some(i);
            pslot = free_sl as u64;
            let used = stack_owner.iter().filter(|x| x.is_some()).count();
            if used > max_stack_depth {
                max_stack_depth = used;
            }
        }

        let nib = ((pslot & 3) << 2) | (rslot & 3);
        gdn_ops_u64 |= nib << (4 * i);
    }

    Ok((gdn_ops_u64, max_stack_depth))
}

/// Encode `TreeTopology` into the canonical 64-byte (`[u32; 16]`) `io_tree_meta` slot layout
/// matching `hcq_lab/rdna3_tree_kernels.py::encode_tree_meta_u32` bit-for-bit.
pub fn encode_tree_meta_u32(topo: &TreeTopology, flags: u32) -> [u32; 16] {
    [
        topo.parent_pack,
        topo.depth_pack,
        (topo.tree_mask_u64 & 0xFFFF_FFFF) as u32,
        ((topo.tree_mask_u64 >> 32) & 0xFFFF_FFFF) as u32,
        (topo.gdn_ops_u64 & 0xFFFF_FFFF) as u32,
        ((topo.gdn_ops_u64 >> 32) & 0xFFFF_FFFF) as u32,
        topo.num_nodes as u32,
        flags,
        0, 0, 0, 0, 0, 0, 0, 0,
    ]
}

/// Encode `CommitMeta` into the canonical 64-byte (`[u32; 16]`) `io_commit_meta` slot layout
/// matching `hcq_lab/rdna3_tree_kernels.py::encode_commit_meta_u32` bit-for-bit.
/// `flags` bit 0 (`can_skip_gdn_state`) is set iff `win_leaf == t_tree - 1 && win_len == t_tree`.
pub fn encode_commit_meta_u32(cm: &CommitMeta, t_tree: usize, flags: Option<u32>) -> [u32; 16] {
    let win_leaf = cm.win_path.last().copied().unwrap_or(0);
    let can_skip = t_tree > 0 && win_leaf == t_tree - 1 && cm.win_len == t_tree;
    let fl = flags.unwrap_or(if can_skip { 1 } else { 0 });
    [
        cm.win_len as u32,
        cm.win_path_pack,
        cm.gdn_conv_idx_u32,
        (cm.ple_conv_idx_u64 & 0xFFFF_FFFF) as u32,
        ((cm.ple_conv_idx_u64 >> 32) & 0xFFFF_FFFF) as u32,
        fl,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]
}

/// Pack `io_tree_meta` directly from a tree that is ALREADY in Heavy-Light DFS pre-order
/// (e.g. `parent_idx` from `io_df_tree_packed`) WITHOUT permuting node indices!
pub fn pack_hl_dfs_tree_meta_in_place(hl_parents: &[i32]) -> Result<TreeTopology, String> {
    let t = hl_parents.len();
    if t == 0 || t > MAX_TREE_NODES {
        return Err(format!("tree size {} out of range 1..={}", t, MAX_TREE_NODES));
    }
    if hl_parents[0] != -1 {
        return Err(format!("root hl_parents[0] must be -1, got {}", hl_parents[0]));
    }
    let mut depths = vec![0u8; t];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); t];
    let mut parent_pack_u64 = 0u64;
    let mut depth_pack_u64 = 0u64;
    let mut tree_mask_u64 = 0u64;
    let mut tree_mask_rows = vec![0u16; t];
    for i in 0..t {
        if i > 0 {
            let p = hl_parents[i];
            if p < 0 || (p as usize) >= i {
                return Err(format!("non-topological hl_parents[{}] = {}", i, p));
            }
            let pu = p as usize;
            depths[i] = depths[pu] + 1;
            children[pu].push(i);
            tree_mask_rows[i] = tree_mask_rows[pu] | (1u16 << i);
        } else {
            tree_mask_rows[0] = 1u16;
        }
        let p_nib = if hl_parents[i] < 0 { 0xFu64 } else { (hl_parents[i] as u64) & 0xFu64 };
        parent_pack_u64 |= p_nib << (4 * i);
        depth_pack_u64 |= ((depths[i] as u64) & 0xFu64) << (4 * i);
        if i < 8 {
            tree_mask_u64 |= ((tree_mask_rows[i] & 0xFF) as u64) << (8 * i);
        }
    }
    let (gdn_ops_u64, max_stack_depth) = build_gdn_ops_u64(hl_parents, &children)?;
    let ident: Vec<usize> = (0..t).collect();
    Ok(TreeTopology {
        num_nodes: t,
        perm_new_to_old: ident.clone(),
        perm_old_to_new: ident,
        hl_parents: hl_parents.to_vec(),
        depths,
        verify_children: children.clone(),
        children,
        max_stack_depth,
        parent_pack: (parent_pack_u64 & 0xFFFF_FFFF) as u32,
        parent_pack_u64,
        depth_pack: (depth_pack_u64 & 0xFFFF_FFFF) as u32,
        depth_pack_u64,
        tree_mask_u64,
        tree_mask_rows,
        gdn_ops_u64,
    })
}

/// Exact number of `i32` elements in `io_df_tree_packed` (`5*T + K*top_k + T*top_k`; `280` for `T=8, K=7, top_k=16`).
pub fn ddtree_packed_i32_len(t_tree: usize, k: usize, top_k: usize) -> usize {
    5 * t_tree + k * top_k + t_tree * top_k
}

/// Unpacked GPU DDTree from `io_df_tree_packed` (already in Heavy-Light DFS pre-order).
#[derive(Debug, Clone)]
pub struct UnpackedDdTree {
    pub t_tree: usize,
    pub k: usize,
    pub top_k: usize,
    pub node_tok: Vec<i32>,
    pub parent_idx: Vec<i32>,
    pub depth: Vec<i32>,
    pub child_rank: Vec<i32>,
    pub ancestor_mask: Vec<i32>,
    pub cand_ids: Vec<Vec<i32>>,
    pub q_node: Vec<Vec<f32>>,
}

impl UnpackedDdTree {
    /// Children of each node sorted by ascending `child_rank` (exact without-replacement draw order!).
    pub fn children_in_draw_order(&self) -> Vec<Vec<usize>> {
        let mut ch: Vec<Vec<usize>> = vec![Vec::new(); self.t_tree];
        for v in 1..self.t_tree {
            let p = self.parent_idx[v];
            if p >= 0 && (p as usize) < self.t_tree {
                ch[p as usize].push(v);
            }
        }
        for u in 0..self.t_tree {
            ch[u].sort_by_key(|&v| (self.child_rank[v], v));
        }
        ch
    }

    /// Per-node sparse proposal distributions `(token_id, prob)` pairing `cand_ids[depth[u]]` with `q_node[u]`.
    pub fn q_dists_per_node(&self) -> Vec<Vec<(u32, f32)>> {
        let mut out = Vec::with_capacity(self.t_tree);
        for u in 0..self.t_tree {
            let dep = self.depth[u];
            if dep >= 0 && (dep as usize) < self.k {
                let cands = &self.cand_ids[dep as usize];
                let qs = &self.q_node[u];
                let mut dist = Vec::with_capacity(self.top_k);
                for (&cid, &qv) in cands.iter().zip(qs.iter()) {
                    if qv > 0.0 && cid >= 0 {
                        dist.push((cid as u32, qv));
                    }
                }
                out.push(dist);
            } else {
                out.push(Vec::new());
            }
        }
        out
    }

    /// Encode canonical 64-byte (`[u32; 16]`) `io_tree_meta` directly from this HL-DFS tree.
    pub fn to_io_tree_meta(&self) -> Result<[u32; 16], String> {
        let topo = pack_hl_dfs_tree_meta_in_place(&self.parent_idx)?;
        Ok(encode_tree_meta_u32(&topo, 0))
    }

    /// Replay the deterministic `rdna3_df_treesel` best-first PQ to recover the chronological
    /// node insertion order `orig_order[0..T]` (HL-DFS node indices).
    ///
    /// Because `(u, r + 1)` is only eligible after `(u, r)` is inserted and `(v, 0)` only after `v`,
    /// EVERY prefix `orig_order[..t_keep]` is guaranteed to be a connected rooted subtree whose
    /// retained children at every node `u` form an exact contiguous draw-order prefix `0..m'_u`.
    pub fn replay_insertion_order(&self) -> Vec<usize> {
        let t = self.t_tree;
        if t <= 1 {
            return (0..t).collect();
        }
        let (ab, aspan, ddisc, rhos): (f32, f32, f32, [f32; 6]) = if t <= 4 {
            (0.36, 0.60, 0.04, [1.0, 0.45, 0.28, 0.20, 0.15, 0.12])
        } else {
            (0.58, 0.38, 0.02, [1.0, 0.40, 0.25, 0.18, 0.14, 0.11])
        };

        let mut child_map: std::collections::HashMap<(usize, i32), usize> =
            std::collections::HashMap::with_capacity(t);
        for h in 1..t {
            let p = self.parent_idx[h];
            if p >= 0 && (p as usize) < t {
                child_map.insert((p as usize, self.child_rank[h]), h);
            }
        }

        let mut orig_order = Vec::with_capacity(t);
        orig_order.push(0usize);
        let mut inserted = vec![false; t];
        inserted[0] = true;

        let mut reach = vec![0.0f32; t];
        let mut rem_rej = vec![1.0f32; t];
        let mut alpha0 = vec![0.0f32; t];
        let mut excl = vec![0u32; t];
        reach[0] = 1.0;

        let pmax0 = self.q_node[0]
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        let a0 = (ab + aspan * pmax0).clamp(0.15, 0.96);
        alpha0[0] = a0;

        // PQ entries: (u_hl, orig_u_step, rank, prio, acc)
        let mut pq: Vec<(usize, usize, i32, f32, f32)> = Vec::with_capacity(2 * t + 4);
        pq.push((0, 0, 0, a0, a0));

        for step in 1..t {
            let mut best_idx: Option<usize> = None;
            for (i, &(u_hl, orig_u, rk, prio, _)) in pq.iter().enumerate() {
                if !child_map.contains_key(&(u_hl, rk)) {
                    continue;
                }
                match best_idx {
                    None => best_idx = Some(i),
                    Some(bi) => {
                        let (_, b_ou, b_rk, b_p, _) = pq[bi];
                        if prio > b_p || (prio == b_p && (orig_u < b_ou || (orig_u == b_ou && rk < b_rk))) {
                            best_idx = Some(i);
                        }
                    }
                }
            }

            let (u_hl, orig_u, rk, acc, h) = if let Some(bi) = best_idx {
                let (u_hl, orig_u, rk, _prio, acc) = pq.swap_remove(bi);
                let h = child_map[&(u_hl, rk)];
                (u_hl, orig_u, rk, acc, h)
            } else {
                let mut fb: Option<usize> = None;
                for cand in 1..t {
                    if inserted[cand] {
                        continue;
                    }
                    let p = self.parent_idx[cand];
                    if p >= 0 && inserted[p as usize] {
                        let rk = self.child_rank[cand];
                        let prev_ok = rk <= 0
                            || child_map
                                .get(&(p as usize, rk - 1))
                                .map(|&prev_h| inserted[prev_h])
                                .unwrap_or(true);
                        if prev_ok {
                            fb = Some(cand);
                            break;
                        }
                    }
                }
                let Some(h) = fb else { break };
                let u_hl = self.parent_idx[h] as usize;
                let rk = self.child_rank[h];
                (u_hl, 0, rk, alpha0[u_hl].max(0.15), h)
            };

            orig_order.push(h);
            inserted[h] = true;
            reach[h] = reach[u_hl] * rem_rej[u_hl] * acc;
            rem_rej[u_hl] = (rem_rej[u_hl] * (1.0 - acc)).max(0.0);

            let dep_u = self.depth[u_hl].max(0) as usize;
            let tok_h = self.node_tok[h];
            if dep_u < self.cand_ids.len() {
                if let Some(c_idx) = self.cand_ids[dep_u].iter().position(|&cid| cid == tok_h) {
                    if c_idx < 32 {
                        excl[u_hl] |= 1u32 << c_idx;
                    }
                }
            }

            let nr = rk + 1;
            if nr < 4 {
                let mut z_next = 0.0f32;
                let mut n_avail = 0usize;
                for (c, &qv) in self.q_node[u_hl].iter().enumerate() {
                    if c < 32 && ((excl[u_hl] >> c) & 1) == 0 {
                        z_next += qv;
                        n_avail += 1;
                    }
                }
                if n_avail > 0 {
                    let rho = rhos[(nr as usize).min(rhos.len() - 1)];
                    let z_scale = (4.0 * z_next).min(1.0);
                    let a_sib = alpha0[u_hl] * rho * z_scale;
                    let prio_sib = if z_next > 1e-12 {
                        reach[u_hl] * rem_rej[u_hl] * a_sib
                    } else {
                        1e-30 / ((orig_u * 16 + nr as usize).max(1) as f32)
                    };
                    pq.push((u_hl, orig_u, nr, prio_sib, if z_next > 1e-12 { a_sib } else { 0.0 }));
                }
            }

            let dep_h = self.depth[h].max(0) as usize;
            if dep_h < self.k {
                let pmax_h = self.q_node[h].iter().copied().fold(0.0f32, f32::max);
                if pmax_h > 0.0 {
                    let av = ((ab + aspan * pmax_h) * (1.0 - ddisc * (dep_h as f32))).clamp(0.15, 0.96);
                    alpha0[h] = av;
                    pq.push((h, step, 0, reach[h] * av, av));
                }
            }
        }

        orig_order
    }

    /// Strictly `F_{t_keep - 1}`-measurable frontier expected-gain score in `[0.0, 1.0]`
    /// computed ONLY from nodes in `S = orig_order[..t_keep]` (NEVER inspecting any node outside `S`!).
    pub fn prefix_frontier_confidence(&self, orig_order: &[usize], t_keep: usize) -> f64 {
        let lim = t_keep.min(orig_order.len()).min(self.t_tree);
        if lim == 0 {
            return 0.0;
        }
        let mut in_s = vec![false; self.t_tree];
        let mut ch_s: Vec<Vec<usize>> = vec![Vec::new(); self.t_tree];
        let mut q_path = vec![0.0f64; self.t_tree];

        for &h in &orig_order[..lim] {
            in_s[h] = true;
        }
        q_path[0] = 1.0;

        for &h in &orig_order[1..lim] {
            let p = self.parent_idx[h];
            if p < 0 || (p as usize) >= self.t_tree || !in_s[p as usize] {
                continue;
            }
            let pu = p as usize;
            ch_s[pu].push(h);
            let dep_p = self.depth[pu].max(0) as usize;
            let tok_h = self.node_tok[h];
            let mut q_edge = 0.0f64;
            if dep_p < self.cand_ids.len() {
                for (&cid, &qv) in self.cand_ids[dep_p].iter().zip(self.q_node[pu].iter()) {
                    if cid == tok_h {
                        q_edge = (qv as f64).max(0.0);
                        break;
                    }
                }
            }
            q_path[h] = q_path[pu] * q_edge;
        }

        let mut score = 0.0f64;
        for &u in &orig_order[..lim] {
            let dep_u = self.depth[u].max(0) as usize;
            if dep_u >= self.k || dep_u >= self.cand_ids.len() {
                continue;
            }
            if ch_s[u].is_empty() {
                let max_q = self.q_node[u]
                    .iter()
                    .copied()
                    .fold(0.0f32, f32::max) as f64;
                score += if max_q > 0.0 {
                    q_path[u] * max_q
                } else {
                    q_path[u]
                };
            } else if ch_s[u].len() < 4 {
                let mut best_unpicked = 0.0f64;
                for (&cid, &qv) in self.cand_ids[dep_u].iter().zip(self.q_node[u].iter()) {
                    if qv <= 0.0 || cid < 0 {
                        continue;
                    }
                    if !ch_s[u].iter().any(|&ch| self.node_tok[ch] == cid) {
                        let qf = qv as f64;
                        if qf > best_unpicked {
                            best_unpicked = qf;
                        }
                    }
                }
                score += 0.40 * q_path[u] * best_unpicked;
            }
        }
        score.clamp(0.0, 1.0)
    }

    /// Extract the connected prefix subtree `orig_order[..t_keep]` and repack it into fresh
    /// Heavy-Light DFS pre-order (`max_stack_depth <= 1` for `T=4, 6`), preserving exact draw order
    /// (`child_rank`) and exact conditional `q_node` rows for 100.000% lossless verification!
    pub fn prune_to_prefix(&self, orig_order: &[usize], t_keep: usize) -> Result<UnpackedDdTree, String> {
        if t_keep < 2 || t_keep > self.t_tree || t_keep > orig_order.len() {
            return Err(format!(
                "invalid prune target t_keep={} (tree size={}, orig_order={})",
                t_keep,
                self.t_tree,
                orig_order.len()
            ));
        }
        if t_keep == self.t_tree {
            return Ok(self.clone());
        }
        let keep = &orig_order[..t_keep];
        if keep[0] != 0 {
            return Err(format!("orig_order[0] must be root 0, got {}", keep[0]));
        }

        let mut old_to_tmp = vec![usize::MAX; self.t_tree];
        for (tmp_i, &old_h) in keep.iter().enumerate() {
            old_to_tmp[old_h] = tmp_i;
        }
        let mut tmp_parents = vec![-1i32; t_keep];
        for tmp_i in 1..t_keep {
            let old_p = self.parent_idx[keep[tmp_i]];
            if old_p < 0 || (old_p as usize) >= self.t_tree {
                return Err(format!("invalid parent {} during prune", old_p));
            }
            let tmp_p = old_to_tmp[old_p as usize];
            if tmp_p >= tmp_i {
                return Err(format!(
                    "non-topological orig_order prefix at {} (parent {} not earlier)",
                    tmp_i, tmp_p
                ));
            }
            tmp_parents[tmp_i] = tmp_p as i32;
        }

        let topo = pack_tree_meta_hl_dfs(&tmp_parents)?;
        let new_k = (t_keep - 1).min(self.k);
        let mut node_tok = Vec::with_capacity(t_keep);
        let mut depth = Vec::with_capacity(t_keep);
        let mut child_rank = Vec::with_capacity(t_keep);
        let mut ancestor_mask = Vec::with_capacity(t_keep);
        let mut q_node = Vec::with_capacity(t_keep);

        for new_i in 0..t_keep {
            let tmp_i = topo.perm_new_to_old[new_i];
            let old_h = keep[tmp_i];
            node_tok.push(self.node_tok[old_h]);
            depth.push(topo.depths[new_i] as i32);
            child_rank.push(self.child_rank[old_h]);
            ancestor_mask.push(topo.tree_mask_rows[new_i] as i32);
            q_node.push(self.q_node[old_h].clone());
        }

        Ok(UnpackedDdTree {
            t_tree: t_keep,
            k: new_k,
            top_k: self.top_k,
            node_tok,
            parent_idx: topo.hl_parents,
            depth,
            child_rank,
            ancestor_mask,
            cand_ids: self.cand_ids[..new_k].to_vec(),
            q_node,
        })
    }

    /// 100.000% mathematically lossless in-round confidence-gated tree pruning (`T=8 -> T=6 -> T=4`
    /// or `T=6 -> T=4`): walks sorted `candidate_ts` (`<= self.t_tree`) ascending and upgrades
    /// `t_cur -> t_next` iff `prefix_frontier_confidence(orig_order, t_cur) >= thresholds[step]`.
    pub fn select_confidence_gated_tree(
        &self,
        candidate_ts: &[usize],
        thresholds: &[f64],
    ) -> Result<(usize, UnpackedDdTree, f64), String> {
        let mut valid: Vec<usize> = candidate_ts
            .iter()
            .copied()
            .filter(|&t| t >= 2 && t <= self.t_tree)
            .collect();
        valid.sort_unstable();
        valid.dedup();
        if valid.len() <= 1 {
            let t_out = valid.first().copied().unwrap_or(self.t_tree);
            if t_out == self.t_tree {
                return Ok((self.t_tree, self.clone(), 1.0));
            }
            let orig = self.replay_insertion_order();
            let conf = self.prefix_frontier_confidence(&orig, t_out);
            return Ok((t_out, self.prune_to_prefix(&orig, t_out)?, conf));
        }

        let orig = self.replay_insertion_order();
        let mut t_sel = valid[0];
        let conf_0 = self.prefix_frontier_confidence(&orig, t_sel);
        let mut cur_conf = conf_0;

        for (step_idx, &t_next) in valid[1..].iter().enumerate() {
            let thresh = thresholds
                .get(step_idx)
                .copied()
                .or_else(|| thresholds.last().copied())
                .unwrap_or(0.35);
            if cur_conf >= thresh {
                t_sel = t_next;
                if step_idx + 2 < valid.len() {
                    cur_conf = self.prefix_frontier_confidence(&orig, t_sel);
                }
            } else {
                break;
            }
        }

        let tree_out = if t_sel == self.t_tree {
            self.clone()
        } else {
            self.prune_to_prefix(&orig, t_sel)?
        };
        Ok((t_sel, tree_out, conf_0))
    }
}

/// Unpack flat `[5*T + K*top_k + T*top_k] i32` buffer `io_df_tree_packed` produced by `draft_tree_t8`.
pub fn unpack_ddtree_packed(
    packed_i32: &[i32],
    t_tree: usize,
    k: usize,
    top_k: usize,
) -> Result<UnpackedDdTree, String> {
    let expected = ddtree_packed_i32_len(t_tree, k, top_k);
    if packed_i32.len() < expected {
        return Err(format!(
            "io_df_tree_packed too short: got {} i32, expected {}",
            packed_i32.len(),
            expected
        ));
    }
    let mut o = 0usize;
    let node_tok = packed_i32[o..o + t_tree].to_vec(); o += t_tree;
    let parent_idx = packed_i32[o..o + t_tree].to_vec(); o += t_tree;
    let depth = packed_i32[o..o + t_tree].to_vec(); o += t_tree;
    let child_rank = packed_i32[o..o + t_tree].to_vec(); o += t_tree;
    let ancestor_mask = packed_i32[o..o + t_tree].to_vec(); o += t_tree;
    let mut cand_ids = Vec::with_capacity(k);
    for d in 0..k {
        cand_ids.push(packed_i32[o + d * top_k..o + (d + 1) * top_k].to_vec());
    }
    o += k * top_k;
    let mut q_node = Vec::with_capacity(t_tree);
    for u in 0..t_tree {
        let mut row = Vec::with_capacity(top_k);
        for j in 0..top_k {
            row.push(f32::from_bits(packed_i32[o + u * top_k + j] as u32));
        }
        q_node.push(row);
    }
    Ok(UnpackedDdTree {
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
    })
}

/// Active decode mode for adaptive `--tree-verify` staircase (`3`, `6`, `8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeMode {
    Linear(usize),
    Tree(usize),
}

/// Parse `--tree-verify <spec>` with optional per-transition confidence thresholds:
/// - `"4,6,8"` -> `(vec![4, 6, 8], None)`
/// - `"4,6,8@0.35,0.45"` -> `(vec![4, 6, 8], Some(vec![0.35, 0.45]))`
/// - `"3,6,8@0.35,0.45"` -> `(vec![3, 6, 8], Some(vec![0.35, 0.45]))`
pub fn parse_tree_verify_spec(spec: &str) -> Result<(Vec<usize>, Option<Vec<f64>>), String> {
    let (m_part, t_part) = match spec.split_once('@') {
        Some((mp, tp)) => (mp, Some(tp)),
        None => (spec, None),
    };
    let mut modes: Vec<usize> = m_part
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>().map_err(|e| format!("invalid --tree-verify mode '{}': {}", s, e)))
        .collect::<Result<Vec<_>, _>>()?;
    modes.retain(|&m| m > 0);
    modes.sort_unstable();
    modes.dedup();
    if modes.is_empty() {
        return Err(format!("empty --tree-verify mode list '{}'", spec));
    }
    let thresholds = match t_part {
        Some(tp) => {
            let ts: Vec<f64> = tp
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    let v = s
                        .trim()
                        .parse::<f64>()
                        .map_err(|e| format!("invalid --tree-verify threshold '{}': {}", s, e))?;
                    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                        return Err(format!("--tree-verify threshold {} out of [0.0, 1.0]", v));
                    }
                    Ok(v)
                })
                .collect::<Result<Vec<_>, _>>()?;
            if ts.is_empty() {
                return Err(format!("empty threshold list in --tree-verify '{}'", spec));
            }
            Some(ts)
        }
        None => None,
    };
    Ok((modes, thresholds))
}

/// Parse `--tree-verify <spec>` modes list, e.g. `"8"`, `"6"`, `"6,8"`, `"3,8"`, `"3,6,8"`, `"4,6,8"`.
pub fn parse_tree_verify_modes(spec: &str) -> Result<Vec<usize>, String> {
    Ok(parse_tree_verify_spec(spec)?.0)
}

/// 100.000% mathematically lossless pre-draft mode selector for confidence-gated `--tree-verify`.
///
/// - When `has_thresholds == false` (no `@t0,t1` or `--dynamic-k-thresh`): delegates directly to
///   `choose_next_tree_mode` (100% backward-compatible!).
/// - When `has_thresholds == true` (in-round lossless pruning active!):
///   - `streak == 0`: ALWAYS drafts the LARGEST available tier (`*avail.last()`, e.g. `Tree(8)`),
///     letting `select_confidence_gated_tree` prune `T=8 -> T=6 -> T=4` inside the same round!
///   - `streak > 0` (e.g. `--dynamic-k-streak 1`): fast staged pre-draft staircase mirroring
///     `choose_next_draft_k` (`0 -> avail[0]`, `streak .. t_hi -> avail[1]`, `>= t_hi -> last`,
///     where `t_hi = (streak + 2).max(3)` so a 3/3 full accept on `T=4` immediately unlocks `T=8`!).
pub fn choose_next_tree_draft_mode<F>(
    modes: &[DecodeMode],
    streak: usize,
    prev_n_acc: usize,
    has_thresholds: bool,
    fallback_k: usize,
    mut can_use_tree: F,
) -> DecodeMode
where
    F: FnMut(usize) -> bool,
{
    if !has_thresholds {
        return choose_next_tree_mode(modes, streak, prev_n_acc, fallback_k, can_use_tree);
    }
    let avail: Vec<DecodeMode> = modes
        .iter()
        .copied()
        .filter(|&m| match m {
            DecodeMode::Linear(_) => true,
            DecodeMode::Tree(t) => can_use_tree(t),
        })
        .collect();
    if avail.is_empty() {
        return DecodeMode::Linear(fallback_k);
    }
    if avail.len() == 1 || streak == 0 {
        return *avail.last().unwrap();
    }
    if avail.len() == 2 {
        return if prev_n_acc >= streak { avail[1] } else { avail[0] };
    }
    let t_lo = streak;
    let t_hi = (streak + 2).max(3);
    if prev_n_acc >= t_hi {
        *avail.last().unwrap()
    } else if prev_n_acc >= t_lo {
        avail[1]
    } else {
        avail[0]
    }
}

/// 100.000% mathematically lossless adaptive tree staircase selector (depends ONLY on previous
/// round's committed `prev_n_acc` and position-safe `can_use_tree(t)`!).
///
/// Supported multi-tier schedules:
/// - Single tier (`[Tree(6)]` or `[Tree(8)]`): always uses that tier (falling back to `Linear(fallback_k)` at QSA/context boundary).
/// - 2-tier `[Tree(6), Tree(8)]` (`--tree-verify 6,8`): default `streak = 4` (EV-optimal from 6,548-rnd `v6` data); `prev_n_acc >= streak -> Tree(8)`, else `Tree(6)`.
/// - 2-tier `[Linear(3), Tree(8)]` (`--tree-verify 3,8`): default `streak = 2`; `prev_n_acc >= streak -> Tree(8)`, else `Linear(3)`.
/// - 3-tier `[Linear(3), Tree(6), Tree(8)]` (`--tree-verify 3,6,8`): default `t_lo = 1, t_hi = 4` (`0 -> Linear(3)`, `1..3 -> Tree(6)`, `>=4 -> Tree(8)`).
pub fn choose_next_tree_mode<F>(
    modes: &[DecodeMode],
    streak: usize,
    prev_n_acc: usize,
    fallback_k: usize,
    mut can_use_tree: F,
) -> DecodeMode
where
    F: FnMut(usize) -> bool,
{
    let avail: Vec<DecodeMode> = modes
        .iter()
        .copied()
        .filter(|&m| match m {
            DecodeMode::Linear(_) => true,
            DecodeMode::Tree(t) => can_use_tree(t),
        })
        .collect();
    if avail.is_empty() {
        return DecodeMode::Linear(fallback_k);
    }
    if avail.len() == 1 {
        return avail[0];
    }
    if avail.len() == 2 {
        let default_streak = match (avail[0], avail[1]) {
            (DecodeMode::Tree(a), DecodeMode::Tree(b)) if a >= 6 && b >= 8 => 4,
            _ => 2,
        };
        let eff_streak = if streak > 0 { streak } else { default_streak };
        return if prev_n_acc >= eff_streak { avail[1] } else { avail[0] };
    }
    // 3+ tiers (e.g. [Linear(3), Tree(6), Tree(8)]): default t_lo = 1, t_hi = 4 (0 -> K=3, 1..3 -> T=6, >=4 -> T=8)
    let (t_lo, t_hi) = if streak > 0 {
        (streak, (streak + 2).max(4))
    } else {
        (1, 4)
    };
    if prev_n_acc >= t_hi {
        *avail.last().unwrap()
    } else if prev_n_acc >= t_lo {
        avail[1]
    } else {
        avail[0]
    }
}

/// 100.000% mathematically lossless sequential without-replacement stochastic tree verification.
///
/// Arguments (all indexed by tree node `u in 0..T` in consistent node ordering):
/// - `children[u]`: ordered child node indices `[v_1, ..., v_m]` drawn sequentially without replacement from `q_dists[u]`
/// - `node_tokens[v]`: drafted token ID `c_v` at node `v` (for `v >= 1`; `node_tokens[0]` is the anchor)
/// - `q_dists[u]`: normalized draft distribution at node `u` (`top16`, `(token_id, prob)`)
/// - `p_dists[u]`: normalized target distribution at node `u` (from `io_verify_qpacked`, `<= 20` entries, sum = `1.0`)
/// - `next_u01`: uniform `[0, 1)` RNG closure
///
/// Returns `(accepted_slots, bonus_token)` where `accepted_slots` starts with `[0, ...]`
/// (the winning root-to-node path) and `bonus_token` is the exact next token sampled from the
/// residual target distribution at the terminal node.
pub fn verify_tree_stochastic_sparse<F>(
    children: &[Vec<usize>],
    node_tokens: &[u32],
    q_dists: &[Vec<(u32, f32)>],
    p_dists: &[Vec<(u32, f32)>],
    mut next_u01: F,
) -> (Vec<usize>, u32)
where
    F: FnMut() -> f64,
{
    let t = children.len();
    debug_assert!(t > 0);
    debug_assert_eq!(node_tokens.len(), t);
    debug_assert_eq!(q_dists.len(), t);
    debug_assert_eq!(p_dists.len(), t);

    let mut u = 0usize;
    let mut accepted_slots = Vec::with_capacity(t);
    accepted_slots.push(0usize);

    loop {
        // Initialize normalized working target distribution `p_cur` (<= 20 entries!)
        let mut p_cur: Vec<(u32, f64)> = Vec::with_capacity(p_dists[u].len().max(1));
        let mut p_sum = 0.0f64;
        for &(tok, prob) in &p_dists[u] {
            let pv = (prob as f64).max(0.0);
            if pv > 0.0 {
                p_cur.push((tok, pv));
                p_sum += pv;
            }
        }
        if p_sum > 0.0 {
            let inv = 1.0 / p_sum;
            for entry in &mut p_cur {
                entry.1 *= inv;
            }
        }

        // Normalize `q_u` once for exact `z` bookkeeping
        let mut q_u: Vec<(u32, f64)> = Vec::with_capacity(q_dists[u].len());
        let mut q_sum = 0.0f64;
        for &(tok, prob) in &q_dists[u] {
            let qv = (prob as f64).max(0.0);
            if qv > 0.0 {
                q_u.push((tok, qv));
                q_sum += qv;
            }
        }
        if q_sum > 0.0 {
            let inv = 1.0 / q_sum;
            for entry in &mut q_u {
                entry.1 *= inv;
            }
        }

        let mut z = 1.0f64;
        let mut excluded: Vec<u32> = Vec::with_capacity(children[u].len());
        let mut advanced_to: Option<usize> = None;

        for &v in &children[u] {
            let c_j = node_tokens[v];
            if excluded.contains(&c_j) || z <= 1e-12 {
                continue;
            }
            let q_raw = q_u
                .iter()
                .find(|&&(tok, _)| tok == c_j)
                .map(|&(_, v)| v)
                .unwrap_or(0.0);
            if q_raw <= 0.0 {
                excluded.push(c_j);
                continue;
            }
            let q_j_cj = q_raw / z;
            let p_cur_cj = p_cur
                .iter()
                .find(|&&(tok, _)| tok == c_j)
                .map(|&(_, v)| v)
                .unwrap_or(0.0);
            let alpha = if q_j_cj > 0.0 {
                (p_cur_cj / q_j_cj).min(1.0)
            } else {
                0.0
            };

            if next_u01() < alpha {
                advanced_to = Some(v);
                break;
            }

            // Reject `v`: exact residual `p_cur(x) <- norm(max(0, p_cur(x) - q_j(x)))`
            let mut next_p: Vec<(u32, f64)> = Vec::with_capacity(p_cur.len());
            let mut r_sum = 0.0f64;
            for &(tok, pv) in &p_cur {
                let q_x = if excluded.contains(&tok) {
                    0.0
                } else {
                    q_u.iter()
                        .find(|&&(qt, _)| qt == tok)
                        .map(|&(_, qv)| qv / z)
                        .unwrap_or(0.0)
                };
                let diff = (pv - q_x).max(0.0);
                next_p.push((tok, diff));
                r_sum += diff;
            }
            if r_sum > 1e-12 {
                let inv = 1.0 / r_sum;
                for entry in &mut next_p {
                    entry.1 *= inv;
                }
                p_cur = next_p;
            } else {
                // Numerical edge case (p_cur <= q_j everywhere due to FP32 rounding): preserve
                // positive non-rejected mass rather than zeroing p_cur!
                let mut rem = 0.0f64;
                for &(tok, pv) in &p_cur {
                    if tok != c_j && pv > 0.0 {
                        rem += pv;
                    }
                }
                if rem > 1e-12 {
                    let inv = 1.0 / rem;
                    for (tok, pv) in p_cur.iter_mut() {
                        *pv = if *tok == c_j { 0.0 } else { *pv * inv };
                    }
                }
            }
            z = (z - q_raw).max(0.0);
            excluded.push(c_j);
        }

        if let Some(next_u) = advanced_to {
            accepted_slots.push(next_u);
            u = next_u;
        } else {
            let bonus = sample_sparse_dist(&p_cur, next_u01());
            return (accepted_slots, bonus);
        }
    }
}

fn sample_sparse_dist(dist: &[(u32, f64)], u01: f64) -> u32 {
    if dist.is_empty() {
        return 0;
    }
    let mut acc = 0.0f64;
    let target = u01.clamp(0.0, 1.0 - 1e-15);
    let mut last_nonzero = dist[0].0;
    for &(tok, prob) in dist {
        if prob > 0.0 {
            last_nonzero = tok;
            acc += prob;
            if target < acc {
                return tok;
            }
        }
    }
    last_nonzero
}

/// Output of `build_ddtree_from_marginals` (already packed in Heavy-Light DFS order!).
#[derive(Debug, Clone)]
pub struct BuiltDdTree {
    pub topology: TreeTopology,
    /// Token ID at each node in HL-DFS order (`node_tokens[0] == anchor_token`).
    pub node_tokens: Vec<u32>,
    /// Draft distribution at each node in HL-DFS order (used by `verify_tree_stochastic_sparse`).
    pub q_dists: Vec<Vec<(u32, f32)>>,
}

#[derive(Debug, Clone)]
struct HeapItem {
    priority: f64,
    node: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.priority.to_bits() == other.priority.to_bits() && self.node == other.node
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Strictly F_{j-1}-measurable best-first DDTree builder from depth-indexed (or per-node)
/// marginal draft distributions `q_by_depth[depth]`.
///
/// Priority of expanding node `u` is `reach[u] * Z_u * H(q_u^{(j)})`, where:
/// - `Z_u = 1 - sum_{e in excluded[u]} q_u(e)` is the remaining probability mass at `u`,
/// - `H(q_u^{(j)}) = sum_{x not in excluded[u]} (q_u(x) / Z_u)^2` is the expected match
///   probability of the next without-replacement draw (strictly independent of the future draw!).
///
/// Each expansion draws `c_j ~ q_u^{(j)}` without replacement, updates `reach[v] = reach[u] * q_u(c_j)`,
/// and finally reorders the built tree into Heavy-Light DFS order via `pack_tree_meta_hl_dfs`.
pub fn build_ddtree_from_marginals<F>(
    anchor_token: u32,
    q_by_depth: &[Vec<(u32, f32)>],
    target_nodes: usize,
    mut next_u01: F,
) -> Result<BuiltDdTree, String>
where
    F: FnMut() -> f64,
{
    let budget = target_nodes.clamp(1, MAX_TREE_NODES);
    let max_depth = q_by_depth.len();

    // Normalize per-depth distributions
    let norm_q: Vec<Vec<(u32, f64)>> = q_by_depth
        .iter()
        .map(|row| {
            let mut out = Vec::with_capacity(row.len());
            let mut s = 0.0f64;
            for &(tok, p) in row {
                let pv = (p as f64).max(0.0);
                if pv > 0.0 {
                    out.push((tok, pv));
                    s += pv;
                }
            }
            if s > 0.0 {
                let inv = 1.0 / s;
                for e in &mut out {
                    e.1 *= inv;
                }
            }
            out
        })
        .collect();

    let mut parents: Vec<i32> = Vec::with_capacity(budget);
    let mut depths: Vec<usize> = Vec::with_capacity(budget);
    let mut tokens: Vec<u32> = Vec::with_capacity(budget);
    let mut reach: Vec<f64> = Vec::with_capacity(budget);
    let mut excluded: Vec<Vec<u32>> = Vec::with_capacity(budget);
    let mut z_rem: Vec<f64> = Vec::with_capacity(budget);
    let mut node_q: Vec<Vec<(u32, f32)>> = Vec::with_capacity(budget);

    parents.push(-1);
    depths.push(0);
    tokens.push(anchor_token);
    reach.push(1.0);
    excluded.push(Vec::new());
    z_rem.push(1.0);
    node_q.push(
        norm_q
            .first()
            .map(|r| r.iter().map(|&(t, p)| (t, p as f32)).collect())
            .unwrap_or_default(),
    );

    let compute_priority = |u: usize,
                            reach: &[f64],
                            depths: &[usize],
                            excluded: &[Vec<u32>],
                            z_rem: &[f64]|
     -> f64 {
        let d = depths[u];
        if d >= max_depth || z_rem[u] <= 1e-12 {
            return 0.0;
        }
        let z = z_rem[u];
        let mut sum_sq = 0.0f64;
        for &(tok, pv) in &norm_q[d] {
            if !excluded[u].contains(&tok) {
                let qj = pv / z;
                sum_sq += qj * qj;
            }
        }
        reach[u] * z * sum_sq
    };

    let mut heap = BinaryHeap::new();
    let p0 = compute_priority(0, &reach, &depths, &excluded, &z_rem);
    if p0 > 0.0 {
        heap.push(HeapItem {
            priority: p0,
            node: 0,
        });
    }

    while parents.len() < budget {
        let Some(top) = heap.pop() else {
            break;
        };
        if top.priority <= 0.0 {
            break;
        }
        let u = top.node;
        let d = depths[u];
        let z = z_rem[u];
        if d >= max_depth || z <= 1e-12 {
            continue;
        }

        // Draw c_j ~ q_u^{(j)} without replacement
        let mut cond_dist = Vec::with_capacity(norm_q[d].len());
        let mut csum = 0.0f64;
        for &(tok, pv) in &norm_q[d] {
            if !excluded[u].contains(&tok) {
                let qj = pv / z;
                cond_dist.push((tok, qj));
                csum += qj;
            }
        }
        if cond_dist.is_empty() || csum <= 1e-12 {
            z_rem[u] = 0.0;
            continue;
        }
        let inv = 1.0 / csum;
        for e in &mut cond_dist {
            e.1 *= inv;
        }
        let c_j = sample_sparse_dist(&cond_dist, next_u01());
        let q_raw = norm_q[d]
            .iter()
            .find(|&&(t, _)| t == c_j)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);

        excluded[u].push(c_j);
        z_rem[u] = (z_rem[u] - q_raw).max(0.0);

        let v = parents.len();
        let child_d = d + 1;
        parents.push(u as i32);
        depths.push(child_d);
        tokens.push(c_j);
        reach.push(reach[u] * q_raw);
        excluded.push(Vec::new());
        z_rem.push(1.0);
        node_q.push(
            norm_q
                .get(child_d)
                .map(|r| r.iter().map(|&(t, p)| (t, p as f32)).collect())
                .unwrap_or_default(),
        );

        let pu = compute_priority(u, &reach, &depths, &excluded, &z_rem);
        if pu > 0.0 {
            heap.push(HeapItem {
                priority: pu,
                node: u,
            });
        }
        let pv = compute_priority(v, &reach, &depths, &excluded, &z_rem);
        if pv > 0.0 {
            heap.push(HeapItem {
                priority: pv,
                node: v,
            });
        }
    }

    let topo = pack_tree_meta_hl_dfs(&parents)?;
    let hl_tokens: Vec<u32> = topo.perm_new_to_old.iter().map(|&old| tokens[old]).collect();
    let hl_q: Vec<Vec<(u32, f32)>> = topo
        .perm_new_to_old
        .iter()
        .map(|&old| node_q[old].clone())
        .collect();

    Ok(BuiltDdTree {
        topology: topo,
        node_tokens: hl_tokens,
        q_dists: hl_q,
    })
}

/// Compute exact PLE n-gram row IDs for every tree node `t in 0..T` by walking each node's
/// ancestor chain `t -> parents[t] -> parents[parents[t]] -> ...` and falling back into
/// committed `history_tokens` past root `0` (and `pad` before position `0`).
///
/// Matches `ple::compute_ple_row_ids` bit-for-bit along every root-to-leaf path!
pub fn compute_ple_tree_rows(
    multipliers: &[u64],
    vocab_sizes: &[u64],
    offset: u64,
    pad: i32,
    cut_at_pad: bool,
    history_tokens: &[i32],
    tree_tokens: &[i32],
    parents: &[i32],
) -> Vec<u64> {
    let n = multipliers.len();
    let n_v = vocab_sizes.len();
    let t_nodes = tree_tokens.len();
    if n < 2 || n_v == 0 || t_nodes == 0 {
        return Vec::new();
    }
    debug_assert_eq!(parents.len(), t_nodes);

    let mut offsets = Vec::with_capacity(n_v);
    let mut acc_off = offset;
    for &v in vocab_sizes {
        offsets.push(acc_off);
        acc_off += v;
    }

    let mut out = Vec::with_capacity(t_nodes * n_v);
    let mut hashes = vec![0u128; n - 1];

    for node in 0..t_nodes {
        let mut h_acc = 0u128;
        let mut cur_node: i32 = node as i32;
        let mut hist_idx: isize = history_tokens.len() as isize - 1;
        let mut seen_pad_in_prev = false;

        for i in 0..n {
            let raw_tok = if cur_node >= 0 {
                let u = cur_node as usize;
                cur_node = parents[u];
                tree_tokens[u]
            } else if hist_idx >= 0 {
                let tok = history_tokens[hist_idx as usize];
                hist_idx -= 1;
                tok
            } else {
                pad
            };

            let tok = if i == 0 {
                raw_tok
            } else {
                if cut_at_pad && (seen_pad_in_prev || raw_tok == pad) {
                    seen_pad_in_prev = true;
                    pad
                } else {
                    raw_tok
                }
            };

            let prod = (tok as i64 as u128).wrapping_mul(multipliers[i] as u128);
            if i == 0 {
                h_acc = prod;
            } else {
                h_acc ^= prod;
                hashes[i - 1] = h_acc;
            }
        }

        for j in 0..n_v {
            let h = hashes[j * (n - 1) / n_v];
            let v = vocab_sizes[j] as u128;
            out.push((h % v) as u64 + offsets[j]);
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ple::compute_ple_row_ids;

    struct TestRng(u64);
    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn next_usize(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
        fn next_f64(&mut self) -> f64 {
            (((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
        }
    }

    fn random_tree(rng: &mut TestRng, t: usize) -> Vec<i32> {
        let mut p = vec![-1i32; t];
        for v in 1..t {
            p[v] = rng.next_usize(v) as i32;
        }
        p
    }

    /// Execute the exact GPU `gdn_ops_u64` register-stack program and assert that EVERY node `t`
    /// evaluates from the EXACT state produced by `hl_parents[t]`!
    fn simulate_and_assert_gdn_ops(topo: &TreeTopology) {
        let t = topo.num_nodes;
        let mut s_cur: i32 = -1; // committed pre-root state
        let mut stack = [-999i32; 3];
        let mut expected_parent_state = vec![-1i32; t];

        for i in 0..t {
            let op = (topo.gdn_ops_u64 >> (4 * i)) & 0xF;
            let rslot = (op & 3) as usize;
            let pslot = ((op >> 2) & 3) as usize;
            let s_in = if rslot == 3 {
                s_cur
            } else {
                stack[rslot]
            };
            expected_parent_state[i] = topo.hl_parents[i];
            assert_eq!(
                s_in, expected_parent_state[i],
                "GDN state mismatch at HL node {}: got S({}), expected S({}) (hl_parents={:?}, gdn_ops={:#x})",
                i, s_in, expected_parent_state[i], topo.hl_parents, topo.gdn_ops_u64
            );
            // Step `i` produces state `S(i)`
            s_cur = i as i32;
            if pslot != 3 {
                stack[pslot] = s_cur;
            }
        }
    }

    fn verify_packed_metadata(topo: &TreeTopology) {
        let t = topo.num_nodes;
        // Verify parent_pack & depth_pack
        for i in 0..t {
            let p_nib = ((topo.parent_pack_u64 >> (4 * i)) & 0xF) as i32;
            let exp_p = if topo.hl_parents[i] < 0 { 0xF } else { topo.hl_parents[i] };
            assert_eq!(p_nib, exp_p);
            if i < 8 {
                assert_eq!(((topo.parent_pack >> (4 * i)) & 0xF) as i32, exp_p);
                assert_eq!(((topo.depth_pack >> (4 * i)) & 0xF) as u8, topo.depths[i]);
            }
            assert_eq!(((topo.depth_pack_u64 >> (4 * i)) & 0xF) as u8, topo.depths[i]);

            // Verify ancestor mask bit-for-bit
            let mut cur = i as i32;
            let mut exp_mask = 0u16;
            while cur >= 0 {
                exp_mask |= 1u16 << (cur as usize);
                cur = topo.hl_parents[cur as usize];
            }
            assert_eq!(topo.tree_mask_rows[i], exp_mask);
            if i < 8 {
                assert_eq!(((topo.tree_mask_u64 >> (8 * i)) & 0xFF) as u16, exp_mask);
            }

            // Verify commit meta for every node `i` as winning leaf
            let cm = pack_commit_meta(&topo.hl_parents, i).unwrap();
            assert_eq!(*cm.win_path.first().unwrap(), 0);
            assert_eq!(*cm.win_path.last().unwrap(), i);
            assert_eq!(cm.win_len, (topo.depths[i] as usize) + 1);
            for w in cm.win_path.windows(2) {
                assert!(w[0] < w[1]);
                assert_eq!(topo.hl_parents[w[1]], w[0] as i32);
            }
            for (k, &node) in cm.win_path.iter().enumerate() {
                assert_eq!(((cm.win_path_pack_u64 >> (4 * k)) & 0xF) as usize, node);
                if k < 8 {
                    assert_eq!(((cm.win_path_pack >> (4 * k)) & 0xF) as usize, node);
                }
            }
            // Verify gdn_conv_idx_u32 (hist=3) & ple_conv_idx_u64 (hist=9)
            for (hist, packed) in [(3usize, cm.gdn_conv_idx_u32 as u64), (9usize, cm.ple_conv_idx_u64)] {
                let mut full: Vec<usize> = (0..hist).collect();
                for &node in &cm.win_path {
                    full.push(hist + node);
                }
                let tail = &full[full.len() - hist..];
                for (k, &exp_idx) in tail.iter().enumerate() {
                    let got = ((packed >> (5 * k)) & 0x1F) as usize;
                    assert_eq!(got, exp_idx);
                }
            }
        }
    }

    #[test]
    fn test_hl_dfs_stack_depth_and_gdn_ops_simulation() {
        // 1. Exact Horton-Strahler boundary:
        //    - T <= 6: EVERY tree has stack depth <= 1
        //    - T = 7 complete binary tree [-1, 0, 1, 1, 0, 4, 4]: unavoidable stack depth = 2 (Strahler=3)
        //    - T <= 14: EVERY tree has stack depth <= 2 (since 1 + 7 + 7 = 15)
        let cbt7 = vec![-1, 0, 1, 1, 0, 4, 4];
        let topo7 = pack_tree_meta_hl_dfs(&cbt7).unwrap();
        assert_eq!(topo7.max_stack_depth, 2);
        simulate_and_assert_gdn_ops(&topo7);
        verify_packed_metadata(&topo7);

        let mut rng = TestRng::new(0xDDF7_2026_1205);

        // 200 random T=6 trees -> strictly <= 1!
        for _ in 0..200 {
            let p = random_tree(&mut rng, 6);
            let topo = pack_tree_meta_hl_dfs(&p).unwrap();
            assert!(topo.max_stack_depth <= 1, "T=6 stack depth {} > 1 for {:?}", topo.max_stack_depth, p);
            simulate_and_assert_gdn_ops(&topo);
            verify_packed_metadata(&topo);
        }

        // 200 random T=8 trees -> strictly <= 2 (most <= 1; only 1+3+3+1 balanced double-forks hit 2!)
        let mut t8_d1 = 0usize;
        for _ in 0..200 {
            let p = random_tree(&mut rng, 8);
            let topo = pack_tree_meta_hl_dfs(&p).unwrap();
            assert!(topo.max_stack_depth <= 2, "T=8 stack depth {} > 2 for {:?}", topo.max_stack_depth, p);
            if topo.max_stack_depth <= 1 {
                t8_d1 += 1;
            }
            simulate_and_assert_gdn_ops(&topo);
            verify_packed_metadata(&topo);
        }
        assert!(t8_d1 >= 150, "expected majority of random T=8 trees to have depth <= 1, got {}/200", t8_d1);

        // 200 random T=12 trees & 200 random T=14 trees -> strictly <= 2!
        for t in [12usize, 14usize] {
            for _ in 0..200 {
                let p = random_tree(&mut rng, t);
                let topo = pack_tree_meta_hl_dfs(&p).unwrap();
                assert!(
                    topo.max_stack_depth <= 2,
                    "T={} stack depth {} > 2 for {:?}",
                    t,
                    topo.max_stack_depth,
                    p
                );
                simulate_and_assert_gdn_ops(&topo);
                verify_packed_metadata(&topo);
            }
        }
    }

    fn make_top20_target_and_top16_draft(seed: u64) -> (Vec<(u32, f32)>, Vec<(u32, f32)>) {
        // Realistic T=1.0, p=0.95, k=20 target distribution + shifted top-16 draft distribution
        let mut rng = TestRng::new(seed);
        let mut p_raw: Vec<(u32, f64)> = Vec::with_capacity(20);
        for i in 0..20u32 {
            let logit = 2.8 - 0.24 * (i as f64) + 0.35 * (rng.next_f64() - 0.5);
            p_raw.push((100 + i, logit.exp()));
        }
        p_raw.sort_by(|a, b| b.1.total_cmp(&a.1));
        let p_tot: f64 = p_raw.iter().map(|x| x.1).sum();
        // Top-p = 0.95 truncation (matching Qwen4 T=1.0, p=0.95, k=20!)
        let mut p_kept = Vec::new();
        let mut cum = 0.0;
        for (tok, v) in p_raw {
            p_kept.push((tok, v));
            cum += v / p_tot;
            if cum >= 0.95 {
                break;
            }
        }
        let pk_sum: f64 = p_kept.iter().map(|x| x.1).sum();
        let p_dist: Vec<(u32, f32)> = p_kept.iter().map(|&(t, v)| (t, (v / pk_sum) as f32)).collect();

        // Draft top-16: overlapping + perturbed + 3 extra OOD tokens
        let mut q_raw: Vec<(u32, f64)> = Vec::with_capacity(16);
        for i in 0..13u32 {
            let logit = 2.4 - 0.20 * (i as f64) + 0.9 * (rng.next_f64() - 0.5);
            q_raw.push((100 + i, logit.exp()));
        }
        for i in 0..3u32 {
            q_raw.push((200 + i, 0.25 + 0.2 * rng.next_f64()));
        }
        let q_tot: f64 = q_raw.iter().map(|x| x.1).sum();
        let q_dist: Vec<(u32, f32)> = q_raw.iter().map(|&(t, v)| (t, (v / q_tot) as f32)).collect();
        (p_dist, q_dist)
    }

    fn draw_k_without_replacement(q_dist: &[(u32, f32)], k: usize, rng: &mut TestRng) -> Vec<u32> {
        let mut rem: Vec<(u32, f64)> = q_dist.iter().map(|&(t, p)| (t, p as f64)).collect();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let s: f64 = rem.iter().map(|x| x.1).sum();
            if s <= 1e-12 {
                break;
            }
            let target = rng.next_f64() * s;
            let mut acc = 0.0;
            let mut pick_idx = rem.len() - 1;
            for (idx, &(_, p)) in rem.iter().enumerate() {
                acc += p;
                if target < acc {
                    pick_idx = idx;
                    break;
                }
            }
            let (tok, _) = rem.remove(pick_idx);
            out.push(tok);
        }
        out
    }

    #[test]
    fn test_verify_tree_stochastic_sparse_analytical_and_monte_carlo_lossless() {
        // Part A: Exact analytical marginal distribution over ALL ordered 2-tuples (c1, c2)
        // proving TV(analytical_output, p_target) < 1e-12 (ZERO approximation error!).
        {
            let (p_root_f32, q_root_f32) = make_top20_target_and_top16_draft(0x1236);
            let p_sum: f64 = p_root_f32.iter().map(|&(_, p)| p as f64).sum();
            let q_sum: f64 = q_root_f32.iter().map(|&(_, q)| q as f64).sum();
            let p_root: Vec<(u32, f64)> = p_root_f32.iter().map(|&(t, p)| (t, (p as f64) / p_sum)).collect();
            let q_root: Vec<(u32, f64)> = q_root_f32.iter().map(|&(t, q)| (t, (q as f64) / q_sum)).collect();
            let p_map: std::collections::HashMap<u32, f64> = p_root.iter().copied().collect();
            let q_map: std::collections::HashMap<u32, f64> = q_root.iter().copied().collect();
            let mut out_prob: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();

            for &(c1, q1) in &q_root {
                let a1 = (p_map.get(&c1).copied().unwrap_or(0.0) / q1).min(1.0);
                *out_prob.entry(c1).or_insert(0.0) += q1 * a1;
                let rej1 = q1 * (1.0 - a1);
                if rej1 <= 0.0 {
                    continue;
                }
                // Residual p2 = norm(max(0, p1 - q1))
                let mut p2: Vec<(u32, f64)> = Vec::new();
                let mut r1 = 0.0;
                for &(tok, pv) in &p_root {
                    let d = (pv - q_map.get(&tok).copied().unwrap_or(0.0)).max(0.0);
                    if d > 0.0 {
                        p2.push((tok, d));
                        r1 += d;
                    }
                }
                for e in &mut p2 {
                    e.1 /= r1;
                }
                let p2_map: std::collections::HashMap<u32, f64> = p2.iter().copied().collect();
                let z2 = 1.0 - q1;
                for &(c2, q2_raw) in &q_root {
                    if c2 == c1 {
                        continue;
                    }
                    let q2_cond = q2_raw / z2;
                    let a2 = (p2_map.get(&c2).copied().unwrap_or(0.0) / q2_cond).min(1.0);
                    *out_prob.entry(c2).or_insert(0.0) += rej1 * q2_cond * a2;
                    let rej2 = rej1 * q2_cond * (1.0 - a2);
                    if rej2 <= 0.0 {
                        continue;
                    }
                    let mut p3: Vec<(u32, f64)> = Vec::new();
                    let mut r2 = 0.0;
                    for &(tok, pv) in &p2 {
                        let q2x = if tok == c1 { 0.0 } else { q_map.get(&tok).copied().unwrap_or(0.0) / z2 };
                        let d = (pv - q2x).max(0.0);
                        if d > 0.0 {
                            p3.push((tok, d));
                            r2 += d;
                        }
                    }
                    for &(tok, d) in &p3 {
                        *out_prob.entry(tok).or_insert(0.0) += rej2 * (d / r2);
                    }
                }
            }
            let mut tv_exact = 0.0f64;
            for &(tok, pt) in &p_root {
                tv_exact += (out_prob.get(&tok).copied().unwrap_or(0.0) - pt).abs();
            }
            tv_exact *= 0.5;
            assert!(
                tv_exact < 1e-14,
                "exact analytical 2-branch TV = {:e} >= 1e-14!",
                tv_exact
            );
        }

        // Part B: 250,000-trial Monte Carlo verification of `verify_tree_stochastic_sparse`
        // on both 2-branch and 3-branch trees (for K~15, E[TV] ~ 0.0022 -> TV < 0.004!).
        let trials = 250_000usize;
        let mut rng = TestRng::new(0x50CA_571C_CAFE);

        for &n_branches in &[2usize, 3usize] {
            let (p_root, q_root) = make_top20_target_and_top16_draft(0x1234 + n_branches as u64);
            let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();

            // Tree: root 0 with `n_branches` children `1..=n_branches` (leaves with dummy p_leaf)
            let children: Vec<Vec<usize>> = {
                let mut ch = vec![Vec::new(); 1 + n_branches];
                ch[0] = (1..=n_branches).collect();
                ch
            };
            let mut p_dists = vec![vec![(999u32, 1.0f32)]; 1 + n_branches];
            p_dists[0] = p_root.clone();
            let mut q_dists = vec![Vec::new(); 1 + n_branches];
            q_dists[0] = q_root.clone();

            for _ in 0..trials {
                let drawn = draw_k_without_replacement(&q_root, n_branches, &mut rng);
                let mut node_tokens = vec![0u32; 1 + n_branches];
                for j in 0..n_branches {
                    node_tokens[1 + j] = drawn[j];
                }
                let (acc_slots, bonus) =
                    verify_tree_stochastic_sparse(&children, &node_tokens, &q_dists, &p_dists, || {
                        rng.next_f64()
                    });
                let emitted_next = if acc_slots.len() >= 2 {
                    node_tokens[acc_slots[1]]
                } else {
                    bonus
                };
                *counts.entry(emitted_next).or_insert(0) += 1;
            }

            // Compute exact Total Variation distance TV(empirical, p_root) = 0.5 * sum_x |emp(x) - p(x)|
            let mut tv = 0.0f64;
            let mut seen = std::collections::HashSet::new();
            for &(tok, pt) in &p_root {
                seen.insert(tok);
                let emp = (*counts.get(&tok).unwrap_or(&0) as f64) / (trials as f64);
                tv += (emp - pt as f64).abs();
            }
            for (&tok, &cnt) in &counts {
                if !seen.contains(&tok) {
                    tv += (cnt as f64) / (trials as f64);
                }
            }
            tv *= 0.5;
            assert!(
                tv < 0.004,
                "{}-branch Monte Carlo TV = {:.5} >= 0.004 (losslessness violated!)",
                n_branches,
                tv
            );
        }
    }

    #[test]
    fn test_build_ddtree_from_marginals_end_to_end_lossless() {
        let mut rng = TestRng::new(0xDD78_EE01);
        let (p0, q0) = make_top20_target_and_top16_draft(77);
        let (p1, q1) = make_top20_target_and_top16_draft(88);
        let (_, q2) = make_top20_target_and_top16_draft(99);
        let q_by_depth = vec![q0.clone(), q1.clone(), q2.clone()];

        // Build one T=8 tree and verify HL-DFS invariants + GDN ops
        let built = build_ddtree_from_marginals(42, &q_by_depth, 8, || rng.next_f64()).unwrap();
        assert_eq!(built.topology.num_nodes, 8);
        assert_eq!(built.node_tokens[0], 42);
        assert!(built.topology.max_stack_depth <= 2);
        simulate_and_assert_gdn_ops(&built.topology);
        verify_packed_metadata(&built.topology);

        // 100,000-trial end-to-end build_ddtree_from_marginals + verify_tree_stochastic_sparse
        // proving the F_{j-1}-measurable heap tree builder is 100% lossless!
        let trials = 250_000usize;
        let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        for _ in 0..trials {
            let tree = build_ddtree_from_marginals(42, &q_by_depth, 8, || rng.next_f64()).unwrap();
            let t = tree.topology.num_nodes;
            let mut p_dists = vec![p1.clone(); t];
            p_dists[0] = p0.clone();
            let (acc, bonus) = verify_tree_stochastic_sparse(
                &tree.topology.verify_children,
                &tree.node_tokens,
                &tree.q_dists,
                &p_dists,
                || rng.next_f64(),
            );
            let next_tok = if acc.len() >= 2 {
                tree.node_tokens[acc[1]]
            } else {
                bonus
            };
            *counts.entry(next_tok).or_insert(0) += 1;
        }
        let mut tv = 0.0f64;
        let mut seen = std::collections::HashSet::new();
        for &(tok, pt) in &p0 {
            seen.insert(tok);
            let emp = (*counts.get(&tok).unwrap_or(&0) as f64) / (trials as f64);
            tv += (emp - pt as f64).abs();
        }
        for (&tok, &cnt) in &counts {
            if !seen.contains(&tok) {
                tv += (cnt as f64) / (trials as f64);
            }
        }
        tv *= 0.5;
        assert!(
            tv < 0.004,
            "end-to-end DDTree build+verify TV = {:.5} >= 0.004!",
            tv
        );
    }

    #[test]
    fn test_compute_ple_tree_rows_exact_match_linear() {
        // Real Qwen4-like 3-gram multipliers & 4 vocab heads
        let multipliers = vec![0x9E37_79B9_7F4A_7C15u64, 0xBF58_476D_1CE4_E5B9u64, 0x94D0_49BB_1331_11EBu64];
        let vocab_sizes = vec![40_000_896u64, 40_000_896u64, 40_000_896u64, 40_000_896u64];
        let offset = 1024u64;
        let pad = 0i32;

        let mut rng = TestRng::new(0x91E0_78EE);
        for &hist_len in &[0usize, 1, 2, 17] {
            for &cut_at_pad in &[true, false] {
                for &t_nodes in &[8usize, 12] {
                    let mut history: Vec<i32> = (0..hist_len)
                        .map(|_| if rng.next_usize(7) == 0 { pad } else { (rng.next_usize(200_000) + 1) as i32 })
                        .collect();
                    if hist_len >= 2 {
                        history[hist_len - 1] = if cut_at_pad { pad } else { 12345 };
                    }
                    let raw_parents = random_tree(&mut rng, t_nodes);
                    let topo = pack_tree_meta_hl_dfs(&raw_parents).unwrap();
                    let tree_tokens: Vec<i32> = (0..t_nodes)
                        .map(|_| if rng.next_usize(8) == 0 { pad } else { (rng.next_usize(200_000) + 1) as i32 })
                        .collect();

                    let tree_rows = compute_ple_tree_rows(
                        &multipliers,
                        &vocab_sizes,
                        offset,
                        pad,
                        cut_at_pad,
                        &history,
                        &tree_tokens,
                        &topo.hl_parents,
                    );
                    let n_v = vocab_sizes.len();
                    assert_eq!(tree_rows.len(), t_nodes * n_v);

                    // Check EVERY node against linear `compute_ple_row_ids` along its root-to-node path!
                    for node in 0..t_nodes {
                        let cm = pack_commit_meta(&topo.hl_parents, node).unwrap();
                        let mut linear_seq = history.clone();
                        for &u in &cm.win_path {
                            linear_seq.push(tree_tokens[u]);
                        }
                        let expected_all = compute_ple_row_ids(
                            &multipliers,
                            &vocab_sizes,
                            offset,
                            pad,
                            cut_at_pad,
                            &linear_seq,
                            history.len(),
                            cm.win_len,
                        );
                        for (path_idx, &u) in cm.win_path.iter().enumerate() {
                            let got = &tree_rows[u * n_v..(u + 1) * n_v];
                            let exp = &expected_all[path_idx * n_v..(path_idx + 1) * n_v];
                            assert_eq!(
                                got, exp,
                                "PLE mismatch at node {} (hist_len={}, cut_at_pad={})",
                                u, hist_len, cut_at_pad
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_io_tree_meta_and_commit_meta_bit_exact_parity_with_python_hcq_lab() {
        // Golden vectors generated directly from `hcq_lab/rdna3_tree_kernels.py`:
        // pack_tree_meta_hl_dfs + encode_tree_meta_u32 + pack_commit_meta + encode_commit_meta_u32
        let py_goldens: &[(&str, &[i32], &[i32], [u32; 16], &[(usize, [u32; 16])])] = &[
            ("chain_t8", &[-1, 0, 1, 2, 3, 4, 5, 6], &[-1, 0, 1, 2, 3, 4, 5, 6], [1698898191, 1985229328, 252117761, 4286529311, 4294967295, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (3, [4, 12816, 6308, 2458097828, 3162, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (7, [8, 1985229328, 10536, 2596645160, 4219, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
            ("fork2_t8", &[-1, 0, 0, 1, 1, 2, 3, 5], &[-1, 0, 1, 2, 0, 4, 4, 6], [1681924367, 841036304, 252117761, 3511759121, 4243652595, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (2, [3, 528, 5251, 1349719171, 2898, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (5, [3, 1344, 8419, 1349719171, 3690, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (7, [4, 30272, 10535, 1384356004, 4219, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
            ("wide3_t8", &[-1, 0, 0, 0, 1, 2, 2, 5], &[-1, 0, 0, 2, 0, 4, 4, 6], [1681924111, 841031952, 218432257, 3511759121, 4243651827, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (1, [2, 16, 4194, 241340514, 2634, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (4, [2, 64, 7266, 241340514, 3402, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (7, [4, 30272, 10535, 1384356004, 4219, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
            ("cbt_double_fork_t8", &[-1, 0, 1, 1, 0, 4, 4, 5], &[-1, 0, 1, 1, 0, 4, 4, 6], [1681920271, 841032208, 185008897, 3511759121, 4243644275, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (2, [3, 528, 5251, 1349719171, 2898, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (3, [3, 784, 6275, 1349719171, 3154, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (6, [3, 1600, 9443, 1349719171, 3946, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (7, [4, 30272, 10535, 1384356004, 4219, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
            ("star_t8", &[-1, 0, 0, 0, 0, 0, 0, 0], &[-1, 0, 0, 0, 0, 0, 0, 0], [15, 286331152, 151323393, 2168529169, 3435973875, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (1, [2, 16, 4194, 241340514, 2634, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (7, [2, 112, 10338, 241340514, 4170, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
        ];

        for &(name, orig_parents, exp_hl_parents, exp_tree_u32, commit_cases) in py_goldens {
            let topo = pack_tree_meta_hl_dfs(orig_parents).unwrap();
            assert_eq!(topo.hl_parents.as_slice(), exp_hl_parents, "hl_parents mismatch on {}", name);
            let got_tree_u32 = encode_tree_meta_u32(&topo, 0);
            assert_eq!(got_tree_u32, exp_tree_u32, "io_tree_meta mismatch on {}", name);

            // Also verify in-place packing on already-HL-DFS parents gives identical 64B io_tree_meta!
            let topo_inplace = pack_hl_dfs_tree_meta_in_place(&topo.hl_parents).unwrap();
            assert_eq!(encode_tree_meta_u32(&topo_inplace, 0), exp_tree_u32, "in-place mismatch on {}", name);

            for &(win_leaf, exp_commit_u32) in commit_cases {
                let cm = pack_commit_meta(&topo.hl_parents, win_leaf).unwrap();
                let got_commit_u32 = encode_commit_meta_u32(&cm, topo.num_nodes, None);
                assert_eq!(
                    got_commit_u32, exp_commit_u32,
                    "io_commit_meta mismatch on {} win_leaf={}",
                    name, win_leaf
                );
            }
        }

        // Also test unpack_ddtree_packed (280 i32 layout for T=8, K=7, top_k=16) + child_rank sorting!
        assert_eq!(ddtree_packed_i32_len(8, 7, 16), 280);
        let mut buf = vec![0i32; 280];
        let hl_p = [-1i32, 0, 1, 0, 3, 3, 5, 6];
        let depths = [0i32, 1, 2, 1, 2, 2, 3, 4];
        let ranks = [-1i32, 1, 0, 0, 1, 0, 0, 0];
        for i in 0..8 {
            buf[i] = 1000 + i as i32;
            buf[8 + i] = hl_p[i];
            buf[16 + i] = depths[i];
            buf[24 + i] = ranks[i];
        }
        buf[40] = 1003;
        buf[41] = 1001;
        buf[152] = 0.7f32.to_bits() as i32;
        buf[153] = 0.3f32.to_bits() as i32;

        let u = unpack_ddtree_packed(&buf, 8, 7, 16).unwrap();
        let ch = u.children_in_draw_order();
        assert_eq!(ch[0], vec![3, 1]); // sorted by child_rank (rank 0 before rank 1!)
        assert_eq!(ch[3], vec![5, 4]); // sorted by child_rank!
        let qd = u.q_dists_per_node();
        assert_eq!(qd[0], vec![(1003, 0.7f32), (1001, 0.3f32)]);
        let meta = u.to_io_tree_meta().unwrap();
        assert_eq!(meta[6], 8);
    }

    #[test]
    fn test_t6_unpack_meta_parity_and_adaptive_3_6_8_staircase() {
        // 1. T=6 exact Python bit-for-bit parity (io_tree_meta + io_commit_meta, max_stack_depth <= 1!)
        let py_t6_goldens: &[(&str, &[i32], &[i32], [u32; 16], &[(usize, [u32; 16])])] = &[
            ("chain_t6", &[-1, 0, 1, 2, 3, 4], &[-1, 0, 1, 2, 3, 4], [4399375, 5517840, 252117761, 16159, 16777215, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (3, [4, 12816, 6308, 2458097828, 3162, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (5, [6, 5517840, 8422, 379887846, 3691, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
            ("fork2_t6", &[-1, 0, 0, 1, 2, 4], &[-1, 0, 1, 0, 3, 4], [4391183, 3281424, 151454465, 14617, 16764915, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (2, [3, 528, 5251, 1349719171, 2898, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (5, [4, 21552, 8422, 310614180, 3691, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
            ("wide3_t6", &[-1, 0, 0, 0, 1, 2], &[-1, 0, 0, 2, 0, 4], [4202511, 2171152, 218432257, 12561, 16579827, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (1, [2, 16, 4194, 241340514, 2634, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (4, [2, 64, 7266, 241340514, 3402, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (5, [3, 1344, 8419, 1349719171, 3690, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
        ];

        for &(name, orig_parents, exp_hl_parents, exp_tree_u32, commit_cases) in py_t6_goldens {
            let topo = pack_tree_meta_hl_dfs(orig_parents).unwrap();
            assert_eq!(topo.num_nodes, 6);
            assert!(topo.max_stack_depth <= 1, "T=6 {} stack depth > 1", name);
            assert_eq!(topo.hl_parents.as_slice(), exp_hl_parents, "T=6 hl_parents mismatch on {}", name);
            assert_eq!(encode_tree_meta_u32(&topo, 0), exp_tree_u32, "T=6 io_tree_meta mismatch on {}", name);
            let topo_ip = pack_hl_dfs_tree_meta_in_place(&topo.hl_parents).unwrap();
            assert_eq!(encode_tree_meta_u32(&topo_ip, 0), exp_tree_u32);
            for &(win_leaf, exp_commit_u32) in commit_cases {
                let cm = pack_commit_meta(&topo.hl_parents, win_leaf).unwrap();
                assert_eq!(
                    encode_commit_meta_u32(&cm, 6, None),
                    exp_commit_u32,
                    "T=6 io_commit_meta mismatch on {} win_leaf={}",
                    name,
                    win_leaf
                );
            }
        }

        // 2. T=6 unpack_ddtree_packed (206 i32 = 824 B for T=6, K=5, top_k=16)
        assert_eq!(ddtree_packed_i32_len(6, 5, 16), 206);
        let mut buf6 = vec![0i32; 206];
        let hl6 = [-1i32, 0, 1, 0, 3, 4];
        let dep6 = [0i32, 1, 2, 1, 2, 3];
        let rank6 = [-1i32, 1, 0, 0, 0, 0];
        for i in 0..6 {
            buf6[i] = 500 + i as i32;
            buf6[6 + i] = hl6[i];
            buf6[12 + i] = dep6[i];
            buf6[18 + i] = rank6[i];
        }
        // cand_ids starts at 5*6 = 30; q_node starts at 30 + 5*16 = 110
        buf6[30] = 503;
        buf6[31] = 501;
        buf6[110] = 0.65f32.to_bits() as i32;
        buf6[111] = 0.35f32.to_bits() as i32;
        let u6 = unpack_ddtree_packed(&buf6, 6, 5, 16).unwrap();
        assert_eq!(u6.children_in_draw_order()[0], vec![3, 1]);
        assert_eq!(u6.q_dists_per_node()[0], vec![(503, 0.65f32), (501, 0.35f32)]);
        let m6 = u6.to_io_tree_meta().unwrap();
        assert_eq!(m6[6], 6); // n_valid == 6!

        // 3. Adaptive CLI parser & lossless staircase transitions
        assert_eq!(parse_tree_verify_modes("8").unwrap(), vec![8]);
        assert_eq!(parse_tree_verify_modes("6").unwrap(), vec![6]);
        assert_eq!(parse_tree_verify_modes("6,8").unwrap(), vec![6, 8]);
        assert_eq!(parse_tree_verify_modes("8,3,6").unwrap(), vec![3, 6, 8]);

        // --tree-verify 6,8 (EV-optimal default streak=4 -> <4: T=6, >=4: T=8)
        let m68 = [DecodeMode::Tree(6), DecodeMode::Tree(8)];
        assert_eq!(choose_next_tree_mode(&m68, 0, 0, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_mode(&m68, 0, 3, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_mode(&m68, 0, 4, 3, |_| true), DecodeMode::Tree(8));
        assert_eq!(choose_next_tree_mode(&m68, 3, 3, 3, |_| true), DecodeMode::Tree(8)); // custom streak=3
        // At QSA pos=2045 (T=6 fits 2045+6=2051<=2051, T=8 doesn't): drops cleanly to Tree(6)!
        assert_eq!(choose_next_tree_mode(&m68, 0, 5, 3, |t| t <= 6), DecodeMode::Tree(6));
        // At QSA pos=2046 (neither tree fits): falls back cleanly to Linear(3)!
        assert_eq!(choose_next_tree_mode(&m68, 0, 5, 3, |_| false), DecodeMode::Linear(3));

        // --tree-verify 3,8 (default streak=2 -> <2: K=3, >=2: T=8)
        let m38 = [DecodeMode::Linear(3), DecodeMode::Tree(8)];
        assert_eq!(choose_next_tree_mode(&m38, 0, 0, 3, |_| true), DecodeMode::Linear(3));
        assert_eq!(choose_next_tree_mode(&m38, 0, 1, 3, |_| true), DecodeMode::Linear(3));
        assert_eq!(choose_next_tree_mode(&m38, 0, 2, 3, |_| true), DecodeMode::Tree(8));

        // --tree-verify 3,6,8 (EV-optimal default: 0 -> K=3, 1..3 -> T=6, >=4 -> T=8!)
        let m368 = [DecodeMode::Linear(3), DecodeMode::Tree(6), DecodeMode::Tree(8)];
        assert_eq!(choose_next_tree_mode(&m368, 0, 0, 3, |_| true), DecodeMode::Linear(3));
        assert_eq!(choose_next_tree_mode(&m368, 0, 1, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_mode(&m368, 0, 2, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_mode(&m368, 0, 3, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_mode(&m368, 0, 4, 3, |_| true), DecodeMode::Tree(8));
        assert_eq!(choose_next_tree_mode(&m368, 0, 7, 3, |_| true), DecodeMode::Tree(8));
        // Custom streak=3 on 3,6,8: <3 -> K=3, 3..4 -> T=6, >=5 -> T=8
        assert_eq!(choose_next_tree_mode(&m368, 3, 2, 3, |_| true), DecodeMode::Linear(3));
        assert_eq!(choose_next_tree_mode(&m368, 3, 3, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_mode(&m368, 3, 4, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_mode(&m368, 3, 5, 3, |_| true), DecodeMode::Tree(8));
    }

    #[test]
    fn test_t4_unpack_meta_parity_and_adaptive_4_6_8_staircase() {
        // 1. T=4 exact Python bit-for-bit parity (io_tree_meta + io_commit_meta, max_stack_depth <= 1!)
        let py_t4_goldens: &[(&str, &[i32], &[i32], [u32; 16], &[(usize, [u32; 16])])] = &[
            ("chain_t4", &[-1, 0, 1, 2], &[-1, 0, 1, 2], [8463, 12816, 252117761, 0, 65535, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (2, [3, 528, 5251, 1349719171, 2898, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (3, [4, 12816, 6308, 2458097828, 3162, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
            ("fork2_t4", &[-1, 0, 0, 1], &[-1, 0, 0, 2], [8207, 8464, 218432257, 0, 64755, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (1, [2, 16, 4194, 241340514, 2634, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (3, [3, 800, 6307, 1349719171, 3162, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
            ("star3_t4", &[-1, 0, 0, 0], &[-1, 0, 0, 0], [15, 4368, 151323393, 0, 52467, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[(0, [1, 0, 3137, 3427929153, 2369, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (1, [2, 16, 4194, 241340514, 2634, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), (3, [2, 48, 6242, 241340514, 3146, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]),
        ];

        for &(name, orig_parents, exp_hl_parents, exp_tree_u32, commit_cases) in py_t4_goldens {
            let topo = pack_tree_meta_hl_dfs(orig_parents).unwrap();
            assert_eq!(topo.num_nodes, 4);
            assert!(topo.max_stack_depth <= 1, "T=4 {} stack depth > 1", name);
            assert_eq!(topo.hl_parents.as_slice(), exp_hl_parents, "T=4 hl_parents mismatch on {}", name);
            assert_eq!(encode_tree_meta_u32(&topo, 0), exp_tree_u32, "T=4 io_tree_meta mismatch on {}", name);
            let topo_ip = pack_hl_dfs_tree_meta_in_place(&topo.hl_parents).unwrap();
            assert_eq!(encode_tree_meta_u32(&topo_ip, 0), exp_tree_u32);
            for &(win_leaf, exp_commit_u32) in commit_cases {
                let cm = pack_commit_meta(&topo.hl_parents, win_leaf).unwrap();
                assert_eq!(
                    encode_commit_meta_u32(&cm, 4, None),
                    exp_commit_u32,
                    "T=4 io_commit_meta mismatch on {} win_leaf={}",
                    name,
                    win_leaf
                );
            }
        }

        // 2. T=4 unpack_ddtree_packed (132 i32 = 528 B for T=4, K=3, top_k=16)
        assert_eq!(ddtree_packed_i32_len(4, 3, 16), 132);
        let mut buf4 = vec![0i32; 132];
        let hl4 = [-1i32, 0, 0, 2];
        let dep4 = [0i32, 1, 1, 2];
        let rank4 = [-1i32, 1, 0, 0];
        for i in 0..4 {
            buf4[i] = 400 + i as i32;
            buf4[4 + i] = hl4[i];
            buf4[8 + i] = dep4[i];
            buf4[12 + i] = rank4[i];
        }
        // cand_ids starts at 5*4 = 20; q_node starts at 20 + 3*16 = 68
        buf4[20] = 402;
        buf4[21] = 401;
        buf4[68] = 0.72f32.to_bits() as i32;
        buf4[69] = 0.28f32.to_bits() as i32;
        let u4 = unpack_ddtree_packed(&buf4, 4, 3, 16).unwrap();
        assert_eq!(u4.children_in_draw_order()[0], vec![2, 1]);
        assert_eq!(u4.q_dists_per_node()[0], vec![(402, 0.72f32), (401, 0.28f32)]);
        let m4 = u4.to_io_tree_meta().unwrap();
        assert_eq!(m4[6], 4); // n_valid == 4!

        // 3. Adaptive CLI parser & 4 / 4,6 / 4,8 / 4,6,8 staircase transitions
        assert_eq!(parse_tree_verify_modes("4").unwrap(), vec![4]);
        assert_eq!(parse_tree_verify_modes("4,6").unwrap(), vec![4, 6]);
        assert_eq!(parse_tree_verify_modes("4,8").unwrap(), vec![4, 8]);
        assert_eq!(parse_tree_verify_modes("4,6,8").unwrap(), vec![4, 6, 8]);

        // --tree-verify 4,6 (default streak=2 -> <2: T=4, >=2: T=6)
        let m46 = [DecodeMode::Tree(4), DecodeMode::Tree(6)];
        assert_eq!(choose_next_tree_mode(&m46, 0, 0, 3, |_| true), DecodeMode::Tree(4));
        assert_eq!(choose_next_tree_mode(&m46, 0, 1, 3, |_| true), DecodeMode::Tree(4));
        assert_eq!(choose_next_tree_mode(&m46, 0, 2, 3, |_| true), DecodeMode::Tree(6));

        // --tree-verify 4,8 (default streak=2 -> <2: T=4, >=2: T=8)
        let m48 = [DecodeMode::Tree(4), DecodeMode::Tree(8)];
        assert_eq!(choose_next_tree_mode(&m48, 0, 1, 3, |_| true), DecodeMode::Tree(4));
        assert_eq!(choose_next_tree_mode(&m48, 0, 2, 3, |_| true), DecodeMode::Tree(8));

        // --tree-verify 4,6,8 (EV-optimal default: 0 -> T=4, 1..3 -> T=6, >=4 -> T=8!)
        let m468 = [DecodeMode::Tree(4), DecodeMode::Tree(6), DecodeMode::Tree(8)];
        assert_eq!(choose_next_tree_mode(&m468, 0, 0, 3, |_| true), DecodeMode::Tree(4));
        assert_eq!(choose_next_tree_mode(&m468, 0, 1, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_mode(&m468, 0, 3, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_mode(&m468, 0, 4, 3, |_| true), DecodeMode::Tree(8));
        // QSA pos=2046 (only T=4 fits 2046+4=2050<=2051): cleanly picks Tree(4), zero linear fallback!
        assert_eq!(choose_next_tree_mode(&m468, 0, 5, 3, |t| t <= 4), DecodeMode::Tree(4));
    }

    /// Helper: exact CPU reference implementation of `rdna3_df_treesel_t{T}_k{K}_tk16_r256_b4`
    /// given per-node conditional distributions `q_fn(parent_tok, depth) -> q[16]`.
    fn sim_gpu_treesel<F, R>(
        anchor: i32,
        t_tree: usize,
        k: usize,
        cand_ids: &[Vec<i32>],
        mut q_fn: F,
        mut rng_u: R,
    ) -> (UnpackedDdTree, Vec<usize>)
    where
        F: FnMut(i32, usize) -> Vec<f32>,
        R: FnMut() -> f32,
    {
        let top_k = cand_ids[0].len();
        let (ab, aspan, ddisc, rhos): (f32, f32, f32, [f32; 6]) = if t_tree <= 4 {
            (0.36, 0.60, 0.04, [1.0, 0.45, 0.28, 0.20, 0.15, 0.12])
        } else {
            (0.58, 0.38, 0.02, [1.0, 0.40, 0.25, 0.18, 0.14, 0.11])
        };

        let mut tok = vec![0i32; t_tree];
        let mut par = vec![-1i32; t_tree];
        let mut dep = vec![0i32; t_tree];
        let mut rank = vec![-1i32; t_tree];
        let mut reach = vec![0.0f32; t_tree];
        let mut rem_rej = vec![1.0f32; t_tree];
        let mut alpha0 = vec![0.0f32; t_tree];
        let mut excl = vec![0u32; t_tree];
        let mut q_tab = vec![vec![0.0f32; top_k]; t_tree];

        tok[0] = anchor;
        reach[0] = 1.0;
        q_tab[0] = q_fn(anchor, 0);
        let pmax0 = q_tab[0].iter().copied().fold(0.0f32, f32::max);
        let a0 = (ab + aspan * pmax0).clamp(0.15, 0.96);
        alpha0[0] = a0;

        let mut pq: Vec<(usize, i32, f32, f32)> = vec![(0, 0, a0, a0)];

        for v in 1..t_tree {
            let mut bi = 0usize;
            for i in 1..pq.len() {
                let (ui, ri, pi, _) = pq[i];
                let (bu, br, bp, _) = pq[bi];
                if pi > bp || (pi == bp && (ui < bu || (ui == bu && ri < br))) {
                    bi = i;
                }
            }
            let (best_u, best_r, _bp, best_acc) = pq.swap_remove(bi);
            let ex = excl[best_u];
            let mut z_rem = 0.0f32;
            let mut last_av = 0usize;
            for c in 0..top_k {
                if ((ex >> c) & 1) == 0 {
                    z_rem += q_tab[best_u][c];
                    last_av = c;
                }
            }
            let mut c_pick = last_av;
            if z_rem > 0.0 {
                let u_draw = rng_u() * z_rem;
                let mut cdf = 0.0f32;
                for c in 0..top_k {
                    if ((ex >> c) & 1) == 0 {
                        cdf += q_tab[best_u][c];
                        if u_draw < cdf {
                            c_pick = c;
                            break;
                        }
                    }
                }
            }
            let du = dep[best_u] as usize;
            let tv = cand_ids[du][c_pick];
            tok[v] = tv;
            par[v] = best_u as i32;
            dep[v] = (du + 1) as i32;
            rank[v] = best_r;
            reach[v] = reach[best_u] * rem_rej[best_u] * best_acc;
            rem_rej[best_u] = (rem_rej[best_u] * (1.0 - best_acc)).max(0.0);
            excl[best_u] |= 1u32 << c_pick;

            let nr = best_r + 1;
            if nr < 4 {
                let mut z_next = 0.0f32;
                let mut n_av = 0usize;
                for c in 0..top_k {
                    if ((excl[best_u] >> c) & 1) == 0 {
                        z_next += q_tab[best_u][c];
                        n_av += 1;
                    }
                }
                if n_av > 0 {
                    let rho = rhos[(nr as usize).min(rhos.len() - 1)];
                    let z_scale = (4.0 * z_next).min(1.0);
                    let a_sib = alpha0[best_u] * rho * z_scale;
                    let prio_sib = if z_next > 1e-12 {
                        reach[best_u] * rem_rej[best_u] * a_sib
                    } else {
                        1e-30 / ((best_u * 16 + nr as usize).max(1) as f32)
                    };
                    pq.push((best_u, nr, prio_sib, if z_next > 1e-12 { a_sib } else { 0.0 }));
                }
            }

            if du + 1 < k && v + 1 < t_tree {
                q_tab[v] = q_fn(tv, du + 1);
                let pm = q_tab[v].iter().copied().fold(0.0f32, f32::max);
                let av = ((ab + aspan * pm) * (1.0 - ddisc * ((du + 1) as f32))).clamp(0.15, 0.96);
                alpha0[v] = av;
                pq.push((v, 0, reach[v] * av, av));
            }
        }

        let topo = pack_tree_meta_hl_dfs(&par).unwrap();
        let mut hl_tok = Vec::with_capacity(t_tree);
        let mut hl_dep = Vec::with_capacity(t_tree);
        let mut hl_rk = Vec::with_capacity(t_tree);
        let mut hl_mask = Vec::with_capacity(t_tree);
        let mut hl_q = Vec::with_capacity(t_tree);
        for ni in 0..t_tree {
            let oi = topo.perm_new_to_old[ni];
            hl_tok.push(tok[oi]);
            hl_dep.push(dep[oi]);
            hl_rk.push(rank[oi]);
            hl_mask.push(topo.tree_mask_rows[ni] as i32);
            hl_q.push(q_tab[oi].clone());
        }
        let dd = UnpackedDdTree {
            t_tree,
            k,
            top_k,
            node_tok: hl_tok,
            parent_idx: topo.hl_parents,
            depth: hl_dep,
            child_rank: hl_rk,
            ancestor_mask: hl_mask,
            cand_ids: cand_ids.to_vec(),
            q_node: hl_q,
        };
        (dd, topo.perm_old_to_new)
    }

    #[test]
    fn test_confidence_gated_tree_pruning_lossless_and_topology_optimality() {
        // 1. CLI spec parsing & confidence-gated staircase
        let (ms, ts) = parse_tree_verify_spec("4,6,8@0.35,0.45").unwrap();
        assert_eq!(ms, vec![4, 6, 8]);
        assert_eq!(ts, Some(vec![0.35, 0.45]));
        let (ms2, ts2) = parse_tree_verify_spec("3,6,8@0.30,0.45").unwrap();
        assert_eq!(ms2, vec![3, 6, 8]);
        assert_eq!(ts2, Some(vec![0.30, 0.45]));

        let m468 = vec![DecodeMode::Tree(4), DecodeMode::Tree(6), DecodeMode::Tree(8)];
        assert_eq!(choose_next_tree_draft_mode(&m468, 0, 0, true, 3, |_| true), DecodeMode::Tree(8));
        assert_eq!(choose_next_tree_draft_mode(&m468, 1, 0, true, 3, |_| true), DecodeMode::Tree(4));
        assert_eq!(choose_next_tree_draft_mode(&m468, 1, 1, true, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_draft_mode(&m468, 1, 2, true, 3, |_| true), DecodeMode::Tree(6));
        assert_eq!(choose_next_tree_draft_mode(&m468, 1, 3, true, 3, |_| true), DecodeMode::Tree(8));

        // 2. Replay bit-exactness + confidence discrimination across regimes
        let cand_ids: Vec<Vec<i32>> = (0..7)
            .map(|d| (0..16).map(|c| (d * 20 + c) as i32).collect())
            .collect();
        let make_sharp = |top: f32| -> Vec<f32> {
            let mut v = vec![(1.0 - top) / 15.0; 16];
            v[0] = top;
            v
        };
        let flat_q = vec![1.0f32 / 16.0; 16];

        // 2a. Confident chain (top=0.90) -> builds deep chain, stays at T=8
        let (dd_hi, true_order_hi) = sim_gpu_treesel(999, 8, 7, &cand_ids, |_, _| make_sharp(0.90), || 0.01f32);
        let replay_hi = dd_hi.replay_insertion_order();
        assert_eq!(replay_hi, true_order_hi);
        let c4_hi = dd_hi.prefix_frontier_confidence(&replay_hi, 4);
        let c6_hi = dd_hi.prefix_frontier_confidence(&replay_hi, 6);
        assert!(c4_hi > 0.65, "confident chain c4={:.3}", c4_hi);
        assert!(c6_hi > 0.50, "confident chain c6={:.3}", c6_hi);
        let (t_sel_hi, _, _) = dd_hi.select_confidence_gated_tree(&[4, 6, 8], &[0.35, 0.45]).unwrap();
        assert_eq!(t_sel_hi, 8);

        // 2b. Dead-end chain (sharp depth 0..2, flat depth >=3) -> prunes to T=4!
        let (dd_dead, true_order_dead) = sim_gpu_treesel(
            999,
            8,
            7,
            &cand_ids,
            |_, dep| if dep < 3 { make_sharp(0.90) } else { flat_q.clone() },
            || 0.01f32,
        );
        assert_eq!(dd_dead.replay_insertion_order(), true_order_dead);
        let (t_sel_dead, pruned_dead, c4_dead) = dd_dead
            .select_confidence_gated_tree(&[4, 6, 8], &[0.35, 0.45])
            .unwrap();
        assert!(c4_dead < 0.25, "dead-end chain should stay low: c4={:.3}", c4_dead);
        assert_eq!(t_sel_dead, 4);
        assert_eq!(pruned_dead.t_tree, 4);
        assert!(pack_hl_dfs_tree_meta_in_place(&pruned_dead.parent_idx).unwrap().max_stack_depth <= 1);

        // 2c. Flat high-entropy -> prunes down to fast T=4
        let (dd_flat, true_order_flat) = sim_gpu_treesel(999, 8, 7, &cand_ids, |_, _| flat_q.clone(), || 0.23f32);
        assert_eq!(dd_flat.replay_insertion_order(), true_order_flat);
        let (t_sel_flat, pruned_flat, c4_flat) = dd_flat
            .select_confidence_gated_tree(&[4, 6, 8], &[0.35, 0.45])
            .unwrap();
        assert!(c4_flat < 0.15, "flat entropy should stay very low: c4={:.3}", c4_flat);
        assert_eq!(t_sel_flat, 4);
        assert_eq!(pruned_flat.t_tree, 4);

        // 2d. Uncertain root T=4 (below a*=0.48 crossover, pmax=0.18 -> a=0.468) branches at root [0->1,0->2,1->3],
        //     while confident T=4 (pmax=0.85 -> a=0.87) builds a depth-3 linear chain!
        let mut unc_q = vec![(1.0 - 0.35) / 14.0; 16];
        unc_q[0] = 0.18;
        unc_q[1] = 0.17;
        let (dd_t4_unc, _) = sim_gpu_treesel(999, 4, 3, &cand_ids, |_, _| unc_q.clone(), || 0.01f32);
        assert!(dd_t4_unc.children_in_draw_order()[0].len() >= 2, "uncertain T=4 must branch at root");
        let (dd_t4_hi, _) = sim_gpu_treesel(999, 4, 3, &cand_ids, |_, _| make_sharp(0.85), || 0.01f32);
        assert_eq!(dd_t4_hi.children_in_draw_order()[0].len(), 1, "confident T=4 must be depth-3 chain");

        // Also verify CPU DP builder `build_ddtree_from_marginals` branches on medium-entropy (0.38/0.34)
        // and chains on high-confidence (0.90)!
        let med_dist: Vec<(u32, f32)> = vec![(10, 0.38), (11, 0.34), (12, 0.18), (13, 0.10)];
        let hi_dist: Vec<(u32, f32)> = vec![(10, 0.90), (11, 0.05), (12, 0.03), (13, 0.02)];
        let built_med = build_ddtree_from_marginals(0, &[med_dist.clone(), med_dist.clone(), med_dist], 4, || 0.01).unwrap();
        assert!(built_med.topology.children[0].len() >= 2, "medium-entropy DP tree must branch at root");
        let built_hi = build_ddtree_from_marginals(0, &[hi_dist.clone(), hi_dist.clone(), hi_dist], 4, || 0.01).unwrap();
        assert_eq!(built_hi.topology.children[0].len(), 1, "high-confidence DP tree must be linear chain");

        // 3. Exact analytical lossless proof (TV < 1e-14!) of F_{t_keep-1}-adapted root branching/pruning
        let q0_exact = [0.45f64, 0.30, 0.15, 0.10];
        let p0_exact = [0.25f64, 0.40, 0.20, 0.15];
        let include_second = [true, false, true, false];
        let mut marginal_y1 = [0.0f64; 4];
        for c0 in 0..4usize {
            let p_c0 = q0_exact[c0];
            let alpha0 = (p0_exact[c0] / q0_exact[c0]).min(1.0);
            marginal_y1[c0] += p_c0 * alpha0;
            let rej0 = 1.0 - alpha0;
            let mut r1 = [0.0f64; 4];
            let mut r1_sum = 0.0;
            for x in 0..4 {
                r1[x] = (p0_exact[x] - q0_exact[x]).max(0.0);
                r1_sum += r1[x];
            }
            for x in 0..4 {
                r1[x] /= r1_sum;
            }
            if !include_second[c0] {
                for x in 0..4 {
                    marginal_y1[x] += p_c0 * rej0 * r1[x];
                }
            } else {
                let z1 = 1.0 - q0_exact[c0];
                for c1 in 0..4usize {
                    if c1 == c0 {
                        continue;
                    }
                    let q1_c1 = q0_exact[c1] / z1;
                    let alpha1 = (r1[c1] / q1_c1).min(1.0);
                    marginal_y1[c1] += p_c0 * rej0 * q1_c1 * alpha1;
                    let rej1 = 1.0 - alpha1;
                    let mut r2 = [0.0f64; 4];
                    let mut r2_sum = 0.0;
                    for x in 0..4 {
                        let q1_x = if x == c0 { 0.0 } else { q0_exact[x] / z1 };
                        r2[x] = (r1[x] - q1_x).max(0.0);
                        r2_sum += r2[x];
                    }
                    if r2_sum > 0.0 {
                        for x in 0..4 {
                            marginal_y1[x] += p_c0 * rej0 * q1_c1 * rej1 * (r2[x] / r2_sum);
                        }
                    }
                }
            }
        }
        let tv_exact: f64 = 0.5 * (0..4).map(|x| (marginal_y1[x] - p0_exact[x]).abs()).sum::<f64>();
        assert!(tv_exact < 1e-14, "analytical TV must be < 1e-14, got {:.3e}", tv_exact);

        // 4. 200,000-trial end-to-end Monte Carlo proof of full `select_confidence_gated_tree(&[4,6,8])`!
        let vocab_cands: Vec<Vec<i32>> = (0..7).map(|_| (0..16).map(|c| c as i32).collect()).collect();
        let q0_base: Vec<f32> = vec![
            0.52, 0.22, 0.10, 0.06, 0.03, 0.02, 0.015, 0.01,
            0.005, 0.004, 0.004, 0.003, 0.003, 0.002, 0.002, 0.002,
        ];
        let p0_target: Vec<(u32, f32)> = vec![
            (0, 0.22), (1, 0.31), (2, 0.14), (3, 0.11), (4, 0.08),
            (5, 0.05), (6, 0.04), (7, 0.03), (8, 0.02),
        ];
        let p_other: Vec<(u32, f32)> = vec![(0, 0.40), (1, 0.25), (2, 0.20), (3, 0.15)];

        let mut rng_s: u64 = 0xD00D_F00D_1234_5678;
        let mut next_u64 = || -> f64 {
            rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng_s >> 40) as f64) / ((1u64 << 24) as f64)
        };

        let n_trials = 200_000usize;
        let mut emp_y1 = vec![0usize; 16];
        let mut tier_counts = [0usize; 9];

        for _ in 0..n_trials {
            let (dd, _) = sim_gpu_treesel(
                0,
                8,
                7,
                &vocab_cands,
                |ptok, dep| {
                    if dep == 0 {
                        q0_base.clone()
                    } else if ptok == 0 {
                        make_sharp(0.94)
                    } else if ptok == 1 {
                        if dep < 3 { make_sharp(0.88) } else { flat_q.clone() }
                    } else {
                        flat_q.clone()
                    }
                },
                || next_u64() as f32,
            );
            let (t_sel, ver_dd, _) = dd
                .select_confidence_gated_tree(&[4, 6, 8], &[0.35, 0.45])
                .unwrap();
            tier_counts[t_sel] += 1;
            let ch = ver_dd.children_in_draw_order();
            let ntok: Vec<u32> = ver_dd.node_tok.iter().map(|&x| x as u32).collect();
            let qd = ver_dd.q_dists_per_node();
            let mut pd = vec![p_other.clone(); ver_dd.t_tree];
            pd[0] = p0_target.clone();
            let (acc_slots, bonus) = verify_tree_stochastic_sparse(&ch, &ntok, &qd, &pd, || next_u64());
            let y1 = if acc_slots.len() > 1 {
                ntok[acc_slots[1]]
            } else {
                bonus
            };
            emp_y1[y1 as usize] += 1;
        }

        assert!(tier_counts[4] > 10_000, "expected T=4 prunes, got {:?}", tier_counts);
        assert!(tier_counts[6] > 10_000, "expected T=6 prunes, got {:?}", tier_counts);
        assert!(tier_counts[8] > 10_000, "expected T=8 keeps, got {:?}", tier_counts);

        let mut tv = 0.0f64;
        for tok in 0..16u32 {
            let p_true = p0_target.iter().find(|&&(t, _)| t == tok).map(|&(_, p)| p as f64).unwrap_or(0.0);
            let p_emp = emp_y1[tok as usize] as f64 / n_trials as f64;
            tv += (p_emp - p_true).abs();
        }
        tv *= 0.5;
        assert!(tv < 0.004, "confidence-gated tree pruning biased Y_1! TV={:.6} (tiers={:?})", tv, tier_counts);
    }
}
