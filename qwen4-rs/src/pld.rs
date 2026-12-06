//! Zero-ms 100.000% mathematically lossless Prompt-Lookup Decoding (PLD) short-circuit,
//! supporting BOTH Match-Length-Adaptive Linear PLD AND Multi-Continuation Tree PLD!
//!
//! Indexes every N-gram (default N=5) across `prompt_tokens + generated_tokens` in an `O(1)`
//! hash table storing the **last 4 match end positions** inline (zero heap alloc per bucket!).
//! - **Multi-Continuation Tree PLD** (`--tree-verify` + `--pld`): packs top 2–3 distinct suffix
//!   continuations into a `T=6` (or `T=8` for deep `>= 7`-token matches!) Heavy-Light DFS trie,
//!   skips `draft_tree` (`0.00 ms` GPU draft!), prefetches all `T` PLE rows during MoE (`~0.00 ms` PLE!),
//!   and verifies with exact deterministic multi-child tree rejection sampling achieving the
//!   information-theoretic maximum acceptance probability `sum_{j=1}^m p_u(c_j)`!
//! - **Match-Length-Adaptive Linear PLD** (linear `--dynamic-k` + `--pld`): uses `K=5` on short
//!   5–6 token matches and `K=7` only on deep `>= 7`-token matches.

#![allow(dead_code)]

use crate::tree::{encode_tree_meta_u32, pack_tree_meta_hl_dfs, TreeTopology};
use std::collections::HashMap;

/// Inline ring of the last 4 ending indices for a hashed N-gram (zero per-entry heap alloc!).
#[derive(Debug, Clone, Copy, Default)]
struct MatchRing {
    ends: [usize; 4],
    len: u8,
}

impl MatchRing {
    #[inline]
    fn push(&mut self, end: usize) {
        let l = self.len as usize;
        if l < 4 {
            self.ends[l] = end;
            self.len = (l + 1) as u8;
        } else {
            self.ends[0] = self.ends[1];
            self.ends[1] = self.ends[2];
            self.ends[2] = self.ends[3];
            self.ends[3] = end;
        }
    }

    #[inline]
    fn iter_recent(&self) -> impl Iterator<Item = usize> + '_ {
        self.ends[..self.len as usize].iter().rev().copied()
    }
}

/// Ready-to-verify Heavy-Light DFS Multi-Continuation PLD tree (`T=6` or `T=8`, `0.00 ms` GPU draft!).
#[derive(Debug, Clone)]
pub struct PldBuiltTree {
    pub t_tree: usize,
    pub max_match_len: usize,
    pub n_continuations: usize,
    pub topology: TreeTopology,
    pub node_tok: Vec<i32>,
    pub io_tree_meta: [u32; 16],
}

/// Incremental `O(1)` N-gram suffix table mapping `hash(tokens[end - N .. end]) -> last 4 ends`.
#[derive(Debug, Clone)]
pub struct PldIndex {
    pub ngram: usize,
    pub indexed_len: usize,
    table: HashMap<u64, MatchRing>,
}

#[inline]
fn hash_ngram(slice: &[i32]) -> u64 {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15u64 ^ ((slice.len() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    for &tok in slice {
        let mut x = (tok as u32 as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h = h.rotate_left(13).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ x;
    }
    h ^ (h >> 31)
}

#[inline]
fn measure_backward_match(seq: &[i32], match_end: usize, cap: usize) -> usize {
    let len = seq.len();
    let max_d = match_end.min(len).min(cap);
    let mut d = 0usize;
    while d < max_d && seq[match_end - 1 - d] == seq[len - 1 - d] {
        d += 1;
    }
    d
}

impl PldIndex {
    pub fn new(ngram: usize) -> Self {
        Self {
            ngram: ngram.max(1),
            indexed_len: 0,
            table: HashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.indexed_len = 0;
        self.table.clear();
    }

    pub fn reset_to_prefix(&mut self, eff_start_pos: usize) {
        if eff_start_pos == 0 || eff_start_pos < self.indexed_len {
            self.clear();
        }
    }

    pub fn sync_up_to(&mut self, seq: &[i32], target_len: usize) {
        let lim = target_len.min(seq.len());
        if lim < self.indexed_len {
            self.clear();
        }
        if lim < self.ngram {
            self.indexed_len = lim;
            return;
        }
        let start_end = (self.indexed_len + 1).max(self.ngram);
        if start_end <= lim {
            let need = lim - start_end + 1;
            if self.table.capacity() < self.table.len() + need {
                self.table.reserve(need);
            }
            for end in start_end..=lim {
                let h = hash_ngram(&seq[end - self.ngram..end]);
                self.table.entry(h).or_default().push(end);
            }
        }
        self.indexed_len = lim;
    }

    /// Index strictly-earlier N-grams `end <= seq.len() - 1` so lookups only see strictly-earlier matches.
    pub fn sync_before_lookup(&mut self, seq: &[i32]) {
        self.sync_up_to(seq, seq.len().saturating_sub(1));
    }

    /// Return all valid strictly-earlier exact N-gram matches (`(match_end, back_match_len)`)
    /// ordered from most recent to oldest (up to 4).
    pub fn recent_matches(&self, seq: &[i32]) -> Vec<(usize, usize)> {
        let len = seq.len();
        if len <= self.ngram {
            return Vec::new();
        }
        let tail = &seq[len - self.ngram..len];
        let h = hash_ngram(tail);
        let Some(ring) = self.table.get(&h) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(4);
        for match_end in ring.iter_recent() {
            if match_end < self.ngram || match_end >= len {
                continue;
            }
            if &seq[match_end - self.ngram..match_end] != tail {
                continue;
            }
            let back_len = measure_backward_match(seq, match_end, 32);
            out.push((match_end, back_len));
        }
        out
    }

    /// Most recent strictly-earlier continuation of exact length `k_want`, plus its full backward match length.
    pub fn lookup_with_match_len(&self, seq: &[i32], k_want: usize) -> Option<(Vec<i32>, usize)> {
        let len = seq.len();
        if k_want == 0 || len < self.ngram + k_want {
            return None;
        }
        for (match_end, back_len) in self.recent_matches(seq) {
            if match_end + k_want <= len {
                return Some((seq[match_end..match_end + k_want].to_vec(), back_len));
            }
        }
        None
    }

    /// Convenience wrapper returning just the continuation tokens.
    pub fn lookup(&self, seq: &[i32], k_want: usize) -> Option<Vec<i32>> {
        self.lookup_with_match_len(seq, k_want).map(|(v, _)| v)
    }

    /// Maximum backward match length among valid recent matches (0 if no match).
    pub fn max_match_len(&self, seq: &[i32]) -> usize {
        self.recent_matches(seq)
            .into_iter()
            .map(|(_, bl)| bl)
            .max()
            .unwrap_or(0)
    }

    /// Build a zero-ms Multi-Continuation PLD trie of exact size `t_target` (`6` or `8`) from the
    /// up-to-4 most recent suffix matches, already reordered in Heavy-Light DFS pre-order and
    /// encoded into canonical 64-byte `io_tree_meta`!
    ///
    /// - Single distinct continuation -> full depth `t_target - 1` linear chain (`T=6` or `T=8`).
    /// - 2–3 distinct continuations -> multi-branch trie sharing common prefixes, prioritizing
    ///   recency and branching at divergence points (e.g. primary depth 3–5 + secondary depth 2 + tertiary depth 1–2)!
    pub fn build_pld_tree(&self, seq: &[i32], t_target: usize) -> Option<PldBuiltTree> {
        let len = seq.len();
        if t_target < 2 || len <= self.ngram {
            return None;
        }
        let matches = self.recent_matches(seq);
        if matches.is_empty() {
            return None;
        }
        let max_depth = t_target - 1;
        let max_match_len = matches.iter().map(|&(_, bl)| bl).max().unwrap_or(0);

        // Extract up to 3 distinct continuations (most recent first, each up to `max_depth` tokens)
        let mut conts: Vec<&[i32]> = Vec::with_capacity(3);
        for &(match_end, _) in &matches {
            let avail = (len - match_end).min(max_depth);
            if avail == 0 {
                continue;
            }
            let c = &seq[match_end..match_end + avail];
            if !conts.iter().any(|prev| *prev == c || (prev.len() >= c.len() && &prev[..c.len()] == c)) {
                conts.push(c);
                if conts.len() >= 3 {
                    break;
                }
            }
        }
        if conts.is_empty() {
            return None;
        }

        // Build trie rooted at node 0 = anchor = *seq.last()
        let anchor = *seq.last()?;
        let mut parents: Vec<i32> = Vec::with_capacity(t_target);
        let mut tokens: Vec<i32> = Vec::with_capacity(t_target);
        let mut children: Vec<Vec<usize>> = Vec::with_capacity(t_target);
        parents.push(-1);
        tokens.push(anchor);
        children.push(Vec::new());

        let insert_up_to = |cont: &[i32],
                            max_new: usize,
                            parents: &mut Vec<i32>,
                            tokens: &mut Vec<i32>,
                            children: &mut Vec<Vec<usize>>| {
            let mut cur = 0usize;
            let mut added = 0usize;
            for &tok in cont {
                if let Some(&existing) = children[cur].iter().find(|&&ch| tokens[ch] == tok) {
                    cur = existing;
                    continue;
                }
                if parents.len() >= t_target || added >= max_new {
                    break;
                }
                let nid = parents.len();
                parents.push(cur as i32);
                tokens.push(tok);
                children.push(Vec::new());
                children[cur].push(nid);
                cur = nid;
                added += 1;
            }
        };

        // Balanced budget allocation:
        // - 1 cont: all `t_target - 1` nodes on primary
        // - 2 conts: reserve 2 nodes for secondary branch (e.g. T=6: 3+2; T=8: 5+2), then top up primary
        // - 3 conts: reserve 2 for secondary + 1 for tertiary (T=6: 2+2+1; T=8: 4+2+1), then top up in priority order
        let n_c = conts.len();
        if n_c == 1 {
            insert_up_to(conts[0], t_target - 1, &mut parents, &mut tokens, &mut children);
        } else if n_c == 2 {
            let sec_cap = if t_target <= 4 { 1 } else { 2 };
            let pri_cap = (t_target - 1).saturating_sub(sec_cap).max(1);
            insert_up_to(conts[0], pri_cap, &mut parents, &mut tokens, &mut children);
            insert_up_to(conts[1], sec_cap, &mut parents, &mut tokens, &mut children);
            // Fill any remaining slots (if conts[1] shared prefix or was short)
            insert_up_to(conts[0], t_target, &mut parents, &mut tokens, &mut children);
            insert_up_to(conts[1], t_target, &mut parents, &mut tokens, &mut children);
        } else {
            let sec_cap = if t_target <= 4 { 1 } else { 2 };
            let pri_cap = (t_target - 1).saturating_sub(sec_cap + 1).max(1);
            insert_up_to(conts[0], pri_cap, &mut parents, &mut tokens, &mut children);
            insert_up_to(conts[1], sec_cap, &mut parents, &mut tokens, &mut children);
            insert_up_to(conts[2], 1, &mut parents, &mut tokens, &mut children);
            for c in &conts {
                if parents.len() >= t_target {
                    break;
                }
                insert_up_to(c, t_target, &mut parents, &mut tokens, &mut children);
            }
        }

        // Only fire Tree PLD when we filled all `t_target` nodes cleanly (avoids wasted slots)
        if parents.len() != t_target {
            return None;
        }

        let topology = pack_tree_meta_hl_dfs(&parents).ok()?;
        let hl_tokens: Vec<i32> = topology.perm_new_to_old.iter().map(|&old| tokens[old]).collect();
        let io_tree_meta = encode_tree_meta_u32(&topology, 0);

        Some(PldBuiltTree {
            t_tree: t_target,
            max_match_len,
            n_continuations: n_c,
            topology,
            node_tok: hl_tokens,
            io_tree_meta,
        })
    }
}

/// 100.000% mathematically lossless deterministic multi-child tree rejection sampling
/// for Multi-Continuation Tree PLD!
///
/// At each node `u` with distinct deterministic children `[v_1, ..., v_m]` (carrying tokens
/// `c_1, ..., c_m` that depend ONLY on past committed history):
/// - Start with exact target distribution `p_u` (`<= 20` entries, normalized) and `rem_mass = 1.0`.
/// - For each child `v_j` with token `c_j`:
///   - Conditional probability `p_cond = p_u(c_j) / rem_mass`.
///   - Accept `v_j` with probability `p_cond` (deterministically if `1 - p_cond <= 1e-12`).
///   - On reject, exclude `c_j` and subtract `p_u(c_j)` from `rem_mass`.
/// - If all `m` children are rejected (or at leaf), sample `bonus` from `p_u` over non-excluded tokens
///   renormalized by `1 / rem_mass`.
///
/// Exact proof:
/// - `P(accept c_j) = (1 - sum_{i<j} p_u(c_i)) * (p_u(c_j) / (1 - sum_{i<j} p_u(c_i))) = p_u(c_j)`!
/// - `P(reject all & emit x) = (1 - sum_{j} p_u(c_j)) * (p_u(x) / (1 - sum_{j} p_u(c_j))) = p_u(x)`!
/// - Achieves the information-theoretic MAXIMUM total accept probability `sum_{j=1}^m p_u(c_j)`!
pub fn verify_tree_deterministic_pld_sparse<F>(
    children: &[Vec<usize>],
    node_tokens: &[u32],
    target_ids: &[Vec<i32>],
    target_probs: &[Vec<f32>],
    mut next_u01: F,
) -> (Vec<usize>, u32)
where
    F: FnMut() -> f64,
{
    let t = children.len();
    debug_assert!(t > 0);
    debug_assert_eq!(node_tokens.len(), t);
    debug_assert_eq!(target_ids.len(), t);
    debug_assert_eq!(target_probs.len(), t);

    let mut u = 0usize;
    let mut accepted_slots = Vec::with_capacity(t);
    accepted_slots.push(0usize);

    loop {
        let ids = &target_ids[u];
        let ps = &target_probs[u];
        let mut p_u: Vec<(u32, f64)> = Vec::with_capacity(ids.len().max(1));
        let mut p_sum = 0.0f64;
        for (&id, &p) in ids.iter().zip(ps.iter()) {
            if id >= 0 && p > 0.0 {
                let pv = p as f64;
                p_u.push((id as u32, pv));
                p_sum += pv;
            }
        }
        if p_sum > 0.0 {
            let inv = 1.0 / p_sum;
            for e in &mut p_u {
                e.1 *= inv;
            }
        }

        let mut rem_mass = 1.0f64;
        let mut excluded: Vec<u32> = Vec::with_capacity(children[u].len());
        let mut hit_child: Option<usize> = None;

        for &v in &children[u] {
            let c_j = node_tokens[v];
            if excluded.contains(&c_j) || rem_mass <= 1e-12 {
                continue;
            }
            let p_raw: f64 = p_u
                .iter()
                .filter(|&&(tok, _)| tok == c_j)
                .map(|&(_, pv)| pv)
                .sum();
            let p_cond = (p_raw / rem_mass).clamp(0.0, 1.0);
            if 1.0 - p_cond <= 1e-12 || next_u01() < p_cond {
                hit_child = Some(v);
                break;
            }
            excluded.push(c_j);
            rem_mass = (rem_mass - p_raw).max(0.0);
        }

        if let Some(next_u) = hit_child {
            accepted_slots.push(next_u);
            u = next_u;
        } else {
            // Sample bonus from `p_u` restricted to tokens not in `excluded`
            let mut tot = 0.0f64;
            for &(tok, pv) in &p_u {
                if !excluded.contains(&tok) && pv > 0.0 {
                    tot += pv;
                }
            }
            let bonus = if tot <= 1e-15 {
                p_u.first().map(|&(t, _)| t).unwrap_or(0)
            } else {
                let target = next_u01().clamp(0.0, 1.0 - 1e-15) * tot;
                let mut acc = 0.0f64;
                let mut last = p_u[0].0;
                for &(tok, pv) in &p_u {
                    if !excluded.contains(&tok) && pv > 0.0 {
                        last = tok;
                        acc += pv;
                        if target < acc {
                            last = tok;
                            break;
                        }
                    }
                }
                last
            };
            return (accepted_slots, bonus);
        }
    }
}

/// 100.000% mathematically lossless linear point-mass rejection sampling for linear PLD.
pub fn verify_pld_point_mass_sparse<F>(
    pld_tokens: &[i32],
    target_ids: &[Vec<i32>],
    target_probs: &[Vec<f32>],
    mut next_u01: F,
) -> (usize, i32)
where
    F: FnMut() -> f64,
{
    let k = pld_tokens.len();
    debug_assert_eq!(target_ids.len(), k + 1);
    debug_assert_eq!(target_probs.len(), k + 1);

    let sample_normalized = |ids: &[i32], ps: &[f32], exclude: Option<i32>, u01: f64| -> i32 {
        let mut tot = 0.0f64;
        for (&id, &p) in ids.iter().zip(ps.iter()) {
            if Some(id) != exclude && p > 0.0 {
                tot += p as f64;
            }
        }
        if tot <= 0.0 {
            return ids.first().copied().unwrap_or(0);
        }
        let target = u01.clamp(0.0, 1.0 - 1e-15) * tot;
        let mut acc = 0.0f64;
        let mut last = ids[0];
        for (&id, &p) in ids.iter().zip(ps.iter()) {
            if Some(id) != exclude && p > 0.0 {
                last = id;
                acc += p as f64;
                if target < acc {
                    return id;
                }
            }
        }
        last
    };

    for j in 0..k {
        let ids = &target_ids[j];
        let ps = &target_probs[j];
        let c_j = pld_tokens[j];
        let mut p_sum = 0.0f64;
        let mut p_c_raw = 0.0f64;
        for (&id, &p) in ids.iter().zip(ps.iter()) {
            if p > 0.0 {
                let pv = p as f64;
                p_sum += pv;
                if id == c_j {
                    p_c_raw += pv;
                }
            }
        }
        let p_c = if p_sum > 0.0 { (p_c_raw / p_sum).clamp(0.0, 1.0) } else { 0.0 };
        if 1.0 - p_c <= 1e-12 {
            continue;
        }
        if next_u01() < p_c {
            continue;
        }
        let bonus = sample_normalized(ids, ps, Some(c_j), next_u01());
        return (j, bonus);
    }

    let bonus = sample_normalized(&target_ids[k], &target_probs[k], None, next_u01());
    (k, bonus)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::time::Instant;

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
        fn next_f64(&mut self) -> f64 {
            (((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
        }
    }

    fn make_top20_target(seed: u64) -> (Vec<i32>, Vec<f32>) {
        let mut rng = TestRng::new(seed);
        let mut raw: Vec<(i32, f64)> = (0..20i32)
            .map(|i| (100 + i, (2.6 - 0.22 * (i as f64) + 0.3 * (rng.next_f64() - 0.5)).exp()))
            .collect();
        raw.sort_by(|a, b| b.1.total_cmp(&a.1));
        let tot: f64 = raw.iter().map(|x| x.1).sum();
        let mut kept = Vec::new();
        let mut cum = 0.0;
        for (id, v) in raw {
            kept.push((id, v));
            cum += v / tot;
            if cum >= 0.95 {
                break;
            }
        }
        let ks: f64 = kept.iter().map(|x| x.1).sum();
        let ids = kept.iter().map(|x| x.0).collect();
        let ps = kept.iter().map(|x| (x.1 / ks) as f32).collect();
        (ids, ps)
    }

    #[test]
    fn test_pld_point_mass_analytical_and_monte_carlo_lossless() {
        let (ids0, ps0) = make_top20_target(0x91D0_0001);
        let (ids1, ps1) = make_top20_target(0x91D0_0002);

        let p0_sum: f64 = ps0.iter().map(|&p| p as f64).sum();
        let p0_exact: Vec<(i32, f64)> = ids0
            .iter()
            .zip(ps0.iter())
            .map(|(&id, &p)| (id, (p as f64) / p0_sum))
            .collect();

        for &cand in &[ids0[0], *ids0.last().unwrap(), 999_999i32] {
            let p_c = p0_exact
                .iter()
                .find(|&&(id, _)| id == cand)
                .map(|&(_, v)| v)
                .unwrap_or(0.0);
            let mut tv = 0.0f64;
            for &(id, pt) in &p0_exact {
                let emitted = if id == cand {
                    p_c
                } else if 1.0 - p_c > 1e-12 {
                    (1.0 - p_c) * (pt / (1.0 - p_c))
                } else {
                    0.0
                };
                tv += (emitted - pt).abs();
            }
            tv *= 0.5;
            assert!(tv < 1e-14, "analytical PLD TV = {:e} for cand={}", tv, cand);
        }

        let trials = 400_000usize;
        let mut rng = TestRng::new(0x91D0_CAFE);
        let t_ids = vec![ids0.clone(), ids1.clone()];
        let t_probs = vec![ps0.clone(), ps1.clone()];
        for &cand in &[ids0[0], ids0[3], 999_999i32] {
            let mut counts: HashMap<i32, usize> = HashMap::new();
            for _ in 0..trials {
                let (acc, bonus) =
                    verify_pld_point_mass_sparse(&[cand], &t_ids, &t_probs, || rng.next_f64());
                let emitted = if acc >= 1 { cand } else { bonus };
                *counts.entry(emitted).or_insert(0) += 1;
            }
            let mut tv = 0.0f64;
            for &(id, pt) in &p0_exact {
                let emp = (*counts.get(&id).unwrap_or(&0) as f64) / (trials as f64);
                tv += (emp - pt).abs();
            }
            tv *= 0.5;
            assert!(
                tv < 0.003,
                "400k-trial PLD Monte Carlo TV = {:.5} >= 0.003 for cand={}",
                tv,
                cand
            );
        }

        let (acc_det, bonus_det) = verify_pld_point_mass_sparse(
            &[42, 43],
            &[vec![42], vec![43], vec![44]],
            &[vec![1.0], vec![1.0], vec![1.0]],
            || 0.9999,
        );
        assert_eq!((acc_det, bonus_det), (2, 44));
    }

    #[test]
    fn test_multi_continuation_tree_pld_build_and_lossless_proof() {
        // 1. Build a T=6 and T=8 multi-continuation PLD tree from 3 distinct suffix continuations
        let mut pld = PldIndex::new(5);
        let seq = vec![
            // Occ 1: [10..15] -> [301, 302, 303, 304, 305, 306, 307]
            1, 2, 10, 11, 12, 13, 14, 301, 302, 303, 304, 305, 306, 307, 90,
            // Occ 2: [10..15] -> [201, 202, 203, 204, 205, 206, 207]
            10, 11, 12, 13, 14, 201, 202, 203, 204, 205, 206, 207, 91,
            // Occ 3 (most recent, deeper match [8, 9, 10..15] = 7 tok!): -> [101, 102, 103, 104, 105, 106, 107]
            8, 9, 10, 11, 12, 13, 14, 101, 102, 103, 104, 105, 106, 107, 92,
            // Current tail (matches Occ 3 by 7 tokens, Occ 1 & 2 by 5 tokens!)
            8, 9, 10, 11, 12, 13, 14,
        ];
        pld.sync_before_lookup(&seq);
        assert_eq!(pld.max_match_len(&seq), 7);

        for &t_sz in &[4usize, 6usize, 8usize] {
            let built = pld.build_pld_tree(&seq, t_sz).unwrap();
            assert_eq!(built.t_tree, t_sz);
            assert_eq!(built.node_tok[0], 14);
            assert_eq!(built.max_match_len, 7);
            assert_eq!(built.io_tree_meta[6], t_sz as u32);
            // Root must have 3 distinct branch children: 101 (primary), 201 (secondary), 301 (tertiary)!
            let root_ch_toks: Vec<i32> = built
                .topology
                .verify_children[0]
                .iter()
                .map(|&v| built.node_tok[v])
                .collect();
            assert_eq!(root_ch_toks, vec![101, 201, 301]);
            assert!(built.topology.max_stack_depth <= if t_sz <= 6 { 1 } else { 2 });
        }

        // 2. Exact analytical TV < 1e-14 + 300,000-trial Monte Carlo TV < 0.003 for 3-branch
        //    deterministic multi-child tree rejection sampling (T=1.0, p=0.95, k=20)!
        let (ids0, ps0) = make_top20_target(0x78EE_0001);
        let (ids1, ps1) = make_top20_target(0x78EE_0002);
        let p0_sum: f64 = ps0.iter().map(|&p| p as f64).sum();
        let p0_exact: Vec<(u32, f64)> = ids0
            .iter()
            .zip(ps0.iter())
            .map(|(&id, &p)| (id as u32, (p as f64) / p0_sum))
            .collect();

        // 3 deterministic children: top-1, top-4, and an OOD token (999_999)
        let cands = [ids0[0] as u32, ids0[3] as u32, 999_999u32];
        // Analytical proof
        {
            let mut out_p: HashMap<u32, f64> = HashMap::new();
            let mut surv = 1.0f64;
            let mut rem_mass = 1.0f64;
            let mut excl = Vec::new();
            for &c in &cands {
                let p_raw = p0_exact.iter().find(|&&(t, _)| t == c).map(|&(_, v)| v).unwrap_or(0.0);
                let p_cond = p_raw / rem_mass;
                *out_p.entry(c).or_insert(0.0) += surv * p_cond;
                surv *= 1.0 - p_cond;
                rem_mass -= p_raw;
                excl.push(c);
            }
            for &(t, pt) in &p0_exact {
                if !excl.contains(&t) {
                    *out_p.entry(t).or_insert(0.0) += surv * (pt / rem_mass);
                }
            }
            let tv_exact: f64 = 0.5
                * p0_exact
                    .iter()
                    .map(|&(t, pt)| (out_p.get(&t).copied().unwrap_or(0.0) - pt).abs())
                    .sum::<f64>();
            assert!(tv_exact < 1e-14, "analytical 3-branch Tree PLD TV = {:e}", tv_exact);
        }

        // 300,000-trial Monte Carlo proof + optimal accept-rate check!
        let children = vec![vec![1usize, 2, 3], vec![], vec![], vec![]];
        let node_tokens = vec![0u32, cands[0], cands[1], cands[2]];
        let t_ids = vec![ids0.clone(), ids1.clone(), ids1.clone(), ids1.clone()];
        let t_probs = vec![ps0.clone(), ps1.clone(), ps1.clone(), ps1.clone()];
        let trials = 300_000usize;
        let mut rng = TestRng::new(0x78EE_BEEF);
        let mut counts: HashMap<u32, usize> = HashMap::new();
        let mut acc_hits = 0usize;
        for _ in 0..trials {
            let (acc, bonus) = verify_tree_deterministic_pld_sparse(
                &children,
                &node_tokens,
                &t_ids,
                &t_probs,
                || rng.next_f64(),
            );
            let emitted = if acc.len() >= 2 {
                acc_hits += 1;
                node_tokens[acc[1]]
            } else {
                bonus
            };
            *counts.entry(emitted).or_insert(0) += 1;
        }
        let tv_mc: f64 = 0.5
            * p0_exact
                .iter()
                .map(|&(t, pt)| ((*counts.get(&t).unwrap_or(&0) as f64) / (trials as f64) - pt).abs())
                .sum::<f64>();
        assert!(tv_mc < 0.003, "300k-trial 3-branch Tree PLD TV = {:.5} >= 0.003!", tv_mc);

        // Verify acceptance rate hits information-theoretic optimum sum_{j} p_u(c_j)!
        let exp_acc_rate: f64 = cands
            .iter()
            .map(|&c| p0_exact.iter().find(|&&(t, _)| t == c).map(|&(_, v)| v).unwrap_or(0.0))
            .sum();
        let emp_acc_rate = (acc_hits as f64) / (trials as f64);
        assert!(
            (emp_acc_rate - exp_acc_rate).abs() < 0.003,
            "Tree PLD accept rate {:.4} != optimal {:.4}",
            emp_acc_rate,
            exp_acc_rate
        );
    }

    #[test]
    fn test_pld_index_lookup_prefix_reuse_cooldown_and_20k_speed() {
        let mut pld = PldIndex::new(5);
        let mut seq = vec![
            1, 2, 10, 11, 12, 13, 14, 101, 102, 103, 104, 105, 106, 107, 99,
            10, 11, 12, 13, 14, 201, 202, 203, 204, 205, 206, 207, 88,
            10, 11, 12, 13, 14,
        ];
        pld.sync_before_lookup(&seq);
        assert_eq!(pld.lookup(&seq, 7), Some(vec![201, 202, 203, 204, 205, 206, 207]));
        assert_eq!(pld.lookup(&seq, 5), Some(vec![201, 202, 203, 204, 205]));

        seq.extend_from_slice(&[201, 202, 203]);
        pld.sync_before_lookup(&seq);
        assert_eq!(pld.lookup(&seq, 4), Some(vec![204, 205, 206, 207]));

        pld.reset_to_prefix(10);
        assert_eq!(pld.indexed_len, 0);
        let short = vec![1, 2, 10, 11, 12, 13, 14, 101, 102, 103];
        pld.sync_before_lookup(&short);
        assert_eq!(pld.lookup(&short, 5), None);

        let mut big: Vec<i32> = (0..20_000u32)
            .map(|i| (i.wrapping_mul(2654435761) % 50_000) as i32)
            .collect();
        let pat = big[15_000..15_005].to_vec();
        let exp_cont = big[15_005..15_012].to_vec();
        big.extend_from_slice(&pat);
        let t0 = Instant::now();
        let mut pld20k = PldIndex::new(5);
        pld20k.sync_before_lookup(&big);
        let hit = pld20k.lookup(&big, 7);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(hit, Some(exp_cont));
        assert!(elapsed_ms < 25.0, "20K PLD index+lookup took {:.2} ms", elapsed_ms);
    }
}
