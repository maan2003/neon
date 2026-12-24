//! Pure-stdlib O(1)-amortized Suffix Automaton (SAM) speculative drafter over token IDs.
//!
//! Exact Rust port of `dflash2_nemochonk.py:SuffixAutomatonDraft`.
//! Tracks the exact longest strictly-earlier suffix match of the current token sequence
//! together with its most-recent ending position `endpos`, enabling zero-GPU-cost
//! arbitrary-length suffix-match continuations.

#![allow(dead_code)]

use std::collections::HashMap;

/// Compact transition table: avoids heap allocation for the 90%+ of SAM states with <= 1 outgoing edge.
#[derive(Debug, Clone)]
enum Transitions {
    Empty,
    One(i32, usize),
    Many(HashMap<i32, usize>),
}

impl Transitions {
    #[inline]
    fn get(&self, tok: i32) -> Option<usize> {
        match self {
            Transitions::Empty => None,
            Transitions::One(k, v) => {
                if *k == tok {
                    Some(*v)
                } else {
                    None
                }
            }
            Transitions::Many(m) => m.get(&tok).copied(),
        }
    }

    #[inline]
    fn contains(&self, tok: i32) -> bool {
        self.get(tok).is_some()
    }

    #[inline]
    fn insert(&mut self, tok: i32, state: usize) {
        match self {
            Transitions::Empty => {
                *self = Transitions::One(tok, state);
            }
            Transitions::One(k, v) => {
                if *k == tok {
                    *v = state;
                } else {
                    let mut m = HashMap::with_capacity(4);
                    m.insert(*k, *v);
                    m.insert(tok, state);
                    *self = Transitions::Many(m);
                }
            }
            Transitions::Many(m) => {
                m.insert(tok, state);
            }
        }
    }
}

/// Multi-occurrence SAM lookup result supporting agreement boosting and 2-branch trees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamBranchResult {
    pub primary: Vec<i32>,
    pub secondary: Option<Vec<i32>>,
    pub mlen: usize,
    pub target_t: usize,
    pub agree_len: usize,
}

/// O(1)-amortized Suffix Automaton (SAM) speculative drafter.
#[derive(Debug, Clone)]
pub struct SuffixAutomatonDraft {
    pub k7_min_mlen: usize,
    pub t16_min_mlen: usize,
    max_link_prop: usize,
    seq: Vec<i32>,
    len: Vec<usize>,
    link: Vec<i32>,
    next: Vec<Transitions>,
    /// 3 most-recent ending positions per state: `[newest, 2nd, 3rd]`.
    endpos: Vec<[usize; 3]>,
    last: usize,
}

impl Default for SuffixAutomatonDraft {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixAutomatonDraft {
    pub fn new() -> Self {
        Self::with_config(5, 256)
    }

    pub fn with_config(k7_min_mlen: usize, max_link_prop: usize) -> Self {
        Self {
            k7_min_mlen: k7_min_mlen.max(3),
            t16_min_mlen: 8,
            max_link_prop: max_link_prop.max(16),
            seq: Vec::new(),
            len: vec![0],
            link: vec![-1],
            next: vec![Transitions::Empty],
            endpos: vec![[0; 3]],
            last: 0,
        }
    }

    #[inline]
    pub fn indexed_len(&self) -> usize {
        self.seq.len()
    }

    pub fn clear(&mut self) {
        self.seq.clear();
        self.len.clear();
        self.len.push(0);
        self.link.clear();
        self.link.push(-1);
        self.next.clear();
        self.next.push(Transitions::Empty);
        self.endpos.clear();
        self.endpos.push([0; 3]);
        self.last = 0;
    }

    #[inline]
    pub fn reset(&mut self) {
        self.clear();
    }

    pub fn reset_to_prefix(&mut self, prefix_len: usize) {
        if prefix_len == 0 || prefix_len < self.seq.len() {
            self.clear();
        }
    }

    /// Append one token ID to the automaton in O(1) amortized time.
    pub fn push(&mut self, tok: i32) {
        self.seq.push(tok);
        let pos = self.seq.len();
        let cur = self.len.len();
        self.len.push(self.len[self.last] + 1);
        self.link.push(0);
        self.next.push(Transitions::Empty);
        self.endpos.push([pos, 0, 0]);

        let mut p = self.last as i32;
        while p != -1 && !self.next[p as usize].contains(tok) {
            self.next[p as usize].insert(tok, cur);
            p = self.link[p as usize];
        }

        if p == -1 {
            self.link[cur] = 0;
        } else {
            let pu = p as usize;
            let q = self.next[pu].get(tok).unwrap();
            if self.len[pu] + 1 == self.len[q] {
                self.link[cur] = q as i32;
            } else {
                let clone = self.len.len();
                self.len.push(self.len[pu] + 1);
                self.link.push(self.link[q]);
                let cloned_next = self.next[q].clone();
                self.next.push(cloned_next);
                self.endpos.push(self.endpos[q]);

                let mut pp = p;
                while pp != -1 && self.next[pp as usize].get(tok) == Some(q) {
                    self.next[pp as usize].insert(tok, clone);
                    pp = self.link[pp as usize];
                }
                self.link[q] = clone as i32;
                self.link[cur] = clone as i32;
            }
        }

        // Propagate most-recent occurrence `pos` up the suffix-link chain (keeping top-3 recent endpos)
        let mut u = self.link[cur];
        let mut steps = 0usize;
        while u > 0 && steps < self.max_link_prop {
            let ui = u as usize;
            let ep = &mut self.endpos[ui];
            if ep[0] != pos {
                ep[2] = ep[1];
                ep[1] = ep[0];
                ep[0] = pos;
            }
            u = self.link[ui];
            steps += 1;
        }
        self.last = cur;
    }

    /// Incrementally index `seq` (auto-resets if sequence shrank or diverged).
    pub fn sync_up_to(&mut self, seq: &[i32]) {
        self.sync_up_to_len(seq, seq.len());
    }

    /// Incrementally index `seq[..target_len.min(seq.len())]`.
    pub fn sync_up_to_len(&mut self, seq: &[i32], target_len: usize) {
        let lim = target_len.min(seq.len());
        let mut cur_n = self.seq.len();
        if lim < cur_n {
            self.clear();
            cur_n = 0;
        } else if cur_n > 0 && (seq[0] != self.seq[0] || seq[cur_n - 1] != self.seq[cur_n - 1]) {
            self.clear();
            cur_n = 0;
        }
        for &tok in &seq[cur_n..lim] {
            self.push(tok);
        }
    }

    /// Return `(draft_toks, match_len)` from the most-recent occurrence of the longest suffix match.
    pub fn lookup_continuation(
        &self,
        k_choices: &[usize],
        min_match_len: usize,
        max_k: Option<usize>,
    ) -> Option<(Vec<i32>, usize)> {
        let ln = self.seq.len();
        let min_mlen = min_match_len.max(1);
        if ln <= min_mlen {
            return None;
        }

        let mut ks_desc: Vec<usize> = k_choices
            .iter()
            .copied()
            .filter(|&k| k >= 1 && max_k.map_or(true, |mk| k <= mk))
            .collect();
        ks_desc.sort_unstable_by(|a, b| b.cmp(a));
        ks_desc.dedup();
        if ks_desc.is_empty() {
            return None;
        }

        let mut u = self.link[self.last];
        while u > 0 {
            let ui = u as usize;
            let mlen = self.len[ui];
            if mlen < min_mlen {
                break;
            }
            let mut e = self.endpos[ui][0];
            if e >= ln {
                e = self.endpos[ui][1];
            }
            if e >= ln {
                e = self.endpos[ui][2];
            }
            if e > 0 && e < ln {
                let cap_k = if mlen >= self.t16_min_mlen {
                    ks_desc[0]
                } else if mlen >= self.k7_min_mlen {
                    ks_desc
                        .iter()
                        .copied()
                        .find(|&k| k <= 7)
                        .unwrap_or(*ks_desc.last().unwrap())
                } else {
                    ks_desc
                        .iter()
                        .copied()
                        .find(|&k| k <= 5)
                        .unwrap_or(*ks_desc.last().unwrap())
                };
                for &k in &ks_desc {
                    if k <= cap_k && e + k <= ln {
                        return Some((self.seq[e..e + k].to_vec(), mlen));
                    }
                }
            }
            u = self.link[ui];
        }
        None
    }

    /// Multi-occurrence SAM lookup: checks up to 2 recent strictly-earlier occurrences to either
    /// boost linear depth (`T=16` on strong multi-occurrence agreement!) or emit a 2-branch tree
    /// covering both recent continuations when a repeated code prefix diverges early.
    pub fn lookup_branching_continuations(
        &self,
        k_choices: &[usize],
        min_match_len: usize,
        max_k: Option<usize>,
    ) -> Option<SamBranchResult> {
        let ln = self.seq.len();
        let min_mlen = min_match_len.max(1);
        if ln <= min_mlen {
            return None;
        }
        let mut ks_desc: Vec<usize> = k_choices
            .iter()
            .copied()
            .filter(|&k| k >= 1 && max_k.map_or(true, |mk| k <= mk))
            .collect();
        ks_desc.sort_unstable_by(|a, b| b.cmp(a));
        ks_desc.dedup();
        if ks_desc.is_empty() {
            return None;
        }

        let mut u = self.link[self.last];
        while u > 0 {
            let ui = u as usize;
            let mlen = self.len[ui];
            if mlen < min_mlen {
                break;
            }
            // Collect up to 2 distinct strictly-earlier occurrences `e0 > e1` with `e < ln`
            let mut e0 = 0usize;
            let mut e1 = 0usize;
            for &cand in &self.endpos[ui] {
                if cand > 0 && cand < ln {
                    if e0 == 0 {
                        e0 = cand;
                    } else if cand != e0 && e1 == 0 {
                        e1 = cand;
                        break;
                    }
                }
            }
            // If only 1 occurrence at this exact length and match is medium, check immediate suffix link
            if e0 > 0 && e1 == 0 && mlen <= 7 {
                let v = self.link[ui];
                if v > 0 && self.len[v as usize] >= min_mlen {
                    for &cand in &self.endpos[v as usize] {
                        if cand > 0 && cand < ln && cand != e0 {
                            e1 = cand;
                            break;
                        }
                    }
                }
            }

            if e0 > 0 {
                let agree_len = if e1 > 0 {
                    let mut a = 0usize;
                    while e0 + a < ln && e1 + a < ln && a < 16 && self.seq[e0 + a] == self.seq[e1 + a] {
                        a += 1;
                    }
                    a
                } else {
                    0
                };
                // Boost to T=16 if 2 occurrences independently agree on >=4 next tokens (and mlen >= 6)!
                let cap_k = if mlen >= self.t16_min_mlen || (mlen >= 6 && agree_len >= 4) {
                    ks_desc[0]
                } else if mlen >= self.k7_min_mlen {
                    ks_desc
                        .iter()
                        .copied()
                        .find(|&k| k <= 7)
                        .unwrap_or(*ks_desc.last().unwrap())
                } else {
                    ks_desc
                        .iter()
                        .copied()
                        .find(|&k| k <= 5)
                        .unwrap_or(*ks_desc.last().unwrap())
                };
                for &k in &ks_desc {
                    if k <= cap_k && e0 + k <= ln {
                        let primary = self.seq[e0..e0 + k].to_vec();
                        // Emit secondary branch only when ambiguous (early divergence, not T=16 linear burst)
                        let secondary = if e1 > 0
                            && mlen < self.t16_min_mlen
                            && agree_len <= 2
                            && k >= 5
                            && e1 + 2 <= ln
                        {
                            let s_len = k.min(ln - e1);
                            Some(self.seq[e1..e1 + s_len].to_vec())
                        } else {
                            None
                        };
                        return Some(SamBranchResult {
                            primary,
                            secondary,
                            mlen,
                            target_t: k + 1,
                            agree_len,
                        });
                    }
                }
            }
            u = self.link[ui];
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple deterministic xorshift64 PRNG for zero-dependency tests.
    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn gen_range(&mut self, n: usize) -> usize {
            (self.next_u64() as usize) % n
        }
    }

    #[test]
    fn test_sam_basic_recency_and_divergence() {
        let mut sam = SuffixAutomatonDraft::new();
        let code_seq = [10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93, 94, 95, 96, 10, 20, 30, 40, 50];
        sam.sync_up_to(&code_seq);
        assert_eq!(sam.indexed_len(), code_seq.len());
        let res = sam.lookup_continuation(&[3, 5, 7], 4, None);
        assert_eq!(res, Some((vec![60, 70, 80, 90, 91, 92, 93], 5)));

        // Multiple occurrences -> must pick MOST-RECENT endpos!
        sam.clear();
        let multi_seq = [
            1, 2, 3, 4, 5, 100, 101, 102, 103, 104, 105, 106,
            1, 2, 3, 4, 5, 200, 201, 202, 203, 204, 205, 206,
            1, 2, 3, 4, 5,
        ];
        for &tok in &multi_seq {
            sam.push(tok);
        }
        let res_multi = sam.lookup_continuation(&[3, 5, 7], 4, None);
        assert_eq!(res_multi, Some((vec![200, 201, 202, 203, 204, 205, 206], 5)));

        // Longer suffix match (>5 tokens) + divergence auto-reset via sync_up_to
        let long_seq = [
            11, 12, 13, 14, 15, 16, 17, 18, 801, 802, 803, 804, 805, 806, 807, 99,
            11, 12, 13, 14, 15, 16, 17, 18,
        ];
        sam.sync_up_to(&long_seq);
        let res_long = sam.lookup_continuation(&[3, 5, 7], 4, None);
        assert_eq!(res_long, Some((vec![801, 802, 803, 804, 805, 806, 807], 8)));

        // max_k clamp
        let res_capped = sam.lookup_continuation(&[3, 5, 7], 4, Some(5));
        assert_eq!(res_capped, Some((vec![801, 802, 803, 804, 805], 8)));
    }

    #[test]
    fn test_sam_50x_randomized_oracle_parity() {
        let mut rng = XorShift64(2025_1222_9911);
        let alphs = [2usize, 3, 5];

        for _ in 0..50 {
            let alph = alphs[rng.gen_range(alphs.len())];
            let seq_r: Vec<i32> = (0..45).map(|_| rng.gen_range(alph) as i32).collect();
            let mut sam = SuffixAutomatonDraft::new();

            for (i, &tok) in seq_r.iter().enumerate() {
                sam.push(tok);
                if i < 6 {
                    continue;
                }
                let got = sam.lookup_continuation(&[3, 5, 7], 4, None);
                let ln_r = i + 1;

                // Brute-force oracle: longest suffix >= 4 with most-recent endpos e
                let mut best_len = 0usize;
                let mut best_e = 0usize;
                for e in 1..ln_r {
                    let mut d = 0usize;
                    while d < e && seq_r[e - 1 - d] == seq_r[ln_r - 1 - d] {
                        d += 1;
                    }
                    if d >= 4 && (d > best_len || (d == best_len && e > best_e)) {
                        best_len = d;
                        best_e = e;
                    }
                }

                if let Some((toks_g, mlen_g)) = got {
                    assert!(mlen_g >= 4);
                    assert!(matches!(toks_g.len(), 3 | 5 | 7));
                    if best_len == mlen_g && best_e + 3 <= ln_r {
                        let exp_cap = if best_len >= 5 { 7 } else { 5 };
                        let exp_k = [7usize, 5, 3]
                            .into_iter()
                            .find(|&k| k <= exp_cap && best_e + k <= ln_r)
                            .unwrap();
                        assert_eq!(toks_g, seq_r[best_e..best_e + exp_k]);
                    }
                } else {
                    assert!(
                        best_len < 4 || best_e + 3 > ln_r,
                        "SAM missed match best_len={} best_e={} ln_r={}",
                        best_len,
                        best_e,
                        ln_r
                    );
                }
            }
        }
    }
}
