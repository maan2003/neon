//! End-to-End Zero-Python `Qwen4RustEngine` (`DFlash-2 K=3` + `MTP K=2` + Synthetic 2L):
//!   1. Multi-shard GGUF v3 header parse (~4 ms) + 248k-vocab BPE tokenizer load (~150 ms)
//!   2. Shared persistent GPU slots & deduplicated `file_binding`s across ALL graphs:
//!        - 18 Multi-bank Exclusive MoE slabs (`AMD:0` ReBAR XOR `AMD:1` cached `USERPTR` + THP)
//!        - Per-layer coherent `moe_slot_map_*`, `moe_route_log_*`, `moe_prefill_log_*`
//!        - DFlash-2 `q8` weights (`dflash_weights.bin`) + 242.5 MiB zero-copy safetensors codebooks (`AMD:0:host`)
//!        - Persistent DFlash-2 KV cache (`df_cache_k/v_{0..4}`, `df_cache_pos = -1_000_000`)
//!   3. Live Multi-Bank `ExclusiveMoECache` ReBAR + Batched SDMA6 Swap Controller (`moe_hr -> 75-80%+`)
//!   4. Honest Lossless Stochastic Verification (`T=1.0, p=0.95, k=20`, SGLang `block_verification=True`,
//!      Sun et al. NeurIPS 2024 Algorithm 2) + Greedy Mode!

#![allow(dead_code)]

use crate::kfd::{AllocKind, KfdBuffer, KfdRuntime, Sdma6Builder};
use crate::exl3::{Exl3TokenEmbedTable, MoeExpertLoadJob};
use crate::manifest::{EngineManifest, Manifest, ManifestOp, MoeBankSpec, SharedSlotSpec};
use crate::moe_cache::{ExclusiveCacheConfig, ExclusiveMoECache};
use crate::pld::{verify_pld_point_mass_sparse, verify_tree_deterministic_pld_sparse, PldBuiltTree, PldIndex};
use crate::ple::{compute_ple_row_ids, PlePreadCache};
use crate::tree::{
    choose_next_tree_draft_mode, compute_ple_tree_rows, ddtree_packed_i32_len, encode_commit_meta_u32,
    pack_commit_meta, unpack_ddtree_packed, verify_tree_stochastic_sparse, DecodeMode,
};
use crate::runner::{hash_bytes_128, is_poolable_vram_scratch, measure_manifest_vram_scratch, AotGraphRunner, ModelWeights, SharedGraphMemory};
use crate::tokenizer::{Qwen4Tokenizer, StreamUtf8Decoder};
use std::collections::BTreeMap;
use crate::weights::RebarSlotCopier;
use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct GenerateConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: u64,
    pub block_verification: bool,
    pub max_moe_swaps_per_step: usize,
    pub stop_ids: Vec<u32>,
    pub dynamic_k_choices: Option<Vec<usize>>,
    pub dynamic_k_thresholds: Option<Vec<f64>>,
    pub dynamic_k_streak: usize,
    pub profile_verify: bool,
    pub profile_draft: bool,
    pub profile_prefill: bool,
    pub tree_verify_modes: Option<Vec<usize>>,
    pub pld_enabled: bool,
    pub pld_ngram: usize,
    pub pld_min_ngram: usize,
    pub pld_confirmed_3gram: bool,
    pub pld_k7_min_mlen: usize,
    pub adaptive_moe_swaps: bool,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            seed: 42,
            block_verification: true,
            max_moe_swaps_per_step: 4,
            stop_ids: Vec::new(),
            dynamic_k_choices: None,
            dynamic_k_thresholds: None,
            dynamic_k_streak: 0,
            profile_verify: false,
            profile_draft: false,
            profile_prefill: false,
            tree_verify_modes: None,
            pld_enabled: false,
            pld_ngram: 5,
            pld_min_ngram: 0,
            pld_confirmed_3gram: false,
            pld_k7_min_mlen: 5,
            adaptive_moe_swaps: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub prefill_tokens: usize,
    pub generated_tokens: usize,
    pub rounds: usize,
    pub load_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub rewind_ms: f64,
    pub ple_prefill_us: f64,
    pub ple_us: f64,
    pub ple_hit_rate: f64,
    pub moe_us: f64,
    pub moe_swaps: usize,
    pub moe_hit_rate: f64,
    pub tok_per_s: f64,
    pub accept_per_round: f64,
    pub accept_hist: Vec<usize>,
    pub k_hist: BTreeMap<usize, usize>,
    pub pld_rounds: usize,
    pub pld_acc: usize,
    pub hit_stop: bool,
    pub text: String,
    pub token_ids: Vec<u32>,
}

// ---------------------------------------------------------------------------
// Deterministic Xoshiro256++ PRNG + Exact Lossless Block Verification
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SamplerRng {
    s: [u64; 4],
}

impl SamplerRng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_sm = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self { s: [next_sm(), next_sm(), next_sm(), next_sm()] }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let res = (self.s[0].wrapping_add(self.s[3])).rotate_left(23).wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    /// Exact open-interval uniform in `(0, 1)` matching Python `(rng.getrandbits(24) + 0.5) / (1 << 24)`.
    #[inline]
    pub fn next_u24_f64(&mut self) -> f64 {
        (((self.next_u64() >> 40) as f64) + 0.5) / 16_777_216.0
    }
}

/// Exact port of `dflash2_qwen4.py:verify_stochastic_sparse`:
/// - `block_verification = true`: Sun et al. (NeurIPS 2024, arXiv:2403.10444) Algorithm 2
///   (exact match to SGLang `--speculative-use-block-verification`).
/// - `block_verification = false`: classic Leviathan/Chen token-by-token rejection sampling.
pub fn verify_stochastic_sparse(
    draft_tokens: &[i32],
    candidate_ids: &[Vec<i32>],
    q_rows: &[Vec<f32>],
    target_ids: &[Vec<i32>],
    target_probs: &[Vec<f32>],
    u_accept: &[f64],
    u_final: f64,
    block_verification: bool,
) -> (usize, i32) {
    let k = draft_tokens.len();
    debug_assert_eq!(target_ids.len(), k + 1);
    debug_assert_eq!(target_probs.len(), k + 1);

    let p_maps: Vec<HashMap<i32, f64>> = target_ids
        .iter()
        .zip(target_probs.iter())
        .map(|(ids, ps)| {
            let mut m = HashMap::with_capacity(ids.len());
            for (&id, &p) in ids.iter().zip(ps.iter()) {
                m.insert(id, p as f64);
            }
            m
        })
        .collect();
    let q_maps: Vec<HashMap<i32, f64>> = candidate_ids
        .iter()
        .zip(q_rows.iter())
        .map(|(ids, qs)| {
            let mut m = HashMap::with_capacity(ids.len());
            for (&id, &q) in ids.iter().zip(qs.iter()) {
                m.insert(id, q as f64);
            }
            m
        })
        .collect();

    let sample_residual = |slot: usize, scale: f64, use_pure_p: bool| -> i32 {
        let tids = &target_ids[slot];
        let tps = &target_probs[slot];
        let mut items: Vec<(i32, f64)> = Vec::with_capacity(tids.len());
        if use_pure_p {
            for (&tid, &pv) in tids.iter().zip(tps.iter()) {
                if pv > 0.0 {
                    items.push((tid, pv as f64));
                }
            }
        } else {
            let qm = &q_maps[slot];
            for (&tid, &pv) in tids.iter().zip(tps.iter()) {
                let qv = qm.get(&tid).copied().unwrap_or(0.0);
                let val = scale * (pv as f64) - qv;
                if val > 0.0 {
                    items.push((tid, val));
                }
            }
        }
        if items.is_empty() {
            for (&tid, &pv) in tids.iter().zip(tps.iter()) {
                items.push((tid, pv as f64));
            }
        }
        if items.is_empty() {
            return 0;
        }
        let total: f64 = items.iter().map(|&(_, v)| v).sum();
        if total <= 0.0 {
            return items[0].0;
        }
        let thresh = u_final * total;
        let mut acc = 0.0f64;
        for &(tid, v) in &items {
            acc += v;
            if acc > thresh {
                return tid;
            }
        }
        items.last().unwrap().0
    };

    if block_verification {
        let mut prefix_prob = 1.0f64;
        let mut prefix_probs = Vec::with_capacity(k);
        for step in 0..k {
            let tok = draft_tokens[step];
            let pv = p_maps[step].get(&tok).copied().unwrap_or(0.0);
            let qv = q_maps[step].get(&tok).copied().unwrap_or(0.0);
            if qv > 0.0 && qv <= 1.0 {
                prefix_prob = (prefix_prob * pv / qv).min(1.0);
            } else {
                prefix_prob = 0.0;
            }
            prefix_probs.push(prefix_prob);
        }

        let mut n_accepted = 0usize;
        let mut residual_scale = 1.0f64;
        for step in (1..=k).rev() {
            let r_i = prefix_probs[step - 1];
            let coin = u_accept[step - 1];
            if coin < r_i {
                let mut accept_prob = r_i;
                if step < k && r_i > 0.0 && r_i < 1.0 {
                    let qm = &q_maps[step];
                    let mut res_mass = 0.0f64;
                    for (&tid, &pv) in &p_maps[step] {
                        let qv = qm.get(&tid).copied().unwrap_or(0.0);
                        let diff = r_i * pv - qv;
                        if diff > 0.0 {
                            res_mass += diff;
                        }
                    }
                    let denom = res_mass + 1.0 - r_i;
                    accept_prob = if denom > 0.0 { res_mass / denom } else { 0.0 };
                }
                if coin < accept_prob {
                    n_accepted = step;
                    residual_scale = r_i;
                    break;
                }
            }
        }
        let bonus = sample_residual(n_accepted, residual_scale, n_accepted == k);
        return (n_accepted, bonus);
    }

    let mut n_accepted = 0usize;
    for step in 0..k {
        let tok = draft_tokens[step];
        let pv = p_maps[step].get(&tok).copied().unwrap_or(0.0);
        let qv = q_maps[step].get(&tok).copied().unwrap_or(0.0);
        if qv > 0.0 && qv <= 1.0 && u_accept[step] * qv < pv {
            n_accepted += 1;
        } else {
            break;
        }
    }
    let bonus = sample_residual(n_accepted, 1.0, n_accepted == k);
    (n_accepted, bonus)
}

/// Explicitly write back and invalidate dirty CPU L1/L2/L3 cache lines for a
/// freshly written `moe_ram_bank` expert range so non-snooping `AMD:1` APU
/// (`HostUserptr`) never observes torn/stale DRAM after a CPU swap burst.
#[inline]
unsafe fn flush_cpu_cache_lines(ptr: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let start = (ptr as usize) & !63usize;
        let end = (ptr as usize).saturating_add(len);
        let mut addr = start;
        while addr < end {
            core::arch::x86_64::_mm_clflush(addr as *const u8);
            addr += 64;
        }
        core::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ptr, len);
        fence(Ordering::SeqCst);
    }
}

/// Convert `rdna3_compact_topk_topp_sample` `(N, 2, M)` packed f32 output into
/// sparse `(ids, probs, nan_slot_mask)` where bit `s` of `nan_slot_mask` is set
/// whenever slot `s` produced empty/NaN probabilities (`i0 == -1` or no finite
/// positive entries).
pub fn unpack_rdna3_qpacked(
    raw_f32: &[f32],
    n_slots: usize,
    compact_m: usize,
) -> (Vec<Vec<i32>>, Vec<Vec<f32>>, u32) {
    let mut t_ids = Vec::with_capacity(n_slots);
    let mut t_probs = Vec::with_capacity(n_slots);
    let mut nan_slot_mask = 0u32;
    let stride = 2 * compact_m;
    for s in 0..n_slots {
        let base = s * stride;
        let ps = &raw_f32[base..base + compact_m];
        let ids = &raw_f32[base + compact_m..base + 2 * compact_m];
        let mut r_ids = Vec::with_capacity(compact_m);
        let mut r_ps = Vec::with_capacity(compact_m);
        for (&pv, &iv) in ps.iter().zip(ids.iter()) {
            if pv.is_finite() && pv > 0.0 && iv.is_finite() && iv >= 0.0 {
                r_ids.push(iv as i32);
                r_ps.push(pv);
            }
        }
        if r_ids.is_empty() {
            if s < 32 {
                nan_slot_mask |= 1u32 << s;
            }
            let fallback_id = if !ids.is_empty() && ids[0].is_finite() && ids[0] >= 0.0 {
                ids[0] as i32
            } else {
                0
            };
            let p0 = ps.first().copied().unwrap_or(f32::NAN);
            let i0 = ids.first().copied().unwrap_or(f32::NAN);
            eprintln!(
                "[qwen4-rs WARN] unpack_rdna3_qpacked slot {} had empty/NaN probs (p0={}, i0={}) -> fallback tok={}",
                s, p0, i0, fallback_id
            );
            r_ids.push(fallback_id);
            r_ps.push(1.0);
        }
        t_ids.push(r_ids);
        t_probs.push(r_ps);
    }
    (t_ids, t_probs, nan_slot_mask)
}

/// Sample first token from full `[vocab_size]` f32 logits (exact greedy if `T <= 0`, top-k + top-p if `T > 0`).
/// Parse a comma-separated list of per-transition dynamic-K confidence thresholds,
/// e.g. `"0.35"` (broadcast to all transitions) or `"0.35,0.65"` (`3->5` @ 0.35, `5->7` @ 0.65).
pub fn parse_dynamic_k_thresholds(spec: &str) -> Result<Vec<f64>, String> {
    let ts: Vec<f64> = spec
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            let v = s.trim().parse::<f64>().map_err(|e| format!("invalid threshold '{}': {}", s, e))?;
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("dynamic-k threshold {} out of [0.0, 1.0]", v));
            }
            Ok(v)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if ts.is_empty() {
        return Err("empty dynamic-k threshold list".to_string());
    }
    Ok(ts)
}

/// Parse `--dynamic-k` CLI spec:
/// - `"3,5,7"` -> `(vec![3, 5, 7], None)`
/// - `"3,5,7@0.35"` -> `(vec![3, 5, 7], Some(vec![0.35]))`
/// - `"3,5,7@0.35,0.65"` -> `(vec![3, 5, 7], Some(vec![0.35, 0.65]))`
pub fn parse_dynamic_k_spec(spec: &str) -> Result<(Vec<usize>, Option<Vec<f64>>), String> {
    let (k_part, t_part) = match spec.split_once('@') {
        Some((kp, tp)) => (kp, Some(tp)),
        None => (spec, None),
    };
    let mut ks: Vec<usize> = k_part
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>().map_err(|e| format!("invalid K '{}': {}", s, e)))
        .collect::<Result<Vec<_>, _>>()?;
    ks.retain(|&k| k > 0);
    ks.sort_unstable();
    ks.dedup();
    if ks.is_empty() {
        return Err(format!("empty K choices in '{}'", spec));
    }
    let ts = match t_part {
        Some(tp) => Some(parse_dynamic_k_thresholds(tp)?),
        None => None,
    };
    Ok((ks, ts))
}

/// 100% lossless per-transition confidence-gated dynamic-K selection.
/// Walks sorted `valid` tiers ascending (`valid[0] -> valid[1] -> ...`):
/// at transition `step_idx` (`k_cur -> k_next`), checks `prod_{i < k_cur} q(d_i | d_{<i}) >= thresholds[step_idx]`
/// (clamping to `thresholds.last()` if fewer thresholds than transitions are given).
/// Strictly adapted to the filtration F_{k_cur - 1} (never inspects `d_{>= k_cur}`) -> 100.00% lossless!
pub fn choose_dynamic_k_multi(
    k_choices: &[usize],
    draft_ids: &[i32],
    cand_ids: &[Vec<i32>],
    q_rows: &[Vec<f32>],
    thresholds: &[f64],
    max_allowed: Option<usize>,
) -> (usize, f64) {
    if k_choices.is_empty() {
        return (draft_ids.len().max(1), 0.0);
    }
    let lim = match max_allowed {
        Some(m) => draft_ids.len().min(m),
        None => draft_ids.len(),
    };
    let valid: Vec<usize> = k_choices.iter().copied().filter(|&k| k <= lim && k > 0).collect();
    if valid.is_empty() {
        return (lim.max(1), 0.0);
    }
    let k_hi = *valid.last().unwrap();
    let mut q_chosen = Vec::with_capacity(k_hi);
    for i in 0..k_hi {
        let tok = draft_ids[i];
        let mut qi = 0.0f64;
        if let (Some(cands), Some(qs)) = (cand_ids.get(i), q_rows.get(i)) {
            for (&cid, &qv) in cands.iter().zip(qs.iter()) {
                if cid == tok {
                    qi = qv as f64;
                    break;
                }
            }
        }
        q_chosen.push(qi);
    }
    let mut k_sel = valid[0];
    let mut prefix_conf = 1.0f64;
    for &qi in &q_chosen[..k_sel] {
        prefix_conf *= qi;
    }
    let conf_lo = prefix_conf;
    for (step_idx, &k_next) in valid[1..].iter().enumerate() {
        let step_thresh = thresholds
            .get(step_idx)
            .copied()
            .or_else(|| thresholds.last().copied())
            .unwrap_or(0.35);
        if prefix_conf >= step_thresh {
            for &qi in &q_chosen[k_sel..k_next] {
                prefix_conf *= qi;
            }
            k_sel = k_next;
        } else {
            break;
        }
    }
    (k_sel, conf_lo)
}

/// Convenience wrapper for a single uniform confidence threshold across all transitions.
pub fn choose_dynamic_k(
    k_choices: &[usize],
    draft_ids: &[i32],
    cand_ids: &[Vec<i32>],
    q_rows: &[Vec<f32>],
    thresh: f64,
    max_allowed: Option<usize>,
) -> (usize, f64) {
    choose_dynamic_k_multi(k_choices, draft_ids, cand_ids, q_rows, &[thresh], max_allowed)
}

/// 100% lossless staged pre-draft K selector (depends ONLY on previous round's committed `prev_n_acc` and `max_allowed`).
/// - `streak == 0`: always draft `k_max` within `max_allowed` (pure per-transition confidence gating in `choose_dynamic_k_multi`).
/// - `streak > 0` (e.g. `2` or `3`): staged staircase across sorted `k_choices` (e.g. `[3, 5, 7]`):
///   - `prev_n_acc < streak` -> `valid[0]` (`3`, saves ~1.14 ms/rnd on uncertain rounds!)
///   - `streak <= prev_n_acc < valid[1]` -> `valid[1]` (`5`, saves ~0.58 ms/rnd vs `draft_k7`, unlocks `K=5`; partial miss on `K=7` steps down to `5`!)
///   - `prev_n_acc >= valid[idx - 1]` for `idx >= 2` (e.g. `prev_n_acc >= 5` = FULL accept on `K=5` or `>= 5` on `K=7`!) -> `valid[idx]` (`7`)!
pub fn choose_next_draft_k(
    k_choices: &[usize],
    streak: usize,
    prev_n_acc: usize,
    max_allowed: usize,
) -> usize {
    let valid: Vec<usize> = k_choices
        .iter()
        .copied()
        .filter(|&k| k <= max_allowed && k > 0)
        .collect();
    if valid.is_empty() {
        return k_choices.first().copied().unwrap_or(1);
    }
    if streak == 0 || valid.len() == 1 {
        return *valid.last().unwrap();
    }
    let mut sel = valid[0];
    for (idx, &kv) in valid.iter().enumerate().skip(1) {
        let req = if idx == 1 { streak } else { valid[idx - 1] };
        if prev_n_acc >= req {
            sel = kv;
        } else {
            break;
        }
    }
    sel
}

/// Decide `(use_sparse, use_tail, n_toks)` for the next prefill chunk starting at `p_pos`.
/// - Splits cleanly at `qsa_thresh` when straddling dense -> sparse QSA.
/// - Whenever `tail_chunk_size > 0` and `rem_in_mode <= tail_chunk_size` (and the matching dense/sparse
///   tail runner is loaded), dispatches the fast tail graph (`prefill_tail[_sparse]` + `commit_prefill_tail`),
///   accelerating both short multi-turn prompts AND the final remainder of long prompts!
pub fn choose_prefill_chunk(
    p_pos: usize,
    prompt_len: usize,
    dense_chunk: usize,
    sparse_chunk: usize,
    qsa_thresh: usize,
    has_sparse_pf: bool,
    tail_chunk_size: usize,
    has_tail_dense: bool,
    has_tail_sparse: bool,
) -> (bool, bool, usize) {
    let rem_total = prompt_len.saturating_sub(p_pos);
    let (use_sparse, rem_in_mode, full_chunk) = if has_sparse_pf {
        if p_pos < qsa_thresh {
            (false, rem_total.min(qsa_thresh - p_pos), dense_chunk.max(1))
        } else {
            (true, rem_total, sparse_chunk.max(1))
        }
    } else {
        (false, rem_total, dense_chunk.max(1))
    };
    let has_tail = if use_sparse { has_tail_sparse } else { has_tail_dense };
    if tail_chunk_size > 0 && has_tail && rem_in_mode > 0 && rem_in_mode <= tail_chunk_size {
        (use_sparse, true, rem_in_mode)
    } else {
        (use_sparse, false, rem_in_mode.min(full_chunk))
    }
}

/// Apply optional `min_p` filter to sparse target probability rows `(t_ids, t_probs)` in-place.
pub fn apply_min_p_sparse(t_ids: &mut [Vec<i32>], t_probs: &mut [Vec<f32>], min_p: f32) {
    if min_p <= 0.0 {
        return;
    }
    for (ids, probs) in t_ids.iter_mut().zip(t_probs.iter_mut()) {
        let p_max = probs.iter().copied().fold(0.0f32, f32::max);
        if p_max <= 0.0 {
            continue;
        }
        let cut = min_p * p_max;
        let mut new_ids = Vec::with_capacity(ids.len());
        let mut new_probs = Vec::with_capacity(probs.len());
        let mut sum = 0.0f64;
        for (&tid, &p) in ids.iter().zip(probs.iter()) {
            if p >= cut {
                new_ids.push(tid);
                new_probs.push(p);
                sum += p as f64;
            }
        }
        if !new_ids.is_empty() && sum > 0.0 {
            for p in &mut new_probs {
                *p = (*p as f64 / sum) as f32;
            }
            *ids = new_ids;
            *probs = new_probs;
        }
    }
}

pub fn sample_first_token_from_logits(
    raw_bytes: &[u8],
    vocab_size: usize,
    cfg: &GenerateConfig,
    rng: &mut SamplerRng,
) -> i32 {
    let n = (raw_bytes.len() / 4).min(vocab_size);
    if n == 0 {
        return 0;
    }
    if cfg.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for i in 0..n {
            let v = f32::from_le_bytes(raw_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }

    let eff_k = if cfg.top_k > 0 { cfg.top_k.min(256).min(n) } else { 64.min(n) };
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(eff_k + 1);
    let mut min_val = f32::NEG_INFINITY;
    for i in 0..n {
        let v = f32::from_le_bytes(raw_bytes[i * 4..i * 4 + 4].try_into().unwrap());
        if v.is_nan() {
            continue;
        }
        if top.len() < eff_k {
            top.push((i, v));
            if top.len() == eff_k {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                min_val = top.last().unwrap().1;
            }
        } else if v > min_val {
            top.pop();
            let pos = top.partition_point(|x| x.1 > v);
            top.insert(pos, (i, v));
            min_val = top.last().unwrap().1;
        }
    }
    if top.is_empty() {
        return 0;
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));

    let inv_t = 1.0f64 / (cfg.temperature as f64).max(1e-5);
    let max_l = top[0].1 as f64;
    let mut probs: Vec<(usize, f64)> = top
        .iter()
        .map(|&(id, l)| (id, ((l as f64 - max_l) * inv_t).exp()))
        .collect();
    let sum: f64 = probs.iter().map(|&(_, p)| p).sum();
    if sum <= 0.0 {
        return probs[0].0 as i32;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    if cfg.min_p > 0.0 {
        let p_max = probs[0].1;
        let cut = (cfg.min_p as f64) * p_max;
        let keep = probs.iter().take_while(|&&(_, p)| p >= cut).count().max(1);
        probs.truncate(keep);
        let psum: f64 = probs.iter().map(|&(_, p)| p).sum();
        if psum > 0.0 {
            for (_, p) in &mut probs {
                *p /= psum;
            }
        }
    }

    if cfg.top_p > 0.0 && cfg.top_p < 0.99999 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= cfg.top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let psum: f64 = probs.iter().map(|&(_, p)| p).sum();
        if psum > 0.0 {
            for (_, p) in &mut probs {
                *p /= psum;
            }
        }
    }

    let u = rng.next_u24_f64();
    let mut acc = 0.0f64;
    for &(id, p) in &probs {
        acc += p;
        if u < acc {
            return id as i32;
        }
    }
    probs.last().unwrap().0 as i32
}

// ---------------------------------------------------------------------------
// Live Multi-Bank ExclusiveMoECache SDMA6 + ReBAR Swap Controller
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PlannedBankSwap {
    pub bank_idx: usize,
    pub hot_layer: usize,
    pub hot_eid: usize,
    pub hot_ram_slot: usize,
    pub vic_layer: usize,
    pub vic_eid: usize,
    pub vic_vram_slot: usize,
}

pub struct MultiBankMoECtrl {
    pub banks: Vec<MoeBankSpec>,
    pub n_layers: usize,
    pub n_experts: usize,
    pub k_active: usize,
    pub layer_to_bank: Vec<usize>,
    pub sm_vram: Vec<Vec<i32>>,
    pub sm_ram: Vec<Vec<i32>>,
    pub vram_owner: Vec<Vec<(usize, usize)>>,
    pub ram_owner: Vec<Vec<(usize, usize)>>,
    pub fast_score: Vec<f64>,
    pub slow_score: Vec<f64>,
    pub fast_scale: f64,
    pub slow_scale: f64,
    pub hits: Vec<u32>,
    pub last_swap_step: Vec<u64>,
    pub step_count: u64,
    pub decode_sels: u64,
    pub decode_hits: u64,
    pub ema_decode_hr: Option<f64>,
    pub total_swaps: usize,
    pub max_batch: usize,
    pub max_3proj_bytes: usize,
    pub sdma_staging: Option<KfdBuffer>,
    pub sdma_sig: Option<KfdBuffer>,
    pub pending_swaps: Vec<(PlannedBankSwap, Vec<usize>)>,
}

impl MultiBankMoECtrl {
    pub fn new(
        banks: Vec<MoeBankSpec>,
        n_layers: usize,
        n_experts: usize,
        k_active: usize,
        sm_vram: Vec<Vec<i32>>,
        sm_ram: Vec<Vec<i32>>,
        vram_owner: Vec<Vec<(usize, usize)>>,
        ram_owner: Vec<Vec<(usize, usize)>>,
        sdma_staging: Option<KfdBuffer>,
        sdma_sig: Option<KfdBuffer>,
        max_batch: usize,
        max_3proj_bytes: usize,
    ) -> Self {
        let mut layer_to_bank = vec![0usize; n_layers];
        for (bi, b) in banks.iter().enumerate() {
            for &l in &b.layer_ids {
                if l < n_layers {
                    layer_to_bank[l] = bi;
                }
            }
        }
        let total = n_layers * n_experts;
        Self {
            banks,
            n_layers,
            n_experts,
            k_active,
            layer_to_bank,
            sm_vram,
            sm_ram,
            vram_owner,
            ram_owner,
            fast_score: vec![0.0; total],
            slow_score: vec![0.0; total],
            fast_scale: 1.0,
            slow_scale: 1.0,
            hits: vec![0; total],
            last_swap_step: vec![0; total],
            step_count: 0,
            decode_sels: 0,
            decode_hits: 0,
            ema_decode_hr: None,
            total_swaps: 0,
            max_batch,
            max_3proj_bytes,
            sdma_staging,
            sdma_sig,
            pending_swaps: Vec::new(),
        }
    }

    #[inline]
    fn score_of(&self, flat: usize) -> f64 {
        (self.fast_score[flat] / self.fast_scale) + 0.5 * (self.slow_score[flat] / self.slow_scale)
    }

    pub fn decay_tick(&mut self) {
        self.step_count += 1;
        self.fast_scale /= 0.92;
        self.slow_scale /= 0.992;
        if self.fast_scale > 1e15 {
            let inv = 1.0 / self.fast_scale;
            for x in &mut self.fast_score {
                *x *= inv;
            }
            self.fast_scale = 1.0;
        }
        if self.slow_scale > 1e15 {
            let inv = 1.0 / self.slow_scale;
            for x in &mut self.slow_score {
                *x *= inv;
            }
            self.slow_scale = 1.0;
        }
    }

    /// Record routed expert IDs for all layers, return planned swaps (pure CPU logic, unit-testable!).
    pub fn ingest_and_plan(
        &mut self,
        layer_routes: &[Vec<i32>],
        is_prefill: bool,
        max_promotes: usize,
    ) -> Vec<PlannedBankSwap> {
        self.ingest_and_plan_adaptive(layer_routes, is_prefill, max_promotes, false)
    }

    /// Record routed expert IDs for all layers, updating rolling per-round decode hit-rate EMA
    /// (`alpha = 0.25`) and adapting async decode swap budget (`< 0.78 -> 12`, `0.78..0.85 -> 6`,
    /// `>= 0.85 -> base_max_promotes`, clamped to `max_batch = 16`).
    pub fn ingest_and_plan_adaptive(
        &mut self,
        layer_routes: &[Vec<i32>],
        is_prefill: bool,
        base_max_promotes: usize,
        adaptive_decode: bool,
    ) -> Vec<PlannedBankSwap> {
        self.decay_tick();
        let ne = self.n_experts;
        let mut misses: Vec<(usize, usize)> = Vec::new();
        let mut miss_seen: HashSet<usize> = HashSet::new();
        let mut round_sels = 0u64;
        let mut round_hits = 0u64;

        for (l, eids) in layer_routes.iter().enumerate() {
            if l >= self.n_layers {
                break;
            }
            for &raw_e in eids {
                if raw_e < 0 || (raw_e as usize) >= ne {
                    continue;
                }
                let e = raw_e as usize;
                let flat = l * ne + e;
                self.fast_score[flat] += self.fast_scale;
                self.slow_score[flat] += self.slow_scale;
                self.hits[flat] = self.hits[flat].saturating_add(1);
                let in_vram = self.sm_vram[l][e] >= 0;
                if !is_prefill {
                    self.decode_sels += 1;
                    round_sels += 1;
                    if in_vram {
                        self.decode_hits += 1;
                        round_hits += 1;
                    }
                }
                if !in_vram && miss_seen.insert(flat) {
                    misses.push((l, e));
                }
            }
        }

        if !is_prefill && round_sels > 0 {
            let r_hr = round_hits as f64 / round_sels as f64;
            self.ema_decode_hr = Some(match self.ema_decode_hr {
                None => r_hr,
                Some(prev) => 0.25 * r_hr + 0.75 * prev,
            });
        }

        let eff_promotes = if !is_prefill {
            compute_adaptive_decode_swaps(self.ema_decode_hr, base_max_promotes, self.max_batch, adaptive_decode)
        } else {
            base_max_promotes
        };
        let budget = eff_promotes.min(self.max_batch);
        if budget == 0 || misses.is_empty() {
            return Vec::new();
        }

        // Rank RAM misses globally by descending EMA hotness
        misses.sort_by(|&(l1, e1), &(l2, e2)| {
            let s1 = self.score_of(l1 * ne + e1);
            let s2 = self.score_of(l2 * ne + e2);
            s2.total_cmp(&s1)
        });

        let mut planned: Vec<PlannedBankSwap> = Vec::with_capacity(budget);
        let mut used_vslots: HashSet<(usize, usize)> = HashSet::new();
        let cooldown = if is_prefill { 0u64 } else { 4u64 };

        for (hot_l, hot_e) in misses {
            if planned.len() >= budget {
                break;
            }
            let bi = self.layer_to_bank[hot_l];
            let hot_ram = self.sm_ram[hot_l][hot_e];
            if hot_ram < 0 {
                continue;
            }
            let hot_flat = hot_l * ne + hot_e;
            if self.last_swap_step[hot_flat] > 0 && self.step_count.saturating_sub(self.last_swap_step[hot_flat]) < 2 && !is_prefill {
                continue;
            }
            let hot_score = self.score_of(hot_flat);

            // Pick coldest VRAM victim in same quant-signature bank
            let mut best_vic: Option<(usize, usize, usize, f64, u32)> = None;
            for (vslot, &(vl, ve)) in self.vram_owner[bi].iter().enumerate() {
                if used_vslots.contains(&(bi, vslot)) {
                    continue;
                }
                let vflat = vl * ne + ve;
                if self.last_swap_step[vflat] > 0
                    && self.step_count.saturating_sub(self.last_swap_step[vflat]) < cooldown
                {
                    continue;
                }
                let vs = self.score_of(vflat);
                let vh = self.hits[vflat];
                let better = match best_vic {
                    None => true,
                    Some((_, _, _, bs, bh)) => (vh == 0 && bh > 0) || (vh == bh && vs < bs) || vs < bs,
                };
                if better {
                    best_vic = Some((vslot, vl, ve, vs, vh));
                    if vh == 0 && vs == 0.0 {
                        break; // Instant cold untouched victim!
                    }
                }
            }

            if let Some((vslot, vl, ve, vs, vh)) = best_vic {
                if is_prefill || vh == 0 || hot_score > vs * 1.10 {
                    used_vslots.insert((bi, vslot));
                    planned.push(PlannedBankSwap {
                        bank_idx: bi,
                        hot_layer: hot_l,
                        hot_eid: hot_e,
                        hot_ram_slot: hot_ram as usize,
                        vic_layer: vl,
                        vic_eid: ve,
                        vic_vram_slot: vslot,
                    });
                }
            }
        }
        planned
    }

    /// Plan up to `max_promotes` swaps across ALL globally hottest RAM experts seen so far
    /// (used at the end of cold Turn-0 prefill so ALL chunks' hot experts promote immediately!).
    pub fn plan_global_warmup_swaps(&mut self, max_promotes: usize) -> Vec<PlannedBankSwap> {
        let budget = max_promotes.min(self.max_batch);
        if budget == 0 {
            return Vec::new();
        }
        let ne = self.n_experts;
        let mut candidates: Vec<(usize, usize, f64)> = Vec::new();
        for l in 0..self.n_layers {
            for e in 0..ne {
                if self.sm_vram[l][e] < 0 && self.sm_ram[l][e] >= 0 {
                    let flat = l * ne + e;
                    if self.hits[flat] > 0 {
                        candidates.push((l, e, self.score_of(flat)));
                    }
                }
            }
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        candidates.sort_by(|a, b| b.2.total_cmp(&a.2));

        let mut planned: Vec<PlannedBankSwap> = Vec::with_capacity(budget);
        let mut used_vslots: HashSet<(usize, usize)> = HashSet::new();
        for (hot_l, hot_e, hot_score) in candidates {
            if planned.len() >= budget {
                break;
            }
            let bi = self.layer_to_bank[hot_l];
            let hot_ram = self.sm_ram[hot_l][hot_e];
            if hot_ram < 0 {
                continue;
            }
            let mut best_vic: Option<(usize, usize, usize, f64, u32)> = None;
            for (vslot, &(vl, ve)) in self.vram_owner[bi].iter().enumerate() {
                if used_vslots.contains(&(bi, vslot)) {
                    continue;
                }
                let vflat = vl * ne + ve;
                let vs = self.score_of(vflat);
                let vh = self.hits[vflat];
                let better = match best_vic {
                    None => true,
                    Some((_, _, _, bs, bh)) => (vh == 0 && bh > 0) || (vh == bh && vs < bs) || vs < bs,
                };
                if better {
                    best_vic = Some((vslot, vl, ve, vs, vh));
                    if vh == 0 && vs == 0.0 {
                        break;
                    }
                }
            }
            if let Some((vslot, vl, ve, vs, vh)) = best_vic {
                if vh == 0 || hot_score > vs * 1.15 {
                    used_vslots.insert((bi, vslot));
                    planned.push(PlannedBankSwap {
                        bank_idx: bi,
                        hot_layer: hot_l,
                        hot_eid: hot_e,
                        hot_ram_slot: hot_ram as usize,
                        vic_layer: vl,
                        vic_eid: ve,
                        vic_vram_slot: vslot,
                    });
                }
            }
        }
        planned
    }

    pub fn commit_in_memory(&mut self, sw: &PlannedBankSwap) {
        let bi = sw.bank_idx;
        let ne = self.n_experts;
        self.sm_vram[sw.vic_layer][sw.vic_eid] = -1;
        self.sm_ram[sw.vic_layer][sw.vic_eid] = sw.hot_ram_slot as i32;
        self.sm_vram[sw.hot_layer][sw.hot_eid] = sw.vic_vram_slot as i32;
        self.sm_ram[sw.hot_layer][sw.hot_eid] = -1;
        self.vram_owner[bi][sw.vic_vram_slot] = (sw.hot_layer, sw.hot_eid);
        if sw.hot_ram_slot < self.ram_owner[bi].len() {
            self.ram_owner[bi][sw.hot_ram_slot] = (sw.vic_layer, sw.vic_eid);
        }
        self.last_swap_step[sw.hot_layer * ne + sw.hot_eid] = self.step_count;
        self.last_swap_step[sw.vic_layer * ne + sw.vic_eid] = self.step_count;
        self.total_swaps += 1;
    }

    pub fn decode_hit_rate(&self) -> f64 {
        if self.decode_sels == 0 {
            0.0
        } else {
            self.decode_hits as f64 / self.decode_sels as f64
        }
    }

    pub fn reset_telemetry(&mut self) {
        self.decode_sels = 0;
        self.decode_hits = 0;
        self.ema_decode_hr = None;
        self.total_swaps = 0;
    }
}

/// PP-friendly scaled post-prefill global MoE warmup budget:
/// - Cold Turn #1 (`eff_start_pos == 0`): `480` swaps (`~105 ms` once -> jumps cold `moe_hr`!).
/// - Incremental turn (`eff_start_pos > 0`): `(new_prefill_tokens / 12).clamp(16, 320)`.
pub fn compute_post_prefill_warmup_budget(
    eff_start_pos: usize,
    new_prefill_tokens: usize,
    base_swaps: usize,
    adaptive: bool,
) -> usize {
    if base_swaps == 0 {
        return 0;
    }
    if !adaptive {
        return if eff_start_pos == 0 { 64 } else { 16 };
    }
    if eff_start_pos == 0 {
        480
    } else {
        (new_prefill_tokens / 12).clamp(16, 320)
    }
}

/// Zero-spike adaptive async decode MoE swap budget:
/// - Capped at `2` swaps/rnd max when adaptive (eliminates 4-swap PCIe contention while keeping
///   steady-state at `base_swaps` = 2 so `moe_hr` stays >= 88%!).
pub fn compute_adaptive_decode_swaps(
    _ema_hr: Option<f64>,
    base_swaps: usize,
    max_batch: usize,
    adaptive: bool,
) -> usize {
    if base_swaps == 0 {
        return 0;
    }
    if !adaptive {
        return base_swaps.min(max_batch);
    }
    base_swaps.min(2).min(max_batch)
}

// ---------------------------------------------------------------------------
// Qwen4RustEngine
// ---------------------------------------------------------------------------

pub struct KBundleRunners {
    pub n_draft: usize,
    pub draft_runner: AotGraphRunner,
    pub draft_greedy_runner: Option<AotGraphRunner>,
    pub verify_runner: AotGraphRunner,
    pub verify_sparse_runner: Option<AotGraphRunner>,
    pub verify_greedy_runner: Option<AotGraphRunner>,
    pub verify_greedy_sparse_runner: Option<AotGraphRunner>,
    pub commit_decode_runner: Option<AotGraphRunner>,
    pub rewind_runners: HashMap<usize, AotGraphRunner>,
}

/// Complete per-T DDTree runner bundle (e.g., `T=6` with `K=5`, `T=8` with `K=7`).
pub struct TreeBundleRunners {
    pub t_tree: usize,
    pub verify_k: usize,
    pub draft_tree_runner: AotGraphRunner,
    pub verify_tree_runner: AotGraphRunner,
    pub verify_tree_sparse_runner: Option<AotGraphRunner>,
    pub commit_leaf_runner: AotGraphRunner,
    pub commit_leaf_sparse_runner: Option<AotGraphRunner>,
    pub commit_decode_tree_runner: AotGraphRunner,
    pub u_slot: String,
    pub out_slot: String,
    pub meta_slot: String,
    pub commit_meta_slot: String,
}

/// Per-swap raw copy descriptor executed asynchronously on `MoESwapWorker` while `AMD:0 Compute`
/// runs `rewind + commit_decode + draft` and main thread runs `stage_ple_rows`!
pub struct SwapCopyDesc {
    /// Per-projection `(ram_ptr, vram_ptr, stg_ptr, expert_bytes)`.
    pub projs: Vec<(usize, usize, usize, usize)>,
    /// Up to 6 coherent `(slot_map_entry_ptr, new_i32_val)` updates.
    pub slot_writes: Vec<(usize, i32)>,
}

/// Asynchronous background job: wait for `AMD:0 SDMA:0` VRAM->staging completion signal,
/// execute ReBAR promote (`RAM -> VRAM`) + `staging -> RAM` copy, flip coherent `moe_slot_map_*`,
/// and issue `fence(SeqCst)` — 100% overlapped with `draft` + `PLE`!
pub struct MoeSwapJob {
    /// HostUncachedGtt SDMA6 completion signal pointer (`*const u64`), or `0` if pre-signaled.
    pub sig_ptr: usize,
    pub timeout_ms: u64,
    pub swaps: Vec<SwapCopyDesc>,
}

struct MoeWorkerState {
    generation: u64,
    shutdown: bool,
    job: Option<MoeSwapJob>,
    last_swaps: usize,
    last_bg_ns: u128,
    last_err: Option<String>,
}

struct MoeWorkerShared {
    done: std::sync::atomic::AtomicBool,
    state: std::sync::Mutex<MoeWorkerState>,
    cv_work: std::sync::Condvar,
    cv_done: std::sync::Condvar,
}

/// Persistent 1-thread background worker overlapping MoE SDMA wait + ReBAR promote + RAM writeback
/// + coherent `slot_map` flip with `DFlash-2 draft` (~2.3 ms) and `PLE` staging (~0.4 ms)!
pub struct MoESwapWorker {
    shared: std::sync::Arc<MoeWorkerShared>,
    handle: Option<std::thread::JoinHandle<()>>,
    inflight: bool,
}

impl MoESwapWorker {
    pub fn new() -> Self {
        use std::sync::atomic::AtomicBool;
        use std::sync::{Arc, Condvar, Mutex};
        let shared = Arc::new(MoeWorkerShared {
            done: AtomicBool::new(true),
            state: Mutex::new(MoeWorkerState {
                generation: 0,
                shutdown: false,
                job: None,
                last_swaps: 0,
                last_bg_ns: 0,
                last_err: None,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });
        let sh = Arc::clone(&shared);
        let handle = std::thread::spawn(move || {
            let mut seen_gen = 0u64;
            loop {
                let job = {
                    let mut st = sh.state.lock().unwrap();
                    while !st.shutdown && st.generation == seen_gen {
                        st = sh.cv_work.wait(st).unwrap();
                    }
                    if st.shutdown {
                        return;
                    }
                    seen_gen = st.generation;
                    match st.job.take() {
                        Some(j) => j,
                        None => continue,
                    }
                };

                let t_bg = Instant::now();
                let mut err: Option<String> = None;
                let n_swaps = job.swaps.len();

                // 1. Wait for AMD:0 SDMA:0 VRAM->staging completion signal (pure userspace poll!)
                if job.sig_ptr != 0 {
                    let sig_p = job.sig_ptr as *const u64;
                    let timeout = Duration::from_millis(job.timeout_ms.max(100));
                    let mut spins: u32 = 0;
                    loop {
                        let cur = unsafe { std::ptr::read_volatile(sig_p) };
                        if cur >= 1 {
                            fence(Ordering::Acquire);
                            break;
                        }
                        spins = spins.wrapping_add(1);
                        if (spins & 0xfff) == 0 && t_bg.elapsed() >= timeout {
                            err = Some(format!(
                                "MoESwapWorker timeout waiting for SDMA6 signal >= 1 (got {}) after {} ms",
                                cur, job.timeout_ms
                            ));
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }

                // 2. Execute ReBAR promote (RAM -> VRAM), staging -> RAM writeback, and atomic XOR slot_map flip!
                if err.is_none() {
                    for sw in &job.swaps {
                        for &(rb_ptr, vb_ptr, stg_ptr, eb) in &sw.projs {
                            unsafe {
                                std::ptr::copy_nonoverlapping(rb_ptr as *const u8, vb_ptr as *mut u8, eb);
                                crate::kfd::wc_sfence();
                                std::ptr::copy_nonoverlapping(stg_ptr as *const u8, rb_ptr as *mut u8, eb);
                                flush_cpu_cache_lines(rb_ptr as *const u8, eb);
                            }
                        }
                        for &(sm_ptr, val) in &sw.slot_writes {
                            unsafe {
                                std::ptr::write_volatile(sm_ptr as *mut i32, val);
                            }
                        }
                    }
                    crate::kfd::wc_sfence();
                    fence(Ordering::SeqCst);
                }

                let bg_ns = t_bg.elapsed().as_nanos();
                {
                    let mut st = sh.state.lock().unwrap();
                    st.last_swaps = if err.is_none() { n_swaps } else { 0 };
                    st.last_bg_ns = bg_ns;
                    st.last_err = err;
                    sh.done.store(true, Ordering::Release);
                    sh.cv_done.notify_one();
                }
            }
        });
        Self {
            shared,
            handle: Some(handle),
            inflight: false,
        }
    }

    pub fn submit(&mut self, job: MoeSwapJob) -> Result<(), String> {
        if self.inflight {
            let _ = self.join()?;
        }
        let mut st = self.shared.state.lock().unwrap();
        st.last_err = None;
        st.last_swaps = 0;
        st.last_bg_ns = 0;
        st.job = Some(job);
        st.generation += 1;
        self.shared.done.store(false, Ordering::Release);
        self.shared.cv_work.notify_one();
        self.inflight = true;
        Ok(())
    }

    /// Ensure any in-flight background MoE swap has finished (returns `(n_swaps, exposed_wait_ns, bg_ns)`).
    /// Lock-free fast path (`< 50 ns`) when the background swap already completed during `draft + ple`!
    pub fn join(&mut self) -> Result<(usize, u128, u128), String> {
        if !self.inflight {
            return Ok((0, 0, 0));
        }
        let t_w = Instant::now();
        if !self.shared.done.load(Ordering::Acquire) {
            let mut st = self.shared.state.lock().unwrap();
            while !self.shared.done.load(Ordering::Acquire) {
                st = self.shared.cv_done.wait(st).unwrap();
            }
        }
        let wait_ns = t_w.elapsed().as_nanos();
        self.inflight = false;
        let mut st = self.shared.state.lock().unwrap();
        let err = st.last_err.take();
        let n = st.last_swaps;
        let bg = st.last_bg_ns;
        drop(st);
        if let Some(e) = err {
            return Err(e);
        }
        Ok((n, wait_ns, bg))
    }

    #[inline]
    pub fn is_inflight(&self) -> bool {
        self.inflight
    }
}

impl Drop for MoESwapWorker {
    fn drop(&mut self) {
        let _ = self.join();
        {
            let mut st = self.shared.state.lock().unwrap();
            st.shutdown = true;
            self.shared.cv_work.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct Qwen4RustEngine {
    pub em: EngineManifest,
    pub rt: KfdRuntime,
    pub weights: ModelWeights,
    pub exl3_embed: Option<Exl3TokenEmbedTable>,
    pub tokenizer: Qwen4Tokenizer,
    pub ple_cache: Option<PlePreadCache>,
    pub moe_cache: Option<ExclusiveMoECache>,
    pub multi_moe: Option<MultiBankMoECtrl>,
    pub moe_worker: Option<MoESwapWorker>,
    pub shared_slots: HashMap<String, KfdBuffer>,
    pub _shared_pool: SharedGraphMemory,
    pub sdma_evict_staging: Option<KfdBuffer>,
    pub sdma_evict_sig: Option<KfdBuffer>,
    pub prefill_runner: Option<AotGraphRunner>,
    pub prefill_sparse_runner: Option<AotGraphRunner>,
    pub prefill_tail_runner: Option<AotGraphRunner>,
    pub prefill_tail_sparse_runner: Option<AotGraphRunner>,
    pub project_last_runner: Option<AotGraphRunner>,
    pub commit_prefill_runner: Option<AotGraphRunner>,
    pub commit_prefill_sparse_runner: Option<AotGraphRunner>,
    pub commit_prefill_tail_runner: Option<AotGraphRunner>,
    /// Optional `v6`/`v7` DDTree lossless tree-verify bundles keyed by `T` (e.g., `6` and `8`, `0.00 MiB` extra scratch VRAM).
    pub tree_bundles: HashMap<usize, TreeBundleRunners>,
    /// DFlash-2 per-K runners (`k_bundles`, e.g., K=3 and K=5).
    pub k_bundles: HashMap<usize, KBundleRunners>,
    /// Legacy / MTP runners (unused when `drafter == "dflash2"`).
    pub draft_runners: HashMap<usize, AotGraphRunner>,
    pub verify_runner: Option<AotGraphRunner>,
    pub rewind_runners: HashMap<usize, AotGraphRunner>,
    /// Exact token prefix currently committed in trunk KV/GDN/PLE and DFlash-2 KV.
    pub cached_ids: Vec<u32>,
    pub pld_index: Option<PldIndex>,
    pub load_ms: f64,
}

/// Canonical alias group key for mutually-exclusive per-tier decode rollback & verify-aux slots.
/// Only one active verify/rewind/commit_leaf tier executes per round, and round `t+1`'s verify
/// NEVER begins until round `t`'s rewind/commit_leaf + commit_decode have completed on the in-order
/// `AMD:0 COMPUTE:0` queue — so sharing one max-sized backing buffer per group is 100% race-free!
pub fn canonical_rollback_alias_key(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("gdn_rb_") {
        if rest.starts_with("saved_S_") {
            return None;
        }
        if let Some(after_k) = rest.strip_prefix('k') {
            if let Some(idx) = after_k.find("_saved_") {
                if !after_k[..idx].is_empty() && after_k[..idx].chars().all(|c| c.is_ascii_digit()) {
                    return Some(format!("gdn_rb{}", &after_k[idx..]));
                }
            }
        }
        if rest.starts_with("saved_") {
            return Some(name.to_string());
        }
    }
    if let Some(rest) = name.strip_prefix("ple_rb_") {
        if let Some(after_k) = rest.strip_prefix('k') {
            if let Some(idx) = after_k.find("_saved_") {
                if !after_k[..idx].is_empty() && after_k[..idx].chars().all(|c| c.is_ascii_digit()) {
                    return Some(format!("ple_rb{}", &after_k[idx..]));
                }
            }
        }
        if rest.starts_with("saved_") {
            return Some(name.to_string());
        }
    }
    if name == "io_df_aux_verify" || name.starts_with("io_df_aux_verify_k") {
        return Some("io_df_aux_verify".to_string());
    }
    None
}

/// Physical backing buffer planned by `plan_shared_slot_aliasing`.
#[derive(Debug, Clone)]
pub struct PlannedBackingBuf {
    pub key: String,
    pub device: String,
    pub size_bytes: usize,
    pub host: bool,
    pub uncached: bool,
    pub cpu_access: bool,
    pub kind: String,
    /// `(slot_name, byte_offset)` mapped onto this backing buffer's VA.
    pub bindings: Vec<(String, usize)>,
}

/// Summary of shared-slot VRAM aliasing (`rb` pooling + decode-only `rb` aliased into upper prefill
/// `scratch_arena[0]` + `io_df_aux_prefill*` pooling).
#[derive(Debug, Clone)]
pub struct SharedSlotAliasPlan {
    pub backings: Vec<PlannedBackingBuf>,
    /// `(slot_name, byte_offset)` mapped directly into `shared_pool.scratch_arenas[0]` (AMD:0 upper prefill scratch!).
    pub scratch_amd0_bindings: Vec<(String, usize)>,
    pub scratch_rb_base: usize,
    pub scratch_rb_end: usize,
    pub raw_vram_bytes: usize,
    pub pooled_vram_bytes: usize,
    pub rb_reclaimed_bytes: usize,
    pub rb_scratch_reclaimed_bytes: usize,
    pub aux_reclaimed_bytes: usize,
}

/// Pure CPU pre-scan summary of all sub-graph manifests in an `EngineManifest`.
#[derive(Debug, Clone)]
pub struct EngineVramScan {
    pub max_scratch_by_dev: HashMap<usize, usize>,
    pub decode_max_scratch_amd0: usize,
    pub prefill_touches_rb: bool,
    pub max_private_by_dev: HashMap<usize, u32>,
    pub unique_elf_bytes_amd0: usize,
    pub raw_elf_bytes_amd0: usize,
    pub unique_elf_count_amd0: usize,
    pub raw_elf_count_amd0: usize,
}

pub const SCRATCH_OFF_MAIN: usize = 0;
pub const SCRATCH_OFF_REWIND: usize = 0;
pub const SCRATCH_OFF_COMMIT_DECODE: usize = 4 * 1024 * 1024;
pub const SCRATCH_OFF_DRAFT: usize = 8 * 1024 * 1024;

/// Pure CPU manifest pre-scan computing exact scratch high-water marks (overall vs decode-only),
/// dynamic verification that no prefill graph touches any `_rb_` rollback slot, hardware private
/// scratch ring maxima, and deduplicated kernel ELF footprint across all sub-graphs.
pub fn scan_engine_vram_layout(engine_dir: &Path, em: &EngineManifest) -> EngineVramScan {
    let mut scan_list: Vec<(String, usize, bool)> = Vec::new();
    let mut add_scan = |rel: &str, base_off: usize, is_prefill: bool| {
        scan_list.push((rel.to_string(), base_off, is_prefill));
    };
    if let Some(ref r) = em.prefill_dir { add_scan(r, SCRATCH_OFF_MAIN, true); }
    if let Some(ref r) = em.prefill_sparse_dir { add_scan(r, SCRATCH_OFF_MAIN, true); }
    if let Some(ref r) = em.prefill_tail_dir { add_scan(r, SCRATCH_OFF_MAIN, true); }
    if let Some(ref r) = em.prefill_tail_sparse_dir { add_scan(r, SCRATCH_OFF_MAIN, true); }
    if let Some(ref r) = em.project_last_dir { add_scan(r, SCRATCH_OFF_MAIN, true); }
    if let Some(ref r) = em.commit_prefill_dir { add_scan(r, SCRATCH_OFF_MAIN, true); }
    if let Some(ref r) = em.commit_prefill_sparse_dir {
        if em.commit_prefill_sparse_dir != em.commit_prefill_dir {
            add_scan(r, SCRATCH_OFF_MAIN, true);
        }
    }
    if let Some(ref r) = em.commit_prefill_tail_dir { add_scan(r, SCRATCH_OFF_MAIN, true); }
    if let Some(ref r) = em.draft_tree_dir { add_scan(r, SCRATCH_OFF_DRAFT, false); }
    if let Some(ref r) = em.verify_tree_dir { add_scan(r, SCRATCH_OFF_MAIN, false); }
    if let Some(ref r) = em.verify_tree_sparse_dir { add_scan(r, SCRATCH_OFF_MAIN, false); }
    if let Some(ref r) = em.commit_leaf_dir { add_scan(r, SCRATCH_OFF_REWIND, false); }
    if let Some(ref r) = em.commit_leaf_sparse_dir { add_scan(r, SCRATCH_OFF_REWIND, false); }
    if let Some(ref r) = em.commit_decode_tree_dir { add_scan(r, SCRATCH_OFF_COMMIT_DECODE, false); }
    if let Some(ref r) = em.draft_tree_t6_dir { add_scan(r, SCRATCH_OFF_DRAFT, false); }
    if let Some(ref r) = em.verify_tree_t6_dir { add_scan(r, SCRATCH_OFF_MAIN, false); }
    if let Some(ref r) = em.verify_tree_sparse_t6_dir { add_scan(r, SCRATCH_OFF_MAIN, false); }
    if let Some(ref r) = em.commit_leaf_t6_dir { add_scan(r, SCRATCH_OFF_REWIND, false); }
    if let Some(ref r) = em.commit_leaf_sparse_t6_dir { add_scan(r, SCRATCH_OFF_REWIND, false); }
    if let Some(ref r) = em.commit_decode_tree_t6_dir { add_scan(r, SCRATCH_OFF_COMMIT_DECODE, false); }
    if let Some(ref r) = em.draft_tree_t4_dir { add_scan(r, SCRATCH_OFF_DRAFT, false); }
    if let Some(ref r) = em.verify_tree_t4_dir { add_scan(r, SCRATCH_OFF_MAIN, false); }
    if let Some(ref r) = em.verify_tree_sparse_t4_dir { add_scan(r, SCRATCH_OFF_MAIN, false); }
    if let Some(ref r) = em.commit_leaf_t4_dir { add_scan(r, SCRATCH_OFF_REWIND, false); }
    if let Some(ref r) = em.commit_leaf_sparse_t4_dir { add_scan(r, SCRATCH_OFF_REWIND, false); }
    if let Some(ref r) = em.commit_decode_tree_t4_dir { add_scan(r, SCRATCH_OFF_COMMIT_DECODE, false); }
    if em.drafter == "dflash2" {
        let mut k_keys: Vec<usize> = em.k_bundles.keys().copied().collect();
        k_keys.sort_unstable();
        for kv in k_keys {
            let spec = &em.k_bundles[&kv];
            add_scan(&spec.draft_dir, SCRATCH_OFF_DRAFT, false);
            if let Some(ref r) = spec.draft_greedy_dir { add_scan(r, SCRATCH_OFF_DRAFT, false); }
            add_scan(&spec.verify_dir, SCRATCH_OFF_MAIN, false);
            if let Some(ref r) = spec.verify_sparse_dir { add_scan(r, SCRATCH_OFF_MAIN, false); }
            if let Some(ref r) = spec.verify_greedy_dir { add_scan(r, SCRATCH_OFF_MAIN, false); }
            if let Some(ref r) = spec.verify_greedy_sparse_dir { add_scan(r, SCRATCH_OFF_MAIN, false); }
            if let Some(ref r) = spec.commit_decode_dir { add_scan(r, SCRATCH_OFF_COMMIT_DECODE, false); }
            for r in spec.rewind_dirs.values() {
                add_scan(r, SCRATCH_OFF_REWIND, false);
            }
        }
    } else {
        for r in em.draft_dirs.values() { add_scan(r, SCRATCH_OFF_DRAFT, false); }
        add_scan(&em.draft_dir, SCRATCH_OFF_DRAFT, false);
        add_scan(&em.verify_dir, SCRATCH_OFF_MAIN, false);
        for r in em.rewind_dirs.values() { add_scan(r, SCRATCH_OFF_REWIND, false); }
    }

    let mut max_scratch_by_dev: HashMap<usize, usize> = HashMap::new();
    let mut decode_max_scratch_amd0 = 0usize;
    let mut prefill_touches_rb = false;
    let mut max_private_by_dev: HashMap<usize, u32> = HashMap::new();
    let mut unique_elf_amd0: HashMap<String, usize> = HashMap::new();
    let mut raw_elf_bytes_amd0 = 0usize;
    let mut raw_elf_count_amd0 = 0usize;

    for (rel, base_off, is_prefill) in &scan_list {
        if let Ok(m) = Manifest::load(&engine_dir.join(rel).join("manifest.json")) {
            for (di, sz) in measure_manifest_vram_scratch(&m, *base_off) {
                let ent = max_scratch_by_dev.entry(di).or_insert(0);
                if sz > *ent {
                    *ent = sz;
                }
                if !is_prefill && di == 0 && sz > decode_max_scratch_amd0 {
                    decode_max_scratch_amd0 = sz;
                }
            }
            if *is_prefill {
                for b in &m.buffers {
                    if let Some(ref rs) = b.runtime_slot {
                        if rs.name.contains("_rb_") {
                            prefill_touches_rb = true;
                        }
                    }
                }
            }
            let k_by_sha: HashMap<&str, &crate::manifest::KernelMeta> =
                m.kernels.iter().map(|k| (k.sha256.as_str(), k)).collect();
            let mut seen_in_runner: HashSet<(usize, String)> = HashSet::new();
            for op in &m.ops {
                if let ManifestOp::Dispatch { device, kernel_sha, .. } = op {
                    let di = if device == "AMD:1" { 1usize } else { 0usize };
                    if seen_in_runner.insert((di, kernel_sha.clone())) {
                        if let Some(km) = k_by_sha.get(kernel_sha.as_str()) {
                            let pe = max_private_by_dev.entry(di).or_insert(0);
                            if km.private_size > *pe {
                                *pe = km.private_size;
                            }
                            if di == 0 {
                                let aligned = (km.image_size.max(1) + 4095) & !4095;
                                raw_elf_bytes_amd0 += aligned;
                                raw_elf_count_amd0 += 1;
                                unique_elf_amd0.entry(kernel_sha.clone()).or_insert(aligned);
                            }
                        }
                    }
                }
            }
        }
    }

    let unique_elf_bytes_amd0: usize = unique_elf_amd0.values().sum();
    let unique_elf_count_amd0 = unique_elf_amd0.len();
    EngineVramScan {
        max_scratch_by_dev,
        decode_max_scratch_amd0,
        prefill_touches_rb,
        max_private_by_dev,
        unique_elf_bytes_amd0,
        raw_elf_bytes_amd0,
        unique_elf_count_amd0,
        raw_elf_count_amd0,
    }
}

/// Plan race-free VRAM aliasing across mutually-exclusive `k3/k5/k7` rollback slots (`+25.3 MiB`)
/// AND disjoint-phase `io_df_aux_prefill*` <-> `gdn_rb_saved_S_*` pool (`+12.5 MiB`).
pub fn plan_shared_slot_aliasing(slots: &[SharedSlotSpec]) -> SharedSlotAliasPlan {
    plan_shared_slot_aliasing_with_scratch(slots, 0, 0, true)
}

/// Full Tier-1 race-free VRAM aliasing planner:
/// 1. Pools mutually-exclusive `k3/k5/k7` decode rollback slots (`+25.32 MiB`) and `io_df_aux_verify*` (`+0.20 MiB`).
/// 2. When `!prefill_touches_rb` AND all decode-only rollback slots (`gdn_rb_saved_S_*` 60 MiB + pooled
///    `gdn_rb_*`/`ple_rb_*` 18.4 MiB = `78.41 MiB`) fit cleanly above `align2M(decode_max_scratch_amd0)`
///    inside the prefill `scratch_arena_amd0` (`112.69 MiB`) with zero `cpu_access`:
///    - Aliases ALL `78.41 MiB` of decode-only rollback slots directly into `scratch_arena[rb_base..]`!
///    - Gives `io_df_aux_prefill*` its own pooled `10.00 MiB` slot (100% disjoint from prefill scratch!).
///    - Reclaims **`+106.43 MiB` total** (`+68.41 MiB` net new over dedicated rollback buffers!).
/// 3. Falls back cleanly to dedicated pooled buffers (`+38.02 MiB`) if any safety invariant fails!
pub fn plan_shared_slot_aliasing_with_scratch(
    slots: &[SharedSlotSpec],
    scratch_arena_amd0_bytes: usize,
    decode_max_scratch_amd0: usize,
    prefill_touches_rb: bool,
) -> SharedSlotAliasPlan {
    let mut backings: Vec<PlannedBackingBuf> = Vec::new();
    let mut scratch_amd0_bindings: Vec<(String, usize)> = Vec::new();
    let mut scratch_rb_base = 0usize;
    let mut scratch_rb_end = 0usize;
    let mut raw_vram_bytes = 0usize;
    let mut pooled_vram_bytes = 0usize;
    let mut rb_reclaimed_bytes = 0usize;
    let mut rb_scratch_reclaimed_bytes = 0usize;
    let mut aux_reclaimed_bytes = 0usize;

    let is_amd0_vram = |s: &SharedSlotSpec| -> bool {
        !s.host && (s.device == "AMD" || s.device == "AMD:0")
    };

    let mut s_slots: Vec<&SharedSlotSpec> = Vec::new();
    let mut pf_aux_slots: Vec<&SharedSlotSpec> = Vec::new();
    let mut rb_groups: std::collections::BTreeMap<String, Vec<&SharedSlotSpec>> = std::collections::BTreeMap::new();
    let mut ver_aux_slots: Vec<&SharedSlotSpec> = Vec::new();
    let mut handled: HashSet<String> = HashSet::new();

    for s in slots {
        if is_amd0_vram(s) {
            raw_vram_bytes += s.size_bytes;
        }
        if is_amd0_vram(s) && s.name.starts_with("gdn_rb_saved_S_") {
            s_slots.push(s);
            handled.insert(s.name.clone());
        } else if is_amd0_vram(s) && s.name.starts_with("io_df_aux_prefill") {
            pf_aux_slots.push(s);
            handled.insert(s.name.clone());
        } else if is_amd0_vram(s) {
            if let Some(key) = canonical_rollback_alias_key(&s.name) {
                if key == "io_df_aux_verify" {
                    ver_aux_slots.push(s);
                } else {
                    rb_groups.entry(key).or_default().push(s);
                }
                handled.insert(s.name.clone());
            }
        }
    }

    s_slots.sort_by_key(|s| {
        s.name
            .rsplit('_')
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(usize::MAX)
    });

    // Check if ALL decode-only rollback slots (`gdn_rb_saved_S_*` + pooled `gdn_rb_*`/`ple_rb_*`)
    // can safely alias into the upper unused portion of `scratch_arenas[0]`!
    let align_2m = 2 * 1024 * 1024usize;
    let cand_rb_base = ((decode_max_scratch_amd0 + align_2m - 1) & !(align_2m - 1)).max(12 * 1024 * 1024);
    let mut rb_need_cursor = 0usize;
    for s in &s_slots {
        rb_need_cursor = (rb_need_cursor + 4095) & !4095;
        rb_need_cursor += s.size_bytes;
    }
    for members in rb_groups.values() {
        let max_sz = members.iter().map(|s| s.size_bytes).max().unwrap_or(0);
        rb_need_cursor = (rb_need_cursor + 4095) & !4095;
        rb_need_cursor += max_sz;
    }

    // `gdn_rb_*` and `ple_rb_*` are 100% GPU-internal decode-only rollback slots (zero CPU reads/writes!)
    // Greedily pack as many `_rb_` slots as fit into `[cand_rb_base .. scratch_arena_amd0_bytes]`:
    //   - When ALL fit (e.g. GGUF `v10b`/`v11` 112.7 MiB arena): packs 100% of `78.40 MiB` identically!
    //   - When partially fitting (e.g. EXL3 `v12` 86.63 MiB arena, `decode_max=22.28 MiB` -> `62.63 MiB` window):
    //     packs all `60.00 MiB` of `gdn_rb_saved_S_{0..29}` + any fitting `rb_groups` into scratch,
    //     packs remaining overflow `_rb_` into ONE dedicated decode-only pool, and aliases prefill-only
    //     `io_df_aux_prefill*` (`10.0 MiB`) at offset 0 of that dedicated pool if it fits!
    let can_pack_any_rb_into_scratch = !prefill_touches_rb
        && rb_need_cursor > 0
        && scratch_arena_amd0_bytes > cand_rb_base;

    let mut overflow_s_slots: Vec<&SharedSlotSpec> = Vec::new();
    let mut overflow_rb_groups: Vec<(String, Vec<&SharedSlotSpec>, usize)> = Vec::new();

    if can_pack_any_rb_into_scratch {
        let mut cursor = cand_rb_base;
        for s in &s_slots {
            let aligned = (cursor + 4095) & !4095;
            if aligned.saturating_add(s.size_bytes) <= scratch_arena_amd0_bytes {
                scratch_amd0_bindings.push((s.name.clone(), aligned));
                cursor = aligned + s.size_bytes;
                rb_scratch_reclaimed_bytes += s.size_bytes;
            } else {
                overflow_s_slots.push(*s);
            }
        }
        for (key, members) in rb_groups {
            let max_sz = members.iter().map(|s| s.size_bytes).max().unwrap_or(4096);
            let sum_sz: usize = members.iter().map(|s| s.size_bytes).sum();
            rb_reclaimed_bytes += sum_sz.saturating_sub(max_sz);
            let aligned = (cursor + 4095) & !4095;
            if aligned.saturating_add(max_sz) <= scratch_arena_amd0_bytes {
                for s in &members {
                    scratch_amd0_bindings.push((s.name.clone(), aligned));
                }
                cursor = aligned + max_sz;
                rb_scratch_reclaimed_bytes += max_sz;
            } else {
                overflow_rb_groups.push((key, members, max_sz));
            }
        }
        if !scratch_amd0_bindings.is_empty() {
            scratch_rb_base = cand_rb_base;
            scratch_rb_end = cursor;
            debug_assert!(scratch_rb_end <= scratch_arena_amd0_bytes);
        }
    } else {
        overflow_s_slots = s_slots;
        for (key, members) in rb_groups {
            let max_sz = members.iter().map(|s| s.size_bytes).max().unwrap_or(4096);
            let sum_sz: usize = members.iter().map(|s| s.size_bytes).sum();
            rb_reclaimed_bytes += sum_sz.saturating_sub(max_sz);
            overflow_rb_groups.push((key, members, max_sz));
        }
    }

    // Allocate dedicated VRAM for any `_rb_` slots that did not fit in `scratch_arena_amd0`.
    // When `!prefill_touches_rb` and we have a partial overflow, pack ALL overflow `_rb_` into ONE
    // contiguous dedicated pool so prefill-only `io_df_aux_prefill*` can safely alias at offset 0!
    if !overflow_s_slots.is_empty() && scratch_amd0_bindings.is_empty() {
        // Pure fallback (none in scratch): preserve exact legacy `__pool_gdn_rb_saved_S` + per-group layout
        let mut cursor = 0usize;
        let mut bindings = Vec::with_capacity(overflow_s_slots.len() + pf_aux_slots.len());
        let mut any_cpu = false;
        for s in &overflow_s_slots {
            cursor = (cursor + 4095) & !4095;
            bindings.push((s.name.clone(), cursor));
            cursor += s.size_bytes;
            any_cpu |= s.cpu_access;
        }
        let max_pf_aux = pf_aux_slots.iter().map(|s| s.size_bytes).max().unwrap_or(0);
        let pf_aux_sum: usize = pf_aux_slots.iter().map(|s| s.size_bytes).sum();
        if !pf_aux_slots.is_empty() && cursor >= max_pf_aux {
            for s in &pf_aux_slots {
                bindings.push((s.name.clone(), 0));
            }
            aux_reclaimed_bytes += pf_aux_sum;
            pf_aux_slots.clear();
        }
        let dev = overflow_s_slots[0].device.clone();
        let alloc_sz = cursor.max(4096);
        pooled_vram_bytes += alloc_sz;
        backings.push(PlannedBackingBuf {
            key: "__pool_gdn_rb_saved_S".to_string(),
            device: dev,
            size_bytes: alloc_sz,
            host: false,
            uncached: false,
            cpu_access: any_cpu,
            kind: "gdn_rb_pool".to_string(),
            bindings,
        });
        for (key, members, max_sz) in overflow_rb_groups {
            pooled_vram_bytes += max_sz;
            backings.push(PlannedBackingBuf {
                key: format!("__pool_{}", key),
                device: members[0].device.clone(),
                size_bytes: max_sz.max(4096),
                host: false,
                uncached: false,
                cpu_access: members.iter().any(|s| s.cpu_access),
                kind: members[0].kind.clone(),
                bindings: members.iter().map(|s| (s.name.clone(), 0)).collect(),
            });
        }
    } else if !overflow_s_slots.is_empty() || !overflow_rb_groups.is_empty() {
        // Greedy partial-scratch overflow: pack remaining decode-only `_rb_` into ONE contiguous dedicated pool!
        let mut cursor = 0usize;
        let mut bindings: Vec<(String, usize)> = Vec::new();
        let mut any_cpu = false;
        let mut dev = String::new();
        for s in &overflow_s_slots {
            if dev.is_empty() {
                dev = s.device.clone();
            }
            cursor = (cursor + 4095) & !4095;
            bindings.push((s.name.clone(), cursor));
            cursor += s.size_bytes;
            any_cpu |= s.cpu_access;
        }
        for (_key, members, max_sz) in &overflow_rb_groups {
            if dev.is_empty() {
                dev = members[0].device.clone();
            }
            cursor = (cursor + 4095) & !4095;
            for s in members {
                bindings.push((s.name.clone(), cursor));
                any_cpu |= s.cpu_access;
            }
            cursor += *max_sz;
        }
        // Since `!prefill_touches_rb`, prefill NEVER touches `_rb_`, and decode NEVER touches `io_df_aux_prefill*`:
        // if `io_df_aux_prefill*` fits inside this dedicated decode-only overflow pool, alias it at offset 0!
        let max_pf_aux = pf_aux_slots.iter().map(|s| s.size_bytes).max().unwrap_or(0);
        let pf_aux_sum: usize = pf_aux_slots.iter().map(|s| s.size_bytes).sum();
        if !prefill_touches_rb && !pf_aux_slots.is_empty() && cursor >= max_pf_aux {
            for s in &pf_aux_slots {
                bindings.push((s.name.clone(), 0));
            }
            aux_reclaimed_bytes += pf_aux_sum;
            pf_aux_slots.clear();
        }
        let alloc_sz = cursor.max(4096);
        pooled_vram_bytes += alloc_sz;
        backings.push(PlannedBackingBuf {
            key: "__pool_gdn_rb_overflow".to_string(),
            device: dev,
            size_bytes: alloc_sz,
            host: false,
            uncached: false,
            cpu_access: any_cpu,
            kind: "gdn_rb_pool".to_string(),
            bindings,
        });
    }

    if !pf_aux_slots.is_empty() {
        let max_sz = pf_aux_slots.iter().map(|s| s.size_bytes).max().unwrap_or(4096);
        let sum_sz: usize = pf_aux_slots.iter().map(|s| s.size_bytes).sum();
        aux_reclaimed_bytes += sum_sz.saturating_sub(max_sz);
        pooled_vram_bytes += max_sz;
        backings.push(PlannedBackingBuf {
            key: "__pool_io_df_aux_prefill".to_string(),
            device: pf_aux_slots[0].device.clone(),
            size_bytes: max_sz.max(4096),
            host: false,
            uncached: false,
            cpu_access: pf_aux_slots.iter().any(|s| s.cpu_access),
            kind: "io_hidden".to_string(),
            bindings: pf_aux_slots.iter().map(|s| (s.name.clone(), 0)).collect(),
        });
    }

    if !ver_aux_slots.is_empty() {
        let max_sz = ver_aux_slots.iter().map(|s| s.size_bytes).max().unwrap_or(4096);
        let sum_sz: usize = ver_aux_slots.iter().map(|s| s.size_bytes).sum();
        aux_reclaimed_bytes += sum_sz.saturating_sub(max_sz);
        pooled_vram_bytes += max_sz;
        backings.push(PlannedBackingBuf {
            key: "__pool_io_df_aux_verify".to_string(),
            device: ver_aux_slots[0].device.clone(),
            size_bytes: max_sz.max(4096),
            host: false,
            uncached: false,
            cpu_access: ver_aux_slots.iter().any(|s| s.cpu_access),
            kind: ver_aux_slots[0].kind.clone(),
            bindings: ver_aux_slots.iter().map(|s| (s.name.clone(), 0)).collect(),
        });
    }

    for s in slots {
        if handled.contains(&s.name) {
            continue;
        }
        if is_amd0_vram(s) {
            pooled_vram_bytes += s.size_bytes;
        }
        backings.push(PlannedBackingBuf {
            key: s.name.clone(),
            device: s.device.clone(),
            size_bytes: s.size_bytes.max(4096),
            host: s.host,
            uncached: s.uncached,
            cpu_access: s.cpu_access,
            kind: s.kind.clone(),
            bindings: vec![(s.name.clone(), 0)],
        });
    }

    SharedSlotAliasPlan {
        backings,
        scratch_amd0_bindings,
        scratch_rb_base,
        scratch_rb_end,
        raw_vram_bytes,
        pooled_vram_bytes,
        rb_reclaimed_bytes,
        rb_scratch_reclaimed_bytes,
        aux_reclaimed_bytes,
    }
}

/// Extract the compiled MoE slot bound from a kernel name like `rdna3_moe_gu_..._s8192_...` or `rdna3_moe_route_v2_..._s2079_...`.
pub fn parse_moe_kernel_slot_bound(kname: &str) -> Option<usize> {
    if !kname.contains("moe") {
        return None;
    }
    for part in kname.split('_') {
        if let Some(num) = part.strip_prefix('s') {
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(v) = num.parse::<usize>() {
                    if v >= 64 {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

/// Guard for `--vram-extra-mb`: verify that `verify` contains decoupled `_s8192_` MoE kernels
/// AND no compiled MoE kernel across `verify` / `prefill` has a hardcoded slot bound `< max_needed_slots`.
pub fn check_dynamic_vram_moe_support(
    engine_dir: &Path,
    em: &EngineManifest,
    max_needed_slots: usize,
) -> Result<(), String> {
    let mut verify_dirs: Vec<String> = vec![em.verify_dir.clone()];
    for kb in em.k_bundles.values() {
        verify_dirs.push(kb.verify_dir.clone());
        if let Some(ref r) = kb.verify_sparse_dir { verify_dirs.push(r.clone()); }
    }
    for opt in [
        &em.verify_tree_dir,
        &em.verify_tree_sparse_dir,
        &em.verify_tree_t6_dir,
        &em.verify_tree_sparse_t6_dir,
        &em.verify_tree_t4_dir,
        &em.verify_tree_sparse_t4_dir,
    ] {
        if let Some(r) = opt { verify_dirs.push(r.clone()); }
    }
    let mut all_dirs = verify_dirs.clone();
    if let Some(ref r) = em.prefill_dir { all_dirs.push(r.clone()); }
    if let Some(ref r) = em.prefill_sparse_dir { all_dirs.push(r.clone()); }
    if let Some(ref r) = em.prefill_tail_dir { all_dirs.push(r.clone()); }
    if let Some(ref r) = em.prefill_tail_sparse_dir { all_dirs.push(r.clone()); }

    let mut found_s8192_in_verify = false;
    let mut seen: HashSet<String> = HashSet::new();
    for rel in all_dirs {
        if !seen.insert(rel.clone()) {
            continue;
        }
        let mp = engine_dir.join(&rel).join("manifest.json");
        if !mp.exists() {
            continue;
        }
        let m = Manifest::load(&mp)?;
        let is_verify = verify_dirs.contains(&rel);
        for k in &m.kernels {
            if is_verify && k.name.contains("_s8192_") {
                found_s8192_in_verify = true;
            }
            if let Some(bound) = parse_moe_kernel_slot_bound(&k.name) {
                if bound < max_needed_slots {
                    return Err(format!(
                        "--vram-extra-mb refused: graph '{}' kernel '{}' has hardcoded slot bound {} < required {} (re-export with v8+ decoupled _s8192_ MoE kernels!)",
                        rel, k.name, bound, max_needed_slots
                    ));
                }
            }
        }
    }
    if !found_s8192_in_verify {
        return Err(
            "--vram-extra-mb refused: bundle verify graphs do not contain decoupled `_s8192_` MoE kernels (requires v8+ bundle!)"
                .to_string(),
        );
    }
    Ok(())
}

/// Summary of proportional MoE VRAM expansion applied by `--vram-extra-mb`.
#[derive(Debug, Clone)]
pub struct VramExpansionPlan {
    pub added_slots_per_bank: Vec<usize>,
    pub total_added_slots: usize,
    pub added_vram_bytes: usize,
    pub max_vram_slots: usize,
}

/// Expand `em.moe_banks` VRAM slots proportionally by layer count using `extra_vram_mb` MiB,
/// shrinking `n_ram_slots` by the same count (keeping `n_vram + n_ram` tight and freeing pinned host RAM!),
/// and resizing the corresponding `moe_vram_bank_*` / `moe_ram_bank_*` `em.shared_slots`.
pub fn expand_moe_banks_vram(
    em: &mut EngineManifest,
    extra_vram_mb: usize,
) -> Result<VramExpansionPlan, String> {
    if extra_vram_mb == 0 || em.moe_banks.is_empty() {
        return Ok(VramExpansionPlan {
            added_slots_per_bank: vec![0; em.moe_banks.len()],
            total_added_slots: 0,
            added_vram_bytes: 0,
            max_vram_slots: em.moe_banks.iter().map(|b| b.n_vram_slots).max().unwrap_or(0),
        });
    }
    let extra_bytes = extra_vram_mb.saturating_mul(1024 * 1024);
    let total_layers: usize = em.moe_banks.iter().map(|b| b.layer_ids.len().max(1)).sum();
    let n_banks = em.moe_banks.len();
    let mut add_per_bank = vec![0usize; n_banks];
    let mut bank_3proj = vec![0usize; n_banks];
    let mut max_add = vec![0usize; n_banks];
    let mut used_bytes = 0usize;

    for (bi, bank) in em.moe_banks.iter().enumerate() {
        let b3: usize = bank.projs.iter().map(|p| p.expert_bytes).sum();
        bank_3proj[bi] = b3;
        let tot_exp = bank.layer_ids.len().saturating_mul(em.n_experts);
        let room_exp = tot_exp.saturating_sub(bank.n_vram_slots);
        let room_bound = 8192usize.saturating_sub(bank.n_vram_slots);
        let room_ram = bank.n_ram_slots;
        max_add[bi] = room_exp.min(room_bound).min(room_ram);
        if b3 > 0 && total_layers > 0 {
            let share = extra_bytes.saturating_mul(bank.layer_ids.len().max(1)) / total_layers;
            let add = (share / b3).min(max_add[bi]);
            add_per_bank[bi] = add;
            used_bytes += add * b3;
        }
    }

    loop {
        let mut progressed = false;
        for bi in 0..n_banks {
            let b3 = bank_3proj[bi];
            if b3 > 0 && add_per_bank[bi] < max_add[bi] && used_bytes + b3 <= extra_bytes {
                add_per_bank[bi] += 1;
                used_bytes += b3;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    let mut total_added_slots = 0usize;
    let mut max_vram_slots = 0usize;
    let mut slot_new_sizes: HashMap<String, usize> = HashMap::new();
    for (bi, bank) in em.moe_banks.iter_mut().enumerate() {
        let add = add_per_bank[bi];
        bank.n_vram_slots += add;
        bank.n_ram_slots = bank.n_ram_slots.saturating_sub(add);
        total_added_slots += add;
        max_vram_slots = max_vram_slots.max(bank.n_vram_slots);
        for proj in &bank.projs {
            slot_new_sizes.insert(proj.vram_slot.clone(), bank.n_vram_slots * proj.expert_bytes);
            slot_new_sizes.insert(proj.ram_slot.clone(), (bank.n_ram_slots * proj.expert_bytes).max(4096));
        }
    }
    for spec in &mut em.shared_slots {
        if let Some(&new_sz) = slot_new_sizes.get(&spec.name) {
            spec.size_bytes = new_sz;
        }
    }

    Ok(VramExpansionPlan {
        added_slots_per_bank: add_per_bank,
        total_added_slots,
        added_vram_bytes: used_bytes,
        max_vram_slots,
    })
}

/// Standard 128K context window (4× 32K, well within Qwen4-35B-A3B's native 1M RoPE range).
pub const CONTEXT_128K: usize = 131_072;
/// Native `max_position_embeddings` of Qwen4-35B-A3B (`rope_theta = 10_000_000`, `rope_type = "default"`).
pub const QWEN4_NATIVE_MAX_CONTEXT: usize = 1_048_576;

/// Runtime KV/indexer placement policy on single-GPU (`AMD:0`) AOT bundles.
///
/// Because RDNA3 KFD maps both VRAM (`VramRebar`/`VramDeviceOnly`) and host-pinned DDR5
/// (`HostUserptr`) into `AMD:0`'s flat 64-bit GPU VA space, the exact same compiled `.hsaco`
/// kernels work with zero re-export under any placement:
/// - `Bundle`: keep exact `host` flags recorded in `engine.json`
/// - `Vram`: `kv_state_*` + `cache_kp_*` in `AMD:0` VRAM, `cache_kg_*` host-pinned
/// - `HostKpVram`: `kv_state_*` (1,360 MiB @ 128K Q8_0) + `cache_kg_*` (320 MiB) in host-pinned DDR5,
///   while keeping `cache_kp_*` (80 MiB @ 128K) in `AMD:0` VRAM (0.31 ms vs 6.0 ms/rnd indexer scan
///   and +256 MiB net VRAM gain vs 32K VRAM-KV = +192 extra hot MoE experts!)
/// - `Host`: `kv_state_*`, `cache_kg_*`, `cache_kp_*` all in host-pinned DDR5
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvPlacement {
    #[default]
    Bundle,
    Vram,
    HostKpVram,
    Host,
}

impl KvPlacement {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bundle" | "default" | "auto" => Ok(Self::Bundle),
            "vram" | "amd:0" => Ok(Self::Vram),
            "host-kpvram" | "host_kpvram" | "kpvram" | "amd:0:host:kpvram" => Ok(Self::HostKpVram),
            "host" | "amd:0:host" | "amd:0:host:all" => Ok(Self::Host),
            other => Err(format!(
                "invalid --kv-placement '{}' (expected bundle|vram|host-kpvram|host)",
                other
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bundle => "bundle",
            Self::Vram => "vram",
            Self::HostKpVram => "host-kpvram",
            Self::Host => "host",
        }
    }
}

/// Full engine open configuration supporting `--max-context` and `--kv-placement`.
#[derive(Debug, Clone)]
pub struct EngineOpenOptions {
    pub ple_cache_mb: usize,
    pub vram_extra_mb: usize,
    pub gtt_2hop: bool,
    pub max_context: Option<usize>,
    pub kv_placement: KvPlacement,
}

impl Default for EngineOpenOptions {
    fn default() -> Self {
        Self {
            ple_cache_mb: 384,
            vram_extra_mb: 0,
            gtt_2hop: false,
            max_context: None,
            kv_placement: KvPlacement::Bundle,
        }
    }
}

/// Exact KV / QSA indexer / RoPE / DFlash-2 memory breakdown for a given context length & placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvMemoryBudget {
    pub max_context: usize,
    pub kv_state_bytes: usize,
    pub cache_kg_bytes: usize,
    pub cache_kp_bytes: usize,
    pub freqs_cis_bytes: usize,
    pub dflash_kv_bytes: usize,
    pub vram_bytes: usize,
    pub host_bytes: usize,
    /// Signed VRAM delta vs 32K Q8_0 VRAM-KV baseline (`340 + 20 + 8.25 = 368.25 MiB` excluding constant DFlash KV).
    pub delta_vram_vs_32k_vram_bytes: i64,
}

/// Compute exact VRAM vs host-pinned RAM footprint for Qwen4-35B-A3B hybrid GDN + QSA + DFlash-2.
pub fn compute_kv_memory_budget(
    max_context: usize,
    n_full_attn_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_q8: bool,
    kpool: usize,
    idx_head_dim: usize,
    chunk_pad: usize,
    dflash_kv_window: usize,
    placement: KvPlacement,
) -> KvMemoryBudget {
    let row_bytes = if kv_q8 {
        head_dim + (head_dim / 32) * 2
    } else {
        head_dim * 2
    };
    let kv_state_bytes = n_full_attn_layers
        .saturating_mul(2)
        .saturating_mul(n_kv_heads)
        .saturating_mul(max_context)
        .saturating_mul(row_bytes);
    let cache_kg_bytes = n_full_attn_layers
        .saturating_mul(max_context)
        .saturating_mul(idx_head_dim)
        .saturating_mul(2);
    let n_pools = (max_context + kpool.max(1) - 1) / kpool.max(1);
    let cache_kp_bytes = n_full_attn_layers
        .saturating_mul(n_pools)
        .saturating_mul(idx_head_dim)
        .saturating_mul(2);
    // 1x deduplicated shared freqs_cis (rope_dim = 64 -> 64 * 4 B = 256 B/pos).
    let freqs_cis_bytes = max_context.saturating_add(chunk_pad).saturating_mul(64 * 4);
    // DFlash-2 fixed 5L sliding window (head_dim=128, n_kv_heads=2, fp16) + int32 cache_pos: O(1) w.r.t. context!
    let dflash_kv_bytes = 5usize
        .saturating_mul(2)
        .saturating_mul(2)
        .saturating_mul(dflash_kv_window)
        .saturating_mul(128 * 2)
        .saturating_add(dflash_kv_window.saturating_mul(4));

    let (kv_in_host, kp_in_host) = match placement {
        KvPlacement::Vram => (false, false),
        KvPlacement::HostKpVram => (true, false),
        KvPlacement::Host => (true, true),
        KvPlacement::Bundle => {
            if max_context > 32_768 {
                (true, false)
            } else {
                (false, false)
            }
        }
    };

    let mut vram_bytes = freqs_cis_bytes + dflash_kv_bytes;
    let mut host_bytes = cache_kg_bytes;
    if kv_in_host {
        host_bytes += kv_state_bytes;
    } else {
        vram_bytes += kv_state_bytes;
    }
    if kp_in_host {
        host_bytes += cache_kp_bytes;
    } else {
        vram_bytes += cache_kp_bytes;
    }

    // 32K Q8_0 VRAM-KV reference baseline (10L full attn, 2 KV heads, D=256, chunk_pad=1024).
    let base_32k_vram = (n_full_attn_layers * 2 * n_kv_heads * 32_768 * (head_dim + (head_dim / 32) * 2)
        + n_full_attn_layers * (32_768 / kpool.max(1)) * idx_head_dim * 2
        + (32_768 + 1024) * 64 * 4
        + dflash_kv_bytes) as i64;
    let delta_vram_vs_32k_vram_bytes = (vram_bytes as i64) - base_32k_vram;

    KvMemoryBudget {
        max_context,
        kv_state_bytes,
        cache_kg_bytes,
        cache_kp_bytes,
        freqs_cis_bytes,
        dflash_kv_bytes,
        vram_bytes,
        host_bytes,
        delta_vram_vs_32k_vram_bytes,
    }
}

/// Compute exact FP64-reduced Qwen4 RoPE `(cos, sin)` table of shape `[max_pos, rope_dim]` (`f32`).
///
/// Layout matches `tinygrad.llm.model.precompute_freqs_cis` and `amd_qsa_qk_norm_rope_kv`:
/// row `p` stores `[cos(p * freq_0)..cos(p * freq_{half-1}), sin(p * freq_0)..sin(p * freq_{half-1})]`.
/// Uses `f64` trig to preserve full precision at `pos = 131_071` (`128K`) and up to `1_048_576` (`1M`).
pub fn compute_rope_freqs_cis_f32(rope_dim: usize, max_pos: usize, rope_theta: f64) -> Vec<f32> {
    assert!(rope_dim >= 2 && rope_dim % 2 == 0, "rope_dim must be even and >= 2");
    let half = rope_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0f64 / rope_theta.powf((2 * i) as f64 / rope_dim as f64))
        .collect();
    let mut out = vec![0.0f32; max_pos.saturating_mul(rope_dim)];
    for p in 0..max_pos {
        let pf = p as f64;
        let row = &mut out[p * rope_dim..(p + 1) * rope_dim];
        for i in 0..half {
            let ang = pf * inv_freq[i];
            let (s, c) = ang.sin_cos();
            row[i] = c as f32;
            row[half + i] = s as f32;
        }
    }
    out
}

/// Extract compiled `(N_phys, P_pools)` context bounds from QSA/indexer kernel names such as:
/// - `amd_qsa_kv_store_q8_B1_HKV2_TM1024_D256_N131072_f32_o0` -> `(Some(131072), None)`
/// - `rdna3_qsa_sp_prefill_wmma_kqt8_nosink_B1_H16_HKV2_TM512_D256_N131072_P32768_q8` -> `(Some(131072), Some(32768))`
/// - `rdna3_idx_score_B1_T4_H4_D128_P32768_kp4_K512_gx128` -> `(None, Some(32768))`
/// - `rdna3_compact_union_v2_T4_P32768_U2052_tail` -> `(None, Some(32768))`
/// - `rdna3_qsa_dn_prefill_wmma_kqt8_nosink_..._N131072_P1_q8` -> `(Some(131072), None)` (`P1` is dense sentinel)
pub fn parse_qsa_kernel_context_bounds(kname: &str) -> Option<(Option<usize>, Option<usize>)> {
    let is_qsa_or_idx = kname.contains("qsa")
        || kname.contains("_idx_")
        || kname.contains("compact_union");
    if !is_qsa_or_idx {
        return None;
    }
    let mut n_bound: Option<usize> = None;
    let mut p_bound: Option<usize> = None;
    for part in kname.split('_') {
        if let Some(num) = part.strip_prefix('N') {
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(v) = num.parse::<usize>() {
                    if v >= 64 {
                        n_bound = Some(v);
                    }
                }
            }
        } else if let Some(num) = part.strip_prefix('P') {
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(v) = num.parse::<usize>() {
                    // `P1` is the dense-mode dummy sentinel in `rdna3_qsa_dn_prefill_*_P1_*`.
                    if v >= 16 {
                        p_bound = Some(v);
                    }
                }
            }
        }
    }
    if n_bound.is_some() || p_bound.is_some() {
        Some((n_bound, p_bound))
    } else {
        None
    }
}

/// Verification summary from `check_bundle_context_support`.
#[derive(Debug, Clone)]
pub struct BundleContextReport {
    pub bundle_max_context: usize,
    pub effective_max_context: usize,
    pub min_kernel_n_phys: Option<usize>,
    pub min_kernel_p_pools: Option<usize>,
    pub n_kv_layers: usize,
    pub kv_row_bytes: usize,
    pub kv_slot_capacity_tokens: Option<usize>,
    pub freqs_capacity_positions: Option<usize>,
}

/// Verify that an exported AOT bundle's compiled kernels, shared KV/indexer slots, and `freqs_cis`
/// table can safely serve `requested_ctx` tokens without out-of-bounds memory access or truncated RoPE.
pub fn check_bundle_context_support(
    engine_dir: &Path,
    em: &EngineManifest,
    requested_ctx: usize,
) -> Result<BundleContextReport, String> {
    if requested_ctx < 64 {
        return Err(format!("--max-context {} is too small (minimum 64)", requested_ctx));
    }
    if requested_ctx > QWEN4_NATIVE_MAX_CONTEXT {
        return Err(format!(
            "--max-context {} exceeds Qwen4 native max_position_embeddings ({})",
            requested_ctx, QWEN4_NATIVE_MAX_CONTEXT
        ));
    }
    if requested_ctx > em.max_context {
        return Err(format!(
            "--max-context {} exceeds AOT bundle's compiled max_context ({}). \
             Re-export a 128K bundle with: \
             QWEN4_KV_Q8=1 python3 qwen4-tg/export_live_qwen4_aot.py --live --exl3-dir <exl3_dir> \
             --drafter dflash2 --max-context {} --kv-device AMD:0:host:kpvram --chunk-size 1024 --tail-chunk-size 128 --dynamic-k 3,5,7 --out-dir <out_dir>",
            requested_ctx, em.max_context, requested_ctx
        ));
    }

    let kpool = em.qsa_kpool.max(1);
    let need_pools = (requested_ctx + kpool - 1) / kpool;

    // 1. Validate KV / cache_kg / cache_kp shared slot capacities.
    let mut n_kv_layers = 0usize;
    let mut kv_slot_cap: Option<usize> = None;
    let mut kv_row_bytes = 272usize;
    for s in &em.shared_slots {
        if s.name.starts_with("kv_state_") {
            n_kv_layers += 1;
            // Qwen4-35B-A3B full-attention has 2 (K,V) * 2 KV heads = 4 planes of `max_context * row_bytes`.
            let bytes_per_tok = if em.max_context > 0 && s.size_bytes % em.max_context == 0 {
                let per_tok = s.size_bytes / em.max_context;
                if per_tok % 4 == 0 {
                    kv_row_bytes = per_tok / 4;
                }
                per_tok
            } else {
                4 * 272
            };
            let cap = if bytes_per_tok > 0 { s.size_bytes / bytes_per_tok } else { 0 };
            kv_slot_cap = Some(kv_slot_cap.map_or(cap, |c| c.min(cap)));
            if cap < requested_ctx {
                return Err(format!(
                    "shared slot '{}' size {} B only holds {} tokens < requested --max-context {}",
                    s.name, s.size_bytes, cap, requested_ctx
                ));
            }
        } else if s.name.starts_with("cache_kg_") && requested_ctx > em.qsa_sparse_threshold {
            // 1 kv_head * 128 dims * 2 B (fp16) = 256 B/token
            let cap = s.size_bytes / (128 * 2);
            if cap < requested_ctx {
                return Err(format!(
                    "shared slot '{}' size {} B only holds {} tokens < requested --max-context {}",
                    s.name, s.size_bytes, cap, requested_ctx
                ));
            }
        } else if s.name.starts_with("cache_kp_") && requested_ctx > em.qsa_sparse_threshold {
            let cap_pools = s.size_bytes / (128 * 2);
            if cap_pools < need_pools {
                return Err(format!(
                    "shared slot '{}' size {} B only holds {} pools < required {} pools for --max-context {}",
                    s.name, s.size_bytes, cap_pools, need_pools, requested_ctx
                ));
            }
        }
    }

    // 2. Scan all sub-graph manifests for compiled QSA N/P bounds and freqs_cis length.
    let mut dirs: Vec<String> = Vec::new();
    for opt in [
        &em.prefill_dir,
        &em.prefill_sparse_dir,
        &em.prefill_tail_dir,
        &em.prefill_tail_sparse_dir,
        &em.verify_sparse_dir,
        &em.verify_greedy_dir,
        &em.verify_greedy_sparse_dir,
        &em.verify_tree_dir,
        &em.verify_tree_sparse_dir,
        &em.verify_tree_t6_dir,
        &em.verify_tree_sparse_t6_dir,
        &em.verify_tree_t4_dir,
        &em.verify_tree_sparse_t4_dir,
        &em.commit_leaf_dir,
        &em.commit_leaf_sparse_dir,
        &em.commit_leaf_t6_dir,
        &em.commit_leaf_sparse_t6_dir,
        &em.commit_leaf_t4_dir,
        &em.commit_leaf_sparse_t4_dir,
    ] {
        if let Some(r) = opt {
            dirs.push(r.clone());
        }
    }
    dirs.push(em.verify_dir.clone());
    for kb in em.k_bundles.values() {
        dirs.push(kb.verify_dir.clone());
        if let Some(ref r) = kb.verify_sparse_dir { dirs.push(r.clone()); }
        if let Some(ref r) = kb.verify_greedy_dir { dirs.push(r.clone()); }
        if let Some(ref r) = kb.verify_greedy_sparse_dir { dirs.push(r.clone()); }
    }

    let mut min_n: Option<usize> = None;
    let mut min_p: Option<usize> = None;
    let mut freqs_pos: Option<usize> = None;
    let mut seen: HashSet<String> = HashSet::new();
    for rel in dirs {
        if !seen.insert(rel.clone()) {
            continue;
        }
        let mp = engine_dir.join(&rel).join("manifest.json");
        if !mp.is_file() {
            continue;
        }
        let m = Manifest::load(&mp)?;
        for k in &m.kernels {
            if let Some((nb, pb)) = parse_qsa_kernel_context_bounds(&k.name) {
                if let Some(n) = nb {
                    min_n = Some(min_n.map_or(n, |cur| cur.min(n)));
                    if n < requested_ctx {
                        return Err(format!(
                            "graph '{}' kernel '{}' has compiled KV bound N={} < requested --max-context {}",
                            rel, k.name, n, requested_ctx
                        ));
                    }
                }
                if let Some(p) = pb {
                    min_p = Some(min_p.map_or(p, |cur| cur.min(p)));
                    if p < need_pools {
                        return Err(format!(
                            "graph '{}' kernel '{}' has compiled pool bound P={} < required {} pools for --max-context {}",
                            rel, k.name, p, need_pools, requested_ctx
                        ));
                    }
                }
            }
        }
        // Check RoPE `freqs_cis` table size (stored either via `freqs_cis.bin` file_binding or >=1 MiB `init_file`).
        for b in &m.buffers {
            let is_freqs = b
                .file_binding
                .as_ref()
                .map(|fb| fb.path.ends_with("freqs_cis.bin"))
                .unwrap_or(false)
                || (b.init_file.is_some() && b.size_bytes >= 1024 * 1024);
            if is_freqs {
                let positions = b.size_bytes / (64 * 4);
                freqs_pos = Some(freqs_pos.map_or(positions, |cur| cur.min(positions)));
                if positions < requested_ctx {
                    return Err(format!(
                        "graph '{}' RoPE freqs_cis buffer (id={}, {} B) only covers {} positions < requested --max-context {}",
                        rel, b.id, b.size_bytes, positions, requested_ctx
                    ));
                }
            }
        }
    }

    Ok(BundleContextReport {
        bundle_max_context: em.max_context,
        effective_max_context: requested_ctx,
        min_kernel_n_phys: min_n,
        min_kernel_p_pools: min_p,
        n_kv_layers,
        kv_row_bytes,
        kv_slot_capacity_tokens: kv_slot_cap,
        freqs_capacity_positions: freqs_pos,
    })
}

/// Summary of runtime KV/indexer placement applied by `apply_kv_placement`.
#[derive(Debug, Clone)]
pub struct KvPlacementReport {
    pub kv_vram_bytes: usize,
    pub kv_host_bytes: usize,
    pub kp_vram_bytes: usize,
    pub kp_host_bytes: usize,
    pub kg_host_bytes: usize,
    pub dflash_vram_bytes: usize,
    pub vram_delta_bytes: i64,
}

/// Optionally override `host` placement flags on single-GPU (`AMD` / `AMD:0`) `kv_state_*` and
/// `cache_kp_*` shared slots BEFORE VRAM layout scanning and allocation.
pub fn apply_kv_placement(
    em: &mut EngineManifest,
    placement: KvPlacement,
) -> Result<KvPlacementReport, String> {
    let mut vram_before = 0usize;
    let mut vram_after = 0usize;
    let mut kv_vram_bytes = 0usize;
    let mut kv_host_bytes = 0usize;
    let mut kp_vram_bytes = 0usize;
    let mut kp_host_bytes = 0usize;
    let mut kg_host_bytes = 0usize;
    let mut dflash_vram_bytes = 0usize;

    for s in &mut em.shared_slots {
        let is_kv = s.name.starts_with("kv_state_");
        let is_kp = s.name.starts_with("cache_kp_");
        let is_kg = s.name.starts_with("cache_kg_");
        let is_df = s.name.starts_with("df_cache_");
        if !(is_kv || is_kp || is_kg || is_df) {
            continue;
        }
        let is_amd0 = s.device == "AMD" || s.device == "AMD:0" || s.device == "AMD:0:host";
        if !s.host && is_amd0 {
            vram_before += s.size_bytes;
        }
        if placement != KvPlacement::Bundle && (is_kv || is_kp || is_kg) {
            if !is_amd0 {
                return Err(format!(
                    "--kv-placement {} requires single-GPU AMD:0 KV slots, but '{}' is on '{}'",
                    placement.as_str(), s.name, s.device
                ));
            }
            let want_host = match (placement, is_kv, is_kp, is_kg) {
                (KvPlacement::Vram, true, _, _) => false,
                (KvPlacement::Vram, _, true, _) => false,
                (KvPlacement::Vram, _, _, true) => true,
                (KvPlacement::HostKpVram, true, _, _) => true,
                (KvPlacement::HostKpVram, _, true, _) => false,
                (KvPlacement::HostKpVram, _, _, true) => true,
                (KvPlacement::Host, _, _, _) => true,
                _ => s.host,
            };
            s.host = want_host;
            s.uncached = false;
            s.cpu_access = true;
            if s.device == "AMD:0:host" {
                s.device = "AMD:0".to_string();
            }
        }
        if !s.host && is_amd0 {
            vram_after += s.size_bytes;
        }
        if is_kv {
            if s.host { kv_host_bytes += s.size_bytes; } else { kv_vram_bytes += s.size_bytes; }
        } else if is_kp {
            if s.host { kp_host_bytes += s.size_bytes; } else { kp_vram_bytes += s.size_bytes; }
        } else if is_kg {
            kg_host_bytes += s.size_bytes;
        } else if is_df && !s.host {
            dflash_vram_bytes += s.size_bytes;
        }
    }

    match placement {
        KvPlacement::Bundle => {}
        KvPlacement::Vram => em.kv_device = "AMD:0".to_string(),
        KvPlacement::HostKpVram => em.kv_device = "AMD:0:host:kpvram".to_string(),
        KvPlacement::Host => em.kv_device = "AMD:0:host".to_string(),
    }

    Ok(KvPlacementReport {
        kv_vram_bytes,
        kv_host_bytes,
        kp_vram_bytes,
        kp_host_bytes,
        kg_host_bytes,
        dflash_vram_bytes,
        vram_delta_bytes: (vram_after as i64) - (vram_before as i64),
    })
}

impl Qwen4RustEngine {
    /// Open a complete exported Qwen4 engine bundle (`engine.json` + sub-graphs) + GGUF shards
    /// with default 256 MiB 4-way PLE RAM cache.
    pub fn open(engine_dir: &Path, gguf_path: &Path) -> Result<Self, String> {
        Self::open_with_ple_cache_mb(engine_dir, gguf_path, 256)
    }

    /// Open a complete exported Qwen4 engine bundle with an explicit PLE RAM cache size in MiB.
    pub fn open_with_ple_cache_mb(
        engine_dir: &Path,
        gguf_path: &Path,
        ple_cache_mb: usize,
    ) -> Result<Self, String> {
        Self::open_with_options(engine_dir, gguf_path, ple_cache_mb, 0)
    }

    /// Open a complete exported Qwen4 engine bundle with explicit PLE RAM cache (MiB)
    /// and optional dynamic MoE VRAM expansion (`vram_extra_mb`, requires `v8+` `_s8192_` kernels!).
    pub fn open_with_options(
        engine_dir: &Path,
        gguf_path: &Path,
        ple_cache_mb: usize,
        vram_extra_mb: usize,
    ) -> Result<Self, String> {
        Self::open_with_full_options(engine_dir, gguf_path, ple_cache_mb, vram_extra_mb, false)
    }

    /// Open a complete exported Qwen4 engine bundle with explicit PLE cache, dynamic MoE VRAM expansion,
    /// and optional `--gtt-2hop` zero-SDMA coherent `HostUncachedGtt` bridge!
    pub fn open_with_full_options(
        engine_dir: &Path,
        gguf_path: &Path,
        ple_cache_mb: usize,
        vram_extra_mb: usize,
        gtt_2hop: bool,
    ) -> Result<Self, String> {
        Self::open_with_engine_options(
            engine_dir,
            gguf_path,
            EngineOpenOptions {
                ple_cache_mb,
                vram_extra_mb,
                gtt_2hop,
                max_context: None,
                kv_placement: KvPlacement::Bundle,
            },
        )
    }

    /// Open a complete exported Qwen4 engine bundle with full options including `--max-context`
    /// bounds validation/clamping and runtime `--kv-placement` (`bundle|vram|host-kpvram|host`).
    pub fn open_with_engine_options(
        engine_dir: &Path,
        gguf_path: &Path,
        opts: EngineOpenOptions,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let ple_cache_mb = opts.ple_cache_mb;
        let vram_extra_mb = opts.vram_extra_mb;
        let gtt_2hop = opts.gtt_2hop;
        let mut em = EngineManifest::load(&engine_dir.join("engine.json"))?;
        if let Some(req_ctx) = opts.max_context {
            let ctx_rep = check_bundle_context_support(engine_dir, &em, req_ctx)?;
            em.max_context = ctx_rep.effective_max_context;
            eprintln!(
                "[qwen4-rs engine] Context guard OK (--max-context {} / bundle {}): kernel N={:?} P={:?}, kv_layers={} ({}B/row), freqs_pos={:?}",
                em.max_context,
                ctx_rep.bundle_max_context,
                ctx_rep.min_kernel_n_phys,
                ctx_rep.min_kernel_p_pools,
                ctx_rep.n_kv_layers,
                ctx_rep.kv_row_bytes,
                ctx_rep.freqs_capacity_positions,
            );
        } else if em.max_context > 32_768 {
            let ctx_rep = check_bundle_context_support(engine_dir, &em, em.max_context)?;
            eprintln!(
                "[qwen4-rs engine] Long-context bundle verified (ctx={}): kernel N={:?} P={:?}, kv_layers={} ({}B/row), freqs_pos={:?}",
                em.max_context,
                ctx_rep.min_kernel_n_phys,
                ctx_rep.min_kernel_p_pools,
                ctx_rep.n_kv_layers,
                ctx_rep.kv_row_bytes,
                ctx_rep.freqs_capacity_positions,
            );
        }
        let kv_rep = apply_kv_placement(&mut em, opts.kv_placement)?;
        if opts.kv_placement != KvPlacement::Bundle || em.max_context > 32_768 {
            eprintln!(
                "[qwen4-rs engine] KV layout (mode={}, kv_device={}): kv={:.1}MiB VRAM / {:.1}MiB host, kp={:.1}MiB VRAM / {:.1}MiB host, kg={:.1}MiB host, df_kv={:.2}MiB VRAM (VRAM delta={:+.1} MiB)",
                opts.kv_placement.as_str(),
                em.kv_device,
                kv_rep.kv_vram_bytes as f64 / 1048576.0,
                kv_rep.kv_host_bytes as f64 / 1048576.0,
                kv_rep.kp_vram_bytes as f64 / 1048576.0,
                kv_rep.kp_host_bytes as f64 / 1048576.0,
                kv_rep.kg_host_bytes as f64 / 1048576.0,
                kv_rep.dflash_vram_bytes as f64 / 1048576.0,
                kv_rep.vram_delta_bytes as f64 / 1048576.0,
            );
        }
        if vram_extra_mb > 0 {
            let plan = expand_moe_banks_vram(&mut em, vram_extra_mb)?;
            check_dynamic_vram_moe_support(engine_dir, &em, plan.max_vram_slots)?;
            eprintln!(
                "[qwen4-rs engine] Dynamic MoE VRAM expansion (--vram-extra-mb {}): +{} hot experts ({:.2} MiB VRAM, per-bank +{:?}, max_vram_slots={}, freed {:.2} MiB RAM!)",
                vram_extra_mb,
                plan.total_added_slots,
                plan.added_vram_bytes as f64 / (1024.0 * 1024.0),
                plan.added_slots_per_bank,
                plan.max_vram_slots,
                plan.added_vram_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        let is_exl3 = gguf_path.is_dir()
            || em.weight_format.as_deref() == Some("exl3_safetensors");
        let weights = ModelWeights::open_auto(gguf_path, is_exl3, 16)?;
        let tokenizer = if is_exl3 {
            Qwen4Tokenizer::from_hf_dir(gguf_path)?
        } else {
            Qwen4Tokenizer::from_gguf(gguf_path)?
        };

        // Only preload CPU Exl3TokenEmbedTable when the exported graph expects an FP16 embed input slot
        // (standard `v12-exl3` runs `rdna3_exl3_embed_k6_256` directly on GPU from AMD:0:host GTT -> 0 CPU RAM!).
        let needs_cpu_embed = em.shared_slots.iter().any(|s| {
            s.name == "io_input_embeds"
                || s.name == "io_token_embeds"
                || s.name == "io_emb"
                || s.name.ends_with("_embeds")
        });
        let exl3_embed = if needs_cpu_embed {
            if let Some((store, _)) = weights.as_exl3() {
                let ekey = em
                    .embed_key
                    .as_deref()
                    .unwrap_or("model.language_model.embed_tokens");
                let tr_key = format!("{}.trellis", ekey);
                if store.tensors.contains_key(&tr_key) {
                    Some(Exl3TokenEmbedTable::open_from_store(store, ekey, true)?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let ple_cache = if is_exl3 {
            let ple_fname = em
                .ple
                .as_ref()
                .and_then(|p| p.file.as_deref())
                .unwrap_or("ngram_embedding.safetensors");
            let ple_path = {
                let p = if Path::new(ple_fname).is_absolute() {
                    PathBuf::from(ple_fname)
                } else {
                    gguf_path.join(ple_fname)
                };
                if p.is_file() {
                    p
                } else if let Some(abs_p) = em.ple.as_ref().and_then(|ps| ps.path.as_deref()) {
                    PathBuf::from(abs_p)
                } else {
                    p
                }
            };
            if ple_path.is_file() {
                let c = PlePreadCache::from_exl3_ngram(&ple_path, ple_cache_mb)?;
                if let Some(ref mut pspec) = em.ple {
                    if pspec.multipliers.is_empty() {
                        pspec.multipliers = c.exl3_layer_multipliers.clone();
                    }
                    if pspec.vocab_sizes.is_empty() {
                        pspec.vocab_sizes = c.exl3_head_vocab_sizes.clone();
                    }
                    if pspec.row_bytes == 0 {
                        pspec.row_bytes = c.row_bytes;
                    }
                }
                Some(c)
            } else {
                None
            }
        } else if let Some((gguf, _)) = weights.as_gguf() {
            if gguf.tensors.contains_key("per_layer_token_embd.weight") {
                Some(PlePreadCache::from_gguf(gguf, ple_cache_mb)?)
            } else {
                None
            }
        } else {
            None
        };

        let moe_cache = if let Some((gguf, _)) = weights.as_gguf() {
            if em.moe_banks.is_empty() && gguf.tensors.contains_key("blk.0.ffn_gate_exps.weight") {
                let mut mcfg = ExclusiveCacheConfig::default();
                if em.n_layers > 0 && em.n_layers <= 40 {
                    mcfg.num_layers = em.n_layers;
                }
                Some(ExclusiveMoECache::from_gguf(gguf, mcfg)?)
            } else {
                None
            }
        } else {
            None
        };

        let mut rt = KfdRuntime::open()?;

        // 0. Pre-scan all sub-graphs to allocate ONE shared per-device internal VRAM scratch arena,
        //    ONE shared per-device hardware private scratch ring, and verify decode-only rollback aliasing!
        let vram_scan = scan_engine_vram_layout(engine_dir, &em);
        let mut shared_pool = SharedGraphMemory::new();
        shared_pool.gtt_2hop = gtt_2hop;
        let mut dev_keys: Vec<usize> = vram_scan.max_scratch_by_dev.keys().copied().collect();
        dev_keys.sort_unstable();
        for di in dev_keys {
            let sz = vram_scan.max_scratch_by_dev[&di];
            if sz > 0 && di < rt.devices.len() {
                let arena = rt.devices[di].alloc(sz, AllocKind::VramDeviceOnly)?;
                shared_pool.scratch_arena_sizes.insert(di, sz);
                shared_pool.scratch_arenas.insert(di, arena);
            }
        }
        let mut priv_keys: Vec<usize> = vram_scan.max_private_by_dev.keys().copied().collect();
        priv_keys.sort_unstable();
        for di in priv_keys {
            let psize = vram_scan.max_private_by_dev[&di];
            if psize > 0 && di < rt.devices.len() {
                let _ = shared_pool.ensure_private_scratch_ring(&mut rt, di, psize)?;
            }
        }
        let scratch_amd0_sz = shared_pool.scratch_arena_sizes.get(&0).copied().unwrap_or(0);
        let scratch_amd0_va = shared_pool.scratch_arenas.get(&0).map(|b| b.va).unwrap_or(0);

        // 1. Allocate all shared persistent runtime_slots once (with Tier-1 rollback-into-prefill-scratch aliasing!)
        let mut shared_slots: HashMap<String, KfdBuffer> = HashMap::new();
        let mut ext_vas: HashMap<String, u64> = HashMap::new();
        let alias_plan = plan_shared_slot_aliasing_with_scratch(
            &em.shared_slots,
            scratch_amd0_sz,
            vram_scan.decode_max_scratch_amd0,
            vram_scan.prefill_touches_rb,
        );
        for (slot_name, byte_off) in &alias_plan.scratch_amd0_bindings {
            ext_vas.insert(slot_name.clone(), scratch_amd0_va + (*byte_off as u64));
        }
        let total_reclaimed_b = alias_plan.rb_reclaimed_bytes
            + alias_plan.rb_scratch_reclaimed_bytes
            + alias_plan.aux_reclaimed_bytes;
        if total_reclaimed_b > 0 {
            eprintln!(
                "[qwen4-rs engine] Shared-slot aliasing reclaimed {:.2} MiB AMD:0 VRAM (rb_pool={:.2} MiB, rb_in_scratch={:.2} MiB @ +{:.2}..{:.2} MiB [decode_max={:.2} MiB], aux_pool={:.2} MiB)!",
                total_reclaimed_b as f64 / (1024.0 * 1024.0),
                alias_plan.rb_reclaimed_bytes as f64 / (1024.0 * 1024.0),
                alias_plan.rb_scratch_reclaimed_bytes as f64 / (1024.0 * 1024.0),
                alias_plan.scratch_rb_base as f64 / (1024.0 * 1024.0),
                alias_plan.scratch_rb_end as f64 / (1024.0 * 1024.0),
                vram_scan.decode_max_scratch_amd0 as f64 / (1024.0 * 1024.0),
                alias_plan.aux_reclaimed_bytes as f64 / (1024.0 * 1024.0),
            );
        }

        for bspec in &alias_plan.backings {
            let dev_idx = rt.device_index(&bspec.device)?;
            let kind = if bspec.host && bspec.uncached {
                AllocKind::HostUncachedGtt
            } else if bspec.host {
                AllocKind::HostUserptr
            } else if bspec.cpu_access {
                AllocKind::VramRebar
            } else {
                AllocKind::VramDeviceOnly
            };
            let mut kbuf = match rt.devices[dev_idx].alloc(bspec.size_bytes.max(4096), kind) {
                Ok(b) => b,
                Err(_) if kind == AllocKind::HostUserptr => {
                    rt.devices[dev_idx].alloc(bspec.size_bytes.max(4096), AllocKind::HostUncachedGtt)?
                }
                Err(e) => {
                    return Err(format!(
                        "alloc shared slot {} ({} B, {:?}, dev={}): {}",
                        bspec.key, bspec.size_bytes, kind, bspec.device, e
                    ))
                }
            };
            let is_moe_bank = bspec.kind.starts_with("moe_vram_bank") || bspec.kind.starts_with("moe_ram_bank");
            // Fresh anonymous mmap (`HostUserptr`) for large KV/indexer slots is guaranteed zero-initialized
            // by POSIX; skipping redundant CPU `fill(0)` saves ~300ms cold-boot on 1.68 GiB host KV at 128K!
            let is_zero_anon_kv = kind == AllocKind::HostUserptr
                && (bspec.key.starts_with("kv_state_") || bspec.key.starts_with("cache_kg_"));
            if kbuf.cpu_ptr.is_some() && !is_moe_bank && !is_zero_anon_kv {
                if bspec.key.starts_with("moe_prefill_log") || bspec.key.starts_with("moe_route_log") {
                    kbuf.slice_mut()?.fill(0xFF); // -1i32 sentinel!
                } else {
                    kbuf.slice_mut()?.fill(0);
                }
            }
            let skip_peer_map = bspec.kind.starts_with("moe_ram_bank")
                || bspec.key.starts_with("kv_state_")
                || bspec.key.starts_with("cache_k");
            if bspec.host && !skip_peer_map && rt.devices.len() > 1 {
                for di in 0..rt.devices.len() {
                    let gid = rt.devices[di].topo.gpu_id;
                    if gid != kbuf.gpu_id {
                        let _ = kbuf.map_to_gpu(gid);
                    }
                }
            }
            let base_va = kbuf.va;
            for (slot_name, byte_off) in &bspec.bindings {
                ext_vas.insert(slot_name.clone(), base_va + (*byte_off as u64));
            }
            shared_slots.insert(bspec.key.clone(), kbuf);
        }

        // Initialize DFlash-2 cache_pos to -1_000_000i32 if present!
        if let Some(cpos) = shared_slots.get_mut("df_cache_pos") {
            let n_i32 = (cpos.size / 4).min(em.dflash_kv_window);
            let init_bytes: Vec<u8> = (0..n_i32).flat_map(|_| (-1_000_000i32).to_le_bytes()).collect();
            cpos.write_bytes(0, &init_bytes)?;
        }

        // 2. Parallel-load Exclusive MoE banks from GGUF + initialize coherent slot maps + MultiBankMoECtrl!
        let has_single_moe_banks = shared_slots.contains_key("moe_vram_bank_0")
            && shared_slots.contains_key("moe_ram_bank_0");
        let mut multi_moe: Option<MultiBankMoECtrl> = None;

        if !em.moe_banks.is_empty() {
            let t_moe = Instant::now();
            let mut gguf_jobs: Vec<(PathBuf, u64, usize, *mut u8, bool)> = Vec::new();
            let mut sm_vram_per_layer: Vec<Vec<i32>> = vec![vec![-1i32; em.n_experts]; em.n_layers];
            let mut sm_ram_per_layer: Vec<Vec<i32>> = vec![vec![-1i32; em.n_experts]; em.n_layers];
            let mut vram_owner: Vec<Vec<(usize, usize)>> = Vec::with_capacity(em.moe_banks.len());
            let mut ram_owner: Vec<Vec<(usize, usize)>> = Vec::with_capacity(em.moe_banks.len());
            let mut max_3proj_bytes = 0usize;
            let mut total_vram_assigned = 0usize;
            let mut total_ram_assigned = 0usize;
            let mut exl3_loaded_bytes = 0usize;

            for bank in &em.moe_banks {
                let bank_3proj: usize = bank.projs.iter().map(|p| p.expert_bytes).sum();
                max_3proj_bytes = max_3proj_bytes.max(bank_3proj);
                let mut v_own = vec![(0usize, 0usize); bank.n_vram_slots];
                let mut r_own = vec![(0usize, 0usize); bank.n_ram_slots];

                let n_l = bank.layer_ids.len().max(1);
                let base_v = bank.n_vram_slots / n_l;
                let extra_v = bank.n_vram_slots % n_l;
                let mut vram_cursor = 0usize;
                let mut ram_cursor = 0usize;
                let bank_is_exl3 = weights.is_exl3()
                    || bank.source_format.as_deref() == Some("exl3_packed_proj");
                let mut exl3_jobs: Vec<MoeExpertLoadJob> = if bank_is_exl3 {
                    Vec::with_capacity(bank.layer_ids.len() * em.n_experts)
                } else {
                    Vec::new()
                };

                for (li, &layer_id) in bank.layer_ids.iter().enumerate() {
                    let v_quota = base_v + usize::from(li < extra_v);
                    for eid in 0..em.n_experts {
                        let (vs, rs) = if eid < v_quota {
                            let v = vram_cursor;
                            vram_cursor += 1;
                            total_vram_assigned += 1;
                            if v < v_own.len() {
                                v_own[v] = (layer_id, eid);
                            }
                            (v as i32, -1i32)
                        } else {
                            let r = ram_cursor;
                            ram_cursor += 1;
                            total_ram_assigned += 1;
                            if r < r_own.len() {
                                r_own[r] = (layer_id, eid);
                            }
                            (-1i32, r as i32)
                        };
                        if layer_id < em.n_layers {
                            sm_vram_per_layer[layer_id][eid] = vs;
                            sm_ram_per_layer[layer_id][eid] = rs;
                        }
                        if bank_is_exl3 {
                            let mut proj_dsts = Vec::with_capacity(bank.projs.len());
                            for proj in &bank.projs {
                                let eb = proj.expert_bytes;
                                if vs >= 0 {
                                    if let Some(vb) = shared_slots.get(&proj.vram_slot) {
                                        let vptr = vb.cpu_ptr.ok_or_else(|| format!("{} not CPU-mapped", proj.vram_slot))?;
                                        let dst_off = (vs as usize) * eb;
                                        if dst_off + eb <= vb.size {
                                            proj_dsts.push((unsafe { vptr.add(dst_off) }, eb, true));
                                        }
                                    }
                                } else if rs >= 0 {
                                    if let Some(rb) = shared_slots.get(&proj.ram_slot) {
                                        let rptr = rb.cpu_ptr.ok_or_else(|| format!("{} not CPU-mapped", proj.ram_slot))?;
                                        let dst_off = (rs as usize) * eb;
                                        if dst_off + eb <= rb.size {
                                            proj_dsts.push((unsafe { rptr.add(dst_off) }, eb, false));
                                        }
                                    }
                                }
                            }
                            if proj_dsts.len() == bank.projs.len() {
                                exl3_jobs.push(MoeExpertLoadJob {
                                    layer: layer_id,
                                    eid,
                                    proj_dsts,
                                });
                            }
                        } else {
                            let (gguf, _) = weights.as_gguf().ok_or_else(|| {
                                "GGUF MoE bank requires GGUF weights".to_string()
                            })?;
                            for proj in &bank.projs {
                                let tname = format!("blk.{}.ffn_{}_exps.weight", layer_id, proj.name);
                                let tinfo = gguf.tensors.get(&tname).ok_or_else(|| {
                                    format!("missing GGUF tensor {} for MoE bank {}", tname, bank.group_id)
                                })?;
                                let eb = proj.expert_bytes;
                                let src_off = tinfo.abs_file_offset + (eid as u64) * (eb as u64);
                                if vs >= 0 {
                                    if let Some(vb) = shared_slots.get(&proj.vram_slot) {
                                        let vptr = vb.cpu_ptr.ok_or_else(|| format!("{} not CPU-mapped", proj.vram_slot))?;
                                        let dst_off = (vs as usize) * eb;
                                        if dst_off + eb <= vb.size {
                                            gguf_jobs.push((tinfo.shard_path.clone(), src_off, eb, unsafe { vptr.add(dst_off) }, true));
                                        }
                                    }
                                } else if rs >= 0 {
                                    if let Some(rb) = shared_slots.get(&proj.ram_slot) {
                                        let rptr = rb.cpu_ptr.ok_or_else(|| format!("{} not CPU-mapped", proj.ram_slot))?;
                                        let dst_off = (rs as usize) * eb;
                                        if dst_off + eb <= rb.size {
                                            gguf_jobs.push((tinfo.shard_path.clone(), src_off, eb, unsafe { rptr.add(dst_off) }, false));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !exl3_jobs.is_empty() {
                    let (store, exl3_ldr) = weights.as_exl3().ok_or_else(|| {
                        "EXL3 MoE bank requires EXL3 safetensors weights".to_string()
                    })?;
                    let tmpl = bank
                        .tensor_prefix
                        .as_deref()
                        .unwrap_or("model.language_model.layers.{L}.mlp.experts.{E}");
                    let proj_names: Vec<String> = bank
                        .projs
                        .iter()
                        .map(|p| p.hf_proj.clone().unwrap_or_else(|| p.name.clone()))
                        .collect();
                    exl3_loaded_bytes += unsafe {
                        exl3_ldr.load_moe_experts_packed_proj(store, tmpl, &proj_names, &exl3_jobs)?
                    };
                }
                vram_owner.push(v_own);
                ram_owner.push(r_own);
            }

            if !gguf_jobs.is_empty() {
                let (_, loader) = weights.as_gguf().unwrap();
                let loaded = loader.load_jobs(&gguf_jobs)?;
                eprintln!(
                    "[qwen4-rs engine] Parallel-loaded {:.2} GiB into {} GGUF MoE banks ({} VRAM XOR {} RAM experts) in {:.2}s!",
                    loaded as f64 / (1024.0 * 1024.0 * 1024.0),
                    em.moe_banks.len(),
                    total_vram_assigned,
                    total_ram_assigned,
                    t_moe.elapsed().as_secs_f64(),
                );
            } else if exl3_loaded_bytes > 0 {
                eprintln!(
                    "[qwen4-rs engine] Coalesced 1-pread/expert loaded {:.2} GiB into {} EXL3 MoE bank(s) ({} VRAM XOR {} RAM experts) in {:.2}s!",
                    exl3_loaded_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    em.moe_banks.len(),
                    total_vram_assigned,
                    total_ram_assigned,
                    t_moe.elapsed().as_secs_f64(),
                );
            }

            for l in 0..em.n_layers {
                let v_bytes: Vec<u8> = sm_vram_per_layer[l].iter().flat_map(|v| v.to_le_bytes()).collect();
                let r_bytes: Vec<u8> = sm_ram_per_layer[l].iter().flat_map(|v| v.to_le_bytes()).collect();
                if let Some(buf) = shared_slots.get_mut(&format!("moe_slot_map_vram_{}", l)) {
                    let n = v_bytes.len().min(buf.size);
                    buf.write_bytes(0, &v_bytes[..n])?;
                }
                if let Some(buf) = shared_slots.get_mut(&format!("moe_slot_map_ram_{}", l)) {
                    let n = r_bytes.len().min(buf.size);
                    buf.write_bytes(0, &r_bytes[..n])?;
                }
                if let Some(buf) = shared_slots.get_mut(&format!("moe_slot_map_ram_rdev_{}", l)) {
                    let n = r_bytes.len().min(buf.size);
                    buf.write_bytes(0, &r_bytes[..n])?;
                }
            }
            if let Some(buf) = shared_slots.get_mut("moe_slot_map_vram") {
                let all_v: Vec<u8> = sm_vram_per_layer.iter().flat_map(|row| row.iter()).flat_map(|v| v.to_le_bytes()).collect();
                let n = all_v.len().min(buf.size);
                buf.write_bytes(0, &all_v[..n])?;
            }
            if let Some(buf) = shared_slots.get_mut("moe_slot_map_ram") {
                let all_r: Vec<u8> = sm_ram_per_layer.iter().flat_map(|row| row.iter()).flat_map(|v| v.to_le_bytes()).collect();
                let n = all_r.len().min(buf.size);
                buf.write_bytes(0, &all_r[..n])?;
            }

            // Preallocate batched SDMA6 staging (up to 16 experts × ~1.7 MiB = ~27 MiB HostUncachedGtt) + signal!
            let max_batch = 16usize;
            let stg_bytes = (max_batch * max_3proj_bytes.max(4096)).max(4096);
            let sdma_stg = rt.devices[0].alloc(stg_bytes, AllocKind::HostUncachedGtt)?;
            let mut sdma_sig = rt.devices[0].alloc(64, AllocKind::HostUncachedGtt)?;
            sdma_sig.slice_mut()?.fill(0);

            multi_moe = Some(MultiBankMoECtrl::new(
                em.moe_banks.clone(),
                em.n_layers,
                em.n_experts,
                em.k_active,
                sm_vram_per_layer,
                sm_ram_per_layer,
                vram_owner,
                ram_owner,
                Some(sdma_stg),
                Some(sdma_sig),
                max_batch,
                max_3proj_bytes,
            ));
        } else if let Some(ref mc) = moe_cache {
            if has_single_moe_banks {
                let (_, loader) = weights.as_gguf().ok_or_else(|| "legacy MoE requires GGUF".to_string())?;
                let mut jobs: Vec<(PathBuf, u64, usize, *mut u8, bool)> = Vec::new();
                for pi in 0..3 {
                    let vname = format!("moe_vram_bank_{}", pi);
                    let rname = format!("moe_ram_bank_{}", pi);
                    if let (Some(vb), Some(rb)) = (shared_slots.get(&vname), shared_slots.get(&rname)) {
                        let vptr = vb.cpu_ptr.ok_or_else(|| format!("{} not CPU-mapped", vname))?;
                        let rptr = rb.cpu_ptr.ok_or_else(|| format!("{} not CPU-mapped", rname))?;
                        for (l, lspec) in mc.layers.iter().enumerate() {
                            let proj = &lspec.projs[pi];
                            let eb = proj.expert_bytes;
                            for e in 0..mc.cfg.num_experts {
                                let flat = l * mc.cfg.num_experts + e;
                                let src_off = proj.base_offset + (e as u64) * (eb as u64);
                                let vs = mc.slot_map_vram[flat];
                                let rs = mc.slot_map_ram[flat];
                                if vs >= 0 {
                                    let dst_off = (vs as usize) * eb;
                                    if dst_off + eb <= vb.size {
                                        jobs.push((proj.shard_path.clone(), src_off, eb, unsafe { vptr.add(dst_off) }, true));
                                    }
                                } else if rs >= 0 {
                                    let dst_off = (rs as usize) * eb;
                                    if dst_off + eb <= rb.size {
                                        jobs.push((proj.shard_path.clone(), src_off, eb, unsafe { rptr.add(dst_off) }, false));
                                    }
                                }
                            }
                        }
                    }
                }
                if !jobs.is_empty() {
                    let loaded = loader.load_jobs(&jobs)?;
                    eprintln!(
                        "[qwen4-rs engine] Parallel-loaded {:.2} GiB into exclusive MoE VRAM XOR RAM banks!",
                        loaded as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                }
            }

            if let Some(smv) = shared_slots.get_mut("moe_slot_map_vram") {
                let bytes: Vec<u8> = mc.slot_map_vram.iter().flat_map(|v| v.to_le_bytes()).collect();
                let n = bytes.len().min(smv.size);
                smv.write_bytes(0, &bytes[..n])?;
            }
            let ram_bytes: Vec<u8> = mc.slot_map_ram.iter().flat_map(|v| v.to_le_bytes()).collect();
            if let Some(smr) = shared_slots.get_mut("moe_slot_map_ram") {
                let n = ram_bytes.len().min(smr.size);
                smr.write_bytes(0, &ram_bytes[..n])?;
            }
        }

        let (sdma_evict_staging, sdma_evict_sig) = if has_single_moe_banks {
            if let Some(ref mc) = moe_cache {
                let stg = rt.devices[0].alloc(mc.expert_bytes_per_slot.max(4096), AllocKind::HostUncachedGtt)?;
                let mut sig = rt.devices[0].alloc(64, AllocKind::HostUncachedGtt)?;
                sig.slice_mut()?.fill(0);
                (Some(stg), Some(sig))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        // 3. Load all sub-graphs sharing slots + scratch arena + executable code slabs +
        //    private scratch rings + dense GGUF + file_bindings + deduped read-only init_file constants!

        let load_opt = |rel: &Option<String>,
                        base_off: usize,
                        rt: &mut KfdRuntime,
                        pool: &mut SharedGraphMemory|
         -> Result<Option<AotGraphRunner>, String> {
            match rel {
                Some(r) => Ok(Some(AotGraphRunner::load_with_pool_and_weights(
                    rt,
                    &engine_dir.join(r),
                    Some(&weights),
                    Some(&ext_vas),
                    Some(pool),
                    base_off,
                )?)),
                None => Ok(None),
            }
        };

        let prefill_runner = load_opt(&em.prefill_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
        let prefill_sparse_runner = load_opt(&em.prefill_sparse_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
        let prefill_tail_runner = load_opt(&em.prefill_tail_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
        let prefill_tail_sparse_runner = load_opt(&em.prefill_tail_sparse_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
        let project_last_runner = load_opt(&em.project_last_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
        let commit_prefill_runner = load_opt(&em.commit_prefill_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
        let commit_prefill_sparse_runner = if em.commit_prefill_sparse_dir.is_some()
            && em.commit_prefill_sparse_dir != em.commit_prefill_dir
        {
            load_opt(&em.commit_prefill_sparse_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?
        } else {
            None
        };
        let commit_prefill_tail_runner = load_opt(&em.commit_prefill_tail_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
        let mut tree_bundles: HashMap<usize, TreeBundleRunners> = HashMap::new();
        let tree_specs: &[(
            usize,
            &Option<String>,
            &Option<String>,
            &Option<String>,
            &Option<String>,
            &Option<String>,
            &Option<String>,
        )] = &[
            (
                if em.tree_verify_t4 >= 2 { em.tree_verify_t4 } else { 4 },
                &em.draft_tree_t4_dir,
                &em.verify_tree_t4_dir,
                &em.verify_tree_sparse_t4_dir,
                &em.commit_leaf_t4_dir,
                &em.commit_leaf_sparse_t4_dir,
                &em.commit_decode_tree_t4_dir,
            ),
            (
                if em.tree_verify_t6 >= 2 { em.tree_verify_t6 } else { 6 },
                &em.draft_tree_t6_dir,
                &em.verify_tree_t6_dir,
                &em.verify_tree_sparse_t6_dir,
                &em.commit_leaf_t6_dir,
                &em.commit_leaf_sparse_t6_dir,
                &em.commit_decode_tree_t6_dir,
            ),
            (
                if em.tree_verify_t >= 2 { em.tree_verify_t } else { 8 },
                &em.draft_tree_dir,
                &em.verify_tree_dir,
                &em.verify_tree_sparse_dir,
                &em.commit_leaf_dir,
                &em.commit_leaf_sparse_dir,
                &em.commit_decode_tree_dir,
            ),
        ];
        for &(t_sz, d_dir, v_dir, vs_dir, cl_dir, cls_dir, cd_dir) in tree_specs {
            let dt = load_opt(d_dir, SCRATCH_OFF_DRAFT, &mut rt, &mut shared_pool)?;
            let vt = load_opt(v_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
            let vts = load_opt(vs_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
            let cl = load_opt(cl_dir, SCRATCH_OFF_REWIND, &mut rt, &mut shared_pool)?;
            let cls = load_opt(cls_dir, SCRATCH_OFF_REWIND, &mut rt, &mut shared_pool)?;
            let cdt = load_opt(cd_dir, SCRATCH_OFF_COMMIT_DECODE, &mut rt, &mut shared_pool)?;
            if let (Some(draft_tree_runner), Some(verify_tree_runner), Some(commit_leaf_runner), Some(commit_decode_tree_runner)) =
                (dt, vt, cl, cdt)
            {
                let verify_k = (t_sz.saturating_sub(1)).min(7).max(1);
                let u_slot = draft_tree_runner
                    .find_input_slot("io_df_u")
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("io_df_u_{}", verify_k));
                let out_slot = draft_tree_runner
                    .find_output_slot("io_df_tree_packed")
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "io_df_tree_packed".to_string());
                let meta_slot = verify_tree_runner
                    .find_input_slot("io_tree_meta")
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "io_tree_meta".to_string());
                let commit_meta_slot = commit_leaf_runner
                    .find_input_slot("io_commit_meta")
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "io_commit_meta".to_string());
                tree_bundles.insert(
                    t_sz,
                    TreeBundleRunners {
                        t_tree: t_sz,
                        verify_k,
                        draft_tree_runner,
                        verify_tree_runner,
                        verify_tree_sparse_runner: vts,
                        commit_leaf_runner,
                        commit_leaf_sparse_runner: cls,
                        commit_decode_tree_runner,
                        u_slot,
                        out_slot,
                        meta_slot,
                        commit_meta_slot,
                    },
                );
            }
        }

        let mut k_bundles: HashMap<usize, KBundleRunners> = HashMap::new();
        let mut draft_runners: HashMap<usize, AotGraphRunner> = HashMap::new();
        let mut verify_runner: Option<AotGraphRunner> = None;
        let mut rewind_runners: HashMap<usize, AotGraphRunner> = HashMap::new();

        if em.drafter == "dflash2" {
            let mut k_keys: Vec<usize> = em.k_bundles.keys().copied().collect();
            k_keys.sort_unstable();
            for kv in k_keys {
                let spec = &em.k_bundles[&kv];
                let d_run = AotGraphRunner::load_with_pool_and_weights(
                    &mut rt,
                    &engine_dir.join(&spec.draft_dir),
                    Some(&weights),
                    Some(&ext_vas),
                    Some(&mut shared_pool),
                    SCRATCH_OFF_DRAFT,
                )?;
                let dg_run = load_opt(&spec.draft_greedy_dir, SCRATCH_OFF_DRAFT, &mut rt, &mut shared_pool)?;
                let v_run = AotGraphRunner::load_with_pool_and_weights(
                    &mut rt,
                    &engine_dir.join(&spec.verify_dir),
                    Some(&weights),
                    Some(&ext_vas),
                    Some(&mut shared_pool),
                    SCRATCH_OFF_MAIN,
                )?;
                let vsp_run = load_opt(&spec.verify_sparse_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
                let vg_run = load_opt(&spec.verify_greedy_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
                let vgsp_run = load_opt(&spec.verify_greedy_sparse_dir, SCRATCH_OFF_MAIN, &mut rt, &mut shared_pool)?;
                let cd_run = load_opt(&spec.commit_decode_dir, SCRATCH_OFF_COMMIT_DECODE, &mut rt, &mut shared_pool)?;
                let mut kb_rew = HashMap::new();
                let mut rkeys: Vec<usize> = spec.rewind_dirs.keys().copied().collect();
                rkeys.sort_unstable();
                for nk in rkeys {
                    let rel = &spec.rewind_dirs[&nk];
                    let rr = AotGraphRunner::load_with_pool_and_weights(
                        &mut rt,
                        &engine_dir.join(rel),
                        Some(&weights),
                        Some(&ext_vas),
                        Some(&mut shared_pool),
                        SCRATCH_OFF_REWIND,
                    )?;
                    kb_rew.insert(nk, rr);
                }
                k_bundles.insert(
                    kv,
                    KBundleRunners {
                        n_draft: kv,
                        draft_runner: d_run,
                        draft_greedy_runner: dg_run,
                        verify_runner: v_run,
                        verify_sparse_runner: vsp_run,
                        verify_greedy_runner: vg_run,
                        verify_greedy_sparse_runner: vgsp_run,
                        commit_decode_runner: cd_run,
                        rewind_runners: kb_rew,
                    },
                );
            }
        } else {
            let mut dkeys: Vec<usize> = em.draft_dirs.keys().copied().collect();
            dkeys.sort_unstable();
            for sl in dkeys {
                let rel = &em.draft_dirs[&sl];
                let runner = AotGraphRunner::load_with_pool_and_weights(
                    &mut rt,
                    &engine_dir.join(rel),
                    Some(&weights),
                    Some(&ext_vas),
                    Some(&mut shared_pool),
                    SCRATCH_OFF_DRAFT,
                )?;
                draft_runners.insert(sl, runner);
            }
            if !draft_runners.contains_key(&1) {
                let runner = AotGraphRunner::load_with_pool_and_weights(
                    &mut rt,
                    &engine_dir.join(&em.draft_dir),
                    Some(&weights),
                    Some(&ext_vas),
                    Some(&mut shared_pool),
                    SCRATCH_OFF_DRAFT,
                )?;
                draft_runners.insert(1, runner);
            }
            verify_runner = Some(AotGraphRunner::load_with_pool_and_weights(
                &mut rt,
                &engine_dir.join(&em.verify_dir),
                Some(&weights),
                Some(&ext_vas),
                Some(&mut shared_pool),
                SCRATCH_OFF_MAIN,
            )?);
            let mut rkeys: Vec<usize> = em.rewind_dirs.keys().copied().collect();
            rkeys.sort_unstable();
            for nk in rkeys {
                let rel = &em.rewind_dirs[&nk];
                let runner = AotGraphRunner::load_with_pool_and_weights(
                    &mut rt,
                    &engine_dir.join(rel),
                    Some(&weights),
                    Some(&ext_vas),
                    Some(&mut shared_pool),
                    SCRATCH_OFF_REWIND,
                )?;
                rewind_runners.insert(nk, runner);
            }
        }

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut kb_ks: Vec<usize> = k_bundles.keys().copied().collect();
        kb_ks.sort_unstable();
        let rec_scr_0 = shared_pool.reclaimed_scratch_amd0() as f64 / (1024.0 * 1024.0);
        let rec_ini_0 = shared_pool.reclaimed_init_amd0 as f64 / (1024.0 * 1024.0);
        let rec_code_0 = shared_pool.reclaimed_code_amd0() as f64 / (1024.0 * 1024.0);
        let rec_priv_0 = shared_pool.reclaimed_priv_scratch_amd0 as f64 / (1024.0 * 1024.0);
        let code_slabs_0 = shared_pool.code_slabs.get(&0).map(|v| v.len()).unwrap_or(0);
        eprintln!(
            "[qwen4-rs engine] VRAM pool reclaimed: AMD:0={:.2} MiB (scratch={:.2} + init={:.2} + code_slab={:.2} [{}/{} unique in {} BOs] + priv_scratch={:.2})",
            rec_scr_0 + rec_ini_0 + rec_code_0 + rec_priv_0,
            rec_scr_0,
            rec_ini_0,
            rec_code_0,
            shared_pool.code_misses_amd0,
            shared_pool.code_misses_amd0 + shared_pool.code_hits_amd0,
            code_slabs_0,
            rec_priv_0,
        );
        eprintln!(
            "[qwen4-rs engine] Ready {} [drafter={}, ctx={}, kv={}, chunk={}/{}, dyn_k={:?}@{:.2}] ({} shared slots, {} shared weights, {} deduped init, prefill={}, prefill_sparse={}, k_bundles={:?}) in {:.2} ms (ZERO Python!)",
            em.name,
            em.drafter,
            em.max_context,
            em.kv_device,
            em.chunk_size,
            em.sparse_chunk_size,
            em.dynamic_k_choices,
            em.dynamic_k_thresh,
            shared_slots.len(),
            shared_pool.gguf_and_file.len(),
            shared_pool.init_const.len(),
            prefill_runner.as_ref().map(|r| r.manifest.name.as_str()).unwrap_or("none"),
            prefill_sparse_runner.as_ref().map(|r| r.manifest.name.as_str()).unwrap_or("none"),
            kb_ks,
            load_ms,
        );

        Ok(Self {
            em,
            rt,
            weights,
            exl3_embed,
            tokenizer,
            ple_cache,
            moe_cache,
            moe_worker: if multi_moe.is_some() { Some(MoESwapWorker::new()) } else { None },
            multi_moe,
            shared_slots,
            _shared_pool: shared_pool,
            sdma_evict_staging,
            sdma_evict_sig,
            prefill_runner,
            prefill_sparse_runner,
            prefill_tail_runner,
            prefill_tail_sparse_runner,
            project_last_runner,
            commit_prefill_runner,
            commit_prefill_sparse_runner,
            commit_prefill_tail_runner,
            tree_bundles,
            k_bundles,
            draft_runners,
            verify_runner,
            rewind_runners,
            cached_ids: Vec::new(),
            pld_index: None,
            load_ms,
        })
    }

    /// Decode token IDs via CPU `Exl3TokenEmbedTable` into a target FP16 embedding slot (zero-padded).
    pub fn stage_exl3_token_embeds(&mut self, embed_slot_name: &str, tokens: &[i32]) -> Result<(), String> {
        let Some(ref et) = self.exl3_embed else {
            return Ok(());
        };
        let Some(buf) = self.shared_slots.get_mut(embed_slot_name) else {
            return Ok(());
        };
        let ds = buf.slice_mut()?;
        let row_bytes = et.hidden_size * 2;
        let max_toks = ds.len() / row_bytes;
        let n_toks = tokens.len().min(max_toks);
        let used = n_toks * row_bytes;
        if n_toks > 0 {
            et.decode_tokens_f16(&tokens[..n_toks], &mut ds[..used])?;
        }
        if used < ds.len() {
            ds[used..].fill(0);
        }
        Ok(())
    }

    fn maybe_stage_exl3_embeds_for_token_slot(&mut self, slot_name: &str, vals: &[i32]) -> Result<(), String> {
        if self.exl3_embed.is_none() || !slot_name.contains("token") {
            return Ok(());
        }
        let candidates = [
            slot_name.replace("_tokens", "_embeds"),
            slot_name.replace("io_tokens", "io_input_embeds"),
            slot_name.replace("io_tokens", "io_token_embeds"),
            "io_input_embeds".to_string(),
            "io_token_embeds".to_string(),
            "io_emb".to_string(),
        ];
        for cand in &candidates {
            if cand != slot_name && self.shared_slots.contains_key(cand) {
                self.stage_exl3_token_embeds(cand, vals)?;
                break;
            }
        }
        Ok(())
    }

    fn write_i32_slot(&mut self, slot_name: &str, vals: &[i32]) -> Result<(), String> {
        if let Some(buf) = self.shared_slots.get_mut(slot_name) {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let n = bytes.len().min(buf.size);
            buf.write_bytes(0, &bytes[..n])?;
        }
        self.maybe_stage_exl3_embeds_for_token_slot(slot_name, vals)
    }

    fn write_u32_slot(&mut self, slot_name: &str, vals: &[u32]) -> Result<(), String> {
        let Some(buf) = self.shared_slots.get_mut(slot_name) else {
            return Ok(());
        };
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let n = bytes.len().min(buf.size);
        buf.write_bytes(0, &bytes[..n])
    }

    fn write_f32_slot(&mut self, slot_name: &str, vals: &[f32]) -> Result<(), String> {
        let Some(buf) = self.shared_slots.get_mut(slot_name) else {
            return Ok(());
        };
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let n = bytes.len().min(buf.size);
        buf.write_bytes(0, &bytes[..n])
    }

    fn write_i32_slot_padded(&mut self, slot_name: &str, vals: &[i32]) -> Result<(), String> {
        if let Some(buf) = self.shared_slots.get_mut(slot_name) {
            let dst = buf.slice_mut()?;
            dst.fill(0);
            for (i, &v) in vals.iter().enumerate() {
                let off = i * 4;
                if off + 4 > dst.len() {
                    break;
                }
                dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        self.maybe_stage_exl3_embeds_for_token_slot(slot_name, vals)
    }

    fn copy_slot(&mut self, src_name: &str, dst_name: &str, max_bytes: usize, zero_tail: bool) -> Result<(), String> {
        let Some(src) = self.shared_slots.get(src_name) else {
            return Ok(());
        };
        let n = src.size.min(max_bytes);
        let tmp = src.slice()?[..n].to_vec();
        if let Some(dst) = self.shared_slots.get_mut(dst_name) {
            let m = n.min(dst.size);
            let ds = dst.slice_mut()?;
            ds[..m].copy_from_slice(&tmp[..m]);
            if zero_tail && m < ds.len() {
                ds[m..].fill(0);
            }
        }
        Ok(())
    }

    fn read_i32_slot(&self, slot_name: &str, count: usize) -> Result<Vec<i32>, String> {
        let buf = self
            .shared_slots
            .get(slot_name)
            .ok_or_else(|| format!("missing shared slot {}", slot_name))?;
        let raw = buf.slice()?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = i * 4;
            if off + 4 > raw.len() {
                break;
            }
            out.push(i32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
        }
        Ok(out)
    }

    fn read_f32_slot(&self, slot_name: &str, count: usize) -> Result<Vec<f32>, String> {
        let buf = self
            .shared_slots
            .get(slot_name)
            .ok_or_else(|| format!("missing shared slot {}", slot_name))?;
        let raw = buf.slice()?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = i * 4;
            if off + 4 > raw.len() {
                break;
            }
            out.push(f32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
        }
        Ok(out)
    }

    fn fill_ple_scratch(
        ple: &mut PlePreadCache,
        decoded_dtype: Option<&str>,
        row_ids: &[u64],
        slot_bytes_hint: usize,
        ple_scratch: &mut Vec<u8>,
    ) -> Result<usize, String> {
        if row_ids.is_empty() {
            return Ok(0);
        }
        if !ple.is_exl3_ngram() {
            let need_bytes = row_ids.len() * ple.row_bytes;
            if ple_scratch.len() < need_bytes {
                ple_scratch.resize(need_bytes, 0);
            }
            ple.fetch_rows(row_ids, &mut ple_scratch[..need_bytes])?;
            return Ok(need_bytes);
        }
        // EXL3 ngram PLE: honor explicit `ple.decoded_dtype` ("f32" / "f16" / "raw") from exl3_ple_meta,
        // falling back to slot byte stride auto-detection!
        let raw_bytes = row_ids.len() * ple.row_bytes;
        let f16_bytes = row_ids.len() * 256;
        let f32_bytes = row_ids.len() * 512;
        let want_f32 = match decoded_dtype {
            Some("f32") | Some("float32") => true,
            Some("f16") | Some("float16") | Some("raw") => false,
            _ => slot_bytes_hint >= f32_bytes && slot_bytes_hint % 512 == 0 && slot_bytes_hint != raw_bytes,
        };
        let want_f16 = match decoded_dtype {
            Some("f16") | Some("float16") => true,
            Some("f32") | Some("float32") | Some("raw") => false,
            _ => !want_f32 && slot_bytes_hint >= f16_bytes && slot_bytes_hint != raw_bytes,
        };
        if want_f32 {
            if ple_scratch.len() < f32_bytes {
                ple_scratch.resize(f32_bytes, 0);
            }
            ple.fetch_rows_decoded_f32_bytes(row_ids, &mut ple_scratch[..f32_bytes])?;
            Ok(f32_bytes)
        } else if want_f16 {
            if ple_scratch.len() < f16_bytes {
                ple_scratch.resize(f16_bytes, 0);
            }
            ple.fetch_rows_decoded_f16(row_ids, &mut ple_scratch[..f16_bytes])?;
            Ok(f16_bytes)
        } else {
            if ple_scratch.len() < raw_bytes {
                ple_scratch.resize(raw_bytes, 0);
            }
            ple.fetch_rows(row_ids, &mut ple_scratch[..raw_bytes])?;
            Ok(raw_bytes)
        }
    }

    /// Stage exact bit-for-bit Qwen4 PLE n-gram rows directly into `ple_input_staged_*<tag>*`!
    fn stage_ple_rows(
        &mut self,
        seq: &[i32],
        start_pos: usize,
        n_toks: usize,
        slot_tag: &str,
        ple_scratch: &mut Vec<u8>,
    ) -> Result<u128, String> {
        let (Some(ref ple_cfg), Some(ref mut ple)) = (&self.em.ple, &mut self.ple_cache) else {
            return Ok(0);
        };
        let t0 = Instant::now();
        let row_ids = compute_ple_row_ids(
            &ple_cfg.multipliers,
            &ple_cfg.vocab_sizes,
            ple_cfg.offset,
            ple_cfg.pad,
            ple_cfg.cut_at_pad,
            seq,
            start_pos,
            n_toks,
        );
        let slot_hint = self
            .shared_slots
            .iter()
            .find(|(sname, _)| sname.starts_with("ple_input_staged_") && sname.contains(slot_tag))
            .map(|(_, b)| b.size)
            .unwrap_or(0);
        let need_bytes = Self::fill_ple_scratch(ple, ple_cfg.decoded_dtype.as_deref(), &row_ids, slot_hint, ple_scratch)?;
        for (sname, buf) in self.shared_slots.iter_mut() {
            if sname.starts_with("ple_input_staged_") && sname.contains(slot_tag) {
                let ds = buf.slice_mut()?;
                let n = need_bytes.min(ds.len());
                ds[..n].copy_from_slice(&ple_scratch[..n]);
                if n < ds.len() {
                    ds[n..].fill(0);
                }
            }
        }
        Ok(t0.elapsed().as_nanos())
    }

    /// Stage PLE rows directly into explicit `slot_names` (discovered from a runner's manifest),
    /// falling back to substring tag matching if `slot_names` is empty.
    fn stage_ple_rows_into_slots(
        &mut self,
        seq: &[i32],
        start_pos: usize,
        n_toks: usize,
        slot_names: &[String],
        fallback_tag: &str,
        ple_scratch: &mut Vec<u8>,
    ) -> Result<u128, String> {
        if slot_names.is_empty() {
            return self.stage_ple_rows(seq, start_pos, n_toks, fallback_tag, ple_scratch);
        }
        let (Some(ref ple_cfg), Some(ref mut ple)) = (&self.em.ple, &mut self.ple_cache) else {
            return Ok(0);
        };
        let t0 = Instant::now();
        let row_ids = compute_ple_row_ids(
            &ple_cfg.multipliers,
            &ple_cfg.vocab_sizes,
            ple_cfg.offset,
            ple_cfg.pad,
            ple_cfg.cut_at_pad,
            seq,
            start_pos,
            n_toks,
        );
        let slot_hint = slot_names
            .iter()
            .find_map(|s| self.shared_slots.get(s).map(|b| b.size))
            .unwrap_or(0);
        let need_bytes = Self::fill_ple_scratch(ple, ple_cfg.decoded_dtype.as_deref(), &row_ids, slot_hint, ple_scratch)?;
        for sname in slot_names {
            if let Some(buf) = self.shared_slots.get_mut(sname) {
                let ds = buf.slice_mut()?;
                let n = need_bytes.min(ds.len());
                ds[..n].copy_from_slice(&ple_scratch[..n]);
                if n < ds.len() {
                    ds[n..].fill(0);
                }
            }
        }
        Ok(t0.elapsed().as_nanos())
    }

    /// Stage branch-exact ancestor-path PLE rows for a `T`-node DDTree into `slot_names`.
    fn stage_ple_tree_rows_into_slots(
        &mut self,
        history_tokens: &[i32],
        tree_tokens: &[i32],
        parents: &[i32],
        slot_names: &[String],
        ple_scratch: &mut Vec<u8>,
    ) -> Result<u128, String> {
        let (Some(ref ple_cfg), Some(ref mut ple)) = (&self.em.ple, &mut self.ple_cache) else {
            return Ok(0);
        };
        if slot_names.is_empty() {
            return Ok(0);
        }
        let t0 = Instant::now();
        let row_ids = compute_ple_tree_rows(
            &ple_cfg.multipliers,
            &ple_cfg.vocab_sizes,
            ple_cfg.offset,
            ple_cfg.pad,
            ple_cfg.cut_at_pad,
            history_tokens,
            tree_tokens,
            parents,
        );
        let slot_hint = slot_names
            .iter()
            .find_map(|s| self.shared_slots.get(s).map(|b| b.size))
            .unwrap_or(0);
        let need_bytes = Self::fill_ple_scratch(ple, ple_cfg.decoded_dtype.as_deref(), &row_ids, slot_hint, ple_scratch)?;
        for sname in slot_names {
            if let Some(buf) = self.shared_slots.get_mut(sname) {
                let ds = buf.slice_mut()?;
                let n = need_bytes.min(ds.len());
                ds[..n].copy_from_slice(&ple_scratch[..n]);
                if n < ds.len() {
                    ds[n..].fill(0);
                }
            }
        }
        Ok(t0.elapsed().as_nanos())
    }

    /// Asynchronously prefetch PLE rows for `seq[start_pos .. start_pos + n_toks]` in parallel with GPU `draft`!
    fn prefetch_ple_rows(&mut self, seq: &[i32], start_pos: usize, n_toks: usize) -> Result<(), String> {
        let (Some(ref ple_cfg), Some(ref mut ple)) = (&self.em.ple, &mut self.ple_cache) else {
            return Ok(());
        };
        let row_ids = compute_ple_row_ids(
            &ple_cfg.multipliers,
            &ple_cfg.vocab_sizes,
            ple_cfg.offset,
            ple_cfg.pad,
            ple_cfg.cut_at_pad,
            seq,
            start_pos,
            n_toks,
        );
        ple.prefetch_rows(&row_ids)
    }

    /// Asynchronously prefetch PLE rows for root `t_0 = seq[pos]` PLUS up to 2 most-recent history
    /// bigram continuations following `t_0` (using only the free 2.5ms GPU `draft` shadow, 0.00ms
    /// critical-path cost, 100% lossless RAM cache warming!).
    fn prefetch_ple_anchor_and_bigrams(&mut self, seq: &[i32], pos: usize) -> Result<(), String> {
        let (Some(ref ple_cfg), Some(ref mut ple)) = (&self.em.ple, &mut self.ple_cache) else {
            return Ok(());
        };
        if pos >= seq.len() {
            return Ok(());
        }
        let mut row_ids = compute_ple_row_ids(
            &ple_cfg.multipliers,
            &ple_cfg.vocab_sizes,
            ple_cfg.offset,
            ple_cfg.pad,
            ple_cfg.cut_at_pad,
            seq,
            pos,
            1,
        );
        // Scan up to last 1024 history tokens for up to 2 distinct recent tokens that followed `anchor`
        let anchor = seq[pos];
        let prev1 = if pos >= 1 { Some(seq[pos - 1]) } else { None };
        let scan_start = pos.saturating_sub(1024);
        let mut cands: [i32; 2] = [-1, -1];
        let mut n_cands = 0usize;
        // Prefer exact 2-gram `(prev1, anchor) -> next` matches first, then 1-gram `anchor -> next`
        if let Some(p1) = prev1 {
            for idx in (scan_start + 1..pos).rev() {
                if seq[idx] == anchor && seq[idx - 1] == p1 {
                    let nxt = seq[idx + 1];
                    if n_cands == 0 || cands[0] != nxt {
                        cands[n_cands] = nxt;
                        n_cands += 1;
                        if n_cands >= 2 {
                            break;
                        }
                    }
                }
            }
        }
        if n_cands < 2 {
            for idx in (scan_start..pos).rev() {
                if seq[idx] == anchor {
                    let nxt = seq[idx + 1];
                    if n_cands == 0 || cands[0] != nxt {
                        cands[n_cands] = nxt;
                        n_cands += 1;
                        if n_cands >= 2 {
                            break;
                        }
                    }
                }
            }
        }
        if n_cands > 0 {
            let hist_lo = pos.saturating_sub(2);
            let mut mini = Vec::with_capacity(4);
            mini.extend_from_slice(&seq[hist_lo..=pos]);
            let cand_pos = mini.len();
            mini.push(0);
            for ci in 0..n_cands {
                mini[cand_pos] = cands[ci];
                let extra = compute_ple_row_ids(
                    &ple_cfg.multipliers,
                    &ple_cfg.vocab_sizes,
                    ple_cfg.offset,
                    ple_cfg.pad,
                    ple_cfg.cut_at_pad,
                    &mini,
                    cand_pos,
                    1,
                );
                row_ids.extend_from_slice(&extra);
            }
        }
        ple.prefetch_rows(&row_ids)
    }

    /// Asynchronously prefetch ALL `T` branch-exact PLE rows for a zero-ms Multi-Continuation PLD tree
    /// BEFORE `finish_multi_bank_moe()`, hiding NVMe PLE latency completely (`~0.00 ms` PLE on PLD rounds)!
    fn prefetch_ple_tree_rows(
        &mut self,
        history_tokens: &[i32],
        tree_tokens: &[i32],
        parents: &[i32],
    ) -> Result<(), String> {
        let (Some(ref ple_cfg), Some(ref mut ple)) = (&self.em.ple, &mut self.ple_cache) else {
            return Ok(());
        };
        let row_ids = compute_ple_tree_rows(
            &ple_cfg.multipliers,
            &ple_cfg.vocab_sizes,
            ple_cfg.offset,
            ple_cfg.pad,
            ple_cfg.cut_at_pad,
            history_tokens,
            tree_tokens,
            parents,
        );
        ple.prefetch_rows(&row_ids)
    }

    fn fetch_ple_for_token(&mut self, tok: i32, ple_scratch: &mut Vec<u8>) -> Result<u128, String> {
        let Some(ref mut ple) = self.ple_cache else {
            return Ok(0);
        };
        let t0 = Instant::now();
        let row = (tok.max(0) as u64) % (ple.num_rows as u64);
        let rb = ple.row_bytes;
        if ple_scratch.len() < rb {
            ple_scratch.resize(rb, 0);
        }
        ple.fetch_rows(&[row], &mut ple_scratch[..rb])?;
        if let Some(pbuf) = self.shared_slots.get_mut("ple_input") {
            let n = rb.min(pbuf.size);
            pbuf.write_bytes(0, &ple_scratch[..n])?;
        }
        Ok(t0.elapsed().as_nanos())
    }

    /// Phase A (ASYNC, ~20 us CPU): Drain `moe_prefill_log_{0..39}` / `moe_route_log_{0..39}`,
    /// update dual-EMA + hit-rate telemetry, and submit ONE batched SDMA6 VRAM->staging eviction
    /// WITHOUT waiting — overlaps completely with `rewind` + `commit_decode` + `draft`!
    fn submit_multi_bank_moe_async(
        &mut self,
        n_toks: usize,
        is_prefill: bool,
        max_promotes: usize,
        adaptive_decode: bool,
    ) -> Result<u128, String> {
        let has_ctrl = self.multi_moe.is_some();
        if !has_ctrl {
            return Ok(0);
        }
        if !self.multi_moe.as_ref().unwrap().pending_swaps.is_empty() {
            let _ = self.finish_multi_bank_moe()?;
        }
        let ctrl = self.multi_moe.as_mut().unwrap();
        let t0 = Instant::now();
        let n_layers = ctrl.n_layers;
        let k_act = ctrl.k_active;
        let count_per_layer = n_toks * k_act;
        let log_prefix = if is_prefill || n_toks > 1 { "moe_prefill_log_" } else { "moe_route_log_" };

        let mut layer_routes: Vec<Vec<i32>> = vec![Vec::new(); n_layers];
        let mut gtt_tmp = [0u8; 512];
        for l in 0..n_layers {
            let sname = format!("{}{}", log_prefix, l);
            if let Some(buf) = self.shared_slots.get_mut(&sname) {
                let raw = buf.slice_mut()?;
                let n_i32 = (raw.len() / 4).min(count_per_layer);
                let n_bytes = n_i32 * 4;
                if n_bytes == 0 {
                    continue;
                }
                // Bulk read uncached GTT into stack buffer (avoids 2,560 interleaved 4-byte uncached reads/writes!)
                let mut v = Vec::with_capacity(n_i32);
                if n_bytes <= gtt_tmp.len() {
                    gtt_tmp[..n_bytes].copy_from_slice(&raw[..n_bytes]);
                    raw[..n_bytes].fill(0xFF); // -1i32 == 0xFFFF_FFFF in ONE WC burst!
                    for chunk in gtt_tmp[..n_bytes].chunks_exact(4) {
                        let eid = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if eid >= 0 {
                            v.push(eid);
                        }
                    }
                } else {
                    let copy = raw[..n_bytes].to_vec();
                    raw[..n_bytes].fill(0xFF);
                    for chunk in copy.chunks_exact(4) {
                        let eid = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if eid >= 0 {
                            v.push(eid);
                        }
                    }
                }
                layer_routes[l] = v;
            }
        }

        let planned = ctrl.ingest_and_plan_adaptive(&layer_routes, is_prefill, max_promotes, adaptive_decode);
        if planned.is_empty() {
            return Ok(t0.elapsed().as_nanos());
        }

        let (stg_va, stg_size, sig_va) = match (&ctrl.sdma_staging, &ctrl.sdma_sig) {
            (Some(stg), Some(sig)) => (stg.va, stg.size, sig.va),
            _ => return Ok(t0.elapsed().as_nanos()),
        };

        let mut sdma = Sdma6Builder::new();
        sdma.memory_barrier(); // Flush any prior CPU ReBAR writes into AMD:0 VRAM before SDMA6 reads!
        let mut pending: Vec<(PlannedBankSwap, Vec<usize>)> = Vec::with_capacity(planned.len());
        let mut cur_stg_off = 0usize;

        for sw in planned {
            let bank = &ctrl.banks[sw.bank_idx];
            let mut proj_offs = Vec::with_capacity(bank.projs.len());
            for proj in &bank.projs {
                let eb = proj.expert_bytes;
                if cur_stg_off + eb > stg_size {
                    return Err(format!("SDMA swap staging overflow: {} + {} > {}", cur_stg_off, eb, stg_size));
                }
                let vb = self.shared_slots.get(&proj.vram_slot).ok_or_else(|| format!("missing {}", proj.vram_slot))?;
                let src_va = vb.va + (sw.vic_vram_slot * eb) as u64;
                sdma.copy_linear(stg_va + cur_stg_off as u64, src_va, eb);
                proj_offs.push(cur_stg_off);
                cur_stg_off += eb;
            }
            pending.push((sw, proj_offs));
        }
        sdma.signal_ex(sig_va, 1, false);

        if let Some(ref sig) = ctrl.sdma_sig {
            sig.write_u64_volatile(0, 0);
        }
        fence(Ordering::Release);
        let q = self.rt.devices[0].ensure_sdma_queue()?;
        q.submit_sdma6(&sdma.dwords)?;
        ctrl.pending_swaps = pending;
        Ok(t0.elapsed().as_nanos())
    }

    /// Phase B (right BEFORE next `verify` after `draft` finishes):
    /// SDMA6 eviction is ALREADY complete -> 0.00ms wait -> ReBAR promote + staging->RAM + atomic XOR flip!
    fn finish_multi_bank_moe(&mut self) -> Result<(usize, u128), String> {
        let has_pending = self.multi_moe.as_ref().map(|c| !c.pending_swaps.is_empty()).unwrap_or(false);
        if !has_pending {
            return Ok((0, 0));
        }
        let t0 = Instant::now();
        let (pending, stg_ptr) = {
            let ctrl = self.multi_moe.as_mut().unwrap();
            if let Some(ref sig) = ctrl.sdma_sig {
                self.rt.devices[0].wait_signal(sig, 0, 1, Duration::from_secs(2))?;
            }
            let stg_ptr = ctrl.sdma_staging.as_ref().unwrap().cpu_ptr.unwrap();
            let pending = std::mem::take(&mut ctrl.pending_swaps);
            (pending, stg_ptr)
        };

        let n_swaps = pending.len();
        let ctrl = self.multi_moe.as_mut().unwrap();
        for (sw, proj_offs) in &pending {
            let bank = ctrl.banks[sw.bank_idx].clone();
            for (pi, proj) in bank.projs.iter().enumerate() {
                let eb = proj.expert_bytes;
                let stg_off = proj_offs[pi];

                let rb_ptr = self.shared_slots[&proj.ram_slot]
                    .cpu_ptr
                    .ok_or_else(|| format!("{} not CPU-mapped", proj.ram_slot))?;
                let vb_ptr = self.shared_slots[&proj.vram_slot]
                    .cpu_ptr
                    .ok_or_else(|| format!("{} not CPU-mapped", proj.vram_slot))?;
                let vb_nslots = self.shared_slots[&proj.vram_slot].size / eb;

                unsafe {
                    let hot_slice = std::slice::from_raw_parts(rb_ptr.add(sw.hot_ram_slot * eb), eb);
                    let mut copier = RebarSlotCopier::new(vb_ptr, eb, vb_nslots);
                    copier.promote_slot(sw.vic_vram_slot, hot_slice)?;
                    std::ptr::copy_nonoverlapping(
                        stg_ptr.add(stg_off),
                        rb_ptr.add(sw.hot_ram_slot * eb),
                        eb,
                    );
                    flush_cpu_cache_lines(rb_ptr.add(sw.hot_ram_slot * eb), eb);
                }
            }

            ctrl.commit_in_memory(sw);
            let write_slot_entry = |slots: &mut HashMap<String, KfdBuffer>, name: &str, eid: usize, val: i32| -> Result<(), String> {
                if let Some(b) = slots.get_mut(name) {
                    let off = eid * 4;
                    if off + 4 <= b.size {
                        b.write_bytes(off, &val.to_le_bytes())?;
                    }
                }
                Ok(())
            };
            write_slot_entry(&mut self.shared_slots, &format!("moe_slot_map_vram_{}", sw.vic_layer), sw.vic_eid, -1)?;
            write_slot_entry(&mut self.shared_slots, &format!("moe_slot_map_ram_{}", sw.vic_layer), sw.vic_eid, sw.hot_ram_slot as i32)?;
            write_slot_entry(&mut self.shared_slots, &format!("moe_slot_map_ram_rdev_{}", sw.vic_layer), sw.vic_eid, sw.hot_ram_slot as i32)?;

            write_slot_entry(&mut self.shared_slots, &format!("moe_slot_map_vram_{}", sw.hot_layer), sw.hot_eid, sw.vic_vram_slot as i32)?;
            write_slot_entry(&mut self.shared_slots, &format!("moe_slot_map_ram_{}", sw.hot_layer), sw.hot_eid, -1)?;
            write_slot_entry(&mut self.shared_slots, &format!("moe_slot_map_ram_rdev_{}", sw.hot_layer), sw.hot_eid, -1)?;
        }

        fence(Ordering::SeqCst);
        Ok((n_swaps, t0.elapsed().as_nanos()))
    }

    /// Ensure any background `MoESwapWorker` job has completed before `verify` reads MoE slots/maps.
    /// Returns `(n_swaps_completed, exposed_wait_ns, bg_worker_ns)`.
    fn join_multi_bank_moe(&mut self) -> Result<(usize, u128, u128), String> {
        if let Some(ref mut w) = self.moe_worker {
            if w.is_inflight() {
                return w.join();
            }
        }
        Ok((0, 0, 0))
    }

    /// True non-blocking MoE update + swap pipeline overlapped with `DFlash-2 draft` AND `PLE`:
    ///   1. Joins any previous background swap (0.00ms if already done).
    ///   2. Bulk-drains `moe_prefill_log_*`, updates EMA, submits `AMD:0 SDMA:0` VRAM->staging eviction.
    ///   3. Commits CPU-side `MultiBankMoECtrl` tables and hands off `SDMA6 wait + ReBAR promote +
    ///      staging->RAM copy + coherent slot_map flip + fence(SeqCst)` to `MoESwapWorker`!
    /// Returns ONLY the tiny CPU submission overhead (`~25–45 us`!). Call `join_multi_bank_moe()`
    /// right before launching the next `verify`!
    /// Commit in-memory swap tables and hand off `SDMA6 wait + ReBAR promote + staging->RAM +
    /// coherent slot_map flip + fence(SeqCst)` to `MoESwapWorker` (`~20 us` CPU).
    fn dispatch_pending_swaps_to_worker(&mut self) -> Result<(usize, u128), String> {
        let has_pending = self
            .multi_moe
            .as_ref()
            .map(|c| !c.pending_swaps.is_empty())
            .unwrap_or(false);
        if !has_pending {
            return Ok((0, 0));
        }

        let t_prep = Instant::now();
        let (pending, stg_ptr, sig_ptr) = {
            let ctrl = self.multi_moe.as_mut().unwrap();
            let stg_ptr = ctrl
                .sdma_staging
                .as_ref()
                .and_then(|b| b.cpu_ptr)
                .ok_or_else(|| "sdma_staging not CPU-mapped".to_string())?;
            let sig_ptr = ctrl
                .sdma_sig
                .as_ref()
                .and_then(|b| b.cpu_ptr)
                .ok_or_else(|| "sdma_sig not CPU-mapped".to_string())?;
            let pending = std::mem::take(&mut ctrl.pending_swaps);
            (pending, stg_ptr, sig_ptr)
        };

        let n_sub = pending.len();
        let mut descs = Vec::with_capacity(n_sub);
        let ctrl = self.multi_moe.as_mut().unwrap();
        for (sw, proj_offs) in &pending {
            let bank = ctrl.banks[sw.bank_idx].clone();
            let mut projs = Vec::with_capacity(bank.projs.len());
            for (pi, proj) in bank.projs.iter().enumerate() {
                let eb = proj.expert_bytes;
                let stg_off = proj_offs[pi];
                let rb_ptr = self.shared_slots[&proj.ram_slot]
                    .cpu_ptr
                    .ok_or_else(|| format!("{} not CPU-mapped", proj.ram_slot))?;
                let vb_ptr = self.shared_slots[&proj.vram_slot]
                    .cpu_ptr
                    .ok_or_else(|| format!("{} not CPU-mapped", proj.vram_slot))?;
                projs.push((
                    unsafe { rb_ptr.add(sw.hot_ram_slot * eb) as usize },
                    unsafe { vb_ptr.add(sw.vic_vram_slot * eb) as usize },
                    unsafe { stg_ptr.add(stg_off) as usize },
                    eb,
                ));
            }

            let mut slot_writes = Vec::with_capacity(6);
            let mut push_sm = |name: String, eid: usize, val: i32| {
                if let Some(b) = self.shared_slots.get(&name) {
                    let off = eid * 4;
                    if off + 4 <= b.size {
                        if let Some(p) = b.cpu_ptr {
                            slot_writes.push((unsafe { p.add(off) as usize }, val));
                        }
                    }
                }
            };
            push_sm(format!("moe_slot_map_vram_{}", sw.vic_layer), sw.vic_eid, -1);
            push_sm(format!("moe_slot_map_ram_{}", sw.vic_layer), sw.vic_eid, sw.hot_ram_slot as i32);
            push_sm(format!("moe_slot_map_ram_rdev_{}", sw.vic_layer), sw.vic_eid, sw.hot_ram_slot as i32);
            push_sm(format!("moe_slot_map_vram_{}", sw.hot_layer), sw.hot_eid, sw.vic_vram_slot as i32);
            push_sm(format!("moe_slot_map_ram_{}", sw.hot_layer), sw.hot_eid, -1);
            push_sm(format!("moe_slot_map_ram_rdev_{}", sw.hot_layer), sw.hot_eid, -1);

            ctrl.commit_in_memory(sw);
            descs.push(SwapCopyDesc { projs, slot_writes });
        }

        if let Some(ref mut w) = self.moe_worker {
            w.submit(MoeSwapJob {
                sig_ptr: sig_ptr as usize,
                timeout_ms: 2000,
                swaps: descs,
            })?;
            Ok((n_sub, t_prep.elapsed().as_nanos()))
        } else {
            Err("MoESwapWorker missing".to_string())
        }
    }

    fn submit_multi_bank_moe_background(
        &mut self,
        n_toks: usize,
        is_prefill: bool,
        max_promotes: usize,
        adaptive_decode: bool,
    ) -> Result<(usize, u128), String> {
        let (prev_sw, prev_wait, _) = self.join_multi_bank_moe()?;
        let mns_a = self.submit_multi_bank_moe_async(n_toks, is_prefill, max_promotes, adaptive_decode)?;
        let (_n_sub, prep_ns) = self.dispatch_pending_swaps_to_worker()?;
        Ok((prev_sw, prev_wait + mns_a + prep_ns))
    }

    /// Submit one non-blocking global top-EMA warmup batch (`<= max_batch`) on `AMD:0 SDMA:0` + `MoESwapWorker`!
    /// Eliminates synchronous `178 ms` post-prefill blocking stalls by hiding warmup swaps behind
    /// `commit_prefill + project_last + Round-1 draft` AND the first decode rounds' `draft + PLE` shadows!
    /// Returns `(prev_completed_swaps, newly_submitted_swaps, cpu_submit_ns)`.
    fn submit_global_warmup_batch_background(&mut self, batch_budget: usize) -> Result<(usize, usize, u128), String> {
        if self.multi_moe.is_none() || batch_budget == 0 {
            return Ok((0, 0, 0));
        }
        let (prev_sw, prev_wait, _) = self.join_multi_bank_moe()?;
        let t0 = Instant::now();
        let (planned, stg_va, stg_size, sig_va) = {
            let ctrl = self.multi_moe.as_mut().unwrap();
            let planned = ctrl.plan_global_warmup_swaps(batch_budget);
            if planned.is_empty() {
                return Ok((prev_sw, 0, prev_wait + t0.elapsed().as_nanos()));
            }
            match (&ctrl.sdma_staging, &ctrl.sdma_sig) {
                (Some(stg), Some(sig)) => (planned, stg.va, stg.size, sig.va),
                _ => return Ok((prev_sw, 0, prev_wait + t0.elapsed().as_nanos())),
            }
        };
        let mut sdma = Sdma6Builder::new();
        sdma.memory_barrier(); // Flush any prior CPU ReBAR writes into AMD:0 VRAM before SDMA6 reads!
        let mut pending: Vec<(PlannedBankSwap, Vec<usize>)> = Vec::with_capacity(planned.len());
        let mut cur_stg_off = 0usize;
        for sw in planned {
            let bank = &self.multi_moe.as_ref().unwrap().banks[sw.bank_idx];
            let mut proj_offs = Vec::with_capacity(bank.projs.len());
            for proj in &bank.projs {
                let eb = proj.expert_bytes;
                if cur_stg_off + eb > stg_size {
                    return Err(format!("SDMA warmup staging overflow: {} + {} > {}", cur_stg_off, eb, stg_size));
                }
                let vb = self
                    .shared_slots
                    .get(&proj.vram_slot)
                    .ok_or_else(|| format!("missing {}", proj.vram_slot))?;
                let src_va = vb.va + (sw.vic_vram_slot * eb) as u64;
                sdma.copy_linear(stg_va + cur_stg_off as u64, src_va, eb);
                proj_offs.push(cur_stg_off);
                cur_stg_off += eb;
            }
            pending.push((sw, proj_offs));
        }
        sdma.signal_ex(sig_va, 1, false);
        {
            let ctrl = self.multi_moe.as_mut().unwrap();
            if let Some(ref sig) = ctrl.sdma_sig {
                sig.write_u64_volatile(0, 0);
            }
            ctrl.pending_swaps = pending;
        }
        fence(Ordering::Release);
        let q = self.rt.devices[0].ensure_sdma_queue()?;
        q.submit_sdma6(&sdma.dwords)?;
        let sub_ns = t0.elapsed().as_nanos();
        let (n_sub, prep_ns) = self.dispatch_pending_swaps_to_worker()?;
        Ok((prev_sw, n_sub, prev_wait + sub_ns + prep_ns))
    }

    /// Synchronous convenience wrapper (used at end of prefill).
    fn step_multi_bank_moe(
        &mut self,
        n_toks: usize,
        is_prefill: bool,
        max_promotes: usize,
    ) -> Result<(usize, u128), String> {
        let ns_a = self.submit_multi_bank_moe_async(n_toks, is_prefill, max_promotes, false)?;
        let (sw, ns_b) = self.finish_multi_bank_moe()?;
        Ok((sw, ns_a + ns_b))
    }

    /// Execute up to `total_budget` global top-EMA warmup swaps in `max_batch` (16) batches
    /// right after cold Turn-0 prefill (~15 ms once -> +25-35% MoE hit rate on Turns 0..5!).
    fn warmup_multi_bank_moe_global(&mut self, total_budget: usize) -> Result<(usize, u128), String> {
        if self.multi_moe.is_none() || total_budget == 0 {
            return Ok((0, 0));
        }
        let mut done = 0usize;
        let mut total_ns = 0u128;
        while done < total_budget {
            let t0 = Instant::now();
            let batch_lim = total_budget - done;
            let (planned, stg_va, stg_size, sig_va) = {
                let ctrl = self.multi_moe.as_mut().unwrap();
                let planned = ctrl.plan_global_warmup_swaps(batch_lim);
                if planned.is_empty() {
                    break;
                }
                match (&ctrl.sdma_staging, &ctrl.sdma_sig) {
                    (Some(stg), Some(sig)) => (planned, stg.va, stg.size, sig.va),
                    _ => break,
                }
            };
            let mut sdma = Sdma6Builder::new();
            sdma.memory_barrier(); // Flush any prior CPU ReBAR writes into AMD:0 VRAM before SDMA6 reads!
            let mut pending: Vec<(PlannedBankSwap, Vec<usize>)> = Vec::with_capacity(planned.len());
            let mut cur_stg_off = 0usize;
            for sw in planned {
                let bank = &self.multi_moe.as_ref().unwrap().banks[sw.bank_idx];
                let mut proj_offs = Vec::with_capacity(bank.projs.len());
                for proj in &bank.projs {
                    let eb = proj.expert_bytes;
                    if cur_stg_off + eb > stg_size {
                        return Err(format!("SDMA warmup staging overflow: {} + {} > {}", cur_stg_off, eb, stg_size));
                    }
                    let vb = self.shared_slots.get(&proj.vram_slot).ok_or_else(|| format!("missing {}", proj.vram_slot))?;
                    let src_va = vb.va + (sw.vic_vram_slot * eb) as u64;
                    sdma.copy_linear(stg_va + cur_stg_off as u64, src_va, eb);
                    proj_offs.push(cur_stg_off);
                    cur_stg_off += eb;
                }
                pending.push((sw, proj_offs));
            }
            sdma.signal_ex(sig_va, 1, false);
            {
                let ctrl = self.multi_moe.as_mut().unwrap();
                if let Some(ref sig) = ctrl.sdma_sig {
                    sig.write_u64_volatile(0, 0);
                }
                ctrl.pending_swaps = pending;
            }
            fence(Ordering::Release);
            let q = self.rt.devices[0].ensure_sdma_queue()?;
            q.submit_sdma6(&sdma.dwords)?;
            total_ns += t0.elapsed().as_nanos();
            let (sw_n, fin_ns) = self.finish_multi_bank_moe()?;
            total_ns += fin_ns;
            done += sw_n;
            if sw_n == 0 {
                break;
            }
        }
        Ok((done, total_ns))
    }

    fn execute_live_moe_swap(&mut self, sw: crate::moe_cache::PlannedSwap) -> Result<(), String> {
        let Some(ref mc) = self.moe_cache else {
            return Ok(());
        };
        let pbytes = [
            mc.layers[sw.evict_layer].projs[0].expert_bytes,
            mc.layers[sw.evict_layer].projs[1].expert_bytes,
            mc.layers[sw.evict_layer].projs[2].expert_bytes,
        ];

        let have_banks = self.shared_slots.contains_key("moe_vram_bank_0")
            && self.shared_slots.contains_key("moe_vram_bank_1")
            && self.shared_slots.contains_key("moe_vram_bank_2")
            && self.shared_slots.contains_key("moe_ram_bank_0")
            && self.shared_slots.contains_key("moe_ram_bank_1")
            && self.shared_slots.contains_key("moe_ram_bank_2");

        if have_banks {
            if let (Some(ref stg), Some(ref sig)) = (&self.sdma_evict_staging, &self.sdma_evict_sig) {
                let v_vas = [
                    self.shared_slots["moe_vram_bank_0"].va + (sw.vram_slot * pbytes[0]) as u64,
                    self.shared_slots["moe_vram_bank_1"].va + (sw.vram_slot * pbytes[1]) as u64,
                    self.shared_slots["moe_vram_bank_2"].va + (sw.vram_slot * pbytes[2]) as u64,
                ];
                let stg_vas = [
                    stg.va,
                    stg.va + pbytes[0] as u64,
                    stg.va + (pbytes[0] + pbytes[1]) as u64,
                ];
                sig.write_u64_volatile(0, 0);
                let sdma = ExclusiveMoECache::build_evict_sdma6(v_vas, stg_vas, pbytes, sig.va, 1);
                let q = self.rt.devices[0].ensure_sdma_queue()?;
                q.submit_sdma6(&sdma.dwords)?;
                self.rt.devices[0].wait_signal(sig, 0, 1, Duration::from_secs(2))?;

                let stg_raw = stg.slice()?;
                let mut stg_off = 0usize;
                for pi in 0..3 {
                    let eb = pbytes[pi];
                    let vname = format!("moe_vram_bank_{}", pi);
                    let rname = format!("moe_ram_bank_{}", pi);
                    let hot_blob = {
                        let rb = &self.shared_slots[&rname];
                        let rs = rb.slice()?;
                        rs[sw.promote_from_ram_slot * eb..(sw.promote_from_ram_slot + 1) * eb].to_vec()
                    };
                    if let Some(rb_mut) = self.shared_slots.get_mut(&rname) {
                        rb_mut.write_bytes(sw.spare_ram_slot * eb, &stg_raw[stg_off..stg_off + eb])?;
                    }
                    if let Some(vb_mut) = self.shared_slots.get_mut(&vname) {
                        let ptr = vb_mut.cpu_ptr.unwrap();
                        let nslots = vb_mut.size / eb;
                        let mut copier = unsafe { RebarSlotCopier::new(ptr, eb, nslots) };
                        copier.promote_slot(sw.vram_slot, &hot_blob)?;
                    }
                    stg_off += eb;
                }
            }
        }

        if let Some(ref mut mc_mut) = self.moe_cache {
            mc_mut.commit_swap(sw)?;
            let ne = mc_mut.cfg.num_experts;
            let prom_flat = sw.layer * ne + sw.promote_expert;
            let evict_flat = sw.evict_layer * ne + sw.evict_expert;
            if let Some(smv) = self.shared_slots.get_mut("moe_slot_map_vram") {
                if evict_flat * 4 + 4 <= smv.size {
                    smv.write_bytes(evict_flat * 4, &(-1i32).to_le_bytes())?;
                }
                if prom_flat * 4 + 4 <= smv.size {
                    smv.write_bytes(prom_flat * 4, &(sw.vram_slot as i32).to_le_bytes())?;
                }
            }
            if let Some(smr) = self.shared_slots.get_mut("moe_slot_map_ram") {
                if evict_flat * 4 + 4 <= smr.size {
                    smr.write_bytes(evict_flat * 4, &(sw.spare_ram_slot as i32).to_le_bytes())?;
                }
                if prom_flat * 4 + 4 <= smr.size {
                    smr.write_bytes(prom_flat * 4, &(-1i32).to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    pub fn reset_prefix_cache(&mut self) {
        self.cached_ids.clear();
        if let Some(ref mut pld) = self.pld_index {
            pld.clear();
        }
    }

    pub fn generate(&mut self, prompt: &str, max_tokens: usize, stream_stdout: bool) -> Result<GenerateStats, String> {
        self.generate_with_config(prompt, max_tokens, stream_stdout, &GenerateConfig::default())
    }

    pub fn generate_with_config(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        stream_stdout: bool,
        cfg: &GenerateConfig,
    ) -> Result<GenerateStats, String> {
        let prompt_ids = self.tokenizer.encode(prompt)?;
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }
        if self.em.drafter == "dflash2" {
            let mut dec = StreamUtf8Decoder::new();
            let mut st = self.generate_dflash2_streaming(
                &prompt_ids,
                0,
                max_tokens,
                cfg,
                |toks, tokenizer| {
                    if stream_stdout {
                        let s = dec.push_tokens(tokenizer, toks);
                        if !s.is_empty() {
                            print!("{}", s);
                            let _ = io::stdout().flush();
                        }
                    }
                    true
                },
            )?;
            if stream_stdout {
                let tail = dec.flush();
                if !tail.is_empty() {
                    print!("{}", tail);
                }
                println!();
                let _ = io::stdout().flush();
            }
            let _ = &mut st;
            return Ok(st);
        }
        let chunked_40l = self
            .prefill_runner
            .as_ref()
            .map(|r| r.manifest.var_defaults.contains_key("toks"))
            .unwrap_or(false);

        if chunked_40l {
            self.generate_40l_mtp(&prompt_ids, max_tokens, stream_stdout, cfg)
        } else {
            self.generate_legacy(&prompt_ids, max_tokens, stream_stdout)
        }
    }

    /// Streaming token-ID generation with exact multi-turn prefix reuse (`start_pos`),
    /// 32K host KV + dense/sparse QSA prefill & verify, lossless dynamic `K in {3, 5}`,
    /// and live multi-bank MoE SDMA6+ReBAR swaps.
    ///
    /// `on_chunk(new_token_ids, &tokenizer)` is called right after prefill (first token)
    /// and after every verified decode round. Returning `false` stops cleanly after committing
    /// KV/GDN/PLE/DFlash-2 states so subsequent turns can still reuse the prefix.
    pub fn generate_tokens_streaming<F>(
        &mut self,
        prompt_ids: &[u32],
        start_pos: usize,
        max_tokens: usize,
        cfg: &GenerateConfig,
        on_chunk: F,
    ) -> Result<GenerateStats, String>
    where
        F: FnMut(&[u32], &Qwen4Tokenizer) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err("empty prompt_ids".to_string());
        }
        if self.em.drafter == "dflash2" {
            self.generate_dflash2_streaming(prompt_ids, start_pos, max_tokens, cfg, on_chunk)
        } else {
            // Non-DFlash2 fallback (no prefix reuse)
            let st = self.generate_40l_mtp(prompt_ids, max_tokens, false, cfg)?;
            let mut cb = on_chunk;
            let _ = cb(&st.token_ids, &self.tokenizer);
            Ok(st)
        }
    }

    /// Full 40-Layer Zero-Python DFlash-2 (`32K`/`128K` ctx, dense+sparse QSA, dynamic `K in {3, 5, 7}`,
    /// exact multi-turn prefix reuse, lossless block verification, live MoE ReBAR+SDMA6 swaps).
    fn generate_dflash2_streaming<F>(
        &mut self,
        prompt_ids: &[u32],
        start_pos: usize,
        max_tokens: usize,
        cfg: &GenerateConfig,
        mut on_chunk: F,
    ) -> Result<GenerateStats, String>
    where
        F: FnMut(&[u32], &Qwen4Tokenizer) -> bool,
    {
        let timeout = Duration::from_secs(if self.em.max_context > 32_768 { 60 } else { 30 });
        let prompt_len = prompt_ids.len();
        if prompt_len >= self.em.max_context {
            return Err(format!(
                "prompt length ({}) >= max_context ({})",
                prompt_len, self.em.max_context
            ));
        }
        if max_tokens == 0 {
            return Err("max_tokens must be >= 1".to_string());
        }

        // Determine active dynamic-K choices (sorted ascending, intersected with loaded k_bundles)
        let raw_choices = cfg
            .dynamic_k_choices
            .as_deref()
            .unwrap_or(&self.em.dynamic_k_choices);
        let mut k_choices: Vec<usize> = raw_choices
            .iter()
            .copied()
            .filter(|k| self.k_bundles.contains_key(k))
            .collect();
        k_choices.sort_unstable();
        k_choices.dedup();
        if k_choices.is_empty() {
            let mut all_k: Vec<usize> = self.k_bundles.keys().copied().collect();
            all_k.sort_unstable();
            if all_k.is_empty() {
                return Err("no DFlash-2 k_bundles loaded".to_string());
            }
            k_choices = all_k;
        }
        let k_lo = k_choices[0];
        let k_max = *k_choices.last().unwrap();
        let dyn_thresholds: Vec<f64> = match cfg.dynamic_k_thresholds {
            Some(ref ts) if !ts.is_empty() => ts.clone(),
            _ => vec![self.em.dynamic_k_thresh],
        };

        let sel_k = self.em.selector_top_k.max(1);
        let compact_m = self.em.compact_m.max(1);
        let greedy = cfg.temperature <= 0.0;
        let stop_ids: Vec<u32> = if cfg.stop_ids.is_empty() {
            vec![self.tokenizer.eos_id]
        } else {
            cfg.stop_ids.clone()
        };
        let is_stop = |tid: u32| stop_ids.contains(&tid);

        let mut rng = SamplerRng::new(cfg.seed);
        let mut ple_scratch = Vec::new();
        let (ple_h0, ple_m0) = self.ple_cache.as_ref().map(|p| (p.hits, p.misses)).unwrap_or((0, 0));
        let mut ple_prefill_ns = 0u128;
        let mut ple_ns = 0u128;
        let mut moe_ns = 0u128;
        let mut moe_swaps = 0usize;

        if let Some(ref mut ctrl) = self.multi_moe {
            ctrl.reset_telemetry();
        }

        // Exact multi-turn prefix reuse check:
        // Hybrid GDN + QSA can ONLY extend cleanly from the exact committed length `self.cached_ids.len()`.
        let eff_start_pos = if start_pos > 0
            && start_pos < prompt_len
            && start_pos == self.cached_ids.len()
            && prompt_ids[..start_pos] == self.cached_ids[..]
        {
            start_pos
        } else {
            0
        };
        // Clear cached_ids until this turn cleanly commits (prevents stale cache on error).
        self.cached_ids.clear();

        if eff_start_pos == 0 {
            // Reset trunk recurrent states, route logs, and DFlash-2 cache_pos (-1_000_000i32!).
            // NEVER touch `kv_state_*` / `cache_k*` — causal masks ignore positions >= pos!
            for (sname, buf) in self.shared_slots.iter_mut() {
                if buf.cpu_ptr.is_none() {
                    continue;
                }
                if sname == "df_cache_pos" {
                    let n_i32 = (buf.size / 4).min(self.em.dflash_kv_window);
                    let ds = buf.slice_mut()?;
                    for i in 0..n_i32 {
                        ds[i * 4..i * 4 + 4].copy_from_slice(&(-1_000_000i32).to_le_bytes());
                    }
                } else if sname.starts_with("gdn_state_") || sname.starts_with("ple_conv_state_") {
                    buf.slice_mut()?.fill(0);
                } else if sname.starts_with("moe_prefill_log") || sname.starts_with("moe_route_log") {
                    buf.slice_mut()?.fill(0xFF);
                }
            }
        } else {
            // Reset route logs only; preserve ALL trunk KV/GDN/PLE and DFlash-2 KV caches!
            for (sname, buf) in self.shared_slots.iter_mut() {
                if buf.cpu_ptr.is_none() {
                    continue;
                }
                if sname.starts_with("moe_prefill_log") || sname.starts_with("moe_route_log") {
                    buf.slice_mut()?.fill(0xFF);
                }
            }
        }

        let mut seq: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
        let new_prefill_tokens = prompt_len - eff_start_pos;

        // ---- Phase 1: Chunked Dense + Sparse QSA Prefill + Sliding-Window DFlash-2 Context Commit ----
        let t_pre = Instant::now();
        let qsa_thresh = self.em.qsa_sparse_threshold;
        let qsa_kpool = self.em.qsa_kpool.max(1);
        let qsa_fast_limit = if qsa_thresh > 0 {
            qsa_thresh + qsa_kpool - 1
        } else {
            usize::MAX
        };
        let dense_chunk = self.em.chunk_size.max(1);
        let sparse_chunk = self.em.sparse_chunk_size.max(1);
        let tail_chunk = self.em.tail_chunk_size;
        let has_sparse_pf = self.prefill_sparse_runner.is_some() && qsa_thresh > 0;
        let has_tail_dense = self.prefill_tail_runner.is_some();
        let has_tail_sparse = self.prefill_tail_sparse_runner.is_some();
        let kv_keep_from = eff_start_pos.max(prompt_len.saturating_sub(self.em.dflash_kv_window));

        let mut profiled_pf_main_once = false;
        let mut profiled_pf_tail_once = false;
        let mut profiled_pf_commit_once = false;
        // Guarantee any prior turn's background MoE swap completed before prefill reads MoE banks!
        let (sw_pre0, _, _) = self.join_multi_bank_moe()?;
        moe_swaps += sw_pre0;
        let mut pending_warmup_budget: usize = 0;
        let mut pf_chunks = 0usize;
        let mut pf_gpu_ns = 0u128;
        let mut pf_commit_ns = 0u128;
        let mut pf_moe_ns = 0u128;
        let mut p_pos = eff_start_pos;
        while p_pos < prompt_len {
            pf_chunks += 1;
            let (use_sparse, use_tail, n_toks) = choose_prefill_chunk(
                p_pos,
                prompt_len,
                dense_chunk,
                sparse_chunk,
                qsa_thresh,
                has_sparse_pf,
                tail_chunk,
                has_tail_dense,
                has_tail_sparse,
            );
            let end = p_pos + n_toks;
            let is_last = end >= prompt_len;

            // Discover exact PLE & token input slot names from the selected prefill runner
            let (pf_ple_slots, pf_tok_slot, pf_toks_var) = {
                let pr_opt = match (use_sparse, use_tail) {
                    (true, true) => self.prefill_tail_sparse_runner.as_ref(),
                    (false, true) => self.prefill_tail_runner.as_ref(),
                    (true, false) => self.prefill_sparse_runner.as_ref(),
                    (false, false) => self.prefill_runner.as_ref(),
                };
                match pr_opt {
                    Some(pr) => (
                        pr.ple_staged_slots.clone(),
                        pr.find_input_slot("io_tokens").unwrap_or("io_tokens").to_string(),
                        pr.toks_var_name().unwrap_or("toks").to_string(),
                    ),
                    None => (Vec::new(), "io_tokens".to_string(), "toks".to_string()),
                }
            };

            let chunk_ple_ns = self.stage_ple_rows_into_slots(
                &seq,
                p_pos,
                n_toks,
                &pf_ple_slots,
                "prefill",
                &mut ple_scratch,
            )?;
            ple_prefill_ns += chunk_ple_ns;

            // Pipelined single-batch 2-chunk-ahead async NVMe PLE prefetch (0.00ms blocking before GPU prefill!)
            if end < prompt_len {
                let next_chunk = if has_sparse_pf && end >= qsa_thresh { sparse_chunk } else { dense_chunk };
                let pf_span = (prompt_len - end).min(next_chunk.saturating_mul(2));
                let _ = self.prefetch_ple_rows(&seq, end, pf_span);
            }

            self.write_i32_slot_padded(&pf_tok_slot, &seq[p_pos..end])?;
            let mut vars = HashMap::new();
            vars.insert("start_pos".to_string(), p_pos as i64);
            vars.insert("toks".to_string(), n_toks as i64);
            vars.insert("toks_sp".to_string(), n_toks as i64);
            vars.insert(pf_toks_var, n_toks as i64);

            let do_prof_pf = cfg.profile_prefill
                && if use_tail {
                    !profiled_pf_tail_once
                } else {
                    !profiled_pf_main_once
                };
            let chunk_gpu_dur = match (use_sparse, use_tail) {
                (true, true) => {
                    if let Some(ref mut pr) = self.prefill_tail_sparse_runner {
                        if do_prof_pf {
                            profiled_pf_tail_once = true;
                            pr.execute_profiled(&mut self.rt, &vars, timeout, None)?
                        } else {
                            pr.execute(&mut self.rt, &vars, timeout)?
                        }
                    } else {
                        Duration::ZERO
                    }
                }
                (false, true) => {
                    if let Some(ref mut pr) = self.prefill_tail_runner {
                        if do_prof_pf {
                            profiled_pf_tail_once = true;
                            pr.execute_profiled(&mut self.rt, &vars, timeout, None)?
                        } else {
                            pr.execute(&mut self.rt, &vars, timeout)?
                        }
                    } else {
                        Duration::ZERO
                    }
                }
                (true, false) => {
                    if let Some(ref mut pr) = self.prefill_sparse_runner {
                        if do_prof_pf {
                            profiled_pf_main_once = true;
                            pr.execute_profiled(&mut self.rt, &vars, timeout, None)?
                        } else {
                            pr.execute(&mut self.rt, &vars, timeout)?
                        }
                    } else {
                        Duration::ZERO
                    }
                }
                (false, false) => {
                    if let Some(ref mut pr) = self.prefill_runner {
                        if do_prof_pf {
                            profiled_pf_main_once = true;
                            pr.execute_profiled(&mut self.rt, &vars, timeout, None)?
                        } else {
                            pr.execute(&mut self.rt, &vars, timeout)?
                        }
                    } else {
                        Duration::ZERO
                    }
                }
            };
            pf_gpu_ns += chunk_gpu_dur.as_nanos();

            // Update MoE EMA immediately after GPU prefill chunk! On the FINAL chunk (`is_last`),
            // launch the first 16 global top-EMA warmup swaps ASYNCHRONOUSLY on `MoESwapWorker`
            // BEFORE `commit_prefill + project_last + first_tok + Round-1 draft + PLE` (~6-7 ms free shadow!),
            // and amortize the remaining warmup budget across the first decode rounds' DFlash draft shadows
            // (0.00 ms blocking stall in `pp_s` / TTFT; mechanically proven 0 `moe_*` refs in commit_prefill/project_last/draft!).
            let (sw, mns) = self.step_multi_bank_moe(n_toks, true, 0)?;
            moe_swaps += sw;
            let mut chunk_moe_ns = mns;
            if is_last && cfg.max_moe_swaps_per_step > 0 {
                let warm_budget = compute_post_prefill_warmup_budget(
                    eff_start_pos,
                    new_prefill_tokens,
                    cfg.max_moe_swaps_per_step,
                    cfg.adaptive_moe_swaps,
                );
                if warm_budget > 0 {
                    let first_burst = warm_budget.min(16);
                    let (sw_prev, n_sub, wmns) = self.submit_global_warmup_batch_background(first_burst)?;
                    moe_swaps += sw_prev;
                    chunk_moe_ns += wmns;
                    pending_warmup_budget = if n_sub == 0 {
                        0
                    } else {
                        warm_budget.saturating_sub(n_sub)
                    };
                }
            }

            // Only commit DFlash-2 sliding-window KV for chunks overlapping the final `dflash_kv_window`!
            // Runs 100% in parallel with the async warmup burst on `is_last` (zero `moe_*` buffer refs!).
            let mut chunk_commit_dur = Duration::ZERO;
            if end > kv_keep_from {
                self.write_i32_slot("io_df_commit_sp", &[p_pos as i32])?;
                self.write_i32_slot("io_df_commit_nc", &[n_toks as i32])?;
                let cp_opt = if use_tail && self.commit_prefill_tail_runner.is_some() {
                    self.commit_prefill_tail_runner.as_mut()
                } else if use_sparse && self.commit_prefill_sparse_runner.is_some() {
                    self.commit_prefill_sparse_runner.as_mut()
                } else {
                    self.commit_prefill_runner.as_mut()
                };
                if let Some(cp) = cp_opt {
                    let nc_var = cp
                        .ncommit_var_name()
                        .unwrap_or("dflash_ncommit_64")
                        .to_string();
                    let mut cvars = HashMap::new();
                    cvars.insert("dflash_pos".to_string(), p_pos as i64);
                    cvars.insert(nc_var, n_toks as i64);
                    chunk_commit_dur = if cfg.profile_prefill && !profiled_pf_commit_once {
                        profiled_pf_commit_once = true;
                        cp.execute_profiled(&mut self.rt, &cvars, timeout, None)?
                    } else {
                        cp.execute(&mut self.rt, &cvars, timeout)?
                    };
                    pf_commit_ns += chunk_commit_dur.as_nanos();
                }
            }
            pf_moe_ns += chunk_moe_ns;
            if cfg.profile_prefill {
                eprintln!(
                    "  [qwen4-rs --profile-prefill] chunk #{} [{}..{}, n={}, sparse={}, tail={}]: ple_prefill_ms={:.3}, gpu_prefill_ms={:.3}, commit_prefill_ms={:.3}, moe_prefill_swap_ms={:.3}",
                    pf_chunks,
                    p_pos,
                    end,
                    n_toks,
                    use_sparse,
                    use_tail,
                    chunk_ple_ns as f64 / 1e6,
                    chunk_gpu_dur.as_secs_f64() * 1000.0,
                    chunk_commit_dur.as_secs_f64() * 1000.0,
                    chunk_moe_ns as f64 / 1e6,
                );
            }
            p_pos = end;
        }

        let mut pf_proj_ns = 0u128;
        if let Some(ref mut proj) = self.project_last_runner {
            let empty_vars = HashMap::new();
            pf_proj_ns = proj.execute(&mut self.rt, &empty_vars, timeout)?.as_nanos();
        }

        let first_tok: i32 = if let Some(lbuf) = self.shared_slots.get("io_prefill_logits") {
            sample_first_token_from_logits(lbuf.slice()?, self.em.vocab_size, cfg, &mut rng)
        } else {
            *seq.last().unwrap()
        };
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        if cfg.profile_prefill {
            let ple_ms_tot = ple_prefill_ns as f64 / 1e6;
            let gpu_ms_tot = pf_gpu_ns as f64 / 1e6;
            let com_ms_tot = pf_commit_ns as f64 / 1e6;
            let moe_ms_tot = pf_moe_ns as f64 / 1e6;
            let proj_ms_tot = pf_proj_ns as f64 / 1e6;
            let other_ms = (prefill_ms - ple_ms_tot - gpu_ms_tot - com_ms_tot - moe_ms_tot - proj_ms_tot).max(0.0);
            let pp_tps = if prefill_ms > 0.0 { (new_prefill_tokens as f64) * 1000.0 / prefill_ms } else { 0.0 };
            eprintln!(
                "[qwen4-rs --profile-prefill] TOTAL new_toks={} chunks={} wall={:.2} ms (PP={:.1} t/s) | ple_prefill_ms={:.2} | gpu_prefill_ms={:.2} | commit_prefill_ms={:.2} | moe_prefill_swap_ms={:.2} | project_last_ms={:.2} | other_ms={:.2}",
                new_prefill_tokens, pf_chunks, prefill_ms, pp_tps,
                ple_ms_tot, gpu_ms_tot, com_ms_tot, moe_ms_tot, proj_ms_tot, other_ms,
            );
        }

        // Trunk & DFlash-2 KV are now 100% exact through `0 .. prompt_len - 1`.
        let mut committed_len = prompt_len;
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens.min(4096));
        let first_u32 = (first_tok.max(0) as u32) % (self.tokenizer.vocab_size as u32);
        seq.push(first_u32 as i32);
        generated.push(first_u32);
        let keep_after_first = on_chunk(&[first_u32], &self.tokenizer);

        let max_tree_t = self.tree_bundles.keys().copied().max().unwrap_or(0);
        let mut accept_hist = vec![0usize; k_max.max(max_tree_t) + 1];
        let mut k_hist: BTreeMap<usize, usize> = BTreeMap::new();
        let mut hit_stop = is_stop(first_u32);

        if hit_stop || !keep_after_first || generated.len() >= max_tokens || prompt_len + 1 >= self.em.max_context {
            let (sw_early, _, _) = self.join_multi_bank_moe()?;
            moe_swaps += sw_early;
            self.cached_ids = seq[..committed_len].iter().map(|&x| x as u32).collect();
            let text = self.tokenizer.decode(&generated);
            return Ok(GenerateStats {
                prompt_tokens: prompt_len,
                cached_prefix_tokens: eff_start_pos,
                prefill_tokens: new_prefill_tokens,
                generated_tokens: generated.len(),
                rounds: 0,
                load_ms: self.load_ms,
                prefill_ms,
                decode_ms: 0.0,
                draft_ms: 0.0,
                verify_ms: 0.0,
                rewind_ms: 0.0,
                ple_prefill_us: ple_prefill_ns as f64 / 1e3,
            ple_us: ple_ns as f64 / 1e3,
                ple_hit_rate: self.ple_cache.as_ref().map(|p| {
                    let dh = p.hits.saturating_sub(ple_h0);
                    let dm = p.misses.saturating_sub(ple_m0);
                    if dh + dm == 0 { 0.0 } else { dh as f64 / (dh + dm) as f64 }
                }).unwrap_or(0.0),
                moe_us: moe_ns as f64 / 1e3,
                moe_swaps,
                moe_hit_rate: self.multi_moe.as_ref().map(|m| m.decode_hit_rate()).unwrap_or(0.0),
                tok_per_s: 0.0,
                accept_per_round: 0.0,
                accept_hist,
                k_hist,
                pld_rounds: 0,
                pld_acc: 0,
                hit_stop,
                text,
                token_ids: generated,
            });
        }

        // ---- Phase 2: Fully Pipelined Dynamic-K DFlash-2 Decode Loop ----
        // Hardware FIFO chains `rewind -> commit_decode -> next_draft` back-to-back on AMD:0 COMPUTE:0
        // with ZERO CPU gap while CPU + AMD:0 SDMA:0 run ALL MoE eviction/ReBAR promote/slot_map flips,
        // NVMe PLE anchor prefetch, and SSE streaming 100% IN PARALLEL inside the ~5ms draft window!
        let t_dec = Instant::now();
        let mut pos: i64 = prompt_len as i64;
        let mut anchor: i32 = first_u32 as i32;
        let mut rounds = 0usize;
        let mut draft_ns = 0u128;
        let mut verify_ns = 0u128;
        let mut rewind_ns = 0u128;
        let eff_k = if cfg.top_k > 0 { cfg.top_k.min(64) } else { 64 };

        let mut profiled_once = false;
        let mut profiled_rewind_once = false;
        let mut profiled_commit_once = false;
        let mut profiled_draft_once = false;
        let mut last_verify_ms: Option<f64> = None;
        let mut pld_rounds = 0usize;
        let mut pld_acc = 0usize;
        let mut pld_cooldown = 0usize;
        if cfg.pld_enabled {
            let want_n = cfg.pld_ngram.max(1);
            let want_min_n = if cfg.pld_min_ngram > 0 {
                cfg.pld_min_ngram.clamp(1, want_n)
            } else {
                want_n
            };
            let need_new = self
                .pld_index
                .as_ref()
                .map(|p| {
                    p.ngram != want_n
                        || p.min_ngram != want_min_n
                        || p.confirmed_3gram != cfg.pld_confirmed_3gram
                })
                .unwrap_or(true);
            if need_new {
                self.pld_index = Some(PldIndex::with_options(want_n, want_min_n, cfg.pld_confirmed_3gram));
            }
            if let Some(ref mut pld) = self.pld_index {
                pld.reset_to_prefix(eff_start_pos);
            }
        }
        let mut avail_pld_ks: Vec<usize> = self.k_bundles.keys().copied().collect();
        avail_pld_ks.sort_unstable();
        avail_pld_ks.reverse(); // prefer largest linear verify bundle (7 -> 5 -> 3) for max PLD gain!

        // Discover exact draft IO slots for EVERY active K in `k_choices` (supports `--dynamic-k-streak`!)
        let mut draft_io_by_k: HashMap<usize, (String, String, String, bool)> = HashMap::new();
        for &kv in &k_choices {
            let kb = &self.k_bundles[&kv];
            let u_s = kb
                .draft_runner
                .find_input_slot("io_df_u_")
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("io_df_u_{}", kv));
            let dp_s = kb
                .draft_runner
                .find_output_slot("io_df_draft_packed")
                .map(|s| s.to_string())
                .unwrap_or_else(|| "io_df_draft_packed".to_string());
            let dg_s = kb
                .draft_greedy_runner
                .as_ref()
                .and_then(|r| r.find_output_slot("io_draft_tokens"))
                .map(|s| s.to_string())
                .unwrap_or_else(|| "io_draft_tokens".to_string());
            draft_io_by_k.insert(kv, (u_s, dp_s, dg_s, kb.draft_greedy_runner.is_some()));
        }

        let max_ctx = self.em.max_context;
        let max_k_for_pos = |pos_u: usize| -> usize {
            let ctx_rem = max_ctx.saturating_sub(pos_u);
            let mut mk = ctx_rem.saturating_sub(1).min(k_max);
            if qsa_thresh > 0 && pos_u + 1 < qsa_thresh {
                let fast_cap = qsa_fast_limit.saturating_sub(pos_u + 1);
                if fast_cap >= k_lo {
                    mk = mk.min(fast_cap);
                }
            }
            mk.max(k_lo)
        };

        // Optional `v6`/`v7` adaptive DDTree lossless staircase (`--tree-verify [6 | 8 | 6,8 | 3,8 | 3,6,8]`).
        let active_tree_modes: Vec<DecodeMode> = match cfg.tree_verify_modes {
            None => Vec::new(),
            Some(ref req) if req.is_empty() => {
                // Bare `--tree-verify`: default to T=8 if loaded, else T=6, else highest available tree bundle.
                if self.tree_bundles.contains_key(&8) {
                    vec![DecodeMode::Tree(8)]
                } else if self.tree_bundles.contains_key(&6) {
                    vec![DecodeMode::Tree(6)]
                } else if self.tree_bundles.contains_key(&4) {
                    vec![DecodeMode::Tree(4)]
                } else if let Some(&t_max) = self.tree_bundles.keys().max() {
                    vec![DecodeMode::Tree(t_max)]
                } else {
                    Vec::new()
                }
            }
            Some(ref req) => {
                let mut ms = Vec::new();
                for &m in req {
                    if self.tree_bundles.contains_key(&m) {
                        ms.push(DecodeMode::Tree(m));
                    } else if self.k_bundles.contains_key(&m) {
                        ms.push(DecodeMode::Linear(m));
                    }
                }
                ms
            }
        };
        let tree_mode_active = active_tree_modes.iter().any(|m| matches!(m, DecodeMode::Tree(_)));
        let tree_conf_gating = cfg.dynamic_k_thresholds.is_some();
        let tree_sparse_avail: HashMap<usize, bool> = self
            .tree_bundles
            .iter()
            .map(|(&t, tb)| (t, tb.verify_tree_sparse_runner.is_some()))
            .collect();
        let can_use_tree_at = |t_sz: usize, pos_u: usize| -> bool {
            if pos_u + t_sz >= max_ctx {
                return false;
            }
            if qsa_thresh == 0 {
                return true;
            }
            if pos_u + t_sz <= qsa_fast_limit {
                return true;
            }
            pos_u + 1 >= qsa_thresh && tree_sparse_avail.get(&t_sz).copied().unwrap_or(false)
        };

        // Kick off Round 1 `draft` asynchronously + async PLE prefetch for initial `anchor`.
        let allow_tree_4 = active_tree_modes.contains(&DecodeMode::Tree(4));
        let allow_tree_6 = active_tree_modes.contains(&DecodeMode::Tree(6));
        let allow_tree_8 = active_tree_modes.contains(&DecodeMode::Tree(8));
        enum PldChoice {
            Tree(PldBuiltTree),
            Linear(Vec<i32>),
        }
        let pld_k7_min_mlen = cfg.pld_k7_min_mlen.max(3);
        let pick_pld = |pld_opt: &mut Option<PldIndex>, seq: &[i32], pos_u: usize| -> Option<PldChoice> {
            let pld = pld_opt.as_mut()?;
            pld.sync_before_lookup(seq);
            let mlen = pld.max_match_len(seq);
            if mlen == 0 {
                // Opt-in high-precision confirmed-3gram fallback (fires ONLY if 2 most recent 3-gram
                // occurrences agree on the next 2 tokens; self-calibrates K=5 if >=4 agree else K=3!).
                if pld.confirmed_3gram {
                    let mk = max_k_for_pos(pos_u);
                    if let Some((cont, _agreed)) =
                        pld.lookup_confirmed_3gram_continuation(seq, &avail_pld_ks, mk)
                    {
                        return Some(PldChoice::Linear(cont));
                    }
                }
                return None;
            }
            // 1. Multi-Continuation Tree PLD (`--tree-verify` + `--pld`):
            //    - When >=2 distinct suffix continuations exist: pack into T=8/T=6/T=4 trie (optimal sum p_u(c_j)!).
            //    - When only 1 verbatim continuation exists AND matching linear K=7/K=5 bundle is ready:
            //      fall through to Linear PLD (skips 64-op commit_leaf completely on full accept!).
            if tree_mode_active {
                let try_t = if mlen >= 7 && allow_tree_8 && can_use_tree_at(8, pos_u) {
                    Some(8usize)
                } else if allow_tree_6 && can_use_tree_at(6, pos_u) {
                    Some(6usize)
                } else if allow_tree_8 && can_use_tree_at(8, pos_u) {
                    Some(8usize)
                } else if allow_tree_4 && can_use_tree_at(4, pos_u) {
                    Some(4usize)
                } else {
                    None
                };
                if let Some(t_pref) = try_t {
                    if let Some(pt) = pld.build_pld_tree(seq, t_pref) {
                        let prefer_linear_chain = pt.n_continuations <= 1
                            && avail_pld_ks.iter().any(|&k| k <= max_k_for_pos(pos_u) && k + 1 >= t_pref);
                        if !prefer_linear_chain {
                            return Some(PldChoice::Tree(pt));
                        }
                    }
                }
            }
            // 2. Match-Length-Adaptive Linear PLD with full K=7 jump (`mlen >= 5`) + graceful fallback (`7 -> 5 -> 3`)!
            //    Never capped by dynamic_k level: uses full `max_k_for_pos(pos_u)`, and never drops a valid
            //    match just because the most recent hit is within 5..6 tokens of `seq.len()`.
            let mk = max_k_for_pos(pos_u);
            let try_ks: Vec<usize> = if mlen >= pld_k7_min_mlen {
                avail_pld_ks.iter().copied().filter(|&k| k <= mk).collect()
            } else {
                let mut v: Vec<usize> = avail_pld_ks.iter().copied().filter(|&k| k <= mk && k <= 5).collect();
                for &k in &avail_pld_ks {
                    if k <= mk && k > 5 {
                        v.push(k);
                    }
                }
                v
            };
            for pld_k in try_ks {
                if let Some(cont) = pld.lookup(seq, pld_k) {
                    return Some(PldChoice::Linear(cont));
                }
            }
            None
        };

        let mut draft_in_flight = false;
        let mut draft_used_greedy = false;
        let mut draft_tree_t_in_flight: Option<usize> = None;
        let mut pld_tree_in_flight: Option<PldBuiltTree> = None;
        let mut pld_in_flight: Option<Vec<i32>> = None;
        // Tracks previous round's async commit_decode runner when PLD skips `draft`, so we wait (~0.00ms
        // behind MoE) before launching PLD `verify` (guaranteeing 0 race on io_df_aux_verify & trunk state!).
        let mut pending_commit_wait: Option<(bool, usize)> = None;
        let mut draft_k_in_flight: usize =
            choose_next_draft_k(&k_choices, cfg.dynamic_k_streak, 0, max_k_for_pos(pos as usize));
        if generated.len() < max_tokens && (pos as usize) + k_lo < self.em.max_context {
            let pld_hit_r1 = if cfg.pld_enabled && pld_cooldown == 0 {
                pick_pld(&mut self.pld_index, &seq, pos as usize)
            } else {
                None
            };
            if let Some(choice) = pld_hit_r1 {
                match choice {
                    PldChoice::Tree(pt) => {
                        let _ = self.prefetch_ple_tree_rows(&seq[..pos as usize], &pt.node_tok, &pt.topology.hl_parents);
                        draft_tree_t_in_flight = Some(pt.t_tree);
                        pld_tree_in_flight = Some(pt);
                        pld_in_flight = None;
                        draft_used_greedy = false;
                        pending_commit_wait = None;
                    }
                    PldChoice::Linear(cont) => {
                        let h_lo = (pos as usize).saturating_sub(8);
                        let mut pf_seq = Vec::with_capacity((seq.len() - h_lo) + cont.len());
                        pf_seq.extend_from_slice(&seq[h_lo..]);
                        pf_seq.extend_from_slice(&cont);
                        let _ = self.prefetch_ple_rows(&pf_seq, (pos as usize) - h_lo, cont.len() + 1);
                        draft_k_in_flight = cont.len();
                        pld_in_flight = Some(cont);
                        pld_tree_in_flight = None;
                        draft_tree_t_in_flight = None;
                        draft_used_greedy = false;
                        pending_commit_wait = None;
                    }
                }
            } else {
                self.write_i32_slot("io_df_anchor", &[anchor])?;
                let mut dvars = HashMap::new();
                dvars.insert("dflash_pos".to_string(), pos);
                let round1_mode = if tree_mode_active {
                    choose_next_tree_draft_mode(&active_tree_modes, cfg.dynamic_k_streak, 0, tree_conf_gating, k_lo, |t| {
                        can_use_tree_at(t, pos as usize)
                    })
                } else {
                    DecodeMode::Linear(draft_k_in_flight)
                };
                match round1_mode {
                DecodeMode::Tree(t_sz) => {
                    let eff_t = if greedy { 1e-5f32 } else { cfg.temperature.max(1e-5) };
                    let u_tree: Vec<f32> = (0..(t_sz - 1)).map(|_| rng.next_u24_f64() as f32).collect();
                    let u_slot = self.tree_bundles[&t_sz].u_slot.clone();
                    self.write_f32_slot("io_df_temp", &[eff_t])?;
                    self.write_f32_slot(&u_slot, &u_tree)?;
                    let td = self
                        .tree_bundles
                        .get_mut(&t_sz)
                        .unwrap()
                        .draft_tree_runner
                        .execute_async(&mut self.rt, &dvars)?;
                    draft_ns += td.as_nanos();
                    draft_tree_t_in_flight = Some(t_sz);
                    draft_used_greedy = false;
                }
                DecodeMode::Linear(lk) => {
                    draft_k_in_flight = lk;
                    let (ref u_slot, _, _, has_dg) = draft_io_by_k[&draft_k_in_flight];
                    if greedy && has_dg {
                        let td = self
                            .k_bundles
                            .get_mut(&draft_k_in_flight)
                            .unwrap()
                            .draft_greedy_runner
                            .as_mut()
                            .unwrap()
                            .execute_async(&mut self.rt, &dvars)?;
                        draft_ns += td.as_nanos();
                        draft_used_greedy = true;
                    } else {
                        let eff_t = if greedy { 1e-5f32 } else { cfg.temperature.max(1e-5) };
                        let u_draft: Vec<f32> = (0..draft_k_in_flight).map(|_| rng.next_u24_f64() as f32).collect();
                        self.write_f32_slot("io_df_temp", &[eff_t])?;
                        self.write_f32_slot(u_slot, &u_draft)?;
                        let td = self
                            .k_bundles
                            .get_mut(&draft_k_in_flight)
                            .unwrap()
                            .draft_runner
                            .execute_async(&mut self.rt, &dvars)?;
                        draft_ns += td.as_nanos();
                        draft_used_greedy = false;
                    }
                    draft_tree_t_in_flight = None;
                }
            }
            }
            if pld_tree_in_flight.is_none() && pld_in_flight.is_none() {
                let _ = self.prefetch_ple_rows(&seq, pos as usize, 1);
            }
            draft_in_flight = true;
        }

        while draft_in_flight && generated.len() < max_tokens {
            let pos_u = pos as usize;
            let ctx_rem = self.em.max_context.saturating_sub(pos_u);
            if ctx_rem <= k_lo {
                break;
            }
            rounds += 1;
            let prev_pos = pos;

            // ---- Tree-Verify Round (`v6`/`v7`/`v8` DDTree T=4/6/8 + Confidence-Gated Pruning, OR Multi-Continuation Tree PLD!) ----
            if let Some(t_draft) = draft_tree_t_in_flight {
                let (tree_k_depth, tree_out_slot) = {
                    let tb = &self.tree_bundles[&t_draft];
                    (tb.verify_k, tb.out_slot.clone())
                };

                let mut t_sz = t_draft;
                let is_pld_tree_round: bool;
                let tree_node_tok: Vec<i32>;
                let tree_parents: Vec<i32>;
                let tree_draw_children: Vec<Vec<usize>>;
                let tree_q_dists: Vec<Vec<(u32, f32)>>;
                let tree_meta_u32: [u32; 16];

                if let Some(ptree) = pld_tree_in_flight.take() {
                    let t_dw = Instant::now();
                    if let Some((was_tree, prev_id)) = pending_commit_wait.take() {
                        if was_tree {
                            if let Some(tb) = self.tree_bundles.get_mut(&prev_id) {
                                tb.commit_decode_tree_runner.wait_complete(&mut self.rt, timeout)?;
                            }
                        } else if let Some(cd) = self
                            .k_bundles
                            .get_mut(&prev_id)
                            .and_then(|kb| kb.commit_decode_runner.as_mut())
                        {
                            cd.wait_complete(&mut self.rt, timeout)?;
                        }
                        draft_ns += t_dw.elapsed().as_nanos();
                    }
                    is_pld_tree_round = true;
                    tree_node_tok = ptree.node_tok;
                    tree_parents = ptree.topology.hl_parents;
                    tree_draw_children = ptree.topology.verify_children;
                    tree_q_dists = Vec::new();
                    tree_meta_u32 = ptree.io_tree_meta;
                } else {
                    let t_dw = Instant::now();
                    self.tree_bundles
                        .get_mut(&t_draft)
                        .unwrap()
                        .draft_tree_runner
                        .wait_complete(&mut self.rt, timeout)?;
                    draft_ns += t_dw.elapsed().as_nanos();

                    let packed_len = ddtree_packed_i32_len(t_draft, tree_k_depth, sel_k);
                    let packed_i32 = self.read_i32_slot(&tree_out_slot, packed_len)?;
                    let mut tree = unpack_ddtree_packed(&packed_i32, t_draft, tree_k_depth, sel_k)?;

                    // 100.000% lossless in-round confidence-gated tree pruning (`T=8 -> T=6 -> T=4` / `T=6 -> T=4`)!
                    if tree_conf_gating {
                        let mut prune_ts: Vec<usize> = active_tree_modes
                            .iter()
                            .filter_map(|&m| match m {
                                DecodeMode::Tree(t) if t <= t_draft && can_use_tree_at(t, pos_u) => Some(t),
                                DecodeMode::Linear(3)
                                    if 4 <= t_draft
                                        && self.tree_bundles.contains_key(&4)
                                        && can_use_tree_at(4, pos_u) =>
                                {
                                    Some(4)
                                }
                                _ => None,
                            })
                            .collect();
                        prune_ts.sort_unstable();
                        prune_ts.dedup();
                        if prune_ts.len() > 1 {
                            let (t_ver, pruned_tree, _conf) =
                                tree.select_confidence_gated_tree(&prune_ts, &dyn_thresholds)?;
                            t_sz = t_ver;
                            tree = pruned_tree;
                        }
                    }

                    tree_meta_u32 = tree.to_io_tree_meta()?;
                    tree_draw_children = tree.children_in_draw_order();
                    tree_q_dists = tree.q_dists_per_node();
                    tree_node_tok = tree.node_tok;
                    tree_parents = tree.parent_idx;
                    is_pld_tree_round = false;
                }

                let (meta_slot, commit_meta_slot, has_sp_v, has_sp_cl) = {
                    let tb = &self.tree_bundles[&t_sz];
                    (
                        tb.meta_slot.clone(),
                        tb.commit_meta_slot.clone(),
                        tb.verify_tree_sparse_runner.is_some(),
                        tb.commit_leaf_sparse_runner.is_some(),
                    )
                };

                self.write_u32_slot(&meta_slot, &tree_meta_u32)?;
                *k_hist.entry(t_sz).or_insert(0) += 1;

                let use_sparse_tree = qsa_thresh > 0 && (pos_u + 1 >= qsa_thresh) && has_sp_v;
                let (ver_ple_slots, ver_in_slot, ver_out_slot) = {
                    let tb = &self.tree_bundles[&t_sz];
                    let vr = if use_sparse_tree {
                        tb.verify_tree_sparse_runner.as_ref().unwrap()
                    } else {
                        &tb.verify_tree_runner
                    };
                    let in_s = vr
                        .find_input_slot("io_verify_in_tokens")
                        .or_else(|| vr.find_input_slot("io_tokens"))
                        .unwrap_or("io_verify_in_tokens")
                        .to_string();
                    let out_s = vr
                        .find_output_slot("io_verify_qpacked")
                        .unwrap_or("io_verify_qpacked")
                        .to_string();
                    (vr.ple_staged_slots.clone(), in_s, out_s)
                };

                ple_ns += self.stage_ple_tree_rows_into_slots(
                    &seq[..pos_u],
                    &tree_node_tok,
                    &tree_parents,
                    &ver_ple_slots,
                    &mut ple_scratch,
                )?;
                self.write_i32_slot(&ver_in_slot, &tree_node_tok)?;
                let eff_t = if greedy { 1e-5f32 } else { cfg.temperature.max(1e-5) };
                self.write_f32_slot("io_sample_params", &[1.0 / eff_t, eff_k as f32, cfg.top_p])?;

                // Barrier: ensure background MoE swap (overlapped behind draft + PLE) completed before verify_tree!
                let (sw_j, mns_j, _) = self.join_multi_bank_moe()?;
                moe_swaps += sw_j;
                moe_ns += mns_j;

                let mut vvars = HashMap::new();
                vvars.insert("start_pos".to_string(), pos);
                vvars.insert("pos".to_string(), pos);
                let tv = {
                    let tb = self.tree_bundles.get_mut(&t_sz).unwrap();
                    let vr = if use_sparse_tree {
                        tb.verify_tree_sparse_runner.as_mut().unwrap()
                    } else {
                        &mut tb.verify_tree_runner
                    };
                    let do_prof = cfg.profile_verify && !profiled_once && (rounds >= 3 || generated.len() + t_sz >= max_tokens);
                    if do_prof {
                        profiled_once = true;
                        vr.execute_profiled(&mut self.rt, &vvars, timeout, last_verify_ms)?
                    } else {
                        let d = vr.execute(&mut self.rt, &vvars, timeout)?;
                        last_verify_ms = Some(d.as_secs_f64() * 1000.0);
                        d
                    }
                };
                verify_ns += tv.as_nanos();

                let raw_qp = self.read_f32_slot(&ver_out_slot, t_sz * 2 * compact_m)?;
                let (mut t_ids, mut t_probs, nan_slot_mask) =
                    unpack_rdna3_qpacked(&raw_qp, t_sz, compact_m);
                if nan_slot_mask != 0 {
                    eprintln!(
                        "[qwen4-rs ERR] NaN tree-verify logits at pos={} round={} t_sz={} sparse={} mask={:#x} moe_swaps={}",
                        pos, rounds, t_sz, use_sparse_tree, nan_slot_mask, moe_swaps
                    );
                    if (nan_slot_mask & 1) != 0 {
                        let _ = self.join_multi_bank_moe();
                        self.cached_ids.clear();
                        return Err(format!(
                            "NaN tree-verify logits at pos={} round={} t_sz={} mask={:#x}",
                            pos, rounds, t_sz, nan_slot_mask
                        ));
                    }
                }
                if cfg.min_p > 0.0 {
                    apply_min_p_sparse(&mut t_ids, &mut t_probs, cfg.min_p);
                }
                let node_tok_u32: Vec<u32> = tree_node_tok.iter().map(|&t| t.max(0) as u32).collect();
                let (accepted_slots, bonus_u32) = if is_pld_tree_round {
                    verify_tree_deterministic_pld_sparse(
                        &tree_draw_children,
                        &node_tok_u32,
                        &t_ids,
                        &t_probs,
                        || rng.next_u24_f64(),
                    )
                } else {
                    let p_dists: Vec<Vec<(u32, f32)>> = t_ids
                        .iter()
                        .zip(t_probs.iter())
                        .map(|(ids, ps)| {
                            ids.iter()
                                .zip(ps.iter())
                                .filter(|&(&id, &p)| id >= 0 && p > 0.0)
                                .map(|(&id, &p)| (id as u32, p))
                                .collect()
                        })
                        .collect();
                    verify_tree_stochastic_sparse(
                        &tree_draw_children,
                        &node_tok_u32,
                        &tree_q_dists,
                        &p_dists,
                        || rng.next_u24_f64(),
                    )
                };
                let n_acc = accepted_slots.len().saturating_sub(1);
                if n_acc < accept_hist.len() {
                    accept_hist[n_acc] += 1;
                }

                let mut emitted_u32 = Vec::with_capacity(n_acc + 1);
                for &slot in &accepted_slots[1..] {
                    emitted_u32.push(node_tok_u32[slot]);
                }
                emitted_u32.push(bonus_u32);

                let mut kept_u32 = Vec::with_capacity(emitted_u32.len());
                for &t in &emitted_u32 {
                    let tid = t % (self.tokenizer.vocab_size as u32);
                    generated.push(tid);
                    kept_u32.push(tid);
                    seq.push(tid as i32);
                    if is_stop(tid) {
                        hit_stop = true;
                        break;
                    }
                    if generated.len() >= max_tokens {
                        break;
                    }
                }
                let n_commit = kept_u32.len();
                let win_leaf = accepted_slots[n_commit - 1];
                let next_pos = prev_pos + n_commit as i64;
                let next_anchor = *kept_u32.last().unwrap() as i32;

                // Pack 64B `io_commit_meta` + launch async `commit_leaf[_sparse]` -> `commit_decode_tree`
                let cm = pack_commit_meta(&tree_parents, win_leaf)?;
                let commit_meta_u32 = encode_commit_meta_u32(&cm, t_sz, None);
                self.write_u32_slot(&commit_meta_slot, &commit_meta_u32)?;

                let mut cl_vars = HashMap::new();
                cl_vars.insert("start_pos".to_string(), prev_pos);
                cl_vars.insert("pos".to_string(), prev_pos);
                let use_sparse_cl = use_sparse_tree && has_sp_cl;
                {
                    let tb = self.tree_bundles.get_mut(&t_sz).unwrap();
                    let clr = if use_sparse_cl {
                        tb.commit_leaf_sparse_runner.as_mut().unwrap()
                    } else {
                        &mut tb.commit_leaf_runner
                    };
                    let tr = if cfg.profile_draft && !profiled_rewind_once && rounds >= 3 {
                        profiled_rewind_once = true;
                        clr.execute_profiled(&mut self.rt, &cl_vars, timeout, None)?
                    } else {
                        clr.execute_async(&mut self.rt, &cl_vars)?
                    };
                    rewind_ns += tr.as_nanos();
                }

                self.write_i32_slot("io_df_commit_sp", &[prev_pos as i32])?;
                self.write_i32_slot("io_df_commit_nc", &[n_commit as i32])?;
                {
                    let cdt = &mut self.tree_bundles.get_mut(&t_sz).unwrap().commit_decode_tree_runner;
                    let mut cvars = HashMap::new();
                    cvars.insert("dflash_pos".to_string(), prev_pos);
                    if let Some(ncv) = cdt.ncommit_var_name() {
                        cvars.insert(ncv.to_string(), n_commit as i64);
                    }
                    let tc = if cfg.profile_draft && !profiled_commit_once && rounds >= 3 {
                        profiled_commit_once = true;
                        cdt.execute_profiled(&mut self.rt, &cvars, timeout, None)?
                    } else {
                        cdt.execute_async(&mut self.rt, &cvars)?
                    };
                    draft_ns += tc.as_nanos();
                }

                let keep_going = on_chunk(&kept_u32, &self.tokenizer);
                let will_continue = keep_going
                    && !hit_stop
                    && generated.len() < max_tokens
                    && ((next_pos as usize) + k_lo < self.em.max_context);

                committed_len = next_pos as usize;
                pos = next_pos;
                anchor = next_anchor;

                if is_pld_tree_round {
                    pld_rounds += 1;
                    pld_acc += n_acc;
                    pld_cooldown = if n_acc < 2 { 2 } else { 0 };
                } else if pld_cooldown > 0 {
                    pld_cooldown -= 1;
                }
                if will_continue {
                    let pld_hit_next = if cfg.pld_enabled && pld_cooldown == 0 {
                        pick_pld(&mut self.pld_index, &seq, pos as usize)
                    } else {
                        None
                    };
                    if let Some(choice) = pld_hit_next {
                        match choice {
                            PldChoice::Tree(pt) => {
                                let _ = self.prefetch_ple_tree_rows(&seq[..pos as usize], &pt.node_tok, &pt.topology.hl_parents);
                                draft_tree_t_in_flight = Some(pt.t_tree);
                                pld_tree_in_flight = Some(pt);
                                pld_in_flight = None;
                                draft_used_greedy = false;
                                pending_commit_wait = Some((true, t_sz));
                            }
                            PldChoice::Linear(cont) => {
                                let h_lo = (pos as usize).saturating_sub(8);
                                let mut pf_seq = Vec::with_capacity((seq.len() - h_lo) + cont.len());
                                pf_seq.extend_from_slice(&seq[h_lo..]);
                                pf_seq.extend_from_slice(&cont);
                                let _ = self.prefetch_ple_rows(&pf_seq, (pos as usize) - h_lo, cont.len() + 1);
                                draft_k_in_flight = cont.len();
                                pld_in_flight = Some(cont);
                                pld_tree_in_flight = None;
                                draft_tree_t_in_flight = None;
                                draft_used_greedy = false;
                                pending_commit_wait = Some((true, t_sz));
                            }
                        }
                    } else {
                        self.write_i32_slot("io_df_anchor", &[anchor])?;
                        let mut next_dvars = HashMap::new();
                        next_dvars.insert("dflash_pos".to_string(), pos);
                        let next_mode = choose_next_tree_draft_mode(
                            &active_tree_modes,
                            cfg.dynamic_k_streak,
                            n_acc,
                            tree_conf_gating,
                            k_lo,
                            |t| can_use_tree_at(t, pos as usize),
                        );
                        match next_mode {
                        DecodeMode::Tree(next_t) => {
                            let u_tree: Vec<f32> = (0..(next_t - 1)).map(|_| rng.next_u24_f64() as f32).collect();
                            let next_u_slot = self.tree_bundles[&next_t].u_slot.clone();
                            self.write_f32_slot("io_df_temp", &[eff_t])?;
                            self.write_f32_slot(&next_u_slot, &u_tree)?;
                            let do_prof_dt = cfg.profile_draft && !profiled_draft_once && rounds >= 3;
                            if do_prof_dt {
                                let cdt = &mut self.tree_bundles.get_mut(&t_sz).unwrap().commit_decode_tree_runner;
                                cdt.wait_complete(&mut self.rt, timeout)?;
                                profiled_draft_once = true;
                            }
                            let td = if do_prof_dt {
                                self.tree_bundles
                                    .get_mut(&next_t)
                                    .unwrap()
                                    .draft_tree_runner
                                    .execute_profiled(&mut self.rt, &next_dvars, timeout, None)?
                            } else {
                                self.tree_bundles
                                    .get_mut(&next_t)
                                    .unwrap()
                                    .draft_tree_runner
                                    .execute_async(&mut self.rt, &next_dvars)?
                            };
                            draft_ns += td.as_nanos();
                            draft_tree_t_in_flight = Some(next_t);
                            draft_used_greedy = false;
                        }
                        DecodeMode::Linear(next_k) => {
                            draft_k_in_flight = next_k;
                            let (ref next_u_slot, _, _, next_has_dg) = draft_io_by_k[&draft_k_in_flight];
                            if greedy && next_has_dg {
                                let td = self
                                    .k_bundles
                                    .get_mut(&draft_k_in_flight)
                                    .unwrap()
                                    .draft_greedy_runner
                                    .as_mut()
                                    .unwrap()
                                    .execute_async(&mut self.rt, &next_dvars)?;
                                draft_ns += td.as_nanos();
                                draft_used_greedy = true;
                            } else {
                                let u_draft: Vec<f32> = (0..draft_k_in_flight).map(|_| rng.next_u24_f64() as f32).collect();
                                self.write_f32_slot("io_df_temp", &[eff_t])?;
                                self.write_f32_slot(next_u_slot, &u_draft)?;
                                let td = self
                                    .k_bundles
                                    .get_mut(&draft_k_in_flight)
                                    .unwrap()
                                    .draft_runner
                                    .execute_async(&mut self.rt, &next_dvars)?;
                                draft_ns += td.as_nanos();
                                draft_used_greedy = false;
                            }
                            draft_tree_t_in_flight = None;
                        }
                    }
                    }
                    draft_in_flight = true;

                    let next_is_pld = pld_tree_in_flight.is_some() || pld_in_flight.is_some();
                    if !next_is_pld {
                        let _ = self.prefetch_ple_rows(&seq, pos as usize, 1);
                    }
                    let skip_pld_swaps = next_is_pld
                        && cfg.adaptive_moe_swaps
                        && self.multi_moe.as_ref().and_then(|c| c.ema_decode_hr).unwrap_or(0.0) >= 0.55;
                    let step_swaps = if skip_pld_swaps { 0 } else { cfg.max_moe_swaps_per_step };
                    if pending_warmup_budget > 0 && !next_is_pld && step_swaps > 0 {
                        let (sw_prev, mns_drain) = self.submit_multi_bank_moe_background(t_sz, false, 0, false)?;
                        let (sw_prev2, n_sub, mns_w) =
                            self.submit_global_warmup_batch_background(pending_warmup_budget.min(6))?;
                        moe_swaps += sw_prev + sw_prev2;
                        moe_ns += mns_drain + mns_w;
                        pending_warmup_budget = if n_sub == 0 { 0 } else { pending_warmup_budget.saturating_sub(n_sub) };
                    } else {
                        let (sw_prev, mns_sub) = self.submit_multi_bank_moe_background(t_sz, false, step_swaps, cfg.adaptive_moe_swaps)?;
                        moe_swaps += sw_prev;
                        moe_ns += mns_sub;
                    }
                } else {
                    {
                        let tb = self.tree_bundles.get_mut(&t_sz).unwrap();
                        let clr = if use_sparse_cl {
                            tb.commit_leaf_sparse_runner.as_mut().unwrap()
                        } else {
                            &mut tb.commit_leaf_runner
                        };
                        let t_rw = Instant::now();
                        clr.wait_complete(&mut self.rt, timeout)?;
                        rewind_ns += t_rw.elapsed().as_nanos();
                    }
                    {
                        let cdt = &mut self.tree_bundles.get_mut(&t_sz).unwrap().commit_decode_tree_runner;
                        let t_cw = Instant::now();
                        cdt.wait_complete(&mut self.rt, timeout)?;
                        draft_ns += t_cw.elapsed().as_nanos();
                    }
                    let (sw_prev, mns_j, _) = self.join_multi_bank_moe()?;
                    moe_swaps += sw_prev;
                    moe_ns += mns_j;
                    let mns_a = self.submit_multi_bank_moe_async(t_sz, false, cfg.max_moe_swaps_per_step, cfg.adaptive_moe_swaps)?;
                    let (sw_end, mns_b) = self.finish_multi_bank_moe()?;
                    moe_swaps += sw_end;
                    moe_ns += mns_a + mns_b;
                    break;
                }
                continue;
            }

            // Compute max_k_allowed cleanly (respecting max_context AND avoiding sparse verify before pos + 1 >= qsa_thresh!)
            let max_k_allowed = max_k_for_pos(pos_u);

            // 2a. Wait for already-in-flight `draft` (or zero-ms PLD continuation short-circuit!)
            let t_dw = Instant::now();
            let is_pld_round: bool;
            let dk: usize;
            let draft_all: Vec<i32>;
            let mut cand_all: Vec<Vec<i32>> = Vec::new();
            let mut q_all: Vec<Vec<f32>> = Vec::new();
            if let Some(pld_cont) = pld_in_flight.take() {
                // Ensure previous round's async commit_decode finished (~0.00ms, already overlapped behind MoE!)
                if let Some((was_tree, prev_id)) = pending_commit_wait.take() {
                    if was_tree {
                        if let Some(tb) = self.tree_bundles.get_mut(&prev_id) {
                            tb.commit_decode_tree_runner.wait_complete(&mut self.rt, timeout)?;
                        }
                    } else if let Some(cd) = self
                        .k_bundles
                        .get_mut(&prev_id)
                        .and_then(|kb| kb.commit_decode_runner.as_mut())
                    {
                        cd.wait_complete(&mut self.rt, timeout)?;
                    }
                    draft_ns += t_dw.elapsed().as_nanos();
                }
                is_pld_round = true;
                dk = pld_cont.len();
                draft_all = pld_cont;
            } else {
                is_pld_round = false;
                dk = draft_k_in_flight;
                let (_, ref dp_slot, ref dg_slot, _) = draft_io_by_k[&dk];
                if draft_used_greedy {
                    self.k_bundles
                        .get_mut(&dk)
                        .unwrap()
                        .draft_greedy_runner
                        .as_mut()
                        .unwrap()
                        .wait_complete(&mut self.rt, timeout)?;
                    draft_ns += t_dw.elapsed().as_nanos();
                    draft_all = self.read_i32_slot(dg_slot, dk)?;
                } else {
                    self.k_bundles
                        .get_mut(&dk)
                        .unwrap()
                        .draft_runner
                        .wait_complete(&mut self.rt, timeout)?;
                    draft_ns += t_dw.elapsed().as_nanos();

                    let total_i32 = dk + 2 * dk * sel_k;
                    let packed = self.read_i32_slot(dp_slot, total_i32)?;
                    draft_all = packed[0..dk].to_vec();
                    let c_base = dk;
                    let q_base = dk + dk * sel_k;
                    cand_all = Vec::with_capacity(dk);
                    q_all = Vec::with_capacity(dk);
                    for j in 0..dk {
                        cand_all.push(packed[c_base + j * sel_k..c_base + (j + 1) * sel_k].to_vec());
                        let qr: Vec<f32> = packed[q_base + j * sel_k..q_base + (j + 1) * sel_k]
                            .iter()
                            .map(|&bits| f32::from_bits(bits as u32))
                            .collect();
                        q_all.push(qr);
                    }
                }
            }

            // 2a0. 100% lossless confidence-gated dynamic-K selection (bypassed for exact-length PLD round!)
            let k_cur = if is_pld_round {
                dk
            } else if dk > k_lo && k_choices.len() > 1 {
                if greedy || cand_all.is_empty() {
                    k_choices
                        .iter()
                        .copied()
                        .filter(|&k| k <= max_k_allowed && k <= dk)
                        .max()
                        .unwrap_or(k_lo)
                } else {
                    choose_dynamic_k_multi(
                        &k_choices,
                        &draft_all,
                        &cand_all,
                        &q_all,
                        &dyn_thresholds,
                        Some(max_k_allowed.min(dk)),
                    )
                    .0
                }
            } else {
                dk
            };
            *k_hist.entry(k_cur).or_insert(0) += 1;

            let draft_ids = &draft_all[..k_cur];
            let cand_ids = if !cand_all.is_empty() { &cand_all[..k_cur] } else { &[][..] };
            let q_rows = if !q_all.is_empty() { &q_all[..k_cur] } else { &[][..] };

            // 2b. Verify [anchor, d_0, ..., d_{k_cur-1}] in ONE T = k_cur + 1 target trunk pass (dense or sparse QSA!)
            let use_sparse_verify = qsa_thresh > 0 && (pos_u + k_cur + 1) > qsa_fast_limit;
            let (ver_ple_slots, ver_in_slot, ver_out_slot, use_greedy_runner, use_sparse_runner) = {
                let kb = &self.k_bundles[&k_cur];
                let want_greedy = greedy
                    && (if use_sparse_verify {
                        kb.verify_greedy_sparse_runner.is_some() || kb.verify_greedy_runner.is_some()
                    } else {
                        kb.verify_greedy_runner.is_some()
                    });
                let (runner, is_sp) = if want_greedy {
                    if use_sparse_verify {
                        if let Some(ref r) = kb.verify_greedy_sparse_runner {
                            (r, true)
                        } else {
                            (kb.verify_greedy_runner.as_ref().unwrap(), false)
                        }
                    } else {
                        (kb.verify_greedy_runner.as_ref().unwrap(), false)
                    }
                } else if use_sparse_verify {
                    if let Some(ref r) = kb.verify_sparse_runner {
                        (r, true)
                    } else {
                        (&kb.verify_runner, false)
                    }
                } else {
                    (&kb.verify_runner, false)
                };
                let in_s = runner
                    .find_input_slot("io_verify_in_tokens")
                    .unwrap_or("io_verify_in_tokens")
                    .to_string();
                let out_s = if want_greedy {
                    runner
                        .find_output_slot("io_verify_tokens")
                        .unwrap_or("io_verify_tokens")
                        .to_string()
                } else {
                    runner
                        .find_output_slot("io_verify_qpacked")
                        .unwrap_or("io_verify_qpacked")
                        .to_string()
                };
                (runner.ple_staged_slots.clone(), in_s, out_s, want_greedy, is_sp)
            };

            let mut verify_in = Vec::with_capacity(k_cur + 1);
            verify_in.push(anchor);
            verify_in.extend_from_slice(draft_ids);

            // Slice only the tiny trailing history window needed by n-gram PLE (avoids cloning 100 KB `seq` every round!)
            let ple_hist_lo = pos_u.saturating_sub(8);
            let mut verify_seq = Vec::with_capacity((seq.len() - ple_hist_lo) + k_cur);
            verify_seq.extend_from_slice(&seq[ple_hist_lo..]);
            verify_seq.extend_from_slice(draft_ids);
            ple_ns += self.stage_ple_rows_into_slots(
                &verify_seq,
                pos_u - ple_hist_lo,
                k_cur + 1,
                &ver_ple_slots,
                "verify",
                &mut ple_scratch,
            )?;
            self.write_i32_slot(&ver_in_slot, &verify_in)?;

            // Barrier: ensure background MoE swap (overlapped behind draft + PLE) completed before verify!
            let (sw_j, mns_j, _) = self.join_multi_bank_moe()?;
            moe_swaps += sw_j;
            moe_ns += mns_j;

            let mut vvars = HashMap::new();
            vvars.insert("start_pos".to_string(), pos);
            vvars.insert("pos".to_string(), pos);
            if use_sparse_runner {
                for j in 0..=k_cur {
                    vvars.insert(
                        format!("qsa_tail_{}", j),
                        (pos + j as i64 + 1) % (qsa_kpool as i64),
                    );
                }
            }

            let (n_acc, bonus) = if use_greedy_runner {
                let kb = self.k_bundles.get_mut(&k_cur).unwrap();
                let runner = if use_sparse_runner {
                    kb.verify_greedy_sparse_runner.as_mut().unwrap()
                } else {
                    kb.verify_greedy_runner.as_mut().unwrap()
                };
                let do_prof = cfg.profile_verify && !profiled_once && (rounds >= 3 || generated.len() + k_cur + 1 >= max_tokens);
                let tv = if do_prof {
                    profiled_once = true;
                    runner.execute_profiled(&mut self.rt, &vvars, timeout, last_verify_ms)?
                } else {
                    let d = runner.execute(&mut self.rt, &vvars, timeout)?;
                    last_verify_ms = Some(d.as_secs_f64() * 1000.0);
                    d
                };
                verify_ns += tv.as_nanos();
                let preds = self.read_i32_slot(&ver_out_slot, k_cur + 1)?;
                let mut acc = 0usize;
                while acc < k_cur && preds[acc] == draft_ids[acc] {
                    acc += 1;
                }
                (acc, preds[acc])
            } else {
                let eff_t = if greedy { 1e-5f32 } else { cfg.temperature.max(1e-5) };
                self.write_f32_slot("io_sample_params", &[1.0 / eff_t, eff_k as f32, cfg.top_p])?;
                let kb = self.k_bundles.get_mut(&k_cur).unwrap();
                let runner = if use_sparse_runner {
                    kb.verify_sparse_runner.as_mut().unwrap()
                } else {
                    &mut kb.verify_runner
                };
                let do_prof = cfg.profile_verify && !profiled_once && (rounds >= 3 || generated.len() + k_cur + 1 >= max_tokens);
                let tv = if do_prof {
                    profiled_once = true;
                    runner.execute_profiled(&mut self.rt, &vvars, timeout, last_verify_ms)?
                } else {
                    let d = runner.execute(&mut self.rt, &vvars, timeout)?;
                    last_verify_ms = Some(d.as_secs_f64() * 1000.0);
                    d
                };
                verify_ns += tv.as_nanos();

                let raw_qp = self.read_f32_slot(&ver_out_slot, (k_cur + 1) * 2 * compact_m)?;
                let (mut t_ids, mut t_probs, nan_slot_mask) =
                    unpack_rdna3_qpacked(&raw_qp, k_cur + 1, compact_m);
                if nan_slot_mask != 0 {
                    eprintln!(
                        "[qwen4-rs ERR] NaN verify logits at pos={} round={} k={} sparse={} mask={:#x} anchor={} moe_swaps={}",
                        pos, rounds, k_cur, use_sparse_runner, nan_slot_mask, anchor, moe_swaps
                    );
                    if (nan_slot_mask & 1) != 0 {
                        let _ = self.join_multi_bank_moe();
                        self.cached_ids.clear();
                        return Err(format!(
                            "NaN verify logits at pos={} round={} k={} mask={:#x}",
                            pos, rounds, k_cur, nan_slot_mask
                        ));
                    }
                }
                if cfg.min_p > 0.0 {
                    apply_min_p_sparse(&mut t_ids, &mut t_probs, cfg.min_p);
                }
                let clean_k = if nan_slot_mask != 0 {
                    (nan_slot_mask.trailing_zeros() as usize).saturating_sub(1).min(k_cur)
                } else {
                    k_cur
                };
                if is_pld_round {
                    verify_pld_point_mass_sparse(
                        &draft_ids[..clean_k],
                        &t_ids[..=clean_k],
                        &t_probs[..=clean_k],
                        || rng.next_u24_f64(),
                    )
                } else {
                    let u_acc: Vec<f64> = (0..clean_k).map(|_| rng.next_u24_f64()).collect();
                    let u_fin = rng.next_u24_f64();
                    verify_stochastic_sparse(
                        &draft_ids[..clean_k],
                        &cand_ids[..clean_k],
                        &q_rows[..clean_k],
                        &t_ids[..=clean_k],
                        &t_probs[..=clean_k],
                        &u_acc,
                        u_fin,
                        cfg.block_verification,
                    )
                }
            };

            // 2c. Trim emitted chunk against stop_ids / max_tokens
            if n_acc < accept_hist.len() {
                accept_hist[n_acc] += 1;
            }
            let mut emitted_i32 = Vec::with_capacity(n_acc + 1);
            emitted_i32.extend_from_slice(&draft_ids[..n_acc]);
            emitted_i32.push(bonus);

            let mut kept_u32 = Vec::with_capacity(emitted_i32.len());
            for &t in &emitted_i32 {
                let tid = (t.max(0) as u32) % (self.tokenizer.vocab_size as u32);
                generated.push(tid);
                kept_u32.push(tid);
                seq.push(tid as i32);
                if is_stop(tid) {
                    hit_stop = true;
                    break;
                }
                if generated.len() >= max_tokens {
                    break;
                }
            }
            let n_commit = kept_u32.len();
            let next_pos = prev_pos + n_commit as i64;
            let next_anchor = *kept_u32.last().unwrap() as i32;

            // 2d. IMMEDIATELY chain `rewind` + `commit_decode` ASYNC on AMD:0 COMPUTE:0 (~10 us -> 0 GPU bubble!)
            let launched_rewind = if n_commit < k_cur + 1 {
                if let Some(rew) = self
                    .k_bundles
                    .get_mut(&k_cur)
                    .and_then(|kb| kb.rewind_runners.get_mut(&n_commit))
                {
                    let empty_vars = HashMap::new();
                    if cfg.profile_draft && !profiled_rewind_once && rounds >= 3 {
                        profiled_rewind_once = true;
                        let tr = rew.execute_profiled(&mut self.rt, &empty_vars, timeout, None)?;
                        rewind_ns += tr.as_nanos();
                        false
                    } else {
                        let tr = rew.execute_async(&mut self.rt, &empty_vars)?;
                        rewind_ns += tr.as_nanos();
                        true
                    }
                } else {
                    false
                }
            } else {
                false
            };

            self.write_i32_slot("io_df_commit_sp", &[prev_pos as i32])?;
            self.write_i32_slot("io_df_commit_nc", &[n_commit as i32])?;
            let launched_commit = if let Some(cd) = self
                .k_bundles
                .get_mut(&k_cur)
                .and_then(|kb| kb.commit_decode_runner.as_mut())
            {
                let nc_var = cd
                    .ncommit_var_name()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("dflash_ncommit_{}", k_cur + 1));
                let mut cvars = HashMap::new();
                cvars.insert("dflash_pos".to_string(), prev_pos);
                cvars.insert(nc_var, n_commit as i64);
                if cfg.profile_draft && !profiled_commit_once && rounds >= 3 {
                    profiled_commit_once = true;
                    let tc = cd.execute_profiled(&mut self.rt, &cvars, timeout, None)?;
                    draft_ns += tc.as_nanos();
                    false
                } else {
                    let tc = cd.execute_async(&mut self.rt, &cvars)?;
                    draft_ns += tc.as_nanos();
                    true
                }
            } else {
                false
            };

            // 2e. Stream tokens to caller immediately while GPU is already running rewind + commit_decode!
            let keep_going = on_chunk(&kept_u32, &self.tokenizer);
            let will_continue = keep_going
                && !hit_stop
                && generated.len() < max_tokens
                && ((next_pos as usize) + k_lo < self.em.max_context);

            committed_len = next_pos as usize;
            pos = next_pos;
            anchor = next_anchor;

            if is_pld_round {
                pld_rounds += 1;
                pld_acc += n_acc;
                pld_cooldown = if n_acc < 2 { 2 } else { 0 };
            } else if pld_cooldown > 0 {
                pld_cooldown -= 1;
            }

            if will_continue {
                // 2f. Check zero-ms lossless PLD short-circuit (Tree PLD or Match-Length-Adaptive Linear PLD)!
                let pld_hit_next = if cfg.pld_enabled && pld_cooldown == 0 {
                    pick_pld(&mut self.pld_index, &seq, pos as usize)
                } else {
                    None
                };
                if let Some(choice) = pld_hit_next {
                    match choice {
                        PldChoice::Tree(pt) => {
                            let _ = self.prefetch_ple_tree_rows(&seq[..pos as usize], &pt.node_tok, &pt.topology.hl_parents);
                            draft_tree_t_in_flight = Some(pt.t_tree);
                            pld_tree_in_flight = Some(pt);
                            pld_in_flight = None;
                            draft_used_greedy = false;
                            pending_commit_wait = if launched_commit { Some((false, k_cur)) } else { None };
                        }
                        PldChoice::Linear(cont) => {
                            let h_lo = (pos as usize).saturating_sub(8);
                            let mut pf_seq = Vec::with_capacity((seq.len() - h_lo) + cont.len());
                            pf_seq.extend_from_slice(&seq[h_lo..]);
                            pf_seq.extend_from_slice(&cont);
                            let _ = self.prefetch_ple_rows(&pf_seq, (pos as usize) - h_lo, cont.len() + 1);
                            draft_k_in_flight = cont.len();
                            pld_in_flight = Some(cont);
                            pld_tree_in_flight = None;
                            draft_tree_t_in_flight = None;
                            draft_used_greedy = false;
                            pending_commit_wait = if launched_commit { Some((false, k_cur)) } else { None };
                        }
                    }
                } else {
                    self.write_i32_slot("io_df_anchor", &[anchor])?;
                    let mut next_dvars = HashMap::new();
                    next_dvars.insert("dflash_pos".to_string(), pos);
                    let next_mode = if tree_mode_active {
                    choose_next_tree_draft_mode(&active_tree_modes, cfg.dynamic_k_streak, n_acc, tree_conf_gating, k_lo, |t| {
                        can_use_tree_at(t, pos as usize)
                    })
                } else {
                    DecodeMode::Linear(choose_next_draft_k(
                        &k_choices,
                        cfg.dynamic_k_streak,
                        n_acc,
                        max_k_for_pos(pos as usize),
                    ))
                };
                match next_mode {
                    DecodeMode::Tree(next_t) => {
                        let eff_t = if greedy { 1e-5f32 } else { cfg.temperature.max(1e-5) };
                        let u_tree: Vec<f32> = (0..(next_t - 1)).map(|_| rng.next_u24_f64() as f32).collect();
                        let next_u_slot = self.tree_bundles[&next_t].u_slot.clone();
                        self.write_f32_slot("io_df_temp", &[eff_t])?;
                        self.write_f32_slot(&next_u_slot, &u_tree)?;
                        let td = self
                            .tree_bundles
                            .get_mut(&next_t)
                            .unwrap()
                            .draft_tree_runner
                            .execute_async(&mut self.rt, &next_dvars)?;
                        draft_ns += td.as_nanos();
                        draft_tree_t_in_flight = Some(next_t);
                        draft_used_greedy = false;
                    }
                    DecodeMode::Linear(next_k) => {
                        draft_k_in_flight = next_k;
                        let (ref next_u_slot, _, _, next_has_dg) = draft_io_by_k[&draft_k_in_flight];
                        let do_prof_draft = cfg.profile_draft && !profiled_draft_once && rounds >= 3;
                        if do_prof_draft {
                            // Drain any in-flight rewind/commit_decode so draft_runner timestamps are 100% isolated!
                            if launched_rewind {
                                if let Some(rew) = self
                                    .k_bundles
                                    .get_mut(&k_cur)
                                    .and_then(|kb| kb.rewind_runners.get_mut(&n_commit))
                                {
                                    rew.wait_complete(&mut self.rt, timeout)?;
                                }
                            }
                            if launched_commit {
                                if let Some(cd) = self
                                    .k_bundles
                                    .get_mut(&k_cur)
                                    .and_then(|kb| kb.commit_decode_runner.as_mut())
                                {
                                    cd.wait_complete(&mut self.rt, timeout)?;
                                }
                            }
                            profiled_draft_once = true;
                        }
                        if greedy && next_has_dg {
                            let dgr = self
                                .k_bundles
                                .get_mut(&draft_k_in_flight)
                                .unwrap()
                                .draft_greedy_runner
                                .as_mut()
                                .unwrap();
                            let td = if do_prof_draft {
                                dgr.execute_profiled(&mut self.rt, &next_dvars, timeout, None)?
                            } else {
                                dgr.execute_async(&mut self.rt, &next_dvars)?
                            };
                            draft_ns += td.as_nanos();
                            draft_used_greedy = true;
                        } else {
                            let eff_t = if greedy { 1e-5f32 } else { cfg.temperature.max(1e-5) };
                            let u_draft: Vec<f32> = (0..draft_k_in_flight).map(|_| rng.next_u24_f64() as f32).collect();
                            self.write_f32_slot("io_df_temp", &[eff_t])?;
                            self.write_f32_slot(next_u_slot, &u_draft)?;
                            let dr = &mut self.k_bundles.get_mut(&draft_k_in_flight).unwrap().draft_runner;
                            let td = if do_prof_draft {
                                dr.execute_profiled(&mut self.rt, &next_dvars, timeout, None)?
                            } else {
                                dr.execute_async(&mut self.rt, &next_dvars)?
                            };
                            draft_ns += td.as_nanos();
                            draft_used_greedy = false;
                        }
                        draft_tree_t_in_flight = None;
                    }
                }
                }
                draft_in_flight = true;

                // 2g. NOW execute ALL CPU + SDMA6 work 100% IN PARALLEL with GPU `rewind -> commit_decode -> draft` (~5ms)!
                //     - Async QD=24 NVMe PLE prefetch for next `anchor`
                //     - Drain `moe_prefill_log_*` + submit `AMD:0 SDMA:0` eviction
                //     - Complete `SDMA6` wait + ReBAR promote + WB-cached staging->RAM + atomic XOR slot_map flip!
                let next_is_pld = pld_tree_in_flight.is_some() || pld_in_flight.is_some();
                if !next_is_pld {
                    let _ = self.prefetch_ple_rows(&seq, pos as usize, 1);
                }
                let skip_pld_swaps = next_is_pld
                    && cfg.adaptive_moe_swaps
                    && self.multi_moe.as_ref().and_then(|c| c.ema_decode_hr).unwrap_or(0.0) >= 0.55;
                let step_swaps = if skip_pld_swaps { 0 } else { cfg.max_moe_swaps_per_step };
                if pending_warmup_budget > 0 && !next_is_pld && step_swaps > 0 {
                    let (sw_prev, mns_drain) = self.submit_multi_bank_moe_background(k_cur + 1, false, 0, false)?;
                    let (sw_prev2, n_sub, mns_w) =
                        self.submit_global_warmup_batch_background(pending_warmup_budget.min(6))?;
                    moe_swaps += sw_prev + sw_prev2;
                    moe_ns += mns_drain + mns_w;
                    pending_warmup_budget = if n_sub == 0 { 0 } else { pending_warmup_budget.saturating_sub(n_sub) };
                } else {
                    let (sw_prev, mns_sub) = self.submit_multi_bank_moe_background(k_cur + 1, false, step_swaps, cfg.adaptive_moe_swaps)?;
                    moe_swaps += sw_prev;
                    moe_ns += mns_sub;
                }
            } else {
                // Final round: wait synchronously for rewind + commit_decode so KV/GDN/PLE/DFlash are 100% committed!
                if launched_rewind {
                    if let Some(rew) = self
                        .k_bundles
                        .get_mut(&k_cur)
                        .and_then(|kb| kb.rewind_runners.get_mut(&n_commit))
                    {
                        let t_rw = Instant::now();
                        rew.wait_complete(&mut self.rt, timeout)?;
                        rewind_ns += t_rw.elapsed().as_nanos();
                    }
                }
                if launched_commit {
                    if let Some(cd) = self
                        .k_bundles
                        .get_mut(&k_cur)
                        .and_then(|kb| kb.commit_decode_runner.as_mut())
                    {
                        let t_cw = Instant::now();
                        cd.wait_complete(&mut self.rt, timeout)?;
                        draft_ns += t_cw.elapsed().as_nanos();
                    }
                }
                let (sw_prev, mns_j, _) = self.join_multi_bank_moe()?;
                moe_swaps += sw_prev;
                moe_ns += mns_j;
                let mns_a = self.submit_multi_bank_moe_async(k_cur + 1, false, cfg.max_moe_swaps_per_step, cfg.adaptive_moe_swaps)?;
                let (sw_end, mns_b) = self.finish_multi_bank_moe()?;
                moe_swaps += sw_end;
                moe_ns += mns_a + mns_b;
                break;
            }
        }
        // Guarantee no background MoE swap can ever outlive a turn!
        let (sw_rem, mns_rem, _) = self.join_multi_bank_moe()?;
        moe_swaps += sw_rem;
        moe_ns += mns_rem;

        // Save exact committed prefix for seamless multi-turn reuse on the next request!
        self.cached_ids = seq[..committed_len].iter().map(|&x| x as u32).collect();

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let text = self.tokenizer.decode(&generated);
        let decode_toks = generated.len().saturating_sub(1);
        let tok_per_s = if decode_ms > 0.0 {
            (decode_toks as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let accept_per_round = if rounds > 0 {
            decode_toks as f64 / rounds as f64
        } else {
            0.0
        };

        Ok(GenerateStats {
            prompt_tokens: prompt_len,
            cached_prefix_tokens: eff_start_pos,
            prefill_tokens: new_prefill_tokens,
            generated_tokens: generated.len(),
            rounds,
            load_ms: self.load_ms,
            prefill_ms,
            decode_ms,
            draft_ms: draft_ns as f64 / 1e6,
            verify_ms: verify_ns as f64 / 1e6,
            rewind_ms: rewind_ns as f64 / 1e6,
            ple_prefill_us: ple_prefill_ns as f64 / 1e3,
            ple_us: ple_ns as f64 / 1e3,
            ple_hit_rate: self.ple_cache.as_ref().map(|p| {
                let dh = p.hits.saturating_sub(ple_h0);
                let dm = p.misses.saturating_sub(ple_m0);
                if dh + dm == 0 { 0.0 } else { dh as f64 / (dh + dm) as f64 }
            }).unwrap_or(0.0),
            moe_us: moe_ns as f64 / 1e3,
            moe_swaps,
            moe_hit_rate: self.multi_moe.as_ref().map(|m| m.decode_hit_rate()).unwrap_or(0.0),
            tok_per_s,
            accept_per_round,
            accept_hist,
            k_hist,
            pld_rounds,
            pld_acc,
            hit_stop,
            text,
            token_ids: generated,
        })
    }

    /// Full 40-Layer Qwen4-35B-A3B MTP generation + Live Multi-Bank MoE ReBAR Swaps!
    fn generate_40l_mtp(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        stream_stdout: bool,
        cfg: &GenerateConfig,
    ) -> Result<GenerateStats, String> {
        let timeout = Duration::from_secs(30);
        let k_draft = self.em.n_draft.max(1);
        let mut rng = SamplerRng::new(cfg.seed);
        let mut ple_scratch = Vec::new();
        let (ple_h0, ple_m0) = self.ple_cache.as_ref().map(|p| (p.hits, p.misses)).unwrap_or((0, 0));
        let mut ple_ns = 0u128;
        let mut moe_ns = 0u128;
        let mut moe_swaps = 0usize;

        if let Some(ref mut ctrl) = self.multi_moe {
            ctrl.reset_telemetry();
        }

        for (sname, buf) in self.shared_slots.iter_mut() {
            if buf.cpu_ptr.is_none() {
                continue;
            }
            if sname.starts_with("io_pending_h")
                || sname == "io_hidden"
                || sname.starts_with("gdn_state_")
                || sname.starts_with("ple_conv_state_")
            {
                buf.slice_mut()?.fill(0);
            } else if sname.starts_with("moe_prefill_log") || sname.starts_with("moe_route_log") {
                buf.slice_mut()?.fill(0xFF);
            }
        }

        let mut seq: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
        let prompt_len = seq.len();

        let t_pre = Instant::now();
        let mut p_pos = 0usize;
        while p_pos < prompt_len {
            let n_toks = (prompt_len - p_pos).min(64);
            let is_last = p_pos + n_toks >= prompt_len;
            ple_ns += self.stage_ple_rows(&seq, p_pos, n_toks, "prefill", &mut ple_scratch)?;
            self.write_i32_slot_padded("io_tokens", &seq[p_pos..p_pos + n_toks])?;
            let mut vars = HashMap::new();
            vars.insert("start_pos".to_string(), p_pos as i64);
            vars.insert("toks".to_string(), n_toks as i64);
            if let Some(ref mut pr) = self.prefill_runner {
                let _ = pr.execute(&mut self.rt, &vars, timeout)?;
            }
            self.copy_slot("io_pending_h_out", "io_pending_h_in", 32768, false)?;
            let pre_budget = if is_last && cfg.max_moe_swaps_per_step > 0 { 16 } else { 0 };
            let (sw, mns) = self.step_multi_bank_moe(n_toks, true, pre_budget)?;
            moe_swaps += sw;
            moe_ns += mns;
            p_pos += n_toks;
        }
        self.copy_slot("io_pending_h_out", "io_hidden", 32768, true)?;

        let mut anchor: i32 = if let Some(lbuf) = self.shared_slots.get("io_prefill_logits") {
            let greedy_cfg = GenerateConfig { temperature: 0.0, ..cfg.clone() };
            sample_first_token_from_logits(lbuf.slice()?, self.em.vocab_size, &greedy_cfg, &mut rng)
        } else {
            *seq.last().unwrap()
        };
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let anchor_u32 = (anchor.max(0) as u32) % (self.tokenizer.vocab_size as u32);
        seq.push(anchor_u32 as i32);
        generated.push(anchor_u32);
        if stream_stdout {
            print!("{}", self.tokenizer.decode(&[anchor_u32]));
            let _ = io::stdout().flush();
        }
        let mut accept_hist = vec![0usize; k_draft + 1];
        if anchor_u32 == self.tokenizer.eos_id || generated.len() >= max_tokens {
            if stream_stdout {
                println!();
            }
            let text = self.tokenizer.decode(&generated);
            return Ok(GenerateStats {
                prompt_tokens: prompt_len,
                cached_prefix_tokens: 0,
                prefill_tokens: prompt_len,
                generated_tokens: generated.len(),
                rounds: 0,
                load_ms: self.load_ms,
                prefill_ms,
                decode_ms: 0.0,
                draft_ms: 0.0,
                verify_ms: 0.0,
                rewind_ms: 0.0,
                ple_prefill_us: 0.0,
            ple_us: ple_ns as f64 / 1e3,
                ple_hit_rate: self.ple_cache.as_ref().map(|p| {
                    let dh = p.hits.saturating_sub(ple_h0);
                    let dm = p.misses.saturating_sub(ple_m0);
                    if dh + dm == 0 { 0.0 } else { dh as f64 / (dh + dm) as f64 }
                }).unwrap_or(0.0),
                moe_us: moe_ns as f64 / 1e3,
                moe_swaps,
                moe_hit_rate: self.multi_moe.as_ref().map(|m| m.decode_hit_rate()).unwrap_or(0.0),
                tok_per_s: 0.0,
                accept_per_round: 0.0,
                accept_hist,
                k_hist: BTreeMap::new(),
            pld_rounds: 0,
            pld_acc: 0,
                hit_stop: anchor_u32 == self.tokenizer.eos_id,
                text,
                token_ids: generated,
            });
        }

        let t_dec = Instant::now();
        let mut pos: i64 = prompt_len as i64;
        let mut mtp_step0_tokens: Vec<i32> = vec![anchor_u32 as i32];
        let mut mtp_step0_pos: i64 = pos;
        let mut rounds = 0usize;
        let mut draft_ns = 0u128;
        let mut verify_ns = 0u128;
        let mut rewind_ns = 0u128;

        while generated.len() < max_tokens {
            rounds += 1;
            let prev_pos = pos;
            let step_len = mtp_step0_tokens.len();

            let eff_sl = if self.draft_runners.contains_key(&step_len) { step_len } else { 1 };
            let in_slot = format!("io_draft_in_tokens_{}", eff_sl);
            if self.shared_slots.contains_key(&in_slot) {
                self.write_i32_slot(&in_slot, &mtp_step0_tokens[..eff_sl.min(mtp_step0_tokens.len())])?;
            } else if self.shared_slots.contains_key("io_draft_in_tokens") {
                self.write_i32_slot("io_draft_in_tokens", &mtp_step0_tokens[..1])?;
            } else {
                self.write_i32_slot("io_tokens", &mtp_step0_tokens[..1])?;
            }
            let mut dvars = HashMap::new();
            dvars.insert("start_pos".to_string(), mtp_step0_pos);
            dvars.insert("pos".to_string(), pos);
            for j in 1..k_draft {
                dvars.insert(format!("draft_pos_{}", j), pos + j as i64);
            }
            let td = self
                .draft_runners
                .get_mut(&eff_sl)
                .unwrap()
                .execute(&mut self.rt, &dvars, timeout)?;
            draft_ns += td.as_nanos();

            let drafted = self.read_i32_slot("io_draft_tokens", k_draft)?;

            let mut verify_in = Vec::with_capacity(k_draft + 1);
            verify_in.push(anchor);
            verify_in.extend_from_slice(&drafted);

            let mut verify_seq = Vec::with_capacity(seq.len() + k_draft);
            verify_seq.extend_from_slice(&seq);
            verify_seq.extend_from_slice(&drafted);
            ple_ns += self.stage_ple_rows(&verify_seq, pos as usize, k_draft + 1, "verify", &mut ple_scratch)?;

            if self.shared_slots.contains_key("io_verify_in_tokens") {
                self.write_i32_slot("io_verify_in_tokens", &verify_in)?;
            } else {
                self.write_i32_slot("io_tokens", &verify_in)?;
            }
            let mut vvars = HashMap::new();
            vvars.insert("start_pos".to_string(), pos);
            vvars.insert("pos".to_string(), pos);
            let tv = self.verify_runner.as_mut().ok_or("missing verify_runner")?.execute(&mut self.rt, &vvars, timeout)?;
            verify_ns += tv.as_nanos();

            let target_preds = self.read_i32_slot("io_verify_tokens", k_draft + 1)?;

            // Live Multi-Bank MoE ReBAR + SDMA6 swaps!
            let (sw, mns) = self.step_multi_bank_moe(k_draft + 1, false, cfg.max_moe_swaps_per_step)?;
            moe_swaps += sw;
            moe_ns += mns;

            let mut n_acc = 0usize;
            while n_acc < k_draft && target_preds[n_acc] == drafted[n_acc] {
                n_acc += 1;
            }
            let bonus = target_preds[n_acc];
            if n_acc < accept_hist.len() {
                accept_hist[n_acc] += 1;
            }

            if n_acc < k_draft {
                let n_keep = n_acc + 1;
                if let Some(rew) = self.rewind_runners.get_mut(&n_keep) {
                    let empty_vars = HashMap::new();
                    let tr = rew.execute_async(&mut self.rt, &empty_vars)?;
                    rewind_ns += tr.as_nanos();
                }
            }

            let mut emitted_i32 = Vec::with_capacity(n_acc + 1);
            emitted_i32.extend_from_slice(&drafted[..n_acc]);
            emitted_i32.push(bonus);

            let mut kept_u32 = Vec::with_capacity(emitted_i32.len());
            let mut hit_eos = false;
            for &t in &emitted_i32 {
                let tid = (t.max(0) as u32) % (self.tokenizer.vocab_size as u32);
                generated.push(tid);
                kept_u32.push(tid);
                seq.push(tid as i32);
                if tid == self.tokenizer.eos_id || generated.len() >= max_tokens {
                    hit_eos = tid == self.tokenizer.eos_id;
                    break;
                }
            }
            if stream_stdout {
                print!("{}", self.tokenizer.decode(&kept_u32));
                let _ = io::stdout().flush();
            }

            pos += kept_u32.len() as i64;
            anchor = *kept_u32.last().unwrap() as i32;
            mtp_step0_tokens = emitted_i32;
            mtp_step0_pos = prev_pos + 1;

            if hit_eos {
                break;
            }
        }
        if stream_stdout {
            println!();
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let text = self.tokenizer.decode(&generated);
        let decode_toks = generated.len().saturating_sub(1);
        let tok_per_s = if decode_ms > 0.0 {
            (decode_toks as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let accept_per_round = if rounds > 0 {
            decode_toks as f64 / rounds as f64
        } else {
            0.0
        };

        Ok(GenerateStats {
            prompt_tokens: prompt_len,
            cached_prefix_tokens: 0,
            prefill_tokens: prompt_len,
            generated_tokens: generated.len(),
            rounds,
            load_ms: self.load_ms,
            prefill_ms,
            decode_ms,
            draft_ms: draft_ns as f64 / 1e6,
            verify_ms: verify_ns as f64 / 1e6,
            rewind_ms: rewind_ns as f64 / 1e6,
            ple_prefill_us: 0.0,
            ple_us: ple_ns as f64 / 1e3,
            ple_hit_rate: self.ple_cache.as_ref().map(|p| {
                let dh = p.hits.saturating_sub(ple_h0);
                let dm = p.misses.saturating_sub(ple_m0);
                if dh + dm == 0 { 0.0 } else { dh as f64 / (dh + dm) as f64 }
            }).unwrap_or(0.0),
            moe_us: moe_ns as f64 / 1e3,
            moe_swaps,
            moe_hit_rate: self.multi_moe.as_ref().map(|m| m.decode_hit_rate()).unwrap_or(0.0),
            tok_per_s,
            accept_per_round,
            accept_hist,
            k_hist: BTreeMap::new(),
            pld_rounds: 0,
            pld_acc: 0,
            hit_stop: generated.last().copied() == Some(self.tokenizer.eos_id),
            text,
            token_ids: generated,
        })
    }

    /// Legacy synthetic 2-layer 1-tok prefill + speculative decode + single-bank route_log path.
    fn generate_legacy(&mut self, prompt_ids: &[u32], max_tokens: usize, stream_stdout: bool) -> Result<GenerateStats, String> {
        let timeout = Duration::from_secs(10);
        let k_draft = self.em.n_draft.max(1);
        let (ple_h0, ple_m0) = self.ple_cache.as_ref().map(|p| (p.hits, p.misses)).unwrap_or((0, 0));
        let mut ple_scratch = Vec::new();
        let mut ple_ns = 0u128;

        let t_pre = Instant::now();
        if self.prefill_runner.is_some() {
            for (pi, &tok) in prompt_ids.iter().enumerate() {
                ple_ns += self.fetch_ple_for_token(tok as i32, &mut ple_scratch)?;
                self.write_i32_slot("io_tokens", &[tok as i32])?;
                let mut vars = HashMap::new();
                vars.insert("pos".to_string(), pi as i64);
                if let Some(ref mut pr) = self.prefill_runner {
                    let _ = pr.execute(&mut self.rt, &vars, timeout)?;
                }
            }
        }
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let mut pos: i64 = prompt_ids.len() as i64;
        let mut cur_tok: i32 = *prompt_ids.last().unwrap() as i32;
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut rounds = 0usize;
        let mut draft_ns = 0u128;
        let mut verify_ns = 0u128;
        let mut moe_ns = 0u128;
        let mut moe_swaps = 0usize;

        while generated.len() < max_tokens {
            rounds += 1;
            ple_ns += self.fetch_ple_for_token(cur_tok, &mut ple_scratch)?;

            self.write_i32_slot("io_tokens", &[cur_tok])?;
            let mut vars = HashMap::new();
            vars.insert("pos".to_string(), pos);
            let td = self
                .draft_runners
                .get_mut(&1)
                .unwrap()
                .execute(&mut self.rt, &vars, timeout)?;
            draft_ns += td.as_nanos();

            let drafted: Vec<i32> = if self.shared_slots.contains_key("io_draft_tokens") {
                self.read_i32_slot("io_draft_tokens", k_draft)?
            } else {
                vec![cur_tok; k_draft]
            };

            let mut verify_in = Vec::with_capacity(k_draft + 1);
            verify_in.push(cur_tok);
            verify_in.extend_from_slice(&drafted);
            self.write_i32_slot("io_tokens", &verify_in)?;
            let tv = self.verify_runner.as_mut().ok_or("missing verify_runner")?.execute(&mut self.rt, &vars, timeout)?;
            verify_ns += tv.as_nanos();

            let verified: Vec<i32> = if self.shared_slots.contains_key("io_verify_tokens") {
                self.read_i32_slot("io_verify_tokens", k_draft + 1)?
            } else {
                verify_in.clone()
            };

            let mut accepted_ids = Vec::with_capacity(k_draft + 1);
            let mut hit_eos = false;
            for i in 0..=k_draft {
                let tok_id = verified[i].max(0) as u32 % (self.tokenizer.vocab_size as u32);
                generated.push(tok_id);
                accepted_ids.push(tok_id);
                cur_tok = tok_id as i32;
                if tok_id == self.tokenizer.eos_id || generated.len() >= max_tokens {
                    hit_eos = tok_id == self.tokenizer.eos_id;
                    break;
                }
                if i < k_draft && verified[i] != drafted[i] {
                    break;
                }
            }
            if stream_stdout {
                let piece = self.tokenizer.decode(&accepted_ids);
                print!("{}", piece);
                let _ = io::stdout().flush();
            }
            pos += accepted_ids.len() as i64;

            if self.moe_cache.is_some() && self.shared_slots.contains_key("moe_route_log") {
                let tm0 = Instant::now();
                let swaps = {
                    let rl_buf = &self.shared_slots["moe_route_log"];
                    let raw = rl_buf.slice()?;
                    let mc = self.moe_cache.as_mut().unwrap();
                    let n_i32 = (raw.len() / 4).min(mc.cfg.num_layers * mc.cfg.k_active);
                    let mut rl = Vec::with_capacity(n_i32);
                    for i in 0..n_i32 {
                        rl.push(i32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()));
                    }
                    let (_tel, swaps) = mc.scan_route_log(&rl, false, false);
                    swaps
                };
                for sw in swaps {
                    self.execute_live_moe_swap(sw)?;
                    moe_swaps += 1;
                }
                moe_ns += tm0.elapsed().as_nanos();
            }

            if hit_eos {
                break;
            }
        }
        if stream_stdout {
            println!();
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let text = self.tokenizer.decode(&generated);
        let tok_per_s = if decode_ms > 0.0 {
            (generated.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let accept_per_round = if rounds > 0 {
            generated.len() as f64 / rounds as f64
        } else {
            0.0
        };

        Ok(GenerateStats {
            prompt_tokens: prompt_ids.len(),
            cached_prefix_tokens: 0,
            prefill_tokens: prompt_ids.len(),
            generated_tokens: generated.len(),
            rounds,
            load_ms: self.load_ms,
            prefill_ms,
            decode_ms,
            draft_ms: draft_ns as f64 / 1e6,
            verify_ms: verify_ns as f64 / 1e6,
            rewind_ms: 0.0,
            ple_prefill_us: 0.0,
            ple_us: ple_ns as f64 / 1e3,
            ple_hit_rate: self.ple_cache.as_ref().map(|p| {
                let dh = p.hits.saturating_sub(ple_h0);
                let dm = p.misses.saturating_sub(ple_m0);
                if dh + dm == 0 { 0.0 } else { dh as f64 / (dh + dm) as f64 }
            }).unwrap_or(0.0),
            moe_us: moe_ns as f64 / 1e3,
            moe_swaps,
            moe_hit_rate: 0.0,
            tok_per_s,
            accept_per_round,
            accept_hist: vec![0; k_draft + 1],
            k_hist: BTreeMap::new(),
            pld_rounds: 0,
            pld_acc: 0,
            hit_stop: generated.last().copied() == Some(self.tokenizer.eos_id),
            text,
            token_ids: generated,
        })
    }
}

/// Pure-CPU verification of a complete exported engine bundle (`engine.json` + all sub-graphs).
pub fn inspect_engine_bundle(engine_dir: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let em = EngineManifest::load(&engine_dir.join("engine.json"))?;
    println!(
        "[inspect-engine] {} [drafter={}]: dim={} layers={} experts={}x{} n_draft={} ctx={} kv={} chunk={}/{} tail={} tree_t={}/{}/{} dyn_k={:?}@{:.2} vocab={} shared_slots={} moe_banks={} ple={} prefill={}",
        em.name,
        em.drafter,
        em.dim,
        em.n_layers,
        em.n_experts,
        em.k_active,
        em.n_draft,
        em.max_context,
        em.kv_device,
        em.chunk_size,
        em.sparse_chunk_size,
        em.tail_chunk_size,
        em.tree_verify_t4,
        em.tree_verify_t6,
        em.tree_verify_t,
        em.dynamic_k_choices,
        em.dynamic_k_thresh,
        em.vocab_size,
        em.shared_slots.len(),
        em.moe_banks.len(),
        em.ple.as_ref().map(|p| format!("{}heads×{}B", p.vocab_sizes.len(), p.row_bytes)).unwrap_or_else(|| "none".to_string()),
        em.prefill_dir.as_deref().unwrap_or("none"),
    );

    if let Ok(ctx_rep) = check_bundle_context_support(engine_dir, &em, em.max_context) {
        println!(
            "[inspect-engine] Context guard: ctx={} kernel(N={:?}, P={:?}) kv_layers={} ({}B/row, cap={:?}) freqs_pos={:?}",
            ctx_rep.effective_max_context,
            ctx_rep.min_kernel_n_phys,
            ctx_rep.min_kernel_p_pools,
            ctx_rep.n_kv_layers,
            ctx_rep.kv_row_bytes,
            ctx_rep.kv_slot_capacity_tokens,
            ctx_rep.freqs_capacity_positions,
        );
    }
    let mut graphs: Vec<(String, String)> = Vec::new();
    let mut seen_dirs: HashSet<String> = HashSet::new();
    let mut push_g = |label: String, rel: &str| {
        if seen_dirs.insert(rel.to_string()) {
            graphs.push((label, rel.to_string()));
        }
    };
    if let Some(ref pd) = em.prefill_dir {
        push_g("prefill".to_string(), pd);
    }
    if let Some(ref psd) = em.prefill_sparse_dir {
        push_g("prefill_sp".to_string(), psd);
    }
    if let Some(ref ptd) = em.prefill_tail_dir {
        push_g("prefill_tail".to_string(), ptd);
    }
    if let Some(ref ptsd) = em.prefill_tail_sparse_dir {
        push_g("prefill_tail_sp".to_string(), ptsd);
    }
    if let Some(ref pj) = em.project_last_dir {
        push_g("proj_last".to_string(), pj);
    }
    if let Some(ref cp) = em.commit_prefill_dir {
        push_g("commit_pf".to_string(), cp);
    }
    if let Some(ref cps) = em.commit_prefill_sparse_dir {
        push_g("commit_pfs".to_string(), cps);
    }
    if let Some(ref cpt) = em.commit_prefill_tail_dir {
        push_g("commit_pf_tail".to_string(), cpt);
    }
    if let Some(ref dt) = em.draft_tree_dir {
        push_g("draft_tree".to_string(), dt);
    }
    if let Some(ref vt) = em.verify_tree_dir {
        push_g("verify_tree".to_string(), vt);
    }
    if let Some(ref vts) = em.verify_tree_sparse_dir {
        push_g("verify_tree_sp".to_string(), vts);
    }
    if let Some(ref cl) = em.commit_leaf_dir {
        push_g("commit_leaf".to_string(), cl);
    }
    if let Some(ref cls) = em.commit_leaf_sparse_dir {
        push_g("commit_leaf_sp".to_string(), cls);
    }
    if let Some(ref cdt) = em.commit_decode_tree_dir {
        push_g("commit_dc_tree".to_string(), cdt);
    }
    if let Some(ref dt6) = em.draft_tree_t6_dir {
        push_g("draft_tree_t6".to_string(), dt6);
    }
    if let Some(ref vt6) = em.verify_tree_t6_dir {
        push_g("verify_tree_t6".to_string(), vt6);
    }
    if let Some(ref vts6) = em.verify_tree_sparse_t6_dir {
        push_g("verify_tree_sp6".to_string(), vts6);
    }
    if let Some(ref cl6) = em.commit_leaf_t6_dir {
        push_g("commit_leaf_t6".to_string(), cl6);
    }
    if let Some(ref cls6) = em.commit_leaf_sparse_t6_dir {
        push_g("commit_leaf_sp6".to_string(), cls6);
    }
    if let Some(ref cdt6) = em.commit_decode_tree_t6_dir {
        push_g("commit_dc_tree6".to_string(), cdt6);
    }
    if let Some(ref dt4) = em.draft_tree_t4_dir {
        push_g("draft_tree_t4".to_string(), dt4);
    }
    if let Some(ref vt4) = em.verify_tree_t4_dir {
        push_g("verify_tree_t4".to_string(), vt4);
    }
    if let Some(ref vts4) = em.verify_tree_sparse_t4_dir {
        push_g("verify_tree_sp4".to_string(), vts4);
    }
    if let Some(ref cl4) = em.commit_leaf_t4_dir {
        push_g("commit_leaf_t4".to_string(), cl4);
    }
    if let Some(ref cls4) = em.commit_leaf_sparse_t4_dir {
        push_g("commit_leaf_sp4".to_string(), cls4);
    }
    if let Some(ref cdt4) = em.commit_decode_tree_t4_dir {
        push_g("commit_dc_tree4".to_string(), cdt4);
    }
    if em.drafter == "dflash2" && !em.k_bundles.is_empty() {
        let mut ks: Vec<usize> = em.k_bundles.keys().copied().collect();
        ks.sort_unstable();
        for kv in ks {
            let kb = &em.k_bundles[&kv];
            let pfx = format!("k{}", kv);
            push_g(format!("{}_draft", pfx), &kb.draft_dir);
            if let Some(ref dg) = kb.draft_greedy_dir {
                push_g(format!("{}_drf_g", pfx), dg);
            }
            push_g(format!("{}_ver", pfx), &kb.verify_dir);
            if let Some(ref vsp) = kb.verify_sparse_dir {
                push_g(format!("{}_ver_sp", pfx), vsp);
            }
            if let Some(ref vg) = kb.verify_greedy_dir {
                push_g(format!("{}_ver_g", pfx), vg);
            }
            if let Some(ref vgsp) = kb.verify_greedy_sparse_dir {
                push_g(format!("{}_vg_sp", pfx), vgsp);
            }
            if let Some(ref cd) = kb.commit_decode_dir {
                push_g(format!("{}_com_dc", pfx), cd);
            }
            let mut rkeys: Vec<usize> = kb.rewind_dirs.keys().copied().collect();
            rkeys.sort_unstable();
            for nk in rkeys {
                push_g(format!("{}_rew_{}", pfx, nk), &kb.rewind_dirs[&nk]);
            }
        }
    } else {
        if let Some(ref cd) = em.commit_decode_dir {
            push_g("commit_dc".to_string(), cd);
        }
        let mut dkeys: Vec<usize> = em.draft_dirs.keys().copied().collect();
        dkeys.sort_unstable();
        for sl in dkeys {
            push_g(format!("draft_{}", sl), &em.draft_dirs[&sl]);
        }
        if let Some(ref dg) = em.draft_greedy_dir {
            push_g("draft_grd".to_string(), dg);
        }
        push_g("verify".to_string(), &em.verify_dir);
        if let Some(ref vg) = em.verify_greedy_dir {
            push_g("ver_grd".to_string(), vg);
        }
        let mut rkeys: Vec<usize> = em.rewind_dirs.keys().copied().collect();
        rkeys.sort_unstable();
        for nk in rkeys {
            push_g(format!("rewind_{}", nk), &em.rewind_dirs[&nk]);
        }
    }

    let mut insp_scr_tot_0 = 0usize;
    let mut insp_scr_max_0 = 0usize;
    let mut insp_scr_tot_all = 0usize;
    let mut insp_scr_max_by_dev: HashMap<usize, usize> = HashMap::new();
    let mut insp_init_seen: HashSet<(usize, bool, bool, usize, u64, u64)> = HashSet::new();
    let mut insp_init_rec_0 = 0usize;
    let mut insp_init_rec_all = 0usize;

    for (label, rel) in graphs {
        let dir = engine_dir.join(&rel);
        let m = Manifest::load(&dir.join("manifest.json"))?;
        let base_off_0 = if label.contains("_rew_") || label.starts_with("rewind") || label.starts_with("commit_leaf") {
            0
        } else if label.contains("_com_dc") || label.starts_with("commit_dc") {
            4 * 1024 * 1024
        } else if label.contains("draft") || label.contains("_drf_") {
            8 * 1024 * 1024
        } else {
            0
        };
        for (di, sz) in measure_manifest_vram_scratch(&m, base_off_0) {
            let e = insp_scr_max_by_dev.entry(di).or_insert(0);
            if sz > *e {
                *e = sz;
            }
            if di == 0 && sz > insp_scr_max_0 {
                insp_scr_max_0 = sz;
            }
        }
        let copy_dsts: HashSet<usize> = m
            .ops
            .iter()
            .filter_map(|op| match op {
                ManifestOp::Copy { dst_buf, .. } => Some(*dst_buf),
                _ => None,
            })
            .collect();
        for b in &m.buffers {
            let di = match b.device.strip_suffix(":host").unwrap_or(&b.device) {
                "AMD" | "AMD:0" | "CPU" => 0,
                s if s.starts_with("AMD:") => s[4..].parse::<usize>().unwrap_or(0),
                _ => 0,
            };
            let is_host = b.host || crate::kfd::is_host_device(&b.device);
            if is_poolable_vram_scratch(b, &m.output_buf_ids) {
                insp_scr_tot_all += b.size_bytes;
                if di == 0 {
                    insp_scr_tot_0 += b.size_bytes;
                }
            } else if let Some(ref rel_f) = b.init_file {
                if !is_host && !m.output_buf_ids.contains(&b.id) && !copy_dsts.contains(&b.id) {
                    if let Ok(raw) = std::fs::read(dir.join(rel_f)) {
                        let (h1, h2) = hash_bytes_128(&raw);
                        let key = (di, is_host, b.uncached, b.size_bytes, h1, h2);
                        if !insp_init_seen.insert(key) {
                            insp_init_rec_all += b.size_bytes;
                            if di == 0 {
                                insp_init_rec_0 += b.size_bytes;
                            }
                        }
                    }
                }
            }
        }
        let comp_slots: HashSet<usize> = m.completion_signals.iter().map(|c| c.signal_slot).collect();
        let mut pm4 = crate::kfd::Pm4Builder::new();
        let mut sdma = crate::kfd::Sdma6Builder::new();
        let k_by_sha: HashMap<&str, &crate::manifest::KernelMeta> =
            m.kernels.iter().map(|k| (k.sha256.as_str(), k)).collect();
        let (opt_ops, vc_st) = crate::runner::optimize_manifest_ops(&m);
        for op in opt_ops {
            match op {
                ManifestOp::MemoryBarrier { queue, .. } => {
                    if queue.starts_with("COMPUTE") { pm4.memory_barrier(); } else { sdma.memory_barrier(); }
                }
                ManifestOp::ExecBarrier { .. } => pm4.exec_barrier(),
                ManifestOp::Wait { queue, signal_slot, value, .. } => {
                    let va = 0x2_0000_0000u64 + (*signal_slot as u64) * 16;
                    if queue.starts_with("COMPUTE") { pm4.wait_signal(va, *value); } else { sdma.wait_signal(va, *value); }
                }
                ManifestOp::Signal { queue, signal_slot, value, .. } => {
                    let va = 0x2_0000_0000u64 + (*signal_slot as u64) * 16;
                    let is_final = comp_slots.contains(signal_slot);
                    if queue.starts_with("COMPUTE") { pm4.release_mem_signal_ex(va, *value, is_final); }
                    else { sdma.signal_ex(va, *value, is_final); }
                }
                ManifestOp::Copy { dst_offset, src_offset, size_bytes, .. } => {
                    sdma.copy_linear(0x1_0000_0000 + dst_offset, 0x1_1000_0000 + src_offset, *size_bytes);
                }
                ManifestOp::Dispatch { kernel_sha, global_size, local_size, .. } => {
                    let km = k_by_sha[kernel_sha.as_str()];
                    let g = [
                        global_size[0].eval(&m.var_defaults)? as u32,
                        global_size[1].eval(&m.var_defaults)? as u32,
                        global_size[2].eval(&m.var_defaults)? as u32,
                    ];
                    pm4.dispatch_kernel(
                        0x3_0000_0000 + km.entry_point_offset,
                        km.rsrc1,
                        km.rsrc2,
                        km.rsrc3,
                        km.wave32,
                        0x4_0000_0000,
                        None,
                        None,
                        km.enable_private_segment_sgpr,
                        g,
                        *local_size,
                    );
                }
            }
        }
        let shared_refs = m.buffers.iter().filter(|b| b.runtime_slot.is_some()).count();
        let gguf_refs = m.buffers.iter().filter(|b| b.gguf_binding.is_some()).count();
        let st_refs = m.buffers.iter().filter(|b| b.safetensors_binding.is_some()).count();
        let file_refs = m.buffers.iter().filter(|b| b.file_binding.is_some()).count();
        let fp16_refs = m
            .buffers
            .iter()
            .filter(|b| b.gguf_binding.as_ref().map(|g| g.realize_fp16).unwrap_or(false))
            .count();
        let st_tag = if st_refs > 0 { format!(", {} st", st_refs) } else { String::new() };
        println!(
            "  [{:10}] {} ({} disp, {} hsaco, {} sh, {} GGUF [{} fp16]{}, {} fb): PM4={} dw (sh_sh={}, sk_acq={}, vclock=-{}w/-{}s/-{}mb)",
            label,
            m.name,
            pm4.stats.dispatches,
            m.kernels.len(),
            shared_refs,
            gguf_refs,
            fp16_refs,
            st_tag,
            file_refs,
            pm4.dwords.len(),
            pm4.stats.shadowed_sh_writes,
            pm4.stats.skipped_acquires,
            vc_st.elided_waits,
            vc_st.elided_signals,
            vc_st.elided_mbar,
        );
    }
    let rec_scr_0_mb = insp_scr_tot_0.saturating_sub(insp_scr_max_0) as f64 / (1024.0 * 1024.0);
    let rec_ini_0_mb = insp_init_rec_0 as f64 / (1024.0 * 1024.0);
    let alloc_scr_all: usize = insp_scr_max_by_dev.values().sum();
    let rec_scr_all_mb = insp_scr_tot_all.saturating_sub(alloc_scr_all) as f64 / (1024.0 * 1024.0);
    let rec_ini_all_mb = insp_init_rec_all as f64 / (1024.0 * 1024.0);
    println!(
        "  VRAM reclamation: AMD:0={:.2} MiB (reclaimed_scratch_mb={:.2} + reclaimed_init_mb={:.2}) | all_devs={:.2} MiB (scratch={:.2} + init={:.2})",
        rec_scr_0_mb + rec_ini_0_mb,
        rec_scr_0_mb,
        rec_ini_0_mb,
        rec_scr_all_mb + rec_ini_all_mb,
        rec_scr_all_mb,
        rec_ini_all_mb,
    );
    println!("  Verified engine bundle in {:.2} ms (pure CPU)", t0.elapsed().as_secs_f64() * 1000.0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::MoeBankProjSpec;

    #[test]
    fn test_verify_stochastic_sparse_block_and_leviathan() {
        // Exact match distribution -> 100% acceptance for all K=3 tokens!
        let draft = vec![10, 20, 30];
        let cands = vec![vec![10, 11], vec![20, 21], vec![30, 31]];
        let q_rows = vec![vec![0.7, 0.3], vec![0.6, 0.4], vec![0.8, 0.2]];
        let t_ids = vec![vec![10, 11], vec![20, 21], vec![30, 31], vec![40, 41]];
        let t_probs = vec![vec![0.7, 0.3], vec![0.6, 0.4], vec![0.8, 0.2], vec![0.2, 0.8]];

        let (n_acc, bonus) = verify_stochastic_sparse(
            &draft, &cands, &q_rows, &t_ids, &t_probs, &[0.5, 0.5, 0.5], 0.5, true,
        );
        assert_eq!(n_acc, 3);
        assert_eq!(bonus, 41);

        // Block verification accepts later prefix even if step 0 has ratio 0.8 and step 1 has ratio 1.25 (joint = 1.0)!
        let q_rows2 = vec![vec![0.5, 0.5], vec![0.4, 0.6], vec![0.9, 0.1]];
        let t_probs2 = vec![vec![0.4, 0.6], vec![0.5, 0.5], vec![0.0, 1.0], vec![0.5, 0.5]];
        // Step 0 ratio = 0.8, step 1 joint = min(0.8 * 1.25, 1.0) = 1.0, step 2 joint = 0.0.
        // With u_accept = [0.9, 0.5, 0.5]: Leviathan rejects step 0 (0.9 > 0.8 -> n_acc=0),
        // while Block Verification accepts step 2 (r_2 = 1.0 > 0.5 -> n_acc=2)!
        let (n_lev, _) = verify_stochastic_sparse(
            &draft, &cands, &q_rows2, &t_ids, &t_probs2, &[0.9, 0.5, 0.5], 0.5, false,
        );
        let (n_blk, b_blk) = verify_stochastic_sparse(
            &draft, &cands, &q_rows2, &t_ids, &t_probs2, &[0.9, 0.5, 0.5], 0.5, true,
        );
        assert_eq!(n_lev, 0);
        assert_eq!(n_blk, 2);
        assert_eq!(b_blk, 31); // Pure residual at slot 2 puts 100% mass on token 31!
    }

    #[test]
    fn test_unpack_rdna3_qpacked() {
        // 3 slots, compact_m = 4: [probs(4), ids(4)] per slot
        let raw = vec![
            0.6, 0.4, 0.0, 0.0, 100.0, 200.0, -1.0, -1.0,
            0.0, 0.0, 0.0, 0.0, 42.0, -1.0, -1.0, -1.0,
            0.05263157, 0.05263157, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0,
        ];
        let (ids, ps, nan_mask) = unpack_rdna3_qpacked(&raw, 3, 4);
        assert_eq!(ids[0], vec![100, 200]);
        assert_eq!(ps[0], vec![0.6, 0.4]);
        assert_eq!(ids[1], vec![42]);
        assert_eq!(ps[1], vec![1.0]);
        assert_eq!(ids[2], vec![0]);
        assert_eq!(ps[2], vec![1.0]);
        assert_eq!(nan_mask, 0b110);
    }

    #[test]
    fn test_multi_bank_moe_ctrl_xor_invariants() {
        let bank = MoeBankSpec {
            group_id: 0,
            layer_ids: vec![0, 1],
            n_vram_slots: 4,
            n_ram_slots: 4,
            n_spare_ram_slots: 0,
            vram_device: "AMD:0".to_string(),
            ram_device: "AMD:1".to_string(),
            projs: vec![MoeBankProjSpec {
                idx: 0, name: "gate".to_string(), ggml_type: 18, expert_bytes: 1024,
                vram_slot: "v0".to_string(), ram_slot: "r0".to_string(),
                exl3_k: None, hf_proj: None,
            }],
            source_format: None,
            tensor_prefix: None,
            exl3_k: None,
        };
        // 2 layers × 4 experts: experts 0,1 in VRAM, experts 2,3 in RAM
        let sm_vram = vec![vec![0, 1, -1, -1], vec![2, 3, -1, -1]];
        let sm_ram = vec![vec![-1, -1, 0, 1], vec![-1, -1, 2, 3]];
        let v_own = vec![vec![(0, 0), (0, 1), (1, 0), (1, 1)]];
        let r_own = vec![vec![(0, 2), (0, 3), (1, 2), (1, 3)]];

        let mut ctrl = MultiBankMoECtrl::new(
            vec![bank], 2, 4, 2, sm_vram, sm_ram, v_own, r_own, None, None, 4, 1024,
        );
        let planned = ctrl.ingest_and_plan(&[vec![2, 3], vec![0, 2]], false, 2);
        assert_eq!(planned.len(), 2);
        for sw in &planned {
            ctrl.commit_in_memory(sw);
        }
        // Assert strict VRAM XOR RAM invariant across every (layer, expert)!
        for l in 0..2 {
            for e in 0..4 {
                assert!((ctrl.sm_vram[l][e] >= 0) ^ (ctrl.sm_ram[l][e] >= 0));
            }
        }
        assert_eq!(ctrl.total_swaps, 2);
    }

    #[test]
    fn test_choose_dynamic_k_prefix_gating_and_max_allowed() {
        let choices = vec![3, 5];
        let draft = vec![10, 20, 30, 40, 50];
        let cands = vec![
            vec![10, 11],
            vec![20, 21],
            vec![30, 31],
            vec![40, 41],
            vec![50, 51],
        ];
        // Prefix product = 0.8 * 0.8 * 0.8 = 0.512 >= 0.35 -> upgrades to K=5!
        let q_hi = vec![
            vec![0.8, 0.2],
            vec![0.8, 0.2],
            vec![0.8, 0.2],
            vec![0.1, 0.9], // ignored for K=3->5 gate (losslessness!)
            vec![0.1, 0.9],
        ];
        let (k, conf) = choose_dynamic_k(&choices, &draft, &cands, &q_hi, 0.35, None);
        assert_eq!(k, 5);
        assert!((conf - 0.512).abs() < 1e-5);

        // Respects max_allowed=4 -> stays at K=3!
        let (k_cap, _) = choose_dynamic_k(&choices, &draft, &cands, &q_hi, 0.35, Some(4));
        assert_eq!(k_cap, 3);

        // Prefix product = 0.7 * 0.7 * 0.7 = 0.343 < 0.35 -> stays at K=3!
        let q_lo = vec![
            vec![0.7, 0.3],
            vec![0.7, 0.3],
            vec![0.7, 0.3],
            vec![0.99, 0.01],
            vec![0.99, 0.01],
        ];
        let (k2, conf2) = choose_dynamic_k(&choices, &draft, &cands, &q_lo, 0.35, None);
        assert_eq!(k2, 3);
        assert!((conf2 - 0.343).abs() < 1e-5);
    }

    #[test]
    fn test_choose_dynamic_k_3tier_3_5_7_and_qsa_boundary() {
        let choices = vec![3, 5, 7];
        let draft = vec![10, 20, 30, 40, 50, 60, 70];
        let cands: Vec<Vec<i32>> = draft.iter().map(|&t| vec![t, t + 1]).collect();

        // Case 1: 3-tok prefix < 0.35 -> stays at K=3 (never looks at idx 3..6)
        let q_k3 = vec![
            vec![0.7, 0.3],
            vec![0.7, 0.3],
            vec![0.7, 0.3], // 0.343 < 0.35
            vec![0.99, 0.01],
            vec![0.99, 0.01],
            vec![0.99, 0.01],
            vec![0.99, 0.01],
        ];
        let (k, conf) = choose_dynamic_k(&choices, &draft, &cands, &q_k3, 0.35, None);
        assert_eq!(k, 3);
        assert!((conf - 0.343).abs() < 1e-5);

        // Case 2: 3-tok prefix >= 0.35 (0.512), 5-tok prefix < 0.35 (0.512 * 0.6 * 0.6 = 0.18432) -> stops at K=5!
        let q_k5 = vec![
            vec![0.8, 0.2],
            vec![0.8, 0.2],
            vec![0.8, 0.2], // 0.512 >= 0.35 -> upgrade 3->5
            vec![0.6, 0.4],
            vec![0.6, 0.4], // 0.18432 < 0.35 -> stop at 5
            vec![0.99, 0.01],
            vec![0.99, 0.01],
        ];
        let (k, conf) = choose_dynamic_k(&choices, &draft, &cands, &q_k5, 0.35, None);
        assert_eq!(k, 5);
        assert!((conf - 0.512).abs() < 1e-5);

        // Case 3: 3-tok prefix >= 0.35 (0.729) AND 5-tok prefix >= 0.35 (0.729 * 0.8 * 0.8 = 0.46656) -> upgrades 3->5->7!
        let q_k7 = vec![
            vec![0.9, 0.1],
            vec![0.9, 0.1],
            vec![0.9, 0.1], // 0.729 >= 0.35 -> upgrade 3->5
            vec![0.8, 0.2],
            vec![0.8, 0.2], // 0.46656 >= 0.35 -> upgrade 5->7
            vec![0.05, 0.95], // ignored for K=5->7 gate (losslessness!)
            vec![0.05, 0.95],
        ];
        let (k, conf) = choose_dynamic_k(&choices, &draft, &cands, &q_k7, 0.35, None);
        assert_eq!(k, 7);
        assert!((conf - 0.729).abs() < 1e-5);

        // Case 4: QSA boundary capping (qsa_thresh=2048, kpool=4 -> qsa_fast_limit=2051)
        let qsa_thresh = 2048usize;
        let qsa_fast_limit = qsa_thresh + 4 - 1; // 2051
        let k_lo = 3usize;
        let k_max = 7usize;
        let expected_at_pos = [
            (2043usize, 7usize, false), // 2043+7+1=2051 <= 2051 (dense K=7)
            (2044usize, 5usize, false), // fast_cap=6 -> K=5, 2044+5+1=2050 <= 2051 (dense K=5)
            (2045usize, 5usize, false), // fast_cap=5 -> K=5, 2045+5+1=2051 <= 2051 (dense K=5)
            (2046usize, 3usize, false), // fast_cap=4 -> K=3, 2046+3+1=2050 <= 2051 (dense K=3)
            (2047usize, 7usize, true),  // pos+1=2048 >= qsa_thresh -> K=7, 2047+7+1=2055 > 2051 (sparse K=7!)
        ];
        for (pos_u, exp_k, exp_sparse) in expected_at_pos {
            let mut max_k_allowed = k_max;
            if pos_u + 1 < qsa_thresh {
                let fast_cap = qsa_fast_limit.saturating_sub(pos_u + 1);
                if fast_cap >= k_lo {
                    max_k_allowed = max_k_allowed.min(fast_cap);
                }
            }
            let (k_sel, _) = choose_dynamic_k(&choices, &draft, &cands, &q_k7, 0.35, Some(max_k_allowed));
            let use_sparse = (pos_u + k_sel + 1) > qsa_fast_limit;
            assert_eq!(k_sel, exp_k, "pos_u={} max_k_allowed={}", pos_u, max_k_allowed);
            assert_eq!(use_sparse, exp_sparse, "pos_u={} k_sel={}", pos_u, k_sel);
            if use_sparse {
                assert!(pos_u + 1 >= qsa_thresh, "sparse verify must only run with >= qsa_thresh keys");
            }
        }
    }

    #[test]
    fn test_parse_dynamic_k_spec_and_asymmetric_thresholds_and_staircase() {
        // 1. CLI spec parser (backward-compatible + per-transition @t0,t1)
        assert_eq!(parse_dynamic_k_spec("3,5,7").unwrap(), (vec![3, 5, 7], None));
        assert_eq!(parse_dynamic_k_spec("3,5,7@0.35").unwrap(), (vec![3, 5, 7], Some(vec![0.35])));
        assert_eq!(
            parse_dynamic_k_spec("3,5,7@0.35,0.65").unwrap(),
            (vec![3, 5, 7], Some(vec![0.35, 0.65]))
        );
        assert_eq!(parse_dynamic_k_spec("7,3,5@0.35,0.65").unwrap(), (vec![3, 5, 7], Some(vec![0.35, 0.65])));
        assert_eq!(parse_dynamic_k_thresholds("0.35,0.65").unwrap(), vec![0.35, 0.65]);
        assert!(parse_dynamic_k_spec("3,5@1.5").is_err());

        // 2. Asymmetric per-transition thresholds [0.35, 0.65]:
        //    conf_3 = 0.9^3 = 0.729 >= 0.35 -> upgrades 3->5!
        //    conf_5 = 0.729 * 0.8 * 0.8 = 0.46656 < 0.65 -> STOPS at K=5 (even though >= 0.35)!
        let choices = vec![3, 5, 7];
        let draft = vec![10, 20, 30, 40, 50, 60, 70];
        let cands: Vec<Vec<i32>> = draft.iter().map(|&t| vec![t, t + 1]).collect();
        let q_mid = vec![
            vec![0.9, 0.1],
            vec![0.9, 0.1],
            vec![0.9, 0.1],   // conf_3 = 0.729 >= 0.35
            vec![0.8, 0.2],
            vec![0.8, 0.2],   // conf_5 = 0.46656 (< 0.65, >= 0.35)
            vec![0.99, 0.01], // ignored!
            vec![0.99, 0.01],
        ];
        assert_eq!(choose_dynamic_k_multi(&choices, &draft, &cands, &q_mid, &[0.35], None).0, 7);
        assert_eq!(choose_dynamic_k_multi(&choices, &draft, &cands, &q_mid, &[0.35, 0.65], None).0, 5);

        //    conf_5 = 0.95^5 = 0.77378 >= 0.65 -> upgrades 3->5->7 (ignoring low tail q[5..7])!
        let q_hot = vec![
            vec![0.95, 0.05],
            vec![0.95, 0.05],
            vec![0.95, 0.05],
            vec![0.95, 0.05],
            vec![0.95, 0.05],
            vec![0.05, 0.95], // ignored for 5->7 gate (losslessness!)
            vec![0.05, 0.95],
        ];
        assert_eq!(choose_dynamic_k_multi(&choices, &draft, &cands, &q_hot, &[0.35, 0.65], None).0, 7);

        // 3. Staged 3-tier lossless pre-draft staircase (`choose_next_draft_k`):
        //    streak=0 -> always max within max_allowed
        assert_eq!(choose_next_draft_k(&choices, 0, 0, 7), 7);
        assert_eq!(choose_next_draft_k(&choices, 0, 0, 5), 5);
        assert_eq!(choose_next_draft_k(&choices, 0, 0, 4), 3);

        //    streak=2 on [3, 5, 7]:
        //    acc=0,1 -> 3; acc=2,3,4 -> 5; acc=5,6,7 -> 7 (full accept on K=5 unlocks K=7!)
        assert_eq!(choose_next_draft_k(&choices, 2, 0, 7), 3);
        assert_eq!(choose_next_draft_k(&choices, 2, 1, 7), 3);
        assert_eq!(choose_next_draft_k(&choices, 2, 2, 7), 5);
        assert_eq!(choose_next_draft_k(&choices, 2, 3, 7), 5);
        assert_eq!(choose_next_draft_k(&choices, 2, 4, 7), 5); // partial miss on K=7 -> steps down to K=5!
        assert_eq!(choose_next_draft_k(&choices, 2, 5, 7), 7); // full accept on K=5 -> unlocks K=7!
        assert_eq!(choose_next_draft_k(&choices, 2, 6, 7), 7);
        assert_eq!(choose_next_draft_k(&choices, 2, 7, 7), 7);
        assert_eq!(choose_next_draft_k(&choices, 2, 5, 5), 5); // QSA boundary cap respected!

        //    streak=3 on [3, 5, 7]:
        assert_eq!(choose_next_draft_k(&choices, 3, 2, 7), 3);
        assert_eq!(choose_next_draft_k(&choices, 3, 3, 7), 5);
        assert_eq!(choose_next_draft_k(&choices, 3, 4, 7), 5);
        assert_eq!(choose_next_draft_k(&choices, 3, 5, 7), 7);

        //    2-tier [3, 5] backward compatibility:
        assert_eq!(choose_next_draft_k(&[3, 5], 2, 1, 5), 3);
        assert_eq!(choose_next_draft_k(&[3, 5], 2, 2, 5), 5);
    }

    #[test]
    fn test_choose_prefill_chunk_tail_and_qsa_boundaries() {
        let dense = 512usize;
        let sparse = 512usize;
        let qsa = 2048usize;
        let tail = 128usize;

        // 1. Exact tail boundary: rem=37, rem=128 -> tail; rem=129 -> full 512!
        assert_eq!(choose_prefill_chunk(32040, 32077, dense, sparse, qsa, true, tail, true, true), (true, true, 37));
        assert_eq!(choose_prefill_chunk(1000, 1128, dense, sparse, qsa, true, tail, true, true), (false, true, 128));
        assert_eq!(choose_prefill_chunk(1000, 1129, dense, sparse, qsa, true, tail, true, true), (false, false, 129));
        assert_eq!(choose_prefill_chunk(5000, 5128, dense, sparse, qsa, true, tail, true, true), (true, true, 128));
        assert_eq!(choose_prefill_chunk(5000, 5129, dense, sparse, qsa, true, tail, true, true), (true, false, 129));

        // 2. Long prompt (1128 tok = 512 + 512 + 104): final remainder 104 <= 128 automatically uses tail!
        let mut chunks = Vec::new();
        let mut p = 0usize;
        while p < 1128 {
            let c = choose_prefill_chunk(p, 1128, dense, sparse, qsa, true, tail, true, true);
            chunks.push(c);
            p += c.2;
        }
        assert_eq!(chunks, vec![(false, false, 512), (false, false, 512), (false, true, 104)]);

        // 3. Straddling qsa_thresh=2048: p=1950 -> prompt_len=2120 (98 dense tail + 72 sparse tail!)
        let mut straddle = Vec::new();
        p = 1950;
        while p < 2120 {
            let c = choose_prefill_chunk(p, 2120, dense, sparse, qsa, true, tail, true, true);
            straddle.push(c);
            p += c.2;
        }
        assert_eq!(straddle, vec![(false, true, 98), (true, true, 72)]);

        // 4. Straddling qsa_thresh=2048 into larger sparse chunk: p=1950 -> 2600 (98 dense tail + 512 sparse + 40 sparse tail!)
        let mut straddle2 = Vec::new();
        p = 1950;
        while p < 2600 {
            let c = choose_prefill_chunk(p, 2600, dense, sparse, qsa, true, tail, true, true);
            straddle2.push(c);
            p += c.2;
        }
        assert_eq!(straddle2, vec![(false, true, 98), (true, false, 512), (true, true, 40)]);

        // 5. Legacy bundle (tail_chunk_size=0 or missing tail runner): never selects tail!
        assert_eq!(choose_prefill_chunk(32040, 32077, dense, sparse, qsa, true, 0, false, false), (true, false, 37));
        assert_eq!(choose_prefill_chunk(32040, 32077, dense, sparse, qsa, true, tail, true, false), (true, false, 37));
    }

    #[test]
    fn test_vram_pool_reclamation_on_v2_32k_bundle() {
        let dir = Path::new("/home/user/qwen4-aot-40L-df2-32k-vram-v2");
        if !dir.join("engine.json").exists() {
            return;
        }
        let em = EngineManifest::load(&dir.join("engine.json")).unwrap();
        let mut sub_dirs: Vec<(String, usize)> = Vec::new();
        if let Some(ref r) = em.prefill_dir { sub_dirs.push((r.clone(), 0)); }
        if let Some(ref r) = em.prefill_sparse_dir { sub_dirs.push((r.clone(), 0)); }
        if let Some(ref r) = em.project_last_dir { sub_dirs.push((r.clone(), 0)); }
        if let Some(ref r) = em.commit_prefill_dir { sub_dirs.push((r.clone(), 0)); }
        for kb in em.k_bundles.values() {
            sub_dirs.push((kb.draft_dir.clone(), 8 * 1024 * 1024));
            if let Some(ref r) = kb.draft_greedy_dir { sub_dirs.push((r.clone(), 8 * 1024 * 1024)); }
            sub_dirs.push((kb.verify_dir.clone(), 0));
            if let Some(ref r) = kb.verify_sparse_dir { sub_dirs.push((r.clone(), 0)); }
            if let Some(ref r) = kb.verify_greedy_dir { sub_dirs.push((r.clone(), 0)); }
            if let Some(ref r) = kb.verify_greedy_sparse_dir { sub_dirs.push((r.clone(), 0)); }
            if let Some(ref r) = kb.commit_decode_dir { sub_dirs.push((r.clone(), 4 * 1024 * 1024)); }
            for r in kb.rewind_dirs.values() { sub_dirs.push((r.clone(), 0)); }
        }
        let mut tot_scr_0 = 0usize;
        let mut max_scr_0 = 0usize;
        let mut seen_init: HashSet<(usize, bool, bool, usize, u64, u64)> = HashSet::new();
        let mut rec_init_0 = 0usize;
        for (rel, base_off) in sub_dirs {
            let sd = dir.join(&rel);
            let m = Manifest::load(&sd.join("manifest.json")).unwrap();
            let req = measure_manifest_vram_scratch(&m, base_off);
            if let Some(&sz) = req.get(&0) {
                max_scr_0 = max_scr_0.max(sz);
            }
            for b in &m.buffers {
                let is_amd0 = b.device == "AMD" || b.device == "AMD:0";
                if is_amd0 && is_poolable_vram_scratch(b, &m.output_buf_ids) {
                    tot_scr_0 += b.size_bytes;
                } else if is_amd0 {
                    if let Some(ref rf) = b.init_file {
                        let raw = std::fs::read(sd.join(rf)).unwrap();
                        let (h1, h2) = hash_bytes_128(&raw);
                        if !seen_init.insert((0, false, b.uncached, b.size_bytes, h1, h2)) {
                            rec_init_0 += b.size_bytes;
                        }
                    }
                }
            }
        }
        let rec_scr_mb = (tot_scr_0 - max_scr_0) as f64 / (1024.0 * 1024.0);
        let rec_init_mb = rec_init_0 as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[VRAM POOL OK] AMD:0 reclaimed_scratch_mb={:.2} + reclaimed_init_mb={:.2} = {:.2} MiB!",
            rec_scr_mb, rec_init_mb, rec_scr_mb + rec_init_mb
        );
        assert!(rec_scr_mb >= 200.0, "expected >= 200 MiB AMD:0 scratch reclaimed, got {:.2}", rec_scr_mb);
        assert!(rec_init_mb >= 70.0, "expected >= 70 MiB AMD:0 init_file reclaimed, got {:.2}", rec_init_mb);
    }

    #[test]
    fn test_rollback_slot_aliasing_s8192_guard_and_vram_expansion() {
        assert_eq!(canonical_rollback_alias_key("gdn_rb_k5_saved_conv_win_0").as_deref(), Some("gdn_rb_saved_conv_win_0"));
        assert_eq!(canonical_rollback_alias_key("gdn_rb_k7_saved_conv_win_0").as_deref(), Some("gdn_rb_saved_conv_win_0"));
        assert_eq!(canonical_rollback_alias_key("gdn_rb_saved_conv_win_0").as_deref(), Some("gdn_rb_saved_conv_win_0"));
        assert_eq!(canonical_rollback_alias_key("gdn_rb_saved_S_0"), None);
        assert_eq!(canonical_rollback_alias_key("ple_rb_k7_saved_conv_win").as_deref(), Some("ple_rb_saved_conv_win"));
        assert_eq!(canonical_rollback_alias_key("io_df_aux_verify_k7").as_deref(), Some("io_df_aux_verify"));

        assert_eq!(parse_moe_kernel_slot_bound("rdna3_moe_gu_l0h_t4_iq3xxs_f16_s8192_w4_y4_r1"), Some(8192));
        assert_eq!(parse_moe_kernel_slot_bound("rdna3_moe_gu_l0h_t4_iq3xxs_f16_s2079_w4_y4_r1"), Some(2079));
        assert_eq!(parse_moe_kernel_slot_bound("rdna3_moe_route_v2_t4096_e256_s2079_m32"), Some(2079));
        assert_eq!(parse_moe_kernel_slot_bound("rdna3_moe_v3_dn_iq3s_m32_nc2_o2048_i512_t4096_s8_mt384"), None);

        let dir = Path::new("/home/user/qwen4-aot-40L-df2-32k-vram-v6b-tree");
        if dir.join("engine.json").exists() {
            let mut em = EngineManifest::load(&dir.join("engine.json")).unwrap();
            let plan = plan_shared_slot_aliasing(&em.shared_slots);
            let rb_mb = plan.rb_reclaimed_bytes as f64 / (1024.0 * 1024.0);
            let aux_mb = plan.aux_reclaimed_bytes as f64 / (1024.0 * 1024.0);
            assert!(rb_mb >= 25.0, "expected >= 25 MiB rollback reclaimed, got {:.2}", rb_mb);
            assert!(aux_mb >= 12.0, "expected >= 12 MiB aux reclaimed, got {:.2}", aux_mb);

            let mut bound_names: HashSet<String> = HashSet::new();
            for b in &plan.backings {
                for (name, _) in &b.bindings {
                    assert!(bound_names.insert(name.clone()), "duplicate binding {}", name);
                }
            }
            assert_eq!(bound_names.len(), em.shared_slots.len());

            let orig_totals: Vec<usize> = em.moe_banks.iter().map(|b| b.n_vram_slots + b.n_ram_slots).collect();
            let exp = expand_moe_banks_vram(&mut em, 128).unwrap();
            assert!(exp.total_added_slots >= 85 && exp.total_added_slots <= 115, "got +{} slots", exp.total_added_slots);
            assert!(exp.added_vram_bytes <= 128 * 1024 * 1024);
            for (bi, bank) in em.moe_banks.iter().enumerate() {
                assert_eq!(bank.n_vram_slots + bank.n_ram_slots, orig_totals[bi]);
                for proj in &bank.projs {
                    let vspec = em.shared_slots.iter().find(|s| s.name == proj.vram_slot).unwrap();
                    assert_eq!(vspec.size_bytes, bank.n_vram_slots * proj.expert_bytes);
                }
            }
            let guard = check_dynamic_vram_moe_support(dir, &em, exp.max_vram_slots);
            assert!(guard.is_err(), "expected s8192 guard to refuse v6b-tree bundle!");
        }
    }

    #[test]
    fn test_scaled_post_prefill_warmup_and_adaptive_moe_swaps() {
        // 1. Post-prefill warmup scaling
        assert_eq!(compute_post_prefill_warmup_budget(0, 1100, 2, true), 480);
        assert_eq!(compute_post_prefill_warmup_budget(1024, 50, 2, true), 16);
        assert_eq!(compute_post_prefill_warmup_budget(1024, 1200, 2, true), 100);
        assert_eq!(compute_post_prefill_warmup_budget(2000, 5644, 2, true), 320);
        assert_eq!(compute_post_prefill_warmup_budget(0, 1100, 0, true), 0);
        // Opt-out legacy behavior
        assert_eq!(compute_post_prefill_warmup_budget(0, 1100, 2, false), 64);
        assert_eq!(compute_post_prefill_warmup_budget(2000, 5644, 2, false), 16);

        // 2. Zero-spike adaptive decode swap cap (2 max, keeps steady-state at 2 for >=88% HR!)
        assert_eq!(compute_adaptive_decode_swaps(Some(0.45), 2, 16, true), 2);
        assert_eq!(compute_adaptive_decode_swaps(Some(0.45), 4, 16, true), 2);
        assert_eq!(compute_adaptive_decode_swaps(Some(0.85), 2, 16, true), 2);
        assert_eq!(compute_adaptive_decode_swaps(Some(0.92), 2, 16, true), 2);
        assert_eq!(compute_adaptive_decode_swaps(Some(0.45), 2, 1, true), 1);
        assert_eq!(compute_adaptive_decode_swaps(Some(0.45), 0, 16, true), 0);
        assert_eq!(compute_adaptive_decode_swaps(Some(0.45), 4, 16, false), 4);

        // 3. End-to-end MultiBankMoECtrl EMA burst -> step-down -> steady-state (zero staging overrun!)
        let bank = MoeBankSpec {
            group_id: 0,
            layer_ids: vec![0, 1],
            vram_device: "AMD:0".to_string(),
            ram_device: "AMD:1".to_string(),
            projs: Vec::new(),
            n_vram_slots: 16,
            n_ram_slots: 48,
            n_spare_ram_slots: 0,
            source_format: None,
            tensor_prefix: None,
            exl3_k: None,
        };
        let mut sm_v = vec![vec![-1i32; 32]; 2];
        let mut sm_r = vec![vec![-1i32; 32]; 2];
        let mut v_own = vec![(0usize, 0usize); 16];
        let mut r_own = vec![(0usize, 0usize); 48];
        let mut vc = 0usize;
        let mut rc = 0usize;
        for l in 0..2 {
            for e in 0..32 {
                if e < 8 {
                    sm_v[l][e] = vc as i32;
                    v_own[vc] = (l, e);
                    vc += 1;
                } else {
                    sm_r[l][e] = rc as i32;
                    r_own[rc] = (l, e);
                    rc += 1;
                }
            }
        }
        let mut ctrl = MultiBankMoECtrl::new(
            vec![bank], 2, 32, 8, sm_v, sm_r, vec![v_own], vec![r_own], None, None, 16, 1024,
        );
        // Cold round: 14 misses (experts 8..21) + 2 hits (0,1) -> round_hr = 2/16 = 0.125 < 0.78 -> bursts to 12 swaps!
        let cold_routes = vec![
            vec![0, 8, 9, 10, 11, 12, 13, 14],
            vec![1, 15, 16, 17, 18, 19, 20, 21],
        ];
        let sw_cold = ctrl.ingest_and_plan_adaptive(&cold_routes, false, 2, true);
        assert_eq!(sw_cold.len(), 2, "cold round must cap at 2 swaps/rnd (zero 4-swap spikes!), got {}", sw_cold.len());
        assert!(ctrl.ema_decode_hr.unwrap() < 0.20);
        for sw in &sw_cold {
            ctrl.commit_in_memory(sw);
        }

        // Warm rounds routing the newly-promoted VRAM-resident experts: EMA climbs >= 0.85 -> drops back to base_swaps=2!
        let mut hot_routes = vec![Vec::new(), Vec::new()];
        for &(vl, ve) in &ctrl.vram_owner[0] {
            if hot_routes[vl].len() < 8 {
                hot_routes[vl].push(ve as i32);
            }
        }
        for _ in 0..10 {
            let _ = ctrl.ingest_and_plan_adaptive(&hot_routes, false, 2, true);
        }
        assert!(ctrl.ema_decode_hr.unwrap() >= 0.85);
        assert_eq!(compute_adaptive_decode_swaps(ctrl.ema_decode_hr, 2, 16, true), 2);
    }

    #[test]
    fn test_tier1_vram_reclamation_rb_into_scratch_and_code_slab_on_v10b() {
        let dir = Path::new("/home/user/qwen4-aot-40L-df2-32k-vram-v10b");
        if !dir.join("engine.json").exists() {
            return;
        }
        let em = EngineManifest::load(&dir.join("engine.json")).unwrap();
        let scan = scan_engine_vram_layout(dir, &em);

        // 1. Dynamic safety invariants on v10b
        assert!(!scan.prefill_touches_rb, "prefill graphs must not touch any _rb_ slot");
        let scratch_amd0 = scan.max_scratch_by_dev[&0];
        assert!(scratch_amd0 >= 110 * 1024 * 1024, "expected >=110 MiB prefill scratch, got {}", scratch_amd0);
        assert!(
            scan.decode_max_scratch_amd0 < 12 * 1024 * 1024,
            "expected decode scratch < 12 MiB, got {:.2} MiB",
            scan.decode_max_scratch_amd0 as f64 / (1024.0 * 1024.0)
        );

        // 2. Rollback-into-upper-prefill-scratch aliasing: >= 78 MiB rb_in_scratch, >= 106 MiB total!
        let plan = plan_shared_slot_aliasing_with_scratch(
            &em.shared_slots,
            scratch_amd0,
            scan.decode_max_scratch_amd0,
            scan.prefill_touches_rb,
        );
        let rb_scr_mb = plan.rb_scratch_reclaimed_bytes as f64 / (1024.0 * 1024.0);
        let total_rec_mb = (plan.rb_reclaimed_bytes + plan.rb_scratch_reclaimed_bytes + plan.aux_reclaimed_bytes) as f64
            / (1024.0 * 1024.0);
        assert!(rb_scr_mb >= 78.0, "expected >= 78 MiB rb_in_scratch, got {:.2}", rb_scr_mb);
        assert!(total_rec_mb >= 106.0, "expected >= 106 MiB total shared-slot reclaimed, got {:.2}", total_rec_mb);
        assert!(plan.scratch_rb_base >= scan.decode_max_scratch_amd0);
        assert!(plan.scratch_rb_end <= scratch_amd0);

        // Bijective slot coverage across backings + scratch_amd0_bindings (zero missing or duplicate slots!)
        let mut bound: HashSet<String> = HashSet::new();
        for b in &plan.backings {
            for (name, _) in &b.bindings {
                assert!(bound.insert(name.clone()), "duplicate backing binding {}", name);
            }
        }
        for (name, off) in &plan.scratch_amd0_bindings {
            assert!(*off >= plan.scratch_rb_base && *off < plan.scratch_rb_end);
            assert!(bound.insert(name.clone()), "duplicate scratch binding {}", name);
        }
        assert_eq!(bound.len(), em.shared_slots.len());

        // 3. Safety fallbacks: prefill_touches_rb=true OR tiny scratch arena MUST fall back cleanly!
        let fb_touch = plan_shared_slot_aliasing_with_scratch(&em.shared_slots, scratch_amd0, scan.decode_max_scratch_amd0, true);
        assert_eq!(fb_touch.rb_scratch_reclaimed_bytes, 0);
        assert!(fb_touch.scratch_amd0_bindings.is_empty());
        assert!((fb_touch.rb_reclaimed_bytes + fb_touch.aux_reclaimed_bytes) as f64 / (1024.0 * 1024.0) >= 38.0);

        let fb_partial = plan_shared_slot_aliasing_with_scratch(&em.shared_slots, 32 * 1024 * 1024, scan.decode_max_scratch_amd0, false);
        assert_eq!(fb_partial.rb_scratch_reclaimed_bytes, 20 * 1024 * 1024);
        assert!(fb_partial.scratch_rb_end <= 32 * 1024 * 1024);
        let fb_tiny = plan_shared_slot_aliasing_with_scratch(&em.shared_slots, 12 * 1024 * 1024, scan.decode_max_scratch_amd0, false);
        assert_eq!(fb_tiny.rb_scratch_reclaimed_bytes, 0);
        assert!(fb_tiny.scratch_amd0_bindings.is_empty());

        // 4. Executable .hsaco code slab dedup + private scratch ring sharing checks on v10b
        let code_saved_mb = scan.raw_elf_bytes_amd0.saturating_sub(scan.unique_elf_bytes_amd0) as f64 / (1024.0 * 1024.0);
        assert!(code_saved_mb >= 12.0, "expected >= 12 MiB ELF code dedup savings, got {:.2}", code_saved_mb);
        assert!(scan.raw_elf_count_amd0 > 1500 && scan.unique_elf_count_amd0 < 600);
        assert_eq!(scan.max_private_by_dev.get(&0).copied().unwrap_or(0), 16);
        eprintln!(
            "[TIER-1 VRAM OK] v10b: rb_in_scratch={:.2} MiB @ +{:.2}..{:.2} MiB (total_slots_saved={:.2} MiB, net_new=+{:.2} MiB) | code_slab={:.2} -> {:.2} MiB (-{:.2} MiB, {} -> {} kernels in 1 BO) | priv_scratch=14 -> 7 MiB (-7.00 MiB)",
            rb_scr_mb,
            plan.scratch_rb_base as f64 / (1024.0 * 1024.0),
            plan.scratch_rb_end as f64 / (1024.0 * 1024.0),
            total_rec_mb,
            total_rec_mb - 38.02,
            scan.raw_elf_bytes_amd0 as f64 / (1024.0 * 1024.0),
            scan.unique_elf_bytes_amd0 as f64 / (1024.0 * 1024.0),
            code_saved_mb,
            scan.raw_elf_count_amd0,
            scan.unique_elf_count_amd0,
        );
    }

    #[test]
    fn test_exl3_uniform_single_bank_manifest_and_vram_expansion() {
        let tmp = std::env::temp_dir().join(format!("qwen4_exl3_em_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let em_path = tmp.join("engine.json");
        let layers: Vec<String> = (0..40).map(|l| l.to_string()).collect();
        let em_json = format!(r#"{{
            "name": "qwen4_v12_exl3_365bpw",
            "weight_format": "exl3_safetensors",
            "exl3_dir": "/home/user/models/qwen4-35b-exl3-3.65bpw",
            "embed_key": "model.language_model.embed_tokens",
            "drafter": "dflash",
            "dim": 2048,
            "n_layers": 40,
            "n_experts": 256,
            "k_active": 8,
            "n_draft": 5,
            "vocab_size": 248320,
            "max_context": 32768,
            "draft_dir": "draft_k5",
            "verify_dir": "verify_k5",
            "shared_slots": [
                {{"name": "moe_vram_bank_0_gate", "kind": "moe_vram_bank", "device": "AMD:0", "size_bytes": 1577164800, "host": false, "uncached": false, "cpu_access": true}},
                {{"name": "moe_vram_bank_0_up",   "kind": "moe_vram_bank", "device": "AMD:0", "size_bytes": 1577164800, "host": false, "uncached": false, "cpu_access": true}},
                {{"name": "moe_vram_bank_0_down", "kind": "moe_vram_bank", "device": "AMD:0", "size_bytes": 1577164800, "host": false, "uncached": false, "cpu_access": true}},
                {{"name": "moe_ram_bank_0_gate",  "kind": "moe_ram_bank",  "device": "AMD:1", "size_bytes": 3172884480, "host": true,  "uncached": false, "cpu_access": true}},
                {{"name": "moe_ram_bank_0_up",    "kind": "moe_ram_bank",  "device": "AMD:1", "size_bytes": 3172884480, "host": true,  "uncached": false, "cpu_access": true}},
                {{"name": "moe_ram_bank_0_down",  "kind": "moe_ram_bank",  "device": "AMD:1", "size_bytes": 3172884480, "host": true,  "uncached": false, "cpu_access": true}}
            ],
            "moe_banks": [
                {{
                    "group_id": 0,
                    "layer_ids": [{}],
                    "n_vram_slots": 3400,
                    "n_ram_slots": 6840,
                    "n_spare_ram_slots": 0,
                    "vram_device": "AMD:0",
                    "ram_device": "AMD:1",
                    "source_format": "exl3_packed_proj",
                    "exl3_k": 3.5,
                    "tensor_prefix": "model.language_model.layers.{{L}}.mlp.experts.{{E}}",
                    "projs": [
                        {{"idx": 0, "name": "gate", "hf_proj": "gate_proj", "exl3_k": 3.5, "ggml_type": 1007, "expert_bytes": 463872, "vram_slot": "moe_vram_bank_0_gate", "ram_slot": "moe_ram_bank_0_gate"}},
                        {{"idx": 1, "name": "up",   "hf_proj": "up_proj",   "exl3_k": 3.5, "ggml_type": 1007, "expert_bytes": 463872, "vram_slot": "moe_vram_bank_0_up",   "ram_slot": "moe_ram_bank_0_up"}},
                        {{"idx": 2, "name": "down", "hf_proj": "down_proj", "exl3_k": 3.5, "ggml_type": 1007, "expert_bytes": 463872, "vram_slot": "moe_vram_bank_0_down", "ram_slot": "moe_ram_bank_0_down"}}
                    ]
                }}
            ],
            "ple": {{
                "format": "exl3_ngram_trellis",
                "file": "ngram_embedding.safetensors",
                "row_bytes": 130,
                "decoded_dtype": "f32",
                "decoded_row_bytes": 512,
                "layers": [1],
                "multipliers": [23703573157769, 20109073645365, 8052911324071],
                "vocab_sizes": [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339],
                "pad": 248044,
                "cut_at_pad": true
            }}
        }}"#, layers.join(","));
        std::fs::write(&em_path, em_json).unwrap();

        let mut em = EngineManifest::load(&em_path).unwrap();
        assert_eq!(em.weight_format.as_deref(), Some("exl3_safetensors"));
        assert_eq!(em.moe_banks.len(), 1);
        assert_eq!(em.moe_banks[0].layer_ids.len(), 40);
        assert_eq!(em.moe_banks[0].source_format.as_deref(), Some("exl3_packed_proj"));
        assert_eq!(em.ple.as_ref().unwrap().format.as_deref(), Some("exl3_ngram_trellis"));
        assert_eq!(em.ple.as_ref().unwrap().row_bytes, 130);
        assert_eq!(em.ple.as_ref().unwrap().decoded_dtype.as_deref(), Some("f32"));
        assert_eq!(em.ple.as_ref().unwrap().decoded_row_bytes, Some(512));
        assert_eq!(em.moe_banks[0].exl3_k, Some(3.5));
        assert_eq!(em.moe_banks[0].projs[0].hf_proj.as_deref(), Some("gate_proj"));
        assert_eq!(em.exl3_dir.as_deref(), Some("/home/user/models/qwen4-35b-exl3-3.65bpw"));

        // Verify --vram-extra-mb 128 cleanly expands the 1 uniform EXL3 bank (+96 experts = +127.4 MiB!)
        let plan = expand_moe_banks_vram(&mut em, 128).unwrap();
        assert!(plan.total_added_slots >= 90 && plan.total_added_slots <= 97, "added={}", plan.total_added_slots);
        assert_eq!(em.moe_banks[0].n_vram_slots + em.moe_banks[0].n_ram_slots, 10240);
        let vg = em.shared_slots.iter().find(|s| s.name == "moe_vram_bank_0_gate").unwrap();
        let rg = em.shared_slots.iter().find(|s| s.name == "moe_ram_bank_0_gate").unwrap();
        assert_eq!(vg.size_bytes, em.moe_banks[0].n_vram_slots * 463872);
        assert_eq!(rg.size_bytes, em.moe_banks[0].n_ram_slots * 463872);
        let _ = std::fs::remove_dir_all(&tmp);
    }


    #[test]
    fn test_greedy_partial_rb_in_scratch_reclaims_60mb_on_tight_v12_exl3_arena() {
        // Reproduce exact v12-exl3-3.65bpw geometry:
        //   scratch_arena_amd0 = 86.63 MiB, decode_max = 22.28 MiB -> rb_base = 24.00 MiB (62.63 MiB window!)
        //   30 × 2.00 MiB gdn_rb_saved_S_{0..29} (60.00 MiB) + 30 × 640 KiB pooled k3/k5/k7 rb_groups (18.75 MiB)
        //   + 2 × io_df_aux_prefill (10.00 MiB + 2.50 MiB = 12.50 MiB)
        let mib = 1024 * 1024usize;
        let mut slots: Vec<SharedSlotSpec> = Vec::new();
        for l in 0..30 {
            slots.push(SharedSlotSpec {
                name: format!("gdn_rb_saved_S_{}", l),
                kind: "gdn_state".into(),
                device: "AMD:0".into(),
                size_bytes: 2 * mib,
                host: false,
                uncached: false,
                cpu_access: false,
            });
            for k in [3usize, 5, 7] {
                slots.push(SharedSlotSpec {
                    name: format!("gdn_rb_k{}_saved_win_{}", k, l),
                    kind: "gdn_state".into(),
                    device: "AMD:0".into(),
                    size_bytes: 640 * 1024,
                    host: false,
                    uncached: false,
                    cpu_access: false,
                });
            }
        }
        slots.push(SharedSlotSpec {
            name: "io_df_aux_prefill".into(),
            kind: "io_hidden".into(),
            device: "AMD:0".into(),
            size_bytes: 10 * mib,
            host: false,
            uncached: false,
            cpu_access: false,
        });
        slots.push(SharedSlotSpec {
            name: "io_df_aux_prefill_tail".into(),
            kind: "io_hidden".into(),
            device: "AMD:0".into(),
            size_bytes: 2560 * 1024,
            host: false,
            uncached: false,
            cpu_access: false,
        });

        let scratch_sz = (86.63 * (mib as f64)) as usize;
        let decode_max = (22.28 * (mib as f64)) as usize;
        let plan = plan_shared_slot_aliasing_with_scratch(&slots, scratch_sz, decode_max, false);

        // Must place ALL 30 gdn_rb_saved_S_{0..29} (60.00 MiB) + 4 more 640 KiB rb_groups (+2.50 MiB) into [24.00..86.50 MiB]!
        assert_eq!(plan.scratch_rb_base, 24 * mib);
        assert!(plan.scratch_rb_end <= scratch_sz, "overflowed scratch arena!");
        assert!(
            plan.rb_scratch_reclaimed_bytes >= 60 * mib,
            "expected >= 60 MiB in scratch, got {:.2} MiB",
            plan.rb_scratch_reclaimed_bytes as f64 / mib as f64
        );
        for l in 0..30 {
            let sname = format!("gdn_rb_saved_S_{}", l);
            assert!(
                plan.scratch_amd0_bindings.iter().any(|(n, _)| n == &sname),
                "missing {} in scratch bindings",
                sname
            );
        }
        // Remaining ~16.25 MiB overflow pool also aliases 10.0 MiB io_df_aux_prefill -> ZERO aux regression!
        assert_eq!(plan.aux_reclaimed_bytes, 10 * mib + 2560 * 1024);
        assert!(
            plan.pooled_vram_bytes <= 17 * mib,
            "expected <= 17 MiB dedicated overflow VRAM, got {:.2} MiB",
            plan.pooled_vram_bytes as f64 / mib as f64
        );
        // Safety invariant: if prefill_touches_rb == true, ZERO scratch bindings!
        let safe_plan = plan_shared_slot_aliasing_with_scratch(&slots, scratch_sz, decode_max, true);
        assert!(safe_plan.scratch_amd0_bindings.is_empty());
        assert_eq!(safe_plan.rb_scratch_reclaimed_bytes, 0);

        // If real v12-exl3-3.65bpw bundle is on disk, verify greedy packing against its exact manifests too!
        let v12_dir = Path::new("/home/user/qwen4-aot-40L-df2-32k-v12-exl3");
        if v12_dir.join("engine.json").is_file() {
            let em = EngineManifest::load(&v12_dir.join("engine.json")).unwrap();
            let scan = scan_engine_vram_layout(v12_dir, &em);
            let scr0 = scan.max_scratch_by_dev.get(&0).copied().unwrap_or(0);
            let p12 = plan_shared_slot_aliasing_with_scratch(
                &em.shared_slots,
                scr0,
                scan.decode_max_scratch_amd0,
                scan.prefill_touches_rb,
            );
            assert!(
                p12.rb_scratch_reclaimed_bytes >= 60 * mib,
                "v12-exl3 expected >= 60 MiB rb_in_scratch, got {:.2} MiB",
                p12.rb_scratch_reclaimed_bytes as f64 / mib as f64
            );
            eprintln!(
                "[GREEDY RB-IN-SCRATCH OK] v12-exl3: rb_in_scratch={:.2} MiB @ +{:.2}..{:.2} MiB (arena={:.2} MiB, decode_max={:.2} MiB) | rb_pool={:.2} MiB | aux_pool={:.2} MiB | TOTAL={:.2} MiB!",
                p12.rb_scratch_reclaimed_bytes as f64 / mib as f64,
                p12.scratch_rb_base as f64 / mib as f64,
                p12.scratch_rb_end as f64 / mib as f64,
                scr0 as f64 / mib as f64,
                scan.decode_max_scratch_amd0 as f64 / mib as f64,
                p12.rb_reclaimed_bytes as f64 / mib as f64,
                p12.aux_reclaimed_bytes as f64 / mib as f64,
                (p12.rb_reclaimed_bytes + p12.rb_scratch_reclaimed_bytes + p12.aux_reclaimed_bytes) as f64 / mib as f64,
            );
        }
    }


    #[test]
    fn test_moe_swap_worker_overlap_and_hazard_free_draft_manifests() {
        let mut worker = MoESwapWorker::new();
        let mut vram = vec![0x11u8; 4096];
        let mut ram = vec![0x22u8; 4096];
        let stg = vec![0x11u8; 4096];
        let mut sm_vram = [0i32, -1i32];
        let mut sm_ram = [-1i32, 0i32];
        let sig = Box::new(std::sync::atomic::AtomicU64::new(0));
        let sig_ptr = (&*sig as *const std::sync::atomic::AtomicU64) as usize;

        let job = MoeSwapJob {
            sig_ptr,
            timeout_ms: 1000,
            swaps: vec![SwapCopyDesc {
                projs: vec![(ram.as_mut_ptr() as usize, vram.as_mut_ptr() as usize, stg.as_ptr() as usize, 4096)],
                slot_writes: vec![
                    (&mut sm_vram[0] as *mut i32 as usize, -1),
                    (&mut sm_ram[0] as *mut i32 as usize, 0),
                    (&mut sm_vram[1] as *mut i32 as usize, 0),
                    (&mut sm_ram[1] as *mut i32 as usize, -1),
                ],
            }],
        };
        worker.submit(job).unwrap();
        assert!(worker.is_inflight());
        sig.store(1, Ordering::Release);
        let (n_sw, _wait_ns, _bg_ns) = worker.join().unwrap();
        assert_eq!(n_sw, 1);
        assert!(!worker.is_inflight());
        assert!(vram.iter().all(|&b| b == 0x22), "hot expert must be promoted into VRAM");
        assert!(ram.iter().all(|&b| b == 0x11), "evicted victim must be written back to RAM");
        assert_eq!(sm_vram, [-1, 0]);
        assert_eq!(sm_ram, [0, -1]);

        // Mechanical hazard-freedom proof on REAL GGUF v10b & EXL3 v13-hp3 bundles:
        for bdir_str in [
            "/home/user/qwen4-aot-40L-df2-32k-vram-v10b",
            "/home/user/qwen4-aot-40L-df2-32k-v13-exl3-hp3",
        ] {
            let bdir = Path::new(bdir_str);
            if !bdir.join("engine.json").is_file() {
                continue;
            }
            let em = EngineManifest::load(&bdir.join("engine.json")).unwrap();
            let mut non_verify_dirs: Vec<String> = Vec::new();
            for kb in em.k_bundles.values() {
                non_verify_dirs.push(kb.draft_dir.clone());
                if let Some(ref r) = kb.draft_greedy_dir { non_verify_dirs.push(r.clone()); }
                if let Some(ref r) = kb.commit_decode_dir { non_verify_dirs.push(r.clone()); }
                for r in kb.rewind_dirs.values() { non_verify_dirs.push(r.clone()); }
            }
            for opt in [
                &em.commit_prefill_dir, &em.commit_prefill_sparse_dir, &em.commit_prefill_tail_dir, &em.project_last_dir,
                &em.draft_tree_dir, &em.commit_leaf_dir, &em.commit_leaf_sparse_dir, &em.commit_decode_tree_dir,
                &em.draft_tree_t6_dir, &em.commit_leaf_t6_dir, &em.commit_leaf_sparse_t6_dir, &em.commit_decode_tree_t6_dir,
                &em.draft_tree_t4_dir, &em.commit_leaf_t4_dir, &em.commit_leaf_sparse_t4_dir, &em.commit_decode_tree_t4_dir,
            ] {
                if let Some(r) = opt { non_verify_dirs.push(r.clone()); }
            }
            non_verify_dirs.sort();
            non_verify_dirs.dedup();
            let mut checked = 0usize;
            for rel in &non_verify_dirs {
                let mp = bdir.join(rel).join("manifest.json");
                if !mp.is_file() {
                    continue;
                }
                let m = Manifest::load(&mp).unwrap();
                for b in &m.buffers {
                    if let Some(ref rs) = b.runtime_slot {
                        assert!(
                            !rs.name.starts_with("moe_"),
                            "HAZARD: non-verify graph '{}' touches MoE slot '{}'!",
                            rel, rs.name
                        );
                    }
                }
                checked += 1;
            }
            assert!(checked > 0);
            eprintln!("[MOE-OVERLAP HAZARD PROOF OK] {}: verified {} non-verify graphs touch ZERO moe_* slots!", bdir_str, checked);
        }
    }

    #[test]
    fn test_128k_kv_memory_budget_and_placement_vram_delta() {
        let mib = 1024 * 1024usize;
        // 32K Q8_0 VRAM-KV baseline (current live no-plastic config):
        //   kv_state = 10 * 2 * 2 * 32768 * 272 = 340.00 MiB VRAM
        //   cache_kp = 10 * 8192 * 128 * 2      =  20.00 MiB VRAM
        //   cache_kg = 10 * 32768 * 128 * 2     =  80.00 MiB host
        //   freqs    = (32768 + 1024) * 256     =   8.25 MiB VRAM
        //   df_kv    = 5 * 2 * 2 * 2048 * 256 + 8192 = 10.0078 MiB VRAM
        let b32_vram = compute_kv_memory_budget(32_768, 10, 2, 256, true, 4, 128, 1024, 2048, KvPlacement::Vram);
        assert_eq!(b32_vram.kv_state_bytes, 340 * mib);
        assert_eq!(b32_vram.cache_kp_bytes, 20 * mib);
        assert_eq!(b32_vram.cache_kg_bytes, 80 * mib);
        assert_eq!(b32_vram.freqs_cis_bytes, 33_792 * 256);
        assert_eq!(b32_vram.dflash_kv_bytes, 10 * mib + 8192);
        assert_eq!(b32_vram.delta_vram_vs_32k_vram_bytes, 0);

        // 128K Q8_0 with HostKpVram:
        //   kv_state = 1,360.00 MiB host (saves 1,200 MiB vs 2,560 MiB FP16!)
        //   cache_kg =   320.00 MiB host
        //   cache_kp =    80.00 MiB VRAM (0.31 ms/rnd vs 6.0 ms/rnd on host!)
        //   freqs    =    32.25 MiB VRAM
        //   df_kv    =    10.01 MiB VRAM (O(1) sliding window!)
        //   Net VRAM vs 32K VRAM-KV = (80 + 32.25) - (340 + 20 + 8.25) = -256.00 MiB (+192 MORE hot MoE experts!)
        let b128_opt = compute_kv_memory_budget(CONTEXT_128K, 10, 2, 256, true, 4, 128, 1024, 2048, KvPlacement::HostKpVram);
        assert_eq!(b128_opt.kv_state_bytes, 1360 * mib);
        assert_eq!(b128_opt.cache_kg_bytes, 320 * mib);
        assert_eq!(b128_opt.cache_kp_bytes, 80 * mib);
        assert_eq!(b128_opt.freqs_cis_bytes, (131_072 + 1024) * 256);
        assert_eq!(b128_opt.dflash_kv_bytes, b32_vram.dflash_kv_bytes);
        assert_eq!(b128_opt.host_bytes, 1680 * mib);
        assert_eq!(b128_opt.delta_vram_vs_32k_vram_bytes, -(256 * mib as i64));

        // Compare FP16 128K KV (2,560 MiB) vs Q8_0 128K KV (1,360 MiB) -> 1,200 MiB saved!
        let b128_fp16 = compute_kv_memory_budget(CONTEXT_128K, 10, 2, 256, false, 4, 128, 1024, 2048, KvPlacement::HostKpVram);
        assert_eq!(b128_fp16.kv_state_bytes, 2560 * mib);
        assert_eq!(b128_fp16.kv_state_bytes - b128_opt.kv_state_bytes, 1200 * mib);

        // 128K VRAM-KV would cost +1,104 MiB VRAM vs 32K VRAM-KV (would evict ~830 MoE experts on 8GB RX 7600S!)
        let b128_vram = compute_kv_memory_budget(CONTEXT_128K, 10, 2, 256, true, 4, 128, 1024, 2048, KvPlacement::Vram);
        assert_eq!(b128_vram.delta_vram_vs_32k_vram_bytes, 1104 * mib as i64);
    }

    #[test]
    fn test_128k_rope_freqs_precision_and_orthogonality() {
        // Trunk Qwen4-35B-A3B: rope_dim=64 (partial_rotary_factor=0.25 * head_dim=256), rope_theta=10_000_000.
        let rope_dim = 64usize;
        let max_pos = CONTEXT_128K + 1024;
        let theta = 10_000_000.0f64;
        let freqs = compute_rope_freqs_cis_f32(rope_dim, max_pos, theta);
        assert_eq!(freqs.len(), max_pos * rope_dim);
        let half = rope_dim / 2;

        // Check exact orthogonality (cos^2 + sin^2 == 1) and FP64 accuracy across 0..128K+1023.
        for &p in &[0usize, 1, 2047, 2048, 32_767, 32_768, 65_535, 65_536, 131_071, 132_095] {
            let row = &freqs[p * rope_dim..(p + 1) * rope_dim];
            for i in 0..half {
                let c = row[i] as f64;
                let s = row[half + i] as f64;
                assert!(c.is_finite() && s.is_finite(), "non-finite RoPE at pos={} dim={}", p, i);
                let norm_err = (c * c + s * s - 1.0).abs();
                assert!(norm_err < 1e-6, "norm err {} at pos={} dim={}", norm_err, p, i);

                let inv_f = 1.0f64 / theta.powf((2 * i) as f64 / rope_dim as f64);
                let (exp_s, exp_c) = ((p as f64) * inv_f).sin_cos();
                assert!((c - exp_c).abs() < 1e-6, "cos err at pos={} dim={}", p, i);
                assert!((s - exp_s).abs() < 1e-6, "sin err at pos={} dim={}", p, i);
            }
        }

        // Verify RoPE relative-position rotation property at 128K: R(p2)^T R(p1) == R(p1 - p2)!
        let p1 = 131_071usize;
        let p2 = 130_000usize;
        let delta = p1 - p2;
        for i in 0..half {
            let c1 = freqs[p1 * rope_dim + i] as f64;
            let s1 = freqs[p1 * rope_dim + half + i] as f64;
            let c2 = freqs[p2 * rope_dim + i] as f64;
            let s2 = freqs[p2 * rope_dim + half + i] as f64;
            let cd = freqs[delta * rope_dim + i] as f64;
            let sd = freqs[delta * rope_dim + half + i] as f64;
            assert!(((c1 * c2 + s1 * s2) - cd).abs() < 1e-5);
            assert!(((s1 * c2 - c1 * s2) - sd).abs() < 1e-5);
        }
    }

    #[test]
    fn test_128k_bundle_context_guard_and_kernel_bounds() {
        // 1. Kernel name parser checks across all QSA / indexer / compact_union / tree kernel names.
        assert_eq!(
            parse_qsa_kernel_context_bounds("amd_qsa_kv_store_q8_B1_HKV2_TM1024_D256_N131072_f32_o0"),
            Some((Some(131_072), None))
        );
        assert_eq!(
            parse_qsa_kernel_context_bounds("rdna3_qsa_sp_prefill_wmma_kqt8_nosink_B1_H16_HKV2_TM512_D256_N131072_P32768_q8"),
            Some((Some(131_072), Some(32_768)))
        );
        assert_eq!(
            parse_qsa_kernel_context_bounds("rdna3_qsa_dn_prefill_wmma_kqt8_nosink_B1_H16_HKV2_TM1024_D256_N131072_P1_q8"),
            Some((Some(131_072), None))
        );
        assert_eq!(
            parse_qsa_kernel_context_bounds("rdna3_idx_score_B1_T4_H4_D128_P32768_kp4_K512_gx128"),
            Some((None, Some(32_768)))
        );
        assert_eq!(
            parse_qsa_kernel_context_bounds("rdna3_compact_union_v2_T4_P32768_U2052_tail"),
            Some((None, Some(32_768)))
        );
        assert_eq!(parse_qsa_kernel_context_bounds("rdna3_exl3_moe_gu32_t4_k3p5_f32p_s8192_y16_zdn_pk_if32"), None);

        // 2. Build synthetic 128K bundle manifests and verify check_bundle_context_support.
        let tmp = std::env::temp_dir().join(format!("qwen4_rs_ctx128k_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        for sub in ["prefill", "prefill_sparse", "verify", "verify_sparse", "draft"] {
            std::fs::create_dir_all(tmp.join(sub)).unwrap();
        }
        let mk_sub_manifest = |knames: &[&str], freqs_bytes: usize, use_file_binding: bool| -> String {
            let ks: Vec<String> = knames
                .iter()
                .enumerate()
                .map(|(i, kn)| format!(
                    r#"{{"sha256":"{:064x}","name":"{}","arch":"gfx1102","elf_file":"kernels/k{}.hsaco","elf_size":4096,"image_size":4096,"rodata_offset":0,"entry_point_offset":0,"kernarg_size":64,"lds_size":0,"private_size":0,"rsrc1":0,"rsrc2":0,"rsrc3":0,"wave32":true,"enable_dispatch_ptr":0,"enable_private_segment_sgpr":0}}"#,
                    i + 1, kn, i
                ))
                .collect();
            let fb = if use_file_binding {
                format!(
                    r#"{{"id":0,"kind":"held","slot":0,"device":"AMD:0","size_bytes":{},"numel":{},"dtype":"f32","host":false,"uncached":false,"cpu_access":true,"role":"file:freqs_cis_3","file_binding":{{"path":"freqs_cis.bin","offset":0,"nbytes":{}}}}}"#,
                    freqs_bytes, freqs_bytes / 4, freqs_bytes
                )
            } else {
                format!(
                    r#"{{"id":0,"kind":"held","slot":0,"device":"AMD:0","size_bytes":{},"numel":{},"dtype":"f32","host":false,"uncached":false,"cpu_access":true,"role":"const_init:0","init_file":"init_data/buf_0.bin"}}"#,
                    freqs_bytes, freqs_bytes / 4
                )
            };
            format!(
                r#"{{"format_version":1,"name":"sub","devices":["AMD:0"],"queues":[],"num_signal_slots":2,"completion_signals":[],"var_defaults":{{}},"output_buf_ids":[],"buffers":[{}],"kernels":[{}],"ops":[]}}"#,
                fb, ks.join(",")
            )
        };
        let freqs_128k_b = (CONTEXT_128K + 1024) * 64 * 4;
        std::fs::write(
            tmp.join("prefill/manifest.json"),
            mk_sub_manifest(&[
                "amd_qsa_kv_store_q8_B1_HKV2_TM1024_D256_N131072_f32_o0",
                "rdna3_qsa_dn_prefill_wmma_kqt8_nosink_B1_H16_HKV2_TM1024_D256_N131072_P1_q8",
            ], freqs_128k_b, true),
        ).unwrap();
        std::fs::write(
            tmp.join("prefill_sparse/manifest.json"),
            mk_sub_manifest(&[
                "rdna3_idx_score_wmma_B1_T512_H4_D128_P32768_kp4_K512_gx8_dynT",
                "rdna3_idx_topk_B1_T512_P32768_kp4_K512_dynT",
                "rdna3_qsa_sp_prefill_wmma_kqt8_nosink_B1_H16_HKV2_TM512_D256_N131072_P32768_q8",
            ], freqs_128k_b, true),
        ).unwrap();
        std::fs::write(
            tmp.join("verify/manifest.json"),
            mk_sub_manifest(&[
                "amd_qsa_qk_norm_rope_kv_H16_HKV2_Tq4_T4_D256_N131072_F64_g1_i0_u00_o0_q8",
                "amd_qsa_idx_prep_H0_Tq0_T4_D128_P32768_kp4_F64_q0_i0_u00_o0",
                "rdna3_qsa_fd_part_dense_B1_H16_HKV2_T4_D256_N131072_U1_C56_q8",
            ], freqs_128k_b, true),
        ).unwrap();
        std::fs::write(
            tmp.join("verify_sparse/manifest.json"),
            mk_sub_manifest(&[
                "amd_qsa_idx_prep_H4_Tq4_T4_D128_P32768_kp4_F64_q1_i0_u00_o0",
                "rdna3_idx_score_B1_T4_H4_D128_P32768_kp4_K512_gx128",
                "rdna3_idx_topk_B1_T4_P32768_kp4_K512",
                "rdna3_compact_union_v2_T4_P32768_U2052_tail",
                "rdna3_qsa_fd_part_sparse_B1_H16_HKV2_T4_D256_N131072_U2052_C56_q8",
            ], freqs_128k_b, true),
        ).unwrap();
        let eng_json = format!(
            r#"{{
                "format_version": 1,
                "name": "test_128k",
                "drafter": "dflash2",
                "dim": 2048,
                "n_layers": 40,
                "n_experts": 256,
                "k_active": 8,
                "n_draft": 3,
                "vocab_size": 248320,
                "max_context": {},
                "kv_device": "AMD:0:host:kpvram",
                "chunk_size": 1024,
                "sparse_chunk_size": 512,
                "tail_chunk_size": 128,
                "qsa_sparse_threshold": 2048,
                "qsa_kpool": 4,
                "dflash_kv_window": 2048,
                "prefill_dir": "prefill",
                "prefill_sparse_dir": "prefill_sparse",
                "draft_dir": "draft",
                "verify_dir": "verify",
                "verify_sparse_dir": "verify_sparse",
                "shared_slots": [
                    {{"name": "kv_state_3", "kind": "kv_state", "device": "AMD:0", "size_bytes": {}, "host": true, "uncached": false, "cpu_access": true}},
                    {{"name": "cache_kg_3", "kind": "cache_kg", "device": "AMD:0", "size_bytes": {}, "host": true, "uncached": false, "cpu_access": true}},
                    {{"name": "cache_kp_3", "kind": "cache_kp", "device": "AMD:0", "size_bytes": {}, "host": false, "uncached": false, "cpu_access": true}},
                    {{"name": "df_cache_k_0", "kind": "dflash_kv", "device": "AMD:0", "size_bytes": 1048576, "host": false, "uncached": false, "cpu_access": true}}
                ]
            }}"#,
            CONTEXT_128K,
            2 * 2 * CONTEXT_128K * 272,
            CONTEXT_128K * 128 * 2,
            (CONTEXT_128K / 4) * 128 * 2,
        );
        std::fs::write(tmp.join("engine.json"), eng_json).unwrap();
        let em = EngineManifest::load(&tmp.join("engine.json")).unwrap();

        // Full 128K passes cleanly!
        let rep = check_bundle_context_support(&tmp, &em, CONTEXT_128K).unwrap();
        assert_eq!(rep.effective_max_context, CONTEXT_128K);
        assert_eq!(rep.min_kernel_n_phys, Some(CONTEXT_128K));
        assert_eq!(rep.min_kernel_p_pools, Some(32_768));
        assert_eq!(rep.kv_row_bytes, 272);
        assert_eq!(rep.freqs_capacity_positions, Some(CONTEXT_128K + 1024));

        // Clamping 128K bundle down to 64K also passes cleanly!
        let rep64 = check_bundle_context_support(&tmp, &em, 65_536).unwrap();
        assert_eq!(rep64.effective_max_context, 65_536);

        // Requesting > bundle max_context (256K) is rejected with actionable error!
        let err_hi = check_bundle_context_support(&tmp, &em, 262_144).unwrap_err();
        assert!(err_hi.contains("exceeds AOT bundle's compiled max_context"), "unexpected err: {}", err_hi);

        // Truncating freqs_cis to 32K is caught even if engine.json claims 128K!
        std::fs::write(
            tmp.join("verify/manifest.json"),
            mk_sub_manifest(&["amd_qsa_qk_norm_rope_kv_H16_HKV2_Tq4_T4_D256_N131072_F64_g1_i0_u00_o0_q8"], (32_768 + 1024) * 256, false),
        ).unwrap();
        let err_freqs = check_bundle_context_support(&tmp, &em, CONTEXT_128K).unwrap_err();
        assert!(err_freqs.contains("freqs_cis"), "unexpected err: {}", err_freqs);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_128k_apply_kv_placement_and_scratch_aliasing() {
        let mib = 1024 * 1024usize;
        let mut slots = Vec::new();
        // 10 QSA layers at 128K (initially marked VRAM to test runtime override -> HostKpVram!)
        for l in [3usize, 7, 11, 15, 19, 23, 27, 31, 35, 39] {
            slots.push(SharedSlotSpec {
                name: format!("kv_state_{}", l),
                kind: "kv_state".to_string(),
                device: "AMD:0".to_string(),
                size_bytes: 136 * mib,
                host: false,
                uncached: false,
                cpu_access: true,
            });
            slots.push(SharedSlotSpec {
                name: format!("cache_kp_{}", l),
                kind: "cache_kp".to_string(),
                device: "AMD:0".to_string(),
                size_bytes: 8 * mib,
                host: false,
                uncached: false,
                cpu_access: true,
            });
            slots.push(SharedSlotSpec {
                name: format!("cache_kg_{}", l),
                kind: "cache_kg".to_string(),
                device: "AMD:0".to_string(),
                size_bytes: 32 * mib,
                host: true,
                uncached: false,
                cpu_access: true,
            });
        }
        // DFlash-2 constant 10 MiB sliding-window KV + 30 GDN rollback slots (60 MiB)
        for l in 0..5usize {
            slots.push(SharedSlotSpec {
                name: format!("df_cache_k_{}", l),
                kind: "dflash_kv".to_string(),
                device: "AMD:0".to_string(),
                size_bytes: mib,
                host: false,
                uncached: false,
                cpu_access: true,
            });
            slots.push(SharedSlotSpec {
                name: format!("df_cache_v_{}", l),
                kind: "dflash_kv".to_string(),
                device: "AMD:0".to_string(),
                size_bytes: mib,
                host: false,
                uncached: false,
                cpu_access: true,
            });
        }
        for l in 0..30usize {
            slots.push(SharedSlotSpec {
                name: format!("gdn_rb_saved_S_{}", l),
                kind: "gdn_rollback".to_string(),
                device: "AMD:0".to_string(),
                size_bytes: 2 * mib,
                host: false,
                uncached: false,
                cpu_access: false,
            });
        }

        let mut em = EngineManifest {
            name: "test_128k".to_string(),
            drafter: "dflash2".to_string(),
            dim: 2048,
            n_layers: 40,
            n_experts: 256,
            k_active: 8,
            n_draft: 3,
            vocab_size: 248_320,
            max_context: CONTEXT_128K,
            kv_device: "AMD:0".to_string(),
            chunk_size: 1024,
            sparse_chunk_size: 512,
            tail_chunk_size: 128,
            qsa_sparse_threshold: 2048,
            qsa_kpool: 4,
            dynamic_k_choices: vec![3, 5, 7],
            dynamic_k_thresh: 0.35,
            dflash_kv_window: 2048,
            selector_top_k: 16,
            compact_m: 32,
            prefill_dir: Some("prefill".to_string()),
            prefill_sparse_dir: Some("prefill_sparse".to_string()),
            prefill_tail_dir: None,
            prefill_tail_sparse_dir: None,
            project_last_dir: None,
            commit_prefill_dir: None,
            commit_prefill_sparse_dir: None,
            commit_prefill_tail_dir: None,
            commit_decode_dir: None,
            tree_verify_t: 0,
            draft_tree_dir: None,
            verify_tree_dir: None,
            verify_tree_sparse_dir: None,
            commit_leaf_dir: None,
            commit_leaf_sparse_dir: None,
            commit_decode_tree_dir: None,
            tree_verify_t6: 0,
            draft_tree_t6_dir: None,
            verify_tree_t6_dir: None,
            verify_tree_sparse_t6_dir: None,
            commit_leaf_t6_dir: None,
            commit_leaf_sparse_t6_dir: None,
            commit_decode_tree_t6_dir: None,
            tree_verify_t4: 0,
            draft_tree_t4_dir: None,
            verify_tree_t4_dir: None,
            verify_tree_sparse_t4_dir: None,
            commit_leaf_t4_dir: None,
            commit_leaf_sparse_t4_dir: None,
            commit_decode_tree_t4_dir: None,
            draft_dir: "draft".to_string(),
            draft_dirs: HashMap::new(),
            draft_greedy_dir: None,
            verify_dir: "verify".to_string(),
            verify_sparse_dir: Some("verify_sparse".to_string()),
            verify_greedy_dir: None,
            verify_greedy_sparse_dir: None,
            rewind_dirs: HashMap::new(),
            k_bundles: HashMap::new(),
            shared_slots: slots,
            moe_banks: Vec::new(),
            ple: None,
            weight_format: Some("exl3_safetensors".to_string()),
            exl3_dir: None,
            embed_key: None,
        };

        // Apply HostKpVram: frees all 1,360 MiB of kv_state VRAM while keeping 80 MiB cache_kp + 10 MiB df_kv in VRAM!
        let rep = apply_kv_placement(&mut em, KvPlacement::HostKpVram).unwrap();
        assert_eq!(em.kv_device, "AMD:0:host:kpvram");
        assert_eq!(rep.kv_vram_bytes, 0);
        assert_eq!(rep.kv_host_bytes, 1360 * mib);
        assert_eq!(rep.kp_vram_bytes, 80 * mib);
        assert_eq!(rep.kp_host_bytes, 0);
        assert_eq!(rep.kg_host_bytes, 320 * mib);
        assert_eq!(rep.dflash_vram_bytes, 10 * mib);
        assert_eq!(rep.vram_delta_bytes, -(1360 * mib as i64));

        // Verify rollback-into-scratch aliasing still reclaims 100% of 60 MiB gdn_rb_saved_S inside a 180 MiB 128K scratch arena!
        let alias = plan_shared_slot_aliasing_with_scratch(&em.shared_slots, 180 * mib, 12 * mib, false);
        assert_eq!(alias.rb_scratch_reclaimed_bytes, 60 * mib);
        // Only 80 MiB cache_kp + 10 MiB df_kv remain as dedicated VRAM shared slots!
        assert_eq!(alias.pooled_vram_bytes, 90 * mib);
    }

    #[test]
    fn test_128k_prefill_chunking_qsa_and_dflash_sliding_window_bounds() {
        let max_ctx = CONTEXT_128K;
        let dense_chunk = 1024usize;
        let sparse_chunk = 512usize;
        let tail_chunk = 128usize;
        let qsa_thresh = 2048usize;
        let dflash_win = 2048usize;

        // Walk a full 131,071-token prompt (1 token short of 128K) end-to-end.
        let prompt_len = max_ctx - 1;
        let mut p = 0usize;
        let mut dense_chunks = 0usize;
        let mut sparse_chunks = 0usize;
        let mut tail_chunks = 0usize;
        let mut dflash_commits = 0usize;
        let kv_keep_from = prompt_len.saturating_sub(dflash_win);
        assert_eq!(kv_keep_from, 129_023);

        while p < prompt_len {
            let (use_sparse, use_tail, n) = choose_prefill_chunk(
                p, prompt_len, dense_chunk, sparse_chunk, qsa_thresh, true, tail_chunk, true, true,
            );
            assert!(n >= 1);
            if p < qsa_thresh {
                assert!(!use_sparse);
                assert!(p + n <= qsa_thresh);
                dense_chunks += 1;
            } else {
                assert!(use_sparse);
                assert!(n <= sparse_chunk);
                sparse_chunks += 1;
            }
            if use_tail {
                assert!(n <= tail_chunk);
                tail_chunks += 1;
            }
            let end = p + n;
            if end > kv_keep_from {
                // DFlash-2 sliding-window commit only touches the final ~2048 tokens!
                dflash_commits += 1;
                let ring_slot = p % dflash_win;
                assert!(ring_slot < dflash_win);
                assert!(p < QWEN4_NATIVE_MAX_CONTEXT);
            }
            p = end;
        }
        assert_eq!(p, prompt_len);
        assert_eq!(dense_chunks, 2); // [0..1024], [1024..2048]
        assert_eq!(tail_chunks, 0);  // 129,023 = 251*512 + 511 (remainder 511 > 128 -> full sparse chunk)
        assert_eq!(sparse_chunks, 252);
        // Only the last ~5 chunks commit to DFlash-2 (first ~250 chunks skip commit_prefill completely!)
        assert!(dflash_commits <= 6, "expected <=6 dflash commits at 128K, got {}", dflash_commits);

        // Also verify fast tail sparse chunk triggers cleanly near 128K (e.g. 2048 + 251*512 + 120 = 130,680).
        let tail_prompt = 2048 + 251 * 512 + 120;
        let last_chunk = choose_prefill_chunk(
            2048 + 251 * 512, tail_prompt, dense_chunk, sparse_chunk, qsa_thresh, true, tail_chunk, true, true,
        );
        assert_eq!(last_chunk, (true, true, 120));

        // Verify decode K clamping right up to the 128K boundary (pos = 131060..131071).
        let k_choices = [3usize, 5, 7];
        for (pos_u, want_max_k) in [
            (131_060usize, 7usize),
            (131_064, 7),
            (131_065, 5), // ctx_rem = 7 -> max_allowed = 6 -> clamp to K=5
            (131_066, 5), // ctx_rem = 6 -> max_allowed = 5 -> K=5
            (131_067, 3), // ctx_rem = 5 -> max_allowed = 4 -> clamp to K=3
            (131_068, 3), // ctx_rem = 4 -> max_allowed = 3 -> K=3
        ] {
            let max_allowed = max_ctx.saturating_sub(pos_u).saturating_sub(1).min(7).max(3);
            let chosen = choose_next_draft_k(&k_choices, 1, 7, max_allowed);
            assert_eq!(chosen, want_max_k, "pos={}", pos_u);
            assert!(pos_u + chosen < max_ctx);
        }
    }

}
