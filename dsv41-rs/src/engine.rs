//! Full Pure-Rust `/dev/kfd` Inference Engine for `DeepSeek-V4.1-Flash-1214` (40L Backbone + 3L DSpark MTP).
//!
//! Architecture & features:
//! - **One-DGX-Spark fast parallel loader**:
//!   - Parses `config.json` (both HF nested `text_config` and flat format).
//!   - Keeps `embed.weight` (`1.26 GiB` BF16) and `mtp.2.markov_head.markov_w1.weight` (`66 MiB` BF16)
//!     on read-only CPU `mmap` (**0 MiB VRAM**).
//!   - Packs all 40 dense layers + `lm_head` + optional 3L MTP dense + native parameters into
//!     256B-aligned `VramRebar` slabs via multi-threaded LBA-sorted `pread` (`safetensors.rs`).
//!   - Precomputes exact YaRN (`compress_rope_theta=160000`, `factor=16`, `orig=65536`, `beta_fast=32`,
//!     `beta_slow=1`) and base (`rope_theta=10000`, no YaRN) RoPE `cos/sin` tables on `AMD:0`.
//!   - Opens 3-tier variable-K `Dsv41MoECache` (`Tier-0 AMD:0 VRAM` + `Tier-1 AMD:1 coherent DDR5 RAM`
//!     + `Tier-2 O_DIRECT NVMe bounce`) over `experts.idx`/`experts.bin` (or `routed_L0.*` / explicit overrides),
//!     plus `mtp_experts.idx`/`mtp_experts.bin` preloaded in `AMD:1` RAM when `--dspark` is enabled.
//!   - Opens optional 2-bit CP2 Engram (`Cp2EngramReader` + `NgramHashState`) decoded on CPU via AVX2+F16C.
//! - **Full 40-layer forward (`forward_tokens`) & CED Prefill**:
//!   - Exact `T = 1..16` batched decode / speculative verify + chunked prefill (`chunk <= 16`) with
//!     **CED prefill cutoff** (`!no_ced && seqlen > 128`: layers `0..=20` on `0..seqlen-128`,
//!     then full `0..=39` on the last `128` tokens).
//!   - Exact 4-stream mHC staggered `pre_mix`, Engram L1/L14 gate, CSA2 4-KV-source (`2,8,14,20`),
//!     8-indexer-source (`2,8,14,20,24,28,32,36`), L20 candidate pre-filter (`mode=1` -> `mode=2`),
//!     8-slice `wo_a.slice.0..7 -> wo_b`, `sqrtsoftplus` router, **concurrent `AMD:0` Tier-0 VRAM +
//!     shared_experts + `AMD:1` Tier-1/Tier-2 RAM MoE execution**, and `lm_head + argmax`.
//!   - Exact multi-token (`T > 1`) non-destructive window ring staging (`[128 + 16, 512]`), per-token
//!     ratio=2 compressor carry-over & rollback, and per-token causal indexer masking.
//! - **Native `DSpark` (`mtp.0..2`) + `SAM` (`SuffixAutomatonDraft`) Speculative Decoding**:
//!   - `dspark_prefill_seed`, `dspark_draft` returning `(draft_ids[5], conf[5])`, and full
//!     `speculative_decode_step` with exact KV/compressor/Engram rollback on mismatch.

#![allow(dead_code)]

use crate::engram::{Cp2EngramReader, EngramLayout, EngramTokenMap, NgramHashState};
use crate::experts_idx::{
    Dsv41CacheConfig, Dsv41LayerPlan, Dsv41MoECache, ExpertIndex, ExpertIndexEntry, ResidentTier,
    SlotLoc,
};
use crate::json::{self, Json};
use crate::kfd::{wc_sfence, KfdBuffer};
use crate::manifest::AotManifest;
use crate::nvme::NvmeExpertStreamer;
use crate::runner::{Dsv41Runner, SyncToken, VecAddKind};
use crate::safetensors::{
    bf16_to_f32, f16_to_f32_exact, f32_to_f16_rn, ParallelSafetensorsLoader, SafetensorInfo,
    SafetensorLoadJob, SafetensorsStore,
};
use crate::sam::SuffixAutomatonDraft;
use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::os::unix::fs::FileExt;
use std::ptr;
use std::time::Instant;

pub const MAX_BATCH_T: usize = 16;
pub const MAX_MOE_GRP_CNT: usize = 16;
pub const SUPER_BATCH_T: usize = 4096;
pub const MOE_TILE_T: usize = 256;
pub const ZEROS_VRAM_T: usize = 512;
const VRAM_SLAB_BYTES: usize = 512 * 1024 * 1024; // 512 MiB per VramRebar BO

const POSIX_FADV_RANDOM: i32 = 1;

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

#[inline]
const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

// ============================================================================
// Configuration (`config.json` parser matching `model_dsv41.py::DSV41Config`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Dsv41Config {
    pub max_seq_len: usize,
    pub vocab_size: usize,
    pub dim: usize,
    pub moe_inter_dim: usize,
    pub n_layers: usize,
    pub n_mtp_layers: usize,
    pub n_heads: usize,

    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub n_activated_experts: usize,
    pub gate_temp: f32,
    pub route_scale: f32,
    pub swiglu_limit: f32,

    pub q_lora_rank: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub norm_eps: f32,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub window_size: usize,

    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub compress_rope_theta: f64,
    pub original_seq_len: usize,
    pub rope_theta: f64,
    pub rope_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,

    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,

    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: u64,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_id: u32,
    pub engram_compressed_vocab_size: usize,

    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_n_activated_experts: usize,
}

impl Default for Dsv41Config {
    fn default() -> Self {
        let mut compress_ratios = vec![0usize; 43];
        for r in compress_ratios.iter_mut().take(20).skip(2) {
            *r = 2;
        }
        for r in compress_ratios.iter_mut().take(40).skip(20) {
            *r = 1;
        }
        Self {
            max_seq_len: 4096,
            vocab_size: 129280,
            dim: 5120,
            moe_inter_dim: 2304,
            n_layers: 40,
            n_mtp_layers: 3,
            n_heads: 64,
            n_routed_experts: 384,
            n_shared_experts: 1,
            n_activated_experts: 6,
            gate_temp: 1.0,
            route_scale: 1.5,
            swiglu_limit: 10.0,
            q_lora_rank: 1280,
            head_dim: 512,
            rope_head_dim: 64,
            norm_eps: 1e-20,
            o_groups: 8,
            o_lora_rank: 1024,
            window_size: 128,
            compress_ratios,
            kv_source_layers: vec![2, 8, 14, 20],
            index_source_layers: vec![2, 8, 14, 20, 24, 28, 32, 36],
            compress_rope_theta: 160000.0,
            original_seq_len: 65536,
            rope_theta: 10000.0,
            rope_factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 512,
            candidate_source_layer: 20,
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            engram_layer_ids: vec![1, 14],
            engram_num_embeddings: vec![384_006_168, 384_016_682],
            engram_max_ngram_size: 4,
            engram_vocab_size: 16_000_000,
            engram_n_heads: 8,
            engram_head_dim: 256,
            engram_pad_id: 2,
            engram_compressed_vocab_size: 99_092,
            dspark_block_size: 5,
            dspark_noise_token_id: 128_799,
            dspark_target_layer_ids: vec![37, 38, 39],
            dspark_markov_rank: 256,
            dspark_n_routed_experts: 128,
            dspark_n_activated_experts: 3,
        }
    }
}

impl Dsv41Config {
    pub fn from_json_str(text: &str, max_seq_len_override: Option<usize>) -> Result<Self, String> {
        let root = json::parse(text)?;
        let tc = root.get_opt("text_config").unwrap_or(&root);
        let rs = tc.get_opt("rope_scaling");
        let mut cfg = Self::default();

        let get_any = |keys: &[&str]| -> Option<&Json> {
            for &k in keys {
                if let Some(v) = tc.get_opt(k) {
                    if !v.is_null() {
                        return Some(v);
                    }
                }
                if let Some(v) = root.get_opt(k) {
                    if !v.is_null() {
                        return Some(v);
                    }
                }
            }
            None
        };
        let get_usize = |keys: &[&str], def: usize| -> usize {
            get_any(keys)
                .and_then(|v| v.as_u64().ok())
                .map(|x| x as usize)
                .unwrap_or(def)
        };
        let get_u64 = |keys: &[&str], def: u64| -> u64 {
            get_any(keys).and_then(|v| v.as_u64().ok()).unwrap_or(def)
        };
        let get_f64 = |keys: &[&str], def: f64| -> f64 {
            get_any(keys).and_then(|v| v.as_f64().ok()).unwrap_or(def)
        };
        let get_usize_vec = |keys: &[&str], def: Vec<usize>| -> Vec<usize> {
            get_any(keys)
                .and_then(|v| v.as_arr().ok())
                .and_then(|arr| {
                    arr.iter()
                        .map(|x| x.as_u64().map(|u| u as usize))
                        .collect::<Result<Vec<_>, _>>()
                        .ok()
                })
                .unwrap_or(def)
        };
        let get_u64_vec = |keys: &[&str], def: Vec<u64>| -> Vec<u64> {
            get_any(keys)
                .and_then(|v| v.as_arr().ok())
                .and_then(|arr| arr.iter().map(|x| x.as_u64()).collect::<Result<Vec<_>, _>>().ok())
                .unwrap_or(def)
        };

        cfg.vocab_size = get_usize(&["vocab_size"], cfg.vocab_size);
        cfg.dim = get_usize(&["hidden_size", "dim"], cfg.dim);
        cfg.moe_inter_dim = get_usize(&["moe_intermediate_size", "moe_inter_dim"], cfg.moe_inter_dim);
        cfg.n_layers = get_usize(&["num_hidden_layers", "n_layers"], cfg.n_layers);
        cfg.n_mtp_layers = get_usize(&["num_nextn_predict_layers", "n_mtp_layers"], cfg.n_mtp_layers);
        cfg.n_heads = get_usize(&["num_attention_heads", "n_heads"], cfg.n_heads);
        cfg.n_routed_experts = get_usize(&["n_routed_experts"], cfg.n_routed_experts);
        cfg.n_shared_experts = get_usize(&["n_shared_experts"], cfg.n_shared_experts);
        cfg.n_activated_experts =
            get_usize(&["num_experts_per_tok", "n_activated_experts"], cfg.n_activated_experts);
        cfg.gate_temp = get_f64(&["gate_temp"], cfg.gate_temp as f64) as f32;
        cfg.route_scale =
            get_f64(&["routed_scaling_factor", "route_scale"], cfg.route_scale as f64) as f32;
        cfg.swiglu_limit = get_f64(&["swiglu_limit"], cfg.swiglu_limit as f64) as f32;
        cfg.q_lora_rank = get_usize(&["q_lora_rank"], cfg.q_lora_rank);
        cfg.head_dim = get_usize(&["head_dim"], cfg.head_dim);
        cfg.rope_head_dim = get_usize(&["qk_rope_head_dim", "rope_head_dim"], cfg.rope_head_dim);
        cfg.norm_eps = get_f64(&["rms_norm_eps", "norm_eps"], cfg.norm_eps as f64) as f32;
        cfg.o_groups = get_usize(&["o_groups"], cfg.o_groups);
        cfg.o_lora_rank = get_usize(&["o_lora_rank"], cfg.o_lora_rank);
        cfg.window_size = get_usize(&["sliding_window", "window_size"], cfg.window_size);
        cfg.compress_ratios = get_usize_vec(&["compress_ratios"], cfg.compress_ratios);
        cfg.kv_source_layers =
            get_usize_vec(&["kv_source_layer_ids", "kv_source_layers"], cfg.kv_source_layers);
        cfg.index_source_layers = get_usize_vec(
            &["index_source_layer_ids", "index_source_layers"],
            cfg.index_source_layers,
        );
        cfg.compress_rope_theta = get_f64(&["compress_rope_theta"], cfg.compress_rope_theta);
        cfg.original_seq_len = rs
            .and_then(|r| r.get_opt("original_max_position_embeddings"))
            .and_then(|v| v.as_u64().ok())
            .map(|x| x as usize)
            .unwrap_or_else(|| get_usize(&["original_seq_len"], cfg.original_seq_len));
        cfg.rope_theta = get_f64(&["rope_theta"], cfg.rope_theta);
        cfg.rope_factor = rs
            .and_then(|r| r.get_opt("factor"))
            .and_then(|v| v.as_f64().ok())
            .unwrap_or_else(|| get_f64(&["rope_factor"], cfg.rope_factor));
        cfg.beta_fast = rs
            .and_then(|r| r.get_opt("beta_fast"))
            .and_then(|v| v.as_f64().ok())
            .unwrap_or_else(|| get_f64(&["beta_fast"], cfg.beta_fast));
        cfg.beta_slow = rs
            .and_then(|r| r.get_opt("beta_slow"))
            .and_then(|v| v.as_f64().ok())
            .unwrap_or_else(|| get_f64(&["beta_slow"], cfg.beta_slow));
        cfg.index_n_heads = get_usize(&["index_n_heads"], cfg.index_n_heads);
        cfg.index_head_dim = get_usize(&["index_head_dim"], cfg.index_head_dim);
        cfg.index_topk = get_usize(&["index_topk"], cfg.index_topk);
        cfg.candidate_source_layer = get_usize(
            &["candidate_source_layer_id", "candidate_source_layer"],
            cfg.candidate_source_layer,
        );
        cfg.candidate_topk_blocks = get_usize(&["candidate_topk_blocks"], cfg.candidate_topk_blocks);
        cfg.candidate_block_size = get_usize(&["candidate_block_size"], cfg.candidate_block_size);
        cfg.hc_mult = get_usize(&["hc_mult"], cfg.hc_mult);
        cfg.hc_sinkhorn_iters = get_usize(&["hc_sinkhorn_iters"], cfg.hc_sinkhorn_iters);
        cfg.hc_eps = get_f64(&["hc_eps"], cfg.hc_eps as f64) as f32;

        cfg.engram_layer_ids = get_usize_vec(&["engram_layer_ids"], cfg.engram_layer_ids);
        cfg.engram_num_embeddings =
            get_u64_vec(&["engram_num_embeddings"], cfg.engram_num_embeddings);
        cfg.engram_max_ngram_size = get_usize(&["engram_max_ngram_size"], cfg.engram_max_ngram_size);
        cfg.engram_vocab_size = get_u64(&["engram_vocab_size"], cfg.engram_vocab_size);
        cfg.engram_n_heads = get_usize(&["engram_n_heads"], cfg.engram_n_heads);
        cfg.engram_head_dim = get_usize(&["engram_head_dim"], cfg.engram_head_dim);
        cfg.engram_pad_id =
            get_usize(&["engram_pad_token_id", "engram_pad_id"], cfg.engram_pad_id as usize) as u32;
        cfg.engram_compressed_vocab_size =
            get_usize(&["engram_compressed_vocab_size"], cfg.engram_compressed_vocab_size);

        cfg.dspark_block_size = get_usize(&["dspark_block_size"], cfg.dspark_block_size);
        cfg.dspark_noise_token_id =
            get_usize(&["dspark_noise_token_id"], cfg.dspark_noise_token_id as usize) as u32;
        cfg.dspark_target_layer_ids =
            get_usize_vec(&["dspark_target_layer_ids"], cfg.dspark_target_layer_ids);
        cfg.dspark_markov_rank = get_usize(&["dspark_markov_rank"], cfg.dspark_markov_rank);
        cfg.dspark_n_routed_experts =
            get_usize(&["dspark_n_routed_experts"], cfg.dspark_n_routed_experts);
        cfg.dspark_n_activated_experts = get_usize(
            &["dspark_num_experts_per_tok", "dspark_n_activated_experts"],
            cfg.dspark_n_activated_experts,
        );

        if let Some(msl) = max_seq_len_override {
            cfg.max_seq_len = msl;
        }
        Ok(cfg)
    }

    pub fn from_json_file(path: &Path, max_seq_len_override: Option<usize>) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read config '{}': {}", path.display(), e))?;
        Self::from_json_str(&text, max_seq_len_override)
    }

    #[inline]
    pub fn engram_n_hash_cols(&self) -> usize {
        self.engram_max_ngram_size.saturating_sub(1) * self.engram_n_heads
    }

    #[inline]
    pub fn compress_ratio(&self, layer_id: usize) -> usize {
        self.compress_ratios.get(layer_id).copied().unwrap_or(0)
    }
}

// ============================================================================
// Pure-Math Helpers (Key Normalization, YaRN RoPE, Multi-Token Window, CED)
// ============================================================================

/// Exact match to `model_dsv41.py::_normalize_spark_key`.
pub fn normalize_spark_key(key: &str) -> String {
    let mut k = key.strip_prefix("model.").unwrap_or(key).to_string();
    if k == "embed_tokens.weight" || k.starts_with("embed_tokens.") {
        k = format!("embed.{}", &k["embed_tokens.".len()..]);
    } else if k == "lm_head.weight" || k.starts_with("lm_head.") {
        k = format!("head.{}", &k["lm_head.".len()..]);
    }
    if k.contains(".markov_head.markov_w1.") {
        k = k.replace(".markov_head.markov_w1.", ".markov_head.embed.");
    }
    if k.contains(".markov_head.markov_w2.") {
        k = k.replace(".markov_head.markov_w2.", ".markov_head.head.");
    }
    k
}

/// Exact match to `model_dsv41.py::precompute_rope_cos_sin` (`[seqlen, dim/2]` f32).
pub fn precompute_rope_cos_sin(
    dim: usize,
    seqlen: usize,
    original_seq_len: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = dim / 2;
    let mut freqs: Vec<f64> = (0..half)
        .map(|i| 1.0 / base.powf(2.0 * (i as f64) / (dim as f64)))
        .collect();

    if original_seq_len > 0 {
        let corrected_dim = |rotations: f64| -> f64 {
            (dim as f64)
                * ((original_seq_len as f64) / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = (corrected_dim(beta_fast).floor() as i64).max(0) as f64;
        let high = (corrected_dim(beta_slow).ceil() as i64).min((dim - 1) as i64) as f64;
        let denom = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = (((i as f64) - low) / denom).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let freqs_f32: Vec<f32> = freqs.iter().map(|&f| f as f32).collect();
    let mut cos_tbl = vec![0.0f32; seqlen * half];
    let mut sin_tbl = vec![0.0f32; seqlen * half];
    for pos in 0..seqlen {
        let pf = pos as f32;
        let row = pos * half;
        for i in 0..half {
            let ang = pf * freqs_f32[i];
            cos_tbl[row + i] = ang.cos();
            sin_tbl[row + i] = ang.sin();
        }
    }
    (cos_tbl, sin_tbl)
}

/// Build exact causal `window_topk_idxs[T, window_size]` for `start_pos > 0, T > 1`, where
/// `kv_win[0..window_size]` holds unmodified pre-step ring slots (`p % window_size` for `p < start_pos`)
/// and `kv_win[window_size..window_size+T]` holds the new tokens (`start_pos..start_pos+T`).
/// Positions `< min_win_pos` are masked out (`-1`), e.g. for `L21..39` during CED prefill tail.
pub fn build_window_topk_multi(
    start_pos: usize,
    n_tok: usize,
    window_size: usize,
    min_win_pos: usize,
) -> Vec<i32> {
    let mut out = vec![-1i32; n_tok * window_size];
    for t in 0..n_tok {
        let pos = start_pos + t;
        let oldest = (pos + 1).saturating_sub(window_size).max(min_win_pos);
        let row = &mut out[t * window_size..(t + 1) * window_size];
        let mut col = 0usize;
        for p in oldest..=pos {
            row[col] = if p < start_pos {
                (p % window_size) as i32
            } else {
                (window_size + (p - start_pos)) as i32
            };
            col += 1;
        }
    }
    out
}

/// Build `DSpark` bidirectional draft `topk_idxs[block_size, n_hist + block_size]` matching
/// `model_dsv41.py::get_dspark_topk_idxs`.
pub fn build_dspark_topk_idxs(
    window_size: usize,
    block_size: usize,
    n_hist_tokens: usize,
) -> (Vec<i32>, usize) {
    let n_hist = window_size.min(n_hist_tokens);
    let k = n_hist + block_size;
    let mut row = Vec::with_capacity(k);
    for i in 0..n_hist {
        row.push(i as i32);
    }
    for j in 0..block_size {
        row.push((window_size + j) as i32);
    }
    let mut out = Vec::with_capacity(block_size * k);
    for _ in 0..block_size {
        out.extend_from_slice(&row);
    }
    (out, k)
}

/// One prefill chunk descriptor: `(start_pos, len, max_layer_exclusive, is_last_chunk)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillChunk {
    pub start_pos: usize,
    pub len: usize,
    pub max_layer_exclusive: usize,
    pub is_last_chunk: bool,
}

/// Plan chunked prefill (`chunk <= MAX_BATCH_T`) with optional CED prefill cutoff
/// (`!no_ced && seqlen > window_size`: layers `0..=20` on `0..seqlen-window_size`,
/// then full `0..n_layers` on the last `window_size` tokens).
pub fn plan_ced_prefill_chunks(
    seqlen: usize,
    n_layers: usize,
    window_size: usize,
    ced_cutoff_layer: usize,
    no_ced: bool,
    max_chunk: usize,
) -> Vec<PrefillChunk> {
    let max_c = max_chunk.max(1);
    let mut chunks = Vec::new();
    if seqlen == 0 {
        return chunks;
    }
    let split = if !no_ced && seqlen > window_size {
        seqlen - window_size
    } else {
        0
    };
    let mut pos = 0usize;
    while pos < split {
        let len = (split - pos).min(max_c);
        chunks.push(PrefillChunk {
            start_pos: pos,
            len,
            max_layer_exclusive: (ced_cutoff_layer + 1).min(n_layers),
            is_last_chunk: false,
        });
        pos += len;
    }
    while pos < seqlen {
        let len = (seqlen - pos).min(max_c);
        chunks.push(PrefillChunk {
            start_pos: pos,
            len,
            max_layer_exclusive: n_layers,
            is_last_chunk: pos + len == seqlen,
        });
        pos += len;
    }
    chunks
}

/// Exact greedy speculative verification over target argmax predictions `target_preds[0..=draft.len()]`.
/// Returns `(accepted_tokens_including_bonus, n_committed_inputs)` where `n_committed_inputs` is
/// the number of input tokens (`1..=1+draft.len()`) whose KV state should be committed!
pub fn verify_spec_tokens(draft_ids: &[u32], target_preds: &[u32]) -> (Vec<u32>, usize) {
    debug_assert_eq!(target_preds.len(), draft_ids.len() + 1);
    let mut accepted = Vec::with_capacity(draft_ids.len() + 1);
    for (i, &d) in draft_ids.iter().enumerate() {
        let t = target_preds[i];
        accepted.push(t);
        if t != d {
            // Mismatch at draft[i]: commit inputs [0..=i] (i + 1 inputs), next cur_tok is `t`!
            return (accepted, i + 1);
        }
    }
    // All draft tokens matched! Also accept bonus token target_preds[draft_ids.len()].
    accepted.push(target_preds[draft_ids.len()]);
    (accepted, draft_ids.len() + 1)
}

/// Topological draft tree for speculative tree verification (`node 0` = root `cur_tok`,
/// `nodes 0..spine_len` = primary greedy spine, `nodes spine_len..T` = branch nodes with `parents[m] < m`).
#[derive(Debug, Clone)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<usize>,
    pub spine_len: usize,
}

impl DraftTree {
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn has_branches(&self) -> bool {
        self.tokens.len() > self.spine_len
    }

    /// Lowest ancestor on the primary spine (`0..self.spine_len`) for node `m`.
    #[inline]
    pub fn spine_ancestor(&self, mut m: usize) -> usize {
        while m >= self.spine_len {
            let p = self.parents[m];
            if p < 0 {
                return 0;
            }
            m = p as usize;
        }
        m
    }
}

/// Build `[n_nodes, window_size]` sliding-window `topk_idxs` for arbitrary topological `DraftTree`
/// (`parents[m] < m`, `depths[0] == 0`): each node `m` attends ONLY to committed `window_kv`
/// (`[max(min_valid_pos, pos_m + 1 - window_size) .. start_pos]`) plus its OWN ancestor chain in `staged_kv`!
pub fn build_window_topk_tree(
    start_pos: usize,
    parents: &[i32],
    depths: &[usize],
    window_size: usize,
    min_valid_pos: usize,
) -> Vec<i32> {
    let n_nodes = parents.len();
    let mut out = vec![-1i32; n_nodes * window_size];
    let mut chain = Vec::with_capacity(MAX_BATCH_T);
    for m in 0..n_nodes {
        let pos_m = start_pos + depths[m];
        let win_start = (pos_m + 1).saturating_sub(window_size).max(min_valid_pos);
        let row = &mut out[m * window_size..(m + 1) * window_size];
        let mut col = 0usize;
        if win_start < start_pos {
            for p in win_start..start_pos {
                if col < window_size {
                    row[col] = (p % window_size) as i32;
                    col += 1;
                }
            }
        }
        chain.clear();
        let mut cur = m as i32;
        while cur >= 0 {
            chain.push(cur as usize);
            cur = parents[cur as usize];
        }
        for &u in chain.iter().rev() {
            if start_pos + depths[u] >= win_start && col < window_size {
                row[col] = (window_size + u) as i32;
                col += 1;
            }
        }
    }
    out
}

/// Exact greedy tree verification walking `tree` from root `0` following `target_preds[node]`.
/// Returns `(accepted_tokens_including_bonus, committed_node_indices)` with equal lengths (`>= 1`).
pub fn verify_spec_tree(tree: &DraftTree, target_preds: &[u32]) -> (Vec<u32>, Vec<usize>) {
    debug_assert_eq!(target_preds.len(), tree.len());
    let mut accepted = Vec::with_capacity(tree.len());
    let mut commit_nodes = Vec::with_capacity(tree.len());
    let mut cur = 0usize;
    commit_nodes.push(0);
    loop {
        let pred = target_preds[cur];
        accepted.push(pred);
        // Find child of `cur` matching exact target prediction `pred`
        let mut matched: Option<usize> = None;
        for ch in (cur + 1)..tree.len() {
            if tree.parents[ch] == cur as i32 && tree.tokens[ch] == pred {
                matched = Some(ch);
                break;
            }
        }
        match matched {
            Some(ch) => {
                commit_nodes.push(ch);
                cur = ch;
            }
            None => break,
        }
    }
    (accepted, commit_nodes)
}

// ============================================================================
// Zero-Mmap CPU Embedding Table (Resident Vec <= 128 MiB, else pread+FADV_RANDOM)
// ============================================================================

enum TableBacking {
    Resident(Vec<u8>),
    Pread { file: File, data_offset: u64 },
}

pub struct MmapTable {
    backing: TableBacking,
    pub dtype: String,
    pub vocab_size: usize,
    pub dim: usize,
}

unsafe impl Send for MmapTable {}
unsafe impl Sync for MmapTable {}

impl MmapTable {
    pub fn open_from_info(info: &SafetensorInfo) -> Result<Self, String> {
        if info.shape.len() != 2 {
            return Err(format!(
                "HostTable '{}' expects 2D shape, got {:?}",
                info.name, info.shape
            ));
        }
        let file = File::open(&info.shard_path)
            .map_err(|e| format!("open table shard {:?}: {}", info.shard_path, e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("stat table shard {:?}: {}", info.shard_path, e))?
            .len() as usize;
        let data_offset = info.abs_offset;
        if (data_offset as usize) + info.nbytes > file_len {
            return Err(format!(
                "HostTable '{}' range {}..{} exceeds file size {}",
                info.name,
                data_offset,
                (data_offset as usize) + info.nbytes,
                file_len
            ));
        }
        // Small tables (<= 128 MiB, e.g. 63 MiB markov_w1.weight) stay 100% resident in RAM (0 page faults!).
        // Large tables (e.g. 1.26 GiB embed.weight) use direct pread + POSIX_FADV_RANDOM (0 mmap bloat!).
        let backing = if info.nbytes <= 128 * 1024 * 1024 {
            let mut buf = vec![0u8; info.nbytes];
            file.read_exact_at(&mut buf, data_offset)
                .map_err(|e| format!("pread resident table '{}': {}", info.name, e))?;
            TableBacking::Resident(buf)
        } else {
            unsafe {
                let _ = posix_fadvise(
                    file.as_raw_fd(),
                    data_offset as i64,
                    info.nbytes as i64,
                    POSIX_FADV_RANDOM,
                );
            }
            TableBacking::Pread { file, data_offset }
        };
        Ok(Self {
            backing,
            dtype: info.dtype.clone(),
            vocab_size: info.shape[0],
            dim: info.shape[1],
        })
    }

    #[inline]
    fn elem_bytes(&self) -> Result<usize, String> {
        match self.dtype.as_str() {
            "BF16" | "F16" => Ok(2),
            "F32" => Ok(4),
            other => Err(format!("unsupported HostTable dtype '{}'", other)),
        }
    }

    #[inline]
    fn read_row<'a>(&'a self, idx: usize, row_bytes: usize, tmp: &'a mut [u8]) -> Result<&'a [u8], String> {
        match &self.backing {
            TableBacking::Resident(buf) => Ok(&buf[idx * row_bytes..(idx + 1) * row_bytes]),
            TableBacking::Pread { file, data_offset } => {
                file.read_exact_at(tmp, *data_offset + (idx as u64) * (row_bytes as u64))
                    .map_err(|e| format!("pread table row {}: {}", idx, e))?;
                Ok(tmp)
            }
        }
    }

    pub fn lookup_to_f16(&self, token_ids: &[u32], dst_u16: &mut [u16]) -> Result<(), String> {
        let eb = self.elem_bytes()?;
        let row_bytes = self.dim * eb;
        if dst_u16.len() < token_ids.len() * self.dim {
            return Err("HostTable::lookup_to_f16 destination buffer too small".to_string());
        }
        let mut tmp = match &self.backing {
            TableBacking::Resident(_) => Vec::new(),
            TableBacking::Pread { .. } => vec![0u8; row_bytes],
        };
        for (ti, &tid) in token_ids.iter().enumerate() {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                return Err(format!(
                    "token_id {} out of range (vocab_size={})",
                    tid, self.vocab_size
                ));
            }
            let src = self.read_row(idx, row_bytes, &mut tmp)?;
            let out = &mut dst_u16[ti * self.dim..(ti + 1) * self.dim];
            match self.dtype.as_str() {
                "BF16" => {
                    for i in 0..self.dim {
                        let bf = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                        out[i] = f32_to_f16_rn(bf16_to_f32(bf));
                    }
                }
                "F16" => {
                    for i in 0..self.dim {
                        out[i] = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                    }
                }
                "F32" => {
                    for i in 0..self.dim {
                        let f = f32::from_le_bytes([
                            src[i * 4],
                            src[i * 4 + 1],
                            src[i * 4 + 2],
                            src[i * 4 + 3],
                        ]);
                        out[i] = f32_to_f16_rn(f);
                    }
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    }

    pub fn lookup_to_f32(&self, token_ids: &[u32], dst_f32: &mut [f32]) -> Result<(), String> {
        let eb = self.elem_bytes()?;
        let row_bytes = self.dim * eb;
        if dst_f32.len() < token_ids.len() * self.dim {
            return Err("HostTable::lookup_to_f32 destination buffer too small".to_string());
        }
        let mut tmp = match &self.backing {
            TableBacking::Resident(_) => Vec::new(),
            TableBacking::Pread { .. } => vec![0u8; row_bytes],
        };
        for (ti, &tid) in token_ids.iter().enumerate() {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                return Err(format!(
                    "token_id {} out of range (vocab_size={})",
                    tid, self.vocab_size
                ));
            }
            let src = self.read_row(idx, row_bytes, &mut tmp)?;
            let out = &mut dst_f32[ti * self.dim..(ti + 1) * self.dim];
            match self.dtype.as_str() {
                "BF16" => {
                    for i in 0..self.dim {
                        let bf = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                        out[i] = bf16_to_f32(bf);
                    }
                }
                "F16" => {
                    for i in 0..self.dim {
                        let h = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                        out[i] = f16_to_f32_exact(h);
                    }
                }
                "F32" => {
                    for i in 0..self.dim {
                        out[i] = f32::from_le_bytes([
                            src[i * 4],
                            src[i * 4 + 1],
                            src[i * 4 + 2],
                            src[i * 4 + 3],
                        ]);
                    }
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    }
}

// ============================================================================
// GPU Weight Descriptors & Chunked `VramRebar` Arena Planner
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Exl3Weight {
    trellis_va: u64,
    suh_va: u64,
    svh_va: u64,
    k2: u8,
    out_features: usize,
    in_features: usize,
}

#[derive(Debug, Clone, Copy)]
enum LinearWeight {
    Exl3(Exl3Weight),
    DenseF16 {
        va: u64,
        out_features: usize,
        in_features: usize,
    },
    DenseF32 {
        va: u64,
        out_features: usize,
        in_features: usize,
    },
}

struct EngramWeights {
    wkv: LinearWeight,
    q_weight_va: u64, // f32[4, 5120]
    k_weight_va: u64, // f32[4, 5120]
}

struct CompressorWeights {
    wkv: LinearWeight,
    wgate: Option<LinearWeight>,
    norm_va: u64, // f16[512]
}

struct IndexerWeights {
    wq_b: LinearWeight,
    weights_proj_va: u64, // f16[32, 5120]
    wk: Option<LinearWeight>, // EXL3 or f16[128, 512]
    k_norm_va: Option<u64>, // f16[128]
}

struct SharedExpertWeights {
    w1: LinearWeight,
    w3: LinearWeight,
    w2: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
struct WoAGroupedTable {
    trellis_ptrs_va: u64,
    suh_ptrs_va: u64,
    svh_ptrs_va: u64,
}

struct BackboneLayerWeights {
    engram: Option<EngramWeights>,
    attn_norm_va: u64,
    ffn_norm_va: u64,
    hc_attn_fn_va: u64,
    hc_ffn_fn_va: u64,
    hc_attn_base_va: u64,
    hc_ffn_base_va: u64,
    hc_attn_scale_va: u64,
    hc_ffn_scale_va: u64,
    attn_sink_va: u64,
    wq_a: LinearWeight,
    q_norm_va: u64,
    wq_b: LinearWeight,
    wkv: LinearWeight,
    kv_norm_va: u64,
    wo_a_slices: Vec<LinearWeight>,
    wo_a_grouped: Option<WoAGroupedTable>,
    wo_b: LinearWeight,
    compressor: Option<CompressorWeights>,
    indexer: Option<IndexerWeights>,
    gate_w_va: u64,
    gate_bias_va: u64,
    shared_experts: SharedExpertWeights,
}

struct MtpLayerWeights {
    main_proj: Option<LinearWeight>,
    main_norm_va: Option<u64>,
    attn_norm_va: u64,
    ffn_norm_va: u64,
    hc_attn_fn_va: u64,
    hc_ffn_fn_va: u64,
    hc_attn_base_va: u64,
    hc_ffn_base_va: u64,
    hc_attn_scale_va: u64,
    hc_ffn_scale_va: u64,
    attn_sink_va: u64,
    wq_a: LinearWeight,
    q_norm_va: u64,
    wq_b: LinearWeight,
    wkv: LinearWeight,
    kv_norm_va: u64,
    wo_a_slices: Vec<LinearWeight>,
    wo_a_grouped: Option<WoAGroupedTable>,
    wo_b: LinearWeight,
    gate_w_va: u64,
    gate_bias_va: u64,
    shared_experts: SharedExpertWeights,
    final_norm_va: Option<u64>,
    markov_w2_va: Option<u64>,  // f16[vocab, 256]
    conf_proj_va: Option<u64>,  // f32[5376]
}

struct PlannedAlloc {
    raw_name: String,
    dst_dtype: &'static str,
    slab_idx: usize,
    byte_off: usize,
    dst_bytes: usize,
}

struct VramSlabPlanner {
    slab_sizes: Vec<usize>,
    allocs: Vec<PlannedAlloc>,
}

impl VramSlabPlanner {
    fn new() -> Self {
        Self {
            slab_sizes: Vec::new(),
            allocs: Vec::new(),
        }
    }

    fn reserve(&mut self, info: &SafetensorInfo, dst_dtype: &'static str) -> Result<usize, String> {
        let numel: usize = info.shape.iter().product();
        let dst_bytes = match dst_dtype {
            "RAW" => info.nbytes,
            "F16" => numel * 2,
            "F32" => numel * 4,
            other => return Err(format!("unsupported dst_dtype '{}'", other)),
        };
        let aligned_len = align_up(dst_bytes.max(1), 256);

        let mut chosen = None;
        for (si, sz) in self.slab_sizes.iter_mut().enumerate() {
            if *sz + aligned_len <= VRAM_SLAB_BYTES {
                let off = *sz;
                *sz += aligned_len;
                chosen = Some((si, off));
                break;
            }
        }
        let (slab_idx, byte_off) = match chosen {
            Some(pair) => pair,
            None => {
                let si = self.slab_sizes.len();
                self.slab_sizes.push(aligned_len);
                (si, 0)
            }
        };

        let id = self.allocs.len();
        self.allocs.push(PlannedAlloc {
            raw_name: info.name.clone(),
            dst_dtype,
            slab_idx,
            byte_off,
            dst_bytes,
        });
        Ok(id)
    }

    fn total_bytes(&self) -> usize {
        self.slab_sizes.iter().sum()
    }

    fn materialize(
        self,
        runner: &Dsv41Runner,
        store: &SafetensorsStore,
    ) -> Result<(Vec<KfdBuffer>, Vec<u64>), String> {
        let mut slabs = Vec::with_capacity(self.slab_sizes.len());
        for &sz in &self.slab_sizes {
            slabs.push(runner.alloc_vram_rebar(0, sz.max(4096))?);
        }

        let mut jobs = Vec::with_capacity(self.allocs.len());
        let mut vas = Vec::with_capacity(self.allocs.len());
        for a in &self.allocs {
            let slab = &slabs[a.slab_idx];
            let cpu_base = slab
                .cpu_ptr
                .ok_or_else(|| "VramRebar slab missing cpu_ptr".to_string())?;
            let dst_ptr = unsafe { cpu_base.add(a.byte_off) };
            let va = slab.va + a.byte_off as u64;
            vas.push(va);

            let dst_dt_opt = if a.dst_dtype == "RAW" {
                None
            } else {
                Some(a.dst_dtype.to_string())
            };
            jobs.push(SafetensorLoadJob {
                tensors: vec![a.raw_name.clone()],
                shard: None,
                byte_offset: 0,
                nbytes: 0,
                src_dtype: None,
                dst_dtype: dst_dt_opt,
                transform: "none".to_string(),
                dst_ptr,
                dst_size: a.dst_bytes,
                is_vram_rebar: true,
            });
        }

        let loader = ParallelSafetensorsLoader::new(store, 8)?;
        unsafe {
            loader.load_jobs(store, &jobs)?;
        }
        wc_sfence();
        Ok((slabs, vas))
    }
}

// ============================================================================
// KV Cache & Scratch Buffers
// ============================================================================

struct BackboneLayerCache {
    /// `[window_size + MAX_BATCH_T, head_dim]` f16: rows `0..128` = canonical ring,
    /// rows `128..128+T` = non-destructive multi-token staging for `T > 1`.
    win_kv: KfdBuffer,
    /// Only on `kv_source_layers` (`2,8,14,20`): `[max_seq_len / ratio, head_dim]` f16.
    comp_kv: Option<KfdBuffer>,
    /// Only on `kv_source_layers` (`2,8,14,20`): `[max_seq_len / ratio, index_head_dim]` f16.
    index_k: Option<KfdBuffer>,
    /// Only on `ratio == 2` (`2,8,14`): `[2, head_dim]` f32 each.
    comp_kv_state: Option<KfdBuffer>,
    comp_score_state: Option<KfdBuffer>,
    /// Only on `ratio == 2` (`2,8,14`): `[MAX_BATCH_T, head_dim]` f32 stashed during spec verify for exact rollback!
    spec_comp_kv_in: Option<KfdBuffer>,
    spec_comp_score_in: Option<KfdBuffer>,
    /// Pre-step backup of `comp_kv_state`/`comp_score_state` (`ratio == 2`) for exact tree-branch commit!
    spec_prev_kv_state: Option<KfdBuffer>,
    spec_prev_score_state: Option<KfdBuffer>,
    /// Only on `is_kv && ratio == 1` (`L20`): `[MAX_BATCH_T, head_dim]` f16 pre-RoPE latent for exact tree-branch commit!
    spec_latent_r1: Option<KfdBuffer>,
}

/// Compact (~5.4 MiB) CSA2 + MTP + Engram prefix KV snapshot for 100% bit-exact multi-turn prefix reuse.
struct PrefixKvSnapshot {
    prompt_ids: Vec<u32>,
    ced_split: usize,
    buf: KfdBuffer,
    win_kv_bytes: usize,
    mtp_win_bytes: usize,
}

struct ScratchBuffers {
    // Host-coherent shared buffers (CPU <-> AMD:0 <-> AMD:1)
    tok_emb: KfdBuffer,          // f16[16, 5120]
    pos_ids: KfdBuffer,          // i32[16]
    comp_pos_r2: KfdBuffer,      // i32[16]
    comp_pos_r1: KfdBuffer,      // i32[16]
    win_topk_cpu: KfdBuffer,     // i32[16, 128]
    win_topk_ced_cpu: KfdBuffer, // i32[16, 128] (masked for p < ced_split on L21..39)
    comp_topk_r2: KfdBuffer,     // i32[16, 512]
    comp_topk_r1: KfdBuffer,     // i32[16, 512]
    engram_l1: KfdBuffer,        // f16[16, 6144]
    engram_l14: KfdBuffer,       // f16[16, 6144]
    moe_x_shared: KfdBuffer,     // f16[16, 5120]
    router_idx_shared: KfdBuffer,// i32[16 * 6]
    router_w_shared: KfdBuffer,  // f32[16 * 6]
    g0_blob_ptrs: KfdBuffer,     // u64[96]
    g0_metas: KfdBuffer,         // ExpertIndexEntry[96] (6144 B)
    g0_grp_off: KfdBuffer,       // i32[96]
    g0_grp_cnt: KfdBuffer,       // i32[96]
    g0_tok_idx: KfdBuffer,       // i32[96]
    g0_slot_w: KfdBuffer,        // f32[96]
    g0_tok_slot_map: KfdBuffer,  // i32[96]
    g1_blob_ptrs: KfdBuffer,     // u64[96]
    g1_metas: KfdBuffer,         // ExpertIndexEntry[96]
    g1_grp_off: KfdBuffer,       // i32[96]
    g1_grp_cnt: KfdBuffer,       // i32[96]
    g1_tok_idx: KfdBuffer,       // i32[96]
    g1_slot_w: KfdBuffer,        // f32[96]
    g1_tok_slot_map: KfdBuffer,  // i32[96]
    g1_t2_blob_ptrs: KfdBuffer,  // u64[96] (ping-pong metadata for zero-wait AMD:1 T2 queue chaining!)
    g1_t2_metas: KfdBuffer,      // ExpertIndexEntry[96]
    g1_t2_grp_off: KfdBuffer,    // i32[96]
    g1_t2_grp_cnt: KfdBuffer,    // i32[96]
    g1_t2_tok_idx: KfdBuffer,    // i32[96]
    g1_t2_slot_w: KfdBuffer,     // f32[96]
    g1_t2_tok_slot_map: KfdBuffer, // i32[96]
    g1_mid: KfdBuffer,           // f16[96, 2304]
    g1_slot_out: KfdBuffer,      // f32[96, 5120]
    g1_out: KfdBuffer,           // f32[16, 5120]
    g1_t2_out: KfdBuffer,        // f32[16, 5120] (overlapped Tier-2 bounce output when Tier-1 runs during NVMe!)
    argmax_out: KfdBuffer,       // i32[16]
    // T=1 isolated shadow scratch for Exact Causal 1-Layer-Ahead `t0` NVMe prefetch (~72 KiB VRAM)
    pipe_h0: KfdBuffer,          // f16[1, 4, 5120]
    pipe_pre_a: KfdBuffer,       // f32[1, 4]
    pipe_pre_b: KfdBuffer,       // f32[1, 4]
    pipe_mixes: KfdBuffer,       // f32[1, 24]
    pipe_post_w: KfdBuffer,      // f32[1, 4]
    pipe_comb_w: KfdBuffer,      // f32[1, 16]
    pipe_x_sub: KfdBuffer,       // f16[1, 5120]
    pipe_x_norm: KfdBuffer,      // f16[1, 5120]
    pipe_ffn0_f32: KfdBuffer,    // f32[1, 5120]
    pipe_ffn0: KfdBuffer,        // f16[1, 5120]
    pipe_rtr_idx: KfdBuffer,     // i32[6]
    pipe_rtr_w: KfdBuffer,       // f32[6]
    // DSpark host-coherent buffers
    dspark_pos_ids: KfdBuffer,   // i32[16]
    dspark_topk_idxs: KfdBuffer, // i32[5, 133]
    dspark_markov_emb: KfdBuffer,// f32[5, 256]
    dspark_conf_out: KfdBuffer,  // f32[5]

    // AMD:0 VRAM buffers
    zeros_vram: KfdBuffer,       // f16[256, 5120] zero buffer for compute-queue VRAM->GTT copy
    h_buf: KfdBuffer,            // f16[16, 4, 5120]
    pre_mix_a: KfdBuffer,        // f32[16, 4]
    pre_mix_b: KfdBuffer,        // f32[16, 4]
    hc_mixes: KfdBuffer,         // f32[16, 24]
    hc_post_w: KfdBuffer,        // f32[16, 4]
    hc_comb_w: KfdBuffer,        // f32[16, 16]
    x_sub: KfdBuffer,            // f16[16, 5120]
    x_norm: KfdBuffer,           // f16[16, 5120]
    x_rot: KfdBuffer,            // f16[16, 15360] (covers mtp.0.main_proj in=15360!)
    engram_kv: KfdBuffer,        // f16[16, 5 * 5120]
    qr_raw: KfdBuffer,           // f16[16, 1280]
    qr: KfdBuffer,               // f16[16, 1280]
    q_buf: KfdBuffer,            // f16[16, 64, 512]
    kv_raw: KfdBuffer,           // f16[16, 512]
    kv_cur: KfdBuffer,           // f16[16, 512]
    win_topk_gpu: KfdBuffer,     // i32[16, 128]
    full_topk_idxs: KfdBuffer,   // i32[16, 640]
    comp_kv_in: KfdBuffer,       // f32[16, 512]
    comp_sc_in: KfdBuffer,       // f32[16, 512]
    latent_raw: KfdBuffer,       // f16[16, 512]
    latent_buf: KfdBuffer,       // f16[16, 512]
    idx_k_raw: KfdBuffer,        // f16[16, 128]
    idx_q: KfdBuffer,            // f16[16, 32, 128]
    idx_w: KfdBuffer,            // f32[16, 32]
    idx_scores: KfdBuffer,       // f32[16, max_seq_len]
    cand_mask: KfdBuffer,        // u8[16, max_seq_len]
    part_o: KfdBuffer,           // f32[6, 64, 4, 512]
    part_ml: KfdBuffer,          // f32[6, 64, 4, 2]
    attn_o: KfdBuffer,           // f16[16, 64, 512]
    attn_o_t: KfdBuffer,         // f16[8, 16, 4096]
    wo_a_out: KfdBuffer,         // f16[16, 8192]
    wo_a_out_t: KfdBuffer,       // f16[8, 16, 1024]
    sk_part: KfdBuffer,          // f32[4, 16, 8192] (Split-K EXL3 k2=10 partial buffer = 2.0 MiB!)
    attn_proj: KfdBuffer,        // f16[16, 5120]
    router_scores: KfdBuffer,    // f32[16, 384]
    router_biased: KfdBuffer,    // f32[16, 384]
    g0_mid: KfdBuffer,           // f16[96, 2304]
    g0_slot_out: KfdBuffer,      // f32[96, 5120]
    g0_out: KfdBuffer,           // f32[16, 5120]
    g0_t2_out: KfdBuffer,        // f32[16, 5120] (post-NVMe Tier-2 split on AMD:0!)
    se_gate: KfdBuffer,          // f16[16, 2304]
    se_up: KfdBuffer,            // f16[16, 2304]
    se_mid: KfdBuffer,           // f16[16, 2304]
    se_out: KfdBuffer,           // f16[16, 5120]
    ffn_out: KfdBuffer,          // f16[16, 5120]
    main_hidden: KfdBuffer,      // f16[16, 15360]
    tree_main_hidden: KfdBuffer, // f16[16, 15360] (gathered winning tree path for DSpark seed!)
    last_main_hidden: KfdBuffer, // f16[1, 15360]
    dspark_main_x: KfdBuffer,    // f16[16, 5120]
    dspark_main_kv: KfdBuffer,   // f16[16, 512]
    dspark_markov_logits: KfdBuffer, // f32[vocab]
    logits_f32: KfdBuffer,       // VramRebar f32[16, vocab] (CPU readable for NaN check!)
    argmax_part_val: KfdBuffer,  // f32[ceil(vocab/256)]
    argmax_part_idx: KfdBuffer,  // i32[ceil(vocab/256)]
}

// ============================================================================
// Public Load Options & Telemetry Structs
// ============================================================================

#[derive(Debug, Clone)]
pub struct EngineLoadOptions {
    pub aot_dir: PathBuf,
    pub model_dir: PathBuf,
    pub engram_dir: Option<PathBuf>,
    pub experts_bin: Option<PathBuf>,
    pub experts_idx: Option<PathBuf>,
    pub mirror_layer0: bool,
    pub max_seq_len: usize,
    pub vram_cache_mb: usize,
    pub ram_cache_mb: usize,
    pub cpu_cache_mb: usize,
    pub enable_dspark: bool,
    pub enable_sam: bool,
    pub enable_tree: bool,
    pub tree_max_nodes: usize,
    pub dspark_min_conf: f32,
    pub no_ced: bool,
    pub no_igpu: bool,
    pub enable_profile: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: 73501,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        // Uniform in [0.0, 1.0) with 24-bit mantissa precision
        ((self.next_u64() >> 40) as f32) * (1.0f32 / 16777216.0f32)
    }
}

/// Compute exact sparse probability distribution `softmax(logits / temperature)` with optional
/// nucleus `top_p` filtering (`(id, prob)` sorted by `id` when `top_p >= 1.0` or re-sorted by `id`
/// for O(log k) lookup during lossless speculative rejection sampling).
/// Skips entries with `(logit - max) / temperature < -20.0` (`exp(-20) = 2e-9 < f32 eps`).
fn sparse_probs_from_logits(logits: &[f32], temperature: f32, top_p: f32) -> (Vec<(u32, f32)>, usize) {
    let mut max_v = f32::NEG_INFINITY;
    let mut nan_cnt = 0usize;
    for &v in logits {
        if v.is_finite() {
            if v > max_v {
                max_v = v;
            }
        } else {
            nan_cnt += 1;
        }
    }
    if !max_v.is_finite() || logits.is_empty() {
        return (vec![(0, 1.0)], nan_cnt);
    }
    let inv_t = 1.0f32 / temperature.max(1e-6);
    let cutoff = max_v - 20.0f32 * temperature.max(1e-6);
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut sum = 0.0f64;
    for (idx, &v) in logits.iter().enumerate() {
        if v >= cutoff && v.is_finite() {
            let e = ((v - max_v) * inv_t).exp();
            if e > 0.0 {
                probs.push((idx as u32, e));
                sum += e as f64;
            }
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        return (vec![(0, 1.0)], nan_cnt);
    }
    let inv_sum = (1.0 / sum) as f32;
    for p in &mut probs {
        p.1 *= inv_sum;
    }
    if top_p > 0.0 && top_p < 1.0 {
        probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for (i, &(_, pr)) in probs.iter().enumerate() {
            cum += pr as f64;
            keep = i + 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let inv_c = (1.0 / cum.max(1e-30)) as f32;
        for p in &mut probs {
            p.1 *= inv_c;
        }
        probs.sort_unstable_by_key(|&(id, _)| id);
    }
    // `probs` is sorted by ascending `id` for O(log k) binary-search lookup!
    (probs, nan_cnt)
}

#[inline]
fn sparse_prob_lookup(sorted_probs: &[(u32, f32)], tok: u32) -> f32 {
    match sorted_probs.binary_search_by_key(&tok, |&(id, _)| id) {
        Ok(i) => sorted_probs[i].1,
        Err(_) => 0.0,
    }
}

#[inline]
fn sample_from_sparse(probs: &[(u32, f32)], u: f32) -> u32 {
    let mut cum = 0.0f64;
    let target = u as f64;
    for &(id, p) in probs {
        cum += p as f64;
        if cum > target {
            return id;
        }
    }
    probs.last().map(|&(id, _)| id).unwrap_or(0)
}

/// Exact Leviathan et al. residual distribution `norm(max(0, p - q))` for lossless speculative decoding.
fn sample_residual_sparse(p: &[(u32, f32)], q: &[(u32, f32)], u: f32) -> u32 {
    let mut res: Vec<(u32, f32)> = Vec::with_capacity(p.len());
    let mut sum = 0.0f64;
    for &(id, px) in p {
        let qx = sparse_prob_lookup(q, id);
        let d = px - qx;
        if d > 0.0 {
            res.push((id, d));
            sum += d as f64;
        }
    }
    if sum <= 1e-30 || res.is_empty() {
        return sample_from_sparse(p, u);
    }
    let target = (u as f64) * sum;
    let mut cum = 0.0f64;
    for &(id, r) in &res {
        cum += r as f64;
        if cum > target {
            return id;
        }
    }
    res.last().map(|&(id, _)| id).unwrap_or(0)
}

/// Exact residual distribution when draft is point-mass `q(d)=1` (e.g. SAM): `norm(p with p[d]=0)`.
fn sample_residual_point(p: &[(u32, f32)], rejected_tok: u32, u: f32) -> u32 {
    let mut sum = 0.0f64;
    for &(id, px) in p {
        if id != rejected_tok {
            sum += px as f64;
        }
    }
    if sum <= 1e-30 {
        return sample_from_sparse(p, u);
    }
    let target = (u as f64) * sum;
    let mut cum = 0.0f64;
    let mut last_id = 0u32;
    for &(id, px) in p {
        if id != rejected_tok {
            last_id = id;
            cum += px as f64;
            if cum > target {
                return id;
            }
        }
    }
    last_id
}

/// Optional per-stage latency breakdown (populated when `--profile` is enabled; MoE slot/group counts always populated).
#[derive(Debug, Default, Clone)]
pub struct ProfileStats {
    pub cpu_prep_ms: f64,
    pub engram_ms: f64,
    pub mhc_ms: f64,
    pub qkv_ms: f64,
    pub csa2_idx_attn_ms: f64,
    pub wo_ms: f64,
    pub router_ms: f64,
    pub shared_ms: f64,
    pub moe_t0_ms: f64,
    pub moe_t1_ms: f64,
    pub nvme_ms: f64,
    pub lm_head_ms: f64,
    pub mtp_dense_ms: f64,
    pub mtp_moe_ms: f64,
    pub mtp_lm_head_ms: f64,
    pub markov_ms: f64,
    pub moe_slots_t0: u64,
    pub moe_groups_t0: u64,
    pub moe_slots_t1: u64,
    pub moe_groups_t1: u64,
}

impl ProfileStats {
    pub fn add_assign(&mut self, o: &ProfileStats) {
        self.cpu_prep_ms += o.cpu_prep_ms;
        self.engram_ms += o.engram_ms;
        self.mhc_ms += o.mhc_ms;
        self.qkv_ms += o.qkv_ms;
        self.csa2_idx_attn_ms += o.csa2_idx_attn_ms;
        self.wo_ms += o.wo_ms;
        self.router_ms += o.router_ms;
        self.shared_ms += o.shared_ms;
        self.moe_t0_ms += o.moe_t0_ms;
        self.moe_t1_ms += o.moe_t1_ms;
        self.nvme_ms += o.nvme_ms;
        self.lm_head_ms += o.lm_head_ms;
        self.mtp_dense_ms += o.mtp_dense_ms;
        self.mtp_moe_ms += o.mtp_moe_ms;
        self.mtp_lm_head_ms += o.mtp_lm_head_ms;
        self.markov_ms += o.markov_ms;
        self.moe_slots_t0 += o.moe_slots_t0;
        self.moe_groups_t0 += o.moe_groups_t0;
        self.moe_slots_t1 += o.moe_slots_t1;
        self.moe_groups_t1 += o.moe_groups_t1;
    }
}

/// CPU-grouped MoE dispatch arrays for one GPU (`AMD:0` Tier-0 VRAM or `AMD:1` Tier-1/Tier-2 Host RAM).
#[derive(Debug, Clone)]
pub struct GroupedMoeSide {
    pub blob_ptrs: Vec<u64>,
    pub metas: Vec<ExpertIndexEntry>,
    pub grp_tok_off: Vec<i32>,
    pub grp_tok_cnt: Vec<i32>,
    pub slot_tok_idx: Vec<i32>,
    pub slot_w: Vec<f32>,
    pub tok_slot_map: Vec<i32>,
    pub max_grp_cnt: usize,
}

/// Split `resolved` into `(g0, g1_t1, g0_t2, g1_t2)`:
/// - `g0` (`Tier0Vram`) + `g1_t1` (`Tier1Ram`) launch IMMEDIATELY in parallel with NVMe `wait_layer`!
/// - `g0_t2` + `g1_t2` split `Tier2Bounce` experts across BOTH `AMD:0` (~40%) and `AMD:1` (~60%)
///   right after `wait_layer` finishes, eliminating the post-NVMe single-GPU bottleneck!
pub fn build_grouped_moe_sides_split_t2(
    resolved: &[crate::experts_idx::PlannedExpert],
    top_w: &[f32],
    n_tok: usize,
    top_k: usize,
    tier0_base_va: u64,
    host_base_va: u64,
    split_host_for_dual_gpu: bool,
) -> (GroupedMoeSide, GroupedMoeSide, GroupedMoeSide, GroupedMoeSide) {
    let n_slots = n_tok * top_k;
    debug_assert_eq!(resolved.len(), n_slots);
    debug_assert_eq!(top_w.len(), n_slots);

    let mut raw_g0: Vec<(usize, usize, usize, f32, u64, ExpertIndexEntry)> = Vec::new();
    let mut raw_t1: Vec<(usize, usize, usize, f32, u64, ExpertIndexEntry)> = Vec::new();
    let mut raw_t2: Vec<(usize, usize, usize, f32, u64, ExpertIndexEntry)> = Vec::new();
    for s in 0..n_slots {
        if top_w[s] == 0.0 {
            continue;
        }
        let tok = s / top_k;
        let k = s % top_k;
        let pe = &resolved[s];
        match pe.tier {
            ResidentTier::Tier0Vram => {
                raw_g0.push((
                    pe.exp_id,
                    tok,
                    k,
                    top_w[s],
                    tier0_base_va + pe.byte_offset as u64,
                    pe.entry,
                ));
            }
            ResidentTier::Tier1Ram => {
                raw_t1.push((
                    pe.exp_id,
                    tok,
                    k,
                    top_w[s],
                    host_base_va + pe.byte_offset as u64,
                    pe.entry,
                ));
            }
            ResidentTier::Tier2Bounce => {
                raw_t2.push((
                    pe.exp_id,
                    tok,
                    k,
                    top_w[s],
                    host_base_va + pe.byte_offset as u64,
                    pe.entry,
                ));
            }
        }
    }

    // Balance post-NVMe Tier-2 experts across AMD:0 (~40% over PCIe) + AMD:1 (~60% over DDR5)
    // since AMD:0 is 100% idle as soon as `wait_layer` returns!
    let mut raw_g0_t2: Vec<(usize, usize, usize, f32, u64, ExpertIndexEntry)> = Vec::new();
    if split_host_for_dual_gpu && !raw_t2.is_empty() {
        let mut uniq_t2: Vec<usize> = raw_t2.iter().map(|x| x.0).collect();
        uniq_t2.sort_unstable();
        uniq_t2.dedup();
        if uniq_t2.len() >= 3 {
            // AMD:1 ~216 us/exp vs AMD:0 PCIe ~320 us/exp -> AMD:0 takes ~40%
            let n_g0 = ((uniq_t2.len() * 216) / (216 + 320)).max(1).min(uniq_t2.len() - 1);
            let split_set: Vec<usize> = uniq_t2[..n_g0].to_vec();
            let mut keep_t2 = Vec::with_capacity(raw_t2.len());
            for item in raw_t2 {
                if split_set.binary_search(&item.0).is_ok() {
                    raw_g0_t2.push(item);
                } else {
                    keep_t2.push(item);
                }
            }
            raw_t2 = keep_t2;
        }
    }

    let build_one = |mut items: Vec<(usize, usize, usize, f32, u64, ExpertIndexEntry)>| -> GroupedMoeSide {
        let n_act = items.len();
        let mut tok_slot_map = vec![-1i32; n_slots];
        if n_act == 0 {
            return GroupedMoeSide {
                blob_ptrs: Vec::new(),
                metas: Vec::new(),
                grp_tok_off: Vec::new(),
                grp_tok_cnt: Vec::new(),
                slot_tok_idx: Vec::new(),
                slot_w: Vec::new(),
                tok_slot_map,
                max_grp_cnt: 0,
            };
        }
        items.sort_unstable_by_key(|x| (x.0, x.1, x.2));

        let mut blob_ptrs = Vec::with_capacity(n_act);
        let mut metas = Vec::with_capacity(n_act);
        let mut grp_tok_off = Vec::with_capacity(n_act);
        let mut grp_tok_cnt = Vec::with_capacity(n_act);
        let mut slot_tok_idx = Vec::with_capacity(n_act);
        let mut slot_w = Vec::with_capacity(n_act);
        let mut max_grp_cnt = 0usize;

        let mut i = 0usize;
        while i < n_act {
            let eid = items[i].0;
            let mut j = i + 1;
            while j < n_act && items[j].0 == eid {
                j += 1;
            }
            let mut c = i;
            while c < j {
                let end = (c + MAX_MOE_GRP_CNT).min(j);
                let cnt = end - c;
                let off_s = slot_tok_idx.len();
                blob_ptrs.push(items[c].4);
                metas.push(items[c].5);
                grp_tok_off.push(off_s as i32);
                grp_tok_cnt.push(cnt as i32);
                if cnt > max_grp_cnt {
                    max_grp_cnt = cnt;
                }
                for item in &items[c..end] {
                    let out_slot = slot_tok_idx.len();
                    slot_tok_idx.push(item.1 as i32);
                    slot_w.push(item.3);
                    tok_slot_map[item.1 * top_k + item.2] = out_slot as i32;
                }
                c = end;
            }
            i = j;
        }
        GroupedMoeSide {
            blob_ptrs,
            metas,
            grp_tok_off,
            grp_tok_cnt,
            slot_tok_idx,
            slot_w,
            tok_slot_map,
            max_grp_cnt,
        }
    };

    (
        build_one(raw_g0),
        build_one(raw_t1),
        build_one(raw_g0_t2),
        build_one(raw_t2),
    )
}

/// Stateless read-only context passed into `run_moe_layer` to allow Exact Causal 1-Layer-Ahead
/// `t0` dense+router lookahead during `wait_layer` NVMe stalls (`lo_ring` prefetch for `L+1`).
#[derive(Clone, Copy)]
struct CausalLookaheadCtx {
    next_layer: usize,
    phys_next_layer: usize,
    cur_pre_va: u64,
    start_pos: usize,
    win_n: usize,
    win_k: usize,
    win_idxs_va: u64,
    shared_compress_kv_va: u64,
    shared_comp_topk: Option<(u64, usize)>,
}

/// Per-wave carried CSA2 compressed-KV / indexer state for Exact 2-Wave Causal `L`/`L+1` pipelining.
#[derive(Clone, Copy, Default)]
struct WaveAttnState {
    shared_compress_kv_va: u64,
    shared_index_k_va: u64,
    shared_comp_topk: Option<(u64, usize)>,
}

/// In-flight state of one wave (`Wave A = [0..m)` or `Wave B = [m..T)`) between MoE Phase 1
/// (`plan_layer` + `shared_experts + T0 + T1`) and MoE Phase 2 (`wait_layer` + `T2 + moe_merge_hc_post`).
struct WaveMoePending {
    layer: usize,
    phys_layer: usize,
    tok_off: usize,
    tok_n: usize,
    plan: Dsv41LayerPlan,
    n_g0_grps: usize,
    n_g1_grps: usize,
    g0_t2_opt: Option<GroupedMoeSide>,
    g1_t2_opt: Option<GroupedMoeSide>,
    g1_deferred: Option<GroupedMoeSide>,
    tok_g0: Option<SyncToken>,
    tok_g1: Option<SyncToken>,
}

/// Group `(tok, k)` routed assignments by unique expert ID per tier (`AMD:0` VRAM vs `AMD:1` Host RAM),
/// capping each group at `<= MAX_MOE_GRP_CNT` (16) slots so each unique expert's weights are read ONCE!
pub fn build_grouped_moe_sides(
    resolved: &[crate::experts_idx::PlannedExpert],
    top_w: &[f32],
    n_tok: usize,
    top_k: usize,
    tier0_base_va: u64,
    host_base_va: u64,
) -> (GroupedMoeSide, GroupedMoeSide) {
    build_grouped_moe_sides_ex(resolved, top_w, n_tok, top_k, tier0_base_va, host_base_va, false)
}

/// Batch-shared value-per-byte greedy weighted set cover for MoE NVMe reduction.
///
/// 1. Keeps all already-resident experts (`is_resident(eid)`) at zero NVMe cost.
/// 2. Keeps mandatory experts (`r < gate_rank` passing `gate_weight`, or sharply-peaked `rel_w >= peak_weight`).
/// 3. For any token whose kept router mass `< min_cov * W_t`, greedily selects the missing expert
///    maximizing `sum_{t in deficit} min(w[t,e], deficit_t) / blob_bytes(e)` across the ENTIRE batch
///    (so 1 small shared NVMe read satisfies multiple tokens instead of N separate big reads!).
/// 4. Drops all remaining cold tail misses (`exp_id = usize::MAX, top_w = 0.0`) and optionally
///    renormalizes each token's remaining weights to preserve exact router mass `W_t`.
#[allow(clippy::too_many_arguments)]
pub fn apply_batch_cache_gate<FR, FB>(
    exp_ids: &mut [usize],
    top_w: &mut [f32],
    n_tok: usize,
    top_k: usize,
    n_experts: usize,
    is_resident: FR,
    blob_bytes: FB,
    gate_rank: usize,
    gate_weight: f32,
    peak_weight: f32,
    min_cov: f32,
    renorm: bool,
) where
    FR: Fn(usize) -> bool,
    FB: Fn(usize) -> u32,
{
    apply_batch_cache_gate_surv(
        exp_ids,
        top_w,
        n_tok,
        top_k,
        n_experts,
        is_resident,
        blob_bytes,
        gate_rank,
        gate_weight,
        peak_weight,
        min_cov,
        renorm,
        &[],
    );
}

#[allow(clippy::too_many_arguments)]
pub fn apply_batch_cache_gate_surv<FR, FB>(
    exp_ids: &mut [usize],
    top_w: &mut [f32],
    n_tok: usize,
    top_k: usize,
    n_experts: usize,
    is_resident: FR,
    blob_bytes: FB,
    gate_rank: usize,
    gate_weight: f32,
    peak_weight: f32,
    min_cov: f32,
    renorm: bool,
    tok_surv: &[f32],
) where
    FR: Fn(usize) -> bool,
    FB: Fn(usize) -> u32,
{
    if n_tok == 0 || top_k == 0 || n_experts == 0 {
        return;
    }
    let mut w_sums = vec![0.0f32; n_tok];
    for t in 0..n_tok {
        let mut s = 0.0f32;
        for r in 0..top_k {
            s += top_w[t * top_k + r];
        }
        w_sums[t] = s.max(1e-9);
    }

    let mut kept_mask = vec![false; n_experts];
    // Pass 1: resident experts (free!) + mandatory rank/peak experts (weighted by speculative survival!)
    for t in 0..n_tok {
        let inv_w = 1.0 / w_sums[t];
        let surv = tok_surv.get(t).copied().unwrap_or(1.0).clamp(0.0, 1.0);
        for r in 0..top_k {
            let idx = t * top_k + r;
            let eid = exp_ids[idx];
            if eid >= n_experts {
                continue;
            }
            if kept_mask[eid] {
                continue;
            }
            let rel_w = top_w[idx] * inv_w;
            let pass_rank =
                r < gate_rank && (gate_weight <= 0.0 || rel_w >= gate_weight || r == 0);
            let pass_peak = peak_weight > 0.0 && surv >= 0.50 && rel_w >= peak_weight;
            if is_resident(eid) || pass_rank || pass_peak {
                kept_mask[eid] = true;
            }
        }
    }

    // Pass 1b: Survival-weighted batch-shared value-per-byte greedy set cover for coverage floor `min_cov`.
    // Token 0 (surv=1.0) gets full `min_cov`; speculative tail tokens smoothly tighten down to `0.55*min_cov`
    // as cumulative survival drops, cutting wasted NVMe pulls on rejected draft tokens!
    if min_cov > 0.0 {
        let mut cov_w = vec![0.0f32; n_tok];
        let mut target_w = vec![0.0f32; n_tok];
        let mut deficit_toks: Vec<usize> = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            let mut cw = 0.0f32;
            for r in 0..top_k {
                let idx = t * top_k + r;
                let eid = exp_ids[idx];
                if eid < n_experts && kept_mask[eid] {
                    cw += top_w[idx];
                }
            }
            cov_w[t] = cw;
            let surv = tok_surv.get(t).copied().unwrap_or(1.0).clamp(0.0, 1.0);
            let eff_cov = if surv < 0.999 {
                min_cov * (0.55 + 0.45 * surv)
            } else {
                min_cov
            };
            let tw = eff_cov * w_sums[t];
            target_w[t] = tw;
            if cw + 1e-7 < tw {
                deficit_toks.push(t);
            }
        }

        if !deficit_toks.is_empty() {
            let mut gain = vec![0.0f32; n_experts];
            let mut touched: Vec<usize> = Vec::with_capacity(n_experts.min(deficit_toks.len() * top_k));
            while !deficit_toks.is_empty() {
                touched.clear();
                for &t in &deficit_toks {
                    let def = (target_w[t] - cov_w[t]).max(0.0);
                    if def <= 1e-7 {
                        continue;
                    }
                    let surv = tok_surv.get(t).copied().unwrap_or(1.0).clamp(0.1, 1.0);
                    for r in 0..top_k {
                        let idx = t * top_k + r;
                        let eid = exp_ids[idx];
                        if eid < n_experts && !kept_mask[eid] {
                            let g = surv * top_w[idx].min(def);
                            if g > 0.0 {
                                if gain[eid] == 0.0 {
                                    touched.push(eid);
                                }
                                gain[eid] += g;
                            }
                        }
                    }
                }
                if touched.is_empty() {
                    break;
                }
                let mut best_eid = usize::MAX;
                let mut best_score = -1.0f32;
                for &eid in &touched {
                    let b = blob_bytes(eid).max(1) as f32;
                    let sc = gain[eid] / b;
                    if sc > best_score {
                        best_score = sc;
                        best_eid = eid;
                    }
                    gain[eid] = 0.0;
                }
                if best_eid == usize::MAX {
                    break;
                }
                kept_mask[best_eid] = true;
                let mut next_def = Vec::with_capacity(deficit_toks.len());
                for &t in &deficit_toks {
                    for r in 0..top_k {
                        let idx = t * top_k + r;
                        if exp_ids[idx] == best_eid {
                            cov_w[t] += top_w[idx];
                        }
                    }
                    if cov_w[t] + 1e-7 < target_w[t] {
                        next_def.push(t);
                    }
                }
                deficit_toks = next_def;
            }
        }
    }

    // Pass 2: drop un-kept cold tail misses & renormalize surviving router weights
    for t in 0..n_tok {
        let mut kept_w = 0.0f32;
        let mut dropped_any = false;
        for r in 0..top_k {
            let idx = t * top_k + r;
            let eid = exp_ids[idx];
            if eid < n_experts && kept_mask[eid] {
                kept_w += top_w[idx];
            } else {
                exp_ids[idx] = usize::MAX;
                top_w[idx] = 0.0;
                dropped_any = true;
            }
        }
        if renorm && dropped_any && kept_w > 1e-6 {
            let scale = w_sums[t] / kept_w;
            for r in 0..top_k {
                let idx = t * top_k + r;
                if top_w[idx] > 0.0 {
                    top_w[idx] *= scale;
                }
            }
        }
    }
}

pub fn build_grouped_moe_sides_ex(
    resolved: &[crate::experts_idx::PlannedExpert],
    top_w: &[f32],
    n_tok: usize,
    top_k: usize,
    tier0_base_va: u64,
    host_base_va: u64,
    split_host_for_dual_gpu: bool,
) -> (GroupedMoeSide, GroupedMoeSide) {
    let n_slots = n_tok * top_k;
    debug_assert_eq!(resolved.len(), n_slots);
    debug_assert_eq!(top_w.len(), n_slots);

    // (exp_id, tok, k, weight, blob_va, entry, is_tier1_ram)
    let mut raw_g0: Vec<(usize, usize, usize, f32, u64, ExpertIndexEntry)> = Vec::new();
    let mut raw_g1: Vec<(usize, usize, usize, f32, u64, ExpertIndexEntry, bool)> = Vec::new();
    for s in 0..n_slots {
        if top_w[s] == 0.0 {
            continue;
        }
        let tok = s / top_k;
        let k = s % top_k;
        let pe = &resolved[s];
        match pe.tier {
            ResidentTier::Tier0Vram => {
                raw_g0.push((
                    pe.exp_id,
                    tok,
                    k,
                    top_w[s],
                    tier0_base_va + pe.byte_offset as u64,
                    pe.entry,
                ));
            }
            ResidentTier::Tier1Ram => {
                raw_g1.push((
                    pe.exp_id,
                    tok,
                    k,
                    top_w[s],
                    host_base_va + pe.byte_offset as u64,
                    pe.entry,
                    true,
                ));
            }
            ResidentTier::Tier2Bounce => {
                raw_g1.push((
                    pe.exp_id,
                    tok,
                    k,
                    top_w[s],
                    host_base_va + pe.byte_offset as u64,
                    pe.entry,
                    false,
                ));
            }
        }
    }

    // Dual-GPU load balancing: spill ONLY already-resident `Tier1Ram` experts (NEVER `Tier2Bounce`,
    // which are still streaming from NVMe!) onto `AMD:0` whenever `AMD:1` would finish after `AMD:0`!
    if split_host_for_dual_gpu && !raw_g1.is_empty() {
        let mut uniq_t1: Vec<usize> = raw_g1.iter().filter(|x| x.6).map(|x| x.0).collect();
        uniq_t1.sort_unstable();
        uniq_t1.dedup();
        let mut uniq_t2: Vec<usize> = raw_g1.iter().filter(|x| !x.6).map(|x| x.0).collect();
        uniq_t2.sort_unstable();
        uniq_t2.dedup();

        let n_spill = if raw_g0.is_empty() {
            if uniq_t1.len() >= 3 {
                uniq_t1.len() / 3
            } else {
                0
            }
        } else {
            let mut uniq_g0: Vec<usize> = raw_g0.iter().map(|x| x.0).collect();
            uniq_g0.sort_unstable();
            uniq_g0.dedup();
            // Cost model calibrated on live np silicon (us):
            //   AMD:0 = 90*u0 + 280 (shared); AMD:1 = 212*(u1+u2); PCIe spill cost on AMD:0 = 360/exp
            let g0_us = uniq_g0.len() * 90 + 280;
            let g1_us = (uniq_t1.len() + uniq_t2.len()) * 212;
            if g1_us > g0_us + 360 {
                ((g1_us - g0_us) / (212 + 360)).min(uniq_t1.len())
            } else {
                0
            }
        };

        if n_spill > 0 {
            let spill_set: Vec<usize> = uniq_t1[..n_spill].to_vec();
            let mut keep_g1 = Vec::with_capacity(raw_g1.len());
            for (eid, tok, k, w, va, entry, is_t1) in raw_g1 {
                if is_t1 && spill_set.binary_search(&eid).is_ok() {
                    raw_g0.push((eid, tok, k, w, va, entry));
                } else {
                    keep_g1.push((eid, tok, k, w, va, entry, is_t1));
                }
            }
            raw_g1 = keep_g1;
        }
    }
    let raw_g1_clean: Vec<(usize, usize, usize, f32, u64, ExpertIndexEntry)> = raw_g1
        .into_iter()
        .map(|(e, t, k, w, va, ent, _)| (e, t, k, w, va, ent))
        .collect();

    let build_one = |mut items: Vec<(usize, usize, usize, f32, u64, ExpertIndexEntry)>| -> GroupedMoeSide {
        let n_act = items.len();
        let mut tok_slot_map = vec![-1i32; n_slots];
        if n_act == 0 {
            return GroupedMoeSide {
                blob_ptrs: Vec::new(),
                metas: Vec::new(),
                grp_tok_off: Vec::new(),
                grp_tok_cnt: Vec::new(),
                slot_tok_idx: Vec::new(),
                slot_w: Vec::new(),
                tok_slot_map,
                max_grp_cnt: 0,
            };
        }
        items.sort_unstable_by_key(|x| (x.0, x.1, x.2));

        let mut blob_ptrs = Vec::with_capacity(n_act);
        let mut metas = Vec::with_capacity(n_act);
        let mut grp_tok_off = Vec::with_capacity(n_act);
        let mut grp_tok_cnt = Vec::with_capacity(n_act);
        let mut slot_tok_idx = Vec::with_capacity(n_act);
        let mut slot_w = Vec::with_capacity(n_act);
        let mut max_grp_cnt = 0usize;

        let mut i = 0usize;
        while i < n_act {
            let eid = items[i].0;
            let mut j = i + 1;
            while j < n_act && items[j].0 == eid {
                j += 1;
            }
            let mut p = i;
            while p < j {
                let end = (p + MAX_MOE_GRP_CNT).min(j);
                let cnt = end - p;
                let off = slot_tok_idx.len() as i32;
                blob_ptrs.push(items[p].4);
                metas.push(items[p].5);
                grp_tok_off.push(off);
                grp_tok_cnt.push(cnt as i32);
                max_grp_cnt = max_grp_cnt.max(cnt);
                for it in &items[p..end] {
                    let s_idx = slot_tok_idx.len() as i32;
                    slot_tok_idx.push(it.1 as i32);
                    slot_w.push(it.3);
                    tok_slot_map[it.1 * top_k + it.2] = s_idx;
                }
                p = end;
            }
            i = j;
        }

        GroupedMoeSide {
            blob_ptrs,
            metas,
            grp_tok_off,
            grp_tok_cnt,
            slot_tok_idx,
            slot_w,
            tok_slot_map,
            max_grp_cnt,
        }
    };

    (build_one(raw_g0), build_one(raw_g1_clean))
}

#[derive(Debug, Default, Clone)]
pub struct LoadSummary {
    pub load_secs: f64,
    pub exl3_mats: usize,
    pub native_tensors: usize,
    pub gpu_weight_bytes: usize,
    pub vram_cache_experts: usize,
    pub ram_cache_experts: usize,
    pub cpu_cache_experts: usize,
    pub vram_preloaded: usize,
    pub mtp_loaded: bool,
    pub mtp_preloaded: usize,
    pub engram_enabled: bool,
    pub has_igpu: bool,
    pub gpu0_arch: String,
    pub gpu1_arch: Option<String>,
}

#[derive(Debug, Default, Clone)]
pub struct ForwardResult {
    pub pred_tokens: Vec<u32>,
    pub total_ms: f64,
    pub dense_ms: f64,
    pub moe_ms: f64,
    pub nvme_ms: f64,
    pub engram_ms: f64,
    pub t0_hits: u64,
    pub t1_hits: u64,
    pub t15_hits: u64,
    pub t2_misses: u64,
    pub nan_inf: usize,
    pub profile: ProfileStats,
}

#[derive(Debug, Default, Clone)]
pub struct SpecStepResult {
    pub accepted_tokens: Vec<u32>,
    pub draft_len: usize,
    pub used_sam: bool,
    pub dspark_ms: f64,
    pub verify_ms: f64,
    pub dense_ms: f64,
    pub moe_ms: f64,
    pub nvme_ms: f64,
    pub t0_hits: u64,
    pub t1_hits: u64,
    pub t15_hits: u64,
    pub t2_misses: u64,
    pub nan_inf: usize,
    pub draft_conf: Vec<f32>,
    pub profile: ProfileStats,
}

// ============================================================================
// Main `Dsv41Engine`
// ============================================================================

pub struct Dsv41Engine {
    pub cfg: Dsv41Config,
    pub runner: Dsv41Runner,
    pub load_summary: LoadSummary,
    pub mirror_layer0: bool,
    pub no_ced: bool,
    pub enable_profile: bool,

    // Weight storage (kept alive for GPU VAs)
    _weight_slabs: Vec<KfdBuffer>,
    _wo_a_ptr_table: KfdBuffer,
    embed_mmap: MmapTable,
    markov_w1_mmap: Option<MmapTable>,
    final_norm_va: u64,
    lm_head: LinearWeight,
    backbone_layers: Vec<BackboneLayerWeights>,
    mtp_layers: Vec<MtpLayerWeights>,

    // RoPE tables on AMD:0
    rope_base_cos: KfdBuffer,
    rope_base_sin: KfdBuffer,
    rope_comp_cos: KfdBuffer,
    rope_comp_sin: KfdBuffer,

    // KV caches
    backbone_caches: Vec<BackboneLayerCache>,
    mtp_win_caches: Vec<KfdBuffer>,

    // 3-tier MoE caches + backing KFD arenas
    routed_tier0_buf: Option<KfdBuffer>,
    routed_host_buf: KfdBuffer,
    pub routed_cache: Dsv41MoECache,

    mtp_host_buf: Option<KfdBuffer>,
    pub mtp_cache: Option<Dsv41MoECache>,

    // Optional CP2 Engram
    engram_reader: Option<Cp2EngramReader>,
    ngram_state: Option<NgramHashState>,

    // Optional SAM speculative drafter
    pub sam: SuffixAutomatonDraft,
    pub enable_dspark: bool,
    pub enable_sam: bool,
    pub enable_tree: bool,
    pub tree_max_nodes: usize,
    pub dspark_min_conf: f32,

    // Scratch buffers
    scratch: ScratchBuffers,
    /// Pending asynchronous SDMA6 Tier-1 -> Tier-0 VRAM promotion `(sync_token, deferred_host_slots_to_free)`.
    pending_t0_sdma: Option<(crate::runner::SyncToken, Vec<(usize, u32)>)>,
    /// Sequence position cursor (`next_pos` after all committed tokens).
    pub cur_pos: usize,
    /// All committed token IDs so far (for SAM).
    pub history: Vec<i32>,
    /// CED prefill split position (`0` unless CED skipped `L21..39` on `0..ced_split`).
    ced_split: usize,
    /// Optional bit-exact CSA2 prefix KV snapshot for fast multi-turn Tau replay.
    prefix_snap: Option<PrefixKvSnapshot>,
    /// Per-token cumulative survival probabilities for current speculative verify batch (empty = all 1.0).
    cur_tok_surv: Vec<f32>,
    /// Official sampling config (`temperature=0.0` greedy, `temperature=1.0, top_p=1.0` official DeepSeek-V4.1) + PRNG.
    pub sampling: SamplingConfig,
    rng: SplitMix64,
    /// Draft distributions `q_i` captured during DSpark stochastic drafting for exact lossless rejection sampling.
    last_draft_qs: Vec<Vec<(u32, f32)>>,
}

impl Dsv41Engine {
    /// Load complete DeepSeek-V4.1-Flash-1214 engine from AOT bundle + One-DGX-Spark directory.
    pub fn load(opts: &EngineLoadOptions) -> Result<Self, String> {
        let t_load = Instant::now();

        let cfg = Dsv41Config::from_json_file(
            &opts.model_dir.join("config.json"),
            Some(opts.max_seq_len),
        )?;
        let manifest = AotManifest::load(&opts.aot_dir)?;
        let mut runner = Dsv41Runner::open_with_options(&manifest, !opts.no_igpu)?;

        // 1. Discover & index safetensors shards
        let mut shard_paths = Vec::new();
        shard_paths.push(opts.model_dir.join("native.safetensors"));
        for i in 0..=cfg.n_layers {
            shard_paths.push(opts.model_dir.join(format!("dense-{:02}.safetensors", i)));
        }
        let load_mtp = opts.enable_dspark
            && cfg.n_mtp_layers > 0
            && opts.model_dir.join("mtp-dense.safetensors").is_file()
            && opts.model_dir.join("mtp-native.safetensors").is_file();
        if load_mtp {
            shard_paths.push(opts.model_dir.join("mtp-native.safetensors"));
            shard_paths.push(opts.model_dir.join("mtp-dense.safetensors"));
        }

        let store = SafetensorsStore::open_files(&opts.model_dir, &shard_paths)?;
        let mut by_norm: HashMap<String, SafetensorInfo> = HashMap::with_capacity(store.tensors.len());
        for info in store.tensors.values() {
            let nk = normalize_spark_key(&info.name);
            by_norm.insert(nk, info.clone());
        }

        // 2. CPU-mmap embed.weight & optional markov_w1.weight (0 MiB VRAM!)
        let embed_info = by_norm
            .get("embed.weight")
            .ok_or_else(|| "missing embed.weight in safetensors".to_string())?;
        let embed_mmap = MmapTable::open_from_info(embed_info)?;

        let markov_w1_mmap = if load_mtp {
            let mk = format!("mtp.{}.markov_head.embed.weight", cfg.n_mtp_layers - 1);
            if let Some(info) = by_norm.get(&mk) {
                Some(MmapTable::open_from_info(info)?)
            } else {
                None
            }
        } else {
            None
        };

        // 3. Plan all GPU dense EXL3 + native tensor allocations into 512 MiB VramRebar slabs
        let mut planner = VramSlabPlanner::new();
        let mut exl3_count = 0usize;
        let mut native_count = 0usize;

        #[derive(Clone, Copy)]
        enum LinearPlan {
            Exl3 {
                tr_id: usize,
                suh_id: usize,
                svh_id: usize,
                k2: u8,
                out_f: usize,
                in_f: usize,
            },
            DenseF16 {
                id: usize,
                out_f: usize,
                in_f: usize,
            },
            DenseF32 {
                id: usize,
                out_f: usize,
                in_f: usize,
            },
        }

        let reserve_tensor = |planner: &mut VramSlabPlanner,
                              by_norm: &HashMap<String, SafetensorInfo>,
                              key: &str,
                              dst_dt: &'static str,
                              native_cnt: &mut usize|
         -> Result<usize, String> {
            let info = by_norm
                .get(key)
                .ok_or_else(|| format!("missing required tensor '{}'", key))?;
            *native_cnt += 1;
            planner.reserve(info, dst_dt)
        };

        let reserve_linear = |planner: &mut VramSlabPlanner,
                              by_norm: &HashMap<String, SafetensorInfo>,
                              prefix: &str,
                              dense_dt: &'static str,
                              exl3_cnt: &mut usize,
                              native_cnt: &mut usize|
         -> Result<LinearPlan, String> {
            let tr_k = format!("{}.trellis", prefix);
            if let Some(tr_info) = by_norm.get(&tr_k) {
                let suh_info = by_norm
                    .get(&format!("{}.suh", prefix))
                    .ok_or_else(|| format!("missing {}.suh", prefix))?;
                let svh_info = by_norm
                    .get(&format!("{}.svh", prefix))
                    .ok_or_else(|| format!("missing {}.svh", prefix))?;
                let in_f = suh_info.shape[0];
                let out_f = svh_info.shape[0];
                if tr_info.shape.len() != 3 || tr_info.shape[2] % 8 != 0 {
                    return Err(format!("bad trellis shape {:?} for {}", tr_info.shape, prefix));
                }
                let k2 = (tr_info.shape[2] / 8) as u8;
                let tr_id = planner.reserve(tr_info, "RAW")?;
                let suh_id = planner.reserve(suh_info, "F16")?;
                let svh_id = planner.reserve(svh_info, "F16")?;
                *exl3_cnt += 1;
                Ok(LinearPlan::Exl3 {
                    tr_id,
                    suh_id,
                    svh_id,
                    k2,
                    out_f,
                    in_f,
                })
            } else {
                let wk = format!("{}.weight", prefix);
                let info = by_norm
                    .get(&wk)
                    .ok_or_else(|| format!("missing linear '{}' (neither EXL3 nor .weight)", prefix))?;
                if info.shape.len() != 2 {
                    return Err(format!("expected 2D weight for '{}', got {:?}", wk, info.shape));
                }
                let out_f = info.shape[0];
                let in_f = info.shape[1];
                let id = planner.reserve(info, dense_dt)?;
                *native_cnt += 1;
                if dense_dt == "F32" {
                    Ok(LinearPlan::DenseF32 { id, out_f, in_f })
                } else {
                    Ok(LinearPlan::DenseF16 { id, out_f, in_f })
                }
            }
        };

        let final_norm_id =
            reserve_tensor(&mut planner, &by_norm, "norm.weight", "F16", &mut native_count)?;
        let lm_head_plan = reserve_linear(
            &mut planner,
            &by_norm,
            "head",
            "F32",
            &mut exl3_count,
            &mut native_count,
        )?;

        struct LayerPlan {
            engram: Option<(LinearPlan, usize, usize)>,
            attn_norm: usize,
            ffn_norm: usize,
            hc_attn_fn: usize,
            hc_ffn_fn: usize,
            hc_attn_base: usize,
            hc_ffn_base: usize,
            hc_attn_scale: usize,
            hc_ffn_scale: usize,
            attn_sink: usize,
            wq_a: LinearPlan,
            q_norm: usize,
            wq_b: LinearPlan,
            wkv: LinearPlan,
            kv_norm: usize,
            wo_a_slices: Vec<LinearPlan>,
            wo_b: LinearPlan,
            compressor: Option<(LinearPlan, Option<LinearPlan>, usize)>,
            indexer: Option<(LinearPlan, usize, Option<LinearPlan>, Option<usize>)>,
            gate_w: usize,
            gate_bias: usize,
            se_w1: LinearPlan,
            se_w3: LinearPlan,
            se_w2: LinearPlan,
        }

        let mut layer_plans = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("layers.{}", l);
            let engram = if cfg.engram_layer_ids.contains(&l) {
                let wkv = reserve_linear(
                    &mut planner,
                    &by_norm,
                    &format!("{}.engram.wkv", p),
                    "F16",
                    &mut exl3_count,
                    &mut native_count,
                )?;
                let qw = reserve_tensor(
                    &mut planner,
                    &by_norm,
                    &format!("{}.engram.q_weight", p),
                    "F32",
                    &mut native_count,
                )?;
                let kw = reserve_tensor(
                    &mut planner,
                    &by_norm,
                    &format!("{}.engram.k_weight", p),
                    "F32",
                    &mut native_count,
                )?;
                Some((wkv, qw, kw))
            } else {
                None
            };

            let attn_norm = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn_norm.weight", p), "F16", &mut native_count)?;
            let ffn_norm = reserve_tensor(&mut planner, &by_norm, &format!("{}.ffn_norm.weight", p), "F16", &mut native_count)?;
            let hc_attn_fn = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_attn_fn", p), "F32", &mut native_count)?;
            let hc_ffn_fn = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_ffn_fn", p), "F32", &mut native_count)?;
            let hc_attn_base = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_attn_base", p), "F32", &mut native_count)?;
            let hc_ffn_base = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_ffn_base", p), "F32", &mut native_count)?;
            let hc_attn_scale = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_attn_scale", p), "F32", &mut native_count)?;
            let hc_ffn_scale = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_ffn_scale", p), "F32", &mut native_count)?;
            let attn_sink = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn.attn_sink", p), "F32", &mut native_count)?;
            let wq_a = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.wq_a", p), "F16", &mut exl3_count, &mut native_count)?;
            let q_norm = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn.q_norm.weight", p), "F16", &mut native_count)?;
            let wq_b = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.wq_b", p), "F16", &mut exl3_count, &mut native_count)?;
            let wkv = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.wkv", p), "F16", &mut exl3_count, &mut native_count)?;
            let kv_norm = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn.kv_norm.weight", p), "F16", &mut native_count)?;

            let mut wo_a_slices = Vec::with_capacity(cfg.o_groups);
            for g in 0..cfg.o_groups {
                wo_a_slices.push(reserve_linear(
                    &mut planner,
                    &by_norm,
                    &format!("{}.attn.wo_a.slice.{}", p, g),
                    "F16",
                    &mut exl3_count,
                    &mut native_count,
                )?);
            }
            let wo_b = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.wo_b", p), "F16", &mut exl3_count, &mut native_count)?;

            let compressor = if cfg.kv_source_layers.contains(&l) {
                let ratio = cfg.compress_ratio(l);
                let dt = if ratio > 1 { "F32" } else { "F16" };
                let cwkv = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.compressor.wkv", p), dt, &mut exl3_count, &mut native_count)?;
                let cwgate = if ratio > 1 {
                    Some(reserve_linear(&mut planner, &by_norm, &format!("{}.attn.compressor.wgate", p), "F32", &mut exl3_count, &mut native_count)?)
                } else {
                    None
                };
                let cnorm = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn.compressor.norm.weight", p), "F16", &mut native_count)?;
                Some((cwkv, cwgate, cnorm))
            } else {
                None
            };

            let indexer = if cfg.index_source_layers.contains(&l) {
                let iwq_b = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.indexer.wq_b", p), "F16", &mut exl3_count, &mut native_count)?;
                let iwproj = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn.indexer.weights_proj.weight", p), "F16", &mut native_count)?;
                let (iwk, ikn) = if cfg.kv_source_layers.contains(&l) {
                    (
                        Some(reserve_linear(&mut planner, &by_norm, &format!("{}.attn.indexer.wk", p), "F16", &mut exl3_count, &mut native_count)?),
                        Some(reserve_tensor(&mut planner, &by_norm, &format!("{}.attn.indexer.k_norm.weight", p), "F16", &mut native_count)?),
                    )
                } else {
                    (None, None)
                };
                Some((iwq_b, iwproj, iwk, ikn))
            } else {
                None
            };

            let gate_w = reserve_tensor(&mut planner, &by_norm, &format!("{}.ffn.gate.weight", p), "F32", &mut native_count)?;
            let gate_bias = reserve_tensor(&mut planner, &by_norm, &format!("{}.ffn.gate.bias", p), "F32", &mut native_count)?;
            let se_w1 = reserve_linear(&mut planner, &by_norm, &format!("{}.ffn.shared_experts.w1", p), "F16", &mut exl3_count, &mut native_count)?;
            let se_w3 = reserve_linear(&mut planner, &by_norm, &format!("{}.ffn.shared_experts.w3", p), "F16", &mut exl3_count, &mut native_count)?;
            let se_w2 = reserve_linear(&mut planner, &by_norm, &format!("{}.ffn.shared_experts.w2", p), "F16", &mut exl3_count, &mut native_count)?;

            layer_plans.push(LayerPlan {
                engram,
                attn_norm,
                ffn_norm,
                hc_attn_fn,
                hc_ffn_fn,
                hc_attn_base,
                hc_ffn_base,
                hc_attn_scale,
                hc_ffn_scale,
                attn_sink,
                wq_a,
                q_norm,
                wq_b,
                wkv,
                kv_norm,
                wo_a_slices,
                wo_b,
                compressor,
                indexer,
                gate_w,
                gate_bias,
                se_w1,
                se_w3,
                se_w2,
            });
        }

        struct MtpPlan {
            main_proj: Option<LinearPlan>,
            main_norm: Option<usize>,
            attn_norm: usize,
            ffn_norm: usize,
            hc_attn_fn: usize,
            hc_ffn_fn: usize,
            hc_attn_base: usize,
            hc_ffn_base: usize,
            hc_attn_scale: usize,
            hc_ffn_scale: usize,
            attn_sink: usize,
            wq_a: LinearPlan,
            q_norm: usize,
            wq_b: LinearPlan,
            wkv: LinearPlan,
            kv_norm: usize,
            wo_a_slices: Vec<LinearPlan>,
            wo_b: LinearPlan,
            gate_w: usize,
            gate_bias: usize,
            se_w1: LinearPlan,
            se_w3: LinearPlan,
            se_w2: LinearPlan,
            final_norm: Option<usize>,
            markov_w2: Option<usize>,
            conf_proj: Option<usize>,
        }

        let mut mtp_plans = Vec::new();
        if load_mtp {
            for s in 0..cfg.n_mtp_layers {
                let p = format!("mtp.{}", s);
                let main_proj = if s == 0 {
                    Some(reserve_linear(&mut planner, &by_norm, &format!("{}.main_proj", p), "F16", &mut exl3_count, &mut native_count)?)
                } else {
                    None
                };
                let main_norm = if s == 0 {
                    Some(reserve_tensor(&mut planner, &by_norm, &format!("{}.main_norm.weight", p), "F16", &mut native_count)?)
                } else {
                    None
                };
                let attn_norm = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn_norm.weight", p), "F16", &mut native_count)?;
                let ffn_norm = reserve_tensor(&mut planner, &by_norm, &format!("{}.ffn_norm.weight", p), "F16", &mut native_count)?;
                let hc_attn_fn = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_attn_fn", p), "F32", &mut native_count)?;
                let hc_ffn_fn = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_ffn_fn", p), "F32", &mut native_count)?;
                let hc_attn_base = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_attn_base", p), "F32", &mut native_count)?;
                let hc_ffn_base = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_ffn_base", p), "F32", &mut native_count)?;
                let hc_attn_scale = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_attn_scale", p), "F32", &mut native_count)?;
                let hc_ffn_scale = reserve_tensor(&mut planner, &by_norm, &format!("{}.hc_ffn_scale", p), "F32", &mut native_count)?;
                let attn_sink = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn.attn_sink", p), "F32", &mut native_count)?;
                let wq_a = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.wq_a", p), "F16", &mut exl3_count, &mut native_count)?;
                let q_norm = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn.q_norm.weight", p), "F16", &mut native_count)?;
                let wq_b = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.wq_b", p), "F16", &mut exl3_count, &mut native_count)?;
                let wkv = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.wkv", p), "F16", &mut exl3_count, &mut native_count)?;
                let kv_norm = reserve_tensor(&mut planner, &by_norm, &format!("{}.attn.kv_norm.weight", p), "F16", &mut native_count)?;
                let mut wo_a_slices = Vec::with_capacity(cfg.o_groups);
                for g in 0..cfg.o_groups {
                    wo_a_slices.push(reserve_linear(
                        &mut planner,
                        &by_norm,
                        &format!("{}.attn.wo_a.slice.{}", p, g),
                        "F16",
                        &mut exl3_count,
                        &mut native_count,
                    )?);
                }
                let wo_b = reserve_linear(&mut planner, &by_norm, &format!("{}.attn.wo_b", p), "F16", &mut exl3_count, &mut native_count)?;
                let gate_w = reserve_tensor(&mut planner, &by_norm, &format!("{}.ffn.gate.weight", p), "F32", &mut native_count)?;
                let gate_bias = reserve_tensor(&mut planner, &by_norm, &format!("{}.ffn.gate.bias", p), "F32", &mut native_count)?;
                let se_w1 = reserve_linear(&mut planner, &by_norm, &format!("{}.ffn.shared_experts.w1", p), "F16", &mut exl3_count, &mut native_count)?;
                let se_w3 = reserve_linear(&mut planner, &by_norm, &format!("{}.ffn.shared_experts.w3", p), "F16", &mut exl3_count, &mut native_count)?;
                let se_w2 = reserve_linear(&mut planner, &by_norm, &format!("{}.ffn.shared_experts.w2", p), "F16", &mut exl3_count, &mut native_count)?;
                let (final_norm, markov_w2, conf_proj) = if s == cfg.n_mtp_layers - 1 {
                    (
                        Some(reserve_tensor(&mut planner, &by_norm, &format!("{}.norm.weight", p), "F16", &mut native_count)?),
                        Some(reserve_tensor(&mut planner, &by_norm, &format!("{}.markov_head.head.weight", p), "F16", &mut native_count)?),
                        Some(reserve_tensor(&mut planner, &by_norm, &format!("{}.confidence_head.proj.weight", p), "F32", &mut native_count)?),
                    )
                } else {
                    (None, None, None)
                };
                mtp_plans.push(MtpPlan {
                    main_proj,
                    main_norm,
                    attn_norm,
                    ffn_norm,
                    hc_attn_fn,
                    hc_ffn_fn,
                    hc_attn_base,
                    hc_ffn_base,
                    hc_attn_scale,
                    hc_ffn_scale,
                    attn_sink,
                    wq_a,
                    q_norm,
                    wq_b,
                    wkv,
                    kv_norm,
                    wo_a_slices,
                    wo_b,
                    gate_w,
                    gate_bias,
                    se_w1,
                    se_w3,
                    se_w2,
                    final_norm,
                    markov_w2,
                    conf_proj,
                });
            }
        }

        let gpu_weight_bytes = planner.total_bytes();
        let (weight_slabs, vas) = planner.materialize(&runner, &store)?;

        let resolve_lin = |lp: LinearPlan| -> LinearWeight {
            match lp {
                LinearPlan::Exl3 {
                    tr_id,
                    suh_id,
                    svh_id,
                    k2,
                    out_f,
                    in_f,
                } => LinearWeight::Exl3(Exl3Weight {
                    trellis_va: vas[tr_id],
                    suh_va: vas[suh_id],
                    svh_va: vas[svh_id],
                    k2,
                    out_features: out_f,
                    in_features: in_f,
                }),
                LinearPlan::DenseF16 { id, out_f, in_f } => LinearWeight::DenseF16 {
                    va: vas[id],
                    out_features: out_f,
                    in_features: in_f,
                },
                LinearPlan::DenseF32 { id, out_f, in_f } => LinearWeight::DenseF32 {
                    va: vas[id],
                    out_features: out_f,
                    in_features: in_f,
                },
            }
        };

        let final_norm_va = vas[final_norm_id];
        let lm_head = resolve_lin(lm_head_plan);

        let backbone_layers: Vec<BackboneLayerWeights> = layer_plans
            .into_iter()
            .map(|lp| BackboneLayerWeights {
                engram: lp.engram.map(|(wkv, qw, kw)| EngramWeights {
                    wkv: resolve_lin(wkv),
                    q_weight_va: vas[qw],
                    k_weight_va: vas[kw],
                }),
                attn_norm_va: vas[lp.attn_norm],
                ffn_norm_va: vas[lp.ffn_norm],
                hc_attn_fn_va: vas[lp.hc_attn_fn],
                hc_ffn_fn_va: vas[lp.hc_ffn_fn],
                hc_attn_base_va: vas[lp.hc_attn_base],
                hc_ffn_base_va: vas[lp.hc_ffn_base],
                hc_attn_scale_va: vas[lp.hc_attn_scale],
                hc_ffn_scale_va: vas[lp.hc_ffn_scale],
                attn_sink_va: vas[lp.attn_sink],
                wq_a: resolve_lin(lp.wq_a),
                q_norm_va: vas[lp.q_norm],
                wq_b: resolve_lin(lp.wq_b),
                wkv: resolve_lin(lp.wkv),
                kv_norm_va: vas[lp.kv_norm],
                wo_a_slices: lp.wo_a_slices.into_iter().map(resolve_lin).collect(),
                wo_a_grouped: None,
                wo_b: resolve_lin(lp.wo_b),
                compressor: lp.compressor.map(|(wkv, wgate, norm)| CompressorWeights {
                    wkv: resolve_lin(wkv),
                    wgate: wgate.map(resolve_lin),
                    norm_va: vas[norm],
                }),
                indexer: lp.indexer.map(|(wq_b, wproj, wk, kn)| IndexerWeights {
                    wq_b: resolve_lin(wq_b),
                    weights_proj_va: vas[wproj],
                    wk: wk.map(resolve_lin),
                    k_norm_va: kn.map(|i| vas[i]),
                }),
                gate_w_va: vas[lp.gate_w],
                gate_bias_va: vas[lp.gate_bias],
                shared_experts: SharedExpertWeights {
                    w1: resolve_lin(lp.se_w1),
                    w3: resolve_lin(lp.se_w3),
                    w2: resolve_lin(lp.se_w2),
                },
            })
            .collect();

        let mtp_layers: Vec<MtpLayerWeights> = mtp_plans
            .into_iter()
            .map(|mp| MtpLayerWeights {
                main_proj: mp.main_proj.map(resolve_lin),
                main_norm_va: mp.main_norm.map(|i| vas[i]),
                attn_norm_va: vas[mp.attn_norm],
                ffn_norm_va: vas[mp.ffn_norm],
                hc_attn_fn_va: vas[mp.hc_attn_fn],
                hc_ffn_fn_va: vas[mp.hc_ffn_fn],
                hc_attn_base_va: vas[mp.hc_attn_base],
                hc_ffn_base_va: vas[mp.hc_ffn_base],
                hc_attn_scale_va: vas[mp.hc_attn_scale],
                hc_ffn_scale_va: vas[mp.hc_ffn_scale],
                attn_sink_va: vas[mp.attn_sink],
                wq_a: resolve_lin(mp.wq_a),
                q_norm_va: vas[mp.q_norm],
                wq_b: resolve_lin(mp.wq_b),
                wkv: resolve_lin(mp.wkv),
                kv_norm_va: vas[mp.kv_norm],
                wo_a_slices: mp.wo_a_slices.into_iter().map(resolve_lin).collect(),
                wo_a_grouped: None,
                wo_b: resolve_lin(mp.wo_b),
                gate_w_va: vas[mp.gate_w],
                gate_bias_va: vas[mp.gate_bias],
                shared_experts: SharedExpertWeights {
                    w1: resolve_lin(mp.se_w1),
                    w3: resolve_lin(mp.se_w3),
                    w2: resolve_lin(mp.se_w2),
                },
                final_norm_va: mp.final_norm.map(|i| vas[i]),
                markov_w2_va: mp.markov_w2.map(|i| vas[i]),
                conf_proj_va: mp.conf_proj.map(|i| vas[i]),
            })
            .collect();

        let mut backbone_layers = backbone_layers;
        let mut mtp_layers = mtp_layers;
        let n_woa_layers = (backbone_layers.len() + mtp_layers.len()).max(1);
        let mut wo_a_ptr_table = runner.alloc_vram_rebar(0, n_woa_layers * 3 * 8 * 8)?;
        let mut build_woa_tbl = |slot_idx: usize, slices: &[LinearWeight]| -> Result<Option<WoAGroupedTable>, String> {
            if slices.len() != 8 {
                return Ok(None);
            }
            let mut tr = [0u64; 8];
            let mut su = [0u64; 8];
            let mut sv = [0u64; 8];
            for (g, s) in slices.iter().enumerate() {
                match *s {
                    LinearWeight::Exl3(w)
                        if w.k2 == 10 && w.in_features == 4096 && w.out_features == 1024 =>
                    {
                        tr[g] = w.trellis_va;
                        su[g] = w.suh_va;
                        sv[g] = w.svh_va;
                    }
                    _ => return Ok(None),
                }
            }
            let base_off = slot_idx * 3 * 64;
            let write_u64_arr = |buf: &mut KfdBuffer, off: usize, arr: &[u64; 8]| -> Result<(), String> {
                let mut bytes = [0u8; 64];
                for (i, &v) in arr.iter().enumerate() {
                    bytes[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
                }
                buf.write_bytes(off, &bytes)
            };
            write_u64_arr(&mut wo_a_ptr_table, base_off, &tr)?;
            write_u64_arr(&mut wo_a_ptr_table, base_off + 64, &su)?;
            write_u64_arr(&mut wo_a_ptr_table, base_off + 128, &sv)?;
            Ok(Some(WoAGroupedTable {
                trellis_ptrs_va: wo_a_ptr_table.va + base_off as u64,
                suh_ptrs_va: wo_a_ptr_table.va + (base_off + 64) as u64,
                svh_ptrs_va: wo_a_ptr_table.va + (base_off + 128) as u64,
            }))
        };
        for (i, bl) in backbone_layers.iter_mut().enumerate() {
            bl.wo_a_grouped = build_woa_tbl(i, &bl.wo_a_slices)?;
        }
        let bl_len = backbone_layers.len();
        for (i, ml) in mtp_layers.iter_mut().enumerate() {
            ml.wo_a_grouped = build_woa_tbl(bl_len + i, &ml.wo_a_slices)?;
        }
        wc_sfence();

        // 4. Precompute & upload exact YaRN + base RoPE tables to AMD:0
        let rope_len = cfg.max_seq_len + 64;
        let (base_cos_v, base_sin_v) = precompute_rope_cos_sin(
            cfg.rope_head_dim,
            rope_len,
            0,
            cfg.rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let (comp_cos_v, comp_sin_v) = precompute_rope_cos_sin(
            cfg.rope_head_dim,
            rope_len,
            cfg.original_seq_len,
            cfg.compress_rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let upload_f32_vram = |vals: &[f32]| -> Result<KfdBuffer, String> {
            let mut buf = runner.alloc_vram_rebar(0, vals.len() * 4)?;
            let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
            buf.write_bytes(0, bytes)?;
            wc_sfence();
            Ok(buf)
        };
        let rope_base_cos = upload_f32_vram(&base_cos_v)?;
        let rope_base_sin = upload_f32_vram(&base_sin_v)?;
        let rope_comp_cos = upload_f32_vram(&comp_cos_v)?;
        let rope_comp_sin = upload_f32_vram(&comp_sin_v)?;

        // 5. Allocate KV caches (backbone + optional MTP)
        let mut backbone_caches = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let win_kv = runner.alloc_vram(0, (cfg.window_size + MAX_BATCH_T) * cfg.head_dim * 2)?;
            let is_kv = cfg.kv_source_layers.contains(&l);
            let ratio = cfg.compress_ratio(l);
            let comp_kv = if is_kv && ratio > 0 {
                let comp_cap = (cfg.max_seq_len + 32) / ratio;
                Some(runner.alloc_vram(0, comp_cap * cfg.head_dim * 2)?)
            } else {
                None
            };
            let index_k = if is_kv && ratio > 0 {
                let comp_cap = (cfg.max_seq_len + 32) / ratio;
                Some(runner.alloc_vram(0, comp_cap * cfg.index_head_dim * 2)?)
            } else {
                None
            };
            let (
                comp_kv_state,
                comp_score_state,
                spec_comp_kv_in,
                spec_comp_score_in,
                spec_prev_kv_state,
                spec_prev_score_state,
            ) = if is_kv && ratio > 1 {
                (
                    Some(runner.alloc_vram(0, ratio * cfg.head_dim * 4)?),
                    Some(runner.alloc_vram(0, ratio * cfg.head_dim * 4)?),
                    Some(runner.alloc_vram(0, MAX_BATCH_T * cfg.head_dim * 4)?),
                    Some(runner.alloc_vram(0, MAX_BATCH_T * cfg.head_dim * 4)?),
                    Some(runner.alloc_vram(0, ratio * cfg.head_dim * 4)?),
                    Some(runner.alloc_vram(0, ratio * cfg.head_dim * 4)?),
                )
            } else {
                (None, None, None, None, None, None)
            };
            let spec_latent_r1 = if is_kv && ratio == 1 {
                Some(runner.alloc_vram(0, MAX_BATCH_T * cfg.head_dim * 2)?)
            } else {
                None
            };
            backbone_caches.push(BackboneLayerCache {
                win_kv,
                comp_kv,
                index_k,
                comp_kv_state,
                comp_score_state,
                spec_comp_kv_in,
                spec_comp_score_in,
                spec_prev_kv_state,
                spec_prev_score_state,
                spec_latent_r1,
            });
        }

        let mut mtp_win_caches = Vec::with_capacity(mtp_layers.len());
        for _ in 0..mtp_layers.len() {
            mtp_win_caches.push(runner.alloc_vram(0, cfg.window_size * cfg.head_dim * 2)?);
        }

        // 6. Allocate scratch buffers
        let scratch = Self::alloc_scratch(&runner, &cfg)?;
        runner.set_sk_part_buf(scratch.sk_part.va, scratch.sk_part.size);

        // 7. Open 3-tier variable-K routed MoE cache
        let (exp_bin_path, exp_idx_path) = Self::resolve_routed_expert_paths(opts)?;
        let routed_idx = ExpertIndex::load(&exp_idx_path)?;
        let routed_streamer = NvmeExpertStreamer::open_variable(&exp_bin_path, 16, true)?;
        let promote_min_hits: u32 = std::env::var("DSV41_PROMOTE_MIN_HITS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&v| v >= 1)
            .unwrap_or(1);
        let max_size_classes: usize = std::env::var("DSV41_SIZE_CLASSES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| (1..=8).contains(&v))
            .unwrap_or(6);
        let size_weight_power: f64 = std::env::var("DSV41_SIZE_POWER")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(3.5);
        let evict_guard_age: u32 = std::env::var("DSV41_EVICT_GUARD_AGE")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let ewma_half_life: f32 = std::env::var("DSV41_EWMA_HL")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(4.0);
        let ewma_admit_ratio: f32 = std::env::var("DSV41_EWMA_ADMIT_RATIO")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.05);
        let bounce_per_class = if opts.cpu_cache_mb > 0 {
            16
        } else if max_size_classes >= 5 {
            10
        } else {
            16
        };
        let routed_cfg = Dsv41CacheConfig {
            tier0_bytes: opts.vram_cache_mb * 1024 * 1024,
            tier1_bytes: opts.ram_cache_mb * 1024 * 1024,
            tier15_bytes: opts.cpu_cache_mb * 1024 * 1024,
            bounce_slots_per_class: bounce_per_class,
            max_size_classes,
            promote_min_hits,
            auto_promote_tier1: true,
            size_weight_power,
            evict_guard_age,
            ewma_half_life,
            ewma_admit_ratio,
        };
        let (t0_bytes, host_bytes) = Dsv41MoECache::compute_buffer_sizes(&routed_cfg, &routed_idx);
        let routed_tier0_buf = if t0_bytes > 0 {
            Some(runner.alloc_vram_rebar(0, t0_bytes)?)
        } else {
            None
        };
        let routed_host_buf = runner.alloc_host_userptr_shared(host_bytes)?;
        let t0_ptr = routed_tier0_buf
            .as_ref()
            .and_then(|b| b.cpu_ptr)
            .unwrap_or(ptr::null_mut());
        let host_ptr = routed_host_buf
            .cpu_ptr
            .ok_or_else(|| "routed host buffer missing cpu_ptr".to_string())?;
        let mut routed_cache = Dsv41MoECache::new(
            routed_cfg,
            routed_idx,
            routed_streamer,
            t0_ptr,
            host_ptr,
        )?;

        // Warm-preload Tier-0 VRAM with largest-blob_bytes experts round-robin across layers
        // (fills EVERY size class's Tier-0 capacity cleanly!).
        let mut vram_preloaded = 0usize;
        let skip_t0_preload = std::env::var("DSV41_SKIP_T0_PRELOAD").ok().as_deref() == Some("1");
        let t0_cap = routed_cache.tier0_total_capacity();
        if t0_cap > 0 && !skip_t0_preload {
            let nl = routed_cache.index.num_layers();
            let epl = routed_cache.index.experts_per_layer();
            let nc = routed_cache.size_plan.num_classes();
            // Round-robin per size class, picking largest blob_bytes first within each class & layer
            let mut per_class: Vec<Vec<usize>> = vec![Vec::new(); nc];
            for e in 0..epl {
                for l in 0..nl {
                    let k = routed_cache.index.flat_key(l, e);
                    let c = routed_cache.size_plan.class_of(k);
                    per_class[c].push(k);
                }
            }
            for c in 0..nc {
                per_class[c].sort_by(|&a, &b| {
                    routed_cache
                        .index
                        .entry_flat(b)
                        .blob_bytes
                        .cmp(&routed_cache.index.entry_flat(a).blob_bytes)
                        .then_with(|| (a % epl).cmp(&(b % epl)))
                        .then_with(|| (a / epl).cmp(&(b / epl)))
                });
            }
            let mut preload_keys = Vec::with_capacity(t0_cap * 2);
            let mut idx_c = vec![0usize; nc];
            loop {
                let mut added = false;
                for c in (0..nc).rev() {
                    if idx_c[c] < per_class[c].len() {
                        preload_keys.push(per_class[c][idx_c[c]]);
                        idx_c[c] += 1;
                        added = true;
                    }
                }
                if !added || preload_keys.len() >= t0_cap * nc + nc * 16 {
                    break;
                }
            }
            vram_preloaded = routed_cache.preload_tier0_staged(&preload_keys)?;
            if std::env::var("DSV41_PRELOAD_TIER1").ok().as_deref() == Some("1") {
                let mut t1_keys = Vec::new();
                let mut idx_t1 = vec![0usize; nc];
                let t1_cap = routed_cache.tier1_total_capacity();
                loop {
                    let mut added = false;
                    for c in (0..nc).rev() {
                        if idx_t1[c] < per_class[c].len() {
                            t1_keys.push(per_class[c][idx_t1[c]]);
                            idx_t1[c] += 1;
                            added = true;
                        }
                    }
                    if !added || t1_keys.len() >= (t0_cap + t1_cap) * nc + nc * 16 {
                        break;
                    }
                }
                let _ = routed_cache.preload_tier1(&t1_keys)?;
            }
        }

        // 8. Open MTP experts cache (preloaded in AMD:1 coherent DDR5 RAM!)
        let mut mtp_host_buf = None;
        let mut mtp_cache = None;
        let mut mtp_preloaded = 0usize;
        if load_mtp {
            let mb = opts.model_dir.join("mtp_experts.bin");
            let mi = opts.model_dir.join("mtp_experts.idx");
            if mb.is_file() && mi.is_file() {
                let midx = ExpertIndex::load(&mi)?;
                let mstream = NvmeExpertStreamer::open_variable(&mb, 12, true)?;
                let mtp_cap_bytes = std::env::var("DSV41_MTP_RAM_MB")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&mb_v| mb_v >= 256)
                    .map(|mb_v| (mb_v * 1024 * 1024).min(midx.header.total_bin_bytes as usize))
                    .unwrap_or_else(|| {
                        (768 * 1024 * 1024).min(midx.header.total_bin_bytes as usize)
                    });
                let mtp_full = mtp_cap_bytes >= midx.header.total_bin_bytes as usize;
                let mcfg = Dsv41CacheConfig {
                    tier0_bytes: 0,
                    tier1_bytes: mtp_cap_bytes,
                    tier15_bytes: 0,
                    bounce_slots_per_class: 8,
                    max_size_classes: if mtp_full { 3 } else { 6 },
                    promote_min_hits: 1,
                    auto_promote_tier1: true,
                    size_weight_power: if mtp_full { 1.0 } else { 3.5 },
                    evict_guard_age: 0,
                    ewma_half_life: if mtp_full { 0.0 } else { ewma_half_life },
                    ewma_admit_ratio: if mtp_full { 1.0 } else { ewma_admit_ratio },
                };
                let (_mt0, mhost) = Dsv41MoECache::compute_buffer_sizes(&mcfg, &midx);
                let mhbuf = runner.alloc_host_userptr_shared(mhost)?;
                let mhptr = mhbuf
                    .cpu_ptr
                    .ok_or_else(|| "mtp host buffer missing cpu_ptr".to_string())?;
                let mut mc = Dsv41MoECache::new(mcfg, midx, mstream, ptr::null_mut(), mhptr)?;
                let mut all_keys: Vec<usize> = (0..mc.index.total_experts()).collect();
                if !mtp_full {
                    all_keys.sort_by(|&a, &b| {
                        mc.index
                            .entry_flat(b)
                            .blob_bytes
                            .cmp(&mc.index.entry_flat(a).blob_bytes)
                            .then_with(|| a.cmp(&b))
                    });
                }
                mtp_preloaded = mc.preload_tier1(&all_keys)?;
                mtp_host_buf = Some(mhbuf);
                mtp_cache = Some(mc);
            } else if opts.enable_dspark {
                return Err(format!(
                    "--dspark requested but missing '{}' / '{}'",
                    mb.display(),
                    mi.display()
                ));
            }
        }

        // 9. Optional CP2 Engram reader + NgramHashState
        let (engram_reader, ngram_state) = if let Some(ref edir) = opts.engram_dir {
            if edir.join("engram_cp2_meta.json").is_file()
                && edir.join("engram_L1.cp2").is_file()
                && edir.join("engram_L14.cp2").is_file()
            {
                let reader = Cp2EngramReader::open(edir, 24)?;
                let tmap_path = if edir.join("engram_token_map.bin").is_file() {
                    edir.join("engram_token_map.bin")
                } else {
                    opts.model_dir.join("engram_token_map.bin")
                };
                let tmap = EngramTokenMap::load(&tmap_path)?;
                let layout = EngramLayout::build(
                    &cfg.engram_layer_ids,
                    cfg.engram_vocab_size,
                    cfg.engram_max_ngram_size,
                    cfg.engram_n_heads,
                    cfg.engram_head_dim,
                    Some(&cfg.engram_num_embeddings),
                )?;
                let state = NgramHashState::new(&tmap, layout, 1, cfg.max_seq_len + 64)?;
                (Some(reader), Some(state))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let load_summary = LoadSummary {
            load_secs: t_load.elapsed().as_secs_f64(),
            exl3_mats: exl3_count,
            native_tensors: native_count,
            gpu_weight_bytes,
            vram_cache_experts: routed_cache.tier0_total_capacity(),
            ram_cache_experts: routed_cache.tier1_total_capacity(),
            cpu_cache_experts: routed_cache.tier15_total_capacity(),
            vram_preloaded,
            mtp_loaded: load_mtp && mtp_cache.is_some(),
            mtp_preloaded,
            engram_enabled: engram_reader.is_some(),
            has_igpu: runner.has_gpu1(),
            gpu0_arch: runner.gpu_arch(0).to_string(),
            gpu1_arch: if runner.has_gpu1() {
                Some(runner.gpu_arch(1).to_string())
            } else {
                None
            },
        };

        Ok(Self {
            cfg,
            runner,
            load_summary,
            mirror_layer0: opts.mirror_layer0,
            no_ced: opts.no_ced,
            enable_profile: opts.enable_profile,
            _weight_slabs: weight_slabs,
            _wo_a_ptr_table: wo_a_ptr_table,
            embed_mmap,
            markov_w1_mmap,
            final_norm_va,
            lm_head,
            backbone_layers,
            mtp_layers,
            rope_base_cos,
            rope_base_sin,
            rope_comp_cos,
            rope_comp_sin,
            backbone_caches,
            mtp_win_caches,
            routed_tier0_buf,
            routed_host_buf,
            routed_cache,
            mtp_host_buf,
            mtp_cache,
            engram_reader,
            ngram_state,
            sam: SuffixAutomatonDraft::new(),
            enable_dspark: load_mtp && opts.enable_dspark,
            enable_sam: opts.enable_sam,
            enable_tree: load_mtp && opts.enable_dspark && opts.enable_tree,
            tree_max_nodes: opts.tree_max_nodes.clamp(2, MAX_BATCH_T),
            dspark_min_conf: opts.dspark_min_conf,
            scratch,
            pending_t0_sdma: None,
            cur_pos: 0,
            history: Vec::new(),
            ced_split: 0,
            prefix_snap: None,
            cur_tok_surv: Vec::new(),
            sampling: SamplingConfig {
                temperature: opts.temperature,
                top_p: opts.top_p,
                seed: opts.seed,
            },
            rng: SplitMix64::new(opts.seed),
            last_draft_qs: Vec::new(),
        })
    }

    pub fn set_sampling(&mut self, temperature: f32, top_p: f32, seed: u64) {
        self.sampling = SamplingConfig {
            temperature,
            top_p,
            seed,
        };
        self.rng = SplitMix64::new(seed);
    }

    fn read_logits_row_f32(&self, row: usize) -> Result<&[f32], String> {
        let vocab = self.cfg.vocab_size;
        let bytes = self.scratch.logits_f32.slice()?;
        let start = row * vocab * 4;
        let end = start + vocab * 4;
        if end > bytes.len() {
            return Err(format!("logits_f32 row {} out of bounds", row));
        }
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().add(start) as *const f32, vocab) })
    }

    fn read_markov_logits_f32(&self) -> Result<&[f32], String> {
        let vocab = self.cfg.vocab_size;
        let bytes = self.scratch.dspark_markov_logits.slice()?;
        if vocab * 4 > bytes.len() {
            return Err("dspark_markov_logits out of bounds".to_string());
        }
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, vocab) })
    }

    fn sample_logits_row(&mut self, row: usize) -> Result<(u32, usize), String> {
        let (probs, nans) = {
            let logits = self.read_logits_row_f32(row)?;
            sparse_probs_from_logits(logits, self.sampling.temperature, self.sampling.top_p)
        };
        let u = self.rng.next_f32();
        Ok((sample_from_sparse(&probs, u), nans))
    }

    /// Exact Leviathan et al. lossless speculative rejection sampling over `[cur_tok, draft_ids...]`.
    fn verify_spec_tokens_stochastic(
        &mut self,
        draft_ids: &[u32],
        n_dspark_drafts: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        let temp = self.sampling.temperature;
        let top_p = self.sampling.top_p;
        let mut accepted = Vec::with_capacity(draft_ids.len() + 1);
        for (i, &dtok) in draft_ids.iter().enumerate() {
            let (p_i, _) = {
                let logits = self.read_logits_row_f32(i)?;
                sparse_probs_from_logits(logits, temp, top_p)
            };
            let p_d = sparse_prob_lookup(&p_i, dtok);
            let q_opt = if i < n_dspark_drafts {
                self.last_draft_qs.get(i)
            } else {
                None
            };
            let q_d = match q_opt {
                Some(q) => sparse_prob_lookup(q, dtok),
                None => 1.0f32,
            };
            let u = self.rng.next_f32();
            if q_d > 0.0 && u * q_d < p_d {
                accepted.push(dtok);
            } else {
                let u2 = self.rng.next_f32();
                let corr = match q_opt {
                    Some(q) => sample_residual_sparse(&p_i, q, u2),
                    None => sample_residual_point(&p_i, dtok, u2),
                };
                accepted.push(corr);
                return Ok((accepted, i + 1));
            }
        }
        // All draft tokens accepted -> sample exact bonus token from final target row!
        let (bonus, _) = self.sample_logits_row(draft_ids.len())?;
        accepted.push(bonus);
        Ok((accepted, draft_ids.len() + 1))
    }

    fn resolve_routed_expert_paths(opts: &EngineLoadOptions) -> Result<(PathBuf, PathBuf), String> {
        if let (Some(ref b), Some(ref i)) = (&opts.experts_bin, &opts.experts_idx) {
            return Ok((b.clone(), i.clone()));
        }
        if opts.mirror_layer0 {
            let l0_bin = opts.model_dir.join("routed_L0.bin");
            let l0_idx = opts.model_dir.join("routed_L0.idx");
            if l0_bin.is_file() && l0_idx.is_file() {
                return Ok((l0_bin, l0_idx));
            }
        }
        let bin = opts
            .experts_bin
            .clone()
            .unwrap_or_else(|| opts.model_dir.join("experts.bin"));
        let idx = opts
            .experts_idx
            .clone()
            .unwrap_or_else(|| opts.model_dir.join("experts.idx"));
        if !bin.is_file() || !idx.is_file() {
            return Err(format!(
                "missing expert pack '{}' / '{}' (pass --experts-bin/--experts-idx or --mirror-layer0)",
                bin.display(),
                idx.display()
            ));
        }
        Ok((bin, idx))
    }

    fn alloc_scratch(runner: &Dsv41Runner, cfg: &Dsv41Config) -> Result<ScratchBuffers, String> {
        let t = MAX_BATCH_T;
        let dim = cfg.dim;
        let inter = cfg.moe_inter_dim;
        let max_slots = t * cfg.n_activated_experts.max(6);
        let max_main_in = dim * cfg.dspark_target_layer_ids.len().max(3);
        let max_in_f = max_main_in
            .max(cfg.o_groups * cfg.o_lora_rank)
            .max(cfg.n_heads * cfg.head_dim)
            .max(4 * dim);
        let n_argmax_parts = (cfg.vocab_size + 255) / 256;
        let max_comp_len = cfg.max_seq_len + 64;

        let mut zeros_vram = runner.alloc_vram_rebar(0, ZEROS_VRAM_T * dim * 2)?;
        zeros_vram.slice_mut()?.fill(0);
        wc_sfence();

        Ok(ScratchBuffers {
            tok_emb: runner.alloc_host_coherent_shared(t * dim * 2)?,
            pos_ids: runner.alloc_host_coherent_shared(t * 4)?,
            comp_pos_r2: runner.alloc_host_coherent_shared(t * 4)?,
            comp_pos_r1: runner.alloc_host_coherent_shared(t * 4)?,
            win_topk_cpu: runner.alloc_host_coherent_shared(t * cfg.window_size * 4)?,
            win_topk_ced_cpu: runner.alloc_host_coherent_shared(t * cfg.window_size * 4)?,
            comp_topk_r2: runner.alloc_host_coherent_shared(t * cfg.index_topk * 4)?,
            comp_topk_r1: runner.alloc_host_coherent_shared(t * cfg.index_topk * 4)?,
            engram_l1: runner.alloc_host_coherent_shared(t * cfg.engram_n_hash_cols() * cfg.engram_head_dim * 2)?,
            engram_l14: runner.alloc_host_coherent_shared(t * cfg.engram_n_hash_cols() * cfg.engram_head_dim * 2)?,
            moe_x_shared: runner.alloc_host_cached_shared(t * dim * 2)?,
            router_idx_shared: runner.alloc_host_coherent_shared(max_slots * 4)?,
            router_w_shared: runner.alloc_host_coherent_shared(max_slots * 4)?,
            g0_blob_ptrs: runner.alloc_vram_rebar(0, max_slots * 8)?,
            g0_metas: runner.alloc_vram_rebar(0, max_slots * std::mem::size_of::<ExpertIndexEntry>())?,
            g0_grp_off: runner.alloc_vram_rebar(0, max_slots * 4)?,
            g0_grp_cnt: runner.alloc_vram_rebar(0, max_slots * 4)?,
            g0_tok_idx: runner.alloc_vram_rebar(0, max_slots * 4)?,
            g0_slot_w: runner.alloc_vram_rebar(0, max_slots * 4)?,
            g0_tok_slot_map: runner.alloc_vram_rebar(0, max_slots * 4)?,
            g1_blob_ptrs: runner.alloc_host_cached_shared(max_slots * 8)?,
            g1_metas: runner.alloc_host_cached_shared(max_slots * std::mem::size_of::<ExpertIndexEntry>())?,
            g1_grp_off: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_grp_cnt: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_tok_idx: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_slot_w: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_tok_slot_map: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_t2_blob_ptrs: runner.alloc_host_cached_shared(max_slots * 8)?,
            g1_t2_metas: runner.alloc_host_cached_shared(max_slots * std::mem::size_of::<ExpertIndexEntry>())?,
            g1_t2_grp_off: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_t2_grp_cnt: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_t2_tok_idx: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_t2_slot_w: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_t2_tok_slot_map: runner.alloc_host_cached_shared(max_slots * 4)?,
            g1_mid: runner.alloc_host_cached_shared(max_slots * inter * 2)?,
            g1_slot_out: runner.alloc_host_cached_shared(max_slots * dim * 4)?,
            g1_out: runner.alloc_host_coherent_shared(t * dim * 4)?,
            g1_t2_out: runner.alloc_host_coherent_shared(t * dim * 4)?,
            argmax_out: runner.alloc_host_coherent_shared(t * 4)?,
            pipe_h0: runner.alloc_vram(0, cfg.hc_mult * dim * 2)?,
            pipe_pre_a: runner.alloc_vram(0, cfg.hc_mult * 4)?,
            pipe_pre_b: runner.alloc_vram(0, cfg.hc_mult * 4)?,
            pipe_mixes: runner.alloc_vram(0, (2 + cfg.hc_mult) * cfg.hc_mult * 4)?,
            pipe_post_w: runner.alloc_vram(0, cfg.hc_mult * 4)?,
            pipe_comb_w: runner.alloc_vram(0, cfg.hc_mult * cfg.hc_mult * 4)?,
            pipe_x_sub: runner.alloc_vram(0, dim * 2)?,
            pipe_x_norm: runner.alloc_vram(0, t * dim * 2)?,
            pipe_ffn0_f32: runner.alloc_vram(0, dim * 4)?,
            pipe_ffn0: runner.alloc_vram(0, dim * 2)?,
            pipe_rtr_idx: runner.alloc_host_coherent_shared(max_slots * 4)?,
            pipe_rtr_w: runner.alloc_host_coherent_shared(max_slots * 4)?,
            dspark_pos_ids: runner.alloc_host_coherent_shared(t * 4)?,
            dspark_topk_idxs: runner.alloc_host_coherent_shared(
                cfg.dspark_block_size.max(5) * (cfg.window_size + cfg.dspark_block_size.max(5)) * 4,
            )?,
            dspark_markov_emb: runner.alloc_host_coherent_shared(
                cfg.dspark_block_size.max(5) * cfg.dspark_markov_rank * 4,
            )?,
            dspark_conf_out: runner.alloc_host_coherent_shared(cfg.dspark_block_size.max(5) * 4)?,

            zeros_vram,
            h_buf: runner.alloc_vram(0, t * cfg.hc_mult * dim * 2)?,
            pre_mix_a: runner.alloc_vram(0, t * cfg.hc_mult * 4)?,
            pre_mix_b: runner.alloc_vram(0, t * cfg.hc_mult * 4)?,
            hc_mixes: runner.alloc_vram(0, t * (2 + cfg.hc_mult) * cfg.hc_mult * 4)?,
            hc_post_w: runner.alloc_vram(0, t * cfg.hc_mult * 4)?,
            hc_comb_w: runner.alloc_vram(0, t * cfg.hc_mult * cfg.hc_mult * 4)?,
            x_sub: runner.alloc_vram(0, t * dim * 2)?,
            x_norm: runner.alloc_vram(0, t * dim * 2)?,
            x_rot: runner.alloc_vram(0, t * max_in_f * 2)?,
            engram_kv: runner.alloc_vram(0, t * (cfg.hc_mult + 1) * dim * 2)?,
            qr_raw: runner.alloc_vram(0, t * cfg.q_lora_rank * 2)?,
            qr: runner.alloc_vram(0, t * cfg.q_lora_rank * 2)?,
            q_buf: runner.alloc_vram(0, t * cfg.n_heads * cfg.head_dim * 2)?,
            kv_raw: runner.alloc_vram(0, t * cfg.head_dim * 2)?,
            kv_cur: runner.alloc_vram(0, t * cfg.head_dim * 2)?,
            win_topk_gpu: runner.alloc_vram(0, t * cfg.window_size * 4)?,
            full_topk_idxs: runner.alloc_vram(0, t * (cfg.window_size + cfg.index_topk) * 4)?,
            comp_kv_in: runner.alloc_vram(0, t * cfg.head_dim * 4)?,
            comp_sc_in: runner.alloc_vram(0, t * cfg.head_dim * 4)?,
            latent_raw: runner.alloc_vram(0, t * cfg.head_dim * 2)?,
            latent_buf: runner.alloc_vram(0, t * cfg.head_dim * 2)?,
            idx_k_raw: runner.alloc_vram(0, t * cfg.index_head_dim * 2)?,
            idx_q: runner.alloc_vram(0, t * cfg.index_n_heads * cfg.index_head_dim * 2)?,
            idx_w: runner.alloc_vram(0, t * cfg.index_n_heads * 4)?,
            idx_scores: runner.alloc_vram(0, t * max_comp_len * 4)?,
            cand_mask: runner.alloc_vram(0, t * max_comp_len)?,
            part_o: runner.alloc_vram(0, 6 * cfg.n_heads * 4 * cfg.head_dim * 4)?,
            part_ml: runner.alloc_vram(0, 6 * cfg.n_heads * 4 * 2 * 4)?,
            attn_o: runner.alloc_vram(0, t * cfg.n_heads * cfg.head_dim * 2)?,
            attn_o_t: runner.alloc_vram(0, t * cfg.n_heads * cfg.head_dim * 2)?,
            wo_a_out: runner.alloc_vram(0, t * cfg.o_groups * cfg.o_lora_rank * 2)?,
            wo_a_out_t: runner.alloc_vram(0, t * cfg.o_groups * cfg.o_lora_rank * 2)?,
            sk_part: runner.alloc_vram(0, 4 * t * 8192 * 4)?,
            attn_proj: runner.alloc_vram(0, t * dim * 2)?,
            router_scores: runner.alloc_vram(0, t * cfg.n_routed_experts * 4)?,
            router_biased: runner.alloc_vram(0, t * cfg.n_routed_experts * 4)?,
            g0_mid: runner.alloc_vram(0, max_slots * inter * 2)?,
            g0_slot_out: runner.alloc_vram(0, max_slots * dim * 4)?,
            g0_out: runner.alloc_vram(0, t * dim * 4)?,
            g0_t2_out: runner.alloc_vram(0, t * dim * 4)?,
            se_gate: runner.alloc_vram(0, t * inter * 2)?,
            se_up: runner.alloc_vram(0, t * inter * 2)?,
            se_mid: runner.alloc_vram(0, t * inter * 2)?,
            se_out: runner.alloc_vram(0, t * dim * 2)?,
            ffn_out: runner.alloc_vram(0, t * dim * 2)?,
            main_hidden: runner.alloc_vram(0, t * max_main_in * 2)?,
            tree_main_hidden: runner.alloc_vram(0, t * max_main_in * 2)?,
            last_main_hidden: runner.alloc_vram(0, max_main_in * 2)?,
            dspark_main_x: runner.alloc_vram(0, t * dim * 2)?,
            dspark_main_kv: runner.alloc_vram(0, t * cfg.head_dim * 2)?,
            dspark_markov_logits: runner.alloc_host_cached_shared(cfg.vocab_size * 4)?,
            logits_f32: runner.alloc_host_cached_shared(t * cfg.vocab_size * 4)?,
            argmax_part_val: runner.alloc_host_coherent_shared(n_argmax_parts * 4)?,
            argmax_part_idx: runner.alloc_host_coherent_shared(n_argmax_parts * 4)?,
        })
    }

    fn dispatch_linear(
        runner: &mut Dsv41Runner,
        x_rot_va: u64,
        lin: LinearWeight,
        out_va: u64,
        x_va: u64,
        n_tok: usize,
        out_fp16: bool,
    ) -> Result<(), String> {
        match lin {
            LinearWeight::Exl3(w) => runner.exl3_linear(
                out_va,
                x_va,
                x_rot_va,
                w.trellis_va,
                w.suh_va,
                w.svh_va,
                w.k2,
                w.out_features,
                w.in_features,
                n_tok,
                out_fp16,
                true,
            ),
            LinearWeight::DenseF16 {
                va,
                out_features,
                in_features,
            } => runner.gemv_f16(out_va, x_va, va, n_tok, out_features, in_features, false),
            LinearWeight::DenseF32 {
                va,
                out_features,
                in_features,
            } => runner.gemv_f16(out_va, x_va, va, n_tok, out_features, in_features, true),
        }
    }

    /// Dispatch multiple independent linears CONCURRENTLY on `AMD:0` (all `had128` in parallel ->
    /// 1 barrier -> all `gemv` in parallel -> 1 barrier), saturating all 28 CUs for small-N projections
    /// like `wo_a.slice.0..7` (8x8=64 WGs!), `wq_a + wkv + compressor`, and `shared_experts.w1 + w3`!
    fn dispatch_linear_group(
        runner: &mut Dsv41Runner,
        x_rot_base_va: u64,
        items: &[(LinearWeight, u64, u64, bool)],
        n_tok: usize,
    ) -> Result<(), String> {
        if items.is_empty() || n_tok == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(16);
            // Pass 1: enqueue all EXL3 Hadamard pre-passes concurrently into non-overlapping x_rot slices
            let mut rot_cursor = 0u64;
            let mut rot_vas = [0u64; 16];
            let mut any_exl3 = false;
            for (idx, &(lin, _out_va, x_va, _out_fp16)) in items.iter().enumerate() {
                if let LinearWeight::Exl3(w) = lin {
                    let rot_va = x_rot_base_va + rot_cursor;
                    rot_vas[idx] = rot_va;
                    rot_cursor += (chunk as u64) * (w.in_features as u64) * 2;
                    let x_chunk_va = x_va + (off as u64) * (w.in_features as u64) * 2;
                    runner.exl3_had128(rot_va, x_chunk_va, w.suh_va, w.in_features, chunk, true, false)?;
                    any_exl3 = true;
                }
            }
            if any_exl3 {
                runner.exec_barrier(0);
            }

            // Pass 2: enqueue all GEMV/WMMA (or Split-K!) kernels concurrently across all 28 CUs
            let (sk_base_va, sk_cap_bytes) = runner.sk_part_buf();
            let mut sk_cursor = 0usize;
            let mut sk_reduces: Vec<(u64, u64, usize, usize)> = Vec::new();
            for (idx, &(lin, out_va, x_va, out_fp16)) in items.iter().enumerate() {
                let out_elem = if out_fp16 { 2u64 } else { 4u64 };
                match lin {
                    LinearWeight::Exl3(w) => {
                        let out_chunk_va = out_va + (off as u64) * (w.out_features as u64) * out_elem;
                        let ks = runner.exl3_sk_k10_splits(
                            w.k2,
                            w.out_features,
                            w.in_features,
                            chunk,
                            out_fp16,
                        );
                        let need_sk = ks * chunk * w.out_features * 4;
                        if ks > 1 && sk_cursor + need_sk <= sk_cap_bytes {
                            let part_va = sk_base_va + sk_cursor as u64;
                            sk_cursor += need_sk;
                            runner.exl3_gemv_sk_k10_chunk(
                                part_va,
                                rot_vas[idx],
                                w.trellis_va,
                                w.svh_va,
                                w.out_features,
                                w.in_features,
                                chunk,
                                ks,
                                false,
                            )?;
                            sk_reduces.push((out_chunk_va, part_va, w.out_features, ks));
                        } else {
                            runner.exl3_gemv_chunk(
                                out_chunk_va,
                                rot_vas[idx],
                                w.trellis_va,
                                w.svh_va,
                                w.k2,
                                w.out_features,
                                w.in_features,
                                chunk,
                                out_fp16,
                                false,
                            )?;
                        }
                    }
                    LinearWeight::DenseF16 {
                        va,
                        out_features,
                        in_features,
                    } => {
                        let x_chunk_va = x_va + (off as u64) * (in_features as u64) * 2;
                        let out_chunk_va = out_va + (off as u64) * (out_features as u64) * 2;
                        runner.gemv_f16_ex(
                            out_chunk_va,
                            x_chunk_va,
                            va,
                            chunk,
                            out_features,
                            in_features,
                            false,
                            false,
                        )?;
                    }
                    LinearWeight::DenseF32 {
                        va,
                        out_features,
                        in_features,
                    } => {
                        let x_chunk_va = x_va + (off as u64) * (in_features as u64) * 2;
                        let out_chunk_va = out_va + (off as u64) * (out_features as u64) * 4;
                        runner.gemv_f16_ex(
                            out_chunk_va,
                            x_chunk_va,
                            va,
                            chunk,
                            out_features,
                            in_features,
                            true,
                            false,
                        )?;
                    }
                }
            }
            runner.exec_barrier(0);
            if !sk_reduces.is_empty() {
                for (out_chunk_va, part_va, out_f, ks) in sk_reduces {
                    runner.sk_reduce_f16(out_chunk_va, part_va, chunk, out_f, ks, false)?;
                }
                runner.exec_barrier(0);
            }
            off += chunk;
        }
        Ok(())
    }

    /// Run `hc_mixes_proj + fused hc_pre_rms_norm_f16` concurrently -> 1 barrier -> `hc_split_sinkhorn`
    /// overlapped concurrently with the following projection (`wq_a+wkv` or `moe_gate`)!
    /// Eliminates 1 full kernel launch, 1 GPU barrier, and 1 `x_sub` VRAM round-trip per sublayer!
    #[allow(clippy::too_many_arguments)]
    fn run_mhc_pre_and_norm(
        runner: &mut Dsv41Runner,
        h_va: u64,
        cur_pre_va: u64,
        nxt_pre_va: u64,
        hc_mixes_va: u64,
        hc_post_va: u64,
        hc_comb_va: u64,
        _x_sub_va: u64,
        x_norm_out_va: u64,
        hc_fn_va: u64,
        hc_scale_va: u64,
        hc_base_va: u64,
        norm_w_va: u64,
        n_tok: usize,
        dim: usize,
        hc_mult: usize,
        eps: f32,
    ) -> Result<(), String> {
        let hc_dim = hc_mult * dim;
        let mix_hc = (2 + hc_mult) * hc_mult;
        let (sk_va, sk_cap) = runner.sk_part_buf();
        let hc_ks = if hc_dim == 20480 { 5usize } else { 4usize };
        let need_hc_sk = hc_ks * n_tok * (mix_hc + 1) * 4;
        let use_hc_sk = sk_va != 0
            && (hc_dim % (hc_ks * 8) == 0)
            && need_hc_sk <= sk_cap
            && runner.has_kernel(0, "hc_mixes_proj_sk")
            && runner.has_kernel(0, "hc_split_sinkhorn_sk")
            && std::env::var("DSV41_HC_SK").ok().as_deref() == Some("1");
        if use_hc_sk {
            runner.hc_mixes_proj_sk_ex(sk_va, h_va, hc_fn_va, n_tok, hc_dim, mix_hc, hc_ks, false)?;
        } else {
            runner.hc_mixes_proj_ex(
                hc_mixes_va,
                h_va,
                hc_fn_va,
                n_tok,
                hc_dim,
                mix_hc,
                eps,
                false,
            )?;
        }
        runner.hc_pre_rms_norm_ex(
            x_norm_out_va,
            h_va,
            cur_pre_va,
            norm_w_va,
            n_tok,
            dim,
            eps,
            false,
        )?;
        runner.exec_barrier(0);

        if use_hc_sk {
            runner.hc_split_sinkhorn_sk_ex(
                nxt_pre_va,
                hc_post_va,
                hc_comb_va,
                sk_va,
                hc_scale_va,
                hc_base_va,
                n_tok,
                hc_dim,
                hc_ks,
                eps,
                false,
            )?;
        } else {
            runner.hc_split_sinkhorn_ex(
                nxt_pre_va,
                hc_post_va,
                hc_comb_va,
                hc_mixes_va,
                hc_scale_va,
                hc_base_va,
                n_tok,
                false,
            )?;
        }
        Ok(())
    }

    fn write_u64s(buf: &mut KfdBuffer, vals: &[u64]) -> Result<(), String> {
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 8) };
        buf.write_bytes(0, bytes)
    }

    fn write_f32s(buf: &mut KfdBuffer, vals: &[f32]) -> Result<(), String> {
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        buf.write_bytes(0, bytes)
    }

    fn write_metas(buf: &mut KfdBuffer, metas: &[ExpertIndexEntry]) -> Result<(), String> {
        let nbytes = metas.len() * std::mem::size_of::<ExpertIndexEntry>();
        let bytes = unsafe { std::slice::from_raw_parts(metas.as_ptr() as *const u8, nbytes) };
        buf.write_bytes(0, bytes)
    }

    fn read_f32s(buf: &KfdBuffer, count: usize) -> Result<Vec<f32>, String> {
        let s = buf.slice()?;
        if count * 4 > s.len() {
            return Err(format!("read_f32s out of bounds: {}*4 > {}", count, s.len()));
        }
        let mut out = vec![0.0f32; count];
        for i in 0..count {
            out[i] = f32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]]);
        }
        Ok(out)
    }

    /// Execute Exact Causal 1-Layer-Ahead `t0` dense + attention + router (`T=1`) on isolated
    /// `pipe_*` scratch while `t1..t_{T-1}` NVMe misses are streaming at layer `L`, then push `t0`'s
    /// exact `L+1` top-6 experts into `routed_cache.submit_prefetch` (`lo_ring`) to eliminate
    /// inter-layer NVMe bubbles! Zero mutation to layer `L` state or `L+1`'s historical KV cache.
    fn run_t0_lookahead_prefetch(
        &mut self,
        ctx: CausalLookaheadCtx,
        has_g0: bool,
        has_g1_t1: bool,
        has_t0_t2: bool,
    ) -> Result<(), String> {
        let dim = self.cfg.dim;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.rope_head_dim;
        let n_heads = self.cfg.n_heads;
        let win_sz = self.cfg.window_size;
        let eps = self.cfg.norm_eps;
        let group_in_dim = (n_heads * head_dim) / self.cfg.o_groups;

        // 1. Finish `t0` layer-L FFN output (`pipe_ffn0`) without touching `g0_out`/`g1_out`/`h_buf`!
        let mut t0_parts = [0u64; 3];
        let mut n_t0p = 0usize;
        if has_g0 {
            t0_parts[n_t0p] = self.scratch.g0_out.va;
            n_t0p += 1;
        }
        if has_g1_t1 {
            t0_parts[n_t0p] = self.scratch.g1_out.va;
            n_t0p += 1;
        }
        if has_t0_t2 {
            t0_parts[n_t0p] = self.scratch.g0_t2_out.va;
            n_t0p += 1;
        }
        if n_t0p == 0 {
            self.runner.vec_add(
                0,
                VecAddKind::F16,
                self.scratch.pipe_ffn0.va,
                self.scratch.se_out.va,
                self.scratch.zeros_vram.va,
                dim,
            )?;
        } else if n_t0p == 1 {
            self.runner.vec_add(
                0,
                VecAddKind::F32F16ToF16,
                self.scratch.pipe_ffn0.va,
                t0_parts[0],
                self.scratch.se_out.va,
                dim,
            )?;
        } else {
            self.runner.vec_add(
                0,
                VecAddKind::F32,
                self.scratch.pipe_ffn0_f32.va,
                t0_parts[0],
                t0_parts[1],
                dim,
            )?;
            if n_t0p == 3 {
                self.runner.vec_add(
                    0,
                    VecAddKind::F32,
                    self.scratch.pipe_ffn0_f32.va,
                    self.scratch.pipe_ffn0_f32.va,
                    t0_parts[2],
                    dim,
                )?;
            }
            self.runner.vec_add(
                0,
                VecAddKind::F32F16ToF16,
                self.scratch.pipe_ffn0.va,
                self.scratch.pipe_ffn0_f32.va,
                self.scratch.se_out.va,
                dim,
            )?;
        }

        // 2. Layer-L FFN hc_post for `t0` -> `pipe_h0`
        self.runner.hc_post(
            self.scratch.pipe_h0.va,
            self.scratch.pipe_ffn0.va,
            self.scratch.h_buf.va,
            self.scratch.hc_post_w.va,
            self.scratch.hc_comb_w.va,
            1,
            dim,
        )?;

        // 3. Layer-(L+1) Attention mHC Pre + Norm (`T=1`)
        let nl = ctx.next_layer;
        let ratio_next = self.cfg.compress_ratio(nl);
        let (cos_va, sin_va) = if ratio_next > 0 {
            (self.rope_comp_cos.va, self.rope_comp_sin.va)
        } else {
            (self.rope_base_cos.va, self.rope_base_sin.va)
        };
        let lw = &self.backbone_layers[nl];
        let hc_attn_fn_va = lw.hc_attn_fn_va;
        let hc_attn_scale_va = lw.hc_attn_scale_va;
        let hc_attn_base_va = lw.hc_attn_base_va;
        let attn_norm_va = lw.attn_norm_va;
        let wq_a = lw.wq_a;
        let q_norm_va = lw.q_norm_va;
        let wq_b = lw.wq_b;
        let wkv = lw.wkv;
        let kv_norm_va = lw.kv_norm_va;
        let attn_sink_va = lw.attn_sink_va;
        let wo_b = lw.wo_b;
        let hc_ffn_fn_va = lw.hc_ffn_fn_va;
        let hc_ffn_scale_va = lw.hc_ffn_scale_va;
        let hc_ffn_base_va = lw.hc_ffn_base_va;
        let ffn_norm_va = lw.ffn_norm_va;
        let gate_w_va = lw.gate_w_va;
        let gate_bias_va = lw.gate_bias_va;

        Self::run_mhc_pre_and_norm(
            &mut self.runner,
            self.scratch.pipe_h0.va,
            ctx.cur_pre_va,
            self.scratch.pipe_pre_b.va,
            self.scratch.pipe_mixes.va,
            self.scratch.pipe_post_w.va,
            self.scratch.pipe_comb_w.va,
            self.scratch.pipe_x_sub.va,
            self.scratch.pipe_x_norm.va,
            hc_attn_fn_va,
            hc_attn_scale_va,
            hc_attn_base_va,
            attn_norm_va,
            1,
            dim,
            self.cfg.hc_mult,
            eps,
        )?;

        // 4. Layer-(L+1) QKV + RoPE (`T=1`, writing `t0` into staged slot `win_sz` — idempotent!)
        let win_cache_va = self.backbone_caches[nl].win_kv.va;
        let kv_dst_va = win_cache_va + (win_sz as u64) * (head_dim as u64) * 2;
        Self::dispatch_linear_group(
            &mut self.runner,
            self.scratch.x_rot.va,
            &[
                (wq_a, self.scratch.qr_raw.va, self.scratch.pipe_x_norm.va, true),
                (wkv, self.scratch.kv_raw.va, self.scratch.pipe_x_norm.va, true),
            ],
            1,
        )?;
        self.runner.rms_norm_ex(
            self.scratch.qr.va,
            self.scratch.qr_raw.va,
            q_norm_va,
            1,
            self.cfg.q_lora_rank,
            eps,
            false,
            false,
        )?;
        self.runner.rms_norm_ex(
            kv_dst_va,
            self.scratch.kv_raw.va,
            kv_norm_va,
            1,
            head_dim,
            eps,
            false,
            false,
        )?;
        self.runner.exec_barrier(0);
        Self::dispatch_linear(
            &mut self.runner,
            self.scratch.x_rot.va,
            wq_b,
            self.scratch.q_buf.va,
            self.scratch.qr.va,
            1,
            true,
        )?;
        self.runner.rope_tail(
            self.scratch.q_buf.va,
            cos_va,
            sin_va,
            self.scratch.pos_ids.va,
            1,
            n_heads,
            head_dim,
            rope_dim,
            false,
        )?;
        self.runner.rope_tail(
            kv_dst_va,
            cos_va,
            sin_va,
            self.scratch.pos_ids.va,
            1,
            1,
            head_dim,
            rope_dim,
            false,
        )?;

        // 5. Layer-(L+1) CSA2 Sparse Attention (`T=1`)
        let comp_len = if ratio_next > 0 {
            (ctx.start_pos + 1) / ratio_next
        } else {
            0
        };
        if ratio_next > 0 && comp_len > 0 {
            if let Some((comp_topk_va, topk_c)) = ctx.shared_comp_topk {
                self.runner.concat_2d_i32(
                    self.scratch.full_topk_idxs.va,
                    ctx.win_idxs_va,
                    comp_topk_va,
                    1,
                    ctx.win_k,
                    topk_c,
                )?;
                let total_k = ctx.win_k + topk_c;
                let split_c = if total_k >= 256 { 4 } else { 1 };
                self.runner.csa2_sparse_attn(
                    self.scratch.attn_o.va,
                    self.scratch.q_buf.va,
                    win_cache_va,
                    ctx.shared_compress_kv_va,
                    attn_sink_va,
                    self.scratch.full_topk_idxs.va,
                    self.scratch.part_o.va,
                    self.scratch.part_ml.va,
                    1,
                    ctx.win_n,
                    comp_len,
                    total_k,
                    split_c,
                )?;
            } else {
                self.runner.csa2_sparse_attn(
                    self.scratch.attn_o.va,
                    self.scratch.q_buf.va,
                    win_cache_va,
                    win_cache_va,
                    attn_sink_va,
                    ctx.win_idxs_va,
                    self.scratch.part_o.va,
                    self.scratch.part_ml.va,
                    1,
                    ctx.win_n,
                    0,
                    ctx.win_k,
                    1,
                )?;
            }
        } else {
            self.runner.csa2_sparse_attn(
                self.scratch.attn_o.va,
                self.scratch.q_buf.va,
                win_cache_va,
                win_cache_va,
                attn_sink_va,
                ctx.win_idxs_va,
                self.scratch.part_o.va,
                self.scratch.part_ml.va,
                1,
                ctx.win_n,
                0,
                ctx.win_k,
                1,
            )?;
        }

        // 6. Layer-(L+1) Inverse RoPE + wo_a.0..7 + wo_b + Attention hc_post (`T=1`)
        self.runner.rope_tail(
            self.scratch.attn_o.va,
            cos_va,
            sin_va,
            self.scratch.pos_ids.va,
            1,
            n_heads,
            head_dim,
            rope_dim,
            true,
        )?;
        let wo_grouped = self.backbone_layers[nl].wo_a_grouped;
        if let Some(tbl) = wo_grouped.filter(|_| self.runner.has_kernel(0, "dsv41_wo_a_grouped_k10_f16")) {
            self.runner.wo_a_grouped_k10(
                self.scratch.wo_a_out.va,
                self.scratch.attn_o.va,
                tbl.trellis_ptrs_va,
                tbl.suh_ptrs_va,
                tbl.svh_ptrs_va,
                1,
            )?;
        } else {
            let mut wo_items: Vec<(LinearWeight, u64, u64, bool)> = Vec::with_capacity(self.cfg.o_groups);
            for g in 0..self.cfg.o_groups {
                let w_sl = self.backbone_layers[nl].wo_a_slices[g];
                let in_va = self.scratch.attn_o.va + (g as u64) * (group_in_dim as u64) * 2;
                let out_va = self.scratch.wo_a_out.va + (g as u64) * (self.cfg.o_lora_rank as u64) * 2;
                wo_items.push((w_sl, out_va, in_va, true));
            }
            Self::dispatch_linear_group(&mut self.runner, self.scratch.x_rot.va, &wo_items, 1)?;
        }
        Self::dispatch_linear(
            &mut self.runner,
            self.scratch.x_rot.va,
            wo_b,
            self.scratch.attn_proj.va,
            self.scratch.wo_a_out.va,
            1,
            true,
        )?;
        self.runner.hc_post(
            self.scratch.pipe_h0.va,
            self.scratch.attn_proj.va,
            self.scratch.pipe_h0.va,
            self.scratch.pipe_post_w.va,
            self.scratch.pipe_comb_w.va,
            1,
            dim,
        )?;

        // 7. Layer-(L+1) FFN mHC Pre + Norm + Router (`T=1`) -> submit `lo_ring` NVMe prefetch!
        Self::run_mhc_pre_and_norm(
            &mut self.runner,
            self.scratch.pipe_h0.va,
            self.scratch.pipe_pre_b.va,
            self.scratch.pipe_pre_a.va,
            self.scratch.pipe_mixes.va,
            self.scratch.pipe_post_w.va,
            self.scratch.pipe_comb_w.va,
            self.scratch.pipe_x_sub.va,
            self.scratch.pipe_x_norm.va,
            hc_ffn_fn_va,
            hc_ffn_scale_va,
            hc_ffn_base_va,
            ffn_norm_va,
            1,
            dim,
            self.cfg.hc_mult,
            eps,
        )?;
        self.runner.moe_gate_sqrtsoftplus(
            self.scratch.pipe_rtr_idx.va,
            self.scratch.pipe_rtr_w.va,
            self.scratch.router_scores.va,
            self.scratch.router_biased.va,
            self.scratch.pipe_x_norm.va,
            gate_w_va,
            gate_bias_va,
            1,
            self.cfg.n_routed_experts,
            dim,
            self.cfg.n_activated_experts,
            1.0 / self.cfg.gate_temp,
            self.cfg.route_scale,
        )?;
        self.runner.flush_and_wait(0)?;

        let next_idx = self
            .scratch
            .pipe_rtr_idx
            .read_i32_vec(self.cfg.n_activated_experts)?;
        let next_eids: Vec<usize> = next_idx.iter().map(|&e| e as usize).collect();
        let _ = self
            .routed_cache
            .submit_prefetch(ctx.phys_next_layer, &next_eids)?;
        Ok(())
    }

    /// Complete any pending asynchronous SDMA6 Tier-1 -> Tier-0 VRAM promotion and release its
    /// deferred Tier-1 RAM slots back into `routed_cache`.
    fn flush_pending_t0_sdma(&mut self) -> Result<(), String> {
        if let Some((tok, slots)) = self.pending_t0_sdma.take() {
            self.runner.wait(tok)?;
            self.routed_cache.release_host_slots(&slots);
        }
        Ok(())
    }

    /// Execute one routed MoE layer + shared expert using Grouped Multi-Token Packed MoE
    /// (`dsv41_packed_moe_grp_p1/p2/reduce` when any expert has `cnt >= 2`, or compact `occ=16`
    /// `p1/p2 + grp_reduce` when all active experts have `cnt == 1`), with concurrent `AMD:0`
    /// (shared_experts + Tier-0 VRAM) and `AMD:1` (Tier-1/Tier-2 DDR5 RAM) overlapped with NVMe!
    #[allow(clippy::too_many_arguments)]
    fn run_moe_layer(
        &mut self,
        is_mtp: bool,
        phys_layer: usize,
        se: SharedExpertWeights,
        n_tok: usize,
        top_k: usize,
        ffn_out_va: u64,
        lookahead_ctx: Option<CausalLookaheadCtx>,
        pred_next_prefetch: Option<(usize, &[usize], usize)>,
        moe_ms: &mut f64,
        nvme_ms: &mut f64,
        t0_hits: &mut u64,
        t1_hits: &mut u64,
        t15_hits: &mut u64,
        t2_misses: &mut u64,
        prof: &mut ProfileStats,
    ) -> Result<(), String> {
        let t_moe0 = Instant::now();
        let dim = self.cfg.dim;
        let inter = self.cfg.moe_inter_dim;
        let n_slots = n_tok * top_k;
        let do_prof = self.enable_profile;

        let top_idx = self.scratch.router_idx_shared.read_i32_vec(n_slots)?;
        let mut top_w = Self::read_f32s(&self.scratch.router_w_shared, n_slots)?;
        let mut exp_ids_usize: Vec<usize> = top_idx.iter().map(|&e| e as usize).collect();

        // Optional routing trace logger (`DSV41_DUMP_ROUTING=/path/to/trace.csv`) — logs RAW pre-gate
        // routing IDs (`D,step,layer,n_tok,e0,e1,...`) for exact lossless Belady OPT & Zipf analysis!
        if !is_mtp {
            if let Ok(trace_path) = std::env::var("DSV41_DUMP_ROUTING") {
                if !trace_path.is_empty() {
                    if let Ok(mut f) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&trace_path)
                    {
                        use std::io::Write as _;
                        let step_id = self.routed_cache.current_step();
                        let _ = write!(f, "D,{},{},{}", step_id, phys_layer, n_tok);
                        for &eid in &exp_ids_usize {
                            let _ = write!(f, ",{}", eid);
                        }
                        let _ = writeln!(f);
                    }
                }
            }
        }

        // Optional Cache-Aware Tail-Miss Gating:
        // - Main 763B decode (`!is_mtp && cur_pos > 0`): controlled by `DSV41_CACHE_GATE_RANK` /
        //   `DSV41_CACHE_GATE_WEIGHT` / `DSV41_CACHE_GATE_MIN_COV` / `DSV41_CACHE_GATE_RENORM`.
        // - DSpark MTP draft (`is_mtp`): controlled by `DSV41_MTP_GATE_RANK` (defaults to `1` when
        //   main gating is active, or `top_k` when lossless; 100% lossless for final output because
        //   763B verifies every draft token!).
        let apply_gate = if is_mtp {
            true
        } else {
            self.cur_pos > 0
        };
        if apply_gate {
            let main_gate_rank: usize = std::env::var("DSV41_CACHE_GATE_RANK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(top_k);
            let gate_rank: usize = if is_mtp {
                std::env::var("DSV41_MTP_GATE_RANK")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or_else(|| if main_gate_rank < top_k { 1 } else { top_k })
            } else {
                main_gate_rank
            };
            let gate_weight: f32 = if is_mtp {
                0.0
            } else {
                std::env::var("DSV41_CACHE_GATE_WEIGHT")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.0)
            };
            let min_cov: f32 = if is_mtp {
                0.0
            } else {
                std::env::var("DSV41_CACHE_GATE_MIN_COV")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.0)
            };
            let min_layer: usize = if is_mtp {
                0
            } else {
                std::env::var("DSV41_CACHE_GATE_MIN_LAYER")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0)
            };
            let peak_weight: f32 = if is_mtp {
                0.0
            } else {
                std::env::var("DSV41_CACHE_GATE_PEAK_W")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.0)
            };
            if phys_layer >= min_layer
                && (gate_rank < top_k || gate_weight > 0.0 || min_cov > 0.0 || peak_weight > 0.0)
            {
                let renorm = is_mtp
                    || std::env::var("DSV41_CACHE_GATE_RENORM").ok().as_deref() == Some("1");
                let n_exp = if is_mtp {
                    self.mtp_cache
                        .as_ref()
                        .map(|mc| mc.index.experts_per_layer())
                        .unwrap_or(self.cfg.n_routed_experts)
                } else {
                    self.cfg.n_routed_experts
                };
                if is_mtp {
                    let mc_opt = self.mtp_cache.as_ref();
                    apply_batch_cache_gate(
                        &mut exp_ids_usize,
                        &mut top_w,
                        n_tok,
                        top_k,
                        n_exp,
                        |eid| mc_opt.map(|mc| mc.is_resident(phys_layer, eid)).unwrap_or(false),
                        |eid| mc_opt.map(|mc| mc.expert_blob_bytes(phys_layer, eid)).unwrap_or(1),
                        gate_rank,
                        gate_weight,
                        peak_weight,
                        min_cov,
                        renorm,
                    );
                } else {
                    let rc = &self.routed_cache;
                    apply_batch_cache_gate_surv(
                        &mut exp_ids_usize,
                        &mut top_w,
                        n_tok,
                        top_k,
                        n_exp,
                        |eid| rc.is_resident(phys_layer, eid),
                        |eid| rc.expert_blob_bytes(phys_layer, eid),
                        gate_rank,
                        gate_weight,
                        peak_weight,
                        min_cov,
                        renorm,
                        &self.cur_tok_surv,
                    );
                }
            }
        }

        // Wait for any asynchronous SDMA6 Tier-1 -> Tier-0 copy from the previous layer before
        // planning this layer (by now it has already overlapped the entire previous layer's dense + attn!).
        // NOTE: do NOT call `reap_prefetch(None, false)` here — `plan_layer` selectively adopts
        // any in-flight prefetch for `phys_layer` without cancelling or blocking!
        if !is_mtp {
            self.flush_pending_t0_sdma()?;
        }

        // 1. Plan layer & immediately launch async O_DIRECT NVMe reads for Tier-2 misses
        //    Opt-in `t0`-first lookahead pipelining (`DSV41_T0_PIPE=1`, off by default because
        //    reaping `lo_ring` prefetch + recomputing `t0_t2` added +250 ms/step on real 763B!)
        let host_dev = self.runner.host_moe_dev();
        let allow_t0_pipe = std::env::var("DSV41_T0_PIPE").ok().as_deref() == Some("1");
        let enable_t0_pipe =
            allow_t0_pipe && lookahead_ctx.is_some() && !is_mtp && !do_prof && host_dev == 1 && n_tok >= 2;
        let mut plan = if is_mtp {
            let mc = self
                .mtp_cache
                .as_mut()
                .ok_or_else(|| "MTP MoE cache not loaded".to_string())?;
            mc.plan_layer(phys_layer, &exp_ids_usize)?
        } else if enable_t0_pipe {
            self.routed_cache
                .plan_layer_pipelined(phys_layer, &exp_ids_usize, top_k)?
        } else {
            self.routed_cache.plan_layer(phys_layer, &exp_ids_usize)?
        };
        *t0_hits += plan.n_t0_hits as u64;
        *t1_hits += plan.n_t1_hits as u64;
        *t15_hits += plan.n_t15_hits as u64;
        *t2_misses += plan.n_t2_misses as u64;

        let tier0_base_va = if is_mtp {
            0u64
        } else {
            self.routed_tier0_buf.as_ref().map(|b| b.va).unwrap_or(0)
        };
        let host_base_va = if is_mtp {
            self.mtp_host_buf.as_ref().map(|b| b.va).unwrap_or(0)
        } else {
            self.routed_host_buf.va
        };

        // Group active slots by unique expert per GPU tier (<= 16 slots/group)!
        // When `plan.n_t2_misses > 0` on dual-GPU (`!do_prof`):
        //   - `g0` (Tier-0 VRAM) + `g1` (Tier-1/1.5 RAM) run IMMEDIATELY in parallel with NVMe `wait_layer`!
        //   - `g0_t2` (~40% of Tier-2) + `g1_t2` (~60% of Tier-2) run IN PARALLEL across BOTH GPUs right after `wait_layer`!
        let split_t1_overlap = plan.n_t2_misses > 0 && host_dev == 1 && !do_prof;
        let (g0, g1, g0_t2_opt, g1_t2_opt) = if split_t1_overlap {
            let (s0, s1_t1, s0_t2, s1_t2) = build_grouped_moe_sides_split_t2(
                &plan.resolved,
                &top_w,
                n_tok,
                top_k,
                tier0_base_va,
                host_base_va,
                true,
            );
            (
                s0,
                s1_t1,
                if !s0_t2.blob_ptrs.is_empty() { Some(s0_t2) } else { None },
                if !s1_t2.blob_ptrs.is_empty() { Some(s1_t2) } else { None },
            )
        } else {
            let (a0, a1) = build_grouped_moe_sides_ex(
                &plan.resolved,
                &top_w,
                n_tok,
                top_k,
                tier0_base_va,
                host_base_va,
                self.runner.has_gpu1(),
            );
            (a0, a1, None, None)
        };
        let n_g0_slots = g0.slot_tok_idx.len();
        let n_g0_grps = g0.blob_ptrs.len();
        let n_g1_slots = g1.slot_tok_idx.len();
        let n_g1_grps = g1.blob_ptrs.len();
        let n_g0_t2_grps = g0_t2_opt.as_ref().map(|s| s.blob_ptrs.len()).unwrap_or(0);
        let n_g1_t2_grps = g1_t2_opt.as_ref().map(|s| s.blob_ptrs.len()).unwrap_or(0);

        prof.moe_slots_t0 += (n_g0_slots
            + g0_t2_opt.as_ref().map(|s| s.slot_tok_idx.len()).unwrap_or(0)) as u64;
        prof.moe_groups_t0 += (n_g0_grps + n_g0_t2_grps) as u64;
        prof.moe_slots_t1 += (n_g1_slots
            + g1_t2_opt.as_ref().map(|s| s.slot_tok_idx.len()).unwrap_or(0)) as u64;
        prof.moe_groups_t1 += (n_g1_grps + n_g1_t2_grps) as u64;

        if n_g0_grps > 0 {
            Self::write_u64s(&mut self.scratch.g0_blob_ptrs, &g0.blob_ptrs)?;
            Self::write_metas(&mut self.scratch.g0_metas, &g0.metas)?;
            self.scratch.g0_grp_off.write_i32_slice(&g0.grp_tok_off)?;
            self.scratch.g0_grp_cnt.write_i32_slice(&g0.grp_tok_cnt)?;
            self.scratch.g0_tok_idx.write_i32_slice(&g0.slot_tok_idx)?;
            Self::write_f32s(&mut self.scratch.g0_slot_w, &g0.slot_w)?;
            self.scratch
                .g0_tok_slot_map
                .write_i32_slice(&g0.tok_slot_map)?;
        }
        if n_g1_grps > 0 {
            Self::write_u64s(&mut self.scratch.g1_blob_ptrs, &g1.blob_ptrs)?;
            Self::write_metas(&mut self.scratch.g1_metas, &g1.metas)?;
            self.scratch.g1_grp_off.write_i32_slice(&g1.grp_tok_off)?;
            self.scratch.g1_grp_cnt.write_i32_slice(&g1.grp_tok_cnt)?;
            self.scratch.g1_tok_idx.write_i32_slice(&g1.slot_tok_idx)?;
            Self::write_f32s(&mut self.scratch.g1_slot_w, &g1.slot_w)?;
            self.scratch
                .g1_tok_slot_map
                .write_i32_slice(&g1.tok_slot_map)?;
        }
        wc_sfence();

        // 2. Kick off AMD:0 IMMEDIATELY (concurrent shared_experts.w1+w3 -> swiglu -> w2 + Tier-0 VRAM MoE)
        //    reading from L2-cached VRAM `x_norm` (ZERO uncached PCIe reads on AMD:0!)
        let t_sh = Instant::now();
        let use_fused_sh = std::env::var("DSV41_SHARED_FUSED").ok().as_deref() != Some("0")
            && self.runner.has_kernel(0, "dsv41_shared_p1_sk_k10_t1_f32")
            && self.runner.has_kernel(0, "shared_p1_reduce_had_swiglu_f16");
        if let (true, LinearWeight::Exl3(w1), LinearWeight::Exl3(w3)) = (use_fused_sh, se.w1, se.w3) {
            if w1.k2 == 10 && w3.k2 == 10 {
                self.runner.shared_p1_fused_k10(
                    self.scratch.se_mid.va,
                    self.scratch.x_norm.va,
                    w1.trellis_va,
                    w1.suh_va,
                    w1.svh_va,
                    w3.trellis_va,
                    w3.suh_va,
                    w3.svh_va,
                    inter,
                    w1.in_features,
                    n_tok,
                    self.cfg.swiglu_limit,
                )?;
            } else {
                Self::dispatch_linear_group(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    &[
                        (se.w1, self.scratch.se_gate.va, self.scratch.x_norm.va, true),
                        (se.w3, self.scratch.se_up.va, self.scratch.x_norm.va, true),
                    ],
                    n_tok,
                )?;
                self.runner.swiglu_clamp(
                    self.scratch.se_mid.va,
                    self.scratch.se_gate.va,
                    self.scratch.se_up.va,
                    n_tok * inter,
                    self.cfg.swiglu_limit,
                )?;
            }
        } else {
            Self::dispatch_linear_group(
                &mut self.runner,
                self.scratch.x_rot.va,
                &[
                    (se.w1, self.scratch.se_gate.va, self.scratch.x_norm.va, true),
                    (se.w3, self.scratch.se_up.va, self.scratch.x_norm.va, true),
                ],
                n_tok,
            )?;
            self.runner.swiglu_clamp(
                self.scratch.se_mid.va,
                self.scratch.se_gate.va,
                self.scratch.se_up.va,
                n_tok * inter,
                self.cfg.swiglu_limit,
            )?;
        }
        Self::dispatch_linear(
            &mut self.runner,
            self.scratch.x_rot.va,
            se.w2,
            self.scratch.se_out.va,
            self.scratch.se_mid.va,
            n_tok,
            true,
        )?;
        if do_prof {
            self.runner.flush_and_wait(0)?;
            prof.shared_ms += t_sh.elapsed().as_secs_f64() * 1000.0;
        }

        let t_g0 = Instant::now();
        if n_g0_grps > 0 {
            if g0.max_grp_cnt <= 1 {
                self.runner.packed_moe_compact_c1_run(
                    0,
                    self.scratch.g0_out.va,
                    self.scratch.g0_mid.va,
                    self.scratch.g0_slot_out.va,
                    self.scratch.x_norm.va,
                    self.scratch.g0_blob_ptrs.va,
                    self.scratch.g0_metas.va,
                    self.scratch.g0_tok_idx.va,
                    self.scratch.g0_slot_w.va,
                    self.scratch.g0_tok_slot_map.va,
                    n_g0_slots,
                    n_tok,
                    top_k,
                    dim,
                    inter,
                    is_mtp,
                )?;
            } else if g0.max_grp_cnt <= 6 {
                self.runner.packed_moe_grp6_run(
                    0,
                    self.scratch.g0_out.va,
                    self.scratch.g0_mid.va,
                    self.scratch.g0_slot_out.va,
                    self.scratch.x_norm.va,
                    self.scratch.g0_blob_ptrs.va,
                    self.scratch.g0_metas.va,
                    self.scratch.g0_grp_off.va,
                    self.scratch.g0_grp_cnt.va,
                    self.scratch.g0_tok_idx.va,
                    self.scratch.g0_slot_w.va,
                    self.scratch.g0_tok_slot_map.va,
                    n_g0_grps,
                    n_tok,
                    top_k,
                    dim,
                    inter,
                    is_mtp,
                )?;
            } else {
                self.runner.packed_moe_grp_run(
                    0,
                    self.scratch.g0_out.va,
                    self.scratch.g0_mid.va,
                    self.scratch.g0_slot_out.va,
                    self.scratch.x_norm.va,
                    self.scratch.g0_blob_ptrs.va,
                    self.scratch.g0_metas.va,
                    self.scratch.g0_grp_off.va,
                    self.scratch.g0_grp_cnt.va,
                    self.scratch.g0_tok_idx.va,
                    self.scratch.g0_slot_w.va,
                    self.scratch.g0_tok_slot_map.va,
                    n_g0_grps,
                    n_tok,
                    top_k,
                    dim,
                    inter,
                    is_mtp,
                )?;
            }
        }
        let tok_g0 = if do_prof {
            self.runner.flush_and_wait(0)?;
            if n_g0_grps > 0 {
                prof.moe_t0_ms += t_g0.elapsed().as_secs_f64() * 1000.0;
            }
            None
        } else {
            self.runner.submit_async(0)?
        };

        let dispatch_side_on = |runner: &mut Dsv41Runner,
                                dev: usize,
                                out_va: u64,
                                side: &GroupedMoeSide,
                                scratch: &ScratchBuffers|
         -> Result<(), String> {
            let n_slots_s = side.slot_tok_idx.len();
            let n_grps_s = side.blob_ptrs.len();
            if side.max_grp_cnt <= 1 {
                runner.packed_moe_compact_c1_run(
                    dev,
                    out_va,
                    scratch.g1_mid.va,
                    scratch.g1_slot_out.va,
                    scratch.moe_x_shared.va,
                    scratch.g1_blob_ptrs.va,
                    scratch.g1_metas.va,
                    scratch.g1_tok_idx.va,
                    scratch.g1_slot_w.va,
                    scratch.g1_tok_slot_map.va,
                    n_slots_s,
                    n_tok,
                    top_k,
                    dim,
                    inter,
                    true,
                )
            } else if side.max_grp_cnt <= 6 {
                runner.packed_moe_grp6_run(
                    dev,
                    out_va,
                    scratch.g1_mid.va,
                    scratch.g1_slot_out.va,
                    scratch.moe_x_shared.va,
                    scratch.g1_blob_ptrs.va,
                    scratch.g1_metas.va,
                    scratch.g1_grp_off.va,
                    scratch.g1_grp_cnt.va,
                    scratch.g1_tok_idx.va,
                    scratch.g1_slot_w.va,
                    scratch.g1_tok_slot_map.va,
                    n_grps_s,
                    n_tok,
                    top_k,
                    dim,
                    inter,
                    true,
                )
            } else {
                runner.packed_moe_grp_run(
                    dev,
                    out_va,
                    scratch.g1_mid.va,
                    scratch.g1_slot_out.va,
                    scratch.moe_x_shared.va,
                    scratch.g1_blob_ptrs.va,
                    scratch.g1_metas.va,
                    scratch.g1_grp_off.va,
                    scratch.g1_grp_cnt.va,
                    scratch.g1_tok_idx.va,
                    scratch.g1_slot_w.va,
                    scratch.g1_tok_slot_map.va,
                    n_grps_s,
                    n_tok,
                    top_k,
                    dim,
                    inter,
                    true,
                )
            }
        };

        // 2b. If Tier-1 overlap is active (`split_t1_overlap`), launch AMD:1 on resident Tier-1
        //     IMMEDIATELY in parallel with AMD:0 AND O_DIRECT NVMe `wait_layer`!
        let mut tok_g0 = tok_g0;
        let mut tok_g1_t1 = if split_t1_overlap && n_g1_grps > 0 {
            dispatch_side_on(&mut self.runner, 1, self.scratch.g1_out.va, &g1, &self.scratch)?;
            self.runner.submit_async(1)?
        } else {
            None
        };

        // 2c. Exact Causal 1-Layer-Ahead `t0` Lookahead Prefetch (100% of pipelined layers!):
        //     Wait ONLY for `t0`'s small `hi_ring` NVMe wave (`plan.batch_id_t0`) while `t1..t_{T-1}`
        //     are STILL saturating NVMe on `lo_ring` (`plan.batch_id`), compute `t0`'s `1..=6` misses
        //     on idle `AMD:0` (~0.4 ms), route `t0` at `L+1` (~0.7 ms), and enqueue `t0`'s exact `L+1`
        //     misses onto `lo_ring` right behind `L`'s remaining reads -> ZERO inter-layer NVMe bubbles!
        if let Some(lctx) = lookahead_ctx {
            if enable_t0_pipe && plan.batch_id.is_some() {
                if !plan.waited_t0 {
                    let t_nv0 = Instant::now();
                    self.routed_cache.wait_t0(&mut plan)?;
                    let dt0 = t_nv0.elapsed().as_secs_f64() * 1000.0;
                    *nvme_ms += dt0;
                    prof.nvme_ms += dt0;
                    crate::timeline::seg_now("nvme", "NVMe wait (token 0)", phys_layer as i32, t_nv0);
                }
                if let Some(tg0) = tok_g0.take() {
                    self.runner.wait(tg0)?;
                }
                if let Some(t1_tok) = tok_g1_t1.take() {
                    self.runner.wait(t1_tok)?;
                }

                // Compute `t0`'s own Tier-2 misses (`1..=top_k`) on `AMD:0` -> `g0_t2_out[0]`
                let mut t0_t2_ptrs = Vec::new();
                let mut t0_t2_metas = Vec::new();
                let mut t0_t2_tidx = Vec::new();
                let mut t0_t2_w = Vec::new();
                let mut t0_t2_map = vec![-1i32; top_k];
                for k in 0..top_k {
                    let pe = &plan.resolved[k];
                    if pe.tier == ResidentTier::Tier2Bounce {
                        let s_idx = t0_t2_ptrs.len() as i32;
                        t0_t2_ptrs.push(host_base_va + pe.byte_offset as u64);
                        t0_t2_metas.push(pe.entry);
                        t0_t2_tidx.push(0i32);
                        t0_t2_w.push(top_w[k]);
                        t0_t2_map[k] = s_idx;
                    }
                }
                let has_t0_t2 = !t0_t2_ptrs.is_empty();
                if has_t0_t2 {
                    Self::write_u64s(&mut self.scratch.g0_blob_ptrs, &t0_t2_ptrs)?;
                    Self::write_metas(&mut self.scratch.g0_metas, &t0_t2_metas)?;
                    self.scratch.g0_tok_idx.write_i32_slice(&t0_t2_tidx)?;
                    Self::write_f32s(&mut self.scratch.g0_slot_w, &t0_t2_w)?;
                    self.scratch.g0_tok_slot_map.write_i32_slice(&t0_t2_map)?;
                    wc_sfence();
                    self.runner.packed_moe_compact_c1_run(
                        0,
                        self.scratch.g0_t2_out.va,
                        self.scratch.g0_mid.va,
                        self.scratch.g0_slot_out.va,
                        self.scratch.x_norm.va,
                        self.scratch.g0_blob_ptrs.va,
                        self.scratch.g0_metas.va,
                        self.scratch.g0_tok_idx.va,
                        self.scratch.g0_slot_w.va,
                        self.scratch.g0_tok_slot_map.va,
                        t0_t2_ptrs.len(),
                        1,
                        top_k,
                        dim,
                        inter,
                        true,
                    )?;
                }
                self.run_t0_lookahead_prefetch(
                    lctx,
                    n_g0_grps > 0,
                    split_t1_overlap && n_g1_grps > 0,
                    has_t0_t2,
                )?;
            }
        }

        // 3. Wait for any Tier-2 NVMe reads (or adopted/cancelled prefetch batch)
        if plan.n_t2_misses > 0 || plan.batch_id_pf.is_some() {
            let t_nv = Instant::now();
            if is_mtp {
                self.mtp_cache.as_mut().unwrap().wait_layer(&mut plan)?;
            } else {
                self.routed_cache.wait_layer(&mut plan)?;
            }
            let dt = t_nv.elapsed().as_secs_f64() * 1000.0;
            *nvme_ms += dt;
            prof.nvme_ms += dt;
            crate::timeline::seg_now("nvme", if is_mtp { "NVMe wait (draft)" } else { "NVMe wait" }, phys_layer as i32, t_nv);
        }

        // 3b. Launch L+1 residual-stream NVMe prefetch IMMEDIATELY after L's NVMe wait completes
        //     so L+1 NVMe overlaps BOTH L's T2 GPU compute (`T2_g0 + T2_g1`) AND `moe_merge_hc_post`
        //     AND `L+1 dense/attn/router` (eliminating the inter-layer NVMe idle bubble!).
        //     Safe because `plan`'s Tier-0/Tier-1 slots are pinned and `submit_prefetch_capped`
        //     only draws from `free_slots` (leaving >3 reserve slots).
        if !is_mtp {
            if let Some((next_pl, pred_eids, max_pf)) = pred_next_prefetch {
                let _ = self
                    .routed_cache
                    .submit_prefetch_capped(next_pl, pred_eids, max_pf)?;
            }
        }

        // 4. Dispatch remaining host-RAM experts:
        //    - When `split_t1_overlap`: run `g0_t2` (~40% on AMD:0 over PCIe) AND `g1_t2` (~60% on AMD:1 over DDR5) IN PARALLEL!
        //    - Else: run full `g1` on `host_dev`.
        if split_t1_overlap {
            if let Some(tg0) = tok_g0.take() {
                self.runner.wait(tg0)?;
            }
            if let Some(t1_tok) = tok_g1_t1.take() {
                self.runner.wait(t1_tok)?;
            }
            if let Some(ref g0_t2) = g0_t2_opt {
                Self::write_u64s(&mut self.scratch.g0_blob_ptrs, &g0_t2.blob_ptrs)?;
                Self::write_metas(&mut self.scratch.g0_metas, &g0_t2.metas)?;
                self.scratch.g0_grp_off.write_i32_slice(&g0_t2.grp_tok_off)?;
                self.scratch.g0_grp_cnt.write_i32_slice(&g0_t2.grp_tok_cnt)?;
                self.scratch.g0_tok_idx.write_i32_slice(&g0_t2.slot_tok_idx)?;
                Self::write_f32s(&mut self.scratch.g0_slot_w, &g0_t2.slot_w)?;
                self.scratch
                    .g0_tok_slot_map
                    .write_i32_slice(&g0_t2.tok_slot_map)?;
            }
            if let Some(ref g1_t2) = g1_t2_opt {
                Self::write_u64s(&mut self.scratch.g1_blob_ptrs, &g1_t2.blob_ptrs)?;
                Self::write_metas(&mut self.scratch.g1_metas, &g1_t2.metas)?;
                self.scratch.g1_grp_off.write_i32_slice(&g1_t2.grp_tok_off)?;
                self.scratch.g1_grp_cnt.write_i32_slice(&g1_t2.grp_tok_cnt)?;
                self.scratch.g1_tok_idx.write_i32_slice(&g1_t2.slot_tok_idx)?;
                Self::write_f32s(&mut self.scratch.g1_slot_w, &g1_t2.slot_w)?;
                self.scratch
                    .g1_tok_slot_map
                    .write_i32_slice(&g1_t2.tok_slot_map)?;
            }
            wc_sfence();

            let tok_g0_t2 = if let Some(ref g0_t2) = g0_t2_opt {
                let n_slots_s = g0_t2.slot_tok_idx.len();
                let n_grps_s = g0_t2.blob_ptrs.len();
                if g0_t2.max_grp_cnt <= 1 {
                    self.runner.packed_moe_compact_c1_run(
                        0,
                        self.scratch.g0_t2_out.va,
                        self.scratch.g0_mid.va,
                        self.scratch.g0_slot_out.va,
                        self.scratch.x_norm.va,
                        self.scratch.g0_blob_ptrs.va,
                        self.scratch.g0_metas.va,
                        self.scratch.g0_tok_idx.va,
                        self.scratch.g0_slot_w.va,
                        self.scratch.g0_tok_slot_map.va,
                        n_slots_s,
                        n_tok,
                        top_k,
                        dim,
                        inter,
                        true,
                    )?;
                } else if g0_t2.max_grp_cnt <= 6 {
                    self.runner.packed_moe_grp6_run(
                        0,
                        self.scratch.g0_t2_out.va,
                        self.scratch.g0_mid.va,
                        self.scratch.g0_slot_out.va,
                        self.scratch.x_norm.va,
                        self.scratch.g0_blob_ptrs.va,
                        self.scratch.g0_metas.va,
                        self.scratch.g0_grp_off.va,
                        self.scratch.g0_grp_cnt.va,
                        self.scratch.g0_tok_idx.va,
                        self.scratch.g0_slot_w.va,
                        self.scratch.g0_tok_slot_map.va,
                        n_grps_s,
                        n_tok,
                        top_k,
                        dim,
                        inter,
                        true,
                    )?;
                } else {
                    self.runner.packed_moe_grp_run(
                        0,
                        self.scratch.g0_t2_out.va,
                        self.scratch.g0_mid.va,
                        self.scratch.g0_slot_out.va,
                        self.scratch.x_norm.va,
                        self.scratch.g0_blob_ptrs.va,
                        self.scratch.g0_metas.va,
                        self.scratch.g0_grp_off.va,
                        self.scratch.g0_grp_cnt.va,
                        self.scratch.g0_tok_idx.va,
                        self.scratch.g0_slot_w.va,
                        self.scratch.g0_tok_slot_map.va,
                        n_grps_s,
                        n_tok,
                        top_k,
                        dim,
                        inter,
                        true,
                    )?;
                }
                self.runner.submit_async(0)?
            } else {
                None
            };
            let tok_g1_t2 = if let Some(ref g1_t2) = g1_t2_opt {
                dispatch_side_on(
                    &mut self.runner,
                    1,
                    self.scratch.g1_t2_out.va,
                    g1_t2,
                    &self.scratch,
                )?;
                self.runner.submit_async(1)?
            } else {
                None
            };
            // Overlap non-promoting Tier-2 -> Tier-1.5 CPU-RAM admission with BOTH GPUs!
            if !is_mtp {
                self.routed_cache.admit_t2_to_tier15(&mut plan);
            }
            if let Some(tg02) = tok_g0_t2 {
                self.runner.wait(tg02)?;
            }
            if let Some(tg12) = tok_g1_t2 {
                self.runner.wait(tg12)?;
            }
        } else if n_g1_grps > 0 {
            let t_g1 = Instant::now();
            if host_dev == 1 {
                dispatch_side_on(&mut self.runner, 1, self.scratch.g1_out.va, &g1, &self.scratch)?;
                let tok_g1 = self.runner.submit_async(1)?;
                if let Some(tg0) = tok_g0 {
                    self.runner.wait(tg0)?;
                }
                if let Some(tg1) = tok_g1 {
                    self.runner.wait(tg1)?;
                }
                if do_prof {
                    prof.moe_t1_ms += t_g1.elapsed().as_secs_f64() * 1000.0;
                }
            } else {
                if let Some(tg0) = tok_g0 {
                    self.runner.wait(tg0)?;
                }
                dispatch_side_on(&mut self.runner, 0, self.scratch.g1_out.va, &g1, &self.scratch)?;
                self.runner.flush_and_wait(0)?;
                if do_prof {
                    prof.moe_t1_ms += t_g1.elapsed().as_secs_f64() * 1000.0;
                }
            }
        } else if let Some(tg0) = tok_g0 {
            self.runner.wait(tg0)?;
        }

        // 5. Unpin + zero-copy promote Tier-2 misses into Tier-1 RAM now that GPU finished reading
        if is_mtp {
            self.mtp_cache.as_mut().unwrap().finish_layer(&mut plan)?;
        } else {
            self.routed_cache.finish_layer(&mut plan)?;
            // Dynamically promote hot Tier-1 RAM experts (`hits >= 3`) into Tier-0 VRAM via ASYNC SDMA6,
            // overlapping the PCIe transfer with the NEXT layer's dense + attention + router!
            if let Some(ref t0_buf) = self.routed_tier0_buf {
                let (promos, deferred_free) =
                    self.routed_cache.promote_hot_t1_to_t0_deferred(&plan, 3, 2);
                if !promos.is_empty() {
                    let t0_va = t0_buf.va;
                    let h_va = self.routed_host_buf.va;
                    let sdma_list: Vec<(u64, u64, usize)> = promos
                        .into_iter()
                        .map(|(dst_is_vram, dst_off, src_off, len)| {
                            if dst_is_vram {
                                (t0_va + dst_off as u64, h_va + src_off as u64, len)
                            } else {
                                (h_va + dst_off as u64, t0_va + src_off as u64, len)
                            }
                        })
                        .collect();
                    if let Some(tok) = self.runner.sdma_copies_async(0, &sdma_list)? {
                        self.pending_t0_sdma = Some((tok, deferred_free));
                    } else {
                        self.routed_cache.release_host_slots(&deferred_free);
                    }
                }
            }
        }

        // 6. Fused MoE merge (0..4 F32 partials + se_out) + FFN mHC Post residual update in 1 kernel!
        let mut partials = [0u64; 4];
        let mut n_part = 0usize;
        if n_g0_grps > 0 {
            partials[n_part] = self.scratch.g0_out.va;
            n_part += 1;
        }
        if n_g1_grps > 0 {
            partials[n_part] = self.scratch.g1_out.va;
            n_part += 1;
        }
        if n_g0_t2_grps > 0 {
            partials[n_part] = self.scratch.g0_t2_out.va;
            n_part += 1;
        }
        if n_g1_t2_grps > 0 {
            partials[n_part] = self.scratch.g1_t2_out.va;
            n_part += 1;
        }
        let _ = (ffn_out_va, n_part);
        self.runner.moe_merge_hc_post(
            self.scratch.h_buf.va,
            self.scratch.h_buf.va,
            self.scratch.se_out.va,
            partials[0],
            partials[1],
            partials[2],
            partials[3],
            self.scratch.hc_post_w.va,
            self.scratch.hc_comb_w.va,
            n_tok,
            dim,
        )?;

        *moe_ms += t_moe0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Execute Dense + Attention + Indexer + FFN-norm + MoE Router for a contiguous token slice
    /// `[tok_off .. tok_off + tok_n)` of a multi-token speculative verify batch (`start_pos > 0`,
    /// `commit_kv == false`, `tree == None`) on `AMD:0`, returning `(exp_ids_usize, top_w)`.
    #[allow(clippy::too_many_arguments)]
    fn run_layer_dense_and_route_slice(
        &mut self,
        l: usize,
        tok_off: usize,
        tok_n: usize,
        start_pos: usize,
        total_n_tok: usize,
        has_engram: bool,
        need_main_hidden: bool,
        use_ced_mask: bool,
        wstate: &mut WaveAttnState,
    ) -> Result<(Vec<usize>, Vec<f32>), String> {
        let dim = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let hc_mult = self.cfg.hc_mult;
        let win_sz = self.cfg.window_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.rope_head_dim;
        let n_heads = self.cfg.n_heads;
        let idx_heads = self.cfg.index_n_heads;
        let idx_hdim = self.cfg.index_head_dim;
        let idx_topk = self.cfg.index_topk;
        let cand_src = self.cfg.candidate_source_layer;
        let group_in_dim = (n_heads * head_dim) / self.cfg.o_groups;
        let top_k = self.cfg.n_activated_experts;
        let max_comp_len = self.cfg.max_seq_len + 64;

        let wave_start_pos = start_pos + tok_off;
        let h_va = self.scratch.h_buf.va + (tok_off as u64) * ((hc_mult * dim * 2) as u64);
        let cur_pre_va = self.scratch.pre_mix_a.va + (tok_off as u64) * ((hc_mult * 4) as u64);
        let nxt_pre_va = self.scratch.pre_mix_b.va + (tok_off as u64) * ((hc_mult * 4) as u64);
        let hc_post_va = self.scratch.hc_post_w.va + (tok_off as u64) * ((hc_mult * 4) as u64);
        let hc_comb_va =
            self.scratch.hc_comb_w.va + (tok_off as u64) * ((hc_mult * hc_mult * 4) as u64);
        let x_norm_va = self.scratch.x_norm.va + (tok_off as u64) * ((dim * 2) as u64);
        let moe_x_va = self.scratch.moe_x_shared.va + (tok_off as u64) * ((dim * 2) as u64);
        let pos_va = self.scratch.pos_ids.va + (tok_off as u64) * 4;

        let ratio = self.cfg.compress_ratio(l);
        let is_kv_src = self.cfg.kv_source_layers.contains(&l);
        let is_idx_src = self.cfg.index_source_layers.contains(&l);
        let (cos_va, sin_va) = if ratio > 0 {
            (self.rope_comp_cos.va, self.rope_comp_sin.va)
        } else {
            (self.rope_base_cos.va, self.rope_base_sin.va)
        };

        // 2a. Engram gated residual injection (L1, L14)
        if has_engram {
            if let Some(ref eg) = self.backbone_layers[l].engram {
                let emb_stride = (self.cfg.engram_n_hash_cols() * self.cfg.engram_head_dim * 2) as u64;
                let emb_va = (if l == self.cfg.engram_layer_ids[0] {
                    self.scratch.engram_l1.va
                } else {
                    self.scratch.engram_l14.va
                }) + (tok_off as u64) * emb_stride;
                Self::dispatch_linear(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    eg.wkv,
                    self.scratch.engram_kv.va,
                    emb_va,
                    tok_n,
                    true,
                )?;
                self.runner.engram_gate_add(
                    h_va,
                    h_va,
                    self.scratch.engram_kv.va,
                    eg.q_weight_va,
                    eg.k_weight_va,
                    pos_va,
                    tok_n,
                    dim,
                    false,
                    eps,
                )?;
            }
        }

        // 2b. DSpark target tap (L37, L38, L39: mean over 4 mHC streams BEFORE layer!)
        if need_main_hidden {
            if let Some(tap_idx) = self.cfg.dspark_target_layer_ids.iter().position(|&id| id == l)
            {
                let stride = self.cfg.dspark_target_layer_ids.len() * dim;
                let main_h_va = self.scratch.main_hidden.va + (tok_off as u64) * ((stride * 2) as u64);
                self.runner.hc_mean_tap(
                    main_h_va,
                    h_va,
                    tok_n,
                    dim,
                    stride,
                    tap_idx * dim,
                )?;
            }
        }

        // 2c. Attention mHC Pre + RMSNorm
        let lw = &self.backbone_layers[l];
        let hc_attn_fn_va = lw.hc_attn_fn_va;
        let hc_attn_scale_va = lw.hc_attn_scale_va;
        let hc_attn_base_va = lw.hc_attn_base_va;
        let attn_norm_va = lw.attn_norm_va;
        let wq_a = lw.wq_a;
        let q_norm_va = lw.q_norm_va;
        let wq_b = lw.wq_b;
        let wkv = lw.wkv;
        let kv_norm_va = lw.kv_norm_va;
        let attn_sink_va = lw.attn_sink_va;
        let wo_b = lw.wo_b;
        let hc_ffn_fn_va = lw.hc_ffn_fn_va;
        let hc_ffn_scale_va = lw.hc_ffn_scale_va;
        let hc_ffn_base_va = lw.hc_ffn_base_va;
        let ffn_norm_va = lw.ffn_norm_va;
        let gate_w_va = lw.gate_w_va;
        let gate_bias_va = lw.gate_bias_va;

        Self::run_mhc_pre_and_norm(
            &mut self.runner,
            h_va,
            cur_pre_va,
            nxt_pre_va,
            self.scratch.hc_mixes.va,
            hc_post_va,
            hc_comb_va,
            self.scratch.x_sub.va,
            x_norm_va,
            hc_attn_fn_va,
            hc_attn_scale_va,
            hc_attn_base_va,
            attn_norm_va,
            tok_n,
            dim,
            hc_mult,
            eps,
        )?;

        // 2d. CSA2 Q & Window KV (+ optional compressor wkv/wgate) CONCURRENT projections + RoPE
        let win_cache_va = self.backbone_caches[l].win_kv.va;
        let kv_dst_va = win_cache_va + ((win_sz + tok_off) as u64) * ((head_dim * 2) as u64);

        let mut qkv_items: Vec<(LinearWeight, u64, u64, bool)> = Vec::with_capacity(4);
        qkv_items.push((wq_a, self.scratch.qr_raw.va, x_norm_va, true));
        qkv_items.push((wkv, self.scratch.kv_raw.va, x_norm_va, true));
        if ratio > 0 && is_kv_src {
            let comp_w = self.backbone_layers[l]
                .compressor
                .as_ref()
                .ok_or_else(|| format!("missing compressor weights on L{}", l))?;
            if ratio > 1 {
                let kv_in_va = self.backbone_caches[l].spec_comp_kv_in.as_ref().unwrap().va
                    + (tok_off as u64) * ((head_dim * 4) as u64);
                let sc_in_va = self.backbone_caches[l].spec_comp_score_in.as_ref().unwrap().va
                    + (tok_off as u64) * ((head_dim * 4) as u64);
                qkv_items.push((comp_w.wkv, kv_in_va, x_norm_va, false));
                qkv_items.push((comp_w.wgate.unwrap(), sc_in_va, x_norm_va, false));
            } else {
                qkv_items.push((comp_w.wkv, self.scratch.latent_raw.va, x_norm_va, true));
            }
        }
        Self::dispatch_linear_group(&mut self.runner, self.scratch.x_rot.va, &qkv_items, tok_n)?;

        self.runner.rms_norm_ex(
            self.scratch.qr.va,
            self.scratch.qr_raw.va,
            q_norm_va,
            tok_n,
            self.cfg.q_lora_rank,
            eps,
            false,
            false,
        )?;
        self.runner.rms_norm_ex(
            kv_dst_va,
            self.scratch.kv_raw.va,
            kv_norm_va,
            tok_n,
            head_dim,
            eps,
            false,
            false,
        )?;
        self.runner.exec_barrier(0);

        Self::dispatch_linear(
            &mut self.runner,
            self.scratch.x_rot.va,
            wq_b,
            self.scratch.q_buf.va,
            self.scratch.qr.va,
            tok_n,
            true,
        )?;
        self.runner.rope_tail_ex(
            self.scratch.q_buf.va,
            cos_va,
            sin_va,
            pos_va,
            tok_n,
            n_heads,
            head_dim,
            rope_dim,
            false,
            false,
        )?;
        self.runner.rope_tail_ex(
            kv_dst_va,
            cos_va,
            sin_va,
            pos_va,
            tok_n,
            1,
            head_dim,
            rope_dim,
            false,
            true,
        )?;

        let win_n = win_sz + total_n_tok;
        let win_k = win_sz;
        let win_idxs_va = (if use_ced_mask && l > cand_src {
            self.scratch.win_topk_ced_cpu.va
        } else {
            self.scratch.win_topk_cpu.va
        }) + (tok_off as u64) * ((win_sz * 4) as u64);

        // 2e. Compressed KV & Two-Level Indexer (layers 2..39)
        let compress_len = if ratio > 0 {
            (wave_start_pos + tok_n) / ratio
        } else {
            0
        };
        let prev_compress_len = if ratio > 0 { wave_start_pos / ratio } else { 0 };
        let n_new_groups = compress_len.saturating_sub(prev_compress_len);

        if ratio > 0 {
            let comp_pos_va = if ratio == 2 {
                let base_prev = start_pos / 2;
                let off_g = prev_compress_len.saturating_sub(base_prev);
                self.scratch.comp_pos_r2.va + (off_g as u64) * 4
            } else {
                self.scratch.comp_pos_r1.va + (tok_off as u64) * 4
            };

            if is_kv_src {
                let comp_w = self.backbone_layers[l]
                    .compressor
                    .as_ref()
                    .ok_or_else(|| format!("missing compressor weights on L{}", l))?;
                let c_norm_va = comp_w.norm_va;

                if ratio > 1 {
                    let kv_in_va = self.backbone_caches[l].spec_comp_kv_in.as_ref().unwrap().va
                        + (tok_off as u64) * ((head_dim * 4) as u64);
                    let sc_in_va = self.backbone_caches[l].spec_comp_score_in.as_ref().unwrap().va
                        + (tok_off as u64) * ((head_dim * 4) as u64);
                    let kv_st_va = self.backbone_caches[l].comp_kv_state.as_ref().unwrap().va;
                    let sc_st_va = self.backbone_caches[l].comp_score_state.as_ref().unwrap().va;
                    let mut g_out = 0usize;
                    for t in 0..tok_n {
                        let p = wave_start_pos + t;
                        let out_va =
                            self.scratch.latent_buf.va + (g_out as u64) * ((head_dim * 2) as u64);
                        self.runner.compressor_r2_pool(
                            out_va,
                            kv_st_va,
                            sc_st_va,
                            kv_in_va + (t as u64) * ((head_dim * 4) as u64),
                            sc_in_va + (t as u64) * ((head_dim * 4) as u64),
                            c_norm_va,
                            1,
                            p,
                            head_dim,
                            eps,
                        )?;
                        if (p + 1) % ratio == 0 {
                            g_out += 1;
                        }
                    }
                } else {
                    // ratio == 1 (L20)
                    self.runner.rms_norm(
                        self.scratch.latent_buf.va,
                        self.scratch.latent_raw.va,
                        c_norm_va,
                        tok_n,
                        head_dim,
                        eps,
                        false,
                    )?;
                }
                wstate.shared_compress_kv_va = self.backbone_caches[l].comp_kv.as_ref().unwrap().va;
            }

            if is_idx_src {
                let idx_w = self.backbone_layers[l]
                    .indexer
                    .as_ref()
                    .ok_or_else(|| format!("missing indexer weights on L{}", l))?;
                let iwq_b = idx_w.wq_b;
                let iwproj_va = idx_w.weights_proj_va;
                let iwk = idx_w.wk;
                let ikn_va = idx_w.k_norm_va;

                if is_kv_src {
                    let k_cache_va = self.backbone_caches[l].index_k.as_ref().unwrap().va;
                    if n_new_groups > 0 {
                        let dst_k_va =
                            k_cache_va + (prev_compress_len as u64) * ((idx_hdim * 2) as u64);
                        Self::dispatch_linear(
                            &mut self.runner,
                            self.scratch.x_rot.va,
                            iwk.unwrap(),
                            self.scratch.idx_k_raw.va,
                            self.scratch.latent_buf.va,
                            n_new_groups,
                            true,
                        )?;
                        self.runner.rms_norm(
                            dst_k_va,
                            self.scratch.idx_k_raw.va,
                            ikn_va.unwrap(),
                            n_new_groups,
                            idx_hdim,
                            eps,
                            false,
                        )?;
                        self.runner.rope_tail(
                            dst_k_va,
                            cos_va,
                            sin_va,
                            comp_pos_va,
                            n_new_groups,
                            1,
                            idx_hdim,
                            rope_dim,
                            false,
                        )?;
                    }
                    wstate.shared_index_k_va = k_cache_va;
                }

                if compress_len > 0 {
                    Self::dispatch_linear(
                        &mut self.runner,
                        self.scratch.x_rot.va,
                        iwq_b,
                        self.scratch.idx_q.va,
                        self.scratch.qr.va,
                        tok_n,
                        true,
                    )?;
                    self.runner.rope_tail(
                        self.scratch.idx_q.va,
                        cos_va,
                        sin_va,
                        pos_va,
                        tok_n,
                        idx_heads,
                        idx_hdim,
                        rope_dim,
                        false,
                    )?;
                    let w_scale = (idx_hdim as f32).powf(-0.5) * (idx_heads as f32).powf(-0.5);
                    self.runner.indexer_weights_scale(
                        self.scratch.idx_w.va,
                        x_norm_va,
                        iwproj_va,
                        tok_n,
                        idx_heads,
                        dim,
                        w_scale,
                    )?;
                    self.runner.csa2_indexer_score(
                        self.scratch.idx_scores.va,
                        self.scratch.idx_q.va,
                        wstate.shared_index_k_va,
                        self.scratch.idx_w.va,
                        tok_n,
                        compress_len,
                    )?;
                    let mode = if l == cand_src {
                        1
                    } else if l > cand_src {
                        2
                    } else {
                        0
                    };
                    let topk_c = idx_topk.min(compress_len);
                    let comp_topk_va = (if ratio == 2 {
                        self.scratch.comp_topk_r2.va
                    } else {
                        self.scratch.comp_topk_r1.va
                    }) + (tok_off as u64) * ((idx_topk * 4) as u64);
                    let cand_mask_va =
                        self.scratch.cand_mask.va + (tok_off as u64) * (max_comp_len as u64);
                    self.runner.indexer_mask_candidate_topk(
                        comp_topk_va,
                        self.scratch.idx_scores.va,
                        cand_mask_va,
                        tok_n,
                        compress_len,
                        wave_start_pos as i32,
                        ratio,
                        idx_topk,
                        win_n,
                        mode,
                        self.cfg.candidate_topk_blocks,
                        self.cfg.candidate_block_size,
                    )?;
                    wstate.shared_comp_topk = Some((comp_topk_va, topk_c));
                } else {
                    wstate.shared_comp_topk = None;
                }
            }

            if is_kv_src && n_new_groups > 0 {
                let dst_c_va = wstate.shared_compress_kv_va
                    + (prev_compress_len as u64) * ((head_dim * 2) as u64);
                self.runner.transpose_tgd(
                    dst_c_va,
                    self.scratch.latent_buf.va,
                    1,
                    1,
                    n_new_groups * head_dim,
                )?;
                self.runner.rope_tail(
                    dst_c_va,
                    cos_va,
                    sin_va,
                    comp_pos_va,
                    n_new_groups,
                    1,
                    head_dim,
                    rope_dim,
                    false,
                )?;
            }
        }

        // 2f. CSA2 Sparse Attention
        if ratio > 0 && compress_len > 0 {
            if let Some((comp_topk_va, topk_c)) = wstate.shared_comp_topk {
                self.runner.concat_2d_i32(
                    self.scratch.full_topk_idxs.va,
                    win_idxs_va,
                    comp_topk_va,
                    tok_n,
                    win_k,
                    topk_c,
                )?;
                let total_k = win_k + topk_c;
                let split_c = if total_k >= 256 && tok_n <= 6 {
                    4
                } else if total_k >= 256 && tok_n <= 12 {
                    2
                } else {
                    1
                };
                self.runner.csa2_sparse_attn(
                    self.scratch.attn_o.va,
                    self.scratch.q_buf.va,
                    win_cache_va,
                    wstate.shared_compress_kv_va,
                    attn_sink_va,
                    self.scratch.full_topk_idxs.va,
                    self.scratch.part_o.va,
                    self.scratch.part_ml.va,
                    tok_n,
                    win_n,
                    compress_len,
                    total_k,
                    split_c,
                )?;
            } else {
                self.runner.csa2_sparse_attn(
                    self.scratch.attn_o.va,
                    self.scratch.q_buf.va,
                    win_cache_va,
                    win_cache_va,
                    attn_sink_va,
                    win_idxs_va,
                    self.scratch.part_o.va,
                    self.scratch.part_ml.va,
                    tok_n,
                    win_n,
                    0,
                    win_k,
                    1,
                )?;
            }
        } else {
            self.runner.csa2_sparse_attn(
                self.scratch.attn_o.va,
                self.scratch.q_buf.va,
                win_cache_va,
                win_cache_va,
                attn_sink_va,
                win_idxs_va,
                self.scratch.part_o.va,
                self.scratch.part_ml.va,
                tok_n,
                win_n,
                0,
                win_k,
                1,
            )?;
        }

        // 2g. Inverse RoPE + grouped wo_a + wo_b + Attention mHC Post
        self.runner.rope_tail(
            self.scratch.attn_o.va,
            cos_va,
            sin_va,
            pos_va,
            tok_n,
            n_heads,
            head_dim,
            rope_dim,
            true,
        )?;
        let wo_grouped = self.backbone_layers[l].wo_a_grouped;
        if let Some(tbl) = wo_grouped
            .filter(|_| tok_n <= 16 && self.runner.has_kernel(0, "dsv41_wo_a_grouped_k10_f16"))
        {
            self.runner.wo_a_grouped_k10(
                self.scratch.wo_a_out.va,
                self.scratch.attn_o.va,
                tbl.trellis_ptrs_va,
                tbl.suh_ptrs_va,
                tbl.svh_ptrs_va,
                tok_n,
            )?;
        } else {
            self.runner.transpose_tgd(
                self.scratch.attn_o_t.va,
                self.scratch.attn_o.va,
                tok_n,
                self.cfg.o_groups,
                group_in_dim,
            )?;
            let mut wo_items: Vec<(LinearWeight, u64, u64, bool)> =
                Vec::with_capacity(self.cfg.o_groups);
            for g in 0..self.cfg.o_groups {
                let w_sl = self.backbone_layers[l].wo_a_slices[g];
                let in_va = self.scratch.attn_o_t.va
                    + (g as u64) * ((tok_n * group_in_dim * 2) as u64);
                let out_va = self.scratch.wo_a_out_t.va
                    + (g as u64) * ((tok_n * self.cfg.o_lora_rank * 2) as u64);
                wo_items.push((w_sl, out_va, in_va, true));
            }
            Self::dispatch_linear_group(&mut self.runner, self.scratch.x_rot.va, &wo_items, tok_n)?;
            self.runner.transpose_tgd(
                self.scratch.wo_a_out.va,
                self.scratch.wo_a_out_t.va,
                self.cfg.o_groups,
                tok_n,
                self.cfg.o_lora_rank,
            )?;
        }
        Self::dispatch_linear(
            &mut self.runner,
            self.scratch.x_rot.va,
            wo_b,
            self.scratch.attn_proj.va,
            self.scratch.wo_a_out.va,
            tok_n,
            true,
        )?;
        self.runner.hc_post(
            h_va,
            self.scratch.attn_proj.va,
            h_va,
            hc_post_va,
            hc_comb_va,
            tok_n,
            dim,
        )?;

        // 2h. FFN mHC Pre + Norm -> moe_x_shared[tok_off..] + MoE Router
        Self::run_mhc_pre_and_norm(
            &mut self.runner,
            h_va,
            nxt_pre_va,
            cur_pre_va,
            self.scratch.hc_mixes.va,
            hc_post_va,
            hc_comb_va,
            self.scratch.x_sub.va,
            x_norm_va,
            hc_ffn_fn_va,
            hc_ffn_scale_va,
            hc_ffn_base_va,
            ffn_norm_va,
            tok_n,
            dim,
            hc_mult,
            eps,
        )?;
        self.runner.vec_add_ex(
            0,
            VecAddKind::F16,
            moe_x_va,
            x_norm_va,
            self.scratch.zeros_vram.va,
            tok_n * dim,
            false,
        )?;
        self.runner.moe_gate_sqrtsoftplus(
            self.scratch.router_idx_shared.va,
            self.scratch.router_w_shared.va,
            self.scratch.router_scores.va,
            self.scratch.router_biased.va,
            x_norm_va,
            gate_w_va,
            gate_bias_va,
            tok_n,
            self.cfg.n_routed_experts,
            dim,
            top_k,
            1.0 / self.cfg.gate_temp,
            self.cfg.route_scale,
        )?;

        self.runner.flush_and_wait(0)?;

        let n_slots = tok_n * top_k;
        let top_idx = self.scratch.router_idx_shared.read_i32_vec(n_slots)?;
        let top_w = Self::read_f32s(&self.scratch.router_w_shared, n_slots)?;
        let exp_ids_usize: Vec<usize> = top_idx.iter().map(|&e| e as usize).collect();
        Ok((exp_ids_usize, top_w))
    }

    /// MoE Phase 1 for a 2-wave slice `[tok_off .. tok_off + tok_n)`:
    /// optional cache-gate -> `plan_layer_with_inflight` (queues NVMe immediately, borrowing any
    /// `inflight_misses` from Wave A with ZERO duplicate reads!) -> async `shared_experts + T0`
    /// on `AMD:0` and async `T1` on `AMD:1`!
    #[allow(clippy::too_many_arguments)]
    fn run_layer_moe_phase1_slice(
        &mut self,
        l: usize,
        tok_off: usize,
        tok_n: usize,
        total_n_tok: usize,
        mut exp_ids_usize: Vec<usize>,
        mut top_w: Vec<f32>,
        inflight_misses: &[(usize, SlotLoc)],
        defer_g1: bool,
        moe_ms: &mut f64,
        t0_hits: &mut u64,
        t1_hits: &mut u64,
        t15_hits: &mut u64,
        t2_misses: &mut u64,
        prof: &mut ProfileStats,
    ) -> Result<WaveMoePending, String> {
        let t_p1 = Instant::now();
        let dim = self.cfg.dim;
        let inter = self.cfg.moe_inter_dim;
        let top_k = self.cfg.n_activated_experts;
        let num_phys_layers = self.routed_cache.index.num_layers().max(1);
        let phys_layer = l % num_phys_layers;

        // Optional cache-aware tail-miss gating (treats Wave A's in-flight misses as 0-cost resident!)
        if self.cur_pos > 0 {
            let gate_rank: usize = std::env::var("DSV41_CACHE_GATE_RANK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(top_k);
            let gate_weight: f32 = std::env::var("DSV41_CACHE_GATE_WEIGHT")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0);
            let min_cov: f32 = std::env::var("DSV41_CACHE_GATE_MIN_COV")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0);
            let min_layer: usize = std::env::var("DSV41_CACHE_GATE_MIN_LAYER")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let peak_weight: f32 = std::env::var("DSV41_CACHE_GATE_PEAK_W")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0);
            if phys_layer >= min_layer
                && (gate_rank < top_k || gate_weight > 0.0 || min_cov > 0.0 || peak_weight > 0.0)
            {
                let renorm =
                    std::env::var("DSV41_CACHE_GATE_RENORM").ok().as_deref() == Some("1");
                let rc = &self.routed_cache;
                let surv_slice: &[f32] = if tok_off + tok_n <= self.cur_tok_surv.len() {
                    &self.cur_tok_surv[tok_off..tok_off + tok_n]
                } else {
                    &[]
                };
                apply_batch_cache_gate_surv(
                    &mut exp_ids_usize,
                    &mut top_w,
                    tok_n,
                    top_k,
                    self.cfg.n_routed_experts,
                    |eid| {
                        if rc.is_resident(phys_layer, eid) {
                            return true;
                        }
                        if !inflight_misses.is_empty() {
                            let fk = rc.index.flat_key(phys_layer, eid);
                            if inflight_misses.iter().any(|&(mk, _)| mk == fk) {
                                return true;
                            }
                        }
                        false
                    },
                    |eid| rc.expert_blob_bytes(phys_layer, eid),
                    gate_rank,
                    gate_weight,
                    peak_weight,
                    min_cov,
                    renorm,
                    surv_slice,
                );
            }
        }

        // Ensure any prior async Tier-1 -> Tier-0 SDMA6 transfer is complete before planning
        self.flush_pending_t0_sdma()?;

        // Submit NVMe reads immediately (deduping Wave B against Wave A's in-flight misses!)
        let plan = self.routed_cache.plan_layer_with_inflight(
            phys_layer,
            &exp_ids_usize,
            inflight_misses,
            total_n_tok * top_k,
        )?;
        *t0_hits += plan.n_t0_hits as u64;
        *t1_hits += plan.n_t1_hits as u64;
        *t15_hits += plan.n_t15_hits as u64;
        *t2_misses += plan.n_t2_misses as u64;

        let tier0_base_va = self.routed_tier0_buf.as_ref().map(|b| b.va).unwrap_or(0);
        let host_base_va = self.routed_host_buf.va;

        // In 2-wave pipelining, AMD:0 is busy with dense+attn+shared+T0 while AMD:1 (75 GB/s DDR5)
        // has abundant headroom -> keep 100% of Tier-2 on AMD:1 (`split_host_for_dual_gpu = false`)
        // so AMD:0 NEVER stalls on slow PCIe T2 experts or `wait(tok_g0)`!
        // `DSV41_2WAVE_T2_SPLIT=1` opts into the single-wave ~40/60 AMD:0/AMD:1 Tier-2 split for A/B tests.
        let split_t2_2wave = std::env::var("DSV41_2WAVE_T2_SPLIT").ok().as_deref() == Some("1");
        let (g0, g1, g0_t2_raw, g1_t2_raw) = build_grouped_moe_sides_split_t2(
            &plan.resolved,
            &top_w,
            tok_n,
            top_k,
            tier0_base_va,
            host_base_va,
            split_t2_2wave,
        );
        let g0_t2_opt = if !g0_t2_raw.blob_ptrs.is_empty() {
            Some(g0_t2_raw)
        } else {
            None
        };
        let g1_t2_opt = if !g1_t2_raw.blob_ptrs.is_empty() {
            Some(g1_t2_raw)
        } else {
            None
        };

        let n_g0_slots = g0.slot_tok_idx.len();
        let n_g0_grps = g0.blob_ptrs.len();
        let n_g1_slots = g1.slot_tok_idx.len();
        let n_g1_grps = g1.blob_ptrs.len();

        prof.moe_slots_t0 += (n_g0_slots
            + g0_t2_opt.as_ref().map(|s| s.slot_tok_idx.len()).unwrap_or(0)) as u64;
        prof.moe_groups_t0 +=
            (n_g0_grps + g0_t2_opt.as_ref().map(|s| s.blob_ptrs.len()).unwrap_or(0)) as u64;
        prof.moe_slots_t1 += (n_g1_slots
            + g1_t2_opt.as_ref().map(|s| s.slot_tok_idx.len()).unwrap_or(0)) as u64;
        prof.moe_groups_t1 +=
            (n_g1_grps + g1_t2_opt.as_ref().map(|s| s.blob_ptrs.len()).unwrap_or(0)) as u64;

        if n_g0_grps > 0 {
            Self::write_u64s(&mut self.scratch.g0_blob_ptrs, &g0.blob_ptrs)?;
            Self::write_metas(&mut self.scratch.g0_metas, &g0.metas)?;
            self.scratch.g0_grp_off.write_i32_slice(&g0.grp_tok_off)?;
            self.scratch.g0_grp_cnt.write_i32_slice(&g0.grp_tok_cnt)?;
            self.scratch.g0_tok_idx.write_i32_slice(&g0.slot_tok_idx)?;
            Self::write_f32s(&mut self.scratch.g0_slot_w, &g0.slot_w)?;
            self.scratch
                .g0_tok_slot_map
                .write_i32_slice(&g0.tok_slot_map)?;
        }
        let submit_g1_now = n_g1_grps > 0 && !defer_g1;
        if submit_g1_now {
            Self::write_u64s(&mut self.scratch.g1_blob_ptrs, &g1.blob_ptrs)?;
            Self::write_metas(&mut self.scratch.g1_metas, &g1.metas)?;
            self.scratch.g1_grp_off.write_i32_slice(&g1.grp_tok_off)?;
            self.scratch.g1_grp_cnt.write_i32_slice(&g1.grp_tok_cnt)?;
            self.scratch.g1_tok_idx.write_i32_slice(&g1.slot_tok_idx)?;
            Self::write_f32s(&mut self.scratch.g1_slot_w, &g1.slot_w)?;
            self.scratch
                .g1_tok_slot_map
                .write_i32_slice(&g1.tok_slot_map)?;
        }
        wc_sfence();

        let x_norm_va = self.scratch.x_norm.va + (tok_off as u64) * ((dim * 2) as u64);
        let moe_x_va = self.scratch.moe_x_shared.va + (tok_off as u64) * ((dim * 2) as u64);
        let se_out_va = self.scratch.se_out.va + (tok_off as u64) * ((dim * 2) as u64);
        let g0_out_va = self.scratch.g0_out.va + (tok_off as u64) * ((dim * 4) as u64);
        let g1_out_va = self.scratch.g1_out.va + (tok_off as u64) * ((dim * 4) as u64);

        let se = SharedExpertWeights {
            w1: self.backbone_layers[l].shared_experts.w1,
            w3: self.backbone_layers[l].shared_experts.w3,
            w2: self.backbone_layers[l].shared_experts.w2,
        };

        // Kick off AMD:0 (shared_experts + Tier-0 VRAM MoE) asynchronously!
        let use_fused_sh = std::env::var("DSV41_SHARED_FUSED").ok().as_deref() != Some("0")
            && self.runner.has_kernel(0, "dsv41_shared_p1_sk_k10_t1_f32")
            && self.runner.has_kernel(0, "shared_p1_reduce_had_swiglu_f16");
        if let (true, LinearWeight::Exl3(w1), LinearWeight::Exl3(w3)) = (use_fused_sh, se.w1, se.w3) {
            if w1.k2 == 10 && w3.k2 == 10 {
                self.runner.shared_p1_fused_k10(
                    self.scratch.se_mid.va,
                    x_norm_va,
                    w1.trellis_va,
                    w1.suh_va,
                    w1.svh_va,
                    w3.trellis_va,
                    w3.suh_va,
                    w3.svh_va,
                    inter,
                    w1.in_features,
                    tok_n,
                    self.cfg.swiglu_limit,
                )?;
            } else {
                Self::dispatch_linear_group(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    &[
                        (se.w1, self.scratch.se_gate.va, x_norm_va, true),
                        (se.w3, self.scratch.se_up.va, x_norm_va, true),
                    ],
                    tok_n,
                )?;
                self.runner.swiglu_clamp(
                    self.scratch.se_mid.va,
                    self.scratch.se_gate.va,
                    self.scratch.se_up.va,
                    tok_n * inter,
                    self.cfg.swiglu_limit,
                )?;
            }
        } else {
            Self::dispatch_linear_group(
                &mut self.runner,
                self.scratch.x_rot.va,
                &[
                    (se.w1, self.scratch.se_gate.va, x_norm_va, true),
                    (se.w3, self.scratch.se_up.va, x_norm_va, true),
                ],
                tok_n,
            )?;
            self.runner.swiglu_clamp(
                self.scratch.se_mid.va,
                self.scratch.se_gate.va,
                self.scratch.se_up.va,
                tok_n * inter,
                self.cfg.swiglu_limit,
            )?;
        }
        Self::dispatch_linear(
            &mut self.runner,
            self.scratch.x_rot.va,
            se.w2,
            se_out_va,
            self.scratch.se_mid.va,
            tok_n,
            true,
        )?;

        if n_g0_grps > 0 {
            if g0.max_grp_cnt <= 1 {
                self.runner.packed_moe_compact_c1_run(
                    0,
                    g0_out_va,
                    self.scratch.g0_mid.va,
                    self.scratch.g0_slot_out.va,
                    x_norm_va,
                    self.scratch.g0_blob_ptrs.va,
                    self.scratch.g0_metas.va,
                    self.scratch.g0_tok_idx.va,
                    self.scratch.g0_slot_w.va,
                    self.scratch.g0_tok_slot_map.va,
                    n_g0_slots,
                    tok_n,
                    top_k,
                    dim,
                    inter,
                    false,
                )?;
            } else if g0.max_grp_cnt <= 6 {
                self.runner.packed_moe_grp6_run(
                    0,
                    g0_out_va,
                    self.scratch.g0_mid.va,
                    self.scratch.g0_slot_out.va,
                    x_norm_va,
                    self.scratch.g0_blob_ptrs.va,
                    self.scratch.g0_metas.va,
                    self.scratch.g0_grp_off.va,
                    self.scratch.g0_grp_cnt.va,
                    self.scratch.g0_tok_idx.va,
                    self.scratch.g0_slot_w.va,
                    self.scratch.g0_tok_slot_map.va,
                    n_g0_grps,
                    tok_n,
                    top_k,
                    dim,
                    inter,
                    false,
                )?;
            } else {
                self.runner.packed_moe_grp_run(
                    0,
                    g0_out_va,
                    self.scratch.g0_mid.va,
                    self.scratch.g0_slot_out.va,
                    x_norm_va,
                    self.scratch.g0_blob_ptrs.va,
                    self.scratch.g0_metas.va,
                    self.scratch.g0_grp_off.va,
                    self.scratch.g0_grp_cnt.va,
                    self.scratch.g0_tok_idx.va,
                    self.scratch.g0_slot_w.va,
                    self.scratch.g0_tok_slot_map.va,
                    n_g0_grps,
                    tok_n,
                    top_k,
                    dim,
                    inter,
                    false,
                )?;
            }
        }
        let tok_g0 = self.runner.submit_async(0)?;

        // Kick off AMD:1 (Tier-1 RAM MoE) asynchronously in parallel with AMD:0 AND NVMe
        // (unless `defer_g1` is set so `T2_prev` can jump straight onto an empty AMD:1 first!)
        let tok_g1 = if submit_g1_now {
            if g1.max_grp_cnt <= 1 {
                self.runner.packed_moe_compact_c1_run(
                    1,
                    g1_out_va,
                    self.scratch.g1_mid.va,
                    self.scratch.g1_slot_out.va,
                    moe_x_va,
                    self.scratch.g1_blob_ptrs.va,
                    self.scratch.g1_metas.va,
                    self.scratch.g1_tok_idx.va,
                    self.scratch.g1_slot_w.va,
                    self.scratch.g1_tok_slot_map.va,
                    n_g1_slots,
                    tok_n,
                    top_k,
                    dim,
                    inter,
                    true,
                )?;
            } else if g1.max_grp_cnt <= 6 {
                self.runner.packed_moe_grp6_run(
                    1,
                    g1_out_va,
                    self.scratch.g1_mid.va,
                    self.scratch.g1_slot_out.va,
                    moe_x_va,
                    self.scratch.g1_blob_ptrs.va,
                    self.scratch.g1_metas.va,
                    self.scratch.g1_grp_off.va,
                    self.scratch.g1_grp_cnt.va,
                    self.scratch.g1_tok_idx.va,
                    self.scratch.g1_slot_w.va,
                    self.scratch.g1_tok_slot_map.va,
                    n_g1_grps,
                    tok_n,
                    top_k,
                    dim,
                    inter,
                    true,
                )?;
            } else {
                self.runner.packed_moe_grp_run(
                    1,
                    g1_out_va,
                    self.scratch.g1_mid.va,
                    self.scratch.g1_slot_out.va,
                    moe_x_va,
                    self.scratch.g1_blob_ptrs.va,
                    self.scratch.g1_metas.va,
                    self.scratch.g1_grp_off.va,
                    self.scratch.g1_grp_cnt.va,
                    self.scratch.g1_tok_idx.va,
                    self.scratch.g1_slot_w.va,
                    self.scratch.g1_tok_slot_map.va,
                    n_g1_grps,
                    tok_n,
                    top_k,
                    dim,
                    inter,
                    true,
                )?;
            }
            self.runner.submit_async(1)?
        } else {
            None
        };
        let g1_deferred = if n_g1_grps > 0 && defer_g1 {
            Some(g1)
        } else {
            None
        };

        *moe_ms += t_p1.elapsed().as_secs_f64() * 1000.0;
        Ok(WaveMoePending {
            layer: l,
            phys_layer,
            tok_off,
            tok_n,
            plan,
            n_g0_grps,
            n_g1_grps,
            g0_t2_opt,
            g1_t2_opt,
            g1_deferred,
            tok_g0,
            tok_g1,
        })
    }

    /// Submit a deferred `T1` Tier-1 RAM MoE batch onto `AMD:1` right after `T2_prev` drains,
    /// so `T1_cur` runs 100% overlapped with the next wave's `dense+rtr` on `AMD:0`!
    fn submit_deferred_g1_t1(
        &mut self,
        pending: &mut WaveMoePending,
        moe_ms: &mut f64,
    ) -> Result<(), String> {
        let Some(g1) = pending.g1_deferred.take() else {
            return Ok(());
        };
        let t0 = Instant::now();
        let dim = self.cfg.dim;
        let inter = self.cfg.moe_inter_dim;
        let top_k = self.cfg.n_activated_experts;
        let tok_off = pending.tok_off;
        let tok_n = pending.tok_n;
        let moe_x_va = self.scratch.moe_x_shared.va + (tok_off as u64) * ((dim * 2) as u64);
        let g1_out_va = self.scratch.g1_out.va + (tok_off as u64) * ((dim * 4) as u64);
        let n_g1_slots = g1.slot_tok_idx.len();
        let n_g1_grps = g1.blob_ptrs.len();

        Self::write_u64s(&mut self.scratch.g1_blob_ptrs, &g1.blob_ptrs)?;
        Self::write_metas(&mut self.scratch.g1_metas, &g1.metas)?;
        self.scratch.g1_grp_off.write_i32_slice(&g1.grp_tok_off)?;
        self.scratch.g1_grp_cnt.write_i32_slice(&g1.grp_tok_cnt)?;
        self.scratch.g1_tok_idx.write_i32_slice(&g1.slot_tok_idx)?;
        Self::write_f32s(&mut self.scratch.g1_slot_w, &g1.slot_w)?;
        self.scratch
            .g1_tok_slot_map
            .write_i32_slice(&g1.tok_slot_map)?;
        wc_sfence();

        if g1.max_grp_cnt <= 1 {
            self.runner.packed_moe_compact_c1_run(
                1,
                g1_out_va,
                self.scratch.g1_mid.va,
                self.scratch.g1_slot_out.va,
                moe_x_va,
                self.scratch.g1_blob_ptrs.va,
                self.scratch.g1_metas.va,
                self.scratch.g1_tok_idx.va,
                self.scratch.g1_slot_w.va,
                self.scratch.g1_tok_slot_map.va,
                n_g1_slots,
                tok_n,
                top_k,
                dim,
                inter,
                true,
            )?;
        } else if g1.max_grp_cnt <= 6 {
            self.runner.packed_moe_grp6_run(
                1,
                g1_out_va,
                self.scratch.g1_mid.va,
                self.scratch.g1_slot_out.va,
                moe_x_va,
                self.scratch.g1_blob_ptrs.va,
                self.scratch.g1_metas.va,
                self.scratch.g1_grp_off.va,
                self.scratch.g1_grp_cnt.va,
                self.scratch.g1_tok_idx.va,
                self.scratch.g1_slot_w.va,
                self.scratch.g1_tok_slot_map.va,
                n_g1_grps,
                tok_n,
                top_k,
                dim,
                inter,
                true,
            )?;
        } else {
            self.runner.packed_moe_grp_run(
                1,
                g1_out_va,
                self.scratch.g1_mid.va,
                self.scratch.g1_slot_out.va,
                moe_x_va,
                self.scratch.g1_blob_ptrs.va,
                self.scratch.g1_metas.va,
                self.scratch.g1_grp_off.va,
                self.scratch.g1_grp_cnt.va,
                self.scratch.g1_tok_idx.va,
                self.scratch.g1_slot_w.va,
                self.scratch.g1_tok_slot_map.va,
                n_g1_grps,
                tok_n,
                top_k,
                dim,
                inter,
                true,
            )?;
        }
        pending.tok_g1 = self.runner.submit_async(1)?;
        *moe_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// MoE Phase 2 for a 2-wave slice whose NVMe reads have already completed (`wait_layer` done):
    /// writes dedicated `g1_t2_*` metadata (100% disjoint from `g1_*` so ZERO wait on prior `T1`!)
    /// -> chains `T2` directly onto `AMD:1`'s hardware queue -> waits `AMD:1` -> enqueues
    /// `moe_merge_hc_post` on `AMD:0` (FIFO behind in-flight `shared+T0` of the other wave!).
    /// Returns `Ok(true)` if `AMD:1` executed & drained `T2` (meaning any prior `tok_g1` is also done!).
    fn run_layer_moe_phase2_slice(
        &mut self,
        pending: &mut WaveMoePending,
        moe_ms: &mut f64,
    ) -> Result<bool, String> {
        let t_p2 = Instant::now();
        let dim = self.cfg.dim;
        let inter = self.cfg.moe_inter_dim;
        let hc_mult = self.cfg.hc_mult;
        let top_k = self.cfg.n_activated_experts;
        let tok_off = pending.tok_off;
        let tok_n = pending.tok_n;

        let moe_x_va = self.scratch.moe_x_shared.va + (tok_off as u64) * ((dim * 2) as u64);
        let se_out_va = self.scratch.se_out.va + (tok_off as u64) * ((dim * 2) as u64);
        let g0_out_va = self.scratch.g0_out.va + (tok_off as u64) * ((dim * 4) as u64);
        let g1_out_va = self.scratch.g1_out.va + (tok_off as u64) * ((dim * 4) as u64);
        let h_va = self.scratch.h_buf.va + (tok_off as u64) * ((hc_mult * dim * 2) as u64);
        let hc_post_va = self.scratch.hc_post_w.va + (tok_off as u64) * ((hc_mult * 4) as u64);
        let hc_comb_va =
            self.scratch.hc_comb_w.va + (tok_off as u64) * ((hc_mult * hc_mult * 4) as u64);

        let n_g1_t2_grps = pending
            .g1_t2_opt
            .as_ref()
            .map(|s| s.blob_ptrs.len())
            .unwrap_or(0);
        let mut drained_g1 = false;

        if let Some(ref g1_t2) = pending.g1_t2_opt {
            Self::write_u64s(&mut self.scratch.g1_t2_blob_ptrs, &g1_t2.blob_ptrs)?;
            Self::write_metas(&mut self.scratch.g1_t2_metas, &g1_t2.metas)?;
            self.scratch.g1_t2_grp_off.write_i32_slice(&g1_t2.grp_tok_off)?;
            self.scratch.g1_t2_grp_cnt.write_i32_slice(&g1_t2.grp_tok_cnt)?;
            self.scratch.g1_t2_tok_idx.write_i32_slice(&g1_t2.slot_tok_idx)?;
            Self::write_f32s(&mut self.scratch.g1_t2_slot_w, &g1_t2.slot_w)?;
            self.scratch
                .g1_t2_tok_slot_map
                .write_i32_slice(&g1_t2.tok_slot_map)?;
            wc_sfence();

            let n_slots_s = g1_t2.slot_tok_idx.len();
            let n_grps_s = g1_t2.blob_ptrs.len();
            if g1_t2.max_grp_cnt <= 1 {
                self.runner.packed_moe_compact_c1_run(
                    1,
                    self.scratch.g1_t2_out.va,
                    self.scratch.g1_mid.va,
                    self.scratch.g1_slot_out.va,
                    moe_x_va,
                    self.scratch.g1_t2_blob_ptrs.va,
                    self.scratch.g1_t2_metas.va,
                    self.scratch.g1_t2_tok_idx.va,
                    self.scratch.g1_t2_slot_w.va,
                    self.scratch.g1_t2_tok_slot_map.va,
                    n_slots_s,
                    tok_n,
                    top_k,
                    dim,
                    inter,
                    true,
                )?;
            } else if g1_t2.max_grp_cnt <= 6 {
                self.runner.packed_moe_grp6_run(
                    1,
                    self.scratch.g1_t2_out.va,
                    self.scratch.g1_mid.va,
                    self.scratch.g1_slot_out.va,
                    moe_x_va,
                    self.scratch.g1_t2_blob_ptrs.va,
                    self.scratch.g1_t2_metas.va,
                    self.scratch.g1_t2_grp_off.va,
                    self.scratch.g1_t2_grp_cnt.va,
                    self.scratch.g1_t2_tok_idx.va,
                    self.scratch.g1_t2_slot_w.va,
                    self.scratch.g1_t2_tok_slot_map.va,
                    n_grps_s,
                    tok_n,
                    top_k,
                    dim,
                    inter,
                    true,
                )?;
            } else {
                self.runner.packed_moe_grp_run(
                    1,
                    self.scratch.g1_t2_out.va,
                    self.scratch.g1_mid.va,
                    self.scratch.g1_slot_out.va,
                    moe_x_va,
                    self.scratch.g1_t2_blob_ptrs.va,
                    self.scratch.g1_t2_metas.va,
                    self.scratch.g1_t2_grp_off.va,
                    self.scratch.g1_t2_grp_cnt.va,
                    self.scratch.g1_t2_tok_idx.va,
                    self.scratch.g1_t2_slot_w.va,
                    self.scratch.g1_t2_tok_slot_map.va,
                    n_grps_s,
                    tok_n,
                    top_k,
                    dim,
                    inter,
                    true,
                )?;
            }
            let tok_g1_t2 = self.runner.submit_async(1)?;
            self.routed_cache.admit_t2_to_tier15(&mut pending.plan);
            if let Some(tg12) = tok_g1_t2 {
                self.runner.wait(tg12)?;
                drained_g1 = true;
            }
        }

        // Fused MoE merge + FFN mHC Post residual update (enqueued FIFO on AMD:0!)
        let mut partials = [0u64; 4];
        let mut n_part = 0usize;
        if pending.n_g0_grps > 0 {
            partials[n_part] = g0_out_va;
            n_part += 1;
        }
        if pending.n_g1_grps > 0 {
            partials[n_part] = g1_out_va;
            n_part += 1;
        }
        if n_g1_t2_grps > 0 {
            partials[n_part] = self.scratch.g1_t2_out.va;
            n_part += 1;
        }
        let _ = n_part;
        self.runner.moe_merge_hc_post(
            h_va,
            h_va,
            se_out_va,
            partials[0],
            partials[1],
            partials[2],
            partials[3],
            hc_post_va,
            hc_comb_va,
            tok_n,
            dim,
        )?;

        *moe_ms += t_p2.elapsed().as_secs_f64() * 1000.0;
        Ok(drained_g1)
    }

    /// Exact 2-Wave Causal `L` / `L+1` Decode Pipelining (`Wave A = [0..m)`, `Wave B = [m..T)`):
    /// overlaps `dense+rtr(L, B)` + `shared/T0/T1(L, B)` with `NVMe(L, A)` AND overlaps
    /// `dense+rtr(L+1, A)` + `shared/T0/T1(L+1, A)` + `NVMe(L+1, A)` with `NVMe(L, B)`,
    /// with ZERO `AMD:0`↔`AMD:1` serialization (`g1_t2_*` ping-pong metadata + 100% `AMD:1` T2!).
    #[allow(clippy::too_many_arguments)]
    fn run_2wave_layer_loop(
        &mut self,
        n_2wave_layers: usize,
        n_tok: usize,
        start_pos: usize,
        has_engram: bool,
        need_main_hidden: bool,
        use_ced_mask: bool,
        moe_ms: &mut f64,
        nvme_ms: &mut f64,
        t0_hits: &mut u64,
        t1_hits: &mut u64,
        t15_hits: &mut u64,
        t2_misses: &mut u64,
        prof: &mut ProfileStats,
    ) -> Result<(), String> {
        let m = n_tok / 2;
        let b = n_tok - m;
        let mut wave_a = WaveAttnState::default();
        let mut wave_b = WaveAttnState::default();
        let do_trace = std::env::var("DSV41_2WAVE_TRACE").ok().as_deref() == Some("1");
        let mut tr_da = 0.0f64;
        let mut tr_db = 0.0f64;
        let mut tr_p1 = 0.0f64;
        let mut tr_nva = 0.0f64;
        let mut tr_nvb = 0.0f64;
        let mut tr_t2a = 0.0f64;
        let mut tr_t2b = 0.0f64;
        let mut tr_wg1 = 0.0f64;
        let mut tr_fin = 0.0f64;
        let mut tr_zw = 0usize;

        // Prologue: L=0 Wave A dense+rtr -> plan_A(0) (NVMe starts!) + moe_p1(0, A)
        let t0 = Instant::now();
        let (eids_a0, top_w_a0) = self.run_layer_dense_and_route_slice(
            0,
            0,
            m,
            start_pos,
            n_tok,
            has_engram,
            need_main_hidden,
            use_ced_mask,
            &mut wave_a,
        )?;
        tr_da += t0.elapsed().as_secs_f64() * 1000.0;
        crate::timeline::seg_now("dgpu", "dense+router A", 0, t0);
        let t0 = Instant::now();
        let mut pending_a = self.run_layer_moe_phase1_slice(
            0,
            0,
            m,
            n_tok,
            eids_a0,
            top_w_a0,
            &[],
            false,
            moe_ms,
            t0_hits,
            t1_hits,
            t15_hits,
            t2_misses,
            prof,
        )?;
        tr_p1 += t0.elapsed().as_secs_f64() * 1000.0;
        crate::timeline::seg_now("host", "expert plan+dispatch A", 0, t0);

        for l in 0..n_2wave_layers {
            // 1. Wave B dense+rtr(l) on AMD:0 (FIFO behind shared_A+T0_A, overlapped with plan_A(l) NVMe + AMD:1 T1_A!)
            let t0 = Instant::now();
            let (eids_b, top_w_b) = self.run_layer_dense_and_route_slice(
                l,
                m,
                b,
                start_pos,
                n_tok,
                has_engram,
                need_main_hidden,
                use_ced_mask,
                &mut wave_b,
            )?;
            tr_db += t0.elapsed().as_secs_f64() * 1000.0;
            crate::timeline::seg_now("dgpu", "dense+router B", l as i32, t0);
            pending_a.tok_g0 = None;
            // Ensure AMD:1 finished reading `g1_*` for T1_A before Step 2 overwrites `g1_*` for T1_B
            if let Some(tg1_a) = pending_a.tok_g1.take() {
                let tw = Instant::now();
                self.runner.wait(tg1_a)?;
                let dt = tw.elapsed().as_secs_f64() * 1000.0;
                *moe_ms += dt;
                tr_wg1 += dt;
                crate::timeline::seg_now("igpu", "wait iGPU experts A", l as i32, tw);
            }

            // 2. Wave B plan_layer (deduped against pending_a.plan.misses!) + async shared/T0/T1(l, B).
            //    If Wave A's NVMe is ALREADY ready and needs AMD:1 T2, defer T1_B until right after T2_A
            //    so T2_A runs immediately on an empty AMD:1 with ZERO head-of-line blocking!
            let t0 = Instant::now();
            let defer_b_g1 = pending_a.g1_t2_opt.is_some()
                && self.routed_cache.is_layer_ready(&pending_a.plan);
            let inflight_a: Vec<(usize, SlotLoc)> = pending_a.plan.misses_slice().to_vec();
            let mut pending_b = self.run_layer_moe_phase1_slice(
                l,
                m,
                b,
                n_tok,
                eids_b,
                top_w_b,
                &inflight_a,
                defer_b_g1,
                moe_ms,
                t0_hits,
                t1_hits,
                t15_hits,
                t2_misses,
                prof,
            )?;
            tr_p1 += t0.elapsed().as_secs_f64() * 1000.0;
            crate::timeline::seg_now("host", "expert plan+dispatch B", l as i32, t0);

            // 3. Wait Wave A(l) NVMe (while AMD:0 runs shared_B+T0_B & AMD:1 runs T1_B if not deferred!)
            if pending_a.plan.batch_id.is_some() || pending_a.plan.batch_id_pf.is_some() {
                let t_nv = Instant::now();
                self.routed_cache.wait_layer(&mut pending_a.plan)?;
                let dt = t_nv.elapsed().as_secs_f64() * 1000.0;
                *nvme_ms += dt;
                *moe_ms += dt;
                prof.nvme_ms += dt;
                tr_nva += dt;
                crate::timeline::seg_now("nvme", "NVMe wait A", l as i32, t_nv);
            }
            if pending_a.g1_t2_opt.is_none() {
                tr_zw += 1;
            }

            // 4+5. Wave A(l) Phase 2 — ZERO `wait(tok_g0)` and ZERO pre-wait on `tok_g1`!
            let t0 = Instant::now();
            let drained_b_g1 = self.run_layer_moe_phase2_slice(&mut pending_a, moe_ms)?;
            tr_t2a += t0.elapsed().as_secs_f64() * 1000.0;
            crate::timeline::seg_now("igpu", "NVMe-miss experts A", l as i32, t0);
            if drained_b_g1 {
                pending_b.tok_g1 = None;
            }
            // If T1_B was deferred so T2_A could jump ahead on AMD:1, submit T1_B now (100% overlapped with dense(L+1, A)!)
            self.submit_deferred_g1_t1(&mut pending_b, moe_ms)?;

            // 6. Lookahead next layer L+1 Wave A: dense+rtr(l+1, A) -> plan_A(l+1) (queues L+1 NVMe
            //    RIGHT BEHIND L Wave B NVMe!) + async shared/T0/T1(l+1, A)!
            let mut pending_a_next = if l + 1 < n_2wave_layers {
                let t0 = Instant::now();
                let (eids_an, top_w_an) = self.run_layer_dense_and_route_slice(
                    l + 1,
                    0,
                    m,
                    start_pos,
                    n_tok,
                    has_engram,
                    need_main_hidden,
                    use_ced_mask,
                    &mut wave_a,
                )?;
                tr_da += t0.elapsed().as_secs_f64() * 1000.0;
                crate::timeline::seg_now("dgpu", "dense+router A", (l + 1) as i32, t0);
                pending_b.tok_g0 = None;
                // Ensure AMD:1 finished `T1_B` (if not already drained by Step 5) before overwriting `g1_*`
                if let Some(tg1_b) = pending_b.tok_g1.take() {
                    let tw = Instant::now();
                    self.runner.wait(tg1_b)?;
                    let dt = tw.elapsed().as_secs_f64() * 1000.0;
                    *moe_ms += dt;
                    tr_wg1 += dt;
                    crate::timeline::seg_now("igpu", "wait iGPU experts B", l as i32, tw);
                }
                let t0 = Instant::now();
                let defer_an_g1 = pending_b.g1_t2_opt.is_some()
                    && self.routed_cache.is_layer_ready(&pending_b.plan);
                let pan = self.run_layer_moe_phase1_slice(
                    l + 1,
                    0,
                    m,
                    n_tok,
                    eids_an,
                    top_w_an,
                    &[],
                    defer_an_g1,
                    moe_ms,
                    t0_hits,
                    t1_hits,
                    t15_hits,
                    t2_misses,
                    prof,
                )?;
                tr_p1 += t0.elapsed().as_secs_f64() * 1000.0;
                crate::timeline::seg_now("host", "expert plan+dispatch A", (l + 1) as i32, t0);
                Some(pan)
            } else {
                // Last 2-wave layer boundary: ensure AMD:0 finished reading `g1_t2_out` in moe_merge(A)
                // before `T2_B` overwrites `g1_t2_out`, and ensure `T1_B` finished before moe_merge(B)!
                if pending_a.g1_t2_opt.is_some() && pending_b.g1_t2_opt.is_some() {
                    self.runner.flush_and_wait(0)?;
                    pending_b.tok_g0 = None;
                }
                if pending_b.g1_t2_opt.is_none() {
                    if let Some(tg1_b) = pending_b.tok_g1.take() {
                        let tw = Instant::now();
                        self.runner.wait(tg1_b)?;
                        let dt = tw.elapsed().as_secs_f64() * 1000.0;
                        *moe_ms += dt;
                        tr_wg1 += dt;
                    }
                }
                None
            };

            // 7. Wait Wave B(l) NVMe (while L+1 Wave A NVMe is already queued + GPUs run L+1 A Phase 1!)
            if pending_b.plan.batch_id.is_some() || pending_b.plan.batch_id_pf.is_some() {
                let t_nv = Instant::now();
                self.routed_cache.wait_layer(&mut pending_b.plan)?;
                let dt = t_nv.elapsed().as_secs_f64() * 1000.0;
                *nvme_ms += dt;
                *moe_ms += dt;
                prof.nvme_ms += dt;
                tr_nvb += dt;
                crate::timeline::seg_now("nvme", "NVMe wait B", l as i32, t_nv);
            }
            if pending_b.g1_t2_opt.is_none() {
                tr_zw += 1;
            }

            // 8+9. Wave B(l) Phase 2 — ZERO `wait(tok_g0)` and ZERO pre-wait on `tok_g1`!
            let t0 = Instant::now();
            let drained_an_g1 = self.run_layer_moe_phase2_slice(&mut pending_b, moe_ms)?;
            tr_t2b += t0.elapsed().as_secs_f64() * 1000.0;
            crate::timeline::seg_now("igpu", "NVMe-miss experts B", l as i32, t0);
            if drained_an_g1 {
                pending_b.tok_g1 = None;
                if let Some(ref mut pan) = pending_a_next {
                    pan.tok_g1 = None;
                }
            }
            // If T1_A(L+1) was deferred so T2_B(L) could jump ahead on AMD:1, submit it now!
            if let Some(ref mut pan) = pending_a_next {
                self.submit_deferred_g1_t1(pan, moe_ms)?;
            }

            // 10. Unpin + zero-copy promote BOTH plan_A(l) and plan_B(l) + async SDMA6 Tier-1 -> Tier-0!
            let t_fin = Instant::now();
            self.routed_cache.finish_layer(&mut pending_a.plan)?;
            self.routed_cache.finish_layer(&mut pending_b.plan)?;
            if (l + self.routed_cache.current_step() as usize) % 2 == 0 {
                if let Some(ref t0_buf) = self.routed_tier0_buf {
                    let (mut promos, mut deferred_free) =
                        self.routed_cache
                            .promote_hot_t1_to_t0_deferred(&pending_a.plan, 3, 1);
                    if promos.is_empty() {
                        let (promos_b, def_b) =
                            self.routed_cache
                                .promote_hot_t1_to_t0_deferred(&pending_b.plan, 3, 1);
                        promos.extend(promos_b);
                        deferred_free.extend(def_b);
                    }
                    if !promos.is_empty() {
                        let t0_va = t0_buf.va;
                        let h_va = self.routed_host_buf.va;
                        let sdma_list: Vec<(u64, u64, usize)> = promos
                            .into_iter()
                            .map(|(dst_is_vram, dst_off, src_off, len)| {
                                if dst_is_vram {
                                    (t0_va + dst_off as u64, h_va + src_off as u64, len)
                                } else {
                                    (h_va + dst_off as u64, t0_va + src_off as u64, len)
                                }
                            })
                            .collect();
                        if let Some(tok) = self.runner.sdma_copies_async(0, &sdma_list)? {
                            self.pending_t0_sdma = Some((tok, deferred_free));
                        } else {
                            self.routed_cache.release_host_slots(&deferred_free);
                        }
                    }
                }
            }
            let dt_fin = t_fin.elapsed().as_secs_f64() * 1000.0;
            *moe_ms += dt_fin;
            tr_fin += dt_fin;
            crate::timeline::seg_now("host", "cache bookkeeping", l as i32, t_fin);

            if let Some(pan) = pending_a_next {
                pending_a = pan;
            }
        }
        if do_trace {
            eprintln!(
                "[2WAVE_TRACE] L=0..{} T={} pos={} | d_a={:.1} d_b={:.1} p1={:.1} nv_a={:.1} nv_b={:.1} t2_a={:.1} t2_b={:.1} wg1={:.1} fin={:.1} | zero_t2_waves={}/{}",
                n_2wave_layers,
                n_tok,
                start_pos,
                tr_da,
                tr_db,
                tr_p1,
                tr_nva,
                tr_nvb,
                tr_t2a,
                tr_t2b,
                tr_wg1,
                tr_fin,
                tr_zw,
                n_2wave_layers * 2
            );
        }
        Ok(())
    }

    /// Run backbone forward on `token_ids` (`1 <= T <= 16`) starting at `start_pos`.
    ///
    /// - `max_layer_exclusive`: `40` for full forward, `21` for CED prefill cutoff (`0..=20`).
    /// - `commit_kv`: `true` for normal prefill / `T=1` decode; `false` for speculative verify
    ///   (`T > 1`, leaves `window_kv_cache[0..128]` untouched until `commit_spec_kv(start_pos, n_accept)`).
    /// - `full_logits`: `true` to compute logits + argmax for all `T` positions (speculative verify),
    ///   `false` to compute only the last position's logits + argmax.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        max_layer_exclusive: usize,
        commit_kv: bool,
        need_logits: bool,
        full_logits: bool,
        need_main_hidden: bool,
    ) -> Result<ForwardResult, String> {
        self.forward_tokens_ex(
            token_ids,
            start_pos,
            max_layer_exclusive,
            commit_kv,
            need_logits,
            full_logits,
            need_main_hidden,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_ex(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        max_layer_exclusive: usize,
        commit_kv: bool,
        need_logits: bool,
        full_logits: bool,
        need_main_hidden: bool,
        tree: Option<&DraftTree>,
    ) -> Result<ForwardResult, String> {
        let t_all = Instant::now();
        let n_tok = token_ids.len();
        let spine_len = tree.map(|tr| tr.spine_len).unwrap_or(n_tok);
        let max_depth = tree
            .and_then(|tr| tr.depths.iter().copied().max())
            .unwrap_or(n_tok.saturating_sub(1));
        if n_tok == 0 || n_tok > MAX_BATCH_T {
            return Err(format!(
                "forward_tokens expects 1..={} tokens, got {}",
                MAX_BATCH_T, n_tok
            ));
        }
        if start_pos + max_depth + 1 > self.cfg.max_seq_len {
            return Err(format!(
                "sequence position {} exceeds max_seq_len {}",
                start_pos + max_depth + 1,
                self.cfg.max_seq_len
            ));
        }

        let dim = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let win_sz = self.cfg.window_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.rope_head_dim;
        let n_heads = self.cfg.n_heads;
        let idx_heads = self.cfg.index_n_heads;
        let idx_hdim = self.cfg.index_head_dim;
        let idx_topk = self.cfg.index_topk;
        let cand_src = self.cfg.candidate_source_layer;
        let group_in_dim = (n_heads * head_dim) / self.cfg.o_groups;

        let mut moe_ms = 0.0f64;
        let mut nvme_ms = 0.0f64;
        let mut engram_ms = 0.0f64;
        let mut t0_hits = 0u64;
        let mut t1_hits = 0u64;
        let mut t15_hits = 0u64;
        let mut t2_misses = 0u64;
        let mut prof = ProfileStats::default();
        let do_prof = self.enable_profile;
        let t_prep = Instant::now();

        // 0. CPU prep: embed lookup, pos_ids, optional CP2 Engram AVX2+F16C decode, multi-token window idxs
        {
            let emb_bytes = self.scratch.tok_emb.slice_mut()?;
            let emb_u16 = unsafe {
                std::slice::from_raw_parts_mut(emb_bytes.as_mut_ptr() as *mut u16, n_tok * dim)
            };
            self.embed_mmap.lookup_to_f16(token_ids, emb_u16)?;
        }
        let pos_vec: Vec<i32> = if let Some(tr) = tree {
            tr.depths.iter().map(|&d| (start_pos + d) as i32).collect()
        } else {
            (0..n_tok).map(|t| (start_pos + t) as i32).collect()
        };
        self.scratch.pos_ids.write_i32_slice(&pos_vec)?;

        // Compressed group positions for ratio=2 and ratio=1 along primary spine
        let prev_c2 = start_pos / 2;
        let cur_c2 = (start_pos + spine_len) / 2;
        let n_new_c2 = cur_c2.saturating_sub(prev_c2);
        if n_new_c2 > 0 {
            let p2: Vec<i32> = (0..n_new_c2).map(|j| ((prev_c2 + j) * 2) as i32).collect();
            self.scratch.comp_pos_r2.write_i32_slice(&p2)?;
        }
        let p1: Vec<i32> = (0..spine_len).map(|t| (start_pos + t) as i32).collect();
        self.scratch.comp_pos_r1.write_i32_slice(&p1)?;

        // Multi-token window topk indices + comp_topk -1 sentinel padding for start_pos > 0 && n_tok > 1
        let multi_staged = start_pos > 0 && n_tok > 1;
        let use_ced_mask = multi_staged && self.ced_split > 0 && start_pos < self.ced_split + win_sz;
        if multi_staged {
            let wt = if let Some(tr) = tree {
                build_window_topk_tree(start_pos, &tr.parents, &tr.depths, win_sz, 0)
            } else {
                build_window_topk_multi(start_pos, n_tok, win_sz, 0)
            };
            self.scratch.win_topk_cpu.write_i32_slice(&wt)?;
            if use_ced_mask {
                let wt_ced = if let Some(tr) = tree {
                    build_window_topk_tree(start_pos, &tr.parents, &tr.depths, win_sz, self.ced_split)
                } else {
                    build_window_topk_multi(start_pos, n_tok, win_sz, self.ced_split)
                };
                self.scratch.win_topk_ced_cpu.write_i32_slice(&wt_ced)?;
            }
            if cur_c2 < idx_topk + spine_len {
                let neg = vec![-1i32; n_tok * idx_topk];
                self.scratch.comp_topk_r2.write_i32_slice(&neg)?;
            }
            let cur_c1 = start_pos + spine_len;
            if cur_c1 < idx_topk + spine_len {
                let neg = vec![-1i32; n_tok * idx_topk];
                self.scratch.comp_topk_r1.write_i32_slice(&neg)?;
            }
        }

        // CP2 Engram AVX2+F16C fetch & decode BEFORE Layer 0
        let has_engram = self.engram_reader.is_some() && self.ngram_state.is_some();
        if has_engram {
            let t_eg = Instant::now();
            let ids_i32: Vec<i32> = token_ids.iter().map(|&x| x as i32).collect();
            let hashes = if let Some(tr) = tree {
                self.ngram_state
                    .as_ref()
                    .unwrap()
                    .forward_tree(&ids_i32, &tr.parents, start_pos, 0)?
            } else {
                self.ngram_state
                    .as_mut()
                    .unwrap()
                    .forward(&ids_i32, 1, n_tok, start_pos, None)?
            };
            let n_cols = self.cfg.engram_n_hash_cols();
            let n_eng_l = self.cfg.engram_layer_ids.len();
            let stride_tok = n_eng_l * n_cols;
            let reader = self.engram_reader.as_ref().unwrap();

            for (li, &lid) in self.cfg.engram_layer_ids.iter().enumerate() {
                let mut row_ids = Vec::with_capacity(n_tok * n_cols);
                for t in 0..n_tok {
                    let base = t * stride_tok + li * n_cols;
                    row_ids.extend_from_slice(&hashes[base..base + n_cols]);
                }
                let dst_buf = if lid == self.cfg.engram_layer_ids[0] {
                    &mut self.scratch.engram_l1
                } else {
                    &mut self.scratch.engram_l14
                };
                let dst_bytes = dst_buf.slice_mut()?;
                let dst_u16 = unsafe {
                    std::slice::from_raw_parts_mut(
                        dst_bytes.as_mut_ptr() as *mut u16,
                        n_tok * n_cols * self.cfg.engram_head_dim,
                    )
                };
                reader.fetch_rows_f16_into(lid, &row_ids, dst_u16)?;
            }
            engram_ms += t_eg.elapsed().as_secs_f64() * 1000.0;
        }
        wc_sfence();
        prof.engram_ms += engram_ms;
        prof.cpu_prep_ms += (t_prep.elapsed().as_secs_f64() * 1000.0 - engram_ms).max(0.0);

        // Advance MoE step counter for step-granular LRU
        self.flush_pending_t0_sdma()?;
        let _ = self.routed_cache.reap_prefetch(None, false)?;
        self.routed_cache.advance_step();

        // 1. hc_init: broadcast tok_emb -> h[T, 4, D] + identity pre_mix[T, 4]
        let cur_pre_va = self.scratch.pre_mix_a.va;
        let nxt_pre_va = self.scratch.pre_mix_b.va;
        self.runner.hc_init(
            self.scratch.h_buf.va,
            cur_pre_va,
            self.scratch.tok_emb.va,
            n_tok,
            dim,
        )?;

        let mut shared_compress_kv_va = 0u64;
        let mut shared_index_k_va = 0u64;
        let mut shared_comp_topk: Option<(u64, usize)> = None;

        // 2. Layer loop 0..max_layer_exclusive
        let n_run_layers = max_layer_exclusive.min(self.backbone_layers.len());
        let use_2wave = tree.is_none()
            && multi_staged
            && !commit_kv
            && n_tok >= 4
            && !do_prof
            && !self.mirror_layer0
            && n_run_layers > 0
            && self.runner.host_moe_dev() == 1
            && std::env::var("DSV41_2WAVE").ok().as_deref() != Some("0")
            && std::env::var("DSV41_DUMP_ROUTING")
                .ok()
                .map(|s| s.is_empty())
                .unwrap_or(true);
        let single_start_layer = if use_2wave {
            // Optional hybrid split `DSV41_2WAVE_END` (e.g. `20` = 2-wave on heavy-NVMe L0..19,
            // 1-wave on 93%-hit ratio=1 L20..39; default `40` = all 40 layers 2-wave!).
            let req_end: usize = std::env::var("DSV41_2WAVE_END")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(n_run_layers);
            let n_2wave = if req_end >= n_run_layers {
                n_run_layers
            } else if req_end == 20 || req_end == 14 || req_end == 8 || req_end == 2 {
                req_end
            } else {
                n_run_layers
            };
            self.run_2wave_layer_loop(
                n_2wave,
                n_tok,
                start_pos,
                has_engram,
                need_main_hidden,
                use_ced_mask,
                &mut moe_ms,
                &mut nvme_ms,
                &mut t0_hits,
                &mut t1_hits,
                &mut t15_hits,
                &mut t2_misses,
                &mut prof,
            )?;
            n_2wave
        } else {
            0
        };
        for l in single_start_layer..n_run_layers {
            let t_layer = Instant::now();
            let ratio = self.cfg.compress_ratio(l);
            let is_kv_src = self.cfg.kv_source_layers.contains(&l);
            let is_idx_src = self.cfg.index_source_layers.contains(&l);
            let (cos_va, sin_va) = if ratio > 0 {
                (self.rope_comp_cos.va, self.rope_comp_sin.va)
            } else {
                (self.rope_base_cos.va, self.rope_base_sin.va)
            };

            // 2a. Engram gated residual injection (L1, L14)
            if has_engram {
                if let Some(ref eg) = self.backbone_layers[l].engram {
                    let emb_va = if l == self.cfg.engram_layer_ids[0] {
                        self.scratch.engram_l1.va
                    } else {
                        self.scratch.engram_l14.va
                    };
                    Self::dispatch_linear(
                        &mut self.runner,
                        self.scratch.x_rot.va,
                        eg.wkv,
                        self.scratch.engram_kv.va,
                        emb_va,
                        n_tok,
                        true,
                    )?;
                    self.runner.engram_gate_add(
                        self.scratch.h_buf.va,
                        self.scratch.h_buf.va,
                        self.scratch.engram_kv.va,
                        eg.q_weight_va,
                        eg.k_weight_va,
                        self.scratch.pos_ids.va,
                        n_tok,
                        dim,
                        false,
                        eps,
                    )?;
                }
            }

            // 2b. DSpark target tap (L37, L38, L39: mean over 4 mHC streams BEFORE layer!)
            if need_main_hidden {
                if let Some(tap_idx) = self.cfg.dspark_target_layer_ids.iter().position(|&id| id == l)
                {
                    let stride = self.cfg.dspark_target_layer_ids.len() * dim;
                    self.runner.hc_mean_tap(
                        self.scratch.main_hidden.va,
                        self.scratch.h_buf.va,
                        n_tok,
                        dim,
                        stride,
                        tap_idx * dim,
                    )?;
                }
            }

            // 2c. Attention mHC Pre + RMSNorm
            let lw = &self.backbone_layers[l];
            let hc_attn_fn_va = lw.hc_attn_fn_va;
            let hc_attn_scale_va = lw.hc_attn_scale_va;
            let hc_attn_base_va = lw.hc_attn_base_va;
            let attn_norm_va = lw.attn_norm_va;
            let wq_a = lw.wq_a;
            let q_norm_va = lw.q_norm_va;
            let wq_b = lw.wq_b;
            let wkv = lw.wkv;
            let kv_norm_va = lw.kv_norm_va;
            let attn_sink_va = lw.attn_sink_va;
            let wo_b = lw.wo_b;
            let hc_ffn_fn_va = lw.hc_ffn_fn_va;
            let hc_ffn_scale_va = lw.hc_ffn_scale_va;
            let hc_ffn_base_va = lw.hc_ffn_base_va;
            let ffn_norm_va = lw.ffn_norm_va;
            let gate_w_va = lw.gate_w_va;
            let gate_bias_va = lw.gate_bias_va;
            let se = SharedExpertWeights {
                w1: lw.shared_experts.w1,
                w3: lw.shared_experts.w3,
                w2: lw.shared_experts.w2,
            };

            let t_mhc0 = Instant::now();
            Self::run_mhc_pre_and_norm(
                &mut self.runner,
                self.scratch.h_buf.va,
                cur_pre_va,
                nxt_pre_va,
                self.scratch.hc_mixes.va,
                self.scratch.hc_post_w.va,
                self.scratch.hc_comb_w.va,
                self.scratch.x_sub.va,
                self.scratch.x_norm.va,
                hc_attn_fn_va,
                hc_attn_scale_va,
                hc_attn_base_va,
                attn_norm_va,
                n_tok,
                dim,
                self.cfg.hc_mult,
                eps,
            )?;
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.mhc_ms += t_mhc0.elapsed().as_secs_f64() * 1000.0;
            }

            // 2d. CSA2 Q & Window KV (+ optional compressor wkv/wgate) CONCURRENT projections + RoPE
            let t_qkv0 = Instant::now();
            let win_cache_va = self.backbone_caches[l].win_kv.va;
            let kv_dst_va = if multi_staged {
                win_cache_va + (win_sz as u64) * (head_dim as u64) * 2
            } else {
                self.scratch.kv_cur.va
            };

            let mut qkv_items: Vec<(LinearWeight, u64, u64, bool)> = Vec::with_capacity(4);
            qkv_items.push((wq_a, self.scratch.qr_raw.va, self.scratch.x_norm.va, true));
            qkv_items.push((wkv, self.scratch.kv_raw.va, self.scratch.x_norm.va, true));
            let mut comp_dispatched = false;
            if ratio > 0 && is_kv_src {
                let comp_w = self.backbone_layers[l]
                    .compressor
                    .as_ref()
                    .ok_or_else(|| format!("missing compressor weights on L{}", l))?;
                if ratio > 1 {
                    let kv_in_va = if !commit_kv {
                        self.backbone_caches[l].spec_comp_kv_in.as_ref().unwrap().va
                    } else {
                        self.scratch.comp_kv_in.va
                    };
                    let sc_in_va = if !commit_kv {
                        self.backbone_caches[l].spec_comp_score_in.as_ref().unwrap().va
                    } else {
                        self.scratch.comp_sc_in.va
                    };
                    qkv_items.push((comp_w.wkv, kv_in_va, self.scratch.x_norm.va, false));
                    qkv_items.push((comp_w.wgate.unwrap(), sc_in_va, self.scratch.x_norm.va, false));
                } else {
                    qkv_items.push((comp_w.wkv, self.scratch.latent_raw.va, self.scratch.x_norm.va, true));
                }
                comp_dispatched = true;
            }
            Self::dispatch_linear_group(&mut self.runner, self.scratch.x_rot.va, &qkv_items, n_tok)?;

            // Concurrent q_norm + kv_norm -> 1 barrier
            self.runner.rms_norm_ex(
                self.scratch.qr.va,
                self.scratch.qr_raw.va,
                q_norm_va,
                n_tok,
                self.cfg.q_lora_rank,
                eps,
                false,
                false,
            )?;
            self.runner.rms_norm_ex(
                kv_dst_va,
                self.scratch.kv_raw.va,
                kv_norm_va,
                n_tok,
                head_dim,
                eps,
                false,
                false,
            )?;
            self.runner.exec_barrier(0);

            Self::dispatch_linear(
                &mut self.runner,
                self.scratch.x_rot.va,
                wq_b,
                self.scratch.q_buf.va,
                self.scratch.qr.va,
                n_tok,
                true,
            )?;
            self.runner.rope_tail(
                self.scratch.q_buf.va,
                cos_va,
                sin_va,
                self.scratch.pos_ids.va,
                n_tok,
                n_heads,
                head_dim,
                rope_dim,
                false,
            )?;
            self.runner.rope_tail(
                kv_dst_va,
                cos_va,
                sin_va,
                self.scratch.pos_ids.va,
                n_tok,
                1,
                head_dim,
                rope_dim,
                false,
            )?;

            let (kv_win_va, win_n, win_k, win_idxs_va) = if start_pos == 0 {
                let wk = n_tok.min(win_sz);
                self.runner.kv_ring_scatter(
                    win_cache_va,
                    self.scratch.win_topk_gpu.va,
                    kv_dst_va,
                    n_tok,
                    0,
                    win_sz,
                    head_dim,
                    wk,
                    true,
                )?;
                (kv_dst_va, n_tok, wk, self.scratch.win_topk_gpu.va)
            } else if n_tok == 1 {
                self.runner.kv_ring_scatter(
                    win_cache_va,
                    self.scratch.win_topk_gpu.va,
                    kv_dst_va,
                    1,
                    start_pos,
                    win_sz,
                    head_dim,
                    win_sz,
                    true,
                )?;
                (win_cache_va, win_sz, win_sz, self.scratch.win_topk_gpu.va)
            } else {
                // Multi-token start_pos > 0: rows 0..128 untouched, rows 128..128+T hold new_kv!
                let idxs_va = if use_ced_mask && l > cand_src {
                    self.scratch.win_topk_ced_cpu.va
                } else {
                    self.scratch.win_topk_cpu.va
                };
                (win_cache_va, win_sz + n_tok, win_sz, idxs_va)
            };
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.qkv_ms += t_qkv0.elapsed().as_secs_f64() * 1000.0;
            }

            // 2e. Compressed KV & Two-Level Indexer (layers 2..39)
            let t_attn0 = Instant::now();
            let compress_len = if ratio > 0 {
                (start_pos + spine_len) / ratio
            } else {
                0
            };
            let prev_compress_len = if ratio > 0 { start_pos / ratio } else { 0 };
            let n_new_groups = compress_len.saturating_sub(prev_compress_len);

            if ratio > 0 {
                let comp_pos_va = if ratio == 2 {
                    self.scratch.comp_pos_r2.va
                } else {
                    self.scratch.comp_pos_r1.va
                };

                if is_kv_src {
                    let comp_w = self.backbone_layers[l]
                        .compressor
                        .as_ref()
                        .ok_or_else(|| format!("missing compressor weights on L{}", l))?;
                    let c_wkv = comp_w.wkv;
                    let c_wgate = comp_w.wgate;
                    let c_norm_va = comp_w.norm_va;

                    if ratio > 1 {
                        let kv_in_va = if !commit_kv {
                            self.backbone_caches[l].spec_comp_kv_in.as_ref().unwrap().va
                        } else {
                            self.scratch.comp_kv_in.va
                        };
                        let sc_in_va = if !commit_kv {
                            self.backbone_caches[l].spec_comp_score_in.as_ref().unwrap().va
                        } else {
                            self.scratch.comp_sc_in.va
                        };
                        if !comp_dispatched {
                            Self::dispatch_linear_group(
                                &mut self.runner,
                                self.scratch.x_rot.va,
                                &[
                                    (c_wkv, kv_in_va, self.scratch.x_norm.va, false),
                                    (c_wgate.unwrap(), sc_in_va, self.scratch.x_norm.va, false),
                                ],
                                n_tok,
                            )?;
                        }
                        let kv_st_va = self.backbone_caches[l].comp_kv_state.as_ref().unwrap().va;
                        let sc_st_va = self.backbone_caches[l].comp_score_state.as_ref().unwrap().va;
                        // Back up pre-step compressor carry state when verifying a branching tree
                        if !commit_kv && tree.map(|tr| tr.has_branches()).unwrap_or(false) {
                            let prev_kv_va = self.backbone_caches[l].spec_prev_kv_state.as_ref().unwrap().va;
                            let prev_sc_va = self.backbone_caches[l].spec_prev_score_state.as_ref().unwrap().va;
                            self.runner.transpose_tgd(prev_kv_va, kv_st_va, 1, 1, ratio * head_dim * 2)?;
                            self.runner.transpose_tgd(prev_sc_va, sc_st_va, 1, 1, ratio * head_dim * 2)?;
                        }
                        if start_pos == 0 {
                            self.runner.compressor_r2_pool(
                                self.scratch.latent_buf.va,
                                kv_st_va,
                                sc_st_va,
                                kv_in_va,
                                sc_in_va,
                                c_norm_va,
                                spine_len,
                                0,
                                head_dim,
                                eps,
                            )?;
                        } else {
                            let mut g_out = 0usize;
                            for t in 0..spine_len {
                                let p = start_pos + t;
                                let out_va =
                                    self.scratch.latent_buf.va + (g_out as u64) * (head_dim as u64) * 2;
                                self.runner.compressor_r2_pool(
                                    out_va,
                                    kv_st_va,
                                    sc_st_va,
                                    kv_in_va + (t as u64) * (head_dim as u64) * 4,
                                    sc_in_va + (t as u64) * (head_dim as u64) * 4,
                                    c_norm_va,
                                    1,
                                    p,
                                    head_dim,
                                    eps,
                                )?;
                                if (p + 1) % ratio == 0 {
                                    g_out += 1;
                                }
                            }
                        }
                    } else {
                        // ratio == 1 (L20)
                        if !comp_dispatched {
                            Self::dispatch_linear(
                                &mut self.runner,
                                self.scratch.x_rot.va,
                                c_wkv,
                                self.scratch.latent_raw.va,
                                self.scratch.x_norm.va,
                                n_tok,
                                true,
                            )?;
                        }
                        self.runner.rms_norm(
                            self.scratch.latent_buf.va,
                            self.scratch.latent_raw.va,
                            c_norm_va,
                            n_tok,
                            head_dim,
                            eps,
                            false,
                        )?;
                        if !commit_kv && tree.map(|tr| tr.has_branches()).unwrap_or(false) {
                            if let Some(ref sl_r1) = self.backbone_caches[l].spec_latent_r1 {
                                self.runner.transpose_tgd(
                                    sl_r1.va,
                                    self.scratch.latent_buf.va,
                                    1,
                                    1,
                                    n_tok * head_dim,
                                )?;
                            }
                        }
                    }
                    shared_compress_kv_va = self.backbone_caches[l].comp_kv.as_ref().unwrap().va;
                }

                // Indexer consumes pre-RoPE latent before compress_kv_cache rotates it
                if is_idx_src {
                    let idx_w = self.backbone_layers[l]
                        .indexer
                        .as_ref()
                        .ok_or_else(|| format!("missing indexer weights on L{}", l))?;
                    let iwq_b = idx_w.wq_b;
                    let iwproj_va = idx_w.weights_proj_va;
                    let iwk = idx_w.wk;
                    let ikn_va = idx_w.k_norm_va;

                    if is_kv_src {
                        let k_cache_va = self.backbone_caches[l].index_k.as_ref().unwrap().va;
                        if n_new_groups > 0 {
                            let dst_k_va =
                                k_cache_va + (prev_compress_len as u64) * (idx_hdim as u64) * 2;
                            Self::dispatch_linear(
                                &mut self.runner,
                                self.scratch.x_rot.va,
                                iwk.unwrap(),
                                self.scratch.idx_k_raw.va,
                                self.scratch.latent_buf.va,
                                n_new_groups,
                                true,
                            )?;
                            self.runner.rms_norm(
                                dst_k_va,
                                self.scratch.idx_k_raw.va,
                                ikn_va.unwrap(),
                                n_new_groups,
                                idx_hdim,
                                eps,
                                false,
                            )?;
                            self.runner.rope_tail(
                                dst_k_va,
                                cos_va,
                                sin_va,
                                comp_pos_va,
                                n_new_groups,
                                1,
                                idx_hdim,
                                rope_dim,
                                false,
                            )?;
                        }
                        shared_index_k_va = k_cache_va;
                    }

                    if compress_len > 0 {
                        Self::dispatch_linear(
                            &mut self.runner,
                            self.scratch.x_rot.va,
                            iwq_b,
                            self.scratch.idx_q.va,
                            self.scratch.qr.va,
                            n_tok,
                            true,
                        )?;
                        self.runner.rope_tail(
                            self.scratch.idx_q.va,
                            cos_va,
                            sin_va,
                            self.scratch.pos_ids.va,
                            n_tok,
                            idx_heads,
                            idx_hdim,
                            rope_dim,
                            false,
                        )?;
                        let w_scale = (idx_hdim as f32).powf(-0.5) * (idx_heads as f32).powf(-0.5);
                        self.runner.indexer_weights_scale(
                            self.scratch.idx_w.va,
                            self.scratch.x_norm.va,
                            iwproj_va,
                            n_tok,
                            idx_heads,
                            dim,
                            w_scale,
                        )?;
                        self.runner.csa2_indexer_score(
                            self.scratch.idx_scores.va,
                            self.scratch.idx_q.va,
                            shared_index_k_va,
                            self.scratch.idx_w.va,
                            n_tok,
                            compress_len,
                        )?;
                        let mode = if l == cand_src {
                            1
                        } else if l > cand_src {
                            2
                        } else {
                            0
                        };
                        let topk_c = idx_topk.min(compress_len);
                        let comp_topk_va = if ratio == 2 {
                            self.scratch.comp_topk_r2.va
                        } else {
                            self.scratch.comp_topk_r1.va
                        };
                        if tree.is_none() {
                            self.runner.indexer_mask_candidate_topk(
                                comp_topk_va,
                                self.scratch.idx_scores.va,
                                self.scratch.cand_mask.va,
                                n_tok,
                                compress_len,
                                start_pos as i32,
                                ratio,
                                idx_topk,
                                win_n,
                                mode,
                                self.cfg.candidate_topk_blocks,
                                self.cfg.candidate_block_size,
                            )?;
                        } else {
                            for m in 0..n_tok {
                                let sp = tree.map(|tr| tr.spine_ancestor(m)).unwrap_or(m);
                                let cl_m = (start_pos + sp + 1) / ratio;
                                if cl_m > 0 {
                                    self.runner.indexer_mask_candidate_topk(
                                        comp_topk_va + (m as u64) * (topk_c as u64) * 4,
                                        self.scratch.idx_scores.va
                                            + (m as u64) * (compress_len as u64) * 4,
                                        self.scratch.cand_mask.va
                                            + (m as u64) * (compress_len as u64),
                                        1,
                                        cl_m,
                                        -1,
                                        ratio,
                                        idx_topk,
                                        win_n,
                                        mode,
                                        self.cfg.candidate_topk_blocks,
                                        self.cfg.candidate_block_size,
                                    )?;
                                }
                            }
                        }
                        shared_comp_topk = Some((comp_topk_va, topk_c));
                    } else {
                        shared_comp_topk = None;
                    }
                }

                // Write rotated compressed latent into compress_kv_cache[l]
                if is_kv_src && n_new_groups > 0 {
                    let dst_c_va = shared_compress_kv_va
                        + (prev_compress_len as u64) * (head_dim as u64) * 2;
                    // Pure-PM4 GPU memcpy via transpose_tgd(1, 1, n_new_groups * 512)
                    self.runner.transpose_tgd(
                        dst_c_va,
                        self.scratch.latent_buf.va,
                        1,
                        1,
                        n_new_groups * head_dim,
                    )?;
                    self.runner.rope_tail(
                        dst_c_va,
                        cos_va,
                        sin_va,
                        comp_pos_va,
                        n_new_groups,
                        1,
                        head_dim,
                        rope_dim,
                        false,
                    )?;
                }
            }

            // 2f. CSA2 Sparse Attention
            if ratio > 0 && compress_len > 0 {
                if let Some((comp_topk_va, topk_c)) = shared_comp_topk {
                    self.runner.concat_2d_i32(
                        self.scratch.full_topk_idxs.va,
                        win_idxs_va,
                        comp_topk_va,
                        n_tok,
                        win_k,
                        topk_c,
                    )?;
                    let total_k = win_k + topk_c;
                    let split_c = if total_k >= 256 && n_tok <= 6 {
                        4
                    } else if total_k >= 256 && n_tok <= 12 {
                        2
                    } else {
                        1
                    };
                    self.runner.csa2_sparse_attn(
                        self.scratch.attn_o.va,
                        self.scratch.q_buf.va,
                        kv_win_va,
                        shared_compress_kv_va,
                        attn_sink_va,
                        self.scratch.full_topk_idxs.va,
                        self.scratch.part_o.va,
                        self.scratch.part_ml.va,
                        n_tok,
                        win_n,
                        compress_len,
                        total_k,
                        split_c,
                    )?;
                } else {
                    self.runner.csa2_sparse_attn(
                        self.scratch.attn_o.va,
                        self.scratch.q_buf.va,
                        kv_win_va,
                        kv_win_va,
                        attn_sink_va,
                        win_idxs_va,
                        self.scratch.part_o.va,
                        self.scratch.part_ml.va,
                        n_tok,
                        win_n,
                        0,
                        win_k,
                        1,
                    )?;
                }
            } else {
                self.runner.csa2_sparse_attn(
                    self.scratch.attn_o.va,
                    self.scratch.q_buf.va,
                    kv_win_va,
                    kv_win_va,
                    attn_sink_va,
                    win_idxs_va,
                    self.scratch.part_o.va,
                    self.scratch.part_ml.va,
                    n_tok,
                    win_n,
                    0,
                    win_k,
                    1,
                )?;
            }

            // Commit multi-token staged window KV if commit_kv == true (e.g. chunked prefill)
            if multi_staged && commit_kv {
                self.runner.kv_ring_scatter(
                    win_cache_va,
                    self.scratch.win_topk_gpu.va,
                    kv_dst_va,
                    n_tok,
                    start_pos,
                    win_sz,
                    head_dim,
                    0,
                    false,
                )?;
            }

            // 2g. Inverse RoPE + CONCURRENT 8-slice grouped wo_a.slice.0..7 -> wo_b + mHC Post
            self.runner.rope_tail(
                self.scratch.attn_o.va,
                cos_va,
                sin_va,
                self.scratch.pos_ids.va,
                n_tok,
                n_heads,
                head_dim,
                rope_dim,
                true,
            )?;
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.csa2_idx_attn_ms += t_attn0.elapsed().as_secs_f64() * 1000.0;
            }

            let t_wo0 = Instant::now();
            let wo_grouped = self.backbone_layers[l].wo_a_grouped;
            if let Some(tbl) = wo_grouped.filter(|_| n_tok <= 16 && self.runner.has_kernel(0, "dsv41_wo_a_grouped_k10_f16")) {
                self.runner.wo_a_grouped_k10(
                    self.scratch.wo_a_out.va,
                    self.scratch.attn_o.va,
                    tbl.trellis_ptrs_va,
                    tbl.suh_ptrs_va,
                    tbl.svh_ptrs_va,
                    n_tok,
                )?;
            } else if n_tok == 1 {
                let mut wo_items: Vec<(LinearWeight, u64, u64, bool)> =
                    Vec::with_capacity(self.cfg.o_groups);
                for g in 0..self.cfg.o_groups {
                    let w_sl = self.backbone_layers[l].wo_a_slices[g];
                    let in_va = self.scratch.attn_o.va + (g as u64) * (group_in_dim as u64) * 2;
                    let out_va =
                        self.scratch.wo_a_out.va + (g as u64) * (self.cfg.o_lora_rank as u64) * 2;
                    wo_items.push((w_sl, out_va, in_va, true));
                }
                Self::dispatch_linear_group(&mut self.runner, self.scratch.x_rot.va, &wo_items, 1)?;
            } else {
                self.runner.transpose_tgd(
                    self.scratch.attn_o_t.va,
                    self.scratch.attn_o.va,
                    n_tok,
                    self.cfg.o_groups,
                    group_in_dim,
                )?;
                let mut wo_items: Vec<(LinearWeight, u64, u64, bool)> =
                    Vec::with_capacity(self.cfg.o_groups);
                for g in 0..self.cfg.o_groups {
                    let w_sl = self.backbone_layers[l].wo_a_slices[g];
                    let in_va = self.scratch.attn_o_t.va
                        + (g as u64) * (n_tok as u64) * (group_in_dim as u64) * 2;
                    let out_va = self.scratch.wo_a_out_t.va
                        + (g as u64) * (n_tok as u64) * (self.cfg.o_lora_rank as u64) * 2;
                    wo_items.push((w_sl, out_va, in_va, true));
                }
                Self::dispatch_linear_group(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    &wo_items,
                    n_tok,
                )?;
                self.runner.transpose_tgd(
                    self.scratch.wo_a_out.va,
                    self.scratch.wo_a_out_t.va,
                    self.cfg.o_groups,
                    n_tok,
                    self.cfg.o_lora_rank,
                )?;
            }

            Self::dispatch_linear(
                &mut self.runner,
                self.scratch.x_rot.va,
                wo_b,
                self.scratch.attn_proj.va,
                self.scratch.wo_a_out.va,
                n_tok,
                true,
            )?;
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.wo_ms += t_wo0.elapsed().as_secs_f64() * 1000.0;
            }

            let t_mhc1 = Instant::now();
            self.runner.hc_post(
                self.scratch.h_buf.va,
                self.scratch.attn_proj.va,
                self.scratch.h_buf.va,
                self.scratch.hc_post_w.va,
                self.scratch.hc_comb_w.va,
                n_tok,
                dim,
            )?;

            // 2h. FFN mHC Pre + Norm -> moe_x_shared + MoE Router
            // Note: staggered handoff! `nxt_pre_va` holds `attn_pre` from 2c; write `ffn_pre` to `cur_pre_va`!
            Self::run_mhc_pre_and_norm(
                &mut self.runner,
                self.scratch.h_buf.va,
                nxt_pre_va,
                cur_pre_va,
                self.scratch.hc_mixes.va,
                self.scratch.hc_post_w.va,
                self.scratch.hc_comb_w.va,
                self.scratch.x_sub.va,
                self.scratch.x_norm.va,
                hc_ffn_fn_va,
                hc_ffn_scale_va,
                hc_ffn_base_va,
                ffn_norm_va,
                n_tok,
                dim,
                self.cfg.hc_mult,
                eps,
            )?;
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.mhc_ms += t_mhc1.elapsed().as_secs_f64() * 1000.0;
            }

            let t_rtr0 = Instant::now();
            // Copy VRAM x_norm -> cached host moe_x_shared for AMD:1 while router reads L2-cached VRAM x_norm!
            self.runner.vec_add(
                0,
                VecAddKind::F16,
                self.scratch.moe_x_shared.va,
                self.scratch.x_norm.va,
                self.scratch.zeros_vram.va,
                n_tok * dim,
            )?;
            self.runner.moe_gate_sqrtsoftplus(
                self.scratch.router_idx_shared.va,
                self.scratch.router_w_shared.va,
                self.scratch.router_scores.va,
                self.scratch.router_biased.va,
                self.scratch.x_norm.va,
                gate_w_va,
                gate_bias_va,
                n_tok,
                self.cfg.n_routed_experts,
                dim,
                self.cfg.n_activated_experts,
                1.0 / self.cfg.gate_temp,
                self.cfg.route_scale,
            )?;

            // Zero-contention L+1 residual-stream router prefetch predictor (~35 us, 90.7% top-3 precision!):
            // Runs BEFORE the single router `flush_and_wait(0)` (zero extra GPU syncs!), then submits
            // up to `max_pf` predicted L+1 misses onto `lo_ring` ONLY after L's `wait_layer` finishes!
            let max_pf: usize = std::env::var("DSV41_PREFETCH_MAX")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let do_l1_pred = max_pf > 0
                && !do_prof
                && !self.mirror_layer0
                && l >= 3
                && l != 14
                && l + 1 < n_run_layers;
            if do_l1_pred {
                let nl = l + 1;
                let nlw = &self.backbone_layers[nl];
                self.runner.hc_pre_rms_norm_ex(
                    self.scratch.pipe_x_norm.va,
                    self.scratch.h_buf.va,
                    cur_pre_va,
                    nlw.ffn_norm_va,
                    n_tok,
                    dim,
                    eps,
                    true,
                )?;
                self.runner.moe_gate_sqrtsoftplus(
                    self.scratch.pipe_rtr_idx.va,
                    self.scratch.pipe_rtr_w.va,
                    self.scratch.router_scores.va,
                    self.scratch.router_biased.va,
                    self.scratch.pipe_x_norm.va,
                    nlw.gate_w_va,
                    nlw.gate_bias_va,
                    n_tok,
                    self.cfg.n_routed_experts,
                    dim,
                    self.cfg.n_activated_experts,
                    1.0 / self.cfg.gate_temp,
                    self.cfg.route_scale,
                )?;
            }

            // Flush AMD:0 so CPU can read router indices & weights (and predicted L+1 indices!)
            self.runner.flush_and_wait(0)?;
            if do_prof {
                prof.router_ms += t_rtr0.elapsed().as_secs_f64() * 1000.0;
            }

            let num_phys_layers = self.routed_cache.index.num_layers().max(1);
            let mut pred_next_eids: Vec<usize> = Vec::new();
            if do_l1_pred {
                let top_k = self.cfg.n_activated_experts;
                let pred_topk: usize = std::env::var("DSV41_PREFETCH_TOPK")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&v| v >= 1 && v <= top_k)
                    .unwrap_or(3);
                let raw_pred = self.scratch.pipe_rtr_idx.read_i32_vec(n_tok * top_k)?;
                pred_next_eids.reserve(n_tok * pred_topk);
                // Order by rank (rank 0 = 98.5% precision first, then rank 1 = 92.5%, then rank 2 = 81.1%)
                for r in 0..pred_topk {
                    for ti in 0..n_tok {
                        let e = raw_pred[ti * top_k + r];
                        if e >= 0 {
                            pred_next_eids.push(e as usize);
                        }
                    }
                }
            }
            let pred_next_arg = if do_l1_pred && !pred_next_eids.is_empty() {
                Some(((l + 1) % num_phys_layers, pred_next_eids.as_slice(), max_pf))
            } else {
                None
            };

            // 2i. Concurrent 3-tier Grouped MoE + shared_experts -> ffn_out
            let phys_layer = if self.mirror_layer0 {
                0
            } else {
                l % num_phys_layers
            };
            let lookahead_ctx = if multi_staged && l + 1 < n_run_layers && !self.mirror_layer0 {
                let nl = l + 1;
                let nl_ok = !self.cfg.kv_source_layers.contains(&nl)
                    && !self.cfg.index_source_layers.contains(&nl)
                    && !self.cfg.engram_layer_ids.contains(&nl);
                if nl_ok {
                    let next_win_idxs_va = if use_ced_mask && nl > cand_src {
                        self.scratch.win_topk_ced_cpu.va
                    } else {
                        self.scratch.win_topk_cpu.va
                    };
                    Some(CausalLookaheadCtx {
                        next_layer: nl,
                        phys_next_layer: nl % num_phys_layers,
                        cur_pre_va,
                        start_pos,
                        win_n,
                        win_k,
                        win_idxs_va: next_win_idxs_va,
                        shared_compress_kv_va,
                        shared_comp_topk,
                    })
                } else {
                    None
                }
            } else {
                None
            };
            // 2i+2j. Concurrent 3-tier Grouped MoE + shared_experts + fused moe_merge_hc_post!
            crate::timeline::seg_now("dgpu", "dense+router", l as i32, t_layer);
            let t_moe = Instant::now();
            self.run_moe_layer(
                false,
                phys_layer,
                se,
                n_tok,
                self.cfg.n_activated_experts,
                self.scratch.ffn_out.va,
                lookahead_ctx,
                pred_next_arg,
                &mut moe_ms,
                &mut nvme_ms,
                &mut t0_hits,
                &mut t1_hits,
                &mut t15_hits,
                &mut t2_misses,
                &mut prof,
            )?;
            crate::timeline::seg_now("igpu", "experts (incl. NVMe wait)", l as i32, t_moe);
            if do_prof {
                self.runner.flush_and_wait(0)?;
            }
        }
        let t_tail = Instant::now();

        // 3. Final Norm + LM Head + Argmax (if requested)
        let mut pred_tokens = Vec::new();
        let mut nan_inf = 0usize;
        if need_logits {
            let t_lm0 = Instant::now();
            self.runner.hc_pre(
                self.scratch.x_sub.va,
                self.scratch.h_buf.va,
                cur_pre_va,
                n_tok,
                dim,
            )?;
            self.runner.rms_norm(
                self.scratch.x_norm.va,
                self.scratch.x_sub.va,
                self.final_norm_va,
                n_tok,
                dim,
                eps,
                false,
            )?;
            let vocab = self.cfg.vocab_size;
            if full_logits {
                Self::dispatch_linear(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    self.lm_head,
                    self.scratch.logits_f32.va,
                    self.scratch.x_norm.va,
                    n_tok,
                    false,
                )?;
                for t in 0..n_tok {
                    self.runner.argmax(
                        self.scratch.argmax_out.va + (t as u64) * 4,
                        self.scratch.argmax_part_val.va,
                        self.scratch.argmax_part_idx.va,
                        self.scratch.logits_f32.va + (t as u64) * (vocab as u64) * 4,
                        vocab,
                    )?;
                }
            } else {
                let last_x_va = self.scratch.x_norm.va + ((n_tok - 1) as u64) * (dim as u64) * 2;
                Self::dispatch_linear(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    self.lm_head,
                    self.scratch.logits_f32.va,
                    last_x_va,
                    1,
                    false,
                )?;
                self.runner.argmax(
                    self.scratch.argmax_out.va,
                    self.scratch.argmax_part_val.va,
                    self.scratch.argmax_part_idx.va,
                    self.scratch.logits_f32.va,
                    vocab,
                )?;
            }
            self.runner.flush_and_wait(0)?;
            if do_prof {
                prof.lm_head_ms += t_lm0.elapsed().as_secs_f64() * 1000.0;
            }

            if !full_logits && self.sampling.temperature > 0.0 {
                let (tok_s, nans) = self.sample_logits_row(0)?;
                pred_tokens = vec![tok_s];
                nan_inf += nans;
            } else {
                let n_preds = if full_logits { n_tok } else { 1 };
                let raw_preds = self.scratch.argmax_out.read_i32_vec(n_preds)?;
                pred_tokens = raw_preds.into_iter().map(|x| x.max(0) as u32).collect();
            }

            // Fast NaN/Inf audit via host-coherent argmax_part_val (505 f32s in L1 cache = ~1 us!)
            let n_parts = (vocab + 255) / 256;
            let pvals = self.scratch.argmax_part_val.read_i32_vec(n_parts)?;
            for bits in pvals {
                if !f32::from_bits(bits as u32).is_finite() {
                    nan_inf += 1;
                }
            }
        } else {
            self.runner.flush_and_wait(0)?;
        }
        self.flush_pending_t0_sdma()?;
        let _ = self.routed_cache.reap_prefetch(None, false)?;
        crate::timeline::seg_now("dgpu", "lm head + sample", -1, t_tail);

        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        let dense_ms = (total_ms - moe_ms - engram_ms).max(0.0);
        Ok(ForwardResult {
            pred_tokens,
            total_ms,
            dense_ms,
            moe_ms,
            nvme_ms,
            engram_ms,
            t0_hits,
            t1_hits,
            t15_hits,
            t2_misses,
            nan_inf,
            profile: prof,
        })
    }

    /// Commit `n_accept` (`1..=T`) verified tokens after a `commit_kv=false` speculative verify pass,
    /// scattering ONLY `0..n_accept` into all 40 layers' `window_kv_cache[0..128]` and restoring exact
    /// ratio=2 compressor carry-over state (`kv_state[0]`, `score_state[0]`) + `NgramHashState`.
    fn enqueue_commit_spec_kv(&mut self, start_pos: usize, n_accept: usize) -> Result<(), String> {
        let win_sz = self.cfg.window_size;
        let head_dim = self.cfg.head_dim;

        for l in 0..self.backbone_caches.len() {
            let win_va = self.backbone_caches[l].win_kv.va;
            let staged_va = win_va + (win_sz as u64) * (head_dim as u64) * 2;
            self.runner.kv_ring_scatter(
                win_va,
                self.scratch.win_topk_gpu.va,
                staged_va,
                n_accept,
                start_pos,
                win_sz,
                head_dim,
                0,
                false,
            )?;

            // If new_pos = start_pos + n_accept is odd, copy token (n_accept - 1)'s f32 kv_in & score_in
            // into compressor kv_state[0] & score_state[0] (512 f32 == 1024 f16)!
            if (start_pos + n_accept) % 2 == 1 {
                if let (Some(ref kv_st), Some(ref sc_st), Some(ref sp_kv), Some(ref sp_sc)) = (
                    &self.backbone_caches[l].comp_kv_state,
                    &self.backbone_caches[l].comp_score_state,
                    &self.backbone_caches[l].spec_comp_kv_in,
                    &self.backbone_caches[l].spec_comp_score_in,
                ) {
                    let src_off = ((n_accept - 1) as u64) * (head_dim as u64) * 4;
                    self.runner
                        .transpose_tgd(kv_st.va, sp_kv.va + src_off, 1, 1, head_dim * 2)?;
                    self.runner
                        .transpose_tgd(sc_st.va, sp_sc.va + src_off, 1, 1, head_dim * 2)?;
                }
            }
        }
        // Roll back NgramHashState beyond committed length
        if let Some(ref mut ng) = self.ngram_state {
            ng.truncate(0, start_pos + n_accept);
        }
        Ok(())
    }

    pub fn commit_spec_kv(&mut self, start_pos: usize, n_accept: usize) -> Result<(), String> {
        self.enqueue_commit_spec_kv(start_pos, n_accept)?;
        self.runner.flush_and_wait(0)
    }

    /// Exact KV + compressor + indexer + Engram + DSpark main_hidden commit for a verified `DraftTree`
    /// winning path `commit_nodes` (`[0, ...]`). Fast-paths to `enqueue_commit_spec_kv` when the winning
    /// path stayed on the primary spine; otherwise gathers the exact branch states across all 40 layers!
    /// Returns `(main_hidden_va_to_seed, last_hidden_tok_idx)` for `dspark_prefill_seed` / `save_last_main_hidden`.
    fn enqueue_commit_spec_tree_kv(
        &mut self,
        start_pos: usize,
        tree: &DraftTree,
        commit_nodes: &[usize],
    ) -> Result<(u64, usize), String> {
        let n_commit = commit_nodes.len();
        let stayed_on_spine = commit_nodes.iter().enumerate().all(|(k, &node)| node == k);
        if stayed_on_spine {
            self.enqueue_commit_spec_kv(start_pos, n_commit)?;
            if let Some(ref mut ng) = self.ngram_state {
                let c_ids: Vec<i32> = commit_nodes.iter().map(|&u| tree.tokens[u] as i32).collect();
                let _ = ng.forward(&c_ids, 1, n_commit, start_pos, None)?;
            }
            return Ok((self.scratch.main_hidden.va, n_commit - 1));
        }

        let win_sz = self.cfg.window_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.rope_head_dim;
        let idx_hdim = self.cfg.index_head_dim;
        let eps = self.cfg.norm_eps;

        // 1. Gather winning path's staged_kv into window_kv_cache[(start_pos + k) % win_sz] for all 40 layers
        for l in 0..self.backbone_caches.len() {
            let win_va = self.backbone_caches[l].win_kv.va;
            let staged_va = win_va + (win_sz as u64) * (head_dim as u64) * 2;
            for (k, &node) in commit_nodes.iter().enumerate() {
                let dst_slot = (start_pos + k) % win_sz;
                let dst_va = win_va + (dst_slot as u64) * (head_dim as u64) * 2;
                let src_va = staged_va + (node as u64) * (head_dim as u64) * 2;
                self.runner.transpose_tgd(dst_va, src_va, 1, 1, head_dim)?;
            }
        }

        // 2. Re-commit exact compressed KV & indexer keys on kv_source_layers (L2, L8, L14, L20)
        let prev_c2 = start_pos / 2;
        let cur_c2 = (start_pos + n_commit) / 2;
        let n_new_c2 = cur_c2.saturating_sub(prev_c2);
        if n_new_c2 > 0 {
            let p2: Vec<i32> = (0..n_new_c2).map(|j| ((prev_c2 + j) * 2) as i32).collect();
            self.scratch.comp_pos_r2.write_i32_slice(&p2)?;
        }
        let p1: Vec<i32> = (0..n_commit).map(|k| (start_pos + k) as i32).collect();
        self.scratch.comp_pos_r1.write_i32_slice(&p1)?;
        wc_sfence();

        let kv_sources = self.cfg.kv_source_layers.clone();
        for l in kv_sources {
            let ratio = self.cfg.compress_ratio(l);
            if ratio == 0 {
                continue;
            }
            let prev_cl = start_pos / ratio;
            let cur_cl = (start_pos + n_commit) / ratio;
            let n_new = cur_cl.saturating_sub(prev_cl);
            let comp_pos_va = if ratio == 2 {
                self.scratch.comp_pos_r2.va
            } else {
                self.scratch.comp_pos_r1.va
            };
            let cos_va = self.rope_comp_cos.va;
            let sin_va = self.rope_comp_sin.va;

            if ratio > 1 {
                let kv_st_va = self.backbone_caches[l].comp_kv_state.as_ref().unwrap().va;
                let sc_st_va = self.backbone_caches[l].comp_score_state.as_ref().unwrap().va;
                let prev_kv_va = self.backbone_caches[l].spec_prev_kv_state.as_ref().unwrap().va;
                let prev_sc_va = self.backbone_caches[l].spec_prev_score_state.as_ref().unwrap().va;
                let sp_kv_va = self.backbone_caches[l].spec_comp_kv_in.as_ref().unwrap().va;
                let sp_sc_va = self.backbone_caches[l].spec_comp_score_in.as_ref().unwrap().va;
                let c_norm_va = self.backbone_layers[l].compressor.as_ref().unwrap().norm_va;

                // Restore exact pre-step carry state, then pool winning path nodes in order
                self.runner.transpose_tgd(kv_st_va, prev_kv_va, 1, 1, ratio * head_dim * 2)?;
                self.runner.transpose_tgd(sc_st_va, prev_sc_va, 1, 1, ratio * head_dim * 2)?;
                let mut g_out = 0usize;
                for (k, &node) in commit_nodes.iter().enumerate() {
                    let p = start_pos + k;
                    let out_va = self.scratch.latent_buf.va + (g_out as u64) * (head_dim as u64) * 2;
                    self.runner.compressor_r2_pool(
                        out_va,
                        kv_st_va,
                        sc_st_va,
                        sp_kv_va + (node as u64) * (head_dim as u64) * 4,
                        sp_sc_va + (node as u64) * (head_dim as u64) * 4,
                        c_norm_va,
                        1,
                        p,
                        head_dim,
                        eps,
                    )?;
                    if (p + 1) % ratio == 0 {
                        g_out += 1;
                    }
                }
            } else {
                // ratio == 1 (L20): gather pre-RoPE latent_buf[node] for winning path
                let sl_r1_va = self.backbone_caches[l].spec_latent_r1.as_ref().unwrap().va;
                for (k, &node) in commit_nodes.iter().enumerate() {
                    let dst_va = self.scratch.latent_buf.va + (k as u64) * (head_dim as u64) * 2;
                    let src_va = sl_r1_va + (node as u64) * (head_dim as u64) * 2;
                    self.runner.transpose_tgd(dst_va, src_va, 1, 1, head_dim)?;
                }
            }

            if n_new > 0 {
                if let Some(ref idx_w) = self.backbone_layers[l].indexer {
                    let k_cache_va = self.backbone_caches[l].index_k.as_ref().unwrap().va;
                    let dst_k_va = k_cache_va + (prev_cl as u64) * (idx_hdim as u64) * 2;
                    Self::dispatch_linear(
                        &mut self.runner,
                        self.scratch.x_rot.va,
                        idx_w.wk.unwrap(),
                        self.scratch.idx_k_raw.va,
                        self.scratch.latent_buf.va,
                        n_new,
                        true,
                    )?;
                    self.runner.rms_norm(
                        dst_k_va,
                        self.scratch.idx_k_raw.va,
                        idx_w.k_norm_va.unwrap(),
                        n_new,
                        idx_hdim,
                        eps,
                        false,
                    )?;
                    self.runner.rope_tail(
                        dst_k_va,
                        cos_va,
                        sin_va,
                        comp_pos_va,
                        n_new,
                        1,
                        idx_hdim,
                        rope_dim,
                        false,
                    )?;
                }
                let comp_kv_va = self.backbone_caches[l].comp_kv.as_ref().unwrap().va;
                let dst_c_va = comp_kv_va + (prev_cl as u64) * (head_dim as u64) * 2;
                self.runner.transpose_tgd(
                    dst_c_va,
                    self.scratch.latent_buf.va,
                    1,
                    1,
                    n_new * head_dim,
                )?;
                self.runner.rope_tail(
                    dst_c_va,
                    cos_va,
                    sin_va,
                    comp_pos_va,
                    n_new,
                    1,
                    head_dim,
                    rope_dim,
                    false,
                )?;
            }
        }

        // 3. Commit exact winning path into NgramHashState
        if let Some(ref mut ng) = self.ngram_state {
            let c_ids: Vec<i32> = commit_nodes.iter().map(|&u| tree.tokens[u] as i32).collect();
            let _ = ng.forward(&c_ids, 1, n_commit, start_pos, None)?;
        }

        // 4. Gather winning path's main_hidden into `tree_main_hidden` for DSpark prefill seed
        if self.enable_dspark {
            let stride = self.cfg.dspark_target_layer_ids.len() * self.cfg.dim;
            for (k, &node) in commit_nodes.iter().enumerate() {
                let dst_va = self.scratch.tree_main_hidden.va + (k as u64) * (stride as u64) * 2;
                let src_va = self.scratch.main_hidden.va + (node as u64) * (stride as u64) * 2;
                self.runner.transpose_tgd(dst_va, src_va, 1, 1, stride)?;
            }
        }

        Ok((self.scratch.tree_main_hidden.va, n_commit - 1))
    }

    /// Seed `DSpark` (`mtp.0..2`) sliding-window KV caches from `main_hidden[0..n_tok]` at `start_pos` (enqueued).
    fn enqueue_dspark_prefill_seed(
        &mut self,
        main_hidden_va: u64,
        start_pos: usize,
        n_tok: usize,
    ) -> Result<(), String> {
        if !self.enable_dspark || self.mtp_layers.is_empty() || n_tok == 0 {
            return Ok(());
        }
        let dim = self.cfg.dim;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.rope_head_dim;
        let win_sz = self.cfg.window_size;
        let eps = self.cfg.norm_eps;

        let pos_vec: Vec<i32> = (0..n_tok).map(|t| (start_pos + t) as i32).collect();
        self.scratch.dspark_pos_ids.write_i32_slice(&pos_vec)?;
        wc_sfence();

        let mp = self.mtp_layers[0]
            .main_proj
            .ok_or_else(|| "mtp.0 missing main_proj".to_string())?;
        let mn_va = self.mtp_layers[0]
            .main_norm_va
            .ok_or_else(|| "mtp.0 missing main_norm".to_string())?;

        Self::dispatch_linear(
            &mut self.runner,
            self.scratch.x_rot.va,
            mp,
            self.scratch.x_sub.va,
            main_hidden_va,
            n_tok,
            true,
        )?;
        self.runner.rms_norm(
            self.scratch.dspark_main_x.va,
            self.scratch.x_sub.va,
            mn_va,
            n_tok,
            dim,
            eps,
            false,
        )?;

        for s in 0..self.mtp_layers.len() {
            let wkv = self.mtp_layers[s].wkv;
            let kv_norm_va = self.mtp_layers[s].kv_norm_va;
            let win_va = self.mtp_win_caches[s].va;
            Self::dispatch_linear(
                &mut self.runner,
                self.scratch.x_rot.va,
                wkv,
                self.scratch.kv_raw.va,
                self.scratch.dspark_main_x.va,
                n_tok,
                true,
            )?;
            self.runner.rms_norm(
                self.scratch.dspark_main_kv.va,
                self.scratch.kv_raw.va,
                kv_norm_va,
                n_tok,
                head_dim,
                eps,
                false,
            )?;
            self.runner.rope_tail(
                self.scratch.dspark_main_kv.va,
                self.rope_base_cos.va,
                self.rope_base_sin.va,
                self.scratch.dspark_pos_ids.va,
                n_tok,
                1,
                head_dim,
                rope_dim,
                false,
            )?;
            self.runner.kv_ring_scatter(
                win_va,
                self.scratch.win_topk_gpu.va,
                self.scratch.dspark_main_kv.va,
                n_tok,
                start_pos,
                win_sz,
                head_dim,
                0,
                false,
            )?;
        }
        Ok(())
    }

    pub fn dspark_prefill_seed(
        &mut self,
        main_hidden_va: u64,
        start_pos: usize,
        n_tok: usize,
    ) -> Result<(), String> {
        self.enqueue_dspark_prefill_seed(main_hidden_va, start_pos, n_tok)?;
        self.runner.flush_and_wait(0)
    }

    /// Save token `tok_idx` from `main_hidden_va` into `scratch.last_main_hidden` (enqueued).
    fn enqueue_save_last_main_hidden(&mut self, main_hidden_va: u64, tok_idx: usize) -> Result<(), String> {
        let stride = self.cfg.dspark_target_layer_ids.len() * self.cfg.dim;
        let src_va = main_hidden_va + (tok_idx as u64) * (stride as u64) * 2;
        self.runner
            .transpose_tgd(self.scratch.last_main_hidden.va, src_va, 1, 1, stride)
    }

    fn save_last_main_hidden(&mut self, tok_idx: usize) -> Result<(), String> {
        self.enqueue_save_last_main_hidden(self.scratch.main_hidden.va, tok_idx)?;
        self.runner.flush_and_wait(0)
    }

    /// Read top-1 and runner-up top-2 `(id, logit)` from host-coherent `argmax_part_val`/`argmax_part_idx`
    /// right after `dspark_markov_step` (~1.5 us, ZERO extra GPU kernels!).
    fn read_markov_top2(&self, top1_id: u32) -> Result<(f32, u32, f32), String> {
        let n_parts = (self.cfg.vocab_size + 255) / 256;
        let pvals_i32 = self.scratch.argmax_part_val.read_i32_vec(n_parts)?;
        let pidxs = self.scratch.argmax_part_idx.read_i32_vec(n_parts)?;
        let mut best1 = f32::NEG_INFINITY;
        let mut best2 = f32::NEG_INFINITY;
        let mut id2 = top1_id;
        for (&vb, &idx) in pvals_i32.iter().zip(pidxs.iter()) {
            let v = f32::from_bits(vb as u32);
            let uid = idx.max(0) as u32;
            if uid == top1_id {
                if v > best1 {
                    best1 = v;
                }
            } else if v > best2 {
                best2 = v;
                id2 = uid;
            }
        }
        Ok((best1, id2, best2))
    }

    /// Run one extra `dspark_markov_step` at block position `step_idx` (`1..5`) conditioned on
    /// branch parent token `prev_tok` (`0.35 ms`) to extend a micro-tree branch by 1 child!
    fn dspark_extend_markov_at(&mut self, step_idx: usize, prev_tok: u32) -> Result<u32, String> {
        let last_mtp = self.mtp_layers.last().unwrap();
        let markov_w2_va = last_mtp.markov_w2_va.unwrap();
        let rank = self.cfg.dspark_markov_rank;
        let vocab = self.cfg.vocab_size;
        let markov_w1 = self
            .markov_w1_mmap
            .as_ref()
            .ok_or_else(|| "missing mtp.2.markov_head.markov_w1".to_string())?;
        {
            let mb = self.scratch.dspark_markov_emb.slice_mut()?;
            let f32s = unsafe {
                std::slice::from_raw_parts_mut(mb.as_mut_ptr() as *mut f32, rank)
            };
            markov_w1.lookup_to_f32(&[prev_tok], f32s)?;
        }
        wc_sfence();
        self.runner.dspark_markov_step(
            self.scratch.argmax_out.va,
            self.scratch.dspark_markov_logits.va,
            self.scratch.argmax_part_val.va,
            self.scratch.argmax_part_idx.va,
            markov_w2_va,
            self.scratch.dspark_markov_emb.va,
            self.scratch.logits_f32.va + (step_idx as u64) * (vocab as u64) * 4,
            vocab,
            rank,
        )?;
        self.runner.flush_and_wait(0)?;
        Ok(self.scratch.argmax_out.read_i32_vec(1)?[0].max(0) as u32)
    }

    /// Run 3-layer native `DSpark` (`mtp.0..2`) to draft `block_size=5` tokens + confidences!
    pub fn dspark_draft(
        &mut self,
        cur_tok: u32,
        main_hidden_va: u64,
        start_pos: usize,
        prof: &mut ProfileStats,
    ) -> Result<([u32; 5], [f32; 5]), String> {
        let (d5, c5, _, _) = self.dspark_draft_ex(cur_tok, main_hidden_va, start_pos, prof)?;
        Ok((d5, c5))
    }

    /// Run 3-layer native `DSpark` (`mtp.0..2`) returning `(top1[5], conf[5], top2[5], margin[5])`!
    pub fn dspark_draft_ex(
        &mut self,
        cur_tok: u32,
        main_hidden_va: u64,
        start_pos: usize,
        prof: &mut ProfileStats,
    ) -> Result<([u32; 5], [f32; 5], [u32; 5], [f32; 5]), String> {
        if !self.enable_dspark || self.mtp_layers.len() < 3 {
            return Err("DSpark MTP is not loaded".to_string());
        }
        let bsz = self.cfg.dspark_block_size;
        if bsz != 5 {
            return Err(format!("expected dspark_block_size=5, got {}", bsz));
        }
        let dim = self.cfg.dim;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.rope_head_dim;
        let n_heads = self.cfg.n_heads;
        let win_sz = self.cfg.window_size;
        let eps = self.cfg.norm_eps;
        let group_in_dim = (n_heads * head_dim) / self.cfg.o_groups;
        let do_prof = self.enable_profile;
        let t_mtp_dense0 = Instant::now();

        // 1. CPU embed `[cur_tok, NOISE, NOISE, NOISE, NOISE]` + pos_ids + dspark_topk_idxs
        let noise = self.cfg.dspark_noise_token_id;
        let draft_in = [cur_tok, noise, noise, noise, noise];
        {
            let emb_bytes = self.scratch.tok_emb.slice_mut()?;
            let emb_u16 = unsafe {
                std::slice::from_raw_parts_mut(emb_bytes.as_mut_ptr() as *mut u16, bsz * dim)
            };
            self.embed_mmap.lookup_to_f16(&draft_in, emb_u16)?;
        }
        let d_start = start_pos + 1;
        let d_pos: Vec<i32> = (0..bsz).map(|j| (d_start + j) as i32).collect();
        self.scratch.pos_ids.write_i32_slice(&d_pos)?;
        self.scratch
            .dspark_pos_ids
            .write_i32_slice(&[start_pos as i32])?;

        let (d_topk_vec, d_topk) = build_dspark_topk_idxs(win_sz, bsz, start_pos + 1);
        self.scratch.dspark_topk_idxs.write_i32_slice(&d_topk_vec)?;
        wc_sfence();

        // 2. Project main_hidden[1, 15360] -> main_x[1, 5120] and hc_init draft block [5, 4, 5120]
        let mp = self.mtp_layers[0].main_proj.unwrap();
        let mn_va = self.mtp_layers[0].main_norm_va.unwrap();
        Self::dispatch_linear(
            &mut self.runner,
            self.scratch.x_rot.va,
            mp,
            self.scratch.x_sub.va,
            main_hidden_va,
            1,
            true,
        )?;
        self.runner.rms_norm(
            self.scratch.dspark_main_x.va,
            self.scratch.x_sub.va,
            mn_va,
            1,
            dim,
            eps,
            false,
        )?;

        let cur_pre_va = self.scratch.pre_mix_a.va;
        let nxt_pre_va = self.scratch.pre_mix_b.va;
        self.runner.hc_init(
            self.scratch.h_buf.va,
            cur_pre_va,
            self.scratch.tok_emb.va,
            bsz,
            dim,
        )?;

        if let Some(ref mut mc) = self.mtp_cache {
            mc.advance_step();
        }

        let mut mtp_moe_ms = 0.0;
        let mut dummy_nvme_ms = 0.0;
        let mut dummy_t0 = 0;
        let mut dummy_t1 = 0;
        let mut dummy_t15 = 0;
        let mut dummy_t2 = 0;
        let mut mtp_sub_prof = ProfileStats::default();

        // 3. 3 MTP stages (`mtp.0..2`)
        for s in 0..self.mtp_layers.len() {
            let ml = &self.mtp_layers[s];
            let hc_attn_fn_va = ml.hc_attn_fn_va;
            let hc_attn_scale_va = ml.hc_attn_scale_va;
            let hc_attn_base_va = ml.hc_attn_base_va;
            let attn_norm_va = ml.attn_norm_va;
            let wq_a = ml.wq_a;
            let q_norm_va = ml.q_norm_va;
            let wq_b = ml.wq_b;
            let wkv = ml.wkv;
            let kv_norm_va = ml.kv_norm_va;
            let attn_sink_va = ml.attn_sink_va;
            let wo_b = ml.wo_b;
            let hc_ffn_fn_va = ml.hc_ffn_fn_va;
            let hc_ffn_scale_va = ml.hc_ffn_scale_va;
            let hc_ffn_base_va = ml.hc_ffn_base_va;
            let ffn_norm_va = ml.ffn_norm_va;
            let gate_w_va = ml.gate_w_va;
            let gate_bias_va = ml.gate_bias_va;
            let se = SharedExpertWeights {
                w1: ml.shared_experts.w1,
                w3: ml.shared_experts.w3,
                w2: ml.shared_experts.w2,
            };
            let win_va = self.mtp_win_caches[s].va;

            // Update window_kv_cache[start_pos % 128] with main_kv
            Self::dispatch_linear(
                &mut self.runner,
                self.scratch.x_rot.va,
                wkv,
                self.scratch.kv_raw.va,
                self.scratch.dspark_main_x.va,
                1,
                true,
            )?;
            self.runner.rms_norm(
                self.scratch.dspark_main_kv.va,
                self.scratch.kv_raw.va,
                kv_norm_va,
                1,
                head_dim,
                eps,
                false,
            )?;
            self.runner.rope_tail(
                self.scratch.dspark_main_kv.va,
                self.rope_base_cos.va,
                self.rope_base_sin.va,
                self.scratch.dspark_pos_ids.va,
                1,
                1,
                head_dim,
                rope_dim,
                false,
            )?;
            self.runner.kv_ring_scatter(
                win_va,
                self.scratch.win_topk_gpu.va,
                self.scratch.dspark_main_kv.va,
                1,
                start_pos,
                win_sz,
                head_dim,
                0,
                false,
            )?;

            // Attention mHC Pre + Norm (concurrent)
            Self::run_mhc_pre_and_norm(
                &mut self.runner,
                self.scratch.h_buf.va,
                cur_pre_va,
                nxt_pre_va,
                self.scratch.hc_mixes.va,
                self.scratch.hc_post_w.va,
                self.scratch.hc_comb_w.va,
                self.scratch.x_sub.va,
                self.scratch.x_norm.va,
                hc_attn_fn_va,
                hc_attn_scale_va,
                hc_attn_base_va,
                attn_norm_va,
                bsz,
                dim,
                self.cfg.hc_mult,
                eps,
            )?;

            // Draft Q & Draft KV (concurrent wq_a + wkv -> concurrent q_norm + kv_norm!)
            Self::dispatch_linear_group(
                &mut self.runner,
                self.scratch.x_rot.va,
                &[
                    (wq_a, self.scratch.qr_raw.va, self.scratch.x_norm.va, true),
                    (wkv, self.scratch.kv_raw.va, self.scratch.x_norm.va, true),
                ],
                bsz,
            )?;
            self.runner.rms_norm_ex(
                self.scratch.qr.va,
                self.scratch.qr_raw.va,
                q_norm_va,
                bsz,
                self.cfg.q_lora_rank,
                eps,
                false,
                false,
            )?;
            self.runner.rms_norm_ex(
                self.scratch.kv_cur.va,
                self.scratch.kv_raw.va,
                kv_norm_va,
                bsz,
                head_dim,
                eps,
                false,
                false,
            )?;
            self.runner.exec_barrier(0);

            Self::dispatch_linear(
                &mut self.runner,
                self.scratch.x_rot.va,
                wq_b,
                self.scratch.q_buf.va,
                self.scratch.qr.va,
                bsz,
                true,
            )?;
            self.runner.rope_tail(
                self.scratch.q_buf.va,
                self.rope_base_cos.va,
                self.rope_base_sin.va,
                self.scratch.pos_ids.va,
                bsz,
                n_heads,
                head_dim,
                rope_dim,
                false,
            )?;
            self.runner.rope_tail(
                self.scratch.kv_cur.va,
                self.rope_base_cos.va,
                self.rope_base_sin.va,
                self.scratch.pos_ids.va,
                bsz,
                1,
                head_dim,
                rope_dim,
                false,
            )?;

            // Bidirectional sparse_attn over [win_kv_cache[128], draft_kv[5]]
            self.runner.csa2_sparse_attn(
                self.scratch.attn_o.va,
                self.scratch.q_buf.va,
                win_va,
                self.scratch.kv_cur.va,
                attn_sink_va,
                self.scratch.dspark_topk_idxs.va,
                self.scratch.part_o.va,
                self.scratch.part_ml.va,
                bsz,
                win_sz,
                bsz,
                d_topk,
                1,
            )?;
            self.runner.rope_tail(
                self.scratch.attn_o.va,
                self.rope_base_cos.va,
                self.rope_base_sin.va,
                self.scratch.pos_ids.va,
                bsz,
                n_heads,
                head_dim,
                rope_dim,
                true,
            )?;

            // CONCURRENT grouped wo_a.slice.0..7 -> wo_b
            let mtp_wo_grouped = self.mtp_layers[s].wo_a_grouped;
            if let Some(tbl) = mtp_wo_grouped.filter(|_| bsz <= 16 && self.runner.has_kernel(0, "dsv41_wo_a_grouped_k10_f16")) {
                self.runner.wo_a_grouped_k10(
                    self.scratch.wo_a_out.va,
                    self.scratch.attn_o.va,
                    tbl.trellis_ptrs_va,
                    tbl.suh_ptrs_va,
                    tbl.svh_ptrs_va,
                    bsz,
                )?;
            } else {
                self.runner.transpose_tgd(
                    self.scratch.attn_o_t.va,
                    self.scratch.attn_o.va,
                    bsz,
                    self.cfg.o_groups,
                    group_in_dim,
                )?;
                let mut wo_items: Vec<(LinearWeight, u64, u64, bool)> =
                    Vec::with_capacity(self.cfg.o_groups);
                for g in 0..self.cfg.o_groups {
                    let w_sl = self.mtp_layers[s].wo_a_slices[g];
                    let in_va = self.scratch.attn_o_t.va
                        + (g as u64) * (bsz as u64) * (group_in_dim as u64) * 2;
                    let out_va = self.scratch.wo_a_out_t.va
                        + (g as u64) * (bsz as u64) * (self.cfg.o_lora_rank as u64) * 2;
                    wo_items.push((w_sl, out_va, in_va, true));
                }
                Self::dispatch_linear_group(&mut self.runner, self.scratch.x_rot.va, &wo_items, bsz)?;
                self.runner.transpose_tgd(
                    self.scratch.wo_a_out.va,
                    self.scratch.wo_a_out_t.va,
                    self.cfg.o_groups,
                    bsz,
                    self.cfg.o_lora_rank,
                )?;
            }
            Self::dispatch_linear(
                &mut self.runner,
                self.scratch.x_rot.va,
                wo_b,
                self.scratch.attn_proj.va,
                self.scratch.wo_a_out.va,
                bsz,
                true,
            )?;
            self.runner.hc_post(
                self.scratch.h_buf.va,
                self.scratch.attn_proj.va,
                self.scratch.h_buf.va,
                self.scratch.hc_post_w.va,
                self.scratch.hc_comb_w.va,
                bsz,
                dim,
            )?;

            // FFN mHC Pre + Norm + MTP MoE Router (128 experts, top_k=3)
            Self::run_mhc_pre_and_norm(
                &mut self.runner,
                self.scratch.h_buf.va,
                nxt_pre_va,
                cur_pre_va,
                self.scratch.hc_mixes.va,
                self.scratch.hc_post_w.va,
                self.scratch.hc_comb_w.va,
                self.scratch.x_sub.va,
                self.scratch.x_norm.va,
                hc_ffn_fn_va,
                hc_ffn_scale_va,
                hc_ffn_base_va,
                ffn_norm_va,
                bsz,
                dim,
                self.cfg.hc_mult,
                eps,
            )?;
            self.runner.vec_add(
                0,
                VecAddKind::F16,
                self.scratch.moe_x_shared.va,
                self.scratch.x_norm.va,
                self.scratch.zeros_vram.va,
                bsz * dim,
            )?;
            self.runner.moe_gate_sqrtsoftplus(
                self.scratch.router_idx_shared.va,
                self.scratch.router_w_shared.va,
                self.scratch.router_scores.va,
                self.scratch.router_biased.va,
                self.scratch.x_norm.va,
                gate_w_va,
                gate_bias_va,
                bsz,
                self.cfg.dspark_n_routed_experts,
                dim,
                self.cfg.dspark_n_activated_experts,
                1.0 / self.cfg.gate_temp,
                self.cfg.route_scale,
            )?;
            self.runner.flush_and_wait(0)?;

            // Grouped Multi-Token Packed MoE on mtp.s (w=5 x top_k=3 = 15 slots -> ~5-7 unique groups!)
            self.run_moe_layer(
                true,
                s,
                se,
                bsz,
                self.cfg.dspark_n_activated_experts,
                self.scratch.ffn_out.va,
                None,
                None,
                &mut mtp_moe_ms,
                &mut dummy_nvme_ms,
                &mut dummy_t0,
                &mut dummy_t1,
                &mut dummy_t15,
                &mut dummy_t2,
                &mut mtp_sub_prof,
            )?;
        }

        // 4. DSpark Head: x_collapsed = hc_pre(h, cur_pre) -> norm -> lm_head[5, V] (t16 WMMA!)
        let last_mtp = self.mtp_layers.last().unwrap();
        let mtp_norm_va = last_mtp.final_norm_va.unwrap();
        let markov_w2_va = last_mtp.markov_w2_va.unwrap();
        let conf_proj_va = last_mtp.conf_proj_va.unwrap();
        let rank = self.cfg.dspark_markov_rank;
        let vocab = self.cfg.vocab_size;

        if do_prof {
            self.runner.flush_and_wait(0)?;
            prof.mtp_dense_ms +=
                (t_mtp_dense0.elapsed().as_secs_f64() * 1000.0 - mtp_moe_ms).max(0.0);
            prof.mtp_moe_ms += mtp_moe_ms;
        }
        let t_mtp_lm0 = Instant::now();

        self.runner.hc_pre(
            self.scratch.x_sub.va, // pre-norm x_collapsed[5, 5120] (needed by confidence_head!)
            self.scratch.h_buf.va,
            cur_pre_va,
            bsz,
            dim,
        )?;
        self.runner.rms_norm(
            self.scratch.x_norm.va,
            self.scratch.x_sub.va,
            mtp_norm_va,
            bsz,
            dim,
            eps,
            false,
        )?;
        Self::dispatch_linear(
            &mut self.runner,
            self.scratch.x_rot.va,
            self.lm_head,
            self.scratch.logits_f32.va,
            self.scratch.x_norm.va,
            bsz,
            false,
        )?;
        self.runner.flush_and_wait(0)?;
        if do_prof {
            prof.mtp_lm_head_ms += t_mtp_lm0.elapsed().as_secs_f64() * 1000.0;
        }

        // 5. Sequential Markov head (5 steps): markov_w1 CPU mmap -> dspark_markov_step -> argmax
        let t_mk0 = Instant::now();
        let markov_w1 = self
            .markov_w1_mmap
            .as_ref()
            .ok_or_else(|| "missing mtp.2.markov_head.markov_w1 CPU mmap".to_string())?;

        let mut draft_ids = [0u32; 5];
        let mut top2_ids = [0u32; 5];
        let mut margins = [f32::INFINITY; 5];
        let do_stochastic = self.sampling.temperature > 0.0;
        self.last_draft_qs.clear();
        let mut tok = cur_tok;
        for i in 0..bsz {
            {
                let mb = self.scratch.dspark_markov_emb.slice_mut()?;
                let f32s = unsafe {
                    std::slice::from_raw_parts_mut(mb.as_mut_ptr() as *mut f32, bsz * rank)
                };
                markov_w1.lookup_to_f32(&[tok], &mut f32s[i * rank..(i + 1) * rank])?;
            }
            wc_sfence();
            self.runner.dspark_markov_step(
                self.scratch.argmax_out.va,
                self.scratch.dspark_markov_logits.va,
                self.scratch.argmax_part_val.va,
                self.scratch.argmax_part_idx.va,
                markov_w2_va,
                self.scratch.dspark_markov_emb.va + (i as u64) * (rank as u64) * 4,
                self.scratch.logits_f32.va + (i as u64) * (vocab as u64) * 4,
                vocab,
                rank,
            )?;
            self.runner.flush_and_wait(0)?;
            let next_id = if do_stochastic {
                let (q_i, _) = {
                    let logits = self.read_markov_logits_f32()?;
                    sparse_probs_from_logits(logits, self.sampling.temperature, self.sampling.top_p)
                };
                let u = self.rng.next_f32();
                let sampled = sample_from_sparse(&q_i, u);
                self.last_draft_qs.push(q_i);
                sampled
            } else {
                let id = self.scratch.argmax_out.read_i32_vec(1)?[0].max(0) as u32;
                let (v1, id2, v2) = self.read_markov_top2(id)?;
                top2_ids[i] = id2;
                margins[i] = if v1.is_finite() && v2.is_finite() {
                    (v1 - v2).max(0.0)
                } else {
                    f32::INFINITY
                };
                id
            };
            draft_ids[i] = next_id;
            tok = next_id;
        }

        // 6. Confidence head over pre-norm x_collapsed[5, 5120] + markov_emb[5, 256]
        self.runner.dspark_conf_dot(
            self.scratch.dspark_conf_out.va,
            self.scratch.x_sub.va,
            self.scratch.dspark_markov_emb.va,
            conf_proj_va,
            bsz,
            dim,
            rank,
        )?;
        self.runner.flush_and_wait(0)?;
        if do_prof {
            prof.markov_ms += t_mk0.elapsed().as_secs_f64() * 1000.0;
        }
        let conf_v = Self::read_f32s(&self.scratch.dspark_conf_out, bsz)?;
        let mut conf = [0.0f32; 5];
        conf.copy_from_slice(&conf_v[..5]);

        Ok((draft_ids, conf, top2_ids, margins))
    }

    /// Layer-Outer Super-Batch CED Prefill (`17 <= orig_n <= SUPER_BATCH_T`):
    /// Processes ALL `orig_n` tokens layer-by-layer (`L0..=20`), drops `0..ced_drop_after_l20` right after
    /// `L20`, then runs `L21..=39` on ONLY the last `<= 128` tail tokens — with 1 `flush_and_wait` per layer
    /// and Grouped Multi-Token WMMA MoE across ALL `cur_n` tokens at once (`>= 200 pp/s`!).
    #[allow(clippy::too_many_arguments)]
    fn forward_superbatch(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        max_layer_exclusive: usize,
        ced_drop_after_l20: usize,
        is_last_chunk: bool,
        need_main_hidden: bool,
    ) -> Result<ForwardResult, String> {
        let t_all = Instant::now();
        let orig_n = token_ids.len();
        if orig_n == 0 {
            return Err("forward_superbatch requires non-empty token_ids".to_string());
        }
        if start_pos + orig_n > self.cfg.max_seq_len {
            return Err(format!(
                "sequence position {} exceeds max_seq_len {}",
                start_pos + orig_n,
                self.cfg.max_seq_len
            ));
        }

        let dim = self.cfg.dim;
        let inter = self.cfg.moe_inter_dim;
        let eps = self.cfg.norm_eps;
        let win_sz = self.cfg.window_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.rope_head_dim;
        let n_heads = self.cfg.n_heads;
        let idx_heads = self.cfg.index_n_heads;
        let idx_hdim = self.cfg.index_head_dim;
        let idx_topk = self.cfg.index_topk;
        let cand_src = self.cfg.candidate_source_layer;
        let group_in_dim = (n_heads * head_dim) / self.cfg.o_groups;
        let top_k = self.cfg.n_activated_experts;
        let max_slots = orig_n * top_k;
        let tile_n_cap = orig_n.min(MOE_TILE_T);
        let tile_slots_cap = tile_n_cap * top_k;
        let max_comp_stride = (start_pos + orig_n).max(1);

        let mut moe_ms = 0.0f64;
        let mut nvme_ms = 0.0f64;
        let mut engram_ms = 0.0f64;
        let mut t0_hits = 0u64;
        let mut t1_hits = 0u64;
        let mut t15_hits = 0u64;
        let mut t2_misses = 0u64;
        let mut prof = ProfileStats::default();
        let do_prof = self.enable_profile;
        let t_prep = Instant::now();

        // 0. Allocate temporary super-batch buffers (dropped when prefill finishes -> 0 extra decode VRAM!)
        let mut tok_emb_sb = self.runner.alloc_host_coherent_shared(orig_n * dim * 2)?;
        let mut pos_ids_sb = self.runner.alloc_host_coherent_shared(orig_n * 4)?;
        let mut comp_pos_r2_sb = self.runner.alloc_host_coherent_shared(orig_n * 4)?;
        let mut comp_pos_r1_sb = self.runner.alloc_host_coherent_shared(orig_n * 4)?;
        let mut win_topk_sb = self.runner.alloc_host_coherent_shared(orig_n * win_sz * 4)?;
        let mut win_topk_tail_sb = self.runner.alloc_host_coherent_shared(orig_n * win_sz * 4)?;
        let mut win_topk_ced_sb = self.runner.alloc_host_coherent_shared(orig_n * win_sz * 4)?;
        let mut comp_topk_r2_sb = self.runner.alloc_host_coherent_shared(orig_n * idx_topk * 4)?;
        let mut comp_topk_r1_sb = self.runner.alloc_host_coherent_shared(orig_n * idx_topk * 4)?;
        let moe_x_sb = self.runner.alloc_host_cached_shared(orig_n * dim * 2)?;
        let router_idx_sb = self.runner.alloc_host_coherent_shared(max_slots * 4)?;
        let router_w_sb = self.runner.alloc_host_coherent_shared(max_slots * 4)?;

        let mut g0_blob_ptrs_sb = self.runner.alloc_vram_rebar(0, tile_slots_cap * 8)?;
        let mut g0_metas_sb = self
            .runner
            .alloc_vram_rebar(0, tile_slots_cap * std::mem::size_of::<ExpertIndexEntry>())?;
        let mut g0_grp_off_sb = self.runner.alloc_vram_rebar(0, tile_slots_cap * 4)?;
        let mut g0_grp_cnt_sb = self.runner.alloc_vram_rebar(0, tile_slots_cap * 4)?;
        let mut g0_tok_idx_sb = self.runner.alloc_vram_rebar(0, tile_slots_cap * 4)?;
        let mut g0_slot_w_sb = self.runner.alloc_vram_rebar(0, tile_slots_cap * 4)?;
        let mut g0_tok_slot_map_sb = self.runner.alloc_vram_rebar(0, tile_slots_cap * 4)?;

        let mut g1_blob_ptrs_sb = self.runner.alloc_host_cached_shared(tile_slots_cap * 8)?;
        let mut g1_metas_sb = self
            .runner
            .alloc_host_cached_shared(tile_slots_cap * std::mem::size_of::<ExpertIndexEntry>())?;
        let mut g1_grp_off_sb = self.runner.alloc_host_cached_shared(tile_slots_cap * 4)?;
        let mut g1_grp_cnt_sb = self.runner.alloc_host_cached_shared(tile_slots_cap * 4)?;
        let mut g1_tok_idx_sb = self.runner.alloc_host_cached_shared(tile_slots_cap * 4)?;
        let mut g1_slot_w_sb = self.runner.alloc_host_cached_shared(tile_slots_cap * 4)?;
        let mut g1_tok_slot_map_sb = self.runner.alloc_host_cached_shared(tile_slots_cap * 4)?;
        let g1_mid_sb = self.runner.alloc_host_cached_shared(tile_slots_cap * inter * 2)?;
        let g1_slot_out_sb = self.runner.alloc_host_cached_shared(tile_slots_cap * dim * 4)?;
        let g1_out_sb = self.runner.alloc_host_coherent_shared(orig_n * dim * 4)?;

        let h_sb = self.runner.alloc_vram(0, orig_n * self.cfg.hc_mult * dim * 2)?;
        let pre_a_sb = self.runner.alloc_vram(0, orig_n * self.cfg.hc_mult * 4)?;
        let pre_b_sb = self.runner.alloc_vram(0, orig_n * self.cfg.hc_mult * 4)?;
        let hc_mixes_sb =
            self.runner
                .alloc_vram(0, orig_n * (2 + self.cfg.hc_mult) * self.cfg.hc_mult * 4)?;
        let hc_post_sb = self.runner.alloc_vram(0, orig_n * self.cfg.hc_mult * 4)?;
        let hc_comb_sb =
            self.runner
                .alloc_vram(0, orig_n * self.cfg.hc_mult * self.cfg.hc_mult * 4)?;
        let x_sub_sb = self.runner.alloc_vram(0, 4096)?;
        let x_norm_sb = self.runner.alloc_vram(0, orig_n * dim * 2)?;
        let kv_raw_sb = self.runner.alloc_vram(0, orig_n * head_dim * 2)?;
        let kv_all_sb = self.runner.alloc_vram(0, orig_n * head_dim * 2)?;
        let win_kv_staged_sb = self.runner.alloc_vram(0, (win_sz + orig_n) * head_dim * 2)?;
        let comp_kv_in_sb = self.runner.alloc_vram(0, orig_n * head_dim * 4)?;
        let comp_sc_in_sb = self.runner.alloc_vram(0, orig_n * head_dim * 4)?;
        let latent_raw_sb = self.runner.alloc_vram(0, orig_n * head_dim * 2)?;
        let latent_buf_sb = self.runner.alloc_vram(0, orig_n * head_dim * 2)?;
        let idx_k_raw_sb = self.runner.alloc_vram(0, orig_n * idx_hdim * 2)?;
        let cand_mask_sb = self
            .runner
            .alloc_host_coherent_shared(orig_n * max_comp_stride)?;
        let router_scores_sb = self
            .runner
            .alloc_vram(0, orig_n * self.cfg.n_routed_experts * 4)?;
        let router_biased_sb = self
            .runner
            .alloc_vram(0, orig_n * self.cfg.n_routed_experts * 4)?;
        let se_gate_sb = self.runner.alloc_vram(0, tile_n_cap * inter * 2)?;
        let se_up_sb = self.runner.alloc_vram(0, tile_n_cap * inter * 2)?;
        let se_mid_sb = self.runner.alloc_vram(0, tile_n_cap * inter * 2)?;
        let se_out_sb = self.runner.alloc_vram(0, orig_n * dim * 2)?;
        let ffn_out_sb = self.runner.alloc_vram(0, orig_n * dim * 2)?;
        let g0_mid_sb = self
            .runner
            .alloc_vram(0, tile_slots_cap * inter * 2)
            .or_else(|_| self.runner.alloc_host_cached_shared(tile_slots_cap * inter * 2))?;
        let g0_slot_out_sb = self
            .runner
            .alloc_vram(0, tile_slots_cap * dim * 4)
            .or_else(|_| self.runner.alloc_host_cached_shared(tile_slots_cap * dim * 4))?;
        let g0_out_sb = self.runner.alloc_vram(0, orig_n * dim * 4)?;
        let g0_t2_tile_sb = self
            .runner
            .alloc_vram(0, tile_n_cap * dim * 4)
            .or_else(|_| self.runner.alloc_host_coherent_shared(tile_n_cap * dim * 4))?;
        let g1_t2_tile_sb = self.runner.alloc_host_coherent_shared(tile_n_cap * dim * 4)?;

        let tail_n = orig_n.saturating_sub(ced_drop_after_l20);
        let main_hidden_sb = if need_main_hidden && tail_n > 0 {
            Some(self.runner.alloc_vram(
                0,
                tail_n * self.cfg.dspark_target_layer_ids.len().max(3) * dim * 2,
            )?)
        } else {
            None
        };

        // CPU prep: embed lookup, pos_ids, compressed pos_ids, window topk tables
        {
            let emb_bytes = tok_emb_sb.slice_mut()?;
            let emb_u16 = unsafe {
                std::slice::from_raw_parts_mut(emb_bytes.as_mut_ptr() as *mut u16, orig_n * dim)
            };
            self.embed_mmap.lookup_to_f16(token_ids, emb_u16)?;
        }
        let pos_vec: Vec<i32> = (0..orig_n).map(|t| (start_pos + t) as i32).collect();
        pos_ids_sb.write_i32_slice(&pos_vec)?;
        comp_pos_r1_sb.write_i32_slice(&pos_vec)?;
        let prev_c2 = start_pos / 2;
        let cur_c2 = (start_pos + orig_n) / 2;
        let n_new_c2 = cur_c2.saturating_sub(prev_c2);
        if n_new_c2 > 0 {
            let p2: Vec<i32> = (0..n_new_c2).map(|j| ((prev_c2 + j) * 2) as i32).collect();
            comp_pos_r2_sb.write_i32_slice(&p2)?;
        }
        if start_pos > 0 {
            let wt = build_window_topk_multi(start_pos, orig_n, win_sz, 0);
            win_topk_sb.write_i32_slice(&wt)?;
            if self.ced_split > 0 && start_pos < self.ced_split + win_sz {
                let wt_ced = build_window_topk_multi(start_pos, orig_n, win_sz, self.ced_split);
                win_topk_ced_sb.write_i32_slice(&wt_ced)?;
            }
        }
        if ced_drop_after_l20 > 0 {
            // Tail causal window topk over kv_all_sb[0..tail_n] (win_k = tail_n.min(win_sz))
            let wk_tail = tail_n.min(win_sz);
            let mut wt_tail = vec![-1i32; tail_n * wk_tail];
            for t in 0..tail_n {
                let base = (t + 1).saturating_sub(win_sz);
                for j in 0..wk_tail {
                    let idx = base + j;
                    if idx <= t {
                        wt_tail[t * wk_tail + j] = idx as i32;
                    }
                }
            }
            win_topk_tail_sb.write_i32_slice(&wt_tail)?;
        }
        // Pre-fill comp_topk buffers with -1 sentinel so partial causal rows (cl_m < topk_c) stay -1!
        {
            let neg = vec![-1i32; orig_n * idx_topk];
            comp_topk_r2_sb.write_i32_slice(&neg)?;
            comp_topk_r1_sb.write_i32_slice(&neg)?;
        }

        // Optional CP2 Engram fetch & decode for all orig_n tokens BEFORE Layer 0
        let has_engram = self.engram_reader.is_some() && self.ngram_state.is_some();
        let (engram_l1_sb, engram_l14_sb) = if has_engram {
            let t_eg = Instant::now();
            let n_cols = self.cfg.engram_n_hash_cols();
            let mut l1_buf = self
                .runner
                .alloc_host_coherent_shared(orig_n * n_cols * self.cfg.engram_head_dim * 2)?;
            let mut l14_buf = self
                .runner
                .alloc_host_coherent_shared(orig_n * n_cols * self.cfg.engram_head_dim * 2)?;
            let ids_i32: Vec<i32> = token_ids.iter().map(|&x| x as i32).collect();
            let hashes = self
                .ngram_state
                .as_mut()
                .unwrap()
                .forward(&ids_i32, 1, orig_n, start_pos, None)?;
            let n_eng_l = self.cfg.engram_layer_ids.len();
            let stride_tok = n_eng_l * n_cols;
            let reader = self.engram_reader.as_ref().unwrap();
            for (li, &lid) in self.cfg.engram_layer_ids.iter().enumerate() {
                let mut row_ids = Vec::with_capacity(orig_n * n_cols);
                for t in 0..orig_n {
                    let base = t * stride_tok + li * n_cols;
                    row_ids.extend_from_slice(&hashes[base..base + n_cols]);
                }
                let dst_buf = if lid == self.cfg.engram_layer_ids[0] {
                    &mut l1_buf
                } else {
                    &mut l14_buf
                };
                let dst_bytes = dst_buf.slice_mut()?;
                let dst_u16 = unsafe {
                    std::slice::from_raw_parts_mut(
                        dst_bytes.as_mut_ptr() as *mut u16,
                        orig_n * n_cols * self.cfg.engram_head_dim,
                    )
                };
                reader.fetch_rows_f16_into(lid, &row_ids, dst_u16)?;
            }
            engram_ms += t_eg.elapsed().as_secs_f64() * 1000.0;
            (Some(l1_buf), Some(l14_buf))
        } else {
            (None, None)
        };
        wc_sfence();
        prof.engram_ms += engram_ms;
        prof.cpu_prep_ms += (t_prep.elapsed().as_secs_f64() * 1000.0 - engram_ms).max(0.0);

        self.flush_pending_t0_sdma()?;
        let _ = self.routed_cache.reap_prefetch(None, false)?;
        self.routed_cache.advance_step();

        // 1. hc_init on all orig_n tokens
        let mut h_va = h_sb.va;
        let mut cur_pre_va = pre_a_sb.va;
        let mut nxt_pre_va = pre_b_sb.va;
        let mut pos_ids_va = pos_ids_sb.va;
        let mut cand_mask_base_va = cand_mask_sb.va;
        let mut cur_off = 0usize;
        let mut cur_n = orig_n;
        let mut cur_start_pos = start_pos;

        self.runner
            .hc_init(h_va, cur_pre_va, tok_emb_sb.va, orig_n, dim)?;

        let mut shared_compress_kv_va = 0u64;
        let mut shared_index_k_va = 0u64;
        // (comp_topk_va, topk_c, win_n_offset_used_by_indexer)
        let mut shared_comp_topk: Option<(u64, usize, usize)> = None;
        let use_ced_mask_multi =
            start_pos > 0 && self.ced_split > 0 && start_pos < self.ced_split + win_sz;

        // 2. Layer-Outer Loop 0..max_layer_exclusive
        let trace_sb = std::env::var_os("DSV41_TRACE_SB").is_some();
        let n_run_layers = max_layer_exclusive.min(self.backbone_layers.len());
        for l in 0..n_run_layers {
            if trace_sb {
                eprintln!(
                    "[sb-trace] start_pos={} cur_n={} l={} (entering)",
                    cur_start_pos, cur_n, l
                );
            }
            // Apply CED tail drop right at the L20 -> L21 boundary!
            if l == cand_src + 1 && ced_drop_after_l20 > 0 {
                cur_off = ced_drop_after_l20;
                cur_n = orig_n - ced_drop_after_l20;
                cur_start_pos = start_pos + ced_drop_after_l20;
                h_va = h_sb.va + (cur_off as u64) * (self.cfg.hc_mult as u64) * (dim as u64) * 2;
                cur_pre_va = pre_a_sb.va + (cur_off as u64) * (self.cfg.hc_mult as u64) * 4;
                nxt_pre_va = pre_b_sb.va + (cur_off as u64) * (self.cfg.hc_mult as u64) * 4;
                pos_ids_va = pos_ids_sb.va + (cur_off as u64) * 4;
                cand_mask_base_va = cand_mask_sb.va + (cur_off as u64) * (max_comp_stride as u64);
                if let Some((va, tc, woff)) = shared_comp_topk {
                    shared_comp_topk =
                        Some((va + (cur_off as u64) * (tc as u64) * 4, tc, woff));
                }
            }

            let ratio = self.cfg.compress_ratio(l);
            let is_kv_src = self.cfg.kv_source_layers.contains(&l);
            let is_idx_src = self.cfg.index_source_layers.contains(&l);
            let (cos_va, sin_va) = if ratio > 0 {
                (self.rope_comp_cos.va, self.rope_comp_sin.va)
            } else {
                (self.rope_base_cos.va, self.rope_base_sin.va)
            };

            // 2a. Engram gated residual injection (L1, L14 — micro-chunked <= 16 reusing scratch.engram_kv)
            if has_engram {
                if let Some(ref eg) = self.backbone_layers[l].engram {
                    let eg_wkv = eg.wkv;
                    let eg_qw = eg.q_weight_va;
                    let eg_kw = eg.k_weight_va;
                    let emb_base = if l == self.cfg.engram_layer_ids[0] {
                        engram_l1_sb.as_ref().unwrap().va
                    } else {
                        engram_l14_sb.as_ref().unwrap().va
                    };
                    let eg_in_dim = self.cfg.engram_n_hash_cols() * self.cfg.engram_head_dim;
                    let mut q0 = 0usize;
                    while q0 < cur_n {
                        let qc = (cur_n - q0).min(MAX_BATCH_T);
                        let emb_va = emb_base + ((cur_off + q0) as u64) * (eg_in_dim as u64) * 2;
                        let h_q = h_va + (q0 as u64) * (self.cfg.hc_mult as u64) * (dim as u64) * 2;
                        Self::dispatch_linear(
                            &mut self.runner,
                            self.scratch.x_rot.va,
                            eg_wkv,
                            self.scratch.engram_kv.va,
                            emb_va,
                            qc,
                            true,
                        )?;
                        self.runner.engram_gate_add(
                            h_q,
                            h_q,
                            self.scratch.engram_kv.va,
                            eg_qw,
                            eg_kw,
                            pos_ids_va + (q0 as u64) * 4,
                            qc,
                            dim,
                            false,
                            eps,
                        )?;
                        q0 += qc;
                    }
                }
            }

            // 2b. DSpark target tap (L37, L38, L39)
            if let Some(ref mh_sb) = main_hidden_sb {
                if let Some(tap_idx) = self.cfg.dspark_target_layer_ids.iter().position(|&id| id == l)
                {
                    let stride = self.cfg.dspark_target_layer_ids.len() * dim;
                    self.runner.hc_mean_tap(
                        mh_sb.va,
                        h_va,
                        cur_n,
                        dim,
                        stride,
                        tap_idx * dim,
                    )?;
                }
            }

            // 2c. Attention mHC Pre + Norm across ALL cur_n tokens!
            let lw = &self.backbone_layers[l];
            let hc_attn_fn_va = lw.hc_attn_fn_va;
            let hc_attn_scale_va = lw.hc_attn_scale_va;
            let hc_attn_base_va = lw.hc_attn_base_va;
            let attn_norm_va = lw.attn_norm_va;
            let wq_a = lw.wq_a;
            let q_norm_va = lw.q_norm_va;
            let wq_b = lw.wq_b;
            let wkv = lw.wkv;
            let kv_norm_va = lw.kv_norm_va;
            let attn_sink_va = lw.attn_sink_va;
            let wo_b = lw.wo_b;
            let hc_ffn_fn_va = lw.hc_ffn_fn_va;
            let hc_ffn_scale_va = lw.hc_ffn_scale_va;
            let hc_ffn_base_va = lw.hc_ffn_base_va;
            let ffn_norm_va = lw.ffn_norm_va;
            let gate_w_va = lw.gate_w_va;
            let gate_bias_va = lw.gate_bias_va;
            let se = SharedExpertWeights {
                w1: lw.shared_experts.w1,
                w3: lw.shared_experts.w3,
                w2: lw.shared_experts.w2,
            };

            let t_mhc0 = Instant::now();
            Self::run_mhc_pre_and_norm(
                &mut self.runner,
                h_va,
                cur_pre_va,
                nxt_pre_va,
                hc_mixes_sb.va,
                hc_post_sb.va,
                hc_comb_sb.va,
                x_sub_sb.va,
                x_norm_sb.va,
                hc_attn_fn_va,
                hc_attn_scale_va,
                hc_attn_base_va,
                attn_norm_va,
                cur_n,
                dim,
                self.cfg.hc_mult,
                eps,
            )?;
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.mhc_ms += t_mhc0.elapsed().as_secs_f64() * 1000.0;
            }

            // 2d. Window KV (+ optional compressor wkv/wgate) across ALL cur_n tokens!
            let t_qkv0 = Instant::now();
            let mut kv_items: Vec<(LinearWeight, u64, u64, bool)> = Vec::with_capacity(3);
            kv_items.push((wkv, kv_raw_sb.va, x_norm_sb.va, true));
            if ratio > 0 && is_kv_src {
                let comp_w = self.backbone_layers[l]
                    .compressor
                    .as_ref()
                    .ok_or_else(|| format!("missing compressor weights on L{}", l))?;
                if ratio > 1 {
                    kv_items.push((comp_w.wkv, comp_kv_in_sb.va, x_norm_sb.va, false));
                    kv_items.push((comp_w.wgate.unwrap(), comp_sc_in_sb.va, x_norm_sb.va, false));
                } else {
                    kv_items.push((comp_w.wkv, latent_raw_sb.va, x_norm_sb.va, true));
                }
            }
            Self::dispatch_linear_group(&mut self.runner, self.scratch.x_rot.va, &kv_items, cur_n)?;

            let win_cache_va = self.backbone_caches[l].win_kv.va;
            let is_ced_fresh_tail =
                ced_drop_after_l20 > 0 && l > cand_src && cur_start_pos == self.ced_split;
            let kv_cur_dst_va = if start_pos == 0 || is_ced_fresh_tail {
                kv_all_sb.va
            } else {
                // Stage old ring [0..128] + new [128..128+cur_n] in win_kv_staged_sb
                self.runner
                    .transpose_tgd(win_kv_staged_sb.va, win_cache_va, 1, 1, win_sz * head_dim)?;
                win_kv_staged_sb.va + (win_sz as u64) * (head_dim as u64) * 2
            };
            self.runner
                .rms_norm(kv_cur_dst_va, kv_raw_sb.va, kv_norm_va, cur_n, head_dim, eps, false)?;
            self.runner.rope_tail(
                kv_cur_dst_va,
                cos_va,
                sin_va,
                pos_ids_va,
                cur_n,
                1,
                head_dim,
                rope_dim,
                false,
            )?;

            let (kv_win_va, win_n, win_k, win_idxs_va) = if start_pos == 0 && !is_ced_fresh_tail {
                let wk = cur_n.min(win_sz);
                self.runner.kv_ring_scatter(
                    win_cache_va,
                    win_topk_sb.va,
                    kv_cur_dst_va,
                    cur_n,
                    0,
                    win_sz,
                    head_dim,
                    wk,
                    true,
                )?;
                (kv_cur_dst_va, cur_n, wk, win_topk_sb.va)
            } else if is_ced_fresh_tail {
                let wk = cur_n.min(win_sz);
                self.runner.kv_ring_scatter(
                    win_cache_va,
                    win_topk_sb.va,
                    kv_cur_dst_va,
                    cur_n,
                    cur_start_pos,
                    win_sz,
                    head_dim,
                    0,
                    false,
                )?;
                (kv_cur_dst_va, cur_n, wk, win_topk_tail_sb.va)
            } else {
                // Multi-token start_pos > 0: scatter new KV into canonical ring; attend over staged [128 + cur_n]
                self.runner.kv_ring_scatter(
                    win_cache_va,
                    win_topk_sb.va,
                    kv_cur_dst_va,
                    cur_n,
                    cur_start_pos,
                    win_sz,
                    head_dim,
                    0,
                    false,
                )?;
                let idxs_va = if use_ced_mask_multi && l > cand_src {
                    win_topk_ced_sb.va
                } else {
                    win_topk_sb.va
                };
                (win_kv_staged_sb.va, win_sz + cur_n, win_sz, idxs_va)
            };
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.qkv_ms += t_qkv0.elapsed().as_secs_f64() * 1000.0;
            }

            // 2e. Compressor & Indexer K on KV-source layers (ALL cur_n tokens at once!)
            let t_comp0 = Instant::now();
            let compress_len = if ratio > 0 {
                (cur_start_pos + cur_n) / ratio
            } else {
                0
            };
            let prev_compress_len = if ratio > 0 { cur_start_pos / ratio } else { 0 };
            let n_new_groups = compress_len.saturating_sub(prev_compress_len);

            if ratio > 0 && is_kv_src {
                let comp_pos_va = if ratio == 2 {
                    comp_pos_r2_sb.va
                } else {
                    comp_pos_r1_sb.va
                };
                let comp_w = self.backbone_layers[l]
                    .compressor
                    .as_ref()
                    .ok_or_else(|| format!("missing compressor weights on L{}", l))?;
                let c_norm_va = comp_w.norm_va;
                if ratio > 1 {
                    let kv_st_va = self.backbone_caches[l].comp_kv_state.as_ref().unwrap().va;
                    let sc_st_va = self.backbone_caches[l].comp_score_state.as_ref().unwrap().va;
                    if cur_start_pos == 0 || (cur_start_pos & 1) == 0 {
                        self.runner.compressor_r2_pool(
                            latent_buf_sb.va,
                            kv_st_va,
                            sc_st_va,
                            comp_kv_in_sb.va,
                            comp_sc_in_sb.va,
                            c_norm_va,
                            cur_n,
                            0,
                            head_dim,
                            eps,
                        )?;
                    } else {
                        self.runner.compressor_r2_pool(
                            latent_buf_sb.va,
                            kv_st_va,
                            sc_st_va,
                            comp_kv_in_sb.va,
                            comp_sc_in_sb.va,
                            c_norm_va,
                            1,
                            cur_start_pos,
                            head_dim,
                            eps,
                        )?;
                        if cur_n > 1 {
                            self.runner.compressor_r2_pool(
                                latent_buf_sb.va + (head_dim as u64) * 2,
                                kv_st_va,
                                sc_st_va,
                                comp_kv_in_sb.va + (head_dim as u64) * 4,
                                comp_sc_in_sb.va + (head_dim as u64) * 4,
                                c_norm_va,
                                cur_n - 1,
                                0,
                                head_dim,
                                eps,
                            )?;
                        }
                    }
                } else {
                    self.runner.rms_norm(
                        latent_buf_sb.va,
                        latent_raw_sb.va,
                        c_norm_va,
                        cur_n,
                        head_dim,
                        eps,
                        false,
                    )?;
                }
                shared_compress_kv_va = self.backbone_caches[l].comp_kv.as_ref().unwrap().va;

                // Indexer K (pre-RoPE latent)
                if is_idx_src {
                    let idx_w = self.backbone_layers[l]
                        .indexer
                        .as_ref()
                        .ok_or_else(|| format!("missing indexer weights on L{}", l))?;
                    let k_cache_va = self.backbone_caches[l].index_k.as_ref().unwrap().va;
                    if n_new_groups > 0 {
                        let dst_k_va =
                            k_cache_va + (prev_compress_len as u64) * (idx_hdim as u64) * 2;
                        Self::dispatch_linear(
                            &mut self.runner,
                            self.scratch.x_rot.va,
                            idx_w.wk.unwrap(),
                            idx_k_raw_sb.va,
                            latent_buf_sb.va,
                            n_new_groups,
                            true,
                        )?;
                        self.runner.rms_norm(
                            dst_k_va,
                            idx_k_raw_sb.va,
                            idx_w.k_norm_va.unwrap(),
                            n_new_groups,
                            idx_hdim,
                            eps,
                            false,
                        )?;
                        self.runner.rope_tail(
                            dst_k_va,
                            cos_va,
                            sin_va,
                            comp_pos_va,
                            n_new_groups,
                            1,
                            idx_hdim,
                            rope_dim,
                            false,
                        )?;
                    }
                    shared_index_k_va = k_cache_va;
                }

                // Write rotated compressed latent into comp_kv[l]
                if n_new_groups > 0 {
                    let dst_c_va = shared_compress_kv_va
                        + (prev_compress_len as u64) * (head_dim as u64) * 2;
                    self.runner.transpose_tgd(
                        dst_c_va,
                        latent_buf_sb.va,
                        1,
                        1,
                        n_new_groups * head_dim,
                    )?;
                    self.runner.rope_tail(
                        dst_c_va,
                        cos_va,
                        sin_va,
                        comp_pos_va,
                        n_new_groups,
                        1,
                        head_dim,
                        rope_dim,
                        false,
                    )?;
                }
            }
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.csa2_idx_attn_ms += t_comp0.elapsed().as_secs_f64() * 1000.0;
            }

            // Update shared_comp_topk target buffer for index-source layers
            let comp_topk_sb_va = if ratio == 2 {
                comp_topk_r2_sb.va
            } else {
                comp_topk_r1_sb.va
            };
            let topk_c = idx_topk.min(compress_len);
            if ratio > 0 && is_idx_src {
                if compress_len > 0 {
                    shared_comp_topk = Some((comp_topk_sb_va, topk_c, win_n));
                } else {
                    shared_comp_topk = None;
                }
            }

            // 2f. Q + Indexer Score/TopK + CSA2 Sparse Attn + Wo_a/Wo_b + Attn mHC Post in 16-tok micro-chunks
            let mut q0 = 0usize;
            while q0 < cur_n {
                let qc = (cur_n - q0).min(MAX_BATCH_T);
                let x_norm_q = x_norm_sb.va + (q0 as u64) * (dim as u64) * 2;
                let pos_q = pos_ids_va + (q0 as u64) * 4;
                let h_q = h_va + (q0 as u64) * (self.cfg.hc_mult as u64) * (dim as u64) * 2;
                let hc_post_q = hc_post_sb.va + (q0 as u64) * (self.cfg.hc_mult as u64) * 4;
                let hc_comb_q =
                    hc_comb_sb.va + (q0 as u64) * ((self.cfg.hc_mult * self.cfg.hc_mult) as u64) * 4;

                let t_q0 = Instant::now();
                Self::dispatch_linear(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    wq_a,
                    self.scratch.qr_raw.va,
                    x_norm_q,
                    qc,
                    true,
                )?;
                self.runner.rms_norm(
                    self.scratch.qr.va,
                    self.scratch.qr_raw.va,
                    q_norm_va,
                    qc,
                    self.cfg.q_lora_rank,
                    eps,
                    false,
                )?;
                Self::dispatch_linear(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    wq_b,
                    self.scratch.q_buf.va,
                    self.scratch.qr.va,
                    qc,
                    true,
                )?;
                self.runner.rope_tail(
                    self.scratch.q_buf.va,
                    cos_va,
                    sin_va,
                    pos_q,
                    qc,
                    n_heads,
                    head_dim,
                    rope_dim,
                    false,
                )?;
                if do_prof {
                    self.runner.flush_and_wait(0)?;
                    prof.qkv_ms += t_q0.elapsed().as_secs_f64() * 1000.0;
                }

                let t_a0 = Instant::now();
                if ratio > 0 && is_idx_src && compress_len > 0 {
                    let idx_w = self.backbone_layers[l]
                        .indexer
                        .as_ref()
                        .ok_or_else(|| format!("missing indexer weights on L{}", l))?;
                    let iwq_b = idx_w.wq_b;
                    let iwproj_va = idx_w.weights_proj_va;
                    Self::dispatch_linear(
                        &mut self.runner,
                        self.scratch.x_rot.va,
                        iwq_b,
                        self.scratch.idx_q.va,
                        self.scratch.qr.va,
                        qc,
                        true,
                    )?;
                    self.runner.rope_tail(
                        self.scratch.idx_q.va,
                        cos_va,
                        sin_va,
                        pos_q,
                        qc,
                        idx_heads,
                        idx_hdim,
                        rope_dim,
                        false,
                    )?;
                    let w_scale = (idx_hdim as f32).powf(-0.5) * (idx_heads as f32).powf(-0.5);
                    self.runner.indexer_weights_scale(
                        self.scratch.idx_w.va,
                        x_norm_q,
                        iwproj_va,
                        qc,
                        idx_heads,
                        dim,
                        w_scale,
                    )?;
                    self.runner.csa2_indexer_score(
                        self.scratch.idx_scores.va,
                        self.scratch.idx_q.va,
                        shared_index_k_va,
                        self.scratch.idx_w.va,
                        qc,
                        compress_len,
                    )?;
                    let mode = if l == cand_src {
                        1
                    } else if l > cand_src {
                        2
                    } else {
                        0
                    };
                    if mode == 0 || compress_len == max_comp_stride {
                        self.runner.indexer_mask_candidate_topk(
                            comp_topk_sb_va + (q0 as u64) * (topk_c as u64) * 4,
                            self.scratch.idx_scores.va,
                            cand_mask_base_va + (q0 as u64) * (max_comp_stride as u64),
                            qc,
                            compress_len,
                            (cur_start_pos + q0) as i32,
                            ratio,
                            idx_topk,
                            win_n,
                            mode,
                            self.cfg.candidate_topk_blocks,
                            self.cfg.candidate_block_size,
                        )?;
                    } else {
                        for m in 0..qc {
                            let cl_m = (cur_start_pos + q0 + m + 1) / ratio;
                            if cl_m > 0 {
                                self.runner.indexer_mask_candidate_topk(
                                    comp_topk_sb_va + ((q0 + m) as u64) * (topk_c as u64) * 4,
                                    self.scratch.idx_scores.va
                                        + (m as u64) * (compress_len as u64) * 4,
                                    cand_mask_base_va
                                        + ((q0 + m) as u64) * (max_comp_stride as u64),
                                    1,
                                    cl_m,
                                    -1,
                                    ratio,
                                    idx_topk,
                                    win_n,
                                    mode,
                                    self.cfg.candidate_topk_blocks,
                                    self.cfg.candidate_block_size,
                                )?;
                            }
                        }
                    }
                }

                // CSA2 Sparse Attention for this micro-chunk
                let win_idxs_q = win_idxs_va + (q0 as u64) * (win_k as u64) * 4;
                if ratio > 0 && compress_len > 0 {
                    if let Some((ct_va, tc, comp_win_off)) = shared_comp_topk {
                        self.runner.concat_2d_i32(
                            self.scratch.full_topk_idxs.va,
                            win_idxs_q,
                            ct_va + (q0 as u64) * (tc as u64) * 4,
                            qc,
                            win_k,
                            tc,
                        )?;
                        self.runner.csa2_sparse_attn(
                            self.scratch.attn_o.va,
                            self.scratch.q_buf.va,
                            kv_win_va,
                            shared_compress_kv_va,
                            attn_sink_va,
                            self.scratch.full_topk_idxs.va,
                            self.scratch.part_o.va,
                            self.scratch.part_ml.va,
                            qc,
                            comp_win_off,
                            compress_len,
                            win_k + tc,
                            1,
                        )?;
                    } else {
                        self.runner.csa2_sparse_attn(
                            self.scratch.attn_o.va,
                            self.scratch.q_buf.va,
                            kv_win_va,
                            kv_win_va,
                            attn_sink_va,
                            win_idxs_q,
                            self.scratch.part_o.va,
                            self.scratch.part_ml.va,
                            qc,
                            win_n,
                            0,
                            win_k,
                            1,
                        )?;
                    }
                } else {
                    self.runner.csa2_sparse_attn(
                        self.scratch.attn_o.va,
                        self.scratch.q_buf.va,
                        kv_win_va,
                        kv_win_va,
                        attn_sink_va,
                        win_idxs_q,
                        self.scratch.part_o.va,
                        self.scratch.part_ml.va,
                        qc,
                        win_n,
                        0,
                        win_k,
                        1,
                    )?;
                }

                self.runner.rope_tail(
                    self.scratch.attn_o.va,
                    cos_va,
                    sin_va,
                    pos_q,
                    qc,
                    n_heads,
                    head_dim,
                    rope_dim,
                    true,
                )?;
                if do_prof {
                    self.runner.flush_and_wait(0)?;
                    prof.csa2_idx_attn_ms += t_a0.elapsed().as_secs_f64() * 1000.0;
                }

                // Concurrent 8-slice wo_a.slice.0..7 -> wo_b -> hc_post
                let t_wo0 = Instant::now();
                let wo_grouped = self.backbone_layers[l].wo_a_grouped;
                if let Some(tbl) = wo_grouped.filter(|_| qc <= 16 && self.runner.has_kernel(0, "dsv41_wo_a_grouped_k10_f16")) {
                    self.runner.wo_a_grouped_k10(
                        self.scratch.wo_a_out.va,
                        self.scratch.attn_o.va,
                        tbl.trellis_ptrs_va,
                        tbl.suh_ptrs_va,
                        tbl.svh_ptrs_va,
                        qc,
                    )?;
                } else if qc == 1 {
                    let mut wo_items: Vec<(LinearWeight, u64, u64, bool)> =
                        Vec::with_capacity(self.cfg.o_groups);
                    for g in 0..self.cfg.o_groups {
                        let w_sl = self.backbone_layers[l].wo_a_slices[g];
                        let in_va =
                            self.scratch.attn_o.va + (g as u64) * (group_in_dim as u64) * 2;
                        let out_va = self.scratch.wo_a_out.va
                            + (g as u64) * (self.cfg.o_lora_rank as u64) * 2;
                        wo_items.push((w_sl, out_va, in_va, true));
                    }
                    Self::dispatch_linear_group(
                        &mut self.runner,
                        self.scratch.x_rot.va,
                        &wo_items,
                        1,
                    )?;
                } else {
                    self.runner.transpose_tgd(
                        self.scratch.attn_o_t.va,
                        self.scratch.attn_o.va,
                        qc,
                        self.cfg.o_groups,
                        group_in_dim,
                    )?;
                    let mut wo_items: Vec<(LinearWeight, u64, u64, bool)> =
                        Vec::with_capacity(self.cfg.o_groups);
                    for g in 0..self.cfg.o_groups {
                        let w_sl = self.backbone_layers[l].wo_a_slices[g];
                        let in_va = self.scratch.attn_o_t.va
                            + (g as u64) * (qc as u64) * (group_in_dim as u64) * 2;
                        let out_va = self.scratch.wo_a_out_t.va
                            + (g as u64) * (qc as u64) * (self.cfg.o_lora_rank as u64) * 2;
                        wo_items.push((w_sl, out_va, in_va, true));
                    }
                    Self::dispatch_linear_group(
                        &mut self.runner,
                        self.scratch.x_rot.va,
                        &wo_items,
                        qc,
                    )?;
                    self.runner.transpose_tgd(
                        self.scratch.wo_a_out.va,
                        self.scratch.wo_a_out_t.va,
                        self.cfg.o_groups,
                        qc,
                        self.cfg.o_lora_rank,
                    )?;
                }
                Self::dispatch_linear(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    wo_b,
                    self.scratch.attn_proj.va,
                    self.scratch.wo_a_out.va,
                    qc,
                    true,
                )?;
                if do_prof {
                    self.runner.flush_and_wait(0)?;
                    prof.wo_ms += t_wo0.elapsed().as_secs_f64() * 1000.0;
                }

                let t_mhc1 = Instant::now();
                self.runner.hc_post(
                    h_q,
                    self.scratch.attn_proj.va,
                    h_q,
                    hc_post_q,
                    hc_comb_q,
                    qc,
                    dim,
                )?;
                if do_prof {
                    self.runner.flush_and_wait(0)?;
                    prof.mhc_ms += t_mhc1.elapsed().as_secs_f64() * 1000.0;
                }

                q0 += qc;
            }

            // 2g. FFN mHC Pre + Norm -> moe_x_sb + Router across ALL cur_n tokens!
            let t_mhc2 = Instant::now();
            Self::run_mhc_pre_and_norm(
                &mut self.runner,
                h_va,
                nxt_pre_va,
                cur_pre_va,
                hc_mixes_sb.va,
                hc_post_sb.va,
                hc_comb_sb.va,
                x_sub_sb.va,
                x_norm_sb.va,
                hc_ffn_fn_va,
                hc_ffn_scale_va,
                hc_ffn_base_va,
                ffn_norm_va,
                cur_n,
                dim,
                self.cfg.hc_mult,
                eps,
            )?;
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.mhc_ms += t_mhc2.elapsed().as_secs_f64() * 1000.0;
            }

            let t_rtr0 = Instant::now();
            let mut z_off = 0usize;
            while z_off < cur_n {
                let zc = (cur_n - z_off).min(ZEROS_VRAM_T);
                self.runner.vec_add(
                    0,
                    VecAddKind::F16,
                    moe_x_sb.va + (z_off as u64) * (dim as u64) * 2,
                    x_norm_sb.va + (z_off as u64) * (dim as u64) * 2,
                    self.scratch.zeros_vram.va,
                    zc * dim,
                )?;
                z_off += zc;
            }
            self.runner.moe_gate_sqrtsoftplus(
                router_idx_sb.va,
                router_w_sb.va,
                router_scores_sb.va,
                router_biased_sb.va,
                x_norm_sb.va,
                gate_w_va,
                gate_bias_va,
                cur_n,
                self.cfg.n_routed_experts,
                dim,
                top_k,
                1.0 / self.cfg.gate_temp,
                self.cfg.route_scale,
            )?;
            // 1 SINGLE flush_and_wait per layer!
            if trace_sb {
                eprintln!("[sb-trace] l={} flushing dense+attn+router", l);
            }
            self.runner.flush_and_wait(0)?;
            if trace_sb {
                eprintln!("[sb-trace] l={} dense+attn+router OK", l);
            }
            if do_prof {
                prof.router_ms += t_rtr0.elapsed().as_secs_f64() * 1000.0;
            }

            // 2h. Grouped Multi-Token WMMA MoE + Shared Experts across ALL cur_n tokens!
            let t_moe0 = Instant::now();
            let cur_slots = cur_n * top_k;
            let top_idx = router_idx_sb.read_i32_vec(cur_slots)?;
            let mut top_w = Self::read_f32s(&router_w_sb, cur_slots)?;
            let mut exp_ids_usize: Vec<usize> = top_idx.iter().map(|&e| e as usize).collect();

            let num_phys_layers = self.routed_cache.index.num_layers().max(1);
            let phys_layer = if self.mirror_layer0 {
                0
            } else {
                l % num_phys_layers
            };
            if let Ok(trace_path) = std::env::var("DSV41_DUMP_ROUTING") {
                if !trace_path.is_empty() {
                    if let Ok(mut f) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&trace_path)
                    {
                        use std::io::Write as _;
                        let step_id = self.routed_cache.current_step();
                        let _ = write!(f, "P,{},{},{}", step_id, phys_layer, cur_n);
                        for &eid in &exp_ids_usize {
                            let _ = write!(f, ",{}", eid);
                        }
                        let _ = writeln!(f);
                    }
                }
            }
            // Optional opt-in prefill batch-shared set cover gating (`DSV41_PREFILL_MIN_COV > 0`):
            // skips cold 1-token-only tail misses during small-turn prefill while keeping all
            // resident + high-sharing + sharply-peaked experts!
            let pp_min_cov: f32 = std::env::var("DSV41_PREFILL_MIN_COV")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0);
            if pp_min_cov > 0.0 {
                let pp_min_layer: usize = std::env::var("DSV41_PREFILL_MIN_LAYER")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(2);
                if phys_layer >= pp_min_layer {
                    let pp_peak_w: f32 = std::env::var("DSV41_PREFILL_PEAK_W")
                        .ok()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.35);
                    let rc = &self.routed_cache;
                    apply_batch_cache_gate(
                        &mut exp_ids_usize,
                        &mut top_w,
                        cur_n,
                        top_k,
                        self.cfg.n_routed_experts,
                        |eid| rc.is_resident(phys_layer, eid),
                        |eid| rc.expert_blob_bytes(phys_layer, eid),
                        0,
                        0.0,
                        pp_peak_w,
                        pp_min_cov,
                        true,
                    );
                }
            }
            let mut plan = self.routed_cache.plan_layer(phys_layer, &exp_ids_usize)?;
            t0_hits += plan.n_t0_hits as u64;
            t1_hits += plan.n_t1_hits as u64;
            t15_hits += plan.n_t15_hits as u64;
            t2_misses += plan.n_t2_misses as u64;

            let tier0_base_va = self.routed_tier0_buf.as_ref().map(|b| b.va).unwrap_or(0);
            let host_base_va = self.routed_host_buf.va;

            // Launch tiled shared experts on AMD:0 FIRST (overlapped with NVMe `wait_layer`!)
            let t_sh = Instant::now();
            let mut sh_off = 0usize;
            while sh_off < cur_n {
                let sh_n = (cur_n - sh_off).min(MOE_TILE_T);
                let x_sh_va = x_norm_sb.va + (sh_off as u64) * (dim as u64) * 2;
                let out_sh_va = se_out_sb.va + (sh_off as u64) * (dim as u64) * 2;
                Self::dispatch_linear_group(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    &[
                        (se.w1, se_gate_sb.va, x_sh_va, true),
                        (se.w3, se_up_sb.va, x_sh_va, true),
                    ],
                    sh_n,
                )?;
                self.runner.swiglu_clamp(
                    se_mid_sb.va,
                    se_gate_sb.va,
                    se_up_sb.va,
                    sh_n * inter,
                    self.cfg.swiglu_limit,
                )?;
                Self::dispatch_linear(
                    &mut self.runner,
                    self.scratch.x_rot.va,
                    se.w2,
                    out_sh_va,
                    se_mid_sb.va,
                    sh_n,
                    true,
                )?;
                sh_off += sh_n;
            }
            let tok_sh = if do_prof || trace_sb {
                self.runner.flush_and_wait(0)?;
                prof.shared_ms += t_sh.elapsed().as_secs_f64() * 1000.0;
                None
            } else {
                self.runner.submit_async(0)?
            };

            // True 2-pass dual-GPU overlapped prefill MoE:
            //   Pass 1 (IN PARALLEL with NVMe `wait_layer`!): AMD:0 runs `shared_experts` + `T0` VRAM
            //          AND AMD:1 runs `T1` RAM for every 256-tok tile!
            //   wait_layer: drains only the remaining tail of NVMe misses.
            //   Pass 2 (BOTH GPUs in parallel!): AMD:0 runs ~40% of `T2` AND AMD:1 runs ~60% of `T2`,
            //          then merges `[T0, T1, T2_g0, T2_g1, shared]` -> `ffn_out_sb`!
            let host_dev = self.runner.host_moe_dev();
            let split_pp_overlap =
                plan.n_t2_misses > 0 && host_dev == 1 && !do_prof && !trace_sb;
            let layer_io_res: Result<(), String> = (|| {
                if split_pp_overlap {
                    let mut tile_sides: Vec<(
                        usize,
                        usize,
                        GroupedMoeSide,
                        GroupedMoeSide,
                        GroupedMoeSide,
                        GroupedMoeSide,
                    )> = Vec::with_capacity((cur_n + MOE_TILE_T - 1) / MOE_TILE_T);
                    let mut tile_off = 0usize;
                    while tile_off < cur_n {
                        let tile_n = (cur_n - tile_off).min(MOE_TILE_T);
                        let sl0 = tile_off * top_k;
                        let sl1 = (tile_off + tile_n) * top_k;
                        let (s0, s1_t1, s0_t2, s1_t2) = build_grouped_moe_sides_split_t2(
                            &plan.resolved[sl0..sl1],
                            &top_w[sl0..sl1],
                            tile_n,
                            top_k,
                            tier0_base_va,
                            host_base_va,
                            true,
                        );
                        tile_sides.push((tile_off, tile_n, s0, s1_t1, s0_t2, s1_t2));
                        tile_off += tile_n;
                    }

                    let dispatch_sb_side = |runner: &mut Dsv41Runner,
                                            dev: usize,
                                            out_va: u64,
                                            mid_va: u64,
                                            slot_out_va: u64,
                                            x_va: u64,
                                            bp_va: u64,
                                            mt_va: u64,
                                            go_va: u64,
                                            gc_va: u64,
                                            ti_va: u64,
                                            sw_va: u64,
                                            tm_va: u64,
                                            side: &GroupedMoeSide,
                                            tile_n: usize,
                                            is_host_weights: bool|
                     -> Result<(), String> {
                        if side.max_grp_cnt <= 1 {
                            runner.packed_moe_compact_c1_run(
                                dev,
                                out_va,
                                mid_va,
                                slot_out_va,
                                x_va,
                                bp_va,
                                mt_va,
                                ti_va,
                                sw_va,
                                tm_va,
                                side.slot_tok_idx.len(),
                                tile_n,
                                top_k,
                                dim,
                                inter,
                                is_host_weights,
                            )
                        } else {
                            runner.packed_moe_grp_run(
                                dev,
                                out_va,
                                mid_va,
                                slot_out_va,
                                x_va,
                                bp_va,
                                mt_va,
                                go_va,
                                gc_va,
                                ti_va,
                                sw_va,
                                tm_va,
                                side.blob_ptrs.len(),
                                tile_n,
                                top_k,
                                dim,
                                inter,
                                is_host_weights,
                            )
                        }
                    };

                    // PASS 1: Run ALL resident T0 (AMD:0, right behind shared_experts) + T1 (AMD:1)
                    // IN PARALLEL with NVMe `wait_layer`!
                    let mut tok_sh = tok_sh;
                    for &(tile_off, tile_n, ref s0, ref s1_t1, _, _) in &tile_sides {
                        let n0 = s0.blob_ptrs.len();
                        let n1 = s1_t1.blob_ptrs.len();
                        if n0 == 0 && n1 == 0 {
                            continue;
                        }
                        if n0 > 0 {
                            Self::write_u64s(&mut g0_blob_ptrs_sb, &s0.blob_ptrs)?;
                            Self::write_metas(&mut g0_metas_sb, &s0.metas)?;
                            g0_grp_off_sb.write_i32_slice(&s0.grp_tok_off)?;
                            g0_grp_cnt_sb.write_i32_slice(&s0.grp_tok_cnt)?;
                            g0_tok_idx_sb.write_i32_slice(&s0.slot_tok_idx)?;
                            Self::write_f32s(&mut g0_slot_w_sb, &s0.slot_w)?;
                            g0_tok_slot_map_sb.write_i32_slice(&s0.tok_slot_map)?;
                        }
                        if n1 > 0 {
                            Self::write_u64s(&mut g1_blob_ptrs_sb, &s1_t1.blob_ptrs)?;
                            Self::write_metas(&mut g1_metas_sb, &s1_t1.metas)?;
                            g1_grp_off_sb.write_i32_slice(&s1_t1.grp_tok_off)?;
                            g1_grp_cnt_sb.write_i32_slice(&s1_t1.grp_tok_cnt)?;
                            g1_tok_idx_sb.write_i32_slice(&s1_t1.slot_tok_idx)?;
                            Self::write_f32s(&mut g1_slot_w_sb, &s1_t1.slot_w)?;
                            g1_tok_slot_map_sb.write_i32_slice(&s1_t1.tok_slot_map)?;
                        }
                        wc_sfence();
                        let x_g0_va = x_norm_sb.va + (tile_off as u64) * (dim as u64) * 2;
                        let x_g1_va = moe_x_sb.va + (tile_off as u64) * (dim as u64) * 2;
                        let out_g0_va = g0_out_sb.va + (tile_off as u64) * (dim as u64) * 4;
                        let out_g1_va = g1_out_sb.va + (tile_off as u64) * (dim as u64) * 4;
                        let tok_g0 = if n0 > 0 {
                            dispatch_sb_side(
                                &mut self.runner,
                                0,
                                out_g0_va,
                                g0_mid_sb.va,
                                g0_slot_out_sb.va,
                                x_g0_va,
                                g0_blob_ptrs_sb.va,
                                g0_metas_sb.va,
                                g0_grp_off_sb.va,
                                g0_grp_cnt_sb.va,
                                g0_tok_idx_sb.va,
                                g0_slot_w_sb.va,
                                g0_tok_slot_map_sb.va,
                                s0,
                                tile_n,
                                false,
                            )?;
                            tok_sh = None; // AMD:0 queue is in-order; waiting tok_g0 waits shared too!
                            self.runner.submit_async(0)?
                        } else {
                            None
                        };
                        let tok_g1 = if n1 > 0 {
                            dispatch_sb_side(
                                &mut self.runner,
                                1,
                                out_g1_va,
                                g1_mid_sb.va,
                                g1_slot_out_sb.va,
                                x_g1_va,
                                g1_blob_ptrs_sb.va,
                                g1_metas_sb.va,
                                g1_grp_off_sb.va,
                                g1_grp_cnt_sb.va,
                                g1_tok_idx_sb.va,
                                g1_slot_w_sb.va,
                                g1_tok_slot_map_sb.va,
                                s1_t1,
                                tile_n,
                                true,
                            )?;
                            self.runner.submit_async(1)?
                        } else {
                            None
                        };
                        if let Some(tg0) = tok_g0 {
                            self.runner.wait(tg0)?;
                        }
                        if let Some(tg1) = tok_g1 {
                            self.runner.wait(tg1)?;
                        }
                    }

                    // Drain remaining NVMe misses (already overlapped with shared + T0 + T1!)
                    if plan.n_t2_misses > 0 || plan.batch_id_pf.is_some() {
                        let t_nv = Instant::now();
                        self.routed_cache.wait_layer(&mut plan)?;
                        let dt = t_nv.elapsed().as_secs_f64() * 1000.0;
                        nvme_ms += dt;
                        prof.nvme_ms += dt;
                    }
                    if let Some(tsh) = tok_sh {
                        self.runner.wait(tsh)?;
                    }

                    // PASS 2: Split T2 misses ~40/60 across AMD:0 (PCIe) and AMD:1 (DDR5) in parallel,
                    // then merge all non-empty partials + se_out -> ffn_out_sb!
                    for &(tile_off, tile_n, ref s0, ref s1_t1, ref s0_t2, ref s1_t2) in &tile_sides {
                        let n02 = s0_t2.blob_ptrs.len();
                        let n12 = s1_t2.blob_ptrs.len();
                        if n02 > 0 {
                            Self::write_u64s(&mut g0_blob_ptrs_sb, &s0_t2.blob_ptrs)?;
                            Self::write_metas(&mut g0_metas_sb, &s0_t2.metas)?;
                            g0_grp_off_sb.write_i32_slice(&s0_t2.grp_tok_off)?;
                            g0_grp_cnt_sb.write_i32_slice(&s0_t2.grp_tok_cnt)?;
                            g0_tok_idx_sb.write_i32_slice(&s0_t2.slot_tok_idx)?;
                            Self::write_f32s(&mut g0_slot_w_sb, &s0_t2.slot_w)?;
                            g0_tok_slot_map_sb.write_i32_slice(&s0_t2.tok_slot_map)?;
                        }
                        if n12 > 0 {
                            Self::write_u64s(&mut g1_blob_ptrs_sb, &s1_t2.blob_ptrs)?;
                            Self::write_metas(&mut g1_metas_sb, &s1_t2.metas)?;
                            g1_grp_off_sb.write_i32_slice(&s1_t2.grp_tok_off)?;
                            g1_grp_cnt_sb.write_i32_slice(&s1_t2.grp_tok_cnt)?;
                            g1_tok_idx_sb.write_i32_slice(&s1_t2.slot_tok_idx)?;
                            Self::write_f32s(&mut g1_slot_w_sb, &s1_t2.slot_w)?;
                            g1_tok_slot_map_sb.write_i32_slice(&s1_t2.tok_slot_map)?;
                        }
                        wc_sfence();
                        let x_g0_va = x_norm_sb.va + (tile_off as u64) * (dim as u64) * 2;
                        let x_g1_va = moe_x_sb.va + (tile_off as u64) * (dim as u64) * 2;
                        let out_g0_va = g0_out_sb.va + (tile_off as u64) * (dim as u64) * 4;
                        let out_g1_va = g1_out_sb.va + (tile_off as u64) * (dim as u64) * 4;
                        let out_se_va = se_out_sb.va + (tile_off as u64) * (dim as u64) * 2;
                        let out_ffn_va = ffn_out_sb.va + (tile_off as u64) * (dim as u64) * 2;

                        let tok_g0 = if n02 > 0 {
                            dispatch_sb_side(
                                &mut self.runner,
                                0,
                                g0_t2_tile_sb.va,
                                g0_mid_sb.va,
                                g0_slot_out_sb.va,
                                x_g0_va,
                                g0_blob_ptrs_sb.va,
                                g0_metas_sb.va,
                                g0_grp_off_sb.va,
                                g0_grp_cnt_sb.va,
                                g0_tok_idx_sb.va,
                                g0_slot_w_sb.va,
                                g0_tok_slot_map_sb.va,
                                s0_t2,
                                tile_n,
                                true,
                            )?;
                            self.runner.submit_async(0)?
                        } else {
                            None
                        };
                        let tok_g1 = if n12 > 0 {
                            dispatch_sb_side(
                                &mut self.runner,
                                1,
                                g1_t2_tile_sb.va,
                                g1_mid_sb.va,
                                g1_slot_out_sb.va,
                                x_g1_va,
                                g1_blob_ptrs_sb.va,
                                g1_metas_sb.va,
                                g1_grp_off_sb.va,
                                g1_grp_cnt_sb.va,
                                g1_tok_idx_sb.va,
                                g1_slot_w_sb.va,
                                g1_tok_slot_map_sb.va,
                                s1_t2,
                                tile_n,
                                true,
                            )?;
                            self.runner.submit_async(1)?
                        } else {
                            None
                        };
                        if let Some(tg0) = tok_g0 {
                            self.runner.wait(tg0)?;
                        }
                        if let Some(tg1) = tok_g1 {
                            self.runner.wait(tg1)?;
                        }

                        // Merge all non-empty F32 routed partials + se_out -> ffn_out_sb
                        let mut parts = [0u64; 4];
                        let mut np = 0usize;
                        if !s0.blob_ptrs.is_empty() {
                            parts[np] = out_g0_va;
                            np += 1;
                        }
                        if !s1_t1.blob_ptrs.is_empty() {
                            parts[np] = out_g1_va;
                            np += 1;
                        }
                        if n02 > 0 {
                            parts[np] = g0_t2_tile_sb.va;
                            np += 1;
                        }
                        if n12 > 0 {
                            parts[np] = g1_t2_tile_sb.va;
                            np += 1;
                        }
                        let n_el = tile_n * dim;
                        match np {
                            0 => {
                                self.runner
                                    .transpose_tgd(out_ffn_va, out_se_va, 1, 1, n_el)?;
                            }
                            1 => {
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32F16ToF16,
                                    out_ffn_va,
                                    parts[0],
                                    out_se_va,
                                    n_el,
                                )?;
                            }
                            2 => {
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32,
                                    out_g0_va,
                                    parts[0],
                                    parts[1],
                                    n_el,
                                )?;
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32F16ToF16,
                                    out_ffn_va,
                                    out_g0_va,
                                    out_se_va,
                                    n_el,
                                )?;
                            }
                            3 => {
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32,
                                    out_g0_va,
                                    parts[0],
                                    parts[1],
                                    n_el,
                                )?;
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32,
                                    out_g0_va,
                                    out_g0_va,
                                    parts[2],
                                    n_el,
                                )?;
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32F16ToF16,
                                    out_ffn_va,
                                    out_g0_va,
                                    out_se_va,
                                    n_el,
                                )?;
                            }
                            _ => {
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32,
                                    out_g0_va,
                                    parts[0],
                                    parts[1],
                                    n_el,
                                )?;
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32,
                                    g0_t2_tile_sb.va,
                                    parts[2],
                                    parts[3],
                                    n_el,
                                )?;
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32,
                                    out_g0_va,
                                    out_g0_va,
                                    g0_t2_tile_sb.va,
                                    n_el,
                                )?;
                                self.runner.vec_add(
                                    0,
                                    VecAddKind::F32F16ToF16,
                                    out_ffn_va,
                                    out_g0_va,
                                    out_se_va,
                                    n_el,
                                )?;
                            }
                        }
                        if n12 > 0 {
                            // Ensure AMD:0 finished reading `g1_t2_tile_sb` before AMD:1 writes next tile!
                            self.runner.flush_and_wait(0)?;
                        }
                    }
                    return Ok(());
                }

                if plan.n_t2_misses > 0 || plan.batch_id_pf.is_some() {
                    let t_nv = Instant::now();
                    self.routed_cache.wait_layer(&mut plan)?;
                    let dt = t_nv.elapsed().as_secs_f64() * 1000.0;
                    nvme_ms += dt;
                    prof.nvme_ms += dt;
                }
                if let Some(tsh) = tok_sh {
                    self.runner.wait(tsh)?;
                }

                let mut tile_off = 0usize;
                while tile_off < cur_n {
                    let tile_n = (cur_n - tile_off).min(MOE_TILE_T);
                    let sl0 = tile_off * top_k;
                    let sl1 = (tile_off + tile_n) * top_k;
                    let (g0, g1) = build_grouped_moe_sides_ex(
                        &plan.resolved[sl0..sl1],
                        &top_w[sl0..sl1],
                        tile_n,
                        top_k,
                        tier0_base_va,
                        host_base_va,
                        self.runner.has_gpu1(),
                    );
                    let n_g0_slots = g0.slot_tok_idx.len();
                    let n_g0_grps = g0.blob_ptrs.len();
                    let n_g1_slots = g1.slot_tok_idx.len();
                    let n_g1_grps = g1.blob_ptrs.len();

                    prof.moe_slots_t0 += n_g0_slots as u64;
                    prof.moe_groups_t0 += n_g0_grps as u64;
                    prof.moe_slots_t1 += n_g1_slots as u64;
                    prof.moe_groups_t1 += n_g1_grps as u64;

                    if n_g0_grps > 0 {
                        Self::write_u64s(&mut g0_blob_ptrs_sb, &g0.blob_ptrs)?;
                        Self::write_metas(&mut g0_metas_sb, &g0.metas)?;
                        g0_grp_off_sb.write_i32_slice(&g0.grp_tok_off)?;
                        g0_grp_cnt_sb.write_i32_slice(&g0.grp_tok_cnt)?;
                        g0_tok_idx_sb.write_i32_slice(&g0.slot_tok_idx)?;
                        Self::write_f32s(&mut g0_slot_w_sb, &g0.slot_w)?;
                        g0_tok_slot_map_sb.write_i32_slice(&g0.tok_slot_map)?;
                    }
                    if n_g1_grps > 0 {
                        Self::write_u64s(&mut g1_blob_ptrs_sb, &g1.blob_ptrs)?;
                        Self::write_metas(&mut g1_metas_sb, &g1.metas)?;
                        g1_grp_off_sb.write_i32_slice(&g1.grp_tok_off)?;
                        g1_grp_cnt_sb.write_i32_slice(&g1.grp_tok_cnt)?;
                        g1_tok_idx_sb.write_i32_slice(&g1.slot_tok_idx)?;
                        Self::write_f32s(&mut g1_slot_w_sb, &g1.slot_w)?;
                        g1_tok_slot_map_sb.write_i32_slice(&g1.tok_slot_map)?;
                    }
                    wc_sfence();

                    let x_g0_va = x_norm_sb.va + (tile_off as u64) * (dim as u64) * 2;
                    let x_g1_va = moe_x_sb.va + (tile_off as u64) * (dim as u64) * 2;
                    let out_g0_va = g0_out_sb.va + (tile_off as u64) * (dim as u64) * 4;
                    let out_g1_va = g1_out_sb.va + (tile_off as u64) * (dim as u64) * 4;
                    let out_se_va = se_out_sb.va + (tile_off as u64) * (dim as u64) * 2;
                    let out_ffn_va = ffn_out_sb.va + (tile_off as u64) * (dim as u64) * 2;

                    let t_g0 = Instant::now();
                    if n_g0_grps > 0 {
                        if g0.max_grp_cnt <= 1 {
                            self.runner.packed_moe_compact_c1_run(
                                0,
                                out_g0_va,
                                g0_mid_sb.va,
                                g0_slot_out_sb.va,
                                x_g0_va,
                                g0_blob_ptrs_sb.va,
                                g0_metas_sb.va,
                                g0_tok_idx_sb.va,
                                g0_slot_w_sb.va,
                                g0_tok_slot_map_sb.va,
                                n_g0_slots,
                                tile_n,
                                top_k,
                                dim,
                                inter,
                                false,
                            )?;
                        } else {
                            self.runner.packed_moe_grp_run(
                                0,
                                out_g0_va,
                                g0_mid_sb.va,
                                g0_slot_out_sb.va,
                                x_g0_va,
                                g0_blob_ptrs_sb.va,
                                g0_metas_sb.va,
                                g0_grp_off_sb.va,
                                g0_grp_cnt_sb.va,
                                g0_tok_idx_sb.va,
                                g0_slot_w_sb.va,
                                g0_tok_slot_map_sb.va,
                                n_g0_grps,
                                tile_n,
                                top_k,
                                dim,
                                inter,
                                false,
                            )?;
                        }
                    }
                    let tok_g0 = if do_prof || trace_sb {
                        if trace_sb {
                            eprintln!("[sb-trace] l={} tile={} flushing g0 (grps={})", l, tile_off, n_g0_grps);
                        }
                        self.runner.flush_and_wait(0)?;
                        if n_g0_grps > 0 {
                            prof.moe_t0_ms += t_g0.elapsed().as_secs_f64() * 1000.0;
                        }
                        None
                    } else if n_g0_grps > 0 {
                        self.runner.submit_async(0)?
                    } else {
                        None
                    };

                    if n_g1_grps > 0 {
                        let t_g1 = Instant::now();
                        let run_g1 = |runner: &mut Dsv41Runner, dev: usize| -> Result<(), String> {
                            if g1.max_grp_cnt <= 1 {
                                runner.packed_moe_compact_c1_run(
                                    dev,
                                    out_g1_va,
                                    g1_mid_sb.va,
                                    g1_slot_out_sb.va,
                                    x_g1_va,
                                    g1_blob_ptrs_sb.va,
                                    g1_metas_sb.va,
                                    g1_tok_idx_sb.va,
                                    g1_slot_w_sb.va,
                                    g1_tok_slot_map_sb.va,
                                    n_g1_slots,
                                    tile_n,
                                    top_k,
                                    dim,
                                    inter,
                                    true,
                                )
                            } else {
                                runner.packed_moe_grp_run(
                                    dev,
                                    out_g1_va,
                                    g1_mid_sb.va,
                                    g1_slot_out_sb.va,
                                    x_g1_va,
                                    g1_blob_ptrs_sb.va,
                                    g1_metas_sb.va,
                                    g1_grp_off_sb.va,
                                    g1_grp_cnt_sb.va,
                                    g1_tok_idx_sb.va,
                                    g1_slot_w_sb.va,
                                    g1_tok_slot_map_sb.va,
                                    n_g1_grps,
                                    tile_n,
                                    top_k,
                                    dim,
                                    inter,
                                    true,
                                )
                            }
                        };
                        if host_dev == 1 {
                            run_g1(&mut self.runner, 1)?;
                            let tok_g1 = self.runner.submit_async(1)?;
                            if let Some(tg0) = tok_g0 {
                                self.runner.wait(tg0)?;
                            }
                            if let Some(tg1) = tok_g1 {
                                self.runner.wait(tg1)?;
                            }
                        } else {
                            if let Some(tg0) = tok_g0 {
                                self.runner.wait(tg0)?;
                            }
                            run_g1(&mut self.runner, 0)?;
                            self.runner.flush_and_wait(0)?;
                        }
                        if do_prof {
                            prof.moe_t1_ms += t_g1.elapsed().as_secs_f64() * 1000.0;
                        }
                    } else if let Some(tg0) = tok_g0 {
                        self.runner.wait(tg0)?;
                    }

                    // Merge routed_g0 + routed_g1 + shared_out -> ffn_out_sb for this tile
                    if n_g0_grps > 0 && n_g1_grps > 0 {
                        self.runner.vec_add(
                            0,
                            VecAddKind::F32,
                            out_g0_va,
                            out_g0_va,
                            out_g1_va,
                            tile_n * dim,
                        )?;
                        self.runner.vec_add(
                            0,
                            VecAddKind::F32F16ToF16,
                            out_ffn_va,
                            out_g0_va,
                            out_se_va,
                            tile_n * dim,
                        )?;
                    } else if n_g0_grps > 0 {
                        self.runner.vec_add(
                            0,
                            VecAddKind::F32F16ToF16,
                            out_ffn_va,
                            out_g0_va,
                            out_se_va,
                            tile_n * dim,
                        )?;
                    } else if n_g1_grps > 0 {
                        self.runner.vec_add(
                            0,
                            VecAddKind::F32F16ToF16,
                            out_ffn_va,
                            out_g1_va,
                            out_se_va,
                            tile_n * dim,
                        )?;
                    }

                    tile_off += tile_n;
                }
                Ok(())
            })();
            let fin_res = if self.routed_cache.tier1_total_capacity() > 0 && cur_n > 16 {
                // Scan-resistant prefill admission: keep ONLY the top-K most-frequent experts of
                // `phys_layer` in Tier-1 RAM (~tier1_cap / n_layers per layer) and recycle all
                // remaining cold prefill bounce slots immediately so L0..L35 stay hot for decode!
                let n_exp = self.cfg.n_routed_experts;
                let mut freq = vec![0u32; n_exp];
                for &eid in &exp_ids_usize {
                    if eid < n_exp {
                        freq[eid] = freq[eid].saturating_add(1);
                    }
                }
                let target_per_layer =
                    (self.routed_cache.tier1_total_capacity() / num_phys_layers).max(4);
                let existing = self.routed_cache.tier1_layer_count(phys_layer);
                let budget = target_per_layer.saturating_sub(existing).max(4);
                let mut cands: Vec<(u32, usize)> = (0..n_exp)
                    .filter(|&e| freq[e] > 0 && !self.routed_cache.is_resident_fast(phys_layer, e))
                    .map(|e| (freq[e], e))
                    .collect();
                cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut allow = vec![false; n_exp];
                for &(_, e) in cands.iter().take(budget) {
                    allow[e] = true;
                }
                self.routed_cache.finish_layer_prefill(&mut plan, Some(&allow))
            } else {
                self.routed_cache.finish_layer(&mut plan)
            };
            layer_io_res?;
            fin_res?;

            // 100% lossless L+1 prefill NVMe overlap: right after `finish_layer_prefill` returns
            // ~350 bounce slots to `free_slots` (and AMD:1 is idle!), prefetch L+1's non-resident
            // experts in parallel with `hc_post + L+1 mhc/qkv/csa2/wo/router` on AMD:0!
            let next_n_pf = if l == cand_src && ced_drop_after_l20 > 0 {
                orig_n - ced_drop_after_l20
            } else {
                cur_n
            };
            let enable_pp_pf = std::env::var("DSV41_PREFILL_PREFETCH").ok().as_deref() != Some("0");
            if enable_pp_pf
                && !do_prof
                && !self.mirror_layer0
                && l + 1 < n_run_layers
                && next_n_pf >= 256
            {
                let next_phys = (l + 1) % num_phys_layers;
                let base_pf_cap = if next_n_pf >= 1024 {
                    160
                } else if next_n_pf >= 512 {
                    96
                } else {
                    48
                };
                let pf_cap = if pp_min_cov > 0.0 {
                    ((base_pf_cap as f32) * pp_min_cov).round() as usize
                } else {
                    base_pf_cap
                };
                let eids_ranked = self.routed_cache.layer_experts_by_hits(next_phys);
                let _ = self
                    .routed_cache
                    .submit_prefetch_capped(next_phys, &eids_ranked, pf_cap)?;
            }
            moe_ms += t_moe0.elapsed().as_secs_f64() * 1000.0;

            let t_mhc3 = Instant::now();
            self.runner.hc_post(
                h_va,
                ffn_out_sb.va,
                h_va,
                hc_post_sb.va,
                hc_comb_sb.va,
                cur_n,
                dim,
            )?;
            if do_prof {
                self.runner.flush_and_wait(0)?;
                prof.mhc_ms += t_mhc3.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // 3. Final Norm + LM Head + Argmax on last token (if is_last_chunk)
        let mut pred_tokens = Vec::new();
        let mut nan_inf = 0usize;
        if is_last_chunk {
            let t_lm0 = Instant::now();
            let last_idx = cur_n - 1;
            let last_h_va =
                h_va + (last_idx as u64) * (self.cfg.hc_mult as u64) * (dim as u64) * 2;
            let last_pre_va = cur_pre_va + (last_idx as u64) * (self.cfg.hc_mult as u64) * 4;
            self.runner
                .hc_pre(self.scratch.x_sub.va, last_h_va, last_pre_va, 1, dim)?;
            self.runner.rms_norm(
                self.scratch.x_norm.va,
                self.scratch.x_sub.va,
                self.final_norm_va,
                1,
                dim,
                eps,
                false,
            )?;
            let vocab = self.cfg.vocab_size;
            Self::dispatch_linear(
                &mut self.runner,
                self.scratch.x_rot.va,
                self.lm_head,
                self.scratch.logits_f32.va,
                self.scratch.x_norm.va,
                1,
                false,
            )?;
            self.runner.argmax(
                self.scratch.argmax_out.va,
                self.scratch.argmax_part_val.va,
                self.scratch.argmax_part_idx.va,
                self.scratch.logits_f32.va,
                vocab,
            )?;
            self.runner.flush_and_wait(0)?;
            if do_prof {
                prof.lm_head_ms += t_lm0.elapsed().as_secs_f64() * 1000.0;
            }
            if self.sampling.temperature > 0.0 {
                let (tok_s, nans) = self.sample_logits_row(0)?;
                pred_tokens = vec![tok_s];
                nan_inf += nans;
            } else {
                let raw_preds = self.scratch.argmax_out.read_i32_vec(1)?;
                pred_tokens = raw_preds.into_iter().map(|x| x.max(0) as u32).collect();
            }

            let n_parts = (vocab + 255) / 256;
            let pvals = self.scratch.argmax_part_val.read_i32_vec(n_parts)?;
            for bits in pvals {
                if !f32::from_bits(bits as u32).is_finite() {
                    nan_inf += 1;
                }
            }
        } else {
            self.runner.flush_and_wait(0)?;
        }

        // 4. Optional DSpark prefill seed on tail tokens (in 16-tok chunks)
        if let Some(ref mh_sb) = main_hidden_sb {
            let stride = self.cfg.dspark_target_layer_ids.len() * dim;
            let mut off = 0usize;
            while off < cur_n {
                let qc = (cur_n - off).min(MAX_BATCH_T);
                let mh_va = mh_sb.va + (off as u64) * (stride as u64) * 2;
                self.dspark_prefill_seed(mh_va, cur_start_pos + off, qc)?;
                off += qc;
            }
            if is_last_chunk {
                self.enqueue_save_last_main_hidden(mh_sb.va, cur_n - 1)?;
                self.runner.flush_and_wait(0)?;
            }
        }

        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        let dense_ms = (total_ms - moe_ms - engram_ms).max(0.0);
        Ok(ForwardResult {
            pred_tokens,
            total_ms,
            dense_ms,
            moe_ms,
            nvme_ms,
            engram_ms,
            t0_hits,
            t1_hits,
            t15_hits,
            t2_misses,
            nan_inf,
            profile: prof,
        })
    }

    /// Prompt prefill with **Layer-Outer Super-Batch CED Prefill** (`S > 16`, up to `SUPER_BATCH_T=256`
    /// tokens/super-batch, dropping `0..ced_split` right after `L20`!) + optional DSpark seed.
    /// Returns aggregated `ForwardResult` (with `pred_tokens = [next_tok]`).
    pub fn prefill(&mut self, prompt_ids: &[u32]) -> Result<ForwardResult, String> {
        if prompt_ids.is_empty() {
            return Err("prompt_ids cannot be empty".to_string());
        }
        let seqlen = prompt_ids.len();
        self.ced_split = if !self.no_ced && seqlen > self.cfg.window_size {
            seqlen - self.cfg.window_size
        } else {
            0
        };

        // Ensure host cache has enough slots for super-batch unique experts; otherwise fall back safely!
        let host_slots_avail = self.routed_cache.tier1_total_capacity()
            + self.routed_cache.size_plan.num_classes() * 16;
        let use_superbatch = seqlen > MAX_BATCH_T && host_slots_avail >= self.cfg.n_routed_experts;

        let mut agg = ForwardResult::default();
        if !use_superbatch {
            let chunks = plan_ced_prefill_chunks(
                seqlen,
                self.cfg.n_layers,
                self.cfg.window_size,
                self.cfg.candidate_source_layer,
                self.no_ced,
                MAX_BATCH_T,
            );
            for ch in chunks {
                let slice = &prompt_ids[ch.start_pos..ch.start_pos + ch.len];
                let need_mh = self.enable_dspark && ch.max_layer_exclusive == self.cfg.n_layers;
                let res = self.forward_tokens(
                    slice,
                    ch.start_pos,
                    ch.max_layer_exclusive,
                    true,
                    ch.is_last_chunk,
                    false,
                    need_mh,
                )?;
                agg.total_ms += res.total_ms;
                agg.dense_ms += res.dense_ms;
                agg.moe_ms += res.moe_ms;
                agg.nvme_ms += res.nvme_ms;
                agg.engram_ms += res.engram_ms;
                agg.t0_hits += res.t0_hits;
                agg.t1_hits += res.t1_hits;
                agg.t15_hits += res.t15_hits;
                agg.t2_misses += res.t2_misses;
                agg.profile.add_assign(&res.profile);
                if ch.is_last_chunk {
                    agg.pred_tokens = res.pred_tokens;
                    agg.nan_inf = res.nan_inf;
                }
                if need_mh {
                    self.enqueue_dspark_prefill_seed(
                        self.scratch.main_hidden.va,
                        ch.start_pos,
                        ch.len,
                    )?;
                    if ch.is_last_chunk {
                        self.enqueue_save_last_main_hidden(
                            self.scratch.main_hidden.va,
                            ch.len - 1,
                        )?;
                    }
                    self.runner.flush_and_wait(0)?;
                }
            }
        } else if seqlen <= SUPER_BATCH_T {
            // SINGLE Layer-Outer Super-Batch for entire prompt (17..=256 tokens!):
            // Runs L0..=20 on ALL `seqlen` tokens, drops `0..ced_split` after L20, then L21..=39 on last <=128!
            let res = self.forward_superbatch(
                prompt_ids,
                0,
                self.cfg.n_layers,
                self.ced_split,
                true,
                self.enable_dspark,
            )?;
            agg = res;
        } else {
            // Long prompt (> 256 tokens): process prefix super-batches (`L0..=20` when CED ON) and final super-batch!
            let chunks = plan_ced_prefill_chunks(
                seqlen,
                self.cfg.n_layers,
                self.cfg.window_size,
                self.cfg.candidate_source_layer,
                self.no_ced,
                SUPER_BATCH_T,
            );
            for ch in chunks {
                let slice = &prompt_ids[ch.start_pos..ch.start_pos + ch.len];
                let need_mh = self.enable_dspark && ch.max_layer_exclusive == self.cfg.n_layers;
                let res = self.forward_superbatch(
                    slice,
                    ch.start_pos,
                    ch.max_layer_exclusive,
                    0,
                    ch.is_last_chunk,
                    need_mh,
                )?;
                agg.total_ms += res.total_ms;
                agg.dense_ms += res.dense_ms;
                agg.moe_ms += res.moe_ms;
                agg.nvme_ms += res.nvme_ms;
                agg.engram_ms += res.engram_ms;
                agg.t0_hits += res.t0_hits;
                agg.t1_hits += res.t1_hits;
                agg.t15_hits += res.t15_hits;
                agg.t2_misses += res.t2_misses;
                agg.profile.add_assign(&res.profile);
                if ch.is_last_chunk {
                    agg.pred_tokens = res.pred_tokens;
                    agg.nan_inf = res.nan_inf;
                }
            }
        }

        self.cur_pos = seqlen;
        self.history.clear();
        self.history.extend(prompt_ids.iter().map(|&t| t as i32));
        if self.enable_sam {
            self.sam.reset();
            self.sam.sync_up_to(&self.history);
        }
        Ok(agg)
    }

    fn save_prefix_snapshot(&mut self, prefix_ids: &[u32]) -> Result<(), String> {
        let win_kv_bytes = self.cfg.window_size * self.cfg.head_dim * 2;
        let mtp_win_bytes = self.cfg.window_size * self.cfg.head_dim * 2;
        let mut total_bytes = self.backbone_caches.len() * win_kv_bytes
            + self.mtp_win_caches.len() * mtp_win_bytes;
        for bc in &self.backbone_caches {
            if let Some(ref b) = bc.comp_kv_state {
                total_bytes += b.size;
            }
            if let Some(ref b) = bc.comp_score_state {
                total_bytes += b.size;
            }
        }
        let buf = if let Some(prev) = self.prefix_snap.take() {
            if prev.buf.size >= total_bytes {
                prev.buf
            } else {
                self.runner.alloc_host_cached_shared(total_bytes.max(4096))?
            }
        } else {
            self.runner.alloc_host_cached_shared(total_bytes.max(4096))?
        };
        let mut copies: Vec<(u64, u64, usize)> = Vec::new();
        let mut off = 0u64;
        for bc in &self.backbone_caches {
            copies.push((buf.va + off, bc.win_kv.va, win_kv_bytes));
            off += win_kv_bytes as u64;
        }
        for bc in &self.backbone_caches {
            if let Some(ref b) = bc.comp_kv_state {
                copies.push((buf.va + off, b.va, b.size));
                off += b.size as u64;
            }
            if let Some(ref b) = bc.comp_score_state {
                copies.push((buf.va + off, b.va, b.size));
                off += b.size as u64;
            }
        }
        for mb in &self.mtp_win_caches {
            copies.push((buf.va + off, mb.va, mtp_win_bytes));
            off += mtp_win_bytes as u64;
        }
        self.runner.sdma_copies_sync(0, &copies)?;
        self.prefix_snap = Some(PrefixKvSnapshot {
            prompt_ids: prefix_ids.to_vec(),
            ced_split: self.ced_split,
            buf,
            win_kv_bytes,
            mtp_win_bytes,
        });
        Ok(())
    }

    fn restore_prefix_snapshot(&mut self) -> Result<usize, String> {
        let Some(ref snap) = self.prefix_snap else {
            return Ok(0);
        };
        let mut copies: Vec<(u64, u64, usize)> = Vec::new();
        let mut off = 0u64;
        for bc in &self.backbone_caches {
            copies.push((bc.win_kv.va, snap.buf.va + off, snap.win_kv_bytes));
            off += snap.win_kv_bytes as u64;
        }
        for bc in &self.backbone_caches {
            if let Some(ref b) = bc.comp_kv_state {
                copies.push((b.va, snap.buf.va + off, b.size));
                off += b.size as u64;
            }
            if let Some(ref b) = bc.comp_score_state {
                copies.push((b.va, snap.buf.va + off, b.size));
                off += b.size as u64;
            }
        }
        for mb in &self.mtp_win_caches {
            copies.push((mb.va, snap.buf.va + off, snap.mtp_win_bytes));
            off += snap.mtp_win_bytes as u64;
        }
        self.runner.sdma_copies_sync(0, &copies)?;
        self.ced_split = snap.ced_split;
        self.cur_pos = snap.prompt_ids.len();
        if let Some(ref mut ns) = self.ngram_state {
            ns.truncate(0, snap.prompt_ids.len());
        }
        Ok(snap.prompt_ids.len())
    }

    /// Run a contiguous prefill slice `prompt_ids[start..end]` with CED + super-batching.
    fn prefill_span(
        &mut self,
        prompt_ids: &[u32],
        start: usize,
        end: usize,
        need_logits_on_last: bool,
    ) -> Result<ForwardResult, String> {
        let mut agg = ForwardResult::default();
        if start >= end {
            return Ok(agg);
        }
        let host_slots_avail = self.routed_cache.tier1_total_capacity()
            + self.routed_cache.size_plan.num_classes() * 16;
        let can_sb = host_slots_avail >= self.cfg.n_routed_experts;
        let win_sz = self.cfg.window_size;
        let ced_end = if !self.no_ced && end > win_sz {
            (end - win_sz).max(start)
        } else {
            start
        };
        if ced_end > start {
            self.ced_split = ced_end;
        }
        let ced_layers = (self.cfg.candidate_source_layer + 1).min(self.cfg.n_layers);

        let sb_max: usize = std::env::var("DSV41_SUPER_BATCH_T")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v >= 64 && v <= 4096)
            .unwrap_or(SUPER_BATCH_T);
        let span_len = end - start;
        if can_sb && span_len > MAX_BATCH_T && span_len <= sb_max {
            let ced_drop = ced_end.saturating_sub(start);
            let res = self.forward_superbatch(
                &prompt_ids[start..end],
                start,
                self.cfg.n_layers,
                ced_drop,
                need_logits_on_last,
                self.enable_dspark,
            )?;
            return Ok(res);
        }

        let mut run_segment = |engine: &mut Self,
                               seg_lo: usize,
                               seg_hi: usize,
                               max_l: usize,
                               logits_last: bool|
         -> Result<(), String> {
            let mut pos = seg_lo;
            while pos < seg_hi {
                let rem = seg_hi - pos;
                let use_sb = can_sb && rem > MAX_BATCH_T;
                let len = if use_sb {
                    rem.min(sb_max)
                } else {
                    rem.min(MAX_BATCH_T)
                };
                let is_last = logits_last && (pos + len == seg_hi);
                let need_mh = engine.enable_dspark && max_l == engine.cfg.n_layers;
                let slice = &prompt_ids[pos..pos + len];
                let res = if use_sb {
                    engine.forward_superbatch(slice, pos, max_l, 0, is_last, need_mh)?
                } else {
                    let r = engine.forward_tokens(slice, pos, max_l, true, is_last, false, need_mh)?;
                    if need_mh {
                        engine.enqueue_dspark_prefill_seed(engine.scratch.main_hidden.va, pos, len)?;
                        if is_last {
                            engine.enqueue_save_last_main_hidden(
                                engine.scratch.main_hidden.va,
                                len - 1,
                            )?;
                        }
                        engine.runner.flush_and_wait(0)?;
                    }
                    r
                };
                agg.total_ms += res.total_ms;
                agg.dense_ms += res.dense_ms;
                agg.moe_ms += res.moe_ms;
                agg.nvme_ms += res.nvme_ms;
                agg.engram_ms += res.engram_ms;
                agg.t0_hits += res.t0_hits;
                agg.t1_hits += res.t1_hits;
                agg.t15_hits += res.t15_hits;
                agg.t2_misses += res.t2_misses;
                agg.profile.add_assign(&res.profile);
                if is_last {
                    agg.pred_tokens = res.pred_tokens;
                    agg.nan_inf = res.nan_inf;
                }
                pos += len;
            }
            Ok(())
        };

        if ced_end > start {
            run_segment(self, start, ced_end, ced_layers, false)?;
        }
        run_segment(self, ced_end, end, self.cfg.n_layers, need_logits_on_last)?;
        Ok(agg)
    }

    pub fn cache_stats(
        &self,
    ) -> (
        crate::experts_idx::Dsv41CacheStats,
        Option<crate::experts_idx::Dsv41CacheStats>,
    ) {
        (
            self.routed_cache.stats,
            self.mtp_cache.as_ref().map(|m| m.stats),
        )
    }

    /// Multi-turn bit-exact incremental CSA2 prefill: reuses the previous turn's prefix KV snapshot
    /// whenever `prompt_ids` extends it, returning `(ForwardResult, cached_toks, new_pp_toks)`.
    pub fn prefill_incremental(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<(ForwardResult, usize, usize), String> {
        if prompt_ids.is_empty() {
            return Err("prompt_ids cannot be empty".to_string());
        }
        let seqlen = prompt_ids.len();
        if seqlen > self.cfg.max_seq_len {
            return Err(format!(
                "prompt len {} exceeds max_seq_len {}",
                seqlen, self.cfg.max_seq_len
            ));
        }
        self.flush_pending_t0_sdma()?;
        let _ = self.routed_cache.reap_prefetch(None, false)?;
        let can_reuse = self
            .prefix_snap
            .as_ref()
            .map(|s| seqlen > s.prompt_ids.len() && prompt_ids.starts_with(&s.prompt_ids))
            .unwrap_or(false);
        let cached_toks = if can_reuse {
            self.restore_prefix_snapshot()?
        } else {
            self.prefix_snap = None;
            self.ced_split = 0;
            self.cur_pos = 0;
            if let Some(ref mut ns) = self.ngram_state {
                ns.reset();
            }
            0
        };
        let new_pp_toks = seqlen - cached_toks;
        let snap_pos = seqlen.saturating_sub(2);
        let mut agg = ForwardResult::default();
        if snap_pos > cached_toks {
            let a = self.prefill_span(prompt_ids, cached_toks, snap_pos, false)?;
            agg.total_ms += a.total_ms;
            agg.dense_ms += a.dense_ms;
            agg.moe_ms += a.moe_ms;
            agg.nvme_ms += a.nvme_ms;
            agg.engram_ms += a.engram_ms;
            agg.t0_hits += a.t0_hits;
            agg.t1_hits += a.t1_hits;
            agg.t15_hits += a.t15_hits;
            agg.t2_misses += a.t2_misses;
            agg.profile.add_assign(&a.profile);
            self.save_prefix_snapshot(&prompt_ids[..snap_pos])?;
            let b = self.prefill_span(prompt_ids, snap_pos, seqlen, true)?;
            agg.total_ms += b.total_ms;
            agg.dense_ms += b.dense_ms;
            agg.moe_ms += b.moe_ms;
            agg.nvme_ms += b.nvme_ms;
            agg.engram_ms += b.engram_ms;
            agg.t0_hits += b.t0_hits;
            agg.t1_hits += b.t1_hits;
            agg.t15_hits += b.t15_hits;
            agg.t2_misses += b.t2_misses;
            agg.profile.add_assign(&b.profile);
            agg.pred_tokens = b.pred_tokens;
            agg.nan_inf = b.nan_inf;
        } else {
            agg = self.prefill_span(prompt_ids, cached_toks, seqlen, true)?;
        }
        self.cur_pos = seqlen;
        self.history.clear();
        self.history.extend(prompt_ids.iter().map(|&t| t as i32));
        if self.enable_sam {
            self.sam.reset();
            self.sam.sync_up_to(&self.history);
        }
        Ok((agg, cached_toks, new_pp_toks))
    }

    /// Single-token autoregressive decode step (when neither `--dspark` nor `--sam` is active).
    pub fn decode_one(&mut self, cur_tok: u32) -> Result<ForwardResult, String> {
        let pos = self.cur_pos;
        let res = self.forward_tokens(
            &[cur_tok],
            pos,
            self.cfg.n_layers,
            true,
            true,
            false,
            self.enable_dspark,
        )?;
        if self.enable_dspark {
            self.enqueue_dspark_prefill_seed(self.scratch.main_hidden.va, pos, 1)?;
            self.enqueue_save_last_main_hidden(self.scratch.main_hidden.va, 0)?;
            self.runner.flush_and_wait(0)?;
        }
        self.cur_pos += 1;
        self.history.push(cur_tok as i32);
        if self.enable_sam {
            self.sam.push(cur_tok as i32);
        }
        Ok(res)
    }

    /// Speculative decode step using `DSpark` (`--dspark`) and/or `SAM` (`--sam`).
    /// Drafts `k` tokens (`1 <= k <= 15`), verifies `[cur_tok, d_0..d_{k-1}]` in ONE batched
    /// target forward pass (`T <= 16`), commits ONLY accepted KV/compressor/Engram/DSpark state,
    /// and returns all accepted tokens (including bonus/corrected token).
    pub fn speculative_decode_step(
        &mut self,
        cur_tok: u32,
        max_new_tokens: usize,
    ) -> Result<SpecStepResult, String> {
        let pos = self.cur_pos;
        crate::timeline::begin_step();
        let room = self
            .cfg
            .max_seq_len
            .saturating_sub(pos + 1)
            .min(MAX_BATCH_T - 1)
            .min(max_new_tokens.saturating_sub(1));

        // Sync SAM with `[history..., cur_tok]` (without permanently mutating self.history yet)
        let mut sam_draft: Option<Vec<u32>> = None;
        let mut sam_mlen = 0usize;
        if self.enable_sam && room >= 1 {
            let mut query_seq = self.history.clone();
            query_seq.push(cur_tok as i32);
            self.sam.sync_up_to(&query_seq);
            if let Some((toks, mlen)) =
                self.sam
                    .lookup_continuation(&[15, 11, 7, 5, 3], 4, Some(room))
            {
                sam_draft = Some(toks.into_iter().map(|x| x as u32).collect());
                sam_mlen = mlen;
            }
        }

        let mut dspark_ms = 0.0f64;
        let mut draft_conf = Vec::new();
        let mut draft_margins = Vec::new();
        let mut draft_top2 = Vec::new();
        let mut used_sam = false;
        let mut draft_ids: Vec<u32> = Vec::new();
        let mut step_prof = ProfileStats::default();

        if let Some(ref sd) = sam_draft {
            if !self.enable_dspark || (sam_mlen >= 6 && sd.len() > self.cfg.dspark_block_size) {
                // Match-length-scaled SAM cap: prevent short 6-tok prose matches from blindly
                // over-verifying 15 tokens (284 MiB/tok!), while long code copies (>=13 tok) still
                // blast full T=16!
                let sam_margin: usize = std::env::var("DSV41_SAM_SCALE_MARGIN")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(15);
                let sam_cap = room.min(sam_mlen.saturating_add(sam_margin));
                let take_sam = sd.len().min(sam_cap);
                if !self.enable_dspark || take_sam > self.cfg.dspark_block_size {
                    draft_ids = sd[..take_sam].to_vec();
                    used_sam = true;
                }
            }
        }

        let mut draft_tree: Option<DraftTree> = None;
        let mut n_dspark_drafts = 0usize;

        if draft_ids.is_empty() && self.enable_dspark && room >= 1 && pos > 0 {
            let ts = Instant::now();
            let (d5, c5, top2_5, margins_5) = self.dspark_draft_ex(
                cur_tok,
                self.scratch.last_main_hidden.va,
                pos - 1,
                &mut step_prof,
            )?;
            crate::timeline::seg_now("draft", "draft (DSpark)", -1, ts);
            draft_conf = c5.to_vec();
            draft_margins = margins_5.to_vec();
            draft_top2 = top2_5.to_vec();
            let max_draft: usize = std::env::var("DSV41_DSPARK_MAX_DRAFT")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v >= 1)
                .unwrap_or(d5.len());
            let mut take = room.min(d5.len()).min(max_draft);
            // Dynamic cumulative-survival horizon pruning: since DSpark's `sigmoid(conf)` is
            // calibrated 1:1 to empirical accept probability (33%/47%/68%/94%), prune past the
            // first token whose cumulative survival probability `prod_{j<=i} p_j` drops below
            // `dspark_min_conf` (automatically trims hard prose to K=2..3 while keeping K=5 on code!).
            if self.dspark_min_conf > 0.0 {
                let mut keep = 0usize;
                let mut cum_p = 1.0f32;
                for i in 0..take {
                    let p = 1.0f32 / (1.0f32 + (-c5[i]).exp());
                    cum_p *= p;
                    if cum_p >= self.dspark_min_conf {
                        keep = i + 1;
                    } else {
                        break;
                    }
                }
                take = keep;
            }
            draft_ids.extend_from_slice(&d5[..take]);
            n_dspark_drafts = take;

            // Optionally build a confidence-gated DSpark Markov micro-tree (greedy mode only;
            // stochastic temp>0 uses exact Leviathan rejection sampling on linear DSpark+SAM!)
            if self.enable_tree && self.tree_max_nodes >= 3 && self.sampling.temperature <= 0.0 {
                let max_nodes = self.tree_max_nodes.min(MAX_BATCH_T);
                let mut tokens = Vec::with_capacity(max_nodes);
                let mut parents = Vec::with_capacity(max_nodes);
                let mut depths = Vec::with_capacity(max_nodes);
                tokens.push(cur_tok);
                parents.push(-1);
                depths.push(0);
                for (i, &dtok) in draft_ids.iter().enumerate() {
                    if tokens.len() >= max_nodes {
                        break;
                    }
                    tokens.push(dtok);
                    parents.push(i as i32);
                    depths.push(i + 1);
                }
                let spine_len = tokens.len();
                // Branch at competitive spine positions (`margin < 1.5`), including root (i=0) even if take==0!
                let max_branch_step = spine_len.min(d5.len());
                for i in 0..max_branch_step {
                    if tokens.len() >= max_nodes || i >= room {
                        break;
                    }
                    if margins_5[i] < 1.5 && top2_5[i] != d5[i] {
                        // Ensure spine node i exists (`i < spine_len`)
                        if i < spine_len {
                            let b_idx = tokens.len();
                            let alt_tok = top2_5[i];
                            tokens.push(alt_tok);
                            parents.push(i as i32);
                            depths.push(i + 1);
                            // Extend branch by 1 greedy Markov child if within block_size, room, and node cap
                            if i + 1 < d5.len() && i + 2 <= room && tokens.len() < max_nodes {
                                let child_tok = self.dspark_extend_markov_at(i + 1, alt_tok)?;
                                tokens.push(child_tok);
                                parents.push(b_idx as i32);
                                depths.push(i + 2);
                            }
                        }
                    }
                }
                if tokens.len() > spine_len {
                    draft_tree = Some(DraftTree {
                        tokens,
                        parents,
                        depths,
                        spine_len,
                    });
                }
            }
            dspark_ms = ts.elapsed().as_secs_f64() * 1000.0;

            // Optionally extend linear DSpark draft with SAM up to `room` (`<= 15`) when no tree branch fired.
            // Require a rock-solid verbatim suffix match (`>= 6` tokens by default) so loose 3-token prose
            // matches never trigger false-positive n_tok=16 NVMe spikes & cache thrashing!
            if draft_tree.is_none() && self.enable_sam && draft_ids.len() < room {
                let mut ext_seq = self.history.clone();
                ext_seq.push(cur_tok as i32);
                ext_seq.extend(draft_ids.iter().map(|&t| t as i32));
                let mut tmp_sam = self.sam.clone();
                tmp_sam.sync_up_to(&ext_seq);
                let rem = room - draft_ids.len();
                let ext_min_match: usize = std::env::var("DSV41_SAM_EXT_MIN_MATCH")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&v| v >= 2)
                    .unwrap_or(6);
                let try_lens: &[usize] = if ext_min_match <= 3 {
                    &[10, 7, 5, 3]
                } else {
                    &[10, 8, 6]
                };
                if let Some((ext, ext_mlen)) =
                    tmp_sam.lookup_continuation(try_lens, ext_min_match, Some(rem))
                {
                    let sam_margin: usize = std::env::var("DSV41_SAM_SCALE_MARGIN")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(15);
                    let ext_cap = rem.min(ext_mlen.saturating_add(sam_margin));
                    draft_ids.extend(ext.into_iter().take(ext_cap).map(|x| x as u32));
                    used_sam = true;
                }
            }
        }

        // Tree verification path (when DSpark Markov micro-tree branched!)
        if let Some(ref tr) = draft_tree {
            let vres = self.forward_tokens_ex(
                &tr.tokens,
                pos,
                self.cfg.n_layers,
                false,
                true,
                true,
                self.enable_dspark,
                Some(tr),
            )?;
            step_prof.add_assign(&vres.profile);

            let (accepted_tokens, commit_nodes) = verify_spec_tree(tr, &vres.pred_tokens);
            let n_commit = commit_nodes.len();
            let (mh_va, last_idx) = self.enqueue_commit_spec_tree_kv(pos, tr, &commit_nodes)?;
            if self.enable_dspark {
                if n_commit > 1 {
                    self.enqueue_dspark_prefill_seed(mh_va, pos, n_commit - 1)?;
                }
                self.enqueue_save_last_main_hidden(mh_va, last_idx)?;
            }
            self.runner.flush_and_wait(0)?;

            self.cur_pos = pos + n_commit;
            for &node in &commit_nodes {
                self.history.push(tr.tokens[node] as i32);
            }
            if self.enable_sam {
                self.sam.sync_up_to(&self.history);
            }

            return Ok(SpecStepResult {
                accepted_tokens,
                draft_len: tr.len() - 1,
                used_sam: false,
                dspark_ms,
                verify_ms: vres.total_ms,
                dense_ms: vres.dense_ms,
                moe_ms: vres.moe_ms,
                nvme_ms: vres.nvme_ms,
                t0_hits: vres.t0_hits,
                t1_hits: vres.t1_hits,
                t15_hits: vres.t15_hits,
                t2_misses: vres.t2_misses,
                nan_inf: vres.nan_inf,
                draft_conf,
                profile: step_prof,
            });
        }

        // Fallback to single-token decode if no draft available
        if draft_ids.is_empty() {
            let res = self.decode_one(cur_tok)?;
            step_prof.add_assign(&res.profile);
            return Ok(SpecStepResult {
                accepted_tokens: res.pred_tokens,
                draft_len: 0,
                used_sam: false,
                dspark_ms,
                verify_ms: res.total_ms,
                dense_ms: res.dense_ms,
                moe_ms: res.moe_ms,
                nvme_ms: res.nvme_ms,
                t0_hits: res.t0_hits,
                t1_hits: res.t1_hits,
                t15_hits: res.t15_hits,
                t2_misses: res.t2_misses,
                nan_inf: res.nan_inf,
                draft_conf,
                profile: step_prof,
            });
        }

        // Batched verification pass on `[cur_tok, draft_ids...]` (`commit_kv = false`)
        let mut verify_in = Vec::with_capacity(1 + draft_ids.len());
        verify_in.push(cur_tok);
        verify_in.extend_from_slice(&draft_ids);

        // Populate survival probabilities for DSpark verify steps (token 0 = 1.0, draft i = prod_{j<=i} p_j)
        // so survival-weighted cache gating trims cold NVMe misses on unlikely tail draft tokens!
        self.cur_tok_surv.clear();
        if !used_sam
            && !draft_conf.is_empty()
            && std::env::var("DSV41_SURV_GATE").ok().as_deref() != Some("0")
        {
            self.cur_tok_surv.push(1.0);
            let mut cp = 1.0f32;
            for i in 0..draft_ids.len() {
                if let Some(&c) = draft_conf.get(i) {
                    cp *= 1.0f32 / (1.0f32 + (-c).exp());
                }
                self.cur_tok_surv.push(cp);
            }
        }

        let nv_bytes_before = self.routed_cache.stats.nvme_bytes_demand;
        let vres_res = self.forward_tokens(
            &verify_in,
            pos,
            self.cfg.n_layers,
            false,
            true,
            true,
            self.enable_dspark,
        );
        self.cur_tok_surv.clear();
        let vres = vres_res?;
        let nv_bytes_step = self.routed_cache.stats.nvme_bytes_demand.saturating_sub(nv_bytes_before);
        step_prof.add_assign(&vres.profile);

        let (accepted_tokens, n_commit) = if self.sampling.temperature > 0.0 {
            self.verify_spec_tokens_stochastic(&draft_ids, n_dspark_drafts)?
        } else {
            verify_spec_tokens(&draft_ids, &vres.pred_tokens)
        };
        if std::env::var("DSV41_DRAFT_TRACE").ok().as_deref() == Some("1") && !draft_conf.is_empty() {
            let mm_idx = n_commit - 1;
            let top2_hit = if mm_idx < draft_top2.len() && mm_idx < vres.pred_tokens.len() {
                if draft_top2[mm_idx] == vres.pred_tokens[mm_idx] { 1 } else { 0 }
            } else {
                -1
            };
            let probs: Vec<f32> = draft_conf.iter().map(|&c| 1.0 / (1.0 + (-c).exp())).collect();
            eprintln!(
                "[DRAFT_TRACE] T={} acc={} ms={:.1} nv_mib={:.1} top2_hit={} | p=[{:.3},{:.3},{:.3},{:.3},{:.3}] m=[{:.2},{:.2},{:.2},{:.2},{:.2}]",
                verify_in.len(),
                n_commit,
                vres.total_ms + dspark_ms,
                (nv_bytes_step as f64) / 1_048_576.0,
                top2_hit,
                probs.get(0).copied().unwrap_or(0.0),
                probs.get(1).copied().unwrap_or(0.0),
                probs.get(2).copied().unwrap_or(0.0),
                probs.get(3).copied().unwrap_or(0.0),
                probs.get(4).copied().unwrap_or(0.0),
                draft_margins.get(0).copied().unwrap_or(0.0),
                draft_margins.get(1).copied().unwrap_or(0.0),
                draft_margins.get(2).copied().unwrap_or(0.0),
                draft_margins.get(3).copied().unwrap_or(0.0),
                draft_margins.get(4).copied().unwrap_or(0.0),
            );
        }
        // Batch commit_spec_kv + dspark_prefill_seed + save_last_main_hidden into ONE GPU flush!
        self.enqueue_commit_spec_kv(pos, n_commit)?;
        if self.enable_dspark {
            if n_commit > 1 {
                self.enqueue_dspark_prefill_seed(self.scratch.main_hidden.va, pos, n_commit - 1)?;
            }
            self.enqueue_save_last_main_hidden(self.scratch.main_hidden.va, n_commit - 1)?;
        }
        self.runner.flush_and_wait(0)?;

        self.cur_pos = pos + n_commit;
        for &tok in &verify_in[..n_commit] {
            self.history.push(tok as i32);
        }
        if self.enable_sam {
            self.sam.sync_up_to(&self.history);
        }
        crate::timeline::end_step(verify_in.len(), n_commit, pos, used_sam);

        Ok(SpecStepResult {
            accepted_tokens,
            draft_len: draft_ids.len(),
            used_sam,
            dspark_ms,
            verify_ms: vres.total_ms,
            dense_ms: vres.dense_ms,
            moe_ms: vres.moe_ms,
            nvme_ms: vres.nvme_ms,
            t0_hits: vres.t0_hits,
            t1_hits: vres.t1_hits,
            t15_hits: vres.t15_hits,
            t2_misses: vres.t2_misses,
            nan_inf: vres.nan_inf,
            draft_conf,
            profile: step_prof,
        })
    }
}

// ============================================================================
// Unit Tests (Config, Key Norm, YaRN/Base RoPE, MmapTable, Multi-Token Window, CED, Spec Verify)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_config_parse_and_key_normalization() {
        let sample = r#"{
            "text_config": {
                "vocab_size": 129280,
                "hidden_size": 5120,
                "num_hidden_layers": 40,
                "num_nextn_predict_layers": 3,
                "num_experts_per_tok": 6,
                "routed_scaling_factor": 1.5,
                "kv_source_layer_ids": [2, 8, 14, 20],
                "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
                "candidate_source_layer_id": 20,
                "rope_scaling": {
                    "original_max_position_embeddings": 65536,
                    "factor": 16.0,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0
                }
            }
        }"#;
        let cfg = Dsv41Config::from_json_str(sample, Some(8192)).unwrap();
        assert_eq!(cfg.max_seq_len, 8192);
        assert_eq!(cfg.dim, 5120);
        assert_eq!(cfg.n_layers, 40);
        assert_eq!(cfg.kv_source_layers, vec![2, 8, 14, 20]);
        assert_eq!(cfg.index_source_layers, vec![2, 8, 14, 20, 24, 28, 32, 36]);
        assert_eq!(cfg.candidate_source_layer, 20);
        assert_eq!(cfg.original_seq_len, 65536);
        assert_eq!(cfg.rope_factor, 16.0);

        assert_eq!(normalize_spark_key("model.embed_tokens.weight"), "embed.weight");
        assert_eq!(normalize_spark_key("lm_head.trellis"), "head.trellis");
        assert_eq!(
            normalize_spark_key("model.mtp.2.markov_head.markov_w1.weight"),
            "mtp.2.markov_head.embed.weight"
        );
        assert_eq!(
            normalize_spark_key("mtp.2.markov_head.markov_w2.weight"),
            "mtp.2.markov_head.head.weight"
        );
    }

    #[test]
    fn test_rope_yarn_and_base_exact() {
        let (cb, sb) = precompute_rope_cos_sin(64, 16, 0, 10000.0, 16.0, 32.0, 1.0);
        assert_eq!(cb.len(), 16 * 32);
        // pos 0: cos = 1, sin = 0
        for i in 0..32 {
            assert_eq!(cb[i], 1.0);
            assert_eq!(sb[i], 0.0);
        }
        // pos 1, i=0: angle = 1.0
        assert!((cb[32] - 1.0f32.cos()).abs() < 1e-6);
        assert!((sb[32] - 1.0f32.sin()).abs() < 1e-6);

        let (cy, sy) = precompute_rope_cos_sin(64, 16, 65536, 160000.0, 16.0, 32.0, 1.0);
        assert_eq!(cy.len(), 16 * 32);
        assert_eq!(sy.len(), 16 * 32);
        // High-frequency dim i=0 should be unscaled (smooth=1 -> freq = 1.0)
        assert!((cy[32] - 1.0f32.cos()).abs() < 1e-6);
        // Low-frequency dim i=31 should be scaled down by factor=16
        let f31_base = 1.0 / 160000.0f64.powf(62.0 / 64.0);
        let exp_angle = (f31_base / 16.0) as f32;
        assert!((sy[32 + 31] - exp_angle.sin()).abs() < 1e-6);
    }

    #[test]
    fn test_multi_token_window_ced_and_spec_verify() {
        // Multi-token window at start_pos=126, T=6, win=128
        let wt = build_window_topk_multi(126, 6, 128, 0);
        // t=0 (pos=126): positions 0..=126 -> 0..126 in ring + 128 for pos=126, col 127 = -1
        assert_eq!(wt[0], 0);
        assert_eq!(wt[125], 125);
        assert_eq!(wt[126], 128);
        assert_eq!(wt[127], -1);
        // t=5 (pos=131): positions 4..=131 -> 4..125 in ring + 128..133 for pos=126..131
        let r5 = &wt[5 * 128..6 * 128];
        assert_eq!(r5[0], 4);
        assert_eq!(r5[121], 125);
        assert_eq!(r5[122], 128);
        assert_eq!(r5[127], 133);

        // CED-masked window at start_pos=72, T=4, win=128, min_win_pos=72: only attends >= 72
        let wt_ced = build_window_topk_multi(72, 4, 128, 72);
        assert_eq!(wt_ced[0], 128);
        assert_eq!(wt_ced[1], -1);
        assert_eq!(&wt_ced[3 * 128..3 * 128 + 5], &[128, 129, 130, 131, -1]);

        // CED prefill chunking
        let c_short = plan_ced_prefill_chunks(64, 40, 128, 20, false, 16);
        assert_eq!(c_short.len(), 4);
        assert!(c_short.iter().all(|c| c.max_layer_exclusive == 40));
        assert!(c_short.last().unwrap().is_last_chunk);

        let c_long = plan_ced_prefill_chunks(200, 40, 128, 20, false, 16);
        // First 72 tokens -> layers 0..21; last 128 tokens -> layers 0..40
        let ced_toks: usize = c_long
            .iter()
            .filter(|c| c.max_layer_exclusive == 21)
            .map(|c| c.len)
            .sum();
        let full_toks: usize = c_long
            .iter()
            .filter(|c| c.max_layer_exclusive == 40)
            .map(|c| c.len)
            .sum();
        assert_eq!(ced_toks, 72);
        assert_eq!(full_toks, 128);

        let c_noced = plan_ced_prefill_chunks(200, 40, 128, 20, true, 16);
        assert!(c_noced.iter().all(|c| c.max_layer_exclusive == 40));

        // Speculative verify acceptance + bonus + mismatch rollback count
        let (acc_all, nc_all) = verify_spec_tokens(&[10, 20, 30], &[10, 20, 30, 40]);
        assert_eq!(acc_all, vec![10, 20, 30, 40]);
        assert_eq!(nc_all, 4);

        let (acc_mid, nc_mid) = verify_spec_tokens(&[10, 20, 30], &[10, 99, 30, 40]);
        assert_eq!(acc_mid, vec![10, 99]);
        assert_eq!(nc_mid, 2);

        let (acc_zero, nc_zero) = verify_spec_tokens(&[10, 20, 30], &[77, 20, 30, 40]);
        assert_eq!(acc_zero, vec![77]);
        assert_eq!(nc_zero, 1);
    }

    #[test]
    fn test_mmap_table_bf16_lookup() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("dsv41_mmap_{}_{}.bin", std::process::id(), nanos));
        let vals = [1.0f32, -2.5, 0.5, 4.0, -0.25, 3.0];
        let bf_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&[0u8; 64]).unwrap(); // dummy header
            f.write_all(&bf_bytes).unwrap();
            f.sync_all().unwrap();
        }
        let info = SafetensorInfo {
            name: "embed.weight".to_string(),
            shard_path: p.clone(),
            dtype: "BF16".to_string(),
            shape: vec![2, 3],
            abs_offset: 64,
            nbytes: bf_bytes.len(),
        };
        let tbl = MmapTable::open_from_info(&info).unwrap();
        let mut out_f32 = [0.0f32; 6];
        tbl.lookup_to_f32(&[1, 0], &mut out_f32).unwrap();
        assert_eq!(out_f32, [4.0, -0.25, 3.0, 1.0, -2.5, 0.5]);

        let mut out_f16 = [0u16; 3];
        tbl.lookup_to_f16(&[0], &mut out_f16).unwrap();
        let back: Vec<f32> = out_f16.iter().map(|&h| f16_to_f32_exact(h)).collect();
        assert_eq!(back, vec![1.0, -2.5, 0.5]);
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn test_build_grouped_moe_sides_chunking_and_mapping() {
        use crate::experts_idx::{PlannedExpert, SlotLoc};

        let dummy_ent = |eid: u32| ExpertIndexEntry {
            file_offset: 0,
            blob_bytes: 4096,
            raw_bytes: 4096,
            off_w1_trellis: 0,
            off_w3_trellis: 0,
            off_w2_trellis: 0,
            off_w1_suh: 0,
            off_w1_svh: 0,
            off_w3_suh: 0,
            off_w3_svh: 0,
            off_w2_suh: 0,
            off_w2_svh: 0,
            k2_w1: 4,
            k2_w3: 4,
            k2_w2: 4,
            reserved_u8: 0,
            layer_id: 0,
            exp_id: eid,
        };

        // 20 tokens x top_k=3 = 60 slots:
        //   expert 0 (Tier-0) hit 20 times -> must split into 2 groups (cnt=16 + cnt=4)
        //   expert 1 (Tier-1) hit 6 times  -> 1 group (cnt=6)
        //   expert 2 (Tier-1) hit 1 time   -> 1 group (cnt=1)
        //   remaining slots hit expert 3 (Tier-0)
        let n_tok = 20usize;
        let top_k = 3usize;
        let mut resolved = Vec::with_capacity(n_tok * top_k);
        let mut top_w = Vec::with_capacity(n_tok * top_k);
        for t in 0..n_tok {
            let eids = [0usize, if t < 6 { 1 } else { 3 }, if t == 0 { 2 } else { 3 }];
            for (k, &eid) in eids.iter().enumerate() {
                let tier = if eid == 0 || eid == 3 {
                    ResidentTier::Tier0Vram
                } else {
                    ResidentTier::Tier1Ram
                };
                resolved.push(PlannedExpert {
                    exp_id: eid,
                    flat_key: eid,
                    tier,
                    slot: SlotLoc {
                        class_id: 0,
                        local_slot: eid as u32,
                    },
                    byte_offset: eid * 4096,
                    entry: dummy_ent(eid as u32),
                });
                top_w.push(0.1 + (t * top_k + k) as f32 * 0.01);
            }
        }

        let (g0, g1) = build_grouped_moe_sides(&resolved, &top_w, n_tok, top_k, 0x1000_0000, 0x2000_0000);
        // Tier-0: expert 0 (20 -> 16+4) + expert 3 (33 -> 16+16+1) = 5 groups, 53 slots
        assert_eq!(g0.slot_tok_idx.len(), 53);
        assert_eq!(g0.blob_ptrs.len(), 5);
        assert_eq!(g0.grp_tok_cnt, vec![16, 4, 16, 16, 1]);
        assert_eq!(g0.max_grp_cnt, 16);

        // Tier-1: expert 1 (6) + expert 2 (1) = 2 groups, 7 slots
        assert_eq!(g1.slot_tok_idx.len(), 7);
        assert_eq!(g1.blob_ptrs.len(), 2);
        assert_eq!(g1.grp_tok_cnt, vec![6, 1]);
        assert_eq!(g1.max_grp_cnt, 6);

        // Verify every (tok, k) maps to exactly one side with exact weight and tok_idx!
        for t in 0..n_tok {
            for k in 0..top_k {
                let flat = t * top_k + k;
                let s0 = g0.tok_slot_map[flat];
                let s1 = g1.tok_slot_map[flat];
                assert!((s0 >= 0) ^ (s1 >= 0), "slot {} must belong to exactly one GPU", flat);
                if s0 >= 0 {
                    assert_eq!(g0.slot_tok_idx[s0 as usize], t as i32);
                    assert_eq!(g0.slot_w[s0 as usize], top_w[flat]);
                } else {
                    assert_eq!(g1.slot_tok_idx[s1 as usize], t as i32);
                    assert_eq!(g1.slot_w[s1 as usize], top_w[flat]);
                }
            }
        }
    }

    #[test]
    fn test_batch_cache_gate_shared_value_per_byte_and_rank0() {
        // 4 tokens, top_k=3.
        // Expert 0 is resident (0.35 each).
        // Each token also has a unique big missing expert (10..13, 8 MiB, weight 0.34)
        // AND a SHARED small missing expert (20, 4 MiB, weight 0.31).
        // With min_cov=0.60, gate_rank=0: batch-shared value/byte MUST pick ONLY expert 20
        // (1 NVMe read = 4 MiB) instead of 4 separate big experts (32 MiB)!
        let mut exp_ids = vec![
            0, 10, 20, // tok 0
            0, 11, 20, // tok 1
            0, 12, 20, // tok 2
            0, 13, 20, // tok 3
        ];
        let mut top_w = vec![
            0.35, 0.34, 0.31, // sum=1.0
            0.35, 0.34, 0.31,
            0.35, 0.34, 0.31,
            0.35, 0.34, 0.31,
        ];
        apply_batch_cache_gate(
            &mut exp_ids,
            &mut top_w,
            4,
            3,
            32,
            |e| e == 0,
            |e| if e == 20 { 4 * 1024 * 1024 } else { 8 * 1024 * 1024 },
            0,
            0.0,
            0.0,
            0.60,
            true,
        );
        // Only experts 0 and 20 survive; 10..13 are all dropped!
        for t in 0..4 {
            assert_eq!(exp_ids[t * 3 + 0], 0);
            assert_eq!(exp_ids[t * 3 + 1], usize::MAX);
            assert_eq!(top_w[t * 3 + 1], 0.0);
            assert_eq!(exp_ids[t * 3 + 2], 20);
            let sum = top_w[t * 3] + top_w[t * 3 + 2];
            assert!((sum - 1.0).abs() < 1e-5, "renorm sum mismatch: {}", sum);
        }

        // Also verify gate_rank=0 skips ALL NVMe reads when resident experts already cover >= min_cov,
        // while peak_weight=0.45 still force-fetches a sharply peaked missing expert!
        let mut exp2 = vec![
            1, 2, 3, // tok 0: 1 & 2 resident -> 0.70 >= 0.60 -> 0 NVMe!
            4, 1, 2, // tok 1: 4 missing with rel_w=0.50 >= peak_weight(0.45) -> MUST fetch 4!
        ];
        let mut w2 = vec![
            0.35, 0.35, 0.30,
            0.50, 0.25, 0.25,
        ];
        apply_batch_cache_gate(
            &mut exp2,
            &mut w2,
            2,
            3,
            32,
            |e| e == 1 || e == 2,
            |_| 6 * 1024 * 1024,
            0,
            0.0,
            0.45,
            0.60,
            true,
        );
        assert_eq!(exp2[2], usize::MAX); // tok 0 cold tail dropped (0 NVMe)
        assert_eq!(exp2[3], 4);          // tok 1 peaked expert 4 force-fetched!
    }

    #[test]
    fn test_lossless_speculative_rejection_sampling_exact_distribution() {
        // Verify mathematically over 120,000 draws that BOTH DSpark-style (q != p) AND SAM-style
        // (point-mass q(d)=1) speculative rejection sampling reproduce exact target distribution `p`!
        let p_logits = [2.4f32, 1.8, 1.2, 0.5, -0.3, -1.0];
        let q_logits = [1.7f32, 2.5, 0.6, 1.1, -0.8, 0.2];
        let (p, n1) = sparse_probs_from_logits(&p_logits, 1.0, 1.0);
        let (q, n2) = sparse_probs_from_logits(&q_logits, 1.0, 1.0);
        assert_eq!(n1 + n2, 0);

        let n_trials = 120_000usize;
        let mut rng = SplitMix64::new(42);
        let mut counts_dspark = [0usize; 6];
        let mut counts_sam = [0usize; 6];
        for _ in 0..n_trials {
            // 1. DSpark-style: sample d ~ q, accept w.p. min(1, p(d)/q(d)), else residual norm(max(0, p-q))
            let d = sample_from_sparse(&q, rng.next_f32());
            let p_d = sparse_prob_lookup(&p, d);
            let q_d = sparse_prob_lookup(&q, d);
            let out = if rng.next_f32() * q_d < p_d {
                d
            } else {
                sample_residual_sparse(&p, &q, rng.next_f32())
            };
            counts_dspark[out as usize] += 1;

            // 2. SAM-style: fixed point-mass d=1, accept w.p. p(d), else residual norm(p with p[d]=0)
            let d_sam = 1u32;
            let p_ds = sparse_prob_lookup(&p, d_sam);
            let out_s = if rng.next_f32() < p_ds {
                d_sam
            } else {
                sample_residual_point(&p, d_sam, rng.next_f32())
            };
            counts_sam[out_s as usize] += 1;
        }
        for i in 0..6 {
            let exact = sparse_prob_lookup(&p, i as u32);
            let emp_d = (counts_dspark[i] as f32) / (n_trials as f32);
            let emp_s = (counts_sam[i] as f32) / (n_trials as f32);
            assert!(
                (emp_d - exact).abs() < 0.006,
                "DSpark lossless mismatch at {}: emp={} exact={}",
                i,
                emp_d,
                exact
            );
            assert!(
                (emp_s - exact).abs() < 0.006,
                "SAM lossless mismatch at {}: emp={} exact={}",
                i,
                emp_s,
                exact
            );
        }
    }
}
