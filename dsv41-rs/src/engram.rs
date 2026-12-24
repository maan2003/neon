//! Pure-Rust zero-dependency 2-bit Engram (CP2) subsystem for DeepSeek-V4.1-Flash-1214.
//!
//! Bit-exact port of `dsv41-tg/engram_cp2.py`:
//!   1. Binary `engram_token_map.bin` (`ENGRTMAP` 24B header + `i32[vocab_size]`) loader & writer.
//!   2. Deterministic 64-bit Miller-Rabin prime generator & `EngramLayout` (`384,006,168` / `384,016,682`).
//!   3. Exact NumPy `SeedSequence` + `PCG64` + Lemire bounded `integers` for `compute_hash_multipliers`
//!      (bit-exact vs `np.random.default_rng(10007 * layer_id)` for arbitrary layer IDs & vocab sizes).
//!   4. `NgramHashState` (batch prefill `forward` + zero-alloc single-token `hash_single_token` +
//!      `DEAD = -1` image/mask boundary semantics + rollback `truncate`).
//!   5. `Cp2StateTable` (`(65536, 2)` f32 = 512 KiB, built once from `cp2_tlut.bin`) and
//!      ultra-fast QTIP HYB tail-biting trellis decoder (`cp2_decode_rows_f32` / `cp2_decode_rows_f16`,
//!      decoding 24 rows -> `f16[6144]` in `< 10 us`).
//!   6. Zero-RAM-bloat `Cp2EngramReader` using `pread` (`FileExt::read_exact_at`), with optional
//!      persistent parallel `pread` thread pool for high NVMe queue depth on random 66-byte lookups.

#![allow(dead_code)]

use crate::json;
use crate::safetensors::{bf16_to_f32, f32_to_f16_rn};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::os::raw::c_int;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

extern "C" {
    fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
}
const POSIX_FADV_RANDOM: c_int = 1;

// ---------------------------------------------------------------------------
// CP2 Trellis & DeepSeek-V4.1-Flash-1214 Engram Constants
// ---------------------------------------------------------------------------

pub const CP2_L: usize = 16;
pub const CP2_K: usize = 2;
pub const CP2_V: usize = 2;
pub const CP2_Q: usize = 9;
pub const CP2_KV: usize = CP2_K * CP2_V; // 4 bits shifted per trellis step
pub const CP2_D: usize = 256; // embedding dim per head
pub const CP2_T: usize = CP2_D / CP2_V; // 128 trellis steps per row
pub const CP2_NS: usize = 1 << CP2_L; // 65,536 states

pub const CP2_CODE_WORDS: usize = (CP2_T * CP2_KV) / 16; // 32 u16 words = 512 bits
pub const CP2_CODE_BYTES: usize = CP2_CODE_WORDS * 2; // 64 bytes
pub const CP2_SCALE_BYTES: usize = 2; // 1 bf16 = 2 bytes
pub const CP2_ROW_BYTES: usize = CP2_CODE_BYTES + CP2_SCALE_BYTES; // 66 bytes per row

pub const TLUT_ROWS: usize = 1 << CP2_Q; // 512
pub const TLUT_BYTES: usize = TLUT_ROWS * CP2_V * 4; // 4096 bytes

pub const DEFAULT_LAYER_IDS: [usize; 2] = [1, 14];
pub const DEFAULT_ENGRAM_VOCAB_SIZE: u64 = 16_000_000;
pub const DEFAULT_MAX_NGRAM_SIZE: usize = 4;
pub const DEFAULT_N_HEADS: usize = 8;
pub const DEFAULT_HEAD_DIM: usize = 256;
pub const DEFAULT_PAD_TOKEN_ID: u32 = 2;
pub const DEFAULT_COMPRESSED_VOCAB_SIZE: usize = 99_092;
pub const DEFAULT_NUM_EMBEDDINGS: [u64; 2] = [384_006_168, 384_016_682];

pub const TOKEN_MAP_MAGIC: &[u8; 8] = b"ENGRTMAP";
pub const TOKEN_MAP_VERSION: u32 = 1;
pub const TOKEN_MAP_HEADER_BYTES: usize = 24;

// ---------------------------------------------------------------------------
// Deterministic 64-bit Miller-Rabin Primality (exact for all u64)
// ---------------------------------------------------------------------------

const MR_SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

#[inline]
fn mul_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % (m as u128)) as u64
}

#[inline]
fn pow_mod_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1u64;
    base %= m;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = mul_mod_u64(acc, base, m);
        }
        base = mul_mod_u64(base, base, m);
        exp >>= 1;
    }
    acc
}

/// Deterministic primality test exact for all 64-bit integers (`n < 3.31e24`).
pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for &p in &MR_SMALL_PRIMES {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while (d & 1) == 0 {
        d >>= 1;
        s += 1;
    }
    'witness: for &a in &MR_SMALL_PRIMES {
        if a >= n {
            continue;
        }
        let mut x = pow_mod_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod_u64(x, x, n);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

/// Smallest prime strictly above `start` that is not in `seen_primes`.
pub fn find_next_prime(start: u64, seen_primes: &HashSet<u64>) -> u64 {
    let mut cand = start + 1;
    while seen_primes.contains(&cand) || !is_prime(cand) {
        cand += 1;
    }
    cand
}

// ---------------------------------------------------------------------------
// Exact NumPy SeedSequence + PCG64 + Lemire Bounded u64 (zero deps!)
// ---------------------------------------------------------------------------

struct NumPyPcg64 {
    state: u128,
    inc: u128,
}

impl NumPyPcg64 {
    const MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

    fn from_u64_seed(seed: u64) -> Self {
        const INIT_A: u32 = 0x43b0_d7e5;
        const MULT_A: u32 = 0x931e_8875;
        const INIT_B: u32 = 0x8b51_f9dd;
        const MULT_B: u32 = 0x58f3_8ded;
        const MIX_MULT_L: u32 = 0xca01_f9dd;
        const MIX_MULT_R: u32 = 0x4973_f715;
        const XSHIFT: u32 = 16;

        let mut hash_const = INIT_A;
        let mut hashmix = |mut val: u32| -> u32 {
            val ^= hash_const;
            hash_const = hash_const.wrapping_mul(MULT_A);
            val = val.wrapping_mul(hash_const);
            val ^= val >> XSHIFT;
            val
        };
        let mix = |x: u32, y: u32| -> u32 {
            let mut res = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
            res ^= res >> XSHIFT;
            res
        };

        let lo = (seed & 0xFFFF_FFFF) as u32;
        let hi = (seed >> 32) as u32;
        let mut pool = [0u32; 4];
        pool[0] = hashmix(lo);
        pool[1] = hashmix(if seed > 0xFFFF_FFFF { hi } else { 0 });
        pool[2] = hashmix(0);
        pool[3] = hashmix(0);

        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    let h = hashmix(pool[i_src]);
                    pool[i_dst] = mix(pool[i_dst], h);
                }
            }
        }

        let mut hc = INIT_B;
        let mut w = [0u32; 8];
        for i in 0..8 {
            let mut dv = pool[i & 3];
            dv ^= hc;
            hc = hc.wrapping_mul(MULT_B);
            dv = dv.wrapping_mul(hc);
            dv ^= dv >> XSHIFT;
            w[i] = dv;
        }

        let u0 = (w[0] as u64) | ((w[1] as u64) << 32);
        let u1 = (w[2] as u64) | ((w[3] as u64) << 32);
        let u2 = (w[4] as u64) | ((w[5] as u64) << 32);
        let u3 = (w[6] as u64) | ((w[7] as u64) << 32);

        let init_state = ((u0 as u128) << 64) | (u1 as u128);
        let init_seq = ((u2 as u128) << 64) | (u3 as u128);
        let inc = (init_seq << 1) | 1u128;

        let mut state = 0u128;
        state = state.wrapping_mul(Self::MULT).wrapping_add(inc);
        state = state.wrapping_add(init_state);
        state = state.wrapping_mul(Self::MULT).wrapping_add(inc);

        Self { state, inc }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        x.rotate_right(rot)
    }

    /// Exact match to NumPy `random_bounded_uint64_lemire` for `integers(0, high)`.
    #[inline]
    fn next_bounded_u64(&mut self, high: u64) -> u64 {
        debug_assert!(high > 0);
        if high <= 1 {
            return 0;
        }
        let rng_plus_1 = high as u128;
        let mut m = (self.next_u64() as u128) * rng_plus_1;
        let mut leftover = m as u64;
        if leftover < high {
            let threshold = high.wrapping_neg() % high;
            while leftover < threshold {
                m = (self.next_u64() as u128) * rng_plus_1;
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// Exact odd `i64` hash multipliers per `(layer, lookback)` matching
/// `engram_cp2.py:compute_hash_multipliers` (`np.random.default_rng(10007 * layer_id)`).
pub fn compute_hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Vec<Vec<i64>> {
    assert!(compressed_vocab_size > 0, "compressed_vocab_size must be > 0");
    let multiplier_bound = ((i64::MAX as u64) / (compressed_vocab_size as u64) / 2).max(1);
    let mut rows = Vec::with_capacity(layer_ids.len());
    for &lid in layer_ids {
        let mut rng = NumPyPcg64::from_u64_seed(10007u64.wrapping_mul(lid as u64));
        let mut row = Vec::with_capacity(max_ngram_size);
        for _ in 0..max_ngram_size {
            let v = rng.next_bounded_u64(multiplier_bound) as i64;
            row.push(v * 2 + 1);
        }
        rows.push(row);
    }
    rows
}

// ---------------------------------------------------------------------------
// Compressed Token Map (`engram_token_map.bin`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct EngramTokenMap {
    pub vocab_size: usize,
    pub compressed_vocab_size: usize,
    pub pad_token_id: u32,
    pub token_map: Vec<i32>,
}

impl EngramTokenMap {
    pub fn from_vec(token_map: Vec<i32>, compressed_vocab_size: usize, pad_token_id: u32) -> Self {
        let vocab_size = token_map.len();
        Self {
            vocab_size,
            compressed_vocab_size,
            pad_token_id,
            token_map,
        }
    }

    /// Load `engram_token_map.bin` (`ENGRTMAP` 24-byte `<8s4I` header + `i32[vocab_size]`).
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path)
            .map_err(|e| format!("failed to read token map '{}': {}", path.display(), e))?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < TOKEN_MAP_HEADER_BYTES {
            return Err(format!(
                "truncated token map: {} < {} bytes",
                raw.len(),
                TOKEN_MAP_HEADER_BYTES
            ));
        }
        if &raw[0..8] != TOKEN_MAP_MAGIC {
            return Err(format!("bad token map magic: {:?}", &raw[0..8]));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != TOKEN_MAP_VERSION {
            return Err(format!("unsupported token map version: {}", version));
        }
        let vocab_size = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let compressed_vocab_size = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let pad_token_id = u32::from_le_bytes(raw[20..24].try_into().unwrap());
        let expected_bytes = TOKEN_MAP_HEADER_BYTES
            .checked_add(vocab_size.checked_mul(4).ok_or("vocab_size overflow")?)
            .ok_or("token map size overflow")?;
        if raw.len() != expected_bytes {
            return Err(format!(
                "token map byte length mismatch: got {}, expected {}",
                raw.len(),
                expected_bytes
            ));
        }
        if (pad_token_id as usize) >= vocab_size {
            return Err(format!(
                "pad_token_id {} out of range for vocab_size {}",
                pad_token_id, vocab_size
            ));
        }

        let mut token_map = Vec::with_capacity(vocab_size);
        let payload = &raw[TOKEN_MAP_HEADER_BYTES..];
        for chunk in payload.chunks_exact(4) {
            token_map.push(i32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(Self {
            vocab_size,
            compressed_vocab_size,
            pad_token_id,
            token_map,
        })
    }

    /// Save in `ENGRTMAP` binary format matching `engram_cp2.py:save_token_map`.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut buf = Vec::with_capacity(TOKEN_MAP_HEADER_BYTES + self.token_map.len() * 4);
        buf.extend_from_slice(TOKEN_MAP_MAGIC);
        buf.extend_from_slice(&TOKEN_MAP_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.vocab_size as u32).to_le_bytes());
        buf.extend_from_slice(&(self.compressed_vocab_size as u32).to_le_bytes());
        buf.extend_from_slice(&self.pad_token_id.to_le_bytes());
        for &v in &self.token_map {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let mut f = File::create(path)
            .map_err(|e| format!("failed to create '{}': {}", path.display(), e))?;
        f.write_all(&buf)
            .map_err(|e| format!("failed to write '{}': {}", path.display(), e))?;
        f.sync_all()
            .map_err(|e| format!("failed to fsync '{}': {}", path.display(), e))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// EngramLayout & NgramHashState
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramLayout {
    pub max_ngram_size: usize,
    pub layer_ids: Vec<usize>,
    pub num_embeddings: Vec<u64>,
    /// `[layer_idx][ngram_order (0..max_ngram-1)][head]`
    pub primes: Vec<Vec<Vec<i64>>>,
    /// `[layer_idx][col (0..(max_ngram-1)*n_heads)]`
    pub offsets: Vec<Vec<i64>>,
    pub n_heads: usize,
    pub head_dim: usize,
}

impl EngramLayout {
    pub fn build(
        layer_ids: &[usize],
        engram_vocab_size: u64,
        max_ngram_size: usize,
        n_heads: usize,
        head_dim: usize,
        expected_num_embeddings: Option<&[u64]>,
    ) -> Result<Self, String> {
        if max_ngram_size < 2 {
            return Err("max_ngram_size must be >= 2".to_string());
        }
        if n_heads == 0 {
            return Err("n_heads must be > 0".to_string());
        }
        let mut seen = HashSet::new();
        let mut primes = Vec::with_capacity(layer_ids.len());
        let mut offsets = Vec::with_capacity(layer_ids.len());
        let mut computed_totals = Vec::with_capacity(layer_ids.len());

        for _ in layer_ids {
            let mut per_ngram = Vec::with_capacity(max_ngram_size - 1);
            let mut layer_offsets = Vec::with_capacity((max_ngram_size - 1) * n_heads);
            let mut layer_total = 0u64;
            for _ in 0..(max_ngram_size - 1) {
                let mut sizes = Vec::with_capacity(n_heads);
                let mut cur = engram_vocab_size.saturating_sub(1);
                for _ in 0..n_heads {
                    cur = find_next_prime(cur, &seen);
                    seen.insert(cur);
                    sizes.push(cur as i64);
                    layer_offsets.push(layer_total as i64);
                    layer_total += cur;
                }
                per_ngram.push(sizes);
            }
            primes.push(per_ngram);
            offsets.push(layer_offsets);
            computed_totals.push(layer_total);
        }

        if let Some(exp) = expected_num_embeddings {
            if exp != computed_totals.as_slice() {
                return Err(format!(
                    "engram_num_embeddings mismatch: expected {:?}, sum of primes is {:?}",
                    exp, computed_totals
                ));
            }
        }

        Ok(Self {
            max_ngram_size,
            layer_ids: layer_ids.to_vec(),
            num_embeddings: computed_totals,
            primes,
            offsets,
            n_heads,
            head_dim,
        })
    }

    pub fn default_dsv41() -> Self {
        Self::build(
            &DEFAULT_LAYER_IDS,
            DEFAULT_ENGRAM_VOCAB_SIZE,
            DEFAULT_MAX_NGRAM_SIZE,
            DEFAULT_N_HEADS,
            DEFAULT_HEAD_DIM,
            Some(&DEFAULT_NUM_EMBEDDINGS),
        )
        .expect("default DeepSeek-V4.1 EngramLayout must always be valid")
    }

    pub fn from_spark_config(config_path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(config_path)
            .map_err(|e| format!("failed to read '{}': {}", config_path.display(), e))?;
        let root = json::parse(&text)?;
        let tc = root.get_opt("text_config").unwrap_or(&root);
        let layer_ids: Vec<usize> = tc
            .get("engram_layer_ids")?
            .as_arr()?
            .iter()
            .map(|v| v.as_u64().map(|x| x as usize))
            .collect::<Result<_, _>>()?;
        let engram_vocab_size = tc.get("engram_vocab_size")?.as_u64()?;
        let max_ngram_size = tc.get("engram_max_ngram_size")?.as_u64()? as usize;
        let n_heads = tc.get("engram_n_heads")?.as_u64()? as usize;
        let head_dim = tc.get("engram_head_dim")?.as_u64()? as usize;
        let num_embeddings: Vec<u64> = tc
            .get("engram_num_embeddings")?
            .as_arr()?
            .iter()
            .map(|v| v.as_u64())
            .collect::<Result<_, _>>()?;
        Self::build(
            &layer_ids,
            engram_vocab_size,
            max_ngram_size,
            n_heads,
            head_dim,
            Some(&num_embeddings),
        )
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.layer_ids.len()
    }

    #[inline]
    pub fn n_hash_cols(&self) -> usize {
        (self.max_ngram_size - 1) * self.n_heads
    }

    /// Map actual decoder `layer_id` (e.g. 1 or 14) to dense Engram layer index (`0` or `1`).
    #[inline]
    pub fn layer_index(&self, layer_id: usize) -> Option<usize> {
        self.layer_ids.iter().position(|&id| id == layer_id)
    }
}

/// Pure-Rust n-gram hash state matching `engram_cp2.py:NgramHashState` bit-for-bit.
#[derive(Debug, Clone)]
pub struct NgramHashState {
    pub layout: EngramLayout,
    pub token_map: Vec<i64>,
    pub compressed_vocab_size: usize,
    pub pad_id: i64,
    /// `[n_layers][max_ngram_size]` odd i64 multipliers.
    pub multipliers: Vec<Vec<i64>>,
    /// Per-batch compressed token history `[batch][pos]`, with `DEAD = -1` for masked spans.
    cache: Vec<Vec<i64>>,
}

impl NgramHashState {
    pub const DEAD: i64 = -1;

    pub fn new(
        token_map: &EngramTokenMap,
        layout: EngramLayout,
        max_batch_size: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        let pad_idx = token_map.pad_token_id as usize;
        if pad_idx >= token_map.token_map.len() {
            return Err(format!(
                "pad_token_id {} out of range ({})",
                pad_idx,
                token_map.token_map.len()
            ));
        }
        let tmap_i64: Vec<i64> = token_map.token_map.iter().map(|&v| v as i64).collect();
        let pad_id = tmap_i64[pad_idx];
        let multipliers = compute_hash_multipliers(
            &layout.layer_ids,
            layout.max_ngram_size,
            token_map.compressed_vocab_size,
        );
        let b = max_batch_size.max(1);
        let l = max_seq_len.max(16);
        let cache = (0..b).map(|_| vec![0i64; l]).collect();
        Ok(Self {
            layout,
            token_map: tmap_i64,
            compressed_vocab_size: token_map.compressed_vocab_size,
            pad_id,
            multipliers,
            cache,
        })
    }

    pub fn from_token_map_file(
        path: &Path,
        layout: Option<EngramLayout>,
        max_batch_size: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        let tmap = EngramTokenMap::load(path)?;
        let lay = layout.unwrap_or_else(EngramLayout::default_dsv41);
        Self::new(&tmap, lay, max_batch_size, max_seq_len)
    }

    fn ensure_capacity(&mut self, batch: usize, needed_len: usize) {
        if self.cache.len() < batch {
            let cur_len = self.cache.first().map_or(needed_len.max(16), |r| r.len());
            while self.cache.len() < batch {
                self.cache.push(vec![0i64; cur_len]);
            }
        }
        let cur_len = self.cache[0].len();
        if needed_len > cur_len {
            let mut new_len = cur_len.max(16);
            while new_len < needed_len {
                new_len *= 2;
            }
            for row in &mut self.cache {
                row.resize(new_len, 0);
            }
        }
    }

    pub fn reset(&mut self) {
        for row in &mut self.cache {
            row.fill(0);
        }
    }

    /// Clear cached history from `new_len` onward (for speculative rollback).
    pub fn truncate(&mut self, batch_idx: usize, new_len: usize) {
        if let Some(row) = self.cache.get_mut(batch_idx) {
            if new_len < row.len() {
                row[new_len..].fill(0);
            }
        }
    }

    /// Compute Engram row IDs for `input_ids` (`[batch, seqlen]` row-major) starting at `start_pos`.
    /// Returns flat `Vec<i64>` of logical shape `[batch, seqlen, n_layers, n_hash_cols]`.
    pub fn forward(
        &mut self,
        input_ids: &[i32],
        batch: usize,
        seqlen: usize,
        start_pos: usize,
        token_mask: Option<&[bool]>,
    ) -> Result<Vec<i64>, String> {
        if input_ids.len() != batch * seqlen {
            return Err(format!(
                "input_ids length {} != batch({}) * seqlen({})",
                input_ids.len(),
                batch,
                seqlen
            ));
        }
        if let Some(m) = token_mask {
            if m.len() != batch * seqlen {
                return Err(format!(
                    "token_mask length {} != batch({}) * seqlen({})",
                    m.len(),
                    batch,
                    seqlen
                ));
            }
        }
        self.ensure_capacity(batch, start_pos + seqlen);

        let n_layers = self.layout.n_layers();
        let n_cols = self.layout.n_hash_cols();
        let stride_tok = n_layers * n_cols;
        let mut out = vec![0i64; batch * seqlen * stride_tok];

        for b in 0..batch {
            for t in 0..seqlen {
                let idx = b * seqlen + t;
                let valid = token_mask.map_or(true, |m| m[idx]);
                let dst = &mut out[idx * stride_tok..(idx + 1) * stride_tok];
                self.hash_single_token_into(input_ids[idx], start_pos + t, b, valid, dst)?;
            }
        }
        Ok(out)
    }

    /// Read-only tree n-gram hashing for speculative tree verification (`parents[m] < m`, `-1` for root).
    /// Walks each node's exact ancestor chain (falling back into committed `self.cache[batch_idx][..start_pos]`)
    /// without mutating `self.cache`! Returns `[n_nodes, n_layers, n_hash_cols]` row IDs.
    pub fn forward_tree(
        &self,
        token_ids: &[i32],
        parents: &[i32],
        start_pos: usize,
        batch_idx: usize,
    ) -> Result<Vec<i64>, String> {
        let n_nodes = token_ids.len();
        if parents.len() != n_nodes {
            return Err(format!(
                "forward_tree: parents.len()={} != token_ids.len()={}",
                parents.len(),
                n_nodes
            ));
        }
        let n_layers = self.layout.n_layers();
        let n_cols = self.layout.n_hash_cols();
        let stride_tok = n_layers * n_cols;
        let max_ng = self.layout.max_ngram_size;
        let n_heads = self.layout.n_heads;

        let mut comp_nodes = Vec::with_capacity(n_nodes);
        for &tid_i32 in token_ids {
            let tid = usize::try_from(tid_i32)
                .map_err(|_| format!("negative token_id {}", tid_i32))?;
            let comp = *self
                .token_map
                .get(tid)
                .ok_or_else(|| format!("token_id {} out of range ({})", tid, self.token_map.len()))?;
            comp_nodes.push(comp);
        }

        let mut out = vec![0i64; n_nodes * stride_tok];
        let row = &self.cache[batch_idx];
        let mut toks = vec![self.pad_id; max_ng];

        for m in 0..n_nodes {
            // Collect ancestor chain `[m, parent(m), ...]` up to root, then committed `row[start_pos-1..]`
            let mut cur_node: i32 = m as i32;
            let mut hist_pos: isize = (start_pos as isize) - 1;
            let mut blocked = false;
            for shift in 0..max_ng {
                if !blocked {
                    if cur_node >= 0 {
                        let u = cur_node as usize;
                        toks[shift] = comp_nodes[u];
                        cur_node = parents[u];
                        continue;
                    } else if hist_pos >= 0 && (hist_pos as usize) < row.len() {
                        let src = row[hist_pos as usize];
                        hist_pos -= 1;
                        if src == Self::DEAD {
                            blocked = true;
                        } else {
                            toks[shift] = src;
                            continue;
                        }
                    } else {
                        blocked = true;
                    }
                }
                toks[shift] = self.pad_id;
            }

            let dst = &mut out[m * stride_tok..(m + 1) * stride_tok];
            for l in 0..n_layers {
                let mults = &self.multipliers[l];
                let l_primes = &self.layout.primes[l];
                let l_offsets = &self.layout.offsets[l];
                let mut rolling = toks[0].wrapping_mul(mults[0]);
                let base = l * n_cols;
                let mut col = 0usize;
                for i in 1..max_ng {
                    rolling ^= toks[i].wrapping_mul(mults[i]);
                    let primes_i = &l_primes[i - 1];
                    for h in 0..n_heads {
                        let p = primes_i[h];
                        dst[base + col] = rolling.rem_euclid(p) + l_offsets[col];
                        col += 1;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Zero-allocation single-token decode path.
    /// Writes `[n_layers, n_hash_cols]` row-major `i64` row IDs into `out` (`len == n_layers * n_hash_cols`).
    pub fn hash_single_token_into(
        &mut self,
        token_id: i32,
        pos: usize,
        batch_idx: usize,
        is_valid: bool,
        out: &mut [i64],
    ) -> Result<(), String> {
        let n_layers = self.layout.n_layers();
        let n_cols = self.layout.n_hash_cols();
        let needed = n_layers * n_cols;
        if out.len() != needed {
            return Err(format!(
                "hash_single_token_into: out.len()={} != {}",
                out.len(),
                needed
            ));
        }
        self.ensure_capacity(batch_idx + 1, pos + 1);

        let comp = if is_valid {
            let tid = usize::try_from(token_id)
                .map_err(|_| format!("negative token_id {}", token_id))?;
            *self
                .token_map
                .get(tid)
                .ok_or_else(|| format!("token_id {} out of range ({})", tid, self.token_map.len()))?
        } else {
            Self::DEAD
        };
        self.cache[batch_idx][pos] = comp;

        let max_ng = self.layout.max_ngram_size;
        let n_heads = self.layout.n_heads;

        // Stack buffer for common max_ngram_size <= 8 (zero heap allocation!)
        let mut stack_toks = [0i64; 8];
        let mut heap_toks;
        let toks: &mut [i64] = if max_ng <= stack_toks.len() {
            &mut stack_toks[..max_ng]
        } else {
            heap_toks = vec![0i64; max_ng];
            &mut heap_toks[..]
        };

        let row = &self.cache[batch_idx];
        let mut blocked = false;
        for shift in 0..max_ng {
            if !blocked {
                if pos < shift {
                    blocked = true;
                } else {
                    let src = row[pos - shift];
                    if src == Self::DEAD {
                        blocked = true;
                    } else {
                        toks[shift] = src;
                        continue;
                    }
                }
            }
            toks[shift] = self.pad_id;
        }

        for l in 0..n_layers {
            let mults = &self.multipliers[l];
            let l_primes = &self.layout.primes[l];
            let l_offsets = &self.layout.offsets[l];
            let mut rolling = toks[0].wrapping_mul(mults[0]);
            let base = l * n_cols;
            let mut col = 0usize;
            for i in 1..max_ng {
                rolling ^= toks[i].wrapping_mul(mults[i]);
                let primes_i = &l_primes[i - 1];
                for h in 0..n_heads {
                    let p = primes_i[h];
                    out[base + col] = rolling.rem_euclid(p) + l_offsets[col];
                    col += 1;
                }
            }
        }
        Ok(())
    }

    /// Convenience single-token decode returning `[n_layers * n_hash_cols]` row IDs.
    pub fn hash_single_token(
        &mut self,
        token_id: i32,
        pos: usize,
        batch_idx: usize,
        is_valid: bool,
    ) -> Result<Vec<i64>, String> {
        let mut out = vec![0i64; self.layout.n_layers() * self.layout.n_hash_cols()];
        self.hash_single_token_into(token_id, pos, batch_idx, is_valid, &mut out)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// CP2 QTIP HYB State Table & Ultra-Fast Decoder
// ---------------------------------------------------------------------------

/// Precomputed 512 KiB QTIP HYB trellis state table `(65536, 2)` float32.
pub struct Cp2StateTable {
    table: Box<[[f32; CP2_V]; CP2_NS]>,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    has_avx2_f16c: bool,
}

impl Cp2StateTable {
    /// Build `(65536, 2)` float32 state table from `(512, 2)` float32 TLUT.
    pub fn from_tlut(tlut: &[[f32; CP2_V]; TLUT_ROWS]) -> Self {
        let mut v = vec![[0.0f32; CP2_V]; CP2_NS].into_boxed_slice();
        let shift = 16 - CP2_Q - 1; // 6
        let mask = (1u64 << CP2_Q) - 1; // 0x1FF
        for s in 0..CP2_NS {
            let su = s as u64;
            let h = (su + 1) * su;
            let flip = if ((h >> 15) & 1) != 0 { -1.0f32 } else { 1.0f32 };
            let idx = ((h >> shift) & mask) as usize;
            let pair = tlut[idx];
            v[s] = [pair[0] * flip, pair[1]];
        }
        // Safe conversion of exact-length boxed slice -> boxed array
        let ptr = Box::into_raw(v) as *mut [[f32; CP2_V]; CP2_NS];
        let table = unsafe { Box::from_raw(ptr) };
        Self {
            table,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            has_avx2_f16c: std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c"),
        }
    }

    /// Load `cp2_tlut.bin` (`4096` bytes little-endian `f32[512, 2]`) and build the state table.
    pub fn load_tlut_bin(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path)
            .map_err(|e| format!("failed to read cp2_tlut '{}': {}", path.display(), e))?;
        Self::from_tlut_bytes(&raw)
    }

    pub fn from_tlut_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() != TLUT_BYTES {
            return Err(format!(
                "invalid cp2_tlut.bin size: got {} bytes, expected {}",
                raw.len(),
                TLUT_BYTES
            ));
        }
        let mut tlut = [[0.0f32; CP2_V]; TLUT_ROWS];
        for r in 0..TLUT_ROWS {
            let b0 = r * 8;
            tlut[r][0] = f32::from_le_bytes(raw[b0..b0 + 4].try_into().unwrap());
            tlut[r][1] = f32::from_le_bytes(raw[b0 + 4..b0 + 8].try_into().unwrap());
        }
        Ok(Self::from_tlut(&tlut))
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[[f32; CP2_V]; CP2_NS] {
        &self.table
    }

    /// Decode a single 66-byte packed CP2 row into `out[0..256]` (`f32`), bit-exact vs `engram_cp2.py`.
    #[inline]
    pub fn decode_row_f32(&self, raw_row: &[u8], out: &mut [f32]) {
        debug_assert_eq!(raw_row.len(), CP2_ROW_BYTES);
        debug_assert_eq!(out.len(), CP2_D);

        let scale_u16 = u16::from_le_bytes([raw_row[64], raw_row[65]]);
        let scale = bf16_to_f32(scale_u16);

        let mut words = [0u32; CP2_CODE_WORDS];
        for i in 0..CP2_CODE_WORDS {
            let b = i * 2;
            words[i] = u16::from_le_bytes([raw_row[b], raw_row[b + 1]]) as u32;
        }

        let tbl = &*self.table;
        for i in 0..CP2_CODE_WORDS {
            let u = (words[i] << 16) | words[(i + 1) & 31];
            let p0 = tbl[((u >> 16) & 0xFFFF) as usize];
            let p1 = tbl[((u >> 12) & 0xFFFF) as usize];
            let p2 = tbl[((u >> 8) & 0xFFFF) as usize];
            let p3 = tbl[((u >> 4) & 0xFFFF) as usize];
            let base = i * 8;
            out[base] = p0[0] * scale;
            out[base + 1] = p0[1] * scale;
            out[base + 2] = p1[0] * scale;
            out[base + 3] = p1[1] * scale;
            out[base + 4] = p2[0] * scale;
            out[base + 5] = p2[1] * scale;
            out[base + 6] = p3[0] * scale;
            out[base + 7] = p3[1] * scale;
        }
    }

    /// Decode a single 66-byte packed CP2 row directly into `out[0..256]` (`f16` bits as `u16`).
    #[inline]
    pub fn decode_row_f16(&self, raw_row: &[u8], out: &mut [u16]) {
        debug_assert_eq!(raw_row.len(), CP2_ROW_BYTES);
        debug_assert_eq!(out.len(), CP2_D);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.has_avx2_f16c {
            unsafe {
                self.decode_row_f16_avx2_f16c(raw_row, out);
            }
            return;
        }
        self.decode_row_f16_scalar(raw_row, out);
    }

    #[inline]
    pub fn decode_row_f16_scalar(&self, raw_row: &[u8], out: &mut [u16]) {
        debug_assert_eq!(raw_row.len(), CP2_ROW_BYTES);
        debug_assert_eq!(out.len(), CP2_D);

        let scale_u16 = u16::from_le_bytes([raw_row[64], raw_row[65]]);
        let scale = bf16_to_f32(scale_u16);

        let mut words = [0u32; CP2_CODE_WORDS];
        for i in 0..CP2_CODE_WORDS {
            let b = i * 2;
            words[i] = u16::from_le_bytes([raw_row[b], raw_row[b + 1]]) as u32;
        }

        let tbl = &*self.table;
        for i in 0..CP2_CODE_WORDS {
            let u = (words[i] << 16) | words[(i + 1) & 31];
            let p0 = tbl[((u >> 16) & 0xFFFF) as usize];
            let p1 = tbl[((u >> 12) & 0xFFFF) as usize];
            let p2 = tbl[((u >> 8) & 0xFFFF) as usize];
            let p3 = tbl[((u >> 4) & 0xFFFF) as usize];
            let base = i * 8;
            out[base] = f32_to_f16_rn(p0[0] * scale);
            out[base + 1] = f32_to_f16_rn(p0[1] * scale);
            out[base + 2] = f32_to_f16_rn(p1[0] * scale);
            out[base + 3] = f32_to_f16_rn(p1[1] * scale);
            out[base + 4] = f32_to_f16_rn(p2[0] * scale);
            out[base + 5] = f32_to_f16_rn(p2[1] * scale);
            out[base + 6] = f32_to_f16_rn(p3[0] * scale);
            out[base + 7] = f32_to_f16_rn(p3[1] * scale);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn decode_row_f16_avx2_f16c(&self, raw_row: &[u8], out: &mut [u16]) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let scale_u16 = u16::from_le_bytes([raw_row[64], raw_row[65]]);
        let vscale = _mm256_set1_ps(bf16_to_f32(scale_u16));

        let mut words = [0u32; CP2_CODE_WORDS];
        for i in 0..CP2_CODE_WORDS {
            let b = i * 2;
            words[i] = u16::from_le_bytes([raw_row[b], raw_row[b + 1]]) as u32;
        }

        let tbl = &*self.table;
        let out_ptr = out.as_mut_ptr();
        for i in 0..CP2_CODE_WORDS {
            let u = (words[i] << 16) | words[(i + 1) & 31];
            let p0 = tbl[((u >> 16) & 0xFFFF) as usize];
            let p1 = tbl[((u >> 12) & 0xFFFF) as usize];
            let p2 = tbl[((u >> 8) & 0xFFFF) as usize];
            let p3 = tbl[((u >> 4) & 0xFFFF) as usize];
            let v = _mm256_setr_ps(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]);
            let prod = _mm256_mul_ps(v, vscale);
            let h8 = _mm256_cvtps_ph(prod, _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(out_ptr.add(i * 8) as *mut __m128i, h8);
        }
    }

    /// Decode `N` contiguous 66-byte packed CP2 rows into `out[0..N*256]` (`f32`).
    pub fn decode_rows_f32(&self, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
        if raw.len() % CP2_ROW_BYTES != 0 {
            return Err(format!(
                "packed CP2 buffer size {} is not a multiple of {}",
                raw.len(),
                CP2_ROW_BYTES
            ));
        }
        let n = raw.len() / CP2_ROW_BYTES;
        if out.len() != n * CP2_D {
            return Err(format!(
                "decode_rows_f32 out len {} != {}",
                out.len(),
                n * CP2_D
            ));
        }
        for i in 0..n {
            self.decode_row_f32(
                &raw[i * CP2_ROW_BYTES..(i + 1) * CP2_ROW_BYTES],
                &mut out[i * CP2_D..(i + 1) * CP2_D],
            );
        }
        Ok(())
    }

    /// Decode `N` contiguous 66-byte packed CP2 rows into `out[0..N*256]` (`f16` bits as `u16`).
    pub fn decode_rows_f16(&self, raw: &[u8], out: &mut [u16]) -> Result<(), String> {
        if raw.len() % CP2_ROW_BYTES != 0 {
            return Err(format!(
                "packed CP2 buffer size {} is not a multiple of {}",
                raw.len(),
                CP2_ROW_BYTES
            ));
        }
        let n = raw.len() / CP2_ROW_BYTES;
        if out.len() != n * CP2_D {
            return Err(format!(
                "decode_rows_f16 out len {} != {}",
                out.len(),
                n * CP2_D
            ));
        }
        for i in 0..n {
            self.decode_row_f16(
                &raw[i * CP2_ROW_BYTES..(i + 1) * CP2_ROW_BYTES],
                &mut out[i * CP2_D..(i + 1) * CP2_D],
            );
        }
        Ok(())
    }
}

/// Top-level convenience decoder matching `cp2_decode_rows` -> `Vec<f32>` (`N * 256`).
pub fn cp2_decode_rows_f32(raw: &[u8], state_table: &Cp2StateTable) -> Result<Vec<f32>, String> {
    if raw.len() % CP2_ROW_BYTES != 0 {
        return Err(format!(
            "packed CP2 buffer size {} is not a multiple of {}",
            raw.len(),
            CP2_ROW_BYTES
        ));
    }
    let n = raw.len() / CP2_ROW_BYTES;
    let mut out = vec![0.0f32; n * CP2_D];
    state_table.decode_rows_f32(raw, &mut out)?;
    Ok(out)
}

/// Top-level convenience decoder -> `Vec<u16>` IEEE binary16 (`N * 256`, e.g. 24 rows -> `f16[6144]`).
pub fn cp2_decode_rows_f16(raw: &[u8], state_table: &Cp2StateTable) -> Result<Vec<u16>, String> {
    if raw.len() % CP2_ROW_BYTES != 0 {
        return Err(format!(
            "packed CP2 buffer size {} is not a multiple of {}",
            raw.len(),
            CP2_ROW_BYTES
        ));
    }
    let n = raw.len() / CP2_ROW_BYTES;
    let mut out = vec![0u16; n * CP2_D];
    state_table.decode_rows_f16(raw, &mut out)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Persistent Parallel `pread` Pool for Random 66-Byte CP2 Row Lookups
// ---------------------------------------------------------------------------

struct PreadJob {
    file: Arc<File>,
    max_rows: u64,
    row_ids_ptr: usize, // *const i64 (valid until job completes)
    dst_ptr: usize,     // *mut u8   (valid until job completes)
    count: usize,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
    error: Mutex<Option<String>>,
}

struct PreadPoolShared {
    mu: Mutex<PreadPoolState>,
    cv_work: Condvar,
    cv_done: Condvar,
}

struct PreadPoolState {
    epoch: u64,
    job: Option<Arc<PreadJob>>,
    shutdown: bool,
}

struct ParallelPreadPool {
    shared: Arc<PreadPoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl ParallelPreadPool {
    fn new(n_threads: usize) -> Self {
        let shared = Arc::new(PreadPoolShared {
            mu: Mutex::new(PreadPoolState {
                epoch: 0,
                job: None,
                shutdown: false,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let s = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                let mut last_epoch = 0u64;
                loop {
                    let job = {
                        let mut st = s.mu.lock().unwrap();
                        while st.epoch == last_epoch && !st.shutdown {
                            st = s.cv_work.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        last_epoch = st.epoch;
                        st.job.clone()
                    };
                    if let Some(j) = job {
                        Self::run_job(&j);
                        if j.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                            let mut st = s.mu.lock().unwrap();
                            st.job = None;
                            s.cv_done.notify_all();
                        }
                    }
                }
            }));
        }
        Self { shared, workers }
    }

    fn run_job(job: &PreadJob) {
        let row_ids = unsafe { std::slice::from_raw_parts(job.row_ids_ptr as *const i64, job.count) };
        let dst_base = job.dst_ptr as *mut u8;
        loop {
            let i = job.next_idx.fetch_add(1, Ordering::Relaxed);
            if i >= job.count {
                break;
            }
            let rid = row_ids[i];
            if rid < 0 || (rid as u64) >= job.max_rows {
                let mut err = job.error.lock().unwrap();
                if err.is_none() {
                    *err = Some(format!(
                        "Engram row ID {} out of range [0, {})",
                        rid, job.max_rows
                    ));
                }
                continue;
            }
            let off = (rid as u64) * (CP2_ROW_BYTES as u64);
            let dst = unsafe {
                std::slice::from_raw_parts_mut(dst_base.add(i * CP2_ROW_BYTES), CP2_ROW_BYTES)
            };
            if let Err(e) = job.file.read_exact_at(dst, off) {
                let mut err = job.error.lock().unwrap();
                if err.is_none() {
                    *err = Some(format!("pread row {} at offset {} failed: {}", rid, off, e));
                }
            }
        }
    }

    fn fetch_rows(
        &self,
        file: &Arc<File>,
        max_rows: u64,
        row_ids: &[i64],
        dst: &mut [u8],
    ) -> Result<(), String> {
        let n = row_ids.len();
        debug_assert_eq!(dst.len(), n * CP2_ROW_BYTES);
        if n == 0 {
            return Ok(());
        }
        let n_participants = self.workers.len() + 1;
        let job = Arc::new(PreadJob {
            file: Arc::clone(file),
            max_rows,
            row_ids_ptr: row_ids.as_ptr() as usize,
            dst_ptr: dst.as_mut_ptr() as usize,
            count: n,
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(n_participants),
            error: Mutex::new(None),
        });

        {
            let mut st = self.shared.mu.lock().unwrap();
            st.job = Some(Arc::clone(&job));
            st.epoch = st.epoch.wrapping_add(1);
            self.shared.cv_work.notify_all();
        }

        // Calling thread participates directly so small batches finish with minimal wake latency
        Self::run_job(&job);
        if job.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut st = self.shared.mu.lock().unwrap();
            st.job = None;
            self.shared.cv_done.notify_all();
        } else {
            let mut st = self.shared.mu.lock().unwrap();
            while st.job.is_some() {
                st = self.shared.cv_done.wait(st).unwrap();
            }
        }

        if let Some(err) = job.error.lock().unwrap().take() {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for ParallelPreadPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.shutdown = true;
            self.shared.cv_work.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-RAM-Bloat CP2 Engram Reader (`pread` + 512 KiB state_table)
// ---------------------------------------------------------------------------

struct LayerFile {
    file: Arc<File>,
    rows: u64,
    path: PathBuf,
}

/// Zero-mmap-bloat CP2 Engram table reader supporting parallel `pread` across NVMe queues
/// and sub-10us `f16`/`f32` trellis decoding.
pub struct Cp2EngramReader {
    pub state_table: Cp2StateTable,
    layers: HashMap<usize, LayerFile>,
    pool: Option<ParallelPreadPool>,
}

impl Cp2EngramReader {
    /// Open a packed CP2 Engram directory containing `engram_cp2_meta.json`, `cp2_tlut.bin`,
    /// and `engram_L{1,14}.cp2`.
    /// `pread_threads <= 1` runs inline `pread`; `pread_threads > 1` uses a persistent thread pool.
    pub fn open(packed_dir: &Path, pread_threads: usize) -> Result<Self, String> {
        let meta_path = packed_dir.join("engram_cp2_meta.json");
        let meta_text = fs::read_to_string(&meta_path)
            .map_err(|e| format!("failed to read '{}': {}", meta_path.display(), e))?;
        let meta = json::parse(&meta_text)?;
        if !meta.get("complete")?.as_bool()? {
            return Err(format!(
                "packed CP2 Engram metadata '{}' is marked incomplete",
                meta_path.display()
            ));
        }

        let tlut_name = meta.get("tlut_file")?.as_str()?;
        let tlut_path = packed_dir.join(tlut_name);
        let state_table = Cp2StateTable::load_tlut_bin(&tlut_path)?;

        let layers_obj = meta.get("layers")?.as_obj()?;
        let mut layer_specs = Vec::with_capacity(layers_obj.len());
        for (lkey, lval) in layers_obj {
            let lid: usize = lkey
                .parse()
                .map_err(|_| format!("invalid Engram layer key '{}'", lkey))?;
            let fname = lval.get("file")?.as_str()?;
            let rows = lval.get("rows")?.as_u64()?;
            layer_specs.push((lid, packed_dir.join(fname), rows));
        }

        Self::open_files(state_table, &layer_specs, pread_threads)
    }

    /// Open directly from an explicit `Cp2StateTable` and `(layer_id, path, num_rows)` list.
    pub fn open_files(
        state_table: Cp2StateTable,
        layer_specs: &[(usize, PathBuf, u64)],
        pread_threads: usize,
    ) -> Result<Self, String> {
        let mut layers = HashMap::with_capacity(layer_specs.len());
        for (lid, path, rows) in layer_specs {
            let file = File::open(path)
                .map_err(|e| format!("failed to open Engram layer {} '{}': {}", lid, path.display(), e))?;
            // Disable Linux 128 KiB sequential readahead: random 66-byte lookups otherwise cause
            // ~32x NVMe read amplification during long-prompt prefill!
            unsafe {
                let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
            }
            let actual_bytes = file
                .metadata()
                .map_err(|e| format!("stat '{}' failed: {}", path.display(), e))?
                .len();
            let expected_bytes = rows
                .checked_mul(CP2_ROW_BYTES as u64)
                .ok_or("Engram file size overflow")?;
            if actual_bytes != expected_bytes {
                return Err(format!(
                    "Engram layer {} '{}' size mismatch: {} != {} ({} rows * 66 B)",
                    lid,
                    path.display(),
                    actual_bytes,
                    expected_bytes,
                    rows
                ));
            }
            layers.insert(
                *lid,
                LayerFile {
                    file: Arc::new(file),
                    rows: *rows,
                    path: path.clone(),
                },
            );
        }

        let pool = if pread_threads > 1 {
            Some(ParallelPreadPool::new(pread_threads - 1))
        } else {
            None
        };
        Ok(Self {
            state_table,
            layers,
            pool,
        })
    }

    pub fn layer_rows(&self, layer_id: usize) -> Option<u64> {
        self.layers.get(&layer_id).map(|lf| lf.rows)
    }

    /// Fetch raw 66-byte packed CP2 records for `row_ids` into `dst` (`dst.len() == row_ids.len() * 66`).
    pub fn fetch_raw_rows_into(
        &self,
        layer_id: usize,
        row_ids: &[i64],
        dst: &mut [u8],
    ) -> Result<(), String> {
        let lf = self
            .layers
            .get(&layer_id)
            .ok_or_else(|| format!("Engram layer {} not loaded", layer_id))?;
        let expected = row_ids.len() * CP2_ROW_BYTES;
        if dst.len() != expected {
            return Err(format!(
                "fetch_raw_rows_into dst len {} != {}",
                dst.len(),
                expected
            ));
        }
        if row_ids.is_empty() {
            return Ok(());
        }

        if let (Some(pool), true) = (&self.pool, row_ids.len() >= 4) {
            return pool.fetch_rows(&lf.file, lf.rows, row_ids, dst);
        }

        for (i, &rid) in row_ids.iter().enumerate() {
            if rid < 0 || (rid as u64) >= lf.rows {
                return Err(format!(
                    "Engram row ID {} out of range [0, {}) for layer {} ({})",
                    rid,
                    lf.rows,
                    layer_id,
                    lf.path.display()
                ));
            }
            let off = (rid as u64) * (CP2_ROW_BYTES as u64);
            lf.file
                .read_exact_at(&mut dst[i * CP2_ROW_BYTES..(i + 1) * CP2_ROW_BYTES], off)
                .map_err(|e| format!("pread layer {} row {} failed: {}", layer_id, rid, e))?;
        }
        Ok(())
    }

    /// Fetch and decode CP2 rows into `out` (`f32`, len = `row_ids.len() * 256`).
    /// Automatically deduplicates large batches (`> 32` rows, e.g. prefill).
    pub fn fetch_rows_f32_into(
        &self,
        layer_id: usize,
        row_ids: &[i64],
        out: &mut [f32],
    ) -> Result<(), String> {
        let n = row_ids.len();
        if out.len() != n * CP2_D {
            return Err(format!(
                "fetch_rows_f32_into out len {} != {}",
                out.len(),
                n * CP2_D
            ));
        }
        if n == 0 {
            return Ok(());
        }

        if n > 32 {
            let mut uniq = Vec::with_capacity(n);
            let mut inv = Vec::with_capacity(n);
            let mut map: HashMap<i64, usize> = HashMap::with_capacity(n);
            for &rid in row_ids {
                let u = match map.get(&rid) {
                    Some(&idx) => idx,
                    None => {
                        let idx = uniq.len();
                        uniq.push(rid);
                        map.insert(rid, idx);
                        idx
                    }
                };
                inv.push(u);
            }
            let mut raw = vec![0u8; uniq.len() * CP2_ROW_BYTES];
            self.fetch_raw_rows_into(layer_id, &uniq, &mut raw)?;
            let mut dec = vec![0.0f32; uniq.len() * CP2_D];
            self.state_table.decode_rows_f32(&raw, &mut dec)?;
            for (i, &u) in inv.iter().enumerate() {
                out[i * CP2_D..(i + 1) * CP2_D]
                    .copy_from_slice(&dec[u * CP2_D..(u + 1) * CP2_D]);
            }
            return Ok(());
        }

        // Fast zero-heap path for single-token decode (24 rows = 1584 bytes on stack!)
        let mut stack_raw = [0u8; 32 * CP2_ROW_BYTES];
        let raw = &mut stack_raw[..n * CP2_ROW_BYTES];
        self.fetch_raw_rows_into(layer_id, row_ids, raw)?;
        self.state_table.decode_rows_f32(raw, out)
    }

    /// Fetch and decode CP2 rows directly into `out` (`f16` bits as `u16`, len = `row_ids.len() * 256`).
    /// For single-token decode (24 rows -> `f16[6144]`), uses a stack raw buffer with zero heap allocs.
    pub fn fetch_rows_f16_into(
        &self,
        layer_id: usize,
        row_ids: &[i64],
        out: &mut [u16],
    ) -> Result<(), String> {
        let n = row_ids.len();
        if out.len() != n * CP2_D {
            return Err(format!(
                "fetch_rows_f16_into out len {} != {}",
                out.len(),
                n * CP2_D
            ));
        }
        if n == 0 {
            return Ok(());
        }

        if n > 32 {
            let mut uniq = Vec::with_capacity(n);
            let mut inv = Vec::with_capacity(n);
            let mut map: HashMap<i64, usize> = HashMap::with_capacity(n);
            for &rid in row_ids {
                let u = match map.get(&rid) {
                    Some(&idx) => idx,
                    None => {
                        let idx = uniq.len();
                        uniq.push(rid);
                        map.insert(rid, idx);
                        idx
                    }
                };
                inv.push(u);
            }
            let mut raw = vec![0u8; uniq.len() * CP2_ROW_BYTES];
            self.fetch_raw_rows_into(layer_id, &uniq, &mut raw)?;
            let mut dec = vec![0u16; uniq.len() * CP2_D];
            self.state_table.decode_rows_f16(&raw, &mut dec)?;
            for (i, &u) in inv.iter().enumerate() {
                out[i * CP2_D..(i + 1) * CP2_D]
                    .copy_from_slice(&dec[u * CP2_D..(u + 1) * CP2_D]);
            }
            return Ok(());
        }

        let mut stack_raw = [0u8; 32 * CP2_ROW_BYTES];
        let raw = &mut stack_raw[..n * CP2_ROW_BYTES];
        self.fetch_raw_rows_into(layer_id, row_ids, raw)?;
        self.state_table.decode_rows_f16(raw, out)
    }

    pub fn fetch_rows_f32(&self, layer_id: usize, row_ids: &[i64]) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; row_ids.len() * CP2_D];
        self.fetch_rows_f32_into(layer_id, row_ids, &mut out)?;
        Ok(out)
    }

    pub fn fetch_rows_f16(&self, layer_id: usize, row_ids: &[i64]) -> Result<Vec<u16>, String> {
        let mut out = vec![0u16; row_ids.len() * CP2_D];
        self.fetch_rows_f16_into(layer_id, row_ids, &mut out)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (including Python `engram_cp2.py` parity!)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "dsv41_engram_{}_{}_{}",
            tag,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn find_numpy_python() -> Option<PathBuf> {
        for cand in ["python3"] {
            if let Ok(out) = Command::new(cand).args(["-c", "import numpy"]).output() {
                if out.status.success() {
                    return Some(PathBuf::from(cand));
                }
            }
        }
        if let Ok(entries) = fs::read_dir("/nix/store") {
            let mut envs: Vec<PathBuf> = entries
                .flatten()
                .filter_map(|e| {
                    let s = e.file_name().to_string_lossy().into_owned();
                    if s.contains("python3-3.") && s.ends_with("-env") {
                        let p = e.path().join("bin/python3");
                        if p.is_file() {
                            return Some(p);
                        }
                    }
                    None
                })
                .collect();
            envs.sort();
            for p in envs {
                if let Ok(out) = Command::new(&p).args(["-c", "import numpy"]).output() {
                    if out.status.success() {
                        return Some(p);
                    }
                }
            }
        }
        None
    }

    #[test]
    fn test_default_layout_primes_and_multipliers_exact() {
        let layout = EngramLayout::default_dsv41();
        assert_eq!(layout.layer_ids, vec![1, 14]);
        assert_eq!(layout.num_embeddings, vec![384_006_168, 384_016_682]);
        assert_eq!(layout.n_hash_cols(), 24);
        assert_eq!(
            layout.primes[0][0],
            vec![
                16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183
            ]
        );
        assert_eq!(
            layout.primes[1][2],
            vec![
                16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889
            ]
        );

        let mults = compute_hash_multipliers(
            &DEFAULT_LAYER_IDS,
            DEFAULT_MAX_NGRAM_SIZE,
            DEFAULT_COMPRESSED_VOCAB_SIZE,
        );
        assert_eq!(
            mults,
            vec![
                vec![
                    76632096046245i64,
                    4839876093313,
                    35959672319349,
                    73987337458391
                ],
                vec![
                    67716810739261i64,
                    51510806800915,
                    30921347202721,
                    82619226485591
                ],
            ]
        );
    }

    #[test]
    fn test_token_map_roundtrip_and_prefill_vs_decode_hash_parity() {
        let dir = temp_dir("tmap_hash");
        let tmap_path = dir.join("engram_token_map.bin");
        let vocab = 256usize;
        let comp_vocab = 193usize;
        let map_vec: Vec<i32> = (0..vocab).map(|i| ((i * 7 + 3) % comp_vocab) as i32).collect();
        let tm = EngramTokenMap::from_vec(map_vec.clone(), comp_vocab, DEFAULT_PAD_TOKEN_ID);
        tm.save(&tmap_path).unwrap();

        let loaded = EngramTokenMap::load(&tmap_path).unwrap();
        assert_eq!(loaded.vocab_size, vocab);
        assert_eq!(loaded.compressed_vocab_size, comp_vocab);
        assert_eq!(loaded.pad_token_id, DEFAULT_PAD_TOKEN_ID);
        assert_eq!(loaded.token_map, map_vec);

        let layout = EngramLayout::default_dsv41();
        let mut st_full = NgramHashState::new(&loaded, layout.clone(), 4, 64).unwrap();
        let mut st_inc = NgramHashState::new(&loaded, layout.clone(), 4, 64).unwrap();

        let seq: Vec<i32> = vec![10, 42, 7, 99, 128, 3, 200, 15, 16, 17];
        let mask: Vec<bool> = vec![true, true, true, false, false, true, true, true, true, true];
        let full_out = st_full.forward(&seq, 1, seq.len(), 0, Some(&mask)).unwrap();

        // Prefill first 4 tokens, then decode 1-by-1 with `hash_single_token`
        let p0 = st_inc.forward(&seq[..4], 1, 4, 0, Some(&mask[..4])).unwrap();
        let stride = layout.n_layers() * layout.n_hash_cols();
        assert_eq!(&p0[..], &full_out[..4 * stride]);

        for pos in 4..seq.len() {
            let single = st_inc.hash_single_token(seq[pos], pos, 0, mask[pos]).unwrap();
            assert_eq!(
                single.as_slice(),
                &full_out[pos * stride..(pos + 1) * stride],
                "prefill/decode mismatch at pos {}",
                pos
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bit_exact_parity_against_python_engram_cp2() {
        let py_script_dir = Path::new("/home/maan2003/src/neon/dsv41-tg");
        let py_bin = find_numpy_python().expect("Python with NumPy required for parity test");
        assert!(
            py_script_dir.join("engram_cp2.py").is_file(),
            "missing reference engram_cp2.py"
        );

        let dir = temp_dir("py_parity");
        let gen_py = r#"
import json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1])
out_dir = Path(sys.argv[2])
import engram_cp2 as ec

rng = np.random.default_rng(20261224)

# 1. Token map binary (small vocab=512, comp_vocab=331, pad_id=2)
vocab_size = 512
comp_vocab = 331
tmap = rng.integers(0, comp_vocab, size=(vocab_size,), dtype=np.int32)
ec.save_token_map(out_dir / "engram_token_map.bin", tmap, comp_vocab, pad_id=2)

# 2. NgramHashState test vector (B=2, L=9, with DEAD image token mask)
layout = ec.EngramLayout.default()
hs = ec.NgramHashState(tmap, comp_vocab, layout=layout, pad_token_id=2)
input_ids = rng.integers(0, vocab_size, size=(2, 9), dtype=np.int64)
mask = np.array([
    [True, True, True, False, False, True, True, True, True],
    [False, True, True, True, True, False, True, True, True],
], dtype=np.bool_)
hashes = hs.forward(input_ids, 0, token_mask=mask)  # (2, 9, 2, 24) int64
hashes.astype("<i8").tofile(out_dir / "ref_hashes.bin")
input_ids.astype("<i4").tofile(out_dir / "ref_input_ids.bin")
mask.astype(np.uint8).tofile(out_dir / "ref_mask.bin")

# 3. Synthetic packed CP2 Engram directory (engram_cp2_meta.json, cp2_tlut.bin, engram_L1.cp2, engram_L14.cp2)
tlut = rng.standard_normal((512, 2)).astype(np.float32) * ec.TLUT_STD
tlut.astype("<f4").tofile(out_dir / "cp2_tlut.bin")
stbl = ec.state_table(tlut)

n_rows_l1 = 128
n_rows_l14 = 96
for lid, nrows in ((1, n_rows_l1), (14, n_rows_l14)):
    codes = rng.integers(0, 65536, size=(nrows, 32), dtype=np.uint16)
    # Include edge-case bf16 scales (0, -0, negative, subnormal, normal)
    scales = rng.integers(0x3C00, 0x4100, size=(nrows,), dtype=np.uint16)
    scales[0] = 0x0000
    scales[1] = 0x8000
    scales[2] = 0xBF80  # -1.0
    scales[3] = 0x0001  # smallest positive subnormal bf16
    raw = np.empty((nrows, 66), dtype=np.uint8)
    raw[:, :64] = codes.view(np.uint8)
    raw[:, 64:] = scales.view(np.uint8).reshape(nrows, 2)
    raw.tofile(out_dir / f"engram_L{lid}.cp2")

meta = {
    "version": 1,
    "complete": True,
    "tlut_file": "cp2_tlut.bin",
    "layers": {
        "1": {"layer_id": 1, "file": "engram_L1.cp2", "rows": n_rows_l1},
        "14": {"layer_id": 14, "file": "engram_L14.cp2", "rows": n_rows_l14},
    },
}
(out_dir / "engram_cp2_meta.json").write_text(json.dumps(meta))

# Reference decode of 24 rows from L1 (including edge-case rows 0..3) and 40 rows (with duplicates) from L14
q1 = np.array([0, 1, 2, 3, 7, 15, 31, 63, 127, 64, 5, 19, 44, 88, 99, 100, 12, 24, 36, 48, 60, 72, 84, 96], dtype=np.int64)
q14 = np.array([(i * 13) % n_rows_l14 for i in range(40)], dtype=np.int64)
q1.astype("<i8").tofile(out_dir / "q1.bin")
q14.astype("<i8").tofile(out_dir / "q14.bin")

with ec.CP2EngramReader(out_dir) as rdr:
    f32_1 = rdr.fetch_rows(1, q1, dtype=np.float32)
    f16_1 = rdr.fetch_rows(1, q1, dtype=np.float16)
    f32_14 = rdr.fetch_rows(14, q14, dtype=np.float32, deduplicate=True)
    f16_14 = rdr.fetch_rows(14, q14, dtype=np.float16, deduplicate=True)

f32_1.astype("<f4").tofile(out_dir / "ref_f32_1.bin")
f16_1.view("<u2").tofile(out_dir / "ref_f16_1.bin")
f32_14.astype("<f4").tofile(out_dir / "ref_f32_14.bin")
f16_14.view("<u2").tofile(out_dir / "ref_f16_14.bin")
"#;

        let out = Command::new(&py_bin)
            .args(["-c", gen_py])
            .arg(py_script_dir)
            .arg(&dir)
            .output()
            .expect("failed to run python parity generator");
        assert!(
            out.status.success(),
            "python parity script failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        // 1. Verify NgramHashState bit-exact vs Python
        let mut hs = NgramHashState::from_token_map_file(
            &dir.join("engram_token_map.bin"),
            None,
            4,
            32,
        )
        .unwrap();
        let ids_raw = fs::read(dir.join("ref_input_ids.bin")).unwrap();
        let input_ids: Vec<i32> = ids_raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mask_raw = fs::read(dir.join("ref_mask.bin")).unwrap();
        let mask: Vec<bool> = mask_raw.iter().map(|&b| b != 0).collect();
        let ref_hashes_raw = fs::read(dir.join("ref_hashes.bin")).unwrap();
        let ref_hashes: Vec<i64> = ref_hashes_raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let got_hashes = hs.forward(&input_ids, 2, 9, 0, Some(&mask)).unwrap();
        assert_eq!(got_hashes, ref_hashes, "NgramHashState mismatch vs Python engram_cp2.py!");

        // 2. Verify Cp2EngramReader bit-exact (both inline and parallel pread pool!)
        let q1: Vec<i64> = fs::read(dir.join("q1.bin"))
            .unwrap()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let q14: Vec<i64> = fs::read(dir.join("q14.bin"))
            .unwrap()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ref_f32_1: Vec<u32> = fs::read(dir.join("ref_f32_1.bin"))
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ref_f16_1: Vec<u16> = fs::read(dir.join("ref_f16_1.bin"))
            .unwrap()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ref_f32_14: Vec<u32> = fs::read(dir.join("ref_f32_14.bin"))
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ref_f16_14: Vec<u16> = fs::read(dir.join("ref_f16_14.bin"))
            .unwrap()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();

        for n_threads in [1usize, 4] {
            let reader = Cp2EngramReader::open(&dir, n_threads).unwrap();
            assert_eq!(reader.layer_rows(1), Some(128));
            assert_eq!(reader.layer_rows(14), Some(96));

            let got_f32_1: Vec<u32> = reader
                .fetch_rows_f32(1, &q1)
                .unwrap()
                .into_iter()
                .map(|x| x.to_bits())
                .collect();
            let got_f16_1 = reader.fetch_rows_f16(1, &q1).unwrap();
            let got_f32_14: Vec<u32> = reader
                .fetch_rows_f32(14, &q14)
                .unwrap()
                .into_iter()
                .map(|x| x.to_bits())
                .collect();
            let got_f16_14 = reader.fetch_rows_f16(14, &q14).unwrap();

            assert_eq!(got_f32_1, ref_f32_1, "L1 f32 bit mismatch (threads={})", n_threads);
            assert_eq!(got_f16_1, ref_f16_1, "L1 f16 bit mismatch (threads={})", n_threads);
            assert_eq!(got_f32_14, ref_f32_14, "L14 f32 bit mismatch (threads={})", n_threads);
            assert_eq!(got_f16_14, ref_f16_14, "L14 f16 bit mismatch (threads={})", n_threads);
        }

        // 3. Verify scalar fallback matches AVX2+F16C bit-for-bit AND check 24-row decode latency
        let reader = Cp2EngramReader::open(&dir, 1).unwrap();
        let mut raw_24 = vec![0u8; 24 * CP2_ROW_BYTES];
        reader.fetch_raw_rows_into(1, &q1, &mut raw_24).unwrap();
        let mut out_f16 = vec![0u16; 24 * CP2_D];
        let mut out_f16_scalar = vec![0u16; 24 * CP2_D];
        for i in 0..24 {
            reader.state_table.decode_row_f16_scalar(
                &raw_24[i * CP2_ROW_BYTES..(i + 1) * CP2_ROW_BYTES],
                &mut out_f16_scalar[i * CP2_D..(i + 1) * CP2_D],
            );
        }
        let t0 = Instant::now();
        let iters = 200;
        for _ in 0..iters {
            reader.state_table.decode_rows_f16(&raw_24, &mut out_f16).unwrap();
        }
        let us_per_24 = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        assert_eq!(out_f16, ref_f16_1);
        assert_eq!(out_f16_scalar, ref_f16_1);
        eprintln!("[engram test] cp2_decode_rows_f16(24 rows -> f16[6144]): {:.2} us/call", us_per_24);

        let _ = fs::remove_dir_all(&dir);
    }
}
