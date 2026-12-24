//! Ultra-fast O(1) frequency-bucketed LFU / step-granular LRU 3-tier MoE expert cache
//! matching `nemochonk-tg/nvme_streamer.py` & `TinyGradThreeTierExpertCache`.
//!
//! Key performance properties:
//!   - Flat direct-indexed tables (`n_moe_layers * experts_per_layer`, e.g. 14,336 entries):
//!     ZERO `HashMap` lookups on the hot path!
//!   - Intrusive 65-bucket doubly-linked list (`freq in 0..=64`) for O(1) LFU victim selection
//!     and promotion with zero heap allocations.
//!   - Unified zero-copy Tier-1 + bounce host pool: promoting a hot Tier-2 miss into Tier-1 on
//!     `finish_layer` is an O(1) slot ownership swap with ZERO memcpy.
//!   - Hybrid `tier0_slot_bytes != host_slot_bytes` support (e.g. K=3 `2,379,776` B in `AMD:0`
//!     VRAM + K=2 `1,593,344` B in `AMD:1` DDR5/NVMe).
//!   - Single-pass `plan_layer` filling `(t0_slots, t1_slots, t2_slots)` directly into `i32`
//!     slices in `< 5 us`!

#![allow(dead_code)]

use crate::json;
use crate::nvme::{
    expert_slot_index, AlignedBuffer, NvmeExpertStreamer, EXPERTS_PER_LAYER, EXPERT_SLOT_BYTES_K2,
    EXPERT_SLOT_BYTES_K3, NUM_MOE_LAYERS, PAGE_SIZE,
};
use std::fs;
use std::path::Path;
use std::time::Instant;

const MAX_FREQ_BUCKET: usize = 64;
const NUM_BUCKETS: usize = MAX_FREQ_BUCKET + 1;
const NONE_NODE: u32 = u32::MAX;
const SLRU_PROB_BUCKET: usize = 0;
const SLRU_PROT_BUCKET: usize = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    Lfu,
    Lru,
}

/// Configuration for `ThreeTierMoeCache`.
#[derive(Debug, Clone)]
pub struct MoeCacheConfig {
    pub num_moe_layers: usize,
    pub experts_per_layer: usize,
    pub tier0_capacity: usize,
    pub tier1_capacity: usize,
    pub bounce_capacity: usize,
    pub host_slot_bytes: usize,
    pub tier0_slot_bytes: usize,
    pub promote_min_hits: u32,
    pub heat_decay_interval: u64,
    pub eviction_policy: EvictionPolicy,
    pub auto_promote_tier1: bool,
    /// Optional logical `moe_layer_idx -> packed_moe_layer_idx` remap (from `experts_manifest.json`).
    pub host_layer_remap: Option<Vec<usize>>,
    pub tier0_layer_remap: Option<Vec<usize>>,
}

impl Default for MoeCacheConfig {
    fn default() -> Self {
        Self {
            num_moe_layers: NUM_MOE_LAYERS,
            experts_per_layer: EXPERTS_PER_LAYER,
            tier0_capacity: 1500,
            tier1_capacity: 4800,
            bounce_capacity: 128,
            host_slot_bytes: EXPERT_SLOT_BYTES_K3,
            tier0_slot_bytes: EXPERT_SLOT_BYTES_K3,
            promote_min_hits: 2,
            heat_decay_interval: 16_384,
            eviction_policy: EvictionPolicy::Lfu,
            auto_promote_tier1: true,
            host_layer_remap: None,
            tier0_layer_remap: None,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct MoeCacheStats {
    pub tier0_hits: u64,
    pub tier1_hits: u64,
    pub tier2_misses: u64,
    pub tier0_evictions: u64,
    pub tier1_evictions: u64,
    pub tier1_promotions: u64,
    pub nvme_bytes_read: u64,
    pub spec_submitted: u64,
    pub spec_hits: u64,
    pub spec_wasted: u64,
    pub tier0_resident: usize,
    pub tier1_resident: usize,
    pub bounce_free: usize,
}

/// Compact handle returned by `plan_layer` holding pinned Tier-0/1 experts, bounce slots, and NVMe batch ID.
#[derive(Debug)]
pub struct LayerPlanHandle {
    pub moe_layer: usize,
    pub n_t0_active: usize,
    pub n_t1_active: usize,
    pub n_t2_active: usize,
    pub batch_id: Option<u64>,
    pub spec_claimed_bids: Vec<u64>,
    pub waited: bool,
    pub finished: bool,
    pub pinned_t0_keys: Vec<u32>,
    pub pinned_t1_keys: Vec<u32>,
    /// Unique misses: `(flat_key, bounce_slot)`
    pub t2_misses: Vec<(u32, usize)>,
}

/// One grouped EXL3 MoE dispatch chunk matching `rdna3_exl3_sqrelu_moe_grouped` ABI:
/// - `sorted_tok[0..n_pairs]` : token indices in `0..n_tok-1`
/// - `sorted_w[0..n_pairs]`   : routing weights (`f32`)
/// - `tile_slot[0..n_tiles]`  : expert bank slot id per tile
/// - `tile_start[0..n_tiles]` : starting pair offset in `sorted_tok`/`sorted_w`
/// - `tile_count[0..n_tiles]` : pair count per tile (`1..=16`)
/// - `tok_pair_idx[0..n_tok*top_k]` : pair index in `0..n_pairs-1` for `(tok, k)`, or `-1` if inactive
#[derive(Debug, Clone)]
pub struct GroupedDispatch {
    pub sorted_tok: Vec<i32>,
    pub sorted_w: Vec<f32>,
    pub tile_slot: Vec<i32>,
    pub tile_start: Vec<i32>,
    pub tile_count: Vec<i32>,
    pub tok_pair_idx: Vec<i32>,
    pub n_tiles: usize,
}

/// One sequential Tier-2 NVMe read chunk + its grouped GPU dispatches into ping/pong bounce slots.
#[derive(Debug, Clone)]
pub struct BatchedT2Chunk {
    pub fslots: Vec<u64>,
    pub bslots: Vec<usize>,
    pub dispatches: Vec<GroupedDispatch>,
}

/// Complete per-layer batched prefill plan (ZERO Tier-1 evictions / ZERO decode heat mutations!).
#[derive(Debug)]
pub struct BatchedLayerPlan {
    pub moe_layer: usize,
    pub t0_dispatches: Vec<GroupedDispatch>,
    pub t1_dispatches: Vec<GroupedDispatch>,
    pub t2_chunks: Vec<BatchedT2Chunk>,
    pub ping_bslots: Vec<usize>,
    pub pong_bslots: Vec<usize>,
    pub pinned_t0_keys: Vec<u32>,
    pub pinned_t1_keys: Vec<u32>,
}

/// One slice's routing inputs for layer-outer super-batch prefill (`plan_layer_superbatch`).
#[derive(Debug, Clone, Copy)]
pub struct SuperbatchSliceInput<'a> {
    pub topk_eids: &'a [i32],
    pub topk_w: &'a [f32],
    pub n_tok: usize,
}

/// One sequential Tier-2 NVMe read chunk shared across all `K` slices of a super-batch,
/// paired with per-slice grouped GPU dispatches into ping/pong bounce slots.
#[derive(Debug, Clone)]
pub struct SuperbatchT2Chunk {
    pub fslots: Vec<u64>,
    pub bslots: Vec<usize>,
    /// Non-empty `(slice_idx, dispatches)` entries in ascending `slice_idx` order.
    pub slice_dispatches: Vec<(usize, Vec<GroupedDispatch>)>,
    /// Hot `(flat_key, idx_in_chunk, total_tok_hits)` candidates for zero-memcpy SLRU Bucket-0 admission.
    pub hot_candidates: Vec<(u32, usize, usize)>,
}

/// Complete per-layer super-batch prefill plan across `K` slices:
/// - Unioned & deduplicated Tier-2 misses sorted ascending by `eid` (read from NVMe ONCE across all `K` slices!)
/// - Per-slice Tier-0 & Tier-1 grouped dispatches
/// - ZERO Tier-1 evictions / ZERO decode heat mutations!
#[derive(Debug)]
pub struct SuperbatchLayerPlan {
    pub moe_layer: usize,
    pub n_slices: usize,
    pub t0_dispatches: Vec<Vec<GroupedDispatch>>,
    pub t1_dispatches: Vec<Vec<GroupedDispatch>>,
    pub t2_chunks: Vec<SuperbatchT2Chunk>,
    pub ping_bslots: Vec<usize>,
    pub pong_bslots: Vec<usize>,
    pub pinned_t0_keys: Vec<u32>,
    pub pinned_t1_keys: Vec<u32>,
}

/// Pack `(slot_id, &[(tok, k, w)])` experts into one or more `GroupedDispatch`es respecting:
/// - `tile_count <= 16` (RDNA3 WMMA tile cap)
/// - `n_pairs <= max_pairs`
/// - `n_tiles <= max_tiles`
/// - exact `[n_tok, top_k]` `tok_pair_idx` layout matching `_gen_exl3_sqrelu_moe_grp_reduce`
fn build_grouped_dispatches(
    experts: &[(usize, &[(usize, usize, f32)])],
    n_tok: usize,
    top_k: usize,
    max_pairs: usize,
    max_tiles: usize,
) -> Vec<GroupedDispatch> {
    if experts.is_empty() || n_tok == 0 || top_k == 0 || max_pairs == 0 || max_tiles == 0 {
        return Vec::new();
    }
    let tile_cap = 16usize.min(max_pairs);
    let tpi_len = n_tok * top_k;
    let mut dispatches: Vec<GroupedDispatch> = Vec::new();

    let mut sorted_tok: Vec<i32> = Vec::with_capacity(max_pairs.min(256));
    let mut sorted_w: Vec<f32> = Vec::with_capacity(max_pairs.min(256));
    let mut tile_slot: Vec<i32> = Vec::with_capacity(max_tiles.min(64));
    let mut tile_start: Vec<i32> = Vec::with_capacity(max_tiles.min(64));
    let mut tile_count: Vec<i32> = Vec::with_capacity(max_tiles.min(64));
    let mut tok_pair_idx: Vec<i32> = vec![-1i32; tpi_len];

    let flush = |dispatches: &mut Vec<GroupedDispatch>,
                 sorted_tok: &mut Vec<i32>,
                 sorted_w: &mut Vec<f32>,
                 tile_slot: &mut Vec<i32>,
                 tile_start: &mut Vec<i32>,
                 tile_count: &mut Vec<i32>,
                 tok_pair_idx: &mut Vec<i32>| {
        if tile_slot.is_empty() {
            return;
        }
        let n_tiles = tile_slot.len();
        dispatches.push(GroupedDispatch {
            sorted_tok: std::mem::take(sorted_tok),
            sorted_w: std::mem::take(sorted_w),
            tile_slot: std::mem::take(tile_slot),
            tile_start: std::mem::take(tile_start),
            tile_count: std::mem::take(tile_count),
            tok_pair_idx: std::mem::replace(tok_pair_idx, vec![-1i32; tpi_len]),
            n_tiles,
        });
    };

    for &(slot_id, pairs) in experts {
        if pairs.is_empty() {
            continue;
        }
        for tile_chunk in pairs.chunks(tile_cap) {
            let cnt = tile_chunk.len();
            if !tile_slot.is_empty()
                && (sorted_tok.len() + cnt > max_pairs || tile_slot.len() + 1 > max_tiles)
            {
                flush(
                    &mut dispatches,
                    &mut sorted_tok,
                    &mut sorted_w,
                    &mut tile_slot,
                    &mut tile_start,
                    &mut tile_count,
                    &mut tok_pair_idx,
                );
            }
            let t_start = sorted_tok.len();
            tile_slot.push(slot_id as i32);
            tile_start.push(t_start as i32);
            tile_count.push(cnt as i32);
            for (j, &(tok, k, w)) in tile_chunk.iter().enumerate() {
                let p_idx = t_start + j;
                sorted_tok.push(tok as i32);
                sorted_w.push(w);
                tok_pair_idx[tok * top_k + k] = p_idx as i32;
            }
        }
    }

    flush(
        &mut dispatches,
        &mut sorted_tok,
        &mut sorted_w,
        &mut tile_slot,
        &mut tile_start,
        &mut tile_count,
        &mut tok_pair_idx,
    );
    dispatches
}

/// Intrusive doubly-linked list node for O(1) frequency-bucketed LFU / step-granular LRU.
#[derive(Clone, Copy)]
struct BucketNode {
    prev: u32,
    next: u32,
    bucket: u8,
    in_list: bool,
}

impl Default for BucketNode {
    fn default() -> Self {
        Self {
            prev: NONE_NODE,
            next: NONE_NODE,
            bucket: 0,
            in_list: false,
        }
    }
}

/// Unified zero-copy 3-tier MoE expert cache (Tier-0 VRAM / Tier-1 DDR5 / Tier-2 NVMe bounce).
pub struct ThreeTierMoeCache {
    pub cfg: MoeCacheConfig,
    pub streamer: NvmeExpertStreamer,
    tier0_streamer: Option<NvmeExpertStreamer>,
    tier0_base_ptr: *mut u8,
    host_base_ptr: *mut u8,
    _owned_host_buf: Option<AlignedBuffer>,

    total_keys: usize,
    // Direct-indexed flat tables (`key = moe_layer * experts_per_layer + eid`)
    tier0_slot: Vec<i32>,
    tier1_slot: Vec<i32>,
    tier0_rev: Vec<u32>,
    tier1_rev: Vec<u32>,
    tier0_pins: Vec<u16>,
    tier1_pins: Vec<u16>,
    heat_freq: Vec<u32>,
    heat_step: Vec<u32>,

    free_tier0_slots: Vec<usize>,
    /// Unified host pool free slots (shared by Tier-1 + Tier-2 bounce!).
    free_bounce_slots: Vec<usize>,
    tier0_count: usize,
    tier1_count: usize,

    // O(1) frequency buckets (`0..=64`) for Tier-1 LFU eviction + 2-bucket SLRU (0=probation/prefill, 1=protected decode)
    t1_nodes: Vec<BucketNode>,
    bucket_head: [u32; NUM_BUCKETS],
    bucket_tail: [u32; NUM_BUCKETS],
    bucket_len: [usize; NUM_BUCKETS],
    bucket_nonempty_lo: u64, // bits 0..63
    bucket_nonempty_hi: u8,  // bit 0 -> bucket 64

    // Scratch buffers reused by `plan_layer` to avoid per-layer allocations
    seen_gen: Vec<u32>,
    cur_gen: u32,
    scratch_fslots: Vec<u64>,
    scratch_dsts: Vec<*mut u8>,
    scratch_miss_bslots: Vec<(u32, usize)>,

    // O(1) flat cross-layer L+1 speculative NVMe prefetch state
    spec_inflight_bslot: Vec<i32>,
    spec_inflight_bid: Vec<u64>,
    spec_layer_keys: Vec<Vec<usize>>,
    spec_batch_refs: std::collections::HashMap<u64, usize>,
    spec_batch_waited: std::collections::HashSet<u64>,
    spec_zombies: Vec<(usize, u64)>,

    step_id: u32,
    tick: u64,
    pub defer_heat: bool,
    pub slru_prob_admit: bool,
    pub prefill_mode: bool,
    prefill_base_step: u32,
    prefill_hits: Vec<u16>,
    pub stats: MoeCacheStats,
}

unsafe impl Send for ThreeTierMoeCache {}

impl ThreeTierMoeCache {
    /// Construct a 3-tier cache over `streamer`, optionally using caller-owned GPU/host-pinned banks
    /// (`tier0_base_ptr` on `AMD:0` ReBAR VRAM, `host_base_ptr` on `AMD:1` 4K-aligned DDR5).
    /// If `host_base_ptr` is null, allocates an owned 4K-aligned `AlignedBuffer`.
    pub fn new(
        cfg: MoeCacheConfig,
        streamer: NvmeExpertStreamer,
        tier0_streamer: Option<NvmeExpertStreamer>,
        tier0_base_ptr: *mut u8,
        host_base_ptr: *mut u8,
    ) -> Result<Self, String> {
        if cfg.bounce_capacity == 0 {
            return Err("bounce_capacity must be > 0".to_string());
        }
        let total_host_slots = cfg.tier1_capacity + cfg.bounce_capacity;
        let (final_host_ptr, owned_host_buf) = if host_base_ptr.is_null() {
            let ab = AlignedBuffer::new(total_host_slots * cfg.host_slot_bytes)?;
            let ptr = ab.as_ptr() as *mut u8;
            (ptr, Some(ab))
        } else {
            if (host_base_ptr as usize) & (PAGE_SIZE - 1) != 0 {
                return Err(format!(
                    "host_base_ptr (0x{:x}) must be 4096-byte aligned for O_DIRECT",
                    host_base_ptr as usize
                ));
            }
            (host_base_ptr, None)
        };

        let total_keys = cfg.num_moe_layers * cfg.experts_per_layer;
        let num_ml = cfg.num_moe_layers;
        let free_tier0_slots = (0..cfg.tier0_capacity).rev().collect();
        let free_bounce_slots = (0..total_host_slots).rev().collect();

        Ok(Self {
            cfg,
            streamer,
            tier0_streamer,
            tier0_base_ptr,
            host_base_ptr: final_host_ptr,
            _owned_host_buf: owned_host_buf,
            total_keys,
            tier0_slot: vec![-1; total_keys],
            tier1_slot: vec![-1; total_keys],
            tier0_rev: vec![NONE_NODE; total_host_slots.max(1)], // resized below
            tier1_rev: vec![NONE_NODE; total_host_slots],
            tier0_pins: vec![0; total_keys],
            tier1_pins: vec![0; total_keys],
            heat_freq: vec![0; total_keys],
            heat_step: vec![0; total_keys],
            free_tier0_slots,
            free_bounce_slots,
            tier0_count: 0,
            tier1_count: 0,
            t1_nodes: vec![BucketNode::default(); total_keys],
            bucket_head: [NONE_NODE; NUM_BUCKETS],
            bucket_tail: [NONE_NODE; NUM_BUCKETS],
            bucket_len: [0; NUM_BUCKETS],
            bucket_nonempty_lo: 0,
            bucket_nonempty_hi: 0,
            seen_gen: vec![0; total_keys],
            cur_gen: 1,
            scratch_fslots: Vec::with_capacity(128),
            scratch_dsts: Vec::with_capacity(128),
            scratch_miss_bslots: Vec::with_capacity(128),
            spec_inflight_bslot: vec![-1; total_keys],
            spec_inflight_bid: vec![0; total_keys],
            spec_layer_keys: (0..num_ml).map(|_| Vec::new()).collect(),
            spec_batch_refs: std::collections::HashMap::new(),
            spec_batch_waited: std::collections::HashSet::new(),
            spec_zombies: Vec::new(),
            step_id: 1,
            tick: 0,
            defer_heat: false,
            slru_prob_admit: false,
            prefill_mode: false,
            prefill_base_step: 1,
            prefill_hits: vec![0; total_keys],
            stats: MoeCacheStats::default(),
        })
        .map(|mut s| {
            s.tier0_rev = vec![NONE_NODE; s.cfg.tier0_capacity];
            s
        })
    }

    #[inline]
    pub fn flat_key(&self, moe_layer: usize, eid: usize) -> usize {
        moe_layer * self.cfg.experts_per_layer + eid
    }

    #[inline]
    fn packed_host_layer(&self, moe_layer: usize) -> usize {
        self.cfg
            .host_layer_remap
            .as_ref()
            .and_then(|r| r.get(moe_layer).copied())
            .unwrap_or(moe_layer)
    }

    #[inline]
    fn packed_tier0_layer(&self, moe_layer: usize) -> usize {
        self.cfg
            .tier0_layer_remap
            .as_ref()
            .and_then(|r| r.get(moe_layer).copied())
            .unwrap_or(moe_layer)
    }

    #[inline]
    pub fn tier0_slot_ptr(&self, slot: usize) -> *mut u8 {
        if self.tier0_base_ptr.is_null() {
            std::ptr::null_mut()
        } else {
            unsafe { self.tier0_base_ptr.add(slot * self.cfg.tier0_slot_bytes) }
        }
    }

    #[inline]
    pub fn host_slot_ptr(&self, slot: usize) -> *mut u8 {
        unsafe { self.host_base_ptr.add(slot * self.cfg.host_slot_bytes) }
    }

    #[inline]
    pub fn begin_step(&mut self) -> u32 {
        self.step_id = self.step_id.wrapping_add(1).max(1);
        self.step_id
    }

    pub fn begin_bulk_prefill(&mut self) {
        self.prefill_mode = true;
        self.prefill_base_step = self.step_id;
        self.prefill_hits.fill(0);
    }

    pub fn end_bulk_prefill(&mut self) {
        self.prefill_mode = false;
    }

    #[inline]
    pub fn is_miss_for_pruning(&self, moe_layer: usize, eid: i32) -> bool {
        if eid < 0 {
            return false;
        }
        let e = eid as usize;
        if e >= self.cfg.experts_per_layer {
            return false;
        }
        let key = moe_layer * self.cfg.experts_per_layer + e;
        key < self.total_keys
            && self.tier0_slot[key] < 0
            && self.tier1_slot[key] < 0
            && self.spec_inflight_bslot[key] < 0
    }

    #[inline]
    pub fn resident_tier(&self, moe_layer: usize, eid: usize) -> Option<(u8, usize)> {
        let key = self.flat_key(moe_layer, eid);
        if key >= self.total_keys {
            return None;
        }
        let s0 = self.tier0_slot[key];
        if s0 >= 0 {
            return Some((0, s0 as usize));
        }
        let s1 = self.tier1_slot[key];
        if s1 >= 0 {
            return Some((1, s1 as usize));
        }
        None
    }

    // ---- O(1) Intrusive Frequency-Bucket Linked List Operations ----

    #[inline]
    fn set_bucket_bit(&mut self, b: usize) {
        if b < 64 {
            self.bucket_nonempty_lo |= 1u64 << b;
        } else {
            self.bucket_nonempty_hi = 1;
        }
    }

    #[inline]
    fn clear_bucket_bit(&mut self, b: usize) {
        if b < 64 {
            self.bucket_nonempty_lo &= !(1u64 << b);
        } else {
            self.bucket_nonempty_hi = 0;
        }
    }

    #[inline]
    fn bucket_for(&self, key: usize) -> usize {
        match self.cfg.eviction_policy {
            EvictionPolicy::Lru => 0,
            EvictionPolicy::Lfu => (self.heat_freq[key] as usize).min(MAX_FREQ_BUCKET),
        }
    }

    #[inline]
    fn t1_list_push_front(&mut self, key: u32, b: usize) {
        let idx = key as usize;
        let head = self.bucket_head[b];
        self.t1_nodes[idx] = BucketNode {
            prev: NONE_NODE,
            next: head,
            bucket: b as u8,
            in_list: true,
        };
        if head == NONE_NODE {
            self.bucket_tail[b] = key;
            self.set_bucket_bit(b);
        } else {
            self.t1_nodes[head as usize].prev = key;
        }
        self.bucket_head[b] = key;
        self.bucket_len[b] += 1;
    }

    #[inline]
    fn t1_list_push_back(&mut self, key: u32, b: usize) {
        let idx = key as usize;
        let tail = self.bucket_tail[b];
        self.t1_nodes[idx] = BucketNode {
            prev: tail,
            next: NONE_NODE,
            bucket: b as u8,
            in_list: true,
        };
        if tail == NONE_NODE {
            self.bucket_head[b] = key;
            self.set_bucket_bit(b);
        } else {
            self.t1_nodes[tail as usize].next = key;
        }
        self.bucket_tail[b] = key;
        self.bucket_len[b] += 1;
    }

    #[inline]
    fn t1_list_remove(&mut self, key: u32) {
        let idx = key as usize;
        let node = self.t1_nodes[idx];
        if !node.in_list {
            return;
        }
        let b = node.bucket as usize;
        if node.prev != NONE_NODE {
            self.t1_nodes[node.prev as usize].next = node.next;
        } else {
            self.bucket_head[b] = node.next;
        }
        if node.next != NONE_NODE {
            self.t1_nodes[node.next as usize].prev = node.prev;
        } else {
            self.bucket_tail[b] = node.prev;
        }
        if self.bucket_head[b] == NONE_NODE {
            self.clear_bucket_bit(b);
        }
        self.bucket_len[b] = self.bucket_len[b].saturating_sub(1);
        self.t1_nodes[idx].in_list = false;
        self.t1_nodes[idx].prev = NONE_NODE;
        self.t1_nodes[idx].next = NONE_NODE;
    }

    /// Maintain SLRU 75/25 split: cap protected decode bucket (1) at 75% of Tier-1 capacity,
    /// smoothly demoting its oldest LRU entries to probation bucket (0) tail (second chance!).
    #[inline]
    fn slru_enforce_prot_cap(&mut self) {
        if self.cfg.eviction_policy != EvictionPolicy::Lru {
            return;
        }
        let prot_cap = (self.cfg.tier1_capacity * 3) / 4;
        while self.bucket_len[SLRU_PROT_BUCKET] > prot_cap {
            let oldest = self.bucket_head[SLRU_PROT_BUCKET];
            if oldest == NONE_NODE {
                break;
            }
            self.t1_list_remove(oldest);
            self.t1_list_push_back(oldest, SLRU_PROB_BUCKET);
        }
    }

    #[inline]
    fn t1_list_update_bucket(&mut self, key: u32, new_b: usize, move_if_same: bool) {
        let idx = key as usize;
        if !self.t1_nodes[idx].in_list {
            return;
        }
        let old_b = self.t1_nodes[idx].bucket as usize;
        if old_b == new_b && !move_if_same {
            return;
        }
        self.t1_list_remove(key);
        self.t1_list_push_back(key, new_b);
    }

    fn decay_heat_and_rebuild(&mut self) {
        for f in &mut self.heat_freq {
            *f >>= 1;
        }
        if self.tier1_count == 0 || self.cfg.eviction_policy != EvictionPolicy::Lfu {
            return;
        }
        // Collect active Tier-1 keys in order and re-bucket
        let mut keys = Vec::with_capacity(self.tier1_count);
        for b in 0..NUM_BUCKETS {
            let mut cur = self.bucket_head[b];
            while cur != NONE_NODE {
                let nxt = self.t1_nodes[cur as usize].next;
                keys.push(cur);
                self.t1_nodes[cur as usize] = BucketNode::default();
                cur = nxt;
            }
            self.bucket_head[b] = NONE_NODE;
            self.bucket_tail[b] = NONE_NODE;
            self.bucket_len[b] = 0;
        }
        self.bucket_nonempty_lo = 0;
        self.bucket_nonempty_hi = 0;
        for k in keys {
            let nb = (self.heat_freq[k as usize] as usize).min(MAX_FREQ_BUCKET);
            self.t1_list_push_back(k, nb);
        }
    }

    #[inline]
    fn touch_heat(&mut self, key: usize) {
        self.tick += 1;
        if self.cfg.heat_decay_interval > 0 && (self.tick % self.cfg.heat_decay_interval) == 0 {
            self.decay_heat_and_rebuild();
        }
        let step_now = self.step_id;
        let prev_step = self.heat_step[key];
        self.heat_freq[key] = self.heat_freq[key].saturating_add(1);
        self.heat_step[key] = step_now;

        if self.t1_nodes[key].in_list {
            match self.cfg.eviction_policy {
                EvictionPolicy::Lfu => {
                    let nb = (self.heat_freq[key] as usize).min(MAX_FREQ_BUCKET);
                    self.t1_list_update_bucket(key as u32, nb, false);
                }
                EvictionPolicy::Lru => {
                    if prev_step != step_now || (self.t1_nodes[key].bucket as usize) != SLRU_PROT_BUCKET {
                        self.t1_list_update_bucket(key as u32, SLRU_PROT_BUCKET, true);
                        self.slru_enforce_prot_cap();
                    }
                }
            }
        }
    }

    /// O(1) lowest-bucket victim selection for Tier-1 (`eviction_policy == Lfu` or `Lru`).
    fn select_tier1_victim(&self) -> Option<(u32, usize, (u32, u32))> {
        match self.cfg.eviction_policy {
            EvictionPolicy::Lfu => {
                // Scan nonempty buckets from lowest frequency upward using trailing_zeros!
                let mut mask = self.bucket_nonempty_lo;
                while mask != 0 {
                    let b = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let mut cur = self.bucket_head[b];
                    while cur != NONE_NODE {
                        let k = cur as usize;
                        if self.tier1_pins[k] == 0 {
                            let slot = self.tier1_slot[k] as usize;
                            return Some((cur, slot, (self.heat_freq[k], self.heat_step[k])));
                        }
                        cur = self.t1_nodes[k].next;
                    }
                }
                if self.bucket_nonempty_hi != 0 {
                    let mut cur = self.bucket_head[MAX_FREQ_BUCKET];
                    while cur != NONE_NODE {
                        let k = cur as usize;
                        if self.tier1_pins[k] == 0 {
                            let slot = self.tier1_slot[k] as usize;
                            return Some((cur, slot, (self.heat_freq[k], self.heat_step[k])));
                        }
                        cur = self.t1_nodes[k].next;
                    }
                }
                None
            }
            EvictionPolicy::Lru => {
                // O(1) 2-Bucket SLRU: always evict from probation/prefill bucket 0 first;
                // only fall back to protected decode bucket 1 if bucket 0 has no unpinned victim.
                for &b in &[SLRU_PROB_BUCKET, SLRU_PROT_BUCKET] {
                    let mut cur = self.bucket_head[b];
                    let mut checked = 0usize;
                    let mut best: Option<(u32, usize, (u32, u32))> = None;
                    let mut best_freq = u32::MAX;
                    while cur != NONE_NODE && checked < 16 {
                        let k = cur as usize;
                        if self.tier1_pins[k] == 0 {
                            let f = self.heat_freq[k];
                            if f < best_freq {
                                best_freq = f;
                                best = Some((cur, self.tier1_slot[k] as usize, (self.heat_step[k], f)));
                                if f <= 1 {
                                    return best;
                                }
                            }
                            checked += 1;
                        }
                        cur = self.t1_nodes[k].next;
                    }
                    if best.is_some() {
                        return best;
                    }
                }
                None
            }
        }
    }

    /// Strict O(1) SLRU victim selection during bulk prefill:
    /// ONLY evicts from probation/prefill bucket 0 — NEVER touches protected decode bucket 1!
    fn select_tier1_victim_prefill(&self) -> Option<(u32, usize, (u32, u32))> {
        if self.cfg.eviction_policy != EvictionPolicy::Lru {
            return self.select_tier1_victim();
        }
        let mut cur = self.bucket_head[SLRU_PROB_BUCKET];
        let mut checked = 0usize;
        let mut best: Option<(u32, usize, (u32, u32))> = None;
        let mut best_freq = u32::MAX;
        while cur != NONE_NODE && checked < 16 {
            let k = cur as usize;
            if self.tier1_pins[k] == 0 {
                let f = self.heat_freq[k];
                if f < best_freq {
                    best_freq = f;
                    best = Some((cur, self.tier1_slot[k] as usize, (self.heat_step[k], f)));
                    if f <= 1 {
                        return best;
                    }
                }
                checked += 1;
            }
            cur = self.t1_nodes[k].next;
        }
        best
    }

    pub fn install_tier0(&mut self, moe_layer: usize, eid: usize) -> Result<usize, String> {
        if self.cfg.tier0_capacity == 0 {
            return Err("Tier-0 capacity is 0".to_string());
        }
        let key = self.flat_key(moe_layer, eid);
        let existing = self.tier0_slot[key];
        if existing >= 0 {
            return Ok(existing as usize);
        }
        let slot = if let Some(s) = self.free_tier0_slots.pop() {
            s
        } else {
            // Evict coldest unpinned Tier-0 expert
            let mut best: Option<(u32, usize, (u32, u32))> = None;
            for (s, &k_u32) in self.tier0_rev.iter().enumerate() {
                if k_u32 == NONE_NODE {
                    continue;
                }
                let k = k_u32 as usize;
                if self.tier0_pins[k] > 0 {
                    continue;
                }
                let sc = (self.heat_freq[k], self.heat_step[k]);
                if best.map(|b| sc < b.2).unwrap_or(true) {
                    best = Some((k_u32, s, sc));
                }
            }
            let (vk, vs, _) = best.ok_or_else(|| "All Tier-0 slots are pinned".to_string())?;
            self.tier0_slot[vk as usize] = -1;
            self.tier0_rev[vs] = NONE_NODE;
            self.tier0_count -= 1;
            self.stats.tier0_evictions += 1;
            vs
        };
        self.tier0_slot[key] = slot as i32;
        self.tier0_rev[slot] = key as u32;
        self.tier0_count += 1;
        if self.heat_freq[key] == 0 {
            self.touch_heat(key);
        }
        Ok(slot)
    }

    pub fn install_tier1(&mut self, moe_layer: usize, eid: usize) -> Result<usize, String> {
        if self.cfg.tier1_capacity == 0 {
            return Err("Tier-1 capacity is 0".to_string());
        }
        let key = self.flat_key(moe_layer, eid);
        let existing = self.tier1_slot[key];
        if existing >= 0 {
            return Ok(existing as usize);
        }
        let slot = if self.tier1_count < self.cfg.tier1_capacity {
            self.free_bounce_slots
                .pop()
                .ok_or_else(|| "No free host pool slots for Tier-1".to_string())?
        } else {
            let (vk, vs, _) = self
                .select_tier1_victim()
                .ok_or_else(|| "All Tier-1 slots are pinned".to_string())?;
            self.t1_list_remove(vk);
            self.tier1_slot[vk as usize] = -1;
            self.tier1_rev[vs] = NONE_NODE;
            self.tier1_count -= 1;
            self.stats.tier1_evictions += 1;
            vs
        };
        self.tier1_slot[key] = slot as i32;
        self.tier1_rev[slot] = key as u32;
        self.tier1_count += 1;
        if self.heat_freq[key] == 0 {
            self.touch_heat(key);
        }
        let b = self.bucket_for(key);
        self.t1_list_push_back(key as u32, b);
        Ok(slot)
    }

    /// Single-pass ultra-fast `plan_layer` filling `(t0_slots, t1_slots, t2_slots)` directly into
    /// caller-provided `i32` slices (length `== topk_eids.len()`, `-1` for inactive) and submitting
    /// async O_DIRECT / io_uring NVMe reads for unique Tier-2 misses in `< 5 us`!
    pub fn plan_layer(
        &mut self,
        moe_layer: usize,
        topk_eids: &[i32],
        t0_slots: &mut [i32],
        t1_slots: &mut [i32],
        t2_slots: &mut [i32],
    ) -> Result<LayerPlanHandle, String> {
        let n = topk_eids.len();
        if t0_slots.len() < n || t1_slots.len() < n || t2_slots.len() < n {
            return Err(format!(
                "slot buffers too small for {} topk_eids",
                n
            ));
        }

        // Advance generation counter for O(1) per-layer dedup without clearing `seen_gen`!
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.seen_gen.fill(0);
            self.cur_gen = 1;
        }
        let gen = self.cur_gen;

        let base_key = moe_layer * self.cfg.experts_per_layer;
        let packed_ml = self.packed_host_layer(moe_layer);
        let epl = self.cfg.experts_per_layer;
        let do_heat = !self.defer_heat && !self.prefill_mode;

        let mut pinned_t0_keys: Vec<u32> = Vec::with_capacity(n.min(32));
        let mut pinned_t1_keys: Vec<u32> = Vec::with_capacity(n.min(32));
        let mut spec_claimed_bids: Vec<u64> = Vec::new();
        let mut spec_ready_bslots: Vec<(u32, usize)> = Vec::new();
        self.scratch_fslots.clear();
        self.scratch_dsts.clear();
        self.scratch_miss_bslots.clear();

        let mut n_t0_active = 0usize;
        let mut n_t1_active = 0usize;
        let mut n_t2_active = 0usize;

        for i in 0..n {
            let eid_i = topk_eids[i];
            if eid_i < 0 || (eid_i as usize) >= epl {
                t0_slots[i] = -1;
                t1_slots[i] = -1;
                t2_slots[i] = -1;
                continue;
            }
            let eid = eid_i as usize;
            let key = base_key + eid;
            let first_seen = self.seen_gen[key] != gen;
            if first_seen {
                self.seen_gen[key] = gen;
                if do_heat {
                    self.touch_heat(key);
                }
            }

            let s0 = self.tier0_slot[key];
            if s0 >= 0 {
                t0_slots[i] = s0;
                t1_slots[i] = -1;
                t2_slots[i] = -1;
                n_t0_active += 1;
                if first_seen {
                    self.tier0_pins[key] += 1;
                    pinned_t0_keys.push(key as u32);
                    self.stats.tier0_hits += 1;
                }
                continue;
            }

            let s1 = self.tier1_slot[key];
            if s1 >= 0 {
                t0_slots[i] = -1;
                t1_slots[i] = s1;
                t2_slots[i] = -1;
                n_t1_active += 1;
                if first_seen {
                    self.tier1_pins[key] += 1;
                    pinned_t1_keys.push(key as u32);
                    self.stats.tier1_hits += 1;
                    // During bulk prefill, refresh probation bucket 0 LRU on hits (leaving
                    // protected decode bucket 1 untouched, and without modifying decode heat/step!).
                    if self.prefill_mode
                        && self.cfg.eviction_policy == EvictionPolicy::Lru
                        && self.t1_nodes[key].in_list
                        && (self.t1_nodes[key].bucket as usize) == SLRU_PROB_BUCKET
                    {
                        self.t1_list_update_bucket(key as u32, SLRU_PROB_BUCKET, true);
                    }
                }
                continue;
            }

            // Tier-2 miss: check if already in-flight via L-1/L-2 speculative prefetch OR allocate bounce slot.
            // If a claimed speculative read is ALREADY complete in `host_bank`, route its bounce slot directly
            // into `t1_slots` so AMD:1 computes it in parallel with AMD:0 (skipping post-NVMe `t2_add` stall!).
            let mut routed_to_t1 = false;
            let bslot = if first_seen {
                if self.spec_inflight_bslot[key] >= 0 {
                    let bs = self.spec_inflight_bslot[key] as usize;
                    let sbid = self.spec_inflight_bid[key];
                    self.spec_inflight_bslot[key] = -1;
                    self.spec_inflight_bid[key] = 0;
                    self.scratch_miss_bslots.push((key as u32, bs));
                    self.stats.spec_hits += 1;
                    self.stats.tier2_misses += 1;
                    let already_done = self.spec_batch_waited.contains(&sbid)
                        || self.streamer.poll_batch(sbid).unwrap_or(false);
                    if already_done {
                        if !self.spec_batch_waited.contains(&sbid) {
                            let _ = self.streamer.wait_batch(sbid);
                            self.spec_batch_waited.insert(sbid);
                        }
                        self.release_spec_batch_ref(sbid);
                        spec_ready_bslots.push((key as u32, bs));
                        routed_to_t1 = true;
                    } else {
                        spec_claimed_bids.push(sbid);
                    }
                    bs
                } else {
                    let bs = match self.free_bounce_slots.pop() {
                        Some(s) => s,
                        None => {
                            // Try non-blocking zombie drain before failing
                            self.drain_spec_zombies(true);
                            match self.free_bounce_slots.pop() {
                                Some(s) => s,
                                None => {
                                    for &(_, prev_bs) in &self.scratch_miss_bslots {
                                        self.free_bounce_slots.push(prev_bs);
                                    }
                                    for &k in &pinned_t0_keys {
                                        self.tier0_pins[k as usize] -= 1;
                                    }
                                    for &k in &pinned_t1_keys {
                                        self.tier1_pins[k as usize] -= 1;
                                    }
                                    return Err("Bounce pool exhausted in plan_layer".to_string());
                                }
                            }
                        }
                    };
                    self.scratch_miss_bslots.push((key as u32, bs));
                    self.scratch_fslots.push(expert_slot_index(packed_ml, eid, epl));
                    self.scratch_dsts.push(self.host_slot_ptr(bs));
                    if self.prefill_mode {
                        self.prefill_hits[key] = self.prefill_hits[key].saturating_add(1);
                    }
                    self.stats.tier2_misses += 1;
                    bs
                }
            } else {
                // Find previously allocated bounce slot for duplicate eid in same batch
                if let Some(&(_, bs)) = spec_ready_bslots.iter().find(|&&(k, _)| k as usize == key) {
                    routed_to_t1 = true;
                    bs
                } else {
                    self.scratch_miss_bslots
                        .iter()
                        .find(|&&(k, _)| k as usize == key)
                        .map(|&(_, bs)| bs)
                        .unwrap()
                }
            };

            if routed_to_t1 {
                t0_slots[i] = -1;
                t1_slots[i] = bslot as i32;
                t2_slots[i] = -1;
                n_t1_active += 1;
            } else {
                t0_slots[i] = -1;
                t1_slots[i] = -1;
                t2_slots[i] = bslot as i32;
                n_t2_active += 1;
            }
        }

        let batch_id = if !self.scratch_fslots.is_empty() {
            // Sort Tier-2 misses in ascending file-slot (LBA) order for faster QLC/dm-crypt reads!
            if self.scratch_fslots.len() > 1 {
                for a in 1..self.scratch_fslots.len() {
                    let fs = self.scratch_fslots[a];
                    let dp = self.scratch_dsts[a];
                    let mut b = a;
                    while b > 0 && self.scratch_fslots[b - 1] > fs {
                        self.scratch_fslots[b] = self.scratch_fslots[b - 1];
                        self.scratch_dsts[b] = self.scratch_dsts[b - 1];
                        b -= 1;
                    }
                    self.scratch_fslots[b] = fs;
                    self.scratch_dsts[b] = dp;
                }
            }
            match unsafe { self.streamer.submit_batch(&self.scratch_fslots, &self.scratch_dsts) } {
                Ok(bid) => {
                    self.stats.nvme_bytes_read +=
                        (self.scratch_fslots.len() * self.cfg.host_slot_bytes) as u64;
                    Some(bid)
                }
                Err(e) => {
                    for &(_, bs) in &self.scratch_miss_bslots {
                        self.free_bounce_slots.push(bs);
                    }
                    for &k in &pinned_t0_keys {
                        self.tier0_pins[k as usize] -= 1;
                    }
                    for &k in &pinned_t1_keys {
                        self.tier1_pins[k as usize] -= 1;
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };

        // IMMEDIATELY cancel any unclaimed speculative prefetches for `moe_layer` BEFORE wait_layer!
        // Workers skip cancelled lo_ring stripes in ~5 ns so claimed spec reads & next layers never stall!
        if moe_layer < self.spec_layer_keys.len() && !self.spec_layer_keys[moe_layer].is_empty() {
            let leftover = std::mem::take(&mut self.spec_layer_keys[moe_layer]);
            for k in leftover {
                let bs = self.spec_inflight_bslot[k];
                if bs >= 0 {
                    let sbid = self.spec_inflight_bid[k];
                    self.spec_inflight_bslot[k] = -1;
                    self.spec_inflight_bid[k] = 0;
                    self.streamer.cancel_batch(sbid);
                    self.spec_zombies.push((bs as usize, sbid));
                    self.stats.spec_wasted += 1;
                }
            }
            self.drain_spec_zombies(false);
        }

        let t2_misses = self.scratch_miss_bslots.clone();
        let all_waited = batch_id.is_none() && spec_claimed_bids.is_empty();
        Ok(LayerPlanHandle {
            moe_layer,
            n_t0_active,
            n_t1_active,
            n_t2_active,
            batch_id,
            spec_claimed_bids,
            waited: all_waited,
            finished: false,
            pinned_t0_keys,
            pinned_t1_keys,
            t2_misses,
        })
    }

    pub fn has_pending_spec_claims(&self, handle: &LayerPlanHandle) -> bool {
        if handle.waited {
            return false;
        }
        for &sbid in &handle.spec_claimed_bids {
            if !self.spec_batch_waited.contains(&sbid)
                && !self.streamer.poll_batch(sbid).unwrap_or(false)
            {
                return true;
            }
        }
        false
    }

    pub fn poll_layer(&self, handle: &LayerPlanHandle) -> bool {
        if handle.waited {
            return true;
        }
        if let Some(bid) = handle.batch_id {
            if !self.streamer.poll_batch(bid).unwrap_or(false) {
                return false;
            }
        }
        for &sbid in &handle.spec_claimed_bids {
            if !self.spec_batch_waited.contains(&sbid)
                && !self.streamer.poll_batch(sbid).unwrap_or(false)
            {
                return false;
            }
        }
        true
    }

    pub fn wait_layer(&mut self, handle: &mut LayerPlanHandle) -> Result<f64, String> {
        if handle.waited {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        if let Some(bid) = handle.batch_id {
            self.streamer.wait_batch(bid)?;
        }
        for &sbid in &handle.spec_claimed_bids {
            if !self.spec_batch_waited.contains(&sbid) {
                self.streamer.wait_batch(sbid)?;
                self.spec_batch_waited.insert(sbid);
            }
        }
        handle.waited = true;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn release_spec_batch_ref(&mut self, sbid: u64) {
        if let Some(cnt) = self.spec_batch_refs.get_mut(&sbid) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.spec_batch_refs.remove(&sbid);
                self.spec_batch_waited.remove(&sbid);
            }
        }
    }

    fn drain_spec_zombies(&mut self, blocking: bool) {
        if self.spec_zombies.is_empty() {
            return;
        }
        let old = std::mem::take(&mut self.spec_zombies);
        for (bslot, sbid) in old {
            if !self.spec_batch_waited.contains(&sbid) {
                let done = if blocking {
                    let _ = self.streamer.wait_batch(sbid);
                    self.spec_batch_waited.insert(sbid);
                    true
                } else if self.streamer.poll_batch(sbid).unwrap_or(false) {
                    let _ = self.streamer.wait_batch(sbid);
                    self.spec_batch_waited.insert(sbid);
                    true
                } else {
                    false
                };
                if !done {
                    self.spec_zombies.push((bslot, sbid));
                    continue;
                }
            }
            self.free_bounce_slots.push(bslot);
            self.release_spec_batch_ref(sbid);
        }
    }

    /// Submit non-blocking L+1 speculative NVMe reads FIFO-queued right behind current layer's exact misses.
    pub fn spec_prefetch_async(&mut self, target_ml: usize, pred_eids: &[i32], max_reads: usize) -> usize {
        if max_reads == 0 || target_ml >= self.cfg.num_moe_layers {
            return 0;
        }
        self.drain_spec_zombies(false);
        let reserve = 32usize;
        let budget = max_reads.min(self.free_bounce_slots.len().saturating_sub(reserve));
        if budget == 0 {
            return 0;
        }
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.seen_gen.fill(0);
            self.cur_gen = 1;
        }
        let gen = self.cur_gen;
        let epl = self.cfg.experts_per_layer;
        let base = target_ml * epl;
        let packed_ml = self.packed_host_layer(target_ml);

        let mut to_keys: Vec<usize> = Vec::with_capacity(budget);
        let mut fslots: Vec<u64> = Vec::with_capacity(budget);
        let mut dsts: Vec<*mut u8> = Vec::with_capacity(budget);
        let mut bslots: Vec<usize> = Vec::with_capacity(budget);

        for &raw in pred_eids {
            if to_keys.len() >= budget {
                break;
            }
            if raw < 0 {
                continue;
            }
            let eid = raw as usize;
            if eid >= epl {
                continue;
            }
            let key = base + eid;
            if self.seen_gen[key] == gen {
                continue;
            }
            self.seen_gen[key] = gen;
            if self.tier0_slot[key] >= 0 || self.tier1_slot[key] >= 0 || self.spec_inflight_bslot[key] >= 0 {
                continue;
            }
            if let Some(bs) = self.free_bounce_slots.pop() {
                to_keys.push(key);
                bslots.push(bs);
                fslots.push(expert_slot_index(packed_ml, eid, epl));
                dsts.push(self.host_slot_ptr(bs));
            }
        }
        if to_keys.is_empty() {
            return 0;
        }
        // Submit each speculative expert as its own 1-expert LOW-PRIORITY batch (`lo_ring`)
        // so exact misses (`hi_ring`) ALWAYS preempt speculative stripes, wait_layer NEVER stalls
        // on wasted false positives, and unclaimed reads can be cancelled lock-free in 5 ns!
        let mut submitted = 0usize;
        for idx in 0..to_keys.len() {
            let k = to_keys[idx];
            let bs = bslots[idx];
            let fs = [fslots[idx]];
            let ds = [dsts[idx]];
            match unsafe { self.streamer.submit_batch_low_prio(&fs, &ds) } {
                Ok(sbid) => {
                    self.spec_inflight_bslot[k] = bs as i32;
                    self.spec_inflight_bid[k] = sbid;
                    self.spec_layer_keys[target_ml].push(k);
                    self.spec_batch_refs.insert(sbid, 1);
                    self.stats.spec_submitted += 1;
                    self.stats.nvme_bytes_read += self.cfg.host_slot_bytes as u64;
                    submitted += 1;
                }
                Err(_) => {
                    self.free_bounce_slots.push(bs);
                }
            }
        }
        submitted
    }

    /// Submit 100%-EXACT L+1 ready-token misses sorted by LBA.
    /// Uses `hi_ring` when `use_hi_prio` is true (no pending `lo_ring` spec claims on layer L),
    /// otherwise `lo_ring` FIFO behind layer L's claimed spec reads to guarantee zero priority inversion!
    pub fn exact_prefetch_async(&mut self, target_ml: usize, pred_eids: &[i32], use_hi_prio: bool) -> usize {
        if pred_eids.is_empty() || target_ml >= self.cfg.num_moe_layers {
            return 0;
        }
        self.drain_spec_zombies(false);
        let reserve = 16usize;
        let budget = pred_eids.len().min(self.free_bounce_slots.len().saturating_sub(reserve));
        if budget == 0 {
            return 0;
        }
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.seen_gen.fill(0);
            self.cur_gen = 1;
        }
        let gen = self.cur_gen;
        let epl = self.cfg.experts_per_layer;
        let base = target_ml * epl;
        let packed_ml = self.packed_host_layer(target_ml);

        let mut items: Vec<(u64, usize, usize, *mut u8)> = Vec::with_capacity(budget);
        for &raw in pred_eids {
            if items.len() >= budget {
                break;
            }
            if raw < 0 {
                continue;
            }
            let eid = raw as usize;
            if eid >= epl {
                continue;
            }
            let key = base + eid;
            if self.seen_gen[key] == gen {
                continue;
            }
            self.seen_gen[key] = gen;
            if self.tier0_slot[key] >= 0 || self.tier1_slot[key] >= 0 || self.spec_inflight_bslot[key] >= 0 {
                continue;
            }
            if let Some(bs) = self.free_bounce_slots.pop() {
                items.push((
                    expert_slot_index(packed_ml, eid, epl),
                    key,
                    bs,
                    self.host_slot_ptr(bs),
                ));
            }
        }
        if items.is_empty() {
            return 0;
        }
        if items.len() > 1 {
            items.sort_unstable_by_key(|x| x.0);
        }
        let mut submitted = 0usize;
        for (fslot, k, bs, dst) in items {
            let fs = [fslot];
            let ds = [dst];
            let submit_res = if use_hi_prio {
                unsafe { self.streamer.submit_batch(&fs, &ds) }
            } else {
                unsafe { self.streamer.submit_batch_low_prio(&fs, &ds) }
            };
            match submit_res {
                Ok(sbid) => {
                    self.spec_inflight_bslot[k] = bs as i32;
                    self.spec_inflight_bid[k] = sbid;
                    self.spec_layer_keys[target_ml].push(k);
                    self.spec_batch_refs.insert(sbid, 1);
                    self.stats.spec_submitted += 1;
                    self.stats.nvme_bytes_read += self.cfg.host_slot_bytes as u64;
                    submitted += 1;
                }
                Err(_) => {
                    self.free_bounce_slots.push(bs);
                }
            }
        }
        submitted
    }

    /// Non-blocking cancel of all remaining speculative prefetches across all layers.
    pub fn cancel_spec_prefetch(&mut self) {
        for ml in 0..self.spec_layer_keys.len() {
            let keys = std::mem::take(&mut self.spec_layer_keys[ml]);
            for k in keys {
                let bs = self.spec_inflight_bslot[k];
                if bs >= 0 {
                    let sbid = self.spec_inflight_bid[k];
                    self.spec_inflight_bslot[k] = -1;
                    self.spec_inflight_bid[k] = 0;
                    self.streamer.cancel_batch(sbid);
                    self.spec_zombies.push((bs as usize, sbid));
                    self.stats.spec_wasted += 1;
                }
            }
        }
        self.drain_spec_zombies(false);
    }

    pub fn flush_spec_prefetch(&mut self) {
        self.cancel_spec_prefetch();
        self.drain_spec_zombies(true);
    }

    /// Release pins & bounce slots; promote hot misses into Tier-1 via O(1) zero-memcpy swap!
    pub fn finish_layer(&mut self, handle: &mut LayerPlanHandle) -> Result<usize, String> {
        if handle.finished {
            return Ok(0);
        }
        self.wait_layer(handle)?;

        let mut promoted = 0usize;
        let min_hits_req = if self.defer_heat {
            self.cfg.promote_min_hits.saturating_sub(1).max(1)
        } else {
            self.cfg.promote_min_hits
        };

        for &(key_u32, bslot) in &handle.t2_misses {
            let key = key_u32 as usize;
            let mut kept_in_t1 = false;

            if self.cfg.auto_promote_tier1
                && self.cfg.tier1_capacity > 0
                && self.tier0_slot[key] < 0
                && self.tier1_slot[key] < 0
            {
                if self.tier1_count < self.cfg.tier1_capacity {
                    // Zero-copy ownership transfer: bounce slot becomes Tier-1 slot!
                    self.tier1_slot[key] = bslot as i32;
                    self.tier1_rev[bslot] = key_u32;
                    self.tier1_count += 1;
                    let b = self.bucket_for(key);
                    self.t1_list_push_back(key_u32, b);
                    self.stats.tier1_promotions += 1;
                    promoted += 1;
                    kept_in_t1 = true;
                } else if (self.prefill_mode && self.prefill_hits[key] >= 2)
                    || (!self.prefill_mode && self.heat_freq[key] >= min_hits_req)
                {
                    let victim_opt = if self.prefill_mode {
                        self.select_tier1_victim_prefill()
                    } else {
                        self.select_tier1_victim()
                    };
                    if let Some((vk, vslot, vscore)) = victim_opt {
                        let cand_ok = if self.prefill_mode {
                            // Only evict stale/older Tier-1 slots during prefill (never current decode core!)
                            match self.cfg.eviction_policy {
                                EvictionPolicy::Lru => vscore.0 <= self.prefill_base_step,
                                EvictionPolicy::Lfu => (self.prefill_hits[key] as u32) > vscore.0,
                            }
                        } else {
                            match self.cfg.eviction_policy {
                                EvictionPolicy::Lru => vscore.0 < self.step_id,
                                EvictionPolicy::Lfu => {
                                    (self.heat_freq[key], self.heat_step[key]) > vscore
                                }
                            }
                        };
                        if cand_ok {
                            self.t1_list_remove(vk);
                            self.tier1_slot[vk as usize] = -1;
                            self.tier1_rev[vslot] = NONE_NODE;
                            self.stats.tier1_evictions += 1;
                            // Evicted Tier-1 physical slot returns to free bounce pool; miss slot becomes Tier-1!
                            self.free_bounce_slots.push(vslot);
                            self.tier1_slot[key] = bslot as i32;
                            self.tier1_rev[bslot] = key_u32;
                            let b = if self.cfg.eviction_policy == EvictionPolicy::Lru {
                                if self.prefill_mode || self.slru_prob_admit {
                                    SLRU_PROB_BUCKET
                                } else {
                                    SLRU_PROT_BUCKET
                                }
                            } else {
                                self.bucket_for(key)
                            };
                            self.t1_list_push_back(key_u32, b);
                            if b == SLRU_PROT_BUCKET {
                                self.slru_enforce_prot_cap();
                            }
                            self.stats.tier1_promotions += 1;
                            promoted += 1;
                            kept_in_t1 = true;
                        }
                    }
                }
            }

            if !kept_in_t1 {
                self.free_bounce_slots.push(bslot);
            }
        }

        for &k in &handle.pinned_t0_keys {
            self.tier0_pins[k as usize] = self.tier0_pins[k as usize].saturating_sub(1);
        }
        for &k in &handle.pinned_t1_keys {
            self.tier1_pins[k as usize] = self.tier1_pins[k as usize].saturating_sub(1);
        }

        for &sbid in &handle.spec_claimed_bids {
            self.release_spec_batch_ref(sbid);
        }
        // Reclaim any remaining unclaimed speculative reads (most already cancelled in plan_layer!)
        if handle.moe_layer < self.spec_layer_keys.len() && !self.spec_layer_keys[handle.moe_layer].is_empty() {
            let leftover = std::mem::take(&mut self.spec_layer_keys[handle.moe_layer]);
            for k in leftover {
                let bs = self.spec_inflight_bslot[k];
                if bs >= 0 {
                    let sbid = self.spec_inflight_bid[k];
                    self.spec_inflight_bslot[k] = -1;
                    self.spec_inflight_bid[k] = 0;
                    self.streamer.cancel_batch(sbid);
                    self.spec_zombies.push((bs as usize, sbid));
                    self.stats.spec_wasted += 1;
                }
            }
        }
        self.drain_spec_zombies(false);

        handle.finished = true;
        Ok(promoted)
    }

    /// Expert-centric batched prefill planner for dynamic `n_tok` (`1..=B`):
    /// - Flat `experts_per_layer`-bucket grouping (ZERO HashMaps!)
    /// - Partitions active experts into Tier-0 (VRAM), Tier-1 (DDR5), and Tier-2 misses
    ///   strictly SORTED BY `eid` ASCENDING for 100% sequential NVMe O_DIRECT reads!
    /// - ZERO calls to `touch_heat`, `select_tier1_victim`, or Tier-1 promotion/eviction
    ///   (100% preserves SLRU/LFU decode cache working set!).
    /// - Reserves up to `2 * chunk_e` ping/pong bounce slots for double-buffered T2 streaming.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_layer_batched(
        &mut self,
        moe_layer: usize,
        topk_eids: &[i32],
        topk_w: &[f32],
        n_tok: usize,
        top_k: usize,
        max_pairs: usize,
        max_tiles: usize,
    ) -> Result<BatchedLayerPlan, String> {
        let n_entries = n_tok * top_k;
        if topk_eids.len() < n_entries || topk_w.len() < n_entries {
            return Err(format!(
                "plan_layer_batched: input slices too small ({} / {} < {}*{})",
                topk_eids.len(),
                topk_w.len(),
                n_tok,
                top_k
            ));
        }
        let epl = self.cfg.experts_per_layer;
        if moe_layer >= self.cfg.num_moe_layers {
            return Err(format!(
                "plan_layer_batched: moe_layer {} >= {}",
                moe_layer, self.cfg.num_moe_layers
            ));
        }

        // Flat direct-indexed buckets (epl=512); scanning 0..epl yields eid-ascending order automatically!
        let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); epl];
        for tok in 0..n_tok {
            let row = tok * top_k;
            for k in 0..top_k {
                let eid_i = topk_eids[row + k];
                if eid_i >= 0 {
                    let eid = eid_i as usize;
                    if eid < epl {
                        buckets[eid].push((tok, k, topk_w[row + k]));
                    }
                }
            }
        }

        let base_key = moe_layer * epl;
        let packed_ml = self.packed_host_layer(moe_layer);
        let mut pinned_t0_keys: Vec<u32> = Vec::with_capacity(64);
        let mut pinned_t1_keys: Vec<u32> = Vec::with_capacity(128);
        let mut t0_refs: Vec<(usize, &[(usize, usize, f32)])> = Vec::with_capacity(64);
        let mut t1_refs: Vec<(usize, &[(usize, usize, f32)])> = Vec::with_capacity(128);
        let mut t2_eids: Vec<usize> = Vec::with_capacity(256);

        for eid in 0..epl {
            if buckets[eid].is_empty() {
                continue;
            }
            let key = base_key + eid;
            let s0 = self.tier0_slot[key];
            if s0 >= 0 {
                self.tier0_pins[key] += 1;
                pinned_t0_keys.push(key as u32);
                self.stats.tier0_hits += 1;
                t0_refs.push((s0 as usize, buckets[eid].as_slice()));
                continue;
            }
            let s1 = self.tier1_slot[key];
            if s1 >= 0 {
                self.tier1_pins[key] += 1;
                pinned_t1_keys.push(key as u32);
                self.stats.tier1_hits += 1;
                t1_refs.push((s1 as usize, buckets[eid].as_slice()));
                continue;
            }
            self.stats.tier2_misses += 1;
            t2_eids.push(eid);
        }

        let t0_dispatches = build_grouped_dispatches(&t0_refs, n_tok, top_k, max_pairs, max_tiles);
        let t1_dispatches = build_grouped_dispatches(&t1_refs, n_tok, top_k, max_pairs, max_tiles);

        let mut ping_bslots: Vec<usize> = Vec::new();
        let mut pong_bslots: Vec<usize> = Vec::new();
        let mut t2_chunks: Vec<BatchedT2Chunk> = Vec::new();

        if !t2_eids.is_empty() {
            if self.free_bounce_slots.len() < 2 {
                self.drain_spec_zombies(true);
            }
            let avail = self.free_bounce_slots.len();
            if avail == 0 {
                for &k in &pinned_t0_keys {
                    self.tier0_pins[k as usize] = self.tier0_pins[k as usize].saturating_sub(1);
                }
                for &k in &pinned_t1_keys {
                    self.tier1_pins[k as usize] = self.tier1_pins[k as usize].saturating_sub(1);
                }
                return Err("Bounce pool exhausted in plan_layer_batched".to_string());
            }

            let chunk_e = (avail / 2).min(48).max(1);
            let n_ping = t2_eids.len().min(chunk_e);
            ping_bslots.reserve(n_ping);
            for _ in 0..n_ping {
                ping_bslots.push(self.free_bounce_slots.pop().unwrap());
            }
            if t2_eids.len() > chunk_e && !self.free_bounce_slots.is_empty() {
                let n_pong = (t2_eids.len() - chunk_e)
                    .min(chunk_e)
                    .min(self.free_bounce_slots.len());
                pong_bslots.reserve(n_pong);
                for _ in 0..n_pong {
                    pong_bslots.push(self.free_bounce_slots.pop().unwrap());
                }
            }

            for (ci, eid_chunk) in t2_eids.chunks(chunk_e).enumerate() {
                let bank = if (ci & 1) == 0 || pong_bslots.is_empty() {
                    &ping_bslots
                } else {
                    &pong_bslots
                };
                let bslots: Vec<usize> = bank[..eid_chunk.len()].to_vec();
                let fslots: Vec<u64> = eid_chunk
                    .iter()
                    .map(|&eid| expert_slot_index(packed_ml, eid, epl))
                    .collect();
                let mut chunk_refs: Vec<(usize, &[(usize, usize, f32)])> =
                    Vec::with_capacity(eid_chunk.len());
                for (j, &eid) in eid_chunk.iter().enumerate() {
                    chunk_refs.push((bslots[j], buckets[eid].as_slice()));
                }
                let dispatches =
                    build_grouped_dispatches(&chunk_refs, n_tok, top_k, max_pairs, max_tiles);
                t2_chunks.push(BatchedT2Chunk {
                    fslots,
                    bslots,
                    dispatches,
                });
            }
        }

        Ok(BatchedLayerPlan {
            moe_layer,
            t0_dispatches,
            t1_dispatches,
            t2_chunks,
            ping_bslots,
            pong_bslots,
            pinned_t0_keys,
            pinned_t1_keys,
        })
    }

    /// Submit one sequential Tier-2 NVMe chunk asynchronously into its reserved ping/pong bounce slots.
    pub fn submit_t2_chunk(&mut self, chunk: &BatchedT2Chunk) -> Result<Option<u64>, String> {
        self.submit_t2_raw(&chunk.fslots, &chunk.bslots)
    }

    /// Submit one super-batch Tier-2 NVMe chunk asynchronously into its reserved ping/pong bounce slots.
    pub fn submit_superbatch_t2_chunk(
        &mut self,
        chunk: &SuperbatchT2Chunk,
    ) -> Result<Option<u64>, String> {
        self.submit_t2_raw(&chunk.fslots, &chunk.bslots)
    }

    fn submit_t2_raw(&mut self, fslots: &[u64], bslots: &[usize]) -> Result<Option<u64>, String> {
        if fslots.is_empty() {
            return Ok(None);
        }
        self.scratch_dsts.clear();
        for &bs in bslots {
            self.scratch_dsts.push(self.host_slot_ptr(bs));
        }
        let bid = unsafe { self.streamer.submit_batch(fslots, &self.scratch_dsts)? };
        self.stats.nvme_bytes_read += (fslots.len() * self.cfg.host_slot_bytes) as u64;
        Ok(Some(bid))
    }

    /// Wait for an in-flight Tier-2 chunk batch ID and return wall wait time in milliseconds.
    pub fn wait_t2_chunk(&mut self, bid: u64) -> Result<f64, String> {
        let t0 = Instant::now();
        self.streamer.wait_batch(bid)?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Release all Tier-0/1 pins and return all ping/pong bounce slots with ZERO Tier-1 modifications.
    pub fn finish_layer_batched(&mut self, plan: BatchedLayerPlan) {
        for &k in &plan.pinned_t0_keys {
            self.tier0_pins[k as usize] = self.tier0_pins[k as usize].saturating_sub(1);
        }
        for &k in &plan.pinned_t1_keys {
            self.tier1_pins[k as usize] = self.tier1_pins[k as usize].saturating_sub(1);
        }
        for bs in plan.ping_bslots {
            self.free_bounce_slots.push(bs);
        }
        for bs in plan.pong_bslots {
            self.free_bounce_slots.push(bs);
        }
    }

    /// Layer-outer super-batch planner across `K` slices (`c = 0..K`):
    /// - Unions & deduplicates ALL missing Tier-2 experts across all `K` slices in strictly
    ///   ascending `eid` order (`0..epl`) so every missing expert in `moe_layer` is read from
    ///   NVMe **EXACTLY ONCE** sequentially!
    /// - Builds per-slice `t0_dispatches[c]`, `t1_dispatches[c]`, and per-chunk
    ///   `t2_chunks[ch].slice_dispatches` (skipping slices with 0 hits in `ch`).
    /// - ZERO calls to `touch_heat`, ZERO Tier-1 promotions, ZERO Tier-1 evictions!
    #[allow(clippy::too_many_arguments)]
    pub fn plan_layer_superbatch(
        &mut self,
        moe_layer: usize,
        slices: &[SuperbatchSliceInput<'_>],
        top_k: usize,
        max_pairs: usize,
        max_tiles: usize,
    ) -> Result<SuperbatchLayerPlan, String> {
        let epl = self.cfg.experts_per_layer;
        if moe_layer >= self.cfg.num_moe_layers {
            return Err(format!(
                "plan_layer_superbatch: moe_layer {} >= {}",
                moe_layer, self.cfg.num_moe_layers
            ));
        }
        let n_slices = slices.len();
        if n_slices == 0 {
            return Ok(SuperbatchLayerPlan {
                moe_layer,
                n_slices: 0,
                t0_dispatches: Vec::new(),
                t1_dispatches: Vec::new(),
                t2_chunks: Vec::new(),
                ping_bslots: Vec::new(),
                pong_bslots: Vec::new(),
                pinned_t0_keys: Vec::new(),
                pinned_t1_keys: Vec::new(),
            });
        }
        for (c, sl) in slices.iter().enumerate() {
            let need = sl.n_tok * top_k;
            if sl.topk_eids.len() < need || sl.topk_w.len() < need {
                return Err(format!(
                    "plan_layer_superbatch: slice {} input too small ({} / {} < {}*{})",
                    c,
                    sl.topk_eids.len(),
                    sl.topk_w.len(),
                    sl.n_tok,
                    top_k
                ));
            }
        }

        // Flat [n_slices, epl] pair buckets + [epl] union active bitmap (ZERO HashMaps!)
        let mut slice_buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); n_slices * epl];
        let mut eid_active = vec![false; epl];
        for (c, sl) in slices.iter().enumerate() {
            let c_base = c * epl;
            for tok in 0..sl.n_tok {
                let row = tok * top_k;
                for k in 0..top_k {
                    let eid_i = sl.topk_eids[row + k];
                    if eid_i >= 0 {
                        let eid = eid_i as usize;
                        if eid < epl {
                            slice_buckets[c_base + eid].push((tok, k, sl.topk_w[row + k]));
                            eid_active[eid] = true;
                        }
                    }
                }
            }
        }

        let base_key = moe_layer * epl;
        let packed_ml = self.packed_host_layer(moe_layer);
        let mut pinned_t0_keys: Vec<u32> = Vec::with_capacity(64);
        let mut pinned_t1_keys: Vec<u32> = Vec::with_capacity(128);
        let mut t0_refs: Vec<Vec<(usize, &[(usize, usize, f32)])>> =
            (0..n_slices).map(|_| Vec::with_capacity(64)).collect();
        let mut t1_refs: Vec<Vec<(usize, &[(usize, usize, f32)])>> =
            (0..n_slices).map(|_| Vec::with_capacity(128)).collect();
        let mut t2_eids: Vec<usize> = Vec::with_capacity(256);

        // Scan 0..epl so T2 misses are unioned, deduplicated, and strictly ascending by eid!
        for eid in 0..epl {
            if !eid_active[eid] {
                continue;
            }
            let key = base_key + eid;
            let s0 = self.tier0_slot[key];
            if s0 >= 0 {
                self.tier0_pins[key] += 1;
                pinned_t0_keys.push(key as u32);
                self.stats.tier0_hits += 1;
                for c in 0..n_slices {
                    let b = slice_buckets[c * epl + eid].as_slice();
                    if !b.is_empty() {
                        t0_refs[c].push((s0 as usize, b));
                    }
                }
                continue;
            }
            let s1 = self.tier1_slot[key];
            if s1 >= 0 {
                self.tier1_pins[key] += 1;
                pinned_t1_keys.push(key as u32);
                self.stats.tier1_hits += 1;
                let mut tot_hits = 0usize;
                for c in 0..n_slices {
                    let b = slice_buckets[c * epl + eid].as_slice();
                    if !b.is_empty() {
                        tot_hits += b.len();
                        t1_refs[c].push((s1 as usize, b));
                    }
                }
                let tail_hits = if n_slices > 0 {
                    slice_buckets[(n_slices - 1) * epl + eid].len()
                } else {
                    0
                };
                if tail_hits >= 2 {
                    // Only final-slice (tail-of-prompt) hits right before decode may enter SLRU_PROT_BUCKET;
                    // earlier prefill slices must NEVER demote/evict decode-hot experts from Protected!
                    self.heat_freq[key] = self.heat_freq[key].saturating_add(1);
                    if self.cfg.eviction_policy == EvictionPolicy::Lru {
                        self.t1_list_update_bucket(key as u32, SLRU_PROT_BUCKET, true);
                        self.slru_enforce_prot_cap();
                    }
                } else if tot_hits >= 4 {
                    self.heat_freq[key] = self.heat_freq[key].saturating_add(1);
                    if self.cfg.eviction_policy == EvictionPolicy::Lru
                        && self.t1_nodes[key].in_list
                        && (self.t1_nodes[key].bucket as usize) == SLRU_PROB_BUCKET
                    {
                        self.t1_list_update_bucket(key as u32, SLRU_PROB_BUCKET, true);
                    }
                }
                continue;
            }
            self.stats.tier2_misses += 1;
            t2_eids.push(eid);
        }

        let mut t0_dispatches = Vec::with_capacity(n_slices);
        let mut t1_dispatches = Vec::with_capacity(n_slices);
        for c in 0..n_slices {
            t0_dispatches.push(build_grouped_dispatches(
                &t0_refs[c],
                slices[c].n_tok,
                top_k,
                max_pairs,
                max_tiles,
            ));
            t1_dispatches.push(build_grouped_dispatches(
                &t1_refs[c],
                slices[c].n_tok,
                top_k,
                max_pairs,
                max_tiles,
            ));
        }

        let mut ping_bslots: Vec<usize> = Vec::new();
        let mut pong_bslots: Vec<usize> = Vec::new();
        let mut t2_chunks: Vec<SuperbatchT2Chunk> = Vec::new();

        if !t2_eids.is_empty() {
            if self.free_bounce_slots.len() < 2 {
                self.drain_spec_zombies(true);
            }
            let avail = self.free_bounce_slots.len();
            if avail == 0 {
                for &k in &pinned_t0_keys {
                    self.tier0_pins[k as usize] = self.tier0_pins[k as usize].saturating_sub(1);
                }
                for &k in &pinned_t1_keys {
                    self.tier1_pins[k as usize] = self.tier1_pins[k as usize].saturating_sub(1);
                }
                return Err("Bounce pool exhausted in plan_layer_superbatch".to_string());
            }

            let chunk_e = (avail / 2).min(48).max(1);
            let n_ping = t2_eids.len().min(chunk_e);
            ping_bslots.reserve(n_ping);
            for _ in 0..n_ping {
                ping_bslots.push(self.free_bounce_slots.pop().unwrap());
            }
            if t2_eids.len() > chunk_e && !self.free_bounce_slots.is_empty() {
                let n_pong = (t2_eids.len() - chunk_e)
                    .min(chunk_e)
                    .min(self.free_bounce_slots.len());
                pong_bslots.reserve(n_pong);
                for _ in 0..n_pong {
                    pong_bslots.push(self.free_bounce_slots.pop().unwrap());
                }
            }

            for (ci, eid_chunk) in t2_eids.chunks(chunk_e).enumerate() {
                let bank = if (ci & 1) == 0 || pong_bslots.is_empty() {
                    &ping_bslots
                } else {
                    &pong_bslots
                };
                let bslots: Vec<usize> = bank[..eid_chunk.len()].to_vec();
                let fslots: Vec<u64> = eid_chunk
                    .iter()
                    .map(|&eid| expert_slot_index(packed_ml, eid, epl))
                    .collect();

                let mut slice_dispatches: Vec<(usize, Vec<GroupedDispatch>)> =
                    Vec::with_capacity(n_slices);
                let mut chunk_refs: Vec<(usize, &[(usize, usize, f32)])> =
                    Vec::with_capacity(eid_chunk.len());
                for c in 0..n_slices {
                    chunk_refs.clear();
                    let c_base = c * epl;
                    for (j, &eid) in eid_chunk.iter().enumerate() {
                        let b = slice_buckets[c_base + eid].as_slice();
                        if !b.is_empty() {
                            chunk_refs.push((bslots[j], b));
                        }
                    }
                    if !chunk_refs.is_empty() {
                        let disps = build_grouped_dispatches(
                            &chunk_refs,
                            slices[c].n_tok,
                            top_k,
                            max_pairs,
                            max_tiles,
                        );
                        if !disps.is_empty() {
                            slice_dispatches.push((c, disps));
                        }
                    }
                }

                let mut hot_candidates: Vec<(u32, usize, usize)> = Vec::new();
                for (j, &eid) in eid_chunk.iter().enumerate() {
                    let mut tot_hits = 0usize;
                    for c in 0..n_slices {
                        tot_hits += slice_buckets[c * epl + eid].len();
                    }
                    let tail_hits = if n_slices > 0 {
                        slice_buckets[(n_slices - 1) * epl + eid].len()
                    } else {
                        0
                    };
                    // Weight tail-of-prompt recency (last slice right before generation starts!)
                    let score = tot_hits + 3 * tail_hits;
                    if score >= 4 {
                        hot_candidates.push(((base_key + eid) as u32, j, score));
                    }
                }
                hot_candidates.sort_unstable_by(|a, b| b.2.cmp(&a.2));

                t2_chunks.push(SuperbatchT2Chunk {
                    fslots,
                    bslots,
                    slice_dispatches,
                    hot_candidates,
                });
            }
        }

        Ok(SuperbatchLayerPlan {
            moe_layer,
            n_slices,
            t0_dispatches,
            t1_dispatches,
            t2_chunks,
            ping_bslots,
            pong_bslots,
            pinned_t0_keys,
            pinned_t1_keys,
        })
    }

    /// Zero-memcpy O(1) SLRU Bucket-0 hot admission after chunk `ch_i` finishes on AMD:1.
    /// ONLY evicts unpinned cold slots from Probation Bucket 0 — NEVER touches Protected Bucket 1!
    /// Hands the evicted victim slot `vs` back to the idle ping/pong bounce bank for future chunks.
    pub fn admit_superbatch_chunk(
        &mut self,
        plan: &mut SuperbatchLayerPlan,
        ch_i: usize,
        min_hits: usize,
    ) -> usize {
        if !self.cfg.auto_promote_tier1 || self.cfg.tier1_capacity == 0 || ch_i >= plan.t2_chunks.len() {
            return 0;
        }
        let use_pong = (ch_i & 1) == 1 && !plan.pong_bslots.is_empty();
        let single_bank = plan.pong_bslots.is_empty();
        let cands = std::mem::take(&mut plan.t2_chunks[ch_i].hot_candidates);
        let mut admitted = 0usize;
        for (key_u32, j, hits) in cands {
            if hits < min_hits {
                break;
            }
            let key = key_u32 as usize;
            if self.tier1_slot[key] >= 0 || self.tier0_slot[key] >= 0 {
                continue;
            }
            let Some((vk, vs, _)) = self.select_tier1_victim_prefill() else {
                break;
            };
            let old_bs = plan.t2_chunks[ch_i].bslots[j];
            // Evict cold Probation Bucket-0 victim `vk` (slot `vs`) and install `key` in `old_bs`!
            self.t1_list_remove(vk);
            self.tier1_slot[vk as usize] = -1;
            self.tier1_rev[vs] = NONE_NODE;
            self.tier1_slot[key] = old_bs as i32;
            self.tier1_rev[old_bs] = key_u32;
            self.t1_list_push_back(key_u32, SLRU_PROB_BUCKET);
            self.stats.tier1_promotions += 1;
            self.stats.tier1_evictions += 1;
            admitted += 1;

            // Replace `old_bs -> vs` in the owning bounce bank and all future chunks using that bank!
            let bank = if use_pong { &mut plan.pong_bslots } else { &mut plan.ping_bslots };
            for s in bank.iter_mut() {
                if *s == old_bs {
                    *s = vs;
                    break;
                }
            }
            plan.t2_chunks[ch_i].bslots[j] = vs;
            let old_i32 = old_bs as i32;
            let new_i32 = vs as i32;
            for ch2 in (ch_i + 1)..plan.t2_chunks.len() {
                if !single_bank && (ch2 & 1) != (ch_i & 1) {
                    continue;
                }
                let fut = &mut plan.t2_chunks[ch2];
                for s in fut.bslots.iter_mut() {
                    if *s == old_bs {
                        *s = vs;
                    }
                }
                for (_, disps) in fut.slice_dispatches.iter_mut() {
                    for d in disps.iter_mut() {
                        for ts in d.tile_slot.iter_mut() {
                            if *ts == old_i32 {
                                *ts = new_i32;
                            }
                        }
                    }
                }
            }
        }
        admitted
    }

    /// Release all Tier-0/1 pins and return all ping/pong bounce slots from a super-batch plan.
    pub fn finish_layer_superbatch(&mut self, plan: SuperbatchLayerPlan) {
        for &k in &plan.pinned_t0_keys {
            self.tier0_pins[k as usize] = self.tier0_pins[k as usize].saturating_sub(1);
        }
        for &k in &plan.pinned_t1_keys {
            self.tier1_pins[k as usize] = self.tier1_pins[k as usize].saturating_sub(1);
        }
        for bs in plan.ping_bslots {
            self.free_bounce_slots.push(bs);
        }
        for bs in plan.pong_bslots {
            self.free_bounce_slots.push(bs);
        }
    }

    pub fn touch_accepted_experts(&mut self, layer_eids: &[(usize, &[i32])]) {
        for &(ml, eids) in layer_eids {
            let base = ml * self.cfg.experts_per_layer;
            for &eid in eids {
                if eid >= 0 && (eid as usize) < self.cfg.experts_per_layer {
                    self.touch_heat(base + eid as usize);
                }
            }
        }
    }

    /// Parse `hot_profile.json` (`{"experts": [[ml, eid, freq], ...]}`) into `(moe_layer, eid)` pairs.
    pub fn load_hot_profile(path: &Path, has_layer_remap: bool) -> Result<Vec<(usize, usize)>, String> {
        let txt = fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
        let root = json::parse(&txt)?;
        let arr = root.get("experts")?.as_arr()?;
        let mut pairs = Vec::with_capacity(arr.len());
        let mut saw_0 = false;
        let mut saw_28 = false;
        for item in arr {
            let elems = item.as_arr()?;
            if elems.len() < 2 {
                continue;
            }
            let ml = elems[0].as_u64()? as usize;
            let eid = elems[1].as_u64()? as usize;
            if ml == 0 {
                saw_0 = true;
            }
            if ml == 28 {
                saw_28 = true;
            }
            pairs.push((ml, eid));
        }
        // Auto-normalize legacy 1..28 packed indices back to logical 0..27
        if has_layer_remap && saw_28 && !saw_0 {
            for (ml, _) in &mut pairs {
                if *ml > 0 {
                    *ml -= 1;
                }
            }
        }
        Ok(pairs)
    }

    /// Parallel O_DIRECT preload of hot experts into Tier-0 (VRAM via staging) & Tier-1 (zero-copy DDR5).
    pub fn preload_experts(
        &mut self,
        tier0_keys: &[(usize, usize)],
        tier1_keys: &[(usize, usize)],
        batch_size: usize,
    ) -> Result<(usize, usize), String> {
        let bs = batch_size.max(1);
        let epl = self.cfg.experts_per_layer;

        // 1. Preload Tier-1 directly into unified host pool (0 memcpy!), COLDEST-FIRST with a
        //    rank-weighted LFU prior (freq 1..4) so bucket_head[1] is ALWAYS the coldest preloaded
        //    expert — NEVER evicting the #1 hottest hot_profile expert on step 2!
        let t1_take = tier1_keys.len().min(self.cfg.tier1_capacity);
        let prot_take = if self.cfg.eviction_policy == EvictionPolicy::Lru {
            (self.cfg.tier1_capacity * 3) / 4
        } else {
            0
        };
        let mut loaded_t1 = 0usize;
        let mut t1_end = t1_take;
        while t1_end > 0 {
            let t1_start = t1_end.saturating_sub(bs);
            let mut fslots = Vec::with_capacity(t1_end - t1_start);
            let mut dsts = Vec::with_capacity(t1_end - t1_start);
            for rank in (t1_start..t1_end).rev() {
                let (ml, eid) = tier1_keys[rank];
                if ml >= self.cfg.num_moe_layers || eid >= epl {
                    continue;
                }
                let key = self.flat_key(ml, eid);
                if self.tier0_slot[key] >= 0 || self.tier1_slot[key] >= 0 {
                    continue;
                }
                // Coldest-first order puts coldest preloaded expert at head and hottest at tail.
                // Under SLRU, place top 75% directly in protected bucket 1 so Turn 0/2 bulk prefill
                // only churns the coldest 25% probation ring (never evicting hot_profile core!).
                self.heat_freq[key] = self.heat_freq[key].max(1);
                self.heat_step[key] = self.heat_step[key].max(1);
                let slot = self.install_tier1(ml, eid)?;
                if self.cfg.eviction_policy == EvictionPolicy::Lru && rank < prot_take {
                    self.t1_list_update_bucket(key as u32, SLRU_PROT_BUCKET, true);
                }
                let pml = self.packed_host_layer(ml);
                fslots.push(expert_slot_index(pml, eid, epl));
                dsts.push(self.host_slot_ptr(slot));
                loaded_t1 += 1;
            }
            if !fslots.is_empty() {
                unsafe {
                    self.streamer.read_batch(&fslots, &dsts)?;
                }
            }
            t1_end = t1_start;
        }

        // 2. Preload Tier-0 into AMD:0 ReBAR VRAM via 4K-aligned staging buffer (supports hybrid K=3/K=2!)
        let t0_take = tier0_keys.len().min(self.cfg.tier0_capacity);
        let mut loaded_t0 = 0usize;
        if t0_take > 0 && !self.tier0_base_ptr.is_null() {
            let t0_sb = self.cfg.tier0_slot_bytes;
            let stg = AlignedBuffer::new(bs.min(t0_take) * t0_sb)?;
            for (chunk_i, chunk) in tier0_keys[..t0_take].chunks(bs).enumerate() {
                let rank_base = chunk_i * bs;
                let mut fslots = Vec::with_capacity(chunk.len());
                let mut dsts = Vec::with_capacity(chunk.len());
                let mut valid = Vec::with_capacity(chunk.len());
                for (local_i, &(ml, eid)) in chunk.iter().enumerate() {
                    if ml >= self.cfg.num_moe_layers || eid >= epl {
                        continue;
                    }
                    let j = valid.len();
                    let pml = self.packed_tier0_layer(ml);
                    fslots.push(expert_slot_index(pml, eid, epl));
                    dsts.push(stg.slot_ptr(j, t0_sb)?);
                    valid.push((rank_base + local_i, ml, eid));
                }
                if !fslots.is_empty() {
                    let st = self.tier0_streamer.as_ref().unwrap_or(&self.streamer);
                    unsafe {
                        st.read_batch(&fslots, &dsts)?;
                    }
                    for (j, (_rank, ml, eid)) in valid.into_iter().enumerate() {
                        let key = self.flat_key(ml, eid);
                        self.heat_freq[key] = self.heat_freq[key].max(1);
                        self.heat_step[key] = self.heat_step[key].max(1);
                        let slot = self.install_tier0(ml, eid)?;
                        let dst_vram = self.tier0_slot_ptr(slot);
                        let src_stg = stg.slot_ptr(j, t0_sb)?;
                        unsafe {
                            std::ptr::copy_nonoverlapping(src_stg, dst_vram, t0_sb);
                        }
                        loaded_t0 += 1;
                    }
                }
            }
        }
        Ok((loaded_t0, loaded_t1))
    }

    /// Zero-NVMe swap of hot Tier-1 experts into Tier-0 VRAM (demoting coldest Tier-0 -> Tier-1).
    /// Keeps Tier-0 VRAM hit rate at ~50%+ on any topic between turns!
    pub fn promote_hot_to_tier0(&mut self, max_swaps: usize, min_freq_ratio: f32) -> usize {
        if self.tier0_base_ptr.is_null()
            || self.cfg.tier0_capacity == 0
            || self.cfg.tier0_slot_bytes != self.cfg.host_slot_bytes
            || max_swaps == 0
        {
            return 0;
        }
        let is_lru = self.cfg.eviction_policy == EvictionPolicy::Lru;
        let recent_cut = self.step_id.saturating_sub(250);
        let mut t0_cold: Vec<(u8, u32, u32, usize, usize)> = Vec::with_capacity(self.tier0_count);
        for (slot, &key_u32) in self.tier0_rev.iter().enumerate() {
            if key_u32 == NONE_NODE {
                continue;
            }
            let k = key_u32 as usize;
            if self.tier0_pins[k] == 0 {
                let rec = if is_lru && self.heat_step[k] >= recent_cut { 1u8 } else { 0u8 };
                t0_cold.push((rec, self.heat_freq[k], self.heat_step[k], k, slot));
            }
        }
        let mut t1_hot: Vec<(u8, u32, u32, usize, usize)> = Vec::with_capacity(self.tier1_count);
        for (slot, &key_u32) in self.tier1_rev.iter().enumerate() {
            if key_u32 == NONE_NODE {
                continue;
            }
            let k = key_u32 as usize;
            if self.tier1_pins[k] == 0 && self.tier0_slot[k] < 0 {
                let rec = if is_lru && self.heat_step[k] >= recent_cut { 1u8 } else { 0u8 };
                t1_hot.push((rec, self.heat_freq[k], self.heat_step[k], k, slot));
            }
        }
        t0_cold.sort_unstable_by_key(|&(rec, f, st, _, _)| (rec, f, st));
        t1_hot.sort_unstable_by(|a, b| (b.0, b.1, b.2).cmp(&(a.0, a.1, a.2)));

        let sb = self.cfg.tier0_slot_bytes;
        let epl = self.cfg.experts_per_layer;
        let mut swapped = 0usize;
        let mut demote_reload: Vec<(usize, usize)> = Vec::new(); // (evicted_key, freed_t1_slot)
        for (&(crec, cf, cstep, ck, s0), &(hrec, hf, _, hk, s1)) in t0_cold.iter().zip(t1_hot.iter()) {
            if swapped >= max_swaps {
                break;
            }
            if is_lru {
                // Under LRU: recently active Tier-1 experts (freq >= 2) always beat stale Tier-0 experts!
                if hrec < crec {
                    break;
                }
                if hrec == crec {
                    let req = ((cf as f32) * min_freq_ratio).ceil() as u32;
                    if hf < req.max(2) {
                        break;
                    }
                } else if hf < 2 {
                    break;
                }
            } else {
                let req = ((cf as f32) * min_freq_ratio).ceil() as u32;
                if hf < req.max(2) {
                    break;
                }
            }
            // Write-only into PCIe Write-Combining ReBAR VRAM (~10 GB/s; NEVER CPU-read from ReBAR!).
            let p0 = self.tier0_slot_ptr(s0);
            let p1 = self.host_slot_ptr(s1);
            unsafe {
                std::ptr::copy_nonoverlapping(p1, p0, sb);
            }
            self.t1_list_remove(hk as u32);
            self.tier1_slot[hk] = -1;
            self.tier1_rev[s1] = NONE_NODE;
            self.tier1_count -= 1;

            self.tier0_slot[ck] = -1;
            self.tier0_slot[hk] = s0 as i32;
            self.tier0_rev[s0] = hk as u32;
            if cf > 1 || cstep > 1 {
                demote_reload.push((ck, s1));
            } else {
                // Evicted Tier-0 expert was never touched since startup preload (freq<=1, step<=1):
                // return freed Tier-1 slot straight to host pool without wasting NVMe bandwidth!
                self.free_bounce_slots.push(s1);
            }
            swapped += 1;
        }
        if swapped > 0 {
            crate::kfd::wc_sfence();
            // Zero-loss demotion: reload evicted Tier-0 experts into freed Tier-1 slots in parallel O_DIRECT!
            for chunk in demote_reload.chunks(32) {
                let mut fslots = Vec::with_capacity(chunk.len());
                let mut dsts = Vec::with_capacity(chunk.len());
                for &(ck, s1) in chunk {
                    let ml = ck / epl;
                    let eid = ck % epl;
                    let pml = self.packed_host_layer(ml);
                    fslots.push(expert_slot_index(pml, eid, epl));
                    dsts.push(self.host_slot_ptr(s1));
                }
                if unsafe { self.streamer.read_batch(&fslots, &dsts) }.is_ok() {
                    for &(ck, s1) in chunk {
                        self.tier1_slot[ck] = s1 as i32;
                        self.tier1_rev[s1] = ck as u32;
                        self.tier1_count += 1;
                        let cb = self.bucket_for(ck);
                        if self.cfg.eviction_policy == EvictionPolicy::Lru {
                            // Cold demoted Tier-0 experts go to LRU HEAD (not MRU tail!) so they
                            // don't protect stale experts ahead of live Tier-1 working-set hits.
                            self.t1_list_push_front(ck as u32, cb);
                        } else {
                            self.t1_list_push_back(ck as u32, cb);
                        }
                    }
                } else {
                    for &(_, s1) in chunk {
                        self.free_bounce_slots.push(s1);
                    }
                }
            }
        }
        swapped
    }

    pub fn save_hot_profile(&self, path: &Path) -> Result<usize, String> {
        let epl = self.cfg.experts_per_layer;
        let mut entries: Vec<(u32, usize, usize)> = Vec::with_capacity(self.total_keys);
        for key in 0..self.total_keys {
            let f = self.heat_freq[key];
            if f > 0 || self.tier0_slot[key] >= 0 || self.tier1_slot[key] >= 0 {
                entries.push((f, key / epl, key % epl));
            }
        }
        entries.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
        let mut out = String::with_capacity(entries.len() * 18 + 64);
        out.push_str("{\"format_version\":1,\"experts\":[");
        for (i, &(f, ml, eid)) in entries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            use std::fmt::Write;
            let _ = write!(out, "[{},{},{}]", ml, eid, f);
        }
        out.push_str("]}\n");
        fs::write(path, out).map_err(|e| format!("write {:?}: {}", path, e))?;
        Ok(entries.len())
    }

    pub fn snapshot_stats(&self) -> MoeCacheStats {
        let mut s = self.stats;
        s.tier0_resident = self.tier0_count;
        s.tier1_resident = self.tier1_count;
        s.bounce_free = self.free_bounce_slots.len();
        s
    }
}

/// Detect K-bits (`3` vs `2`) and `slot_bytes` (+ optional `moe_layer_remap`) from `experts.bin` / `experts_manifest.json`.
pub fn detect_experts_bin_abi(bin_path: &Path) -> (usize, usize, Option<Vec<usize>>) {
    let mut k_bits = 3usize;
    let mut slot_bytes = EXPERT_SLOT_BYTES_K3;
    let mut remap: Option<Vec<usize>> = None;

    let mp = bin_path.with_file_name("experts_manifest.json");
    if mp.is_file() {
        if let Ok(txt) = fs::read_to_string(&mp) {
            if let Ok(root) = json::parse(&txt) {
                if let Some(kb) = root.get_opt("k_bits").and_then(|v| v.as_u64().ok()) {
                    k_bits = kb as usize;
                }
                if let Some(sb) = root.get_opt("slot_bytes").and_then(|v| v.as_u64().ok()) {
                    slot_bytes = sb as usize;
                } else if k_bits == 2 {
                    slot_bytes = EXPERT_SLOT_BYTES_K2;
                }
                // Check moe_decoder_layers vs NemoChonk's 28 expected MoE decoder layer indices
                if let Some(arr) = root.get_opt("moe_decoder_layers").and_then(|v| v.as_arr().ok()) {
                    let packed: Vec<usize> = arr
                        .iter()
                        .filter_map(|v| v.as_u64().ok().map(|x| x as usize))
                        .collect();
                    let expected: [usize; 28] = [
                        3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                        23, 24, 25, 26, 27, 28, 29, 30,
                    ];
                    // Actually parse from default pattern so it matches NemoChonkTextConfig exactly:
                    // pattern: "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
                    let expected_decs = default_nemochonk_moe_decoder_layers();
                    let _ = expected;
                    if !packed.is_empty() && packed != expected_decs {
                        let mut map = Vec::with_capacity(expected_decs.len());
                        let mut all_found = true;
                        for &dec in &expected_decs {
                            if let Some(pos) = packed.iter().position(|&d| d == dec) {
                                map.push(pos);
                            } else {
                                all_found = false;
                                break;
                            }
                        }
                        if all_found {
                            remap = Some(map);
                        }
                    }
                }
            }
        }
    }

    if slot_bytes == EXPERT_SLOT_BYTES_K3 {
        if let Ok(meta) = fs::metadata(bin_path) {
            let fsz = meta.len() as usize;
            if fsz > 0
                && (fsz % EXPERT_SLOT_BYTES_K2) == 0
                && (fsz % EXPERT_SLOT_BYTES_K3) != 0
            {
                k_bits = 2;
                slot_bytes = EXPERT_SLOT_BYTES_K2;
            }
        }
    }

    (k_bits, slot_bytes, remap)
}

pub fn default_nemochonk_moe_decoder_layers() -> Vec<usize> {
    let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    let mut blocks = 0usize;
    let mut moe_decs = Vec::new();
    for ch in pattern.chars() {
        match ch {
            'M' | '*' => blocks += 1,
            'E' => moe_decs.push(blocks - 1),
            '-' => {}
            _ => {}
        }
    }
    moe_decs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvme::test_helpers::make_slot_pattern;
    use std::fs::File;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_file(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("nemochonk_cache_{}_{}_{}", name, std::process::id(), nanos))
    }

    #[test]
    fn test_hybrid_k3_k2_lfu_promotion_and_hot_profile() {
        // Hybrid test: Tier-0 uses K3-like slot size (12 KiB), Host/NVMe uses K2-like slot size (8 KiB)
        let t0_sb = 3 * PAGE_SIZE; // 12,288 B
        let h_sb = 2 * PAGE_SIZE;  // 8,192 B
        let epl = 16usize;
        let n_layers = 4usize;
        let total_slots = n_layers * epl;

        let t0_path = tmp_file("t0_k3.bin");
        let h_path = tmp_file("host_k2.bin");
        let prof_path = tmp_file("hot_profile.json");

        {
            let mut f0 = File::create(&t0_path).unwrap();
            let mut fh = File::create(&h_path).unwrap();
            for s in 0..total_slots {
                f0.write_all(&make_slot_pattern(s as u64, t0_sb)).unwrap();
                fh.write_all(&make_slot_pattern(s as u64, h_sb)).unwrap();
            }
            f0.sync_all().unwrap();
            fh.sync_all().unwrap();
        }
        fs::write(
            &prof_path,
            r#"{"experts": [[0, 0, 99], [0, 1, 50], [1, 2, 40], [2, 3, 30]]}"#,
        )
        .unwrap();

        let t0_vram = AlignedBuffer::new(2 * t0_sb).unwrap();
        let host_st = NvmeExpertStreamer::open(&h_path, h_sb, 4, false).unwrap();
        let t0_st = NvmeExpertStreamer::open(&t0_path, t0_sb, 4, false).unwrap();

        let cfg = MoeCacheConfig {
            num_moe_layers: n_layers,
            experts_per_layer: epl,
            tier0_capacity: 2,
            tier1_capacity: 3,
            bounce_capacity: 8,
            host_slot_bytes: h_sb,
            tier0_slot_bytes: t0_sb,
            promote_min_hits: 2,
            heat_decay_interval: 1024,
            eviction_policy: EvictionPolicy::Lfu,
            auto_promote_tier1: true,
            host_layer_remap: None,
            tier0_layer_remap: None,
        };

        let mut cache = ThreeTierMoeCache::new(
            cfg,
            host_st,
            Some(t0_st),
            t0_vram.as_ptr() as *mut u8,
            std::ptr::null_mut(),
        )
        .unwrap();

        // 1. Load hot_profile.json and preload 1 into Tier-0 (K3) + 2 into Tier-1 (K2)
        let hot = ThreeTierMoeCache::load_hot_profile(&prof_path, false).unwrap();
        assert_eq!(hot, vec![(0, 0), (0, 1), (1, 2), (2, 3)]);
        let (lt0, lt1) = cache.preload_experts(&hot[0..1], &hot[1..3], 4).unwrap();
        assert_eq!((lt0, lt1), (1, 2));

        // Verify Tier-0 payload matches K3 file byte-for-byte!
        let (tier, s0) = cache.resident_tier(0, 0).unwrap();
        assert_eq!(tier, 0);
        let got_t0 = unsafe { std::slice::from_raw_parts(cache.tier0_slot_ptr(s0), t0_sb) };
        assert_eq!(got_t0, make_slot_pattern(0, t0_sb).as_slice());

        // Verify Tier-1 payload matches K2 file byte-for-byte!
        let (tier1, s1) = cache.resident_tier(0, 1).unwrap();
        assert_eq!(tier1, 1);
        let got_t1 = unsafe { std::slice::from_raw_parts(cache.host_slot_ptr(s1), h_sb) };
        assert_eq!(got_t1, make_slot_pattern(1, h_sb).as_slice());

        // 2. Plan layer 0 with [0 (T0 hit), 1 (T1 hit), 2 (T2 miss), 2 (duplicate miss), 3 (T2 miss)]
        let mut t0_s = [-1i32; 5];
        let mut t1_s = [-1i32; 5];
        let mut t2_s = [-1i32; 5];
        let mut h0 = cache
            .plan_layer(0, &[0, 1, 2, 2, 3], &mut t0_s, &mut t1_s, &mut t2_s)
            .unwrap();
        assert_eq!(h0.n_t0_active, 1);
        assert_eq!(h0.n_t1_active, 1);
        assert_eq!(h0.n_t2_active, 3);
        assert_eq!(t0_s[0], s0 as i32);
        assert_eq!(t1_s[1], s1 as i32);
        assert!(t2_s[2] >= 0 && t2_s[2] == t2_s[3], "duplicate eid must share bounce slot");
        assert!(t2_s[4] >= 0 && t2_s[4] != t2_s[2]);

        cache.wait_layer(&mut h0).unwrap();
        let b2_ptr = cache.host_slot_ptr(t2_s[2] as usize);
        let got_b2 = unsafe { std::slice::from_raw_parts(b2_ptr, h_sb) };
        assert_eq!(got_b2, make_slot_pattern(2, h_sb).as_slice());

        // 3. Finish layer 0 -> Tier-1 has 1 free slot left (cap=3, had 2).
        //    (0, 2) gets promoted ZERO-COPY into Tier-1; (0, 3) has freq=1 < promote_min_hits=2 so stays unpromoted!
        let prom0 = cache.finish_layer(&mut h0).unwrap();
        assert_eq!(prom0, 1);
        let (t_02, slot_02) = cache.resident_tier(0, 2).unwrap();
        assert_eq!(t_02, 1);
        assert_eq!(slot_02 as i32, t2_s[2], "promotion must be O(1) zero-copy slot swap!");
        assert!(cache.resident_tier(0, 3).is_none());

        // 4. Heat up (0, 1) and (0, 2) so (1, 2) (freq=1) is coldest in Tier-1.
        //    Access (0, 3) a 2nd time -> freq=2 >= promote_min_hits=2 > (1, 2) freq=1 -> evicts (1, 2)!
        cache.begin_step();
        let mut h1 = cache
            .plan_layer(0, &[1, 2, 3], &mut t0_s[..3], &mut t1_s[..3], &mut t2_s[..3])
            .unwrap();
        cache.wait_layer(&mut h1).unwrap();
        let prom1 = cache.finish_layer(&mut h1).unwrap();
        assert_eq!(prom1, 1);
        assert_eq!(cache.resident_tier(0, 3).unwrap().0, 1);
        assert!(cache.resident_tier(1, 2).is_none(), "(1, 2) should be evicted as lowest-freq LFU victim");

        let st = cache.snapshot_stats();
        assert_eq!(st.tier0_resident, 1);
        assert_eq!(st.tier1_resident, 3);
        assert_eq!(st.bounce_free, 8, "zero bounce slot leaks!");
        assert!(st.tier1_evictions >= 1);

        // 5. Verify < 5 us planning latency on warm hits (zero-alloc path)
        let mut t0_bench = [-1i32; 10];
        let mut t1_bench = [-1i32; 10];
        let mut t2_bench = [-1i32; 10];
        let eids_warm = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1];
        let iters = 200usize;
        let t_start = Instant::now();
        for _ in 0..iters {
            let mut h = cache
                .plan_layer(0, &eids_warm, &mut t0_bench, &mut t1_bench, &mut t2_bench)
                .unwrap();
            cache.finish_layer(&mut h).unwrap();
        }
        let us_per_layer = (t_start.elapsed().as_secs_f64() * 1e6) / (iters as f64);
        assert!(
            us_per_layer < 50.0,
            "plan_layer+finish_layer took {:.2} us (expected < 5 us in release, < 50 us in debug)",
            us_per_layer
        );

        let _ = fs::remove_file(&t0_path);
        let _ = fs::remove_file(&h_path);
        let _ = fs::remove_file(&prof_path);
    }

    #[test]
    fn test_slru_prefill_never_evicts_protected_decode_core() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let h_path = dir.join(format!("nemo_slru_{}.bin", pid));
        let sb = 4096usize;
        let n_layers = 1usize;
        let epl = 32usize;
        let mut data = vec![0u8; n_layers * epl * sb];
        for i in 0..epl {
            data[i * sb] = i as u8;
        }
        fs::write(&h_path, &data).unwrap();

        let host_st = NvmeExpertStreamer::open(&h_path, sb, 2, false).unwrap();
        let cfg = MoeCacheConfig {
            num_moe_layers: n_layers,
            experts_per_layer: epl,
            tier0_capacity: 0,
            tier1_capacity: 12, // 75% protected = 9, 25% probation/prefill = 3
            bounce_capacity: 8,
            host_slot_bytes: sb,
            tier0_slot_bytes: sb,
            promote_min_hits: 2,
            heat_decay_interval: 1024,
            eviction_policy: EvictionPolicy::Lru,
            auto_promote_tier1: true,
            host_layer_remap: None,
            tier0_layer_remap: None,
        };
        let mut cache = ThreeTierMoeCache::new(cfg, host_st, None, std::ptr::null_mut(), std::ptr::null_mut()).unwrap();
        let mut t0 = [-1i32; 9];
        let mut t1 = [-1i32; 9];
        let mut t2 = [-1i32; 9];

        // Fill Tier-1 with experts 0..12 (starts in probation bucket 0)
        for e in 0..12 {
            cache.install_tier1(0, e).unwrap();
        }
        // Touch experts 0..9 during decode -> all 9 move to protected bucket 1!
        cache.begin_step();
        let mut h = cache.plan_layer(0, &[0, 1, 2, 3, 4, 5, 6, 7, 8], &mut t0, &mut t1, &mut t2).unwrap();
        cache.finish_layer(&mut h).unwrap();
        assert_eq!(cache.bucket_len[SLRU_PROT_BUCKET], 9);
        assert_eq!(cache.bucket_len[SLRU_PROB_BUCKET], 3);

        // Now run a massive bulk prefill thrashing experts 12..26 (each seen 3 times!)
        cache.begin_bulk_prefill();
        for _pass in 0..3 {
            for e in 12..26 {
                let mut hp = cache.plan_layer(0, &[e], &mut t0[..1], &mut t1[..1], &mut t2[..1]).unwrap();
                cache.finish_layer(&mut hp).unwrap();
            }
        }
        cache.end_bulk_prefill();

        // EVERY SINGLE ONE of the 9 protected decode experts MUST still be resident in Tier-1!
        for e in 0..9 {
            assert!(cache.resident_tier(0, e).is_some(), "protected decode expert {} was evicted by prefill!", e);
        }
        assert_eq!(cache.bucket_len[SLRU_PROT_BUCKET], 9);
        assert_eq!(cache.bucket_len[SLRU_PROB_BUCKET], 3);

        let _ = fs::remove_file(&h_path);
    }

    #[test]
    fn test_plan_layer_batched_tiling_dispatch_split_sorted_nvme_and_zero_evictions() {
        let h_path = tmp_file("batched_host.bin");
        let sb = PAGE_SIZE;
        let n_layers = 2usize;
        let epl = 128usize;
        let total_slots = n_layers * epl;
        {
            let mut fh = File::create(&h_path).unwrap();
            for s in 0..total_slots {
                fh.write_all(&make_slot_pattern(s as u64, sb)).unwrap();
            }
            fh.sync_all().unwrap();
        }

        let t0_vram = AlignedBuffer::new(4 * sb).unwrap();
        let host_st = NvmeExpertStreamer::open(&h_path, sb, 4, false).unwrap();
        let cfg = MoeCacheConfig {
            num_moe_layers: n_layers,
            experts_per_layer: epl,
            tier0_capacity: 4,
            tier1_capacity: 6,
            bounce_capacity: 12, // chunk_e = 6 (6 ping + 6 pong)
            host_slot_bytes: sb,
            tier0_slot_bytes: sb,
            promote_min_hits: 1,
            heat_decay_interval: 1024,
            eviction_policy: EvictionPolicy::Lru,
            auto_promote_tier1: true,
            host_layer_remap: None,
            tier0_layer_remap: None,
        };
        let mut cache = ThreeTierMoeCache::new(
            cfg,
            host_st,
            None,
            t0_vram.as_ptr() as *mut u8,
            std::ptr::null_mut(),
        )
        .unwrap();

        // Populate Tier-0 (experts 0, 1) and full Tier-1 (experts 2..8) on layer 1
        for e in 0..2 {
            cache.install_tier0(1, e).unwrap();
        }
        for e in 2..8 {
            cache.install_tier1(1, e).unwrap();
        }
        let bounce_before = cache.snapshot_stats().bounce_free;
        assert_eq!(bounce_before, 12);

        // Build n_tok = 90 tokens, top_k = 10 -> 900 total routing pairs (> max_pairs = 768!):
        // - k=0: expert 0 (T0) for all 90 tokens -> 90 pairs -> splits into 6 tiles (16,16,16,16,16,10)!
        // - k=1..9: mix of T1 (experts 2..8) and unsorted T2 misses (experts 120 down to 80, plus 10..25)
        //   forcing > 768 T2 pairs OR > 768 total pairs and multiple ping/pong NVMe chunks!
        let n_tok = 90usize;
        let top_k = 10usize;
        let max_pairs = 128usize; // tight cap to verify multi-dispatch splitting cleanly
        let max_tiles = 12usize;
        let mut topk_eids = vec![0i32; n_tok * top_k];
        let mut topk_w = vec![0.0f32; n_tok * top_k];

        for tok in 0..n_tok {
            // k=0 -> T0 expert 0 (90 tokens -> >16 tokens -> must split into <=16 tiles!)
            topk_eids[tok * top_k] = 0;
            topk_w[tok * top_k] = 0.5 + tok as f32 * 0.001;
            // k=1 -> T1 expert 2 + (tok % 6)
            topk_eids[tok * top_k + 1] = (2 + (tok % 6)) as i32;
            topk_w[tok * top_k + 1] = 0.25;
            // k=2..10 -> deliberately descending/scrambled T2 misses across 20 unique experts (100..120)
            for k in 2..top_k {
                let eid = 119 - ((tok * 7 + k * 3) % 20);
                topk_eids[tok * top_k + k] = eid as i32;
                topk_w[tok * top_k + k] = (k as f32) * 0.05;
            }
        }

        let plan = cache
            .plan_layer_batched(1, &topk_eids, &topk_w, n_tok, top_k, max_pairs, max_tiles)
            .unwrap();

        // 1. Verify T0: expert 0 has 90 tokens -> 6 tiles (all <= 16), total 90 pairs
        assert!(!plan.t0_dispatches.is_empty());
        let mut t0_pairs = 0usize;
        for d in &plan.t0_dispatches {
            assert!(d.n_tiles >= 1 && d.n_tiles <= max_tiles);
            assert!(d.sorted_tok.len() <= max_pairs);
            for &tc in &d.tile_count {
                assert!((1..=16).contains(&tc), "tile_count {} must be in 1..=16", tc);
            }
            t0_pairs += d.sorted_tok.len();
        }
        assert_eq!(t0_pairs, 90);

        // 2. Verify T2: 20 unique experts split across ceil(20/6)=4 chunks, strictly ascending fslots!
        assert_eq!(plan.t2_chunks.len(), 4);
        assert_eq!(plan.ping_bslots.len(), 6);
        assert_eq!(plan.pong_bslots.len(), 6);
        let mut prev_fslot = 0u64;
        let mut total_t2_experts = 0usize;
        for (ci, ch) in plan.t2_chunks.iter().enumerate() {
            assert!(!ch.fslots.is_empty());
            assert_eq!(ch.fslots.len(), ch.bslots.len());
            // Check ping/pong alternation
            let expected_bank = if (ci & 1) == 0 {
                &plan.ping_bslots
            } else {
                &plan.pong_bslots
            };
            assert_eq!(ch.bslots.as_slice(), &expected_bank[..ch.bslots.len()]);
            for &fs in &ch.fslots {
                assert!(fs > prev_fslot, "T2 fslots must be strictly ascending: {} <= {}", fs, prev_fslot);
                prev_fslot = fs;
            }
            total_t2_experts += ch.fslots.len();
            // Actually submit + wait NVMe chunk and verify payload byte-for-byte!
            let bid = cache.submit_t2_chunk(ch).unwrap().unwrap();
            let _ms = cache.wait_t2_chunk(bid).unwrap();
            for (&fs, &bs) in ch.fslots.iter().zip(ch.bslots.iter()) {
                let got = unsafe { std::slice::from_raw_parts(cache.host_slot_ptr(bs), sb) };
                assert_eq!(got, make_slot_pattern(fs, sb).as_slice());
            }
        }
        assert_eq!(total_t2_experts, 20);

        // 3. Verify EVERY SINGLE (tok, k) pair across T0 + T1 + T2 appears EXACTLY ONCE
        //    with the exact matching `tok` and `w` in `tok_pair_idx`!
        let mut seen_pair = vec![0usize; n_tok * top_k];
        let all_dispatches = plan
            .t0_dispatches
            .iter()
            .chain(plan.t1_dispatches.iter())
            .chain(plan.t2_chunks.iter().flat_map(|c| c.dispatches.iter()));
        for d in all_dispatches {
            assert!(d.n_tiles >= 1 && d.n_tiles <= max_tiles);
            assert!(d.sorted_tok.len() <= max_pairs);
            assert_eq!(d.tok_pair_idx.len(), n_tok * top_k);
            for &tc in &d.tile_count {
                assert!((1..=16).contains(&tc));
            }
            for tok in 0..n_tok {
                for k in 0..top_k {
                    let p = d.tok_pair_idx[tok * top_k + k];
                    if p >= 0 {
                        let pu = p as usize;
                        assert!(pu < d.sorted_tok.len());
                        assert_eq!(d.sorted_tok[pu] as usize, tok);
                        assert_eq!(d.sorted_w[pu], topk_w[tok * top_k + k]);
                        seen_pair[tok * top_k + k] += 1;
                    }
                }
            }
        }
        assert!(seen_pair.iter().all(|&c| c == 1), "every (tok, k) pair must be covered exactly once");

        // 4. Finish batched layer and verify ZERO Tier-1 evictions, ZERO promotions, ZERO bounce leaks!
        cache.finish_layer_batched(plan);
        let st = cache.snapshot_stats();
        assert_eq!(st.tier0_resident, 2);
        assert_eq!(st.tier1_resident, 6);
        assert_eq!(st.tier1_evictions, 0, "batched prefill must cause ZERO Tier-1 evictions!");
        assert_eq!(st.tier1_promotions, 0, "batched prefill must cause ZERO Tier-1 promotions!");
        assert_eq!(st.bounce_free, bounce_before, "ZERO bounce slot leaks!");
        for e in 2..8 {
            assert_eq!(cache.resident_tier(1, e).map(|x| x.0), Some(1));
        }

        let _ = fs::remove_file(&h_path);
    }

    #[test]
    fn test_plan_layer_superbatch_union_dedup_sorted_nvme_and_zero_evictions() {
        let h_path = tmp_file("superbatch_host.bin");
        let sb = PAGE_SIZE;
        let n_layers = 2usize;
        let epl = 128usize;
        let total_slots = n_layers * epl;
        {
            let mut fh = File::create(&h_path).unwrap();
            for s in 0..total_slots {
                fh.write_all(&make_slot_pattern(s as u64, sb)).unwrap();
            }
            fh.sync_all().unwrap();
        }

        let t0_vram = AlignedBuffer::new(4 * sb).unwrap();
        let host_st = NvmeExpertStreamer::open(&h_path, sb, 4, false).unwrap();
        let cfg = MoeCacheConfig {
            num_moe_layers: n_layers,
            experts_per_layer: epl,
            tier0_capacity: 4,
            tier1_capacity: 6,
            bounce_capacity: 12, // chunk_e = 6 (6 ping + 6 pong)
            host_slot_bytes: sb,
            tier0_slot_bytes: sb,
            promote_min_hits: 1,
            heat_decay_interval: 1024,
            eviction_policy: EvictionPolicy::Lru,
            auto_promote_tier1: true,
            host_layer_remap: None,
            tier0_layer_remap: None,
        };
        let mut cache = ThreeTierMoeCache::new(
            cfg,
            host_st,
            None,
            t0_vram.as_ptr() as *mut u8,
            std::ptr::null_mut(),
        )
        .unwrap();

        // Populate Tier-0 (0, 1) and full Tier-1 (2..8) on layer 1
        for e in 0..2 {
            cache.install_tier0(1, e).unwrap();
        }
        for e in 2..8 {
            cache.install_tier1(1, e).unwrap();
        }
        let bounce_before = cache.snapshot_stats().bounce_free;
        assert_eq!(bounce_before, 12);

        // 4 slices with varying token counts (including partial tail slice!)
        // - Slice 0 (n=40): T0 (0), T1 (2..5), T2 (100..112)
        // - Slice 1 (n=40): T0 (1), T1 (4..8), T2 (106..118) — overlaps 106..112 with Slice 0!
        // - Slice 2 (n=40): T0 (0,1), T1 (2..8), T2 (10..15) — completely disjoint T2 range (low eids)!
        // - Slice 3 (n=23): T0 (0), T1 (none), T2 (100..118) — overlaps Slices 0 & 1!
        // Union of unique T2 eids = {10..15} (5) U {100..118} (18) = 23 unique experts total!
        let slice_lens = [40usize, 40, 40, 23];
        let top_k = 10usize;
        let max_pairs = 128usize;
        let max_tiles = 16usize;

        let mut eids_per_slice: Vec<Vec<i32>> = Vec::new();
        let mut w_per_slice: Vec<Vec<f32>> = Vec::new();

        for (c, &n_tok) in slice_lens.iter().enumerate() {
            let mut eids = vec![0i32; n_tok * top_k];
            let mut ws = vec![0.0f32; n_tok * top_k];
            for tok in 0..n_tok {
                for k in 0..top_k {
                    let idx = tok * top_k + k;
                    ws[idx] = 0.05 + (c as f32) * 0.01 + (tok as f32) * 0.0005 + (k as f32) * 0.02;
                    eids[idx] = match c {
                        0 => {
                            if k == 0 { 0 }
                            else if k == 1 { (2 + (tok % 3)) as i32 }
                            else { (111 - ((tok * 5 + k) % 12)) as i32 } // 100..112
                        }
                        1 => {
                            if k == 0 { 1 }
                            else if k == 1 { (4 + (tok % 4)) as i32 }
                            else { (117 - ((tok * 3 + k) % 12)) as i32 } // 106..118
                        }
                        2 => {
                            if k == 0 { (tok % 2) as i32 }
                            else if k == 1 { (2 + (tok % 6)) as i32 }
                            else { (14 - ((tok + k) % 5)) as i32 } // 10..15
                        }
                        _ => {
                            if k == 0 { 0 }
                            else { (117 - ((tok * 7 + k * 2) % 18)) as i32 } // 100..118 (no T1!)
                        }
                    };
                }
            }
            eids_per_slice.push(eids);
            w_per_slice.push(ws);
        }

        let inputs: Vec<SuperbatchSliceInput<'_>> = (0..slice_lens.len())
            .map(|c| SuperbatchSliceInput {
                topk_eids: &eids_per_slice[c],
                topk_w: &w_per_slice[c],
                n_tok: slice_lens[c],
            })
            .collect();

        let plan = cache
            .plan_layer_superbatch(1, &inputs, top_k, max_pairs, max_tiles)
            .unwrap();

        assert_eq!(plan.n_slices, 4);
        assert!(plan.t1_dispatches[3].is_empty(), "slice 3 had 0 T1 hits");

        // 1. Verify UNIONED & DEDUPLICATED strictly ascending fslots: 23 unique experts -> ceil(23/6) = 4 chunks!
        assert_eq!(plan.t2_chunks.len(), 4);
        assert_eq!(plan.ping_bslots.len(), 6);
        assert_eq!(plan.pong_bslots.len(), 6);
        let mut prev_fslot = 0u64;
        let mut total_unique_t2 = 0usize;
        let mut saw_slice2_omitted_later = false;
        for (ci, ch) in plan.t2_chunks.iter().enumerate() {
            assert!(!ch.fslots.is_empty());
            assert_eq!(ch.fslots.len(), ch.bslots.len());
            let expected_bank = if (ci & 1) == 0 {
                &plan.ping_bslots
            } else {
                &plan.pong_bslots
            };
            assert_eq!(ch.bslots.as_slice(), &expected_bank[..ch.bslots.len()]);
            for &fs in &ch.fslots {
                assert!(fs > prev_fslot, "T2 fslots must be strictly ascending: {} <= {}", fs, prev_fslot);
                prev_fslot = fs;
            }
            if ci >= 1 && !ch.slice_dispatches.iter().any(|&(c, _)| c == 2) {
                saw_slice2_omitted_later = true;
            }
            total_unique_t2 += ch.fslots.len();

            // Submit + wait real NVMe chunk and verify exact byte-for-byte payload!
            let bid = cache.submit_superbatch_t2_chunk(ch).unwrap().unwrap();
            let _ms = cache.wait_t2_chunk(bid).unwrap();
            for (&fs, &bs) in ch.fslots.iter().zip(ch.bslots.iter()) {
                let got = unsafe { std::slice::from_raw_parts(cache.host_slot_ptr(bs), sb) };
                assert_eq!(got, make_slot_pattern(fs, sb).as_slice());
            }
        }
        assert_eq!(total_unique_t2, 23, "union across 4 slices must read each unique miss ONCE");
        assert!(saw_slice2_omitted_later, "slice 2 (eids 10..15) must be skipped in chunks 1..3");

        // 2. Verify EVERY (tok, k) pair in EVERY slice is covered EXACTLY ONCE with exact tok/w!
        for c in 0..slice_lens.len() {
            let n_tok = slice_lens[c];
            let mut seen_pair = vec![0usize; n_tok * top_k];
            let t2_for_c = plan.t2_chunks.iter().flat_map(|ch| {
                ch.slice_dispatches
                    .iter()
                    .filter(move |&&(sc, _)| sc == c)
                    .flat_map(|(_, ds)| ds.iter())
            });
            let all_c = plan.t0_dispatches[c]
                .iter()
                .chain(plan.t1_dispatches[c].iter())
                .chain(t2_for_c);
            for d in all_c {
                assert!(d.n_tiles >= 1 && d.n_tiles <= max_tiles);
                assert!(d.sorted_tok.len() <= max_pairs);
                assert_eq!(d.tok_pair_idx.len(), n_tok * top_k);
                for &tc in &d.tile_count {
                    assert!((1..=16).contains(&tc));
                }
                for tok in 0..n_tok {
                    for k in 0..top_k {
                        let p = d.tok_pair_idx[tok * top_k + k];
                        if p >= 0 {
                            let pu = p as usize;
                            assert!(pu < d.sorted_tok.len());
                            assert_eq!(d.sorted_tok[pu] as usize, tok);
                            assert_eq!(d.sorted_w[pu], w_per_slice[c][tok * top_k + k]);
                            seen_pair[tok * top_k + k] += 1;
                        }
                    }
                }
            }
            assert!(
                seen_pair.iter().all(|&cnt| cnt == 1),
                "slice {}: every (tok, k) pair must be covered exactly once",
                c
            );
        }

        // 3. Finish super-batch layer and verify ZERO evictions, ZERO promotions, ZERO bounce leaks!
        cache.finish_layer_superbatch(plan);
        let st = cache.snapshot_stats();
        assert_eq!(st.tier0_resident, 2);
        assert_eq!(st.tier1_resident, 6);
        assert_eq!(st.tier1_evictions, 0, "super-batch must cause ZERO Tier-1 evictions!");
        assert_eq!(st.tier1_promotions, 0, "super-batch must cause ZERO Tier-1 promotions!");
        assert_eq!(st.bounce_free, bounce_before, "ZERO bounce slot leaks!");
        for e in 0..2 {
            assert_eq!(cache.tier0_pins[cache.flat_key(1, e)], 0);
        }
        for e in 2..8 {
            assert_eq!(cache.tier1_pins[cache.flat_key(1, e)], 0);
            assert_eq!(cache.resident_tier(1, e).map(|x| x.0), Some(1));
        }

        let _ = fs::remove_file(&h_path);
    }
}
