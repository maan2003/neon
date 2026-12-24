//! Zero-Python NemoChonk-Nano-95B-A7B-Preview Rust AOT Forward Engine.
//!
//! Orchestrates the full 40-layer forward pass (`embed` -> `nonmoe_run` -> 28× 3-way parallel
//! `AMD:0` + `AMD:1` + `NVMe` ShortcutMoE -> `head` -> optional `taps_cat`) plus speculative
//! `commit_linear` / `commit_tree` / `compact_kv` with hardware `/dev/kfd` synchronization.

#![allow(dead_code)]

use crate::drafter::DFlash2Drafter;
use crate::kfd::{is_host_device, wc_sfence, AllocKind, KfdBuffer, KfdRuntime, Sdma6Builder};
use crate::manifest::{
    ForwardStepSpec, GroupedSlotsSpec, Manifest, NemoChonkEngineManifest, PrefillBundleSpec,
    TreeBundleSpec,
};
use crate::moe_cache::{
    detect_experts_bin_abi, EvictionPolicy, GroupedDispatch, MoeCacheConfig, SuperbatchSliceInput,
    ThreeTierMoeCache,
};
use crate::nvme::NvmeExpertStreamer;
use crate::runner::{measure_manifest_vram_scratch, AotGraphRunner, EmbedTrellisStager, SharedGraphMemory};
use crate::safetensors::{ParallelSafetensorsLoader, SafetensorsStore};
use crate::sam::SuffixAutomatonDraft;
use crate::tree::{
    choose_dynamic_tree_size, compute_ddtree_reach, graft_sam_into_ddtree,
    make_branching_sam_ddtree, make_linear_ddtree, prune_ddtree, verify_tree_greedy_masked, DDTree,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const GPU_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Default, Clone)]
pub struct ForwardPhaseTiming {
    pub embed_ms: f64,
    pub nonmoe_ms: f64,
    pub moe_prep_ms: f64,
    pub moe_plan_ms: f64,
    pub moe_mix_a0_ms: f64,
    pub nvme_wait_ms: f64,
    pub moe_t2_a1_ms: f64,
    pub moe_epi_ms: f64,
    pub head_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ForwardOutput {
    pub argmax_tokens: Vec<i32>,
    pub logits_f32: Option<Vec<f32>>,
    pub timing: ForwardPhaseTiming,
}

pub struct EngineLoadOptions {
    pub bundle_dir: PathBuf,
    pub model_dir: PathBuf,
    pub experts_bin: PathBuf,
    pub tier0_experts_bin: Option<PathBuf>,
    pub hot_profile: Option<PathBuf>,
    pub tier0_capacity: Option<usize>,
    pub tier1_capacity: Option<usize>,
    pub bounce_capacity: Option<usize>,
    pub n_io_threads: i32,
    pub prefer_uring: bool,
    pub load_workers: usize,
    pub tree_sizes_filter: Option<Vec<usize>>,
    pub drafter_dir: Option<PathBuf>,
    pub promote_min_hits: u32,
    pub eviction_policy: EvictionPolicy,
    pub spec_max_reads: usize,
    pub spec_max_rank: usize,
    pub spec_depth: usize,
    pub spec_l2_rank: usize,
    pub spec_l3_rank: usize,
    pub defer_heat: bool,
}

enum LoadedStep {
    NonMoeRun {
        tap_indices: Vec<usize>,
        fused_next_moe_layer: Option<usize>,
        dense: AotGraphRunner,
        sparse: Option<AotGraphRunner>,
    },
    MoeLayer {
        layer_idx: usize,
        moe_layer_idx: usize,
        tap_idx: Option<usize>,
        prep: Option<AotGraphRunner>,
        a0_dense: AotGraphRunner,
        a0_sparse: Option<AotGraphRunner>,
        epi: AotGraphRunner,
        epi_next_prep: Option<AotGraphRunner>,
    },
}

struct LoadedTreeBundle {
    spec: TreeBundleSpec,
    embed: AotGraphRunner,
    steps: Vec<LoadedStep>,
    moe_a1_t1: AotGraphRunner,
    moe_a1_t2_add: AotGraphRunner,
    moe_a1_t2_only: AotGraphRunner,
    head: Option<AotGraphRunner>,
    head_argmax: Option<AotGraphRunner>,
    taps_cat: Option<AotGraphRunner>,
    commit_linear: Option<AotGraphRunner>,
    commit_tree: Option<AotGraphRunner>,
    compact_kv: Option<AotGraphRunner>,
}

struct LoadedPrefillBundle {
    spec: PrefillBundleSpec,
    embed: AotGraphRunner,
    steps: Vec<LoadedStep>,
    moe_t0_grp_set: AotGraphRunner,
    moe_t0_grp_add: AotGraphRunner,
    moe_a1_grp_set: AotGraphRunner,
    moe_a1_grp_add: AotGraphRunner,
    head_last_argmax: AotGraphRunner,
}

struct PrefixCheckpoint {
    dev_idx: usize,
    host_buf: KfdBuffer,
    sig_buf: KfdBuffer,
    sig_val: u32,
    /// `(slot_va, host_offset, size_bytes)` for all mutable target GDP + drafter KV slots on `AMD:0`.
    regions: Vec<(u64, usize, usize)>,
    tokens: Vec<i32>,
    first_tok: i32,
}

/// Reusable hardware-SDMA6 host staging arena for layer-outer super-batch prefill.
/// Allocated lazily on `AMD:0` as `HostCachedGtt` (WB-cached on CPU, ~10-12 GB/s PCIe SDMA6 DMA!)
/// so we NEVER CPU-read from `VramRebar` or WC `HostUncachedGtt` buffers.
struct SuperbatchScratch {
    dev_idx: usize,
    cap_slices: usize,
    batch_size: usize,
    streams_stride: usize,
    ushared_stride: usize,
    z0_stride: usize,
    zin_stride: usize,
    streams_row_bytes: usize,
    ushared_row_bytes: usize,
    z0_row_bytes: usize,
    zin_row_bytes: usize,
    zram_row_bytes: usize,
    host_buf: KfdBuffer,
    sig_buf: KfdBuffer,
    sig_val: u32,
    off_streams: usize,
    off_mid: usize,
    off_ushared: usize,
    off_z0: usize,
    off_zin: usize,
    off_zero_z0: usize,
    off_scratch_zram: usize,
}

impl SuperbatchScratch {
    #[inline]
    fn streams_va(&self, c: usize) -> u64 {
        self.host_buf.va + (self.off_streams + c * self.streams_stride) as u64
    }

    #[inline]
    fn mid_va(&self, c: usize) -> u64 {
        self.host_buf.va + (self.off_mid + c * self.streams_stride) as u64
    }

    #[inline]
    fn ushared_va(&self, c: usize) -> u64 {
        self.host_buf.va + (self.off_ushared + c * self.ushared_stride) as u64
    }

    #[inline]
    fn z0_va(&self, c: usize) -> u64 {
        self.host_buf.va + (self.off_z0 + c * self.z0_stride) as u64
    }

    #[inline]
    fn zin_va(&self, c: usize) -> u64 {
        self.host_buf.va + (self.off_zin + c * self.zin_stride) as u64
    }

    #[inline]
    fn zero_z0_va(&self) -> u64 {
        self.host_buf.va + self.off_zero_z0 as u64
    }

    #[inline]
    fn scratch_zram_va(&self) -> u64 {
        self.host_buf.va + self.off_scratch_zram as u64
    }

    fn zin_slice(&self, c: usize, nbytes: usize) -> Result<&[u8], String> {
        let base = self.off_zin + c * self.zin_stride;
        let full = self.host_buf.slice()?;
        if base + nbytes > full.len() {
            return Err(format!(
                "SuperbatchScratch::zin_slice out of bounds: {}+{} > {}",
                base,
                nbytes,
                full.len()
            ));
        }
        Ok(&full[base..base + nbytes])
    }

    fn scratch_zram_f32(&self, n_f32: usize) -> Result<&[f32], String> {
        let nbytes = n_f32 * 4;
        let base = self.off_scratch_zram;
        let full = self.host_buf.slice()?;
        if base + nbytes > full.len() {
            return Err(format!(
                "SuperbatchScratch::scratch_zram_f32 out of bounds: {}+{} > {}",
                base,
                nbytes,
                full.len()
            ));
        }
        // `off_scratch_zram` is 256-byte aligned and `host_buf` is page-aligned.
        let ptr = unsafe { full.as_ptr().add(base) as *const f32 };
        Ok(unsafe { std::slice::from_raw_parts(ptr, n_f32) })
    }

    fn sdma_copies(
        &mut self,
        rt: &mut KfdRuntime,
        copies: &[(u64, u64, usize)],
    ) -> Result<f64, String> {
        if !copies.iter().any(|&(_, _, n)| n > 0) {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        self.sig_val = self.sig_val.wrapping_add(1);
        if self.sig_val == 0 {
            self.sig_buf.write_u64_volatile(0, 0);
            wc_sfence();
            self.sig_val = 1;
        }
        let target_val = self.sig_val;
        let mut sb = Sdma6Builder::new();
        sb.memory_barrier();
        for &(dst_va, src_va, nbytes) in copies {
            if nbytes > 0 {
                sb.copy_linear(dst_va, src_va, nbytes);
            }
        }
        sb.memory_barrier();
        sb.signal_ex(self.sig_buf.va, target_val, true);

        let dev = &mut rt.devices[self.dev_idx];
        dev.ensure_sdma_queue()?.submit_sdma6(&sb.dwords)?;
        dev.wait_signal(&self.sig_buf, 0, target_val as u64, GPU_TIMEOUT)?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }
}

/// Mid-pass cache-aware subtree pruning context (100% bit-exact lossless!).
///
/// Before `plan_layer(ml)` at each MoE layer, evaluates whether any alive non-root subtree `v >= 1`
/// triggers cold NVMe misses whose marginal wall-clock cost exceeds the expected token value
/// `sum_{u in subtree(v)} reach[u] / target_tps`. Pruning a closed subtree masks its `topk_eids`
/// to `-1` for layers `ml..28` (skipping NVMe, T0/T1 GPU work, and prefetching) while leaving
/// every surviving node's ancestor chain 100% bit-exact intact.
pub struct MidPassPruneCtx {
    pub parent_idx: Vec<i32>,
    pub reach: Vec<f64>,
    pub alive: Vec<bool>,
    pub mult: f64,
    pub target_tps: f64,
    pub miss_per_node_layer: f64,
    pub nvme_ms_per_miss: f64,
    pub pruned_nodes: usize,
    pub saved_misses: usize,
}

impl MidPassPruneCtx {
    pub fn new(
        tree: &DDTree,
        alpha: f64,
        mult: f64,
        target_tps: f64,
        miss_per_node_layer: f64,
        nvme_ms_per_miss: f64,
    ) -> Self {
        let reach_raw = compute_ddtree_reach(tree);
        let reach: Vec<f64> = reach_raw
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                if i == 0 {
                    1.0
                } else if r > 0.0 {
                    r.powf(alpha)
                } else {
                    0.0
                }
            })
            .collect();
        let t = tree.t_tree;
        Self {
            parent_idx: tree.parent_idx.clone(),
            reach,
            alive: vec![true; t],
            mult,
            target_tps: target_tps.max(8.0),
            miss_per_node_layer: miss_per_node_layer.clamp(0.05, 2.5),
            nvme_ms_per_miss: nvme_ms_per_miss.clamp(0.45, 1.80),
            pruned_nodes: 0,
            saved_misses: 0,
        }
    }

    pub fn new_sam(
        tree: &DDTree,
        mlen: usize,
        mult: f64,
        target_tps: f64,
        miss_per_node_layer: f64,
        nvme_ms_per_miss: f64,
    ) -> Self {
        let decay = if mlen >= 12 {
            0.92f64
        } else if mlen >= 8 {
            0.84f64
        } else {
            0.78f64
        };
        let t = tree.t_tree;
        let reach: Vec<f64> = (0..t)
            .map(|i| if i == 0 { 1.0 } else { decay.powi(tree.depth[i] as i32) })
            .collect();
        Self {
            parent_idx: tree.parent_idx.clone(),
            reach,
            alive: vec![true; t],
            mult,
            target_tps: target_tps.max(8.0),
            miss_per_node_layer: miss_per_node_layer.clamp(0.05, 2.5),
            nvme_ms_per_miss: nvme_ms_per_miss.clamp(0.45, 1.80),
            pruned_nodes: 0,
            saved_misses: 0,
        }
    }

    /// Evaluate and greedily prune unprofitable cold subtrees before `plan_layer(ml)`.
    /// Masks pruned nodes' `topk_eids` to `-1` in place.
    pub fn prune_before_layer(
        &mut self,
        moe_cache: &ThreeTierMoeCache,
        ml: usize,
        n_moe_layers: usize,
        top_k: usize,
        topk_eids: &mut [i32],
    ) {
        let t = self.alive.len();
        if t <= 1 || self.mult <= 0.0 {
            return;
        }
        // First mask any nodes already pruned on earlier layers.
        for u in 1..t {
            if !self.alive[u] {
                let base = u * top_k;
                for k in 0..top_k {
                    topk_eids[base + k] = -1;
                }
            }
        }

        let rem_future = n_moe_layers.saturating_sub(ml + 1) as f64;
        // Precompute subtree membership bitmask (t <= 16 fits in u32!)
        let mut sub_mask = [0u32; 32];
        for u in 0..t.min(32) {
            let mut cur = u as i32;
            while cur >= 0 && (cur as usize) < t {
                sub_mask[cur as usize] |= 1u32 << u;
                cur = self.parent_idx[cur as usize];
            }
        }

        loop {
            // Collect per-node cold misses among currently alive nodes.
            let mut best_v: Option<usize> = None;
            let mut best_ratio = 1.0f64; // > 1.0 means cost * mult > value (unprofitable!)
            let mut best_saved = 0usize;

            // Count how many alive nodes outside each subtree need each cold eid.
            // Fast O(T * top_k) since T <= 16, top_k == 10!
            let mut alive_cold: [([i32; 16], usize); 32] = [([-1; 16], 0); 32];
            for u in 0..t.min(32) {
                if !self.alive[u] {
                    continue;
                }
                let base = u * top_k;
                let mut cnt = 0usize;
                for k in 0..top_k {
                    let eid = topk_eids[base + k];
                    if eid >= 0 && moe_cache.is_miss_for_pruning(ml, eid) {
                        // Dedup within node u
                        if !alive_cold[u].0[..cnt].contains(&eid) && cnt < 16 {
                            alive_cold[u].0[cnt] = eid;
                            cnt += 1;
                        }
                    }
                }
                alive_cold[u].1 = cnt;
            }

            for v in 1..t.min(32) {
                if !self.alive[v] {
                    continue;
                }
                let sm = sub_mask[v];
                // Compute unique cold eids in subtree(v) not needed by any alive node outside subtree(v)
                let mut sub_eids = [-1i32; 64];
                let mut n_sub_eids = 0usize;
                let mut sub_nodes = 0usize;
                let mut delta_reach = 0.0f64;
                for u in 1..t.min(32) {
                    if !self.alive[u] || ((sm & (1u32 << u)) == 0) {
                        continue;
                    }
                    sub_nodes += 1;
                    delta_reach += self.reach[u];
                    let (ref arr, cnt) = alive_cold[u];
                    for &eid in &arr[..cnt] {
                        if !sub_eids[..n_sub_eids].contains(&eid) && n_sub_eids < 64 {
                            sub_eids[n_sub_eids] = eid;
                            n_sub_eids += 1;
                        }
                    }
                }
                if n_sub_eids == 0 || sub_nodes == 0 {
                    continue;
                }
                let mut marginal_misses = 0usize;
                for &eid in &sub_eids[..n_sub_eids] {
                    let mut needed_outside = false;
                    for u in 0..t.min(32) {
                        if !self.alive[u] || ((sm & (1u32 << u)) != 0) {
                            continue;
                        }
                        let (ref arr, cnt) = alive_cold[u];
                        if arr[..cnt].contains(&eid) {
                            needed_outside = true;
                            break;
                        }
                    }
                    if !needed_outside {
                        marginal_misses += 1;
                    }
                }
                if marginal_misses == 0 {
                    continue;
                }
                let est_future_misses = (sub_nodes as f64) * self.miss_per_node_layer * rem_future;
                let marginal_cost_ms =
                    (marginal_misses as f64 + est_future_misses) * self.nvme_ms_per_miss;
                let value_ms = (delta_reach / self.target_tps) * 1000.0;
                let ratio = (marginal_cost_ms * self.mult) / value_ms.max(1e-6);
                if ratio > best_ratio {
                    best_ratio = ratio;
                    best_v = Some(v);
                    best_saved = marginal_misses;
                }
            }

            if let Some(v) = best_v {
                let sm = sub_mask[v];
                for u in 1..t.min(32) {
                    if self.alive[u] && ((sm & (1u32 << u)) != 0) {
                        self.alive[u] = false;
                        self.pruned_nodes += 1;
                        let base = u * top_k;
                        for k in 0..top_k {
                            topk_eids[base + k] = -1;
                        }
                    }
                }
                self.saved_misses += best_saved;
            } else {
                break;
            }
        }
    }
}

pub struct NemoChonkEngine {
    pub rt: KfdRuntime,
    pub manifest: NemoChonkEngineManifest,
    pub slots: HashMap<String, KfdBuffer>,
    pub slot_vas: HashMap<String, u64>,
    pub shared_mem: SharedGraphMemory,
    pub moe_cache: ThreeTierMoeCache,
    pub drafter: Option<DFlash2Drafter>,
    bundles: HashMap<usize, LoadedTreeBundle>,
    prefill_bundle: Option<LoadedPrefillBundle>,
    pub use_batched_prefill: bool,
    pub superbatch_max_tokens: usize,
    pub disable_sparse: bool,
    pub use_pipeline: bool,
    pub use_exact_prefetch: bool,
    pub exact_min_t2: usize,
    pub cost_exp: f64,
    pub prune_cold_mult: f64,
    pub prune_sam: bool,
    pub sam_min_mlen: usize,
    pub sam_t16_mlen: usize,
    pub sam_graft_mlen: usize,
    pub seen_tokens: usize,
    pub same_device: bool,
    pub zero_copy_xchg: bool,
    pub vram_dev_idx: usize,
    pub spec_max_reads: usize,
    pub spec_max_rank: usize,
    pub spec_depth: usize,
    pub spec_l2_rank: usize,
    pub spec_l3_rank: usize,
    pub mid_turn_promote_t0: usize,
    cost_draft_ema: f64,
    cost_fixed_ema: f64,
    cost_scale_ema: f64,
    step_tps_ema: f64,
    miss_per_node_layer_ema: f64,
    nvme_ms_per_miss_ema: f64,
    // Reusable scratch vectors for `plan_layer`
    t0_slots_buf: Vec<i32>,
    t1_slots_buf: Vec<i32>,
    t2_slots_buf: Vec<i32>,
    saved_zin_buf: Vec<u8>,
    saved_w_buf: Vec<u8>,
    last_step_topk: Vec<(usize, Vec<i32>)>,
    prefix_ckpt: Option<PrefixCheckpoint>,
    last_live_tokens: Vec<i32>,
    superbatch_scratch: Option<SuperbatchScratch>,
}

impl NemoChonkEngine {
    pub fn load(opts: EngineLoadOptions) -> Result<Self, String> {
        let t_all = Instant::now();
        let manifest = NemoChonkEngineManifest::load(&opts.bundle_dir.join("engine.json"))?;
        let mut rt = KfdRuntime::open()?;
        eprintln!(
            "[nemochonk-rs] Opened /dev/kfd v{}.{} with {} GPU(s):",
            rt.kfd_version.0,
            rt.kfd_version.1,
            rt.devices.len()
        );
        for (i, d) in rt.devices.iter().enumerate() {
            eprintln!(
                "  AMD:{} -> {} (gpu_id={}, renderD{}, CUs={})",
                i,
                d.topo.arch,
                d.topo.gpu_id,
                d.topo.drm_render_minor,
                d.topo.cu_count()
            );
        }

        let vram_dev_idx = rt.device_index(&manifest.vram_device)?;
        let ram_dev_idx = rt.device_index(&manifest.ram_device).unwrap_or(vram_dev_idx);
        let same_device = vram_dev_idx == ram_dev_idx;

        let store = SafetensorsStore::open_dir(&opts.model_dir)?;
        let st_loader = ParallelSafetensorsLoader::new(&store, opts.load_workers.max(1))?;

        // Detect host & optional Tier-0 experts.bin ABI (supports Hybrid K=3 VRAM + K=2 Host!)
        let (host_k_bits, host_slot_bytes, host_remap) = detect_experts_bin_abi(&opts.experts_bin);
        let t0_bin_path = opts
            .tier0_experts_bin
            .as_deref()
            .unwrap_or(opts.experts_bin.as_path());
        let (t0_k_bits, t0_slot_bytes, t0_remap) = detect_experts_bin_abi(t0_bin_path);
        eprintln!(
            "[nemochonk-rs] Experts ABI: Tier-0 K={} ({} B/slot), Host K={} ({} B/slot)",
            t0_k_bits, t0_slot_bytes, host_k_bits, host_slot_bytes
        );

        let tier0_cap = opts.tier0_capacity.unwrap_or(manifest.tier0_capacity);
        let tier1_cap = opts.tier1_capacity.unwrap_or(manifest.tier1_capacity);
        let bounce_cap = opts.bounce_capacity.unwrap_or(manifest.bounce_capacity);

        let selected_ts: Vec<usize> = match &opts.tree_sizes_filter {
            Some(f) => f.clone(),
            None => {
                let mut v: Vec<usize> = manifest.tree_bundles.keys().copied().collect();
                v.sort_unstable();
                v
            }
        };
        let mut allowed_ts: std::collections::HashSet<usize> = selected_ts.iter().copied().collect();
        if let Some(ref pb) = manifest.prefill_bundle {
            allowed_ts.insert(pb.batch_size);
        }
        let max_dec_t = selected_ts.iter().copied().max().unwrap_or(1);
        let skip_logits = opts.drafter_dir.is_some();

        fn parse_slot_t(name: &str) -> Option<(&str, usize)> {
            let (pref, tail) = name.rsplit_once("_t")?;
            let tv = tail.parse::<usize>().ok()?;
            Some((pref, tv))
        }

        // 1. Allocate ONLY active shared runtime_slots (skips dead T=6/8/16 slots + logits_io + aliases verify_*!)
        let mut slots: HashMap<String, KfdBuffer> = HashMap::with_capacity(manifest.shared_slots.len());
        let mut slot_vas: HashMap<String, u64> = HashMap::with_capacity(manifest.shared_slots.len());
        let mut deferred_verify_aliases: Vec<(String, String)> = Vec::new();
        let mut skipped_slot_bytes: usize = 0;

        for spec in &manifest.shared_slots {
            if let Some((pref, tv)) = parse_slot_t(&spec.name) {
                if !allowed_ts.contains(&tv) {
                    skipped_slot_bytes += spec.size_bytes;
                    continue;
                }
                if skip_logits && pref == "logits_io" {
                    skipped_slot_bytes += spec.size_bytes;
                    continue;
                }
                // Alias verify_{k,v,b,d,cw}_{li}_t<T> across T in selected_ts onto max_dec_t!
                if pref.starts_with("verify_") && tv < max_dec_t && selected_ts.contains(&tv) {
                    deferred_verify_aliases.push((spec.name.clone(), format!("{}_t{}", pref, max_dec_t)));
                    skipped_slot_bytes += spec.size_bytes;
                    continue;
                }
            }
            let dev_idx = rt.device_index(&spec.device).unwrap_or(vram_dev_idx);
            let is_host = spec.host || is_host_device(&spec.device);
            let size = if spec.name == "tier0_bank" {
                (tier0_cap * t0_slot_bytes).max(spec.size_bytes)
            } else if spec.name == "host_bank" {
                ((tier1_cap + bounce_cap) * host_slot_bytes).max(spec.size_bytes)
            } else {
                spec.size_bytes
            };

            let need_zero_vram = !is_host
                && !spec.name.ends_with("_bank")
                && (spec.cpu_access
                    || spec.name.starts_with("conv_state_")
                    || spec.name.starts_with("recur_state_")
                    || spec.name.starts_with("snap_recur_")
                    || spec.name.starts_with("key_cache_")
                    || spec.name.starts_with("value_cache_")
                    || spec.name.starts_with("idx_k_cache_")
                    || spec.name.starts_with("verify_")
                    || spec.name.starts_with("streams_")
                    || spec.name.starts_with("tap_stream_")
                    || spec.name.starts_with("taps_io_")
                    || spec.name.starts_with("z0_")
                    || spec.name.starts_with("u_shared_"));

            let kind = if spec.name == "host_bank" {
                // Cached 4K-aligned USERPTR (55-60 GB/s DDR5 bandwidth on AMD:1 + O_DIRECT NVMe target!)
                AllocKind::HostUserptr
            } else if spec.name == "tier0_bank" {
                AllocKind::VramRebar
            } else if is_host && spec.name.starts_with("taps_io_") {
                // Host-pinned prefill taps buffer (e.g. taps_io_t256): GPU writes coherently, CPU reads at WB RAM speed!
                AllocKind::HostUserptrCoherent
            } else if is_host && spec.uncached {
                AllocKind::HostUncachedGtt
            } else if is_host {
                AllocKind::HostUserptrCoherent
            } else if need_zero_vram {
                AllocKind::VramRebar
            } else {
                AllocKind::VramDeviceOnly
            };

            let mut kbuf = rt.devices[dev_idx].alloc(size, kind)?;
            if !spec.name.ends_with("_bank") && kbuf.cpu_ptr.is_some() {
                kbuf.slice_mut()?.fill(0);
            }
            // Map cross-GPU host/exchange buffers to both GPUs if dual-GPU
            let mut dual_mapped = false;
            if !same_device && is_host && spec.name != "host_bank" && !spec.name.starts_with("taps_io_") {
                let other = if dev_idx == vram_dev_idx { ram_dev_idx } else { vram_dev_idx };
                let gid = rt.devices[other].topo.gpu_id;
                dual_mapped = kbuf.map_to_gpu(gid).is_ok();
            }
            slot_vas.insert(spec.name.clone(), kbuf.va);
            slots.insert(spec.name.clone(), kbuf);
            if dual_mapped && (spec.name.starts_with("zin_a0_") || spec.name.starts_with("w_a0_") || spec.name.starts_with("zram_a0_")) {
                // Record dual-mapped *_a0 exchange slot; we'll alias *_a1 -> *_a0 below!
                let a1_name = spec.name.replacen("_a0_", "_a1_", 1);
                slot_vas.insert(format!("__dual_ok_{}", a1_name), 1);
            }
        }
        for (alias_name, target_name) in deferred_verify_aliases {
            if let Some(&tva) = slot_vas.get(&target_name) {
                slot_vas.insert(alias_name, tva);
            }
        }
        if skipped_slot_bytes > 0 {
            eprintln!(
                "[nemochonk-rs] Reclaimed {:.1} MiB VRAM via active-T slot filtering + verify aliasing",
                skipped_slot_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        // Alias dual-mapped cross-GPU exchange slots (*_a1 -> *_a0) to eliminate ALL WC CPU copy_slot_bytes!
        let mut zero_copy_xchg = false;
        if !same_device {
            let mut all_ok = true;
            let mut pairs: Vec<(String, u64)> = Vec::new();
            for &t_sz in &selected_ts {
                let tb = &manifest.tree_bundles[&t_sz];
                for (a0_s, a1_s) in [
                    (&tb.zin_a0_slot, &tb.zin_a1_slot),
                    (&tb.w_a0_slot, &tb.w_a1_slot),
                    (&tb.zram_a0_slot, &tb.zram_a1_slot),
                ] {
                    if a0_s != a1_s {
                        let ok_key = format!("__dual_ok_{}", a1_s);
                        if slot_vas.contains_key(&ok_key) {
                            if let Some(&va0) = slot_vas.get(a0_s) {
                                pairs.push((a1_s.clone(), va0));
                            }
                        } else {
                            all_ok = false;
                        }
                    }
                }
            }
            if let Some(ref pb) = manifest.prefill_bundle {
                for (a0_s, a1_s) in [
                    (&pb.zin_a0_slot, &pb.zin_a1_slot),
                    (&pb.zram_a0_slot, &pb.zram_a1_slot),
                ] {
                    if a0_s != a1_s {
                        let ok_key = format!("__dual_ok_{}", a1_s);
                        if slot_vas.contains_key(&ok_key) {
                            if let Some(&va0) = slot_vas.get(a0_s) {
                                pairs.push((a1_s.clone(), va0));
                            }
                        } else {
                            all_ok = false;
                        }
                    }
                }
            }
            slot_vas.retain(|k, _| !k.starts_with("__dual_ok_"));
            if all_ok && !pairs.is_empty() {
                for (a1_s, va0) in pairs {
                    slot_vas.insert(a1_s, va0);
                }
                zero_copy_xchg = true;
                eprintln!("[nemochonk-rs] Enabled zero-copy dual-GPU exchange aliasing (zin/w/zram: 0 WC CPU copies!)");
            }
        }

        // 2. Initialize 3-tier NVMe expert cache directly over `tier0_bank` & `host_bank` (ZERO copy!)
        let tier0_ptr = slots
            .get("tier0_bank")
            .and_then(|b| b.cpu_ptr)
            .unwrap_or(std::ptr::null_mut());
        let host_ptr = slots
            .get("host_bank")
            .and_then(|b| b.cpu_ptr)
            .unwrap_or(std::ptr::null_mut());

        let host_streamer = NvmeExpertStreamer::open(
            &opts.experts_bin,
            host_slot_bytes,
            opts.n_io_threads,
            opts.prefer_uring,
        )?;
        let tier0_streamer = if t0_bin_path != opts.experts_bin.as_path() {
            Some(NvmeExpertStreamer::open(
                t0_bin_path,
                t0_slot_bytes,
                opts.n_io_threads,
                opts.prefer_uring,
            )?)
        } else {
            None
        };

        let cache_cfg = MoeCacheConfig {
            num_moe_layers: manifest.n_moe_layers,
            experts_per_layer: manifest.n_experts,
            tier0_capacity: tier0_cap,
            tier1_capacity: tier1_cap,
            bounce_capacity: bounce_cap,
            host_slot_bytes,
            tier0_slot_bytes: t0_slot_bytes,
            promote_min_hits: opts.promote_min_hits.max(1),
            heat_decay_interval: 262_144,
            eviction_policy: opts.eviction_policy,
            auto_promote_tier1: true,
            host_layer_remap: host_remap.clone(),
            tier0_layer_remap: t0_remap,
        };
        let mut moe_cache = ThreeTierMoeCache::new(
            cache_cfg,
            host_streamer,
            tier0_streamer,
            tier0_ptr,
            host_ptr,
        )?;

        // Preload hot_profile.json (if supplied) into Tier-0 VRAM & Tier-1 DDR5!
        if let Some(ref prof_path) = opts.hot_profile {
            let t_pre = Instant::now();
            let pairs = ThreeTierMoeCache::load_hot_profile(prof_path, host_remap.is_some())?;
            let t0_end = tier0_cap.min(pairs.len());
            let t1_end = (t0_end + tier1_cap).min(pairs.len());
            let (lt0, lt1) = moe_cache.preload_experts(&pairs[..t0_end], &pairs[t0_end..t1_end], 32)?;
            let gb = (lt0 * t0_slot_bytes + lt1 * host_slot_bytes) as f64 / 1e9;
            let dt = t_pre.elapsed().as_secs_f64();
            eprintln!(
                "[nemochonk-rs] Preloaded {} T0 (K={}) + {} T1 (K={}) experts ({:.2} GB) via {} (O_DIRECT={}) in {:.2}s ({:.2} GB/s)",
                lt0,
                t0_k_bits,
                lt1,
                host_k_bits,
                gb,
                moe_cache.streamer.backend(),
                moe_cache.streamer.is_direct(),
                dt,
                gb / dt.max(1e-6),
            );
        }

        // 3. Pre-measure max VRAM scratch across all selected subgraphs so ONE shared arena serves them all!
        let mut shared_mem = SharedGraphMemory::new();
        // Initialize on-demand embed_tokens.trellis stager (frees 610 MB of pinned HostUserptr RAM for Tier-1!)
        if let Some(emb_info) = store.tensors.get("model.language_model.embed_tokens.trellis") {
            let vocab = manifest.vocab_size.max(1);
            if emb_info.nbytes > 0 && emb_info.nbytes % vocab == 0 {
                let row_bytes = emb_info.nbytes / vocab;
                let max_rows = manifest
                    .prefill_bundle
                    .as_ref()
                    .map(|pb| pb.batch_size)
                    .unwrap_or(16)
                    .max(max_dec_t);
                let stager = EmbedTrellisStager::new(
                    &mut rt,
                    vram_dev_idx,
                    &emb_info.shard_path,
                    emb_info.abs_offset,
                    vocab,
                    row_bytes,
                    max_rows,
                )?;
                eprintln!(
                    "[nemochonk-rs] Enabled on-demand embed_tokens stager ({} rows x {} B = {:.2} MiB vs {:.1} MiB pinned!)",
                    max_rows,
                    row_bytes,
                    (max_rows * row_bytes) as f64 / (1024.0 * 1024.0),
                    emb_info.nbytes as f64 / (1024.0 * 1024.0),
                );
                shared_mem.embed_stage = Some(stager);
            }
        }

        let mut max_scratch_by_dev: HashMap<usize, usize> = HashMap::new();
        let mut scan_dir = |rel: &str| -> Result<(), String> {
            let m = Manifest::load(&opts.bundle_dir.join(rel).join("manifest.json"))?;
            for (di, sz) in measure_manifest_vram_scratch(&m) {
                let e = max_scratch_by_dev.entry(di).or_insert(0);
                *e = (*e).max(sz);
            }
            Ok(())
        };

        for &t_sz in &selected_ts {
            let tb = manifest
                .tree_bundles
                .get(&t_sz)
                .ok_or_else(|| format!("bundle missing tree_size T={}", t_sz))?;
            scan_dir(&tb.embed_dir)?;
            scan_dir(&tb.moe_a1_t1_dir)?;
            scan_dir(&tb.moe_a1_t2_add_dir)?;
            scan_dir(&tb.moe_a1_t2_only_dir)?;
            if let Some(ref d) = tb.head_dir {
                scan_dir(d)?;
            }
            if let Some(ref d) = tb.head_argmax_dir {
                scan_dir(d)?;
            }
            if let Some(ref d) = tb.taps_cat_dir {
                scan_dir(d)?;
            }
            if let Some(ref d) = tb.commit_linear_dir {
                scan_dir(d)?;
            }
            if let Some(ref d) = tb.commit_tree_dir {
                scan_dir(d)?;
            }
            if let Some(ref d) = tb.compact_kv_dir {
                scan_dir(d)?;
            }
            for st in &tb.steps {
                match st {
                    ForwardStepSpec::NonMoeRun { dense_dir, sparse_dir, .. } => {
                        scan_dir(dense_dir)?;
                        if let Some(ref sd) = sparse_dir {
                            scan_dir(sd)?;
                        }
                    }
                    ForwardStepSpec::MoeLayer {
                        prep_dir,
                        a0_dense_dir,
                        a0_sparse_dir,
                        epi_dir,
                        epi_next_prep_dir,
                        ..
                    } => {
                        if let Some(ref pd) = prep_dir {
                            scan_dir(pd)?;
                        }
                        scan_dir(a0_dense_dir)?;
                        if let Some(ref sd) = a0_sparse_dir {
                            scan_dir(sd)?;
                        }
                        scan_dir(epi_dir)?;
                        if let Some(ref ed) = epi_next_prep_dir {
                            scan_dir(ed)?;
                        }
                    }
                }
            }
        }
        if let Some(ref pb) = manifest.prefill_bundle {
            scan_dir(&pb.embed_dir)?;
            scan_dir(&pb.moe_t0_grp_set_dir)?;
            scan_dir(&pb.moe_t0_grp_add_dir)?;
            scan_dir(&pb.moe_a1_grp_set_dir)?;
            scan_dir(&pb.moe_a1_grp_add_dir)?;
            scan_dir(&pb.head_last_argmax_dir)?;
            for st in &pb.steps {
                match st {
                    ForwardStepSpec::NonMoeRun { dense_dir, sparse_dir, .. } => {
                        scan_dir(dense_dir)?;
                        if let Some(ref sd) = sparse_dir {
                            scan_dir(sd)?;
                        }
                    }
                    ForwardStepSpec::MoeLayer {
                        prep_dir,
                        a0_dense_dir,
                        a0_sparse_dir,
                        epi_dir,
                        epi_next_prep_dir,
                        ..
                    } => {
                        if let Some(ref pd) = prep_dir {
                            scan_dir(pd)?;
                        }
                        scan_dir(a0_dense_dir)?;
                        if let Some(ref sd) = a0_sparse_dir {
                            scan_dir(sd)?;
                        }
                        scan_dir(epi_dir)?;
                        if let Some(ref ed) = epi_next_prep_dir {
                            scan_dir(ed)?;
                        }
                    }
                }
            }
        }
        for (di, sz) in max_scratch_by_dev {
            shared_mem.ensure_scratch_arena(&mut rt, di, sz)?;
        }

        // 4. Load all subgraphs sharing `shared_mem` (weights, kernels, scratch arena, private ring)!
        let load_g = |rt: &mut KfdRuntime, sm: &mut SharedGraphMemory, rel: &str| -> Result<AotGraphRunner, String> {
            AotGraphRunner::load_with_pool(
                rt,
                &opts.bundle_dir.join(rel),
                Some(&store),
                Some(&st_loader),
                Some(&slot_vas),
                Some(sm),
            )
        };

        let mut bundles = HashMap::new();
        for &t_sz in &selected_ts {
            let tb = manifest.tree_bundles[&t_sz].clone();
            let embed = load_g(&mut rt, &mut shared_mem, &tb.embed_dir)?;
            let moe_a1_t1 = load_g(&mut rt, &mut shared_mem, &tb.moe_a1_t1_dir)?;
            let moe_a1_t2_add = load_g(&mut rt, &mut shared_mem, &tb.moe_a1_t2_add_dir)?;
            let moe_a1_t2_only = load_g(&mut rt, &mut shared_mem, &tb.moe_a1_t2_only_dir)?;
            let head = if skip_logits {
                None
            } else {
                match tb.head_dir {
                    Some(ref d) => Some(load_g(&mut rt, &mut shared_mem, d)?),
                    None => None,
                }
            };
            let head_argmax = match tb.head_argmax_dir {
                Some(ref d) => Some(load_g(&mut rt, &mut shared_mem, d)?),
                None => None,
            };
            let taps_cat = match tb.taps_cat_dir {
                Some(ref d) => Some(load_g(&mut rt, &mut shared_mem, d)?),
                None => None,
            };
            let commit_linear = match tb.commit_linear_dir {
                Some(ref d) => Some(load_g(&mut rt, &mut shared_mem, d)?),
                None => None,
            };
            let commit_tree = match tb.commit_tree_dir {
                Some(ref d) => Some(load_g(&mut rt, &mut shared_mem, d)?),
                None => None,
            };
            let compact_kv = match tb.compact_kv_dir {
                Some(ref d) => Some(load_g(&mut rt, &mut shared_mem, d)?),
                None => None,
            };

            let mut steps = Vec::with_capacity(tb.steps.len());
            for st in &tb.steps {
                match st {
                    ForwardStepSpec::NonMoeRun {
                        layer_ids,
                        fused_next_moe_layer,
                        dense_dir,
                        sparse_dir,
                    } => {
                        let tap_indices: Vec<usize> = layer_ids
                            .iter()
                            .filter_map(|li| {
                                manifest.target_layer_ids.iter().position(|&tid| tid == *li)
                            })
                            .collect();
                        let dense = load_g(&mut rt, &mut shared_mem, dense_dir)?;
                        let sparse = match sparse_dir {
                            Some(ref sd) => Some(load_g(&mut rt, &mut shared_mem, sd)?),
                            None => None,
                        };
                        steps.push(LoadedStep::NonMoeRun {
                            tap_indices,
                            fused_next_moe_layer: *fused_next_moe_layer,
                            dense,
                            sparse,
                        });
                    }
                    ForwardStepSpec::MoeLayer {
                        layer_idx,
                        moe_layer_idx,
                        prep_dir,
                        a0_dense_dir,
                        a0_sparse_dir,
                        epi_dir,
                        epi_next_prep_dir,
                        ..
                    } => {
                        let tap_idx = manifest
                            .target_layer_ids
                            .iter()
                            .position(|&tid| tid == *layer_idx);
                        let prep = match prep_dir {
                            Some(ref pd) => Some(load_g(&mut rt, &mut shared_mem, pd)?),
                            None => None,
                        };
                        let a0_dense = load_g(&mut rt, &mut shared_mem, a0_dense_dir)?;
                        let a0_sparse = match a0_sparse_dir {
                            Some(ref sd) => Some(load_g(&mut rt, &mut shared_mem, sd)?),
                            None => None,
                        };
                        let epi = load_g(&mut rt, &mut shared_mem, epi_dir)?;
                        let epi_next_prep = match epi_next_prep_dir {
                            Some(ref ed) => Some(load_g(&mut rt, &mut shared_mem, ed)?),
                            None => None,
                        };
                        steps.push(LoadedStep::MoeLayer {
                            layer_idx: *layer_idx,
                            moe_layer_idx: *moe_layer_idx,
                            tap_idx,
                            prep,
                            a0_dense,
                            a0_sparse,
                            epi,
                            epi_next_prep,
                        });
                    }
                }
            }

            bundles.insert(
                t_sz,
                LoadedTreeBundle {
                    spec: tb,
                    embed,
                    steps,
                    moe_a1_t1,
                    moe_a1_t2_add,
                    moe_a1_t2_only,
                    head,
                    head_argmax,
                    taps_cat,
                    commit_linear,
                    commit_tree,
                    compact_kv,
                },
            );
        }

        let prefill_bundle = if let Some(ref pb_spec) = manifest.prefill_bundle {
            let pb = pb_spec.clone();
            let embed = load_g(&mut rt, &mut shared_mem, &pb.embed_dir)?;
            let moe_t0_grp_set = load_g(&mut rt, &mut shared_mem, &pb.moe_t0_grp_set_dir)?;
            let moe_t0_grp_add = load_g(&mut rt, &mut shared_mem, &pb.moe_t0_grp_add_dir)?;
            let moe_a1_grp_set = load_g(&mut rt, &mut shared_mem, &pb.moe_a1_grp_set_dir)?;
            let moe_a1_grp_add = load_g(&mut rt, &mut shared_mem, &pb.moe_a1_grp_add_dir)?;
            let head_last_argmax = load_g(&mut rt, &mut shared_mem, &pb.head_last_argmax_dir)?;
            let mut steps = Vec::with_capacity(pb.steps.len());
            for st in &pb.steps {
                match st {
                    ForwardStepSpec::NonMoeRun {
                        layer_ids,
                        fused_next_moe_layer,
                        dense_dir,
                        sparse_dir,
                    } => {
                        let tap_indices: Vec<usize> = layer_ids
                            .iter()
                            .filter_map(|li| {
                                manifest.target_layer_ids.iter().position(|&tid| tid == *li)
                            })
                            .collect();
                        let dense = load_g(&mut rt, &mut shared_mem, dense_dir)?;
                        let sparse = match sparse_dir {
                            Some(ref sd) => Some(load_g(&mut rt, &mut shared_mem, sd)?),
                            None => None,
                        };
                        steps.push(LoadedStep::NonMoeRun {
                            tap_indices,
                            fused_next_moe_layer: *fused_next_moe_layer,
                            dense,
                            sparse,
                        });
                    }
                    ForwardStepSpec::MoeLayer {
                        layer_idx,
                        moe_layer_idx,
                        prep_dir,
                        a0_dense_dir,
                        a0_sparse_dir,
                        epi_dir,
                        epi_next_prep_dir,
                        ..
                    } => {
                        let tap_idx = manifest
                            .target_layer_ids
                            .iter()
                            .position(|&tid| tid == *layer_idx);
                        let prep = match prep_dir {
                            Some(ref pd) => Some(load_g(&mut rt, &mut shared_mem, pd)?),
                            None => None,
                        };
                        let a0_dense = load_g(&mut rt, &mut shared_mem, a0_dense_dir)?;
                        let a0_sparse = match a0_sparse_dir {
                            Some(ref sd) => Some(load_g(&mut rt, &mut shared_mem, sd)?),
                            None => None,
                        };
                        let epi = load_g(&mut rt, &mut shared_mem, epi_dir)?;
                        let epi_next_prep = match epi_next_prep_dir {
                            Some(ref ed) => Some(load_g(&mut rt, &mut shared_mem, ed)?),
                            None => None,
                        };
                        steps.push(LoadedStep::MoeLayer {
                            layer_idx: *layer_idx,
                            moe_layer_idx: *moe_layer_idx,
                            tap_idx,
                            prep,
                            a0_dense,
                            a0_sparse,
                            epi,
                            epi_next_prep,
                        });
                    }
                }
            }
            Some(LoadedPrefillBundle {
                spec: pb,
                embed,
                steps,
                moe_t0_grp_set,
                moe_t0_grp_add,
                moe_a1_grp_set,
                moe_a1_grp_add,
                head_last_argmax,
            })
        } else {
            None
        };

        let drafter = if let Some(ref ddir) = opts.drafter_dir {
            let td = Instant::now();
            let d = DFlash2Drafter::load(
                ddir,
                &mut rt,
                &mut shared_mem,
                Some(&store),
                Some(&st_loader),
                &slot_vas,
            )?;
            eprintln!(
                "[nemochonk-rs] Loaded DFlash2 drafter '{}' (q={}, T={}) in {:.2}s",
                d.manifest.name,
                d.manifest.weight_dtype,
                d.manifest.tree_size,
                td.elapsed().as_secs_f64()
            );
            Some(d)
        } else {
            None
        };

        moe_cache.defer_heat = opts.defer_heat;
        let max_t = selected_ts.iter().copied().max().unwrap_or(1);
        let max_slots = max_t * manifest.top_k;
        let n_moe_layers = manifest.n_moe_layers;
        let pp_tag = match &prefill_bundle {
            Some(pb) => format!("B{}", pb.spec.batch_size),
            None => "none".to_string(),
        };
        eprintln!(
            "[nemochonk-rs] Loaded '{}' (T={:?}, prefill={}, dense={:.2} GiB, unique_code={:.2} MiB) in {:.2}s",
            manifest.name,
            selected_ts,
            pp_tag,
            shared_mem.total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            shared_mem.unique_code_bytes as f64 / (1024.0 * 1024.0),
            t_all.elapsed().as_secs_f64(),
        );

        Ok(Self {
            rt,
            manifest,
            slots,
            slot_vas,
            shared_mem,
            moe_cache,
            drafter,
            bundles,
            prefill_bundle,
            use_batched_prefill: true,
            superbatch_max_tokens: 3072,
            disable_sparse: false,
            use_pipeline: false,
            use_exact_prefetch: false,
            exact_min_t2: 1,
            cost_exp: 0.60,
            prune_cold_mult: 0.0,
            prune_sam: false,
            sam_min_mlen: 4,
            sam_t16_mlen: 8,
            sam_graft_mlen: 0,
            seen_tokens: 0,
            same_device,
            zero_copy_xchg,
            vram_dev_idx,
            spec_max_reads: opts.spec_max_reads,
            spec_max_rank: opts.spec_max_rank,
            spec_depth: opts.spec_depth,
            spec_l2_rank: opts.spec_l2_rank,
            spec_l3_rank: opts.spec_l3_rank,
            mid_turn_promote_t0: 0,
            cost_draft_ema: 9.5,
            cost_fixed_ema: 12.5,
            cost_scale_ema: 25.0,
            step_tps_ema: 26.0,
            miss_per_node_layer_ema: 0.35,
            nvme_ms_per_miss_ema: 0.90,
            t0_slots_buf: vec![-1; max_slots],
            t1_slots_buf: vec![-1; max_slots],
            t2_slots_buf: vec![-1; max_slots],
            saved_zin_buf: Vec::new(),
            saved_w_buf: Vec::new(),
            last_step_topk: Vec::with_capacity(n_moe_layers),
            prefix_ckpt: None,
            last_live_tokens: Vec::new(),
            superbatch_scratch: None,
        })
    }

    pub fn reset_cache(&mut self) -> Result<(), String> {
        self.seen_tokens = 0;
        self.last_live_tokens.clear();
        for (name, buf) in &mut self.slots {
            if name.starts_with("conv_state_")
                || name.starts_with("recur_state_")
                || name.starts_with("key_cache_")
                || name.starts_with("value_cache_")
                || name.starts_with("idx_k_cache_")
            {
                if let Ok(s) = buf.slice_mut() {
                    s.fill(0);
                }
            }
        }
        if let Some(ref mut d) = self.drafter {
            d.reset()?;
        }
        wc_sfence();
        Ok(())
    }

    fn ensure_prefix_ckpt(&mut self) -> Result<&mut PrefixCheckpoint, String> {
        if self.prefix_ckpt.is_none() {
            let mut regions: Vec<(u64, usize, usize)> = Vec::new();
            let mut total = 0usize;
            let mut add_slot = |va: u64, size: usize| {
                let off = (total + 255) & !255;
                regions.push((va, off, size));
                total = off + size;
            };
            let mut target_names: Vec<String> = self
                .slots
                .keys()
                .filter(|n| n.starts_with("conv_state_") || n.starts_with("recur_state_"))
                .cloned()
                .collect();
            target_names.sort();
            for nm in target_names {
                let b = &self.slots[&nm];
                add_slot(b.va, b.size);
            }
            if let Some(ref d) = self.drafter {
                let mut d_names: Vec<String> = d
                    .slots
                    .keys()
                    .filter(|n| {
                        n.starts_with(&d.manifest.slots.kv_k_prefix)
                            || n.starts_with(&d.manifest.slots.kv_v_prefix)
                            || **n == d.manifest.slots.kv_pos
                    })
                    .cloned()
                    .collect();
                d_names.sort();
                for nm in d_names {
                    let b = &d.slots[&nm];
                    add_slot(b.va, b.size);
                }
            }
            let alloc_sz = ((total.max(4096) + 4095) & !4095) as usize;
            let dev = &mut self.rt.devices[self.vram_dev_idx];
            let host_buf = dev.alloc(alloc_sz, AllocKind::HostUserptrCoherent)?;
            let mut sig_buf = dev.alloc(4096, AllocKind::HostUncachedGtt)?;
            if let Ok(s) = sig_buf.slice_mut() {
                s.fill(0);
            }
            wc_sfence();
            self.prefix_ckpt = Some(PrefixCheckpoint {
                dev_idx: self.vram_dev_idx,
                host_buf,
                sig_buf,
                sig_val: 0,
                regions,
                tokens: Vec::new(),
                first_tok: 2,
            });
        }
        Ok(self.prefix_ckpt.as_mut().unwrap())
    }

    fn run_prefix_sdma(&mut self, to_host: bool) -> Result<(), String> {
        let ckpt = self
            .prefix_ckpt
            .as_mut()
            .ok_or_else(|| "prefix_ckpt not initialized".to_string())?;
        ckpt.sig_val = ckpt.sig_val.wrapping_add(1).max(1);
        let target_val = ckpt.sig_val;
        let host_va = ckpt.host_buf.va;
        let sig_va = ckpt.sig_buf.va;
        let dev_idx = ckpt.dev_idx;

        let mut sb = Sdma6Builder::new();
        sb.memory_barrier();
        for &(slot_va, off, sz) in &ckpt.regions {
            if to_host {
                sb.copy_linear(host_va + off as u64, slot_va, sz);
            } else {
                sb.copy_linear(slot_va, host_va + off as u64, sz);
            }
        }
        sb.memory_barrier();
        sb.signal_ex(sig_va, target_val, true);

        let dev = &mut self.rt.devices[dev_idx];
        dev.ensure_sdma_queue()?.submit_sdma6(&sb.dwords)?;
        dev.wait_signal(&ckpt.sig_buf, 0, target_val as u64, GPU_TIMEOUT)?;
        Ok(())
    }

    /// Snapshot all mutable target GDP + drafter KV state at prefill end via hardware SDMA6 DMA.
    pub fn save_prefix_checkpoint(&mut self, prompt_ids: &[i32], first_tok: i32) -> Result<(), String> {
        self.ensure_prefix_ckpt()?;
        self.run_prefix_sdma(true)?;
        if let Some(ref mut ckpt) = self.prefix_ckpt {
            ckpt.tokens.clear();
            ckpt.tokens.extend_from_slice(prompt_ids);
            ckpt.first_tok = first_tok;
        }
        Ok(())
    }

    /// Restore exact prefill-end GDP + drafter KV state via hardware SDMA6 DMA when `prompt_ids` extends checkpoint.
    fn try_restore_prefix_checkpoint(&mut self, prompt_ids: &[i32]) -> Result<Option<(usize, i32)>, String> {
        let match_len = match self.prefix_ckpt {
            Some(ref ckpt)
                if !ckpt.tokens.is_empty()
                    && prompt_ids.len() >= ckpt.tokens.len()
                    && prompt_ids[..ckpt.tokens.len()] == ckpt.tokens[..] =>
            {
                Some((ckpt.tokens.len(), ckpt.first_tok))
            }
            _ => None,
        };
        if let Some((plen, ftok)) = match_len {
            self.run_prefix_sdma(false)?;
            self.seen_tokens = plen;
            if let Some(ref mut d) = self.drafter {
                d.ctx_len = plen;
            }
            Ok(Some((plen, ftok)))
        } else {
            Ok(None)
        }
    }

    /// Execute one full 40-layer NemoChonk forward pass for `tokens.len() == T`!
    pub fn forward_step(
        &mut self,
        tokens: &[i32],
        tree_parent: Option<&[i32]>,
        tree_mask_u32: Option<&[i32]>,
        capture_taps: bool,
        greedy_argmax: bool,
        advance_seen: bool,
    ) -> Result<ForwardOutput, String> {
        self.forward_step_ex(
            tokens,
            tree_parent,
            tree_mask_u32,
            capture_taps,
            greedy_argmax,
            advance_seen,
            true,
            true,
            None,
        )
    }

    pub fn forward_step_ex(
        &mut self,
        tokens: &[i32],
        tree_parent: Option<&[i32]>,
        tree_mask_u32: Option<&[i32]>,
        capture_taps: bool,
        greedy_argmax: bool,
        advance_seen: bool,
        compute_head: bool,
        enable_spec_prefetch: bool,
        mut prune_ctx: Option<&mut MidPassPruneCtx>,
    ) -> Result<ForwardOutput, String> {
        let t_total = Instant::now();
        let t_sz = tokens.len();
        if !self.bundles.contains_key(&t_sz) {
            return Err(format!("No loaded bundle for T={}", t_sz));
        }

        if !self.moe_cache.prefill_mode {
            self.moe_cache.begin_step();
        }
        if self.moe_cache.defer_heat && !self.moe_cache.prefill_mode {
            self.last_step_topk.clear();
        }

        let past_len = self.seen_tokens;
        let kv_len = past_len + t_sz;
        let is_sparse = !self.disable_sparse && kv_len > self.manifest.dsa_topk;
        let mut vars = HashMap::with_capacity(4);
        vars.insert("nc_sp".to_string(), past_len as i64);
        vars.insert("nc_kl".to_string(), kv_len as i64);
        vars.insert("toks".to_string(), t_sz as i64);
        let empty_vars = HashMap::new();

        let mut timing = ForwardPhaseTiming::default();

        // Pull bundle out temporarily so we can borrow `self.slots`, `self.rt`, `self.moe_cache` cleanly
        let mut bundle = self.bundles.remove(&t_sz).unwrap();
        let res = (|| -> Result<ForwardOutput, String> {
            // 1. Write tokens (+ optional tree_parent / tree_mask_u32)
            if let Some(ref mut st) = self.shared_mem.embed_stage {
                st.stage_rows(tokens)?;
                let seq_idx: Vec<i32> = (0..tokens.len() as i32).collect();
                self.slots
                    .get_mut(&bundle.spec.tok_slot)
                    .ok_or_else(|| format!("missing slot '{}'", bundle.spec.tok_slot))?
                    .write_i32_slice(&seq_idx)?;
            } else {
                self.slots
                    .get_mut(&bundle.spec.tok_slot)
                    .ok_or_else(|| format!("missing slot '{}'", bundle.spec.tok_slot))?
                    .write_i32_slice(tokens)?;
            }

            if let (Some(par), Some(ref par_slot)) = (tree_parent, &bundle.spec.tree_par_slot) {
                self.slots
                    .get_mut(par_slot)
                    .ok_or_else(|| format!("missing slot '{}'", par_slot))?
                    .write_i32_slice(par)?;
                if let Some(ref mask_slot) = bundle.spec.tree_mask_slot {
                    let computed_mask: Vec<i32>;
                    let m_slice: &[i32] = if let Some(m) = tree_mask_u32 {
                        m
                    } else {
                        computed_mask = {
                            let mut mv = vec![0i32; t_sz];
                            for i in 0..t_sz {
                                let p = par[i];
                                mv[i] = (1 << i) | if p >= 0 { mv[p as usize] } else { 0 };
                            }
                            mv
                        };
                        &computed_mask
                    };
                    self.slots
                        .get_mut(mask_slot)
                        .ok_or_else(|| format!("missing slot '{}'", mask_slot))?
                        .write_i32_slice(m_slice)?;
                }
            }
            wc_sfence();

            // 2. Embed on AMD:0 (pipelined async directly into NonMoeRun[0] on the same FIFO PM4 ring!)
            let t0 = Instant::now();
            bundle.embed.execute_async(&mut self.rt, &empty_vars)?;
            timing.embed_ms += t0.elapsed().as_secs_f64() * 1000.0;

            let n_topk = t_sz * self.manifest.top_k;
            let mut prep_done = false;

            // 3. Walk all 40 layers (grouped NonMoeRuns + 28× 3-way parallel MoE layers!)
            for step in &mut bundle.steps {
                match step {
                    LoadedStep::NonMoeRun {
                        fused_next_moe_layer,
                        dense,
                        sparse,
                        ..
                    } => {
                        let ts = Instant::now();
                        let g = if is_sparse {
                            sparse.as_mut().unwrap_or(dense)
                        } else {
                            dense
                        };
                        g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                        timing.nonmoe_ms += ts.elapsed().as_secs_f64() * 1000.0;
                        prep_done = fused_next_moe_layer.is_some();
                    }
                    LoadedStep::MoeLayer {
                        moe_layer_idx,
                        prep,
                        a0_dense,
                        a0_sparse,
                        epi,
                        epi_next_prep,
                        ..
                    } => {
                        // Phase 1: MoE router + down_proj on AMD:0 (unless fused into previous step!)
                        let tp0 = Instant::now();
                        if !prep_done {
                            if let Some(ref mut pg) = prep {
                                pg.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                            }
                        }
                        timing.moe_prep_ms += tp0.elapsed().as_secs_f64() * 1000.0;

                        // Phase 1b: Read top-k expert IDs, optional lossless mid-pass cold-subtree pruning,
                        // plan 3-tier cache, fire async NVMe O_DIRECT reads!
                        let tp1 = Instant::now();
                        let mut topk_eids = self
                            .slots
                            .get(&bundle.spec.topk_out_slot)
                            .ok_or_else(|| format!("missing '{}'", bundle.spec.topk_out_slot))?
                            .read_i32_vec(n_topk)?;
                        if let Some(ref mut pctx) = prune_ctx {
                            pctx.prune_before_layer(
                                &self.moe_cache,
                                *moe_layer_idx,
                                self.manifest.n_moe_layers,
                                self.manifest.top_k,
                                &mut topk_eids,
                            );
                        }
                        if self.moe_cache.defer_heat && !self.moe_cache.prefill_mode {
                            self.last_step_topk.push((*moe_layer_idx, topk_eids.clone()));
                        }

                        let mut handle = self.moe_cache.plan_layer(
                            *moe_layer_idx,
                            &topk_eids,
                            &mut self.t0_slots_buf[..n_topk],
                            &mut self.t1_slots_buf[..n_topk],
                            &mut self.t2_slots_buf[..n_topk],
                        )?;

                        let has_t1 = handle.n_t1_active > 0;
                        let has_t2 = handle.n_t2_active > 0;

                        if (has_t1 || has_t2) && !self.same_device && !self.zero_copy_xchg {
                            copy_slot_bytes(&mut self.slots, &bundle.spec.zin_a0_slot, &bundle.spec.zin_a1_slot)?;
                            copy_slot_bytes(&mut self.slots, &bundle.spec.w_a0_slot, &bundle.spec.w_a1_slot)?;
                        }
                        self.slots
                            .get_mut(&bundle.spec.t0_slots_slot)
                            .unwrap()
                            .write_i32_slice(&self.t0_slots_buf[..n_topk])?;
                        if has_t1 {
                            self.slots
                                .get_mut(&bundle.spec.t1_slots_slot)
                                .unwrap()
                                .write_i32_slice(&self.t1_slots_buf[..n_topk])?;
                        }
                        wc_sfence();
                        timing.moe_plan_ms += tp1.elapsed().as_secs_f64() * 1000.0;

                        // Phase 2 (TRUE 3-WAY PARALLELISM: AMD:1 Tier-1 + AMD:0 mixer/shared/Tier-0 + NVMe!):
                        // Launch BOTH AMD:1 Tier-1 and AMD:0 a0 ASYNC first, then enqueue low-prio L+1..D
                        // speculative prefetches on CPU while both GPUs and hi_ring exact misses are running!
                        if has_t1 {
                            bundle.moe_a1_t1.execute_async(&mut self.rt, &empty_vars)?;
                        }
                        let a0_g = if is_sparse {
                            a0_sparse.as_mut().unwrap_or(a0_dense)
                        } else {
                            a0_dense
                        };
                        a0_g.execute_async(&mut self.rt, &vars)?;

                        // Read L+1..D speculative lookahead router predictions BEFORE optional early
                        // `epi_next_prep` (which overwrites `spec_topk_slot` with L+1's lookahead!).
                        let mut saved_spec_eids: Option<(usize, usize, usize, Vec<i32>)> = None;
                        if enable_spec_prefetch
                            && self.spec_max_reads > 0
                            && *moe_layer_idx + 1 < self.manifest.n_moe_layers
                            && bundle.spec.spec_prefetch_k > 0
                        {
                            if let Some(ref sp_slot) = bundle.spec.spec_topk_slot {
                                let sk = bundle.spec.spec_prefetch_k;
                                let b_depth = bundle.spec.spec_prefetch_depth.max(1);
                                let act_depth = self.spec_depth.min(b_depth);
                                let stride = t_sz * sk;
                                if act_depth > 0 {
                                    if let Ok(v) = self.slots[sp_slot].read_i32_vec(act_depth * stride) {
                                        saved_spec_eids = Some((sk, act_depth, stride, v));
                                    }
                                }
                            }
                        }

                        // Decide upfront which tokens are Tier-2-free ("ready") and whether to run
                        // token-masked exact L+1 prefetch. Launch `lo_ring` spec_prefetch for ALL
                        // non-ready tokens IMMEDIATELY (before `moe_a1_t1.wait_complete()`!) so NVMe
                        // gets a +1.0–1.5 ms head-start while both GPUs run layer L!
                        let mut ready_toks: [usize; 16] = [0; 16];
                        let mut n_ready = 0usize;
                        let mut ready_mask: u32 = 0;
                        let can_try_exact = self.use_exact_prefetch
                            && has_t2
                            && handle.t2_misses.len() >= self.exact_min_t2
                            && t_sz >= 2
                            && *moe_layer_idx + 1 < self.manifest.n_moe_layers
                            && epi_next_prep.is_some()
                            && !self.moe_cache.poll_layer(&handle);
                        if can_try_exact {
                            let top_k = self.manifest.top_k;
                            for ti in 0..t_sz {
                                if let Some(ref pctx) = prune_ctx {
                                    if ti < pctx.alive.len() && !pctx.alive[ti] {
                                        continue;
                                    }
                                }
                                let base = ti * top_k;
                                let mut tok_ok = true;
                                for ki in 0..top_k {
                                    if self.t2_slots_buf[base + ki] >= 0 {
                                        tok_ok = false;
                                        break;
                                    }
                                }
                                if tok_ok && n_ready < 16 {
                                    ready_toks[n_ready] = ti;
                                    n_ready += 1;
                                    if ti < 32 {
                                        ready_mask |= 1u32 << ti;
                                    }
                                }
                            }
                        }
                        let will_try_exact = can_try_exact && n_ready > 0;

                        // Immediate zero-delay lo_ring spec_prefetch for non-ready tokens (or all tokens if !will_try_exact)!
                        // Order tokens by descending `reach[ti]` (root 0 + heavy main trunk first!) because
                        // Heavy-Light DFS places the lightest/coldest side branches at low indices `ti=1,2`.
                        let mut tok_order: [usize; 16] = [0; 16];
                        let n_tok_ord = t_sz.min(16);
                        for i in 0..n_tok_ord {
                            tok_order[i] = i;
                        }
                        if let Some(ref pctx) = prune_ctx {
                            if n_tok_ord > 2 && pctx.reach.len() >= n_tok_ord {
                                tok_order[..n_tok_ord].sort_unstable_by(|&a, &b| {
                                    pctx.reach[b]
                                        .partial_cmp(&pctx.reach[a])
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                });
                            }
                        }
                        let mut rem_reads = self.spec_max_reads;
                        if let Some((sk, act_depth, stride, ref sp_eids)) = saved_spec_eids {
                            for d in 0..act_depth {
                                if rem_reads == 0 {
                                    break;
                                }
                                let target_ml = *moe_layer_idx + 1 + d;
                                if target_ml >= self.manifest.n_moe_layers {
                                    break;
                                }
                                let d_rank = match d {
                                    0 => self.spec_max_rank,
                                    1 => self.spec_l2_rank,
                                    _ => self.spec_l3_rank,
                                }
                                .min(sk);
                                if d_rank == 0 {
                                    continue;
                                }
                                let slice = &sp_eids[d * stride..(d + 1) * stride];
                                let mut ordered: Vec<i32> = Vec::with_capacity(t_sz * d_rank);
                                for r in 0..d_rank {
                                    for &ti in &tok_order[..n_tok_ord] {
                                        if let Some(ref pctx) = prune_ctx {
                                            if ti < pctx.alive.len() && !pctx.alive[ti] {
                                                continue;
                                            }
                                            // Avoid wasting lo_ring NVMe bandwidth on low-precision ranks (r>=2) for low-reach leaves!
                                            if r >= 2 && ti < pctx.reach.len() && pctx.reach[ti] < 0.20 {
                                                continue;
                                            }
                                        }
                                        // Fire r=0..1 (~92% precision) immediately for ready tokens too (+1.2ms head-start);
                                        // defer r>=2 to exact_prefetch below!
                                        if will_try_exact && d <= 1 && r >= 2 && ti < 32 && (ready_mask & (1u32 << ti)) != 0 {
                                            continue;
                                        }
                                        ordered.push(slice[ti * sk + r]);
                                    }
                                }
                                if !ordered.is_empty() {
                                    let used = self.moe_cache.spec_prefetch_async(
                                        target_ml,
                                        &ordered,
                                        rem_reads,
                                    );
                                    rem_reads = rem_reads.saturating_sub(used);
                                }
                            }
                        }

                        // Token-masked exact L+1 NVMe overlap for `ready_toks` (ONLY when n_t2 >= exact_min_t2):
                        let mut exact_ran = false;
                        let mut fresh_l2_eids: Option<(usize, Vec<i32>)> = None;
                        if will_try_exact {
                            if has_t1 {
                                bundle.moe_a1_t1.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                if !self.same_device && !self.zero_copy_xchg {
                                    copy_slot_bytes(&mut self.slots, &bundle.spec.zram_a1_slot, &bundle.spec.zram_a0_slot)?;
                                }
                            } else {
                                self.slots
                                    .get_mut(&bundle.spec.zram_a0_slot)
                                    .unwrap()
                                    .slice_mut()?
                                    .fill(0);
                            }
                            wc_sfence();
                            if !self.moe_cache.poll_layer(&handle) {
                                // Save zin_a0 (~6 KB) & w_a0 (~64 B) before idempotent early epi_next_prep!
                                {
                                    let zin_s = self.slots.get(&bundle.spec.zin_a0_slot).unwrap().slice()?;
                                    self.saved_zin_buf.resize(zin_s.len(), 0);
                                    self.saved_zin_buf.copy_from_slice(zin_s);
                                    let w_s = self.slots.get(&bundle.spec.w_a0_slot).unwrap().slice()?;
                                    self.saved_w_buf.resize(w_s.len(), 0);
                                    self.saved_w_buf.copy_from_slice(w_s);
                                }
                                if let Some(ref mut fused_g) = epi_next_prep {
                                    fused_g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                }
                                let top_k = self.manifest.top_k;
                                if let Ok(next_topk) = self.slots[&bundle.spec.topk_out_slot].read_i32_vec(n_topk) {
                                    let mut exact_eids: Vec<i32> = Vec::with_capacity(n_ready * top_k);
                                    for &ti in &ready_toks[..n_ready] {
                                        let base = ti * top_k;
                                        for ki in 0..top_k {
                                            exact_eids.push(next_topk[base + ki]);
                                        }
                                    }
                                    let use_hi = !self.moe_cache.has_pending_spec_claims(&handle);
                                    let _ = self.moe_cache.exact_prefetch_async(
                                        *moe_layer_idx + 1,
                                        &exact_eids,
                                        use_hi,
                                    );
                                    exact_ran = true;
                                }
                                if enable_spec_prefetch
                                    && rem_reads > 0
                                    && self.spec_depth >= 2
                                    && *moe_layer_idx + 2 < self.manifest.n_moe_layers
                                    && bundle.spec.spec_prefetch_k > 0
                                {
                                    if let Some(ref sp_slot) = bundle.spec.spec_topk_slot {
                                        let sk = bundle.spec.spec_prefetch_k;
                                        let stride = t_sz * sk;
                                        if let Ok(v) = self.slots[sp_slot].read_i32_vec(stride) {
                                            fresh_l2_eids = Some((sk, v));
                                        }
                                    }
                                }
                                // Restore zin_a0 & w_a0 for AMD:1 Tier-2 add/only!
                                {
                                    self.slots
                                        .get_mut(&bundle.spec.zin_a0_slot)
                                        .unwrap()
                                        .slice_mut()?
                                        .copy_from_slice(&self.saved_zin_buf);
                                    self.slots
                                        .get_mut(&bundle.spec.w_a0_slot)
                                        .unwrap()
                                        .slice_mut()?
                                        .copy_from_slice(&self.saved_w_buf);
                                }
                                wc_sfence();
                            }
                        }

                        // Follow-up lo_ring spec_prefetch for `ready_toks` (fresh L+2 if exact_ran, else L+1/L+2 fallback):
                        if will_try_exact && rem_reads > 0 {
                            if exact_ran {
                                if let Some((fsk, ref fv)) = fresh_l2_eids {
                                    let target_ml = *moe_layer_idx + 2;
                                    let d_rank = self.spec_l2_rank.min(fsk);
                                    if d_rank > 0 && target_ml < self.manifest.n_moe_layers {
                                        let mut ordered: Vec<i32> = Vec::with_capacity(n_ready * d_rank);
                                        for r in 0..d_rank {
                                            for &ti in &ready_toks[..n_ready] {
                                                ordered.push(fv[ti * fsk + r]);
                                            }
                                        }
                                        let used = self.moe_cache.spec_prefetch_async(
                                            target_ml,
                                            &ordered,
                                            rem_reads,
                                        );
                                        rem_reads = rem_reads.saturating_sub(used);
                                    }
                                }
                            } else if let Some((sk, act_depth, stride, ref sp_eids)) = saved_spec_eids {
                                for d in 0..act_depth.min(2) {
                                    if rem_reads == 0 {
                                        break;
                                    }
                                    let target_ml = *moe_layer_idx + 1 + d;
                                    if target_ml >= self.manifest.n_moe_layers {
                                        break;
                                    }
                                    let d_rank = (if d == 0 { self.spec_max_rank } else { self.spec_l2_rank }).min(sk);
                                    if d_rank == 0 {
                                        continue;
                                    }
                                    let slice = &sp_eids[d * stride..(d + 1) * stride];
                                    let mut ordered: Vec<i32> = Vec::with_capacity(n_ready * d_rank);
                                    for r in 0..d_rank {
                                        for &ti in &ready_toks[..n_ready] {
                                            ordered.push(slice[ti * sk + r]);
                                        }
                                    }
                                    let used = self.moe_cache.spec_prefetch_async(
                                        target_ml,
                                        &ordered,
                                        rem_reads,
                                    );
                                    rem_reads = rem_reads.saturating_sub(used);
                                }
                            }
                        }
                        let _ = rem_reads;

                        // Wait for NVMe and immediately enqueue AMD:1 Tier-2 while AMD:0 a0 is still running!
                        let nvme_ms = self.moe_cache.wait_layer(&mut handle)?;
                        if has_t2 {
                            self.slots
                                .get_mut(&bundle.spec.t2_slots_slot)
                                .unwrap()
                                .write_i32_slice(&self.t2_slots_buf[..n_topk])?;
                            wc_sfence();
                            if has_t1 {
                                bundle.moe_a1_t2_add.execute_async(&mut self.rt, &empty_vars)?;
                            } else {
                                bundle.moe_a1_t2_only.execute_async(&mut self.rt, &empty_vars)?;
                            }
                        }

                        // Wait for AMD:1 (Tier-1 + optional Tier-2) -> zero-copy zram -> finish_layer!
                        // Note: a0_g and epi/epi_next_prep share AMD:0's FIFO PM4 ring, so we DO NOT
                        // stall CPU on a0_g.wait_complete() before submitting epi_next_prep — hardware
                        // transitions directly from a0_g -> epi_next_prep with ZERO CPU round-trip bubble!
                        let tp3 = Instant::now();
                        if has_t2 {
                            if has_t1 {
                                bundle.moe_a1_t2_add.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                            } else {
                                bundle.moe_a1_t2_only.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                            }
                        } else if has_t1 {
                            bundle.moe_a1_t1.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                        }

                        if has_t1 || has_t2 {
                            if !self.same_device && !self.zero_copy_xchg {
                                copy_slot_bytes(&mut self.slots, &bundle.spec.zram_a1_slot, &bundle.spec.zram_a0_slot)?;
                            }
                        } else {
                            self.slots
                                .get_mut(&bundle.spec.zram_a0_slot)
                                .unwrap()
                                .slice_mut()?
                                .fill(0);
                        }
                        wc_sfence();
                        let a1_wait_ms = tp3.elapsed().as_secs_f64() * 1000.0;
                        timing.nvme_wait_ms += nvme_ms;
                        timing.moe_t2_a1_ms += a1_wait_ms;

                        // Phase 4: Launch MoE epilogue on AMD:0 ASYNC FIRST so CPU cache bookkeeping
                        // (`finish_layer`: LRU updates, promotions, unpinning) overlaps 100% with AMD:0!
                        let tp4 = Instant::now();
                        if let Some(ref mut fused_g) = epi_next_prep {
                            fused_g.execute_async(&mut self.rt, &vars)?;
                            self.moe_cache.finish_layer(&mut handle)?;
                            fused_g.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                            prep_done = true;
                        } else {
                            epi.execute_async(&mut self.rt, &vars)?;
                            self.moe_cache.finish_layer(&mut handle)?;
                            prep_done = false;
                        }
                        timing.moe_epi_ms += tp4.elapsed().as_secs_f64() * 1000.0;
                    }
                }
            }

            if advance_seen {
                self.seen_tokens += t_sz;
            }
            // Non-blocking cancel BEFORE head_argmax; reap remaining zombies AFTER head_argmax (0 ms stall!)
            self.moe_cache.cancel_spec_prefetch();

            // 4. Pipeline taps_cat ASYNC right before head_argmax on AMD:0 (saves 1 full CPU sync!)
            let th0 = Instant::now();
            let mut argmax_tokens = Vec::new();
            let mut logits_f32 = None;

            if !compute_head {
                // Intermediate prefill chunk: skip 402 MB lm_head completely, only finish taps_cat!
                if capture_taps {
                    if let Some(ref mut tg) = bundle.taps_cat {
                        tg.execute(&mut self.rt, &empty_vars, GPU_TIMEOUT)?;
                    }
                }
            } else {
                if capture_taps {
                    if let Some(ref mut tg) = bundle.taps_cat {
                        tg.execute_async(&mut self.rt, &empty_vars)?;
                    }
                }

                if greedy_argmax {
                    if let Some(ref mut hg) = bundle.head_argmax {
                        hg.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                        if let Some(ref sname) = bundle.spec.argmax_slot {
                            argmax_tokens = self.slots[sname].read_i32_vec(t_sz)?;
                        }
                    } else if let Some(ref mut hg) = bundle.head {
                        hg.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                        if let Some(ref sname) = bundle.spec.logits_slot {
                            let raw = self.slots[sname].slice()?;
                            let vocab = self.manifest.vocab_size;
                            for ti in 0..t_sz {
                                let mut best_i = 0i32;
                                let mut best_v = f32::NEG_INFINITY;
                                let base = ti * vocab * 4;
                                for vi in 0..vocab {
                                    let off = base + vi * 4;
                                    if off + 4 > raw.len() {
                                        break;
                                    }
                                    let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                                    if v > best_v {
                                        best_v = v;
                                        best_i = vi as i32;
                                    }
                                }
                                argmax_tokens.push(best_i);
                            }
                        }
                    }
                } else if let Some(ref mut hg) = bundle.head {
                    hg.execute(&mut self.rt, &empty_vars, GPU_TIMEOUT)?;
                    if let Some(ref sname) = bundle.spec.logits_slot {
                        let raw = self.slots[sname].slice()?;
                        let mut v = Vec::with_capacity(raw.len() / 4);
                        for ch in raw.chunks_exact(4) {
                            v.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                        }
                        logits_f32 = Some(v);
                    }
                }
            }
            timing.head_ms += th0.elapsed().as_secs_f64() * 1000.0;
            self.moe_cache.flush_spec_prefetch();
            timing.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

            Ok(ForwardOutput {
                argmax_tokens,
                logits_f32,
                timing,
            })
        })();
        self.bundles.insert(t_sz, bundle);
        res
    }

    /// 2-Micro-Batch Layer-Pipelined Tree Verify (`Batch A = [anchor] (T=1)` 1 step ahead of
    /// `Batch B = nodes[1..1+T_b] (T_b in {2,3,4,6})`):
    /// - 100% EXACT NVMe overlap across all 28 MoE layers (Batch A's layer `L` exact NVMe reads
    ///   overlap with Batch B's layer `L-1` GPU compute, and Batch B's layer `L` exact NVMe reads
    ///   overlap with Batch A's layer `L` GPU compute — ZERO wasted speculative NVMe reads!).
    /// - Batch A (`T=1`) commits `anchor` in-place to `(conv_state, recur_state, KV[base_pos])`,
    ///   preserving arbitrary branching DDTree forests rooted at `anchor` in Batch B with ZERO
    ///   state backup copies and ZERO verify-slot aliasing conflicts!
    /// - Early-exit before Batch B's `head_argmax` (`-3.5 ms`) whenever `argmax(anchor)` misses
    ///   every depth-1 child in Batch B (signaled by returning `argmax_tokens.len() == 1`).
    pub fn forward_step_pipelined_1_plus_b(
        &mut self,
        tree: &DDTree,
    ) -> Result<ForwardOutput, String> {
        let t_total = Instant::now();
        let t_tot = tree.t_tree;
        if t_tot < 3 {
            return Err(format!("forward_step_pipelined_1_plus_b requires T >= 3, got {}", t_tot));
        }
        let t_b = t_tot - 1;
        if !self.bundles.contains_key(&1) || !self.bundles.contains_key(&t_b) {
            return Err(format!(
                "forward_step_pipelined_1_plus_b requires bundles T=1 and T={}",
                t_b
            ));
        }

        if !self.moe_cache.prefill_mode {
            self.moe_cache.begin_step();
        }
        if self.moe_cache.defer_heat && !self.moe_cache.prefill_mode {
            self.last_step_topk.clear();
        }

        let base_pos = self.seen_tokens;
        let kv_len_a = base_pos + 1;
        let kv_len_b = base_pos + 1 + t_b;
        let is_sparse_a = !self.disable_sparse && kv_len_a > self.manifest.dsa_topk;
        let is_sparse_b = !self.disable_sparse && kv_len_b > self.manifest.dsa_topk;

        let mut vars_a = HashMap::with_capacity(4);
        vars_a.insert("nc_sp".to_string(), base_pos as i64);
        vars_a.insert("nc_kl".to_string(), kv_len_a as i64);
        vars_a.insert("toks".to_string(), 1i64);

        let mut vars_b = HashMap::with_capacity(4);
        vars_b.insert("nc_sp".to_string(), (base_pos + 1) as i64);
        vars_b.insert("nc_kl".to_string(), kv_len_b as i64);
        vars_b.insert("toks".to_string(), t_b as i64);

        let empty_vars = HashMap::new();
        let mut timing = ForwardPhaseTiming::default();

        let anchor_tok = tree.node_tok[0];
        let tok_b: Vec<i32> = tree.node_tok[1..t_tot].to_vec();
        let par_b: Vec<i32> = tree.parent_idx[1..t_tot].iter().map(|&p| p - 1).collect();
        let mask_b: Vec<i32> = tree.ancestor_mask[1..t_tot].iter().map(|&m| m >> 1).collect();

        let mut bundle_a = self.bundles.remove(&1).unwrap();
        let mut bundle_b = self.bundles.remove(&t_b).unwrap();

        struct PipePlan {
            handle: crate::moe_cache::LayerPlanHandle,
            t2_slots: Vec<i32>,
            has_t1: bool,
            has_t2: bool,
        }
        struct BatchPipeState {
            prep_done: bool,
            pending: Option<PipePlan>,
        }

        let top_k = self.manifest.top_k;
        let same_device = self.same_device;
        let zero_copy_xchg = self.zero_copy_xchg;

        let res = (|| -> Result<ForwardOutput, String> {
            let n_steps = bundle_a.steps.len();
            if bundle_b.steps.len() != n_steps {
                return Err(format!(
                    "step count mismatch between T=1 ({}) and T={} ({})",
                    n_steps,
                    t_b,
                    bundle_b.steps.len()
                ));
            }

            // 1. Embed Batch A (T=1) synchronously first if embed_stage is shared, then Batch B!
            let te0 = Instant::now();
            if let Some(ref mut st) = self.shared_mem.embed_stage {
                st.stage_rows(&[anchor_tok])?;
                self.slots
                    .get_mut(&bundle_a.spec.tok_slot)
                    .ok_or_else(|| format!("missing '{}'", bundle_a.spec.tok_slot))?
                    .write_i32_slice(&[0])?;
                wc_sfence();
                bundle_a.embed.execute(&mut self.rt, &empty_vars, GPU_TIMEOUT)?;

                st.stage_rows(&tok_b)?;
                let seq_b: Vec<i32> = (0..t_b as i32).collect();
                self.slots
                    .get_mut(&bundle_b.spec.tok_slot)
                    .ok_or_else(|| format!("missing '{}'", bundle_b.spec.tok_slot))?
                    .write_i32_slice(&seq_b)?;
            } else {
                self.slots
                    .get_mut(&bundle_a.spec.tok_slot)
                    .ok_or_else(|| format!("missing '{}'", bundle_a.spec.tok_slot))?
                    .write_i32_slice(&[anchor_tok])?;
                self.slots
                    .get_mut(&bundle_b.spec.tok_slot)
                    .ok_or_else(|| format!("missing '{}'", bundle_b.spec.tok_slot))?
                    .write_i32_slice(&tok_b)?;
                wc_sfence();
                bundle_a.embed.execute_async(&mut self.rt, &empty_vars)?;
            }
            if let Some(ref par_slot) = bundle_b.spec.tree_par_slot {
                self.slots
                    .get_mut(par_slot)
                    .ok_or_else(|| format!("missing '{}'", par_slot))?
                    .write_i32_slice(&par_b)?;
            }
            if let Some(ref mask_slot) = bundle_b.spec.tree_mask_slot {
                self.slots
                    .get_mut(mask_slot)
                    .ok_or_else(|| format!("missing '{}'", mask_slot))?
                    .write_i32_slice(&mask_b)?;
            }
            wc_sfence();
            bundle_b.embed.execute_async(&mut self.rt, &empty_vars)?;
            timing.embed_ms += te0.elapsed().as_secs_f64() * 1000.0;

            let mut st_a = BatchPipeState { prep_done: false, pending: None };
            let mut st_b = BatchPipeState { prep_done: false, pending: None };

            // Helper: submit 100% exact NVMe misses for `next_step_idx` (if it's a MoeLayer)
            let plan_next_moe = |moe_cache: &mut ThreeTierMoeCache,
                                 slots: &mut HashMap<String, KfdBuffer>,
                                 bundle: &LoadedTreeBundle,
                                 t_sz: usize,
                                 next_s: usize,
                                 timing: &mut ForwardPhaseTiming|
             -> Result<Option<PipePlan>, String> {
                if next_s >= bundle.steps.len() {
                    return Ok(None);
                }
                let ml = match &bundle.steps[next_s] {
                    LoadedStep::MoeLayer { moe_layer_idx, .. } => *moe_layer_idx,
                    _ => return Ok(None),
                };
                let tp1 = Instant::now();
                let n_topk = t_sz * top_k;
                let topk_eids = slots
                    .get(&bundle.spec.topk_out_slot)
                    .ok_or_else(|| format!("missing '{}'", bundle.spec.topk_out_slot))?
                    .read_i32_vec(n_topk)?;
                let mut t0_s = vec![-1i32; n_topk];
                let mut t1_s = vec![-1i32; n_topk];
                let mut t2_s = vec![-1i32; n_topk];
                let handle = moe_cache.plan_layer(ml, &topk_eids, &mut t0_s, &mut t1_s, &mut t2_s)?;
                let has_t1 = handle.n_t1_active > 0;
                let has_t2 = handle.n_t2_active > 0;
                if (has_t1 || has_t2) && !same_device && !zero_copy_xchg {
                    copy_slot_bytes(slots, &bundle.spec.zin_a0_slot, &bundle.spec.zin_a1_slot)?;
                    copy_slot_bytes(slots, &bundle.spec.w_a0_slot, &bundle.spec.w_a1_slot)?;
                }
                slots
                    .get_mut(&bundle.spec.t0_slots_slot)
                    .unwrap()
                    .write_i32_slice(&t0_s)?;
                if has_t1 {
                    slots
                        .get_mut(&bundle.spec.t1_slots_slot)
                        .unwrap()
                        .write_i32_slice(&t1_s)?;
                }
                wc_sfence();
                timing.moe_plan_ms += tp1.elapsed().as_secs_f64() * 1000.0;
                Ok(Some(PipePlan {
                    handle,
                    t2_slots: t2_s,
                    has_t1,
                    has_t2,
                }))
            };

            let run_one_step = |rt: &mut KfdRuntime,
                                moe_cache: &mut ThreeTierMoeCache,
                                slots: &mut HashMap<String, KfdBuffer>,
                                bundle: &mut LoadedTreeBundle,
                                st: &mut BatchPipeState,
                                t_sz: usize,
                                s_idx: usize,
                                is_sparse: bool,
                                vars: &HashMap<String, i64>,
                                timing: &mut ForwardPhaseTiming|
             -> Result<(), String> {
                let next_s = s_idx + 1;
                let mut fused_next = false;
                let is_moe = matches!(bundle.steps[s_idx], LoadedStep::MoeLayer { .. });
                if !is_moe {
                    if let LoadedStep::NonMoeRun {
                        fused_next_moe_layer,
                        dense,
                        sparse,
                        ..
                    } = &mut bundle.steps[s_idx]
                    {
                        let ts = Instant::now();
                        let g = if is_sparse {
                            sparse.as_mut().unwrap_or(dense)
                        } else {
                            dense
                        };
                        g.execute(rt, vars, GPU_TIMEOUT)?;
                        timing.nonmoe_ms += ts.elapsed().as_secs_f64() * 1000.0;
                        fused_next = fused_next_moe_layer.is_some();
                        st.prep_done = fused_next;
                    }
                } else {
                    if !st.prep_done {
                        if let LoadedStep::MoeLayer { prep, .. } = &mut bundle.steps[s_idx] {
                            let tp0 = Instant::now();
                            if let Some(ref mut pg) = prep {
                                pg.execute(rt, vars, GPU_TIMEOUT)?;
                            }
                            timing.moe_prep_ms += tp0.elapsed().as_secs_f64() * 1000.0;
                        }
                    }
                    let mut plan = match st.pending.take() {
                        Some(p) => p,
                        None => {
                            let ml = match &bundle.steps[s_idx] {
                                LoadedStep::MoeLayer { moe_layer_idx, .. } => *moe_layer_idx,
                                _ => unreachable!(),
                            };
                            let tp1 = Instant::now();
                            let n_topk = t_sz * top_k;
                            let topk_eids = slots
                                .get(&bundle.spec.topk_out_slot)
                                .ok_or_else(|| format!("missing '{}'", bundle.spec.topk_out_slot))?
                                .read_i32_vec(n_topk)?;
                            let mut t0_s = vec![-1i32; n_topk];
                            let mut t1_s = vec![-1i32; n_topk];
                            let mut t2_s = vec![-1i32; n_topk];
                            let handle = moe_cache.plan_layer(ml, &topk_eids, &mut t0_s, &mut t1_s, &mut t2_s)?;
                            let has_t1 = handle.n_t1_active > 0;
                            let has_t2 = handle.n_t2_active > 0;
                            if (has_t1 || has_t2) && !same_device && !zero_copy_xchg {
                                copy_slot_bytes(slots, &bundle.spec.zin_a0_slot, &bundle.spec.zin_a1_slot)?;
                                copy_slot_bytes(slots, &bundle.spec.w_a0_slot, &bundle.spec.w_a1_slot)?;
                            }
                            slots.get_mut(&bundle.spec.t0_slots_slot).unwrap().write_i32_slice(&t0_s)?;
                            if has_t1 {
                                slots.get_mut(&bundle.spec.t1_slots_slot).unwrap().write_i32_slice(&t1_s)?;
                            }
                            wc_sfence();
                            timing.moe_plan_ms += tp1.elapsed().as_secs_f64() * 1000.0;
                            PipePlan { handle, t2_slots: t2_s, has_t1, has_t2 }
                        }
                    };

                    if let LoadedStep::MoeLayer {
                        a0_dense,
                        a0_sparse,
                        epi,
                        epi_next_prep,
                        ..
                    } = &mut bundle.steps[s_idx]
                    {
                        if plan.has_t1 {
                            bundle.moe_a1_t1.execute_async(rt, &empty_vars)?;
                        }
                        let a0_g = if is_sparse {
                            a0_sparse.as_mut().unwrap_or(a0_dense)
                        } else {
                            a0_dense
                        };
                        a0_g.execute_async(rt, vars)?;

                        let nvme_ms = moe_cache.wait_layer(&mut plan.handle)?;
                        if plan.has_t2 {
                            slots
                                .get_mut(&bundle.spec.t2_slots_slot)
                                .unwrap()
                                .write_i32_slice(&plan.t2_slots)?;
                            wc_sfence();
                            if plan.has_t1 {
                                bundle.moe_a1_t2_add.execute_async(rt, &empty_vars)?;
                            } else {
                                bundle.moe_a1_t2_only.execute_async(rt, &empty_vars)?;
                            }
                        }

                        let tp3 = Instant::now();
                        if plan.has_t2 {
                            if plan.has_t1 {
                                bundle.moe_a1_t2_add.wait_complete(rt, GPU_TIMEOUT)?;
                            } else {
                                bundle.moe_a1_t2_only.wait_complete(rt, GPU_TIMEOUT)?;
                            }
                        } else if plan.has_t1 {
                            bundle.moe_a1_t1.wait_complete(rt, GPU_TIMEOUT)?;
                        }
                        if plan.has_t1 || plan.has_t2 {
                            if !same_device && !zero_copy_xchg {
                                copy_slot_bytes(slots, &bundle.spec.zram_a1_slot, &bundle.spec.zram_a0_slot)?;
                            }
                        } else {
                            slots
                                .get_mut(&bundle.spec.zram_a0_slot)
                                .unwrap()
                                .slice_mut()?
                                .fill(0);
                        }
                        wc_sfence();
                        moe_cache.finish_layer(&mut plan.handle)?;
                        timing.nvme_wait_ms += nvme_ms;
                        timing.moe_t2_a1_ms += tp3.elapsed().as_secs_f64() * 1000.0;

                        let tp4 = Instant::now();
                        if let Some(ref mut fg) = epi_next_prep {
                            fg.execute(rt, vars, GPU_TIMEOUT)?;
                            fused_next = true;
                            st.prep_done = true;
                        } else {
                            // Sync so A's GDN/KV updates are visible before B runs this layer!
                            epi.execute(rt, vars, GPU_TIMEOUT)?;
                            st.prep_done = false;
                        }
                        timing.moe_epi_ms += tp4.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                if fused_next {
                    st.pending = plan_next_moe(moe_cache, slots, bundle, t_sz, next_s, timing)?;
                }
                Ok(())
            };

            // 2. Lockstep 1-step-offset ping-pong: A always 1 step ahead of B!
            run_one_step(
                &mut self.rt,
                &mut self.moe_cache,
                &mut self.slots,
                &mut bundle_a,
                &mut st_a,
                1,
                0,
                is_sparse_a,
                &vars_a,
                &mut timing,
            )?;

            for s in 1..n_steps {
                // B runs step (s - 1) while A's 100% EXACT NVMe for step s reads in parallel!
                run_one_step(
                    &mut self.rt,
                    &mut self.moe_cache,
                    &mut self.slots,
                    &mut bundle_b,
                    &mut st_b,
                    t_b,
                    s - 1,
                    is_sparse_b,
                    &vars_b,
                    &mut timing,
                )?;
                // A runs step s while B's 100% EXACT NVMe for step s reads in parallel!
                run_one_step(
                    &mut self.rt,
                    &mut self.moe_cache,
                    &mut self.slots,
                    &mut bundle_a,
                    &mut st_a,
                    1,
                    s,
                    is_sparse_a,
                    &vars_a,
                    &mut timing,
                )?;
            }

            // Pipeline A's taps_cat + head_argmax immediately!
            let th0 = Instant::now();
            if let Some(ref mut tg_a) = bundle_a.taps_cat {
                tg_a.execute_async(&mut self.rt, &empty_vars)?;
            }
            let argmax_a = if let Some(ref mut hg_a) = bundle_a.head_argmax {
                hg_a.execute(&mut self.rt, &vars_a, GPU_TIMEOUT)?;
                let sname = bundle_a.spec.argmax_slot.as_ref().ok_or("missing argmax_slot for T=1")?;
                self.slots[sname].read_i32_vec(1)?[0]
            } else {
                return Err("forward_step_pipelined_1_plus_b requires head_argmax for T=1".to_string());
            };
            timing.head_ms += th0.elapsed().as_secs_f64() * 1000.0;

            // Finish B's final step (step n_steps - 1)
            run_one_step(
                &mut self.rt,
                &mut self.moe_cache,
                &mut self.slots,
                &mut bundle_b,
                &mut st_b,
                t_b,
                n_steps - 1,
                is_sparse_b,
                &vars_b,
                &mut timing,
            )?;

            // Early-exit check: did argmax(anchor) match ANY depth-1 child in Batch B?
            let d1_hit = (0..t_b).any(|i| par_b[i] == -1 && tok_b[i] == argmax_a);
            let mut argmax_tokens = Vec::with_capacity(t_tot);
            argmax_tokens.push(argmax_a);

            if d1_hit {
                let th1 = Instant::now();
                if let Some(ref mut tg_b) = bundle_b.taps_cat {
                    tg_b.execute_async(&mut self.rt, &empty_vars)?;
                }
                if let Some(ref mut hg_b) = bundle_b.head_argmax {
                    hg_b.execute(&mut self.rt, &vars_b, GPU_TIMEOUT)?;
                    let sname = bundle_b.spec.argmax_slot.as_ref().ok_or("missing argmax_slot for T_b")?;
                    let am_b = self.slots[sname].read_i32_vec(t_b)?;
                    argmax_tokens.extend_from_slice(&am_b);
                } else {
                    return Err(format!(
                        "forward_step_pipelined_1_plus_b requires head_argmax for T={}",
                        t_b
                    ));
                }
                timing.head_ms += th1.elapsed().as_secs_f64() * 1000.0;
            }

            timing.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            Ok(ForwardOutput {
                argmax_tokens,
                logits_f32: None,
                timing,
            })
        })();

        self.bundles.insert(1, bundle_a);
        self.bundles.insert(t_b, bundle_b);
        res
    }

    pub fn prefill_batch_size(&self) -> Option<usize> {
        if self.use_batched_prefill {
            self.prefill_bundle.as_ref().map(|pb| pb.spec.batch_size)
        } else {
            None
        }
    }

    /// Execute one dynamic linear batched prefill chunk (`1..=batch_size`) using `prefill_bundle`
    /// with expert-centric grouped EXL3 MoE + double-buffered sequential Tier-2 NVMe streaming
    /// and ZERO Tier-1 decode cache evictions.
    pub fn forward_prefill_batched(
        &mut self,
        tokens: &[i32],
        compute_last_argmax: bool,
    ) -> Result<Option<i32>, String> {
        self.forward_prefill_batched_ex(tokens, compute_last_argmax, Some(0))
    }

    /// Batched prefill chunk with optional drafter context commit starting at `commit_drafter_from`
    /// (typically `Some(prompt_len.saturating_sub(drafter.manifest.kv_window))` so tokens that
    /// would be overwritten in the drafter's ring KV window are skipped with 0 overhead).
    pub fn forward_prefill_batched_ex(
        &mut self,
        tokens: &[i32],
        compute_last_argmax: bool,
        commit_drafter_from: Option<usize>,
    ) -> Result<Option<i32>, String> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Ok(None);
        }
        let mut pb = self
            .prefill_bundle
            .take()
            .ok_or_else(|| "No prefill_bundle loaded in engine".to_string())?;

        let res = (|| -> Result<Option<i32>, String> {
            let batch_size = pb.spec.batch_size;
            if n_tok > batch_size {
                return Err(format!(
                    "forward_prefill_batched: tokens.len()={} exceeds batch_size={}",
                    n_tok, batch_size
                ));
            }
            let past_len = self.seen_tokens;
            let kv_len = past_len + n_tok;
            let is_sparse = !self.disable_sparse && kv_len > self.manifest.dsa_topk;
            let pp_prof = std::env::var("NEMO_PP_PROF").is_ok();
            let t_pp_all = Instant::now();
            let mut ms_nonmoe = 0.0f64;
            let mut ms_prep = 0.0f64;
            let mut ms_a0 = 0.0f64;
            let mut ms_nvme = 0.0f64;
            let mut ms_a1_tail = 0.0f64;
            let mut ms_epi = 0.0f64;
            let mut tot_t2_experts = 0usize;
            let mut tot_t2_chunks = 0usize;
            let top_k = self.manifest.top_k;
            let latent_dim = self.manifest.latent_dim;
            let n_topk = n_tok * top_k;
            let zin_bytes = n_tok * latent_dim * 2;
            let z_bytes = n_tok * latent_dim * 4;

            let mut vars = HashMap::with_capacity(6);
            vars.insert("toks".to_string(), n_tok as i64);
            vars.insert("nc_sp".to_string(), past_len as i64);
            vars.insert("nc_kv_len".to_string(), kv_len as i64);
            vars.insert("nc_kl".to_string(), kv_len as i64);
            vars.insert("n_tiles".to_string(), 1i64);
            let empty_vars = HashMap::new();

            // 1. Write tokens (padded with valid 0s up to batch_size so static embed gather is always in-bounds)
            write_prefill_tokens(
                &mut self.slots,
                &pb.spec.tok_slot,
                tokens,
                batch_size,
                self.shared_mem.embed_stage.as_mut(),
            )?;

            // 2. Embed on AMD:0
            pb.embed.execute_async(&mut self.rt, &empty_vars)?;

            let mut prep_done = false;

            // 3. Walk all 40 layers (NonMoeRuns + 28x Grouped MoE layers with double-buffered T2 NVMe!)
            for step in &mut pb.steps {
                match step {
                    LoadedStep::NonMoeRun {
                        fused_next_moe_layer,
                        dense,
                        sparse,
                        ..
                    } => {
                        let g = if is_sparse {
                            sparse.as_mut().unwrap_or(dense)
                        } else {
                            dense
                        };
                        let tn0 = Instant::now();
                        g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                        ms_nonmoe += tn0.elapsed().as_secs_f64() * 1000.0;
                        prep_done = fused_next_moe_layer.is_some();
                    }
                    LoadedStep::MoeLayer {
                        moe_layer_idx,
                        prep,
                        a0_dense,
                        a0_sparse,
                        epi,
                        epi_next_prep,
                        ..
                    } => {
                        // Phase 1: Router + down_proj on AMD:0 (unless fused into previous step)
                        if !prep_done {
                            if let Some(ref mut pg) = prep {
                                let tp0 = Instant::now();
                                pg.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                ms_prep += tp0.elapsed().as_secs_f64() * 1000.0;
                            }
                        }

                        // Phase 2: Read routing IDs & weights, build expert-centric grouped plan (0 Tier-1 evictions!)
                        let topk_eids = self
                            .slots
                            .get(&pb.spec.topk_out_slot)
                            .ok_or_else(|| format!("missing '{}'", pb.spec.topk_out_slot))?
                            .read_i32_vec(n_topk)?;
                        let topk_w = read_f32_vec(
                            self.slots
                                .get(&pb.spec.w_a0_slot)
                                .ok_or_else(|| format!("missing '{}'", pb.spec.w_a0_slot))?,
                            n_topk,
                        )?;

                        let plan = self.moe_cache.plan_layer_batched(
                            *moe_layer_idx,
                            &topk_eids,
                            &topk_w,
                            n_tok,
                            top_k,
                            pb.spec.max_pairs,
                            pb.spec.max_tiles,
                        )?;
                        tot_t2_chunks += plan.t2_chunks.len();
                        for ch in &plan.t2_chunks {
                            tot_t2_experts += ch.fslots.len();
                        }

                        let mut cur_bid: Option<u64> = None;
                        let mut a1_has_written = false;
                        let mut a1_pending: Option<bool> = None; // Some(false)=set, Some(true)=add
                        let mut t0_pending: Option<bool> = None;

                        let layer_res = (|| -> Result<(), String> {
                            // Launch T2 Chunk 0 NVMe async IMMEDIATELY!
                            if !plan.t2_chunks.is_empty() {
                                cur_bid = self.moe_cache.submit_t2_chunk(&plan.t2_chunks[0])?;
                            }

                            let has_t1 = !plan.t1_dispatches.is_empty();
                            let has_t2 = !plan.t2_chunks.is_empty();

                            // Copy zin_a0 -> zin_a1 only when dual-GPU without zero-copy aliasing
                            if (has_t1 || has_t2) && !self.same_device && !self.zero_copy_xchg {
                                copy_slot_bytes_n(
                                    &mut self.slots,
                                    &pb.spec.zin_a0_slot,
                                    &pb.spec.zin_a1_slot,
                                    zin_bytes,
                                )?;
                                wc_sfence();
                            }

                            // Launch AMD:0 mixer + shared FFN ASYNC
                            let a0_g = if is_sparse {
                                a0_sparse.as_mut().unwrap_or(a0_dense)
                            } else {
                                a0_dense
                            };
                            a0_g.execute_async(&mut self.rt, &vars)?;

                            // Launch Tier-1 dispatches on AMD:1 in parallel with AMD:0 a0_g + NVMe Chunk 0!
                            let n_t1_disp = plan.t1_dispatches.len();
                            for (di, disp) in plan.t1_dispatches.iter().enumerate() {
                                write_grouped_dispatch(&mut self.slots, &pb.spec.a1_grp_slots, disp)?;
                                vars.insert("n_tiles".to_string(), disp.n_tiles as i64);
                                let use_add = a1_has_written;
                                a1_has_written = true;
                                if di + 1 < n_t1_disp {
                                    // Must complete before overwriting a1_grp_slots for next T1 dispatch
                                    if use_add {
                                        pb.moe_a1_grp_add.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                    } else {
                                        pb.moe_a1_grp_set.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                    }
                                } else {
                                    if use_add {
                                        pb.moe_a1_grp_add.execute_async(&mut self.rt, &vars)?;
                                    } else {
                                        pb.moe_a1_grp_set.execute_async(&mut self.rt, &vars)?;
                                    }
                                    a1_pending = Some(use_add);
                                }
                            }

                            // Wait for AMD:0 a0_g (shares AMD:0 scratch arena with moe_t0_grp_*!), then run Tier-0!
                            let ta0 = Instant::now();
                            a0_g.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                            ms_a0 += ta0.elapsed().as_secs_f64() * 1000.0;

                            if plan.t0_dispatches.is_empty() {
                                let z0_buf = self
                                    .slots
                                    .get_mut(&pb.spec.z0_slot)
                                    .ok_or_else(|| format!("missing '{}'", pb.spec.z0_slot))?;
                                let s = z0_buf.slice_mut()?;
                                let lim = z_bytes.min(s.len());
                                s[..lim].fill(0);
                                wc_sfence();
                            } else {
                                let n_t0_disp = plan.t0_dispatches.len();
                                for (di, disp) in plan.t0_dispatches.iter().enumerate() {
                                    write_grouped_dispatch(&mut self.slots, &pb.spec.t0_grp_slots, disp)?;
                                    vars.insert("n_tiles".to_string(), disp.n_tiles as i64);
                                    let use_add = di > 0;
                                    if di + 1 < n_t0_disp {
                                        if use_add {
                                            pb.moe_t0_grp_add.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                        } else {
                                            pb.moe_t0_grp_set.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                        }
                                    } else {
                                        if use_add {
                                            pb.moe_t0_grp_add.execute_async(&mut self.rt, &vars)?;
                                        } else {
                                            pb.moe_t0_grp_set.execute_async(&mut self.rt, &vars)?;
                                        }
                                        t0_pending = Some(use_add);
                                    }
                                }
                            }

                            // Double-buffered Tier-2 NVMe + AMD:1 loop!
                            // Chunk `c` lives in buf[c&1]; chunk `c+1` targets buf[(c+1)&1] == buf[(c-1)&1],
                            // so waiting for previous AMD:1 launch frees BOTH a1_grp_slots and buf[(c+1)&1]!
                            let double_buffered = !plan.pong_bslots.is_empty();
                            for c in 0..plan.t2_chunks.len() {
                                if let Some(bid) = cur_bid.take() {
                                    ms_nvme += self.moe_cache.wait_t2_chunk(bid)?;
                                }
                                if let Some(was_add) = a1_pending.take() {
                                    let ta1 = Instant::now();
                                    if was_add {
                                        pb.moe_a1_grp_add.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                    } else {
                                        pb.moe_a1_grp_set.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                    }
                                    ms_a1_tail += ta1.elapsed().as_secs_f64() * 1000.0;
                                }
                                if double_buffered && c + 1 < plan.t2_chunks.len() {
                                    cur_bid = self.moe_cache.submit_t2_chunk(&plan.t2_chunks[c + 1])?;
                                }
                                let n_disp = plan.t2_chunks[c].dispatches.len();
                                for (di, disp) in plan.t2_chunks[c].dispatches.iter().enumerate() {
                                    write_grouped_dispatch(&mut self.slots, &pb.spec.a1_grp_slots, disp)?;
                                    vars.insert("n_tiles".to_string(), disp.n_tiles as i64);
                                    let use_add = a1_has_written;
                                    a1_has_written = true;
                                    let is_last_disp = di + 1 == n_disp;
                                    if is_last_disp && (double_buffered || c + 1 == plan.t2_chunks.len()) {
                                        if use_add {
                                            pb.moe_a1_grp_add.execute_async(&mut self.rt, &vars)?;
                                        } else {
                                            pb.moe_a1_grp_set.execute_async(&mut self.rt, &vars)?;
                                        }
                                        a1_pending = Some(use_add);
                                    } else if use_add {
                                        pb.moe_a1_grp_add.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                    } else {
                                        pb.moe_a1_grp_set.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                    }
                                }
                                if !double_buffered && c + 1 < plan.t2_chunks.len() {
                                    cur_bid = self.moe_cache.submit_t2_chunk(&plan.t2_chunks[c + 1])?;
                                }
                            }

                            // Wait for final AMD:1 and AMD:0 Tier-0 launches before epilogue
                            if let Some(was_add) = a1_pending.take() {
                                let ta1 = Instant::now();
                                if was_add {
                                    pb.moe_a1_grp_add.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                } else {
                                    pb.moe_a1_grp_set.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                }
                                ms_a1_tail += ta1.elapsed().as_secs_f64() * 1000.0;
                            }
                            if let Some(was_add) = t0_pending.take() {
                                if was_add {
                                    pb.moe_t0_grp_add.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                } else {
                                    pb.moe_t0_grp_set.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                }
                            }

                            // Sync zram_a1 -> zram_a0 (or zero zram_a0 if AMD:1 had 0 active experts)
                            if !a1_has_written {
                                let zram_buf = self
                                    .slots
                                    .get_mut(&pb.spec.zram_a0_slot)
                                    .ok_or_else(|| format!("missing '{}'", pb.spec.zram_a0_slot))?;
                                let s = zram_buf.slice_mut()?;
                                let lim = z_bytes.min(s.len());
                                s[..lim].fill(0);
                                wc_sfence();
                            } else if !self.same_device && !self.zero_copy_xchg {
                                copy_slot_bytes_n(
                                    &mut self.slots,
                                    &pb.spec.zram_a1_slot,
                                    &pb.spec.zram_a0_slot,
                                    z_bytes,
                                )?;
                                wc_sfence();
                            }
                            Ok(())
                        })();

                        // Always reap any in-flight NVMe batch and release pins + bounce slots even on error!
                        if let Some(bid) = cur_bid.take() {
                            let _ = self.moe_cache.wait_t2_chunk(bid);
                        }
                        self.moe_cache.finish_layer_batched(plan);
                        layer_res?;

                        // Phase 4: Synchronous MoE epilogue on AMD:0 (ensures CS_DONE/L2 flush + host taps visibility!)
                        let tep = Instant::now();
                        if let Some(ref mut fused_g) = epi_next_prep {
                            fused_g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                            prep_done = true;
                        } else {
                            epi.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                            prep_done = false;
                        }
                        ms_epi += tep.elapsed().as_secs_f64() * 1000.0;
                    }
                }
            }

            // 4. Advance seen_tokens
            self.seen_tokens += n_tok;

            // 5. Optional 1-token last-position argmax (reads row `toks - 1`)
            let last_argmax = if compute_last_argmax {
                pb.head_last_argmax.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                let v = self
                    .slots
                    .get(&pb.spec.argmax_last_slot)
                    .ok_or_else(|| format!("missing '{}'", pb.spec.argmax_last_slot))?
                    .read_i32_vec(1)?;
                Some(v[0])
            } else {
                None
            };

            // 6. Drafter context commit for tokens within the last `kv_window` of the prompt!
            if let (Some(from_pos), Some(ref mut drafter)) = (commit_drafter_from, &mut self.drafter) {
                let chunk_end = past_len + n_tok;
                if chunk_end > from_pos {
                    let start_pos = past_len.max(from_pos);
                    let mut local_off = start_pos - past_len;
                    let mut cur_pos = start_pos;
                    let row_bytes = drafter.manifest.target_layer_ids.len()
                        * drafter.manifest.hidden_size
                        * 2;
                    let taps_prefix = drafter.manifest.slots.taps_in_prefix.clone();
                    let mut avail: Vec<usize> = drafter.commit_ctx.keys().copied().collect();
                    avail.sort_unstable_by(|a, b| b.cmp(a));

                    let (src_ptr, src_size) = {
                        let sb = self
                            .slots
                            .get(&pb.spec.taps_slot)
                            .ok_or_else(|| format!("missing '{}'", pb.spec.taps_slot))?;
                        let p = sb
                            .cpu_ptr
                            .ok_or_else(|| format!("slot '{}' not CPU-mapped", pb.spec.taps_slot))?;
                        (p, sb.size)
                    };

                    while local_off < n_tok {
                        let rem = n_tok - local_off;
                        let graph_t = avail
                            .iter()
                            .copied()
                            .find(|&sz| sz <= rem)
                            .or_else(|| avail.last().copied())
                            .ok_or_else(|| "no commit_ctx graphs loaded in drafter".to_string())?;
                        let take = rem.min(graph_t);
                        let src_off = local_off * row_bytes;
                        let copy_bytes = take * row_bytes;
                        if src_off + copy_bytes > src_size {
                            return Err(format!(
                                "taps_io copy out of bounds: {}+{} > {}",
                                src_off, copy_bytes, src_size
                            ));
                        }
                        let dst_name = format!("{}{}", taps_prefix, graph_t);
                        if dst_name != pb.spec.taps_slot {
                            let dst_buf = self
                                .slots
                                .get_mut(&dst_name)
                                .or_else(|| drafter.slots.get_mut(&dst_name))
                                .ok_or_else(|| {
                                    format!(
                                        "missing drafter taps slot '{}' in both engine and drafter",
                                        dst_name
                                    )
                                })?;
                            let dst_ptr = dst_buf
                                .cpu_ptr
                                .ok_or_else(|| format!("slot '{}' not CPU-mapped", dst_name))?;
                            if copy_bytes > dst_buf.size {
                                return Err(format!(
                                    "taps_io dst '{}' too small: {} > {}",
                                    dst_name, copy_bytes, dst_buf.size
                                ));
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    src_ptr.add(src_off),
                                    dst_ptr,
                                    copy_bytes,
                                );
                            }
                            wc_sfence();
                        }
                        if take == graph_t {
                            drafter.prefill_context(&mut self.rt, None, cur_pos, take)?;
                        } else {
                            let lin_path: Vec<usize> = (0..take).collect();
                            drafter.commit_context(&mut self.rt, graph_t, cur_pos, &lin_path)?;
                        }
                        local_off += take;
                        cur_pos += take;
                    }
                }
            }

            if pp_prof {
                let tot_ms = t_pp_all.elapsed().as_secs_f64() * 1000.0;
                let nvme_gb = (tot_t2_experts * self.moe_cache.cfg.host_slot_bytes) as f64 / 1e9;
                eprintln!(
                    "    [pp B={} sp={} pos={}] tot={:.0}ms ({:.1}pp/s) | nonmoe={:.0} prep={:.0} a0={:.0} nvme={:.0} ({} exp / {} ch = {:.2}GB -> {:.2}GB/s) a1_tail={:.0} epi={:.0}",
                    n_tok, is_sparse as u8, past_len, tot_ms, (n_tok as f64) / (tot_ms / 1000.0),
                    ms_nonmoe, ms_prep, ms_a0, ms_nvme, tot_t2_experts, tot_t2_chunks, nvme_gb,
                    if ms_nvme > 0.0 { nvme_gb / (ms_nvme / 1000.0) } else { 0.0 },
                    ms_a1_tail, ms_epi
                );
            }
            Ok(last_argmax)
        })();

        self.prefill_bundle = Some(pb);
        res
    }

    fn ensure_superbatch_scratch(
        &mut self,
        need_slices: usize,
        pb: &LoadedPrefillBundle,
    ) -> Result<(), String> {
        let batch_size = pb.spec.batch_size;
        if let Some(ref sc) = self.superbatch_scratch {
            if sc.cap_slices >= need_slices && sc.batch_size == batch_size {
                return Ok(());
            }
        }
        // Drop old scratch first so peak host memory never doubles when growing K!
        self.superbatch_scratch = None;

        let streams_sz = self
            .slots
            .get(&pb.spec.streams_a_slot)
            .ok_or_else(|| format!("missing slot '{}'", pb.spec.streams_a_slot))?
            .size;
        let ushared_sz = self
            .slots
            .get(&pb.spec.u_shared_slot)
            .ok_or_else(|| format!("missing slot '{}'", pb.spec.u_shared_slot))?
            .size;
        let z0_sz = self
            .slots
            .get(&pb.spec.z0_slot)
            .ok_or_else(|| format!("missing slot '{}'", pb.spec.z0_slot))?
            .size;
        let zin_sz = self
            .slots
            .get(&pb.spec.zin_a0_slot)
            .ok_or_else(|| format!("missing slot '{}'", pb.spec.zin_a0_slot))?
            .size;
        let zram_sz = self
            .slots
            .get(&pb.spec.zram_a0_slot)
            .ok_or_else(|| format!("missing slot '{}'", pb.spec.zram_a0_slot))?
            .size;

        let align256 = |n: usize| (n + 255) & !255;
        let streams_stride = align256(streams_sz);
        let ushared_stride = align256(ushared_sz);
        let z0_stride = align256(z0_sz);
        let zin_stride = align256(zin_sz);
        let zram_stride = align256(zram_sz);

        let mut total = 0usize;
        let off_streams = total;
        total += need_slices * streams_stride;
        let off_mid = total;
        total += need_slices * streams_stride;
        let off_ushared = total;
        total += need_slices * ushared_stride;
        let off_z0 = total;
        total += need_slices * z0_stride;
        let off_zin = total;
        total += need_slices * zin_stride;
        let off_zero_z0 = total;
        total += z0_stride;
        let off_scratch_zram = total;
        total += zram_stride;

        let alloc_sz = (total.max(4096) + 4095) & !4095;
        let dev = &mut self.rt.devices[self.vram_dev_idx];
        let mut host_buf = dev.alloc(alloc_sz, AllocKind::HostUserptrCoherent)?;
        if let Ok(s) = host_buf.slice_mut() {
            s[off_zero_z0..off_zero_z0 + z0_stride].fill(0);
        }
        let mut sig_buf = dev.alloc(4096, AllocKind::HostUncachedGtt)?;
        if let Ok(s) = sig_buf.slice_mut() {
            s.fill(0);
        }
        wc_sfence();

        self.superbatch_scratch = Some(SuperbatchScratch {
            dev_idx: self.vram_dev_idx,
            cap_slices: need_slices,
            batch_size,
            streams_stride,
            ushared_stride,
            z0_stride,
            zin_stride,
            streams_row_bytes: streams_sz / batch_size,
            ushared_row_bytes: ushared_sz / batch_size,
            z0_row_bytes: z0_sz / batch_size,
            zin_row_bytes: zin_sz / batch_size,
            zram_row_bytes: zram_sz / batch_size,
            host_buf,
            sig_buf,
            sig_val: 0,
            off_streams,
            off_mid,
            off_ushared,
            off_z0,
            off_zin,
            off_zero_z0,
            off_scratch_zram,
        });
        Ok(())
    }

    /// Layer-Outer, Slice-Inner Super-Batch Prefill across arbitrarily long prompts:
    /// - Splits `tokens` into super-batches of up to `superbatch_max_tokens` (`<= 12` slices of `B=256`).
    /// - Within each super-batch (`K` slices), runs each layer across ALL `K` slices in strict
    ///   causal order `c = 0..K-1`, unioning & deduplicating missing Tier-2 experts across all `K`
    ///   slices so every missing expert in layer `L` is read from NVMe **EXACTLY ONCE** sequentially!
    /// - Uses hardware `AMD:0` SDMA6 (`Sdma6Builder::copy_linear`) for all VRAM <-> Host staging
    ///   (ZERO CPU reads from `VramRebar` or WC GTT buffers!) and ZERO Tier-1 cache evictions!
    pub fn forward_prefill_superbatch(
        &mut self,
        tokens: &[i32],
        compute_last_argmax: bool,
        commit_drafter_from: Option<usize>,
    ) -> Result<Option<i32>, String> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let batch_size = self
            .prefill_bundle
            .as_ref()
            .ok_or_else(|| "No prefill_bundle loaded in engine".to_string())?
            .spec
            .batch_size;
        let max_slices = (self.superbatch_max_tokens / batch_size).max(1);
        let sb_cap = max_slices * batch_size;

        let mut last_tok = None;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_n = (tokens.len() - offset).min(sb_cap);
            let is_last = offset + chunk_n >= tokens.len();
            let sub = &tokens[offset..offset + chunk_n];
            let out = if chunk_n <= batch_size || max_slices <= 1 {
                self.forward_prefill_batched_ex(
                    sub,
                    compute_last_argmax && is_last,
                    commit_drafter_from,
                )?
            } else {
                self.forward_prefill_superbatch_inner(
                    sub,
                    compute_last_argmax && is_last,
                    commit_drafter_from,
                )?
            };
            if is_last {
                last_tok = out;
            }
            offset += chunk_n;
        }
        Ok(last_tok)
    }

    fn forward_prefill_superbatch_inner(
        &mut self,
        tokens: &[i32],
        compute_last_argmax: bool,
        commit_drafter_from: Option<usize>,
    ) -> Result<Option<i32>, String> {
        let mut pb = self
            .prefill_bundle
            .take()
            .ok_or_else(|| "No prefill_bundle loaded in engine".to_string())?;

        let batch_size = pb.spec.batch_size;
        let k_slices = tokens.len().div_ceil(batch_size);
        if let Err(e) = self.ensure_superbatch_scratch(k_slices, &pb) {
            self.prefill_bundle = Some(pb);
            return Err(e);
        }
        let mut sb = self.superbatch_scratch.take().unwrap();

        let res = (|| -> Result<Option<i32>, String> {
            let base_pos = self.seen_tokens;
            let pp_prof = std::env::var("NEMO_PP_PROF").is_ok();
            let t_pp_all = Instant::now();
            let mut ms_embed = 0.0f64;
            let mut ms_nonmoe = 0.0f64;
            let mut ms_prep = 0.0f64;
            let mut ms_a0 = 0.0f64;
            let mut ms_nvme = 0.0f64;
            let mut ms_a1_t2 = 0.0f64;
            let mut ms_epi = 0.0f64;
            let mut ms_head = 0.0f64;
            let mut ms_sdma = 0.0f64;
            let mut tot_t2_experts = 0usize;
            let mut tot_t2_chunks = 0usize;

            let top_k = self.manifest.top_k;
            let latent_dim = self.manifest.latent_dim;
            let n_taps = self.manifest.target_layer_ids.len();
            let hidden_bytes = self.manifest.hidden_size * 2;
            let tap_row_bytes = n_taps * hidden_bytes;
            let use_a0_for_a1 = self.same_device || self.zero_copy_xchg;
            let a1_zin_slot = if use_a0_for_a1 {
                pb.spec.zin_a0_slot.clone()
            } else {
                pb.spec.zin_a1_slot.clone()
            };
            let a1_zram_slot = if use_a0_for_a1 {
                pb.spec.zram_a0_slot.clone()
            } else {
                pb.spec.zram_a1_slot.clone()
            };

            let streams_a_va = *self
                .slot_vas
                .get(&pb.spec.streams_a_slot)
                .ok_or_else(|| format!("missing slot VA '{}'", pb.spec.streams_a_slot))?;
            let streams_b_va = *self
                .slot_vas
                .get(&pb.spec.streams_b_slot)
                .ok_or_else(|| format!("missing slot VA '{}'", pb.spec.streams_b_slot))?;
            let u_shared_va = *self
                .slot_vas
                .get(&pb.spec.u_shared_slot)
                .ok_or_else(|| format!("missing slot VA '{}'", pb.spec.u_shared_slot))?;
            let z0_va = *self
                .slot_vas
                .get(&pb.spec.z0_slot)
                .ok_or_else(|| format!("missing slot VA '{}'", pb.spec.z0_slot))?;
            let zin_a0_va = *self
                .slot_vas
                .get(&pb.spec.zin_a0_slot)
                .ok_or_else(|| format!("missing slot VA '{}'", pb.spec.zin_a0_slot))?;
            let zram_a0_va = *self
                .slot_vas
                .get(&pb.spec.zram_a0_slot)
                .ok_or_else(|| format!("missing slot VA '{}'", pb.spec.zram_a0_slot))?;

            // Per-slice geometry (identical causal position & sparse threshold to batched_ex!)
            let mut s_start = Vec::with_capacity(k_slices);
            let mut s_len = Vec::with_capacity(k_slices);
            let mut s_past = Vec::with_capacity(k_slices);
            let mut s_kv_len = Vec::with_capacity(k_slices);
            let mut s_is_sparse = Vec::with_capacity(k_slices);
            let mut s_tap_t0 = Vec::with_capacity(k_slices);
            let mut slice_taps: Vec<Option<Vec<u8>>> = Vec::with_capacity(k_slices);
            let has_drafter = self.drafter.is_some();
            for c in 0..k_slices {
                let st = c * batch_size;
                let len = (tokens.len() - st).min(batch_size);
                let past = base_pos + st;
                let kvl = past + len;
                s_start.push(st);
                s_len.push(len);
                s_past.push(past);
                s_kv_len.push(kvl);
                s_is_sparse.push(!self.disable_sparse && kvl > self.manifest.dsa_topk);
                let need_taps = has_drafter
                    && commit_drafter_from.map(|from| kvl > from).unwrap_or(false);
                let t0 = commit_drafter_from
                    .map(|from| from.saturating_sub(past))
                    .unwrap_or(0);
                s_tap_t0.push(t0);
                if need_taps {
                    slice_taps.push(Some(vec![0u8; len * tap_row_bytes]));
                } else {
                    slice_taps.push(None);
                }
            }

            let mut slice_topk_eids: Vec<Vec<i32>> = vec![Vec::new(); k_slices];
            let mut slice_topk_w: Vec<Vec<f32>> = vec![Vec::new(); k_slices];
            let mut slice_zram_f32: Vec<Vec<f32>> = (0..k_slices)
                .map(|c| vec![0.0f32; s_len[c] * latent_dim])
                .collect();
            let mut slice_a1_written = vec![false; k_slices];
            let mut slice_t0_written = vec![false; k_slices];

            let mut vars = HashMap::with_capacity(6);
            vars.insert("n_tiles".to_string(), 1i64);
            let empty_vars = HashMap::new();

            let mut cur_is_a = true;
            let mut prep_done = false;
            let mut last_slice_on_gpu = false;
            let mut start_step = 0usize;

            // 1. Embed (+ fuse directly into steps[0] if steps[0] is NonMoeRun, saving 2*K SDMA6 transfers!)
            if matches!(pb.steps.first(), Some(LoadedStep::NonMoeRun { .. })) {
                let is_last_step = pb.steps.len() == 1;
                if let LoadedStep::NonMoeRun {
                    ref tap_indices,
                    fused_next_moe_layer,
                    ref mut dense,
                    ref mut sparse,
                } = pb.steps[0]
                {
                    let other_va = streams_b_va;
                    let has_fused_prep = fused_next_moe_layer.is_some();
                    for c in 0..k_slices {
                        let n_tok_c = s_len[c];
                        write_prefill_tokens(
                            &mut self.slots,
                            &pb.spec.tok_slot,
                            &tokens[s_start[c]..s_start[c] + n_tok_c],
                            batch_size,
                            self.shared_mem.embed_stage.as_mut(),
                        )?;
                        let te0 = Instant::now();
                        pb.embed.execute_async(&mut self.rt, &empty_vars)?;
                        ms_embed += te0.elapsed().as_secs_f64() * 1000.0;

                        vars.insert("toks".to_string(), n_tok_c as i64);
                        vars.insert("nc_sp".to_string(), s_past[c] as i64);
                        vars.insert("nc_kv_len".to_string(), s_kv_len[c] as i64);
                        vars.insert("nc_kl".to_string(), s_kv_len[c] as i64);
                        let g: &mut AotGraphRunner = if s_is_sparse[c] {
                            sparse.as_mut().unwrap_or(&mut *dense)
                        } else {
                            &mut *dense
                        };
                        let tn0 = Instant::now();
                        g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                        ms_nonmoe += tn0.elapsed().as_secs_f64() * 1000.0;

                        if !tap_indices.is_empty() {
                            if let Some(ref mut dst_taps) = slice_taps[c] {
                                let tbuf = self
                                    .slots
                                    .get(&pb.spec.taps_slot)
                                    .ok_or_else(|| format!("missing '{}'", pb.spec.taps_slot))?;
                                for &ti in tap_indices {
                                    copy_tap_into_slice(
                                        tbuf,
                                        dst_taps,
                                        ti,
                                        n_taps,
                                        hidden_bytes,
                                        s_tap_t0[c],
                                        n_tok_c,
                                    )?;
                                }
                            }
                        }

                        if is_last_step && c + 1 == k_slices {
                            last_slice_on_gpu = true;
                        } else {
                            let st_bytes = n_tok_c * sb.streams_row_bytes;
                            if has_fused_prep {
                                let zin_bytes = n_tok_c * sb.zin_row_bytes;
                                ms_sdma += sb.sdma_copies(
                                    &mut self.rt,
                                    &[
                                        (sb.streams_va(c), other_va, st_bytes),
                                        (sb.zin_va(c), zin_a0_va, zin_bytes),
                                    ],
                                )?;
                            } else {
                                ms_sdma += sb.sdma_copies(
                                    &mut self.rt,
                                    &[(sb.streams_va(c), other_va, st_bytes)],
                                )?;
                            }
                        }

                        if has_fused_prep {
                            let n_topk_c = n_tok_c * top_k;
                            slice_topk_eids[c] = self
                                .slots
                                .get(&pb.spec.topk_out_slot)
                                .ok_or_else(|| format!("missing '{}'", pb.spec.topk_out_slot))?
                                .read_i32_vec(n_topk_c)?;
                            slice_topk_w[c] = read_f32_vec(
                                self.slots
                                    .get(&pb.spec.w_a0_slot)
                                    .ok_or_else(|| format!("missing '{}'", pb.spec.w_a0_slot))?,
                                n_topk_c,
                            )?;
                        }
                    }
                    cur_is_a = false;
                    prep_done = has_fused_prep;
                    start_step = 1;
                }
            } else {
                for c in 0..k_slices {
                    let n_tok_c = s_len[c];
                    write_prefill_tokens(
                        &mut self.slots,
                        &pb.spec.tok_slot,
                        &tokens[s_start[c]..s_start[c] + n_tok_c],
                        batch_size,
                        self.shared_mem.embed_stage.as_mut(),
                    )?;
                    let te0 = Instant::now();
                    pb.embed.execute(&mut self.rt, &empty_vars, GPU_TIMEOUT)?;
                    ms_embed += te0.elapsed().as_secs_f64() * 1000.0;
                    ms_sdma += sb.sdma_copies(
                        &mut self.rt,
                        &[(sb.streams_va(c), streams_a_va, n_tok_c * sb.streams_row_bytes)],
                    )?;
                }
            }

            // 2. Layer-Outer, Slice-Inner 40-layer forward pass!
            let total_steps = pb.steps.len();
            for step_idx in start_step..total_steps {
                let is_last_step = step_idx + 1 == total_steps;
                let cur_stream_va = if cur_is_a { streams_a_va } else { streams_b_va };
                let other_stream_va = if cur_is_a { streams_b_va } else { streams_a_va };

                let (head_steps, tail_steps) = pb.steps.split_at_mut(step_idx + 1);
                match &mut head_steps[step_idx] {
                    LoadedStep::NonMoeRun {
                        tap_indices,
                        fused_next_moe_layer,
                        dense,
                        sparse,
                    } => {
                        let has_fused_prep = fused_next_moe_layer.is_some();
                        for c in 0..k_slices {
                            let n_tok_c = s_len[c];
                            let st_bytes = n_tok_c * sb.streams_row_bytes;
                            ms_sdma += sb.sdma_copies(
                                &mut self.rt,
                                &[(cur_stream_va, sb.streams_va(c), st_bytes)],
                            )?;
                            vars.insert("toks".to_string(), n_tok_c as i64);
                            vars.insert("nc_sp".to_string(), s_past[c] as i64);
                            vars.insert("nc_kv_len".to_string(), s_kv_len[c] as i64);
                            vars.insert("nc_kl".to_string(), s_kv_len[c] as i64);
                            let g: &mut AotGraphRunner = if s_is_sparse[c] {
                                sparse.as_mut().unwrap_or(&mut *dense)
                            } else {
                                &mut *dense
                            };
                            let tn0 = Instant::now();
                            g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                            ms_nonmoe += tn0.elapsed().as_secs_f64() * 1000.0;

                            if !tap_indices.is_empty() {
                                if let Some(ref mut dst_taps) = slice_taps[c] {
                                    let tbuf = self
                                        .slots
                                        .get(&pb.spec.taps_slot)
                                        .ok_or_else(|| format!("missing '{}'", pb.spec.taps_slot))?;
                                    for &ti in tap_indices.iter() {
                                        copy_tap_into_slice(
                                            tbuf,
                                            dst_taps,
                                            ti,
                                            n_taps,
                                            hidden_bytes,
                                            s_tap_t0[c],
                                            n_tok_c,
                                        )?;
                                    }
                                }
                            }

                            if is_last_step && c + 1 == k_slices {
                                last_slice_on_gpu = true;
                            } else if has_fused_prep {
                                let zin_bytes = n_tok_c * sb.zin_row_bytes;
                                ms_sdma += sb.sdma_copies(
                                    &mut self.rt,
                                    &[
                                        (sb.streams_va(c), other_stream_va, st_bytes),
                                        (sb.zin_va(c), zin_a0_va, zin_bytes),
                                    ],
                                )?;
                            } else {
                                ms_sdma += sb.sdma_copies(
                                    &mut self.rt,
                                    &[(sb.streams_va(c), other_stream_va, st_bytes)],
                                )?;
                            }

                            if has_fused_prep {
                                let n_topk_c = n_tok_c * top_k;
                                slice_topk_eids[c] = self
                                    .slots
                                    .get(&pb.spec.topk_out_slot)
                                    .ok_or_else(|| format!("missing '{}'", pb.spec.topk_out_slot))?
                                    .read_i32_vec(n_topk_c)?;
                                slice_topk_w[c] = read_f32_vec(
                                    self.slots
                                        .get(&pb.spec.w_a0_slot)
                                        .ok_or_else(|| format!("missing '{}'", pb.spec.w_a0_slot))?,
                                    n_topk_c,
                                )?;
                            }
                        }
                        cur_is_a = !cur_is_a;
                        prep_done = has_fused_prep;
                    }
                    LoadedStep::MoeLayer {
                        moe_layer_idx,
                        tap_idx,
                        prep,
                        a0_dense,
                        a0_sparse,
                        epi,
                        epi_next_prep,
                        ..
                    } => {
                        // Phase 1: Standalone prep across all K slices (only when not already fused!)
                        if !prep_done {
                            if let Some(ref mut pg) = prep {
                                for c in 0..k_slices {
                                    let n_tok_c = s_len[c];
                                    let st_bytes = n_tok_c * sb.streams_row_bytes;
                                    let zin_bytes = n_tok_c * sb.zin_row_bytes;
                                    ms_sdma += sb.sdma_copies(
                                        &mut self.rt,
                                        &[(cur_stream_va, sb.streams_va(c), st_bytes)],
                                    )?;
                                    vars.insert("toks".to_string(), n_tok_c as i64);
                                    let tp0 = Instant::now();
                                    pg.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                    ms_prep += tp0.elapsed().as_secs_f64() * 1000.0;
                                    ms_sdma += sb.sdma_copies(
                                        &mut self.rt,
                                        &[(sb.zin_va(c), zin_a0_va, zin_bytes)],
                                    )?;
                                    let n_topk_c = n_tok_c * top_k;
                                    slice_topk_eids[c] = self
                                        .slots
                                        .get(&pb.spec.topk_out_slot)
                                        .ok_or_else(|| format!("missing '{}'", pb.spec.topk_out_slot))?
                                        .read_i32_vec(n_topk_c)?;
                                    slice_topk_w[c] = read_f32_vec(
                                        self.slots
                                            .get(&pb.spec.w_a0_slot)
                                            .ok_or_else(|| format!("missing '{}'", pb.spec.w_a0_slot))?,
                                        n_topk_c,
                                    )?;
                                }
                            }
                        }

                        // Phase 2: Union & deduplicate all K slices' missing T2 experts (sorted ascending!)
                        let slice_inputs: Vec<SuperbatchSliceInput<'_>> = (0..k_slices)
                            .map(|c| SuperbatchSliceInput {
                                topk_eids: &slice_topk_eids[c],
                                topk_w: &slice_topk_w[c],
                                n_tok: s_len[c],
                            })
                            .collect();
                        let sb_admit_min_hits = (tokens.len() / 64).clamp(4, 24);
                        let mut plan = self.moe_cache.plan_layer_superbatch(
                            *moe_layer_idx,
                            &slice_inputs,
                            top_k,
                            pb.spec.max_pairs,
                            pb.spec.max_tiles,
                        )?;
                        tot_t2_chunks += plan.t2_chunks.len();
                        for ch in &plan.t2_chunks {
                            tot_t2_experts += ch.fslots.len();
                        }
                        slice_a1_written.fill(false);
                        slice_t0_written.fill(false);

                        // Phase 3: TRUE 3-WAY INTERLEAVED (AMD:0 a0+T0) || (NVMe T2 Chunks 0..N) || (AMD:1 T1+T2)!
                        let mut cur_bid: Option<u64> = None;
                        let double_buffered = !plan.pong_bslots.is_empty();
                        let n_chunks = plan.t2_chunks.len();
                        let mut next_ch_i = 0usize;
                        let layer_res = (|| -> Result<(), String> {
                            if n_chunks > 0 {
                                cur_bid =
                                    self.moe_cache.submit_superbatch_t2_chunk(&plan.t2_chunks[0])?;
                            }

                            // 3a. Strict causal order c = 0..K: AMD:0 (a0_g + T0) overlapped with AMD:1 (T1 + ready T2 chunks!)
                            for c in 0..k_slices {
                                let n_tok_c = s_len[c];
                                let st_bytes = n_tok_c * sb.streams_row_bytes;
                                let us_bytes = n_tok_c * sb.ushared_row_bytes;
                                let z_bytes = n_tok_c * sb.z0_row_bytes;
                                let zin_bytes = n_tok_c * sb.zin_row_bytes;
                                let has_t0_c = !plan.t0_dispatches[c].is_empty();
                                let has_t1_c = !plan.t1_dispatches[c].is_empty();

                                if (has_t0_c && !has_t1_c) || (has_t1_c && use_a0_for_a1) {
                                    ms_sdma += sb.sdma_copies(
                                        &mut self.rt,
                                        &[
                                            (cur_stream_va, sb.streams_va(c), st_bytes),
                                            (zin_a0_va, sb.zin_va(c), zin_bytes),
                                        ],
                                    )?;
                                } else {
                                    ms_sdma += sb.sdma_copies(
                                        &mut self.rt,
                                        &[(cur_stream_va, sb.streams_va(c), st_bytes)],
                                    )?;
                                }
                                if has_t1_c && !use_a0_for_a1 {
                                    let zin_src = sb.zin_slice(c, zin_bytes)?;
                                    self.slots
                                        .get_mut(&a1_zin_slot)
                                        .ok_or_else(|| format!("missing '{}'", a1_zin_slot))?
                                        .write_bytes(0, zin_src)?;
                                    wc_sfence();
                                }

                                vars.insert("toks".to_string(), n_tok_c as i64);
                                vars.insert("nc_sp".to_string(), s_past[c] as i64);
                                vars.insert("nc_kv_len".to_string(), s_kv_len[c] as i64);
                                vars.insert("nc_kl".to_string(), s_kv_len[c] as i64);

                                let a0_g: &mut AotGraphRunner = if s_is_sparse[c] {
                                    a0_sparse.as_mut().unwrap_or(&mut *a0_dense)
                                } else {
                                    &mut *a0_dense
                                };
                                a0_g.execute_async(&mut self.rt, &vars)?;

                                // Overlap AMD:1 T1[c] AND any ready NVMe T2 chunk while AMD:0 a0_g runs!
                                // (a0_g NEVER reads zin_a0 or zram_a0 — only T0 reads zin_a0 after a0_g!)
                                let mut zin_a0_dirty = false;
                                if has_t1_c {
                                    for (di, disp) in plan.t1_dispatches[c].iter().enumerate() {
                                        write_grouped_dispatch(
                                            &mut self.slots,
                                            &pb.spec.a1_grp_slots,
                                            disp,
                                        )?;
                                        vars.insert("n_tiles".to_string(), disp.n_tiles as i64);
                                        if di == 0 {
                                            pb.moe_a1_grp_set.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                        } else {
                                            pb.moe_a1_grp_add.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                        }
                                    }
                                    let n_f32 = n_tok_c * latent_dim;
                                    if use_a0_for_a1 {
                                        ms_sdma += sb.sdma_copies(
                                            &mut self.rt,
                                            &[(sb.scratch_zram_va(), zram_a0_va, n_tok_c * sb.zram_row_bytes)],
                                        )?;
                                        let src = sb.scratch_zram_f32(n_f32)?;
                                        if !slice_a1_written[c] {
                                            slice_zram_f32[c].copy_from_slice(src);
                                            slice_a1_written[c] = true;
                                        } else {
                                            for (d, &s) in slice_zram_f32[c].iter_mut().zip(src.iter()) {
                                                *d += s;
                                            }
                                        }
                                    } else {
                                        let v = read_f32_vec(
                                            self.slots
                                                .get(&a1_zram_slot)
                                                .ok_or_else(|| format!("missing '{}'", a1_zram_slot))?,
                                            n_f32,
                                        )?;
                                        if !slice_a1_written[c] {
                                            slice_zram_f32[c].copy_from_slice(&v);
                                            slice_a1_written[c] = true;
                                        } else {
                                            for (d, &s) in slice_zram_f32[c].iter_mut().zip(v.iter()) {
                                                *d += s;
                                            }
                                        }
                                    }
                                }

                                // Non-blocking poll: if current NVMe T2 chunk landed while a0_g is running,
                                // immediately launch NVMe[next+1] AND run AMD:1 on ready chunk right now!
                                if next_ch_i < n_chunks {
                                    let ready = cur_bid
                                        .map(|b| self.moe_cache.streamer.poll_batch(b).unwrap_or(false))
                                        .unwrap_or(false);
                                    if ready {
                                        let ch_i = next_ch_i;
                                        next_ch_i += 1;
                                        if let Some(bid) = cur_bid.take() {
                                            ms_nvme += self.moe_cache.wait_t2_chunk(bid)?;
                                        }
                                        if double_buffered && ch_i + 1 < n_chunks {
                                            cur_bid = self
                                                .moe_cache
                                                .submit_superbatch_t2_chunk(&plan.t2_chunks[ch_i + 1])?;
                                        }
                                        for &(sc_idx, ref dispatches) in &plan.t2_chunks[ch_i].slice_dispatches {
                                            let nt_s = s_len[sc_idx];
                                            let zb_s = nt_s * sb.zin_row_bytes;
                                            let zr_s = nt_s * sb.zram_row_bytes;
                                            let nf_s = nt_s * latent_dim;
                                            let zin_src = sb.zin_slice(sc_idx, zb_s)?;
                                            self.slots
                                                .get_mut(&a1_zin_slot)
                                                .ok_or_else(|| format!("missing '{}'", a1_zin_slot))?
                                                .write_bytes(0, zin_src)?;
                                            wc_sfence();
                                            if use_a0_for_a1 {
                                                zin_a0_dirty = true;
                                            }
                                            vars.insert("toks".to_string(), nt_s as i64);
                                            let ta1 = Instant::now();
                                            for (di, disp) in dispatches.iter().enumerate() {
                                                write_grouped_dispatch(&mut self.slots, &pb.spec.a1_grp_slots, disp)?;
                                                vars.insert("n_tiles".to_string(), disp.n_tiles as i64);
                                                if di == 0 {
                                                    pb.moe_a1_grp_set.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                                } else {
                                                    pb.moe_a1_grp_add.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                                }
                                            }
                                            ms_a1_t2 += ta1.elapsed().as_secs_f64() * 1000.0;
                                            if use_a0_for_a1 {
                                                ms_sdma += sb.sdma_copies(
                                                    &mut self.rt,
                                                    &[(sb.scratch_zram_va(), zram_a0_va, zr_s)],
                                                )?;
                                                let src = sb.scratch_zram_f32(nf_s)?;
                                                if !slice_a1_written[sc_idx] {
                                                    slice_zram_f32[sc_idx].copy_from_slice(src);
                                                    slice_a1_written[sc_idx] = true;
                                                } else {
                                                    for (d, &s) in slice_zram_f32[sc_idx].iter_mut().zip(src.iter()) {
                                                        *d += s;
                                                    }
                                                }
                                            } else {
                                                let v = read_f32_vec(
                                                    self.slots
                                                        .get(&a1_zram_slot)
                                                        .ok_or_else(|| format!("missing '{}'", a1_zram_slot))?,
                                                    nf_s,
                                                )?;
                                                if !slice_a1_written[sc_idx] {
                                                    slice_zram_f32[sc_idx].copy_from_slice(&v);
                                                    slice_a1_written[sc_idx] = true;
                                                } else {
                                                    for (d, &s) in slice_zram_f32[sc_idx].iter_mut().zip(v.iter()) {
                                                        *d += s;
                                                    }
                                                }
                                            }
                                        }
                                        self.moe_cache.admit_superbatch_chunk(&mut plan, ch_i, sb_admit_min_hits);
                                        if !double_buffered && ch_i + 1 < n_chunks {
                                            cur_bid = self
                                                .moe_cache
                                                .submit_superbatch_t2_chunk(&plan.t2_chunks[ch_i + 1])?;
                                        }
                                    }
                                }

                                // Wait AMD:0 a0_g, restore zin_a0[c] if T2 overwrote it, then run AMD:0 Tier-0!
                                let ta0 = Instant::now();
                                a0_g.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                if has_t0_c && (zin_a0_dirty || (has_t1_c && !use_a0_for_a1)) {
                                    ms_sdma += sb.sdma_copies(
                                        &mut self.rt,
                                        &[(zin_a0_va, sb.zin_va(c), zin_bytes)],
                                    )?;
                                }
                                vars.insert("toks".to_string(), n_tok_c as i64);
                                let mut t0_pending: Option<bool> = None;
                                if has_t0_c {
                                    let n_t0 = plan.t0_dispatches[c].len();
                                    for (di, disp) in plan.t0_dispatches[c].iter().enumerate() {
                                        write_grouped_dispatch(
                                            &mut self.slots,
                                            &pb.spec.t0_grp_slots,
                                            disp,
                                        )?;
                                        vars.insert("n_tiles".to_string(), disp.n_tiles as i64);
                                        let use_add = di > 0;
                                        if di + 1 < n_t0 {
                                            if use_add {
                                                pb.moe_t0_grp_add.execute(
                                                    &mut self.rt,
                                                    &vars,
                                                    GPU_TIMEOUT,
                                                )?;
                                            } else {
                                                pb.moe_t0_grp_set.execute(
                                                    &mut self.rt,
                                                    &vars,
                                                    GPU_TIMEOUT,
                                                )?;
                                            }
                                        } else {
                                            if use_add {
                                                pb.moe_t0_grp_add
                                                    .execute_async(&mut self.rt, &vars)?;
                                            } else {
                                                pb.moe_t0_grp_set
                                                    .execute_async(&mut self.rt, &vars)?;
                                            }
                                            t0_pending = Some(use_add);
                                        }
                                    }
                                    slice_t0_written[c] = true;
                                }
                                if let Some(was_add) = t0_pending {
                                    if was_add {
                                        pb.moe_t0_grp_add.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                    } else {
                                        pb.moe_t0_grp_set.wait_complete(&mut self.rt, GPU_TIMEOUT)?;
                                    }
                                }
                                ms_a0 += ta0.elapsed().as_secs_f64() * 1000.0;

                                // Single batched SDMA6 save of (streams_mid, u_shared, optional z0)
                                let mut save_ops: [(u64, u64, usize); 3] = [
                                    (sb.mid_va(c), other_stream_va, st_bytes),
                                    (sb.ushared_va(c), u_shared_va, us_bytes),
                                    (0, 0, 0),
                                ];
                                let mut n_ops = 2usize;
                                if has_t0_c {
                                    save_ops[n_ops] = (sb.z0_va(c), z0_va, z_bytes);
                                    n_ops += 1;
                                }
                                ms_sdma += sb.sdma_copies(&mut self.rt, &save_ops[..n_ops])?;
                            }

                            // 3b. Finish any remaining Tier-2 NVMe + AMD:1 chunks!
                            for ch_i in next_ch_i..n_chunks {
                                if let Some(bid) = cur_bid.take() {
                                    ms_nvme += self.moe_cache.wait_t2_chunk(bid)?;
                                }
                                if double_buffered && ch_i + 1 < n_chunks {
                                    cur_bid = self
                                        .moe_cache
                                        .submit_superbatch_t2_chunk(&plan.t2_chunks[ch_i + 1])?;
                                }
                                for &(c, ref dispatches) in &plan.t2_chunks[ch_i].slice_dispatches {
                                    let n_tok_c = s_len[c];
                                    let zin_bytes = n_tok_c * sb.zin_row_bytes;
                                    let zram_bytes = n_tok_c * sb.zram_row_bytes;
                                    let n_f32 = n_tok_c * latent_dim;

                                    // WB RAM -> WC GTT fast write (~25 us)
                                    let zin_src = sb.zin_slice(c, zin_bytes)?;
                                    self.slots
                                        .get_mut(&a1_zin_slot)
                                        .ok_or_else(|| format!("missing '{}'", a1_zin_slot))?
                                        .write_bytes(0, zin_src)?;
                                    wc_sfence();

                                    vars.insert("toks".to_string(), n_tok_c as i64);
                                    let ta1 = Instant::now();
                                    for (di, disp) in dispatches.iter().enumerate() {
                                        write_grouped_dispatch(
                                            &mut self.slots,
                                            &pb.spec.a1_grp_slots,
                                            disp,
                                        )?;
                                        vars.insert("n_tiles".to_string(), disp.n_tiles as i64);
                                        if di == 0 {
                                            pb.moe_a1_grp_set.execute(
                                                &mut self.rt,
                                                &vars,
                                                GPU_TIMEOUT,
                                            )?;
                                        } else {
                                            pb.moe_a1_grp_add.execute(
                                                &mut self.rt,
                                                &vars,
                                                GPU_TIMEOUT,
                                            )?;
                                        }
                                    }
                                    ms_a1_t2 += ta1.elapsed().as_secs_f64() * 1000.0;

                                    // SDMA6 readback -> WB RAM + f32 accumulate into slice_zram_f32[c] (0 WC CPU reads!)
                                    if use_a0_for_a1 {
                                        ms_sdma += sb.sdma_copies(
                                            &mut self.rt,
                                            &[(sb.scratch_zram_va(), zram_a0_va, zram_bytes)],
                                        )?;
                                        let src = sb.scratch_zram_f32(n_f32)?;
                                        if !slice_a1_written[c] {
                                            slice_zram_f32[c].copy_from_slice(src);
                                            slice_a1_written[c] = true;
                                        } else {
                                            for (d, &s) in
                                                slice_zram_f32[c].iter_mut().zip(src.iter())
                                            {
                                                *d += s;
                                            }
                                        }
                                    } else {
                                        let v = read_f32_vec(
                                            self.slots
                                                .get(&a1_zram_slot)
                                                .ok_or_else(|| format!("missing '{}'", a1_zram_slot))?,
                                            n_f32,
                                        )?;
                                        if !slice_a1_written[c] {
                                            slice_zram_f32[c].copy_from_slice(&v);
                                            slice_a1_written[c] = true;
                                        } else {
                                            for (d, &s) in
                                                slice_zram_f32[c].iter_mut().zip(v.iter())
                                            {
                                                *d += s;
                                            }
                                        }
                                    }
                                }
                                self.moe_cache.admit_superbatch_chunk(&mut plan, ch_i, sb_admit_min_hits);
                                if !double_buffered && ch_i + 1 < n_chunks {
                                    cur_bid = self
                                        .moe_cache
                                        .submit_superbatch_t2_chunk(&plan.t2_chunks[ch_i + 1])?;
                                }
                            }
                            Ok(())
                        })();

                        if let Some(bid) = cur_bid.take() {
                            let _ = self.moe_cache.wait_t2_chunk(bid);
                        }
                        self.moe_cache.finish_layer_superbatch(plan);
                        layer_res?;

                        // Phase 4: MoE epilogue (+ optional fused epi_next_prep OR chained next MoE prep!)
                        let mut next_standalone_prep: Option<&mut AotGraphRunner> =
                            if epi_next_prep.is_none() {
                                match tail_steps.first_mut() {
                                    Some(LoadedStep::MoeLayer { prep: Some(pg), .. }) => Some(pg),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                        let has_next_prep =
                            epi_next_prep.is_some() || next_standalone_prep.is_some();

                        for c in 0..k_slices {
                            let n_tok_c = s_len[c];
                            let st_bytes = n_tok_c * sb.streams_row_bytes;
                            let us_bytes = n_tok_c * sb.ushared_row_bytes;
                            let z_bytes = n_tok_c * sb.z0_row_bytes;
                            let zin_bytes = n_tok_c * sb.zin_row_bytes;

                            // Write slice_zram_f32[c] (or zeros) -> zram_a0_slot (fast WB -> WC write!)
                            {
                                let zram_buf = self
                                    .slots
                                    .get_mut(&pb.spec.zram_a0_slot)
                                    .ok_or_else(|| format!("missing '{}'", pb.spec.zram_a0_slot))?;
                                if slice_a1_written[c] {
                                    write_f32_slice(zram_buf, &slice_zram_f32[c])?;
                                } else {
                                    let s = zram_buf.slice_mut()?;
                                    let lim = z_bytes.min(s.len());
                                    s[..lim].fill(0);
                                }
                                wc_sfence();
                            }

                            // Batched SDMA6 restore: (streams_mid, u_shared, z0 or pre-zeroed z0)
                            let src_z0_va = if slice_t0_written[c] {
                                sb.z0_va(c)
                            } else {
                                sb.zero_z0_va()
                            };
                            ms_sdma += sb.sdma_copies(
                                &mut self.rt,
                                &[
                                    (other_stream_va, sb.mid_va(c), st_bytes),
                                    (u_shared_va, sb.ushared_va(c), us_bytes),
                                    (z0_va, src_z0_va, z_bytes),
                                ],
                            )?;

                            vars.insert("toks".to_string(), n_tok_c as i64);
                            vars.insert("nc_sp".to_string(), s_past[c] as i64);
                            vars.insert("nc_kv_len".to_string(), s_kv_len[c] as i64);
                            vars.insert("nc_kl".to_string(), s_kv_len[c] as i64);

                            let tep = Instant::now();
                            if let Some(ref mut fused_g) = epi_next_prep {
                                fused_g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                            } else {
                                epi.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                            }
                            ms_epi += tep.elapsed().as_secs_f64() * 1000.0;

                            // Immediately capture tap from host-pinned taps_io_t{B} if this slice needs taps!
                            if let Some(ti) = *tap_idx {
                                if let Some(ref mut dst_taps) = slice_taps[c] {
                                    let tbuf = self
                                        .slots
                                        .get(&pb.spec.taps_slot)
                                        .ok_or_else(|| format!("missing '{}'", pb.spec.taps_slot))?;
                                    copy_tap_into_slice(
                                        tbuf,
                                        dst_taps,
                                        ti,
                                        n_taps,
                                        hidden_bytes,
                                        s_tap_t0[c],
                                        n_tok_c,
                                    )?;
                                }
                            }

                            // Chain next MoE layer's standalone prep while cur_stream is still hot in VRAM!
                            if let Some(ref mut npg) = next_standalone_prep {
                                let tp0 = Instant::now();
                                npg.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                                ms_prep += tp0.elapsed().as_secs_f64() * 1000.0;
                            }

                            if is_last_step && c + 1 == k_slices {
                                last_slice_on_gpu = true;
                            } else if has_next_prep {
                                ms_sdma += sb.sdma_copies(
                                    &mut self.rt,
                                    &[
                                        (sb.streams_va(c), cur_stream_va, st_bytes),
                                        (sb.zin_va(c), zin_a0_va, zin_bytes),
                                    ],
                                )?;
                            } else {
                                ms_sdma += sb.sdma_copies(
                                    &mut self.rt,
                                    &[(sb.streams_va(c), cur_stream_va, st_bytes)],
                                )?;
                            }

                            if has_next_prep {
                                let n_topk_c = n_tok_c * top_k;
                                slice_topk_eids[c] = self
                                    .slots
                                    .get(&pb.spec.topk_out_slot)
                                    .ok_or_else(|| format!("missing '{}'", pb.spec.topk_out_slot))?
                                    .read_i32_vec(n_topk_c)?;
                                slice_topk_w[c] = read_f32_vec(
                                    self.slots
                                        .get(&pb.spec.w_a0_slot)
                                        .ok_or_else(|| format!("missing '{}'", pb.spec.w_a0_slot))?,
                                    n_topk_c,
                                )?;
                            }
                        }
                        // Note: moe_epi writes back into cur_stream_va, so cur_is_a stays unchanged!
                        prep_done = has_next_prep;
                    }
                }
            }

            // 3. Advance seen_tokens
            self.seen_tokens += tokens.len();

            // 4. Optional 1-token last-position argmax (ONLY final slice K-1!)
            let last_argmax = if compute_last_argmax {
                let last_c = k_slices - 1;
                let n_tok_last = s_len[last_c];
                if !last_slice_on_gpu {
                    let cur_stream_va = if cur_is_a { streams_a_va } else { streams_b_va };
                    ms_sdma += sb.sdma_copies(
                        &mut self.rt,
                        &[(
                            cur_stream_va,
                            sb.streams_va(last_c),
                            n_tok_last * sb.streams_row_bytes,
                        )],
                    )?;
                }
                vars.insert("toks".to_string(), n_tok_last as i64);
                let th0 = Instant::now();
                pb.head_last_argmax.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                ms_head += th0.elapsed().as_secs_f64() * 1000.0;
                let v = self
                    .slots
                    .get(&pb.spec.argmax_last_slot)
                    .ok_or_else(|| format!("missing '{}'", pb.spec.argmax_last_slot))?
                    .read_i32_vec(1)?;
                Some(v[0])
            } else {
                None
            };

            // 5. Drafter context commit for all slices overlapping `[commit_drafter_from .. end]`!
            if let (Some(from_pos), Some(ref mut drafter)) = (commit_drafter_from, &mut self.drafter)
            {
                let row_bytes = drafter.manifest.target_layer_ids.len()
                    * drafter.manifest.hidden_size
                    * 2;
                let taps_prefix = drafter.manifest.slots.taps_in_prefix.clone();
                let mut avail: Vec<usize> = drafter.commit_ctx.keys().copied().collect();
                avail.sort_unstable_by(|a, b| b.cmp(a));

                for c in 0..k_slices {
                    let Some(ref taps_bytes) = slice_taps[c] else {
                        continue;
                    };
                    let past_len = s_past[c];
                    let n_tok = s_len[c];
                    let chunk_end = past_len + n_tok;
                    if chunk_end <= from_pos {
                        continue;
                    }
                    let start_pos = past_len.max(from_pos);
                    let mut local_off = start_pos - past_len;
                    let mut cur_pos = start_pos;
                    while local_off < n_tok {
                        let rem = n_tok - local_off;
                        let graph_t = avail
                            .iter()
                            .copied()
                            .find(|&sz| sz <= rem)
                            .or_else(|| avail.last().copied())
                            .ok_or_else(|| "no commit_ctx graphs loaded in drafter".to_string())?;
                        let take = rem.min(graph_t);
                        let src_off = local_off * row_bytes;
                        let copy_bytes = take * row_bytes;
                        if src_off + copy_bytes > taps_bytes.len() {
                            return Err(format!(
                                "superbatch taps copy out of bounds: {}+{} > {}",
                                src_off,
                                copy_bytes,
                                taps_bytes.len()
                            ));
                        }
                        let dst_name = format!("{}{}", taps_prefix, graph_t);
                        let dst_buf = self
                            .slots
                            .get_mut(&dst_name)
                            .or_else(|| drafter.slots.get_mut(&dst_name))
                            .ok_or_else(|| {
                                format!(
                                    "missing drafter taps slot '{}' in both engine and drafter",
                                    dst_name
                                )
                            })?;
                        dst_buf.write_bytes(0, &taps_bytes[src_off..src_off + copy_bytes])?;
                        wc_sfence();
                        if take == graph_t {
                            drafter.prefill_context(&mut self.rt, None, cur_pos, take)?;
                        } else {
                            let lin_path: Vec<usize> = (0..take).collect();
                            drafter.commit_context(&mut self.rt, graph_t, cur_pos, &lin_path)?;
                        }
                        local_off += take;
                        cur_pos += take;
                    }
                }
            }

            if pp_prof {
                let tot_ms = t_pp_all.elapsed().as_secs_f64() * 1000.0;
                let nvme_gb = (tot_t2_experts * self.moe_cache.cfg.host_slot_bytes) as f64 / 1e9;
                let gpu_ms = ms_embed + ms_nonmoe + ms_prep + ms_a0 + ms_a1_t2 + ms_epi + ms_head;
                eprintln!(
                    "    [pp-sb N={} K={} pos={}] tot={:.0}ms ({:.1}pp/s) | nvme={:.0}ms ({} exp / {} ch = {:.2}GB -> {:.2}GB/s) | sdma={:.0}ms | gpu={:.0}ms (nonmoe={:.0} prep={:.0} a0={:.0} a1_t2={:.0} epi={:.0})",
                    tokens.len(),
                    k_slices,
                    base_pos,
                    tot_ms,
                    (tokens.len() as f64) / (tot_ms / 1000.0),
                    ms_nvme,
                    tot_t2_experts,
                    tot_t2_chunks,
                    nvme_gb,
                    if ms_nvme > 0.0 {
                        nvme_gb / (ms_nvme / 1000.0)
                    } else {
                        0.0
                    },
                    ms_sdma,
                    gpu_ms,
                    ms_nonmoe,
                    ms_prep,
                    ms_a0,
                    ms_a1_t2,
                    ms_epi,
                );
            }

            Ok(last_argmax)
        })();

        // Release ~180 MiB pinned host scratch immediately after prefill so decode + external tools
        // have maximum RAM headroom with zero swap while keeping full superbatch_max=3072 prefill!
        drop(sb);
        self.prefill_bundle = Some(pb);
        res
    }

    /// Commit accepted speculative path (`commit_linear` / `commit_tree` + `compact_kv`).
    pub fn commit_verify(
        &mut self,
        tree_size: usize,
        base_pos: usize,
        accepted_path: &[i32],
        new_seen_tokens: usize,
    ) -> Result<(), String> {
        self.commit_verify_ex(tree_size, base_pos, accepted_path, new_seen_tokens, false)
    }

    pub fn commit_verify_async(
        &mut self,
        tree_size: usize,
        base_pos: usize,
        accepted_path: &[i32],
        new_seen_tokens: usize,
    ) -> Result<(), String> {
        self.commit_verify_ex(tree_size, base_pos, accepted_path, new_seen_tokens, true)
    }

    fn commit_verify_ex(
        &mut self,
        tree_size: usize,
        base_pos: usize,
        accepted_path: &[i32],
        new_seen_tokens: usize,
        async_exec: bool,
    ) -> Result<(), String> {
        let mut bundle = self
            .bundles
            .remove(&tree_size)
            .ok_or_else(|| format!("missing bundle for T={}", tree_size))?;
        let res = (|| -> Result<(), String> {
            let n_keep = accepted_path.len();
            let is_linear = accepted_path.iter().enumerate().all(|(i, &v)| v == i as i32);
            let mut vars = HashMap::new();
            vars.insert("nc_nk".to_string(), n_keep as i64);
            vars.insert("nc_csp".to_string(), base_pos as i64);

            if is_linear {
                if let Some(ref mut g) = bundle.commit_linear {
                    if async_exec {
                        g.execute_async(&mut self.rt, &vars)?;
                    } else {
                        g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                    }
                }
            } else {
                if let Some(ref ki_slot) = bundle.spec.keep_idx_slot {
                    let mut padded = [0i32; 16];
                    for (i, &v) in accepted_path.iter().take(16).enumerate() {
                        padded[i] = v;
                    }
                    self.slots
                        .get_mut(ki_slot)
                        .ok_or_else(|| format!("missing '{}'", ki_slot))?
                        .write_i32_slice(&padded)?;
                    wc_sfence();
                }
                if let Some(ref mut g) = bundle.commit_tree {
                    if async_exec {
                        g.execute_async(&mut self.rt, &vars)?;
                    } else {
                        g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                    }
                }
                if n_keep > 0 {
                    if let Some(ref mut g) = bundle.compact_kv {
                        if async_exec {
                            g.execute_async(&mut self.rt, &vars)?;
                        } else {
                            g.execute(&mut self.rt, &vars, GPU_TIMEOUT)?;
                        }
                    }
                }
            }
            self.seen_tokens = new_seen_tokens;
            Ok(())
        })();
        self.bundles.insert(tree_size, bundle);
        res
    }

    /// Full zero-Python speculative tree decoding (`DFlash2` Q4_1_v3/Q5K_v3 + `SAM` + Dynamic `DDTree`).
    pub fn generate_spec(
        &mut self,
        prompt_ids: &[i32],
        max_tokens: usize,
        dyn_tree_sizes: &[usize],
        use_sam: bool,
        greedy_tree_temp: f32,
        alpha: f64,
        eos_token_id: i32,
    ) -> Result<(Vec<i32>, SpecRunStats), String> {
        self.generate_spec_ex(
            prompt_ids,
            max_tokens,
            dyn_tree_sizes,
            use_sam,
            greedy_tree_temp,
            alpha,
            eos_token_id,
            false,
        )
    }

    /// Speculative decoding with optional hardware-SDMA multi-turn prefix reuse (`reuse_prefix`).
    pub fn generate_spec_ex(
        &mut self,
        prompt_ids: &[i32],
        max_tokens: usize,
        dyn_tree_sizes: &[usize],
        use_sam: bool,
        greedy_tree_temp: f32,
        alpha: f64,
        eos_token_id: i32,
        reuse_prefix: bool,
    ) -> Result<(Vec<i32>, SpecRunStats), String> {
        self.generate_spec_stream(
            prompt_ids,
            max_tokens,
            dyn_tree_sizes,
            use_sam,
            greedy_tree_temp,
            alpha,
            eos_token_id,
            reuse_prefix,
            &mut |_| {},
        )
    }

    /// Streaming speculative decoding with live GPU prefix reuse + SDMA6 checkpoint fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_spec_stream(
        &mut self,
        prompt_ids: &[i32],
        max_tokens: usize,
        dyn_tree_sizes: &[usize],
        use_sam: bool,
        greedy_tree_temp: f32,
        alpha: f64,
        eos_token_id: i32,
        reuse_prefix: bool,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<(Vec<i32>, SpecRunStats), String> {
        if self.drafter.is_none() {
            return Err("generate_spec requires --drafter-dir".to_string());
        }
        let t_pre0 = Instant::now();
        let live_match = reuse_prefix
            && !self.last_live_tokens.is_empty()
            && self.seen_tokens == self.last_live_tokens.len()
            && prompt_ids.len() > self.last_live_tokens.len()
            && prompt_ids[..self.last_live_tokens.len()] == self.last_live_tokens[..];
        let (mut pos, mut first_tok, cached_toks) = if live_match {
            let plen = self.last_live_tokens.len();
            (plen, eos_token_id, plen)
        } else if reuse_prefix {
            if let Some((plen, ftok)) = self.try_restore_prefix_checkpoint(prompt_ids)? {
                (plen, ftok, plen)
            } else {
                self.reset_cache()?;
                (0usize, eos_token_id, 0usize)
            }
        } else {
            self.reset_cache()?;
            (0usize, eos_token_id, 0usize)
        };
        self.last_live_tokens.clear();
        self.moe_cache.stats = Default::default();

        // 1. Prefill new prompt tokens: use Layer-Outer Super-Batch (`forward_prefill_superbatch`)
        //    when `new_pp_toks > batch_size` (reads each missing T2 expert ONCE across all slices!),
        //    single-slice `forward_prefill_batched_ex` when `32 <= new_pp_toks <= batch_size`,
        //    and seamlessly fall back to T=16/T=1 otherwise.
        let new_pp_toks = prompt_ids.len().saturating_sub(pos);
        if self.use_batched_prefill && self.prefill_bundle.is_some() && new_pp_toks >= 10 {
            self.moe_cache.flush_spec_prefetch();
            let batch_size = self.prefill_bundle.as_ref().unwrap().spec.batch_size;
            let kv_window = self
                .drafter
                .as_ref()
                .map(|d| d.manifest.kv_window)
                .unwrap_or(2048);
            let commit_drafter_from = prompt_ids.len().saturating_sub(kv_window);
            if self.superbatch_max_tokens > batch_size && new_pp_toks > batch_size {
                if let Some(tok) = self.forward_prefill_superbatch(
                    &prompt_ids[pos..],
                    true,
                    Some(commit_drafter_from),
                )? {
                    first_tok = tok;
                }
            } else {
                while pos < prompt_ids.len() {
                    let rem = prompt_ids.len() - pos;
                    let chunk_n = rem.min(batch_size);
                    let is_last = pos + chunk_n >= prompt_ids.len();
                    let chunk = &prompt_ids[pos..pos + chunk_n];
                    if let Some(tok) =
                        self.forward_prefill_batched_ex(chunk, is_last, Some(commit_drafter_from))?
                    {
                        if is_last {
                            first_tok = tok;
                        }
                    }
                    pos += chunk_n;
                }
            }
        } else {
            let mut avail_ts: Vec<usize> = self
                .bundles
                .keys()
                .copied()
                .filter(|t| {
                    self.drafter
                        .as_ref()
                        .map(|d| d.commit_ctx.contains_key(t))
                        .unwrap_or(true)
                })
                .collect();
            avail_ts.sort_unstable_by(|a, b| b.cmp(a));
            let old_prom = self.moe_cache.cfg.auto_promote_tier1;
            let old_min_hits = self.moe_cache.cfg.promote_min_hits;
            let old_defer = self.moe_cache.defer_heat;
            if new_pp_toks > 8 {
                // Isolated 3-hit prefill admission: 2x faster T=16 WMMA prefill WITHOUT decay_heat
                // wipes or heat_step poisoning of the LRU decode / Tier-0 working set!
                self.moe_cache.begin_bulk_prefill();
            } else {
                self.moe_cache.defer_heat = false;
            }
            while pos < prompt_ids.len() {
                let rem = prompt_ids.len() - pos;
                let chunk_t = avail_ts.iter().copied().find(|&t| t <= rem).unwrap_or(1);
                let is_last = pos + chunk_t >= prompt_ids.len();
                let chunk = &prompt_ids[pos..pos + chunk_t];
                let par: Option<Vec<i32>> = if chunk_t > 1 {
                    Some((0..chunk_t as i32).map(|k| k - 1).collect())
                } else {
                    None
                };
                let out = self.forward_step_ex(
                    chunk,
                    par.as_deref(),
                    None,
                    true,
                    true,
                    chunk_t == 1,
                    is_last,
                    true,
                    None,
                )?;
                if chunk_t > 1 {
                    let lin_path: Vec<i32> = (0..chunk_t as i32).collect();
                    self.commit_verify(chunk_t, pos, &lin_path, pos + chunk_t)?;
                }
                if let Some(ref mut d) = self.drafter {
                    d.prefill_context(&mut self.rt, None, pos, chunk_t)?;
                }
                if is_last {
                    if let Some(&last) = out.argmax_tokens.last() {
                        first_tok = last;
                    }
                }
                pos += chunk_t;
            }
            self.moe_cache.end_bulk_prefill();
            self.moe_cache.cfg.auto_promote_tier1 = old_prom;
            self.moe_cache.cfg.promote_min_hits = old_min_hits;
            self.moe_cache.defer_heat = old_defer;
        }
        if reuse_prefix && new_pp_toks > 0 {
            self.save_prefix_checkpoint(prompt_ids, first_tok)?;
        }
        let prefill_s = t_pre0.elapsed().as_secs_f64();

        let mut generated = vec![first_tok];
        on_token(first_tok);
        let mut seq = prompt_ids.to_vec();
        seq.push(first_tok);
        let mut stats = SpecRunStats {
            prefill_s,
            cached_toks,
            new_pp_toks,
            ..Default::default()
        };
        if first_tok == eos_token_id || max_tokens <= 1 {
            return Ok((generated, stats));
        }

        let mut sam = if use_sam {
            // k7_min_mlen=5 fires fast T=8 SAM bursts on repeated code/JSON continuations!
            let mut s = SuffixAutomatonDraft::with_config(5, 256);
            s.sync_up_to(&seq);
            Some(s)
        } else {
            None
        };

        let mut cand_sizes: Vec<usize> = dyn_tree_sizes
            .iter()
            .copied()
            .filter(|&t| {
                t >= 2
                    && (self.bundles.contains_key(&t)
                        || (self.use_pipeline
                            && t >= 3
                            && self.bundles.contains_key(&1)
                            && self.bundles.contains_key(&(t - 1))))
            })
            .collect();
        cand_sizes.sort_unstable();
        cand_sizes.dedup();
        if cand_sizes.is_empty() {
            return Err("No valid tree sizes (>=2) loaded in bundle for generate_spec".to_string());
        }
        // Allow SAM to also verify loaded larger bundles up to T=16 (and T=5/7 when pipelined!)
        let mut sam_k_choices: Vec<usize> = (2..=16usize)
            .filter(|&t| {
                let target_ok = self.bundles.contains_key(&t)
                    || (self.use_pipeline
                        && t >= 3
                        && self.bundles.contains_key(&1)
                        && self.bundles.contains_key(&(t - 1)));
                let drafter_ok = self.drafter.as_ref().map_or(true, |d| {
                    if self.use_pipeline && t >= 3 && self.bundles.contains_key(&(t - 1)) {
                        let tb = t - 1;
                        (d.commit_ctx.contains_key(&1))
                            && (d.commit_tree.contains_key(&tb) || d.commit_ctx.contains_key(&tb))
                    } else {
                        d.commit_tree.contains_key(&t) || d.commit_ctx.contains_key(&t)
                    }
                });
                target_ok && drafter_ok
            })
            .map(|t| t - 1)
            .collect();
        sam_k_choices.sort_unstable();
        sam_k_choices.dedup();
        let mut cost_ema: HashMap<usize, f64> = HashMap::new();
        for &tc in &cand_sizes {
            cost_ema.insert(
                tc,
                self.cost_draft_ema
                    + self.cost_fixed_ema
                    + self.cost_scale_ema * (tc as f64).powf(self.cost_exp),
            );
        }

        let mut cur_tok = first_tok;
        let mut step_idx = 0usize;
        let prof_d = std::env::var("NEMO_PROF_DRAFT").map(|v| v == "1").unwrap_or(false);
        let sam_branch = std::env::var("NEMO_SAM_BRANCH").map(|v| v != "0").unwrap_or(true);
        let sam_hybrid_max_mlen: usize = std::env::var("NEMO_SAM_HYBRID_MAX_MLEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let sam_stats_en = std::env::var("NEMO_SAM_STATS").map(|v| v == "1").unwrap_or(false);
        let mut sam_acc_toks = 0usize;
        let mut sam_branch_steps = 0usize;
        let mut sam_branch_acc = 0usize;
        let mut df_steps = 0usize;
        let mut df_acc_toks = 0usize;
        let mut graft_steps = 0usize;
        let t_dec0 = Instant::now();
        self.moe_cache.stats = Default::default();

        while generated.len() < max_tokens {
            let rem = max_tokens - generated.len();
            if self.seen_tokens + 16 >= self.manifest.max_context {
                break;
            }
            let base_pos = self.seen_tokens;
            let t_step0 = Instant::now();
            let gen_before = generated.len();

            // 2a. Draft via SAM (0 ms, linear or 2-branch) or GPU DFlash2 DDTree!
            let t_d0 = Instant::now();
            let mut used_sam = false;
            let mut used_sam_branch = false;
            let mut sam_mlen = 0usize;
            let mut deferred_sam_graft: Option<(Vec<i32>, usize)> = None;
            let mut tree = if let Some(ref mut s) = sam {
                s.t16_min_mlen = self.sam_t16_mlen;
                s.sync_up_to(&seq);
                let max_k = Some(rem.saturating_sub(1).max(1));
                if sam_branch {
                    if let Some(mut res) = s.lookup_branching_continuations(&sam_k_choices, self.sam_min_mlen, max_k) {
                        let defer_to_hybrid = sam_hybrid_max_mlen >= self.sam_min_mlen
                            && res.mlen <= sam_hybrid_max_mlen
                            && res.agree_len == 0;
                        if defer_to_hybrid {
                            deferred_sam_graft = Some((res.primary, res.mlen));
                            if let Some(ref mut st) = self.shared_mem.embed_stage {
                                st.stage_rows(&[cur_tok])?;
                            }
                            let d = self.drafter.as_mut().unwrap();
                            d.draft_tree_greedy(&mut self.rt, cur_tok, base_pos, greedy_tree_temp)?
                        } else {
                            if res.mlen == 3 && res.primary.len() > 3 {
                                if let Some(&k3) = sam_k_choices.iter().rev().find(|&&k| k <= 3) {
                                    res.primary.truncate(k3);
                                    res.target_t = k3 + 1;
                                    res.secondary = None;
                                }
                            }
                            if sam_k_choices.contains(&res.primary.len()) {
                                used_sam = true;
                                sam_mlen = res.mlen;
                                stats.sam_steps += 1;
                                if let Some(ref sec) = res.secondary {
                                    let bt = make_branching_sam_ddtree(cur_tok, &res.primary, sec, res.target_t);
                                    if bt.t_tree == res.target_t && sam_k_choices.contains(&(bt.t_tree - 1)) {
                                        used_sam_branch = true;
                                        bt
                                    } else {
                                        make_linear_ddtree(cur_tok, &res.primary)
                                    }
                                } else {
                                    make_linear_ddtree(cur_tok, &res.primary)
                                }
                            } else {
                                if let Some(ref mut st) = self.shared_mem.embed_stage {
                                    st.stage_rows(&[cur_tok])?;
                                }
                                let d = self.drafter.as_mut().unwrap();
                                d.draft_tree_greedy(&mut self.rt, cur_tok, base_pos, greedy_tree_temp)?
                            }
                        }
                    } else {
                        if let Some(ref mut st) = self.shared_mem.embed_stage {
                            st.stage_rows(&[cur_tok])?;
                        }
                        let d = self.drafter.as_mut().unwrap();
                        d.draft_tree_greedy(&mut self.rt, cur_tok, base_pos, greedy_tree_temp)?
                    }
                } else if let Some((mut toks, mlen)) = s.lookup_continuation(&sam_k_choices, self.sam_min_mlen, max_k) {
                    if mlen == 3 && toks.len() > 3 {
                        // Conservative k=2..3 on shorter 3-gram matches so a miss stays fast!
                        if let Some(&k3) = sam_k_choices.iter().rev().find(|&&k| k <= 3) {
                            toks.truncate(k3);
                        }
                    }
                    if sam_k_choices.contains(&toks.len()) {
                        used_sam = true;
                        sam_mlen = mlen;
                        stats.sam_steps += 1;
                        make_linear_ddtree(cur_tok, &toks)
                    } else {
                        if let Some(ref mut st) = self.shared_mem.embed_stage {
                            st.stage_rows(&[cur_tok])?;
                        }
                        let d = self.drafter.as_mut().unwrap();
                        d.draft_tree_greedy(&mut self.rt, cur_tok, base_pos, greedy_tree_temp)?
                    }
                } else {
                    if let Some(ref mut st) = self.shared_mem.embed_stage {
                        st.stage_rows(&[cur_tok])?;
                    }
                    let d = self.drafter.as_mut().unwrap();
                    d.draft_tree_greedy(&mut self.rt, cur_tok, base_pos, greedy_tree_temp)?
                }
            } else {
                if let Some(ref mut st) = self.shared_mem.embed_stage {
                    st.stage_rows(&[cur_tok])?;
                }
                let d = self.drafter.as_mut().unwrap();
                d.draft_tree_greedy(&mut self.rt, cur_tok, base_pos, greedy_tree_temp)?
            };

            if !used_sam {
                let target_t = if cand_sizes.len() > 1 {
                    choose_dynamic_tree_size(&tree, &cand_sizes, &cost_ema, alpha)
                } else {
                    cand_sizes[0]
                };
                if target_t < tree.t_tree {
                    tree = prune_ddtree(&tree, target_t);
                }
                if let Some((ref graft_toks, g_mlen)) = deferred_sam_graft {
                    let max_g = if g_mlen >= 5 { 3 } else { 2 }.min(tree.t_tree.saturating_sub(2));
                    let max_vic = if g_mlen >= 5 { 0.65 } else { 0.55 };
                    let (gt, ng) = graft_sam_into_ddtree(&tree, graft_toks, max_g, max_vic);
                    if ng > 0 {
                        graft_steps += 1;
                    }
                    tree = gt;
                } else if self.sam_graft_mlen > 0 {
                    if let Some(ref s) = sam {
                        if let Some((graft_toks, g_mlen)) = s.lookup_continuation(
                            &[1, 2],
                            self.sam_graft_mlen,
                            Some(rem.saturating_sub(1).max(1)),
                        ) {
                            let max_g = if g_mlen >= 4 { 2 } else { 1 };
                            let max_vic = if g_mlen >= 4 { 0.45 } else { 0.30 };
                            let (gt, ng) = graft_sam_into_ddtree(&tree, &graft_toks, max_g, max_vic);
                            if ng > 0 {
                                graft_steps += 1;
                            }
                            tree = gt;
                        }
                    }
                }
            }
            let draft_ms = t_d0.elapsed().as_secs_f64() * 1000.0;
            if !used_sam {
                stats.draft_ms += draft_ms;
            }

            let t_tr = tree.t_tree;
            *stats.tree_size_counts.entry(t_tr).or_insert(0) += 1;

            // 2b. Verify DDTree (either 2-micro-batch pipelined `1 + (T-1)` or single-pass `T`)!
            let use_pipe_step = self.use_pipeline
                && t_tr >= 3
                && self.bundles.contains_key(&1)
                && self.bundles.contains_key(&(t_tr - 1));
            let t_v0 = Instant::now();
            let mut prune_ctx = if !use_pipe_step && self.prune_cold_mult > 0.0 && t_tr > 1 {
                if !used_sam {
                    Some(MidPassPruneCtx::new(
                        &tree,
                        alpha,
                        self.prune_cold_mult,
                        self.step_tps_ema,
                        self.miss_per_node_layer_ema,
                        self.nvme_ms_per_miss_ema,
                    ))
                } else if self.prune_sam && t_tr > 2 {
                    Some(MidPassPruneCtx::new_sam(
                        &tree,
                        sam_mlen,
                        self.prune_cold_mult,
                        self.step_tps_ema,
                        self.miss_per_node_layer_ema,
                        self.nvme_ms_per_miss_ema,
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            let t2_before = self.moe_cache.stats.tier2_misses;
            let out = if use_pipe_step {
                self.forward_step_pipelined_1_plus_b(&tree)?
            } else {
                self.forward_step_ex(
                    &tree.node_tok,
                    Some(&tree.parent_idx),
                    Some(&tree.ancestor_mask),
                    true,
                    true,
                    false,
                    true,
                    true,
                    prune_ctx.as_mut(),
                )?
            };
            let verify_ms = t_v0.elapsed().as_secs_f64() * 1000.0;
            let step_t2_misses = self.moe_cache.stats.tier2_misses.saturating_sub(t2_before);
            stats.verify_ms += verify_ms;
            stats.verify_steps += 1;

            // 2c. Exact greedy tree walk + commit target GDP/KV + commit drafter KV zero-copy!
            let (acc_path, emitted) = if use_pipe_step && out.argmax_tokens.len() == 1 {
                (vec![0usize], vec![out.argmax_tokens[0]])
            } else {
                let alive_slice = prune_ctx.as_ref().map(|p| p.alive.as_slice());
                verify_tree_greedy_masked(&tree, &out.argmax_tokens, alive_slice)
            };
            if !use_pipe_step && self.moe_cache.defer_heat && !self.last_step_topk.is_empty() {
                let top_k = self.manifest.top_k;
                let mut acc_eids: Vec<(usize, Vec<i32>)> = Vec::with_capacity(self.last_step_topk.len());
                for (ml, flat) in &self.last_step_topk {
                    let mut v = Vec::with_capacity(acc_path.len() * top_k);
                    for &node_idx in &acc_path {
                        let s = node_idx * top_k;
                        if s + top_k <= flat.len() {
                            v.extend_from_slice(&flat[s..s + top_k]);
                        }
                    }
                    acc_eids.push((*ml, v));
                }
                let refs: Vec<(usize, &[i32])> = acc_eids.iter().map(|(ml, v)| (*ml, v.as_slice())).collect();
                self.moe_cache.touch_accepted_experts(&refs);
            }
            let n_commit = acc_path.len();
            if used_sam {
                sam_acc_toks += n_commit;
                if used_sam_branch {
                    sam_branch_steps += 1;
                    sam_branch_acc += n_commit;
                }
            } else {
                df_steps += 1;
                df_acc_toks += n_commit;
            }

            let t_c0 = Instant::now();
            let will_stop = generated.len() + emitted.len() >= max_tokens
                || emitted.contains(&eos_token_id);
            if use_pipe_step {
                let t_b = t_tr - 1;
                let acc_path_b: Vec<usize> = acc_path[1..].iter().map(|&x| x - 1).collect();
                let path_b_i32: Vec<i32> = acc_path_b.iter().map(|&x| x as i32).collect();
                if will_stop {
                    self.commit_verify(t_b, base_pos + 1, &path_b_i32, base_pos + n_commit)?;
                    if let Some(ref mut d) = self.drafter {
                        d.commit_context(&mut self.rt, 1, base_pos, &[0])?;
                        if !acc_path_b.is_empty() {
                            d.commit_context(&mut self.rt, t_b, base_pos + 1, &acc_path_b)?;
                        }
                    }
                } else {
                    self.commit_verify_async(t_b, base_pos + 1, &path_b_i32, base_pos + n_commit)?;
                    if let Some(ref mut d) = self.drafter {
                        d.commit_context_async(&mut self.rt, 1, base_pos, &[0])?;
                        if !acc_path_b.is_empty() {
                            d.commit_context_async(&mut self.rt, t_b, base_pos + 1, &acc_path_b)?;
                        }
                    }
                }
            } else {
                let path_i32: Vec<i32> = acc_path.iter().map(|&x| x as i32).collect();
                if will_stop {
                    self.commit_verify(t_tr, base_pos, &path_i32, base_pos + n_commit)?;
                    if let Some(ref mut d) = self.drafter {
                        d.commit_context(&mut self.rt, t_tr, base_pos, &acc_path)?;
                    }
                } else {
                    if prof_d {
                        let t_cv = Instant::now();
                        self.commit_verify(t_tr, base_pos, &path_i32, base_pos + n_commit)?;
                        let cv_ms = t_cv.elapsed().as_secs_f64() * 1000.0;
                        let t_dc = Instant::now();
                        if let Some(ref mut d) = self.drafter {
                            d.commit_context(&mut self.rt, t_tr, base_pos, &acc_path)?;
                        }
                        let dc_ms = t_dc.elapsed().as_secs_f64() * 1000.0;
                        if stats.verify_steps <= 12 {
                            let (surv, saved) = prune_ctx
                                .as_ref()
                                .map(|p| (p.alive.iter().filter(|&&a| a).count(), p.saved_misses))
                                .unwrap_or((t_tr, 0));
                            eprintln!(
                                "    [prof_draft step={:2}] T={} surv={}/{} saved_nvme={} acc={} | draft_tree={:.2}ms verify={:.1}ms(nvme={:.1}ms) cv={:.2}ms dc={:.2}ms",
                                stats.verify_steps, t_tr, surv, t_tr, saved, n_commit, draft_ms, verify_ms, out.timing.nvme_wait_ms, cv_ms, dc_ms
                            );
                        }
                    } else {
                        // Chain commit_verify -> drafter.commit_context -> next step's draft_tree / embed
                        // back-to-back on AMD:0's FIFO PM4 ring with ZERO intermediate CPU-GPU syncs!
                        self.commit_verify_async(t_tr, base_pos, &path_i32, base_pos + n_commit)?;
                        if let Some(ref mut d) = self.drafter {
                            d.commit_context_async(&mut self.rt, t_tr, base_pos, &acc_path)?;
                        }
                    }
                }
            }
            let commit_ms = t_c0.elapsed().as_secs_f64() * 1000.0;
            stats.commit_ms += commit_ms;

            if !used_sam {
                let step_ms_est = (draft_ms + verify_ms + commit_ms).max(10.0);
                let step_tps = (n_commit as f64) / (step_ms_est / 1000.0);
                self.step_tps_ema = (0.85 * self.step_tps_ema + 0.15 * step_tps.clamp(5.0, 90.0)).clamp(8.0, 90.0);
                let alive_avg = prune_ctx
                    .as_ref()
                    .map(|p| {
                        let s = p.alive.iter().filter(|&&a| a).count();
                        0.5 * (t_tr as f64 + s as f64)
                    })
                    .unwrap_or(t_tr as f64)
                    .max(1.0);
                let obs_mpnl = (step_t2_misses as f64) / (alive_avg * self.manifest.n_moe_layers as f64);
                self.miss_per_node_layer_ema =
                    (0.85 * self.miss_per_node_layer_ema + 0.15 * obs_mpnl.clamp(0.05, 2.5)).clamp(0.05, 2.5);
                if step_t2_misses >= 4 && out.timing.nvme_wait_ms >= 2.0 {
                    let obs_ms_per_miss = out.timing.nvme_wait_ms / (step_t2_misses as f64);
                    self.nvme_ms_per_miss_ema =
                        (0.85 * self.nvme_ms_per_miss_ema + 0.15 * obs_ms_per_miss.clamp(0.45, 1.80))
                            .clamp(0.45, 1.80);
                }

                let tf = (t_tr as f64).powf(self.cost_exp);
                // embed + nonmoe + head + epi_next_prep are bandwidth-bound on fixed dense/router weights!
                let fixed_ms = (out.timing.embed_ms
                    + out.timing.nonmoe_ms
                    + out.timing.head_ms
                    + out.timing.moe_epi_ms)
                    .clamp(12.0, 38.0);
                let scaled_ms = (out.timing.total_ms - fixed_ms).max(5.0);
                self.cost_draft_ema = 0.85 * self.cost_draft_ema + 0.15 * draft_ms.clamp(2.0, 30.0);
                self.cost_fixed_ema = 0.85 * self.cost_fixed_ema + 0.15 * fixed_ms;
                self.cost_scale_ema =
                    0.80 * self.cost_scale_ema + 0.20 * (scaled_ms / tf).clamp(2.0, 120.0);
                for &tc in &cand_sizes {
                    cost_ema.insert(
                        tc,
                        self.cost_draft_ema
                            + self.cost_fixed_ema
                            + self.cost_scale_ema * (tc as f64).powf(self.cost_exp),
                    );
                }
            }

            let mut stopped = false;
            for &tok in &emitted {
                if generated.len() >= max_tokens {
                    break;
                }
                generated.push(tok);
                on_token(tok);
                seq.push(tok);
                cur_tok = tok;
                if tok == eos_token_id {
                    stopped = true;
                    break;
                }
            }

            if step_idx == 2 {
                self.moe_cache.stats = Default::default();
            }
            if step_idx >= 3 {
                stats.steady_tokens += generated.len() - gen_before;
                stats.steady_s += t_step0.elapsed().as_secs_f64();
                stats.steady_steps += 1;
                stats.steady_timing.embed_ms += out.timing.embed_ms;
                stats.steady_timing.nonmoe_ms += out.timing.nonmoe_ms;
                stats.steady_timing.moe_prep_ms += out.timing.moe_prep_ms;
                stats.steady_timing.moe_plan_ms += out.timing.moe_plan_ms;
                stats.steady_timing.moe_mix_a0_ms += out.timing.moe_mix_a0_ms;
                stats.steady_timing.nvme_wait_ms += out.timing.nvme_wait_ms;
                stats.steady_timing.moe_t2_a1_ms += out.timing.moe_t2_a1_ms;
                stats.steady_timing.moe_epi_ms += out.timing.moe_epi_ms;
                stats.steady_timing.head_ms += out.timing.head_ms;
                stats.steady_timing.total_ms += out.timing.total_ms;
            }
            step_idx += 1;
            if stopped {
                break;
            }
            if self.mid_turn_promote_t0 > 0
                && ((cached_toks == 0 && step_idx == 30) || step_idx % 120 == 0)
            {
                let n_sw = if cached_toks == 0 && step_idx == 30 {
                    (self.mid_turn_promote_t0 * 2).min(128)
                } else {
                    self.mid_turn_promote_t0
                };
                let _ = self.moe_cache.promote_hot_to_tier0(n_sw, 1.2);
            }
        }

        // Record exact live GPU KV/GDP prefix for zero-copy next-turn continuation!
        let live_n = self.seen_tokens;
        if live_n >= prompt_ids.len() && live_n <= seq.len() {
            self.last_live_tokens.clear();
            self.last_live_tokens.extend_from_slice(&seq[..live_n]);
        }

        stats.decode_s = t_dec0.elapsed().as_secs_f64();
        stats.generated_tokens = generated.len();
        if sam_stats_en {
            let s_avg = if stats.sam_steps > 0 { sam_acc_toks as f64 / stats.sam_steps as f64 } else { 0.0 };
            let b_avg = if sam_branch_steps > 0 { sam_branch_acc as f64 / sam_branch_steps as f64 } else { 0.0 };
            let d_avg = if df_steps > 0 { df_acc_toks as f64 / df_steps as f64 } else { 0.0 };
            eprintln!(
                "    [sam_stats] df={}(acc={:.2}) sam={}(acc={:.2}) branch={}(acc={:.2}) graft={}",
                df_steps, d_avg, stats.sam_steps, s_avg, sam_branch_steps, b_avg, graft_steps
            );
        }
        Ok((generated, stats))
    }
}

#[derive(Debug, Default, Clone)]
pub struct SpecRunStats {
    pub prefill_s: f64,
    pub cached_toks: usize,
    pub new_pp_toks: usize,
    pub decode_s: f64,
    pub generated_tokens: usize,
    pub verify_steps: usize,
    pub sam_steps: usize,
    pub steady_tokens: usize,
    pub steady_s: f64,
    pub steady_steps: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
    pub steady_timing: ForwardPhaseTiming,
    pub tree_size_counts: HashMap<usize, usize>,
}

fn copy_slot_bytes(
    slots: &mut HashMap<String, KfdBuffer>,
    src_name: &str,
    dst_name: &str,
) -> Result<(), String> {
    if src_name == dst_name {
        return Ok(());
    }
    let src_len = slots
        .get(src_name)
        .ok_or_else(|| format!("missing slot '{}'", src_name))?
        .size;
    copy_slot_bytes_n(slots, src_name, dst_name, src_len)
}

fn copy_slot_bytes_n(
    slots: &mut HashMap<String, KfdBuffer>,
    src_name: &str,
    dst_name: &str,
    nbytes: usize,
) -> Result<(), String> {
    if src_name == dst_name || nbytes == 0 {
        return Ok(());
    }
    let src_ptr = slots
        .get(src_name)
        .ok_or_else(|| format!("missing slot '{}'", src_name))?
        .cpu_ptr
        .ok_or_else(|| format!("slot '{}' not CPU-mapped", src_name))?;
    let src_len = slots[src_name].size;
    let dst = slots
        .get_mut(dst_name)
        .ok_or_else(|| format!("missing slot '{}'", dst_name))?;
    let dst_ptr = dst
        .cpu_ptr
        .ok_or_else(|| format!("slot '{}' not CPU-mapped", dst_name))?;
    let n = nbytes.min(src_len).min(dst.size);
    unsafe {
        std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, n);
    }
    Ok(())
}

fn read_f32_vec(buf: &KfdBuffer, count: usize) -> Result<Vec<f32>, String> {
    let s = buf.slice()?;
    if count * 4 > s.len() {
        return Err(format!("read_f32_vec out of bounds: {}*4 > {}", count, s.len()));
    }
    let mut out = Vec::with_capacity(count);
    for ch in s[..count * 4].chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn write_f32_slice(buf: &mut KfdBuffer, vals: &[f32]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    buf.write_bytes(0, bytes)
}

fn write_prefill_tokens(
    slots: &mut HashMap<String, KfdBuffer>,
    tok_slot: &str,
    tokens: &[i32],
    batch_size: usize,
    embed_stage: Option<&mut EmbedTrellisStager>,
) -> Result<(), String> {
    let buf = slots
        .get_mut(tok_slot)
        .ok_or_else(|| format!("missing slot '{}'", tok_slot))?;
    if let Some(st) = embed_stage {
        st.stage_rows(tokens)?;
        let mut idx = vec![0i32; batch_size];
        for i in 0..tokens.len().min(batch_size) {
            idx[i] = i as i32;
        }
        buf.write_i32_slice(&idx)?;
    } else if tokens.len() == batch_size {
        buf.write_i32_slice(tokens)?;
    } else {
        let mut padded = vec![0i32; batch_size];
        padded[..tokens.len()].copy_from_slice(tokens);
        buf.write_i32_slice(&padded)?;
    }
    wc_sfence();
    Ok(())
}

fn copy_tap_into_slice(
    taps_slot_buf: &KfdBuffer,
    dst_taps: &mut [u8],
    tap_idx: usize,
    n_taps: usize,
    hidden_bytes: usize,
    t_start: usize,
    n_tok: usize,
) -> Result<(), String> {
    let src = taps_slot_buf.slice()?;
    let row_stride = n_taps * hidden_bytes;
    let tap_off = tap_idx * hidden_bytes;
    for t in t_start..n_tok {
        let off = t * row_stride + tap_off;
        if off + hidden_bytes > src.len() || off + hidden_bytes > dst_taps.len() {
            return Err(format!(
                "copy_tap_into_slice out of bounds: off={}+{} > src={}/dst={}",
                off,
                hidden_bytes,
                src.len(),
                dst_taps.len()
            ));
        }
        dst_taps[off..off + hidden_bytes].copy_from_slice(&src[off..off + hidden_bytes]);
    }
    Ok(())
}

fn write_grouped_dispatch(
    slots: &mut HashMap<String, KfdBuffer>,
    gslots: &GroupedSlotsSpec,
    disp: &GroupedDispatch,
) -> Result<(), String> {
    slots
        .get_mut(&gslots.sorted_tok)
        .ok_or_else(|| format!("missing '{}'", gslots.sorted_tok))?
        .write_i32_slice(&disp.sorted_tok)?;
    write_f32_slice(
        slots
            .get_mut(&gslots.sorted_w)
            .ok_or_else(|| format!("missing '{}'", gslots.sorted_w))?,
        &disp.sorted_w,
    )?;
    slots
        .get_mut(&gslots.tile_slot)
        .ok_or_else(|| format!("missing '{}'", gslots.tile_slot))?
        .write_i32_slice(&disp.tile_slot)?;
    slots
        .get_mut(&gslots.tile_start)
        .ok_or_else(|| format!("missing '{}'", gslots.tile_start))?
        .write_i32_slice(&disp.tile_start)?;
    slots
        .get_mut(&gslots.tile_count)
        .ok_or_else(|| format!("missing '{}'", gslots.tile_count))?
        .write_i32_slice(&disp.tile_count)?;
    slots
        .get_mut(&gslots.tok_pair_idx)
        .ok_or_else(|| format!("missing '{}'", gslots.tok_pair_idx))?
        .write_i32_slice(&disp.tok_pair_idx)?;
    wc_sfence();
    Ok(())
}
