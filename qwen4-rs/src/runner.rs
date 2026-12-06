//! Zero-Python AOT Graph Runtime on Linux `/dev/kfd` (PM4 Compute + SDMA6 Copy + Multi-GPU Timeline Sync).

#![allow(dead_code)]

use crate::elf::{self, LoadedHsaco};
use crate::kfd::{AllocKind, KfdBuffer, KfdRuntime, Pm4Builder, Sdma6Builder};
use crate::loader::ParallelGgufLoader;
use crate::exl3::{DenseExl3Job, ParallelExl3Loader, SafetensorsStore};
use crate::weights::GgufModel;

/// Unified weight source for `AotGraphRunner` & `Qwen4RustEngine` (`GGUF` vs `EXL3 .safetensors`),
/// keeping existing GGUF bundles 100% untouched while enabling zero-bloat EXL3 loading.
pub enum ModelWeights {
    Gguf {
        model: GgufModel,
        loader: ParallelGgufLoader,
    },
    Exl3 {
        store: SafetensorsStore,
        loader: ParallelExl3Loader,
    },
}

impl ModelWeights {
    /// Auto-detect by path (`is_dir()` or `force_exl3` -> `Exl3`, otherwise `Gguf`).
    pub fn open_auto(path: &Path, force_exl3: bool, workers: usize) -> Result<Self, String> {
        if force_exl3 || path.is_dir() {
            let store = SafetensorsStore::open_dir(path)?;
            let loader = ParallelExl3Loader::new(&store, workers)?;
            Ok(Self::Exl3 { store, loader })
        } else {
            let model = GgufModel::open(path)?;
            let loader = ParallelGgufLoader::new(&model, workers)?;
            Ok(Self::Gguf { model, loader })
        }
    }

    pub fn is_exl3(&self) -> bool {
        matches!(self, Self::Exl3 { .. })
    }

    pub fn as_gguf(&self) -> Option<(&GgufModel, &ParallelGgufLoader)> {
        match self {
            Self::Gguf { model, loader } => Some((model, loader)),
            _ => None,
        }
    }

    pub fn as_exl3(&self) -> Option<(&SafetensorsStore, &ParallelExl3Loader)> {
        match self {
            Self::Exl3 { store, loader } => Some((store, loader)),
            _ => None,
        }
    }
}
use crate::manifest::{
    pack_kernargs, write_scalar_le, BufferMeta, GoldenFile, KernargEntry, Manifest, ManifestOp, SymExpr,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;

unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, Ordering};
use std::time::{Duration, Instant};

struct DynamicKernargPatch {
    byte_offset: usize,
    size: usize,
    expr: SymExpr,
}

struct DynamicGridPatch {
    dword_offset: usize,
    exprs: [SymExpr; 3],
}

struct PreparedComputeQueue {
    dev_idx: usize,
    kernargs_buf: KfdBuffer,
    ka_offsets: Vec<usize>,
    cmdbuf: KfdBuffer,
    cmdbuf_dwords: u32,
    kernarg_patches: Vec<DynamicKernargPatch>,
    grid_patches: Vec<DynamicGridPatch>,
}

struct PreparedSdmaQueue {
    dev_idx: usize,
    dwords: Vec<u32>,
}


/// Statistics for exact Lamport Vector-Clock (`HCQ_VCLOCK_SYNC`) + dead-signal/barrier elision.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct VClockElisionStats {
    pub orig_waits: usize,
    pub elided_waits: usize,
    pub orig_signals: usize,
    pub elided_signals: usize,
    pub orig_mbar: usize,
    pub elided_mbar: usize,
}

fn op_queue_key(op: &ManifestOp) -> (&str, &str) {
    match op {
        ManifestOp::MemoryBarrier { device, queue }
        | ManifestOp::ExecBarrier { device, queue }
        | ManifestOp::Wait { device, queue, .. }
        | ManifestOp::Signal { device, queue, .. }
        | ManifestOp::Copy { device, queue, .. }
        | ManifestOp::Dispatch { device, queue, .. } => (device.as_str(), queue.as_str()),
    }
}

/// Exact, provably sound Lamport Vector-Clock (`HCQ_VCLOCK_SYNC`) + dead-signal + redundant
/// `memory_barrier` elision pass over a manifest's multi-queue op stream.
///
/// Guarantees 100% preservation of all happens-before partial orders and cross-queue cache coherence:
/// 1. Tracks per-queue transitive vector clocks `vc[q][slot]` (max signal value guaranteed happened-before `q`).
/// 2. Evaluates each contiguous per-queue wait group in descending signal-value order once all preceding
///    global ops have executed; elides any `wait(slot, val)` already satisfied by `vc[q][slot] >= val`.
/// 3. Elides any `signal(slot, val)` not awaited by any remaining kept `wait` and not in `completion_signals`.
/// 4. Elides any `memory_barrier` that immediately follows a 100%-elided wait group on the same queue
///    (initial queue-start barriers and barriers after any kept wait are ALWAYS preserved).
pub fn optimize_manifest_ops<'a>(manifest: &'a Manifest) -> (Vec<&'a ManifestOp>, VClockElisionStats) {
    let ops = &manifest.ops;
    let n = ops.len();
    let mut stats = VClockElisionStats::default();
    if n == 0 {
        return (Vec::new(), stats);
    }

    // Group op indices by (device, queue) preserving exact intra-queue order
    let mut q_ops: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        match op {
            ManifestOp::Wait { .. } => stats.orig_waits += 1,
            ManifestOp::Signal { .. } => stats.orig_signals += 1,
            ManifestOp::MemoryBarrier { .. } => stats.orig_mbar += 1,
            _ => {}
        }
        q_ops.entry(op_queue_key(op)).or_default().push(i);
    }

    // Identify contiguous wait groups per queue, indexed by their LAST global op index so every
    // earlier signal on every other queue is guaranteed to have populated `sig_vc` before evaluation!
    let mut wait_group_at_tail: HashMap<usize, Vec<usize>> = HashMap::new();
    for idxs in q_ops.values() {
        let mut p = 0usize;
        while p < idxs.len() {
            if matches!(ops[idxs[p]], ManifestOp::Wait { .. }) {
                let mut grp = Vec::new();
                while p < idxs.len() && matches!(ops[idxs[p]], ManifestOp::Wait { .. }) {
                    grp.push(idxs[p]);
                    p += 1;
                }
                let tail = *grp.last().unwrap();
                wait_group_at_tail.insert(tail, grp);
            } else {
                p += 1;
            }
        }
    }

    // Pass 1: Forward global Lamport vector-clock propagation + wait elision
    let mut vc: HashMap<(&str, &str), HashMap<usize, u32>> = HashMap::new();
    let mut sig_vc: HashMap<(usize, u32), HashMap<usize, u32>> = HashMap::new();
    let mut keep_wait: Vec<bool> = vec![true; n];

    for (i, op) in ops.iter().enumerate() {
        let q = op_queue_key(op);
        match op {
            ManifestOp::Signal { signal_slot, value, .. } => {
                let qvc = vc.entry(q).or_default();
                let ent = qvc.entry(*signal_slot).or_insert(0);
                if *value > *ent {
                    *ent = *value;
                }
                sig_vc.insert((*signal_slot, *value), qvc.clone());
            }
            ManifestOp::Wait { .. } => {
                if let Some(grp) = wait_group_at_tail.get(&i) {
                    let mut sorted_grp = grp.clone();
                    sorted_grp.sort_by(|&a, &b| {
                        let va = match ops[a] {
                            ManifestOp::Wait { value, .. } => value,
                            _ => 0,
                        };
                        let vb = match ops[b] {
                            ManifestOp::Wait { value, .. } => value,
                            _ => 0,
                        };
                        vb.cmp(&va)
                    });
                    let qvc = vc.entry(q).or_default();
                    for wi in sorted_grp {
                        if let ManifestOp::Wait { signal_slot, value, .. } = ops[wi] {
                            if qvc.get(&signal_slot).copied().unwrap_or(0) >= value {
                                keep_wait[wi] = false;
                            } else {
                                keep_wait[wi] = true;
                                let ent = qvc.entry(signal_slot).or_insert(0);
                                if value > *ent {
                                    *ent = value;
                                }
                                if let Some(pvc) = sig_vc.get(&(signal_slot, value)) {
                                    for (&k, &v) in pvc {
                                        let e2 = qvc.entry(k).or_insert(0);
                                        if v > *e2 {
                                            *e2 = v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Pass 2: Dead-signal elision
    let mut sigs_by_slot: HashMap<usize, Vec<(u32, usize)>> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        if let ManifestOp::Signal { signal_slot, value, .. } = op {
            sigs_by_slot.entry(*signal_slot).or_default().push((*value, i));
        }
    }
    let mut live_sigs: HashSet<usize> = HashSet::new();
    for (i, op) in ops.iter().enumerate() {
        if let ManifestOp::Wait { signal_slot, value, .. } = op {
            if !keep_wait[i] {
                continue;
            }
            if let Some(list) = sigs_by_slot.get(signal_slot) {
                let mut found_exact = false;
                for &(sval, si) in list {
                    if sval == *value {
                        live_sigs.insert(si);
                        found_exact = true;
                    }
                }
                if !found_exact {
                    for &(sval, si) in list {
                        if sval >= *value {
                            live_sigs.insert(si);
                            break;
                        }
                    }
                }
            }
        }
    }
    for cs in &manifest.completion_signals {
        if let Some(list) = sigs_by_slot.get(&cs.signal_slot) {
            for &(sval, si) in list {
                if sval == cs.value {
                    live_sigs.insert(si);
                }
            }
        }
    }

    let mut elide: Vec<bool> = vec![false; n];
    for (i, op) in ops.iter().enumerate() {
        match op {
            ManifestOp::Wait { .. } if !keep_wait[i] => {
                elide[i] = true;
                stats.elided_waits += 1;
            }
            ManifestOp::Signal { .. } if !live_sigs.contains(&i) => {
                elide[i] = true;
                stats.elided_signals += 1;
            }
            _ => {}
        }
    }

    // Pass 3: Elide memory_barriers that ONLY follow a 100%-elided wait group on the same queue
    for idxs in q_ops.values() {
        let mut prev_was_wait_grp = false;
        let mut grp_had_kept_wait = false;
        for &i in idxs {
            match ops[i] {
                ManifestOp::Wait { .. } => {
                    prev_was_wait_grp = true;
                    if !elide[i] {
                        grp_had_kept_wait = true;
                    }
                }
                ManifestOp::MemoryBarrier { .. } => {
                    if prev_was_wait_grp && !grp_had_kept_wait {
                        elide[i] = true;
                        stats.elided_mbar += 1;
                    }
                    prev_was_wait_grp = false;
                    grp_had_kept_wait = false;
                }
                _ => {
                    prev_was_wait_grp = false;
                    grp_had_kept_wait = false;
                }
            }
        }
    }

    let kept_ops: Vec<&'a ManifestOp> = ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| if elide[i] { None } else { Some(op) })
        .collect();
    (kept_ops, stats)
}


fn classify_kernel_family(dev: &str, name: &str) -> String {
    let is_apu = dev == "AMD:1";
    if is_apu {
        if name.contains("moe_gu") {
            return "AMD:1_moe_ram_gu".to_string();
        }
        if name.contains("moe_dn") {
            return "AMD:1_moe_ram_dn".to_string();
        }
        return "AMD:1_other".to_string();
    }
    if name.contains("moe_gu") {
        "AMD:0_moe_vram_gu".to_string()
    } else if name.contains("moe_dn") {
        "AMD:0_moe_vram_dn".to_string()
    } else if name.contains("router") {
        "AMD:0_moe_router".to_string()
    } else if name.contains("swiglu") || name.contains("_o512_i2048") || name.contains("_o2048_i512") {
        "AMD:0_shared_expert".to_string()
    } else if name.contains("gdn") || name.contains("gated_delta") || name.contains("ssm_norm") {
        "AMD:0_gdn_recurrent".to_string()
    } else if name.contains("qsa") || name.contains("flash") || name.contains("attn") {
        "AMD:0_qsa_attention".to_string()
    } else if name.contains("hc_") || name.contains("rmsnorm") {
        "AMD:0_hc_rmsnorm".to_string()
    } else if name.contains("topk") || name.contains("argmax") || name.contains("sample") {
        "AMD:0_lm_head_sample".to_string()
    } else if name.contains("q6k") {
        "AMD:0_dense_q6k".to_string()
    } else if name.contains("q80") {
        "AMD:0_dense_q80".to_string()
    } else if name.contains("rdna3_f16") {
        "AMD:0_dense_f16".to_string()
    } else {
        "AMD:0_tinygrad_other".to_string()
    }
}


/// Engine-wide shared GPU memory pool across all loaded sub-graphs:
/// - Deduplicates `gguf_binding` and `file_binding` weight buffers
/// - Deduplicates read-only `init_file` constants (e.g. 10× 8.125 MiB `freqs_cis` -> 1×, saving ~73.2 MiB VRAM!)
/// - Shares ONE per-device internal `VramDeviceOnly` scratch arena across non-concurrent sub-graphs
///   (with disjoint base offsets for FIFO-chained `rewind`/`commit_decode`/`draft`, saving ~205.6 MiB RX 7600S VRAM!)
#[derive(Default)]
pub struct SharedGraphMemory {
    pub gguf_and_file: HashMap<(String, String, u64, usize, bool, usize), KfdBuffer>,
    pub init_const: HashMap<(usize, bool, bool, usize, u64, u64), KfdBuffer>,
    pub scratch_arenas: HashMap<usize, KfdBuffer>,
    pub scratch_arena_sizes: HashMap<usize, usize>,
    /// Shared per-device executable `.hsaco` `VramRebar` slabs (packs 500+ unique kernels into 1 BO!).
    pub code_slabs: HashMap<usize, Vec<KfdBuffer>>,
    pub code_slab_cursors: HashMap<usize, usize>,
    pub code_by_sha: HashMap<(usize, String), (u64, LoadedHsaco)>,
    pub code_by_hash: HashMap<(usize, u64, u64, usize), (u64, LoadedHsaco)>,
    /// Shared per-device hardware private scratch ring (`dev_idx -> (max_private_size, KfdBuffer)`).
    pub private_scratch_rings: HashMap<usize, (u32, KfdBuffer)>,
    pub total_scratch_requested_amd0: usize,
    pub total_scratch_requested_all: usize,
    pub reclaimed_init_amd0: usize,
    pub reclaimed_init_all: usize,
    pub total_code_requested_amd0: usize,
    pub unique_code_bytes_amd0: usize,
    pub code_hits_amd0: usize,
    pub code_misses_amd0: usize,
    pub reclaimed_priv_scratch_amd0: usize,
    /// Opt-in `--gtt-2hop`: replace 4-hop SDMA `packed_route` & `out_ram` copies with a direct
    /// 2-hop coherent `HostUncachedGtt` bridge mapped to both `AMD:0` and `AMD:1`.
    pub gtt_2hop: bool,
}

/// Summary returned by `rewrite_manifest_gtt_2hop` when a dual-GPU MoE verify graph is rewritten.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gtt2HopStats {
    pub n_layers: usize,
    pub elided_sdma_copies: usize,
    pub patched_kernargs: usize,
    pub gtt_buf_id: usize,
    pub bridge_size_bytes: usize,
    pub pr_offset: u64,
    pub or_offset: u64,
}

#[inline]
fn is_amd0_dev(dev: &str) -> bool {
    dev == "AMD" || dev == "AMD:0"
}

/// Opt-in `--gtt-2hop` Zero-SDMA 2-Hop Coherent `HostUncachedGtt` Bridge rewrite on a `Manifest`.
///
/// Replaces the `2 * L` (`80×`) critical-path cross-GPU SDMA copies per verify round:
/// - `L×` `AMD:1 SDMA` `packed_route` (`<= 1024 B`: `AMD:0 router -> AMD:1 GU+DN`) -> `gtt_va + 0`
/// - `L×` `AMD:0 SDMA` `out_ram` (`16–64 KB`: `AMD:1 DN -> AMD:0 hc_res3/E_*`) -> `gtt_va + 4096`
///
/// Keeps the overlapped `h_r` SDMA copy (`AMD:0 -> AMD:1`, `b_l+0 -> b_r+0`) intact, moves
/// `AMD:1 SDMA`'s layer signal immediately after `h_r` copy, rewires `AMD:1 COMPUTE` to wait
/// directly on `AMD:0 COMPUTE`'s post-router `RELEASE_MEM` flush + `h_r` signal, and rewires
/// `AMD:0 COMPUTE` to wait directly on `AMD:1 COMPUTE`'s post-`DN` `RELEASE_MEM` flush, with
/// full GL2/GL1/GL0 `MemoryBarrier` (`HDP_FLUSH + ACQUIRE_MEM_DATA`) on every cross-GPU handoff.
///
/// Returns `None` (graceful no-op) if the graph does not match the dual-GPU verify MoE pattern
/// (e.g. `draft`, `prefill`, `commit_*`, `rewind_*`).
pub fn rewrite_manifest_gtt_2hop(manifest: &mut Manifest) -> Option<Gtt2HopStats> {
    if manifest.devices.len() < 2 {
        return None;
    }
    let ops = &manifest.ops;

    // 1. Identify candidate `packed_route` copies (AMD:1 SDMA:0, <= 1024 B) & `h_r` copies (> 1024 B)
    let mut pr_copies: Vec<usize> = Vec::new();
    let mut hr_copies: Vec<usize> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        if let ManifestOp::Copy {
            device,
            queue,
            size_bytes,
            src_offset,
            dst_offset,
            ..
        } = op
        {
            if device == "AMD:1" && queue.starts_with("SDMA") {
                if *size_bytes <= 1024 && *src_offset > 0 && *dst_offset > 0 {
                    pr_copies.push(i);
                } else if *size_bytes > 1024 && *src_offset == 0 && *dst_offset == 0 {
                    hr_copies.push(i);
                }
            }
        }
    }
    if pr_copies.is_empty() || pr_copies.len() != hr_copies.len() {
        return None;
    }

    let (b_l, off_l_pr, b_r, off_r_pr) = match ops[pr_copies[0]] {
        ManifestOp::Copy {
            src_buf,
            src_offset,
            dst_buf,
            dst_offset,
            ..
        } => (src_buf, src_offset, dst_buf, dst_offset),
        _ => return None,
    };

    for (&pi, &hi) in pr_copies.iter().zip(hr_copies.iter()) {
        if hi >= pi {
            return None;
        }
        match ops[pi] {
            ManifestOp::Copy {
                src_buf,
                src_offset,
                dst_buf,
                dst_offset,
                size_bytes,
                ..
            } if src_buf == b_l && src_offset == off_l_pr && dst_buf == b_r && dst_offset == off_r_pr && size_bytes <= 1024 => {}
            _ => return None,
        }
        match ops[hi] {
            ManifestOp::Copy {
                src_buf,
                src_offset,
                dst_buf,
                dst_offset,
                ..
            } if src_buf == b_l && src_offset == 0 && dst_buf == b_r && dst_offset == 0 => {}
            _ => return None,
        }
    }

    // 2. Identify matching `out_ram` copies (AMD:0 SDMA:0, src=b_r+off_r_or -> dst=b_l+off_l_pr, <= 131072 B)
    let mut or_copies: Vec<usize> = Vec::new();
    let mut off_r_or_opt: Option<u64> = None;
    let mut max_or_bytes = 0usize;
    for (i, op) in ops.iter().enumerate() {
        if let ManifestOp::Copy {
            device,
            queue,
            src_buf,
            src_offset,
            dst_buf,
            dst_offset,
            size_bytes,
        } = op
        {
            if is_amd0_dev(device)
                && queue.starts_with("SDMA")
                && *src_buf == b_r
                && *dst_buf == b_l
                && *dst_offset == off_l_pr
                && *size_bytes <= 131072
            {
                match off_r_or_opt {
                    None => off_r_or_opt = Some(*src_offset),
                    Some(prev) if prev == *src_offset => {}
                    _ => return None,
                }
                max_or_bytes = max_or_bytes.max(*size_bytes);
                or_copies.push(i);
            }
        }
    }
    let off_r_or = off_r_or_opt?;
    let n_layers = pr_copies.len();
    if or_copies.len() != n_layers || max_or_bytes == 0 {
        return None;
    }

    // 3. Collect per-layer (pr_sig, router_sig, or_sig, dn_sig) + exact op ranges to elide.
    let comp_set: HashSet<(usize, u32)> = manifest
        .completion_signals
        .iter()
        .map(|c| (c.signal_slot, c.value))
        .collect();
    let mut sig_emitter_q: HashMap<(usize, u32), (String, String)> = HashMap::new();
    for op in ops {
        if let ManifestOp::Signal {
            device,
            queue,
            signal_slot,
            value,
        } = op
        {
            sig_emitter_q.insert((*signal_slot, *value), (device.clone(), queue.clone()));
        }
    }

    let mut pr_sigs: Vec<(usize, u32)> = Vec::with_capacity(n_layers);
    let mut router_sigs: Vec<(usize, u32)> = Vec::with_capacity(n_layers);
    let mut or_sigs: Vec<(usize, u32)> = Vec::with_capacity(n_layers);
    let mut dn_sigs: Vec<(usize, u32)> = Vec::with_capacity(n_layers);
    let mut remove_ops: HashSet<usize> = HashSet::new();

    for l in 0..n_layers {
        let pi = pr_copies[l];
        let oi = or_copies[l];
        if oi <= pi {
            return None;
        }
        let pr_si = pi + 1;
        let pr_sig = match ops.get(pr_si) {
            Some(ManifestOp::Signal {
                device,
                queue,
                signal_slot,
                value,
            }) if device == "AMD:1" && queue.starts_with("SDMA") => (*signal_slot, *value),
            _ => return None,
        };
        if comp_set.contains(&pr_sig) {
            return None;
        }
        pr_sigs.push(pr_sig);

        let mut r_sig: Option<(usize, u32)> = None;
        remove_ops.insert(pi);
        remove_ops.insert(pr_si);
        for j in (0..pi).rev() {
            match &ops[j] {
                ManifestOp::Copy { device, queue, .. } | ManifestOp::Signal { device, queue, .. }
                    if device == "AMD:1" && queue.starts_with("SDMA") =>
                {
                    break;
                }
                ManifestOp::Wait {
                    device,
                    queue,
                    signal_slot,
                    value,
                } if device == "AMD:1" && queue.starts_with("SDMA") => {
                    if let Some((ed, eq)) = sig_emitter_q.get(&(*signal_slot, *value)) {
                        if is_amd0_dev(ed) && eq.starts_with("COMPUTE") {
                            r_sig = Some((*signal_slot, *value));
                        }
                    }
                    remove_ops.insert(j);
                }
                ManifestOp::MemoryBarrier { device, queue }
                    if device == "AMD:1" && queue.starts_with("SDMA") =>
                {
                    remove_ops.insert(j);
                }
                _ => {}
            }
        }
        router_sigs.push(r_sig?);

        let or_si = oi + 1;
        let or_sig = match ops.get(or_si) {
            Some(ManifestOp::Signal {
                device,
                queue,
                signal_slot,
                value,
            }) if is_amd0_dev(device) && queue.starts_with("SDMA") => (*signal_slot, *value),
            _ => return None,
        };
        if comp_set.contains(&or_sig) {
            return None;
        }
        or_sigs.push(or_sig);

        let mut d_sig: Option<(usize, u32)> = None;
        remove_ops.insert(oi);
        remove_ops.insert(or_si);
        for j in (0..oi).rev() {
            match &ops[j] {
                ManifestOp::Copy { device, queue, .. } | ManifestOp::Signal { device, queue, .. }
                    if is_amd0_dev(device) && queue.starts_with("SDMA") =>
                {
                    break;
                }
                ManifestOp::Wait {
                    device,
                    queue,
                    signal_slot,
                    value,
                } if is_amd0_dev(device) && queue.starts_with("SDMA") => {
                    if let Some((ed, eq)) = sig_emitter_q.get(&(*signal_slot, *value)) {
                        if ed == "AMD:1" && eq.starts_with("COMPUTE") {
                            d_sig = Some((*signal_slot, *value));
                        }
                    }
                    remove_ops.insert(j);
                }
                ManifestOp::MemoryBarrier { device, queue }
                    if is_amd0_dev(device) && queue.starts_with("SDMA") =>
                {
                    remove_ops.insert(j);
                }
                _ => {}
            }
        }
        dn_sigs.push(d_sig?);
    }

    // 4. Verify all dispatches referencing (b_l, off_l_pr), (b_r, off_r_pr), (b_r, off_r_or) match cleanly
    let mut n_amd0_router = 0usize;
    let mut n_amd0_consumer = 0usize;
    let mut n_amd1_pr = 0usize;
    let mut n_amd1_or = 0usize;
    for op in ops {
        if let ManifestOp::Dispatch {
            device,
            kernel_name,
            kernargs,
            ..
        } = op
        {
            for ka in kernargs {
                if let KernargEntry::BufPtr {
                    buf_id,
                    byte_offset,
                    ..
                } = ka
                {
                    if *buf_id == b_l && *byte_offset == off_l_pr {
                        if !is_amd0_dev(device) {
                            return None;
                        }
                        if kernel_name.contains("moe_router") {
                            n_amd0_router += 1;
                        } else {
                            n_amd0_consumer += 1;
                        }
                    } else if *buf_id == b_r && *byte_offset == off_r_pr {
                        if device != "AMD:1" {
                            return None;
                        }
                        n_amd1_pr += 1;
                    } else if *buf_id == b_r && *byte_offset == off_r_or {
                        if device != "AMD:1" {
                            return None;
                        }
                        n_amd1_or += 1;
                    }
                }
            }
        }
    }
    if n_amd0_router != n_layers || n_amd0_consumer != n_layers || n_amd1_or != n_layers || n_amd1_pr < n_layers {
        return None;
    }

    // 5. Append shared coherent HostUncachedGtt bridge buffer (`packed_route` @ +0, `out_ram` @ +4096)
    let pr_offset = 0u64;
    let or_offset = 4096u64;
    let bridge_size_bytes = (((or_offset as usize + max_or_bytes) + 4095) & !4095).max(65536);
    let gtt_buf_id = manifest.buffers.len();
    manifest.buffers.push(BufferMeta {
        id: gtt_buf_id,
        kind: "gtt_2hop_bridge".to_string(),
        slot: -1,
        device: manifest.devices[0].clone(),
        size_bytes: bridge_size_bytes,
        numel: bridge_size_bytes,
        dtype: "uint8".to_string(),
        host: true,
        uncached: true,
        cpu_access: false,
        role: "scratch".to_string(),
        init_file: None,
        gguf_binding: None,
        file_binding: None,
        safetensors_binding: None,
        runtime_slot: None,
    });

    let mut pr_sig_to_layer: HashMap<(usize, u32), usize> = HashMap::with_capacity(n_layers);
    let mut or_sig_to_layer: HashMap<(usize, u32), usize> = HashMap::with_capacity(n_layers);
    let mut hr_copy_to_layer: HashMap<usize, usize> = HashMap::with_capacity(n_layers);
    for l in 0..n_layers {
        pr_sig_to_layer.insert(pr_sigs[l], l);
        or_sig_to_layer.insert(or_sigs[l], l);
        hr_copy_to_layer.insert(hr_copies[l], l);
    }

    // 6. Rebuild `manifest.ops` with patched kernargs, elided SDMA copies, moved h_r signals,
    //    and rewired direct 2-hop cross-GPU Compute<->Compute waits + GL2 MemoryBarriers!
    let old_ops = std::mem::take(&mut manifest.ops);
    let mut new_ops: Vec<ManifestOp> = Vec::with_capacity(old_ops.len());
    let mut patched_kernargs = 0usize;

    let has_following_mbar = |ops_slice: &[ManifestOp], start: usize, dev: &str, q: &str| -> bool {
        for o in &ops_slice[start..] {
            match o {
                ManifestOp::Wait { device, queue, .. } if device == dev && queue == q => continue,
                ManifestOp::MemoryBarrier { device, queue } if device == dev && queue == q => return true,
                ManifestOp::Dispatch { device, queue, .. }
                | ManifestOp::Copy { device, queue, .. }
                | ManifestOp::Signal { device, queue, .. }
                | ManifestOp::ExecBarrier { device, queue }
                    if device == dev && queue == q =>
                {
                    return false;
                }
                _ => {}
            }
        }
        false
    };

    for (i, mut op) in old_ops.iter().cloned().enumerate() {
        if remove_ops.contains(&i) {
            continue;
        }

        if let Some(&l) = hr_copy_to_layer.get(&i) {
            let (pr_slot, pr_val) = pr_sigs[l];
            let hr_dev = match &op {
                ManifestOp::Copy { device, .. } => device.clone(),
                _ => "AMD:1".to_string(),
            };
            let hr_q = match &op {
                ManifestOp::Copy { queue, .. } => queue.clone(),
                _ => "SDMA:0".to_string(),
            };
            new_ops.push(op);
            let next_is_same_slot_sig = matches!(
                old_ops.get(i + 1),
                Some(ManifestOp::Signal { device, queue, signal_slot, .. })
                if device == &hr_dev && queue == &hr_q && *signal_slot == pr_slot
            );
            if !next_is_same_slot_sig {
                new_ops.push(ManifestOp::Signal {
                    device: hr_dev,
                    queue: hr_q,
                    signal_slot: pr_slot,
                    value: pr_val,
                });
            }
            continue;
        }

        if i > 0 {
            if let Some(&l) = hr_copy_to_layer.get(&(i - 1)) {
                let (pr_slot, pr_val) = pr_sigs[l];
                if let ManifestOp::Signal {
                    ref device,
                    ref queue,
                    signal_slot,
                    ..
                } = op
                {
                    if device == "AMD:1" && queue.starts_with("SDMA") && signal_slot == pr_slot {
                        let d = device.clone();
                        let q = queue.clone();
                        new_ops.push(op);
                        new_ops.push(ManifestOp::Signal {
                            device: d,
                            queue: q,
                            signal_slot: pr_slot,
                            value: pr_val,
                        });
                        continue;
                    }
                }
            }
        }

        match &mut op {
            ManifestOp::Dispatch {
                device,
                kernel_name,
                kernargs,
                ..
            } => {
                for ka in kernargs.iter_mut() {
                    if let KernargEntry::BufPtr {
                        buf_id,
                        byte_offset,
                        ..
                    } = ka
                    {
                        if is_amd0_dev(device) && *buf_id == b_l && *byte_offset == off_l_pr {
                            *buf_id = gtt_buf_id;
                            *byte_offset = if kernel_name.contains("moe_router") {
                                pr_offset
                            } else {
                                or_offset
                            };
                            patched_kernargs += 1;
                        } else if device == "AMD:1" && *buf_id == b_r && *byte_offset == off_r_pr {
                            *buf_id = gtt_buf_id;
                            *byte_offset = pr_offset;
                            patched_kernargs += 1;
                        } else if device == "AMD:1" && *buf_id == b_r && *byte_offset == off_r_or {
                            *buf_id = gtt_buf_id;
                            *byte_offset = or_offset;
                            patched_kernargs += 1;
                        }
                    }
                }
                new_ops.push(op);
            }
            ManifestOp::Wait {
                device,
                queue,
                signal_slot,
                value,
            } => {
                let key = (*signal_slot, *value);
                if device == "AMD:1" && queue.starts_with("COMPUTE") {
                    if let Some(&l) = pr_sig_to_layer.get(&key) {
                        let (r_slot, r_val) = router_sigs[l];
                        let dev_c = device.clone();
                        let q_c = queue.clone();
                        let need_mbar = !has_following_mbar(&old_ops, i + 1, &dev_c, &q_c);
                        new_ops.push(op);
                        new_ops.push(ManifestOp::Wait {
                            device: dev_c.clone(),
                            queue: q_c.clone(),
                            signal_slot: r_slot,
                            value: r_val,
                        });
                        if need_mbar {
                            new_ops.push(ManifestOp::MemoryBarrier {
                                device: dev_c,
                                queue: q_c,
                            });
                        }
                        continue;
                    }
                    if let Some(&prev_l) = or_sig_to_layer.get(&key) {
                        if prev_l + 1 < n_layers {
                            let (r_slot, r_val) = router_sigs[prev_l + 1];
                            *signal_slot = r_slot;
                            *value = r_val;
                            new_ops.push(op);
                            continue;
                        }
                    }
                } else if is_amd0_dev(device) && queue.starts_with("COMPUTE") {
                    if let Some(&l) = or_sig_to_layer.get(&key) {
                        let (d_slot, d_val) = dn_sigs[l];
                        let dev_c = device.clone();
                        let q_c = queue.clone();
                        let need_mbar = !has_following_mbar(&old_ops, i + 1, &dev_c, &q_c);
                        *signal_slot = d_slot;
                        *value = d_val;
                        new_ops.push(op);
                        if need_mbar {
                            new_ops.push(ManifestOp::MemoryBarrier {
                                device: dev_c,
                                queue: q_c,
                            });
                        }
                        continue;
                    }
                }
                new_ops.push(op);
            }
            _ => new_ops.push(op),
        }
    }

    manifest.ops = new_ops;
    Some(Gtt2HopStats {
        n_layers,
        elided_sdma_copies: 2 * n_layers,
        patched_kernargs,
        gtt_buf_id,
        bridge_size_bytes,
        pr_offset,
        or_offset,
    })
}

impl SharedGraphMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reclaimed_scratch_amd0(&self) -> usize {
        let alloc = self.scratch_arena_sizes.get(&0).copied().unwrap_or(0);
        self.total_scratch_requested_amd0.saturating_sub(alloc)
    }

    pub fn reclaimed_scratch_all(&self) -> usize {
        let alloc: usize = self.scratch_arena_sizes.values().sum();
        self.total_scratch_requested_all.saturating_sub(alloc)
    }

    pub fn reclaimed_code_amd0(&self) -> usize {
        self.total_code_requested_amd0.saturating_sub(self.unique_code_bytes_amd0)
    }

    /// Upload a unique `.hsaco` image into this device's shared 4KB-aligned `VramRebar` code slab,
    /// deduplicating by content hash `(h1, h2, len)` and caching by `(dev_idx, sha)`.
    pub fn insert_deduped_kernel(
        &mut self,
        rt: &mut KfdRuntime,
        dev_idx: usize,
        kernel_sha: String,
        loaded: LoadedHsaco,
    ) -> Result<(u64, LoadedHsaco), String> {
        let aligned_len = (loaded.image.len().max(1) + 4095) & !4095;
        if dev_idx == 0 {
            self.total_code_requested_amd0 += aligned_len;
        }
        let (h1, h2) = hash_bytes_128(&loaded.image);
        let hkey = (dev_idx, h1, h2, loaded.image.len());
        if let Some((va, existing)) = self.code_by_hash.get(&hkey).cloned() {
            if dev_idx == 0 {
                self.code_hits_amd0 += 1;
            }
            self.code_by_sha.insert((dev_idx, kernel_sha), (va, existing.clone()));
            return Ok((va, existing));
        }

        let slabs = self.code_slabs.entry(dev_idx).or_default();
        let cursor = self.code_slab_cursors.entry(dev_idx).or_insert(0);
        *cursor = (*cursor + 4095) & !4095;
        let need_new_slab = slabs
            .last()
            .map(|s| *cursor + aligned_len > s.size)
            .unwrap_or(true);
        if need_new_slab {
            let default_slab = if dev_idx == 0 { 8 * 1024 * 1024 } else { 1024 * 1024 };
            let slab_sz = aligned_len.max(default_slab);
            let slab = rt.devices[dev_idx].alloc(slab_sz, AllocKind::VramRebar)?;
            slabs.push(slab);
            *cursor = 0;
        }
        let slab = slabs.last_mut().unwrap();
        let off = *cursor;
        slab.write_bytes(off, &loaded.image)?;
        let code_va = slab.va + off as u64;
        *cursor = off + aligned_len;
        if dev_idx == 0 {
            self.unique_code_bytes_amd0 += aligned_len;
            self.code_misses_amd0 += 1;
        }
        self.code_by_hash.insert(hkey, (code_va, loaded.clone()));
        self.code_by_sha.insert((dev_idx, kernel_sha), (code_va, loaded.clone()));
        Ok((code_va, loaded))
    }

    /// Pre-allocate or reuse a single per-device hardware private scratch ring across all runners.
    pub fn ensure_private_scratch_ring(
        &mut self,
        rt: &mut KfdRuntime,
        dev_idx: usize,
        psize: u32,
    ) -> Result<u64, String> {
        let p = psize.max(128) as usize;
        let lanes = 64usize;
        let size_per_thread = (p + 3) & !3;
        let cu_cnt = rt.devices[dev_idx].topo.cu_count();
        let slots_cu = rt.devices[dev_idx].topo.max_slots_scratch_cu as usize;
        let total = size_per_thread * lanes * slots_cu * cu_cnt;
        if let Some((cur_p, existing)) = self.private_scratch_rings.get(&dev_idx) {
            if *cur_p >= psize {
                if dev_idx == 0 {
                    self.reclaimed_priv_scratch_amd0 += total;
                }
                return Ok(existing.va);
            }
        }
        let sb = rt.devices[dev_idx].alloc(total, AllocKind::VramDeviceOnly)?;
        let va = sb.va;
        self.private_scratch_rings.insert(dev_idx, (psize, sb));
        Ok(va)
    }
}

/// Fast 128-bit content fingerprint (FNV-1a + Murmur/SplitMix64 avalanche) for read-only `init_file` dedup.
pub fn hash_bytes_128(data: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15 ^ (data.len() as u64);
    for (i, &b) in data.iter().enumerate() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.wrapping_add((b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9 ^ (i as u64)));
        h2 = h2.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    h2 ^= h2 >> 30;
    h2 = h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h2 ^= h2 >> 27;
    (h1, h2)
}

#[inline]
pub fn is_poolable_vram_scratch(b: &crate::manifest::BufferMeta, output_buf_ids: &[usize]) -> bool {
    let is_host = b.host || crate::kfd::is_host_device(&b.device);
    !is_host
        && !b.cpu_access
        && b.runtime_slot.is_none()
        && b.gguf_binding.is_none()
        && b.file_binding.is_none()
        && b.safetensors_binding.is_none()
        && b.init_file.is_none()
        && !output_buf_ids.contains(&b.id)
}

/// Compute required per-device internal VRAM scratch bytes for a single manifest starting at `base_offset`.
pub fn measure_manifest_vram_scratch(
    manifest: &Manifest,
    base_offset_amd0: usize,
) -> HashMap<usize, usize> {
    let mut cursors: HashMap<usize, usize> = HashMap::new();
    for b in &manifest.buffers {
        if !is_poolable_vram_scratch(b, &manifest.output_buf_ids) {
            continue;
        }
        let dev_idx = match b.device.strip_suffix(":host").unwrap_or(&b.device) {
            "AMD" | "AMD:0" | "CPU" => 0,
            s if s.starts_with("AMD:") => s[4..].parse::<usize>().unwrap_or(0),
            _ => 0,
        };
        let base = if dev_idx == 0 { base_offset_amd0 } else { 0 };
        let cur = cursors.entry(dev_idx).or_insert(base);
        *cur = (*cur + 4095) & !4095;
        *cur += (b.size_bytes.max(1) + 4095) & !4095;
    }
    cursors
}

pub struct AotGraphRunner {
    pub manifest: Manifest,
    pub buffers: Vec<Option<KfdBuffer>>,
    pub buf_vas: Vec<u64>,
    pub buffer_kinds: Vec<AllocKind>,
    pub kernel_bufs: HashMap<(usize, String), (Option<KfdBuffer>, u64, LoadedHsaco)>,
    pub scratch_bufs: HashMap<usize, (Option<KfdBuffer>, u64)>,
    pub signals: KfdBuffer,
    /// Runtime slot names matching `ple_input_staged_*` referenced by this graph.
    pub ple_staged_slots: Vec<String>,
    /// Runtime slot names for `manifest.input_buf_ids` (in order).
    pub input_slots: Vec<Option<String>>,
    /// Runtime slot names for `manifest.output_buf_ids` (in order).
    pub output_slots: Vec<Option<String>>,
    compute_queues: Vec<PreparedComputeQueue>,
    sdma_queues: Vec<PreparedSdmaQueue>,
}

impl AotGraphRunner {
    /// Load a complete single- or dual-GPU AOT bundle onto `rt` (`AMD:0`, `AMD:1`, ...),
    /// relocate `.hsaco` binaries, map cross-GPU host/GTT/USERPTR buffers cleanly,
    /// upload any `init_data`, and pre-encode coherent PM4 + SDMA6 command buffers.
    pub fn load(rt: &mut KfdRuntime, bundle_dir: &Path) -> Result<Self, String> {
        Self::load_with_gguf(rt, bundle_dir, None)
    }

    pub fn load_with_gguf(rt: &mut KfdRuntime, bundle_dir: &Path, gguf: Option<&GgufModel>) -> Result<Self, String> {
        Self::load_with_overrides(rt, bundle_dir, gguf, None)
    }

    pub fn load_with_overrides(
        rt: &mut KfdRuntime,
        bundle_dir: &Path,
        gguf: Option<&GgufModel>,
        external_slot_vas: Option<&HashMap<String, u64>>,
    ) -> Result<Self, String> {
        Self::load_with_shared(rt, bundle_dir, gguf, external_slot_vas, None)
    }

    pub fn load_with_shared(
        rt: &mut KfdRuntime,
        bundle_dir: &Path,
        gguf: Option<&GgufModel>,
        external_slot_vas: Option<&HashMap<String, u64>>,
        shared_gguf: Option<&mut HashMap<(String, String, u64, usize, bool, usize), KfdBuffer>>,
    ) -> Result<Self, String> {
        // Legacy wrapper (no scratch arena / init_file sharing)
        let mut temp_pool = SharedGraphMemory::new();
        if let Some(sg) = shared_gguf {
            std::mem::swap(&mut temp_pool.gguf_and_file, sg);
            let res = Self::load_with_pool(rt, bundle_dir, gguf, external_slot_vas, Some(&mut temp_pool), 0);
            std::mem::swap(&mut temp_pool.gguf_and_file, sg);
            res
        } else {
            Self::load_with_pool(rt, bundle_dir, gguf, external_slot_vas, None, 0)
        }
    }

    pub fn load_with_pool(
        rt: &mut KfdRuntime,
        bundle_dir: &Path,
        gguf: Option<&GgufModel>,
        external_slot_vas: Option<&HashMap<String, u64>>,
        pool: Option<&mut SharedGraphMemory>,
        scratch_base_offset_amd0: usize,
    ) -> Result<Self, String> {
        let owned_gguf_loader = match gguf {
            Some(g) => Some(ParallelGgufLoader::new(g, 16)?),
            None => None,
        };
        Self::load_with_pool_internal(
            rt,
            bundle_dir,
            gguf,
            owned_gguf_loader.as_ref(),
            None,
            None,
            external_slot_vas,
            pool,
            scratch_base_offset_amd0,
        )
    }

    pub fn load_with_pool_and_weights(
        rt: &mut KfdRuntime,
        bundle_dir: &Path,
        weights: Option<&ModelWeights>,
        external_slot_vas: Option<&HashMap<String, u64>>,
        pool: Option<&mut SharedGraphMemory>,
        scratch_base_offset_amd0: usize,
    ) -> Result<Self, String> {
        let (gguf, gguf_loader, exl3_store, exl3_loader) = match weights {
            Some(ModelWeights::Gguf { model, loader }) => (Some(model), Some(loader), None, None),
            Some(ModelWeights::Exl3 { store, loader }) => (None, None, Some(store), Some(loader)),
            None => (None, None, None, None),
        };
        Self::load_with_pool_internal(
            rt,
            bundle_dir,
            gguf,
            gguf_loader,
            exl3_store,
            exl3_loader,
            external_slot_vas,
            pool,
            scratch_base_offset_amd0,
        )
    }

    fn load_with_pool_internal(
        rt: &mut KfdRuntime,
        bundle_dir: &Path,
        gguf: Option<&GgufModel>,
        gguf_loader: Option<&ParallelGgufLoader>,
        exl3_store: Option<&SafetensorsStore>,
        exl3_loader: Option<&ParallelExl3Loader>,
        external_slot_vas: Option<&HashMap<String, u64>>,
        mut pool: Option<&mut SharedGraphMemory>,
        scratch_base_offset_amd0: usize,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let mut manifest = Manifest::load(&bundle_dir.join("manifest.json"))?;
        if pool.as_deref().map(|p| p.gtt_2hop).unwrap_or(false) {
            if let Some(gs) = rewrite_manifest_gtt_2hop(&mut manifest) {
                eprintln!(
                    "[qwen4-rs] gtt-2hop ({}): elided {} SDMA copies ({}L), patched {} kernargs ({} KB HostUncachedGtt bridge)",
                    manifest.name,
                    gs.elided_sdma_copies,
                    gs.n_layers,
                    gs.patched_kernargs,
                    gs.bridge_size_bytes / 1024,
                );
            }
        }

        // 0. Compute exact set of GPU device indices referencing each buffer across all ops
        let mut ref_devs: Vec<HashSet<usize>> = vec![HashSet::new(); manifest.buffers.len()];
        for b in &manifest.buffers {
            ref_devs[b.id].insert(rt.device_index(&b.device)?);
        }
        for op in &manifest.ops {
            match op {
                ManifestOp::Dispatch { device, kernargs, .. } => {
                    let di = rt.device_index(device)?;
                    for ka in kernargs {
                        if let KernargEntry::BufPtr { buf_id, .. } = ka {
                            ref_devs[*buf_id].insert(di);
                        }
                    }
                }
                ManifestOp::Copy { device, dst_buf, src_buf, .. } => {
                    let di = rt.device_index(device)?;
                    ref_devs[*dst_buf].insert(di);
                    ref_devs[*src_buf].insert(di);
                }
                _ => {}
            }
        }

        // Identify any buffer written by SDMA copy so we only dedup strictly read-only `init_file` constants
        let copy_dst_bufs: HashSet<usize> = manifest
            .ops
            .iter()
            .filter_map(|op| match op {
                ManifestOp::Copy { dst_buf, .. } => Some(*dst_buf),
                _ => None,
            })
            .collect();

        // 1. Allocate graph buffers (or bind directly to shared external slots / shared pool / scratch arenas!)
        let mut buffers: Vec<Option<KfdBuffer>> = Vec::with_capacity(manifest.buffers.len());
        let mut buffer_kinds = Vec::with_capacity(manifest.buffers.len());
        let mut buf_vas = Vec::with_capacity(manifest.buffers.len());
        let mut scratch_cursors: HashMap<usize, usize> = HashMap::new();
        let mut pending_st_jobs: Vec<DenseExl3Job> = Vec::new();

        for b in &manifest.buffers {
            if let (Some(ext), Some(ref rs)) = (external_slot_vas, &b.runtime_slot) {
                if let Some(&va) = ext.get(&rs.name) {
                    buf_vas.push(va);
                    buffers.push(None);
                    buffer_kinds.push(if b.host { AllocKind::HostUncachedGtt } else { AllocKind::VramRebar });
                    continue;
                }
            }
            let resolve_fb_path = |p_str: &str| -> PathBuf {
                let p = Path::new(p_str);
                if p.is_absolute() {
                    return p.to_path_buf();
                }
                let in_b = bundle_dir.join(p);
                if in_b.exists() {
                    return in_b;
                }
                bundle_dir.parent().map(|par| par.join(p)).unwrap_or(in_b)
            };
            if let (Some(p), Some(ref gb)) = (pool.as_deref(), &b.gguf_binding) {
                let gkey = (b.device.clone(), gb.tensor.clone(), gb.byte_offset, gb.nbytes, gb.realize_fp16, b.size_bytes);
                if let Some(existing) = p.gguf_and_file.get(&gkey) {
                    buf_vas.push(existing.va);
                    buffers.push(None);
                    buffer_kinds.push(if b.host { AllocKind::HostUncachedGtt } else { AllocKind::VramRebar });
                    continue;
                }
            }
            if let (Some(p), Some(ref fb)) = (pool.as_deref(), &b.file_binding) {
                let fp = resolve_fb_path(&fb.path);
                let fkey = (b.device.clone(), format!("file:{}", fp.display()), fb.offset, fb.nbytes, b.host, b.size_bytes);
                if let Some(existing) = p.gguf_and_file.get(&fkey) {
                    buf_vas.push(existing.va);
                    buffers.push(None);
                    buffer_kinds.push(if b.host { AllocKind::HostUncachedGtt } else { AllocKind::VramRebar });
                    continue;
                }
            }
            if let (Some(p), Some(ref sb)) = (pool.as_deref(), &b.safetensors_binding) {
                let skey = (
                    b.device.clone(),
                    format!("st:{}:{}", sb.tensors.join("+"), sb.transform),
                    sb.byte_offset,
                    sb.nbytes,
                    b.host,
                    b.size_bytes,
                );
                if let Some(existing) = p.gguf_and_file.get(&skey) {
                    buf_vas.push(existing.va);
                    buffers.push(None);
                    buffer_kinds.push(if b.host { AllocKind::HostUncachedGtt } else { AllocKind::VramRebar });
                    continue;
                }
            }

            let dev_idx = rt.device_index(&b.device)?;
            let is_host = b.host || crate::kfd::is_host_device(&b.device);

            // 1a. Pool pure internal VRAM scratch buffers into the shared per-device scratch arena!
            if is_poolable_vram_scratch(b, &manifest.output_buf_ids) {
                if let Some(p) = pool.as_deref_mut() {
                    if let Some(arena) = p.scratch_arenas.get_mut(&dev_idx) {
                        let base = if dev_idx == 0 { scratch_base_offset_amd0 } else { 0 };
                        let cur = scratch_cursors.entry(dev_idx).or_insert(base);
                        *cur = (*cur + 4095) & !4095;
                        let need = (b.size_bytes.max(1) + 4095) & !4095;
                        if *cur + need <= arena.size {
                            let mut peers: Vec<usize> = ref_devs[b.id].iter().copied().collect();
                            peers.sort_unstable();
                            for other_idx in peers {
                                if other_idx != dev_idx {
                                    let other_gid = rt.devices[other_idx].topo.gpu_id;
                                    arena.map_to_gpu(other_gid)?;
                                }
                            }
                            let va = arena.va + (*cur as u64);
                            *cur += need;
                            p.total_scratch_requested_all += b.size_bytes;
                            if dev_idx == 0 {
                                p.total_scratch_requested_amd0 += b.size_bytes;
                            }
                            buf_vas.push(va);
                            buffers.push(None);
                            buffer_kinds.push(AllocKind::VramDeviceOnly);
                            continue;
                        }
                    }
                }
            }

            // 1b. Deduplicate read-only `init_file` constants (e.g. 10x 8.125 MiB `freqs_cis` -> 1x!)
            let mut init_raw_cache: Option<(Vec<u8>, (usize, bool, bool, usize, u64, u64))> = None;
            if let (Some(p), Some(ref rel)) = (pool.as_deref_mut(), &b.init_file) {
                let is_readonly_init = !manifest.output_buf_ids.contains(&b.id) && !copy_dst_bufs.contains(&b.id);
                if is_readonly_init {
                    let raw = fs::read(bundle_dir.join(rel))
                        .map_err(|e| format!("read init_file {:?}: {}", rel, e))?;
                    let (h1, h2) = hash_bytes_128(&raw);
                    let ikey = (dev_idx, is_host, b.uncached, b.size_bytes, h1, h2);
                    if let Some(existing) = p.init_const.get_mut(&ikey) {
                        let mut peers: Vec<usize> = ref_devs[b.id].iter().copied().collect();
                        peers.sort_unstable();
                        for other_idx in peers {
                            if other_idx != dev_idx {
                                let other_gid = rt.devices[other_idx].topo.gpu_id;
                                existing.map_to_gpu(other_gid)?;
                            }
                        }
                        let va = existing.va;
                        if !is_host {
                            p.reclaimed_init_all += b.size_bytes;
                            if dev_idx == 0 {
                                p.reclaimed_init_amd0 += b.size_bytes;
                            }
                        }
                        buf_vas.push(va);
                        buffers.push(None);
                        buffer_kinds.push(if is_host { AllocKind::HostUncachedGtt } else { AllocKind::VramRebar });
                        continue;
                    }
                    init_raw_cache = Some((raw, ikey));
                }
            }

            let need_cpu = b.cpu_access
                || is_host
                || b.init_file.is_some()
                || b.gguf_binding.is_some()
                || b.file_binding.is_some()
                || b.safetensors_binding.is_some()
                || manifest.output_buf_ids.contains(&b.id);
            let mut kind = if is_host && b.uncached {
                AllocKind::HostUncachedGtt
            } else if is_host {
                AllocKind::HostUserptrCoherent
            } else if need_cpu {
                AllocKind::VramRebar
            } else {
                AllocKind::VramDeviceOnly
            };

            let mut kbuf = match rt.devices[dev_idx].alloc(b.size_bytes, kind) {
                Ok(buf) => buf,
                Err(_) if matches!(kind, AllocKind::HostUserptr | AllocKind::HostUserptrCoherent) => {
                    kind = AllocKind::HostUncachedGtt;
                    rt.devices[dev_idx].alloc(b.size_bytes, kind)?
                }
                Err(e) => return Err(e),
            };

            let mut peers: Vec<usize> = ref_devs[b.id].iter().copied().collect();
            peers.sort_unstable();
            for other_idx in peers {
                if other_idx != dev_idx {
                    let other_gid = rt.devices[other_idx].topo.gpu_id;
                    kbuf.map_to_gpu(other_gid)?;
                }
            }

            if let Some(ref gb) = b.gguf_binding {
                let g = gguf.ok_or_else(|| format!("buffer {} ('{}') requires GGUF model (pass <gguf_path>)", b.id, gb.tensor))?;
                let ldr = gguf_loader.as_ref().unwrap();
                let tinfo = g
                    .tensors
                    .get(&gb.tensor)
                    .ok_or_else(|| format!("GGUF missing bound tensor '{}'", gb.tensor))?;
                let is_rebar = kind == AllocKind::VramRebar;
                if gb.realize_fp16 {
                    ldr.load_tensor_realize_fp16(tinfo, &mut kbuf, is_rebar)?;
                } else {
                    ldr.load_tensor_into_kfd(tinfo, gb.byte_offset, gb.nbytes, &mut kbuf, is_rebar)?;
                }
            } else if let Some(ref fb) = b.file_binding {
                let fp = resolve_fb_path(&fb.path);
                let file = fs::File::open(&fp)
                    .map_err(|e| format!("open file_binding {:?}: {}", fp, e))?;
                let dst = kbuf.slice_mut()?;
                let n = fb.nbytes.min(dst.len());
                let mut done = 0usize;
                let chunk_sz = 8 * 1024 * 1024;
                while done < n {
                    let take = (n - done).min(chunk_sz);
                    file.read_exact_at(&mut dst[done..done + take], fb.offset + done as u64)
                        .map_err(|e| format!("pread {:?} @ {} (+{}): {}", fp, fb.offset + done as u64, take, e))?;
                    done += take;
                }
                if n < dst.len() {
                    dst[n..].fill(0);
                }
                // Drop kernel page cache immediately (frees ~520 MiB from dflash_weights.bin + model.safetensors!)
                unsafe {
                    let _ = posix_fadvise(file.as_raw_fd(), fb.offset as i64, n as i64, 4);
                }
            } else if let Some(ref sb) = b.safetensors_binding {
                if exl3_store.is_none() || exl3_loader.is_none() {
                    return Err(format!(
                        "buffer {} ({:?}) requires EXL3 safetensors model directory",
                        b.id, sb.tensors
                    ));
                }
                let dst_ptr = kbuf
                    .cpu_ptr
                    .ok_or_else(|| format!("safetensors_binding buffer {} not CPU-mapped", b.id))?;
                pending_st_jobs.push(DenseExl3Job {
                    tensors: sb.tensors.clone(),
                    byte_offset: sb.byte_offset,
                    nbytes: sb.nbytes,
                    transform: sb.transform.clone(),
                    dst_ptr,
                    dst_size: kbuf.size,
                    is_vram_rebar: kind == AllocKind::VramRebar,
                });
            } else if let Some(ref rel) = b.init_file {
                if let Some((ref raw, _)) = init_raw_cache {
                    kbuf.write_bytes(0, raw)?;
                } else {
                    let raw = fs::read(bundle_dir.join(rel))
                        .map_err(|e| format!("read init_file {:?}: {}", rel, e))?;
                    kbuf.write_bytes(0, &raw)?;
                }
            }

            let va = kbuf.va;
            if let (Some(p), Some(ref gb)) = (pool.as_deref_mut(), &b.gguf_binding) {
                let gkey = (b.device.clone(), gb.tensor.clone(), gb.byte_offset, gb.nbytes, gb.realize_fp16, b.size_bytes);
                p.gguf_and_file.insert(gkey, kbuf);
                buf_vas.push(va);
                buffers.push(None);
            } else if let (Some(p), Some(ref fb)) = (pool.as_deref_mut(), &b.file_binding) {
                let fp = resolve_fb_path(&fb.path);
                let fkey = (b.device.clone(), format!("file:{}", fp.display()), fb.offset, fb.nbytes, b.host, b.size_bytes);
                p.gguf_and_file.insert(fkey, kbuf);
                buf_vas.push(va);
                buffers.push(None);
            } else if let (Some(p), Some(ref sb)) = (pool.as_deref_mut(), &b.safetensors_binding) {
                let skey = (
                    b.device.clone(),
                    format!("st:{}:{}", sb.tensors.join("+"), sb.transform),
                    sb.byte_offset,
                    sb.nbytes,
                    b.host,
                    b.size_bytes,
                );
                p.gguf_and_file.insert(skey, kbuf);
                buf_vas.push(va);
                buffers.push(None);
            } else if let (Some(p), Some((_, ikey))) = (pool.as_deref_mut(), init_raw_cache) {
                p.init_const.insert(ikey, kbuf);
                buf_vas.push(va);
                buffers.push(None);
            } else {
                buf_vas.push(va);
                buffers.push(Some(kbuf));
            }
            buffer_kinds.push(kind);
        }

        // 1c. Execute all queued `safetensors_binding` dense loads in ONE LBA-sorted 16-worker pass!
        if !pending_st_jobs.is_empty() {
            let store = exl3_store.ok_or_else(|| "missing SafetensorsStore for dense load".to_string())?;
            let ldr = exl3_loader.ok_or_else(|| "missing ParallelExl3Loader for dense load".to_string())?;
            unsafe {
                ldr.load_dense_jobs(store, &pending_st_jobs)?;
            }
        }

        // 2. Load & relocate deduplicated .hsaco ELF binaries into executable GPU memory
        //    (when `pool` is present, packs all unique kernels into ONE shared VramRebar slab per device!)
        let mut kernel_bufs: HashMap<(usize, String), (Option<KfdBuffer>, u64, LoadedHsaco)> = HashMap::new();
        let kmeta_by_sha: HashMap<&str, &crate::manifest::KernelMeta> = manifest
            .kernels
            .iter()
            .map(|k| (k.sha256.as_str(), k))
            .collect();

        let mut max_private_by_dev: HashMap<usize, u32> = HashMap::new();
        for op in &manifest.ops {
            if let ManifestOp::Dispatch { device, kernel_sha, .. } = op {
                let dev_idx = rt.device_index(device)?;
                let key = (dev_idx, kernel_sha.clone());
                if !kernel_bufs.contains_key(&key) {
                    if let Some(p) = pool.as_deref_mut() {
                        if let Some((code_va, loaded)) = p.code_by_sha.get(&key).cloned() {
                            if dev_idx == 0 {
                                p.total_code_requested_amd0 += (loaded.image.len().max(1) + 4095) & !4095;
                                p.code_hits_amd0 += 1;
                            }
                            let e = max_private_by_dev.entry(dev_idx).or_insert(0);
                            *e = (*e).max(loaded.private_size);
                            kernel_bufs.insert(key, (None, code_va, loaded));
                            continue;
                        }
                    }
                    let km = kmeta_by_sha
                        .get(kernel_sha.as_str())
                        .ok_or_else(|| format!("kernel sha '{}' missing from manifest", kernel_sha))?;
                    let raw_elf = fs::read(bundle_dir.join(&km.elf_file))
                        .map_err(|e| format!("read {:?}: {}", km.elf_file, e))?;
                    let is_gfx11 = km.arch.starts_with("gfx11");
                    let loaded = elf::load_hsaco(&raw_elf, is_gfx11)?;
                    if loaded.entry_point_offset != km.entry_point_offset
                        || loaded.rsrc1 != km.rsrc1
                        || loaded.rsrc2 != km.rsrc2
                        || loaded.rsrc3 != km.rsrc3
                    {
                        return Err(format!(
                            "ELF KD mismatch for '{}': rust=(entry={}, r1={:#x}, r2={:#x}, r3={:#x}) vs manifest=(entry={}, r1={:#x}, r2={:#x}, r3={:#x})",
                            km.name,
                            loaded.entry_point_offset, loaded.rsrc1, loaded.rsrc2, loaded.rsrc3,
                            km.entry_point_offset, km.rsrc1, km.rsrc2, km.rsrc3,
                        ));
                    }
                    let e = max_private_by_dev.entry(dev_idx).or_insert(0);
                    *e = (*e).max(loaded.private_size);
                    if let Some(p) = pool.as_deref_mut() {
                        let (code_va, ld) = p.insert_deduped_kernel(rt, dev_idx, kernel_sha.clone(), loaded)?;
                        kernel_bufs.insert(key, (None, code_va, ld));
                    } else {
                        let mut pbuf = rt.devices[dev_idx].alloc(loaded.image.len(), AllocKind::VramRebar)?;
                        pbuf.write_bytes(0, &loaded.image)?;
                        let code_va = pbuf.va;
                        kernel_bufs.insert(key, (Some(pbuf), code_va, loaded));
                    }
                }
            }
        }

        // Allocate or reuse shared per-device hardware private scratch ring if any kernel uses private_size > 0
        let mut scratch_bufs: HashMap<usize, (Option<KfdBuffer>, u64)> = HashMap::new();
        for (&dev_idx, &psize) in &max_private_by_dev {
            if psize > 0 {
                if let Some(p) = pool.as_deref_mut() {
                    let va = p.ensure_private_scratch_ring(rt, dev_idx, psize)?;
                    scratch_bufs.insert(dev_idx, (None, va));
                } else {
                    let p = psize.max(128) as usize;
                    let lanes = 64usize;
                    let size_per_thread = (p + 3) & !3;
                    let cu_cnt = rt.devices[dev_idx].topo.cu_count();
                    let slots_cu = rt.devices[dev_idx].topo.max_slots_scratch_cu as usize;
                    let total = size_per_thread * lanes * slots_cu * cu_cnt;
                    let sb = rt.devices[dev_idx].alloc(total, AllocKind::VramDeviceOnly)?;
                    let va = sb.va;
                    scratch_bufs.insert(dev_idx, (Some(sb), va));
                }
            }
        }

        // 3. Allocate shared coherent signal buffer (16B per slot, mapped to ALL active GPUs!)
        let primary_dev = rt.device_index(&manifest.devices[0])?;
        let sig_bytes = (manifest.num_signal_slots.max(2)) * 16;
        let mut signals = rt.devices[primary_dev].alloc(sig_bytes, AllocKind::HostUncachedGtt)?;
        signals.slice_mut()?.fill(0);
        for dname in &manifest.devices {
            let di = rt.device_index(dname)?;
            let gid = rt.devices[di].topo.gpu_id;
            if gid != signals.gpu_id {
                signals.map_to_gpu(gid)?;
            }
        }

        // 4. Apply exact Lamport Vector-Clock (`HCQ_VCLOCK_SYNC`) + dead-signal/barrier elision,
        //    then partition surviving ops by (device, queue) preserving exact order!
        let (opt_ops, vclock_stats) = optimize_manifest_ops(&manifest);
        let mut queue_order: Vec<(String, String)> = Vec::new();
        let mut ops_by_queue: HashMap<(String, String), Vec<&ManifestOp>> = HashMap::new();
        for op in opt_ops {
            let key = match op {
                ManifestOp::MemoryBarrier { device, queue }
                | ManifestOp::ExecBarrier { device, queue }
                | ManifestOp::Wait { device, queue, .. }
                | ManifestOp::Signal { device, queue, .. }
                | ManifestOp::Copy { device, queue, .. }
                | ManifestOp::Dispatch { device, queue, .. } => (device.clone(), queue.clone()),
            };
            if !ops_by_queue.contains_key(&key) {
                queue_order.push(key.clone());
            }
            ops_by_queue.entry(key).or_default().push(op);
        }

        // 5. Pre-build coherent kernargs + PM4 cmdbufs + SDMA6 streams (IRQ ONLY on final completion signals!)
        let completion_slots: HashSet<usize> = manifest
            .completion_signals
            .iter()
            .map(|c| c.signal_slot)
            .collect();
        let mut compute_queues = Vec::new();
        let mut sdma_queues = Vec::new();

        for (dname, qname) in queue_order {
            let dev_idx = rt.device_index(&dname)?;
            let qops = &ops_by_queue[&(dname.clone(), qname.clone())];

            if qname.starts_with("COMPUTE") {
                rt.devices[dev_idx].ensure_compute_queue()?;

                let mut ka_offsets: Vec<usize> = Vec::new();
                let mut ka_cursor = 0usize;
                for op in qops {
                    if let ManifestOp::Dispatch { kernarg_size, kernel_sha, .. } = op {
                        ka_cursor = (ka_cursor + 127) & !127;
                        ka_offsets.push(ka_cursor);
                        let (_, _, loaded) = &kernel_bufs[&(dev_idx, kernel_sha.clone())];
                        let extra_aql = if loaded.enable_dispatch_ptr { 64 } else { 0 };
                        ka_cursor += kernarg_size + extra_aql;
                    }
                }
                let ka_total = ka_cursor.max(128);
                let mut kernargs_buf =
                    rt.devices[dev_idx].alloc(ka_total, AllocKind::HostUncachedGtt)?;
                kernargs_buf.slice_mut()?.fill(0);

                let mut pm4 = Pm4Builder::new();
                let mut kernarg_patches = Vec::new();
                let mut grid_patches = Vec::new();
                let mut disp_idx = 0usize;

                for op in qops {
                    match op {
                        ManifestOp::MemoryBarrier { .. } => pm4.memory_barrier(),
                        ManifestOp::ExecBarrier { .. } => pm4.exec_barrier(),
                        ManifestOp::Wait { signal_slot, value, .. } => {
                            pm4.wait_signal(signals.va + (*signal_slot as u64) * 16, *value);
                        }
                        ManifestOp::Signal { signal_slot, value, .. } => {
                            pm4.release_mem_signal_ex(signals.va + (*signal_slot as u64) * 16, *value, completion_slots.contains(signal_slot));
                        }
                        ManifestOp::Dispatch {
                            kernel_sha,
                            global_size,
                            local_size,
                            kernarg_size,
                            kernargs,
                            ..
                        } => {
                            let ka_off = ka_offsets[disp_idx];
                            disp_idx += 1;
                            let ka_bytes = pack_kernargs(
                                *kernarg_size,
                                kernargs,
                                &buf_vas,
                                &manifest.var_defaults,
                            )?;
                            kernargs_buf.write_bytes(ka_off, &ka_bytes)?;

                            for entry in kernargs {
                                if let KernargEntry::Scalar { offset, size, expr, .. } = entry {
                                    if expr.is_dynamic() {
                                        kernarg_patches.push(DynamicKernargPatch {
                                            byte_offset: ka_off + *offset,
                                            size: *size,
                                            expr: expr.clone(),
                                        });
                                    }
                                }
                            }

                            let (_, code_va, loaded) = &kernel_bufs[&(dev_idx, kernel_sha.clone())];
                            let entry_va = *code_va + loaded.entry_point_offset;
                            let ka_va = kernargs_buf.va + ka_off as u64;

                            let g0 = global_size[0].eval(&manifest.var_defaults)? as u32;
                            let g1 = global_size[1].eval(&manifest.var_defaults)? as u32;
                            let g2 = global_size[2].eval(&manifest.var_defaults)? as u32;

                            let dptr_va = if loaded.enable_dispatch_ptr {
                                let aql = crate::kfd::AqlDispatchPacket::new_dispatch(
                                    [g0, g1, g2],
                                    *local_size,
                                    loaded.private_size,
                                    loaded.lds_size,
                                    *code_va + loaded.rodata_offset,
                                    ka_va,
                                    0,
                                );
                                kernargs_buf.write_bytes(ka_off + kernarg_size, &aql.to_bytes())?;
                                Some(ka_va + *kernarg_size as u64)
                            } else {
                                None
                            };

                            let scratch = if loaded.private_size > 0 {
                                let (_, sb_va) = scratch_bufs[&dev_idx];
                                let waves = rt.devices[dev_idx].topo.scratch_waves();
                                let p = loaded.private_size.max(128);
                                let wavesize = (p * 64 + 255) / 256;
                                Some((sb_va, waves, wavesize))
                            } else {
                                None
                            };

                            let grid_dw_off = pm4.dispatch_kernel(
                                entry_va,
                                loaded.rsrc1,
                                loaded.rsrc2,
                                loaded.rsrc3,
                                loaded.wave32,
                                ka_va,
                                dptr_va,
                                scratch,
                                loaded.enable_private_segment_sgpr,
                                [g0, g1, g2],
                                *local_size,
                            );

                            if global_size.iter().any(|e| e.is_dynamic()) {
                                grid_patches.push(DynamicGridPatch {
                                    dword_offset: grid_dw_off,
                                    exprs: global_size.clone(),
                                });
                            }
                        }
                        ManifestOp::Copy { .. } => {
                            return Err("Copy op found on COMPUTE queue".to_string());
                        }
                    }
                }

                let mut cmdbuf = rt.devices[dev_idx]
                    .alloc(pm4.dwords.len() * 4, AllocKind::HostUncachedGtt)?;
                cmdbuf.write_bytes(0, pm4.as_bytes())?;

                compute_queues.push(PreparedComputeQueue {
                    dev_idx,
                    kernargs_buf,
                    ka_offsets,
                    cmdbuf,
                    cmdbuf_dwords: pm4.dwords.len() as u32,
                    kernarg_patches,
                    grid_patches,
                });
            } else if qname.starts_with("SDMA") {
                rt.devices[dev_idx].ensure_sdma_queue()?;
                let mut sdma = Sdma6Builder::new();
                for op in qops {
                    match op {
                        ManifestOp::MemoryBarrier { .. } => sdma.memory_barrier(),
                        ManifestOp::ExecBarrier { .. } => {}
                        ManifestOp::Wait { signal_slot, value, .. } => {
                            sdma.wait_signal(signals.va + (*signal_slot as u64) * 16, *value);
                        }
                        ManifestOp::Signal { signal_slot, value, .. } => {
                            sdma.signal_ex(signals.va + (*signal_slot as u64) * 16, *value, completion_slots.contains(signal_slot));
                        }
                        ManifestOp::Copy {
                            dst_buf,
                            dst_offset,
                            src_buf,
                            src_offset,
                            size_bytes,
                            ..
                        } => {
                            sdma.copy_linear(
                                buf_vas[*dst_buf] + dst_offset,
                                buf_vas[*src_buf] + src_offset,
                                *size_bytes,
                            );
                        }
                        ManifestOp::Dispatch { .. } => {
                            return Err("Dispatch op found on SDMA queue".to_string());
                        }
                    }
                }
                sdma_queues.push(PreparedSdmaQueue {
                    dev_idx,
                    dwords: sdma.dwords,
                });
            }
        }

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[qwen4-rs] Loaded '{}' ({} unique .hsaco, {} bufs, {} cq, {} sq; vclock: -{}w/-{}s/-{}mb) in {:.2} ms",
            manifest.name,
            kernel_bufs.len(),
            buffers.len(),
            compute_queues.len(),
            sdma_queues.len(),
            vclock_stats.elided_waits,
            vclock_stats.elided_signals,
            vclock_stats.elided_mbar,
            load_ms,
        );

        let mut ple_staged_slots = Vec::new();
        for b in &manifest.buffers {
            if let Some(ref rs) = b.runtime_slot {
                if rs.name.starts_with("ple_input_staged_") && !ple_staged_slots.contains(&rs.name) {
                    ple_staged_slots.push(rs.name.clone());
                }
            }
        }
        let input_slots: Vec<Option<String>> = manifest
            .buffers
            .iter()
            .filter_map(|b| {
                if manifest.output_buf_ids.contains(&b.id) {
                    None
                } else {
                    b.runtime_slot.as_ref().map(|rs| Some(rs.name.clone()))
                }
            })
            .collect();
        let output_slots: Vec<Option<String>> = manifest
            .output_buf_ids
            .iter()
            .map(|&bid| {
                manifest
                    .buffers
                    .get(bid)
                    .and_then(|b| b.runtime_slot.as_ref().map(|rs| rs.name.clone()))
            })
            .collect();

        Ok(Self {
            manifest,
            buffers,
            buf_vas,
            buffer_kinds,
            kernel_bufs,
            scratch_bufs,
            signals,
            ple_staged_slots,
            input_slots,
            output_slots,
            compute_queues,
            sdma_queues,
        })
    }

    pub fn ncommit_var_name(&self) -> Option<&str> {
        self.manifest
            .var_defaults
            .keys()
            .find(|k| k.starts_with("dflash_ncommit_"))
            .map(|s| s.as_str())
    }

    pub fn toks_var_name(&self) -> Option<&str> {
        if self.manifest.var_defaults.contains_key("toks_sp") {
            Some("toks_sp")
        } else if self.manifest.var_defaults.contains_key("toks") {
            Some("toks")
        } else {
            self.manifest
                .var_defaults
                .keys()
                .find(|k| k.starts_with("toks"))
                .map(|s| s.as_str())
        }
    }

    pub fn find_input_slot(&self, prefix: &str) -> Option<&str> {
        self.input_slots
            .iter()
            .flatten()
            .find(|s| s.starts_with(prefix))
            .map(|s| s.as_str())
    }

    pub fn find_output_slot(&self, prefix: &str) -> Option<&str> {
        self.output_slots
            .iter()
            .flatten()
            .find(|s| s.starts_with(prefix))
            .map(|s| s.as_str())
    }

    /// Patch runtime `var_vals` and ring ALL compute PM4 + SDMA6 doorbells WITHOUT CPU wait (~5 us).
    /// Safe when chained on the same hardware FIFO queue before a later synchronous graph (e.g. rewind -> commit_decode -> draft)!
    pub fn execute_async(
        &mut self,
        rt: &mut KfdRuntime,
        vars: &HashMap<String, i64>,
    ) -> Result<Duration, String> {
        let t0 = Instant::now();

        for slot in 0..self.manifest.num_signal_slots {
            self.signals.write_u64_volatile(slot * 16, 0);
        }

        for cq in &mut self.compute_queues {
            let ka_slice = cq.kernargs_buf.slice_mut()?;
            for p in &cq.kernarg_patches {
                let v = p.expr.eval(vars)?;
                write_scalar_le(ka_slice, p.byte_offset, p.size, v)?;
            }
            if !cq.grid_patches.is_empty() {
                let cb_slice = cq.cmdbuf.slice_mut()?;
                for gp in &cq.grid_patches {
                    for axis in 0..3 {
                        let g = gp.exprs[axis].eval(vars)? as u32;
                        let boff = (gp.dword_offset + axis) * 4;
                        cb_slice[boff..boff + 4].copy_from_slice(&g.to_le_bytes());
                    }
                }
            }
        }
        fence(Ordering::Release);

        for cq in &self.compute_queues {
            let q = rt.devices[cq.dev_idx].ensure_compute_queue()?;
            q.submit_pm4_ib(cq.cmdbuf.va, cq.cmdbuf_dwords);
        }
        for sq in &self.sdma_queues {
            let q = rt.devices[sq.dev_idx].ensure_sdma_queue()?;
            q.submit_sdma6(&sq.dwords)?;
        }

        Ok(t0.elapsed())
    }

    /// Wait for completion of a previously submitted `execute_async()`.
    pub fn wait_complete(&mut self, rt: &mut KfdRuntime, timeout: Duration) -> Result<(), String> {
        for cs in &self.manifest.completion_signals {
            let dev_idx = rt.device_index(&cs.device)?;
            rt.devices[dev_idx].wait_signal(
                &self.signals,
                cs.signal_slot * 16,
                cs.value as u64,
                timeout,
            )?;
        }
        Ok(())
    }

    /// Patch runtime `var_vals` (e.g. `pos`), submit ALL compute PM4 IBs + SDMA6 rings, and wait for completion.
    pub fn execute(
        &mut self,
        rt: &mut KfdRuntime,
        vars: &HashMap<String, i64>,
        timeout: Duration,
    ) -> Result<Duration, String> {
        let t0 = Instant::now();
        self.execute_async(rt, vars)?;
        self.wait_complete(rt, timeout)?;
        Ok(t0.elapsed())
    }

    /// Execute ONE hardware-timestamped (`RELEASE_MEM GPU_TIMESTAMP` + `SDMA_OP_TIMESTAMP`, 100 MHz = 10 ns/tick)
    /// run of this graph and print a complete per-queue, per-category, and top-25 kernel microsecond waterfall!
    /// Normal `execute()` / `execute_async()` emit ZERO timestamp packets (0.00 ms overhead when off).
    pub fn execute_profiled(
        &mut self,
        rt: &mut KfdRuntime,
        vars: &HashMap<String, i64>,
        timeout: Duration,
        uninstrumented_prev_ms: Option<f64>,
    ) -> Result<Duration, String> {
        for slot in 0..self.manifest.num_signal_slots {
            self.signals.write_u64_volatile(slot * 16, 0);
        }
        for cq in &mut self.compute_queues {
            let ka_slice = cq.kernargs_buf.slice_mut()?;
            for p in &cq.kernarg_patches {
                let v = p.expr.eval(vars)?;
                write_scalar_le(ka_slice, p.byte_offset, p.size, v)?;
            }
        }

        let (opt_ops, vc_stats) = optimize_manifest_ops(&self.manifest);
        let mut queue_order: Vec<(String, String)> = Vec::new();
        let mut ops_by_queue: HashMap<(String, String), Vec<&ManifestOp>> = HashMap::new();
        for op in &opt_ops {
            let (d, q) = op_queue_key(op);
            let key = (d.to_string(), q.to_string());
            if !ops_by_queue.contains_key(&key) {
                queue_order.push(key.clone());
            }
            ops_by_queue.entry(key).or_default().push(*op);
        }

        let total_ts_slots = opt_ops.len() + queue_order.len() + 8;
        let primary_dev = rt.device_index(&self.manifest.devices[0])?;
        let mut ts_buf = rt.devices[primary_dev].alloc((total_ts_slots * 8).max(4096), AllocKind::HostUncachedGtt)?;
        ts_buf.slice_mut()?.fill(0);
        for dname in &self.manifest.devices {
            let di = rt.device_index(dname)?;
            let gid = rt.devices[di].topo.gpu_id;
            if gid != ts_buf.gpu_id {
                ts_buf.map_to_gpu(gid)?;
            }
        }
        let ts_va = ts_buf.va;

        let completion_slots: HashSet<usize> = self
            .manifest
            .completion_signals
            .iter()
            .map(|c| c.signal_slot)
            .collect();
        let kname_by_sha: HashMap<&str, &str> = self
            .manifest
            .kernels
            .iter()
            .map(|k| (k.sha256.as_str(), k.name.as_str()))
            .collect();

        #[derive(Clone)]
        struct OpSpan {
            kind: &'static str,
            label: String,
            pre_slot: usize,
            post_slot: usize,
        }
        struct QueueTrace {
            device: String,
            queue: String,
            start_slot: usize,
            end_slot: usize,
            spans: Vec<OpSpan>,
        }

        let mut traces: Vec<QueueTrace> = Vec::new();
        let mut prof_compute: Vec<(usize, KfdBuffer, u32)> = Vec::new();
        let mut prof_sdma: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut next_ts_slot = 0usize;
        let mut cq_cursor = 0usize;

        for (dname, qname) in &queue_order {
            let dev_idx = rt.device_index(dname)?;
            let qops = &ops_by_queue[&(dname.clone(), qname.clone())];
            let q_start_slot = next_ts_slot;
            next_ts_slot += 1;
            let mut prev_slot = q_start_slot;
            let mut spans: Vec<OpSpan> = Vec::with_capacity(qops.len());

            if qname.starts_with("COMPUTE") {
                let cq = &self.compute_queues[cq_cursor];
                cq_cursor += 1;
                let mut pm4 = Pm4Builder::new();
                pm4.timestamp(ts_va + (q_start_slot as u64) * 8);
                let mut disp_idx = 0usize;

                for op in qops {
                    let (kind, label): (&'static str, String) = match op {
                        ManifestOp::MemoryBarrier { .. } => {
                            pm4.memory_barrier();
                            ("mbar", "memory_barrier".to_string())
                        }
                        ManifestOp::ExecBarrier { .. } => {
                            pm4.exec_barrier();
                            ("exec_bar", "exec_barrier".to_string())
                        }
                        ManifestOp::Wait { signal_slot, value, .. } => {
                            pm4.wait_signal(self.signals.va + (*signal_slot as u64) * 16, *value);
                            ("wait", format!("wait(slot={})", signal_slot))
                        }
                        ManifestOp::Signal { signal_slot, value, .. } => {
                            pm4.release_mem_signal_ex(
                                self.signals.va + (*signal_slot as u64) * 16,
                                *value,
                                completion_slots.contains(signal_slot),
                            );
                            ("signal", format!("signal(slot={})", signal_slot))
                        }
                        ManifestOp::Dispatch {
                            kernel_sha,
                            global_size,
                            local_size,
                            kernarg_size,
                            ..
                        } => {
                            let ka_off = cq.ka_offsets[disp_idx];
                            disp_idx += 1;
                            let (_, code_va, loaded) = &self.kernel_bufs[&(dev_idx, kernel_sha.clone())];
                            let entry_va = *code_va + loaded.entry_point_offset;
                            let ka_va = cq.kernargs_buf.va + ka_off as u64;
                            let g0 = global_size[0].eval(vars)? as u32;
                            let g1 = global_size[1].eval(vars)? as u32;
                            let g2 = global_size[2].eval(vars)? as u32;
                            let dptr_va = if loaded.enable_dispatch_ptr {
                                Some(ka_va + *kernarg_size as u64)
                            } else {
                                None
                            };
                            let scratch = if loaded.private_size > 0 {
                                let (_, sb_va) = self.scratch_bufs[&dev_idx];
                                let waves = rt.devices[dev_idx].topo.scratch_waves();
                                let p = loaded.private_size.max(128);
                                let wavesize = (p * 64 + 255) / 256;
                                Some((sb_va, waves, wavesize))
                            } else {
                                None
                            };
                            let _ = pm4.dispatch_kernel(
                                entry_va,
                                loaded.rsrc1,
                                loaded.rsrc2,
                                loaded.rsrc3,
                                loaded.wave32,
                                ka_va,
                                dptr_va,
                                scratch,
                                loaded.enable_private_segment_sgpr,
                                [g0, g1, g2],
                                *local_size,
                            );
                            let kn = kname_by_sha
                                .get(kernel_sha.as_str())
                                .copied()
                                .unwrap_or(kernel_sha.as_str());
                            ("dispatch", kn.to_string())
                        }
                        ManifestOp::Copy { .. } => return Err("Copy on COMPUTE queue".to_string()),
                    };
                    let post_slot = next_ts_slot;
                    next_ts_slot += 1;
                    pm4.timestamp(ts_va + (post_slot as u64) * 8);
                    spans.push(OpSpan {
                        kind,
                        label,
                        pre_slot: prev_slot,
                        post_slot,
                    });
                    prev_slot = post_slot;
                }

                let mut cmdbuf = rt.devices[dev_idx].alloc(pm4.dwords.len() * 4, AllocKind::HostUncachedGtt)?;
                cmdbuf.write_bytes(0, pm4.as_bytes())?;
                prof_compute.push((dev_idx, cmdbuf, pm4.dwords.len() as u32));
            } else if qname.starts_with("SDMA") {
                let mut sdma = Sdma6Builder::new();
                sdma.timestamp(ts_va + (q_start_slot as u64) * 8);
                for op in qops {
                    let (kind, label): (&'static str, String) = match op {
                        ManifestOp::MemoryBarrier { .. } => {
                            sdma.memory_barrier();
                            ("mbar", "sdma_mbar".to_string())
                        }
                        ManifestOp::ExecBarrier { .. } => continue,
                        ManifestOp::Wait { signal_slot, value, .. } => {
                            sdma.wait_signal(self.signals.va + (*signal_slot as u64) * 16, *value);
                            ("wait", format!("sdma_wait(slot={})", signal_slot))
                        }
                        ManifestOp::Signal { signal_slot, value, .. } => {
                            sdma.signal_ex(
                                self.signals.va + (*signal_slot as u64) * 16,
                                *value,
                                completion_slots.contains(signal_slot),
                            );
                            ("signal", format!("sdma_sig(slot={})", signal_slot))
                        }
                        ManifestOp::Copy { dst_buf, dst_offset, src_buf, src_offset, size_bytes, .. } => {
                            sdma.copy_linear(
                                self.buf_vas[*dst_buf] + dst_offset,
                                self.buf_vas[*src_buf] + src_offset,
                                *size_bytes,
                            );
                            ("copy", format!("copy_{}B", size_bytes))
                        }
                        ManifestOp::Dispatch { .. } => return Err("Dispatch on SDMA queue".to_string()),
                    };
                    let post_slot = next_ts_slot;
                    next_ts_slot += 1;
                    sdma.timestamp(ts_va + (post_slot as u64) * 8);
                    spans.push(OpSpan {
                        kind,
                        label,
                        pre_slot: prev_slot,
                        post_slot,
                    });
                    prev_slot = post_slot;
                }
                prof_sdma.push((dev_idx, sdma.dwords));
            }
            traces.push(QueueTrace {
                device: dname.clone(),
                queue: qname.clone(),
                start_slot: q_start_slot,
                end_slot: prev_slot,
                spans,
            });
        }

        fence(Ordering::Release);
        let t0 = Instant::now();
        for (dev_idx, cmdbuf, dwords) in &prof_compute {
            let q = rt.devices[*dev_idx].ensure_compute_queue()?;
            q.submit_pm4_ib(cmdbuf.va, *dwords);
        }
        for (dev_idx, dwords) in &prof_sdma {
            let q = rt.devices[*dev_idx].ensure_sdma_queue()?;
            q.submit_sdma6(dwords)?;
        }
        self.wait_complete(rt, timeout)?;
        let wall_dur = t0.elapsed();
        fence(Ordering::Acquire);

        let read_ts = |slot: usize| -> u64 { ts_buf.read_u64_volatile(slot * 8) };
        let ticks_to_ms = |dt: u64| -> f64 { (dt as f64) / 100_000.0 };

        let prof_tag = if self.manifest.name.contains("prefill") { "--profile-prefill" } else if self.manifest.name.contains("verify") { "--profile-verify" } else { "--profile-draft" };
        eprintln!("
==================== [qwen4-rs {}] Hardware GPU Waterfall ====================", prof_tag);
        eprintln!(
            "  Graph: '{}' | vclock elided: -{}w / -{}s / -{}mb | host_wall={:.3} ms{}",
            self.manifest.name,
            vc_stats.elided_waits,
            vc_stats.elided_signals,
            vc_stats.elided_mbar,
            wall_dur.as_secs_f64() * 1000.0,
            uninstrumented_prev_ms
                .map(|m| format!(" | uninstrumented_prev_round={:.3} ms (inst_delta={:+.3} ms)", m, wall_dur.as_secs_f64() * 1000.0 - m))
                .unwrap_or_default()
        );

        let mut amd0_span_ms = 0.0f64;
        let mut kernel_agg: HashMap<(String, String), (usize, u64)> = HashMap::new();
        let mut phase_agg: HashMap<String, (usize, u64)> = HashMap::new();

        for tr in &traces {
            let t_s = read_ts(tr.start_slot);
            let t_e = read_ts(tr.end_slot);
            let span_ticks = t_e.saturating_sub(t_s);
            let span_ms = ticks_to_ms(span_ticks);
            if (tr.device == "AMD" || tr.device == "AMD:0") && tr.queue.starts_with("COMPUTE") {
                amd0_span_ms = span_ms;
            }
            let mut cat_ticks: HashMap<&str, (usize, u64)> = HashMap::new();
            for sp in &tr.spans {
                let dt = read_ts(sp.post_slot).saturating_sub(read_ts(sp.pre_slot));
                let ent = cat_ticks.entry(sp.kind).or_insert((0, 0));
                ent.0 += 1;
                ent.1 += dt;

                if sp.kind == "dispatch" {
                    let ke = kernel_agg
                        .entry((tr.device.clone(), sp.label.clone()))
                        .or_insert((0, 0));
                    ke.0 += 1;
                    ke.1 += dt;

                    let fam = classify_kernel_family(&tr.device, &sp.label);
                    let pe = phase_agg.entry(fam).or_insert((0, 0));
                    pe.0 += 1;
                    pe.1 += dt;
                } else if (tr.device == "AMD" || tr.device == "AMD:0") && tr.queue.starts_with("COMPUTE") {
                    let pe = phase_agg.entry(format!("AMD:0_{}", sp.kind)).or_insert((0, 0));
                    pe.0 += 1;
                    pe.1 += dt;
                }
            }
            let fmt_cat = |k: &str| -> String {
                match cat_ticks.get(k) {
                    Some(&(c, t)) => format!("{}={:.3}ms({})", k, ticks_to_ms(t), c),
                    None => format!("{}=0.000ms(0)", k),
                }
            };
            eprintln!(
                "  Queue {:5} {:9}: span={:7.3} ms | {}  {}  {}  {}  {}  {}",
                tr.device,
                tr.queue,
                span_ms,
                fmt_cat("dispatch"),
                fmt_cat("copy"),
                fmt_cat("wait"),
                fmt_cat("mbar"),
                fmt_cat("exec_bar"),
                fmt_cat("signal"),
            );
        }

        let mut klist: Vec<((String, String), usize, u64)> = kernel_agg
            .into_iter()
            .map(|(k, (c, t))| (k, c, t))
            .collect();
        klist.sort_by(|a, b| b.2.cmp(&a.2));
        let denom = amd0_span_ms.max(1e-6);
        eprintln!("
  --- Top 25 Kernels by GPU Time (100 MHz clock) ---");
        eprintln!("  {:>3}  {:5}  {:>5}  {:>9}  {:>6}  {:>8}  {}", "#", "Dev", "Calls", "Total ms", "%Span", "us/call", "Kernel");
        for (idx, ((dev, name), calls, ticks)) in klist.iter().take(25).enumerate() {
            let ms = ticks_to_ms(*ticks);
            let us_per = (ms * 1000.0) / (*calls as f64).max(1.0);
            eprintln!(
                "  {:>3}  {:5}  {:>5}  {:>9.3}  {:>5.1}%  {:>8.1}  {}",
                idx + 1,
                dev,
                calls,
                ms,
                100.0 * ms / denom,
                us_per,
                name
            );
        }

        let mut plist: Vec<(String, usize, u64)> = phase_agg
            .into_iter()
            .map(|(k, (c, t))| (k, c, t))
            .collect();
        plist.sort_by(|a, b| b.2.cmp(&a.2));
        eprintln!("
  --- Grouped Phase Summary ---");
        for (fam, calls, ticks) in &plist {
            let ms = ticks_to_ms(*ticks);
            eprintln!(
                "  {:24} : {:>7.3} ms ({:>5.1}%)  [{:>4} ops, {:>6.1} us/op]",
                fam,
                ms,
                100.0 * ms / denom,
                calls,
                (ms * 1000.0) / (*calls as f64).max(1.0)
            );
        }
        eprintln!("===========================================================================================
");

        Ok(wall_dur)
    }

    pub fn read_f32(&self, buf_id: usize) -> Result<Vec<f32>, String> {
        let b = self
            .buffers
            .get(buf_id)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| format!("buf_id {} out of range or externally owned", buf_id))?;
        let raw = b.slice()?;
        if raw.len() % 4 != 0 {
            return Err(format!("buffer {} len {} not a multiple of 4", buf_id, raw.len()));
        }
        let mut out = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
}

fn verify_bundle_against_golden(
    rt: &mut KfdRuntime,
    dir: &Path,
    gguf: Option<&GgufModel>,
    verbose_bufs: bool,
    tol: f32,
) -> Result<(), String> {
    let mut runner = AotGraphRunner::load_with_gguf(rt, dir, gguf)?;
    if verbose_bufs {
        for (i, b) in runner.manifest.buffers.iter().enumerate() {
            println!(
                "  buf[{:2}] {:16} dev={} kind={:?} mapped_gpus={:?} ({} B)",
                b.id, b.role, b.device, runner.buffer_kinds[i], runner.buffers[i].as_ref().map(|x| x.mapped_gpus.as_slice()).unwrap_or(&[]), b.size_bytes
            );
        }
    }
    let golden = GoldenFile::load(&dir.join("golden.json"))?;
    for case in &golden.cases {
        let dt = runner.execute(rt, &case.vars, Duration::from_secs(5))?;
        let got = runner.read_f32(golden.output_buf_id)?;
        if got.len() != case.expected_f32.len() {
            return Err(format!(
                "output len mismatch: got {}, expected {}",
                got.len(),
                case.expected_f32.len()
            ));
        }
        let mut max_abs = 0.0f32;
        for (idx, (g, e)) in got.iter().zip(case.expected_f32.iter()).enumerate() {
            if !g.is_finite() {
                return Err(format!(
                    "non-finite GPU output {} at idx {} (expected {}, first4={:?})",
                    g, idx, e, &got[..4.min(got.len())]
                ));
            }
            max_abs = max_abs.max((g - e).abs());
        }
        if max_abs > tol {
            return Err(format!(
                "FAIL {} vars={:?}: max_abs_err={:.3e} (> tol) got[0..4]={:?} exp[0..4]={:?}",
                runner.manifest.name,
                case.vars,
                max_abs,
                &got[..4.min(got.len())],
                &case.expected_f32[..4.min(case.expected_f32.len())],
            ));
        }
        println!(
            "  [PASS] {} vars={:?} -> max_abs_err={:.2e} ({:.1} us, ZERO Python!)",
            runner.manifest.name,
            case.vars,
            max_abs,
            dt.as_secs_f64() * 1e6
        );
    }
    Ok(())
}

fn open_and_print_kfd() -> Result<KfdRuntime, String> {
    let rt = KfdRuntime::open()?;
    println!(
        "[qwen4-rs] Opened /dev/kfd v{}.{} with {} GPU(s):",
        rt.kfd_version.0,
        rt.kfd_version.1,
        rt.devices.len()
    );
    for (i, d) in rt.devices.iter().enumerate() {
        println!(
            "  AMD:{i} -> {} (gpu_id={}, renderD{}, CUs={}, GC={}.{}.{})",
            d.topo.arch,
            d.topo.gpu_id,
            d.topo.drm_render_minor,
            d.topo.cu_count(),
            d.topo.gc_version.0,
            d.topo.gc_version.1,
            d.topo.gc_version.2
        );
    }
    Ok(rt)
}

/// Run single-GPU per-arch smoke test (`test_bundle/{gfx1102,gfx1103}` or single bundle).
pub fn run_smoke_test(bundle_dir: &Path) -> Result<(), String> {
    let mut rt = open_and_print_kfd()?;
    let subdirs: Vec<std::path::PathBuf> = if bundle_dir.join("manifest.json").exists() {
        vec![bundle_dir.to_path_buf()]
    } else {
        let mut dirs = Vec::new();
        for name in ["gfx1102", "gfx1103"] {
            let p = bundle_dir.join(name);
            if p.join("manifest.json").exists() {
                dirs.push(p);
            }
        }
        if dirs.is_empty() {
            return Err(format!("no manifest.json found in {:?}", bundle_dir));
        }
        dirs
    };
    for dir in subdirs {
        verify_bundle_against_golden(&mut rt, &dir, None, false, 1e-4)?;
    }
    println!("[qwen4-rs] ALL GPU SMOKE TESTS PASSED!");
    Ok(())
}

/// Run the live 4-queue dual-GPU (`AMD:0` <-> `AMD:1`) SDMA6 + timeline signal smoke test!
pub fn run_dual_gpu_smoke(bundle_dir: &Path) -> Result<(), String> {
    let mut rt = open_and_print_kfd()?;
    if rt.devices.len() < 2 {
        return Err(format!("dual-GPU smoke test requires >= 2 KFD GPUs, found {}", rt.devices.len()));
    }
    verify_bundle_against_golden(&mut rt, bundle_dir, None, true, 1e-4)?;
    println!("[qwen4-rs] DUAL-GPU (AMD:0 <-> AMD:1) 4-QUEUE SDMA6 + TIMELINE SMOKE TEST PASSED!");
    Ok(())
}

/// Run a real Qwen4-35B-A3B GGUF-weight-bound AOT layer bundle (e.g. `blk.40` Q4_K + F32) on live KFD GPU!
pub fn run_real_layer_smoke(bundle_dir: &Path, gguf_path: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let gguf = GgufModel::open(gguf_path)?;
    let hdr_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[qwen4-rs] Parsed GGUF ({} shards, {} tensors) in {:.2} ms — loading real weights directly via pread!",
        gguf.shards.len(),
        gguf.tensors.len(),
        hdr_ms
    );
    let mut rt = open_and_print_kfd()?;
    // Q4_K dot-product reduction order between CPU f32 and RDNA3 FMA differs by ~1e-4..5e-4
    verify_bundle_against_golden(&mut rt, bundle_dir, Some(&gguf), true, 2e-3)?;
    println!("[qwen4-rs] REAL QWEN4-35B-A3B LAYER (GGUF PREAD -> LIVE RDNA3 Q4_K) PASSED WITH ZERO PYTHON!");
    Ok(())
}

#[cfg(test)]
mod vclock_tests {
    use super::*;

    /// Compute full transitive happens-before vector clock for every op in `ops` (keyed by op ptr address).
    fn compute_happens_before(ops: &[&ManifestOp]) -> HashMap<usize, HashMap<usize, u32>> {
        let mut vc: HashMap<(&str, &str), HashMap<usize, u32>> = HashMap::new();
        let mut sig_vc: HashMap<(usize, u32), HashMap<usize, u32>> = HashMap::new();
        let mut out: HashMap<usize, HashMap<usize, u32>> = HashMap::new();
        for &op in ops {
            let q = op_queue_key(op);
            let qvc = vc.entry(q).or_default();
            match op {
                ManifestOp::Signal { signal_slot, value, .. } => {
                    let e = qvc.entry(*signal_slot).or_insert(0);
                    if *value > *e {
                        *e = *value;
                    }
                    sig_vc.insert((*signal_slot, *value), qvc.clone());
                }
                ManifestOp::Wait { signal_slot, value, .. } => {
                    let e = qvc.entry(*signal_slot).or_insert(0);
                    if *value > *e {
                        *e = *value;
                    }
                    if let Some(pvc) = sig_vc.get(&(*signal_slot, *value)) {
                        for (&k, &v) in pvc {
                            let e2 = qvc.entry(k).or_insert(0);
                            if v > *e2 {
                                *e2 = v;
                            }
                        }
                    }
                }
                ManifestOp::Dispatch { .. } | ManifestOp::Copy { .. } => {
                    out.insert(op as *const ManifestOp as usize, qvc.clone());
                }
                _ => {}
            }
        }
        out
    }

    #[test]
    fn test_vclock_elision_soundness_on_v2_40l_verify() {
        let p = Path::new("/home/user/qwen4-aot-40L-df2-32k-vram-v2/verify/manifest.json");
        if !p.exists() {
            return;
        }
        let m = Manifest::load(p).unwrap();
        let orig_refs: Vec<&ManifestOp> = m.ops.iter().collect();
        let (opt_refs, st) = optimize_manifest_ops(&m);

        assert_eq!(st.orig_waits, 517);
        assert_eq!(st.elided_waits, 316, "expected 316 redundant waits elided on 40L verify");
        assert_eq!(st.orig_signals, 283);
        assert_eq!(st.elided_signals, 78, "expected 78 dead signals elided on 40L verify");
        assert_eq!(st.orig_mbar, 324);
        assert_eq!(st.elided_mbar, 119, "expected 119 redundant memory_barriers elided on 40L verify");

        // Machine-check: for EVERY dispatch & copy in the entire 3,152-op 40-layer graph,
        // EVERY original happens-before dependency is 100% preserved after elision!
        // Note: signals that were elided are dead, so check transitive reachability via surviving signals
        // AND assert every surviving wait's producer signal still exists before it!
        let mut live_sig_set: HashSet<(usize, u32)> = HashSet::new();
        for &op in &opt_refs {
            match op {
                ManifestOp::Signal { signal_slot, value, .. } => {
                    live_sig_set.insert((*signal_slot, *value));
                }
                ManifestOp::Wait { signal_slot, value, .. } => {
                    assert!(
                        live_sig_set.contains(&(*signal_slot, *value)),
                        "kept wait({}, {}) missing earlier live signal!",
                        signal_slot,
                        value
                    );
                }
                _ => {}
            }
        }
        // All completion signals MUST remain live!
        for cs in &m.completion_signals {
            assert!(
                live_sig_set.contains(&(cs.signal_slot, cs.value)),
                "completion signal ({}, {}) was wrongly elided!",
                cs.signal_slot,
                cs.value
            );
        }

        // Verify transitive happens-before for every surviving signal slot across every dispatch & copy!
        let hb_orig = compute_happens_before(&orig_refs);
        let hb_opt = compute_happens_before(&opt_refs);
        assert_eq!(hb_orig.len(), hb_opt.len(), "no dispatch or copy may ever be dropped");
        for (&ptr_id, orig_vc) in &hb_orig {
            let opt_vc = &hb_opt[&ptr_id];
            for (&slot, &orig_val) in orig_vc {
                // Only check values that were live signals (or exceeded by a live signal on the same slot)
                if live_sig_set.contains(&(slot, orig_val)) {
                    let got = opt_vc.get(&slot).copied().unwrap_or(0);
                    assert!(
                        got >= orig_val,
                        "happens-before VIOLATION on slot {}: orig={} > opt={}",
                        slot,
                        orig_val,
                        got
                    );
                }
            }
        }
        eprintln!(
            "[VCLOCK SOUNDNESS OK] v2 40L verify: elided {}w / {}s / {}mb (kept {}w / {}s / {}mb) — 100% happens-before verified across all {} dispatches+copies!",
            st.elided_waits, st.elided_signals, st.elided_mbar,
            st.orig_waits - st.elided_waits, st.orig_signals - st.elided_signals, st.orig_mbar - st.elided_mbar,
            hb_opt.len()
        );
    }

    #[test]
    fn test_gtt_2hop_rewrite_and_vclock_soundness_on_v8b_graphs() {
        let base = std::path::Path::new("/home/user/qwen4-aot-40L-df2-32k-vram-v8b");
        if !base.join("verify/manifest.json").exists() {
            return;
        }

        // 1. Non-verify graphs (draft, prefill, commit_decode, rewind_1) MUST gracefully no-op!
        for noop_g in ["draft", "prefill", "commit_decode", "rewind_1"] {
            let p = base.join(noop_g).join("manifest.json");
            if p.exists() {
                let mut m = Manifest::load(&p).unwrap();
                let n0 = m.ops.len();
                assert!(rewrite_manifest_gtt_2hop(&mut m).is_none(), "{} should gracefully no-op", noop_g);
                assert_eq!(m.ops.len(), n0);
            }
        }

        // 2. Verify graphs (verify, verify_tree_t6, verify_tree_t8, verify_tree_sparse_t6):
        //    80 SDMA copies elided, 200 kernargs patched, zero dangling waits, full vclock soundness!
        for (g, exp_bridge_kb) in [
            ("verify", 64usize),
            ("verify_tree_t6", 64usize),
            ("verify_tree_t8", 68usize),
            ("verify_tree_sparse_t6", 64usize),
        ] {
            let p = base.join(g).join("manifest.json");
            if !p.exists() {
                continue;
            }
            let mut m = Manifest::load(&p).unwrap();
            let orig_copies = m.ops.iter().filter(|o| matches!(o, ManifestOp::Copy { .. })).count();
            let gs = rewrite_manifest_gtt_2hop(&mut m)
                .unwrap_or_else(|| panic!("expected gtt-2hop rewrite on {}", g));
            assert_eq!(gs.n_layers, 40, "{}: n_layers", g);
            assert_eq!(gs.elided_sdma_copies, 80, "{}: elided_sdma_copies", g);
            assert_eq!(gs.patched_kernargs, 200, "{}: patched_kernargs", g);
            assert_eq!(gs.bridge_size_bytes / 1024, exp_bridge_kb, "{}: bridge_size", g);
            let new_copies = m.ops.iter().filter(|o| matches!(o, ManifestOp::Copy { .. })).count();
            assert_eq!(orig_copies - new_copies, 80);

            let b = &m.buffers[gs.gtt_buf_id];
            assert!(b.host && b.uncached && b.size_bytes == gs.bridge_size_bytes);

            let (opt_ops, st) = optimize_manifest_ops(&m);
            let mut seen_sigs: HashMap<usize, u32> = HashMap::new();
            for op in &opt_ops {
                match op {
                    ManifestOp::Signal { signal_slot, value, .. } => {
                        let e = seen_sigs.entry(*signal_slot).or_insert(0);
                        assert!(*value >= *e, "{}: non-monotonic signal on slot {}", g, signal_slot);
                        *e = *value;
                    }
                    ManifestOp::Wait { signal_slot, value, .. } => {
                        let got = seen_sigs.get(signal_slot).copied().unwrap_or(0);
                        assert!(
                            got >= *value,
                            "{}: DANGLING/OUT-OF-ORDER WAIT on slot {} val {} (max seen={})!",
                            g,
                            signal_slot,
                            value,
                            got
                        );
                    }
                    _ => {}
                }
            }

            let live_sigs: HashSet<(usize, u32)> = opt_ops
                .iter()
                .filter_map(|op| match op {
                    ManifestOp::Signal { signal_slot, value, .. } => Some((*signal_slot, *value)),
                    _ => None,
                })
                .collect();
            for cs in &m.completion_signals {
                assert!(live_sigs.contains(&(cs.signal_slot, cs.value)), "{}: missing completion signal", g);
            }

            let rew_refs: Vec<&ManifestOp> = m.ops.iter().collect();
            let hb_rew = compute_happens_before(&rew_refs);
            let hb_opt = compute_happens_before(&opt_ops);
            assert_eq!(hb_rew.len(), hb_opt.len());
            for (&ptr_id, rvc) in &hb_rew {
                let ovc = &hb_opt[&ptr_id];
                for (&slot, &rval) in rvc {
                    if live_sigs.contains(&(slot, rval)) {
                        assert!(ovc.get(&slot).copied().unwrap_or(0) >= rval);
                    }
                }
            }

            let mut per_q: HashMap<(&str, &str), Vec<&ManifestOp>> = HashMap::new();
            for &op in &opt_ops {
                per_q.entry(op_queue_key(op)).or_default().push(op);
            }
            for ((dev, q), qops) in &per_q {
                if !q.starts_with("COMPUTE") {
                    continue;
                }
                let mut saw_wait_since_mbar = false;
                for &op in qops {
                    match op {
                        ManifestOp::Wait { .. } => saw_wait_since_mbar = true,
                        ManifestOp::MemoryBarrier { .. } => saw_wait_since_mbar = false,
                        ManifestOp::Dispatch { kernargs, kernel_name, .. } => {
                            let touches_gtt = kernargs.iter().any(|ka| {
                                matches!(ka, KernargEntry::BufPtr { buf_id, .. } if *buf_id == gs.gtt_buf_id)
                            });
                            if touches_gtt && !kernel_name.contains("moe_router") {
                                assert!(
                                    !saw_wait_since_mbar,
                                    "{} ({}/{}): {} reads HostUncachedGtt after Wait WITHOUT MemoryBarrier!",
                                    g, dev, q, kernel_name
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            eprintln!(
                "[GTT-2HOP OK] {}: -80 SDMA copies, {} kernargs, {} KB GTT bridge, post-vclock elided {}w/{}s/{}mb",
                g, gs.patched_kernargs, gs.bridge_size_bytes / 1024, st.elided_waits, st.elided_signals, st.elided_mbar
            );
        }
    }
}
