//! Zero-Python AOT Graph Runtime on Linux `/dev/kfd` (PM4 Compute + SDMA6 Copy + Multi-GPU Timeline Sync)
//! adapted for NemoChonk's multi-graph AOT bundle (`AMD:0` gfx1102 + `AMD:1` gfx1103).

#![allow(dead_code)]

use crate::elf::{self, LoadedHsaco};
use crate::kfd::{is_host_device, wc_sfence, AllocKind, KfdBuffer, KfdRuntime, Pm4Builder, Sdma6Builder};
use crate::manifest::{
    pack_kernargs, write_scalar_le, BufferMeta, KernargEntry, Manifest, ManifestOp, SymExpr,
};
use crate::safetensors::{ParallelSafetensorsLoader, SafetensorLoadJob, SafetensorsStore};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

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
    cmdbuf: KfdBuffer,
    cmdbuf_dwords: u32,
    kernarg_patches: Vec<DynamicKernargPatch>,
    grid_patches: Vec<DynamicGridPatch>,
}

struct PreparedSdmaQueue {
    dev_idx: usize,
    dwords: Vec<u32>,
}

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

/// Provably sound Lamport Vector-Clock + dead-signal + redundant `memory_barrier` elision pass.
pub fn optimize_manifest_ops<'a>(manifest: &'a Manifest) -> (Vec<&'a ManifestOp>, VClockElisionStats) {
    let ops = &manifest.ops;
    let n = ops.len();
    let mut stats = VClockElisionStats::default();
    if n == 0 {
        return (Vec::new(), stats);
    }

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
pub fn is_poolable_vram_scratch(b: &BufferMeta, output_buf_ids: &[usize]) -> bool {
    let is_host = b.host || is_host_device(&b.device);
    !is_host
        && !b.cpu_access
        && b.runtime_slot.is_none()
        && b.file_binding.is_none()
        && b.safetensors_binding.is_none()
        && b.init_file.is_none()
        && !output_buf_ids.contains(&b.id)
}

pub fn measure_manifest_vram_scratch(manifest: &Manifest) -> HashMap<usize, usize> {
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
        let cur = cursors.entry(dev_idx).or_insert(0);
        *cur = (*cur + 4095) & !4095;
        *cur += (b.size_bytes.max(1) + 4095) & !4095;
    }
    cursors
}

/// On-demand CPU->GPU staging table for `embed_tokens.trellis` (`610 MB` pinned RAM -> `0.6 MB`!).
/// Reads only the `T` needed token rows (`2,328 B` each) via `pread` from the safetensors shard
/// into a tiny coherent host buffer right before `embed` / `draft_tree` executes.
pub struct EmbedTrellisStager {
    pub file: File,
    pub data_offset: u64,
    pub vocab_size: usize,
    pub row_bytes: usize,
    pub max_rows: usize,
    pub stage_buf: KfdBuffer,
    pub zero_tok_buf: KfdBuffer,
}

impl EmbedTrellisStager {
    pub fn new(
        rt: &mut KfdRuntime,
        dev_idx: usize,
        shard_path: &Path,
        data_offset: u64,
        vocab_size: usize,
        row_bytes: usize,
        max_rows: usize,
    ) -> Result<Self, String> {
        let file = File::open(shard_path)
            .map_err(|e| format!("open embed trellis shard {:?}: {}", shard_path, e))?;
        let stage_bytes = (max_rows.max(1) * row_bytes).max(4096);
        let mut stage_buf = match rt.devices[dev_idx].alloc(stage_bytes, AllocKind::HostUserptrCoherent) {
            Ok(b) => b,
            Err(_) => rt.devices[dev_idx].alloc(stage_bytes, AllocKind::HostUncachedGtt)?,
        };
        stage_buf.slice_mut()?.fill(0);
        let mut zero_tok_buf = rt.devices[dev_idx].alloc(64, AllocKind::HostUncachedGtt)?;
        zero_tok_buf.write_i32_slice(&[0i32])?;
        Ok(Self {
            file,
            data_offset,
            vocab_size,
            row_bytes,
            max_rows: max_rows.max(1),
            stage_buf,
            zero_tok_buf,
        })
    }

    pub fn stage_rows(&mut self, token_ids: &[i32]) -> Result<(), String> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let n = token_ids.len().min(self.max_rows);
        let max_tid = (self.vocab_size as i32).saturating_sub(1);
        let rb = self.row_bytes;
        let dst = self.stage_buf.slice_mut()?;
        for (i, &raw) in token_ids[..n].iter().enumerate() {
            let tid = raw.clamp(0, max_tid) as u64;
            let off = self.data_offset + tid * (rb as u64);
            self.file
                .read_exact_at(&mut dst[i * rb..(i + 1) * rb], off)
                .map_err(|e| format!("embed pread tid={}@{}: {}", tid, off, e))?;
        }
        wc_sfence();
        Ok(())
    }
}

/// Engine-wide shared GPU memory pool across all NemoChonk subgraphs:
/// - Deduplicates `safetensors_binding` & `file_binding` weights (loads dense ~2.57 GiB ONCE!)
/// - Deduplicates read-only `init_file` constants
/// - Shares ONE per-device VRAM scratch arena across sequential subgraphs
/// - Packs all unique `.hsaco` binaries into ONE shared executable `VramRebar` slab per GPU
/// - Shares ONE hardware private scratch ring per GPU
#[derive(Default)]
pub struct SharedGraphMemory {
    pub weight_bufs: HashMap<(String, String, u64, usize, bool, usize), KfdBuffer>,
    pub init_const: HashMap<(usize, bool, bool, usize, u64, u64), KfdBuffer>,
    pub scratch_arenas: HashMap<usize, KfdBuffer>,
    pub retired_scratch_arenas: Vec<KfdBuffer>,
    pub scratch_arena_sizes: HashMap<usize, usize>,
    pub code_slabs: HashMap<usize, Vec<KfdBuffer>>,
    pub code_slab_cursors: HashMap<usize, usize>,
    pub code_by_sha: HashMap<(usize, String), (u64, LoadedHsaco)>,
    pub code_by_hash: HashMap<(usize, u64, u64, usize), (u64, LoadedHsaco)>,
    pub private_scratch_rings: HashMap<usize, (u32, KfdBuffer)>,
    pub embed_stage: Option<EmbedTrellisStager>,
    pub successor_shortlist_cap: Option<usize>,
    pub unique_code_bytes: usize,
    pub total_weight_bytes: usize,
}

impl SharedGraphMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ensure_scratch_arena(
        &mut self,
        rt: &mut KfdRuntime,
        dev_idx: usize,
        size_bytes: usize,
    ) -> Result<(), String> {
        if size_bytes == 0 {
            return Ok(());
        }
        let need = (size_bytes + 4095) & !4095;
        let cur = self.scratch_arena_sizes.get(&dev_idx).copied().unwrap_or(0);
        if cur >= need {
            return Ok(());
        }
        let arena = rt.devices[dev_idx].alloc(need, AllocKind::VramDeviceOnly)?;
        if let Some(old) = self.scratch_arenas.insert(dev_idx, arena) {
            self.retired_scratch_arenas.push(old);
        }
        self.scratch_arena_sizes.insert(dev_idx, need);
        Ok(())
    }

    pub fn insert_deduped_kernel(
        &mut self,
        rt: &mut KfdRuntime,
        dev_idx: usize,
        kernel_sha: String,
        loaded: LoadedHsaco,
    ) -> Result<(u64, LoadedHsaco), String> {
        let aligned_len = (loaded.image.len().max(1) + 4095) & !4095;
        let (h1, h2) = hash_bytes_128(&loaded.image);
        let hkey = (dev_idx, h1, h2, loaded.image.len());
        if let Some((va, existing)) = self.code_by_hash.get(&hkey).cloned() {
            self.code_by_sha.insert((dev_idx, kernel_sha), (va, existing.clone()));
            return Ok((va, existing));
        }

        let slabs = self.code_slabs.entry(dev_idx).or_default();
        let cursor = self.code_slab_cursors.entry(dev_idx).or_insert(0);
        *cursor = (*cursor + 4095) & !4095;
        let need_new = slabs.last().map(|s| *cursor + aligned_len > s.size).unwrap_or(true);
        if need_new {
            let default_slab = if dev_idx == 0 { 8 * 1024 * 1024 } else { 2 * 1024 * 1024 };
            let slab = rt.devices[dev_idx].alloc(aligned_len.max(default_slab), AllocKind::VramRebar)?;
            slabs.push(slab);
            *cursor = 0;
        }
        let slab = slabs.last_mut().unwrap();
        let off = *cursor;
        slab.write_bytes(off, &loaded.image)?;
        let code_va = slab.va + off as u64;
        *cursor = off + aligned_len;
        self.unique_code_bytes += aligned_len;
        self.code_by_hash.insert(hkey, (code_va, loaded.clone()));
        self.code_by_sha.insert((dev_idx, kernel_sha), (code_va, loaded.clone()));
        Ok((code_va, loaded))
    }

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
                return Ok(existing.va);
            }
        }
        let sb = rt.devices[dev_idx].alloc(total, AllocKind::VramDeviceOnly)?;
        let va = sb.va;
        self.private_scratch_rings.insert(dev_idx, (psize, sb));
        Ok(va)
    }
}

pub struct AotGraphRunner {
    pub manifest: Manifest,
    pub buffers: Vec<Option<KfdBuffer>>,
    pub buf_vas: Vec<u64>,
    pub kernel_bufs: HashMap<(usize, String), (Option<KfdBuffer>, u64, LoadedHsaco)>,
    pub scratch_bufs: HashMap<usize, (Option<KfdBuffer>, u64)>,
    pub signals: KfdBuffer,
    compute_queues: Vec<PreparedComputeQueue>,
    sdma_queues: Vec<PreparedSdmaQueue>,
}

impl AotGraphRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_pool(
        rt: &mut KfdRuntime,
        bundle_dir: &Path,
        st_store: Option<&SafetensorsStore>,
        st_loader: Option<&ParallelSafetensorsLoader>,
        external_slot_vas: Option<&HashMap<String, u64>>,
        mut pool: Option<&mut SharedGraphMemory>,
    ) -> Result<Self, String> {
        let manifest = Manifest::load(&bundle_dir.join("manifest.json"))?;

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

        let copy_dst_bufs: HashSet<usize> = manifest
            .ops
            .iter()
            .filter_map(|op| match op {
                ManifestOp::Copy { dst_buf, .. } => Some(*dst_buf),
                _ => None,
            })
            .collect();

        let mut buffers: Vec<Option<KfdBuffer>> = Vec::with_capacity(manifest.buffers.len());
        let mut buf_vas = Vec::with_capacity(manifest.buffers.len());
        let mut scratch_cursors: HashMap<usize, usize> = HashMap::new();
        let mut pending_st_jobs: Vec<SafetensorLoadJob> = Vec::new();

        for b in &manifest.buffers {
            if let (Some(ext), Some(ref rs)) = (external_slot_vas, &b.runtime_slot) {
                if let Some(&va) = ext.get(&rs.name) {
                    buf_vas.push(va);
                    buffers.push(None);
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

            if let (Some(p), Some(ref fb)) = (pool.as_deref(), &b.file_binding) {
                let fp = resolve_fb_path(&fb.path);
                let fkey = (b.device.clone(), format!("file:{}", fp.display()), fb.offset, fb.nbytes, b.host, b.size_bytes);
                if let Some(existing) = p.weight_bufs.get(&fkey) {
                    buf_vas.push(existing.va);
                    buffers.push(None);
                    continue;
                }
            }

            if let (Some(p), Some(ref sb)) = (pool.as_deref(), &b.safetensors_binding) {
                // On-demand embed_tokens.trellis staging: bind to 0.6 MB staging buffer instead of 610 MB pinned RAM!
                if sb.tensors.len() == 1 && sb.tensors[0] == "model.language_model.embed_tokens.trellis" {
                    if let Some(ref st) = p.embed_stage {
                        buf_vas.push(st.stage_buf.va);
                        buffers.push(None);
                        continue;
                    }
                }
                let key_tag = format!(
                    "st:{}:{}:{}:{}:{}",
                    sb.shard.as_deref().unwrap_or(""),
                    sb.tensors.join("+"),
                    sb.src_dtype.as_deref().unwrap_or(""),
                    sb.dst_dtype.as_deref().unwrap_or(""),
                    sb.transform
                );
                let skey = (b.device.clone(), key_tag, sb.byte_offset, sb.nbytes, b.host, b.size_bytes);
                if let Some(existing) = p.weight_bufs.get(&skey) {
                    buf_vas.push(existing.va);
                    buffers.push(None);
                    continue;
                }
            }

            let dev_idx = rt.device_index(&b.device)?;
            let is_host = b.host || is_host_device(&b.device);

            if is_poolable_vram_scratch(b, &manifest.output_buf_ids) {
                if let Some(p) = pool.as_deref_mut() {
                    if let Some(arena) = p.scratch_arenas.get_mut(&dev_idx) {
                        let cur = scratch_cursors.entry(dev_idx).or_insert(0);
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
                            buf_vas.push(va);
                            buffers.push(None);
                            continue;
                        }
                    }
                }
            }

            let mut init_raw_cache: Option<(Vec<u8>, (usize, bool, bool, usize, u64, u64))> = None;
            if let (Some(p), Some(ref rel)) = (pool.as_deref_mut(), &b.init_file) {
                let is_readonly = !manifest.output_buf_ids.contains(&b.id) && !copy_dst_bufs.contains(&b.id);
                if is_readonly {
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
                        buf_vas.push(existing.va);
                        buffers.push(None);
                        continue;
                    }
                    init_raw_cache = Some((raw, ikey));
                }
            }

            let need_cpu = b.cpu_access
                || is_host
                || b.init_file.is_some()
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

            // Trim unreachable rows beyond shortlist in drafter successor_codebook.bin (saves ~84 MB pinned RAM!)
            let mut alloc_bytes = b.size_bytes;
            if let (Some(p), Some(ref fb)) = (pool.as_deref(), &b.file_binding) {
                if fb.path.ends_with("successor_codebook.bin") {
                    if let Some(cap) = p.successor_shortlist_cap {
                        if cap > 0 && cap < alloc_bytes {
                            alloc_bytes = cap;
                        }
                    }
                }
            }

            let mut kbuf = match rt.devices[dev_idx].alloc(alloc_bytes, kind) {
                Ok(buf) => buf,
                Err(_) if matches!(kind, AllocKind::HostUserptr | AllocKind::HostUserptrCoherent) => {
                    kind = AllocKind::HostUncachedGtt;
                    rt.devices[dev_idx].alloc(alloc_bytes, kind)?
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

            if let Some(ref fb) = b.file_binding {
                let fp = resolve_fb_path(&fb.path);
                let file = fs::File::open(&fp).map_err(|e| format!("open file_binding {:?}: {}", fp, e))?;
                let dst = kbuf.slice_mut()?;
                let n = fb.nbytes.min(dst.len());
                let mut done = 0usize;
                let chunk_sz = 8 * 1024 * 1024;
                while done < n {
                    let take = (n - done).min(chunk_sz);
                    file.read_exact_at(&mut dst[done..done + take], fb.offset + done as u64)
                        .map_err(|e| format!("pread {:?}@{}: {}", fp, fb.offset + done as u64, e))?;
                    done += take;
                }
                if n < dst.len() {
                    dst[n..].fill(0);
                }
                unsafe {
                    let _ = posix_fadvise(file.as_raw_fd(), fb.offset as i64, n as i64, 4);
                }
            } else if let Some(ref sb) = b.safetensors_binding {
                if st_store.is_none() || st_loader.is_none() {
                    return Err(format!("buffer {} ({:?}) requires EXL3 safetensors model directory", b.id, sb.tensors));
                }
                let dst_ptr = kbuf
                    .cpu_ptr
                    .ok_or_else(|| format!("safetensors_binding buffer {} not CPU-mapped", b.id))?;
                pending_st_jobs.push(SafetensorLoadJob {
                    tensors: sb.tensors.clone(),
                    shard: sb.shard.clone(),
                    byte_offset: sb.byte_offset,
                    nbytes: sb.nbytes,
                    src_dtype: sb.src_dtype.clone(),
                    dst_dtype: sb.dst_dtype.clone(),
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
            if let (Some(p), Some(ref fb)) = (pool.as_deref_mut(), &b.file_binding) {
                let fp = resolve_fb_path(&fb.path);
                let fkey = (b.device.clone(), format!("file:{}", fp.display()), fb.offset, fb.nbytes, b.host, b.size_bytes);
                p.total_weight_bytes += kbuf.size;
                p.weight_bufs.insert(fkey, kbuf);
                buf_vas.push(va);
                buffers.push(None);
            } else if let (Some(p), Some(ref sb)) = (pool.as_deref_mut(), &b.safetensors_binding) {
                let key_tag = format!(
                    "st:{}:{}:{}:{}:{}",
                    sb.shard.as_deref().unwrap_or(""),
                    sb.tensors.join("+"),
                    sb.src_dtype.as_deref().unwrap_or(""),
                    sb.dst_dtype.as_deref().unwrap_or(""),
                    sb.transform
                );
                let skey = (b.device.clone(), key_tag, sb.byte_offset, sb.nbytes, b.host, b.size_bytes);
                p.total_weight_bytes += kbuf.size;
                p.weight_bufs.insert(skey, kbuf);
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
        }

        if !pending_st_jobs.is_empty() {
            let store = st_store.ok_or_else(|| "missing SafetensorsStore".to_string())?;
            let ldr = st_loader.ok_or_else(|| "missing ParallelSafetensorsLoader".to_string())?;
            unsafe {
                ldr.load_jobs(store, &pending_st_jobs)?;
            }
        }

        // Load & deduplicate .hsaco ELF binaries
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
                            let e = max_private_by_dev.entry(dev_idx).or_insert(0);
                            *e = (*e).max(loaded.private_size);
                            kernel_bufs.insert(key, (None, code_va, loaded));
                            continue;
                        }
                    }
                    let km = kmeta_by_sha
                        .get(kernel_sha.as_str())
                        .ok_or_else(|| format!("kernel sha '{}' missing from manifest", kernel_sha))?;
                    let elf_path = {
                        let p1 = bundle_dir.join(&km.elf_file);
                        if p1.exists() {
                            p1
                        } else if let Some(p2) = bundle_dir.parent().map(|par| par.join(&km.elf_file)).filter(|p| p.exists()) {
                            p2
                        } else if let Some(p3) = bundle_dir.parent().and_then(|p| p.parent()).map(|par| par.join(&km.elf_file)).filter(|p| p.exists()) {
                            p3
                        } else {
                            p1
                        }
                    };
                    let raw_elf = fs::read(&elf_path)
                        .map_err(|e| format!("read {:?}: {}", elf_path, e))?;
                    let is_gfx11 = km.arch.starts_with("gfx11");
                    let loaded = elf::load_hsaco(&raw_elf, is_gfx11)?;
                    if loaded.entry_point_offset != km.entry_point_offset
                        || loaded.rsrc1 != km.rsrc1
                        || loaded.rsrc2 != km.rsrc2
                        || loaded.rsrc3 != km.rsrc3
                    {
                        return Err(format!("ELF KD mismatch for '{}'", km.name));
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

        let mut scratch_bufs: HashMap<usize, (Option<KfdBuffer>, u64)> = HashMap::new();
        for (&dev_idx, &psize) in &max_private_by_dev {
            if psize > 0 {
                if let Some(p) = pool.as_deref_mut() {
                    let va = p.ensure_private_scratch_ring(rt, dev_idx, psize)?;
                    scratch_bufs.insert(dev_idx, (None, va));
                } else {
                    let p = psize.max(128) as usize;
                    let size_per_thread = (p + 3) & !3;
                    let cu_cnt = rt.devices[dev_idx].topo.cu_count();
                    let slots_cu = rt.devices[dev_idx].topo.max_slots_scratch_cu as usize;
                    let total = size_per_thread * 64 * slots_cu * cu_cnt;
                    let sb = rt.devices[dev_idx].alloc(total, AllocKind::VramDeviceOnly)?;
                    let va = sb.va;
                    scratch_bufs.insert(dev_idx, (Some(sb), va));
                }
            }
        }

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

        let (opt_ops, _vclock_stats) = optimize_manifest_ops(&manifest);
        let mut queue_order: Vec<(String, String)> = Vec::new();
        let mut ops_by_queue: HashMap<(String, String), Vec<&ManifestOp>> = HashMap::new();
        for op in opt_ops {
            let (d, q) = op_queue_key(op);
            let key = (d.to_string(), q.to_string());
            if !ops_by_queue.contains_key(&key) {
                queue_order.push(key.clone());
            }
            ops_by_queue.entry(key).or_default().push(op);
        }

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
                let mut kernargs_buf = rt.devices[dev_idx].alloc(ka_total, AllocKind::HostUncachedGtt)?;
                kernargs_buf.slice_mut()?.fill(0);

                let mut pm4 = Pm4Builder::new();
                // Drain any in-flight compute waves from a preceding async IB on this queue
                // before executing memory_barrier / dispatches (RELEASE_MEM does NOT stall CP!).
                pm4.exec_barrier();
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
                            pm4.release_mem_signal_ex(
                                signals.va + (*signal_slot as u64) * 16,
                                *value,
                                completion_slots.contains(signal_slot),
                            );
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
                            // Inside draft_tree, rdna3_exl3_embed_k* and rdna3_nc_treesel share df_anchor.
                            // When on-demand embed staging is active, point ONLY rdna3_exl3_embed_k*'s
                            // df_anchor arg at zero_tok_buf ([0]), leaving treesel's real df_anchor intact!
                            let km_name = kmeta_by_sha
                                .get(kernel_sha.as_str())
                                .map(|k| k.name.as_str())
                                .unwrap_or("");
                            let ka_bytes = if km_name.starts_with("rdna3_exl3_embed_k") {
                                if let Some(zero_va) = pool
                                    .as_deref()
                                    .and_then(|p| p.embed_stage.as_ref())
                                    .map(|st| st.zero_tok_buf.va)
                                {
                                    let mut local_vas = buf_vas.clone();
                                    for entry in kernargs {
                                        if let KernargEntry::BufPtr { buf_id, .. } = entry {
                                            if manifest
                                                .buffers
                                                .get(*buf_id)
                                                .and_then(|bm| bm.runtime_slot.as_ref())
                                                .map(|rs| rs.name.as_str())
                                                == Some("df_anchor")
                                            {
                                                local_vas[*buf_id] = zero_va;
                                            }
                                        }
                                    }
                                    pack_kernargs(*kernarg_size, kernargs, &local_vas, &manifest.var_defaults)?
                                } else {
                                    pack_kernargs(*kernarg_size, kernargs, &buf_vas, &manifest.var_defaults)?
                                }
                            } else {
                                pack_kernargs(*kernarg_size, kernargs, &buf_vas, &manifest.var_defaults)?
                            };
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

                let mut cmdbuf = rt.devices[dev_idx].alloc(pm4.dwords.len() * 4, AllocKind::HostUncachedGtt)?;
                cmdbuf.write_bytes(0, pm4.as_bytes())?;

                compute_queues.push(PreparedComputeQueue {
                    dev_idx,
                    kernargs_buf,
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
                            sdma.signal_ex(
                                signals.va + (*signal_slot as u64) * 16,
                                *value,
                                completion_slots.contains(signal_slot),
                            );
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

        Ok(Self {
            manifest,
            buffers,
            buf_vas,
            kernel_bufs,
            scratch_bufs,
            signals,
            compute_queues,
            sdma_queues,
        })
    }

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
            if !cq.kernarg_patches.is_empty() {
                let ka_slice = cq.kernargs_buf.slice_mut()?;
                for p in &cq.kernarg_patches {
                    let v = p.expr.eval(vars)?;
                    write_scalar_le(ka_slice, p.byte_offset, p.size, v)?;
                }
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
        wc_sfence();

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
}
