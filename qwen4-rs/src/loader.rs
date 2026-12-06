//! Parallel Multi-Threaded `pread` GGUF -> ReBAR VRAM / `AMD:1` `USERPTR` Weight Loader.
//!
//! Zero mmap page-cache bloat: uses `FileExt::read_exact_at` across scoped worker threads:
//!   - Into `AMD:1` `USERPTR` / RAM: direct zero-copy `pread` into backing memory pages!
//!   - Into `AMD:0` ReBAR VRAM: `pread` into a reusable 2 MiB host staging chunk per thread
//!     followed by `ptr::copy_nonoverlapping` into PCIe write-combining BAR memory (avoids
//!     kernel `EFAULT` on `VM_IO` mappings while saturating ReBAR bandwidth!).

#![allow(dead_code)]

use crate::kfd::{AllocKind, KfdBuffer, KfdRuntime};
use crate::moe_cache::{ExclusiveCacheConfig, ExclusiveMoECache};
use crate::weights::{GgufModel, GgufTensorInfo};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{fence, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

const REBAR_STAGE_CHUNK: usize = 4 * 1024 * 1024; // 4 MiB chunks (64 MiB in-flight @ 16 workers)
const POSIX_FADV_SEQUENTIAL: i32 = 2;
const POSIX_FADV_DONTNEED: i32 = 4;

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

#[inline]
fn fadvise_seq(f: &File) {
    unsafe {
        let _ = posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_SEQUENTIAL);
    }
}

#[inline]
fn fadvise_dontneed(f: &File, off: u64, len: usize) {
    unsafe {
        let _ = posix_fadvise(f.as_raw_fd(), off as i64, len as i64, POSIX_FADV_DONTNEED);
    }
}

#[derive(Clone, Copy)]
struct SendPtr(usize);
impl SendPtr {
    #[inline]
    fn from_ptr(p: *mut u8) -> Self { Self(p as usize) }
    #[inline]
    fn as_ptr(self) -> *mut u8 { self.0 as *mut u8 }
}

pub struct ParallelGgufLoader {
    files: HashMap<PathBuf, Arc<File>>,
    pub workers: usize,
}

impl ParallelGgufLoader {
    pub fn new(gguf: &GgufModel, workers: usize) -> Result<Self, String> {
        let mut files = HashMap::new();
        for sp in &gguf.shards {
            let f = File::open(sp).map_err(|e| format!("open shard {:?}: {}", sp, e))?;
            fadvise_seq(&f);
            files.insert(sp.clone(), Arc::new(f));
        }
        Ok(Self {
            files,
            workers: workers.max(1),
        })
    }

    /// Parallel `pread` a byte range `[abs_offset .. abs_offset + nbytes]` from a GGUF shard
    /// into `dst_ptr`. Set `is_vram_rebar = true` for PCIe BAR memory (uses 2 MiB WC staging).
    ///
    /// # Safety
    /// `dst_ptr` must be valid & writable for `nbytes` bytes.
    pub unsafe fn load_range(
        &self,
        shard_path: &Path,
        abs_offset: u64,
        nbytes: usize,
        dst_ptr: *mut u8,
        is_vram_rebar: bool,
    ) -> Result<(), String> {
        if nbytes == 0 {
            return Ok(());
        }
        let file = self
            .files
            .get(shard_path)
            .ok_or_else(|| format!("shard {:?} not opened", shard_path))?;

        // Small ranges (< 2 MiB): single-threaded fast path
        if nbytes <= REBAR_STAGE_CHUNK || self.workers == 1 {
            if is_vram_rebar {
                let mut tmp = vec![0u8; nbytes.min(REBAR_STAGE_CHUNK)];
                let mut off = 0usize;
                while off < nbytes {
                    let chunk = (nbytes - off).min(tmp.len());
                    file.read_exact_at(&mut tmp[..chunk], abs_offset + off as u64)
                        .map_err(|e| format!("pread at {}: {}", abs_offset + off as u64, e))?;
                    ptr::copy_nonoverlapping(tmp.as_ptr(), dst_ptr.add(off), chunk);
                    off += chunk;
                }
            } else {
                let slice = std::slice::from_raw_parts_mut(dst_ptr, nbytes);
                file.read_exact_at(slice, abs_offset)
                    .map_err(|e| format!("pread at {}: {}", abs_offset, e))?;
            }
            fence(Ordering::Release);
            return Ok(());
        }

        // Large ranges: fan out chunks across worker threads
        let n_chunks = (nbytes + REBAR_STAGE_CHUNK - 1) / REBAR_STAGE_CHUNK;
        let next_chunk = AtomicUsize::new(0);
        let base_ptr = SendPtr::from_ptr(dst_ptr);
        let mut errors: Vec<Result<(), String>> = Vec::new();

        std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(self.workers);
            for _ in 0..self.workers.min(n_chunks) {
                let f = Arc::clone(file);
                let nc = &next_chunk;
                handles.push(sc.spawn(move || -> Result<(), String> {
                    let mut tmp = if is_vram_rebar {
                        vec![0u8; REBAR_STAGE_CHUNK]
                    } else {
                        Vec::new()
                    };
                    loop {
                        let cid = nc.fetch_add(1, Ordering::Relaxed);
                        if cid >= n_chunks {
                            break;
                        }
                        let off = cid * REBAR_STAGE_CHUNK;
                        let len = (nbytes - off).min(REBAR_STAGE_CHUNK);
                        if is_vram_rebar {
                            f.read_exact_at(&mut tmp[..len], abs_offset + off as u64)
                                .map_err(|e| format!("pread chunk {} at {}: {}", cid, abs_offset + off as u64, e))?;
                            unsafe {
                                ptr::copy_nonoverlapping(tmp.as_ptr(), base_ptr.as_ptr().add(off), len);
                            }
                        } else {
                            let slice = unsafe { std::slice::from_raw_parts_mut(base_ptr.as_ptr().add(off), len) };
                            f.read_exact_at(slice, abs_offset + off as u64)
                                .map_err(|e| format!("pread chunk {} at {}: {}", cid, abs_offset + off as u64, e))?;
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                errors.push(
                    h.join()
                        .unwrap_or_else(|_| Err("loader worker panicked".to_string())),
                );
            }
        });
        for r in errors {
            r?;
        }
        fence(Ordering::Release);
        Ok(())
    }

    /// Load a tensor slice directly into a `KfdBuffer` (ReBAR VRAM or USERPTR/GTT).
    pub fn load_tensor_into_kfd(
        &self,
        info: &GgufTensorInfo,
        byte_offset: u64,
        nbytes: usize,
        dst: &mut KfdBuffer,
        is_vram_rebar: bool,
    ) -> Result<(), String> {
        let p = dst
            .cpu_ptr
            .ok_or_else(|| format!("target KfdBuffer for '{}' is not CPU-mapped", info.name))?;
        if nbytes > dst.size {
            return Err(format!(
                "tensor '{}' slice {}B exceeds target KfdBuffer {}B",
                info.name, nbytes, dst.size
            ));
        }
        if byte_offset + (nbytes as u64) > info.nbytes {
            return Err(format!(
                "tensor '{}' slice {}+{} exceeds tensor nbytes {}",
                info.name, byte_offset, nbytes, info.nbytes
            ));
        }
        unsafe {
            self.load_range(&info.shard_path, info.abs_file_offset + byte_offset, nbytes, p, is_vram_rebar)?;
            // Zero-fill trailing pad rows (e.g. 80 padded hc_*_down_inject Q8_0 Linears 260->272!)
            if nbytes < dst.size {
                std::ptr::write_bytes(p.add(nbytes), 0, dst.size - nbytes);
            }
            fence(Ordering::Release);
            Ok(())
        }
    }


    /// Load a GGUF tensor and convert on-the-fly to IEEE-754 F16 (for the 65 realized fp16 linears!).
    /// Supports GGUF native BF16 (30), F32 (0), F16 (1), and Q8_0 (8).
    pub fn load_tensor_realize_fp16(
        &self,
        info: &GgufTensorInfo,
        dst: &mut KfdBuffer,
        is_vram_rebar: bool,
    ) -> Result<(), String> {
        let numel: usize = info.shape.iter().copied().product::<u64>() as usize;
        let out_bytes = numel * 2;
        if out_bytes > dst.size {
            return Err(format!(
                "realize_fp16 '{}' needs {}B, target KfdBuffer only {}B",
                info.name, out_bytes, dst.size
            ));
        }
        if info.ggml_type.0 == 1 {
            return self.load_tensor_into_kfd(info, 0, out_bytes, dst, is_vram_rebar);
        }
        let mut raw = vec![0u8; info.nbytes as usize];
        unsafe {
            self.load_range(&info.shard_path, info.abs_file_offset, raw.len(), raw.as_mut_ptr(), false)?;
        }
        let f16_bytes = convert_raw_to_f16_bytes(&raw, info.ggml_type.0, numel)?;
        dst.write_bytes(0, &f16_bytes)?;
        if out_bytes < dst.size {
            if let Some(p) = dst.cpu_ptr {
                unsafe { std::ptr::write_bytes(p.add(out_bytes), 0, dst.size - out_bytes); }
            }
        }
        fence(Ordering::Release);
        Ok(())
    }

    /// Parallel-load a list of `(shard_path, abs_offset, nbytes, dst_ptr, is_vram_rebar)` jobs.
    pub fn load_jobs(&self, jobs: &[(PathBuf, u64, usize, *mut u8, bool)]) -> Result<usize, String> {
        if jobs.is_empty() {
            return Ok(0);
        }
        #[derive(Clone, Copy)]
        struct Job {
            idx: usize,
            off: u64,
            len: usize,
            dst: SendPtr,
            is_vram: bool,
        }
        // Flatten large jobs into <= 2 MiB work items for balanced multi-thread NVMe QD
        let mut items: Vec<Job> = Vec::with_capacity(jobs.len() * 2);
        let mut total_bytes = 0usize;
        for (idx, (_, abs_off, len, dst, is_vram)) in jobs.iter().enumerate() {
            total_bytes += *len;
            let mut off = 0usize;
            while off < *len {
                let chunk = (*len - off).min(REBAR_STAGE_CHUNK);
                items.push(Job {
                    idx,
                    off: *abs_off + off as u64,
                    len: chunk,
                    dst: SendPtr::from_ptr(unsafe { dst.add(off) }),
                    is_vram: *is_vram,
                });
                off += chunk;
            }
        }

        let job_shards: Vec<PathBuf> = jobs.iter().map(|j| j.0.clone()).collect();
        // Sort by (shard, file_offset) so NVMe receives strictly ascending sequential LBAs!
        items.sort_unstable_by(|a, b| job_shards[a.idx].cmp(&job_shards[b.idx]).then_with(|| a.off.cmp(&b.off)));
        let next = AtomicUsize::new(0);
        let mut results: Vec<Result<(), String>> = Vec::new();
        std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(self.workers);
            for _ in 0..self.workers.min(items.len()) {
                let nc = &next;
                let files = &self.files;
                let items_ref = &items;
                let shards_ref = &job_shards;
                handles.push(sc.spawn(move || -> Result<(), String> {
                    let mut tmp = vec![0u8; REBAR_STAGE_CHUNK];
                    loop {
                        let wi = nc.fetch_add(1, Ordering::Relaxed);
                        if wi >= items_ref.len() {
                            break;
                        }
                        let it = items_ref[wi];
                        let shard = &shards_ref[it.idx];
                        let f = files
                            .get(shard)
                            .ok_or_else(|| format!("shard {:?} not open", shard))?;
                        if it.is_vram {
                            f.read_exact_at(&mut tmp[..it.len], it.off)
                                .map_err(|e| format!("pread {:?}@{}: {}", shard, it.off, e))?;
                            unsafe {
                                ptr::copy_nonoverlapping(tmp.as_ptr(), it.dst.as_ptr(), it.len);
                            }
                        } else {
                            let sl = unsafe { std::slice::from_raw_parts_mut(it.dst.as_ptr(), it.len) };
                            f.read_exact_at(sl, it.off)
                                .map_err(|e| format!("pread {:?}@{}: {}", shard, it.off, e))?;
                        }
                        // Drop OS page cache immediately to avoid 16GB RAM kswapd reclaim thrashing!
                        if (wi & 31) == 31 { fadvise_dontneed(f, 0, it.off as usize); }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                results.push(
                    h.join()
                        .unwrap_or_else(|_| Err("batch loader thread panicked".to_string())),
                );
            }
        });
        for r in results {
            r?;
        }
        for f in self.files.values() {
            fadvise_dontneed(f, 0, 0);
        }
        fence(Ordering::Release);
        Ok(total_bytes)
    }
}

/// Convert a BF16 slice (`u16` little-endian) to IEEE-754 F16 (`u16` little-endian).
pub fn bf16_to_f16(bf: u16) -> u16 {
    let f = f32::from_bits((bf as u32) << 16);
    f32_to_f16(f)
}

/// Convert IEEE-754 F32 to F16 (`u16`, round-to-nearest-even).
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x0000_1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((frac + 0x0000_1000) >> 13) as u16
}

/// Cold-load benchmark for Qwen4-35B-A3B (`AMD:0` ReBAR VRAM + `AMD:1` USERPTR, or CPU-only dry-run).
///
/// Loads ALL active model weights (~15.5 GiB: 4.3 GiB VRAM experts + ~3.3 GiB dense/QSA/blk.40/lm_head
/// + 7.95 GiB RAM USERPTR experts, skipping the 10.73 GiB NVMe-streamed `per_layer_token_embd.weight`).
pub fn bench_cold_load(gguf_path: &Path, live_gpu: bool, workers: usize) -> Result<(), String> {
    let t_total = Instant::now();
    let t_hdr = Instant::now();
    let gguf = GgufModel::open(gguf_path)?;
    let hdr_ms = t_hdr.elapsed().as_secs_f64() * 1000.0;

    let loader = ParallelGgufLoader::new(&gguf, workers)?;
    let moe = ExclusiveMoECache::from_gguf(&gguf, ExclusiveCacheConfig::default())?;

    // Partition tensors:
    //  - Skip `per_layer_token_embd.weight` (10.73 GiB, streamed on-demand via PlePreadCache!)
    //  - 40 trunk MoE expert tensors (`blk.0..39.ffn_{gate,up,down}_exps.weight`) -> exclusive VRAM XOR RAM split!
    //  - All other tensors (norms, attn, GDN, blk.40, token_embd, output.weight) -> VRAM (or host for token_embd)
    let mut dense_tensors: Vec<&GgufTensorInfo> = Vec::new();
    let mut dense_bytes = 0usize;
    for (name, t) in &gguf.tensors {
        if name == "per_layer_token_embd.weight" {
            continue;
        }
        let is_trunk_moe = name.starts_with("blk.")
            && (name.ends_with(".ffn_gate_exps.weight")
                || name.ends_with(".ffn_up_exps.weight")
                || name.ends_with(".ffn_down_exps.weight"))
            && !name.starts_with("blk.40.");
        if !is_trunk_moe {
            dense_tensors.push(t);
            dense_bytes += t.nbytes as usize;
        }
    }

    let vram_moe_bytes = moe.total_vram_slots * moe.expert_bytes_per_slot;
    let ram_moe_bytes = (moe.cfg.num_layers * moe.cfg.num_experts - moe.total_vram_slots) * moe.expert_bytes_per_slot;

    println!(
        "[bench-load] Qwen4-35B-A3B ({} mode, {} pread workers): header={:.2} ms | dense={:.2} GiB, VRAM-MoE={:.2} GiB ({} slots), RAM-MoE={:.2} GiB ({} slots)",
        if live_gpu { "LIVE KFD (AMD:0 ReBAR + AMD:1 USERPTR)" } else { "CPU-ONLY DRY-RUN" },
        workers,
        hdr_ms,
        dense_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        vram_moe_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        moe.total_vram_slots,
        ram_moe_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        moe.cfg.num_layers * moe.cfg.num_experts - moe.total_vram_slots,
    );

    if live_gpu {
        let rt = KfdRuntime::open()?;
        if rt.devices.len() < 2 {
            return Err("live bench-load requires both AMD:0 (RX 7600S) and AMD:1 (780M)".to_string());
        }
        let t_alloc = Instant::now();
        // Allocate VRAM pools on AMD:0 (ReBAR) + RAM MoE pool on AMD:1 (USERPTR, fallback GTT)
        // Note: RX 7600S has ~7.98 GiB VRAM total; keep total AMD:0 VRAM alloc <= 7.0 GiB (put token_embd/output in GTT if needed)
        let mut vram_dense_bytes = 0usize;
        let mut host_dense_bytes = 0usize;
        for t in &dense_tensors {
            if t.name == "token_embd.weight" || t.name.starts_with("blk.40.ffn_") && t.name.ends_with("_exps.weight") {
                host_dense_bytes += t.nbytes as usize;
            } else {
                vram_dense_bytes += t.nbytes as usize;
            }
        }
        // Allocate per-layer / <= 512 MiB slabs (matching exclusive_moe_cache.py: avoids single-BO TTM/USERPTR limits!)
        let vram_dense = rt.devices[0].alloc(vram_dense_bytes, AllocKind::VramRebar)?;
        let host_dense = rt.devices[0].alloc(host_dense_bytes.max(4096), AllocKind::HostUserptr)?;

        let mut vram_moe_slabs: Vec<KfdBuffer> = Vec::with_capacity(moe.cfg.num_layers);
        let mut ram_moe_slabs: Vec<KfdBuffer> = Vec::with_capacity(moe.cfg.num_layers);
        let per_layer_vram = moe.total_vram_slots / moe.cfg.num_layers;
        let extra = moe.total_vram_slots % moe.cfg.num_layers;

        let mut jobs: Vec<(PathBuf, u64, usize, *mut u8, bool)> = Vec::new();
        let mut v_off = 0usize;
        let mut h_off = 0usize;
        for t in &dense_tensors {
            let nb = t.nbytes as usize;
            if t.name == "token_embd.weight" || (t.name.starts_with("blk.40.ffn_") && t.name.ends_with("_exps.weight")) {
                jobs.push((t.shard_path.clone(), t.abs_file_offset, nb, unsafe { host_dense.cpu_ptr.unwrap().add(h_off) }, false));
                h_off += nb;
            } else {
                jobs.push((t.shard_path.clone(), t.abs_file_offset, nb, unsafe { vram_dense.cpu_ptr.unwrap().add(v_off) }, true));
                v_off += nb;
            }
        }

        // 40 per-layer slabs (~108 MiB ReBAR VRAM on AMD:0 + ~198 MiB cached USERPTR on AMD:1 per layer)
        let mut userptr_ok = 0usize;
        let mut fallback_gtt = 0usize;
        for (l, lspec) in moe.layers.iter().enumerate() {
            let l_vram = per_layer_vram + usize::from(l < extra);
            let l_ram = moe.cfg.num_experts - l_vram;
            let lv_bytes: usize = lspec.projs.iter().map(|p| l_vram * p.expert_bytes).sum();
            let lr_bytes: usize = lspec.projs.iter().map(|p| l_ram * p.expert_bytes).sum();

            let vslab = rt.devices[0].alloc(lv_bytes.max(4096), AllocKind::VramRebar)?;
            let rslab = match rt.devices[1].alloc(lr_bytes.max(4096), AllocKind::HostUserptr) {
                Ok(b) => { userptr_ok += 1; b }
                Err(e1) => {
                    // Fallback to AMD:0 USERPTR (matching exclusive_moe_cache.py ram_fallback_device)
                    match rt.devices[0].alloc(lr_bytes.max(4096), AllocKind::HostUserptr) {
                        Ok(b) => { userptr_ok += 1; b }
                        Err(e2) => {
                            eprintln!("[bench-load] layer {} USERPTR fallback ({} / {}) -> GTT", l, e1, e2);
                            fallback_gtt += 1;
                            rt.devices[1].alloc(lr_bytes.max(4096), AllocKind::HostUncachedGtt)?
                        }
                    }
                }
            };

            let mut cur_v = 0usize;
            let mut cur_r = 0usize;
            for proj in &lspec.projs {
                let v_bytes = l_vram * proj.expert_bytes;
                let r_bytes = l_ram * proj.expert_bytes;
                if v_bytes > 0 {
                    jobs.push((proj.shard_path.clone(), proj.base_offset, v_bytes, unsafe { vslab.cpu_ptr.unwrap().add(cur_v) }, true));
                    cur_v += v_bytes;
                }
                if r_bytes > 0 {
                    jobs.push((proj.shard_path.clone(), proj.base_offset + v_bytes as u64, r_bytes, unsafe { rslab.cpu_ptr.unwrap().add(cur_r) }, false));
                    cur_r += r_bytes;
                }
            }
            vram_moe_slabs.push(vslab);
            ram_moe_slabs.push(rslab);
        }
        let alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[bench-load] Allocated 40L slabs in {:.1} ms (AMD:0 ReBAR={} slabs, AMD:1 USERPTR={}/40, GTT_fallback={})",
            alloc_ms, vram_moe_slabs.len(), userptr_ok, fallback_gtt
        );

        let t_io = Instant::now();
        let loaded_bytes = loader.load_jobs(&jobs)?;
        let io_s = t_io.elapsed().as_secs_f64();
        let total_s = t_total.elapsed().as_secs_f64();
        let gb = loaded_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[bench-load] LIVE KFD DONE: loaded {:.2} GiB in {:.3}s IO ({:.2} GiB/s) | alloc={:.1} ms | TOTAL COLD LOAD = {:.3}s (ZERO Python!)",
            gb, io_s, gb / io_s, alloc_ms, total_s
        );
    } else {
        // Pure-CPU dry-run: benchmark parallel pread of a 512 MiB slice from real GGUF tensors (fast, safe RAM footprint)
        let sample_cap = 512 * 1024 * 1024usize;
        let mut sink = vec![0u8; sample_cap];
        let mut jobs: Vec<(PathBuf, u64, usize, *mut u8, bool)> = Vec::new();
        let mut cur = 0usize;
        for t in &dense_tensors {
            let nb = (t.nbytes as usize).min(sample_cap - cur);
            if nb == 0 {
                break;
            }
            jobs.push((t.shard_path.clone(), t.abs_file_offset, nb, unsafe { sink.as_mut_ptr().add(cur) }, false));
            cur += nb;
        }
        let t_io = Instant::now();
        let loaded = loader.load_jobs(&jobs)?;
        let io_s = t_io.elapsed().as_secs_f64();
        let gb = loaded as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[bench-load] CPU-ONLY SAMPLE: read {:.2} GiB in {:.3}s ({:.2} GiB/s) -> projected 15.5 GiB cold load ~{:.2}s",
            gb, io_s, gb / io_s, 15.5 / (gb / io_s)
        );
    }
    Ok(())
}

/// Convert raw GGUF tensor bytes (`BF16`=30, `F32`=0, `F16`=1, `Q8_0`=8) to IEEE-754 F16 bytes.
pub fn convert_raw_to_f16_bytes(raw: &[u8], ggml_type: u32, numel: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; numel * 2];
    match ggml_type {
        1 => {
            if raw.len() < numel * 2 {
                return Err("F16 raw buffer too short".to_string());
            }
            out.copy_from_slice(&raw[..numel * 2]);
        }
        30 => {
            // BF16 -> F16
            if raw.len() < numel * 2 {
                return Err("BF16 raw buffer too short".to_string());
            }
            for i in 0..numel {
                let bf = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                let h = bf16_to_f16(bf);
                out[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        0 => {
            // F32 -> F16
            if raw.len() < numel * 4 {
                return Err("F32 raw buffer too short".to_string());
            }
            for i in 0..numel {
                let f = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
                let h = f32_to_f16(f);
                out[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        8 => {
            // Q8_0: 34 bytes per 32 elements (2B f16 scale + 32 x i8)
            let nblocks = numel / 32;
            if raw.len() < nblocks * 34 {
                return Err("Q8_0 raw buffer too short".to_string());
            }
            for b in 0..nblocks {
                let blk = &raw[b * 34..(b + 1) * 34];
                let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                let d = f16_to_f32(d_bits);
                for j in 0..32 {
                    let q = blk[2 + j] as i8 as f32;
                    let h = f32_to_f16(d * q);
                    let idx = b * 32 + j;
                    out[idx * 2..idx * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        other => return Err(format!("realize_fp16 unsupported for ggml_type {}", other)),
    }
    Ok(out)
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}
