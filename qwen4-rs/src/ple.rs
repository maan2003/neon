//! Pure-Rust Per-Layer Embedding (`per_layer_token_embd.weight`, blk.1) `O_DIRECT` + Direct-Mapped Cache.
//!
//! Zero-Python port of `ple_cache.py`, engineered for 14.8 GiB RAM systems with heavy pinned GPU memory:
//!   - `O_DIRECT` 4 KiB-aligned stack-buffered `pread` (ZERO Linux page-cache allocation -> ZERO kswapd / swap thrash!)
//!     with automatic fallback to `O_RDONLY + POSIX_FADV_RANDOM` on filesystems that reject `O_DIRECT` (e.g. tmpfs)
//!   - Persistent 24-worker pool with sorted/deduped LBAs, adaptive active worker count (`min(n_cold, 24)`),
//!     and lock-free `AtomicUsize` completion (zero mutex thundering herd!)
//!   - Async `prefetch_rows()` / `drain_prefetch()` to overlap `anchor` PLE reads with GPU `draft` execution!
//!   - Flat direct-mapped RAM cache (`0x9E3779B97F4A7C15` multiplicative hash, zero per-entry heap overhead)

#![allow(dead_code)]

use crate::weights::GgufModel;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const EMPTY_TAG: u64 = u64::MAX;
const HASH_MULT: u64 = 0x9E37_79B9_7F4A_7C15;
const POSIX_FADV_RANDOM: i32 = 1;
const O_DIRECT: i32 = 0o40000; // Linux x86_64 O_DIRECT

unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

#[repr(align(4096))]
struct AlignedDirectBuf([u8; 8192]);

#[inline]
fn pread_row_direct_or_buffered(
    file: &File,
    use_direct: bool,
    base_offset: u64,
    row: u64,
    row_bytes: usize,
    dst: &mut [u8],
    aligned: &mut AlignedDirectBuf,
) -> Result<(), String> {
    let off = base_offset + row * (row_bytes as u64);
    if !use_direct || row_bytes > 4096 {
        return file
            .read_exact_at(dst, off)
            .map_err(|e| format!("pread row {} at {}: {}", row, off, e));
    }
    let al_off = off & !4095u64;
    let sub = (off - al_off) as usize;
    let need = if sub + row_bytes <= 4096 { 4096 } else { 8192 };
    let n = file
        .read_at(&mut aligned.0[..need], al_off)
        .map_err(|e| format!("O_DIRECT pread row {} at {} (al={}): {}", row, off, al_off, e))?;
    if n < sub + row_bytes {
        // Fallback if near EOF where file length isn't a multiple of 4096
        let mut got = n;
        while got < sub + row_bytes {
            let m = file
                .read_at(&mut aligned.0[got..need], al_off + got as u64)
                .map_err(|e| format!("O_DIRECT pread tail row {}: {}", row, e))?;
            if m == 0 {
                return Err(format!("short O_DIRECT pread row {} at {}: {}/{}", row, off, got, sub + row_bytes));
            }
            got += m;
        }
    }
    dst.copy_from_slice(&aligned.0[sub..sub + row_bytes]);
    Ok(())
}

struct BatchJob {
    /// Sorted unique row IDs (`Vec<u64>` owned by job so both sync & async prefetch are 100% lifetime-safe!).
    rows: Vec<u64>,
    /// Output buffer (`rows.len() * row_bytes`).
    out: Vec<u8>,
    row_bytes: usize,
    base_offset: u64,
    n_active: usize,
}

struct PoolShared {
    file: Arc<File>,
    use_direct: bool,
    next_idx: AtomicUsize,
    remaining_items: AtomicUsize,
    state: Mutex<PoolState>,
    cv_work: Condvar,
    cv_done: Condvar,
}

struct PoolState {
    generation: u64,
    shutdown: bool,
    job: Option<Arc<BatchJob>>,
    out_ptr: usize,
    first_err: Option<String>,
}

struct PleWorkerPool {
    shared: Arc<PoolShared>,
    n_workers: usize,
    handles: Vec<JoinHandle<()>>,
    inflight: bool,
}

impl PleWorkerPool {
    fn new(file: Arc<File>, use_direct: bool, n_workers: usize) -> Self {
        let n_workers = n_workers.max(1);
        let shared = Arc::new(PoolShared {
            file,
            use_direct,
            next_idx: AtomicUsize::new(0),
            remaining_items: AtomicUsize::new(0),
            state: Mutex::new(PoolState {
                generation: 0,
                shutdown: false,
                job: None,
                out_ptr: 0,
                first_err: None,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_workers);
        for _wid in 0..n_workers {
            let sh = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut aligned = AlignedDirectBuf([0u8; 8192]);
                let mut last_al_off = u64::MAX;
                let mut last_al_len = 0usize;
                let mut seen_gen = 0u64;
                loop {
                    let (job, out_ptr) = {
                        let mut st = sh.state.lock().unwrap();
                        while !st.shutdown && st.generation == seen_gen {
                            st = sh.cv_work.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        seen_gen = st.generation;
                        let j = match st.job.as_ref() {
                            Some(j) => Arc::clone(j),
                            None => continue,
                        };
                        (j, st.out_ptr)
                    };

                    let n = job.rows.len();
                    let rb = job.row_bytes;
                    let mut local_err: Option<String> = None;

                    // Lock-free dynamic work-stealing across workers (eliminates stragglers & wasted wakeups!)
                    loop {
                        let k = sh.next_idx.fetch_add(1, Ordering::AcqRel);
                        if k >= n {
                            break;
                        }
                        let row = job.rows[k];
                        let dst_slice = unsafe {
                            std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(k * rb), rb)
                        };
                        let res = if sh.use_direct && rb <= 4096 {
                            let off = job.base_offset + row * (rb as u64);
                            let al_off = off & !4095u64;
                            let sub = (off - al_off) as usize;
                            let need = if sub + rb <= 4096 { 4096 } else { 8192 };
                            if al_off == last_al_off && last_al_len >= sub + rb {
                                dst_slice.copy_from_slice(&aligned.0[sub..sub + rb]);
                                Ok(())
                            } else {
                                let r = pread_row_direct_or_buffered(
                                    &sh.file,
                                    true,
                                    job.base_offset,
                                    row,
                                    rb,
                                    dst_slice,
                                    &mut aligned,
                                );
                                if r.is_ok() {
                                    last_al_off = al_off;
                                    last_al_len = need;
                                }
                                r
                            }
                        } else {
                            pread_row_direct_or_buffered(
                                &sh.file,
                                sh.use_direct,
                                job.base_offset,
                                row,
                                rb,
                                dst_slice,
                                &mut aligned,
                            )
                        };
                        if let Err(e) = res {
                            if local_err.is_none() {
                                local_err = Some(e);
                            }
                        }
                        if sh.remaining_items.fetch_sub(1, Ordering::AcqRel) == 1 {
                            let _st = sh.state.lock().unwrap();
                            sh.cv_done.notify_one();
                        }
                    }

                    if let Some(err) = local_err {
                        let mut st = sh.state.lock().unwrap();
                        if st.first_err.is_none() {
                            st.first_err = Some(err);
                        }
                    }
                }
            }));
        }
        Self { shared, n_workers, handles, inflight: false }
    }

    fn submit(&mut self, sorted_rows: Vec<u64>, row_bytes: usize, base_offset: u64) {
        debug_assert!(!self.inflight);
        let n = sorted_rows.len();
        if n == 0 {
            return;
        }
        let n_active = n.min(self.n_workers).max(1);
        let out = vec![0u8; n * row_bytes];
        let out_ptr = out.as_ptr() as usize;
        let job = Arc::new(BatchJob {
            rows: sorted_rows,
            out,
            row_bytes,
            base_offset,
            n_active,
        });
        self.shared.next_idx.store(0, Ordering::Release);
        self.shared.remaining_items.store(n, Ordering::Release);
        {
            let mut st = self.shared.state.lock().unwrap();
            st.first_err = None;
            st.out_ptr = out_ptr;
            st.job = Some(job);
            st.generation += 1;
            // Single FUTEX_WAKE syscall: avoid 16-48 sequential notify_one() syscalls on miss batches!
            if n_active <= 2 {
                for _ in 0..n_active {
                    self.shared.cv_work.notify_one();
                }
            } else {
                self.shared.cv_work.notify_all();
            }
        }
        self.inflight = true;
    }

    fn wait_finish(&mut self) -> Result<(Vec<u64>, Vec<u8>), String> {
        if !self.inflight {
            return Ok((Vec::new(), Vec::new()));
        }
        let spin_start = Instant::now();
        while self.shared.remaining_items.load(Ordering::Acquire) > 0 {
            if spin_start.elapsed() >= Duration::from_micros(150) {
                let mut st = self.shared.state.lock().unwrap();
                while self.shared.remaining_items.load(Ordering::Acquire) > 0 {
                    st = self.shared.cv_done.wait(st).unwrap();
                }
                break;
            }
            std::hint::spin_loop();
        }
        self.inflight = false;
        let mut st = self.shared.state.lock().unwrap();
        let err = st.first_err.take();
        let job = st.job.take();
        drop(st);
        if let Some(e) = err {
            return Err(e);
        }
        if let Some(arc_job) = job {
            let mut j = arc_job;
            loop {
                match Arc::try_unwrap(j) {
                    Ok(bj) => return Ok((bj.rows, bj.out)),
                    Err(still) => {
                        j = still;
                        std::hint::spin_loop();
                    }
                }
            }
        }
        Ok((Vec::new(), Vec::new()))
    }
}

impl Drop for PleWorkerPool {
    fn drop(&mut self) {
        if self.inflight {
            let _ = self.wait_finish();
        }
        {
            let mut st = self.shared.state.lock().unwrap();
            st.shutdown = true;
            self.shared.cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub struct PlePreadCache {
    pub shard_path: PathBuf,
    file: Arc<File>,
    use_direct: bool,
    pool: Option<PleWorkerPool>,
    pub base_offset: u64,
    pub row_bytes: usize,
    pub num_rows: usize,
    pub width: usize,
    pub ggml_type_name: &'static str,
    pub cache_slots: usize,
    set_mask: usize,
    evict_ctr: usize,
    tags: Vec<u64>,
    data: Vec<u8>,
    pub hits: u64,
    pub misses: u64,
    pub prefetch_hits: u64,
}

impl PlePreadCache {
    /// Open directly from a parsed multi-shard `GgufModel`, locating `per_layer_token_embd.weight`.
    pub fn from_gguf(gguf: &GgufModel, cache_mb: usize) -> Result<Self, String> {
        let info = gguf
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or_else(|| "GGUF missing 'per_layer_token_embd.weight'".to_string())?;
        if info.shape.len() != 2 {
            return Err(format!(
                "expected 2D per_layer_token_embd.weight, got shape {:?}",
                info.shape
            ));
        }
        let num_rows = info.shape[0] as usize;
        let width = info.shape[1] as usize;
        let row_bytes = info.ggml_type.nbytes_for_numel(width as u64)? as usize;
        let expected_total = (num_rows as u64) * (row_bytes as u64);
        if expected_total != info.nbytes {
            return Err(format!(
                "PLE size mismatch: {} * {} = {} != {}",
                num_rows, row_bytes, expected_total, info.nbytes
            ));
        }
        let cache_slots = if cache_mb == 0 {
            0
        } else {
            let target_bytes = cache_mb * 1024 * 1024;
            let raw_slots = target_bytes / (row_bytes + 8);
            1usize << (usize::BITS - 1 - raw_slots.max(1).leading_zeros())
        };
        let mut c = Self::open(&info.shard_path, info.abs_file_offset, row_bytes, num_rows, cache_slots)?;
        c.width = width;
        c.ggml_type_name = info.ggml_type.name();
        let actual_mb = (c.cache_slots * (c.row_bytes + 8)) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[qwen4-rs ple] Opened {} ({} rows × {}B, O_DIRECT={}): 4-way RAM cache = {} slots ({:.1} MiB, req={} MiB)",
            c.ggml_type_name, c.num_rows, c.row_bytes, c.use_direct, c.cache_slots, actual_mb, cache_mb
        );
        Ok(c)
    }

    pub fn open(
        path: &Path,
        base_offset: u64,
        row_bytes: usize,
        num_rows: usize,
        cache_slots_pow2: usize,
    ) -> Result<Self, String> {
        // Prefer O_DIRECT (ZERO page-cache allocation -> ZERO swap thrashing under 10+ GiB pinned GPU RAM!)
        let (file, use_direct) = match OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
            Ok(f) => {
                // Probe 1 aligned read to make sure underlying fs supports O_DIRECT cleanly
                let mut probe = AlignedDirectBuf([0u8; 8192]);
                if f.read_at(&mut probe.0[..4096], 0).is_ok() {
                    (f, true)
                } else {
                    let fb = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
                    unsafe { let _ = posix_fadvise(fb.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM); }
                    (fb, false)
                }
            }
            Err(_) => {
                let fb = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
                unsafe { let _ = posix_fadvise(fb.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM); }
                (fb, false)
            }
        };
        let file = Arc::new(file);
        let slots = if cache_slots_pow2 == 0 {
            0
        } else {
            cache_slots_pow2.next_power_of_two().max(4)
        };
        let n_sets = slots / 4;
        let pool = Some(PleWorkerPool::new(Arc::clone(&file), use_direct, 24));
        Ok(Self {
            shard_path: path.to_path_buf(),
            file,
            use_direct,
            pool,
            base_offset,
            row_bytes,
            num_rows,
            width: 0,
            ggml_type_name: "RAW",
            cache_slots: slots,
            set_mask: n_sets.saturating_sub(1),
            evict_ctr: 0,
            tags: vec![EMPTY_TAG; slots],
            data: vec![0u8; slots * row_bytes],
            hits: 0,
            misses: 0,
            prefetch_hits: 0,
        })
    }

    /// 4-way set-associative lookup (4 adjacent `u64` tags = 32B half-cache-line -> ~0 conflict misses!).
    #[inline]
    fn lookup_slot(&self, row_idx: u64) -> Option<usize> {
        if self.tags.is_empty() {
            return None;
        }
        let base = (((row_idx.wrapping_mul(HASH_MULT) >> 32) as usize) & self.set_mask) * 4;
        for w in 0..4 {
            if self.tags[base + w] == row_idx {
                return Some(base + w);
            }
        }
        None
    }

    #[inline]
    fn insert_row(&mut self, row_idx: u64, row_data: &[u8]) {
        if self.tags.is_empty() {
            return;
        }
        let rb = self.row_bytes;
        let base = (((row_idx.wrapping_mul(HASH_MULT) >> 32) as usize) & self.set_mask) * 4;
        let mut target = None;
        for w in 0..4 {
            let t = self.tags[base + w];
            if t == row_idx || t == EMPTY_TAG {
                target = Some(base + w);
                break;
            }
        }
        let s = match target {
            Some(idx) => idx,
            None => {
                let w = self.evict_ctr & 3;
                self.evict_ctr = self.evict_ctr.wrapping_add(1);
                base + w
            }
        };
        self.tags[s] = row_idx;
        self.data[s * rb..(s + 1) * rb].copy_from_slice(row_data);
    }

    /// Populate cache from any completed background `prefetch_rows()` call.
    pub fn drain_prefetch(&mut self) -> Result<(), String> {
        let Some(ref mut pool) = self.pool else {
            return Ok(());
        };
        if !pool.inflight {
            return Ok(());
        }
        let (rows, out) = pool.wait_finish()?;
        let rb = self.row_bytes;
        if !self.tags.is_empty() {
            for (k, &row) in rows.iter().enumerate() {
                self.insert_row(row, &out[k * rb..(k + 1) * rb]);
                self.prefetch_hits += 1;
            }
        }
        Ok(())
    }

    /// Asynchronously prefetch uncached row indices into `PlePreadCache` in parallel with GPU `draft`!
    pub fn prefetch_rows(&mut self, row_indices: &[u64]) -> Result<(), String> {
        self.drain_prefetch()?;
        if row_indices.is_empty() || self.tags.is_empty() {
            return Ok(());
        }
        let mut cold: Vec<u64> = Vec::new();
        for &row in row_indices {
            if (row as usize) >= self.num_rows {
                continue;
            }
            if self.lookup_slot(row).is_none() {
                cold.push(row);
            }
        }
        if cold.is_empty() {
            return Ok(());
        }
        cold.sort_unstable();
        cold.dedup();
        if let Some(ref mut pool) = self.pool {
            pool.submit(cold, self.row_bytes, self.base_offset);
        }
        Ok(())
    }

    /// Fetch a batch of PLE row indices into `dst` (`row_indices.len() * row_bytes`),
    /// draining any async prefetch first, hitting the 4-way flat RAM cache, and issuing sorted/deduped
    /// QD=24 `O_DIRECT` parallel `pread` for cold misses.
    pub fn fetch_rows(&mut self, row_indices: &[u64], dst: &mut [u8]) -> Result<(), String> {
        self.drain_prefetch()?;
        let rb = self.row_bytes;
        if dst.len() < row_indices.len() * rb {
            return Err("destination buffer too small for PLE rows".to_string());
        }

        let mut cold_out: Vec<(usize, u64)> = Vec::new();
        for (i, &row) in row_indices.iter().enumerate() {
            if (row as usize) >= self.num_rows {
                return Err(format!("PLE row {} >= num_rows {}", row, self.num_rows));
            }
            if let Some(s) = self.lookup_slot(row) {
                self.hits += 1;
                dst[i * rb..(i + 1) * rb].copy_from_slice(&self.data[s * rb..(s + 1) * rb]);
                continue;
            }
            self.misses += 1;
            cold_out.push((i, row));
        }

        if cold_out.is_empty() {
            return Ok(());
        }

        // Sort + deduplicate cold rows by ascending NVMe LBA!
        let mut unique_rows: Vec<u64> = cold_out.iter().map(|&(_, r)| r).collect();
        unique_rows.sort_unstable();
        unique_rows.dedup();

        if unique_rows.len() >= 2 {
            if let Some(ref mut pool) = self.pool {
                pool.submit(unique_rows, rb, self.base_offset);
                let (rows, out) = pool.wait_finish()?;
                for (k, &row) in rows.iter().enumerate() {
                    self.insert_row(row, &out[k * rb..(k + 1) * rb]);
                }
                for &(out_i, row) in &cold_out {
                    if let Ok(k) = rows.binary_search(&row) {
                        dst[out_i * rb..(out_i + 1) * rb].copy_from_slice(&out[k * rb..(k + 1) * rb]);
                    }
                }
                return Ok(());
            }
        }

        let mut aligned = AlignedDirectBuf([0u8; 8192]);
        for (out_i, row) in cold_out {
            pread_row_direct_or_buffered(
                &self.file,
                self.use_direct,
                self.base_offset,
                row,
                rb,
                &mut dst[out_i * rb..(out_i + 1) * rb],
                &mut aligned,
            )?;
            let row_slice = dst[out_i * rb..(out_i + 1) * rb].to_vec();
            self.insert_row(row, &row_slice);
        }
        Ok(())
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Exact bit-for-bit port of `tinygrad.llm.model.PLELayer.write_rows` / `ple_cache.compute_ple_row_ids`.
/// Returns `n_toks * vocab_sizes.len()` flat row indices in token-major, head-minor order.
pub fn compute_ple_row_ids(
    multipliers: &[u64],
    vocab_sizes: &[u64],
    offset: u64,
    pad: i32,
    cut_at_pad: bool,
    tokens: &[i32],
    start_pos: usize,
    n_toks: usize,
) -> Vec<u64> {
    let n = multipliers.len();
    let n_v = vocab_sizes.len();
    if n < 2 || n_v == 0 || n_toks == 0 {
        return Vec::new();
    }
    let mut offsets = Vec::with_capacity(n_v);
    let mut acc_off = offset;
    for &v in vocab_sizes {
        offsets.push(acc_off);
        acc_off += v;
    }
    let mut out = Vec::with_capacity(n_toks * n_v);
    let mut hashes = vec![0u128; n - 1];
    for p in start_pos..(start_pos + n_toks) {
        let mut h_acc = 0u128;
        for i in 0..n {
            let tok = if p < i {
                pad
            } else if cut_at_pad && tokens[(p - i)..p].contains(&pad) {
                pad
            } else {
                tokens[p - i]
            };
            let prod = (tok as i64 as u128).wrapping_mul(multipliers[i] as u128);
            if i == 0 {
                h_acc = prod;
            } else {
                h_acc ^= prod;
                hashes[i - 1] = h_acc;
            }
        }
        for j in 0..n_v {
            let h = hashes[j * (n - 1) / n_v];
            let v = vocab_sizes[j] as u128;
            out.push((h % v) as u64 + offsets[j]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bench_ple_o_direct_cpu() {
        let path = Path::new("/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        if !path.exists() {
            return;
        }
        let gguf = crate::weights::GgufModel::open(path).unwrap();
        let mut ple = PlePreadCache::from_gguf(&gguf, 32).unwrap();
        assert!(ple.use_direct, "expected O_DIRECT on NVMe GGUF");
        let mut dst = vec![0u8; 64 * ple.row_bytes];
        let mut state: u64 = 0xfeedfacecafebeef;
        let mut times = Vec::new();
        for r in 0..15 {
            if r > 0 {
                let s0 = Instant::now();
                while s0.elapsed() < Duration::from_millis(5) {
                    std::hint::spin_loop();
                }
            }
            let mut rids = Vec::with_capacity(64);
            for _ in 0..64 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                rids.push((state >> 16) % (ple.num_rows as u64));
            }
            let t0 = Instant::now();
            ple.fetch_rows(&rids, &mut dst).unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "[PLE O_DIRECT CPU BENCH] use_direct={} 64 cold rows: med={:.2} ms min={:.2} ms max={:.2} ms",
            ple.use_direct, times[times.len() / 2], times[0], *times.last().unwrap()
        );
    }

    #[test]
    fn test_compute_ple_row_ids_matches_python_qwen4() {
        let mults = [23703573157769u64, 20109073645365, 8052911324071];
        let vsizes = [
            10000019u64, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
        ];
        let pad = 248044i32;
        let toks = [151644i32, 872, 198, 248044, 42, 99];
        let flat = compute_ple_row_ids(&mults, &vsizes, 0, pad, true, &toks, 0, toks.len());
        assert_eq!(flat.len(), 6 * 16);
        assert_eq!(&flat[0..4], &[8772531, 15938383, 26552516, 35667888]);
        assert_eq!(&flat[3 * 16..3 * 16 + 4], &[5769233, 19722022, 29821605, 34340215]);
        assert_eq!(&flat[4 * 16..4 * 16 + 4], &[5998820, 14601799, 24612208, 37333136]);
        assert_eq!(&flat[5 * 16..5 * 16 + 4], &[9794629, 12793134, 24056959, 30028940]);
    }
}
