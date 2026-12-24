//! Safe Rust wrapper around the statically linked C11 `libdsv41_nvme.a`
//! (`io_uring` + lock-free 24-thread 128 KiB chunked `O_DIRECT` pthread `pread` pool)
//! supporting both variable-size `(file_offset, byte_len)` reads for DeepSeek-V4.1
//! variable-K `experts.bin` blobs and fixed-size slot reads.

#![allow(dead_code)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

pub const PAGE_SIZE: usize = 4096;
pub const NUM_ROUTED_LAYERS: usize = 40;
pub const ROUTED_EXPERTS_PER_LAYER: usize = 384;
pub const TOTAL_ROUTED_EXPERTS: usize = NUM_ROUTED_LAYERS * ROUTED_EXPERTS_PER_LAYER; // 15,360
pub const NUM_MTP_LAYERS: usize = 3;
pub const MTP_EXPERTS_PER_LAYER: usize = 128;

#[inline]
pub const fn expert_slot_index(moe_layer_idx: usize, eid: usize, experts_per_layer: usize) -> u64 {
    (moe_layer_idx * experts_per_layer + eid) as u64
}

#[repr(C)]
struct Dsv41NvmeCtx {
    _private: [u8; 0],
}

extern "C" {
    fn dsv41_nvme_open(
        path: *const c_char,
        slot_bytes: usize,
        n_threads: c_int,
        prefer_uring: c_int,
    ) -> *mut Dsv41NvmeCtx;
    fn dsv41_nvme_close(ctx: *mut Dsv41NvmeCtx);
    fn dsv41_nvme_backend(ctx: *mut Dsv41NvmeCtx) -> *const c_char;
    fn dsv41_nvme_is_direct(ctx: *mut Dsv41NvmeCtx) -> c_int;
    fn dsv41_nvme_num_threads(ctx: *mut Dsv41NvmeCtx) -> c_int;
    fn dsv41_nvme_submit_batch_prio(
        ctx: *mut Dsv41NvmeCtx,
        slot_indices: *const u64,
        dst_ptrs: *const *mut c_void,
        count: c_int,
        low_prio: c_int,
    ) -> u64;
    fn dsv41_nvme_submit_ranges_prio(
        ctx: *mut Dsv41NvmeCtx,
        offsets: *const u64,
        lengths: *const usize,
        dst_ptrs: *const *mut c_void,
        count: c_int,
        low_prio: c_int,
    ) -> u64;
    fn dsv41_nvme_cancel_batch(ctx: *mut Dsv41NvmeCtx, batch_id: u64) -> c_int;
    fn dsv41_nvme_poll_batch(ctx: *mut Dsv41NvmeCtx, batch_id: u64) -> c_int;
    fn dsv41_nvme_wait_batch(ctx: *mut Dsv41NvmeCtx, batch_id: u64) -> c_int;
    fn dsv41_nvme_alloc_aligned(nbytes: usize) -> *mut c_void;
    fn dsv41_nvme_free_aligned(p: *mut c_void);
}

/// 4096-byte page-aligned host memory buffer backed by `dsv41_nvme_alloc_aligned`.
pub struct AlignedBuffer {
    ptr: *mut u8,
    nbytes: usize,
}

unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub fn new(nbytes: usize) -> Result<Self, String> {
        if nbytes == 0 {
            return Err("AlignedBuffer size must be > 0".to_string());
        }
        let p = unsafe { dsv41_nvme_alloc_aligned(nbytes) };
        if p.is_null() {
            return Err(format!(
                "dsv41_nvme_alloc_aligned({}) failed: {}",
                nbytes,
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self {
            ptr: p as *mut u8,
            nbytes,
        })
    }

    #[inline]
    pub fn addr(&self) -> usize {
        self.ptr as usize
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nbytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nbytes == 0
    }

    pub fn byte_ptr(&self, offset: usize, len: usize) -> Result<*mut u8, String> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| "byte_ptr offset overflow".to_string())?;
        if end > self.nbytes {
            return Err(format!(
                "range {}..{} out of bounds ({})",
                offset, end, self.nbytes
            ));
        }
        Ok(unsafe { self.ptr.add(offset) })
    }

    pub fn slot_ptr(&self, slot_idx: usize, slot_bytes: usize) -> Result<*mut u8, String> {
        let off = slot_idx
            .checked_mul(slot_bytes)
            .ok_or_else(|| "slot offset overflow".to_string())?;
        self.byte_ptr(off, slot_bytes)
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.nbytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.nbytes) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                dsv41_nvme_free_aligned(self.ptr as *mut c_void);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Async NVMe expert reader backed by `libdsv41_nvme.a`.
/// Supports both variable-size `(file_offset, byte_len)` batches (`open_variable`)
/// and fixed-slot batches (`open`).
pub struct NvmeExpertStreamer {
    ctx: *mut Dsv41NvmeCtx,
    pub path: String,
    pub slot_bytes: usize,
}

unsafe impl Send for NvmeExpertStreamer {}
unsafe impl Sync for NvmeExpertStreamer {}

impl NvmeExpertStreamer {
    /// Open `path` in fixed-slot mode (`slot_bytes > 0`) or variable-range mode (`slot_bytes == 0`).
    pub fn open(
        path: &Path,
        slot_bytes: usize,
        n_threads: i32,
        prefer_uring: bool,
    ) -> Result<Self, String> {
        let path_str = path.to_string_lossy().into_owned();
        let c_path = CString::new(path_str.as_str())
            .map_err(|_| format!("invalid NUL in path '{}'", path_str))?;
        let ctx = unsafe {
            dsv41_nvme_open(
                c_path.as_ptr(),
                slot_bytes,
                n_threads as c_int,
                if prefer_uring { 1 } else { 0 },
            )
        };
        if ctx.is_null() {
            return Err(format!(
                "dsv41_nvme_open('{}', slot_bytes={}) failed: {}",
                path_str,
                slot_bytes,
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self {
            ctx,
            path: path_str,
            slot_bytes,
        })
    }

    /// Open `path` for variable-size `(file_offset, byte_len)` 4096B-aligned O_DIRECT reads.
    /// Defaults to 24 worker threads when `n_threads <= 0`.
    pub fn open_variable(
        path: &Path,
        n_threads: i32,
        prefer_uring: bool,
    ) -> Result<Self, String> {
        Self::open(path, 0, n_threads, prefer_uring)
    }

    pub fn backend(&self) -> &str {
        if self.ctx.is_null() {
            return "closed";
        }
        let p = unsafe { dsv41_nvme_backend(self.ctx) };
        if p.is_null() {
            return "unknown";
        }
        unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("unknown")
    }

    pub fn is_direct(&self) -> bool {
        if self.ctx.is_null() {
            return false;
        }
        unsafe { dsv41_nvme_is_direct(self.ctx) != 0 }
    }

    pub fn num_threads(&self) -> i32 {
        if self.ctx.is_null() {
            return 0;
        }
        unsafe { dsv41_nvme_num_threads(self.ctx) as i32 }
    }

    /// Submit a non-blocking high-priority batch of variable-size `(offset, len)` reads (`hi_ring`).
    ///
    /// # Safety
    /// Every pointer `dst_ptrs[i]` must remain valid and writable for `lengths[i]` bytes
    /// until `wait_batch(bid)` returns.
    pub unsafe fn submit_ranges(
        &self,
        offsets: &[u64],
        lengths: &[usize],
        dst_ptrs: &[*mut u8],
    ) -> Result<u64, String> {
        self.submit_ranges_with_prio(offsets, lengths, dst_ptrs, false)
    }

    /// Submit a non-blocking low-priority speculative prefetch batch of variable-size reads (`lo_ring`).
    ///
    /// # Safety
    /// Every pointer `dst_ptrs[i]` must remain valid and writable for `lengths[i]` bytes
    /// until `wait_batch(bid)` returns (even if `cancel_batch(bid)` is called).
    pub unsafe fn submit_ranges_low_prio(
        &self,
        offsets: &[u64],
        lengths: &[usize],
        dst_ptrs: &[*mut u8],
    ) -> Result<u64, String> {
        self.submit_ranges_with_prio(offsets, lengths, dst_ptrs, true)
    }

    unsafe fn submit_ranges_with_prio(
        &self,
        offsets: &[u64],
        lengths: &[usize],
        dst_ptrs: &[*mut u8],
        low_prio: bool,
    ) -> Result<u64, String> {
        if self.ctx.is_null() {
            return Err("NvmeExpertStreamer is closed".to_string());
        }
        if offsets.len() != lengths.len() || offsets.len() != dst_ptrs.len() {
            return Err(format!(
                "mismatched range slice lengths: offsets={} lengths={} dst_ptrs={}",
                offsets.len(),
                lengths.len(),
                dst_ptrs.len()
            ));
        }
        let n = offsets.len() as c_int;
        let lp: c_int = if low_prio { 1 } else { 0 };
        let bid = if n == 0 {
            dsv41_nvme_submit_ranges_prio(
                self.ctx,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                lp,
            )
        } else {
            dsv41_nvme_submit_ranges_prio(
                self.ctx,
                offsets.as_ptr(),
                lengths.as_ptr(),
                dst_ptrs.as_ptr() as *const *mut c_void,
                n,
                lp,
            )
        };
        if bid == 0 {
            return Err(format!(
                "dsv41_nvme_submit_ranges_prio(count={}, low_prio={}) failed: {}",
                n,
                lp,
                std::io::Error::last_os_error()
            ));
        }
        Ok(bid)
    }

    /// Convenience synchronous variable-size range read.
    ///
    /// # Safety
    /// Same requirements as `submit_ranges`.
    pub unsafe fn read_ranges(
        &self,
        offsets: &[u64],
        lengths: &[usize],
        dst_ptrs: &[*mut u8],
    ) -> Result<(), String> {
        let bid = self.submit_ranges(offsets, lengths, dst_ptrs)?;
        self.wait_batch(bid)
    }

    /// Submit a non-blocking high-priority batch of fixed-size slot reads (`hi_ring`).
    ///
    /// # Safety
    /// Every pointer in `dst_ptrs` must remain valid and writable for `self.slot_bytes` bytes
    /// until `wait_batch(bid)` returns.
    pub unsafe fn submit_batch(&self, slots: &[u64], dst_ptrs: &[*mut u8]) -> Result<u64, String> {
        self.submit_batch_with_prio(slots, dst_ptrs, false)
    }

    /// Submit a non-blocking low-priority speculative prefetch batch of fixed-size slot reads (`lo_ring`).
    ///
    /// # Safety
    /// Every pointer in `dst_ptrs` must remain valid and writable for `self.slot_bytes` bytes
    /// until `wait_batch(bid)` returns.
    pub unsafe fn submit_batch_low_prio(
        &self,
        slots: &[u64],
        dst_ptrs: &[*mut u8],
    ) -> Result<u64, String> {
        self.submit_batch_with_prio(slots, dst_ptrs, true)
    }

    unsafe fn submit_batch_with_prio(
        &self,
        slots: &[u64],
        dst_ptrs: &[*mut u8],
        low_prio: bool,
    ) -> Result<u64, String> {
        if self.ctx.is_null() {
            return Err("NvmeExpertStreamer is closed".to_string());
        }
        if self.slot_bytes == 0 {
            return Err("submit_batch requires slot_bytes > 0; use submit_ranges in variable mode".to_string());
        }
        if slots.len() != dst_ptrs.len() {
            return Err(format!(
                "slots.len() ({}) != dst_ptrs.len() ({})",
                slots.len(),
                dst_ptrs.len()
            ));
        }
        let n = slots.len() as c_int;
        let lp: c_int = if low_prio { 1 } else { 0 };
        let bid = if n == 0 {
            dsv41_nvme_submit_batch_prio(self.ctx, std::ptr::null(), std::ptr::null(), 0, lp)
        } else {
            dsv41_nvme_submit_batch_prio(
                self.ctx,
                slots.as_ptr(),
                dst_ptrs.as_ptr() as *const *mut c_void,
                n,
                lp,
            )
        };
        if bid == 0 {
            return Err(format!(
                "dsv41_nvme_submit_batch_prio(count={}, low_prio={}) failed: {}",
                n,
                lp,
                std::io::Error::last_os_error()
            ));
        }
        Ok(bid)
    }

    /// Lock-free atomic cancellation of an in-flight batch (skips remaining unstarted stripes).
    /// Caller MUST still reap `batch_id` via `wait_batch(batch_id)` before freeing buffers.
    pub fn cancel_batch(&self, batch_id: u64) {
        if !self.ctx.is_null() && batch_id != 0 {
            unsafe {
                let _ = dsv41_nvme_cancel_batch(self.ctx, batch_id);
            }
        }
    }

    /// Non-blocking check: `Ok(true)` if finished, `Ok(false)` if still in-flight, `Err` on failure.
    pub fn poll_batch(&self, batch_id: u64) -> Result<bool, String> {
        if self.ctx.is_null() {
            return Err("NvmeExpertStreamer is closed".to_string());
        }
        let rc = unsafe { dsv41_nvme_poll_batch(self.ctx, batch_id) };
        if rc < 0 {
            return Err(format!(
                "dsv41_nvme_poll_batch({}) failed: {}",
                batch_id,
                std::io::Error::from_raw_os_error(-rc)
            ));
        }
        Ok(rc == 1)
    }

    /// Block until all reads in `batch_id` finish and reap the batch slot.
    pub fn wait_batch(&self, batch_id: u64) -> Result<(), String> {
        if self.ctx.is_null() {
            return Err("NvmeExpertStreamer is closed".to_string());
        }
        let rc = unsafe { dsv41_nvme_wait_batch(self.ctx, batch_id) };
        if rc < 0 {
            return Err(format!(
                "dsv41_nvme_wait_batch({}) failed: {}",
                batch_id,
                std::io::Error::from_raw_os_error(-rc)
            ));
        }
        Ok(())
    }

    /// Convenience synchronous fixed-slot read.
    ///
    /// # Safety
    /// Same requirements as `submit_batch`.
    pub unsafe fn read_batch(&self, slots: &[u64], dst_ptrs: &[*mut u8]) -> Result<(), String> {
        let bid = self.submit_batch(slots, dst_ptrs)?;
        self.wait_batch(bid)
    }
}

impl Drop for NvmeExpertStreamer {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                dsv41_nvme_close(self.ctx);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_pattern(tag: u64, nbytes: usize) -> Vec<u8> {
        let mut out = vec![((tag.wrapping_mul(41).wrapping_add(7)) & 0xff) as u8; nbytes];
        out[0..8].copy_from_slice(&tag.to_le_bytes());
        out[8..16].copy_from_slice(&0x4453_5634_3145_5850u64.to_le_bytes());
        out[16..24].copy_from_slice(&(nbytes as u64).to_le_bytes());
        let tail = nbytes - 16;
        out[tail..tail + 8].copy_from_slice(&tag.wrapping_mul(1_315_423_911).to_le_bytes());
        out[tail + 8..tail + 16].copy_from_slice(&0xCAFE_BABE_DEAD_BEEFu64.to_le_bytes());
        out
    }

    fn temp_path(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "dsv41_rs_{}_{}_{}.bin",
            tag,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn test_variable_range_and_fixed_slot_roundtrip() {
        // Variable 4K-aligned blobs spanning 1..96 pages (up to 384 KiB, exercising multi-128KiB stripes)
        let sizes = [
            4 * PAGE_SIZE,
            40 * PAGE_SIZE,
            64 * PAGE_SIZE,
            96 * PAGE_SIZE,
            16 * PAGE_SIZE,
            73 * PAGE_SIZE,
        ];
        let mut offsets = Vec::with_capacity(sizes.len());
        let mut blobs = Vec::with_capacity(sizes.len());
        let mut cur_off = 0u64;
        let path = temp_path("nvme_var");
        {
            let mut f = File::create(&path).unwrap();
            for (i, &sz) in sizes.iter().enumerate() {
                offsets.push(cur_off);
                let pat = make_pattern(i as u64, sz);
                f.write_all(&pat).unwrap();
                blobs.push(pat);
                cur_off += sz as u64;
            }
            f.sync_all().unwrap();
        }

        for prefer_uring in [false, true] {
            let st = NvmeExpertStreamer::open_variable(&path, 8, prefer_uring).unwrap();
            if !prefer_uring {
                assert_eq!(st.backend(), "pread_pool");
                assert_eq!(st.num_threads(), 8);
            }

            // 1. Empty range batch
            let eb = unsafe { st.submit_ranges(&[], &[], &[]).unwrap() };
            assert!(st.poll_batch(eb).unwrap());
            st.wait_batch(eb).unwrap();
            assert!(st.wait_batch(eb).is_err());

            // 2. Out-of-order variable-size reads
            let order = [5usize, 1, 3, 0, 4, 2];
            let req_offs: Vec<u64> = order.iter().map(|&i| offsets[i]).collect();
            let req_lens: Vec<usize> = order.iter().map(|&i| sizes[i]).collect();
            let total_bytes: usize = req_lens.iter().sum();
            let buf = AlignedBuffer::new(total_bytes).unwrap();
            assert_eq!(buf.addr() % PAGE_SIZE, 0);

            let mut dsts = Vec::with_capacity(order.len());
            let mut cursor = 0usize;
            for &len in &req_lens {
                dsts.push(buf.byte_ptr(cursor, len).unwrap());
                cursor += len;
            }

            let bid = unsafe { st.submit_ranges(&req_offs, &req_lens, &dsts).unwrap() };
            while !st.poll_batch(bid).unwrap() {
                std::thread::yield_now();
            }
            st.wait_batch(bid).unwrap();

            cursor = 0;
            for &idx in &order {
                let len = sizes[idx];
                assert_eq!(
                    &buf.as_slice()[cursor..cursor + len],
                    blobs[idx].as_slice(),
                    "variable-range mismatch on blob {} (backend={})",
                    idx,
                    st.backend()
                );
                cursor += len;
            }

            // 3. Unaligned destination fallback
            let ubuf = AlignedBuffer::new(sizes[3] + PAGE_SIZE).unwrap();
            let unaligned = unsafe { ubuf.as_ptr().add(23) as *mut u8 };
            unsafe {
                st.read_ranges(&[offsets[3]], &[sizes[3]], &[unaligned])
                    .unwrap();
            }
            let got = unsafe { std::slice::from_raw_parts(unaligned, sizes[3]) };
            assert_eq!(got, blobs[3].as_slice());
        }

        let _ = std::fs::remove_file(&path);
    }
}
