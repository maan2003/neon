//! Safe Rust wrapper around the statically linked C11 `libnemo_nvme.a`
//! (`io_uring` + lock-free `O_DIRECT` pthread `pread` pool).

#![allow(dead_code)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

pub const PAGE_SIZE: usize = 4096;
pub const NUM_MOE_LAYERS: usize = 28;
pub const EXPERTS_PER_LAYER: usize = 512;
pub const TOTAL_EXPERTS: usize = NUM_MOE_LAYERS * EXPERTS_PER_LAYER; // 14,336

/// Locked packed MoE expert slot sizes (4096-byte aligned for O_DIRECT / io_uring).
pub const EXPERT_RAW_BYTES_K3: usize = 2_378_752;
pub const EXPERT_SLOT_BYTES_K3: usize = 2_379_776; // 581 * 4096
pub const EXPERT_RAW_BYTES_K2: usize = 1_592_320;
pub const EXPERT_SLOT_BYTES_K2: usize = 1_593_344; // 389 * 4096

#[inline]
pub const fn expert_slot_index(moe_layer_idx: usize, eid: usize, experts_per_layer: usize) -> u64 {
    (moe_layer_idx * experts_per_layer + eid) as u64
}

#[repr(C)]
struct NemoNvmeCtx {
    _private: [u8; 0],
}

extern "C" {
    fn nemo_nvme_open(
        path: *const c_char,
        slot_bytes: usize,
        n_threads: c_int,
        prefer_uring: c_int,
    ) -> *mut NemoNvmeCtx;
    fn nemo_nvme_close(ctx: *mut NemoNvmeCtx);
    fn nemo_nvme_backend(ctx: *mut NemoNvmeCtx) -> *const c_char;
    fn nemo_nvme_is_direct(ctx: *mut NemoNvmeCtx) -> c_int;
    fn nemo_nvme_num_threads(ctx: *mut NemoNvmeCtx) -> c_int;
    fn nemo_nvme_submit_batch(
        ctx: *mut NemoNvmeCtx,
        slot_indices: *const u64,
        dst_ptrs: *const *mut c_void,
        count: c_int,
    ) -> u64;
    fn nemo_nvme_submit_batch_prio(
        ctx: *mut NemoNvmeCtx,
        slot_indices: *const u64,
        dst_ptrs: *const *mut c_void,
        count: c_int,
        low_prio: c_int,
    ) -> u64;
    fn nemo_nvme_cancel_batch(ctx: *mut NemoNvmeCtx, batch_id: u64) -> c_int;
    fn nemo_nvme_poll_batch(ctx: *mut NemoNvmeCtx, batch_id: u64) -> c_int;
    fn nemo_nvme_wait_batch(ctx: *mut NemoNvmeCtx, batch_id: u64) -> c_int;
    fn nemo_nvme_alloc_aligned(nbytes: usize) -> *mut c_void;
    fn nemo_nvme_free_aligned(p: *mut c_void);
}

/// 4096-byte page-aligned host memory buffer backed by `nemo_nvme_alloc_aligned`.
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
        let p = unsafe { nemo_nvme_alloc_aligned(nbytes) };
        if p.is_null() {
            return Err(format!(
                "nemo_nvme_alloc_aligned({}) failed: {}",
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

    pub fn slot_ptr(&self, slot_idx: usize, slot_bytes: usize) -> Result<*mut u8, String> {
        let off = slot_idx
            .checked_mul(slot_bytes)
            .ok_or_else(|| "slot offset overflow".to_string())?;
        if off + slot_bytes > self.nbytes {
            return Err(format!(
                "slot {} ({}..{}) out of bounds ({})",
                slot_idx,
                off,
                off + slot_bytes,
                self.nbytes
            ));
        }
        Ok(unsafe { self.ptr.add(off) })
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
                nemo_nvme_free_aligned(self.ptr as *mut c_void);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Async NVMe expert slot reader backed by `libnemo_nvme.a`.
pub struct NvmeExpertStreamer {
    ctx: *mut NemoNvmeCtx,
    pub path: String,
    pub slot_bytes: usize,
}

unsafe impl Send for NvmeExpertStreamer {}
unsafe impl Sync for NvmeExpertStreamer {}

impl NvmeExpertStreamer {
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
            nemo_nvme_open(
                c_path.as_ptr(),
                slot_bytes,
                n_threads as c_int,
                if prefer_uring { 1 } else { 0 },
            )
        };
        if ctx.is_null() {
            return Err(format!(
                "nemo_nvme_open('{}', slot_bytes={}) failed: {}",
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

    pub fn backend(&self) -> &str {
        if self.ctx.is_null() {
            return "closed";
        }
        let p = unsafe { nemo_nvme_backend(self.ctx) };
        if p.is_null() {
            return "unknown";
        }
        unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("unknown")
    }

    pub fn is_direct(&self) -> bool {
        if self.ctx.is_null() {
            return false;
        }
        unsafe { nemo_nvme_is_direct(self.ctx) != 0 }
    }

    pub fn num_threads(&self) -> i32 {
        if self.ctx.is_null() {
            return 0;
        }
        unsafe { nemo_nvme_num_threads(self.ctx) as i32 }
    }

    /// Submit a non-blocking high-priority batch of exact layer miss reads (`hi_ring`).
    ///
    /// # Safety
    /// Every pointer in `dst_ptrs` must remain valid and writable for `self.slot_bytes` bytes
    /// until `wait_batch(bid)` returns.
    pub unsafe fn submit_batch(&self, slots: &[u64], dst_ptrs: &[*mut u8]) -> Result<u64, String> {
        self.submit_batch_with_prio(slots, dst_ptrs, false)
    }

    /// Submit a non-blocking low-priority speculative prefetch batch (`lo_ring`).
    /// Workers always drain `hi_ring` exact misses before starting `lo_ring` stripes.
    ///
    /// # Safety
    /// Every pointer in `dst_ptrs` must remain valid and writable for `self.slot_bytes` bytes
    /// until `wait_batch(bid)` returns (even if `cancel_batch(bid)` is called!).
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
            nemo_nvme_submit_batch_prio(self.ctx, std::ptr::null(), std::ptr::null(), 0, lp)
        } else {
            nemo_nvme_submit_batch_prio(
                self.ctx,
                slots.as_ptr(),
                dst_ptrs.as_ptr() as *const *mut c_void,
                n,
                lp,
            )
        };
        if bid == 0 {
            return Err(format!(
                "nemo_nvme_submit_batch_prio(count={}, low_prio={}) failed: {}",
                n,
                lp,
                std::io::Error::last_os_error()
            ));
        }
        Ok(bid)
    }

    /// Lock-free atomic cancellation of an in-flight batch (skips remaining unstarted stripes).
    /// Caller MUST still eventually reap `batch_id` via `wait_batch(batch_id)` before freeing buffers.
    pub fn cancel_batch(&self, batch_id: u64) {
        if !self.ctx.is_null() && batch_id != 0 {
            unsafe {
                let _ = nemo_nvme_cancel_batch(self.ctx, batch_id);
            }
        }
    }

    /// Non-blocking check: `Ok(true)` if finished, `Ok(false)` if still in-flight, `Err` on failure.
    pub fn poll_batch(&self, batch_id: u64) -> Result<bool, String> {
        if self.ctx.is_null() {
            return Err("NvmeExpertStreamer is closed".to_string());
        }
        let rc = unsafe { nemo_nvme_poll_batch(self.ctx, batch_id) };
        if rc < 0 {
            return Err(format!(
                "nemo_nvme_poll_batch({}) failed: {}",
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
        let rc = unsafe { nemo_nvme_wait_batch(self.ctx, batch_id) };
        if rc < 0 {
            return Err(format!(
                "nemo_nvme_wait_batch({}) failed: {}",
                batch_id,
                std::io::Error::from_raw_os_error(-rc)
            ));
        }
        Ok(())
    }

    /// Convenience synchronous submit + wait.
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
                nemo_nvme_close(self.ctx);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    pub fn make_slot_pattern(slot_idx: u64, slot_bytes: usize) -> Vec<u8> {
        let mut out = vec![((slot_idx.wrapping_mul(37).wrapping_add(11)) & 0xff) as u8; slot_bytes];
        out[0..8].copy_from_slice(&slot_idx.to_le_bytes());
        out[8..16].copy_from_slice(&0x4E45_4D4F_4348_4F4Eu64.to_le_bytes());
        out[16..24].copy_from_slice(&(slot_bytes as u64).to_le_bytes());
        out[24..32].copy_from_slice(&(slot_idx ^ 0xA5A5_A5A5_A5A5_A5A5u64).to_le_bytes());
        let tail = slot_bytes - 16;
        out[tail..tail + 8].copy_from_slice(&slot_idx.wrapping_mul(1_315_423_911).to_le_bytes());
        out[tail + 8..tail + 16].copy_from_slice(&0xCAFE_BABE_DEAD_BEEFu64.to_le_bytes());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::make_slot_pattern;
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "nemochonk_rs_{}_{}_{}.bin",
            tag,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn test_libnemo_nvme_roundtrip_pread_and_uring() {
        // Use 256 KiB (> 128 KiB BIO stripe size!) to exercise multi-stripe parallel reads in nemo_nvme.c
        let slot_bytes = 64 * PAGE_SIZE; // 262,144 B
        let n_slots = 12usize;
        let path = temp_path("nvme_rt");
        {
            let mut f = File::create(&path).unwrap();
            for s in 0..n_slots {
                f.write_all(&make_slot_pattern(s as u64, slot_bytes)).unwrap();
            }
            f.sync_all().unwrap();
        }

        for prefer_uring in [false, true] {
            let st = NvmeExpertStreamer::open(&path, slot_bytes, 6, prefer_uring).unwrap();
            if !prefer_uring {
                assert_eq!(st.backend(), "pread_pool");
                assert_eq!(st.num_threads(), 6);
            }

            // 1. Empty batch
            let empty_bid = unsafe { st.submit_batch(&[], &[]).unwrap() };
            assert!(empty_bid > 0);
            assert!(st.poll_batch(empty_bid).unwrap());
            st.wait_batch(empty_bid).unwrap();
            // Re-waiting a reaped batch must fail cleanly
            assert!(st.wait_batch(empty_bid).is_err());

            // 2. Non-sequential aligned batch read + poll + wait + byte-exact verification
            let req_slots: Vec<u64> = vec![11, 0, 6, 3, 9, 1];
            let buf = AlignedBuffer::new(req_slots.len() * slot_bytes).unwrap();
            assert_eq!(buf.addr() % PAGE_SIZE, 0);
            let dsts: Vec<*mut u8> = (0..req_slots.len())
                .map(|i| buf.slot_ptr(i, slot_bytes).unwrap())
                .collect();
            let bid = unsafe { st.submit_batch(&req_slots, &dsts).unwrap() };
            while !st.poll_batch(bid).unwrap() {
                std::thread::yield_now();
            }
            st.wait_batch(bid).unwrap();
            for (i, &sidx) in req_slots.iter().enumerate() {
                let got = &buf.as_slice()[i * slot_bytes..(i + 1) * slot_bytes];
                let exp = make_slot_pattern(sidx, slot_bytes);
                assert_eq!(got, exp.as_slice(), "mismatch on slot {} (backend={})", sidx, st.backend());
            }

            // 3. Multi-batch async overlap
            let batch_a = [0u64, 2, 4, 8];
            let batch_b = [1u64, 5, 7, 10];
            let obuf = AlignedBuffer::new(8 * slot_bytes).unwrap();
            let dsts_a: Vec<*mut u8> = (0..4).map(|i| obuf.slot_ptr(i, slot_bytes).unwrap()).collect();
            let dsts_b: Vec<*mut u8> = (4..8).map(|i| obuf.slot_ptr(i, slot_bytes).unwrap()).collect();
            let bid_a = unsafe { st.submit_batch(&batch_a, &dsts_a).unwrap() };
            let bid_b = unsafe { st.submit_batch(&batch_b, &dsts_b).unwrap() };
            st.wait_batch(bid_a).unwrap();
            st.wait_batch(bid_b).unwrap();
            for (i, &sidx) in batch_a.iter().enumerate() {
                assert_eq!(
                    &obuf.as_slice()[i * slot_bytes..(i + 1) * slot_bytes],
                    make_slot_pattern(sidx, slot_bytes).as_slice()
                );
            }
            for (i, &sidx) in batch_b.iter().enumerate() {
                assert_eq!(
                    &obuf.as_slice()[(4 + i) * slot_bytes..(5 + i) * slot_bytes],
                    make_slot_pattern(sidx, slot_bytes).as_slice()
                );
            }

            // 4. Unaligned destination fallback
            let ubuf = AlignedBuffer::new(slot_bytes + PAGE_SIZE).unwrap();
            let unaligned = unsafe { ubuf.as_ptr().add(19) as *mut u8 };
            unsafe {
                st.read_batch(&[5], &[unaligned]).unwrap();
            }
            let got_u = unsafe { std::slice::from_raw_parts(unaligned, slot_bytes) };
            assert_eq!(got_u, make_slot_pattern(5, slot_bytes).as_slice());
        }

        let _ = std::fs::remove_file(&path);
    }
}
