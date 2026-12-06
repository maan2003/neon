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


const ASYNC_QD: usize = 128;
const ASYNC_SLOT_STRIDE: usize = 8192;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux_async_io {
    use super::{pread_row_direct_or_buffered, AlignedDirectBuf, ASYNC_QD, ASYNC_SLOT_STRIDE};
    use std::fs::File;
    use std::os::raw::{c_int, c_long, c_uint, c_ulong, c_void};
    use std::os::unix::io::AsRawFd;
    use std::sync::atomic::{AtomicU32, Ordering};

    const SYS_IO_SETUP: c_long = 206;
    const SYS_IO_DESTROY: c_long = 207;
    const SYS_IO_GETEVENTS: c_long = 208;
    const SYS_IO_SUBMIT: c_long = 209;
    const SYS_IO_URING_SETUP: c_long = 425;
    const SYS_IO_URING_ENTER: c_long = 426;

    const IOCB_CMD_PREAD: u16 = 0;

    const IORING_OP_READ: u8 = 22;
    const IORING_ENTER_GETEVENTS: c_uint = 1;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1;
    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x0800_0000;
    const IORING_OFF_SQES: i64 = 0x1000_0000;

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;
    const MAP_POPULATE: c_int = 0x8000;
    const MAP_FAILED: *mut u8 = (!0usize) as *mut u8;
    const EINTR: c_int = 4;

    unsafe extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
        fn mmap(
            addr: *mut u8,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut u8;
        fn munmap(addr: *mut u8, length: usize) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int;
        fn free(ptr: *mut c_void);
        fn __errno_location() -> *mut c_int;
    }

    #[inline]
    fn last_errno() -> c_int {
        unsafe { *__errno_location() }
    }

    struct AlignedSlab {
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: `AlignedSlab` uniquely owns a `posix_memalign`-allocated buffer freed only in `Drop`.
    unsafe impl Send for AlignedSlab {}

    impl AlignedSlab {
        fn alloc_4k(len: usize) -> Result<Self, String> {
            let mut raw: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { posix_memalign(&mut raw, 4096, len) };
            if rc != 0 || raw.is_null() {
                return Err(format!("posix_memalign(4096, {}) failed: rc={}", len, rc));
            }
            unsafe {
                std::ptr::write_bytes(raw as *mut u8, 0, len);
            }
            Ok(Self {
                ptr: raw as *mut u8,
                len,
            })
        }

        #[inline]
        fn slot_ptr(&self, slot: usize) -> *mut u8 {
            debug_assert!(slot < ASYNC_QD);
            unsafe { self.ptr.add(slot * ASYNC_SLOT_STRIDE) }
        }

        #[inline]
        fn slot_slice(&self, slot: usize, sub: usize, n: usize) -> &[u8] {
            debug_assert!(slot < ASYNC_QD && sub + n <= ASYNC_SLOT_STRIDE);
            unsafe { std::slice::from_raw_parts(self.ptr.add(slot * ASYNC_SLOT_STRIDE + sub), n) }
        }
    }

    impl Drop for AlignedSlab {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { free(self.ptr as *mut c_void) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    // ---- Linux Kernel io_uring ABI (verified against <linux/io_uring.h>) ----
    #[repr(C)]
    #[derive(Default)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        addr3: u64,
        pad2: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    struct IoUringBackend {
        ring_fd: c_int,
        sq_ptr: *mut u8,
        sq_mmap_len: usize,
        cq_ptr: *mut u8,
        cq_mmap_len: usize,
        single_mmap: bool,
        sqes: *mut IoUringSqe,
        sqes_mmap_len: usize,
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
        sq_mask: u32,
        cq_mask: u32,
    }

    unsafe impl Send for IoUringBackend {}

    impl IoUringBackend {
        fn try_new() -> Option<Self> {
            let mut params = IoUringParams::default();
            let fd = unsafe {
                syscall(
                    SYS_IO_URING_SETUP,
                    ASYNC_QD as c_uint,
                    &mut params as *mut IoUringParams,
                )
            };
            if fd < 0 {
                return None;
            }
            let ring_fd = fd as c_int;
            let sq_sz = (params.sq_off.array as usize) + (params.sq_entries as usize) * 4;
            let cq_sz = (params.cq_off.cqes as usize)
                + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
            let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            let sq_mmap_len = if single_mmap { sq_sz.max(cq_sz) } else { sq_sz };
            let sq_raw = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    sq_mmap_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQ_RING,
                )
            };
            if sq_raw == MAP_FAILED {
                unsafe { close(ring_fd) };
                return None;
            }
            let (cq_raw, cq_mmap_len) = if single_mmap {
                (sq_raw, 0usize)
            } else {
                let p = unsafe {
                    mmap(
                        std::ptr::null_mut(),
                        cq_sz,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE,
                        ring_fd,
                        IORING_OFF_CQ_RING,
                    )
                };
                if p == MAP_FAILED {
                    unsafe {
                        munmap(sq_raw, sq_mmap_len);
                        close(ring_fd);
                    }
                    return None;
                }
                (p, cq_sz)
            };
            let sqes_mmap_len = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
            let sqes_raw = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    sqes_mmap_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQES,
                )
            };
            if sqes_raw == MAP_FAILED {
                unsafe {
                    if !single_mmap {
                        munmap(cq_raw, cq_mmap_len);
                    }
                    munmap(sq_raw, sq_mmap_len);
                    close(ring_fd);
                }
                return None;
            }
            let sq_mask = unsafe { *(sq_raw.add(params.sq_off.ring_mask as usize) as *const u32) };
            let cq_mask = unsafe { *(cq_raw.add(params.cq_off.ring_mask as usize) as *const u32) };
            Some(Self {
                ring_fd,
                sq_ptr: sq_raw,
                sq_mmap_len,
                cq_ptr: cq_raw,
                cq_mmap_len,
                single_mmap,
                sqes: sqes_raw.cast::<IoUringSqe>(),
                sqes_mmap_len,
                sq_off: params.sq_off,
                cq_off: params.cq_off,
                sq_mask,
                cq_mask,
            })
        }

        fn enqueue_pages(&mut self, fd: c_int, slab: &AlignedSlab, pages: &[(u64, usize)]) {
            unsafe {
                let sq_tail_ptr = &*(self.sq_ptr.add(self.sq_off.tail as usize) as *const AtomicU32);
                let sq_array = self.sq_ptr.add(self.sq_off.array as usize) as *mut u32;
                let mut tail = sq_tail_ptr.load(Ordering::Relaxed);
                for (slot, &(al_off, need)) in pages.iter().enumerate() {
                    let idx = (tail & self.sq_mask) as usize;
                    let mut sqe = IoUringSqe::default();
                    sqe.opcode = IORING_OP_READ;
                    sqe.fd = fd;
                    sqe.off = al_off;
                    sqe.addr = slab.slot_ptr(slot) as u64;
                    sqe.len = need as u32;
                    sqe.user_data = slot as u64;
                    *self.sqes.add(idx) = sqe;
                    *sq_array.add(idx) = idx as u32;
                    tail = tail.wrapping_add(1);
                }
                sq_tail_ptr.store(tail, Ordering::Release);
            }
        }

        fn enter(&self, to_submit: u32, min_complete: u32, flags: u32) -> Result<usize, String> {
            loop {
                let rc = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER,
                        self.ring_fd,
                        to_submit as c_uint,
                        min_complete as c_uint,
                        flags as c_uint,
                        std::ptr::null::<c_void>(),
                        0usize,
                    )
                };
                if rc >= 0 {
                    return Ok(rc as usize);
                }
                let e = last_errno();
                if e == EINTR {
                    continue;
                }
                return Err(format!("io_uring_enter(sub={}, min={}) errno={}", to_submit, min_complete, e));
            }
        }

        fn reap_pages(&mut self, expected: usize, res_out: &mut [i64; ASYNC_QD]) -> Result<(), String> {
            let mut got = 0usize;
            unsafe {
                let cq_head_ptr = &*(self.cq_ptr.add(self.cq_off.head as usize) as *const AtomicU32);
                let cq_tail_ptr = &*(self.cq_ptr.add(self.cq_off.tail as usize) as *const AtomicU32);
                let cqes = self.cq_ptr.add(self.cq_off.cqes as usize) as *const IoUringCqe;
                while got < expected {
                    let mut head = cq_head_ptr.load(Ordering::Relaxed);
                    let tail = cq_tail_ptr.load(Ordering::Acquire);
                    if head == tail {
                        let rem = (expected - got) as u32;
                        self.enter(0, rem, IORING_ENTER_GETEVENTS)?;
                        continue;
                    }
                    while head != tail && got < expected {
                        let cqe = *cqes.add((head & self.cq_mask) as usize);
                        let slot = cqe.user_data as usize;
                        if slot < ASYNC_QD {
                            res_out[slot] = cqe.res as i64;
                        }
                        head = head.wrapping_add(1);
                        got += 1;
                    }
                    cq_head_ptr.store(head, Ordering::Release);
                }
            }
            Ok(())
        }

        fn submit_and_wait(
            &mut self,
            fd: c_int,
            slab: &AlignedSlab,
            pages: &[(u64, usize)],
            res_out: &mut [i64; ASYNC_QD],
        ) -> Result<(), String> {
            let n = pages.len();
            if n == 0 {
                return Ok(());
            }
            self.enqueue_pages(fd, slab, pages);
            self.enter(n as u32, n as u32, IORING_ENTER_GETEVENTS)?;
            self.reap_pages(n, res_out)
        }

        fn submit_async(&mut self, fd: c_int, slab: &AlignedSlab, pages: &[(u64, usize)]) -> Result<(), String> {
            let n = pages.len();
            if n == 0 {
                return Ok(());
            }
            self.enqueue_pages(fd, slab, pages);
            let mut left = n as u32;
            while left > 0 {
                let s = self.enter(left, 0, 0)? as u32;
                if s == 0 {
                    return Err("io_uring_enter submitted 0 entries".to_string());
                }
                left = left.saturating_sub(s);
            }
            Ok(())
        }
    }

    impl Drop for IoUringBackend {
        fn drop(&mut self) {
            unsafe {
                munmap(self.sqes.cast::<u8>(), self.sqes_mmap_len);
                if !self.single_mmap && self.cq_mmap_len > 0 {
                    munmap(self.cq_ptr, self.cq_mmap_len);
                }
                munmap(self.sq_ptr, self.sq_mmap_len);
                close(self.ring_fd);
            }
        }
    }

    // ---- Linux Kernel Native AIO ABI (verified against <linux/aio_abi.h>) ----
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LinuxIoCb {
        aio_data: u64,
        aio_key: u32,
        aio_rw_flags: i32,
        aio_lio_opcode: u16,
        aio_reqprio: i16,
        aio_fildes: u32,
        aio_buf: u64,
        aio_nbytes: u64,
        aio_offset: i64,
        aio_reserved2: u64,
        aio_flags: u32,
        aio_resfd: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LinuxIoEvent {
        data: u64,
        obj: u64,
        res: i64,
        res2: i64,
    }

    struct NativeAioBackend {
        ctx: c_ulong,
        iocbs: Box<[LinuxIoCb; ASYNC_QD]>,
        ptrs: Box<[usize; ASYNC_QD]>,
        events: Box<[LinuxIoEvent; ASYNC_QD]>,
    }

    unsafe impl Send for NativeAioBackend {}

    impl NativeAioBackend {
        fn try_new() -> Option<Self> {
            let mut ctx: c_ulong = 0;
            let rc = unsafe { syscall(SYS_IO_SETUP, ASYNC_QD as c_uint, &mut ctx as *mut c_ulong) };
            if rc != 0 {
                return None;
            }
            Some(Self {
                ctx,
                iocbs: Box::new([LinuxIoCb::default(); ASYNC_QD]),
                ptrs: Box::new([0usize; ASYNC_QD]),
                events: Box::new([LinuxIoEvent::default(); ASYNC_QD]),
            })
        }

        fn submit_pages(&mut self, fd: c_int, slab: &AlignedSlab, pages: &[(u64, usize)]) -> Result<(), String> {
            let n = pages.len();
            if n == 0 {
                return Ok(());
            }
            for (slot, &(al_off, need)) in pages.iter().enumerate() {
                let mut cb = LinuxIoCb::default();
                cb.aio_data = slot as u64;
                cb.aio_lio_opcode = IOCB_CMD_PREAD;
                cb.aio_fildes = fd as u32;
                cb.aio_buf = slab.slot_ptr(slot) as u64;
                cb.aio_nbytes = need as u64;
                cb.aio_offset = al_off as i64;
                self.iocbs[slot] = cb;
                self.ptrs[slot] = &self.iocbs[slot] as *const LinuxIoCb as usize;
            }
            let mut submitted = 0usize;
            while submitted < n {
                let rem = (n - submitted) as c_long;
                let rc = unsafe {
                    syscall(
                        SYS_IO_SUBMIT,
                        self.ctx,
                        rem,
                        self.ptrs.as_ptr().add(submitted),
                    )
                };
                if rc > 0 {
                    submitted += rc as usize;
                } else if rc < 0 && last_errno() == EINTR {
                    continue;
                } else {
                    return Err(format!("io_submit(rem={}) failed: rc={} errno={}", rem, rc, last_errno()));
                }
            }
            Ok(())
        }

        fn wait_pages(&mut self, expected: usize, res_out: &mut [i64; ASYNC_QD]) -> Result<(), String> {
            let mut got = 0usize;
            while got < expected {
                let rem = (expected - got) as c_long;
                let rc = unsafe {
                    syscall(
                        SYS_IO_GETEVENTS,
                        self.ctx,
                        rem,
                        rem,
                        self.events.as_mut_ptr(),
                        std::ptr::null::<c_void>(),
                    )
                };
                if rc > 0 {
                    for i in 0..(rc as usize) {
                        let ev = self.events[i];
                        let slot = ev.data as usize;
                        if slot < ASYNC_QD {
                            res_out[slot] = ev.res;
                        }
                    }
                    got += rc as usize;
                } else if rc < 0 && last_errno() == EINTR {
                    continue;
                } else {
                    return Err(format!("io_getevents(rem={}) failed: rc={} errno={}", rem, rc, last_errno()));
                }
            }
            Ok(())
        }
    }

    impl Drop for NativeAioBackend {
        fn drop(&mut self) {
            if self.ctx != 0 {
                unsafe {
                    let _ = syscall(SYS_IO_DESTROY, self.ctx);
                }
                self.ctx = 0;
            }
        }
    }

    enum Backend {
        IoUring(IoUringBackend),
        NativeAio(NativeAioBackend),
    }

    /// Zero-dependency Linux `O_DIRECT` `QD=128` batch reader (`io_uring` -> Native AIO fallback).
    /// Submits up to 128 deduplicated 4 KiB NVMe reads in ONE syscall with ZERO thread wakeups!
    pub struct AsyncDirectReader {
        backend: Backend,
        slab: AlignedSlab,
        pages: Vec<(u64, usize)>,
        /// `(row_id, out_index_or_0, page_slot, sub_offset)`
        row_map: Vec<(u64, usize, usize, usize)>,
        res_buf: [i64; ASYNC_QD],
        inflight_pages: usize,
    }

    impl AsyncDirectReader {
        /// Auto-select `io_uring(QD=128)` when enabled by the kernel (`io_uring_disabled=0`).
        /// Note: Linux Native AIO (`io_submit`) is intentionally NOT auto-selected over `PleWorkerPool`
        /// because on `btrfs + dm-crypt` it serializes extent-tree lookups on 1 core (1.91 ms vs 1.44 ms)!
        pub fn try_open() -> Option<Self> {
            let slab = AlignedSlab::alloc_4k(ASYNC_QD * ASYNC_SLOT_STRIDE).ok()?;
            let u = IoUringBackend::try_new()?;
            Some(Self {
                backend: Backend::IoUring(u),
                slab,
                pages: Vec::with_capacity(ASYNC_QD),
                row_map: Vec::with_capacity(ASYNC_QD * 2),
                res_buf: [0i64; ASYNC_QD],
                inflight_pages: 0,
            })
        }

        pub fn try_open_native_aio() -> Option<Self> {
            let slab = AlignedSlab::alloc_4k(ASYNC_QD * ASYNC_SLOT_STRIDE).ok()?;
            let a = NativeAioBackend::try_new()?;
            Some(Self {
                backend: Backend::NativeAio(a),
                slab,
                pages: Vec::with_capacity(ASYNC_QD),
                row_map: Vec::with_capacity(ASYNC_QD * 2),
                res_buf: [0i64; ASYNC_QD],
                inflight_pages: 0,
            })
        }

        pub fn backend_name(&self) -> &'static str {
            match self.backend {
                Backend::IoUring(_) => "io_uring(QD=128)",
                Backend::NativeAio(_) => "linux_aio(QD=128)",
            }
        }

        #[inline]
        pub fn has_inflight(&self) -> bool {
            self.inflight_pages > 0
        }

        /// Plan up to `ASYNC_QD` unique aligned 4 KiB/8 KiB pages starting at `sorted_rows[start..]`,
        /// deduplicating rows that fall on the same 4 KiB NVMe page! Returns next row index.
        fn plan_chunk(
            &mut self,
            base_offset: u64,
            row_bytes: usize,
            sorted_rows: &[u64],
            start: usize,
        ) -> usize {
            self.pages.clear();
            self.row_map.clear();
            let mut idx = start;
            while idx < sorted_rows.len() {
                let row = sorted_rows[idx];
                let off = base_offset + row * (row_bytes as u64);
                let al_off = off & !4095u64;
                let sub = (off - al_off) as usize;
                let need = if sub + row_bytes <= 4096 { 4096 } else { 8192 };

                if let Some((last_off, last_need)) = self.pages.last_mut() {
                    if *last_off == al_off {
                        if need > *last_need {
                            *last_need = need;
                        }
                        let slot = self.pages.len() - 1;
                        self.row_map.push((row, idx, slot, sub));
                        idx += 1;
                        continue;
                    }
                }
                if self.pages.len() >= ASYNC_QD {
                    break;
                }
                let slot = self.pages.len();
                self.pages.push((al_off, need));
                self.row_map.push((row, idx, slot, sub));
                idx += 1;
            }
            idx
        }

        /// Synchronous single-syscall-submit + single-syscall-reap `O_DIRECT` batch read!
        pub fn read_rows_sync(
            &mut self,
            file: &File,
            base_offset: u64,
            row_bytes: usize,
            sorted_rows: &[u64],
            out: &mut [u8],
        ) -> Result<(), String> {
            debug_assert!(!self.has_inflight());
            let fd = file.as_raw_fd();
            let mut start = 0usize;
            while start < sorted_rows.len() {
                let next = self.plan_chunk(base_offset, row_bytes, sorted_rows, start);
                let n_pages = self.pages.len();
                for s in 0..n_pages {
                    self.res_buf[s] = -1;
                }
                match &mut self.backend {
                    Backend::IoUring(u) => u.submit_and_wait(fd, &self.slab, &self.pages, &mut self.res_buf)?,
                    Backend::NativeAio(a) => {
                        a.submit_pages(fd, &self.slab, &self.pages)?;
                        a.wait_pages(n_pages, &mut self.res_buf)?;
                    }
                }
                let mut fallback_buf: Option<AlignedDirectBuf> = None;
                for &(row, out_idx, slot, sub) in &self.row_map {
                    let dst = &mut out[out_idx * row_bytes..(out_idx + 1) * row_bytes];
                    if self.res_buf[slot] >= (sub + row_bytes) as i64 {
                        dst.copy_from_slice(self.slab.slot_slice(slot, sub, row_bytes));
                    } else {
                        let ab = fallback_buf.get_or_insert_with(|| AlignedDirectBuf([0u8; 8192]));
                        pread_row_direct_or_buffered(file, true, base_offset, row, row_bytes, dst, ab)?;
                    }
                }
                start = next;
            }
            Ok(())
        }

        /// Non-blocking async kernel prefetch (up to `ASYNC_QD` unique 4 KiB pages) — zero threads!
        pub fn submit_prefetch(
            &mut self,
            file: &File,
            base_offset: u64,
            row_bytes: usize,
            sorted_rows: &[u64],
        ) -> Result<(), String> {
            debug_assert!(!self.has_inflight());
            if sorted_rows.is_empty() {
                return Ok(());
            }
            let _ = self.plan_chunk(base_offset, row_bytes, sorted_rows, 0);
            let n_pages = self.pages.len();
            if n_pages == 0 {
                return Ok(());
            }
            let fd = file.as_raw_fd();
            for s in 0..n_pages {
                self.res_buf[s] = -1;
            }
            match &mut self.backend {
                Backend::IoUring(u) => u.submit_async(fd, &self.slab, &self.pages)?,
                Backend::NativeAio(a) => a.submit_pages(fd, &self.slab, &self.pages)?,
            }
            self.inflight_pages = n_pages;
            Ok(())
        }

        /// Reap in-flight kernel prefetch and invoke `on_row(row_id, row_bytes_slice)` for each row.
        pub fn drain_prefetch<F>(
            &mut self,
            file: &File,
            base_offset: u64,
            row_bytes: usize,
            mut on_row: F,
        ) -> Result<(), String>
        where
            F: FnMut(u64, &[u8]),
        {
            if self.inflight_pages == 0 {
                return Ok(());
            }
            let n_pages = self.inflight_pages;
            self.inflight_pages = 0;
            match &mut self.backend {
                Backend::IoUring(u) => u.reap_pages(n_pages, &mut self.res_buf)?,
                Backend::NativeAio(a) => a.wait_pages(n_pages, &mut self.res_buf)?,
            }
            let mut fallback_buf: Option<AlignedDirectBuf> = None;
            let mut tmp_row = Vec::new();
            for &(row, _, slot, sub) in &self.row_map {
                if self.res_buf[slot] >= (sub + row_bytes) as i64 {
                    on_row(row, self.slab.slot_slice(slot, sub, row_bytes));
                } else {
                    if tmp_row.len() != row_bytes {
                        tmp_row.resize(row_bytes, 0u8);
                    }
                    let ab = fallback_buf.get_or_insert_with(|| AlignedDirectBuf([0u8; 8192]));
                    pread_row_direct_or_buffered(file, true, base_offset, row, row_bytes, &mut tmp_row, ab)?;
                    on_row(row, &tmp_row);
                }
            }
            Ok(())
        }
    }

    impl Drop for AsyncDirectReader {
        fn drop(&mut self) {
            if self.inflight_pages > 0 {
                let n = self.inflight_pages;
                self.inflight_pages = 0;
                match &mut self.backend {
                    Backend::IoUring(u) => {
                        let _ = u.reap_pages(n, &mut self.res_buf);
                    }
                    Backend::NativeAio(a) => {
                        let _ = a.wait_pages(n, &mut self.res_buf);
                    }
                }
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
mod linux_async_io {
    use std::fs::File;
    pub struct AsyncDirectReader;
    impl AsyncDirectReader {
        pub fn try_open() -> Option<Self> { None }
        pub fn try_open_native_aio() -> Option<Self> { None }
        pub fn backend_name(&self) -> &'static str { "none" }
        pub fn has_inflight(&self) -> bool { false }
        pub fn read_rows_sync(&mut self, _: &File, _: u64, _: usize, _: &[u64], _: &mut [u8]) -> Result<(), String> { Ok(()) }
        pub fn submit_prefetch(&mut self, _: &File, _: u64, _: usize, _: &[u64]) -> Result<(), String> { Ok(()) }
        pub fn drain_prefetch<F: FnMut(u64, &[u8])>(&mut self, _: &File, _: u64, _: usize, _: F) -> Result<(), String> { Ok(()) }
    }
}

use linux_async_io::AsyncDirectReader;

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
            if spin_start.elapsed() >= Duration::from_micros(250) {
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
    async_io: Option<AsyncDirectReader>,
    pool: Option<PleWorkerPool>,
    batch_out_scratch: Vec<u8>,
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
    // Optional EXL3 `ngram_embedding.safetensors` metadata (None for GGUF IQ4_NL!)
    pub exl3_head_bias: Option<Vec<[f32; 128]>>,
    pub exl3_k_bits: usize,
    pub exl3_head_offsets: Vec<u64>,
    pub exl3_head_vocab_sizes: Vec<u64>,
    pub exl3_layer_multipliers: Vec<u64>,
    /// Optional non-contiguous shard map `(row_start, row_count, abs_offset)` if shards ever have gaps.
    exl3_noncontig_shards: Option<Vec<(u64, u64, u64)>>,
    /// Reusable raw row scratch buffer (eliminates per-round heap allocs on EXL3 decode!).
    raw_scratch: Vec<u8>,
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
            "[qwen4-rs ple] Opened {} ({} rows × {}B, O_DIRECT={}, backend={}): 4-way RAM cache = {} slots ({:.1} MiB, req={} MiB)",
            c.ggml_type_name, c.num_rows, c.row_bytes, c.use_direct, c.io_backend_name(), c.cache_slots, actual_mb, cache_mb
        );
        Ok(c)
    }

    /// Open an EXL3 `ngram_embedding.safetensors` (`K=8`, `130 B/row`, `128` contiguous shards)
    /// backed by the exact same `O_DIRECT` 24-worker `PleWorkerPool` + 4-way packed RAM cache!
    pub fn from_exl3_ngram(path: &Path, cache_mb: usize) -> Result<Self, String> {
        let sf = crate::exl3::SafetensorsFile::open_header(path)?;
        let raw_f = File::open(path).map_err(|e| format!("open EXL3 ngram {:?}: {}", path, e))?;

        let bias_key = sf
            .tensors
            .keys()
            .find(|k| k.ends_with(".head_bias"))
            .ok_or_else(|| format!("missing *.head_bias in {:?}", path))?
            .clone();
        let pfx = &bias_key[..bias_key.len() - ".head_bias".len()];

        let read_meta = |sub: &str| -> Result<(crate::exl3::SafetensorInfo, Vec<u8>), String> {
            let k = format!("{}.{}", pfx, sub);
            let info = sf
                .tensors
                .get(&k)
                .ok_or_else(|| format!("missing {} in {:?}", k, path))?
                .clone();
            let mut buf = vec![0u8; info.nbytes];
            raw_f
                .read_exact_at(&mut buf, info.abs_offset)
                .map_err(|e| format!("pread {}: {}", k, e))?;
            Ok((info, buf))
        };

        let (bias_info, bias_raw) = read_meta("head_bias")?;
        let (off_info, off_raw) = read_meta("head_offsets")?;
        let (sz_info, sz_raw) = read_meta("head_vocab_sizes")?;
        let (mul_info, mul_raw) = read_meta("layer_multipliers")?;

        let num_heads = bias_info.shape[0];
        let head_dim = bias_info.shape[1];
        if head_dim != crate::exl3::NGRAM_ROW_DIM {
            return Err(format!("expected EXL3 ngram head_dim=128, got {}", head_dim));
        }
        let mut head_bias = vec![[0.0f32; 128]; num_heads];
        for h in 0..num_heads {
            for i in 0..128 {
                let off = (h * 128 + i) * 2;
                let bits = u16::from_le_bytes([bias_raw[off], bias_raw[off + 1]]);
                head_bias[h][i] = crate::exl3::f16_to_f32_exact(bits);
            }
        }
        let parse_i64_u64 = |raw: &[u8], n: usize| -> Vec<u64> {
            (0..n)
                .map(|i| i64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap()) as u64)
                .collect()
        };
        let head_offsets = parse_i64_u64(&off_raw, off_info.shape[0]);
        let head_vocab_sizes = parse_i64_u64(&sz_raw, sz_info.shape[0]);
        let layer_multipliers = parse_i64_u64(&mul_raw, mul_info.shape[0]);

        let shard_pfx = format!("{}.shard_", pfx);
        let mut shards_tmp: Vec<(usize, u64, u64, usize)> = Vec::new();
        for (k, info) in &sf.tensors {
            if let Some(rest) = k.strip_prefix(&shard_pfx) {
                if let Some(idx_s) = rest.strip_suffix(".trellis") {
                    if let Ok(sidx) = idx_s.parse::<usize>() {
                        shards_tmp.push((sidx, info.abs_offset, info.shape[0] as u64, info.shape[1]));
                    }
                }
            }
        }
        if shards_tmp.is_empty() {
            if let Some(info) = sf.tensors.get(&format!("{}.trellis", pfx)) {
                shards_tmp.push((0, info.abs_offset, info.shape[0] as u64, info.shape[1]));
            }
        }
        if shards_tmp.is_empty() {
            return Err(format!("no ngram trellis shards found in {:?}", path));
        }
        shards_tmp.sort_by_key(|t| t.0);

        let row_words = shards_tmp[0].3;
        let row_bytes = row_words * 2;
        let k_bits = ((row_words - 1) * 16) / head_dim;
        let base_off = shards_tmp[0].1;
        let mut cur_row = 0u64;
        let mut contiguous = true;
        let mut shard_map = Vec::with_capacity(shards_tmp.len());
        for &(_, abs_off, n_rows, rw) in &shards_tmp {
            if rw != row_words {
                return Err(format!("inconsistent EXL3 ngram shard row_words {} != {}", rw, row_words));
            }
            if abs_off != base_off + cur_row * (row_bytes as u64) {
                contiguous = false;
            }
            shard_map.push((cur_row, n_rows, abs_off));
            cur_row += n_rows;
        }
        let num_rows = cur_row as usize;
        let cache_slots = if cache_mb == 0 {
            0
        } else {
            let target_bytes = cache_mb * 1024 * 1024;
            let raw_slots = target_bytes / (row_bytes + 8);
            1usize << (usize::BITS - 1 - raw_slots.max(1).leading_zeros())
        };

        let mut c = Self::open(path, base_off, row_bytes, num_rows, cache_slots)?;
        c.width = head_dim;
        c.ggml_type_name = "EXL3_NGRAM_K8";
        c.exl3_head_bias = Some(head_bias);
        c.exl3_k_bits = k_bits;
        c.exl3_head_offsets = head_offsets;
        c.exl3_head_vocab_sizes = head_vocab_sizes;
        c.exl3_layer_multipliers = layer_multipliers;
        c.exl3_noncontig_shards = if contiguous { None } else { Some(shard_map) };
        if !contiguous {
            // Non-contiguous fallback: disable contiguous async/worker pool and use per-shard pread
            c.async_io = None;
            c.pool = None;
        }
        let _ = crate::exl3::mul1_lut();
        let actual_mb = (c.cache_slots * (c.row_bytes + 8)) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[qwen4-rs ple] Opened {} ({} rows × {}B, K={}, contig={} @ {}, O_DIRECT={}, backend={}): 4-way RAM cache = {} slots ({:.1} MiB, req={} MiB)",
            c.ggml_type_name, c.num_rows, c.row_bytes, k_bits, contiguous, base_off, c.use_direct, c.io_backend_name(), c.cache_slots, actual_mb, cache_mb
        );
        Ok(c)
    }

    #[inline]
    pub fn is_exl3_ngram(&self) -> bool {
        self.exl3_head_bias.is_some()
    }

    fn locate_noncontig_offset(&self, row: u64) -> Option<u64> {
        let map = self.exl3_noncontig_shards.as_ref()?;
        let mut lo = 0usize;
        let mut hi = map.len() - 1;
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if map[mid].0 <= row {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let (r0, _, abs_off) = map[lo];
        Some(abs_off + (row - r0) * (self.row_bytes as u64))
    }

    /// Zero-allocation fetch of raw `130 B` EXL3 ngram rows via `O_DIRECT` + 4-way RAM cache,
    /// decoded directly into packed little-endian FP32 bytes (`row_ids.len() * 512` bytes)!
    /// Parallelizes decode across threads automatically on large prefill batches (`>= 512` rows).
    pub fn fetch_rows_decoded_f32_bytes(&mut self, row_ids: &[u64], out_f32_bytes: &mut [u8]) -> Result<(), String> {
        let need_bytes = row_ids.len() * 512;
        if out_f32_bytes.len() < need_bytes {
            return Err(format!("out_f32_bytes len {} < {}", out_f32_bytes.len(), need_bytes));
        }
        if row_ids.is_empty() {
            return Ok(());
        }
        if self.exl3_head_bias.is_none() {
            return Err("fetch_rows_decoded_f32_bytes requires EXL3 ngram PLE cache".to_string());
        }
        let rb = self.row_bytes;
        let raw_need = row_ids.len() * rb;
        let mut raw = std::mem::take(&mut self.raw_scratch);
        if raw.len() < raw_need {
            raw.resize(raw_need, 0u8);
        }
        let fetch_res = self.fetch_rows(row_ids, &mut raw[..raw_need]);
        if let Err(e) = fetch_res {
            self.raw_scratch = raw;
            return Err(e);
        }
        let bias = self.exl3_head_bias.as_ref().unwrap();
        let n_heads = bias.len();
        let k_bits = self.exl3_k_bits;
        let n_rows = row_ids.len();

        let decode_range = |start_row: usize, raw_sl: &[u8], out_sl: &mut [u8]| -> Result<(), String> {
            let mut tmp = [0.0f32; 128];
            for (local_i, chunk) in raw_sl.chunks_exact(rb).enumerate() {
                let h = (start_row + local_i) % n_heads;
                if k_bits == 8 && rb == 130 {
                    crate::exl3::decode_ngram_row_k8_128(chunk, &bias[h], &mut tmp);
                } else {
                    crate::exl3::decode_ring_general(chunk, k_bits, 128, Some(&bias[h]), None, &mut tmp)?;
                }
                // Little-endian x86_64: reinterpret `[f32; 128]` as `[u8; 512]` via single 512-byte copy!
                let dst = &mut out_sl[local_i * 512..(local_i + 1) * 512];
                #[cfg(target_endian = "little")]
                unsafe {
                    std::ptr::copy_nonoverlapping(tmp.as_ptr() as *const u8, dst.as_mut_ptr(), 512);
                }
                #[cfg(not(target_endian = "little"))]
                for j in 0..128 {
                    dst[j * 4..j * 4 + 4].copy_from_slice(&tmp[j].to_le_bytes());
                }
            }
            Ok(())
        };

        let res = if n_rows >= 512 {
            let n_threads = 8usize.min(n_rows / 64).max(1);
            let chunk_rows = (n_rows + n_threads - 1) / n_threads;
            let raw_used = &raw[..raw_need];
            let mut errs: Vec<Result<(), String>> = Vec::with_capacity(n_threads);
            std::thread::scope(|sc| {
                let mut rem_out = &mut out_f32_bytes[..need_bytes];
                let mut handles = Vec::with_capacity(n_threads);
                for ti in 0..n_threads {
                    let r0 = ti * chunk_rows;
                    if r0 >= n_rows {
                        break;
                    }
                    let cnt = (n_rows - r0).min(chunk_rows);
                    let (my_out, rest) = rem_out.split_at_mut(cnt * 512);
                    rem_out = rest;
                    let my_raw = &raw_used[r0 * rb..(r0 + cnt) * rb];
                    handles.push(sc.spawn(move || decode_range(r0, my_raw, my_out)));
                }
                for h in handles {
                    errs.push(h.join().unwrap_or_else(|_| Err("PLE decode worker panicked".to_string())));
                }
            });
            errs.into_iter().collect::<Result<Vec<()>, String>>().map(|_| ())
        } else {
            decode_range(0, &raw[..raw_need], &mut out_f32_bytes[..need_bytes])
        };

        self.raw_scratch = raw;
        res
    }

    /// Fetch raw `130 B` EXL3 ngram rows via the `O_DIRECT` + 4-way RAM cache and decode directly
    /// into FP32 (`row_ids.len() * 128` floats) with per-head bias.
    pub fn fetch_rows_decoded_f32(&mut self, row_ids: &[u64], out_f32: &mut [f32]) -> Result<(), String> {
        let need_f32 = row_ids.len() * 128;
        if out_f32.len() < need_f32 {
            return Err(format!("out_f32 len {} < {}", out_f32.len(), need_f32));
        }
        #[cfg(target_endian = "little")]
        {
            let out_bytes = unsafe {
                std::slice::from_raw_parts_mut(out_f32.as_mut_ptr() as *mut u8, need_f32 * 4)
            };
            return self.fetch_rows_decoded_f32_bytes(row_ids, out_bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut tmp_b = vec![0u8; need_f32 * 4];
            self.fetch_rows_decoded_f32_bytes(row_ids, &mut tmp_b)?;
            for i in 0..need_f32 {
                out_f32[i] = f32::from_le_bytes(tmp_b[i * 4..i * 4 + 4].try_into().unwrap());
            }
            Ok(())
        }
    }

    /// Zero-allocation fetch of raw `130 B` EXL3 ngram rows via the `O_DIRECT` + 4-way RAM cache,
    /// decoded directly into packed little-endian FP16 bytes (`row_ids.len() * 256` bytes) with per-head bias.
    pub fn fetch_rows_decoded_f16(&mut self, row_ids: &[u64], out_f16_bytes: &mut [u8]) -> Result<(), String> {
        let need_bytes = row_ids.len() * 256;
        if out_f16_bytes.len() < need_bytes {
            return Err(format!("out_f16_bytes len {} < {}", out_f16_bytes.len(), need_bytes));
        }
        if row_ids.is_empty() {
            return Ok(());
        }
        if self.exl3_head_bias.is_none() {
            return Err("fetch_rows_decoded_f16 requires EXL3 ngram PLE cache".to_string());
        }
        let rb = self.row_bytes;
        let raw_need = row_ids.len() * rb;
        let mut raw = std::mem::take(&mut self.raw_scratch);
        if raw.len() < raw_need {
            raw.resize(raw_need, 0u8);
        }
        let fetch_res = self.fetch_rows(row_ids, &mut raw[..raw_need]);
        if let Err(e) = fetch_res {
            self.raw_scratch = raw;
            return Err(e);
        }
        let bias = self.exl3_head_bias.as_ref().unwrap();
        let n_heads = bias.len();
        let k_bits = self.exl3_k_bits;
        let mut tmp = [0.0f32; 128];
        let mut res = Ok(());
        for (i, chunk) in raw[..raw_need].chunks_exact(rb).enumerate() {
            let h = i % n_heads;
            if k_bits == 8 && rb == 130 {
                crate::exl3::decode_ngram_row_k8_128(chunk, &bias[h], &mut tmp);
            } else if let Err(e) = crate::exl3::decode_ring_general(chunk, k_bits, 128, Some(&bias[h]), None, &mut tmp) {
                res = Err(e);
                break;
            }
            let dst = &mut out_f16_bytes[i * 256..(i + 1) * 256];
            for j in 0..128 {
                let b = crate::exl3::f32_to_f16_rn(tmp[j]).to_le_bytes();
                dst[j * 2] = b[0];
                dst[j * 2 + 1] = b[1];
            }
        }
        self.raw_scratch = raw;
        res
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
        let async_io = if use_direct && row_bytes <= 4096 {
            AsyncDirectReader::try_open()
        } else {
            None
        };
        let pool = if async_io.is_some() {
            None
        } else {
            // 2x logical cores (32t on 16-thread Zen4): keeps QD=32 across all NVMe queues + dm-crypt/btrfs
            // extent lookups (measured 0.846 ms vs 1.070 ms @ 16t on 64 cold O_DIRECT 4K reads!).
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get().saturating_mul(2))
                .unwrap_or(32)
                .clamp(16, 32);
            Some(PleWorkerPool::new(Arc::clone(&file), use_direct, n_workers))
        };
        Ok(Self {
            shard_path: path.to_path_buf(),
            file,
            use_direct,
            async_io,
            pool,
            batch_out_scratch: Vec::new(),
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
            exl3_head_bias: None,
            exl3_k_bits: 0,
            exl3_head_offsets: Vec::new(),
            exl3_head_vocab_sizes: Vec::new(),
            exl3_layer_multipliers: Vec::new(),
            exl3_noncontig_shards: None,
            raw_scratch: Vec::new(),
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

    /// Human-readable active I/O backend (`io_uring(QD=128)`, `linux_aio(QD=128)`, `worker_pool`, or `sync_pread`).
    pub fn io_backend_name(&self) -> &'static str {
        if let Some(ref aio) = self.async_io {
            aio.backend_name()
        } else if let Some(ref p) = self.pool {
            if p.n_workers >= 32 { "worker_pool(32t)" } else { "worker_pool" }
        } else {
            "sync_pread"
        }
    }

    /// Populate cache from any completed background `prefetch_rows()` call.
    pub fn drain_prefetch(&mut self) -> Result<(), String> {
        if let Some(mut aio) = self.async_io.take() {
            let res = if aio.has_inflight() {
                let file = Arc::clone(&self.file);
                let base = self.base_offset;
                let rb = self.row_bytes;
                let has_cache = !self.tags.is_empty();
                aio.drain_prefetch(&file, base, rb, |row, bytes| {
                    if has_cache {
                        self.insert_row(row, bytes);
                        self.prefetch_hits += 1;
                    }
                })
            } else {
                Ok(())
            };
            self.async_io = Some(aio);
            return res;
        }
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
        if let Some(ref mut aio) = self.async_io {
            aio.submit_prefetch(&self.file, self.base_offset, self.row_bytes, &cold)?;
        } else if let Some(ref mut pool) = self.pool {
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
            if let Some(mut aio) = self.async_io.take() {
                let need = unique_rows.len() * rb;
                let mut out = std::mem::take(&mut self.batch_out_scratch);
                if out.len() < need {
                    out.resize(need, 0u8);
                }
                let r = aio.read_rows_sync(&self.file, self.base_offset, rb, &unique_rows, &mut out[..need]);
                self.async_io = Some(aio);
                if let Err(e) = r {
                    self.batch_out_scratch = out;
                    return Err(e);
                }
                for (k, &row) in unique_rows.iter().enumerate() {
                    self.insert_row(row, &out[k * rb..(k + 1) * rb]);
                }
                for &(out_i, row) in &cold_out {
                    if let Ok(k) = unique_rows.binary_search(&row) {
                        dst[out_i * rb..(out_i + 1) * rb].copy_from_slice(&out[k * rb..(k + 1) * rb]);
                    }
                }
                self.batch_out_scratch = out;
                return Ok(());
            }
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
            if let Some(abs_off) = self.locate_noncontig_offset(row) {
                pread_row_direct_or_buffered(
                    &self.file,
                    self.use_direct,
                    abs_off,
                    0,
                    rb,
                    &mut dst[out_i * rb..(out_i + 1) * rb],
                    &mut aligned,
                )?;
            } else {
                pread_row_direct_or_buffered(
                    &self.file,
                    self.use_direct,
                    self.base_offset,
                    row,
                    rb,
                    &mut dst[out_i * rb..(out_i + 1) * rb],
                    &mut aligned,
                )?;
            }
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
    fn test_async_direct_io_bit_exact_and_vs_worker_pool_bench() {
        let path = Path::new("/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        if !path.exists() {
            return;
        }
        let gguf = crate::weights::GgufModel::open(path).unwrap();
        let mut ple_async = PlePreadCache::from_gguf(&gguf, 32).unwrap();
        assert!(ple_async.use_direct, "expected O_DIRECT on NVMe GGUF");
        if ple_async.async_io.is_none() {
            ple_async.async_io = AsyncDirectReader::try_open_native_aio();
            ple_async.pool = None;
        }
        assert!(
            ple_async.async_io.is_some(),
            "expected io_uring or linux_aio QD=128 on Linux x86_64"
        );

        let mut ple_pool = PlePreadCache::from_gguf(&gguf, 32).unwrap();
        ple_pool.async_io = None;
        let nw = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(16)
            .clamp(4, 16);
        ple_pool.pool = Some(PleWorkerPool::new(Arc::clone(&ple_pool.file), ple_pool.use_direct, nw));

        let rb = ple_async.row_bytes;
        let mut state: u64 = 0x1234_5678_9abc_def0;

        // 1. Bit-exactness across 16, 64, 160 rows (incl. >QD=128 chunking + same-4K-page dedup!)
        for &n_rows in &[16usize, 64, 160] {
            let mut rids = Vec::with_capacity(n_rows);
            for i in 0..n_rows {
                if i % 11 == 5 && !rids.is_empty() {
                    let prev = *rids.last().unwrap();
                    rids.push((prev + 1) % (ple_async.num_rows as u64));
                } else {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    rids.push((state >> 16) % (ple_async.num_rows as u64));
                }
            }
            let mut dst_async = vec![0u8; n_rows * rb];
            let mut dst_pool = vec![0u8; n_rows * rb];
            ple_async.fetch_rows(&rids, &mut dst_async).unwrap();
            ple_pool.fetch_rows(&rids, &mut dst_pool).unwrap();
            assert_eq!(dst_async, dst_pool, "async_io mismatch vs worker_pool for n_rows={}", n_rows);
        }

        // 2. Async prefetch -> drain bit-exactness check
        let mut pf_rids = Vec::with_capacity(32);
        for _ in 0..32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            pf_rids.push((state >> 16) % (ple_async.num_rows as u64));
        }
        ple_async.prefetch_rows(&pf_rids).unwrap();
        let mut dst_pf = vec![0u8; 32 * rb];
        let mut dst_ref = vec![0u8; 32 * rb];
        ple_async.fetch_rows(&pf_rids, &mut dst_pf).unwrap();
        ple_pool.fetch_rows(&pf_rids, &mut dst_ref).unwrap();
        assert_eq!(dst_pf, dst_ref, "async_io prefetch mismatch vs worker_pool");

        // 3. Head-to-head cold 64-row O_DIRECT benchmark (interleaved rounds, unique cold rows!)
        let mut t_async = Vec::new();
        let mut t_pool = Vec::new();
        let mut dst = vec![0u8; 64 * rb];
        for r in 0..16 {
            let mut rids_a = Vec::with_capacity(64);
            let mut rids_p = Vec::with_capacity(64);
            for _ in 0..64 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                rids_a.push((state >> 16) % (ple_async.num_rows as u64));
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                rids_p.push((state >> 16) % (ple_pool.num_rows as u64));
            }
            if r % 2 == 0 {
                let t0 = Instant::now();
                ple_async.fetch_rows(&rids_a, &mut dst).unwrap();
                t_async.push(t0.elapsed().as_secs_f64() * 1000.0);
                let t1 = Instant::now();
                ple_pool.fetch_rows(&rids_p, &mut dst).unwrap();
                t_pool.push(t1.elapsed().as_secs_f64() * 1000.0);
            } else {
                let t1 = Instant::now();
                ple_pool.fetch_rows(&rids_p, &mut dst).unwrap();
                t_pool.push(t1.elapsed().as_secs_f64() * 1000.0);
                let t0 = Instant::now();
                ple_async.fetch_rows(&rids_a, &mut dst).unwrap();
                t_async.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        t_async.sort_by(|a, b| a.total_cmp(b));
        t_pool.sort_by(|a, b| a.total_cmp(b));
        let med_a = t_async[t_async.len() / 2];
        let med_p = t_pool[t_pool.len() / 2];
        eprintln!(
            "[PLE ASYNC VS POOL BENCH] 64 cold O_DIRECT 4K reads: {} med={:.3} ms (min={:.3}, max={:.3}) vs worker_pool({}t) med={:.3} ms (min={:.3}, max={:.3}) => {:.2}x",
            ple_async.io_backend_name(),
            med_a,
            t_async[0],
            *t_async.last().unwrap(),
            nw,
            med_p,
            t_pool[0],
            *t_pool.last().unwrap(),
            med_p / med_a.max(1e-6),
        );
        // 4. Sweep worker_pool thread counts (16, 24, 32, 48, 64) on BOTH 24-row and 64-row cold batches!
        for &batch in &[24usize, 64usize] {
            let mut line = format!("[PLE QD SWEEP batch={:2}]", batch);
            let mut dbuf = vec![0u8; batch * rb];
            for &nt in &[16usize, 24, 32, 48, 64] {
                let mut pp = PlePreadCache::from_gguf(&gguf, 4).unwrap();
                pp.async_io = None;
                pp.pool = Some(PleWorkerPool::new(Arc::clone(&pp.file), pp.use_direct, nt));
                let mut ts = Vec::with_capacity(12);
                for _ in 0..12 {
                    let mut rids = Vec::with_capacity(batch);
                    for _ in 0..batch {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        rids.push((state >> 16) % (pp.num_rows as u64));
                    }
                    let t0 = Instant::now();
                    pp.fetch_rows(&rids, &mut dbuf).unwrap();
                    ts.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                line.push_str(&format!(" {}t={:.3}ms(min={:.3})", nt, ts[ts.len() / 2], ts[0]));
            }
            eprintln!("{}", line);
        }
    }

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

    #[test]
    fn test_ple_pread_cache_from_exl3_ngram_matches_exl3_cache() {
        use std::io::Write;
        let tmp = std::env::temp_dir().join(format!("qwen4_ple_exl3_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let ng_path = tmp.join("ngram_embedding.safetensors");

        let pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let mut bias_raw = Vec::with_capacity(16 * 128 * 2);
        for i in 0..(16 * 128) {
            let v = ((i % 29) as f32 - 14.0) * 0.015625;
            bias_raw.extend_from_slice(&crate::exl3::f32_to_f16_rn(v).to_le_bytes());
        }
        let offs: Vec<u8> = (0..16i64).flat_map(|h| (h * 16).to_le_bytes()).collect();
        let szs: Vec<u8> = (0..16i64).flat_map(|_| 16i64.to_le_bytes()).collect();
        let muls: Vec<u8> = [1i64, 1000003, 1000033].iter().flat_map(|m| m.to_le_bytes()).collect();
        let mut s0 = Vec::new();
        let mut s1 = Vec::new();
        for r in 0..128u16 {
            let st: Vec<u16> = (0..128u16).map(|j| r.wrapping_mul(311).wrapping_add(j * 17)).collect();
            s0.extend_from_slice(&crate::exl3::pack_ring_row(&st, 0.25, 8));
            let st2: Vec<u16> = (0..128u16).map(|j| (r + 128).wrapping_mul(257).wrapping_add(j * 13)).collect();
            s1.extend_from_slice(&crate::exl3::pack_ring_row(&st2, 0.125, 8));
        }

        // Write safetensors
        let entries: Vec<(String, &str, Vec<usize>, &[u8])> = vec![
            (format!("{}.head_bias", pfx), "F16", vec![16, 128], &bias_raw),
            (format!("{}.head_offsets", pfx), "I64", vec![16], &offs),
            (format!("{}.head_vocab_sizes", pfx), "I64", vec![16], &szs),
            (format!("{}.layer_multipliers", pfx), "I64", vec![3], &muls),
            (format!("{}.shard_0.trellis", pfx), "I16", vec![128, 65], &s0),
            (format!("{}.shard_1.trellis", pfx), "I16", vec![128, 65], &s1),
        ];
        let mut hdr = String::from("{");
        let mut cur = 0usize;
        for (i, (k, dt, sh, raw)) in entries.iter().enumerate() {
            if i > 0 { hdr.push(','); }
            let shs: Vec<String> = sh.iter().map(|d| d.to_string()).collect();
            hdr.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                k, dt, shs.join(","), cur, cur + raw.len()
            ));
            cur += raw.len();
        }
        hdr.push('}');
        let mut f = File::create(&ng_path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        for (_, _, _, raw) in &entries {
            f.write_all(raw).unwrap();
        }
        drop(f);

        let mut ple = PlePreadCache::from_exl3_ngram(&ng_path, 2).unwrap();
        assert!(ple.is_exl3_ngram());
        assert_eq!(ple.row_bytes, 130);
        assert_eq!(ple.num_rows, 256);

        let mut ng = crate::exl3::Exl3NgramCache::open(&ng_path, 2, 2).unwrap();
        let toks = [101i32, 202, 248044, 303, 404];
        let rids = compute_ple_row_ids(&ple.exl3_layer_multipliers, &ple.exl3_head_vocab_sizes, 0, 248044, true, &toks, 0, toks.len());
        let rids_ref = ng.compute_ngram_ids(&toks, 0, toks.len(), 248044, true);
        assert_eq!(rids, rids_ref, "PlePreadCache and Exl3NgramCache row IDs must match 100%");

        let mut got_f32 = vec![0.0f32; rids.len() * 128];
        ple.fetch_rows_decoded_f32(&rids, &mut got_f32).unwrap();
        let mut ref_f32 = vec![0.0f32; rids.len() * 128];
        ng.fetch_and_decode_f32(&rids, &mut ref_f32).unwrap();
        assert_eq!(got_f32, ref_f32, "PlePreadCache::from_exl3_ngram decoded F32 must be bit-exact!");

        let mut got_f16 = vec![0u8; rids.len() * 256];
        ple.fetch_rows_decoded_f16(&rids, &mut got_f16).unwrap();
        for (i, &v) in ref_f32.iter().enumerate() {
            let exp = crate::exl3::f32_to_f16_rn(v).to_le_bytes();
            assert_eq!(&got_f16[i * 2..i * 2 + 2], &exp);
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }


    #[test]
    fn test_ple_zero_alloc_f32_bytes_and_parallel_prefill_decode() {
        use std::io::Write;
        let tmp = std::env::temp_dir().join(format!("qwen4_ple_par_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let ng_path = tmp.join("ngram_embedding.safetensors");

        let pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let mut bias_raw = Vec::with_capacity(16 * 128 * 2);
        for i in 0..(16 * 128) {
            let v = ((i % 31) as f32 - 15.0) * 0.015625;
            bias_raw.extend_from_slice(&crate::exl3::f32_to_f16_rn(v).to_le_bytes());
        }
        let offs: Vec<u8> = (0..16i64).flat_map(|h| (h * 64).to_le_bytes()).collect();
        let szs: Vec<u8> = (0..16i64).flat_map(|_| 64i64.to_le_bytes()).collect();
        let muls: Vec<u8> = [1i64, 1000003, 1000033].iter().flat_map(|m| m.to_le_bytes()).collect();
        let mut s0 = Vec::new();
        for r in 0..1024u16 {
            let st: Vec<u16> = (0..128u16).map(|j| r.wrapping_mul(193).wrapping_add(j * 29)).collect();
            s0.extend_from_slice(&crate::exl3::pack_ring_row(&st, 0.25, 8));
        }

        let entries: Vec<(String, &str, Vec<usize>, &[u8])> = vec![
            (format!("{}.head_bias", pfx), "F16", vec![16, 128], &bias_raw),
            (format!("{}.head_offsets", pfx), "I64", vec![16], &offs),
            (format!("{}.head_vocab_sizes", pfx), "I64", vec![16], &szs),
            (format!("{}.layer_multipliers", pfx), "I64", vec![3], &muls),
            (format!("{}.shard_0.trellis", pfx), "I16", vec![1024, 65], &s0),
        ];
        let mut hdr = String::from("{");
        let mut cur = 0usize;
        for (i, (k, dt, sh, raw)) in entries.iter().enumerate() {
            if i > 0 { hdr.push(','); }
            let shs: Vec<String> = sh.iter().map(|d| d.to_string()).collect();
            hdr.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                k, dt, shs.join(","), cur, cur + raw.len()
            ));
            cur += raw.len();
        }
        hdr.push('}');
        let mut f = File::create(&ng_path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        for (_, _, _, raw) in &entries {
            f.write_all(raw).unwrap();
        }
        drop(f);

        let mut ple = PlePreadCache::from_exl3_ngram(&ng_path, 4).unwrap();
        let mut ng = crate::exl3::Exl3NgramCache::open(&ng_path, 4, 4).unwrap();

        // Trigger the >= 512-row parallel prefill decode path (768 rows = 48 tokens * 16 heads)!
        let rids: Vec<u64> = (0..768u64).map(|i| (i * 7) % 1024).collect();
        let mut got_bytes = vec![0u8; rids.len() * 512];
        ple.fetch_rows_decoded_f32_bytes(&rids, &mut got_bytes).unwrap();
        let mut ref_f32 = vec![0.0f32; rids.len() * 128];
        ng.fetch_and_decode_f32(&rids, &mut ref_f32).unwrap();
        for (i, &exp) in ref_f32.iter().enumerate() {
            let got = f32::from_le_bytes(got_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(got.to_bits(), exp.to_bits(), "parallel prefill decode mismatch at {}", i);
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

}
