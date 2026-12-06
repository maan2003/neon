//! Zero-dependency Linux `/dev/kfd` + `/dev/dri/renderD*` driver, PM4 Compute Queue,
//! SDMA6 Copy Queue, and HSA AQL Dispatch Packet encoder for AMD RDNA3 (`gfx1102` + `gfx1103`).
//!
//! Every ioctl number, struct layout, register offset, and packet dword matches
//! `tinygrad/runtime/ops_amd.py` + `tinygrad/runtime/autogen/kfd.py` byte-for-byte.

#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{fence, Ordering};
use std::time::{Duration, Instant};

// ============================================================================
// 1. Minimal Linux libc FFI (zero external crates)
// ============================================================================

const O_RDWR: i32 = 2;
const O_CLOEXEC: i32 = 0o2000000;
const PROT_NONE: i32 = 0;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 0x01;
const MAP_PRIVATE: i32 = 0x02;
const MAP_FIXED: i32 = 0x10;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_NORESERVE: i32 = 0x4000;
const MAP_FAILED: *mut u8 = usize::MAX as *mut u8;
const PAGE_SIZE: usize = 4096;
const MADV_HUGEPAGE: i32 = 14;

extern "C" {
    fn open(pathname: *const i8, flags: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
    fn mmap(addr: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, length: usize) -> i32;
    fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
}

fn last_os_err(ctx: &str) -> String {
    format!("{}: {}", ctx, std::io::Error::last_os_error())
}

fn round_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

// ============================================================================
// 2. Exact Linux AMDKFD ioctl numbers & #[repr(C)] structs
// ============================================================================

pub const AMDKFD_IOC_GET_VERSION: u64 = 0x8008_4b01;
pub const AMDKFD_IOC_CREATE_QUEUE: u64 = 0xc060_4b02;
pub const AMDKFD_IOC_DESTROY_QUEUE: u64 = 0xc008_4b03;
pub const AMDKFD_IOC_CREATE_EVENT: u64 = 0xc020_4b08;
pub const AMDKFD_IOC_WAIT_EVENTS: u64 = 0xc018_4b0c;
pub const AMDKFD_IOC_ACQUIRE_VM: u64 = 0x4008_4b15;
pub const AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: u64 = 0xc028_4b16;
pub const AMDKFD_IOC_FREE_MEMORY_OF_GPU: u64 = 0x4008_4b17;
pub const AMDKFD_IOC_MAP_MEMORY_TO_GPU: u64 = 0xc018_4b18;
pub const AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: u64 = 0xc018_4b19;
pub const AMDKFD_IOC_RUNTIME_ENABLE: u64 = 0xc010_4b25;

pub const KFD_IOC_QUEUE_TYPE_COMPUTE: u32 = 0x0;
pub const KFD_IOC_QUEUE_TYPE_SDMA: u32 = 0x1;
pub const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
pub const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;

pub const KFD_IOC_EVENT_SIGNAL: u32 = 0;
pub const KFD_IOC_EVENT_HW_EXCEPTION: u32 = 3;
pub const KFD_IOC_EVENT_MEMORY: u32 = 8;

pub const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
pub const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
pub const KFD_IOC_ALLOC_MEM_FLAGS_USERPTR: u32 = 1 << 2;
pub const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;
pub const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
pub const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
pub const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
pub const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;

pub const RING_SIZE: usize = 16 << 20; // 16 MiB
pub const SDMA_MAX_COPY: usize = 1 << 30; // 1 GiB per packet
pub const AMD_QUEUE_RPTR_OFF: usize = 128; // hsa::amd_queue_t.read_dispatch_id
pub const AMD_QUEUE_WPTR_OFF: usize = 56;  // hsa::amd_queue_t.write_dispatch_id

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdGetVersionArgs {
    pub major_version: u32,
    pub minor_version: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdAcquireVmArgs {
    pub drm_fd: u32,
    pub gpu_id: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdRuntimeEnableArgs {
    pub r_debug: u64,
    pub mode_mask: u32,
    pub capabilities_mask: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdAllocMemoryArgs {
    pub va_addr: u64,
    pub size: u64,
    pub handle: u64,
    pub mmap_offset: u64,
    pub gpu_id: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdFreeMemoryArgs {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdMapMemoryArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdCreateEventArgs {
    pub event_page_offset: u64,
    pub event_trigger_data: u32,
    pub event_type: u32,
    pub auto_reset: u32,
    pub node_id: u32,
    pub event_id: u32,
    pub event_slot_index: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdWaitEventsArgs {
    pub events_ptr: u64,
    pub num_events: u32,
    pub wait_for_all: u32,
    pub timeout: u32,
    pub wait_result: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdEventData {
    pub payload: [u64; 3], // union of memory_exception_data / hw_exception_data (24 bytes)
    pub kfd_event_data_ext: u64,
    pub event_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdCreateQueueArgs {
    pub ring_base_address: u64,
    pub write_pointer_address: u64,
    pub read_pointer_address: u64,
    pub doorbell_offset: u64,
    pub ring_size: u32,
    pub gpu_id: u32,
    pub queue_type: u32,
    pub queue_percentage: u32,
    pub queue_priority: u32,
    pub queue_id: u32,
    pub eop_buffer_address: u64,
    pub eop_buffer_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub sdma_engine_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdDestroyQueueArgs {
    pub queue_id: u32,
    pub pad: u32,
}

// ============================================================================
// 3. RDNA3 (gfx1102 / gfx1103) PM4 + SDMA6 + HSA AQL Packet Encoders
// ============================================================================

pub mod pm4 {
    pub const PACKET3_DISPATCH_DIRECT: u32 = 0x15;
    pub const PACKET3_WAIT_REG_MEM: u32 = 0x3c;
    pub const PACKET3_INDIRECT_BUFFER: u32 = 0x3f;
    pub const PACKET3_EVENT_WRITE: u32 = 0x46;
    pub const PACKET3_RELEASE_MEM: u32 = 0x49;
    pub const PACKET3_ACQUIRE_MEM: u32 = 0x58;
    pub const PACKET3_SET_SH_REG: u32 = 0x76;
    pub const PACKET3_SET_SH_REG_START: u32 = 0x2c00;
    pub const INDIRECT_BUFFER_VALID: u32 = 0x80_0000;

    // RDNA3 (GC 11.0.1 / 11.0.2) SH register offsets relative to PACKET3_SET_SH_REG_START (0x2c00)
    pub const SH_COMPUTE_START_X: u32 = 0x204;
    pub const SH_COMPUTE_PGM_LO: u32 = 0x20c;
    pub const SH_COMPUTE_DISPATCH_SCRATCH_BASE_LO: u32 = 0x210;
    pub const SH_COMPUTE_PGM_RSRC1: u32 = 0x212;
    pub const SH_COMPUTE_RESOURCE_LIMITS: u32 = 0x215;
    pub const SH_COMPUTE_TMPRING_SIZE: u32 = 0x218;
    pub const SH_COMPUTE_RESTART_X: u32 = 0x21b;
    pub const SH_COMPUTE_PGM_RSRC3: u32 = 0x228;
    pub const SH_COMPUTE_USER_DATA_0: u32 = 0x240;

    // NBIO 4.3.1 (gfx1102) & 7.7.0 (gfx1103) HDP flush registers
    pub const HDP_FLUSH_REQ: u32 = 0xe26;
    pub const HDP_FLUSH_DONE: u32 = 0xe27;
    pub const HDP_CP2_MASK: u32 = 0x4;
    pub const HDP_SDMA0_MASK: u32 = 0x400;

    // Pre-verified control dwords (dumped directly from tinygrad pm4_nv + gc_11_0_2)
    pub const DISPATCH_INITIATOR_WAVE32: u32 = 0x8005;
    pub const DISPATCH_INITIATOR_WAVE64: u32 = 0x0005;
    pub const EVENT_CS_PARTIAL_FLUSH: u32 = 0x0407;
    pub const ACQUIRE_MEM_ALL: u32 = 0xc3f1;
    /// Full GL2+GL1+GL0 data cache invalidate WITHOUT mid-batch GLI_INV=1 instruction-cache nuke!
    pub const ACQUIRE_MEM_DATA: u32 = 0xc3f0;
    pub const ACQUIRE_MEM_EXEC: u32 = 0x03f0;
    pub const WRM_MEM_GEQ: u32 = 0x15;
    pub const WRM_MEM_EQ: u32 = 0x13;
    pub const WRM_HDP_EQ: u32 = 0x43;
    pub const RELEASE_MEM_EVENT_FLUSH: u32 = 0x0070_f514;
    pub const RELEASE_MEM_EVENT_TS: u32 = 0x0000_0514;
    pub const RELEASE_MEM_MEMSEL_TS: u32 = 0x6000_0000;
    pub const RELEASE_MEM_MEMSEL_32LO_INT: u32 = 0x2200_0000;
    /// int_sel=3 (send_data_after_write_confirm): guarantees GL2_WB write-confirm before fence visibility, ZERO IRQ!
    pub const RELEASE_MEM_MEMSEL_32LO_NOINT: u32 = 0x2300_0000;

    #[inline]
    pub const fn packet3(op: u32, count_minus_1: u32) -> u32 {
        (3u32 << 30) | ((count_minus_1 & 0x3fff) << 16) | ((op & 0xff) << 8)
    }
}

pub mod sdma6 {
    pub const COPY_LINEAR_HDR: u32 = 0x0000_0001;
    pub const FENCE_MTYPE3_HDR: u32 = 0x0003_0005;
    pub const TRAP_HDR: u32 = 0x0000_0006;
    pub const TIMESTAMP_GET_GLOBAL_HDR: u32 = 0x0000_020d;
    pub const POLL_MEM_GEQ_HDR: u32 = 0xd000_0008;
    pub const POLL_MEM_EQ_HDR: u32 = 0xb000_0008;
    pub const POLL_HDP_EQ_HDR: u32 = 0x3400_0008;
    pub const POLL_DW5_HDP: u32 = 0x0fff_000a;
    pub const POLL_DW5_MEM: u32 = 0x0fff_0004;
}

/// 64-byte HSA AQL `hsa_kernel_dispatch_packet_t` (for AQL queues & `enable_dispatch_ptr` SGPR).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AqlDispatchPacket {
    pub header: u16,
    pub setup: u16,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub workgroup_size_z: u16,
    pub reserved0: u16,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    pub kernel_object: u64,
    pub kernarg_address: u64,
    pub reserved2: u64,
    pub completion_signal: u64,
}

impl AqlDispatchPacket {
    pub fn new_dispatch(
        global_groups: [u32; 3],
        local_size: [u32; 3],
        private_segment_size: u32,
        group_segment_size: u32,
        kernel_object: u64,
        kernarg_address: u64,
        completion_signal: u64,
    ) -> Self {
        // HSA_PACKET_TYPE_KERNEL_DISPATCH = 2, barrier = 1, acquire = 2, release = 2
        let header: u16 = 2 | (1 << 8) | (2 << 9) | (2 << 11);
        let setup: u16 = 3; // 3 dimensions
        Self {
            header,
            setup,
            workgroup_size_x: local_size[0] as u16,
            workgroup_size_y: local_size[1] as u16,
            workgroup_size_z: local_size[2] as u16,
            reserved0: 0,
            grid_size_x: global_groups[0].saturating_mul(local_size[0]),
            grid_size_y: global_groups[1].saturating_mul(local_size[1]),
            grid_size_z: global_groups[2].saturating_mul(local_size[2]),
            private_segment_size,
            group_segment_size,
            kernel_object,
            kernarg_address,
            reserved2: 0,
            completion_signal,
        }
    }

    pub fn to_bytes(&self) -> [u8; 64] {
        // SAFETY: AqlDispatchPacket is #[repr(C)], 64 bytes, no padding holes (all fields naturally aligned).
        unsafe { std::mem::transmute_copy(self) }
    }
}

#[derive(Debug, Default, Clone)]
pub struct Pm4BuildStats {
    pub dispatches: usize,
    pub shadowed_sh_writes: usize,
    pub skipped_acquires: usize,
    pub internal_signals_noint: usize,
    pub final_signals_int: usize,
}

#[derive(Debug, Default, Clone)]
struct Pm4ShadowState {
    pgm_shifted: Option<u64>,
    rsrc12: Option<(u32, u32)>,
    rsrc3: Option<u32>,
    resource_limits_zeroed: bool,
    local_size: Option<[u32; 3]>,
    needs_acquire: bool,
    did_initial_mem_barrier: bool,
}

/// Optimized RDNA3 PM4 command buffer builder:
///   - Shadows unchanged SH compute registers (`PGM_LO`, `RSRC1/2/3`, `RESTART_X`, `RESOURCE_LIMITS`, `START_X`)
///   - Emits `ACQUIRE_MEM_EXEC` (`GLI_INV=0, GL2=0`) ONLY after `exec_barrier`/`wait_signal` (zero mid-batch I-cache nukes!)
///   - Emits `int_sel=none` on internal signals and `int_sel=int` ONLY on final graph completion signals (zero MSI-X storms!)
#[derive(Debug, Default, Clone)]
pub struct Pm4Builder {
    pub dwords: Vec<u32>,
    shadow: Pm4ShadowState,
    pub stats: Pm4BuildStats,
}

impl Pm4Builder {
    pub fn new() -> Self {
        Self {
            dwords: Vec::new(),
            shadow: Pm4ShadowState::default(),
            stats: Pm4BuildStats::default(),
        }
    }

    #[inline]
    pub fn pkt3(&mut self, op: u32, payload: &[u32]) {
        assert!(!payload.is_empty());
        self.dwords.push(pm4::packet3(op, (payload.len() - 1) as u32));
        self.dwords.extend_from_slice(payload);
    }

    #[inline]
    pub fn set_sh_reg(&mut self, sh_off: u32, vals: &[u32]) {
        self.dwords.push(pm4::packet3(pm4::PACKET3_SET_SH_REG, vals.len() as u32));
        self.dwords.push(sh_off);
        self.dwords.extend_from_slice(vals);
    }

    pub fn acquire_mem(&mut self, gcr_cntl: u32) {
        self.pkt3(
            pm4::PACKET3_ACQUIRE_MEM,
            &[0, 0xffff_ffff, 0xffff_ffff, 0, 0, 0, gcr_cntl],
        );
    }

    pub fn memory_barrier(&mut self) {
        // HDP flush REQ/DONE wait + full cache acquire_mem (called once at queue open or after cross-queue wait)
        self.pkt3(
            pm4::PACKET3_WAIT_REG_MEM,
            &[
                pm4::WRM_HDP_EQ,
                pm4::HDP_FLUSH_REQ,
                pm4::HDP_FLUSH_DONE,
                pm4::HDP_CP2_MASK,
                pm4::HDP_CP2_MASK,
                4,
            ],
        );
        if !self.shadow.did_initial_mem_barrier {
            self.acquire_mem(pm4::ACQUIRE_MEM_ALL);
            self.shadow.did_initial_mem_barrier = true;
        } else {
            self.acquire_mem(pm4::ACQUIRE_MEM_DATA);
        }
        self.shadow.needs_acquire = false;
    }

    pub fn exec_barrier(&mut self) {
        self.pkt3(pm4::PACKET3_EVENT_WRITE, &[pm4::EVENT_CS_PARTIAL_FLUSH]);
        self.shadow.needs_acquire = true;
    }

    pub fn wait_signal(&mut self, signal_va: u64, value: u32) {
        self.pkt3(
            pm4::PACKET3_WAIT_REG_MEM,
            &[
                pm4::WRM_MEM_GEQ,
                signal_va as u32,
                (signal_va >> 32) as u32,
                value,
                0xffff_ffff,
                4,
            ],
        );
        self.shadow.needs_acquire = true;
    }

    /// Emit `RELEASE_MEM` signal. `emit_irq=false` uses `int_sel=none` (zero PCIe MSI-X IRQ for internal sync);
    /// `emit_irq=true` uses `int_sel=send_interrupt_after_write_confirm` ONLY for final completion signals!
    pub fn release_mem_signal_ex(&mut self, signal_va: u64, value: u32, emit_irq: bool) {
        let memsel = if emit_irq {
            self.stats.final_signals_int += 1;
            pm4::RELEASE_MEM_MEMSEL_32LO_INT
        } else {
            self.stats.internal_signals_noint += 1;
            pm4::RELEASE_MEM_MEMSEL_32LO_NOINT
        };
        self.pkt3(
            pm4::PACKET3_RELEASE_MEM,
            &[
                pm4::RELEASE_MEM_EVENT_FLUSH,
                memsel,
                signal_va as u32,
                (signal_va >> 32) as u32,
                value,
                0,
                0,
            ],
        );
    }

    pub fn release_mem_signal(&mut self, signal_va: u64, value: u32) {
        self.release_mem_signal_ex(signal_va, value, true);
    }

    /// Emit a hardware EOP 64-bit GPU clock counter timestamp (`100 MHz` = `10 ns/tick` on RDNA3),
    /// with `cache_flush=false` and `int_sel=none`.
    pub fn timestamp(&mut self, dst_va: u64) {
        self.pkt3(
            pm4::PACKET3_RELEASE_MEM,
            &[
                pm4::RELEASE_MEM_EVENT_TS,
                pm4::RELEASE_MEM_MEMSEL_TS,
                dst_va as u32,
                (dst_va >> 32) as u32,
                0,
                0,
                0,
            ],
        );
    }

    /// Encode a compute kernel dispatch with SH register shadowing and gated `ACQUIRE_MEM`.
    /// Returns the dword offset inside `self.dwords` of `[gx, gy, gz]` so dynamic grids can be patched in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_kernel(
        &mut self,
        prog_entry_va: u64,
        rsrc1: u32,
        rsrc2: u32,
        rsrc3: u32,
        wave32: bool,
        kernargs_va: u64,
        dispatch_ptr_va: Option<u64>,
        scratch: Option<(u64, u32, u32)>, // (scratch_va, waves, wavesize_256b)
        enable_private_sgpr: bool,
        global_size: [u32; 3],
        local_size: [u32; 3],
    ) -> usize {
        self.stats.dispatches += 1;

        if let Some((scratch_va, waves, wavesize)) = scratch {
            self.exec_barrier();
            let tmpring = (waves & 0xfff) | ((wavesize & 0x7fff) << 12);
            self.set_sh_reg(pm4::SH_COMPUTE_TMPRING_SIZE, &[tmpring]);
            let s_shifted = scratch_va >> 8;
            self.set_sh_reg(
                pm4::SH_COMPUTE_DISPATCH_SCRATCH_BASE_LO,
                &[s_shifted as u32, (s_shifted >> 32) as u32],
            );
        }

        // Only emit L0/L1 acquire_mem (GLI_INV=0, GL2=0) when preceded by exec_barrier/wait_signal
        if self.shadow.needs_acquire {
            self.acquire_mem(pm4::ACQUIRE_MEM_EXEC);
            self.shadow.needs_acquire = false;
        } else {
            self.stats.skipped_acquires += 1;
        }

        let pgm = prog_entry_va >> 8;
        if self.shadow.pgm_shifted != Some(pgm) {
            self.set_sh_reg(pm4::SH_COMPUTE_PGM_LO, &[pgm as u32, (pgm >> 32) as u32]);
            self.shadow.pgm_shifted = Some(pgm);
        } else {
            self.stats.shadowed_sh_writes += 1;
        }

        if self.shadow.rsrc12 != Some((rsrc1, rsrc2)) {
            self.set_sh_reg(pm4::SH_COMPUTE_PGM_RSRC1, &[rsrc1, rsrc2]);
            self.shadow.rsrc12 = Some((rsrc1, rsrc2));
        } else {
            self.stats.shadowed_sh_writes += 1;
        }

        if self.shadow.rsrc3 != Some(rsrc3) {
            self.set_sh_reg(pm4::SH_COMPUTE_PGM_RSRC3, &[rsrc3]);
            self.shadow.rsrc3 = Some(rsrc3);
        } else {
            self.stats.shadowed_sh_writes += 1;
        }

        // NEVER shadow COMPUTE_RESTART_X/Y/Z: KFD CWSR MES preemption writes non-zero restart coords!
        self.set_sh_reg(pm4::SH_COMPUTE_RESTART_X, &[0, 0, 0]);

        let mut user_regs: Vec<u32> = Vec::with_capacity(8);
        if enable_private_sgpr {
            let s_va = scratch.map(|s| s.0).unwrap_or(0) | (1u64 << 63);
            user_regs.push(s_va as u32);
            user_regs.push((s_va >> 32) as u32);
            user_regs.push(0xffff_ffff);
            user_regs.push(0x20c1_4000);
        }
        if let Some(dptr) = dispatch_ptr_va {
            user_regs.push(dptr as u32);
            user_regs.push((dptr >> 32) as u32);
        }
        user_regs.push(kernargs_va as u32);
        user_regs.push((kernargs_va >> 32) as u32);
        self.set_sh_reg(pm4::SH_COMPUTE_USER_DATA_0, &user_regs);

        if !self.shadow.resource_limits_zeroed {
            self.set_sh_reg(pm4::SH_COMPUTE_RESOURCE_LIMITS, &[0]);
            self.shadow.resource_limits_zeroed = true;
        } else {
            self.stats.shadowed_sh_writes += 1;
        }

        if self.shadow.local_size != Some(local_size) {
            self.set_sh_reg(
                pm4::SH_COMPUTE_START_X,
                &[0, 0, 0, local_size[0], local_size[1], local_size[2], 0, 0],
            );
            self.shadow.local_size = Some(local_size);
        } else {
            self.stats.shadowed_sh_writes += 1;
        }

        let init = if wave32 {
            pm4::DISPATCH_INITIATOR_WAVE32
        } else {
            pm4::DISPATCH_INITIATOR_WAVE64
        };
        let grid_dword_offset = self.dwords.len() + 1;
        self.pkt3(
            pm4::PACKET3_DISPATCH_DIRECT,
            &[global_size[0], global_size[1], global_size[2], init],
        );
        grid_dword_offset
    }

    pub fn indirect_buffer_packet(ib_va: u64, num_dwords: u32) -> [u32; 4] {
        [
            pm4::packet3(pm4::PACKET3_INDIRECT_BUFFER, 2),
            ib_va as u32,
            (ib_va >> 32) as u32,
            num_dwords | pm4::INDIRECT_BUFFER_VALID,
        ]
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(self.dwords.as_ptr() as *const u8, self.dwords.len() * 4)
        }
    }
}

/// Optimized RDNA3 SDMA6 command buffer builder:
///   - `signal_ex(..., false)` omits `SDMA_OP_TRAP` (4 dwords, zero PCIe MSI-X IRQ for internal cross-GPU sync!)
///   - `signal_ex(..., true)` appends `SDMA_OP_TRAP` (6 dwords) ONLY on final completion signals.
#[derive(Debug, Default, Clone)]
pub struct Sdma6Builder {
    pub dwords: Vec<u32>,
    pub internal_signals_notrap: usize,
    pub final_signals_trap: usize,
}

impl Sdma6Builder {
    pub fn new() -> Self {
        Self {
            dwords: Vec::new(),
            internal_signals_notrap: 0,
            final_signals_trap: 0,
        }
    }

    pub fn memory_barrier(&mut self) {
        self.dwords.extend_from_slice(&[
            sdma6::POLL_HDP_EQ_HDR,
            pm4::HDP_FLUSH_DONE << 2,
            pm4::HDP_FLUSH_REQ << 2,
            pm4::HDP_SDMA0_MASK,
            pm4::HDP_SDMA0_MASK,
            sdma6::POLL_DW5_HDP,
        ]);
    }

    pub fn copy_linear(&mut self, dst_va: u64, src_va: u64, nbytes: usize) {
        let mut off = 0usize;
        while off < nbytes {
            let chunk = (nbytes - off).min(SDMA_MAX_COPY);
            let s = src_va + off as u64;
            let d = dst_va + off as u64;
            self.dwords.extend_from_slice(&[
                sdma6::COPY_LINEAR_HDR,
                (chunk - 1) as u32,
                0,
                s as u32,
                (s >> 32) as u32,
                d as u32,
                (d >> 32) as u32,
            ]);
            off += chunk;
        }
    }

    pub fn wait_signal(&mut self, signal_va: u64, value: u32) {
        self.dwords.extend_from_slice(&[
            sdma6::POLL_MEM_GEQ_HDR,
            signal_va as u32,
            (signal_va >> 32) as u32,
            value,
            0xffff_ffff,
            sdma6::POLL_DW5_MEM,
        ]);
    }

    pub fn signal_ex(&mut self, signal_va: u64, value: u32, emit_trap_irq: bool) {
        self.dwords.extend_from_slice(&[
            sdma6::FENCE_MTYPE3_HDR,
            signal_va as u32,
            (signal_va >> 32) as u32,
            value,
        ]);
        if emit_trap_irq {
            self.final_signals_trap += 1;
            self.dwords.extend_from_slice(&[sdma6::TRAP_HDR, 0]);
        } else {
            self.internal_signals_notrap += 1;
        }
    }

    pub fn signal(&mut self, signal_va: u64, value: u32) {
        self.signal_ex(signal_va, value, true);
    }

    /// Emit a hardware SDMA6 global 64-bit GPU clock timestamp (`100 MHz` = `10 ns/tick`).
    pub fn timestamp(&mut self, dst_va: u64) {
        self.dwords.extend_from_slice(&[
            sdma6::TIMESTAMP_GET_GLOBAL_HDR,
            dst_va as u32,
            (dst_va >> 32) as u32,
        ]);
    }
}

// ============================================================================
// 4. KFD Sysfs Topology Discovery (role-ordered: AMD:0=gfx1102, AMD:1=gfx1103)
// ============================================================================

#[derive(Debug, Clone)]
pub struct KfdGpuTopology {
    pub node_index: u32,
    pub gpu_id: u32,
    pub gfx_target_version: u32,
    pub arch: String,
    pub drm_render_minor: u32,
    pub simd_count: u32,
    pub max_waves_per_simd: u32,
    pub lds_size_in_kb: u32,
    pub max_slots_scratch_cu: u32,
    pub array_count: u32,
    pub simd_arrays_per_engine: u32,
    pub gc_version: (u32, u32, u32),
}

impl KfdGpuTopology {
    pub fn cu_count(&self) -> usize {
        (self.simd_count / 2) as usize
    }

    pub fn wave_count(&self) -> usize {
        (self.max_waves_per_simd * self.simd_count) as usize
    }

    pub fn se_count(&self) -> usize {
        let sa_per_se = self.simd_arrays_per_engine.max(1) as usize;
        (self.array_count as usize / sa_per_se).max(1)
    }

    /// Exact match to `ops_amd.py:867`: per-SE wave slots for `COMPUTE_TMPRING_SIZE`.
    pub fn scratch_waves(&self) -> u32 {
        (((self.max_slots_scratch_cu as usize) * self.cu_count()) / self.se_count()) as u32 & 0xfff
    }

    pub fn vgpr_size_per_cu(&self) -> usize {
        match self.gc_version {
            (11, 0, 0) | (11, 0, 1) | (11, 5, 1) | (12, 0, 0) | (12, 0, 1) => 0x60000,
            (9, _, _) => 0x80000,
            _ => 0x40000,
        }
    }
}

fn read_u32_file(path: &Path) -> Result<u32, String> {
    let s = fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
    s.trim().parse::<u32>().map_err(|e| format!("parse {:?}: {}", path, e))
}

fn read_gc_ip_version(drm_render_minor: u32, gfx_ver: u32) -> (u32, u32, u32) {
    // GC_HWID = 1 (am.GC_HWID = 1) or fallback from gfx_target_version (e.g. 110002 -> (11,0,2))
    let ip_base = format!("/sys/class/drm/renderD{}/device/ip_discovery/die/0/11/0", drm_render_minor);
    let p = Path::new(&ip_base);
    if p.exists() {
        if let (Ok(maj), Ok(min), Ok(rev)) = (
            read_u32_file(&p.join("major")),
            read_u32_file(&p.join("minor")),
            read_u32_file(&p.join("revision")),
        ) {
            return (maj, min, rev);
        }
    }
    (gfx_ver / 10000, (gfx_ver / 100) % 100, gfx_ver % 100)
}

/// Discover KFD GPU nodes in role order (`gfx1102` first as `AMD:0`, `gfx1103` second as `AMD:1`).
pub fn discover_kfd_gpus() -> Result<Vec<KfdGpuTopology>, String> {
    let base = Path::new("/sys/devices/virtual/kfd/kfd/topology/nodes");
    let entries = fs::read_dir(base).map_err(|e| format!("read_dir {:?}: {}", base, e))?;
    let mut nodes: Vec<u32> = entries
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok())
        .collect();
    nodes.sort_unstable();

    let mut gpus = Vec::new();
    for node_idx in nodes {
        let dir = base.join(node_idx.to_string());
        let gpu_id = match read_u32_file(&dir.join("gpu_id")) {
            Ok(id) if id != 0 => id,
            _ => continue,
        };
        let props_txt = fs::read_to_string(dir.join("properties"))
            .map_err(|e| format!("read properties for node {}: {}", node_idx, e))?;
        let mut props: HashMap<&str, u64> = HashMap::new();
        for line in props_txt.lines() {
            let mut it = line.split_whitespace();
            if let (Some(k), Some(v)) = (it.next(), it.next()) {
                if let Ok(n) = v.parse::<u64>() {
                    props.insert(k, n);
                }
            }
        }
        let gfx_ver = *props.get("gfx_target_version").unwrap_or(&0) as u32;
        let drm_minor = *props.get("drm_render_minor").unwrap_or(&128) as u32;
        let arch = format!("gfx{}{}{}", gfx_ver / 10000, (gfx_ver / 100) % 100, gfx_ver % 100);
        let gc_version = read_gc_ip_version(drm_minor, gfx_ver);
        gpus.push(KfdGpuTopology {
            node_index: node_idx,
            gpu_id,
            gfx_target_version: gfx_ver,
            arch,
            drm_render_minor: drm_minor,
            simd_count: *props.get("simd_count").unwrap_or(&0) as u32,
            max_waves_per_simd: *props.get("max_waves_per_simd").unwrap_or(&16) as u32,
            lds_size_in_kb: *props.get("lds_size_in_kb").unwrap_or(&64) as u32,
            max_slots_scratch_cu: *props.get("max_slots_scratch_cu").unwrap_or(&32) as u32,
            array_count: *props.get("array_count").unwrap_or(&2) as u32,
            simd_arrays_per_engine: *props.get("simd_arrays_per_engine").unwrap_or(&2) as u32,
            gc_version,
        });
    }

    // Match np_kfd.py role order: gfx1102 (RX 7600S) -> AMD:0, gfx1103 (780M) -> AMD:1
    gpus.sort_by_key(|g| match g.gfx_target_version {
        110002 => 0,
        110003 => 1,
        v => 10 + v,
    });
    Ok(gpus)
}

// ============================================================================
// 5. Live KFD Context, Memory Buffers, and Hardware Queues
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocKind {
    /// Device-local VRAM (not CPU-mapped)
    VramDeviceOnly,
    /// Host-visible VRAM via ReBAR (`VRAM | PUBLIC`)
    VramRebar,
    /// Coherent uncached GTT host memory (`GTT | COHERENT | UNCACHED | PUBLIC`)
    HostUncachedGtt,
    /// Cached GTT host memory (`GTT | PUBLIC`, 55 GB/s DDR5 fallback when USERPTR hits pool limits)
    HostCachedGtt,
    /// Cached page-aligned USERPTR host memory (matches `ops_amd.py` `host=True, uncached=False` for 55-60 GB/s DDR5 RAM banks)
    HostUserptr,
    /// Coherent uncached USERPTR host memory (for cross-GPU staging)
    HostUserptrCoherent,
}

pub struct KfdBuffer {
    pub va: u64,
    pub size: usize,
    pub alloc_size: usize,
    pub handle: u64,
    pub cpu_ptr: Option<*mut u8>,
    pub gpu_id: u32,
    pub mapped_gpus: Vec<u32>,
    kfd_fd: i32,
    is_userptr: bool,
}

impl KfdBuffer {
    pub fn slice(&self) -> Result<&[u8], String> {
        let p = self.cpu_ptr.ok_or_else(|| "buffer is not CPU-accessible".to_string())?;
        Ok(unsafe { std::slice::from_raw_parts(p, self.size) })
    }

    pub fn slice_mut(&mut self) -> Result<&mut [u8], String> {
        let p = self.cpu_ptr.ok_or_else(|| "buffer is not CPU-accessible".to_string())?;
        Ok(unsafe { std::slice::from_raw_parts_mut(p, self.size) })
    }

    pub fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), String> {
        let dst = self.slice_mut()?;
        if offset + data.len() > dst.len() {
            return Err(format!("write out of bounds: {}+{} > {}", offset, data.len(), dst.len()));
        }
        dst[offset..offset + data.len()].copy_from_slice(data);
        Ok(())
    }

    pub fn read_u64_volatile(&self, byte_offset: usize) -> u64 {
        let p = self.cpu_ptr.expect("volatile read requires CPU-mapped buffer");
        unsafe { ptr::read_volatile(p.add(byte_offset) as *const u64) }
    }

    pub fn write_u64_volatile(&self, byte_offset: usize, val: u64) {
        let p = self.cpu_ptr.expect("volatile write requires CPU-mapped buffer");
        unsafe { ptr::write_volatile(p.add(byte_offset) as *mut u64, val) }
    }

    pub fn map_to_gpu(&mut self, gpu_id: u32) -> Result<(), String> {
        if self.mapped_gpus.contains(&gpu_id) {
            return Ok(());
        }
        kfd_map_handle(self.kfd_fd, self.handle, gpu_id)?;
        self.mapped_gpus.push(gpu_id);
        Ok(())
    }
}

impl Drop for KfdBuffer {
    fn drop(&mut self) {
        for &gid in &self.mapped_gpus {
            let _ = kfd_unmap_handle(self.kfd_fd, self.handle, gid);
        }
        unsafe {
            if self.va != 0 {
                munmap(self.va as *mut u8, self.alloc_size);
            }
            let mut free_args = KfdFreeMemoryArgs { handle: self.handle };
            let _ = ioctl(self.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free_args);
        }
    }
}

fn kfd_map_handle(kfd_fd: i32, handle: u64, gpu_id: u32) -> Result<(), String> {
    const MAX_EAGAIN_RETRIES: usize = 8;
    for attempt in 0..=MAX_EAGAIN_RETRIES {
        let mut gpus = [gpu_id];
        let mut args = KfdMapMemoryArgs {
            handle,
            device_ids_array_ptr: gpus.as_mut_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        let rc = unsafe { ioctl(kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut args) };
        if rc == 0 && args.n_success == 1 {
            return Ok(());
        }
        let os_err = std::io::Error::last_os_error();
        let errno = os_err.raw_os_error().unwrap_or(0);
        // Linux EAGAIN (11): retry transient MMU-notifier / large USERPTR map contention
        if errno == 11 && attempt < MAX_EAGAIN_RETRIES {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        }
        return Err(format!(
            "AMDKFD_IOC_MAP_MEMORY_TO_GPU(gpu_id={}, n_success={}, attempt={}): {}",
            gpu_id, args.n_success, attempt, os_err
        ));
    }
    unreachable!()
}

fn kfd_unmap_handle(kfd_fd: i32, handle: u64, gpu_id: u32) -> Result<(), String> {
    let mut gpus = [gpu_id];
    let mut args = KfdMapMemoryArgs {
        handle,
        device_ids_array_ptr: gpus.as_mut_ptr() as u64,
        n_devices: 1,
        n_success: 0,
    };
    let rc = unsafe { ioctl(kfd_fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &mut args) };
    if rc < 0 {
        return Err(last_os_err("AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU"));
    }
    Ok(())
}

pub struct KfdQueue {
    pub queue_id: u32,
    pub queue_type: u32,
    pub ring: KfdBuffer,
    pub gart: KfdBuffer,
    pub eop: Option<KfdBuffer>,
    pub cwsr: Option<KfdBuffer>,
    pub doorbell_ptr: *mut u64,
    pub put_value: u64,
    kfd_fd: i32,
}

/// Hardware store fence draining x86_64 Write-Combining (WC) buffers (`VramRebar`,
/// `HostUncachedGtt` rings/signals/kernargs/WPTR) before MMIO doorbell writes or
/// cross-device visibility. `std::sync::atomic::fence(Ordering::Release)` emits
/// zero instructions on x86_64 and does NOT flush WC buffers!
#[inline(always)]
pub fn wc_sfence() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    fence(Ordering::SeqCst);
}

impl KfdQueue {
    /// Submit a PM4 Indirect Buffer command stream to the compute ring and ring doorbell.
    pub fn submit_pm4_ib(&mut self, ib_va: u64, ib_dwords: u32) {
        let pkt = Pm4Builder::indirect_buffer_packet(ib_va, ib_dwords);
        let ring_dwords = (self.ring.size / 4) as u64;
        let p = self.put_value;
        let tail = (p % ring_dwords) as usize;
        let ring_base = self.ring.cpu_ptr.expect("ring must be host-mapped") as *mut u32;
        for (i, &dw) in pkt.iter().enumerate() {
            let idx = (tail + i) % (ring_dwords as usize);
            unsafe {
                ptr::write_volatile(ring_base.add(idx), dw);
            }
        }
        let nxt = p + pkt.len() as u64;
        wc_sfence();
        self.gart.write_u64_volatile(AMD_QUEUE_WPTR_OFF, nxt);
        wc_sfence();
        self.put_value = nxt;
        unsafe {
            ptr::write_volatile(self.doorbell_ptr, nxt);
        }
        wc_sfence();
    }

    /// Submit an SDMA6 packet stream contiguously to the SDMA ring and ring doorbell.
    pub fn submit_sdma6(&mut self, dwords: &[u32]) -> Result<(), String> {
        let rs = self.ring.size / 4;
        let size_dw = dwords.len();
        if size_dw > rs {
            return Err("SDMA command buffer exceeds ring size".to_string());
        }
        let ring_base = self.ring.cpu_ptr.expect("sdma ring must be host-mapped") as *mut u32;
        let put_b = self.put_value;
        let tail = ((put_b % (rs as u64 * 4)) / 4) as usize;
        let fits = size_dw <= rs - tail;
        let (start_dw, zero_amt) = if fits { (tail, 0) } else { (0, rs - tail) };
        if zero_amt > 0 {
            unsafe {
                ptr::write_bytes(ring_base.add(tail), 0, zero_amt);
            }
        }
        unsafe {
            ptr::copy_nonoverlapping(dwords.as_ptr(), ring_base.add(start_dw), size_dw);
        }
        let next_put = put_b + ((zero_amt + size_dw) as u64) * 4;
        wc_sfence();
        self.gart.write_u64_volatile(AMD_QUEUE_WPTR_OFF, next_put);
        wc_sfence();
        self.put_value = next_put;
        unsafe {
            ptr::write_volatile(self.doorbell_ptr, next_put);
        }
        wc_sfence();
        Ok(())
    }
}

impl Drop for KfdQueue {
    fn drop(&mut self) {
        let mut args = KfdDestroyQueueArgs {
            queue_id: self.queue_id,
            pad: 0,
        };
        unsafe {
            let _ = ioctl(self.kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &mut args);
        }
    }
}

pub struct KfdDevice {
    pub topo: KfdGpuTopology,
    pub kfd_fd: i32,
    pub drm_fd: i32,
    doorbells_maps: Vec<(*mut u8, u64)>,
    events: [KfdEventData; 3],
    pub compute_queue: Option<KfdQueue>,
    pub sdma_queue: Option<KfdQueue>,
}

impl KfdDevice {
    pub fn alloc(&self, size: usize, kind: AllocKind) -> Result<KfdBuffer, String> {
        match self.alloc_raw(size, kind) {
            Ok(b) => Ok(b),
            Err(e) if kind == AllocKind::HostUserptr => {
                eprintln!(
                    "[kfd] USERPTR alloc/map ({} MiB, gpu_id={}) failed ({}); falling back to same-device cached GTT!",
                    size / (1024 * 1024),
                    self.topo.gpu_id,
                    e
                );
                self.alloc_raw(size, AllocKind::HostCachedGtt)
                    .or_else(|_| self.alloc_raw(size, AllocKind::HostUncachedGtt))
            }
            Err(e) if kind == AllocKind::HostUserptrCoherent => {
                eprintln!(
                    "[kfd] Coherent USERPTR alloc/map ({} MiB, gpu_id={}) failed ({}); falling back to uncached GTT!",
                    size / (1024 * 1024),
                    self.topo.gpu_id,
                    e
                );
                self.alloc_raw(size, AllocKind::HostUncachedGtt)
            }
            Err(e) => Err(e),
        }
    }

    fn alloc_raw(&self, size: usize, kind: AllocKind) -> Result<KfdBuffer, String> {
        let req_size = size.max(1);
        let alloc_size = round_up(req_size, PAGE_SIZE);
        let mut flags = KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let is_userptr = matches!(kind, AllocKind::HostUserptr | AllocKind::HostUserptrCoherent);
        let need_cpu_ptr = !matches!(kind, AllocKind::VramDeviceOnly);

        match kind {
            AllocKind::VramDeviceOnly => {
                flags |= KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
            }
            AllocKind::VramRebar => {
                flags |= KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
            }
            AllocKind::HostUncachedGtt => {
                flags |= KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
                    | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
                    | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
            }
            AllocKind::HostCachedGtt => {
                flags |= KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
            }
            AllocKind::HostUserptr => {
                flags |= KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
            }
            AllocKind::HostUserptrCoherent => {
                flags |= KFD_IOC_ALLOC_MEM_FLAGS_USERPTR
                    | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
                    | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
                    | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
            }
        }

        let (va_ptr, mmap_offset_in) = if is_userptr {
            let p = unsafe {
                mmap(
                    ptr::null_mut(),
                    alloc_size,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p == MAP_FAILED {
                return Err(last_os_err("anon mmap for USERPTR"));
            }
            if alloc_size >= (2 << 20) {
                unsafe {
                    let _ = madvise(p, alloc_size, MADV_HUGEPAGE);
                }
            }
            (p, p as u64)
        } else {
            let p = unsafe {
                mmap(
                    ptr::null_mut(),
                    alloc_size,
                    PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            if p == MAP_FAILED {
                return Err(last_os_err("VA reserve mmap"));
            }
            (p, 0u64)
        };

        let mut args = KfdAllocMemoryArgs {
            va_addr: va_ptr as u64,
            size: alloc_size as u64,
            handle: 0,
            mmap_offset: mmap_offset_in,
            gpu_id: self.topo.gpu_id,
            flags,
        };

        let rc = unsafe { ioctl(self.kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut args) };
        if rc < 0 {
            unsafe {
                munmap(va_ptr, alloc_size);
            }
            return Err(last_os_err(&format!(
                "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(size={}, kind={:?}, gpu_id={})",
                alloc_size, kind, self.topo.gpu_id
            )));
        }

        if !is_userptr {
            let mapped = unsafe {
                mmap(
                    args.va_addr as *mut u8,
                    args.size as usize,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_FIXED,
                    self.drm_fd,
                    args.mmap_offset as i64,
                )
            };
            if mapped == MAP_FAILED || (mapped as u64) != args.va_addr {
                let mut free_args = KfdFreeMemoryArgs { handle: args.handle };
                unsafe {
                    let _ = ioctl(self.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free_args);
                    munmap(va_ptr, alloc_size);
                }
                return Err(last_os_err("drm_fd mmap MAP_FIXED"));
            }
        }

        if let Err(e) = kfd_map_handle(self.kfd_fd, args.handle, self.topo.gpu_id) {
            let mut free_args = KfdFreeMemoryArgs { handle: args.handle };
            unsafe {
                let _ = ioctl(self.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free_args);
                munmap(va_ptr, alloc_size);
            }
            return Err(e);
        }

        Ok(KfdBuffer {
            va: args.va_addr,
            size: req_size,
            alloc_size,
            handle: args.handle,
            cpu_ptr: if need_cpu_ptr { Some(args.va_addr as *mut u8) } else { None },
            gpu_id: self.topo.gpu_id,
            mapped_gpus: vec![self.topo.gpu_id],
            kfd_fd: self.kfd_fd,
            is_userptr,
        })
    }

    fn create_queue_internal(
        &mut self,
        queue_type: u32,
        ring_size: usize,
        eop_size: usize,
        ctx_save_restore_size: usize,
        ctl_stack_size: usize,
        debug_memory_size: usize,
    ) -> Result<KfdQueue, String> {
        let ring = self.alloc(ring_size, AllocKind::HostUncachedGtt)?;
        let mut gart = self.alloc(0x100, AllocKind::HostUncachedGtt)?;
        gart.slice_mut()?.fill(0);

        let eop = if eop_size > 0 {
            Some(self.alloc(eop_size, AllocKind::VramDeviceOnly)?)
        } else {
            None
        };
        let cwsr = if ctx_save_restore_size > 0 {
            let total = round_up(ctx_save_restore_size + debug_memory_size, PAGE_SIZE);
            Some(self.alloc(total, AllocKind::VramDeviceOnly)?)
        } else {
            None
        };

        let mut qargs = KfdCreateQueueArgs {
            ring_base_address: ring.va,
            write_pointer_address: gart.va + AMD_QUEUE_WPTR_OFF as u64,
            read_pointer_address: gart.va + AMD_QUEUE_RPTR_OFF as u64,
            doorbell_offset: 0,
            ring_size: ring.alloc_size as u32,
            gpu_id: self.topo.gpu_id,
            queue_type,
            queue_percentage: KFD_MAX_QUEUE_PERCENTAGE,
            queue_priority: 7,
            queue_id: 0,
            eop_buffer_address: eop.as_ref().map(|b| b.va).unwrap_or(0),
            eop_buffer_size: eop.as_ref().map(|b| b.alloc_size as u64).unwrap_or(0),
            ctx_save_restore_address: cwsr.as_ref().map(|b| b.va).unwrap_or(0),
            ctx_save_restore_size: ctx_save_restore_size as u32,
            ctl_stack_size: ctl_stack_size as u32,
            sdma_engine_id: 0,
            pad: 0,
        };

        let rc = unsafe { ioctl(self.kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &mut qargs) };
        if rc < 0 {
            return Err(last_os_err(&format!(
                "AMDKFD_IOC_CREATE_QUEUE(type={}, gpu_id={})",
                queue_type, self.topo.gpu_id
            )));
        }

        let base = qargs.doorbell_offset & !0x1fffu64;
        let (db_map, db_base) = match self.doorbells_maps.iter().copied().find(|&(_, b)| b == base) {
            Some(pair) => pair,
            None => {
                let p = unsafe {
                    mmap(
                        ptr::null_mut(),
                        0x2000,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        self.kfd_fd,
                        base as i64,
                    )
                };
                if p == MAP_FAILED {
                    return Err(last_os_err("mmap KFD doorbell page"));
                }
                self.doorbells_maps.push((p, base));
                (p, base)
            }
        };

        let db_off = (qargs.doorbell_offset - db_base) as usize;
        let doorbell_ptr = unsafe { db_map.add(db_off) as *mut u64 };

        Ok(KfdQueue {
            queue_id: qargs.queue_id,
            queue_type,
            ring,
            gart,
            eop,
            cwsr,
            doorbell_ptr,
            put_value: 0,
            kfd_fd: self.kfd_fd,
        })
    }

    pub fn ensure_compute_queue(&mut self) -> Result<&mut KfdQueue, String> {
        if self.compute_queue.is_none() {
            let cu_cnt = self.topo.cu_count();
            let wave_cnt = self.topo.wave_count();
            let vgpr = self.topo.vgpr_size_per_cu();
            let wg_data_size = round_up((vgpr + 0x4000 + 0x10000 + 0x1000) * cu_cnt, PAGE_SIZE);
            let ctl_stack_size = round_up(12 * wave_cnt + 8 + 40, PAGE_SIZE);
            let debug_size = round_up(wave_cnt * 32, 64);
            let q = self.create_queue_internal(
                KFD_IOC_QUEUE_TYPE_COMPUTE,
                RING_SIZE,
                0x1000,
                wg_data_size + ctl_stack_size,
                ctl_stack_size,
                debug_size,
            )?;
            self.compute_queue = Some(q);
        }
        Ok(self.compute_queue.as_mut().unwrap())
    }

    pub fn ensure_sdma_queue(&mut self) -> Result<&mut KfdQueue, String> {
        if self.sdma_queue.is_none() {
            let q = self.create_queue_internal(KFD_IOC_QUEUE_TYPE_SDMA, RING_SIZE, 0, 0, 0, 0)?;
            self.sdma_queue = Some(q);
        }
        Ok(self.sdma_queue.as_mut().unwrap())
    }

    /// Sub-microsecond spin-wait until `*signal_slot >= target`, with KFD fault/event fallback ONLY after 100ms!
    pub fn wait_signal(&mut self, sig_buf: &KfdBuffer, byte_offset: usize, target: u64, timeout: Duration) -> Result<(), String> {
        let start = Instant::now();
        let spin_budget = Duration::from_millis(100);
        let mut spins: u32 = 0;
        loop {
            let cur = sig_buf.read_u64_volatile(byte_offset);
            if cur >= target {
                fence(Ordering::Acquire);
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            if (spins & 0xfff) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let elapsed = start.elapsed();
            if elapsed >= timeout {
                return Err(format!(
                    "GPU timeout waiting for signal >= {} (got {}) on {} (gpu_id={})",
                    target, cur, self.topo.arch, self.topo.gpu_id
                ));
            }
            if elapsed < spin_budget {
                std::hint::spin_loop();
                continue;
            }
            // Only enter KFD event wait after 100ms (detects MMU/HW faults without 5ms latency on normal dispatches!)
            let mut wait_args = KfdWaitEventsArgs {
                events_ptr: self.events.as_mut_ptr() as u64,
                num_events: 3,
                wait_for_all: 0,
                timeout: 2,
                wait_result: 0,
            };
            unsafe {
                let _ = ioctl(self.kfd_fd, AMDKFD_IOC_WAIT_EVENTS, &mut wait_args);
            }
            if (self.events[1].payload[0] >> 32) != 0 || self.events[2].payload[0] != 0 {
                return Err(format!(
                    "KFD GPU fault detected on {}! mem_exc={:?} hw_exc={:?}",
                    self.topo.arch, self.events[1].payload, self.events[2].payload
                ));
            }
        }
    }
}

impl Drop for KfdDevice {
    fn drop(&mut self) {
        self.compute_queue = None;
        self.sdma_queue = None;
        for (ptr, _) in self.doorbells_maps.drain(..) {
            unsafe {
                munmap(ptr, 0x2000);
            }
        }
        if self.drm_fd >= 0 {
            unsafe {
                close(self.drm_fd);
            }
        }
    }
}

pub struct KfdRuntime {
    pub kfd_fd: i32,
    pub kfd_version: (u32, u32),
    pub devices: Vec<KfdDevice>,
    _event_page: Option<KfdBuffer>,
}

impl KfdRuntime {
    pub fn open() -> Result<Self, String> {
        let topos = discover_kfd_gpus()?;
        if topos.is_empty() {
            return Err("No usable AMD KFD GPUs found in sysfs topology".to_string());
        }
        let kfd_path = CString::new("/dev/kfd").unwrap();
        let kfd_fd = unsafe { open(kfd_path.as_ptr(), O_RDWR | O_CLOEXEC) };
        if kfd_fd < 0 {
            return Err(last_os_err("open(/dev/kfd)"));
        }

        let mut ver = KfdGetVersionArgs::default();
        if unsafe { ioctl(kfd_fd, AMDKFD_IOC_GET_VERSION, &mut ver) } < 0 {
            unsafe { close(kfd_fd) };
            return Err(last_os_err("AMDKFD_IOC_GET_VERSION"));
        }
        let kfd_version = (ver.major_version, ver.minor_version);

        let mut devices = Vec::with_capacity(topos.len());
        let mut event_page: Option<KfdBuffer> = None;

        for topo in topos {
            let drm_path = CString::new(format!("/dev/dri/renderD{}", topo.drm_render_minor)).unwrap();
            let drm_fd = unsafe { open(drm_path.as_ptr(), O_RDWR | O_CLOEXEC) };
            if drm_fd < 0 {
                return Err(last_os_err(&format!("open(/dev/dri/renderD{})", topo.drm_render_minor)));
            }
            let mut vm = KfdAcquireVmArgs {
                drm_fd: drm_fd as u32,
                gpu_id: topo.gpu_id,
            };
            if unsafe { ioctl(kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &mut vm) } < 0 {
                unsafe { close(drm_fd) };
                return Err(last_os_err(&format!("AMDKFD_IOC_ACQUIRE_VM(gpu_id={})", topo.gpu_id)));
            }
            if kfd_version >= (1, 14) {
                let mut re = KfdRuntimeEnableArgs {
                    r_debug: 0,
                    mode_mask: 0,
                    capabilities_mask: 0,
                };
                let _ = unsafe { ioctl(kfd_fd, AMDKFD_IOC_RUNTIME_ENABLE, &mut re) };
            }

            let mut dev = KfdDevice {
                topo,
                kfd_fd,
                drm_fd,
                doorbells_maps: Vec::new(),
                events: [KfdEventData::default(); 3],
                compute_queue: None,
                sdma_queue: None,
            };

            // Create / share the 32 KiB event page + 3 events (signal, memory fault, hw fault)
            if event_page.is_none() {
                let ep = dev.alloc(0x8000, AllocKind::HostUncachedGtt)?;
                let mut ev = KfdCreateEventArgs {
                    event_page_offset: ep.handle,
                    ..Default::default()
                };
                if unsafe { ioctl(kfd_fd, AMDKFD_IOC_CREATE_EVENT, &mut ev) } < 0 {
                    return Err(last_os_err("AMDKFD_IOC_CREATE_EVENT(page)"));
                }
                event_page = Some(ep);
            } else if let Some(ref mut ep) = event_page {
                ep.map_to_gpu(dev.topo.gpu_id)?;
            }

            for (i, etype) in [KFD_IOC_EVENT_SIGNAL, KFD_IOC_EVENT_MEMORY, KFD_IOC_EVENT_HW_EXCEPTION]
                .into_iter()
                .enumerate()
            {
                let mut ev = KfdCreateEventArgs {
                    event_type: etype,
                    auto_reset: u32::from(etype == KFD_IOC_EVENT_SIGNAL),
                    ..Default::default()
                };
                if unsafe { ioctl(kfd_fd, AMDKFD_IOC_CREATE_EVENT, &mut ev) } < 0 {
                    return Err(last_os_err("AMDKFD_IOC_CREATE_EVENT"));
                }
                dev.events[i].event_id = ev.event_id;
            }

            devices.push(dev);
        }

        Ok(Self {
            kfd_fd,
            kfd_version,
            devices,
            _event_page: event_page,
        })
    }

    pub fn device_index(&self, name: &str) -> Result<usize, String> {
        let base = name.strip_suffix(":host").unwrap_or(name);
        let idx = match base {
            "AMD" | "AMD:0" | "CPU" => 0,
            s if s.starts_with("AMD:") => s[4..].parse::<usize>().map_err(|e| format!("bad device '{}': {}", name, e))?,
            other => return Err(format!("unsupported device '{}'", other)),
        };
        if idx >= self.devices.len() {
            return Err(format!("device '{}' out of range (found {} GPUs)", name, self.devices.len()));
        }
        Ok(idx)
    }
}

impl Drop for KfdRuntime {
    fn drop(&mut self) {
        self.devices.clear();
        self._event_page = None;
        if self.kfd_fd >= 0 {
            unsafe {
                close(self.kfd_fd);
            }
        }
    }
}

/// Returns true if a TinyGrad/AOT device string targets host-pinned memory (e.g. `AMD:0:host`, `AMD:host`, `CPU`).
pub fn is_host_device(name: &str) -> bool {
    name == "CPU" || name.ends_with(":host")
}
