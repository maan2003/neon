//! DeepSeek-V4.1-Flash-1214 Variable-K EXL3 Expert Binary Index (`DSV41EXP`)
//! and Size-Classed Variable-Size 3-Tier MoE Cache (`Dsv41MoECache`).
//!
//! Matches `dsv41-tg/pack_dsv41.py` byte-for-byte:
//!   - 64-byte `#[repr(C)]` `ExpertIndexHeader` (`<8s12IQ`, magic `b"DSV41EXP"`)
//!   - 64-byte `#[repr(C)]` `ExpertIndexEntry` (`<Q11I4B2I`), 1 entry per `(layer_idx, exp_id)`
//!   - 4096B-aligned variable-size blobs (`4.26 MiB`..`10.59 MiB`, avg `6.58 MiB`) with
//!     9 independent 64B-aligned sub-tensors (`w1/w3/w2` trellis + `suh/svh`) and
//!     per-matrix variable bitwidths `k2_w1, k2_w3, k2_w2 in {2, 3, 4, 5}`.
//!
//! Size-classed 3-tier pool (`Dsv41MoECache`):
//!   - Computes optimal 4096B-aligned size classes (default 3: Small / Medium / Large) via exact DP
//!     over the distinct `blob_bytes` histogram in `experts.idx`, packing ~20-24% MORE experts into
//!     fixed VRAM (2.3 GiB) and DDR5 RAM (10 GiB) budgets compared to uniform `max_blob_bytes` slots!
//!   - O(1) flat direct-indexed lookup (ZERO `HashMap` on hot path).
//!   - O(1) per-class step-granular LRU eviction (`last_used_step`: tokens in the same decode step
//!     share recency; pin-safe during active layer dispatch).
//!   - Unified zero-copy Tier-1 + Bounce slots per size class: promoting a Tier-2 NVMe miss into
//!     Tier-1 RAM on `finish_layer` is an O(1) slot ownership swap with ZERO memcpy!
//!   - Parallel 128 KiB chunked O_DIRECT variable-size `pread` / `io_uring` via `NvmeExpertStreamer`.

#![allow(dead_code)]

use crate::nvme::{AlignedBuffer, NvmeExpertStreamer, PAGE_SIZE};
use std::collections::BTreeMap;
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::Path;

const MADV_HUGEPAGE: i32 = 14;

extern "C" {
    fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
}

// ---------------------------------------------------------------------------
// Locked Binary Index Constants (matching `dsv41-tg/pack_dsv41.py`)
// ---------------------------------------------------------------------------

pub const IDX_MAGIC: &[u8; 8] = b"DSV41EXP";
pub const IDX_VERSION: u32 = 1;
pub const FLAG_ROUTED: u32 = 0;
pub const FLAG_MTP: u32 = 1;

pub const IDX_PAGE_SIZE: u32 = 4096;
pub const IDX_SUB_ALIGN: u32 = 64;
pub const IDX_HEADER_BYTES: usize = 64;
pub const IDX_ENTRY_BYTES: usize = 64;

pub const DEFAULT_MUL1: u32 = 0x83DC_D12D;
pub const DEFAULT_HIDDEN_SIZE: u32 = 5120;
pub const DEFAULT_INTER_SIZE: u32 = 2304;

pub const MIN_K2: u8 = 2; // 1.0 bpw
pub const MAX_K2: u8 = 5; // 2.5 bpw

pub const MAX_SIZE_CLASSES: usize = 8;
const NONE_NODE: u32 = u32::MAX;

#[inline]
pub const fn align_up_u32(val: u32, align: u32) -> u32 {
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val + (align - rem)
    }
}

#[inline]
pub const fn align_up_usize(val: usize, align: usize) -> usize {
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val + (align - rem)
    }
}

// ---------------------------------------------------------------------------
// Exact 64-byte `#[repr(C)]` Binary Header & Entry
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertIndexHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub num_layers: u32,
    pub experts_per_layer: u32,
    pub hidden_size: u32,
    pub inter_size: u32,
    pub page_size: u32,
    pub sub_align: u32,
    pub entry_bytes: u32,
    pub mul1: u32,
    pub max_blob_bytes: u32,
    pub reserved: u32,
    pub total_bin_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertIndexEntry {
    pub file_offset: u64,
    pub blob_bytes: u32,
    pub raw_bytes: u32,
    pub off_w1_trellis: u32,
    pub off_w3_trellis: u32,
    pub off_w2_trellis: u32,
    pub off_w1_suh: u32,
    pub off_w1_svh: u32,
    pub off_w3_suh: u32,
    pub off_w3_svh: u32,
    pub off_w2_suh: u32,
    pub off_w2_svh: u32,
    pub k2_w1: u8,
    pub k2_w3: u8,
    pub k2_w2: u8,
    pub reserved_u8: u8,
    pub layer_id: u32,
    pub exp_id: u32,
}

// Compile-time ABI layout verification against `pack_dsv41.py` (`<8s12IQ` and `<Q11I4B2I`)
const _: () = {
    assert!(size_of::<ExpertIndexHeader>() == IDX_HEADER_BYTES);
    assert!(offset_of!(ExpertIndexHeader, magic) == 0);
    assert!(offset_of!(ExpertIndexHeader, version) == 8);
    assert!(offset_of!(ExpertIndexHeader, flags) == 12);
    assert!(offset_of!(ExpertIndexHeader, num_layers) == 16);
    assert!(offset_of!(ExpertIndexHeader, experts_per_layer) == 20);
    assert!(offset_of!(ExpertIndexHeader, hidden_size) == 24);
    assert!(offset_of!(ExpertIndexHeader, inter_size) == 28);
    assert!(offset_of!(ExpertIndexHeader, page_size) == 32);
    assert!(offset_of!(ExpertIndexHeader, sub_align) == 36);
    assert!(offset_of!(ExpertIndexHeader, entry_bytes) == 40);
    assert!(offset_of!(ExpertIndexHeader, mul1) == 44);
    assert!(offset_of!(ExpertIndexHeader, max_blob_bytes) == 48);
    assert!(offset_of!(ExpertIndexHeader, reserved) == 52);
    assert!(offset_of!(ExpertIndexHeader, total_bin_bytes) == 56);

    assert!(size_of::<ExpertIndexEntry>() == IDX_ENTRY_BYTES);
    assert!(offset_of!(ExpertIndexEntry, file_offset) == 0);
    assert!(offset_of!(ExpertIndexEntry, blob_bytes) == 8);
    assert!(offset_of!(ExpertIndexEntry, raw_bytes) == 12);
    assert!(offset_of!(ExpertIndexEntry, off_w1_trellis) == 16);
    assert!(offset_of!(ExpertIndexEntry, off_w3_trellis) == 20);
    assert!(offset_of!(ExpertIndexEntry, off_w2_trellis) == 24);
    assert!(offset_of!(ExpertIndexEntry, off_w1_suh) == 28);
    assert!(offset_of!(ExpertIndexEntry, off_w1_svh) == 32);
    assert!(offset_of!(ExpertIndexEntry, off_w3_suh) == 36);
    assert!(offset_of!(ExpertIndexEntry, off_w3_svh) == 40);
    assert!(offset_of!(ExpertIndexEntry, off_w2_suh) == 44);
    assert!(offset_of!(ExpertIndexEntry, off_w2_svh) == 48);
    assert!(offset_of!(ExpertIndexEntry, k2_w1) == 52);
    assert!(offset_of!(ExpertIndexEntry, k2_w3) == 53);
    assert!(offset_of!(ExpertIndexEntry, k2_w2) == 54);
    assert!(offset_of!(ExpertIndexEntry, reserved_u8) == 55);
    assert!(offset_of!(ExpertIndexEntry, layer_id) == 56);
    assert!(offset_of!(ExpertIndexEntry, exp_id) == 60);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertBlobLayout {
    pub k2_w1: u8,
    pub k2_w3: u8,
    pub k2_w2: u8,
    pub off_w1_trellis: u32,
    pub off_w3_trellis: u32,
    pub off_w2_trellis: u32,
    pub off_w1_suh: u32,
    pub off_w1_svh: u32,
    pub off_w3_suh: u32,
    pub off_w3_svh: u32,
    pub off_w2_suh: u32,
    pub off_w2_svh: u32,
    pub raw_bytes: u32,
    pub blob_bytes: u32,
}

#[inline]
pub const fn trellis_bytes_for_k2(k2: u8, hidden_size: u32, inter_size: u32) -> u32 {
    (hidden_size / 16) * (inter_size / 16) * ((k2 as u32) * 8) * 2
}

/// Exact replica of `pack_dsv41.py:compute_expert_blob_layout`.
pub const fn compute_expert_blob_layout(
    k2_w1: u8,
    k2_w3: u8,
    k2_w2: u8,
    hidden_size: u32,
    inter_size: u32,
    sub_align: u32,
    page_size: u32,
) -> ExpertBlobLayout {
    let w1_tb = trellis_bytes_for_k2(k2_w1, hidden_size, inter_size);
    let w3_tb = trellis_bytes_for_k2(k2_w3, hidden_size, inter_size);
    let w2_tb = trellis_bytes_for_k2(k2_w2, hidden_size, inter_size);
    let h_bytes = hidden_size * 2;
    let i_bytes = inter_size * 2;

    let mut cur = 0u32;
    let off_w1_trellis = cur;
    cur = align_up_u32(cur + w1_tb, sub_align);
    let off_w3_trellis = cur;
    cur = align_up_u32(cur + w3_tb, sub_align);
    let off_w2_trellis = cur;
    cur = align_up_u32(cur + w2_tb, sub_align);

    let off_w1_suh = cur;
    cur = align_up_u32(cur + h_bytes, sub_align);
    let off_w1_svh = cur;
    cur = align_up_u32(cur + i_bytes, sub_align);

    let off_w3_suh = cur;
    cur = align_up_u32(cur + h_bytes, sub_align);
    let off_w3_svh = cur;
    cur = align_up_u32(cur + i_bytes, sub_align);

    let off_w2_suh = cur;
    cur = align_up_u32(cur + i_bytes, sub_align);
    let off_w2_svh = cur;
    let raw_bytes = cur + h_bytes;
    let blob_bytes = align_up_u32(raw_bytes, page_size);

    ExpertBlobLayout {
        k2_w1,
        k2_w3,
        k2_w2,
        off_w1_trellis,
        off_w3_trellis,
        off_w2_trellis,
        off_w1_suh,
        off_w1_svh,
        off_w3_suh,
        off_w3_svh,
        off_w2_suh,
        off_w2_svh,
        raw_bytes,
        blob_bytes,
    }
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

impl ExpertIndexHeader {
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < IDX_HEADER_BYTES {
            return Err(format!(
                "truncated experts.idx header: {} < {} bytes",
                buf.len(),
                IDX_HEADER_BYTES
            ));
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        if &magic != IDX_MAGIC {
            return Err(format!("bad experts.idx magic: {:?}", &magic));
        }
        let hdr = Self {
            magic,
            version: rd_u32(buf, 8),
            flags: rd_u32(buf, 12),
            num_layers: rd_u32(buf, 16),
            experts_per_layer: rd_u32(buf, 20),
            hidden_size: rd_u32(buf, 24),
            inter_size: rd_u32(buf, 28),
            page_size: rd_u32(buf, 32),
            sub_align: rd_u32(buf, 36),
            entry_bytes: rd_u32(buf, 40),
            mul1: rd_u32(buf, 44),
            max_blob_bytes: rd_u32(buf, 48),
            reserved: rd_u32(buf, 52),
            total_bin_bytes: rd_u64(buf, 56),
        };
        if hdr.version != IDX_VERSION {
            return Err(format!("unsupported experts.idx version: {}", hdr.version));
        }
        if hdr.flags != FLAG_ROUTED && hdr.flags != FLAG_MTP {
            return Err(format!("invalid experts.idx flags: {}", hdr.flags));
        }
        if hdr.entry_bytes as usize != IDX_ENTRY_BYTES {
            return Err(format!(
                "unexpected entry_bytes: {} != {}",
                hdr.entry_bytes, IDX_ENTRY_BYTES
            ));
        }
        if hdr.page_size == 0 || (hdr.page_size & (hdr.page_size - 1)) != 0 {
            return Err(format!("invalid page_size: {}", hdr.page_size));
        }
        if hdr.sub_align == 0 || (hdr.sub_align & (hdr.sub_align - 1)) != 0 {
            return Err(format!("invalid sub_align: {}", hdr.sub_align));
        }
        if hdr.num_layers == 0 || hdr.experts_per_layer == 0 {
            return Err(format!(
                "empty index: num_layers={} experts_per_layer={}",
                hdr.num_layers, hdr.experts_per_layer
            ));
        }
        if hdr.hidden_size == 0
            || hdr.inter_size == 0
            || hdr.hidden_size % 16 != 0
            || hdr.inter_size % 16 != 0
        {
            return Err(format!(
                "invalid dims: hidden_size={} inter_size={}",
                hdr.hidden_size, hdr.inter_size
            ));
        }
        if hdr.max_blob_bytes == 0 || hdr.max_blob_bytes % hdr.page_size != 0 {
            return Err(format!(
                "invalid max_blob_bytes {} (page_size={})",
                hdr.max_blob_bytes, hdr.page_size
            ));
        }
        if hdr.total_bin_bytes % (hdr.page_size as u64) != 0 {
            return Err(format!(
                "total_bin_bytes {} not page-aligned ({})",
                hdr.total_bin_bytes, hdr.page_size
            ));
        }
        Ok(hdr)
    }

    pub fn to_bytes(&self) -> [u8; IDX_HEADER_BYTES] {
        let mut out = [0u8; IDX_HEADER_BYTES];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..20].copy_from_slice(&self.num_layers.to_le_bytes());
        out[20..24].copy_from_slice(&self.experts_per_layer.to_le_bytes());
        out[24..28].copy_from_slice(&self.hidden_size.to_le_bytes());
        out[28..32].copy_from_slice(&self.inter_size.to_le_bytes());
        out[32..36].copy_from_slice(&self.page_size.to_le_bytes());
        out[36..40].copy_from_slice(&self.sub_align.to_le_bytes());
        out[40..44].copy_from_slice(&self.entry_bytes.to_le_bytes());
        out[44..48].copy_from_slice(&self.mul1.to_le_bytes());
        out[48..52].copy_from_slice(&self.max_blob_bytes.to_le_bytes());
        out[52..56].copy_from_slice(&self.reserved.to_le_bytes());
        out[56..64].copy_from_slice(&self.total_bin_bytes.to_le_bytes());
        out
    }

    #[inline]
    pub fn total_experts(&self) -> usize {
        (self.num_layers as usize) * (self.experts_per_layer as usize)
    }

    #[inline]
    pub fn is_mtp(&self) -> bool {
        self.flags == FLAG_MTP
    }
}

impl ExpertIndexEntry {
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < IDX_ENTRY_BYTES {
            return Err(format!(
                "truncated experts.idx entry: {} < {} bytes",
                buf.len(),
                IDX_ENTRY_BYTES
            ));
        }
        Ok(Self {
            file_offset: rd_u64(buf, 0),
            blob_bytes: rd_u32(buf, 8),
            raw_bytes: rd_u32(buf, 12),
            off_w1_trellis: rd_u32(buf, 16),
            off_w3_trellis: rd_u32(buf, 20),
            off_w2_trellis: rd_u32(buf, 24),
            off_w1_suh: rd_u32(buf, 28),
            off_w1_svh: rd_u32(buf, 32),
            off_w3_suh: rd_u32(buf, 36),
            off_w3_svh: rd_u32(buf, 40),
            off_w2_suh: rd_u32(buf, 44),
            off_w2_svh: rd_u32(buf, 48),
            k2_w1: buf[52],
            k2_w3: buf[53],
            k2_w2: buf[54],
            reserved_u8: buf[55],
            layer_id: rd_u32(buf, 56),
            exp_id: rd_u32(buf, 60),
        })
    }

    pub fn to_bytes(&self) -> [u8; IDX_ENTRY_BYTES] {
        let mut out = [0u8; IDX_ENTRY_BYTES];
        out[0..8].copy_from_slice(&self.file_offset.to_le_bytes());
        out[8..12].copy_from_slice(&self.blob_bytes.to_le_bytes());
        out[12..16].copy_from_slice(&self.raw_bytes.to_le_bytes());
        out[16..20].copy_from_slice(&self.off_w1_trellis.to_le_bytes());
        out[20..24].copy_from_slice(&self.off_w3_trellis.to_le_bytes());
        out[24..28].copy_from_slice(&self.off_w2_trellis.to_le_bytes());
        out[28..32].copy_from_slice(&self.off_w1_suh.to_le_bytes());
        out[32..36].copy_from_slice(&self.off_w1_svh.to_le_bytes());
        out[36..40].copy_from_slice(&self.off_w3_suh.to_le_bytes());
        out[40..44].copy_from_slice(&self.off_w3_svh.to_le_bytes());
        out[44..48].copy_from_slice(&self.off_w2_suh.to_le_bytes());
        out[48..52].copy_from_slice(&self.off_w2_svh.to_le_bytes());
        out[52] = self.k2_w1;
        out[53] = self.k2_w3;
        out[54] = self.k2_w2;
        out[55] = self.reserved_u8;
        out[56..60].copy_from_slice(&self.layer_id.to_le_bytes());
        out[60..64].copy_from_slice(&self.exp_id.to_le_bytes());
        out
    }

    /// All 9 sub-tensor byte offsets in packed order (`w1/w3/w2` trellis, then `suh/svh`).
    #[inline]
    pub const fn all_sub_offsets(&self) -> [u32; 9] {
        [
            self.off_w1_trellis,
            self.off_w3_trellis,
            self.off_w2_trellis,
            self.off_w1_suh,
            self.off_w1_svh,
            self.off_w3_suh,
            self.off_w3_svh,
            self.off_w2_suh,
            self.off_w2_svh,
        ]
    }
}

/// Validated in-memory representation of `experts.idx` or `mtp_experts.idx`.
#[derive(Debug, Clone)]
pub struct ExpertIndex {
    pub header: ExpertIndexHeader,
    pub entries: Vec<ExpertIndexEntry>,
    pub layer_ids: Vec<u32>,
}

impl ExpertIndex {
    /// Load and rigorously validate `experts.idx` / `mtp_experts.idx`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path)
            .map_err(|e| format!("failed to read '{}': {}", path.display(), e))?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        let header = ExpertIndexHeader::from_bytes(raw)?;
        let total = header.total_experts();
        let expected_bytes = IDX_HEADER_BYTES
            .checked_add(total.checked_mul(IDX_ENTRY_BYTES).ok_or("entry count overflow")?)
            .ok_or("index size overflow")?;
        if raw.len() != expected_bytes {
            return Err(format!(
                "experts.idx size mismatch: got {} bytes, expected {} ({} experts)",
                raw.len(),
                expected_bytes,
                total
            ));
        }

        let mut entries = Vec::with_capacity(total);
        let mut layer_ids = Vec::with_capacity(header.num_layers as usize);
        let epl = header.experts_per_layer as usize;
        let page = header.page_size;
        let sub = header.sub_align;
        let mut observed_max_blob = 0u32;

        for idx in 0..total {
            let off = IDX_HEADER_BYTES + idx * IDX_ENTRY_BYTES;
            let ent = ExpertIndexEntry::from_bytes(&raw[off..off + IDX_ENTRY_BYTES])?;
            let l_idx = idx / epl;
            let eid = (idx % epl) as u32;

            if ent.exp_id != eid {
                return Err(format!(
                    "entry {} (layer_idx={}) exp_id mismatch: got {}, expected {}",
                    idx, l_idx, ent.exp_id, eid
                ));
            }
            if eid == 0 {
                layer_ids.push(ent.layer_id);
            } else if ent.layer_id != layer_ids[l_idx] {
                return Err(format!(
                    "entry {} inconsistent layer_id {} != {}",
                    idx, ent.layer_id, layer_ids[l_idx]
                ));
            }

            // Validate k2 in {2, 3, 4, 5}
            for (name, k2) in [("w1", ent.k2_w1), ("w3", ent.k2_w3), ("w2", ent.k2_w2)] {
                if k2 < MIN_K2 || k2 > MAX_K2 {
                    return Err(format!(
                        "entry {} (L{} E{}) invalid k2_{}={} (expected {}..={})",
                        idx, ent.layer_id, ent.exp_id, name, k2, MIN_K2, MAX_K2
                    ));
                }
            }

            if ent.file_offset % (page as u64) != 0 {
                return Err(format!(
                    "entry {} file_offset {} not aligned to {}",
                    idx, ent.file_offset, page
                ));
            }
            if ent.blob_bytes == 0
                || ent.blob_bytes % page != 0
                || ent.blob_bytes > header.max_blob_bytes
            {
                return Err(format!(
                    "entry {} invalid blob_bytes {} (max={}, page={})",
                    idx, ent.blob_bytes, header.max_blob_bytes, page
                ));
            }
            if ent.raw_bytes > ent.blob_bytes {
                return Err(format!(
                    "entry {} raw_bytes {} > blob_bytes {}",
                    idx, ent.raw_bytes, ent.blob_bytes
                ));
            }
            let end_off = ent
                .file_offset
                .checked_add(ent.blob_bytes as u64)
                .ok_or("entry file_offset overflow")?;
            if end_off > header.total_bin_bytes {
                return Err(format!(
                    "entry {} range {}..{} exceeds total_bin_bytes {}",
                    idx, ent.file_offset, end_off, header.total_bin_bytes
                ));
            }

            // Validate all 9 sub-tensor offsets match exact 64B-aligned layout
            for &so in &ent.all_sub_offsets() {
                if so % sub != 0 {
                    return Err(format!(
                        "entry {} sub-tensor offset {} not {}-byte aligned",
                        idx, so, sub
                    ));
                }
            }
            let expected_lay = compute_expert_blob_layout(
                ent.k2_w1,
                ent.k2_w3,
                ent.k2_w2,
                header.hidden_size,
                header.inter_size,
                sub,
                page,
            );
            if ent.off_w1_trellis != expected_lay.off_w1_trellis
                || ent.off_w3_trellis != expected_lay.off_w3_trellis
                || ent.off_w2_trellis != expected_lay.off_w2_trellis
                || ent.off_w1_suh != expected_lay.off_w1_suh
                || ent.off_w1_svh != expected_lay.off_w1_svh
                || ent.off_w3_suh != expected_lay.off_w3_suh
                || ent.off_w3_svh != expected_lay.off_w3_svh
                || ent.off_w2_suh != expected_lay.off_w2_suh
                || ent.off_w2_svh != expected_lay.off_w2_svh
                || ent.raw_bytes != expected_lay.raw_bytes
                || ent.blob_bytes != expected_lay.blob_bytes
            {
                return Err(format!(
                    "entry {} (L{} E{}) sub-tensor layout mismatch for k2=({},{},{})",
                    idx, ent.layer_id, ent.exp_id, ent.k2_w1, ent.k2_w3, ent.k2_w2
                ));
            }

            if ent.blob_bytes > observed_max_blob {
                observed_max_blob = ent.blob_bytes;
            }
            entries.push(ent);
        }

        if observed_max_blob > header.max_blob_bytes {
            return Err(format!(
                "observed max_blob_bytes {} > header.max_blob_bytes {}",
                observed_max_blob, header.max_blob_bytes
            ));
        }

        Ok(Self {
            header,
            entries,
            layer_ids,
        })
    }

    /// Construct directly in memory (useful for tests or synthetic packers).
    pub fn from_parts(header: ExpertIndexHeader, entries: Vec<ExpertIndexEntry>) -> Result<Self, String> {
        let mut raw = Vec::with_capacity(IDX_HEADER_BYTES + entries.len() * IDX_ENTRY_BYTES);
        raw.extend_from_slice(&header.to_bytes());
        for ent in &entries {
            raw.extend_from_slice(&ent.to_bytes());
        }
        Self::from_bytes(&raw)
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.header.num_layers as usize
    }

    #[inline]
    pub fn experts_per_layer(&self) -> usize {
        self.header.experts_per_layer as usize
    }

    #[inline]
    pub fn total_experts(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn flat_key(&self, layer_idx: usize, exp_id: usize) -> usize {
        layer_idx * self.experts_per_layer() + exp_id
    }

    #[inline]
    pub fn entry(&self, layer_idx: usize, exp_id: usize) -> &ExpertIndexEntry {
        &self.entries[self.flat_key(layer_idx, exp_id)]
    }

    #[inline]
    pub fn entry_flat(&self, flat_key: usize) -> &ExpertIndexEntry {
        &self.entries[flat_key]
    }

    pub fn avg_blob_bytes(&self) -> f64 {
        if self.entries.is_empty() {
            return 0.0;
        }
        let sum: u64 = self.entries.iter().map(|e| e.blob_bytes as u64).sum();
        (sum as f64) / (self.entries.len() as f64)
    }
}

// ---------------------------------------------------------------------------
// Data-Driven Optimal Size-Class Partitioner (Small / Medium / Large)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SizeClassSpec {
    pub class_id: usize,
    pub slot_bytes: usize,
    pub expert_count: usize,
    pub total_actual_bytes: u64,
    pub total_slot_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct SizeClassPlan {
    pub classes: Vec<SizeClassSpec>,
    /// Direct-indexed `flat_key -> class_id` (`0..classes.len()`).
    pub expert_class: Vec<u8>,
}

impl SizeClassPlan {
    /// Partition experts into `1..=max_classes` 4096B-aligned size classes minimizing total
    /// internal fragmentation (`sum_e (slot_bytes(class(e)) - blob_bytes(e))`).
    pub fn from_index(idx: &ExpertIndex, max_classes: usize) -> Self {
        let k_max = max_classes.clamp(1, MAX_SIZE_CLASSES);
        let mut hist: BTreeMap<usize, usize> = BTreeMap::new();
        for ent in &idx.entries {
            *hist.entry(ent.blob_bytes as usize).or_insert(0) += 1;
        }
        let sizes: Vec<usize> = hist.keys().copied().collect();
        let counts: Vec<usize> = hist.values().copied().collect();
        let d = sizes.len();
        let k = k_max.min(d);

        // Exact DP: dp[c][i] = min wasted bytes partitioning sizes[0..i] into c classes (1<=c<=k)
        let mut pref_cnt = vec![0u64; d + 1];
        let mut pref_bytes = vec![0u64; d + 1];
        for i in 0..d {
            pref_cnt[i + 1] = pref_cnt[i] + counts[i] as u64;
            pref_bytes[i + 1] = pref_bytes[i] + (counts[i] as u64) * (sizes[i] as u64);
        }
        let range_waste = |l: usize, r: usize| -> u64 {
            // Putting sizes[l..r] into a slot of size sizes[r - 1]
            let cnt = pref_cnt[r] - pref_cnt[l];
            let actual = pref_bytes[r] - pref_bytes[l];
            cnt * (sizes[r - 1] as u64) - actual
        };

        let mut dp = vec![vec![u64::MAX / 4; d + 1]; k + 1];
        let mut split = vec![vec![0usize; d + 1]; k + 1];
        dp[0][0] = 0;
        for c in 1..=k {
            for r in c..=d {
                let mut best = u64::MAX / 4;
                let mut best_l = c - 1;
                for l in (c - 1)..r {
                    let cand = dp[c - 1][l].saturating_add(range_waste(l, r));
                    if cand < best {
                        best = cand;
                        best_l = l;
                    }
                }
                dp[c][r] = best;
                split[c][r] = best_l;
            }
        }

        // Reconstruct sorted class slot sizes
        let mut class_slot_sizes = vec![0usize; k];
        let mut r = d;
        for c in (1..=k).rev() {
            class_slot_sizes[c - 1] = sizes[r - 1];
            r = split[c][r];
        }

        let mut classes: Vec<SizeClassSpec> = class_slot_sizes
            .iter()
            .enumerate()
            .map(|(cid, &sb)| SizeClassSpec {
                class_id: cid,
                slot_bytes: sb,
                expert_count: 0,
                total_actual_bytes: 0,
                total_slot_bytes: 0,
            })
            .collect();

        let mut expert_class = Vec::with_capacity(idx.entries.len());
        for ent in &idx.entries {
            let b = ent.blob_bytes as usize;
            let cid = class_slot_sizes
                .iter()
                .position(|&sb| b <= sb)
                .expect("largest size class must fit max_blob_bytes");
            expert_class.push(cid as u8);
            classes[cid].expert_count += 1;
            classes[cid].total_actual_bytes += b as u64;
            classes[cid].total_slot_bytes += classes[cid].slot_bytes as u64;
        }

        Self {
            classes,
            expert_class,
        }
    }

    #[inline]
    pub fn num_classes(&self) -> usize {
        self.classes.len()
    }

    #[inline]
    pub fn class_of(&self, flat_key: usize) -> usize {
        self.expert_class[flat_key] as usize
    }

    #[inline]
    pub fn slot_bytes(&self, class_id: usize) -> usize {
        self.classes[class_id].slot_bytes
    }

    /// Average slot size across all experts in the index (lower = tighter packing).
    pub fn avg_slot_bytes(&self) -> f64 {
        let total_e: usize = self.classes.iter().map(|c| c.expert_count).sum();
        if total_e == 0 {
            return 0.0;
        }
        let total_sb: u64 = self.classes.iter().map(|c| c.total_slot_bytes).sum();
        (total_sb as f64) / (total_e as f64)
    }

    /// Fraction of slot bytes wasted by internal padding (`0.0` = zero waste).
    pub fn waste_fraction(&self) -> f64 {
        let actual: u64 = self.classes.iter().map(|c| c.total_actual_bytes).sum();
        let slotted: u64 = self.classes.iter().map(|c| c.total_slot_bytes).sum();
        if slotted == 0 {
            return 0.0;
        }
        ((slotted - actual) as f64) / (slotted as f64)
    }

    /// Partition `total_bytes` into per-class slot counts proportional to each class's byte share
    /// in `experts.idx`, respecting `sum(counts[c] * slot_bytes[c]) <= total_bytes`.
    pub fn partition_byte_budget(&self, total_bytes: usize, min_slots_per_class: usize) -> Vec<usize> {
        self.partition_byte_budget_weighted(total_bytes, min_slots_per_class, 1.0)
    }

    /// Partition `total_bytes` into per-class slot counts weighted by `expert_count * (slot_bytes ^ size_power)`.
    /// On dynamic-bpw checkpoints like One-DGX-Spark, hot experts receive higher bits (`7..10.6 MiB`)
    /// while cold experts receive fewer (`4.26..4.96 MiB`), so `size_power = 3.0` matches true hot demand
    /// AND GreedyDual-Size miss cost without any trace peeking!
    pub fn partition_byte_budget_weighted(
        &self,
        total_bytes: usize,
        min_slots_per_class: usize,
        size_power: f64,
    ) -> Vec<usize> {
        let nc = self.classes.len();
        let mut counts = vec![0usize; nc];
        if total_bytes == 0 || nc == 0 {
            return counts;
        }

        let mut used = 0usize;
        // Reserve minimum slots per class if budget allows
        if min_slots_per_class > 0 {
            for c in 0..nc {
                let need = min_slots_per_class * self.classes[c].slot_bytes;
                if used + need <= total_bytes {
                    counts[c] = min_slots_per_class;
                    used += need;
                }
            }
        }

        let rem = total_bytes - used;
        let p = if size_power.is_finite() && size_power > 0.0 {
            size_power
        } else {
            1.0
        };
        let weights: Vec<f64> = self
            .classes
            .iter()
            .map(|c| {
                if c.expert_count == 0 {
                    0.0
                } else {
                    (c.expert_count as f64) * ((c.slot_bytes as f64 / 1_048_576.0).powf(p))
                }
            })
            .collect();
        let total_weight: f64 = weights.iter().sum();

        if total_weight > 0.0 && rem > 0 {
            for c in 0..nc {
                let share = (rem as f64) * (weights[c] / total_weight);
                let add = (share / (self.classes[c].slot_bytes as f64)).floor() as usize;
                counts[c] += add;
                used += add * self.classes[c].slot_bytes;
            }
        }

        // Greedily pack any residual bytes into the class furthest below its target weighted share
        loop {
            let left = total_bytes - used;
            let mut best_c: Option<usize> = None;
            let mut best_ratio = f64::INFINITY;
            for c in 0..nc {
                if self.classes[c].slot_bytes <= left && weights[c] > 0.0 {
                    let ratio = ((counts[c] as f64) * (self.classes[c].slot_bytes as f64)) / weights[c];
                    if ratio < best_ratio {
                        best_ratio = ratio;
                        best_c = Some(c);
                    }
                }
            }
            match best_c {
                Some(c) => {
                    counts[c] += 1;
                    used += self.classes[c].slot_bytes;
                }
                None => break,
            }
        }

        counts
    }
}

// ---------------------------------------------------------------------------
// Intrusive O(1) Step-Granular Per-Class LRU List
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct LruNode {
    prev: u32,
    next: u32,
    last_used_step: u32,
    in_list: bool,
}

impl Default for LruNode {
    fn default() -> Self {
        Self {
            prev: NONE_NODE,
            next: NONE_NODE,
            last_used_step: 0,
            in_list: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ClassLruList {
    head: u32, // MRU
    tail: u32, // LRU
    len: usize,
}

impl Default for ClassLruList {
    fn default() -> Self {
        Self {
            head: NONE_NODE,
            tail: NONE_NODE,
            len: 0,
        }
    }
}

impl ClassLruList {
    #[inline]
    fn unlink(&mut self, nodes: &mut [LruNode], key: usize) {
        let n = nodes[key];
        if !n.in_list {
            return;
        }
        if n.prev != NONE_NODE {
            nodes[n.prev as usize].next = n.next;
        } else {
            self.head = n.next;
        }
        if n.next != NONE_NODE {
            nodes[n.next as usize].prev = n.prev;
        } else {
            self.tail = n.prev;
        }
        nodes[key].prev = NONE_NODE;
        nodes[key].next = NONE_NODE;
        nodes[key].in_list = false;
        self.len -= 1;
    }

    #[inline]
    fn push_front(&mut self, nodes: &mut [LruNode], key: usize, step: u32) {
        if nodes[key].in_list {
            self.unlink(nodes, key);
        }
        let k = key as u32;
        let old_head = self.head;
        nodes[key].prev = NONE_NODE;
        nodes[key].next = old_head;
        nodes[key].last_used_step = step;
        nodes[key].in_list = true;
        if old_head != NONE_NODE {
            nodes[old_head as usize].prev = k;
        } else {
            self.tail = k;
        }
        self.head = k;
        self.len += 1;
    }

    /// Token-step-granular touch: if already touched during `cur_step`, treat as same recency!
    #[inline]
    fn touch_step(&mut self, nodes: &mut [LruNode], key: usize, cur_step: u32) {
        if !nodes[key].in_list {
            return;
        }
        if nodes[key].last_used_step == cur_step {
            return;
        }
        self.push_front(nodes, key, cur_step);
    }

    /// Find LRU victim (from `tail` -> `head`) skipping any currently pinned keys.
    #[inline]
    fn find_lru_unpinned(&self, nodes: &[LruNode], pins: &[u16]) -> Option<usize> {
        let mut cur = self.tail;
        while cur != NONE_NODE {
            let idx = cur as usize;
            if pins[idx] == 0 {
                return Some(idx);
            }
            cur = nodes[idx].prev;
        }
        None
    }

    /// Cyclic-layer-aware LRU victim selection: scans up to 16 oldest unpinned entries from `tail`
    /// and avoids evicting experts belonging to upcoming layers `(cur_layer + 1 ..= cur_layer + protect_dist)`
    /// that are about to execute milliseconds later in the same decode step!
    #[inline]
    fn find_lru_unpinned_cyclic(
        &self,
        nodes: &[LruNode],
        pins: &[u16],
        cur_layer: usize,
        num_layers: usize,
        epl: usize,
        protect_dist: usize,
    ) -> Option<usize> {
        if num_layers <= 1 || protect_dist == 0 || epl == 0 {
            return self.find_lru_unpinned(nodes, pins);
        }
        let mut fallback: Option<usize> = None;
        let mut cur = self.tail;
        let mut scanned = 0usize;
        while cur != NONE_NODE && scanned < 16 {
            let idx = cur as usize;
            if pins[idx] == 0 {
                if fallback.is_none() {
                    fallback = Some(idx);
                }
                let kl = idx / epl;
                let mut dist = (kl + num_layers - (cur_layer % num_layers)) % num_layers;
                if dist == 0 {
                    dist = num_layers;
                }
                if dist > protect_dist {
                    return Some(idx);
                }
                scanned += 1;
            }
            cur = nodes[idx].prev;
        }
        fallback
    }
}

// ---------------------------------------------------------------------------
// 3-Tier Variable-Size MoE Cache (`Dsv41MoECache`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotLoc {
    pub class_id: u8,
    pub local_slot: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidentTier {
    Tier0Vram,
    Tier1Ram,
    Tier2Bounce,
}

/// Resolved placement for one requested expert in a planned layer.
#[derive(Debug, Clone, Copy)]
pub struct PlannedExpert {
    pub exp_id: usize,
    pub flat_key: usize,
    pub tier: ResidentTier,
    pub slot: SlotLoc,
    /// 4096B-aligned byte offset from `tier0_base_ptr` (for `Tier0Vram`) or `host_base_ptr` (for `Tier1Ram` / `Tier2Bounce`).
    pub byte_offset: usize,
    pub entry: ExpertIndexEntry,
}

#[derive(Debug)]
pub struct Dsv41LayerPlan {
    pub layer_idx: usize,
    /// One entry per requested expert in the input slice order.
    pub resolved: Vec<PlannedExpert>,
    pub n_t0_hits: usize,
    pub n_t1_hits: usize,
    pub n_t15_hits: usize,
    pub n_t2_misses: usize,
    /// Number of unique misses belonging to token 0 (`hi_ring` priority wave).
    pub n_t0_misses: usize,
    pub batch_id_t0: Option<u64>,
    pub waited_t0: bool,
    pub batch_id_pf: Option<u64>,
    pub waited_pf: bool,
    pub batch_id: Option<u64>,
    pub waited: bool,
    pub finished: bool,
    pinned_t0: Vec<usize>,
    pinned_t1: Vec<usize>,
    /// Unique Tier-1.5 CPU-RAM hits copied into host bounce slots `(flat_key, host_slot)`.
    t15_slots: Vec<(usize, SlotLoc)>,
    /// Unique misses `(flat_key, bounce_slot)`.
    misses: Vec<(usize, SlotLoc)>,
    /// Unmatched prefetched bounce slots to recycle after `batch_id_pf` completes (zero Tier-1 pollution!).
    pf_unused_slots: Vec<SlotLoc>,
    /// True once `admit_t2_to_tier15` has already copied non-promoting misses into Tier-1.5 during GPU overlap.
    t15_admitted: bool,
}

impl Dsv41LayerPlan {
    /// Unique in-flight Tier-2 bounce misses `(flat_key, bounce_slot)` owned by this plan.
    /// Passed to Wave B's `plan_layer_with_inflight` so `A ∩ B` experts reuse Wave A's bounce
    /// slot with ZERO duplicate NVMe reads and ZERO double-free!
    #[inline]
    pub fn misses_slice(&self) -> &[(usize, SlotLoc)] {
        &self.misses
    }
}

#[derive(Debug, Clone)]
pub struct Dsv41CacheConfig {
    /// Total Tier-0 VRAM byte budget (0 disables Tier-0).
    pub tier0_bytes: usize,
    /// Total Tier-1 KFD-mapped DDR5 RAM byte budget.
    pub tier1_bytes: usize,
    /// Total Tier-1.5 plain CPU-RAM victim/admission cache byte budget (0 disables Tier-1.5; bypasses KFD/TTM limit!).
    pub tier15_bytes: usize,
    /// Dedicated bounce slots per size class (unified with Tier-1 for zero-copy promotion).
    pub bounce_slots_per_class: usize,
    /// Number of optimal size classes (`1..=8`, default `3`).
    pub max_size_classes: usize,
    /// Minimum cumulative accesses before promoting a Tier-2 miss into Tier-1 (`1` = immediate step-LRU).
    pub promote_min_hits: u32,
    pub auto_promote_tier1: bool,
    /// Size-class budget exponent (`1.0` = uniform byte share, `3.0` = demand/cost-weighted for dynamic-bpw models).
    pub size_weight_power: f64,
    /// Frequency-guard step age threshold (`0` = pure step-LRU eviction; `8` = refuse evicting hotter victim younger than 8 steps).
    pub evict_guard_age: u32,
    /// Fast-decaying EWMA half-life in decode steps (`0.0` = legacy LRU; `4.0` = optimal short-horizon burst tracking).
    pub ewma_half_life: f32,
    /// EWMA admission hysteresis ratio (`1.0` = evict iff `cand_ewma >= victim_ewma`; `1.05` = require 5% hotter).
    pub ewma_admit_ratio: f32,
}

impl Default for Dsv41CacheConfig {
    fn default() -> Self {
        Self {
            tier0_bytes: 2_300 * 1024 * 1024,          // ~2.3 GiB VRAM
            tier1_bytes: 10 * 1024 * 1024 * 1024,      // 10 GiB DDR5 RAM
            tier15_bytes: 0,                           // opt-in Tier-1.5 CPU-RAM cache
            bounce_slots_per_class: 16,
            max_size_classes: 3,
            promote_min_hits: 1,
            auto_promote_tier1: true,
            size_weight_power: 1.0,
            evict_guard_age: 0,
            ewma_half_life: 0.0,
            ewma_admit_ratio: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Dsv41CacheStats {
    pub tier0_hits: u64,
    pub tier1_hits: u64,
    pub tier15_hits: u64,
    pub tier2_misses: u64,
    pub tier0_evictions: u64,
    pub tier1_evictions: u64,
    pub tier15_evictions: u64,
    pub tier15_insertions: u64,
    pub tier1_promotions: u64,
    pub bounce_overflows: u64,
    pub nvme_bytes_read: u64,
    pub nvme_bytes_demand: u64,
    pub nvme_bytes_prefetch: u64,
    pub prefetch_submitted: u64,
    pub prefetch_adopted: u64,
    pub prefetch_wasted: u64,
    pub prefetch_wasted_bytes: u64,
    /// Decode layer-event histogram of unique demand NVMe misses: `[0, 1, 2, 3..4, 5+]`.
    pub layer_miss_hist: [u64; 5],
    /// Cumulative decode unique misses / NVMe bytes / unique requests per physical layer (`0..40`).
    pub per_layer_misses: [u64; 40],
    pub per_layer_nvme_bytes: [u64; 40],
    pub per_layer_unique_reqs: [u64; 40],
}

impl Default for Dsv41CacheStats {
    fn default() -> Self {
        Self {
            tier0_hits: 0,
            tier1_hits: 0,
            tier15_hits: 0,
            tier2_misses: 0,
            tier0_evictions: 0,
            tier1_evictions: 0,
            tier15_evictions: 0,
            tier15_insertions: 0,
            tier1_promotions: 0,
            bounce_overflows: 0,
            nvme_bytes_read: 0,
            nvme_bytes_demand: 0,
            nvme_bytes_prefetch: 0,
            prefetch_submitted: 0,
            prefetch_adopted: 0,
            prefetch_wasted: 0,
            prefetch_wasted_bytes: 0,
            layer_miss_hist: [0; 5],
            per_layer_misses: [0; 40],
            per_layer_nvme_bytes: [0; 40],
            per_layer_unique_reqs: [0; 40],
        }
    }
}

struct HostClassPool {
    slot_bytes: usize,
    base_byte_offset: usize,
    tier1_cap: usize,
    total_slots: usize, // tier1_cap + bounce_cap
    tier1_count: usize,
    free_slots: Vec<u32>,
    lru: ClassLruList,
}

struct Tier0ClassPool {
    slot_bytes: usize,
    base_byte_offset: usize,
    cap: usize,
    count: usize,
    free_slots: Vec<u32>,
    lru: ClassLruList,
}

/// Active low-priority asynchronous prefetch batch (`lo_ring`) for an upcoming layer (`L+1`).
struct PendingPrefetch {
    layer_idx: usize,
    batch_id: u64,
    entries: Vec<(usize, SlotLoc)>,
}

/// Variable-size, size-classed 3-tier MoE expert cache (Tier-0 VRAM / Tier-1 RAM / Tier-2 NVMe).
pub struct Dsv41MoECache {
    pub cfg: Dsv41CacheConfig,
    pub index: ExpertIndex,
    pub size_plan: SizeClassPlan,
    pub streamer: NvmeExpertStreamer,

    tier0_base_ptr: *mut u8,
    tier0_total_bytes: usize,
    _owned_tier0_buf: Option<AlignedBuffer>,

    host_base_ptr: *mut u8,
    host_total_bytes: usize,
    _owned_host_buf: Option<AlignedBuffer>,

    // Optional Tier-1.5 plain CPU-RAM victim/admission cache (zero KFD/TTM usage!)
    tier15_base_ptr: *mut u8,
    tier15_total_bytes: usize,
    _owned_tier15_buf: Option<AlignedBuffer>,

    tier0_pools: Vec<Tier0ClassPool>,
    host_pools: Vec<HostClassPool>,
    tier15_pools: Vec<Tier0ClassPool>,

    // Direct-indexed flat tables (`key = layer_idx * experts_per_layer + exp_id`)
    tier0_loc: Vec<Option<SlotLoc>>,
    tier1_loc: Vec<Option<SlotLoc>>,
    tier15_loc: Vec<Option<SlotLoc>>,
    tier0_pins: Vec<u16>,
    tier1_pins: Vec<u16>,
    tier0_nodes: Vec<LruNode>,
    tier1_nodes: Vec<LruNode>,
    tier15_nodes: Vec<LruNode>,
    access_hits: Vec<u32>,
    ewma_score: Vec<f32>,
    ewma_step: Vec<u32>,
    ewma_pow: [f32; 64],

    // Reused per-layer scratch buffers (zero steady-state heap allocs!)
    seen_gen: Vec<u32>,
    cur_gen: u32,
    scratch_loc: Vec<(ResidentTier, bool, SlotLoc, usize)>,
    scratch_offs: Vec<u64>,
    scratch_lens: Vec<usize>,
    scratch_dsts: Vec<*mut u8>,
    scratch_t15_copies: Vec<(*const u8, *mut u8, usize, SlotLoc)>,

    step_id: u32,
    pending_prefetch: Option<PendingPrefetch>,
    pub stats: Dsv41CacheStats,
}

impl Drop for Dsv41MoECache {
    fn drop(&mut self) {
        let _ = self.reap_prefetch(None, true);
    }
}

unsafe impl Send for Dsv41MoECache {}

impl Dsv41MoECache {
    /// Create a size-classed 3-tier MoE cache over `index` + `streamer`.
    /// If `tier0_base_ptr` is null and `cfg.tier0_bytes > 0`, allocates an owned 4K-aligned buffer.
    /// If `host_base_ptr` is null, allocates an owned 4K-aligned `AlignedBuffer` for Tier-1 + Bounce.
    pub fn new(
        cfg: Dsv41CacheConfig,
        index: ExpertIndex,
        streamer: NvmeExpertStreamer,
        tier0_base_ptr: *mut u8,
        host_base_ptr: *mut u8,
    ) -> Result<Self, String> {
        if cfg.bounce_slots_per_class == 0 {
            return Err("bounce_slots_per_class must be > 0".to_string());
        }
        let size_plan = SizeClassPlan::from_index(&index, cfg.max_size_classes);
        let nc = size_plan.num_classes();

        // Partition Tier-0 VRAM, Tier-1 KFD-RAM & Tier-1.5 CPU-RAM budgets across size classes
        let p = cfg.size_weight_power;
        let t0_caps = size_plan.partition_byte_budget_weighted(cfg.tier0_bytes, 0, p);
        let t1_caps = size_plan.partition_byte_budget_weighted(cfg.tier1_bytes, 0, p);
        let t15_caps = size_plan.partition_byte_budget_weighted(cfg.tier15_bytes, 0, p);

        let mut tier0_pools = Vec::with_capacity(nc);
        let mut t0_off = 0usize;
        for c in 0..nc {
            let sb = size_plan.slot_bytes(c);
            let cap = t0_caps[c];
            tier0_pools.push(Tier0ClassPool {
                slot_bytes: sb,
                base_byte_offset: t0_off,
                cap,
                count: 0,
                free_slots: (0..cap as u32).rev().collect(),
                lru: ClassLruList::default(),
            });
            t0_off += cap * sb;
        }

        let mut host_pools = Vec::with_capacity(nc);
        let mut host_off = 0usize;
        for c in 0..nc {
            let sb = size_plan.slot_bytes(c);
            let t1_cap = t1_caps[c];
            let total_slots = t1_cap + cfg.bounce_slots_per_class;
            host_pools.push(HostClassPool {
                slot_bytes: sb,
                base_byte_offset: host_off,
                tier1_cap: t1_cap,
                total_slots,
                tier1_count: 0,
                free_slots: (0..total_slots as u32).rev().collect(),
                lru: ClassLruList::default(),
            });
            host_off += total_slots * sb;
        }

        let mut tier15_pools = Vec::with_capacity(nc);
        let mut t15_off = 0usize;
        for c in 0..nc {
            let sb = size_plan.slot_bytes(c);
            let cap = t15_caps[c];
            tier15_pools.push(Tier0ClassPool {
                slot_bytes: sb,
                base_byte_offset: t15_off,
                cap,
                count: 0,
                free_slots: (0..cap as u32).rev().collect(),
                lru: ClassLruList::default(),
            });
            t15_off += cap * sb;
        }

        let (final_t0_ptr, owned_t0) = if t0_off == 0 {
            (std::ptr::null_mut(), None)
        } else if tier0_base_ptr.is_null() {
            let ab = AlignedBuffer::new(t0_off)?;
            let p = ab.as_ptr() as *mut u8;
            (p, Some(ab))
        } else {
            if (tier0_base_ptr as usize) & (PAGE_SIZE - 1) != 0 {
                return Err(format!(
                    "tier0_base_ptr (0x{:x}) must be 4096B-aligned",
                    tier0_base_ptr as usize
                ));
            }
            (tier0_base_ptr, None)
        };

        let (final_host_ptr, owned_host) = if host_base_ptr.is_null() {
            let ab = AlignedBuffer::new(host_off)?;
            let p = ab.as_ptr() as *mut u8;
            (p, Some(ab))
        } else {
            if (host_base_ptr as usize) & (PAGE_SIZE - 1) != 0 {
                return Err(format!(
                    "host_base_ptr (0x{:x}) must be 4096B-aligned for O_DIRECT",
                    host_base_ptr as usize
                ));
            }
            (host_base_ptr, None)
        };

        let (final_t15_ptr, owned_t15) = if t15_off == 0 {
            (std::ptr::null_mut(), None)
        } else {
            let ab = AlignedBuffer::new(t15_off)?;
            let p = ab.as_ptr() as *mut u8;
            // Enable 2 MiB Transparent Hugepages + pre-fault pages once at load so steady-state
            // Tier-1.5 memcpy runs at full DDR5 bandwidth with ZERO 4KB page-fault / TLB stalls!
            unsafe {
                let _ = madvise(p, t15_off, MADV_HUGEPAGE);
                let mut off = 0usize;
                while off < t15_off {
                    std::ptr::write_volatile(p.add(off), 0);
                    off += 2 * 1024 * 1024;
                }
            }
            (p, Some(ab))
        };

        let total_keys = index.total_experts();
        let mut ewma_pow = [0.0f32; 64];
        if cfg.ewma_half_life > 0.0 {
            let alpha = 2.0f32.powf(-1.0 / cfg.ewma_half_life);
            let mut p = 1.0f32;
            for slot in &mut ewma_pow {
                *slot = p;
                p *= alpha;
            }
        } else {
            ewma_pow[0] = 1.0;
        }
        Ok(Self {
            cfg,
            index,
            size_plan,
            streamer,
            tier0_base_ptr: final_t0_ptr,
            tier0_total_bytes: t0_off,
            _owned_tier0_buf: owned_t0,
            host_base_ptr: final_host_ptr,
            host_total_bytes: host_off,
            _owned_host_buf: owned_host,
            tier15_base_ptr: final_t15_ptr,
            tier15_total_bytes: t15_off,
            _owned_tier15_buf: owned_t15,
            tier0_pools,
            host_pools,
            tier15_pools,
            tier0_loc: vec![None; total_keys],
            tier1_loc: vec![None; total_keys],
            tier15_loc: vec![None; total_keys],
            tier0_pins: vec![0; total_keys],
            tier1_pins: vec![0; total_keys],
            tier0_nodes: vec![LruNode::default(); total_keys],
            tier1_nodes: vec![LruNode::default(); total_keys],
            tier15_nodes: vec![LruNode::default(); total_keys],
            access_hits: vec![0; total_keys],
            ewma_score: vec![0.0; total_keys],
            ewma_step: vec![0; total_keys],
            ewma_pow,
            seen_gen: vec![0; total_keys],
            cur_gen: 1,
            scratch_loc: vec![
                (
                    ResidentTier::Tier2Bounce,
                    false,
                    SlotLoc {
                        class_id: 0,
                        local_slot: 0
                    },
                    0
                );
                total_keys
            ],
            scratch_offs: Vec::with_capacity(64),
            scratch_lens: Vec::with_capacity(64),
            scratch_dsts: Vec::with_capacity(64),
            scratch_t15_copies: Vec::with_capacity(64),
            step_id: 1,
            pending_prefetch: None,
            stats: Dsv41CacheStats::default(),
        })
    }

    #[inline]
    pub fn tier0_total_capacity(&self) -> usize {
        self.tier0_pools.iter().map(|p| p.cap).sum()
    }

    #[inline]
    pub fn tier1_total_capacity(&self) -> usize {
        self.host_pools.iter().map(|p| p.tier1_cap).sum()
    }

    #[inline]
    pub fn tier15_total_capacity(&self) -> usize {
        self.tier15_pools.iter().map(|p| p.cap).sum()
    }

    #[inline]
    pub fn tier0_resident(&self) -> usize {
        self.tier0_pools.iter().map(|p| p.count).sum()
    }

    #[inline]
    pub fn tier1_resident(&self) -> usize {
        self.host_pools.iter().map(|p| p.tier1_count).sum()
    }

    #[inline]
    pub fn tier15_resident(&self) -> usize {
        self.tier15_pools.iter().map(|p| p.count).sum()
    }

    /// True if `(layer_idx, exp_id)` is currently resident in Tier-0 VRAM, Tier-1 RAM, or Tier-1.5 CPU-RAM (0 NVMe cost).
    #[inline]
    pub fn is_resident(&self, layer_idx: usize, exp_id: usize) -> bool {
        if layer_idx >= self.index.num_layers() || exp_id >= self.index.experts_per_layer() {
            return false;
        }
        let key = self.index.flat_key(layer_idx, exp_id);
        self.tier0_loc[key].is_some()
            || self.tier1_loc[key].is_some()
            || self.tier15_loc[key].is_some()
    }

    #[inline]
    pub fn tier0_total_bytes(&self) -> usize {
        self.tier0_total_bytes
    }

    #[inline]
    pub fn host_total_bytes(&self) -> usize {
        self.host_total_bytes
    }

    #[inline]
    pub fn tier0_byte_offset(&self, loc: SlotLoc) -> usize {
        let p = &self.tier0_pools[loc.class_id as usize];
        p.base_byte_offset + (loc.local_slot as usize) * p.slot_bytes
    }

    #[inline]
    pub fn host_byte_offset(&self, loc: SlotLoc) -> usize {
        let p = &self.host_pools[loc.class_id as usize];
        p.base_byte_offset + (loc.local_slot as usize) * p.slot_bytes
    }

    #[inline]
    pub fn tier15_byte_offset(&self, loc: SlotLoc) -> usize {
        let p = &self.tier15_pools[loc.class_id as usize];
        p.base_byte_offset + (loc.local_slot as usize) * p.slot_bytes
    }

    /// Reserve a Tier-1.5 slot and return `(src_addr, dst_addr, blob_bytes)` for deferred parallel memcpy.
    fn reserve_tier15_copy(
        &mut self,
        key: usize,
        src_ptr: *const u8,
        blob_bytes: usize,
    ) -> Option<(usize, usize, usize)> {
        if self.tier15_total_bytes == 0
            || self.tier15_base_ptr.is_null()
            || self.tier0_loc[key].is_some()
            || self.tier1_loc[key].is_some()
            || self.tier15_loc[key].is_some()
        {
            return None;
        }
        let c = self.size_plan.class_of(key);
        if c >= self.tier15_pools.len() || self.tier15_pools[c].cap == 0 {
            return None;
        }
        let local_slot = if let Some(slot) = self.tier15_pools[c].free_slots.pop() {
            slot
        } else {
            let victim_key = self.tier15_pools[c].lru.tail;
            if victim_key == NONE_NODE {
                return None;
            }
            let vk = victim_key as usize;
            let vloc = self.tier15_loc[vk].take().unwrap();
            self.tier15_pools[c].lru.unlink(&mut self.tier15_nodes, vk);
            self.tier15_pools[c].count -= 1;
            self.stats.tier15_evictions += 1;
            vloc.local_slot
        };
        let loc = SlotLoc {
            class_id: c as u8,
            local_slot,
        };
        let dst_off = self.tier15_byte_offset(loc);
        let dst_ptr = unsafe { self.tier15_base_ptr.add(dst_off) };
        let step = self.step_id;
        self.tier15_loc[key] = Some(loc);
        self.tier15_pools[c].count += 1;
        self.tier15_pools[c]
            .lru
            .push_front(&mut self.tier15_nodes, key, step);
        self.stats.tier15_insertions += 1;
        Some((src_ptr as usize, dst_ptr as usize, blob_bytes))
    }

    #[inline]
    fn run_parallel_memcpy(jobs: &[(usize, usize, usize)]) {
        if jobs.len() == 1 {
            let (s, d, l) = jobs[0];
            unsafe {
                std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, l);
            }
        } else if jobs.len() > 1 {
            let n_threads = jobs.len().min(4);
            let chunk = (jobs.len() + n_threads - 1) / n_threads;
            std::thread::scope(|scope| {
                for grp in jobs.chunks(chunk) {
                    scope.spawn(move || {
                        for &(s, d, l) in grp {
                            unsafe {
                                std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, l);
                            }
                        }
                    });
                }
            });
        }
    }

    /// Demote / insert an expert blob into Tier-1.5 plain CPU RAM (victim/admission buffer).
    fn store_in_tier15(&mut self, key: usize, src_ptr: *const u8, blob_bytes: usize) {
        if let Some((s, d, l)) = self.reserve_tier15_copy(key, src_ptr, blob_bytes) {
            unsafe {
                std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, l);
            }
        }
    }

    /// Raw pointer to a Tier-0 resident slot.
    #[inline]
    pub fn tier0_slot_ptr(&self, loc: SlotLoc) -> *const u8 {
        unsafe { self.tier0_base_ptr.add(self.tier0_byte_offset(loc)) }
    }

    /// Raw pointer to a Host (Tier-1 or Tier-2 bounce) slot.
    #[inline]
    pub fn host_slot_ptr(&self, loc: SlotLoc) -> *const u8 {
        unsafe { self.host_base_ptr.add(self.host_byte_offset(loc)) }
    }

    /// Advance the decode step counter (all experts touched within the same step share recency!).
    #[inline]
    pub fn advance_step(&mut self) {
        self.step_id = self.step_id.wrapping_add(1).max(1);
        // Periodic frequency aging every 64 steps so hot working sets adapt cleanly to topic shifts.
        if self.step_id % 64 == 0 {
            for h in &mut self.access_hits {
                if *h > 1 {
                    *h >>= 1;
                }
            }
        }
    }

    #[inline]
    pub fn current_step(&self) -> u32 {
        self.step_id
    }

    fn next_seen_gen(&mut self) -> u32 {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.seen_gen.fill(0);
            self.cur_gen = 1;
        }
        self.cur_gen
    }

    #[inline]
    fn current_ewma(&self, key: usize, now_step: u32) -> f32 {
        let s = self.ewma_score[key];
        if s <= 0.0 {
            return 0.0;
        }
        let dt = now_step.saturating_sub(self.ewma_step[key]) as usize;
        if dt >= self.ewma_pow.len() {
            0.0
        } else {
            s * self.ewma_pow[dt]
        }
    }

    #[inline]
    fn bump_ewma(&mut self, key: usize, now_step: u32, delta: f32) {
        if self.cfg.ewma_half_life <= 0.0 || delta <= 0.0 {
            return;
        }
        let cur = self.current_ewma(key, now_step);
        self.ewma_score[key] = cur + delta;
        self.ewma_step[key] = now_step;
    }

    /// Scan-resistant frequency-guarded step-LRU (or fast-decaying EWMA when `ewma_half_life > 0`)
    /// eviction: refuses to evict a hotter expert for a colder newcomer, eliminating cyclic loop
    /// thrashing. Defers any Tier-1.5 demotion copy into `copy_jobs` so `finish_layer` runs all
    /// copies in parallel!
    fn evict_one_tier1_in_class_guarded_at(
        &mut self,
        class_id: usize,
        cur_layer: usize,
        candidate_hits: u32,
        candidate_ewma: f32,
        copy_jobs: &mut Vec<(usize, usize, usize)>,
    ) -> Option<u32> {
        let nl = self.index.num_layers();
        let epl = self.index.experts_per_layer();
        let victim_key = if self.cfg.ewma_half_life > 0.0 {
            // Fast-decaying EWMA global-minimum scan across all unpinned residents in `class_id`
            // (typically 30..500 slots -> <2 us in L1 cache!). Tracks 4..16 step local bursts
            // and completely prevents cyclic LRU loop thrashing!
            let step = self.step_id;
            let mut best: Option<(f32, f32, u32, usize)> = None; // (eff_score, raw_score, last_used_step, key)
            let mut cur = self.host_pools[class_id].lru.tail;
            while cur != NONE_NODE {
                let idx = cur as usize;
                cur = self.tier1_nodes[idx].prev;
                if self.tier1_pins[idx] != 0 {
                    continue;
                }
                let raw_s = self.current_ewma(idx, step);
                let mut eff_s = raw_s;
                if nl > 1 && epl > 0 && raw_s > 0.0 {
                    let kl = idx / epl;
                    let dist = (kl + nl - (cur_layer % nl)) % nl;
                    if (1..=15).contains(&dist) {
                        // Gentle tie-break bonus for layers about to run milliseconds from now
                        eff_s *= 1.05;
                    }
                }
                let lu = self.tier1_nodes[idx].last_used_step;
                let better = match best {
                    None => true,
                    Some((beff, _, blu, _)) => {
                        eff_s < beff || (eff_s == beff && lu < blu)
                    }
                };
                if better {
                    best = Some((eff_s, raw_s, lu, idx));
                }
            }
            let (_, min_raw, _, vk) = best?;
            if candidate_ewma < self.cfg.ewma_admit_ratio * min_raw {
                return None;
            }
            vk
        } else {
            // Legacy 24-tail-scan LRU-guarded eviction
            let mut best_far: Option<(u32, u32, usize)> = None; // (victim_hits, neg_age, key)
            let mut best_any: Option<(u32, u32, usize)> = None;
            let mut cur = self.host_pools[class_id].lru.tail;
            let mut scanned = 0usize;
            while cur != NONE_NODE && scanned < 24 {
                let idx = cur as usize;
                cur = self.tier1_nodes[idx].prev;
                if self.tier1_pins[idx] != 0 {
                    continue;
                }
                scanned += 1;
                let v_hits = self.access_hits[idx];
                let v_age = self
                    .step_id
                    .saturating_sub(self.tier1_nodes[idx].last_used_step);
                if self.cfg.evict_guard_age > 0
                    && candidate_hits < v_hits
                    && v_age < self.cfg.evict_guard_age
                {
                    continue;
                }
                let key_score = (v_hits, u32::MAX - v_age, idx);
                if best_any
                    .map(|b| (key_score.0, key_score.1) < (b.0, b.1))
                    .unwrap_or(true)
                {
                    best_any = Some(key_score);
                }
                if nl > 1 && epl > 0 {
                    let kl = idx / epl;
                    let mut dist = (kl + nl - (cur_layer % nl)) % nl;
                    if dist == 0 {
                        dist = nl;
                    }
                    if dist > 15
                        && best_far
                            .map(|b| (key_score.0, key_score.1) < (b.0, b.1))
                            .unwrap_or(true)
                    {
                        best_far = Some(key_score);
                    }
                }
            }
            best_far.or(best_any)?.2
        };
        let loc = self.tier1_loc[victim_key].take().unwrap();
        debug_assert_eq!(loc.class_id as usize, class_id);
        self.host_pools[class_id]
            .lru
            .unlink(&mut self.tier1_nodes, victim_key);
        self.host_pools[class_id].tier1_count -= 1;
        self.stats.tier1_evictions += 1;
        if self.tier15_total_bytes > 0 {
            let src_ptr = unsafe { self.host_base_ptr.add(self.host_byte_offset(loc)) };
            let blob_bytes = self.index.entry_flat(victim_key).blob_bytes as usize;
            if let Some(job) = self.reserve_tier15_copy(victim_key, src_ptr, blob_bytes) {
                copy_jobs.push(job);
            }
        }
        Some(loc.local_slot)
    }

    fn evict_one_tier1_in_class_guarded(
        &mut self,
        class_id: usize,
        candidate_hits: u32,
        candidate_ewma: f32,
        copy_jobs: &mut Vec<(usize, usize, usize)>,
    ) -> Option<u32> {
        self.evict_one_tier1_in_class_guarded_at(
            class_id,
            0,
            candidate_hits,
            candidate_ewma,
            copy_jobs,
        )
    }

    fn evict_one_tier1_in_class(&mut self, class_id: usize) -> Option<u32> {
        let victim_key = if self.cfg.ewma_half_life > 0.0 {
            let step = self.step_id;
            let mut best: Option<(f32, u32, usize)> = None;
            let mut cur = self.host_pools[class_id].lru.tail;
            while cur != NONE_NODE {
                let idx = cur as usize;
                cur = self.tier1_nodes[idx].prev;
                if self.tier1_pins[idx] != 0 {
                    continue;
                }
                let s = self.current_ewma(idx, step);
                let lu = self.tier1_nodes[idx].last_used_step;
                if best
                    .map(|(bs, blu, _)| s < bs || (s == bs && lu < blu))
                    .unwrap_or(true)
                {
                    best = Some((s, lu, idx));
                }
            }
            best?.2
        } else {
            self.host_pools[class_id]
                .lru
                .find_lru_unpinned(&self.tier1_nodes, &self.tier1_pins)?
        };
        let loc = self.tier1_loc[victim_key].take().unwrap();
        debug_assert_eq!(loc.class_id as usize, class_id);
        self.host_pools[class_id]
            .lru
            .unlink(&mut self.tier1_nodes, victim_key);
        self.host_pools[class_id].tier1_count -= 1;
        self.stats.tier1_evictions += 1;
        if self.tier15_total_bytes > 0 {
            let src_ptr = unsafe { self.host_base_ptr.add(self.host_byte_offset(loc)) };
            let blob_bytes = self.index.entry_flat(victim_key).blob_bytes as usize;
            self.store_in_tier15(victim_key, src_ptr, blob_bytes);
        }
        Some(loc.local_slot)
    }

    fn alloc_host_bounce_slot(&mut self, req_class: usize) -> Result<SlotLoc, String> {
        // 1. Fast path: free slot in exact size class
        if let Some(local) = self.host_pools[req_class].free_slots.pop() {
            return Ok(SlotLoc {
                class_id: req_class as u8,
                local_slot: local,
            });
        }
        // 2. Reclaim an unpinned Tier-1 LRU victim in exact size class
        if let Some(local) = self.evict_one_tier1_in_class(req_class) {
            return Ok(SlotLoc {
                class_id: req_class as u8,
                local_slot: local,
            });
        }
        // 3. Overflow borrow from any larger size class (still 4096B-aligned & >= blob_bytes!)
        for c in (req_class + 1)..self.host_pools.len() {
            if let Some(local) = self.host_pools[c].free_slots.pop() {
                self.stats.bounce_overflows += 1;
                return Ok(SlotLoc {
                    class_id: c as u8,
                    local_slot: local,
                });
            }
            if let Some(local) = self.evict_one_tier1_in_class(c) {
                self.stats.bounce_overflows += 1;
                return Ok(SlotLoc {
                    class_id: c as u8,
                    local_slot: local,
                });
            }
        }
        Err(format!(
            "exhausted bounce slots for size class {} (increase bounce_slots_per_class)",
            req_class
        ))
    }

    /// Precompute exact 4096B-aligned `(tier0_total_bytes, host_total_bytes)` needed by `Dsv41MoECache::new`
    /// so external GPU/KFD arenas (`VramRebar` + `HostUserptrCoherent`) can be allocated up front.
    pub fn compute_buffer_sizes(cfg: &Dsv41CacheConfig, index: &ExpertIndex) -> (usize, usize) {
        let size_plan = SizeClassPlan::from_index(index, cfg.max_size_classes);
        let nc = size_plan.num_classes();
        let p = cfg.size_weight_power;
        let t0_caps = size_plan.partition_byte_budget_weighted(cfg.tier0_bytes, 0, p);
        let t1_caps = size_plan.partition_byte_budget_weighted(cfg.tier1_bytes, 0, p);
        let mut t0_off = 0usize;
        let mut host_off = 0usize;
        for c in 0..nc {
            let sb = size_plan.slot_bytes(c);
            t0_off += t0_caps[c] * sb;
            host_off += (t1_caps[c] + cfg.bounce_slots_per_class) * sb;
        }
        (t0_off, host_off)
    }

    /// Preload hot experts into Tier-0 VRAM via parallel variable-size O_DIRECT reads.
    /// Returns the number of experts newly loaded into Tier-0.
    pub fn preload_tier0(&mut self, flat_keys: &[usize]) -> Result<usize, String> {
        if self.tier0_base_ptr.is_null() {
            return Ok(0);
        }
        let mut offs = Vec::new();
        let mut lens = Vec::new();
        let mut dsts = Vec::new();
        let mut assigned: Vec<(usize, SlotLoc)> = Vec::new();

        for &key in flat_keys {
            if key >= self.index.total_experts() {
                return Err(format!("preload_tier0 key {} out of range", key));
            }
            if self.tier0_loc[key].is_some() {
                continue;
            }
            let c = self.size_plan.class_of(key);
            if let Some(local) = self.tier0_pools[c].free_slots.pop() {
                let loc = SlotLoc {
                    class_id: c as u8,
                    local_slot: local,
                };
                let ent = self.index.entry_flat(key);
                let boff = self.tier0_byte_offset(loc);
                offs.push(ent.file_offset);
                lens.push(ent.blob_bytes as usize);
                dsts.push(unsafe { self.tier0_base_ptr.add(boff) });
                assigned.push((key, loc));
            }
        }

        if !offs.is_empty() {
            unsafe {
                self.streamer.read_ranges(&offs, &lens, &dsts)?;
            }
            let step = self.step_id;
            for ((key, loc), len) in assigned.iter().zip(lens.iter()) {
                let c = loc.class_id as usize;
                self.tier0_loc[*key] = Some(*loc);
                self.tier0_pools[c].count += 1;
                self.tier0_pools[c]
                    .lru
                    .push_front(&mut self.tier0_nodes, *key, step);
                self.stats.nvme_bytes_read += *len as u64;
            }
        }
        Ok(assigned.len())
    }

    /// Preload hot experts into Tier-0 VRAM (`VramRebar` PCIe BAR) safely by reading via `O_DIRECT`
    /// into a host-RAM 4K-aligned staging slab first and copying into `tier0_base_ptr`.
    pub fn preload_tier0_staged(&mut self, flat_keys: &[usize]) -> Result<usize, String> {
        if self.tier0_base_ptr.is_null() {
            return Ok(0);
        }
        let mut assigned: Vec<(usize, SlotLoc, u64, usize)> = Vec::new();
        for &key in flat_keys {
            if key >= self.index.total_experts() {
                return Err(format!("preload_tier0_staged key {} out of range", key));
            }
            if self.tier0_loc[key].is_some() {
                continue;
            }
            let c = self.size_plan.class_of(key);
            if let Some(local) = self.tier0_pools[c].free_slots.pop() {
                let loc = SlotLoc {
                    class_id: c as u8,
                    local_slot: local,
                };
                let ent = self.index.entry_flat(key);
                assigned.push((key, loc, ent.file_offset, ent.blob_bytes as usize));
            }
        }
        if assigned.is_empty() {
            return Ok(0);
        }

        const STAGE_CAP: usize = 64 * 1024 * 1024;
        let max_one = assigned.iter().map(|a| a.3).max().unwrap_or(PAGE_SIZE);
        let stage = AlignedBuffer::new(STAGE_CAP.max(max_one))?;

        let mut i = 0usize;
        let step = self.step_id;
        while i < assigned.len() {
            let mut offs = Vec::new();
            let mut lens = Vec::new();
            let mut dsts = Vec::new();
            let mut batch_items = Vec::new();
            let mut cur = 0usize;
            while i < assigned.len() {
                let (key, loc, foff, blen) = assigned[i];
                if !offs.is_empty() && cur + blen > stage.len() {
                    break;
                }
                offs.push(foff);
                lens.push(blen);
                dsts.push(stage.byte_ptr(cur, blen)?);
                batch_items.push((key, loc, cur, blen));
                cur += blen;
                i += 1;
            }
            unsafe {
                self.streamer.read_ranges(&offs, &lens, &dsts)?;
            }
            for &(key, loc, soff, blen) in &batch_items {
                let boff = self.tier0_byte_offset(loc);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        stage.as_ptr().add(soff),
                        self.tier0_base_ptr.add(boff),
                        blen,
                    );
                }
                let c = loc.class_id as usize;
                self.tier0_loc[key] = Some(loc);
                self.tier0_pools[c].count += 1;
                self.tier0_pools[c]
                    .lru
                    .push_front(&mut self.tier0_nodes, key, step);
                self.stats.nvme_bytes_read += blen as u64;
            }
        }
        crate::kfd::wc_sfence();
        Ok(assigned.len())
    }

    /// Preload hot experts into Tier-1 DDR5 RAM via parallel variable-size O_DIRECT reads.
    /// Skips experts already in Tier-0 or Tier-1. Returns number of experts loaded.
    pub fn preload_tier1(&mut self, flat_keys: &[usize]) -> Result<usize, String> {
        let mut offs = Vec::new();
        let mut lens = Vec::new();
        let mut dsts = Vec::new();
        let mut assigned: Vec<(usize, SlotLoc)> = Vec::new();

        for &key in flat_keys {
            if key >= self.index.total_experts() {
                return Err(format!("preload_tier1 key {} out of range", key));
            }
            if self.tier0_loc[key].is_some()
                || self.tier1_loc[key].is_some()
                || self.tier15_loc[key].is_some()
            {
                continue;
            }
            let c = self.size_plan.class_of(key);
            if self.host_pools[c].tier1_count >= self.host_pools[c].tier1_cap {
                continue;
            }
            if let Some(local) = self.host_pools[c].free_slots.pop() {
                let loc = SlotLoc {
                    class_id: c as u8,
                    local_slot: local,
                };
                let ent = self.index.entry_flat(key);
                let boff = self.host_byte_offset(loc);
                offs.push(ent.file_offset);
                lens.push(ent.blob_bytes as usize);
                dsts.push(unsafe { self.host_base_ptr.add(boff) });
                self.host_pools[c].tier1_count += 1;
                assigned.push((key, loc));
            }
        }

        if !offs.is_empty() {
            unsafe {
                self.streamer.read_ranges(&offs, &lens, &dsts)?;
            }
            let step = self.step_id;
            for ((key, loc), len) in assigned.iter().zip(lens.iter()) {
                let c = loc.class_id as usize;
                self.tier1_loc[*key] = Some(*loc);
                self.host_pools[c]
                    .lru
                    .push_front(&mut self.tier1_nodes, *key, step);
                self.stats.nvme_bytes_read += *len as u64;
            }
        }
        Ok(assigned.len())
    }

    /// Plan one MoE layer's routed experts (`expert_ids`, e.g. 8 experts for T=1 or B*8 for verify).
    /// Pins resident Tier-0/Tier-1 slots, allocates bounce slots for unique misses, and kicks off
    /// a single parallel O_DIRECT variable-size NVMe batch immediately.
    /// Reap any active `lo_ring` prefetch batch: if `wait_for_layer == Some(pf.layer_idx)` or
    /// `force_wait`, waits for completion and zero-copy promotes every fetched expert into Tier-1 RAM
    /// so the subsequent `plan_layer` hits them at 0 NVMe cost (zero duplicate reads!).
    pub fn reap_prefetch(
        &mut self,
        wait_for_layer: Option<usize>,
        force_wait: bool,
    ) -> Result<usize, String> {
        let Some(pf) = self.pending_prefetch.take() else {
            return Ok(0);
        };
        let is_target = wait_for_layer == Some(pf.layer_idx);
        let ready = if is_target || force_wait {
            self.streamer.wait_batch(pf.batch_id)?;
            true
        } else if self.streamer.poll_batch(pf.batch_id)? {
            // Must still call wait_batch to release the BATCH_DONE slot back to BATCH_FREE!
            self.streamer.wait_batch(pf.batch_id)?;
            true
        } else {
            let _ = self.streamer.cancel_batch(pf.batch_id);
            self.streamer.wait_batch(pf.batch_id)?;
            false
        };

        let mut promoted_cnt = 0usize;
        let step = self.step_id;
        let mut copy_jobs: Vec<(usize, usize, usize)> = Vec::new();
        let mut deferred_free: Vec<(usize, u32)> = Vec::new();
        for (key, loc) in pf.entries {
            let c = loc.class_id as usize;
            let req_class = self.size_plan.class_of(key);
            let is_filling = self.host_pools[c].tier1_count < self.host_pools[c].tier1_cap;
            let cand_hits = self.access_hits[key].saturating_add(1);
            let cand_ewma = self.current_ewma(key, step) + 1.0;
            let use_ewma = self.cfg.ewma_half_life > 0.0;
            if ready
                && self.cfg.auto_promote_tier1
                && c == req_class
                && self.tier0_loc[key].is_none()
                && self.tier1_loc[key].is_none()
                && self.host_pools[c].tier1_cap > 0
                && (is_filling || use_ewma || cand_hits >= self.cfg.promote_min_hits)
            {
                let mut ok = false;
                if is_filling {
                    ok = true;
                } else if let Some(evicted) = self.evict_one_tier1_in_class_guarded_at(
                    c,
                    pf.layer_idx,
                    cand_hits,
                    cand_ewma,
                    &mut copy_jobs,
                ) {
                    deferred_free.push((c, evicted));
                    ok = true;
                }
                if ok {
                    self.tier1_loc[key] = Some(loc);
                    self.host_pools[c].tier1_count += 1;
                    self.host_pools[c]
                        .lru
                        .push_front(&mut self.tier1_nodes, key, step);
                    self.stats.tier1_promotions += 1;
                    promoted_cnt += 1;
                    continue;
                }
            }
            if !ready {
                self.stats.prefetch_wasted += 1;
                self.stats.prefetch_wasted_bytes += self.index.entry_flat(key).blob_bytes as u64;
            }
            deferred_free.push((c, loc.local_slot));
        }
        Self::run_parallel_memcpy(&copy_jobs);
        for (c, local_slot) in deferred_free {
            self.host_pools[c].free_slots.push(local_slot);
        }
        Ok(promoted_cnt)
    }

    /// Submit a non-blocking low-priority (`lo_ring`) prefetch of up to `max_experts` missing
    /// experts for `layer_idx` (typically `L+1` right after `wait_layer(L)` while GPUs execute
    /// `g0_t2/g1_t2 + L+1 dense/attn`). Sorts reads by ascending `file_offset`.
    pub fn submit_prefetch_capped(
        &mut self,
        layer_idx: usize,
        expert_ids: &[usize],
        max_experts: usize,
    ) -> Result<usize, String> {
        if layer_idx >= self.index.num_layers() || expert_ids.is_empty() || max_experts == 0 {
            return Ok(0);
        }
        if self.pending_prefetch.is_some() {
            self.reap_prefetch(None, false)?;
        }
        let epl = self.index.experts_per_layer();
        let gen = self.next_seen_gen();
        let cap = expert_ids.len().min(max_experts);
        let mut offs = Vec::with_capacity(cap);
        let mut lens = Vec::with_capacity(cap);
        let mut dsts = Vec::with_capacity(cap);
        let mut entries = Vec::with_capacity(cap);

        for &eid in expert_ids {
            if entries.len() >= max_experts {
                break;
            }
            if eid >= epl {
                continue;
            }
            let key = self.index.flat_key(layer_idx, eid);
            if self.seen_gen[key] == gen {
                continue;
            }
            self.seen_gen[key] = gen;
            if self.tier0_loc[key].is_some()
                || self.tier1_loc[key].is_some()
                || self.tier15_loc[key].is_some()
            {
                continue;
            }
            let req_class = self.size_plan.class_of(key);
            if self.host_pools[req_class].free_slots.len() <= 3 {
                continue;
            }
            let local_slot = self.host_pools[req_class].free_slots.pop().unwrap();
            let loc = SlotLoc {
                class_id: req_class as u8,
                local_slot,
            };
            let ent = *self.index.entry_flat(key);
            let byte_offset = self.host_byte_offset(loc);
            let dst_ptr = unsafe { self.host_base_ptr.add(byte_offset) };
            offs.push(ent.file_offset);
            lens.push(ent.blob_bytes as usize);
            dsts.push(dst_ptr);
            entries.push((key, loc));
            self.stats.nvme_bytes_read += ent.blob_bytes as u64;
            self.stats.nvme_bytes_prefetch += ent.blob_bytes as u64;
            self.stats.prefetch_submitted += 1;
        }
        if entries.is_empty() {
            return Ok(0);
        }
        if offs.len() > 1 {
            let mut ord: Vec<usize> = (0..offs.len()).collect();
            ord.sort_unstable_by_key(|&i| offs[i]);
            let so: Vec<u64> = ord.iter().map(|&i| offs[i]).collect();
            let sl: Vec<usize> = ord.iter().map(|&i| lens[i]).collect();
            let sd: Vec<*mut u8> = ord.iter().map(|&i| dsts[i]).collect();
            offs = so;
            lens = sl;
            dsts = sd;
        }
        let n = entries.len();
        let batch_id = unsafe { self.streamer.submit_ranges_low_prio(&offs, &lens, &dsts)? };
        self.pending_prefetch = Some(PendingPrefetch {
            layer_idx,
            batch_id,
            entries,
        });
        Ok(n)
    }

    pub fn submit_prefetch(
        &mut self,
        layer_idx: usize,
        expert_ids: &[usize],
    ) -> Result<usize, String> {
        self.submit_prefetch_capped(layer_idx, expert_ids, expert_ids.len())
    }

    pub fn plan_layer(
        &mut self,
        layer_idx: usize,
        expert_ids: &[usize],
    ) -> Result<Dsv41LayerPlan, String> {
        self.plan_layer_internal(layer_idx, expert_ids, 0, &[], 0)
    }

    /// Plan one wave of a 2-wave pipelined layer (`Wave A` passes `&[]`, `Wave B` passes
    /// `plan_A.misses_slice()`): any miss already in flight in `inflight_misses` reuses Wave A's
    /// bounce slot as `ResidentTier::Tier2Bounce` WITHOUT allocating a new bounce slot, WITHOUT
    /// submitting a duplicate NVMe read, and WITHOUT pushing to `plan.misses` (so `finish_layer`
    /// never double-frees Wave A's slot — caller MUST keep `plan_A` un-finished until after
    /// Wave B's Tier-2 GPU completes!).
    /// `ewma_total_slots`: full-batch valid slot count (`n_tok * top_k`) so EWMA increments match
    /// single-wave identically (pass `0` to auto-compute from `expert_ids`).
    pub fn plan_layer_with_inflight(
        &mut self,
        layer_idx: usize,
        expert_ids: &[usize],
        inflight_misses: &[(usize, SlotLoc)],
        ewma_total_slots: usize,
    ) -> Result<Dsv41LayerPlan, String> {
        self.plan_layer_internal(layer_idx, expert_ids, 0, inflight_misses, ewma_total_slots)
    }

    /// Plan one MoE layer with optional `t0`-first priority split (`t0_slot_count > 0` and
    /// `expert_ids.len() > t0_slot_count`): submits `t0`'s misses on `hi_ring` (`batch_id_t0`)
    /// and `t1..t_{T-1}`'s remaining misses on `lo_ring` (`batch_id`) so `t0` finishes early
    /// and can immediately route Layer `L+1` and queue `L+1` prefetch onto `lo_ring` while
    /// `t1..t_{T-1}` are still saturating NVMe!
    pub fn plan_layer_pipelined(
        &mut self,
        layer_idx: usize,
        expert_ids: &[usize],
        t0_slot_count: usize,
    ) -> Result<Dsv41LayerPlan, String> {
        self.plan_layer_internal(layer_idx, expert_ids, t0_slot_count, &[], 0)
    }

    fn plan_layer_internal(
        &mut self,
        layer_idx: usize,
        expert_ids: &[usize],
        t0_slot_count: usize,
        inflight_misses: &[(usize, SlotLoc)],
        ewma_total_slots: usize,
    ) -> Result<Dsv41LayerPlan, String> {
        if layer_idx >= self.index.num_layers() {
            return Err(format!(
                "layer_idx {} out of range ({})",
                layer_idx,
                self.index.num_layers()
            ));
        }
        // Non-blocking selective prefetch adoption: if an async `lo_ring` prefetch for THIS layer
        // is already in-flight (or completed!), adopt ONLY the experts actually requested by
        // `expert_ids` WITHOUT blocking before submitting our remaining `hi_ring` demand misses!
        let mut pf_batch_id: Option<u64> = None;
        let mut pf_entries: Vec<(usize, SlotLoc, bool)> = Vec::new();
        if let Some(pf) = self.pending_prefetch.take() {
            if pf.layer_idx == layer_idx {
                pf_batch_id = Some(pf.batch_id);
                pf_entries = pf.entries.into_iter().map(|(k, l)| (k, l, false)).collect();
            } else {
                self.pending_prefetch = Some(pf);
                self.reap_prefetch(None, false)?;
            }
        }
        let epl = self.index.experts_per_layer();
        let gen = self.next_seen_gen();
        let step = self.step_id;
        let split_t0 = t0_slot_count > 0 && expert_ids.len() > t0_slot_count;

        self.scratch_offs.clear();
        self.scratch_lens.clear();
        self.scratch_dsts.clear();
        self.scratch_t15_copies.clear();
        let mut t0_offs = Vec::new();
        let mut t0_lens = Vec::new();
        let mut t0_dsts = Vec::new();

        let mut pinned_t0 = Vec::with_capacity(expert_ids.len());
        let mut pinned_t1 = Vec::with_capacity(expert_ids.len());
        let mut t15_slots = Vec::with_capacity(expert_ids.len());
        let mut misses = Vec::with_capacity(expert_ids.len());
        let mut resolved = Vec::with_capacity(expert_ids.len());
        let mut n_t0 = 0usize;
        let mut n_t1 = 0usize;
        let mut n_t15 = 0usize;
        let mut n_t2 = 0usize;
        let mut uniq_reqs_l = 0u64;
        let mut uniq_demand_misses_l = 0u64;
        let mut uniq_demand_bytes_l = 0u64;
        let mut uniq_pf_adopted_bytes_l = 0u64;
        // Token-count-normalized EWMA increment per token-expert occurrence:
        // For T=6 (len=36), each token occurrence adds +1.0; for T=16 (len=96), +0.375;
        // for T=1225 prefill (len=7350), +0.0049 (so hot 100-tok prefill expert adds ~+0.5, never thrashing decode!).
        let ewma_tok_inc: f32 = if self.cfg.ewma_half_life > 0.0 {
            let n_valid = if ewma_total_slots > 0 {
                ewma_total_slots
            } else {
                expert_ids.iter().filter(|&&e| e != usize::MAX).count().max(1)
            };
            (36.0f32 / (n_valid as f32)).min(6.0f32)
        } else {
            0.0
        };

        for (slot_i, &eid) in expert_ids.iter().enumerate() {
            if eid == usize::MAX {
                resolved.push(PlannedExpert {
                    exp_id: usize::MAX,
                    flat_key: 0,
                    tier: ResidentTier::Tier0Vram,
                    slot: SlotLoc {
                        class_id: 0,
                        local_slot: 0,
                    },
                    byte_offset: 0,
                    entry: *self.index.entry_flat(0),
                });
                continue;
            }
            if eid >= epl {
                return Err(format!("exp_id {} out of range ({})", eid, epl));
            }
            let key = self.index.flat_key(layer_idx, eid);
            let ent = *self.index.entry_flat(key);
            if ewma_tok_inc > 0.0 {
                self.bump_ewma(key, step, ewma_tok_inc);
            }

            if self.seen_gen[key] == gen {
                let (tier, was_t15, slot, byte_offset) = self.scratch_loc[key];
                match tier {
                    ResidentTier::Tier0Vram => n_t0 += 1,
                    ResidentTier::Tier1Ram => {
                        if was_t15 {
                            n_t15 += 1;
                        } else {
                            n_t1 += 1;
                        }
                    }
                    ResidentTier::Tier2Bounce => n_t2 += 1,
                }
                resolved.push(PlannedExpert {
                    exp_id: eid,
                    flat_key: key,
                    tier,
                    slot,
                    byte_offset,
                    entry: ent,
                });
                continue;
            }
            self.seen_gen[key] = gen;
            self.access_hits[key] = self.access_hits[key].saturating_add(1);
            uniq_reqs_l += 1;

            if let Some(loc) = self.tier0_loc[key] {
                self.tier0_pins[key] += 1;
                self.tier0_pools[loc.class_id as usize]
                    .lru
                    .touch_step(&mut self.tier0_nodes, key, step);
                pinned_t0.push(key);
                let byte_offset = self.tier0_byte_offset(loc);
                self.scratch_loc[key] = (ResidentTier::Tier0Vram, false, loc, byte_offset);
                self.stats.tier0_hits += 1;
                n_t0 += 1;
                resolved.push(PlannedExpert {
                    exp_id: eid,
                    flat_key: key,
                    tier: ResidentTier::Tier0Vram,
                    slot: loc,
                    byte_offset,
                    entry: ent,
                });
            } else if let Some(loc) = self.tier1_loc[key] {
                self.tier1_pins[key] += 1;
                self.host_pools[loc.class_id as usize]
                    .lru
                    .touch_step(&mut self.tier1_nodes, key, step);
                pinned_t1.push(key);
                let byte_offset = self.host_byte_offset(loc);
                self.scratch_loc[key] = (ResidentTier::Tier1Ram, false, loc, byte_offset);
                self.stats.tier1_hits += 1;
                n_t1 += 1;
                resolved.push(PlannedExpert {
                    exp_id: eid,
                    flat_key: key,
                    tier: ResidentTier::Tier1Ram,
                    slot: loc,
                    byte_offset,
                    entry: ent,
                });
            } else if let Some(t15_loc) = self.tier15_loc[key].take() {
                // Tier-1.5 CPU-RAM hit! Unlink BEFORE alloc_host_bounce_slot so victim demotion
                // cannot evict or overwrite `t15_loc` before our deferred memcpy completes!
                let t15_c = t15_loc.class_id as usize;
                self.tier15_pools[t15_c]
                    .lru
                    .unlink(&mut self.tier15_nodes, key);
                self.tier15_pools[t15_c].count -= 1;

                let req_class = self.size_plan.class_of(key);
                let host_loc = self.alloc_host_bounce_slot(req_class)?;
                let byte_offset = self.host_byte_offset(host_loc);
                let src_ptr = unsafe { self.tier15_base_ptr.add(self.tier15_byte_offset(t15_loc)) };
                let dst_ptr = unsafe { self.host_base_ptr.add(byte_offset) };
                self.scratch_t15_copies.push((
                    src_ptr,
                    dst_ptr,
                    ent.blob_bytes as usize,
                    t15_loc,
                ));
                self.scratch_loc[key] = (ResidentTier::Tier1Ram, true, host_loc, byte_offset);
                t15_slots.push((key, host_loc));
                self.stats.tier15_hits += 1;
                n_t15 += 1;
                resolved.push(PlannedExpert {
                    exp_id: eid,
                    flat_key: key,
                    tier: ResidentTier::Tier1Ram,
                    slot: host_loc,
                    byte_offset,
                    entry: ent,
                });
            } else if let Some(pf_idx) = pf_entries.iter().position(|&(pk, _, used)| !used && pk == key) {
                // In-flight (or already finished!) L+1 prefetch hit — zero duplicate NVMe read!
                pf_entries[pf_idx].2 = true;
                let loc = pf_entries[pf_idx].1;
                let byte_offset = self.host_byte_offset(loc);
                self.scratch_loc[key] = (ResidentTier::Tier2Bounce, false, loc, byte_offset);
                misses.push((key, loc));
                self.stats.tier2_misses += 1;
                self.stats.prefetch_adopted += 1;
                uniq_pf_adopted_bytes_l += ent.blob_bytes as u64;
                n_t2 += 1;
                resolved.push(PlannedExpert {
                    exp_id: eid,
                    flat_key: key,
                    tier: ResidentTier::Tier2Bounce,
                    slot: loc,
                    byte_offset,
                    entry: ent,
                });
            } else if let Some(&(_, loc)) = inflight_misses.iter().find(|&&(mk, _)| mk == key) {
                // Borrowed Wave-A in-flight Tier-2 bounce slot (2-wave L/L+1 dedup):
                // ZERO bounce allocation, ZERO duplicate NVMe read, and NOT pushed into `misses`
                // so `finish_layer(plan_B)` will never double-free Wave A's slot!
                self.access_hits[key] = self.access_hits[key].saturating_sub(1);
                uniq_reqs_l -= 1;
                let byte_offset = self.host_byte_offset(loc);
                self.scratch_loc[key] = (ResidentTier::Tier2Bounce, false, loc, byte_offset);
                n_t2 += 1;
                resolved.push(PlannedExpert {
                    exp_id: eid,
                    flat_key: key,
                    tier: ResidentTier::Tier2Bounce,
                    slot: loc,
                    byte_offset,
                    entry: ent,
                });
            } else {
                let req_class = self.size_plan.class_of(key);
                let loc = self.alloc_host_bounce_slot(req_class)?;
                let byte_offset = self.host_byte_offset(loc);
                let dst_ptr = unsafe { self.host_base_ptr.add(byte_offset) };
                if split_t0 && slot_i < t0_slot_count {
                    t0_offs.push(ent.file_offset);
                    t0_lens.push(ent.blob_bytes as usize);
                    t0_dsts.push(dst_ptr);
                } else {
                    self.scratch_offs.push(ent.file_offset);
                    self.scratch_lens.push(ent.blob_bytes as usize);
                    self.scratch_dsts.push(dst_ptr);
                }
                self.scratch_loc[key] = (ResidentTier::Tier2Bounce, false, loc, byte_offset);
                misses.push((key, loc));
                self.stats.tier2_misses += 1;
                self.stats.nvme_bytes_read += ent.blob_bytes as u64;
                self.stats.nvme_bytes_demand += ent.blob_bytes as u64;
                uniq_demand_misses_l += 1;
                uniq_demand_bytes_l += ent.blob_bytes as u64;
                n_t2 += 1;
                resolved.push(PlannedExpert {
                    exp_id: eid,
                    flat_key: key,
                    tier: ResidentTier::Tier2Bounce,
                    slot: loc,
                    byte_offset,
                    entry: ent,
                });
            }
        }

        // Separate unmatched prefetch entries (zero Tier-1 cache pollution!) and cancel batch if 0 matched.
        let mut pf_unused_slots = Vec::new();
        let mut any_pf_matched = false;
        for &(pk, ploc, used) in &pf_entries {
            if used {
                any_pf_matched = true;
            } else {
                pf_unused_slots.push(ploc);
                self.stats.prefetch_wasted += 1;
                self.stats.prefetch_wasted_bytes += self.index.entry_flat(pk).blob_bytes as u64;
            }
        }
        if expert_ids.len() <= 128 && layer_idx < 40 {
            let bkt = match uniq_demand_misses_l {
                0 => 0,
                1 => 1,
                2 => 2,
                3..=4 => 3,
                _ => 4,
            };
            self.stats.layer_miss_hist[bkt] += 1;
            self.stats.per_layer_misses[layer_idx] += uniq_demand_misses_l;
            self.stats.per_layer_nvme_bytes[layer_idx] += uniq_demand_bytes_l + uniq_pf_adopted_bytes_l;
            self.stats.per_layer_unique_reqs[layer_idx] += uniq_reqs_l;
        }
        if let Some(pbid) = pf_batch_id {
            if !any_pf_matched {
                let _ = self.streamer.cancel_batch(pbid);
            }
        }

        // Submit `t0` misses on `hi_ring` FIRST, then remaining misses on `lo_ring` (or `hi_ring` when unsplit)!
        // Sort NVMe read descriptors by ascending `file_offset` so btrfs + QLC SSD FTL reads sweep forward.
        let n_t0_misses = t0_offs.len();
        let batch_id_t0 = if !t0_offs.is_empty() {
            Some(unsafe { self.streamer.submit_ranges(&t0_offs, &t0_lens, &t0_dsts)? })
        } else {
            None
        };
        let batch_id = if !self.scratch_offs.is_empty() {
            if self.scratch_offs.len() > 1 {
                let mut ord: Vec<usize> = (0..self.scratch_offs.len()).collect();
                ord.sort_unstable_by_key(|&i| self.scratch_offs[i]);
                let so: Vec<u64> = ord.iter().map(|&i| self.scratch_offs[i]).collect();
                let sl: Vec<usize> = ord.iter().map(|&i| self.scratch_lens[i]).collect();
                let sd: Vec<*mut u8> = ord.iter().map(|&i| self.scratch_dsts[i]).collect();
                self.scratch_offs.copy_from_slice(&so);
                self.scratch_lens.copy_from_slice(&sl);
                self.scratch_dsts.copy_from_slice(&sd);
            }
            let bid = if split_t0 {
                unsafe {
                    self.streamer.submit_ranges_low_prio(
                        &self.scratch_offs,
                        &self.scratch_lens,
                        &self.scratch_dsts,
                    )?
                }
            } else {
                unsafe {
                    self.streamer.submit_ranges(
                        &self.scratch_offs,
                        &self.scratch_lens,
                        &self.scratch_dsts,
                    )?
                }
            };
            Some(bid)
        } else {
            None
        };

        // Execute Tier-1.5 CPU-RAM -> KFD-RAM copies (overlapped with NVMe!) using parallel memcpy
        // across up to 4 threads when multiple experts hit Tier-1.5, then recycle Tier-1.5 slots.
        if !self.scratch_t15_copies.is_empty() {
            let n_cp = self.scratch_t15_copies.len();
            if n_cp == 1 {
                let (src_ptr, dst_ptr, len, _) = self.scratch_t15_copies[0];
                unsafe {
                    std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, len);
                }
            } else {
                let jobs: Vec<(usize, usize, usize)> = self
                    .scratch_t15_copies
                    .iter()
                    .map(|&(s, d, l, _)| (s as usize, d as usize, l))
                    .collect();
                let n_threads = n_cp.min(4);
                let chunk = (n_cp + n_threads - 1) / n_threads;
                std::thread::scope(|scope| {
                    for grp in jobs.chunks(chunk) {
                        scope.spawn(move || {
                            for &(s, d, l) in grp {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, l);
                                }
                            }
                        });
                    }
                });
            }
            for i in 0..n_cp {
                let t15_loc = self.scratch_t15_copies[i].3;
                self.tier15_pools[t15_loc.class_id as usize]
                    .free_slots
                    .push(t15_loc.local_slot);
            }
            self.scratch_t15_copies.clear();
        }

        Ok(Dsv41LayerPlan {
            layer_idx,
            resolved,
            n_t0_hits: n_t0,
            n_t1_hits: n_t1,
            n_t15_hits: n_t15,
            n_t2_misses: n_t2,
            n_t0_misses,
            batch_id_t0,
            waited_t0: batch_id_t0.is_none(),
            batch_id_pf: pf_batch_id,
            waited_pf: pf_batch_id.is_none(),
            batch_id,
            waited: batch_id.is_none(),
            finished: false,
            pinned_t0,
            pinned_t1,
            t15_slots,
            misses,
            pf_unused_slots,
            t15_admitted: false,
        })
    }

    /// Block ONLY until token-0's `hi_ring` Tier-2 NVMe wave completes (idempotent).
    pub fn wait_t0(&mut self, plan: &mut Dsv41LayerPlan) -> Result<(), String> {
        if !plan.waited_t0 {
            if let Some(bid) = plan.batch_id_t0 {
                self.streamer.wait_batch(bid)?;
            }
            plan.waited_t0 = true;
        }
        Ok(())
    }

    /// Non-blocking check: returns `true` iff all Tier-2 NVMe reads for `plan` are already complete
    /// (or none were needed). Used by 2-wave decode to schedule `T2_prev` ahead of `T1_cur` on `AMD:1`
    /// with zero head-of-line queue blocking whenever `NVMe_prev` already finished during `dense`!
    pub fn is_layer_ready(&self, plan: &Dsv41LayerPlan) -> bool {
        if !plan.waited_t0 {
            if let Some(bid) = plan.batch_id_t0 {
                if !self.streamer.poll_batch(bid).unwrap_or(false) {
                    return false;
                }
            }
        }
        if !plan.waited_pf {
            if let Some(pbid) = plan.batch_id_pf {
                if !self.streamer.poll_batch(pbid).unwrap_or(false) {
                    return false;
                }
            }
        }
        if !plan.waited {
            if let Some(bid) = plan.batch_id {
                if !self.streamer.poll_batch(bid).unwrap_or(false) {
                    return false;
                }
            }
        }
        true
    }

    /// Block until all Tier-2 NVMe variable-size reads (including any adopted prefetch batch) have completed.
    pub fn wait_layer(&mut self, plan: &mut Dsv41LayerPlan) -> Result<(), String> {
        self.wait_t0(plan)?;
        if !plan.waited_pf {
            if let Some(pbid) = plan.batch_id_pf {
                self.streamer.wait_batch(pbid)?;
            }
            plan.waited_pf = true;
        }
        if !plan.waited {
            if let Some(bid) = plan.batch_id {
                self.streamer.wait_batch(bid)?;
            }
            plan.waited = true;
        }
        Ok(())
    }

    /// Overlap-safe Tier-1.5 admission: call RIGHT AFTER `wait_layer` while GPUs are reading
    /// Tier-2 bounce slots! Copies non-promoting 1st-hit NVMe misses into Tier-1.5 CPU RAM in
    /// parallel (up to 4 threads) so `finish_layer` pays ZERO memcpy wall time!
    pub fn admit_t2_to_tier15(&mut self, plan: &mut Dsv41LayerPlan) {
        if plan.t15_admitted
            || !plan.waited
            || self.tier15_total_bytes == 0
            || self.tier15_base_ptr.is_null()
            || plan.misses.is_empty()
        {
            return;
        }
        let step = self.step_id;
        let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
        for &(key, loc) in &plan.misses {
            let req_class = self.size_plan.class_of(key);
            let c = loc.class_id as usize;
            let is_filling = self.host_pools[c].tier1_count < self.host_pools[c].tier1_cap;
            let cand_hits = self.access_hits[key];
            let will_promote = self.cfg.auto_promote_tier1
                && c == req_class
                && self.tier0_loc[key].is_none()
                && self.tier1_loc[key].is_none()
                && self.host_pools[c].tier1_cap > 0
                && (is_filling || cand_hits >= self.cfg.promote_min_hits);
            if will_promote
                || self.tier0_loc[key].is_some()
                || self.tier1_loc[key].is_some()
                || self.tier15_loc[key].is_some()
            {
                continue;
            }
            if req_class >= self.tier15_pools.len() || self.tier15_pools[req_class].cap == 0 {
                continue;
            }
            let local_slot = if let Some(slot) = self.tier15_pools[req_class].free_slots.pop() {
                slot
            } else {
                let victim_key = self.tier15_pools[req_class].lru.tail;
                if victim_key == NONE_NODE {
                    continue;
                }
                let vk = victim_key as usize;
                let vloc = self.tier15_loc[vk].take().unwrap();
                self.tier15_pools[req_class]
                    .lru
                    .unlink(&mut self.tier15_nodes, vk);
                self.tier15_pools[req_class].count -= 1;
                self.stats.tier15_evictions += 1;
                vloc.local_slot
            };
            let t15_loc = SlotLoc {
                class_id: req_class as u8,
                local_slot,
            };
            let src_ptr = unsafe { self.host_base_ptr.add(self.host_byte_offset(loc)) } as usize;
            let dst_ptr =
                unsafe { self.tier15_base_ptr.add(self.tier15_byte_offset(t15_loc)) } as usize;
            let blob_bytes = self.index.entry_flat(key).blob_bytes as usize;
            self.tier15_loc[key] = Some(t15_loc);
            self.tier15_pools[req_class].count += 1;
            self.tier15_pools[req_class]
                .lru
                .push_front(&mut self.tier15_nodes, key, step);
            self.stats.tier15_insertions += 1;
            jobs.push((src_ptr, dst_ptr, blob_bytes));
        }

        if jobs.len() == 1 {
            let (s, d, l) = jobs[0];
            unsafe {
                std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, l);
            }
        } else if jobs.len() > 1 {
            let n_threads = jobs.len().min(4);
            let chunk = (jobs.len() + n_threads - 1) / n_threads;
            std::thread::scope(|scope| {
                for grp in jobs.chunks(chunk) {
                    scope.spawn(move || {
                        for &(s, d, l) in grp {
                            unsafe {
                                std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, l);
                            }
                        }
                    });
                }
            });
        }
        plan.t15_admitted = true;
    }

    /// Count how many experts of `layer_idx` are currently resident in `Tier1Ram`.
    pub fn tier1_layer_count(&self, layer_idx: usize) -> usize {
        let epl = self.index.experts_per_layer();
        let base = layer_idx * epl;
        let mut cnt = 0usize;
        for e in 0..epl {
            if self.tier1_loc[base + e].is_some() {
                cnt += 1;
            }
        }
        cnt
    }

    /// Check whether `(layer_idx, exp_id)` is already resident in `Tier0Vram` or `Tier1Ram`.
    #[inline]
    pub fn is_resident_fast(&self, layer_idx: usize, exp_id: usize) -> bool {
        let key = self.index.flat_key(layer_idx, exp_id);
        self.tier0_loc[key].is_some() || self.tier1_loc[key].is_some()
    }

    /// Return the exact on-disk NVMe `blob_bytes` of `(layer_idx, exp_id)` (for value-per-byte set cover).
    #[inline]
    pub fn expert_blob_bytes(&self, layer_idx: usize, exp_id: usize) -> u32 {
        let key = self.index.flat_key(layer_idx, exp_id);
        self.index.entry_flat(key).blob_bytes
    }

    /// Return all expert IDs of `layer_idx` ordered by descending historical `access_hits`
    /// (for high-precision L+1 prefill NVMe overlap prefetching).
    pub fn layer_experts_by_hits(&self, layer_idx: usize) -> Vec<usize> {
        let epl = self.index.experts_per_layer();
        let base = layer_idx * epl;
        let mut eids: Vec<usize> = (0..epl).collect();
        eids.sort_unstable_by(|&a, &b| {
            self.access_hits[base + b]
                .cmp(&self.access_hits[base + a])
                .then_with(|| a.cmp(&b))
        });
        eids
    }

    /// Unpin Tier-0/Tier-1 slots and zero-copy promote eligible Tier-2 misses into Tier-1 RAM!
    pub fn finish_layer(&mut self, plan: &mut Dsv41LayerPlan) -> Result<(), String> {
        self.finish_layer_prefill(plan, None)
    }

    /// Like `finish_layer`, but when `allow_promote_eids` is `Some(mask)` (super-batch prefill),
    /// ONLY promotes misses whose `exp_id` is marked `true` in `mask` (the top-K most frequent
    /// experts of this layer) and returns all other cold prefill bounce slots straight back to
    /// `free_slots` so prefill seeds all 40 layers equally without wiping `L0..L35`!
    pub fn finish_layer_prefill(
        &mut self,
        plan: &mut Dsv41LayerPlan,
        allow_promote_eids: Option<&[bool]>,
    ) -> Result<(), String> {
        if plan.finished {
            return Ok(());
        }
        self.wait_layer(plan)?;

        for &key in &plan.pinned_t0 {
            self.tier0_pins[key] = self.tier0_pins[key].saturating_sub(1);
        }
        for &key in &plan.pinned_t1 {
            self.tier1_pins[key] = self.tier1_pins[key].saturating_sub(1);
        }

        let step = self.step_id;
        let epl = self.index.experts_per_layer();
        let is_prefill_selective = allow_promote_eids.is_some();
        let mut copy_jobs: Vec<(usize, usize, usize)> = Vec::new();
        let mut deferred_free: Vec<(usize, u32)> = Vec::new();
        for &(key, loc) in plan.t15_slots.iter().chain(plan.misses.iter()) {
            let req_class = self.size_plan.class_of(key);
            let c = loc.class_id as usize;
            let eid = key % epl;
            let prefill_ok = allow_promote_eids
                .map(|m| m.get(eid).copied().unwrap_or(false))
                .unwrap_or(true);
            let is_filling = self.host_pools[c].tier1_count < self.host_pools[c].tier1_cap;
            let cand_hits = self.access_hits[key];
            let cand_ewma = self.current_ewma(key, step);
            let use_ewma = self.cfg.ewma_half_life > 0.0;
            let can_promote = prefill_ok
                && self.cfg.auto_promote_tier1
                && c == req_class
                && self.tier0_loc[key].is_none()
                && self.tier1_loc[key].is_none()
                && self.host_pools[c].tier1_cap > 0
                && (is_filling
                    || is_prefill_selective
                    || use_ewma
                    || cand_hits >= self.cfg.promote_min_hits);

            if can_promote {
                let mut promoted = false;
                if is_filling {
                    promoted = true;
                } else if let Some(evicted_slot) = self.evict_one_tier1_in_class_guarded_at(
                    c,
                    plan.layer_idx,
                    cand_hits,
                    cand_ewma,
                    &mut copy_jobs,
                ) {
                    deferred_free.push((c, evicted_slot));
                    promoted = true;
                }

                if promoted {
                    // ZERO-MEMCPY slot ownership transfer: bounce slot becomes Tier-1 resident slot!
                    self.tier1_loc[key] = Some(loc);
                    self.host_pools[c].tier1_count += 1;
                    self.host_pools[c]
                        .lru
                        .push_front(&mut self.tier1_nodes, key, step);
                    self.stats.tier1_promotions += 1;
                    continue;
                }
            }
            // Scan-resistant admission: cache 1st-hit misses into Tier-1.5 CPU-RAM so their
            // 2nd hit avoids NVMe completely and promotes cleanly to Tier-1 KFD-RAM!
            if self.tier15_total_bytes > 0 {
                let src_ptr = unsafe { self.host_base_ptr.add(self.host_byte_offset(loc)) };
                let blob_bytes = self.index.entry_flat(key).blob_bytes as usize;
                if let Some(job) = self.reserve_tier15_copy(key, src_ptr, blob_bytes) {
                    copy_jobs.push(job);
                }
            }
            deferred_free.push((c, loc.local_slot));
        }

        // Execute all Tier-1 -> Tier-1.5 victim demotions & admissions in ONE 4-thread parallel burst
        // BEFORE returning those host slots to `free_slots`!
        Self::run_parallel_memcpy(&copy_jobs);
        for (c, local_slot) in deferred_free {
            self.host_pools[c].free_slots.push(local_slot);
        }
        for ploc in plan.pf_unused_slots.drain(..) {
            self.host_pools[ploc.class_id as usize]
                .free_slots
                .push(ploc.local_slot);
        }

        plan.finished = true;
        Ok(())
    }

    /// Dynamically promote hot `Tier-1 RAM` hits from a just-finished layer into `Tier-0 VRAM`,
    /// evicting strictly colder (or stale `age >= 8`) `Tier-0` entries and freeing the promoted
    /// expert's `Tier-1 RAM` slot back to the host pool (expanding effective cache capacity!).
    ///
    /// Returns `(tier0_byte_offset, host_byte_offset, blob_bytes)` copies that the caller MUST
    /// execute synchronously (e.g. via SDMA6 `host -> vram`) BEFORE the next `plan_layer` call!
    /// Release host RAM slots previously held during an asynchronous SDMA6 Tier-1 -> Tier-0 copy.
    #[inline]
    pub fn release_host_slots(&mut self, slots: &[(usize, u32)]) {
        for &(class_id, local_slot) in slots {
            self.host_pools[class_id].free_slots.push(local_slot);
        }
    }

    /// Asynchronous zero-drop Tier-1 <-> Tier-0 promotion/swap:
    /// - If Tier-0 VRAM has a free slot, schedules 1 `Host -> Vram` SDMA copy.
    /// - If Tier-0 VRAM is full and evicts a hot `victim_key`, schedules a FIFO 2-step SDMA swap
    ///   (`Vram -> Host` into a free staging slot, then `Host -> Vram`) so evicted top-316 hot
    ///   experts are DEMOTED back to Tier-1 RAM instead of being dropped to NVMe!
    ///
    /// Returns `(sdma_ops, deferred_t1_slots_to_free)` where each op is
    /// `(dst_is_vram, dst_byte_off, src_byte_off, nbytes)`.
    /// The caller MUST wait for the async SDMA6 batch BEFORE calling `plan_layer` or `release_host_slots`!
    pub fn promote_hot_t1_to_t0_deferred(
        &mut self,
        plan: &Dsv41LayerPlan,
        min_hits: u32,
        max_per_layer: usize,
    ) -> (Vec<(bool, usize, usize, usize)>, Vec<(usize, u32)>) {
        if max_per_layer == 0 || self.tier0_total_bytes == 0 || !plan.finished {
            return (Vec::new(), Vec::new());
        }
        let mut ops = Vec::new();
        let mut deferred_free = Vec::new();
        let mut n_promoted = 0usize;
        let step = self.step_id;

        for &key in &plan.pinned_t1 {
            if n_promoted >= max_per_layer {
                break;
            }
            if self.tier0_loc[key].is_some() || self.tier1_pins[key] > 0 {
                continue;
            }
            let Some(t1_loc) = self.tier1_loc[key] else {
                continue;
            };
            let cand_hits = self.access_hits[key];
            if cand_hits < min_hits {
                continue;
            }
            let c = self.size_plan.class_of(key);
            if c >= self.tier0_pools.len() || self.tier0_pools[c].cap == 0 {
                continue;
            }
            let t1_c = t1_loc.class_id as usize;
            if t1_c != c {
                continue;
            }

            let (t0_local, demoted_victim) = if let Some(slot) = self.tier0_pools[c].free_slots.pop() {
                (slot, None)
            } else {
                let victim_key = if self.cfg.ewma_half_life > 0.0 {
                    // Find global min-EWMA unpinned Tier-0 resident in class `c`
                    let cand_ewma = self.current_ewma(key, step);
                    let mut best: Option<(f32, u32, usize)> = None;
                    let mut cur = self.tier0_pools[c].lru.tail;
                    while cur != NONE_NODE {
                        let idx = cur as usize;
                        cur = self.tier0_nodes[idx].prev;
                        if self.tier0_pins[idx] != 0 {
                            continue;
                        }
                        let vs = self.current_ewma(idx, step);
                        let lu = self.tier0_nodes[idx].last_used_step;
                        if best
                            .map(|(bs, blu, _)| vs < bs || (vs == bs && lu < blu))
                            .unwrap_or(true)
                        {
                            best = Some((vs, lu, idx));
                        }
                    }
                    let Some((min_vs, _, vk)) = best else {
                        continue;
                    };
                    if cand_ewma <= min_vs * 1.15 {
                        continue;
                    }
                    vk
                } else {
                    let Some(vk) = self.tier0_pools[c]
                        .lru
                        .find_lru_unpinned(&self.tier0_nodes, &self.tier0_pins)
                    else {
                        continue;
                    };
                    let victim_hits = self.access_hits[vk];
                    let victim_age = step.saturating_sub(self.tier0_nodes[vk].last_used_step);
                    if cand_hits <= victim_hits && victim_age < 8 {
                        continue;
                    }
                    vk
                };
                // Reserve a host staging slot so we can SDMA-demote `victim_key` back to Tier-1 RAM
                // (never drop a top-316 hot VRAM expert straight to NVMe!).
                let demote_slot = if self.host_pools[t1_c].free_slots.len() > 2
                    && self.tier1_loc[victim_key].is_none()
                {
                    self.host_pools[t1_c].free_slots.pop()
                } else {
                    None
                };
                let vloc = self.tier0_loc[victim_key].take().unwrap();
                self.tier0_pools[c]
                    .lru
                    .unlink(&mut self.tier0_nodes, victim_key);
                self.tier0_pools[c].count -= 1;
                (vloc.local_slot, demote_slot.map(|ds| (victim_key, ds)))
            };

            let t0_loc = SlotLoc {
                class_id: c as u8,
                local_slot: t0_local,
            };
            let t0_off = self.tier0_byte_offset(t0_loc);
            let t1_off = self.host_byte_offset(t1_loc);
            let blob_bytes = self.index.entry_flat(key).blob_bytes as usize;

            // Unlink `key` from Tier-1 RAM first (net tier1_count stays unchanged when swapping!)
            self.tier1_loc[key] = None;
            self.host_pools[t1_c]
                .lru
                .unlink(&mut self.tier1_nodes, key);
            self.host_pools[t1_c].tier1_count -= 1;
            deferred_free.push((t1_c, t1_loc.local_slot));

            // If evicting a Tier-0 victim, copy it VRAM -> Host FIRST (before overwriting t0_loc!)
            if let Some((victim_key, demote_local)) = demoted_victim {
                let dloc = SlotLoc {
                    class_id: t1_c as u8,
                    local_slot: demote_local,
                };
                let d_off = self.host_byte_offset(dloc);
                let v_bytes = self.index.entry_flat(victim_key).blob_bytes as usize;
                self.tier1_loc[victim_key] = Some(dloc);
                self.host_pools[t1_c].tier1_count += 1;
                self.host_pools[t1_c]
                    .lru
                    .push_front(&mut self.tier1_nodes, victim_key, step);
                ops.push((false, d_off, t0_off, v_bytes));
            }

            // Register `key` in Tier-0 VRAM and copy Host -> VRAM
            self.tier0_loc[key] = Some(t0_loc);
            self.tier0_pools[c].count += 1;
            self.tier0_pools[c]
                .lru
                .push_front(&mut self.tier0_nodes, key, step);
            ops.push((true, t0_off, t1_off, blob_bytes));
            n_promoted += 1;
        }

        (ops, deferred_free)
    }

    pub fn promote_hot_t1_to_t0(
        &mut self,
        plan: &Dsv41LayerPlan,
        min_hits: u32,
        max_per_layer: usize,
    ) -> Vec<(bool, usize, usize, usize)> {
        let (ops, deferred_free) = self.promote_hot_t1_to_t0_deferred(plan, min_hits, max_per_layer);
        self.release_host_slots(&deferred_free);
        ops
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (including Python `pack_dsv41.py` parity!)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "dsv41_expidx_{}_{}_{}",
            tag,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn find_numpy_python() -> Option<PathBuf> {
        for cand in ["python3"] {
            if let Ok(out) = Command::new(cand).args(["-c", "import numpy"]).output() {
                if out.status.success() {
                    return Some(PathBuf::from(cand));
                }
            }
        }
        if let Ok(entries) = fs::read_dir("/nix/store") {
            let mut envs: Vec<PathBuf> = entries
                .flatten()
                .filter_map(|e| {
                    let s = e.file_name().to_string_lossy().into_owned();
                    if s.contains("python3-3.") && s.ends_with("-env") {
                        let p = e.path().join("bin/python3");
                        if p.is_file() {
                            return Some(p);
                        }
                    }
                    None
                })
                .collect();
            envs.sort();
            for p in envs {
                if let Ok(out) = Command::new(&p).args(["-c", "import numpy"]).output() {
                    if out.status.success() {
                        return Some(p);
                    }
                }
            }
        }
        None
    }

    #[test]
    fn test_size_class_packing_efficiency_dsv41_40x384() {
        // Realistic DSV4.1 1.55bpw distribution across 40 layers x 384 experts = 15,360 experts
        // with k2 in {2, 3, 4} (sum_k2 in 6..=12, blob_bytes 4.26 MiB .. 8.48 MiB, avg ~6.58 MiB).
        let num_layers = 40u32;
        let epl = 384u32;
        let mut entries = Vec::with_capacity((num_layers * epl) as usize);
        let mut cur_off = 0u64;
        let mut max_blob = 0u32;

        // Deterministic realistic mix averaging ~1.55 bpw (~6.58 MiB/expert)
        let patterns: [(u8, u8, u8); 10] = [
            (2, 2, 2), // 1.00 bpw = 4.26 MiB
            (2, 2, 3), // 1.17 bpw = 4.97 MiB
            (2, 3, 3), // 1.33 bpw = 5.67 MiB
            (3, 3, 3), // 1.50 bpw = 6.37 MiB
            (3, 3, 3), // 1.50 bpw = 6.37 MiB
            (3, 3, 3), // 1.50 bpw = 6.37 MiB
            (3, 3, 4), // 1.67 bpw = 7.07 MiB
            (3, 4, 4), // 1.83 bpw = 7.78 MiB
            (3, 4, 4), // 1.83 bpw = 7.78 MiB
            (4, 4, 4), // 2.00 bpw = 8.48 MiB
        ];

        for l in 0..num_layers {
            for e in 0..epl {
                let (k1, k3, k2) = patterns[((l * 17 + e * 7) as usize) % patterns.len()];
                let lay = compute_expert_blob_layout(
                    k1,
                    k3,
                    k2,
                    DEFAULT_HIDDEN_SIZE,
                    DEFAULT_INTER_SIZE,
                    IDX_SUB_ALIGN,
                    IDX_PAGE_SIZE,
                );
                max_blob = max_blob.max(lay.blob_bytes);
                entries.push(ExpertIndexEntry {
                    file_offset: cur_off,
                    blob_bytes: lay.blob_bytes,
                    raw_bytes: lay.raw_bytes,
                    off_w1_trellis: lay.off_w1_trellis,
                    off_w3_trellis: lay.off_w3_trellis,
                    off_w2_trellis: lay.off_w2_trellis,
                    off_w1_suh: lay.off_w1_suh,
                    off_w1_svh: lay.off_w1_svh,
                    off_w3_suh: lay.off_w3_suh,
                    off_w3_svh: lay.off_w3_svh,
                    off_w2_suh: lay.off_w2_suh,
                    off_w2_svh: lay.off_w2_svh,
                    k2_w1: k1,
                    k2_w3: k3,
                    k2_w2: k2,
                    reserved_u8: 0,
                    layer_id: l,
                    exp_id: e,
                });
                cur_off += lay.blob_bytes as u64;
            }
        }

        let hdr = ExpertIndexHeader {
            magic: *IDX_MAGIC,
            version: IDX_VERSION,
            flags: FLAG_ROUTED,
            num_layers,
            experts_per_layer: epl,
            hidden_size: DEFAULT_HIDDEN_SIZE,
            inter_size: DEFAULT_INTER_SIZE,
            page_size: IDX_PAGE_SIZE,
            sub_align: IDX_SUB_ALIGN,
            entry_bytes: IDX_ENTRY_BYTES as u32,
            mul1: DEFAULT_MUL1,
            max_blob_bytes: max_blob,
            reserved: 0,
            total_bin_bytes: cur_off,
        };
        let idx = ExpertIndex::from_parts(hdr, entries).unwrap();
        assert_eq!(idx.total_experts(), 15_360);

        let plan3 = SizeClassPlan::from_index(&idx, 3);
        assert_eq!(plan3.num_classes(), 3);
        assert!(
            plan3.waste_fraction() < 0.08,
            "expected < 8% waste with 3 size classes, got {:.2}%",
            plan3.waste_fraction() * 100.0
        );

        let ram_budget = 10usize * 1024 * 1024 * 1024; // 10 GiB
        let vram_budget = 2_300usize * 1024 * 1024; // 2.3 GiB
        let uniform_ram = ram_budget / (max_blob as usize);
        let uniform_vram = vram_budget / (max_blob as usize);
        let classed_ram: usize = plan3.partition_byte_budget(ram_budget, 0).iter().sum();
        let classed_vram: usize = plan3.partition_byte_budget(vram_budget, 0).iter().sum();

        let ram_gain = (classed_ram as f64) / (uniform_ram as f64) - 1.0;
        let vram_gain = (classed_vram as f64) / (uniform_vram as f64) - 1.0;
        eprintln!(
            "[experts_idx test] 3-class waste={:.2}%, RAM slots: {} vs {} uniform (+{:.1}%), VRAM slots: {} vs {} uniform (+{:.1}%)",
            plan3.waste_fraction() * 100.0,
            classed_ram,
            uniform_ram,
            ram_gain * 100.0,
            classed_vram,
            uniform_vram,
            vram_gain * 100.0
        );
        assert!(ram_gain >= 0.18, "expected >= 18% RAM packing gain, got {:.1}%", ram_gain * 100.0);
        assert!(vram_gain >= 0.18, "expected >= 18% VRAM packing gain, got {:.1}%", vram_gain * 100.0);
    }

    #[test]
    fn test_parity_with_python_pack_dsv41_and_3tier_cache() {
        let py_script_dir = Path::new("/home/maan2003/src/neon/dsv41-tg");
        let py_bin = find_numpy_python().expect("Python with NumPy required for pack_dsv41 parity");
        assert!(
            py_script_dir.join("pack_dsv41.py").is_file(),
            "missing reference pack_dsv41.py"
        );

        let dir = temp_dir("py_pack_parity");
        let gen_py = r#"
import json, struct, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1])
work = Path(sys.argv[2])
import pack_dsv41 as pd

rng = np.random.default_rng(20261224)
hidden, inter = 256, 128  # fast test dims (multiples of 16)
h_t, i_t = hidden // 16, inter // 16
num_layers, epl = 2, 12

k2_choices = [(2, 2, 2), (2, 3, 3), (3, 3, 4), (4, 4, 5), (5, 5, 5), (2, 4, 3)]

def write_st(path, tensors):
    hdr = {"__metadata__": {"format": "pt"}}
    off = 0
    payloads = []
    for name, (dtype, shape, data) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        payloads.append(data)
        off += len(data)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for p in payloads:
            f.write(p)

for lid in range(num_layers):
    tensors = {}
    for eid in range(epl):
        k1, k3, k2 = k2_choices[(lid * epl + eid) % len(k2_choices)]
        p = f"model.layers.{lid}.ffn.experts.{eid}"
        w1 = rng.integers(-32768, 32767, size=(h_t, i_t, k1 * 8), dtype=np.int16)
        w3 = rng.integers(-32768, 32767, size=(h_t, i_t, k3 * 8), dtype=np.int16)
        w2 = rng.integers(-32768, 32767, size=(i_t, h_t, k2 * 8), dtype=np.int16)
        suh_h = rng.standard_normal(hidden).astype(np.float16)
        svh_i = rng.standard_normal(inter).astype(np.float16)
        suh3 = rng.standard_normal(hidden).astype(np.float16)
        svh3 = rng.standard_normal(inter).astype(np.float16)
        suh2 = rng.standard_normal(inter).astype(np.float16)
        svh2 = rng.standard_normal(hidden).astype(np.float16)
        tensors[f"{p}.w1.trellis"] = ("I16", w1.shape, w1.tobytes())
        tensors[f"{p}.w3.trellis"] = ("I16", w3.shape, w3.tobytes())
        tensors[f"{p}.w2.trellis"] = ("I16", w2.shape, w2.tobytes())
        tensors[f"{p}.w1.suh"] = ("F16", suh_h.shape, suh_h.tobytes())
        tensors[f"{p}.w1.svh"] = ("F16", svh_i.shape, svh_i.tobytes())
        tensors[f"{p}.w3.suh"] = ("F16", suh3.shape, suh3.tobytes())
        tensors[f"{p}.w3.svh"] = ("F16", svh3.shape, svh3.tobytes())
        tensors[f"{p}.w2.suh"] = ("F16", suh2.shape, suh2.tobytes())
        tensors[f"{p}.w2.svh"] = ("F16", svh2.shape, svh2.tobytes())
        tensors[f"{p}.w1.mul1"] = ("U32", (), struct.pack("<I", pd.DEFAULT_MUL1))
    write_st(work / f"routed-{lid:02d}.safetensors", tensors)

pd.pack_dsv41_experts(work, mode="routed", verify=True, quiet=True)
"#;

        let out = Command::new(&py_bin)
            .args(["-c", gen_py])
            .arg(py_script_dir)
            .arg(&dir)
            .output()
            .expect("failed to run python pack_dsv41 generator");
        assert!(
            out.status.success(),
            "python pack_dsv41 failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        let idx_path = dir.join("experts.idx");
        let bin_path = dir.join("experts.bin");
        let idx = ExpertIndex::load(&idx_path).unwrap();
        assert_eq!(idx.header.num_layers, 2);
        assert_eq!(idx.header.experts_per_layer, 12);
        assert_eq!(idx.header.hidden_size, 256);
        assert_eq!(idx.header.inter_size, 128);
        assert_eq!(idx.header.mul1, DEFAULT_MUL1);
        assert!(!idx.header.is_mtp());

        let bin_raw = fs::read(&bin_path).unwrap();
        assert_eq!(bin_raw.len() as u64, idx.header.total_bin_bytes);

        // Open Dsv41MoECache with 3 size classes, Tier-0 VRAM, Tier-1 RAM, and variable-range O_DIRECT streamer!
        let max_blob = idx.header.max_blob_bytes as usize;
        let cfg = Dsv41CacheConfig {
            tier0_bytes: max_blob * 4,
            tier1_bytes: max_blob * 6,
            tier15_bytes: 0,
            bounce_slots_per_class: 4,
            max_size_classes: 3,
            promote_min_hits: 1,
            auto_promote_tier1: true,
            size_weight_power: 1.0,
            evict_guard_age: 0,
            ewma_half_life: 0.0,
            ewma_admit_ratio: 1.0,
        };
        let streamer = NvmeExpertStreamer::open_variable(&bin_path, 4, false).unwrap();
        let mut cache = Dsv41MoECache::new(
            cfg,
            idx.clone(),
            streamer,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
        .unwrap();

        // Preload 2 hot experts into Tier-0 VRAM and verify exact bytes
        let loaded_t0 = cache.preload_tier0(&[0, 5]).unwrap();
        assert!(loaded_t0 >= 1);

        // Step 1: plan layer 0 with mixed Tier-0 hit + Tier-2 misses + duplicate expert ID
        let mut plan = cache.plan_layer(0, &[0, 1, 2, 3, 1, 4, 5]).unwrap();
        cache.wait_layer(&mut plan).unwrap();

        // Byte-exact verification of EVERY resolved expert (Tier-0, Tier-1, Tier-2 bounce) against experts.bin!
        for pe in &plan.resolved {
            let ptr = match pe.tier {
                ResidentTier::Tier0Vram => cache.tier0_slot_ptr(pe.slot),
                ResidentTier::Tier1Ram | ResidentTier::Tier2Bounce => cache.host_slot_ptr(pe.slot),
            };
            let got = unsafe { std::slice::from_raw_parts(ptr, pe.entry.blob_bytes as usize) };
            let fo = pe.entry.file_offset as usize;
            let exp = &bin_raw[fo..fo + pe.entry.blob_bytes as usize];
            assert_eq!(
                got, exp,
                "byte mismatch for expert L{} E{} (tier={:?})",
                pe.entry.layer_id, pe.entry.exp_id, pe.tier
            );
        }
        cache.finish_layer(&mut plan).unwrap();
        let misses_after_step1 = cache.stats.tier2_misses;
        assert!(cache.stats.tier1_promotions > 0);

        // Step 2: re-request the same experts -> ALL must hit Tier-0 or Tier-1 (0 new NVMe misses!)
        cache.advance_step();
        let mut plan2 = cache.plan_layer(0, &[0, 1, 2, 3, 4, 5]).unwrap();
        assert_eq!(plan2.n_t2_misses, 0, "promoted experts must hit Tier-1 RAM!");
        assert_eq!(cache.stats.tier2_misses, misses_after_step1);
        cache.finish_layer(&mut plan2).unwrap();

        // Step 3: sweep layer 1 experts across multiple steps to exercise step-granular LRU eviction
        for eid in 0..12 {
            cache.advance_step();
            let mut p = cache.plan_layer(1, &[eid]).unwrap();
            cache.wait_layer(&mut p).unwrap();
            let pe = &p.resolved[0];
            let ptr = match pe.tier {
                ResidentTier::Tier0Vram => cache.tier0_slot_ptr(pe.slot),
                ResidentTier::Tier1Ram | ResidentTier::Tier2Bounce => cache.host_slot_ptr(pe.slot),
            };
            let got = unsafe { std::slice::from_raw_parts(ptr, pe.entry.blob_bytes as usize) };
            let fo = pe.entry.file_offset as usize;
            assert_eq!(got, &bin_raw[fo..fo + pe.entry.blob_bytes as usize]);
            cache.finish_layer(&mut p).unwrap();
        }
        assert!(cache.stats.tier1_evictions > 0, "LRU evictions should occur when sweeping > Tier-1 cap");

        // Corrupted index rejection check
        let mut bad = fs::read(&idx_path).unwrap();
        bad[IDX_HEADER_BYTES + 52] = 9; // invalid k2_w1 = 9
        assert!(ExpertIndex::from_bytes(&bad).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_step_granular_lru_and_pin_safety() {
        // 1 layer, 6 identical-size experts -> 1 size class, Tier-1 cap = 2, bounce = 2
        let dir = temp_dir("lru_pin");
        let bin_path = dir.join("experts.bin");
        let lay = compute_expert_blob_layout(3, 3, 3, 64, 64, IDX_SUB_ALIGN, IDX_PAGE_SIZE);
        let blob_sz = lay.blob_bytes as usize;
        let mut entries = Vec::new();
        {
            let mut f = File::create(&bin_path).unwrap();
            for e in 0..6u32 {
                let mut buf = vec![(e as u8).wrapping_mul(31).wrapping_add(5); blob_sz];
                buf[0..4].copy_from_slice(&e.to_le_bytes());
                f.write_all(&buf).unwrap();
                entries.push(ExpertIndexEntry {
                    file_offset: (e as u64) * (blob_sz as u64),
                    blob_bytes: lay.blob_bytes,
                    raw_bytes: lay.raw_bytes,
                    off_w1_trellis: lay.off_w1_trellis,
                    off_w3_trellis: lay.off_w3_trellis,
                    off_w2_trellis: lay.off_w2_trellis,
                    off_w1_suh: lay.off_w1_suh,
                    off_w1_svh: lay.off_w1_svh,
                    off_w3_suh: lay.off_w3_suh,
                    off_w3_svh: lay.off_w3_svh,
                    off_w2_suh: lay.off_w2_suh,
                    off_w2_svh: lay.off_w2_svh,
                    k2_w1: 3,
                    k2_w3: 3,
                    k2_w2: 3,
                    reserved_u8: 0,
                    layer_id: 0,
                    exp_id: e,
                });
            }
            f.sync_all().unwrap();
        }
        let hdr = ExpertIndexHeader {
            magic: *IDX_MAGIC,
            version: IDX_VERSION,
            flags: FLAG_ROUTED,
            num_layers: 1,
            experts_per_layer: 6,
            hidden_size: 64,
            inter_size: 64,
            page_size: IDX_PAGE_SIZE,
            sub_align: IDX_SUB_ALIGN,
            entry_bytes: IDX_ENTRY_BYTES as u32,
            mul1: DEFAULT_MUL1,
            max_blob_bytes: lay.blob_bytes,
            reserved: 0,
            total_bin_bytes: 6 * (blob_sz as u64),
        };
        let idx = ExpertIndex::from_parts(hdr, entries).unwrap();
        let cfg = Dsv41CacheConfig {
            tier0_bytes: 0,
            tier1_bytes: 2 * blob_sz,
            tier15_bytes: 0,
            bounce_slots_per_class: 2,
            max_size_classes: 3,
            promote_min_hits: 1,
            auto_promote_tier1: true,
            size_weight_power: 1.0,
            evict_guard_age: 0,
            ewma_half_life: 0.0,
            ewma_admit_ratio: 1.0,
        };
        let streamer = NvmeExpertStreamer::open_variable(&bin_path, 2, false).unwrap();
        let mut cache = Dsv41MoECache::new(
            cfg,
            idx,
            streamer,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
        .unwrap();

        // Step 1: load E0, Step 2: load E1 -> LRU order: MRU=E1, LRU=E0
        let mut p0 = cache.plan_layer(0, &[0]).unwrap();
        cache.finish_layer(&mut p0).unwrap();
        cache.advance_step();
        let mut p1 = cache.plan_layer(0, &[1]).unwrap();
        cache.finish_layer(&mut p1).unwrap();

        // Step 3: touch E0 -> MRU=E0, LRU=E1! Then load E2 -> must evict E1 (NOT E0!)
        cache.advance_step();
        let mut p_touch = cache.plan_layer(0, &[0]).unwrap();
        assert_eq!(p_touch.n_t1_hits, 1);
        cache.finish_layer(&mut p_touch).unwrap();

        let mut p2 = cache.plan_layer(0, &[2]).unwrap();
        cache.finish_layer(&mut p2).unwrap();

        // Now E0 and E2 must be resident in Tier-1, E1 evicted
        cache.advance_step();
        let mut check = cache.plan_layer(0, &[0, 2]).unwrap();
        assert_eq!(check.n_t1_hits, 2);
        assert_eq!(check.n_t2_misses, 0);
        // While E0 & E2 are PINNED in `check`, load E3 in an overlapping plan -> E0 & E2 MUST NOT be evicted!
        let mut overlap = cache.plan_layer(0, &[3]).unwrap();
        cache.wait_layer(&mut overlap).unwrap();
        // E0 & E2 are still pinned so E3 stays in bounce and is returned cleanly on finish
        cache.finish_layer(&mut overlap).unwrap();
        cache.finish_layer(&mut check).unwrap();

        // Verify E0 & E2 are still resident!
        cache.advance_step();
        let mut check2 = cache.plan_layer(0, &[0, 2]).unwrap();
        assert_eq!(check2.n_t1_hits, 2);
        cache.finish_layer(&mut check2).unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tier15_cpu_ram_victim_and_admission() {
        // 1 layer, 6 experts: Tier-1 cap = 2 (promote_min_hits=2), Tier-1.5 CPU-RAM cap = 4
        let dir = temp_dir("tier15_cpu");
        let bin_path = dir.join("experts.bin");
        let lay = compute_expert_blob_layout(3, 3, 3, 64, 64, IDX_SUB_ALIGN, IDX_PAGE_SIZE);
        let blob_sz = lay.blob_bytes as usize;
        let mut entries = Vec::new();
        let mut expected_blobs = Vec::new();
        {
            let mut f = File::create(&bin_path).unwrap();
            for e in 0..6u32 {
                let mut buf = vec![(e as u8).wrapping_mul(41).wrapping_add(7); blob_sz];
                buf[0..4].copy_from_slice(&e.to_le_bytes());
                f.write_all(&buf).unwrap();
                expected_blobs.push(buf);
                entries.push(ExpertIndexEntry {
                    file_offset: (e as u64) * (blob_sz as u64),
                    blob_bytes: lay.blob_bytes,
                    raw_bytes: lay.raw_bytes,
                    off_w1_trellis: lay.off_w1_trellis,
                    off_w3_trellis: lay.off_w3_trellis,
                    off_w2_trellis: lay.off_w2_trellis,
                    off_w1_suh: lay.off_w1_suh,
                    off_w1_svh: lay.off_w1_svh,
                    off_w3_suh: lay.off_w3_suh,
                    off_w3_svh: lay.off_w3_svh,
                    off_w2_suh: lay.off_w2_suh,
                    off_w2_svh: lay.off_w2_svh,
                    k2_w1: 3,
                    k2_w3: 3,
                    k2_w2: 3,
                    reserved_u8: 0,
                    layer_id: 0,
                    exp_id: e,
                });
            }
            f.sync_all().unwrap();
        }
        let hdr = ExpertIndexHeader {
            magic: *IDX_MAGIC,
            version: IDX_VERSION,
            flags: FLAG_ROUTED,
            num_layers: 1,
            experts_per_layer: 6,
            hidden_size: 64,
            inter_size: 64,
            page_size: IDX_PAGE_SIZE,
            sub_align: IDX_SUB_ALIGN,
            entry_bytes: IDX_ENTRY_BYTES as u32,
            mul1: DEFAULT_MUL1,
            max_blob_bytes: lay.blob_bytes,
            reserved: 0,
            total_bin_bytes: 6 * (blob_sz as u64),
        };
        let idx = ExpertIndex::from_parts(hdr, entries).unwrap();
        let cfg = Dsv41CacheConfig {
            tier0_bytes: 0,
            tier1_bytes: 2 * blob_sz,
            tier15_bytes: 4 * blob_sz,
            bounce_slots_per_class: 3,
            max_size_classes: 3,
            promote_min_hits: 2,
            auto_promote_tier1: true,
            size_weight_power: 1.0,
            evict_guard_age: 0,
            ewma_half_life: 0.0,
            ewma_admit_ratio: 1.0,
        };
        let streamer = NvmeExpertStreamer::open_variable(&bin_path, 2, false).unwrap();
        let mut cache = Dsv41MoECache::new(
            cfg,
            idx,
            streamer,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
        .unwrap();

        // Fill Tier-1 with E0, E1
        let mut p0 = cache.plan_layer(0, &[0, 1]).unwrap();
        cache.finish_layer(&mut p0).unwrap();
        assert_eq!(cache.tier1_resident(), 2);

        // 1st access to E2: Tier-1 is full and promote_min_hits=2 -> admitted into Tier-1.5 CPU-RAM!
        cache.advance_step();
        let mut p1 = cache.plan_layer(0, &[2]).unwrap();
        assert_eq!(p1.n_t2_misses, 1);
        cache.finish_layer(&mut p1).unwrap();
        assert_eq!(cache.tier15_resident(), 1);
        let nvme_before = cache.stats.tier2_misses;

        // 2nd access to E2: MUST hit Tier-1.5 CPU-RAM (ZERO NVMe!), byte-exact, and promote to Tier-1
        // while demoting the Tier-1 victim into Tier-1.5!
        cache.advance_step();
        let mut p2 = cache.plan_layer(0, &[2]).unwrap();
        assert_eq!(p2.n_t15_hits, 1);
        assert_eq!(p2.n_t2_misses, 0);
        assert_eq!(cache.stats.tier2_misses, nvme_before);
        let pe = &p2.resolved[0];
        assert_eq!(pe.tier, ResidentTier::Tier1Ram);
        let got = unsafe { std::slice::from_raw_parts(cache.host_slot_ptr(pe.slot), blob_sz) };
        assert_eq!(got, &expected_blobs[2][..]);
        cache.finish_layer(&mut p2).unwrap();
        assert_eq!(cache.tier1_resident(), 2);
        assert!(cache.tier15_resident() >= 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_fast_ewma_beats_cyclic_lru_thrashing() {
        // 1 layer, 8 identical-size experts; Tier-1 cap = 3.
        // Loop accesses hot core [0, 1, 2] plus rotating cold scan [3, 4, 5, 6, 7].
        // Fast EWMA (hl=4, admit_ratio=1.05) MUST keep [0, 1, 2] resident instead of thrashing!
        let dir = temp_dir("ewma_thrash");
        let bin_path = dir.join("experts.bin");
        let lay = compute_expert_blob_layout(3, 3, 3, 64, 64, IDX_SUB_ALIGN, IDX_PAGE_SIZE);
        let blob_sz = lay.blob_bytes as usize;
        let mut entries = Vec::new();
        {
            let mut f = File::create(&bin_path).unwrap();
            for e in 0..8u32 {
                let buf = vec![(e as u8).wrapping_mul(17).wrapping_add(3); blob_sz];
                f.write_all(&buf).unwrap();
                entries.push(ExpertIndexEntry {
                    file_offset: (e as u64) * (blob_sz as u64),
                    blob_bytes: lay.blob_bytes,
                    raw_bytes: lay.raw_bytes,
                    off_w1_trellis: lay.off_w1_trellis,
                    off_w3_trellis: lay.off_w3_trellis,
                    off_w2_trellis: lay.off_w2_trellis,
                    off_w1_suh: lay.off_w1_suh,
                    off_w1_svh: lay.off_w1_svh,
                    off_w3_suh: lay.off_w3_suh,
                    off_w3_svh: lay.off_w3_svh,
                    off_w2_suh: lay.off_w2_suh,
                    off_w2_svh: lay.off_w2_svh,
                    k2_w1: 3,
                    k2_w3: 3,
                    k2_w2: 3,
                    reserved_u8: 0,
                    layer_id: 0,
                    exp_id: e,
                });
            }
            f.sync_all().unwrap();
        }
        let hdr = ExpertIndexHeader {
            magic: *IDX_MAGIC,
            version: IDX_VERSION,
            flags: FLAG_ROUTED,
            num_layers: 1,
            experts_per_layer: 8,
            hidden_size: 64,
            inter_size: 64,
            page_size: IDX_PAGE_SIZE,
            sub_align: IDX_SUB_ALIGN,
            entry_bytes: IDX_ENTRY_BYTES as u32,
            mul1: DEFAULT_MUL1,
            max_blob_bytes: lay.blob_bytes,
            reserved: 0,
            total_bin_bytes: 8 * (blob_sz as u64),
        };
        let idx = ExpertIndex::from_parts(hdr, entries).unwrap();

        let run_sim = |ewma_hl: f32| -> u64 {
            let cfg = Dsv41CacheConfig {
                tier0_bytes: 0,
                tier1_bytes: 3 * blob_sz,
                tier15_bytes: 0,
                bounce_slots_per_class: 4,
                max_size_classes: 3,
                promote_min_hits: 1,
                auto_promote_tier1: true,
                size_weight_power: 1.0,
                evict_guard_age: 0,
                ewma_half_life: ewma_hl,
                ewma_admit_ratio: 1.05,
            };
            let streamer = NvmeExpertStreamer::open_variable(&bin_path, 2, false).unwrap();
            let mut cache = Dsv41MoECache::new(
                cfg,
                idx.clone(),
                streamer,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
            .unwrap();
            for st in 0..20usize {
                cache.advance_step();
                let cold1 = 3 + (st % 5);
                let cold2 = 3 + ((st + 1) % 5);
                // Hot experts [0, 1, 2] hit twice each + two rotating cold experts
                let mut p = cache.plan_layer(0, &[0, 0, 1, 1, 2, 2, cold1, cold2]).unwrap();
                cache.finish_layer(&mut p).unwrap();
            }
            cache.stats.tier2_misses
        };

        let lru_misses = run_sim(0.0);
        let ewma_misses = run_sim(4.0);
        assert!(
            ewma_misses < lru_misses,
            "EWMA misses ({}) must be strictly lower than thrashing LRU misses ({})",
            ewma_misses,
            lru_misses
        );
        // After filling [0,1,2] on step 0, EWMA should only miss the 2 cold experts per step (~43 total vs ~100 for LRU)
        assert!(ewma_misses <= 46, "EWMA should retain [0,1,2] across loop, got {} misses", ewma_misses);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_2wave_dedup_no_duplicate_nvme() {
        let dir = temp_dir("2wave_dedup");
        let bin_path = dir.join("experts.bin");

        let lay = compute_expert_blob_layout(3, 3, 3, 64, 64, IDX_SUB_ALIGN, IDX_PAGE_SIZE);
        let blob_sz = lay.blob_bytes as usize;
        let mut entries = Vec::new();
        {
            let mut f = File::create(&bin_path).unwrap();
            for e in 0..8u32 {
                let payload = vec![(e as u8).wrapping_add(17); blob_sz];
                f.write_all(&payload).unwrap();
                entries.push(ExpertIndexEntry {
                    file_offset: (e as u64) * (blob_sz as u64),
                    blob_bytes: lay.blob_bytes,
                    raw_bytes: lay.raw_bytes,
                    off_w1_trellis: lay.off_w1_trellis,
                    off_w3_trellis: lay.off_w3_trellis,
                    off_w2_trellis: lay.off_w2_trellis,
                    off_w1_suh: lay.off_w1_suh,
                    off_w1_svh: lay.off_w1_svh,
                    off_w3_suh: lay.off_w3_suh,
                    off_w3_svh: lay.off_w3_svh,
                    off_w2_suh: lay.off_w2_suh,
                    off_w2_svh: lay.off_w2_svh,
                    k2_w1: 3,
                    k2_w3: 3,
                    k2_w2: 3,
                    reserved_u8: 0,
                    layer_id: 0,
                    exp_id: e,
                });
            }
            f.sync_all().unwrap();
        }
        let hdr = ExpertIndexHeader {
            magic: *IDX_MAGIC,
            version: IDX_VERSION,
            flags: FLAG_ROUTED,
            num_layers: 1,
            experts_per_layer: 8,
            hidden_size: 64,
            inter_size: 64,
            page_size: IDX_PAGE_SIZE,
            sub_align: IDX_SUB_ALIGN,
            entry_bytes: IDX_ENTRY_BYTES as u32,
            mul1: DEFAULT_MUL1,
            max_blob_bytes: lay.blob_bytes,
            reserved: 0,
            total_bin_bytes: 8 * (blob_sz as u64),
        };
        let idx = ExpertIndex::from_parts(hdr, entries).unwrap();
        let cfg = Dsv41CacheConfig {
            tier0_bytes: 0,
            tier1_bytes: 6 * blob_sz,
            tier15_bytes: 0,
            bounce_slots_per_class: 4,
            max_size_classes: 1,
            promote_min_hits: 1,
            auto_promote_tier1: true,
            size_weight_power: 1.0,
            evict_guard_age: 0,
            ewma_half_life: 4.0,
            ewma_admit_ratio: 1.05,
        };
        let streamer = NvmeExpertStreamer::open_variable(&bin_path, 2, false).unwrap();
        let mut cache = Dsv41MoECache::new(
            cfg,
            idx,
            streamer,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
        .unwrap();
        let init_free = cache.host_pools[0].free_slots.len();
        cache.advance_step();

        // Wave A requests [0, 1, 2] -> 3 NVMe misses
        let mut plan_a = cache.plan_layer_with_inflight(0, &[0, 1, 2], &[], 6).unwrap();
        assert_eq!(plan_a.misses_slice().len(), 3);
        assert_eq!(cache.stats.tier2_misses, 3);
        assert_eq!(cache.stats.nvme_bytes_demand, 3 * blob_sz as u64);

        // Wave B requests [1, 2, 3, 2] while Wave A is STILL in flight:
        // experts 1 & 2 MUST borrow Wave A's bounce slots with ZERO extra NVMe reads!
        let inflight_a: Vec<(usize, SlotLoc)> = plan_a.misses_slice().to_vec();
        let mut plan_b = cache.plan_layer_with_inflight(0, &[1, 2, 3, 2], &inflight_a, 6).unwrap();
        assert_eq!(plan_b.misses_slice().len(), 1, "only expert 3 should be a new miss");
        assert_eq!(plan_b.n_t2_misses, 4, "all 4 slots in Wave B are Tier2Bounce");
        assert_eq!(cache.stats.tier2_misses, 4, "total unique NVMe misses across A+B must be 4");
        assert_eq!(cache.stats.nvme_bytes_demand, 4 * blob_sz as u64);
        // Verify Wave B resolved experts 1 & 2 to the exact same byte offsets as Wave A
        assert_eq!(plan_b.resolved[0].byte_offset, plan_a.resolved[1].byte_offset);
        assert_eq!(plan_b.resolved[1].byte_offset, plan_a.resolved[2].byte_offset);
        assert_eq!(plan_b.resolved[3].byte_offset, plan_a.resolved[2].byte_offset);

        // Wait & verify data contents
        cache.wait_layer(&mut plan_a).unwrap();
        cache.wait_layer(&mut plan_b).unwrap();
        unsafe {
            for e in 0..4usize {
                let off = if e < 3 {
                    plan_a.resolved[e].byte_offset
                } else {
                    plan_b.resolved[2].byte_offset
                };
                assert_eq!(*cache.host_base_ptr.add(off), (e as u8).wrapping_add(17));
            }
        }

        // Finish both plans (plan_a owns 0,1,2; plan_b owns 3) -> all 4 promote to Tier-1, 0 double-free!
        cache.finish_layer(&mut plan_a).unwrap();
        cache.finish_layer(&mut plan_b).unwrap();
        assert_eq!(cache.host_pools[0].tier1_count, 4);
        assert_eq!(cache.host_pools[0].free_slots.len(), init_free - 4);
        for e in 0..4usize {
            assert!(cache.is_resident(0, e));
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
