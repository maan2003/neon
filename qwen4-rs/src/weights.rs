//! Pure-Rust Multi-Shard GGUF v3 Parser + ReBAR VRAM Slot Copier for Qwen4-35B-A3B.
//!
//! Reads ONLY the ~10 MB GGUF metadata headers (zero mmap page-cache bloat, zero GPU access)
//! across multi-part split shards (e.g. `-00001-of-00002.gguf` + `-00002-of-00002.gguf`).

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{fence, Ordering};

// ============================================================================
// 1. ReBAR VRAM Slot Copier (mirrors ExclusiveMoECache promote path)
// ============================================================================

/// Zero-overhead ReBAR VRAM slot writer matching `ExclusiveMoECache` expert promotion.
pub struct RebarSlotCopier {
    base_ptr: *mut u8,
    slot_bytes: usize,
    num_slots: usize,
}

impl RebarSlotCopier {
    /// # Safety
    /// `base_ptr` must point to a valid writable host-visible VRAM/RAM region of at least
    /// `slot_bytes * num_slots` bytes.
    pub unsafe fn new(base_ptr: *mut u8, slot_bytes: usize, num_slots: usize) -> Self {
        Self { base_ptr, slot_bytes, num_slots }
    }

    /// Promote an expert weight blob directly into VRAM slot `slot_idx` via non-overlapping memcpy + Release fence.
    pub fn promote_slot(&mut self, slot_idx: usize, src: &[u8]) -> Result<(), String> {
        if slot_idx >= self.num_slots {
            return Err(format!("ReBAR slot {} out of range (max {})", slot_idx, self.num_slots));
        }
        if src.len() > self.slot_bytes {
            return Err(format!("expert blob {}B exceeds slot_bytes {}B", src.len(), self.slot_bytes));
        }
        unsafe {
            let dst = self.base_ptr.add(slot_idx * self.slot_bytes);
            ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        }
        fence(Ordering::Release);
        Ok(())
    }
}

// ============================================================================
// 2. GGML Quantization Types (exact block_size / block_bytes)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GgmlType(pub u32);

impl GgmlType {
    pub fn name(self) -> &'static str {
        match self.0 {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            6 => "Q5_0",
            7 => "Q5_1",
            8 => "Q8_0",
            9 => "Q8_1",
            10 => "Q2_K",
            11 => "Q3_K",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            15 => "Q8_K",
            16 => "IQ2_XXS",
            17 => "IQ2_XS",
            18 => "IQ3_XXS",
            19 => "IQ1_S",
            20 => "IQ4_NL",
            21 => "IQ3_S",
            22 => "IQ2_S",
            23 => "IQ4_XS",
            24 => "I8",
            25 => "I16",
            26 => "I32",
            27 => "I64",
            28 => "F64",
            29 => "IQ1_M",
            30 => "BF16",
            _ => "UNKNOWN",
        }
    }

    /// Returns `(elements_per_block, bytes_per_block)` matching llama.cpp / tinygrad `gguf.py`.
    pub fn block_info(self) -> Result<(u64, u64), String> {
        match self.0 {
            0 => Ok((1, 4)),      // F32
            1 => Ok((1, 2)),      // F16
            2 => Ok((32, 18)),    // Q4_0
            3 => Ok((32, 20)),    // Q4_1
            6 => Ok((32, 22)),    // Q5_0
            7 => Ok((32, 24)),    // Q5_1
            8 => Ok((32, 34)),    // Q8_0
            9 => Ok((32, 36)),    // Q8_1
            10 => Ok((256, 84)),  // Q2_K
            11 => Ok((256, 110)), // Q3_K
            12 => Ok((256, 144)), // Q4_K
            13 => Ok((256, 176)), // Q5_K
            14 => Ok((256, 210)), // Q6_K
            15 => Ok((256, 292)), // Q8_K
            16 => Ok((256, 66)),  // IQ2_XXS
            17 => Ok((256, 74)),  // IQ2_XS
            18 => Ok((256, 98)),  // IQ3_XXS
            19 => Ok((256, 50)),  // IQ1_S
            20 => Ok((32, 18)),   // IQ4_NL
            21 => Ok((256, 110)), // IQ3_S
            22 => Ok((256, 82)),  // IQ2_S
            23 => Ok((256, 136)), // IQ4_XS
            24 => Ok((1, 1)),     // I8
            25 => Ok((1, 2)),     // I16
            26 => Ok((1, 4)),     // I32
            27 => Ok((1, 8)),     // I64
            28 => Ok((1, 8)),     // F64
            29 => Ok((256, 56)),  // IQ1_M
            30 => Ok((1, 2)),     // BF16
            other => Err(format!("unsupported ggml_type id {}", other)),
        }
    }

    pub fn nbytes_for_numel(self, numel: u64) -> Result<u64, String> {
        let (bs, bb) = self.block_info()?;
        if numel % bs != 0 {
            return Err(format!("numel {} not divisible by block_size {} for {}", numel, bs, self.name()));
        }
        Ok((numel / bs) * bb)
    }
}

// ============================================================================
// 3. Full Multi-Shard GGUF v3 Header + Tensor Directory Parser
// ============================================================================

#[derive(Debug, Clone)]
pub enum GgufVal {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    IntArray(Vec<i64>),
    SkippedArray { elem_type: u32, len: u64 },
}

impl GgufVal {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufVal::U64(v) => Some(v),
            GgufVal::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufVal::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// Row-major shape (PyTorch/TinyGrad order: outermost first, e.g. `[256, 512, 2048]`).
    pub shape: Vec<u64>,
    pub ggml_type: GgmlType,
    pub rel_offset: u64,
    pub abs_file_offset: u64,
    pub nbytes: u64,
    pub shard_index: usize,
    pub shard_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct GgufModel {
    pub version: u32,
    pub shards: Vec<PathBuf>,
    pub kv: BTreeMap<String, GgufVal>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
}

fn rd_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}

fn rd_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}

fn rd_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn rd_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn rd_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}

fn rd_f64<R: Read>(r: &mut R) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f64::from_le_bytes(b))
}

fn rd_string<R: Read>(r: &mut R) -> Result<String, String> {
    let len = rd_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_string<R: Read + Seek>(r: &mut BufReader<R>) -> Result<(), String> {
    let len = rd_u64(r)? as i64;
    r.seek_relative(len).map_err(|e| e.to_string())?;
    Ok(())
}

fn fixed_type_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),  // U8, I8, BOOL
        2 | 3 => Some(2),      // U16, I16
        4 | 5 | 6 => Some(4),  // U32, I32, F32
        10 | 11 | 12 => Some(8), // U64, I64, F64
        _ => None,
    }
}

fn rd_gguf_val<R: Read + Seek>(r: &mut BufReader<R>, vtype: u32) -> Result<GgufVal, String> {
    match vtype {
        0 => Ok(GgufVal::U64(rd_u8(r)? as u64)),
        1 => Ok(GgufVal::I64(rd_u8(r)? as i8 as i64)),
        2 => Ok(GgufVal::U64(rd_u16(r)? as u64)),
        3 => Ok(GgufVal::I64(rd_u16(r)? as i16 as i64)),
        4 => Ok(GgufVal::U64(rd_u32(r)? as u64)),
        5 => Ok(GgufVal::I64(rd_u32(r)? as i32 as i64)),
        6 => Ok(GgufVal::F64(rd_f32(r)? as f64)),
        7 => Ok(GgufVal::Bool(rd_u8(r)? != 0)),
        8 => Ok(GgufVal::Str(rd_string(r)?)),
        10 => Ok(GgufVal::U64(rd_u64(r)?)),
        11 => Ok(GgufVal::I64(rd_u64(r)? as i64)),
        12 => Ok(GgufVal::F64(rd_f64(r)?)),
        9 => {
            let elem_type = rd_u32(r)?;
            let count = rd_u64(r)?;
            // Fast-skip huge arrays (e.g. 248k tokenizer vocab strings/scores) without allocating
            if count > 64 {
                if let Some(sz) = fixed_type_size(elem_type) {
                    r.seek_relative((count * sz) as i64).map_err(|e| e.to_string())?;
                } else if elem_type == 8 {
                    for _ in 0..count {
                        skip_string(r)?;
                    }
                } else {
                    for _ in 0..count {
                        let _ = rd_gguf_val(r, elem_type)?;
                    }
                }
                return Ok(GgufVal::SkippedArray { elem_type, len: count });
            }
            let mut ints = Vec::new();
            let mut all_ints = true;
            for _ in 0..count {
                let v = rd_gguf_val(r, elem_type)?;
                match v {
                    GgufVal::I64(x) => ints.push(x),
                    GgufVal::U64(x) => ints.push(x as i64),
                    _ => all_ints = false,
                }
            }
            if all_ints {
                Ok(GgufVal::IntArray(ints))
            } else {
                Ok(GgufVal::SkippedArray { elem_type, len: count })
            }
        }
        other => Err(format!("unknown GGUF KV type {}", other)),
    }
}

struct ParsedShard {
    version: u32,
    kv: BTreeMap<String, GgufVal>,
    tensors: Vec<GgufTensorInfo>,
}

fn parse_single_shard(path: &Path, shard_index: usize) -> Result<ParsedShard, String> {
    let f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
    let mut r = BufReader::with_capacity(256 * 1024, f);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err(format!("{:?} is not a GGUF file (bad magic {:?})", path, magic));
    }
    let version = rd_u32(&mut r)?;
    if version < 2 || version > 3 {
        return Err(format!("unsupported GGUF version {}", version));
    }
    let tensor_count = rd_u64(&mut r)?;
    let kv_count = rd_u64(&mut r)?;

    let mut kv = BTreeMap::new();
    for _ in 0..kv_count {
        let key = rd_string(&mut r)?;
        let vtype = rd_u32(&mut r)?;
        // Skip tokenizer chat_template / huge blobs quickly
        if key == "tokenizer.chat_template" && vtype == 8 {
            skip_string(&mut r)?;
            continue;
        }
        let val = rd_gguf_val(&mut r, vtype)?;
        kv.insert(key, val);
    }

    let alignment = kv
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32);

    let mut raw_tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = rd_string(&mut r)?;
        let n_dims = rd_u32(&mut r)? as usize;
        let mut gguf_dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            gguf_dims.push(rd_u64(&mut r)?);
        }
        let gtype = GgmlType(rd_u32(&mut r)?);
        let rel_offset = rd_u64(&mut r)?;
        // Reverse to standard row-major order (matching tinygrad gguf.py)
        let mut shape = gguf_dims;
        shape.reverse();
        let numel: u64 = shape.iter().copied().product::<u64>().max(1);
        let nbytes = gtype.nbytes_for_numel(numel)?;
        raw_tensors.push((name, shape, gtype, rel_offset, nbytes));
    }

    let header_end = r.stream_position().map_err(|e| e.to_string())?;
    let data_start = (header_end + alignment - 1) & !(alignment - 1);

    let tensors = raw_tensors
        .into_iter()
        .map(|(name, shape, ggml_type, rel_offset, nbytes)| GgufTensorInfo {
            name,
            shape,
            ggml_type,
            rel_offset,
            abs_file_offset: data_start + rel_offset,
            nbytes,
            shard_index,
            shard_path: path.to_path_buf(),
        })
        .collect();

    Ok(ParsedShard { version, kv, tensors })
}

fn discover_split_shards(first_path: &Path, split_count: usize) -> Result<Vec<PathBuf>, String> {
    if split_count <= 1 {
        return Ok(vec![first_path.to_path_buf()]);
    }
    let fname = first_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "invalid GGUF filename".to_string())?;
    let parent = first_path.parent().unwrap_or_else(|| Path::new("."));

    // Pattern: <prefix>-00001-of-00002.gguf
    let marker = format!("-00001-of-{:05}.gguf", split_count);
    let prefix = fname
        .strip_suffix(&marker)
        .ok_or_else(|| format!("expected split filename ending with '{}', got '{}'", marker, fname))?;

    let mut out = Vec::with_capacity(split_count);
    for idx in 1..=split_count {
        let p = parent.join(format!("{}-{:05}-of-{:05}.gguf", prefix, idx, split_count));
        if !p.exists() {
            return Err(format!("missing split GGUF shard {:?}", p));
        }
        out.push(p);
    }
    Ok(out)
}

impl GgufModel {
    /// Parse a single or multi-part split GGUF v3 file (headers & tensor directory only — fast, ~10 MB read!).
    pub fn open(path: &Path) -> Result<Self, String> {
        let s0 = parse_single_shard(path, 0)?;
        let split_count = s0
            .kv
            .get("split.count")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let shards = discover_split_shards(path, split_count)?;

        let mut kv = s0.kv;
        let mut tensors = BTreeMap::new();
        for t in s0.tensors {
            tensors.insert(t.name.clone(), t);
        }

        for (idx, sp) in shards.iter().enumerate().skip(1) {
            let si = parse_single_shard(sp, idx)?;
            for (k, v) in si.kv {
                kv.entry(k).or_insert(v);
            }
            for t in si.tensors {
                tensors.insert(t.name.clone(), t);
            }
        }

        Ok(Self {
            version: s0.version,
            shards,
            kv,
            tensors,
        })
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.nbytes).sum()
    }

    pub fn arch(&self) -> &str {
        self.kv
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
    }
}
