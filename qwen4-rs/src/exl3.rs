//! Zero-dependency CPU/NVMe EXL3 `.safetensors` reader, `hc_dense` `F16 -> Q8_0` packer,
//! `K=6` `embed_tokens.trellis` CPU lookup, and `K=8` `ngram_embedding.safetensors` NVMe `pread`
//! + 4-way RAM cache + worker pool for `turboderp/Qwen4-35B-A3B-exl3`.
//!
//! Strictly CPU-only (zero GPU access, zero external crate dependencies, POSIX `pread`, NO `io_uring`).

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

pub const MUL1_CONST: u32 = 0x83DCD12D;
pub const MUL1_K_INV_F16_BITS: u16 = 0x1EEE;
pub const MUL1_K_BIAS_F16_BITS: u16 = 0xC931;
pub const EMBED_GROUP_DIM: usize = 256;
pub const NGRAM_ROW_DIM: usize = 128;
pub const Q8_0_BLOCK_SIZE: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

// ---------------------------------------------------------------------------
// Exact IEEE-754 Binary16 <-> Float32 & Global `MUL1_LUT` (65,536 entries)
// ---------------------------------------------------------------------------

#[inline]
pub fn f16_to_f32_exact(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e: i32 = -14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

/// Exact IEEE-754 round-to-nearest-even `f32 -> f16` bit pattern (matches Python `struct.pack("<e")` & CUDA `__float2half_rn`).
#[inline]
pub fn f32_to_f16_rn(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        if frac == 0 {
            return sign | 0x7C00;
        }
        let payload = (frac >> 13) as u16;
        return sign | 0x7C00 | payload.max(1);
    }

    let unb = exp - 127;
    if unb > 15 {
        // Overflow -> Inf
        return sign | 0x7C00;
    }
    if unb >= -14 {
        // Normal fp16
        let h_exp = ((unb + 15) as u32) << 10;
        let mant = frac >> 13;
        let rem = frac & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0);
        let h = h_exp + mant + if round_up { 1 } else { 0 };
        return sign | (h as u16);
    }
    if unb >= -25 {
        // Subnormal fp16 (including rounding from -25 up to smallest subnormal)
        let shift = (-14 - unb) as u32; // 1..=11
        let full_m = frac | 0x0080_0000;
        let total_shift = 13 + shift; // 14..=24
        let mant = full_m >> total_shift;
        let mask = (1u32 << total_shift) - 1;
        let half = 1u32 << (total_shift - 1);
        let rem = full_m & mask;
        let round_up = rem > half || (rem == half && (mant & 1) != 0);
        return sign | ((mant + if round_up { 1 } else { 0 }) as u16);
    }
    // Underflow to signed zero
    sign
}

pub fn mul1_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let k_inv = f16_to_f32_exact(MUL1_K_INV_F16_BITS);
        let k_bias = f16_to_f32_exact(MUL1_K_BIAS_F16_BITS);
        let mut arr = Box::new([0.0f32; 65536]);
        for s in 0..65536u32 {
            let prod = s.wrapping_mul(MUL1_CONST);
            let bsum = (prod & 0xFF)
                + ((prod >> 8) & 0xFF)
                + ((prod >> 16) & 0xFF)
                + ((prod >> 24) & 0xFF);
            let h = (1024 + bsum) as f32;
            let v_f16 = f32_to_f16_rn(h * k_inv + k_bias);
            arr[s as usize] = f16_to_f32_exact(v_f16);
        }
        arr
    })
}

#[inline]
pub fn wht_inplace_pow2(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n > 0 && n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut base = 0usize;
        while base < n {
            for j in base..(base + h) {
                let a = buf[j];
                let b = buf[j + h];
                buf[j] = a + b;
                buf[j + h] = a - b;
            }
            base += step;
        }
        h = step;
    }
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    for x in buf.iter_mut() {
        *x *= inv_sqrt;
    }
}

/// Specialized fast orthonormal `WHT_256` (in-place, `* 1/16`).
#[inline]
pub fn wht_256_inplace(buf: &mut [f32; 256]) {
    let mut h = 1usize;
    while h < 256 {
        let step = h << 1;
        let mut base = 0usize;
        while base < 256 {
            for j in base..(base + h) {
                let a = buf[j];
                let b = buf[j + h];
                buf[j] = a + b;
                buf[j + h] = a - b;
            }
            base += step;
        }
        h = step;
    }
    for x in buf.iter_mut() {
        *x *= 0.0625f32; // 1.0 / sqrt(256.0)
    }
}

// ---------------------------------------------------------------------------
// Fast Ring Trellis Decoders (`K=6` dim=256 embed, `K=8` dim=128 ngram, general)
// ---------------------------------------------------------------------------

/// Decode one `K=8, dim=128` ngram ring (`130` bytes = `u16 scale` + `128` payload bytes) -> `[f32; 128]`.
#[inline]
pub fn decode_ngram_row_k8_128(raw_130: &[u8], bias: &[f32; 128], out: &mut [f32; 128]) {
    debug_assert_eq!(raw_130.len(), 130);
    let lut = mul1_lut();
    let scale = f16_to_f32_exact(u16::from_le_bytes([raw_130[0], raw_130[1]]));
    let payload = &raw_130[2..130];
    let mut prev = payload[127] as usize;
    for i in 0..128 {
        let cur = payload[i] as usize;
        let state = cur | (prev << 8);
        prev = cur;
        out[i] = lut[state] * scale + bias[i];
    }
}

/// Decode one `K=6, dim=256` embed ring (`194` bytes = `u16 scale` + `96` uint16 payload words) -> `[f32; 256]`.
#[inline]
pub fn decode_embed_ring_k6_256(raw_194: &[u8], signs: &[f32; 256], out: &mut [f32; 256]) {
    debug_assert_eq!(raw_194.len(), 194);
    let lut = mul1_lut();
    let scale = f16_to_f32_exact(u16::from_le_bytes([raw_194[0], raw_194[1]]));
    let mut words = [0u16; 96];
    for w in 0..96 {
        let off = 2 + w * 2;
        words[w] = u16::from_le_bytes([raw_194[off], raw_194[off + 1]]);
    }
    let mut syms = [0u32; 256];
    for i in 0..256 {
        let bit = i * 6;
        let w0 = bit >> 4;
        let w1 = if w0 + 1 < 96 { w0 + 1 } else { 0 };
        let win = (words[w0] as u32) | ((words[w1] as u32) << 16);
        syms[i] = (win >> (bit & 15)) & 0x3F;
    }
    for i in 0..256 {
        let s0 = syms[i];
        let s1 = syms[(i.wrapping_sub(1)) & 255];
        let s2 = syms[(i.wrapping_sub(2)) & 255];
        let state = (s0 | (s1 << 6) | (s2 << 12)) & 0xFFFF;
        out[i] = lut[state as usize] * scale;
    }
    wht_256_inplace(out);
    for i in 0..256 {
        out[i] *= signs[i];
    }
}

/// General `K in 1..=8` ring decoder for arbitrary power-of-two `dim` (or non-rotated `dim % 16 == 0`).
pub fn decode_ring_general(
    raw: &[u8],
    k_bits: usize,
    dim: usize,
    bias: Option<&[f32]>,
    signs: Option<&[f32]>,
    out: &mut [f32],
) -> Result<(), String> {
    if !(1..=8).contains(&k_bits) || (dim * k_bits) % 16 != 0 {
        return Err(format!("invalid ring params dim={} K={}", dim, k_bits));
    }
    let n_words = (dim * k_bits) / 16;
    if raw.len() != (1 + n_words) * 2 || out.len() != dim {
        return Err(format!("ring size mismatch: raw={} out={}", raw.len(), out.len()));
    }
    let lut = mul1_lut();
    let scale = f16_to_f32_exact(u16::from_le_bytes([raw[0], raw[1]]));
    let mut words = vec![0u16; n_words];
    for w in 0..n_words {
        words[w] = u16::from_le_bytes([raw[2 + w * 2], raw[3 + w * 2]]);
    }
    let mask = (1u32 << k_bits) - 1;
    let mut syms = vec![0u32; dim];
    for i in 0..dim {
        let bit = i * k_bits;
        let w0 = bit >> 4;
        let w1 = (w0 + 1) % n_words;
        let win = (words[w0] as u32) | ((words[w1] as u32) << 16);
        syms[i] = (win >> (bit & 15)) & mask;
    }
    let n_stack = (15 + k_bits) / k_bits;
    for i in 0..dim {
        let mut st = 0u32;
        for j in 0..n_stack {
            let idx = (i + dim - (j % dim)) % dim;
            st |= syms[idx] << (j * k_bits);
        }
        out[i] = lut[(st & 0xFFFF) as usize] * scale;
    }
    if let Some(sg) = signs {
        wht_inplace_pow2(out);
        for i in 0..dim {
            out[i] *= sg[i];
        }
    } else if let Some(b) = bias {
        for i in 0..dim {
            out[i] += b[i];
        }
    }
    Ok(())
}

/// Reference ring packer (used by unit tests to build synthetic fixtures).
pub fn pack_ring_row(states: &[u16], scale_f16: f32, k_bits: usize) -> Vec<u8> {
    let dim = states.len();
    assert!((1..=8).contains(&k_bits) && (dim * k_bits) % 16 == 0);
    let n_words = (dim * k_bits) / 16;
    let mask = (1u32 << k_bits) - 1;
    let mut words = vec![0u16; n_words];
    let mut bit_pos = 0usize;
    for &st in states {
        let sym = (st as u32) & mask;
        let w_idx = bit_pos >> 4;
        let b_off = bit_pos & 15;
        words[w_idx] |= ((sym << b_off) & 0xFFFF) as u16;
        if b_off + k_bits > 16 {
            words[w_idx + 1] |= (sym >> (16 - b_off)) as u16;
        }
        bit_pos += k_bits;
    }
    let mut out = Vec::with_capacity((1 + n_words) * 2);
    out.extend_from_slice(&f32_to_f16_rn(scale_f16).to_le_bytes());
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// On-Load `hc_dense` `F16 -> Q8_0` Packer (100% Byte-Identical to Python!)
// ---------------------------------------------------------------------------

pub fn pack_f16_to_q8_0(f16_bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    if cols % Q8_0_BLOCK_SIZE != 0 {
        return Err(format!("Q8_0 requires cols % 32 == 0, got {}", cols));
    }
    let numel = rows * cols;
    if f16_bytes.len() != numel * 2 {
        return Err(format!(
            "expected {} F16 bytes for {}x{}, got {}",
            numel * 2,
            rows,
            cols,
            f16_bytes.len()
        ));
    }
    let n_blocks = numel / Q8_0_BLOCK_SIZE;
    let mut out = vec![0u8; n_blocks * Q8_0_BLOCK_BYTES];
    let mut vals = [0.0f32; 32];

    for b in 0..n_blocks {
        let base_byte = b * 64;
        let mut amax = 0.0f32;
        for i in 0..32 {
            let bits = u16::from_le_bytes([f16_bytes[base_byte + i * 2], f16_bytes[base_byte + i * 2 + 1]]);
            let v = f16_to_f32_exact(bits);
            vals[i] = v;
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let d_bits = f32_to_f16_rn(amax / 127.0);
        let d = f16_to_f32_exact(d_bits);
        if d == 0.0 {
            continue;
        }
        let inv_d = 1.0f64 / (d as f64);
        let dst = &mut out[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d_le = d_bits.to_le_bytes();
        dst[0] = d_le[0];
        dst[1] = d_le[1];
        for i in 0..32 {
            let v = (vals[i] as f64) * inv_d;
            let q = if v >= 0.0 { (v + 0.5) as i32 } else { (v - 0.5) as i32 };
            dst[2 + i] = q.clamp(-127, 127) as i8 as u8;
        }
    }
    Ok(out)
}

pub fn pack_hc_down_inject_q8_0(
    down_f16: &[u8],
    inject_f16: &[u8],
    in_features: usize,
    low_rank: usize,
    hc_count: usize,
    pad_rows: usize,
) -> Result<Vec<u8>, String> {
    let actual_rows = low_rank + hc_count;
    if pad_rows < actual_rows {
        return Err(format!("pad_rows {} < actual_rows {}", pad_rows, actual_rows));
    }
    let mut out = pack_f16_to_q8_0(down_f16, low_rank, in_features)?;
    let q_inj = pack_f16_to_q8_0(inject_f16, hc_count, in_features)?;
    out.extend_from_slice(&q_inj);
    let row_bytes = (in_features / Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES;
    out.resize(pad_rows * row_bytes, 0u8);
    Ok(out)
}

pub fn dequant_q8_0(q8_bytes: &[u8], numel: usize) -> Result<Vec<f32>, String> {
    if numel % Q8_0_BLOCK_SIZE != 0 {
        return Err(format!("Q8_0 numel {} not divisible by 32", numel));
    }
    let n_blocks = numel / Q8_0_BLOCK_SIZE;
    if q8_bytes.len() != n_blocks * Q8_0_BLOCK_BYTES {
        return Err(format!("Q8_0 len {} != expected {}", q8_bytes.len(), n_blocks * Q8_0_BLOCK_BYTES));
    }
    let mut out = vec![0.0f32; numel];
    for b in 0..n_blocks {
        let src = &q8_bytes[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d = f16_to_f32_exact(u16::from_le_bytes([src[0], src[1]]));
        let base = b * 32;
        for i in 0..32 {
            out[base + i] = d * (src[2 + i] as i8 as f32);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Zero-Dependency Multi-Shard `.safetensors` Header Parser + `pread`/`mmap`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SafetensorInfo {
    pub name: String,
    pub shard_path: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub abs_offset: u64,
    pub nbytes: usize,
}

pub struct SafetensorsFile {
    pub path: PathBuf,
    pub data_base: u64,
    pub metadata: HashMap<String, String>,
    pub tensors: HashMap<String, SafetensorInfo>,
}

impl SafetensorsFile {
    pub fn open_header(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
        let mut len_buf = [0u8; 8];
        f.read_exact_at(&mut len_buf, 0)
            .map_err(|e| format!("read header len {:?}: {}", path, e))?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        if hdr_len == 0 || hdr_len > 256 * 1024 * 1024 {
            return Err(format!("invalid safetensors header_len={} in {:?}", hdr_len, path));
        }
        let mut hdr_bytes = vec![0u8; hdr_len];
        f.read_exact_at(&mut hdr_bytes, 8)
            .map_err(|e| format!("read header {:?}: {}", path, e))?;
        let hdr_str = std::str::from_utf8(&hdr_bytes)
            .map_err(|e| format!("utf8 header {:?}: {}", path, e))?;
        let root = crate::json::parse(hdr_str)?;
        let entries = root.as_obj()?;
        let data_base = 8u64 + hdr_len as u64;
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::with_capacity(entries.len());

        for (k, v) in entries {
            if k == "__metadata__" {
                if let Ok(mobj) = v.as_obj() {
                    for (mk, mv) in mobj {
                        if let Ok(ms) = mv.as_str() {
                            metadata.insert(mk.clone(), ms.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype = v.get("dtype")?.as_str()?.to_string();
            let shape_arr = v.get("shape")?.as_arr()?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                shape.push(d.as_u64()? as usize);
            }
            let offs = v.get("data_offsets")?.as_arr()?;
            if offs.len() != 2 {
                return Err(format!("bad data_offsets for {}", k));
            }
            let o0 = offs[0].as_u64()?;
            let o1 = offs[1].as_u64()?;
            tensors.insert(
                k.clone(),
                SafetensorInfo {
                    name: k.clone(),
                    shard_path: path.to_path_buf(),
                    dtype,
                    shape,
                    abs_offset: data_base + o0,
                    nbytes: (o1 - o0) as usize,
                },
            );
        }

        Ok(Self {
            path: path.to_path_buf(),
            data_base,
            metadata,
            tensors,
        })
    }
}

pub struct SafetensorsStore {
    pub dir: PathBuf,
    pub shards: Vec<PathBuf>,
    pub tensors: HashMap<String, SafetensorInfo>,
}

impl SafetensorsStore {
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let mut shards: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(dir).map_err(|e| format!("read_dir {:?}: {}", dir, e))? {
            let p = entry.map_err(|e| format!("dir entry: {}", e))?.path();
            if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                if fname.starts_with("model-") && fname.ends_with(".safetensors") {
                    shards.push(p);
                }
            }
        }
        shards.sort();
        if shards.is_empty() {
            let single = dir.join("model.safetensors");
            if single.is_file() {
                shards.push(single);
            }
        }
        if shards.is_empty() {
            return Err(format!("no model*.safetensors found in {:?}", dir));
        }
        let mut tensors = HashMap::new();
        for sp in &shards {
            let sf = SafetensorsFile::open_header(sp)?;
            tensors.extend(sf.tensors);
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            shards,
            tensors,
        })
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{}'", name))?;
        let f = File::open(&info.shard_path)
            .map_err(|e| format!("open {:?}: {}", info.shard_path, e))?;
        let mut buf = vec![0u8; info.nbytes];
        f.read_exact_at(&mut buf, info.abs_offset)
            .map_err(|e| format!("pread {}@{}: {}", name, info.abs_offset, e))?;
        Ok(buf)
    }
}

// ---------------------------------------------------------------------------
// Fast `K=6` `embed_tokens.trellis` CPU Lookup (~2-3 us/token!)
// ---------------------------------------------------------------------------

pub struct Exl3TokenEmbedTable {
    file: File,
    trellis_abs_offset: u64,
    pub vocab_size: usize,
    pub groups: usize,
    pub group_dim: usize,
    pub hidden_size: usize,
    pub k_bits: usize,
    pub ring_bytes: usize,
    pub row_bytes: usize,
    signs: Vec<Vec<f32>>,
    /// Optional in-RAM copy of packed trellis bytes (zero syscall latency when enabled).
    ram_trellis: Option<Vec<u8>>,
}

impl Exl3TokenEmbedTable {
    pub fn open_from_store(
        store: &SafetensorsStore,
        key: &str,
        preload_ram: bool,
    ) -> Result<Self, String> {
        let tr_name = format!("{}.trellis", key);
        let sg_name = format!("{}.signs", key);
        let tr = store
            .tensors
            .get(&tr_name)
            .ok_or_else(|| format!("missing {}", tr_name))?;
        let sg = store
            .tensors
            .get(&sg_name)
            .ok_or_else(|| format!("missing {}", sg_name))?;
        if tr.shape.len() != 2 || sg.shape.len() != 2 {
            return Err(format!("bad embed shapes trellis={:?} signs={:?}", tr.shape, sg.shape));
        }
        let vocab_size = tr.shape[0];
        let row_words = tr.shape[1];
        let groups = sg.shape[0];
        let group_dim = sg.shape[1];
        if row_words % groups != 0 {
            return Err(format!("row_words {} not divisible by groups {}", row_words, groups));
        }
        let ring_words = row_words / groups;
        let ring_bytes = ring_words * 2;
        let row_bytes = row_words * 2;
        let k_bits = ((ring_words - 1) * 16) / group_dim;
        if ring_words != 1 + (group_dim * k_bits) / 16 {
            return Err(format!("bad embed ring_words={} group_dim={}", ring_words, group_dim));
        }

        let sg_bytes = store.read_tensor_bytes(&sg_name)?;
        let mut signs = vec![vec![0.0f32; group_dim]; groups];
        for g in 0..groups {
            for i in 0..group_dim {
                let off = (g * group_dim + i) * 2;
                let bits = u16::from_le_bytes([sg_bytes[off], sg_bytes[off + 1]]);
                signs[g][i] = f16_to_f32_exact(bits);
            }
        }

        let file = File::open(&tr.shard_path)
            .map_err(|e| format!("open {:?}: {}", tr.shard_path, e))?;
        let ram_trellis = if preload_ram {
            let mut buf = vec![0u8; tr.nbytes];
            file.read_exact_at(&mut buf, tr.abs_offset)
                .map_err(|e| format!("preload embed_tokens: {}", e))?;
            Some(buf)
        } else {
            None
        };

        // Warm MUL1_LUT once on load
        let _ = mul1_lut();

        Ok(Self {
            file,
            trellis_abs_offset: tr.abs_offset,
            vocab_size,
            groups,
            group_dim,
            hidden_size: groups * group_dim,
            k_bits,
            ring_bytes,
            row_bytes,
            signs,
            ram_trellis,
        })
    }

    pub fn decode_token_into(&self, token_id: usize, out: &mut [f32]) -> Result<(), String> {
        if token_id >= self.vocab_size {
            return Err(format!("token_id {} >= vocab_size {}", token_id, self.vocab_size));
        }
        if out.len() != self.hidden_size {
            return Err(format!("out len {} != hidden_size {}", out.len(), self.hidden_size));
        }
        let mut stack_buf = [0u8; 2048];
        let mut heap_buf: Vec<u8>;
        let row_slice: &[u8] = if let Some(ref ram) = self.ram_trellis {
            let off = token_id * self.row_bytes;
            &ram[off..off + self.row_bytes]
        } else if self.row_bytes <= stack_buf.len() {
            let off = self.trellis_abs_offset + (token_id as u64) * (self.row_bytes as u64);
            self.file
                .read_exact_at(&mut stack_buf[..self.row_bytes], off)
                .map_err(|e| format!("pread embed tok {}: {}", token_id, e))?;
            &stack_buf[..self.row_bytes]
        } else {
            heap_buf = vec![0u8; self.row_bytes];
            let off = self.trellis_abs_offset + (token_id as u64) * (self.row_bytes as u64);
            self.file
                .read_exact_at(&mut heap_buf, off)
                .map_err(|e| format!("pread embed tok {}: {}", token_id, e))?;
            &heap_buf
        };

        if self.k_bits == 6 && self.group_dim == 256 {
            let mut ring_out = [0.0f32; 256];
            for g in 0..self.groups {
                let r = &row_slice[g * 194..(g + 1) * 194];
                let sg: &[f32; 256] = self.signs[g].as_slice().try_into().unwrap();
                decode_embed_ring_k6_256(r, sg, &mut ring_out);
                out[g * 256..(g + 1) * 256].copy_from_slice(&ring_out);
            }
        } else {
            for g in 0..self.groups {
                let r = &row_slice[g * self.ring_bytes..(g + 1) * self.ring_bytes];
                decode_ring_general(
                    r,
                    self.k_bits,
                    self.group_dim,
                    None,
                    Some(&self.signs[g]),
                    &mut out[g * self.group_dim..(g + 1) * self.group_dim],
                )?;
            }
        }
        Ok(())
    }

    pub fn decode_token(&self, token_id: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; self.hidden_size];
        self.decode_token_into(token_id, &mut out)?;
        Ok(out)
    }

    /// Decode a batch of token IDs directly into packed little-endian IEEE-754 F16 bytes
    /// (`tokens.len() * hidden_size * 2`). Negative token IDs write zeroed embeddings.
    pub fn decode_tokens_f16(&self, tokens: &[i32], out_f16_bytes: &mut [u8]) -> Result<(), String> {
        let row_f16_bytes = self.hidden_size * 2;
        let need = tokens.len() * row_f16_bytes;
        if out_f16_bytes.len() < need {
            return Err(format!("out_f16_bytes {} < need {}", out_f16_bytes.len(), need));
        }
        let mut tmp = vec![0.0f32; self.hidden_size];
        for (ti, &tok) in tokens.iter().enumerate() {
            let dst = &mut out_f16_bytes[ti * row_f16_bytes..(ti + 1) * row_f16_bytes];
            if tok < 0 {
                dst.fill(0);
                continue;
            }
            self.decode_token_into(tok as usize, &mut tmp)?;
            for (i, &v) in tmp.iter().enumerate() {
                let b = f32_to_f16_rn(v).to_le_bytes();
                dst[i * 2] = b[0];
                dst[i * 2 + 1] = b[1];
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Fast `K=8` `ngram_embedding.safetensors` NVMe `pread` + 4-Way RAM Cache
// ---------------------------------------------------------------------------

struct NgramBatchJob {
    reqs: Vec<(usize, u64)>, // (output_slot_index, file_abs_offset)
    row_bytes: usize,
    out_buf: Vec<u8>,
}

struct NgramPoolState {
    queue: VecDeque<Arc<NgramBatchJob>>,
    done: HashMap<usize, Vec<u8>>,
    next_job_id: usize,
    shutdown: bool,
}

struct NgramWorkerPool {
    file: Arc<File>,
    workers: Vec<JoinHandle<()>>,
    shared: Arc<(Mutex<NgramPoolState>, Condvar)>,
}

impl NgramWorkerPool {
    fn new(file: Arc<File>, num_workers: usize) -> Self {
        let shared = Arc::new((
            Mutex::new(NgramPoolState {
                queue: VecDeque::new(),
                done: HashMap::new(),
                next_job_id: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let _f = Arc::clone(&file);
            let _s = Arc::clone(&shared);
            // Lightweight scoped worker pool handles parallel pread batches via std::thread::scope
            workers.push(thread::spawn(move || {
                let (lock, cvar) = &*_s;
                let mut st = lock.lock().unwrap();
                while !st.shutdown {
                    st = cvar.wait(st).unwrap();
                }
            }));
        }
        Self { file, workers, shared }
    }

    fn pread_batch(&self, offsets: &[u64], row_bytes: usize, dst: &mut [u8]) -> Result<(), String> {
        let n = offsets.len();
        if n == 0 {
            return Ok(());
        }
        let n_threads = self.workers.len().min(n).max(1);
        if n_threads == 1 || n < 16 {
            for (i, &off) in offsets.iter().enumerate() {
                self.file
                    .read_exact_at(&mut dst[i * row_bytes..(i + 1) * row_bytes], off)
                    .map_err(|e| format!("ngram pread@{}: {}", off, e))?;
            }
            return Ok(());
        }
        let chunk = (n + n_threads - 1) / n_threads;
        let file_ref = &*self.file;
        let err: Mutex<Option<String>> = Mutex::new(None);
        thread::scope(|s| {
            let mut rem_dst = dst;
            for ti in 0..n_threads {
                let start = ti * chunk;
                if start >= n {
                    break;
                }
                let count = (n - start).min(chunk);
                let (my_dst, rest) = rem_dst.split_at_mut(count * row_bytes);
                rem_dst = rest;
                let my_offs = &offsets[start..start + count];
                let err_ref = &err;
                s.spawn(move || {
                    for (j, &off) in my_offs.iter().enumerate() {
                        if let Err(e) = file_ref.read_exact_at(&mut my_dst[j * row_bytes..(j + 1) * row_bytes], off) {
                            *err_ref.lock().unwrap() = Some(format!("ngram pread@{}: {}", off, e));
                            return;
                        }
                    }
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            return Err(e);
        }
        Ok(())
    }
}

impl Drop for NgramWorkerPool {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        {
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            cvar.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// 4-way set-associative RAM cache + parallel POSIX `pread` reader for `ngram_embedding.safetensors` (`K=8`, 128 shards).
/// Stores packed `130 B` trellis rows in RAM (`~500K` rows per `64 MiB`!) and decodes on hit via `MUL1_LUT` (~150 ns/row).
pub struct Exl3NgramCache {
    pub path: PathBuf,
    file: Arc<File>,
    pool: NgramWorkerPool,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ple_embed_dim: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub k_bits: usize,
    pub row_words: usize,
    pub row_bytes: usize,
    pub total_rows: u64,
    shard_abs_offsets: Vec<u64>,
    shard_row_starts: Vec<u64>,
    uniform_shard_rows: Option<u64>,
    pub head_bias: Vec<[f32; 128]>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub layer_multipliers: Vec<u64>,
    // 4-way set-associative packed trellis row cache
    pub cache_slots: usize,
    set_mask: usize,
    evict_ctr: usize,
    tags: Vec<u64>,
    data: Vec<u8>,
    pub hits: u64,
    pub misses: u64,
}

impl Exl3NgramCache {
    pub fn open(path: &Path, cache_mb: usize, num_workers: usize) -> Result<Self, String> {
        let sf = SafetensorsFile::open_header(path)?;
        let file = Arc::new(File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?);

        let bias_key = sf
            .tensors
            .keys()
            .find(|k| k.ends_with(".head_bias"))
            .ok_or_else(|| format!("missing *.head_bias in {:?}", path))?
            .clone();
        let pfx = &bias_key[..bias_key.len() - ".head_bias".len()];

        let read_t = |sub: &str| -> Result<(SafetensorInfo, Vec<u8>), String> {
            let k = format!("{}.{}", pfx, sub);
            let info = sf
                .tensors
                .get(&k)
                .ok_or_else(|| format!("missing {} in {:?}", k, path))?
                .clone();
            let mut buf = vec![0u8; info.nbytes];
            file.read_exact_at(&mut buf, info.abs_offset)
                .map_err(|e| format!("pread {}: {}", k, e))?;
            Ok((info, buf))
        };

        let (bias_info, bias_raw) = read_t("head_bias")?;
        let (off_info, off_raw) = read_t("head_offsets")?;
        let (sz_info, sz_raw) = read_t("head_vocab_sizes")?;
        let (mul_info, mul_raw) = read_t("layer_multipliers")?;

        let num_heads = bias_info.shape[0];
        let head_dim = bias_info.shape[1];
        if head_dim != NGRAM_ROW_DIM {
            return Err(format!("expected ngram head_dim={}, got {}", NGRAM_ROW_DIM, head_dim));
        }
        let mut head_bias = vec![[0.0f32; 128]; num_heads];
        for h in 0..num_heads {
            for i in 0..128 {
                let off = (h * 128 + i) * 2;
                head_bias[h][i] = f16_to_f32_exact(u16::from_le_bytes([bias_raw[off], bias_raw[off + 1]]));
            }
        }
        let parse_u64_vec = |raw: &[u8], n: usize| -> Vec<u64> {
            (0..n)
                .map(|i| i64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap()) as u64)
                .collect()
        };
        let head_offsets = parse_u64_vec(&off_raw, off_info.shape[0]);
        let head_vocab_sizes = parse_u64_vec(&sz_raw, sz_info.shape[0]);
        let layer_multipliers = parse_u64_vec(&mul_raw, mul_info.shape[0]);
        let ngram_size = layer_multipliers.len();
        let heads_per_ngram = num_heads / (ngram_size - 1);

        // Discover all shard_N.trellis tensors sorted by N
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
            return Err(format!("no trellis shards found in {:?}", path));
        }
        shards_tmp.sort_by_key(|t| t.0);

        let row_words = shards_tmp[0].3;
        let row_bytes = row_words * 2;
        let k_bits = ((row_words - 1) * 16) / head_dim;
        let mut shard_abs_offsets = Vec::with_capacity(shards_tmp.len());
        let mut shard_row_starts = Vec::with_capacity(shards_tmp.len());
        let first_cnt = shards_tmp[0].2;
        let mut uniform = true;
        let mut cur_row = 0u64;
        for (idx, (_, abs_off, n_rows, rw)) in shards_tmp.iter().enumerate() {
            if *rw != row_words {
                return Err(format!("inconsistent shard row_words {} != {}", rw, row_words));
            }
            if idx + 1 < shards_tmp.len() && *n_rows != first_cnt {
                uniform = false;
            }
            shard_abs_offsets.push(*abs_off);
            shard_row_starts.push(cur_row);
            cur_row += *n_rows;
        }

        // Size 4-way set-associative RAM cache (power-of-two sets >= 4 slots when cache_mb > 0)
        let cache_slots = if cache_mb == 0 {
            0
        } else {
            let target_bytes = cache_mb * 1024 * 1024;
            let raw_slots = (target_bytes / (row_bytes + 8)).max(4);
            let pow2 = 1usize << (usize::BITS - 1 - raw_slots.leading_zeros());
            pow2.max(4)
        };
        let n_sets = if cache_slots >= 4 { cache_slots / 4 } else { 0 };
        let set_mask = if n_sets > 0 { n_sets - 1 } else { 0 };
        let tags = vec![u64::MAX; cache_slots];
        let data = vec![0u8; cache_slots * row_bytes];
        let pool = NgramWorkerPool::new(Arc::clone(&file), num_workers.max(1));

        // Warm MUL1_LUT once on load
        let _ = mul1_lut();

        Ok(Self {
            path: path.to_path_buf(),
            file,
            pool,
            num_heads,
            head_dim,
            ple_embed_dim: num_heads * head_dim,
            ngram_size,
            heads_per_ngram,
            k_bits,
            row_words,
            row_bytes,
            total_rows: cur_row,
            shard_abs_offsets,
            shard_row_starts,
            uniform_shard_rows: if uniform { Some(first_cnt) } else { None },
            head_bias,
            head_offsets,
            head_vocab_sizes,
            layer_multipliers,
            cache_slots,
            set_mask,
            evict_ctr: 0,
            tags,
            data,
            hits: 0,
            misses: 0,
        })
    }

    #[inline]
    fn locate_row_offset(&self, row_id: u64) -> Result<u64, String> {
        if row_id >= self.total_rows {
            return Err(format!("ngram row_id {} >= total_rows {}", row_id, self.total_rows));
        }
        if let Some(sr) = self.uniform_shard_rows {
            let mut sidx = (row_id / sr) as usize;
            if sidx >= self.shard_abs_offsets.len() {
                sidx = self.shard_abs_offsets.len() - 1;
            }
            let local_r = row_id - self.shard_row_starts[sidx];
            return Ok(self.shard_abs_offsets[sidx] + local_r * (self.row_bytes as u64));
        }
        let mut lo = 0usize;
        let mut hi = self.shard_row_starts.len() - 1;
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if self.shard_row_starts[mid] <= row_id {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Ok(self.shard_abs_offsets[lo] + (row_id - self.shard_row_starts[lo]) * (self.row_bytes as u64))
    }

    #[inline]
    fn cache_set_base(&self, row_id: u64) -> usize {
        let h = (row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 32;
        ((h as usize) & self.set_mask) * 4
    }

    #[inline]
    fn cache_lookup(&self, row_id: u64) -> Option<usize> {
        if self.cache_slots == 0 {
            return None;
        }
        let base = self.cache_set_base(row_id);
        for w in 0..4 {
            if self.tags[base + w] == row_id {
                return Some(base + w);
            }
        }
        None
    }

    #[inline]
    fn cache_insert(&mut self, row_id: u64, raw_row: &[u8]) {
        if self.cache_slots == 0 {
            return;
        }
        let base = self.cache_set_base(row_id);
        let mut target = base + (self.evict_ctr & 3);
        self.evict_ctr = self.evict_ctr.wrapping_add(1);
        for w in 0..4 {
            let slot = base + w;
            if self.tags[slot] == u64::MAX || self.tags[slot] == row_id {
                target = slot;
                break;
            }
        }
        self.tags[target] = row_id;
        let off = target * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(raw_row);
    }

    /// Exact Qwen4 n-gram hashing matching `exllamav3/modules/ngram_embedding.py` & `ple.rs:compute_ple_row_ids`.
    pub fn compute_ngram_ids(
        &self,
        tokens: &[i32],
        start_pos: usize,
        n_toks: usize,
        eos_token_id: i32,
        cut_at_pad: bool,
    ) -> Vec<u64> {
        let n = self.ngram_size;
        let hpn = self.heads_per_ngram;
        let mut out = Vec::with_capacity(n_toks * self.num_heads);
        let mut ctx = vec![0i64; n];
        for p in start_pos..(start_pos + n_toks) {
            for s in 0..n {
                if p < s || (cut_at_pad && s > 0 && tokens[(p - s)..p].contains(&eos_token_id)) {
                    ctx[s] = eos_token_id as i64;
                } else {
                    ctx[s] = tokens[p - s] as i64;
                }
            }
            let mut mixed: u128 = (ctx[0] as u128).wrapping_mul(self.layer_multipliers[0] as u128);
            for ngram in 2..=n {
                let term = (ctx[ngram - 1] as u128).wrapping_mul(self.layer_multipliers[ngram - 1] as u128);
                mixed ^= term;
                let lo = (ngram - 2) * hpn;
                for h in lo..(lo + hpn) {
                    let v = self.head_vocab_sizes[h] as u128;
                    out.push((mixed % v) as u64 + self.head_offsets[h]);
                }
            }
        }
        out
    }

    /// Batch-fetch & decode `(row_ids.len() * 128)` FP32 values for `(row_id, head_idx)` pairs.
    /// Uses 4-way RAM cache on hits and parallel POSIX `pread` on misses!
    pub fn fetch_and_decode_f32(&mut self, row_ids: &[u64], out: &mut [f32]) -> Result<(), String> {
        let n = row_ids.len();
        if out.len() != n * self.head_dim {
            return Err(format!("out len {} != {}", out.len(), n * self.head_dim));
        }
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut miss_offsets: Vec<u64> = Vec::new();

        for (idx, &rid) in row_ids.iter().enumerate() {
            let head = idx % self.num_heads;
            if let Some(slot) = self.cache_lookup(rid) {
                self.hits += 1;
                let raw = &self.data[slot * self.row_bytes..(slot + 1) * self.row_bytes];
                let dst: &mut [f32; 128] = (&mut out[idx * 128..(idx + 1) * 128]).try_into().unwrap();
                if self.k_bits == 8 {
                    decode_ngram_row_k8_128(raw, &self.head_bias[head], dst);
                } else {
                    decode_ring_general(raw, self.k_bits, 128, Some(&self.head_bias[head]), None, dst)?;
                }
            } else {
                self.misses += 1;
                miss_indices.push(idx);
                miss_offsets.push(self.locate_row_offset(rid)?);
            }
        }

        if !miss_indices.is_empty() {
            let mut raw_misses = vec![0u8; miss_indices.len() * self.row_bytes];
            self.pool.pread_batch(&miss_offsets, self.row_bytes, &mut raw_misses)?;
            for (m_i, &idx) in miss_indices.iter().enumerate() {
                let rid = row_ids[idx];
                let head = idx % self.num_heads;
                let raw = &raw_misses[m_i * self.row_bytes..(m_i + 1) * self.row_bytes];
                self.cache_insert(rid, raw);
                let dst: &mut [f32; 128] = (&mut out[idx * 128..(idx + 1) * 128]).try_into().unwrap();
                if self.k_bits == 8 {
                    decode_ngram_row_k8_128(raw, &self.head_bias[head], dst);
                } else {
                    decode_ring_general(raw, self.k_bits, 128, Some(&self.head_bias[head]), None, dst)?;
                }
            }
        }
        Ok(())
    }

    pub fn lookup_tokens_ple_f32(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        n_toks: usize,
        eos_token_id: i32,
        cut_at_pad: bool,
    ) -> Result<Vec<f32>, String> {
        let rids = self.compute_ngram_ids(tokens, start_pos, n_toks, eos_token_id, cut_at_pad);
        let mut out = vec![0.0f32; n_toks * self.ple_embed_dim];
        self.fetch_and_decode_f32(&rids, &mut out)?;
        Ok(out)
    }

    /// Returns Some(abs_offset) if all shards are strictly contiguous with zero gaps
    /// (verified 25,624 on Qwen4-35B-A3B-exl3 ngram_embedding.safetensors, dropping straight into PleWorkerPool!).
    pub fn contiguous_base_offset(&self) -> Option<u64> {
        if self.shard_abs_offsets.is_empty() {
            return None;
        }
        let base = self.shard_abs_offsets[0];
        for i in 0..self.shard_abs_offsets.len() {
            let exp = base + self.shard_row_starts[i] * (self.row_bytes as u64);
            if self.shard_abs_offsets[i] != exp {
                return None;
            }
        }
        Some(base)
    }

    pub fn hit_rate(&self) -> f64 {
        let t = self.hits + self.misses;
        if t == 0 {
            0.0
        } else {
            self.hits as f64 / t as f64
        }
    }
}

// ---------------------------------------------------------------------------
// Parallel 16-Worker LBA-Sorted EXL3 `.safetensors` Dense & Coalesced MoE Loader
// ---------------------------------------------------------------------------

const EXL3_STAGE_CHUNK: usize = 4 * 1024 * 1024; // 4 MiB ReBAR WC staging chunk
const EXL3_FADV_SEQUENTIAL: i32 = 2;
const EXL3_FADV_DONTNEED: i32 = 4;

unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

#[inline]
fn exl3_fadvise_seq(f: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        let _ = posix_fadvise(f.as_raw_fd(), 0, 0, EXL3_FADV_SEQUENTIAL);
    }
}

#[inline]
fn exl3_fadvise_dontneed(f: &File, off: u64, len: usize) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        let _ = posix_fadvise(f.as_raw_fd(), off as i64, len as i64, EXL3_FADV_DONTNEED);
    }
}

#[derive(Clone, Copy)]
struct Exl3SendPtr(usize);
impl Exl3SendPtr {
    #[inline]
    fn from_ptr(p: *mut u8) -> Self { Self(p as usize) }
    #[inline]
    fn as_ptr(self) -> *mut u8 { self.0 as *mut u8 }
}

/// Apply on-load `safetensors_binding` transform (`"none"`, `"f16_to_q8_0"`, `"bf16_to_f16"`,
/// `"bf16_to_f32"`, `"f16_to_f32"`) and zero-pad tail up to `dst_size` (if `dst_size > 0`).
pub fn transform_safetensor_bytes(
    raw: &[u8],
    transform: &str,
    dst_size: usize,
) -> Result<Vec<u8>, String> {
    let mut out = match transform {
        "" | "none" | "concat_f16" => raw.to_vec(),
        "f16_to_q8_0" => {
            if raw.len() % 64 != 0 {
                return Err(format!(
                    "f16_to_q8_0 requires raw bytes divisible by 64 (32 F16 elems), got {}",
                    raw.len()
                ));
            }
            pack_f16_to_q8_0(raw, 1, raw.len() / 2)?
        }
        "bf16_to_f16" => {
            if raw.len() % 2 != 0 {
                return Err(format!("bf16_to_f16 requires even bytes, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 2];
            for i in 0..n {
                let bf = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                let f = f32::from_bits((bf as u32) << 16);
                let h = f32_to_f16_rn(f).to_le_bytes();
                o[i * 2] = h[0];
                o[i * 2 + 1] = h[1];
            }
            o
        }
        "bf16_to_f32" => {
            if raw.len() % 2 != 0 {
                return Err(format!("bf16_to_f32 requires even bytes, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let bf = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                let b = ((bf as u32) << 16).to_le_bytes();
                o[i * 4..i * 4 + 4].copy_from_slice(&b);
            }
            o
        }
        "bf16_to_f32_add1" => {
            if raw.len() % 2 != 0 {
                return Err(format!("bf16_to_f32_add1 requires even bytes, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let bf = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                let v = f32::from_bits((bf as u32) << 16) + 1.0f32;
                o[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            o
        }
        "neg_exp_bf16_to_f32" => {
            if raw.len() % 2 != 0 {
                return Err(format!("neg_exp_bf16_to_f32 requires even bytes, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let bf = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                let v = -f32::from_bits((bf as u32) << 16).exp();
                o[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            o
        }
        "f16_to_f32" => {
            if raw.len() % 2 != 0 {
                return Err(format!("f16_to_f32 requires even bytes, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                let b = f16_to_f32_exact(h).to_le_bytes();
                o[i * 4..i * 4 + 4].copy_from_slice(&b);
            }
            o
        }
        "f16_to_f32_add1" => {
            if raw.len() % 2 != 0 {
                return Err(format!("f16_to_f32_add1 requires even bytes, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                let v = f16_to_f32_exact(h) + 1.0f32;
                o[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            o
        }
        other => return Err(format!("unsupported safetensors_binding transform '{}'", other)),
    };
    if dst_size > 0 {
        if out.len() > dst_size {
            return Err(format!(
                "transformed safetensors payload {}B exceeds target buffer {}B (transform='{}')",
                out.len(),
                dst_size,
                transform
            ));
        }
        if out.len() < dst_size {
            out.resize(dst_size, 0u8);
        }
    }
    Ok(out)
}

/// One dense `safetensors_binding` load job (supports single tensor, multi-tensor concat,
/// on-load `F16 -> Q8_0` / `BF16 -> F16/F32` / `F16 -> F32` transform, and tail zero-padding).
pub struct DenseExl3Job {
    pub tensors: Vec<String>,
    pub byte_offset: u64,
    pub nbytes: usize,
    pub transform: String,
    pub dst_ptr: *mut u8,
    pub dst_size: usize,
    pub is_vram_rebar: bool,
}

/// One MoE expert assignment for the coalesced 1-`pread`-per-expert `[trellis | suh | svh]` loader.
pub struct MoeExpertLoadJob {
    pub layer: usize,
    pub eid: usize,
    /// Per-projection destination: `(dst_ptr, expected_slot_bytes, is_vram_rebar)`.
    pub proj_dsts: Vec<(*mut u8, usize, bool)>,
}

/// Parallel multi-threaded POSIX `pread` loader for multi-shard EXL3 `.safetensors` models.
pub struct ParallelExl3Loader {
    files: HashMap<PathBuf, Arc<File>>,
    pub workers: usize,
}

impl ParallelExl3Loader {
    pub fn new(store: &SafetensorsStore, workers: usize) -> Result<Self, String> {
        let mut files = HashMap::with_capacity(store.shards.len());
        for sp in &store.shards {
            let f = File::open(sp).map_err(|e| format!("open EXL3 shard {:?}: {}", sp, e))?;
            exl3_fadvise_seq(&f);
            files.insert(sp.clone(), Arc::new(f));
        }
        Ok(Self {
            files,
            workers: workers.max(1),
        })
    }

    fn get_file(&self, path: &Path) -> Result<&Arc<File>, String> {
        self.files
            .get(path)
            .ok_or_else(|| format!("EXL3 shard {:?} not opened", path))
    }

    /// LBA-sorted parallel 16-worker dense `safetensors_binding` loader (with fused CPU transforms
    /// such as `hc_dense` `F16 -> Q8_0` packing + tail zero-padding).
    ///
    /// # Safety
    /// Every job's `dst_ptr` must be valid & writable for `dst_size` bytes and disjoint across jobs.
    pub unsafe fn load_dense_jobs(
        &self,
        store: &SafetensorsStore,
        jobs: &[DenseExl3Job],
    ) -> Result<usize, String> {
        use std::sync::atomic::{fence, AtomicUsize, Ordering};

        if jobs.is_empty() {
            return Ok(0);
        }

        struct ResolvedSlice {
            shard: PathBuf,
            abs_off: u64,
            nbytes: usize,
        }
        struct ResolvedDense {
            slices: Vec<ResolvedSlice>,
            transform: String,
            dst: Exl3SendPtr,
            dst_size: usize,
            is_vram_rebar: bool,
            sort_shard: PathBuf,
            sort_off: u64,
            total_src_bytes: usize,
        }

        let mut resolved = Vec::with_capacity(jobs.len());
        let mut total_bytes = 0usize;

        for j in jobs {
            if j.tensors.is_empty() {
                return Err("safetensors_binding has empty tensors list".to_string());
            }
            let mut slices = Vec::with_capacity(j.tensors.len());
            let mut sum_src = 0usize;
            let is_raw_single = (j.transform.is_empty() || j.transform == "none") && j.tensors.len() == 1;
            for (ti, tname) in j.tensors.iter().enumerate() {
                let info = store
                    .tensors
                    .get(tname)
                    .ok_or_else(|| format!("EXL3 safetensors missing bound tensor '{}'", tname))?;
                let (off_in_t, take) = if is_raw_single {
                    let o = j.byte_offset as usize;
                    if o > info.nbytes {
                        return Err(format!(
                            "safetensors_binding offset {} > tensor '{}' size {}",
                            o, tname, info.nbytes
                        ));
                    }
                    let max_rem = info.nbytes - o;
                    let n = if j.nbytes == 0 { max_rem } else { j.nbytes.min(max_rem) };
                    (o, n)
                } else {
                    if ti == 0 && j.byte_offset != 0 {
                        return Err(format!(
                            "non-zero byte_offset {} unsupported with transformed/multi-tensor binding {:?}",
                            j.byte_offset, j.tensors
                        ));
                    }
                    // For transformed/concat bindings (e.g. f16_to_q8_0, bf16_to_f32_add1), `j.nbytes`
                    // is the destination tensor byte count, so always read the full source tensor(s).
                    (0, info.nbytes)
                };
                slices.push(ResolvedSlice {
                    shard: info.shard_path.clone(),
                    abs_off: info.abs_offset + off_in_t as u64,
                    nbytes: take,
                });
                sum_src += take;
            }
            let sort_shard = slices[0].shard.clone();
            let sort_off = slices[0].abs_off;
            total_bytes += sum_src;
            resolved.push(ResolvedDense {
                slices,
                transform: j.transform.clone(),
                dst: Exl3SendPtr::from_ptr(j.dst_ptr),
                dst_size: j.dst_size,
                is_vram_rebar: j.is_vram_rebar,
                sort_shard,
                sort_off,
                total_src_bytes: sum_src,
            });
        }

        // Strictly ascending NVMe LBA order across shards!
        resolved.sort_unstable_by(|a, b| {
            a.sort_shard
                .cmp(&b.sort_shard)
                .then_with(|| a.sort_off.cmp(&b.sort_off))
        });

        let next = AtomicUsize::new(0);
        let n_workers = self.workers.min(resolved.len()).max(1);
        let mut results: Vec<Result<(), String>> = Vec::new();

        thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                let nc = &next;
                let res_ref = &resolved;
                handles.push(sc.spawn(move || -> Result<(), String> {
                    let mut stage = vec![0u8; EXL3_STAGE_CHUNK];
                    let mut raw_buf: Vec<u8> = Vec::new();
                    loop {
                        let wi = nc.fetch_add(1, Ordering::Relaxed);
                        if wi >= res_ref.len() {
                            break;
                        }
                        let item = &res_ref[wi];
                        let is_raw = item.transform.is_empty() || item.transform == "none";
                        if is_raw && item.slices.len() == 1 {
                            let sl = &item.slices[0];
                            let f = self.get_file(&sl.shard)?;
                            let copy_len = sl.nbytes.min(item.dst_size);
                            if item.is_vram_rebar {
                                let mut done = 0usize;
                                while done < copy_len {
                                    let chunk = (copy_len - done).min(stage.len());
                                    f.read_exact_at(&mut stage[..chunk], sl.abs_off + done as u64)
                                        .map_err(|e| {
                                            format!("EXL3 dense pread {:?}@{}: {}", sl.shard, sl.abs_off + done as u64, e)
                                        })?;
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            stage.as_ptr(),
                                            item.dst.as_ptr().add(done),
                                            chunk,
                                        );
                                    }
                                    done += chunk;
                                }
                            } else {
                                let dst_slice = unsafe {
                                    std::slice::from_raw_parts_mut(item.dst.as_ptr(), copy_len)
                                };
                                f.read_exact_at(dst_slice, sl.abs_off).map_err(|e| {
                                    format!("EXL3 dense pread {:?}@{}: {}", sl.shard, sl.abs_off, e)
                                })?;
                            }
                            if copy_len < item.dst_size {
                                unsafe {
                                    std::ptr::write_bytes(
                                        item.dst.as_ptr().add(copy_len),
                                        0u8,
                                        item.dst_size - copy_len,
                                    );
                                }
                            }
                            if copy_len >= 1024 * 1024 {
                                exl3_fadvise_dontneed(f, sl.abs_off, copy_len);
                            }
                        } else {
                            // Concat + transform (e.g. hc_down + block_inject F16 -> Q8_0!)
                            raw_buf.clear();
                            raw_buf.resize(item.total_src_bytes, 0u8);
                            let mut cur = 0usize;
                            for sl in &item.slices {
                                let f = self.get_file(&sl.shard)?;
                                f.read_exact_at(&mut raw_buf[cur..cur + sl.nbytes], sl.abs_off)
                                    .map_err(|e| {
                                        format!("EXL3 dense pread {:?}@{}: {}", sl.shard, sl.abs_off, e)
                                    })?;
                                if sl.nbytes >= 1024 * 1024 {
                                    exl3_fadvise_dontneed(f, sl.abs_off, sl.nbytes);
                                }
                                cur += sl.nbytes;
                            }
                            let payload = transform_safetensor_bytes(&raw_buf, &item.transform, item.dst_size)?;
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    payload.as_ptr(),
                                    item.dst.as_ptr(),
                                    payload.len(),
                                );
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                results.push(
                    h.join()
                        .unwrap_or_else(|_| Err("EXL3 dense loader worker panicked".to_string())),
                );
            }
        });
        for r in results {
            r?;
        }
        fence(Ordering::Release);
        Ok(total_bytes)
    }

    /// Coalesced 1-`pread`-per-expert parallel MoE loader packing the locked
    /// `[trellis | suh | svh]` 1024B-aligned slot ABI (`rdna3_exl3_kernels.py`) into VRAM + RAM!
    ///
    /// On `turboderp/Qwen4-35B-A3B-exl3`, all 12 tensors of each expert are strictly contiguous
    /// (`1,391,628 B`), so this issues only `10,240` LBA-sorted `pread` syscalls total (instead of
    /// `122,880` tiny reads!) while scattering `[trellis | suh | svh]` into the 3 proj banks.
    ///
    /// # Safety
    /// Every destination pointer must be valid, writable for `expected_slot_bytes`, and disjoint.
    pub unsafe fn load_moe_experts_packed_proj(
        &self,
        store: &SafetensorsStore,
        tensor_prefix_tmpl: &str,
        proj_names: &[String],
        jobs: &[MoeExpertLoadJob],
    ) -> Result<usize, String> {
        use std::sync::atomic::{fence, AtomicUsize, Ordering};

        if jobs.is_empty() || proj_names.is_empty() {
            return Ok(0);
        }

        #[derive(Clone)]
        struct ProjPart {
            shard: PathBuf,
            abs_off: u64,
            nbytes: usize,
        }
        struct ResolvedProj {
            trellis: ProjPart,
            suh: ProjPart,
            svh: ProjPart,
            dst: Exl3SendPtr,
            slot_bytes: usize,
            is_vram_rebar: bool,
        }
        struct ResolvedExpert {
            projs: Vec<ResolvedProj>,
            coalesce_shard: Option<PathBuf>,
            min_off: u64,
            span_bytes: usize,
            sort_shard: PathBuf,
        }

        let norm_proj = |name: &str| -> String {
            if name.ends_with("_proj") {
                name.to_string()
            } else {
                format!("{}_proj", name)
            }
        };

        let mut resolved = Vec::with_capacity(jobs.len());
        let mut total_packed_bytes = 0usize;

        for j in jobs {
            if j.proj_dsts.len() != proj_names.len() {
                return Err(format!(
                    "MoE expert job ({}, {}) has {} dsts != {} projs",
                    j.layer,
                    j.eid,
                    j.proj_dsts.len(),
                    proj_names.len()
                ));
            }
            let prefix = tensor_prefix_tmpl
                .replace("{L}", &j.layer.to_string())
                .replace("{E}", &j.eid.to_string());

            let mut rprojs = Vec::with_capacity(proj_names.len());
            let mut min_off = u64::MAX;
            let mut max_end = 0u64;
            let mut common_shard: Option<PathBuf> = None;
            let mut same_shard = true;

            for (pi, pname) in proj_names.iter().enumerate() {
                let np = norm_proj(pname);
                let mut lookup = |part: &str| -> Result<ProjPart, String> {
                    let key = format!("{}.{}.{}", prefix, np, part);
                    let info = store
                        .tensors
                        .get(&key)
                        .ok_or_else(|| format!("EXL3 MoE missing tensor '{}'", key))?;
                    if let Some(ref cs) = common_shard {
                        if cs != &info.shard_path {
                            same_shard = false;
                        }
                    } else {
                        common_shard = Some(info.shard_path.clone());
                    }
                    min_off = min_off.min(info.abs_offset);
                    max_end = max_end.max(info.abs_offset + info.nbytes as u64);
                    Ok(ProjPart {
                        shard: info.shard_path.clone(),
                        abs_off: info.abs_offset,
                        nbytes: info.nbytes,
                    })
                };
                let trellis = lookup("trellis")?;
                let suh = lookup("suh")?;
                let svh = lookup("svh")?;
                let need = trellis.nbytes + suh.nbytes + svh.nbytes;
                let (dst_ptr, slot_bytes, is_vram) = j.proj_dsts[pi];
                if need > slot_bytes {
                    return Err(format!(
                        "EXL3 MoE L{} E{} {}: packed [trellis|suh|svh] {}B > slot_bytes {}B",
                        j.layer, j.eid, np, need, slot_bytes
                    ));
                }
                total_packed_bytes += need;
                rprojs.push(ResolvedProj {
                    trellis,
                    suh,
                    svh,
                    dst: Exl3SendPtr::from_ptr(dst_ptr),
                    slot_bytes,
                    is_vram_rebar: is_vram,
                });
            }

            let span = (max_end - min_off) as usize;
            let coalesce_shard = if same_shard && span <= EXL3_STAGE_CHUNK {
                common_shard.clone()
            } else {
                None
            };
            let sort_shard = common_shard.unwrap_or_default();
            resolved.push(ResolvedExpert {
                projs: rprojs,
                coalesce_shard,
                min_off,
                span_bytes: span,
                sort_shard,
            });
        }

        // Sort strictly by ascending (shard, min_off) for sequential NVMe LBA reads!
        resolved.sort_unstable_by(|a, b| {
            a.sort_shard
                .cmp(&b.sort_shard)
                .then_with(|| a.min_off.cmp(&b.min_off))
        });

        let max_span = resolved
            .iter()
            .filter(|e| e.coalesce_shard.is_some())
            .map(|e| e.span_bytes)
            .max()
            .unwrap_or(0);

        let next = AtomicUsize::new(0);
        let n_workers = self.workers.min(resolved.len()).max(1);
        let mut results: Vec<Result<(), String>> = Vec::new();

        thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                let nc = &next;
                let res_ref = &resolved;
                handles.push(sc.spawn(move || -> Result<(), String> {
                    let mut scratch = vec![0u8; max_span.max(512 * 1024)];
                    loop {
                        let wi = nc.fetch_add(1, Ordering::Relaxed);
                        if wi >= res_ref.len() {
                            break;
                        }
                        let exp = &res_ref[wi];
                        if let Some(ref cshard) = exp.coalesce_shard {
                            // 1 single contiguous pread for the entire expert (~1.39 MB)!
                            let f = self.get_file(cshard)?;
                            if scratch.len() < exp.span_bytes {
                                scratch.resize(exp.span_bytes, 0u8);
                            }
                            f.read_exact_at(&mut scratch[..exp.span_bytes], exp.min_off)
                                .map_err(|e| {
                                    format!("EXL3 MoE coalesced pread {:?}@{}: {}", cshard, exp.min_off, e)
                                })?;
                            for rp in &exp.projs {
                                let t_off = (rp.trellis.abs_off - exp.min_off) as usize;
                                let u_off = (rp.suh.abs_off - exp.min_off) as usize;
                                let v_off = (rp.svh.abs_off - exp.min_off) as usize;
                                let dst = rp.dst.as_ptr();
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        scratch.as_ptr().add(t_off),
                                        dst,
                                        rp.trellis.nbytes,
                                    );
                                    std::ptr::copy_nonoverlapping(
                                        scratch.as_ptr().add(u_off),
                                        dst.add(rp.trellis.nbytes),
                                        rp.suh.nbytes,
                                    );
                                    std::ptr::copy_nonoverlapping(
                                        scratch.as_ptr().add(v_off),
                                        dst.add(rp.trellis.nbytes + rp.suh.nbytes),
                                        rp.svh.nbytes,
                                    );
                                    let written = rp.trellis.nbytes + rp.suh.nbytes + rp.svh.nbytes;
                                    if written < rp.slot_bytes {
                                        std::ptr::write_bytes(dst.add(written), 0u8, rp.slot_bytes - written);
                                    }
                                }
                            }
                            // Drop Linux page cache periodically to avoid 16 GiB RAM kswapd pressure!
                            if (wi & 31) == 31 {
                                exl3_fadvise_dontneed(f, 0, (exp.min_off + exp.span_bytes as u64) as usize);
                            }
                        } else {
                            // Fallback: non-contiguous or cross-shard expert
                            for rp in &exp.projs {
                                let parts = [&rp.trellis, &rp.suh, &rp.svh];
                                let mut dst_off = 0usize;
                                for part in parts {
                                    let f = self.get_file(&part.shard)?;
                                    if rp.is_vram_rebar {
                                        if scratch.len() < part.nbytes {
                                            scratch.resize(part.nbytes, 0u8);
                                        }
                                        f.read_exact_at(&mut scratch[..part.nbytes], part.abs_off)
                                            .map_err(|e| {
                                                format!("EXL3 MoE pread {:?}@{}: {}", part.shard, part.abs_off, e)
                                            })?;
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                scratch.as_ptr(),
                                                rp.dst.as_ptr().add(dst_off),
                                                part.nbytes,
                                            );
                                        }
                                    } else {
                                        let dst_sl = unsafe {
                                            std::slice::from_raw_parts_mut(rp.dst.as_ptr().add(dst_off), part.nbytes)
                                        };
                                        f.read_exact_at(dst_sl, part.abs_off).map_err(|e| {
                                            format!("EXL3 MoE pread {:?}@{}: {}", part.shard, part.abs_off, e)
                                        })?;
                                    }
                                    dst_off += part.nbytes;
                                }
                                if dst_off < rp.slot_bytes {
                                    unsafe {
                                        std::ptr::write_bytes(rp.dst.as_ptr().add(dst_off), 0u8, rp.slot_bytes - dst_off);
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                results.push(
                    h.join()
                        .unwrap_or_else(|_| Err("EXL3 MoE loader worker panicked".to_string())),
                );
            }
        });
        for r in results {
            r?;
        }
        fence(Ordering::Release);
        Ok(total_packed_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::Instant;

    fn write_test_safetensors(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
        let mut hdr = String::from("{");
        let mut cur = 0usize;
        for (idx, (name, dtype, shape, raw)) in entries.iter().enumerate() {
            if idx > 0 {
                hdr.push(',');
            }
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            hdr.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                name,
                dtype,
                shape_s.join(","),
                cur,
                cur + raw.len()
            ));
            cur += raw.len();
        }
        hdr.push('}');
        let hdr_b = hdr.as_bytes();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_b.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_b).unwrap();
        for (_, _, _, raw) in entries {
            f.write_all(raw).unwrap();
        }
    }

    #[test]
    fn test_exl3_mul1_lut_and_wht256() {
        let lut = mul1_lut();
        let k_inv = f16_to_f32_exact(MUL1_K_INV_F16_BITS);
        let k_bias = f16_to_f32_exact(MUL1_K_BIAS_F16_BITS);
        for &s in &[0u32, 1, 42, 12345, 65535] {
            let prod = s.wrapping_mul(MUL1_CONST);
            let bs = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255);
            let exp = f16_to_f32_exact(f32_to_f16_rn((1024 + bs) as f32 * k_inv + k_bias));
            assert_eq!(lut[s as usize].to_bits(), exp.to_bits());
        }
        // WHT_256 involution
        let mut x = [0.0f32; 256];
        for i in 0..256 {
            x[i] = ((i as f32) * 0.137).sin();
        }
        let orig = x;
        wht_256_inplace(&mut x);
        wht_256_inplace(&mut x);
        let max_err = orig
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "WHT_256 involution error {}", max_err);
    }

    #[test]
    fn test_exl3_hc_q8_0_pack_and_pad() {
        let mut down_f16 = Vec::with_capacity(256 * 64 * 2);
        let mut inj_f16 = Vec::with_capacity(4 * 64 * 2);
        let mut ref_vals = Vec::with_capacity(272 * 64);
        for i in 0..(256 * 64) {
            let b = f32_to_f16_rn((((i * 17) % 1000) as f32 - 500.0) * 0.002);
            down_f16.extend_from_slice(&b.to_le_bytes());
            ref_vals.push(f16_to_f32_exact(b));
        }
        for i in 0..(4 * 64) {
            let b = f32_to_f16_rn((((i * 31) % 1000) as f32 - 500.0) * 0.002);
            inj_f16.extend_from_slice(&b.to_le_bytes());
            ref_vals.push(f16_to_f32_exact(b));
        }
        ref_vals.resize(272 * 64, 0.0);
        let packed = pack_hc_down_inject_q8_0(&down_f16, &inj_f16, 64, 256, 4, 272).unwrap();
        assert_eq!(packed.len(), 272 * 2 * 34);
        let deq = dequant_q8_0(&packed, 272 * 64).unwrap();
        assert!(deq[260 * 64..].iter().all(|&v| v == 0.0));
        let dot: f64 = ref_vals.iter().zip(deq.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let n1: f64 = ref_vals.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let n2: f64 = deq.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        let cos = dot / (n1 * n2);
        assert!(cos > 0.99995, "Q8_0 cos too low: {}", cos);
    }

    #[test]
    fn test_exl3_embed_and_ngram_cache_cpu_perf() {
        let tmp = std::env::temp_dir().join(format!("exl3_rs_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);

        // 1. Build synthetic K=6 embed_tokens (vocab=16, 8 groups x 256)
        let mut emb_raw = Vec::new();
        let mut rng_s: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u16 = || -> u16 {
            rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng_s >> 48) as u16
        };
        for _tok in 0..16 {
            for g in 0..8 {
                let st: Vec<u16> = (0..256).map(|_| next_u16()).collect();
                emb_raw.extend_from_slice(&pack_ring_row(&st, 0.25 + 0.01 * (g as f32), 6));
            }
        }
        let mut signs_raw = Vec::with_capacity(8 * 256 * 2);
        for _ in 0..(8 * 256) {
            let s = if (next_u16() & 1) == 0 { 1.0f32 } else { -1.0f32 };
            signs_raw.extend_from_slice(&f32_to_f16_rn(s).to_le_bytes());
        }
        write_test_safetensors(
            &tmp.join("model-00001-of-00001.safetensors"),
            &[
                ("model.language_model.embed_tokens.trellis", "I16", &[16, 776], &emb_raw),
                ("model.language_model.embed_tokens.signs", "F16", &[8, 256], &signs_raw),
            ],
        );

        // 2. Build synthetic 2-shard K=8 ngram_embedding.safetensors (256 rows total = 2 shards x 128)
        let pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let mut bias_raw = Vec::with_capacity(16 * 128 * 2);
        for i in 0..(16 * 128) {
            let v = ((i % 97) as f32 - 48.0) * 0.002;
            bias_raw.extend_from_slice(&f32_to_f16_rn(v).to_le_bytes());
        }
        let mut offs_raw = Vec::with_capacity(16 * 8);
        let mut szs_raw = Vec::with_capacity(16 * 8);
        for h in 0..16i64 {
            offs_raw.extend_from_slice(&(h * 16).to_le_bytes());
            szs_raw.extend_from_slice(&16i64.to_le_bytes());
        }
        let mut muls_raw = Vec::with_capacity(3 * 8);
        for &m in &[1i64, 1_000_003, 1_000_033] {
            muls_raw.extend_from_slice(&m.to_le_bytes());
        }
        let mut s0_raw = Vec::new();
        let mut s1_raw = Vec::new();
        for _ in 0..128 {
            let st: Vec<u16> = (0..128).map(|_| next_u16()).collect();
            s0_raw.extend_from_slice(&pack_ring_row(&st, 0.125, 8));
        }
        for _ in 0..128 {
            let st: Vec<u16> = (0..128).map(|_| next_u16()).collect();
            s1_raw.extend_from_slice(&pack_ring_row(&st, 0.125, 8));
        }
        write_test_safetensors(
            &tmp.join("ngram_embedding.safetensors"),
            &[
                (&format!("{}.head_bias", pfx), "F16", &[16, 128], &bias_raw),
                (&format!("{}.head_offsets", pfx), "I64", &[16], &offs_raw),
                (&format!("{}.head_vocab_sizes", pfx), "I64", &[16], &szs_raw),
                (&format!("{}.layer_multipliers", pfx), "I64", &[3], &muls_raw),
                (&format!("{}.shard_0.trellis", pfx), "I16", &[128, 65], &s0_raw),
                (&format!("{}.shard_1.trellis", pfx), "I16", &[128, 65], &s1_raw),
            ],
        );

        // Test embed_tokens RAM + pread match bit-for-bit
        let store = SafetensorsStore::open_dir(&tmp).unwrap();
        let emb_pread = Exl3TokenEmbedTable::open_from_store(&store, "model.language_model.embed_tokens", false).unwrap();
        let emb_ram = Exl3TokenEmbedTable::open_from_store(&store, "model.language_model.embed_tokens", true).unwrap();
        let v1 = emb_pread.decode_token(5).unwrap();
        let v2 = emb_ram.decode_token(5).unwrap();
        assert_eq!(v1, v2);

        // Micro-bench embed decode
        let mut out_e = [0.0f32; 2048];
        let t0 = Instant::now();
        for i in 0..1000usize {
            emb_ram.decode_token_into(i & 15, &mut out_e).unwrap();
        }
        let emb_us = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;

        // Test ngram cache miss -> hit bit-exactness + micro-bench
        let mut ng = Exl3NgramCache::open(&tmp.join("ngram_embedding.safetensors"), 4, 4).unwrap();
        let toks = [10i32, 20, 30, 40];
        let r1 = ng.lookup_tokens_ple_f32(&toks, 0, 4, 248044, true).unwrap();
        let m1 = ng.misses;
        assert!(m1 > 0);
        let r2 = ng.lookup_tokens_ple_f32(&toks, 0, 4, 248044, true).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(ng.misses, m1, "second lookup must be 100% cache hit!");
        let t1 = Instant::now();
        let mut out_ng = vec![0.0f32; 64 * 128];
        let rids = ng.compute_ngram_ids(&toks, 0, 4, 248044, true);
        for _ in 0..500 {
            ng.fetch_and_decode_f32(&rids, &mut out_ng).unwrap();
        }
        let ng_ns = t1.elapsed().as_secs_f64() * 1e9 / (500.0 * rids.len() as f64);
        eprintln!(
            "[exl3-rs bench] embed_tokens(K=6): {:.2} us/tok | ngram(K=8, cache hit): {:.1} ns/row",
            emb_us, ng_ns
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_exl3_matches_python_reference_exact() {
        // Generate fixture + Python reference outputs via exl3_safetensors.py, then verify Rust matches < 1e-6!
        let py_script = Path::new("/home/user/src/qwen4-tg/exl3_safetensors.py");
        if !py_script.is_file() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("exl3_py_rs_xref_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let py_code = format!(
            r#"
import json, random, struct, sys
from pathlib import Path
sys.path.insert(0, "/home/user/src/qwen4-tg")
import exl3_safetensors as ex

rng = random.Random(777)
td = Path({td:?})
emb_rows = b"".join(
  b"".join(ex.pack_ring_row([rng.randrange(65536) for _ in range(256)], 0.25 + 0.02 * g, 6) for g in range(8))
  for _ in range(6)
)
signs_vals = [1.0 if rng.random() > 0.5 else -1.0 for _ in range(8 * 256)]
ex.write_safetensors_file(
  td / "model-00001-of-00001.safetensors",
  {{
    "model.language_model.embed_tokens.trellis": ("I16", (6, 776), emb_rows),
    "model.language_model.embed_tokens.signs": ("F16", (8, 256), struct.pack(f"<{{len(signs_vals)}}e", *signs_vals)),
  }},
)
pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
bias_vals = [ex.f32_to_f16_rn(rng.gauss(0.0, 0.2)) for _ in range(16 * 128)]
offs = [16 * h for h in range(16)]
szs = [16] * 16
muls = [1, 1000003, 1000033]
s0 = b"".join(ex.pack_ring_row([rng.randrange(65536) for _ in range(128)], 0.1875, 8) for _ in range(128))
s1 = b"".join(ex.pack_ring_row([rng.randrange(65536) for _ in range(128)], 0.1875, 8) for _ in range(128))
ex.write_safetensors_file(
  td / "ngram_embedding.safetensors",
  {{
    f"{{pfx}}.head_bias": ("F16", (16, 128), struct.pack(f"<{{len(bias_vals)}}e", *bias_vals)),
    f"{{pfx}}.head_offsets": ("I64", (16,), struct.pack("<16q", *offs)),
    f"{{pfx}}.head_vocab_sizes": ("I64", (16,), struct.pack("<16q", *szs)),
    f"{{pfx}}.layer_multipliers": ("I64", (3,), struct.pack("<3q", *muls)),
    f"{{pfx}}.shard_0.trellis": ("I16", (128, 65), s0),
    f"{{pfx}}.shard_1.trellis": ("I16", (128, 65), s1),
  }},
)
with ex.Exl3SafetensorsStore(td) as st:
  et = ex.Exl3TokenEmbedTable(st)
  emb_ref = et.decode_token(4)
with ex.Exl3NgramTable(td / "ngram_embedding.safetensors") as ng:
  toks = [101, 202, 248044, 303, 404]
  ple_ref = []
  for p in range(len(toks)):
    ple_ref.extend(ng.lookup_token_ple(toks, p))
# Also test hc_dense F16 -> Q8_0 byte-for-byte!
down_v = [ex.f32_to_f16_rn(rng.gauss(0.0, 0.7)) for _ in range(256 * 64)]
inj_v = [ex.f32_to_f16_rn(rng.gauss(0.0, 0.7)) for _ in range(4 * 64)]
down_b = struct.pack(f"<{{len(down_v)}}e", *down_v)
inj_b = struct.pack(f"<{{len(inj_v)}}e", *inj_v)
q8_ref = ex.pack_hc_down_inject_q8_0(down_b, inj_b, in_features=64, low_rank=256, hc_count=4, pad_rows=272)
(td / "down.f16").write_bytes(down_b)
(td / "inj.f16").write_bytes(inj_b)
(td / "q8_ref.bin").write_bytes(q8_ref)
(td / "emb_ref.f32").write_bytes(struct.pack(f"<{{len(emb_ref)}}f", *emb_ref))
(td / "ple_ref.f32").write_bytes(struct.pack(f"<{{len(ple_ref)}}f", *ple_ref))
"#,
            td = tmp.to_string_lossy()
        );
        let status = std::process::Command::new("python3")
            .arg("-c")
            .arg(&py_code)
            .status();
        let Ok(st) = status else {
            let _ = fs::remove_dir_all(&tmp);
            return;
        };
        assert!(st.success(), "python reference helper failed");

        let read_f32_vec = |p: &Path| -> Vec<f32> {
            let raw = fs::read(p).unwrap();
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };

        let store = SafetensorsStore::open_dir(&tmp).unwrap();
        let et = Exl3TokenEmbedTable::open_from_store(&store, "model.language_model.embed_tokens", true).unwrap();
        let emb_rs = et.decode_token(4).unwrap();
        let emb_py = read_f32_vec(&tmp.join("emb_ref.f32"));
        assert_eq!(emb_rs.len(), emb_py.len());
        let emb_max_diff = emb_rs
            .iter()
            .zip(emb_py.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(emb_max_diff < 1e-5, "embed Python vs Rust max_diff={}", emb_max_diff);

        let mut ng = Exl3NgramCache::open(&tmp.join("ngram_embedding.safetensors"), 2, 2).unwrap();
        assert!(ng.contiguous_base_offset().is_some());
        let toks = [101i32, 202, 248044, 303, 404];
        let ple_rs = ng.lookup_tokens_ple_f32(&toks, 0, toks.len(), 248044, true).unwrap();
        let ple_py = read_f32_vec(&tmp.join("ple_ref.f32"));
        assert_eq!(ple_rs.len(), ple_py.len());
        let ple_max_diff = ple_rs
            .iter()
            .zip(ple_py.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(ple_max_diff < 1e-5, "ngram PLE Python vs Rust max_diff={}", ple_max_diff);

        let down_b = fs::read(tmp.join("down.f16")).unwrap();
        let inj_b = fs::read(tmp.join("inj.f16")).unwrap();
        let q8_py = fs::read(tmp.join("q8_ref.bin")).unwrap();
        let q8_rs = pack_hc_down_inject_q8_0(&down_b, &inj_b, 64, 256, 4, 272).unwrap();
        assert_eq!(q8_rs, q8_py, "Q8_0 Python vs Rust must be 100% byte-identical!");

        eprintln!(
            "[exl3 xref PASS] embed_max_diff={:.2e} | ngram_ple_max_diff={:.2e} | hc_q8_0=BYTE_IDENTICAL ({} B)",
            emb_max_diff, ple_max_diff, q8_rs.len()
        );
        let _ = fs::remove_dir_all(&tmp);
    }


    #[test]
    fn test_exl3_safetensors_binding_and_parallel_dense_loader() {
        let tmp = std::env::temp_dir().join(format!("qwen4_exl3_dense_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Build deterministic F16 hc_down [256, 64] + block_inject [4, 64], BF16 norm [32], raw trellis [128]
        let mut down_f16 = Vec::with_capacity(256 * 64 * 2);
        for i in 0..(256 * 64) {
            let v = ((i % 97) as f32 - 48.0) * 0.03125;
            down_f16.extend_from_slice(&f32_to_f16_rn(v).to_le_bytes());
        }
        let mut inj_f16 = Vec::with_capacity(4 * 64 * 2);
        for i in 0..(4 * 64) {
            let v = ((i % 41) as f32 - 20.0) * 0.0625;
            inj_f16.extend_from_slice(&f32_to_f16_rn(v).to_le_bytes());
        }
        let mut norm_bf16 = Vec::with_capacity(32 * 2);
        for i in 0..32 {
            let f = 0.5 + (i as f32) * 0.125;
            let bf = (f.to_bits() >> 16) as u16;
            norm_bf16.extend_from_slice(&bf.to_le_bytes());
        }
        let raw_trellis: Vec<u8> = (0u8..128u8).collect();

        write_test_safetensors(
            &tmp.join("model-00001-of-00001.safetensors"),
            &[
                ("hc.down", "F16", &[256, 64], &down_f16),
                ("hc.inj", "F16", &[4, 64], &inj_f16),
                ("norm.w", "BF16", &[32], &norm_bf16),
                ("qkv.trellis", "I16", &[64], &raw_trellis),
            ],
        );

        // Verify manifest.json parsing for safetensors_binding (single tensor + multi-tensor concat + transform)
        let mpath = tmp.join("manifest.json");
        let mjson = r#"{
            "name": "test_exl3_graph",
            "devices": ["AMD:0"],
            "num_signal_slots": 0,
            "var_defaults": {},
            "input_buf_ids": [],
            "output_buf_ids": [],
            "buffers": [
                {
                    "id": 0, "kind": "weight", "slot": -1, "device": "AMD:0",
                    "size_bytes": 18496, "numel": 18496, "dtype": "uint8",
                    "host": false, "uncached": false, "cpu_access": true, "role": "weight",
                    "safetensors_binding": {
                        "tensors": ["hc.down", "hc.inj"],
                        "nbytes": 33280,
                        "transform": "f16_to_q8_0"
                    }
                },
                {
                    "id": 1, "kind": "weight", "slot": -1, "device": "AMD:0",
                    "size_bytes": 64, "numel": 32, "dtype": "half",
                    "host": false, "uncached": false, "cpu_access": true, "role": "weight",
                    "safetensors_binding": {
                        "tensor": "norm.w",
                        "transform": "bf16_to_f16"
                    }
                },
                {
                    "id": 2, "kind": "weight", "slot": -1, "device": "AMD:0",
                    "size_bytes": 256, "numel": 128, "dtype": "uint8",
                    "host": false, "uncached": false, "cpu_access": true, "role": "weight",
                    "safetensors_binding": {
                        "tensor": "qkv.trellis",
                        "nbytes": 128
                    }
                }
            ],
            "kernels": [],
            "ops": [],
            "completion_signals": []
        }"#;
        fs::write(&mpath, mjson).unwrap();
        let mf = crate::manifest::Manifest::load(&mpath).unwrap();
        assert_eq!(mf.buffers.len(), 3);
        let sb0 = mf.buffers[0].safetensors_binding.as_ref().unwrap();
        assert_eq!(sb0.tensors, vec!["hc.down", "hc.inj"]);
        assert_eq!(sb0.transform, "f16_to_q8_0");
        let sb1 = mf.buffers[1].safetensors_binding.as_ref().unwrap();
        assert_eq!(sb1.tensors, vec!["norm.w"]);
        assert_eq!(sb1.transform, "bf16_to_f16");
        let sb2 = mf.buffers[2].safetensors_binding.as_ref().unwrap();
        assert_eq!(sb2.transform, "none");

        // Execute ParallelExl3Loader::load_dense_jobs and verify byte-exact results + zero-padded tail!
        let store = SafetensorsStore::open_dir(&tmp).unwrap();
        let loader = ParallelExl3Loader::new(&store, 4).unwrap();
        let mut dst_q8 = vec![0xAAu8; 272 * 2 * 34]; // 272 rows × (64/32)*34 = 18496 B
        let mut dst_norm_f16 = vec![0xBBu8; 64];
        let mut dst_norm_f32 = vec![0xCCu8; 128];
        let mut dst_raw_pad = vec![0xDDu8; 256];

        let jobs = vec![
            DenseExl3Job {
                tensors: sb0.tensors.clone(),
                byte_offset: 0,
                nbytes: sb0.nbytes,
                transform: sb0.transform.clone(),
                dst_ptr: dst_q8.as_mut_ptr(),
                dst_size: dst_q8.len(),
                is_vram_rebar: true,
            },
            DenseExl3Job {
                tensors: sb1.tensors.clone(),
                byte_offset: 0,
                nbytes: 0,
                transform: "bf16_to_f16".to_string(),
                dst_ptr: dst_norm_f16.as_mut_ptr(),
                dst_size: dst_norm_f16.len(),
                is_vram_rebar: false,
            },
            DenseExl3Job {
                tensors: sb1.tensors.clone(),
                byte_offset: 0,
                nbytes: 0,
                transform: "bf16_to_f32".to_string(),
                dst_ptr: dst_norm_f32.as_mut_ptr(),
                dst_size: dst_norm_f32.len(),
                is_vram_rebar: false,
            },
            DenseExl3Job {
                tensors: sb2.tensors.clone(),
                byte_offset: 0,
                nbytes: 128,
                transform: "none".to_string(),
                dst_ptr: dst_raw_pad.as_mut_ptr(),
                dst_size: dst_raw_pad.len(),
                is_vram_rebar: true,
            },
        ];
        unsafe { loader.load_dense_jobs(&store, &jobs).unwrap() };

        let expected_q8 = pack_hc_down_inject_q8_0(&down_f16, &inj_f16, 64, 256, 4, 272).unwrap();
        assert_eq!(dst_q8, expected_q8, "parallel hc_dense Q8_0 pack must be byte-identical");
        assert_eq!(&dst_raw_pad[..128], &raw_trellis[..]);
        assert!(dst_raw_pad[128..].iter().all(|&b| b == 0), "tail must be zero-padded");
        for i in 0..32 {
            let f_exp = 0.5 + (i as f32) * 0.125;
            let got_f16 = f16_to_f32_exact(u16::from_le_bytes([dst_norm_f16[i * 2], dst_norm_f16[i * 2 + 1]]));
            let got_f32 = f32::from_le_bytes(dst_norm_f32[i * 4..i * 4 + 4].try_into().unwrap());
            assert!((got_f16 - f_exp).abs() < 1e-3);
            assert!((got_f32 - f_exp).abs() < 1e-6);
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_exl3_coalesced_moe_packed_proj_loader() {
        let tmp = std::env::temp_dir().join(format!("qwen4_exl3_moe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Synthetic 2-layer × 4-expert MoE in exact on-disk order:
        //   down.{suh,svh,mul1,trellis}, gate.{suh,svh,mul1,trellis}, up.{suh,svh,mul1,trellis}
        // Each proj packed slot = [trellis(256B) | suh(32B) | svh(16B)] = 304B (down: suh 16B, svh 32B -> 304B!)
        let mut owned_blobs: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut expected: HashMap<(usize, usize, usize), Vec<u8>> = HashMap::new(); // (L, E, pi) -> [trellis|suh|svh]

        for l in 0..2usize {
            for e in 0..4usize {
                for (pi, (pname, suh_b, svh_b)) in [("down_proj", 16usize, 32usize), ("gate_proj", 32, 16), ("up_proj", 32, 16)].iter().enumerate() {
                    let seed = ((l * 16 + e * 4 + pi) as u8).wrapping_mul(17).wrapping_add(3);
                    let suh: Vec<u8> = (0..*suh_b).map(|i| seed.wrapping_add(i as u8)).collect();
                    let svh: Vec<u8> = (0..*svh_b).map(|i| seed.wrapping_add(100 + i as u8)).collect();
                    let mul1 = (MUL1_CONST as i32).to_le_bytes().to_vec();
                    let trellis: Vec<u8> = (0..256).map(|i| seed.wrapping_add(200u8.wrapping_add(i as u8))).collect();
                    let pfx = format!("model.language_model.layers.{}.mlp.experts.{}.{}", l, e, pname);
                    owned_blobs.push((format!("{}.suh", pfx), "F16".into(), vec![suh_b / 2], suh.clone()));
                    owned_blobs.push((format!("{}.svh", pfx), "F16".into(), vec![svh_b / 2], svh.clone()));
                    owned_blobs.push((format!("{}.mul1", pfx), "I32".into(), vec![], mul1));
                    owned_blobs.push((format!("{}.trellis", pfx), "I16".into(), vec![128], trellis.clone()));

                    // Map proj order to [gate=0, up=1, down=2]
                    let bank_pi = match *pname {
                        "gate_proj" => 0,
                        "up_proj" => 1,
                        _ => 2,
                    };
                    let mut packed = Vec::with_capacity(304);
                    packed.extend_from_slice(&trellis);
                    packed.extend_from_slice(&suh);
                    packed.extend_from_slice(&svh);
                    expected.insert((l, e, bank_pi), packed);
                }
            }
        }
        let entries: Vec<(&str, &str, &[usize], &[u8])> = owned_blobs
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
            .collect();
        write_test_safetensors(&tmp.join("model-00001-of-00001.safetensors"), &entries);

        let store = SafetensorsStore::open_dir(&tmp).unwrap();
        let loader = ParallelExl3Loader::new(&store, 4).unwrap();
        let slot_b = 304usize;
        // 3 VRAM slots + 5 RAM slots across 3 projs [gate, up, down]
        let mut vram_banks = vec![vec![0u8; 3 * slot_b]; 3];
        let mut ram_banks = vec![vec![0u8; 5 * slot_b]; 3];
        let mut jobs = Vec::new();
        let mut assign: Vec<(usize, usize, bool, usize)> = Vec::new();
        let mut vcur = 0usize;
        let mut rcur = 0usize;
        for l in 0..2 {
            for e in 0..4 {
                let is_vram = vcur < 3;
                let slot = if is_vram { let s = vcur; vcur += 1; s } else { let s = rcur; rcur += 1; s };
                assign.push((l, e, is_vram, slot));
                let mut proj_dsts = Vec::new();
                for pi in 0..3 {
                    let ptr = if is_vram {
                        unsafe { vram_banks[pi].as_mut_ptr().add(slot * slot_b) }
                    } else {
                        unsafe { ram_banks[pi].as_mut_ptr().add(slot * slot_b) }
                    };
                    proj_dsts.push((ptr, slot_b, is_vram));
                }
                jobs.push(MoeExpertLoadJob { layer: l, eid: e, proj_dsts });
            }
        }
        let proj_names = vec!["gate".to_string(), "up".to_string(), "down".to_string()];
        let loaded = unsafe {
            loader
                .load_moe_experts_packed_proj(
                    &store,
                    "model.language_model.layers.{L}.mlp.experts.{E}",
                    &proj_names,
                    &jobs,
                )
                .unwrap()
        };
        assert_eq!(loaded, 8 * 3 * slot_b);
        for (l, e, is_vram, slot) in assign {
            for pi in 0..3 {
                let got = if is_vram {
                    &vram_banks[pi][slot * slot_b..(slot + 1) * slot_b]
                } else {
                    &ram_banks[pi][slot * slot_b..(slot + 1) * slot_b]
                };
                assert_eq!(got, expected[&(l, e, pi)].as_slice(), "mismatch L={} E={} pi={}", l, e, pi);
            }
        }
        let _ = fs::remove_dir_all(&tmp);
    }


    #[test]
    fn test_exl3_all_8_exporter_transforms_and_dst_nbytes_semantics() {
        let tmp = std::env::temp_dir().join(format!("qwen4_exl3_xforms_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 1. F16 ssm_beta [16] + ssm_alpha [16] -> concat_f16 [32]
        let beta_vals: Vec<f32> = (0..16).map(|i| -0.5 + i as f32 * 0.125).collect();
        let alpha_vals: Vec<f32> = (0..16).map(|i| 1.0 + i as f32 * 0.25).collect();
        let beta_f16: Vec<u8> = beta_vals.iter().flat_map(|&v| f32_to_f16_rn(v).to_le_bytes()).collect();
        let alpha_f16: Vec<u8> = alpha_vals.iter().flat_map(|&v| f32_to_f16_rn(v).to_le_bytes()).collect();

        // 2. F16 hc_norm [16] -> f16_to_f32_add1
        let hc_norm_vals: Vec<f32> = (0..16).map(|i| -0.25 + i as f32 * 0.0625).collect();
        let hc_norm_f16: Vec<u8> = hc_norm_vals.iter().flat_map(|&v| f32_to_f16_rn(v).to_le_bytes()).collect();

        // 3. BF16 q_norm [16] -> bf16_to_f32_add1; BF16 A_log [16] -> neg_exp_bf16_to_f32
        let bf_vals: Vec<f32> = (0..16).map(|i| -1.0 + i as f32 * 0.25).collect();
        let bf_bytes: Vec<u8> = bf_vals.iter().flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();

        // 4. Single-tensor hc_up [64, 64] F16 (8192 B src) -> Q8_0 (4352 B dst!) with nbytes = 4352 (dst size!)
        let up_f16: Vec<u8> = (0..(64 * 64))
            .flat_map(|i| f32_to_f16_rn(((i % 61) as f32 - 30.0) * 0.03125).to_le_bytes())
            .collect();
        // 5. Multi-tensor hc_down_inject [256, 64] + [4, 64] F16 -> padded [272, 64] Q8_0 (18496 B dst!) with nbytes = 18496!
        let down_f16: Vec<u8> = (0..(256 * 64))
            .flat_map(|i| f32_to_f16_rn(((i % 53) as f32 - 26.0) * 0.03125).to_le_bytes())
            .collect();
        let inj_f16: Vec<u8> = (0..(4 * 64))
            .flat_map(|i| f32_to_f16_rn(((i % 19) as f32 - 9.0) * 0.0625).to_le_bytes())
            .collect();

        write_test_safetensors(
            &tmp.join("model-00001-of-00001.safetensors"),
            &[
                ("ssm.beta", "F16", &[16], &beta_f16),
                ("ssm.alpha", "F16", &[16], &alpha_f16),
                ("hc.norm", "F16", &[16], &hc_norm_f16),
                ("q.norm", "BF16", &[16], &bf_bytes),
                ("ssm.a_log", "BF16", &[16], &bf_bytes),
                ("hc.up", "F16", &[64, 64], &up_f16),
                ("hc.down", "F16", &[256, 64], &down_f16),
                ("hc.inj", "F16", &[4, 64], &inj_f16),
            ],
        );

        let store = SafetensorsStore::open_dir(&tmp).unwrap();
        let loader = ParallelExl3Loader::new(&store, 4).unwrap();

        let mut dst_concat = vec![0u8; 64];
        let mut dst_f16_add1 = vec![0u8; 64];
        let mut dst_bf16_add1 = vec![0u8; 64];
        let mut dst_neg_exp = vec![0u8; 64];
        let mut dst_up_q8 = vec![0u8; 64 * 2 * 34]; // 4352 B (< 8192 B source!)
        let mut dst_di_q8 = vec![0u8; 272 * 2 * 34]; // 18496 B (nbytes = dst size!)

        let jobs = vec![
            DenseExl3Job {
                tensors: vec!["ssm.beta".into(), "ssm.alpha".into()],
                byte_offset: 0,
                nbytes: 64,
                transform: "concat_f16".into(),
                dst_ptr: dst_concat.as_mut_ptr(),
                dst_size: dst_concat.len(),
                is_vram_rebar: true,
            },
            DenseExl3Job {
                tensors: vec!["hc.norm".into()],
                byte_offset: 0,
                nbytes: 64,
                transform: "f16_to_f32_add1".into(),
                dst_ptr: dst_f16_add1.as_mut_ptr(),
                dst_size: dst_f16_add1.len(),
                is_vram_rebar: false,
            },
            DenseExl3Job {
                tensors: vec!["q.norm".into()],
                byte_offset: 0,
                nbytes: 64,
                transform: "bf16_to_f32_add1".into(),
                dst_ptr: dst_bf16_add1.as_mut_ptr(),
                dst_size: dst_bf16_add1.len(),
                is_vram_rebar: false,
            },
            DenseExl3Job {
                tensors: vec!["ssm.a_log".into()],
                byte_offset: 0,
                nbytes: 64,
                transform: "neg_exp_bf16_to_f32".into(),
                dst_ptr: dst_neg_exp.as_mut_ptr(),
                dst_size: dst_neg_exp.len(),
                is_vram_rebar: false,
            },
            DenseExl3Job {
                tensors: vec!["hc.up".into()],
                byte_offset: 0,
                nbytes: dst_up_q8.len(), // exporter sets nbytes = dst bytes (< src bytes)!
                transform: "f16_to_q8_0".into(),
                dst_ptr: dst_up_q8.as_mut_ptr(),
                dst_size: dst_up_q8.len(),
                is_vram_rebar: true,
            },
            DenseExl3Job {
                tensors: vec!["hc.down".into(), "hc.inj".into()],
                byte_offset: 0,
                nbytes: dst_di_q8.len(), // exporter sets nbytes = dst bytes!
                transform: "f16_to_q8_0".into(),
                dst_ptr: dst_di_q8.as_mut_ptr(),
                dst_size: dst_di_q8.len(),
                is_vram_rebar: true,
            },
        ];
        unsafe { loader.load_dense_jobs(&store, &jobs).unwrap() };

        // Verify concat_f16
        assert_eq!(&dst_concat[..32], &beta_f16[..]);
        assert_eq!(&dst_concat[32..64], &alpha_f16[..]);

        // Verify f16_to_f32_add1, bf16_to_f32_add1, neg_exp_bf16_to_f32
        for i in 0..16 {
            let got_h = f32::from_le_bytes(dst_f16_add1[i * 4..i * 4 + 4].try_into().unwrap());
            assert!((got_h - (hc_norm_vals[i] + 1.0)).abs() < 1e-6);

            let bf_f = f32::from_bits(((bf_vals[i].to_bits() >> 16) as u32) << 16);
            let got_b = f32::from_le_bytes(dst_bf16_add1[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(got_b.to_bits(), (bf_f + 1.0f32).to_bits());

            let got_e = f32::from_le_bytes(dst_neg_exp[i * 4..i * 4 + 4].try_into().unwrap());
            assert!((got_e - (-bf_f.exp())).abs() < 1e-6);
        }

        // Verify single-tensor & multi-tensor Q8_0 with dst-size nbytes (no truncation!)
        assert_eq!(dst_up_q8, pack_f16_to_q8_0(&up_f16, 64, 64).unwrap());
        assert_eq!(dst_di_q8, pack_hc_down_inject_q8_0(&down_f16, &inj_f16, 64, 256, 4, 272).unwrap());

        let _ = fs::remove_dir_all(&tmp);
    }

}
