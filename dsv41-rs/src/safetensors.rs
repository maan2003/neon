//! Zero-copy `pread` multi-shard EXL3 `.safetensors` loader for NemoChonk.
//!
//! Supports `F16`, `BF16`, `F32`, `I16`, `U16`, `U8`, `I32`, `I64` plus on-the-fly
//! conversions (`BF16 -> F32`, `F16 -> F32`, `BF16 -> F16`, `F32 -> F16`, `neg_exp_*`)
//! and LBA-sorted parallel `pread` loading directly into GPU `VramRebar` / host buffers.

#![allow(dead_code)]

use crate::json;
use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

const STAGE_CHUNK: usize = 8 * 1024 * 1024;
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
fn fadvise_dontneed(f: &File, offset: u64, len: usize) {
    unsafe {
        let _ = posix_fadvise(f.as_raw_fd(), offset as i64, len as i64, POSIX_FADV_DONTNEED);
    }
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 Binary16 / BF16 <-> Float32 Conversions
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

#[inline]
pub fn f32_to_f16_rn(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let payload = (frac >> 13) as u16;
        return sign | 0x7C00 | payload.max(1);
    }

    let unb = exp - 127;
    if unb > 15 {
        return sign | 0x7C00;
    }
    if unb >= -14 {
        let h_exp = ((unb + 15) as u32) << 10;
        let mant = frac >> 13;
        let rem = frac & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0);
        let h = h_exp + mant + if round_up { 1 } else { 0 };
        return sign | (h as u16);
    }
    if unb >= -25 {
        let shift = (-14 - unb) as u32;
        let full_m = frac | 0x0080_0000;
        let total_shift = 13 + shift;
        let mant = full_m >> total_shift;
        let mask = (1u32 << total_shift) - 1;
        let half = 1u32 << (total_shift - 1);
        let rem = full_m & mask;
        let round_up = rem > half || (rem == half && (mant & 1) != 0);
        return sign | ((mant + if round_up { 1 } else { 0 }) as u16);
    }
    sign
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Derive a canonical transform name from `(transform, src_dtype, dst_dtype/cast_to)`.
pub fn resolve_transform(transform: &str, src_dtype: Option<&str>, dst_dtype: Option<&str>) -> String {
    if !transform.is_empty() && transform != "none" {
        return transform.to_string();
    }
    match (src_dtype, dst_dtype) {
        (Some("BF16"), Some("F32" | "float" | "float32")) => "bf16_to_f32".to_string(),
        (Some("F16"), Some("F32" | "float" | "float32")) => "f16_to_f32".to_string(),
        (Some("BF16"), Some("F16" | "half" | "float16")) => "bf16_to_f16".to_string(),
        (Some("F32"), Some("F16" | "half" | "float16")) => "f32_to_f16".to_string(),
        _ => "none".to_string(),
    }
}

pub fn transform_safetensor_bytes(
    raw: &[u8],
    transform: &str,
    dst_size: usize,
) -> Result<Vec<u8>, String> {
    let mut out = match transform {
        "" | "none" => raw.to_vec(),
        "bf16_to_f32" => {
            if raw.len() % 2 != 0 {
                return Err(format!("bf16_to_f32 requires even byte len, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let bf = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                o[i * 4..i * 4 + 4].copy_from_slice(&((bf as u32) << 16).to_le_bytes());
            }
            o
        }
        "f16_to_f32" => {
            if raw.len() % 2 != 0 {
                return Err(format!("f16_to_f32 requires even byte len, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                o[i * 4..i * 4 + 4].copy_from_slice(&f16_to_f32_exact(h).to_le_bytes());
            }
            o
        }
        "bf16_to_f16" => {
            if raw.len() % 2 != 0 {
                return Err(format!("bf16_to_f16 requires even byte len, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 2];
            for i in 0..n {
                let bf = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                let h = f32_to_f16_rn(bf16_to_f32(bf)).to_le_bytes();
                o[i * 2] = h[0];
                o[i * 2 + 1] = h[1];
            }
            o
        }
        "f32_to_f16" => {
            if raw.len() % 4 != 0 {
                return Err(format!("f32_to_f16 requires len % 4 == 0, got {}", raw.len()));
            }
            let n = raw.len() / 4;
            let mut o = vec![0u8; n * 2];
            for i in 0..n {
                let f = f32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
                let h = f32_to_f16_rn(f).to_le_bytes();
                o[i * 2] = h[0];
                o[i * 2 + 1] = h[1];
            }
            o
        }
        "neg_exp_f32" => {
            if raw.len() % 4 != 0 {
                return Err(format!("neg_exp_f32 requires len % 4 == 0, got {}", raw.len()));
            }
            let n = raw.len() / 4;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let f = f32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
                o[i * 4..i * 4 + 4].copy_from_slice(&(-f.exp()).to_le_bytes());
            }
            o
        }
        "neg_exp_bf16_to_f32" => {
            if raw.len() % 2 != 0 {
                return Err(format!("neg_exp_bf16_to_f32 requires even len, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let bf = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                o[i * 4..i * 4 + 4].copy_from_slice(&(-bf16_to_f32(bf).exp()).to_le_bytes());
            }
            o
        }
        "neg_exp_f16_to_f32" => {
            if raw.len() % 2 != 0 {
                return Err(format!("neg_exp_f16_to_f32 requires even len, got {}", raw.len()));
            }
            let n = raw.len() / 2;
            let mut o = vec![0u8; n * 4];
            for i in 0..n {
                let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                o[i * 4..i * 4 + 4].copy_from_slice(&(-f16_to_f32_exact(h).exp()).to_le_bytes());
            }
            o
        }
        other => return Err(format!("unsupported safetensors transform '{}'", other)),
    };

    if dst_size > 0 {
        if out.len() > dst_size {
            return Err(format!(
                "transformed safetensors payload {}B exceeds dst_size {}B (transform='{}')",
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

// ---------------------------------------------------------------------------
// Multi-Shard `.safetensors` Header Parser & Parallel `pread` Store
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
        let root = json::parse(hdr_str)?;
        let entries = root.as_obj()?;
        let data_base = 8u64 + hdr_len as u64;
        let mut tensors = HashMap::with_capacity(entries.len());

        for (k, v) in entries {
            if k == "__metadata__" {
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
        Self::open_files(dir, &shards)
    }

    pub fn open_files(dir: &Path, shard_paths: &[PathBuf]) -> Result<Self, String> {
        let mut shards = Vec::new();
        let mut tensors = HashMap::new();
        for sp in shard_paths {
            if !sp.is_file() {
                continue;
            }
            let sf = SafetensorsFile::open_header(sp)?;
            tensors.extend(sf.tensors);
            shards.push(sp.clone());
        }
        if shards.is_empty() {
            return Err(format!("no readable safetensors shards found in {:?}", dir));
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

/// One safetensors weight load job (either direct shard+offset or tensor name(s) + optional cast/transform).
pub struct SafetensorLoadJob {
    pub tensors: Vec<String>,
    pub shard: Option<String>,
    pub byte_offset: u64,
    pub nbytes: usize,
    pub src_dtype: Option<String>,
    pub dst_dtype: Option<String>,
    pub transform: String,
    pub dst_ptr: *mut u8,
    pub dst_size: usize,
    pub is_vram_rebar: bool,
}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

pub struct ParallelSafetensorsLoader {
    files: HashMap<PathBuf, Arc<File>>,
    pub workers: usize,
}

impl ParallelSafetensorsLoader {
    pub fn new(store: &SafetensorsStore, workers: usize) -> Result<Self, String> {
        let mut files = HashMap::with_capacity(store.shards.len());
        for sp in &store.shards {
            let f = File::open(sp).map_err(|e| format!("open shard {:?}: {}", sp, e))?;
            fadvise_seq(&f);
            files.insert(sp.clone(), Arc::new(f));
        }
        Ok(Self {
            files,
            workers: workers.max(1),
        })
    }

    fn get_file(&self, path: &Path) -> Result<Arc<File>, String> {
        if let Some(f) = self.files.get(path) {
            return Ok(Arc::clone(f));
        }
        let f = File::open(path).map_err(|e| format!("open shard {:?}: {}", path, e))?;
        Ok(Arc::new(f))
    }

    /// Execute all queued safetensors load jobs in ascending NVMe LBA order across `workers` threads.
    ///
    /// # Safety
    /// Every job's `dst_ptr` must be valid & writable for `dst_size` bytes and disjoint across jobs.
    pub unsafe fn load_jobs(
        &self,
        store: &SafetensorsStore,
        jobs: &[SafetensorLoadJob],
    ) -> Result<usize, String> {
        if jobs.is_empty() {
            return Ok(0);
        }

        struct ResolvedSlice {
            shard: PathBuf,
            abs_off: u64,
            nbytes: usize,
        }
        struct ResolvedJob {
            slices: Vec<ResolvedSlice>,
            transform: String,
            dst: SendMutPtr,
            dst_size: usize,
            is_vram_rebar: bool,
            sort_shard: PathBuf,
            sort_off: u64,
            total_src_bytes: usize,
        }

        let mut resolved = Vec::with_capacity(jobs.len());
        let mut total_bytes = 0usize;

        for j in jobs {
            let mut slices = Vec::new();
            let mut detected_src_dtype = j.src_dtype.clone();
            let mut sum_src = 0usize;

            if let Some(ref shard_name) = j.shard {
                if j.tensors.is_empty() {
                    let sp = if Path::new(shard_name).is_absolute() {
                        PathBuf::from(shard_name)
                    } else {
                        store.dir.join(shard_name)
                    };
                    let n = if j.nbytes > 0 { j.nbytes } else { j.dst_size };
                    slices.push(ResolvedSlice {
                        shard: sp,
                        abs_off: j.byte_offset,
                        nbytes: n,
                    });
                    sum_src = n;
                }
            }

            if slices.is_empty() {
                if j.tensors.is_empty() {
                    return Err("safetensors_binding requires either 'tensor(s)' or 'shard'+'byte_offset'".to_string());
                }
                for tname in &j.tensors {
                    let info = store
                        .tensors
                        .get(tname)
                        .ok_or_else(|| format!("safetensors missing tensor '{}'", tname))?;
                    if detected_src_dtype.is_none() {
                        detected_src_dtype = Some(info.dtype.clone());
                    }
                    let (off_in, take) = if j.tensors.len() == 1
                        && resolve_transform(&j.transform, detected_src_dtype.as_deref(), j.dst_dtype.as_deref()) == "none"
                    {
                        let o = j.byte_offset as usize;
                        if o > info.nbytes {
                            return Err(format!("byte_offset {} > tensor '{}' size {}", o, tname, info.nbytes));
                        }
                        let max_rem = info.nbytes - o;
                        let n = if j.nbytes == 0 { max_rem } else { j.nbytes.min(max_rem) };
                        (o, n)
                    } else {
                        (0, info.nbytes)
                    };
                    slices.push(ResolvedSlice {
                        shard: info.shard_path.clone(),
                        abs_off: info.abs_offset + off_in as u64,
                        nbytes: take,
                    });
                    sum_src += take;
                }
            }

            let eff_transform = resolve_transform(
                &j.transform,
                detected_src_dtype.as_deref(),
                j.dst_dtype.as_deref(),
            );
            let sort_shard = slices[0].shard.clone();
            let sort_off = slices[0].abs_off;
            total_bytes += sum_src;
            resolved.push(ResolvedJob {
                slices,
                transform: eff_transform,
                dst: SendMutPtr(j.dst_ptr),
                dst_size: j.dst_size,
                is_vram_rebar: j.is_vram_rebar,
                sort_shard,
                sort_off,
                total_src_bytes: sum_src,
            });
        }

        resolved.sort_unstable_by(|a, b| {
            a.sort_shard
                .cmp(&b.sort_shard)
                .then_with(|| a.sort_off.cmp(&b.sort_off))
        });

        let next = AtomicUsize::new(0);
        let n_workers = self.workers.min(resolved.len()).max(1);
        let mut results: Vec<Result<(), String>> = Vec::with_capacity(n_workers);

        thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                let nc = &next;
                let res_ref = &resolved;
                handles.push(sc.spawn(move || -> Result<(), String> {
                    let mut stage = vec![0u8; STAGE_CHUNK];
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
                                            format!("pread {:?}@{}: {}", sl.shard, sl.abs_off + done as u64, e)
                                        })?;
                                    std::ptr::copy_nonoverlapping(
                                        stage.as_ptr(),
                                        item.dst.0.add(done),
                                        chunk,
                                    );
                                    done += chunk;
                                }
                            } else {
                                let dst_slice = std::slice::from_raw_parts_mut(item.dst.0, copy_len);
                                f.read_exact_at(dst_slice, sl.abs_off).map_err(|e| {
                                    format!("pread {:?}@{}: {}", sl.shard, sl.abs_off, e)
                                })?;
                            }
                            if copy_len < item.dst_size {
                                std::ptr::write_bytes(
                                    item.dst.0.add(copy_len),
                                    0u8,
                                    item.dst_size - copy_len,
                                );
                            }
                            if copy_len >= 1024 * 1024 {
                                fadvise_dontneed(&f, sl.abs_off, copy_len);
                            }
                        } else {
                            raw_buf.clear();
                            raw_buf.resize(item.total_src_bytes, 0u8);
                            let mut cur = 0usize;
                            for sl in &item.slices {
                                let f = self.get_file(&sl.shard)?;
                                f.read_exact_at(&mut raw_buf[cur..cur + sl.nbytes], sl.abs_off)
                                    .map_err(|e| format!("pread {:?}@{}: {}", sl.shard, sl.abs_off, e))?;
                                if sl.nbytes >= 1024 * 1024 {
                                    fadvise_dontneed(&f, sl.abs_off, sl.nbytes);
                                }
                                cur += sl.nbytes;
                            }
                            let payload = transform_safetensor_bytes(&raw_buf, &item.transform, item.dst_size)?;
                            std::ptr::copy_nonoverlapping(payload.as_ptr(), item.dst.0, payload.len());
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                results.push(h.join().unwrap_or_else(|_| Err("safetensors worker panicked".to_string())));
            }
        });

        for r in results {
            r?;
        }
        fence(Ordering::Release);
        Ok(total_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut hdr = String::from("{");
        let mut off = 0usize;
        let mut payload = Vec::new();
        for (i, (name, dtype, shape, data)) in tensors.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let s_str: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            let o1 = off + data.len();
            hdr.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                name,
                dtype,
                s_str.join(","),
                off,
                o1
            ));
            off = o1;
            payload.extend_from_slice(data);
        }
        hdr.push('}');
        let hdr_bytes = hdr.as_bytes();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
        f.sync_all().unwrap();
    }

    #[test]
    fn test_safetensors_loader_and_dtype_casts() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("nemochonk_st_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();

        let vals = [0.0f32, 1.0, -2.5, 3.25];
        let bf16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let f16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| f32_to_f16_rn(*v).to_le_bytes())
            .collect();
        let i16_bytes: Vec<u8> = [10i16, -20, 300, -4096]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u8_bytes = vec![1u8, 2, 3, 4, 250, 255];

        write_safetensors(
            &dir.join("model-00001-of-00002.safetensors"),
            &[
                ("norm.weight", "BF16", &[4], &bf16_bytes),
                ("gate.weight", "F16", &[4], &f16_bytes),
            ],
        );
        write_safetensors(
            &dir.join("model-00002-of-00002.safetensors"),
            &[
                ("proj.trellis", "I16", &[4], &i16_bytes),
                ("raw.u8", "U8", &[6], &u8_bytes),
            ],
        );

        let store = SafetensorsStore::open_dir(&dir).unwrap();
        assert_eq!(store.shards.len(), 2);
        assert_eq!(store.tensors.len(), 4);
        let loader = ParallelSafetensorsLoader::new(&store, 4).unwrap();

        let mut dst_bf16_f32 = vec![0u8; 16];
        let mut dst_f16_f32 = vec![0u8; 16];
        let mut dst_i16 = vec![0u8; 8];
        let mut dst_u8 = vec![0u8; 6];
        let mut dst_neg_exp = vec![0u8; 16];

        let jobs = vec![
            SafetensorLoadJob {
                tensors: vec!["norm.weight".to_string()],
                shard: None,
                byte_offset: 0,
                nbytes: 16,
                src_dtype: Some("BF16".to_string()),
                dst_dtype: Some("F32".to_string()),
                transform: "none".to_string(),
                dst_ptr: dst_bf16_f32.as_mut_ptr(),
                dst_size: dst_bf16_f32.len(),
                is_vram_rebar: false,
            },
            SafetensorLoadJob {
                tensors: vec!["gate.weight".to_string()],
                shard: None,
                byte_offset: 0,
                nbytes: 16,
                src_dtype: Some("F16".to_string()),
                dst_dtype: Some("F32".to_string()),
                transform: "none".to_string(),
                dst_ptr: dst_f16_f32.as_mut_ptr(),
                dst_size: dst_f16_f32.len(),
                is_vram_rebar: true,
            },
            SafetensorLoadJob {
                tensors: vec!["proj.trellis".to_string()],
                shard: None,
                byte_offset: 0,
                nbytes: 8,
                src_dtype: Some("I16".to_string()),
                dst_dtype: Some("I16".to_string()),
                transform: "none".to_string(),
                dst_ptr: dst_i16.as_mut_ptr(),
                dst_size: dst_i16.len(),
                is_vram_rebar: true,
            },
            SafetensorLoadJob {
                tensors: vec!["raw.u8".to_string()],
                shard: None,
                byte_offset: 0,
                nbytes: 6,
                src_dtype: Some("U8".to_string()),
                dst_dtype: Some("U8".to_string()),
                transform: "none".to_string(),
                dst_ptr: dst_u8.as_mut_ptr(),
                dst_size: dst_u8.len(),
                is_vram_rebar: false,
            },
            SafetensorLoadJob {
                tensors: vec!["norm.weight".to_string()],
                shard: None,
                byte_offset: 0,
                nbytes: 16,
                src_dtype: Some("BF16".to_string()),
                dst_dtype: Some("F32".to_string()),
                transform: "neg_exp_bf16_to_f32".to_string(),
                dst_ptr: dst_neg_exp.as_mut_ptr(),
                dst_size: dst_neg_exp.len(),
                is_vram_rebar: false,
            },
        ];

        unsafe {
            loader.load_jobs(&store, &jobs).unwrap();
        }

        let got_bf: Vec<f32> = dst_bf16_f32
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let got_f16: Vec<f32> = dst_f16_f32
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let got_ne: Vec<f32> = dst_neg_exp
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        assert_eq!(got_bf, vals);
        assert_eq!(got_f16, vals);
        assert_eq!(dst_i16, i16_bytes);
        assert_eq!(dst_u8, u8_bytes);
        for (g, v) in got_ne.iter().zip(vals.iter()) {
            assert!((g - (-v.exp())).abs() < 1e-5);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
