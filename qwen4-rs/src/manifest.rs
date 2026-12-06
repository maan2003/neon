//! AOT `manifest.json` + `golden.json` loader, symbolic expression evaluator,
//! and kernarg layout / var_val patch engine.

#![allow(dead_code)]

use crate::json::{self, Json};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub enum SymExpr {
    Const(i64),
    Var { name: String, vmin: i64, vmax: i64 },
    Add(Box<SymExpr>, Box<SymExpr>),
    Sub(Box<SymExpr>, Box<SymExpr>),
    Mul(Box<SymExpr>, Box<SymExpr>),
    Idiv(Box<SymExpr>, Box<SymExpr>),
    Mod(Box<SymExpr>, Box<SymExpr>),
    Max(Box<SymExpr>, Box<SymExpr>),
    Cmplt(Box<SymExpr>, Box<SymExpr>),
    Cmpeq(Box<SymExpr>, Box<SymExpr>),
    Cmpne(Box<SymExpr>, Box<SymExpr>),
    And(Box<SymExpr>, Box<SymExpr>),
    Or(Box<SymExpr>, Box<SymExpr>),
    Shl(Box<SymExpr>, Box<SymExpr>),
    Shr(Box<SymExpr>, Box<SymExpr>),
    Where(Box<SymExpr>, Box<SymExpr>, Box<SymExpr>),
}

impl SymExpr {
    pub fn from_json(j: &Json) -> Result<Self, String> {
        let op = j.get("op")?.as_str()?;
        match op {
            "const" => Ok(SymExpr::Const(j.get("val")?.as_i64()?)),
            "var" => Ok(SymExpr::Var {
                name: j.get("name")?.as_str()?.to_string(),
                vmin: j.get_opt("vmin").and_then(|v| v.as_i64().ok()).unwrap_or(0),
                vmax: j.get_opt("vmax").and_then(|v| v.as_i64().ok()).unwrap_or(i64::MAX),
            }),
            "add" => Ok(SymExpr::Add(
                Box::new(Self::from_json(j.get("lhs")?)?),
                Box::new(Self::from_json(j.get("rhs")?)?),
            )),
            "sub" => Ok(SymExpr::Sub(
                Box::new(Self::from_json(j.get("lhs")?)?),
                Box::new(Self::from_json(j.get("rhs")?)?),
            )),
            "mul" => Ok(SymExpr::Mul(
                Box::new(Self::from_json(j.get("lhs")?)?),
                Box::new(Self::from_json(j.get("rhs")?)?),
            )),
            "idiv" => Ok(SymExpr::Idiv(
                Box::new(Self::from_json(j.get("lhs")?)?),
                Box::new(Self::from_json(j.get("rhs")?)?),
            )),
            "mod" => Ok(SymExpr::Mod(
                Box::new(Self::from_json(j.get("lhs")?)?),
                Box::new(Self::from_json(j.get("rhs")?)?),
            )),
            "max" => Ok(SymExpr::Max(
                Box::new(Self::from_json(j.get("lhs")?)?),
                Box::new(Self::from_json(j.get("rhs")?)?),
            )),
            "cmplt" => Ok(SymExpr::Cmplt(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "cmpeq" => Ok(SymExpr::Cmpeq(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "cmpne" => Ok(SymExpr::Cmpne(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "and" => Ok(SymExpr::And(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "or" => Ok(SymExpr::Or(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "shl" => Ok(SymExpr::Shl(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "shr" => Ok(SymExpr::Shr(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "where" => Ok(SymExpr::Where(
                Box::new(Self::from_json(j.get("cond")?)?),
                Box::new(Self::from_json(j.get("t")?)?),
                Box::new(Self::from_json(j.get("f")?)?),
            )),
            other => Err(format!("unsupported SymExpr op '{}'", other)),
        }
    }

    pub fn eval(&self, vars: &HashMap<String, i64>) -> Result<i64, String> {
        match self {
            SymExpr::Const(v) => Ok(*v),
            SymExpr::Var { name, .. } => vars
                .get(name)
                .copied()
                .ok_or_else(|| format!("missing runtime var '{}'", name)),
            SymExpr::Add(a, b) => Ok(a.eval(vars)? + b.eval(vars)?),
            SymExpr::Sub(a, b) => Ok(a.eval(vars)? - b.eval(vars)?),
            SymExpr::Mul(a, b) => Ok(a.eval(vars)? * b.eval(vars)?),
            SymExpr::Idiv(a, b) => Ok(a.eval(vars)? / b.eval(vars)?),
            SymExpr::Mod(a, b) => Ok(a.eval(vars)? % b.eval(vars)?),
            SymExpr::Max(a, b) => Ok(a.eval(vars)?.max(b.eval(vars)?)),
            SymExpr::Cmplt(a, b) => Ok(i64::from(a.eval(vars)? < b.eval(vars)?)),
            SymExpr::Cmpeq(a, b) => Ok(i64::from(a.eval(vars)? == b.eval(vars)?)),
            SymExpr::Cmpne(a, b) => Ok(i64::from(a.eval(vars)? != b.eval(vars)?)),
            SymExpr::And(a, b) => Ok(a.eval(vars)? & b.eval(vars)?),
            SymExpr::Or(a, b) => Ok(a.eval(vars)? | b.eval(vars)?),
            SymExpr::Shl(a, b) => Ok(a.eval(vars)?.wrapping_shl(b.eval(vars)? as u32)),
            SymExpr::Shr(a, b) => Ok(a.eval(vars)?.wrapping_shr(b.eval(vars)? as u32)),
            SymExpr::Where(c, t, f) => {
                if c.eval(vars)? != 0 {
                    t.eval(vars)
                } else {
                    f.eval(vars)
                }
            }
        }
    }

    pub fn is_dynamic(&self) -> bool {
        match self {
            SymExpr::Const(_) => false,
            SymExpr::Var { .. } => true,
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::Idiv(a, b)
            | SymExpr::Mod(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Cmplt(a, b)
            | SymExpr::Cmpeq(a, b)
            | SymExpr::Cmpne(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Or(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::Shr(a, b) => a.is_dynamic() || b.is_dynamic(),
            SymExpr::Where(c, t, f) => c.is_dynamic() || t.is_dynamic() || f.is_dynamic(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufBinding {
    pub tensor: String,
    pub byte_offset: u64,
    pub nbytes: usize,
    pub ggml_type: u32,
    pub realize_fp16: bool,
}

#[derive(Debug, Clone)]
pub struct RuntimeSlot {
    pub kind: String,   // moe_vram_bank | moe_ram_bank | moe_slot_map_vram | moe_slot_map_ram | moe_route_log | moe_lut | ple_input | kv_state | gdn_state | io_tokens | io_draft_tokens | io_verify_tokens | io_logits | io_hidden
    pub name: String,   // unique shared slot key across draft/verify/prefill
    pub layer: Option<usize>,
    pub shared: bool,
}

#[derive(Debug, Clone)]
pub struct FileBinding {
    pub path: String,
    pub offset: u64,
    pub nbytes: usize,
}

#[derive(Debug, Clone)]
pub struct SafetensorsBinding {
    /// One tensor (`"tensor": "..."`) or multiple tensors concatenated in order (`"tensors": [...]`).
    pub tensors: Vec<String>,
    pub byte_offset: u64,
    /// Output (or raw slice) byte length (`0` means full tensor(s) length).
    pub nbytes: usize,
    /// On-load transform: `"none"`, `"concat_f16"`, `"f16_to_q8_0"`, `"bf16_to_f16"`, `"f16_to_f32"`,
    /// `"f16_to_f32_add1"`, `"bf16_to_f32"`, `"bf16_to_f32_add1"`, `"neg_exp_bf16_to_f32"`.
    pub transform: String,
    /// Optional padded row count (e.g. `272` for `hc_down_inject` `[256+4 -> 272, 8192]` Q8_0).
    pub pad_rows: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct BufferMeta {
    pub id: usize,
    pub kind: String,
    pub slot: i64,
    pub device: String,
    pub size_bytes: usize,
    pub numel: usize,
    pub dtype: String,
    pub host: bool,
    pub uncached: bool,
    pub cpu_access: bool,
    pub role: String,
    pub init_file: Option<String>,
    pub gguf_binding: Option<GgufBinding>,
    pub file_binding: Option<FileBinding>,
    pub safetensors_binding: Option<SafetensorsBinding>,
    pub runtime_slot: Option<RuntimeSlot>,
}

#[derive(Debug, Clone)]
pub struct KernelMeta {
    pub sha256: String,
    pub name: String,
    pub arch: String,
    pub elf_file: String,
    pub elf_size: usize,
    pub image_size: usize,
    pub rodata_offset: u64,
    pub entry_point_offset: u64,
    pub kernarg_size: u32,
    pub lds_size: u32,
    pub private_size: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub wave32: bool,
    pub enable_dispatch_ptr: bool,
    pub enable_private_segment_sgpr: bool,
    pub use_count: usize,
}

#[derive(Debug, Clone)]
pub enum KernargEntry {
    BufPtr {
        offset: usize,
        buf_id: usize,
        byte_offset: u64,
    },
    Scalar {
        offset: usize,
        size: usize,
        dtype: String,
        expr: SymExpr,
    },
}

#[derive(Debug, Clone)]
pub enum ManifestOp {
    MemoryBarrier {
        device: String,
        queue: String,
    },
    ExecBarrier {
        device: String,
        queue: String,
    },
    Wait {
        device: String,
        queue: String,
        signal_slot: usize,
        value: u32,
    },
    Signal {
        device: String,
        queue: String,
        signal_slot: usize,
        value: u32,
    },
    Copy {
        device: String,
        queue: String,
        dst_buf: usize,
        dst_offset: u64,
        src_buf: usize,
        src_offset: u64,
        size_bytes: usize,
    },
    Dispatch {
        device: String,
        queue: String,
        kernel_sha: String,
        kernel_name: String,
        global_size: [SymExpr; 3],
        local_size: [u32; 3],
        kernarg_size: usize,
        kernargs: Vec<KernargEntry>,
    },
}

#[derive(Debug, Clone)]
pub struct CompletionSignal {
    pub device: String,
    pub queue: String,
    pub signal_slot: usize,
    pub value: u32,
}

#[derive(Debug, Clone)]
pub struct Manifest {
    pub name: String,
    pub devices: Vec<String>,
    pub num_signal_slots: usize,
    pub completion_signals: Vec<CompletionSignal>,
    pub var_defaults: HashMap<String, i64>,
    pub output_buf_ids: Vec<usize>,
    pub buffers: Vec<BufferMeta>,
    pub kernels: Vec<KernelMeta>,
    pub ops: Vec<ManifestOp>,
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
        let root = json::parse(&txt)?;

        let name = root.get("name")?.as_str()?.to_string();
        let devices = root
            .get("devices")?
            .as_arr()?
            .iter()
            .map(|v| v.as_str().map(|s| s.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let num_signal_slots = root.get("num_signal_slots")?.as_u64()? as usize;

        let mut completion_signals = Vec::new();
        for cs in root.get("completion_signals")?.as_arr()? {
            completion_signals.push(CompletionSignal {
                device: cs.get("device")?.as_str()?.to_string(),
                queue: cs.get("queue")?.as_str()?.to_string(),
                signal_slot: cs.get("signal_slot")?.as_u64()? as usize,
                value: cs.get("value")?.as_u64()? as u32,
            });
        }

        let mut var_defaults = HashMap::new();
        for (k, v) in root.get("var_defaults")?.as_obj()? {
            var_defaults.insert(k.clone(), v.as_i64()?);
        }

        let mut output_buf_ids = Vec::new();
        if let Some(arr) = root.get_opt("output_buf_ids") {
            for v in arr.as_arr()? {
                output_buf_ids.push(v.as_u64()? as usize);
            }
        }

        let mut buffers = Vec::new();
        for b in root.get("buffers")?.as_arr()? {
            buffers.push(BufferMeta {
                id: b.get("id")?.as_u64()? as usize,
                kind: b.get("kind")?.as_str()?.to_string(),
                slot: b.get("slot")?.as_i64()?,
                device: b.get("device")?.as_str()?.to_string(),
                size_bytes: b.get("size_bytes")?.as_u64()? as usize,
                numel: b.get("numel")?.as_u64()? as usize,
                dtype: b.get("dtype")?.as_str()?.to_string(),
                host: b.get("host")?.as_bool()?,
                uncached: b.get("uncached")?.as_bool()?,
                cpu_access: b.get("cpu_access")?.as_bool()?,
                role: b.get("role")?.as_str()?.to_string(),
                init_file: b.get_opt("init_file").and_then(|x| x.as_str().ok()).map(|s| s.to_string()),
                gguf_binding: match b.get_opt("gguf_binding") {
                    Some(gb) => Some(GgufBinding {
                        tensor: gb.get("tensor")?.as_str()?.to_string(),
                        byte_offset: gb.get_opt("byte_offset").and_then(|v| v.as_u64().ok()).unwrap_or(0),
                        nbytes: gb.get("nbytes")?.as_u64()? as usize,
                        ggml_type: gb.get_opt("ggml_type").and_then(|v| v.as_u64().ok()).unwrap_or(0) as u32,
                        realize_fp16: gb.get_opt("realize_fp16").and_then(|v| v.as_bool().ok()).unwrap_or(false),
                    }),
                    None => None,
                },
                file_binding: match b.get_opt("file_binding") {
                    Some(fb) => Some(FileBinding {
                        path: fb.get("path")?.as_str()?.to_string(),
                        offset: fb.get("offset")?.as_u64()?,
                        nbytes: fb.get("nbytes")?.as_u64()? as usize,
                    }),
                    None => None,
                },
                safetensors_binding: match b.get_opt("safetensors_binding") {
                    Some(sb) => {
                        let mut tensors = Vec::new();
                        if let Some(arr) = sb.get_opt("tensors") {
                            for t in arr.as_arr()? {
                                tensors.push(t.as_str()?.to_string());
                            }
                        } else if let Some(t) = sb.get_opt("tensor") {
                            tensors.push(t.as_str()?.to_string());
                        } else {
                            return Err("safetensors_binding requires 'tensor' or 'tensors'".to_string());
                        }
                        if tensors.is_empty() {
                            return Err("safetensors_binding 'tensors' must be non-empty".to_string());
                        }
                        Some(SafetensorsBinding {
                            tensors,
                            byte_offset: sb.get_opt("byte_offset").and_then(|v| v.as_u64().ok()).unwrap_or(0),
                            nbytes: sb.get_opt("nbytes").and_then(|v| v.as_u64().ok()).unwrap_or(0) as usize,
                            transform: sb
                                .get_opt("transform")
                                .and_then(|v| v.as_str().ok())
                                .unwrap_or("none")
                                .to_string(),
                            pad_rows: sb
                                .get_opt("pad_rows")
                                .and_then(|v| v.as_u64().ok())
                                .map(|x| x as usize),
                        })
                    }
                    None => None,
                },
                runtime_slot: match b.get_opt("runtime_slot") {
                    Some(rs) => Some(RuntimeSlot {
                        kind: rs.get("kind")?.as_str()?.to_string(),
                        name: rs.get("name")?.as_str()?.to_string(),
                        layer: rs.get_opt("layer").and_then(|v| v.as_u64().ok()).map(|x| x as usize),
                        shared: rs.get_opt("shared").and_then(|v| v.as_bool().ok()).unwrap_or(true),
                    }),
                    None => None,
                },
            });
        }

        let mut kernels = Vec::new();
        for k in root.get("kernels")?.as_arr()? {
            kernels.push(KernelMeta {
                sha256: k.get("sha256")?.as_str()?.to_string(),
                name: k.get("name")?.as_str()?.to_string(),
                arch: k.get("arch")?.as_str()?.to_string(),
                elf_file: k.get("elf_file")?.as_str()?.to_string(),
                elf_size: k.get("elf_size")?.as_u64()? as usize,
                image_size: k.get("image_size")?.as_u64()? as usize,
                rodata_offset: k.get("rodata_offset")?.as_u64()?,
                entry_point_offset: k.get("entry_point_offset")?.as_u64()?,
                kernarg_size: k.get("kernarg_size")?.as_u64()? as u32,
                lds_size: k.get("lds_size")?.as_u64()? as u32,
                private_size: k.get("private_size")?.as_u64()? as u32,
                rsrc1: k.get("rsrc1")?.as_u64()? as u32,
                rsrc2: k.get("rsrc2")?.as_u64()? as u32,
                rsrc3: k.get("rsrc3")?.as_u64()? as u32,
                wave32: k.get("wave32")?.as_bool()?,
                enable_dispatch_ptr: k.get("enable_dispatch_ptr")?.as_u64()? != 0,
                enable_private_segment_sgpr: k.get("enable_private_segment_sgpr")?.as_u64()? != 0,
                use_count: k.get_opt("use_count").and_then(|v| v.as_u64().ok()).unwrap_or(1) as usize,
            });
        }

        let mut ops = Vec::new();
        for o in root.get("ops")?.as_arr()? {
            let op_name = o.get("op")?.as_str()?;
            let device = o.get("device")?.as_str()?.to_string();
            let queue = o.get("queue")?.as_str()?.to_string();
            match op_name {
                "memory_barrier" => ops.push(ManifestOp::MemoryBarrier { device, queue }),
                "exec_barrier" => ops.push(ManifestOp::ExecBarrier { device, queue }),
                "wait" => ops.push(ManifestOp::Wait {
                    device,
                    queue,
                    signal_slot: o.get("signal_slot")?.as_u64()? as usize,
                    value: o.get("value")?.as_u64()? as u32,
                }),
                "signal" => ops.push(ManifestOp::Signal {
                    device,
                    queue,
                    signal_slot: o.get("signal_slot")?.as_u64()? as usize,
                    value: o.get("value")?.as_u64()? as u32,
                }),
                "copy" => ops.push(ManifestOp::Copy {
                    device,
                    queue,
                    dst_buf: o.get("dst_buf")?.as_u64()? as usize,
                    dst_offset: o.get("dst_offset")?.as_u64()?,
                    src_buf: o.get("src_buf")?.as_u64()? as usize,
                    src_offset: o.get("src_offset")?.as_u64()?,
                    size_bytes: o.get("size_bytes")?.as_u64()? as usize,
                }),
                "dispatch" => {
                    let g_arr = o.get("global_size")?.as_arr()?;
                    if g_arr.len() != 3 {
                        return Err("global_size must have 3 elements".to_string());
                    }
                    let global_size = [
                        SymExpr::from_json(&g_arr[0])?,
                        SymExpr::from_json(&g_arr[1])?,
                        SymExpr::from_json(&g_arr[2])?,
                    ];
                    let l_arr = o.get("local_size")?.as_arr()?;
                    if l_arr.len() != 3 {
                        return Err("local_size must have 3 elements".to_string());
                    }
                    let local_size = [
                        l_arr[0].as_u64()? as u32,
                        l_arr[1].as_u64()? as u32,
                        l_arr[2].as_u64()? as u32,
                    ];
                    let mut kernargs = Vec::new();
                    for ka in o.get("kernargs")?.as_arr()? {
                        let offset = ka.get("offset")?.as_u64()? as usize;
                        match ka.get("kind")?.as_str()? {
                            "buf_ptr" => kernargs.push(KernargEntry::BufPtr {
                                offset,
                                buf_id: ka.get("buf_id")?.as_u64()? as usize,
                                byte_offset: ka.get("byte_offset")?.as_u64()?,
                            }),
                            "const" | "expr" => kernargs.push(KernargEntry::Scalar {
                                offset,
                                size: ka.get("size")?.as_u64()? as usize,
                                dtype: ka.get("dtype")?.as_str()?.to_string(),
                                expr: SymExpr::from_json(ka.get("expr")?)?,
                            }),
                            other => return Err(format!("unknown kernarg kind '{}'", other)),
                        }
                    }
                    ops.push(ManifestOp::Dispatch {
                        device,
                        queue,
                        kernel_sha: o.get("kernel")?.as_str()?.to_string(),
                        kernel_name: o.get("kernel_name")?.as_str()?.to_string(),
                        global_size,
                        local_size,
                        kernarg_size: o.get("kernarg_size")?.as_u64()? as usize,
                        kernargs,
                    });
                }
                other => return Err(format!("unknown manifest op '{}'", other)),
            }
        }

        Ok(Self {
            name,
            devices,
            num_signal_slots,
            completion_signals,
            var_defaults,
            output_buf_ids,
            buffers,
            kernels,
            ops,
        })
    }
}

/// Write a scalar value into a kernarg slice at `offset` matching its byte size.
pub fn write_scalar_le(dst: &mut [u8], offset: usize, size: usize, val: i64) -> Result<(), String> {
    if offset + size > dst.len() {
        return Err(format!("kernarg write {}+{} exceeds {} bytes", offset, size, dst.len()));
    }
    match size {
        1 => dst[offset] = val as u8,
        2 => dst[offset..offset + 2].copy_from_slice(&(val as i16).to_le_bytes()),
        4 => dst[offset..offset + 4].copy_from_slice(&(val as i32).to_le_bytes()),
        8 => dst[offset..offset + 8].copy_from_slice(&val.to_le_bytes()),
        _ => return Err(format!("unsupported scalar kernarg size {}", size)),
    }
    Ok(())
}

/// Encode a single dispatch's kernarg buffer from concrete buffer VAs + runtime `var_vals`.
pub fn pack_kernargs(
    kernarg_size: usize,
    entries: &[KernargEntry],
    buf_vas: &[u64],
    vars: &HashMap<String, i64>,
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; kernarg_size];
    for entry in entries {
        match entry {
            KernargEntry::BufPtr { offset, buf_id, byte_offset } => {
                let va = buf_vas
                    .get(*buf_id)
                    .ok_or_else(|| format!("buf_id {} out of range", buf_id))?
                    + byte_offset;
                out[*offset..*offset + 8].copy_from_slice(&va.to_le_bytes());
            }
            KernargEntry::Scalar { offset, size, expr, .. } => {
                let v = expr.eval(vars)?;
                write_scalar_le(&mut out, *offset, *size, v)?;
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct GoldenCase {
    pub vars: HashMap<String, i64>,
    pub expected_f32: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct GoldenFile {
    pub output_buf_id: usize,
    pub numel: usize,
    pub cases: Vec<GoldenCase>,
}

impl GoldenFile {
    pub fn load(path: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
        let root = json::parse(&txt)?;
        let output_buf_id = root.get("output_buf_id")?.as_u64()? as usize;
        let numel = root.get("numel")?.as_u64()? as usize;
        let mut cases = Vec::new();
        for c in root.get("cases")?.as_arr()? {
            let mut vars = HashMap::new();
            for (k, v) in c.get("vars")?.as_obj()? {
                vars.insert(k.clone(), v.as_i64()?);
            }
            let expected_f32 = c
                .get("expected_f32")?
                .as_arr()?
                .iter()
                .map(|x| x.as_f64().map(|f| f as f32))
                .collect::<Result<Vec<_>, _>>()?;
            cases.push(GoldenCase { vars, expected_f32 });
        }
        Ok(Self { output_buf_id, numel, cases })
    }
}

#[derive(Debug, Clone)]
pub struct SharedSlotSpec {
    pub name: String,
    pub kind: String,
    pub device: String,
    pub size_bytes: usize,
    pub host: bool,
    pub uncached: bool,
    pub cpu_access: bool,
}

#[derive(Debug, Clone)]
pub struct MoeBankProjSpec {
    pub idx: usize,
    pub name: String,
    pub ggml_type: u32,
    pub expert_bytes: usize,
    pub vram_slot: String,
    pub ram_slot: String,
    pub exl3_k: Option<f64>,
    pub hf_proj: Option<String>,
}

#[derive(Debug, Clone)]
pub struct MoeBankSpec {
    pub group_id: usize,
    pub layer_ids: Vec<usize>,
    pub n_vram_slots: usize,
    pub n_ram_slots: usize,
    pub n_spare_ram_slots: usize,
    pub vram_device: String,
    pub ram_device: String,
    pub projs: Vec<MoeBankProjSpec>,
    /// Optional source format (`None` / `"gguf"` for GGUF, `"exl3_packed_proj"` for EXL3 `[trellis|suh|svh]`).
    pub source_format: Option<String>,
    /// Optional tensor prefix template for EXL3 MoE (default `"model.language_model.layers.{L}.mlp.experts.{E}"`).
    pub tensor_prefix: Option<String>,
    /// Optional EXL3 bitwidth (e.g. `3.5`, `3.0`, `4.0`).
    pub exl3_k: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct PleSpec {
    pub tensor: String,
    pub layers: Vec<usize>,
    pub multipliers: Vec<u64>,
    pub vocab_sizes: Vec<u64>,
    pub offset: u64,
    pub pad: i32,
    pub cut_at_pad: bool,
    pub row_bytes: usize,
    /// Optional PLE format (`None` / `"gguf"` for GGUF IQ4_NL, `"exl3_ngram_trellis"` for EXL3).
    pub format: Option<String>,
    /// Optional PLE file name relative to model dir (default `"ngram_embedding.safetensors"`).
    pub file: Option<String>,
    /// Optional absolute path emitted by `exl3_ple_meta` (fallback if `file` not inside `model_dir`).
    pub path: Option<String>,
    /// Optional decoded staging dtype (`"f32"` / `"f16"` / `"raw"`, e.g. `"f32"` for `Exl3NgramPLETable`).
    pub decoded_dtype: Option<String>,
    /// Optional decoded row bytes (e.g. `512` for `f32` `head_dim=128`).
    pub decoded_row_bytes: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct KBundleSpec {
    pub n_draft: usize,
    pub draft_dir: String,
    pub draft_greedy_dir: Option<String>,
    pub verify_dir: String,
    pub verify_sparse_dir: Option<String>,
    pub verify_greedy_dir: Option<String>,
    pub verify_greedy_sparse_dir: Option<String>,
    pub commit_decode_dir: Option<String>,
    pub rewind_dirs: HashMap<usize, String>,
}

pub struct EngineManifest {
    pub name: String,
    pub drafter: String,
    pub dim: usize,
    pub n_layers: usize,
    pub n_experts: usize,
    pub k_active: usize,
    pub n_draft: usize,
    pub vocab_size: usize,
    pub max_context: usize,
    pub kv_device: String,
    pub chunk_size: usize,
    pub sparse_chunk_size: usize,
    pub tail_chunk_size: usize,
    pub qsa_sparse_threshold: usize,
    pub qsa_kpool: usize,
    pub dynamic_k_choices: Vec<usize>,
    pub dynamic_k_thresh: f64,
    pub dflash_kv_window: usize,
    pub selector_top_k: usize,
    pub compact_m: usize,
    pub prefill_dir: Option<String>,
    pub prefill_sparse_dir: Option<String>,
    pub prefill_tail_dir: Option<String>,
    pub prefill_tail_sparse_dir: Option<String>,
    pub project_last_dir: Option<String>,
    pub commit_prefill_dir: Option<String>,
    pub commit_prefill_sparse_dir: Option<String>,
    pub commit_prefill_tail_dir: Option<String>,
    pub commit_decode_dir: Option<String>,
    /// Optional `v6` DDTree lossless tree-verify fields (`0` / `None` on linear `v1..v5` bundles).
    pub tree_verify_t: usize,
    pub draft_tree_dir: Option<String>,
    pub verify_tree_dir: Option<String>,
    pub verify_tree_sparse_dir: Option<String>,
    pub commit_leaf_dir: Option<String>,
    pub commit_leaf_sparse_dir: Option<String>,
    pub commit_decode_tree_dir: Option<String>,
    /// Optional `T=6` DDTree bundle fields (`0` / `None` on `v1..v6` bundles).
    pub tree_verify_t6: usize,
    pub draft_tree_t6_dir: Option<String>,
    pub verify_tree_t6_dir: Option<String>,
    pub verify_tree_sparse_t6_dir: Option<String>,
    pub commit_leaf_t6_dir: Option<String>,
    pub commit_leaf_sparse_t6_dir: Option<String>,
    pub commit_decode_tree_t6_dir: Option<String>,
    /// Optional `T=4` DDTree bundle fields (`0` / `None` on `v1..v6b` bundles).
    pub tree_verify_t4: usize,
    pub draft_tree_t4_dir: Option<String>,
    pub verify_tree_t4_dir: Option<String>,
    pub verify_tree_sparse_t4_dir: Option<String>,
    pub commit_leaf_t4_dir: Option<String>,
    pub commit_leaf_sparse_t4_dir: Option<String>,
    pub commit_decode_tree_t4_dir: Option<String>,
    pub draft_dir: String,
    pub draft_dirs: HashMap<usize, String>,
    pub draft_greedy_dir: Option<String>,
    pub verify_dir: String,
    pub verify_sparse_dir: Option<String>,
    pub verify_greedy_dir: Option<String>,
    pub verify_greedy_sparse_dir: Option<String>,
    pub rewind_dirs: HashMap<usize, String>,
    pub k_bundles: HashMap<usize, KBundleSpec>,
    pub shared_slots: Vec<SharedSlotSpec>,
    pub moe_banks: Vec<MoeBankSpec>,
    pub ple: Option<PleSpec>,
    /// Optional weight format (`None` / `"gguf"` vs `"exl3_safetensors"`).
    pub weight_format: Option<String>,
    /// Optional default EXL3 safetensors directory path emitted by exporter.
    pub exl3_dir: Option<String>,
    /// Optional EXL3 token embedding key prefix (default `"model.language_model.embed_tokens"`).
    pub embed_key: Option<String>,
}

impl EngineManifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
        let root = json::parse(&txt)?;
        let mut shared_slots = Vec::new();
        if let Some(arr) = root.get_opt("shared_slots") {
            for s in arr.as_arr()? {
                shared_slots.push(SharedSlotSpec {
                    name: s.get("name")?.as_str()?.to_string(),
                    kind: s.get("kind")?.as_str()?.to_string(),
                    device: s.get("device")?.as_str()?.to_string(),
                    size_bytes: s.get("size_bytes")?.as_u64()? as usize,
                    host: s.get_opt("host").and_then(|v| v.as_bool().ok()).unwrap_or(false)
                        || s.get("device")?.as_str()?.ends_with(":host"),
                    uncached: s.get_opt("uncached").and_then(|v| v.as_bool().ok()).unwrap_or(false),
                    cpu_access: s.get_opt("cpu_access").and_then(|v| v.as_bool().ok()).unwrap_or(true),
                });
            }
        }
        let draft_dir = root.get("draft_dir")?.as_str()?.to_string();
        let mut draft_dirs = HashMap::new();
        if let Some(obj) = root.get_opt("draft_dirs") {
            for (k, v) in obj.as_obj()? {
                if let Ok(sl) = k.parse::<usize>() {
                    draft_dirs.insert(sl, v.as_str()?.to_string());
                }
            }
        }
        if draft_dirs.is_empty() {
            draft_dirs.insert(1, draft_dir.clone());
        }
        let mut rewind_dirs = HashMap::new();
        if let Some(obj) = root.get_opt("rewind_dirs") {
            for (k, v) in obj.as_obj()? {
                if let Ok(nk) = k.parse::<usize>() {
                    rewind_dirs.insert(nk, v.as_str()?.to_string());
                }
            }
        }
        let mut moe_banks = Vec::new();
        if let Some(arr) = root.get_opt("moe_banks") {
            for b in arr.as_arr()? {
                let mut layer_ids = Vec::new();
                for l in b.get("layer_ids")?.as_arr()? {
                    layer_ids.push(l.as_u64()? as usize);
                }
                let mut projs = Vec::new();
                for p in b.get("projs")?.as_arr()? {
                    projs.push(MoeBankProjSpec {
                        idx: p.get("idx")?.as_u64()? as usize,
                        name: p.get("name")?.as_str()?.to_string(),
                        ggml_type: p.get("ggml_type")?.as_u64()? as u32,
                        expert_bytes: p.get("expert_bytes")?.as_u64()? as usize,
                        vram_slot: p.get("vram_slot")?.as_str()?.to_string(),
                        ram_slot: p.get("ram_slot")?.as_str()?.to_string(),
                        exl3_k: p.get_opt("exl3_k").and_then(|v| v.as_f64().ok()),
                        hf_proj: p.get_opt("hf_proj").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
                    });
                }
                moe_banks.push(MoeBankSpec {
                    group_id: b.get("group_id")?.as_u64()? as usize,
                    layer_ids,
                    n_vram_slots: b.get("n_vram_slots")?.as_u64()? as usize,
                    n_ram_slots: b.get("n_ram_slots")?.as_u64()? as usize,
                    n_spare_ram_slots: b
                        .get_opt("n_spare_ram_slots")
                        .and_then(|v| v.as_u64().ok())
                        .unwrap_or(0) as usize,
                    vram_device: b
                        .get_opt("vram_device")
                        .and_then(|v| v.as_str().ok())
                        .unwrap_or("AMD:0")
                        .to_string(),
                    ram_device: b
                        .get_opt("ram_device")
                        .and_then(|v| v.as_str().ok())
                        .unwrap_or("AMD:1")
                        .to_string(),
                    projs,
                    source_format: b
                        .get_opt("source_format")
                        .and_then(|v| v.as_str().ok())
                        .map(|s| s.to_string()),
                    tensor_prefix: b
                        .get_opt("tensor_prefix")
                        .and_then(|v| v.as_str().ok())
                        .map(|s| s.to_string()),
                    exl3_k: b.get_opt("exl3_k").and_then(|v| v.as_f64().ok()),
                });
            }
        }
        let ple = if let Some(pj) = root.get_opt("ple") {
            let mut layers = Vec::new();
            for l in pj.get("layers")?.as_arr()? {
                layers.push(l.as_u64()? as usize);
            }
            let mut multipliers = Vec::new();
            for m in pj.get("multipliers")?.as_arr()? {
                multipliers.push(m.as_u64()?);
            }
            let mut vocab_sizes = Vec::new();
            for v in pj.get("vocab_sizes")?.as_arr()? {
                vocab_sizes.push(v.as_u64()?);
            }
            Some(PleSpec {
                tensor: pj
                    .get_opt("tensor")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("per_layer_token_embd.weight")
                    .to_string(),
                layers,
                multipliers,
                vocab_sizes,
                offset: pj.get_opt("offset").and_then(|v| v.as_u64().ok()).unwrap_or(0),
                pad: pj.get_opt("pad").and_then(|v| v.as_i64().ok()).unwrap_or(0) as i32,
                cut_at_pad: pj.get_opt("cut_at_pad").and_then(|v| v.as_bool().ok()).unwrap_or(true),
                row_bytes: pj.get_opt("row_bytes").and_then(|v| v.as_u64().ok()).unwrap_or(72) as usize,
                format: pj.get_opt("format").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
                file: pj.get_opt("file").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
                path: pj.get_opt("path").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
                decoded_dtype: pj.get_opt("decoded_dtype").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
                decoded_row_bytes: pj.get_opt("decoded_row_bytes").and_then(|v| v.as_u64().ok()).map(|x| x as usize),
            })
        } else {
            None
        };
        let n_draft = root.get("n_draft")?.as_u64()? as usize;
        let max_context = root
            .get_opt("max_context")
            .and_then(|v| v.as_u64().ok())
            .unwrap_or(4096) as usize;
        let kv_device = root
            .get_opt("kv_device")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("AMD:0")
            .to_string();
        let chunk_size = root
            .get_opt("chunk_size")
            .and_then(|v| v.as_u64().ok())
            .unwrap_or(64) as usize;
        let sparse_chunk_size = root
            .get_opt("sparse_chunk_size")
            .and_then(|v| v.as_u64().ok())
            .unwrap_or(chunk_size as u64) as usize;
        let tail_chunk_size = root
            .get_opt("tail_chunk_size")
            .and_then(|v| v.as_u64().ok())
            .unwrap_or(0) as usize;
        let qsa_sparse_threshold = root
            .get_opt("qsa_sparse_threshold")
            .or_else(|| root.get_opt("qsa_top_k"))
            .and_then(|v| v.as_u64().ok())
            .unwrap_or(if max_context > 4096 { 2048 } else { 0 }) as usize;
        let qsa_kpool = root
            .get_opt("qsa_kpool")
            .and_then(|v| v.as_u64().ok())
            .unwrap_or(4) as usize;

        let mut dynamic_k_choices: Vec<usize> = Vec::new();
        if let Some(arr) = root
            .get_opt("dynamic_k")
            .or_else(|| root.get_opt("dynamic_k_choices"))
            .and_then(|v| v.as_arr().ok())
        {
            for x in arr {
                if let Ok(k) = x.as_u64() {
                    let ku = k as usize;
                    if ku > 0 && !dynamic_k_choices.contains(&ku) {
                        dynamic_k_choices.push(ku);
                    }
                }
            }
        }
        dynamic_k_choices.sort_unstable();

        let dynamic_k_thresh = root
            .get_opt("dynamic_k_thresh")
            .and_then(|v| v.as_f64().ok())
            .unwrap_or(0.35);

        let verify_dir = root.get("verify_dir")?.as_str()?.to_string();
        let verify_sparse_dir = root
            .get_opt("verify_sparse_dir")
            .and_then(|v| v.as_str().ok())
            .map(|s| s.to_string());
        let verify_greedy_dir = root
            .get_opt("verify_greedy_dir")
            .and_then(|v| v.as_str().ok())
            .map(|s| s.to_string());
        let verify_greedy_sparse_dir = root
            .get_opt("verify_greedy_sparse_dir")
            .and_then(|v| v.as_str().ok())
            .map(|s| s.to_string());
        let draft_greedy_dir = root
            .get_opt("draft_greedy_dir")
            .and_then(|v| v.as_str().ok())
            .map(|s| s.to_string());
        let commit_decode_dir = root
            .get_opt("commit_decode_dir")
            .and_then(|v| v.as_str().ok())
            .map(|s| s.to_string());

        let mut k_bundles: HashMap<usize, KBundleSpec> = HashMap::new();
        if let Some(obj) = root.get_opt("k_bundles").and_then(|v| v.as_obj().ok()) {
            for (k_str, kv) in obj {
                let k_val = kv
                    .get_opt("n_draft")
                    .and_then(|v| v.as_u64().ok())
                    .map(|x| x as usize)
                    .or_else(|| k_str.parse::<usize>().ok())
                    .ok_or_else(|| format!("invalid k_bundles key '{}'", k_str))?;
                let mut kb_rewinds = HashMap::new();
                if let Some(robj) = kv.get_opt("rewind_dirs").and_then(|v| v.as_obj().ok()) {
                    for (rk, rv) in robj {
                        if let (Ok(nk), Ok(rs)) = (rk.parse::<usize>(), rv.as_str()) {
                            kb_rewinds.insert(nk, rs.to_string());
                        }
                    }
                }
                k_bundles.insert(
                    k_val,
                    KBundleSpec {
                        n_draft: k_val,
                        draft_dir: kv.get("draft_dir")?.as_str()?.to_string(),
                        draft_greedy_dir: kv
                            .get_opt("draft_greedy_dir")
                            .and_then(|v| v.as_str().ok())
                            .map(|s| s.to_string()),
                        verify_dir: kv.get("verify_dir")?.as_str()?.to_string(),
                        verify_sparse_dir: kv
                            .get_opt("verify_sparse_dir")
                            .and_then(|v| v.as_str().ok())
                            .map(|s| s.to_string()),
                        verify_greedy_dir: kv
                            .get_opt("verify_greedy_dir")
                            .and_then(|v| v.as_str().ok())
                            .map(|s| s.to_string()),
                        verify_greedy_sparse_dir: kv
                            .get_opt("verify_greedy_sparse_dir")
                            .and_then(|v| v.as_str().ok())
                            .map(|s| s.to_string()),
                        commit_decode_dir: kv
                            .get_opt("commit_decode_dir")
                            .and_then(|v| v.as_str().ok())
                            .map(|s| s.to_string()),
                        rewind_dirs: kb_rewinds,
                    },
                );
            }
        }
        // Backwards-compatibility: synthesize primary KBundleSpec for legacy 4K bundles without `k_bundles`
        if !k_bundles.contains_key(&n_draft) {
            k_bundles.insert(
                n_draft,
                KBundleSpec {
                    n_draft,
                    draft_dir: draft_dir.clone(),
                    draft_greedy_dir: draft_greedy_dir.clone(),
                    verify_dir: verify_dir.clone(),
                    verify_sparse_dir: verify_sparse_dir.clone(),
                    verify_greedy_dir: verify_greedy_dir.clone(),
                    verify_greedy_sparse_dir: verify_greedy_sparse_dir.clone(),
                    commit_decode_dir: commit_decode_dir.clone(),
                    rewind_dirs: rewind_dirs.clone(),
                },
            );
        }
        if dynamic_k_choices.is_empty() {
            let mut ks: Vec<usize> = k_bundles.keys().copied().collect();
            ks.sort_unstable();
            dynamic_k_choices = ks;
        }

        Ok(Self {
            name: root.get("name")?.as_str()?.to_string(),
            drafter: root
                .get_opt("drafter")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("mtp")
                .to_string(),
            dim: root.get("dim")?.as_u64()? as usize,
            n_layers: root.get("n_layers")?.as_u64()? as usize,
            n_experts: root.get("n_experts")?.as_u64()? as usize,
            k_active: root.get("k_active")?.as_u64()? as usize,
            n_draft,
            vocab_size: root.get("vocab_size")?.as_u64()? as usize,
            max_context,
            kv_device,
            chunk_size,
            sparse_chunk_size,
            tail_chunk_size,
            qsa_sparse_threshold,
            qsa_kpool,
            dynamic_k_choices,
            dynamic_k_thresh,
            dflash_kv_window: root
                .get_opt("dflash_kv_window")
                .and_then(|v| v.as_u64().ok())
                .unwrap_or(2048) as usize,
            selector_top_k: root
                .get_opt("selector_top_k")
                .and_then(|v| v.as_u64().ok())
                .unwrap_or(16) as usize,
            compact_m: root
                .get_opt("compact_m")
                .and_then(|v| v.as_u64().ok())
                .unwrap_or(32) as usize,
            prefill_dir: root.get_opt("prefill_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            prefill_sparse_dir: root.get_opt("prefill_sparse_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            prefill_tail_dir: root.get_opt("prefill_tail_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            prefill_tail_sparse_dir: root.get_opt("prefill_tail_sparse_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            project_last_dir: root.get_opt("project_last_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_prefill_dir: root.get_opt("commit_prefill_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_prefill_sparse_dir: root.get_opt("commit_prefill_sparse_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_prefill_tail_dir: root.get_opt("commit_prefill_tail_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_decode_dir,
            tree_verify_t: root.get_opt("tree_verify_t").and_then(|v| v.as_u64().ok()).unwrap_or(0) as usize,
            draft_tree_dir: root.get_opt("draft_tree_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            verify_tree_dir: root.get_opt("verify_tree_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            verify_tree_sparse_dir: root.get_opt("verify_tree_sparse_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_leaf_dir: root.get_opt("commit_leaf_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_leaf_sparse_dir: root.get_opt("commit_leaf_sparse_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_decode_tree_dir: root.get_opt("commit_decode_tree_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            tree_verify_t6: root.get_opt("tree_verify_t6").and_then(|v| v.as_u64().ok()).unwrap_or(0) as usize,
            draft_tree_t6_dir: root.get_opt("draft_tree_t6_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            verify_tree_t6_dir: root.get_opt("verify_tree_t6_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            verify_tree_sparse_t6_dir: root.get_opt("verify_tree_sparse_t6_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_leaf_t6_dir: root.get_opt("commit_leaf_t6_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_leaf_sparse_t6_dir: root.get_opt("commit_leaf_sparse_t6_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_decode_tree_t6_dir: root.get_opt("commit_decode_tree_t6_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            tree_verify_t4: root.get_opt("tree_verify_t4").and_then(|v| v.as_u64().ok()).unwrap_or(0) as usize,
            draft_tree_t4_dir: root.get_opt("draft_tree_t4_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            verify_tree_t4_dir: root.get_opt("verify_tree_t4_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            verify_tree_sparse_t4_dir: root.get_opt("verify_tree_sparse_t4_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_leaf_t4_dir: root.get_opt("commit_leaf_t4_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_leaf_sparse_t4_dir: root.get_opt("commit_leaf_sparse_t4_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            commit_decode_tree_t4_dir: root.get_opt("commit_decode_tree_t4_dir").and_then(|v| v.as_str().ok()).map(|s| s.to_string()),
            draft_dir,
            draft_dirs,
            draft_greedy_dir,
            verify_dir,
            verify_sparse_dir,
            verify_greedy_dir,
            verify_greedy_sparse_dir,
            rewind_dirs,
            k_bundles,
            shared_slots,
            moe_banks,
            ple,
            weight_format: root
                .get_opt("weight_format")
                .and_then(|v| v.as_str().ok())
                .map(|s| s.to_string()),
            exl3_dir: root
                .get_opt("exl3_dir")
                .and_then(|v| v.as_str().ok())
                .map(|s| s.to_string()),
            embed_key: root
                .get_opt("embed_key")
                .and_then(|v| v.as_str().ok())
                .map(|s| s.to_string()),
        })
    }
}
