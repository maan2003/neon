//! AOT `manifest.json` + NemoChonk `engine.json` loader, symbolic expression evaluator,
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
            "add" => Ok(SymExpr::Add(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "sub" => Ok(SymExpr::Sub(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "mul" => Ok(SymExpr::Mul(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "idiv" => Ok(SymExpr::Idiv(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "mod" => Ok(SymExpr::Mod(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
            "max" => Ok(SymExpr::Max(Box::new(Self::from_json(j.get("lhs")?)?), Box::new(Self::from_json(j.get("rhs")?)?))),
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
pub struct RuntimeSlot {
    pub kind: String,
    pub name: String,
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
    pub tensors: Vec<String>,
    pub shard: Option<String>,
    pub byte_offset: u64,
    pub nbytes: usize,
    pub src_dtype: Option<String>,
    pub dst_dtype: Option<String>,
    pub transform: String,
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
                        }
                        let shard = sb.get_opt("shard").and_then(|v| v.as_str().ok()).map(|s| s.to_string());
                        if tensors.is_empty() && shard.is_none() {
                            return Err("safetensors_binding requires 'tensor(s)' or 'shard'".to_string());
                        }
                        let src_dtype = sb.get_opt("src_dtype").and_then(|v| v.as_str().ok()).map(|s| s.to_string());
                        let dst_dtype = sb
                            .get_opt("dst_dtype")
                            .or_else(|| sb.get_opt("cast_to"))
                            .and_then(|v| v.as_str().ok())
                            .map(|s| s.to_string());
                        let transform = sb
                            .get_opt("transform")
                            .and_then(|v| v.as_str().ok())
                            .unwrap_or("none")
                            .to_string();
                        Some(SafetensorsBinding {
                            tensors,
                            shard,
                            byte_offset: sb.get_opt("byte_offset").and_then(|v| v.as_u64().ok()).unwrap_or(0),
                            nbytes: sb.get_opt("nbytes").and_then(|v| v.as_u64().ok()).unwrap_or(0) as usize,
                            src_dtype,
                            dst_dtype,
                            transform,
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

// ---------------------------------------------------------------------------
// NemoChonk Top-Level `engine.json` Manifest Schema
// ---------------------------------------------------------------------------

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
pub enum ForwardStepSpec {
    NonMoeRun {
        layer_ids: Vec<usize>,
        fused_next_moe_layer: Option<usize>,
        dense_dir: String,
        sparse_dir: Option<String>,
    },
    MoeLayer {
        layer_idx: usize,
        moe_layer_idx: usize,
        mixer_type: String,
        prep_dir: Option<String>,
        a0_dense_dir: String,
        a0_sparse_dir: Option<String>,
        epi_dir: String,
        epi_next_prep_dir: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub struct TreeBundleSpec {
    pub tree_size: usize,
    pub tree_mode: bool,
    pub record_gdp_history: bool,
    pub embed_dir: String,
    pub steps: Vec<ForwardStepSpec>,
    pub moe_a1_t1_dir: String,
    pub moe_a1_t2_add_dir: String,
    pub moe_a1_t2_only_dir: String,
    pub head_dir: Option<String>,
    pub head_argmax_dir: Option<String>,
    pub taps_cat_dir: Option<String>,
    pub commit_linear_dir: Option<String>,
    pub commit_tree_dir: Option<String>,
    pub compact_kv_dir: Option<String>,
    // Canonical per-T slot names
    pub tok_slot: String,
    pub topk_out_slot: String,
    pub spec_prefetch_k: usize,
    pub spec_prefetch_depth: usize,
    pub spec_topk_slot: Option<String>,
    pub t0_slots_slot: String,
    pub t1_slots_slot: String,
    pub t2_slots_slot: String,
    pub zin_a0_slot: String,
    pub zin_a1_slot: String,
    pub w_a0_slot: String,
    pub w_a1_slot: String,
    pub zram_a0_slot: String,
    pub zram_a1_slot: String,
    pub tree_par_slot: Option<String>,
    pub tree_mask_slot: Option<String>,
    pub keep_idx_slot: Option<String>,
    pub logits_slot: Option<String>,
    pub argmax_slot: Option<String>,
    pub taps_slot: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GroupedSlotsSpec {
    pub sorted_tok: String,
    pub sorted_w: String,
    pub tile_slot: String,
    pub tile_start: String,
    pub tile_count: String,
    pub tok_pair_idx: String,
}

impl GroupedSlotsSpec {
    fn from_json(obj: &Json) -> Result<Self, String> {
        Ok(Self {
            sorted_tok: obj.get("sorted_tok")?.as_str()?.to_string(),
            sorted_w: obj.get("sorted_w")?.as_str()?.to_string(),
            tile_slot: obj.get("tile_slot")?.as_str()?.to_string(),
            tile_start: obj.get("tile_start")?.as_str()?.to_string(),
            tile_count: obj.get("tile_count")?.as_str()?.to_string(),
            tok_pair_idx: obj.get("tok_pair_idx")?.as_str()?.to_string(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct PrefillBundleSpec {
    pub batch_size: usize,
    pub max_pairs: usize,
    pub max_tiles: usize,
    pub dynamic_vars: Vec<String>,
    pub embed_dir: String,
    pub steps: Vec<ForwardStepSpec>,
    pub moe_t0_grp_set_dir: String,
    pub moe_t0_grp_add_dir: String,
    pub moe_a1_grp_set_dir: String,
    pub moe_a1_grp_add_dir: String,
    pub head_last_argmax_dir: String,
    pub tok_slot: String,
    pub topk_out_slot: String,
    pub zin_a0_slot: String,
    pub zin_a1_slot: String,
    pub w_a0_slot: String,
    pub z0_slot: String,
    pub zram_a0_slot: String,
    pub zram_a1_slot: String,
    pub streams_a_slot: String,
    pub streams_b_slot: String,
    pub u_shared_slot: String,
    pub taps_slot: String,
    pub argmax_last_slot: String,
    pub t0_grp_slots: GroupedSlotsSpec,
    pub a1_grp_slots: GroupedSlotsSpec,
}

impl ForwardStepSpec {
    fn parse_list(arr: &[Json]) -> Result<Vec<Self>, String> {
        let mut steps = Vec::with_capacity(arr.len());
        for st in arr {
            match st.get("kind")?.as_str()? {
                "nonmoe_run" => {
                    let layer_ids = st
                        .get("layer_ids")?
                        .as_arr()?
                        .iter()
                        .map(|x| x.as_u64().map(|u| u as usize))
                        .collect::<Result<Vec<_>, _>>()?;
                    steps.push(ForwardStepSpec::NonMoeRun {
                        layer_ids,
                        fused_next_moe_layer: st
                            .get_opt("fused_next_moe_layer")
                            .and_then(|x| x.as_u64().ok())
                            .map(|u| u as usize),
                        dense_dir: st.get("dense_dir")?.as_str()?.to_string(),
                        sparse_dir: st
                            .get_opt("sparse_dir")
                            .and_then(|x| x.as_str().ok())
                            .map(|s| s.to_string()),
                    });
                }
                "moe_layer" => {
                    steps.push(ForwardStepSpec::MoeLayer {
                        layer_idx: st.get("layer_idx")?.as_u64()? as usize,
                        moe_layer_idx: st.get("moe_layer_idx")?.as_u64()? as usize,
                        mixer_type: st
                            .get_opt("mixer_type")
                            .and_then(|x| x.as_str().ok())
                            .unwrap_or("gdp")
                            .to_string(),
                        prep_dir: st
                            .get_opt("prep_dir")
                            .and_then(|x| x.as_str().ok())
                            .map(|s| s.to_string()),
                        a0_dense_dir: st.get("a0_dense_dir")?.as_str()?.to_string(),
                        a0_sparse_dir: st
                            .get_opt("a0_sparse_dir")
                            .and_then(|x| x.as_str().ok())
                            .map(|s| s.to_string()),
                        epi_dir: st.get("epi_dir")?.as_str()?.to_string(),
                        epi_next_prep_dir: st
                            .get_opt("epi_next_prep_dir")
                            .and_then(|x| x.as_str().ok())
                            .map(|s| s.to_string()),
                    });
                }
                other => return Err(format!("unknown forward step kind '{}'", other)),
            }
        }
        Ok(steps)
    }
}

impl PrefillBundleSpec {
    fn from_json(v: &Json) -> Result<Self, String> {
        let dynamic_vars = match v.get_opt("dynamic_vars") {
            Some(arr) => arr
                .as_arr()?
                .iter()
                .map(|x| x.as_str().map(|s| s.to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            None => vec![
                "toks".to_string(),
                "n_tiles".to_string(),
                "nc_sp".to_string(),
                "nc_kv_len".to_string(),
            ],
        };
        let steps = ForwardStepSpec::parse_list(v.get("steps")?.as_arr()?)?;
        Ok(Self {
            batch_size: v.get("batch_size")?.as_u64()? as usize,
            max_pairs: v.get("max_pairs")?.as_u64()? as usize,
            max_tiles: v.get("max_tiles")?.as_u64()? as usize,
            dynamic_vars,
            embed_dir: v.get("embed_dir")?.as_str()?.to_string(),
            steps,
            moe_t0_grp_set_dir: v.get("moe_t0_grp_set_dir")?.as_str()?.to_string(),
            moe_t0_grp_add_dir: v.get("moe_t0_grp_add_dir")?.as_str()?.to_string(),
            moe_a1_grp_set_dir: v.get("moe_a1_grp_set_dir")?.as_str()?.to_string(),
            moe_a1_grp_add_dir: v.get("moe_a1_grp_add_dir")?.as_str()?.to_string(),
            head_last_argmax_dir: v.get("head_last_argmax_dir")?.as_str()?.to_string(),
            tok_slot: v.get("tok_slot")?.as_str()?.to_string(),
            topk_out_slot: v.get("topk_out_slot")?.as_str()?.to_string(),
            zin_a0_slot: v.get("zin_a0_slot")?.as_str()?.to_string(),
            zin_a1_slot: v.get("zin_a1_slot")?.as_str()?.to_string(),
            w_a0_slot: v.get("w_a0_slot")?.as_str()?.to_string(),
            z0_slot: v.get("z0_slot")?.as_str()?.to_string(),
            zram_a0_slot: v.get("zram_a0_slot")?.as_str()?.to_string(),
            zram_a1_slot: v.get("zram_a1_slot")?.as_str()?.to_string(),
            streams_a_slot: v.get("streams_a_slot")?.as_str()?.to_string(),
            streams_b_slot: v.get("streams_b_slot")?.as_str()?.to_string(),
            u_shared_slot: v.get("u_shared_slot")?.as_str()?.to_string(),
            taps_slot: v.get("taps_slot")?.as_str()?.to_string(),
            argmax_last_slot: v.get("argmax_last_slot")?.as_str()?.to_string(),
            t0_grp_slots: GroupedSlotsSpec::from_json(v.get("t0_grp_slots")?)?,
            a1_grp_slots: GroupedSlotsSpec::from_json(v.get("a1_grp_slots")?)?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct NemoChonkEngineManifest {
    pub name: String,
    pub hidden_size: usize,
    pub n_layers: usize,
    pub n_moe_layers: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub latent_dim: usize,
    pub vocab_size: usize,
    pub max_context: usize,
    pub dsa_topk: usize,
    pub target_layer_ids: Vec<usize>,
    pub tier0_k_bits: usize,
    pub host_k_bits: usize,
    pub tier0_capacity: usize,
    pub tier1_capacity: usize,
    pub bounce_capacity: usize,
    pub vram_device: String,
    pub ram_device: String,
    pub model_dir: Option<String>,
    pub shared_slots: Vec<SharedSlotSpec>,
    pub tree_bundles: HashMap<usize, TreeBundleSpec>,
    pub prefill_bundle: Option<PrefillBundleSpec>,
}

impl NemoChonkEngineManifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
        let root = json::parse(&txt)?;

        let mut shared_slots = Vec::new();
        for s in root.get("shared_slots")?.as_arr()? {
            shared_slots.push(SharedSlotSpec {
                name: s.get("name")?.as_str()?.to_string(),
                kind: s.get("kind")?.as_str()?.to_string(),
                device: s.get("device")?.as_str()?.to_string(),
                size_bytes: s.get("size_bytes")?.as_u64()? as usize,
                host: s.get_opt("host").and_then(|v| v.as_bool().ok()).unwrap_or(false),
                uncached: s.get_opt("uncached").and_then(|v| v.as_bool().ok()).unwrap_or(false),
                cpu_access: s.get_opt("cpu_access").and_then(|v| v.as_bool().ok()).unwrap_or(true),
            });
        }

        let target_layer_ids = match root.get_opt("target_layer_ids") {
            Some(arr) => arr
                .as_arr()?
                .iter()
                .map(|v| v.as_u64().map(|x| x as usize))
                .collect::<Result<Vec<_>, _>>()?,
            None => vec![4, 12, 20, 28, 36],
        };

        let mut tree_bundles = HashMap::new();
        for (k, v) in root.get("tree_bundles")?.as_obj()? {
            let t_sz: usize = k
                .parse()
                .map_err(|e| format!("invalid tree_bundles key '{}': {}", k, e))?;
            let steps = ForwardStepSpec::parse_list(v.get("steps")?.as_arr()?)?;

            let opt_str = |obj: &Json, key: &str| -> Option<String> {
                obj.get_opt(key)
                    .and_then(|x| if x.is_null() { None } else { x.as_str().ok() })
                    .map(|s| s.to_string())
            };

            tree_bundles.insert(
                t_sz,
                TreeBundleSpec {
                    tree_size: t_sz,
                    tree_mode: v.get_opt("tree_mode").and_then(|x| x.as_bool().ok()).unwrap_or(false),
                    record_gdp_history: v
                        .get_opt("record_gdp_history")
                        .and_then(|x| x.as_bool().ok())
                        .unwrap_or(false),
                    embed_dir: v.get("embed_dir")?.as_str()?.to_string(),
                    steps,
                    moe_a1_t1_dir: v.get("moe_a1_t1_dir")?.as_str()?.to_string(),
                    moe_a1_t2_add_dir: v.get("moe_a1_t2_add_dir")?.as_str()?.to_string(),
                    moe_a1_t2_only_dir: v.get("moe_a1_t2_only_dir")?.as_str()?.to_string(),
                    head_dir: opt_str(v, "head_dir"),
                    head_argmax_dir: opt_str(v, "head_argmax_dir"),
                    taps_cat_dir: opt_str(v, "taps_cat_dir"),
                    commit_linear_dir: opt_str(v, "commit_linear_dir"),
                    commit_tree_dir: opt_str(v, "commit_tree_dir"),
                    compact_kv_dir: opt_str(v, "compact_kv_dir"),
                    tok_slot: v.get("tok_slot")?.as_str()?.to_string(),
                    topk_out_slot: v.get("topk_out_slot")?.as_str()?.to_string(),
                    spec_prefetch_k: v
                        .get_opt("spec_prefetch_k")
                        .and_then(|x| x.as_u64().ok())
                        .unwrap_or(0) as usize,
                    spec_prefetch_depth: v
                        .get_opt("spec_prefetch_depth")
                        .and_then(|x| x.as_u64().ok())
                        .unwrap_or(1) as usize,
                    spec_topk_slot: opt_str(v, "spec_topk_slot"),
                    t0_slots_slot: v.get("t0_slots_slot")?.as_str()?.to_string(),
                    t1_slots_slot: v.get("t1_slots_slot")?.as_str()?.to_string(),
                    t2_slots_slot: v.get("t2_slots_slot")?.as_str()?.to_string(),
                    zin_a0_slot: v.get("zin_a0_slot")?.as_str()?.to_string(),
                    zin_a1_slot: v.get("zin_a1_slot")?.as_str()?.to_string(),
                    w_a0_slot: v.get("w_a0_slot")?.as_str()?.to_string(),
                    w_a1_slot: v.get("w_a1_slot")?.as_str()?.to_string(),
                    zram_a0_slot: v.get("zram_a0_slot")?.as_str()?.to_string(),
                    zram_a1_slot: v.get("zram_a1_slot")?.as_str()?.to_string(),
                    tree_par_slot: opt_str(v, "tree_par_slot"),
                    tree_mask_slot: opt_str(v, "tree_mask_slot"),
                    keep_idx_slot: opt_str(v, "keep_idx_slot"),
                    logits_slot: opt_str(v, "logits_slot"),
                    argmax_slot: opt_str(v, "argmax_slot"),
                    taps_slot: opt_str(v, "taps_slot"),
                },
            );
        }

        let prefill_bundle = match root.get_opt("prefill_bundle") {
            Some(pb) if !pb.is_null() => Some(PrefillBundleSpec::from_json(pb)?),
            _ => None,
        };

        Ok(Self {
            name: root.get("name")?.as_str()?.to_string(),
            hidden_size: root.get_opt("hidden_size").and_then(|v| v.as_u64().ok()).unwrap_or(3072) as usize,
            n_layers: root.get_opt("n_layers").and_then(|v| v.as_u64().ok()).unwrap_or(40) as usize,
            n_moe_layers: root.get_opt("n_moe_layers").and_then(|v| v.as_u64().ok()).unwrap_or(28) as usize,
            n_experts: root.get_opt("n_experts").and_then(|v| v.as_u64().ok()).unwrap_or(512) as usize,
            top_k: root.get_opt("top_k").and_then(|v| v.as_u64().ok()).unwrap_or(10) as usize,
            latent_dim: root.get_opt("latent_dim").and_then(|v| v.as_u64().ok()).unwrap_or(768) as usize,
            vocab_size: root.get_opt("vocab_size").and_then(|v| v.as_u64().ok()).unwrap_or(262144) as usize,
            max_context: root.get_opt("max_context").and_then(|v| v.as_u64().ok()).unwrap_or(4096) as usize,
            dsa_topk: root.get_opt("dsa_topk").and_then(|v| v.as_u64().ok()).unwrap_or(2048) as usize,
            target_layer_ids,
            tier0_k_bits: root.get_opt("tier0_k_bits").and_then(|v| v.as_u64().ok()).unwrap_or(3) as usize,
            host_k_bits: root.get_opt("host_k_bits").and_then(|v| v.as_u64().ok()).unwrap_or(3) as usize,
            tier0_capacity: root.get_opt("tier0_capacity").and_then(|v| v.as_u64().ok()).unwrap_or(1500) as usize,
            tier1_capacity: root.get_opt("tier1_capacity").and_then(|v| v.as_u64().ok()).unwrap_or(4800) as usize,
            bounce_capacity: root.get_opt("bounce_capacity").and_then(|v| v.as_u64().ok()).unwrap_or(128) as usize,
            vram_device: root
                .get_opt("vram_device")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("AMD:0")
                .to_string(),
            ram_device: root
                .get_opt("ram_device")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("AMD:1")
                .to_string(),
            model_dir: root
                .get_opt("model_dir")
                .and_then(|v| v.as_str().ok())
                .map(|s| s.to_string()),
            shared_slots,
            tree_bundles,
            prefill_bundle,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::optimize_manifest_ops;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_manifest_engine_json_and_vclock() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("nemochonk_mf_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();

        let eng_path = dir.join("engine.json");
        fs::write(
            &eng_path,
            r#"{
              "name": "test_nemochonk",
              "hidden_size": 3072,
              "n_layers": 40,
              "n_moe_layers": 28,
              "n_experts": 512,
              "top_k": 10,
              "latent_dim": 768,
              "vocab_size": 262144,
              "max_context": 4096,
              "dsa_topk": 2048,
              "tier0_k_bits": 3,
              "host_k_bits": 2,
              "shared_slots": [
                {"name": "tier0_bank", "kind": "tier0_bank", "device": "AMD:0", "size_bytes": 4096, "host": false, "uncached": false, "cpu_access": true},
                {"name": "host_bank", "kind": "host_bank", "device": "AMD:1", "size_bytes": 4096, "host": true, "uncached": false, "cpu_access": true}
              ],
              "tree_bundles": {
                "1": {
                  "embed_dir": "t1/embed",
                  "moe_a1_t1_dir": "t1/moe_a1_t1",
                  "moe_a1_t2_add_dir": "t1/moe_a1_t2_add",
                  "moe_a1_t2_only_dir": "t1/moe_a1_t2_only",
                  "tok_slot": "tok_buf_t1",
                  "topk_out_slot": "topk_out_buf_t1",
                  "t0_slots_slot": "t0_slot_buf_t1",
                  "t1_slots_slot": "t1_slot_buf_t1",
                  "t2_slots_slot": "t2_slot_buf_t1",
                  "zin_a0_slot": "zin_a0_t1",
                  "zin_a1_slot": "zin_a1_t1",
                  "w_a0_slot": "w_a0_t1",
                  "w_a1_slot": "w_a1_t1",
                  "zram_a0_slot": "zram_a0_t1",
                  "zram_a1_slot": "zram_a1_t1",
                  "steps": [
                    {"kind": "nonmoe_run", "layer_ids": [0, 1, 2], "fused_next_moe_layer": 3, "dense_dir": "t1/nonmoe_0_2_dense"},
                    {"kind": "moe_layer", "layer_idx": 3, "moe_layer_idx": 0, "mixer_type": "sparse_mqa", "a0_dense_dir": "t1/moe_l03_a0_dense", "epi_dir": "t1/moe_l03_epi", "epi_next_prep_dir": "t1/moe_l03_epi_next_prep"}
                  ]
                }
              }
            }"#,
        )
        .unwrap();

        let em = NemoChonkEngineManifest::load(&eng_path).unwrap();
        assert_eq!(em.name, "test_nemochonk");
        assert_eq!(em.tier0_k_bits, 3);
        assert_eq!(em.host_k_bits, 2);
        assert_eq!(em.shared_slots.len(), 2);
        let tb1 = &em.tree_bundles[&1];
        assert_eq!(tb1.steps.len(), 2);
        assert!(em.prefill_bundle.is_none());

        // Test engine.json with optional `prefill_bundle`
        let eng_pb_path = dir.join("engine_pb.json");
        fs::write(
            &eng_pb_path,
            r#"{
              "name": "test_nemochonk_pb",
              "shared_slots": [],
              "tree_bundles": {},
              "prefill_bundle": {
                "batch_size": 256,
                "max_pairs": 768,
                "max_tiles": 768,
                "dynamic_vars": ["toks", "n_tiles", "nc_sp", "nc_kv_len"],
                "embed_dir": "prefill_b256/embed",
                "steps": [
                  {
                    "kind": "nonmoe_run",
                    "layer_ids": [0, 1, 2],
                    "fused_next_moe_layer": 3,
                    "dense_dir": "prefill_b256/nonmoe_0_2_dense",
                    "sparse_dir": null
                  },
                  {
                    "kind": "moe_layer",
                    "layer_idx": 3,
                    "moe_layer_idx": 0,
                    "mixer_type": "sparse_mqa",
                    "tap_idx": null,
                    "prep_dir": null,
                    "a0_dense_dir": "prefill_b256/moe_l03_a0_dense",
                    "a0_sparse_dir": "prefill_b256/moe_l03_a0_sparse",
                    "epi_dir": "prefill_b256/moe_l03_epi",
                    "epi_next_prep_dir": "prefill_b256/moe_l03_epi_next_prep"
                  }
                ],
                "moe_t0_grp_set_dir": "prefill_b256/moe_t0_grp_set",
                "moe_t0_grp_add_dir": "prefill_b256/moe_t0_grp_add",
                "moe_a1_grp_set_dir": "prefill_b256/moe_a1_grp_set",
                "moe_a1_grp_add_dir": "prefill_b256/moe_a1_grp_add",
                "head_last_argmax_dir": "prefill_b256/head_last_argmax",
                "tok_slot": "tok_buf_t256",
                "topk_out_slot": "topk_out_buf_t256",
                "zin_a0_slot": "zin_a0_t256",
                "zin_a1_slot": "zin_a1_t256",
                "w_a0_slot": "w_a0_t256",
                "z0_slot": "z0_t256",
                "zram_a0_slot": "zram_a0_t256",
                "zram_a1_slot": "zram_a1_t256",
                "streams_a_slot": "streams_a_t256",
                "streams_b_slot": "streams_b_t256",
                "u_shared_slot": "u_shared_t256",
                "taps_slot": "taps_io_t256",
                "argmax_last_slot": "argmax_last_io_t256",
                "t0_grp_slots": {
                  "sorted_tok": "grp_t0_sorted_tok_t256",
                  "sorted_w": "grp_t0_sorted_w_t256",
                  "tile_slot": "grp_t0_tile_slot_t256",
                  "tile_start": "grp_t0_tile_start_t256",
                  "tile_count": "grp_t0_tile_count_t256",
                  "tok_pair_idx": "grp_t0_tok_pair_idx_t256"
                },
                "a1_grp_slots": {
                  "sorted_tok": "grp_a1_sorted_tok_t256",
                  "sorted_w": "grp_a1_sorted_w_t256",
                  "tile_slot": "grp_a1_tile_slot_t256",
                  "tile_start": "grp_a1_tile_start_t256",
                  "tile_count": "grp_a1_tile_count_t256",
                  "tok_pair_idx": "grp_a1_tok_pair_idx_t256"
                }
              }
            }"#,
        )
        .unwrap();
        let em_pb = NemoChonkEngineManifest::load(&eng_pb_path).unwrap();
        let pb = em_pb.prefill_bundle.as_ref().expect("prefill_bundle should parse");
        assert_eq!(pb.batch_size, 256);
        assert_eq!(pb.max_pairs, 768);
        assert_eq!(pb.max_tiles, 768);
        assert_eq!(pb.steps.len(), 2);
        assert_eq!(pb.t0_grp_slots.tok_pair_idx, "grp_t0_tok_pair_idx_t256");
        assert_eq!(pb.a1_grp_slots.sorted_w, "grp_a1_sorted_w_t256");
        assert_eq!(pb.head_last_argmax_dir, "prefill_b256/head_last_argmax");

        // Test Manifest + SafetensorsBinding + SymExpr + pack_kernargs + VClock elision
        let mf_path = dir.join("manifest.json");
        fs::write(
            &mf_path,
            r#"{
              "name": "g_test",
              "devices": ["AMD:0"],
              "num_signal_slots": 2,
              "completion_signals": [{"device": "AMD:0", "queue": "COMPUTE:0", "signal_slot": 1, "value": 1}],
              "var_defaults": {"nc_sp": 5},
              "output_buf_ids": [],
              "buffers": [
                {
                  "id": 0, "kind": "held", "slot": 0, "device": "AMD:0", "size_bytes": 16,
                  "numel": 4, "dtype": "float", "host": false, "uncached": false, "cpu_access": true,
                  "role": "st:w",
                  "safetensors_binding": {
                    "tensor": "w", "shard": "model-00001.safetensors", "byte_offset": 0,
                    "nbytes": 16, "src_dtype": "BF16", "cast_to": "F32"
                  }
                }
              ],
              "kernels": [],
              "ops": [
                {"op": "memory_barrier", "device": "AMD:0", "queue": "COMPUTE:0"},
                {"op": "signal", "device": "AMD:0", "queue": "COMPUTE:0", "signal_slot": 0, "value": 1},
                {"op": "signal", "device": "AMD:0", "queue": "COMPUTE:0", "signal_slot": 1, "value": 1}
              ]
            }"#,
        )
        .unwrap();

        let mf = Manifest::load(&mf_path).unwrap();
        let sb = mf.buffers[0].safetensors_binding.as_ref().unwrap();
        assert_eq!(sb.shard.as_deref(), Some("model-00001.safetensors"));
        assert_eq!(sb.src_dtype.as_deref(), Some("BF16"));
        assert_eq!(sb.dst_dtype.as_deref(), Some("F32"));

        let (opt, st) = optimize_manifest_ops(&mf);
        assert_eq!(st.elided_signals, 1, "unused signal_slot=0 must be elided");
        assert_eq!(opt.len(), 2);

        let expr = SymExpr::Add(
            Box::new(SymExpr::Var { name: "nc_sp".into(), vmin: 0, vmax: 4096 }),
            Box::new(SymExpr::Const(4)),
        );
        let ka = pack_kernargs(
            16,
            &[
                KernargEntry::BufPtr { offset: 0, buf_id: 0, byte_offset: 8 },
                KernargEntry::Scalar { offset: 8, size: 4, dtype: "int".into(), expr },
            ],
            &[0x1000],
            &mf.var_defaults,
        )
        .unwrap();
        assert_eq!(u64::from_le_bytes(ka[0..8].try_into().unwrap()), 0x1008);
        assert_eq!(i32::from_le_bytes(ka[8..12].try_into().unwrap()), 9);

        let _ = fs::remove_dir_all(&dir);
    }
}
