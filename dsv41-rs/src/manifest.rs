//! `dsv41_aot_hip_v1` AOT `.hsaco` manifest parser and ELF64/AMDHSA `.kd` validator.
//!
//! Loads `manifest.json` emitted by `dsv41-tg/build_dsv41_aot.py` for `gfx1102` (`AMD:0`) and
//! `gfx1103` (`AMD:1`), validates every `.hsaco` ELF via `crate::elf::load_hsaco` (verifying
//! `kd.kernarg_size == manifest.kernarg_size`, LDS size, Wave32, zero scratch/spills, and
//! zero hidden kernargs), and exposes typed GPU `KernelHandle` descriptors.

#![allow(dead_code)]

use crate::elf::{self, LoadedHsaco};
use crate::json::{self, Json};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const MANIFEST_FORMAT: &str = "dsv41_aot_hip_v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernargField {
    pub name: String,
    pub ty: String,
    pub offset: usize,
    pub size: usize,
    pub access: String,
}

#[derive(Debug, Clone)]
pub struct KernelEntry {
    pub name: String,
    pub arch: String,
    pub hsaco: String,
    pub symbol: String,
    pub kd_symbol: String,
    pub block_dim: [u32; 3],
    pub shared_mem_bytes: u32,
    pub kernarg_size: u32,
    pub kernarg_signature: Vec<KernargField>,
    pub grid_rule: String,
    pub description: String,
    pub vgprs: i32,
    pub sgprs: i32,
    pub scratch_bytes: i32,
    pub wave32: bool,
    pub elf_bytes: usize,
    pub sha256: String,
}

/// GPU-resident compiled kernel descriptor ready for PM4 or AQL dispatch.
#[derive(Debug, Clone, Copy)]
pub struct KernelHandle {
    /// HSA kernel descriptor VA (`code_va + rodata_offset`).
    pub kernel_object: u64,
    /// PM4 executable entry point VA (`code_va + entry_point_offset`).
    pub entry_va: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub wave32: bool,
    pub kernarg_size: u32,
    pub group_segment_size: u32,
    pub private_segment_size: u32,
    pub block_dim: [u32; 3],
}

/// CPU-loaded and validated `.hsaco` binary paired with its manifest metadata.
#[derive(Debug, Clone)]
pub struct LoadedKernelBinary {
    pub entry: KernelEntry,
    pub loaded: LoadedHsaco,
}

impl LoadedKernelBinary {
    /// Bind this loaded binary to a GPU-mapped executable base VA (`code_va`) to produce a `KernelHandle`.
    pub fn bind_at(&self, code_va: u64) -> KernelHandle {
        KernelHandle {
            kernel_object: code_va + self.loaded.rodata_offset,
            entry_va: code_va + self.loaded.entry_point_offset,
            rsrc1: self.loaded.rsrc1,
            rsrc2: self.loaded.rsrc2,
            rsrc3: self.loaded.rsrc3,
            wave32: self.loaded.wave32,
            kernarg_size: self.loaded.kernarg_size,
            group_segment_size: self.loaded.lds_size,
            private_segment_size: self.loaded.private_size,
            block_dim: self.entry.block_dim,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AotManifest {
    pub base_dir: PathBuf,
    pub format: String,
    pub version: u32,
    pub compiler: String,
    pub archs: Vec<String>,
    pub kernels_dir: String,
    pub kernels: Vec<KernelEntry>,
    by_arch_name: HashMap<(String, String), usize>,
}

fn parse_block_dim(j: &Json) -> Result<[u32; 3], String> {
    let arr = j.as_arr()?;
    if arr.len() != 3 {
        return Err(format!("block_dim must have 3 elements, got {}", arr.len()));
    }
    Ok([
        arr[0].as_u64()? as u32,
        arr[1].as_u64()? as u32,
        arr[2].as_u64()? as u32,
    ])
}

fn parse_kernarg_signature(j: &Json) -> Result<Vec<KernargField>, String> {
    let arr = j.as_arr()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(KernargField {
            name: item.get("name")?.as_str()?.to_string(),
            ty: item.get("type")?.as_str()?.to_string(),
            offset: item.get("offset")?.as_u64()? as usize,
            size: item.get("size")?.as_u64()? as usize,
            access: item
                .get_opt("access")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("")
                .to_string(),
        });
    }
    Ok(out)
}

impl AotManifest {
    /// Load `dsv41_aot_hip_v1` manifest from either a bundle directory or a `manifest.json` path.
    pub fn load(path: &Path) -> Result<Self, String> {
        let (base_dir, manifest_path) = if path.is_dir() {
            (path.to_path_buf(), path.join("manifest.json"))
        } else {
            let dir = path
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| PathBuf::from("."));
            (dir, path.to_path_buf())
        };

        let txt = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("failed to read AOT manifest {:?}: {}", manifest_path, e))?;
        let root = json::parse(&txt)?;

        let format = root.get("format")?.as_str()?.to_string();
        if format != MANIFEST_FORMAT {
            return Err(format!(
                "unsupported AOT manifest format '{}' (expected '{}')",
                format, MANIFEST_FORMAT
            ));
        }
        let version = root.get("version")?.as_u64()? as u32;
        if version != 1 {
            return Err(format!("unsupported AOT manifest version {}", version));
        }
        let compiler = root
            .get_opt("compiler")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("")
            .to_string();
        let archs = root
            .get("archs")?
            .as_arr()?
            .iter()
            .map(|v| v.as_str().map(|s| s.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let kernels_dir = root
            .get_opt("kernels_dir")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("kernels")
            .to_string();
        let declared_count = root.get("kernel_count")?.as_u64()? as usize;

        let k_arr = root.get("kernels")?.as_arr()?;
        if k_arr.len() != declared_count {
            return Err(format!(
                "manifest kernel_count={} does not match kernels.len()={}",
                declared_count,
                k_arr.len()
            ));
        }

        let mut kernels = Vec::with_capacity(k_arr.len());
        let mut by_arch_name = HashMap::with_capacity(k_arr.len());

        for k in k_arr {
            let name = k.get("name")?.as_str()?.to_string();
            let arch = k.get("arch")?.as_str()?.to_string();
            let hsaco = k.get("hsaco")?.as_str()?.to_string();
            let symbol = k
                .get_opt("symbol")
                .and_then(|v| v.as_str().ok())
                .unwrap_or(&name)
                .to_string();
            let kd_symbol = k
                .get_opt("kd_symbol")
                .and_then(|v| v.as_str().ok())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{}.kd", name));
            let block_dim = parse_block_dim(k.get("block_dim")?)?;
            let shared_mem_bytes = k.get("shared_mem_bytes")?.as_u64()? as u32;
            let kernarg_size = k.get("kernarg_size")?.as_u64()? as u32;
            let kernarg_signature = parse_kernarg_signature(k.get("kernarg_signature")?)?;
            let grid_rule = k
                .get_opt("grid_rule")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("")
                .to_string();
            let description = k
                .get_opt("description")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("")
                .to_string();
            let vgprs = k.get_opt("vgprs").and_then(|v| v.as_i64().ok()).unwrap_or(-1) as i32;
            let sgprs = k.get_opt("sgprs").and_then(|v| v.as_i64().ok()).unwrap_or(-1) as i32;
            let scratch_bytes = k
                .get_opt("scratch_bytes")
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(0) as i32;
            let wave32 = k
                .get_opt("wave32")
                .and_then(|v| v.as_bool().ok())
                .unwrap_or(true);
            let elf_bytes = k
                .get_opt("elf_bytes")
                .and_then(|v| v.as_u64().ok())
                .unwrap_or(0) as usize;
            let sha256 = k
                .get_opt("sha256")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("")
                .to_string();

            // Verify kernarg_signature consistency with declared kernarg_size
            let sig_end = kernarg_signature
                .last()
                .map(|f| f.offset + f.size)
                .unwrap_or(0);
            if sig_end != kernarg_size as usize {
                return Err(format!(
                    "manifest entry '{} ({})' kernarg_signature end {} != kernarg_size {}",
                    name, arch, sig_end, kernarg_size
                ));
            }

            let idx = kernels.len();
            if by_arch_name.insert((arch.clone(), name.clone()), idx).is_some() {
                return Err(format!(
                    "duplicate kernel '{}' for arch '{}' in manifest",
                    name, arch
                ));
            }
            kernels.push(KernelEntry {
                name,
                arch,
                hsaco,
                symbol,
                kd_symbol,
                block_dim,
                shared_mem_bytes,
                kernarg_size,
                kernarg_signature,
                grid_rule,
                description,
                vgprs,
                sgprs,
                scratch_bytes,
                wave32,
                elf_bytes,
                sha256,
            });
        }

        Ok(Self {
            base_dir,
            format,
            version,
            compiler,
            archs,
            kernels_dir,
            kernels,
            by_arch_name,
        })
    }

    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }

    pub fn find(&self, arch: &str, name: &str) -> Option<&KernelEntry> {
        let idx = *self.by_arch_name.get(&(arch.to_string(), name.to_string()))?;
        self.kernels.get(idx)
    }

    pub fn kernels_for_arch(&self, arch: &str) -> Vec<&KernelEntry> {
        self.kernels.iter().filter(|k| k.arch == arch).collect()
    }

    /// Read and validate one `.hsaco` ELF file via `crate::elf::load_hsaco`.
    pub fn load_kernel_binary(&self, entry: &KernelEntry) -> Result<LoadedKernelBinary, String> {
        let hsaco_path = self.base_dir.join(&entry.hsaco);
        let raw = fs::read(&hsaco_path)
            .map_err(|e| format!("failed to read hsaco {:?}: {}", hsaco_path, e))?;
        if entry.elf_bytes != 0 && raw.len() != entry.elf_bytes {
            return Err(format!(
                "hsaco '{}' ({}) size {} != manifest elf_bytes {}",
                entry.name,
                entry.arch,
                raw.len(),
                entry.elf_bytes
            ));
        }
        let is_gfx11 = entry.arch.starts_with("gfx11");
        let loaded = elf::load_hsaco(&raw, is_gfx11).map_err(|e| {
            format!(
                "elf::load_hsaco failed for '{}' ({}): {}",
                entry.name, entry.arch, e
            )
        })?;

        if loaded.kd.kernarg_size != entry.kernarg_size {
            return Err(format!(
                "kernarg_size mismatch for '{}' ({}): .kd={} != manifest={}",
                entry.name, entry.arch, loaded.kd.kernarg_size, entry.kernarg_size
            ));
        }
        if loaded.lds_size != entry.shared_mem_bytes {
            return Err(format!(
                "LDS size mismatch for '{}' ({}): .kd={} != manifest={}",
                entry.name, entry.arch, loaded.lds_size, entry.shared_mem_bytes
            ));
        }
        if loaded.wave32 != entry.wave32 {
            return Err(format!(
                "wave32 mismatch for '{}' ({}): .kd={} != manifest={}",
                entry.name, entry.arch, loaded.wave32, entry.wave32
            ));
        }
        if loaded.private_size != 0 || loaded.enable_private_segment_sgpr {
            return Err(format!(
                "unexpected private segment in '{}' ({}): private_size={}, priv_sgpr={}",
                entry.name, entry.arch, loaded.private_size, loaded.enable_private_segment_sgpr
            ));
        }
        if loaded.enable_dispatch_ptr {
            return Err(format!(
                "unexpected enable_dispatch_ptr=true in '{}' ({})",
                entry.name, entry.arch
            ));
        }
        if loaded.kd.kernarg_preload != 0 {
            return Err(format!(
                "unexpected kernarg_preload={} in '{}' ({})",
                loaded.kd.kernarg_preload, entry.name, entry.arch
            ));
        }
        if let Some(ref sym) = loaded.kd_symbol_name {
            if sym != &entry.kd_symbol {
                return Err(format!(
                    "KD symbol mismatch for '{}' ({}): elf='{}' != manifest='{}'",
                    entry.name, entry.arch, sym, entry.kd_symbol
                ));
            }
        }

        Ok(LoadedKernelBinary {
            entry: entry.clone(),
            loaded,
        })
    }

    /// Load & validate all `.hsaco` binaries for `arch` (e.g. `"gfx1102"` or `"gfx1103"`).
    pub fn load_arch_binaries(&self, arch: &str) -> Result<Vec<LoadedKernelBinary>, String> {
        let entries = self.kernels_for_arch(arch);
        if entries.is_empty() {
            return Err(format!(
                "no kernels found for arch '{}' in AOT manifest {:?}",
                arch, self.base_dir
            ));
        }
        let mut out = Vec::with_capacity(entries.len());
        for ent in entries {
            out.push(self.load_kernel_binary(ent)?);
        }
        Ok(out)
    }

    /// Load & validate EVERY `.hsaco` binary across all architectures in the manifest.
    pub fn load_all_binaries(&self) -> Result<Vec<LoadedKernelBinary>, String> {
        let mut out = Vec::with_capacity(self.kernels.len());
        for ent in &self.kernels {
            out.push(self.load_kernel_binary(ent)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_real_dsv41_aot_manifest_all_124_hsacos() {
        let candidates = [
            Path::new("/home/maan2003/src/neon/dsv41-aot"),
            Path::new("/tmp/dsv41_aot_test"),
        ];
        let dir = candidates
            .iter()
            .copied()
            .find(|p| p.join("manifest.json").is_file())
            .expect("expected generated dsv41-aot manifest.json to exist");

        let manifest = AotManifest::load(dir).expect("AotManifest::load failed");
        assert_eq!(manifest.format, MANIFEST_FORMAT);
        assert_eq!(manifest.kernel_count(), 169);
        assert!(manifest.archs.iter().any(|a| a == "gfx1102"));
        assert!(manifest.archs.iter().any(|a| a == "gfx1103"));
        assert_eq!(manifest.kernels_for_arch("gfx1102").len(), 149);
        assert_eq!(manifest.kernels_for_arch("gfx1103").len(), 20);

        let all_bins = manifest
            .load_all_binaries()
            .expect("failed loading/validating all 169 .hsaco binaries");
        assert_eq!(all_bins.len(), 169);
        for kb in &all_bins {
            assert!(kb.loaded.wave32);
            assert_eq!(kb.loaded.kd.kernarg_size, kb.entry.kernarg_size);
            assert_eq!(kb.loaded.lds_size, kb.entry.shared_mem_bytes);
            assert_eq!(kb.loaded.private_size, 0);
            assert!(!kb.loaded.enable_dispatch_ptr);
        }
    }
}
