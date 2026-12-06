#![allow(dead_code)]
//! RDNA3 `.hsaco` ELF64 loader and AMDHSA Kernel Descriptor (`.kd`) parser.
//!
//! Matches `tinygrad/runtime/support/elf.py:elf_loader` and
//! `tinygrad/runtime/ops_amd.py:_amd_program_image` byte-for-byte.

use std::collections::HashMap;

const ELFMAG: &[u8; 4] = b"\x7fELF";
const ELFCLASS64: u8 = 2;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_REL: u32 = 9;
const SHT_DYNSYM: u32 = 11;
const PT_LOAD: u32 = 1;
const R_AMDGPU_REL64: u32 = 5;

const AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER: u16 = 1 << 0;
const AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_DISPATCH_PTR: u16 = 1 << 1;
const AMD_KERNEL_CODE_PROPERTIES_ENABLE_WAVEFRONT_SIZE32: u16 = 1 << 10;

#[derive(Debug, Clone)]
pub struct ElfSectionInfo {
    pub name: String,
    pub sh_type: u32,
    pub sh_addr: u64,
    pub sh_offset: u64,
    pub sh_size: u64,
    pub sh_link: u32,
    pub sh_addralign: u64,
    pub sh_entsize: u64,
}

#[derive(Debug, Clone)]
pub struct ElfPhdrInfo {
    pub p_type: u32,
    pub p_flags: u32,
    pub p_offset: u64,
    pub p_vaddr: u64,
    pub p_filesz: u64,
    pub p_memsz: u64,
}

/// Exact layout of `llvm_amdhsa_kernel_descriptor_t` (64 bytes in `.rodata`).
#[derive(Debug, Clone, Copy)]
pub struct KernelDescriptor {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub kernel_code_entry_byte_offset: i64,
    pub compute_pgm_rsrc3: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
    pub kernarg_preload: u16,
}

#[derive(Debug, Clone)]
pub struct LoadedHsaco {
    /// Relocated, 4-byte-padded executable image ready to copy directly into GPU VRAM.
    pub image: Vec<u8>,
    pub rodata_offset: u64,
    pub entry_point_offset: u64,
    pub kd_symbol_name: Option<String>,
    pub kd: KernelDescriptor,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub wave32: bool,
    pub kernarg_size: u32,
    pub lds_size: u32,
    pub private_size: u32,
    pub enable_dispatch_ptr: bool,
    pub enable_private_segment_sgpr: bool,
    pub reloc_count: usize,
    pub load_segments: Vec<ElfPhdrInfo>,
}

fn rd_u16(b: &[u8], off: usize) -> Result<u16, String> {
    let s = b.get(off..off + 2).ok_or_else(|| format!("EOF reading u16 at {}", off))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_u32(b: &[u8], off: usize) -> Result<u32, String> {
    let s = b.get(off..off + 4).ok_or_else(|| format!("EOF reading u32 at {}", off))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], off: usize) -> Result<u64, String> {
    let s = b.get(off..off + 8).ok_or_else(|| format!("EOF reading u64 at {}", off))?;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn rd_i64(b: &[u8], off: usize) -> Result<i64, String> {
    Ok(rd_u64(b, off)? as i64)
}

fn read_cstr(tab: &[u8], off: usize) -> String {
    if off >= tab.len() {
        return String::new();
    }
    let end = tab[off..].iter().position(|&c| c == 0).unwrap_or(tab.len() - off);
    String::from_utf8_lossy(&tab[off..off + end]).into_owned()
}

/// Load a raw `.hsaco` ELF64 binary into a flat GPU-loadable executable image and parse its `.kd`.
///
/// `is_gfx11`: set `true` for RDNA3 (`gfx1102` / `gfx1103`), which sets bit 20 (`priv=1`) in `rsrc1` for CWSR.
pub fn load_hsaco(blob: &[u8], is_gfx11: bool) -> Result<LoadedHsaco, String> {
    if blob.len() < 64 || &blob[0..4] != ELFMAG {
        return Err("blob is not an ELF file (missing magic)".to_string());
    }
    if blob[4] != ELFCLASS64 {
        return Err(format!("expected ELF64 (class=2), got {}", blob[4]));
    }

    let e_phoff = rd_u64(blob, 32)? as usize;
    let e_shoff = rd_u64(blob, 40)? as usize;
    let e_phentsize = rd_u16(blob, 54)? as usize;
    let e_phnum = rd_u16(blob, 56)? as usize;
    let e_shentsize = rd_u16(blob, 58)? as usize;
    let e_shnum = rd_u16(blob, 60)? as usize;
    let e_shstrndx = rd_u16(blob, 62)? as usize;

    // Parse PT_LOAD program headers for diagnostics / validation
    let mut load_segments = Vec::new();
    for i in 0..e_phnum {
        let off = e_phoff + i * e_phentsize;
        if off + 56 <= blob.len() {
            let p_type = rd_u32(blob, off)?;
            if p_type == PT_LOAD {
                load_segments.push(ElfPhdrInfo {
                    p_type,
                    p_flags: rd_u32(blob, off + 4)?,
                    p_offset: rd_u64(blob, off + 8)?,
                    p_vaddr: rd_u64(blob, off + 16)?,
                    p_filesz: rd_u64(blob, off + 32)?,
                    p_memsz: rd_u64(blob, off + 40)?,
                });
            }
        }
    }

    if e_shstrndx >= e_shnum {
        return Err(format!("invalid e_shstrndx {} >= e_shnum {}", e_shstrndx, e_shnum));
    }

    // Read section headers
    let mut raw_shs = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        raw_shs.push((
            rd_u32(blob, off)?,       // sh_name
            rd_u32(blob, off + 4)?,   // sh_type
            rd_u64(blob, off + 16)?,  // sh_addr
            rd_u64(blob, off + 24)?,  // sh_offset
            rd_u64(blob, off + 32)?,  // sh_size
            rd_u32(blob, off + 40)?,  // sh_link
            rd_u64(blob, off + 48)?,  // sh_addralign
            rd_u64(blob, off + 56)?,  // sh_entsize
        ));
    }

    let shstr_off = raw_shs[e_shstrndx].3 as usize;
    let shstr_sz = raw_shs[e_shstrndx].4 as usize;
    let shstrtab = blob
        .get(shstr_off..shstr_off + shstr_sz)
        .ok_or_else(|| "shstrtab out of bounds".to_string())?;

    let mut sections: Vec<ElfSectionInfo> = raw_shs
        .into_iter()
        .map(|(sh_name, sh_type, sh_addr, sh_offset, sh_size, sh_link, sh_addralign, sh_entsize)| {
            ElfSectionInfo {
                name: read_cstr(shstrtab, sh_name as usize),
                sh_type,
                sh_addr,
                sh_offset,
                sh_size,
                sh_link,
                sh_addralign,
                sh_entsize,
            }
        })
        .collect();

    // Build flat executable image from SHT_PROGBITS sections (exact match to tinygrad elf.py)
    let mut max_fixed: usize = 0;
    for sh in &sections {
        if sh.sh_type == SHT_PROGBITS && sh.sh_addr != 0 {
            let end = (sh.sh_addr + sh.sh_size) as usize;
            if end > max_fixed {
                max_fixed = end;
            }
        }
    }
    let mut image = vec![0u8; max_fixed];
    for sh in &mut sections {
        if sh.sh_type != SHT_PROGBITS {
            continue;
        }
        let s_off = sh.sh_offset as usize;
        let s_sz = sh.sh_size as usize;
        let content = blob
            .get(s_off..s_off + s_sz)
            .ok_or_else(|| format!("section '{}' content out of bounds", sh.name))?;
        if sh.sh_addr != 0 {
            let dst = sh.sh_addr as usize;
            image[dst..dst + s_sz].copy_from_slice(content);
        } else {
            let align = sh.sh_addralign.max(1) as usize;
            let pad = (align - (image.len() % align)) % align;
            image.resize(image.len() + pad, 0);
            let start = image.len();
            image.extend_from_slice(content);
            sh.sh_addr = start as u64;
        }
    }

    // Parse symbol table (.symtab preferred, fallback .dynsym) for relocations & `.kd` lookup
    let sym_sh = sections
        .iter()
        .find(|s| s.sh_type == SHT_SYMTAB)
        .or_else(|| sections.iter().find(|s| s.sh_type == SHT_DYNSYM));

    let mut syms: Vec<(String, u16, u64)> = Vec::new();
    let mut kd_symbol_name: Option<String> = None;
    let mut kd_symbol_addr: Option<u64> = None;

    if let Some(ssh) = sym_sh {
        let str_sh = &sections[ssh.sh_link as usize];
        let strtab = &blob[str_sh.sh_offset as usize..(str_sh.sh_offset + str_sh.sh_size) as usize];
        let entsz = if ssh.sh_entsize > 0 { ssh.sh_entsize as usize } else { 24 };
        let count = (ssh.sh_size as usize) / entsz;
        for i in 0..count {
            let off = ssh.sh_offset as usize + i * entsz;
            let st_name = rd_u32(blob, off)?;
            let st_shndx = rd_u16(blob, off + 6)?;
            let st_value = rd_u64(blob, off + 8)?;
            let sname = read_cstr(strtab, st_name as usize);
            if sname.ends_with(".kd") {
                kd_symbol_name = Some(sname.clone());
                kd_symbol_addr = Some(st_value);
            }
            syms.push((sname, st_shndx, st_value));
        }
    }

    // Apply R_AMDGPU_REL64 relocations (if any; matches ops_amd.py:533-535)
    let sh_by_name: HashMap<String, u64> = sections.iter().map(|s| (s.name.clone(), s.sh_addr)).collect();
    let mut reloc_count = 0usize;
    for sh in &sections {
        if sh.sh_type != SHT_RELA && sh.sh_type != SHT_REL {
            continue;
        }
        let target_name = if sh.sh_type == SHT_RELA {
            sh.name.strip_prefix(".rela").unwrap_or(&sh.name)
        } else {
            sh.name.strip_prefix(".rel").unwrap_or(&sh.name)
        };
        if target_name == ".eh_frame" {
            continue;
        }
        let Some(&target_base) = sh_by_name.get(target_name) else {
            continue;
        };
        let is_rela = sh.sh_type == SHT_RELA;
        let entsz = if sh.sh_entsize > 0 {
            sh.sh_entsize as usize
        } else if is_rela {
            24
        } else {
            16
        };
        let count = (sh.sh_size as usize) / entsz;
        for i in 0..count {
            let off = sh.sh_offset as usize + i * entsz;
            let r_offset = rd_u64(blob, off)?;
            let r_info = rd_u64(blob, off + 8)?;
            let r_addend = if is_rela { rd_i64(blob, off + 16)? } else { 0 };
            let r_sym = (r_info >> 32) as usize;
            let r_type = (r_info & 0xffff_ffff) as u32;
            if r_type != R_AMDGPU_REL64 {
                return Err(format!("unsupported AMDGPU reloc type {}", r_type));
            }
            let (_, shndx, st_val) = syms
                .get(r_sym)
                .ok_or_else(|| format!("reloc sym index {} out of range", r_sym))?;
            let sym_addr = sections[*shndx as usize].sh_addr + st_val;
            let ploc = (target_base + r_offset) as usize;
            let val = (sym_addr as i64) - (ploc as i64) + r_addend;
            image[ploc..ploc + 8].copy_from_slice(&val.to_le_bytes());
            reloc_count += 1;
        }
    }

    // Locate .rodata kernel descriptor (prefer .rodata section addr, verify against .kd symbol if present)
    let rodata_offset = sections
        .iter()
        .find(|s| s.name == ".rodata")
        .or_else(|| sections.iter().find(|s| s.name.starts_with(".rodata")))
        .map(|s| s.sh_addr)
        .or(kd_symbol_addr)
        .ok_or_else(|| "HSACO ELF missing .rodata section / .kd descriptor".to_string())?;

    let ro = rodata_offset as usize;
    if ro + 64 > image.len() {
        return Err(format!(".rodata KD at {}..{} exceeds image size {}", ro, ro + 64, image.len()));
    }

    let kd = KernelDescriptor {
        group_segment_fixed_size: rd_u32(&image, ro + 0)?,
        private_segment_fixed_size: rd_u32(&image, ro + 4)?,
        kernarg_size: rd_u32(&image, ro + 8)?,
        kernel_code_entry_byte_offset: rd_i64(&image, ro + 16)?,
        compute_pgm_rsrc3: rd_u32(&image, ro + 44)?,
        compute_pgm_rsrc1: rd_u32(&image, ro + 48)?,
        compute_pgm_rsrc2: rd_u32(&image, ro + 52)?,
        kernel_code_properties: rd_u16(&image, ro + 56)?,
        kernarg_preload: rd_u16(&image, ro + 58)?,
    };

    // Align executable image to whole dwords (ops_amd.py:548)
    let aligned_len = (image.len() + 3) & !3;
    image.resize(aligned_len, 0);

    let lds_blocks = ((kd.group_segment_fixed_size + 511) / 512) & 0x1FF;
    let rsrc1 = kd.compute_pgm_rsrc1 | if is_gfx11 { 1 << 20 } else { 0 };
    let rsrc2 = kd.compute_pgm_rsrc2 | (lds_blocks << 15);
    let rsrc3 = kd.compute_pgm_rsrc3;
    let wave32 = (kd.kernel_code_properties & AMD_KERNEL_CODE_PROPERTIES_ENABLE_WAVEFRONT_SIZE32) != 0;
    let enable_dispatch_ptr = (kd.kernel_code_properties & AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_DISPATCH_PTR) != 0;
    let enable_private_segment_sgpr =
        (kd.kernel_code_properties & AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER) != 0;

    let entry_point_offset = (rodata_offset as i64 + kd.kernel_code_entry_byte_offset) as u64;

    Ok(LoadedHsaco {
        image,
        rodata_offset,
        entry_point_offset,
        kd_symbol_name,
        kd,
        rsrc1,
        rsrc2,
        rsrc3,
        wave32,
        kernarg_size: kd.kernarg_size,
        lds_size: kd.group_segment_fixed_size,
        private_size: kd.private_segment_fixed_size,
        enable_dispatch_ptr,
        enable_private_segment_sgpr,
        reloc_count,
        load_segments,
    })
}
