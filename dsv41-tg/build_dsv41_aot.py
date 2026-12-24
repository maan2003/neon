#!/usr/bin/env python3
"""Direct-HIP AOT `.hsaco` Bundle Builder for `dsv41-rs` (Zero-TinyGrad RDNA3 `gfx1102` + `gfx1103`).

Compiles ALL DeepSeek-V4.1-Flash-1214 (40L text backbone + 3L DSpark MTP) headerless HIP kernels
in parallel with unwrapped `clang++ -x hip -O3 -nogpuinc -nogpulib --cuda-device-only --no-gpu-bundle-output`,
validates every ELF against `dsv41-rs/src/elf.rs`'s exact AMDHSA `.kd` loader rules (0 errors,
0 register/scratch spills, exact C-ABI `kernarg_size`, `kd_symbol_addr == rodata_offset`), and
emits `<out_dir>/kernels/<arch>/*.hsaco` + `<out_dir>/manifest.json`.

Usage:
  python3 build_dsv41_aot.py --out /path/to/aot_bundle
  python3 build_dsv41_aot.py --out /tmp/dsv41_aot_test --jobs 32
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
from typing import Any

import rdna3_dsv41_kernels as K
import dsv41_hip_extra as E


# =============================================================================
# Exact Python Replica of `dsv41-rs/src/elf.rs::load_hsaco`
# =============================================================================
_ELFMAG = b"\x7fELF"
_ELFCLASS64 = 2
_EM_AMDGPU = 224
_SHT_PROGBITS = 1
_SHT_SYMTAB = 2
_SHT_RELA = 4
_SHT_REL = 9
_SHT_DYNSYM = 11
_PT_LOAD = 1
_R_AMDGPU_REL64 = 5

_AMD_KD_PROP_PRIV_SGPR = 1 << 0
_AMD_KD_PROP_DISPATCH_PTR = 1 << 1
_AMD_KD_PROP_WAVE32 = 1 << 10


def _read_cstr(tab: bytes, off: int) -> str:
  if off >= len(tab):
    return ""
  end = tab.find(b"\x00", off)
  if end < 0:
    end = len(tab)
  return tab[off:end].decode("utf-8", errors="replace")


def parse_hsaco_like_rust_elf(blob: bytes, *, is_gfx11: bool = True) -> dict[str, Any]:
  """Exact port of `dsv41-rs/src/elf.rs::load_hsaco` for build-time & test-time ELF verification."""
  if len(blob) < 64 or blob[:4] != _ELFMAG:
    raise ValueError("blob is not an ELF file (missing \\x7fELF magic)")
  if blob[4] != _ELFCLASS64:
    raise ValueError(f"expected ELF64 (class=2), got {blob[4]}")

  e_type, e_machine = struct.unpack_from("<HH", blob, 16)
  if e_machine != _EM_AMDGPU:
    raise ValueError(f"expected EM_AMDGPU (224), got {e_machine}")

  e_phoff, e_shoff = struct.unpack_from("<QQ", blob, 32)
  e_flags, _e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<IHHHHHH", blob, 48)

  load_segments: list[dict[str, int]] = []
  for i in range(e_phnum):
    off = e_phoff + i * e_phentsize
    if off + 56 <= len(blob):
      p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz = struct.unpack_from("<IIQQQQQ", blob, off)
      if p_type == _PT_LOAD:
        load_segments.append({
          "p_flags": p_flags, "p_offset": p_offset, "p_vaddr": p_vaddr,
          "p_filesz": p_filesz, "p_memsz": p_memsz,
        })

  if e_shstrndx >= e_shnum:
    raise ValueError(f"invalid e_shstrndx {e_shstrndx} >= e_shnum {e_shnum}")

  raw_shs = []
  for i in range(e_shnum):
    off = e_shoff + i * e_shentsize
    sh_name, sh_type, _sh_flags, sh_addr, sh_offset, sh_size, sh_link, _sh_info, sh_addralign, sh_entsize = (
      struct.unpack_from("<IIQQQQIIQQ", blob, off)
    )
    raw_shs.append([sh_name, sh_type, sh_addr, sh_offset, sh_size, sh_link, sh_addralign, sh_entsize])

  shstr_off, shstr_sz = raw_shs[e_shstrndx][3], raw_shs[e_shstrndx][4]
  shstrtab = blob[shstr_off : shstr_off + shstr_sz]
  sections: list[dict[str, Any]] = []
  for r in raw_shs:
    sections.append({
      "name": _read_cstr(shstrtab, r[0]),
      "sh_type": r[1],
      "sh_addr": r[2],
      "sh_offset": r[3],
      "sh_size": r[4],
      "sh_link": r[5],
      "sh_addralign": r[6],
      "sh_entsize": r[7],
    })

  max_fixed = 0
  for sh in sections:
    if sh["sh_type"] == _SHT_PROGBITS and sh["sh_addr"] != 0:
      max_fixed = max(max_fixed, sh["sh_addr"] + sh["sh_size"])
  image = bytearray(max_fixed)
  for sh in sections:
    if sh["sh_type"] != _SHT_PROGBITS:
      continue
    s_off, s_sz = sh["sh_offset"], sh["sh_size"]
    content = blob[s_off : s_off + s_sz]
    if len(content) != s_sz:
      raise ValueError(f"section {sh['name']!r} out of bounds")
    if sh["sh_addr"] != 0:
      dst = sh["sh_addr"]
      image[dst : dst + s_sz] = content
    else:
      align = max(sh["sh_addralign"], 1)
      pad = (align - (len(image) % align)) % align
      image.extend(b"\x00" * pad)
      start = len(image)
      image.extend(content)
      sh["sh_addr"] = start

  sym_sh = next((s for s in sections if s["sh_type"] == _SHT_SYMTAB), None)
  if sym_sh is None:
    sym_sh = next((s for s in sections if s["sh_type"] == _SHT_DYNSYM), None)

  syms: list[tuple[str, int, int]] = []
  kd_symbol_name: str | None = None
  kd_symbol_addr: int | None = None
  if sym_sh is not None:
    str_sh = sections[sym_sh["sh_link"]]
    strtab = blob[str_sh["sh_offset"] : str_sh["sh_offset"] + str_sh["sh_size"]]
    entsz = sym_sh["sh_entsize"] if sym_sh["sh_entsize"] > 0 else 24
    count = sym_sh["sh_size"] // entsz
    for i in range(count):
      off = sym_sh["sh_offset"] + i * entsz
      st_name, _st_info, _st_other, st_shndx, st_value, _st_size = struct.unpack_from("<IBBHQQ", blob, off)
      sname = _read_cstr(strtab, st_name)
      if sname.endswith(".kd"):
        kd_symbol_name = sname
        kd_symbol_addr = st_value
      syms.append((sname, st_shndx, st_value))

  sh_by_name = {s["name"]: s["sh_addr"] for s in sections}
  reloc_count = 0
  for sh in sections:
    if sh["sh_type"] not in (_SHT_RELA, _SHT_REL):
      continue
    is_rela = sh["sh_type"] == _SHT_RELA
    tname = sh["name"][5:] if (is_rela and sh["name"].startswith(".rela")) else (
      sh["name"][4:] if (not is_rela and sh["name"].startswith(".rel")) else sh["name"]
    )
    if tname == ".eh_frame" or tname not in sh_by_name:
      continue
    target_base = sh_by_name[tname]
    entsz = sh["sh_entsize"] if sh["sh_entsize"] > 0 else (24 if is_rela else 16)
    count = sh["sh_size"] // entsz
    for i in range(count):
      off = sh["sh_offset"] + i * entsz
      r_offset, r_info = struct.unpack_from("<QQ", blob, off)
      r_addend = struct.unpack_from("<q", blob, off + 16)[0] if is_rela else 0
      r_sym = r_info >> 32
      r_type = r_info & 0xFFFFFFFF
      if r_type != _R_AMDGPU_REL64:
        raise ValueError(f"unsupported AMDGPU reloc type {r_type}")
      _, shndx, st_val = syms[r_sym]
      sym_addr = sections[shndx]["sh_addr"] + st_val
      ploc = target_base + r_offset
      val = sym_addr - ploc + r_addend
      struct.pack_into("<q", image, ploc, val)
      reloc_count += 1

  rodata_sh = next((s for s in sections if s["name"] == ".rodata"), None)
  if rodata_sh is None:
    rodata_sh = next((s for s in sections if s["name"].startswith(".rodata")), None)
  rodata_offset = rodata_sh["sh_addr"] if rodata_sh is not None else kd_symbol_addr
  if rodata_offset is None:
    raise ValueError("HSACO ELF missing .rodata section / .kd descriptor")
  if rodata_offset + 64 > len(image):
    raise ValueError(f".rodata KD at {rodata_offset}..{rodata_offset + 64} exceeds image size {len(image)}")

  gs_sz, ps_sz, ka_sz = struct.unpack_from("<III", image, rodata_offset)
  entry_byte_off = struct.unpack_from("<q", image, rodata_offset + 16)[0]
  rsrc3, rsrc1, rsrc2, props, preload = struct.unpack_from("<IIIHH", image, rodata_offset + 44)
  lds_blocks = ((gs_sz + 511) // 512) & 0x1FF
  final_rsrc1 = rsrc1 | ((1 << 20) if is_gfx11 else 0)
  final_rsrc2 = rsrc2 | (lds_blocks << 15)
  entry_point_offset = rodata_offset + entry_byte_off

  has_note = any(s["name"] == ".note" for s in sections)
  return {
    "image_size": (len(image) + 3) & ~3,
    "e_type": e_type,
    "e_machine": e_machine,
    "e_flags": e_flags,
    "has_note": has_note,
    "rodata_offset": rodata_offset,
    "kd_symbol_name": kd_symbol_name,
    "kd_symbol_addr": kd_symbol_addr,
    "entry_point_offset": entry_point_offset,
    "lds_size": gs_sz,
    "private_size": ps_sz,
    "kernarg_size": ka_sz,
    "rsrc1": final_rsrc1,
    "rsrc2": final_rsrc2,
    "rsrc3": rsrc3,
    "wave32": bool(props & _AMD_KD_PROP_WAVE32),
    "enable_dispatch_ptr": bool(props & _AMD_KD_PROP_DISPATCH_PTR),
    "enable_private_segment_sgpr": bool(props & _AMD_KD_PROP_PRIV_SGPR),
    "kernarg_preload": preload,
    "reloc_count": reloc_count,
    "load_segment_count": len(load_segments),
  }


# =============================================================================
# Single-Kernel Compiler Worker
# =============================================================================
def _grab_int(text: str, pat: str, default: int = -1) -> int:
  m = re.search(pat, text)
  return int(m.group(1)) if m else default


def compile_one_hsaco(
  spec: E.KernelSpec,
  arch: str,
  out_dir: Path,
  clangxx: str,
) -> dict[str, Any]:
  t0 = time.perf_counter()
  rel_hsaco = f"kernels/{arch}/{spec.name}.hsaco"
  abs_hsaco = out_dir / rel_hsaco
  abs_hsaco.parent.mkdir(parents=True, exist_ok=True)

  with tempfile.TemporaryDirectory(prefix=f"dsv41_aot_{arch}_{spec.name}_") as td:
    hip_p = os.path.join(td, f"{spec.name}.hip")
    with open(hip_p, "w", encoding="utf-8") as f:
      f.write(spec.src)
    cmd = [
      clangxx,
      "-x", "hip",
      f"--offload-arch={arch}",
      "--cuda-device-only",
      "--no-gpu-bundle-output",
      "-O3",
      "-nogpuinc",
      "-nogpulib",
      "-Rpass-analysis=kernel-resource-usage",
      "-o", str(abs_hsaco),
      hip_p,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
      raise RuntimeError(f"Compile failed for {spec.name} ({arch}):\n{proc.stderr}")

  stderr = proc.stderr
  vgpr = _grab_int(stderr, r"VGPRs:\s*(\d+)")
  sgpr = _grab_int(stderr, r"TotalSGPRs:\s*(\d+)")
  lds_rpt = _grab_int(stderr, r"LDS Size \[bytes/block\]:\s*(\d+)")
  scratch = _grab_int(stderr, r"ScratchSize \[bytes/lane\]:\s*(\d+)")
  vgpr_spill = _grab_int(stderr, r"VGPRs Spill:\s*(\d+)")
  sgpr_spill = _grab_int(stderr, r"SGPRs Spill:\s*(\d+)")
  occ = _grab_int(stderr, r"Occupancy \[waves/SIMD\]:\s*(\d+)")
  dyn_stack = ("Dynamic Stack: True" in stderr)

  if scratch != 0 or vgpr_spill != 0 or sgpr_spill != 0 or dyn_stack:
    raise RuntimeError(
      f"Spill/scratch violation in {spec.name} ({arch}): "
      f"scratch={scratch}, vgpr_spill={vgpr_spill}, sgpr_spill={sgpr_spill}, dyn_stack={dyn_stack}"
    )

  blob = abs_hsaco.read_bytes()
  elf_info = parse_hsaco_like_rust_elf(blob, is_gfx11=arch.startswith("gfx11"))

  # Strict invariants required by `dsv41-rs/src/elf.rs` & `kfd.rs`!
  expected_kd = f"{spec.name}.kd"
  if elf_info["kd_symbol_name"] != expected_kd:
    raise RuntimeError(f"{spec.name} ({arch}): expected KD symbol {expected_kd!r}, got {elf_info['kd_symbol_name']!r}")
  if elf_info["kd_symbol_addr"] != elf_info["rodata_offset"]:
    raise RuntimeError(
      f"{spec.name} ({arch}): .rodata offset {hex(elf_info['rodata_offset'])} != .kd symbol addr {hex(elf_info['kd_symbol_addr'])} "
      f"(extra .rodata constants before .kd would break dsv41-rs/src/elf.rs!)"
    )
  if not elf_info["wave32"]:
    raise RuntimeError(f"{spec.name} ({arch}): kernel is not Wave32!")
  if elf_info["private_size"] != 0 or elf_info["enable_private_segment_sgpr"]:
    raise RuntimeError(f"{spec.name} ({arch}): unexpected private segment usage: {elf_info}")
  if elf_info["enable_dispatch_ptr"]:
    raise RuntimeError(f"{spec.name} ({arch}): unexpected enable_dispatch_ptr=True (uses hidden dispatch_ptr)")
  if elf_info["kernarg_preload"] != 0:
    raise RuntimeError(f"{spec.name} ({arch}): unexpected kernarg_preload={elf_info['kernarg_preload']}")
  if elf_info["kernarg_size"] != spec.kernarg_size:
    raise RuntimeError(
      f"{spec.name} ({arch}): .kd kernarg_size={elf_info['kernarg_size']} != manifest signature size={spec.kernarg_size}"
    )

  sha256 = hashlib.sha256(blob).hexdigest()
  elapsed_ms = (time.perf_counter() - t0) * 1000.0

  return {
    "name": spec.name,
    "arch": arch,
    "hsaco": rel_hsaco,
    "symbol": spec.name,
    "kd_symbol": expected_kd,
    "block_dim": list(spec.block_dim),
    "shared_mem_bytes": elf_info["lds_size"],
    "kernarg_size": elf_info["kernarg_size"],
    "kernarg_signature": spec.kernarg_signature,
    "grid_rule": spec.grid_rule,
    "description": spec.description,
    "vgprs": vgpr,
    "sgprs": sgpr,
    "lds_reported": lds_rpt,
    "scratch_bytes": scratch,
    "vgpr_spills": vgpr_spill,
    "sgpr_spills": sgpr_spill,
    "occupancy": occ,
    "wave32": elf_info["wave32"],
    "elf_bytes": len(blob),
    "sha256": sha256,
    "compile_ms": round(elapsed_ms, 2),
  }


# =============================================================================
# Full Bundle Builder
# =============================================================================
def build_aot_bundle(
  out_dir: str | Path,
  *,
  archs: tuple[str, ...] = ("gfx1102", "gfx1103"),
  clangxx: str | None = None,
  jobs: int | None = None,
  verbose: bool = True,
) -> dict[str, Any]:
  t_start = time.perf_counter()
  out_path = Path(out_dir).expanduser().resolve()
  out_path.mkdir(parents=True, exist_ok=True)

  cc = clangxx or K.find_unwrapped_clang()
  n_jobs = jobs or min(32, max(4, (os.cpu_count() or 8)))

  tasks: list[tuple[str, int, E.KernelSpec]] = []
  idx = 0
  for arch in archs:
    specs = E.collect_gfx1102_kernels() if arch == "gfx1102" else E.collect_gfx1103_kernels()
    for sp in specs:
      tasks.append((arch, idx, sp))
      idx += 1

  if verbose:
    print(f"[build_dsv41_aot] Compiling {len(tasks)} kernels across {archs} with {cc} (jobs={n_jobs})...", flush=True)

  results_by_idx: dict[int, dict[str, Any]] = {}
  with ThreadPoolExecutor(max_workers=n_jobs) as pool:
    fut_map = {
      pool.submit(compile_one_hsaco, sp, arch, out_path, cc): (i, arch, sp.name)
      for arch, i, sp in tasks
    }
    for fut in as_completed(fut_map):
      i, arch, kname = fut_map[fut]
      results_by_idx[i] = fut.result()

  ordered = [results_by_idx[i] for i in range(len(tasks))]
  total_s = time.perf_counter() - t_start

  manifest: dict[str, Any] = {
    "format": "dsv41_aot_hip_v1",
    "version": 1,
    "compiler": cc,
    "archs": list(archs),
    "kernels_dir": "kernels",
    "kernel_count": len(ordered),
    "build_seconds": round(total_s, 3),
    "kernels": ordered,
  }

  manifest_path = out_path / "manifest.json"
  tmp_path = out_path / f"manifest.json.tmp.{os.getpid()}"
  with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
  os.replace(tmp_path, manifest_path)

  if verbose:
    by_arch = {a: sum(1 for k in ordered if k["arch"] == a) for a in archs}
    max_vgpr = max(k["vgprs"] for k in ordered)
    max_lds = max(k["shared_mem_bytes"] for k in ordered)
    tot_kb = sum(k["elf_bytes"] for k in ordered) / 1024.0
    print(
      f"[build_dsv41_aot] DONE in {total_s:.2f}s: {len(ordered)} kernels {by_arch}, "
      f"0 errors, 0 spills, max VGPR={max_vgpr}, max LDS={max_lds} B, total ELF={tot_kb:.1f} KiB -> {manifest_path}",
      flush=True,
    )
  return manifest


def main() -> None:
  ap = argparse.ArgumentParser(description="Build Direct-HIP RDNA3 AOT .hsaco bundle for dsv41-rs")
  ap.add_argument("--out", required=True, help="Output directory for kernels/ and manifest.json")
  ap.add_argument("--archs", default="gfx1102,gfx1103", help="Comma-separated target AMDGPU archs")
  ap.add_argument("--clang", default=None, help="Path to unwrapped clang++ binary")
  ap.add_argument("--jobs", type=int, default=None, help="Parallel compile workers")
  ap.add_argument("--quiet", action="store_true", help="Suppress progress output")
  args = ap.parse_args()
  archs = tuple(a.strip() for a in args.archs.split(",") if a.strip())
  build_aot_bundle(args.out, archs=archs, clangxx=args.clang, jobs=args.jobs, verbose=not args.quiet)


if __name__ == "__main__":
  main()
