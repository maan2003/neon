#!/usr/bin/env python3
"""Zero-reexport DFlash-2 Q8_0 -> Q4_1 bundle converter + RDNA3 kernel hot-patcher.

Converts draft-only `*.q8_linear.weight` tensors inside `dflash_weights.bin` from
GGML Q8_0 (34 B / 32 weights) -> 4-byte-aligned Q4_1 (20 B / 32 weights = 1.70x smaller!):
  - Frees ~102.8 MiB of AMD:0 VRAM (+100+ hot MoE experts!)
  - Cuts draft weight traffic by 1.70x (~249.7 MiB -> ~146.9 MiB)
  - Leaves `commit_prefill*` / `commit_decode*` shared weights (`fc`, `ctx_kv_proj`)
    100% byte-identical in Q8_0 so WMMA prefill & commit kernels stay untouched!
  - Compiles & patches ONLY the `draft*` subgraphs' `rdna3_df_q8_*` kernels with
    `DFLASH_Q4_1=1` via offline comgr (ZERO GPU runs!).
  - Pure stdlib + on-the-fly `-nostdlib` clang C helper via ctypes (no numpy needed).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


_C_HELPER_SRC = r"""
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

static inline float u32_to_f32(u32 u) {
  union { u32 u; float f; } v;
  v.u = u;
  return v.f;
}
static inline u32 f32_to_u32(float f) {
  union { u32 u; float f; } v;
  v.f = f;
  return v.u;
}

static inline float f16_to_f32(u16 h) {
  u32 s = ((u32)(h & 0x8000u)) << 16;
  u32 e = (h >> 10) & 0x1Fu;
  u32 m = h & 0x03FFu;
  if (e == 0) {
    if (m == 0) return u32_to_f32(s);
    e = 1;
    while ((m & 0x0400u) == 0) { m <<= 1; e--; }
    m &= 0x03FFu;
    u32 fe = (e + (127u - 15u)) << 23;
    return u32_to_f32(s | fe | (m << 13));
  } else if (e == 31) {
    return u32_to_f32(s | 0x7F800000u | (m << 13));
  }
  return u32_to_f32(s | ((e + (127u - 15u)) << 23) | (m << 13));
}

static inline u16 f32_to_f16(float f) {
  u32 x = f32_to_u32(f);
  u32 sign = (x >> 16) & 0x8000u;
  u32 exp = (x >> 23) & 0xFFu;
  u32 mant = x & 0x007FFFFFu;
  if (exp == 255) {
    if (mant == 0) return (u16)(sign | 0x7C00u);
    return (u16)(sign | 0x7E00u | (mant >> 13));
  }
  int new_exp = (int)exp - 127 + 15;
  if (new_exp >= 31) {
    return (u16)(sign | 0x7BFFu);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) return (u16)sign;
    mant |= 0x00800000u;
    int shift = 14 - new_exp;
    u32 half = 1u << (shift - 1);
    u32 rem_mask = (1u << shift) - 1u;
    u32 rem = mant & rem_mask;
    u32 q = mant >> shift;
    if (rem > half || (rem == half && (q & 1u))) q++;
    return (u16)(sign | q);
  }
  u32 rem = mant & 0x1FFFu;
  u32 q = mant >> 13;
  if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
    q++;
    if (q == 0x0400u) {
      q = 0;
      new_exp++;
      if (new_exp >= 31) return (u16)(sign | 0x7C00u);
    }
  }
  return (u16)(sign | ((u32)new_exp << 10) | q);
}

void q8_0_to_q4_1_c(const u8* src, u8* dst, u64 n_blk, int do_stats, double* stats3) {
  double s_xy = 0.0, s_xx = 0.0, s_yy = 0.0;
  for (u64 b = 0; b < n_blk; ++b) {
    const u8* sb = src + b * 34ull;
    u8* db = dst + b * 20ull;
    u16 h_dq8 = (u16)sb[0] | ((u16)sb[1] << 8);
    float dq8 = f16_to_f32(h_dq8);
    float w[32];
    float wmin = 1e30f, wmax = -1e30f;
    for (int i = 0; i < 32; ++i) {
      float wi = (float)((i8)sb[2 + i]) * dq8;
      w[i] = wi;
      if (wi < wmin) wmin = wi;
      if (wi > wmax) wmax = wi;
    }
    float d = (wmax - wmin) * (1.0f / 15.0f);
    u16 d16 = f32_to_f16(d);
    u16 m16 = f32_to_f16(wmin);
    float d_eff = f16_to_f32(d16);
    float m_eff = f16_to_f32(m16);
    float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;

    db[0] = (u8)(d16 & 0xFFu);
    db[1] = (u8)(d16 >> 8);
    db[2] = (u8)(m16 & 0xFFu);
    db[3] = (u8)(m16 >> 8);

    for (int i = 0; i < 16; ++i) {
      float t0 = (w[2 * i] - m_eff) * inv_d;
      int q0 = (t0 <= 0.0f) ? 0 : (t0 >= 15.0f ? 15 : (int)(t0 + 0.5f));
      float t1 = (w[2 * i + 1] - m_eff) * inv_d;
      int q1 = (t1 <= 0.0f) ? 0 : (t1 >= 15.0f ? 15 : (int)(t1 + 0.5f));
      db[4 + i] = (u8)((q0 & 0xF) | ((q1 & 0xF) << 4));

      if (do_stats) {
        double a0 = (double)w[2 * i];
        double b0 = (double)(d_eff * (float)q0 + m_eff);
        double a1 = (double)w[2 * i + 1];
        double b1 = (double)(d_eff * (float)q1 + m_eff);
        s_xy += a0 * b0 + a1 * b1;
        s_xx += a0 * a0 + a1 * a1;
        s_yy += b0 * b0 + b1 * b1;
      }
    }
  }
  if (do_stats && stats3) {
    stats3[0] = s_xy;
    stats3[1] = s_xx;
    stats3[2] = s_yy;
  }
}
"""

_LIB_CACHE: ctypes.CDLL | None = None


def _get_c_lib() -> ctypes.CDLL:
  global _LIB_CACHE
  if _LIB_CACHE is not None:
    return _LIB_CACHE
  with tempfile.TemporaryDirectory(prefix="q41_conv_") as td:
    c_path = Path(td) / "conv.c"
    so_path = Path(td) / "libconv.so"
    c_path.write_text(_C_HELPER_SRC)
    cmd = [
      "clang", "-O3", "-shared", "-fPIC", "-nostdlib", "-ffreestanding",
      "-fno-builtin", "-fuse-ld=lld", "-o", str(so_path), str(c_path),
    ]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.q8_0_to_q4_1_c.argtypes = [
      ctypes.c_char_p,
      ctypes.c_char_p,
      ctypes.c_uint64,
      ctypes.c_int,
      ctypes.POINTER(ctypes.c_double),
    ]
    lib.q8_0_to_q4_1_c.restype = None
    _LIB_CACHE = lib
    return lib


def _v_perm_b32(src0: int, src1: int, sel: int) -> int:
  """Bit-exact AMD RDNA3 v_perm_b32(src0, src1, sel) model (src0=bytes 4..7, src1=bytes 0..3)."""
  b = [
    (src1 >> 0) & 0xFF, (src1 >> 8) & 0xFF, (src1 >> 16) & 0xFF, (src1 >> 24) & 0xFF,
    (src0 >> 0) & 0xFF, (src0 >> 8) & 0xFF, (src0 >> 16) & 0xFF, (src0 >> 24) & 0xFF,
  ]
  out = 0
  for i in range(4):
    s = (sel >> (8 * i)) & 0xFF
    out |= (b[s] << (8 * i))
  return out


def verify_vperm_dequant(q41_block: bytes) -> None:
  """Verify bit-exact equivalence between _gen_dflash_q4_1's v_perm_b32+1024f bit-hack and reference Q4_1 dequant."""
  assert len(q41_block) == 20
  dw, mw = struct.unpack("<ee", q41_block[:4])
  # Reference 32 weights
  ref = []
  for b in range(16):
    byte = q41_block[4 + b]
    q0 = byte & 0xF
    q1 = (byte >> 4) & 0xF
    ref.append(dw * q0 + mw)
    ref.append(dw * q1 + mw)
  # Kernel v_perm_b32 + 0x64006400u bit-hack on 4 uint32 words
  x = [0.123 * (i + 1) - 1.7 for i in range(32)]
  xsum = sum(x)
  dot_ref = sum(x[i] * ref[i] for i in range(32))
  a_kern = 0.0
  words = struct.unpack("<4I", q41_block[4:20])
  for wi, u in enumerate(words):
    ev = u & 0x0F0F0F0F
    od = (u >> 4) & 0x0F0F0F0F
    p01 = _v_perm_b32(od, ev, 0x05010400)
    p23 = _v_perm_b32(od, ev, 0x07030602)
    h = [
      _v_perm_b32(0x64006400, p01, 0x05010500),
      _v_perm_b32(0x64006400, p01, 0x05030502),
      _v_perm_b32(0x64006400, p23, 0x05010500),
      _v_perm_b32(0x64006400, p23, 0x05030502),
    ]
    for j, h2 in enumerate(h):
      f0, f1 = struct.unpack("<ee", struct.pack("<I", h2))
      idx = wi * 8 + j * 2
      a_kern += x[idx] * f0 + x[idx + 1] * f1
  dot_kern = a_kern * dw + (mw - 1024.0 * dw) * xsum
  err = abs(dot_ref - dot_kern)
  rel = err / (abs(dot_ref) + 1e-6)
  assert rel < 1e-4, f"v_perm_b32 kernel math mismatch: ref={dot_ref} kern={dot_kern} rel={rel}"


def _align256(n: int) -> int:
  return (n + 255) & ~255


def q8_0_to_q4_1_bytes(raw_q8: bytes, *, check_cos: bool = False) -> tuple[bytes, float | None]:
  """Fast C/ctypes Q8_0 (34 B/32) -> Q4_1 (20 B/32: half2(d,m) + 16B nibbles) converter."""
  nbytes = len(raw_q8)
  assert nbytes % 34 == 0, f"Q8_0 tensor size {nbytes} not divisible by 34"
  n_blk = nbytes // 34
  out_buf = ctypes.create_string_buffer(n_blk * 20)
  stats = (ctypes.c_double * 3)()
  lib = _get_c_lib()
  lib.q8_0_to_q4_1_c(raw_q8, out_buf, n_blk, 1 if check_cos else 0, stats)
  out_bytes = out_buf.raw
  cos_sim: float | None = None
  if check_cos:
    s_xy, s_xx, s_yy = stats[0], stats[1], stats[2]
    den = math.sqrt(s_xx * s_yy)
    cos_sim = (s_xy / den) if den > 0.0 else 1.0
  return out_bytes, cos_sim


def _unlink_and_write(path: Path, data: bytes) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.exists() or path.is_symlink():
    path.unlink()
  tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
  tmp.write_bytes(data)
  tmp.replace(path)


def main() -> int:
  ap = argparse.ArgumentParser(description="Convert draft-only DFlash-2 Q8_0 weights -> Q4_1 and hot-patch kernels.")
  ap.add_argument("--src-bundle", required=True, help="Source AOT bundle directory (never modified)")
  ap.add_argument("--out-bundle", required=True, help="Destination AOT bundle directory (hardlink clone)")
  ap.add_argument("--overwrite", action="store_true", help="Remove existing --out-bundle first")
  ap.add_argument("--arch", default="gfx1102", help="AMD GPU arch for DFlash draft kernels (default: gfx1102)")
  ap.add_argument("--workers", type=int, default=4, help="Parallel comgr compile workers")
  args = ap.parse_args()

  t0 = time.perf_counter()
  src_dir = Path(args.src_bundle).resolve()
  out_dir = Path(args.out_bundle).resolve()
  assert src_dir.exists() and (src_dir / "dflash_weights.bin").exists(), f"Missing dflash_weights.bin in {src_dir}"
  assert src_dir != out_dir, "--out-bundle must differ from --src-bundle"

  import hotpatch_bundle_kernels as hp

  # 1. Hardlink-clone src -> out
  n_links, t_clone = hp.clone_bundle_hardlink(src_dir, out_dir, overwrite=args.overwrite)
  print(f"[q4df] Hardlink-cloned {n_links} files from {src_dir.name} -> {out_dir.name} in {t_clone:.1f}ms")

  # 2. Scan ALL manifests for dflash_weights.bin regions & their consumers
  manifests: dict[str, dict[str, Any]] = {}
  for mpath in hp.discover_manifests(out_dir):
    sub = mpath.parent.name
    manifests[sub] = json.loads(mpath.read_text())

  regions: dict[tuple[int, int], dict[str, Any]] = {}
  for sub, m in manifests.items():
    bufs = m.get("buffers", [])
    df_ids: dict[int, tuple[int, int, str]] = {}
    for b in bufs:
      fb = b.get("file_binding")
      if fb and fb.get("path") == "dflash_weights.bin":
        key = (int(fb["offset"]), int(fb["nbytes"]))
        role = str(b.get("role", ""))
        df_ids[int(b["id"])] = (key[0], key[1], role)
        rec = regions.setdefault(key, {"roles": set(), "subs": set(), "kernels": set(), "byte_offsets": set()})
        rec["roles"].add(role)
        rec["subs"].add(sub)
    if not df_ids:
      continue
    for op in m.get("ops", []):
      if op.get("op") != "dispatch":
        continue
      kn = op.get("kernel_name", "")
      for ka in op.get("kernargs", []):
        if ka.get("kind") == "buf_ptr" and int(ka["buf_id"]) in df_ids:
          off, nb, _ = df_ids[int(ka["buf_id"])]
          regions[(off, nb)]["kernels"].add(kn)
          regions[(off, nb)]["byte_offsets"].add(int(ka.get("byte_offset", 0)))

  # 3. Select draft-only *.q8_linear.weight regions (NEVER shared with commit_*!)
  convert_keys: set[tuple[int, int]] = set()
  draft_subs_touched: set[str] = set()
  for key, info in sorted(regions.items()):
    off, nb = key
    roles = info["roles"]
    subs = info["subs"]
    is_q8_weight = any(r.endswith(".q8_linear.weight") for r in roles)
    is_draft_only = all(s.startswith("draft") for s in subs)
    all_df_q8_kernels = bool(info["kernels"]) and all(k.startswith("rdna3_df_q8_") for k in info["kernels"])
    if is_q8_weight and is_draft_only and all_df_q8_kernels and (nb % 34 == 0):
      assert info["byte_offsets"] == {0}, f"Non-zero byte_offset on {key}: {info['byte_offsets']}"
      convert_keys.add(key)
      draft_subs_touched.update(subs)

  print(
    f"[q4df] Found {len(regions)} unique dflash_weights.bin regions; "
    f"converting {len(convert_keys)} draft-only Q8_0 tensors across {len(draft_subs_touched)} draft subgraphs:"
  )

  # 4. Build fresh compact dflash_weights.bin (256B aligned)
  t_conv0 = time.perf_counter()
  src_bin = (src_dir / "dflash_weights.bin").read_bytes()
  chunks: list[bytes] = []
  cur_off = 0
  new_map: dict[tuple[int, int], tuple[int, int]] = {}
  old_q8_bytes = 0
  new_q41_bytes = 0
  cos_sims: list[tuple[str, float]] = []
  vperm_checked = 0

  for key in sorted(regions.keys()):
    old_off, old_nb = key
    raw = src_bin[old_off : old_off + old_nb]
    assert len(raw) == old_nb
    if key in convert_keys:
      data, cos = q8_0_to_q4_1_bytes(raw, check_cos=True)
      if vperm_checked < 64:
        for bi in range(min(8, len(data) // 20)):
          verify_vperm_dequant(data[bi * 20 : (bi + 1) * 20])
          vperm_checked += 1
      old_q8_bytes += old_nb
      new_q41_bytes += len(data)
      if cos is not None:
        role_lbl = sorted(regions[key]["roles"])[0]
        cos_sims.append((role_lbl, cos))
    else:
      data = raw
    new_off = cur_off
    new_nb = len(data)
    new_map[key] = (new_off, new_nb)
    chunks.append(data)
    pad = _align256(new_nb) - new_nb
    if pad:
      chunks.append(b"\x00" * pad)
    cur_off += new_nb + pad

  new_bin = b"".join(chunks)
  _unlink_and_write(out_dir / "dflash_weights.bin", new_bin)
  t_conv = time.perf_counter() - t_conv0

  min_cos = min(c for _, c in cos_sims)
  max_cos = max(c for _, c in cos_sims)
  avg_cos = sum(c for _, c in cos_sims) / len(cos_sims)
  for role_lbl, cos in cos_sims[:6]:
    print(f"  [cos_sim] {role_lbl:54s} = {cos:.6f}")
  print(
    f"  [cos_sim] ALL {len(cos_sims)} tensors: min={min_cos:.6f} avg={avg_cos:.6f} max={max_cos:.6f} "
    f"(v_perm_b32 bit-hack verified on {vperm_checked} real blocks in {t_conv:.2f}s!)"
  )
  assert min_cos > 0.990, f"Unexpected low Q4_1 cosine similarity: min={min_cos}"
  print(
    f"[q4df] dflash_weights.bin: {len(src_bin)/1048576:.2f} MiB -> {len(new_bin)/1048576:.2f} MiB "
    f"(converted {old_q8_bytes/1048576:.2f} -> {new_q41_bytes/1048576:.2f} MiB, "
    f"SAVED {(len(src_bin) - len(new_bin))/1048576:.2f} MiB AMD:0 VRAM!)"
  )

  # 5. Consistency check + collect unique rdna3_df_q8_* kernels inside draft* subgraphs
  os.environ["DFLASH_Q4_1"] = "1"
  unique_draft_q8: dict[str, dict[str, Any]] = {}
  for sub, m in sorted(manifests.items()):
    kby = {k["sha256"]: k for k in m["kernels"]}
    buf_key: dict[int, tuple[int, int]] = {}
    for b in m.get("buffers", []):
      fb = b.get("file_binding")
      if fb and fb.get("path") == "dflash_weights.bin":
        buf_key[int(b["id"])] = (int(fb["offset"]), int(fb["nbytes"]))
    for op in m.get("ops", []):
      if op.get("op") != "dispatch":
        continue
      kn = op.get("kernel_name", "")
      reads_converted = any(
        ka.get("kind") == "buf_ptr" and buf_key.get(int(ka["buf_id"])) in convert_keys
        for ka in op.get("kernargs", [])
      )
      if sub in draft_subs_touched and kn.startswith("rdna3_df_q8_"):
        assert reads_converted, f"Draft Q8_0 dispatch {kn} in {sub} does NOT read a converted Q4_1 weight!"
        if kn not in unique_draft_q8:
          kmeta = kby[op["kernel"]]
          unique_draft_q8[kn] = {"old_ka": int(op["kernarg_size"]), "kmeta": kmeta}
      else:
        assert not reads_converted, f"Non-patched dispatch {kn} in {sub} reads a converted Q4_1 weight!"

  print(f"[q4df] Compiling {len(unique_draft_q8)} unique draft Q4_1 kernels (arch={args.arch}, workers={args.workers})...")
  compiled: dict[str, dict[str, Any]] = {}
  with ThreadPoolExecutor(max_workers=args.workers) as pool:
    futs = [(kn, pool.submit(hp._compile_worker, (kn, args.arch, 248320))) for kn in sorted(unique_draft_q8.keys())]
    for kn, fut in futs:
      res = fut.result()
      kmeta = res["kmeta"]
      new_kn = res["new_kname"]
      assert new_kn.startswith("rdna3_df_q41_"), f"Expected Q4_1 kernel name, got {new_kn}"
      priv = int(kmeta.get("private_size", 0))
      lds = int(kmeta.get("lds_size", kmeta.get("group_size", 0)))
      ka = int(kmeta["kernarg_size"])
      old_ka = unique_draft_q8[kn]["old_ka"]
      assert priv == 0, f"Spill {priv}B in {new_kn}!"
      assert ka == old_ka, f"KA mismatch {ka} != {old_ka} for {kn}"
      compiled[kn] = res
      print(
        f"  {kn:52s} -> {new_kn:52s} V={res['vgpr']:2d} S={res['sgpr']:2d} "
        f"LDS={lds:4d}B spill=0B KA={ka}B ls={res['lsize']}"
      )

  # 6. Rewrite ALL manifests referencing dflash_weights.bin (buffer offsets/sizes) + patch draft* kernels
  n_manifests_updated = 0
  n_dispatches_patched = 0
  for sub, m in sorted(manifests.items()):
    changed = False
    for b in m.get("buffers", []):
      fb = b.get("file_binding")
      if fb and fb.get("path") == "dflash_weights.bin":
        key = (int(fb["offset"]), int(fb["nbytes"]))
        old_nb = key[1]
        new_off, new_nb = new_map[key]
        if fb["offset"] != new_off or fb["nbytes"] != new_nb or b["size_bytes"] != new_nb:
          fb["offset"] = new_off
          fb["nbytes"] = new_nb
          if new_nb != old_nb:
            assert b.get("dtype") in ("u8", "uchar", "unsigned char", "uint8"), f"Unexpected dtype {b.get('dtype')} for converted weight"
            b["size_bytes"] = new_nb
            b["numel"] = new_nb
          changed = True

    if sub in draft_subs_touched:
      sub_dir = out_dir / sub
      k_by_sha = {k["sha256"]: k for k in m["kernels"]}
      used_shas: set[str] = set()
      for op in m.get("ops", []):
        if op.get("op") != "dispatch":
          continue
        kn = op.get("kernel_name", "")
        if kn in compiled:
          res = compiled[kn]
          kmeta = dict(res["kmeta"])
          new_sha = res["sha256"]
          new_kn = res["new_kname"]
          elf_rel = kmeta["elf_file"]
          _unlink_and_write(sub_dir / elf_rel, res["raw_elf"])
          if new_sha not in k_by_sha:
            m["kernels"].append(kmeta)
            k_by_sha[new_sha] = kmeta
          op["kernel"] = new_sha
          op["kernel_name"] = new_kn
          op["local_size"] = list(res["lsize"])
          new_gs = []
          for ax, expr in enumerate(op["global_size"]):
            if isinstance(expr, dict) and expr.get("op") == "const":
              new_gs.append({"op": "const", "val": int(res["grid"][ax])})
            else:
              new_gs.append(expr)
          op["global_size"] = new_gs
          op["kernarg_size"] = int(kmeta["kernarg_size"])
          n_dispatches_patched += 1
          changed = True
        used_shas.add(op["kernel"])
      # Prune replaced unreferenced Q8_0 kernel entries from draft* manifests
      m["kernels"] = [k for k in m["kernels"] if k["sha256"] in used_shas]

    if changed:
      _unlink_and_write(out_dir / sub / "manifest.json", json.dumps(m, indent=2).encode("utf-8"))
      n_manifests_updated += 1

  dt = time.perf_counter() - t0
  print(
    f"[q4df] DONE in {dt:.2f}s: updated {n_manifests_updated} manifests, "
    f"patched {n_dispatches_patched} draft dispatches -> {out_dir}"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
