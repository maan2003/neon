#!/usr/bin/env python3
"""Streaming zero-RAM-blowup EXL3 MoE expert packer -> 4K-aligned `experts.bin`.

Reads `model.safetensors.index.json` (or single `model.safetensors`) from
`--model-dir`, discovers MoE expert tensors dynamically across any layer naming
pattern (e.g. `model.language_model.layers.{L}.ffn.experts.{E}.{w1,w2}.{trellis,suh,svh}`),
and streams them one MoE layer at a time via `mmap` + `POSIX_FADV_DONTNEED` into
the locked 4K-aligned flat file `experts.bin` + `experts_manifest.json`.

Locked packed MoE expert slot ABI (auto-detected from trellis shape; latent=768, hidden=4096):
  `sc_3.12bpw` (K=3, `[48, 256, 48]` / `[256, 48, 48]` int16):
  - `OFF_W1_TRELLIS = 0`         (`1,179,648` B)
  - `OFF_W2_TRELLIS = 1,179,648` (`1,179,648` B)
  - `OFF_W1_SUH     = 2,359,296` (`1,536` B, `[768]` fp16)
  - `OFF_W1_SVH     = 2,360,832` (`8,192` B, `[4096]` fp16)
  - `OFF_W2_SUH     = 2,369,024` (`8,192` B, `[4096]` fp16)
  - `OFF_W2_SVH     = 2,377,216` (`1,536` B, `[768]` fp16)
  - `EXPERT_RAW_BYTES  = 2,378,752`
  - `EXPERT_SLOT_BYTES = 2,379,776` (`581 * 4096`, trailing 1,024 B zero-padded)

  `sc_2.12bpw` (K=2, `[48, 256, 32]` / `[256, 48, 32]` int16):
  - `OFF_W1_TRELLIS_K2 = 0`         (`786,432` B)
  - `OFF_W2_TRELLIS_K2 = 786,432`   (`786,432` B)
  - `OFF_W1_SUH_K2     = 1,572,864` (`1,536` B, `[768]` fp16)
  - `OFF_W1_SVH_K2     = 1,574,400` (`8,192` B, `[4096]` fp16)
  - `OFF_W2_SUH_K2     = 1,582,592` (`8,192` B, `[4096]` fp16)
  - `OFF_W2_SVH_K2     = 1,590,784` (`1,536` B, `[768]` fp16)
  - `EXPERT_RAW_BYTES_K2  = 1,592,320`
  - `EXPERT_SLOT_BYTES_K2 = 1,593,344` (`389 * 4096`, trailing 1,024 B zero-padded)

Flat offset of `(moe_layer_idx, eid)`:
  `((moe_layer_idx * experts_per_layer) + eid) * slot_bytes`

Usage:
  python3 pack_experts.py --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview-exl3
  python3 pack_experts.py --model-dir /path/to/model --out /fast/experts.bin --nocow --verify
  python3 pack_experts.py --test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

# ---------------------------------------------------------------------------
# Locked Expert Slot ABI (EXACT, shared with nvme_streamer.py & HIP kernels)
# ---------------------------------------------------------------------------
MANIFEST_VERSION = 1
PAGE_SIZE = 4096

OFF_W1_TRELLIS = 0
W1_TRELLIS_BYTES = 48 * 256 * 48 * 2      # 1,179,648
OFF_W2_TRELLIS = 1_179_648
W2_TRELLIS_BYTES = 256 * 48 * 48 * 2      # 1,179,648
OFF_W1_SUH = 2_359_296
W1_SUH_BYTES = 768 * 2                    # 1,536
OFF_W1_SVH = 2_360_832
W1_SVH_BYTES = 4096 * 2                   # 8,192
OFF_W2_SUH = 2_369_024
W2_SUH_BYTES = 4096 * 2                   # 8,192
OFF_W2_SVH = 2_377_216
W2_SVH_BYTES = 768 * 2                    # 1,536
EXPERT_RAW_BYTES = 2_378_752
EXPERT_SLOT_BYTES = 2_379_776             # 581 * 4096
EXPERT_PAD_BYTES = EXPERT_SLOT_BYTES - EXPERT_RAW_BYTES  # 1,024

# Locked K=2.0 (sc_2.12bpw) Expert Slot ABI
OFF_W1_TRELLIS_K2 = 0
W1_TRELLIS_BYTES_K2 = 48 * 256 * 32 * 2   # 786,432
OFF_W2_TRELLIS_K2 = 786_432
W2_TRELLIS_BYTES_K2 = 256 * 48 * 32 * 2   # 786,432
OFF_W1_SUH_K2 = 1_572_864
OFF_W1_SVH_K2 = 1_574_400
OFF_W2_SUH_K2 = 1_582_592
OFF_W2_SVH_K2 = 1_590_784
EXPERT_RAW_BYTES_K2 = 1_592_320
EXPERT_SLOT_BYTES_K2 = 1_593_344          # 389 * 4096
EXPERT_PAD_BYTES_K2 = EXPERT_SLOT_BYTES_K2 - EXPERT_RAW_BYTES_K2  # 1,024

FIELD_SPEC: tuple[tuple[str, int, int, str, tuple[int, ...]], ...] = (
    ("w1.trellis", OFF_W1_TRELLIS, W1_TRELLIS_BYTES, "I16", (48, 256, 48)),
    ("w2.trellis", OFF_W2_TRELLIS, W2_TRELLIS_BYTES, "I16", (256, 48, 48)),
    ("w1.suh",     OFF_W1_SUH,     W1_SUH_BYTES,     "F16", (768,)),
    ("w1.svh",     OFF_W1_SVH,     W1_SVH_BYTES,     "F16", (4096,)),
    ("w2.suh",     OFF_W2_SUH,     W2_SUH_BYTES,     "F16", (4096,)),
    ("w2.svh",     OFF_W2_SVH,     W2_SVH_BYTES,     "F16", (768,)),
)
FIELD_SPEC_K2: tuple[tuple[str, int, int, str, tuple[int, ...]], ...] = (
    ("w1.trellis", OFF_W1_TRELLIS_K2, W1_TRELLIS_BYTES_K2, "I16", (48, 256, 32)),
    ("w2.trellis", OFF_W2_TRELLIS_K2, W2_TRELLIS_BYTES_K2, "I16", (256, 48, 32)),
    ("w1.suh",     OFF_W1_SUH_K2,     W1_SUH_BYTES,        "F16", (768,)),
    ("w1.svh",     OFF_W1_SVH_K2,     W1_SVH_BYTES,        "F16", (4096,)),
    ("w2.suh",     OFF_W2_SUH_K2,     W2_SUH_BYTES,        "F16", (4096,)),
    ("w2.svh",     OFF_W2_SVH_K2,     W2_SVH_BYTES,        "F16", (768,)),
)
REQUIRED_PARTS: tuple[str, ...] = tuple(f[0] for f in FIELD_SPEC)


def field_spec_for_k(k_bits: int) -> tuple[tuple[str, int, int, str, tuple[int, ...]], ...]:
  if k_bits == 3:
    return FIELD_SPEC
  if k_bits == 2:
    return FIELD_SPEC_K2
  raise ValueError(f"Unsupported EXL3 k_bits={k_bits!r}; expected 2 or 3")


def slot_bytes_for_k(k_bits: int) -> tuple[int, int, int]:
  """Return `(raw_bytes, slot_bytes, pad_bytes)` for `k_bits in (2, 3)`."""
  if k_bits == 3:
    return EXPERT_RAW_BYTES, EXPERT_SLOT_BYTES, EXPERT_PAD_BYTES
  if k_bits == 2:
    return EXPERT_RAW_BYTES_K2, EXPERT_SLOT_BYTES_K2, EXPERT_PAD_BYTES_K2
  raise ValueError(f"Unsupported EXL3 k_bits={k_bits!r}; expected 2 or 3")

# Dynamic regex supporting any prefix/submodule naming around `layers.{L}...experts.{E}.{w1,w2}.{trellis,suh,svh}`
_EXPERT_TENSOR_RE = re.compile(
    r"^(?P<prefix>.*?layers\.)(?P<layer>\d+)\.(?P<mid>(?:[^.]+\.)*)experts\.(?P<eid>\d+)\.(?P<part>(?:w1|w2)\.(?:trellis|suh|svh))$"
)


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
  if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
    try:
      os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
      pass


def _fadvise_sequential(fd: int) -> None:
  if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
    try:
      os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
    except OSError:
      pass


def _try_set_nocow(fd: int, path: Path, *, quiet: bool = False) -> bool:
  """Attempt to set Linux `FS_NOCOW_FL` (`chattr +C`) on an empty file (btrfs O_DIRECT optimization).

  Tries native `FS_IOC_GETFLAGS`/`FS_IOC_SETFLAGS` ioctl first (works without `chattr` on PATH),
  falling back to `chattr +C` if installed. Non-fatal on filesystems without CoW (ext4/xfs/tmpfs).
  """
  if sys.platform.startswith("linux"):
    long_sz = struct.calcsize("=l")
    fs_ioc_getflags = 0x80006601 | (long_sz << 16)
    fs_ioc_setflags = 0x40006602 | (long_sz << 16)
    fs_nocow_fl = 0x00800000
    buf = bytearray(max(8, long_sz))
    try:
      fcntl.ioctl(fd, fs_ioc_getflags, buf, True)
      flags = struct.unpack_from("=I", buf, 0)[0]
      if not (flags & fs_nocow_fl):
        struct.pack_into("=I", buf, 0, flags | fs_nocow_fl)
        fcntl.ioctl(fd, fs_ioc_setflags, buf, True)
      return True
    except OSError as exc:
      if exc.errno in (errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL):
        if not quiet:
          print(f"[pack_experts] --nocow ignored (filesystem does not support FS_NOCOW_FL: {exc})", flush=True)
        return False
      # Fall through to chattr fallback for other errors if available.

  chattr_bin = shutil.which("chattr")
  if chattr_bin:
    proc = subprocess.run([chattr_bin, "+C", str(path)], capture_output=True, text=True)
    if proc.returncode == 0:
      return True
    if not quiet:
      msg = (proc.stderr or proc.stdout).strip()
      print(f"[pack_experts] --nocow via chattr +C skipped: {msg or f'exit {proc.returncode}'}", flush=True)
    return False

  if not quiet:
    print("[pack_experts] --nocow skipped (neither FS_NOCOW_FL ioctl nor chattr available)", flush=True)
  return False


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
  """Read only the JSON header of a `.safetensors` file (zero tensor data read)."""
  with open(path, "rb") as f:
    raw_len = f.read(8)
    if len(raw_len) != 8:
      raise ValueError(f"Truncated safetensors file: {path}")
    header_len = struct.unpack("<Q", raw_len)[0]
    raw_hdr = f.read(header_len)
    if len(raw_hdr) != header_len:
      raise ValueError(f"Truncated safetensors header in {path}")
  header = json.loads(raw_hdr.decode("utf-8"))
  return 8 + header_len, header


@dataclass(frozen=True)
class _TensorLoc:
  shard_name: str
  tensor_name: str
  file_offset: int
  nbytes: int
  dtype: str
  shape: tuple[int, ...]


@dataclass
class _DiscoveredModel:
  model_dir: Path
  moe_decoder_layers: list[int]
  experts_per_layer: int
  tensor_pattern: str
  k_bits: int
  slot_bytes: int
  # plan[moe_layer_idx][eid][part] -> _TensorLoc
  plan: list[list[dict[str, _TensorLoc]]]
  # shard_last_layer[shard_name] = last moe_layer_idx that reads from this shard
  shard_last_layer: dict[str, int]


def discover_expert_tensors(model_dir: str | os.PathLike[str]) -> _DiscoveredModel:
  """Discover all MoE expert tensors dynamically from `model.safetensors.index.json` or `model.safetensors`."""
  mdir = Path(model_dir).resolve()
  index_path = mdir / "model.safetensors.index.json"
  single_path = mdir / "model.safetensors"

  if index_path.exists():
    with open(index_path, "r", encoding="utf-8") as f:
      idx_data = json.load(f)
    weight_map: dict[str, str] = idx_data["weight_map"]
  elif single_path.exists():
    _, hdr = _read_safetensors_header(single_path)
    weight_map = {k: "model.safetensors" for k in hdr.keys() if k != "__metadata__"}
  else:
    raise FileNotFoundError(
        f"Neither model.safetensors.index.json nor model.safetensors found in {mdir}"
    )

  # Group matched expert tensor names by (decoder_layer, eid) -> part -> (shard_name, tensor_name)
  by_layer_eid: dict[int, dict[int, dict[str, tuple[str, str]]]] = {}
  needed_shards: set[str] = set()
  detected_pattern: str | None = None

  for tname, shard_name in weight_map.items():
    if tname.startswith("mtp.") or ".mtp." in tname:
      continue
    m = _EXPERT_TENSOR_RE.match(tname)
    if not m:
      continue
    layer_idx = int(m.group("layer"))
    eid = int(m.group("eid"))
    part = m.group("part")
    if detected_pattern is None:
      detected_pattern = f"{m.group('prefix')}{{layer_idx}}.{m.group('mid')}experts.{{eid}}.{{w1,w2}}.{{trellis,suh,svh}}"
    by_layer_eid.setdefault(layer_idx, {}).setdefault(eid, {})[part] = (shard_name, tname)
    needed_shards.add(shard_name)

  if not by_layer_eid:
    raise ValueError(f"No MoE expert tensors matching EXL3 pattern found in {mdir}")

  moe_decoder_layers = sorted(by_layer_eid.keys())
  expected_eids = sorted(by_layer_eid[moe_decoder_layers[0]].keys())
  experts_per_layer = len(expected_eids)
  if expected_eids != list(range(experts_per_layer)):
    raise ValueError(
        f"Non-contiguous expert IDs in decoder layer {moe_decoder_layers[0]}: "
        f"count={experts_per_layer}, min={expected_eids[0]}, max={expected_eids[-1]}"
    )

  # Read safetensors headers ONLY for shards containing expert tensors.
  shard_headers: dict[str, tuple[int, dict[str, Any]]] = {}
  for sname in sorted(needed_shards):
    spath = mdir / sname
    if not spath.exists():
      raise FileNotFoundError(f"Referenced safetensors shard missing: {spath}")
    shard_headers[sname] = _read_safetensors_header(spath)

  # Auto-detect k_bits (K=2 for shape (..., 32) vs K=3 for shape (..., 48)) from w1.trellis shape.
  first_parts = by_layer_eid[moe_decoder_layers[0]][0]
  if "w1.trellis" not in first_parts:
    raise ValueError(f"Missing w1.trellis for decoder layer {moe_decoder_layers[0]} expert 0")
  first_sname, first_tname = first_parts["w1.trellis"]
  first_meta = shard_headers[first_sname][1].get(first_tname)
  if first_meta is None:
    raise KeyError(f"Tensor {first_tname} listed in index but missing from shard {first_sname}")
  first_shape = tuple(int(d) for d in first_meta.get("shape", ()))
  if first_shape == (48, 256, 32):
    k_bits = 2
  elif first_shape == (48, 256, 48):
    k_bits = 3
  else:
    raise ValueError(
        f"Unsupported EXL3 MoE trellis shape {first_shape} for {first_tname}; "
        f"expected (48, 256, 32) [K=2] or (48, 256, 48) [K=3]"
    )
  spec = field_spec_for_k(k_bits)
  _, slot_bytes, _ = slot_bytes_for_k(k_bits)

  # Build & strictly validate the per-layer packing plan against locked ABI byte sizes & shapes.
  field_bytes = {name: nbytes for (name, _, nbytes, _, _) in spec}
  field_shapes = {name: shape for (name, _, _, _, shape) in spec}
  plan: list[list[dict[str, _TensorLoc]]] = []
  shard_last_layer: dict[str, int] = {}

  for moe_idx, dec_layer in enumerate(moe_decoder_layers):
    layer_dict = by_layer_eid[dec_layer]
    if len(layer_dict) != experts_per_layer:
      raise ValueError(
          f"Decoder layer {dec_layer} has {len(layer_dict)} experts, expected {experts_per_layer}"
      )
    layer_plan: list[dict[str, _TensorLoc]] = []
    for eid in range(experts_per_layer):
      parts = layer_dict.get(eid)
      if parts is None:
        raise ValueError(f"Missing expert {eid} in decoder layer {dec_layer}")
      eid_plan: dict[str, _TensorLoc] = {}
      for part in REQUIRED_PARTS:
        if part not in parts:
          raise ValueError(f"Missing tensor {part} for decoder layer {dec_layer} expert {eid}")
        sname, tname = parts[part]
        data_base, hdr = shard_headers[sname]
        meta = hdr.get(tname)
        if meta is None:
          raise KeyError(f"Tensor {tname} listed in index but missing from shard {sname}")
        off0, off1 = meta["data_offsets"]
        nbytes = int(off1) - int(off0)
        exp_bytes = field_bytes[part]
        got_shape = tuple(int(d) for d in meta.get("shape", ()))
        exp_shape = field_shapes[part]
        if nbytes != exp_bytes or got_shape != exp_shape:
          raise ValueError(
              f"ABI mismatch for {tname} (K={k_bits}): got {nbytes} bytes "
              f"(dtype={meta.get('dtype')}, shape={got_shape}), expected {exp_bytes} bytes shape={exp_shape}"
          )
        eid_plan[part] = _TensorLoc(
            shard_name=sname,
            tensor_name=tname,
            file_offset=data_base + int(off0),
            nbytes=nbytes,
            dtype=str(meta.get("dtype", "")),
            shape=got_shape,
        )
        shard_last_layer[sname] = moe_idx
      layer_plan.append(eid_plan)
    plan.append(layer_plan)

  return _DiscoveredModel(
      model_dir=mdir,
      moe_decoder_layers=moe_decoder_layers,
      experts_per_layer=experts_per_layer,
      tensor_pattern=detected_pattern or "",
      k_bits=k_bits,
      slot_bytes=slot_bytes,
      plan=plan,
      shard_last_layer=shard_last_layer,
  )


class _BoundedShardMmapPool:
  """Keeps only active shards mmapped; evicts & releases page cache as soon as a shard is done."""

  def __init__(self, model_dir: Path, max_open: int = 2):
    self._dir = model_dir
    self._max_open = max(1, max_open)
    # shard_name -> (fd, mmap_obj, memoryview)
    self._open: dict[str, tuple[int, mmap.mmap, memoryview]] = {}
    self._lru: list[str] = []

  def get_mv(self, shard_name: str) -> memoryview:
    ent = self._open.get(shard_name)
    if ent is not None:
      if self._lru[-1] != shard_name:
        self._lru.remove(shard_name)
        self._lru.append(shard_name)
      return ent[2]

    while len(self._open) >= self._max_open:
      oldest = self._lru.pop(0)
      self._close_one(oldest)

    spath = self._dir / shard_name
    fd = os.open(spath, os.O_RDONLY)
    _fadvise_sequential(fd)
    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    mv = memoryview(mm)
    self._open[shard_name] = (fd, mm, mv)
    self._lru.append(shard_name)
    return mv

  def release(self, shard_name: str) -> None:
    if shard_name in self._open:
      if shard_name in self._lru:
        self._lru.remove(shard_name)
      self._close_one(shard_name)

  def _close_one(self, shard_name: str) -> None:
    fd, mm, mv = self._open.pop(shard_name)
    try:
      mv.release()
    finally:
      try:
        mm.close()
      finally:
        _fadvise_dontneed(fd, 0, 0)
        os.close(fd)

  def close_all(self) -> None:
    for sname in list(self._open.keys()):
      self._close_one(sname)
    self._lru.clear()

  def __enter__(self) -> _BoundedShardMmapPool:
    return self

  def __exit__(self, *_exc: Any) -> None:
    self.close_all()


def _abi_dict(k_bits: int = 3) -> dict[str, int]:
  if k_bits == 3:
    return {
        "page_size": PAGE_SIZE,
        "OFF_W1_TRELLIS": OFF_W1_TRELLIS,
        "W1_TRELLIS_BYTES": W1_TRELLIS_BYTES,
        "OFF_W2_TRELLIS": OFF_W2_TRELLIS,
        "W2_TRELLIS_BYTES": W2_TRELLIS_BYTES,
        "OFF_W1_SUH": OFF_W1_SUH,
        "W1_SUH_BYTES": W1_SUH_BYTES,
        "OFF_W1_SVH": OFF_W1_SVH,
        "W1_SVH_BYTES": W1_SVH_BYTES,
        "OFF_W2_SUH": OFF_W2_SUH,
        "W2_SUH_BYTES": W2_SUH_BYTES,
        "OFF_W2_SVH": OFF_W2_SVH,
        "W2_SVH_BYTES": W2_SVH_BYTES,
        "EXPERT_RAW_BYTES": EXPERT_RAW_BYTES,
        "EXPERT_SLOT_BYTES": EXPERT_SLOT_BYTES,
        "EXPERT_PAD_BYTES": EXPERT_PAD_BYTES,
    }
  if k_bits == 2:
    return {
        "page_size": PAGE_SIZE,
        "OFF_W1_TRELLIS": OFF_W1_TRELLIS_K2,
        "W1_TRELLIS_BYTES": W1_TRELLIS_BYTES_K2,
        "OFF_W2_TRELLIS": OFF_W2_TRELLIS_K2,
        "W2_TRELLIS_BYTES": W2_TRELLIS_BYTES_K2,
        "OFF_W1_SUH": OFF_W1_SUH_K2,
        "W1_SUH_BYTES": W1_SUH_BYTES,
        "OFF_W1_SVH": OFF_W1_SVH_K2,
        "W1_SVH_BYTES": W1_SVH_BYTES,
        "OFF_W2_SUH": OFF_W2_SUH_K2,
        "W2_SUH_BYTES": W2_SUH_BYTES,
        "OFF_W2_SVH": OFF_W2_SVH_K2,
        "W2_SVH_BYTES": W2_SVH_BYTES,
        "EXPERT_RAW_BYTES": EXPERT_RAW_BYTES_K2,
        "EXPERT_SLOT_BYTES": EXPERT_SLOT_BYTES_K2,
        "EXPERT_PAD_BYTES": EXPERT_PAD_BYTES_K2,
    }
  raise ValueError(f"Unsupported EXL3 k_bits={k_bits!r}; expected 2 or 3")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
  tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
  with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, sort_keys=False)
    f.write("\n")
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp, path)


def _compute_combined_sha256(layer_entries: dict[str, dict[str, Any]], num_moe_layers: int) -> str:
  h = hashlib.sha256()
  for ml in range(num_moe_layers):
    ent = layer_entries[str(ml)]
    h.update(f"{ml}:{ent['decoder_layer']}:{ent['sha256']}\n".encode("ascii"))
  return h.hexdigest()


def _pwrite_all(fd: int, buf: memoryview | bytes | bytearray, offset: int) -> None:
  mv = memoryview(buf)
  total = len(mv)
  written = 0
  while written < total:
    n = os.pwrite(fd, mv[written:], offset + written)
    if n <= 0:
      raise OSError(f"pwrite returned {n} at offset {offset + written}")
    written += n


def _pread_all(fd: int, size: int, offset: int) -> bytes:
  chunks = []
  rem = size
  off = offset
  while rem > 0:
    b = os.pread(fd, rem, off)
    if not b:
      raise EOFError(f"Unexpected EOF at offset {off} (wanted {rem} more bytes)")
    chunks.append(b)
    rem -= len(b)
    off += len(b)
  return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def verify_packed_experts(
    bin_path: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str] | None = None,
    *,
    quiet: bool = False,
) -> dict[str, Any]:
  """Stream-verify `experts.bin` against `experts_manifest.json` (size, 4K padding, per-layer SHA-256)."""
  bpath = Path(bin_path).resolve()
  mpath = Path(manifest_path).resolve() if manifest_path is not None else bpath.parent / "experts_manifest.json"
  if not bpath.exists():
    raise FileNotFoundError(f"Packed experts binary not found: {bpath}")
  if not mpath.exists():
    raise FileNotFoundError(f"Experts manifest not found: {mpath}")

  with open(mpath, "r", encoding="utf-8") as f:
    manifest = json.load(f)

  if not manifest.get("complete", False):
    raise ValueError(f"Manifest {mpath} is marked incomplete")

  slot_bytes = int(manifest.get("slot_bytes", manifest["abi"]["EXPERT_SLOT_BYTES"]))
  if slot_bytes != int(manifest["abi"]["EXPERT_SLOT_BYTES"]):
    raise ValueError(
        f"Manifest slot_bytes ({slot_bytes}) != abi.EXPERT_SLOT_BYTES ({manifest['abi']['EXPERT_SLOT_BYTES']})"
    )
  raw_bytes = int(manifest["abi"]["EXPERT_RAW_BYTES"])
  pad_bytes = slot_bytes - raw_bytes
  num_moe_layers = int(manifest["num_moe_layers"])
  experts_per_layer = int(manifest["experts_per_layer"])
  expected_size = num_moe_layers * experts_per_layer * slot_bytes

  actual_size = bpath.stat().st_size
  if actual_size != expected_size:
    raise ValueError(f"Size mismatch for {bpath}: actual={actual_size}, expected={expected_size}")
  if actual_size % PAGE_SIZE != 0:
    raise ValueError(f"{bpath} is not 4K-aligned: {actual_size}")

  zero_pad = b"\x00" * pad_bytes
  layer_bytes = experts_per_layer * slot_bytes
  fd = os.open(bpath, os.O_RDONLY)
  _fadvise_sequential(fd)
  try:
    for ml in range(num_moe_layers):
      ent = manifest["layers"][str(ml)]
      exp_sha = ent["sha256"]
      h = hashlib.sha256()
      base_off = ml * layer_bytes
      for eid in range(experts_per_layer):
        slot_data = _pread_all(fd, slot_bytes, base_off + eid * slot_bytes)
        if pad_bytes > 0 and slot_data[raw_bytes:] != zero_pad:
          raise ValueError(f"Non-zero 4K alignment padding in moe_layer={ml}, eid={eid}")
        h.update(slot_data)
      _fadvise_dontneed(fd, base_off, layer_bytes)
      got_sha = h.hexdigest()
      if got_sha != exp_sha:
        raise ValueError(
            f"SHA-256 mismatch at moe_layer={ml} (decoder_layer={ent['decoder_layer']}): "
            f"got {got_sha}, expected {exp_sha}"
        )
      if not quiet:
        print(f"  [verify] moe_layer {ml + 1:2d}/{num_moe_layers} (dec={ent['decoder_layer']:2d}) OK sha256={got_sha[:16]}...", flush=True)
  finally:
    _fadvise_dontneed(fd, 0, 0)
    os.close(fd)

  exp_combined = _compute_combined_sha256(manifest["layers"], num_moe_layers)
  if manifest.get("combined_sha256") != exp_combined:
    raise ValueError(
        f"Combined SHA-256 mismatch: manifest={manifest.get('combined_sha256')}, computed={exp_combined}"
    )
  return manifest


def _manifest_compatible(manifest: dict[str, Any], disc: _DiscoveredModel, expected_size: int) -> bool:
  try:
    m_k_bits = int(manifest.get("k_bits", 3))
    m_slot_bytes = int(manifest.get("slot_bytes", manifest.get("abi", {}).get("EXPERT_SLOT_BYTES", 0)))
    return (
        manifest.get("manifest_version") == MANIFEST_VERSION
        and m_k_bits == disc.k_bits
        and m_slot_bytes == disc.slot_bytes
        and manifest.get("num_moe_layers") == len(disc.moe_decoder_layers)
        and manifest.get("experts_per_layer") == disc.experts_per_layer
        and manifest.get("moe_decoder_layers") == disc.moe_decoder_layers
        and manifest.get("file_size") == expected_size
        and manifest.get("abi") == _abi_dict(disc.k_bits)
    )
  except Exception:
    return False


def pack_experts(
    model_dir: str | os.PathLike[str],
    out_bin: str | os.PathLike[str] | None = None,
    out_manifest: str | os.PathLike[str] | None = None,
    *,
    force: bool = False,
    verify: bool = False,
    nocow: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
  """Stream-pack all MoE experts into 4K-aligned `experts.bin` + `experts_manifest.json`.

  Auto-detects K=2 (`1,593,344` B/slot) vs K=3 (`2,379,776` B/slot) from safetensors trellis shapes.
  Supports automatic skip-if-valid (when complete & matching), per-layer resume if a previous
  packing run was interrupted, and `--nocow` (`FS_NOCOW_FL` / `chattr +C` on Linux btrfs).
  """
  t0 = time.perf_counter()
  disc = discover_expert_tensors(model_dir)
  k_bits = disc.k_bits
  slot_bytes = disc.slot_bytes
  spec = field_spec_for_k(k_bits)
  num_moe_layers = len(disc.moe_decoder_layers)
  experts_per_layer = disc.experts_per_layer
  total_experts = num_moe_layers * experts_per_layer
  layer_bytes = experts_per_layer * slot_bytes
  expected_size = total_experts * slot_bytes

  bpath = Path(out_bin).resolve() if out_bin is not None else disc.model_dir / "experts.bin"
  mpath = Path(out_manifest).resolve() if out_manifest is not None else bpath.parent / "experts_manifest.json"
  bpath.parent.mkdir(parents=True, exist_ok=True)
  mpath.parent.mkdir(parents=True, exist_ok=True)

  # Check existing manifest for skip-if-valid or resume.
  completed_layers: dict[str, dict[str, Any]] = {}
  resuming = False
  if not force and bpath.exists() and mpath.exists():
    try:
      with open(mpath, "r", encoding="utf-8") as f:
        existing = json.load(f)
    except Exception:
      existing = None

    if existing and _manifest_compatible(existing, disc, expected_size) and bpath.stat().st_size == expected_size:
      if existing.get("complete", False):
        if verify:
          if not quiet:
            print(f"[pack_experts] Existing {bpath.name} is complete; running SHA-256 verification...", flush=True)
          verify_packed_experts(bpath, mpath, quiet=quiet)
        if not quiet:
          print(
              f"[pack_experts] Skip-if-valid: {bpath} already valid "
              f"(K={k_bits}, {total_experts:,} experts, {expected_size / (1024**3):.2f} GiB).",
              flush=True,
          )
        return existing
      # Partial interrupted run: resume from completed layers!
      completed_layers = dict(existing.get("layers", {}))
      resuming = True
      if not quiet:
        print(
            f"[pack_experts] Resuming {bpath}: {len(completed_layers)}/{num_moe_layers} layers already packed.",
            flush=True,
        )

  manifest: dict[str, Any] = {
      "manifest_version": MANIFEST_VERSION,
      "complete": False,
      "k_bits": k_bits,
      "slot_bytes": slot_bytes,
      "source_model_dir": str(disc.model_dir),
      "experts_bin": bpath.name,
      "tensor_pattern": disc.tensor_pattern,
      "num_moe_layers": num_moe_layers,
      "experts_per_layer": experts_per_layer,
      "total_experts": total_experts,
      "file_size": expected_size,
      "moe_decoder_layers": disc.moe_decoder_layers,
      "abi": _abi_dict(k_bits),
      "layers": completed_layers,
      "combined_sha256": None,
  }

  # On btrfs, FS_NOCOW_FL (chattr +C) must be set on a freshly created 0-byte file before any extents exist.
  if nocow and not resuming and bpath.exists():
    bpath.unlink()

  # Open output file (pre-sized via ftruncate; never truncate existing bytes when resuming).
  flags = os.O_RDWR | os.O_CREAT
  out_fd = os.open(bpath, flags, 0o644)
  try:
    cur_size = os.fstat(out_fd).st_size
    if nocow and not resuming and cur_size == 0:
      if _try_set_nocow(out_fd, bpath, quiet=quiet) and not quiet:
        print(f"[pack_experts] Applied FS_NOCOW_FL (+C) on {bpath}", flush=True)
    if not resuming or cur_size != expected_size:
      os.ftruncate(out_fd, expected_size)

    # Single reusable slot buffer (trailing 1,024 bytes permanently zeroed).
    slot_buf = bytearray(slot_bytes)
    slot_mv = memoryview(slot_buf)

    # Map last-used moe_layer_idx -> list of shard names to evict right after that layer.
    evict_after: dict[int, list[str]] = {}
    for sname, last_ml in disc.shard_last_layer.items():
      evict_after.setdefault(last_ml, []).append(sname)

    field_offsets = [(name, off, nbytes) for (name, off, nbytes, _, _) in spec]

    if not quiet:
      print(
          f"[pack_experts] Packing K={k_bits} ({slot_bytes:,} B/slot): {num_moe_layers} MoE layers x "
          f"{experts_per_layer} experts ({total_experts:,} slots, {expected_size / (1024**3):.2f} GiB) -> {bpath}",
          flush=True,
      )

    with _BoundedShardMmapPool(disc.model_dir, max_open=2) as shard_pool:
      for ml in range(num_moe_layers):
        dec_layer = disc.moe_decoder_layers[ml]
        if str(ml) in completed_layers:
          # Already packed on a prior run; release any shards whose last use was here.
          for sname in evict_after.get(ml, ()):
            shard_pool.release(sname)
          continue

        lt0 = time.perf_counter()
        layer_hasher = hashlib.sha256()
        layer_base_off = ml * layer_bytes
        layer_plan = disc.plan[ml]

        for eid in range(experts_per_layer):
          eid_locs = layer_plan[eid]
          for part, dst_off, nbytes in field_offsets:
            loc = eid_locs[part]
            shard_mv = shard_pool.get_mv(loc.shard_name)
            slot_mv[dst_off : dst_off + nbytes] = shard_mv[loc.file_offset : loc.file_offset + nbytes]

          layer_hasher.update(slot_mv)
          _pwrite_all(out_fd, slot_mv, layer_base_off + eid * slot_bytes)

        # Drop written layer from kernel page cache to keep memory flat.
        os.fdatasync(out_fd)
        _fadvise_dontneed(out_fd, layer_base_off, layer_bytes)

        # Close and evict any input shards no longer needed by later layers.
        for sname in evict_after.get(ml, ()):
          shard_pool.release(sname)

        layer_sha = layer_hasher.hexdigest()
        manifest["layers"][str(ml)] = {
            "moe_layer_idx": ml,
            "decoder_layer": dec_layer,
            "byte_offset": layer_base_off,
            "byte_length": layer_bytes,
            "sha256": layer_sha,
        }
        _atomic_write_json(mpath, manifest)

        if not quiet:
          dt = time.perf_counter() - lt0
          bw = (layer_bytes / (1024**2)) / max(dt, 1e-6)
          print(
              f"  [pack] moe_layer {ml + 1:2d}/{num_moe_layers} (dec={dec_layer:2d}) "
              f"{layer_bytes / (1024**2):.1f} MiB in {dt:.2f}s ({bw:.0f} MiB/s) sha256={layer_sha[:16]}...",
              flush=True,
          )

    os.fsync(out_fd)
  finally:
    _fadvise_dontneed(out_fd, 0, 0)
    os.close(out_fd)

  manifest["combined_sha256"] = _compute_combined_sha256(manifest["layers"], num_moe_layers)
  manifest["complete"] = True
  _atomic_write_json(mpath, manifest)

  if verify:
    if not quiet:
      print("[pack_experts] Running full post-pack SHA-256 verification...", flush=True)
    verify_packed_experts(bpath, mpath, quiet=quiet)

  if not quiet:
    total_dt = time.perf_counter() - t0
    print(
        f"[pack_experts] Done in {total_dt:.2f}s: {bpath} "
        f"(combined_sha256={manifest['combined_sha256'][:16]}...)",
        flush=True,
    )
  return manifest


# ---------------------------------------------------------------------------
# Synthetic Mini-Safetensors Round-Trip Self-Test (`python3 pack_experts.py --test`)
# ---------------------------------------------------------------------------
def _write_synthetic_shard(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
  header: dict[str, Any] = {"__metadata__": {"format": "pt", "synthetic_test": "true"}}
  off = 0
  payloads: list[bytes] = []
  for name, (dtype, shape, data) in tensors.items():
    header[name] = {
        "dtype": dtype,
        "shape": list(shape),
        "data_offsets": [off, off + len(data)],
    }
    payloads.append(data)
    off += len(data)
  hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(hdr_bytes)))
    f.write(hdr_bytes)
    for p in payloads:
      f.write(p)


def _synthetic_tensor_bytes(dec_layer: int, eid: int, part_idx: int, nbytes: int) -> bytes:
  tag = struct.pack("<QQQ", dec_layer, eid, part_idx)
  fill = ((dec_layer * 31 + eid * 17 + part_idx * 7 + 3) & 0xFF)
  return tag + bytes([fill]) * (nbytes - len(tag) - 8) + struct.pack("<Q", nbytes ^ (eid << 8) ^ part_idx)


def _run_self_test_for_k(k_bits: int) -> None:
  from nvme_streamer import AlignedBuffer, NvmeExpertStreamer, expert_slot_index

  spec = field_spec_for_k(k_bits)
  raw_bytes, slot_bytes, pad_bytes = slot_bytes_for_k(k_bits)
  print(f"[pack_experts --test] Testing K={k_bits} synthetic 2-shard EXL3 safetensors ({slot_bytes:,} B ABI)...")
  base_tmp = Path(__file__).resolve().parent
  base_tmp = base_tmp if os.access(base_tmp, os.W_OK) else Path(tempfile.gettempdir())

  with tempfile.TemporaryDirectory(prefix=f".pack_test_k{k_bits}_", dir=str(base_tmp)) as td:
    model_dir = Path(td) / "model"
    model_dir.mkdir()

    # Non-contiguous decoder layer indices (mimicking hybrid pattern where only some layers are MoE!)
    moe_dec_layers = [2, 5]
    experts_per_layer = 3

    shard1_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    shard2_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    weight_map: dict[str, str] = {}
    expected_slots: dict[tuple[int, int], bytes] = {}

    # Also add non-MoE tensors to verify dynamic filtering ignores them cleanly.
    shard1_tensors["model.language_model.layers.0.mixer.q_proj.trellis"] = ("I16", (4,), b"\x11" * 8)
    weight_map["model.language_model.layers.0.mixer.q_proj.trellis"] = "model-00001-of-00002.safetensors"

    for ml, dec_l in enumerate(moe_dec_layers):
      for eid in range(experts_per_layer):
        slot_expected = bytearray(slot_bytes)
        for p_idx, (part, dst_off, nbytes, dtype, shape) in enumerate(spec):
          tname = f"model.language_model.layers.{dec_l}.ffn.experts.{eid}.{part}"
          raw = _synthetic_tensor_bytes(dec_l, eid, p_idx, nbytes)
          slot_expected[dst_off : dst_off + nbytes] = raw
          # Deliberately split decoder layer 2 across shard1 and shard2 to test cross-shard gathering!
          if dec_l == 2 and (eid < 2 or p_idx < 3):
            sname = "model-00001-of-00002.safetensors"
            shard1_tensors[tname] = (dtype, shape, raw)
          else:
            sname = "model-00002-of-00002.safetensors"
            shard2_tensors[tname] = (dtype, shape, raw)
          weight_map[tname] = sname
        expected_slots[(ml, eid)] = bytes(slot_expected)

    _write_synthetic_shard(model_dir / "model-00001-of-00002.safetensors", shard1_tensors)
    _write_synthetic_shard(model_dir / "model-00002-of-00002.safetensors", shard2_tensors)
    with open(model_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
      json.dump({"metadata": {}, "weight_map": weight_map}, f)

    out_bin = Path(td) / "experts.bin"
    out_manifest = Path(td) / "experts_manifest.json"

    # 1. Full pack + SHA-256 verification (with nocow=True to exercise NOCOW path safely)
    m1 = pack_experts(model_dir, out_bin, out_manifest, verify=True, nocow=True, quiet=True)
    assert m1["complete"] is True
    assert m1["k_bits"] == k_bits
    assert m1["slot_bytes"] == slot_bytes
    assert m1["abi"]["EXPERT_SLOT_BYTES"] == slot_bytes
    assert m1["abi"]["EXPERT_RAW_BYTES"] == raw_bytes
    assert m1["moe_decoder_layers"] == [2, 5]
    assert m1["experts_per_layer"] == 3
    assert m1["total_experts"] == 6
    assert out_bin.stat().st_size == 6 * slot_bytes

    # 2. Skip-if-valid check (should skip without modifying file mtime)
    mtime_before = out_bin.stat().st_mtime_ns
    m2 = pack_experts(model_dir, out_bin, out_manifest, verify=True, quiet=True)
    assert out_bin.stat().st_mtime_ns == mtime_before
    assert m2["combined_sha256"] == m1["combined_sha256"]

    # 3. Simulated mid-pack interruption & resume test (drop layer 1 from manifest, mark incomplete)
    partial = dict(m1)
    partial["complete"] = False
    partial["layers"] = {"0": m1["layers"]["0"]}
    _atomic_write_json(out_manifest, partial)
    m3 = pack_experts(model_dir, out_bin, out_manifest, verify=True, quiet=True)
    assert m3["complete"] is True
    assert m3["combined_sha256"] == m1["combined_sha256"]

    # 4. End-to-end readback via NvmeExpertStreamer (both io_uring and pread_pool!)
    for prefer_uring in (True, False):
      with NvmeExpertStreamer(out_bin, slot_bytes=slot_bytes, n_threads=4, prefer_uring=prefer_uring) as st:
        all_slots = [expert_slot_index(ml, eid, experts_per_layer)
                     for ml in range(len(moe_dec_layers))
                     for eid in range(experts_per_layer)]
        with AlignedBuffer(len(all_slots) * slot_bytes) as buf:
          dsts = [buf.slot_addr(i, slot_bytes) for i in range(len(all_slots))]
          bid = st.submit_batch(all_slots, dsts)
          st.wait_batch(bid)
          idx = 0
          for ml in range(len(moe_dec_layers)):
            for eid in range(experts_per_layer):
              got = buf.as_bytes(idx * slot_bytes, slot_bytes)
              exp = expected_slots[(ml, eid)]
              assert got == exp, f"Round-trip mismatch (K={k_bits}, {st.backend}) at moe_layer={ml}, eid={eid}"
              assert got[raw_bytes:] == b"\x00" * pad_bytes
              idx += 1

  print(f"[pack_experts --test] K={k_bits} ({slot_bytes:,} B) round-trip + verify + skip + resume + NvmeExpertStreamer PASSED!")


def _run_self_test() -> None:
  _run_self_test_for_k(3)
  _run_self_test_for_k(2)


def main() -> None:
  ap = argparse.ArgumentParser(description="Pack NemoChonk EXL3 MoE experts into 4K-aligned experts.bin")
  ap.add_argument("--model-dir", type=Path, help="Directory containing model.safetensors.index.json and shards")
  ap.add_argument("--out", type=Path, default=None, help="Output experts.bin path (default: <model-dir>/experts.bin)")
  ap.add_argument("--manifest", type=Path, default=None, help="Output experts_manifest.json path")
  ap.add_argument("--force", action="store_true", help="Overwrite existing experts.bin instead of skipping/resuming")
  ap.add_argument("--verify", action="store_true", help="Run full SHA-256 verification")
  ap.add_argument("--verify-only", action="store_true", help="Only verify an existing experts.bin + manifest")
  ap.add_argument("--nocow", action="store_true", help="Set Linux FS_NOCOW_FL (chattr +C) on new experts.bin (btrfs)")
  ap.add_argument("--quiet", action="store_true", help="Suppress progress logs")
  ap.add_argument("--test", action="store_true", help="Run synthetic multi-shard round-trip self-test (K=3 & K=2)")
  args = ap.parse_args()

  if args.test:
    _run_self_test()
    return

  if args.verify_only:
    if args.out is None and args.model_dir is None:
      ap.error("--verify-only requires --out or --model-dir")
    bpath = args.out if args.out is not None else args.model_dir / "experts.bin"
    verify_packed_experts(bpath, args.manifest, quiet=args.quiet)
    if not args.quiet:
      print(f"[pack_experts] Verification PASSED: {bpath}")
    return

  if args.model_dir is None:
    ap.error("--model-dir is required (or pass --test)")

  pack_experts(
      args.model_dir,
      out_bin=args.out,
      out_manifest=args.manifest,
      force=args.force,
      verify=args.verify,
      nocow=args.nocow,
      quiet=args.quiet,
  )


if __name__ == "__main__":
  main()
