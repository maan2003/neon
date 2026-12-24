#!/usr/bin/env python3
"""Streaming 4096B-aligned O_DIRECT EXL3 variable-K expert packer for DeepSeek-V4.1-Flash-1214.

Packs `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` per-layer EXL3 `mul1`
expert shards into a single 4096B-aligned `experts.bin` + compact binary `experts.idx`
(+ companion `experts_manifest.json`) so both Python and Rust can fetch any expert
`(layer_idx, exp_id)` in ONE single 4096B-aligned O_DIRECT `pread`/`io_uring` read!

Supports both:
  - Main routed experts (`--mode routed`): `routed-00..39.safetensors`
    (40 layers x 384 experts = 15,360 experts) -> `experts.bin` + `experts.idx`
  - MTP / DSpark experts (`--mode mtp`): `mtp-adaptive{0,1,2}.safetensors`
    (3 layers x 128 experts = 384 experts) -> `mtp_experts.bin` + `mtp_experts.idx`

Per-expert blob layout (4096B-aligned start & size; every sub-tensor 64B-aligned):
  Each expert has 3 EXL3 `mul1` matrices (`w1`, `w3`, `w2`) whose bitwidths
  `K in {1.0, 1.5, 2.0, 2.5}` (`k2 = int(round(K*2)) in {2, 3, 4, 5}`, trellis last dim = `k2 * 8`)
  can vary INDEPENDENTLY per matrix!
    0: w1.trellis  I16 [hidden/16, inter/16, k2_w1*8]   (64B-aligned; 4096B-aligned for 5120x2304)
    1: w3.trellis  I16 [hidden/16, inter/16, k2_w3*8]   (64B-aligned)
    2: w2.trellis  I16 [inter/16, hidden/16, k2_w2*8]   (64B-aligned)
    3: w1.suh      F16 [hidden]                         (64B-aligned, 10,240 B)
    4: w1.svh      F16 [inter]                          (64B-aligned,  4,608 B)
    5: w3.suh      F16 [hidden]                         (64B-aligned, 10,240 B)
    6: w3.svh      F16 [inter]                          (64B-aligned,  4,608 B)
    7: w2.suh      F16 [inter]                          (64B-aligned,  4,608 B)
    8: w2.svh      F16 [hidden]                         (64B-aligned, 10,240 B)
    trailing zero padding up to next 4096B boundary.

Compact binary `experts.idx` layout (little-endian, zero C/Rust `#[repr(C)]` padding):
  Header (64 bytes, `<8s12IQ`):
    offset  0: magic[8]          = b"DSV41EXP"
    offset  8: version           = u32 (1)
    offset 12: flags             = u32 (0 = routed, 1 = mtp)
    offset 16: num_layers        = u32 (40 or 3)
    offset 20: experts_per_layer = u32 (384 or 128)
    offset 24: hidden_size       = u32 (5120)
    offset 28: inter_size        = u32 (2304)
    offset 32: page_size         = u32 (4096)
    offset 36: sub_align         = u32 (64)
    offset 40: entry_bytes       = u32 (64)
    offset 44: mul1              = u32 (0x83DCD12D)
    offset 48: max_blob_bytes    = u32 (max 4096B-padded blob size across all experts)
    offset 52: reserved          = u32 (0)
    offset 56: total_bin_bytes   = u64 (exact byte size of experts.bin)

  Entries (`num_layers * experts_per_layer` entries, 64 bytes each, `<Q11I4B2I`),
  indexed by `layer_idx * experts_per_layer + exp_id`:
    offset  0: file_offset       = u64 (4096B-aligned byte offset in experts.bin)
    offset  8: blob_bytes        = u32 (4096B-aligned O_DIRECT read length)
    offset 12: raw_bytes         = u32 (unpadded byte length <= blob_bytes)
    offset 16: off_w1_trellis    = u32 (64B-aligned relative offset in blob)
    offset 20: off_w3_trellis    = u32
    offset 24: off_w2_trellis    = u32
    offset 28: off_w1_suh        = u32
    offset 32: off_w1_svh        = u32
    offset 36: off_w3_suh        = u32
    offset 40: off_w3_svh        = u32
    offset 44: off_w2_suh        = u32
    offset 48: off_w2_svh        = u32
    offset 52: k2_w1             = u8  (int(round(K_w1 * 2)), e.g. 2,3,4,5)
    offset 53: k2_w3             = u8  (int(round(K_w3 * 2)))
    offset 54: k2_w2             = u8  (int(round(K_w2 * 2)))
    offset 55: reserved_u8       = u8  (0)
    offset 56: layer_id          = u32 (actual decoder/mtp layer id)
    offset 60: exp_id            = u32 (expert id)
"""

from __future__ import annotations

import argparse
from collections import Counter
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

import numpy as np

# ---------------------------------------------------------------------------
# Locked Binary Index & Blob Alignment Constants
# ---------------------------------------------------------------------------
IDX_MAGIC = b"DSV41EXP"
IDX_VERSION = 1
FLAG_ROUTED = 0
FLAG_MTP = 1

PAGE_SIZE = 4096
SUB_ALIGN = 64

IDX_HEADER_FMT = "<8s12IQ"
IDX_HEADER_BYTES = struct.calcsize(IDX_HEADER_FMT)  # 64 bytes
IDX_ENTRY_FMT = "<Q11I4B2I"
IDX_ENTRY_BYTES = struct.calcsize(IDX_ENTRY_FMT)    # 64 bytes

assert IDX_HEADER_BYTES == 64
assert IDX_ENTRY_BYTES == 64

DEFAULT_MUL1 = 0x83DCD12D
DEFAULT_HIDDEN_SIZE = 5120
DEFAULT_INTER_SIZE = 2304

REQUIRED_PARTS: tuple[str, ...] = (
    "w1.trellis",
    "w3.trellis",
    "w2.trellis",
    "w1.suh",
    "w1.svh",
    "w3.suh",
    "w3.svh",
    "w2.suh",
    "w2.svh",
)
OPTIONAL_MUL1_PARTS: tuple[str, ...] = ("w1.mul1", "w3.mul1", "w2.mul1")

# Regexes for routed vs MTP expert tensors in One-DGX-Spark safetensors
_ROUTED_TENSOR_RE = re.compile(
    r"^(?P<prefix>(?:(?!mtp\.).)*?layers\.)(?P<layer>\d+)\.(?P<mid>(?:[^.]+\.)*)experts\.(?P<eid>\d+)\.(?P<part>w[123]\.(?:trellis|suh|svh|mul1))$"
)
_MTP_TENSOR_RE = re.compile(
    r"^(?P<prefix>.*?mtp\.)(?P<layer>\d+)\.(?P<mid>(?:[^.]+\.)*)experts\.(?P<eid>\d+)\.(?P<part>w[123]\.(?:trellis|suh|svh|mul1))$"
)
_MTP_LAYERS_TENSOR_RE = re.compile(
    r"^(?P<prefix>.*?layers\.)(?P<layer>\d+)\.(?P<mid>(?:[^.]+\.)*)experts\.(?P<eid>\d+)\.(?P<part>w[123]\.(?:trellis|suh|svh|mul1))$"
)


def _align_up(val: int, align: int) -> int:
  rem = val % align
  return val if rem == 0 else val + (align - rem)


# ---------------------------------------------------------------------------
# Data Structures for Binary Index Header & Entries
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExpertBlobLayout:
  k2_w1: int
  k2_w3: int
  k2_w2: int
  off_w1_trellis: int
  off_w3_trellis: int
  off_w2_trellis: int
  off_w1_suh: int
  off_w1_svh: int
  off_w3_suh: int
  off_w3_svh: int
  off_w2_suh: int
  off_w2_svh: int
  raw_bytes: int
  blob_bytes: int

  def part_offsets(self) -> dict[str, int]:
    return {
        "w1.trellis": self.off_w1_trellis,
        "w3.trellis": self.off_w3_trellis,
        "w2.trellis": self.off_w2_trellis,
        "w1.suh": self.off_w1_suh,
        "w1.svh": self.off_w1_svh,
        "w3.suh": self.off_w3_suh,
        "w3.svh": self.off_w3_svh,
        "w2.suh": self.off_w2_suh,
        "w2.svh": self.off_w2_svh,
    }


def trellis_bytes_for_k2(k2: int, hidden_size: int = DEFAULT_HIDDEN_SIZE, inter_size: int = DEFAULT_INTER_SIZE) -> int:
  """Exact byte length of an EXL3 trellis tensor for `k2 = int(round(K*2))` (last dim = `k2 * 8`)."""
  return (hidden_size // 16) * (inter_size // 16) * (k2 * 8) * 2


def compute_expert_blob_layout(
    k2_w1: int,
    k2_w3: int,
    k2_w2: int,
    *,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    inter_size: int = DEFAULT_INTER_SIZE,
) -> ExpertBlobLayout:
  """Compute 64B-aligned sub-tensor offsets and 4096B-aligned padded blob size."""
  w1_tb = trellis_bytes_for_k2(k2_w1, hidden_size, inter_size)
  w3_tb = trellis_bytes_for_k2(k2_w3, hidden_size, inter_size)
  w2_tb = trellis_bytes_for_k2(k2_w2, hidden_size, inter_size)
  h_bytes = hidden_size * 2
  i_bytes = inter_size * 2

  cur = 0
  off_w1_trellis = cur
  cur = _align_up(cur + w1_tb, SUB_ALIGN)
  off_w3_trellis = cur
  cur = _align_up(cur + w3_tb, SUB_ALIGN)
  off_w2_trellis = cur
  cur = _align_up(cur + w2_tb, SUB_ALIGN)

  off_w1_suh = cur
  cur = _align_up(cur + h_bytes, SUB_ALIGN)
  off_w1_svh = cur
  cur = _align_up(cur + i_bytes, SUB_ALIGN)

  off_w3_suh = cur
  cur = _align_up(cur + h_bytes, SUB_ALIGN)
  off_w3_svh = cur
  cur = _align_up(cur + i_bytes, SUB_ALIGN)

  off_w2_suh = cur
  cur = _align_up(cur + i_bytes, SUB_ALIGN)
  off_w2_svh = cur
  raw_bytes = cur + h_bytes
  blob_bytes = _align_up(raw_bytes, PAGE_SIZE)

  return ExpertBlobLayout(
      k2_w1=k2_w1,
      k2_w3=k2_w3,
      k2_w2=k2_w2,
      off_w1_trellis=off_w1_trellis,
      off_w3_trellis=off_w3_trellis,
      off_w2_trellis=off_w2_trellis,
      off_w1_suh=off_w1_suh,
      off_w1_svh=off_w1_svh,
      off_w3_suh=off_w3_suh,
      off_w3_svh=off_w3_svh,
      off_w2_suh=off_w2_suh,
      off_w2_svh=off_w2_svh,
      raw_bytes=raw_bytes,
      blob_bytes=blob_bytes,
  )


@dataclass(frozen=True)
class ExpertIndexHeader:
  flags: int
  num_layers: int
  experts_per_layer: int
  hidden_size: int
  inter_size: int
  mul1: int
  max_blob_bytes: int
  total_bin_bytes: int
  version: int = IDX_VERSION
  page_size: int = PAGE_SIZE
  sub_align: int = SUB_ALIGN
  entry_bytes: int = IDX_ENTRY_BYTES

  def pack(self) -> bytes:
    return struct.pack(
        IDX_HEADER_FMT,
        IDX_MAGIC,
        self.version,
        self.flags,
        self.num_layers,
        self.experts_per_layer,
        self.hidden_size,
        self.inter_size,
        self.page_size,
        self.sub_align,
        self.entry_bytes,
        self.mul1 & 0xFFFFFFFF,
        self.max_blob_bytes,
        0,
        self.total_bin_bytes,
    )

  @classmethod
  def unpack(cls, buf: bytes | memoryview) -> ExpertIndexHeader:
    if len(buf) < IDX_HEADER_BYTES:
      raise ValueError(f"Truncated experts.idx header: {len(buf)} < {IDX_HEADER_BYTES}")
    (
        magic,
        version,
        flags,
        num_layers,
        experts_per_layer,
        hidden_size,
        inter_size,
        page_size,
        sub_align,
        entry_bytes,
        mul1,
        max_blob_bytes,
        _reserved,
        total_bin_bytes,
    ) = struct.unpack_from(IDX_HEADER_FMT, buf, 0)
    if magic != IDX_MAGIC:
      raise ValueError(f"Bad experts.idx magic: {magic!r}")
    if version != IDX_VERSION:
      raise ValueError(f"Unsupported experts.idx version: {version}")
    if entry_bytes != IDX_ENTRY_BYTES:
      raise ValueError(f"Unexpected entry_bytes: {entry_bytes} != {IDX_ENTRY_BYTES}")
    return cls(
        flags=flags,
        num_layers=num_layers,
        experts_per_layer=experts_per_layer,
        hidden_size=hidden_size,
        inter_size=inter_size,
        mul1=mul1,
        max_blob_bytes=max_blob_bytes,
        total_bin_bytes=total_bin_bytes,
        version=version,
        page_size=page_size,
        sub_align=sub_align,
        entry_bytes=entry_bytes,
    )


@dataclass(frozen=True)
class ExpertIndexEntry:
  file_offset: int
  blob_bytes: int
  raw_bytes: int
  off_w1_trellis: int
  off_w3_trellis: int
  off_w2_trellis: int
  off_w1_suh: int
  off_w1_svh: int
  off_w3_suh: int
  off_w3_svh: int
  off_w2_suh: int
  off_w2_svh: int
  k2_w1: int
  k2_w3: int
  k2_w2: int
  layer_id: int
  exp_id: int

  def pack(self) -> bytes:
    return struct.pack(
        IDX_ENTRY_FMT,
        self.file_offset,
        self.blob_bytes,
        self.raw_bytes,
        self.off_w1_trellis,
        self.off_w3_trellis,
        self.off_w2_trellis,
        self.off_w1_suh,
        self.off_w1_svh,
        self.off_w3_suh,
        self.off_w3_svh,
        self.off_w2_suh,
        self.off_w2_svh,
        self.k2_w1,
        self.k2_w3,
        self.k2_w2,
        0,
        self.layer_id,
        self.exp_id,
    )

  @classmethod
  def unpack_from(cls, buf: bytes | memoryview, offset: int = 0) -> ExpertIndexEntry:
    (
        file_offset,
        blob_bytes,
        raw_bytes,
        off_w1_trellis,
        off_w3_trellis,
        off_w2_trellis,
        off_w1_suh,
        off_w1_svh,
        off_w3_suh,
        off_w3_svh,
        off_w2_suh,
        off_w2_svh,
        k2_w1,
        k2_w3,
        k2_w2,
        _res,
        layer_id,
        exp_id,
    ) = struct.unpack_from(IDX_ENTRY_FMT, buf, offset)
    return cls(
        file_offset=file_offset,
        blob_bytes=blob_bytes,
        raw_bytes=raw_bytes,
        off_w1_trellis=off_w1_trellis,
        off_w3_trellis=off_w3_trellis,
        off_w2_trellis=off_w2_trellis,
        off_w1_suh=off_w1_suh,
        off_w1_svh=off_w1_svh,
        off_w3_suh=off_w3_suh,
        off_w3_svh=off_w3_svh,
        off_w2_suh=off_w2_suh,
        off_w2_svh=off_w2_svh,
        k2_w1=k2_w1,
        k2_w3=k2_w3,
        k2_w2=k2_w2,
        layer_id=layer_id,
        exp_id=exp_id,
    )


# ---------------------------------------------------------------------------
# OS / IO / Safetensors Helpers
# ---------------------------------------------------------------------------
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
          print(f"[pack_dsv41] --nocow ignored (filesystem does not support FS_NOCOW_FL: {exc})", flush=True)
        return False
  chattr_bin = shutil.which("chattr")
  if chattr_bin:
    proc = subprocess.run([chattr_bin, "+C", str(path)], capture_output=True, text=True)
    return proc.returncode == 0
  return False


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
  with open(path, "rb") as f:
    raw_len = f.read(8)
    if len(raw_len) != 8:
      raise ValueError(f"Truncated safetensors file: {path}")
    header_len = struct.unpack("<Q", raw_len)[0]
    raw_hdr = f.read(header_len)
    if len(raw_hdr) != header_len:
      raise ValueError(f"Truncated safetensors header in {path}")
  return 8 + header_len, json.loads(raw_hdr.decode("utf-8"))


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
  chunks: list[bytes] = []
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


def _atomic_write_bytes(path: Path, data: bytes) -> None:
  tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
  with open(tmp, "wb") as f:
    f.write(data)
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp, path)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
  tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
  with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, sort_keys=False)
    f.write("\n")
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp, path)


def _decode_mul1_scalar(raw: bytes | memoryview, dtype: str) -> int:
  b = bytes(raw)
  if dtype == "I32":
    val = struct.unpack("<i", b)[0]
  elif dtype == "U32":
    val = struct.unpack("<I", b)[0]
  elif dtype == "I64":
    val = struct.unpack("<q", b)[0]
  elif dtype == "U64":
    val = struct.unpack("<Q", b)[0]
  else:
    raise ValueError(f"Unsupported mul1 dtype {dtype!r} ({len(b)} bytes)")
  return int(val) & 0xFFFFFFFF


class _BoundedShardMmapPool:
  """Keeps at most `max_open` safetensors shards mmapped and drops page cache on release."""

  def __init__(self, model_dir: Path, max_open: int = 2):
    self._dir = model_dir
    self._max_open = max(1, max_open)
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


# ---------------------------------------------------------------------------
# Discovery & Validation of Variable-K EXL3 Expert Tensors
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _TensorLoc:
  shard_name: str
  tensor_name: str
  file_offset: int
  nbytes: int
  dtype: str
  shape: tuple[int, ...]


@dataclass
class _DiscoveredDSV41:
  model_dir: Path
  mode: str  # "routed" or "mtp"
  layer_ids: list[int]
  experts_per_layer: int
  hidden_size: int
  inter_size: int
  # plan[layer_idx][eid][part] -> _TensorLoc
  plan: list[list[dict[str, _TensorLoc]]]
  # mul1_locs[layer_idx][eid][part] -> _TensorLoc (optional)
  mul1_locs: list[list[dict[str, _TensorLoc]]]
  # layouts[layer_idx][eid] -> ExpertBlobLayout
  layouts: list[list[ExpertBlobLayout]]
  # shard_last_layer[shard_name] -> last layer_idx referencing this shard
  shard_last_layer: dict[str, int]
  # shard_all_packed[shard_name] -> True iff EVERY tensor in that shard is accounted for
  shard_all_packed: dict[str, bool]
  # shard_unpacked_count[shard_name] -> number of non-expert tensors left in shard
  shard_unpacked_count: dict[str, int]


def _collect_candidate_shards(model_dir: Path, mode: str) -> tuple[dict[str, str], dict[str, tuple[int, dict[str, Any]]]]:
  """Build `(weight_map, shard_headers)` from index or direct shard files for `mode`."""
  shard_headers: dict[str, tuple[int, dict[str, Any]]] = {}
  weight_map: dict[str, str] = {}

  if mode == "routed":
    direct_shards = sorted(model_dir.glob("routed-*.safetensors"))
  elif mode == "mtp":
    direct_shards = sorted(model_dir.glob("mtp-adaptive*.safetensors"))
  else:
    raise ValueError(f"Unsupported mode {mode!r}; expected 'routed' or 'mtp'")

  index_path = model_dir / "model.safetensors.index.json"
  if direct_shards:
    for spath in direct_shards:
      base, hdr = _read_safetensors_header(spath)
      shard_headers[spath.name] = (base, hdr)
      for tname in hdr.keys():
        if tname != "__metadata__":
          weight_map[tname] = spath.name
    return weight_map, shard_headers

  if index_path.exists():
    with open(index_path, "r", encoding="utf-8") as f:
      idx = json.load(f)
    return dict(idx["weight_map"]), shard_headers

  all_st = sorted(model_dir.glob("*.safetensors"))
  if not all_st:
    raise FileNotFoundError(f"No .safetensors shards or model.safetensors.index.json found in {model_dir}")
  for spath in all_st:
    base, hdr = _read_safetensors_header(spath)
    shard_headers[spath.name] = (base, hdr)
    for tname in hdr.keys():
      if tname != "__metadata__":
        weight_map[tname] = spath.name
  return weight_map, shard_headers


def discover_dsv41_experts(
    model_dir: str | os.PathLike[str],
    *,
    mode: str = "routed",
    expected_hidden_size: int | None = None,
    expected_inter_size: int | None = None,
) -> _DiscoveredDSV41:
  """Discover and validate all variable-K EXL3 expert tensors for routed or MTP layers."""
  mdir = Path(model_dir).resolve()
  weight_map, shard_headers = _collect_candidate_shards(mdir, mode)

  by_layer_eid: dict[int, dict[int, dict[str, tuple[str, str]]]] = {}
  needed_shards: set[str] = set()
  matched_tensors_per_shard: dict[str, set[str]] = {}

  def _scan_with_regex(regex: re.Pattern[str]) -> None:
    for tname, sname in weight_map.items():
      m = regex.match(tname)
      if not m:
        continue
      lid = int(m.group("layer"))
      eid = int(m.group("eid"))
      part = m.group("part")
      by_layer_eid.setdefault(lid, {}).setdefault(eid, {})[part] = (sname, tname)
      needed_shards.add(sname)
      matched_tensors_per_shard.setdefault(sname, set()).add(tname)

  if mode == "routed":
    _scan_with_regex(_ROUTED_TENSOR_RE)
  elif mode == "mtp":
    _scan_with_regex(_MTP_TENSOR_RE)
    if not by_layer_eid:
      # Fallback if MTP shards use `layers.{40,41,42}.ffn.experts.*`
      _scan_with_regex(_MTP_LAYERS_TENSOR_RE)
  else:
    raise ValueError(f"Unsupported mode {mode!r}")

  if not by_layer_eid:
    raise ValueError(f"No EXL3 expert tensors found for mode={mode!r} in {mdir}")

  layer_ids = sorted(by_layer_eid.keys())
  expected_eids = sorted(by_layer_eid[layer_ids[0]].keys())
  experts_per_layer = len(expected_eids)
  if expected_eids != list(range(experts_per_layer)):
    raise ValueError(
        f"Non-contiguous expert IDs in layer {layer_ids[0]}: "
        f"count={experts_per_layer}, min={expected_eids[0]}, max={expected_eids[-1]}"
    )

  # Ensure headers are loaded for every needed shard.
  for sname in sorted(needed_shards):
    if sname not in shard_headers:
      spath = mdir / sname
      if not spath.exists():
        raise FileNotFoundError(f"Referenced shard missing: {spath}")
      shard_headers[sname] = _read_safetensors_header(spath)

  # Infer hidden_size & inter_size from first expert's w1.suh and w1.svh.
  first_parts = by_layer_eid[layer_ids[0]][0]
  if "w1.suh" not in first_parts or "w1.svh" not in first_parts:
    raise ValueError(f"Missing w1.suh / w1.svh in layer {layer_ids[0]} expert 0")
  h_sname, h_tname = first_parts["w1.suh"]
  i_sname, i_tname = first_parts["w1.svh"]
  hidden_size = int(shard_headers[h_sname][1][h_tname]["shape"][0])
  inter_size = int(shard_headers[i_sname][1][i_tname]["shape"][0])

  if expected_hidden_size is not None and hidden_size != expected_hidden_size:
    raise ValueError(f"hidden_size mismatch: got {hidden_size}, expected {expected_hidden_size}")
  if expected_inter_size is not None and inter_size != expected_inter_size:
    raise ValueError(f"inter_size mismatch: got {inter_size}, expected {expected_inter_size}")
  if hidden_size % 16 != 0 or inter_size % 16 != 0:
    raise ValueError(f"hidden_size ({hidden_size}) and inter_size ({inter_size}) must be multiples of 16")

  h_tiles = hidden_size // 16
  i_tiles = inter_size // 16

  plan: list[list[dict[str, _TensorLoc]]] = []
  mul1_locs: list[list[dict[str, _TensorLoc]]] = []
  layouts: list[list[ExpertBlobLayout]] = []
  shard_last_layer: dict[str, int] = {}

  for l_idx, lid in enumerate(layer_ids):
    ldict = by_layer_eid[lid]
    if len(ldict) != experts_per_layer:
      raise ValueError(f"Layer {lid} has {len(ldict)} experts, expected {experts_per_layer}")
    l_plan: list[dict[str, _TensorLoc]] = []
    l_mul1: list[dict[str, _TensorLoc]] = []
    l_layouts: list[ExpertBlobLayout] = []

    for eid in range(experts_per_layer):
      parts = ldict.get(eid)
      if parts is None:
        raise ValueError(f"Missing expert {eid} in layer {lid}")
      e_plan: dict[str, _TensorLoc] = {}
      k2_map: dict[str, int] = {}

      for part in REQUIRED_PARTS:
        if part not in parts:
          raise ValueError(f"Missing tensor {part} for layer {lid} expert {eid}")
        sname, tname = parts[part]
        data_base, hdr = shard_headers[sname]
        meta = hdr.get(tname)
        if meta is None:
          raise KeyError(f"Tensor {tname} missing from shard {sname}")
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        nbytes = off1 - off0
        dtype = str(meta["dtype"])
        shape = tuple(int(d) for d in meta["shape"])

        mat, kind = part.split(".")
        if kind == "trellis":
          if dtype not in ("I16", "U16"):
            raise ValueError(f"{tname}: expected I16/U16 trellis, got {dtype}")
          exp_t0, exp_t1 = (i_tiles, h_tiles) if mat == "w2" else (h_tiles, i_tiles)
          if len(shape) != 3 or shape[0] != exp_t0 or shape[1] != exp_t1 or shape[2] <= 0 or shape[2] % 8 != 0:
            raise ValueError(
                f"{tname}: invalid trellis shape {shape}, expected ({exp_t0}, {exp_t1}, k2*8)"
            )
          k2 = shape[2] // 8
          if k2 > 255:
            raise ValueError(f"{tname}: k2={k2} overflows u8")
          exp_bytes = exp_t0 * exp_t1 * shape[2] * 2
          if nbytes != exp_bytes:
            raise ValueError(f"{tname}: byte size {nbytes} != expected {exp_bytes}")
          k2_map[mat] = k2
        elif kind in ("suh", "svh"):
          if dtype != "F16":
            raise ValueError(f"{tname}: expected F16 {kind}, got {dtype}")
          exp_dim = (
              inter_size
              if (mat == "w2" and kind == "suh") or (mat != "w2" and kind == "svh")
              else hidden_size
          )
          if shape != (exp_dim,) or nbytes != exp_dim * 2:
            raise ValueError(f"{tname}: expected F16 ({exp_dim},) ({exp_dim * 2} B), got {dtype} {shape} ({nbytes} B)")

        e_plan[part] = _TensorLoc(
            shard_name=sname,
            tensor_name=tname,
            file_offset=data_base + off0,
            nbytes=nbytes,
            dtype=dtype,
            shape=shape,
        )
        shard_last_layer[sname] = l_idx

      e_mul1: dict[str, _TensorLoc] = {}
      for mpart in OPTIONAL_MUL1_PARTS:
        if mpart in parts:
          sname, tname = parts[mpart]
          data_base, hdr = shard_headers[sname]
          meta = hdr[tname]
          off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
          e_mul1[mpart] = _TensorLoc(
              shard_name=sname,
              tensor_name=tname,
              file_offset=data_base + off0,
              nbytes=off1 - off0,
              dtype=str(meta["dtype"]),
              shape=tuple(int(d) for d in meta["shape"]),
          )
          shard_last_layer[sname] = max(shard_last_layer.get(sname, -1), l_idx)

      layout = compute_expert_blob_layout(
          k2_map["w1"],
          k2_map["w3"],
          k2_map["w2"],
          hidden_size=hidden_size,
          inter_size=inter_size,
      )
      l_plan.append(e_plan)
      l_mul1.append(e_mul1)
      l_layouts.append(layout)

    plan.append(l_plan)
    mul1_locs.append(l_mul1)
    layouts.append(l_layouts)

  # Determine which shards contain ONLY packed expert tensors (safe to delete with --delete-raw-shard).
  shard_all_packed: dict[str, bool] = {}
  shard_unpacked_count: dict[str, int] = {}
  for sname in sorted(needed_shards):
    _, hdr = shard_headers[sname]
    all_keys = {k for k in hdr.keys() if k != "__metadata__"}
    packed_keys = matched_tensors_per_shard.get(sname, set())
    rem = all_keys - packed_keys
    shard_unpacked_count[sname] = len(rem)
    shard_all_packed[sname] = len(rem) == 0

  return _DiscoveredDSV41(
      model_dir=mdir,
      mode=mode,
      layer_ids=layer_ids,
      experts_per_layer=experts_per_layer,
      hidden_size=hidden_size,
      inter_size=inter_size,
      plan=plan,
      mul1_locs=mul1_locs,
      layouts=layouts,
      shard_last_layer=shard_last_layer,
      shard_all_packed=shard_all_packed,
      shard_unpacked_count=shard_unpacked_count,
  )


# ---------------------------------------------------------------------------
# Streaming Variable-K Packer
# ---------------------------------------------------------------------------
def _verify_layer_readback(fd: int, start_off: int, layer_bytes: int, expected_sha: str, chunk_bytes: int = 16 * 1024 * 1024) -> None:
  h = hashlib.sha256()
  rem = layer_bytes
  pos = start_off
  while rem > 0:
    take = min(rem, chunk_bytes)
    h.update(_pread_all(fd, take, pos))
    pos += take
    rem -= take
  got = h.hexdigest()
  if got != expected_sha:
    raise ValueError(f"Layer readback SHA-256 mismatch at offset {start_off}: got {got}, expected {expected_sha}")


def pack_dsv41_experts(
    model_dir: str | os.PathLike[str],
    out_bin: str | os.PathLike[str] | None = None,
    out_idx: str | os.PathLike[str] | None = None,
    out_manifest: str | os.PathLike[str] | None = None,
    *,
    mode: str = "routed",
    delete_raw_shard: bool = False,
    verify: bool = False,
    nocow: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
  """Stream-pack DeepSeek-V4.1 variable-K EXL3 experts into 4096B-aligned `.bin` + `.idx`."""
  t0 = time.perf_counter()
  disc = discover_dsv41_experts(model_dir, mode=mode)
  num_layers = len(disc.layer_ids)
  experts_per_layer = disc.experts_per_layer
  total_experts = num_layers * experts_per_layer

  default_stem = "experts" if mode == "routed" else "mtp_experts"
  bpath = Path(out_bin).resolve() if out_bin is not None else disc.model_dir / f"{default_stem}.bin"
  ipath = Path(out_idx).resolve() if out_idx is not None else bpath.with_suffix(".idx")
  mpath = (
      Path(out_manifest).resolve()
      if out_manifest is not None
      else bpath.with_name(f"{bpath.stem}_manifest.json")
  )
  bpath.parent.mkdir(parents=True, exist_ok=True)
  ipath.parent.mkdir(parents=True, exist_ok=True)
  mpath.parent.mkdir(parents=True, exist_ok=True)

  # Precompute exact 4096B-aligned file offsets and total binary size.
  max_blob_bytes = 0
  total_bin_bytes = 0
  k2_hist: Counter[str] = Counter()
  sum_k2 = 0
  entries: list[ExpertIndexEntry] = []

  for l_idx, lid in enumerate(disc.layer_ids):
    for eid in range(experts_per_layer):
      lay = disc.layouts[l_idx][eid]
      assert total_bin_bytes % PAGE_SIZE == 0
      assert lay.blob_bytes % PAGE_SIZE == 0
      entries.append(
          ExpertIndexEntry(
              file_offset=total_bin_bytes,
              blob_bytes=lay.blob_bytes,
              raw_bytes=lay.raw_bytes,
              off_w1_trellis=lay.off_w1_trellis,
              off_w3_trellis=lay.off_w3_trellis,
              off_w2_trellis=lay.off_w2_trellis,
              off_w1_suh=lay.off_w1_suh,
              off_w1_svh=lay.off_w1_svh,
              off_w3_suh=lay.off_w3_suh,
              off_w3_svh=lay.off_w3_svh,
              off_w2_suh=lay.off_w2_suh,
              off_w2_svh=lay.off_w2_svh,
              k2_w1=lay.k2_w1,
              k2_w3=lay.k2_w3,
              k2_w2=lay.k2_w2,
              layer_id=lid,
              exp_id=eid,
          )
      )
      total_bin_bytes += lay.blob_bytes
      if lay.blob_bytes > max_blob_bytes:
        max_blob_bytes = lay.blob_bytes
      for k2 in (lay.k2_w1, lay.k2_w3, lay.k2_w2):
        k2_hist[f"{k2 / 2.0:.1f}"] += 1
        sum_k2 += k2

  avg_k = (sum_k2 / 2.0) / (total_experts * 3)

  evict_after: dict[int, list[str]] = {}
  for sname, last_l in disc.shard_last_layer.items():
    evict_after.setdefault(last_l, []).append(sname)

  if nocow and bpath.exists():
    bpath.unlink()

  out_fd = os.open(bpath, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
  seen_mul1: int | None = None
  mul1_checked_count = 0
  layer_manifests: dict[str, dict[str, Any]] = {}
  deleted_shards: list[str] = []
  kept_mixed_shards: list[str] = []

  try:
    if nocow:
      _try_set_nocow(out_fd, bpath, quiet=quiet)
    os.ftruncate(out_fd, total_bin_bytes)

    # Single reusable 4K-aligned buffer sized to max_blob_bytes (~11 MiB worst case)
    blob_buf = bytearray(max_blob_bytes)
    blob_mv = memoryview(blob_buf)
    zero_page = bytes(PAGE_SIZE)

    if not quiet:
      print(
          f"[pack_dsv41] Packing mode={mode}: {num_layers} layers x {experts_per_layer} experts "
          f"({total_experts:,} experts, avg_K={avg_k:.3f}, max_blob={max_blob_bytes:,} B, "
          f"total={total_bin_bytes / (1024**3):.2f} GiB) -> {bpath.name}",
          flush=True,
      )

    with _BoundedShardMmapPool(disc.model_dir, max_open=2) as shard_pool:
      for l_idx, lid in enumerate(disc.layer_ids):
        lt0 = time.perf_counter()
        layer_hasher = hashlib.sha256()
        first_ent = entries[l_idx * experts_per_layer]
        layer_start_off = first_ent.file_offset
        layer_bytes = 0

        for eid in range(experts_per_layer):
          ent = entries[l_idx * experts_per_layer + eid]
          lay = disc.layouts[l_idx][eid]
          locs = disc.plan[l_idx][eid]
          part_offs = lay.part_offsets()

          # Validate optional mul1 scalars if present
          for mloc in disc.mul1_locs[l_idx][eid].values():
            smv = shard_pool.get_mv(mloc.shard_name)
            mval = _decode_mul1_scalar(smv[mloc.file_offset : mloc.file_offset + mloc.nbytes], mloc.dtype)
            mul1_checked_count += 1
            if seen_mul1 is None:
              seen_mul1 = mval
            elif mval != seen_mul1:
              raise ValueError(
                  f"Inconsistent mul1 constant in {mloc.tensor_name}: "
                  f"0x{mval:08X} != 0x{seen_mul1:08X}"
              )

          # Copy all 9 sub-tensors into exact 64B-aligned slots and zero any inter-field/tail pad.
          # Since all sub-tensor sizes for (5120, 2304) are multiples of 64, only tail pad needs zeroing;
          # for general dims we zero the full blob slice if raw_bytes < blob_bytes or inter-gap exists.
          for part in REQUIRED_PARTS:
            loc = locs[part]
            dst = part_offs[part]
            smv = shard_pool.get_mv(loc.shard_name)
            blob_mv[dst : dst + loc.nbytes] = smv[loc.file_offset : loc.file_offset + loc.nbytes]
            # Zero any 64B alignment gap immediately after this sub-tensor (for non-64B-multiple dims)
            aligned_end = _align_up(dst + loc.nbytes, SUB_ALIGN)
            if aligned_end > dst + loc.nbytes and aligned_end <= ent.blob_bytes:
              blob_mv[dst + loc.nbytes : aligned_end] = b"\x00" * (aligned_end - (dst + loc.nbytes))

          tail_pad = ent.blob_bytes - ent.raw_bytes
          if tail_pad > 0:
            blob_mv[ent.raw_bytes : ent.blob_bytes] = zero_page[:tail_pad]

          active_mv = blob_mv[: ent.blob_bytes]
          layer_hasher.update(active_mv)
          _pwrite_all(out_fd, active_mv, ent.file_offset)
          layer_bytes += ent.blob_bytes

        os.fdatasync(out_fd)
        _fadvise_dontneed(out_fd, layer_start_off, layer_bytes)
        layer_sha = layer_hasher.hexdigest()

        # Release shards whose last reference was this layer.
        done_shards = evict_after.get(l_idx, [])
        if delete_raw_shard and done_shards:
          # Cryptographically verify this layer's written bytes on disk BEFORE deleting any raw shard!
          _verify_layer_readback(out_fd, layer_start_off, layer_bytes, layer_sha)
          _fadvise_dontneed(out_fd, layer_start_off, layer_bytes)

        for sname in done_shards:
          shard_pool.release(sname)
          if delete_raw_shard:
            if disc.shard_all_packed.get(sname, False):
              (disc.model_dir / sname).unlink()
              deleted_shards.append(sname)
            else:
              kept_mixed_shards.append(sname)
              if not quiet:
                print(
                    f"  [pack_dsv41] Keeping raw shard {sname} "
                    f"({disc.shard_unpacked_count[sname]} non-expert tensors remain)",
                    flush=True,
                )

        layer_manifests[str(l_idx)] = {
            "layer_idx": l_idx,
            "layer_id": lid,
            "byte_offset": layer_start_off,
            "byte_length": layer_bytes,
            "experts": experts_per_layer,
            "sha256": layer_sha,
        }

        if not quiet:
          dt = time.perf_counter() - lt0
          bw = (layer_bytes / (1024**2)) / max(dt, 1e-6)
          print(
              f"  [pack] {mode} layer {l_idx + 1:2d}/{num_layers} (id={lid:2d}) "
              f"{layer_bytes / (1024**2):.1f} MiB in {dt:.2f}s ({bw:.0f} MiB/s) sha256={layer_sha[:16]}...",
              flush=True,
          )

    os.fsync(out_fd)
  finally:
    _fadvise_dontneed(out_fd, 0, 0)
    os.close(out_fd)

  mul1_val = seen_mul1 if seen_mul1 is not None else DEFAULT_MUL1
  header = ExpertIndexHeader(
      flags=FLAG_MTP if mode == "mtp" else FLAG_ROUTED,
      num_layers=num_layers,
      experts_per_layer=experts_per_layer,
      hidden_size=disc.hidden_size,
      inter_size=disc.inter_size,
      mul1=mul1_val,
      max_blob_bytes=max_blob_bytes,
      total_bin_bytes=total_bin_bytes,
  )

  idx_buf = bytearray(IDX_HEADER_BYTES + len(entries) * IDX_ENTRY_BYTES)
  idx_buf[0:IDX_HEADER_BYTES] = header.pack()
  for i, ent in enumerate(entries):
    off = IDX_HEADER_BYTES + i * IDX_ENTRY_BYTES
    idx_buf[off : off + IDX_ENTRY_BYTES] = ent.pack()
  idx_bytes = bytes(idx_buf)
  _atomic_write_bytes(ipath, idx_bytes)
  idx_sha = hashlib.sha256(idx_bytes).hexdigest()

  combined_sha = hashlib.sha256(
      "".join(
          f"{i}:{layer_manifests[str(i)]['layer_id']}:{layer_manifests[str(i)]['sha256']}\n"
          for i in range(num_layers)
      ).encode("ascii")
  ).hexdigest()

  manifest: dict[str, Any] = {
      "version": IDX_VERSION,
      "complete": True,
      "mode": mode,
      "flags": header.flags,
      "experts_bin": bpath.name,
      "experts_idx": ipath.name,
      "idx_sha256": idx_sha,
      "num_layers": num_layers,
      "experts_per_layer": experts_per_layer,
      "total_experts": total_experts,
      "layer_ids": disc.layer_ids,
      "hidden_size": disc.hidden_size,
      "inter_size": disc.inter_size,
      "page_size": PAGE_SIZE,
      "sub_align": SUB_ALIGN,
      "mul1_hex": f"0x{mul1_val:08X}",
      "mul1_u32": mul1_val,
      "mul1_tensors_checked": mul1_checked_count,
      "max_blob_bytes": max_blob_bytes,
      "total_bin_bytes": total_bin_bytes,
      "avg_k_bits": avg_k,
      "k_histogram": dict(sorted(k2_hist.items())),
      "deleted_raw_shards": deleted_shards,
      "kept_mixed_shards": kept_mixed_shards,
      "combined_sha256": combined_sha,
      "layers": layer_manifests,
  }
  _atomic_write_json(mpath, manifest)

  if verify:
    verify_packed_dsv41(bpath, ipath, mpath, quiet=quiet)

  if not quiet:
    print(
        f"[pack_dsv41] Done in {time.perf_counter() - t0:.2f}s: {bpath.name} + {ipath.name} "
        f"(mul1=0x{mul1_val:08X}, combined_sha256={combined_sha[:16]}...)",
        flush=True,
    )
  return manifest


# ---------------------------------------------------------------------------
# Reader & Verifier
# ---------------------------------------------------------------------------
class PackedExpertsReader:
  """Reads packed DSV4.1 variable-K experts via single 4096B-aligned `pread` per expert."""

  def __init__(
      self,
      bin_path: str | os.PathLike[str],
      idx_path: str | os.PathLike[str] | None = None,
  ):
    self.bin_path = Path(bin_path).resolve()
    self.idx_path = Path(idx_path).resolve() if idx_path is not None else self.bin_path.with_suffix(".idx")
    idx_raw = self.idx_path.read_bytes()
    self.header = ExpertIndexHeader.unpack(idx_raw)
    total = self.header.num_layers * self.header.experts_per_layer
    expected_idx_len = IDX_HEADER_BYTES + total * IDX_ENTRY_BYTES
    if len(idx_raw) != expected_idx_len:
      raise ValueError(f"{self.idx_path} length {len(idx_raw)} != {expected_idx_len}")

    actual_bin_size = self.bin_path.stat().st_size
    if actual_bin_size != self.header.total_bin_bytes:
      raise ValueError(f"{self.bin_path} size {actual_bin_size} != header.total_bin_bytes {self.header.total_bin_bytes}")

    self.entries: list[ExpertIndexEntry] = [
        ExpertIndexEntry.unpack_from(idx_raw, IDX_HEADER_BYTES + i * IDX_ENTRY_BYTES)
        for i in range(total)
    ]
    self._fd = os.open(self.bin_path, os.O_RDONLY)

  def close(self) -> None:
    if self._fd >= 0:
      os.close(self._fd)
      self._fd = -1

  def __enter__(self) -> PackedExpertsReader:
    return self

  def __exit__(self, *_exc: Any) -> None:
    self.close()

  def get_entry(self, layer_idx: int, exp_id: int) -> ExpertIndexEntry:
    if not (0 <= layer_idx < self.header.num_layers):
      raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.header.num_layers})")
    if not (0 <= exp_id < self.header.experts_per_layer):
      raise IndexError(f"exp_id {exp_id} out of range [0, {self.header.experts_per_layer})")
    return self.entries[layer_idx * self.header.experts_per_layer + exp_id]

  def read_expert_blob(self, layer_idx: int, exp_id: int) -> tuple[ExpertIndexEntry, bytes]:
    ent = self.get_entry(layer_idx, exp_id)
    blob = _pread_all(self._fd, ent.blob_bytes, ent.file_offset)
    return ent, blob

  def read_expert(self, layer_idx: int, exp_id: int) -> dict[str, Any]:
    """Read one expert in a single 4096B-aligned pread and unpack all 9 NumPy sub-tensors."""
    ent, blob = self.read_expert_blob(layer_idx, exp_id)
    h = self.header.hidden_size
    inter = self.header.inter_size
    ht = h // 16
    it = inter // 16

    def _trellis(off: int, t0: int, t1: int, k2: int) -> np.ndarray:
      n_elems = t0 * t1 * (k2 * 8)
      return np.frombuffer(blob, dtype="<i2", count=n_elems, offset=off).reshape(t0, t1, k2 * 8).copy()

    def _f16(off: int, n: int) -> np.ndarray:
      return np.frombuffer(blob, dtype="<f2", count=n, offset=off).copy()

    return {
        "entry": ent,
        "mul1": self.header.mul1,
        "k2_w1": ent.k2_w1,
        "k2_w3": ent.k2_w3,
        "k2_w2": ent.k2_w2,
        "w1.trellis": _trellis(ent.off_w1_trellis, ht, it, ent.k2_w1),
        "w3.trellis": _trellis(ent.off_w3_trellis, ht, it, ent.k2_w3),
        "w2.trellis": _trellis(ent.off_w2_trellis, it, ht, ent.k2_w2),
        "w1.suh": _f16(ent.off_w1_suh, h),
        "w1.svh": _f16(ent.off_w1_svh, inter),
        "w3.suh": _f16(ent.off_w3_suh, h),
        "w3.svh": _f16(ent.off_w3_svh, inter),
        "w2.suh": _f16(ent.off_w2_suh, inter),
        "w2.svh": _f16(ent.off_w2_svh, h),
    }


def verify_packed_dsv41(
    bin_path: str | os.PathLike[str],
    idx_path: str | os.PathLike[str] | None = None,
    manifest_path: str | os.PathLike[str] | None = None,
    *,
    quiet: bool = False,
) -> dict[str, Any]:
  """Verify `experts.bin`, `experts.idx`, alignments, zero tail padding, and per-layer SHA-256."""
  bpath = Path(bin_path).resolve()
  ipath = Path(idx_path).resolve() if idx_path is not None else bpath.with_suffix(".idx")
  mpath = Path(manifest_path).resolve() if manifest_path is not None else bpath.with_name(f"{bpath.stem}_manifest.json")

  with open(mpath, "r", encoding="utf-8") as f:
    manifest = json.load(f)
  if not manifest.get("complete", False):
    raise ValueError(f"Manifest {mpath} is marked incomplete")

  idx_raw = ipath.read_bytes()
  if hashlib.sha256(idx_raw).hexdigest() != manifest["idx_sha256"]:
    raise ValueError(f"{ipath} SHA-256 mismatch vs manifest")

  with PackedExpertsReader(bpath, ipath) as reader:
    hdr = reader.header
    if hdr.total_bin_bytes % PAGE_SIZE != 0:
      raise ValueError(f"total_bin_bytes {hdr.total_bin_bytes} not 4096B-aligned")

    expected_off = 0
    for l_idx in range(hdr.num_layers):
      l_ent = manifest["layers"][str(l_idx)]
      h = hashlib.sha256()
      for eid in range(hdr.experts_per_layer):
        ent, blob = reader.read_expert_blob(l_idx, eid)
        if ent.file_offset != expected_off or ent.file_offset % PAGE_SIZE != 0:
          raise ValueError(f"Misaligned file_offset at ({l_idx}, {eid}): {ent.file_offset} != {expected_off}")
        if ent.blob_bytes % PAGE_SIZE != 0 or ent.raw_bytes > ent.blob_bytes:
          raise ValueError(f"Invalid blob/raw size at ({l_idx}, {eid}): {ent.raw_bytes}/{ent.blob_bytes}")
        for sub_off in (
            ent.off_w1_trellis, ent.off_w3_trellis, ent.off_w2_trellis,
            ent.off_w1_suh, ent.off_w1_svh, ent.off_w3_suh, ent.off_w3_svh,
            ent.off_w2_suh, ent.off_w2_svh,
        ):
          if sub_off % SUB_ALIGN != 0:
            raise ValueError(f"Sub-tensor offset {sub_off} not 64B-aligned at ({l_idx}, {eid})")
        tail_pad = ent.blob_bytes - ent.raw_bytes
        if tail_pad > 0 and blob[ent.raw_bytes :] != b"\x00" * tail_pad:
          raise ValueError(f"Non-zero 4K tail padding at ({l_idx}, {eid})")
        h.update(blob)
        expected_off += ent.blob_bytes

      got_sha = h.hexdigest()
      if got_sha != l_ent["sha256"]:
        raise ValueError(f"Layer {l_idx} SHA-256 mismatch: {got_sha} != {l_ent['sha256']}")
      if not quiet:
        print(f"  [verify] layer {l_idx + 1:2d}/{hdr.num_layers} (id={l_ent['layer_id']:2d}) OK sha256={got_sha[:16]}...", flush=True)

    if expected_off != hdr.total_bin_bytes:
      raise ValueError(f"Sum of blob_bytes {expected_off} != total_bin_bytes {hdr.total_bin_bytes}")
  return manifest


# ---------------------------------------------------------------------------
# Synthetic Mixed-K Self-Test (`--self-test`)
# ---------------------------------------------------------------------------
def _write_synthetic_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
  header: dict[str, Any] = {"__metadata__": {"format": "pt", "synthetic": "true"}}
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


def _make_synthetic_expert(
    rng: np.random.Generator,
    k2_triple: tuple[int, int, int],
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    inter_size: int = DEFAULT_INTER_SIZE,
    mul1: int = DEFAULT_MUL1,
) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
  ht, it = hidden_size // 16, inter_size // 16
  k2_w1, k2_w3, k2_w2 = k2_triple
  mul1_i32 = struct.pack("<I", mul1 & 0xFFFFFFFF)
  w1_t = rng.integers(-32768, 32768, size=(ht, it, k2_w1 * 8), dtype=np.int16)
  w3_t = rng.integers(-32768, 32768, size=(ht, it, k2_w3 * 8), dtype=np.int16)
  w2_t = rng.integers(-32768, 32768, size=(it, ht, k2_w2 * 8), dtype=np.int16)
  w1_suh = rng.standard_normal(hidden_size).astype(np.float16)
  w1_svh = rng.standard_normal(inter_size).astype(np.float16)
  w3_suh = rng.standard_normal(hidden_size).astype(np.float16)
  w3_svh = rng.standard_normal(inter_size).astype(np.float16)
  w2_suh = rng.standard_normal(inter_size).astype(np.float16)
  w2_svh = rng.standard_normal(hidden_size).astype(np.float16)
  return {
      "w1.trellis": ("I16", w1_t.shape, w1_t.astype("<i2").tobytes()),
      "w3.trellis": ("I16", w3_t.shape, w3_t.astype("<i2").tobytes()),
      "w2.trellis": ("I16", w2_t.shape, w2_t.astype("<i2").tobytes()),
      "w1.suh": ("F16", w1_suh.shape, w1_suh.astype("<f2").tobytes()),
      "w1.svh": ("F16", w1_svh.shape, w1_svh.astype("<f2").tobytes()),
      "w3.suh": ("F16", w3_suh.shape, w3_suh.astype("<f2").tobytes()),
      "w3.svh": ("F16", w3_svh.shape, w3_svh.astype("<f2").tobytes()),
      "w2.suh": ("F16", w2_suh.shape, w2_suh.astype("<f2").tobytes()),
      "w2.svh": ("F16", w2_svh.shape, w2_svh.astype("<f2").tobytes()),
      "w1.mul1": ("I32", (), mul1_i32),
      "w3.mul1": ("I32", (), mul1_i32),
      "w2.mul1": ("I32", (), mul1_i32),
  }


def run_self_test(*, quiet: bool = False) -> None:
  """Create synthetic variable-K routed & MTP safetensors, pack, verify, and check bit-exact readback."""
  rng = np.random.default_rng(1214)
  with tempfile.TemporaryDirectory(prefix="dsv41_pack_selftest_") as td:
    root = Path(td)

    # ---- 1. Routed experts (real 5120x2304 dims, 2 layers x 4 experts, all K in {1.0, 1.5, 2.0, 2.5}) ----
    routed_dir = root / "routed_src"
    routed_dir.mkdir()
    k2_combos = [
        [(2, 3, 4), (5, 2, 3), (3, 3, 3), (4, 5, 2)],
        [(2, 2, 2), (5, 5, 5), (3, 4, 5), (4, 2, 3)],
    ]
    expected_routed: dict[tuple[int, int], dict[str, bytes]] = {}
    for lid in range(2):
      shard_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
      for eid in range(4):
        exp = _make_synthetic_expert(rng, k2_combos[lid][eid])
        expected_routed[(lid, eid)] = {k: v[2] for k, v in exp.items()}
        for part, spec in exp.items():
          shard_tensors[f"layers.{lid}.ffn.experts.{eid}.{part}"] = spec
      _write_synthetic_safetensors(routed_dir / f"routed-{lid:02d}.safetensors", shard_tensors)

    out_dir = root / "packed"
    out_dir.mkdir()
    m_routed = pack_dsv41_experts(
        routed_dir,
        out_bin=out_dir / "experts.bin",
        out_idx=out_dir / "experts.idx",
        mode="routed",
        delete_raw_shard=True,
        verify=True,
        nocow=True,
        quiet=quiet,
    )
    assert m_routed["complete"] is True
    assert m_routed["mul1_u32"] == DEFAULT_MUL1
    assert m_routed["mul1_tensors_checked"] == 2 * 4 * 3
    assert sorted(m_routed["deleted_raw_shards"]) == ["routed-00.safetensors", "routed-01.safetensors"]
    assert not (routed_dir / "routed-00.safetensors").exists()
    assert not (routed_dir / "routed-01.safetensors").exists()

    with PackedExpertsReader(out_dir / "experts.bin", out_dir / "experts.idx") as reader:
      assert reader.header.flags == FLAG_ROUTED
      assert reader.header.num_layers == 2
      assert reader.header.experts_per_layer == 4
      assert reader.header.mul1 == DEFAULT_MUL1
      for lid in range(2):
        for eid in range(4):
          got = reader.read_expert(lid, eid)
          k2_w1, k2_w3, k2_w2 = k2_combos[lid][eid]
          assert (got["k2_w1"], got["k2_w3"], got["k2_w2"]) == (k2_w1, k2_w3, k2_w2)
          for part in REQUIRED_PARTS:
            assert got[part].tobytes() == expected_routed[(lid, eid)][part], f"Mismatch at ({lid},{eid}) {part}"

    # ---- 2. MTP experts (3 layers x 2 experts, mtp-adaptive0 also has non-expert dense tensor!) ----
    mtp_dir = root / "mtp_src"
    mtp_dir.mkdir()
    mtp_k2 = [[(3, 3, 3), (2, 4, 3)], [(4, 3, 2), (3, 5, 3)], [(2, 3, 4), (5, 2, 5)]]
    expected_mtp: dict[tuple[int, int], dict[str, bytes]] = {}
    for ml in range(3):
      shard_tensors = {}
      if ml == 0:
        # Simulate dense MTP weight living in mtp-adaptive0.safetensors -> MUST NOT be deleted!
        shard_tensors["mtp.0.attn.q_proj.trellis"] = ("I16", (4, 4, 16), b"\x5A" * (4 * 4 * 16 * 2))
      for eid in range(2):
        exp = _make_synthetic_expert(rng, mtp_k2[ml][eid])
        expected_mtp[(ml, eid)] = {k: v[2] for k, v in exp.items()}
        for part, spec in exp.items():
          shard_tensors[f"mtp.{ml}.ffn.experts.{eid}.{part}"] = spec
      _write_synthetic_safetensors(mtp_dir / f"mtp-adaptive{ml}.safetensors", shard_tensors)

    m_mtp = pack_dsv41_experts(
        mtp_dir,
        out_bin=out_dir / "mtp_experts.bin",
        out_idx=out_dir / "mtp_experts.idx",
        mode="mtp",
        delete_raw_shard=True,
        verify=True,
        quiet=quiet,
    )
    assert m_mtp["complete"] is True
    # Safety verification: mtp-adaptive0 had a non-expert tensor so it MUST be kept, while 1 & 2 are deleted!
    assert m_mtp["kept_mixed_shards"] == ["mtp-adaptive0.safetensors"]
    assert sorted(m_mtp["deleted_raw_shards"]) == ["mtp-adaptive1.safetensors", "mtp-adaptive2.safetensors"]
    assert (mtp_dir / "mtp-adaptive0.safetensors").exists()
    assert not (mtp_dir / "mtp-adaptive1.safetensors").exists()
    assert not (mtp_dir / "mtp-adaptive2.safetensors").exists()

    with PackedExpertsReader(out_dir / "mtp_experts.bin", out_dir / "mtp_experts.idx") as reader:
      assert reader.header.flags == FLAG_MTP
      assert reader.header.num_layers == 3
      assert reader.header.experts_per_layer == 2
      for ml in range(3):
        for eid in range(2):
          got = reader.read_expert(ml, eid)
          assert (got["k2_w1"], got["k2_w3"], got["k2_w2"]) == mtp_k2[ml][eid]
          for part in REQUIRED_PARTS:
            assert got[part].tobytes() == expected_mtp[(ml, eid)][part], f"MTP mismatch at ({ml},{eid}) {part}"

  if not quiet:
    print("[pack_dsv41 --self-test] Routed (5120x2304 mixed-K) + MTP + delete-raw-shard safety PASSED!")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
  ap = argparse.ArgumentParser(description="Pack DeepSeek-V4.1 variable-K EXL3 experts into 4K-aligned experts.bin + experts.idx")
  ap.add_argument("--model-dir", type=Path, default=None, help="Directory with routed-*.safetensors or mtp-adaptive*.safetensors")
  ap.add_argument("--out", type=Path, default=None, help="Output .bin path (default: <model-dir>/experts.bin or mtp_experts.bin)")
  ap.add_argument("--idx", type=Path, default=None, help="Output .idx path (default: <out>.idx)")
  ap.add_argument("--manifest", type=Path, default=None, help="Output manifest JSON path")
  ap.add_argument("--mode", choices=("routed", "mtp"), default="routed", help="Pack main routed experts or MTP experts")
  ap.add_argument("--delete-raw-shard", action="store_true", help="Delete pure expert raw shards after verified write")
  ap.add_argument("--verify", action="store_true", help="Run full post-pack SHA-256 verification")
  ap.add_argument("--verify-only", action="store_true", help="Verify an existing packed .bin + .idx + manifest")
  ap.add_argument("--nocow", action="store_true", help="Set Linux FS_NOCOW_FL (+C) on new output .bin (btrfs)")
  ap.add_argument("--quiet", action="store_true")
  ap.add_argument("--self-test", action="store_true", help="Run synthetic mixed-K routed & MTP round-trip self-test")
  args = ap.parse_args()

  if args.self_test:
    run_self_test(quiet=args.quiet)
    return

  if args.verify_only:
    if args.out is None and args.model_dir is None:
      ap.error("--verify-only requires --out or --model-dir")
    default_name = "experts.bin" if args.mode == "routed" else "mtp_experts.bin"
    bpath = args.out if args.out is not None else args.model_dir / default_name
    verify_packed_dsv41(bpath, args.idx, args.manifest, quiet=args.quiet)
    if not args.quiet:
      print(f"[pack_dsv41] Verification PASSED: {bpath}")
    return

  if args.model_dir is None:
    ap.error("--model-dir is required (or pass --self-test)")

  pack_dsv41_experts(
      args.model_dir,
      out_bin=args.out,
      out_idx=args.idx,
      out_manifest=args.manifest,
      mode=args.mode,
      delete_raw_shard=args.delete_raw_shard,
      verify=args.verify,
      nocow=args.nocow,
      quiet=args.quiet,
  )


if __name__ == "__main__":
  main()
