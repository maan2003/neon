"""Zero-copy multi-shard EXL3 `.safetensors` loader, Qwen4-35B-A3B tensor mapper,
`hc_dense` F16 -> Q8_0 packer, and bit-exact CPU reference decoders for:
  - `embed_tokens.trellis` (K=6 `mul1` + `WHT_256` + `.signs` -> [2048] FP32)
  - `ngram_embedding.safetensors` (`exl3_ngram_trellis` K=8 `mul1` across 128 shards
    + `head_bias` + `head_offsets` + `head_vocab_sizes` + `layer_multipliers` -> [2048] FP32 PLE)

Supports both `turboderp/Qwen4-35B-A3B-exl3` branches:
  - `3.65bpw_h5_ng8` (3 model shards, lm_head K=5, experts K=3.5, attn/shexp K=7, embed K=6, ngram K=8)
  - `3.17bpw_h4_ng8` (2 model shards, lm_head K=4, experts K=3.0, attn/shexp K=7, embed K=6, ngram K=8)

Pure Python stdlib (zero numpy/torch requirement; strictly CPU-only).
"""

from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass, field
import functools
import json
import math
import mmap
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Constants & Exact EXL3 `mul1` Codebook (cb=2) + WHT_256
# ---------------------------------------------------------------------------
MUL1_CONST = 0x83DCD12D
MUL1_K_INV_F16_BITS = 0x1EEE   # ~0.006771087646484375 (1 / 147.7)
MUL1_K_BIAS_F16_BITS = 0xC931  # ~-10.3828125 ((-1024 - 510) * k_inv)
EMBED_GROUP_DIM = 256
NGRAM_ROW_DIM = 128
Q8_0_BLOCK_SIZE = 32
Q8_0_BLOCK_BYTES = 34
GGML_TYPE_Q8_0 = 8

_DTYPE_ITEMSIZE: dict[str, int] = {
  "F64": 8, "I64": 8, "U64": 8,
  "F32": 4, "I32": 4, "U32": 4,
  "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
  "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BOOL": 1,
}


def f16_bits_to_f32(bits: int) -> float:
  return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def f32_to_f16_rn(val: float) -> float:
  """Round float32 to IEEE-754 binary16 round-to-nearest-even and return as Python float."""
  if val > 65504.0:
    return 65504.0
  if val < -65504.0:
    return -65504.0
  return struct.unpack("<e", struct.pack("<e", val))[0]


def bf16_bits_to_f32(bits: int) -> float:
  return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


@functools.lru_cache(maxsize=1)
def mul1_codebook_lut() -> tuple[float, ...]:
  """All 65,536 decoded `mul1` (cb=2) codebook values, bit-exact with exllamav3 `mul1_codebook()` & `ngram.cu`."""
  k_inv = f16_bits_to_f32(MUL1_K_INV_F16_BITS)
  k_bias = f16_bits_to_f32(MUL1_K_BIAS_F16_BITS)
  pack_e = struct.pack
  unpack_e = struct.unpack
  mul = MUL1_CONST
  out = [0.0] * 65536
  for s in range(65536):
    prod = (s * mul) & 0xFFFFFFFF
    bsum = (prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF)
    h = float(1024 + bsum)
    # Exact fp32 mul+add then round-to-nearest-even fp16 (matches ngram.cu & ngram_codec.py)
    v = h * k_inv + k_bias
    out[s] = unpack_e("<e", pack_e("<e", v))[0]
  return tuple(out)


def wht_inplace(buf: list[float]) -> None:
  """Orthonormal Walsh-Hadamard transform in-place over power-of-two `buf` (matches `ngram_dequant_kernel`)."""
  n = len(buf)
  assert n > 0 and (n & (n - 1)) == 0, f"WHT length must be power of two, got {n}"
  h = 1
  while h < n:
    step = h << 1
    for base in range(0, n, step):
      for j in range(base, base + h):
        a = buf[j]
        b = buf[j + h]
        buf[j] = a + b
        buf[j + h] = a - b
    h = step
  inv_sqrt = 1.0 / math.sqrt(float(n))
  for i in range(n):
    buf[i] *= inv_sqrt


def words_per_ring(k_bits: int, dim: int) -> int:
  assert 1 <= k_bits <= 8 and (dim * k_bits) % 16 == 0
  return 1 + (dim * k_bits) // 16


def pack_ring_row(states: Sequence[int], scale_f16: float, k_bits: int) -> bytes:
  """Reference tail-biting ring packer matching `exllamav3/modules/quant/exl3_lib/ngram_codec.py:pack_rows`."""
  dim = len(states)
  assert 1 <= k_bits <= 8 and (dim * k_bits) % 16 == 0
  n_words = (dim * k_bits) // 16
  mask = (1 << k_bits) - 1
  words = [0] * n_words
  bit_pos = 0
  for i in range(dim):
    sym = int(states[i]) & mask
    w_idx = bit_pos >> 4
    b_off = bit_pos & 15
    words[w_idx] |= (sym << b_off) & 0xFFFF
    if b_off + k_bits > 16:
      words[w_idx + 1] |= sym >> (16 - b_off)
    bit_pos += k_bits
  scale_u16 = struct.unpack("<H", struct.pack("<e", scale_f16))[0]
  return struct.pack(f"<{1 + n_words}H", scale_u16, *words)


def unpack_ring_states(raw_bytes: bytes | memoryview, k_bits: int, dim: int) -> tuple[list[int], float]:
  """Unpack `(states[0..dim-1], scale_f32)` from `1 + dim*K/16` little-endian uint16 words."""
  n_payload_words = (dim * k_bits) // 16
  expected_bytes = (1 + n_payload_words) * 2
  if len(raw_bytes) != expected_bytes:
    raise ValueError(f"ring bytes length {len(raw_bytes)} != expected {expected_bytes} (dim={dim}, K={k_bits})")
  scale = struct.unpack_from("<e", raw_bytes, 0)[0]

  if k_bits == 8:
    # Fast byte-aligned ring path: state[i] = payload[i] | (payload[(i - 1) % dim] << 8)
    payload = raw_bytes[2:]
    states = [0] * dim
    prev = payload[dim - 1]
    for i in range(dim):
      cur = payload[i]
      states[i] = cur | (prev << 8)
      prev = cur
    return states, scale

  words = struct.unpack_from(f"<{n_payload_words}H", raw_bytes, 2)
  mask = (1 << k_bits) - 1
  syms = [0] * dim
  for i in range(dim):
    bit = i * k_bits
    w0 = bit >> 4
    w1 = (w0 + 1) % n_payload_words
    win = words[w0] | (words[w1] << 16)
    syms[i] = (win >> (bit & 15)) & mask

  n_stack = (15 + k_bits) // k_bits
  states = [0] * dim
  for i in range(dim):
    st = 0
    for j in range(n_stack):
      st |= syms[(i - j) % dim] << (j * k_bits)
    states[i] = st & 0xFFFF
  return states, scale


def decode_ring_row(
  raw_bytes: bytes | memoryview,
  k_bits: int,
  dim: int,
  *,
  bias: Sequence[float] | None = None,
  signs: Sequence[float] | None = None,
  f16_out: bool = False,
) -> list[float]:
  """Bit-exact CPU decoder matching `ngram_dequant_kernel` & `ngram_codec.dequant_rows`.

  - When `signs is not None`: applies `WHT_dim(lut[state] * scale) * signs[i]` (`embed_tokens`).
  - Otherwise: applies `lut[state] * scale + (bias[i] if bias else 0.0)` (`ngram_embedding`).
  """
  lut = mul1_codebook_lut()
  states, scale = unpack_ring_states(raw_bytes, k_bits, dim)
  out = [lut[st] * scale for st in states]
  if signs is not None:
    wht_inplace(out)
    for i in range(dim):
      out[i] *= signs[i]
  elif bias is not None:
    for i in range(dim):
      out[i] += bias[i]
  if f16_out:
    out = [f32_to_f16_rn(v) for v in out]
  return out


# ---------------------------------------------------------------------------
# Multi-Shard Zero-Copy `mmap` + `pread` Safetensors Reader
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SafetensorEntry:
  name: str
  shard_path: Path
  dtype: str
  shape: tuple[int, ...]
  data_offset: int  # absolute file byte offset (header_end + relative data_offsets[0])
  nbytes: int

  @property
  def numel(self) -> int:
    n = 1
    for d in self.shape:
      n *= d
    return n


def parse_safetensors_header(path: str | Path) -> tuple[int, dict[str, Any], dict[str, str]]:
  """Read ONLY the safetensors JSON header via POSIX open+read (zero mmap page-cache bloat)."""
  p = Path(path)
  with open(p, "rb") as f:
    raw_len = f.read(8)
    if len(raw_len) != 8:
      raise ValueError(f"truncated safetensors file: {p}")
    header_len = struct.unpack("<Q", raw_len)[0]
    raw_hdr = f.read(header_len)
    if len(raw_hdr) != header_len:
      raise ValueError(f"truncated safetensors header ({len(raw_hdr)} < {header_len}): {p}")
  hdr = json.loads(raw_hdr)
  meta = hdr.pop("__metadata__", {}) or {}
  data_base = 8 + header_len
  return data_base, hdr, meta


class Exl3SafetensorsStore:
  """Zero-copy `mmap` multi-shard `.safetensors` reader for `turboderp/Qwen4-35B-A3B-exl3`."""

  def __init__(self, model_dir: str | Path, *, include_ngram: bool = False):
    self.model_dir = Path(model_dir)
    self.config: dict[str, Any] = {}
    cfg_path = self.model_dir / "config.json"
    if cfg_path.is_file():
      self.config = json.loads(cfg_path.read_text(encoding="utf-8"))

    self.shards: list[Path] = []
    self.entries: dict[str, SafetensorEntry] = {}
    self.metadata: dict[str, dict[str, str]] = {}
    self._fds: dict[Path, int] = {}
    self._mmaps: dict[Path, mmap.mmap] = {}
    self._mvs: dict[Path, memoryview] = {}

    # Discover model-*.safetensors (or model.safetensors)
    cand = sorted(self.model_dir.glob("model-*.safetensors"))
    if not cand and (self.model_dir / "model.safetensors").is_file():
      cand = [self.model_dir / "model.safetensors"]
    if include_ngram and (self.model_dir / "ngram_embedding.safetensors").is_file():
      cand.append(self.model_dir / "ngram_embedding.safetensors")

    for sp in cand:
      self._add_shard(sp)

  def _add_shard(self, shard_path: Path) -> None:
    data_base, hdr, meta = parse_safetensors_header(shard_path)
    self.shards.append(shard_path)
    self.metadata[shard_path.name] = meta
    for k, info in hdr.items():
      off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
      self.entries[k] = SafetensorEntry(
        name=k,
        shard_path=shard_path,
        dtype=str(info["dtype"]),
        shape=tuple(int(d) for d in info["shape"]),
        data_offset=data_base + off0,
        nbytes=off1 - off0,
      )

  def _get_mv(self, shard_path: Path) -> memoryview:
    mv = self._mvs.get(shard_path)
    if mv is None:
      fd = self._fds.get(shard_path)
      if fd is None:
        fd = os.open(shard_path, os.O_RDONLY)
        self._fds[shard_path] = fd
      mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
      self._mmaps[shard_path] = mm
      mv = memoryview(mm)
      self._mvs[shard_path] = mv
    return mv

  def _get_fd(self, shard_path: Path) -> int:
    fd = self._fds.get(shard_path)
    if fd is None:
      fd = os.open(shard_path, os.O_RDONLY)
      self._fds[shard_path] = fd
    return fd

  def has(self, name: str) -> bool:
    return name in self.entries

  def get_entry(self, name: str) -> SafetensorEntry:
    return self.entries[name]

  def get_view(self, name: str) -> memoryview:
    """Zero-copy read-only `memoryview` directly into mmap'd shard."""
    e = self.entries[name]
    mv = self._get_mv(e.shard_path)
    return mv[e.data_offset : e.data_offset + e.nbytes]

  def pread_slice(self, name: str, byte_offset: int, nbytes: int) -> bytes:
    """POSIX `os.pread` a sub-range of a tensor (zero mmap bloat)."""
    e = self.entries[name]
    if byte_offset < 0 or byte_offset + nbytes > e.nbytes:
      raise IndexError(f"slice [{byte_offset}, {byte_offset + nbytes}) out of range for {name} ({e.nbytes}B)")
    fd = self._get_fd(e.shard_path)
    out = os.pread(fd, nbytes, e.data_offset + byte_offset)
    if len(out) != nbytes:
      raise IOError(f"short pread on {name}: got {len(out)} < {nbytes}")
    return out

  def read_bytes(self, name: str) -> bytes:
    return bytes(self.get_view(name))

  def read_f16_as_f32_list(self, name: str) -> list[float]:
    e = self.entries[name]
    mv = self.get_view(name)
    if e.dtype == "F16":
      return list(struct.unpack(f"<{e.numel}e", mv))
    if e.dtype == "BF16":
      u16 = struct.unpack(f"<{e.numel}H", mv)
      return [bf16_bits_to_f32(b) for b in u16]
    if e.dtype == "F32":
      return list(struct.unpack(f"<{e.numel}f", mv))
    raise TypeError(f"cannot decode {name} dtype={e.dtype} as float")

  def read_i64_list(self, name: str) -> list[int]:
    e = self.entries[name]
    mv = self.get_view(name)
    if e.dtype == "I64":
      return list(struct.unpack(f"<{e.numel}q", mv))
    if e.dtype == "I32":
      return list(struct.unpack(f"<{e.numel}i", mv))
    raise TypeError(f"cannot decode {name} dtype={e.dtype} as int")

  def close(self) -> None:
    for mv in self._mvs.values():
      mv.release()
    self._mvs.clear()
    for mm in self._mmaps.values():
      mm.close()
    self._mmaps.clear()
    for fd in self._fds.values():
      try:
        os.close(fd)
      except OSError:
        pass
    self._fds.clear()

  def __enter__(self) -> "Exl3SafetensorsStore":
    return self

  def __exit__(self, *exc: Any) -> None:
    self.close()


# ---------------------------------------------------------------------------
# Qwen4-35B-A3B EXL3 Tensor Name Mapper (Skips Vision + MTP = -882 MiB!)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Exl3LinearSpec:
  internal_name: str
  hf_prefix: str
  trellis: SafetensorEntry
  suh: SafetensorEntry
  svh: SafetensorEntry
  codebook: str  # "mul1" | "mcg" | "3inst"
  bpw: float
  in_features: int
  out_features: int

  @property
  def total_nbytes(self) -> int:
    return self.trellis.nbytes + self.suh.nbytes + self.svh.nbytes


@dataclass(frozen=True)
class HcSiteSpec:
  site_name: str  # "hc_attn" | "hc_ffn" | "output_hc"
  hc_norm: SafetensorEntry
  down: SafetensorEntry
  up: SafetensorEntry
  inject: SafetensorEntry | None = None

  @property
  def f16_dense_nbytes(self) -> int:
    return self.down.nbytes + self.up.nbytes + (self.inject.nbytes if self.inject is not None else 0)


@dataclass
class LayerExl3Spec:
  layer_idx: int
  layer_type: str  # "linear_attention" (GDN) | "full_attention" (QSA)
  hc_attn: HcSiteSpec | None = None
  hc_ffn: HcSiteSpec | None = None
  exl3_linears: dict[str, Exl3LinearSpec] = field(default_factory=dict)
  dense_tensors: dict[str, SafetensorEntry] = field(default_factory=dict)
  experts: dict[int, dict[str, Exl3LinearSpec]] = field(default_factory=dict)  # eid -> {gate, up, down}


@dataclass
class Qwen4Exl3ModelSpec:
  model_dir: Path
  n_layers: int
  n_experts: int
  embed_trellis: SafetensorEntry | None
  embed_signs: SafetensorEntry | None
  lm_head: Exl3LinearSpec | None
  output_hc: HcSiteSpec | None
  layers: dict[int, LayerExl3Spec]
  ngram_path: Path | None
  skipped_visual_count: int = 0
  skipped_visual_bytes: int = 0
  skipped_mtp_count: int = 0
  skipped_mtp_bytes: int = 0
  unmapped_keys: list[str] = field(default_factory=list)

  def summary(self) -> dict[str, Any]:
    exl3_dense_bytes = self.lm_head.total_nbytes if self.lm_head else 0
    exl3_moe_bytes = 0
    hc_f16_bytes = self.output_hc.f16_dense_nbytes if self.output_hc else 0
    other_dense_bytes = 0
    n_experts_found = 0
    moe_bpws: set[float] = set()
    attn_bpws: set[float] = set()
    for lspec in self.layers.values():
      if lspec.hc_attn:
        hc_f16_bytes += lspec.hc_attn.f16_dense_nbytes
      if lspec.hc_ffn:
        hc_f16_bytes += lspec.hc_ffn.f16_dense_nbytes
      for lin in lspec.exl3_linears.values():
        exl3_dense_bytes += lin.total_nbytes
        attn_bpws.add(lin.bpw)
      for e in lspec.dense_tensors.values():
        other_dense_bytes += e.nbytes
      for projs in lspec.experts.values():
        n_experts_found += 1
        for lin in projs.values():
          exl3_moe_bytes += lin.total_nbytes
          moe_bpws.add(lin.bpw)
    embed_bytes = (self.embed_trellis.nbytes if self.embed_trellis else 0) + (
      self.embed_signs.nbytes if self.embed_signs else 0
    )
    return {
      "n_layers": len(self.layers),
      "n_experts_total": n_experts_found,
      "lm_head_bpw": self.lm_head.bpw if self.lm_head else None,
      "moe_bpws": sorted(moe_bpws),
      "dense_exl3_bpws": sorted(attn_bpws),
      "embed_mib": round(embed_bytes / 1048576.0, 2),
      "exl3_dense_mib": round(exl3_dense_bytes / 1048576.0, 2),
      "exl3_moe_mib": round(exl3_moe_bytes / 1048576.0, 2),
      "hc_f16_mib": round(hc_f16_bytes / 1048576.0, 2),
      "other_dense_mib": round(other_dense_bytes / 1048576.0, 2),
      "skipped_visual_count": self.skipped_visual_count,
      "skipped_visual_mib": round(self.skipped_visual_bytes / 1048576.0, 2),
      "skipped_mtp_count": self.skipped_mtp_count,
      "skipped_mtp_mib": round(self.skipped_mtp_bytes / 1048576.0, 2),
      "unmapped_count": len(self.unmapped_keys),
      "has_ngram_file": self.ngram_path is not None,
    }


_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(trellis|suh|svh|mul1|mcg)$")

_LINEAR_RENAME: dict[str, str] = {
  "linear_attn.in_proj_qkv": "ssm_qkv",
  "linear_attn.in_proj_z": "ssm_z",
  "linear_attn.out_proj": "ssm_out",
  "self_attn.q_proj": "attn_q",
  "self_attn.k_proj": "attn_k",
  "self_attn.v_proj": "attn_v",
  "self_attn.o_proj": "attn_output",
  "self_attn.indexer.index_qk_proj": "indexer_qk",
  "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
  "mlp.shared_expert.up_proj": "ffn_up_shexp",
  "mlp.shared_expert.down_proj": "ffn_down_shexp",
}

_DENSE_RENAME: dict[str, str] = {
  "linear_attn.A_log": "ssm_a",
  "linear_attn.dt_bias": "ssm_dt_bias",
  "linear_attn.conv1d.weight": "ssm_conv1d",
  "linear_attn.norm.weight": "ssm_norm",
  "linear_attn.in_proj_a.weight": "ssm_alpha",
  "linear_attn.in_proj_b.weight": "ssm_beta",
  "self_attn.q_norm.weight": "attn_q_norm",
  "self_attn.k_norm.weight": "attn_k_norm",
  "self_attn.indexer.q_layernorm.weight": "indexer_q_norm",
  "self_attn.indexer.k_layernorm.weight": "indexer_k_norm",
  "mlp.gate.weight": "ffn_gate_inp",
  "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp",
  "ple.conv1d.weight": "ple_conv1d",
  "ple.key_proj.weight": "ple_key",
  "ple.value_proj.weight": "ple_value",
  "ple.norm_conv.weight": "ple_norm_conv",
  "ple.norm_key.weight": "ple_norm_key",
  "ple.norm_query.weight": "ple_norm_query",
}


def _build_exl3_linear(internal_name: str, hf_prefix: str, entries: dict[str, SafetensorEntry]) -> Exl3LinearSpec:
  tr = entries[f"{hf_prefix}.trellis"]
  suh = entries[f"{hf_prefix}.suh"]
  svh = entries[f"{hf_prefix}.svh"]
  if f"{hf_prefix}.mul1" in entries:
    cb = "mul1"
  elif f"{hf_prefix}.mcg" in entries:
    cb = "mcg"
  else:
    cb = "3inst"
  # EXL3 trellis shape: [in_tiles, out_tiles, tile_words] where tile is 16x16=256 weights -> bpw = tile_words / 16
  bpw = float(tr.shape[-1]) / 16.0 if len(tr.shape) == 3 else 0.0
  in_f = int(suh.shape[0])
  out_f = int(svh.shape[0])
  return Exl3LinearSpec(
    internal_name=internal_name,
    hf_prefix=hf_prefix,
    trellis=tr,
    suh=suh,
    svh=svh,
    codebook=cb,
    bpw=bpw,
    in_features=in_f,
    out_features=out_f,
  )


def map_qwen4_exl3_tensors(store: Exl3SafetensorsStore) -> Qwen4Exl3ModelSpec:
  """Map all Qwen4-35B-A3B EXL3 safetensors entries to clean internal descriptors, skipping vision & mtp."""
  entries = store.entries
  text_cfg = store.config.get("text_config", store.config)
  layer_types = text_cfg.get("layer_types", [])
  n_layers_cfg = int(text_cfg.get("num_hidden_layers", 40))
  n_experts_cfg = int(text_cfg.get("num_experts", 256))

  layers: dict[int, LayerExl3Spec] = {}
  consumed: set[str] = set()
  skipped_vis_n = skipped_vis_b = 0
  skipped_mtp_n = skipped_mtp_b = 0

  # Pass 1: filter vision & mtp
  for k, e in entries.items():
    if "visual" in k:
      skipped_vis_n += 1
      skipped_vis_b += e.nbytes
      consumed.add(k)
    elif k.startswith("mtp.") or ".mtp." in k:
      skipped_mtp_n += 1
      skipped_mtp_b += e.nbytes
      consumed.add(k)

  # Pass 2: top-level embed_tokens, lm_head, output_hc
  embed_trellis = entries.get("model.language_model.embed_tokens.trellis")
  embed_signs = entries.get("model.language_model.embed_tokens.signs")
  for k in ("model.language_model.embed_tokens.trellis", "model.language_model.embed_tokens.signs"):
    if k in entries:
      consumed.add(k)

  lm_head: Exl3LinearSpec | None = None
  if "lm_head.trellis" in entries:
    lm_head = _build_exl3_linear("output", "lm_head", entries)
    for sfx in ("trellis", "suh", "svh", "mul1", "mcg"):
      consumed.add(f"lm_head.{sfx}")

  output_hc: HcSiteSpec | None = None
  ohc_pfx = "model.language_model.hyper_connection_mixer"
  if f"{ohc_pfx}.hc_norm.weight" in entries:
    output_hc = HcSiteSpec(
      site_name="output_hc",
      hc_norm=entries[f"{ohc_pfx}.hc_norm.weight"],
      down=entries[f"{ohc_pfx}.input_mix_weight_down.weight"],
      up=entries[f"{ohc_pfx}.input_mix_weight_up.weight"],
      inject=entries.get(f"{ohc_pfx}.block_inject_weight.weight"),
    )
    for sub in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight", "block_inject_weight.weight"):
      consumed.add(f"{ohc_pfx}.{sub}")

  # Pass 3: discover all layer indices & map per-layer tensors
  layer_ids: set[int] = set()
  expert_prefixes: dict[tuple[int, int, str], str] = {}
  linear_prefixes: dict[tuple[int, str], str] = {}

  for k, e in entries.items():
    if k in consumed:
      continue
    m = _LAYER_RE.match(k)
    if not m:
      continue
    li = int(m.group(1))
    rest = m.group(2)
    layer_ids.add(li)
    em = _EXPERT_RE.match(rest)
    if em:
      eid = int(em.group(1))
      proj = em.group(2)
      if em.group(3) == "trellis":
        expert_prefixes[(li, eid, proj)] = f"model.language_model.layers.{li}.mlp.experts.{eid}.{proj}"
      consumed.add(k)
      continue
    for hf_sub, iname in _LINEAR_RENAME.items():
      if rest.startswith(hf_sub + "."):
        if rest == hf_sub + ".trellis":
          linear_prefixes[(li, iname)] = f"model.language_model.layers.{li}.{hf_sub}"
        consumed.add(k)
        break

  for li in sorted(layer_ids):
    ltype = layer_types[li] if li < len(layer_types) else ("full_attention" if li % 4 == 3 else "linear_attention")
    lspec = LayerExl3Spec(layer_idx=li, layer_type=ltype)
    lpfx = f"model.language_model.layers.{li}"
    for hf_site, sname in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
      spfx = f"{lpfx}.{hf_site}"
      if f"{spfx}.hc_norm.weight" in entries:
        site = HcSiteSpec(
          site_name=sname,
          hc_norm=entries[f"{spfx}.hc_norm.weight"],
          down=entries[f"{spfx}.input_mix_weight_down.weight"],
          up=entries[f"{spfx}.input_mix_weight_up.weight"],
          inject=entries.get(f"{spfx}.block_inject_weight.weight"),
        )
        setattr(lspec, sname, site)
        for sub in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight", "block_inject_weight.weight"):
          consumed.add(f"{spfx}.{sub}")
    for hf_sub, iname in _DENSE_RENAME.items():
      fk = f"{lpfx}.{hf_sub}"
      if fk in entries:
        lspec.dense_tensors[iname] = entries[fk]
        consumed.add(fk)
    layers[li] = lspec

  for (li, iname), hf_pfx in sorted(linear_prefixes.items()):
    layers[li].exl3_linears[iname] = _build_exl3_linear(f"blk.{li}.{iname}", hf_pfx, entries)

  proj_short = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
  for (li, eid, proj), hf_pfx in sorted(expert_prefixes.items()):
    ps = proj_short[proj]
    layers[li].experts.setdefault(eid, {})[ps] = _build_exl3_linear(f"blk.{li}.ffn_{ps}_exps.{eid}", hf_pfx, entries)

  unmapped = sorted(k for k in entries if k not in consumed)
  ngram_path = store.model_dir / "ngram_embedding.safetensors"
  if not ngram_path.is_file():
    ngram_path = None

  return Qwen4Exl3ModelSpec(
    model_dir=store.model_dir,
    n_layers=n_layers_cfg,
    n_experts=n_experts_cfg,
    embed_trellis=embed_trellis,
    embed_signs=embed_signs,
    lm_head=lm_head,
    output_hc=output_hc,
    layers=layers,
    ngram_path=ngram_path,
    skipped_visual_count=skipped_vis_n,
    skipped_visual_bytes=skipped_vis_b,
    skipped_mtp_count=skipped_mtp_n,
    skipped_mtp_bytes=skipped_mtp_b,
    unmapped_keys=unmapped,
  )


# ---------------------------------------------------------------------------
# On-Load `hc_dense` F16 -> GGML Q8_0 Packer (654 -> 347 MiB, Pad 260 -> 272!)
# ---------------------------------------------------------------------------
def _round_half_away_i8(v: float) -> int:
  q = int(v + 0.5) if v >= 0.0 else int(v - 0.5)
  if q > 127:
    return 127
  if q < -127:
    return -127
  return q


def pack_f16_to_q8_0(f16_bytes: bytes | memoryview, rows: int, cols: int) -> bytes:
  """Pack row-major FP16 `[rows, cols]` (`cols % 32 == 0`) into exact GGML `Q8_0` (`34B / 32` elems).

  Uses symmetric round-half-away-from-zero (`q = clamp(round_away(x / d), -127, 127)`, `d = f16(amax / 127.0)`)
  matching our Rust `exl3::pack_f16_to_q8_0` 100% byte-for-byte.
  """
  assert cols % Q8_0_BLOCK_SIZE == 0, f"Q8_0 requires cols % 32 == 0, got {cols}"
  numel = rows * cols
  assert len(f16_bytes) == numel * 2, f"expected {numel * 2} F16 bytes, got {len(f16_bytes)}"
  n_blocks = numel // Q8_0_BLOCK_SIZE
  out = bytearray(n_blocks * Q8_0_BLOCK_BYTES)
  vals = struct.unpack(f"<{numel}e", f16_bytes)
  pack_block = struct.Struct("<e32b").pack_into

  for b in range(n_blocks):
    base = b * 32
    amax = 0.0
    for j in range(base, base + 32):
      av = vals[j]
      if av < 0.0:
        av = -av
      if av > amax:
        amax = av
    if amax == 0.0:
      # Block already zeroed in bytearray
      continue
    d = struct.unpack("<e", struct.pack("<e", amax / 127.0))[0]
    if d == 0.0:
      continue
    inv_d = 1.0 / d
    qs = [0] * 32
    for i in range(32):
      v = vals[base + i] * inv_d
      q = int(v + 0.5) if v >= 0.0 else int(v - 0.5)
      if q > 127:
        q = 127
      elif q < -127:
        q = -127
      qs[i] = q
    pack_block(out, b * Q8_0_BLOCK_BYTES, d, *qs)
  return bytes(out)


def pack_hc_down_inject_q8_0(
  down_f16_bytes: bytes | memoryview,
  inject_f16_bytes: bytes | memoryview,
  *,
  in_features: int = 8192,
  low_rank: int = 256,
  hc_count: int = 4,
  pad_rows: int = 272,
) -> bytes:
  """Concat `input_mix_weight_down [256, 8192]` + `block_inject_weight [4, 8192]` -> `[260, 8192]`,
  pack to exact GGML `Q8_0`, and zero-pad to `[272, 8192]` (`+12` rows for RDNA3 WMMA `N % 16 == 0`)!
  """
  actual_rows = low_rank + hc_count
  assert pad_rows >= actual_rows and in_features % Q8_0_BLOCK_SIZE == 0
  assert len(down_f16_bytes) == low_rank * in_features * 2
  assert len(inject_f16_bytes) == hc_count * in_features * 2
  q_down = pack_f16_to_q8_0(down_f16_bytes, low_rank, in_features)
  q_inj = pack_f16_to_q8_0(inject_f16_bytes, hc_count, in_features)
  row_bytes = (in_features // Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES
  pad_bytes = (pad_rows - actual_rows) * row_bytes
  return q_down + q_inj + (b"\x00" * pad_bytes)


def pack_hc_up_q8_0(
  up_f16_bytes: bytes | memoryview,
  *,
  out_features: int = 8192,
  low_rank: int = 256,
) -> bytes:
  """Pack `input_mix_weight_up [8192, 256]` F16 -> exact GGML `Q8_0` (`2,228,224 B`)."""
  return pack_f16_to_q8_0(up_f16_bytes, out_features, low_rank)


def dequant_q8_0(q8_bytes: bytes | memoryview, numel: int) -> list[float]:
  """Exact GGML `Q8_0` CPU dequantizer for verification."""
  assert numel % Q8_0_BLOCK_SIZE == 0
  n_blocks = numel // Q8_0_BLOCK_SIZE
  assert len(q8_bytes) == n_blocks * Q8_0_BLOCK_BYTES
  out = [0.0] * numel
  unpack_block = struct.Struct("<e32b").unpack_from
  for b in range(n_blocks):
    vals = unpack_block(q8_bytes, b * Q8_0_BLOCK_BYTES)
    d = vals[0]
    base = b * 32
    for i in range(32):
      out[base + i] = d * vals[1 + i]
  return out


# ---------------------------------------------------------------------------
# Bit-Exact CPU Reference Decoder: `embed_tokens.trellis` (K=6 mul1 + WHT_256 + signs)
# ---------------------------------------------------------------------------
class Exl3TokenEmbedTable:
  """Bit-exact CPU lookup for EXL3 `embed_tokens.trellis` (`K=6`, 8 rings x 256-dim = 2048-dim)."""

  def __init__(
    self,
    store: Exl3SafetensorsStore,
    key: str = "model.language_model.embed_tokens",
  ):
    self.store = store
    self.key = key
    self.trellis_entry = store.get_entry(f"{key}.trellis")
    self.signs_entry = store.get_entry(f"{key}.signs")
    assert len(self.trellis_entry.shape) == 2, f"expected 2D trellis, got {self.trellis_entry.shape}"
    assert len(self.signs_entry.shape) == 2, f"expected 2D signs, got {self.signs_entry.shape}"
    self.vocab_size = self.trellis_entry.shape[0]
    self.row_words = self.trellis_entry.shape[1]
    self.groups = self.signs_entry.shape[0]
    self.group_dim = self.signs_entry.shape[1]
    self.hidden_size = self.groups * self.group_dim
    assert self.row_words % self.groups == 0
    self.ring_words = self.row_words // self.groups
    self.ring_bytes = self.ring_words * 2
    self.row_bytes = self.row_words * 2
    assert ((self.ring_words - 1) * 16) % self.group_dim == 0
    self.k_bits = ((self.ring_words - 1) * 16) // self.group_dim
    assert 1 <= self.k_bits <= 8

    signs_flat = store.read_f16_as_f32_list(f"{key}.signs")
    self.signs: list[list[float]] = [
      signs_flat[g * self.group_dim : (g + 1) * self.group_dim] for g in range(self.groups)
    ]

  def decode_token(self, token_id: int, *, f16_out: bool = False) -> list[float]:
    """Decode one token ID -> `[hidden_size]` (2048) FP32 embedding vector."""
    if not (0 <= token_id < self.vocab_size):
      raise IndexError(f"token_id {token_id} out of range [0, {self.vocab_size})")
    raw_row = self.store.pread_slice(f"{self.key}.trellis", token_id * self.row_bytes, self.row_bytes)
    out: list[float] = []
    for g in range(self.groups):
      ring = raw_row[g * self.ring_bytes : (g + 1) * self.ring_bytes]
      out.extend(
        decode_ring_row(ring, self.k_bits, self.group_dim, signs=self.signs[g], f16_out=f16_out)
      )
    return out


# ---------------------------------------------------------------------------
# Bit-Exact CPU Reference Decoder: `ngram_embedding.safetensors` (K=8 mul1, 128 shards)
# ---------------------------------------------------------------------------
class Exl3NgramTable:
  """Bit-exact CPU/NVMe reader for `ngram_embedding.safetensors` (`exl3_ngram_trellis`, K=8, 128 shards)."""

  def __init__(self, path: str | Path):
    self.path = Path(path)
    data_base, hdr, meta = parse_safetensors_header(self.path)
    self.metadata = meta
    self._fd = os.open(self.path, os.O_RDONLY)

    # Locate common prefix (e.g. "model.language_model.layers.1.ple.ple_embedding.ngram_embedding")
    bias_key = next(k for k in hdr if k.endswith(".head_bias"))
    self.key = bias_key[: -len(".head_bias")]

    def _read_tensor(sub: str) -> tuple[dict[str, Any], bytes]:
      info = hdr[f"{self.key}.{sub}"]
      o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
      raw = os.pread(self._fd, o1 - o0, data_base + o0)
      return info, raw

    bias_info, bias_raw = _read_tensor("head_bias")
    off_info, off_raw = _read_tensor("head_offsets")
    sz_info, sz_raw = _read_tensor("head_vocab_sizes")
    mul_info, mul_raw = _read_tensor("layer_multipliers")

    self.num_heads = int(bias_info["shape"][0])
    self.head_dim = int(bias_info["shape"][1])
    self.ple_embed_dim = self.num_heads * self.head_dim
    bias_flat = struct.unpack(f"<{self.num_heads * self.head_dim}e", bias_raw)
    self.head_bias: list[list[float]] = [
      list(bias_flat[h * self.head_dim : (h + 1) * self.head_dim]) for h in range(self.num_heads)
    ]
    self.head_offsets: list[int] = list(struct.unpack(f"<{off_info['shape'][0]}q", off_raw))
    self.head_vocab_sizes: list[int] = list(struct.unpack(f"<{sz_info['shape'][0]}q", sz_raw))
    self.layer_multipliers: list[int] = list(struct.unpack(f"<{mul_info['shape'][0]}q", mul_raw))
    self.ngram_size = len(self.layer_multipliers)
    self.heads_per_ngram = self.num_heads // (self.ngram_size - 1)

    # Discover all shards sorted by shard index
    shard_re = re.compile(rf"^{re.escape(self.key)}\.shard_(\d+)\.trellis$")
    shards_tmp: list[tuple[int, int, int, int]] = []  # (idx, abs_off, n_rows, row_words)
    for k, info in hdr.items():
      m = shard_re.match(k)
      if m:
        sidx = int(m.group(1))
        o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        n_rows, row_words = int(info["shape"][0]), int(info["shape"][1])
        assert (o1 - o0) == n_rows * row_words * 2
        shards_tmp.append((sidx, data_base + o0, n_rows, row_words))
    if not shards_tmp and f"{self.key}.trellis" in hdr:
      info = hdr[f"{self.key}.trellis"]
      o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
      n_rows, row_words = int(info["shape"][0]), int(info["shape"][1])
      shards_tmp.append((0, data_base + o0, n_rows, row_words))
    shards_tmp.sort(key=lambda t: t[0])
    assert shards_tmp, f"No trellis shards found in {self.path}"

    self.row_words = shards_tmp[0][3]
    self.row_bytes = self.row_words * 2
    self.k_bits = ((self.row_words - 1) * 16) // self.head_dim
    assert self.row_words == words_per_ring(self.k_bits, self.head_dim)

    self.shard_abs_offsets: list[int] = []
    self.shard_row_starts: list[int] = []
    self.shard_row_counts: list[int] = []
    cur_row = 0
    for _, abs_off, n_rows, rw in shards_tmp:
      assert rw == self.row_words
      self.shard_abs_offsets.append(abs_off)
      self.shard_row_starts.append(cur_row)
      self.shard_row_counts.append(n_rows)
      cur_row += n_rows
    self.total_rows = cur_row
    self.uniform_shard_rows: int | None = (
      self.shard_row_counts[0]
      if all(c == self.shard_row_counts[0] for c in self.shard_row_counts[:-1])
      else None
    )

  def _locate_row_file_offset(self, row_id: int) -> int:
    if not (0 <= row_id < self.total_rows):
      raise IndexError(f"ngram row_id {row_id} out of range [0, {self.total_rows})")
    if self.uniform_shard_rows is not None:
      sidx = row_id // self.uniform_shard_rows
      if sidx >= len(self.shard_abs_offsets):
        sidx = len(self.shard_abs_offsets) - 1
      local_r = row_id - self.shard_row_starts[sidx]
      return self.shard_abs_offsets[sidx] + local_r * self.row_bytes
    # Binary search fallback for arbitrary shard sizes
    lo, hi = 0, len(self.shard_row_starts) - 1
    while lo < hi:
      mid = (lo + hi + 1) // 2
      if self.shard_row_starts[mid] <= row_id:
        lo = mid
      else:
        hi = mid - 1
    return self.shard_abs_offsets[lo] + (row_id - self.shard_row_starts[lo]) * self.row_bytes

  def head_for_row(self, row_id: int) -> int:
    h = 0
    for i, off in enumerate(self.head_offsets):
      if row_id >= off:
        h = i
      else:
        break
    return h

  def compute_ngram_ids(
    self,
    tokens: Sequence[int],
    start_pos: int = 0,
    n_toks: int | None = None,
    *,
    eos_token_id: int = 248044,
    cut_at_pad: bool = True,
  ) -> list[list[int]]:
    """Exact Qwen4 n-gram hashing matching `exllamav3/modules/ngram_embedding.py` & `qwen4-rs/src/ple.rs`.

    Returns `n_toks` lists of `num_heads` (16) global table row IDs.
    """
    if n_toks is None:
      n_toks = len(tokens) - start_pos
    n = self.ngram_size
    muls = self.layer_multipliers
    sizes = self.head_vocab_sizes
    offs = self.head_offsets
    hpn = self.heads_per_ngram
    out: list[list[int]] = []
    for p in range(start_pos, start_pos + n_toks):
      ctx = [0] * n
      for s in range(n):
        if p < s or (cut_at_pad and s > 0 and eos_token_id in tokens[p - s : p]):
          ctx[s] = eos_token_id
        else:
          ctx[s] = int(tokens[p - s])
      row_ids: list[int] = []
      mixed = ctx[0] * muls[0]
      for ngram in range(2, n + 1):
        mixed ^= ctx[ngram - 1] * muls[ngram - 1]
        lo = (ngram - 2) * hpn
        for h in range(lo, lo + hpn):
          row_ids.append((mixed % sizes[h]) + offs[h])
      out.append(row_ids)
    return out

  def decode_row(self, row_id: int, head_idx: int | None = None, *, f16_out: bool = False) -> list[float]:
    """Decode one `head_dim` (128) row from `ngram_embedding.safetensors` via `os.pread`."""
    off = self._locate_row_file_offset(row_id)
    raw = os.pread(self._fd, self.row_bytes, off)
    if len(raw) != self.row_bytes:
      raise IOError(f"short pread on ngram row {row_id}: {len(raw)} < {self.row_bytes}")
    h = self.head_for_row(row_id) if head_idx is None else head_idx
    return decode_ring_row(raw, self.k_bits, self.head_dim, bias=self.head_bias[h], f16_out=f16_out)

  def lookup_token_ple(
    self,
    tokens: Sequence[int],
    pos: int,
    *,
    eos_token_id: int = 248044,
    cut_at_pad: bool = True,
    f16_out: bool = False,
  ) -> list[float]:
    """Compute exact `[ple_embed_dim]` (2048) PLE embedding for `tokens[pos]`."""
    row_ids = self.compute_ngram_ids(tokens, pos, 1, eos_token_id=eos_token_id, cut_at_pad=cut_at_pad)[0]
    out: list[float] = []
    for h, rid in enumerate(row_ids):
      out.extend(self.decode_row(rid, head_idx=h, f16_out=f16_out))
    return out

  def close(self) -> None:
    if self._fd >= 0:
      try:
        os.close(self._fd)
      except OSError:
        pass
      self._fd = -1

  def __enter__(self) -> "Exl3NgramTable":
    return self

  def __exit__(self, *exc: Any) -> None:
    self.close()


# ---------------------------------------------------------------------------
# Synthetic Safetensors Fixture Writer (for Python + Rust cross-language tests!)
# ---------------------------------------------------------------------------
def write_safetensors_file(path: str | Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]], metadata: dict[str, str] | None = None) -> None:
  hdr: dict[str, Any] = {}
  if metadata:
    hdr["__metadata__"] = dict(metadata)
  cur = 0
  payloads: list[bytes] = []
  for name, (dtype, shape, raw) in tensors.items():
    hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cur, cur + len(raw)]}
    payloads.append(raw)
    cur += len(raw)
  hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(hdr_bytes)))
    f.write(hdr_bytes)
    for raw in payloads:
      f.write(raw)


def _self_test() -> None:
  import random

  rng = random.Random(20261206)
  lut = mul1_codebook_lut()
  assert len(lut) == 65536
  # Spot-check known mul1 formula for s=0, 1, 12345, 65535
  k_inv = f16_bits_to_f32(MUL1_K_INV_F16_BITS)
  k_bias = f16_bits_to_f32(MUL1_K_BIAS_F16_BITS)
  for s in (0, 1, 42, 12345, 65535):
    prod = (s * MUL1_CONST) & 0xFFFFFFFF
    bs = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    exp = f32_to_f16_rn((1024.0 + bs) * k_inv + k_bias)
    assert lut[s] == exp, f"lut[{s}] mismatch: {lut[s]} != {exp}"

  # 1. WHT_256 involution check: WHT(WHT(x)) == x!
  vec = [rng.gauss(0.0, 1.0) for _ in range(256)]
  v2 = list(vec)
  wht_inplace(v2)
  wht_inplace(v2)
  wht_err = max(abs(a - b) for a, b in zip(vec, v2))
  assert wht_err < 1e-6, f"WHT involution failed: {wht_err}"

  # 2. Ring pack/unpack roundtrip for K=6 (dim=256) and K=8 (dim=128)
  for k_bits, dim in ((6, 256), (8, 128)):
    syms = [rng.randrange(1 << k_bits) for _ in range(dim)]
    n_stack = (15 + k_bits) // k_bits
    exp_states = [
      sum(syms[(i - j) % dim] << (j * k_bits) for j in range(n_stack)) & 0xFFFF
      for i in range(dim)
    ]
    raw = pack_ring_row(exp_states, 0.375, k_bits)
    got_states, got_scale = unpack_ring_states(raw, k_bits, dim)
    assert got_states == exp_states, f"K={k_bits} ring roundtrip failed"
    assert got_scale == 0.375

  # 3. hc_dense F16 -> Q8_0 packing + 260 -> 272 zero padding
  down_vals = [f32_to_f16_rn(rng.gauss(0.0, 0.5)) for _ in range(256 * 64)]
  inj_vals = [f32_to_f16_rn(rng.gauss(0.0, 0.5)) for _ in range(4 * 64)]
  down_b = struct.pack(f"<{len(down_vals)}e", *down_vals)
  inj_b = struct.pack(f"<{len(inj_vals)}e", *inj_vals)
  packed_q8 = pack_hc_down_inject_q8_0(down_b, inj_b, in_features=64, low_rank=256, hc_count=4, pad_rows=272)
  assert len(packed_q8) == 272 * 2 * 34
  deq = dequant_q8_0(packed_q8, 272 * 64)
  ref = down_vals + inj_vals + [0.0] * (12 * 64)
  dot = sum(a * b for a, b in zip(ref, deq))
  cos = dot / (math.sqrt(sum(a * a for a in ref)) * math.sqrt(sum(b * b for b in deq)))
  assert all(v == 0.0 for v in deq[260 * 64 :]), "padding tail not zero!"
  assert cos > 0.99995, f"Q8_0 cosine sim too low: {cos}"

  # 4. Mini multi-shard EXL3 store + embed_tokens + ngram_embedding end-to-end
  with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    # Write embed_tokens (vocab=8, K=6, 8 groups x 256) + signs + dummy visual/mtp to skip
    emb_rows = b"".join(
      b"".join(pack_ring_row([rng.randrange(65536) for _ in range(256)], 0.25 + 0.01 * g, 6) for g in range(8))
      for _ in range(8)
    )
    signs_vals = [1.0 if rng.random() > 0.5 else -1.0 for _ in range(8 * 256)]
    signs_b = struct.pack(f"<{len(signs_vals)}e", *signs_vals)
    write_safetensors_file(
      td_p / "model-00001-of-00001.safetensors",
      {
        "model.language_model.embed_tokens.trellis": ("I16", (8, 776), emb_rows),
        "model.language_model.embed_tokens.signs": ("F16", (8, 256), signs_b),
        "model.visual.dummy.weight": ("F16", (4, 4), b"\x00" * 32),
        "mtp.dummy.weight": ("F16", (4, 4), b"\x00" * 32),
      },
    )
    # Write 2-shard ngram_embedding.safetensors (16 heads x 16 rows/head = 256 rows -> 2 shards of 128 rows)
    pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    head_bias_vals = [f32_to_f16_rn(rng.gauss(0.0, 0.1)) for _ in range(16 * 128)]
    head_vocab_sizes = [16] * 16
    head_offsets = [16 * h for h in range(16)]
    muls = [1, 1000003, 1000033]
    shard0 = b"".join(pack_ring_row([rng.randrange(65536) for _ in range(128)], 0.125, 8) for _ in range(128))
    shard1 = b"".join(pack_ring_row([rng.randrange(65536) for _ in range(128)], 0.125, 8) for _ in range(128))
    write_safetensors_file(
      td_p / "ngram_embedding.safetensors",
      {
        f"{pfx}.head_bias": ("F16", (16, 128), struct.pack(f"<{16 * 128}e", *head_bias_vals)),
        f"{pfx}.head_offsets": ("I64", (16,), struct.pack("<16q", *head_offsets)),
        f"{pfx}.head_vocab_sizes": ("I64", (16,), struct.pack("<16q", *head_vocab_sizes)),
        f"{pfx}.layer_multipliers": ("I64", (3,), struct.pack("<3q", *muls)),
        f"{pfx}.shard_0.trellis": ("I16", (128, 65), shard0),
        f"{pfx}.shard_1.trellis": ("I16", (128, 65), shard1),
      },
      metadata={"format": "exl3_ngram_trellis", "version": "1", "K": "8", "codebook": "mul1", "row_dim": "128"},
    )
    with Exl3SafetensorsStore(td_p) as st:
      spec = map_qwen4_exl3_tensors(st)
      assert spec.skipped_visual_count == 1 and spec.skipped_mtp_count == 1
      assert len(spec.unmapped_keys) == 0, f"unmapped: {spec.unmapped_keys}"
      emb_tbl = Exl3TokenEmbedTable(st)
      v_tok = emb_tbl.decode_token(3)
      assert len(v_tok) == 2048 and all(math.isfinite(x) for x in v_tok)
    with Exl3NgramTable(td_p / "ngram_embedding.safetensors") as ng:
      ids = ng.compute_ngram_ids([10, 20, 30, 40], 0, 4)
      assert len(ids) == 4 and len(ids[0]) == 16
      ple_v = ng.lookup_token_ple([10, 20, 30, 40], 2)
      assert len(ple_v) == 2048 and all(math.isfinite(x) for x in ple_v)

  print(f"exl3_safetensors.py --self-test PASS! (WHT_err={wht_err:.2e}, Q8_0_cos={cos:.6f})")


def main() -> None:
  ap = argparse.ArgumentParser(description="EXL3 safetensors reader & CPU reference decoder for Qwen4-35B-A3B")
  ap.add_argument("--self-test", action="store_true", help="Run pure-CPU unit self-test")
  ap.add_argument("--inspect", type=str, default=None, help="Inspect an EXL3 model directory")
  args = ap.parse_args()
  if args.self_test:
    _self_test()
  if args.inspect:
    with Exl3SafetensorsStore(args.inspect) as st:
      spec = map_qwen4_exl3_tensors(st)
      print(json.dumps(spec.summary(), indent=2))
      if spec.unmapped_keys:
        print("Unmapped keys (first 20):", spec.unmapped_keys[:20])


if __name__ == "__main__":
  main()
