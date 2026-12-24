#!/usr/bin/env python3
"""Pure NumPy/Python 2-bit Engram (CP2) subsystem for DeepSeek-V4.1-Flash-1214.

Implements (with ZERO PyTorch or SymPy runtime dependency):
  1. Exact compressed token map builder (`build_compressed_token_map`) matching
     `ref/inference/engram.py` + compact binary `save_token_map` / `load_token_map`.
  2. Exact `EngramLayout` & `NgramHashState` (deterministic 64-bit Miller-Rabin
     primes, odd int64 multipliers from `np.random.default_rng(10007 * layer_id)`,
     rolling XOR + prime bucket mod + offsets + DEAD/image token masking).
  3. Streaming shard-by-shard packer (`pack_engram_cp2`) converting raw HF CP2
     shards (`engram-cp2-L{1,14}-00..15-of-16.safetensors` + `cp2_tlut.safetensors`)
     into contiguous 66-bytes/row flat binary files (`engram_L1.cp2`, `engram_L14.cp2`,
     `cp2_tlut.bin`, `engram_cp2_meta.json`) with < 64 MiB peak RAM and optional
     verified raw-shard deletion (`--delete-raw`).
  4. Zero-RAM-bloat `CP2EngramReader` using `os.pread` (no mmap bloat) + vectorized
     loop-free NumPy QTIP HYB trellis decoder bit-exact against `ref/cp2/cp2.py`.

Row layout in `engram_L{1,14}.cp2` (`66` bytes per row, contiguous):
  - bytes [0..64):  32 x uint16 little-endian trellis codes (MSB-first QTIP pack_trellis)
  - bytes [64..66): 1 x uint16 little-endian bfloat16 norm-restoring row scale

`cp2_tlut.bin` layout (`4096` bytes):
  - float32[512, 2] little-endian k-means Gaussian codebook (rescaled to std 0.9682458365518543)

`engram_token_map.bin` layout (`24 + 4 * vocab_size` bytes):
  - 24-byte header `<8s4I`: magic `b"ENGRTMAP"`, version=1, vocab_size,
    compressed_vocab_size, pad_id
  - int32[vocab_size] little-endian lookup table
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# CP2 Trellis & DeepSeek-V4.1-Flash-1214 Engram Constants
# ---------------------------------------------------------------------------
CP2_L = 16
CP2_K = 2
CP2_V = 2
CP2_Q = 9
CP2_KV = CP2_K * CP2_V                  # 4 bits shifted per trellis step
CP2_D = 256                             # embedding dim per head
CP2_T = CP2_D // CP2_V                  # 128 trellis steps per row
CP2_NS = 1 << CP2_L                     # 65536 states

CP2_CODE_WORDS = (CP2_T * CP2_KV) // 16  # 32 uint16 words = 512 bits
CP2_CODE_BYTES = CP2_CODE_WORDS * 2      # 64 bytes
CP2_SCALE_BYTES = 2                      # 1 bfloat16 = 2 bytes
CP2_ROW_BYTES = CP2_CODE_BYTES + CP2_SCALE_BYTES  # 66 bytes per row

TLUT_ROWS = 1 << CP2_Q                   # 512
TLUT_SHAPE = (TLUT_ROWS, CP2_V)          # (512, 2)
TLUT_BYTES = TLUT_ROWS * CP2_V * 4       # 4096 bytes (float32)
TLUT_STD = 0.9682458365518543

DEFAULT_LAYER_IDS: tuple[int, ...] = (1, 14)
DEFAULT_ENGRAM_VOCAB_SIZE = 16_000_000
DEFAULT_MAX_NGRAM_SIZE = 4
DEFAULT_N_HEADS = 8
DEFAULT_HEAD_DIM = 256
DEFAULT_PAD_ID = 2
DEFAULT_COMPRESSED_VOCAB_SIZE = 99_092
DEFAULT_NUM_EMBEDDINGS: tuple[int, ...] = (384_006_168, 384_016_682)

TOKEN_MAP_MAGIC = b"ENGRTMAP"
TOKEN_MAP_VERSION = 1
TOKEN_MAP_HEADER_FMT = "<8s4I"
TOKEN_MAP_HEADER_BYTES = struct.calcsize(TOKEN_MAP_HEADER_FMT)  # 24 bytes

CP2_META_VERSION = 1

_UNPACK_SHIFTS = np.array([16, 12, 8, 4], dtype=np.uint32)


# ---------------------------------------------------------------------------
# Deterministic 64-bit Primality (no sympy needed at runtime)
# ---------------------------------------------------------------------------
_MR_SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_prime(n: int) -> bool:
  """Deterministic primality test exact for all 64-bit integers (n < 3.31e24)."""
  if n < 2:
    return False
  for p in _MR_SMALL_PRIMES:
    if n == p:
      return True
    if n % p == 0:
      return False
  # Write n - 1 = d * 2^s with d odd
  d = n - 1
  s = 0
  while (d & 1) == 0:
    d >>= 1
    s += 1
  for a in _MR_SMALL_PRIMES:
    if a >= n:
      continue
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
      continue
    for _ in range(s - 1):
      x = (x * x) % n
      if x == n - 1:
        break
    else:
      return False
  return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
  """Smallest prime strictly above `start` that is not in `seen_primes`."""
  candidate = start + 1
  while candidate in seen_primes or not is_prime(candidate):
    candidate += 1
  return candidate


# ---------------------------------------------------------------------------
# Compressed Token Map (exact match to ref/inference/engram.py)
# ---------------------------------------------------------------------------
def build_compressed_token_map(
    tokenizer_or_path: str | os.PathLike[str] | Any,
    *,
    vocab_size: int | None = None,
    expected_compressed_vocab_size: int | None = None,
) -> tuple[np.ndarray, int]:
  """Build compressed token ID lookup matching `ref/inference/engram.py` exactly.

  Accepts:
    - a path (`str` / `Path`) to `tokenizer.json` (loaded via `tokenizers.Tokenizer.from_file`),
    - a `tokenizers.Tokenizer` instance directly, or
    - a HuggingFace `PreTrainedTokenizerFast` (using `.backend_tokenizer`).

  Returns `(token_map_int32, compressed_vocab_size)`.
  """
  from tokenizers import Regex, Tokenizer, normalizers

  if isinstance(tokenizer_or_path, (str, os.PathLike)):
    backend = Tokenizer.from_file(os.fspath(tokenizer_or_path))
    n_tokens = vocab_size if vocab_size is not None else backend.get_vocab_size(with_added_tokens=True)
  elif hasattr(tokenizer_or_path, "backend_tokenizer"):
    backend = tokenizer_or_path.backend_tokenizer
    n_tokens = vocab_size if vocab_size is not None else len(tokenizer_or_path)
  else:
    backend = tokenizer_or_path
    n_tokens = vocab_size if vocab_size is not None else backend.get_vocab_size(with_added_tokens=True)

  sentinel = "\ue000"
  normalizer = normalizers.Sequence(
      [
          normalizers.NFKC(),
          normalizers.NFD(),
          normalizers.StripAccents(),
          normalizers.Lowercase(),
          normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
          normalizers.Replace(Regex(r"^ $"), sentinel),
          normalizers.Strip(),
          normalizers.Replace(sentinel, " "),
      ]
  )

  key_to_new: dict[str, int] = {}
  lookup = np.empty(n_tokens, dtype=np.int32)
  for token_id in range(n_tokens):
    text = backend.decode([token_id], skip_special_tokens=False)
    if "\ufffd" in text:
      key = backend.id_to_token(token_id)
    else:
      normalized = normalizer.normalize_str(text)
      key = normalized if normalized else text

    new_id = key_to_new.get(key)
    if new_id is None:
      new_id = len(key_to_new)
      key_to_new[key] = new_id
    lookup[token_id] = new_id

  compressed_vocab_size = len(key_to_new)
  if expected_compressed_vocab_size is not None and compressed_vocab_size != expected_compressed_vocab_size:
    raise ValueError(
        f"Compressed vocab size mismatch: got {compressed_vocab_size}, "
        f"expected {expected_compressed_vocab_size}"
    )
  return lookup, compressed_vocab_size


def save_token_map(
    path: str | os.PathLike[str],
    token_map: np.ndarray | list[int],
    compressed_vocab_size: int | None = None,
    *,
    pad_id: int = DEFAULT_PAD_ID,
) -> Path:
  """Save compressed token map to a compact binary (`ENGRTMAP`), `.npy`, or `.json` file."""
  out_path = Path(path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  arr = np.ascontiguousarray(token_map, dtype=np.int32)
  if arr.ndim != 1:
    raise ValueError(f"token_map must be 1D, got shape {arr.shape}")
  comp_vocab = int(compressed_vocab_size) if compressed_vocab_size is not None else int(arr.max()) + 1

  tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
  if out_path.suffix == ".json":
    payload = {
        "version": TOKEN_MAP_VERSION,
        "vocab_size": int(arr.shape[0]),
        "compressed_vocab_size": comp_vocab,
        "pad_id": int(pad_id),
        "token_map": arr.tolist(),
    }
    with open(tmp, "w", encoding="utf-8") as f:
      json.dump(payload, f)
      f.flush()
      os.fsync(f.fileno())
    os.replace(tmp, out_path)
  elif out_path.suffix == ".npy":
    with open(tmp, "wb") as f:
      np.save(f, arr)
      f.flush()
      os.fsync(f.fileno())
    os.replace(tmp, out_path)
  else:
    hdr = struct.pack(
        TOKEN_MAP_HEADER_FMT,
        TOKEN_MAP_MAGIC,
        TOKEN_MAP_VERSION,
        int(arr.shape[0]),
        comp_vocab,
        int(pad_id),
    )
    raw = arr.astype("<i4", copy=False).tobytes()
    with open(tmp, "wb") as f:
      f.write(hdr)
      f.write(raw)
      f.flush()
      os.fsync(f.fileno())
    os.replace(tmp, out_path)
  return out_path


def load_token_map(path: str | os.PathLike[str]) -> tuple[np.ndarray, int]:
  """Load compressed token map saved by `save_token_map`. Returns `(token_map_int32, compressed_vocab_size)`."""
  in_path = Path(path)
  if in_path.suffix == ".json":
    with open(in_path, "r", encoding="utf-8") as f:
      data = json.load(f)
    arr = np.asarray(data["token_map"], dtype=np.int32)
    comp_vocab = int(data.get("compressed_vocab_size", int(arr.max()) + 1))
    return arr, comp_vocab
  if in_path.suffix == ".npy":
    arr = np.load(in_path).astype(np.int32, copy=False)
    return arr, int(arr.max()) + 1

  raw = in_path.read_bytes()
  if len(raw) < TOKEN_MAP_HEADER_BYTES:
    raise ValueError(f"Truncated token map file: {in_path}")
  magic, version, vocab_size, comp_vocab, _pad_id = struct.unpack_from(TOKEN_MAP_HEADER_FMT, raw, 0)
  if magic != TOKEN_MAP_MAGIC:
    raise ValueError(f"Bad token map magic in {in_path}: {magic!r}")
  if version != TOKEN_MAP_VERSION:
    raise ValueError(f"Unsupported token map version {version} in {in_path}")
  expected_bytes = TOKEN_MAP_HEADER_BYTES + vocab_size * 4
  if len(raw) != expected_bytes:
    raise ValueError(f"Token map size mismatch in {in_path}: got {len(raw)}, expected {expected_bytes}")
  arr = np.frombuffer(raw, dtype="<i4", count=vocab_size, offset=TOKEN_MAP_HEADER_BYTES).astype(np.int32, copy=True)
  return arr, int(comp_vocab)


# ---------------------------------------------------------------------------
# Engram Layout & Pure-NumPy N-Gram Hash State
# ---------------------------------------------------------------------------
def compute_hash_multipliers(
    layer_ids: tuple[int, ...],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> np.ndarray:
  """One odd int64 multiplier per `(layer, lookback)` matching `ref/inference/engram.py`."""
  max_long = np.iinfo(np.int64).max
  multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
  rows = []
  for layer_id in layer_ids:
    generator = np.random.default_rng(10007 * int(layer_id))
    values = generator.integers(
        low=0,
        high=multiplier_bound,
        size=(max_ngram_size,),
        dtype=np.int64,
    )
    rows.append(values * 2 + 1)
  return np.stack(rows, axis=0)  # (n_engram_layers, max_ngram_size) int64


@dataclass(frozen=True)
class EngramLayout:
  """Prime-bucket layout of DeepSeek-V4.1 Engram n-gram hash tables."""

  max_ngram_size: int
  layer_ids: tuple[int, ...]
  num_embeddings: tuple[int, ...]
  primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][ngram_order][head]
  n_heads: int
  head_dim: int

  @property
  def n_layers(self) -> int:
    return len(self.layer_ids)

  @property
  def n_hash_cols(self) -> int:
    return (self.max_ngram_size - 1) * self.n_heads

  @property
  def primes_array(self) -> np.ndarray:
    """Shape `(n_layers, max_ngram_size - 1, n_heads)` int64."""
    return np.asarray(self.primes, dtype=np.int64)

  @property
  def offsets_array(self) -> np.ndarray:
    """Shape `(n_layers, n_hash_cols)` int64."""
    flat = [[p for per_ngram in layer for p in per_ngram] for layer in self.primes]
    offsets = [np.cumsum([0, *sizes[:-1]], dtype=np.int64) for sizes in flat]
    return np.stack(offsets, axis=0)

  @classmethod
  def build(
      cls,
      *,
      layer_ids: tuple[int, ...] = DEFAULT_LAYER_IDS,
      engram_vocab_size: int = DEFAULT_ENGRAM_VOCAB_SIZE,
      max_ngram_size: int = DEFAULT_MAX_NGRAM_SIZE,
      n_heads: int = DEFAULT_N_HEADS,
      head_dim: int = DEFAULT_HEAD_DIM,
      num_embeddings: tuple[int, ...] | None = None,
  ) -> EngramLayout:
    layer_ids = tuple(int(x) for x in layer_ids)
    primes: list[tuple[tuple[int, ...], ...]] = []
    seen: set[int] = set()
    computed_totals: list[int] = []
    for _ in layer_ids:
      per_ngram: list[tuple[int, ...]] = []
      layer_total = 0
      for _ in range(max_ngram_size - 1):
        sizes: list[int] = []
        current = engram_vocab_size - 1
        for _ in range(n_heads):
          current = find_next_prime(current, seen)
          seen.add(current)
          sizes.append(current)
          layer_total += current
        per_ngram.append(tuple(sizes))
      primes.append(tuple(per_ngram))
      computed_totals.append(layer_total)

    if num_embeddings is None:
      totals = tuple(computed_totals)
    else:
      totals = tuple(int(x) for x in num_embeddings)
      if totals != tuple(computed_totals):
        raise ValueError(
            f"engram_num_embeddings mismatch: provided {totals}, "
            f"sum of primes is {tuple(computed_totals)}"
        )

    return cls(
        max_ngram_size=max_ngram_size,
        layer_ids=layer_ids,
        num_embeddings=totals,
        primes=tuple(primes),
        n_heads=n_heads,
        head_dim=head_dim,
    )

  @classmethod
  def default(cls) -> EngramLayout:
    return cls.build(num_embeddings=DEFAULT_NUM_EMBEDDINGS)

  @classmethod
  def from_spark_config(cls, config_path: str | os.PathLike[str]) -> EngramLayout:
    with open(config_path, "r", encoding="utf-8") as f:
      cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    return cls.build(
        layer_ids=tuple(tc["engram_layer_ids"]),
        engram_vocab_size=int(tc["engram_vocab_size"]),
        max_ngram_size=int(tc["engram_max_ngram_size"]),
        n_heads=int(tc["engram_n_heads"]),
        head_dim=int(tc["engram_head_dim"]),
        num_embeddings=tuple(tc["engram_num_embeddings"]),
    )


class NgramHashState:
  """Pure NumPy n-gram hash state matching `ref/inference/engram.py` bit-for-bit.

  Maps token sequences `[B, L]` -> Engram table row indices `[B, L, n_engram_layers, n_hash_cols]`.
  Look-back stops at sequence start and at any DEAD token (`token_mask == False`, e.g. image spans),
  matching the training and reference inference semantics across the prefill/decode split.
  """

  DEAD = -1

  def __init__(
      self,
      token_map: np.ndarray | list[int],
      compressed_vocab_size: int,
      *,
      layout: EngramLayout | None = None,
      pad_token_id: int = DEFAULT_PAD_ID,
      max_batch_size: int = 16,
      max_seq_len: int = 8192,
  ):
    self.layout = layout if layout is not None else EngramLayout.default()
    self.token_map = np.ascontiguousarray(token_map, dtype=np.int64)
    self.compressed_vocab_size = int(compressed_vocab_size)
    self.pad_id = int(self.token_map[pad_token_id])
    self.primes = self.layout.primes_array          # (n_layers, max_ngram-1, n_heads) int64
    self.offsets = self.layout.offsets_array        # (n_layers, n_hash_cols) int64
    self.multipliers = compute_hash_multipliers(
        self.layout.layer_ids,
        self.layout.max_ngram_size,
        self.compressed_vocab_size,
    )                                               # (n_layers, max_ngram) int64
    self.cache = np.zeros((max_batch_size, max_seq_len), dtype=np.int64)

  @classmethod
  def from_tokenizer(
      cls,
      tokenizer_or_path: str | os.PathLike[str] | Any,
      *,
      layout: EngramLayout | None = None,
      pad_token_id: int = DEFAULT_PAD_ID,
      expected_compressed_vocab_size: int | None = DEFAULT_COMPRESSED_VOCAB_SIZE,
      max_batch_size: int = 16,
      max_seq_len: int = 8192,
  ) -> NgramHashState:
    token_map, comp_vocab = build_compressed_token_map(
        tokenizer_or_path,
        expected_compressed_vocab_size=expected_compressed_vocab_size,
    )
    return cls(
        token_map,
        comp_vocab,
        layout=layout,
        pad_token_id=pad_token_id,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
    )

  @classmethod
  def from_token_map_file(
      cls,
      token_map_path: str | os.PathLike[str],
      *,
      layout: EngramLayout | None = None,
      pad_token_id: int = DEFAULT_PAD_ID,
      max_batch_size: int = 16,
      max_seq_len: int = 8192,
  ) -> NgramHashState:
    token_map, comp_vocab = load_token_map(token_map_path)
    return cls(
        token_map,
        comp_vocab,
        layout=layout,
        pad_token_id=pad_token_id,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
    )

  def _ensure_capacity(self, batch: int, needed_len: int) -> None:
    cur_b, cur_l = self.cache.shape
    if batch <= cur_b and needed_len <= cur_l:
      return
    new_b = max(cur_b, batch)
    new_l = cur_l
    while new_l < needed_len:
      new_l = max(new_l * 2, needed_len)
    new_cache = np.zeros((new_b, new_l), dtype=np.int64)
    new_cache[:cur_b, :cur_l] = self.cache
    self.cache = new_cache

  def reset(self) -> None:
    self.cache.fill(0)

  def forward(
      self,
      input_ids: np.ndarray,
      start_pos: int,
      token_mask: np.ndarray | None = None,
  ) -> np.ndarray:
    """Compute Engram row IDs for `input_ids` (`[B, L]`) starting at `start_pos`.

    Returns `np.ndarray` of shape `[B, L, n_engram_layers, n_hash_cols]` (`int64`).
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    if ids.ndim != 2:
      raise ValueError(f"input_ids must have shape [B, L], got {ids.shape}")
    batch, seqlen = ids.shape
    self._ensure_capacity(batch, start_pos + seqlen)

    compressed = self.token_map[ids]
    if token_mask is not None:
      mask = np.asarray(token_mask, dtype=np.bool_)
      compressed = np.where(mask, compressed, self.DEAD)
    self.cache[:batch, start_pos : start_pos + seqlen] = compressed

    positions = np.broadcast_to(
        np.arange(start_pos, start_pos + seqlen, dtype=np.int64)[None, :],
        (batch, seqlen),
    )
    tokens: list[np.ndarray] = []
    blocked = np.zeros((batch, seqlen), dtype=np.bool_)
    cache_view = self.cache[:batch]
    for shift in range(self.layout.max_ngram_size):
      idx = np.maximum(positions - shift, 0)
      source = np.take_along_axis(cache_view, idx, axis=1)
      blocked = blocked | (positions < shift) | (source == self.DEAD)
      tokens.append(np.where(blocked, self.pad_id, source))

    tok_arr = np.stack(tokens, axis=-1)  # [B, L, max_ngram_size]
    # [B, L, n_layers, max_ngram_size]
    products = tok_arr[:, :, None, :] * self.multipliers[None, None, :, :]
    rolling = products[..., 0]
    hashes: list[np.ndarray] = []
    for i in range(1, self.layout.max_ngram_size):
      rolling = np.bitwise_xor(rolling, products[..., i])
      hashes.append(rolling[..., None] % self.primes[None, None, :, i - 1, :])
    return np.concatenate(hashes, axis=-1) + self.offsets[None, None, :, :]

  __call__ = forward

  def hash_single_token(
      self,
      token_id: int,
      pos: int,
      *,
      batch_idx: int = 0,
      is_valid: bool = True,
  ) -> np.ndarray:
    """Fast single-token decode path. Returns `[n_engram_layers, n_hash_cols]` int64."""
    self._ensure_capacity(batch_idx + 1, pos + 1)
    comp = int(self.token_map[token_id]) if is_valid else self.DEAD
    self.cache[batch_idx, pos] = comp

    max_ng = self.layout.max_ngram_size
    toks = np.empty(max_ng, dtype=np.int64)
    blocked = False
    row = self.cache[batch_idx]
    for shift in range(max_ng):
      if not blocked:
        if pos < shift:
          blocked = True
        else:
          src = int(row[pos - shift])
          if src == self.DEAD:
            blocked = True
          else:
            toks[shift] = src
            continue
      toks[shift] = self.pad_id

    products = toks[None, :] * self.multipliers  # (n_layers, max_ngram)
    rolling = products[:, 0]
    hashes = []
    for i in range(1, max_ng):
      rolling = np.bitwise_xor(rolling, products[:, i])
      hashes.append(rolling[:, None] % self.primes[:, i - 1, :])
    return np.concatenate(hashes, axis=-1) + self.offsets


# ---------------------------------------------------------------------------
# Pure-NumPy CP2 Trellis Decoder (bit-exact vs ref/cp2/cp2.py)
# ---------------------------------------------------------------------------
def bf16_u16_to_f32(scales_u16: np.ndarray) -> np.ndarray:
  """Convert raw IEEE bfloat16 uint16 bit patterns to float32 (bit-exact)."""
  u16 = np.ascontiguousarray(scales_u16).view(np.uint16)
  return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def state_table(tlut: np.ndarray) -> np.ndarray:
  """Compute QTIP HYB `f(state)` for all 65,536 states -> `(65536, 2)` float32."""
  tl = np.asarray(tlut, dtype=np.float32)
  if tl.shape != TLUT_SHAPE:
    raise ValueError(f"Expected tlut shape {TLUT_SHAPE}, got {tl.shape}")
  s = np.arange(CP2_NS, dtype=np.int64)
  h = (s + 1) * s
  flip = (1 - ((h >> 15) & 1) * 2).astype(np.float32)
  idx = (h >> (16 - CP2_Q - 1)) & ((1 << CP2_Q) - 1)
  f = tl[idx].copy()
  f[:, 0] *= flip
  return np.ascontiguousarray(f, dtype=np.float32)


def unpack_states(words: np.ndarray) -> np.ndarray:
  """Vectorized loop-free QTIP tail-biting unpack: `(..., 32)` u16/i16 -> `(..., 128)` u16."""
  w_raw = np.asarray(words)
  if w_raw.shape[-1] != CP2_CODE_WORDS:
    raise ValueError(f"Expected last dim {CP2_CODE_WORDS}, got shape {w_raw.shape}")
  w = np.ascontiguousarray(w_raw).view(np.uint16).astype(np.uint32)
  w_next = np.roll(w, -1, axis=-1)
  u32 = (w << np.uint32(16)) | w_next
  st = ((u32[..., None] >> _UNPACK_SHIFTS) & np.uint32(0xFFFF)).astype(np.uint16)
  return st.reshape(*w.shape[:-1], CP2_T)


def decode_cp2(
    words: np.ndarray,
    scales_bf16_u16: np.ndarray,
    state_tbl: np.ndarray,
) -> np.ndarray:
  """Decode `(..., 32)` uint16/int16 codes + `(...,)` uint16 bf16 scales -> `(..., 256)` float32."""
  st = unpack_states(words)                            # (..., 128) uint16
  vals = state_tbl[st].reshape(*st.shape[:-1], CP2_D)  # (..., 256) float32
  scales = bf16_u16_to_f32(scales_bf16_u16)            # (...,) float32
  return vals * scales[..., None]


def decode_packed_rows(
    raw: bytes | bytearray | memoryview | np.ndarray,
    state_tbl: np.ndarray,
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
  """Decode contiguous 66-byte packed CP2 rows -> `(N, 256)` array."""
  u8 = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else np.ascontiguousarray(raw, dtype=np.uint8).ravel()
  if u8.size == 0:
    return np.empty((0, CP2_D), dtype=dtype)
  if u8.size % CP2_ROW_BYTES != 0:
    raise ValueError(f"Packed CP2 buffer size {u8.size} is not a multiple of {CP2_ROW_BYTES}")
  rows = u8.reshape(-1, CP2_ROW_BYTES)
  words = np.ascontiguousarray(rows[:, :CP2_CODE_BYTES]).view("<u2")
  scales = np.ascontiguousarray(rows[:, CP2_CODE_BYTES:]).view("<u2").reshape(-1)
  out = decode_cp2(words, scales, state_tbl)
  return out if dtype is np.float32 or np.dtype(dtype) == np.float32 else out.astype(dtype, copy=False)


# ---------------------------------------------------------------------------
# Low-level IO / Safetensors Header Helpers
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
  """Attempt Linux `FS_NOCOW_FL` (`chattr +C`) on an empty file (btrfs)."""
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
      raise ValueError(f"Truncated safetensors header: {path}")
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


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
  tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
  with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, sort_keys=False)
    f.write("\n")
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp, path)


def _locate_cp2_shard_tensors(
    header: dict[str, Any],
    tensor_prefix: str,
    expected_rows: int,
    shard_path: Path,
) -> tuple[tuple[str, dict[str, Any]], tuple[str, dict[str, Any]], list[str]]:
  """Locate `(codes, scale)` tensor entries in a CP2 safetensors shard header."""
  tensors = {k: v for k, v in header.items() if k != "__metadata__"}

  codes_key: str | None = None
  for cand in (f"{tensor_prefix}codes", "codes", f"{tensor_prefix}trellis", "trellis", f"{tensor_prefix}weight"):
    if cand in tensors:
      codes_key = cand
      break
  if codes_key is None:
    matches = [
        k for k, m in tensors.items()
        if tuple(int(d) for d in m.get("shape", ())) == (expected_rows, CP2_CODE_WORDS)
        and m.get("dtype") in ("I16", "U16")
    ]
    if len(matches) == 1:
      codes_key = matches[0]
  if codes_key is None:
    raise KeyError(
        f"Could not find CP2 codes tensor in {shard_path} "
        f"(prefix={tensor_prefix!r}, keys={sorted(tensors.keys())})"
    )

  scale_key: str | None = None
  for cand in (f"{tensor_prefix}scale", f"{tensor_prefix}scales", "scale", "scales"):
    if cand in tensors:
      scale_key = cand
      break
  if scale_key is None:
    matches = [
        k for k, m in tensors.items()
        if k != codes_key
        and tuple(int(d) for d in m.get("shape", ())) in ((expected_rows,), (expected_rows, 1))
        and m.get("dtype") in ("BF16", "U16", "I16")
    ]
    if len(matches) == 1:
      scale_key = matches[0]
  if scale_key is None:
    raise KeyError(
        f"Could not find CP2 scale tensor in {shard_path} "
        f"(prefix={tensor_prefix!r}, keys={sorted(tensors.keys())})"
    )

  cmeta = tensors[codes_key]
  smeta = tensors[scale_key]
  cshape = tuple(int(d) for d in cmeta["shape"])
  sshape = tuple(int(d) for d in smeta["shape"])
  if cshape != (expected_rows, CP2_CODE_WORDS) or cmeta["dtype"] not in ("I16", "U16"):
    raise ValueError(
        f"Invalid CP2 codes tensor {codes_key} in {shard_path}: "
        f"dtype={cmeta['dtype']}, shape={cshape}, expected I16/U16 ({expected_rows}, {CP2_CODE_WORDS})"
    )
  if sshape not in ((expected_rows,), (expected_rows, 1)) or smeta["dtype"] not in ("BF16", "U16", "I16"):
    raise ValueError(
        f"Invalid CP2 scale tensor {scale_key} in {shard_path}: "
        f"dtype={smeta['dtype']}, shape={sshape}, expected BF16 ({expected_rows},)"
    )
  c_nbytes = int(cmeta["data_offsets"][1]) - int(cmeta["data_offsets"][0])
  s_nbytes = int(smeta["data_offsets"][1]) - int(smeta["data_offsets"][0])
  if c_nbytes != expected_rows * CP2_CODE_BYTES:
    raise ValueError(f"Codes byte size mismatch in {shard_path}: {c_nbytes} != {expected_rows * CP2_CODE_BYTES}")
  if s_nbytes != expected_rows * CP2_SCALE_BYTES:
    raise ValueError(f"Scale byte size mismatch in {shard_path}: {s_nbytes} != {expected_rows * CP2_SCALE_BYTES}")

  extra_keys = [k for k in tensors.keys() if k not in (codes_key, scale_key)]
  return (codes_key, cmeta), (scale_key, smeta), extra_keys


def _pack_tlut_safetensors(src_tlut: Path, dst_tlut_bin: Path) -> str:
  """Extract `(512, 2)` float32 TLUT from `cp2_tlut.safetensors` -> `cp2_tlut.bin`."""
  data_base, hdr = _read_safetensors_header(src_tlut)
  tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
  tkey = "tlut" if "tlut" in tensors else (next(iter(tensors)) if len(tensors) == 1 else None)
  if tkey is None:
    raise KeyError(f"Cannot locate tlut tensor in {src_tlut}; keys={sorted(tensors.keys())}")
  meta = tensors[tkey]
  shape = tuple(int(d) for d in meta["shape"])
  if shape != TLUT_SHAPE:
    raise ValueError(f"Expected tlut shape {TLUT_SHAPE} in {src_tlut}, got {shape}")
  off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
  with open(src_tlut, "rb") as f:
    f.seek(data_base + off0)
    raw = f.read(off1 - off0)

  dtype = meta["dtype"]
  if dtype == "F32":
    arr = np.frombuffer(raw, dtype="<f4").reshape(TLUT_SHAPE)
  elif dtype == "F16":
    arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(TLUT_SHAPE)
  elif dtype == "BF16":
    arr = bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(TLUT_SHAPE)
  else:
    raise ValueError(f"Unsupported tlut dtype {dtype} in {src_tlut}")

  out_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
  if len(out_bytes) != TLUT_BYTES:
    raise ValueError(f"Unexpected tlut byte length {len(out_bytes)} != {TLUT_BYTES}")

  tmp = dst_tlut_bin.with_name(f"{dst_tlut_bin.name}.tmp.{os.getpid()}")
  with open(tmp, "wb") as f:
    f.write(out_bytes)
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp, dst_tlut_bin)
  return hashlib.sha256(out_bytes).hexdigest()


def _verify_file_range_sha256(fd: int, offset: int, nbytes: int, expected_sha: str, chunk_bytes: int = 16 * 1024 * 1024) -> None:
  h = hashlib.sha256()
  rem = nbytes
  pos = offset
  while rem > 0:
    take = min(rem, chunk_bytes)
    h.update(_pread_all(fd, take, pos))
    pos += take
    rem -= take
  got = h.hexdigest()
  if got != expected_sha:
    raise ValueError(f"Readback SHA-256 mismatch at offset {offset} ({nbytes} B): got {got}, expected {expected_sha}")


# ---------------------------------------------------------------------------
# Streaming CP2 Packer
# ---------------------------------------------------------------------------
def pack_engram_cp2(
    src_dir: str | os.PathLike[str],
    dst_dir: str | os.PathLike[str],
    *,
    delete_raw: bool = False,
    index_path: str | os.PathLike[str] | None = None,
    verify: bool = False,
    nocow: bool = False,
    chunk_rows: int = 262_144,
    quiet: bool = False,
) -> dict[str, Any]:
  """Stream-pack HF CP2 Engram shards into contiguous 66-byte/row binary files.

  Outputs inside `dst_dir`:
    - `cp2_tlut.bin` (4096 B, float32[512, 2])
    - `engram_L1.cp2` (384,006,168 * 66 B)
    - `engram_L14.cp2` (384,016,682 * 66 B)
    - `engram_cp2_meta.json`

  Streams `chunk_rows` rows at a time (~17 MiB buffer at default 262,144 rows),
  keeping peak RAM well under 64 MiB. When `delete_raw=True`, each raw shard is
  cryptographically verified on disk via readback SHA-256 before being deleted.
  """
  t0 = time.perf_counter()
  sdir = Path(src_dir).resolve()
  ddir = Path(dst_dir).resolve()
  ddir.mkdir(parents=True, exist_ok=True)

  idx_file = Path(index_path).resolve() if index_path is not None else sdir / "cp2_index.json"
  if not idx_file.exists():
    raise FileNotFoundError(f"CP2 index file not found: {idx_file}")
  with open(idx_file, "r", encoding="utf-8") as f:
    cp2_index = json.load(f)

  tlut_name = cp2_index.get("tlut", "cp2_tlut.safetensors")
  src_tlut = sdir / tlut_name
  if not src_tlut.exists():
    raise FileNotFoundError(f"CP2 TLUT safetensors not found: {src_tlut}")
  dst_tlut = ddir / "cp2_tlut.bin"
  tlut_sha = _pack_tlut_safetensors(src_tlut, dst_tlut)
  if not quiet:
    print(f"[pack_engram_cp2] Packed TLUT -> {dst_tlut.name} (4096 B, sha256={tlut_sha[:16]}...)", flush=True)

  meta_path = ddir / "engram_cp2_meta.json"
  meta: dict[str, Any] = {
      "version": CP2_META_VERSION,
      "complete": False,
      "format": cp2_index.get("format", "cp2-hyb-L16-K2-V2-Q9-tailbiting"),
      "row_dim": CP2_D,
      "code_words": CP2_CODE_WORDS,
      "code_bytes": CP2_CODE_BYTES,
      "scale_bytes": CP2_SCALE_BYTES,
      "row_bytes": CP2_ROW_BYTES,
      "tlut_file": dst_tlut.name,
      "tlut_bytes": TLUT_BYTES,
      "tlut_sha256": tlut_sha,
      "layers": {},
  }

  # Reusable interleaved chunk buffer (<= chunk_rows * 66 bytes, ~17 MiB)
  chunk_buf = np.empty((chunk_rows, CP2_ROW_BYTES), dtype=np.uint8)

  for layer_key in sorted(cp2_index["layers"].keys(), key=lambda x: int(x)):
    layer_id = int(layer_key)
    linfo = cp2_index["layers"][layer_key]
    total_rows = int(linfo["rows"])
    tensor_prefix = str(linfo.get("tensor_prefix", f"layers.{layer_id}.engram.embed."))
    shards = linfo["shards"]
    expected_bytes = total_rows * CP2_ROW_BYTES
    out_file = ddir / f"engram_L{layer_id}.cp2"

    if nocow and out_file.exists():
      out_file.unlink()

    out_fd = os.open(out_file, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    shard_records: list[dict[str, Any]] = []
    rows_covered = 0
    try:
      if nocow:
        _try_set_nocow(out_fd, out_file, quiet=quiet)
      os.ftruncate(out_fd, expected_bytes)

      if not quiet:
        print(
            f"[pack_engram_cp2] Layer {layer_id}: {total_rows:,} rows "
            f"({expected_bytes / (1024**3):.2f} GiB) across {len(shards)} shards -> {out_file.name}",
            flush=True,
        )

      for s_idx, sinfo in enumerate(shards):
        sname = sinfo["file"]
        row_start = int(sinfo["row_start"])
        row_end = int(sinfo["row_end"])
        shard_rows = row_end - row_start
        if row_start != rows_covered:
          raise ValueError(
              f"Non-contiguous shard range in layer {layer_id} shard {sname}: "
              f"row_start={row_start}, expected={rows_covered}"
          )
        spath = sdir / sname
        if not spath.exists():
          raise FileNotFoundError(f"Missing CP2 shard: {spath}")

        st0 = time.perf_counter()
        data_base, shdr = _read_safetensors_header(spath)
        (codes_key, cmeta), (scale_key, smeta), extra_keys = _locate_cp2_shard_tensors(
            shdr, tensor_prefix, shard_rows, spath
        )
        codes_file_off = data_base + int(cmeta["data_offsets"][0])
        scale_file_off = data_base + int(smeta["data_offsets"][0])

        shard_hasher = hashlib.sha256()
        written_rows = 0
        in_fd = os.open(spath, os.O_RDONLY)
        _fadvise_sequential(in_fd)
        try:
          while written_rows < shard_rows:
            n = min(chunk_rows, shard_rows - written_rows)
            raw_c = _pread_all(in_fd, n * CP2_CODE_BYTES, codes_file_off + written_rows * CP2_CODE_BYTES)
            raw_s = _pread_all(in_fd, n * CP2_SCALE_BYTES, scale_file_off + written_rows * CP2_SCALE_BYTES)
            view = chunk_buf[:n]
            view[:, :CP2_CODE_BYTES] = np.frombuffer(raw_c, dtype=np.uint8).reshape(n, CP2_CODE_BYTES)
            view[:, CP2_CODE_BYTES:] = np.frombuffer(raw_s, dtype=np.uint8).reshape(n, CP2_SCALE_BYTES)
            mv = memoryview(view).cast("B")
            out_off = (row_start + written_rows) * CP2_ROW_BYTES
            _pwrite_all(out_fd, mv, out_off)
            shard_hasher.update(mv)
            written_rows += n
        finally:
          _fadvise_dontneed(in_fd, 0, 0)
          os.close(in_fd)

        if written_rows != shard_rows:
          raise RuntimeError(f"Row count mismatch packing {sname}: {written_rows} != {shard_rows}")

        shard_byte_off = row_start * CP2_ROW_BYTES
        shard_byte_len = shard_rows * CP2_ROW_BYTES
        os.fdatasync(out_fd)
        _fadvise_dontneed(out_fd, shard_byte_off, shard_byte_len)

        shard_sha = shard_hasher.hexdigest()
        if verify or delete_raw:
          _verify_file_range_sha256(out_fd, shard_byte_off, shard_byte_len, shard_sha)
          _fadvise_dontneed(out_fd, shard_byte_off, shard_byte_len)

        deleted = False
        if delete_raw:
          if extra_keys:
            if not quiet:
              print(
                  f"  [pack_engram_cp2] Keeping {sname} (contains {len(extra_keys)} extra tensors: {extra_keys[:3]})",
                  flush=True,
              )
          else:
            spath.unlink()
            deleted = True

        shard_records.append(
            {
                "file": sname,
                "row_start": row_start,
                "row_end": row_end,
                "rows": shard_rows,
                "byte_offset": shard_byte_off,
                "byte_length": shard_byte_len,
                "sha256": shard_sha,
                "codes_tensor": codes_key,
                "scale_tensor": scale_key,
                "deleted_raw": deleted,
            }
        )
        rows_covered = row_end

        if not quiet:
          dt = time.perf_counter() - st0
          bw = (shard_byte_len / (1024**2)) / max(dt, 1e-6)
          tag = " [deleted raw]" if deleted else ""
          print(
              f"  [L{layer_id} shard {s_idx + 1:2d}/{len(shards)}] {shard_rows:,} rows "
              f"({shard_byte_len / (1024**2):.1f} MiB in {dt:.2f}s, {bw:.0f} MiB/s) "
              f"sha256={shard_sha[:16]}...{tag}",
              flush=True,
          )

      if rows_covered != total_rows:
        raise ValueError(f"Layer {layer_id} total rows mismatch: packed {rows_covered}, expected {total_rows}")
      os.fsync(out_fd)
      actual_size = os.fstat(out_fd).st_size
      if actual_size != expected_bytes:
        raise ValueError(f"{out_file} size mismatch: {actual_size} != {expected_bytes}")
    finally:
      _fadvise_dontneed(out_fd, 0, 0)
      os.close(out_fd)

    layer_combined_sha = hashlib.sha256(
        "".join(f"{r['row_start']}:{r['row_end']}:{r['sha256']}\n" for r in shard_records).encode("ascii")
    ).hexdigest()
    meta["layers"][str(layer_id)] = {
        "layer_id": layer_id,
        "file": out_file.name,
        "rows": total_rows,
        "dim": CP2_D,
        "row_bytes": CP2_ROW_BYTES,
        "file_bytes": expected_bytes,
        "combined_sha256": layer_combined_sha,
        "shards": shard_records,
    }
    _atomic_write_json(meta_path, meta)

  meta["complete"] = True
  _atomic_write_json(meta_path, meta)

  if not quiet:
    print(f"[pack_engram_cp2] Done in {time.perf_counter() - t0:.2f}s -> {meta_path}", flush=True)
  return meta


def verify_packed_engram_cp2(dst_dir: str | os.PathLike[str], *, quiet: bool = False) -> dict[str, Any]:
  """Verify `cp2_tlut.bin`, `engram_L*.cp2` sizes, and every shard SHA-256 against `engram_cp2_meta.json`."""
  ddir = Path(dst_dir).resolve()
  meta_path = ddir / "engram_cp2_meta.json"
  with open(meta_path, "r", encoding="utf-8") as f:
    meta = json.load(f)
  if not meta.get("complete", False):
    raise ValueError(f"Engram CP2 metadata {meta_path} is marked incomplete")

  tlut_bytes = (ddir / meta["tlut_file"]).read_bytes()
  if len(tlut_bytes) != TLUT_BYTES:
    raise ValueError(f"TLUT byte length mismatch: {len(tlut_bytes)} != {TLUT_BYTES}")
  if hashlib.sha256(tlut_bytes).hexdigest() != meta["tlut_sha256"]:
    raise ValueError("TLUT SHA-256 mismatch")

  for lkey, linfo in meta["layers"].items():
    fpath = ddir / linfo["file"]
    if fpath.stat().st_size != int(linfo["file_bytes"]):
      raise ValueError(f"{fpath} size mismatch: {fpath.stat().st_size} != {linfo['file_bytes']}")
    fd = os.open(fpath, os.O_RDONLY)
    _fadvise_sequential(fd)
    try:
      for srec in linfo["shards"]:
        _verify_file_range_sha256(fd, int(srec["byte_offset"]), int(srec["byte_length"]), srec["sha256"])
        _fadvise_dontneed(fd, int(srec["byte_offset"]), int(srec["byte_length"]))
    finally:
      _fadvise_dontneed(fd, 0, 0)
      os.close(fd)
    if not quiet:
      print(f"[verify_engram_cp2] Layer {lkey} ({fpath.name}): OK ({linfo['rows']:,} rows)", flush=True)
  return meta


# ---------------------------------------------------------------------------
# Zero-RAM-Bloat CP2 Engram Reader (`os.pread` + vectorized NumPy decode)
# ---------------------------------------------------------------------------
class CP2EngramReader:
  """Reads packed `engram_L*.cp2` rows via `os.pread` (zero mmap/RAM bloat) and decodes CP2."""

  def __init__(self, packed_dir: str | os.PathLike[str]):
    self.packed_dir = Path(packed_dir).resolve()
    meta_path = self.packed_dir / "engram_cp2_meta.json"
    if not meta_path.exists():
      raise FileNotFoundError(f"engram_cp2_meta.json not found in {self.packed_dir}")
    with open(meta_path, "r", encoding="utf-8") as f:
      self.meta = json.load(f)
    if not self.meta.get("complete", False):
      raise ValueError(f"Packed CP2 Engram in {self.packed_dir} is incomplete")

    tlut_path = self.packed_dir / self.meta["tlut_file"]
    tlut_raw = tlut_path.read_bytes()
    if len(tlut_raw) != TLUT_BYTES:
      raise ValueError(f"Invalid TLUT file size {len(tlut_raw)} != {TLUT_BYTES}")
    self.tlut = np.frombuffer(tlut_raw, dtype="<f4").reshape(TLUT_SHAPE).copy()
    self.state_tbl = state_table(self.tlut)  # (65536, 2) float32 = 512 KiB

    self._fds: dict[int, int] = {}
    self.layer_rows: dict[int, int] = {}
    for lkey, linfo in self.meta["layers"].items():
      lid = int(lkey)
      fpath = self.packed_dir / linfo["file"]
      rows = int(linfo["rows"])
      if fpath.stat().st_size != rows * CP2_ROW_BYTES:
        raise ValueError(f"Size mismatch for {fpath}: {fpath.stat().st_size} != {rows * CP2_ROW_BYTES}")
      self._fds[lid] = os.open(fpath, os.O_RDONLY)
      self.layer_rows[lid] = rows

  def close(self) -> None:
    for fd in self._fds.values():
      try:
        os.close(fd)
      except OSError:
        pass
    self._fds.clear()

  def __enter__(self) -> CP2EngramReader:
    return self

  def __exit__(self, *_exc: Any) -> None:
    self.close()

  def fetch_raw_rows(self, layer_id: int, row_ids: np.ndarray | list[int]) -> bytearray:
    """Fetch raw 66-byte CP2 records for 1D `row_ids` via `os.pread`."""
    fd = self._fds[layer_id]
    max_rows = self.layer_rows[layer_id]
    flat = np.asarray(row_ids, dtype=np.int64).ravel()
    n = flat.size
    buf = bytearray(n * CP2_ROW_BYTES)
    mv = memoryview(buf)
    for i, rid in enumerate(flat.tolist()):
      if rid < 0 or rid >= max_rows:
        raise IndexError(f"Row ID {rid} out of range [0, {max_rows}) for Engram layer {layer_id}")
      off = rid * CP2_ROW_BYTES
      chunk = os.pread(fd, CP2_ROW_BYTES, off)
      if len(chunk) != CP2_ROW_BYTES:
        chunk = _pread_all(fd, CP2_ROW_BYTES, off)
      dst = i * CP2_ROW_BYTES
      mv[dst : dst + CP2_ROW_BYTES] = chunk
    return buf

  def fetch_rows(
      self,
      layer_id: int,
      row_ids: np.ndarray | list[int],
      *,
      dtype: Any = np.float32,
      deduplicate: bool = True,
  ) -> np.ndarray:
    """Fetch and decode CP2 rows for arbitrary-shape `row_ids` -> `(*row_ids.shape, 256)`."""
    arr = np.asarray(row_ids, dtype=np.int64)
    orig_shape = arr.shape
    flat = arr.ravel()
    if flat.size == 0:
      return np.empty((*orig_shape, CP2_D), dtype=dtype)

    if deduplicate and flat.size > 32:
      uniq, inv = np.unique(flat, return_inverse=True)
      raw = self.fetch_raw_rows(layer_id, uniq)
      dec_uniq = decode_packed_rows(raw, self.state_tbl, dtype=dtype)
      out = dec_uniq[inv]
    else:
      raw = self.fetch_raw_rows(layer_id, flat)
      out = decode_packed_rows(raw, self.state_tbl, dtype=dtype)
    return out.reshape(*orig_shape, CP2_D)

  def fetch_layer_concat(
      self,
      layer_id: int,
      hash_ids: np.ndarray,
      *,
      dtype: Any = np.float32,
  ) -> np.ndarray:
    """Fetch `[..., n_hash_cols]` row IDs and concatenate last two dims -> `[..., n_hash_cols * 256]`."""
    arr = np.asarray(hash_ids, dtype=np.int64)
    rows = self.fetch_rows(layer_id, arr, dtype=dtype)
    return rows.reshape(*arr.shape[:-1], arr.shape[-1] * CP2_D)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
  ap = argparse.ArgumentParser(description="DeepSeek-V4.1 2-bit Engram (CP2) packer & token-map builder")
  sub = ap.add_subparsers(dest="cmd", required=True)

  p_pack = sub.add_parser("pack", help="Stream-pack HF CP2 Engram safetensors shards -> engram_L{1,14}.cp2")
  p_pack.add_argument("--src-dir", type=Path, required=True, help="Directory with engram-cp2-*.safetensors & cp2_tlut.safetensors")
  p_pack.add_argument("--dst-dir", type=Path, required=True, help="Output directory for engram_L*.cp2 + cp2_tlut.bin")
  p_pack.add_argument("--index", type=Path, default=None, help="Path to cp2_index.json (default: <src-dir>/cp2_index.json)")
  p_pack.add_argument("--delete-raw", action="store_true", help="Delete each raw shard immediately after verified write")
  p_pack.add_argument("--verify", action="store_true", help="Readback-verify every shard SHA-256 after writing")
  p_pack.add_argument("--nocow", action="store_true", help="Set Linux FS_NOCOW_FL (+C) on new .cp2 files (btrfs)")
  p_pack.add_argument("--chunk-rows", type=int, default=262_144, help="Rows per streaming chunk (default: 262144)")
  p_pack.add_argument("--quiet", action="store_true")

  p_tmap = sub.add_parser("build-token-map", help="Build compressed Engram token map from tokenizer.json")
  p_tmap.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json")
  p_tmap.add_argument("--out", type=Path, required=True, help="Output path (e.g. engram_token_map.bin)")
  p_tmap.add_argument("--expected-compressed-vocab", type=int, default=DEFAULT_COMPRESSED_VOCAB_SIZE)
  p_tmap.add_argument("--pad-id", type=int, default=DEFAULT_PAD_ID)

  p_ver = sub.add_parser("verify", help="Verify packed engram_L*.cp2 files against engram_cp2_meta.json")
  p_ver.add_argument("--dst-dir", type=Path, required=True)
  p_ver.add_argument("--quiet", action="store_true")

  args = ap.parse_args()
  if args.cmd == "pack":
    pack_engram_cp2(
        args.src_dir,
        args.dst_dir,
        delete_raw=args.delete_raw,
        index_path=args.index,
        verify=args.verify,
        nocow=args.nocow,
        chunk_rows=args.chunk_rows,
        quiet=args.quiet,
    )
  elif args.cmd == "build-token-map":
    tmap, comp_vocab = build_compressed_token_map(
        args.tokenizer,
        expected_compressed_vocab_size=args.expected_compressed_vocab,
    )
    save_token_map(args.out, tmap, comp_vocab, pad_id=args.pad_id)
    print(f"[engram_cp2] Saved token map ({len(tmap):,} -> {comp_vocab:,} compressed IDs) -> {args.out}")
  elif args.cmd == "verify":
    verify_packed_engram_cp2(args.dst_dir, quiet=args.quiet)


if __name__ == "__main__":
  main()
