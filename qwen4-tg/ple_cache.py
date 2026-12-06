"""Lightweight parallel-pread + pipelined prefetch PLE table replacement for tinygrad GGUFPackedTable.

Design goals:
  - Uses standard POSIX `os.pread` on a clean `os.open(path, os.O_RDONLY)` fd (NO `io_uring`,
    NO `O_DIRECT` fd contention with tinygrad's `DiskDevice`).
  - Default `workers=24` saturates NVMe Gen4 random-read queue depth for 72-byte PLE rows.
  - Pipelined async `prefetch_range()` / `prefetch_ids()` lets 24 CPU threads fetch chunk `c+1`'s
    PLE rows into the direct-mapped cache WHILE the GPU executes `prefill_jit` on chunk `c` ->
    ~0 ms PLE stall on every chunk after chunk 0!
  - Flat `array('Q')` tag table + contiguous `bytearray` cache (~20-32 MiB) for fast hot hits.
"""
from __future__ import annotations

import array
import itertools
import os
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from tinygrad import Tensor, UOp, dtypes
from tinygrad.llm.gguf import GGUFPackedTable, ggml_data_to_tensor

_EMPTY_TAG = (1 << 64) - 1
_HASH_MULT = 11400714819323198485  # 64-bit Fibonacci hashing constant


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
  data = os.pread(fd, size, offset)
  if len(data) == size:
    return data
  buf = bytearray(data)
  pos = offset + len(data)
  while len(buf) < size:
    chunk = os.pread(fd, size - len(buf), pos)
    if not chunk:
      raise EOFError(f"short pread at offset {pos}: got {len(buf)}/{size} bytes")
    buf.extend(chunk)
    pos += len(chunk)
  return bytes(buf)


def _pread_batch(fd: int, size: int, base: int, rids: list[int]) -> dict[int, bytes]:
  out: dict[int, bytes] = {}
  for rid in rids:
    out[rid] = _pread_exact(fd, size, base + rid * size)
  return out


def _extract_disk_backing(data: Tensor) -> tuple[str | None, int]:
  """Walk UOp/Buffer views to find underlying (filename, byte_offset) for a DISK-backed Tensor."""
  try:
    buf = data._buffer()
  except Exception:
    return None, 0
  offset = 0
  cur = buf
  while cur is not None:
    offset += getattr(cur, "offset", 0) or 0
    base = getattr(cur, "_base", None)
    if base is None:
      break
    cur = base
  dev_str = str(getattr(cur, "device", ""))
  if not dev_str.startswith("DISK:"):
    return None, 0
  filename = dev_str[5:]
  return (filename if os.path.isfile(filename) else None), int(offset)


def _cleanup_resources(fd: int | None, pool: ThreadPoolExecutor | None) -> None:
  if pool is not None:
    try:
      pool.shutdown(wait=False, cancel_futures=True)
    except Exception:
      pass
  if fd is not None:
    try:
      os.close(fd)
    except OSError:
      pass


def compute_ple_row_ids(ple_cfg: Any, tokens: list[int], start_pos: int, n_toks: int) -> list[list[int]]:
  """Exact bit-for-bit n-gram hash matching `tinygrad.llm.model.PLELayer.write_rows`."""
  n = len(ple_cfg.multipliers)
  offsets = list(itertools.accumulate(ple_cfg.vocab_sizes, initial=ple_cfg.offset))
  n_v = len(ple_cfg.vocab_sizes)
  mults = ple_cfg.multipliers
  vsizes = ple_cfg.vocab_sizes
  pad = ple_cfg.pad
  cut_at_pad = ple_cfg.cut_at_pad
  token_map = ple_cfg.token_map
  ids: list[list[int]] = []
  for p in range(start_pos, start_pos + n_toks):
    ctx = [pad if p < i or (cut_at_pad and pad in tokens[p - i : p]) else tokens[p - i] for i in range(n)]
    if token_map:
      ctx = [token_map[c] for c in ctx]
    hashes = list(itertools.accumulate((c * m for c, m in zip(ctx, mults)), lambda a, b: a ^ b))[1:]
    ids.append([hashes[j * (n - 1) // n_v] % v + o for j, (v, o) in enumerate(zip(vsizes, offsets))])
  return ids


class CachedGGUFPackedTable:
  """Drop-in replacement for tinygrad's GGUFPackedTable with QD=24 parallel pread + pipelined prefetch + cache."""

  __slots__ = (
    "data", "width", "typ", "row_bytes", "table", "rows",
    "_fd", "_base_offset", "_pool", "_workers",
    "_mask", "_tags", "_cache_buf", "_cache_mv",
    "_inflight", "_hits", "_misses", "_prefetch_hits",
    "_finalizer", "__weakref__",
  )

  def __init__(
    self,
    entry_or_table: tuple[Tensor, tuple[int, ...], int] | GGUFPackedTable,
    *,
    cache_mb: int = 20,
    workers: int = 24,
  ):
    if isinstance(entry_or_table, GGUFPackedTable):
      self.data = entry_or_table.data
      self.width = entry_or_table.width
      self.typ = entry_or_table.typ
      self.row_bytes = entry_or_table.row_bytes
      self.table = entry_or_table.table
      if hasattr(entry_or_table, "rows"):
        self.rows = entry_or_table.rows
    else:
      data, (n_rows, self.width), self.typ = entry_or_table
      self.data = data
      self.row_bytes = data.nbytes() // n_rows
      self.table = data._buffer().as_memoryview(allow_zero_copy=True)

    filename, self._base_offset = _extract_disk_backing(self.data)
    self._fd: int | None = os.open(filename, os.O_RDONLY) if filename is not None else None
    self._workers = max(1, int(workers))
    self._pool: ThreadPoolExecutor | None = (
      ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="ple-pread")
      if (self._fd is not None and self._workers > 1)
      else None
    )

    self._inflight: dict[int, Future[dict[int, bytes]]] = {}
    self._hits = 0
    self._misses = 0
    self._prefetch_hits = 0

    if cache_mb > 0:
      est_slots = (cache_mb * 1024 * 1024) // (self.row_bytes + 8)
      n_slots = 1 << max(1, est_slots.bit_length() - 1)
      self._mask = n_slots - 1
      self._tags = array.array("Q", [_EMPTY_TAG]) * n_slots
      self._cache_buf = bytearray(n_slots * self.row_bytes)
      self._cache_mv = memoryview(self._cache_buf)
    else:
      self._mask = 0
      self._tags = None
      self._cache_buf = None
      self._cache_mv = None

    self._finalizer = weakref.finalize(self, _cleanup_resources, self._fd, self._pool)

  def _submit_batches(self, unique_rids: list[int]) -> list[tuple[list[int], Future[dict[int, bytes]]]]:
    pool = self._pool
    fd = self._fd
    assert pool is not None and fd is not None
    rb = self.row_bytes
    base = self._base_offset
    n = len(unique_rids)
    rids_sorted = sorted(unique_rids) if n > 1 else unique_rids
    n_batches = min(n, self._workers)
    batches: list[tuple[list[int], Future[dict[int, bytes]]]] = []
    q, rem = divmod(n, n_batches)
    pos = 0
    for bi in range(n_batches):
      sz = q + (1 if bi < rem else 0)
      chunk = rids_sorted[pos : pos + sz]
      pos += sz
      batches.append((chunk, pool.submit(_pread_batch, fd, rb, base, chunk)))
    return batches

  def _fetch_rows(self, unique_rids: list[int]) -> dict[int, bytes]:
    rb = self.row_bytes
    fd = self._fd
    if fd is None:
      tbl = self.table
      return {rid: bytes(tbl[rid * rb : (rid + 1) * rb]) for rid in unique_rids}
    base = self._base_offset
    if len(unique_rids) <= 1 or self._pool is None:
      return {rid: _pread_exact(fd, rb, base + rid * rb) for rid in unique_rids}
    out: dict[int, bytes] = {}
    for _, fut in self._submit_batches(unique_rids):
      out.update(fut.result())
    return out

  def prefetch_ids(self, ids: list[list[int]]) -> int:
    """Asynchronously submit batched NVMe pread futures (<= workers futures) to overlap with GPU prefill!"""
    pool = self._pool
    fd = self._fd
    if pool is None or fd is None or not ids:
      return 0
    tags = self._tags
    mask = self._mask
    inflight = self._inflight
    to_fetch: dict[int, None] = {}
    if tags is not None:
      for slot in ids:
        for rid in slot:
          if rid in inflight or rid in to_fetch:
            continue
          cslot = ((rid * _HASH_MULT) >> 32) & mask
          if tags[cslot] == rid:
            continue
          to_fetch[rid] = None
    else:
      for slot in ids:
        for rid in slot:
          if rid not in inflight and rid not in to_fetch:
            to_fetch[rid] = None
    if not to_fetch:
      return 0
    rids = list(to_fetch.keys())
    for chunk, fut in self._submit_batches(rids):
      for rid in chunk:
        inflight[rid] = fut
    return len(rids)

  def prefetch_range(self, ple_cfg: Any, tokens: list[int], start_pos: int, n_toks: int) -> int:
    """Compute PLE n-gram row IDs for tokens[start_pos : start_pos + n_toks] and prefetch them asynchronously."""
    if n_toks <= 0 or self._pool is None or self._fd is None:
      return 0
    return self.prefetch_ids(compute_ple_row_ids(ple_cfg, tokens, start_pos, n_toks))

  def drain_inflight(self) -> None:
    """Populate cache from any completed background prefetches and clear stale futures."""
    if not self._inflight:
      return
    tags = self._tags
    mask = self._mask
    cache_mv = self._cache_mv
    rb = self.row_bytes
    seen_done: set[Future[dict[int, bytes]]] = set()
    for fut in list(self._inflight.values()):
      if fut.done():
        seen_done.add(fut)
    for fut in seen_done:
      try:
        batch = fut.result()
      except Exception:
        batch = {}
      for rid, row_data in batch.items():
        if self._inflight.get(rid) is fut:
          self._inflight.pop(rid, None)
        if tags is not None and cache_mv is not None:
          cslot = ((rid * _HASH_MULT) >> 32) & mask
          coff = cslot * rb
          cache_mv[coff : coff + rb] = row_data
          tags[cslot] = rid

  def write(self, start: int, ids: list[list[int]], slots: int) -> None:
    if not ids:
      return
    n_heads = len(ids[0])
    rb = self.row_bytes
    if not hasattr(self, "rows") or int(self.rows.shape[0]) < slots:
      self.rows = Tensor.empty(slots, n_heads, rb, dtype=dtypes.uint8, device="CPU").realize()
    out_mv = self.rows._buffer().as_memoryview(allow_zero_copy=True)
    out_base = start * n_heads * rb
    flat_ids = [rid for slot in ids for rid in slot]

    inflight = self._inflight
    tags = self._tags
    if tags is None:
      uniq = list(dict.fromkeys(flat_ids))
      ready: dict[int, bytes] = {}
      inflight_futs: set[Future[dict[int, bytes]]] = set()
      need_fetch: list[int] = []
      for rid in uniq:
        fut = inflight.get(rid)
        if fut is not None:
          inflight_futs.add(fut)
          self._prefetch_hits += 1
        else:
          need_fetch.append(rid)
      miss_batches = self._submit_batches(need_fetch) if (need_fetch and self._fd is not None and self._pool is not None and len(need_fetch) > 1) else None
      for fut in inflight_futs:
        batch = fut.result()
        for rid_b in batch:
          if inflight.get(rid_b) is fut:
            inflight.pop(rid_b, None)
        ready.update(batch)
      if miss_batches is not None:
        for _, fut in miss_batches:
          ready.update(fut.result())
      elif need_fetch:
        ready.update(self._fetch_rows(need_fetch))
      self._misses += len(flat_ids)
      for idx, rid in enumerate(flat_ids):
        off = out_base + idx * rb
        out_mv[off : off + rb] = ready[rid]
      return

    mask = self._mask
    cache_mv = self._cache_mv
    assert cache_mv is not None
    misses: list[tuple[int, int, int]] = []
    need_fetch_map: dict[int, None] = {}
    inflight_futs: set[Future[dict[int, bytes]]] = set()
    inflight_rids: set[int] = set()
    hits = 0

    for idx, rid in enumerate(flat_ids):
      cslot = ((rid * _HASH_MULT) >> 32) & mask
      if tags[cslot] == rid:
        hits += 1
        off = out_base + idx * rb
        coff = cslot * rb
        out_mv[off : off + rb] = cache_mv[coff : coff + rb]
      else:
        misses.append((idx, rid, cslot))
        if rid not in inflight_rids and rid not in need_fetch_map:
          fut = inflight.get(rid)
          if fut is not None:
            inflight_futs.add(fut)
            inflight_rids.add(rid)
          else:
            need_fetch_map[rid] = None

    self._hits += hits
    self._misses += len(misses)
    if not misses:
      return

    fetched: dict[int, bytes] = {}
    pool = self._pool
    fd = self._fd
    miss_batches: list[tuple[list[int], Future[dict[int, bytes]]]] | None = None
    if need_fetch_map:
      need_list = list(need_fetch_map.keys())
      if fd is None:
        tbl = self.table
        for rid in need_list:
          fetched[rid] = bytes(tbl[rid * rb : (rid + 1) * rb])
      elif pool is None or len(need_list) == 1:
        base = self._base_offset
        for rid in need_list:
          fetched[rid] = _pread_exact(fd, rb, base + rid * rb)
      else:
        miss_batches = self._submit_batches(need_list)

    self._prefetch_hits += len(inflight_rids)
    for fut in inflight_futs:
      batch = fut.result()
      for rid_b, data_b in batch.items():
        if inflight.get(rid_b) is fut:
          inflight.pop(rid_b, None)
        if rid_b not in inflight_rids:
          cslot_b = ((rid_b * _HASH_MULT) >> 32) & mask
          coff_b = cslot_b * rb
          cache_mv[coff_b : coff_b + rb] = data_b
          tags[cslot_b] = rid_b
        else:
          fetched[rid_b] = data_b
    if miss_batches is not None:
      for _, fut in miss_batches:
        fetched.update(fut.result())

    for idx, rid, cslot in misses:
      row_data = fetched[rid]
      coff = cslot * rb
      cache_mv[coff : coff + rb] = row_data
      tags[cslot] = rid
      off = out_base + idx * rb
      out_mv[off : off + rb] = row_data

  def read(self, start: int | UOp, n: int, device: str | tuple[str, ...] | None) -> Tensor:
    return ggml_data_to_tensor(self.rows[start : start + n].to(device).flatten(), n * int(self.rows.shape[1]) * self.width, self.typ)

  def stats(self) -> dict[str, Any]:
    total = self._hits + self._misses
    return {
      "hits": self._hits,
      "misses": self._misses,
      "prefetch_hits": self._prefetch_hits,
      "hit_rate": self._hits / total if total > 0 else 0.0,
      "slots": (self._mask + 1) if self._tags is not None else 0,
      "cache_mib": (len(self._cache_buf) + len(self._tags) * 8) / 1048576 if self._tags is not None else 0.0,
      "workers": self._workers if self._pool is not None else 1,
      "pread": self._fd is not None,
    }

  def close(self) -> None:
    self._inflight.clear()
    self._finalizer()


def install_ple_cache(model: Any, *, cache_mb: int = 20, workers: int = 24) -> list[CachedGGUFPackedTable]:
  """Replace `model.blk[i].ple.table` with CachedGGUFPackedTable for every PLE layer."""
  installed: list[CachedGGUFPackedTable] = []
  ple_cfg = getattr(model.config, "ple", None)
  if ple_cfg is None:
    return installed
  for i in ple_cfg.layers:
    ple = model.blk[i].ple
    if isinstance(ple.table, CachedGGUFPackedTable):
      installed.append(ple.table)
      continue
    cached = CachedGGUFPackedTable(ple.table, cache_mb=cache_mb, workers=workers)
    ple.table = cached
    installed.append(cached)
  return installed
