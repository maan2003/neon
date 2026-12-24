"""NVMe io_uring & O_DIRECT pread-pool streamer + 3-tier MoE expert cache for NemoChonk.

Pure-Python stdlib + ctypes wrapper around `csrc/libnemo_nvme.so` (auto-compiled
from `csrc/nemo_nvme.c` on first import if missing or stale).

Locked packed MoE expert slot ABI (`sc_3.12bpw`, K=3, latent=768, hidden=4096):
  - `OFF_W1_TRELLIS = 0`         (`1,179,648` B, `[48, 256, 48]` int16)
  - `OFF_W2_TRELLIS = 1,179,648` (`1,179,648` B, `[256, 48, 48]` int16)
  - `OFF_W1_SUH     = 2,359,296` (`1,536` B, `[768]` fp16)
  - `OFF_W1_SVH     = 2,360,832` (`8,192` B, `[4096]` fp16)
  - `OFF_W2_SUH     = 2,369,024` (`8,192` B, `[4096]` fp16)
  - `OFF_W2_SVH     = 2,377,216` (`1,536` B, `[768]` fp16)
  - `EXPERT_RAW_BYTES  = 2,378,752`
  - `EXPERT_SLOT_BYTES = 2,379,776` (`581 * 4096`, 4K page-aligned for O_DIRECT)

Run self-test:
  python3 nvme_streamer.py --test
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import ctypes
from dataclasses import dataclass, field
import glob
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Any, Callable, NamedTuple, Sequence

# ---------------------------------------------------------------------------
# Locked Expert Slot ABI (shared with pack_experts.py & HIP kernels)
# ---------------------------------------------------------------------------
NUM_MOE_LAYERS = 28
EXPERTS_PER_LAYER = 512
TOTAL_EXPERTS = NUM_MOE_LAYERS * EXPERTS_PER_LAYER  # 14,336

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
EXPERT_SLOT_BYTES = 2_379_776             # 581 * 4096 (K=3.0)
EXPERT_RAW_BYTES_K2 = 1_592_320
EXPERT_SLOT_BYTES_K2 = 1_593_344          # 389 * 4096 (K=2.0)

assert OFF_W2_TRELLIS == OFF_W1_TRELLIS + W1_TRELLIS_BYTES
assert OFF_W1_SUH == OFF_W2_TRELLIS + W2_TRELLIS_BYTES
assert OFF_W1_SVH == OFF_W1_SUH + W1_SUH_BYTES
assert OFF_W2_SUH == OFF_W1_SVH + W1_SVH_BYTES
assert OFF_W2_SVH == OFF_W2_SUH + W2_SUH_BYTES
assert EXPERT_RAW_BYTES == OFF_W2_SVH + W2_SVH_BYTES
assert EXPERT_SLOT_BYTES == ((EXPERT_RAW_BYTES + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE


def expert_slot_index(
    moe_layer_idx: int,
    eid: int,
    experts_per_layer: int = EXPERTS_PER_LAYER,
) -> int:
  """Return flat slot index in `experts.bin` for `(moe_layer_idx, eid)`."""
  return moe_layer_idx * experts_per_layer + eid


# ---------------------------------------------------------------------------
# Auto-build & ctypes binding for libnemo_nvme.so
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_CSRC_PATH = _THIS_DIR / "csrc" / "nemo_nvme.c"
_SO_PATH = _THIS_DIR / "csrc" / "libnemo_nvme.so"
_LIB: ctypes.CDLL | None = None


def _find_compiler() -> str:
  import platform
  host_arch = platform.machine()

  def _is_native_cc(cc_path: str) -> bool:
    try:
      r = subprocess.run([cc_path, "-dumpmachine"], capture_output=True, text=True, timeout=5)
      if r.returncode != 0:
        return False
      return host_arch in r.stdout.strip()
    except Exception:
      return False

  env_cc = os.environ.get("CC")
  if env_cc and shutil.which(env_cc):
    return env_cc
  # On NixOS, prefer native wrapped compilers over unwrapped /nix/store/*-clang-*/bin/clang (no libc headers!)
  for cand in ("gcc", "cc", "clang"):
    p = shutil.which(cand)
    if p and not (p.startswith("/nix/store/") and "-wrapper-" not in p) and _is_native_cc(p):
      return p
  # NixOS fallback: search native wrapped toolchains in /nix/store (skip cross-compilers like aarch64!).
  for pattern in (
      "/nix/store/*-gcc-wrapper-*/bin/gcc",
      "/nix/store/*-clang-wrapper-*/bin/clang",
  ):
    for p in reversed(sorted(glob.glob(pattern))):
      if _is_native_cc(p):
        return p
  for cand in ("gcc", "clang", "cc"):
    p = shutil.which(cand)
    if p:
      return p
  raise RuntimeError(
      "Could not find a C compiler (gcc/clang) to build libnemo_nvme.so; "
      "set CC=/path/to/gcc or clang."
  )


def _ensure_shared_lib(force_rebuild: bool = False) -> Path:
  if not _CSRC_PATH.exists():
    if _SO_PATH.exists() and not force_rebuild:
      return _SO_PATH
    raise FileNotFoundError(f"Missing C source file: {_CSRC_PATH}")

  need_build = force_rebuild or not _SO_PATH.exists()
  if not need_build:
    need_build = _CSRC_PATH.stat().st_mtime > _SO_PATH.stat().st_mtime

  if not need_build:
    return _SO_PATH

  cc = _find_compiler()
  out_dir = _SO_PATH.parent
  if not os.access(out_dir, os.W_OK):
    out_dir = Path(tempfile.gettempdir())
  target_so = out_dir / "libnemo_nvme.so"
  tmp_so = out_dir / f"libnemo_nvme.so.tmp.{os.getpid()}"

  cmd = [
      cc,
      "-O3",
      "-std=c11",
      "-Wall",
      "-Wextra",
      "-fPIC",
      "-shared",
      "-pthread",
      str(_CSRC_PATH),
      "-o",
      str(tmp_so),
  ]
  try:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
      raise RuntimeError(
          f"Failed to compile {_CSRC_PATH} with {cc}:\n"
          f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
      )
    os.replace(tmp_so, target_so)
  finally:
    if tmp_so.exists():
      try:
        tmp_so.unlink()
      except OSError:
        pass
  return target_so


def _load_lib(force_rebuild: bool = False) -> ctypes.CDLL:
  global _LIB
  if _LIB is not None and not force_rebuild:
    return _LIB
  so_path = _ensure_shared_lib(force_rebuild=force_rebuild)
  lib = ctypes.CDLL(str(so_path), use_errno=True)

  lib.nemo_nvme_open.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
  lib.nemo_nvme_open.restype = ctypes.c_void_p

  lib.nemo_nvme_close.argtypes = [ctypes.c_void_p]
  lib.nemo_nvme_close.restype = None

  lib.nemo_nvme_backend.argtypes = [ctypes.c_void_p]
  lib.nemo_nvme_backend.restype = ctypes.c_char_p

  lib.nemo_nvme_is_direct.argtypes = [ctypes.c_void_p]
  lib.nemo_nvme_is_direct.restype = ctypes.c_int

  lib.nemo_nvme_num_threads.argtypes = [ctypes.c_void_p]
  lib.nemo_nvme_num_threads.restype = ctypes.c_int

  lib.nemo_nvme_submit_batch.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_uint64),
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.c_int,
  ]
  lib.nemo_nvme_submit_batch.restype = ctypes.c_uint64

  lib.nemo_nvme_wait_batch.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
  lib.nemo_nvme_wait_batch.restype = ctypes.c_int

  lib.nemo_nvme_poll_batch.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
  lib.nemo_nvme_poll_batch.restype = ctypes.c_int

  lib.nemo_nvme_alloc_aligned.argtypes = [ctypes.c_size_t]
  lib.nemo_nvme_alloc_aligned.restype = ctypes.c_void_p

  lib.nemo_nvme_free_aligned.argtypes = [ctypes.c_void_p]
  lib.nemo_nvme_free_aligned.restype = None

  _LIB = lib
  return lib


# Auto-compile & load on first import as requested.
_load_lib()


# ---------------------------------------------------------------------------
# 4096-byte aligned host buffer wrapper
# ---------------------------------------------------------------------------
class AlignedBuffer:
  """4096-byte page-aligned host memory buffer backed by `nemo_nvme_alloc_aligned`."""

  __slots__ = ("_lib", "_ptr", "nbytes")

  def __init__(self, nbytes: int):
    if nbytes <= 0:
      raise ValueError(f"nbytes must be > 0, got {nbytes}")
    lib = _load_lib()
    ptr = lib.nemo_nvme_alloc_aligned(nbytes)
    if not ptr:
      err = ctypes.get_errno()
      raise MemoryError(f"nemo_nvme_alloc_aligned({nbytes}) failed: {os.strerror(err)}")
    self._lib = lib
    self._ptr: int = int(ptr)
    self.nbytes: int = int(nbytes)

  @property
  def addr(self) -> int:
    if not self._ptr:
      raise ValueError("AlignedBuffer has been freed")
    return self._ptr

  def slot_addr(self, slot_idx: int, slot_bytes: int = EXPERT_SLOT_BYTES) -> int:
    off = slot_idx * slot_bytes
    if off < 0 or off + slot_bytes > self.nbytes:
      raise IndexError(f"slot {slot_idx} (bytes {off}..{off + slot_bytes}) out of bounds ({self.nbytes})")
    return self.addr + off

  def memoryview(self, offset: int = 0, size: int | None = None) -> memoryview:
    if size is None:
      size = self.nbytes - offset
    if offset < 0 or size < 0 or offset + size > self.nbytes:
      raise IndexError(f"slice [{offset}:{offset + size}] out of bounds ({self.nbytes})")
    arr_t = ctypes.c_uint8 * size
    return memoryview(arr_t.from_address(self.addr + offset))

  def as_bytes(self, offset: int = 0, size: int | None = None) -> bytes:
    if size is None:
      size = self.nbytes - offset
    if offset < 0 or size < 0 or offset + size > self.nbytes:
      raise IndexError(f"slice [{offset}:{offset + size}] out of bounds ({self.nbytes})")
    return ctypes.string_at(self.addr + offset, size)

  def free(self) -> None:
    ptr = getattr(self, "_ptr", 0)
    if ptr:
      self._ptr = 0
      self._lib.nemo_nvme_free_aligned(ctypes.c_void_p(ptr))

  def __enter__(self) -> AlignedBuffer:
    return self

  def __exit__(self, *_exc: Any) -> None:
    self.free()

  def __del__(self) -> None:
    try:
      self.free()
    except Exception:
      pass


def alloc_aligned(nbytes: int) -> AlignedBuffer:
  return AlignedBuffer(nbytes)


# ---------------------------------------------------------------------------
# NvmeExpertStreamer
# ---------------------------------------------------------------------------
class NvmeExpertStreamer:
  """Async NVMe expert slot batch streamer backed by `libnemo_nvme.so`."""

  def __init__(
      self,
      path: str | os.PathLike[str],
      slot_bytes: int = EXPERT_SLOT_BYTES,
      n_threads: int = 12,
      prefer_uring: bool = True,
  ):
    self._lib = _load_lib()
    self.path = os.fspath(path)
    self.slot_bytes = int(slot_bytes)
    ctx = self._lib.nemo_nvme_open(
        self.path.encode("utf-8"),
        self.slot_bytes,
        int(n_threads),
        1 if prefer_uring else 0,
    )
    if not ctx:
      err = ctypes.get_errno()
      raise OSError(err, os.strerror(err), self.path)
    self._ctx: int = int(ctx)

  @property
  def backend(self) -> str:
    if not self._ctx:
      return "closed"
    raw = self._lib.nemo_nvme_backend(ctypes.c_void_p(self._ctx))
    return raw.decode("ascii") if raw else "unknown"

  @property
  def is_direct(self) -> bool:
    if not self._ctx:
      return False
    return bool(self._lib.nemo_nvme_is_direct(ctypes.c_void_p(self._ctx)))

  @property
  def num_threads(self) -> int:
    if not self._ctx:
      return 0
    return int(self._lib.nemo_nvme_num_threads(ctypes.c_void_p(self._ctx)))

  def submit_batch(self, slots: Sequence[int], dst_addrs: Sequence[int]) -> int:
    """Non-blocking batch submit. Returns a `batch_id` handle for `wait_batch`/`poll_batch`."""
    if not self._ctx:
      raise RuntimeError("NvmeExpertStreamer is closed")
    n = len(slots)
    if n != len(dst_addrs):
      raise ValueError(f"slots length ({n}) != dst_addrs length ({len(dst_addrs)})")
    if n == 0:
      bid = int(self._lib.nemo_nvme_submit_batch(ctypes.c_void_p(self._ctx), None, None, 0))
    else:
      c_slots = (ctypes.c_uint64 * n)(*slots)
      c_dsts = (ctypes.c_void_p * n)(*dst_addrs)
      bid = int(self._lib.nemo_nvme_submit_batch(ctypes.c_void_p(self._ctx), c_slots, c_dsts, n))
    if bid == 0:
      err = ctypes.get_errno()
      raise OSError(err, os.strerror(err))
    return bid

  def poll_batch(self, bid: int) -> bool:
    """Non-blocking completion check: True if done, False if still in-flight, raises OSError on error."""
    if not self._ctx:
      raise RuntimeError("NvmeExpertStreamer is closed")
    rc = int(self._lib.nemo_nvme_poll_batch(ctypes.c_void_p(self._ctx), int(bid)))
    if rc < 0:
      raise OSError(-rc, os.strerror(-rc))
    return rc == 1

  def wait_batch(self, bid: int) -> None:
    """Block until all reads in `bid` finish (reaps batch slot). Raises OSError on failure."""
    if not self._ctx:
      raise RuntimeError("NvmeExpertStreamer is closed")
    rc = int(self._lib.nemo_nvme_wait_batch(ctypes.c_void_p(self._ctx), int(bid)))
    if rc < 0:
      raise OSError(-rc, os.strerror(-rc))

  def read_batch(self, slots: Sequence[int], dst_addrs: Sequence[int]) -> None:
    """Convenience synchronous submit + wait."""
    bid = self.submit_batch(slots, dst_addrs)
    self.wait_batch(bid)

  def close(self) -> None:
    ctx = getattr(self, "_ctx", 0)
    if ctx:
      self._ctx = 0
      self._lib.nemo_nvme_close(ctypes.c_void_p(ctx))

  def __enter__(self) -> NvmeExpertStreamer:
    return self

  def __exit__(self, *_exc: Any) -> None:
    self.close()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass


# ---------------------------------------------------------------------------
# ThreeTierExpertCache (Tier 0 AMD:0 VRAM / Tier 1 AMD:1 DDR5 / Tier 2 NVMe)
# ---------------------------------------------------------------------------
class ExpertSlotRef(NamedTuple):
  """Resolved location for a single expert in a planned MoE layer."""
  eid: int
  slot: int
  addr: int


@dataclass
class _HeatEntry:
  freq: int = 0
  last_tick: int = 0


@dataclass
class LayerPrefetchHandle:
  """In-flight handle returned by `plan_layer` / `prefetch_layer_async`.

  Holds pinned Tier-0, Tier-1, and bounce slots until `finish_layer(handle)` is
  called, allowing `shortcut_moe_pos1` lookahead to overlap NVMe DMA with the
  mixer without evicting slots needed by the active layer.
  """
  moe_layer: int
  unique_eids: tuple[int, ...]
  tier0_hits: list[ExpertSlotRef]
  tier1_hits: list[ExpertSlotRef]
  tier2_misses: list[ExpertSlotRef]
  batch_id: int | None
  bounce_slots: list[int]
  pinned_tier0: list[tuple[int, int]]
  pinned_tier1: list[tuple[int, int]]
  submit_ns: int = 0
  wait_ns: int = 0
  waited: bool = False
  finished: bool = False
  spec_batch_counts: dict[int, int] = field(default_factory=dict)
  _tier_map: dict[int, tuple[int, int, int]] = field(default_factory=dict, repr=False)

  def resolve_map(self) -> dict[int, tuple[int, int, int]]:
    """Return `eid -> (tier, slot, addr)` for every unique expert in this layer."""
    if not self._tier_map:
      m: dict[int, tuple[int, int, int]] = {}
      for ref in self.tier0_hits:
        m[ref.eid] = (0, ref.slot, ref.addr)
      for ref in self.tier1_hits:
        m[ref.eid] = (1, ref.slot, ref.addr)
      for ref in self.tier2_misses:
        m[ref.eid] = (2, ref.slot, ref.addr)
      self._tier_map = m
    return self._tier_map


class ThreeTierExpertCache:
  """3-tier MoE expert cache with LRU/LFU heat tracking and async lookahead.

  Tiers:
    - Tier 0 (`AMD:0` VRAM): fast resident slots tracked by slot index & base addr.
    - Tier 1 (`AMD:1` DDR5 host-pinned): large resident pool readable directly by
      `AMD:1` or `AMD:0` over PCIe.
    - Tier 2 (`NvmeExpertStreamer`): async NVMe reads landing directly into
      4K-aligned host-pinned bounce slots (ZERO extra memcpy to execute MoE!).

  Unified zero-copy host pool mode (default when `tier1_base_addr` and
  `bounce_base_addr` are not passed separately, or when `host_pool_base_addr` is
  supplied from an `AMD:1` host-pinned allocation):
    - Tier 1 and Tier 2 bounce share `(tier1_capacity + bounce_capacity)` 4K-aligned
      physical slots.
    - Promoting a hot Tier-2 miss into Tier 1 on `finish_layer` is an O(1) slot
      ownership swap with ZERO memcpy!

  Lookahead usage (`shortcut_moe_pos1`):
    ```python
    handle = cache.prefetch_layer_async(moe_layer, predicted_eids)  # before mixer
    # ... run mixer (GDP / Sparse MQA) on GPU while NVMe DMA runs in background ...
    cache.wait_layer(handle)                                        # right before MoE
    # ... execute MoE reading directly from tier0/tier1/bounce addrs ...
    cache.finish_layer(handle)                                      # release & promote
    ```
  """

  def __init__(
      self,
      streamer: NvmeExpertStreamer,
      *,
      tier0_capacity: int = 0,
      tier1_capacity: int = 256,
      bounce_capacity: int = 64,
      slot_bytes: int | None = None,
      tier0_slot_bytes: int | None = None,
      experts_per_layer: int = EXPERTS_PER_LAYER,
      tier0_base_addr: int = 0,
      tier1_base_addr: int | None = None,
      bounce_base_addr: int | None = None,
      host_pool_base_addr: int | None = None,
      promote_min_hits: int = 2,
      heat_decay_interval: int = 16384,
      eviction_policy: str = "lru",
      auto_promote_tier1: bool = True,
      host_memcpy_promote: bool = True,
      promote_copy_fn: Callable[[int, int, int], None] | None = None,
  ):
    if tier0_capacity < 0 or tier1_capacity < 0 or bounce_capacity <= 0:
      raise ValueError(
          f"Invalid capacities: tier0={tier0_capacity}, tier1={tier1_capacity}, bounce={bounce_capacity}"
      )
    if eviction_policy not in ("lru", "lfu"):
      raise ValueError(f"Unsupported eviction_policy={eviction_policy!r} (expected 'lru' or 'lfu')")
    self.streamer = streamer
    self.slot_bytes = int(slot_bytes if slot_bytes is not None else streamer.slot_bytes)
    self.tier0_slot_bytes = int(tier0_slot_bytes if tier0_slot_bytes is not None else self.slot_bytes)
    self.experts_per_layer = int(experts_per_layer)
    self.tier0_capacity = int(tier0_capacity)
    self.tier1_capacity = int(tier1_capacity)
    self.bounce_capacity = int(bounce_capacity)
    self.tier0_base_addr = int(tier0_base_addr)
    self.eviction_policy = eviction_policy
    self.promote_min_hits = max(1, int(promote_min_hits))
    self.heat_decay_interval = max(64, int(heat_decay_interval))
    self.auto_promote_tier1 = bool(auto_promote_tier1)
    self.defer_heat = False
    self.host_memcpy_promote = bool(host_memcpy_promote)
    self.promote_copy_fn = promote_copy_fn

    self._owned_buffers: list[AlignedBuffer] = []

    # Determine unified vs separate host-pinned memory layout.
    if host_pool_base_addr is not None or (tier1_base_addr is None and bounce_base_addr is None):
      self._unified_host_pool = True
      total_host_slots = self.tier1_capacity + self.bounce_capacity
      if host_pool_base_addr is not None:
        if (host_pool_base_addr & (PAGE_SIZE - 1)) != 0:
          raise ValueError(f"host_pool_base_addr (0x{host_pool_base_addr:x}) must be 4096-byte aligned")
        self._host_pool_base = int(host_pool_base_addr)
      else:
        buf = AlignedBuffer(total_host_slots * self.slot_bytes)
        self._owned_buffers.append(buf)
        self._host_pool_base = buf.addr
      self.tier1_base_addr = self._host_pool_base
      self.bounce_base_addr = self._host_pool_base
      self._free_bounce_slots: list[int] = list(range(total_host_slots - 1, -1, -1))
      self._free_tier1_slots: list[int] = []  # unused in unified mode
    else:
      self._unified_host_pool = False
      if tier1_base_addr is None:
        if self.tier1_capacity > 0:
          t1_buf = AlignedBuffer(self.tier1_capacity * self.slot_bytes)
          self._owned_buffers.append(t1_buf)
          self.tier1_base_addr = t1_buf.addr
        else:
          self.tier1_base_addr = 0
      else:
        self.tier1_base_addr = int(tier1_base_addr)

      if bounce_base_addr is None:
        b_buf = AlignedBuffer(self.bounce_capacity * self.slot_bytes)
        self._owned_buffers.append(b_buf)
        self.bounce_base_addr = b_buf.addr
      else:
        self.bounce_base_addr = int(bounce_base_addr)

      self._host_pool_base = self.bounce_base_addr
      self._free_tier1_slots = list(range(self.tier1_capacity - 1, -1, -1))
      self._free_bounce_slots = list(range(self.bounce_capacity - 1, -1, -1))

    # Tier 0 & Tier 1 slot tables: OrderedDict for O(1) step-granular LRU eviction!
    self._tier0_map: OrderedDict[tuple[int, int], int] = OrderedDict()
    self._tier0_rev: dict[int, tuple[int, int]] = {}
    self._free_tier0_slots: list[int] = list(range(self.tier0_capacity - 1, -1, -1))

    self._tier1_map: OrderedDict[tuple[int, int], int] = OrderedDict()
    self._tier1_rev: dict[int, tuple[int, int]] = {}
    self._tier1_buckets: dict[int, OrderedDict[tuple[int, int], int]] = {}
    self._tier1_key_bucket: dict[tuple[int, int], int] = {}

    # Pin refcounts so concurrent lookahead never evicts an in-flight expert.
    self._tier0_pins: dict[tuple[int, int], int] = {}
    self._tier1_pins: dict[tuple[int, int], int] = {}

    # Step-granular recency + optional LFU heat tracker (single token = same recency wave!).
    self._heat: dict[tuple[int, int], _HeatEntry] = {}
    self._step_id: int = 1
    self._tick: int = 0

    # Counters / telemetry.
    self._stat_tier0_hits = 0
    self._stat_tier1_hits = 0
    self._stat_tier2_misses = 0
    self._stat_tier0_evictions = 0
    self._stat_tier1_evictions = 0
    self._stat_tier1_promotions = 0
    self._stat_nvme_bytes = 0

    # Cross-layer speculative prefetch state (keyed by (packed_ml, eid) -> (bslot, batch_id)).
    self._spec_inflight: dict[tuple[int, int], tuple[int, int]] = {}
    self._spec_by_layer: dict[int, set[int]] = {}
    self._spec_batch_waited: set[int] = set()
    self._spec_batch_refs: dict[int, int] = {}
    self._spec_zombies: list[tuple[int, int]] = []
    self._stat_spec_submitted = 0
    self._stat_spec_hits = 0
    self._stat_spec_wasted = 0

  @property
  def unified_host_pool(self) -> bool:
    return self._unified_host_pool

  def tier0_slot_addr(self, slot: int) -> int:
    return self.tier0_base_addr + slot * self.tier0_slot_bytes

  def tier1_slot_addr(self, slot: int) -> int:
    return self.tier1_base_addr + slot * self.slot_bytes

  def bounce_slot_addr(self, slot: int) -> int:
    return self.bounce_base_addr + slot * self.slot_bytes

  def begin_step(self) -> int:
    """Advance step-level recency wave once per decode/verify token step (all experts in a token share recency)."""
    self._step_id += 1
    return self._step_id

  def _t1_bucket_add(self, key: tuple[int, int], slot: int) -> None:
    ent = self._heat.get(key)
    f = min(ent.freq, 64) if ent is not None else 0
    bkt = self._tier1_buckets.get(f)
    if bkt is None:
      bkt = OrderedDict()
      self._tier1_buckets[f] = bkt
    bkt[key] = slot
    self._tier1_key_bucket[key] = f

  def _t1_bucket_remove(self, key: tuple[int, int]) -> None:
    f = self._tier1_key_bucket.pop(key, None)
    if f is not None:
      bkt = self._tier1_buckets.get(f)
      if bkt is not None:
        bkt.pop(key, None)
        if not bkt:
          del self._tier1_buckets[f]

  def _t1_bucket_update(self, key: tuple[int, int], new_f: int) -> None:
    bf = new_f if new_f < 64 else 64
    old_f = self._tier1_key_bucket.get(key)
    if old_f is None or old_f == bf:
      return
    old_bkt = self._tier1_buckets.get(old_f)
    if old_bkt is None:
      return
    slot = old_bkt.pop(key, None)
    if slot is None:
      return
    if not old_bkt:
      del self._tier1_buckets[old_f]
    new_bkt = self._tier1_buckets.get(bf)
    if new_bkt is None:
      new_bkt = OrderedDict()
      self._tier1_buckets[bf] = new_bkt
    new_bkt[key] = slot
    self._tier1_key_bucket[key] = bf

  def _t1_buckets_rebuild(self) -> None:
    self._tier1_buckets.clear()
    self._tier1_key_bucket.clear()
    for key, slot in self._tier1_map.items():
      self._t1_bucket_add(key, slot)

  def _touch_heat(self, key: tuple[int, int]) -> _HeatEntry:
    self._tick += 1
    if (self._tick % self.heat_decay_interval) == 0:
      for ent in self._heat.values():
        ent.freq >>= 1
      if self._tier1_map:
        self._t1_buckets_rebuild()
    ent = self._heat.get(key)
    step_now = self._step_id
    if ent is None:
      ent = _HeatEntry(freq=1, last_tick=step_now)
      self._heat[key] = ent
    else:
      ent.freq += 1
      # Only refresh OrderedDict MRU position once per step wave when using LRU!
      if ent.last_tick != step_now:
        ent.last_tick = step_now
        if self.eviction_policy == "lru":
          if key in self._tier0_map:
            self._tier0_map.move_to_end(key)
          elif key in self._tier1_map:
            self._tier1_map.move_to_end(key)
    if key in self._tier1_key_bucket:
      self._t1_bucket_update(key, ent.freq)
    return ent

  def _heat_score(self, key: tuple[int, int]) -> tuple[int, int]:
    ent = self._heat.get(key)
    if ent is None:
      return (0, 0)
    if self.eviction_policy == "lru":
      return (ent.last_tick, ent.freq)
    return (ent.freq, ent.last_tick)

  def _select_victim(
      self,
      table: OrderedDict[tuple[int, int], int],
      pins: dict[tuple[int, int], int],
      *,
      max_cand_freq: int | None = None,
  ) -> tuple[tuple[int, int], int, tuple[int, int]] | None:
    if self.eviction_policy == "lru":
      # O(1) bounded-scan TinyLFU-LRU: inspect up to 16 coldest LRU entries and pick the lowest-freq unpinned victim!
      best: tuple[tuple[int, int], int, tuple[int, int]] | None = None
      best_freq = 1 << 30
      checked = 0
      for key, slot in table.items():
        if pins.get(key, 0) > 0:
          continue
        ent = self._heat.get(key)
        f = ent.freq if ent is not None else 0
        sc = (ent.last_tick, f) if ent is not None else (0, 0)
        if f < best_freq:
          best_freq = f
          best = (key, slot, sc)
          if max_cand_freq is not None and f <= max_cand_freq and f <= 1:
            return best
        checked += 1
        if checked >= 16:
          break
      return best
    if table is self._tier1_map and self._tier1_buckets:
      for f in sorted(self._tier1_buckets.keys()):
        bkt = self._tier1_buckets[f]
        for key, slot in bkt.items():
          if pins.get(key, 0) > 0:
            continue
          ent = self._heat.get(key)
          sc = (ent.freq, ent.last_tick) if ent is not None else (0, 0)
          return (key, slot, sc)
      return None
    best_key: tuple[int, int] | None = None
    best_slot = -1
    best_score: tuple[int, int] | None = None
    for key, slot in table.items():
      if pins.get(key, 0) > 0:
        continue
      sc = self._heat_score(key)
      if best_score is None or sc < best_score:
        best_score = sc
        best_key = key
        best_slot = slot
    if best_key is None or best_score is None:
      return None
    return (best_key, best_slot, best_score)

  def resident_tier(self, moe_layer: int, eid: int) -> tuple[int, int, int] | None:
    """Return `(tier, slot, addr)` if `(moe_layer, eid)` is cached in Tier 0 or Tier 1."""
    key = (int(moe_layer), int(eid))
    s0 = self._tier0_map.get(key)
    if s0 is not None:
      return (0, s0, self.tier0_slot_addr(s0))
    s1 = self._tier1_map.get(key)
    if s1 is not None:
      return (1, s1, self.tier1_slot_addr(s1))
    return None

  def install_tier0(
      self,
      moe_layer: int,
      eid: int,
      *,
      slot: int | None = None,
  ) -> tuple[int, int, tuple[int, int] | None]:
    """Reserve/assign a Tier-0 (`AMD:0` VRAM) slot for `(moe_layer, eid)`.

    Returns `(slot_idx, addr, evicted_key)`. Evicts the coldest unpinned Tier-0
    expert if Tier 0 is at capacity.
    """
    if self.tier0_capacity <= 0:
      raise RuntimeError("Tier 0 capacity is 0")
    key = (int(moe_layer), int(eid))
    existing = self._tier0_map.get(key)
    if existing is not None:
      return (existing, self.tier0_slot_addr(existing), None)

    evicted: tuple[int, int] | None = None
    if slot is not None:
      if slot < 0 or slot >= self.tier0_capacity:
        raise IndexError(f"Tier 0 slot {slot} out of range [0, {self.tier0_capacity})")
      prev = self._tier0_rev.get(slot)
      if prev is not None:
        if self._tier0_pins.get(prev, 0) > 0:
          raise RuntimeError(f"Tier 0 slot {slot} ({prev}) is pinned by an in-flight layer")
        del self._tier0_map[prev]
        del self._tier0_rev[slot]
        evicted = prev
        self._stat_tier0_evictions += 1
      elif slot in self._free_tier0_slots:
        self._free_tier0_slots.remove(slot)
      chosen = slot
    elif self._free_tier0_slots:
      chosen = self._free_tier0_slots.pop()
    else:
      victim = self._select_victim(self._tier0_map, self._tier0_pins)
      if victim is None:
        raise RuntimeError("All Tier 0 slots are pinned; cannot evict")
      v_key, chosen, _ = victim
      del self._tier0_map[v_key]
      del self._tier0_rev[chosen]
      evicted = v_key
      self._stat_tier0_evictions += 1

    self._tier0_map[key] = chosen
    self._tier0_rev[chosen] = key
    if key not in self._heat:
      self._touch_heat(key)
    return (chosen, self.tier0_slot_addr(chosen), evicted)

  def install_tier1(
      self,
      moe_layer: int,
      eid: int,
      *,
      slot: int | None = None,
  ) -> tuple[int, int, tuple[int, int] | None]:
    """Reserve/assign a Tier-1 (`AMD:1` DDR5) slot for `(moe_layer, eid)`.

    Returns `(slot_idx, addr, evicted_key)`.
    """
    if self.tier1_capacity <= 0:
      raise RuntimeError("Tier 1 capacity is 0")
    key = (int(moe_layer), int(eid))
    existing = self._tier1_map.get(key)
    if existing is not None:
      return (existing, self.tier1_slot_addr(existing), None)

    evicted: tuple[int, int] | None = None
    if slot is not None:
      prev = self._tier1_rev.get(slot)
      if prev is not None:
        if self._tier1_pins.get(prev, 0) > 0:
          raise RuntimeError(f"Tier 1 slot {slot} ({prev}) is pinned by an in-flight layer")
        del self._tier1_map[prev]
        del self._tier1_rev[slot]
        self._t1_bucket_remove(prev)
        evicted = prev
        self._stat_tier1_evictions += 1
      else:
        pool = self._free_bounce_slots if self._unified_host_pool else self._free_tier1_slots
        if slot not in pool:
          raise ValueError(f"Tier 1 slot {slot} is not available")
        pool.remove(slot)
      chosen = slot
    elif len(self._tier1_map) < self.tier1_capacity:
      if self._unified_host_pool:
        if not self._free_bounce_slots:
          raise RuntimeError("No free host pool slots available for Tier 1")
        chosen = self._free_bounce_slots.pop()
      else:
        chosen = self._free_tier1_slots.pop()
    else:
      victim = self._select_victim(self._tier1_map, self._tier1_pins)
      if victim is None:
        raise RuntimeError("All Tier 1 slots are pinned; cannot evict")
      v_key, chosen, _ = victim
      del self._tier1_map[v_key]
      del self._tier1_rev[chosen]
      self._t1_bucket_remove(v_key)
      evicted = v_key
      self._stat_tier1_evictions += 1

    self._tier1_map[key] = chosen
    self._tier1_rev[chosen] = key
    if key not in self._heat:
      self._touch_heat(key)
    self._t1_bucket_add(key, chosen)
    return (chosen, self.tier1_slot_addr(chosen), evicted)

  def remove_expert(self, moe_layer: int, eid: int) -> None:
    """Remove an unpinned expert from Tier 0 and/or Tier 1."""
    key = (int(moe_layer), int(eid))
    if key in self._tier0_map:
      if self._tier0_pins.get(key, 0) > 0:
        raise RuntimeError(f"Cannot remove pinned Tier 0 expert {key}")
      s0 = self._tier0_map.pop(key)
      del self._tier0_rev[s0]
      self._free_tier0_slots.append(s0)
    if key in self._tier1_map:
      if self._tier1_pins.get(key, 0) > 0:
        raise RuntimeError(f"Cannot remove pinned Tier 1 expert {key}")
      s1 = self._tier1_map.pop(key)
      del self._tier1_rev[s1]
      self._t1_bucket_remove(key)
      if self._unified_host_pool:
        self._free_bounce_slots.append(s1)
      else:
        self._free_tier1_slots.append(s1)

  def top_hot_experts(
      self,
      k: int,
      *,
      exclude_tier0: bool = True,
  ) -> list[tuple[int, int, int, int]]:
    """Return top-`k` hottest `(moe_layer, eid, freq, last_tick)` entries for Tier-0 promotion."""
    items = []
    for (ml, eid), ent in self._heat.items():
      if exclude_tier0 and (ml, eid) in self._tier0_map:
        continue
      items.append((ent.freq, ent.last_tick, ml, eid))
    items.sort(reverse=True)
    return [(ml, eid, freq, tick) for (freq, tick, ml, eid) in items[:k]]

  def touch_accepted_experts(self, layer_eids: Sequence[tuple[int, Sequence[int]]]) -> None:
    """Record heat & LRU recency ONLY for experts routed by accepted tokens after speculative verify."""
    for ml_raw, eids in layer_eids:
      ml = int(ml_raw)
      for raw_eid in eids:
        self._touch_heat((ml, int(raw_eid)))

  def spec_prefetch_async(
      self,
      layer_eids: Sequence[tuple[int, Sequence[int]]],
      *,
      max_reads: int = 32,
      reserve_bounce: int = 48,
  ) -> int:
    """Submit non-blocking speculative NVMe reads for future MoE layers (1 batch per target layer).

    Keeps NVMe running at high queue depth (`QD=8..16`) overlapping GPU compute, while
    submitting one batch per target layer so layer `L+1` never blocks on `L+2`/`L+3` I/O.
    """
    budget = min(int(max_reads), max(0, len(self._free_bounce_slots) - int(reserve_bounce)))
    if budget <= 0:
      return 0
    total_sub = 0
    for ml_raw, eids in layer_eids:
      if total_sub >= budget:
        break
      ml = int(ml_raw)
      to_read: list[int] = []
      seen: set[int] = set()
      for raw_eid in eids:
        eid = int(raw_eid)
        if eid in seen:
          continue
        seen.add(eid)
        key = (ml, eid)
        if key in self._tier0_map or key in self._tier1_map or key in self._spec_inflight:
          continue
        to_read.append(eid)
        if total_sub + len(to_read) >= budget:
          break
      if not to_read:
        continue
      bslots: list[int] = []
      fslots: list[int] = []
      addrs: list[int] = []
      for eid in to_read:
        bslot = self._free_bounce_slots.pop()
        bslots.append(bslot)
        fslots.append(expert_slot_index(ml, eid, self.experts_per_layer))
        addrs.append(self.bounce_slot_addr(bslot))
      try:
        bid = self.streamer.submit_batch(fslots, addrs)
      except Exception:
        for bslot in bslots:
          self._free_bounce_slots.append(bslot)
        raise
      lset = self._spec_by_layer.setdefault(ml, set())
      for eid, bslot in zip(to_read, bslots):
        self._spec_inflight[(ml, eid)] = (bslot, bid)
        lset.add(eid)
      self._spec_batch_refs[bid] = len(to_read)
      self._stat_spec_submitted += len(to_read)
      self._stat_nvme_bytes += len(to_read) * self.slot_bytes
      total_sub += len(to_read)
    return total_sub

  def _release_spec_batch_ref(self, sbid: int, count: int = 1) -> None:
    rem = self._spec_batch_refs.get(sbid, 0) - count
    if rem <= 0:
      self._spec_batch_refs.pop(sbid, None)
      self._spec_batch_waited.discard(sbid)
    else:
      self._spec_batch_refs[sbid] = rem

  def _drain_spec_zombies(self, *, blocking: bool = False) -> int:
    if not self._spec_zombies:
      return 0
    kept: list[tuple[int, int]] = []
    freed = 0
    for bslot, sbid in self._spec_zombies:
      if sbid not in self._spec_batch_waited:
        if blocking:
          self.streamer.wait_batch(sbid)
          self._spec_batch_waited.add(sbid)
        elif self.streamer.poll_batch(sbid):
          self.streamer.wait_batch(sbid)
          self._spec_batch_waited.add(sbid)
        else:
          kept.append((bslot, sbid))
          continue
      self._free_bounce_slots.append(bslot)
      self._release_spec_batch_ref(sbid, 1)
      freed += 1
    self._spec_zombies = kept
    return freed

  def _reclaim_spec_layer(self, ml: int, *, blocking: bool = False) -> int:
    """Reclaim unused speculative bounce slots for layer `ml` without blocking the critical path."""
    self._drain_spec_zombies(blocking=blocking)
    leftover = self._spec_by_layer.pop(int(ml), None)
    if not leftover:
      return 0
    reclaimed = 0
    for eid in leftover:
      entry = self._spec_inflight.pop((int(ml), eid), None)
      if entry is None:
        continue
      bslot, sbid = entry
      self._stat_spec_wasted += 1
      if sbid not in self._spec_batch_waited:
        if blocking or self.streamer.poll_batch(sbid):
          self.streamer.wait_batch(sbid)
          self._spec_batch_waited.add(sbid)
        else:
          self._spec_zombies.append((bslot, sbid))
          continue
      self._free_bounce_slots.append(bslot)
      self._release_spec_batch_ref(sbid, 1)
      reclaimed += 1
    return reclaimed

  def flush_spec_prefetch(self) -> int:
    """Wait and release all remaining speculative in-flight entries (call at end of forward pass)."""
    total = 0
    for ml in list(self._spec_by_layer.keys()):
      total += self._reclaim_spec_layer(ml, blocking=True)
    total += self._drain_spec_zombies(blocking=True)
    return total

  def plan_layer(
      self,
      moe_layer: int,
      unique_eids: Sequence[int],
  ) -> tuple[list[ExpertSlotRef], list[ExpertSlotRef], list[ExpertSlotRef], LayerPrefetchHandle]:
    """Classify experts into Tier 0/1 hits and Tier 2 misses, and launch async NVMe prefetch.

    Tier-2 misses are submitted immediately via `NvmeExpertStreamer.submit_batch`
    into 4K-aligned host-pinned bounce slots with ZERO extra memcpy.

    Returns `(tier0_hits, tier1_hits, tier2_misses, prefetch_handle)`.
    """
    ml = int(moe_layer)
    # Deduplicate preserving caller order.
    dedup: list[int] = []
    seen: set[int] = set()
    for raw_eid in unique_eids:
      eid = int(raw_eid)
      if eid not in seen:
        seen.add(eid)
        dedup.append(eid)

    tier0_hits: list[ExpertSlotRef] = []
    tier1_hits: list[ExpertSlotRef] = []
    tier2_misses: list[ExpertSlotRef] = []
    pinned_t0: list[tuple[int, int]] = []
    pinned_t1: list[tuple[int, int]] = []
    spec_claimed_keys: list[tuple[int, int]] = []
    miss_eids: list[int] = []

    t0_get = self._tier0_map.get
    t1_get = self._tier1_map.get
    t0_pins = self._tier0_pins
    t1_pins = self._tier1_pins
    t0_base = self.tier0_base_addr
    t0_sb = self.tier0_slot_bytes
    t1_base = self.tier1_base_addr
    sb = self.slot_bytes
    do_heat = not self.defer_heat
    touch_heat = self._touch_heat
    spec_inf = self._spec_inflight
    has_spec = bool(spec_inf)

    for eid in dedup:
      key = (ml, eid)
      if do_heat:
        touch_heat(key)
      s0 = t0_get(key)
      if s0 is not None:
        t0_pins[key] = t0_pins.get(key, 0) + 1
        pinned_t0.append(key)
        tier0_hits.append(ExpertSlotRef(eid, s0, t0_base + s0 * t0_sb))
        continue

      s1 = t1_get(key)
      if s1 is not None:
        t1_pins[key] = t1_pins.get(key, 0) + 1
        pinned_t1.append(key)
        tier1_hits.append(ExpertSlotRef(eid, s1, t1_base + s1 * sb))
        continue

      if has_spec and key in spec_inf:
        spec_claimed_keys.append(key)
        continue

      miss_eids.append(eid)

    bounce_slots: list[int] = []
    spec_batch_counts: dict[int, int] = {}
    batch_id: int | None = None
    t_sub = time.perf_counter_ns()

    if miss_eids and len(self._free_bounce_slots) < len(miss_eids):
      # Roll back pins before raising (spec entries untouched!).
      for key in pinned_t0:
        self._dec_pin(self._tier0_pins, key)
      for key in pinned_t1:
        self._dec_pin(self._tier1_pins, key)
      raise RuntimeError(
          f"Bounce pool exhausted: need {len(miss_eids)} slots, "
          f"only {len(self._free_bounce_slots)} free (finish prior layers or increase bounce_capacity)"
      )

    # Claim speculative prefetch hits (ZERO new NVMe read!)
    s_set = self._spec_by_layer.get(ml)
    for key in spec_claimed_keys:
      bslot, sbid = self._spec_inflight.pop(key)
      if s_set is not None:
        s_set.discard(key[1])
      bounce_slots.append(bslot)
      tier2_misses.append(ExpertSlotRef(key[1], bslot, self.bounce_slot_addr(bslot)))
      spec_batch_counts[sbid] = spec_batch_counts.get(sbid, 0) + 1
      self._stat_spec_hits += 1

    if miss_eids:
      file_slots: list[int] = []
      dst_addrs: list[int] = []
      new_bslots: list[int] = []
      for eid in miss_eids:
        bslot = self._free_bounce_slots.pop()
        addr = self.bounce_slot_addr(bslot)
        new_bslots.append(bslot)
        bounce_slots.append(bslot)
        tier2_misses.append(ExpertSlotRef(eid, bslot, addr))
        file_slots.append(expert_slot_index(ml, eid, self.experts_per_layer))
        dst_addrs.append(addr)

      try:
        batch_id = self.streamer.submit_batch(file_slots, dst_addrs)
      except Exception:
        # Roll back allocations & pins cleanly on submit error.
        for bslot in new_bslots:
          self._free_bounce_slots.append(bslot)
        for key in pinned_t0:
          self._dec_pin(self._tier0_pins, key)
        for key in pinned_t1:
          self._dec_pin(self._tier1_pins, key)
        raise

      self._stat_nvme_bytes += len(miss_eids) * self.slot_bytes

    self._stat_tier0_hits += len(tier0_hits)
    self._stat_tier1_hits += len(tier1_hits)
    self._stat_tier2_misses += len(tier2_misses)

    handle = LayerPrefetchHandle(
        moe_layer=ml,
        unique_eids=tuple(dedup),
        tier0_hits=tier0_hits,
        tier1_hits=tier1_hits,
        tier2_misses=tier2_misses,
        batch_id=batch_id,
        bounce_slots=bounce_slots,
        pinned_tier0=pinned_t0,
        pinned_tier1=pinned_t1,
        submit_ns=t_sub,
        waited=(batch_id is None and not spec_batch_counts),
        spec_batch_counts=spec_batch_counts,
    )
    return (tier0_hits, tier1_hits, tier2_misses, handle)

  def prefetch_layer_async(
      self,
      moe_layer: int,
      unique_eids: Sequence[int],
  ) -> LayerPrefetchHandle:
    """`shortcut_moe_pos1` lookahead entrypoint: submit NVMe reads BEFORE the mixer runs."""
    _, _, _, handle = self.plan_layer(moe_layer, unique_eids)
    return handle

  def poll_layer(self, handle: LayerPrefetchHandle) -> bool:
    """Non-blocking check whether all async NVMe reads for `handle` have completed."""
    if handle.waited:
      return True
    if handle.batch_id is not None and not self.streamer.poll_batch(handle.batch_id):
      return False
    for sbid in handle.spec_batch_counts:
      if sbid not in self._spec_batch_waited and not self.streamer.poll_batch(sbid):
        return False
    return True

  def wait_layer(self, handle: LayerPrefetchHandle) -> LayerPrefetchHandle:
    """Block until NVMe reads for `handle` (exact + claimed speculative) complete."""
    if not handle.waited:
      if handle.batch_id is not None:
        self.streamer.wait_batch(handle.batch_id)
      for sbid in handle.spec_batch_counts:
        if sbid not in self._spec_batch_waited:
          self.streamer.wait_batch(sbid)
          self._spec_batch_waited.add(sbid)
      handle.wait_ns = time.perf_counter_ns()
      handle.waited = True
    return handle

  @staticmethod
  def _dec_pin(pins: dict[tuple[int, int], int], key: tuple[int, int]) -> None:
    cnt = pins.get(key, 0) - 1
    if cnt <= 0:
      pins.pop(key, None)
    else:
      pins[key] = cnt

  def finish_layer(
      self,
      handle: LayerPrefetchHandle,
      *,
      promote: bool | None = None,
  ) -> list[tuple[int, int, int, int]]:
    """Release pins/bounce slots for `handle` and optionally promote hot misses to Tier 1.

    In unified host pool mode, Tier-1 promotion is a ZERO-MEMCPY O(1) slot swap.
    Returns list of promoted `(moe_layer, eid, tier1_slot, tier1_addr)`.
    """
    if handle.finished:
      return []
    # Always wait before releasing bounce memory so DMA cannot race with reuse.
    self.wait_layer(handle)

    do_promote = self.auto_promote_tier1 if promote is None else bool(promote)
    promoted: list[tuple[int, int, int, int]] = []
    released_bounce: set[int] = set()

    if do_promote and self.tier1_capacity > 0 and handle.tier2_misses:
      min_hits_req = max(1, self.promote_min_hits - 1) if self.defer_heat else self.promote_min_hits
      for ref in handle.tier2_misses:
        key = (handle.moe_layer, ref.eid)
        if key in self._tier0_map or key in self._tier1_map:
          continue
        cand_score = self._heat_score(key)

        if self._unified_host_pool:
          if len(self._tier1_map) < self.tier1_capacity:
            # Zero-copy ownership transfer: bounce slot becomes a Tier-1 slot!
            self._tier1_map[key] = ref.slot
            self._tier1_rev[ref.slot] = key
            self._t1_bucket_add(key, ref.slot)
            released_bounce.add(ref.slot)  # kept in Tier 1, do not return to free list
            self._stat_tier1_promotions += 1
            promoted.append((handle.moe_layer, ref.eid, ref.slot, self.tier1_slot_addr(ref.slot)))
          elif (self._heat.get(key).freq if key in self._heat else 0) >= min_hits_req:
            victim = self._select_victim(self._tier1_map, self._tier1_pins)
            if victim is not None and (
                (self.eviction_policy == "lru" and victim[2][0] < self._step_id)
                or (self.eviction_policy != "lru" and cand_score > victim[2])
            ):
              v_key, v_slot, _ = victim
              del self._tier1_map[v_key]
              del self._tier1_rev[v_slot]
              self._t1_bucket_remove(v_key)
              self._stat_tier1_evictions += 1
              # Evicted Tier-1 physical slot becomes a free bounce slot; miss slot becomes Tier-1!
              self._free_bounce_slots.append(v_slot)
              self._tier1_map[key] = ref.slot
              self._tier1_rev[ref.slot] = key
              self._t1_bucket_add(key, ref.slot)
              released_bounce.add(ref.slot)
              self._stat_tier1_promotions += 1
              promoted.append((handle.moe_layer, ref.eid, ref.slot, self.tier1_slot_addr(ref.slot)))
        else:
          # Separate Tier-1 & bounce pools.
          target_slot: int | None = None
          if len(self._tier1_map) < self.tier1_capacity and self._free_tier1_slots:
            target_slot = self._free_tier1_slots.pop()
          elif (self._heat.get(key).freq if key in self._heat else 0) >= min_hits_req:
            victim = self._select_victim(self._tier1_map, self._tier1_pins)
            if victim is not None and (
                (self.eviction_policy == "lru" and victim[2][0] < self._step_id)
                or (self.eviction_policy != "lru" and cand_score > victim[2])
            ):
              v_key, v_slot, _ = victim
              del self._tier1_map[v_key]
              del self._tier1_rev[v_slot]
              self._t1_bucket_remove(v_key)
              self._stat_tier1_evictions += 1
              target_slot = v_slot

          if target_slot is not None:
            dst_addr = self.tier1_slot_addr(target_slot)
            if self.promote_copy_fn is not None:
              self.promote_copy_fn(ref.addr, dst_addr, self.slot_bytes)
            elif self.host_memcpy_promote and dst_addr != 0 and ref.addr != 0:
              ctypes.memmove(dst_addr, ref.addr, self.slot_bytes)
            self._tier1_map[key] = target_slot
            self._tier1_rev[target_slot] = key
            self._t1_bucket_add(key, target_slot)
            self._stat_tier1_promotions += 1
            promoted.append((handle.moe_layer, ref.eid, target_slot, dst_addr))

    # Return all unpromoted bounce slots to free list.
    for bslot in handle.bounce_slots:
      if bslot not in released_bounce:
        self._free_bounce_slots.append(bslot)

    # Release claimed speculative batch references and reclaim unused speculative entries for this layer.
    for sbid, cnt in handle.spec_batch_counts.items():
      self._release_spec_batch_ref(sbid, cnt)
    self._reclaim_spec_layer(handle.moe_layer)

    # Unpin Tier 0 and Tier 1 entries.
    for key in handle.pinned_tier0:
      self._dec_pin(self._tier0_pins, key)
    for key in handle.pinned_tier1:
      self._dec_pin(self._tier1_pins, key)

    handle.finished = True
    return promoted

  def stats(self) -> dict[str, Any]:
    total = self._stat_tier0_hits + self._stat_tier1_hits + self._stat_tier2_misses
    hits = self._stat_tier0_hits + self._stat_tier1_hits
    return {
        "backend": self.streamer.backend,
        "direct_io": self.streamer.is_direct,
        "unified_host_pool": self._unified_host_pool,
        "tier0_resident": len(self._tier0_map),
        "tier0_capacity": self.tier0_capacity,
        "tier1_resident": len(self._tier1_map),
        "tier1_capacity": self.tier1_capacity,
        "bounce_free": len(self._free_bounce_slots),
        "bounce_capacity": self.bounce_capacity,
        "tier0_hits": self._stat_tier0_hits,
        "tier1_hits": self._stat_tier1_hits,
        "tier2_misses": self._stat_tier2_misses,
        "hit_rate_total": (hits / total) if total else 0.0,
        "hit_rate_tier0": (self._stat_tier0_hits / total) if total else 0.0,
        "hit_rate_tier1": (self._stat_tier1_hits / total) if total else 0.0,
        "tier0_evictions": self._stat_tier0_evictions,
        "tier1_evictions": self._stat_tier1_evictions,
        "tier1_promotions": self._stat_tier1_promotions,
        "bytes_read_nvme": self._stat_nvme_bytes,
        "spec_submitted": self._stat_spec_submitted,
        "spec_hits": self._stat_spec_hits,
        "spec_wasted": self._stat_spec_wasted,
    }

  def close(self) -> None:
    for buf in self._owned_buffers:
      buf.free()
    self._owned_buffers.clear()

  def __enter__(self) -> ThreeTierExpertCache:
    return self

  def __exit__(self, *_exc: Any) -> None:
    self.close()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass


# ---------------------------------------------------------------------------
# Self-Test Suite (`python3 nvme_streamer.py --test`)
# ---------------------------------------------------------------------------
def _make_slot_pattern(slot_idx: int, slot_bytes: int) -> bytes:
  """Deterministic verifiable payload for slot `slot_idx`."""
  header = struct.pack("<QQQQ", slot_idx, 0x4E454D4F_43484F4E, slot_bytes, slot_idx ^ 0xA5A5A5A5A5A5A5A5)
  footer = struct.pack("<QQ", slot_idx * 1315423911 & 0xFFFFFFFFFFFFFFFF, 0xCAFEBABE_DEADBEEF)
  mid_val = (slot_idx * 37 + 11) & 0xFF
  mid_len = slot_bytes - len(header) - len(footer)
  return header + bytes([mid_val]) * mid_len + footer


def _run_backend_tests(file_path: Path, n_slots: int, slot_bytes: int, prefer_uring: bool) -> str:
  with NvmeExpertStreamer(file_path, slot_bytes=slot_bytes, n_threads=8, prefer_uring=prefer_uring) as st:
    backend = st.backend
    if not prefer_uring:
      assert backend == "pread_pool", f"Expected pread_pool when prefer_uring=False, got {backend}"

    # 1. Empty batch
    empty_bid = st.submit_batch([], [])
    assert empty_bid > 0
    assert st.poll_batch(empty_bid) is True
    st.wait_batch(empty_bid)

    # 2. Invalid batch_id should raise OSError(EINVAL)
    try:
      st.wait_batch(empty_bid)
      raise AssertionError("Expected OSError on double-wait of reaped batch")
    except OSError:
      pass

    # 3. Aligned async batch read (non-sequential order) + bit-exact check
    req_slots = [n_slots - 1, 0, n_slots // 2, 3, 7, 1]
    with AlignedBuffer(len(req_slots) * slot_bytes) as buf:
      assert (buf.addr % PAGE_SIZE) == 0
      dsts = [buf.slot_addr(i, slot_bytes) for i in range(len(req_slots))]
      bid = st.submit_batch(req_slots, dsts)
      while not st.poll_batch(bid):
        time.sleep(0.0001)
      st.wait_batch(bid)
      for i, sidx in enumerate(req_slots):
        got = buf.as_bytes(i * slot_bytes, slot_bytes)
        exp = _make_slot_pattern(sidx, slot_bytes)
        assert got == exp, f"[{backend}] mismatch on slot {sidx}"

    # 4. Unaligned destination buffer graceful fallback
    with AlignedBuffer(slot_bytes + PAGE_SIZE) as ubuf:
      unaligned_addr = ubuf.addr + 19  # intentionally unaligned!
      assert (unaligned_addr % PAGE_SIZE) != 0
      bid_u = st.submit_batch([2], [unaligned_addr])
      st.wait_batch(bid_u)
      got_u = ctypes.string_at(unaligned_addr, slot_bytes)
      assert got_u == _make_slot_pattern(2, slot_bytes), f"[{backend}] unaligned fallback mismatch"

    # 5. Multi-batch async overlap (submit batch A & batch B before waiting A)
    batch_a = [0, 2, 4, 6]
    batch_b = [1, 3, 5, 7]
    with AlignedBuffer(8 * slot_bytes) as obuf:
      bid_a = st.submit_batch(batch_a, [obuf.slot_addr(i, slot_bytes) for i in range(4)])
      bid_b = st.submit_batch(batch_b, [obuf.slot_addr(4 + i, slot_bytes) for i in range(4)])
      # Simulate mixer work overlapping NVMe I/O
      _ = sum(x * x for x in range(1000))
      st.wait_batch(bid_a)
      st.wait_batch(bid_b)
      for i, sidx in enumerate(batch_a):
        assert obuf.as_bytes(i * slot_bytes, slot_bytes) == _make_slot_pattern(sidx, slot_bytes)
      for i, sidx in enumerate(batch_b):
        assert obuf.as_bytes((4 + i) * slot_bytes, slot_bytes) == _make_slot_pattern(sidx, slot_bytes)

    return backend


def _run_cache_tests(file_path: Path, slot_bytes: int, experts_per_layer: int) -> None:
  # A. Unified zero-copy host pool + shortcut_moe_pos1 lookahead + pinning + LFU/LRU eviction
  with NvmeExpertStreamer(file_path, slot_bytes=slot_bytes, n_threads=8, prefer_uring=True) as st:
    with ThreeTierExpertCache(
        st,
        tier0_capacity=2,
        tier1_capacity=3,
        bounce_capacity=8,
        slot_bytes=slot_bytes,
        experts_per_layer=experts_per_layer,
        tier0_base_addr=0x1000_0000,
        eviction_policy="lfu",
        promote_min_hits=2,
    ) as cache:
      assert cache.unified_host_pool is True

      # Pre-install (0, 0) in Tier 0
      s0, a0, ev0 = cache.install_tier0(0, 0)
      assert ev0 is None and a0 == 0x1000_0000 + s0 * slot_bytes

      # Lookahead Layer 0 BEFORE mixer: eids [0 (T0 hit), 1 (miss), 2 (miss)]
      h0 = cache.prefetch_layer_async(0, [0, 1, 2, 1])  # duplicate eid 1 deduplicated
      assert [r.eid for r in h0.tier0_hits] == [0]
      assert h0.tier1_hits == []
      assert [r.eid for r in h0.tier2_misses] == [1, 2]
      for r in h0.tier2_misses:
        assert (r.addr % PAGE_SIZE) == 0

      # Overlap Lookahead Layer 1 BEFORE finishing Layer 0!
      h1 = cache.prefetch_layer_async(1, [0, 1])
      assert h1.tier0_hits == [] and h1.tier1_hits == []
      assert [r.eid for r in h1.tier2_misses] == [0, 1]

      # Wait Layer 0 & verify NVMe payloads landed directly in bounce slots
      cache.wait_layer(h0)
      for r in h0.tier2_misses:
        sidx = expert_slot_index(0, r.eid, experts_per_layer)
        assert ctypes.string_at(r.addr, slot_bytes) == _make_slot_pattern(sidx, slot_bytes)
      rmap0 = h0.resolve_map()
      assert rmap0[0][0] == 0 and rmap0[1][0] == 2 and rmap0[2][0] == 2

      # Finish Layer 0 -> (0,1) and (0,2) promote ZERO-COPY into Tier 1 (free slots available)
      prom0 = cache.finish_layer(h0)
      assert len(prom0) == 2
      t1_slot_01 = cache.resident_tier(0, 1)
      assert t1_slot_01 is not None and t1_slot_01[0] == 1
      # Verify zero-copy: Tier-1 slot addr is the EXACT bounce addr where NVMe landed!
      assert t1_slot_01[2] == h0.tier2_misses[0].addr
      assert ctypes.string_at(t1_slot_01[2], slot_bytes) == _make_slot_pattern(
          expert_slot_index(0, 1, experts_per_layer), slot_bytes
      )

      # Wait & finish Layer 1 -> (1,0) fills 3rd Tier-1 slot; (1,1) has freq=1 < promote_min_hits=2 so stays unpromoted
      cache.wait_layer(h1)
      for r in h1.tier2_misses:
        sidx = expert_slot_index(1, r.eid, experts_per_layer)
        assert ctypes.string_at(r.addr, slot_bytes) == _make_slot_pattern(sidx, slot_bytes)
      prom1 = cache.finish_layer(h1)
      assert len(prom1) == 1 and prom1[0][1] == 0
      assert cache.resident_tier(1, 0)[0] == 1  # type: ignore[index]
      assert cache.resident_tier(1, 1) is None

      # Heat up (0, 1) and (0, 2) via Tier-1 hits so (1, 0) is the coldest Tier-1 expert
      t0h, t1h, t2m, h2 = cache.plan_layer(0, [0, 1, 2])
      assert [r.eid for r in t0h] == [0]
      assert [r.eid for r in t1h] == [1, 2]
      assert t2m == [] and h2.batch_id is None
      cache.finish_layer(h2)

      # Access (1, 1) a second time -> freq=2 > (1,0)'s freq=1 -> evicts (1, 0) from Tier 1!
      # First pin (1, 0) with an overlapping layer to verify pinned entries are NOT evicted!
      h_pin = cache.prefetch_layer_async(1, [0])  # pins (1, 0) in Tier 1 (now freq=2 too)
      assert [r.eid for r in h_pin.tier1_hits] == [0]
      cache.finish_layer(h_pin)

      # Now (0,1) freq=2, (0,2) freq=2, (1,0) freq=2. Make (0,1) & (0,2) freq=3, and (1,1) freq=3 -> evicts (1,0)!
      for _ in range(1):
        _, _, _, hx = cache.plan_layer(0, [1, 2])
        cache.finish_layer(hx)
      for _ in range(2):
        _, _, _, hy = cache.plan_layer(1, [1])
        cache.wait_layer(hy)
        cache.finish_layer(hy)
      assert cache.resident_tier(1, 1) is not None and cache.resident_tier(1, 1)[0] == 1  # type: ignore[index]
      assert cache.resident_tier(1, 0) is None  # evicted as coldest!

      # Test Tier-0 eviction (capacity=2)
      cache.install_tier0(0, 1)
      _, _, ev_t0 = cache.install_tier0(0, 2)
      assert ev_t0 is not None
      top = cache.top_hot_experts(3, exclude_tier0=True)
      assert len(top) >= 1

      st_dict = cache.stats()
      assert st_dict["tier0_hits"] >= 2
      assert st_dict["tier1_hits"] >= 5
      assert st_dict["tier2_misses"] >= 5
      assert st_dict["tier1_evictions"] >= 1
      assert st_dict["tier0_evictions"] >= 1

  # B. Separate Tier-1 + Bounce pool mode
  with NvmeExpertStreamer(file_path, slot_bytes=slot_bytes, n_threads=4, prefer_uring=False) as st:
    with AlignedBuffer(2 * slot_bytes) as t1_buf, AlignedBuffer(4 * slot_bytes) as b_buf:
      with ThreeTierExpertCache(
          st,
          tier0_capacity=0,
          tier1_capacity=2,
          bounce_capacity=4,
          slot_bytes=slot_bytes,
          experts_per_layer=experts_per_layer,
          tier1_base_addr=t1_buf.addr,
          bounce_base_addr=b_buf.addr,
          eviction_policy="lfu",
          promote_min_hits=2,
      ) as cache:
        assert cache.unified_host_pool is False
        _, _, misses, h = cache.plan_layer(0, [2, 3])
        assert len(misses) == 2
        cache.wait_layer(h)
        prom = cache.finish_layer(h)
        assert len(prom) == 2
        # Verify bytes copied cleanly into separate Tier-1 buffer
        loc = cache.resident_tier(0, 2)
        assert loc is not None and loc[0] == 1
        assert ctypes.string_at(loc[2], slot_bytes) == _make_slot_pattern(
            expert_slot_index(0, 2, experts_per_layer), slot_bytes
        )

  # C. O(1) step-granular LRU policy (same-step experts never thrash; oldest step evicts in O(1))
  with NvmeExpertStreamer(file_path, slot_bytes=slot_bytes, n_threads=4, prefer_uring=True) as st:
    with ThreeTierExpertCache(
        st, tier0_capacity=0, tier1_capacity=2, bounce_capacity=4,
        slot_bytes=slot_bytes, experts_per_layer=experts_per_layer, eviction_policy="lru",
    ) as cache:
      cache.begin_step()
      _, _, _, h0 = cache.plan_layer(0, [0, 1])
      cache.finish_layer(h0)
      assert cache.resident_tier(0, 0)[0] == 1 and cache.resident_tier(0, 1)[0] == 1  # type: ignore[index]
      # Same step: (0, 2) must NOT evict (0, 0) or (0, 1) within the same token step!
      _, _, _, h1 = cache.plan_layer(0, [2])
      cache.finish_layer(h1)
      assert cache.resident_tier(0, 2) is None
      # Next step: touch (0, 0), then miss (0, 2) -> evicts oldest LRU (0, 1) in O(1)!
      cache.begin_step()
      _, _, _, h2 = cache.plan_layer(0, [0, 2])
      cache.finish_layer(h2)
      assert cache.resident_tier(0, 0)[0] == 1 and cache.resident_tier(0, 2)[0] == 1  # type: ignore[index]
      assert cache.resident_tier(0, 1) is None

  # D. Cross-layer speculative prefetching (submit -> claim -> reclaim unused -> zero bounce leaks!)
  with NvmeExpertStreamer(file_path, slot_bytes=slot_bytes, n_threads=4, prefer_uring=True) as st:
    with ThreeTierExpertCache(
        st, tier0_capacity=0, tier1_capacity=2, bounce_capacity=64,
        slot_bytes=slot_bytes, experts_per_layer=experts_per_layer, eviction_policy="lru",
    ) as cache:
      free0 = len(cache._free_bounce_slots)
      n_sub = cache.spec_prefetch_async([(0, [0, 1, 2]), (1, [0, 3])], max_reads=16, reserve_bounce=4)
      assert n_sub == 5
      # Layer 0 actually needs [0, 1, 3] -> 0 & 1 claimed from spec, 3 missed, 2 reclaimed on finish!
      _, _, misses0, h0 = cache.plan_layer(0, [0, 1, 3])
      assert len(misses0) == 3 and h0.batch_id is not None and len(h0.spec_batch_counts) == 1
      cache.wait_layer(h0)
      for r in misses0:
        assert ctypes.string_at(r.addr, slot_bytes) == _make_slot_pattern(
            expert_slot_index(0, r.eid, experts_per_layer), slot_bytes
        )
      cache.finish_layer(h0, promote=False)
      assert cache.stats()["spec_hits"] == 2 and cache.stats()["spec_wasted"] == 1
      # Flush leftover layer 1 speculative entries -> bounce pool 100% restored!
      reclaimed = cache.flush_spec_prefetch()
      assert reclaimed == 2
      assert len(cache._free_bounce_slots) == free0
      assert not cache._spec_inflight and not cache._spec_batch_refs and not cache._spec_batch_waited


def _run_self_test() -> None:
  print(f"[nvme_streamer --test] ABI: EXPERT_RAW_BYTES={EXPERT_RAW_BYTES:,} "
        f"EXPERT_SLOT_BYTES={EXPERT_SLOT_BYTES:,} ({EXPERT_SLOT_BYTES // PAGE_SIZE} x 4K pages)")

  # Use a real filesystem temp dir under _THIS_DIR/.tmp_test if writable (so O_DIRECT is exercised!),
  # falling back to system tempdir.
  base_tmp = _THIS_DIR if os.access(_THIS_DIR, os.W_OK) else Path(tempfile.gettempdir())
  with tempfile.TemporaryDirectory(prefix=".nvme_test_", dir=str(base_tmp)) as td:
    test_file = Path(td) / "experts_test.bin"
    # 2 layers x 4 experts = 8 full-ABI slots (8 * 2,379,776 B = 19.04 MB)
    n_layers = 2
    experts_per_layer = 4
    n_slots = n_layers * experts_per_layer
    with open(test_file, "wb") as f:
      for sidx in range(n_slots):
        f.write(_make_slot_pattern(sidx, EXPERT_SLOT_BYTES))
      f.flush()
      os.fsync(f.fileno())

    # Test both io_uring (if kernel allows) and pread_pool explicitly
    b_uring = _run_backend_tests(test_file, n_slots, EXPERT_SLOT_BYTES, prefer_uring=True)
    b_pool = _run_backend_tests(test_file, n_slots, EXPERT_SLOT_BYTES, prefer_uring=False)
    print(f"[nvme_streamer --test] Backend tests PASSED: prefer_uring=True -> {b_uring}, prefer_uring=False -> {b_pool}")

    with NvmeExpertStreamer(test_file, slot_bytes=EXPERT_SLOT_BYTES, prefer_uring=False) as st:
      print(f"[nvme_streamer --test] O_DIRECT active on test FS: {st.is_direct} (threads={st.num_threads})")

    _run_cache_tests(test_file, EXPERT_SLOT_BYTES, experts_per_layer)
    print("[nvme_streamer --test] ThreeTierExpertCache tests PASSED (unified zero-copy + separate pools + lookahead + pinning + LFU/LRU)")


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description="NemoChonk NVMe streamer & 3-tier expert cache")
  ap.add_argument("--test", action="store_true", help="Run comprehensive self-test suite")
  args = ap.parse_args()
  if args.test:
    _run_self_test()
  else:
    ap.print_help()
