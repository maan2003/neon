"""Exclusive (VRAM XOR RAM) Zero-Readback Dynamic MoE Expert Cache for tinygrad.

Every routed expert (layer, expert_id) lives in EXACTLY ONE of:
  - bank_vram (AMD:0 VRAM, 256 GB/s)       -> slot_map_vram[l, e] >= 0, slot_map_ram[l, e] == -1
  - bank_ram  (AMD:1 USERPTR, 55-60 GB/s)  -> slot_map_vram[l, e] == -1, slot_map_ram[l, e] >= 0
NEVER BOTH! Zero weight duplication across VRAM and host RAM.

Key properties for Qwen4-35B-A3B-UD-IQ3_XXS on no-plastic (8 GiB RX 7600S + 14.84 GiB RAM):
  - n_static = 0: all 40/40 layers are dynamically cached across 3 quant-signature groups.
  - ~4.6-4.8 GiB AMD:0 VRAM (~3,500-3,635 slots, 35% of all 10,240 experts, 100% pre-filled at load).
  - ~8.5-8.7 GiB total host RAM across all 40 layers (leaves ~6 GiB free RAM!).
  - Direct zero-spike GGUF loader streams experts straight from disk into bank_vram XOR bank_ram
    without ever allocating monolithic 13.2 GiB (256, ...) expert tensors.
  - Works identically for decode (T=1), MTP verify (T=2,3), and prefill (T=32, auto-chunked if >=512).
  - Two pluggable eviction modes to A/B benchmark:
      * evict_mode="nvme": ReBAR promote (bank_ram -> bank_vram) + parallel GIL-free libc.pread
        refill of evicted expert from immutable GGUF into bank_ram + posix_fadvise(DONTNEED).
      * evict_mode="sdma": 3-projection pipelined SDMA VRAM->RAM copyout of evicted expert +
        ReBAR promote (zero NVMe I/O, zero contention with ple_cache).
"""
from __future__ import annotations

import array
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import heapq
import json
import math
import os
from pathlib import Path
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator

from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.codegen.compile import compile_linear
from tinygrad.device import Buffer, BufferSpec
from tinygrad.engine.realize import link_linear, run_linear
from tinygrad.uop.ops import Ops
from tinygrad.helpers import prod, unwrap
from tinygrad.llm.gguf import _GGML_QUANT, ggml_data_to_tensor
from tinygrad.llm.model import (
  ExpertGating,
  FFNBlock,
  Linear,
  find_packed,
  Transformer,
  _QUANT_TYPES,
  _amd_target,
  _get_kernel,
  _iq_lut,
  _run_kernel,
  amd_custom_kernels_supported,
  gated_activation,
  pairwise_topk,
  topk_mask,
)

from moe_cache import (
  BankSignature,
  FrequencyHysteresisPolicy,
  _UIR_MAX_NUM_EXPERTS,
  _proj_expert_bytes as _gguf_proj_expert_bytes,
  _publish_vram_writes,
)

_EXL3_QTYPE_BASE = 1000


def _is_exl3_qtype(qtype: int | None) -> bool:
  return qtype is not None and int(qtype) >= _EXL3_QTYPE_BASE


def _exl3_k_from_qtype(qtype: int) -> float:
  return (int(qtype) - _EXL3_QTYPE_BASE) / 2.0


def _proj_expert_bytes(qtype: int, out_f: int, in_f: int) -> int:
  if _is_exl3_qtype(qtype):
    from rdna3_exl3_kernels import exl3_moe_slot_bytes
    return exl3_moe_slot_bytes(_exl3_k_from_qtype(qtype), in_f, out_f)
  return _gguf_proj_expert_bytes(qtype, out_f, in_f)


def _excl_amd_arch(dev: str) -> int | None:
  tgt = _amd_target(dev)
  if tgt is not None:
    return tgt[0]
  try:
    tgt_s = str(Device.target_for(Device.canonicalize(dev))).lower()
    if "gfx12" in tgt_s or "(12," in tgt_s:
      return 12
    if "gfx11" in tgt_s or "(11," in tgt_s:
      return 11
  except Exception:
    pass
  try:
    tgt_s = str(Device[dev].renderer.target).lower()
    if "gfx12" in tgt_s:
      return 12
    if "gfx11" in tgt_s:
      return 11
  except Exception:
    pass
  return None

# ---------------------------------------------------------------------------
# Fast GIL-releasing libc.pread helper (zero-copy direct read into host.addr)
# ---------------------------------------------------------------------------

_LIBC_PREAD: Callable[[int, int, int, int], int] | None = None
_LIBC_PREAD_INIT = False


def _get_libc_pread() -> Callable[[int, int, int, int], int] | None:
  global _LIBC_PREAD, _LIBC_PREAD_INIT
  if not _LIBC_PREAD_INIT:
    _LIBC_PREAD_INIT = True
    candidates = [os.environ.get("LIBC_PATH", ""), "libc.so.6", None]
    for lib_name in candidates:
      if lib_name == "":
        continue
      try:
        lib = ctypes.CDLL(lib_name, use_errno=True)
        fn = lib.pread
        fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
        fn.restype = ctypes.c_ssize_t
        _LIBC_PREAD = fn
        break
      except (OSError, AttributeError):
        continue
  return _LIBC_PREAD


def _pread_into_buffer(fd: int, dst_addr: int, dst_mv: memoryview, dst_off: int, nbytes: int, file_off: int) -> None:
  """Read exactly `nbytes` from `fd` at `file_off` into `dst_mv[dst_off:dst_off+nbytes]`."""
  pread_fn = _get_libc_pread()
  if pread_fn is not None and dst_addr != 0:
    done = 0
    base = dst_addr + dst_off
    while done < nbytes:
      r = pread_fn(fd, base + done, nbytes - done, file_off + done)
      if r <= 0:
        if r == 0:
          raise EOFError(f"unexpected EOF in pread(fd={fd}, off={file_off+done}, rem={nbytes-done})")
        err = ctypes.get_errno()
        if err == 4:  # EINTR
          continue
        raise OSError(err, os.strerror(err))
      done += r
    return
  # Safe Python fallback
  data = os.pread(fd, nbytes, file_off)
  if len(data) != nbytes:
    raise EOFError(f"short os.pread: got {len(data)}, expected {nbytes}")
  dst_mv[dst_off : dst_off + nbytes] = data


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
  if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
    try:
      os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
      pass


# ---------------------------------------------------------------------------
# Configuration & Telemetry Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ExclusiveCacheConfig:
  """Configuration for ExclusiveMoECache (VRAM XOR RAM)."""
  vram_device: str = "AMD:0"
  ram_device: str = "AMD:1"                      # Default Tier 2 RAM bank device (55-60 GB/s DDR5 USERPTR)
  ram_fallback_device: str = "AMD:0"             # Fallback GTT device if ram_device hits KFD EAGAIN
  ram_group_devices: dict[int, str] | None = None  # Optional explicit per-group RAM device override
  vram_budget_mb: float = 4732.0                 # Dynamic AMD:0 VRAM budget in MiB (adjustable e.g. 3800-4800)
  vram_slots_per_group: dict[int, int] | None = None  # Optional explicit VRAM slot count per group
  decay: float = 0.990                           # Fast EMA decay per token (W-TinyLFU short-term recency)
  decay_slow: float = 0.9992                     # Slow EMA decay per token (W-TinyLFU long-term Zipf head protection)
  slow_weight: float = 0.45                      # Blend weight of slow EMA in combined W-TinyLFU score (0 = legacy single EMA)
  hysteresis: float = 1.25                       # Swap only if score[E_hot] > hysteresis * score[E_cold]
  min_hits_evict: int = 2                        # Minimum cumulative hits before swapping a RAM expert into VRAM
  min_ema_admit: float = 1.15                    # Recent 2-hit admission gate on fast EMA (blocks 1-hit-wonder pollution!)
  max_promotes_per_step: int = 4                 # Max swaps per decode token
  max_promotes_prefill: int = 256                # Max swaps after a prefill chunk
  cooldown_steps: int = 4                        # Protect newly-swapped VRAM slots for N steps
  update_interval: int = 1                       # Run swap pass every K decode tokens
  evict_mode: str = "sdma"                       # "sdma" (2-phase zero-wait SDMA + ReBAR, default) or "nvme" (bg pread + ReBAR)
  io_workers: int = 2                            # ThreadPool workers for background NVMe pread refills
  spare_ram_slots_per_bank: int = 8              # Reserved free RAM slots per bank for 2-phase non-blocking async swaps
  sdma_staging_slots: int = 12                   # Disjoint AMD:0 host staging slots for 2-phase zero-wait async SDMA (~20 MiB)
  sync_swaps: bool = False                       # False = 2-phase non-blocking async eviction (both sdma & nvme); True = sync
  max_prefill_chunk: int = 32                    # Max prefill chunk size recorded in prefill_log
  hot_profile_path: str | Path | None = None     # Optional JSON profile of per-layer hot experts to preload straight into VRAM
  adaptive_throttle: bool = True                 # Marginal throttle (<82%: full, 82-88%: 2/rnd, >=88%: 1 every 2 rnds @ 2.0x hyst)


@dataclass
class ExclusiveStepStats:
  """Per-step telemetry returned by ExclusiveMoECache.step()."""
  mode: str  # "decode", "prefill", "prefill+decode", or "idle"
  selections: int = 0
  hits: int = 0
  misses: int = 0
  swaps: int = 0
  submitted_swaps: int = 0
  pending_swaps: int = 0
  bytes_promoted: int = 0
  bytes_evicted: int = 0
  promote_ms: float = 0.0
  evict_ms: float = 0.0
  bg_evict_ms: float = 0.0
  step_ms: float = 0.0


@dataclass
class _PendingSwap:
  """In-flight 2-phase non-blocking swap (either bg nvme pread or zero-wait async SDMA copyout)."""
  bank: ExclusiveExpertBank
  hot_ci: int
  hot_e: int
  r_slot: int         # Current RAM slot of E_hot (recycled to bank.free_ram_slots on commit)
  cold_ci: int
  cold_e: int
  v_slot: int         # Current VRAM slot of E_cold (receives E_hot on commit)
  r_spare: int        # Spare RAM slot receiving E_cold
  hot_score: float
  future: Future[tuple[int, float]] | None = None          # async nvme: returns (bytes_evicted, bg_io_ms)
  stg_idx: int | None = None                               # async sdma: staging pool slot index
  stg_views: list[tuple[str, Buffer, int]] | None = None   # async sdma: [(proj_name, staging_view, eb), ...]
  sdma_fence: int = 0                                      # async sdma: AMD:0 timeline target value
  evict_copied: bool = False                               # True if staging->RAM already ran GIL-free during draft_all
  evict_cp_ms: float = 0.0                                 # background staging->RAM copy time (ms)

  @property
  def hit_rate(self) -> float:
    return (self.hits / self.selections) if self.selections else 0.0


@dataclass(frozen=True)
class ExpertFileSource:
  """Immutable file-backed byte range for one layer's packed projection in a GGUF file."""
  filepath: str
  base_offset: int
  expert_bytes: int
  ggml_type: int
  in_features: int
  out_features: int

  def expert_offset(self, expert_id: int) -> int:
    return self.base_offset + expert_id * self.expert_bytes

  def filepaths(self) -> tuple[str, ...]:
    return (self.filepath,) if self.filepath else ()

  def read_expert_into(
    self, fds: dict[str, int], expert_id: int, dst_addr: int, dst_mv: memoryview, dst_off: int,
  ) -> None:
    _pread_into_buffer(fds[self.filepath], dst_addr, dst_mv, dst_off, self.expert_bytes, self.expert_offset(expert_id))


# ---------------------------------------------------------------------------
# Auto-Max VRAM Sizer, Dual-Timescale W-TinyLFU Policy, and Deferred Linear Helper
# ---------------------------------------------------------------------------

def detect_discrete_vram_mb(default_mb: float = 8176.0) -> float:
  """Read total VRAM MiB of the discrete AMD GPU from Linux sysfs (zero GPU runtime calls)."""
  import glob as _glob
  best = 0
  for p in _glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
    try:
      v = int(open(p).read().strip())
      if v > best:
        best = v
    except OSError:
      continue
  return (best / 1048576.0) if best > 0 else default_mb


def resolve_kv_device(
  kv_device: str | None,
  max_context: int,
  ram_device: str = "AMD:1",
) -> tuple[str, bool, bool]:
  """Resolve `--kv-device` spec into `(target_dev, host_pinned, include_blk40)`.

  Supported specs:
    - `None` / `"AMD:0"`: all 11 QSA KV caches on AMD:0 VRAM (current default, ~1.25 ms 10L)
    - `"AMD:0:host"`: 10 trunk QSA on AMD:0 host-pinned DDR5 via PCIe 4.0 x8 (ZERO cross-GPU hops,
      ~3.66 ms 10L, +660 MiB VRAM @ 32K); blk.40 stays on AMD:0 VRAM for <=32K, auto-offloaded >32K (+2.27 GiB @ 100K!)
    - `"AMD:0:host:kpvram"`: `kv_state` (1,360 MiB @ 128K Q8_0) + `cache_kg` (320 MiB) on AMD:0 host-pinned DDR5,
      while keeping `cache_kp` (80 MiB @ 128K) in AMD:0 VRAM (0.31 ms vs 6.0 ms/rnd indexer scan!)
    - `"AMD:0:host:all"`: all 11 QSA (incl. blk.40) on AMD:0 host-pinned DDR5 (+726 MiB @ 32K)
    - `"AMD:1"` / `"AMD:1:all"`: 780M USERPTR DDR5 (experimental cross-GPU path)
    - `"auto"`: `"AMD:0:host:kpvram"` when max_context > 32768 (avoids 1.36 GiB VRAM pressure with 0 cross-GPU hops
      and keeps `cache_kp` in VRAM), else `"AMD:0"` VRAM
    - Any explicit device (e.g. `"CPU"`, `"NULL:1"`): `(spec, False, True)` for testing
  """
  spec = (kv_device or "AMD:0").strip()
  sl = spec.lower()
  if sl == "auto":
    if max_context > 32768:
      return ("AMD:0", True, True)
    return ("AMD:0", False, False)
  if sl == "amd:0":
    return ("AMD:0", False, False)
  if sl == "amd:1":
    return ("AMD:1", True, max_context > 32768)
  if sl == "amd:1:all":
    return ("AMD:1", True, True)
  if sl in ("amd:0:host", "amd:0:host:kpvram"):
    return ("AMD:0", True, max_context > 32768)
  if sl in ("amd:0:host:all", "amd:0:host:kpvram:all"):
    return ("AMD:0", True, True)
  if sl.endswith(":host:kpvram:all"):
    return (spec[:-16], True, True)
  if sl.endswith(":host:kpvram"):
    return (spec[:-12], True, max_context > 32768)
  if sl.endswith(":host:all"):
    return (spec[:-9], True, True)
  if sl.endswith(":host"):
    return (spec[:-5], True, max_context > 32768)
  if sl.endswith(":all"):
    base = spec[:-4]
    return (base, base.upper().startswith("AMD:1"), True)
  return (spec, spec.upper().startswith("AMD:1"), True)


def resolve_kv_kp_vram(kv_device: str | None, max_context: int) -> bool:
  """Return True when QSA `cache_kp` (80 MiB @ 128K) should stay in AMD:0 VRAM even with host-pinned `kv_state`.

  Keeping `cache_kp` in VRAM avoids a ~6 ms/round PCIe bottleneck on `rdna3_idx_score` at 128K while
  still freeing 1,360 MiB of Q8_0 `kv_state` VRAM (+256 MiB net VRAM gain vs 32K VRAM-KV!).
  """
  if os.environ.get("QWEN4_KP_HOST", "0") == "1":
    return False
  if os.environ.get("QWEN4_KP_VRAM", "0") == "1":
    return True
  sl = (kv_device or "AMD:0").strip().lower()
  if ":kpvram" in sl:
    return True
  if sl == "auto" and max_context > 32768:
    return True
  return False


def compute_auto_vram_budget_mb(
  max_context: int,
  *,
  blk40_vram: bool = True,
  share_freqs_cis: bool = True,
  host_cache_kg: bool = True,
  kv_device: str = "AMD:0",
  ram_device: str = "AMD:1",
  chunk_size: int = 64,
  scratch_reserve_mb: float | None = None,
  vram_total_mb: float | None = None,
) -> float:
  """Compute exact max safe AMD:0 VRAM budget for Qwen4-35B-A3B ExclusiveMoECache.

  Keeps steady Used ~7.5-7.8 GB on an 8 GiB RX 7600S (8176 MiB):
    - max_context <= 8192: 350 MiB scratch reserve (full 5120 MiB @ 4K, 5027 MiB @ 8K!)
    - max_context >  8192: 600 MiB scratch reserve (+ chunk_reserve for cs > 128) for sparse prefill headroom:
        * kv_device="AMD:0"             (cs=64): ~5120 @ 4K, ~4592 @ 16K, ~4221 @ 32K, ~2644 @ 100K
        * kv_device="AMD:0:host:kpvram" (cs=64): keeps 1,360 MiB Q8_0 KV in DDR5 & 80 MiB `cache_kp` in VRAM @ 128K!
  """
  vtot = detect_discrete_vram_mb() if vram_total_mb is None else float(vram_total_mb)
  eff_scratch = (350.0 if max_context <= 8192 else 600.0) if scratch_reserve_mb is None else float(scratch_reserve_mb)
  static_mb = 2139.3 + (432.0 if blk40_vram else 0.0)
  kv_dev, kv_host, include_blk40 = resolve_kv_device(kv_device, max_context, ram_device)
  kp_vram = resolve_kv_kp_vram(kv_device, max_context)
  kv_offloaded = kv_host or (kv_dev.upper() != "AMD:0")
  n_qsa_vram = (0 if include_blk40 else 1) if kv_offloaded else 11
  n_kp_vram = (10 if blk40_vram is False else 11) if (kv_offloaded and kp_vram and kv_dev.upper() == "AMD:0") else n_qsa_vram
  kv_mb = n_qsa_vram * 2 * 2 * max_context * 256 * 2 / 1048576.0
  kg_mb = 0.0 if (host_cache_kg or kv_offloaded or max_context <= 2048) else (n_qsa_vram * max_context * 128 * 2 / 1048576.0)
  kp_mb = 0.0 if (max_context <= 2048 or n_kp_vram == 0) else (n_kp_vram * (max_context // 4) * 128 * 2 / 1048576.0)
  # 1x shared freqs_cis stays on AMD:0 for Q/K RoPE (64 f32 = 256 B/pos: 8.25 MiB @ 32K, 32.25 MiB @ 128K)
  n_freqs = 1 if share_freqs_cis else max(1, n_qsa_vram)
  freqs_mb = n_freqs * (max_context + max(int(chunk_size), 32)) * 64 * 4 / 1048576.0
  gdn_ple_mb = 42.1
  # Extra activation reserve for large prefill chunks (e.g. cs=512 -> +192 MiB for QKV/GDN/MoE/Indexer buffers)
  chunk_reserve_mb = max(0.0, (int(chunk_size) - 128) * 0.5)
  avail = vtot - static_mb - (kv_mb + kg_mb + kp_mb + freqs_mb + gdn_ple_mb) - eff_scratch - chunk_reserve_mb
  return round(max(512.0, avail), 1)


class DualTimescalePolicy(FrequencyHysteresisPolicy):
  """O(1)-update W-TinyLFU dual-timescale EMA policy with exact monotonic lazy-heap invariant.

  Maintains `scores[flat]` (fast EMA scaled by `scale`) AND `slow_scores[flat]` (slow EMA scaled
  by `scale_slow`, with `decay_slow > decay_fast`). Combined score in `scale`-units is:
    combined(flat) = (1 - w) * scores[flat] + w * slow_scores[flat] * (scale / scale_slow)
  Because `scale / scale_slow = (decay_slow / decay_fast)^step` is strictly increasing between
  renormalizations, `combined(flat)` is monotonically non-decreasing for every expert — keeping
  lazy min-heap victim selection 100% exact in O(log N) with zero full-heap rebuilds!
  """
  def __init__(
    self,
    num_layers: int,
    num_experts: int,
    *,
    decay: float = 0.990,
    decay_slow: float = 0.9992,
    slow_weight: float = 0.45,
    hysteresis: float = 1.25,
    min_hits_free: int = 1,
    min_hits_evict: int = 2,
    min_ema_admit: float = 1.15,
    cooldown_steps: int = 4,
  ):
    super().__init__(
      num_layers=num_layers,
      num_experts=num_experts,
      decay=decay,
      hysteresis=hysteresis,
      min_hits_free=min_hits_free,
      min_hits_evict=min_hits_evict,
      cooldown_steps=cooldown_steps,
    )
    self.decay_slow = max(decay_slow, decay)
    self.inv_decay_slow = 1.0 / self.decay_slow
    self.slow_weight = max(0.0, min(1.0, slow_weight))
    self.fast_weight = 1.0 - self.slow_weight
    self.min_ema_admit = max(0.0, min_ema_admit)
    self.slow_scores = array.array("d", [0.0]) * (num_layers * num_experts)
    self.scale_slow = 1.0
    self.slow_to_fast_ratio = 1.0

  def advance_step(self, n_steps: int = 1) -> bool:
    if n_steps <= 0:
      return False
    self.step_count += n_steps
    if self.decay < 1.0:
      self.scale *= self.inv_decay ** n_steps
    if self.slow_weight > 0.0 and self.decay_slow < 1.0:
      self.scale_slow *= self.inv_decay_slow ** n_steps
    if self.scale > 1e12 or self.scale_slow > 1e12:
      inv_f = 1.0 / self.scale
      sc_f = self.scores
      for i in range(len(sc_f)):
        sc_f[i] *= inv_f
      self.scale = 1.0
      if self.slow_weight > 0.0:
        inv_s = 1.0 / self.scale_slow
        sc_s = self.slow_scores
        for i in range(len(sc_s)):
          sc_s[i] *= inv_s
        self.scale_slow = 1.0
      self.slow_to_fast_ratio = 1.0
      return True
    self.slow_to_fast_ratio = self.scale / self.scale_slow if self.slow_weight > 0.0 else 1.0
    return False

  def combined_scaled_score(self, flat: int) -> float:
    if self.slow_weight <= 0.0:
      return self.scores[flat]
    return self.fast_weight * self.scores[flat] + self.slow_weight * self.slow_scores[flat] * self.slow_to_fast_ratio

  def combined_scores_array(self) -> array.array:
    if self.slow_weight <= 0.0:
      return self.scores
    fw, sw_r = self.fast_weight, self.slow_weight * self.slow_to_fast_ratio
    sc_f, sc_s = self.scores, self.slow_scores
    return array.array("d", (fw * sc_f[i] + sw_r * sc_s[i] for i in range(len(sc_f))))


def _call_linear_after(lin: Linear, inp: Tensor, dep_uop: UOp) -> Tensor:
  """Call `lin(inp)` strictly after `dep_uop` without adding a buffer cycle or extra copy kernel."""
  if getattr(lin, "packed", None) is not None and lin.packed.uop.is_realized:
    orig = lin.packed
    lin.packed = Tensor(orig.uop.after(dep_uop))
    try:
      return lin(inp)
    finally:
      lin.packed = orig
  if lin.weight.uop.is_realized:
    orig_w = lin.weight
    lin.weight = Tensor(orig_w.uop.after(dep_uop))
    try:
      return lin(inp)
    finally:
      lin.weight = orig_w
  return lin(inp)



# ---------------------------------------------------------------------------
# Freestanding C Control-Plane Accelerator (vmovntdqa + exact O(N_vram) scan + GIL-free batch copy)
# ---------------------------------------------------------------------------

_CTRL_C_SRC = r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long size_t;
typedef unsigned long uintptr_t;

#if defined(__AVX2__)
typedef long long __v4di __attribute__((__vector_size__(32)));
typedef int __v8si __attribute__((__vector_size__(32)));
typedef int __v8si_u __attribute__((__vector_size__(32), __aligned__(1)));
static inline void stream_read_i32(int32_t *dst, const int32_t *src, int32_t n_ints, int32_t use_nt) {
  if (use_nt && ((((uintptr_t)src) & 31u) == 0)) {
    int32_t i = 0;
    for (; i + 8 <= n_ints; i += 8) {
      __v4di v = __builtin_nontemporal_load((const __v4di *)(src + i));
      *(__v8si_u *)(dst + i) = (__v8si)v;
    }
    for (; i < n_ints; i++) dst[i] = src[i];
    __asm__ __volatile__("lfence" ::: "memory");
    return;
  }
  int32_t i = 0;
  for (; i + 8 <= n_ints; i += 8) {
    *(__v8si_u *)(dst + i) = *(__v8si_u *)(src + i);
  }
  for (; i < n_ints; i++) dst[i] = src[i];
}
#else
static inline void stream_read_i32(int32_t *dst, const int32_t *src, int32_t n_ints, int32_t use_nt) {
  (void)use_nt;
  for (int32_t i = 0; i < n_ints; i++) dst[i] = src[i];
}
#endif

#if defined(__AVX512F__)
typedef long long __v8di_u __attribute__((__vector_size__(64), __aligned__(1)));
static inline void fast_copy_bytes(uint8_t *dst, const uint8_t *src, size_t n) {
  size_t i = 0;
  for (; i + 256 <= n; i += 256) {
    __v8di_u a0 = *(__v8di_u *)(src + i);
    __v8di_u a1 = *(__v8di_u *)(src + i + 64);
    __v8di_u a2 = *(__v8di_u *)(src + i + 128);
    __v8di_u a3 = *(__v8di_u *)(src + i + 192);
    *(__v8di_u *)(dst + i) = a0;
    *(__v8di_u *)(dst + i + 64) = a1;
    *(__v8di_u *)(dst + i + 128) = a2;
    *(__v8di_u *)(dst + i + 192) = a3;
  }
  for (; i + 64 <= n; i += 64) {
    *(__v8di_u *)(dst + i) = *(__v8di_u *)(src + i);
  }
  for (; i < n; i++) dst[i] = src[i];
}
#elif defined(__AVX2__)
typedef long long __v4di_u __attribute__((__vector_size__(32), __aligned__(1)));
static inline void fast_copy_bytes(uint8_t *dst, const uint8_t *src, size_t n) {
  size_t i = 0;
  for (; i + 128 <= n; i += 128) {
    __v4di_u a0 = *(__v4di_u *)(src + i);
    __v4di_u a1 = *(__v4di_u *)(src + i + 32);
    __v4di_u a2 = *(__v4di_u *)(src + i + 64);
    __v4di_u a3 = *(__v4di_u *)(src + i + 96);
    *(__v4di_u *)(dst + i) = a0;
    *(__v4di_u *)(dst + i + 32) = a1;
    *(__v4di_u *)(dst + i + 64) = a2;
    *(__v4di_u *)(dst + i + 96) = a3;
  }
  for (; i + 32 <= n; i += 32) {
    *(__v4di_u *)(dst + i) = *(__v4di_u *)(src + i);
  }
  for (; i < n; i++) dst[i] = src[i];
}
#else
static inline void fast_copy_bytes(uint8_t *dst, const uint8_t *src, size_t n) {
  for (size_t i = 0; i < n; i++) dst[i] = src[i];
}
#endif

int32_t ctrl_ingest_routes(
    const int32_t *log_base,
    int32_t *log_clear_ptr,
    int32_t is_prefill_log,
    int32_t n_layers,
    int32_t num_experts,
    int32_t k,
    int32_t max_p,
    double inc_fast,
    double inc_slow,
    double *scores,
    double *slow_scores,
    int32_t *hits,
    const int32_t *sm_vram_cpu,
    int64_t *layer_sel_cum,
    int64_t *layer_hits_cum,
    uint32_t *miss_stamp,
    uint32_t cur_stamp,
    int32_t *out_miss_flats,
    int32_t start_n_misses,
    int32_t max_misses,
    int32_t *out_n_misses,
    int32_t *out_total_sel,
    int32_t *out_total_hits,
    int32_t *scratch_i32,
    int32_t use_nt
) {
  int32_t n_toks = 1;
  int32_t stride_ints = k;
  if (is_prefill_log) {
    stride_ints = max_p * k;
    n_toks = 0;
    for (int32_t t = 0; t < max_p; t++) {
      if (log_base[t * k] < 0) break;
      n_toks++;
    }
    if (n_toks <= 0) {
      *out_n_misses = start_n_misses;
      *out_total_sel = 0;
      *out_total_hits = 0;
      return 0;
    }
  } else {
    if (log_base[0] < 0) {
      *out_n_misses = start_n_misses;
      *out_total_sel = 0;
      *out_total_hits = 0;
      return 0;
    }
  }

  int32_t row_ints = n_toks * k;
  int32_t total_sel = 0;
  int32_t total_hits = 0;
  int32_t n_misses = start_n_misses;
  int32_t do_slow = (slow_scores != (double *)0 && inc_slow > 0.0);
  int32_t row_stack[64];
  int32_t *row_buf = (row_ints <= 64) ? row_stack : scratch_i32;

  for (int32_t ci = 0; ci < n_layers; ci++) {
    const int32_t *src = log_base + (size_t)ci * (size_t)stride_ints;
    stream_read_i32(row_buf, src, row_ints, use_nt);
    int32_t sm_base = ci * num_experts;
    int32_t l_sel = 0;
    int32_t l_hits = 0;
    for (int32_t j = 0; j < row_ints; j++) {
      int32_t eid = row_buf[j];
      if ((uint32_t)eid < (uint32_t)num_experts) {
        int32_t flat = sm_base + eid;
        scores[flat] += inc_fast;
        if (do_slow) slow_scores[flat] += inc_slow;
        hits[flat] += 1;
        l_sel++;
        if (sm_vram_cpu[flat] >= 0) {
          l_hits++;
        } else {
          if (miss_stamp[flat] != cur_stamp) {
            miss_stamp[flat] = cur_stamp;
            if (n_misses < max_misses) {
              out_miss_flats[n_misses++] = flat;
            }
          }
        }
      }
    }
    layer_sel_cum[ci] += (int64_t)l_sel;
    layer_hits_cum[ci] += (int64_t)l_hits;
    total_sel += l_sel;
    total_hits += l_hits;
  }

  // Clear ONLY layer 0 active ints AFTER all reads + drain WC buffers via sfence!
  if (log_clear_ptr != (int32_t *)0) {
    for (int32_t j = 0; j < row_ints; j++) log_clear_ptr[j] = -1;
#if defined(__x86_64__)
    __asm__ __volatile__("sfence" ::: "memory");
#endif
  }

  *out_n_misses = n_misses;
  *out_total_sel = total_sel;
  *out_total_hits = total_hits;
  return n_toks;
}

typedef struct {
  double gain_bytes;
  double score;
  int32_t bank_gid;
  int32_t flat;
} CandItem;

int32_t ctrl_plan_swaps(
    int32_t n_banks,
    const int32_t *bank_vram_offsets,
    const int32_t *bank_expert_bytes,
    const int32_t *bank_avail_spares,
    const int32_t *layer_to_bank,
    int32_t num_experts,
    const int32_t *vram_owner_flat,
    const int32_t *vram_promoted_step,
    const uint8_t *vram_in_flight,
    const uint8_t *expert_in_flight,
    const int32_t *sm_vram_cpu,
    const double *scores,
    const double *slow_scores,
    const int32_t *hits,
    double fast_weight,
    double slow_weight_ratio,
    int32_t cur_step,
    int32_t cooldown_steps,
    int32_t min_evict,
    double min_ema_thresh,
    double hysteresis,
    int32_t ignore_hysteresis,
    int32_t max_swaps,
    int32_t avail_sdma,
    const int32_t *miss_flats,
    int32_t n_misses,
    int32_t *out_bank_gid,
    int32_t *out_hot_flat,
    int32_t *out_cold_flat,
    int32_t *out_v_slot,
    double  *out_hot_score
) {
  if (max_swaps <= 0 || n_misses <= 0 || avail_sdma <= 0) return 0;
  if (n_banks > 16 || max_swaps > 64) return -1;
  int32_t cap_per_bank = max_swaps;

  double vic_score[16][64];
  int32_t vic_slot[16][64];
  int32_t vic_flat[16][64];
  int32_t vic_cnt[16];
  int32_t vic_pos[16];
  int32_t spares[16];
  uint8_t bank_has_miss[16];
  for (int32_t b = 0; b < n_banks; b++) bank_has_miss[b] = 0;

  for (int32_t i = 0; i < n_misses; i++) {
    int32_t f = miss_flats[i];
    int32_t b = layer_to_bank[f / num_experts];
    bank_has_miss[b] = 1;
  }

  int32_t do_slow = (slow_scores != (const double *)0 && slow_weight_ratio > 0.0);

  for (int32_t b = 0; b < n_banks; b++) {
    vic_cnt[b] = 0;
    vic_pos[b] = 0;
    spares[b] = bank_avail_spares[b];
    if (!bank_has_miss[b] || spares[b] <= 0) continue;

    int32_t k_lim = spares[b] < cap_per_bank ? spares[b] : cap_per_bank;
    int32_t off0 = bank_vram_offsets[b];
    int32_t off1 = bank_vram_offsets[b + 1];
    double *vs = vic_score[b];
    int32_t *vsl = vic_slot[b];
    int32_t *vf = vic_flat[b];
    int32_t cnt = 0;
    double worst = 1e308;

    for (int32_t idx = off0; idx < off1; idx++) {
      if (vram_in_flight[idx]) continue;
      int32_t f = vram_owner_flat[idx];
      if (f < 0 || expert_in_flight[f]) continue;
      if ((int64_t)cur_step - (int64_t)vram_promoted_step[idx] < (int64_t)cooldown_steps) continue;

      double sc = do_slow ? (fast_weight * scores[f] + slow_weight_ratio * slow_scores[f]) : scores[f];
      if (cnt < k_lim || sc < worst || (sc == worst && (idx - off0) < vsl[cnt - 1])) {
        int32_t local_slot = idx - off0;
        int32_t ins = cnt < k_lim ? cnt : (k_lim - 1);
        if (cnt < k_lim) cnt++;
        while (ins > 0 && (sc < vs[ins - 1] || (sc == vs[ins - 1] && local_slot < vsl[ins - 1]))) {
          vs[ins] = vs[ins - 1];
          vsl[ins] = vsl[ins - 1];
          vf[ins] = vf[ins - 1];
          ins--;
        }
        vs[ins] = sc;
        vsl[ins] = local_slot;
        vf[ins] = f;
        worst = vs[cnt - 1];
      }
    }
    vic_cnt[b] = cnt;
  }

  CandItem cands[256];
  int32_t cand_cap = max_swaps * 4;
  if (cand_cap > 256) cand_cap = 256;
  int32_t n_cands = 0;

  for (int32_t i = 0; i < n_misses; i++) {
    int32_t f = miss_flats[i];
    if (sm_vram_cpu[f] >= 0 || expert_in_flight[f]) continue;
    if (hits[f] < min_evict) continue;
    if (min_ema_thresh > 0.0 && scores[f] < min_ema_thresh) continue;
    int32_t b = layer_to_bank[f / num_experts];
    if (vic_cnt[b] <= 0) continue;
    double v_min = vic_score[b][0];
    double cs = do_slow ? (fast_weight * scores[f] + slow_weight_ratio * slow_scores[f]) : scores[f];
    if (!ignore_hysteresis && cs <= hysteresis * v_min) continue;
    double gain = (cs - v_min) * (double)bank_expert_bytes[b];

    if (n_cands < cand_cap || gain > cands[n_cands - 1].gain_bytes) {
      int32_t ins = n_cands < cand_cap ? n_cands : (cand_cap - 1);
      if (n_cands < cand_cap) n_cands++;
      while (ins > 0 && gain > cands[ins - 1].gain_bytes) {
        cands[ins] = cands[ins - 1];
        ins--;
      }
      cands[ins].gain_bytes = gain;
      cands[ins].score = cs;
      cands[ins].bank_gid = b;
      cands[ins].flat = f;
    }
  }

  uint8_t bank_rejected[16];
  for (int32_t b = 0; b < n_banks; b++) bank_rejected[b] = 0;
  int32_t n_planned = 0;

  for (int32_t i = 0; i < n_cands && n_planned < max_swaps && avail_sdma > 0; i++) {
    int32_t b = cands[i].bank_gid;
    if (bank_rejected[b]) continue;
    if (spares[b] <= 0 || vic_pos[b] >= vic_cnt[b]) {
      bank_rejected[b] = 1;
      continue;
    }
    int32_t vp = vic_pos[b];
    double vsc = vic_score[b][vp];
    double cs = cands[i].score;
    if (!ignore_hysteresis && cs <= hysteresis * vsc) {
      bank_rejected[b] = 1;
      continue;
    }
    vic_pos[b] = vp + 1;
    spares[b] -= 1;
    avail_sdma -= 1;
    out_bank_gid[n_planned] = b;
    out_hot_flat[n_planned] = cands[i].flat;
    out_cold_flat[n_planned] = vic_flat[b][vp];
    out_v_slot[n_planned] = vic_slot[b][vp];
    out_hot_score[n_planned] = cs;
    n_planned++;
  }

  return n_planned;
}

void ctrl_batch_memcpy(const uint64_t *dsts, const uint64_t *srcs, const uint64_t *sizes, int32_t count) {
  for (int32_t i = 0; i < count; i++) {
    fast_copy_bytes((uint8_t *)(uintptr_t)dsts[i], (const uint8_t *)(uintptr_t)srcs[i], (size_t)sizes[i]);
  }
}
"""

_CTRL_ACCEL_LIB: ctypes.CDLL | None = None
_CTRL_ACCEL_INIT: bool = False


class _ReadyFuture:
  """Zero-overhead already-resolved Future stand-in when C control phase ran inline (~12 us)."""
  __slots__ = ("_val",)
  def __init__(self, val: Any):
    self._val = val
  def result(self, timeout: float | None = None) -> Any:
    return self._val
  def done(self) -> bool:
    return True


def _get_ctrl_accel_lib() -> ctypes.CDLL | None:
  """Compile (once, content-addressed) & load the freestanding C control-plane accelerator."""
  global _CTRL_ACCEL_LIB, _CTRL_ACCEL_INIT
  if os.environ.get("EXCLUSIVECACHE_NO_C", "0") == "1":
    return None
  if _CTRL_ACCEL_INIT:
    return _CTRL_ACCEL_LIB
  _CTRL_ACCEL_INIT = True
  try:
    import hashlib as _hashlib
    import shutil as _shutil
    import subprocess as _subprocess
    clang = _shutil.which("clang")
    if not clang:
      return None
    arch = os.uname().machine if hasattr(os, "uname") else "x86_64"
    digest = _hashlib.sha256((_CTRL_C_SRC + "|" + arch).encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "qwen4-tg"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libexclusive_ctrl_{arch}_{digest}.so"
    if not so_path.exists():
      pid = os.getpid()
      c_tmp = cache_dir / f"exclusive_ctrl_{pid}_{digest}.c"
      so_tmp = cache_dir / f"libexclusive_ctrl_{pid}_{digest}.so"
      try:
        c_tmp.write_text(_CTRL_C_SRC, encoding="utf-8")
        cmd = [clang, "-O3", "-march=native", "-shared", "-fPIC", "-nostdlib", "-fno-builtin"]
        if _shutil.which("ld.lld") or _shutil.which("lld"):
          cmd.append("-fuse-ld=lld")
        cmd.extend([str(c_tmp), "-o", str(so_tmp)])
        _subprocess.run(cmd, check=True, stdout=_subprocess.DEVNULL, stderr=_subprocess.PIPE)
        os.replace(so_tmp, so_path)
      finally:
        for p in (c_tmp, so_tmp):
          try:
            if p.exists():
              p.unlink()
          except OSError:
            pass
    lib = ctypes.CDLL(str(so_path))
    lib.ctrl_ingest_routes.argtypes = [
      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
      ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
      ctypes.c_double, ctypes.c_double,
      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
      ctypes.c_void_p, ctypes.c_void_p,
      ctypes.c_void_p, ctypes.c_uint32,
      ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
      ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
      ctypes.c_void_p, ctypes.c_int32,
    ]
    lib.ctrl_ingest_routes.restype = ctypes.c_int32
    lib.ctrl_plan_swaps.argtypes = [
      ctypes.c_int32,
      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
      ctypes.c_int32,
      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
      ctypes.c_double, ctypes.c_double,
      ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
      ctypes.c_double, ctypes.c_double, ctypes.c_int32,
      ctypes.c_int32, ctypes.c_int32,
      ctypes.c_void_p, ctypes.c_int32,
      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.ctrl_plan_swaps.restype = ctypes.c_int32
    lib.ctrl_batch_memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
    lib.ctrl_batch_memcpy.restype = None
    _CTRL_ACCEL_LIB = lib
  except Exception:
    _CTRL_ACCEL_LIB = None
  return _CTRL_ACCEL_LIB


# ---------------------------------------------------------------------------
# Preallocated Exclusive Bank Buffers
# ---------------------------------------------------------------------------

class _ExclBankProj:
  """One fixed preallocated Buffer for a projection inside either bank_vram or bank_ram."""
  def __init__(
    self,
    device: str,
    use_host: bool,
    n_slots: int,
    expert_bytes: int,
    ggml_type: int,
    in_features: int,
    out_features: int,
    fallback_device: str | None = None,
  ):
    assert n_slots >= 1, f"n_slots must be >= 1, got {n_slots}"
    self.n_slots = n_slots
    self.expert_bytes = expert_bytes
    self.ggml_type = ggml_type
    self.in_features = in_features
    self.out_features = out_features
    self.raw_bytes = n_slots * expert_bytes
    self.use_host = use_host

    dev = Device.canonicalize(device)
    if use_host:
      spec = BufferSpec(host=True, cpu_access=True, nolru=True)
      gtt_spec = BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True)
      fb_dev = Device.canonicalize(fallback_device) if fallback_device is not None else dev
      # Try same-device USERPTR -> same-device GTT (keeps 55 GB/s AMD:1 DDR5!) before switching devices!
      candidates = [(dev, spec), (dev, gtt_spec)] + ([(fb_dev, spec), (fb_dev, gtt_spec)] if fb_dev != dev else [])
      last_err: Exception | None = None
      for cand_dev, cand_spec in candidates:
        try:
          self.buf = Buffer(cand_dev, self.raw_bytes, options=cand_spec, preallocate=True)
          dev = cand_dev
          break
        except (BlockingIOError, MemoryError) as err:
          last_err = err
      else:
        assert last_err is not None
        raise last_err
    else:
      # VRAM bank (AMD:0 ReBAR cpu_access=True) or CPU for unit tests
      spec = BufferSpec(host=(dev == "CPU"), cpu_access=True, nolru=True)
      self.buf = Buffer(dev, self.raw_bytes, options=spec, preallocate=True)

    self.device = dev
    self.tensor = Tensor(UOp.from_buffer(self.buf, dtypes.uint8))
    self.host_mv = self.buf.host.mv
    self.host_addr = self.buf.host.addr
    self._slot_views: dict[int, Buffer] = {}
    self._slot_uops: dict[int, UOp] = {}

  def slot_view(self, slot: int) -> Buffer:
    v = self._slot_views.get(slot)
    if v is None:
      v = self.buf.view(self.expert_bytes, slot * self.expert_bytes).ensure_allocated()
      self._slot_views[slot] = v
    return v

  def slot_uop(self, slot: int) -> UOp:
    u = self._slot_uops.get(slot)
    if u is None:
      u = UOp.from_buffer(self.slot_view(slot), dtypes.uint8)
      self._slot_uops[slot] = u
    return u


class ExclusiveExpertBank:
  """Exclusive (VRAM XOR RAM) pair of banks for a group of matching-quant MoE layers.

  Invariant: n_vram_slots + n_ram_slots == len(layer_ids) * num_experts.
  Every (cache_idx, expert_id) in this group owns EITHER one vram slot OR one ram slot.
  """
  def __init__(
    self,
    group_id: int,
    sig: BankSignature,
    vram_device: str,
    ram_device: str,
    ram_fallback_device: str | None,
    n_vram_slots: int,
    n_ram_data_slots: int,
    n_spare_ram_slots: int = 0,
  ):
    assert n_vram_slots >= 1 and n_ram_data_slots >= 0, f"need >=1 vram and >=0 ram slots, got {n_vram_slots}, {n_ram_data_slots}"
    assert n_spare_ram_slots >= 0, f"n_spare_ram_slots must be >= 0, got {n_spare_ram_slots}"
    self.is_all_vram = (n_ram_data_slots == 0)
    if self.is_all_vram:
      n_spare_ram_slots = 0
    n_ram_slots = n_ram_data_slots + n_spare_ram_slots
    self.group_id = group_id
    self.sig = sig
    self.vram_device = Device.canonicalize(vram_device)
    self.n_vram_slots = n_vram_slots
    self.n_ram_data_slots = n_ram_data_slots
    self.n_spare_ram_slots = n_spare_ram_slots
    self.n_ram_slots = n_ram_slots
    self.layer_ids: list[int] = []

    proj_specs: list[tuple[str, int, int, int]] = []
    if sig.expert_gate_up:
      proj_specs.append(("gate_up", sig.gate_typ, 2 * sig.hidden_dim, sig.dim))
    else:
      proj_specs.append(("gate", sig.gate_typ, sig.hidden_dim, sig.dim))
      proj_specs.append(("up", sig.up_typ, sig.hidden_dim, sig.dim))
    proj_specs.append(("down", sig.down_typ, sig.dim, sig.hidden_dim))

    self.proj_names = tuple(name for name, _, _, _ in proj_specs)
    self.vram_projs: dict[str, _ExclBankProj] = {}
    self.ram_projs: dict[str, _ExclBankProj] = {}

    # Allocate VRAM projections first, then allocate all RAM projections atomically on ONE device!
    for name, qtype, out_f, in_f in proj_specs:
      eb = _proj_expert_bytes(qtype, out_f, in_f)
      self.vram_projs[name] = _ExclBankProj(vram_device, False, n_vram_slots, eb, qtype, in_f, out_f)

    if self.is_all_vram:
      chosen_ram_dev = self.vram_device
    else:
      chosen_ram_dev = Device.canonicalize(ram_device)
      fb_ram_dev = Device.canonicalize(ram_fallback_device) if ram_fallback_device is not None else None
      try_devs = [chosen_ram_dev] + ([fb_ram_dev] if (fb_ram_dev and fb_ram_dev != chosen_ram_dev) else [])
      for target_dev in try_devs:
        alloced: dict[str, _ExclBankProj] = {}
        try:
          for name, qtype, out_f, in_f in proj_specs:
            eb = _proj_expert_bytes(qtype, out_f, in_f)
            # Same-device USERPTR -> GTT allowed inside _ExclBankProj; cross-device fallback retries whole group atomically!
            alloced[name] = _ExclBankProj(target_dev, True, n_ram_slots, eb, qtype, in_f, out_f, fallback_device=None)
          self.ram_projs = alloced
          chosen_ram_dev = target_dev
          break
        except (BlockingIOError, MemoryError):
          for p in alloced.values():
            p.buf.deallocate()
          if target_dev == try_devs[-1]:
            raise

      # Ensure all projections in ram_projs ended up on the same device
      ram_devs = {p.device for p in self.ram_projs.values()}
      assert len(ram_devs) == 1, f"group {group_id} RAM projections split across devices {ram_devs}; reduce vram/ram budget or set ram_group_devices"
    self.ram_device = chosen_ram_dev

    self.expert_total_bytes = sum(p.expert_bytes for p in self.vram_projs.values())
    self.vram_total_bytes = self.expert_total_bytes * n_vram_slots
    self.ram_total_bytes = self.expert_total_bytes * n_ram_slots

    # Exclusive ownership tables: every vram slot and n_ram_data_slots of ram_owner have an owner;
    # the remaining n_spare_ram_slots start free in free_ram_slots for 2-phase async swaps.
    self.vram_owner: list[tuple[int, int] | None] = [None] * n_vram_slots
    self.ram_owner: list[tuple[int, int] | None] = [None] * n_ram_slots
    self.free_ram_slots: list[int] = list(range(n_ram_data_slots, n_ram_slots))
    self.vram_promoted_step: list[int] = [-10**9] * n_vram_slots
    self._vram_min_heap: list[tuple[float, int]] = []

    # Telemetry
    self.swaps = 0

  def rebuild_heap(self, scores: array.array, num_experts: int, exclude_slots: set[int] | None = None) -> None:
    excl = exclude_slots if exclude_slots else ()
    self._vram_min_heap = [
      (scores[o[0] * num_experts + o[1]], slot)
      for slot, o in enumerate(self.vram_owner)
      if o is not None and slot not in excl
    ]
    heapq.heapify(self._vram_min_heap)


class ExclusiveCachedLayer:
  """Per-layer exclusive slot maps, route logs, and GGUF file offsets."""
  def __init__(
    self,
    layer_id: int,
    cache_idx: int,
    block: FFNBlock,
    bank: ExclusiveExpertBank,
    file_sources: dict[str, ExpertFileSource],
    slot_map_vram_buf: Buffer,
    slot_map_ram_buf: Buffer,
    route_log_buf: Buffer,
    prefill_log_buf: Buffer,
    num_experts: int,
    k: int,
    max_prefill_chunk: int,
    vram_arch: int | None,
    ram_arch: int | None,
    slot_map_ram_rdev_buf: Buffer | None = None,
  ):
    self.layer_id = layer_id
    self.cache_idx = cache_idx
    self.block = block
    self.bank = bank
    self.file_sources = file_sources
    self.num_experts = num_experts
    self.k = k
    self.max_prefill_chunk = max_prefill_chunk
    self.vram_arch = vram_arch
    self.ram_arch = ram_arch

    # Keep view Buffers alive so UOp.from_buffer(-id(buf)) stays unique and valid!
    self.slot_map_vram_buf = slot_map_vram_buf
    self.slot_map_ram_buf = slot_map_ram_buf
    self.route_log_buf = route_log_buf
    self.prefill_log_buf = prefill_log_buf

    self.slot_map_ram_rdev_buf = slot_map_ram_rdev_buf if slot_map_ram_rdev_buf is not None else slot_map_ram_buf
    self.slot_map_vram_tensor = Tensor(UOp.from_buffer(slot_map_vram_buf, dtypes.int32))
    self.slot_map_ram_tensor = Tensor(UOp.from_buffer(slot_map_ram_buf, dtypes.int32))
    self.slot_map_ram_rdev_tensor = (
      Tensor(UOp.from_buffer(slot_map_ram_rdev_buf, dtypes.int32))
      if slot_map_ram_rdev_buf is not None
      else self.slot_map_ram_tensor
    )
    self.route_log_tensor = Tensor(UOp.from_buffer(route_log_buf, dtypes.int32))
    self.prefill_log_tensor = Tensor(UOp.from_buffer(prefill_log_buf, dtypes.int32)).reshape(max_prefill_chunk, k)

    self.orig_feed_forward = block._feed_forward
    self.selections = 0
    self.hits = 0


# ---------------------------------------------------------------------------
# Quantized Bank Execution (AMD UIR fast path + pure-tinygrad CPU fallback)
# ---------------------------------------------------------------------------

def _fast_gated_activation(gate: Tensor, up: Tensor, config: Any) -> Tensor:
  """Single-kernel SwiGLU for standard Qwen4 (avoids gated_activation's extra .sigmoid().contiguous() kernel!)."""
  if config.situ is None and (config.swiglu_limit is None or config.swiglu_limit <= 0) and config.swiglu_alpha == 1.0 and config.swiglu_up_bias == 0.0:
    return gate * gate.sigmoid() * up
  return gated_activation(gate, up, config)


_RDNA3_PACK_RAM_ROUTE = bool(int(os.environ.get("RDNA3_PACK_RAM_ROUTE", "1")))
_AMD_MOE_FP16_IO = bool(int(os.environ.get("AMD_MOE_FP16_IO", "1")))
_AMD_MOE_FP16_IN = _AMD_MOE_FP16_IO and bool(int(os.environ.get("AMD_MOE_FP16_IN", "1")))
_AMD_MOE_FP16_OUT = _AMD_MOE_FP16_IO and bool(int(os.environ.get("AMD_MOE_FP16_OUT", "1")))


def _fused_shexp_act(blk: Any, x: Tensor, dep_uop: UOp | None = None, *, want_gl: bool = False) -> Any:
  """Fused single-kernel Q8_0 Gate+Up+SwiGLU (+ optional sh_gl in WG 0: 160 -> 40 kernels across 40L!)."""
  cfg = blk.config
  g_lin, u_lin = blk.ffn_gate_shexp, blk.ffn_up_shexp
  if getattr(g_lin, "ggml_type", None) is None and hasattr(g_lin, "set_quantized"):
    g_lin.set_quantized(g_lin.weight)
  if getattr(u_lin, "ggml_type", None) is None and hasattr(u_lin, "set_quantized"):
    u_lin.set_quantized(u_lin.weight)
  w_gl = blk.ffn_gate_inp_shexp["weight"] if (want_gl and hasattr(blk, "ffn_gate_inp_shexp")) else None
  if (
    cfg.situ is None and (cfg.swiglu_limit is None or cfg.swiglu_limit <= 0)
    and cfg.swiglu_alpha == 1.0 and cfg.swiglu_up_bias == 0.0
    and getattr(g_lin, "packed", None) is not None and getattr(u_lin, "packed", None) is not None
    and getattr(g_lin, "bias", None) is None and getattr(u_lin, "bias", None) is None
    and getattr(g_lin, "shard_axis", None) is None and getattr(u_lin, "shard_axis", None) is None
  ):
    try:
      from hcq_lab import rdna3_dense_t3 as _dt3
      from tinygrad.llm.model import _amd_target_cached
      tgt = _amd_target_cached(x.device)
      x_toks = 1
      for s in x.shape[:-1]:
        x_toks *= int(s)
      if tgt is not None and _dt3.can_dense_t3_q80_swiglu(g_lin.ggml_type, u_lin.ggml_type, g_lin.out_features, g_lin.in_features, x_toks, tgt[0]):
        dep_t = Tensor(dep_uop) if (dep_uop is not None and dep_uop.device == x.device) else None
        res = _dt3.dense_t3_q80_gate_up_swiglu(x, g_lin.packed, u_lin.packed, g_lin.out_features, g_lin.in_features, w_gl=w_gl, dep=dep_t)
        if want_gl:
          return res if isinstance(res, tuple) else (res, (x * w_gl).sum(axis=-1) if w_gl is not None else None)
        return res
    except Exception:
      pass
  if dep_uop is not None:
    sh_g = _call_linear_after(g_lin, x, dep_uop)
    sh_u = _call_linear_after(u_lin, x, dep_uop)
  else:
    sh_g = g_lin(x)
    sh_u = u_lin(x)
  act = _fast_gated_activation(sh_g, sh_u, cfg).contiguous()
  if want_gl:
    return act, ((x * w_gl).sum(axis=-1) if w_gl is not None else None)
  return act


_EXCL_GROUPED_MOE = bool(int(os.environ.get("EXCL_GROUPED_MOE", "1")))
_EXCL_PREFILL_OUT_FP16 = bool(int(os.environ.get("EXCL_PREFILL_OUT_FP16", "1")))
_EXCL_FUSED_PREFILL_ROUTER = bool(int(os.environ.get("EXCL_FUSED_PREFILL_ROUTER", "0")))


def _can_grouped_bank_proj(bproj: _ExclBankProj, B: int, Tm: int, slots: int, num_experts: int, arch: int | None) -> bool:
  is_exl3 = _is_exl3_qtype(bproj.ggml_type)
  if not _EXCL_GROUPED_MOE:
    return False
  if is_exl3:
    if arch not in (11, 12):
      return False
  elif arch != 11 or bproj.ggml_type not in _QUANT_TYPES:
    return False
  tokens_total = B * Tm * slots
  if num_experts < 1 or num_experts > _UIR_MAX_NUM_EXPERTS:
    return False
  if tokens_total < num_experts or (B * Tm) < 16:
    return False
  if bproj.out_features < 64 or (bproj.out_features % 64) != 0:
    return False
  if bproj.in_features < 256 or (bproj.in_features % 256) != 0:
    return False
  if bproj.out_features * bproj.in_features < 65536:
    return False
  return True


def _run_exclusive_bank_proj_grouped(
  bproj: _ExclBankProj,
  sel_local: Tensor,
  slot_map: Tensor,
  x: Tensor,
  num_experts: int,
  arch: int,
  lut: Tensor | None = None,
  route_cache: dict[int, tuple[UOp, UOp, UOp, UOp, UOp]] | None = None,
  quant_cache: dict[tuple[int, int, int], tuple[UOp, UOp]] | None = None,
) -> Tensor | None:
  """Grouped pooled-bank MoE projection (amd_moe_route + 1-wavefront slot_map remap + sdot4_moe / moe_wmma).

  Routes on logical expert IDs 0..num_experts-1 (-1 skipped natively by amd_moe_route!), remaps ONLY
  the <=512 tile_expert_id entries via slot_map -> pooled bank slots (0..6,700), and runs
  linear_quant_sdot4_moe / linear_quant_moe_wmma with 64-bit bank indexing so each active expert
  weight matrix is read ONCE per prefill chunk (packing up to 8-16 tokens per tile!).
  """
  T = sel_local.shape[1]
  sel_p, x_p = (sel_local, x) if isinstance(T, int) else (sel_local.pad_to(sel_local.max_shape, value=-1), x.pad_to(x.max_shape))
  B, Tm, slots = (int(s) for s in sel_p.shape[-3:])
  x_slots = int(x_p.shape[-2])
  assert x_slots in (1, slots), f"unexpected x_slots={x_slots} for slots={slots}"
  tokens_total = B * Tm * slots
  x_rows = B * Tm * x_slots
  x_share = slots // x_slots

  # RDNA3 WMMA v2 (M32, 16/32 occ) grouped MoE prefill (IQ3_XXS+IQ3_S on dGPU, IQ3_S on APU -> up to 7.89x!)
  try:
    import rdna3_moe_kernels as _rk
    if _rk.can_wmma_prefill_proj(
      bproj.ggml_type, Tm, bproj.out_features, bproj.in_features,
      x_share, num_experts, arch, bproj.device,
    ):
      ret = _rk.wmma_prefill_proj(
        bproj.tensor, sel_p, slot_map, x_p,
        bproj.ggml_type, bproj.n_slots, bproj.out_features, bproj.in_features,
        B, Tm, slots, x_slots, num_experts,
        lut=lut, route_cache=route_cache, quant_cache=quant_cache, orig_x_id=id(x),
      )
      return ret if isinstance(T, int) else ret[:, :T, :, :]
  except ImportError:
    pass

  kern = _get_kernel(
    "amd_gemv_quant_f32",
    qtype=bproj.ggml_type,
    tokens=tokens_total,
    x_rows=x_rows,
    out_features=bproj.out_features,
    in_features=bproj.in_features,
    raw_bytes=bproj.raw_bytes,
    group_rows=0,
    use_sel=1,
    x_share=x_share,
    ndev=1,
    arch=arch,
    num_experts=num_experts,
  )
  if kern is None or kern.op is not Ops.SINK or kern.arg is not None:
    return None
  calls = [u for u in kern.toposort() if u.op is Ops.CALL]
  if len(calls) < 2:
    return None
  moe_call = calls[-1]
  moe_name = getattr(moe_call.src[0].arg, "name", "")
  if not moe_name.startswith("linear_quant_"):
    return None
  route_call = next((c for c in calls if getattr(c.src[0].arg, "name", "") == "amd_moe_route"), None)
  if route_call is None:
    return None
  quant_call = next((c for c in calls if getattr(c.src[0].arg, "name", "") == "amd_quant_q8_1"), None)

  dev = bproj.device
  # Give every internal ALLOC buffer a fresh unique allocation on bproj.device (prevents cross-proj hash-cons collisions!)
  kern_dev = kern.substitute({
    b: UOp.alloc(b.shape, b.dtype, device=dev)
    for b in kern.toposort() if b.op is Ops.ALLOC and b.arg.device is None
  })
  calls_dev = [u for u in kern_dev.toposort() if u.op is Ops.CALL]
  moe_call = calls_dev[-1]
  route_call = next(c for c in calls_dev if getattr(c.src[0].arg, "name", "") == "amd_moe_route")
  quant_call = next((c for c in calls_dev if getattr(c.src[0].arg, "name", "") == "amd_quant_q8_1"), None)

  x_f = x_p if x_p.dtype == dtypes.float32 else x_p.float()
  x_flat = x_f.reshape(x_rows, bproj.in_features)
  sel_flat = (sel_p if sel_p.dtype == dtypes.int32 else sel_p.cast(dtypes.int32)).flatten()
  lut_uop = (lut.uop if isinstance(lut, Tensor) else lut) if lut is not None else _iq_lut(bproj.ggml_type, dev)
  out_buf = UOp.alloc((tokens_total, bproj.out_features), dtypes.float32, device=dev)

  param_map = {0: out_buf, 1: bproj.tensor.uop, 2: x_flat.uop, 3: sel_flat.uop, 4: lut_uop}
  p_subs = {p: param_map[p.arg.slot] for p in kern_dev.toposort() if p.op is Ops.PARAM and p.arg.slot in param_map}
  moe_bound = moe_call.substitute(p_subs)
  new_moe_src = list(moe_bound.src)

  # Reuse or compute (sorted_tok, tile_slot, tile_off, tile_cnt, meta) keyed by max_tiles
  max_tiles = int(moe_bound.src[1 + 6].shape[0])
  if route_cache is not None and max_tiles in route_cache:
    s_tok, t_slot, t_off, t_cnt, meta = route_cache[max_tiles]
  else:
    s_tok = moe_bound.src[1 + 5]
    t_exp = moe_bound.src[1 + 6]
    t_off = moe_bound.src[1 + 7]
    t_cnt = moe_bound.src[1 + 8]
    meta = moe_bound.src[1 + 9]
    t_slot = (
      slot_map[Tensor(t_exp).maximum(0).minimum(num_experts - 1)]
      .maximum(0)
      .minimum(bproj.n_slots - 1)
      .contiguous()
      .uop
    )
    if route_cache is not None:
      route_cache[max_tiles] = (s_tok, t_slot, t_off, t_cnt, meta)
  new_moe_src[1 + 5] = s_tok
  new_moe_src[1 + 6] = t_slot
  new_moe_src[1 + 7] = t_off
  new_moe_src[1 + 8] = t_cnt
  new_moe_src[1 + 9] = meta

  # Reuse or compute amd_quant_q8_1 (x_q8, x_d) across gate & up when identical x is passed!
  if quant_call is not None:
    qkey = (id(x), x_rows, bproj.in_features)
    if quant_cache is not None and qkey in quant_cache:
      x_q8, x_d = quant_cache[qkey]
      new_moe_src[1 + 2] = x_q8
      new_moe_src[1 + 3] = x_d
    elif quant_cache is not None:
      quant_cache[qkey] = (new_moe_src[1 + 2], new_moe_src[1 + 3])

  moe_final = moe_bound.replace(src=tuple(new_moe_src))
  ret = Tensor(out_buf.after(moe_final)).reshape(B, Tm, slots, bproj.out_features)
  return ret if isinstance(T, int) else ret[:, :T, :, :]


def _run_exclusive_bank_proj(
  bproj: _ExclBankProj,
  sel_slot: Tensor,
  x: Tensor,
  arch: int | None,
  lut: Tensor | None = None,
) -> Tensor:
  """Execute one quantized MoE projection on an exclusive bank with sel_slot (-1 -> 0.0f).

  Supports T=1 (decode), T=2,3 (MTP verify), and T>1 (prefill, symbolic or concrete).
  Automatically chunks along T if B*Tm*slots >= 512 and n_slots > 512 so amd_gemv_quant_f32
  always uses linear_quant (bounds = raw_bytes // expert_bytes == n_slots, never truncated at 512).
  """
  T = sel_slot.shape[1]
  sel_p, x_p = (sel_slot, x) if isinstance(T, int) else (sel_slot.pad_to(sel_slot.max_shape, value=-1), x.pad_to(x.max_shape))
  B, Tm, slots = (int(s) for s in sel_p.shape[-3:])
  x_slots = int(x_p.shape[-2])
  assert x_slots in (1, slots), f"unexpected x_slots={x_slots} for slots={slots}"

  if arch is not None and bproj.ggml_type in _QUANT_TYPES:
    tokens_total = B * Tm * slots
    # Guard against amd_moe_route num_experts<=512 truncation when n_slots > 512 and tokens >= 512
    if bproj.n_slots > _UIR_MAX_NUM_EXPERTS and (arch != 11 or tokens_total >= _UIR_MAX_NUM_EXPERTS):
      step_t = max(1, (_UIR_MAX_NUM_EXPERTS - 1) // (B * slots))
      chunks = []
      for t0 in range(0, Tm, step_t):
        t1 = min(Tm, t0 + step_t)
        chunks.append(_run_exclusive_bank_proj(bproj, sel_p[:, t0:t1, :], x_p[:, t0:t1, :, :], arch, lut=lut))
      ret = Tensor.cat(*chunks, dim=1)
      return ret if isinstance(T, int) else ret[:, :T, :, :]

    x_rows = B * Tm * x_slots
    x_f = x_p if x_p.dtype == dtypes.float32 else x_p.float()
    x_flat = x_f.reshape(x_rows, bproj.in_features)
    sel_flat = (sel_p if sel_p.dtype == dtypes.int32 else sel_p.cast(dtypes.int32)).flatten()
    out_shape = (tokens_total, bproj.out_features)
    out = _run_kernel(
      "amd_gemv_quant_f32",
      out_shape,
      bproj.device,
      bproj.tensor,
      x_flat,
      sel_flat,
      lut if lut is not None else _iq_lut(bproj.ggml_type, bproj.device),
      axis=None,
      qtype=bproj.ggml_type,
      tokens=tokens_total,
      x_rows=x_rows,
      out_features=bproj.out_features,
      in_features=bproj.in_features,
      raw_bytes=bproj.raw_bytes,
      group_rows=0,
      use_sel=1,
      x_share=slots // x_slots,
      ndev=1,
      arch=arch,
      num_experts=min(bproj.n_slots, _UIR_MAX_NUM_EXPERTS),
    )
    assert out is not None, f"amd_gemv_quant_f32 failed for exclusive bank qtype={bproj.ggml_type}"
    ret = out.reshape(B, Tm, slots, bproj.out_features)
    return ret if isinstance(T, int) else ret[:, :T, :, :]

  # Pure-tinygrad fallback (used for DEV=CPU unit tests; slices only the selected expert bytes!)
  safe_sel = sel_p.cast(dtypes.int32).maximum(0)
  raw_2d = bproj.tensor.reshape(bproj.n_slots, bproj.expert_bytes)
  gathered_bytes = raw_2d[safe_sel.flatten()].flatten()
  n_sel = B * Tm * slots
  w_sel = ggml_data_to_tensor(gathered_bytes, n_sel * bproj.out_features * bproj.in_features, bproj.ggml_type).reshape(
    B, Tm, slots, bproj.out_features, bproj.in_features
  )
  x_exp = x_p.float().expand(B, Tm, slots, bproj.in_features) if x_slots == 1 else x_p.float()
  ret = (x_exp.unsqueeze(-2) @ w_sel.transpose(-1, -2)).squeeze(-2)
  ret = (sel_p >= 0).unsqueeze(-1).where(ret, 0.0)
  return ret if isinstance(T, int) else ret[:, :T, :, :]


# ---------------------------------------------------------------------------
# ExclusiveMoECache Controller
# ---------------------------------------------------------------------------

class ExclusiveMoECache:
  """Exclusive (VRAM XOR RAM) Zero-Readback Swap Cache covering all MoE layers."""

  def __init__(
    self,
    model: Transformer,
    expert_file_sources: dict[int, dict[str, ExpertFileSource]],
    config: ExclusiveCacheConfig | None = None,
    *,
    initial_ram_buffers: dict[int, dict[str, memoryview]] | None = None,
  ):
    """Initialize ExclusiveMoECache and stream all experts into bank_vram XOR bank_ram.

    Args:
      model: Transformer whose dense/shexp/output weights are already loaded on vram_device.
      expert_file_sources: {layer_id: {proj_name: ExpertFileSource}} from GGUF header (or synthetic test file).
      config: ExclusiveCacheConfig.
      initial_ram_buffers: Optional in-memory override {layer_id: {proj_name: memoryview}} for CPU tests without files.
    """
    self.model = model
    self.config = config if config is not None else ExclusiveCacheConfig()
    cfg = self.config
    assert cfg.evict_mode in ("nvme", "sdma"), f"evict_mode must be 'nvme' or 'sdma', got {cfg.evict_mode!r}"

    self.vram_device = Device.canonicalize(cfg.vram_device)
    self.num_experts = model.config.num_experts
    self.k = model.config.num_experts_per_tok
    assert self.num_experts > 0 and self.k > 0, "Model does not appear to be an MoE Transformer"

    self.vram_arch = _excl_amd_arch(self.vram_device)

    # Open read-only file descriptors for every unique file referenced by expert_file_sources
    self._fds: dict[str, int] = {}
    for srcs in expert_file_sources.values():
      for src in srcs.values():
        for fp in src.filepaths():
          if fp and fp not in self._fds:
            self._fds[fp] = os.open(fp, os.O_RDONLY)

    # 1. Group layers by BankSignature
    grouped: dict[BankSignature, list[tuple[int, FFNBlock, dict[str, ExpertFileSource]]]] = {}
    for il in sorted(expert_file_sources.keys()):
      blk = model.blk[il]
      srcs = expert_file_sources[il]
      expert_dim = blk.config.expert_latent_dim or blk.config.dim
      if blk.config.expert_gate_up:
        sig = BankSignature(srcs["gate_up"].ggml_type, -1, srcs["down"].ggml_type, expert_dim, blk.config.hidden_dim, True)
      else:
        sig = BankSignature(
          srcs["gate"].ggml_type, srcs["up"].ggml_type, srcs["down"].ggml_type, expert_dim, blk.config.hidden_dim, False
        )
      grouped.setdefault(sig, []).append((il, blk, srcs))

    ordered_sigs = list(grouped.keys())
    assert ordered_sigs, "No MoE layers provided to ExclusiveMoECache"

    # 2. Compute exclusive (n_vram_slots, n_ram_slots) per group within vram_budget_mb
    vram_counts = self._compute_vram_slot_counts(ordered_sigs, grouped, cfg)

    self._async_swaps = not cfg.sync_swaps
    n_spare = max(1, cfg.spare_ram_slots_per_bank) if self._async_swaps else 0

    self.banks: list[ExclusiveExpertBank] = []
    self._sig_to_bank: dict[BankSignature, ExclusiveExpertBank] = {}
    for gid, sig in enumerate(ordered_sigs):
      items = grouped[sig]
      total_group_experts = len(items) * self.num_experts
      n_vram = min(max(1, vram_counts[gid]), total_group_experts)
      n_ram_data = total_group_experts - n_vram
      eff_spare = 0 if n_ram_data == 0 else n_spare
      ram_dev = cfg.ram_group_devices[gid] if (cfg.ram_group_devices and gid in cfg.ram_group_devices) else cfg.ram_device
      bank = ExclusiveExpertBank(
        gid, sig, self.vram_device, ram_dev, cfg.ram_fallback_device, n_vram, n_ram_data, n_spare_ram_slots=eff_spare
      )
      self.banks.append(bank)
      self._sig_to_bank[sig] = bank
    self.is_all_vram = all(b.is_all_vram for b in self.banks)

    # 3. Allocate shared coherent host buffers for slot_map_vram, slot_map_ram, route_log, prefill_log
    cached_specs: list[tuple[int, FFNBlock, ExclusiveExpertBank, dict[str, ExpertFileSource]]] = []
    for sig, items in grouped.items():
      bank = self._sig_to_bank[sig]
      for il, blk, srcs in items:
        cached_specs.append((il, blk, bank, srcs))
    cached_specs.sort(key=lambda x: x[0])

    n_cached = len(cached_specs)
    self._coherent_spec = BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True)
    self.slot_map_vram_buf = Buffer(self.vram_device, n_cached * self.num_experts * 4, options=self._coherent_spec, preallocate=True)
    self.slot_map_ram_buf = Buffer(self.vram_device, n_cached * self.num_experts * 4, options=self._coherent_spec, preallocate=True)
    self.route_log_buf = Buffer(self.vram_device, n_cached * self.k * 4, options=self._coherent_spec, preallocate=True)
    self.prefill_log_buf = Buffer(
      self.vram_device, n_cached * cfg.max_prefill_chunk * self.k * 4, options=self._coherent_spec, preallocate=True
    )

    self._sm_vram_i32 = self.slot_map_vram_buf.host.view(fmt="i")
    self._sm_ram_i32 = self.slot_map_ram_buf.host.view(fmt="i")
    self._route_log_i32 = self.route_log_buf.host.view(fmt="i")
    self._prefill_log_i32 = self.prefill_log_buf.host.view(fmt="i")
    # Mirror slot_map_ram directly in coherent uncached host memory on each distinct ram_device (e.g. AMD:1, 40 KB!)
    # Eliminates cross-GPU SDMA copy of slot_map_ram AND prevents any AMD:0 vs AMD:1 split-brain or L2 staleness!
    self._slot_map_ram_rdev_bufs: dict[str, Buffer] = {}
    self._sm_ram_rdev_mvs: list[Any] = []
    for bank in self.banks:
      rdev = bank.ram_device
      if rdev != self.vram_device and rdev not in self._slot_map_ram_rdev_bufs:
        rbuf = Buffer(rdev, n_cached * self.num_experts * 4, options=self._coherent_spec, preallocate=True)
        rmv = rbuf.host.view(fmt="i")
        self._slot_map_ram_rdev_bufs[rdev] = rbuf
        self._sm_ram_rdev_mvs.append(rmv)

    for mv in (self._sm_vram_i32, self._sm_ram_i32, self._route_log_i32, self._prefill_log_i32, *self._sm_ram_rdev_mvs):
      for i in range(len(mv)):
        mv[i] = -1

    # CPU-side mirrors & burst-copy scratch buffers (avoids 1,920 uncached 4B reads/writes in step()!)
    self._sm_vram_cpu = array.array("i", [-1]) * (n_cached * self.num_experts)
    self._sm_ram_cpu = array.array("i", [-1]) * (n_cached * self.num_experts)
    self._route_log_addr = self.route_log_buf.host.addr
    self._prefill_log_addr = self.prefill_log_buf.host.addr
    self._route_scratch = array.array("i", [0]) * (n_cached * self.k)
    self._route_scratch_addr, _ = self._route_scratch.buffer_info()
    self._prefill_scratch = array.array("i", [0]) * (n_cached * cfg.max_prefill_chunk * self.k)
    self._prefill_scratch_addr, _ = self._prefill_scratch.buffer_info()
    self._iq_lut_cache: dict[tuple[int, str], Tensor] = {}

    # 4. Instantiate ExclusiveCachedLayer objects
    self.layers: list[ExclusiveCachedLayer] = []
    self.layer_by_id: dict[int, ExclusiveCachedLayer] = {}
    for cache_idx, (il, blk, bank, srcs) in enumerate(cached_specs):
      bank.layer_ids.append(il)
      ram_arch = _excl_amd_arch(bank.ram_device)

      smv_view = self.slot_map_vram_buf.view(self.num_experts * 4, cache_idx * self.num_experts * 4).ensure_allocated()
      smr_view = self.slot_map_ram_buf.view(self.num_experts * 4, cache_idx * self.num_experts * 4).ensure_allocated()
      rl_view = self.route_log_buf.view(self.k * 4, cache_idx * self.k * 4).ensure_allocated()
      pl_view = self.prefill_log_buf.view(
        cfg.max_prefill_chunk * self.k * 4, cache_idx * cfg.max_prefill_chunk * self.k * 4
      ).ensure_allocated()

      rbuf_dev = self._slot_map_ram_rdev_bufs.get(bank.ram_device)
      smr_rdev_view = (
        rbuf_dev.view(self.num_experts * 4, cache_idx * self.num_experts * 4).ensure_allocated()
        if rbuf_dev is not None
        else None
      )
      cl = ExclusiveCachedLayer(
        il, cache_idx, blk, bank, srcs, smv_view, smr_view, rl_view, pl_view,
        self.num_experts, self.k, cfg.max_prefill_chunk, self.vram_arch, ram_arch,
        slot_map_ram_rdev_buf=smr_rdev_view,
      )
      self.layers.append(cl)
      self.layer_by_id[il] = cl

    # 5. Allocate reusable swap helpers: ThreadPoolExecutor (for nvme) and SDMA staging pool (for sdma)
    self._io_pool = ThreadPoolExecutor(max_workers=max(1, cfg.io_workers))
    self._ctrl_pool = ThreadPoolExecutor(max_workers=1)
    self._active_step_fut: Future[Any] | None = None
    vdev_obj = Device[self.vram_device]
    self._vram_timeline_u64 = vdev_obj.timeline.host.view(fmt="Q") if hasattr(vdev_obj, "timeline") else None
    self._sdma_staging_base: Buffer | None = None
    self._sdma_staging: list[Buffer] | None = None
    self._sdma_tmp_hot: dict[str, Any] = {}
    self._sdma_pool_base: Buffer | None = None
    self._sdma_pool: list[list[Buffer]] = []
    self._sdma_view_cache: dict[tuple[int, int, int], tuple[Buffer, UOp]] = {}
    self._sdma_compiled: dict[int, UOp] = {}
    self._sdma_linked: dict[tuple[int, int], UOp] = {}
    self._free_sdma_slots: list[int] = []
    self._n_sdma_slots: int = 0
    if cfg.evict_mode == "sdma" and not self.is_all_vram:
      if self._async_swaps:
        self._ensure_sdma_async_pool()
      else:
        self._ensure_sdma_staging()

    # 6. Policy (W-TinyLFU dual-timescale EMA + recent 2-hit admission gate)
    self.policy = DualTimescalePolicy(
      num_layers=n_cached,
      num_experts=self.num_experts,
      decay=cfg.decay,
      decay_slow=cfg.decay_slow,
      slow_weight=cfg.slow_weight,
      hysteresis=cfg.hysteresis,
      min_hits_free=1,
      min_hits_evict=cfg.min_hits_evict,
      min_ema_admit=cfg.min_ema_admit,
      cooldown_steps=cfg.cooldown_steps,
    )

    # 6b. Flat C control-plane state mirrors (35 KB, L1/L2 resident; zero overhead if C disabled)
    self._c_accel = _get_ctrl_accel_lib()
    self._c_use_ingest = (self._c_accel is not None) and (os.environ.get("EXCLUSIVECACHE_C_INGEST", "1") != "0")
    self._c_use_plan = (self._c_accel is not None) and (os.environ.get("EXCLUSIVECACHE_C_PLAN", "1") != "0")
    self._c_use_memcpy = (self._c_accel is not None) and (os.environ.get("EXCLUSIVECACHE_C_MEMCPY", "1") != "0")
    self._c_use_bg_cp = (self._c_accel is not None) and (os.environ.get("EXCLUSIVECACHE_BG_CP", "0") == "1")
    self._c_use_nt_load = 1 if os.environ.get("EXCLUSIVECACHE_NT_LOAD", "0") == "1" else 0
    self._c_heap_dirty = False
    self._active_step_state: tuple[Any, list[_PendingSwap] | None, Future[float] | None, bool] | None = None
    self._bank_vram_offsets = array.array("i", [0])
    total_vram_slots_c = 0
    for b in self.banks:
      total_vram_slots_c += b.n_vram_slots
      self._bank_vram_offsets.append(total_vram_slots_c)
    self._bank_expert_bytes = array.array(
      "i", [sum(vp.expert_bytes for vp in b.vram_projs.values()) for b in self.banks]
    )
    self._bank_avail_spares = array.array("i", [0] * len(self.banks))
    self._layer_to_bank = array.array("i", [cl.bank.group_id for cl in self.layers])
    self._vram_owner_flat = array.array("i", [-1]) * max(total_vram_slots_c, 1)
    self._vram_promoted_flat = array.array("i", [-10**9]) * max(total_vram_slots_c, 1)
    self._vram_in_flight_u8 = bytearray(max(total_vram_slots_c, 1))
    self._vram_in_flight_c = (ctypes.c_uint8 * len(self._vram_in_flight_u8)).from_buffer(self._vram_in_flight_u8)
    total_exp_slots_c = max(n_cached * self.num_experts, 1)
    self._expert_in_flight_u8 = bytearray(total_exp_slots_c)
    self._expert_in_flight_c = (ctypes.c_uint8 * total_exp_slots_c).from_buffer(self._expert_in_flight_u8)
    self._c_layer_sel_cum = array.array("q", [0]) * max(n_cached, 1)
    self._c_layer_hits_cum = array.array("q", [0]) * max(n_cached, 1)
    self._c_miss_stamp = array.array("I", [0]) * total_exp_slots_c
    self._c_stamp_seq = 0
    self._c_miss_flats = array.array("i", [0]) * total_exp_slots_c
    self._c_row_scratch = array.array("i", [0]) * max(cfg.max_prefill_chunk * self.k, 64)
    self._c_out_bg = array.array("i", [0]) * 64
    self._c_out_hf = array.array("i", [0]) * 64
    self._c_out_cf = array.array("i", [0]) * 64
    self._c_out_vs = array.array("i", [0]) * 64
    self._c_out_hs = array.array("d", [0.0]) * 64
    self._c_n_misses_out = ctypes.c_int32(0)
    self._c_tsel_out = ctypes.c_int32(0)
    self._c_thits_out = ctypes.c_int32(0)
    self._c_cp_dsts = array.array("Q", [0]) * 128
    self._c_cp_srcs = array.array("Q", [0]) * 128
    self._c_cp_sizes = array.array("Q", [0]) * 128
    self._deferred_prefill_miss_flats: set[int] = set()

    # 7. Initial exclusive population: stream every expert directly into bank_vram XOR bank_ram!
    self._initial_populate(initial_ram_buffers=initial_ram_buffers)

    # 8. Attach _exclusive_feed_forward to every cached FFNBlock
    for cl in self.layers:
      cl.block._feed_forward = self._make_exclusive_feed_forward(cl)  # type: ignore[method-assign]

    self._attached = True
    self._closed = False
    self._decode_steps = 0
    self._verify_rounds = 0
    self._rolling_hit_rate: float | None = None
    self._prefill_steps = 0
    self._total_selections = 0
    self._total_hits = 0
    self._decode_selections = 0
    self._decode_hits = 0
    self._total_swaps = 0
    self._total_bytes_promoted = 0
    self._total_bytes_evicted = 0
    self._pending_swaps: list[_PendingSwap] = []
    self._in_flight_experts: set[tuple[int, int]] = set()
    self._in_flight_vram_slots: set[tuple[int, int]] = set()
    self._total_promote_ms = 0.0
    self._total_evict_ms = 0.0
    self._total_evict_submit_ms = 0.0
    self._total_bg_evict_ms = 0.0
    self._total_step_ms = 0.0

  def _ensure_sdma_staging(self) -> None:
    if self._sdma_staging is not None:
      return
    max_proj_bytes = max(p.expert_bytes for b in self.banks for p in b.vram_projs.values())
    n_projs = max(len(b.vram_projs) for b in self.banks)
    stride = ((max_proj_bytes + 4095) // 4096) * 4096
    self._sdma_staging_base = Buffer(
      self.vram_device, stride * n_projs, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True
    )
    self._sdma_staging = [self._sdma_staging_base.view(stride, i * stride).ensure_allocated() for i in range(n_projs)]
    self._sdma_tmp_hot = {name: (ctypes.c_char * max_proj_bytes)() for name in ("gate", "up", "gate_up", "down")}

  def _get_sdma_compiled(self, bank: ExclusiveExpertBank) -> UOp:
    lin = self._sdma_compiled.get(bank.group_id)
    if lin is None:
      calls = []
      for pidx, pname in enumerate(bank.proj_names):
        eb = bank.vram_projs[pname].expert_bytes
        pd = UOp.param(2 * pidx, dtypes.uint8, eb, self.vram_device)
        ps = UOp.param(2 * pidx + 1, dtypes.uint8, eb, self.vram_device)
        calls.append(pd.store_call(ps))
      lin = compile_linear(UOp(Ops.LINEAR, src=tuple(calls)), cache=True)
      self._sdma_compiled[bank.group_id] = lin
    return lin

  def _get_sdma_linked(self, bank: ExclusiveExpertBank, stg_idx: int) -> UOp:
    key = (bank.group_id, stg_idx)
    linked = self._sdma_linked.get(key)
    if linked is None:
      # Each (bank, stg_idx) owns its own persistent HCQ cmdbuf -> zero overwrite races & zero Buffer._free() syncs!
      linked = link_linear(self._get_sdma_compiled(bank))
      self._sdma_linked[key] = linked
    return linked

  def _ensure_sdma_async_pool(self) -> None:
    if self._sdma_pool:
      return
    max_proj_bytes = max(p.expert_bytes for b in self.banks for p in b.vram_projs.values())
    n_projs = max(len(b.vram_projs) for b in self.banks)
    stride = ((max_proj_bytes + 4095) // 4096) * 4096
    n_slots = max(1, self.config.sdma_staging_slots)
    slot_stride = stride * n_projs
    self._sdma_pool_base = Buffer(
      self.vram_device, slot_stride * n_slots, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True
    )
    self._sdma_pool = [
      [self._sdma_pool_base.view(stride, s * slot_stride + i * stride).ensure_allocated() for i in range(n_projs)]
      for s in range(n_slots)
    ]
    self._free_sdma_slots = list(range(n_slots))
    self._n_sdma_slots = n_slots
    # Pre-compile & pre-link persistent HCQ SDMA cmdbufs at init (zero first-token link jitter!)
    for bank in self.banks:
      self._get_sdma_compiled(bank)
      for s in range(n_slots):
        self._get_sdma_linked(bank, s)

  def _get_sdma_slot_view(self, stg_idx: int, proj_idx: int, nbytes: int) -> tuple[Buffer, UOp]:
    key = (stg_idx, proj_idx, nbytes)
    entry = self._sdma_view_cache.get(key)
    if entry is None:
      v = self._sdma_pool[stg_idx][proj_idx].view(nbytes, 0).ensure_allocated()
      entry = (v, UOp.from_buffer(v, dtypes.uint8))
      self._sdma_view_cache[key] = entry
    return entry

  @staticmethod
  def _compute_vram_slot_counts(
    sigs: list[BankSignature],
    grouped: dict[BankSignature, list[tuple[int, FFNBlock, dict[str, ExpertFileSource]]]],
    cfg: ExclusiveCacheConfig,
  ) -> list[int]:
    if cfg.vram_slots_per_group is not None:
      return [cfg.vram_slots_per_group[gid] for gid in range(len(sigs))]

    budget_bytes = int(cfg.vram_budget_mb * 1024 * 1024)
    assert budget_bytes > 0, f"vram_budget_mb must be > 0, got {cfg.vram_budget_mb}"

    eb_per_g: list[int] = []
    max_vram_per_g: list[int] = []
    layer_counts: list[int] = []
    for sig in sigs:
      items = grouped[sig]
      _, blk0, srcs0 = items[0]
      eb = sum(s.expert_bytes for s in srcs0.values())
      eb_per_g.append(eb)
      layer_counts.append(len(items))
      max_vram_per_g.append(len(items) * blk0.config.num_experts)

    weighted_cost = sum(lc * eb for lc, eb in zip(layer_counts, eb_per_g))
    slots_per_layer = budget_bytes / max(weighted_cost, 1)
    counts = [min(max_vram_per_g[i], max(1, int(math.floor(layer_counts[i] * slots_per_layer)))) for i in range(len(sigs))]

    while sum(c * eb for c, eb in zip(counts, eb_per_g)) > budget_bytes:
      best = max(range(len(counts)), key=lambda i: counts[i] * eb_per_g[i] if counts[i] > 1 else -1)
      if counts[best] <= 1:
        break
      counts[best] -= 1

    rem = budget_bytes - sum(c * eb for c, eb in zip(counts, eb_per_g))
    while True:
      added = False
      for i in range(len(counts)):
        if counts[i] < max_vram_per_g[i] and rem >= eb_per_g[i]:
          counts[i] += 1
          rem -= eb_per_g[i]
          added = True
      if not added:
        break
    return counts

  def _set_exclusive_location(self, cache_idx: int, expert_id: int, vram_slot: int, ram_slot: int) -> None:
    assert (vram_slot >= 0) ^ (ram_slot >= 0), f"XOR invariant violated: vram={vram_slot}, ram={ram_slot}"
    flat = cache_idx * self.num_experts + expert_id
    self._sm_vram_cpu[flat] = vram_slot
    self._sm_ram_cpu[flat] = ram_slot
    self._sm_vram_i32[flat] = vram_slot
    self._sm_ram_i32[flat] = ram_slot
    for rmv in self._sm_ram_rdev_mvs:
      rmv[flat] = ram_slot

  @staticmethod
  def _load_hot_profile_layers(
    path: str | Path | None,
  ) -> dict[int, tuple[list[int], list[float], list[int]]]:
    """Load per-layer hot expert ordering from JSON if `path` exists; returns {} if missing."""
    if not path:
      return {}
    fp = Path(path)
    if not fp.exists():
      return {}
    data = json.loads(fp.read_text(encoding="utf-8"))
    layers_obj = data.get("layers") if isinstance(data, dict) else None
    if not isinstance(layers_obj, dict):
      return {}
    out: dict[int, tuple[list[int], list[float], list[int]]] = {}
    for k_str, entry in layers_obj.items():
      try:
        il = int(k_str)
      except (TypeError, ValueError):
        continue
      if isinstance(entry, list):
        out[il] = (entry, [], [])
      elif isinstance(entry, dict) and isinstance(entry.get("order"), list):
        out[il] = (
          entry["order"],
          entry.get("scores") if isinstance(entry.get("scores"), list) else [],
          entry.get("hits") if isinstance(entry.get("hits"), list) else [],
        )
    return out

  def save_hot_profile(self, path: str | Path) -> Path:
    """Save per-layer experts sorted by descending EMA hotness + hit counts to a compact JSON file."""
    fp = Path(path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    ne = self.num_experts
    scores = self.policy.scores
    hits = self.policy.hits
    layers_out: dict[str, dict[str, Any]] = {}
    for cl in self.layers:
      base = cl.cache_idx * ne
      ranked = sorted(
        range(ne),
        key=lambda e: (scores[base + e], hits[base + e], -e),
        reverse=True,
      )
      layers_out[str(cl.layer_id)] = {
        "order": ranked,
        "scores": [round(float(scores[base + e]), 6) for e in ranked],
        "hits": [int(hits[base + e]) for e in ranked],
      }
    payload = {
      "version": 1,
      "num_layers": len(self.layers),
      "num_experts": ne,
      "decode_steps": self._decode_steps,
      "prefill_steps": self._prefill_steps,
      "layers": layers_out,
    }
    tmp = fp.with_suffix(fp.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, fp)
    return fp

  def _initial_populate(self, initial_ram_buffers: dict[int, dict[str, memoryview]] | None = None) -> None:
    """Stream all experts from GGUF (or initial_ram_buffers) into bank_vram XOR bank_ram.

    Distributes initial VRAM slots evenly across all layers in each group so every layer
    starts warm from token 0, and reads sequentially by file offset with POSIX_FADV_DONTNEED
    to keep OS page cache near 0 MiB.
    """
    t0 = time.perf_counter()
    # 1. Assign every (cache_idx, expert_id) an exclusive initial slot (vram OR ram)
    vram_cursor = {b.group_id: 0 for b in self.banks}
    ram_cursor = {b.group_id: 0 for b in self.banks}
    assignments: dict[tuple[int, int], tuple[bool, int]] = {}  # (cache_idx, eid) -> (is_vram, slot)

    hot_layers = self._load_hot_profile_layers(self.config.hot_profile_path)
    self._loaded_hot_profile_layers = len(hot_layers)

    for bank in self.banks:
      g_layers = [self.layer_by_id[il] for il in bank.layer_ids]
      n_l = len(g_layers)
      base_v = bank.n_vram_slots // n_l
      extra_v = bank.n_vram_slots % n_l
      for li, cl in enumerate(g_layers):
        v_quota = base_v + (1 if li < extra_v else 0)
        prof = hot_layers.get(cl.layer_id)
        if prof is not None:
          raw_order, raw_scores, raw_hits = prof
          seen: set[int] = set()
          ordered_eids: list[int] = []
          for eid in raw_order:
            if isinstance(eid, int) and 0 <= eid < self.num_experts and eid not in seen:
              seen.add(eid)
              ordered_eids.append(eid)
          for eid in range(self.num_experts):
            if eid not in seen:
              ordered_eids.append(eid)
          # Seed gentle warm prior into policy scores so hot preloaded VRAM experts aren't evicted by token-1 noise
          max_s = max((float(x) for x in raw_scores), default=0.0) if raw_scores else 0.0
          if max_s > 0.0:
            sm_base = cl.cache_idx * self.num_experts
            for idx_p, eid in enumerate(raw_order):
              if not (isinstance(eid, int) and 0 <= eid < self.num_experts):
                continue
              s_val = float(raw_scores[idx_p]) if idx_p < len(raw_scores) else 0.0
              h_val = int(raw_hits[idx_p]) if idx_p < len(raw_hits) else 0
              if s_val > 0.0:
                init_s = (s_val / max_s) * 2.0
                self.policy.scores[sm_base + eid] = init_s
                if hasattr(self.policy, "slow_scores"):
                  self.policy.slow_scores[sm_base + eid] = init_s
              if h_val > 0:
                self.policy.hits[sm_base + eid] = min(h_val, max(self.policy.min_hits_evict, 1))
        else:
          ordered_eids = list(range(self.num_experts))

        for rank, eid in enumerate(ordered_eids):
          if rank < v_quota:
            v = vram_cursor[bank.group_id]
            vram_cursor[bank.group_id] = v + 1
            bank.vram_owner[v] = (cl.cache_idx, eid)
            self._vram_owner_flat[self._bank_vram_offsets[bank.group_id] + v] = cl.cache_idx * self.num_experts + eid
            self._set_exclusive_location(cl.cache_idx, eid, v, -1)
            assignments[(cl.cache_idx, eid)] = (True, v)
          else:
            r = ram_cursor[bank.group_id]
            ram_cursor[bank.group_id] = r + 1
            bank.ram_owner[r] = (cl.cache_idx, eid)
            self._set_exclusive_location(cl.cache_idx, eid, -1, r)
            assignments[(cl.cache_idx, eid)] = (False, r)
      assert vram_cursor[bank.group_id] == bank.n_vram_slots
      assert ram_cursor[bank.group_id] == bank.n_ram_data_slots
      bank.rebuild_heap(self.policy.scores, self.num_experts)

    # 2. Stream bytes sequentially per (filepath, base_offset) into bank_vram or bank_ram
    if initial_ram_buffers is not None:
      for cl in self.layers:
        bank = cl.bank
        layer_mvs = initial_ram_buffers[cl.layer_id]
        for pname in bank.proj_names:
          src_mv = layer_mvs[pname]
          vp = bank.vram_projs[pname]
          rp = bank.ram_projs.get(pname)
          eb = vp.expert_bytes
          for eid in range(self.num_experts):
            is_vram, slot = assignments[(cl.cache_idx, eid)]
            dst = vp if is_vram else rp
            assert dst is not None
            dst.host_mv[slot * eb : (slot + 1) * eb] = src_mv[eid * eb : (eid + 1) * eb]
    else:
      # Sort projection tensors by (filepath, base_offset) for sequential NVMe throughput
      stream_tasks: list[tuple[str, int, ExclusiveCachedLayer, str, ExpertFileSource]] = []
      for cl in self.layers:
        for pname, src in cl.file_sources.items():
          stream_tasks.append((src.filepath, src.base_offset, cl, pname, src))
      stream_tasks.sort(key=lambda item: (item[0], item[1]))

      for fp, base_off, cl, pname, src in stream_tasks:
        fd = self._fds[fp]
        bank = cl.bank
        vp = bank.vram_projs[pname]
        rp = bank.ram_projs.get(pname)
        eb = src.expert_bytes
        for eid in range(self.num_experts):
          is_vram, slot = assignments[(cl.cache_idx, eid)]
          dst = vp if is_vram else rp
          assert dst is not None
          src.read_expert_into(self._fds, eid, dst.host_addr, dst.host_mv, slot * eb)
        # Drop OS page cache immediately after each projection (~100-144 MiB)
        if not _is_exl3_qtype(src.ggml_type):
          _fadvise_dontneed(fd, base_off, eb * self.num_experts)

    _publish_vram_writes()
    self._init_load_s = time.perf_counter() - t0

  def verify_invariants(self) -> None:
    """Assert strict VRAM XOR RAM exclusivity across every layer, expert, and slot (even mid-flight!)."""
    ne = self.num_experts
    in_flight_spares: dict[int, set[int]] = {}
    for ps in self._pending_swaps:
      in_flight_spares.setdefault(ps.bank.group_id, set()).add(ps.r_spare)

    for bank in self.banks:
      seen_vram: set[tuple[int, int]] = set()
      for v, owner in enumerate(bank.vram_owner):
        assert owner is not None, f"bank {bank.group_id} vram slot {v} has None owner"
        assert owner not in seen_vram, f"duplicate vram owner {owner}"
        seen_vram.add(owner)
        flat = owner[0] * ne + owner[1]
        assert self._sm_vram_cpu[flat] == v and self._sm_ram_cpu[flat] == -1
        assert self._sm_vram_i32[flat] == v and self._sm_ram_i32[flat] == -1

      free_set = set(bank.free_ram_slots)
      assert len(free_set) == len(bank.free_ram_slots), f"bank {bank.group_id} duplicate free_ram_slots"
      flight_set = in_flight_spares.get(bank.group_id, set())
      assert free_set.isdisjoint(flight_set), f"bank {bank.group_id} spare slot both free and in-flight!"
      assert len(free_set) + len(flight_set) == bank.n_spare_ram_slots, (
        f"bank {bank.group_id} spare slot leak: free={len(free_set)} + flight={len(flight_set)} != {bank.n_spare_ram_slots}"
      )

      seen_ram: set[tuple[int, int]] = set()
      none_ram = 0
      for r, owner in enumerate(bank.ram_owner):
        if owner is None:
          assert (r in free_set) or (r in flight_set), f"bank {bank.group_id} ram slot {r} is None but neither free nor in-flight"
          none_ram += 1
          continue
        assert r not in free_set and r not in flight_set, f"bank {bank.group_id} owned ram slot {r} marked free/in-flight!"
        assert owner not in seen_ram, f"duplicate ram owner {owner}"
        assert owner not in seen_vram, f"expert {owner} present in BOTH vram and ram!"
        seen_ram.add(owner)
        flat = owner[0] * ne + owner[1]
        assert self._sm_ram_cpu[flat] == r and self._sm_vram_cpu[flat] == -1
        assert self._sm_ram_i32[flat] == r and self._sm_vram_i32[flat] == -1

      expected = len(bank.layer_ids) * ne
      assert none_ram == bank.n_spare_ram_slots, f"bank {bank.group_id} none_ram={none_ram} != {bank.n_spare_ram_slots}"
      assert len(seen_vram) + len(seen_ram) == expected, f"missing experts: {len(seen_vram)}+{len(seen_ram)} != {expected}"

    if self._n_sdma_slots > 0:
      in_flight_stg = {ps.stg_idx for ps in self._pending_swaps if ps.stg_idx is not None}
      free_stg = set(self._free_sdma_slots)
      assert len(free_stg) == len(self._free_sdma_slots), "duplicate free SDMA staging slots"
      assert free_stg.isdisjoint(in_flight_stg), "SDMA staging slot both free and in-flight!"
      assert len(free_stg) + len(in_flight_stg) == self._n_sdma_slots, (
        f"SDMA staging slot leak: free={len(free_stg)} + flight={len(in_flight_stg)} != {self._n_sdma_slots}"
      )

  def _get_cached_lut(self, qtype: int, dev: str) -> Tensor:
    key = (qtype, dev)
    t = self._iq_lut_cache.get(key)
    if t is None:
      t = Tensor(_iq_lut(qtype, dev)).contiguous().realize()
      self._iq_lut_cache[key] = t
    return t

  def _make_exclusive_feed_forward(self, cl: ExclusiveCachedLayer) -> Callable[[Tensor, Tensor | None], Tensor]:
    blk = cl.block
    bank = cl.bank
    vram_luts = (
      {p: self._get_cached_lut(vp.ggml_type, vp.device) for p, vp in bank.vram_projs.items() if not _is_exl3_qtype(vp.ggml_type)}
      if cl.vram_arch is not None
      else {}
    )
    ram_luts = (
      {p: self._get_cached_lut(rp.ggml_type, rp.device) for p, rp in bank.ram_projs.items() if not _is_exl3_qtype(rp.ggml_type)}
      if cl.ram_arch is not None
      else {}
    )

    def _run_exl3_decode_side(projs, sel_b, h_in, prb_in, pk_route, dev_is_apu: bool, out_fp16: bool) -> Tensor:
      from rdna3_exl3_kernels import exl3_moe_decode_layer
      _g, _u, _d = projs["gate"], projs["up"], projs["down"]
      k_val = _exl3_k_from_qtype(_g.ggml_type)
      if pk_route is None:
        pk = Tensor.stack(
          sel_b.cast(dtypes.int32).bitcast(dtypes.uint32),
          prb_in.float().bitcast(dtypes.uint32),
          dim=0,
        ).contiguous()
      else:
        pk = pk_route
      t_cur = int(pk.shape[2])
      if t_cur in (4, 5, 6, 7, 8):
        return exl3_moe_decode_layer(h_in, _g.tensor, _u.tensor, _d.tensor, pk, k_val, _g.n_slots, dev_is_apu=dev_is_apu, out_fp16=out_fp16)
      assert 1 <= t_cur < 4, f"unexpected EXL3 decode T={t_cur}"
      pad_t = 4 - t_cur
      h_pad = h_in.pad(((0, 0), (0, pad_t), (0, 0), (0, 0))) if h_in.ndim == 4 else h_in.pad(((0, 0), (0, pad_t), (0, 0)))
      sel_pad = pk[0].bitcast(dtypes.int32).pad(((0, 0), (0, pad_t), (0, 0)), value=-1).bitcast(dtypes.uint32)
      prb_pad = pk[1].pad(((0, 0), (0, pad_t), (0, 0)), value=0)
      pk_pad = Tensor.stack(sel_pad, prb_pad, dim=0).contiguous()
      return exl3_moe_decode_layer(h_pad, _g.tensor, _u.tensor, _d.tensor, pk_pad, k_val, _g.n_slots, dev_is_apu=dev_is_apu, out_fp16=out_fp16)[:, :t_cur, :]

    def _exclusive_feed_forward(x: Tensor, tokens: Tensor | None = None, *, return_parts: bool = False, sh_gl_pre: Tensor | None = None):
      all_vram = bank.is_all_vram
      h = (blk.ffn_routed_down(x) if blk.config.expert_latent_dim else x).unsqueeze(2)  # (B, T, 1, D)
      # RDNA3/RDNA4 zero-LDS wave32 fused MoE router (replaces 7 kernels / 3 barriers -> 1 kernel / 1 barrier!)
      if (
        int(os.environ.get("AMD_FUSED_MICROKERNELS", "1"))
        and isinstance(x.shape[1], int)
        and int(x.shape[1]) <= cl.max_prefill_chunk
        and cl.vram_arch in (11, 12)
        and cl.num_experts % 32 == 0
        and blk.config.expert_group_count <= 1
        and not hasattr(blk, "exp_probs_b")
        and not hasattr(blk, "ffn_gate_tid2eid")
        and (
          blk.config.expert_gating_func == ExpertGating.SOFTMAX_WEIGHT
          or (blk.config.expert_gating_func == ExpertGating.SOFTMAX and blk.config.norm_topk_prob)
        )
      ):
        from hcq_lab.amd_fused_microkernels import run_amd_moe_router_topk8
        B_cur, Tm, slots_cur = int(x.shape[0]), int(x.shape[1]), cl.k
        T = Tm
        is_decode = Tm == 1
        first_vram_proj = bank.vram_projs["gate_up"] if blk.config.expert_gate_up else bank.vram_projs["gate"]
        first_ram_proj = None if all_vram else (bank.ram_projs["gate_up"] if blk.config.expert_gate_up else bank.ram_projs["gate"])
        use_grouped_ram = False if all_vram else _can_grouped_bank_proj(first_ram_proj, B_cur, Tm, slots_cur, cl.num_experts, cl.ram_arch)
        use_grouped_vram = _can_grouped_bank_proj(first_vram_proj, B_cur, Tm, slots_cur, cl.num_experts, cl.vram_arch)
        if not use_grouped_ram and not use_grouped_vram:
          logits_raw = blk.ffn_gate_inp(x)
          log_t = cl.route_log_tensor if is_decode else cl.prefill_log_tensor
          rdev = bank.ram_device
          pack_rr = (not all_vram) and _RDNA3_PACK_RAM_ROUTE and (rdev != x.device)
          sel_gpu, sel_ram, probs, log_store = run_amd_moe_router_topk8(
            logits_raw, cl.slot_map_vram_tensor, cl.slot_map_ram_tensor,
            route_log_tensor=log_t, scale=float(blk.config.routed_scaling_factor), k=slots_cur,
            pack_ram_route=pack_rr,
          )
          h_f32 = (h if h.dtype == dtypes.float32 else h.float())
          _hu = h_f32.uop
          while _hu.op in (Ops.RESHAPE, Ops.AFTER): _hu = _hu.src[0]
          if _hu.op not in (Ops.BUFFER, Ops.ALLOC): h_f32 = h_f32.contiguous()
          _can_ram_t3_f16 = False
          if (not all_vram) and rdev != x.device and not blk.config.expert_gate_up and isinstance(T, int) and T in (4, 5, 6, 7, 8) and (_AMD_MOE_FP16_IN or _AMD_MOE_FP16_OUT):
            try:
              import rdna3_moe_kernels as _rk_chk
              _rg, _ru, _rd = bank.ram_projs["gate"], bank.ram_projs["up"], bank.ram_projs["down"]
              if _is_exl3_qtype(_rg.ggml_type):
                _can_ram_t3_f16 = True
              else:
                _ram_is_apu = bool(_rk_chk._is_apu_device(_rg.device))
                _can_ram_t3_f16 = bool(_rk_chk.can_fused_moe_t3(_rg.ggml_type, _ru.ggml_type, _rd.ggml_type, B_cur, T, slots_cur, _rg.out_features, _rg.in_features, cl.ram_arch, _rk_chk.is_standard_swiglu(blk.config), dev_is_apu=_ram_is_apu))
            except ImportError:
              _can_ram_t3_f16 = False
          _ram_f16_in = _can_ram_t3_f16 and _AMD_MOE_FP16_IN
          _ram_f16_out = _can_ram_t3_f16 and _AMD_MOE_FP16_OUT
          _pre_xh2_gpu = None
          if not all_vram:
            if rdev != x.device:
              if _ram_f16_in:
                import rdna3_moe_kernels as _rk_in
                _pre_xh2_gpu = _rk_in.prep_x_f16_tn(h_f32)
                h_r = _pre_xh2_gpu.to(rdev)
              else:
                h_r = h_f32.to(rdev)
              if pack_rr:
                rr_r = sel_ram.to(rdev)
                sel_r, probs_r = None, None
              else:
                rr_r = None
                sel_r, probs_r = sel_ram.to(rdev), probs.to(rdev)
            else:
              rr_r = None
              h_r, sel_r, probs_r = h_f32, sel_ram, probs
          def _run_side_fast(projs, sel_b, h_in, prb_in, arch_s, luts_s, pk_route=None, gu_in_f16=False, dn_out_f16=False, pre_xh2=None):
            if not blk.config.expert_gate_up:
              _g = projs["gate"]
              if _is_exl3_qtype(_g.ggml_type) and arch_s in (11, 12):
                import rdna3_moe_kernels as _rk
                _is_apu = bool(_rk._is_apu_device(_g.device))
                return _run_exl3_decode_side(projs, sel_b, h_in, prb_in, pk_route, _is_apu, out_fp16=dn_out_f16)
              try:
                import rdna3_moe_kernels as _rk
                _u, _d = projs["up"], projs["down"]
                _is_apu = bool(_rk._is_apu_device(_g.device))
                if _rk.can_fused_moe_t3(_g.ggml_type, _u.ggml_type, _d.ggml_type, B_cur, T, slots_cur, _g.out_features, _g.in_features, arch_s, _rk.is_standard_swiglu(blk.config), dev_is_apu=_is_apu):
                  return _rk.fused_moe_t3_layer(h_in, _g.tensor, _u.tensor, _d.tensor, sel_b, prb_in, _g.ggml_type, _d.ggml_type, _g.n_slots, lut_gu=luts_s.get("gate"), lut_dn=luts_s.get("down"), dev_is_apu=_is_apu, packed_route=pk_route, gu_in_fp16=gu_in_f16, dn_out_fp16=dn_out_f16, pre_xh2=pre_xh2)
              except ImportError:
                pass
            if pk_route is not None:
              sel_b, prb_in = pk_route[0].bitcast(dtypes.int32), pk_route[1].bitcast(dtypes.float32)
            if blk.config.expert_gate_up:
              g_out, u_out = _run_exclusive_bank_proj(projs["gate_up"], sel_b, h_in, arch_s, lut=luts_s.get("gate_up")).chunk(2, -1)
            else:
              g_out = _run_exclusive_bank_proj(projs["gate"], sel_b, h_in, arch_s, lut=luts_s.get("gate"))
              u_out = _run_exclusive_bank_proj(projs["up"], sel_b, h_in, arch_s, lut=luts_s.get("up"))
            act_s = _fast_gated_activation(g_out, u_out, blk.config)
            act_s = (act_s if act_s.dtype == dtypes.float32 else act_s.float()).contiguous()
            d_out = _run_exclusive_bank_proj(projs["down"], sel_b, act_s, arch_s, lut=luts_s.get("down"))
            return ((sel_b >= 0).unsqueeze(-1).where(d_out, 0.0) * prb_in.unsqueeze(-1)).sum(axis=-2)
          out_ram = None
          if not all_vram:
            out_ram = _run_side_fast(bank.ram_projs, sel_r, h_r, probs_r, cl.ram_arch, ram_luts, pk_route=rr_r, gu_in_f16=_ram_f16_in, dn_out_f16=_ram_f16_out)
            if rdev != x.device: out_ram = out_ram.to(x.device)
          # Order shexp strictly AFTER same-device router (sel_gpu) AND schedule shexp BEFORE out_gpu:
          # router + SIG still fire immediately, and keeping sel_gpu live across shexp_down prevents
          # memory_planner from aliasing shexp onto sel_gpu -> eliminates 40x WAR EXEC_BARRIER between moe_dn & shexp_down!
          sh_dep = sel_gpu.uop
          has_shexp = hasattr(blk, "ffn_gate_shexp") and not blk.config.expert_latent_dim
          if has_shexp:
            want_gl = return_parts and (all_vram or out_ram.ndim == x.ndim) and hasattr(blk, "ffn_gate_inp_shexp")
            if want_gl:
              sh_act, sh_gl = _fused_shexp_act(blk, x, sh_dep, want_gl=True)
            else:
              sh_act, sh_gl = _fused_shexp_act(blk, x, sh_dep), None
            shexp = blk.ffn_down_shexp(sh_act)
          out_gpu = _run_side_fast(bank.vram_projs, sel_gpu, h_f32, probs, cl.vram_arch, vram_luts, pre_xh2=_pre_xh2_gpu)
          if has_shexp:
            if return_parts and out_gpu.ndim == x.ndim and (all_vram or out_ram.ndim == x.ndim):
              if all_vram:
                return (out_gpu, shexp), sh_gl
              return (out_gpu, shexp, out_ram), sh_gl
            if hasattr(blk, "ffn_gate_inp_shexp"):
              shexp = shexp * (x * blk.ffn_gate_inp_shexp["weight"]).sum(axis=-1, keepdim=True).sigmoid()
            out_local = Tensor(out_gpu.uop.after(log_store)) + shexp
            out = out_local if all_vram else (out_local + out_ram)
            res = out.sum(0) if out.ndim == x.ndim + 1 else out
            return (res, None) if return_parts else res
          if return_parts and not blk.config.expert_latent_dim and out_gpu.ndim == x.ndim and (all_vram or out_ram.ndim == x.ndim):
            if all_vram:
              return out_gpu, None
            return (out_gpu, out_ram), None
          out_local = Tensor(out_gpu.uop.after(log_store))
          out = out_local if all_vram else (out_local + out_ram)
          res = out.sum(0) if out.ndim == x.ndim + 1 else out
          return (res, None) if return_parts else res

      # Optional RDNA3/RDNA4 zero-LDS wave32 fused grouped-prefill MoE router (EXCL_FUSED_PREFILL_ROUTER=1):
      # Replaces pairwise_topk + gather + softmax + pad + slot_map_vram/ram masks + prefill_log (~15-20 ops/layer)
      # with 1 single Wave32 kernel (0B LDS, 0B scratch, <=40 VGPRs) across all 40 layers!
      if (
        _EXCL_FUSED_PREFILL_ROUTER
        and int(x.shape[0]) == 1
        and cl.vram_arch in (11, 12)
        and cl.num_experts % 32 == 0
        and not blk.config.expert_gate_up
        and blk.config.expert_group_count <= 1
        and not hasattr(blk, "exp_probs_b")
        and not hasattr(blk, "ffn_gate_tid2eid")
        and (
          blk.config.expert_gating_func == ExpertGating.SOFTMAX_WEIGHT
          or (blk.config.expert_gating_func == ExpertGating.SOFTMAX and blk.config.norm_topk_prob)
        )
      ):
        T_fp = x.shape[1]
        is_sym_fp = not isinstance(T_fp, int)
        Tm_fp = int(x.max_shape[1]) if is_sym_fp else int(T_fp)
        _ram_grp_ok = True if all_vram else _can_grouped_bank_proj(bank.ram_projs["gate"], 1, Tm_fp, cl.k, cl.num_experts, cl.ram_arch)
        if Tm_fp > 1 and _ram_grp_ok and _can_grouped_bank_proj(bank.vram_projs["gate"], 1, Tm_fp, cl.k, cl.num_experts, cl.vram_arch):
          import rdna3_moe_kernels as _rk_fp
          if _rk_fp.RDNA3_WMMA_V3 and _rk_fp.is_standard_swiglu(blk.config):
            _vg, _vu, _vd = bank.vram_projs["gate"], bank.vram_projs["up"], bank.vram_projs["down"]
            if all_vram:
              _rg = _ru = _rd = None
              _exl3_fp = _is_exl3_qtype(_vg.ggml_type) and cl.vram_arch in (11, 12)
              _gguf_fp = _rk_fp.can_fused_wmma_prefill_layer(_vg.ggml_type, _vu.ggml_type, _vd.ggml_type, Tm_fp, cl.k, _vg.out_features, _vg.in_features, cl.num_experts, cl.vram_arch, True, _vg.device)
            else:
              _rg, _ru, _rd = bank.ram_projs["gate"], bank.ram_projs["up"], bank.ram_projs["down"]
              _exl3_fp = (
                _is_exl3_qtype(_rg.ggml_type) and _is_exl3_qtype(_vg.ggml_type)
                and cl.ram_arch in (11, 12) and cl.vram_arch in (11, 12)
              )
              _gguf_fp = (
                _rk_fp.can_fused_wmma_prefill_layer(_rg.ggml_type, _ru.ggml_type, _rd.ggml_type, Tm_fp, cl.k, _rg.out_features, _rg.in_features, cl.num_experts, cl.ram_arch, True, _rg.device)
                and _rk_fp.can_fused_wmma_prefill_layer(_vg.ggml_type, _vu.ggml_type, _vd.ggml_type, Tm_fp, cl.k, _vg.out_features, _vg.in_features, cl.num_experts, cl.vram_arch, True, _vg.device)
              )
            if _exl3_fp or _gguf_fp:
              from hcq_lab.amd_fused_microkernels import run_amd_moe_prefill_router_topk8
              logits_fp = blk.ffn_gate_inp(x)
              sel_local_gpu_pad, sel_local_ram_pad, probs_pad, log_store = run_amd_moe_prefill_router_topk8(
                logits_fp, cl.slot_map_vram_tensor, cl.slot_map_ram_tensor,
                prefill_log_tensor=cl.prefill_log_tensor, scale=float(blk.config.routed_scaling_factor), k=cl.k,
              )
              h_f16_pad = None
              if is_sym_fp and not blk.config.expert_latent_dim and x.dtype == dtypes.float16:
                try:
                  from hcq_lab.amd_fused_microkernels import unwrap_padded_tok_buf as _uwp_ex
                  _uw_h = _uwp_ex(x, Tm_fp, int(x.shape[-1]), want_f16=True)
                  if _uw_h is not None:
                    h_f16_pad = Tensor(_uw_h[0]).reshape(1, Tm_fp, 1, int(x.shape[-1]))
                except ImportError:
                  pass
              if h_f16_pad is None:
                h_pad = h.pad_to(h.max_shape) if is_sym_fp else h
                h_f16_pad = (h_pad if h_pad.dtype == dtypes.float16 else h_pad.half()).contiguous()
              from tinygrad import function as _tg_fn

              def _call_wmma_prefill_boxed(h_in_p, g_p, u_p, d_p, sel_p, smap_p, prb_p, luts_p):
                @_tg_fn(precompile=True, allow_implicit=True)
                def _wmma_side(_h, _sel, _prb):
                  if _is_exl3_qtype(g_p.ggml_type):
                    from exl3_model import exl3_moe_prefill_wmma_layer
                    return exl3_moe_prefill_wmma_layer(
                      _h, g_p.tensor, u_p.tensor, d_p.tensor,
                      _sel, smap_p, _prb,
                      _exl3_k_from_qtype(g_p.ggml_type), g_p.n_slots, cl.num_experts,
                      dev_is_apu=bool(_rk_fp._is_apu_device(g_p.device)),
                      m_tile=32,
                      out_fp16=(g_p.device != x.device and _EXCL_PREFILL_OUT_FP16),
                    )
                  return _rk_fp.fused_wmma_prefill_layer(
                    _h, g_p.tensor, u_p.tensor, d_p.tensor,
                    _sel, smap_p, _prb,
                    g_p.ggml_type, d_p.ggml_type, g_p.n_slots,
                    g_p.out_features, g_p.in_features, cl.num_experts,
                    lut_gu=luts_p.get("gate"), lut_dn=luts_p.get("down"),
                  )
                return _wmma_side(h_in_p, sel_p, prb_p)

              out_ram = None
              rdev = bank.ram_device
              if all_vram:
                sel_local_gpu_after = sel_local_gpu_pad
                sh_dep = sel_local_gpu_pad.uop
              elif rdev != x.device:
                h_r = h_f16_pad.to(rdev)
                sel_local_ram_r = sel_local_ram_pad.to(rdev)
                probs_r = probs_pad.to(rdev)
                out_ram_r = _call_wmma_prefill_boxed(
                  h_r, _rg, _ru, _rd, sel_local_ram_r, cl.slot_map_ram_rdev_tensor, probs_r, ram_luts,
                )
                if is_sym_fp:
                  out_ram_r = out_ram_r[:, :T_fp, :]
                if _EXCL_PREFILL_OUT_FP16:
                  out_ram = out_ram_r.half().to(x.device) if return_parts else out_ram_r.half().to(x.device).cast(dtypes.float32)
                else:
                  out_ram = out_ram_r.to(x.device)
                sel_local_gpu_after = Tensor(sel_local_gpu_pad.uop.after(h_r.uop, sel_local_ram_r.uop, probs_r.uop))
                sh_dep = sel_local_gpu_after.uop
              else:
                out_ram_r = _call_wmma_prefill_boxed(
                  h_f16_pad, _rg, _ru, _rd, sel_local_ram_pad, cl.slot_map_ram_tensor, probs_pad, ram_luts,
                )
                out_ram = out_ram_r[:, :T_fp, :] if is_sym_fp else out_ram_r
                sel_local_gpu_after = sel_local_gpu_pad
                sh_dep = sel_local_ram_pad.uop
              out_gpu = _call_wmma_prefill_boxed(
                h_f16_pad, _vg, _vu, _vd, sel_local_gpu_after, cl.slot_map_vram_tensor, probs_pad, vram_luts,
              )
              if is_sym_fp:
                out_gpu = out_gpu[:, :T_fp, :]
              if hasattr(blk, "ffn_gate_shexp") and not blk.config.expert_latent_dim:
                sh_act = _fused_shexp_act(blk, x, sh_dep)
                shexp = blk.ffn_down_shexp(sh_act)
                if return_parts and out_gpu.ndim == x.ndim and (all_vram or out_ram.ndim == x.ndim):
                  sh_gl = (
                    sh_gl_pre
                    if sh_gl_pre is not None
                    else ((x.float() * blk.ffn_gate_inp_shexp["weight"]).sum(axis=-1) if hasattr(blk, "ffn_gate_inp_shexp") else None)
                  )
                  out_gpu_dep = Tensor(out_gpu.uop.after(log_store))
                  if all_vram:
                    return (out_gpu_dep, shexp), sh_gl
                  return (out_gpu_dep, shexp, out_ram), sh_gl
                if hasattr(blk, "ffn_gate_inp_shexp"):
                  gl_use = sh_gl_pre.unsqueeze(-1) if sh_gl_pre is not None else (x.float() * blk.ffn_gate_inp_shexp["weight"]).sum(axis=-1, keepdim=True)
                  shexp = shexp * gl_use.sigmoid()
                out_local = Tensor(out_gpu.uop.after(log_store)) + shexp
                out = out_local if all_vram else (out_local + (out_ram.cast(dtypes.float32) if out_ram.dtype != dtypes.float32 else out_ram))
                if out.ndim == x.ndim + 1:
                  out = out.sum(0)
                return (out, None) if return_parts else out
              out_local = Tensor(out_gpu.uop.after(log_store))
              out = out_local if all_vram else (out_local + out_ram)
              if out.ndim == x.ndim + 1:
                out = out.sum(0)
              if blk.config.expert_latent_dim:
                out = blk.ffn_routed_up(blk.ffn_routed_norm(out))
              if hasattr(blk, "ffn_gate_shexp"):
                sh_act = _fused_shexp_act(blk, x)
                shexp = blk.ffn_down_shexp(sh_act)
                if hasattr(blk, "ffn_gate_inp_shexp"):
                  shexp = shexp * (x * blk.ffn_gate_inp_shexp["weight"]).sum(axis=-1, keepdim=True).sigmoid()
                out = out + shexp
              return (out, None) if return_parts else out

      # Materialize router logits ONCE (prevents TinyGrad from recomputing 2048->256 matmul 4x!)
      logits = blk.ffn_gate_inp(x).contiguous()
      bias = blk.exp_probs_b["bias"] if hasattr(blk, "exp_probs_b") else None
      gating, normalize_topk = blk.config.expert_gating_func, blk.config.norm_topk_prob
      if gating == ExpertGating.SOFTMAX and bias is None and normalize_topk:
        gating, normalize_topk = ExpertGating.SOFTMAX_WEIGHT, False
      if gating == ExpertGating.SOFTMAX_WEIGHT:
        scores = logits
      elif gating == ExpertGating.SOFTMAX:
        scores = logits.softmax(-1)
      elif gating == ExpertGating.SIGMOID:
        scores = logits.sigmoid()
      elif gating == ExpertGating.SQRT_SOFTPLUS:
        scores = logits.softplus().sqrt()

      route_scores = scores if bias is None else scores + bias
      if blk.config.expert_group_count > 1:
        groups = route_scores.unflatten(-1, (blk.config.expert_group_count, -1))
        gscore = groups.topk(1 if bias is None else 2)[0].sum(-1)
        keep = topk_mask(gscore, blk.config.expert_group_used)
        route_scores = keep.unsqueeze(-1).where(groups, -math.inf).flatten(-2)
      _, sel = pairwise_topk(route_scores, blk.config.num_experts_per_tok)
      if hasattr(blk, "ffn_gate_tid2eid"):
        sel = blk.ffn_gate_tid2eid["weight"][unwrap(tokens)]
      sel_i32 = sel.cast(dtypes.int32).contiguous()

      T = sel_i32.shape[1]
      is_decode = isinstance(T, int) and T == 1
      Tm = int(T) if isinstance(T, int) else int(sel_i32.max_shape[1])
      B_cur = int(sel_i32.shape[0])
      slots_cur = int(sel_i32.shape[2])
      first_vram_proj = bank.vram_projs["gate_up"] if blk.config.expert_gate_up else bank.vram_projs["gate"]
      first_ram_proj = None if all_vram else (bank.ram_projs["gate_up"] if blk.config.expert_gate_up else bank.ram_projs["gate"])
      use_grouped_ram = False if all_vram else _can_grouped_bank_proj(first_ram_proj, B_cur, Tm, slots_cur, cl.num_experts, cl.ram_arch)
      use_grouped_vram = _can_grouped_bank_proj(first_vram_proj, B_cur, Tm, slots_cur, cl.num_experts, cl.vram_arch)

      # Kick off cross-device copies to AMD:1 IMMEDIATELY before probs/log_store/bank_vram!
      # In grouped prefill with RDNA3_WMMA_V3, send h_r as fp16 (2x smaller PCIe copy + zero cast on AMD:1!).
      rdev = bank.ram_device
      _use_v3_fp16_ram = False
      _use_v3_fp16_vram = False
      if not blk.config.expert_gate_up and (use_grouped_ram or use_grouped_vram):
        try:
          import rdna3_moe_kernels as _rk_pp
          if _rk_pp.RDNA3_WMMA_V3 and _rk_pp.is_standard_swiglu(blk.config):
            if use_grouped_ram and not all_vram:
              _rg, _ru, _rd = bank.ram_projs["gate"], bank.ram_projs["up"], bank.ram_projs["down"]
              _use_v3_fp16_ram = (_is_exl3_qtype(_rg.ggml_type) and cl.ram_arch in (11, 12)) or _rk_pp.can_fused_wmma_prefill_layer(
                _rg.ggml_type, _ru.ggml_type, _rd.ggml_type, Tm, slots_cur,
                _rg.out_features, _rg.in_features, cl.num_experts, cl.ram_arch, True, _rg.device,
              )
            if use_grouped_vram:
              _vg, _vu, _vd = bank.vram_projs["gate"], bank.vram_projs["up"], bank.vram_projs["down"]
              _use_v3_fp16_vram = (_is_exl3_qtype(_vg.ggml_type) and cl.vram_arch in (11, 12)) or _rk_pp.can_fused_wmma_prefill_layer(
                _vg.ggml_type, _vu.ggml_type, _vd.ggml_type, Tm, slots_cur,
                _vg.out_features, _vg.in_features, cl.num_experts, cl.vram_arch, True, _vg.device,
              )
        except ImportError:
          pass
      if _use_v3_fp16_ram or _use_v3_fp16_vram:
        _h_src = h.pad_to(h.max_shape) if not isinstance(T, int) else h
        h_f16 = (_h_src if _h_src.dtype == dtypes.float16 else _h_src.half()).contiguous()
      else:
        h_f16 = None
      h_f32 = None if ((_use_v3_fp16_vram and (all_vram or (_use_v3_fp16_ram and rdev != x.device)))) else (h if h.dtype == dtypes.float32 else h.float()).contiguous()
      h_gpu = h_f16 if _use_v3_fp16_vram else h_f32
      if not all_vram:
        if rdev != x.device:
          h_r = (h_f16 if _use_v3_fp16_ram else h_f32).to(rdev)
          if use_grouped_ram:
            sel_i32_r = sel_i32.to(rdev)
          else:
            sel_ram = cl.slot_map_ram_tensor[sel_i32].contiguous()  # >=0 if in RAM, -1 if in VRAM
            sel_r = sel_ram.to(rdev)  # Already contiguous int32; no redundant E_2_3_4 on AMD:1!
        else:
          sel_ram = cl.slot_map_ram_tensor[sel_i32].contiguous()  # >=0 if in RAM, -1 if in VRAM

      probs = scores.gather(-1, sel_i32)
      if gating == ExpertGating.SOFTMAX_WEIGHT:
        probs = probs.softmax(-1)
      if normalize_topk:
        probs = probs / probs.sum(axis=-1, keepdim=True)
      probs = probs * blk.config.routed_scaling_factor

      # Record selected expert IDs into coherent host-visible log buffer (zero GPU sync).
      if is_decode:
        sel_log = sel_i32[0, 0]
        log_store = cl.route_log_tensor.uop.store(sel_log.uop)
      else:
        sel_pad = sel_i32 if isinstance(T, int) else sel_i32.pad_to(sel_i32.max_shape, value=-1)
        row0 = sel_pad[0]
        if Tm > cl.max_prefill_chunk:
          row0 = row0[: cl.max_prefill_chunk]
        elif Tm < cl.max_prefill_chunk:
          row0 = row0.pad(((0, cl.max_prefill_chunk - Tm), (0, 0)), value=-1)
        log_store = cl.prefill_log_tensor.uop.store(row0.uop)

      # Keep probs independent of uncached host log_store so probs_r -> AMD:1 NEVER waits on log_store!
      _p_src = probs.pad_to(probs.max_shape, value=0.0) if (_use_v3_fp16_ram and _use_v3_fp16_vram and not isinstance(T, int)) else probs
      probs = _p_src.float().contiguous()

      def _proj_side(projs, sel_bank_t, sel_local_t, slot_map_t, h_in, probs_in, arch_s, luts_s, use_grp):
        if not blk.config.expert_gate_up and _is_exl3_qtype(projs["gate"].ggml_type) and arch_s in (11, 12):
          import rdna3_moe_kernels as _rk
          _g, _u, _d = projs["gate"], projs["up"], projs["down"]
          _is_apu = bool(_rk._is_apu_device(_g.device))
          if use_grp:
            from exl3_model import exl3_moe_prefill_wmma_layer
            return exl3_moe_prefill_wmma_layer(
              h_in, _g.tensor, _u.tensor, _d.tensor,
              sel_local_t, slot_map_t, probs_in,
              _exl3_k_from_qtype(_g.ggml_type), _g.n_slots, cl.num_experts,
              dev_is_apu=_is_apu,
              m_tile=32,
              out_fp16=(_g.device != x.device and _EXCL_PREFILL_OUT_FP16),
            )
          return _run_exl3_decode_side(projs, sel_bank_t, h_in, probs_in, None, _is_apu, out_fp16=False)
        # RDNA3 Fused T=3 MoE (2.08x on RX 7600S: replaces gate+up+SwiGLU+down+reduce with 2 fused HIP kernels!)
        if not blk.config.expert_gate_up and not use_grp:
          try:
            import rdna3_moe_kernels as _rk
            _g, _u, _d = projs["gate"], projs["up"], projs["down"]
            _is_apu = bool(_rk._is_apu_device(_g.device))
            if _rk.can_fused_moe_t3(
              _g.ggml_type, _u.ggml_type, _d.ggml_type,
              B_cur, T, slots_cur, _g.out_features, _g.in_features,
              arch_s, _rk.is_standard_swiglu(blk.config), dev_is_apu=_is_apu,
            ):
              return _rk.fused_moe_t3_layer(
                h_in, _g.tensor, _u.tensor, _d.tensor, sel_bank_t, probs_in,
                _g.ggml_type, _d.ggml_type, _g.n_slots,
                lut_gu=luts_s.get("gate"), lut_dn=luts_s.get("down"), dev_is_apu=_is_apu,
              )
          except ImportError:
            pass
        # RDNA3 Fused WMMAv2 Prefill (ALL 4 Qwen4 quant combos on AMD:0 & AMD:1:
        # fused gate+up+SwiGLU->fp16 + fused down+atomicAdd -> nukes E_(p3*4096), d_out reduce, & IQ4_XS fallback!)
        if not blk.config.expert_gate_up and use_grp:
          try:
            import rdna3_moe_kernels as _rk
            _g, _u, _d = projs["gate"], projs["up"], projs["down"]
            if _rk.can_fused_wmma_prefill_layer(
              _g.ggml_type, _u.ggml_type, _d.ggml_type,
              Tm, slots_cur, _g.out_features, _g.in_features,
              cl.num_experts, arch_s, _rk.is_standard_swiglu(blk.config), _g.device,
            ):
              return _rk.fused_wmma_prefill_layer(
                h_in, _g.tensor, _u.tensor, _d.tensor,
                sel_local_t, slot_map_t, probs_in,
                _g.ggml_type, _d.ggml_type, _g.n_slots,
                _g.out_features, _g.in_features, cl.num_experts,
                lut_gu=luts_s.get("gate"), lut_dn=luts_s.get("down"),
              )
          except ImportError:
            pass
        rc: dict[int, tuple[UOp, UOp, UOp, UOp, UOp]] = {}
        qc: dict[tuple[int, int, int], tuple[UOp, UOp]] = {}
        def _run_one(key: str, inp: Tensor) -> Tensor:
          bp = projs[key]
          if use_grp and _can_grouped_bank_proj(bp, B_cur, Tm, slots_cur, cl.num_experts, arch_s):
            res = _run_exclusive_bank_proj_grouped(
              bp, sel_local_t, slot_map_t, inp, cl.num_experts, arch_s,
              lut=luts_s.get(key), route_cache=rc, quant_cache=qc,
            )
            if res is not None:
              return res
          return _run_exclusive_bank_proj(bp, sel_bank_t, inp, arch_s, lut=luts_s.get(key))
        if blk.config.expert_gate_up:
          g_out, u_out = _run_one("gate_up", h_in).chunk(2, -1)
        else:
          g_out = _run_one("gate", h_in)
          u_out = _run_one("up", h_in)
        act_s = _fast_gated_activation(g_out, u_out, blk.config)
        act_s = (act_s if act_s.dtype == dtypes.float32 else act_s.float()).contiguous()
        d_out = _run_one("down", act_s)
        return ((sel_bank_t >= 0).unsqueeze(-1).where(d_out, 0.0) * probs_in.unsqueeze(-1)).sum(axis=-2)

      # Path 2: bank_ram on AMD:1 (55-60 GB/s DDR5, runs 100% concurrently with AMD:0 bank_vram + shexp!)
      out_ram = None
      if not all_vram:
        if rdev != x.device:
          probs_r = probs.to(rdev)
          if use_grouped_ram:
            slot_map_ram_r = cl.slot_map_ram_rdev_tensor
            if _use_v3_fp16_ram:
              sel_r = slot_map_ram_r[sel_i32_r]
              sel_local_ram_r = (sel_r >= 0).where(sel_i32_r, -1)
            else:
              sel_r = slot_map_ram_r[sel_i32_r].contiguous()
              sel_local_ram_r = (sel_r >= 0).where(sel_i32_r, -1).contiguous()
          else:
            sel_local_ram_r = sel_r
            slot_map_ram_r = cl.slot_map_ram_rdev_tensor
          out_ram_r = _proj_side(
            bank.ram_projs, sel_r, sel_local_ram_r, slot_map_ram_r, h_r, probs_r, cl.ram_arch, ram_luts, use_grouped_ram
          )
          if _EXCL_PREFILL_OUT_FP16 and use_grouped_ram and not is_decode:
            out_ram = out_ram_r.half().to(x.device).cast(dtypes.float32)
          else:
            out_ram = out_ram_r.to(x.device)
        else:
          sel_local_ram = (sel_ram >= 0).where(sel_i32, -1).contiguous() if use_grouped_ram else sel_ram
          out_ram = _proj_side(
            bank.ram_projs, sel_ram, sel_local_ram, cl.slot_map_ram_tensor, h_f16 if _use_v3_fp16_ram else h_f32, probs, cl.ram_arch, ram_luts, use_grouped_ram
          )

      # Path 1: AMD:0 VRAM bank + shared expert (shexp)
      if (not all_vram) and rdev != x.device and use_grouped_ram:
        sel_i32_after_ram = Tensor(sel_i32.uop.after(h_r.uop, sel_i32_r.uop, probs_r.uop))
        if _use_v3_fp16_vram and use_grouped_vram:
          sel_gpu = cl.slot_map_vram_tensor[sel_i32_after_ram]
          sel_local_gpu = (sel_gpu >= 0).where(sel_i32_after_ram, -1)
        else:
          sel_gpu = cl.slot_map_vram_tensor[sel_i32_after_ram].contiguous()
          sel_local_gpu = (sel_gpu >= 0).where(sel_i32_after_ram, -1).contiguous() if use_grouped_vram else sel_gpu
        sh_dep = sel_i32_after_ram.uop
      else:
        sel_gpu = cl.slot_map_vram_tensor[sel_i32].contiguous()  # >=0 if in VRAM, -1 if in RAM
        sel_local_gpu = (sel_gpu >= 0).where(sel_i32, -1).contiguous() if use_grouped_vram else sel_gpu
        sh_dep = sel_gpu.uop if all_vram else ((sel_i32_r.uop if use_grouped_ram else sel_r.uop) if rdev != x.device else sel_ram.uop)
      out_gpu = _proj_side(
        bank.vram_projs, sel_gpu, sel_local_gpu, cl.slot_map_vram_tensor, h_gpu, probs, cl.vram_arch, vram_luts, use_grouped_vram
      )
      if hasattr(blk, "ffn_gate_shexp") and not blk.config.expert_latent_dim:
        sh_act = _fused_shexp_act(blk, x, sh_dep)
        shexp = blk.ffn_down_shexp(sh_act)
        if hasattr(blk, "ffn_gate_inp_shexp"):
          shexp = shexp * (x * blk.ffn_gate_inp_shexp["weight"]).sum(axis=-1, keepdim=True).sigmoid()
        out_local = Tensor(out_gpu.uop.after(log_store)) + shexp
        out = out_local if all_vram else (out_local + out_ram)
        if out.ndim == x.ndim + 1:
          out = out.sum(0)
        return (out, None) if return_parts else out

      out_local = Tensor(out_gpu.uop.after(log_store))
      out = out_local if all_vram else (out_local + out_ram)
      if out.ndim == x.ndim + 1:
        out = out.sum(0)
      if blk.config.expert_latent_dim:
        out = blk.ffn_routed_up(blk.ffn_routed_norm(out))
      if hasattr(blk, "ffn_gate_shexp"):
        sh_act = _fused_shexp_act(blk, x)
        shexp = blk.ffn_down_shexp(sh_act)
        if hasattr(blk, "ffn_gate_inp_shexp"):
          shexp = shexp * (x * blk.ffn_gate_inp_shexp["weight"]).sum(axis=-1, keepdim=True).sigmoid()
        out = out + shexp
      return (out, None) if return_parts else out

    return _exclusive_feed_forward

  def _ensure_py_heaps_synced(self) -> None:
    if not self._c_heap_dirty:
      return
    comb = self.policy.combined_scores_array() if hasattr(self.policy, "combined_scores_array") else self.policy.scores
    for bank in self.banks:
      excl = {v for gid, v in self._in_flight_vram_slots if gid == bank.group_id}
      bank.rebuild_heap(comb, self.num_experts, exclude_slots=excl)
    self._c_heap_dirty = False

  def _advance_clock(self, n_steps: int) -> None:
    if self.policy.advance_step(n_steps):
      if self._c_accel is not None:
        self._c_heap_dirty = True
      else:
        comb = self.policy.combined_scores_array() if hasattr(self.policy, "combined_scores_array") else self.policy.scores
        for bank in self.banks:
          excl = {v for gid, v in self._in_flight_vram_slots if gid == bank.group_id}
          bank.rebuild_heap(comb, self.num_experts, exclude_slots=excl)

  def _pop_coldest_vram_victim(self, bank: ExclusiveExpertBank, current_step: int) -> tuple[int, tuple[int, int], float] | None:
    deferred: list[tuple[float, int]] = []
    heap = bank._vram_min_heap
    cooldown = self.policy.cooldown_steps
    score_fn = self.policy.combined_scaled_score if hasattr(self.policy, "combined_scaled_score") else self.policy.scores.__getitem__
    ne = self.num_experts
    chosen: tuple[int, tuple[int, int], float] | None = None

    while heap:
      pushed_score, v_slot = heapq.heappop(heap)
      if (bank.group_id, v_slot) in self._in_flight_vram_slots:
        continue
      owner = bank.vram_owner[v_slot]
      if owner is None or owner in self._in_flight_experts:
        continue
      cur_score = score_fn(owner[0] * ne + owner[1])
      if cur_score > pushed_score * 1.03 + 1e-12 or cur_score < pushed_score:
        heapq.heappush(heap, (cur_score, v_slot))
        continue
      if current_step - bank.vram_promoted_step[v_slot] < cooldown:
        deferred.append((cur_score, v_slot))
        continue
      chosen = (v_slot, owner, cur_score)
      break

    for item in deferred:
      heapq.heappush(heap, item)
    return chosen

  def _bg_refill_spare_slot(self, bank: ExclusiveExpertBank, r_spare: int, cold_ci: int, cold_e: int) -> tuple[int, float]:
    """Background worker (runs on _io_pool while GPU executes next step): pread E_cold -> bank_ram[r_spare]."""
    t0 = time.perf_counter()
    cl_cold = self.layers[cold_ci]
    total_b = 0
    for pname in bank.proj_names:
      src = cl_cold.file_sources[pname]
      rp = bank.ram_projs[pname]
      eb = src.expert_bytes
      src.read_expert_into(self._fds, cold_e, rp.host_addr, rp.host_mv, r_spare * eb)
      if not _is_exl3_qtype(src.ggml_type):
        _fadvise_dontneed(self._fds[src.filepath], src.expert_offset(cold_e), eb)
      total_b += eb
    return total_b, (time.perf_counter() - t0) * 1000.0

  def _submit_async_swaps(
    self,
    swaps: list[tuple[ExclusiveExpertBank, int, int, int, int, int, int, float]],
  ) -> tuple[int, float]:
    """Phase A (non-blocking): reserve r_spare and start background eviction of E_cold.

    - evict_mode="sdma": queues 3 async SDMA copyouts bank_vram[v] -> staging[stg_idx] with ZERO GPU wait,
      recording AMD:0's hardware timeline target value (tl[1]).
    - evict_mode="nvme": submits GIL-free libc.pread of E_cold from GGUF -> bank_ram[r_spare] on _io_pool.
    Returns (submitted_count, submit_ms).
    """
    t0 = time.perf_counter()
    submitted = 0
    if self.config.evict_mode == "sdma":
      self._ensure_sdma_async_pool()
      for bank, hot_ci, hot_e, r_slot, cold_ci, cold_e, v_slot, hot_score in swaps:
        r_spare = bank.free_ram_slots.pop()
        stg_idx = self._free_sdma_slots.pop()
        stg_views: list[tuple[str, Buffer, int]] = []
        in_uops: list[UOp] = []
        for pidx, pname in enumerate(bank.proj_names):
          vp = bank.vram_projs[pname]
          eb = vp.expert_bytes
          sv, sv_uop = self._get_sdma_slot_view(stg_idx, pidx, eb)
          in_uops.append(sv_uop)
          in_uops.append(vp.slot_uop(v_slot))
          stg_views.append((pname, sv, eb))
        # Single pre-linked 3-proj HCQ SDMA submit (~37 us, zero re-link, zero Buffer._free() sync!)
        run_linear(self._get_sdma_linked(bank, stg_idx), input_uops=tuple(in_uops), update_stats=False, jit=True)
        fence = int(self._vram_timeline_u64[1]) if self._vram_timeline_u64 is not None else 0
        self._in_flight_experts.add((hot_ci, hot_e))
        self._in_flight_experts.add((cold_ci, cold_e))
        self._in_flight_vram_slots.add((bank.group_id, v_slot))
        ne_c = self.num_experts
        self._expert_in_flight_u8[hot_ci * ne_c + hot_e] = 1
        self._expert_in_flight_u8[cold_ci * ne_c + cold_e] = 1
        self._vram_in_flight_u8[self._bank_vram_offsets[bank.group_id] + v_slot] = 1
        self._pending_swaps.append(
          _PendingSwap(
            bank, hot_ci, hot_e, r_slot, cold_ci, cold_e, v_slot, r_spare, hot_score,
            stg_idx=stg_idx, stg_views=stg_views, sdma_fence=fence,
          )
        )
        submitted += 1
    else:
      for bank, hot_ci, hot_e, r_slot, cold_ci, cold_e, v_slot, hot_score in swaps:
        r_spare = bank.free_ram_slots.pop()
        self._in_flight_experts.add((hot_ci, hot_e))
        self._in_flight_experts.add((cold_ci, cold_e))
        self._in_flight_vram_slots.add((bank.group_id, v_slot))
        ne_c = self.num_experts
        self._expert_in_flight_u8[hot_ci * ne_c + hot_e] = 1
        self._expert_in_flight_u8[cold_ci * ne_c + cold_e] = 1
        self._vram_in_flight_u8[self._bank_vram_offsets[bank.group_id] + v_slot] = 1
        fut = self._io_pool.submit(self._bg_refill_spare_slot, bank, r_spare, cold_ci, cold_e)
        self._pending_swaps.append(
          _PendingSwap(bank, hot_ci, hot_e, r_slot, cold_ci, cold_e, v_slot, r_spare, hot_score, future=fut)
        )
        submitted += 1
    return submitted, (time.perf_counter() - t0) * 1000.0

  def _commit_ready_swaps(self, *, blocking: bool = False) -> tuple[int, int, int, float, float, float]:
    """Phase B: commit all pending swaps whose eviction copy is complete (or all if blocking=True).

    - Async SDMA: checks AMD:0 hardware timeline fence (tl[0] >= ps.sdma_fence) in ~1 ns — ZERO extra GPU sync
      because step t+1 already synced AMD:0! Then runs staging -> bank_ram[r_spare] + ReBAR bank_ram[r] -> bank_vram[v].
    - Async NVMe: checks ps.future.done() non-blocking, then runs ReBAR bank_ram[r] -> bank_vram[v].
    Returns (n_committed, bytes_promoted, bytes_evicted, promote_ms, evict_copy_or_wait_ms, bg_evict_ms).
    """
    if not self._pending_swaps:
      return 0, 0, 0, 0.0, 0.0, 0.0

    tl = self._vram_timeline_u64
    if blocking and any(ps.stg_idx is not None for ps in self._pending_swaps):
      t_sync0 = time.perf_counter()
      Device[self.vram_device].synchronize()
      sdma_sync_ms = (time.perf_counter() - t_sync0) * 1000.0
    else:
      sdma_sync_ms = 0.0

    cur_fence = int(tl[0]) if tl is not None else 0
    ready: list[_PendingSwap] = []
    still_pending: list[_PendingSwap] = []
    for ps in self._pending_swaps:
      if blocking:
        ready.append(ps)
      elif ps.future is not None:
        if ps.future.done():
          ready.append(ps)
        else:
          still_pending.append(ps)
      else:
        # Async SDMA: hardware fence passed (or CPU where copy_from is synchronous)
        if (tl is None) or (cur_fence >= ps.sdma_fence):
          ready.append(ps)
        else:
          still_pending.append(ps)

    if not ready:
      return 0, 0, 0, 0.0, sdma_sync_ms, 0.0

    self._pending_swaps = still_pending

    # 1. Finalize eviction of E_cold into bank_ram[r_spare]
    t_e0 = time.perf_counter()
    bytes_evicted = 0
    bg_evict_ms = 0.0
    has_sdma_copy = False
    c_lib = self._c_accel
    for ps in ready:
      if ps.future is not None:
        b_e, bg_ms = ps.future.result()
        bytes_evicted += b_e
        bg_evict_ms += bg_ms
      else:
        assert ps.stg_views is not None
        if ps.evict_copied:
          for _, _, eb in ps.stg_views:
            bytes_evicted += eb
          bg_evict_ms += ps.evict_cp_ms
        else:
          has_sdma_copy = True
          bank = ps.bank
          if self._c_use_memcpy and c_lib is not None and len(ps.stg_views) <= 128:
            cnt = 0
            for pname, sv, eb in ps.stg_views:
              rp = bank.ram_projs[pname]
              self._c_cp_dsts[cnt] = rp.host_addr + ps.r_spare * eb
              self._c_cp_srcs[cnt] = sv.host.addr
              self._c_cp_sizes[cnt] = eb
              bytes_evicted += eb
              cnt += 1
            c_lib.ctrl_batch_memcpy(
              self._c_cp_dsts.buffer_info()[0],
              self._c_cp_srcs.buffer_info()[0],
              self._c_cp_sizes.buffer_info()[0],
              cnt,
            )
          else:
            for pname, sv, eb in ps.stg_views:
              rp = bank.ram_projs[pname]
              ctypes.memmove(rp.host_addr + ps.r_spare * eb, sv.host.addr, eb)
              bytes_evicted += eb
    evict_ms = sdma_sync_ms + ((time.perf_counter() - t_e0) * 1000.0 if (blocking or has_sdma_copy) else 0.0)

    # 2. Promote E_hot: bank_ram[r_slot] -> bank_vram[v_slot] via ReBAR ctypes.memmove (~9.4 GB/s, ~0.14 ms/expert!)
    t_p0 = time.perf_counter()
    bytes_promoted = 0
    for ps in ready:
      bank = ps.bank
      for pname in bank.proj_names:
        rp = bank.ram_projs[pname]
        vp = bank.vram_projs[pname]
        eb = vp.expert_bytes
        ctypes.memmove(vp.host_addr + ps.v_slot * eb, rp.host_addr + ps.r_slot * eb, eb)
        bytes_promoted += eb
    _publish_vram_writes()
    promote_ms = (time.perf_counter() - t_p0) * 1000.0

    # 3. Atomically flip slot_map_vram & slot_map_ram + recycle r_slot & stg_idx!
    cur_step = self.policy.step_count
    ne_c = self.num_experts
    for ps in ready:
      bank = ps.bank
      bank.vram_owner[ps.v_slot] = (ps.hot_ci, ps.hot_e)
      bank.ram_owner[ps.r_spare] = (ps.cold_ci, ps.cold_e)
      bank.ram_owner[ps.r_slot] = None
      bank.free_ram_slots.append(ps.r_slot)
      if ps.stg_idx is not None:
        self._free_sdma_slots.append(ps.stg_idx)
      bank.vram_promoted_step[ps.v_slot] = cur_step
      v_flat_idx = self._bank_vram_offsets[bank.group_id] + ps.v_slot
      self._vram_owner_flat[v_flat_idx] = ps.hot_ci * ne_c + ps.hot_e
      self._vram_promoted_flat[v_flat_idx] = cur_step
      self._vram_in_flight_u8[v_flat_idx] = 0
      self._expert_in_flight_u8[ps.hot_ci * ne_c + ps.hot_e] = 0
      self._expert_in_flight_u8[ps.cold_ci * ne_c + ps.cold_e] = 0
      if c_lib is None:
        heapq.heappush(bank._vram_min_heap, (ps.hot_score, ps.v_slot))
      else:
        self._c_heap_dirty = True
      self._set_exclusive_location(ps.cold_ci, ps.cold_e, -1, ps.r_spare)
      self._set_exclusive_location(ps.hot_ci, ps.hot_e, ps.v_slot, -1)
      self._in_flight_experts.discard((ps.hot_ci, ps.hot_e))
      self._in_flight_experts.discard((ps.cold_ci, ps.cold_e))
      self._in_flight_vram_slots.discard((bank.group_id, ps.v_slot))
      bank.swaps += 1
    _publish_vram_writes()

    return len(ready), bytes_promoted, bytes_evicted, promote_ms, evict_ms, bg_evict_ms

  def flush_pending_swaps(self) -> int:
    """Block until all in-flight async steps & background swaps complete and commit them cleanly."""
    if self._active_step_fut is not None or self._active_step_state is not None:
      self.finish_step_async()
    n, bp, be, p_ms, w_ms, bg_ms = self._commit_ready_swaps(blocking=True)
    if n:
      self._total_swaps += n
      self._total_bytes_promoted += bp
      self._total_bytes_evicted += be
      self._total_promote_ms += p_ms
      self._total_evict_ms += w_ms
      self._total_bg_evict_ms += bg_ms
    return n

  def _execute_swaps(
    self,
    swaps: list[tuple[ExclusiveExpertBank, int, int, int, int, int, int, float]],
  ) -> tuple[int, int, float, float]:
    """Execute planned exclusive swaps: (bank, hot_ci, hot_e, r_slot, cold_ci, cold_e, v_slot, hot_score).

    Returns (bytes_promoted, bytes_evicted, promote_ms, evict_ms).
    """
    if not swaps:
      return 0, 0, 0.0, 0.0

    bytes_promoted = 0
    bytes_evicted = 0
    promote_ms = 0.0
    evict_ms = 0.0
    cur_step = self.policy.step_count

    if self.config.evict_mode == "nvme":
      # Phase A: Promote all E_hot from cacheable bank_ram[r] -> bank_vram[v] via ReBAR memcpy (~10 GB/s!)
      t_p0 = time.perf_counter()
      for bank, _, _, r_slot, _, _, v_slot, _ in swaps:
        for pname in bank.proj_names:
          rp = bank.ram_projs[pname]
          vp = bank.vram_projs[pname]
          eb = vp.expert_bytes
          ctypes.memmove(vp.host_addr + v_slot * eb, rp.host_addr + r_slot * eb, eb)
          bytes_promoted += eb
      _publish_vram_writes()
      promote_ms = (time.perf_counter() - t_p0) * 1000.0

      # Phase B: Parallel GIL-free libc.pread of E_cold from immutable GGUF -> bank_ram[r] + DONTNEED
      t_e0 = time.perf_counter()
      def _refill_one(item: tuple[ExclusiveExpertBank, int, int, int, int, int, int, float]) -> int:
        bank, _, _, r_slot, cold_ci, cold_e, _, _ = item
        cl_cold = self.layers[cold_ci]
        total_b = 0
        for pname in bank.proj_names:
          src = cl_cold.file_sources[pname]
          rp = bank.ram_projs[pname]
          eb = src.expert_bytes
          src.read_expert_into(self._fds, cold_e, rp.host_addr, rp.host_mv, r_slot * eb)
          if not _is_exl3_qtype(src.ggml_type):
            _fadvise_dontneed(self._fds[src.filepath], src.expert_offset(cold_e), eb)
          total_b += eb
        return total_b

      if len(swaps) == 1:
        bytes_evicted = _refill_one(swaps[0])
      else:
        bytes_evicted = sum(self._io_pool.map(_refill_one, swaps))
      evict_ms = (time.perf_counter() - t_e0) * 1000.0
    else:
      # evict_mode == "sdma": zero NVMe I/O!
      # For each swap: save E_hot from DDR5 -> SDMA VRAM->staging copyout of E_cold ->
      # copy E_cold staging->bank_ram[r] -> ReBAR write E_hot->bank_vram[v].
      self._ensure_sdma_staging()
      assert self._sdma_staging is not None
      for bank, _, _, r_slot, _, _, v_slot, _ in swaps:
        # 1. Save E_hot from cacheable DDR5 bank_ram[r] into CPU scratch via ctypes.memmove
        t_p0 = time.perf_counter()
        for pname in bank.proj_names:
          rp = bank.ram_projs[pname]
          eb = rp.expert_bytes
          ctypes.memmove(ctypes.addressof(self._sdma_tmp_hot[pname]), rp.host_addr + r_slot * eb, eb)
        promote_ms += (time.perf_counter() - t_p0) * 1000.0

        # 2. Pre-linked 3-projection SDMA copyout of E_cold: bank_vram[v] -> AMD:0 host staging -> bank_ram[r]
        t_e0 = time.perf_counter()
        stg_views: list[tuple[str, Buffer, int]] = []
        in_uops: list[UOp] = []
        for idx, pname in enumerate(bank.proj_names):
          vp = bank.vram_projs[pname]
          eb = vp.expert_bytes
          sv = self._sdma_staging[idx].view(eb, 0).ensure_allocated()
          in_uops.append(UOp.from_buffer(sv, dtypes.uint8))
          in_uops.append(vp.slot_uop(v_slot))
          stg_views.append((pname, sv, eb))
        run_linear(self._get_sdma_linked(bank, -1), input_uops=tuple(in_uops), update_stats=False, jit=True)
        Device[self.vram_device].synchronize()
        for pname, sv, eb in stg_views:
          rp = bank.ram_projs[pname]
          ctypes.memmove(rp.host_addr + r_slot * eb, sv.host.addr, eb)
          bytes_evicted += eb
        evict_ms += (time.perf_counter() - t_e0) * 1000.0

        # 3. ReBAR write E_hot from CPU scratch -> bank_vram[v] via ctypes.memmove (~7.3-10.7 GB/s!)
        t_p1 = time.perf_counter()
        for pname in bank.proj_names:
          vp = bank.vram_projs[pname]
          eb = vp.expert_bytes
          ctypes.memmove(vp.host_addr + v_slot * eb, ctypes.addressof(self._sdma_tmp_hot[pname]), eb)
          bytes_promoted += eb
        promote_ms += (time.perf_counter() - t_p1) * 1000.0
      _publish_vram_writes()

    # Phase C: Atomically flip slot_map_vram & slot_map_ram + ownership tables
    ne_c = self.num_experts
    c_lib = self._c_accel
    for bank, hot_ci, hot_e, r_slot, cold_ci, cold_e, v_slot, hot_score in swaps:
      bank.vram_owner[v_slot] = (hot_ci, hot_e)
      bank.ram_owner[r_slot] = (cold_ci, cold_e)
      bank.vram_promoted_step[v_slot] = cur_step
      v_flat_idx = self._bank_vram_offsets[bank.group_id] + v_slot
      self._vram_owner_flat[v_flat_idx] = hot_ci * ne_c + hot_e
      self._vram_promoted_flat[v_flat_idx] = cur_step
      if c_lib is None:
        heapq.heappush(bank._vram_min_heap, (hot_score, v_slot))
      else:
        self._c_heap_dirty = True
      self._set_exclusive_location(cold_ci, cold_e, -1, r_slot)
      self._set_exclusive_location(hot_ci, hot_e, v_slot, -1)
      bank.swaps += 1
    _publish_vram_writes()

    return bytes_promoted, bytes_evicted, promote_ms, evict_ms

  def _plan_swaps_c(
    self,
    miss_flats_addr: int,
    n_misses: int,
    max_swaps: int,
    *,
    ignore_hysteresis: bool = False,
    force_sync: bool = False,
    hysteresis_override: float | None = None,
  ) -> list[tuple[ExclusiveExpertBank, int, int, int, int, int, int, float]] | None:
    c_lib = self._c_accel
    n_banks = len(self.banks)
    if (not self._c_use_plan) or c_lib is None or n_banks > 16 or max_swaps > 64:
      return None
    if max_swaps <= 0 or n_misses <= 0:
      return []
    use_async = self._async_swaps and (not force_sync)
    use_async_sdma = use_async and (self.config.evict_mode == "sdma")
    avail_sdma = len(self._free_sdma_slots) if use_async_sdma else 10**9
    if avail_sdma <= 0:
      return []
    for b in self.banks:
      self._bank_avail_spares[b.group_id] = len(b.free_ram_slots) if use_async else 10**9

    policy = self.policy
    slow_scores = getattr(policy, "slow_scores", None)
    slow_w = getattr(policy, "slow_weight", 0.0)
    fast_w = getattr(policy, "fast_weight", 1.0) if slow_w > 0.0 else 1.0
    sw_ratio = (slow_w * getattr(policy, "slow_to_fast_ratio", 1.0)) if (slow_scores is not None and slow_w > 0.0) else 0.0
    hysteresis = 0.0 if ignore_hysteresis else (policy.hysteresis if hysteresis_override is None else hysteresis_override)
    min_evict = 0 if ignore_hysteresis else policy.min_hits_evict
    min_ema_thresh = 0.0 if ignore_hysteresis else (getattr(policy, "min_ema_admit", 0.0) * policy.scale)

    n_planned = c_lib.ctrl_plan_swaps(
      n_banks,
      self._bank_vram_offsets.buffer_info()[0],
      self._bank_expert_bytes.buffer_info()[0],
      self._bank_avail_spares.buffer_info()[0],
      self._layer_to_bank.buffer_info()[0],
      self.num_experts,
      self._vram_owner_flat.buffer_info()[0],
      self._vram_promoted_flat.buffer_info()[0],
      ctypes.addressof(self._vram_in_flight_c),
      ctypes.addressof(self._expert_in_flight_c),
      self._sm_vram_cpu.buffer_info()[0],
      policy.scores.buffer_info()[0],
      slow_scores.buffer_info()[0] if (slow_scores is not None and sw_ratio > 0.0) else 0,
      policy.hits.buffer_info()[0],
      fast_w,
      sw_ratio,
      policy.step_count,
      policy.cooldown_steps,
      min_evict,
      min_ema_thresh,
      hysteresis,
      1 if ignore_hysteresis else 0,
      max_swaps,
      avail_sdma,
      miss_flats_addr,
      n_misses,
      self._c_out_bg.buffer_info()[0],
      self._c_out_hf.buffer_info()[0],
      self._c_out_cf.buffer_info()[0],
      self._c_out_vs.buffer_info()[0],
      self._c_out_hs.buffer_info()[0],
    )
    if n_planned < 0:
      return None
    if n_planned == 0:
      return []
    ne = self.num_experts
    sm_ram_cpu = self._sm_ram_cpu
    planned: list[tuple[ExclusiveExpertBank, int, int, int, int, int, int, float]] = []
    for i in range(n_planned):
      b = self.banks[self._c_out_bg[i]]
      hf = self._c_out_hf[i]
      cf = self._c_out_cf[i]
      r_slot = sm_ram_cpu[hf]
      assert r_slot >= 0, f"exclusive invariant broken for ({hf // ne}, {hf % ne})"
      planned.append((b, hf // ne, hf % ne, r_slot, cf // ne, cf % ne, self._c_out_vs[i], self._c_out_hs[i]))
    return planned

  def _plan_swaps_only(
    self,
    misses_by_bank: dict[ExclusiveExpertBank, set[tuple[int, int]]] | array.array,
    max_swaps: int,
    *,
    ignore_hysteresis: bool = False,
    force_sync: bool = False,
    hysteresis_override: float | None = None,
  ) -> list[tuple[ExclusiveExpertBank, int, int, int, int, int, int, float]]:
    """Pure-CPU swap planner (C exact O(N_vram) fast path ~15 us, with exact Python fallback)."""
    if max_swaps <= 0:
      return []

    if isinstance(misses_by_bank, array.array):
      c_res = self._plan_swaps_c(
        misses_by_bank.buffer_info()[0],
        len(misses_by_bank),
        max_swaps,
        ignore_hysteresis=ignore_hysteresis,
        force_sync=force_sync,
        hysteresis_override=hysteresis_override,
      )
      if c_res is not None:
        return c_res
      # Convert flat misses back to misses_by_bank dict for Python fallback (e.g. max_swaps > 64)
      ne = self.num_experts
      rebuilt: dict[ExclusiveExpertBank, set[tuple[int, int]]] = {}
      for f in misses_by_bank:
        ci = f // ne
        rebuilt.setdefault(self.layers[ci].bank, set()).add((ci, f % ne))
      misses_by_bank = rebuilt
    elif self._c_use_plan and len(self.banks) <= 16 and max_swaps <= 64:
      ne = self.num_experts
      flat_arr = array.array("i", (ci * ne + e for pairs in misses_by_bank.values() for ci, e in pairs))
      c_res = self._plan_swaps_c(
        flat_arr.buffer_info()[0] if flat_arr else 0,
        len(flat_arr),
        max_swaps,
        ignore_hysteresis=ignore_hysteresis,
        force_sync=force_sync,
        hysteresis_override=hysteresis_override,
      )
      if c_res is not None:
        return c_res

    self._ensure_py_heaps_synced()

    use_async = self._async_swaps and (not force_sync)
    use_async_sdma = use_async and (self.config.evict_mode == "sdma")
    ne = self.num_experts
    fast_scores = self.policy.scores
    score_fn = self.policy.combined_scaled_score if hasattr(self.policy, "combined_scaled_score") else fast_scores.__getitem__
    hits = self.policy.hits
    cur_step = self.policy.step_count
    hysteresis = 0.0 if ignore_hysteresis else (self.policy.hysteresis if hysteresis_override is None else hysteresis_override)
    min_evict = 0 if ignore_hysteresis else self.policy.min_hits_evict
    min_ema_thresh = 0.0 if ignore_hysteresis else (getattr(self.policy, "min_ema_admit", 0.0) * self.policy.scale)

    # Peek each bank's coldest eligible victim score to rank swaps across banks by net DDR5 bytes saved!
    bank_vmin: dict[int, float] = {}
    bank_eb: dict[int, int] = {}
    for bank in misses_by_bank:
      eb = sum(vp.expert_bytes for vp in bank.vram_projs.values())
      bank_eb[bank.group_id] = eb
      v_peek = self._pop_coldest_vram_victim(bank, cur_step)
      if v_peek is not None:
        v_slot0, _, v_sc0 = v_peek
        heapq.heappush(bank._vram_min_heap, (v_sc0, v_slot0))
        bank_vmin[bank.group_id] = v_sc0

    candidates: list[tuple[float, float, ExclusiveExpertBank, int, int]] = []
    for bank, pairs in misses_by_bank.items():
      v_min = bank_vmin.get(bank.group_id)
      if v_min is None:
        continue
      eb = bank_eb[bank.group_id]
      for ci, eid in pairs:
        flat = ci * ne + eid
        if self._sm_vram_cpu[flat] >= 0 or (ci, eid) in self._in_flight_experts:
          continue
        if hits[flat] < min_evict:
          continue
        if min_ema_thresh > 0.0 and fast_scores[flat] < min_ema_thresh:
          continue
        cs = score_fn(flat)
        if not ignore_hysteresis and cs <= hysteresis * v_min:
          continue
        net_gain_bytes = (cs - v_min) * eb
        candidates.append((net_gain_bytes, cs, bank, ci, eid))
    if len(candidates) > max_swaps * 4:
      candidates = heapq.nlargest(max_swaps * 4, candidates, key=lambda t: t[0])
    else:
      candidates.sort(key=lambda t: t[0], reverse=True)

    rejected_banks: set[int] = set()
    avail_spares = {b.group_id: len(b.free_ram_slots) for b in self.banks} if use_async else {}
    avail_sdma = len(self._free_sdma_slots) if use_async_sdma else 10**9
    planned: list[tuple[ExclusiveExpertBank, int, int, int, int, int, int, float]] = []

    for _, cand_score, bank, hot_ci, hot_e in candidates:
      if len(planned) >= max_swaps or (use_async_sdma and avail_sdma <= 0):
        break
      flat = hot_ci * ne + hot_e
      if self._sm_vram_cpu[flat] >= 0 or (hot_ci, hot_e) in self._in_flight_experts:
        continue
      if bank.group_id in rejected_banks or hits[flat] < min_evict:
        continue
      if use_async and avail_spares[bank.group_id] <= 0:
        rejected_banks.add(bank.group_id)
        continue
      r_slot = self._sm_ram_cpu[flat]
      assert r_slot >= 0, f"exclusive invariant broken for ({hot_ci}, {hot_e})"
      victim = self._pop_coldest_vram_victim(bank, cur_step)
      if victim is None:
        rejected_banks.add(bank.group_id)
        continue
      v_slot, (cold_ci, cold_e), victim_score = victim
      if not ignore_hysteresis and cand_score <= hysteresis * victim_score:
        heapq.heappush(bank._vram_min_heap, (victim_score, v_slot))
        rejected_banks.add(bank.group_id)
        continue
      if use_async:
        avail_spares[bank.group_id] -= 1
        if use_async_sdma:
          avail_sdma -= 1
      planned.append((bank, hot_ci, hot_e, r_slot, cold_ci, cold_e, v_slot, cand_score))
    return planned

  def _plan_and_swap(
    self,
    misses_by_bank: dict[ExclusiveExpertBank, set[tuple[int, int]]],
    max_swaps: int,
    *,
    ignore_hysteresis: bool = False,
    force_sync: bool = False,
  ) -> tuple[int, int, int, int, float, float]:
    """Plan eligible swaps and either submit async Phase A or execute synchronously.

    Returns (committed_swaps, submitted_swaps, bytes_promoted, bytes_evicted, promote_ms, evict_ms).
    """
    planned = self._plan_swaps_only(misses_by_bank, max_swaps, ignore_hysteresis=ignore_hysteresis, force_sync=force_sync)
    if not planned:
      return 0, 0, 0, 0, 0.0, 0.0

    use_async = self._async_swaps and (not force_sync)
    if use_async:
      submitted, submit_ms = self._submit_async_swaps(planned)
      return 0, submitted, 0, 0, 0.0, submit_ms

    bytes_p, bytes_e, p_ms, e_ms = self._execute_swaps(planned)
    return len(planned), len(planned), bytes_p, bytes_e, p_ms, e_ms

  def _adaptive_swap_budget(
    self,
    *,
    is_prefill_mode: bool,
    force_swap: bool,
    step_counter: int,
  ) -> tuple[bool, int, float]:
    """Compute (should_swap, max_swaps, hysteresis) with warm-cache adaptive throttling."""
    base_hyst = self.policy.hysteresis
    if is_prefill_mode:
      return True, self.config.max_promotes_prefill, base_hyst
    base_max = self.config.max_promotes_per_step
    if force_swap or not self.config.adaptive_throttle or self._rolling_hit_rate is None:
      should = force_swap or (step_counter % max(self.config.update_interval, 1) == 0)
      return should, base_max, base_hyst

    hr = self._rolling_hit_rate
    if hr < 0.82:
      should = step_counter % max(self.config.update_interval, 1) == 0
      return should, base_max, base_hyst
    if hr < 0.88:
      should = step_counter % max(self.config.update_interval, 1) == 0
      return should, min(base_max, 2), base_hyst
    # Very warm (>= 88% rolling decode hit rate): at most 1 swap every 2 rounds with 2.0x hysteresis!
    interval = max(self.config.update_interval, 2)
    should = step_counter % interval == 0
    return should, min(base_max, 1), max(base_hyst, 2.0)

  def _run_bg_evict_cp(self, dsts: array.array, srcs: array.array, sizes: array.array, count: int) -> float:
    """GIL-free C AVX-512/AVX2 staging->bank_ram DDR5 copy (runs on _ctrl_pool concurrently with draft_all!)."""
    t0 = time.perf_counter()
    c_lib = self._c_accel
    assert c_lib is not None
    c_lib.ctrl_batch_memcpy(dsts.buffer_info()[0], srcs.buffer_info()[0], sizes.buffer_info()[0], count)
    return (time.perf_counter() - t0) * 1000.0

  def _step_cpu_phase(
    self,
    *,
    force_swap: bool = False,
    as_decode: bool = False,
  ) -> tuple[ExclusiveStepStats, dict[ExclusiveExpertBank, set[tuple[int, int]]] | array.array, bool, bool, int]:
    """Zero-VRAM-contention CPU route-log + EMA phase (~10 us in C with vmovntdqa, with Python fallback)."""
    t0 = time.perf_counter()
    if not self.layers:
      return ExclusiveStepStats(mode="idle"), {}, False, False, 0

    k = self.k
    ne = self.num_experts
    max_p = self.config.max_prefill_chunk
    has_prefill = self._prefill_log_i32[0] >= 0
    has_decode = self._route_log_i32[0] >= 0
    if not has_prefill and not has_decode:
      return ExclusiveStepStats(mode="idle", step_ms=(time.perf_counter() - t0) * 1000.0), {}, False, False, 0

    total_sel = 0
    total_hits = 0
    sm_vram_cpu = self._sm_vram_cpu
    policy = self.policy
    scores = policy.scores
    slow_scores = getattr(policy, "slow_scores", None)
    hits_arr = policy.hits
    inc = policy.scale
    inc_slow = getattr(policy, "scale_slow", 1.0) if (slow_scores is not None and getattr(policy, "slow_weight", 0.0) > 0.0) else 0.0
    c_lib = self._c_accel

    if self._c_use_ingest and c_lib is not None:
      n_layers = len(self.layers)
      max_misses = len(self._c_miss_flats)
      self._c_stamp_seq += 1
      if self._c_stamp_seq >= 0xFFFFFFFF:
        self._c_stamp_seq = 1
        ctypes.memset(self._c_miss_stamp.buffer_info()[0], 0, len(self._c_miss_stamp) * 4)
      cur_stamp = self._c_stamp_seq
      n_misses_acc = 0
      scores_addr = scores.buffer_info()[0]
      slow_addr = slow_scores.buffer_info()[0] if (slow_scores is not None and inc_slow > 0.0) else 0
      hits_addr = hits_arr.buffer_info()[0]
      smv_addr = sm_vram_cpu.buffer_info()[0]
      lsel_addr = self._c_layer_sel_cum.buffer_info()[0]
      lhits_addr = self._c_layer_hits_cum.buffer_info()[0]
      stamp_addr = self._c_miss_stamp.buffer_info()[0]
      mflats_addr = self._c_miss_flats.buffer_info()[0]
      rscr_addr = self._c_row_scratch.buffer_info()[0]
      p_nm = ctypes.byref(self._c_n_misses_out)
      p_ts = ctypes.byref(self._c_tsel_out)
      p_th = ctypes.byref(self._c_thits_out)

      if has_prefill:
        n_toks = c_lib.ctrl_ingest_routes(
          self._prefill_log_addr, self._prefill_log_addr, 1,
          n_layers, ne, k, max_p, inc, inc_slow,
          scores_addr, slow_addr, hits_addr, smv_addr,
          lsel_addr, lhits_addr, stamp_addr, cur_stamp,
          mflats_addr, n_misses_acc, max_misses, p_nm, p_ts, p_th, rscr_addr, self._c_use_nt_load,
        )
        n_misses_acc = self._c_n_misses_out.value
        total_sel += self._c_tsel_out.value
        total_hits += self._c_thits_out.value
        self._advance_clock(max(n_toks, 1))
        if as_decode and not has_decode:
          self._verify_rounds += 1
          self._decode_steps += max(n_toks, 1)
          self._decode_selections += total_sel
          self._decode_hits += total_hits
        else:
          self._prefill_steps += max(n_toks, 1)
        inc = policy.scale
        inc_slow = getattr(policy, "scale_slow", 1.0) if (slow_scores is not None and getattr(policy, "slow_weight", 0.0) > 0.0) else 0.0

      if has_decode:
        c_lib.ctrl_ingest_routes(
          self._route_log_addr, self._route_log_addr, 0,
          n_layers, ne, k, 1, inc, inc_slow,
          scores_addr, slow_addr, hits_addr, smv_addr,
          lsel_addr, lhits_addr, stamp_addr, cur_stamp,
          mflats_addr, n_misses_acc, max_misses, p_nm, p_ts, p_th, rscr_addr, self._c_use_nt_load,
        )
        n_misses_acc = self._c_n_misses_out.value
        d_sel = self._c_tsel_out.value
        d_hits = self._c_thits_out.value
        total_sel += d_sel
        total_hits += d_hits
        self._advance_clock(1)
        self._decode_steps += 1
        self._decode_selections += d_sel if not has_prefill else 0
        self._decode_hits += d_hits if not has_prefill else 0

      misses_payload: dict[ExclusiveExpertBank, set[tuple[int, int]]] | array.array = (
        self._c_miss_flats[:n_misses_acc] if n_misses_acc > 0 else array.array("i")
      )
    else:
      misses_by_bank: dict[ExclusiveExpertBank, set[tuple[int, int]]] = {}
      if has_prefill:
        p_view = self._prefill_log_i32
        n_toks = 0
        for t in range(max_p):
          if p_view[t * k] < 0:
            break
          n_toks += 1
        row_ints = n_toks * k
        if row_ints > 0:
          row_bytes = row_ints * 4
          stride_bytes = max_p * k * 4
          p_addr = self._prefill_log_addr
          s_addr = self._prefill_scratch_addr
          scratch = self._prefill_scratch
          n_layers = len(self.layers)
          for ci in range(n_layers):
            off_b = ci * stride_bytes
            ctypes.memmove(s_addr + ci * row_bytes, p_addr + off_b, row_bytes)
          ctypes.memset(p_addr, 0xFF, row_bytes)
          idx = 0
          for ci, cl in enumerate(self.layers):
            sm_base = ci * ne
            bank_misses = misses_by_bank.setdefault(cl.bank, set())
            l_sel = l_hits = 0
            end = idx + row_ints
            while idx < end:
              eid = scratch[idx]
              idx += 1
              if 0 <= eid < ne:
                flat = sm_base + eid
                scores[flat] += inc
                if inc_slow > 0.0:
                  slow_scores[flat] += inc_slow
                hits_arr[flat] += 1
                l_sel += 1
                if sm_vram_cpu[flat] >= 0:
                  l_hits += 1
                else:
                  bank_misses.add((ci, eid))
            cl.selections += l_sel
            cl.hits += l_hits
            total_sel += l_sel
            total_hits += l_hits
        self._advance_clock(max(n_toks, 1))
        if as_decode and not has_decode:
          self._verify_rounds += 1
          self._decode_steps += max(n_toks, 1)
          self._decode_selections += total_sel
          self._decode_hits += total_hits
        else:
          self._prefill_steps += max(n_toks, 1)

      if has_decode:
        n_layers = len(self.layers)
        total_bytes = n_layers * k * 4
        ctypes.memmove(self._route_scratch_addr, self._route_log_addr, total_bytes)
        ctypes.memset(self._route_log_addr, 0xFF, k * 4)
        scratch = self._route_scratch
        idx = 0
        for ci, cl in enumerate(self.layers):
          sm_base = ci * ne
          bank_misses = misses_by_bank.setdefault(cl.bank, set())
          l_sel = l_hits = 0
          end = idx + k
          while idx < end:
            eid = scratch[idx]
            idx += 1
            if 0 <= eid < ne:
              flat = sm_base + eid
              scores[flat] += inc
              if inc_slow > 0.0:
                slow_scores[flat] += inc_slow
              hits_arr[flat] += 1
              l_sel += 1
              if sm_vram_cpu[flat] >= 0:
                l_hits += 1
              else:
                bank_misses.add((ci, eid))
          cl.selections += l_sel
          cl.hits += l_hits
          total_sel += l_sel
          total_hits += l_hits
        self._advance_clock(1)
        self._decode_steps += 1
        self._decode_selections += total_sel if not has_prefill else 0
        self._decode_hits += total_hits if not has_prefill else 0
      misses_payload = misses_by_bank

    self._total_selections += total_sel
    self._total_hits += total_hits

    is_prefill_mode = has_prefill and not as_decode
    mode = "prefill+decode" if (has_prefill and has_decode) else ("prefill" if is_prefill_mode else "decode")
    step_counter = self._verify_rounds if (as_decode and has_prefill and not has_decode) else self._decode_steps

    # Update rolling decode hit-rate EMA for adaptive warm-cache throttling
    if not is_prefill_mode and total_sel > 0:
      cur_hr = total_hits / total_sel
      if self._rolling_hit_rate is None:
        self._rolling_hit_rate = cur_hr
      else:
        self._rolling_hit_rate = 0.85 * self._rolling_hit_rate + 0.15 * cur_hr

    step_ms = (time.perf_counter() - t0) * 1000.0
    self._total_step_ms += step_ms
    st = ExclusiveStepStats(
      mode=mode,
      selections=total_sel,
      hits=total_hits,
      misses=total_sel - total_hits,
      step_ms=step_ms,
    )
    return st, misses_payload, is_prefill_mode, force_swap, step_counter

  def _finalize_step(
    self,
    st: ExclusiveStepStats,
    misses_by_bank: dict[ExclusiveExpertBank, set[tuple[int, int]]] | array.array,
    is_prefill_mode: bool,
    force_swap: bool,
    step_counter: int,
    *,
    log_only: bool = False,
    skip_submit: bool = False,
  ) -> ExclusiveStepStats:
    """Main-thread Phase B commit + adaptive Phase A swap submit (runs when AMD:0 VRAM bus is 100% idle -> full 9.4 GB/s!)."""
    t0 = time.perf_counter()

    # 1. Phase B (non-blocking): commit any ready swaps at full uncontended 9.4 GB/s ReBAR speed!
    swaps, bytes_p, bytes_e, p_ms, e_ms, bg_e_ms = self._commit_ready_swaps(blocking=False)

    # 2. Phase A: plan & submit new swaps (or defer during intermediate prefill chunks when log_only=True!)
    misses_to_swap: dict[ExclusiveExpertBank, set[tuple[int, int]]] | array.array
    if isinstance(misses_by_bank, array.array):
      def_flats = self._deferred_prefill_miss_flats
      if log_only and is_prefill_mode:
        def_flats.update(misses_by_bank)
        misses_to_swap = array.array("i")
      elif is_prefill_mode and def_flats:
        def_flats.update(misses_by_bank)
        misses_to_swap = array.array("i", def_flats)
        def_flats.clear()
      else:
        misses_to_swap = misses_by_bank
    else:
      deferred: dict[ExclusiveExpertBank, set[tuple[int, int]]] = getattr(self, "_deferred_prefill_misses", None)
      if deferred is None:
        deferred = {}
        self._deferred_prefill_misses = deferred
      if log_only and is_prefill_mode:
        for b, mset in misses_by_bank.items():
          deferred.setdefault(b, set()).update(mset)
        misses_to_swap = {}
      elif is_prefill_mode and deferred:
        misses_to_swap = {b: set(mset) for b, mset in deferred.items()}
        for b, mset in misses_by_bank.items():
          misses_to_swap.setdefault(b, set()).update(mset)
        deferred.clear()
      else:
        misses_to_swap = misses_by_bank

    submitted = 0
    if (not skip_submit) and (not log_only) and st.mode != "idle" and len(misses_to_swap) > 0:
      should_swap, max_swaps, eff_hyst = self._adaptive_swap_budget(
        is_prefill_mode=is_prefill_mode, force_swap=force_swap, step_counter=step_counter
      )
      if should_swap and max_swaps > 0:
        planned = self._plan_swaps_only(misses_to_swap, max_swaps, hysteresis_override=eff_hyst)
        if planned:
          if self._async_swaps:
            s_sub, s_ems = self._submit_async_swaps(planned)
            submitted += s_sub
            e_ms += s_ems
            self._total_evict_submit_ms += s_ems
          else:
            s_bp, s_be, s_pms, s_ems = self._execute_swaps(planned)
            swaps += len(planned)
            submitted += len(planned)
            bytes_p += s_bp
            bytes_e += s_be
            p_ms += s_pms
            e_ms += s_ems

    fin_ms = (time.perf_counter() - t0) * 1000.0
    self._total_swaps += swaps
    self._total_bytes_promoted += bytes_p
    self._total_bytes_evicted += bytes_e
    self._total_promote_ms += p_ms
    self._total_evict_ms += e_ms
    self._total_bg_evict_ms += bg_e_ms
    if st.mode != "idle" or swaps > 0:
      self._total_step_ms += fin_ms

    st.swaps += swaps
    st.submitted_swaps += submitted
    st.pending_swaps = len(self._pending_swaps)
    st.bytes_promoted += bytes_p
    st.bytes_evicted += bytes_e
    st.promote_ms += p_ms
    st.evict_ms += e_ms
    st.bg_evict_ms += bg_e_ms
    st.step_ms += fin_ms
    return st

  def begin_step_async(self, *, force_swap: bool = False, as_decode: bool = False) -> Any:
    """Phase A (2c, right AFTER verify): ingest routes inline (~10 us) + submit async SDMA6/NVMe evictions now so they overlap 100% with rewind + commit + draft!"""
    if self.is_all_vram:
      return _ReadyFuture(ExclusiveStepStats(mode="all_vram"))
    if self._active_step_fut is not None or self._active_step_state is not None:
      self.finish_step_async()
    if self._c_use_ingest or self._async_swaps:
      step_res = self._step_cpu_phase(force_swap=force_swap, as_decode=as_decode)
      # Overlap pure DDR5->DDR5 staging->bank_ram copy for any already-fenced SDMA swaps behind draft_all (0% VRAM bus!)
      ready_cp: list[_PendingSwap] | None = None
      cp_fut: Future[float] | None = None
      if self._c_use_bg_cp and self._pending_swaps:
        tl = self._vram_timeline_u64
        cur_fence = int(tl[0]) if tl is not None else 0
        rcp = [
          ps for ps in self._pending_swaps
          if ps.stg_views is not None and not ps.evict_copied and ((tl is None) or (cur_fence >= ps.sdma_fence))
        ]
        if rcp:
          dsts = array.array("Q")
          srcs = array.array("Q")
          sizes = array.array("Q")
          for ps in rcp:
            bank = ps.bank
            assert ps.stg_views is not None
            for pname, sv, eb in ps.stg_views:
              rp = bank.ram_projs[pname]
              dsts.append(rp.host_addr + ps.r_spare * eb)
              srcs.append(sv.host.addr)
              sizes.append(eb)
          if dsts:
            ready_cp = rcp
            cp_fut = self._ctrl_pool.submit(self._run_bg_evict_cp, dsts, srcs, sizes, len(dsts))

      # Submit Phase A async evictions right AFTER verify (matching qwen4-rs Step 2c) so SDMA6 copyouts
      # finish during rewind + commit_context + draft, leaving AMD:0 COPY:0 100% IDLE before next verify!
      pre_submitted = False
      st, misses_payload, is_prefill_mode, f_swap, step_counter = step_res
      if self._async_swaps and not is_prefill_mode:
        pre_submitted = True
        if st.mode != "idle" and len(misses_payload) > 0:
          should_swap, max_swaps, eff_hyst = self._adaptive_swap_budget(
            is_prefill_mode=is_prefill_mode, force_swap=f_swap, step_counter=step_counter
          )
          if should_swap and max_swaps > 0:
            planned = self._plan_swaps_only(misses_payload, max_swaps, hysteresis_override=eff_hyst)
            if planned:
              s_sub, s_ems = self._submit_async_swaps(planned)
              self._total_evict_submit_ms += s_ems
              self._total_evict_ms += s_ems
              self._total_step_ms += s_ems
              st.submitted_swaps += s_sub
              st.evict_ms += s_ems
              st.step_ms += s_ems
        st.pending_swaps = len(self._pending_swaps)

      self._active_step_state = (step_res, ready_cp, cp_fut, pre_submitted)
      return _ReadyFuture(step_res[0])

    fut = self._ctrl_pool.submit(self._step_cpu_phase, force_swap=force_swap, as_decode=as_decode)
    self._active_step_fut = fut
    return fut

  def finish_step_async(self) -> ExclusiveStepStats | None:
    """Phase B (2a', right BEFORE verify): commit already-completed SDMA6/NVMe swaps via uncontended ReBAR + slot_map flip (ZERO new SDMA6 submits before verify!)."""
    if self.is_all_vram:
      return None
    if self._active_step_state is not None:
      step_res, ready_cp, cp_fut, pre_submitted = self._active_step_state
      self._active_step_state = None
      if cp_fut is not None and ready_cp:
        cp_ms = cp_fut.result()
        per_ms = cp_ms / len(ready_cp)
        for ps in ready_cp:
          ps.evict_copied = True
          ps.evict_cp_ms = per_ms
      st, misses_payload, is_prefill_mode, force_swap, step_counter = step_res
      return self._finalize_step(
        st, misses_payload, is_prefill_mode, force_swap, step_counter, skip_submit=pre_submitted
      )

    fut = self._active_step_fut
    if fut is not None:
      self._active_step_fut = None
      st, misses_by_bank, is_prefill_mode, force_swap, step_counter = fut.result()
      return self._finalize_step(st, misses_by_bank, is_prefill_mode, force_swap, step_counter)

    # Round 0 drain: commit any ready swaps left pending by final prefill chunk before first verify!
    if self._pending_swaps:
      t0 = time.perf_counter()
      swaps, bytes_p, bytes_e, p_ms, e_ms, bg_e_ms = self._commit_ready_swaps(blocking=False)
      if swaps > 0:
        fin_ms = (time.perf_counter() - t0) * 1000.0
        self._total_swaps += swaps
        self._total_bytes_promoted += bytes_p
        self._total_bytes_evicted += bytes_e
        self._total_promote_ms += p_ms
        self._total_evict_ms += e_ms
        self._total_bg_evict_ms += bg_e_ms
        self._total_step_ms += fin_ms
        return ExclusiveStepStats(
          mode="drain",
          swaps=swaps,
          pending_swaps=len(self._pending_swaps),
          bytes_promoted=bytes_p,
          bytes_evicted=bytes_e,
          promote_ms=p_ms,
          evict_ms=e_ms,
          bg_evict_ms=bg_e_ms,
          step_ms=fin_ms,
        )
    return None

  def step(self, force_swap: bool = False, *, as_decode: bool = False, log_only: bool = False) -> ExclusiveStepStats:
    """Drain GPU route logs (zero extra GPU sync), commit ready async swaps, and submit new swaps.

    Set `as_decode=True` for MTP speculative verify passes (T = K + 1 = 2..4) which write to
    `prefill_log` (because T > 1) but should be accounted under decode hit-rate telemetry and
    throttled to `max_promotes_per_step` (rather than `max_promotes_prefill`).
    Set `log_only=True` on intermediate multi-chunk prefill chunks to update EMA & aggregate
    candidate misses in ~0.1 ms without swapping; then call `log_only=False` on the final chunk
    to execute ONE globally optimal swap pass across the entire prompt.
    """
    if self.is_all_vram:
      return ExclusiveStepStats(mode="all_vram")
    if self._active_step_fut is not None or self._active_step_state is not None:
      self.finish_step_async()
    st, misses_by_bank, is_prefill_mode, f_swap, step_counter = self._step_cpu_phase(
      force_swap=force_swap, as_decode=as_decode
    )
    return self._finalize_step(st, misses_by_bank, is_prefill_mode, f_swap, step_counter, log_only=log_only)

  def resident_experts(self, layer_id: int) -> tuple[list[int], list[int]]:
    """Return (vram_expert_ids, ram_expert_ids) for a cached layer."""
    cl = self.layer_by_id[layer_id]
    base = cl.cache_idx * self.num_experts
    vram = [e for e in range(self.num_experts) if self._sm_vram_cpu[base + e] >= 0]
    ram = [e for e in range(self.num_experts) if self._sm_ram_cpu[base + e] >= 0]
    return vram, ram

  def force_swap_experts(self, routes: dict[int, list[int]], score_boost: float = 10.0, *, wait: bool = True) -> int:
    """Explicitly swap specific RAM-resident experts into VRAM (for tests/warmups).

    When wait=True (default), commits all requested swaps before returning (exercising async Phase A+B
    in batches of spare_ram_slots_per_bank when async mode is active). When wait=False, submits up to
    available spare slots and returns immediately while background refills run in flight.
    """
    if wait:
      self.flush_pending_swaps()
    else:
      self._commit_ready_swaps(blocking=False)

    self._advance_clock(max(self.policy.cooldown_steps + 1, 1))
    remaining_by_bank: dict[ExclusiveExpertBank, set[tuple[int, int]]] = {}
    for layer_id, eids in routes.items():
      cl = self.layer_by_id.get(layer_id)
      if cl is None:
        continue
      for eid in eids:
        flat = cl.cache_idx * self.num_experts + eid
        if 0 <= eid < self.num_experts and self._sm_vram_cpu[flat] < 0 and (cl.cache_idx, eid) not in self._in_flight_experts:
          self.policy.record_hit(cl.cache_idx, eid, weight=score_boost)
          self.policy.hits[flat] = max(self.policy.hits[flat], self.policy.min_hits_evict)
          remaining_by_bank.setdefault(cl.bank, set()).add((cl.cache_idx, eid))
    if not remaining_by_bank:
      return 0

    total_done = 0
    while True:
      total_req = sum(len(s) for s in remaining_by_bank.values())
      if total_req == 0:
        break
      s_com, s_sub, bytes_p, bytes_e, p_ms, e_ms = self._plan_and_swap(
        remaining_by_bank, total_req, ignore_hysteresis=True, force_sync=False
      )
      if s_com:
        self._total_swaps += s_com
        self._total_bytes_promoted += bytes_p
        self._total_bytes_evicted += bytes_e
        self._total_promote_ms += p_ms
        self._total_evict_ms += e_ms
        total_done += s_com
      if not wait:
        return s_sub
      if self._pending_swaps:
        total_done += self.flush_pending_swaps()
      for bank in list(remaining_by_bank):
        remaining_by_bank[bank] = {
          (ci, e) for (ci, e) in remaining_by_bank[bank] if self._sm_vram_cpu[ci * self.num_experts + e] < 0
        }
        if not remaining_by_bank[bank]:
          del remaining_by_bank[bank]
      if s_sub == 0:
        break
    return total_done

  def reset_stats(self) -> None:
    self._decode_steps = 0
    self._prefill_steps = 0
    self._total_selections = 0
    self._total_hits = 0
    self._decode_selections = 0
    self._decode_hits = 0
    self._total_swaps = 0
    self._total_bytes_promoted = 0
    self._total_bytes_evicted = 0
    self._total_promote_ms = 0.0
    self._total_evict_ms = 0.0
    self._total_evict_submit_ms = 0.0
    self._total_bg_evict_ms = 0.0
    self._total_step_ms = 0.0
    for ci, cl in enumerate(self.layers):
      cl.selections = 0
      cl.hits = 0
      self._c_layer_sel_cum[ci] = 0
      self._c_layer_hits_cum[ci] = 0
    for bank in self.banks:
      bank.swaps = 0

  def detach(self) -> None:
    if not self._attached:
      return
    for cl in self.layers:
      cl.block._feed_forward = cl.orig_feed_forward  # type: ignore[method-assign]
    self._attached = False

  def close(self) -> None:
    if self._closed:
      return
    self._closed = True
    try:
      self.flush_pending_swaps()
    except Exception:
      pass
    self.detach()
    self._ctrl_pool.shutdown(wait=True)
    self._io_pool.shutdown(wait=True)
    for fd in self._fds.values():
      try:
        os.close(fd)
      except OSError:
        pass
    self._fds.clear()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass

  def generate(self, tokens: list[int], chunk_size: int = 32, temperature: float = 0.0) -> Iterator[int]:
    """Drop-in generator wrapping model.generate() that calls cache.step() on prefill chunks and decode tokens."""
    model = self.model
    _chk_dev = model._packed_tok_embd[3] if hasattr(model, "_packed_tok_embd") else model.token_embd.weight.device
    if model.has_recurrent_block and not amd_custom_kernels_supported(_chk_dev):
      chunk_size = 1
    out: Tensor | None = None
    v_start_pos = UOp.variable("start_pos", 0, model.max_context - 1)
    v_toks = UOp.variable("toks", 1, chunk_size)
    t = Tensor.zeros(1, model.max_context, dtype=dtypes.int32).contiguous().realize()
    temp = Tensor([temperature], dtype=dtypes.float32).realize()
    start_pos = 0
    prompt_len = len(tokens)
    while start_pos < model.max_context:
      n_toks = min(chunk_size, prompt_len - start_pos) if start_pos < prompt_len else 1
      if start_pos < prompt_len:
        t[:, start_pos : start_pos + n_toks].assign(Tensor([tokens[start_pos : start_pos + n_toks]], dtype=dtypes.int32)).realize()
      for i in (model.config.ple.layers if model.config.ple else ()):
        model.blk[i].ple.write_rows(tokens, start_pos, n_toks, chunk_size)
      sp, nt = v_start_pos.bind(start_pos), v_toks.bind(n_toks)
      out = model(t[:, sp : sp + nt] if start_pos < prompt_len or out is None else out, (sp,), temp).realize()
      start_pos += n_toks
      if start_pos < len(tokens):
        Device[self.vram_device].synchronize()
        self.step()
        continue
      tokens.append(int(out.item()))
      model._cached_tokens = tokens[:-1]
      self.step()
      yield tokens[-1]

  def stats(self) -> dict[str, Any]:
    if self._c_use_ingest:
      for ci, cl in enumerate(self.layers):
        cl.selections = int(self._c_layer_sel_cum[ci])
        cl.hits = int(self._c_layer_hits_cum[ci])
    total_vram_slots = sum(b.n_vram_slots for b in self.banks)
    total_ram_slots = sum(b.n_ram_slots for b in self.banks)
    total_spare_slots = sum(b.n_spare_ram_slots for b in self.banks)
    total_vram_mb = sum(b.vram_total_bytes for b in self.banks) / (1024 * 1024)
    total_ram_mb = sum(b.ram_total_bytes for b in self.banks) / (1024 * 1024)
    ram_by_dev: dict[str, float] = {}
    for b in self.banks:
      ram_by_dev[b.ram_device] = ram_by_dev.get(b.ram_device, 0.0) + b.ram_total_bytes / (1024 * 1024)
    prom_gb_s = (self._total_bytes_promoted / 1e9) / (self._total_promote_ms / 1000.0) if self._total_promote_ms > 0 else 0.0
    evict_gb_s = (self._total_bytes_evicted / 1e9) / (self._total_evict_ms / 1000.0) if self._total_evict_ms > 0 else 0.0
    bg_evict_gb_s = (self._total_bytes_evicted / 1e9) / (self._total_bg_evict_ms / 1000.0) if self._total_bg_evict_ms > 0 else 0.0
    return {
      "cached_layers": len(self.layers),
      "banks": len(self.banks),
      "vram_slots": total_vram_slots,
      "ram_slots": total_ram_slots,
      "spare_ram_slots": total_spare_slots,
      "vram_mb": total_vram_mb,
      "ram_mb": total_ram_mb,
      "ram_by_dev_mb": ram_by_dev,
      "evict_mode": self.config.evict_mode,
      "async_swaps": self._async_swaps,
      "pending_swaps": len(self._pending_swaps),
      "init_load_s": self._init_load_s,
      "decode_steps": self._decode_steps,
      "prefill_steps": self._prefill_steps,
      "hit_rate": (self._total_hits / self._total_selections) if self._total_selections else 0.0,
      "decode_hit_rate": (self._decode_hits / self._decode_selections) if self._decode_selections else 0.0,
      "swaps": self._total_swaps,
      "bytes_promoted_mb": self._total_bytes_promoted / (1024 * 1024),
      "bytes_evicted_mb": self._total_bytes_evicted / (1024 * 1024),
      "promote_ms": self._total_promote_ms,
      "evict_ms": self._total_evict_ms,
      "evict_submit_ms": self._total_evict_submit_ms,
      "bg_evict_ms": self._total_bg_evict_ms,
      "step_ms": self._total_step_ms,
      "promote_gb_s": prom_gb_s,
      "evict_gb_s": evict_gb_s,
      "bg_evict_gb_s": bg_evict_gb_s,
      "per_bank": [
        {
          "group_id": b.group_id,
          "layers": len(b.layer_ids),
          "layer_range": f"{min(b.layer_ids)}..{max(b.layer_ids)}" if b.layer_ids else "",
          "vram_slots": b.n_vram_slots,
          "ram_slots": b.n_ram_slots,
          "spare_ram_slots": b.n_spare_ram_slots,
          "ram_device": b.ram_device,
          "vram_mb": b.vram_total_bytes / (1024 * 1024),
          "ram_mb": b.ram_total_bytes / (1024 * 1024),
          "expert_mb": b.expert_total_bytes / (1024 * 1024),
          "swaps": b.swaps,
        }
        for b in self.banks
      ],
    }

  def summary(self) -> str:
    s = self.stats()
    ram_devs = ", ".join(f"{d}={mb:.0f} MiB" for d, mb in sorted(s["ram_by_dev_mb"].items()))
    mode_tag = f"{s['evict_mode']}(async)" if s["async_swaps"] else f"{s['evict_mode']}(sync)"
    if s["async_swaps"] and s["evict_mode"] == "nvme":
      evict_str = (
        f"evict_sync={s['evict_ms']:.1f} ms "
        f"(bg_io={s['bytes_evicted_mb']:.1f} MiB in {s['bg_evict_ms']:.1f} ms, {s['bg_evict_gb_s']:.2f} GB/s, pending={s['pending_swaps']})"
      )
    elif s["async_swaps"] and s["evict_mode"] == "sdma":
      copy_ms = max(0.0, s["evict_ms"] - s["evict_submit_ms"])
      bg_part = f", bg_cp={s['bg_evict_ms']:.1f}ms" if s["bg_evict_ms"] > 0.0 else ""
      evict_str = (
        f"evict_async={s['bytes_evicted_mb']:.1f} MiB in {s['evict_ms']:.1f} ms "
        f"(sub={s['evict_submit_ms']:.1f}ms, cp={copy_ms:.1f}ms{bg_part}, {s['evict_gb_s']:.2f} GB/s, pending={s['pending_swaps']})"
      )
    else:
      evict_str = f"evict={s['bytes_evicted_mb']:.1f} MiB in {s['evict_ms']:.1f} ms ({s['evict_gb_s']:.2f} GB/s)"
    lines = [
      f"ExclusiveMoECache (VRAM XOR RAM): {s['cached_layers']}L across {s['banks']} banks | "
      f"VRAM={s['vram_slots']} slots ({s['vram_mb']:.1f} MiB) | RAM={s['ram_slots']} slots (+{s['spare_ram_slots']} spare, {s['ram_mb']:.1f} MiB: {ram_devs}) | "
      f"evict_mode={mode_tag} | init_stream={s['init_load_s']:.2f}s",
      f"  hit_rate={s['hit_rate']*100:.1f}% (decode={s['decode_hit_rate']*100:.1f}% over {s['decode_steps']} tok) | "
      f"swaps={s['swaps']} | promote={s['bytes_promoted_mb']:.1f} MiB in {s['promote_ms']:.1f} ms ({s['promote_gb_s']:.2f} GB/s) | "
      f"{evict_str} | ctrl_total={s['step_ms']:.1f} ms",
    ]
    for b in s["per_bank"]:
      lines.append(
        f"  bank[{b['group_id']}] blk.{b['layer_range']} ({b['layers']}L): "
        f"VRAM={b['vram_slots']} ({b['vram_mb']:.1f} MiB) | RAM@{b['ram_device']}={b['ram_slots']} (+{b['spare_ram_slots']}sp, {b['ram_mb']:.1f} MiB) | "
        f"{b['expert_mb']:.3f} MiB/exp | swaps={b['swaps']}"
      )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def realize_lazy_fp16_linears(root: Any, *, verbose: bool = True) -> tuple[int, int]:
  """Convert lazy F32/BF16 -> float16 Linear weights into contiguous real float16 buffers.

  `Transformer.from_gguf` applies `.cast('float16')` lazily (`realize=False`), leaving `w.uop.op is Ops.CAST`,
  which causes `Linear._custom_dense` to bail out and skip `amd_gemv_f16_f32.uir`!
  For Qwen4 this hits `blk.1.ple.{key,value}` (33.6+8.4 MB BF16 -> 1.41ms!), `40x ffn_gate_inp` (84 MB F32 -> 1.42ms!),
  `20x indexer.{q,k}_proj`, and `blk.40` (MTP). Realizing only unquantized (`find_packed is None`) native
  F32/BF16->F16 Linear weights is 100% bit-identical to the lazy cast, unlocks `linear_f16_gemv` (~220+ GB/s),
  and immediately frees ~41 MiB of F32 VRAM!
  """
  visited: set[int] = set()
  linears: list[Linear] = []

  def _walk(obj: Any) -> None:
    oid = id(obj)
    if oid in visited or obj is None or isinstance(obj, (int, float, str, bytes, bool, Tensor, Buffer, UOp)):
      return
    visited.add(oid)
    if isinstance(obj, Linear):
      linears.append(obj)
      return
    if isinstance(obj, (list, tuple, set)):
      for item in obj:
        _walk(item)
    elif isinstance(obj, dict):
      for v in obj.values():
        _walk(v)
    elif hasattr(obj, "__dict__"):
      for k, v in obj.__dict__.items():
        if k.startswith("_model"):
          continue
        _walk(v)

  _walk(root)
  converted = 0
  freed_bytes = 0
  touched_devs: set[str] = set()

  for m in linears:
    if m.ggml_type is not None or m.packed is not None:
      continue
    w = getattr(m, "weight", None)
    if not isinstance(w, Tensor) or w.dtype != dtypes.float16 or w.ndim != 2:
      continue
    if w.uop.op is not Ops.CAST:
      continue
    src0 = w.uop.src[0]
    if src0.dtype not in (dtypes.float32, dtypes.bfloat16) or src0.contiguous_view() is None:
      continue
    # Critical guard: NEVER dequantize packed Q8_0 / Q6_K / IQ* Linear weights!
    if find_packed(w, m.in_features) is not None:
      continue
    src_bytes = int(w.numel()) * src0.dtype.itemsize
    dst_bytes = int(w.numel()) * dtypes.float16.itemsize
    dev = w.device
    m.weight = w.contiguous().realize()
    if isinstance(dev, str):
      touched_devs.add(Device.canonicalize(dev))
    converted += 1
    freed_bytes += max(0, src_bytes - dst_bytes)

  for d in touched_devs:
    Device[d].allocator.free_cache()

  if verbose and converted > 0:
    print(
      f"Realized {converted} lazy F32/BF16->F16 Linear weights to contiguous fp16 "
      f"(freed {freed_bytes / (1024 * 1024):.1f} MiB VRAM -> unlocks amd_gemv_f16_f32)",
      flush=True,
    )
  return converted, freed_bytes


# Direct Zero-Spike GGUF Loader (never allocates monolithic 13.2 GiB experts!)
# ---------------------------------------------------------------------------

_EXP_WEIGHT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")


class _PaddedOutLinear(Linear):
  """Drop-in Linear subclass padding out_features to a multiple of 16 so rdna3_gemm_f16 WMMA fires in prefill."""

  def __init__(self, orig: Linear, orig_out: int, padded_out: int, padded_packed: Tensor | None, padded_weight: Tensor):
    super().__init__(orig.in_features, padded_out, bias=False, groups=orig.groups)
    self._orig_out_features = orig_out
    self.ggml_type = orig.ggml_type
    self.packed = padded_packed
    self.shard_axis = orig.shard_axis
    self.scale = orig.scale
    self.weight_scale_inv = orig.weight_scale_inv
    self.weight_block_size = orig.weight_block_size
    self.use_custom_quant = orig.use_custom_quant
    self.weight = padded_weight

  def __call__(self, x: Tensor) -> Tensor:
    return super().__call__(x)[..., : self._orig_out_features]


def pad_hc_down_inject_for_wmma(model_or_block: Any, *, align: int = 16, verbose: bool = True) -> tuple[int, float]:
  """Pad quantized hc_*_down_inject weights (260 -> 272) with zero rows so rdna3_gemm_f16 WMMA fires in prefill!

  Without this, 260 % 16 != 0 forces all 80 hc_*_down_inject Q8_0 linears (172.8 MiB) off rdna3_gemm_f16
  into scalar arch=0 linear_quant GEMV (reading 231.8 GB per 256-tok chunk!). Padding +12 zero rows adds
  only +7.97 MiB total VRAM and is 100% bit-exact (zero bytes in Q8_0/Q4_K decode to 0.0, output sliced to :260).
  """
  blocks = list(model_or_block.blk) if hasattr(model_or_block, "blk") else [model_or_block]
  n_padded = 0
  extra_bytes = 0
  for blk in blocks:
    for hc_attr in ("hc_attn", "hc_ffn"):
      hc = getattr(blk, hc_attr, None)
      if hc is None or not hasattr(hc, "down_inject"):
        continue
      lin = hc.down_inject
      if isinstance(lin, _PaddedOutLinear) or not isinstance(lin, Linear):
        continue
      if lin.groups != 1 or lin.bias is not None:
        continue
      orig_out = int(lin.out_features)
      pad_rows = (-orig_out) % align
      if pad_rows == 0:
        continue
      if lin.ggml_type is None:
        lin.set_quantized(lin.weight)
      if lin.ggml_type not in _QUANT_TYPES or lin.packed is None or lin.shard_axis is not None:
        continue
      raw_bytes = int(lin.packed.numel())
      if raw_bytes % orig_out != 0:
        continue
      row_bytes = raw_bytes // orig_out
      pad_b = pad_rows * row_bytes
      padded_out = orig_out + pad_rows
      padded_packed = lin.packed.pad(((0, pad_b),), value=0).contiguous().realize()
      padded_weight = ggml_data_to_tensor(padded_packed, padded_out * lin.in_features, lin.ggml_type).reshape(
        padded_out, lin.in_features
      )
      hc.down_inject = _PaddedOutLinear(lin, orig_out, padded_out, padded_packed, padded_weight)
      n_padded += 1
      extra_bytes += pad_b
  extra_mb = extra_bytes / 1048576.0
  if verbose and n_padded > 0:
    print(f"[ExclMoE] Padded {n_padded} hc_*_down_inject Linears to mult-{align} for rdna3_gemm_f16 WMMA (+{extra_mb:.2f} MiB)", flush=True)
  return n_padded, extra_mb


def load_exclusive_model(
  gguf_path: str | Path,
  max_context: int = 4096,
  config: ExclusiveCacheConfig | None = None,
  embed_device: str | tuple[str, bool] = "CPU",
  hot_profile_path: str | Path | None = None,
) -> tuple[Transformer, dict[str, Any], ExclusiveMoECache]:
  """Load a GGUF MoE model directly into Exclusive (VRAM XOR RAM) banks with zero RAM spike.

  Dense weights, routers, norms, attention/SSM, shared experts (`shexp`), and `output.weight`
  are loaded onto `config.vram_device` VRAM; `token_embd.weight` onto `embed_device`; and all
  40 layers' routed expert weights are streamed straight from disk into `bank_vram` XOR `bank_ram`
  without ever allocating monolithic (256, ...) tensors!
  """
  import direct_loader_helper as _dlh

  cfg = config if config is not None else ExclusiveCacheConfig()
  if hot_profile_path is not None:
    cfg.hot_profile_path = hot_profile_path
  vram_dev = Device.canonicalize(cfg.vram_device)
  captured_sources: dict[int, dict[str, ExpertFileSource]] = {}

  orig_loader = _dlh.load_entries_nommap

  def _exclusive_load_entries(entries, device_map, primary_dev="AMD:0"):
    non_exp_entries = {}
    placeholders: dict[str, Tensor] = {}
    for name, info in entries.items():
      m = _EXP_WEIGHT_RE.match(name)
      if m is not None:
        il = int(m.group(1))
        pname = m.group(2)
        fp, off, nbytes, shape, typ = info
        num_e, out_f, in_f = shape
        eb = _proj_expert_bytes(typ, out_f, in_f)
        assert eb * num_e == nbytes, f"{name}: {eb}*{num_e} != {nbytes}"
        captured_sources.setdefault(il, {})[pname] = ExpertFileSource(fp, off, eb, typ, in_f, out_f)
        # 0-byte lazy placeholder so Transformer.from_gguf sets config & loads all other weights identically!
        placeholders[name] = Tensor.zeros(shape, dtype=dtypes.float16, device=vram_dev)
      else:
        non_exp_entries[name] = info

    sd, packed_tok_info = orig_loader(non_exp_entries, device_map, primary_dev=primary_dev)
    sd.update(placeholders)
    return sd, packed_tok_info

  def _non_exp_device_map(name: str) -> tuple[str, bool]:
    if name == "token_embd.weight":
      return embed_device if isinstance(embed_device, tuple) else (embed_device, False)
    return (vram_dev, False)

  _dlh.load_entries_nommap = _exclusive_load_entries
  try:
    model, kv = Transformer.from_gguf(gguf_path, max_context=max_context, realize=False, device_map=_non_exp_device_map)
  finally:
    _dlh.load_entries_nommap = orig_loader

  # Realize lazy F32/BF16->F16 Linears BEFORE allocating ExclusiveMoECache so freed ~40 MiB VRAM is immediately available!
  realize_lazy_fp16_linears(model, verbose=True)
  pad_hc_down_inject_for_wmma(model, verbose=True)

  cache = ExclusiveMoECache(model, captured_sources, cfg)
  return model, kv, cache
