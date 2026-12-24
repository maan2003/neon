"""TinyGrad RDNA3 + 3-Tier NVMe Streaming implementation of NemoChonk-Nano-95B-A7B-Preview (EXL3).

Exploits `shortcut_moe_pos1` on all 28 MoE layers:
  1. At the start of each MoE layer, runs `shortcut_moe_reader(streams_pre)` -> router -> `routed_expert_down_proj`
     and immediately launches async O_DIRECT / io_uring NVMe reads for Tier-2 cold experts.
  2. While NVMe reads execute in parallel, runs the full GDP (P=3 Householder) or Sparse MQA (NoPE + DSA)
     mixer on `AMD:0`, then `shared_w1/shared_w2`, Tier-0 VRAM routed experts (`AMD:0`), and Tier-1 DDR5
     routed experts (`AMD:1`).
  3. Waits for the async NVMe prefetch handle, runs only the landed Tier-2 staged experts on `AMD:1`,
     reduces `z_tier0 + z_tier1 + z_tier2`, applies `routed_expert_norm` -> `routed_expert_up_proj`,
     and writes `streams_out`.

Supports BOTH:
  - Fast custom RDNA3 HIP kernels (`rdna3_nemochonk_kernels.py`) on `AMD:0` / `AMD:1`
  - Pure-TinyGrad exact reference math (for CPU/GPU layer-by-layer parity checks against `modeling_nemochonk.py`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any, Protocol, Sequence

from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec

_THIS_DIR = str(Path(__file__).resolve().parent)
_QWEN4_TG = str(Path(__file__).resolve().parent.parent / "qwen4-tg")
for _p in (_THIS_DIR, _QWEN4_TG):
  if _p not in sys.path:
    sys.path.insert(0, _p)

from exl3_model import (  # noqa: E402
  Exl3Linear,
  Exl3TokenEmbedding,
  _bf16_bytes_to_f32_bytes,
  _bytes_to_device_tensor,
  _f16_bytes_to_f32_bytes,
  is_rdna3_hip_device,
)
from rdna3_exl3_kernels import exl3_dense_decode, exl3_dense_prefill_wmma  # noqa: E402
from exl3_safetensors import Exl3LinearSpec, SafetensorEntry  # noqa: E402
from nemochonk_safetensors import (  # noqa: E402
  EXPERT_SLOT_BYTES,
  NemoChonkExl3ModelSpec,
  NemoChonkLayerSpec,
  NemoChonkTextConfig,
  load_nemochonk_exl3_spec,
  open_embed_cpu_table,
)


# ---------------------------------------------------------------------------
# Optional custom RDNA3 HIP kernel imports (clean fallback if not present yet)
# ---------------------------------------------------------------------------
def _try_import_kernels() -> Any | None:
  try:
    import rdna3_nemochonk_kernels as kmod
    return kmod
  except Exception:
    return None


# ---------------------------------------------------------------------------
# Exact Math Primitives (bit-matched to modeling_nemochonk.py)
# ---------------------------------------------------------------------------
def clamped_relu2(x: Tensor, clamp_scale: float = 16.0) -> Tensor:
  """Exact NemoChonk activation: `relu(c * tanh(x_f32 / c))^2`."""
  xf = x.cast(dtypes.float32)
  c = (xf * (1.0 / float(clamp_scale))).tanh() * float(clamp_scale)
  r = c.relu()
  return (r * r).cast(x.dtype)


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
  xf = x.cast(dtypes.float32)
  var = (xf * xf).mean(axis=-1, keepdim=True)
  y = xf * (var + float(eps)).rsqrt() * weight.cast(dtypes.float32)
  return y.cast(x.dtype)


def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-6) -> Tensor:
  xf = x.cast(dtypes.float32)
  mean = xf.mean(axis=-1, keepdim=True)
  xc = xf - mean
  var = (xc * xc).mean(axis=-1, keepdim=True)
  y = xc * (var + float(eps)).rsqrt() * weight.cast(dtypes.float32) + bias.cast(dtypes.float32)
  return y.cast(x.dtype)


def softplus_f32(x: Tensor) -> Tensor:
  """Numerically stable FP32 softplus: `log(1 + exp(x))`."""
  xf = x.cast(dtypes.float32)
  # softplus(x) = max(x, 0) + log1p(exp(-|x|))
  return xf.maximum(0.0) + (1.0 + (-xf.abs()).exp()).log()


class WideResidualReader:
  """Reads `[B, T, S, D]` -> `[B, T, D]` via `sum_s(streams[s] * sigmoid(read_logit[s]))`."""

  def __init__(self, read_logit: Tensor, *, use_hip_kernels: bool = True):
    self.read_logit = read_logit.cast(dtypes.float32).realize()  # [S] f32
    self.alpha = self.read_logit.sigmoid().reshape(1, 1, -1, 1).realize()
    self._kmod = _try_import_kernels() if use_hip_kernels else None

  def __call__(self, streams: Tensor, *, n_tok_sym: Any = None) -> Tensor:
    if self._kmod is not None and is_rdna3_hip_device(str(streams.device)):
      return self._kmod.amd_wide_residual_read(streams, self.read_logit, n_tok_sym=n_tok_sym)
    alpha = self.alpha.cast(streams.dtype)
    return (streams * alpha).sum(axis=2)

  def read_norm(self, streams: Tensor, norm_weight: Tensor, eps: float = 1e-5, *, n_tok_sym: Any = None) -> Tensor:
    if self._kmod is not None and is_rdna3_hip_device(str(streams.device)):
      return self._kmod.amd_wide_residual_read(streams, self.read_logit, norm_weight, eps=eps, n_tok_sym=n_tok_sym)
    return rms_norm(self(streams), norm_weight, eps)


class WideResidualWriter:
  """Writes update `[B, T, D]` into `[B, T, S, D]` with max_forget=0.1."""

  def __init__(
    self,
    write_logit: Tensor,
    retention_logit: Tensor,
    max_forget: float = 0.1,
    *,
    use_hip_kernels: bool = True,
  ):
    self.write_logit = write_logit.cast(dtypes.float32).realize()
    self.retention_logit = retention_logit.cast(dtypes.float32).realize()
    self.max_forget = float(max_forget)
    self.w = (2.0 * self.write_logit.sigmoid()).reshape(1, 1, -1, 1).realize()
    self.gamma = (1.0 - self.max_forget * (-self.retention_logit).sigmoid()).reshape(1, 1, -1, 1).realize()
    self._kmod = _try_import_kernels() if use_hip_kernels else None

  def __call__(self, streams: Tensor, update: Tensor, update2: Tensor | None = None, *, n_tok_sym: Any = None) -> Tensor:
    if self._kmod is not None and is_rdna3_hip_device(str(streams.device)):
      return self._kmod.amd_wide_residual_write(
        streams, update, self.write_logit, self.retention_logit,
        max_forget=self.max_forget, update2=update2, n_tok_sym=n_tok_sym,
      )
    u = update.cast(dtypes.float32) if update2 is None else (update.cast(dtypes.float32) + update2.cast(dtypes.float32))
    out = self.gamma * streams.cast(dtypes.float32) + self.w * u.unsqueeze(2)
    return out.cast(streams.dtype)


class _StaticHostBuf:
  """Zero-allocation persistent host-pinned GPU buffer for single-device `@TinyJit` & fast CPU memcpy exchange."""

  def __init__(self, shape: tuple[int, ...], dtype: Any, device: str):
    self.shape = tuple(int(s) for s in shape)
    self.dtype = dtype
    self.numel = 1
    for s in self.shape:
      self.numel *= s
    self.device = device
    self.nbytes = self.numel * int(dtype.itemsize)
    dev_c = device if device.startswith("NULL") else Device.canonicalize(device)
    if dev_c == "CPU" or dev_c.startswith("NULL"):
      self._buf = Buffer(dev_c, self.nbytes, options=BufferSpec(nolru=True), preallocate=True)
    else:
      self._buf = Buffer(dev_c, self.nbytes, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True)
    self.tensor = Tensor(UOp.from_buffer(self._buf, dtype)).reshape(*self.shape)
    self._mv_b = None if dev_c.startswith("NULL") else self._buf.host.mv.cast("B")
    self._zeros_b = bytes(self.nbytes)

  def copy_from(self, other: "_StaticHostBuf") -> None:
    if self._mv_b is not None and other._mv_b is not None:
      self._mv_b[: self.nbytes] = other._mv_b[: self.nbytes]

  def zero(self) -> None:
    if self._mv_b is not None:
      self._mv_b[: self.nbytes] = self._zeros_b


class _StaticInt32Buf:
  """Zero-allocation persistent `int32` GPU/host buffer for `@TinyJit` HCQGraph dynamic inputs."""

  def __init__(self, shape: tuple[int, ...], device: str):
    self.shape = tuple(int(s) for s in shape)
    self.numel = 1
    for s in self.shape:
      self.numel *= s
    self.device = device
    nbytes = self.numel * 4
    dev_c = device if device.startswith("NULL") else Device.canonicalize(device)
    if dev_c == "CPU":
      self._buf = Buffer("CPU", nbytes, options=BufferSpec(nolru=True), preallocate=True)
    elif dev_c.startswith("NULL"):
      self._buf = Buffer(dev_c, nbytes, options=BufferSpec(nolru=True), preallocate=True)
    else:
      self._buf = Buffer(dev_c, nbytes, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True)
    self.tensor = Tensor(UOp.from_buffer(self._buf, dtypes.int32)).reshape(*self.shape)
    self._mv = None if dev_c.startswith("NULL") else self._buf.host.mv
    self._struct = struct.Struct(f"<{self.numel}i")
    self._pack = self._struct.pack_into
    self._unpack = self._struct.unpack_from

  def write(self, vals: Sequence[int]) -> Tensor:
    if self._mv is not None:
      self._pack(self._mv, 0, *vals)
    return self.tensor

  def read(self) -> list[int]:
    if self._mv is None:
      return [0] * self.numel
    return list(self._unpack(self._mv, 0))


# ---------------------------------------------------------------------------
# Three-Tier Expert Cache Protocol + Minimal In-Memory Fallback
# ---------------------------------------------------------------------------
@dataclass
class MoEDispatchPlan:
  moe_layer_idx: int
  n_tok: int
  top_k: int
  topk_idx_flat: list[int]          # length n_tok * top_k
  topk_w_t: Tensor                  # [n_tok, top_k] f32 on vram_device
  z_in_t: Tensor                    # [n_tok, 768] f16/f32 on vram_device
  tier0_slots: list[int]            # slot id into Tier-0 VRAM bank, or -1
  tier1_slots: list[int]            # slot id into Tier-1 DDR5 bank, or -1
  tier2_slots: list[int]            # slot id into Tier-2 NVMe staging ring, or -1
  n_t0_active: int = 0
  n_t1_active: int = 0
  n_t2_active: int = 0
  prefetch_handle: Any = None
  t_prefetch_start: float = 0.0


class ExpertCacheProtocol(Protocol):
  """Interface implemented by `nvme_streamer.ThreeTierExpertCache` (and fallback adapters)."""

  tier0_bank: Tensor | None  # uint8 [n_t0_slots, EXPERT_SLOT_BYTES] on AMD:0
  tier1_bank: Tensor | None  # uint8 [n_t1_slots, EXPERT_SLOT_BYTES] on AMD:1
  tier2_bank: Tensor | None  # uint8 [n_t2_slots, EXPERT_SLOT_BYTES] on AMD:1 (staging ring)

  def prepare_layer_async(
    self, moe_layer_idx: int, topk_idx: Sequence[int]
  ) -> tuple[list[int], list[int], list[int], Any]:
    """Return `(tier0_slots, tier1_slots, tier2_slots, prefetch_handle)` and launch async NVMe reads."""
    ...

  def wait_prefetch(self, handle: Any) -> float:
    """Wait for async NVMe reads in `handle` to land in `tier2_bank`; return wait latency in ms."""
    ...

  def finish_layer(self, handle: Any) -> None:
    """Release pins / promote hot Tier-2 bounce slots after GPU finishes reading them."""
    ...


class TinyGradThreeTierExpertCache:
  """Zero-copy TinyGrad bridge around `nvme_streamer.ThreeTierExpertCache`.

  Memory layout on `no-plastic`:
    - `tier0_bank`: `AMD:0` VRAM (`ReBAR` cpu_access=True, `nolru=True`) -> `[tier0_cap, EXPERT_SLOT_BYTES]` uint8
    - `host_bank` (shared by `tier1_bank` AND `tier2_bank`!): `AMD:1` host-pinned 4K-aligned DDR5
      (`host=True, cpu_access=True, nolru=True`) -> `[tier1_cap + bounce_cap, EXPERT_SLOT_BYTES]` uint8.
      `O_DIRECT` / `io_uring` NVMe DMA lands directly inside `host_bank`, and promoting a hot Tier-2
      expert into Tier-1 on `finish_layer()` is an O(1) zero-memcpy slot ownership swap!
  """

  def __init__(
    self,
    experts_bin_path: str | Path,
    *,
    tier0_experts_bin_path: str | Path | None = None,
    tier0_capacity: int = 1500,
    tier1_capacity: int = 4800,
    bounce_capacity: int = 128,
    vram_device: str = "AMD:0",
    ram_device: str = "AMD:1",
    n_io_threads: int = 16,
    prefer_uring: bool = False,
    eviction_policy: str = "lfu",
    promote_min_hits: int = 2,
    auto_promote_tier1: bool = True,
  ):
    import ctypes
    import json
    from nvme_streamer import EXPERT_SLOT_BYTES_K2, NvmeExpertStreamer, ThreeTierExpertCache

    def _detect_bin_abi(bin_p: Path) -> tuple[int, int, dict[int, int]]:
      k_bits = 3
      sbytes = EXPERT_SLOT_BYTES
      remap: dict[int, int] = {}
      mp = bin_p.with_name("experts_manifest.json")
      if mp.is_file():
        try:
          mf = json.loads(mp.read_text(encoding="utf-8"))
          if "k_bits" in mf:
            k_bits = int(mf["k_bits"])
          if "slot_bytes" in mf:
            sbytes = int(mf["slot_bytes"])
          elif k_bits == 2:
            sbytes = EXPERT_SLOT_BYTES_K2
          packed_decs = [int(d) for d in mf.get("moe_decoder_layers", [])]
          expected_decs = [s["block_idx"] for s in NemoChonkTextConfig().layer_specs if s["ffn_type"] == "moe"]
          if packed_decs and (len(packed_decs) != len(expected_decs) or packed_decs != expected_decs):
            dec_to_packed = {dec: idx for idx, dec in enumerate(packed_decs)}
            if all(d in dec_to_packed for d in expected_decs):
              remap = {ml: dec_to_packed[dec] for ml, dec in enumerate(expected_decs)}
        except Exception:
          pass
      if sbytes == EXPERT_SLOT_BYTES and bin_p.is_file():
        fsz = bin_p.stat().st_size
        if fsz > 0 and (fsz % EXPERT_SLOT_BYTES_K2) == 0 and (fsz % EXPERT_SLOT_BYTES) != 0:
          k_bits = 2
          sbytes = EXPERT_SLOT_BYTES_K2
      return k_bits, sbytes, remap

    self.vram_device = vram_device if vram_device.startswith("NULL") else Device.canonicalize(vram_device)
    self.ram_device = ram_device if ram_device.startswith("NULL") else Device.canonicalize(ram_device)
    host_bin = Path(experts_bin_path).expanduser().resolve()
    t0_bin = Path(tier0_experts_bin_path).expanduser().resolve() if tier0_experts_bin_path else host_bin
    self._host_bin_path = host_bin
    self._tier0_bin_path = t0_bin
    self.host_k_bits, self.slot_bytes, self._moe_layer_remap = _detect_bin_abi(host_bin)
    self.tier0_k_bits, self.tier0_slot_bytes, self._tier0_moe_layer_remap = _detect_bin_abi(t0_bin)
    self.tier0_capacity = int(tier0_capacity)
    self.tier1_capacity = int(tier1_capacity)
    self.bounce_capacity = int(bounce_capacity)
    self._n_io_threads = int(n_io_threads)
    self._prefer_uring = bool(prefer_uring)
    if self._moe_layer_remap:
      print(
        f"[nemochonk-cache] Host experts ABI: K={self.host_k_bits} ({self.slot_bytes:,} B/slot) remap 0..27 -> "
        f"{self._moe_layer_remap[0]}..{self._moe_layer_remap[len(self._moe_layer_remap)-1]}",
        flush=True,
      )
    else:
      print(f"[nemochonk-cache] Host experts ABI: K={self.host_k_bits} ({self.slot_bytes:,} B/slot)", flush=True)
    if t0_bin != host_bin:
      print(f"[nemochonk-cache] Hybrid Tier-0 VRAM ABI: K={self.tier0_k_bits} ({self.tier0_slot_bytes:,} B/slot) from {t0_bin}", flush=True)

    self.streamer = NvmeExpertStreamer(
      host_bin,
      slot_bytes=self.slot_bytes,
      n_threads=n_io_threads,
      prefer_uring=prefer_uring,
    )

    # 1. Allocate Tier-0 VRAM bank on AMD:0
    self._tier0_buf: Buffer | None = None
    self.tier0_bank: Tensor | None = None
    tier0_base_addr = 0
    if self.tier0_capacity > 0:
      nbytes0 = self.tier0_capacity * self.tier0_slot_bytes
      if self.vram_device == "CPU":
        self._tier0_buf = Buffer("CPU", nbytes0, options=BufferSpec(nolru=True), preallocate=True)
      else:
        self._tier0_buf = Buffer(
          self.vram_device, nbytes0,
          options=BufferSpec(host=False, cpu_access=True, nolru=True),
          preallocate=True,
        )
      self.tier0_bank = Tensor(UOp.from_buffer(self._tier0_buf, dtypes.uint8)).reshape(
        self.tier0_capacity, self.tier0_slot_bytes
      )
      if not self.vram_device.startswith("NULL"):
        tier0_base_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._tier0_buf.host.mv))

    # 2. Allocate unified 4K-aligned host-pinned bank on AMD:1 (shared by Tier-1 + Tier-2 bounce!)
    total_host_slots = self.tier1_capacity + self.bounce_capacity
    nbytes_h = total_host_slots * self.slot_bytes
    if self.ram_device == "CPU":
      self._host_buf = Buffer("CPU", nbytes_h, options=BufferSpec(nolru=True), preallocate=True)
    elif self.ram_device.startswith("NULL"):
      self._host_buf = Buffer(self.ram_device, nbytes_h, options=BufferSpec(nolru=True), preallocate=True)
    else:
      try:
        self._host_buf = Buffer(
          self.ram_device, nbytes_h,
          options=BufferSpec(host=True, cpu_access=True, nolru=True),
          preallocate=True,
        )
      except BlockingIOError:
        import gc
        gc.collect()
        time.sleep(0.25)
        try:
          self._host_buf = Buffer(
            self.ram_device, nbytes_h,
            options=BufferSpec(host=True, cpu_access=True, nolru=True),
            preallocate=True,
          )
        except BlockingIOError:
          self._host_buf = Buffer(
            self.ram_device, nbytes_h,
            options=BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True),
            preallocate=True,
          )
    self.host_bank = Tensor(UOp.from_buffer(self._host_buf, dtypes.uint8)).reshape(
      total_host_slots, self.slot_bytes
    )
    self.tier1_bank: Tensor | None = self.host_bank
    self.tier2_bank: Tensor | None = self.host_bank

    host_base_addr: int | None = None
    if not self.ram_device.startswith("NULL"):
      addr = ctypes.addressof(ctypes.c_char.from_buffer(self._host_buf.host.mv))
      if (addr & 4095) == 0:
        host_base_addr = addr

    self.cache = ThreeTierExpertCache(
      self.streamer,
      tier0_capacity=self.tier0_capacity,
      tier1_capacity=self.tier1_capacity,
      bounce_capacity=self.bounce_capacity,
      slot_bytes=self.slot_bytes,
      tier0_slot_bytes=self.tier0_slot_bytes,
      tier0_base_addr=tier0_base_addr,
      host_pool_base_addr=host_base_addr,
      eviction_policy=eviction_policy,
      promote_min_hits=promote_min_hits,
      auto_promote_tier1=auto_promote_tier1,
    )

  def _packed_layer(self, moe_layer_idx: int) -> int:
    return self._moe_layer_remap.get(int(moe_layer_idx), int(moe_layer_idx))

  def _tier0_packed_layer(self, moe_layer_idx: int) -> int:
    return self._tier0_moe_layer_remap.get(int(moe_layer_idx), int(moe_layer_idx))

  def begin_step(self) -> None:
    self.cache.begin_step()

  def set_defer_heat(self, flag: bool) -> None:
    self.cache.defer_heat = bool(flag)

  def touch_accepted_experts(self, layer_eids: Sequence[tuple[int, Sequence[int]]]) -> None:
    self.cache.touch_accepted_experts([(self._packed_layer(ml), eids) for ml, eids in layer_eids])

  def spec_prefetch_async(
    self,
    layer_eids: Sequence[tuple[int, Sequence[int]]],
    *,
    max_reads: int = 24,
    reserve_bounce: int = 48,
  ) -> int:
    return self.cache.spec_prefetch_async(
      [(self._packed_layer(ml), eids) for ml, eids in layer_eids],
      max_reads=max_reads,
      reserve_bounce=reserve_bounce,
    )

  def flush_spec_prefetch(self) -> int:
    return self.cache.flush_spec_prefetch()

  def preload_experts(
    self,
    tier0_keys: Sequence[tuple[int, int]] = (),
    tier1_keys: Sequence[tuple[int, int]] = (),
    *,
    batch_size: int = 32,
    verbose: bool = True,
  ) -> None:
    """Fast parallel O_DIRECT preload of initial hot experts into Tier-0 (VRAM) & Tier-1 (DDR5)."""
    import ctypes
    from nvme_streamer import AlignedBuffer, expert_slot_index

    t0 = time.perf_counter()
    # Preload Tier-1 straight into unified host_bank (0 memcpy!)
    t1_list = list(tier1_keys)[: self.tier1_capacity]
    for i in range(0, len(t1_list), batch_size):
      chunk = t1_list[i : i + batch_size]
      fslots: list[int] = []
      addrs: list[int] = []
      for ml, eid in chunk:
        pml = self._packed_layer(ml)
        slot, addr, _ = self.cache.install_tier1(pml, eid)
        fslots.append(expert_slot_index(pml, eid, self.cache.experts_per_layer))
        addrs.append(addr)
      if fslots:
        self.streamer.read_batch(fslots, addrs)

    # Preload Tier-0 via 4K-aligned staging buffer -> ReBAR VRAM memcpy (supports hybrid K=3 VRAM + K=2 Host!)
    t0_list = list(tier0_keys)[: self.tier0_capacity]
    if t0_list and self._tier0_buf is not None:
      from nvme_streamer import NvmeExpertStreamer
      own_t0_streamer = (self._tier0_bin_path != self._host_bin_path)
      t0_st = (
        NvmeExpertStreamer(
          self._tier0_bin_path, slot_bytes=self.tier0_slot_bytes,
          n_threads=self._n_io_threads, prefer_uring=self._prefer_uring,
        )
        if own_t0_streamer else self.streamer
      )
      stg = AlignedBuffer(min(batch_size, len(t0_list)) * self.tier0_slot_bytes)
      try:
        t0_mv = self._tier0_buf.host.mv.cast("B")
        for i in range(0, len(t0_list), batch_size):
          chunk = t0_list[i : i + batch_size]
          fslots = [expert_slot_index(self._tier0_packed_layer(ml), eid, self.cache.experts_per_layer) for ml, eid in chunk]
          addrs = [stg.slot_addr(j, self.tier0_slot_bytes) for j in range(len(chunk))]
          t0_st.read_batch(fslots, addrs)
          for j, (ml, eid) in enumerate(chunk):
            slot, _, _ = self.cache.install_tier0(self._packed_layer(ml), eid)
            off = slot * self.tier0_slot_bytes
            t0_mv[off : off + self.tier0_slot_bytes] = stg.memoryview(j * self.tier0_slot_bytes, self.tier0_slot_bytes).cast("B")
      finally:
        stg.free()
        if own_t0_streamer:
          t0_st.close()

    if verbose and (t0_list or t1_list):
      dt = time.perf_counter() - t0
      gb = (len(t0_list) * self.tier0_slot_bytes + len(t1_list) * self.slot_bytes) / 1e9
      print(
        f"[nemochonk-cache] Preloaded {len(t0_list)} Tier-0 (K={self.tier0_k_bits} VRAM) + {len(t1_list)} Tier-1 (K={self.host_k_bits} DDR5) experts "
        f"({gb:.2f} GB) via {self.streamer.backend} (O_DIRECT={self.streamer.is_direct}) "
        f"in {dt:.2f}s ({gb / max(dt, 1e-6):.2f} GB/s)",
        flush=True,
      )

  def promote_hot_to_tier0(self, max_swaps: int = 128, min_freq_ratio: float = 1.5) -> int:
    """Promote hot Tier-1/non-Tier-0 experts into Tier-0 VRAM between turns (keeps T0 ~50%+ on any topic!)."""
    if self._tier0_buf is None or self.tier0_capacity <= 0 or self.vram_device.startswith("NULL"):
      return 0
    c = self.cache
    # Rank current Tier-0 by coldest freq first, and non-Tier-0 by hottest freq first
    t0_items = sorted(
      ((c._heat[k].freq if k in c._heat else 0, c._heat[k].last_tick if k in c._heat else 0, k, s)
       for k, s in c._tier0_map.items() if c._tier0_pins.get(k, 0) == 0),
    )
    cand_items = c.top_hot_experts(max_swaps * 2, exclude_tier0=True)
    swaps: list[tuple[tuple[int, int], int]] = []  # (packed_key_to_install, t0_slot)
    ti = 0
    for ml_p, eid, c_freq, _ in cand_items:
      if len(swaps) >= max_swaps or ti >= len(t0_items):
        break
      v_freq, _, v_key, v_slot = t0_items[ti]
      if c_freq < max(2, int(v_freq * min_freq_ratio)):
        break
      swaps.append(((ml_p, eid), v_slot))
      ti += 1
    if not swaps:
      return 0

    t0_mv = self._tier0_buf.host.mv.cast("B")
    inv_remap = {v: k for k, v in self._moe_layer_remap.items()}
    same_k = (self.tier0_k_bits == self.host_k_bits and self._tier0_bin_path == self._host_bin_path)
    from nvme_streamer import AlignedBuffer, NvmeExpertStreamer, expert_slot_index

    need_disk: list[tuple[tuple[int, int], int]] = []
    if same_k and self._host_buf is not None:
      h_mv = self._host_buf.host.mv.cast("B")
      tmp_buf = bytearray(self.tier0_slot_bytes)
      for key, t0_slot in swaps:
        s1 = c._tier1_map.get(key)
        if s1 is not None:
          off0 = t0_slot * self.tier0_slot_bytes
          off1 = s1 * self.slot_bytes
          # True zero-NVMe swap: save evicted Tier-0 expert, move hot Tier-1 -> Tier-0, demote evicted -> Tier-1!
          evicted_key = c._tier0_rev.get(t0_slot)
          if evicted_key is not None:
            tmp_buf[:] = t0_mv[off0 : off0 + self.tier0_slot_bytes]
          t0_mv[off0 : off0 + self.tier0_slot_bytes] = h_mv[off1 : off1 + self.slot_bytes]
          c.remove_expert(key[0], key[1])  # frees s1 from Tier-1 so no duplicate!
          c.install_tier0(key[0], key[1], slot=t0_slot)
          if evicted_key is not None and evicted_key != key:
            h_mv[off1 : off1 + self.slot_bytes] = tmp_buf
            c.install_tier1(evicted_key[0], evicted_key[1], slot=s1)
        else:
          need_disk.append((key, t0_slot))
    else:
      need_disk = swaps

    if need_disk:
      own_st = (self._tier0_bin_path != self._host_bin_path)
      t0_st = (
        NvmeExpertStreamer(
          self._tier0_bin_path, slot_bytes=self.tier0_slot_bytes,
          n_threads=self._n_io_threads, prefer_uring=self._prefer_uring,
        )
        if own_st else self.streamer
      )
      bs = min(32, len(need_disk))
      stg = AlignedBuffer(bs * self.tier0_slot_bytes)
      try:
        for i in range(0, len(need_disk), bs):
          chunk = need_disk[i : i + bs]
          fslots = []
          for (ml_p, eid), _ in chunk:
            log_ml = inv_remap.get(ml_p, ml_p)
            fslots.append(expert_slot_index(self._tier0_packed_layer(log_ml), eid, c.experts_per_layer))
          addrs = [stg.slot_addr(j, self.tier0_slot_bytes) for j in range(len(chunk))]
          t0_st.read_batch(fslots, addrs)
          for j, (key, t0_slot) in enumerate(chunk):
            off0 = t0_slot * self.tier0_slot_bytes
            t0_mv[off0 : off0 + self.tier0_slot_bytes] = stg.memoryview(j * self.tier0_slot_bytes, self.tier0_slot_bytes).cast("B")
            c.install_tier0(key[0], key[1], slot=t0_slot)
      finally:
        stg.free()
        if own_st:
          t0_st.close()
    return len(swaps)

  def prepare_layer_async(
    self, moe_layer_idx: int, topk_idx: Sequence[int]
  ) -> tuple[list[int], list[int], list[int], Any]:
    """Map `[T * top_k]` expert IDs into `(t0_slots, t1_slots, t2_slots, handle)` and start NVMe DMA."""
    t0_hits, t1_hits, t2_misses, handle = self.cache.plan_layer(self._packed_layer(moe_layer_idx), topk_idx)
    n = len(topk_idx)
    t0_slots = [-1] * n
    t1_slots = [-1] * n
    t2_slots = [-1] * n
    t0_map = {r.eid: r.slot for r in t0_hits}
    t1_map = {r.eid: r.slot for r in t1_hits}
    t2_map = {r.eid: r.slot for r in t2_misses}
    for i, eid in enumerate(topk_idx):
      s = t0_map.get(eid)
      if s is not None:
        t0_slots[i] = s
      else:
        s = t1_map.get(eid)
        if s is not None:
          t1_slots[i] = s
        else:
          t2_slots[i] = t2_map[eid]
    return t0_slots, t1_slots, t2_slots, handle

  def wait_prefetch(self, handle: Any) -> float:
    if handle is None:
      return 0.0
    t0 = time.perf_counter()
    self.cache.wait_layer(handle)
    return (time.perf_counter() - t0) * 1000.0

  def finish_layer(self, handle: Any) -> None:
    if handle is not None:
      self.cache.finish_layer(handle)

  def save_hot_profile(self, path: str | Path, top_n: int = 8192) -> None:
    import json
    inv = {v: k for k, v in self._moe_layer_remap.items()}
    hot = self.cache.top_hot_experts(top_n, exclude_tier0=False)
    Path(path).write_text(
      json.dumps({"experts": [[inv.get(ml, ml), eid, freq] for ml, eid, freq, _ in hot]}, indent=2),
      encoding="utf-8",
    )

  def load_hot_profile(self, path: str | Path) -> list[tuple[int, int]]:
    import json
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = [(int(ml), int(eid)) for ml, eid, *_ in raw.get("experts", [])]
    # Auto-normalize legacy packed-index profiles (1..28) back to logical 0..27
    if pairs and self._moe_layer_remap:
      mls = {ml for ml, _ in pairs}
      if 28 in mls and 0 not in mls:
        inv = {v: k for k, v in self._moe_layer_remap.items()}
        pairs = [(inv.get(ml, ml), eid) for ml, eid in pairs]
    return pairs

  def close(self) -> None:
    self.cache.close()
    self.streamer.close()


# ---------------------------------------------------------------------------
# Hybrid Cache: 32 GDP Recurrent States + 8 Sparse MQA NoPE + DSA KV Caches
# ---------------------------------------------------------------------------
class NemoChonkCache:
  """Pre-allocated GPU cache for 32 GDP layers + 8 Sparse MQA layers with O(1) speculative rollback."""

  def __init__(
    self,
    config: NemoChonkTextConfig,
    max_context: int = 4096,
    device: str = "AMD:0",
    kv_dtype: Any = dtypes.float16,
    skip_indexer: bool = False,
  ):
    self.config = config
    self.max_context = int(max_context)
    self.device = device
    self.kv_dtype = kv_dtype
    self.skip_indexer = bool(skip_indexer)
    self.seen_tokens: int = 0

    self.d_tot = (
      config.gdp_n_qk_heads * config.gdp_qk_head_dim
      + config.gdp_n_qk_heads * config.gdp_num_householder * config.gdp_qk_head_dim
      + config.gdp_n_v_heads * config.gdp_num_householder * config.gdp_v_head_dim
    )  # 3072 + 9216 + 4608 = 16896
    self.conv_pad = config.gdp_conv_kernel_size - 1  # 3

    self.conv_states: dict[int, Tensor] = {}
    self.recur_states: dict[int, Tensor] = {}
    self.key_cache: dict[int, Tensor] = {}
    self.value_cache: dict[int, Tensor] = {}
    self.indexer_k_cache: dict[int, Tensor] = {}

    # Speculative rollback snapshots for GDP layers (32 * ~0.85 MiB = ~27 MiB)
    self._snap_conv: dict[int, Tensor] = {}
    self._snap_recur: dict[int, Tensor] = {}
    # Optional per-step history during speculative chain/tree verify: [T, ...]
    self._hist_conv: dict[int, list[Tensor]] = {}
    self._hist_recur: dict[int, list[Tensor]] = {}
    # Fast HIP-rewind buffers `(k, v, beta, decay)` saved during verify when using `amd_gdp_h3_step`
    self._hip_verify_kvbd: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
    # Static pre-allocated verify buffers for `@TinyJit` HCQGraph chain verify `(li, T) -> (k, v, b, d, conv_win)`
    self._hip_verify_static: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = {}
    self._jit_commit_linear: dict[int, TinyJit] = {}
    self._jit_commit_tree: dict[int, TinyJit] = {}
    self._jit_compact_kv: TinyJit | None = None
    self._keep_idx_buf: _StaticInt32Buf | None = None
    self._nk_uop = UOp.variable("nc_nk", 0, 16)
    self._sp_compact_uop = UOp.variable("nc_csp", 0, max_context)
    self._last_verify_T: int = 0
    self._snap_seen: int = 0

    self.reset()

  def reset(self) -> None:
    self.seen_tokens = 0
    self._hist_conv.clear()
    self._hist_recur.clear()
    self._hip_verify_kvbd.clear()
    self._last_verify_T = 0
    cfg = self.config
    if self.conv_states:
      # Zero existing persistent buffers IN-PLACE so captured `@TinyJit` HCQGraphs stay valid across runs!
      to_zero: list[Tensor] = []
      for t in self.conv_states.values():
        to_zero.append(t.assign(Tensor.zeros(*t.shape, dtype=t.dtype, device=self.device)))
      for t in self.recur_states.values():
        to_zero.append(t.assign(Tensor.zeros(*t.shape, dtype=t.dtype, device=self.device)))
      for t in self.key_cache.values():
        to_zero.append(t.assign(Tensor.zeros(*t.shape, dtype=t.dtype, device=self.device)))
      for t in self.value_cache.values():
        to_zero.append(t.assign(Tensor.zeros(*t.shape, dtype=t.dtype, device=self.device)))
      for t in self.indexer_k_cache.values():
        to_zero.append(t.assign(Tensor.zeros(*t.shape, dtype=t.dtype, device=self.device)))
      if to_zero:
        Tensor.realize(*to_zero)
      return
    for spec in cfg.layer_specs:
      li = spec["block_idx"]
      if spec["mixer_type"] == "gdp":
        self.conv_states[li] = Tensor.zeros(
          1, self.d_tot, self.conv_pad, dtype=dtypes.float32, device=self.device
        ).realize()
        self.recur_states[li] = Tensor.zeros(
          1, cfg.gdp_n_qk_heads, cfg.gdp_v_head_dim, cfg.gdp_qk_head_dim,
          dtype=dtypes.float32, device=self.device,
        ).realize()
      else:
        # [1, max_context, head_dim] (Hkv=1!)
        self.key_cache[li] = Tensor.zeros(
          1, self.max_context, cfg.head_dim, dtype=self.kv_dtype, device=self.device
        ).realize()
        self.value_cache[li] = Tensor.zeros(
          1, self.max_context, cfg.head_dim, dtype=self.kv_dtype, device=self.device
        ).realize()
        if not self.skip_indexer:
          self.indexer_k_cache[li] = Tensor.zeros(
            1, self.max_context, cfg.dsa_head_dim, dtype=self.kv_dtype, device=self.device
          ).realize()

  def ensure_verify_bufs(self, T: int) -> None:
    """Pre-allocate permanent GPU verify buffers for all 32 GDP layers so `@TinyJit` captures cleanly."""
    cfg = self.config
    T_i = int(T)
    for li in self.conv_states:
      if li not in self._snap_recur:
        self._snap_recur[li] = Tensor.zeros(
          1, cfg.gdp_n_qk_heads, cfg.gdp_v_head_dim, cfg.gdp_qk_head_dim,
          dtype=dtypes.float32, device=self.device,
        ).realize()
      key = (li, T_i)
      if key not in self._hip_verify_static:
        k_b = Tensor.zeros(1, T_i, cfg.gdp_n_qk_heads, cfg.gdp_num_householder, cfg.gdp_qk_head_dim, dtype=dtypes.float32, device=self.device).realize()
        v_b = Tensor.zeros(1, T_i, cfg.gdp_n_qk_heads, cfg.gdp_num_householder, cfg.gdp_v_head_dim, dtype=dtypes.float32, device=self.device).realize()
        b_b = Tensor.zeros(1, T_i, cfg.gdp_n_qk_heads, cfg.gdp_num_householder, dtype=dtypes.float32, device=self.device).realize()
        d_b = Tensor.zeros(1, T_i, cfg.gdp_n_qk_heads, dtype=dtypes.float32, device=self.device).realize()
        cw_b = Tensor.zeros(1, self.d_tot, T_i + self.conv_pad, dtype=dtypes.float32, device=self.device).realize()
        self._hip_verify_static[key] = (k_b, v_b, b_b, d_b, cw_b)

  def _get_jit_commit_linear(self, T_ver: int, kmod: Any) -> TinyJit:
    j = self._jit_commit_linear.get(T_ver)
    if j is None:
      gdp_layers = sorted(self.conv_states.keys())
      @TinyJit
      def _fn(nk_u: UOp) -> tuple[Tensor, ...]:
        outs: list[Tensor] = []
        for li in gdp_layers:
          k_s, v_s, b_s, d_s, cw_s = self._hip_verify_static[(li, T_ver)]
          st, cs = kmod.amd_gdp_h3_rewind(
            self.recur_states[li],
            self._snap_recur[li],
            k_s,
            v_s,
            b_s,
            d_s,
            nk_u,
            conv_state=self.conv_states[li],
            saved_conv_win=cw_s,
            conv_ch_first=True,
          )
          outs.append(st)
          outs.append(cs)
        return tuple(outs)
      self._jit_commit_linear[T_ver] = j = _fn
    return j

  def _get_keep_idx_buf(self) -> _StaticInt32Buf:
    if self._keep_idx_buf is None:
      self._keep_idx_buf = _StaticInt32Buf((16,), self.device)
    return self._keep_idx_buf

  def _get_jit_commit_tree(self, T_ver: int, kmod: Any) -> TinyJit:
    j = self._jit_commit_tree.get(T_ver)
    if j is None:
      gdp_layers = sorted(self.conv_states.keys())
      ki_t = self._get_keep_idx_buf().tensor
      @TinyJit
      def _fn(nk_u: UOp) -> tuple[Tensor, ...]:
        outs: list[Tensor] = []
        for li in gdp_layers:
          k_s, v_s, b_s, d_s, cw_s = self._hip_verify_static[(li, T_ver)]
          st, cs = kmod.amd_gdp_h3_rewind(
            self.recur_states[li],
            self._snap_recur[li],
            k_s,
            v_s,
            b_s,
            d_s,
            nk_u,
            keep_indices=ki_t,
            conv_state=self.conv_states[li],
            saved_conv_win=cw_s,
            conv_ch_first=True,
          )
          outs.append(st)
          outs.append(cs)
        return tuple(outs)
      self._jit_commit_tree[T_ver] = j = _fn
    return j

  def _get_jit_compact_kv(self, kmod: Any) -> TinyJit:
    if self._jit_compact_kv is None:
      mqa_layers = sorted(self.key_cache.keys())
      ki_t = self._get_keep_idx_buf().tensor
      @TinyJit
      def _fn(sp_u: UOp, nk_u: UOp) -> tuple[Tensor, ...]:
        outs: list[Tensor] = []
        for li in mqa_layers:
          kidx_c = None if self.skip_indexer else self.indexer_k_cache.get(li)
          ck, cv, cki = kmod.amd_mqa_kv_compact(
            self.key_cache[li],
            self.value_cache[li],
            kidx_c,
            ki_t,
            sp_u,
            nk_u,
            T_max=16,
          )
          if cki is not None:
            outs.extend((ck, cv, cki))
          else:
            outs.extend((ck, cv))
        return tuple(outs)
      self._jit_compact_kv = _fn
    return self._jit_compact_kv

  def snapshot_for_verify(self) -> None:
    """Save pre-verify position & GDP states (zero GPU copies on RDNA3 — captured in-kernel!)."""
    self._snap_seen = self.seen_tokens
    self._hist_conv.clear()
    self._hist_recur.clear()
    self._hip_verify_kvbd.clear()
    self._last_verify_T = 0
    if is_rdna3_hip_device(self.device):
      # On RDNA3, `amd_gdp_conv1d_silu(..., saved_win=cw_b)` saves pre-verify conv_state in `cw_b[:,:,0:3]`
      # and `amd_gdp_h3_step(..., saved_S=_snap_recur[li])` saves pre-verify recur_state inside the verify graph!
      return
    for li in self.conv_states:
      if li not in self._snap_conv:
        self._snap_conv[li] = Tensor.zeros(1, self.d_tot, self.conv_pad, dtype=dtypes.float32, device=self.device).realize()
      self._snap_conv[li].assign(self.conv_states[li]).realize()
      if li not in self._snap_recur:
        self._snap_recur[li] = Tensor.zeros(
          *self.recur_states[li].shape, dtype=dtypes.float32, device=self.device
        ).realize()
      self._snap_recur[li].assign(self.recur_states[li]).realize()

  def commit_verify_step(
    self,
    accepted_node_idx: int,
    new_seen_tokens: int,
    *,
    accepted_path: Sequence[int] | None = None,
  ) -> None:
    """Commit accepted speculative verify path (1-Graph `@TinyJit` HIP rewind on RDNA3!)."""
    kmod = _try_import_kernels() if is_rdna3_hip_device(self.device) else None
    T_ver = int(self._last_verify_T)
    if accepted_node_idx < 0:
      if T_ver > 0 and kmod is not None and all((li, T_ver) in self._hip_verify_static for li in self.conv_states):
        self._get_jit_commit_linear(T_ver, kmod)(self._nk_uop.bind(0))
      else:
        for li in self.conv_states:
          if li in self._snap_conv:
            self.conv_states[li].assign(self._snap_conv[li]).realize()
          if li in self._snap_recur:
            self.recur_states[li].assign(self._snap_recur[li]).realize()
    else:
      path = list(accepted_path) if accepted_path is not None else list(range(accepted_node_idx + 1))
      n_keep = len(path)
      is_linear = (path == list(range(n_keep)))
      if (
        T_ver > 0
        and is_linear
        and kmod is not None
        and all((li, T_ver) in self._hip_verify_static for li in self.conv_states)
      ):
        # FAST PATH: ONE `@TinyJit` HCQGraph rewinds ALL 32 GDP layers' `recur_state` + `conv_state`!
        self._get_jit_commit_linear(T_ver, kmod)(self._nk_uop.bind(n_keep))
      elif (
        T_ver > 0
        and not is_linear
        and kmod is not None
        and all((li, T_ver) in self._hip_verify_static for li in self.conv_states)
      ):
        # FAST TREE PATH: ONE `@TinyJit` HCQGraph rewinds ALL 32 GDP layers along `accepted_path`!
        pad_path = list(path) + [0] * (16 - len(path))
        self._get_keep_idx_buf().write(pad_path)
        self._get_jit_commit_tree(T_ver, kmod)(self._nk_uop.bind(n_keep))
      else:
        keep_idx_t = None if is_linear else Tensor(path, dtype=dtypes.int32, device=self.device)
        to_run: list[Tensor] = []
        for li in self.conv_states:
          if li in self._hist_conv and accepted_node_idx < len(self._hist_conv[li]):
            to_run.append(self.conv_states[li].assign(self._hist_conv[li][accepted_node_idx]))
          if li in self._hip_verify_kvbd and kmod is not None:
            k_s, v_s, b_s, d_s = self._hip_verify_kvbd[li]
            to_run.append(
              kmod.amd_gdp_h3_rewind(
                self.recur_states[li], self._snap_recur[li], k_s, v_s, b_s, d_s,
                n_keep, keep_indices=keep_idx_t,
              )
            )
          elif li in self._hist_recur and accepted_node_idx < len(self._hist_recur[li]):
            to_run.append(self.recur_states[li].assign(self._hist_recur[li][accepted_node_idx]))
        if to_run:
          Tensor.realize(*to_run)
    self.seen_tokens = int(new_seen_tokens)
    self._hist_conv.clear()
    self._hist_recur.clear()
    self._hip_verify_kvbd.clear()
    self._last_verify_T = 0

  def compact_kv_branch(self, base_pos: int, accepted_rel_indices: Sequence[int]) -> None:
    """Gather accepted non-contiguous tree KV slots back into `[base_pos .. base_pos + n_acc - 1]`."""
    n_acc = len(accepted_rel_indices)
    if n_acc == 0:
      return
    if list(accepted_rel_indices) == list(range(n_acc)):
      return  # Already contiguous prefix!
    kmod = _try_import_kernels() if is_rdna3_hip_device(self.device) else None
    if kmod is not None and hasattr(kmod, "amd_mqa_kv_compact") and n_acc <= 16:
      pad_path = [int(i) for i in accepted_rel_indices] + [0] * (16 - n_acc)
      self._get_keep_idx_buf().write(pad_path)
      self._get_jit_compact_kv(kmod)(self._sp_compact_uop.bind(int(base_pos)), self._nk_uop.bind(n_acc))
      return
    src_idx = Tensor([base_pos + i for i in accepted_rel_indices], dtype=dtypes.int32, device=self.device)
    for li in self.key_cache:
      k_sel = self.key_cache[li][:, src_idx, :].contiguous()
      v_sel = self.value_cache[li][:, src_idx, :].contiguous()
      self.key_cache[li][:, base_pos : base_pos + n_acc, :].assign(k_sel).realize()
      self.value_cache[li][:, base_pos : base_pos + n_acc, :].assign(v_sel).realize()
      if li in self.indexer_k_cache:
        ki_sel = self.indexer_k_cache[li][:, src_idx, :].contiguous()
        self.indexer_k_cache[li][:, base_pos : base_pos + n_acc, :].assign(ki_sel).realize()


# ---------------------------------------------------------------------------
# Layer Components
# ---------------------------------------------------------------------------
class NemoChonkGDPModule:
  """Gated DeltaProduct (GDP) linear attention with P=3 Householder updates per token."""

  def __init__(
    self,
    config: NemoChonkTextConfig,
    layer_idx: int,
    q_proj: Exl3Linear,
    k_proj: Exl3Linear,
    v_proj: Exl3Linear,
    o_gate_proj: Exl3Linear,
    o_proj: Exl3Linear,
    A_log: Tensor,        # [24] f32
    dt_bias: Tensor,      # [24] f32
    conv1d: Tensor,       # [16896, 4] f32
    beta_proj: Tensor,    # [72, 3072] f16/f32
    decay_proj: Tensor,   # [24, 3072] f16/f32
    o_norm: Tensor,       # [1536] f32
    use_hip_kernels: bool = True,
  ):
    self.config = config
    self.layer_idx = layer_idx
    self.H = config.gdp_n_qk_heads        # 24
    self.P = config.gdp_num_householder   # 3
    self.Dk = config.gdp_qk_head_dim      # 128
    self.Dv = config.gdp_v_head_dim       # 64
    self.W = config.gdp_conv_kernel_size  # 4
    self.d_q = self.H * self.Dk           # 3072
    self.d_k = self.H * self.P * self.Dk  # 9216
    self.d_v = self.H * self.P * self.Dv  # 4608
    self.d_o = self.H * self.Dv           # 1536
    self.d_tot = self.d_q + self.d_k + self.d_v  # 16896

    self.q_proj = q_proj
    self.k_proj = k_proj
    self.v_proj = v_proj
    self.o_gate_proj = o_gate_proj
    self.o_proj = o_proj
    self.A_log = A_log.cast(dtypes.float32).realize()
    self.neg_exp_A = (-self.A_log.exp()).realize()
    self.dt_bias = dt_bias.cast(dtypes.float32).realize()
    self.conv1d = conv1d.cast(dtypes.float32).realize()
    self.beta_proj = beta_proj
    self.decay_proj = decay_proj
    self.o_norm = o_norm.cast(dtypes.float32).realize()
    self.use_hip_kernels = bool(use_hip_kernels)
    self._kmod = _try_import_kernels() if use_hip_kernels else None

  def _proj_fp16_f32(self, x: Tensor, w: Tensor) -> Tensor:
    lead = x.shape[:-1]
    if (
      self._kmod is not None
      and hasattr(self._kmod, "amd_fp16_gemv_f32")
      and x.dtype == dtypes.float16
      and w.dtype == dtypes.float16
      and is_rdna3_hip_device(str(x.device))
      and all(isinstance(s, int) for s in lead)
    ):
      n_tok = 1
      for s in lead:
        n_tok *= int(s)
      if 1 <= n_tok <= 16 and int(x.shape[-1]) % 64 == 0:
        return self._kmod.amd_fp16_gemv_f32(x, w)
    if x.dtype == dtypes.float16 and w.dtype == dtypes.float16:
      return x.matmul(w.T, dtype=dtypes.float32)
    return x.cast(dtypes.float32).linear(w.cast(dtypes.float32).T)

  def _causal_conv1d_silu(
    self,
    qkv: Tensor,  # [1, T, 16896] f32
    cache: NemoChonkCache,
    *,
    parent_idx: Sequence[int] | None = None,
    record_history: bool = False,
  ) -> Tensor:
    """Causal depthwise conv1d (W=4) + SiLU with chain or arbitrary tree parent_idx support."""
    T = int(qkv.shape[1])
    pad_len = self.W - 1  # 3
    conv_state = cache.conv_states[self.layer_idx]  # [1, 16896, 3] f32

    if parent_idx is None:
      # Standard contiguous sequence (T=1 decode, prefill, or chain verify)
      x_ch = qkv.permute(0, 2, 1)  # [1, 16896, T]
      x_full = Tensor.cat(conv_state, x_ch, dim=2)  # [1, 16896, T+3]
      if T == 1:
        # [1, 16896, 4] * [1, 16896, 4] -> [1, 16896, 1]
        conv_out = (x_full * self.conv1d.unsqueeze(0)).sum(axis=2, keepdim=True)
      else:
        # Exact sliding dot product across W=4 taps (avoids conv2d lowering overhead for W=4!)
        w0 = self.conv1d[:, 0].reshape(1, self.d_tot, 1)
        w1 = self.conv1d[:, 1].reshape(1, self.d_tot, 1)
        w2 = self.conv1d[:, 2].reshape(1, self.d_tot, 1)
        w3 = self.conv1d[:, 3].reshape(1, self.d_tot, 1)
        conv_out = (
          x_full[:, :, 0:T] * w0
          + x_full[:, :, 1 : T + 1] * w1
          + x_full[:, :, 2 : T + 2] * w2
          + x_full[:, :, 3 : T + 3] * w3
        )
      conv_silu = conv_out.silu().permute(0, 2, 1)  # [1, T, 16896]
      new_conv = x_full[:, :, T : T + pad_len].contiguous()
      if record_history:
        hist = [x_full[:, :, t + 1 : t + 1 + pad_len].contiguous() for t in range(T)]
        upd = conv_state.assign(new_conv)
        Tensor.realize(conv_silu, upd, *hist)
        cache._hist_conv[self.layer_idx] = hist
      else:
        upd = conv_state.assign(new_conv)
        Tensor.realize(conv_silu, upd)
      return conv_silu

    # Arbitrary tree verify (DDTree): node t inherits conv_state from parent_idx[t] (-1 => root conv_state)
    hist_c: list[Tensor] = []
    outs: list[Tensor] = []
    w_u = self.conv1d.unsqueeze(0)  # [1, 16896, 4]
    for t in range(T):
      p = int(parent_idx[t])
      prev_c = conv_state if p < 0 else hist_c[p]  # [1, 16896, 3]
      xt = qkv[:, t : t + 1, :].permute(0, 2, 1)  # [1, 16896, 1]
      win = Tensor.cat(prev_c, xt, dim=2)  # [1, 16896, 4]
      yt = (win * w_u).sum(axis=2)  # [1, 16896]
      outs.append(yt)
      hist_c.append(win[:, :, 1:].contiguous().realize())
    if record_history:
      cache._hist_conv[self.layer_idx] = hist_c
    conv_state.assign(hist_c[-1]).realize()
    return Tensor.stack(*outs, dim=1).silu()  # [1, T, 16896]

  def forward_jit_body(
    self,
    x: Tensor,  # [1, T, 3072]
    cache: NemoChonkCache,
    sp_u: Any,
    *,
    record_history: bool = False,
    tree_parent_t: Tensor | None = None,
    n_tok_sym: Any = None,
    inplace_conv: bool = False,
  ) -> tuple[Tensor, list[Tensor]]:
    """`@TinyJit`-capturable GDP forward returning `(u_mix, side_effects)` with zero internal `.realize()`."""
    assert self._kmod is not None and is_rdna3_hip_device(str(x.device))
    T_i = int(x.shape[1])
    x_dt = x.dtype
    side: list[Tensor] = []

    q0 = self.q_proj(x, n_tok_sym=n_tok_sym).cast(dtypes.float32)
    k0 = self.k_proj(x, n_tok_sym=n_tok_sym).cast(dtypes.float32)
    v0 = self.v_proj(x, n_tok_sym=n_tok_sym).cast(dtypes.float32)
    z = self.o_gate_proj(x, n_tok_sym=n_tok_sym).cast(dtypes.float32)
    a = self._proj_fp16_f32(x, self.decay_proj)
    b = self._proj_fp16_f32(x, self.beta_proj)

    conv_state = cache.conv_states[self.layer_idx]
    cw_b = cache._hip_verify_static[(self.layer_idx, T_i)][4] if record_history else None
    if self.Dk == 128 and self.Dv == 64 and hasattr(self._kmod, "amd_gdp_conv_qkv_norm"):
      q, k, v = self._kmod.amd_gdp_conv_qkv_norm(
        q0, k0, v0, self.conv1d, conv_state,
        H=self.H, P=self.P, Dk=self.Dk, Dv=self.Dv,
        saved_win=cw_b, tree_parent=tree_parent_t,
        n_tok_sym=n_tok_sym, inplace=inplace_conv,
      )
    else:
      qkv = Tensor.cat(q0, k0, v0, dim=-1)  # [1, T, 16896]
      conv_silu = self._kmod.amd_gdp_conv1d_silu(
        qkv, self.conv1d, conv_state, saved_win=cw_b, tree_parent=tree_parent_t,
      )
      q = conv_silu[:, :, : self.d_q].reshape(1, T_i, self.H, self.Dk)
      k = conv_silu[:, :, self.d_q : self.d_q + self.d_k].reshape(1, T_i, self.H, self.P, self.Dk)
      v = conv_silu[:, :, self.d_q + self.d_k :].reshape(1, T_i, self.H, self.P, self.Dv)
      q = q * ((q * q).sum(axis=-1, keepdim=True) + 1e-6).rsqrt() * (self.Dk ** -0.5)
      k = k * ((k * k).sum(axis=-1, keepdim=True) + 1e-6).rsqrt()

    if hasattr(self._kmod, "amd_gdp_beta_decay"):
      beta, decay = self._kmod.amd_gdp_beta_decay(
        a, b, self.neg_exp_A, self.dt_bias,
        H=self.H, P=self.P, decay_lower_bound=self.config.gdp_decay_lower_bound,
        n_tok_sym=n_tok_sym,
      )
    else:
      beta = b.reshape(1, T_i, self.H, self.P).sigmoid()
      g = self.neg_exp_A.reshape(1, 1, self.H) * softplus_f32(a + self.dt_bias.reshape(1, 1, self.H))
      if self.config.gdp_decay_lower_bound is not None:
        g = g.maximum(float(self.config.gdp_decay_lower_bound))
      decay = g.exp()

    saved_S = cache._snap_recur[self.layer_idx] if record_history else None
    o = self._kmod.amd_gdp_h3_step(
      q, k, v, beta, decay, cache.recur_states[self.layer_idx],
      start_pos=sp_u, saved_S=saved_S, tree_parent=tree_parent_t,
      n_tok_sym=n_tok_sym,
    )
    if record_history:
      k_b, v_b, b_b, d_b, _ = cache._hip_verify_static[(self.layer_idx, T_i)]
      side.extend([
        k_b.assign(k.contiguous()),
        v_b.assign(v.contiguous()),
        b_b.assign(beta.contiguous()),
        d_b.assign(decay.contiguous()),
      ])
    u = self._kmod.amd_gdp_mamba2_norm_gate(
      o, z.reshape(1, T_i, self.H, self.Dv), self.o_norm,
      eps=self.config.rms_norm_eps, out_dtype=x_dt, n_tok_sym=n_tok_sym,
    )
    return self.o_proj(u, n_tok_sym=n_tok_sym), side

  def __call__(
    self,
    x: Tensor,  # [1, T, 3072]
    cache: NemoChonkCache,
    *,
    parent_idx: Sequence[int] | None = None,
    record_history: bool = False,
  ) -> Tensor:
    B, T, _ = x.shape
    assert int(B) == 1
    T_i = int(T)
    x_dt = x.dtype

    use_hip = (self._kmod is not None and is_rdna3_hip_device(str(x.device)))
    if not (use_hip and parent_idx is None and not record_history):
      x = x.realize()

    q0 = self.q_proj(x).cast(dtypes.float32)
    k0 = self.k_proj(x).cast(dtypes.float32)
    v0 = self.v_proj(x).cast(dtypes.float32)
    z = self.o_gate_proj(x).cast(dtypes.float32)
    a = self._proj_fp16_f32(x, self.decay_proj)  # [1, T, 24]
    b = self._proj_fp16_f32(x, self.beta_proj)   # [1, T, 72]

    if (
      use_hip
      and parent_idx is None
      and not record_history
      and self.Dk == 128
      and self.Dv == 64
      and hasattr(self._kmod, "amd_gdp_conv_qkv_norm")
    ):
      q, k, v = self._kmod.amd_gdp_conv_qkv_norm(
        q0, k0, v0, self.conv1d, cache.conv_states[self.layer_idx],
        H=self.H, P=self.P, Dk=self.Dk, Dv=self.Dv,
      )
    else:
      qkv = Tensor.cat(q0, k0, v0, dim=-1)  # [1, T, 16896]
      if use_hip and parent_idx is None and not record_history and hasattr(self._kmod, "amd_gdp_conv1d_silu"):
        conv_out = self._kmod.amd_gdp_conv1d_silu(qkv, self.conv1d, cache.conv_states[self.layer_idx])
      else:
        conv_out = self._causal_conv1d_silu(qkv, cache, parent_idx=parent_idx, record_history=record_history)

      q_tilde = conv_out[:, :, : self.d_q]
      k_tilde = conv_out[:, :, self.d_q : self.d_q + self.d_k]
      v_tilde = conv_out[:, :, self.d_q + self.d_k :]

      q = q_tilde.reshape(1, T_i, self.H, self.Dk)
      k = k_tilde.reshape(1, T_i, self.H, self.P, self.Dk)
      v = v_tilde.reshape(1, T_i, self.H, self.P, self.Dv)
      # L2 normalize q and k in FP32 (eps=1e-6), scale q by Dk^-0.5
      q = q * ((q * q).sum(axis=-1, keepdim=True) + 1e-6).rsqrt() * (self.Dk ** -0.5)
      k = k * ((k * k).sum(axis=-1, keepdim=True) + 1e-6).rsqrt()

    if use_hip and hasattr(self._kmod, "amd_gdp_beta_decay"):
      beta, decay = self._kmod.amd_gdp_beta_decay(
        a, b, self.neg_exp_A, self.dt_bias,
        H=self.H, P=self.P, decay_lower_bound=self.config.gdp_decay_lower_bound,
      )
    else:
      beta = b.reshape(1, T_i, self.H, self.P).sigmoid()
      g = self.neg_exp_A.reshape(1, 1, self.H) * softplus_f32(a + self.dt_bias.reshape(1, 1, self.H))
      if self.config.gdp_decay_lower_bound is not None:
        g = g.maximum(float(self.config.gdp_decay_lower_bound))
      decay = g.exp()  # [1, T, H]

    state = cache.recur_states[self.layer_idx]  # [1, H, Dv, Dk] f32

    # Fast RDNA3 fused HIP kernel path (supports T=1..16 decode, chain/DDTree verify + snapshot, & prefill T>=1!)
    if (
      self._kmod is not None
      and hasattr(self._kmod, "amd_gdp_h3_step")
      and is_rdna3_hip_device(str(x.device))
    ):
      saved_S = cache._snap_recur.get(self.layer_idx) if record_history else None
      tree_p = (
        Tensor([int(p) for p in parent_idx], dtype=dtypes.int32, device=x.device)
        if parent_idx is not None
        else None
      )
      o = self._kmod.amd_gdp_h3_step(
        q, k, v, beta, decay, state,
        start_pos=cache.seen_tokens,
        saved_S=saved_S,
        tree_parent=tree_p,
      )
      if record_history:
        Tensor.realize(k, v, beta, decay)
        cache._hip_verify_kvbd[self.layer_idx] = (k, v, beta, decay)
      u = self._kmod.amd_gdp_mamba2_norm_gate(
        o, z.reshape(1, T_i, self.H, self.Dv), self.o_norm,
        eps=self.config.rms_norm_eps, out_dtype=x_dt,
      )
      return self.o_proj(u)

    # Exact Householder P=3 recurrence (supports chain, prefill, and arbitrary DDTree parent_idx!)
    outputs: list[Tensor] = []
    hist_r: list[Tensor] = []
    for t in range(T_i):
      if parent_idx is not None:
        p = int(parent_idx[t])
        cur_state = state if p < 0 else hist_r[p]
      else:
        cur_state = state
      cur_state = cur_state * decay[:, t, :].reshape(1, self.H, 1, 1)
      for p_i in range(self.P):
        kt = k[:, t, :, p_i, :]  # [1, H, Dk]
        vt = v[:, t, :, p_i, :]  # [1, H, Dv]
        bt = beta[:, t, :, p_i].reshape(1, self.H, 1)  # [1, H, 1]
        pred = (cur_state * kt.unsqueeze(2)).sum(axis=-1)  # [1, H, Dv]
        delta = (vt - pred) * bt
        cur_state = cur_state + delta.unsqueeze(-1) * kt.unsqueeze(2)
      qt = q[:, t, :, :]  # [1, H, Dk]
      ot = (cur_state * qt.unsqueeze(2)).sum(axis=-1)  # [1, H, Dv]
      outputs.append(ot)
      if record_history or parent_idx is not None:
        cur_state = cur_state.contiguous().realize()
        hist_r.append(cur_state)
      if parent_idx is None:
        state = cur_state

    if record_history:
      cache._hist_recur[self.layer_idx] = hist_r
    cache.recur_states[self.layer_idx].assign(hist_r[-1] if parent_idx is not None else state.contiguous()).realize()

    o = Tensor.stack(*outputs, dim=1)  # [1, T, H, Dv]
    # Mamba2-style gated per-head RMSNorm (norm_before_gate = False)
    u = o * z.reshape(1, T_i, self.H, self.Dv).silu()
    u = u * ((u * u).mean(axis=-1, keepdim=True) + self.config.rms_norm_eps).rsqrt()
    u = (u.reshape(1, T_i, self.d_o) * self.o_norm).cast(x_dt)
    return self.o_proj(u)


class NemoChonkSparseMQAModule:
  """NoPE Multi-Query Attention (H=16, Hkv=1, D=256) with DeepSeek-style DSA Lightning Indexer."""

  def __init__(
    self,
    config: NemoChonkTextConfig,
    layer_idx: int,
    q_proj: Exl3Linear,
    k_proj: Exl3Linear,
    v_proj: Exl3Linear,
    o_proj: Exl3Linear,
    indexer_q_input_norm_w: Tensor,
    indexer_q_input_norm_b: Tensor,
    indexer_wq_b: Tensor,          # [512, 3072]
    indexer_wk: Tensor,            # [128, 3072]
    indexer_k_norm_w: Tensor,
    indexer_k_norm_b: Tensor,
    indexer_weights_proj: Tensor,  # [4, 3072]
    use_hip_kernels: bool = True,
  ):
    self.config = config
    self.layer_idx = layer_idx
    self.num_heads = config.num_attention_heads  # 16
    self.head_dim = config.head_dim              # 256
    self.scale = self.head_dim ** -0.5           # 0.0625
    self.dsa_topk = config.dsa_topk              # 2048
    self.dsa_n_heads = config.dsa_n_heads        # 4
    self.dsa_head_dim = config.dsa_head_dim      # 128
    self.dsa_norm_eps = config.dsa_norm_eps      # 1e-6
    self.dsa_weight_scale = (self.dsa_head_dim * self.dsa_n_heads) ** -0.5

    self.q_proj = q_proj
    self.k_proj = k_proj
    self.v_proj = v_proj
    self.o_proj = o_proj
    self.idx_q_norm_w = indexer_q_input_norm_w.cast(dtypes.float32).realize()
    self.idx_q_norm_b = indexer_q_input_norm_b.cast(dtypes.float32).realize()
    self.idx_wq_b = indexer_wq_b
    self.idx_wk = indexer_wk
    self.idx_k_norm_w = indexer_k_norm_w.cast(dtypes.float32).realize()
    self.idx_k_norm_b = indexer_k_norm_b.cast(dtypes.float32).realize()
    self.idx_w_proj = indexer_weights_proj
    self._kmod = _try_import_kernels() if use_hip_kernels else None

  def forward_jit_body(
    self,
    x: Tensor,  # [1, T, 3072]
    cache: NemoChonkCache,
    sp_u: Any,
    kl_u: Any,
    *,
    is_sparse: bool = False,
    tree_mask_u32_t: Tensor | None = None,
    n_tok_sym: Any = None,
  ) -> tuple[Tensor, list[Tensor]]:
    """`@TinyJit`-capturable Sparse MQA forward using 1-kernel `amd_mqa_kv_scatter` + `amd_dsa_mqa_nope_decode`."""
    assert self._kmod is not None and is_rdna3_hip_device(str(x.device))
    T_i = int(x.shape[1])
    x_dt = x.dtype

    q = self.q_proj(x, n_tok_sym=n_tok_sym).reshape(1, T_i, self.num_heads, self.head_dim)
    k_new = self.k_proj(x, n_tok_sym=n_tok_sym).reshape(1, T_i, self.head_dim)
    v_new = self.v_proj(x, n_tok_sym=n_tok_sym).reshape(1, T_i, self.head_dim)
    use_idx = (not getattr(cache, "skip_indexer", False)) and (self.layer_idx in cache.indexer_k_cache)
    if is_sparse and not use_idx:
      raise RuntimeError("is_sparse=True requires DSA indexer_k_cache (set skip_indexer=False)")
    if use_idx:
      if T_i > 16 and x.dtype == dtypes.float16 and self.idx_wk.dtype == dtypes.float16:
        k_idx_raw = x.matmul(self.idx_wk.T, dtype=dtypes.float32)
      else:
        k_idx_raw = x.cast(dtypes.float32).linear(self.idx_wk.cast(dtypes.float32).T)
      k_idx_new: Tensor | None = layer_norm(k_idx_raw, self.idx_k_norm_w, self.idx_k_norm_b, self.dsa_norm_eps).cast(cache.kv_dtype)
      kidx_cache_t: Tensor | None = cache.indexer_k_cache[self.layer_idx]
    else:
      k_idx_new = None
      kidx_cache_t = None

    ck, cv, cki = self._kmod.amd_mqa_kv_scatter(
      cache.key_cache[self.layer_idx],
      cache.value_cache[self.layer_idx],
      kidx_cache_t,
      k_new.cast(cache.kv_dtype),
      v_new.cast(cache.kv_dtype),
      k_idx_new,
      sp_u,
      n_tok_sym=n_tok_sym,
    )
    kv_outs: list[Tensor] = [ck, cv, cki] if cki is not None else [ck, cv]
    ck4 = ck.reshape(1, 1, cache.max_context, self.head_dim)
    cv4 = cv.reshape(1, 1, cache.max_context, self.head_dim)
    if is_sparse and T_i > 16:
      # Chunk DSA indexer + topk(2048) + sparse MQA(split_c=1) in 32-token slices so scratch stays < 3 MiB!
      q_in = layer_norm(x.cast(dtypes.float32), self.idx_q_norm_w, self.idx_q_norm_b, self.dsa_norm_eps)
      if self.idx_wq_b.dtype == dtypes.float16:
        q_idx = q_in.cast(dtypes.float16).matmul(self.idx_wq_b.T, dtype=dtypes.float32).reshape(
          1, T_i, self.dsa_n_heads, self.dsa_head_dim
        )
      else:
        q_idx = q_in.linear(self.idx_wq_b.cast(dtypes.float32).T).reshape(1, T_i, self.dsa_n_heads, self.dsa_head_dim)
      if x.dtype == dtypes.float16 and self.idx_w_proj.dtype == dtypes.float16:
        w_idx_raw = x.matmul(self.idx_w_proj.T, dtype=dtypes.float32)
      else:
        w_idx_raw = x.cast(dtypes.float32).linear(self.idx_w_proj.cast(dtypes.float32).T)
      attn_chunks: list[Tensor] = []
      for c0 in range(0, T_i, 32):
        c1 = min(T_i, c0 + 32)
        idx_scores_c = self._kmod.amd_dsa_idx_score(
          q_idx[:, c0:c1].contiguous(), cki, w_idx_raw[:, c0:c1].contiguous(),
          sp_u, kl_u, w_scale=self.dsa_weight_scale, tree_mask_u32=tree_mask_u32_t, sp_offset=c0,
        )
        _, topk_pos_c = idx_scores_c.topk(self.dsa_topk, dim=-1)
        attn_c = self._kmod.amd_dsa_mqa_nope_decode(
          q[:, c0:c1].contiguous(), ck4, cv4, sp_u, kl_u,
          topk_idx=topk_pos_c.cast(dtypes.int32), split_c=1, out_dtype=x_dt, tree_mask_u32=tree_mask_u32_t,
          sp_offset=c0,
        )
        attn_chunks.append(attn_c)
      attn_out = Tensor.cat(*attn_chunks, dim=1).reshape(1, T_i, self.num_heads * self.head_dim)
      return self.o_proj(attn_out, n_tok_sym=n_tok_sym), kv_outs

    topk_idx_t: Tensor | None = None
    if is_sparse:
      q_in = layer_norm(x.cast(dtypes.float32), self.idx_q_norm_w, self.idx_q_norm_b, self.dsa_norm_eps)
      q_idx = q_in.linear(self.idx_wq_b.cast(dtypes.float32).T).reshape(1, T_i, self.dsa_n_heads, self.dsa_head_dim)
      w_idx_raw = x.cast(dtypes.float32).linear(self.idx_w_proj.cast(dtypes.float32).T)
      idx_scores = self._kmod.amd_dsa_idx_score(
        q_idx, cki, w_idx_raw, sp_u, kl_u, w_scale=self.dsa_weight_scale, tree_mask_u32=tree_mask_u32_t,
      )
      _, topk_pos = idx_scores.topk(self.dsa_topk, dim=-1)
      topk_idx_t = topk_pos.cast(dtypes.int32)
    attn_out = self._kmod.amd_dsa_mqa_nope_decode(
      q, ck4, cv4, sp_u, kl_u, topk_idx=topk_idx_t, out_dtype=x_dt, tree_mask_u32=tree_mask_u32_t,
      n_tok_sym=n_tok_sym,
    ).reshape(1, T_i, self.num_heads * self.head_dim)
    return self.o_proj(attn_out, n_tok_sym=n_tok_sym), kv_outs

  def __call__(
    self,
    x: Tensor,  # [1, T, 3072]
    cache: NemoChonkCache,
    *,
    tree_mask: Tensor | None = None,  # Optional [T, T] bool/0-1 mask for DDTree verify
  ) -> Tensor:
    B, T, _ = x.shape
    assert int(B) == 1
    T_i = int(T)
    x_dt = x.dtype
    past_len = cache.seen_tokens
    kv_len = past_len + T_i
    assert kv_len <= cache.max_context, f"Context {kv_len} exceeds max_context {cache.max_context}"

    q = self.q_proj(x).reshape(1, T_i, self.num_heads, self.head_dim)
    k_new = self.k_proj(x).reshape(1, T_i, self.head_dim)
    v_new = self.v_proj(x).reshape(1, T_i, self.head_dim)

    # DSA indexer key
    k_idx_raw = x.cast(dtypes.float32).linear(self.idx_wk.cast(dtypes.float32).T)
    k_idx_new = layer_norm(k_idx_raw, self.idx_k_norm_w, self.idx_k_norm_b, self.dsa_norm_eps).cast(cache.kv_dtype)

    # Update pre-allocated KV + indexer caches in-place
    cache.key_cache[self.layer_idx][:, past_len:kv_len, :].assign(k_new.cast(cache.kv_dtype)).realize()
    cache.value_cache[self.layer_idx][:, past_len:kv_len, :].assign(v_new.cast(cache.kv_dtype)).realize()
    cache.indexer_k_cache[self.layer_idx][:, past_len:kv_len, :].assign(k_idx_new).realize()

    k_all = cache.key_cache[self.layer_idx][:, :kv_len, :]     # [1, kv_len, 256]
    v_all = cache.value_cache[self.layer_idx][:, :kv_len, :]   # [1, kv_len, 256]

    # Fast RDNA3 NoPE MQA decode kernel for T in 1..16 (both dense <=2048 AND sparse >2048 with DSA indexer!)
    if (
      self._kmod is not None
      and hasattr(self._kmod, "amd_dsa_mqa_nope_decode")
      and is_rdna3_hip_device(str(x.device))
      and 1 <= T_i <= 16
      and tree_mask is None
    ):
      cache_k4 = cache.key_cache[self.layer_idx].reshape(1, 1, cache.max_context, self.head_dim)
      cache_v4 = cache.value_cache[self.layer_idx].reshape(1, 1, cache.max_context, self.head_dim)
      topk_idx_t: Tensor | None = None
      if kv_len > self.dsa_topk:
        q_in = layer_norm(x.cast(dtypes.float32), self.idx_q_norm_w, self.idx_q_norm_b, self.dsa_norm_eps)
        q_idx = q_in.linear(self.idx_wq_b.cast(dtypes.float32).T).reshape(1, T_i, self.dsa_n_heads, self.dsa_head_dim)
        w_idx_raw = x.cast(dtypes.float32).linear(self.idx_w_proj.cast(dtypes.float32).T)
        idx_scores = self._kmod.amd_dsa_idx_score(
          q_idx, cache.indexer_k_cache[self.layer_idx], w_idx_raw,
          past_len, kv_len, w_scale=self.dsa_weight_scale,
        )
        _, topk_pos = idx_scores[:, :, :kv_len].topk(self.dsa_topk, dim=-1)
        topk_idx_t = topk_pos.cast(dtypes.int32)
      attn_out = self._kmod.amd_dsa_mqa_nope_decode(
        q, cache_k4, cache_v4, past_len, kv_len,
        topk_idx=topk_idx_t, out_dtype=x_dt,
      ).reshape(1, T_i, self.num_heads * self.head_dim)
      return self.o_proj(attn_out)

    # Exact attention (supports prefill, T=1, chain, DDTree tree_mask, and DSA top-2048!)
    # q_f: [1, H, T, D], k_f: [1, 1, kv_len, D], v_f: [1, 1, kv_len, D]
    q_f = q.permute(0, 2, 1, 3).cast(dtypes.float32)
    k_f = k_all.unsqueeze(1).cast(dtypes.float32)
    v_f = v_all.unsqueeze(1).cast(dtypes.float32)

    scores = q_f.matmul(k_f.permute(0, 1, 3, 2)) * self.scale  # [1, H, T, kv_len]

    # Build causal (or tree) mask [T, kv_len]
    if T_i > 1 or tree_mask is not None:
      if tree_mask is not None:
        # Past tokens [0..past_len-1] always allowed; [past_len..kv_len-1] governed by tree_mask [T, T]
        if past_len > 0:
          past_ok = Tensor.ones(T_i, past_len, dtype=dtypes.bool, device=x.device)
          allowed = Tensor.cat(past_ok, tree_mask.cast(dtypes.bool), dim=1)
        else:
          allowed = tree_mask.cast(dtypes.bool)
      else:
        q_pos = Tensor.arange(past_len, kv_len).to(x.device).reshape(T_i, 1)
        k_pos = Tensor.arange(0, kv_len).to(x.device).reshape(1, kv_len)
        allowed = k_pos <= q_pos
    else:
      allowed = None

    # DSA Lightning Indexer top-k selection when kv_len > dsa_topk
    if kv_len > self.dsa_topk:
      q_in = layer_norm(x.cast(dtypes.float32), self.idx_q_norm_w, self.idx_q_norm_b, self.dsa_norm_eps)
      q_idx = q_in.linear(self.idx_wq_b.cast(dtypes.float32).T).reshape(1, T_i, self.dsa_n_heads, self.dsa_head_dim)
      w_idx = x.cast(dtypes.float32).linear(self.idx_w_proj.cast(dtypes.float32).T) * self.dsa_weight_scale
      k_idx_all = cache.indexer_k_cache[self.layer_idx][:, :kv_len, :].cast(dtypes.float32)
      # dot: [T, H_idx, kv_len]
      dot = q_idx[0].matmul(k_idx_all[0].T)  # [T, H_idx, kv_len]
      idx_scores = (dot.relu() * w_idx[0].unsqueeze(-1)).sum(axis=1)  # [T, kv_len]
      if allowed is not None:
        idx_scores = allowed.where(idx_scores, -1e9)
      # Select top-k positions per query token
      _, topk_pos = idx_scores.topk(self.dsa_topk, dim=-1)  # [T, dsa_topk]
      # Build sparse allowed mask via scatter / threshold (exact topk gather!)
      # Gather top-k K and V directly: much faster than dense [H, T, kv_len] softmax!
      k_flat = k_all[0]  # [kv_len, D]
      v_flat = v_all[0]  # [kv_len, D]
      # topk_pos: [T, topk]
      k_sel = k_flat[topk_pos].cast(dtypes.float32)  # [T, topk, D]
      v_sel = v_flat[topk_pos].cast(dtypes.float32)  # [T, topk, D]
      # q_t: [T, H, D] @ k_sel^T [T, D, topk] -> [T, H, topk]
      q_t = q[0].cast(dtypes.float32)
      sp_scores = q_t.matmul(k_sel.permute(0, 2, 1)) * self.scale
      if allowed is not None:
        # Mask any invalid entries that leaked into top-k (when allowed_count < dsa_topk)
        al_sel = allowed.gather(1, topk_pos)  # [T, topk]
        sp_scores = al_sel.unsqueeze(1).where(sp_scores, -1e9)
      probs = sp_scores.softmax(axis=-1)  # [T, H, topk]
      attn_out = probs.matmul(v_sel).reshape(1, T_i, self.num_heads * self.head_dim)
      return self.o_proj(attn_out.cast(x_dt))

    if allowed is not None:
      scores = allowed.reshape(1, 1, T_i, kv_len).where(scores, -1e9)
    probs = scores.softmax(axis=-1)
    attn_out = probs.matmul(v_f).permute(0, 2, 1, 3).reshape(1, T_i, self.num_heads * self.head_dim)
    return self.o_proj(attn_out.cast(x_dt))


class NemoChonkDenseFFNModule:
  def __init__(self, w1: Exl3Linear, w2: Exl3Linear, clamp_scale: float = 16.0):
    self.w1 = w1
    self.w2 = w2
    self.clamp_scale = float(clamp_scale)

  def __call__(self, x: Tensor, *, n_tok_sym: Any = None) -> Tensor:
    return self.w2(clamped_relu2(self.w1(x, n_tok_sym=n_tok_sym), self.clamp_scale), n_tok_sym=n_tok_sym)


class NemoChonkShortcutMoEModule:
  """Latent Shortcut MoE with 3-tier async NVMe prefetching overlapping the mixer!"""

  def __init__(
    self,
    config: NemoChonkTextConfig,
    moe_layer_idx: int,
    shortcut_reader: WideResidualReader,
    shortcut_pre_norm: Tensor,
    gate: Tensor,                 # [512, 3072] f32
    router_biases: Tensor,        # [512] f32
    routed_down_proj: Exl3Linear, # 3072 -> 768
    routed_expert_norm: Tensor,   # [768] f32
    routed_up_proj: Exl3Linear,   # 768 -> 3072
    shared_w1: Exl3Linear,        # 3072 -> 4096
    shared_w2: Exl3Linear,        # 4096 -> 3072
    expert_cache: ExpertCacheProtocol,
    vram_device: str = "AMD:0",
    ram_device: str = "AMD:1",
    use_hip_kernels: bool = True,
  ):
    self.config = config
    self.moe_layer_idx = int(moe_layer_idx)
    self.top_k = config.moe_num_experts_per_tok  # 10
    self.routed_scale = float(config.moe_routed_scale)  # 3.16
    self.clamp_scale = float(config.squared_relu_tanh_clamp_scale)  # 16.0
    self.router_bias_space = config.moe_router_bias_space
    self.latent_dim = config.moe_expert_latent_dim  # 768
    self.expert_hidden = config.moe_expert_hidden_dim  # 4096

    self.shortcut_reader = shortcut_reader
    self.shortcut_pre_norm = shortcut_pre_norm.cast(dtypes.float32).realize()
    # Checkpoint stores gate.weight natively in F16 — keeping it in F16 frees 88 MB VRAM and halves router GEMM BW!
    self.gate = gate.cast(dtypes.float16).realize()
    self.router_biases = router_biases.cast(dtypes.float32).realize()
    self.routed_down_proj = routed_down_proj
    self.routed_expert_norm = routed_expert_norm.cast(dtypes.float32).realize()
    self.routed_up_proj = routed_up_proj
    self.shared_w1 = shared_w1
    self.shared_w2 = shared_w2

    self.expert_cache = expert_cache
    self.vram_device = vram_device
    self.ram_device = ram_device
    self._kmod = _try_import_kernels() if use_hip_kernels else None

    # Live per-layer telemetry
    self.stat_t0_hits = 0
    self.stat_t1_hits = 0
    self.stat_t2_misses = 0
    self.stat_nvme_wait_ms = 0.0

  def route_logits(self, x_sc: Tensor) -> Tensor:
    """Compute `[..., 512]` fp32 router logits via Wave32 `fdot2` FP16 GEMV when eligible."""
    lead = x_sc.shape[:-1]
    if (
      self._kmod is not None
      and hasattr(self._kmod, "amd_fp16_gemv_f32")
      and x_sc.dtype == dtypes.float16
      and self.gate.dtype == dtypes.float16
      and is_rdna3_hip_device(str(x_sc.device))
      and all(isinstance(s, int) for s in lead)
    ):
      n_tok = 1
      for s in lead:
        n_tok *= int(s)
      if 1 <= n_tok <= 16 and int(x_sc.shape[-1]) % 64 == 0:
        return self._kmod.amd_fp16_gemv_f32(x_sc, self.gate)
    if x_sc.dtype == dtypes.float16 and self.gate.dtype == dtypes.float16:
      return x_sc.matmul(self.gate.T, dtype=dtypes.float32)
    return x_sc.cast(dtypes.float32).linear(self.gate.cast(dtypes.float32).T)

  def prepare_routed_async(self, streams_pre: Tensor) -> MoEDispatchPlan:
    """Phase 1 (BEFORE mixer): route from `streams_pre`, project `z_in`, fire async NVMe prefetch!"""
    T_i = int(streams_pre.shape[1])
    x_sc = self.shortcut_reader.read_norm(streams_pre, self.shortcut_pre_norm, self.config.rms_norm_eps)

    router_logits = self.route_logits(x_sc)  # [1, T, 512]
    router_scores = router_logits.sigmoid()
    if self.router_bias_space == "score":
      sel_scores = router_scores + self.router_biases
    elif self.router_bias_space == "logit":
      sel_scores = router_logits + self.router_biases
    else:
      raise ValueError(f"Unsupported router_bias_space={self.router_bias_space!r}")

    _, topk_idx_t = sel_scores.topk(self.top_k, dim=-1)  # [1, T, 10] int32
    topk_w_raw = router_scores.gather(-1, topk_idx_t)     # [1, T, 10]
    topk_w_t = (topk_w_raw / topk_w_raw.sum(axis=-1, keepdim=True).maximum(1e-20)) * self.routed_scale
    topk_w_t = topk_w_t.reshape(T_i, self.top_k).contiguous()

    z_in_t = self.routed_down_proj(x_sc).reshape(T_i, self.latent_dim).contiguous()

    # Realize router + z_in together in ONE fused GPU step, then immediately launch O_DIRECT NVMe reads!
    Tensor.realize(topk_idx_t, topk_w_t, z_in_t)
    topk_idx_flat = [int(v) for v in topk_idx_t.reshape(T_i * self.top_k).to("CPU").tolist()]
    t_start = time.perf_counter()
    t0_slots, t1_slots, t2_slots, handle = self.expert_cache.prepare_layer_async(
      self.moe_layer_idx, topk_idx_flat
    )
    n_t0 = sum(1 for s in t0_slots if s >= 0)
    n_t1 = sum(1 for s in t1_slots if s >= 0)
    n_t2 = sum(1 for s in t2_slots if s >= 0)
    self.stat_t0_hits += n_t0
    self.stat_t1_hits += n_t1
    self.stat_t2_misses += n_t2

    return MoEDispatchPlan(
      moe_layer_idx=self.moe_layer_idx,
      n_tok=T_i,
      top_k=self.top_k,
      topk_idx_flat=topk_idx_flat,
      topk_w_t=topk_w_t,
      z_in_t=z_in_t,
      tier0_slots=t0_slots,
      tier1_slots=t1_slots,
      tier2_slots=t2_slots,
      n_t0_active=n_t0,
      n_t1_active=n_t1,
      n_t2_active=n_t2,
      prefetch_handle=handle,
      t_prefetch_start=t_start,
    )

  def _run_tier_experts(
    self,
    z_in: Tensor,        # [T, 768] on tier_dev
    weights: Tensor,     # [T, 10] f32 on tier_dev
    bank: Tensor,        # uint8 [n_slots, slot_bytes] on tier_dev
    slots: list[int],    # len T * 10, -1 = skip
    tier_dev: str,
    k_bits: int = 3,
  ) -> Tensor:
    T_i = int(z_in.shape[0])
    if self._kmod is not None and hasattr(self._kmod, "rdna3_exl3_sqrelu_moe_decode"):
      kw = {"k_bits": int(k_bits)} if int(k_bits) != 3 else {}
      if T_i <= 16:
        slots_t = Tensor(slots, dtype=dtypes.int32, device=tier_dev).reshape(T_i, self.top_k)
        return self._kmod.rdna3_exl3_sqrelu_moe_decode(
          z_in, slots_t, weights, bank, clamp_scale=self.clamp_scale, **kw,
        )
      # Chunk prefill T > 16 into <= 16-token micro-batches for the Wave32 dedup kernel
      parts: list[Tensor] = []
      for s0 in range(0, T_i, 16):
        s1 = min(T_i, s0 + 16)
        sl_chunk = slots[s0 * self.top_k : s1 * self.top_k]
        if all(x < 0 for x in sl_chunk):
          parts.append(Tensor.zeros(s1 - s0, self.latent_dim, dtype=dtypes.float32, device=tier_dev))
        else:
          st = Tensor(sl_chunk, dtype=dtypes.int32, device=tier_dev).reshape(s1 - s0, self.top_k)
          parts.append(
            self._kmod.rdna3_exl3_sqrelu_moe_decode(
              z_in[s0:s1].contiguous(), st, weights[s0:s1].contiguous(), bank, clamp_scale=self.clamp_scale, **kw,
            )
          )
      return Tensor.cat(*parts, dim=0)
    raise RuntimeError(
      "rdna3_nemochonk_kernels.rdna3_exl3_sqrelu_moe_decode is required for EXL3 MoE execution"
    )

  def finish_after_mixer(self, plan: MoEDispatchPlan, x_shared: Tensor) -> Tensor:
    """Phase 2 (AFTER mixer): shared FFN + Tier-0 + Tier-1, THEN wait NVMe + Tier-2!"""
    T_i = plan.n_tok
    x_dt = x_shared.dtype

    # 1. Shared expert on AMD:0 (overlaps with in-flight NVMe reads!)
    u_shared = self.shared_w2(clamped_relu2(self.shared_w1(x_shared), self.clamp_scale))

    z_accum: Tensor | None = None

    # 2. Tier-0 VRAM routed experts on AMD:0 (overlaps with in-flight NVMe reads!)
    if plan.n_t0_active > 0 and self.expert_cache.tier0_bank is not None:
      z0 = self._run_tier_experts(
        plan.z_in_t, plan.topk_w_t, self.expert_cache.tier0_bank, plan.tier0_slots, self.vram_device,
        k_bits=int(getattr(self.expert_cache, "tier0_k_bits", 3)),
      )
      z_accum = z0

    # Transfer tiny z_in [T, 768] + topk_w [T, 10] to AMD:1 once if either Tier-1 or Tier-2 is active
    z_in_ram: Tensor | None = None
    w_ram: Tensor | None = None
    if plan.n_t1_active > 0 or plan.n_t2_active > 0:
      if self.ram_device == self.vram_device:
        z_in_ram = plan.z_in_t
        w_ram = plan.topk_w_t
      else:
        z_in_ram = plan.z_in_t.to(self.ram_device).contiguous()
        w_ram = plan.topk_w_t.to(self.ram_device).contiguous()

    # 3. Tier-1 DDR5 routed experts on AMD:1 (STILL overlapping with in-flight NVMe reads!)
    z_ram_accum: Tensor | None = None
    if plan.n_t1_active > 0 and self.expert_cache.tier1_bank is not None:
      assert z_in_ram is not None and w_ram is not None
      z_ram_accum = self._run_tier_experts(
        z_in_ram, w_ram, self.expert_cache.tier1_bank, plan.tier1_slots, self.ram_device,
        k_bits=int(getattr(self.expert_cache, "host_k_bits", 3)),
      )

    # Flush mixer + shared FFN + Tier-0 + Tier-1 onto AMD:0 & AMD:1 NOW so GPU compute truly overlaps
    # with the in-flight background O_DIRECT / io_uring NVMe reads before we block in wait_prefetch!
    to_overlap: list[Tensor] = [u_shared]
    if z_accum is not None:
      to_overlap.append(z_accum)
    if z_ram_accum is not None:
      to_overlap.append(z_ram_accum)
    if z_in_ram is not None:
      to_overlap.append(z_in_ram)
    if w_ram is not None:
      to_overlap.append(w_ram)
    if plan.n_t2_active > 0:
      Tensor.realize(*to_overlap)

    # 4. Wait for NVMe prefetch to finish landing in Tier-2 staging ring, then run Tier-2 experts on AMD:1
    if plan.prefetch_handle is not None:
      wait_ms = float(self.expert_cache.wait_prefetch(plan.prefetch_handle))
      self.stat_nvme_wait_ms += wait_ms
    if plan.n_t2_active > 0 and self.expert_cache.tier2_bank is not None:
      assert z_in_ram is not None and w_ram is not None
      z2 = self._run_tier_experts(
        z_in_ram, w_ram, self.expert_cache.tier2_bank, plan.tier2_slots, self.ram_device,
        k_bits=int(getattr(self.expert_cache, "host_k_bits", 3)),
      )
      z_ram_accum = z2 if z_ram_accum is None else (z_ram_accum + z2)

    # Realize AMD:1 output BEFORE releasing/promoting bounce slots so GPU never races with NVMe reuse!
    if z_ram_accum is not None:
      z_ram_accum = z_ram_accum.realize()
    if plan.prefetch_handle is not None and hasattr(self.expert_cache, "finish_layer"):
      self.expert_cache.finish_layer(plan.prefetch_handle)

    # 5. Reduce Tier-0 + (Tier-1 + Tier-2) on AMD:0 (only T * 768 * 4 B = 3 KB transfer!)
    if z_ram_accum is not None:
      z_ram_on_vram = z_ram_accum if self.ram_device == self.vram_device else z_ram_accum.to(self.vram_device)
      z_accum = z_ram_on_vram if z_accum is None else (z_accum + z_ram_on_vram)
    if z_accum is None:
      z_accum = Tensor.zeros(T_i, self.latent_dim, dtype=dtypes.float32, device=self.vram_device)

    z_out = rms_norm(
      z_accum.cast(x_dt).reshape(1, T_i, self.latent_dim),
      self.routed_expert_norm,
      self.config.rms_norm_eps,
    )
    u_routed = self.routed_up_proj(z_out)
    return u_routed + u_shared


class NemoChonkDecoderLayerModule:
  def __init__(
    self,
    layer_idx: int,
    mixer_type: str,
    ffn_type: str,
    attn_reader: WideResidualReader,
    attn_writer: WideResidualWriter,
    attention_norm: Tensor,
    mixer: NemoChonkGDPModule | NemoChonkSparseMQAModule,
    ffn_reader: WideResidualReader | None = None,
    ffn_writer: WideResidualWriter | None = None,
    ffn_norm: Tensor | None = None,
    ffn: NemoChonkDenseFFNModule | NemoChonkShortcutMoEModule | None = None,
    rms_norm_eps: float = 1e-5,
  ):
    self.layer_idx = layer_idx
    self.mixer_type = mixer_type
    self.ffn_type = ffn_type
    self.attn_reader = attn_reader
    self.attn_writer = attn_writer
    self.attention_norm = attention_norm.cast(dtypes.float32).realize()
    self.mixer = mixer
    self.ffn_reader = ffn_reader
    self.ffn_writer = ffn_writer
    self.ffn_norm = ffn_norm.cast(dtypes.float32).realize() if ffn_norm is not None else None
    self.ffn = ffn
    self.rms_norm_eps = float(rms_norm_eps)

  def __call__(
    self,
    streams: Tensor,  # [1, T, 3, 3072]
    cache: NemoChonkCache,
    *,
    parent_idx: Sequence[int] | None = None,
    tree_mask: Tensor | None = None,
    record_gdp_history: bool = False,
  ) -> Tensor:
    streams_pre = streams

    # >>> ASYNC LOOKAHEAD: On all 28 MoE layers, route & fire O_DIRECT NVMe reads BEFORE the mixer! <<<
    moe_plan: MoEDispatchPlan | None = None
    if self.ffn_type == "moe":
      assert isinstance(self.ffn, NemoChonkShortcutMoEModule)
      moe_plan = self.ffn.prepare_routed_async(streams_pre)

    # 1. Mixer branch (GDP or Sparse MQA) — runs concurrently with NVMe prefetch!
    x_mix = self.attn_reader.read_norm(streams_pre, self.attention_norm, self.rms_norm_eps)
    if self.mixer_type == "gdp":
      assert isinstance(self.mixer, NemoChonkGDPModule)
      u_mix = self.mixer(x_mix, cache, parent_idx=parent_idx, record_history=record_gdp_history)
    else:
      assert isinstance(self.mixer, NemoChonkSparseMQAModule)
      u_mix = self.mixer(x_mix, cache, tree_mask=tree_mask)
    streams_mid = self.attn_writer(streams_pre, u_mix)
    if self.ffn_type == "moe":
      streams_mid = streams_mid.realize()

    # 2. Optional FFN / Shortcut MoE branch
    if self.ffn_type == "none":
      return streams_mid

    assert self.ffn_reader is not None and self.ffn_writer is not None and self.ffn_norm is not None
    x_ffn = self.ffn_reader.read_norm(streams_mid, self.ffn_norm, self.rms_norm_eps)
    if self.ffn_type == "dense":
      assert isinstance(self.ffn, NemoChonkDenseFFNModule)
      u_ffn = self.ffn(x_ffn)
    else:
      assert isinstance(self.ffn, NemoChonkShortcutMoEModule) and moe_plan is not None
      u_ffn = self.ffn.finish_after_mixer(moe_plan, x_ffn)

    return self.ffn_writer(streams_mid, u_ffn)


# ---------------------------------------------------------------------------
# Top-Level NemoChonk-Nano-95B-A7B Text Model
# ---------------------------------------------------------------------------
class NemoChonkTextModel:
  def __init__(
    self,
    config: NemoChonkTextConfig,
    embed_tokens: Exl3TokenEmbedding,
    layers: list[NemoChonkDecoderLayerModule],
    wide_residual_readout: WideResidualReader,
    final_norm: Tensor,
    lm_head: Exl3Linear,
    expert_cache: ExpertCacheProtocol,
    *,
    vram_device: str = "AMD:0",
    ram_device: str = "AMD:1",
    target_layer_ids: tuple[int, ...] = (4, 12, 20, 28, 36),
    tap_after_layer: bool = True,
    tap_mode: str = "stream_mean",
    use_hcq_jit: bool = True,
  ):
    self.config = config
    self.embed_tokens = embed_tokens
    self.layers = layers
    self.wide_residual_readout = wide_residual_readout
    self.final_norm = final_norm.cast(dtypes.float32).realize()
    self.lm_head = lm_head
    self.expert_cache = expert_cache
    self.vram_device = vram_device
    self.ram_device = ram_device
    self.target_layer_ids = tuple(int(i) for i in target_layer_ids)
    self.tap_after_layer = bool(tap_after_layer)
    self.tap_mode = str(tap_mode)
    self.use_hcq_jit = bool(use_hcq_jit)

    # Static `@TinyJit` HCQGraph caches (keyed by T / layer / mode)
    # ZERO cross-device HCQGraphs: AMD:0 and AMD:1 run independently & concurrently via tiny host-pinned buffers!
    self._tok_bufs: dict[int, _StaticInt32Buf] = {}
    self._topk_out_bufs: dict[int, _StaticInt32Buf] = {}
    self._spec_topk_bufs: dict[tuple[int, int, int], _StaticInt32Buf] = {}
    self._t0_slot_bufs: dict[int, _StaticInt32Buf] = {}
    self._t1_slot_bufs: dict[int, _StaticInt32Buf] = {}
    self._t2_slot_bufs: dict[int, _StaticInt32Buf] = {}
    self._tree_par_bufs: dict[int, _StaticInt32Buf] = {}
    self._tree_mask_bufs: dict[int, _StaticInt32Buf] = {}
    self._xchg_bufs: dict[int, dict[str, _StaticHostBuf]] = {}
    self._sp_uop = UOp.variable("nc_sp", 0, 1_048_575)
    self._kl_uop = UOp.variable("nc_kl", 1, 1_048_576)
    self._prefill_kv_len_uop = UOp.variable("nc_kv_len", 1, 1_048_576)
    self._prefill_toks_uops: dict[int, UOp] = {}
    self._prefill_ntiles_uops: dict[int, UOp] = {}
    self._prefill_taps_io_bufs: dict[int, _StaticHostBuf] = {}
    self._prefill_z0_bufs: dict[int, Tensor] = {}
    self._prefill_grp_bufs: dict[tuple[int, str, str, int, int], dict[str, Any]] = {}
    self._jit_embed: dict[int, TinyJit] = {}
    self._jit_head: dict[tuple[int, bool, bool], TinyJit] = {}
    self._jit_taps_cat: dict[int, TinyJit] = {}
    self._jit_nonmoe: dict[tuple[int, int, bool, bool], TinyJit] = {}
    self._jit_nonmoe_run: dict[tuple[int, tuple[int, ...], int, int, bool, bool, bool], TinyJit] = {}
    self._jit_moe_prep: dict[tuple[int, int, int, int, int], TinyJit] = {}
    self._jit_moe_a0: dict[tuple[int, int, bool, bool], TinyJit] = {}
    self._jit_moe_a1_t1: dict[int, TinyJit] = {}
    self._jit_moe_a1_t2_add: dict[int, TinyJit] = {}
    self._jit_moe_a1_t2_only: dict[int, TinyJit] = {}
    self._jit_moe_epi: dict[tuple[int, int, bool], TinyJit] = {}
    self._jit_moe_epi_next_prep: dict[tuple[int, int, int, int, int, int], TinyJit] = {}
    self._jit_prefill_embed: dict[int, TinyJit] = {}
    self._jit_prefill_nonmoe_run: dict[tuple[int, tuple[int, ...], int, int, bool, tuple[tuple[int, int], ...]], TinyJit] = {}
    self._jit_prefill_moe_prep: dict[tuple[int, int], TinyJit] = {}
    self._jit_prefill_moe_a0: dict[tuple[int, int, int, bool], TinyJit] = {}
    self._jit_prefill_moe_t0_grp: dict[tuple[int, int, int, bool], TinyJit] = {}
    self._jit_prefill_moe_a1_grp_set: dict[tuple[int, int, int], TinyJit] = {}
    self._jit_prefill_moe_a1_grp_add: dict[tuple[int, int, int], TinyJit] = {}
    self._jit_prefill_moe_epi: dict[tuple[int, int, int, int], TinyJit] = {}
    self._jit_prefill_head_last_argmax: dict[int, TinyJit] = {}
    self._moe_layers: list[NemoChonkDecoderLayerModule] = [l for l in layers if l.ffn_type == "moe"]
    self._moe_pos_by_layer: dict[int, int] = {l.layer_idx: i for i, l in enumerate(self._moe_layers)}
    self.spec_prefetch_depth: int = 0
    self.spec_prefetch_topk: int = 10
    self.spec_prefetch_max_reads: int = 24
    self.fuse_epi_next_prep: bool = False
    self.fuse_nonmoe_groups: bool = True
    self.fuse_nonmoe_next_prep: bool = True
    self.moe_slot_bound: int | None = None
    self.defer_spec_heat: bool = False
    self._last_verify_topk: list[tuple[int, int, list[int]]] = []
    self.profile_phases: bool = False
    self.phase_ms: dict[str, float] = {}
    self.phase_steps: int = 0

  def reset_phase_profile(self) -> None:
    self.phase_ms = {
      "embed": 0.0,
      "nonmoe": 0.0,
      "moe_prep": 0.0,
      "moe_cpu_plan": 0.0,
      "moe_mix": 0.0,
      "nvme_wait": 0.0,
      "moe_t2": 0.0,
      "moe_epi": 0.0,
      "head_taps": 0.0,
    }
    self.phase_steps = 0

  def phase_profile_summary(self) -> dict[str, float]:
    n = max(1, self.phase_steps)
    return {k: v / n for k, v in self.phase_ms.items()}

  def _get_slot_bufs(self, T: int) -> tuple[_StaticInt32Buf, _StaticInt32Buf, _StaticInt32Buf]:
    top_k = self.config.moe_num_experts_per_tok
    if T not in self._t0_slot_bufs:
      self._t0_slot_bufs[T] = _StaticInt32Buf((T, top_k), self.vram_device)
      self._t1_slot_bufs[T] = _StaticInt32Buf((T, top_k), self.ram_device)
      self._t2_slot_bufs[T] = _StaticInt32Buf((T, top_k), self.ram_device)
    return self._t0_slot_bufs[T], self._t1_slot_bufs[T], self._t2_slot_bufs[T]

  def _get_jit_embed(self, T: int) -> TinyJit:
    j = self._jit_embed.get(T)
    if j is None:
      stream_dt = dtypes.float32 if self.config.residual_in_fp32 else dtypes.float16
      S = self.config.wide_residual_num_streams
      D = self.config.hidden_size
      @TinyJit
      def _fn(tok_t: Tensor) -> Tensor:
        x_emb = self.embed_tokens(tok_t)
        return x_emb.cast(stream_dt).unsqueeze(2).expand(1, T, S, D).contiguous()
      self._jit_embed[T] = j = _fn
    return j

  def _get_jit_head(self, T: int, last_only: bool, greedy_argmax: bool = False) -> TinyJit:
    key = (T, last_only, greedy_argmax)
    j = self._jit_head.get(key)
    if j is None:
      kmod = _try_import_kernels() if is_rdna3_hip_device(self.vram_device) else None
      @TinyJit
      def _fn(streams: Tensor) -> Tensor:
        h_out = self.wide_residual_readout.read_norm(streams, self.final_norm, self.config.rms_norm_eps)
        h_l = h_out[:, -1:, :].contiguous() if (last_only and T > 1) else h_out
        n_hl = 1 if (last_only and T > 1) else T
        if (
          greedy_argmax
          and kmod is not None
          and hasattr(kmod, "rdna3_exl3_lmhead_argmax")
          and 4 <= n_hl <= 16
          and self.lm_head.in_features % 128 == 0
          and self.lm_head.out_features % 128 == 0
        ):
          return kmod.rdna3_exl3_lmhead_argmax(
            h_l,
            self.lm_head.trellis,
            self.lm_head.suh,
            self.lm_head.svh,
            self.lm_head.K,
            self.lm_head.out_features,
            self.lm_head.in_features,
            nt=False,
          )
        logits = self.lm_head(h_l)
        if greedy_argmax:
          if kmod is not None and hasattr(kmod, "amd_vocab_argmax"):
            return kmod.amd_vocab_argmax(logits[0])
          return logits[0].argmax(axis=-1).contiguous()
        return logits
      self._jit_head[key] = j = _fn
    return j

  def _tap_read_logit(self, li: int) -> Tensor | None:
    mode = self.tap_mode
    if mode == "block_readout":
      if li + 1 < len(self.layers):
        return self.layers[li + 1].attn_reader.read_logit
      return self.wide_residual_readout.read_logit
    if mode == "final_readout":
      return self.wide_residual_readout.read_logit
    return None

  def _tap_norm_weight(self, li: int) -> Tensor | None:
    mode = self.tap_mode
    if mode == "block_readout":
      if li + 1 < len(self.layers):
        return self.layers[li + 1].attention_norm
      return self.final_norm
    if mode == "final_readout":
      return self.final_norm
    return None

  def _tap_project(self, li: int, s: Tensor) -> Tensor:
    mode = self.tap_mode
    if mode == "block_readout":
      if li + 1 < len(self.layers):
        nxt = self.layers[li + 1]
        return nxt.attn_reader.read_norm(s, nxt.attention_norm, nxt.rms_norm_eps)
      return self.wide_residual_readout.read_norm(s, self.final_norm, self.config.rms_norm_eps)
    if mode == "final_readout":
      return self.wide_residual_readout.read_norm(s, self.final_norm, self.config.rms_norm_eps)
    if mode == "stream0":
      return s[:, :, 0, :]
    return s.mean(axis=2)

  def _get_jit_taps_cat(self, T: int) -> TinyJit:
    j = self._jit_taps_cat.get(T)
    if j is None:
      tids = self.target_layer_ids
      assert len(tids) == 5, f"Expected 5 tap layers, got {len(tids)}"
      @TinyJit
      def _fn(s0: Tensor, s1: Tensor, s2: Tensor, s3: Tensor, s4: Tensor) -> Tensor:
        out = Tensor.cat(
          self._tap_project(tids[0], s0),
          self._tap_project(tids[1], s1),
          self._tap_project(tids[2], s2),
          self._tap_project(tids[3], s3),
          self._tap_project(tids[4], s4),
          dim=-1,
        )
        return (out if out.dtype == dtypes.float16 else out.cast(dtypes.float16)).contiguous()
      self._jit_taps_cat[T] = j = _fn
    return j

  def _get_tree_bufs(self, T: int) -> tuple[_StaticInt32Buf, _StaticInt32Buf]:
    if T not in self._tree_par_bufs:
      self._tree_par_bufs[T] = _StaticInt32Buf((T,), self.vram_device)
      self._tree_mask_bufs[T] = _StaticInt32Buf((T,), self.vram_device)
    return self._tree_par_bufs[T], self._tree_mask_bufs[T]

  def _get_jit_nonmoe(
    self, layer: NemoChonkDecoderLayerModule, cache: NemoChonkCache, T: int, rec: bool, is_sparse: bool, tree_mode: bool = False,
  ) -> TinyJit:
    key = (id(cache), layer.layer_idx, T, rec, is_sparse, tree_mode)
    j = self._jit_nonmoe.get(key)
    if j is None:
      tp_t, tm_t = self._get_tree_bufs(T) if tree_mode else (None, None)
      tp_ten = tp_t.tensor if tp_t is not None else None
      tm_ten = tm_t.tensor if tm_t is not None else None
      @TinyJit
      def _fn(streams: Tensor, sp_u: UOp, kl_u: UOp) -> tuple[Tensor, ...]:
        x_mix = layer.attn_reader.read_norm(streams, layer.attention_norm, layer.rms_norm_eps)
        if layer.mixer_type == "gdp":
          assert isinstance(layer.mixer, NemoChonkGDPModule)
          u_mix, side = layer.mixer.forward_jit_body(x_mix, cache, sp_u, record_history=rec, tree_parent_t=tp_ten)
        else:
          assert isinstance(layer.mixer, NemoChonkSparseMQAModule)
          u_mix, side = layer.mixer.forward_jit_body(x_mix, cache, sp_u, kl_u, is_sparse=is_sparse, tree_mask_u32_t=tm_ten)
        streams_mid = layer.attn_writer(streams, u_mix)
        if layer.ffn_type == "dense":
          assert layer.ffn_reader is not None and layer.ffn_writer is not None and layer.ffn_norm is not None
          assert isinstance(layer.ffn, NemoChonkDenseFFNModule)
          x_ffn = layer.ffn_reader.read_norm(streams_mid, layer.ffn_norm, layer.rms_norm_eps)
          u_ffn = layer.ffn(x_ffn)
          out = layer.ffn_writer(streams_mid, u_ffn)
        else:
          out = streams_mid
        return (out, *side)
      self._jit_nonmoe[key] = j = _fn
    return j

  def _get_jit_nonmoe_run(
    self,
    layers_run: list[NemoChonkDecoderLayerModule],
    cache: NemoChonkCache,
    T: int,
    rec: bool,
    is_sparse: bool,
    tree_mode: bool = False,
    next_moe_layer: NemoChonkDecoderLayerModule | None = None,
    spec_k: int = 0,
    spec_depth: int = 1,
  ) -> TinyJit:
    """Fused pure AMD:0 graph for consecutive non-MoE layers (e.g. 0-1-2, 38-39) + optional next MoE prep (+ L+1..D spec routers)!"""
    run_ids = tuple(l.layer_idx for l in layers_run)
    nm_id = next_moe_layer.layer_idx if next_moe_layer is not None else -1
    eff_depth = max(1, int(spec_depth)) if (next_moe_layer is not None and spec_k > 0) else 0
    fut_moes = self._future_moe_modules(nm_id, eff_depth) if eff_depth > 0 else []
    eff_sk = int(spec_k) if fut_moes else 0
    key = (id(cache), run_ids, nm_id, T, rec, is_sparse, tree_mode, eff_sk, eff_depth)
    j = self._jit_nonmoe_run.get(key)
    if j is None:
      tp_t, tm_t = self._get_tree_bufs(T) if tree_mode else (None, None)
      tp_ten = tp_t.tensor if tp_t is not None else None
      tm_ten = tm_t.tensor if tm_t is not None else None
      if next_moe_layer is not None:
        assert isinstance(next_moe_layer.ffn, NemoChonkShortcutMoEModule)
        nmoe = next_moe_layer.ffn
        topk_host_t = self._get_topk_out_buf(T).tensor
        spec_host_t = self._get_spec_topk_buf(T, eff_depth, eff_sk).tensor if eff_sk > 0 else None
        xchg = self._get_xchg_bufs(T)
        zin_host_t = xchg["zin_a0"].tensor
        w_host_t = xchg["w_a0"].tensor
      else:
        nmoe = None
        topk_host_t = spec_host_t = zin_host_t = w_host_t = None
      @TinyJit
      def _fn(streams: Tensor, sp_u: UOp, kl_u: UOp) -> tuple[Tensor, ...]:
        cur = streams
        sides: list[Tensor] = []
        for lyr in layers_run:
          x_mix = lyr.attn_reader.read_norm(cur, lyr.attention_norm, lyr.rms_norm_eps)
          if lyr.mixer_type == "gdp":
            assert isinstance(lyr.mixer, NemoChonkGDPModule)
            u_mix, side = lyr.mixer.forward_jit_body(x_mix, cache, sp_u, record_history=rec, tree_parent_t=tp_ten)
          else:
            assert isinstance(lyr.mixer, NemoChonkSparseMQAModule)
            u_mix, side = lyr.mixer.forward_jit_body(x_mix, cache, sp_u, kl_u, is_sparse=is_sparse, tree_mask_u32_t=tm_ten)
          sides.extend(side)
          streams_mid = lyr.attn_writer(cur, u_mix)
          if lyr.ffn_type == "dense":
            assert lyr.ffn_reader is not None and lyr.ffn_writer is not None and lyr.ffn_norm is not None
            assert isinstance(lyr.ffn, NemoChonkDenseFFNModule)
            x_ffn = lyr.ffn_reader.read_norm(streams_mid, lyr.ffn_norm, lyr.rms_norm_eps)
            u_ffn = lyr.ffn(x_ffn)
            cur = lyr.ffn_writer(streams_mid, u_ffn)
          else:
            cur = streams_mid
        if nmoe is not None:
          x_sc = nmoe.shortcut_reader.read_norm(cur, nmoe.shortcut_pre_norm, nmoe.config.rms_norm_eps)
          logits = nmoe.route_logits(x_sc)
          if nmoe._kmod is not None and hasattr(nmoe._kmod, "amd_router_topk"):
            tk_i32, tk_w = nmoe._kmod.amd_router_topk(
              logits, nmoe.router_biases,
              top_k=nmoe.top_k, bias_in_score=(nmoe.router_bias_space == "score"), routed_scale=nmoe.routed_scale,
            )
          else:
            scores = logits.sigmoid()
            sel = (scores + nmoe.router_biases) if nmoe.router_bias_space == "score" else (logits + nmoe.router_biases)
            _, topk_idx = sel.topk(nmoe.top_k, dim=-1)
            topk_w_raw = scores.gather(-1, topk_idx)
            tk_w = ((topk_w_raw / topk_w_raw.sum(axis=-1, keepdim=True).maximum(1e-20)) * nmoe.routed_scale).cast(dtypes.float32).reshape(T, nmoe.top_k)
            tk_i32 = topk_idx.cast(dtypes.int32).reshape(T * nmoe.top_k)
          z_in = nmoe.routed_down_proj(x_sc).cast(dtypes.float16).reshape(T, nmoe.latent_dim)
          assert topk_host_t is not None and w_host_t is not None and zin_host_t is not None
          sides.append(topk_host_t.assign(tk_i32))
          sides.append(w_host_t.assign(tk_w))
          sides.append(zin_host_t.assign(z_in))
          if spec_host_t is not None and fut_moes:
            sp_parts: list[Tensor] = []
            for fmoe in fut_moes:
              fx = fmoe.shortcut_reader.read_norm(cur, fmoe.shortcut_pre_norm, fmoe.config.rms_norm_eps)
              flog = fmoe.route_logits(fx)
              if fmoe._kmod is not None and hasattr(fmoe._kmod, "amd_router_topk"):
                ftk_i32, _ = fmoe._kmod.amd_router_topk(
                  flog, fmoe.router_biases,
                  top_k=eff_sk, bias_in_score=(fmoe.router_bias_space == "score"), routed_scale=fmoe.routed_scale,
                )
              else:
                fsc = flog.sigmoid()
                fsel = (fsc + fmoe.router_biases) if fmoe.router_bias_space == "score" else (flog + fmoe.router_biases)
                _, fidx = fsel.topk(eff_sk, dim=-1)
                ftk_i32 = fidx.cast(dtypes.int32).reshape(T * eff_sk)
              sp_parts.append(ftk_i32)
            if len(sp_parts) < eff_depth:
              sp_parts.append(Tensor.full(((eff_depth - len(sp_parts)) * T * eff_sk,), -1, dtype=dtypes.int32, device=cur.device))
            sides.append(spec_host_t.assign(Tensor.cat(*sp_parts, dim=0) if len(sp_parts) > 1 else sp_parts[0]))
        return (cur, *sides)
      self._jit_nonmoe_run[key] = j = _fn
    return j

  def _get_topk_out_buf(self, T: int) -> _StaticInt32Buf:
    b = self._topk_out_bufs.get(T)
    if b is None:
      b = _StaticInt32Buf((T * self.config.moe_num_experts_per_tok,), self.vram_device)
      self._topk_out_bufs[T] = b
    return b

  def _get_spec_topk_buf(self, T: int, n_fut: int, spec_k: int) -> _StaticInt32Buf:
    key = (T, n_fut, spec_k)
    b = self._spec_topk_bufs.get(key)
    if b is None:
      b = _StaticInt32Buf((n_fut * T * spec_k,), self.vram_device)
      self._spec_topk_bufs[key] = b
    return b

  def _future_moe_modules(self, layer_idx: int, spec_depth: int) -> list[NemoChonkShortcutMoEModule]:
    if spec_depth <= 0:
      return []
    mpos = self._moe_pos_by_layer.get(layer_idx)
    if mpos is None:
      return []
    out: list[NemoChonkShortcutMoEModule] = []
    for fl in self._moe_layers[mpos + 1 : mpos + 1 + spec_depth]:
      assert isinstance(fl.ffn, NemoChonkShortcutMoEModule)
      out.append(fl.ffn)
    return out

  def _get_xchg_bufs(self, T: int) -> dict[str, _StaticHostBuf]:
    d = self._xchg_bufs.get(T)
    if d is None:
      lat = self.config.moe_expert_latent_dim
      tk = self.config.moe_num_experts_per_tok
      same = (Device.canonicalize(self.ram_device) == Device.canonicalize(self.vram_device))
      zin_a0 = _StaticHostBuf((T, lat), dtypes.float16, self.vram_device)
      w_a0 = _StaticHostBuf((T, tk), dtypes.float32, self.vram_device)
      zram_a0 = _StaticHostBuf((T, lat), dtypes.float32, self.vram_device)
      if same:
        d = {"zin_a0": zin_a0, "w_a0": w_a0, "zram_a0": zram_a0, "zin_a1": zin_a0, "w_a1": w_a0, "zram_a1": zram_a0}
      else:
        d = {
          "zin_a0": zin_a0,
          "w_a0": w_a0,
          "zram_a0": zram_a0,
          "zin_a1": _StaticHostBuf((T, lat), dtypes.float16, self.ram_device),
          "w_a1": _StaticHostBuf((T, tk), dtypes.float32, self.ram_device),
          "zram_a1": _StaticHostBuf((T, lat), dtypes.float32, self.ram_device),
        }
      self._xchg_bufs[T] = d
    return d

  def _get_jit_moe_prep(
    self, layer: NemoChonkDecoderLayerModule, T: int, spec_depth: int = 0, spec_k: int = 10, fixed_spec_slots: int = 0
  ) -> TinyJit:
    future_moes = self._future_moe_modules(layer.layer_idx, spec_depth)
    n_fut = len(future_moes)
    slot_depth = max(n_fut, int(fixed_spec_slots)) if n_fut > 0 else 0
    key = (layer.layer_idx, T, n_fut, slot_depth, spec_k if n_fut > 0 else 0)
    j = self._jit_moe_prep.get(key)
    if j is None:
      assert isinstance(layer.ffn, NemoChonkShortcutMoEModule)
      moe = layer.ffn
      topk_host_t = self._get_topk_out_buf(T).tensor
      spec_host_t = self._get_spec_topk_buf(T, slot_depth, spec_k).tensor if n_fut > 0 else None
      xchg = self._get_xchg_bufs(T)
      zin_host_t = xchg["zin_a0"].tensor
      w_host_t = xchg["w_a0"].tensor
      @TinyJit
      def _fn(streams_pre: Tensor) -> tuple[Tensor, ...]:
        x_sc = moe.shortcut_reader.read_norm(streams_pre, moe.shortcut_pre_norm, moe.config.rms_norm_eps)
        logits = moe.route_logits(x_sc)
        if moe._kmod is not None and hasattr(moe._kmod, "amd_router_topk"):
          tk_i32, tk_w = moe._kmod.amd_router_topk(
            logits, moe.router_biases,
            top_k=moe.top_k, bias_in_score=(moe.router_bias_space == "score"), routed_scale=moe.routed_scale,
          )
        else:
          scores = logits.sigmoid()
          sel = (scores + moe.router_biases) if moe.router_bias_space == "score" else (logits + moe.router_biases)
          _, topk_idx = sel.topk(moe.top_k, dim=-1)
          topk_w_raw = scores.gather(-1, topk_idx)
          tk_w = ((topk_w_raw / topk_w_raw.sum(axis=-1, keepdim=True).maximum(1e-20)) * moe.routed_scale).cast(dtypes.float32).reshape(T, moe.top_k)
          tk_i32 = topk_idx.cast(dtypes.int32).reshape(T * moe.top_k)
        z_in = moe.routed_down_proj(x_sc).cast(dtypes.float16).reshape(T, moe.latent_dim)
        o_idx = topk_host_t.assign(tk_i32)
        o_w = w_host_t.assign(tk_w)
        o_z = zin_host_t.assign(z_in)
        if spec_host_t is not None:
          sp_parts: list[Tensor] = []
          for fmoe in future_moes:
            fx = fmoe.shortcut_reader.read_norm(streams_pre, fmoe.shortcut_pre_norm, fmoe.config.rms_norm_eps)
            flog = fmoe.route_logits(fx)
            if fmoe._kmod is not None and hasattr(fmoe._kmod, "amd_router_topk"):
              ftk_i32, _ = fmoe._kmod.amd_router_topk(
                flog, fmoe.router_biases,
                top_k=spec_k, bias_in_score=(fmoe.router_bias_space == "score"), routed_scale=fmoe.routed_scale,
              )
              sp_parts.append(ftk_i32)
            else:
              fsc = flog.sigmoid()
              fsel = (fsc + fmoe.router_biases) if fmoe.router_bias_space == "score" else (flog + fmoe.router_biases)
              _, fidx = fsel.topk(spec_k, dim=-1)
              sp_parts.append(fidx.cast(dtypes.int32).reshape(T * spec_k))
          if len(sp_parts) < slot_depth:
            sp_parts.append(Tensor.full(((slot_depth - len(sp_parts)) * T * spec_k,), -1, dtype=dtypes.int32, device=streams_pre.device))
          o_sp = spec_host_t.assign(Tensor.cat(*sp_parts, dim=0) if len(sp_parts) > 1 else sp_parts[0])
          return o_idx, o_w, o_z, o_sp
        return o_idx, o_w, o_z
      self._jit_moe_prep[key] = j = _fn
    return j

  def _get_jit_moe_a0(
    self, layer: NemoChonkDecoderLayerModule, cache: NemoChonkCache, T: int, rec: bool, is_sparse: bool, tree_mode: bool = False,
  ) -> TinyJit:
    """Pure AMD:0 graph: mixer + shared FFN + Tier-0 VRAM routed experts (overlaps AMD:1 + NVMe!)."""
    key = (id(cache), layer.layer_idx, T, rec, is_sparse, tree_mode)
    j = self._jit_moe_a0.get(key)
    if j is None:
      assert isinstance(layer.ffn, NemoChonkShortcutMoEModule)
      assert layer.ffn_reader is not None and layer.ffn_norm is not None
      moe = layer.ffn
      kmod = moe._kmod
      assert kmod is not None
      has_t0 = self.expert_cache.tier0_bank is not None
      tp_t, tm_t = self._get_tree_bufs(T) if tree_mode else (None, None)
      tp_ten = tp_t.tensor if tp_t is not None else None
      tm_ten = tm_t.tensor if tm_t is not None else None
      @TinyJit
      def _fn(
        streams_pre: Tensor,
        z_in: Tensor,
        topk_w: Tensor,
        t0_slots: Tensor,
        sp_u: UOp,
        kl_u: UOp,
      ) -> tuple[Tensor, ...]:
        x_mix = layer.attn_reader.read_norm(streams_pre, layer.attention_norm, layer.rms_norm_eps)
        if layer.mixer_type == "gdp":
          assert isinstance(layer.mixer, NemoChonkGDPModule)
          u_mix, side = layer.mixer.forward_jit_body(x_mix, cache, sp_u, record_history=rec, tree_parent_t=tp_ten)
        else:
          assert isinstance(layer.mixer, NemoChonkSparseMQAModule)
          u_mix, side = layer.mixer.forward_jit_body(x_mix, cache, sp_u, kl_u, is_sparse=is_sparse, tree_mask_u32_t=tm_ten)
        streams_mid = layer.attn_writer(streams_pre, u_mix)
        x_ffn = layer.ffn_reader.read_norm(streams_mid, layer.ffn_norm, layer.rms_norm_eps)
        u_shared = moe.shared_w2(clamped_relu2(moe.shared_w1(x_ffn), moe.clamp_scale))
        if has_t0:
          t0_kb = int(getattr(self.expert_cache, "tier0_k_bits", 3))
          t0_kw: dict[str, Any] = {"k_bits": t0_kb} if t0_kb != 3 else {}
          if self.moe_slot_bound is not None:
            t0_kw["n_slots"] = int(self.moe_slot_bound)
          z0 = kmod.rdna3_exl3_sqrelu_moe_decode(
            z_in, t0_slots, topk_w, self.expert_cache.tier0_bank, clamp_scale=moe.clamp_scale, **t0_kw,
          )
        else:
          z0 = Tensor.zeros(T, moe.latent_dim, dtype=dtypes.float32, device=self.vram_device)
        return (streams_mid, u_shared, z0, *side)
      self._jit_moe_a0[key] = j = _fn
    return j

  def _get_jit_moe_a1_t1(self, T: int) -> TinyJit:
    """Pure AMD:1 graph: Tier-1 DDR5 routed experts (shared across all 28 MoE layers!)."""
    j = self._jit_moe_a1_t1.get(T)
    if j is None:
      kmod = _try_import_kernels()
      assert kmod is not None and self.expert_cache.tier1_bank is not None
      clamp_s = float(self.config.squared_relu_tanh_clamp_scale)
      zram_a1_t = self._get_xchg_bufs(T)["zram_a1"].tensor
      h_kb = int(getattr(self.expert_cache, "host_k_bits", 3))
      h_kw: dict[str, Any] = {"k_bits": h_kb} if h_kb != 3 else {}
      if self.moe_slot_bound is not None:
        h_kw["n_slots"] = int(self.moe_slot_bound)
      @TinyJit
      def _fn(z_in_ram: Tensor, w_ram: Tensor, t1_slots: Tensor) -> Tensor:
        z1 = kmod.rdna3_exl3_sqrelu_moe_decode(
          z_in_ram, t1_slots, w_ram, self.expert_cache.tier1_bank,
          k_splits=2, y_slices=12, clamp_scale=clamp_s, nt=True, **h_kw,
        )
        return zram_a1_t.assign(z1)
      self._jit_moe_a1_t1[T] = j = _fn
    return j

  def _get_jit_moe_a1_t2_add(self, T: int) -> TinyJit:
    """Pure AMD:1 graph: Tier-2 NVMe bounce experts accumulated IN-PLACE onto `zram_a1`."""
    j = self._jit_moe_a1_t2_add.get(T)
    if j is None:
      kmod = _try_import_kernels()
      assert kmod is not None and self.expert_cache.tier2_bank is not None
      clamp_s = float(self.config.squared_relu_tanh_clamp_scale)
      zram_a1_t = self._get_xchg_bufs(T)["zram_a1"].tensor
      h_kb = int(getattr(self.expert_cache, "host_k_bits", 3))
      h_kw: dict[str, Any] = {"k_bits": h_kb} if h_kb != 3 else {}
      if self.moe_slot_bound is not None:
        h_kw["n_slots"] = int(self.moe_slot_bound)
      @TinyJit
      def _fn(z_in_ram: Tensor, w_ram: Tensor, t2_slots: Tensor) -> Tensor:
        z2 = kmod.rdna3_exl3_sqrelu_moe_decode(
          z_in_ram, t2_slots, w_ram, self.expert_cache.tier2_bank,
          k_splits=4, y_slices=12, clamp_scale=clamp_s, nt=True, **h_kw,
        )
        return zram_a1_t.assign(zram_a1_t + z2)
      self._jit_moe_a1_t2_add[T] = j = _fn
    return j

  def _get_jit_moe_a1_t2_only(self, T: int) -> TinyJit:
    """Pure AMD:1 graph: Tier-2 NVMe bounce experts when `n_t1 == 0`."""
    j = self._jit_moe_a1_t2_only.get(T)
    if j is None:
      kmod = _try_import_kernels()
      assert kmod is not None and self.expert_cache.tier2_bank is not None
      clamp_s = float(self.config.squared_relu_tanh_clamp_scale)
      zram_a1_t = self._get_xchg_bufs(T)["zram_a1"].tensor
      h_kb = int(getattr(self.expert_cache, "host_k_bits", 3))
      h_kw: dict[str, Any] = {"k_bits": h_kb} if h_kb != 3 else {}
      if self.moe_slot_bound is not None:
        h_kw["n_slots"] = int(self.moe_slot_bound)
      @TinyJit
      def _fn(z_in_ram: Tensor, w_ram: Tensor, t2_slots: Tensor) -> Tensor:
        z2 = kmod.rdna3_exl3_sqrelu_moe_decode(
          z_in_ram, t2_slots, w_ram, self.expert_cache.tier2_bank,
          k_splits=4, y_slices=12, clamp_scale=clamp_s, nt=True, **h_kw,
        )
        return zram_a1_t.assign(z2)
      self._jit_moe_a1_t2_only[T] = j = _fn
    return j

  def _get_jit_moe_epi(self, layer: NemoChonkDecoderLayerModule, T: int, with_ram: bool = True) -> TinyJit:
    """Pure AMD:0 epilogue graph: `(z0 [+ z_ram_a0]) -> rms_norm -> routed_up_proj -> ffn_writer`."""
    key = (layer.layer_idx, T, with_ram)
    j = self._jit_moe_epi.get(key)
    if j is None:
      assert isinstance(layer.ffn, NemoChonkShortcutMoEModule)
      assert layer.ffn_writer is not None
      moe = layer.ffn
      if with_ram:
        @TinyJit
        def _fn_r(streams_mid: Tensor, u_shared: Tensor, z0: Tensor, z_ram_a0: Tensor) -> Tensor:
          if moe._kmod is not None and hasattr(moe._kmod, "amd_add_rmsnorm") and is_rdna3_hip_device(str(z0.device)):
            z_out = moe._kmod.amd_add_rmsnorm(
              z0, z_ram_a0, moe.routed_expert_norm, eps=moe.config.rms_norm_eps, out_dtype=u_shared.dtype,
            )
          else:
            z_tot = z0 + z_ram_a0
            z_out = rms_norm(
              z_tot.cast(u_shared.dtype).reshape(1, T, moe.latent_dim),
              moe.routed_expert_norm,
              moe.config.rms_norm_eps,
            )
          u_routed = moe.routed_up_proj(z_out)
          return layer.ffn_writer(streams_mid, u_routed, update2=u_shared)
        self._jit_moe_epi[key] = j = _fn_r
      else:
        @TinyJit
        def _fn_nr(streams_mid: Tensor, u_shared: Tensor, z0: Tensor) -> Tensor:
          if moe._kmod is not None and hasattr(moe._kmod, "amd_add_rmsnorm") and is_rdna3_hip_device(str(z0.device)):
            z_out = moe._kmod.amd_add_rmsnorm(
              z0, None, moe.routed_expert_norm, eps=moe.config.rms_norm_eps, out_dtype=u_shared.dtype,
            )
          else:
            z_out = rms_norm(
              z0.cast(u_shared.dtype).reshape(1, T, moe.latent_dim),
              moe.routed_expert_norm,
              moe.config.rms_norm_eps,
            )
          u_routed = moe.routed_up_proj(z_out)
          return layer.ffn_writer(streams_mid, u_routed, update2=u_shared)
        self._jit_moe_epi[key] = j = _fn_nr
    return j

  def _get_jit_moe_epi_next_prep(
    self,
    layer: NemoChonkDecoderLayerModule,
    next_layer: NemoChonkDecoderLayerModule,
    T: int,
    spec_depth: int = 0,
    spec_k: int = 10,
    fixed_spec_slots: int = 0,
  ) -> TinyJit:
    """Fused pure AMD:0 graph: epilogue(layer) + prep(next_layer) [+ future speculative routers] in ONE sync!"""
    future_moes = self._future_moe_modules(next_layer.layer_idx, spec_depth)
    n_fut = len(future_moes)
    slot_depth = max(n_fut, int(fixed_spec_slots)) if n_fut > 0 else 0
    key = (layer.layer_idx, next_layer.layer_idx, T, n_fut, slot_depth, spec_k if n_fut > 0 else 0)
    j = self._jit_moe_epi_next_prep.get(key)
    if j is None:
      assert isinstance(layer.ffn, NemoChonkShortcutMoEModule)
      assert isinstance(next_layer.ffn, NemoChonkShortcutMoEModule)
      assert layer.ffn_writer is not None
      moe = layer.ffn
      nmoe = next_layer.ffn
      topk_host_t = self._get_topk_out_buf(T).tensor
      spec_host_t = self._get_spec_topk_buf(T, slot_depth, spec_k).tensor if n_fut > 0 else None
      xchg = self._get_xchg_bufs(T)
      zin_host_t = xchg["zin_a0"].tensor
      w_host_t = xchg["w_a0"].tensor
      @TinyJit
      def _fn(streams_mid: Tensor, u_shared: Tensor, z0: Tensor, z_ram_a0: Tensor) -> tuple[Tensor, ...]:
        if moe._kmod is not None and hasattr(moe._kmod, "amd_add_rmsnorm") and is_rdna3_hip_device(str(z0.device)):
          z_out = moe._kmod.amd_add_rmsnorm(
            z0, z_ram_a0, moe.routed_expert_norm, eps=moe.config.rms_norm_eps, out_dtype=u_shared.dtype,
          )
        else:
          z_tot = z0 + z_ram_a0
          z_out = rms_norm(
            z_tot.cast(u_shared.dtype).reshape(1, T, moe.latent_dim),
            moe.routed_expert_norm,
            moe.config.rms_norm_eps,
          )
        u_routed = moe.routed_up_proj(z_out)
        streams_next = layer.ffn_writer(streams_mid, u_routed, update2=u_shared)
        x_sc = nmoe.shortcut_reader.read_norm(streams_next, nmoe.shortcut_pre_norm, nmoe.config.rms_norm_eps)
        logits = nmoe.route_logits(x_sc)
        if nmoe._kmod is not None and hasattr(nmoe._kmod, "amd_router_topk"):
          tk_i32, tk_w = nmoe._kmod.amd_router_topk(
            logits, nmoe.router_biases,
            top_k=nmoe.top_k, bias_in_score=(nmoe.router_bias_space == "score"), routed_scale=nmoe.routed_scale,
          )
        else:
          scores = logits.sigmoid()
          sel = (scores + nmoe.router_biases) if nmoe.router_bias_space == "score" else (logits + nmoe.router_biases)
          _, topk_idx = sel.topk(nmoe.top_k, dim=-1)
          topk_w_raw = scores.gather(-1, topk_idx)
          tk_w = ((topk_w_raw / topk_w_raw.sum(axis=-1, keepdim=True).maximum(1e-20)) * nmoe.routed_scale).cast(dtypes.float32).reshape(T, nmoe.top_k)
          tk_i32 = topk_idx.cast(dtypes.int32).reshape(T * nmoe.top_k)
        z_in = nmoe.routed_down_proj(x_sc).cast(dtypes.float16).reshape(T, nmoe.latent_dim)
        o_idx = topk_host_t.assign(tk_i32)
        o_w = w_host_t.assign(tk_w)
        o_z = zin_host_t.assign(z_in)
        if spec_host_t is not None:
          sp_parts: list[Tensor] = []
          for fmoe in future_moes:
            fx = fmoe.shortcut_reader.read_norm(streams_next, fmoe.shortcut_pre_norm, fmoe.config.rms_norm_eps)
            flog = fmoe.route_logits(fx)
            if fmoe._kmod is not None and hasattr(fmoe._kmod, "amd_router_topk"):
              ftk_i32, _ = fmoe._kmod.amd_router_topk(
                flog, fmoe.router_biases,
                top_k=spec_k, bias_in_score=(fmoe.router_bias_space == "score"), routed_scale=fmoe.routed_scale,
              )
              sp_parts.append(ftk_i32)
            else:
              fsc = flog.sigmoid()
              fsel = (fsc + fmoe.router_biases) if fmoe.router_bias_space == "score" else (flog + fmoe.router_biases)
              _, fidx = fsel.topk(spec_k, dim=-1)
              sp_parts.append(fidx.cast(dtypes.int32).reshape(T * spec_k))
          if len(sp_parts) < slot_depth:
            sp_parts.append(Tensor.full(((slot_depth - len(sp_parts)) * T * spec_k,), -1, dtype=dtypes.int32, device=streams_next.device))
          o_sp = spec_host_t.assign(Tensor.cat(*sp_parts, dim=0) if len(sp_parts) > 1 else sp_parts[0])
          return streams_next, o_idx, o_w, o_z, o_sp
        return streams_next, o_idx, o_w, o_z
      self._jit_moe_epi_next_prep[key] = j = _fn
    return j

  # -------------------------------------------------------------------------
  # Dynamic B=256 Linear Batched Prefill Buffers & `@TinyJit` Subgraph Builders
  # (2 ping-pong streams_{a,b}, 0 verify_*, 0 tap_stream_*, host-pinned taps_io)
  # -------------------------------------------------------------------------
  def _get_prefill_toks_uop(self, B: int) -> UOp:
    u = self._prefill_toks_uops.get(B)
    if u is None:
      u = UOp.variable("toks", 1, int(B))
      self._prefill_toks_uops[B] = u
    return u

  def _get_prefill_ntiles_uop(self, max_tiles: int) -> UOp:
    u = self._prefill_ntiles_uops.get(max_tiles)
    if u is None:
      u = UOp.variable("n_tiles", 1, int(max_tiles))
      self._prefill_ntiles_uops[max_tiles] = u
    return u

  def _get_prefill_taps_io_buf(self, B: int) -> _StaticHostBuf:
    b = self._prefill_taps_io_bufs.get(B)
    if b is None:
      b = _StaticHostBuf(
        (int(B), len(self.target_layer_ids), self.config.hidden_size),
        dtypes.float16,
        self.vram_device,
      )
      self._prefill_taps_io_bufs[B] = b
    return b

  def _get_prefill_z0_buf(self, B: int) -> Tensor:
    t = self._prefill_z0_bufs.get(B)
    if t is None:
      t = Tensor.zeros(int(B), self.config.moe_expert_latent_dim, dtype=dtypes.float32, device=self.vram_device).realize()
      self._prefill_z0_bufs[B] = t
    return t

  def _get_prefill_grp_bufs(
    self, B: int, device: str, tag: str = "t0", max_pairs: int = 768, max_tiles: int = 768
  ) -> dict[str, Any]:
    dev_c = device if device.startswith("NULL") else Device.canonicalize(device)
    key = (int(B), dev_c, str(tag), int(max_pairs), int(max_tiles))
    d = self._prefill_grp_bufs.get(key)
    if d is None:
      tk = self.config.moe_num_experts_per_tok
      d = {
        "sorted_tok": _StaticInt32Buf((max_pairs,), device),
        "sorted_w": _StaticHostBuf((max_pairs,), dtypes.float32, device),
        "tile_slot": _StaticInt32Buf((max_tiles,), device),
        "tile_start": _StaticInt32Buf((max_tiles,), device),
        "tile_count": _StaticInt32Buf((max_tiles,), device),
        "tok_pair_idx": _StaticInt32Buf((int(B), tk), device),
      }
      self._prefill_grp_bufs[key] = d
    return d

  def _get_jit_prefill_embed(self, B: int) -> TinyJit:
    """Linear batched prefill embed: `tok_buf_t{B} [1, B] -> streams_a_t{B} [1, B, 3, 3072]`."""
    j = self._jit_prefill_embed.get(B)
    if j is None:
      stream_dt = dtypes.float32 if self.config.residual_in_fp32 else dtypes.float16
      S = self.config.wide_residual_num_streams
      D = self.config.hidden_size
      @TinyJit
      def _fn(tok_t: Tensor) -> Tensor:
        x_emb = self.embed_tokens(tok_t)
        return x_emb.cast(stream_dt).unsqueeze(2).expand(1, B, S, D).contiguous()
      self._jit_prefill_embed[B] = j = _fn
    return j

  def _get_jit_prefill_nonmoe_run(
    self,
    layers_run: list[NemoChonkDecoderLayerModule],
    cache: NemoChonkCache,
    B: int,
    is_sparse: bool,
    next_moe_layer: NemoChonkDecoderLayerModule | None = None,
    tap_idx_by_layer: dict[int, int] | None = None,
  ) -> TinyJit:
    """Linear batched prefill non-MoE run (in-place GDP conv, dynamic `toks`, optional inline tap scatter + next MoE prep)."""
    run_ids = tuple(l.layer_idx for l in layers_run)
    nm_id = next_moe_layer.layer_idx if next_moe_layer is not None else -1
    tmap = tuple(sorted((li, tap_idx_by_layer[li]) for li in run_ids if tap_idx_by_layer and li in tap_idx_by_layer))
    key = (id(cache), run_ids, nm_id, B, is_sparse, tmap)
    j = self._jit_prefill_nonmoe_run.get(key)
    if j is None:
      taps_io_t = self._get_prefill_taps_io_buf(B).tensor if tmap else None
      tap_dict = dict(tmap)
      if next_moe_layer is not None:
        assert isinstance(next_moe_layer.ffn, NemoChonkShortcutMoEModule)
        nmoe = next_moe_layer.ffn
        topk_host_t = self._get_topk_out_buf(B).tensor
        xchg = self._get_xchg_bufs(B)
        zin_host_t = xchg["zin_a0"].tensor
        w_host_t = xchg["w_a0"].tensor
      else:
        nmoe = None
        topk_host_t = zin_host_t = w_host_t = None
      @TinyJit
      def _fn(streams: Tensor, sp_u: UOp, kl_u: UOp, toks_u: UOp) -> tuple[Tensor, ...]:
        cur = streams
        sides: list[Tensor] = []
        for lyr in layers_run:
          x_mix = lyr.attn_reader.read_norm(cur, lyr.attention_norm, lyr.rms_norm_eps, n_tok_sym=toks_u)
          if lyr.mixer_type == "gdp":
            assert isinstance(lyr.mixer, NemoChonkGDPModule)
            u_mix, side = lyr.mixer.forward_jit_body(
              x_mix, cache, sp_u, record_history=False, n_tok_sym=toks_u, inplace_conv=True,
            )
          else:
            assert isinstance(lyr.mixer, NemoChonkSparseMQAModule)
            u_mix, side = lyr.mixer.forward_jit_body(
              x_mix, cache, sp_u, kl_u, is_sparse=is_sparse, n_tok_sym=toks_u,
            )
          sides.extend(side)
          streams_mid = lyr.attn_writer(cur, u_mix, n_tok_sym=toks_u)
          if lyr.ffn_type == "dense":
            assert lyr.ffn_reader is not None and lyr.ffn_writer is not None and lyr.ffn_norm is not None
            assert isinstance(lyr.ffn, NemoChonkDenseFFNModule)
            x_ffn = lyr.ffn_reader.read_norm(streams_mid, lyr.ffn_norm, lyr.rms_norm_eps, n_tok_sym=toks_u)
            u_ffn = lyr.ffn(x_ffn, n_tok_sym=toks_u)
            cur = lyr.ffn_writer(streams_mid, u_ffn, n_tok_sym=toks_u)
          else:
            cur = streams_mid
          if lyr.layer_idx in tap_dict and taps_io_t is not None:
            kmod_t = lyr.mixer._kmod
            assert kmod_t is not None
            sides.append(
              kmod_t.amd_tap_scatter(
                cur, taps_io_t, tap_dict[lyr.layer_idx],
                read_logit=self._tap_read_logit(lyr.layer_idx),
                norm_weight=self._tap_norm_weight(lyr.layer_idx),
                eps=self.config.rms_norm_eps,
                n_tok_sym=toks_u,
              )
            )
        if nmoe is not None:
          x_sc = nmoe.shortcut_reader.read_norm(cur, nmoe.shortcut_pre_norm, nmoe.config.rms_norm_eps, n_tok_sym=toks_u)
          logits = nmoe.route_logits(x_sc)
          assert nmoe._kmod is not None
          tk_i32, tk_w = nmoe._kmod.amd_router_topk(
            logits, nmoe.router_biases,
            top_k=nmoe.top_k, bias_in_score=(nmoe.router_bias_space == "score"),
            routed_scale=nmoe.routed_scale, n_tok_sym=toks_u,
          )
          z_in = nmoe.routed_down_proj(x_sc, n_tok_sym=toks_u).cast(dtypes.float16).reshape(B, nmoe.latent_dim)
          assert topk_host_t is not None and w_host_t is not None and zin_host_t is not None
          sides.append(topk_host_t.assign(tk_i32))
          sides.append(w_host_t.assign(tk_w))
          sides.append(zin_host_t.assign(z_in))
        return (cur, *sides)
      self._jit_prefill_nonmoe_run[key] = j = _fn
    return j

  def _get_jit_prefill_moe_prep(self, layer: NemoChonkDecoderLayerModule, B: int) -> TinyJit:
    """Linear batched prefill standalone MoE router + down_proj with dynamic `toks`."""
    key = (layer.layer_idx, B)
    j = self._jit_prefill_moe_prep.get(key)
    if j is None:
      assert isinstance(layer.ffn, NemoChonkShortcutMoEModule)
      moe = layer.ffn
      topk_host_t = self._get_topk_out_buf(B).tensor
      xchg = self._get_xchg_bufs(B)
      zin_host_t = xchg["zin_a0"].tensor
      w_host_t = xchg["w_a0"].tensor
      @TinyJit
      def _fn(streams_pre: Tensor, toks_u: UOp) -> tuple[Tensor, Tensor, Tensor]:
        x_sc = moe.shortcut_reader.read_norm(streams_pre, moe.shortcut_pre_norm, moe.config.rms_norm_eps, n_tok_sym=toks_u)
        logits = moe.route_logits(x_sc)
        assert moe._kmod is not None
        tk_i32, tk_w = moe._kmod.amd_router_topk(
          logits, moe.router_biases,
          top_k=moe.top_k, bias_in_score=(moe.router_bias_space == "score"),
          routed_scale=moe.routed_scale, n_tok_sym=toks_u,
        )
        z_in = moe.routed_down_proj(x_sc, n_tok_sym=toks_u).cast(dtypes.float16).reshape(B, moe.latent_dim)
        return topk_host_t.assign(tk_i32), w_host_t.assign(tk_w), zin_host_t.assign(z_in)
      self._jit_prefill_moe_prep[key] = j = _fn
    return j

  def _get_jit_prefill_moe_a0(
    self, layer: NemoChonkDecoderLayerModule, cache: NemoChonkCache, B: int, is_sparse: bool
  ) -> TinyJit:
    """Pure AMD:0 prefill mixer + shared FFN (in-place GDP conv, dynamic `toks`, writes `streams_mid` to ping-pong slot)."""
    key = (id(cache), layer.layer_idx, B, is_sparse)
    j = self._jit_prefill_moe_a0.get(key)
    if j is None:
      assert isinstance(layer.ffn, NemoChonkShortcutMoEModule)
      assert layer.ffn_reader is not None and layer.ffn_norm is not None
      moe = layer.ffn
      @TinyJit
      def _fn(streams_pre: Tensor, sp_u: UOp, kl_u: UOp, toks_u: UOp) -> tuple[Tensor, ...]:
        x_mix = layer.attn_reader.read_norm(streams_pre, layer.attention_norm, layer.rms_norm_eps, n_tok_sym=toks_u)
        if layer.mixer_type == "gdp":
          assert isinstance(layer.mixer, NemoChonkGDPModule)
          u_mix, side = layer.mixer.forward_jit_body(
            x_mix, cache, sp_u, record_history=False, n_tok_sym=toks_u, inplace_conv=True,
          )
        else:
          assert isinstance(layer.mixer, NemoChonkSparseMQAModule)
          u_mix, side = layer.mixer.forward_jit_body(
            x_mix, cache, sp_u, kl_u, is_sparse=is_sparse, n_tok_sym=toks_u,
          )
        streams_mid = layer.attn_writer(streams_pre, u_mix, n_tok_sym=toks_u)
        x_ffn = layer.ffn_reader.read_norm(streams_mid, layer.ffn_norm, layer.rms_norm_eps, n_tok_sym=toks_u)
        u_shared = moe.shared_w2(
          clamped_relu2(moe.shared_w1(x_ffn, n_tok_sym=toks_u), moe.clamp_scale),
          n_tok_sym=toks_u,
        )
        return (streams_mid, u_shared, *side)
      self._jit_prefill_moe_a0[key] = j = _fn
    return j

  def _get_jit_prefill_moe_t0_grp(
    self, B: int, *, max_pairs: int = 768, max_tiles: int = 768, add_into: bool = False
  ) -> TinyJit:
    """Shared AMD:0 Tier-0 grouped MoE WMMA+fdot2 graph (`=` or `+=` into `z0_t{B}` across all 28 MoE layers!)."""
    key = (int(B), int(max_pairs), int(max_tiles), bool(add_into))
    j = self._jit_prefill_moe_t0_grp.get(key)
    if j is None:
      kmod = _try_import_kernels()
      assert kmod is not None and self.expert_cache.tier0_bank is not None
      clamp_s = float(self.config.squared_relu_tanh_clamp_scale)
      z0_t = self._get_prefill_z0_buf(B)
      t0_kb = int(getattr(self.expert_cache, "tier0_k_bits", 3))
      n_sl = int(self.moe_slot_bound) if self.moe_slot_bound is not None else None
      @TinyJit
      def _fn(
        z_in: Tensor,
        sorted_tok: Tensor,
        sorted_w: Tensor,
        tile_slot: Tensor,
        tile_start: Tensor,
        tile_count: Tensor,
        tok_pair_idx: Tensor,
        n_tiles_u: UOp,
        toks_u: UOp,
      ) -> Tensor:
        return kmod.rdna3_exl3_sqrelu_moe_grouped(
          z_in, sorted_tok, sorted_w, tile_slot, tile_start, tile_count, tok_pair_idx,
          self.expert_cache.tier0_bank, n_slots=n_sl,
          n_tiles_sym=n_tiles_u, n_tok_sym=toks_u,
          accum_out=z0_t, add_into=add_into,
          k_bits=t0_kb, clamp_scale=clamp_s, nt=False,
        )
      self._jit_prefill_moe_t0_grp[key] = j = _fn
    return j

  def _get_jit_prefill_moe_a1_grp_set(
    self, B: int, *, max_pairs: int = 768, max_tiles: int = 768
  ) -> TinyJit:
    """Shared AMD:1 grouped MoE WMMA+fdot2 graph (`=` into `zram_a1_t{B}` for first Tier-1/Tier-2 chunk)."""
    key = (int(B), int(max_pairs), int(max_tiles))
    j = self._jit_prefill_moe_a1_grp_set.get(key)
    if j is None:
      kmod = _try_import_kernels()
      assert kmod is not None and self.expert_cache.tier1_bank is not None
      clamp_s = float(self.config.squared_relu_tanh_clamp_scale)
      zram_a1_t = self._get_xchg_bufs(B)["zram_a1"].tensor
      h_kb = int(getattr(self.expert_cache, "host_k_bits", 3))
      n_sl = int(self.moe_slot_bound) if self.moe_slot_bound is not None else None
      @TinyJit
      def _fn(
        z_in_ram: Tensor,
        sorted_tok: Tensor,
        sorted_w: Tensor,
        tile_slot: Tensor,
        tile_start: Tensor,
        tile_count: Tensor,
        tok_pair_idx: Tensor,
        n_tiles_u: UOp,
        toks_u: UOp,
      ) -> Tensor:
        return kmod.rdna3_exl3_sqrelu_moe_grouped(
          z_in_ram, sorted_tok, sorted_w, tile_slot, tile_start, tile_count, tok_pair_idx,
          self.expert_cache.tier1_bank, n_slots=n_sl,
          n_tiles_sym=n_tiles_u, n_tok_sym=toks_u,
          accum_out=zram_a1_t, add_into=False,
          k_bits=h_kb, clamp_scale=clamp_s, nt=True,
        )
      self._jit_prefill_moe_a1_grp_set[key] = j = _fn
    return j

  def _get_jit_prefill_moe_a1_grp_add(
    self, B: int, *, max_pairs: int = 768, max_tiles: int = 768
  ) -> TinyJit:
    """Shared AMD:1 grouped MoE WMMA+fdot2 graph (`+=` into `zram_a1_t{B}` for subsequent Tier-1/Tier-2 chunks)."""
    key = (int(B), int(max_pairs), int(max_tiles))
    j = self._jit_prefill_moe_a1_grp_add.get(key)
    if j is None:
      kmod = _try_import_kernels()
      assert kmod is not None and self.expert_cache.tier2_bank is not None
      clamp_s = float(self.config.squared_relu_tanh_clamp_scale)
      zram_a1_t = self._get_xchg_bufs(B)["zram_a1"].tensor
      h_kb = int(getattr(self.expert_cache, "host_k_bits", 3))
      n_sl = int(self.moe_slot_bound) if self.moe_slot_bound is not None else None
      @TinyJit
      def _fn(
        z_in_ram: Tensor,
        sorted_tok: Tensor,
        sorted_w: Tensor,
        tile_slot: Tensor,
        tile_start: Tensor,
        tile_count: Tensor,
        tok_pair_idx: Tensor,
        n_tiles_u: UOp,
        toks_u: UOp,
      ) -> Tensor:
        return kmod.rdna3_exl3_sqrelu_moe_grouped(
          z_in_ram, sorted_tok, sorted_w, tile_slot, tile_start, tile_count, tok_pair_idx,
          self.expert_cache.tier2_bank, n_slots=n_sl,
          n_tiles_sym=n_tiles_u, n_tok_sym=toks_u,
          accum_out=zram_a1_t, add_into=True,
          k_bits=h_kb, clamp_scale=clamp_s, nt=True,
        )
      self._jit_prefill_moe_a1_grp_add[key] = j = _fn
    return j

  def _get_jit_prefill_moe_epi(
    self,
    layer: NemoChonkDecoderLayerModule,
    B: int,
    *,
    next_layer: NemoChonkDecoderLayerModule | None = None,
    tap_idx: int | None = None,
  ) -> TinyJit:
    """Pure AMD:0 prefill MoE epilogue (+ optional inline `amd_tap_scatter` into `taps_io_t{B}` + optional fused next prep)."""
    nl_id = next_layer.layer_idx if next_layer is not None else -1
    ti_id = int(tap_idx) if tap_idx is not None else -1
    key = (layer.layer_idx, nl_id, B, ti_id)
    j = self._jit_prefill_moe_epi.get(key)
    if j is None:
      assert isinstance(layer.ffn, NemoChonkShortcutMoEModule)
      assert layer.ffn_writer is not None
      moe = layer.ffn
      taps_io_t = self._get_prefill_taps_io_buf(B).tensor if tap_idx is not None else None
      if next_layer is not None:
        assert isinstance(next_layer.ffn, NemoChonkShortcutMoEModule)
        nmoe = next_layer.ffn
        topk_host_t = self._get_topk_out_buf(B).tensor
        xchg = self._get_xchg_bufs(B)
        zin_host_t = xchg["zin_a0"].tensor
        w_host_t = xchg["w_a0"].tensor
      else:
        nmoe = None
        topk_host_t = zin_host_t = w_host_t = None
      @TinyJit
      def _fn(streams_mid: Tensor, u_shared: Tensor, z0: Tensor, z_ram_a0: Tensor, toks_u: UOp) -> tuple[Tensor, ...]:
        assert moe._kmod is not None
        z_out = moe._kmod.amd_add_rmsnorm(
          z0, z_ram_a0, moe.routed_expert_norm,
          eps=moe.config.rms_norm_eps, out_dtype=dtypes.float16, n_tok_sym=toks_u,
        )
        u_routed = moe.routed_up_proj(z_out, n_tok_sym=toks_u)
        streams_next = layer.ffn_writer(streams_mid, u_routed, update2=u_shared, n_tok_sym=toks_u)
        sides: list[Tensor] = []
        if taps_io_t is not None and tap_idx is not None:
          sides.append(
            moe._kmod.amd_tap_scatter(
              streams_next, taps_io_t, tap_idx,
              read_logit=self._tap_read_logit(layer.layer_idx),
              norm_weight=self._tap_norm_weight(layer.layer_idx),
              eps=self.config.rms_norm_eps,
              n_tok_sym=toks_u,
            )
          )
        if nmoe is not None:
          x_sc = nmoe.shortcut_reader.read_norm(streams_next, nmoe.shortcut_pre_norm, nmoe.config.rms_norm_eps, n_tok_sym=toks_u)
          logits = nmoe.route_logits(x_sc)
          assert nmoe._kmod is not None
          tk_i32, tk_w = nmoe._kmod.amd_router_topk(
            logits, nmoe.router_biases,
            top_k=nmoe.top_k, bias_in_score=(nmoe.router_bias_space == "score"),
            routed_scale=nmoe.routed_scale, n_tok_sym=toks_u,
          )
          z_in = nmoe.routed_down_proj(x_sc, n_tok_sym=toks_u).cast(dtypes.float16).reshape(B, nmoe.latent_dim)
          assert topk_host_t is not None and w_host_t is not None and zin_host_t is not None
          sides.append(topk_host_t.assign(tk_i32))
          sides.append(w_host_t.assign(tk_w))
          sides.append(zin_host_t.assign(z_in))
        return (streams_next, *sides)
      self._jit_prefill_moe_epi[key] = j = _fn
    return j

  def _get_jit_prefill_head_last_argmax(self, B: int) -> TinyJit:
    """1-token prefill final-token `lm_head(nt=True) -> argmax` extracting row `toks - 1` (0 extra VRAM!)."""
    j = self._jit_prefill_head_last_argmax.get(B)
    if j is None:
      kmod = _try_import_kernels()
      assert kmod is not None
      @TinyJit
      def _fn(streams: Tensor, toks_u: UOp) -> Tensor:
        h_last = kmod.amd_wide_residual_read_last(
          streams, self.wide_residual_readout.read_logit, self.final_norm, toks_u,
          eps=self.config.rms_norm_eps, out_dtype=streams.dtype,
        )
        logits = self.lm_head(h_last)
        return kmod.amd_vocab_argmax(logits[0])
      self._jit_prefill_head_last_argmax[B] = j = _fn
    return j

  def commit_accepted_experts(self, accepted_nodes: Sequence[int]) -> None:
    """Update expert cache heat/LRU ONLY for experts routed by accepted speculative tokens."""
    if not self._last_verify_topk or not hasattr(self.expert_cache, "touch_accepted_experts"):
      self._last_verify_topk = []
      return
    k = int(self.config.moe_num_experts_per_tok)
    nodes = [int(n) for n in accepted_nodes]
    layer_eids: list[tuple[int, list[int]]] = []
    for ml, t_cnt, flat in self._last_verify_topk:
      acc_eids: list[int] = []
      for n in nodes:
        if 0 <= n < t_cnt:
          base = n * k
          acc_eids.extend(flat[base : base + k])
      if acc_eids:
        layer_eids.append((ml, acc_eids))
    self._last_verify_topk = []
    if layer_eids:
      self.expert_cache.touch_accepted_experts(layer_eids)

  def _forward_hcq_jit(
    self,
    input_ids: Tensor | Sequence[int],  # [1, T] int32 or list[int]
    cache: NemoChonkCache,
    *,
    parent_idx: Sequence[int] | None = None,
    tree_mask_u32: Sequence[int] | None = None,
    record_gdp_history: bool = False,
    capture_hidden_taps: bool = False,
    last_token_only_logits: bool = False,
    greedy_argmax: bool = False,
    advance_seen: bool = True,
  ) -> tuple[Tensor, list[Tensor] | None]:
    prof = self.profile_phases
    if isinstance(input_ids, Tensor):
      T_i = int(input_ids.shape[1])
      tok_ids = [int(v) for v in input_ids.reshape(T_i).tolist()]
    else:
      tok_ids = [int(v) for v in input_ids]
      T_i = len(tok_ids)
    tree_mode = (parent_idx is not None)
    if tree_mode:
      assert parent_idx is not None and len(parent_idx) == T_i
      par_list = [int(p) for p in parent_idx]
      if tree_mask_u32 is not None:
        mask_list = [int(m) for m in tree_mask_u32]
      else:
        mask_list = [0] * T_i
        for i in range(T_i):
          p = par_list[i]
          mask_list[i] = (1 << i) | (mask_list[p] if p >= 0 else 0)
      tp_buf, tm_buf = self._get_tree_bufs(T_i)
      tp_buf.write(par_list)
      tm_buf.write(mask_list)
    same_dev = (Device.canonicalize(self.ram_device) == Device.canonicalize(self.vram_device))
    vram_dev = Device[Device.canonicalize(self.vram_device)]
    ram_dev = vram_dev if same_dev else Device[Device.canonicalize(self.ram_device)]
    if T_i not in self._tok_bufs:
      self._tok_bufs[T_i] = _StaticInt32Buf((1, T_i), self.vram_device)
    if prof:
      t_p0 = time.perf_counter()
    tok_t = self._tok_bufs[T_i].write(tok_ids)
    streams = self._get_jit_embed(T_i)(tok_t)
    vram_dev.synchronize()
    if prof:
      self.phase_ms["embed"] = self.phase_ms.get("embed", 0.0) + (time.perf_counter() - t_p0) * 1000.0

    if record_gdp_history:
      cache.ensure_verify_bufs(T_i)
      cache._last_verify_T = T_i

    past_len = cache.seen_tokens
    kv_len = past_len + T_i
    is_sparse = (kv_len > self.config.dsa_topk)
    sp_u = self._sp_uop.bind(past_len)
    kl_u = self._kl_uop.bind(kv_len)

    t0_buf, t1_buf, t2_buf = self._get_slot_bufs(T_i)
    topk_out_buf = self._get_topk_out_buf(T_i)
    xchg = self._get_xchg_bufs(T_i)
    zin_a0, w_a0, zram_a0 = xchg["zin_a0"], xchg["w_a0"], xchg["zram_a0"]
    zin_a1, w_a1, zram_a1 = xchg["zin_a1"], xchg["w_a1"], xchg["zram_a1"]
    tap_set = set(self.target_layer_ids) if capture_hidden_taps else set()
    taps_streams: dict[int, Tensor] = {}
    defer_spec = bool(self.defer_spec_heat and record_gdp_history and T_i > 1 and hasattr(self.expert_cache, "set_defer_heat"))
    self._last_verify_topk = []
    if defer_spec:
      self.expert_cache.set_defer_heat(True)

    prep_done = False
    n_layers = len(self.layers)
    spec_depth = int(self.spec_prefetch_depth) if hasattr(self.expert_cache, "spec_prefetch_async") else 0
    spec_k = int(self.spec_prefetch_topk)
    try:
      idx = 0
      while idx < n_layers:
        layer = self.layers[idx]
        li = layer.layer_idx
        if not self.tap_after_layer and li in tap_set:
          taps_streams[li] = streams

        if layer.ffn_type != "moe":
          prep_done = False
          # Group consecutive non-MoE layers (e.g. 0-1-2, 38-39) and optionally fuse the following MoE prep!
          run_layers = [layer]
          if self.fuse_nonmoe_groups and li not in tap_set:
            j = idx + 1
            while j < n_layers and self.layers[j].ffn_type != "moe" and self.layers[j].layer_idx not in tap_set:
              run_layers.append(self.layers[j])
              j += 1
          next_idx = idx + len(run_layers)
          next_moe: NemoChonkDecoderLayerModule | None = None
          if (
            self.fuse_nonmoe_next_prep
            and spec_depth == 0
            and next_idx < n_layers
            and self.layers[next_idx].ffn_type == "moe"
            and not (self.tap_after_layer and run_layers[-1].layer_idx in tap_set)
            and not (not self.tap_after_layer and self.layers[next_idx].layer_idx in tap_set)
          ):
            next_moe = self.layers[next_idx]
          if prof:
            t_p0 = time.perf_counter()
          if len(run_layers) > 1 or next_moe is not None:
            res = self._get_jit_nonmoe_run(
              run_layers, cache, T_i, record_gdp_history, is_sparse,
              tree_mode=tree_mode, next_moe_layer=next_moe,
            )(streams, sp_u, kl_u)
            vram_dev.synchronize()
            streams = res[0]
            if next_moe is not None:
              prep_done = True
          else:
            res = self._get_jit_nonmoe(layer, cache, T_i, record_gdp_history, is_sparse, tree_mode=tree_mode)(streams, sp_u, kl_u)
            vram_dev.synchronize()
            streams = res[0]
          if prof:
            self.phase_ms["nonmoe"] = self.phase_ms.get("nonmoe", 0.0) + (time.perf_counter() - t_p0) * 1000.0
          if self.tap_after_layer and run_layers[-1].layer_idx in tap_set:
            taps_streams[run_layers[-1].layer_idx] = streams
          idx = next_idx
          continue
        else:
          assert isinstance(layer.ffn, NemoChonkShortcutMoEModule)
          moe = layer.ffn
          future_moes = self._future_moe_modules(li, spec_depth)
          # Phase 1 (Pure AMD:0 Graph A): route + down_proj -> host-pinned buffers -> zero-copy read -> async NVMe!
          if prof:
            t_p0 = time.perf_counter()
          if not prep_done:
            self._get_jit_moe_prep(layer, T_i, spec_depth=spec_depth, spec_k=spec_k)(streams)
            vram_dev.synchronize()
          prep_done = False
          if prof:
            t_p1 = time.perf_counter()
            self.phase_ms["moe_prep"] = self.phase_ms.get("moe_prep", 0.0) + (t_p1 - t_p0) * 1000.0
          topk_flat = topk_out_buf.read()
          if defer_spec:
            self._last_verify_topk.append((moe.moe_layer_idx, T_i, topk_flat))
          t0_slots, t1_slots, t2_slots, handle = self.expert_cache.prepare_layer_async(moe.moe_layer_idx, topk_flat)
          if future_moes:
            spec_flat = self._get_spec_topk_buf(T_i, len(future_moes), spec_k).read()
            stride = T_i * spec_k
            pred_pairs = [
              (fmoe.moe_layer_idx, spec_flat[j * stride : (j + 1) * stride])
              for j, fmoe in enumerate(future_moes)
            ]
            self.expert_cache.spec_prefetch_async(pred_pairs, max_reads=self.spec_prefetch_max_reads)
          n_t0 = sum(1 for s in t0_slots if s >= 0)
          n_t1 = sum(1 for s in t1_slots if s >= 0)
          n_t2 = sum(1 for s in t2_slots if s >= 0)
          moe.stat_t0_hits += n_t0
          moe.stat_t1_hits += n_t1
          moe.stat_t2_misses += n_t2

          # Copy tiny 12.3 KB (z_in + topk_w) to AMD:1 host-pinned buffers if AMD:1 has work
          has_t1_work = (n_t1 > 0 and self.expert_cache.tier1_bank is not None)
          has_t2_work = (n_t2 > 0 and self.expert_cache.tier2_bank is not None)
          if (has_t1_work or has_t2_work) and not same_dev:
            zin_a1.copy_from(zin_a0)
            w_a1.copy_from(w_a0)
          t0_t = t0_buf.write(t0_slots)
          if has_t1_work:
            t1_t = t1_buf.write(t1_slots)
          if prof:
            t_p2 = time.perf_counter()
            self.phase_ms["moe_cpu_plan"] = self.phase_ms.get("moe_cpu_plan", 0.0) + (t_p2 - t_p1) * 1000.0

          # Phase 2 (TRUE 3-WAY PARALLELISM: AMD:1 Tier-1 + AMD:0 mixer/shared/Tier-0 + NVMe O_DIRECT!):
          if has_t1_work:
            self._get_jit_moe_a1_t1(T_i)(zin_a1.tensor, w_a1.tensor, t1_t)
          a0_out = self._get_jit_moe_a0(layer, cache, T_i, record_gdp_history, is_sparse, tree_mode=tree_mode)(
            streams, zin_a0.tensor, w_a0.tensor, t0_t, sp_u, kl_u
          )
          vram_dev.synchronize()
          streams_mid, u_shared, z0 = a0_out[:3]
          if prof:
            t_p3 = time.perf_counter()
            self.phase_ms["moe_mix"] = self.phase_ms.get("moe_mix", 0.0) + (t_p3 - t_p2) * 1000.0

          # Phase 3: Wait NVMe -> optional pure AMD:1 Tier-2 -> sync AMD:1 -> 24 KB copy -> pure AMD:0 epilogue!
          if handle is not None:
            w_ms = float(self.expert_cache.wait_prefetch(handle))
            moe.stat_nvme_wait_ms += w_ms
            if prof:
              self.phase_ms["nvme_wait"] = self.phase_ms.get("nvme_wait", 0.0) + w_ms
          if prof:
            t_p4 = time.perf_counter()
          if has_t2_work:
            t2_t = t2_buf.write(t2_slots)
            if has_t1_work:
              self._get_jit_moe_a1_t2_add(T_i)(zin_a1.tensor, w_a1.tensor, t2_t)
            else:
              self._get_jit_moe_a1_t2_only(T_i)(zin_a1.tensor, w_a1.tensor, t2_t)
          if has_t1_work or has_t2_work:
            ram_dev.synchronize()
            if not same_dev:
              zram_a0.copy_from(zram_a1)
          else:
            zram_a0.zero()
          if handle is not None and hasattr(self.expert_cache, "finish_layer"):
            self.expert_cache.finish_layer(handle)
          if prof:
            t_p5 = time.perf_counter()
            self.phase_ms["moe_t2"] = self.phase_ms.get("moe_t2", 0.0) + (t_p5 - t_p4) * 1000.0

          next_layer = self.layers[li + 1] if (li + 1) < n_layers else None
          if self.fuse_epi_next_prep and next_layer is not None and next_layer.ffn_type == "moe":
            streams = self._get_jit_moe_epi_next_prep(
              layer, next_layer, T_i, spec_depth=spec_depth, spec_k=spec_k
            )(streams_mid, u_shared, z0, zram_a0.tensor)[0]
            prep_done = True
          else:
            streams = self._get_jit_moe_epi(layer, T_i, with_ram=True)(streams_mid, u_shared, z0, zram_a0.tensor)
          vram_dev.synchronize()
          if prof:
            self.phase_ms["moe_epi"] = self.phase_ms.get("moe_epi", 0.0) + (time.perf_counter() - t_p5) * 1000.0

        if self.tap_after_layer and li in tap_set:
          taps_streams[li] = streams
        idx += 1
    finally:
      if hasattr(self.expert_cache, "flush_spec_prefetch"):
        self.expert_cache.flush_spec_prefetch()
      if defer_spec:
        self.expert_cache.set_defer_heat(False)

    if advance_seen:
      cache.seen_tokens += T_i

    if prof:
      t_p0 = time.perf_counter()
    logits = self._get_jit_head(T_i, last_token_only_logits, greedy_argmax)(streams)
    if capture_hidden_taps:
      s_list = [taps_streams[li] for li in self.target_layer_ids]
      if len(s_list) == 5:
        taps = [self._get_jit_taps_cat(T_i)(*s_list)]
      else:
        taps = [s.mean(axis=2).contiguous() for s in s_list]
    else:
      taps = None
    if prof:
      self.phase_ms["head_taps"] = self.phase_ms.get("head_taps", 0.0) + (time.perf_counter() - t_p0) * 1000.0
      self.phase_steps += 1
    return logits, taps

  def forward(
    self,
    input_ids: Tensor | Sequence[int],  # [1, T] int32 or list[int]
    cache: NemoChonkCache,
    *,
    parent_idx: Sequence[int] | None = None,
    tree_mask: Tensor | None = None,
    tree_mask_u32: Sequence[int] | None = None,
    record_gdp_history: bool = False,
    capture_hidden_taps: bool = False,
    last_token_only_logits: bool = False,
    greedy_argmax: bool = False,
    advance_seen: bool = True,
  ) -> tuple[Tensor, list[Tensor] | None]:
    """Run full 40-layer NemoChonk forward pass (auto-selects `@TinyJit` HCQGraph fast-path on RDNA3!)."""
    if hasattr(self.expert_cache, "begin_step"):
      self.expert_cache.begin_step()
    T_i = int(input_ids.shape[1]) if isinstance(input_ids, Tensor) else len(input_ids)
    if (
      self.use_hcq_jit
      and is_rdna3_hip_device(self.vram_device)
      and 1 <= T_i <= 16
      and (tree_mask is None or parent_idx is not None)
      and _try_import_kernels() is not None
    ):
      return self._forward_hcq_jit(
        input_ids,
        cache,
        parent_idx=parent_idx,
        tree_mask_u32=tree_mask_u32,
        record_gdp_history=record_gdp_history,
        capture_hidden_taps=capture_hidden_taps,
        last_token_only_logits=last_token_only_logits,
        greedy_argmax=greedy_argmax,
        advance_seen=advance_seen,
      )
    inp_t = input_ids if isinstance(input_ids, Tensor) else Tensor([list(input_ids)], dtype=dtypes.int32, device=self.vram_device)
    x_emb = self.embed_tokens(inp_t)  # [1, T, 3072] f32
    stream_dt = dtypes.float32 if self.config.residual_in_fp32 else dtypes.float16
    streams = x_emb.cast(stream_dt).unsqueeze(2).expand(
      1, T_i, self.config.wide_residual_num_streams, self.config.hidden_size
    ).contiguous().realize()

    tap_set = set(self.target_layer_ids) if capture_hidden_taps else set()
    taps_by_layer: dict[int, Tensor] = {}

    for layer in self.layers:
      li = layer.layer_idx
      if not self.tap_after_layer and li in tap_set:
        taps_by_layer[li] = self._tap_project(li, streams).contiguous().realize()
      streams = layer(
        streams,
        cache,
        parent_idx=parent_idx,
        tree_mask=tree_mask,
        record_gdp_history=record_gdp_history,
      ).realize()
      if self.tap_after_layer and li in tap_set:
        taps_by_layer[li] = self._tap_project(li, streams).contiguous().realize()

    if advance_seen:
      cache.seen_tokens += T_i

    h_out = self.wide_residual_readout.read_norm(streams, self.final_norm, self.config.rms_norm_eps)
    if last_token_only_logits and T_i > 1:
      h_logits = h_out[:, -1:, :]
    else:
      h_logits = h_out
    logits = self.lm_head(h_logits)
    if greedy_argmax:
      logits = logits[0].argmax(axis=-1).contiguous()

    taps = [taps_by_layer[li] for li in self.target_layer_ids] if capture_hidden_taps else None
    return logits, taps

  def moe_stats_summary(self) -> dict[str, Any]:
    t0 = t1 = t2 = 0
    nvme_ms = 0.0
    for layer in self.layers:
      if isinstance(layer.ffn, NemoChonkShortcutMoEModule):
        t0 += layer.ffn.stat_t0_hits
        t1 += layer.ffn.stat_t1_hits
        t2 += layer.ffn.stat_t2_misses
        nvme_ms += layer.ffn.stat_nvme_wait_ms
    tot = max(1, t0 + t1 + t2)
    return {
      "tier0_hits": t0,
      "tier1_hits": t1,
      "tier2_misses": t2,
      "tier0_rate": t0 / tot,
      "tier1_rate": t1 / tot,
      "tier2_rate": t2 / tot,
      "ram_plus_vram_rate": (t0 + t1) / tot,
      "nvme_wait_ms_total": nvme_ms,
    }

  def reset_moe_stats(self) -> None:
    for layer in self.layers:
      if isinstance(layer.ffn, NemoChonkShortcutMoEModule):
        layer.ffn.stat_t0_hits = 0
        layer.ffn.stat_t1_hits = 0
        layer.ffn.stat_t2_misses = 0
        layer.ffn.stat_nvme_wait_ms = 0.0


# ---------------------------------------------------------------------------
# Fast EXL3 Model Loader onto `AMD:0` (VRAM) + `AMD:1` (DDR5) + NVMe
# ---------------------------------------------------------------------------
def _upload_dense_entry(
  spec: NemoChonkExl3ModelSpec,
  entry: SafetensorEntry,
  device: str,
  *,
  as_f32: bool = True,
) -> Tensor:
  raw = spec.store.get_view(entry.name)
  if as_f32:
    if entry.dtype == "F32":
      return _bytes_to_device_tensor(raw, entry.shape, dtypes.float32, device)
    if entry.dtype == "BF16":
      f32_b = _bf16_bytes_to_f32_bytes(raw)
      return _bytes_to_device_tensor(f32_b, entry.shape, dtypes.float32, device)
    if entry.dtype == "F16":
      f32_b = _f16_bytes_to_f32_bytes(raw)
      return _bytes_to_device_tensor(f32_b, entry.shape, dtypes.float32, device)
    raise TypeError(f"Unsupported dense dtype {entry.dtype} for {entry.name}")
  if entry.dtype == "F16":
    return _bytes_to_device_tensor(raw, entry.shape, dtypes.float16, device)
  if entry.dtype == "BF16":
    f32_b = _bf16_bytes_to_f32_bytes(raw)
    t32 = _bytes_to_device_tensor(f32_b, entry.shape, dtypes.float32, device)
    return t32.cast(dtypes.float16).realize()
  return _bytes_to_device_tensor(raw, entry.shape, dtypes.float32, device)


class _NemoExl3Linear(Exl3Linear):
  """Native zero-pad EXL3 dense linear for T=1..8 and dynamic-toks WMMA prefill for T>=32."""

  def __call__(self, x: Tensor, *, n_tok_sym: Any = None) -> Tensor:
    in_f = self.in_features
    out_f = self.out_features
    orig_shape = x.shape
    assert int(orig_shape[-1]) == in_f, f"{self.name}: expected in_features={in_f}, got {orig_shape}"
    lead = orig_shape[:-1]
    if any(not isinstance(s, int) for s in lead) or (in_f % 128 != 0) or (out_f % 128 != 0):
      return super().__call__(x)
    n_tok = 1
    for s in lead:
      n_tok *= int(s)
    if 1 <= n_tok <= 16 and n_tok_sym is None:
      import os
      kmod = _try_import_kernels() if is_rdna3_hip_device(str(self.trellis.device)) else None
      wmma_all = os.environ.get("NEMO_WMMA_ALL", "0") == "1"
      wmma_min_t = int(os.environ.get("NEMO_WMMA_MIN_T", "4"))
      use_wmma = (
        kmod is not None
        and hasattr(kmod, "rdna3_exl3_dense_wmma_decode")
        and (
          n_tok > 8
          or (wmma_all and n_tok >= wmma_min_t and in_f >= 768 and out_f >= 768)
          or (n_tok >= 4 and out_f >= 12288 and in_f >= 3072)
          or (n_tok >= 4 and out_f == 3072 and in_f >= 12288)
        )
      )
      if use_wmma:
        k_tiles = in_f // 16
        n_wg_x = out_f // 128
        ks_ov = None
        if out_f >= 12288 and in_f >= 3072 and (k_tiles % 32 == 0):
          ks_ov = 4
        elif out_f == 3072 and in_f >= 12288 and (k_tiles % 64 == 0):
          ks_ov = 8
        elif wmma_all:
          # Keep kt_per_split % 8 == 0 so _gen_exl3_dense_wmma_decode uses 1-instr uint4 LDS loader!
          target_wg = 96 if n_tok >= 6 else 112
          s = 1
          while n_wg_x * s < target_wg and (k_tiles % (s * 16) == 0) and (k_tiles // (s * 2) >= 16):
            s *= 2
          ks_ov = s
        y = kmod.rdna3_exl3_dense_wmma_decode(
          x.reshape(1, n_tok, in_f),
          self.trellis,
          self.suh,
          self.svh,
          self.K,
          out_f,
          in_f,
          out_fp16=self.out_fp16,
          nt=self.nt,
          k_splits=ks_ov,
        )
        return y.reshape(*lead, out_f)
      if n_tok <= 8:
        y = exl3_dense_decode(
          x.reshape(1, n_tok, in_f),
          self.trellis,
          self.suh,
          self.svh,
          self.K,
          out_f,
          in_f,
          out_fp16=self.out_fp16,
          nt=self.nt,
        )
        return y.reshape(*lead, out_f)
    if n_tok_sym is not None and n_tok >= 32 and (n_tok % 32 == 0):
      y = exl3_dense_prefill_wmma(
        x.reshape(1, n_tok, in_f),
        self.trellis,
        self.suh,
        self.svh,
        self.K,
        out_f,
        in_f,
        out_fp16=self.out_fp16,
        nt=self.nt,
        n_tok_sym=n_tok_sym,
      )
      return y.reshape(*lead, out_f)
    return super().__call__(x)


def _upload_exl3_linear(
  spec: NemoChonkExl3ModelSpec,
  lin: Exl3LinearSpec,
  device: str,
  *,
  out_fp16: bool = False,
  nt: bool = False,
) -> Exl3Linear:
  trellis = _bytes_to_device_tensor(
    spec.store.get_view(lin.trellis.name), lin.trellis.shape, dtypes.int16, device
  )
  suh = _bytes_to_device_tensor(
    spec.store.get_view(lin.suh.name), lin.suh.shape, dtypes.float16, device
  )
  svh = _bytes_to_device_tensor(
    spec.store.get_view(lin.svh.name), lin.svh.shape, dtypes.float16, device
  )
  return _NemoExl3Linear(
    trellis=trellis,
    suh=suh,
    svh=svh,
    K=lin.bpw,
    out_features=lin.out_features,
    in_features=lin.in_features,
    name=lin.internal_name,
    out_fp16=out_fp16,
    nt=nt,
  )


def load_nemochonk_exl3_model(
  model_dir: str | Path,
  expert_cache: ExpertCacheProtocol,
  *,
  vram_device: str = "AMD:0",
  ram_device: str = "AMD:1",
  embed_host: bool = True,
  use_hip_kernels: bool = True,
  target_layer_ids: tuple[int, ...] = (4, 12, 20, 28, 36),
  tap_after_layer: bool = True,
  tap_mode: str = "stream_mean",
  verbose: bool = True,
) -> tuple[NemoChonkTextModel, NemoChonkExl3ModelSpec]:
  """Load NemoChonk-Nano-95B-A7B EXL3 dense weights onto `AMD:0` (VRAM) and bind `expert_cache`."""
  t0 = time.perf_counter()
  spec = load_nemochonk_exl3_spec(model_dir, load_expert_refs=False)
  cfg = spec.config
  vdev = vram_device if vram_device.startswith("NULL") else Device.canonicalize(vram_device)
  rdev = ram_device if ram_device.startswith("NULL") else Device.canonicalize(ram_device)

  # 1. Zero-VRAM EXL3 K=6 embed_tokens on AMD:0:host (585 MiB GTT -> 0 MiB VRAM!)
  emb_t = _bytes_to_device_tensor(
    spec.store.get_view(spec.embed_trellis.name),
    spec.embed_trellis.shape,
    dtypes.uint16,
    vdev,
    host_pinned=(embed_host and not vdev.startswith("NULL")),
  )
  emb_s = _bytes_to_device_tensor(
    spec.store.get_view(spec.embed_signs.name),
    spec.embed_signs.shape,
    dtypes.float16,
    vdev,
    host_pinned=(embed_host and not vdev.startswith("NULL")),
  )
  embed_tokens = Exl3TokenEmbedding(
    trellis=emb_t,
    signs=emb_s,
    vocab_size=cfg.vocab_size,
    groups=spec.embed_groups,
    group_dim=256,
    k_bits=spec.embed_k_bits,
    out_device=vdev,
    cpu_table=open_embed_cpu_table(spec),
  )

  # 2. Final readout + norm + lm_head (K=4, ~385 MiB VRAM; nt=True preserves Infinity Cache for draft_tree!)
  wr_readout = WideResidualReader(_upload_dense_entry(spec, spec.wide_residual_readout, vdev, as_f32=True))
  final_norm = _upload_dense_entry(spec, spec.final_norm, vdev, as_f32=True)
  lm_head = _upload_exl3_linear(spec, spec.lm_head, vdev, out_fp16=False, nt=True)

  # 3. Load all 40 decoder layers onto AMD:0 (~2.57 GiB dense weights)
  layers: list[NemoChonkDecoderLayerModule] = []
  for ls in spec.layers:
    attn_reader = WideResidualReader(_upload_dense_entry(spec, ls.dense_tensors["attn_read_logit"], vdev))
    attn_writer = WideResidualWriter(
      _upload_dense_entry(spec, ls.dense_tensors["attn_write_logit"], vdev),
      _upload_dense_entry(spec, ls.dense_tensors["attn_retention_logit"], vdev),
      max_forget=cfg.wide_residual_max_forget,
    )
    attn_norm = _upload_dense_entry(spec, ls.dense_tensors["attention_norm"], vdev)

    if ls.mixer_type == "gdp":
      mixer: NemoChonkGDPModule | NemoChonkSparseMQAModule = NemoChonkGDPModule(
        config=cfg,
        layer_idx=ls.layer_idx,
        q_proj=_upload_exl3_linear(spec, ls.exl3_linears["mixer.q_proj"], vdev),
        k_proj=_upload_exl3_linear(spec, ls.exl3_linears["mixer.k_proj"], vdev),
        v_proj=_upload_exl3_linear(spec, ls.exl3_linears["mixer.v_proj"], vdev),
        o_gate_proj=_upload_exl3_linear(spec, ls.exl3_linears["mixer.o_gate_proj"], vdev),
        o_proj=_upload_exl3_linear(spec, ls.exl3_linears["mixer.o_proj"], vdev),
        A_log=_upload_dense_entry(spec, ls.dense_tensors["mixer.A_log"], vdev),
        dt_bias=_upload_dense_entry(spec, ls.dense_tensors["mixer.dt_bias"], vdev),
        conv1d=_upload_dense_entry(spec, ls.dense_tensors["mixer.conv1d"], vdev),
        beta_proj=_upload_dense_entry(spec, ls.dense_tensors["mixer.beta_proj"], vdev, as_f32=False),
        decay_proj=_upload_dense_entry(spec, ls.dense_tensors["mixer.decay_proj"], vdev, as_f32=False),
        o_norm=_upload_dense_entry(spec, ls.dense_tensors["mixer.o_norm"], vdev),
        use_hip_kernels=use_hip_kernels,
      )
    else:
      mixer = NemoChonkSparseMQAModule(
        config=cfg,
        layer_idx=ls.layer_idx,
        q_proj=_upload_exl3_linear(spec, ls.exl3_linears["mixer.q_proj"], vdev),
        k_proj=_upload_exl3_linear(spec, ls.exl3_linears["mixer.k_proj"], vdev),
        v_proj=_upload_exl3_linear(spec, ls.exl3_linears["mixer.v_proj"], vdev),
        o_proj=_upload_exl3_linear(spec, ls.exl3_linears["mixer.o_proj"], vdev),
        indexer_q_input_norm_w=_upload_dense_entry(spec, ls.dense_tensors["mixer.indexer_q_input_norm.weight"], vdev),
        indexer_q_input_norm_b=_upload_dense_entry(spec, ls.dense_tensors["mixer.indexer_q_input_norm.bias"], vdev),
        indexer_wq_b=_upload_dense_entry(spec, ls.dense_tensors["mixer.indexer_wq_b"], vdev, as_f32=False),
        indexer_wk=_upload_dense_entry(spec, ls.dense_tensors["mixer.indexer_wk"], vdev, as_f32=False),
        indexer_k_norm_w=_upload_dense_entry(spec, ls.dense_tensors["mixer.indexer_k_norm.weight"], vdev),
        indexer_k_norm_b=_upload_dense_entry(spec, ls.dense_tensors["mixer.indexer_k_norm.bias"], vdev),
        indexer_weights_proj=_upload_dense_entry(spec, ls.dense_tensors["mixer.indexer_weights_proj"], vdev, as_f32=False),
        use_hip_kernels=use_hip_kernels,
      )

    ffn_reader = ffn_writer = ffn_norm = ffn_mod = None
    if ls.ffn_type != "none":
      ffn_reader = WideResidualReader(_upload_dense_entry(spec, ls.dense_tensors["ffn_read_logit"], vdev))
      ffn_writer = WideResidualWriter(
        _upload_dense_entry(spec, ls.dense_tensors["ffn_write_logit"], vdev),
        _upload_dense_entry(spec, ls.dense_tensors["ffn_retention_logit"], vdev),
        max_forget=cfg.wide_residual_max_forget,
      )
      ffn_norm = _upload_dense_entry(spec, ls.dense_tensors["ffn_norm"], vdev)

    if ls.ffn_type == "dense":
      ffn_mod = NemoChonkDenseFFNModule(
        w1=_upload_exl3_linear(spec, ls.exl3_linears["ffn.w1"], vdev),
        w2=_upload_exl3_linear(spec, ls.exl3_linears["ffn.w2"], vdev),
        clamp_scale=cfg.squared_relu_tanh_clamp_scale,
      )
    elif ls.ffn_type == "moe":
      assert ls.moe_layer_idx is not None
      ffn_mod = NemoChonkShortcutMoEModule(
        config=cfg,
        moe_layer_idx=ls.moe_layer_idx,
        shortcut_reader=WideResidualReader(_upload_dense_entry(spec, ls.dense_tensors["ffn.shortcut_read_logit"], vdev)),
        shortcut_pre_norm=_upload_dense_entry(spec, ls.dense_tensors["ffn.shortcut_pre_norm"], vdev),
        gate=_upload_dense_entry(spec, ls.dense_tensors["ffn.gate"], vdev),
        router_biases=_upload_dense_entry(spec, ls.dense_tensors["ffn.router_biases"], vdev),
        routed_down_proj=_upload_exl3_linear(spec, ls.exl3_linears["ffn.routed_expert_down_proj"], vdev),
        routed_expert_norm=_upload_dense_entry(spec, ls.dense_tensors["ffn.routed_expert_norm"], vdev),
        routed_up_proj=_upload_exl3_linear(spec, ls.exl3_linears["ffn.routed_expert_up_proj"], vdev),
        shared_w1=_upload_exl3_linear(spec, ls.exl3_linears["ffn.shared_w1"], vdev),
        shared_w2=_upload_exl3_linear(spec, ls.exl3_linears["ffn.shared_w2"], vdev),
        expert_cache=expert_cache,
        vram_device=vdev,
        ram_device=rdev,
        use_hip_kernels=use_hip_kernels,
      )

    layers.append(
      NemoChonkDecoderLayerModule(
        layer_idx=ls.layer_idx,
        mixer_type=ls.mixer_type,
        ffn_type=ls.ffn_type,
        attn_reader=attn_reader,
        attn_writer=attn_writer,
        attention_norm=attn_norm,
        mixer=mixer,
        ffn_reader=ffn_reader,
        ffn_writer=ffn_writer,
        ffn_norm=ffn_norm,
        ffn=ffn_mod,
        rms_norm_eps=cfg.rms_norm_eps,
      )
    )

  model = NemoChonkTextModel(
    config=cfg,
    embed_tokens=embed_tokens,
    layers=layers,
    wide_residual_readout=wr_readout,
    final_norm=final_norm,
    lm_head=lm_head,
    expert_cache=expert_cache,
    vram_device=vdev,
    ram_device=rdev,
    target_layer_ids=target_layer_ids,
    tap_after_layer=tap_after_layer,
    tap_mode=tap_mode,
  )
  if verbose:
    dt = time.perf_counter() - t0
    print(
      f"[nemochonk] Loaded 40 layers (32 GDP + 8 SparseMQA, 28 ShortcutMoE + 4 Dense) "
      f"onto {vdev} (embed host={embed_host}) in {dt:.2f}s",
      flush=True,
    )
  return model, spec
