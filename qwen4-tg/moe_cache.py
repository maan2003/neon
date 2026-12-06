"""3-tier zero-duplication dynamic MoE expert cache for tinygrad on dual-AMD KFD.

Architecture:
  - Tier 0 (Static VRAM): Leading layers pinned permanently on AMD:0 VRAM
    (zero host RAM copy, untouched by the cache).
  - Tier 1 (Dynamic VRAM Banks): Fixed preallocated Buffer banks on AMD:0 VRAM
    grouped by matching expert quantization signature (gate_typ, up_typ, down_typ,
    dim, hidden_dim, has_gate_up). Fixed Buffer addresses mean TinyJit captures
    once and never recompiles as experts are promoted/evicted in place.
  - Tier 2 (Backing Store): Full layer weights resident on AMD:1 KFD USERPTR
    (host=True, cpu_access=True, nolru=True), AMD:1 UMA VRAM, AMD:0 GTT, or CPU.

Zero-Sync Forward Pass:
  - Each cached layer owns a tiny (num_experts,) int32 slot_map view on AMD:0
    mapping expert_id -> vram_slot (>=0) or -1 (miss).
  - On-GPU lookup produces:
      sel_gpu = slot_map[sel]                  # vram_slot for hits, -1 for misses
      sel_apu = (sel_gpu >= 0).where(-1, sel)  # -1 for hits, expert_id for misses
  - amd_gemv_quant_f32 early-returns and outputs 0.0f for any sel == -1 without
    touching weight memory. AMD:0 runs only hits out of VRAM (256 GB/s) while
    AMD:1 concurrently runs only misses out of DDR5 (50 GB/s), then their
    partial sums are added.
  - Selected expert IDs are written in-place to a tiny coherent host-visible
    route_log buffer on AMD:0 (chained via UOp.after, same idiom as KV/SSM state).
    After out.item() naturally synchronizes AMD:0, cache.step() reads the 1 KiB
    log from RAM with zero extra GPU sync, updates lazy-decay EMAs in O(1), and
    promotes hot misses subject to frequency-gated hysteresis + per-step budget.
"""
from __future__ import annotations

import array
import ctypes
import heapq
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.helpers import unwrap
from tinygrad.llm.gguf import _GGML_QUANT
from tinygrad.llm.model import (
  ExpertGating,
  ExpertWeights,
  FFNBlock,
  Transformer,
  _QUANT_TYPES,
  _amd_target,
  _iq_lut,
  _run_kernel,
  amd_custom_kernels_supported,
  gated_activation,
  pairwise_topk,
  topk_mask,
)
from tinygrad.uop.ops import Ops

# Qwen4-35B-A3B-UD-IQ3_XXS known per-layer MoE sizes (MiB) used by make_device_map
_QWEN4_DEFAULT_LAYER_MIB: dict[int, float] = {
  **{i: 306.0 for i in range(0, 24)},
  **{i: 416.0 for i in range(24, 32)},
  **{i: 356.0 for i in range(32, 40)},
}

# amd_gemv_quant_f32.uir declares num_experts template param with vmin_vmax=[0, 512].
_UIR_MAX_NUM_EXPERTS = 512

_ATOMIC_FENCE_FN: Callable[[int], None] | None = None
_ATOMIC_FENCE_INIT = False


def _publish_vram_writes() -> None:
  """Flush CPU write-combining buffers (ReBAR writes) before the GPU reads VRAM."""
  global _ATOMIC_FENCE_FN, _ATOMIC_FENCE_INIT
  if not _ATOMIC_FENCE_INIT:
    _ATOMIC_FENCE_INIT = True
    for soname in ("libatomic.so.1", "libatomic.so"):
      try:
        lib = ctypes.CDLL(soname)
        fn = lib.atomic_thread_fence
        fn.argtypes = [ctypes.c_int]
        fn.restype = None
        _ATOMIC_FENCE_FN = fn
        break
      except OSError:
        continue
  if _ATOMIC_FENCE_FN is not None:
    _ATOMIC_FENCE_FN(5)  # memory_order_seq_cst -> mfence on x86_64


def make_device_map(
  n_static: int = 10,
  num_blocks: int = 40,
  vram_device: str = "AMD:0",
  apu_device: str = "AMD:1",
  apu_userptr_budget_mb: float = 7850.0,
  apu_uma_budget_mb: float = 450.0,
  layer_sizes_mb: dict[int, float] | None = None,
  embed_device: str = "CPU",
) -> Callable[[str], tuple[str, bool]]:
  """Build a zero-duplication device_map for Transformer.from_gguf.

  Placement policy for blk.{il}.ffn_{gate,up,down,gate_up}_exps.weight:
    - il < n_static: Tier 0 static VRAM on vram_device (host=False).
    - Remaining layers: pack up to apu_userptr_budget_mb onto apu_device USERPTR
      (host=True), up to apu_uma_budget_mb onto apu_device UMA VRAM (host=False),
      and any remaining overflow layers onto vram_device GTT (host=True).
      All non-Tier-0 layers remain eligible for Tier 1 dynamic VRAM caching.
    - token_embd.weight -> embed_device (CPU by default, sliced on the fly).
    - All other weights (norms, attention, SSM, routers, shared experts, output)
      -> vram_device VRAM (host=False).
  """
  sizes = layer_sizes_mb if layer_sizes_mb is not None else _QWEN4_DEFAULT_LAYER_MIB
  layer_placement: dict[int, tuple[str, bool]] = {}
  userptr_used = 0.0
  uma_used = 0.0

  for il in range(num_blocks):
    if il < n_static:
      layer_placement[il] = (vram_device, False)
      continue
    sz = sizes.get(il, 356.0)
    if userptr_used + sz <= apu_userptr_budget_mb:
      layer_placement[il] = (apu_device, True)
      userptr_used += sz
    elif uma_used + sz <= apu_uma_budget_mb:
      layer_placement[il] = (apu_device, False)
      uma_used += sz
    else:
      layer_placement[il] = (vram_device, True)

  exp_re = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)_exps\.weight$")

  def device_map(name: str) -> tuple[str, bool]:
    if name == "token_embd.weight":
      return (embed_device, False)
    if (m := exp_re.match(name)) is not None:
      il = int(m.group(1))
      return layer_placement.get(il, (apu_device, True))
    return (vram_device, False)

  device_map.layer_placement = layer_placement  # type: ignore[attr-defined]
  return device_map


@dataclass
class CacheConfig:
  """Configuration for the 3-tier dynamic MoE expert cache."""
  vram_device: str = "AMD:0"
  vram_budget_mb: float = 1800.0
  slots_per_group: dict[int, int] | None = None
  static_layers: set[int] | None = None
  exclude_layers: set[int] = field(default_factory=set)
  decay: float = 0.995
  hysteresis: float = 1.5
  min_hits_free: int = 1
  min_hits_evict: int = 2
  max_promotes_per_step: int = 4
  max_promotes_prefill: int = 128
  cooldown_steps: int = 4
  update_interval: int = 1
  copy_mode: str = "rebar"  # "rebar" (WC BAR memcpy + fence) or "sdma" (host staging + SDMA)
  cache_prefill: bool = False
  max_prefill_chunk: int = 32


@dataclass(frozen=True)
class BankSignature:
  """Identifies layers that can share a single dynamic VRAM expert bank."""
  gate_typ: int
  up_typ: int  # -1 when fused gate_up
  down_typ: int
  dim: int
  hidden_dim: int
  expert_gate_up: bool


@dataclass
class StepStats:
  """Telemetry returned by MoECacheManager.step()."""
  mode: str  # "decode", "prefill", "prefill+decode", or "idle"
  selections: int = 0
  hits: int = 0
  misses: int = 0
  promotions: int = 0
  evictions: int = 0
  bytes_copied: int = 0
  copy_ms: float = 0.0
  step_ms: float = 0.0

  @property
  def hit_rate(self) -> float:
    return (self.hits / self.selections) if self.selections else 0.0


@dataclass
class _ProjBacking:
  """Zero-copy descriptor for one packed ExpertWeights projection on Tier 2."""
  ew: ExpertWeights
  buf: Buffer
  base_offset: int
  expert_bytes: int
  ggml_type: int
  in_features: int
  out_features: int
  has_host_mv: bool

  def read_expert(self, expert_id: int) -> memoryview:
    off = self.base_offset + expert_id * self.expert_bytes
    if self.has_host_mv:
      return self.buf.host.mv[off : off + self.expert_bytes]
    return self.buf.view(self.expert_bytes, off).ensure_allocated().as_memoryview()


def _extract_packed_buffer(packed: Tensor) -> tuple[Buffer, int]:
  """Extract (base_buffer, byte_offset) from a packed uint8 weight Tensor without realizing."""
  u = packed.uop
  while u.op in (Ops.RESHAPE, Ops.BITCAST, Ops.AFTER, Ops.STAGE):
    u = u.src[0]
  buf = u.buffer
  assert isinstance(buf, Buffer), f"expected single-device Buffer, got {type(buf)}"
  buf.ensure_allocated()
  return buf.base, buf.offset


def _proj_expert_bytes(ggml_type: int, out_features: int, in_features: int) -> int:
  blk_elems, blk_bytes = _GGML_QUANT[ggml_type]
  assert (out_features * in_features) % blk_elems == 0
  return (out_features * in_features // blk_elems) * blk_bytes


def _is_tier0_vram(buf: Buffer, vram_device: str) -> bool:
  return buf.device == vram_device and not buf.options.host


class _BankProj:
  """One preallocated fixed VRAM bank buffer for a projection (gate, up, gate_up, or down)."""
  def __init__(
    self,
    device: str,
    n_slots: int,
    expert_bytes: int,
    ggml_type: int,
    in_features: int,
    out_features: int,
    copy_mode: str,
  ):
    self.device = device
    self.n_slots = n_slots
    self.expert_bytes = expert_bytes
    self.ggml_type = ggml_type
    self.in_features = in_features
    self.out_features = out_features
    self.raw_bytes = n_slots * expert_bytes
    self.copy_mode = copy_mode

    spec = BufferSpec(cpu_access=(copy_mode == "rebar"), nolru=True)
    self.buf = Buffer(device, self.raw_bytes, options=spec, preallocate=True)
    # Fixed flat uint8 tensor whose underlying Buffer never moves -> TinyJit stable!
    self.tensor = Tensor(UOp.from_buffer(self.buf, dtypes.uint8))
    self._host_mv = self.buf.host.mv if copy_mode == "rebar" else None
    self._slot_views: dict[int, Buffer] = {}
    self._staging_view: Buffer | None = None

  def write_slot(self, slot: int, src_mv: memoryview, staging_buf: Buffer | None = None) -> None:
    off = slot * self.expert_bytes
    sz = self.expert_bytes
    if self.copy_mode == "rebar":
      assert self._host_mv is not None
      self._host_mv[off : off + sz] = src_mv
      return
    assert staging_buf is not None and staging_buf.nbytes >= sz
    staging_buf.host.mv[:sz] = src_mv
    dst_view = self._slot_views.get(slot)
    if dst_view is None:
      dst_view = self.buf.view(sz, off).ensure_allocated()
      self._slot_views[slot] = dst_view
    if self._staging_view is None or self._staging_view.base is not staging_buf.base or self._staging_view.offset != staging_buf.offset:
      self._staging_view = staging_buf.view(sz, 0).ensure_allocated()
    dst_view.copy_from(self._staging_view)


class ExpertBank:
  """Shared Tier 1 dynamic VRAM bank serving a group of matching-quant MoE layers."""
  def __init__(
    self,
    group_id: int,
    sig: BankSignature,
    vram_device: str,
    n_slots: int,
    copy_mode: str,
  ):
    assert n_slots >= 1, f"n_slots must be >= 1, got {n_slots}"
    self.group_id = group_id
    self.sig = sig
    self.vram_device = vram_device
    self.n_slots = n_slots
    self.copy_mode = copy_mode
    self.layer_ids: list[int] = []

    self.projs: dict[str, _BankProj] = {}
    if sig.expert_gate_up:
      gu_bytes = _proj_expert_bytes(sig.gate_typ, 2 * sig.hidden_dim, sig.dim)
      self.projs["gate_up"] = _BankProj(vram_device, n_slots, gu_bytes, sig.gate_typ, sig.dim, 2 * sig.hidden_dim, copy_mode)
    else:
      g_bytes = _proj_expert_bytes(sig.gate_typ, sig.hidden_dim, sig.dim)
      u_bytes = _proj_expert_bytes(sig.up_typ, sig.hidden_dim, sig.dim)
      self.projs["gate"] = _BankProj(vram_device, n_slots, g_bytes, sig.gate_typ, sig.dim, sig.hidden_dim, copy_mode)
      self.projs["up"] = _BankProj(vram_device, n_slots, u_bytes, sig.up_typ, sig.dim, sig.hidden_dim, copy_mode)
    d_bytes = _proj_expert_bytes(sig.down_typ, sig.dim, sig.hidden_dim)
    self.projs["down"] = _BankProj(vram_device, n_slots, d_bytes, sig.down_typ, sig.hidden_dim, sig.dim, copy_mode)

    self.expert_total_bytes = sum(p.expert_bytes for p in self.projs.values())
    self.total_vram_bytes = self.expert_total_bytes * n_slots

    # Slot ownership & replacement metadata
    self.slot_owner: list[tuple[int, int] | None] = [None] * n_slots  # slot -> (cache_idx, expert_id)
    self.slot_promoted_step: list[int] = [-10**9] * n_slots
    self.free_slots: list[int] = list(range(n_slots - 1, -1, -1))
    # Lazy min-heap of (scaled_score_at_push, slot) for O(log N) coldest resident lookup
    self._min_heap: list[tuple[float, int]] = []

    # Group telemetry
    self.promotions = 0
    self.evictions = 0

  @property
  def occupied(self) -> int:
    return self.n_slots - len(self.free_slots)

  def rebuild_heap(self, scores: array.array, num_experts: int) -> None:
    self._min_heap = [
      (scores[owner[0] * num_experts + owner[1]], slot)
      for slot, owner in enumerate(self.slot_owner)
      if owner is not None
    ]
    heapq.heapify(self._min_heap)

  def copy_expert_into_slot(
    self, slot: int, layer: CachedLayer, expert_id: int, staging_buf: Buffer | list[Buffer] | None
  ) -> int:
    if self.copy_mode == "sdma":
      # Pipeline all projections of one expert using disjoint staging slots, then sync SDMA once
      # before staging buffers can be reused by the next expert (prevents async SDMA torn reads!).
      if isinstance(staging_buf, list):
        for idx, (name, bproj) in enumerate(self.projs.items()):
          src_mv = layer.backing[name].read_expert(expert_id)
          bproj.write_slot(slot, src_mv, staging_buf=staging_buf[idx])
        Device[self.vram_device].synchronize()
      else:
        for name, bproj in self.projs.items():
          src_mv = layer.backing[name].read_expert(expert_id)
          bproj.write_slot(slot, src_mv, staging_buf=staging_buf)
          Device[self.vram_device].synchronize()
      return self.expert_total_bytes
    for name, bproj in self.projs.items():
      src_mv = layer.backing[name].read_expert(expert_id)
      bproj.write_slot(slot, src_mv, staging_buf=None)
    return self.expert_total_bytes


class CachedLayer:
  """Per-layer cache descriptors, slot_map view, route_log views, and Tier 2 backings."""
  def __init__(
    self,
    layer_id: int,
    cache_idx: int,
    block: FFNBlock,
    bank: ExpertBank,
    backing: dict[str, _ProjBacking],
    slot_map_buf: Buffer,
    route_log_buf: Buffer,
    prefill_log_buf: Buffer,
    num_experts: int,
    k: int,
    max_prefill_chunk: int,
    vram_arch: int | None,
    edev_arch: int | None,
  ):
    self.layer_id = layer_id
    self.cache_idx = cache_idx
    self.block = block
    self.bank = bank
    self.backing = backing
    self.edev = backing["down"].buf.device
    self.num_experts = num_experts
    self.k = k
    self.max_prefill_chunk = max_prefill_chunk
    self.vram_arch = vram_arch
    self.edev_arch = edev_arch

    # Keep view Buffer references alive so UOp.from_buffer(-id(buf)) stays unique and valid!
    self.slot_map_buf = slot_map_buf
    self.route_log_buf = route_log_buf
    self.prefill_log_buf = prefill_log_buf

    self.slot_map_tensor = Tensor(UOp.from_buffer(slot_map_buf, dtypes.int32))  # (num_experts,)
    self.route_log_tensor = Tensor(UOp.from_buffer(route_log_buf, dtypes.int32))  # (k,)
    self.prefill_log_tensor = Tensor(UOp.from_buffer(prefill_log_buf, dtypes.int32)).reshape(max_prefill_chunk, k)

    self.orig_feed_forward = block._feed_forward
    self.selections = 0
    self.hits = 0


def _run_bank_proj(
  bproj: _BankProj,
  sel_gpu: Tensor,
  x: Tensor,
  arch: int | None,
  backing_ew: ExpertWeights,
  sel_orig: Tensor,
) -> Tensor:
  """Execute one projection out of a Tier 1 VRAM bank with sel_gpu (-1 = skip -> 0.0f)."""
  T = sel_gpu.shape[1]
  sel_p, x_p = (sel_gpu, x) if isinstance(T, int) else (sel_gpu.pad_to(sel_gpu.max_shape, value=-1), x.pad_to(x.max_shape))
  B, Tm, slots = (int(s) for s in sel_p.shape[-3:])
  x_slots = int(x_p.shape[-2])
  x_rows = B * Tm * x_slots
  x_flat = x_p.float().contiguous().reshape(x_rows, bproj.in_features)
  out_shape = (B * Tm * slots, bproj.out_features)

  assert arch is not None, "Tier 1 bank execution requires AMD custom kernel support"
  out = _run_kernel(
    "amd_gemv_quant_f32",
    out_shape,
    bproj.device,
    bproj.tensor,
    x_flat,
    sel_p.cast(dtypes.int32).flatten().contiguous(),
    _iq_lut(bproj.ggml_type, bproj.device),
    axis=None,
    qtype=bproj.ggml_type,
    tokens=B * Tm * slots,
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
  assert out is not None, f"amd_gemv_quant_f32 failed for bank qtype={bproj.ggml_type}"
  ret = out.reshape(B, Tm, slots, bproj.out_features)
  if not isinstance(T, int):
    ret = ret[..., :T, :, :]

  # Optional per-expert scale / bias (Qwen4 has neither; guarded for general models)
  if backing_ew.scale is not None or hasattr(backing_ew, "bias"):
    hit_mask = (sel_gpu >= 0).unsqueeze(-1)
    safe_orig = sel_orig.maximum(0)
    if backing_ew.scale is not None:
      ret = ret * backing_ew.scale.to(bproj.device)[safe_orig].unsqueeze(-1)
    if hasattr(backing_ew, "bias"):
      ret = ret + hit_mask.where(backing_ew.bias.to(bproj.device)[safe_orig], 0.0)
  return ret


def _run_backing_proj(
  ew: ExpertWeights,
  sel_apu: Tensor,
  x: Tensor,
  edev_arch: int | None,
) -> Tensor:
  """Execute one Tier 2 backing projection with sel_apu (-1 = skip -> 0.0f)."""
  if (
    edev_arch is not None
    and ew.use_custom_quant
    and ew.weight_scale_inv is None
    and ew.ggml_type in _QUANT_TYPES
    and not (ew.weight.uop.axis == 0 and hasattr(ew, "bias"))
  ):
    out = ew._custom_moe(sel_apu, x, (edev_arch,))
    if out is not None:
      if ew.scale is not None or hasattr(ew, "bias"):
        valid = (sel_apu >= 0).unsqueeze(-1)
        safe = sel_apu.maximum(0)
        if ew.scale is not None:
          out = out * ew.scale[safe].unsqueeze(-1)
        if hasattr(ew, "bias"):
          out = out + valid.where(ew.bias[safe], 0.0)
      return out

  # Safe fallback for CPU or non-custom-kernel paths (avoid negative indexing on weight/bias/scale!)
  valid = (sel_apu >= 0).unsqueeze(-1)
  ret = ew(sel_apu.maximum(0), x)
  return valid.where(ret, 0.0)


class FrequencyHysteresisPolicy:
  """Pure-Python O(1)-update lazy-decay EMA + frequency-gated hysteresis eviction policy.

  Maintains scaled_scores[idx] such that true_ema[idx] == scaled_scores[idx] / scale.
  Each step multiplies `scale` by 1/decay (renormalizing only when scale > 1e12,
  every ~5500 steps at decay=0.995), so updating a hit is a single float addition
  and hysteresis comparison `ema[a] > h * ema[b]` is simply `scaled[a] > h * scaled[b]`.
  """
  def __init__(
    self,
    num_layers: int,
    num_experts: int,
    decay: float = 0.995,
    hysteresis: float = 1.5,
    min_hits_free: int = 1,
    min_hits_evict: int = 2,
    cooldown_steps: int = 4,
  ):
    assert 0.0 < decay <= 1.0, f"decay must be in (0, 1], got {decay}"
    assert hysteresis >= 1.0, f"hysteresis must be >= 1.0, got {hysteresis}"
    self.num_layers = num_layers
    self.num_experts = num_experts
    self.decay = decay
    self.inv_decay = 1.0 / decay
    self.hysteresis = hysteresis
    self.min_hits_free = min_hits_free
    self.min_hits_evict = min_hits_evict
    self.cooldown_steps = cooldown_steps

    total = num_layers * num_experts
    self.scores = array.array("d", [0.0]) * total
    self.hits = array.array("I", [0]) * total
    self.scale = 1.0
    self.step_count = 0

  def advance_step(self, n_steps: int = 1) -> bool:
    """Advance decay clock by n_steps. Returns True iff scores were renormalized."""
    if n_steps <= 0:
      return False
    self.step_count += n_steps
    if self.decay < 1.0:
      self.scale *= self.inv_decay ** n_steps
      if self.scale > 1e12:
        inv = 1.0 / self.scale
        scores = self.scores
        for i in range(len(scores)):
          scores[i] *= inv
        self.scale = 1.0
        return True
    return False

  def record_hit(self, cache_idx: int, expert_id: int, weight: float = 1.0) -> float:
    flat = cache_idx * self.num_experts + expert_id
    self.scores[flat] += self.scale * weight
    self.hits[flat] += 1
    return self.scores[flat]

  def true_ema(self, cache_idx: int, expert_id: int) -> float:
    return self.scores[cache_idx * self.num_experts + expert_id] / self.scale

  def scaled_score(self, cache_idx: int, expert_id: int) -> float:
    return self.scores[cache_idx * self.num_experts + expert_id]

  def hit_count(self, cache_idx: int, expert_id: int) -> int:
    return self.hits[cache_idx * self.num_experts + expert_id]


class MoECacheManager:
  """3-tier zero-duplication dynamic MoE expert cache controller."""

  def __init__(self, model: Transformer, config: CacheConfig | None = None):
    self.model = model
    self.config = config if config is not None else CacheConfig()
    cfg = self.config
    assert cfg.copy_mode in ("rebar", "sdma"), f"copy_mode must be 'rebar' or 'sdma', got {cfg.copy_mode!r}"

    self.vram_device = Device.canonicalize(cfg.vram_device)
    self.num_experts = model.config.num_experts
    self.k = model.config.num_experts_per_tok
    assert self.num_experts > 0 and self.k > 0, "Model does not appear to be an MoE Transformer"

    vram_target = _amd_target(self.vram_device)
    self.vram_arch = vram_target[0] if vram_target is not None else None

    # 1. Inspect every MoE block and classify Tier 0 (static VRAM) vs Tier 2 (dynamic backing).
    self.static_layer_ids: list[int] = []
    self.excluded_layer_ids: list[int] = []
    grouped_candidates: dict[BankSignature, list[tuple[int, FFNBlock, dict[str, _ProjBacking]]]] = {}

    for il, blk in enumerate(model.blk):
      if not hasattr(blk, "ffn_down_exps"):
        continue
      if il in cfg.exclude_layers:
        self.excluded_layer_ids.append(il)
        continue

      # Ensure quantized packed descriptors are populated without realizing decoded weights.
      projs_ew: dict[str, ExpertWeights] = (
        {"gate_up": blk.ffn_gate_up_exps, "down": blk.ffn_down_exps}
        if blk.config.expert_gate_up
        else {"gate": blk.ffn_gate_exps, "up": blk.ffn_up_exps, "down": blk.ffn_down_exps}
      )
      for ew in projs_ew.values():
        if ew.ggml_type is None:
          ew.set_quantized()

      if any(ew.ggml_type not in _QUANT_TYPES or getattr(ew, "packed", None) is None for ew in projs_ew.values()):
        self.excluded_layer_ids.append(il)
        continue

      backing: dict[str, _ProjBacking] = {}
      all_tier0 = True
      for name, ew in projs_ew.items():
        buf, off = _extract_packed_buffer(ew.packed)
        if not _is_tier0_vram(buf, self.vram_device):
          all_tier0 = False
        qtype = unwrap(ew.ggml_type)
        out_f = int(ew.weight.shape[1])
        in_f = int(ew.in_features)
        eb = _proj_expert_bytes(qtype, out_f, in_f)
        has_host = buf.get_storage().host is not None
        backing[name] = _ProjBacking(ew, buf, off, eb, qtype, in_f, out_f, has_host)

      if (cfg.static_layers is not None and il in cfg.static_layers) or (cfg.static_layers is None and all_tier0):
        self.static_layer_ids.append(il)
        continue

      expert_dim = blk.config.expert_latent_dim or blk.config.dim
      if blk.config.expert_gate_up:
        sig = BankSignature(backing["gate_up"].ggml_type, -1, backing["down"].ggml_type, expert_dim, blk.config.hidden_dim, True)
      else:
        sig = BankSignature(
          backing["gate"].ggml_type, backing["up"].ggml_type, backing["down"].ggml_type, expert_dim, blk.config.hidden_dim, False
        )
      grouped_candidates.setdefault(sig, []).append((il, blk, backing))

    # 2. Allocate Tier 1 dynamic VRAM banks per signature group within vram_budget_mb.
    self.banks: list[ExpertBank] = []
    self._sig_to_bank: dict[BankSignature, ExpertBank] = {}
    ordered_sigs = list(grouped_candidates.keys())

    if ordered_sigs:
      slot_counts = self._compute_slot_counts(ordered_sigs, grouped_candidates, cfg)
      for gid, sig in enumerate(ordered_sigs):
        n_slots = slot_counts[gid]
        if n_slots <= 0:
          for il, _, _ in grouped_candidates[sig]:
            self.excluded_layer_ids.append(il)
          continue
        bank = ExpertBank(gid, sig, self.vram_device, n_slots, cfg.copy_mode)
        self.banks.append(bank)
        self._sig_to_bank[sig] = bank

    # 3. Allocate shared coherent host buffers for slot_map, decode route_log, prefill route_log.
    cached_specs: list[tuple[int, FFNBlock, ExpertBank, dict[str, _ProjBacking]]] = []
    for sig, items in grouped_candidates.items():
      if sig not in self._sig_to_bank:
        continue
      bank = self._sig_to_bank[sig]
      for il, blk, backing in items:
        cached_specs.append((il, blk, bank, backing))
    cached_specs.sort(key=lambda x: x[0])

    self.layers: list[CachedLayer] = []
    self.layer_by_id: dict[int, CachedLayer] = {}
    n_cached = len(cached_specs)

    self._coherent_spec = BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True)
    if n_cached > 0:
      self.slot_map_buf = Buffer(self.vram_device, n_cached * self.num_experts * 4, options=self._coherent_spec, preallocate=True)
      self.route_log_buf = Buffer(self.vram_device, n_cached * self.k * 4, options=self._coherent_spec, preallocate=True)
      self.prefill_log_buf = Buffer(
        self.vram_device, n_cached * cfg.max_prefill_chunk * self.k * 4, options=self._coherent_spec, preallocate=True
      )
      self._slot_map_i32 = self.slot_map_buf.host.view(fmt="i")
      self._route_log_i32 = self.route_log_buf.host.view(fmt="i")
      self._prefill_log_i32 = self.prefill_log_buf.host.view(fmt="i")
      for i in range(len(self._slot_map_i32)):
        self._slot_map_i32[i] = -1
      for i in range(len(self._route_log_i32)):
        self._route_log_i32[i] = -1
      for i in range(len(self._prefill_log_i32)):
        self._prefill_log_i32[i] = -1
      _publish_vram_writes()
    else:
      self.slot_map_buf = None
      self.route_log_buf = None
      self.prefill_log_buf = None
      self._slot_map_i32 = None
      self._route_log_i32 = None
      self._prefill_log_i32 = None

    # CPU-side mirror of slot_map for O(1) lookups without touching uncached host RAM
    self._slot_map_cpu = array.array("i", [-1]) * (n_cached * self.num_experts)

    # Reusable 3-slot host staging buffer (gate/up/down) on AMD:0 when copy_mode == "sdma"
    self._staging_base: Buffer | None = None
    self._staging_buf: list[Buffer] | None = None
    if cfg.copy_mode == "sdma" and self.banks:
      max_proj_bytes = max(p.expert_bytes for b in self.banks for p in b.projs.values())
      n_projs = max(len(b.projs) for b in self.banks)
      stride = ((max_proj_bytes + 4095) // 4096) * 4096
      self._staging_base = Buffer(
        self.vram_device, stride * n_projs, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True
      )
      self._staging_buf = [self._staging_base.view(stride, i * stride).ensure_allocated() for i in range(n_projs)]

    # 4. Instantiate CachedLayer objects and bind cached _feed_forward methods.
    for cache_idx, (il, blk, bank, backing) in enumerate(cached_specs):
      bank.layer_ids.append(il)
      edev = backing["down"].buf.device
      edev_target = _amd_target(edev)
      edev_arch = edev_target[0] if edev_target is not None else None

      assert self.slot_map_buf is not None and self.route_log_buf is not None and self.prefill_log_buf is not None
      sm_view = self.slot_map_buf.view(self.num_experts * 4, cache_idx * self.num_experts * 4).ensure_allocated()
      rl_view = self.route_log_buf.view(self.k * 4, cache_idx * self.k * 4).ensure_allocated()
      pl_view = self.prefill_log_buf.view(
        cfg.max_prefill_chunk * self.k * 4, cache_idx * cfg.max_prefill_chunk * self.k * 4
      ).ensure_allocated()

      cl = CachedLayer(
        il, cache_idx, blk, bank, backing, sm_view, rl_view, pl_view,
        self.num_experts, self.k, cfg.max_prefill_chunk, self.vram_arch, edev_arch,
      )
      self.layers.append(cl)
      self.layer_by_id[il] = cl
      blk._feed_forward = self._make_cached_feed_forward(cl)  # type: ignore[method-assign]

    self.policy = FrequencyHysteresisPolicy(
      num_layers=max(n_cached, 1),
      num_experts=self.num_experts,
      decay=cfg.decay,
      hysteresis=cfg.hysteresis,
      min_hits_free=cfg.min_hits_free,
      min_hits_evict=cfg.min_hits_evict,
      cooldown_steps=cfg.cooldown_steps,
    )

    # Global telemetry counters
    self._attached = True
    self._decode_steps = 0
    self._prefill_steps = 0
    self._total_selections = 0
    self._total_hits = 0
    self._decode_selections = 0
    self._decode_hits = 0
    self._total_promotions = 0
    self._total_evictions = 0
    self._total_bytes_copied = 0
    self._total_copy_ms = 0.0
    self._total_step_ms = 0.0

  @classmethod
  def attach(cls, model: Transformer, config: CacheConfig | None = None, **kwargs: Any) -> MoECacheManager:
    """Attach a 3-tier dynamic MoE expert cache to an already-loaded Transformer."""
    if config is not None and kwargs:
      raise ValueError("Pass either config or keyword arguments, not both")
    if config is None:
      config = CacheConfig(**kwargs)
    return cls(model, config)

  @staticmethod
  def _compute_slot_counts(
    sigs: list[BankSignature],
    grouped: dict[BankSignature, list[tuple[int, FFNBlock, dict[str, _ProjBacking]]]],
    cfg: CacheConfig,
  ) -> list[int]:
    if cfg.slots_per_group is not None:
      return [cfg.slots_per_group.get(gid, 0) for gid in range(len(sigs))]

    budget_bytes = int(cfg.vram_budget_mb * 1024 * 1024)
    if budget_bytes <= 0:
      return [0] * len(sigs)

    # Allocate slots so every cached layer gets approximately equal expected slots
    # (proportional to layer count in each quant group).
    expert_bytes_per_group: list[int] = []
    max_slots_per_group: list[int] = []
    layer_counts: list[int] = []
    for sig in sigs:
      items = grouped[sig]
      _, blk0, backing0 = items[0]
      eb = sum(p.expert_bytes for p in backing0.values())
      expert_bytes_per_group.append(eb)
      layer_counts.append(len(items))
      max_slots_per_group.append(len(items) * blk0.config.num_experts)

    weighted_cost = sum(lc * eb for lc, eb in zip(layer_counts, expert_bytes_per_group))
    slots_per_layer = budget_bytes / max(weighted_cost, 1)
    counts = [min(max_slots_per_group[i], max(1, int(math.floor(layer_counts[i] * slots_per_layer)))) for i in range(len(sigs))]

    while sum(c * eb for c, eb in zip(counts, expert_bytes_per_group)) > budget_bytes:
      best = max(range(len(counts)), key=lambda i: counts[i] * expert_bytes_per_group[i] if counts[i] > 1 else -1)
      if counts[best] <= 1:
        counts[best] = 0
        break
      counts[best] -= 1

    rem = budget_bytes - sum(c * eb for c, eb in zip(counts, expert_bytes_per_group))
    while True:
      added = False
      for i in range(len(counts)):
        if counts[i] < max_slots_per_group[i] and rem >= expert_bytes_per_group[i]:
          counts[i] += 1
          rem -= expert_bytes_per_group[i]
          added = True
      if not added:
        break
    return counts

  def _make_cached_feed_forward(self, cl: CachedLayer) -> Callable[[Tensor, Tensor | None], Tensor]:
    blk = cl.block
    bank = cl.bank
    cfg = self.config

    def _cached_feed_forward(x: Tensor, tokens: Tensor | None = None) -> Tensor:
      h = (blk.ffn_routed_down(x) if blk.config.expert_latent_dim else x).unsqueeze(2)  # (B, T, 1, D)
      logits = blk.ffn_gate_inp(x)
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
      probs = scores.gather(-1, sel)
      if gating == ExpertGating.SOFTMAX_WEIGHT:
        probs = probs.softmax(-1)
      if normalize_topk:
        probs = probs / probs.sum(axis=-1, keepdim=True)
      probs = probs * blk.config.routed_scaling_factor

      T = sel.shape[1]
      is_decode = isinstance(T, int) and T == 1
      B = int(sel.shape[0])
      Tm = int(T) if isinstance(T, int) else int(sel.max_shape[1])
      tokens_total = B * Tm * cl.k

      # Record selected expert IDs into coherent host-visible log buffer (zero sync).
      if is_decode:
        sel_log = sel[0, 0].cast(dtypes.int32)
        log_store = cl.route_log_tensor.uop.store(sel_log.uop)
      else:
        sel_pad = sel if isinstance(T, int) else sel.pad_to(sel.max_shape, value=-1)
        row0 = sel_pad[0].cast(dtypes.int32)
        if Tm > cl.max_prefill_chunk:
          row0 = row0[: cl.max_prefill_chunk]
        elif Tm < cl.max_prefill_chunk:
          row0 = row0.pad(((0, cl.max_prefill_chunk - Tm), (0, 0)), value=-1)
        log_store = cl.prefill_log_tensor.uop.store(row0.uop)

      # Chain log_store onto probs (32 bytes, always consumed downstream by weighted sum) rather than
      # returning a raw Ops.AFTER from _feed_forward, so callers calling .realize() directly always
      # bind out to a realized BUFFER (not an unrealized inner STAGE).
      probs = Tensor(probs.contiguous().uop.after(log_store))

      # Guard amd_gemv_quant_f32.uir num_experts<=512 WMMA limit when n_slots > 512.
      can_use_bank = (
        cl.vram_arch is not None
        and (is_decode or cfg.cache_prefill)
        and (bank.n_slots <= _UIR_MAX_NUM_EXPERTS or (cl.vram_arch == 11 and tokens_total < _UIR_MAX_NUM_EXPERTS))
      )

      edev = cl.edev
      if can_use_bank:
        # On-GPU slot lookup: zero host sync! Stage contiguous (B, T, k) int32 buffers once.
        sel_i32 = sel.cast(dtypes.int32)
        sel_gpu = cl.slot_map_tensor[sel_i32].contiguous()  # (B, T, k) int32: slot >= 0 on hit, -1 on miss
        is_hit = sel_gpu >= 0
        sel_apu = is_hit.where(-1, sel_i32).contiguous()  # (B, T, k) int32: -1 on hit, expert_id on miss

        # Tier 1: run hit experts on AMD:0 VRAM bank (misses early-return; explicitly masked to 0.0f)
        if blk.config.expert_gate_up:
          gate_g, up_g = _run_bank_proj(bank.projs["gate_up"], sel_gpu, h, cl.vram_arch, blk.ffn_gate_up_exps, sel_i32).chunk(2, -1)
        else:
          gate_g = _run_bank_proj(bank.projs["gate"], sel_gpu, h, cl.vram_arch, blk.ffn_gate_exps, sel_i32)
          up_g = _run_bank_proj(bank.projs["up"], sel_gpu, h, cl.vram_arch, blk.ffn_up_exps, sel_i32)
        x_down_g = _run_bank_proj(
          bank.projs["down"], sel_gpu, gated_activation(gate_g, up_g, blk.config).contiguous(), cl.vram_arch, blk.ffn_down_exps, sel_i32
        )
        out_gpu = (is_hit.unsqueeze(-1).where(x_down_g, 0.0) * probs.unsqueeze(-1)).sum(axis=-2)

        # Tier 2: concurrently run ONLY missed experts on edev (hits early-return; explicitly masked to 0.0f)
        if edev != x.device:
          sel_a, h_a = sel_apu.to(edev).contiguous(), h.to(edev)
          if blk.config.expert_gate_up:
            gate_a, up_a = _run_backing_proj(blk.ffn_gate_up_exps, sel_a, h_a, cl.edev_arch).chunk(2, -1)
          else:
            gate_a = _run_backing_proj(blk.ffn_gate_exps, sel_a, h_a, cl.edev_arch)
            up_a = _run_backing_proj(blk.ffn_up_exps, sel_a, h_a, cl.edev_arch)
          x_down_a = _run_backing_proj(
            blk.ffn_down_exps, sel_a, gated_activation(gate_a, up_a, blk.config).contiguous(), cl.edev_arch
          )
          out_apu = ((sel_a >= 0).unsqueeze(-1).where(x_down_a, 0.0) * probs.to(edev).unsqueeze(-1)).sum(axis=-2).to(x.device)
        else:
          if blk.config.expert_gate_up:
            gate_a, up_a = _run_backing_proj(blk.ffn_gate_up_exps, sel_apu, h, cl.edev_arch).chunk(2, -1)
          else:
            gate_a = _run_backing_proj(blk.ffn_gate_exps, sel_apu, h, cl.edev_arch)
            up_a = _run_backing_proj(blk.ffn_up_exps, sel_apu, h, cl.edev_arch)
          x_down_a = _run_backing_proj(
            blk.ffn_down_exps, sel_apu, gated_activation(gate_a, up_a, blk.config).contiguous(), cl.edev_arch
          )
          out_apu = ((sel_apu >= 0).unsqueeze(-1).where(x_down_a, 0.0) * probs.unsqueeze(-1)).sum(axis=-2)

        out = out_gpu + out_apu
      else:
        # Prefill bypass (still logs routes into prefill_log_tensor so cache warms immediately!)
        if edev != x.device:
          sel_e, h_e = sel.to(edev), h.to(edev)
          gate, up = (
            blk.ffn_gate_up_exps(sel_e, h_e).chunk(2, -1)
            if blk.config.expert_gate_up
            else (blk.ffn_gate_exps(sel_e, h_e), blk.ffn_up_exps(sel_e, h_e))
          )
          x_down = blk.ffn_down_exps(sel_e, gated_activation(gate, up, blk.config).contiguous())
          out = (x_down * probs.to(edev).unsqueeze(-1)).sum(axis=-2).to(x.device)
        else:
          gate, up = (
            blk.ffn_gate_up_exps(sel, h).chunk(2, -1)
            if blk.config.expert_gate_up
            else (blk.ffn_gate_exps(sel, h), blk.ffn_up_exps(sel, h))
          )
          x_down = blk.ffn_down_exps(sel, gated_activation(gate, up, blk.config).contiguous())
          out = (x_down * probs.unsqueeze(-1)).sum(axis=-2)

      if out.ndim == x.ndim + 1:
        out = out.sum(0)
      if blk.config.expert_latent_dim:
        out = blk.ffn_routed_up(blk.ffn_routed_norm(out))
      if hasattr(blk, "ffn_gate_shexp"):
        shexp = blk.ffn_down_shexp(gated_activation(blk.ffn_gate_shexp(x), blk.ffn_up_shexp(x), blk.config).contiguous())
        if hasattr(blk, "ffn_gate_inp_shexp"):
          shexp = shexp * (x * blk.ffn_gate_inp_shexp["weight"]).sum(axis=-1, keepdim=True).sigmoid()
        out = out + shexp
      return out

    return _cached_feed_forward

  def _set_slot_map(self, cache_idx: int, expert_id: int, slot: int) -> None:
    flat = cache_idx * self.num_experts + expert_id
    self._slot_map_cpu[flat] = slot
    assert self._slot_map_i32 is not None
    self._slot_map_i32[flat] = slot

  def _advance_clock(self, n_steps: int) -> None:
    if self.policy.advance_step(n_steps):
      for bank in self.banks:
        bank.rebuild_heap(self.policy.scores, self.num_experts)

  def _pop_coldest_victim(self, bank: ExpertBank, current_step: int) -> tuple[int, tuple[int, int], float] | None:
    """Pop the coldest eligible (past cooldown) resident slot from bank lazy min-heap."""
    deferred: list[tuple[float, int]] = []
    heap = bank._min_heap
    cooldown = self.policy.cooldown_steps
    scores = self.policy.scores
    ne = self.num_experts
    chosen: tuple[int, tuple[int, int], float] | None = None

    while heap:
      pushed_score, slot = heapq.heappop(heap)
      owner = bank.slot_owner[slot]
      if owner is None:
        continue
      cur_score = scores[owner[0] * ne + owner[1]]
      if cur_score != pushed_score:
        heapq.heappush(heap, (cur_score, slot))
        continue
      if current_step - bank.slot_promoted_step[slot] < cooldown:
        deferred.append((cur_score, slot))
        continue
      chosen = (slot, owner, cur_score)
      break

    for item in deferred:
      heapq.heappush(heap, item)
    return chosen

  def _promote_candidates(
    self,
    misses_by_bank: dict[ExpertBank, set[tuple[int, int]]],
    max_promotes: int,
  ) -> tuple[int, int, int, float]:
    """Promote hot misses into Tier 1 VRAM banks with frequency-gated hysteresis."""
    if max_promotes <= 0:
      return 0, 0, 0, 0.0

    ne = self.num_experts
    scores = self.policy.scores
    hits = self.policy.hits
    candidates: list[tuple[float, ExpertBank, int, int]] = []
    for bank, pairs in misses_by_bank.items():
      for cache_idx, expert_id in pairs:
        if self._slot_map_cpu[cache_idx * ne + expert_id] >= 0:
          continue
        candidates.append((scores[cache_idx * ne + expert_id], bank, cache_idx, expert_id))
    candidates.sort(key=lambda t: t[0], reverse=True)

    promotions = 0
    evictions = 0
    bytes_copied = 0
    t_copy = 0.0
    cur_step = self.policy.step_count
    hysteresis = self.policy.hysteresis
    min_free = self.policy.min_hits_free
    min_evict = self.policy.min_hits_evict
    rejected_banks: set[int] = set()

    for cand_score, bank, cache_idx, expert_id in candidates:
      if promotions >= max_promotes:
        break
      flat = cache_idx * ne + expert_id
      if self._slot_map_cpu[flat] >= 0:
        continue

      if bank.free_slots:
        if hits[flat] < min_free:
          continue
        slot = bank.free_slots.pop()
        victim_owner = None
      else:
        if bank.group_id in rejected_banks or hits[flat] < min_evict:
          continue
        victim = self._pop_coldest_victim(bank, cur_step)
        if victim is None:
          rejected_banks.add(bank.group_id)
          continue
        slot, victim_owner, victim_score = victim
        if cand_score <= hysteresis * victim_score:
          # Push victim back untouched; since candidates are sorted descending,
          # no remaining candidate in this bank can beat this victim either.
          heapq.heappush(bank._min_heap, (victim_score, slot))
          rejected_banks.add(bank.group_id)
          continue

      # Clear evicted owner slot_map entry before overwriting slot bytes.
      if victim_owner is not None:
        self._set_slot_map(victim_owner[0], victim_owner[1], -1)
        evictions += 1
        bank.evictions += 1

      t0 = time.perf_counter()
      bytes_copied += bank.copy_expert_into_slot(slot, self.layers[cache_idx], expert_id, self._staging_buf)
      t_copy += (time.perf_counter() - t0) * 1000.0

      bank.slot_owner[slot] = (cache_idx, expert_id)
      bank.slot_promoted_step[slot] = cur_step
      heapq.heappush(bank._min_heap, (cand_score, slot))
      self._set_slot_map(cache_idx, expert_id, slot)
      promotions += 1
      bank.promotions += 1

    if promotions > 0 and self.config.copy_mode == "rebar":
      _publish_vram_writes()

    return promotions, evictions, bytes_copied, t_copy

  def step(self, force_promote: bool = False) -> StepStats:
    """Drain GPU route logs (zero extra GPU sync), update EMAs, and promote hot experts.

    Call this immediately after each generated token (after out.item() has completed)
    or after each realized prefill chunk. Automatically detects prefill vs decode.
    """
    t0 = time.perf_counter()
    if not self.layers:
      return StepStats(mode="idle")

    assert self._route_log_i32 is not None and self._prefill_log_i32 is not None
    k = self.k
    ne = self.num_experts
    max_p = self.config.max_prefill_chunk

    has_prefill = self._prefill_log_i32[0] >= 0
    has_decode = self._route_log_i32[0] >= 0
    if not has_prefill and not has_decode:
      return StepStats(mode="idle")

    total_sel = 0
    total_hits = 0
    misses_by_bank: dict[ExpertBank, set[tuple[int, int]]] = {}
    mode = "decode"

    # 1. Process any recorded prefill chunk routes first.
    if has_prefill:
      mode = "prefill" if not has_decode else "prefill+decode"
      self._prefill_steps += 1
      p_view = self._prefill_log_i32
      chunk_toks = 0
      for t in range(max_p):
        if p_view[t * k] >= 0:
          chunk_toks += 1
      self._advance_clock(max(chunk_toks, 1))
      for cache_idx, cl in enumerate(self.layers):
        base = cache_idx * max_p * k
        bank = cl.bank
        sm_base = cache_idx * ne
        for idx in range(base, base + max_p * k):
          eid = p_view[idx]
          if eid < 0:
            continue
          p_view[idx] = -1
          if eid >= ne:
            continue
          total_sel += 1
          cl.selections += 1
          self.policy.record_hit(cache_idx, eid)
          if self._slot_map_cpu[sm_base + eid] >= 0:
            total_hits += 1
            cl.hits += 1
          else:
            misses_by_bank.setdefault(bank, set()).add((cache_idx, eid))

    # 2. Process decode token routes (1 token x k experts per cached layer).
    decode_sel = 0
    decode_hits = 0
    if has_decode:
      self._decode_steps += 1
      self._advance_clock(1)
      r_view = self._route_log_i32
      for cache_idx, cl in enumerate(self.layers):
        base = cache_idx * k
        bank = cl.bank
        sm_base = cache_idx * ne
        for j in range(k):
          eid = r_view[base + j]
          if eid < 0:
            continue
          r_view[base + j] = -1
          if eid >= ne:
            continue
          decode_sel += 1
          total_sel += 1
          cl.selections += 1
          self.policy.record_hit(cache_idx, eid)
          if self._slot_map_cpu[sm_base + eid] >= 0:
            decode_hits += 1
            total_hits += 1
            cl.hits += 1
          else:
            misses_by_bank.setdefault(bank, set()).add((cache_idx, eid))

    self._total_selections += total_sel
    self._total_hits += total_hits
    self._decode_selections += decode_sel
    self._decode_hits += decode_hits

    # 3. Promote hot misses respecting update_interval and per-step budget.
    should_promote = force_promote or has_prefill or (self._decode_steps % max(self.config.update_interval, 1) == 0)
    max_promotes = self.config.max_promotes_prefill if has_prefill else self.config.max_promotes_per_step
    promotions = evictions = bytes_copied = 0
    copy_ms = 0.0
    if should_promote and misses_by_bank:
      promotions, evictions, bytes_copied, copy_ms = self._promote_candidates(misses_by_bank, max_promotes)

    step_ms = (time.perf_counter() - t0) * 1000.0
    self._total_promotions += promotions
    self._total_evictions += evictions
    self._total_bytes_copied += bytes_copied
    self._total_copy_ms += copy_ms
    self._total_step_ms += step_ms

    return StepStats(
      mode=mode,
      selections=total_sel,
      hits=total_hits,
      misses=total_sel - total_hits,
      promotions=promotions,
      evictions=evictions,
      bytes_copied=bytes_copied,
      copy_ms=copy_ms,
      step_ms=step_ms,
    )

  def warmup_experts(self, routes: dict[int, list[int]], score_boost: float = 10.0) -> int:
    """Explicitly pre-load specific (layer_id -> [expert_ids]) into Tier 1 VRAM banks."""
    misses_by_bank: dict[ExpertBank, set[tuple[int, int]]] = {}
    self._advance_clock(1)
    total_req = 0
    for layer_id, eids in routes.items():
      cl = self.layer_by_id.get(layer_id)
      if cl is None:
        continue
      for eid in eids:
        if 0 <= eid < self.num_experts:
          self.policy.record_hit(cl.cache_idx, eid, weight=score_boost)
          flat = cl.cache_idx * self.num_experts + eid
          self.policy.hits[flat] = max(self.policy.hits[flat], self.policy.min_hits_evict)
          misses_by_bank.setdefault(cl.bank, set()).add((cl.cache_idx, eid))
          total_req += 1
    if not misses_by_bank:
      return 0
    promotions, evictions, bytes_copied, copy_ms = self._promote_candidates(misses_by_bank, total_req)
    self._total_promotions += promotions
    self._total_evictions += evictions
    self._total_bytes_copied += bytes_copied
    self._total_copy_ms += copy_ms
    return promotions

  def evict_all(self) -> None:
    """Clear all dynamic VRAM cache slots (leaves EMA history intact)."""
    for bank in self.banks:
      for slot, owner in enumerate(bank.slot_owner):
        if owner is not None:
          self._set_slot_map(owner[0], owner[1], -1)
          bank.slot_owner[slot] = None
          bank.slot_promoted_step[slot] = -10**9
      bank.free_slots = list(range(bank.n_slots - 1, -1, -1))
      bank._min_heap.clear()
    _publish_vram_writes()

  def reset_stats(self) -> None:
    """Reset telemetry counters without clearing cached experts."""
    self._decode_steps = 0
    self._prefill_steps = 0
    self._total_selections = 0
    self._total_hits = 0
    self._decode_selections = 0
    self._decode_hits = 0
    self._total_promotions = 0
    self._total_evictions = 0
    self._total_bytes_copied = 0
    self._total_copy_ms = 0.0
    self._total_step_ms = 0.0
    for cl in self.layers:
      cl.selections = 0
      cl.hits = 0
    for bank in self.banks:
      bank.promotions = 0
      bank.evictions = 0

  def detach(self) -> None:
    """Restore original FFNBlock._feed_forward methods on all cached layers."""
    if not self._attached:
      return
    for cl in self.layers:
      cl.block._feed_forward = cl.orig_feed_forward  # type: ignore[method-assign]
    self._attached = False

  def generate(self, tokens: list[int], chunk_size: int = 32, temperature: float = 0.0) -> Iterator[int]:
    """Drop-in generator wrapping model.generate() that calls cache.step() on every prefill chunk and decode token."""
    model = self.model
    _chk_dev = model._packed_tok_embd[3] if hasattr(model, "_packed_tok_embd") else model.token_embd.weight.device
    if model.has_recurrent_block and not amd_custom_kernels_supported(_chk_dev):
      chunk_size = 1
    v_start_pos = UOp.variable("start_pos", 0, model.max_context - 1)
    v_toks = UOp.variable("toks", 1, chunk_size)
    temp = Tensor([temperature])
    t = Tensor(tokens + [0] * (model.max_context - len(tokens)), dtype="int32").reshape(1, model.max_context)
    start_pos = model.get_start_pos(tokens)
    out, prompt_len = None, len(tokens)
    while len(tokens) < model.max_context:
      n_toks = min(chunk_size, len(tokens) - start_pos)
      for i in model.config.ple.layers if model.config.ple else ():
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
    """Return structured cache performance statistics."""
    copy_gb_s = (self._total_bytes_copied / 1e9) / (self._total_copy_ms / 1000.0) if self._total_copy_ms > 0 else 0.0
    total_slots = sum(b.n_slots for b in self.banks)
    total_occ = sum(b.occupied for b in self.banks)
    total_vram_mb = sum(b.total_vram_bytes for b in self.banks) / (1024 * 1024)
    tier2_backends: dict[str, int] = {}
    for cl in self.layers:
      b = cl.backing["down"].buf
      k = f"{b.device}:host={int(bool(b.options.host))}"
      tier2_backends[k] = tier2_backends.get(k, 0) + 1
    return {
      "static_layers": len(self.static_layer_ids),
      "cached_layers": len(self.layers),
      "tier2_backends": tier2_backends,
      "excluded_layers": len(self.excluded_layer_ids),
      "banks": len(self.banks),
      "total_slots": total_slots,
      "occupied_slots": total_occ,
      "vram_mb": total_vram_mb,
      "decode_steps": self._decode_steps,
      "prefill_steps": self._prefill_steps,
      "hit_rate": (self._total_hits / self._total_selections) if self._total_selections else 0.0,
      "decode_hit_rate": (self._decode_hits / self._decode_selections) if self._decode_selections else 0.0,
      "total_selections": self._total_selections,
      "total_hits": self._total_hits,
      "promotions": self._total_promotions,
      "evictions": self._total_evictions,
      "bytes_copied_mb": self._total_bytes_copied / (1024 * 1024),
      "copy_ms": self._total_copy_ms,
      "step_ms": self._total_step_ms,
      "copy_gb_s": copy_gb_s,
      "per_bank": [
        {
          "group_id": b.group_id,
          "layers": len(b.layer_ids),
          "layer_range": f"{min(b.layer_ids)}..{max(b.layer_ids)}" if b.layer_ids else "",
          "slots": b.n_slots,
          "occupied": b.occupied,
          "vram_mb": b.total_vram_bytes / (1024 * 1024),
          "expert_mb": b.expert_total_bytes / (1024 * 1024),
          "promotions": b.promotions,
          "evictions": b.evictions,
        }
        for b in self.banks
      ],
    }

  def summary(self) -> str:
    s = self.stats()
    t2_str = ", ".join(f"{k}={v}L" for k, v in sorted(s["tier2_backends"].items()))
    lines = [
      f"MoECache: static={s['static_layers']}L | cached={s['cached_layers']}L ({t2_str}) across {s['banks']} banks "
      f"({s['occupied_slots']}/{s['total_slots']} slots, {s['vram_mb']:.1f} MiB VRAM, copy_mode={self.config.copy_mode})",
      f"  hit_rate={s['hit_rate']*100:.1f}% (decode={s['decode_hit_rate']*100:.1f}% over {s['decode_steps']} tok) | "
      f"promotes={s['promotions']} evicts={s['evictions']} | "
      f"copied={s['bytes_copied_mb']:.1f} MiB in {s['copy_ms']:.1f} ms ({s['copy_gb_s']:.2f} GB/s) | "
      f"ctrl_total={s['step_ms']:.1f} ms",
    ]
    for b in s["per_bank"]:
      lines.append(
        f"  bank[{b['group_id']}] blk.{b['layer_range']} ({b['layers']}L): "
        f"{b['occupied']}/{b['slots']} slots ({b['vram_mb']:.1f} MiB, {b['expert_mb']:.3f} MiB/exp) "
        f"prom={b['promotions']} evict={b['evictions']}"
      )
    return "\n".join(lines)
