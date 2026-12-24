#!/usr/bin/env python3
"""Pure-TinyGrad DBlaze-V2 (DFlash-2) Speculative Drafter for NemoChonk-Nano-95B-A7B.

Implements ``nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2`` (``hf-dflash2-v2-step4000``,
``DFlash2DraftModel``) with verified safetensors weights & shapes:
  - 5-layer bidirectional-block (``is_causal=False``), sliding-window (``W=2048``) GQA transformer
    (``hidden_size=3072``, ``intermediate_size=8192``, ``num_attention_heads=24``,
    ``num_key_value_heads=8``, ``head_dim=128``, ``rms_norm_eps=1e-5``, ``rope_theta=10000.0``,
    NeoX split-half RoPE).
  - Per-sublayer grouped dynamic 2-tap causal depthwise convolutions
    (``conv_kernel_size=2``, ``conv_group_size=16`` -> ``192`` groups -> ``kernel_projection [768, 3072]``).
  - 5-layer target context fusion (``fc: 15360 -> 3072``, ``hidden_norm``) from NemoChonk
    ``target_layer_ids = (4, 12, 20, 28, 36)`` out of 40 target layers (stream 0 output of
    layers ``[4, 12, 20, 28, 36]``, i.e. input stream 0 entering ``capture_blk_ids = (5, 13, 21, 29, 37)``).
  - Low-rank bilinear CandidateSelector (``selector_rank=256``, ``selector_top_k=16``,
    ``vocab_size=262144``, ``mask_token_id=999`` = ``<SPECIAL_999>``) over ``block_size=16``.
  - On-the-fly backbone quantization to ``Q4_1`` (~383 MiB total VRAM), ``Q5_K`` (~417 MiB total VRAM),
    or ``Q8_0`` (~622 MiB total VRAM), with zero-copy ``kv_proj`` slicing from ``qkv_proj`` and
    zero-VRAM pinned host (``AMD:0:host``) BF16 codebooks (256 MiB in host RAM, 0 MiB VRAM!).
  - Clean TinyGrad fallback ops for day-1 CPU/GPU parity + RDNA3 ``gfx1102`` custom kernels
    supporting ``in_features % 1024 == 0`` (``3072, 8192, 15360``), non-power-of-2 GQA (``24/8 = 3``),
    and ``T = 1..16``.
  - Dynamic-K ``(3, 5, 7)``, single-pass DDTree ``T in (4, 6, 8, 12, 16)`` Heavy-Light DFS tree
    drafting + lossless multi-child verification, and ``PLDMixer`` (zero-cost n-gram Prompt
    Lookup Decoding for coding/edit workflows).
"""

from __future__ import annotations

import argparse
import array
import functools
import json
import math
import os
import random
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

# Allow reusing battle-tested Qwen4 RDNA3 kernels & patched tinygrad when present
_REPO_ROOT = Path(__file__).resolve().parent.parent
_QWEN4_TG = _REPO_ROOT / "qwen4-tg"
for _cand in (_QWEN4_TG / "tinygrad", _QWEN4_TG):
  _cs = str(_cand)
  if _cand.exists() and _cs not in sys.path:
    sys.path.insert(0, _cs)

try:
  from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
  from tinygrad.device import Buffer, BufferSpec
  from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo
  HAS_TINYGRAD = True
except Exception:
  Device = Tensor = TinyJit = UOp = dtypes = Buffer = BufferSpec = None  # type: ignore[assignment]
  KernelInfo = Ops = ProgramInfo = None  # type: ignore[assignment]
  HAS_TINYGRAD = False

try:
  from tinygrad.llm.gguf import ggml_data_to_tensor as _tg_ggml_data_to_tensor  # type: ignore[import-not-found]
except Exception:
  _tg_ggml_data_to_tensor = None

try:
  from dflash_lab.rdna3_dflash_kernels import (  # type: ignore[import-not-found]
    _HIP_PREAMBLE,
    _ensure_contig,
    _launch_multi,
    is_rdna3_dflash_supported as _df_rdna3_ok,
    rdna3_dflash_conv_res_rmsnorm as _df_rdna3_conv_res_rmsnorm,
    rdna3_dflash_kv_scatter as _df_rdna3_kv_scatter,
    rdna3_dflash_kv_scatter_tree as _df_rdna3_kv_scatter_tree,
    rdna3_dflash_qkv_norm_rope as _df_rdna3_qkv_norm_rope,
    rdna3_dflash_rmsnorm_f16 as _df_rdna3_rmsnorm_f16,
    rdna3_dflash_selector as _df_rdna3_selector,
    rdna3_dflash_swiglu_f16 as _df_rdna3_swiglu_f16,
    rdna3_dflash_topk16 as _df_rdna3_topk16,
  )
except Exception:
  _HIP_PREAMBLE = ""
  _ensure_contig = _launch_multi = None  # type: ignore[assignment]
  def _df_rdna3_ok(dev: str) -> bool: return False
  _df_rdna3_conv_res_rmsnorm = _df_rdna3_kv_scatter = _df_rdna3_kv_scatter_tree = None  # type: ignore[assignment]
  _df_rdna3_qkv_norm_rope = _df_rdna3_rmsnorm_f16 = _df_rdna3_selector = None  # type: ignore[assignment]
  _df_rdna3_swiglu_f16 = _df_rdna3_topk16 = None  # type: ignore[assignment]

try:
  from dflash_lab.rdna3_dflash_tree import (  # type: ignore[import-not-found]
    DDTree,
    build_ddtree_reference as _ext_build_ddtree_ref,
    compute_gdn_fork_stack_depth,
    ddtree_packed_i32_len,
    rdna3_dflash_tree_selector as _df_rdna3_tree_selector,
    reorder_heavy_light_dfs,
    unpack_ddtree_packed,
    verify_tree_stochastic_sparse,
  )
  _HAS_EXT_TREE = True
except Exception:
  _df_rdna3_tree_selector = None  # type: ignore[assignment]
  _ext_build_ddtree_ref = None
  _HAS_EXT_TREE = False


# ---------------------------------------------------------------------------
# Verified B-Line DBlaze-V2 Constants & Config
# ---------------------------------------------------------------------------

DEFAULT_DFLASH2_DIR = os.path.expanduser("~/models/nemochonk-dblaze-v2/hf-dflash2-v2-step4000")
DFLASH2_MASK_TOKEN_ID = 999            # <SPECIAL_999>
DFLASH2_BLOCK_SIZE = 16
DFLASH2_SLIDING_WINDOW = 2048
DFLASH2_TARGET_LAYER_IDS = (4, 12, 20, 28, 36)
# NemoChonkTextModel records streams[:, :, 0, :] before each layer i:
# output of target layer L == input stream 0 entering target layer L + 1.
DFLASH2_CAPTURE_BLK_IDS = (5, 13, 21, 29, 37)
DEFAULT_DYNAMIC_K = (3, 5, 7)
SUPPORTED_TREE_SIZES = (4, 6, 8, 12, 16)


def expected_dblaze_v2_tensor_shapes(
  num_layers: int = 5,
  hidden_size: int = 3072,
  intermediate_size: int = 8192,
  num_attention_heads: int = 24,
  num_key_value_heads: int = 8,
  head_dim: int = 128,
  num_target_taps: int = 5,
  conv_kernel_size: int = 2,
  conv_group_size: int = 16,
  selector_rank: int = 256,
  vocab_size: int = 262144,
) -> dict[str, tuple[int, ...]]:
  """Exact verified tensor names and shapes in ``hf-dflash2-v2-step4000/model.safetensors`` (81 tensors)."""
  q_dim = num_attention_heads * head_dim
  kv_dim = num_key_value_heads * head_dim
  kproj_out = 2 * conv_kernel_size * (hidden_size // conv_group_size)
  shapes: dict[str, tuple[int, ...]] = {
    "fc.weight": (hidden_size, num_target_taps * hidden_size),
    "hidden_norm.weight": (hidden_size,),
    "norm.weight": (hidden_size,),
    "candidate_selector.hidden_projection.weight": (selector_rank, hidden_size),
    "candidate_selector.predecessor_codebook": (vocab_size, selector_rank),
    "candidate_selector.successor_codebook": (vocab_size, selector_rank),
  }
  for i in range(num_layers):
    p = f"layers.{i}"
    shapes[f"{p}.input_layernorm.weight"] = (hidden_size,)
    shapes[f"{p}.post_attention_layernorm.weight"] = (hidden_size,)
    shapes[f"{p}.attention_conv.base_kernel"] = (2, conv_kernel_size, hidden_size)
    shapes[f"{p}.attention_conv.kernel_projection.weight"] = (kproj_out, hidden_size)
    shapes[f"{p}.mlp_conv.base_kernel"] = (2, conv_kernel_size, hidden_size)
    shapes[f"{p}.mlp_conv.kernel_projection.weight"] = (kproj_out, hidden_size)
    shapes[f"{p}.self_attn.q_proj.weight"] = (q_dim, hidden_size)
    shapes[f"{p}.self_attn.k_proj.weight"] = (kv_dim, hidden_size)
    shapes[f"{p}.self_attn.v_proj.weight"] = (kv_dim, hidden_size)
    shapes[f"{p}.self_attn.o_proj.weight"] = (hidden_size, q_dim)
    shapes[f"{p}.self_attn.q_norm.weight"] = (head_dim,)
    shapes[f"{p}.self_attn.k_norm.weight"] = (head_dim,)
    shapes[f"{p}.mlp.gate_proj.weight"] = (intermediate_size, hidden_size)
    shapes[f"{p}.mlp.up_proj.weight"] = (intermediate_size, hidden_size)
    shapes[f"{p}.mlp.down_proj.weight"] = (hidden_size, intermediate_size)
  return shapes


VERIFIED_DBLAZE_V2_TENSOR_SHAPES: dict[str, tuple[int, ...]] = expected_dblaze_v2_tensor_shapes()


@dataclass(frozen=True)
class NemoChonkDFlash2Config:
  hidden_size: int = 3072
  intermediate_size: int = 8192
  num_hidden_layers: int = 5
  num_attention_heads: int = 24
  num_key_value_heads: int = 8
  head_dim: int = 128
  vocab_size: int = 262144
  sliding_window: int = DFLASH2_SLIDING_WINDOW
  is_causal: bool = False
  rope_theta: float = 10000.0
  rope_is_neox_style: bool = True
  rms_norm_eps: float = 1e-5
  block_size: int = DFLASH2_BLOCK_SIZE
  num_target_layers: int = 40
  target_layer_ids: tuple[int, ...] = DFLASH2_TARGET_LAYER_IDS
  mask_token_id: int = DFLASH2_MASK_TOKEN_ID
  conv_kernel_size: int = 2
  conv_group_size: int = 16
  selector_rank: int = 256
  selector_top_k: int = 16
  output_multiplier: float = 1.0
  final_logit_softcapping: float | None = None
  no_rope_layers: tuple[int, ...] = ()
  layer_types: tuple[str, ...] = ()
  tap_mode: str = "stream_mean"
  selector_unary_scale: tuple[float, ...] = ()
  selector_transition_scale: tuple[float, ...] = ()

  @property
  def capture_blk_ids(self) -> tuple[int, ...]:
    """Target decoder block indices whose input stream 0 equals output of ``target_layer_ids``."""
    return tuple(i + 1 for i in self.target_layer_ids)

  @property
  def num_context_features(self) -> int:
    return len(self.target_layer_ids)

  @property
  def num_conv_groups(self) -> int:
    return self.hidden_size // self.conv_group_size

  @property
  def gqa_group(self) -> int:
    return self.num_attention_heads // self.num_key_value_heads

  @classmethod
  def from_json(cls, path: str | Path) -> "NemoChonkDFlash2Config":
    with open(path, "r", encoding="utf-8") as f:
      raw = json.load(f)
    dc = raw.get("dflash_config", {})
    nl = int(raw.get("num_hidden_layers", 5))
    raw_lt = raw.get("layer_types")
    lt = tuple(str(x) for x in raw_lt) if raw_lt else ("sliding_attention",) * nl
    raw_nr = raw.get("no_rope_layers") or dc.get("no_rope_layers") or ()
    return cls(
      hidden_size=int(raw.get("hidden_size", 3072)),
      intermediate_size=int(raw.get("intermediate_size", 8192)),
      num_hidden_layers=nl,
      num_attention_heads=int(raw.get("num_attention_heads", 24)),
      num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
      head_dim=int(raw.get("head_dim", 128)),
      vocab_size=int(raw.get("vocab_size", 262144)),
      sliding_window=int(raw.get("sliding_window", DFLASH2_SLIDING_WINDOW)),
      is_causal=bool(raw.get("is_causal", False)),
      rope_theta=float(raw.get("rope_theta", 10000.0)),
      rope_is_neox_style=bool(raw.get("rope_is_neox_style", raw.get("is_neox_style", True))),
      rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
      block_size=int(dc.get("block_size", raw.get("block_size", DFLASH2_BLOCK_SIZE))),
      num_target_layers=int(dc.get("num_target_layers", raw.get("num_target_layers", 40))),
      target_layer_ids=tuple(int(x) for x in dc.get("target_layer_ids", DFLASH2_TARGET_LAYER_IDS)),
      mask_token_id=int(dc.get("mask_token_id", DFLASH2_MASK_TOKEN_ID)),
      conv_kernel_size=int(dc.get("conv_kernel_size", 2)),
      conv_group_size=int(dc.get("conv_group_size", 16)),
      selector_rank=int(dc.get("selector_rank", 256)),
      selector_top_k=int(dc.get("selector_top_k", 16)),
      output_multiplier=float(dc.get("output_multiplier", 1.0)),
      final_logit_softcapping=(
        None if dc.get("final_logit_softcapping") is None else float(dc["final_logit_softcapping"])
      ),
      no_rope_layers=tuple(int(x) for x in raw_nr),
      layer_types=lt,
      tap_mode=str(dc.get("tap_mode", "stream_mean")),
      selector_unary_scale=tuple(float(x) for x in (dc.get("selector_unary_scale") or ())),
      selector_transition_scale=tuple(float(x) for x in (dc.get("selector_transition_scale") or ())),
    )


DFlash2Config = NemoChonkDFlash2Config


def estimate_dflash2_vram_mb(
  weight_dtype: str = "q5",
  codebooks_device: str = "host",
  kv_window: int = DFLASH2_SLIDING_WINDOW,
  cfg: NemoChonkDFlash2Config | None = None,
) -> float:
  """Conservative VRAM footprint estimate (MiB) for ``NemoChonkDFlash2Head`` on ``AMD:0``."""
  c = cfg or NemoChonkDFlash2Config()
  wt = resolve_dflash_weight_quant(weight_dtype)
  h, inter, nl = c.hidden_size, c.intermediate_size, c.num_hidden_layers
  q_dim = c.num_attention_heads * c.head_dim
  kv_dim = c.num_key_value_heads * c.head_dim
  kproj = 2 * c.conv_kernel_size * c.num_conv_groups

  fc_elems = h * (c.num_context_features * h)
  kv_extra = (2 * kv_dim * h) if wt in ("q4_1", "q5", "q8") else 0
  layer_elems = (q_dim + 2 * kv_dim) * h + kv_extra + h * q_dim + (2 * inter) * h + h * inter + 2 * kproj * h
  quant_elems = fc_elems + nl * layer_elems
  if wt == "q4_1":
    w_bytes = (quant_elems // 32) * 20
  elif wt == "q5":
    w_bytes = (quant_elems // 256) * 176
  elif wt == "q8":
    w_bytes = (quant_elems // 32) * 34
  elif wt == "fp32":
    w_bytes = quant_elems * 4
  else:
    w_bytes = quant_elems * 2

  # Dense small params: selector_hidden_proj + norms + base_kernels
  small_bytes = c.selector_rank * h * (4 if wt == "fp32" else 2) + (nl * (2 * h + 2 * 2 * c.conv_kernel_size * h + 2 * c.head_dim) + 2 * h) * 4
  kv_bytes = nl * 2 * c.num_key_value_heads * int(kv_window) * c.head_dim * (4 if wt == "fp32" else 2) + int(kv_window) * 4
  cb_bytes = (2 * c.vocab_size * c.selector_rank * (4 if wt == "fp32" else 2)) if codebooks_device == "vram" else 0
  return (w_bytes + small_bytes + kv_bytes + cb_bytes) / 1048576.0


def resolve_dflash_weight_quant(weight_dtype: str) -> str:
  """Resolve effective NemoChonk DBlaze-V2 linear weight quant (``q4_1``, ``q40w``, ``q5``, ``q8``, ``fp16``, ``bf16``, ``fp32``)."""
  wt = (weight_dtype or "q5").strip().lower()
  env_q = os.environ.get("NEMOCHONK_DFLASH_WEIGHT_QUANT", os.environ.get("DFLASH_WEIGHT_QUANT", "")).strip().lower()
  if env_q:
    wt = env_q
  if wt in ("q40w", "q4_0_wmma", "q4_0", "q40"):
    return "q40w"
  if wt in ("q4", "q4_1", "q41"):
    return "q4_1"
  if wt in ("q5", "q5k", "q5_k", "auto"):
    return "q5"
  if wt in ("q8", "q8_0", "q80"):
    return "q8"
  return wt


def resolve_nemochonk_vocab_shortlist(vocab_size: int) -> int:
  """Optional contiguous prefix vocab shortlist (default ``0`` = full 262,144).

  In Tekken v6, ALL 1,000 special tokens live at IDs ``0..999`` and all 256 raw bytes live at
  ``1000..1255``, so any contiguous 128-aligned prefix ``[0..sl)`` (e.g. ``65536``, ``98304``,
  ``131072``) automatically preserves 100% of special tokens and raw bytes with ZERO ID remapping
  and ZERO extra VRAM via ``exl3_dense_decode(..., full_out_features=vocab_size, shortlist_prefix=sl)``!
  """
  raw = os.environ.get("NEMOCHONK_DFLASH_VOCAB_SHORTLIST", "0").strip()
  sl = int(raw) if raw else 0
  if sl <= 0 or sl >= vocab_size:
    return 0
  if sl < 1256 or (sl % 128) != 0:
    raise ValueError(
      f"NEMOCHONK_DFLASH_VOCAB_SHORTLIST={sl} must be 0, >= {vocab_size}, or satisfy "
      f"1256 <= sl < {vocab_size} and sl % 128 == 0 (e.g. 65536, 98304, 131072)"
    )
  return sl


# ---------------------------------------------------------------------------
# Pure-Python Safetensors Header Parser
# ---------------------------------------------------------------------------

def parse_safetensors_header(path: str | Path) -> tuple[int, dict[str, dict[str, Any]], dict[str, Any]]:
  """Return ``(data_offset, tensor_entries, metadata)`` from a safetensors file."""
  with open(path, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hlen).decode("utf-8"))
  meta = hdr.pop("__metadata__", {})
  return 8 + hlen, hdr, meta


# ---------------------------------------------------------------------------
# Pure-Python DDTree / Heavy-Light DFS / Lossless Verifiers (Always Available!)
# ---------------------------------------------------------------------------

if not _HAS_EXT_TREE:
  def ddtree_packed_i32_len(T_tree: int, K: int = 7, top_k: int = 16) -> int:
    return 5 * T_tree + K * top_k + T_tree * top_k

  def compute_gdn_fork_stack_depth(parent_idx: list[int]) -> int:
    T = len(parent_idx)
    if T <= 1:
      return 0
    rem_children = [0] * T
    for v in range(1, T):
      p = parent_idx[v]
      assert 0 <= p < v, f"Not topological: parent_idx[{v}]={p}"
      rem_children[p] += 1
    stack: list[int] = []
    active = -1
    peak = 0
    for v in range(T):
      if v > 0:
        p = parent_idx[v]
        if active != p:
          assert stack and stack[-1] == p, f"Non-DFS order at v={v}: parent={p}, active={active}, stack={stack}"
          if rem_children[p] == 1:
            stack.pop()
        rem_children[p] -= 1
      active = v
      if rem_children[v] > 1:
        stack.append(v)
        if len(stack) > peak:
          peak = len(stack)
    return peak

  def reorder_heavy_light_dfs(parent_idx: list[int], child_rank: list[int] | None = None) -> tuple[list[int], list[int]]:
    T = len(parent_idx)
    sub = [1] * T
    for u in range(T - 1, 0, -1):
      sub[parent_idx[u]] += sub[u]
    children: list[list[int]] = [[] for _ in range(T)]
    for v in range(1, T):
      children[parent_idx[v]].append(v)
    for u in range(T):
      children[u].sort(key=lambda v: (sub[v], child_rank[v] if child_rank is not None else v))
    old_of_new: list[int] = []
    stack = [0]
    while stack:
      u = stack.pop()
      old_of_new.append(u)
      for v in reversed(children[u]):
        stack.append(v)
    new_of_old = [0] * T
    for ni, oi in enumerate(old_of_new):
      new_of_old[oi] = ni
    return old_of_new, new_of_old

  @dataclass
  class DDTree:  # type: ignore[no-redef]
    T_tree: int
    K: int
    top_k: int
    node_tok: list[int]
    parent_idx: list[int]
    depth: list[int]
    child_rank: list[int]
    ancestor_mask: list[int]
    cand_ids: list[list[int]]
    q_node: list[list[float]]

    def children_in_draw_order(self) -> list[list[int]]:
      ch: list[list[int]] = [[] for _ in range(self.T_tree)]
      for v in range(1, self.T_tree):
        ch[self.parent_idx[v]].append(v)
      for u in range(self.T_tree):
        ch[u].sort(key=lambda v: self.child_rank[v])
      return ch

    def gdn_fork_stack_depth(self) -> int:
      return compute_gdn_fork_stack_depth(self.parent_idx)

  def unpack_ddtree_packed(packed_i32: list[int], T_tree: int, K: int = 7, top_k: int = 16) -> DDTree:
    expected = ddtree_packed_i32_len(T_tree, K, top_k)
    assert len(packed_i32) == expected, f"Expected {expected} i32s, got {len(packed_i32)}"
    o = 0
    node_tok = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
    parent_idx = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
    depth = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
    child_rank = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
    ancestor_mask = [int(x) for x in packed_i32[o : o + T_tree]]; o += T_tree
    c_flat = [int(x) for x in packed_i32[o : o + K * top_k]]; o += K * top_k
    q_i32 = packed_i32[o : o + T_tree * top_k]
    q_flat = struct.unpack(f"<{T_tree * top_k}f", struct.pack(f"<{T_tree * top_k}i", *q_i32))
    cand_ids = [c_flat[d * top_k : (d + 1) * top_k] for d in range(K)]
    q_node = [list(q_flat[u * top_k : (u + 1) * top_k]) for u in range(T_tree)]
    return DDTree(
      T_tree=T_tree, K=K, top_k=top_k,
      node_tok=node_tok, parent_idx=parent_idx, depth=depth,
      child_rank=child_rank, ancestor_mask=ancestor_mask,
      cand_ids=cand_ids, q_node=q_node,
    )

  def verify_tree_stochastic_sparse(
    tree: DDTree,
    target_ids: list[list[int]],
    target_probs: list[list[float]],
    u_accept: list[float],
    u_bonus: float,
  ) -> tuple[list[int], int]:
    """100.000% mathematically lossless sequential without-replacement tree verification."""
    children = tree.children_in_draw_order()
    accepted_slots = [0]
    u = 0
    rng_idx = 0

    def sample_from_sparse(dist: list[tuple[int, float]], u_val: float) -> int:
      total = sum(p for _, p in dist)
      if total <= 0.0:
        return dist[0][0] if dist else 0
      thresh = u_val * total
      acc = 0.0
      for tid, pv in dist:
        acc += pv
        if thresh < acc:
          return tid
      return dist[-1][0]

    while True:
      ch_u = children[u]
      p_cur = [(int(tid), float(pv)) for tid, pv in zip(target_ids[u], target_probs[u]) if pv > 0.0]
      if not ch_u:
        return accepted_slots, sample_from_sparse(p_cur, u_bonus)
      dep_u = tree.depth[u]
      q_map: dict[int, float] = {}
      for cid, qv in zip(tree.cand_ids[dep_u], tree.q_node[u]):
        if qv > 0.0:
          q_map[int(cid)] = q_map.get(int(cid), 0.0) + float(qv)
      z_rem = 1.0
      excluded: set[int] = set()
      hit_child: int | None = None
      for v in ch_u:
        c_tok = tree.node_tok[v]
        q_raw = q_map.get(c_tok, 0.0)
        q_j_c = (q_raw / z_rem) if (z_rem > 0.0 and c_tok not in excluded) else 0.0
        p_j_c = 0.0
        for tid, pv in p_cur:
          if tid == c_tok:
            p_j_c = pv
            break
        alpha = min(1.0, p_j_c / q_j_c) if q_j_c > 0.0 else 0.0
        r = u_accept[rng_idx]
        rng_idx += 1
        if r < alpha:
          hit_child = v
          break
        if z_rem > 0.0:
          inv_z = 1.0 / z_rem
          resid: list[tuple[int, float]] = []
          beta = 0.0
          for tid, pv in p_cur:
            q_j_x = (q_map.get(tid, 0.0) * inv_z) if (tid not in excluded) else 0.0
            rv = pv - q_j_x
            if rv > 0.0:
              resid.append((tid, rv))
              beta += rv
          if beta > 0.0:
            inv_b = 1.0 / beta
            p_cur = [(tid, rv * inv_b) for tid, rv in resid]
        excluded.add(c_tok)
        z_rem = max(0.0, z_rem - q_raw)
      if hit_child is not None:
        accepted_slots.append(hit_child)
        u = hit_child
      else:
        return accepted_slots, sample_from_sparse(p_cur, u_bonus)


def build_ddtree_reference(
  h_proj: Sequence[Sequence[float]],
  cand_ids: Sequence[Sequence[int]],
  unary_vals: Sequence[Sequence[float]],
  pred_cb: Any,
  succ_cb: Any,
  anchor: int,
  temperature: float = 1.0,
  rng_u: Sequence[float] | None = None,
  *,
  T_tree: int = 8,
  max_branch: int = 4,
  greedy: bool = False,
) -> DDTree:
  """Exact pure-Python Heavy-Light DFS DDTree builder supporting ``T_tree in 2..16`` & ``K in 1..15``.

  When ``greedy=False`` (default), uses ``rng_u`` for exact F_{j-1}-measurable without-replacement
  stochastic draws matching ``rdna3_dflash_tree_selector`` bit-for-bit.
  When ``greedy=True``, selects highest-probability unexcluded candidate at each expansion.
  """
  if not greedy and _ext_build_ddtree_ref is not None and rng_u is not None and T_tree <= 16:
    return _ext_build_ddtree_ref(
      h_proj, cand_ids, unary_vals, pred_cb, succ_cb, anchor, temperature, list(rng_u),
      T_tree=T_tree, max_branch=max_branch,
    )

  K = len(cand_ids)
  top_k = len(cand_ids[0])
  R = len(h_proj[0])
  t_eff = max(float(temperature), 1e-5)

  def eval_q(ptok: int, dep: int) -> list[float]:
    pv = pred_cb[ptok]
    hp = h_proj[dep]
    ctx = [pv[r] * hp[r] for r in range(R)]
    scores = []
    for c in range(top_k):
      sv = succ_cb[cand_ids[dep][c]]
      dot = sum(ctx[r] * sv[r] for r in range(R))
      scores.append(unary_vals[dep][c] + dot)
    mx = max(scores)
    ex = [math.exp((s - mx) / t_eff) for s in scores]
    z = sum(ex)
    return [v / z for v in ex] if z > 0.0 else [1.0 / top_k] * top_k

  if T_tree <= 4:
    ab, aspan, ddisc, rhos = 0.36, 0.60, 0.04, (1.0, 0.45, 0.28, 0.20, 0.15, 0.12)
  else:
    ab, aspan, ddisc, rhos = 0.58, 0.38, 0.02, (1.0, 0.40, 0.25, 0.18, 0.14, 0.11)

  def est_alpha0(qs: list[float], dep: int) -> float:
    return max(0.15, min(0.96, (ab + aspan * max(qs)) * (1.0 - ddisc * dep)))

  s_tok = [int(anchor)] + [0] * (T_tree - 1)
  s_par = [-1] + [0] * (T_tree - 1)
  s_dep = [0] + [0] * (T_tree - 1)
  s_rank = [-1] + [0] * (T_tree - 1)
  s_reach = [1.0] + [0.0] * (T_tree - 1)
  s_rem_rej = [1.0] * T_tree
  s_alpha0 = [0.0] * T_tree
  s_excl = [0] * T_tree
  s_has_child = [False] * T_tree
  s_q = [[0.0] * top_k for _ in range(T_tree)]
  s_q[0] = eval_q(int(anchor), 0)
  a0 = est_alpha0(s_q[0], 0)
  s_alpha0[0] = a0

  pq: list[tuple[float, int, int, float]] = [(a0, 0, 0, a0)]
  u_seq = list(rng_u) if rng_u is not None else [0.5] * (T_tree - 1)

  for v in range(1, T_tree):
    best_i = 0
    for i in range(1, len(pq)):
      pi, ui, ri, _ = pq[i]
      pb, ub, rb, _ = pq[best_i]
      if pi > pb or (pi == pb and (ui < ub or (ui == ub and ri < rb))):
        best_i = i
    _, best_u, best_r, best_acc = pq.pop(best_i)

    ex_mask = s_excl[best_u]
    avail = [c for c in range(top_k) if ((ex_mask >> c) & 1) == 0]
    if greedy:
      c_pick = max(avail, key=lambda c: s_q[best_u][c])
    else:
      z_rem = sum(s_q[best_u][c] for c in avail)
      c_pick = avail[-1]
      if z_rem > 0.0:
        u_draw = u_seq[v - 1] * z_rem
        cdf = 0.0
        for c in avail:
          cdf += s_q[best_u][c]
          if u_draw < cdf:
            c_pick = c
            break

    dep_u = s_dep[best_u]
    tok_v = int(cand_ids[dep_u][c_pick])
    s_tok[v] = tok_v
    s_par[v] = best_u
    s_dep[v] = dep_u + 1
    s_rank[v] = best_r
    s_reach[v] = s_reach[best_u] * s_rem_rej[best_u] * best_acc
    s_rem_rej[v] = 1.0
    s_rem_rej[best_u] = max(0.0, s_rem_rej[best_u] * (1.0 - best_acc))
    s_has_child[best_u] = True
    ex_mask |= (1 << c_pick)
    s_excl[best_u] = ex_mask

    if best_r + 1 < max_branch:
      avail2 = [c for c in range(top_k) if ((ex_mask >> c) & 1) == 0]
      if avail2:
        nr = best_r + 1
        z_next = sum(s_q[best_u][c] for c in avail2)
        rho = rhos[nr] if nr < len(rhos) else rhos[-1]
        a_sib = s_alpha0[best_u] * rho * min(1.0, 4.0 * z_next)
        prio_sib = (s_reach[best_u] * s_rem_rej[best_u] * a_sib) if z_next > 1e-12 else (1e-30 / float(best_u * 16 + nr))
        pq.append((prio_sib, best_u, nr, a_sib if z_next > 1e-12 else 0.0))

    if dep_u + 1 < K and v + 1 < T_tree:
      s_q[v] = eval_q(tok_v, dep_u + 1)
      av = est_alpha0(s_q[v], dep_u + 1)
      s_alpha0[v] = av
      pq.append((s_reach[v] * av, v, 0, av))

  old_of_new, new_of_old = reorder_heavy_light_dfs(s_par, s_rank)
  node_tok = [s_tok[oi] for oi in old_of_new]
  parent_idx = [-1 if oi == 0 else new_of_old[s_par[oi]] for oi in old_of_new]
  depth = [s_dep[oi] for oi in old_of_new]
  child_rank = [s_rank[oi] for oi in old_of_new]
  ancestor_mask = [0] * T_tree
  for nid in range(T_tree):
    p = parent_idx[nid]
    ancestor_mask[nid] = (1 << nid) | (ancestor_mask[p] if p >= 0 else 0)
  q_node = [list(s_q[oi]) if s_has_child[oi] else [0.0] * top_k for oi in old_of_new]
  return DDTree(
    T_tree=T_tree, K=K, top_k=top_k,
    node_tok=node_tok, parent_idx=parent_idx, depth=depth,
    child_rank=child_rank, ancestor_mask=ancestor_mask,
    cand_ids=[list(r) for r in cand_ids], q_node=q_node,
  )


# ---------------------------------------------------------------------------
# Lossless Linear Verification & Confidence-Gated Dynamic-K (3, 5, 7)
# ---------------------------------------------------------------------------

def verify_stochastic_sparse(
  draft_tokens: list[int],
  candidate_ids: list[list[int]],
  q_rows: list[list[float]],
  target_ids: list[list[int]],
  target_probs: list[list[float]],
  u_accept: list[float],
  u_final: float,
  *,
  block_verification: bool = True,
) -> tuple[int, int]:
  """100% lossless speculative verification over sparse top-K target & draft distributions.

  Supports both Sun et al. (NeurIPS 2024) Algorithm 2 ``block_verification=True`` and classic
  Leviathan/Chen token-by-token rejection sampling (``block_verification=False``).
  """
  k = len(draft_tokens)
  assert len(target_ids) == k + 1 and len(target_probs) == k + 1
  p_maps = [dict(zip(tids, tps)) for tids, tps in zip(target_ids, target_probs)]
  q_maps = [dict(zip(cids, qps)) for cids, qps in zip(candidate_ids, q_rows)]

  def _sample_residual(slot: int, scale: float, use_pure_p: bool) -> int:
    pm = p_maps[slot]
    if use_pure_p:
      items = list(pm.items())
    else:
      qm = q_maps[slot]
      items = []
      for tid, pv in pm.items():
        val = scale * pv - qm.get(tid, 0.0)
        if val > 0.0:
          items.append((tid, val))
    if not items:
      items = list(pm.items())
    total = sum(v for _, v in items)
    if total <= 0.0:
      return items[0][0]
    thresh = u_final * total
    acc = 0.0
    for tid, v in items:
      acc += v
      if acc > thresh:
        return tid
    return items[-1][0]

  if block_verification:
    prefix_prob = 1.0
    prefix_probs: list[float] = []
    for step in range(1, k + 1):
      tok = draft_tokens[step - 1]
      pv = p_maps[step - 1].get(tok, 0.0)
      qv = q_maps[step - 1].get(tok, 0.0)
      prefix_prob = min(prefix_prob * pv / qv, 1.0) if (0.0 < qv <= 1.0) else 0.0
      prefix_probs.append(prefix_prob)

    n_accepted = 0
    residual_scale = 1.0
    for step in range(k, 0, -1):
      r_i = prefix_probs[step - 1]
      coin = u_accept[step - 1]
      if coin < r_i:
        accept_prob = r_i
        if step < k and 0.0 < r_i < 1.0:
          pm = p_maps[step]
          qm = q_maps[step]
          res_mass = 0.0
          for tid, pv in pm.items():
            diff = r_i * pv - qm.get(tid, 0.0)
            if diff > 0.0:
              res_mass += diff
          denom = res_mass + 1.0 - r_i
          accept_prob = (res_mass / denom) if denom > 0.0 else 0.0
        if coin < accept_prob:
          n_accepted = step
          residual_scale = r_i
          break
    bonus = _sample_residual(n_accepted, residual_scale, use_pure_p=(n_accepted == k))
    return n_accepted, bonus

  n_accepted = 0
  for step in range(k):
    tok = draft_tokens[step]
    pv = p_maps[step].get(tok, 0.0)
    qv = q_maps[step].get(tok, 0.0)
    if 0.0 < qv <= 1.0 and u_accept[step] * qv < pv:
      n_accepted += 1
    else:
      break
  bonus = _sample_residual(n_accepted, 1.0, use_pure_p=(n_accepted == k))
  return n_accepted, bonus


def compute_ddtree_reach(tree: DDTree) -> list[float]:
  """Compute exact conditional reach probability ``reach[v]`` for every node ``v`` in ``tree``."""
  T = int(tree.T_tree)
  reach = [1.0] * T
  for v in range(1, T):
    p = int(tree.parent_idx[v])
    dep_p = int(tree.depth[p])
    tok_v = int(tree.node_tok[v])
    qv = 0.0
    if 0 <= dep_p < len(tree.cand_ids) and 0 <= p < len(tree.q_node):
      for cid, q_val in zip(tree.cand_ids[dep_p], tree.q_node[p]):
        if int(cid) == tok_v:
          qv = float(q_val)
          break
    reach[v] = reach[p] * qv
  return reach


def choose_dynamic_tree_size(
  tree: DDTree,
  sizes: Sequence[int] = (2, 4, 8),
  costs_ms: dict[int, float] | None = None,
  alpha: float = 1.0,
) -> int:
  """Bayes-optimal per-step dynamic tree size maximizing expected tok/s ``E[acc(T)] / cost(T)``.

  Applies ``r ** alpha`` sharpening (default ``alpha=0.65``) to ``reach[1:]`` before summing
  ``e_acc`` to undo ``greedy_tree_temp=1.5`` softmax flattening.
  """
  T_full = int(tree.T_tree)
  valid = sorted({int(t) for t in sizes if 2 <= int(t) <= T_full})
  if not valid:
    return T_full
  if len(valid) == 1:
    return valid[0]
  reach = compute_ddtree_reach(tree)
  a = float(alpha)
  non_root = sorted(((r ** a) if r > 0.0 else 0.0 for r in reach[1:]), reverse=True)
  default_costs = {2: 110.0, 4: 145.0, 6: 185.0, 8: 215.0, 12: 280.0, 16: 350.0}
  best_t = valid[0]
  best_rate = -1.0
  for t in valid:
    e_acc = 1.0 + sum(non_root[: t - 1])
    c_ms = float(costs_ms[t]) if (costs_ms and t in costs_ms) else float(default_costs.get(t, 80.0 + 18.0 * t))
    rate = e_acc / max(c_ms, 1.0)
    if rate > best_rate:
      best_rate = rate
      best_t = t
  return best_t


def prune_ddtree(tree: DDTree, T_new: int) -> DDTree:
  """Prune a ``DDTree`` to its top-``T_new`` highest-reach nodes (guaranteed connected rooted subtree!)."""
  T_full = int(tree.T_tree)
  if T_new >= T_full:
    return tree
  assert T_new >= 2, f"T_new must be >= 2, got {T_new}"
  reach = compute_ddtree_reach(tree)
  order = sorted(
    range(1, T_full),
    key=lambda v: (-reach[v], int(tree.depth[v]), int(tree.child_rank[v]), v),
  )
  keep_set = {0}
  for v in order[: T_new - 1]:
    keep_set.add(v)
  # Ensure ancestor closure (always holds since reach[v] <= reach[parent[v]], defensive check)
  for v in list(keep_set):
    cur = v
    while cur > 0:
      p = int(tree.parent_idx[cur])
      keep_set.add(p)
      cur = p
  old_ids = sorted(keep_set)[:T_new]
  new_of_old = {oi: ni for ni, oi in enumerate(old_ids)}
  new_tok = [int(tree.node_tok[oi]) for oi in old_ids]
  new_par = [-1] + [new_of_old[int(tree.parent_idx[oi])] for oi in old_ids[1:]]
  new_dep = [int(tree.depth[oi]) for oi in old_ids]
  new_rank = [int(tree.child_rank[oi]) for oi in old_ids]
  new_q = [list(tree.q_node[oi]) for oi in old_ids]
  new_mask = [0] * len(old_ids)
  new_mask[0] = 1
  for ni in range(1, len(old_ids)):
    new_mask[ni] = (1 << ni) | new_mask[new_par[ni]]
  return type(tree)(
    T_tree=len(old_ids),
    K=int(tree.K),
    top_k=int(tree.top_k),
    node_tok=new_tok,
    parent_idx=new_par,
    depth=new_dep,
    child_rank=new_rank,
    ancestor_mask=new_mask,
    cand_ids=tree.cand_ids,
    q_node=new_q,
  )


def parse_dynamic_k(
  spec: str | tuple[int, ...] | list[int] | None,
  *,
  max_k: int = DFLASH2_BLOCK_SIZE - 1,
) -> tuple[int, ...] | None:
  """Parse a ``--dynamic-k`` spec (e.g. ``'3,5,7'`` or ``(3, 5, 7)``) into a sorted tuple."""
  if spec is None:
    return None
  if isinstance(spec, str):
    s = spec.strip()
    if not s:
      return None
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
  else:
    vals = [int(x) for x in spec]
  uniq = tuple(sorted(set(vals)))
  if not uniq:
    return None
  for k in uniq:
    if not (1 <= k <= max_k):
      raise ValueError(f"dynamic_k value {k} out of valid range 1..{max_k}")
  if len(uniq) < 2:
    return None
  return uniq


def choose_dynamic_k(
  k_choices: tuple[int, ...] = DEFAULT_DYNAMIC_K,
  draft_ids: Sequence[int] = (),
  cand_ids: Sequence[Sequence[int]] = (),
  q_rows: Sequence[Sequence[float]] = (),
  thresh: float = 0.20,
  *,
  max_allowed: int | None = None,
) -> tuple[int, float]:
  """100% lossless confidence-gated dynamic-K selection (default ``k_choices=(3, 5, 7)``).

  Inspects ONLY ``prod_{i < k_cur} q(d_i | d_{<i})`` (strictly measurable w.r.t. the prefix
  ``d_0..d_{k_cur-1}`` and independent of target ``p``), so extending from ``3 -> 5 -> 7``
  preserves exact target distribution under both block verification and token-by-token verification.
  Returns ``(chosen_k, prefix_conf_at_k_lo)``.
  """
  assert len(k_choices) >= 1
  lim = len(draft_ids) if max_allowed is None else min(len(draft_ids), int(max_allowed))
  valid = [k for k in k_choices if k <= lim]
  if not valid:
    return max(1, lim), 0.0

  q_chosen: list[float] = []
  for i in range(valid[-1]):
    tok = int(draft_ids[i])
    qi = 0.0
    for cid, qv in zip(cand_ids[i], q_rows[i]):
      if int(cid) == tok:
        qi = float(qv)
        break
    q_chosen.append(qi)

  k_sel = valid[0]
  prefix_conf = 1.0
  for i in range(k_sel):
    prefix_conf *= q_chosen[i]
  conf_lo = prefix_conf

  for k_next in valid[1:]:
    if prefix_conf >= thresh:
      for i in range(k_sel, k_next):
        prefix_conf *= q_chosen[i]
      k_sel = k_next
    else:
      break
  return k_sel, conf_lo


# ---------------------------------------------------------------------------
# Prompt Lookup Decoding (PLDMixer) — Free N-Gram Coding/Edit Drafts
# ---------------------------------------------------------------------------

@dataclass
class PLDDraft:
  """Zero-GPU-cost n-gram draft proposed by ``PLDMixer``."""
  tokens: list[int]
  match_len: int
  chosen_k: int
  source: str  # "pld_ngram" | "pld_3gram"


class PLDMixer:
  """Zero-ms 100% lossless Prompt Lookup Decoding (PLD) n-gram drafter & tree builder.

  Ports ``neon/qwen4-rs/src/pld.rs`` directly to Python:
    - Incremental O(1) hash table storing the last 4 ending positions per n-gram.
    - Primary ``ngram=5``, optional ``min_ngram=4`` fallback, and opt-in high-precision
      ``confirmed_3gram`` (fires only if the 2 most recent occurrences of the trailing 3-gram
      agreed on the exact next 2+ tokens!).
    - Adaptive ``k_choices=(3, 5, 7)`` linear drafting (picks ``K=7`` on deep ``>= k7_min_mlen``
      matches, ``K=5`` on medium matches, ``K=3`` on shorter matches).
    - Multi-continuation Heavy-Light DFS tree builder (``draft_tree``) packing up to 3 distinct
      suffix continuations into ``T_tree in (4, 6, 8, 12, 16)``.
  """

  def __init__(
    self,
    *,
    ngram: int = 5,
    min_ngram: int = 4,
    confirmed_3gram: bool = True,
    k7_min_mlen: int = 5,
    ring_cap: int = 4,
  ):
    self.ngram = max(1, int(ngram))
    self.min_ngram = max(1, min(int(min_ngram), self.ngram))
    self.confirmed_3gram = bool(confirmed_3gram)
    self.k7_min_mlen = max(3, int(k7_min_mlen))
    self.ring_cap = max(2, int(ring_cap))

    self.indexed_len: int = 0
    self._table: dict[tuple[int, ...], list[int]] = {}
    self._fallback: dict[tuple[int, ...], list[int]] | None = {} if self.min_ngram < self.ngram else None
    self._table3: dict[tuple[int, ...], list[int]] | None = {} if (self.confirmed_3gram and self.ngram > 3) else None

  def clear(self) -> None:
    self.indexed_len = 0
    self._table.clear()
    if self._fallback is not None:
      self._fallback.clear()
    if self._table3 is not None:
      self._table3.clear()

  reset = clear

  def reset_to_prefix(self, prefix_len: int) -> None:
    if prefix_len <= 0 or prefix_len < self.indexed_len:
      self.clear()

  def _push(self, tbl: dict[tuple[int, ...], list[int]], key: tuple[int, ...], end: int) -> None:
    ring = tbl.get(key)
    if ring is None:
      tbl[key] = [end]
    elif len(ring) < self.ring_cap:
      ring.append(end)
    else:
      ring.pop(0)
      ring.append(end)

  def sync_up_to(self, seq: Sequence[int], target_len: int) -> None:
    lim = min(int(target_len), len(seq))
    if lim < self.indexed_len:
      self.clear()
    for tbl, n in (
      (self._table, self.ngram),
      (self._fallback, self.min_ngram),
      (self._table3, 3),
    ):
      if tbl is None or lim < n:
        continue
      start_end = max(self.indexed_len + 1, n)
      for end in range(start_end, lim + 1):
        key = tuple(int(seq[i]) for i in range(end - n, end))
        self._push(tbl, key, end)
    self.indexed_len = lim

  def sync_before_lookup(self, seq: Sequence[int]) -> None:
    """Index strictly-earlier positions ``end <= len(seq) - 1``."""
    self.sync_up_to(seq, max(0, len(seq) - 1))

  @staticmethod
  def _back_match_len(seq: Sequence[int], match_end: int, cap: int = 32) -> int:
    n = len(seq)
    max_d = min(match_end, n, cap)
    d = 0
    while d < max_d and seq[match_end - 1 - d] == seq[n - 1 - d]:
      d += 1
    return d

  def _scan(self, tbl: dict[tuple[int, ...], list[int]], n: int, seq: Sequence[int]) -> list[tuple[int, int]]:
    ln = len(seq)
    if ln <= n:
      return []
    tail = tuple(int(seq[i]) for i in range(ln - n, ln))
    ring = tbl.get(tail)
    if not ring:
      return []
    out: list[tuple[int, int]] = []
    for match_end in reversed(ring):
      if match_end < n or match_end >= ln:
        continue
      if tuple(int(seq[i]) for i in range(match_end - n, match_end)) != tail:
        continue
      out.append((match_end, self._back_match_len(seq, match_end)))
    return out

  def recent_matches(self, seq: Sequence[int]) -> list[tuple[int, int]]:
    primary = self._scan(self._table, self.ngram, seq)
    if primary:
      return primary
    if self._fallback is not None:
      return self._scan(self._fallback, self.min_ngram, seq)
    return []

  def lookup_confirmed_3gram(self, seq: Sequence[int]) -> tuple[int, int] | None:
    if not self.confirmed_3gram or self._table3 is None or len(seq) < 5:
      return None
    if self.recent_matches(seq):
      return None
    matches = self._scan(self._table3, 3, seq)
    if len(matches) < 2:
      return None
    e1, e2 = matches[0][0], matches[1][0]
    ln = len(seq)
    if e1 + 2 > ln or e2 + 2 > ln:
      return None
    if seq[e1] != seq[e2] or seq[e1 + 1] != seq[e2 + 1]:
      return None
    max_agree = min(ln - e1, ln - e2, 8)
    agreed = 2
    while agreed < max_agree and seq[e1 + agreed] == seq[e2 + agreed]:
      agreed += 1
    return e1, agreed

  def draft_linear(
    self,
    seq: Sequence[int],
    *,
    k_choices: Sequence[int] = DEFAULT_DYNAMIC_K,
    max_k: int | None = None,
  ) -> PLDDraft | None:
    """Propose an adaptive-K linear PLD draft from ``seq`` (syncs index automatically)."""
    self.sync_before_lookup(seq)
    ln = len(seq)
    ks_desc = sorted({int(k) for k in k_choices if k >= 1 and (max_k is None or k <= max_k)}, reverse=True)
    if not ks_desc:
      return None

    matches = self.recent_matches(seq)
    if matches:
      best_end, best_bl = matches[0]
      max_bl = max(bl for _, bl in matches)
      # Prefer K=7 only when match length >= k7_min_mlen, else cap at 5
      cap_k = ks_desc[0] if max_bl >= self.k7_min_mlen else min(5, ks_desc[0])
      for k in ks_desc:
        if k <= cap_k and best_end + k <= ln:
          return PLDDraft(
            tokens=[int(seq[i]) for i in range(best_end, best_end + k)],
            match_len=best_bl,
            chosen_k=k,
            source="pld_ngram",
          )
      return None

    c3 = self.lookup_confirmed_3gram(seq)
    if c3 is not None:
      e1, agreed = c3
      cap_k = 5 if agreed >= 4 else 3
      for k in ks_desc:
        if k <= cap_k and e1 + k <= ln:
          return PLDDraft(
            tokens=[int(seq[i]) for i in range(e1, e1 + k)],
            match_len=agreed,
            chosen_k=k,
            source="pld_3gram",
          )
    return None

  def draft_tree(self, seq: Sequence[int], *, T_tree: int = 8) -> DDTree | None:
    """Build a zero-cost multi-continuation Heavy-Light DFS PLD trie of size ``T_tree``."""
    self.sync_before_lookup(seq)
    ln = len(seq)
    if T_tree < 2 or ln <= self.min_ngram:
      return None
    matches = self.recent_matches(seq)
    if not matches:
      return None
    max_depth = T_tree - 1

    # Up to 3 distinct suffix continuations (most recent first)
    conts: list[list[int]] = []
    for match_end, _ in matches:
      avail = min(ln - match_end, max_depth)
      if avail <= 0:
        continue
      cand = [int(seq[match_end + j]) for j in range(avail)]
      if any(cand == existing[: len(cand)] or existing == cand[: len(existing)] for existing in conts):
        continue
      conts.append(cand)
      if len(conts) >= 3:
        break
    if not conts:
      return None

    # Build trie up to T_tree nodes (BFS-balanced across recency-ranked continuations)
    anchor = int(seq[-1])
    s_tok = [anchor]
    s_par = [-1]
    s_dep = [0]
    s_rank = [-1]
    children_map: dict[tuple[int, int], int] = {}
    child_cnt: list[int] = [0]

    # Allocate primary continuation first, then secondary/tertiary branches
    budgets = [max_depth] if len(conts) == 1 else (
      [min(len(conts[0]), max(2, T_tree - 3)), min(len(conts[1]), max(1, T_tree - 1))]
      if len(conts) == 2 else
      [min(len(conts[0]), max(2, T_tree - 4)), min(len(conts[1]), 2), min(len(conts[2]), 2)]
    )
    for ci, cont in enumerate(conts):
      cur = 0
      lim = min(len(cont), budgets[ci])
      for d in range(lim):
        tok = cont[d]
        nxt = children_map.get((cur, tok))
        if nxt is not None:
          cur = nxt
          continue
        if len(s_tok) >= T_tree:
          break
        nid = len(s_tok)
        s_tok.append(tok)
        s_par.append(cur)
        s_dep.append(d + 1)
        s_rank.append(child_cnt[cur])
        child_cnt[cur] += 1
        child_cnt.append(0)
        children_map[(cur, tok)] = nid
        cur = nid

    # Fill remaining node slots along longest continuation if trie has < T_tree nodes
    if len(s_tok) < T_tree:
      for cont in conts:
        cur = 0
        for d, tok in enumerate(cont):
          if len(s_tok) >= T_tree:
            break
          nxt = children_map.get((cur, tok))
          if nxt is not None:
            cur = nxt
            continue
          nid = len(s_tok)
          s_tok.append(tok)
          s_par.append(cur)
          s_dep.append(d + 1)
          s_rank.append(child_cnt[cur])
          child_cnt[cur] += 1
          child_cnt.append(0)
          children_map[(cur, tok)] = nid
          cur = nid

    actual_t = len(s_tok)
    if actual_t < 2:
      return None

    old_of_new, new_of_old = reorder_heavy_light_dfs(s_par, s_rank)
    node_tok = [s_tok[oi] for oi in old_of_new]
    parent_idx = [-1 if oi == 0 else new_of_old[s_par[oi]] for oi in old_of_new]
    depth = [s_dep[oi] for oi in old_of_new]
    child_rank = [s_rank[oi] for oi in old_of_new]
    ancestor_mask = [0] * actual_t
    for nid in range(actual_t):
      p = parent_idx[nid]
      ancestor_mask[nid] = (1 << nid) | (ancestor_mask[p] if p >= 0 else 0)
    k_eff = max(depth)
    # Deterministic PLD point-mass q_node (1.0 on first child, etc., uniform over sibling slots)
    cand_ids = [[0] * 16 for _ in range(k_eff)]
    q_node = [[0.0] * 16 for _ in range(actual_t)]
    for v in range(1, actual_t):
      u = parent_idx[v]
      du = depth[u]
      r = child_rank[v]
      if r < 16:
        cand_ids[du][r] = node_tok[v]
        q_node[u][r] = 1.0
    for u in range(actual_t):
      z = sum(q_node[u])
      if z > 0.0:
        q_node[u] = [v / z for v in q_node[u]]
    return DDTree(
      T_tree=actual_t, K=k_eff, top_k=16,
      node_tok=node_tok, parent_idx=parent_idx, depth=depth,
      child_rank=child_rank, ancestor_mask=ancestor_mask,
      cand_ids=cand_ids, q_node=q_node,
    )

  @staticmethod
  def verify_pld_stochastic(
    draft_tokens: Sequence[int],
    target_ids: Sequence[Sequence[int]],
    target_probs: Sequence[Sequence[float]],
    u_accept: Sequence[float],
    u_bonus: float,
  ) -> tuple[int, int]:
    """100% lossless point-mass speculative verification for deterministic PLD drafts.

    For a deterministic draft token ``d_i``, target accepts with probability ``p_i(d_i)``,
    and on rejection samples from ``norm(p_i \\ {d_i})``!
    """
    k = len(draft_tokens)
    assert len(target_ids) == k + 1 and len(target_probs) == k + 1
    n_acc = 0
    for i in range(k):
      tok = int(draft_tokens[i])
      pm = dict(zip(target_ids[i], target_probs[i]))
      pv = float(pm.get(tok, 0.0))
      if float(u_accept[i]) < pv:
        n_acc += 1
      else:
        # Sample from residual p_i \ {tok}
        resid = [(int(tid), float(p)) for tid, p in pm.items() if int(tid) != tok and p > 0.0]
        if not resid:
          resid = [(int(tid), float(p)) for tid, p in pm.items() if p > 0.0]
        tot = sum(p for _, p in resid)
        thresh = float(u_bonus) * tot
        acc = 0.0
        for tid, p in resid:
          acc += p
          if acc > thresh:
            return n_acc, tid
        return n_acc, resid[-1][0]
    # All k accepted -> sample bonus from pure target p_k
    items = [(int(tid), float(p)) for tid, p in zip(target_ids[k], target_probs[k]) if p > 0.0]
    tot = sum(p for _, p in items)
    thresh = float(u_bonus) * tot
    acc = 0.0
    for tid, p in items:
      acc += p
      if acc > thresh:
        return n_acc, tid
    return n_acc, items[-1][0]


class SuffixAutomatonDraft:
  """Pure-Python O(1)-amortized Suffix Automaton (SAM) drafter over token IDs.

  Tracks the exact longest strictly-earlier suffix match of the current token sequence
  together with its most-recent ending position ``endpos``, enabling zero-GPU-cost
  arbitrary-length suffix-match continuations (strictly generalizing fixed-n ``PLDMixer``).
  """

  def __init__(self, *, k7_min_mlen: int = 5, max_link_prop: int = 256):
    self.k7_min_mlen = max(3, int(k7_min_mlen))
    self._max_link_prop = max(16, int(max_link_prop))
    self._seq: list[int] = []
    self._len: list[int] = [0]
    self._link: list[int] = [-1]
    self._next: list[dict[int, int]] = [{}]
    self._endpos: list[int] = [0]
    self._prev_endpos: list[int] = [0]
    self._last: int = 0

  @property
  def indexed_len(self) -> int:
    return len(self._seq)

  def clear(self) -> None:
    self._seq.clear()
    self._len = [0]
    self._link = [-1]
    self._next = [{}]
    self._endpos = [0]
    self._prev_endpos = [0]
    self._last = 0

  reset = clear

  def reset_to_prefix(self, prefix_len: int) -> None:
    if prefix_len <= 0 or prefix_len < len(self._seq):
      self.clear()

  def push(self, tok: int) -> None:
    """Append one token ID to the automaton in O(1) amortized time."""
    t = int(tok)
    self._seq.append(t)
    pos = len(self._seq)
    cur = len(self._len)
    self._len.append(self._len[self._last] + 1)
    self._link.append(0)
    self._next.append({})
    self._endpos.append(pos)
    self._prev_endpos.append(0)

    p = self._last
    while p != -1 and t not in self._next[p]:
      self._next[p][t] = cur
      p = self._link[p]

    if p == -1:
      self._link[cur] = 0
    else:
      q = self._next[p][t]
      if self._len[p] + 1 == self._len[q]:
        self._link[cur] = q
      else:
        clone = len(self._len)
        self._len.append(self._len[p] + 1)
        self._link.append(self._link[q])
        self._next.append(self._next[q].copy())
        self._endpos.append(self._endpos[q])
        self._prev_endpos.append(self._prev_endpos[q])
        while p != -1 and self._next[p].get(t) == q:
          self._next[p][t] = clone
          p = self._link[p]
        self._link[q] = clone
        self._link[cur] = clone

    # Propagate most-recent occurrence `pos` up the suffix-link chain (saving previous strictly-earlier endpos)
    u = self._link[cur]
    steps = 0
    while u > 0 and steps < self._max_link_prop:
      self._prev_endpos[u] = self._endpos[u]
      self._endpos[u] = pos
      u = self._link[u]
      steps += 1
    self._last = cur

  def sync_up_to(self, seq: Sequence[int], target_len: int | None = None) -> None:
    """Incrementally index ``seq[:lim]`` (auto-resets if sequence shrank or diverged)."""
    lim = len(seq) if target_len is None else min(int(target_len), len(seq))
    cur_n = len(self._seq)
    if lim < cur_n:
      self.clear()
      cur_n = 0
    elif cur_n > 0 and (int(seq[0]) != self._seq[0] or int(seq[cur_n - 1]) != self._seq[-1]):
      self.clear()
      cur_n = 0
    for i in range(cur_n, lim):
      self.push(int(seq[i]))

  def lookup_continuation(
    self,
    k_choices: Sequence[int] | int = DEFAULT_DYNAMIC_K,
    min_match_len: int = 4,
    *,
    max_k: int | None = None,
  ) -> tuple[list[int], int] | None:
    """Return ``(draft_toks, match_len)`` from the most-recent occurrence of the longest suffix match."""
    ln = len(self._seq)
    min_mlen = max(1, int(min_match_len))
    if ln <= min_mlen:
      return None
    raw_ks = (k_choices,) if isinstance(k_choices, int) else k_choices
    ks_desc = sorted({int(k) for k in raw_ks if int(k) >= 1 and (max_k is None or int(k) <= max_k)}, reverse=True)
    if not ks_desc:
      return None

    u = self._link[self._last]
    while u > 0 and self._len[u] >= min_mlen:
      mlen = self._len[u]
      e = self._endpos[u]
      if e >= ln:
        e = self._prev_endpos[u]
      if 0 < e < ln:
        if mlen >= self.k7_min_mlen:
          cap_k = ks_desc[0]
        else:
          le5 = [k for k in ks_desc if k <= 5]
          cap_k = le5[0] if le5 else ks_desc[-1]
        for k in ks_desc:
          if k <= cap_k and e + k <= ln:
            return self._seq[e : e + k], mlen
      u = self._link[u]
    return None

  def draft_linear(
    self,
    seq: Sequence[int],
    *,
    k_choices: Sequence[int] = DEFAULT_DYNAMIC_K,
    min_match_len: int = 4,
    max_k: int | None = None,
  ) -> PLDDraft | None:
    """Sync on ``seq`` and return a ``PLDDraft`` (drop-in companion to ``PLDMixer.draft_linear``)."""
    self.sync_up_to(seq)
    res = self.lookup_continuation(k_choices, min_match_len=min_match_len, max_k=max_k)
    if res is None:
      return None
    toks, mlen = res
    return PLDDraft(tokens=toks, match_len=mlen, chosen_k=len(toks), source="sam")


# ---------------------------------------------------------------------------
# Custom RDNA3 (gfx1102) Kernels for NemoChonk DBlaze-V2 Shapes:
#   - in_features % 1024 == 0 (3072, 8192, 15360) for Q4_1 / Q5_K / Q8_0
#   - Non-power-of-2 GQA (hq=24, hkv=8 -> ratio 3), is_causal=False, T=1..16
#   - conv_prep & rope_cs for T=1..16
# ---------------------------------------------------------------------------

def _can_rdna3_1024(out_f: int, in_f: int, t_tot: int, dev: str) -> bool:
  return (
    HAS_TINYGRAD
    and _launch_multi is not None
    and bool(_HIP_PREAMBLE)
    and _df_rdna3_ok(dev)
    and 1 <= t_tot <= 16
    and in_f >= 1024
    and (in_f % 1024) == 0
    and out_f >= 16
  )


@functools.cache
def _gen_nemochonk_q8_1024(out_f: int, in_f: int, t_tile: int, x_is_f16: bool):
  """RDNA3 Wave32 Q8_0 GEMM for ``in_f % 1024 == 0`` (3072, 8192, 15360), ``1 <= t_tile <= 8``.

  4 waves (128 threads) = 32 lanes * 4 waves = 128 lanes * 8 weights/lane = 1024 weights/chunk.
  Each lane reads 1/4 of a 32-weight Q8_0 block (8 int8 weights + f16 scale ``d``), keeping
  register pressure minimal (0 spills!) across ``rows_per_wg = 4`` and ``t_tile <= 8``.
  """
  assert in_f % 1024 == 0 and 1 <= t_tile <= 8
  n_chunks = in_f // 1024
  n_blocks = in_f // 32
  row_bytes = n_blocks * 34
  rows_per_wg = 4
  n_wg = (out_f + rows_per_wg - 1) // rows_per_wg
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  kname = f"rdna3_nc_df_q8_o{out_f}_i{in_f}_t{t_tile}_{'h' if x_is_f16 else 'f'}"
  load_x = (
    "for (int j = 0; j < 8; j++) xv[t][j] = (float)xp[j];"
    if x_is_f16 else
    "for (int j = 0; j < 8; j++) xv[t][j] = xp[j];"
  )
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    float* __restrict__ out,
    const unsigned char* __restrict__ W,
    {x_ptr_t} __restrict__ x) {{
  SHARED_MEM float smem[4 * {rows_per_wg} * {t_tile}];
  int gidx = (int)__ockl_get_group_id(0);
  int tid  = (int)__ockl_get_local_id(0);
  int lane = tid & 31;
  int w_id = tid >> 5;
  int row_base = gidx * {rows_per_wg};
  float acc[{rows_per_wg}][{t_tile}];
  #pragma unroll
  for (int r = 0; r < {rows_per_wg}; r++)
    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) acc[r][t] = 0.0f;

  #pragma nounroll
  for (int ch = 0; ch < {n_chunks}; ch++) {{
    int elem = ch * 1024 + tid * 8;
    int blk  = elem >> 5;
    int in_b = elem & 31;
    float xv[{t_tile}][8];
    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) {{
      {x_ptr_t} xp = x + (size_t)t * {in_f} + elem;
      #pragma unroll
      {load_x}
    }}
    #pragma nounroll
    for (int r = 0; r < {rows_per_wg}; r++) {{
      int row = (row_base + r) < {out_f} ? (row_base + r) : ({out_f} - 1);
      const unsigned char* bp = W + (size_t)row * {row_bytes} + (size_t)blk * 34;
      unsigned short d_u16 = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8u);
      float d = (float)__builtin_bit_cast(half, d_u16);
      const signed char* qs = (const signed char*)(bp + 2 + in_b);
      float w0 = (float)qs[0] * d, w1 = (float)qs[1] * d, w2 = (float)qs[2] * d, w3 = (float)qs[3] * d;
      float w4 = (float)qs[4] * d, w5 = (float)qs[5] * d, w6 = (float)qs[6] * d, w7 = (float)qs[7] * d;
      #pragma unroll
      for (int t = 0; t < {t_tile}; t++) {{
        acc[r][t] += w0 * xv[t][0] + w1 * xv[t][1] + w2 * xv[t][2] + w3 * xv[t][3]
                   + w4 * xv[t][4] + w5 * xv[t][5] + w6 * xv[t][6] + w7 * xv[t][7];
      }}
    }}
  }}
  #pragma unroll
  for (int r = 0; r < {rows_per_wg}; r++) {{
    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) {{
      float sv = wave32_sum(acc[r][t]);
      if (lane == 0) smem[(w_id * {rows_per_wg} + r) * {t_tile} + t] = sv;
    }}
  }}
  WG_BARRIER();
  if (w_id == 0 && lane < {rows_per_wg}) {{
    int row = row_base + lane;
    if (row < {out_f}) {{
      #pragma unroll
      for (int t = 0; t < {t_tile}; t++) {{
        float tot = smem[(0 * {rows_per_wg} + lane) * {t_tile} + t]
                  + smem[(1 * {rows_per_wg} + lane) * {t_tile} + t]
                  + smem[(2 * {rows_per_wg} + lane) * {t_tile} + t]
                  + smem[(3 * {rows_per_wg} + lane) * {t_tile} + t];
        out[(size_t)t * {out_f} + row] = tot;
      }}
    }}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, 1, 1), (128, 1, 1), kname


@functools.cache
def _gen_nemochonk_q4_1_1024(out_f: int, in_f: int, t_tile: int, x_is_f16: bool):
  """Zero-spill 8 KB LDS 4-row/WG RDNA3 Wave32 Q4_1 GEMM (20 B / 32 weights) for ``1 <= t_tile <= 16``.

  Matches ``Q5K_v3`` architecture: 4 waves (1 row/wave, 32 lanes x 8 elems = 256 elems/iter),
  cooperative 128-bit ``x`` load into ``s_x`` LDS (4x row reuse), aligned 32-bit ``(d, m)`` +
  nibble loads, native ``v_dot2acc_f32_f16`` (``fdot2_u32``), and direct ``wave32_sum{1..4}``
  epilogue with ZERO second barrier.
  """
  assert in_f % 256 == 0 and 1 <= t_tile <= 16
  n_sb = in_f // 256
  row_bytes = (in_f // 32) * 20
  n_wg = (out_f + 3) // 4
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  kname = f"rdna3_nc_df_q41_v3_o{out_f}_i{in_f}_t{t_tile}_{'h' if x_is_f16 else 'f'}"
  n_t_iters = (t_tile + 3) // 4
  t_guard_open = "" if (t_tile % 4 == 0) else f"if (t < {t_tile}) {{ "
  t_guard_close = "" if (t_tile % 4 == 0) else " }"

  red_lines: list[str] = []
  t_idx = 0
  while t_idx < t_tile:
    rem = t_tile - t_idx
    if rem >= 4:
      red_lines.append(f"  wave32_sum4(acc[{t_idx}], acc[{t_idx + 1}], acc[{t_idx + 2}], acc[{t_idx + 3}]);")
      t_idx += 4
    elif rem == 3:
      red_lines.append(f"  wave32_sum3(acc[{t_idx}], acc[{t_idx + 1}], acc[{t_idx + 2}]);")
      t_idx += 3
    elif rem == 2:
      red_lines.append(f"  wave32_sum2(acc[{t_idx}], acc[{t_idx + 1}]);")
      t_idx += 2
    else:
      red_lines.append(f"  acc[{t_idx}] = wave32_sum(acc[{t_idx}]);")
      t_idx += 1
  red_code = "\n".join(red_lines)

  if x_is_f16:
    smem_decl = f"SHARED_MEM unsigned int s_x[{t_tile}][128];"
    load_sx = f"""    #pragma unroll
    for (int k = 0; k < {n_t_iters}; k++) {{
      int t = w_id + k * 4;
      {t_guard_open}*(u4_a2*)(&s_x[t][lane * 4]) = *(const u4_a2*)(x + (size_t)t * {in_f} + sb_off + lane * 8);{t_guard_close}
    }}"""
    pack_w = """    h2_t wh0 = pack_f2_h2(w0, w1);
    h2_t wh1 = pack_f2_h2(w2, w3);
    h2_t wh2 = pack_f2_h2(w4, w5);
    h2_t wh3 = pack_f2_h2(w6, w7);"""
    dot_loop = f"""    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) {{
      u4_a2 xv = *(const u4_a2*)(&s_x[t][lane * 4]);
      acc[t] = fdot2_u32(wh0, xv.x, acc[t]);
      acc[t] = fdot2_u32(wh1, xv.y, acc[t]);
      acc[t] = fdot2_u32(wh2, xv.z, acc[t]);
      acc[t] = fdot2_u32(wh3, xv.w, acc[t]);
      if ((t & 3) == 3) SCHED_BARRIER();
    }}"""
  else:
    smem_decl = f"SHARED_MEM float s_x[{t_tile}][256];"
    load_sx = f"""    #pragma unroll
    for (int k = 0; k < {n_t_iters}; k++) {{
      int t = w_id + k * 4;
      {t_guard_open}const float* xp = x + (size_t)t * {in_f} + sb_off + lane * 8;
      *(float4*)(&s_x[t][lane * 8])     = *(const float4*)(xp);
      *(float4*)(&s_x[t][lane * 8 + 4]) = *(const float4*)(xp + 4);{t_guard_close}
    }}"""
    pack_w = ""
    dot_loop = f"""    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) {{
      float4 x0 = *(const float4*)(&s_x[t][lane * 8]);
      float4 x1 = *(const float4*)(&s_x[t][lane * 8 + 4]);
      acc[t] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w
              + w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
      SCHED_BARRIER();
    }}"""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    float* __restrict__ out,
    const unsigned char* __restrict__ W,
    {x_ptr_t} __restrict__ x) {{
  {smem_decl}
  int gidx  = (int)__builtin_amdgcn_workgroup_id_x();
  int tid   = (int)__builtin_amdgcn_workitem_id_x();
  int lane  = tid & 31;
  int w_id  = WAVE_UNIFORM(tid >> 5);
  int sub_b = lane >> 2;         // 0..7 (32-elem Q4_1 block)
  int sub4  = (lane & 3) << 2;   // 0, 4, 8, 12 (4B = 8 nibbles)
  int row   = gidx * 4 + w_id;
  int row_s = (row < {out_f}) ? row : ({out_f} - 1);
  const unsigned char* w_row = W + (size_t)row_s * {row_bytes};
  float acc[{t_tile}];
  #pragma unroll
  for (int t = 0; t < {t_tile}; t++) acc[t] = 0.0f;

  // 2-stage software prefetch of Q4_1 block headers + nibbles across 256-elem chunks!
  const unsigned char* bp0 = w_row + (size_t)sub_b * 20;
  unsigned int dm_cur = *(const unsigned int*)bp0;
  unsigned int nb_cur = *(const unsigned int*)(bp0 + 4 + sub4);

  #pragma nounroll
  for (int sb = 0; sb < {n_sb}; sb++) {{
    if (sb > 0) WG_BARRIER();
    size_t sb_off = (size_t)sb * 256;
{load_sx}
    unsigned int dm_nxt = 0u, nb_nxt = 0u;
    if (sb + 1 < {n_sb}) {{
      const unsigned char* bpn = w_row + (size_t)((sb + 1) * 8 + sub_b) * 20;
      dm_nxt = *(const unsigned int*)bpn;
      nb_nxt = *(const unsigned int*)(bpn + 4 + sub4);
    }}
    float d = unpack_h2_lo(dm_cur);
    float m = unpack_h2_hi(dm_cur);
    float w0 = (float)(nb_cur & 0xFu) * d + m;
    float w1 = (float)((nb_cur >> 4u) & 0xFu) * d + m;
    float w2 = (float)((nb_cur >> 8u) & 0xFu) * d + m;
    float w3 = (float)((nb_cur >> 12u) & 0xFu) * d + m;
    float w4 = (float)((nb_cur >> 16u) & 0xFu) * d + m;
    float w5 = (float)((nb_cur >> 20u) & 0xFu) * d + m;
    float w6 = (float)((nb_cur >> 24u) & 0xFu) * d + m;
    float w7 = (float)((nb_cur >> 28u) & 0xFu) * d + m;
{pack_w}
    WG_BARRIER();
{dot_loop}
    dm_cur = dm_nxt;
    nb_cur = nb_nxt;
  }}
{red_code}
  if (lane == 0 && row < {out_f}) {{
    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) out[(size_t)t * {out_f} + row] = acc[t];
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, 1, 1), (128, 1, 1), kname


@functools.cache
def _gen_nemochonk_q4_1_swiglu(inter: int, in_f: int, t_tile: int):
  """Fused Q4_1 gate_up_proj + FP32 SiLU(gate) * up -> FP16 [T, inter] (2x fewer s_x loads, 0 gu buffer!)."""
  assert in_f % 256 == 0 and inter % 4 == 0 and 1 <= t_tile <= 16
  n_sb = in_f // 256
  row_bytes = (in_f // 32) * 20
  n_wg = inter // 4
  kname = f"rdna3_nc_df_q41_swiglu_i{inter}_k{in_f}_t{t_tile}"
  n_t_iters = (t_tile + 3) // 4
  t_guard_open = "" if (t_tile % 4 == 0) else f"if (t < {t_tile}) {{ "
  t_guard_close = "" if (t_tile % 4 == 0) else " }"

  def _make_red(arr: str) -> str:
    lines: list[str] = []
    ti = 0
    while ti < t_tile:
      rem = t_tile - ti
      if rem >= 4:
        lines.append(f"  wave32_sum4({arr}[{ti}], {arr}[{ti + 1}], {arr}[{ti + 2}], {arr}[{ti + 3}]);")
        ti += 4
      elif rem == 3:
        lines.append(f"  wave32_sum3({arr}[{ti}], {arr}[{ti + 1}], {arr}[{ti + 2}]);")
        ti += 3
      elif rem == 2:
        lines.append(f"  wave32_sum2({arr}[{ti}], {arr}[{ti + 1}]);")
        ti += 2
      else:
        lines.append(f"  {arr}[{ti}] = wave32_sum({arr}[{ti}]);")
        ti += 1
    return "\n".join(lines)

  red_g = _make_red("acc_g")
  red_u = _make_red("acc_u")
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    half* __restrict__ out,
    const unsigned char* __restrict__ W,
    const half* __restrict__ x) {{
  SHARED_MEM unsigned int s_x[{t_tile}][128];
  int gidx  = (int)__builtin_amdgcn_workgroup_id_x();
  int tid   = (int)__builtin_amdgcn_workitem_id_x();
  int lane  = tid & 31;
  int w_id  = WAVE_UNIFORM(tid >> 5);
  int sub_b = lane >> 2;
  int sub4  = (lane & 3) << 2;
  int row   = gidx * 4 + w_id;
  const unsigned char* wg_row = W + (size_t)row * {row_bytes};
  const unsigned char* wu_row = W + (size_t)(row + {inter}) * {row_bytes};
  float acc_g[{t_tile}], acc_u[{t_tile}];
  #pragma unroll
  for (int t = 0; t < {t_tile}; t++) {{ acc_g[t] = 0.0f; acc_u[t] = 0.0f; }}

  const unsigned char* bpg0 = wg_row + (size_t)sub_b * 20;
  unsigned int dmg_cur = *(const unsigned int*)bpg0;
  unsigned int nbg_cur = *(const unsigned int*)(bpg0 + 4 + sub4);

  #pragma nounroll
  for (int sb = 0; sb < {n_sb}; sb++) {{
    if (sb > 0) WG_BARRIER();
    size_t sb_off = (size_t)sb * 256;
    #pragma unroll
    for (int k = 0; k < {n_t_iters}; k++) {{
      int t = w_id + k * 4;
      {t_guard_open}*(u4_a2*)(&s_x[t][lane * 4]) = *(const u4_a2*)(x + (size_t)t * {in_f} + sb_off + lane * 8);{t_guard_close}
    }}
    // Prefetch up-row for this sb while unpacking gate-row!
    const unsigned char* bpu = wu_row + (size_t)(sb * 8 + sub_b) * 20;
    unsigned int dmu = *(const unsigned int*)bpu;
    unsigned int nbu = *(const unsigned int*)(bpu + 4 + sub4);
    h2_t gh0, gh1, gh2, gh3;
    {{
      float d = unpack_h2_lo(dmg_cur), m = unpack_h2_hi(dmg_cur);
      gh0 = pack_f2_h2((float)(nbg_cur & 0xFu) * d + m, (float)((nbg_cur >> 4u) & 0xFu) * d + m);
      gh1 = pack_f2_h2((float)((nbg_cur >> 8u) & 0xFu) * d + m, (float)((nbg_cur >> 12u) & 0xFu) * d + m);
      gh2 = pack_f2_h2((float)((nbg_cur >> 16u) & 0xFu) * d + m, (float)((nbg_cur >> 20u) & 0xFu) * d + m);
      gh3 = pack_f2_h2((float)((nbg_cur >> 24u) & 0xFu) * d + m, (float)((nbg_cur >> 28u) & 0xFu) * d + m);
    }}
    WG_BARRIER();
    // Prefetch next chunk's gate-row while running gate dots!
    unsigned int dmg_nxt = 0u, nbg_nxt = 0u;
    if (sb + 1 < {n_sb}) {{
      const unsigned char* bpgn = wg_row + (size_t)((sb + 1) * 8 + sub_b) * 20;
      dmg_nxt = *(const unsigned int*)bpgn;
      nbg_nxt = *(const unsigned int*)(bpgn + 4 + sub4);
    }}
    h2_t uh0, uh1, uh2, uh3;
    {{
      float d = unpack_h2_lo(dmu), m = unpack_h2_hi(dmu);
      uh0 = pack_f2_h2((float)(nbu & 0xFu) * d + m, (float)((nbu >> 4u) & 0xFu) * d + m);
      uh1 = pack_f2_h2((float)((nbu >> 8u) & 0xFu) * d + m, (float)((nbu >> 12u) & 0xFu) * d + m);
      uh2 = pack_f2_h2((float)((nbu >> 16u) & 0xFu) * d + m, (float)((nbu >> 20u) & 0xFu) * d + m);
      uh3 = pack_f2_h2((float)((nbu >> 24u) & 0xFu) * d + m, (float)((nbu >> 28u) & 0xFu) * d + m);
    }}
    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) {{
      u4_a2 xv = *(const u4_a2*)(&s_x[t][lane * 4]);
      acc_g[t] = fdot2_u32(gh0, xv.x, acc_g[t]);
      acc_g[t] = fdot2_u32(gh1, xv.y, acc_g[t]);
      acc_g[t] = fdot2_u32(gh2, xv.z, acc_g[t]);
      acc_g[t] = fdot2_u32(gh3, xv.w, acc_g[t]);
      acc_u[t] = fdot2_u32(uh0, xv.x, acc_u[t]);
      acc_u[t] = fdot2_u32(uh1, xv.y, acc_u[t]);
      acc_u[t] = fdot2_u32(uh2, xv.z, acc_u[t]);
      acc_u[t] = fdot2_u32(uh3, xv.w, acc_u[t]);
      if ((t & 1) == 1) SCHED_BARRIER();
    }}
    dmg_cur = dmg_nxt;
    nbg_cur = nbg_nxt;
  }}
{red_g}
{red_u}
  if (lane == 0) {{
    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) {{
      float g = acc_g[t];
      float sig = 1.0f / (1.0f + __builtin_exp2f(-g * 1.4426950408889634f));
      out[(size_t)t * {inter} + row] = (half)((g * sig) * acc_u[t]);
    }}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, 1, 1), (128, 1, 1), kname


def rdna3_nemochonk_q4_1_swiglu(x_f16: Tensor, packed_gu: Tensor, inter: int, in_f: int) -> Tensor:
  orig_shape = x_f16.shape
  T = int(x_f16.numel()) // in_f
  xh = _ensure_contig(x_f16, dtypes.float16).reshape(T, in_f)
  src, g, l, kn = _gen_nemochonk_q4_1_swiglu(inter, in_f, T)
  (out,) = _launch_multi([((T, inter), dtypes.float16)], str(xh.device), kn, src, g, l, packed_gu, xh)
  return out.reshape(*orig_shape[:-1], inter)


@functools.cache
def _gen_nemochonk_q5k_1024(out_f: int, in_f: int, t_tile: int, x_is_f16: bool):
  """Zero-spill 8 KB LDS 4-row/WG RDNA3 Wave32 SoA Q5_K GEMM (176 B / 256 weights) for ``1 <= t_tile <= 16``.

  4 waves (128 threads) cooperate on ``rows_per_wg = 4`` output rows (1 row/wave, 32 lanes x 8 elems =
  1 superblock of 256 elems/iter):
    - Cooperative coalesced 128-bit ``global_load_b128`` of ``x[0..t_tile-1, sb*256..+255]`` into
      ``s_x`` (ONLY 8 KB LDS at ``t_tile=16`` FP16 -> 4x reuse across 4 rows, zero L2 x-reload thrash!).
    - Scalar ``s_load_b128`` for the 16-byte superblock metadata + coalesced ``ql4`` / ``qhb`` loads,
      overlapped before ``WG_BARRIER()``.
    - Bank-conflict-free ``ds_load_b128`` + native RDNA3 ``v_dot2acc_f32_f16`` (``fdot2_u32``) inner
      loop for FP16 ``x`` (~60 VGPRs, 0 scratch spills, max 16 waves/SIMD occupancy!).
    - Direct ``wave32_sum{1,2,3,4}`` epilogue with ZERO second barrier and ZERO smem reduction.
  """
  assert in_f % 256 == 0 and 1 <= t_tile <= 16
  n_sb = in_f // 256
  row_bytes = n_sb * 176
  n_wg = (out_f + 3) // 4
  x_ptr_t = "const half*" if x_is_f16 else "const float*"
  kname = f"rdna3_nc_df_q5k_v3_o{out_f}_i{in_f}_t{t_tile}_{'h' if x_is_f16 else 'f'}"
  n_t_iters = (t_tile + 3) // 4
  t_guard_open = "" if (t_tile % 4 == 0) else f"if (t < {t_tile}) {{ "
  t_guard_close = "" if (t_tile % 4 == 0) else " }"

  red_lines: list[str] = []
  t_idx = 0
  while t_idx < t_tile:
    rem = t_tile - t_idx
    if rem >= 4:
      red_lines.append(f"  wave32_sum4(acc[{t_idx}], acc[{t_idx + 1}], acc[{t_idx + 2}], acc[{t_idx + 3}]);")
      t_idx += 4
    elif rem == 3:
      red_lines.append(f"  wave32_sum3(acc[{t_idx}], acc[{t_idx + 1}], acc[{t_idx + 2}]);")
      t_idx += 3
    elif rem == 2:
      red_lines.append(f"  wave32_sum2(acc[{t_idx}], acc[{t_idx + 1}]);")
      t_idx += 2
    else:
      red_lines.append(f"  acc[{t_idx}] = wave32_sum(acc[{t_idx}]);")
      t_idx += 1
  red_code = "\n".join(red_lines)

  if x_is_f16:
    smem_decl = f"SHARED_MEM unsigned int s_x[{t_tile}][128];"
    load_sx = f"""    #pragma unroll
    for (int k = 0; k < {n_t_iters}; k++) {{
      int t = w_id + k * 4;
      {t_guard_open}*(u4_a2*)(&s_x[t][lane * 4]) = *(const u4_a2*)(x + (size_t)t * {in_f} + sb_off + lane * 8);{t_guard_close}
    }}"""
    pack_w = """    h2_t wh0 = pack_f2_h2(w0, w1);
    h2_t wh1 = pack_f2_h2(w2, w3);
    h2_t wh2 = pack_f2_h2(w4, w5);
    h2_t wh3 = pack_f2_h2(w6, w7);"""
    dot_loop = f"""    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) {{
      u4_a2 xv = *(const u4_a2*)(&s_x[t][lane * 4]);
      acc[t] = fdot2_u32(wh0, xv.x, acc[t]);
      acc[t] = fdot2_u32(wh1, xv.y, acc[t]);
      acc[t] = fdot2_u32(wh2, xv.z, acc[t]);
      acc[t] = fdot2_u32(wh3, xv.w, acc[t]);
      if ((t & 3) == 3) SCHED_BARRIER();
    }}"""
  else:
    smem_decl = f"SHARED_MEM float s_x[{t_tile}][256];"
    load_sx = f"""    #pragma unroll
    for (int k = 0; k < {n_t_iters}; k++) {{
      int t = w_id + k * 4;
      {t_guard_open}const float* xp = x + (size_t)t * {in_f} + sb_off + lane * 8;
      *(float4*)(&s_x[t][lane * 8])     = *(const float4*)(xp);
      *(float4*)(&s_x[t][lane * 8 + 4]) = *(const float4*)(xp + 4);{t_guard_close}
    }}"""
    pack_w = ""
    dot_loop = f"""    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) {{
      float4 x0 = *(const float4*)(&s_x[t][lane * 8]);
      float4 x1 = *(const float4*)(&s_x[t][lane * 8 + 4]);
      acc[t] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w
              + w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
      SCHED_BARRIER();
    }}"""

  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    float* __restrict__ out,
    const unsigned char* __restrict__ W,
    {x_ptr_t} __restrict__ x) {{
  {smem_decl}
  int gidx = (int)__builtin_amdgcn_workgroup_id_x();
  int tid  = (int)__builtin_amdgcn_workitem_id_x();
  int lane = tid & 31;
  int w_id = WAVE_UNIFORM(tid >> 5);
  int sub_b = lane >> 2;      // 0..7 (32-elem sub-block)
  int row   = gidx * 4 + w_id;
  int row_s = (row < {out_f}) ? row : ({out_f} - 1);
  const unsigned char* w_row = W + (size_t)row_s * {row_bytes};
  float acc[{t_tile}];
  #pragma unroll
  for (int t = 0; t < {t_tile}; t++) acc[t] = 0.0f;

  #pragma nounroll
  for (int sb = 0; sb < {n_sb}; sb++) {{
    if (sb > 0) WG_BARRIER();
    size_t sb_off = (size_t)sb * 256;
{load_sx}
    const unsigned char* sp = w_row + (size_t)sb * 176;
    const unsigned int* mp = (const unsigned int*)(sp + 160);
    unsigned int m0 = mp[0], m1 = mp[1], m2 = mp[2], d_dm = mp[3];
    float d  = unpack_h2_lo(d_dm);
    float dm = unpack_h2_hi(d_dm);
    unsigned int sc_word = (sub_b < 4) ? m0 : m1;
    unsigned int sc_b = (sc_word >> ((unsigned int)(sub_b & 3) * 8u)) & 0xFFu;
    unsigned int mn_b = (m2 >> ((unsigned int)(sub_b >> 1) * 8u)) & 0xFFu;
    float qsc = (float)(sc_b & 63u);
    unsigned int mn_hi = (sub_b & 1) ? ((mn_b >> 4u) & 15u) : (mn_b & 15u);
    float qmn = (float)(((sc_b >> 6u) & 3u) | (mn_hi << 2u));
    float eff_s = qsc * d;
    float eff_m = -(qmn * dm);

    unsigned int ql4 = *(const unsigned int*)(sp + lane * 4);
    unsigned int qhb = (unsigned int)sp[128 + lane];
    unsigned int b0 = ql4 & 0xFFu, b1 = (ql4 >> 8u) & 0xFFu, b2 = (ql4 >> 16u) & 0xFFu, b3 = (ql4 >> 24u) & 0xFFu;
    float w0 = (float)((b0 & 0xFu) | ((qhb & 1u) << 4u)) * eff_s + eff_m;
    float w1 = (float)((b1 & 0xFu) | (((qhb >> 1u) & 1u) << 4u)) * eff_s + eff_m;
    float w2 = (float)((b2 & 0xFu) | (((qhb >> 2u) & 1u) << 4u)) * eff_s + eff_m;
    float w3 = (float)((b3 & 0xFu) | (((qhb >> 3u) & 1u) << 4u)) * eff_s + eff_m;
    float w4 = (float)(((b0 >> 4u) & 0xFu) | (((qhb >> 4u) & 1u) << 4u)) * eff_s + eff_m;
    float w5 = (float)(((b1 >> 4u) & 0xFu) | (((qhb >> 5u) & 1u) << 4u)) * eff_s + eff_m;
    float w6 = (float)(((b2 >> 4u) & 0xFu) | (((qhb >> 6u) & 1u) << 4u)) * eff_s + eff_m;
    float w7 = (float)(((b3 >> 4u) & 0xFu) | (((qhb >> 7u) & 1u) << 4u)) * eff_s + eff_m;
{pack_w}
    WG_BARRIER();
{dot_loop}
  }}
{red_code}
  if (lane == 0 && row < {out_f}) {{
    #pragma unroll
    for (int t = 0; t < {t_tile}; t++) out[(size_t)t * {out_f} + row] = acc[t];
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg, 1, 1), (128, 1, 1), kname


def _run_tiled_rdna3_quant_linear(
  x: Tensor,
  packed: Tensor,
  out_f: int,
  in_f: int,
  gen_fn: Callable[[int, int, int, bool], tuple[str, tuple[int, int, int], tuple[int, int, int], str]],
  *,
  max_tile: int = 8,
) -> Tensor:
  """Dispatch RDNA3 ``in_f % 1024 == 0`` kernel in ``t_tile <= max_tile`` tiles."""
  orig_shape = x.shape
  t_tot = 1
  for s in orig_shape[:-1]:
    t_tot *= int(s)
  x_is_f16 = (x.dtype == dtypes.float16)
  xc = _ensure_contig(x, dtypes.float16 if x_is_f16 else dtypes.float32).reshape(t_tot, in_f)
  wc = _ensure_contig(packed, dtypes.uint8).reshape(-1)
  if t_tot <= max_tile:
    src, gs, ls, kn = gen_fn(out_f, in_f, t_tot, x_is_f16)
    (out,) = _launch_multi([((t_tot, out_f), dtypes.float32)], str(xc.device), kn, src, gs, ls, wc, xc)
    return out.reshape(*orig_shape[:-1], out_f)
  parts: list[Tensor] = []
  for off in range(0, t_tot, max_tile):
    tt = min(max_tile, t_tot - off)
    xt = xc[off : off + tt].contiguous()
    src, gs, ls, kn = gen_fn(out_f, in_f, tt, x_is_f16)
    (ot,) = _launch_multi([((tt, out_f), dtypes.float32)], str(xc.device), kn, src, gs, ls, wc, xt)
    parts.append(ot)
  return Tensor.cat(*parts, dim=0).reshape(*orig_shape[:-1], out_f)


def rdna3_nemochonk_q8_linear(x: Tensor, packed: Tensor, out_f: int, in_f: int) -> Tensor:
  return _run_tiled_rdna3_quant_linear(x, packed, out_f, in_f, _gen_nemochonk_q8_1024)


def rdna3_nemochonk_q4_1_linear(x: Tensor, packed: Tensor, out_f: int, in_f: int) -> Tensor:
  return _run_tiled_rdna3_quant_linear(x, packed, out_f, in_f, _gen_nemochonk_q4_1_1024, max_tile=16)


def rdna3_nemochonk_q5k_linear(x: Tensor, packed: Tensor, out_f: int, in_f: int) -> Tensor:
  return _run_tiled_rdna3_quant_linear(x, packed, out_f, in_f, _gen_nemochonk_q5k_1024, max_tile=16)


@functools.cache
def _gen_nemochonk_dflash_attn(
  hq: int, hkv: int, t_blk: int, hd: int, kv_win: int, eff_win: int, is_causal: bool, kv_kind: str, out_f16: bool
):
  """1-kernel online-softmax FlashAttention supporting arbitrary ``hq % hkv == 0`` (e.g. 24/8=3!),
  ``is_causal=False`` (bidirectional block + sliding-window ring KV), and ``t_blk in 1..16``.
  """
  assert hd == 128 and (hq % hkv) == 0 and 1 <= t_blk <= 16
  gqa_group = hq // hkv
  scale = hd ** -0.5
  out_t = "half" if out_f16 else "float"
  kname = f"rdna3_nc_df_attn_hq{hq}_kv{hkv}_t{t_blk}_w{kv_win}_e{eff_win}_c{int(is_causal)}_{kv_kind}_{'h' if out_f16 else 'f'}"
  if kv_kind == "f16":
    kv_ptr_t = "const half*"
    def ld_kv(expr: str) -> str: return f"(float)({expr})"
  elif kv_kind == "bf16":
    kv_ptr_t = "const unsigned short*"
    def ld_kv(expr: str) -> str: return f"bf16_to_f32({expr})"
  else:
    kv_ptr_t = "const float*"
    def ld_kv(expr: str) -> str: return f"({expr})"
  blk_cond = "int dist = qp - q_pos[j]; if (dist >= 0 && dist < " + str(eff_win) + ")" if is_causal else "if (1)"
  store_o = (
    f"""
    out[(size_t)t * {hq * hd} + (size_t)h * {hd} + lane]      = (half)(o0 * inv_l);
    out[(size_t)t * {hq * hd} + (size_t)h * {hd} + lane + 32] = (half)(o1 * inv_l);
    out[(size_t)t * {hq * hd} + (size_t)h * {hd} + lane + 64] = (half)(o2 * inv_l);
    out[(size_t)t * {hq * hd} + (size_t)h * {hd} + lane + 96] = (half)(o3 * inv_l);"""
    if out_f16 else
    f"""
    out[(size_t)t * {hq * hd} + (size_t)h * {hd} + lane]      = o0 * inv_l;
    out[(size_t)t * {hq * hd} + (size_t)h * {hd} + lane + 32] = o1 * inv_l;
    out[(size_t)t * {hq * hd} + (size_t)h * {hd} + lane + 64] = o2 * inv_l;
    out[(size_t)t * {hq * hd} + (size_t)h * {hd} + lane + 96] = o3 * inv_l;"""
  )
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    {out_t}* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    {kv_ptr_t} __restrict__ cache_k,
    {kv_ptr_t} __restrict__ cache_v,
    const int* __restrict__ cache_pos,
    const int* __restrict__ q_pos) {{
  int h    = (int)__ockl_get_group_id(0);
  int t    = (int)__ockl_get_group_id(1);
  int lane = (int)__ockl_get_local_id(0);
  int hkv  = h / {gqa_group};
  int qp   = WAVE_UNIFORM(q_pos[t]);

  const float* qptr = q + ((size_t)h * {t_blk} + t) * {hd};
  float q0 = qptr[lane], q1 = qptr[lane + 32], q2 = qptr[lane + 64], q3 = qptr[lane + 96];

  float m_i = -1e30f;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // 1. Sliding-window ring KV cache
  size_t kv_base = (size_t)hkv * {kv_win} * {hd};
  #pragma nounroll
  for (int s = 0; s < {kv_win}; s++) {{
    int kp = WAVE_UNIFORM(cache_pos[s]);
    int dist = qp - kp;
    if (dist >= 0 && dist < {eff_win}) {{
      {kv_ptr_t} kp_ptr = cache_k + kv_base + (size_t)s * {hd};
      float dot = q0 * {ld_kv("kp_ptr[lane]")} + q1 * {ld_kv("kp_ptr[lane + 32]")}
                + q2 * {ld_kv("kp_ptr[lane + 64]")} + q3 * {ld_kv("kp_ptr[lane + 96]")};
      float sc = wave32_sum(dot) * {scale:.12e}f;
      float mn = (sc > m_i) ? sc : m_i;
      float ep = fast_expf(m_i - mn);
      float ew = fast_expf(sc - mn);
      l_i = l_i * ep + ew;
      {kv_ptr_t} vp_ptr = cache_v + kv_base + (size_t)s * {hd};
      o0 = o0 * ep + ew * {ld_kv("vp_ptr[lane]")};
      o1 = o1 * ep + ew * {ld_kv("vp_ptr[lane + 32]")};
      o2 = o2 * ep + ew * {ld_kv("vp_ptr[lane + 64]")};
      o3 = o3 * ep + ew * {ld_kv("vp_ptr[lane + 96]")};
      m_i = mn;
    }}
  }}

  // 2. Current draft block KV (bidirectional when is_causal=False!)
  #pragma unroll
  for (int j = 0; j < {t_blk}; j++) {{
    {blk_cond} {{
      const float* kbp = kb + ((size_t)hkv * {t_blk} + j) * {hd};
      float dot = q0 * kbp[lane] + q1 * kbp[lane + 32] + q2 * kbp[lane + 64] + q3 * kbp[lane + 96];
      float sc = wave32_sum(dot) * {scale:.12e}f;
      float mn = (sc > m_i) ? sc : m_i;
      float ep = fast_expf(m_i - mn);
      float ew = fast_expf(sc - mn);
      l_i = l_i * ep + ew;
      const float* vbp = vb + ((size_t)hkv * {t_blk} + j) * {hd};
      o0 = o0 * ep + ew * vbp[lane];
      o1 = o1 * ep + ew * vbp[lane + 32];
      o2 = o2 * ep + ew * vbp[lane + 64];
      o3 = o3 * ep + ew * vbp[lane + 96];
      m_i = mn;
    }}
  }}

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  {store_o}
}}
"""
  return _HIP_PREAMBLE + body, (hq, t_blk, 1), (32, 1, 1), kname


@functools.cache
def _gen_nemochonk_dflash_attn_splitk(
  hq: int, hkv: int, t_blk: int, hd: int, kv_win: int, eff_win: int, is_causal: bool, kv_kind: str, out_f16: bool,
  n_splits: int = 16,
):
  """2-stage GQA-fused Split-K FlashDecoding for DFlash-2 sliding-window attention (``W=2048``).

  Stage 1: Grid ``(hkv, n_splits, 1)``, Local ``(32 * t_blk, 1, 1)``.
    - Each WG owns 1 KV head and ``kv_win / n_splits`` positions, with ``t_blk`` waves (1 wave/token)
      sharing the EXACT SAME coalesced 64-bit K/V loads in L1 and looping over all ``gqa_group`` Q heads!
    - Eliminates ``gqa_group * t_blk`` (12x!) redundant GDDR6 reads and saturates all 28 CUs at ``W=2048``!
  Stage 2: Grid ``(hq, t_blk, 1)``, Local ``(32, 1, 1)`` — combines ``n_splits`` partials in ~15 us.
  """
  assert hd == 128 and (hq % hkv) == 0 and 1 <= t_blk <= 16 and kv_win % n_splits == 0
  gqa_group = hq // hkv
  assert gqa_group in (1, 2, 3, 4, 8), f"unsupported gqa_group={gqa_group}"
  chunk = kv_win // n_splits
  scale = hd ** -0.5
  out_t = "half" if out_f16 else "float"
  t_tile = min(t_blk, 8)
  t_groups = (t_blk + t_tile - 1) // t_tile
  wg_sz = 32 * t_tile
  tag = f"hq{hq}_kv{hkv}_t{t_blk}_w{kv_win}_e{eff_win}_c{int(is_causal)}_sp{n_splits}_{kv_kind}_{'h' if out_f16 else 'f'}"
  kpart = f"rdna3_nc_df_attnp_{tag}"
  kcomb = f"rdna3_nc_df_attnc_{tag}"

  if kv_kind == "f16":
    kv_ptr_t = "const half*"
    q_load = f"""  h2_t qh0[{gqa_group}], qh1[{gqa_group}];
  float qf0[{gqa_group}], qf1[{gqa_group}], qf2[{gqa_group}], qf3[{gqa_group}];
  #pragma unroll
  for (int g = 0; g < {gqa_group}; g++) {{
    int h = hkv * {gqa_group} + g;
    float4 qv = *(const float4*)(q + ((size_t)h * {t_blk} + t) * 128 + lane * 4);
    qf0[g] = qv.x; qf1[g] = qv.y; qf2[g] = qv.z; qf3[g] = qv.w;
    qh0[g] = pack_f2_h2(qv.x, qv.y);
    qh1[g] = pack_f2_h2(qv.z, qv.w);
  }}"""
    k_load_and_dot = f"""      u2_a2 kv = *(const u2_a2*)(cache_k + kv_base + (size_t)s * 128 + lane * 4);
      float d_arr[{gqa_group}];
      #pragma unroll
      for (int g = 0; g < {gqa_group}; g++) {{
        d_arr[g] = fdot2_u32(qh0[g], kv.x, fdot2_u32(qh1[g], kv.y, 0.0f));
      }}"""
    v_load = """      u2_a2 vv = *(const u2_a2*)(cache_v + kv_base + (size_t)s * 128 + lane * 4);
      float v0 = unpack_h2_lo(vv.x), v1 = unpack_h2_hi(vv.x);
      float v2 = unpack_h2_lo(vv.y), v3 = unpack_h2_hi(vv.y);"""
  elif kv_kind == "bf16":
    kv_ptr_t = "const unsigned short*"
    q_load = f"""  float qf0[{gqa_group}], qf1[{gqa_group}], qf2[{gqa_group}], qf3[{gqa_group}];
  #pragma unroll
  for (int g = 0; g < {gqa_group}; g++) {{
    int h = hkv * {gqa_group} + g;
    float4 qv = *(const float4*)(q + ((size_t)h * {t_blk} + t) * 128 + lane * 4);
    qf0[g] = qv.x; qf1[g] = qv.y; qf2[g] = qv.z; qf3[g] = qv.w;
  }}"""
    k_load_and_dot = f"""      u2_a2 kv = *(const u2_a2*)(cache_k + kv_base + (size_t)s * 128 + lane * 4);
      float k0 = bf16_to_f32((unsigned short)(kv.x & 0xFFFFu)), k1 = bf16_to_f32((unsigned short)(kv.x >> 16u));
      float k2 = bf16_to_f32((unsigned short)(kv.y & 0xFFFFu)), k3 = bf16_to_f32((unsigned short)(kv.y >> 16u));
      float d_arr[{gqa_group}];
      #pragma unroll
      for (int g = 0; g < {gqa_group}; g++) {{
        d_arr[g] = qf0[g] * k0 + qf1[g] * k1 + qf2[g] * k2 + qf3[g] * k3;
      }}"""
    v_load = """      u2_a2 vv = *(const u2_a2*)(cache_v + kv_base + (size_t)s * 128 + lane * 4);
      float v0 = bf16_to_f32((unsigned short)(vv.x & 0xFFFFu)), v1 = bf16_to_f32((unsigned short)(vv.x >> 16u));
      float v2 = bf16_to_f32((unsigned short)(vv.y & 0xFFFFu)), v3 = bf16_to_f32((unsigned short)(vv.y >> 16u));"""
  else:
    kv_ptr_t = "const float*"
    q_load = f"""  float qf0[{gqa_group}], qf1[{gqa_group}], qf2[{gqa_group}], qf3[{gqa_group}];
  #pragma unroll
  for (int g = 0; g < {gqa_group}; g++) {{
    int h = hkv * {gqa_group} + g;
    float4 qv = *(const float4*)(q + ((size_t)h * {t_blk} + t) * 128 + lane * 4);
    qf0[g] = qv.x; qf1[g] = qv.y; qf2[g] = qv.z; qf3[g] = qv.w;
  }}"""
    k_load_and_dot = f"""      float4 kv = *(const float4*)(cache_k + kv_base + (size_t)s * 128 + lane * 4);
      float d_arr[{gqa_group}];
      #pragma unroll
      for (int g = 0; g < {gqa_group}; g++) {{
        d_arr[g] = qf0[g] * kv.x + qf1[g] * kv.y + qf2[g] * kv.z + qf3[g] * kv.w;
      }}"""
    v_load = """      float4 vv = *(const float4*)(cache_v + kv_base + (size_t)s * 128 + lane * 4);
      float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;"""

  if gqa_group == 8:
    wred = "      wave32_sum4(d_arr[0], d_arr[1], d_arr[2], d_arr[3]);\n      wave32_sum4(d_arr[4], d_arr[5], d_arr[6], d_arr[7]);"
  elif gqa_group == 3:
    wred = "      wave32_sum3(d_arr[0], d_arr[1], d_arr[2]);"
  elif gqa_group == 4:
    wred = "      wave32_sum4(d_arr[0], d_arr[1], d_arr[2], d_arr[3]);"
  elif gqa_group == 2:
    wred = "      wave32_sum2(d_arr[0], d_arr[1]);"
  else:
    wred = "      d_arr[0] = wave32_sum(d_arr[0]);"

  blk_cond = "int dist = qp - q_pos[j]; if (dist >= 0 && dist < " + str(eff_win) + ")" if is_causal else "if (1)"

  part_body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size({wg_sz}, {wg_sz}))) {kpart}(
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    {kv_ptr_t} __restrict__ cache_k,
    {kv_ptr_t} __restrict__ cache_v,
    const int* __restrict__ cache_pos,
    const int* __restrict__ q_pos) {{
  int hkv   = (int)__builtin_amdgcn_workgroup_id_x();
  int sp    = (int)__builtin_amdgcn_workgroup_id_y();
  int tgrp  = (int)__builtin_amdgcn_workgroup_id_z();
  int tid   = (int)__builtin_amdgcn_workitem_id_x();
  int lane  = tid & 31;
  int t     = tgrp * {t_tile} + WAVE_UNIFORM(tid >> 5);
  if (t >= {t_blk}) return;
  int qp    = WAVE_UNIFORM(q_pos[t]);

{q_load}
  float m_i[{gqa_group}], l_i[{gqa_group}];
  float o0[{gqa_group}], o1[{gqa_group}], o2[{gqa_group}], o3[{gqa_group}];
  #pragma unroll
  for (int g = 0; g < {gqa_group}; g++) {{
    m_i[g] = -1e30f; l_i[g] = 0.0f;
    o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
  }}

  size_t kv_base = (size_t)hkv * {kv_win} * 128;
  int s_beg = sp * {chunk};
  int s_end = s_beg + {chunk};
  #pragma nounroll
  for (int s = s_beg; s < s_end; s++) {{
    int kp = WAVE_UNIFORM(cache_pos[s]);
    int dist = qp - kp;
    if (dist >= 0 && dist < {eff_win}) {{
{k_load_and_dot}
{wred}
{v_load}
      #pragma unroll
      for (int g = 0; g < {gqa_group}; g++) {{
        float sc = d_arr[g] * {scale:.12e}f;
        float mn = (sc > m_i[g]) ? sc : m_i[g];
        float ep = fast_expf(m_i[g] - mn);
        float ew = fast_expf(sc - mn);
        l_i[g] = l_i[g] * ep + ew;
        o0[g] = o0[g] * ep + ew * v0;
        o1[g] = o1[g] * ep + ew * v1;
        o2[g] = o2[g] * ep + ew * v2;
        o3[g] = o3[g] * ep + ew * v3;
        m_i[g] = mn;
      }}
    }}
  }}

  if (sp == 0) {{
    #pragma unroll
    for (int j = 0; j < {t_blk}; j++) {{
      {blk_cond} {{
        float4 kbv = *(const float4*)(kb + ((size_t)hkv * {t_blk} + j) * 128 + lane * 4);
        float d_arr[{gqa_group}];
        #pragma unroll
        for (int g = 0; g < {gqa_group}; g++) {{
          d_arr[g] = qf0[g] * kbv.x + qf1[g] * kbv.y + qf2[g] * kbv.z + qf3[g] * kbv.w;
        }}
{wred}
        float4 vbv = *(const float4*)(vb + ((size_t)hkv * {t_blk} + j) * 128 + lane * 4);
        #pragma unroll
        for (int g = 0; g < {gqa_group}; g++) {{
          float sc = d_arr[g] * {scale:.12e}f;
          float mn = (sc > m_i[g]) ? sc : m_i[g];
          float ep = fast_expf(m_i[g] - mn);
          float ew = fast_expf(sc - mn);
          l_i[g] = l_i[g] * ep + ew;
          o0[g] = o0[g] * ep + ew * vbv.x;
          o1[g] = o1[g] * ep + ew * vbv.y;
          o2[g] = o2[g] * ep + ew * vbv.z;
          o3[g] = o3[g] * ep + ew * vbv.w;
          m_i[g] = mn;
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int g = 0; g < {gqa_group}; g++) {{
    int h = hkv * {gqa_group} + g;
    size_t idx = ((size_t)h * {t_blk} + t) * {n_splits} + sp;
    float4 ov = {{ o0[g], o1[g], o2[g], o3[g] }};
    *(float4*)(part_o + idx * 128 + lane * 4) = ov;
    if (lane == 0) {{
      part_m[idx] = m_i[g];
      part_l[idx] = l_i[g];
    }}
  }}
}}
"""

  store_c = (
    f"""  half* op = out + (size_t)t * {hq * 128} + (size_t)h * 128 + lane * 4;
  op[0] = (half)(ao0 * inv_l); op[1] = (half)(ao1 * inv_l);
  op[2] = (half)(ao2 * inv_l); op[3] = (half)(ao3 * inv_l);"""
    if out_f16 else
    f"""  float4 ov = {{ ao0 * inv_l, ao1 * inv_l, ao2 * inv_l, ao3 * inv_l }};
  *(float4*)(out + (size_t)t * {hq * 128} + (size_t)h * 128 + lane * 4) = ov;"""
  )

  comb_body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kcomb}(
    {out_t}* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l) {{
  int h    = (int)__builtin_amdgcn_workgroup_id_x();
  int t    = (int)__builtin_amdgcn_workgroup_id_y();
  int lane = (int)__builtin_amdgcn_workitem_id_x();
  size_t base = ((size_t)h * {t_blk} + t) * {n_splits};

  float m_max = -1e30f;
  float ms[{n_splits}], ls[{n_splits}];
  #pragma unroll
  for (int sp = 0; sp < {n_splits}; sp++) {{
    ms[sp] = part_m[base + sp];
    ls[sp] = part_l[base + sp];
    if (ls[sp] > 0.0f && ms[sp] > m_max) m_max = ms[sp];
  }}

  float l_tot = 0.0f;
  float ao0 = 0.0f, ao1 = 0.0f, ao2 = 0.0f, ao3 = 0.0f;
  #pragma unroll
  for (int sp = 0; sp < {n_splits}; sp++) {{
    if (ls[sp] > 0.0f) {{
      float w = fast_expf(ms[sp] - m_max);
      l_tot += ls[sp] * w;
      float4 pv = *(const float4*)(part_o + (base + sp) * 128 + lane * 4);
      ao0 += w * pv.x; ao1 += w * pv.y; ao2 += w * pv.z; ao3 += w * pv.w;
    }}
  }}
  float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
{store_c}
}}
"""
  return (
    (_HIP_PREAMBLE + part_body, (hkv, n_splits, t_groups), (wg_sz, 1, 1), kpart),
    (_HIP_PREAMBLE + comb_body, (hq, t_blk, 1), (32, 1, 1), kcomb),
  )


def rdna3_nemochonk_dflash_attn(
  q: Tensor,
  kb: Tensor,
  vb: Tensor,
  cache_k: Tensor,
  cache_v: Tensor,
  cache_pos: Tensor,
  q_pos: Tensor,
  *,
  eff_win: int,
  is_causal: bool = False,
  out_f16: bool = False,
) -> Tensor:
  """RDNA3 FlashAttention supporting ``hq=24, hkv=8`` (GQA 3), ``is_causal=False``, ``t_blk=1..16``."""
  _, hq, t_blk, hd = (int(d) for d in q.shape)
  hkv = int(kb.shape[1])
  kv_win = int(cache_k.shape[2])
  kv_kind = "f16" if cache_k.dtype == dtypes.float16 else ("bf16" if cache_k.dtype == dtypes.bfloat16 else "f32")
  qf = _ensure_contig(q, dtypes.float32).reshape(hq, t_blk, hd)
  kbf = _ensure_contig(kb, dtypes.float32).reshape(hkv, t_blk, hd)
  vbf = _ensure_contig(vb, dtypes.float32).reshape(hkv, t_blk, hd)
  ck_in = cache_k.bitcast(dtypes.uint16).reshape(hkv, kv_win, hd) if kv_kind == "bf16" else cache_k.reshape(hkv, kv_win, hd)
  cv_in = cache_v.bitcast(dtypes.uint16).reshape(hkv, kv_win, hd) if kv_kind == "bf16" else cache_v.reshape(hkv, kv_win, hd)
  cp_in = _ensure_contig(cache_pos, dtypes.int32).reshape(kv_win)
  qp_in = _ensure_contig(q_pos, dtypes.int32).reshape(t_blk)
  out_dt = dtypes.float16 if out_f16 else dtypes.float32
  gqa_group = hq // hkv
  if hd == 128 and 1 <= t_blk <= 16 and gqa_group in (1, 2, 3, 4, 8) and kv_win >= 256 and (kv_win % 16) == 0:
    n_splits = 16
    (p_src, p_gs, p_ls, p_kn), (c_src, c_gs, c_ls, c_kn) = _gen_nemochonk_dflash_attn_splitk(
      hq, hkv, t_blk, hd, kv_win, eff_win, is_causal, kv_kind, out_f16, n_splits=n_splits,
    )
    part_o, part_m, part_l = _launch_multi(
      [((hq, t_blk, n_splits, hd), dtypes.float32), ((hq, t_blk, n_splits), dtypes.float32), ((hq, t_blk, n_splits), dtypes.float32)],
      str(qf.device), p_kn, p_src, p_gs, p_ls, qf, kbf, vbf, ck_in, cv_in, cp_in, qp_in,
    )
    (out,) = _launch_multi(
      [((1, t_blk, hq * hd), out_dt)],
      str(qf.device), c_kn, c_src, c_gs, c_ls, part_o, part_m, part_l,
    )
    return out
  src, gs, ls, kn = _gen_nemochonk_dflash_attn(hq, hkv, t_blk, hd, kv_win, eff_win, is_causal, kv_kind, out_f16)
  (out,) = _launch_multi([((1, t_blk, hq * hd), out_dt)], str(qf.device), kn, src, gs, ls, qf, kbf, vbf, ck_in, cv_in, cp_in, qp_in)
  return out


@functools.cache
def _gen_nemochonk_conv_prep(T: int, hidden: int, group_size: int, kernel_size: int = 2):
  assert hidden % group_size == 0 and 1 <= T <= 16 and kernel_size >= 1
  num_g = hidden // group_size
  gs_shift = group_size.bit_length() - 1
  assert (1 << gs_shift) == group_size
  wg_sz = T * group_size  # 16 * 16 = 256 threads!
  kname = f"rdna3_nc_df_convprep_t{T}_h{hidden}_g{group_size}_k{kernel_size}"
  tap_lines = [
    f"  float y = (base0[0 * {hidden} + h] + cp[g]) * (float)x[(size_t)t * {hidden} + h];"
  ]
  for tap in range(1, kernel_size):
    tap_lines.append(
      f"  if (t >= {tap}) y += (base0[{tap} * {hidden} + h] + cp[{tap * num_g} + g]) * (float)x[(size_t)(t - {tap}) * {hidden} + h];"
    )
  taps_code = "\n".join(tap_lines)
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size({wg_sz}, {wg_sz}))) {kname}(
    half* __restrict__ out,
    const half* __restrict__ x,
    const float* __restrict__ coeffs,
    const float* __restrict__ base0) {{
  int g   = (int)__ockl_get_group_id(0);
  int tid = (int)__ockl_get_local_id(0);
  int t   = tid >> {gs_shift};
  int gs  = tid & {group_size - 1};
  int h   = g * {group_size} + gs;
  const float* cp = coeffs + (size_t)t * {2 * kernel_size * num_g};
{taps_code}
  out[(size_t)t * {hidden} + h] = (half)y;
}}
"""
  return _HIP_PREAMBLE + body, (num_g, 1, 1), (wg_sz, 1, 1), kname


@functools.cache
def _gen_nemochonk_conv_res_rmsnorm(
  T: int, hidden: int, group_size: int, kernel_size: int, eps: float, out_f16: bool, drop_first: bool = False
):
  assert hidden % 512 == 0 and hidden % group_size == 0 and 1 <= T <= 16 and kernel_size >= 1
  n_v4 = hidden // 512
  num_g = hidden // group_size
  inv_h = 1.0 / float(hidden)
  n_out_t = (T - 1) if drop_first else T
  t_expr = "out_t + 1" if drop_first else "out_t"
  kname = f"rdna3_nc_df_convres_t{T}_h{hidden}_g{group_size}_k{kernel_size}_{'f16' if out_f16 else 'f32'}{'_df' if drop_first else ''}"
  x_next_param = "" if drop_first else "float* __restrict__ x_next,"
  x_next_store = "" if drop_first else f"*((float4*)(x_next + (size_t)t * {hidden} + h)) = xn;"
  h_ptr_t = "half*" if out_f16 else "float*"
  h_store = (
    f"""half* hp = h_next + (size_t)out_t * {hidden} + h;
    hp[0] = (half)(vals[k].x * rstd * nw.x);
    hp[1] = (half)(vals[k].y * rstd * nw.y);
    hp[2] = (half)(vals[k].z * rstd * nw.z);
    hp[3] = (half)(vals[k].w * rstd * nw.w);"""
    if out_f16 else
    f"""*((float4*)(h_next + (size_t)out_t * {hidden} + h)) = (float4){{
      vals[k].x * rstd * nw.x, vals[k].y * rstd * nw.y, vals[k].z * rstd * nw.z, vals[k].w * rstd * nw.w}};"""
  )
  tap_acc = []
  for tap in range(1, kernel_size):
    tap_acc.append(f"""      if (t >= {tap}) {{
        float dc{tap} = cp[{tap * num_g} + g];
        float4 b{tap} = *((const float4*)(base1 + {tap * hidden} + h));
        float4 s{tap} = *((const float4*)(sub_out + (size_t)(t - {tap}) * {hidden} + h));
        xn.x += (b{tap}.x + dc{tap}) * s{tap}.x;
        xn.y += (b{tap}.y + dc{tap}) * s{tap}.y;
        xn.z += (b{tap}.z + dc{tap}) * s{tap}.z;
        xn.w += (b{tap}.w + dc{tap}) * s{tap}.w;
      }}""")
  extra_taps = "\n".join(tap_acc)
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    {x_next_param}
    {h_ptr_t} __restrict__ h_next,
    const float* __restrict__ x_res,
    const float* __restrict__ sub_out,
    const float* __restrict__ coeffs,
    const float* __restrict__ base1,
    const float* __restrict__ norm_w) {{
  int out_t = (int)__ockl_get_group_id(0);
  int t     = {t_expr};
  int tid   = (int)__ockl_get_local_id(0);
  int wave  = tid >> 5;
  int lane  = tid & 31;
  const float* cp = coeffs + (size_t)t * {2 * kernel_size * num_g} + {kernel_size * num_g};
  float4 vals[{n_v4}];
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < {n_v4}; k++) {{
    int h = tid * 4 + k * 512;
    int g = h / {group_size};
    float dc0 = cp[g];
    float4 b0 = *((const float4*)(base1 + h));
    float4 s0 = *((const float4*)(sub_out + (size_t)t * {hidden} + h));
    float4 xr = *((const float4*)(x_res + (size_t)t * {hidden} + h));
    float4 xn;
    xn.x = xr.x + (b0.x + dc0) * s0.x;
    xn.y = xr.y + (b0.y + dc0) * s0.y;
    xn.z = xr.z + (b0.z + dc0) * s0.z;
    xn.w = xr.w + (b0.w + dc0) * s0.w;
{extra_taps}
    vals[k] = xn;
    {x_next_store}
    ss += xn.x * xn.x + xn.y * xn.y + xn.z * xn.z + xn.w * xn.w;
  }}
  float wsum = wave32_sum(ss);
  SHARED_MEM float sw[4];
  if (lane == 0) sw[wave] = wsum;
  WG_BARRIER();
  float tot = sw[0] + sw[1] + sw[2] + sw[3];
  float rstd = __builtin_amdgcn_rsqf(tot * {inv_h:.12e}f + {eps:.10e}f);
  #pragma unroll
  for (int k = 0; k < {n_v4}; k++) {{
    int h = tid * 4 + k * 512;
    float4 nw = *((const float4*)(norm_w + h));
    {h_store}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_out_t, 1, 1), (128, 1, 1), kname


def rdna3_nemochonk_conv_res_rmsnorm(
  x_res: Tensor,
  sub_out: Tensor,
  coeffs: Tensor,
  base1: Tensor,
  norm_w: Tensor,
  *,
  group_size: int = 16,
  kernel_size: int = 2,
  eps: float = 1e-6,
  out_f16: bool = True,
  drop_first: bool = False,
) -> tuple[Tensor, Tensor]:
  if kernel_size == 2 and _df_rdna3_conv_res_rmsnorm is not None:
    return _df_rdna3_conv_res_rmsnorm(
      x_res, sub_out, coeffs, base1, norm_w,
      group_size=group_size, eps=eps, out_f16=out_f16, drop_first=drop_first,
    )
  B, T, H = (int(s) for s in x_res.shape)
  assert B == 1
  xr = _ensure_contig(x_res, dtypes.float32).reshape(T, H)
  so = _ensure_contig(sub_out, dtypes.float32).reshape(T, H)
  cf = _ensure_contig(coeffs, dtypes.float32).reshape(T, -1)
  b1 = _ensure_contig(base1, dtypes.float32).reshape(-1)
  nw = _ensure_contig(norm_w, dtypes.float32).reshape(H)
  src, g, l, kn = _gen_nemochonk_conv_res_rmsnorm(T, H, group_size, kernel_size, float(eps), out_f16, drop_first=drop_first)
  h_dt = dtypes.float16 if out_f16 else dtypes.float32
  if drop_first:
    (h_next,) = _launch_multi([((1, T - 1, H), h_dt)], str(xr.device), kn, src, g, l, xr, so, cf, b1, nw)
    return x_res, h_next
  x_next, h_next = _launch_multi([((1, T, H), dtypes.float32), ((1, T, H), h_dt)], str(xr.device), kn, src, g, l, xr, so, cf, b1, nw)
  return x_next, h_next


def _gen_greedy_conf_selector(K: int, top_k: int = 16, rank: int = 256):
  """1-WG RDNA3 greedy argmax + T=1.0 softmax confidence selector -> packed `[K + 2*K*top_k]` i32."""
  assert rank == 256 and 1 <= top_k <= 32 and 1 <= K <= 15
  kname = f"rdna3_nc_df_sel_gconf_K{K}_tk{top_k}_r{rank}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    int* __restrict__ out_packed,
    const float* __restrict__ h_proj,
    const int* __restrict__ cand_ids,
    const float* __restrict__ unary_vals,
    const unsigned short* __restrict__ pred_cb,
    const unsigned short* __restrict__ succ_cb,
    const int* __restrict__ anchor_ptr) {{
  SHARED_MEM float sh_sc[{top_k}];
  int lane = (int)__ockl_get_local_id(0);
  int pred_tok = WAVE_UNIFORM(anchor_ptr[0]);
  const int n_c = {K * top_k};
  for (int e = 0; e < {K}; e++) {{
    const unsigned short* prow = pred_cb + (size_t)pred_tok * {rank};
    const float* hrow = h_proj + (size_t)e * {rank};
    float ctx[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      int d = lane + i * 32;
      float pv = __builtin_bit_cast(float, ((unsigned int)prow[d]) << 16u);
      ctx[i] = pv * hrow[d];
    }}
    float mx = -1e30f;
    int best_c = 0;
    #pragma unroll
    for (int c = 0; c < {top_k}; c++) {{
      int cid = WAVE_UNIFORM(cand_ids[e * {top_k} + c]);
      const unsigned short* srow = succ_cb + (size_t)cid * {rank};
      float dot = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        int d = lane + i * 32;
        float sv = __builtin_bit_cast(float, ((unsigned int)srow[d]) << 16u);
        dot += ctx[i] * sv;
      }}
      float sc = unary_vals[e * {top_k} + c] + wave32_sum(dot);
      if (lane == 0) sh_sc[c] = sc;
      if (sc > mx) {{ mx = sc; best_c = c; }}
    }}
    __builtin_amdgcn_s_barrier();
    float ev = (lane < {top_k}) ? fast_expf(sh_sc[lane] - mx) : 0.0f;
    float z = wave32_sum(ev);
    float inv_z = (z > 0.0f) ? (1.0f / z) : (1.0f / {float(top_k):.1f}f);
    int best_tok = WAVE_UNIFORM(cand_ids[e * {top_k} + best_c]);
    if (lane == 0) {{
      out_packed[e] = best_tok;
    }}
    if (lane < {top_k}) {{
      out_packed[{K} + e * {top_k} + lane] = cand_ids[e * {top_k} + lane];
      float qv = ev * inv_z;
      out_packed[{K} + n_c + e * {top_k} + lane] = __builtin_bit_cast(int, qv);
    }}
    __builtin_amdgcn_s_barrier();
    pred_tok = best_tok;
  }}
}}
"""
  return _HIP_PREAMBLE + body, (1, 1, 1), (32, 1, 1), kname


def _rdna3_greedy_conf_selector(
  h_proj: Tensor, cand_ids: Tensor, unary_vals: Tensor, pred_cb: Tensor, succ_cb: Tensor, anchor_t: Tensor
) -> Tensor:
  K, top_k = int(cand_ids.shape[0]), int(cand_ids.shape[1])
  rank = int(h_proj.shape[1])
  dev = str(h_proj.device)
  hp = _ensure_contig(h_proj, dtypes.float32).reshape(K, rank)
  ci = _ensure_contig(cand_ids, dtypes.int32).reshape(K, top_k)
  uv = _ensure_contig(unary_vals, dtypes.float32).reshape(K, top_k)
  pcb = pred_cb.reshape(-1) if pred_cb.dtype == dtypes.uint16 else pred_cb.bitcast(dtypes.uint16).reshape(-1)
  scb = succ_cb.reshape(-1) if succ_cb.dtype == dtypes.uint16 else succ_cb.bitcast(dtypes.uint16).reshape(-1)
  anc = _ensure_contig(anchor_t, dtypes.int32).reshape(1)
  src, gsize, lsize, kname = _gen_greedy_conf_selector(K, top_k, rank)
  (packed,) = _launch_multi([((K + 2 * K * top_k,), dtypes.int32)], dev, kname, src, gsize, lsize, hp, ci, uv, pcb, scb, anc)
  return packed


@functools.cache
def _gen_nemochonk_tree_selector(
  T_tree: int, K: int, top_k: int, rank: int, max_branch: int, greedy: bool, cb_i8: bool = False,
  unary_scales: tuple[float, ...] = (), trans_scales: tuple[float, ...] = (),
):
  """1-WG RDNA3 Heavy-Light DFS DDTree selector supporting ``top_k <= 32``, ``greedy=True/False``, 8-way PCIe MLP, optional int8 codebooks, and optional UBTree per-depth scales!"""
  assert 2 <= T_tree <= 16 and 1 <= K <= 15 and 1 <= top_k <= 32 and rank == 256 and 1 <= max_branch <= 8
  max_pq = 2 * T_tree + 4
  out_i32 = ddtree_packed_i32_len(T_tree, K, top_k)
  has_ub = (len(unary_scales) >= K and len(trans_scales) >= K)
  ub_tag = ""
  if has_ub:
    import hashlib
    ub_h = hashlib.md5((repr(unary_scales[:K]) + repr(trans_scales[:K])).encode()).hexdigest()[:8]
    ub_tag = f"_ub{ub_h}"
  kname = f"rdna3_nc_treesel_t{T_tree}_k{K}_tk{top_k}_r{rank}_b{max_branch}_{'g' if greedy else 's'}{'_i8' if cb_i8 else ''}{ub_tag}"
  if T_tree <= 4:
    ab, aspan, ddisc, rhos = 0.36, 0.60, 0.04, (1.0, 0.45, 0.28, 0.20, 0.15, 0.12)
  else:
    ab, aspan, ddisc, rhos = 0.58, 0.38, 0.02, (1.0, 0.40, 0.25, 0.18, 0.14, 0.11)

  if cb_i8:
    pv_load = f"float pv = (float)pred_cb[(size_t)ptok * {rank} + tid] * WAVE_UNIFORM_F(pred_sc[ptok]);"
    def sv_expr(cid_v: str, sc_v: str) -> str:
      return f"((float)succ_cb[(size_t){cid_v} * {rank} + tid] * {sc_v})"
  else:
    pv_load = f"float pv = bf16_to_f32(pred_cb[(size_t)ptok * {rank} + tid]);"
    def sv_expr(cid_v: str, _sc_v: str) -> str:
      return f"bf16_to_f32(succ_cb[(size_t){cid_v} * {rank} + tid])"

  if top_k % 8 == 0:
    sc_loads = "\n".join(
      f"        float sc{j} = WAVE_UNIFORM_F(succ_sc[cid{j}]);" for j in range(8)
    ) if cb_i8 else ""
    cid_loads = "\n".join(f"        int cid{j} = WAVE_UNIFORM(cand_ids[edep * {top_k} + c + {j}]);" for j in range(8))
    dot_loads = "\n".join(f"        float d{j} = ctx * {sv_expr(f'cid{j}', f'sc{j}')};" for j in range(8))
    wsum_stores = "\n".join(f"          s_wsum[c + {j}][wave] = d{j};" for j in range(8))
    cand_loop = f"""      #pragma unroll
      for (int c = 0; c < {top_k}; c += 8) {{
{cid_loads}
{sc_loads}
{dot_loads}
        wave32_sum4(d0, d1, d2, d3);
        wave32_sum4(d4, d5, d6, d7);
        if (lane == 0) {{
{wsum_stores}
        }}
      }}"""
  elif top_k % 4 == 0:
    sc_loads = "\n".join(
      f"        float sc{j} = WAVE_UNIFORM_F(succ_sc[cid{j}]);" for j in range(4)
    ) if cb_i8 else ""
    cid_loads = "\n".join(f"        int cid{j} = WAVE_UNIFORM(cand_ids[edep * {top_k} + c + {j}]);" for j in range(4))
    dot_loads = "\n".join(f"        float d{j} = ctx * {sv_expr(f'cid{j}', f'sc{j}')};" for j in range(4))
    wsum_stores = "\n".join(f"          s_wsum[c + {j}][wave] = d{j};" for j in range(4))
    cand_loop = f"""      #pragma unroll
      for (int c = 0; c < {top_k}; c += 4) {{
{cid_loads}
{sc_loads}
{dot_loads}
        wave32_sum4(d0, d1, d2, d3);
        if (lane == 0) {{
{wsum_stores}
        }}
      }}"""
  else:
    sc_l = "        float sc0 = WAVE_UNIFORM_F(succ_sc[cid]);" if cb_i8 else ""
    cand_loop = f"""      #pragma unroll
      for (int c = 0; c < {top_k}; c++) {{
        int cid = WAVE_UNIFORM(cand_ids[edep * {top_k} + c]);
{sc_l}
        float wsum = wave32_sum(ctx * {sv_expr('cid', 'sc0')});
        if (lane == 0) s_wsum[c][wave] = wsum;
      }}"""

  eval_bilinear = f"""
    if (WAVE_UNIFORM(s_eval_dst) >= 0) {{
      int edst = WAVE_UNIFORM(s_eval_dst);
      int ptok = WAVE_UNIFORM(s_eval_tok);
      int edep = WAVE_UNIFORM(s_eval_dep);
      {pv_load}
      float ctx = pv * h_proj[edep * {rank} + tid];
{cand_loop}
      WG_BARRIER();
      if (tid < {top_k}) {{
        float dot = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                  + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
        {("const float u_sc[" + str(K) + "] = {" + ", ".join(f"{x:.7f}f" for x in unary_scales[:K]) + "};\n        const float t_sc[" + str(K) + "] = {" + ", ".join(f"{x:.7f}f" for x in trans_scales[:K]) + "};\n        s_scores[tid] = unary_vals[edep * " + str(top_k) + " + tid] * u_sc[edep] + dot * t_sc[edep];") if has_ub else ("s_scores[tid] = unary_vals[edep * " + str(top_k) + " + tid] + dot;")}
      }}
      WG_BARRIER();
      if (tid == 0) {{
        float mx = s_scores[0];
        #pragma unroll
        for (int c = 1; c < {top_k}; c++) {{
          if (s_scores[c] > mx) mx = s_scores[c];
        }}
        float t_eff = temp_t[0];
        if (t_eff < 1e-5f) t_eff = 1e-5f;
        float inv_t = 1.0f / t_eff;
        float z = 0.0f;
        #pragma unroll
        for (int c = 0; c < {top_k}; c++) {{
          float ev = fast_expf((s_scores[c] - mx) * inv_t);
          s_scores[c] = ev;
          z += ev;
        }}
        float inv_z = (z > 0.0f) ? (1.0f / z) : (1.0f / {float(top_k):.1f}f);
        #pragma unroll
        for (int c = 0; c < {top_k}; c++) {{
          s_q[edst][c] = s_scores[c] * inv_z;
        }}
      }}
      WG_BARRIER();
    }}"""

  if greedy:
    pick_code = f"""      unsigned int ex_mask = s_excl[best_u];
      int c_pick = 0;
      float best_q = -1.0f;
      #pragma unroll
      for (int c = 0; c < {top_k}; c++) {{
        if (((ex_mask >> c) & 1u) == 0u && s_q[best_u][c] > best_q) {{
          best_q = s_q[best_u][c];
          c_pick = c;
        }}
      }}"""
  else:
    pick_code = f"""      unsigned int ex_mask = s_excl[best_u];
      float z_rem = 0.0f;
      int last_avail = -1;
      #pragma unroll
      for (int c = 0; c < {top_k}; c++) {{
        if (((ex_mask >> c) & 1u) == 0u) {{
          z_rem += s_q[best_u][c];
          last_avail = c;
        }}
      }}
      int c_pick = last_avail;
      if (z_rem > 0.0f) {{
        float u_draw = rng_u[v - 1] * z_rem;
        float cdf = 0.0f;
        #pragma unroll
        for (int c = 0; c < {top_k}; c++) {{
          if (((ex_mask >> c) & 1u) == 0u) {{
            cdf += s_q[best_u][c];
            if (u_draw < cdf) {{ c_pick = c; break; }}
          }}
        }}
      }}"""

  if greedy:
    init_pq_code = f"""  if (tid == 0) {{
    float pmax0 = s_q[0][0];
    for (int c = 1; c < {top_k}; c++) {{ if (s_q[0][c] > pmax0) pmax0 = s_q[0][c]; }}
    s_alpha0[0] = pmax0; s_pq_par[0] = 0; s_pq_rank[0] = 0; s_pq_prio[0] = pmax0; s_pq_acc[0] = pmax0; s_pq_n = 1;
  }}"""
    commit_and_push_code = f"""      int dep_u = s_dep[best_u];
      int tok_v = cand_ids[dep_u * {top_k} + c_pick];
      float q_pick = s_q[best_u][c_pick];
      s_tok[v] = tok_v; s_par[v] = best_u; s_dep[v] = dep_u + 1; s_rank[v] = best_r;
      s_reach[v] = s_reach[best_u] * q_pick;
      s_rem_rej[v] = 1.0f; s_alpha0[v] = 0.0f;
      s_excl[v] = 0u; s_has_child[best_u] = 1;
      ex_mask |= (1u << (unsigned int)c_pick);
      s_excl[best_u] = ex_mask;

      if (best_r + 1 < {max_branch} && s_pq_n < {max_pq}) {{
        float q_next = -1.0f;
        for (int c = 0; c < {top_k}; c++) {{
          if (((ex_mask >> c) & 1u) == 0u && s_q[best_u][c] > q_next) q_next = s_q[best_u][c];
        }}
        if (q_next >= 0.0f) {{
          int idx = s_pq_n++;
          s_pq_par[idx] = best_u; s_pq_rank[idx] = best_r + 1;
          s_pq_prio[idx] = s_reach[best_u] * q_next;
          s_pq_acc[idx] = q_next;
        }}
      }}"""
    child_push_code = f"""    if (tid == 0 && s_eval_dst >= 0 && s_pq_n < {max_pq}) {{
      int dst = s_eval_dst;
      float pmax_v = s_q[dst][0];
      for (int c = 1; c < {top_k}; c++) {{ if (s_q[dst][c] > pmax_v) pmax_v = s_q[dst][c]; }}
      s_alpha0[dst] = pmax_v;
      int idx = s_pq_n++;
      s_pq_par[idx] = dst; s_pq_rank[idx] = 0; s_pq_prio[idx] = s_reach[dst] * pmax_v; s_pq_acc[idx] = pmax_v;
    }}"""
  else:
    init_pq_code = f"""  if (tid == 0) {{
    float pmax0 = s_q[0][0];
    for (int c = 1; c < {top_k}; c++) {{ if (s_q[0][c] > pmax0) pmax0 = s_q[0][c]; }}
    float a0 = {ab:.2f}f + {aspan:.2f}f * pmax0;
    if (a0 < 0.15f) a0 = 0.15f;
    if (a0 > 0.96f) a0 = 0.96f;
    s_alpha0[0] = a0; s_pq_par[0] = 0; s_pq_rank[0] = 0; s_pq_prio[0] = a0; s_pq_acc[0] = a0; s_pq_n = 1;
  }}"""
    commit_and_push_code = f"""      int dep_u = s_dep[best_u];
      int tok_v = cand_ids[dep_u * {top_k} + c_pick];
      s_tok[v] = tok_v; s_par[v] = best_u; s_dep[v] = dep_u + 1; s_rank[v] = best_r;
      s_reach[v] = s_reach[best_u] * s_rem_rej[best_u] * best_acc;
      s_rem_rej[v] = 1.0f; s_alpha0[v] = 0.0f;
      float rr_new = s_rem_rej[best_u] * (1.0f - best_acc);
      s_rem_rej[best_u] = (rr_new > 0.0f) ? rr_new : 0.0f;
      s_excl[v] = 0u; s_has_child[best_u] = 1;
      ex_mask |= (1u << (unsigned int)c_pick);
      s_excl[best_u] = ex_mask;

      if (best_r + 1 < {max_branch} && s_pq_n < {max_pq}) {{
        float z_next = 0.0f; int n_avail = 0;
        for (int c = 0; c < {top_k}; c++) {{
          if (((ex_mask >> c) & 1u) == 0u) {{ z_next += s_q[best_u][c]; n_avail++; }}
        }}
        if (n_avail > 0) {{
          int nr = best_r + 1;
          float rho = (nr == 1) ? {rhos[1]:.2f}f : ((nr == 2) ? {rhos[2]:.2f}f : ((nr == 3) ? {rhos[3]:.2f}f : ((nr == 4) ? {rhos[4]:.2f}f : {rhos[5]:.2f}f)));
          float z_scale = (4.0f * z_next < 1.0f) ? (4.0f * z_next) : 1.0f;
          float a_sib = s_alpha0[best_u] * rho * z_scale;
          float prio_sib = (z_next > 1e-12f) ? (s_reach[best_u] * s_rem_rej[best_u] * a_sib) : (1e-30f / (float)(best_u * 16 + nr));
          int idx = s_pq_n++;
          s_pq_par[idx] = best_u; s_pq_rank[idx] = nr; s_pq_prio[idx] = prio_sib;
          s_pq_acc[idx] = (z_next > 1e-12f) ? a_sib : 0.0f;
        }}
      }}"""
    child_push_code = f"""    if (tid == 0 && s_eval_dst >= 0 && s_pq_n < {max_pq}) {{
      int dst = s_eval_dst;
      float pmax_v = s_q[dst][0];
      for (int c = 1; c < {top_k}; c++) {{ if (s_q[dst][c] > pmax_v) pmax_v = s_q[dst][c]; }}
      float av = ({ab:.2f}f + {aspan:.2f}f * pmax_v) * (1.0f - {ddisc:.2f}f * (float)s_dep[dst]);
      if (av < 0.15f) av = 0.15f;
      if (av > 0.96f) av = 0.96f;
      s_alpha0[dst] = av;
      int idx = s_pq_n++;
      s_pq_par[idx] = dst; s_pq_rank[idx] = 0; s_pq_prio[idx] = s_reach[dst] * av; s_pq_acc[idx] = av;
    }}"""

  cb_params = (
    """    const signed char* __restrict__ pred_cb,
    const float* __restrict__ pred_sc,
    const signed char* __restrict__ succ_cb,
    const float* __restrict__ succ_sc,"""
    if cb_i8 else
    """    const unsigned short* __restrict__ pred_cb,
    const unsigned short* __restrict__ succ_cb,"""
  )
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    int* __restrict__ out_packed,
    const float* __restrict__ h_proj,
    const int* __restrict__ cand_ids,
    const float* __restrict__ unary_vals,
{cb_params}
    const int* __restrict__ anchor_t,
    const float* __restrict__ temp_t,
    const float* __restrict__ rng_u) {{
  SHARED_MEM float s_wsum[{top_k}][8];
  SHARED_MEM float s_scores[{top_k}];
  SHARED_MEM float s_q[{T_tree}][{top_k}];
  SHARED_MEM int   s_tok[{T_tree}];
  SHARED_MEM int   s_par[{T_tree}];
  SHARED_MEM int   s_dep[{T_tree}];
  SHARED_MEM int   s_rank[{T_tree}];
  SHARED_MEM float s_reach[{T_tree}];
  SHARED_MEM float s_rem_rej[{T_tree}];
  SHARED_MEM float s_alpha0[{T_tree}];
  SHARED_MEM unsigned int s_excl[{T_tree}];
  SHARED_MEM int   s_has_child[{T_tree}];
  SHARED_MEM int   s_pq_par[{max_pq}];
  SHARED_MEM int   s_pq_rank[{max_pq}];
  SHARED_MEM float s_pq_prio[{max_pq}];
  SHARED_MEM float s_pq_acc[{max_pq}];
  SHARED_MEM int   s_pq_n;
  SHARED_MEM int   s_eval_dst;
  SHARED_MEM int   s_eval_tok;
  SHARED_MEM int   s_eval_dep;
  SHARED_MEM int   s_old_of_new[{T_tree}];
  SHARED_MEM int   s_sub[{T_tree}];
  SHARED_MEM int   s_ch_list[{T_tree}][{max_branch}];
  SHARED_MEM int   s_ch_cnt[{T_tree}];
  SHARED_MEM int   s_dfs_st[{T_tree}];
  SHARED_MEM int   s_new_of_old[{T_tree}];
  SHARED_MEM int   s_anc_mask[{T_tree}];

  int tid  = (int)__ockl_get_local_id(0);
  int lane = tid & 31;
  int wave = tid >> 5;

  for (int idx = tid; idx < {T_tree * top_k}; idx += 256) {{
    s_q[idx / {top_k}][idx % {top_k}] = 0.0f;
  }}
  if (tid == 0) {{
    int anc = anchor_t[0];
    s_tok[0] = anc; s_par[0] = -1; s_dep[0] = 0; s_rank[0] = -1;
    s_reach[0] = 1.0f; s_rem_rej[0] = 1.0f; s_alpha0[0] = 0.0f; s_excl[0] = 0u;
    for (int i = 0; i < {T_tree}; i++) s_has_child[i] = 0;
    s_pq_n = 0; s_eval_dst = 0; s_eval_tok = anc; s_eval_dep = 0;
  }}
  WG_BARRIER();
  {eval_bilinear}
{init_pq_code}
  WG_BARRIER();

  #pragma nounroll
  for (int v = 1; v < {T_tree}; v++) {{
    if (tid == 0) {{
      int best_i = 0;
      float best_p = s_pq_prio[0];
      int best_u = s_pq_par[0];
      int best_r = s_pq_rank[0];
      float best_acc = s_pq_acc[0];
      for (int i = 1; i < s_pq_n; i++) {{
        float pi = s_pq_prio[i]; int ui = s_pq_par[i]; int ri = s_pq_rank[i];
        if (pi > best_p || (pi == best_p && (ui < best_u || (ui == best_u && ri < best_r)))) {{
          best_i = i; best_p = pi; best_u = ui; best_r = ri; best_acc = s_pq_acc[i];
        }}
      }}
      int last_i = s_pq_n - 1;
      s_pq_par[best_i] = s_pq_par[last_i]; s_pq_rank[best_i] = s_pq_rank[last_i];
      s_pq_prio[best_i] = s_pq_prio[last_i]; s_pq_acc[best_i] = s_pq_acc[last_i];
      s_pq_n = last_i;
{pick_code}
{commit_and_push_code}
      if (dep_u + 1 < {K} && v + 1 < {T_tree}) {{
        s_eval_dst = v; s_eval_tok = tok_v; s_eval_dep = dep_u + 1;
      }} else {{
        s_eval_dst = -1;
      }}
    }}
    WG_BARRIER();
    {eval_bilinear}
{child_push_code}
    WG_BARRIER();
  }}

  if (tid == 0) {{
    for (int i = 0; i < {T_tree}; i++) {{ s_sub[i] = 1; s_ch_cnt[i] = 0; }}
    for (int i = {T_tree - 1}; i >= 1; i--) s_sub[s_par[i]] += s_sub[i];
    for (int i = 1; i < {T_tree}; i++) {{ int p = s_par[i]; s_ch_list[p][s_ch_cnt[p]++] = i; }}
    for (int u = 0; u < {T_tree}; u++) {{
      int cnt = s_ch_cnt[u];
      for (int a = 1; a < cnt; a++) {{
        int key = s_ch_list[u][a]; int b = a - 1;
        while (b >= 0 && (s_sub[s_ch_list[u][b]] > s_sub[key] ||
               (s_sub[s_ch_list[u][b]] == s_sub[key] && s_rank[s_ch_list[u][b]] > s_rank[key]))) {{
          s_ch_list[u][b + 1] = s_ch_list[u][b]; b--;
        }}
        s_ch_list[u][b + 1] = key;
      }}
    }}
    int sp = 0; s_dfs_st[sp++] = 0; int out_n = 0;
    while (sp > 0) {{
      int u = s_dfs_st[--sp];
      int nid = out_n++;
      s_old_of_new[nid] = u; s_new_of_old[u] = nid;
      int np = (u == 0) ? -1 : s_new_of_old[s_par[u]];
      int am = (1 << nid) | ((np >= 0) ? s_anc_mask[np] : 0);
      s_anc_mask[nid] = am;
      out_packed[0 * {T_tree} + nid] = s_tok[u];
      out_packed[1 * {T_tree} + nid] = np;
      out_packed[2 * {T_tree} + nid] = s_dep[u];
      out_packed[3 * {T_tree} + nid] = s_rank[u];
      out_packed[4 * {T_tree} + nid] = am;
      for (int k = s_ch_cnt[u] - 1; k >= 0; k--) s_dfs_st[sp++] = s_ch_list[u][k];
    }}
  }}
  WG_BARRIER();
  for (int idx = tid; idx < {K * top_k}; idx += 256) {{
    out_packed[{5 * T_tree} + idx] = cand_ids[idx];
  }}
  for (int idx = tid; idx < {T_tree * top_k}; idx += 256) {{
    int ni = idx / {top_k}; int c = idx % {top_k}; int oi = s_old_of_new[ni];
    float qv = (s_has_child[oi] != 0) ? s_q[oi][c] : 0.0f;
    out_packed[{5 * T_tree + K * top_k} + idx] = __builtin_bit_cast(int, qv);
  }}
}}
"""
  return _HIP_PREAMBLE + body, (1, 1, 1), (256, 1, 1), kname, out_i32


def _rdna3_nemochonk_tree_selector(
  h_proj: Tensor, cand_ids: Tensor, unary_vals: Tensor, pred_cb: Tensor, succ_cb: Tensor,
  anchor_t: Tensor, temp_t: Tensor, rng_u: Tensor, *, T_tree: int = 8, max_branch: int = 4, greedy: bool = False,
  pred_sc: Tensor | None = None, succ_sc: Tensor | None = None,
  unary_scales: tuple[float, ...] = (), trans_scales: tuple[float, ...] = (),
) -> Tensor:
  K, top_k = int(cand_ids.shape[0]), int(cand_ids.shape[1])
  rank = int(h_proj.shape[1])
  dev = str(h_proj.device)
  hp = _ensure_contig(h_proj, dtypes.float32).reshape(K, rank)
  ci = _ensure_contig(cand_ids, dtypes.int32).reshape(K, top_k)
  uv = _ensure_contig(unary_vals, dtypes.float32).reshape(K, top_k)
  anc = _ensure_contig(anchor_t, dtypes.int32).reshape(1)
  tt = _ensure_contig(temp_t, dtypes.float32).reshape(1)
  ru = _ensure_contig(rng_u, dtypes.float32).reshape(T_tree - 1)
  cb_i8 = (pred_sc is not None and succ_sc is not None)
  src, gsize, lsize, kname, out_i32 = _gen_nemochonk_tree_selector(
    T_tree, K, top_k, rank, max_branch, greedy, cb_i8=cb_i8,
    unary_scales=unary_scales, trans_scales=trans_scales,
  )
  if cb_i8:
    assert pred_sc is not None and succ_sc is not None
    pcb = pred_cb.reshape(-1)
    scb = succ_cb.reshape(-1)
    psc = pred_sc.reshape(-1)
    ssc = succ_sc.reshape(-1)
    (packed,) = _launch_multi([((out_i32,), dtypes.int32)], dev, kname, src, gsize, lsize, hp, ci, uv, pcb, psc, scb, ssc, anc, tt, ru)
    return packed
  pcb = pred_cb.reshape(-1) if pred_cb.dtype == dtypes.uint16 else pred_cb.bitcast(dtypes.uint16).reshape(-1)
  scb = succ_cb.reshape(-1) if succ_cb.dtype == dtypes.uint16 else succ_cb.bitcast(dtypes.uint16).reshape(-1)
  (packed,) = _launch_multi([((out_i32,), dtypes.int32)], dev, kname, src, gsize, lsize, hp, ci, uv, pcb, scb, anc, tt, ru)
  return packed


def rdna3_nemochonk_conv_prep(
  x_f16: Tensor, coeffs_f32: Tensor, base0_f32: Tensor, group_size: int = 16, kernel_size: int = 2
) -> Tensor:
  B, T, H = (int(s) for s in x_f16.shape)
  assert B == 1
  xh = _ensure_contig(x_f16, dtypes.float16).reshape(T, H)
  cf = _ensure_contig(coeffs_f32, dtypes.float32).reshape(T, -1)
  b0 = _ensure_contig(base0_f32, dtypes.float32).reshape(-1)
  src, g, l, kn = _gen_nemochonk_conv_prep(T, H, group_size, kernel_size)
  (out,) = _launch_multi([((1, T, H), dtypes.float16)], str(xh.device), kn, src, g, l, xh, cf, b0)
  return out


@functools.cache
def _gen_nemochonk_rope_cs(T: int, half_d: int):
  assert half_d == 64 and 1 <= T <= 16
  kname = f"rdna3_nc_df_ropecs_t{T}_hd{half_d}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(64, 64))) {kname}(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    const int* __restrict__ pos_arr,
    const float* __restrict__ inv_freq) {{
  int tid = (int)__ockl_get_local_id(0);
  double freq = (double)inv_freq[tid];
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    double ang = (double)pos_arr[t] * freq;
    double qf = ang * 0.63661977236758134308;
    long long q = (long long)(qf + (qf >= 0.0 ? 0.5 : -0.5));
    double r = ang - (double)q * 1.57079632679489661923;
    double r2 = r * r;
    double s = r * (1.0 + r2 * (-0.16666666666666666 + r2 * (0.008333333333333333 + r2 * (-0.0001984126984126984 + r2 * 2.7557319223985893e-6))));
    double c = 1.0 + r2 * (-0.5 + r2 * (0.041666666666666664 + r2 * (-0.001388888888888889 + r2 * 2.48015873015873e-5)));
    int quad = (int)(q & 3LL);
    double cv = (quad == 0) ? c : ((quad == 1) ? -s : ((quad == 2) ? -c : s));
    double sv = (quad == 0) ? s : ((quad == 1) ? c : ((quad == 2) ? -s : -c));
    cos_out[t * {half_d} + tid] = (float)cv;
    sin_out[t * {half_d} + tid] = (float)sv;
  }}
}}
"""
  return _HIP_PREAMBLE + body, (1, 1, 1), (64, 1, 1), kname


def rdna3_nemochonk_rope_cs(pos_i32: Tensor, inv_freq: Tensor) -> tuple[Tensor, Tensor]:
  T = int(pos_i32.shape[0])
  half_d = int(inv_freq.shape[0])
  assert 1 <= T <= 16 and half_d == 64
  iv = _ensure_contig(inv_freq, dtypes.float32).reshape(half_d)
  pi = _ensure_contig(pos_i32.to(iv.device) if pos_i32.device != iv.device else pos_i32, dtypes.int32).reshape(T)
  src, g, l, kn = _gen_nemochonk_rope_cs(T, half_d)
  cos, sin = _launch_multi([((1, 1, T, half_d), dtypes.float32), ((1, 1, T, half_d), dtypes.float32)], str(iv.device), kn, src, g, l, pi, iv)
  return cos, sin


@functools.cache
def _gen_nemochonk_q40_wmma_linear(out_f: int, in_f: int, T: int, waves: int = 4, split_k: int = 1):
  """Zero-b_lds tile-coalesced factor_d Q4_0 WMMA linear with optional Split-K for 1 <= T <= 16."""
  assert 1 <= T <= 16 and out_f % (waves * 16) == 0 and in_f % (128 * split_k) == 0 and waves in (4, 8)
  n_wg_x = out_f // (waves * 16)
  k_tiles = in_f // 16
  chunks_per_sp = (in_f // 128) // split_k
  n_j = (T + 1) // 2
  wg_sz = waves * 32
  kname = f"rdna3_nc_df_q40w_w{waves}_sk{split_k}_o{out_f}_i{in_f}_t{T}"
  store = (
    f"if (rr < {T}) out[(size_t)sp * {T * out_f}u + (size_t)rr * {out_f}u + col] = c_acc[j];"
    if split_k > 1 else
    f"if (rr < {T}) out[(size_t)rr * {out_f}u + col] = c_acc[j];"
  )
  # Cooperative load of a_lds[T][128]: waves=4 -> 128 threads -> 8 rows/pass (2 passes if T>8)
  if T <= (wg_sz // 16):
    load_a = f"""    if (ld_r < {T}) {{
      *(u4_a4*)(&a_lds[ld_r][ld_c]) = *(const u4_a4*)(x + (size_t)ld_r * {in_f}u + (ch0 + ch) * 128 + ld_c);
    }}"""
  else:
    r_step = wg_sz // 16
    load_a = f"""    for (int rr0 = ld_r; rr0 < {T}; rr0 += {r_step}) {{
      *(u4_a4*)(&a_lds[rr0][ld_c]) = *(const u4_a4*)(x + (size_t)rr0 * {in_f}u + (ch0 + ch) * 128 + ld_c);
    }}"""
  body = f"""
typedef _Float16 half2_v __attribute__((ext_vector_type(2)));
typedef _Float16 half16  __attribute__((ext_vector_type(16)));
typedef float    float8  __attribute__((ext_vector_type(8)));
typedef unsigned int u2_a4 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned int u4_a4 __attribute__((ext_vector_type(4), aligned(4)));
#define WMMA_F16_F32(A, B, C) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((A), (B), (C))

DEVICE_FN half16 unpack_q40_16_lin(u2_a4 q2) {{
  half2_v c1032 = {{(half)-1032.0f, (half)-1032.0f}};
  unsigned int v0 = q2.x, v1 = q2.y;
  half2_v p0 = __builtin_bit_cast(half2_v, (v0 & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p1 = __builtin_bit_cast(half2_v, ((v0 >>  4u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p2 = __builtin_bit_cast(half2_v, ((v0 >>  8u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p3 = __builtin_bit_cast(half2_v, ((v0 >> 12u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p4 = __builtin_bit_cast(half2_v, (v1 & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p5 = __builtin_bit_cast(half2_v, ((v1 >>  4u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p6 = __builtin_bit_cast(half2_v, ((v1 >>  8u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p7 = __builtin_bit_cast(half2_v, ((v1 >> 12u) & 0x000F000Fu) | 0x64006400u) + c1032;
  return (half16){{p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                   p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y}};
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size({wg_sz}, {wg_sz}))) {kname}(
    float* __restrict__ out,
    const u2_a4* __restrict__ W_q,
    const half* __restrict__ W_d,
    const half* __restrict__ x) {{
  SHARED_MEM half a_lds[{T}][136];
  int gidx0  = (int)__builtin_amdgcn_workgroup_id_x();
  int sp     = (int)__builtin_amdgcn_workgroup_id_y();
  int tid    = (int)__builtin_amdgcn_workitem_id_x();
  int lane   = tid & 31;
  int wave   = WAVE_UNIFORM(tid >> 5);
  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int a_row  = (lane16 < {T}) ? lane16 : 0;

  int n_tile = gidx0 * {waves} + wave;
  int col    = n_tile * 16 + lane16;
  int ch0    = sp * {chunks_per_sp};
  const u2_a4* qp = W_q + ((size_t)n_tile * {k_tiles}u + (size_t)ch0 * 8u) * 16u + lane16;
  const half*  dp = W_d + ((size_t)n_tile * {k_tiles // 2}u + (size_t)ch0 * 4u) * 16u + lane16;

  float8 c_acc = {{0,0,0,0,0,0,0,0}};
  int ld_r = tid >> 4;
  int ld_c = (tid & 15) * 8;

  #pragma nounroll
  for (int ch = 0; ch < {chunks_per_sp}; ch++) {{
    if (ch > 0) WG_BARRIER();
{load_a}
    WG_BARRIER();
    #pragma unroll
    for (int pair = 0; pair < 4; pair++) {{
      float d0 = (float)dp[0]; dp += 16;
      u2_a4 q0 = qp[0];
      u2_a4 q1 = qp[16];
      qp += 32;
      float8 sub = {{0,0,0,0,0,0,0,0}};
      sub = WMMA_F16_F32(*((const half16*)(&a_lds[a_row][pair * 32])), unpack_q40_16_lin(q0), sub);
      sub = WMMA_F16_F32(*((const half16*)(&a_lds[a_row][pair * 32 + 16])), unpack_q40_16_lin(q1), sub);
      #pragma unroll
      for (int jj = 0; jj < {n_j}; jj++) c_acc[jj] = __builtin_fmaf(sub[jj], d0, c_acc[jj]);
    }}
  }}
  #pragma unroll
  for (int j = 0; j < {n_j}; j++) {{
    int rr = j * 2 + half_w;
    {store}
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg_x, split_k, 1), (wg_sz, 1, 1), kname


@functools.cache
def _gen_nemochonk_sk_reduce(T: int, out_f: int, split_k: int):
  kname = f"rdna3_nc_df_skred_t{T}_o{out_f}_sk{split_k}"
  tot = T * out_f
  assert tot % 256 == 0
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out, const float* __restrict__ part) {{
  int i = (int)__builtin_amdgcn_workgroup_id_x() * 256 + (int)__builtin_amdgcn_workitem_id_x();
  float s = 0.0f;
  #pragma unroll
  for (int sp = 0; sp < {split_k}; sp++) s += part[(size_t)sp * {tot}u + i];
  out[i] = s;
}}
"""
  return _HIP_PREAMBLE + body, (tot // 256, 1, 1), (256, 1, 1), kname


def rdna3_nemochonk_q40_wmma_linear(x: Tensor, w_q: Tensor, w_d: Tensor, out_f: int, in_f: int) -> Tensor:
  orig_shape = x.shape
  T = int(x.numel()) // in_f
  xh = _ensure_contig(x, dtypes.float16).reshape(T, in_f)
  waves = 4
  if in_f >= 6144 and out_f <= 4096 and (in_f % 512) == 0 and ((T * out_f) % 256) == 0:
    sk = 4
  elif out_f <= 2048 and (in_f % 256) == 0 and ((T * out_f) % 256) == 0:
    sk = 2
  else:
    sk = 1
  src, gs, ls, kn = _gen_nemochonk_q40_wmma_linear(out_f, in_f, T, waves=waves, split_k=sk)
  if sk == 1:
    (out,) = _launch_multi([((T, out_f), dtypes.float32)], str(xh.device), kn, src, gs, ls, w_q, w_d, xh)
    return out.reshape(*orig_shape[:-1], out_f)
  (part,) = _launch_multi([((sk, T, out_f), dtypes.float32)], str(xh.device), kn, src, gs, ls, w_q, w_d, xh)
  rs, rg, rl, rk = _gen_nemochonk_sk_reduce(T, out_f, sk)
  (out,) = _launch_multi([((T, out_f), dtypes.float32)], str(xh.device), rk, rs, rg, rl, part)
  return out.reshape(*orig_shape[:-1], out_f)


def _quantize_to_q40_wmma_raw(w_f32: Tensor, dev: str) -> tuple[Tensor, Tensor]:
  """Quantize [N, K] FP32 -> tile-coalesced Q4_0 WMMA (w_q [N/16, K/16, 16, 2] u32, w_d [N/16, K/32, 16] f16)."""
  N, K = int(w_f32.shape[0]), int(w_f32.shape[1])
  assert N % 64 == 0 and K % 128 == 0, f"q40w requires N%64==0, K%128==0, got {(N, K)}"
  wb = w_f32.reshape(N, K // 32, 32)
  amax = wb.abs().max(-1, keepdim=True)
  d_f16 = (amax / 7.0).maximum(1e-12).squeeze(-1).cast(dtypes.float16)
  d_eff = d_f16.cast(dtypes.float32).unsqueeze(-1).maximum(1e-12)
  q = (wb / d_eff).round().clip(-8.0, 7.0).cast(dtypes.int32) + 8
  qt = q.reshape(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).cast(dtypes.uint32)
  v0 = (
    qt[..., 0] | (qt[..., 1] << 16)
    | (qt[..., 2] << 4) | (qt[..., 3] << 20)
    | (qt[..., 4] << 8) | (qt[..., 5] << 24)
    | (qt[..., 6] << 12) | (qt[..., 7] << 28)
  )
  v1 = (
    qt[..., 8] | (qt[..., 9] << 16)
    | (qt[..., 10] << 4) | (qt[..., 11] << 20)
    | (qt[..., 12] << 8) | (qt[..., 13] << 24)
    | (qt[..., 14] << 12) | (qt[..., 15] << 28)
  )
  w_q = Tensor.stack(v0, v1, dim=-1).contiguous().to(dev).realize()
  w_d = d_f16.reshape(N // 16, 16, K // 32).permute(0, 2, 1).contiguous().to(dev).realize()
  return w_q, w_d


@functools.cache
def _gen_nemochonk_q40_wmma_lmhead(T: int, V: int, in_f: int):
  """Zero-b_lds tile-coalesced factor_d IEEE-754 0x6400 Q4_0 WMMA lm_head (190+ GB/s on RDNA3, 0 cancellation!)."""
  assert 1 <= T <= 16 and V % 128 == 0 and in_f % 128 == 0
  n_wg_x = V // 128
  k_tiles = in_f // 16
  n_chunks = in_f // 128
  n_j = (T + 1) // 2
  kname = f"rdna3_nc_df_q40_wmma_fd_t{T}_v{V}_i{in_f}"
  body = f"""
typedef _Float16 half2_v __attribute__((ext_vector_type(2)));
typedef _Float16 half16  __attribute__((ext_vector_type(16)));
typedef float    float8  __attribute__((ext_vector_type(8)));
typedef unsigned int u2_a4 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned int u4_a4 __attribute__((ext_vector_type(4), aligned(4)));
#define WMMA_F16_F32(A, B, C) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((A), (B), (C))

DEVICE_FN half16 unpack_q40_16_raw(u2_a4 q2) {{
  half2_v c1032 = {{(half)-1032.0f, (half)-1032.0f}};
  unsigned int v0 = q2.x, v1 = q2.y;
  half2_v p0 = __builtin_bit_cast(half2_v, (v0 & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p1 = __builtin_bit_cast(half2_v, ((v0 >>  4u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p2 = __builtin_bit_cast(half2_v, ((v0 >>  8u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p3 = __builtin_bit_cast(half2_v, ((v0 >> 12u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p4 = __builtin_bit_cast(half2_v, (v1 & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p5 = __builtin_bit_cast(half2_v, ((v1 >>  4u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p6 = __builtin_bit_cast(half2_v, ((v1 >>  8u) & 0x000F000Fu) | 0x64006400u) + c1032;
  half2_v p7 = __builtin_bit_cast(half2_v, ((v1 >> 12u) & 0x000F000Fu) | 0x64006400u) + c1032;
  return (half16){{p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                   p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y}};
}}

GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    half* __restrict__ out,
    const u2_a4* __restrict__ W_q,
    const half* __restrict__ W_d,
    const half* __restrict__ x) {{
  SHARED_MEM half a_lds[{T}][136];
  int gidx0  = (int)__builtin_amdgcn_workgroup_id_x();
  int tid    = (int)__builtin_amdgcn_workitem_id_x();
  int lane   = tid & 31;
  int wave   = WAVE_UNIFORM(tid >> 5);
  int lane16 = lane & 15;
  int half_w = lane >> 4;
  int a_row  = (lane16 < {T}) ? lane16 : 0;

  int n_tile = gidx0 * 8 + wave;
  int col    = n_tile * 16 + lane16;
  const u2_a4* qp = W_q + ((size_t)n_tile * {k_tiles}u) * 16u + lane16;
  const half*  dp = W_d + ((size_t)n_tile * {k_tiles // 2}u) * 16u + lane16;

  float8 c_acc = {{0,0,0,0,0,0,0,0}};
  int ld_r = tid >> 4;
  int ld_c = (tid & 15) * 8;

  #pragma nounroll
  for (int ch = 0; ch < {n_chunks}; ch++) {{
    if (ch > 0) WG_BARRIER();
    if (ld_r < {T}) {{
      *(u4_a4*)(&a_lds[ld_r][ld_c]) = *(const u4_a4*)(x + (size_t)ld_r * {in_f}u + ch * 128 + ld_c);
    }}
    WG_BARRIER();
    #pragma unroll
    for (int pair = 0; pair < 4; pair++) {{
      float d0 = (float)dp[0]; dp += 16;
      u2_a4 q0 = qp[0];
      u2_a4 q1 = qp[16];
      qp += 32;
      float8 sub = {{0,0,0,0,0,0,0,0}};
      sub = WMMA_F16_F32(*((const half16*)(&a_lds[a_row][pair * 32])), unpack_q40_16_raw(q0), sub);
      sub = WMMA_F16_F32(*((const half16*)(&a_lds[a_row][pair * 32 + 16])), unpack_q40_16_raw(q1), sub);
      #pragma unroll
      for (int jj = 0; jj < {n_j}; jj++) c_acc[jj] = __builtin_fmaf(sub[jj], d0, c_acc[jj]);
    }}
  }}
  #pragma unroll
  for (int j = 0; j < {n_j}; j++) {{
    int rr = j * 2 + half_w;
    if (rr < {T}) out[(size_t)rr * {V}u + col] = (half)c_acc[j];
  }}
}}
"""
  return _HIP_PREAMBLE + body, (n_wg_x, 1, 1), (256, 1, 1), kname


@functools.cache
def _gen_nemochonk_bmax_f16(K: int, V: int, blk_size: int = 128):
  """Ultra-fast 1-wave-per-128-col FP16 block_max kernel (4 halves/lane -> ~0.04 ms for 7x124928)."""
  assert V % blk_size == 0 and blk_size == 128
  n_blks = V // blk_size
  n_wg_x = (n_blks + 7) // 8
  kname = f"rdna3_nc_df_bmax_f16_k{K}_v{V}_bs{blk_size}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ bmax,
    const half* __restrict__ logits) {{
  int k = (int)__builtin_amdgcn_workgroup_id_y();
  int tid = (int)__builtin_amdgcn_workitem_id_x();
  int wave = tid >> 5;
  int lane = tid & 31;
  int blk = (int)__builtin_amdgcn_workgroup_id_x() * 8 + wave;
  if (blk >= {n_blks}) return;
  const half* p = logits + (size_t)k * {V}u + (size_t)blk * 128u + lane * 4;
  float v0 = (float)p[0], v1 = (float)p[1], v2 = (float)p[2], v3 = (float)p[3];
  float m0 = (v0 > v1) ? v0 : v1;
  float m1 = (v2 > v3) ? v2 : v3;
  float m = (m0 > m1) ? m0 : m1;
  float o;
  o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 16) * 4, __builtin_bit_cast(int, m))); if (o > m) m = o;
  o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^  8) * 4, __builtin_bit_cast(int, m))); if (o > m) m = o;
  o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^  4) * 4, __builtin_bit_cast(int, m))); if (o > m) m = o;
  o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^  2) * 4, __builtin_bit_cast(int, m))); if (o > m) m = o;
  o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^  1) * 4, __builtin_bit_cast(int, m))); if (o > m) m = o;
  if (lane == 0) bmax[(size_t)k * {n_blks}u + blk] = m;
}}
"""
  return _HIP_PREAMBLE + body, (n_wg_x, K, 1), (256, 1, 1), kname


def rdna3_nemochonk_q40_wmma_lmhead_bmax(x_f16: Tensor, w_q: Tensor, w_d: Tensor, V: int) -> tuple[Tensor, Tensor]:
  in_f = int(x_f16.shape[-1])
  T = int(x_f16.numel()) // in_f
  xh = _ensure_contig(x_f16, dtypes.float16).reshape(T, in_f)
  n_wg_x = V // 128
  s1, g1, l1, k1 = _gen_nemochonk_q40_wmma_lmhead(T, V, in_f)
  (logits_f16,) = _launch_multi([((T, V), dtypes.float16)], str(xh.device), k1, s1, g1, l1, w_q, w_d, xh)
  s2, g2, l2, k2 = _gen_nemochonk_bmax_f16(T, V, blk_size=128)
  (bmax_f32,) = _launch_multi([((T, n_wg_x), dtypes.float32)], str(xh.device), k2, s2, g2, l2, logits_f16)
  return logits_f16, bmax_f32


@functools.cache
def _gen_nemochonk_top32_f16_mapped(K: int, V: int, top_k: int = 32, blk_size: int = 128):
  """Exact Stage-2 pigeonhole top-k over FP16 logits + precomputed bmax, mapping local ID -> global Tekken ID!"""
  assert V % blk_size == 0
  n_blks = V // blk_size
  pool_sz = top_k * blk_size
  assert n_blks <= pool_sz
  kname = f"rdna3_nc_df_top{top_k}_f16m_k{K}_v{V}_bs{blk_size}"
  body = f"""
GLOBAL_FN void __attribute__((amdgpu_flat_work_group_size(256, 256))) {kname}(
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    const float* __restrict__ bmax,
    const half* __restrict__ logits,
    const int* __restrict__ vocab_map) {{
  int k = (int)__ockl_get_group_id(0);
  int tid = (int)__ockl_get_local_id(0);
  int wave = tid >> 5;
  int lane = tid & 31;

  SHARED_MEM float sv[{pool_sz}];
  SHARED_MEM int si[{pool_sz}];
  SHARED_MEM int s_blks[{top_k}];
  SHARED_MEM float w_v[8];
  SHARED_MEM int w_g[8];
  SHARED_MEM int w_s[8];

  const float* brow = bmax + (size_t)k * {n_blks};
  for (int i = tid; i < {n_blks}; i += 256) sv[i] = brow[i];
  WG_BARRIER();

  for (int r = 0; r < {top_k}; r++) {{
    float bv = -3.4028234e38f;
    int bi = {n_blks};
    for (int i = tid; i < {n_blks}; i += 256) {{
      float x = sv[i];
      if (x > bv || (x == bv && i < bi)) {{ bv = x; bi = i; }}
    }}
    wave32_argmax_tie_low(bv, bi);
    if (lane == 0) {{ w_v[wave] = bv; w_g[wave] = bi; }}
    WG_BARRIER();
    if (tid == 0) {{
      float best_v = w_v[0];
      int best_b = w_g[0];
      #pragma unroll
      for (int w = 1; w < 8; w++) {{
        if (w_v[w] > best_v || (w_v[w] == best_v && w_g[w] < best_b)) {{
          best_v = w_v[w]; best_b = w_g[w];
        }}
      }}
      s_blks[r] = best_b;
      sv[best_b] = -3.4028234e38f;
    }}
    WG_BARRIER();
  }}

  const half* lrow = logits + (size_t)k * {V};
  for (int idx = tid; idx < {pool_sz}; idx += 256) {{
    int b_slot = idx >> 7;
    int off = idx & 127;
    int lid = s_blks[b_slot] * {blk_size} + off;
    sv[idx] = (float)lrow[lid];
    si[idx] = vocab_map[lid];
  }}
  WG_BARRIER();

  for (int r = 0; r < {top_k}; r++) {{
    float bv = -3.4028234e38f;
    int bg = 2147483647;
    int bs = 0;
    for (int idx = tid; idx < {pool_sz}; idx += 256) {{
      float x = sv[idx];
      int g = si[idx];
      if (x > bv || (x == bv && g < bg)) {{ bv = x; bg = g; bs = idx; }}
    }}
    wave32_argmax_slot_gid(bv, bg, bs);
    if (lane == 0) {{ w_v[wave] = bv; w_g[wave] = bg; w_s[wave] = bs; }}
    WG_BARRIER();
    if (tid == 0) {{
      float best_v = w_v[0];
      int best_g = w_g[0];
      int best_s = w_s[0];
      #pragma unroll
      for (int w = 1; w < 8; w++) {{
        if (w_v[w] > best_v || (w_v[w] == best_v && w_g[w] < best_g)) {{
          best_v = w_v[w]; best_g = w_g[w]; best_s = w_s[w];
        }}
      }}
      out_vals[k * {top_k} + r] = best_v;
      out_ids[k * {top_k} + r]  = best_g;
      sv[best_s] = -3.4028234e38f;
    }}
    WG_BARRIER();
  }}
}}
"""
  return _HIP_PREAMBLE + body, (K, 1, 1), (256, 1, 1), kname


def rdna3_nemochonk_top32_f16_mapped(
  logits_f16: Tensor, bmax_f32: Tensor, vocab_map: Tensor, top_k: int = 32,
) -> tuple[Tensor, Tensor]:
  K, V = int(logits_f16.shape[0]), int(logits_f16.shape[1])
  src, gs, ls, kn = _gen_nemochonk_top32_f16_mapped(K, V, top_k=top_k, blk_size=128)
  out_vals, out_ids = _launch_multi(
    [((K, top_k), dtypes.float32), ((K, top_k), dtypes.int32)],
    str(logits_f16.device), kn, src, gs, ls, bmax_f32, logits_f16, vocab_map,
  )
  return out_vals, out_ids


def build_tekken_ascii_shortlist(tekken_json_path: str | Path, vocab_cap: int = 124928) -> list[int]:
  """Build a 100% general Tekken-v6 shortlist: [0..n_spec) + all pure-ASCII tokens + lowest-rank UTF-8 fill."""
  import base64
  assert vocab_cap > 0 and vocab_cap % 128 == 0
  tk = json.loads(Path(tekken_json_path).read_text(encoding="utf-8"))
  vocab = tk["vocab"]
  n_spec = int(tk["config"]["default_num_special_tokens"])
  ascii_ids = list(range(n_spec))
  non_ascii: list[int] = []
  for entry in vocab:
    tid = int(entry["rank"]) + n_spec
    raw = base64.b64decode(entry["token_bytes"])
    if all(b < 128 for b in raw):
      ascii_ids.append(tid)
    else:
      non_ascii.append(tid)
  ascii_ids.sort()
  non_ascii.sort()
  if len(ascii_ids) >= vocab_cap:
    return sorted(ascii_ids[:vocab_cap])
  return sorted(ascii_ids + non_ascii[: vocab_cap - len(ascii_ids)])


# ---------------------------------------------------------------------------
# Pure-TinyGrad Quantizers, Exact Dequantizers, & Linear Wrapper
# ---------------------------------------------------------------------------

def _safetensors_dtype(dt: str):
  assert HAS_TINYGRAD, "tinygrad is required for Tensor operations"
  return {
    "BF16": dtypes.bfloat16,
    "F16": dtypes.float16,
    "F32": dtypes.float32,
    "I32": dtypes.int32,
    "I64": dtypes.int64,
    "U8": dtypes.uint8,
    "I8": dtypes.int8,
  }[dt]


class _StaticScalarBuf:
  """Preallocated pinned host Tensor on ``device`` (0.1 us CPU write, 0 eager GPU allocs)."""

  def __init__(self, shape: tuple[int, ...], dtype: Any, fmt_char: str, device: str):
    n = 1
    for d in shape:
      n *= int(d)
    self.n = n
    self._fmt = f"<{n}{fmt_char}"
    dev = Device.canonicalize(device)
    self.device = dev
    self._mv = None
    if dev.startswith("AMD"):
      spec = BufferSpec(host=True, cpu_access=True, nolru=True)
      try:
        buf = Buffer(dev, n * dtype.itemsize, options=spec, preallocate=True)
      except BlockingIOError:
        buf = Buffer(dev, n * dtype.itemsize, options=BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True), preallocate=True)
      self._buf = buf
      self._mv = buf.host.mv
      self.tensor = Tensor(UOp.from_buffer(buf, dtype)).reshape(*shape)
      struct.pack_into(self._fmt, self._mv, 0, *([0] * n))
    elif dev == "CPU":
      self.tensor = Tensor.zeros(*shape, dtype=dtype, device="CPU").contiguous().realize()
      self._buf = self.tensor._buffer()
      self._mv = self._buf.as_memoryview(allow_zero_copy=True)
    else:
      self.tensor = Tensor.zeros(*shape, dtype=dtype, device=dev).contiguous().realize()
      self._buf = self.tensor._buffer()

  def write(self, vals: Sequence[Any]) -> Tensor:
    if self._mv is not None:
      struct.pack_into(self._fmt, self._mv, 0, *vals)
    else:
      self.tensor.assign(Tensor(list(vals), dtype=self.tensor.dtype, device=self.device).reshape(self.tensor.shape)).realize()
    return self.tensor


def _quantize_to_ggml_q8_0_raw(w_f32: Tensor, dev: str) -> Tensor:
  """Quantize ``[out, in]`` FP32 -> packed GGML ``Q8_0`` uint8 bytes (34 B / 32 weights)."""
  out_f, in_f = int(w_f32.shape[0]), int(w_f32.shape[1])
  assert in_f % 32 == 0, f"Q8_0 requires in_features % 32 == 0, got {in_f}"
  w_blk = w_f32.reshape(out_f, in_f // 32, 32)
  d = (w_blk.abs().max(-1, keepdim=True) / 127.0).cast(dtypes.float16)
  d_f32 = d.float()
  inv_d = (d_f32 > 0.0).where(1.0 / d_f32.clamp(min_=1e-12), 0.0)
  qs_u8 = (w_blk * inv_d).round().clamp(-127.0, 127.0).cast(dtypes.int8).bitcast(dtypes.uint8)
  d_u8 = d.bitcast(dtypes.uint8).reshape(out_f, in_f // 32, 2)
  return d_u8.cat(qs_u8, dim=-1).reshape(-1).contiguous().to(dev).realize()


def _q8_0_data_to_tensor(packed_u8: Tensor, out_f: int, in_f: int) -> Tensor:
  """Exact pure-TinyGrad dequantizer for GGML ``Q8_0``."""
  if _tg_ggml_data_to_tensor is not None:
    try:
      return _tg_ggml_data_to_tensor(packed_u8, out_f * in_f, 8).reshape(out_f, in_f)
    except Exception:
      pass
  nb = in_f // 32
  blk = packed_u8.reshape(out_f, nb, 34)
  d = blk[:, :, :2].contiguous().bitcast(dtypes.float16).float()
  qs = blk[:, :, 2:].bitcast(dtypes.int8).float()
  return (qs * d).reshape(out_f, in_f)


def _quantize_to_q4_1_raw(w_f32: Tensor, dev: str) -> Tensor:
  """Quantize ``[out, in]`` FP32 -> packed 4B-aligned ``Q4_1`` uint8 bytes (20 B / 32 weights).

  Layout per 32-weight block: ``[half(d), half(m), 16B nibbles (q[2b] lo, q[2b+1] hi)]``.
  """
  out_f, in_f = int(w_f32.shape[0]), int(w_f32.shape[1])
  assert in_f % 32 == 0, f"Q4_1 requires in_features % 32 == 0, got {in_f}"
  nb = in_f // 32
  wb = w_f32.reshape(out_f, nb, 32)
  wmin = wb.min(-1, keepdim=True)
  wmax = wb.max(-1, keepdim=True)
  d_f16 = ((wmax - wmin) / 15.0).cast(dtypes.float16)
  m_f16 = wmin.cast(dtypes.float16)
  d = d_f16.float()
  m = m_f16.float()
  inv_d = (d > 0.0).where(1.0 / d.clamp(min_=1e-12), 0.0)
  q = ((wb - m) * inv_d).round().clamp(0.0, 15.0).cast(dtypes.uint8).reshape(out_f, nb, 16, 2)
  nib = (q[:, :, :, 0] & 0x0F) | ((q[:, :, :, 1] & 0x0F) << 4)
  d_u8 = d_f16.bitcast(dtypes.uint8).reshape(out_f, nb, 2)
  m_u8 = m_f16.bitcast(dtypes.uint8).reshape(out_f, nb, 2)
  return d_u8.cat(m_u8, nib, dim=-1).reshape(-1).contiguous().to(dev).realize()


def _q4_1_data_to_tensor(packed_u8: Tensor, out_f: int, in_f: int) -> Tensor:
  """Exact pure-TinyGrad dequantizer for 4B-aligned ``Q4_1``."""
  nb = in_f // 32
  blk = packed_u8.reshape(out_f, nb, 20)
  d = blk[:, :, 0:2].contiguous().bitcast(dtypes.float16).float()
  m = blk[:, :, 2:4].contiguous().bitcast(dtypes.float16).float()
  nib = blk[:, :, 4:20]
  q0 = (nib & 0x0F).unsqueeze(-1)
  q1 = ((nib >> 4) & 0x0F).unsqueeze(-1)
  q = q0.cat(q1, dim=-1).reshape(out_f, nb, 32).float()
  return (q * d + m).reshape(out_f, in_f)


def _quantize_to_rdna3_q5k_raw(w_f32: Tensor, dev: str) -> Tensor:
  """Quantize ``[out, in]`` FP32 -> RDNA3-native 16B-aligned SoA ``Q5_K`` (176 B / 256 weights)."""
  out_f, in_f = int(w_f32.shape[0]), int(w_f32.shape[1])
  assert in_f % 256 == 0, f"Q5_K requires in_features % 256 == 0, got {in_f}"
  n_sb = in_f // 256
  ws = w_f32.reshape(out_f, n_sb, 8, 32)
  mn = ws.min(-1, keepdim=True).clamp(max_=0.0)
  mx = ws.max(-1, keepdim=True).clamp(min_=0.0)
  sc = (mx - mn) / 31.0
  neg_mn = -mn
  d_f16 = (sc.max(-2, keepdim=True) / 63.0).cast(dtypes.float16)
  dm_f16 = (neg_mn.max(-2, keepdim=True) / 63.0).cast(dtypes.float16)
  d, dm = d_f16.float(), dm_f16.float()
  inv_d = (d > 0.0).where(1.0 / d.clamp(min_=1e-12), 0.0)
  inv_dm = (dm > 0.0).where(1.0 / dm.clamp(min_=1e-12), 0.0)
  qsc = (sc * inv_d).round().clamp(0.0, 63.0).cast(dtypes.uint8)
  qmn = (neg_mn * inv_dm).round().clamp(0.0, 63.0).cast(dtypes.uint8)
  eff_s = qsc.float() * d
  eff_m = -(qmn.float() * dm)
  inv_s = (eff_s > 0.0).where(1.0 / eff_s.clamp(min_=1e-12), 0.0)
  q = ((ws - eff_m) * inv_s).round().clamp(0.0, 31.0).cast(dtypes.uint8)

  q16 = q.reshape(out_f, n_sb, 16, 2, 2, 4)
  ql_u8 = ((q16[:, :, :, :, 0, :] & 0x0F) | ((q16[:, :, :, :, 1, :] & 0x0F) << 4)).reshape(out_f, n_sb, 128)
  qh_bits = ((q.reshape(out_f, n_sb, 16, 2, 8) >> 4) & 1).cast(dtypes.uint8)
  bit_w = (Tensor.ones(8, dtype=dtypes.uint8, device=w_f32.device) << Tensor.arange(8, dtype=dtypes.uint8).to(w_f32.device)).reshape(1, 1, 1, 1, 8)
  qh_u8 = (qh_bits * bit_w).sum(-1).cast(dtypes.uint8).reshape(out_f, n_sb, 32)

  qsc_8, qmn_8 = qsc.reshape(out_f, n_sb, 8), qmn.reshape(out_f, n_sb, 8)
  sc_b = (qsc_8 & 63) | ((qmn_8 & 3) << 6)
  qmn_hi = ((qmn_8 >> 2) & 15).reshape(out_f, n_sb, 4, 2)
  mn_b = qmn_hi[:, :, :, 0] | (qmn_hi[:, :, :, 1] << 4)
  d_u8 = d_f16.bitcast(dtypes.uint8).reshape(out_f, n_sb, 2)
  dm_u8 = dm_f16.bitcast(dtypes.uint8).reshape(out_f, n_sb, 2)
  return ql_u8.cat(qh_u8, sc_b, mn_b, d_u8, dm_u8, dim=-1).reshape(-1).contiguous().to(dev).realize()


def _q5k_data_to_tensor(packed_u8: Tensor, out_f: int, in_f: int) -> Tensor:
  """Exact pure-TinyGrad dequantizer for RDNA3 SoA ``Q5_K``."""
  n_sb = in_f // 256
  sb = packed_u8.reshape(out_f, n_sb, 176)
  ql = sb[:, :, :128].reshape(out_f, n_sb, 16, 2, 4)
  q_lo = (ql & 0x0F).unsqueeze(4).cat(((ql >> 4) & 0x0F).unsqueeze(4), dim=4).reshape(out_f, n_sb, 16, 16)
  qh_b = sb[:, :, 128:160].reshape(out_f, n_sb, 16, 2, 1)
  shifts = Tensor.arange(8, dtype=dtypes.uint8).to(packed_u8.device).reshape(1, 1, 1, 1, 8)
  q_hi = (((qh_b >> shifts) & 1) << 4).reshape(out_f, n_sb, 16, 16)
  q = (q_lo | q_hi).reshape(out_f, n_sb, 8, 32).float()
  sc_b, mn_b = sb[:, :, 160:168], sb[:, :, 168:172]
  qsc = (sc_b & 63).float().unsqueeze(-1)
  mn_lo = (sc_b >> 6) & 3
  mn_hi = (mn_b & 15).unsqueeze(-1).cat(((mn_b >> 4) & 15).unsqueeze(-1), dim=-1).reshape(out_f, n_sb, 8)
  qmn = (mn_lo | (mn_hi << 2)).float().unsqueeze(-1)
  d = sb[:, :, 172:174].contiguous().bitcast(dtypes.float16).float().reshape(out_f, n_sb, 1, 1)
  dm = sb[:, :, 174:176].contiguous().bitcast(dtypes.float16).float().reshape(out_f, n_sb, 1, 1)
  return (q * (qsc * d) - (qmn * dm)).reshape(out_f, in_f)


class _QuantLinear:
  """Lightweight linear supporting FP16/BF16/FP32 dense, Q4_1, Q4_0 WMMA (q40w), Q5_K, and Q8_0."""

  def __init__(
    self,
    *,
    out_features: int,
    in_features: int,
    weight: Tensor | None = None,
    packed: Tensor | None = None,
    w_d: Tensor | None = None,
    qtype: str = "dense",  # "dense" | "q4_1" | "q40w" | "q5" | "q8"
    owns_vram: bool = True,
  ):
    self.out_features = int(out_features)
    self.in_features = int(in_features)
    self.weight = weight
    self.packed = packed
    self.w_d = w_d
    self.qtype = qtype
    self.owns_vram = owns_vram

  @property
  def row_bytes(self) -> int:
    if self.qtype == "q40w":
      return (self.in_features // 32) * 18
    if self.qtype == "q4_1":
      return (self.in_features // 32) * 20
    if self.qtype == "q5":
      return (self.in_features // 256) * 176
    if self.qtype == "q8":
      return (self.in_features // 32) * 34
    assert self.weight is not None
    return self.in_features * self.weight.dtype.itemsize

  @property
  def nbytes(self) -> int:
    if not self.owns_vram:
      return 0
    return self.out_features * self.row_bytes

  def slice_rows(self, start_row: int, num_rows: int, *, contiguous: bool = False) -> "_QuantLinear":
    """Row slice (zero-copy when ``contiguous=False``, or materialized contiguous for zero-copy RDNA3 JIT)."""
    if self.qtype == "q40w" and self.packed is not None and self.w_d is not None:
      assert start_row % 16 == 0 and num_rows % 16 == 0
      t0, tn = start_row // 16, num_rows // 16
      sub_q = self.packed[t0 : t0 + tn]
      sub_d = self.w_d[t0 : t0 + tn]
      if contiguous:
        sub_q = sub_q.contiguous().realize()
        sub_d = sub_d.contiguous().realize()
      return _QuantLinear(
        out_features=num_rows, in_features=self.in_features,
        packed=sub_q, w_d=sub_d, qtype="q40w", owns_vram=contiguous,
      )
    if self.packed is not None:
      rb = self.row_bytes
      sub_packed = self.packed[start_row * rb : (start_row + num_rows) * rb]
      if contiguous:
        sub_packed = sub_packed.contiguous().realize()
      return _QuantLinear(
        out_features=num_rows, in_features=self.in_features,
        packed=sub_packed, qtype=self.qtype, owns_vram=contiguous,
      )
    assert self.weight is not None
    w_sub = self.weight[start_row : start_row + num_rows]
    if contiguous:
      w_sub = w_sub.contiguous().realize()
    return _QuantLinear(
      out_features=num_rows, in_features=self.in_features,
      weight=w_sub, qtype="dense", owns_vram=contiguous,
    )

  def __call__(self, x: Tensor) -> Tensor:
    t_tot = 1
    for s in x.shape[:-1]:
      t_tot *= int(s)
    if self.qtype == "q40w" and self.packed is not None and self.w_d is not None:
      return rdna3_nemochonk_q40_wmma_linear(x, self.packed, self.w_d, self.out_features, self.in_features)
    if self.packed is not None:
      dev_s = str(x.device)
      if _can_rdna3_1024(self.out_features, self.in_features, t_tot, dev_s):
        if self.qtype == "q4_1":
          return rdna3_nemochonk_q4_1_linear(x, self.packed, self.out_features, self.in_features)
        if self.qtype == "q5":
          return rdna3_nemochonk_q5k_linear(x, self.packed, self.out_features, self.in_features)
        if self.qtype == "q8":
          return rdna3_nemochonk_q8_linear(x, self.packed, self.out_features, self.in_features)
      if self.qtype == "q4_1":
        w = _q4_1_data_to_tensor(self.packed, self.out_features, self.in_features)
      elif self.qtype == "q5":
        w = _q5k_data_to_tensor(self.packed, self.out_features, self.in_features)
      else:
        w = _q8_0_data_to_tensor(self.packed, self.out_features, self.in_features)
      return x.float().matmul(w.T)
    assert self.weight is not None
    w = self.weight
    xin = x if x.dtype == w.dtype else x.cast(w.dtype)
    return xin.matmul(w.T, dtype=dtypes.float32)


# ---------------------------------------------------------------------------
# Core DBlaze-V2 Transformer Submodules
# ---------------------------------------------------------------------------

def _rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
  xf = x.float()
  rstd = (xf * xf).mean(-1, keepdim=True).add(eps).rsqrt()
  return (xf * rstd * weight.float()).cast(x.dtype)


def _apply_neox_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
  """NeoX split-half RoPE on ``x`` ``[B, H, T, D]``, ``cos/sin`` ``[1, 1, T, D//2]``."""
  half = int(x.shape[-1]) // 2
  x1 = x[..., :half].float()
  x2 = x[..., half:].float()
  o1 = x1 * cos - x2 * sin
  o2 = x2 * cos + x1 * sin
  return o1.cat(o2, dim=-1).cast(x.dtype)


class _GroupedCausalConv:
  """DFlash-2 / DBlaze-V2 grouped dynamic 2-tap causal depthwise conv (``k=2, g=16``)."""

  def __init__(
    self,
    base_kernel: Tensor,        # [2, taps, H]
    kernel_proj: _QuantLinear,  # [2 * taps * G, H]
    *,
    kernel_size: int = 2,
    group_size: int = 16,
    hidden_size: int = 3072,
  ):
    self.base_kernel = base_kernel
    self.kernel_proj = kernel_proj
    self.kernel_size = kernel_size
    self.group_size = group_size
    self.hidden_size = hidden_size
    self.num_groups = hidden_size // group_size
    self.base0 = base_kernel[0].reshape(1, 1, kernel_size, self.num_groups, group_size).contiguous()
    self.base1 = base_kernel[1].reshape(1, 1, kernel_size, self.num_groups, group_size).contiguous()
    self.base0_f32 = base_kernel[0].float().contiguous().realize()
    self.base1_f32 = base_kernel[1].float().contiguous().realize()

  def _convolve(self, x: Tensor, delta: Tensor, base_side: Tensor) -> Tensor:
    b, t, h = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    xg = x.float().reshape(b, t, self.num_groups, self.group_size)
    coef = base_side.float() + delta.float().unsqueeze(-1)
    out = coef[:, :, 0] * xg
    for tap in range(1, self.kernel_size):
      if t > tap:
        shifted = xg[:, : t - tap].pad((None, (tap, 0), None, None))
        out = out + coef[:, :, tap] * shifted
    return out.reshape(b, t, h).cast(x.dtype)

  def prepare(self, x: Tensor) -> tuple[Tensor, Tensor]:
    b, t = int(x.shape[0]), int(x.shape[1])
    coeffs = self.kernel_proj(x).reshape(b, t, 2, self.kernel_size, self.num_groups)
    return self._convolve(x, coeffs[:, :, 0], self.base0), coeffs[:, :, 1]

  def finish(self, x: Tensor, d1: Tensor) -> Tensor:
    return self._convolve(x, d1, self.base1)


class _DBlazeLayer:
  def __init__(
    self,
    *,
    input_layernorm: Tensor,
    post_attention_layernorm: Tensor,
    attention_conv: _GroupedCausalConv,
    mlp_conv: _GroupedCausalConv,
    qkv_proj: _QuantLinear,
    kv_proj: _QuantLinear,
    o_proj: _QuantLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    gate_up_proj: _QuantLinear,
    down_proj: _QuantLinear,
    cfg: NemoChonkDFlash2Config,
  ):
    self.input_layernorm = input_layernorm
    self.post_attention_layernorm = post_attention_layernorm
    self.attention_conv = attention_conv
    self.mlp_conv = mlp_conv
    self.qkv_proj = qkv_proj
    self.kv_proj = kv_proj
    self.o_proj = o_proj
    self.q_norm = q_norm
    self.k_norm = k_norm
    self.gate_up_proj = gate_up_proj
    self.down_proj = down_proj
    self.cfg = cfg

  def project_context_kv(self, ctx_h: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Project normalized target context ``[1, N, H]`` -> ``(k, v)`` of shape ``[1, Hkv, N, D]``."""
    b, n = int(ctx_h.shape[0]), int(ctx_h.shape[1])
    hkv, hd = self.cfg.num_key_value_heads, self.cfg.head_dim
    kv_dim = hkv * hd
    kv = self.kv_proj(ctx_h)
    k = kv[:, :, :kv_dim].reshape(b, n, hkv, hd)
    v = kv[:, :, kv_dim:].reshape(b, n, hkv, hd).transpose(1, 2)
    k = _rms_norm(k, self.k_norm, self.cfg.rms_norm_eps).transpose(1, 2)
    k = _apply_neox_rope(k, cos, sin)
    return k, v

  def forward(
    self,
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    cache_k: Tensor,
    cache_v: Tensor,
    attn_bias: Tensor | None,
    *,
    cache_pos: Tensor | None = None,
    q_pos: Tensor | None = None,
    eff_win: int = DFLASH2_SLIDING_WINDOW,
  ) -> Tensor:
    b, t = int(x.shape[0]), int(x.shape[1])
    hq, hkv, hd = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
    q_dim, kv_dim = hq * hd, hkv * hd
    gqa_group = hq // hkv

    # --- Attention sublayer ---
    h = _rms_norm(x, self.input_layernorm, self.cfg.rms_norm_eps)
    h, attn_d1 = self.attention_conv.prepare(h)

    qkv = self.qkv_proj(h)
    q = qkv[:, :, :q_dim].reshape(b, t, hq, hd)
    kb = qkv[:, :, q_dim : q_dim + kv_dim].reshape(b, t, hkv, hd)
    vb = qkv[:, :, q_dim + kv_dim :].reshape(b, t, hkv, hd).transpose(1, 2)

    q = _rms_norm(q, self.q_norm, self.cfg.rms_norm_eps).transpose(1, 2)
    q = _apply_neox_rope(q, cos, sin)
    kb = _rms_norm(kb, self.k_norm, self.cfg.rms_norm_eps).transpose(1, 2)
    kb = _apply_neox_rope(kb, cos, sin)

    if (
      _launch_multi is not None
      and bool(_HIP_PREAMBLE)
      and b == 1
      and hd == 128
      and 1 <= t <= 16
      and cache_pos is not None
      and q_pos is not None
      and _df_rdna3_ok(str(x.device))
    ):
      attn_out = rdna3_nemochonk_dflash_attn(
        q, kb, vb, cache_k, cache_v, cache_pos, q_pos,
        eff_win=eff_win, is_causal=self.cfg.is_causal,
      )
    else:
      assert attn_bias is not None
      k_all = cache_k.cast(kb.dtype).cat(kb, dim=2)  # [1, Hkv, W+T, D]
      v_all = cache_v.cast(vb.dtype).cat(vb, dim=2)
      # GQA reshape trick: [1, Hkv, gqa_group*T, D] @ [1, Hkv, D, W+T] works for ANY gqa_group (incl. 3!)
      q_g = q.reshape(b, hkv, gqa_group * t, hd)
      scale = hd ** -0.5
      scores = (q_g.float() @ k_all.float().transpose(-1, -2)) * scale
      scores = scores.reshape(b, hkv, gqa_group, t, int(k_all.shape[2])) + attn_bias
      probs = scores.softmax(-1).reshape(b, hkv, gqa_group * t, int(k_all.shape[2]))
      attn_out = (probs @ v_all.float()).cast(x.dtype)
      attn_out = attn_out.reshape(b, hq, t, hd).transpose(1, 2).reshape(b, t, q_dim)

    attn_out = self.o_proj(attn_out)
    attn_out = self.attention_conv.finish(attn_out, attn_d1)
    x = x.float() + attn_out.float()

    # --- MLP sublayer (FP32 SwiGLU + residual avoids FP16 overflow!) ---
    h = _rms_norm(x, self.post_attention_layernorm, self.cfg.rms_norm_eps)
    h, mlp_d1 = self.mlp_conv.prepare(h)
    gu = self.gate_up_proj(h).float()
    inter = self.cfg.intermediate_size
    mlp_act = gu[:, :, :inter].silu() * gu[:, :, inter:]
    mlp_out = self.down_proj(mlp_act)
    mlp_out = self.mlp_conv.finish(mlp_out, mlp_d1)
    return x.float() + mlp_out.float()


# ---------------------------------------------------------------------------
# Fast Exact Top-K Extraction (2-Stage Pigeonhole, 1 Full-Vocab Read)
# ---------------------------------------------------------------------------

def _exact_topk_2d(logits_f32: Tensor, k: int) -> tuple[Tensor, Tensor]:
  """Return ``(top_vals [M, k] fp32, top_ids [M, k] int32)`` descending, ties to lowest ID."""
  m, v = int(logits_f32.shape[0]), int(logits_f32.shape[1])
  dev = logits_f32.device
  neg_inf = -1e30

  if v > k * 256:
    if _df_rdna3_topk16 is not None and _df_rdna3_ok(str(dev)):
      return _df_rdna3_topk16(logits_f32, top_k=k, shortlist_prefix=0, special_base=0)
    blk_size = 243
    n_blks = (v + blk_size - 1) // blk_size
    pad = n_blks * blk_size - v
    x_pad = logits_f32.pad(((0, 0), (0, pad)), value=neg_inf) if pad else logits_f32
    x_blk = x_pad.reshape(m, n_blks, blk_size)
    bmax = x_blk.max(-1).contiguous()

    ar_b = Tensor.arange(n_blks, dtype=dtypes.int32).to(dev).reshape(1, n_blks)
    bwork = bmax
    top_blks: list[Tensor] = []
    for _ in range(k):
      mx = bwork.max(-1, keepdim=True)
      bi = (bwork == mx).where(ar_b, n_blks).min(-1, keepdim=True)
      top_blks.append(bi)
      bwork = (ar_b == bi).where(neg_inf, bwork)
    blk_ids = Tensor.cat(*top_blks, dim=-1)

    row_idx = Tensor.arange(m, dtype=dtypes.int32).to(dev).reshape(m, 1)
    pool_vals = x_blk[row_idx, blk_ids].reshape(m, k * blk_size).contiguous()
    in_blk = Tensor.arange(blk_size, dtype=dtypes.int32).to(dev).reshape(1, 1, blk_size)
    pool_ids = (blk_ids.unsqueeze(-1) * blk_size + in_blk).reshape(m, k * blk_size).contiguous()
    pool_vals = (pool_ids < v).where(pool_vals, neg_inf)

    work = pool_vals
    vals_list: list[Tensor] = []
    ids_list: list[Tensor] = []
    for _ in range(k):
      mx = work.max(-1, keepdim=True)
      cand_gid = (work == mx).where(pool_ids, v + 1).min(-1, keepdim=True)
      vals_list.append(mx)
      ids_list.append(cand_gid)
      work = (pool_ids == cand_gid).where(neg_inf, work)
    return Tensor.cat(*vals_list, dim=-1), Tensor.cat(*ids_list, dim=-1)

  ar = Tensor.arange(v, dtype=dtypes.int32).to(dev).reshape(1, v)
  work = logits_f32
  vals_list = []
  ids_list = []
  for _ in range(k):
    mx = work.max(-1, keepdim=True)
    idx = (work == mx).where(ar, v).min(-1, keepdim=True)
    vals_list.append(mx)
    ids_list.append(idx)
    work = (ar == idx).where(neg_inf, work)
  return Tensor.cat(*vals_list, dim=-1), Tensor.cat(*ids_list, dim=-1)


# ---------------------------------------------------------------------------
# Main NemoChonkDFlash2Head Class
# ---------------------------------------------------------------------------

class NemoChonkDFlash2Head:
  """Pure-TinyGrad B-Line DBlaze-V2 (DFlash-2) draft head for ``NemoChonk-Nano-95B-A7B``."""

  def __init__(
    self,
    cfg: NemoChonkDFlash2Config,
    *,
    device: str,
    weight_dtype: str = "q5",        # "q4_1" | "q5" | "q8" | "fp16" | "bf16" | "fp32"
    codebooks_device: str = "host",  # "host" (AMD:0:host, 0 VRAM!) | "vram" | "cpu"
    kv_window: int | None = None,
  ):
    assert HAS_TINYGRAD, "tinygrad is required to instantiate NemoChonkDFlash2Head"
    self.cfg = cfg
    self.device = device
    self.weight_dtype = resolve_dflash_weight_quant(weight_dtype)
    self.codebooks_device = codebooks_device
    self.kv_window = int(kv_window if kv_window is not None else cfg.sliding_window)
    assert 1 <= self.kv_window <= cfg.sliding_window

    if self.weight_dtype == "fp32":
      self.compute_dtype = dtypes.float32
    elif self.weight_dtype == "bf16":
      self.compute_dtype = dtypes.bfloat16
    else:
      self.compute_dtype = dtypes.float16

    self.fc: _QuantLinear | None = None
    self.hidden_norm: Tensor | None = None
    self.layers: list[_DBlazeLayer] = []
    self.norm: Tensor | None = None
    self.selector_hidden_proj: _QuantLinear | None = None

    self.predecessor_codebook: Tensor | None = None
    self.successor_codebook: Tensor | None = None
    self._pred_cb_u16: Tensor | None = None
    self._succ_cb_u16: Tensor | None = None
    self._cb_i8: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
    self._host_bufs: list[Buffer] = []
    self._cpu_pred_bf16: bytes | None = None
    self._cpu_succ_bf16: bytes | None = None
    self._codebooks_on_cpu: bool = False

    half = cfg.head_dim // 2
    inv_freq_vals = [1.0 / (cfg.rope_theta ** (2.0 * i / cfg.head_dim)) for i in range(half)]
    self.inv_freq = Tensor(inv_freq_vals, dtype=dtypes.float32, device=device).realize()

    self.cache_k: list[Tensor] = []
    self.cache_v: list[Tensor] = []
    self.cache_pos: Tensor | None = None
    self.ctx_len: int = 0
    self._init_kv_cache()

    self._embed_fn: Callable[[Tensor], Tensor] | None = None
    self._lm_head_fn: Callable[[Tensor], Tensor] | None = None
    self._vocab_shortlist: int = 0
    self._shortlist_lm_head: Any | None = None
    self._shortlist_zero_copy: bool = False
    self._q40_lm_head: tuple[Tensor, Tensor, Tensor, int] | None = None

    self.vram_weight_bytes: int = 0
    self.host_weight_bytes: int = 0
    self.kv_cache_bytes: int = (
      cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * self.kv_window * cfg.head_dim * self.compute_dtype.itemsize
      + self.kv_window * 4
    )

    self._commit_jits: dict[int, TinyJit] = {}
    self._commit_jit_fused: dict[int, bool] = {}
    self._commit_tree_jits: dict[int, TinyJit] = {}
    self._commit_tree_jit_fused: dict[int, bool] = {}
    self._draft_greedy_jits: dict[int, TinyJit] = {}
    self._draft_stoch_jits: dict[int, TinyJit] = {}
    self._draft_tree_jits: dict[tuple[int, int], TinyJit] = {}
    self._static_pos_uop = UOp.variable("nc_dflash_pos", 0, 1_048_575)
    self._static_ncommit_uop: dict[int, UOp] = {}

    self._anchor_buf = _StaticScalarBuf((1,), dtypes.int32, "i", self.device)
    self._temp_buf = _StaticScalarBuf((1,), dtypes.float32, "f", self.device)
    self._commit_sp_buf = _StaticScalarBuf((1,), dtypes.int32, "i", self.device)
    self._commit_nc_buf = _StaticScalarBuf((1,), dtypes.int32, "i", self.device)
    self._u_bufs: dict[int, _StaticScalarBuf] = {}

  def _init_kv_cache(self) -> None:
    cfg = self.cfg
    self.cache_k = [
      Tensor.zeros(1, cfg.num_key_value_heads, self.kv_window, cfg.head_dim, dtype=self.compute_dtype, device=self.device).contiguous().realize()
      for _ in range(cfg.num_hidden_layers)
    ]
    self.cache_v = [
      Tensor.zeros(1, cfg.num_key_value_heads, self.kv_window, cfg.head_dim, dtype=self.compute_dtype, device=self.device).contiguous().realize()
      for _ in range(cfg.num_hidden_layers)
    ]
    self.cache_pos = Tensor.full((self.kv_window,), -1_000_000, dtype=dtypes.int32, device=self.device).contiguous().realize()
    self.ctx_len = 0

  def reset(self) -> None:
    """Clear the sliding-window ring KV cache in place (preserves JIT buffer addresses)."""
    assert self.cache_pos is not None
    self.cache_pos.assign(Tensor.full((self.kv_window,), -1_000_000, dtype=dtypes.int32, device=self.device)).realize()
    self.ctx_len = 0

  def attach_target(
    self,
    model: Any | None = None,
    *,
    embed_fn: Callable[[Tensor], Tensor] | None = None,
    lm_head_fn: Callable[[Tensor], Tensor] | None = None,
    apply_target_output_norm: bool = False,
  ) -> None:
    """Attach NemoChonk target embedding and ``lm_head`` callables."""
    self._vocab_shortlist = resolve_nemochonk_vocab_shortlist(self.cfg.vocab_size)
    if model is not None:
      # Auto-configure target model hidden-state taps to match this drafter's config.json!
      if hasattr(model, "target_layer_ids"):
        model.target_layer_ids = tuple(int(i) for i in self.cfg.target_layer_ids)
      if hasattr(model, "tap_mode"):
        model.tap_mode = str(self.cfg.tap_mode)
      if hasattr(model, "_jit_taps_cat"):
        model._jit_taps_cat.clear()
      def _default_embed(toks: Tensor) -> Tensor:
        if hasattr(model, "embed_tokens"):
          x = model.embed_tokens(toks)
        elif hasattr(model, "token_embd"):
          x = model.token_embd(toks)
        else:
          raise AttributeError("Target model must expose embed_tokens or token_embd (or pass embed_fn)")
        return x.to(self.device).cast(self.compute_dtype)

      # Zero-copy EXL3 shortlist_prefix sharing: NEVER duplicate lm_head trellis/svh!
      # Directly reads the target's full resident lm_head via exl3_dense_decode(
      #   ..., full_out_features=vocab_size, shortlist_prefix=sl, special_base=0),
      # so SharedGraphMemory in nemochonk-rs deduplicates lm_head to 0 MiB extra VRAM!
      self._shortlist_lm_head = None
      out_mod_init = getattr(model, "lm_head", getattr(model, "output", None))
      self._shortlist_zero_copy = bool(
        self._vocab_shortlist > 0
        and out_mod_init is not None
        and hasattr(out_mod_init, "trellis")
        and hasattr(out_mod_init, "suh")
        and hasattr(out_mod_init, "svh")
        and int(getattr(out_mod_init, "out_features", 0)) > self._vocab_shortlist
        and (self._vocab_shortlist % 128) == 0
        and (int(getattr(out_mod_init, "out_features", 0)) % 128) == 0
        and (int(getattr(out_mod_init, "in_features", 0)) % 128) == 0
      )

      def _default_lm_head(h: Tensor) -> Tensor:
        if apply_target_output_norm:
          norm_mod = getattr(model, "output_norm", getattr(model, "norm", None))
          if norm_mod is not None:
            h = norm_mod(h)
        out_mod = getattr(model, "lm_head", getattr(model, "output", None))
        assert out_mod is not None, "Target model must expose lm_head or output (or pass lm_head_fn)"
        sl = self._vocab_shortlist
        if (
          sl > 0
          and hasattr(out_mod, "trellis")
          and hasattr(out_mod, "suh")
          and hasattr(out_mod, "svh")
          and int(getattr(out_mod, "out_features", 0)) > sl
          and (sl % 128) == 0
          and (int(getattr(out_mod, "out_features", 0)) % 128) == 0
          and (int(getattr(out_mod, "in_features", 0)) % 128) == 0
        ):
          from rdna3_exl3_kernels import exl3_dense_decode as _exl3_dense_decode
          in_f = int(out_mod.in_features)
          full_out_f = int(out_mod.out_features)
          n_tok = 1
          for s in h.shape[:-1]:
            n_tok *= int(s)
          h_3d = h.reshape(1, n_tok, in_f)
          if Device.canonicalize(str(h_3d.device)) != Device.canonicalize(str(out_mod.trellis.device)):
            h_3d = h_3d.to(out_mod.trellis.device)
          if h_3d.dtype not in (dtypes.float16, dtypes.float32):
            h_3d = h_3d.float()
          out_fp16 = bool(getattr(out_mod, "out_fp16", False))
          nt_flag = bool(getattr(out_mod, "nt", False))
          if 1 <= n_tok <= 8:
            out = _exl3_dense_decode(
              h_3d,
              out_mod.trellis,
              out_mod.suh,
              out_mod.svh,
              out_mod.K,
              sl,
              in_f,
              out_fp16=out_fp16,
              nt=nt_flag,
              full_out_features=full_out_f,
              shortlist_prefix=sl,
              special_base=0,
            )
          else:
            parts: list[Tensor] = []
            for off in range(0, n_tok, 8):
              tt = min(8, n_tok - off)
              parts.append(
                _exl3_dense_decode(
                  h_3d[:, off : off + tt, :].contiguous(),
                  out_mod.trellis,
                  out_mod.suh,
                  out_mod.svh,
                  out_mod.K,
                  sl,
                  in_f,
                  out_fp16=out_fp16,
                  nt=nt_flag,
                  full_out_features=full_out_f,
                  shortlist_prefix=sl,
                  special_base=0,
                )
              )
            out = Tensor.cat(*parts, dim=1)
        else:
          out = out_mod(h)
        if Device.canonicalize(str(out.device)) != Device.canonicalize(str(self.device)):
          out = out.to(self.device)
        if sl > 0 and int(out.shape[-1]) > sl:
          out = out[..., :sl]
        return out.reshape(-1, int(out.shape[-1])).float()

      self._embed_fn = embed_fn or _default_embed
      self._lm_head_fn = lm_head_fn or _default_lm_head
    else:
      self._embed_fn = embed_fn
      self._lm_head_fn = lm_head_fn

  def attach_q40_shortlist_lm_head(self, target_lm_head: Any, shortlist_ids: Sequence[int]) -> None:
    """Dequantize selected rows of `target_lm_head` into tile-coalesced Q4_0 WMMA `(w_q, w_d, vocab_map)` on GPU."""
    import time
    from rdna3_exl3_kernels import exl3_dense_prefill_wmma as _exl3_wmma
    V_s = len(shortlist_ids)
    in_f = int(target_lm_head.in_features)
    full_v = int(target_lm_head.out_features)
    assert V_s % 128 == 0 and in_f % 128 == 0
    t0 = time.perf_counter()
    dev = self.device
    sl_t = Tensor(list(shortlist_ids), dtype=dtypes.int32, device=dev).realize()
    wq_chunks: list[Tensor] = []
    wd_chunks: list[Tensor] = []
    # Process 64 input columns (= 2 Q4_0 blocks = 4 WMMA K-tiles) per chunk via identity basis!
    eye_full = Tensor.eye(64, dtype=dtypes.float16).to(dev).realize()
    for k0 in range(0, in_f, 64):
      pad_l = k0
      pad_r = in_f - (k0 + 64)
      basis = eye_full.pad(((0, 0), (pad_l, pad_r))).reshape(1, 64, in_f).contiguous()
      y = _exl3_wmma(
        basis, target_lm_head.trellis, target_lm_head.suh, target_lm_head.svh,
        target_lm_head.K, full_v, in_f, out_fp16=True, nt=False,
      ).reshape(64, full_v)
      # Gather shortlist rows -> [V_s, 64] FP32
      w_sub = y[:, sl_t].T.float().reshape(V_s, 2, 32)
      amax = w_sub.abs().max(axis=-1, keepdim=True)
      d_f16 = (amax / 7.0).maximum(1e-12).squeeze(-1).cast(dtypes.float16)  # [V_s, 2]
      d_eff = d_f16.cast(dtypes.float32).unsqueeze(-1).maximum(1e-12)
      q = (w_sub / d_eff).round().clip(-8.0, 7.0).cast(dtypes.int32) + 8    # [V_s, 2, 32] in 0..15
      qt = q.reshape(V_s // 16, 16, 4, 16).permute(0, 2, 1, 3).cast(dtypes.uint32)  # [Nt, 4, 16, 16]
      v0 = (
        qt[..., 0] | (qt[..., 1] << 16)
        | (qt[..., 2] << 4) | (qt[..., 3] << 20)
        | (qt[..., 4] << 8) | (qt[..., 5] << 24)
        | (qt[..., 6] << 12) | (qt[..., 7] << 28)
      )
      v1 = (
        qt[..., 8] | (qt[..., 9] << 16)
        | (qt[..., 10] << 4) | (qt[..., 11] << 20)
        | (qt[..., 12] << 8) | (qt[..., 13] << 24)
        | (qt[..., 14] << 12) | (qt[..., 15] << 28)
      )
      wq_c = Tensor.stack(v0, v1, dim=-1).contiguous().realize()  # [Nt, 4, 16, 2] u32
      wd_c = d_f16.reshape(V_s // 16, 16, 2).permute(0, 2, 1).contiguous().realize()  # [Nt, 2, 16] f16
      wq_chunks.append(wq_c)
      wd_chunks.append(wd_c)
    w_q = Tensor.cat(*wq_chunks, dim=1).contiguous().realize()  # [Nt, Kt, 16, 2] u32
    w_d = Tensor.cat(*wd_chunks, dim=1).contiguous().realize()  # [Nt, Kt//2, 16] f16
    self._q40_lm_head = (w_q, w_d, sl_t, V_s)
    mb = (w_q.nbytes() + w_d.nbytes() + sl_t.nbytes()) / (1024 * 1024)
    print(f"[dflash2_nemochonk] Built Q4_0 WMMA shortlist lm_head (V={V_s}, {mb:.1f} MiB) in {time.perf_counter()-t0:.2f}s", flush=True)

  @classmethod
  def from_dir(
    cls,
    model_dir: str | Path = DEFAULT_DFLASH2_DIR,
    *,
    device: str | None = None,
    weight_dtype: str = "q5",
    codebooks_device: str = "host",
    kv_window: int | None = None,
    verbose: bool = True,
  ) -> "NemoChonkDFlash2Head":
    """Load ``NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2`` from safetensors without PyTorch or NumPy."""
    assert HAS_TINYGRAD, "tinygrad is required for NemoChonkDFlash2Head.from_dir"
    model_dir = Path(model_dir)
    cfg = NemoChonkDFlash2Config.from_json(model_dir / "config.json")
    st_path = model_dir / "model.safetensors"
    dev = device if device is not None else Device.DEFAULT
    eff_wd = resolve_dflash_weight_quant(weight_dtype)

    eff_cb_dev = codebooks_device
    if eff_cb_dev == "host" and Device.canonicalize(dev) == "CPU":
      eff_cb_dev = "cpu"

    head = cls(
      cfg,
      device=dev,
      weight_dtype=eff_wd,
      codebooks_device=eff_cb_dev,
      kv_window=kv_window,
    )

    data_off, hdr, _ = parse_safetensors_header(st_path)
    file_size = st_path.stat().st_size
    disk_raw = Tensor.empty(file_size, dtype=dtypes.uint8, device=f"DISK:{st_path}")

    def _read_tensor(name: str, target_dev: str, target_dtype) -> Tensor:
      info = hdr[name]
      s, e = info["data_offsets"]
      src_dt = _safetensors_dtype(info["dtype"])
      shp = tuple(int(d) for d in info["shape"])
      t = disk_raw[data_off + s : data_off + e].bitcast(src_dt).reshape(shp)
      if target_dtype == src_dt:
        return t.to(target_dev).contiguous().realize()
      return t.to(target_dev).cast(target_dtype).contiguous().realize()

    def _quantize_raw(w_f32: Tensor, qmode: str) -> Tensor:
      if qmode == "q4_1":
        return _quantize_to_q4_1_raw(w_f32, dev)
      if qmode == "q5":
        return _quantize_to_rdna3_q5k_raw(w_f32, dev)
      return _quantize_to_ggml_q8_0_raw(w_f32, dev)

    def _can_quant(out_f: int, in_f: int, qmode: str) -> bool:
      if qmode == "q40w":
        return (out_f % 64) == 0 and (in_f % 128) == 0
      if qmode == "q5":
        return (in_f % 256) == 0
      if qmode in ("q4_1", "q8"):
        return (in_f % 32) == 0
      return False

    def _load_linear(name: str, quantize_ok: bool = True, qmode_override: str | None = None) -> _QuantLinear:
      out_f, in_f = int(hdr[name]["shape"][0]), int(hdr[name]["shape"][1])
      qmode = qmode_override if qmode_override is not None else eff_wd
      if quantize_ok and qmode == "q40w" and _can_quant(out_f, in_f, qmode):
        w_f32 = _read_tensor(name, dev, dtypes.float32)
        w_q, w_d = _quantize_to_q40_wmma_raw(w_f32, dev)
        lin = _QuantLinear(out_features=out_f, in_features=in_f, packed=w_q, w_d=w_d, qtype="q40w")
      elif quantize_ok and qmode in ("q4_1", "q5", "q8") and _can_quant(out_f, in_f, qmode):
        w_f32 = _read_tensor(name, dev, dtypes.float32)
        packed = _quantize_raw(w_f32, qmode)
        lin = _QuantLinear(out_features=out_f, in_features=in_f, packed=packed, qtype=qmode)
      else:
        w = _read_tensor(name, dev, head.compute_dtype)
        lin = _QuantLinear(out_features=out_f, in_features=in_f, weight=w, qtype="dense")
      head.vram_weight_bytes += lin.nbytes
      return lin

    def _load_fused_linear(names: list[str], quantize_ok: bool = True) -> _QuantLinear:
      row_counts = [int(hdr[nm]["shape"][0]) for nm in names]
      in_f = int(hdr[names[0]]["shape"][1])
      total_out = sum(row_counts)
      if quantize_ok and eff_wd == "q40w" and all(_can_quant(rc, in_f, "q40w") for rc in row_counts):
        q_parts, d_parts = [], []
        for nm in names:
          wq_i, wd_i = _quantize_to_q40_wmma_raw(_read_tensor(nm, dev, dtypes.float32), dev)
          q_parts.append(wq_i)
          d_parts.append(wd_i)
        w_q = Tensor.cat(*q_parts, dim=0).contiguous().realize()
        w_d = Tensor.cat(*d_parts, dim=0).contiguous().realize()
        lin = _QuantLinear(out_features=total_out, in_features=in_f, packed=w_q, w_d=w_d, qtype="q40w")
      elif quantize_ok and eff_wd in ("q4_1", "q5", "q8") and _can_quant(total_out, in_f, eff_wd):
        raw_parts = [_quantize_raw(_read_tensor(nm, dev, dtypes.float32), eff_wd) for nm in names]
        packed = Tensor.cat(*raw_parts, dim=0).contiguous().realize()
        lin = _QuantLinear(out_features=total_out, in_features=in_f, packed=packed, qtype=eff_wd)
      else:
        w_parts = [_read_tensor(nm, dev, head.compute_dtype) for nm in names]
        w_cat = Tensor.cat(*w_parts, dim=0).contiguous().realize()
        lin = _QuantLinear(out_features=total_out, in_features=in_f, weight=w_cat, qtype="dense")
      head.vram_weight_bytes += lin.nbytes
      return lin

    def _load_param(name: str, dt=None) -> Tensor:
      t = _read_tensor(name, dev, dt if dt is not None else head.compute_dtype)
      head.vram_weight_bytes += int(t.numel()) * t.dtype.itemsize
      return t

    # Context fusion & final norm (keep 1D norms & conv bases in FP32; default fc to Q8_0 for zero tap quant loss!)
    fc_q_env = os.environ.get("NEMOCHONK_DFLASH_FC_QUANT", "q8").strip().lower()
    fc_q = resolve_dflash_weight_quant(fc_q_env) if fc_q_env else eff_wd
    if eff_wd in ("fp16", "bf16", "fp32"):
      fc_q = eff_wd
    conv_q_env = os.environ.get("NEMOCHONK_DFLASH_CONV_QUANT", "").strip().lower()
    conv_q = resolve_dflash_weight_quant(conv_q_env) if conv_q_env else eff_wd
    head.fc = _load_linear("fc.weight", quantize_ok=True, qmode_override=fc_q)
    head.hidden_norm = _load_param("hidden_norm.weight", dtypes.float32)
    head.norm = _load_param("norm.weight", dtypes.float32)

    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    layers: list[_DBlazeLayer] = []
    for i in range(cfg.num_hidden_layers):
      p = f"layers.{i}"
      attn_conv = _GroupedCausalConv(
        base_kernel=_load_param(f"{p}.attention_conv.base_kernel", dtypes.float32),
        kernel_proj=_load_linear(f"{p}.attention_conv.kernel_projection.weight", quantize_ok=True, qmode_override=conv_q),
        kernel_size=cfg.conv_kernel_size,
        group_size=cfg.conv_group_size,
        hidden_size=cfg.hidden_size,
      )
      mlp_conv = _GroupedCausalConv(
        base_kernel=_load_param(f"{p}.mlp_conv.base_kernel", dtypes.float32),
        kernel_proj=_load_linear(f"{p}.mlp_conv.kernel_projection.weight", quantize_ok=True, qmode_override=conv_q),
        kernel_size=cfg.conv_kernel_size,
        group_size=cfg.conv_group_size,
        hidden_size=cfg.hidden_size,
      )
      qkv_proj = _load_fused_linear(
        [f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight", f"{p}.self_attn.v_proj.weight"],
        quantize_ok=True,
      )
      # Contiguous [K; V] buffer when quantized avoids runtime .contiguous() inside @TinyJit on RDNA3
      kv_contig = (qkv_proj.packed is not None)
      kv_proj = qkv_proj.slice_rows(q_dim, 2 * kv_dim, contiguous=kv_contig)
      head.vram_weight_bytes += kv_proj.nbytes
      gate_up_proj = _load_fused_linear(
        [f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight"],
        quantize_ok=True,
      )
      layers.append(_DBlazeLayer(
        input_layernorm=_load_param(f"{p}.input_layernorm.weight", dtypes.float32),
        post_attention_layernorm=_load_param(f"{p}.post_attention_layernorm.weight", dtypes.float32),
        attention_conv=attn_conv,
        mlp_conv=mlp_conv,
        qkv_proj=qkv_proj,
        kv_proj=kv_proj,
        o_proj=_load_linear(f"{p}.self_attn.o_proj.weight", quantize_ok=True),
        q_norm=_load_param(f"{p}.self_attn.q_norm.weight", dtypes.float32),
        k_norm=_load_param(f"{p}.self_attn.k_norm.weight", dtypes.float32),
        gate_up_proj=gate_up_proj,
        down_proj=_load_linear(f"{p}.mlp.down_proj.weight", quantize_ok=True),
        cfg=cfg,
      ))
    head.layers = layers

    head.selector_hidden_proj = _load_linear("candidate_selector.hidden_projection.weight", quantize_ok=False)

    pred_name = "candidate_selector.predecessor_codebook"
    succ_name = "candidate_selector.successor_codebook"
    if eff_cb_dev == "cpu":
      head._codebooks_on_cpu = True
      with open(st_path, "rb") as f:
        for attr, nm in (("_cpu_pred_bf16", pred_name), ("_cpu_succ_bf16", succ_name)):
          s, e = hdr[nm]["data_offsets"]
          f.seek(data_off + s)
          raw_b = f.read(e - s)
          setattr(head, attr, raw_b)
          head.host_weight_bytes += len(raw_b)
    elif eff_cb_dev == "host":
      canon_dev = Device.canonicalize(dev)
      def _load_pinned_host_bf16(nm: str) -> tuple[Tensor, Tensor]:
        info = hdr[nm]
        s, e = info["data_offsets"]
        nbytes = e - s
        shp = tuple(int(d) for d in info["shape"])
        spec = BufferSpec(host=True, cpu_access=True, nolru=True)
        try:
          buf = Buffer(canon_dev, nbytes, options=spec, preallocate=True)
        except BlockingIOError:
          buf = Buffer(canon_dev, nbytes, options=BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True), preallocate=True)
        with open(st_path, "rb") as f:
          f.seek(data_off + s)
          if not canon_dev.startswith("NULL"):
            host_obj = getattr(buf, "host", None)
            mv = getattr(host_obj, "mv", None) if host_obj is not None else None
            if mv is not None:
              mv_b = mv.cast("B")
              got = 0
              while got < nbytes:
                r = f.readinto(mv_b[got:nbytes])
                if not r:
                  raise EOFError(f"Short read for {nm}: {got}/{nbytes}")
                got += r
            else:
              buf.copyin(memoryview(f.read(nbytes)))
        head._host_bufs.append(buf)
        head.host_weight_bytes += nbytes
        t_u16 = Tensor(UOp.from_buffer(buf, dtypes.uint16)).reshape(shp)
        return t_u16.bitcast(dtypes.bfloat16), t_u16

      cb_q_env = os.environ.get("NEMOCHONK_DFLASH_CB_QUANT", "").strip().lower()
      if cb_q_env in ("i8", "int8"):
        def _load_pinned_host_i8(nm: str) -> tuple[Tensor, Tensor]:
          info = hdr[nm]
          s, e = info["data_offsets"]
          shp = tuple(int(d) for d in info["shape"])
          n_rows, rank_d = shp[0], shp[1]
          spec = BufferSpec(host=True, cpu_access=True, nolru=True)
          def _alloc_host(nb: int) -> Buffer:
            try:
              return Buffer(canon_dev, nb, options=spec, preallocate=True)
            except BlockingIOError:
              return Buffer(canon_dev, nb, options=BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True), preallocate=True)
          buf_q = _alloc_host(n_rows * rank_d)
          buf_s = _alloc_host(n_rows * 4)
          q_mv = buf_q.host.mv.cast("B")
          s_mv = buf_s.host.mv.cast("B")
          chunk_r = 16384
          for r0 in range(0, n_rows, chunk_r):
            r1 = min(n_rows, r0 + chunk_r)
            rc = r1 - r0
            raw_u16 = disk_raw[data_off + s + r0 * rank_d * 2 : data_off + s + r1 * rank_d * 2].bitcast(dtypes.bfloat16).reshape(rc, rank_d).to(dev).float()
            amax = raw_u16.abs().max(-1, keepdim=True)
            sc = (amax / 127.0).maximum(1e-12)
            q = (raw_u16 / sc).round().clamp(-127.0, 127.0).cast(dtypes.int8).bitcast(dtypes.uint8).contiguous()
            sc_f = sc.squeeze(-1).cast(dtypes.float32).contiguous()
            qb = bytes(q.to("CPU").realize().data().cast("B"))
            sb = bytes(sc_f.to("CPU").realize().data().cast("B"))
            q_mv[r0 * rank_d : r1 * rank_d] = qb
            s_mv[r0 * 4 : r1 * 4] = sb
          head._host_bufs.extend([buf_q, buf_s])
          head.host_weight_bytes += n_rows * rank_d + n_rows * 4
          return (
            Tensor(UOp.from_buffer(buf_q, dtypes.int8)).reshape(shp),
            Tensor(UOp.from_buffer(buf_s, dtypes.float32)).reshape(n_rows),
          )
        p_i8, p_sc = _load_pinned_host_i8(pred_name)
        s_i8, s_sc = _load_pinned_host_i8(succ_name)
        head._cb_i8 = (p_i8, p_sc, s_i8, s_sc)
        head.predecessor_codebook = p_i8
        head.successor_codebook = s_i8
      else:
        head.predecessor_codebook, head._pred_cb_u16 = _load_pinned_host_bf16(pred_name)
        head.successor_codebook, head._succ_cb_u16 = _load_pinned_host_bf16(succ_name)
    else:
      cb_dt = head.compute_dtype
      head.predecessor_codebook = _read_tensor(pred_name, dev, cb_dt)
      head.successor_codebook = _read_tensor(succ_name, dev, cb_dt)
      head.vram_weight_bytes += (
        int(head.predecessor_codebook.numel()) * cb_dt.itemsize
        + int(head.successor_codebook.numel()) * cb_dt.itemsize
      )

    if verbose:
      print(
        f"[DBlaze-V2] Loaded {model_dir.name} ({eff_wd}, cb={eff_cb_dev}, W={head.kv_window}): "
        f"VRAM={head.vram_weight_bytes/1048576:.1f} MiB weights + {head.kv_cache_bytes/1048576:.1f} MiB KV = "
        f"{(head.vram_weight_bytes+head.kv_cache_bytes)/1048576:.1f} MiB | "
        f"Host={head.host_weight_bytes/1048576:.1f} MiB",
        flush=True,
      )
    return head

  # -------------------------------------------------------------------------
  # Context KV Materialization (Prefill & Decode Commit)
  # -------------------------------------------------------------------------

  def _rope_cos_sin(self, positions: Tensor) -> tuple[Tensor, Tensor]:
    t_n = int(positions.shape[0])
    if (
      _launch_multi is not None
      and bool(_HIP_PREAMBLE)
      and 1 <= t_n <= 16
      and int(self.inv_freq.shape[0]) == 64
      and _df_rdna3_ok(str(self.device))
    ):
      return rdna3_nemochonk_rope_cs(positions, self.inv_freq)
    freqs = positions.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
    return freqs.cos().reshape(1, 1, t_n, -1), freqs.sin().reshape(1, 1, t_n, -1)

  def _project_context_hidden(self, target_hiddens: Tensor) -> Tensor:
    assert self.fc is not None and self.hidden_norm is not None
    x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
    return _rms_norm(self.fc(x), self.hidden_norm, self.cfg.rms_norm_eps)

  def prefill_context(self, target_hiddens: Tensor, start_pos: int) -> None:
    """Append prefill chunk of target 5-layer hidden states ``[1, N, 15360]`` at ``[start_pos..start_pos+N-1]``."""
    x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
    n = int(x.shape[1])
    if n == 0:
      return
    if n > self.kv_window:
      drop = n - self.kv_window
      x = x[:, drop:, :].contiguous()
      start_pos += drop
      n = self.kv_window

    ctx_h = self._project_context_hidden(x)
    pos_t = Tensor(list(range(start_pos, start_pos + n)), dtype=dtypes.int32, device=self.device).realize()
    cos, sin = self._rope_cos_sin(pos_t)
    no_rope_set = set(self.cfg.no_rope_layers)
    cos_id = Tensor.ones(*cos.shape, dtype=dtypes.float32, device=self.device) if no_rope_set else None
    sin_id = Tensor.zeros(*sin.shape, dtype=dtypes.float32, device=self.device) if no_rope_set else None

    assert self.cache_pos is not None
    s0 = start_pos % self.kv_window
    updates: list[Tensor] = []
    if s0 + n <= self.kv_window:
      for l_idx, layer in enumerate(self.layers):
        c_l, s_l = (cos_id, sin_id) if (l_idx in no_rope_set) else (cos, sin)
        k, v = layer.project_context_kv(ctx_h, c_l, s_l)
        updates.append(self.cache_k[l_idx][:, :, s0 : s0 + n, :].assign(k.cast(self.compute_dtype)))
        updates.append(self.cache_v[l_idx][:, :, s0 : s0 + n, :].assign(v.cast(self.compute_dtype)))
      updates.append(self.cache_pos[s0 : s0 + n].assign(pos_t))
    else:
      n1 = self.kv_window - s0
      n2 = n - n1
      for l_idx, layer in enumerate(self.layers):
        c_l, s_l = (cos_id, sin_id) if (l_idx in no_rope_set) else (cos, sin)
        k, v = layer.project_context_kv(ctx_h, c_l, s_l)
        k, v = k.cast(self.compute_dtype), v.cast(self.compute_dtype)
        updates.append(self.cache_k[l_idx][:, :, s0 : self.kv_window, :].assign(k[:, :, :n1, :]))
        updates.append(self.cache_k[l_idx][:, :, 0:n2, :].assign(k[:, :, n1:, :]))
        updates.append(self.cache_v[l_idx][:, :, s0 : self.kv_window, :].assign(v[:, :, :n1, :]))
        updates.append(self.cache_v[l_idx][:, :, 0:n2, :].assign(v[:, :, n1:, :]))
      updates.append(self.cache_pos[s0 : self.kv_window].assign(pos_t[:n1]))
      updates.append(self.cache_pos[0:n2].assign(pos_t[n1:]))
    Tensor.realize(*updates)
    self.ctx_len = max(self.ctx_len, start_pos + n)

  def _get_commit_jit(self, max_t: int) -> TinyJit:
    jit = self._commit_jits.get(max_t)
    if jit is not None:
      return jit
    self._static_ncommit_uop[max_t] = UOp.variable(f"nc_df_ncommit_{max_t}", 1, max_t)
    w = self.kv_window
    ar_t = Tensor.arange(max_t, dtype=dtypes.int32).to(self.device).realize()

    use_fused_kv = (
      _df_rdna3_kv_scatter is not None
      and _df_rdna3_rmsnorm_f16 is not None
      and self.cfg.head_dim == 128
      and _df_rdna3_ok(str(self.device))
    )
    no_rope_set = set(self.cfg.no_rope_layers)
    cos_id_max = Tensor.ones(1, 1, max_t, self.cfg.head_dim // 2, dtype=dtypes.float32, device=self.device).realize() if no_rope_set else None
    sin_id_max = Tensor.zeros(1, 1, max_t, self.cfg.head_dim // 2, dtype=dtypes.float32, device=self.device).realize() if no_rope_set else None

    if use_fused_kv:
      @TinyJit
      def _commit_fn_fused(target_hiddens: Tensor, sp: UOp, sp_t: Tensor, nc_t: Tensor) -> tuple[Tensor, ...]:
        assert self.fc is not None and self.hidden_norm is not None and self.cache_pos is not None
        x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
        _, ctx_h = _df_rdna3_rmsnorm_f16(self.fc(x), self.hidden_norm, eps=self.cfg.rms_norm_eps)
        pos_full = Tensor(sp, dtype=dtypes.int32, device=self.device) + ar_t
        cos, sin = self._rope_cos_sin(pos_full)
        updates: list[Tensor] = []
        for l_idx, layer in enumerate(self.layers):
          c_l, s_l = (cos_id_max, sin_id_max) if (l_idx in no_rope_set) else (cos, sin)
          kv = layer.kv_proj(ctx_h)
          res = _df_rdna3_kv_scatter(
            self.cache_k[l_idx], self.cache_v[l_idx], kv, layer.k_norm, c_l, s_l, sp_t, nc_t,
            cache_pos=(self.cache_pos if l_idx == 0 else None), eps=self.cfg.rms_norm_eps,
          )
          updates.extend(res)
        return tuple(updates)

      self._commit_jits[max_t] = _commit_fn_fused
      self._commit_jit_fused[max_t] = True
      return _commit_fn_fused

    ar_w = Tensor.arange(w, dtype=dtypes.int32).to(self.device).realize()

    @TinyJit
    def _commit_fn(target_hiddens: Tensor, sp: UOp, nc: UOp) -> Tensor:
      ctx_h = self._project_context_hidden(target_hiddens)
      pos_full = Tensor(sp, dtype=dtypes.int32, device=self.device) + ar_t
      cos, sin = self._rope_cos_sin(pos_full)
      sp_mod = Tensor(sp, dtype=dtypes.int32, device=self.device) % w
      nc_t = Tensor(nc, dtype=dtypes.int32, device=self.device)
      rel = (ar_w - sp_mod + w) % w
      valid = rel < nc_t
      g_idx = rel.minimum(max_t - 1)
      assert self.cache_pos is not None
      pos_upd = self.cache_pos.assign(valid.where(Tensor(sp, dtype=dtypes.int32, device=self.device) + rel, self.cache_pos))
      valid_4d = valid.reshape(1, 1, w, 1)
      updates: list[Tensor] = [pos_upd]
      for l_idx, layer in enumerate(self.layers):
        c_l, s_l = (cos_id_max, sin_id_max) if (l_idx in no_rope_set) else (cos, sin)
        k, v = layer.project_context_kv(ctx_h, c_l, s_l)
        k, v = k.cast(self.compute_dtype), v.cast(self.compute_dtype)
        updates.append(self.cache_k[l_idx].assign(valid_4d.where(k[:, :, g_idx, :], self.cache_k[l_idx])))
        updates.append(self.cache_v[l_idx].assign(valid_4d.where(v[:, :, g_idx, :], self.cache_v[l_idx])))
      Tensor.realize(*updates)
      return self.cache_pos

    self._commit_jits[max_t] = _commit_fn
    self._commit_jit_fused[max_t] = False
    return _commit_fn

  def commit_context(self, target_hiddens: Tensor, start_pos: int, n_commit: int) -> None:
    """Commit the first ``n_commit`` verified rows of ``target_hiddens [1, T, 15360]`` at ``start_pos``."""
    x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
    max_t = int(x.shape[1])
    if n_commit <= 0:
      return
    assert n_commit <= max_t, f"n_commit={n_commit} > target_hiddens.shape[1]={max_t}"
    if not x.uop.is_realized:
      x = x.contiguous().realize()
    jit = self._get_commit_jit(max_t)
    sp_u = self._static_pos_uop.bind(int(start_pos))
    if self._commit_jit_fused.get(max_t, False):
      sp_t = self._commit_sp_buf.write([int(start_pos)])
      nc_t = self._commit_nc_buf.write([int(n_commit)])
      jit(x, sp_u, sp_t, nc_t)
    else:
      nc_u = self._static_ncommit_uop[max_t].bind(int(n_commit))
      jit(x, sp_u, nc_u)
    self.ctx_len = start_pos + n_commit

  def _get_commit_tree_jit(self, max_t: int) -> TinyJit:
    jit = self._commit_tree_jits.get(max_t)
    if jit is not None:
      return jit
    w = self.kv_window
    n_steps = min(max_t, 8)
    ar_step = Tensor.arange(n_steps, dtype=dtypes.int32).to(self.device).realize()

    use_fused = (
      _df_rdna3_kv_scatter_tree is not None
      and _df_rdna3_rmsnorm_f16 is not None
      and self.cfg.head_dim == 128
      and _df_rdna3_ok(str(self.device))
    )
    no_rope_set = set(self.cfg.no_rope_layers)
    cos_id_step = Tensor.ones(1, 1, n_steps, self.cfg.head_dim // 2, dtype=dtypes.float32, device=self.device).realize() if no_rope_set else None
    sin_id_step = Tensor.zeros(1, 1, n_steps, self.cfg.head_dim // 2, dtype=dtypes.float32, device=self.device).realize() if no_rope_set else None
    if use_fused:
      @TinyJit
      def _commit_tree_fused(target_hiddens: Tensor, sp: UOp, sp_t: Tensor, commit_meta: Tensor) -> tuple[Tensor, ...]:
        assert self.fc is not None and self.hidden_norm is not None and self.cache_pos is not None
        x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
        _, ctx_h = _df_rdna3_rmsnorm_f16(self.fc(x), self.hidden_norm, eps=self.cfg.rms_norm_eps)
        pos_full = Tensor(sp, dtype=dtypes.int32, device=self.device) + ar_step
        cos, sin = self._rope_cos_sin(pos_full)
        updates: list[Tensor] = []
        for l_idx, layer in enumerate(self.layers):
          c_l, s_l = (cos_id_step, sin_id_step) if (l_idx in no_rope_set) else (cos, sin)
          kv = layer.kv_proj(ctx_h)
          res = _df_rdna3_kv_scatter_tree(
            self.cache_k[l_idx], self.cache_v[l_idx], kv, layer.k_norm, c_l, s_l, sp_t, commit_meta,
            cache_pos=(self.cache_pos if l_idx == 0 else None), eps=self.cfg.rms_norm_eps,
          )
          updates.extend(res)
        return tuple(updates)

      self._commit_tree_jits[max_t] = _commit_tree_fused
      self._commit_tree_jit_fused[max_t] = True
      return _commit_tree_fused

    ar_w = Tensor.arange(w, dtype=dtypes.int32).to(self.device).realize()
    shifts_u32 = Tensor([4 * i for i in range(n_steps)], dtype=dtypes.uint32, device=self.device).realize()

    @TinyJit
    def _commit_tree_fallback(target_hiddens: Tensor, sp: UOp, sp_t: Tensor, commit_meta: Tensor) -> Tensor:
      cm = commit_meta.bitcast(dtypes.uint32) if commit_meta.dtype == dtypes.int32 else commit_meta.cast(dtypes.uint32)
      win_len_t = cm[0].cast(dtypes.int32)
      src_idx = ((cm[1] >> shifts_u32) & 0xF).cast(dtypes.int32).minimum(max_t - 1)
      x = target_hiddens if target_hiddens.ndim == 3 else target_hiddens.unsqueeze(0)
      ctx_h = self._project_context_hidden(x[:, src_idx, :])
      pos_full = Tensor(sp, dtype=dtypes.int32, device=self.device) + ar_step
      cos, sin = self._rope_cos_sin(pos_full)
      sp_mod = Tensor(sp, dtype=dtypes.int32, device=self.device) % w
      rel = (ar_w - sp_mod + w) % w
      valid = rel < win_len_t
      g_idx = rel.minimum(n_steps - 1)
      assert self.cache_pos is not None
      pos_upd = self.cache_pos.assign(valid.where(Tensor(sp, dtype=dtypes.int32, device=self.device) + rel, self.cache_pos))
      valid_4d = valid.reshape(1, 1, w, 1)
      updates: list[Tensor] = [pos_upd]
      for l_idx, layer in enumerate(self.layers):
        c_l, s_l = (cos_id_step, sin_id_step) if (l_idx in no_rope_set) else (cos, sin)
        k, v = layer.project_context_kv(ctx_h, c_l, s_l)
        k, v = k.cast(self.compute_dtype), v.cast(self.compute_dtype)
        updates.append(self.cache_k[l_idx].assign(valid_4d.where(k[:, :, g_idx, :], self.cache_k[l_idx])))
        updates.append(self.cache_v[l_idx].assign(valid_4d.where(v[:, :, g_idx, :], self.cache_v[l_idx])))
      Tensor.realize(*updates)
      return self.cache_pos

    self._commit_tree_jits[max_t] = _commit_tree_fallback
    self._commit_tree_jit_fused[max_t] = False
    return _commit_tree_fallback

  def commit_decode_tree(
    self,
    aux_verify: Tensor,
    dflash_pos: int,
    commit_meta_buf: Tensor,
    *,
    win_len: int | None = None,
  ) -> None:
    """Gather & commit the winning DDTree path from ``aux_verify [1, T_tree, 15360]``."""
    x = aux_verify if aux_verify.ndim == 3 else aux_verify.unsqueeze(0)
    max_t = int(x.shape[1])
    if not x.uop.is_realized:
      x = x.contiguous().realize()
    cm = commit_meta_buf
    if str(cm.device) != str(self.device):
      cm = cm.to(self.device).contiguous().realize()
    elif not cm.uop.is_realized:
      cm = cm.contiguous().realize()
    jit = self._get_commit_tree_jit(max_t)
    sp_u = self._static_pos_uop.bind(int(dflash_pos))
    sp_t = self._commit_sp_buf.write([int(dflash_pos)])
    jit(x, sp_u, sp_t, cm)
    if win_len is not None:
      self.ctx_len = int(dflash_pos) + int(win_len)

  # -------------------------------------------------------------------------
  # Draft Backbone Forward (block_size=16, is_causal=False, Sliding Window 2048)
  # -------------------------------------------------------------------------

  def forward_backbone(self, block_embeds: Tensor, pos: int | UOp, *, drop_first: bool = False) -> Tensor:
    """Run the 5-layer DBlaze-V2 backbone on ``block_embeds [1, T_blk, 3072]`` at ``pos..pos+T_blk-1``."""
    cfg = self.cfg
    bsz = int(block_embeds.shape[1])
    assert 1 <= bsz <= cfg.block_size
    assert self.cache_pos is not None and self.norm is not None

    ar_b = Tensor.arange(bsz, dtype=dtypes.int32).to(self.device)
    q_pos = (Tensor(pos, dtype=dtypes.int32, device=self.device) + ar_b) if isinstance(pos, UOp) else Tensor.arange(int(pos), int(pos) + bsz, dtype=dtypes.int32).to(self.device)
    cos, sin = self._rope_cos_sin(q_pos)
    eff_win = min(cfg.sliding_window, self.kv_window)

    no_rope_set = set(cfg.no_rope_layers)
    cos_id = Tensor.ones(1, 1, bsz, cfg.head_dim // 2, dtype=dtypes.float32, device=self.device) if no_rope_set else None
    sin_id = Tensor.zeros(1, 1, bsz, cfg.head_dim // 2, dtype=dtypes.float32, device=self.device) if no_rope_set else None

    use_fused = (
      _launch_multi is not None
      and bool(_HIP_PREAMBLE)
      and _df_rdna3_rmsnorm_f16 is not None
      and _df_rdna3_qkv_norm_rope is not None
      and _df_rdna3_swiglu_f16 is not None
      and cfg.head_dim == 128
      and cfg.conv_kernel_size in (2, 4)
      and cfg.hidden_size % 512 == 0
      and 1 <= bsz <= 16
      and _df_rdna3_ok(str(self.device))
    )
    if use_fused:
      x, h = _df_rdna3_rmsnorm_f16(block_embeds, self.layers[0].input_layernorm, eps=cfg.rms_norm_eps)
      n_layers = len(self.layers)
      for l_idx, layer in enumerate(self.layers):
        c_l, s_l = (cos_id, sin_id) if (l_idx in no_rope_set) else (cos, sin)
        is_full = (l_idx < len(cfg.layer_types) and cfg.layer_types[l_idx] == "full_attention")
        l_win = self.kv_window if is_full else eff_win
        attn_coeffs = layer.attention_conv.kernel_proj(h)
        h_att = rdna3_nemochonk_conv_prep(
          h, attn_coeffs, layer.attention_conv.base0_f32, cfg.conv_group_size, cfg.conv_kernel_size,
        )
        qkv = layer.qkv_proj(h_att)
        q, kb, vb = _df_rdna3_qkv_norm_rope(
          qkv, layer.q_norm, layer.k_norm, c_l, s_l,
          hq=cfg.num_attention_heads, hkv=cfg.num_key_value_heads, hd=cfg.head_dim, eps=cfg.rms_norm_eps,
        )
        attn_out = rdna3_nemochonk_dflash_attn(
          q, kb, vb, self.cache_k[l_idx], self.cache_v[l_idx], self.cache_pos, q_pos,
          eff_win=l_win, is_causal=cfg.is_causal, out_f16=True,
        )
        attn_out = layer.o_proj(attn_out)
        x, h = rdna3_nemochonk_conv_res_rmsnorm(
          x, attn_out, attn_coeffs, layer.attention_conv.base1_f32, layer.post_attention_layernorm,
          group_size=cfg.conv_group_size, kernel_size=cfg.conv_kernel_size, eps=cfg.rms_norm_eps, out_f16=True,
        )
        mlp_coeffs = layer.mlp_conv.kernel_proj(h)
        h_mlp = rdna3_nemochonk_conv_prep(
          h, mlp_coeffs, layer.mlp_conv.base0_f32, cfg.conv_group_size, cfg.conv_kernel_size,
        )
        if (
          layer.gate_up_proj.qtype == "q4_1"
          and layer.gate_up_proj.packed is not None
          and cfg.hidden_size % 256 == 0
          and cfg.intermediate_size % 4 == 0
        ):
          mlp_act = rdna3_nemochonk_q4_1_swiglu(
            h_mlp, layer.gate_up_proj.packed, cfg.intermediate_size, cfg.hidden_size,
          )
        else:
          gu = layer.gate_up_proj(h_mlp)
          mlp_act = _df_rdna3_swiglu_f16(gu, cfg.intermediate_size)
        mlp_out = layer.down_proj(mlp_act)
        is_last = (l_idx + 1 == n_layers)
        next_norm = self.norm if is_last else self.layers[l_idx + 1].input_layernorm
        do_drop = (is_last and drop_first and bsz > 1)
        x, h = rdna3_nemochonk_conv_res_rmsnorm(
          x, mlp_out, mlp_coeffs, layer.mlp_conv.base1_f32, next_norm,
          group_size=cfg.conv_group_size, kernel_size=cfg.conv_kernel_size, eps=cfg.rms_norm_eps,
          out_f16=(True if do_drop else (not is_last)),
          drop_first=do_drop,
        )
      return h

    # Pure-TinyGrad attention mask over [cache_pos (W) || q_pos (bsz)]
    k_pos_all = self.cache_pos.cat(q_pos, dim=0)        # [W + bsz]
    dist = q_pos.unsqueeze(1) - k_pos_all.unsqueeze(0)  # [bsz, W + bsz]
    if cfg.is_causal:
      allowed = (dist >= 0) & (dist < eff_win)
    else:
      # Bidirectional within draft block + sliding-window over cached context
      is_blk = Tensor.zeros(self.kv_window, dtype=dtypes.bool, device=self.device).cat(
        Tensor.ones(bsz, dtype=dtypes.bool, device=self.device), dim=0
      ).unsqueeze(0)
      allowed = is_blk | ((dist >= 0) & (dist < eff_win))
    attn_bias = allowed.where(0.0, -1e9).cast(dtypes.float32).reshape(1, 1, 1, bsz, self.kv_window + bsz)

    x = block_embeds.cast(self.compute_dtype)
    for l_idx, layer in enumerate(self.layers):
      c_l, s_l = (cos_id, sin_id) if (l_idx in no_rope_set) else (cos, sin)
      is_full = (l_idx < len(cfg.layer_types) and cfg.layer_types[l_idx] == "full_attention")
      l_win = self.kv_window if is_full else eff_win
      x = layer.forward(
        x, c_l, s_l, self.cache_k[l_idx], self.cache_v[l_idx], attn_bias,
        cache_pos=self.cache_pos, q_pos=q_pos, eff_win=l_win,
      )
    out = _rms_norm(x, self.norm, cfg.rms_norm_eps)
    return out[:, 1:, :].contiguous() if (drop_first and bsz > 1) else out

  # -------------------------------------------------------------------------
  # CandidateSelector (GPU/Host Tensor Path & Zero-VRAM CPU Path)
  # -------------------------------------------------------------------------

  def _transform_unary_logits(self, logits_f32: Tensor) -> Tensor:
    out = logits_f32
    if self.cfg.output_multiplier != 1.0:
      out = out * self.cfg.output_multiplier
    if self.cfg.final_logit_softcapping is not None:
      cap = self.cfg.final_logit_softcapping
      out = (out / cap).tanh() * cap
    return out

  def _selector_walk_gpu(
    self,
    pred_hidden: Tensor,
    candidate_ids: Tensor,
    unary_logits: Tensor,
    anchor_token: Tensor,
    *,
    greedy: bool,
    temperature: Tensor | None = None,
    rng_u: Tensor | None = None,
    pack_out: bool = False,
  ) -> tuple[Tensor, Tensor | None]:
    assert self.selector_hidden_proj is not None
    assert self.predecessor_codebook is not None and self.successor_codebook is not None
    k_slots = int(candidate_ids.shape[0])
    top_k = self.cfg.selector_top_k
    cb_dev = str(self.predecessor_codebook.device)

    h_proj = self.selector_hidden_proj(pred_hidden.reshape(k_slots, self.cfg.hidden_size)).float()

    if (
      _df_rdna3_selector is not None
      and self.cfg.selector_rank == 256
      and self.predecessor_codebook.dtype == dtypes.bfloat16
      and self.successor_codebook.dtype == dtypes.bfloat16
      and Device.canonicalize(cb_dev) == Device.canonicalize(str(self.device))
      and _df_rdna3_ok(str(self.device))
    ):
      pcb_in = self._pred_cb_u16 if self._pred_cb_u16 is not None else self.predecessor_codebook
      scb_in = self._succ_cb_u16 if self._succ_cb_u16 is not None else self.successor_codebook
      return _df_rdna3_selector(
        h_proj, candidate_ids, unary_logits, pcb_in, scb_in, anchor_token,
        greedy=greedy, temp_t=temperature, rng_u=rng_u, pack_out=pack_out,
      )

    cand_on_cb = candidate_ids.to(cb_dev) if str(candidate_ids.device) != cb_dev else candidate_ids
    succ_keys = self.successor_codebook[cand_on_cb].to(self.device).float()  # [K, top_k, R]

    pred_tok = anchor_token.reshape(1)
    chosen_toks: list[Tensor] = []
    q_rows_list: list[Tensor] = []
    tril_k = None if greedy else Tensor.ones(top_k, top_k, dtype=dtypes.float32, device=self.device).tril()

    for e in range(k_slots):
      pt_cb = pred_tok.to(cb_dev) if str(pred_tok.device) != cb_dev else pred_tok
      pred_vec = self.predecessor_codebook[pt_cb].to(self.device).float()
      ctx = pred_vec * h_proj[e : e + 1]
      trans = (ctx.unsqueeze(1) * succ_keys[e : e + 1]).sum(-1).squeeze(0)
      scores_e = unary_logits[e] + trans
      if greedy:
        sel_idx = scores_e.argmax()
        pred_tok = candidate_ids[e, sel_idx].reshape(1)
        chosen_toks.append(pred_tok)
      else:
        assert temperature is not None and rng_u is not None and tril_k is not None
        q_e = (scores_e / temperature.clamp(min_=1e-5)).softmax(-1)
        cdf = (tril_k * q_e.unsqueeze(0)).sum(-1)
        sel_idx = (rng_u[e] >= cdf).cast(dtypes.int32).sum().minimum(top_k - 1)
        pred_tok = candidate_ids[e, sel_idx].reshape(1)
        chosen_toks.append(pred_tok)
        q_rows_list.append(q_e.unsqueeze(0))

    draft_tokens = Tensor.cat(*chosen_toks, dim=0)
    q_rows = Tensor.cat(*q_rows_list, dim=0) if not greedy else None
    return draft_tokens, q_rows

  def _cpu_read_bf16_row(self, buf: bytes, row_idx: int) -> list[float]:
    r = self.cfg.selector_rank
    off = row_idx * r * 2
    u16 = struct.unpack_from(f"<{r}H", buf, off)
    u32 = array.array("I", (v << 16 for v in u16))
    return list(struct.unpack(f"<{r}f", u32.tobytes()))

  def _selector_walk_cpu(
    self,
    h_proj_list: list[list[float]],
    cand_ids_list: list[list[int]],
    unary_list: list[list[float]],
    anchor_id: int,
    *,
    greedy: bool,
    temperature: float = 1.0,
    rng_u: list[float] | None = None,
  ) -> tuple[list[int], list[list[float]] | None]:
    assert self._cpu_pred_bf16 is not None and self._cpu_succ_bf16 is not None
    k_slots = len(cand_ids_list)
    top_k = self.cfg.selector_top_k
    pred_id = int(anchor_id)
    chosen: list[int] = []
    q_rows: list[list[float]] = []

    for e in range(k_slots):
      p_vec = self._cpu_read_bf16_row(self._cpu_pred_bf16, pred_id)
      hp = h_proj_list[e]
      ctx = [a * b for a, b in zip(p_vec, hp)]
      scores_e: list[float] = []
      for c in range(top_k):
        s_vec = self._cpu_read_bf16_row(self._cpu_succ_bf16, cand_ids_list[e][c])
        scores_e.append(unary_list[e][c] + sum(a * b for a, b in zip(ctx, s_vec)))
      if greedy:
        best_c = max(range(top_k), key=lambda c: scores_e[c])
        pred_id = cand_ids_list[e][best_c]
        chosen.append(pred_id)
      else:
        assert rng_u is not None
        t_eff = max(float(temperature), 1e-5)
        mx = max(scores_e)
        exps = [math.exp((s - mx) / t_eff) for s in scores_e]
        z = sum(exps)
        probs = [v / z for v in exps]
        u = float(rng_u[e])
        cdf = 0.0
        sel_c = top_k - 1
        for c, pv in enumerate(probs):
          cdf += pv
          if u < cdf:
            sel_c = c
            break
        pred_id = cand_ids_list[e][sel_c]
        chosen.append(pred_id)
        q_rows.append(probs)
    return chosen, (None if greedy else q_rows)

  def _make_codebook_views(self) -> tuple[Any, Any]:
    """Return indexable row views for CPU or TinyGrad Tensor codebooks."""
    if self._codebooks_on_cpu:
      assert self._cpu_pred_bf16 is not None and self._cpu_succ_bf16 is not None
      class _CpuCbView:
        def __init__(self, head: "NemoChonkDFlash2Head", raw: bytes):
          self._h, self._raw = head, raw
        def __getitem__(self, idx: int) -> list[float]:
          return self._h._cpu_read_bf16_row(self._raw, int(idx))
      return _CpuCbView(self, self._cpu_pred_bf16), _CpuCbView(self, self._cpu_succ_bf16)

    assert self.predecessor_codebook is not None and self.successor_codebook is not None
    class _TensorCbView:
      def __init__(self, cb: Tensor):
        self._cb = cb
        self._cache: dict[int, list[float]] = {}
      def __getitem__(self, idx: int) -> list[float]:
        ii = int(idx)
        v = self._cache.get(ii)
        if v is None:
          v = [float(x) for x in self._cb[ii].float().tolist()]
          self._cache[ii] = v
        return v
    return _TensorCbView(self.predecessor_codebook), _TensorCbView(self.successor_codebook)

  # -------------------------------------------------------------------------
  # Public Single-Pass Linear Draft API (verify_k in 1..15)
  # -------------------------------------------------------------------------

  def _get_draft_greedy_jit(self, verify_k: int) -> TinyJit:
    jit = self._draft_greedy_jits.get(verify_k)
    if jit is not None:
      return jit
    assert self._embed_fn is not None and self._lm_head_fn is not None and self.selector_hidden_proj is not None
    top_k = self.cfg.selector_top_k
    # For is_causal=False (NemoChonk B-Line DBlaze-V2), ALWAYS run full block_size=16!
    eff_bsz = (verify_k + 1) if self.cfg.is_causal else self.cfg.block_size
    mask_row = self._embed_fn(Tensor([[self.cfg.mask_token_id]], dtype=dtypes.int32, device=self.device))
    mask_tail = mask_row.expand(1, eff_bsz - 1, int(mask_row.shape[-1])).contiguous().realize()

    if self._codebooks_on_cpu:
      @TinyJit
      def _run_cpu_cb(anchor_t: Tensor, sp: UOp) -> tuple[Tensor, Tensor, Tensor]:
        anchor_emb = self._embed_fn(anchor_t.reshape(1, 1))
        blk_emb = anchor_emb.cat(mask_tail, dim=1)
        h_all = self.forward_backbone(blk_emb, sp)
        pred_h = h_all[:, 1 : 1 + verify_k, :].contiguous()
        logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
        unary_vals, cand_ids = _exact_topk_2d(logits, top_k)
        h_proj = self.selector_hidden_proj(pred_h.reshape(verify_k, self.cfg.hidden_size)).float()
        return cand_ids.contiguous(), unary_vals.contiguous(), h_proj.contiguous()

      self._draft_greedy_jits[verify_k] = _run_cpu_cb
      return _run_cpu_cb

    @TinyJit
    def _run_gpu_cb(anchor_t: Tensor, sp: UOp) -> Tensor:
      anchor_emb = self._embed_fn(anchor_t.reshape(1, 1))
      blk_emb = anchor_emb.cat(mask_tail, dim=1)
      if eff_bsz == verify_k + 1:
        pred_h = self.forward_backbone(blk_emb, sp, drop_first=True)
      else:
        h_all = self.forward_backbone(blk_emb, sp)
        pred_h = h_all[:, 1 : 1 + verify_k, :].contiguous()
      if self._q40_lm_head is not None and _launch_multi is not None and bool(_HIP_PREAMBLE) and _df_rdna3_ok(str(self.device)):
        w_q, w_d, vmap, v_s = self._q40_lm_head
        logits_f16, bmax_f32 = rdna3_nemochonk_q40_wmma_lmhead_bmax(pred_h, w_q, w_d, v_s)
        raw_vals, cand_ids = rdna3_nemochonk_top32_f16_mapped(logits_f16, bmax_f32, vmap, top_k=top_k)
        unary_vals = self._transform_unary_logits(raw_vals)
      else:
        logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
        unary_vals, cand_ids = _exact_topk_2d(logits, top_k)
      draft_toks, _ = self._selector_walk_gpu(pred_h, cand_ids, unary_vals, anchor_t, greedy=True)
      return draft_toks.contiguous()

    self._draft_greedy_jits[verify_k] = _run_gpu_cb
    return _run_gpu_cb

  def _get_draft_stoch_jit(self, verify_k: int) -> TinyJit:
    jit = self._draft_stoch_jits.get(verify_k)
    if jit is not None:
      return jit
    assert self._embed_fn is not None and self._lm_head_fn is not None and self.selector_hidden_proj is not None
    if self._codebooks_on_cpu:
      return self._get_draft_greedy_jit(verify_k)
    top_k = self.cfg.selector_top_k
    eff_bsz = (verify_k + 1) if self.cfg.is_causal else self.cfg.block_size
    mask_row = self._embed_fn(Tensor([[self.cfg.mask_token_id]], dtype=dtypes.int32, device=self.device))
    mask_tail = mask_row.expand(1, eff_bsz - 1, int(mask_row.shape[-1])).contiguous().realize()

    @TinyJit
    def _run_gpu_cb_stoch(anchor_t: Tensor, sp: UOp, temp_t: Tensor, u_t: Tensor) -> Tensor:
      anchor_emb = self._embed_fn(anchor_t.reshape(1, 1))
      blk_emb = anchor_emb.cat(mask_tail, dim=1)
      if eff_bsz == verify_k + 1:
        pred_h = self.forward_backbone(blk_emb, sp, drop_first=True)
      else:
        h_all = self.forward_backbone(blk_emb, sp)
        pred_h = h_all[:, 1 : 1 + verify_k, :].contiguous()
      if self._q40_lm_head is not None and _launch_multi is not None and bool(_HIP_PREAMBLE) and _df_rdna3_ok(str(self.device)):
        w_q, w_d, vmap, v_s = self._q40_lm_head
        logits_f16, bmax_f32 = rdna3_nemochonk_q40_wmma_lmhead_bmax(pred_h, w_q, w_d, v_s)
        raw_vals, cand_ids = rdna3_nemochonk_top32_f16_mapped(logits_f16, bmax_f32, vmap, top_k=top_k)
        unary_vals = self._transform_unary_logits(raw_vals)
      else:
        logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
        unary_vals, cand_ids = _exact_topk_2d(logits, top_k)
      can_pack = (
        _df_rdna3_selector is not None
        and self.cfg.selector_rank == 256
        and self.predecessor_codebook is not None
        and self.successor_codebook is not None
        and self.predecessor_codebook.dtype == dtypes.bfloat16
        and self.successor_codebook.dtype == dtypes.bfloat16
        and Device.canonicalize(str(self.predecessor_codebook.device)) == Device.canonicalize(str(self.device))
        and _df_rdna3_ok(str(self.device))
      )
      draft_toks, q_rows = self._selector_walk_gpu(
        pred_h, cand_ids, unary_vals, anchor_t,
        greedy=False, temperature=temp_t, rng_u=u_t, pack_out=can_pack,
      )
      if can_pack:
        return draft_toks
      assert q_rows is not None
      return Tensor.cat(draft_toks.reshape(-1), cand_ids.reshape(-1), q_rows.bitcast(dtypes.int32).reshape(-1), dim=0).contiguous()

    self._draft_stoch_jits[verify_k] = _run_gpu_cb_stoch
    return _run_gpu_cb_stoch

  def _get_draft_greedy_conf_jit(self, verify_k: int) -> TinyJit:
    """Single-pass greedy drafter returning `(draft_toks, cand_ids, q_rows)` for confidence-gated `dynamic_k`."""
    if not hasattr(self, "_draft_greedy_conf_jits"):
      self._draft_greedy_conf_jits: dict[int, TinyJit] = {}
    jit = self._draft_greedy_conf_jits.get(verify_k)
    if jit is not None:
      return jit
    assert self._embed_fn is not None and self._lm_head_fn is not None and self.selector_hidden_proj is not None
    if self._codebooks_on_cpu:
      return self._get_draft_greedy_jit(verify_k)
    top_k = self.cfg.selector_top_k
    eff_bsz = (verify_k + 1) if self.cfg.is_causal else self.cfg.block_size
    mask_row = self._embed_fn(Tensor([[self.cfg.mask_token_id]], dtype=dtypes.int32, device=self.device))
    mask_tail = mask_row.expand(1, eff_bsz - 1, int(mask_row.shape[-1])).contiguous().realize()
    pcb_in = self._pred_cb_u16 if self._pred_cb_u16 is not None else self.predecessor_codebook
    scb_in = self._succ_cb_u16 if self._succ_cb_u16 is not None else self.successor_codebook
    assert pcb_in is not None and scb_in is not None

    @TinyJit
    def _run_greedy_conf(anchor_t: Tensor, sp: UOp) -> Tensor:
      anchor_emb = self._embed_fn(anchor_t.reshape(1, 1))
      blk_emb = anchor_emb.cat(mask_tail, dim=1)
      if eff_bsz == verify_k + 1:
        pred_h = self.forward_backbone(blk_emb, sp, drop_first=True)
      else:
        h_all = self.forward_backbone(blk_emb, sp)
        pred_h = h_all[:, 1 : 1 + verify_k, :].contiguous()
      if self._q40_lm_head is not None and _launch_multi is not None and bool(_HIP_PREAMBLE) and _df_rdna3_ok(str(self.device)):
        w_q, w_d, vmap, v_s = self._q40_lm_head
        logits_f16, bmax_f32 = rdna3_nemochonk_q40_wmma_lmhead_bmax(pred_h, w_q, w_d, v_s)
        raw_vals, cand_ids = rdna3_nemochonk_top32_f16_mapped(logits_f16, bmax_f32, vmap, top_k=top_k)
        unary_vals = self._transform_unary_logits(raw_vals)
      else:
        logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
        unary_vals, cand_ids = _exact_topk_2d(logits, top_k)
      h_proj = self.selector_hidden_proj(pred_h.reshape(verify_k, self.cfg.hidden_size)).float()
      # Fast 1-WG greedy+confidence selector kernel on RDNA3
      if _launch_multi is not None and bool(_HIP_PREAMBLE) and self.cfg.selector_rank == 256 and _df_rdna3_ok(str(self.device)):
        return _rdna3_greedy_conf_selector(h_proj, cand_ids, unary_vals, pcb_in, scb_in, anchor_t)
      # Portable TinyGrad fallback
      cb_dev = str(self.predecessor_codebook.device)
      cand_on_cb = cand_ids.to(cb_dev) if str(cand_ids.device) != cb_dev else cand_ids
      succ_keys = self.successor_codebook[cand_on_cb].to(self.device).float()
      pred_tok = anchor_t.reshape(1)
      chosen_toks: list[Tensor] = []
      q_rows_list: list[Tensor] = []
      for e in range(verify_k):
        pt_cb = pred_tok.to(cb_dev) if str(pred_tok.device) != cb_dev else pred_tok
        pred_vec = self.predecessor_codebook[pt_cb].to(self.device).float()
        ctx = pred_vec * h_proj[e : e + 1]
        trans = (ctx.unsqueeze(1) * succ_keys[e : e + 1]).sum(-1).squeeze(0)
        scores_e = unary_vals[e] + trans
        sel_idx = scores_e.argmax()
        pred_tok = cand_ids[e, sel_idx].reshape(1)
        chosen_toks.append(pred_tok)
        q_rows_list.append(scores_e.softmax(-1).unsqueeze(0))
      dt_t = Tensor.cat(*chosen_toks, dim=0)
      qr_t = Tensor.cat(*q_rows_list, dim=0)
      return Tensor.cat(dt_t.reshape(-1), cand_ids.reshape(-1), qr_t.bitcast(dtypes.int32).reshape(-1), dim=0).contiguous()

    self._draft_greedy_conf_jits[verify_k] = _run_greedy_conf
    return _run_greedy_conf

  def draft_block_greedy_conf(
    self,
    anchor_token: int | Tensor,
    pos: int,
    *,
    verify_k: int = 7,
  ) -> tuple[list[int], list[list[int]], list[list[float]]]:
    """Run ONE DBlaze-V2 forward pass and return greedy ``(draft_toks, cand_ids, q_rows)`` for `dynamic_k`."""
    assert 1 <= verify_k <= self.cfg.block_size - 1
    anchor_id = int(anchor_token.item()) if isinstance(anchor_token, Tensor) else int(anchor_token)
    anchor_t = self._anchor_buf.write([anchor_id])
    sp_u = self._static_pos_uop.bind(int(pos))
    if self._codebooks_on_cpu:
      jit = self._get_draft_greedy_jit(verify_k)
      cand_ids, unary_vals, h_proj = jit(anchor_t, sp_u)
      cand_list = cand_ids.tolist()
      h_list = h_proj.tolist()
      u_list = unary_vals.tolist()
      # Compute greedy argmax + T=1 softmax q_rows on CPU
      chosen: list[int] = []
      q_rows: list[list[float]] = []
      pred_id = anchor_id
      tk = self.cfg.selector_top_k
      assert self._cpu_pred_bf16 is not None and self._cpu_succ_bf16 is not None
      for e in range(verify_k):
        p_vec = self._cpu_read_bf16_row(self._cpu_pred_bf16, pred_id)
        ctx = [a * b for a, b in zip(p_vec, h_list[e])]
        scores_e = [u_list[e][c] + sum(a * b for a, b in zip(ctx, self._cpu_read_bf16_row(self._cpu_succ_bf16, cand_list[e][c]))) for c in range(tk)]
        best_c = max(range(tk), key=lambda c: scores_e[c])
        mx = scores_e[best_c]
        exps = [math.exp(s - mx) for s in scores_e]
        z = sum(exps) or 1.0
        pred_id = int(cand_list[e][best_c])
        chosen.append(pred_id)
        q_rows.append([v / z for v in exps])
      return chosen, cand_list, q_rows
    packed_i32 = self._get_draft_greedy_conf_jit(verify_k)(anchor_t, sp_u).tolist()
    tk = self.cfg.selector_top_k
    n_c = verify_k * tk
    draft_toks = [int(x) for x in packed_i32[:verify_k]]
    c_flat = [int(x) for x in packed_i32[verify_k : verify_k + n_c]]
    q_i32 = packed_i32[verify_k + n_c : verify_k + 2 * n_c]
    q_flat = struct.unpack(f"<{n_c}f", struct.pack(f"<{n_c}i", *q_i32))
    cand_ids = [c_flat[e * tk : (e + 1) * tk] for e in range(verify_k)]
    q_rows = [list(q_flat[e * tk : (e + 1) * tk]) for e in range(verify_k)]
    return draft_toks, cand_ids, q_rows

  def draft_block_greedy(
    self,
    anchor_token: int | Tensor,
    pos: int,
    *,
    verify_k: int = 7,
  ) -> list[int]:
    """Run ONE DBlaze-V2 forward pass (``block_size=16``) and propose ``verify_k`` greedy tokens."""
    assert 1 <= verify_k <= self.cfg.block_size - 1
    anchor_id = int(anchor_token.item()) if isinstance(anchor_token, Tensor) else int(anchor_token)
    anchor_t = self._anchor_buf.write([anchor_id])
    jit = self._get_draft_greedy_jit(verify_k)
    sp_u = self._static_pos_uop.bind(int(pos))
    if self._codebooks_on_cpu:
      cand_ids, unary_vals, h_proj = jit(anchor_t, sp_u)
      chosen, _ = self._selector_walk_cpu(h_proj.tolist(), cand_ids.tolist(), unary_vals.tolist(), anchor_id, greedy=True)
      return chosen
    return [int(x) for x in jit(anchor_t, sp_u).tolist()]

  def draft_block_stochastic(
    self,
    anchor_token: int | Tensor,
    pos: int,
    temperature: float,
    rng_u: Sequence[float] | Tensor,
    *,
    verify_k: int = 7,
  ) -> tuple[list[int], list[list[int]], list[list[float]]]:
    """Run ONE DBlaze-V2 forward pass and sample ``verify_k`` tokens + sparse ``q_rows``."""
    assert 1 <= verify_k <= self.cfg.block_size - 1
    anchor_id = int(anchor_token.item()) if isinstance(anchor_token, Tensor) else int(anchor_token)
    anchor_t = self._anchor_buf.write([anchor_id])
    sp_u = self._static_pos_uop.bind(int(pos))
    u_list = [float(v) for v in (rng_u.tolist() if isinstance(rng_u, Tensor) else rng_u)]
    assert len(u_list) >= verify_k

    if self._codebooks_on_cpu:
      jit = self._get_draft_greedy_jit(verify_k)
      cand_ids, unary_vals, h_proj = jit(anchor_t, sp_u)
      cand_list = cand_ids.tolist()
      chosen, q_rows = self._selector_walk_cpu(
        h_proj.tolist(), cand_list, unary_vals.tolist(), anchor_id,
        greedy=False, temperature=temperature, rng_u=u_list[:verify_k],
      )
      assert q_rows is not None
      return chosen, cand_list, q_rows

    u_buf = self._u_bufs.get(verify_k)
    if u_buf is None:
      u_buf = _StaticScalarBuf((verify_k,), dtypes.float32, "f", self.device)
      self._u_bufs[verify_k] = u_buf
    temp_t = self._temp_buf.write([max(float(temperature), 1e-5)])
    u_t = u_buf.write(u_list[:verify_k])
    packed_i32 = self._get_draft_stoch_jit(verify_k)(anchor_t, sp_u, temp_t, u_t).tolist()
    tk = self.cfg.selector_top_k
    n_c = verify_k * tk
    draft_toks = [int(x) for x in packed_i32[:verify_k]]
    c_flat = [int(x) for x in packed_i32[verify_k : verify_k + n_c]]
    q_i32 = packed_i32[verify_k + n_c : verify_k + 2 * n_c]
    q_flat = struct.unpack(f"<{n_c}f", struct.pack(f"<{n_c}i", *q_i32))
    cand_ids = [c_flat[e * tk : (e + 1) * tk] for e in range(verify_k)]
    q_rows = [list(q_flat[e * tk : (e + 1) * tk]) for e in range(verify_k)]
    return draft_toks, cand_ids, q_rows

  # -------------------------------------------------------------------------
  # Single-Pass DDTree Draft API (T_tree in (4, 6, 8, 12, 16), 0 Extra Passes!)
  # -------------------------------------------------------------------------

  def _can_gpu_tree_kernel(self, T_tree: int, eff_k: int) -> bool:
    return (
      _launch_multi is not None
      and bool(_HIP_PREAMBLE)
      and not self._codebooks_on_cpu
      and 2 <= T_tree <= 16
      and 1 <= eff_k <= 15
      and self.cfg.selector_rank == 256
      and 1 <= self.cfg.selector_top_k <= 32
      and self.predecessor_codebook is not None
      and self.successor_codebook is not None
      and (
        self._cb_i8 is not None
        or (self.predecessor_codebook.dtype == dtypes.bfloat16 and self.successor_codebook.dtype == dtypes.bfloat16)
      )
      and Device.canonicalize(str(self.predecessor_codebook.device)) == Device.canonicalize(str(self.device))
      and _df_rdna3_ok(str(self.device))
    )

  def _get_draft_tree_gpu_jit(self, T_tree: int, eff_k: int, max_branch: int, greedy: bool = False) -> TinyJit:
    key = (T_tree, eff_k, int(max_branch), bool(greedy))
    jit = self._draft_tree_jits.get(key)
    if jit is not None:
      return jit
    assert self._embed_fn is not None and self._lm_head_fn is not None and self.selector_hidden_proj is not None
    assert self.predecessor_codebook is not None and self.successor_codebook is not None
    top_k = self.cfg.selector_top_k
    ov_bsz = getattr(self, "eff_bsz_override", None)
    eff_bsz = (
      int(ov_bsz) if (ov_bsz is not None and int(ov_bsz) >= eff_k + 1)
      else (
        (eff_k + 1) if self.cfg.is_causal
        else (min(self.cfg.block_size, max(8, eff_k + 1)) if getattr(self, "compact_block_size", True) else self.cfg.block_size)
      )
    )
    mask_row = self._embed_fn(Tensor([[self.cfg.mask_token_id]], dtype=dtypes.int32, device=self.device))
    mask_tail = mask_row.expand(1, eff_bsz - 1, int(mask_row.shape[-1])).contiguous().realize()
    pcb_in = self._pred_cb_u16 if self._pred_cb_u16 is not None else self.predecessor_codebook
    scb_in = self._succ_cb_u16 if self._succ_cb_u16 is not None else self.successor_codebook

    @TinyJit
    def _run_gpu_tree(anchor_t: Tensor, sp: UOp, temp_t: Tensor, u_t: Tensor) -> Tensor:
      anchor_emb = self._embed_fn(anchor_t.reshape(1, 1))
      blk_emb = anchor_emb.cat(mask_tail, dim=1)
      if eff_bsz == eff_k + 1:
        pred_h = self.forward_backbone(blk_emb, sp, drop_first=True)
      else:
        h_all = self.forward_backbone(blk_emb, sp)
        pred_h = h_all[:, 1 : 1 + eff_k, :].contiguous()
      if self._q40_lm_head is not None and _launch_multi is not None and bool(_HIP_PREAMBLE) and _df_rdna3_ok(str(self.device)):
        w_q, w_d, vmap, v_s = self._q40_lm_head
        logits_f16, bmax_f32 = rdna3_nemochonk_q40_wmma_lmhead_bmax(pred_h, w_q, w_d, v_s)
        raw_vals, cand_ids = rdna3_nemochonk_top32_f16_mapped(logits_f16, bmax_f32, vmap, top_k=top_k)
        unary_vals = self._transform_unary_logits(raw_vals)
      else:
        logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
        unary_vals, cand_ids = _exact_topk_2d(logits, top_k)
      h_proj = self.selector_hidden_proj(pred_h.reshape(eff_k, self.cfg.hidden_size)).float()
      if self._cb_i8 is not None:
        p_i8, p_sc, s_i8, s_sc = self._cb_i8
        return _rdna3_nemochonk_tree_selector(
          h_proj, cand_ids, unary_vals, p_i8, s_i8, anchor_t, temp_t, u_t,
          T_tree=T_tree, max_branch=max_branch, greedy=greedy, pred_sc=p_sc, succ_sc=s_sc,
          unary_scales=self.cfg.selector_unary_scale, trans_scales=self.cfg.selector_transition_scale,
        )
      return _rdna3_nemochonk_tree_selector(
        h_proj, cand_ids, unary_vals, pcb_in, scb_in, anchor_t, temp_t, u_t,
        T_tree=T_tree, max_branch=max_branch, greedy=greedy,
        unary_scales=self.cfg.selector_unary_scale, trans_scales=self.cfg.selector_transition_scale,
      )

    self._draft_tree_jits[key] = _run_gpu_tree
    return _run_gpu_tree

  def draft_tree(
    self,
    anchor_tok: int | Tensor,
    pos: int,
    u_tree: Sequence[float] | Tensor | None = None,
    temp: float = 1.0,
    *,
    T_tree: int = 8,
    verify_k: int | None = None,
    max_branch: int = 4,
    greedy: bool = False,
    greedy_tree_temp: float = 1.5,
    return_tensor: bool = False,
  ) -> Any:
    """Run ONE DBlaze-V2/TensorFold forward pass + 1-WG GPU DDTree selector -> Heavy-Light DFS ``DDTree``."""
    assert 2 <= T_tree <= 16, f"T_tree={T_tree} must be in 2..16 (recommended: {SUPPORTED_TREE_SIZES})"
    eff_k = int(verify_k) if verify_k is not None else min(T_tree - 1, self.cfg.block_size - 1)
    assert 1 <= eff_k <= self.cfg.block_size - 1
    u_len = T_tree - 1
    anchor_id = int(anchor_tok.item()) if isinstance(anchor_tok, Tensor) else int(anchor_tok)
    anchor_t = self._anchor_buf.write([anchor_id])
    sp_u = self._static_pos_uop.bind(int(pos))
    if u_tree is None:
      u_list = [0.5] * u_len
    else:
      u_list = [float(v) for v in (u_tree.tolist() if isinstance(u_tree, Tensor) else u_tree)]
    assert len(u_list) >= u_len, f"u_tree needs >= {u_len} uniforms for T_tree={T_tree}, got {len(u_list)}"
    eff_temp = max(float(greedy_tree_temp), 1e-5) if greedy else max(float(temp), 1e-5)

    # Fast 1-WG RDNA3 GPU path (supports BOTH greedy & stochastic, top_k <= 32, T_tree in 2..16!)
    if self._can_gpu_tree_kernel(T_tree, eff_k):
      u_buf = self._u_bufs.get(u_len)
      if u_buf is None:
        u_buf = _StaticScalarBuf((u_len,), dtypes.float32, "f", self.device)
        self._u_bufs[u_len] = u_buf
      temp_t = self._temp_buf.write([eff_temp])
      u_t = u_buf.write(u_list[:u_len])
      packed = self._get_draft_tree_gpu_jit(T_tree, eff_k, max_branch, greedy=greedy)(anchor_t, sp_u, temp_t, u_t)
      if return_tensor:
        return packed
      return unpack_ddtree_packed(packed.tolist(), T_tree, eff_k, self.cfg.selector_top_k)

    # Universal TinyGrad + CPU/Tensor codebook DDTree path (works for ALL T_tree in 2..16, K in 1..15!)
    assert self._embed_fn is not None and self._lm_head_fn is not None and self.selector_hidden_proj is not None
    ov_bsz = getattr(self, "eff_bsz_override", None)
    eff_bsz = (
      int(ov_bsz) if (ov_bsz is not None and int(ov_bsz) >= eff_k + 1)
      else (
        (eff_k + 1) if self.cfg.is_causal
        else (min(self.cfg.block_size, max(8, eff_k + 1)) if getattr(self, "compact_block_size", True) else self.cfg.block_size)
      )
    )
    toks = [anchor_id] + [self.cfg.mask_token_id] * (eff_bsz - 1)
    blk_emb = self._embed_fn(Tensor([toks], dtype=dtypes.int32, device=self.device))
    h_all = self.forward_backbone(blk_emb, int(pos))
    pred_h = h_all[:, 1 : 1 + eff_k, :].contiguous()
    logits = self._transform_unary_logits(self._lm_head_fn(pred_h))
    unary_vals, cand_ids = _exact_topk_2d(logits, self.cfg.selector_top_k)
    h_proj = self.selector_hidden_proj(pred_h.reshape(eff_k, self.cfg.hidden_size)).float()
    Tensor.realize(cand_ids, unary_vals, h_proj)

    pred_view, succ_view = self._make_codebook_views()
    return build_ddtree_reference(
      h_proj.tolist(), cand_ids.tolist(), unary_vals.tolist(),
      pred_view, succ_view, anchor_id, eff_temp, u_list[:u_len],
      T_tree=T_tree, max_branch=max_branch, greedy=greedy,
    )

  # Alias matching Qwen4DFlash2Head naming
  draft_tree_step = draft_tree


# ---------------------------------------------------------------------------
# Self-Test Suite (`python3 dflash2_nemochonk.py --test`)
# ---------------------------------------------------------------------------

def _write_synthetic_dblaze_safetensors(
  out_dir: Path,
  cfg: NemoChonkDFlash2Config,
  *,
  seed: int = 42,
) -> None:
  """Generate a tiny synthetic ``config.json`` + ``model.safetensors`` with exact DBlaze-V2 tensor names."""
  rng = random.Random(seed)
  shapes = expected_dblaze_v2_tensor_shapes(
    num_layers=cfg.num_hidden_layers,
    hidden_size=cfg.hidden_size,
    intermediate_size=cfg.intermediate_size,
    num_attention_heads=cfg.num_attention_heads,
    num_key_value_heads=cfg.num_key_value_heads,
    head_dim=cfg.head_dim,
    num_target_taps=cfg.num_context_features,
    conv_kernel_size=cfg.conv_kernel_size,
    conv_group_size=cfg.conv_group_size,
    selector_rank=cfg.selector_rank,
    vocab_size=cfg.vocab_size,
  )

  # Write config.json matching B-Line DBlaze-V2 schema
  cfg_json = {
    "hidden_size": cfg.hidden_size,
    "vocab_size": cfg.vocab_size,
    "intermediate_size": cfg.intermediate_size,
    "num_hidden_layers": cfg.num_hidden_layers,
    "num_attention_heads": cfg.num_attention_heads,
    "num_key_value_heads": cfg.num_key_value_heads,
    "head_dim": cfg.head_dim,
    "sliding_window": cfg.sliding_window,
    "is_causal": cfg.is_causal,
    "rope_theta": cfg.rope_theta,
    "rope_is_neox_style": cfg.rope_is_neox_style,
    "rms_norm_eps": cfg.rms_norm_eps,
    "block_size": cfg.block_size,
    "num_target_layers": cfg.num_target_layers,
    "dflash_config": {
      "block_size": cfg.block_size,
      "target_layer_ids": list(cfg.target_layer_ids),
      "num_target_layers": cfg.num_target_layers,
      "mask_token_id": cfg.mask_token_id,
      "conv_kernel_size": cfg.conv_kernel_size,
      "conv_group_size": cfg.conv_group_size,
      "selector_rank": cfg.selector_rank,
      "selector_top_k": cfg.selector_top_k,
      "output_multiplier": cfg.output_multiplier,
      "final_logit_softcapping": cfg.final_logit_softcapping,
    },
  }
  (out_dir / "config.json").write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")

  # Write BF16 safetensors (fast pure-Python F32 -> BF16 truncation)
  header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
  blobs: list[bytes] = []
  offset = 0
  for name in sorted(shapes.keys()):
    shp = shapes[name]
    numel = 1
    for d in shp:
      numel *= d
    is_norm = name.endswith("norm.weight")
    if is_norm:
      vals = [1.0] * numel
    elif "base_kernel" in name:
      vals = [1.0 if i < numel // 2 else 0.0 for i in range(numel)]
    else:
      vals = [rng.uniform(-0.08, 0.08) for _ in range(numel)]
    f32_b = struct.pack(f"<{numel}f", *vals)
    u32s = struct.unpack(f"<{numel}I", f32_b)
    bf16_b = struct.pack(f"<{numel}H", *(((u >> 16) & 0xFFFF) for u in u32s))
    header[name] = {"dtype": "BF16", "shape": list(shp), "data_offsets": [offset, offset + len(bf16_b)]}
    blobs.append(bf16_b)
    offset += len(bf16_b)

  hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  with open(out_dir / "model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hdr_bytes)))
    f.write(hdr_bytes)
    for b in blobs:
      f.write(b)


def run_self_test() -> None:
  print("=== Running NemoChonk DBlaze-V2 (DFlash-2) Self-Test ===")

  # 1. Verify exact 81-tensor B-Line DBlaze-V2 spec & VRAM estimates
  assert len(VERIFIED_DBLAZE_V2_TENSOR_SHAPES) == 81, f"Expected 81 tensors, got {len(VERIFIED_DBLAZE_V2_TENSOR_SHAPES)}"
  assert VERIFIED_DBLAZE_V2_TENSOR_SHAPES["fc.weight"] == (3072, 15360)
  assert VERIFIED_DBLAZE_V2_TENSOR_SHAPES["layers.0.attention_conv.kernel_projection.weight"] == (768, 3072)
  assert VERIFIED_DBLAZE_V2_TENSOR_SHAPES["layers.4.mlp.down_proj.weight"] == (3072, 8192)
  assert VERIFIED_DBLAZE_V2_TENSOR_SHAPES["candidate_selector.predecessor_codebook"] == (262144, 256)
  cfg_prod = NemoChonkDFlash2Config()
  assert cfg_prod.capture_blk_ids == (5, 13, 21, 29, 37)
  assert cfg_prod.gqa_group == 3 and cfg_prod.is_causal is False and cfg_prod.block_size == 16
  vram_q4 = estimate_dflash2_vram_mb("q4_1", "host")
  vram_q5 = estimate_dflash2_vram_mb("q5", "host")
  vram_q8 = estimate_dflash2_vram_mb("q8", "host")
  assert 350.0 < vram_q4 < 450.0 and 380.0 < vram_q5 < 500.0 and 550.0 < vram_q8 < 700.0
  print(f"  [PASS] Verified 81-tensor DBlaze-V2 spec | VRAM est: Q4_1={vram_q4:.1f} MiB, Q5_K={vram_q5:.1f} MiB, Q8_0={vram_q8:.1f} MiB")

  # 2. Dynamic-K (3, 5, 7) gating
  dyn = parse_dynamic_k("3,5,7")
  assert dyn == (3, 5, 7)
  cands = [[100 + i] + [200 + j for j in range(15)] for i in range(7)]
  # High confidence -> chooses K=7
  q_hi = [[0.92] + [0.08 / 15] * 15 for _ in range(7)]
  k_sel, conf3 = choose_dynamic_k(dyn, [100 + i for i in range(7)], cands, q_hi, thresh=0.20)
  assert k_sel == 7 and conf3 > 0.75
  # Medium confidence (prod[:3]=0.512 >= 0.20, prod[:5]=0.128 < 0.20) -> chooses K=5
  q_mid = [[0.8] + [0.2 / 15] * 15 for _ in range(3)] + [[0.5] + [0.5 / 15] * 15 for _ in range(4)]
  k_sel, conf3 = choose_dynamic_k(dyn, [100 + i for i in range(7)], cands, q_mid, thresh=0.20)
  assert k_sel == 5 and abs(conf3 - 0.512) < 1e-6
  # Low confidence -> chooses K=3
  q_lo = [[0.5] + [0.5 / 15] * 15 for _ in range(7)]
  k_sel, conf3 = choose_dynamic_k(dyn, [100 + i for i in range(7)], cands, q_lo, thresh=0.20)
  assert k_sel == 3 and abs(conf3 - 0.125) < 1e-6
  print("  [PASS] Dynamic-K (3, 5, 7) lossless confidence gating")

  # 3. PLDMixer (linear 5-gram, 4-gram, confirmed-3gram, tree PLD, lossless verification)
  pld = PLDMixer(ngram=5, min_ngram=4, confirmed_3gram=True, k7_min_mlen=5)
  code_seq = [10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93, 94, 95, 96, 10, 20, 30, 40, 50]
  d_lin = pld.draft_linear(code_seq, k_choices=(3, 5, 7))
  assert d_lin is not None and d_lin.source == "pld_ngram" and d_lin.chosen_k == 7
  assert d_lin.tokens == [60, 70, 80, 90, 91, 92, 93]
  # Multi-continuation PLD tree
  code_seq2 = [1, 2, 3, 4, 5, 100, 101, 102, 103, 99, 1, 2, 3, 4, 5, 200, 201, 202, 203, 88, 1, 2, 3, 4, 5]
  pld.reset()
  pld_tree = pld.draft_tree(code_seq2, T_tree=8)
  assert pld_tree is not None and pld_tree.T_tree == 8 and pld_tree.gdn_fork_stack_depth() <= 3
  # Confirmed 3-gram fallback
  pld.reset()
  seq_3g = [7, 8, 9, 55, 56, 57, 58, 99, 7, 8, 9, 55, 56, 57, 58, 77, 7, 8, 9]
  d3 = pld.draft_linear(seq_3g, k_choices=(3, 5, 7))
  assert d3 is not None and d3.source == "pld_3gram" and d3.tokens[:3] == [55, 56, 57]
  # Lossless point-mass verification
  n_acc, bonus = PLDMixer.verify_pld_stochastic(
    [60, 70, 80],
    [[60, 61], [70, 71], [80, 81], [90, 91]],
    [[0.9, 0.1], [0.9, 0.1], [0.2, 0.8], [0.7, 0.3]],
    [0.1, 0.1, 0.5],
    0.5,
  )
  assert n_acc == 2 and bonus == 81
  print("  [PASS] PLDMixer (5-gram K=7, confirmed-3gram, Heavy-Light DFS tree, lossless verify)")

  # 3b. SuffixAutomatonDraft (SAM) — O(1)-amortized longest-suffix continuation & ground-truth parity
  sam = SuffixAutomatonDraft()
  sam.sync_up_to(code_seq)
  res_sam = sam.lookup_continuation((3, 5, 7), min_match_len=4)
  assert res_sam is not None and res_sam == ([60, 70, 80, 90, 91, 92, 93], 5)
  # Multiple occurrences -> must pick MOST-RECENT occurrence endpos!
  sam.reset()
  multi_seq = [1, 2, 3, 4, 5, 100, 101, 102, 103, 104, 105, 106, 1, 2, 3, 4, 5, 200, 201, 202, 203, 204, 205, 206, 1, 2, 3, 4, 5]
  for tok in multi_seq:
    sam.push(tok)
  res_multi = sam.lookup_continuation((3, 5, 7), min_match_len=4)
  assert res_multi is not None and res_multi == ([200, 201, 202, 203, 204, 205, 206], 5)
  # Longer suffix match (>5 tokens) + draft_linear wrapper + divergence auto-reset
  long_seq = [11, 12, 13, 14, 15, 16, 17, 18, 801, 802, 803, 804, 805, 806, 807, 99, 11, 12, 13, 14, 15, 16, 17, 18]
  d_sam = sam.draft_linear(long_seq, k_choices=(3, 5, 7), min_match_len=4)
  assert d_sam is not None and d_sam.source == "sam" and d_sam.match_len == 8 and d_sam.chosen_k == 7
  assert d_sam.tokens == [801, 802, 803, 804, 805, 806, 807]
  # Randomized ground-truth oracle parity across small & medium alphabets (exercises clones & link updates)
  rng_sam = random.Random(2025)
  for _ in range(50):
    alph = rng_sam.choice([2, 3, 5])
    seq_r = [rng_sam.randrange(alph) for _ in range(45)]
    sam_r = SuffixAutomatonDraft()
    for i, tok in enumerate(seq_r):
      sam_r.push(tok)
      if i < 6:
        continue
      got = sam_r.lookup_continuation((3, 5, 7), min_match_len=4)
      # Brute-force oracle: longest suffix >= 4 with most-recent endpos e that has >= 3 continuation tokens
      ln_r = i + 1
      best_len, best_e = 0, -1
      for e in range(1, ln_r):
        d = 0
        while d < e and seq_r[e - 1 - d] == seq_r[ln_r - 1 - d]:
          d += 1
        if d >= 4 and (d > best_len or (d == best_len and e > best_e)):
          best_len, best_e = d, e
      if got is not None:
        toks_g, mlen_g = got
        # Verify returned continuation actually follows a suffix match of exact length `mlen_g` in `seq_r`
        assert mlen_g >= 4 and len(toks_g) in (3, 5, 7)
        if best_len == mlen_g and best_e + 3 <= ln_r:
          exp_cap = 7 if best_len >= 5 else 5
          exp_k = max(k for k in (3, 5, 7) if k <= exp_cap and best_e + k <= ln_r)
          assert toks_g == seq_r[best_e : best_e + exp_k]
      else:
        assert best_len < 4 or best_e + 3 > ln_r
  print("  [PASS] SuffixAutomatonDraft (SAM: O(1) push/sync/lookup, recency endpos, 50x oracle parity)")

  # 3c. Calibrated choose_dynamic_tree_size (alpha=0.65 sharpening undoes greedy_tree_temp=1.5 flattening)
  cal_tree = DDTree(
    T_tree=8, K=7, top_k=16,
    node_tok=[10, 11, 12, 13, 14, 15, 16, 17],
    parent_idx=[-1, 0, 1, 2, 3, 4, 5, 6],
    depth=[0, 1, 2, 3, 4, 5, 6, 7],
    child_rank=[-1, 0, 0, 0, 0, 0, 0, 0],
    ancestor_mask=[(1 << (i + 1)) - 1 for i in range(8)],
    cand_ids=[[11 + d] + [0] * 15 for d in range(7)],
    q_node=[[0.55] + [0.0] * 15 for _ in range(7)] + [[0.0] * 16],
  )
  t_flat = choose_dynamic_tree_size(cal_tree, (2, 4, 8), alpha=1.0)
  t_sharp = choose_dynamic_tree_size(cal_tree, (2, 4, 8), alpha=0.65)
  assert t_sharp >= t_flat and t_sharp in (4, 8)
  print(f"  [PASS] Calibrated choose_dynamic_tree_size (alpha=1.0 -> T={t_flat}, alpha=0.65 -> T={t_sharp})")

  # 4. Pure-Python DDTree builder & lossless multi-child tree verifier across T in (4, 6, 8, 12, 16)
  rng = random.Random(1234)
  V_syn, R_syn, TK_syn = 128, 32, 16
  pred_cb = [[rng.uniform(-0.1, 0.1) for _ in range(R_syn)] for _ in range(V_syn)]
  succ_cb = [[rng.uniform(-0.1, 0.1) for _ in range(R_syn)] for _ in range(V_syn)]
  for T_t in SUPPORTED_TREE_SIZES:
    K_t = min(T_t - 1, 15)
    hp = [[rng.uniform(-0.2, 0.2) for _ in range(R_syn)] for _ in range(K_t)]
    cids = [rng.sample(range(V_syn), TK_syn) for _ in range(K_t)]
    uvals = [[rng.uniform(-1.0, 2.0) for _ in range(TK_syn)] for _ in range(K_t)]
    tree = build_ddtree_reference(
      hp, cids, uvals, pred_cb, succ_cb, anchor=5, temperature=1.0,
      rng_u=[rng.random() for _ in range(T_t - 1)], T_tree=T_t, max_branch=4,
    )
    assert tree.T_tree == T_t and tree.node_tok[0] == 5 and tree.parent_idx[0] == -1
    assert tree.gdn_fork_stack_depth() <= int(math.floor(math.log2(T_t)))
    # Verify lossless tree verification on synthetic sparse target distributions
    t_ids = [[tree.node_tok[min(u + 1, T_t - 1)], (u + 17) % V_syn] for u in range(T_t)]
    t_ps = [[0.7, 0.3] for _ in range(T_t)]
    acc_slots, bonus_tok = verify_tree_stochastic_sparse(
      tree, t_ids, t_ps, [rng.random() for _ in range(T_t)], rng.random(),
    )
    assert acc_slots[0] == 0 and 0 <= bonus_tok < V_syn
  print(f"  [PASS] DDTree builder + Heavy-Light DFS + lossless verifier for T in {SUPPORTED_TREE_SIZES}")

  # 4b. Verify synthetic safetensors header generation & parser against exact 81-tensor DBlaze-V2 schema
  with tempfile.TemporaryDirectory(prefix="dblaze_v2_hdr_") as td_h:
    td_hp = Path(td_h)
    tiny_cfg = NemoChonkDFlash2Config(
      hidden_size=32, intermediate_size=64, num_hidden_layers=5,
      num_attention_heads=6, num_key_value_heads=2, head_dim=16,
      vocab_size=64, sliding_window=64, is_causal=False,
      block_size=16, conv_kernel_size=2, conv_group_size=16, selector_rank=16,
      layer_types=("sliding_attention",) * 5,
    )
    _write_synthetic_dblaze_safetensors(td_hp, tiny_cfg, seed=99)
    parsed_cfg = NemoChonkDFlash2Config.from_json(td_hp / "config.json")
    assert parsed_cfg == tiny_cfg
    data_off, hdr, meta = parse_safetensors_header(td_hp / "model.safetensors")
    assert len(hdr) == 81 and set(hdr.keys()) == set(VERIFIED_DBLAZE_V2_TENSOR_SHAPES.keys())
    assert data_off > 8 and meta.get("format") == "pt"
  print("  [PASS] Safetensors header & config.json round-trip (exact 81/81 B-Line DBlaze-V2 keys)")

  # 5. Full TinyGrad synthetic end-to-end test (safetensors -> from_dir -> prefill/commit/draft/tree)
  if not HAS_TINYGRAD:
    print("  [SKIP] TinyGrad runtime not on PYTHONPATH (install via scripts/setup_tinygrad.sh to run GPU/CPU Tensor tests)")
    print("=== ALL AVAILABLE DBLAZE-V2 TESTS PASSED! ===")
    return

  # Tiny synthetic DBlaze-V2 with exact NemoChonk architectural ratios:
  # hidden=256 (multiple of 256 for Q5_K & 32 for Q4_1/Q8_0), hq=6, hkv=2 (GQA=3!), hd=32, inter=512,
  # 2 layers, block_size=16, is_causal=False, conv_k=2, conv_g=16, selector_rank=32, vocab=64
  syn_cfg = NemoChonkDFlash2Config(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    num_attention_heads=6,
    num_key_value_heads=2,
    head_dim=32,
    vocab_size=64,
    sliding_window=64,
    is_causal=False,
    rope_theta=10000.0,
    rms_norm_eps=1e-5,
    block_size=16,
    num_target_layers=40,
    target_layer_ids=(4, 12, 20, 28, 36),
    mask_token_id=63,
    conv_kernel_size=2,
    conv_group_size=16,
    selector_rank=32,
    selector_top_k=16,
  )
  with tempfile.TemporaryDirectory(prefix="dblaze_v2_test_") as td:
    td_p = Path(td)
    _write_synthetic_dblaze_safetensors(td_p, syn_cfg, seed=7)

    # Synthetic target embed & lm_head
    emb_w = Tensor.randn(syn_cfg.vocab_size, syn_cfg.hidden_size, device="CPU", dtype=dtypes.float32).realize() * 0.05
    lm_w = Tensor.randn(syn_cfg.vocab_size, syn_cfg.hidden_size, device="CPU", dtype=dtypes.float32).realize() * 0.05
    emb_fn = lambda toks: emb_w[toks].cast(dtypes.float32)
    lm_fn = lambda h: h.float().reshape(-1, syn_cfg.hidden_size).matmul(lm_w.T)

    for wd in ("fp32", "q8", "q5", "q4_1"):
      head = NemoChonkDFlash2Head.from_dir(
        td_p, device="CPU", weight_dtype=wd, codebooks_device="cpu", kv_window=64, verbose=False,
      )
      head.attach_target(embed_fn=emb_fn, lm_head_fn=lm_fn)
      head.reset()

      # Prefill 6 tokens + commit 4 tokens
      ctx_pre = Tensor.randn(1, 6, 5 * syn_cfg.hidden_size, device="CPU", dtype=dtypes.float32).realize() * 0.05
      head.prefill_context(ctx_pre, start_pos=0)
      assert head.ctx_len == 6
      ctx_com = Tensor.randn(1, 5, 5 * syn_cfg.hidden_size, device="CPU", dtype=dtypes.float32).realize() * 0.05
      head.commit_context(ctx_com, start_pos=6, n_commit=3)
      assert head.ctx_len == 9

      # Greedy + Stochastic linear drafts + dynamic-K (3, 5, 7)
      g_toks = head.draft_block_greedy(anchor_token=5, pos=9, verify_k=7)
      assert len(g_toks) == 7 and all(0 <= t < syn_cfg.vocab_size for t in g_toks)

      s_toks, s_cands, s_q = head.draft_block_stochastic(
        anchor_token=5, pos=9, temperature=0.8, rng_u=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], verify_k=7,
      )
      assert len(s_toks) == 7 and len(s_cands) == 7 and len(s_q) == 7
      k_dyn, _ = choose_dynamic_k((3, 5, 7), s_toks, s_cands, s_q, thresh=0.20)
      assert k_dyn in (3, 5, 7)

      # DDTree for T in (4, 6, 8, 12, 16)
      if wd in ("fp32", "q5"):
        for T_t in SUPPORTED_TREE_SIZES:
          tree = head.draft_tree(
            anchor_tok=5, pos=9, u_tree=[0.25] * (T_t - 1), temp=0.9, T_tree=T_t,
          )
          assert tree.T_tree == T_t and tree.node_tok[0] == 5 and tree.gdn_fork_stack_depth() <= 4
      print(f"  [PASS] TinyGrad CPU end-to-end ({wd}): prefill, commit, greedy/stoch K=7, dynK, DDTree")

  print("=== ALL DBLAZE-V2 TESTS PASSED! ===")


def main() -> int:
  ap = argparse.ArgumentParser(description="NemoChonk B-Line DBlaze-V2 (DFlash-2) speculative drafter.")
  ap.add_argument("--test", action="store_true", help="Run self-tests")
  args = ap.parse_args()
  if args.test:
    run_self_test()
    return 0
  ap.print_help()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
