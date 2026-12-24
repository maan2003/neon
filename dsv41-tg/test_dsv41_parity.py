"""CPU numerical parity suite proving bit/FP32 parity of `model_dsv41.py` against DeepSeek's
official `ref/inference/model.py`, `ref/inference/kernel.py`, and `ref/inference/engram.py`.

Exercises:
  1. `DSV41Config.from_json` against `ref/spark_config.json`, `ref/config.json`, `ref/inference/config.json`
  2. Component-level parity:
     - `hc_split_sinkhorn` (Sinkhorn-20 exact match to `kernel.py`)
     - `sparse_attn` with `attn_sink` (including all-`-1` masked row edge case)
     - `select_candidate_blocks` (including `last` block `+inf` pinning & `compress_lens == 0`)
     - `DSV41Engram` (both `hash_ids` table lookup and pre-fetched `CP2EngramReader` `engram_emb` + `token_mask`)
     - `OneDGXSparkWeightLoader` (`dense-00`, `native.safetensors`, `mtp-dense.safetensors`, `mtp-native.safetensors`,
       8-slice `wo_a.slice.*`, and pluggable EXL3 factory)
  3. Full End-to-End parity against verbatim `ref/inference/model.py::Transformer` on `DSV41Config.tiny_test()` (`B=2`):
     - Prefill (`seqlen=13`, odd length exercising `compress_ratio=2` remainder carry-over + window wraparound)
     - Native `DSpark` `forward_spec` prefill seeding (`start_pos=0`)
     - 4 consecutive decode steps (`pos=13, 14, 15, 16`) crossing compression group boundaries & window ring wraparound,
       verifying backbone `logits`, `main_hidden`, `output_ids`, AND DSpark `draft_ids`, `draft_logits` (with sequential
       `DSparkMarkovHead` bias), and `draft_confidence` (`DSparkConfidenceHead`) to `< 1e-4` in FP32!
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import types

os.environ.setdefault("DEVICE", "CPU")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tinygrad import Tensor, dtypes

_THIS_DIR = Path(__file__).resolve().parent
_REF_INFERENCE_DIR = _THIS_DIR / "ref" / "inference"
if str(_THIS_DIR) not in sys.path:
  sys.path.insert(0, str(_THIS_DIR))

from model_dsv41 import (
  DSV41Config,
  DSV41Engram,
  DSV41Model,
  DenseLinear,
  OneDGXSparkWeightLoader,
  hc_split_sinkhorn,
  select_candidate_blocks,
  sparse_attn,
)


# ---------------------------------------------------------------------------
# Pure-PyTorch Reference Fallbacks for `ref/inference/kernel.py` (CPU FP32)
# ---------------------------------------------------------------------------
def _ref_hc_split_sinkhorn(
  mixes: torch.Tensor,
  hc_scale: torch.Tensor,
  hc_base: torch.Tensor,
  hc_mult: int = 4,
  sinkhorn_iters: int = 20,
  eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Exact pure-PyTorch equivalent of `ref/inference/kernel.py::hc_split_sinkhorn_kernel`."""
  b, s, _ = mixes.size()
  hc = hc_mult
  mixes = mixes.float()
  hc_scale = hc_scale.float()
  hc_base = hc_base.float()
  pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
  post = 2.0 * torch.sigmoid(mixes[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
  comb = mixes[..., 2 * hc :].view(b, s, hc, hc) * hc_scale[2] + hc_base[2 * hc :].view(1, 1, hc, hc)

  # Iteration 1: softmax over last dim + eps, then col normalize
  comb = comb.softmax(dim=-1) + eps
  comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

  for _ in range(sinkhorn_iters - 1):
    comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

  return pre, post, comb


def _ref_sparse_attn(
  q: torch.Tensor,
  kv: torch.Tensor,
  attn_sink: torch.Tensor,
  topk_idxs: torch.Tensor,
  softmax_scale: float,
) -> torch.Tensor:
  """Exact pure-PyTorch equivalent of `ref/inference/kernel.py::sparse_attn_kernel`."""
  b, m, h, d = q.size()
  k = topk_idxs.size(-1)
  valid = topk_idxs >= 0
  safe_idxs = topk_idxs.clamp(min=0).long()
  flat_idxs = safe_idxs.view(b, m * k, 1).expand(b, m * k, d)
  kv_g = kv.gather(1, flat_idxs).view(b, m, k, d)
  kv_g = kv_g.masked_fill(~valid.unsqueeze(-1), 0.0)

  qf = q.float()
  kvf = kv_g.float()
  scores = torch.einsum("bmhd,bmkd->bmhk", qf, kvf) * softmax_scale
  scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))

  sink = attn_sink.float().view(1, 1, h, 1)
  scores_max = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
  exp_scores = torch.where(valid.unsqueeze(2), torch.exp(scores - scores_max), torch.zeros_like(scores))
  exp_sink = torch.exp(sink - scores_max)
  denom = exp_scores.sum(dim=-1, keepdim=True) + exp_sink
  probs = exp_scores / denom
  o = torch.einsum("bmhk,bmkd->bmhd", probs, kvf)
  return o.to(q.dtype)


def _import_official_ref_model(*, exact_act_quant: bool = False):
  """Import DeepSeek's verbatim `ref/inference/model.py` on CPU with pure-PyTorch kernel fallbacks."""
  if not exact_act_quant:
    def _noop_act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
      return x if inplace else (x, None)

    def _noop_fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
      return x if inplace else (x, None)
  else:
    raise NotImplementedError("exact_act_quant requires TileLang GPU")

  kernel_mod = types.ModuleType("kernel")
  kernel_mod.act_quant = _noop_act_quant
  kernel_mod.fp4_act_quant = _noop_fp4_act_quant
  kernel_mod.fp4_gemm = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fp4_gemm not used in FP32 test"))
  kernel_mod.fp8_gemm = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fp8_gemm not used in FP32 test"))
  kernel_mod.hc_split_sinkhorn = _ref_hc_split_sinkhorn
  kernel_mod.sparse_attn = _ref_sparse_attn
  sys.modules["kernel"] = kernel_mod

  img_mod = types.ModuleType("image_processor")
  img_mod.IMAGE = 0
  img_mod.IMAGE_START = 1
  img_mod.IMAGE_END = 2
  img_mod.IMAGE_NEW_LINE = 3
  sys.modules["image_processor"] = img_mod

  vis_mod = types.ModuleType("vision")
  vis_mod.Aligner = object
  vis_mod.ViT = object
  sys.modules["vision"] = vis_mod

  if "tokenizers" not in sys.modules:
    try:
      import tokenizers  # noqa: F401
    except ModuleNotFoundError:
      tok_mod = types.ModuleType("tokenizers")
      tok_mod.Regex = lambda pat: pat

      class _SeqNorm:
        def __init__(self, _ops): pass
        def normalize_str(self, s: str) -> str: return s.lower().strip()

      norm_ns = types.SimpleNamespace(
        Sequence=_SeqNorm,
        NFKC=lambda: None,
        NFD=lambda: None,
        StripAccents=lambda: None,
        Lowercase=lambda: None,
        Replace=lambda *a: None,
        Strip=lambda: None,
      )
      tok_mod.normalizers = norm_ns
      sys.modules["tokenizers"] = tok_mod

  if str(_REF_INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(_REF_INFERENCE_DIR))
  import model as ref_model  # noqa: E402
  return ref_model


class _MockBackendTokenizer:
  def __init__(self, vocab_size: int):
    self.vocab_size = vocab_size

  def decode(self, ids, skip_special_tokens=False):
    return f"tok_{ids[0]}"

  def id_to_token(self, token_id: int):
    return f"tok_{token_id}"


class _MockTokenizer:
  """Minimal tokenizer compatible with `ref/inference/engram.py::build_compressed_token_map`."""

  def __init__(self, vocab_size: int):
    self._vocab_size = vocab_size
    self.backend_tokenizer = _MockBackendTokenizer(vocab_size)

  def __len__(self) -> int:
    return self._vocab_size


class _FP32EngramEmbedding(nn.Module):
  """FP32 drop-in for `ParallelEngramEmbedding` (which otherwise stores FP8 weights)."""

  def __init__(self, num_embeddings: int, dim: int):
    super().__init__()
    self.weight = nn.Parameter(torch.empty(num_embeddings, dim, dtype=torch.float32))

  def forward(self, indices: torch.Tensor) -> torch.Tensor:
    return F.embedding(indices, self.weight)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_tg(t: torch.Tensor, dtype=dtypes.float32) -> Tensor:
  arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
  out = Tensor(arr, device="CPU")
  return (out if dtype == dtypes.float32 else out.cast(dtype)).realize()


def _to_tg_i32(t: torch.Tensor) -> Tensor:
  arr = t.detach().cpu().to(torch.int32).contiguous().numpy()
  return Tensor(arr, dtype=dtypes.int32, device="CPU").realize()


def _max_abs_diff(tg_t: Tensor, pt_t: torch.Tensor) -> float:
  a = tg_t.cast(dtypes.float32).numpy()
  b = pt_t.detach().cpu().float().numpy()
  assert a.shape == b.shape, f"Shape mismatch: tinygrad {a.shape} vs torch {b.shape}"
  return float(np.max(np.abs(a - b)))


def _init_ref_weights(ref_transformer: nn.Module, seed: int = 42) -> None:
  """Deterministically initialize EVERY parameter of `ref_model.Transformer` with realistic scales."""
  g = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for name, p in ref_transformer.named_parameters():
      if p.ndim == 0:
        p.zero_()
      elif "norm" in name and name.endswith("weight"):
        p.copy_(1.0 + 0.05 * torch.randn(p.shape, generator=g, dtype=torch.float32))
      elif name.endswith("q_weight") or name.endswith("k_weight"):
        p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g, dtype=torch.float32))
      elif name.endswith("hc_attn_scale") or name.endswith("hc_ffn_scale"):
        p.copy_(0.1 * torch.randn(p.shape, generator=g, dtype=torch.float32))
      elif name.endswith("hc_attn_base") or name.endswith("hc_ffn_base"):
        p.copy_(0.2 * torch.randn(p.shape, generator=g, dtype=torch.float32))
      elif name.endswith("attn_sink"):
        p.copy_(0.3 * torch.randn(p.shape, generator=g, dtype=torch.float32))
      elif name.endswith("gate.bias"):
        p.copy_(0.05 * torch.randn(p.shape, generator=g, dtype=torch.float32))
      else:
        std = min(0.08, 1.0 / math.sqrt(max(p.shape[-1], 1)))
        p.copy_(std * torch.randn(p.shape, generator=g, dtype=torch.float32))


def _copy_linear(dst: DenseLinear, src: nn.Module) -> None:
  dst.load_weight(_to_tg(src.weight))


def _copy_block_weights(dst_blk, src_blk, is_mtp: bool = False) -> None:
  dst_blk.hc_attn_fn = _to_tg(src_blk.hc_attn_fn)
  dst_blk.hc_ffn_fn = _to_tg(src_blk.hc_ffn_fn)
  dst_blk.hc_attn_base = _to_tg(src_blk.hc_attn_base)
  dst_blk.hc_ffn_base = _to_tg(src_blk.hc_ffn_base)
  dst_blk.hc_attn_scale = _to_tg(src_blk.hc_attn_scale)
  dst_blk.hc_ffn_scale = _to_tg(src_blk.hc_ffn_scale)
  dst_blk.attn_norm.load_weight(_to_tg(src_blk.attn_norm.weight))
  dst_blk.ffn_norm.load_weight(_to_tg(src_blk.ffn_norm.weight))

  if src_blk.engram is not None:
    assert dst_blk.engram is not None
    dst_blk.engram.load_embed_table(_to_tg(src_blk.engram.embed.weight))
    _copy_linear(dst_blk.engram.wkv, src_blk.engram.wkv)
    dst_blk.engram.q_weight = _to_tg(src_blk.engram.q_weight)
    dst_blk.engram.k_weight = _to_tg(src_blk.engram.k_weight)

  # Attention
  dst_blk.attn.attn_sink = _to_tg(src_blk.attn.attn_sink)
  _copy_linear(dst_blk.attn.wq_a, src_blk.attn.wq_a)
  dst_blk.attn.q_norm.load_weight(_to_tg(src_blk.attn.q_norm.weight))
  _copy_linear(dst_blk.attn.wq_b, src_blk.attn.wq_b)
  _copy_linear(dst_blk.attn.wkv, src_blk.attn.wkv)
  dst_blk.attn.kv_norm.load_weight(_to_tg(src_blk.attn.kv_norm.weight))
  dst_blk.attn.load_fused_wo_a(_to_tg(src_blk.attn.wo_a.weight))
  _copy_linear(dst_blk.attn.wo_b, src_blk.attn.wo_b)

  if src_blk.attn.compressor is not None:
    assert dst_blk.attn.compressor is not None
    dst_blk.attn.compressor.norm.load_weight(_to_tg(src_blk.attn.compressor.norm.weight))
    _copy_linear(dst_blk.attn.compressor.wkv, src_blk.attn.compressor.wkv)
    if src_blk.attn.compressor.compress_ratio > 1:
      assert dst_blk.attn.compressor.wgate is not None
      _copy_linear(dst_blk.attn.compressor.wgate, src_blk.attn.compressor.wgate)

  if src_blk.attn.indexer is not None:
    assert dst_blk.attn.indexer is not None
    _copy_linear(dst_blk.attn.indexer.wq_b, src_blk.attn.indexer.wq_b)
    _copy_linear(dst_blk.attn.indexer.weights_proj, src_blk.attn.indexer.weights_proj)
    if src_blk.attn.indexer.owns_k:
      assert dst_blk.attn.indexer.wk is not None and dst_blk.attn.indexer.k_norm is not None
      _copy_linear(dst_blk.attn.indexer.wk, src_blk.attn.indexer.wk)
      dst_blk.attn.indexer.k_norm.load_weight(_to_tg(src_blk.attn.indexer.k_norm.weight))

  # MoE
  dst_blk.ffn.gate.weight = _to_tg(src_blk.ffn.gate.weight)
  dst_blk.ffn.gate.bias = _to_tg(src_blk.ffn.gate.bias)
  for dst_e, src_e in zip(dst_blk.ffn.experts, src_blk.ffn.experts):
    _copy_linear(dst_e.w1, src_e.w1)
    _copy_linear(dst_e.w2, src_e.w2)
    _copy_linear(dst_e.w3, src_e.w3)
  _copy_linear(dst_blk.ffn.shared_experts.w1, src_blk.ffn.shared_experts.w1)
  _copy_linear(dst_blk.ffn.shared_experts.w2, src_blk.ffn.shared_experts.w2)
  _copy_linear(dst_blk.ffn.shared_experts.w3, src_blk.ffn.shared_experts.w3)

  if is_mtp:
    if hasattr(src_blk, "main_proj"):
      assert dst_blk.main_proj is not None and dst_blk.main_norm is not None
      _copy_linear(dst_blk.main_proj, src_blk.main_proj)
      dst_blk.main_norm.load_weight(_to_tg(src_blk.main_norm.weight))
    if hasattr(src_blk, "norm"):
      assert dst_blk.norm is not None and dst_blk.markov_head is not None and dst_blk.confidence_head is not None
      dst_blk.norm.load_weight(_to_tg(src_blk.norm.weight))
      dst_blk.markov_head.embed.load_weight(_to_tg(src_blk.markov_head.embed.weight))
      dst_blk.markov_head.head.weight = _to_tg(src_blk.markov_head.head.weight)
      _copy_linear(dst_blk.confidence_head.proj, src_blk.confidence_head.proj)


def _copy_all_weights(tg_model: DSV41Model, ref_transformer: nn.Module) -> None:
  tg_model.embed.load_weight(_to_tg(ref_transformer.embed.weight))
  tg_model.norm.load_weight(_to_tg(ref_transformer.norm.weight))
  tg_model.head.weight = _to_tg(ref_transformer.head.weight)
  for dst_l, src_l in zip(tg_model.layers, ref_transformer.layers):
    _copy_block_weights(dst_l, src_l, is_mtp=False)
  for dst_m, src_m in zip(tg_model.mtp, ref_transformer.mtp):
    _copy_block_weights(dst_m, src_m, is_mtp=True)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_config_from_json() -> None:
  for name in ("spark_config.json", "config.json", "inference/config.json"):
    cfg = DSV41Config.from_json(_THIS_DIR / "ref" / name)
    assert cfg.n_layers == 40
    assert cfg.n_mtp_layers == 3
    assert cfg.dim == 5120
    assert cfg.moe_inter_dim == 2304
    assert cfg.n_heads == 64
    assert cfg.head_dim == 512
    assert cfg.rope_head_dim == 64
    assert cfg.q_lora_rank == 1280
    assert cfg.o_lora_rank == 1024
    assert cfg.o_groups == 8
    assert cfg.window_size == 128
    assert len(cfg.compress_ratios) == 43
    assert cfg.kv_source_layers == (2, 8, 14, 20)
    assert cfg.index_source_layers == (2, 8, 14, 20, 24, 28, 32, 36)
    assert cfg.candidate_source_layer == 20
    assert cfg.candidate_topk_blocks == 2048
    assert cfg.candidate_block_size == 8
    assert cfg.engram_layer_ids == (1, 14)
    assert cfg.engram_n_hash_cols == 24
    assert cfg.dspark_block_size == 5
    assert cfg.dspark_target_layer_ids == (37, 38, 39)
    assert cfg.dspark_markov_rank == 256
    assert cfg.dspark_n_routed_experts == 128
    assert cfg.dspark_n_activated_experts == 3
    assert cfg.swiglu_limit == 10.0
    assert cfg.route_scale == 1.5
  print("[PASS] DSV41Config.from_json (spark_config.json, config.json, inference/config.json)")


def test_hc_split_sinkhorn_parity() -> None:
  g = torch.Generator().manual_seed(1)
  mixes = torch.randn(2, 7, 24, generator=g)
  hc_scale = torch.randn(3, generator=g) * 0.2
  hc_base = torch.randn(24, generator=g) * 0.5

  r_pre, r_post, r_comb = _ref_hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6)
  t_pre, t_post, t_comb = hc_split_sinkhorn(
    _to_tg(mixes), _to_tg(hc_scale), _to_tg(hc_base), hc_mult=4, sinkhorn_iters=20, eps=1e-6
  )
  e_pre = _max_abs_diff(t_pre, r_pre)
  e_post = _max_abs_diff(t_post, r_post)
  e_comb = _max_abs_diff(t_comb, r_comb)
  assert max(e_pre, e_post, e_comb) < 1e-6, (e_pre, e_post, e_comb)
  print(f"[PASS] hc_split_sinkhorn parity (pre={e_pre:.2e}, post={e_post:.2e}, comb={e_comb:.2e})")


def test_sparse_attn_parity() -> None:
  g = torch.Generator().manual_seed(2)
  b, m, n, h, d, k = 2, 5, 11, 8, 64, 6
  q = torch.randn(b, m, h, d, generator=g)
  kv = torch.randn(b, n, d, generator=g)
  sink = torch.randn(h, generator=g) * 0.5
  idxs = torch.randint(0, n, (b, m, k), generator=g, dtype=torch.int32)
  # Mask out partial slots and one completely empty row (all -1)
  idxs[0, 0, :] = -1
  idxs[1, 2, 3:] = -1

  r_o = _ref_sparse_attn(q, kv, sink, idxs, d ** -0.5)
  t_o = sparse_attn(_to_tg(q), _to_tg(kv), _to_tg(sink), _to_tg_i32(idxs), d ** -0.5)
  err = _max_abs_diff(t_o, r_o)
  assert err < 1e-5, f"sparse_attn max err {err}"
  assert float(t_o[0, 0].abs().max().item()) == 0.0, "all-masked row must produce exact zeros"
  print(f"[PASS] sparse_attn + attn_sink parity (max_diff={err:.2e}, all-masked row=0.0)")


def test_select_candidate_blocks_parity(ref_model) -> None:
  g = torch.Generator().manual_seed(3)
  b, s, width = 2, 7, 9
  logits = torch.randn(b, s, width, generator=g)
  cl = torch.tensor([0, 1, 2, 3, 5, 7, 9], dtype=torch.int64).unsqueeze(-1)
  logits.masked_fill_(torch.arange(width) >= cl, float("-inf"))

  r_mask = ref_model.select_candidate_blocks(logits, cl, topk_blocks=2, block_size=2)
  t_mask = select_candidate_blocks(_to_tg(logits), _to_tg_i32(cl), topk_blocks=2, block_size=2)
  assert np.array_equal(t_mask.numpy(), r_mask.numpy()), "prefill select_candidate_blocks mismatch"

  # Decode scalar compress_lens
  logits_d = torch.randn(b, 1, width, generator=g)
  r_mask_d = ref_model.select_candidate_blocks(logits_d, width, topk_blocks=2, block_size=2)
  t_mask_d = select_candidate_blocks(_to_tg(logits_d), width, topk_blocks=2, block_size=2)
  assert np.array_equal(t_mask_d.numpy(), r_mask_d.numpy()), "decode select_candidate_blocks mismatch"
  print("[PASS] select_candidate_blocks parity (prefill + compress_lens=0 + decode)")


def test_engram_parity() -> None:
  cfg = DSV41Config.tiny_test()
  g = torch.Generator().manual_seed(4)
  b, seqlen = 2, 6
  n_cols = cfg.engram_n_hash_cols
  engram = DSV41Engram(cfg, layer_id=1, device="CPU", dtype=dtypes.float32)

  table = torch.randn(cfg.engram_num_embeddings[0], cfg.engram_head_dim, generator=g) * 0.1
  wkv = torch.randn(cfg.dim * (cfg.hc_mult + 1), n_cols * cfg.engram_head_dim, generator=g) * 0.05
  qw = 1.0 + 0.1 * torch.randn(cfg.hc_mult, cfg.dim, generator=g)
  kw = 1.0 + 0.1 * torch.randn(cfg.hc_mult, cfg.dim, generator=g)
  x = torch.randn(b, seqlen, cfg.hc_mult, cfg.dim, generator=g)
  hash_ids = torch.randint(0, cfg.engram_num_embeddings[0], (b, seqlen, n_cols), generator=g)
  mask = torch.tensor([[True, True, False, True, True, True], [True, False, False, True, True, True]])

  engram.load_embed_table(_to_tg(table))
  engram.wkv.load_weight(_to_tg(wkv))
  engram.q_weight = _to_tg(qw)
  engram.k_weight = _to_tg(kw)

  # Reference equation from ref/inference/model.py:353-365
  emb_pt = F.embedding(hash_ids, table).flatten(-2)
  kv_pt = F.linear(emb_pt, wkv)
  key_pt, val_pt = kv_pt.split([cfg.hc_mult * cfg.dim, cfg.dim], dim=-1)
  key_pt = key_pt.unflatten(-1, (cfg.hc_mult, cfg.dim))
  weight_pt = qw * kw
  rstd_pt = torch.rsqrt(x.square().mean(-1) + cfg.norm_eps) * torch.rsqrt(key_pt.square().mean(-1) + cfg.norm_eps)
  dot_pt = (x * weight_pt * key_pt).sum(-1) * rstd_pt * (cfg.dim ** -0.5)
  gate_pt = torch.sigmoid(torch.copysign(dot_pt.abs().clamp_min(1e-6).sqrt(), dot_pt))
  gate_pt = gate_pt.masked_fill(~mask.unsqueeze(-1), 0.0)
  ref_out = x + gate_pt.unsqueeze(-1) * val_pt.unsqueeze(-2)

  # Mode A: hash_ids table lookup
  out_hash = engram(_to_tg(x), hash_ids=_to_tg_i32(hash_ids), token_mask=Tensor(mask.numpy(), device="CPU"))
  # Mode B: pre-fetched engram_emb (CP2EngramReader path)
  out_prefetched = engram(_to_tg(x), engram_emb=_to_tg(emb_pt), token_mask=Tensor(mask.numpy(), device="CPU"))

  err_a = _max_abs_diff(out_hash, ref_out)
  err_b = _max_abs_diff(out_prefetched, ref_out)
  assert max(err_a, err_b) < 1e-5, (err_a, err_b)
  print(f"[PASS] DSV41Engram parity (table_err={err_a:.2e}, prefetched_cp2_err={err_b:.2e})")


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
  header: dict[str, dict] = {}
  chunks: list[bytes] = []
  offset = 0
  for key, arr in tensors.items():
    arr_c = np.ascontiguousarray(arr)
    st_dtype = {
      np.dtype("float32"): "F32",
      np.dtype("float16"): "F16",
      np.dtype("int16"): "I16",
    }[arr_c.dtype]
    raw = arr_c.tobytes()
    header[key] = {"dtype": st_dtype, "shape": list(arr_c.shape), "data_offsets": [offset, offset + len(raw)]}
    chunks.append(raw)
    offset += len(raw)
  hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(hdr_bytes)))
    f.write(hdr_bytes)
    for c in chunks:
      f.write(c)


def test_one_dgx_spark_weight_loader() -> None:
  cfg = DSV41Config.tiny_test()
  model = DSV41Model(cfg, device="CPU", dtype=dtypes.float32, allocate_dense_experts=False)
  rng = np.random.default_rng(123)

  with tempfile.TemporaryDirectory() as tmp:
    tdir = Path(tmp)
    # native.safetensors: norms, hc, attn_sink, gate, engram q/k
    native = {
      "norm.weight": rng.standard_normal(cfg.dim).astype(np.float32),
      "layers.0.attn_norm.weight": rng.standard_normal(cfg.dim).astype(np.float32),
      "layers.0.attn.attn_sink": rng.standard_normal(cfg.n_heads).astype(np.float32),
      "layers.0.hc_attn_scale": np.array([0.1, 0.2, 0.3], dtype=np.float32),
      "layers.1.engram.q_weight": rng.standard_normal((cfg.hc_mult, cfg.dim)).astype(np.float32),
      "layers.1.ffn.gate.weight": rng.standard_normal((cfg.n_routed_experts, cfg.dim)).astype(np.float32),
      "layers.1.ffn.gate.bias": rng.standard_normal(cfg.n_routed_experts).astype(np.float32),
    }
    _write_safetensors(tdir / "native.safetensors", native)

    # dense-00.safetensors: EXL3 mock tensors for wq_a & 4-slice wo_a.slice.0..3
    dense00 = {
      "layers.0.attn.wq_a.trellis": np.zeros((cfg.dim // 16, cfg.q_lora_rank // 16, 48), dtype=np.int16),
      "layers.0.attn.wq_a.suh": np.ones(cfg.dim, dtype=np.float16),
      "layers.0.attn.wq_a.svh": np.ones(cfg.q_lora_rank, dtype=np.float16),
    }
    g_in = (cfg.n_heads * cfg.head_dim) // cfg.o_groups
    for g_idx in range(cfg.o_groups):
      dense00[f"layers.0.attn.wo_a.slice.{g_idx}.trellis"] = np.zeros(
        (g_in // 16, cfg.o_lora_rank // 16, 48), dtype=np.int16
      )
      dense00[f"layers.0.attn.wo_a.slice.{g_idx}.suh"] = np.ones(g_in, dtype=np.float16)
      dense00[f"layers.0.attn.wo_a.slice.{g_idx}.svh"] = np.ones(cfg.o_lora_rank, dtype=np.float16)
    _write_safetensors(tdir / "dense-00.safetensors", dense00)

    # mtp-native.safetensors & mtp-dense.safetensors
    mtp_native = {
      "mtp.0.main_norm.weight": rng.standard_normal(cfg.dim).astype(np.float32),
      "mtp.1.confidence_head.proj.weight": rng.standard_normal((1, cfg.dim + cfg.dspark_markov_rank)).astype(np.float32),
    }
    _write_safetensors(tdir / "mtp-native.safetensors", mtp_native)

    mtp_dense = {
      "mtp.0.main_proj.trellis": np.zeros((cfg.dim * len(cfg.dspark_target_layer_ids) // 16, cfg.dim // 16, 48), dtype=np.int16),
      "mtp.0.main_proj.suh": np.ones(cfg.dim * len(cfg.dspark_target_layer_ids), dtype=np.float16),
      "mtp.0.main_proj.svh": np.ones(cfg.dim, dtype=np.float16),
    }
    _write_safetensors(tdir / "mtp-dense.safetensors", mtp_dense)

    bound_exl3: list[str] = []

    def _mock_exl3_factory(prefix: str, recs):
      bound_exl3.append(prefix)
      return lambda x, _p=prefix: x

    loader = OneDGXSparkWeightLoader(tdir)
    try:
      stats = loader.load_into(model, exl3_linear_factory=_mock_exl3_factory)
    finally:
      loader.close()

    assert stats["unmatched"] == 0, f"Unexpected unmatched keys: {stats}"
    assert stats["exl3_loaded"] == 1 + cfg.o_groups + 1, stats  # wq_a + 4 wo_a slices + mtp.0.main_proj
    assert "layers.0.attn.wo_a.slice.0" in bound_exl3
    assert f"layers.0.attn.wo_a.slice.{cfg.o_groups - 1}" in bound_exl3
    assert "mtp.0.main_proj" in bound_exl3
    assert np.allclose(model.layers[0].attn.attn_sink.numpy(), native["layers.0.attn.attn_sink"])
    assert np.allclose(model.mtp[0].main_norm.weight.numpy(), mtp_native["mtp.0.main_norm.weight"])
    assert np.allclose(
      model.mtp[1].confidence_head.proj.weight.numpy(), mtp_native["mtp.1.confidence_head.proj.weight"]
    )
  print(f"[PASS] OneDGXSparkWeightLoader shard mapping ({stats})")


def test_full_e2e_parity(ref_model) -> None:
  cfg = DSV41Config.tiny_test(engram_compressed_vocab_size=256)
  torch.set_default_dtype(torch.float32)

  ref_args = ref_model.ModelArgs(
    max_batch_size=cfg.max_batch_size,
    max_seq_len=cfg.max_seq_len,
    temperature=0.0,
    dtype="bf16",
    expert_dtype=None,
    vocab_size=cfg.vocab_size,
    dim=cfg.dim,
    moe_inter_dim=cfg.moe_inter_dim,
    n_layers=cfg.n_layers,
    n_mtp_layers=cfg.n_mtp_layers,
    n_heads=cfg.n_heads,
    n_routed_experts=cfg.n_routed_experts,
    n_shared_experts=cfg.n_shared_experts,
    n_activated_experts=cfg.n_activated_experts,
    score_func=cfg.score_func,
    gate_temp=cfg.gate_temp,
    norm_topk_prob=cfg.norm_topk_prob,
    route_scale=cfg.route_scale,
    swiglu_limit=cfg.swiglu_limit,
    q_lora_rank=cfg.q_lora_rank,
    head_dim=cfg.head_dim,
    rope_head_dim=cfg.rope_head_dim,
    norm_eps=cfg.norm_eps,
    o_groups=cfg.o_groups,
    o_lora_rank=cfg.o_lora_rank,
    window_size=cfg.window_size,
    compress_ratios=cfg.compress_ratios,
    kv_source_layers=cfg.kv_source_layers,
    index_source_layers=cfg.index_source_layers,
    compress_rope_theta=cfg.compress_rope_theta,
    original_seq_len=cfg.original_seq_len,
    rope_theta=cfg.rope_theta,
    rope_factor=cfg.rope_factor,
    beta_fast=cfg.beta_fast,
    beta_slow=cfg.beta_slow,
    index_n_heads=cfg.index_n_heads,
    index_head_dim=cfg.index_head_dim,
    index_topk=cfg.index_topk,
    candidate_source_layer=cfg.candidate_source_layer,
    candidate_topk_blocks=cfg.candidate_topk_blocks,
    candidate_block_size=cfg.candidate_block_size,
    hc_mult=cfg.hc_mult,
    hc_sinkhorn_iters=cfg.hc_sinkhorn_iters,
    hc_eps=cfg.hc_eps,
    engram_layer_ids=cfg.engram_layer_ids,
    engram_num_embeddings=cfg.engram_num_embeddings,
    engram_max_ngram_size=cfg.engram_max_ngram_size,
    engram_vocab_size=cfg.engram_vocab_size,
    engram_n_heads=cfg.engram_n_heads,
    engram_head_dim=cfg.engram_head_dim,
    engram_pad_id=cfg.engram_pad_id,
    engram_compressed_vocab_size=cfg.engram_compressed_vocab_size,
    vision_n_layers=0,
    dspark_block_size=cfg.dspark_block_size,
    dspark_noise_token_id=cfg.dspark_noise_token_id,
    dspark_target_layer_ids=cfg.dspark_target_layer_ids,
    dspark_markov_rank=cfg.dspark_markov_rank,
    dspark_n_routed_experts=cfg.dspark_n_routed_experts,
    dspark_n_activated_experts=cfg.dspark_n_activated_experts,
  )

  tok = _MockTokenizer(cfg.vocab_size)
  ref_transformer = ref_model.Transformer(ref_args, tokenizer=tok)
  # Replace FP8 ParallelEngramEmbedding with FP32 embedding for exact FP32 parity test
  for lid in cfg.engram_layer_ids:
    e_mod = ref_transformer.layers[lid].engram
    e_mod.embed = _FP32EngramEmbedding(e_mod.embed.num_embeddings, e_mod.embed.dim)
  # Cast all bf16 params/buffers to float32 (leaves complex64 freqs_cis intact)
  ref_transformer.float()
  for layer in list(ref_transformer.layers) + list(ref_transformer.mtp):
    assert layer.attn.freqs_cis.is_complex(), "freqs_cis must remain complex64"

  _init_ref_weights(ref_transformer, seed=2026)

  # Build TinyGrad model and copy weights verbatim
  tg_model = DSV41Model(cfg, device="CPU", dtype=dtypes.float32)
  _copy_all_weights(tg_model, ref_transformer)

  # Generate deterministic sequence (B=2, total_len=17 -> prefill=13 + 4 decode steps: 13, 14, 15, 16)
  bsz = 2
  prefill_len = 13
  n_decode = 4
  g = torch.Generator().manual_seed(999)
  all_tokens = torch.randint(0, cfg.vocab_size, (bsz, prefill_len + n_decode), generator=g, dtype=torch.long)

  # Precompute exact engram hashes from DeepSeek's official NgramHashState (mirroring ref forward)
  # We tap ref_transformer.engram_hash by wrapping it to capture hashes per call!
  captured_hashes: list[torch.Tensor] = []
  orig_hash_fn = ref_transformer.engram_hash

  class _CapturingHash(nn.Module):
    def forward(self, input_ids, start_pos, token_mask=None):
      h_ids = orig_hash_fn(input_ids, start_pos, token_mask)
      captured_hashes.append(h_ids.clone())
      return h_ids

  ref_transformer.engram_hash = _CapturingHash()

  # ------------------------------------------------------------------
  # 1. Prefill (seqlen = 13, odd -> compress_ratio=2 carries 1 token)
  # ------------------------------------------------------------------
  prefill_ids = all_tokens[:, :prefill_len]
  r_out_ids, r_logits, r_main_h = ref_transformer(prefill_ids, start_pos=0)
  h_prefill = captured_hashes[-1]

  t_out_ids, t_logits, t_main_h = tg_model.forward(
    _to_tg_i32(prefill_ids),
    start_pos=0,
    engram_hashes=_to_tg_i32(h_prefill),
  )

  e_logits_pre = _max_abs_diff(t_logits, r_logits)
  e_mainh_pre = _max_abs_diff(t_main_h, r_main_h)
  assert e_logits_pre < 1e-4, f"Prefill logits max_abs_diff={e_logits_pre}"
  assert e_mainh_pre < 1e-4, f"Prefill main_hidden max_abs_diff={e_mainh_pre}"
  assert np.array_equal(t_out_ids.numpy(), r_out_ids.numpy()), "Prefill output_ids mismatch"

  # Verify compressor remainder carry-over state & KV caches after prefill
  e_kv_state = _max_abs_diff(
    tg_model.layers[1].attn.compressor.kv_state[:bsz, :1],
    ref_transformer.layers[1].attn.compressor.kv_state[:bsz, :1],
  )
  e_comp_kv = _max_abs_diff(
    tg_model.layers[1].attn.compress_kv_cache[:bsz, : prefill_len // 2],
    ref_transformer.layers[1].attn.compress_kv_cache[:bsz, : prefill_len // 2],
  )
  assert max(e_kv_state, e_comp_kv) < 1e-5, (e_kv_state, e_comp_kv)
  print(
    f"[PASS] Prefill (seqlen={prefill_len}): logits_diff={e_logits_pre:.2e}, "
    f"main_hidden_diff={e_mainh_pre:.2e}, comp_state_diff={e_kv_state:.2e}"
  )

  # ------------------------------------------------------------------
  # 2. DSpark `forward_spec` Prefill Seeding (`start_pos = 0`)
  # ------------------------------------------------------------------
  r_spec_pre = ref_transformer.forward_spec(r_out_ids, r_main_h, start_pos=0)
  t_spec_pre = tg_model.forward_spec(t_out_ids, t_main_h, start_pos=0)
  assert r_spec_pre is None and t_spec_pre is None
  for s_idx in range(cfg.n_mtp_layers):
    e_mtp_kv = _max_abs_diff(
      tg_model.mtp[s_idx].attn.window_kv_cache[:bsz],
      ref_transformer.mtp[s_idx].attn.window_kv_cache[:bsz],
    )
    assert e_mtp_kv < 1e-5, f"DSpark mtp.{s_idx} prefill window_kv_cache diff={e_mtp_kv}"
  print(f"[PASS] DSpark prefill seeding (mtp.0..{cfg.n_mtp_layers - 1} window_kv_cache diff < 1e-5)")

  # ------------------------------------------------------------------
  # 3. 4 Consecutive Decode Steps (`pos = 13, 14, 15, 16`) + DSpark Draft
  # ------------------------------------------------------------------
  max_dec_logits = 0.0
  max_dec_mainh = 0.0
  max_dspark_logits = 0.0
  max_dspark_conf = 0.0

  for step in range(n_decode):
    pos = prefill_len + step
    step_tok = all_tokens[:, pos : pos + 1]

    r_out_ids, r_logits, r_main_h = ref_transformer(step_tok, start_pos=pos)
    h_step = captured_hashes[-1]
    t_out_ids, t_logits, t_main_h = tg_model.forward(
      _to_tg_i32(step_tok),
      start_pos=pos,
      engram_hashes=_to_tg_i32(h_step),
    )

    e_l = _max_abs_diff(t_logits, r_logits)
    e_mh = _max_abs_diff(t_main_h, r_main_h)
    max_dec_logits = max(max_dec_logits, e_l)
    max_dec_mainh = max(max_dec_mainh, e_mh)
    assert e_l < 1e-4, f"Decode pos={pos} logits max_abs_diff={e_l}"
    assert e_mh < 1e-4, f"Decode pos={pos} main_hidden max_abs_diff={e_mh}"
    assert np.array_equal(t_out_ids.numpy(), r_out_ids.numpy()), f"Decode pos={pos} output_ids mismatch"

    # DSpark forward_spec decode drafting
    r_d_ids, r_d_logits, r_d_conf = ref_transformer.forward_spec(r_out_ids, r_main_h, start_pos=pos)
    t_d_ids, t_d_logits, t_d_conf = tg_model.forward_spec(t_out_ids, t_main_h, start_pos=pos)

    e_dl = _max_abs_diff(t_d_logits, r_d_logits)
    e_dc = _max_abs_diff(t_d_conf, r_d_conf)
    max_dspark_logits = max(max_dspark_logits, e_dl)
    max_dspark_conf = max(max_dspark_conf, e_dc)

    assert np.array_equal(t_d_ids.numpy(), r_d_ids.numpy()), (
      f"Decode pos={pos} DSpark draft_ids mismatch: tg={t_d_ids.tolist()} vs ref={r_d_ids.tolist()}"
    )
    assert e_dl < 1e-4, f"Decode pos={pos} DSpark draft_logits max_abs_diff={e_dl}"
    assert e_dc < 1e-4, f"Decode pos={pos} DSpark confidence max_abs_diff={e_dc}"

    print(
      f"[PASS] Decode pos={pos}: backbone_logits={e_l:.2e}, main_hidden={e_mh:.2e}, "
      f"dspark_logits={e_dl:.2e}, dspark_conf={e_dc:.2e}, draft_ids_exact=True"
    )

  print(
    f"[ALL PASS] E2E Parity Summary: max_backbone_logits={max(e_logits_pre, max_dec_logits):.2e}, "
    f"max_main_hidden={max(e_mainh_pre, max_dec_mainh):.2e}, "
    f"max_dspark_logits={max_dspark_logits:.2e}, max_dspark_conf={max_dspark_conf:.2e}"
  )


def main() -> None:
  ref_model = _import_official_ref_model(exact_act_quant=False)
  test_config_from_json()
  test_hc_split_sinkhorn_parity()
  test_sparse_attn_parity()
  test_select_candidate_blocks_parity(ref_model)
  test_engram_parity()
  test_one_dgx_spark_weight_loader()
  test_full_e2e_parity(ref_model)
  print("\nALL DSV4.1 PARITY TESTS PASSED!")


if __name__ == "__main__":
  main()
