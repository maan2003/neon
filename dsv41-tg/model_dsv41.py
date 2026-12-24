"""TinyGrad implementation of DeepSeek-V4.1-Flash-1214 (40L text backbone + 3L DSpark MTP).

Faithfully mirrors `ref/inference/model.py` and `ref/inference/kernel.py`:
  - 4-stream Hyper-Connections (mHC) with exact Sinkhorn-20 and staggered `pre_mix` handoff
  - Engram n-gram gated residual injection (L1, L14) accepting pre-fetched `CP2EngramReader`
    embeddings or synthetic embedding-table lookups
  - CSA2 Attention: low-rank Q (`wq_a -> q_norm -> wq_b -> RoPE`), sliding-window ring buffer
    (`window_size=128`), `Compressor` (`ratio=2` FP32 softmax pooling with partial-group state
    carry-over + `ratio=1` plain norm projection), two-level `Indexer` (`owns_k`, `candidate_source_layer`
    block pre-filtering pinning the newest block with `+inf`, sorted top-k + window offset),
    `sparse_attn` with learnable `attn_sink`, inverse RoPE on `o[..., -rope_head_dim:]`, and
    8-slice grouped `wo_a` (`wo_a.slice.0..7`) -> `wo_b`
  - MoE: `sqrtsoftplus` + `noaux_tc` routing with `route_scale`, SwiGLU clamping (`swiglu_limit`),
    routed experts (dense or pluggable EXL3 expert cache backend) + shared expert
  - Native `DSpark` (`mtp.0..2`): taps `main_hidden` from attention input (`h.mean(dim=2)`) of
    `dspark_target_layer_ids`, seeds `DSparkAttention.window_kv_cache` on prefill, drafts
    `block_size=5` (`[tok, NOISE, ...]`) tokens on decode, and applies sequential
    `DSparkMarkovHead` (`rank=256`) + `DSparkConfidenceHead`
  - `OneDGXSparkWeightLoader`: maps `One-DGX-Spark` shard layout (`dense-00..40`,
    `native.safetensors`, `mtp-dense.safetensors`, `mtp-native.safetensors`) onto `DSV41Model`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import mmap
from pathlib import Path
import struct
from typing import Any, Callable, Protocol, Sequence

from tinygrad import Device, Tensor, dtypes


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class DSV41Config:
  # Runtime / cache sizing
  max_batch_size: int = 1
  max_seq_len: int = 4096
  temperature: float = 0.0

  # Core dimensions
  vocab_size: int = 129280
  dim: int = 5120
  moe_inter_dim: int = 2304
  n_layers: int = 40
  n_mtp_layers: int = 3
  n_heads: int = 64

  # MoE
  n_routed_experts: int = 384
  n_shared_experts: int = 1
  n_activated_experts: int = 6
  score_func: str = "sqrtsoftplus"
  gate_temp: float = 1.0
  norm_topk_prob: bool = True
  route_scale: float = 1.5
  swiglu_limit: float = 10.0

  # Attention (CSA2)
  q_lora_rank: int = 1280
  head_dim: int = 512
  rope_head_dim: int = 64
  norm_eps: float = 1e-20
  o_groups: int = 8
  o_lora_rank: int = 1024
  window_size: int = 128

  # Sparse compressed KV & two-level Indexer
  compress_ratios: tuple[int, ...] = (
    0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0,
  )
  kv_source_layers: tuple[int, ...] = (2, 8, 14, 20)
  index_source_layers: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
  compress_rope_theta: float = 160000.0
  original_seq_len: int = 65536
  rope_theta: float = 10000.0
  rope_factor: float = 16.0
  beta_fast: float = 32.0
  beta_slow: float = 1.0
  index_n_heads: int = 32
  index_head_dim: int = 128
  index_topk: int = 512
  candidate_source_layer: int = 20
  candidate_topk_blocks: int = 2048
  candidate_block_size: int = 8

  # Hyper-Connections (mHC)
  hc_mult: int = 4
  hc_sinkhorn_iters: int = 20
  hc_eps: float = 1e-6

  # Engram
  engram_layer_ids: tuple[int, ...] = (1, 14)
  engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
  engram_max_ngram_size: int = 4
  engram_vocab_size: int = 16000000
  engram_n_heads: int = 8
  engram_head_dim: int = 256
  engram_pad_id: int = 2
  engram_compressed_vocab_size: int = 99092

  # DSpark (native MTP)
  dspark_block_size: int = 5
  dspark_noise_token_id: int = 128799
  dspark_target_layer_ids: tuple[int, ...] = (37, 38, 39)
  dspark_markov_rank: int = 256
  dspark_n_routed_experts: int = 128
  dspark_n_activated_experts: int = 3

  # Special tokens / optional VL flag
  bos_token_id: int = 0
  eos_token_id: int = 1
  pad_token_id: int = 2
  image_token_id: int = 129264
  vision_n_layers: int = 0

  @property
  def vision_enabled(self) -> bool:
    return self.vision_n_layers > 0

  @property
  def engram_n_hash_cols(self) -> int:
    return max(0, self.engram_max_ngram_size - 1) * self.engram_n_heads

  def get_moe_config(self, layer_id: int) -> tuple[int, int]:
    if layer_id < self.n_layers:
      return self.n_routed_experts, self.n_activated_experts
    return (
      self.dspark_n_routed_experts or self.n_routed_experts,
      self.dspark_n_activated_experts or self.n_activated_experts,
    )

  @classmethod
  def from_json(cls, path: str | Path, **overrides: Any) -> "DSV41Config":
    """Load config from either HF-style (`spark_config.json`, `config.json`) or flat `ref/inference/config.json`."""
    with open(path, "r", encoding="utf-8") as f:
      raw = json.load(f)

    tc = raw.get("text_config", raw)
    rs = tc.get("rope_scaling") or {}
    vc = raw.get("vision_config") or {}

    def _get(*keys: str, default: Any = None) -> Any:
      for k in keys:
        if k in tc and tc[k] is not None:
          return tc[k]
        if k in raw and raw[k] is not None:
          return raw[k]
      return default

    kw: dict[str, Any] = dict(
      vocab_size=int(_get("vocab_size", default=129280)),
      dim=int(_get("hidden_size", "dim", default=5120)),
      moe_inter_dim=int(_get("moe_intermediate_size", "moe_inter_dim", default=2304)),
      n_layers=int(_get("num_hidden_layers", "n_layers", default=40)),
      n_mtp_layers=int(_get("num_nextn_predict_layers", "n_mtp_layers", default=3)),
      n_heads=int(_get("num_attention_heads", "n_heads", default=64)),
      n_routed_experts=int(_get("n_routed_experts", default=384)),
      n_shared_experts=int(_get("n_shared_experts", default=1)),
      n_activated_experts=int(_get("num_experts_per_tok", "n_activated_experts", default=6)),
      score_func=str(_get("scoring_func", "score_func", default="sqrtsoftplus")),
      gate_temp=float(_get("gate_temp", default=1.0)),
      norm_topk_prob=bool(_get("norm_topk_prob", default=True)),
      route_scale=float(_get("routed_scaling_factor", "route_scale", default=1.5)),
      swiglu_limit=float(_get("swiglu_limit", default=10.0)),
      q_lora_rank=int(_get("q_lora_rank", default=1280)),
      head_dim=int(_get("head_dim", default=512)),
      rope_head_dim=int(_get("qk_rope_head_dim", "rope_head_dim", default=64)),
      norm_eps=float(_get("rms_norm_eps", "norm_eps", default=1e-20)),
      o_groups=int(_get("o_groups", default=8)),
      o_lora_rank=int(_get("o_lora_rank", default=1024)),
      window_size=int(_get("sliding_window", "window_size", default=128)),
      compress_ratios=tuple(int(v) for v in _get("compress_ratios", default=cls.compress_ratios)),
      kv_source_layers=tuple(int(v) for v in _get("kv_source_layer_ids", "kv_source_layers", default=(2, 8, 14, 20))),
      index_source_layers=tuple(
        int(v) for v in _get("index_source_layer_ids", "index_source_layers", default=(2, 8, 14, 20, 24, 28, 32, 36))
      ),
      compress_rope_theta=float(_get("compress_rope_theta", default=160000.0)),
      original_seq_len=int(
        rs.get("original_max_position_embeddings", _get("original_seq_len", default=65536))
      ),
      rope_theta=float(_get("rope_theta", default=10000.0)),
      rope_factor=float(rs.get("factor", _get("rope_factor", default=16.0))),
      beta_fast=float(rs.get("beta_fast", _get("beta_fast", default=32.0))),
      beta_slow=float(rs.get("beta_slow", _get("beta_slow", default=1.0))),
      index_n_heads=int(_get("index_n_heads", default=32)),
      index_head_dim=int(_get("index_head_dim", default=128)),
      index_topk=int(_get("index_topk", default=512)),
      candidate_source_layer=int(_get("candidate_source_layer_id", "candidate_source_layer", default=20)),
      candidate_topk_blocks=int(_get("candidate_topk_blocks", default=2048)),
      candidate_block_size=int(_get("candidate_block_size", default=8)),
      hc_mult=int(_get("hc_mult", default=4)),
      hc_sinkhorn_iters=int(_get("hc_sinkhorn_iters", default=20)),
      hc_eps=float(_get("hc_eps", default=1e-6)),
      engram_layer_ids=tuple(int(v) for v in _get("engram_layer_ids", default=(1, 14))),
      engram_num_embeddings=tuple(int(v) for v in _get("engram_num_embeddings", default=(384006168, 384016682))),
      engram_max_ngram_size=int(_get("engram_max_ngram_size", default=4)),
      engram_vocab_size=int(_get("engram_vocab_size", default=16000000)),
      engram_n_heads=int(_get("engram_n_heads", default=8)),
      engram_head_dim=int(_get("engram_head_dim", default=256)),
      engram_pad_id=int(_get("engram_pad_token_id", "engram_pad_id", default=2)),
      engram_compressed_vocab_size=int(_get("engram_compressed_vocab_size", default=99092)),
      dspark_block_size=int(_get("dspark_block_size", default=5)),
      dspark_noise_token_id=int(_get("dspark_noise_token_id", default=128799)),
      dspark_target_layer_ids=tuple(int(v) for v in _get("dspark_target_layer_ids", default=(37, 38, 39))),
      dspark_markov_rank=int(_get("dspark_markov_rank", default=256)),
      dspark_n_routed_experts=int(_get("dspark_n_routed_experts", default=128)),
      dspark_n_activated_experts=int(_get("dspark_num_experts_per_tok", "dspark_n_activated_experts", default=3)),
      bos_token_id=int(_get("bos_token_id", default=0)),
      eos_token_id=int(_get("eos_token_id", default=1)),
      pad_token_id=int(_get("pad_token_id", default=2)),
      image_token_id=int(_get("image_token_id", default=129264)),
      vision_n_layers=int(vc.get("num_hidden_layers", _get("vision_n_layers", default=0))),
    )
    kw.update(overrides)
    return cls(**kw)

  @classmethod
  def tiny_test(cls, **overrides: Any) -> "DSV41Config":
    """Compact synthetic configuration exercising every V4.1 feature (mHC, Engram, CSA2, 2-level Indexer, MoE, DSpark)."""
    kw: dict[str, Any] = dict(
      max_batch_size=2,
      max_seq_len=64,
      temperature=0.0,
      vocab_size=256,
      n_layers=5,
      n_mtp_layers=2,
      dim=128,
      moe_inter_dim=128,
      n_heads=8,
      head_dim=64,
      rope_head_dim=16,
      q_lora_rank=64,
      o_lora_rank=32,
      o_groups=4,
      window_size=8,
      compress_ratios=(0, 2, 2, 1, 1, 0, 0),
      kv_source_layers=(1, 3),
      index_source_layers=(1, 3, 4),
      candidate_source_layer=3,
      # (candidate_topk_blocks - 1) * candidate_block_size + 1 >= index_topk (mirrors prod 2047*8+1 >> 512)
      # so a partial newest block still leaves >= index_topk finite candidates (no -inf topk tie-break).
      candidate_topk_blocks=3,
      candidate_block_size=2,
      index_n_heads=4,
      index_head_dim=32,
      index_topk=4,
      hc_mult=4,
      hc_sinkhorn_iters=20,
      hc_eps=1e-6,
      norm_eps=1e-20,
      engram_layer_ids=(1,),
      engram_num_embeddings=(128,),
      engram_max_ngram_size=3,
      engram_vocab_size=16,
      engram_n_heads=2,
      engram_head_dim=16,
      engram_pad_id=2,
      engram_compressed_vocab_size=64,
      n_routed_experts=8,
      n_shared_experts=1,
      n_activated_experts=2,
      score_func="sqrtsoftplus",
      gate_temp=1.0,
      norm_topk_prob=True,
      dspark_block_size=5,
      dspark_noise_token_id=7,
      dspark_target_layer_ids=(3, 4),
      dspark_markov_rank=32,
      dspark_n_routed_experts=4,
      dspark_n_activated_experts=2,
      swiglu_limit=10.0,
      route_scale=1.5,
      rope_theta=10000.0,
      compress_rope_theta=40000.0,
      original_seq_len=0,
      rope_factor=16.0,
      beta_fast=32.0,
      beta_slow=1.0,
      vision_n_layers=0,
    )
    kw.update(overrides)
    return cls(**kw)


# ---------------------------------------------------------------------------
# Exact Math Primitives
# ---------------------------------------------------------------------------
def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-20) -> Tensor:
  orig_dtype = x.dtype
  xf = x.cast(dtypes.float32)
  var = (xf * xf).mean(axis=-1, keepdim=True)
  y = xf * (var + float(eps)).rsqrt() * weight.cast(dtypes.float32)
  return y.cast(orig_dtype)


def softplus_f32(x: Tensor) -> Tensor:
  """Numerically stable FP32 softplus: log(1 + exp(x))."""
  xf = x.cast(dtypes.float32)
  return xf.maximum(0.0) + (1.0 + (-xf.abs()).exp()).log()


def precompute_rope_cos_sin(
  dim: int,
  seqlen: int,
  original_seq_len: int,
  base: float,
  factor: float,
  beta_fast: float,
  beta_slow: float,
  device: str = "CPU",
) -> tuple[Tensor, Tensor]:
  """Precompute interleaved RoPE cos/sin tables (`[seqlen, dim // 2]`, float32) with optional YaRN."""
  half = dim // 2
  freqs = [1.0 / (base ** (2.0 * i / dim)) for i in range(half)]
  if original_seq_len > 0:
    def _corrected_dim(rotations: float) -> float:
      return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

    low = max(math.floor(_corrected_dim(beta_fast)), 0)
    high = min(math.ceil(_corrected_dim(beta_slow)), dim - 1)
    denom = max(float(high - low), 1e-3)
    new_freqs: list[float] = []
    for i, f in enumerate(freqs):
      ramp = min(max((i - low) / denom, 0.0), 1.0)
      smooth = 1.0 - ramp
      new_freqs.append((f / factor) * (1.0 - smooth) + f * smooth)
    freqs = new_freqs

  freqs_t = Tensor(freqs, dtype=dtypes.float32, device=device)
  pos_t = Tensor.arange(seqlen, dtype=dtypes.float32).to(device)
  angles = pos_t.reshape(seqlen, 1) * freqs_t.reshape(1, half)
  return angles.cos().realize(), angles.sin().realize()


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor, inverse: bool = False) -> Tensor:
  """Rotate adjacent pairs `(x[..., 0::2], x[..., 1::2])` as complex numbers.

  Accepts `[B, S, D]` or `[B, S, H, D]`. `cos` and `sin` have shape `[S, D // 2]` (float32).
  When `inverse=True`, conjugates the rotation (`cos - i*sin`).
  """
  orig_dtype = x.dtype
  xf = x.cast(dtypes.float32)
  *lead, d = xf.shape
  half = d // 2
  pairs = xf.reshape(*lead, half, 2)
  re = pairs[..., 0]
  im = pairs[..., 1]
  if len(lead) == 2:
    c = cos.reshape(1, lead[1], half)
    s = sin.reshape(1, lead[1], half)
  elif len(lead) == 3:
    c = cos.reshape(1, lead[1], 1, half)
    s = sin.reshape(1, lead[1], 1, half)
  else:
    raise ValueError(f"Unsupported tensor shape for apply_rotary_emb: {x.shape}")
  if inverse:
    out_re = re * c + im * s
    out_im = im * c - re * s
  else:
    out_re = re * c - im * s
    out_im = re * s + im * c
  out = Tensor.stack(out_re, out_im, dim=-1).reshape(*lead, d)
  return out.cast(orig_dtype)


def apply_rope_tail(x: Tensor, cos: Tensor, sin: Tensor, rope_head_dim: int, inverse: bool = False) -> Tensor:
  """Apply RoPE only to the last `rope_head_dim` elements along the final axis."""
  d = x.shape[-1]
  nope_d = d - rope_head_dim
  if nope_d == 0:
    return apply_rotary_emb(x, cos, sin, inverse=inverse)
  return Tensor.cat(x[..., :nope_d], apply_rotary_emb(x[..., nope_d:], cos, sin, inverse=inverse), dim=-1)


def hc_split_sinkhorn(
  mixes: Tensor,
  hc_scale: Tensor,
  hc_base: Tensor,
  hc_mult: int = 4,
  sinkhorn_iters: int = 20,
  eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
  """Exact match to `ref/inference/kernel.py::hc_split_sinkhorn_kernel`."""
  b, s, _ = mixes.shape
  hc = hc_mult
  mf = mixes.cast(dtypes.float32)
  sf = hc_scale.cast(dtypes.float32)
  bf = hc_base.cast(dtypes.float32)

  s0 = sf[0:1].reshape(1, 1, 1)
  s1 = sf[1:2].reshape(1, 1, 1)
  s2 = sf[2:3].reshape(1, 1, 1, 1)

  pre = (mf[:, :, :hc] * s0 + bf[:hc].reshape(1, 1, hc)).sigmoid() + float(eps)
  post = 2.0 * (mf[:, :, hc : 2 * hc] * s1 + bf[hc : 2 * hc].reshape(1, 1, hc)).sigmoid()
  comb_raw = (
    mf[:, :, 2 * hc :].reshape(b, s, hc, hc) * s2
    + bf[2 * hc :].reshape(1, 1, hc, hc)
  )

  # Iteration 1: row softmax + eps, then col normalize
  comb = comb_raw.softmax(axis=-1) + float(eps)
  comb = comb / (comb.sum(axis=-2, keepdim=True) + float(eps))

  # Remaining sinkhorn_iters - 1 iterations: alternating row & col normalize
  for _ in range(sinkhorn_iters - 1):
    comb = comb / (comb.sum(axis=-1, keepdim=True) + float(eps))
    comb = comb / (comb.sum(axis=-2, keepdim=True) + float(eps))

  return pre, post, comb


def make_identity_pre_mix(bsz: int, seqlen: int, hc_mult: int, device: str = "CPU") -> Tensor:
  """Initial one-hot pre_mix `[1, 0, ..., 0]` of shape `[B, S, hc_mult]` (float32)."""
  vec = [1.0] + [0.0] * (hc_mult - 1)
  return Tensor(vec, dtype=dtypes.float32, device=device).reshape(1, 1, hc_mult).expand(bsz, seqlen, hc_mult).contiguous()


def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int, device: str = "CPU") -> Tensor:
  """Exact match to `ref/inference/model.py::get_window_topk_idxs`."""
  if start_pos == 0:
    k = min(seqlen, window_size)
    rows: list[list[int]] = []
    for q_pos in range(seqlen):
      base = max(q_pos - window_size + 1, 0)
      rows.append([base + j if base + j <= q_pos else -1 for j in range(k)])
    idxs = Tensor(rows, dtype=dtypes.int32, device=device)  # [seqlen, k]
  else:
    oldest = start_pos % window_size + 1
    ring = list(range(oldest, window_size)) + list(range(oldest))
    row = [v if v <= start_pos else -1 for v in ring]
    idxs = Tensor([row], dtype=dtypes.int32, device=device)  # [1, window_size]
  return idxs.unsqueeze(0).expand(bsz, idxs.shape[0], idxs.shape[1]).contiguous()


def get_dspark_topk_idxs(window_size: int, bsz: int, block_size: int, start_pos: int, device: str = "CPU") -> Tensor:
  """Exact match to `ref/inference/model.py::get_dspark_topk_idxs`."""
  assert start_pos > 0
  slots = list(range(min(window_size, start_pos + 1))) + [window_size + j for j in range(block_size)]
  return Tensor(slots, dtype=dtypes.int32, device=device).reshape(1, 1, len(slots)).expand(bsz, block_size, len(slots)).contiguous()


def select_candidate_blocks(
  logits: Tensor,
  compress_lens: Tensor | int,
  topk_blocks: int,
  block_size: int,
) -> Tensor:
  """Exact match to `ref/inference/model.py::select_candidate_blocks`.

  Returns a bool mask `[B, S, width]`.
  """
  b, s, width = logits.shape
  pad_len = (-width) % block_size
  if pad_len > 0:
    scores = logits.pad(((0, 0), (0, 0), (0, pad_len)), value=-math.inf)
  else:
    scores = logits
  num_blocks = (width + pad_len) // block_size
  scores = scores.reshape(b, s, num_blocks, block_size).max(axis=-1)

  # Pin the block containing the newest reachable compressed position with +inf.
  block_ar = Tensor.arange(num_blocks, dtype=dtypes.int32).to(logits.device).reshape(1, 1, num_blocks)
  if isinstance(compress_lens, int):
    last_idx = (compress_lens - 1) // block_size  # Python floor div: -1 when compress_lens == 0
    is_last = block_ar == last_idx
  else:
    cl = compress_lens.reshape(1, s, 1).cast(dtypes.int32)
    last_idx = (cl > 0).where((cl - 1).maximum(0) // block_size, -1)
    is_last = block_ar == last_idx
  scores = is_last.where(math.inf, scores)

  k_blk = min(topk_blocks, num_blocks)
  top_vals, top_idxs = scores.topk(k_blk, dim=-1)
  keep = Tensor.zeros(b, s, num_blocks, dtype=dtypes.bool, device=logits.device).scatter(
    -1, top_idxs, top_vals > -math.inf
  )
  keep = keep.unsqueeze(-1).expand(b, s, num_blocks, block_size).reshape(b, s, num_blocks * block_size)
  return keep[:, :, :width]


def sparse_attn(
  q: Tensor,
  kv: Tensor,
  attn_sink: Tensor,
  topk_idxs: Tensor,
  softmax_scale: float,
) -> Tensor:
  """Exact match to `ref/inference/kernel.py::sparse_attn_kernel`.

  `q`: `[B, M, H, D]`, `kv`: `[B, N, D]`, `attn_sink`: `[H]` (f32), `topk_idxs`: `[B, M, K]` (int32, -1 = masked).
  """
  b, m, h, d = q.shape
  k = topk_idxs.shape[-1]
  valid = topk_idxs >= 0  # [B, M, K]
  safe_idxs = valid.where(topk_idxs, 0).cast(dtypes.int32)
  flat_idxs = safe_idxs.reshape(b, m * k, 1).expand(b, m * k, d)
  kv_g = kv.gather(1, flat_idxs).reshape(b, m, k, d)
  kv_g = valid.reshape(b, m, k, 1).where(kv_g, 0.0)

  qf = q.cast(dtypes.float32)      # [B, M, H, D]
  kvf = kv_g.cast(dtypes.float32)  # [B, M, K, D]
  scores = (qf @ kvf.transpose(-1, -2)) * float(softmax_scale)  # [B, M, H, K]
  valid4 = valid.reshape(b, m, 1, k)
  scores = valid4.where(scores, -math.inf)

  # Include learnable attn_sink in the softmax denominator (stable via max(scores, sink))
  sink = attn_sink.cast(dtypes.float32).reshape(1, 1, h, 1)
  scores_max = scores.max(axis=-1, keepdim=True).maximum(sink)
  exp_scores = valid4.where((scores - scores_max).exp(), 0.0)
  exp_sink = (sink - scores_max).exp()
  denom = exp_scores.sum(axis=-1, keepdim=True) + exp_sink
  probs = exp_scores / denom
  o = probs @ kvf  # [B, M, H, D]
  return o.cast(q.dtype)


def sample_tokens(logits: Tensor, temperature: float = 0.0) -> Tensor:
  """Greedy argmax when `temperature == 0`, otherwise Gumbel-max sampling."""
  if temperature <= 0.0:
    return logits.argmax(axis=-1).cast(dtypes.int32)
  scaled = logits.cast(dtypes.float32) / max(float(temperature), 1e-5)
  probs = scaled.softmax(axis=-1)
  u = Tensor.rand(*probs.shape, dtype=dtypes.float32, device=logits.device).maximum(1e-12)
  gumbel_exp = -u.log()
  return (probs / gumbel_exp).argmax(axis=-1).cast(dtypes.int32)


# ---------------------------------------------------------------------------
# Pluggable Linear / Embedding / Expert Protocols
# ---------------------------------------------------------------------------
class LinearProtocol(Protocol):
  def __call__(self, x: Tensor) -> Tensor: ...


class ExpertBackendProtocol(Protocol):
  def __call__(self, layer_id: int, x: Tensor, weights: Tensor, indices: Tensor) -> Tensor: ...


class EngramReaderProtocol(Protocol):
  def __call__(self, layer_id: int, hash_ids: Tensor) -> Tensor: ...


_LAZY_WEIGHT_INIT: bool = False


class DenseLinear:
  """Clean dense Linear (`y = x @ W^T + b`), replaceable by any EXL3 linear callable."""

  def __init__(
    self,
    in_features: int,
    out_features: int,
    bias: bool = False,
    *,
    compute_dtype: Any = None,
    device: str = "CPU",
    dtype: Any = dtypes.float32,
  ):
    self.in_features = in_features
    self.out_features = out_features
    self.compute_dtype = compute_dtype
    self.device = device
    self.weight = None if _LAZY_WEIGHT_INIT else Tensor.zeros(out_features, in_features, dtype=dtype, device=device).contiguous().realize()
    self.bias = (
      (None if _LAZY_WEIGHT_INIT else Tensor.zeros(out_features, dtype=dtype, device=device).contiguous().realize()) if bias else None
    )

  def load_weight(self, w: Tensor, b: Tensor | None = None) -> None:
    assert tuple(w.shape) == (self.out_features, self.in_features), (
      f"Linear weight shape mismatch: got {w.shape}, expected {(self.out_features, self.in_features)}"
    )
    self.weight = w.to(self.device).realize()
    if b is not None:
      assert tuple(b.shape) == (self.out_features,)
      self.bias = b.to(self.device).realize()

  def __call__(self, x: Tensor) -> Tensor:
    if self.compute_dtype is not None:
      w = self.weight.cast(self.compute_dtype)
      b = self.bias.cast(self.compute_dtype) if self.bias is not None else None
      return x.cast(self.compute_dtype).linear(w.T, b)
    w = self.weight if self.weight.dtype == x.dtype else self.weight.cast(x.dtype)
    b = None if self.bias is None else (self.bias if self.bias.dtype == x.dtype else self.bias.cast(x.dtype))
    return x.linear(w.T, b)


class DenseEmbedding:
  """Token embedding table (dense Tensor or pluggable `embed_fn` such as `Exl3TokenEmbedding`)."""

  def __init__(self, vocab_size: int, dim: int, *, device: str = "CPU", dtype: Any = dtypes.float32):
    self.vocab_size = vocab_size
    self.dim = dim
    self.device = device
    self.weight = None if _LAZY_WEIGHT_INIT else Tensor.zeros(vocab_size, dim, dtype=dtype, device=device).contiguous().realize()
    self.embed_fn: Callable[[Tensor], Tensor] | None = None

  def load_weight(self, w: Tensor) -> None:
    assert tuple(w.shape) == (self.vocab_size, self.dim), f"Embed shape {w.shape} != {(self.vocab_size, self.dim)}"
    self.weight = w.to(self.device).realize()

  def __call__(self, ids: Tensor) -> Tensor:
    if self.embed_fn is not None:
      return self.embed_fn(ids)
    return self.weight[ids.cast(dtypes.int32)]


class DSV41RMSNorm:
  def __init__(self, dim: int, eps: float = 1e-20, *, device: str = "CPU", dtype: Any = dtypes.float32):
    self.dim = dim
    self.eps = float(eps)
    self.device = device
    self.weight = Tensor.ones(dim, dtype=dtype, device=device).contiguous().realize()

  def load_weight(self, w: Tensor) -> None:
    assert tuple(w.shape) == (self.dim,), f"RMSNorm weight shape {w.shape} != {(self.dim,)}"
    self.weight = w.to(self.device).realize()

  def __call__(self, x: Tensor) -> Tensor:
    return rms_norm(x, self.weight, self.eps)


class DSV41Head:
  """Output LM head producing FP32 logits (supports dense weight or pluggable EXL3 linear)."""

  def __init__(self, vocab_size: int, dim: int, *, device: str = "CPU"):
    self.vocab_size = vocab_size
    self.dim = dim
    self.device = device
    self.proj: LinearProtocol = DenseLinear(
      dim, vocab_size, compute_dtype=dtypes.float32, device=device, dtype=dtypes.float32
    )

  @property
  def weight(self) -> Tensor:
    assert isinstance(self.proj, DenseLinear)
    return self.proj.weight

  @weight.setter
  def weight(self, w: Tensor) -> None:
    assert isinstance(self.proj, DenseLinear)
    self.proj.load_weight(w.cast(dtypes.float32))

  def __call__(self, x: Tensor, full_logits: bool = False) -> Tensor:
    if not full_logits:
      x = x[:, -1]
    return self.proj(x.cast(dtypes.float32)).cast(dtypes.float32)


# ---------------------------------------------------------------------------
# Engram Module (L1, L14)
# ---------------------------------------------------------------------------
class DSV41Engram:
  """Writes n-gram memory lookup into the 4-stream residual with normalized signed-sqrt sigmoid gate.

  Supports BOTH:
    - Pre-fetched `engram_emb` of shape `[B, L, n_hash_cols * engram_head_dim]` (from `CP2EngramReader`)
    - `hash_ids` of shape `[B, L, n_hash_cols]` with either a pluggable `engram_reader(layer_id, hash_ids)`
      or a local dense `embed_table` (`[num_embeddings, engram_head_dim]`) for synthetic tests.
  """

  def __init__(self, cfg: DSV41Config, layer_id: int, *, device: str = "CPU", dtype: Any = dtypes.float32):
    self.layer_id = layer_id
    self.layer_hash_index = cfg.engram_layer_ids.index(layer_id)
    self.dim = cfg.dim
    self.hc_mult = cfg.hc_mult
    self.eps = cfg.norm_eps
    self.clamp_value = 1e-6
    self.n_hash_cols = cfg.engram_n_hash_cols
    self.head_dim = cfg.engram_head_dim
    self.device = device

    self.wkv: LinearProtocol = DenseLinear(
      self.n_hash_cols * self.head_dim,
      cfg.dim * (cfg.hc_mult + 1),
      device=device,
      dtype=dtype,
    )
    self.q_weight = Tensor.ones(cfg.hc_mult, cfg.dim, dtype=dtypes.float32, device=device).contiguous().realize()
    self.k_weight = Tensor.ones(cfg.hc_mult, cfg.dim, dtype=dtypes.float32, device=device).contiguous().realize()

    # Optional local dense embedding table (allocated only when loaded/used in synthetic tests)
    self.embed_table: Tensor | None = None
    self.engram_reader: EngramReaderProtocol | None = None

  def load_embed_table(self, table: Tensor) -> None:
    self.embed_table = table.to(self.device).realize()

  def _fetch_emb(self, engram_emb: Tensor | None, hash_ids: Tensor | None) -> Tensor:
    if engram_emb is not None:
      return engram_emb
    assert hash_ids is not None, f"Engram L{self.layer_id} requires either engram_emb or hash_ids"
    if self.engram_reader is not None:
      return self.engram_reader(self.layer_id, hash_ids)
    assert self.embed_table is not None, f"Engram L{self.layer_id} has neither engram_reader nor embed_table"
    b, seqlen, n_cols = hash_ids.shape
    gathered = self.embed_table[hash_ids.cast(dtypes.int32)]  # [B, L, n_cols, head_dim]
    return gathered.reshape(b, seqlen, n_cols * self.head_dim)

  def __call__(
    self,
    x: Tensor,
    *,
    engram_emb: Tensor | None = None,
    hash_ids: Tensor | None = None,
    token_mask: Tensor | None = None,
  ) -> Tensor:
    """`x`: `[B, L, hc_mult, dim]`."""
    b, seqlen, _, _ = x.shape
    emb = self._fetch_emb(engram_emb, hash_ids)
    kv = self.wkv(emb.cast(x.dtype))
    key = kv[..., : self.hc_mult * self.dim].cast(dtypes.float32).reshape(b, seqlen, self.hc_mult, self.dim)
    value = kv[..., self.hc_mult * self.dim :].cast(dtypes.float32)  # [B, L, dim]

    weight = self.q_weight.cast(dtypes.float32) * self.k_weight.cast(dtypes.float32)  # [hc_mult, dim]
    h = x.cast(dtypes.float32)
    rstd = (
      ((h * h).mean(axis=-1) + float(self.eps)).rsqrt()
      * ((key * key).mean(axis=-1) + float(self.eps)).rsqrt()
    )
    dot = (h * weight.reshape(1, 1, self.hc_mult, self.dim) * key).sum(axis=-1) * rstd * (self.dim ** -0.5)
    # Exact match to torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot)
    mag = dot.abs().maximum(self.clamp_value).sqrt()
    signed = (dot < 0.0).where(-mag, mag)
    gate = signed.sigmoid()
    if token_mask is not None:
      gate = token_mask.unsqueeze(-1).where(gate, 0.0)
    return (h + gate.unsqueeze(-1) * value.unsqueeze(-2)).cast(x.dtype)


# ---------------------------------------------------------------------------
# CSA2 Sparse Attention: Shared Runtime, Compressor, Indexer, Attention
# ---------------------------------------------------------------------------
class SharedAttentionRuntime:
  """Inter-layer handoff of shared compressed KV, index keys, top-k indices, and candidate masks."""

  def __init__(self) -> None:
    self.compress_kv: Tensor | None = None
    self.index_k: Tensor | None = None
    self.topk_idxs: Tensor | None = None
    self.candidates: Tensor | None = None

  def clear(self) -> None:
    self.compress_kv = None
    self.index_k = None
    self.topk_idxs = None
    self.candidates = None


class DSV41Compressor:
  """Pools `compress_ratio` tokens into 1 pre-RoPE KV latent with FP32 softmax gating (`ratio > 1`)
  or a plain norm(wkv(x)) projection (`ratio == 1`)."""

  def __init__(self, cfg: DSV41Config, layer_id: int, *, device: str = "CPU", dtype: Any = dtypes.float32):
    self.compress_ratio = cfg.compress_ratios[layer_id]
    self.head_dim = cfg.head_dim
    self.max_batch_size = cfg.max_batch_size
    self.device = device
    self.norm = DSV41RMSNorm(cfg.head_dim, cfg.norm_eps, device=device, dtype=dtype)
    w_dtype = dtypes.float32 if self.compress_ratio > 1 else dtype
    w_comp = dtypes.float32 if self.compress_ratio > 1 else None
    self.wkv: LinearProtocol = DenseLinear(
      cfg.dim, cfg.head_dim, compute_dtype=w_comp, device=device, dtype=w_dtype
    )
    self.wgate: LinearProtocol | None = None
    self.kv_state: Tensor | None = None
    self.score_state: Tensor | None = None
    if self.compress_ratio > 1:
      self.wgate = DenseLinear(
        cfg.dim, cfg.head_dim, compute_dtype=dtypes.float32, device=device, dtype=dtypes.float32
      )
      self.reset_cache()

  def reset_cache(self) -> None:
    if self.compress_ratio > 1:
      state_shape = (self.max_batch_size, self.compress_ratio, self.head_dim)
      self.kv_state = Tensor.zeros(*state_shape, dtype=dtypes.float32, device=self.device).contiguous().realize()
      self.score_state = Tensor.full(state_shape, -math.inf, dtype=dtypes.float32, device=self.device).contiguous().realize()

  def __call__(self, x: Tensor, start_pos: int) -> Tensor | None:
    bsz, seqlen, _ = x.shape
    ratio = self.compress_ratio
    orig_dtype = x.dtype
    if ratio == 1:
      return self.norm(self.wkv(x))

    assert self.wgate is not None and self.kv_state is not None and self.score_state is not None
    xf = x.cast(dtypes.float32)
    kv = self.wkv(xf).cast(dtypes.float32)
    score = self.wgate(xf).cast(dtypes.float32)

    if start_pos == 0:
      should_compress = seqlen >= ratio
      remainder = seqlen % ratio
      cutoff = seqlen - remainder
      if remainder > 0:
        self.kv_state[:bsz, :remainder].assign(kv[:, cutoff:]).realize()
        self.score_state[:bsz, :remainder].assign(score[:, cutoff:]).realize()
      if not should_compress:
        return None
      kv_full = kv[:, :cutoff].reshape(bsz, cutoff // ratio, ratio, self.head_dim)
      score_full = score[:, :cutoff].reshape(bsz, cutoff // ratio, ratio, self.head_dim)
      pooled = (kv_full * score_full.softmax(axis=2)).sum(axis=2)
    else:
      assert seqlen == 1, f"Decode Compressor expects seqlen=1, got {seqlen}"
      should_compress = (start_pos + 1) % ratio == 0
      slot = start_pos % ratio
      self.kv_state[:bsz, slot : slot + 1].assign(kv).realize()
      self.score_state[:bsz, slot : slot + 1].assign(score).realize()
      if not should_compress:
        return None
      kv_buf = self.kv_state[:bsz]
      sc_buf = self.score_state[:bsz]
      pooled = (kv_buf * sc_buf.softmax(axis=1)).sum(axis=1, keepdim=True)

    return self.norm(pooled.cast(orig_dtype))


class DSV41Indexer:
  """Two-level sparse KV indexer matching `ref/inference/model.py::Indexer`."""

  def __init__(self, cfg: DSV41Config, layer_id: int, *, device: str = "CPU", dtype: Any = dtypes.float32):
    self.layer_id = layer_id
    self.owns_k = layer_id in cfg.kv_source_layers
    self.compress_ratio = cfg.compress_ratios[layer_id]
    self.is_candidate_source = layer_id == cfg.candidate_source_layer
    self.uses_candidates = 0 <= cfg.candidate_source_layer < layer_id
    self.candidate_topk_blocks = cfg.candidate_topk_blocks
    self.candidate_block_size = cfg.candidate_block_size
    self.dim = cfg.dim
    self.n_heads = cfg.index_n_heads
    self.index_head_dim = cfg.index_head_dim
    self.rope_head_dim = cfg.rope_head_dim
    self.index_topk = cfg.index_topk
    self.q_lora_rank = cfg.q_lora_rank
    self.softmax_scale = self.index_head_dim ** -0.5
    self.max_batch_size = cfg.max_batch_size
    self.max_compress_len = cfg.max_seq_len // self.compress_ratio
    self.device = device
    self.dtype = dtype

    self.wq_b: LinearProtocol = DenseLinear(
      self.q_lora_rank, self.n_heads * self.index_head_dim, device=device, dtype=dtype
    )
    self.weights_proj: LinearProtocol = DenseLinear(self.dim, self.n_heads, device=device, dtype=dtype)
    self.wk: LinearProtocol | None = None
    self.k_norm: DSV41RMSNorm | None = None
    self.k_cache: Tensor | None = None
    if self.owns_k:
      self.wk = DenseLinear(cfg.head_dim, self.index_head_dim, device=device, dtype=dtype)
      self.k_norm = DSV41RMSNorm(self.index_head_dim, cfg.norm_eps, device=device, dtype=dtype)
      self.reset_cache()

  def reset_cache(self) -> None:
    if self.owns_k:
      self.k_cache = Tensor.zeros(
        self.max_batch_size, self.max_compress_len, self.index_head_dim, dtype=self.dtype, device=self.device
      ).contiguous().realize()

  def __call__(
    self,
    x: Tensor,
    qr: Tensor,
    latent: Tensor | None,
    start_pos: int,
    offset: int,
    rope_cos: Tensor,
    rope_sin: Tensor,
    shared: SharedAttentionRuntime,
  ) -> Tensor:
    bsz, seqlen, _ = x.shape
    ratio = self.compress_ratio
    rd = self.rope_head_dim
    end_pos = start_pos + seqlen

    # Append index keys when a compression group completes.
    if self.owns_k and latent is not None:
      assert self.wk is not None and self.k_norm is not None and self.k_cache is not None
      if start_pos == 0:
        n_groups = seqlen // ratio
        pos_idx = Tensor([j * ratio for j in range(n_groups)], dtype=dtypes.int32, device=self.device)
        k_cos = rope_cos[pos_idx]
        k_sin = rope_sin[pos_idx]
      else:
        p = start_pos + 1 - ratio
        k_cos = rope_cos[p : p + 1]
        k_sin = rope_sin[p : p + 1]
      k = self.k_norm(self.wk(latent))
      k = apply_rope_tail(k, k_cos, k_sin, rd, inverse=False)
      dst_start = start_pos // ratio
      self.k_cache[:bsz, dst_start : dst_start + k.shape[1]].assign(k).realize()

    if self.owns_k:
      shared.index_k = self.k_cache

    q = self.wq_b(qr).reshape(bsz, seqlen, self.n_heads, self.index_head_dim)
    q = apply_rope_tail(q, rope_cos[start_pos:end_pos], rope_sin[start_pos:end_pos], rd, inverse=False)

    assert shared.index_k is not None
    compress_len = end_pos // ratio
    index_k = shared.index_k[:bsz, :compress_len]  # [B, Tc, index_head_dim]

    weights = self.weights_proj(x).cast(dtypes.float32) * (self.softmax_scale * (self.n_heads ** -0.5))  # [B, S, H]
    # einsum("bshd,btd->bsht") -> q: [B, S, H, D], index_k.T: [B, 1, D, Tc]
    scores = q.cast(dtypes.float32) @ index_k.cast(dtypes.float32).transpose(-1, -2).unsqueeze(1)  # [B, S, H, Tc]
    index_score = (scores.relu() * weights.unsqueeze(-1)).sum(axis=2)  # [B, S, Tc]

    # Causal visibility mask over compressed groups
    if start_pos == 0:
      cl_list = [(q_pos + 1) // ratio for q_pos in range(seqlen)]
      compress_lens: Tensor | int = Tensor(cl_list, dtype=dtypes.int32, device=self.device).reshape(seqlen, 1)
      k_ar = Tensor.arange(compress_len, dtype=dtypes.int32).to(self.device).reshape(1, compress_len)
      unreach = (k_ar >= compress_lens).unsqueeze(0)  # [1, S, Tc]
      index_score = unreach.where(-math.inf, index_score)
    else:
      compress_lens = compress_len

    # Two-level candidate block selection
    if self.is_candidate_source:
      shared.candidates = select_candidate_blocks(
        index_score, compress_lens, self.candidate_topk_blocks, self.candidate_block_size
      )
    elif self.uses_candidates:
      assert shared.candidates is not None
      index_score = shared.candidates.where(index_score, -math.inf)

    topk = min(self.index_topk, compress_len)
    _, raw_idxs = index_score.topk(topk, dim=-1)
    idxs, _ = raw_idxs.cast(dtypes.int32).sort(dim=-1)
    if isinstance(compress_lens, int):
      valid = idxs < compress_lens
    else:
      valid = idxs < compress_lens.unsqueeze(0)
    return valid.where(idxs + int(offset), -1).cast(dtypes.int32)


class DSV41Attention:
  """CSA2 Latent Attention: sliding window + compressed sparse KV + 8-slice grouped `wo_a` -> `wo_b`."""

  def __init__(self, cfg: DSV41Config, layer_id: int, *, device: str = "CPU", dtype: Any = dtypes.float32):
    self.layer_id = layer_id
    self.dim = cfg.dim
    self.n_heads = cfg.n_heads
    self.q_lora_rank = cfg.q_lora_rank
    self.o_lora_rank = cfg.o_lora_rank
    self.head_dim = cfg.head_dim
    self.rope_head_dim = cfg.rope_head_dim
    self.nope_head_dim = cfg.head_dim - cfg.rope_head_dim
    self.n_groups = cfg.o_groups
    self.group_in_dim = (cfg.n_heads * cfg.head_dim) // cfg.o_groups
    self.window_size = cfg.window_size
    self.compress_ratio = cfg.compress_ratios[layer_id]
    self.eps = cfg.norm_eps
    self.softmax_scale = cfg.head_dim ** -0.5
    self.max_batch_size = cfg.max_batch_size
    self.max_seq_len = cfg.max_seq_len
    self.device = device
    self.dtype = dtype

    self.attn_sink = Tensor.zeros(self.n_heads, dtype=dtypes.float32, device=device).contiguous().realize()
    self.wq_a: LinearProtocol = DenseLinear(self.dim, self.q_lora_rank, device=device, dtype=dtype)
    self.q_norm = DSV41RMSNorm(self.q_lora_rank, self.eps, device=device, dtype=dtype)
    self.wq_b: LinearProtocol = DenseLinear(self.q_lora_rank, self.n_heads * self.head_dim, device=device, dtype=dtype)
    self.wkv: LinearProtocol = DenseLinear(self.dim, self.head_dim, device=device, dtype=dtype)
    self.kv_norm = DSV41RMSNorm(self.head_dim, self.eps, device=device, dtype=dtype)

    # Grouped wo_a represented as `o_groups` explicit slices (`wo_a.slice.0..7` in One-DGX-Spark)
    self.wo_a_slices: list[LinearProtocol] = [
      DenseLinear(self.group_in_dim, self.o_lora_rank, device=device, dtype=dtype)
      for _ in range(self.n_groups)
    ]
    self.wo_b: LinearProtocol = DenseLinear(self.n_groups * self.o_lora_rank, self.dim, device=device, dtype=dtype)

    is_backbone = layer_id < cfg.n_layers
    self.is_kv_source = is_backbone and layer_id in cfg.kv_source_layers
    self.is_index_source = is_backbone and layer_id in cfg.index_source_layers
    self.compressor: DSV41Compressor | None = (
      DSV41Compressor(cfg, layer_id, device=device, dtype=dtype) if self.is_kv_source else None
    )
    self.indexer: DSV41Indexer | None = (
      DSV41Indexer(cfg, layer_id, device=device, dtype=dtype) if self.is_index_source else None
    )

    self.window_kv_cache: Tensor
    self.compress_kv_cache: Tensor | None = None
    self.reset_cache()

    if self.compress_ratio:
      orig_seq_len, rope_theta = cfg.original_seq_len, cfg.compress_rope_theta
    else:
      orig_seq_len, rope_theta = 0, cfg.rope_theta
    self.rope_cos, self.rope_sin = precompute_rope_cos_sin(
      self.rope_head_dim,
      cfg.max_seq_len,
      orig_seq_len,
      rope_theta,
      cfg.rope_factor,
      cfg.beta_fast,
      cfg.beta_slow,
      device=device,
    )

  def reset_cache(self) -> None:
    self.window_kv_cache = Tensor.zeros(
      self.max_batch_size, self.window_size, self.head_dim, dtype=self.dtype, device=self.device
    ).contiguous().realize()
    if self.is_kv_source:
      self.compress_kv_cache = Tensor.zeros(
        self.max_batch_size,
        self.max_seq_len // self.compress_ratio,
        self.head_dim,
        dtype=self.dtype,
        device=self.device,
      ).contiguous().realize()
    if self.compressor is not None:
      self.compressor.reset_cache()
    if self.indexer is not None:
      self.indexer.reset_cache()

  def load_fused_wo_a(self, weight: Tensor) -> None:
    """Split a fused `[o_groups * o_lora_rank, group_in_dim]` `wo_a.weight` into `wo_a_slices[0..G-1]`."""
    expected = (self.n_groups * self.o_lora_rank, self.group_in_dim)
    assert tuple(weight.shape) == expected, f"wo_a fused shape {weight.shape} != {expected}"
    w3 = weight.reshape(self.n_groups, self.o_lora_rank, self.group_in_dim)
    for g in range(self.n_groups):
      sl = self.wo_a_slices[g]
      assert isinstance(sl, DenseLinear)
      sl.load_weight(w3[g].contiguous())

  def _project_output(self, o: Tensor) -> Tensor:
    bsz, seqlen, _, _ = o.shape
    og = o.reshape(bsz, seqlen, self.n_groups, self.group_in_dim)
    proj_slices = [self.wo_a_slices[g](og[:, :, g, :]) for g in range(self.n_groups)]
    o_cat = Tensor.cat(*proj_slices, dim=-1)
    return self.wo_b(o_cat)

  def _update_window_ring(self, kv: Tensor, start_pos: int) -> None:
    bsz, seqlen, _ = kv.shape
    win = self.window_size
    if start_pos == 0:
      if seqlen <= win:
        self.window_kv_cache[:bsz, :seqlen].assign(kv).realize()
      else:
        cutoff = seqlen % win
        tail = kv[:, -win:]
        if cutoff == 0:
          self.window_kv_cache[:bsz, :win].assign(tail).realize()
        else:
          self.window_kv_cache[:bsz, cutoff:win].assign(tail[:, : win - cutoff]).realize()
          self.window_kv_cache[:bsz, :cutoff].assign(tail[:, win - cutoff :]).realize()
    else:
      assert seqlen == 1, f"Decode window ring expects seqlen=1, got {seqlen}"
      slot = start_pos % win
      self.window_kv_cache[:bsz, slot : slot + 1].assign(kv).realize()

  def _window_kv(self, x: Tensor, cos: Tensor, sin: Tensor, start_pos: int) -> tuple[Tensor, Tensor]:
    bsz, seqlen, _ = x.shape
    kv = self.kv_norm(self.wkv(x))
    kv = apply_rope_tail(kv, cos, sin, self.rope_head_dim, inverse=False)
    self._update_window_ring(kv, start_pos)
    window_kv = kv if start_pos == 0 else self.window_kv_cache[:bsz]
    return window_kv, get_window_topk_idxs(self.window_size, bsz, seqlen, start_pos, device=self.device)

  def _compress_topk_idxs(
    self,
    x: Tensor,
    qr: Tensor,
    latent: Tensor | None,
    start_pos: int,
    offset: int,
    compress_len: int,
    shared: SharedAttentionRuntime,
  ) -> Tensor | None:
    if not self.is_index_source:
      return shared.topk_idxs
    if compress_len == 0:
      shared.topk_idxs = None
      return None
    assert self.indexer is not None
    idxs = self.indexer(x, qr, latent, start_pos, offset, self.rope_cos, self.rope_sin, shared)
    shared.topk_idxs = idxs
    return idxs

  def _compress_kv(
    self,
    x: Tensor,
    qr: Tensor,
    start_pos: int,
    offset: int,
    shared: SharedAttentionRuntime,
  ) -> tuple[Tensor | None, Tensor | None]:
    bsz, seqlen, _ = x.shape
    ratio = self.compress_ratio
    compress_len = (start_pos + seqlen) // ratio
    latent: Tensor | None = None
    if self.is_kv_source:
      assert self.compressor is not None
      latent = self.compressor(x, start_pos)
      shared.compress_kv = self.compress_kv_cache

    # Indexer consumes pre-RoPE latent before Attention rotates and writes compress_kv_cache
    idxs = self._compress_topk_idxs(x, qr, latent, start_pos, offset, compress_len, shared)

    if latent is not None:
      assert self.compress_kv_cache is not None
      if start_pos == 0:
        n_groups = seqlen // ratio
        pos_idx = Tensor([j * ratio for j in range(n_groups)], dtype=dtypes.int32, device=self.device)
        c_cos = self.rope_cos[pos_idx]
        c_sin = self.rope_sin[pos_idx]
      else:
        p = start_pos + 1 - ratio
        c_cos = self.rope_cos[p : p + 1]
        c_sin = self.rope_sin[p : p + 1]
      latent_rot = apply_rope_tail(latent, c_cos, c_sin, self.rope_head_dim, inverse=False)
      dst = start_pos // ratio
      self.compress_kv_cache[:bsz, dst : dst + latent_rot.shape[1]].assign(latent_rot).realize()

    if compress_len == 0 or idxs is None:
      return None, None
    assert shared.compress_kv is not None
    return shared.compress_kv[:bsz, :compress_len], idxs

  def __call__(self, x: Tensor, start_pos: int, shared: SharedAttentionRuntime) -> Tensor:
    bsz, seqlen, _ = x.shape
    cos = self.rope_cos[start_pos : start_pos + seqlen]
    sin = self.rope_sin[start_pos : start_pos + seqlen]

    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).reshape(bsz, seqlen, self.n_heads, self.head_dim)
    q = apply_rope_tail(q, cos, sin, self.rope_head_dim, inverse=False)

    kv, topk_idxs = self._window_kv(x, cos, sin, start_pos)
    if self.compress_ratio:
      compress_kv, compress_idxs = self._compress_kv(x, qr, start_pos, kv.shape[1], shared)
      if compress_kv is not None and compress_idxs is not None:
        kv = Tensor.cat(kv, compress_kv, dim=1)
        topk_idxs = Tensor.cat(topk_idxs, compress_idxs, dim=-1)

    o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
    o = apply_rope_tail(o, cos, sin, self.rope_head_dim, inverse=True)
    return self._project_output(o)


# ---------------------------------------------------------------------------
# MoE (Gate, Expert, MoE)
# ---------------------------------------------------------------------------
class DSV41Gate:
  """`sqrtsoftplus` + `noaux_tc` MoE router."""

  def __init__(self, cfg: DSV41Config, layer_id: int, *, device: str = "CPU"):
    n_routed_experts, n_activated_experts = cfg.get_moe_config(layer_id)
    self.dim = cfg.dim
    self.n_routed_experts = n_routed_experts
    self.topk = n_activated_experts
    self.score_func = cfg.score_func
    self.gate_temp = float(cfg.gate_temp)
    self.norm_topk_prob = cfg.norm_topk_prob
    self.route_scale = float(cfg.route_scale)
    self.device = device
    self.weight = Tensor.zeros(n_routed_experts, cfg.dim, dtype=dtypes.float32, device=device).contiguous().realize()
    self.bias = Tensor.zeros(n_routed_experts, dtype=dtypes.float32, device=device).contiguous().realize()
    self.bias_vl: Tensor | None = (
      Tensor.zeros(n_routed_experts, dtype=dtypes.float32, device=device).contiguous().realize()
      if cfg.vision_enabled
      else None
    )

  def __call__(self, x: Tensor, image_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
    scores = x.cast(dtypes.float32).linear(self.weight.cast(dtypes.float32).T) / self.gate_temp
    if self.score_func == "softmax":
      scores = scores.softmax(axis=-1)
    elif self.score_func == "sigmoid":
      scores = scores.sigmoid()
    else:
      scores = softplus_f32(scores).sqrt()

    bias = self.bias.cast(dtypes.float32)
    if image_mask is not None and self.bias_vl is not None:
      bias = image_mask.unsqueeze(-1).where(self.bias_vl.cast(dtypes.float32), bias)

    _, indices = (scores + bias).topk(self.topk, dim=-1)
    weights = scores.gather(1, indices)
    if self.norm_topk_prob and self.topk > 1:
      weights = weights / (weights.sum(axis=-1, keepdim=True) + 1e-20)
    weights = weights * self.route_scale
    return weights, indices.cast(dtypes.int32)


class DSV41Expert:
  """Clamped SwiGLU expert: `up = clamp(w3(x), -L, L)`, `gate = clamp(w1(x), max=L)`, `silu(gate) * up * weight -> w2`."""

  def __init__(
    self,
    dim: int,
    inter_dim: int,
    *,
    swiglu_limit: float = 0.0,
    device: str = "CPU",
    dtype: Any = dtypes.float32,
  ):
    self.swiglu_limit = float(swiglu_limit)
    self.w1: LinearProtocol = DenseLinear(dim, inter_dim, device=device, dtype=dtype)
    self.w2: LinearProtocol = DenseLinear(inter_dim, dim, device=device, dtype=dtype)
    self.w3: LinearProtocol = DenseLinear(dim, inter_dim, device=device, dtype=dtype)

  def __call__(self, x: Tensor, weights: Tensor | None = None) -> Tensor:
    orig_dtype = x.dtype
    gate = self.w1(x).cast(dtypes.float32)
    up = self.w3(x).cast(dtypes.float32)
    if self.swiglu_limit > 0.0:
      up = up.clip(-self.swiglu_limit, self.swiglu_limit)
      gate = gate.minimum(self.swiglu_limit)
    h = gate.silu() * up
    if weights is not None:
      h = weights.cast(dtypes.float32) * h
    return self.w2(h.cast(orig_dtype))


class DSV41MoE:
  """Top-k routed experts (dense list or pluggable EXL3 `expert_backend`) + 1 shared expert."""

  def __init__(
    self,
    cfg: DSV41Config,
    layer_id: int,
    *,
    device: str = "CPU",
    dtype: Any = dtypes.float32,
    allocate_dense_experts: bool = True,
  ):
    n_routed_experts, n_activated_experts = cfg.get_moe_config(layer_id)
    self.layer_id = layer_id
    self.dim = cfg.dim
    self.n_routed_experts = n_routed_experts
    self.n_activated_experts = n_activated_experts
    self.device = device
    self.gate = DSV41Gate(cfg, layer_id, device=device)
    self.experts: list[DSV41Expert] = (
      [
        DSV41Expert(cfg.dim, cfg.moe_inter_dim, swiglu_limit=cfg.swiglu_limit, device=device, dtype=dtype)
        for _ in range(n_routed_experts)
      ]
      if allocate_dense_experts
      else []
    )
    assert cfg.n_shared_experts == 1
    self.shared_experts = DSV41Expert(
      cfg.dim, cfg.moe_inter_dim, swiglu_limit=cfg.swiglu_limit, device=device, dtype=dtype
    )
    self.expert_backend: ExpertBackendProtocol | None = None

  def __call__(self, x: Tensor, image_mask: Tensor | None = None) -> Tensor:
    orig_shape = x.shape
    orig_dtype = x.dtype
    x_2d = x.reshape(-1, self.dim)
    n_tok = x_2d.shape[0]
    flat_mask = None if image_mask is None else image_mask.reshape(-1)
    weights, indices = self.gate(x_2d, flat_mask)  # [N, K], [N, K]

    if self.expert_backend is not None:
      y = self.expert_backend(self.layer_id, x_2d, weights, indices).cast(dtypes.float32)
    else:
      y = Tensor.zeros(n_tok, self.dim, dtype=dtypes.float32, device=self.device)
      idx_rows: list[list[int]] = indices.tolist()
      # Group token indices by expert id (unique token ids per expert since topk picks distinct experts)
      buckets: dict[int, tuple[list[int], list[int]]] = {}
      for tok_i, row in enumerate(idx_rows):
        for slot_k, exp_id in enumerate(row):
          bkt = buckets.get(exp_id)
          if bkt is None:
            buckets[exp_id] = ([tok_i], [slot_k])
          else:
            bkt[0].append(tok_i)
            bkt[1].append(slot_k)

      for exp_id, (tok_ids, slot_ks) in buckets.items():
        expert = self.experts[exp_id]
        if n_tok == 1:
          w_e = weights[0 : 1, slot_ks[0] : slot_ks[0] + 1]
          y = y + expert(x_2d, w_e).cast(dtypes.float32)
        else:
          tok_t = Tensor(tok_ids, dtype=dtypes.int32, device=self.device)
          slot_t = Tensor(slot_ks, dtype=dtypes.int32, device=self.device)
          x_e = x_2d[tok_t]
          w_e = weights[tok_t, slot_t].unsqueeze(-1)
          out_e = expert(x_e, w_e).cast(dtypes.float32)
          sc_idx = tok_t.reshape(len(tok_ids), 1).expand(len(tok_ids), self.dim)
          y = y + Tensor.zeros(n_tok, self.dim, dtype=dtypes.float32, device=self.device).scatter(0, sc_idx, out_e)

    y = y + self.shared_experts(x_2d).cast(dtypes.float32)
    return y.cast(orig_dtype).reshape(*orig_shape)


# ---------------------------------------------------------------------------
# 4-Stream Hyper-Connections Block
# ---------------------------------------------------------------------------
class DSV41Block:
  """Decoder block with 4-stream Hyper-Connections (`hc_mixes`, `hc_pre`, `hc_post`, staggered `pre_mix`)."""

  attention_cls: type[DSV41Attention] = DSV41Attention

  def __init__(
    self,
    cfg: DSV41Config,
    layer_id: int,
    *,
    device: str = "CPU",
    dtype: Any = dtypes.float32,
    allocate_dense_experts: bool = True,
  ):
    self.layer_id = layer_id
    self.norm_eps = cfg.norm_eps
    self.hc_mult = cfg.hc_mult
    self.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters
    self.hc_eps = cfg.hc_eps
    self.device = device

    self.attn = self.attention_cls(cfg, layer_id, device=device, dtype=dtype)
    self.ffn = DSV41MoE(cfg, layer_id, device=device, dtype=dtype, allocate_dense_experts=allocate_dense_experts)
    self.engram: DSV41Engram | None = (
      DSV41Engram(cfg, layer_id, device=device, dtype=dtype)
      if layer_id < cfg.n_layers and layer_id in cfg.engram_layer_ids
      else None
    )
    self.attn_norm = DSV41RMSNorm(cfg.dim, cfg.norm_eps, device=device, dtype=dtype)
    self.ffn_norm = DSV41RMSNorm(cfg.dim, cfg.norm_eps, device=device, dtype=dtype)

    mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult
    hc_dim = cfg.hc_mult * cfg.dim
    self.hc_attn_fn = Tensor.zeros(mix_hc, hc_dim, dtype=dtypes.float32, device=device).contiguous().realize()
    self.hc_ffn_fn = Tensor.zeros(mix_hc, hc_dim, dtype=dtypes.float32, device=device).contiguous().realize()
    self.hc_attn_base = Tensor.zeros(mix_hc, dtype=dtypes.float32, device=device).contiguous().realize()
    self.hc_ffn_base = Tensor.zeros(mix_hc, dtype=dtypes.float32, device=device).contiguous().realize()
    self.hc_attn_scale = Tensor.zeros(3, dtype=dtypes.float32, device=device).contiguous().realize()
    self.hc_ffn_scale = Tensor.zeros(3, dtype=dtypes.float32, device=device).contiguous().realize()

  def hc_mixes(self, x: Tensor, hc_fn: Tensor, hc_scale: Tensor, hc_base: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    b, s, _, _ = x.shape
    xf = x.reshape(b, s, -1).cast(dtypes.float32)
    rsqrt = ((xf * xf).mean(axis=-1, keepdim=True) + float(self.norm_eps)).rsqrt()
    mixes = xf.linear(hc_fn.cast(dtypes.float32).T) * rsqrt
    return hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)

  @staticmethod
  def hc_pre(x: Tensor, pre_mix: Tensor) -> Tensor:
    y = (pre_mix.cast(dtypes.float32).unsqueeze(-1) * x.cast(dtypes.float32)).sum(axis=2)
    return y.cast(x.dtype)

  @staticmethod
  def hc_post(x: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
    # post: [B, S, hc], x: [B, S, D], comb: [B, S, hc_in, hc_out], residual: [B, S, hc_in, D]
    y = (
      post.cast(dtypes.float32).unsqueeze(-1) * x.cast(dtypes.float32).unsqueeze(-2)
      + (comb.cast(dtypes.float32).unsqueeze(-1) * residual.cast(dtypes.float32).unsqueeze(-2)).sum(axis=2)
    )
    return y.cast(x.dtype)

  def __call__(
    self,
    x: Tensor,
    start_pos: int,
    pre_mix: Tensor,
    image_mask: Tensor | None,
    *attn_args: Any,
  ) -> tuple[Tensor, Tensor]:
    residual = x
    attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
    h = self.hc_pre(x, pre_mix)
    h = self.attn_norm(h)
    h = self.attn(h, start_pos, *attn_args)
    x = self.hc_post(h, residual, attn_post, attn_comb)

    residual = x
    ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
    h = self.hc_pre(x, attn_pre)
    h = self.ffn_norm(h)
    h = self.ffn(h, image_mask)
    x = self.hc_post(h, residual, ffn_post, ffn_comb)
    Tensor.realize(x, ffn_pre)
    return x, ffn_pre


# ---------------------------------------------------------------------------
# Native DSpark Speculative Drafter (`mtp.0..2`)
# ---------------------------------------------------------------------------
class DSparkAttention(DSV41Attention):
  """DSpark sliding-window attention: prefill seeds `window_kv_cache` from `main_x`,
  decode attends bidirectionally over `[window_kv_cache, draft_block_kv]`."""

  def __call__(self, x: Tensor, start_pos: int, main_x: Tensor) -> Tensor:  # type: ignore[override]
    assert self.compress_ratio == 0
    bsz, seqlen, _ = main_x.shape
    rd = self.rope_head_dim

    main_cos = self.rope_cos[start_pos : start_pos + seqlen]
    main_sin = self.rope_sin[start_pos : start_pos + seqlen]
    main_kv = self.kv_norm(self.wkv(main_x))
    main_kv = apply_rope_tail(main_kv, main_cos, main_sin, rd, inverse=False)

    if start_pos == 0:
      self._update_window_ring(main_kv, start_pos=0)
      return x

    _, block_size, _ = x.shape
    d_start = start_pos + seqlen
    cos = self.rope_cos[d_start : d_start + block_size]
    sin = self.rope_sin[d_start : d_start + block_size]

    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).reshape(bsz, block_size, self.n_heads, self.head_dim)
    q = apply_rope_tail(q, cos, sin, rd, inverse=False)

    kv = self.kv_norm(self.wkv(x))
    kv = apply_rope_tail(kv, cos, sin, rd, inverse=False)

    topk_idxs = get_dspark_topk_idxs(self.window_size, bsz, block_size, start_pos, device=self.device)
    self._update_window_ring(main_kv, start_pos=start_pos)
    kv_all = Tensor.cat(self.window_kv_cache[:bsz], kv, dim=1)
    o = sparse_attn(q, kv_all, self.attn_sink, topk_idxs, self.softmax_scale)
    o = apply_rope_tail(o, cos, sin, rd, inverse=True)
    return self._project_output(o)


class DSparkMarkovHead:
  """Low-rank bigram logits bias head (`embed -> head`) executed sequentially across draft positions."""

  def __init__(self, vocab_size: int, markov_rank: int, *, device: str = "CPU", dtype: Any = dtypes.float32):
    self.embed = DenseEmbedding(vocab_size, markov_rank, device=device, dtype=dtype)
    self.head = DSV41Head(vocab_size, markov_rank, device=device)

  def __call__(self, token_ids: Tensor) -> tuple[Tensor, Tensor]:
    emb = self.embed(token_ids)
    logits_bias = self.head(emb, full_logits=True)
    return logits_bias, emb


class DSparkConfidenceHead:
  """FP32 linear confidence projection over `cat([pre_norm_hidden, markov_embed], dim=-1)`."""

  def __init__(self, input_dim: int, *, device: str = "CPU"):
    self.proj = DenseLinear(input_dim, 1, compute_dtype=dtypes.float32, device=device, dtype=dtypes.float32)

  def __call__(self, hidden: Tensor, markov_embed: Tensor) -> Tensor:
    cat = Tensor.cat(hidden.cast(dtypes.float32), markov_embed.cast(dtypes.float32), dim=-1)
    return self.proj(cat).squeeze(-1)


class DSparkBlock(DSV41Block):
  """One DSpark MTP stage (`mtp.0..2`)."""

  attention_cls = DSparkAttention

  def __init__(
    self,
    cfg: DSV41Config,
    layer_id: int,
    *,
    device: str = "CPU",
    dtype: Any = dtypes.float32,
    allocate_dense_experts: bool = True,
  ):
    super().__init__(cfg, layer_id, device=device, dtype=dtype, allocate_dense_experts=allocate_dense_experts)
    stage_id = layer_id - cfg.n_layers
    self.stage_id = stage_id
    self.block_size = cfg.dspark_block_size
    self.noise_token_id = cfg.dspark_noise_token_id
    self.temperature = cfg.temperature

    self.main_proj: LinearProtocol | None = None
    self.main_norm: DSV41RMSNorm | None = None
    if stage_id == 0:
      assert len(cfg.dspark_target_layer_ids) > 0, "DSpark requires non-empty dspark_target_layer_ids"
      self.main_proj = DenseLinear(
        cfg.dim * len(cfg.dspark_target_layer_ids), cfg.dim, device=device, dtype=dtype
      )
      self.main_norm = DSV41RMSNorm(cfg.dim, cfg.norm_eps, device=device, dtype=dtype)

    self.norm: DSV41RMSNorm | None = None
    self.markov_head: DSparkMarkovHead | None = None
    self.confidence_head: DSparkConfidenceHead | None = None
    if stage_id == cfg.n_mtp_layers - 1:
      self.norm = DSV41RMSNorm(cfg.dim, cfg.norm_eps, device=device, dtype=dtype)
      self.markov_head = DSparkMarkovHead(cfg.vocab_size, cfg.dspark_markov_rank, device=device, dtype=dtype)
      self.confidence_head = DSparkConfidenceHead(cfg.dim + cfg.dspark_markov_rank, device=device)

    self.embed: DenseEmbedding | None = None
    self.head: DSV41Head | None = None

  def __call__(self, x: Tensor, start_pos: int, pre_mix: Tensor, main_x: Tensor) -> tuple[Tensor, Tensor]:  # type: ignore[override]
    if start_pos == 0:
      self.attn(x, start_pos, main_x)  # prefill only seeds window_kv_cache
      return x, pre_mix
    return super().__call__(x, start_pos, pre_mix, None, main_x)

  def forward_embed(self, main_hidden: Tensor, input_ids: Tensor) -> tuple[Tensor, Tensor]:
    assert self.embed is not None and self.main_proj is not None and self.main_norm is not None
    main_x = self.main_norm(self.main_proj(main_hidden))
    bsz = input_ids.shape[0]
    tok0 = input_ids.cast(dtypes.int32).reshape(bsz, 1)
    if self.block_size > 1:
      noise = Tensor.full((bsz, self.block_size - 1), self.noise_token_id, dtype=dtypes.int32, device=self.device)
      draft_input_ids = Tensor.cat(tok0, noise, dim=1)
    else:
      draft_input_ids = tok0
    x = self.embed(draft_input_ids)  # [B, block_size, dim]
    x = x.unsqueeze(2).expand(bsz, self.block_size, self.hc_mult, x.shape[-1]).contiguous()
    return x, main_x

  def forward_head(
    self,
    x: Tensor,
    pre_mix: Tensor,
    input_ids: Tensor,
    *,
    temperature: float | None = None,
  ) -> tuple[Tensor, Tensor, Tensor]:
    assert (
      self.head is not None
      and self.norm is not None
      and self.markov_head is not None
      and self.confidence_head is not None
    )
    temp = self.temperature if temperature is None else temperature
    x_collapsed = self.hc_pre(x, pre_mix)  # [B, block_size, dim]
    base_logits = self.head(self.norm(x_collapsed), full_logits=True)  # [B, block_size, vocab]

    cur_tok = input_ids.cast(dtypes.int32)  # [B]
    out_toks: list[Tensor] = [cur_tok]
    biased_logits_list: list[Tensor] = []
    markov_embeds: list[Tensor] = []
    for i in range(self.block_size):
      logits_bias, markov_embed = self.markov_head(cur_tok)
      step_logits = base_logits[:, i, :] + logits_bias
      biased_logits_list.append(step_logits)
      markov_embeds.append(markov_embed)
      cur_tok = sample_tokens(step_logits, temp)
      out_toks.append(cur_tok)

    output_ids = Tensor.stack(*out_toks, dim=1)               # [B, block_size + 1]
    logits = Tensor.stack(*biased_logits_list, dim=1)         # [B, block_size, vocab]
    markov_embed_all = Tensor.stack(*markov_embeds, dim=1)    # [B, block_size, markov_rank]
    confidence = self.confidence_head(x_collapsed, markov_embed_all)  # [B, block_size]
    return output_ids, logits, confidence


# ---------------------------------------------------------------------------
# Complete DeepSeek-V4.1 Transformer + Native DSpark Model
# ---------------------------------------------------------------------------
class DSV41Model:
  """Complete DeepSeek-V4.1-Flash-1214 (40L backbone + 3L DSpark MTP) in TinyGrad."""

  def __init__(
    self,
    cfg: DSV41Config,
    *,
    device: str = "CPU",
    dtype: Any = dtypes.float32,
    allocate_dense_experts: bool = True,
  ):
    self.cfg = cfg
    self.device = device
    self.dtype = dtype
    self.hc_mult = cfg.hc_mult
    self.temperature = cfg.temperature
    self.target_layer_ids = tuple(cfg.dspark_target_layer_ids)

    self.embed = DenseEmbedding(cfg.vocab_size, cfg.dim, device=device, dtype=dtype)
    self.layers: list[DSV41Block] = [
      DSV41Block(cfg, i, device=device, dtype=dtype, allocate_dense_experts=allocate_dense_experts)
      for i in range(cfg.n_layers)
    ]
    self.norm = DSV41RMSNorm(cfg.dim, cfg.norm_eps, device=device, dtype=dtype)
    self.head = DSV41Head(cfg.vocab_size, cfg.dim, device=device)

    self.mtp: list[DSparkBlock] = []
    if cfg.dspark_block_size > 0 and cfg.n_mtp_layers > 0:
      for s in range(cfg.n_mtp_layers):
        blk = DSparkBlock(
          cfg, cfg.n_layers + s, device=device, dtype=dtype, allocate_dense_experts=allocate_dense_experts
        )
        blk.embed = self.embed
        blk.head = self.head
        self.mtp.append(blk)

    self.shared_attn = SharedAttentionRuntime()

  def reset_cache(self) -> None:
    self.shared_attn.clear()
    for layer in self.layers:
      layer.attn.reset_cache()
    for m_layer in self.mtp:
      m_layer.attn.reset_cache()

  def set_expert_backend(self, backend: ExpertBackendProtocol) -> None:
    """Attach a production EXL3 / cached MoE expert backend across backbone & MTP blocks."""
    for layer in self.layers:
      layer.ffn.expert_backend = backend
    for m_layer in self.mtp:
      m_layer.ffn.expert_backend = backend

  def set_engram_reader(self, reader: EngramReaderProtocol) -> None:
    """Attach a production `CP2EngramReader` callback `(layer_id, hash_ids) -> [B, L, n_hash_cols*head_dim]`."""
    for layer in self.layers:
      if layer.engram is not None:
        layer.engram.engram_reader = reader

  def forward(
    self,
    input_ids: Tensor,
    start_pos: int = 0,
    *,
    engram_embs: dict[int, Tensor] | None = None,
    engram_hashes: Tensor | None = None,
    token_types: Tensor | None = None,
    full_logits: bool = False,
    temperature: float | None = None,
  ) -> tuple[Tensor, Tensor, Tensor | None]:
    """Run backbone prefill (`start_pos == 0`) or decode (`start_pos > 0`).

    Args:
      input_ids: `[B, S]` int32 token ids.
      start_pos: starting sequence position.
      engram_embs: optional dict `{layer_id: Tensor[B, S, n_hash_cols * engram_head_dim]}` from `CP2EngramReader`.
      engram_hashes: optional `[B, S, n_engram_layers, n_hash_cols]` int32/int64 hash ids.
      token_types: optional `[B, S]` int32 (`>= 0` for image spans, `-1` for text).
      full_logits: if False (default), return logits for the last position `[B, vocab]`.
      temperature: override `cfg.temperature` for sampling `output_ids`.

    Returns:
      `(output_ids, logits, main_hidden)` where `main_hidden` is `[B, S, len(target_layers) * dim]` (or None).
    """
    image_mask = None if token_types is None else (token_types >= 0)
    engram_mask = None if image_mask is None else (~image_mask)

    h = self.embed(input_ids)  # [B, S, dim]
    bsz, seqlen, dim = h.shape
    h = h.unsqueeze(2).expand(bsz, seqlen, self.hc_mult, dim).contiguous()

    main_hiddens: list[Tensor] = []
    pre_mix = make_identity_pre_mix(bsz, seqlen, self.hc_mult, device=self.device)
    self.shared_attn.clear()

    for i, layer in enumerate(self.layers):
      if layer.engram is not None:
        emb_i = None if engram_embs is None else engram_embs.get(i)
        hash_i = None if engram_hashes is None else engram_hashes[:, :, layer.engram.layer_hash_index, :]
        if emb_i is not None or hash_i is not None:
          h = layer.engram(h, engram_emb=emb_i, hash_ids=hash_i, token_mask=engram_mask)
      if i in self.target_layer_ids:
        main_hiddens.append(h.mean(axis=2))
      h, pre_mix = layer(h, start_pos, pre_mix, image_mask, self.shared_attn)

    h_out = DSV41Block.hc_pre(h, pre_mix)
    logits = self.head(self.norm(h_out), full_logits=full_logits)
    temp = self.temperature if temperature is None else temperature
    output_ids = sample_tokens(logits, temp) if not full_logits else sample_tokens(logits[:, -1, :], temp)
    main_hidden = Tensor.cat(*main_hiddens, dim=-1) if main_hiddens else None
    return output_ids, logits, main_hidden

  def forward_spec(
    self,
    input_ids: Tensor,
    main_hidden: Tensor,
    start_pos: int = 0,
    *,
    temperature: float | None = None,
  ) -> tuple[Tensor, Tensor, Tensor] | None:
    """Run native DSpark MTP prefill seeding (`start_pos == 0` -> returns `None`)
    or speculative drafting (`start_pos > 0` -> returns `(draft_ids, draft_logits, confidence)`)."""
    assert len(self.mtp) > 0, "DSpark MTP is not enabled on this model"
    h, main_x = self.mtp[0].forward_embed(main_hidden, input_ids)
    pre_mix = make_identity_pre_mix(h.shape[0], h.shape[1], self.hc_mult, device=self.device)
    for m_layer in self.mtp:
      h, pre_mix = m_layer(h, start_pos, pre_mix, main_x)
    if start_pos == 0:
      return None
    return self.mtp[-1].forward_head(h, pre_mix, input_ids, temperature=temperature)

  def __call__(self, *args: Any, **kwargs: Any):
    return self.forward(*args, **kwargs)


# ---------------------------------------------------------------------------
# One-DGX-Spark Safetensors Weight Loader (`dense-00..40`, `native`, `mtp-*`)
# ---------------------------------------------------------------------------
_SAFETENSORS_ITEMSIZE: dict[str, int] = {
  "F64": 8, "I64": 8, "U64": 8,
  "F32": 4, "I32": 4, "U32": 4,
  "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
  "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BOOL": 1,
}

_EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".out_scales", ".mul1", ".mcg", ".signs")


@dataclass(frozen=True)
class SafetensorRecord:
  file_path: Path
  key: str
  dtype: str
  shape: tuple[int, ...]
  data_offset: int  # absolute byte offset from start of file
  nbytes: int


def _decode_raw_bytes_to_f32_list(raw: bytes | memoryview, st_dtype: str) -> list[float]:
  n = len(raw) // _SAFETENSORS_ITEMSIZE[st_dtype]
  if st_dtype == "F32":
    return list(struct.unpack(f"<{n}f", raw))
  if st_dtype == "F16":
    return list(struct.unpack(f"<{n}e", raw))
  if st_dtype == "BF16":
    u16s = struct.unpack(f"<{n}H", raw)
    # Shift each BF16 u16 into upper 16 bits of IEEE-754 F32
    f32_bytes = struct.pack(f"<{n}I", *(u << 16 for u in u16s))
    return list(struct.unpack(f"<{n}f", f32_bytes))
  raise ValueError(f"Unsupported native tensor dtype for float decode: {st_dtype}")


def _normalize_spark_key(key: str) -> str:
  """Normalize `One-DGX-Spark` / HF checkpoint keys into `DSV41Model` canonical names."""
  k = key
  if k.startswith("model."):
    k = k[len("model."):]
  if k == "embed_tokens.weight" or k.startswith("embed_tokens."):
    k = "embed." + k[len("embed_tokens."):]
  elif k == "lm_head.weight" or k.startswith("lm_head."):
    k = "head." + k[len("lm_head."):]
  k = k.replace(".markov_head.markov_w1.", ".markov_head.embed.")
  k = k.replace(".markov_head.markov_w2.", ".markov_head.head.")
  return k


class OneDGXSparkWeightLoader:
  """Zero-dependency safetensors index & weight mapper for `One-DGX-Spark` DSV4.1 checkpoints.

  Recognizes shard conventions:
    - `dense-00.safetensors .. dense-40.safetensors` (or `dense-*.safetensors`)
    - `native.safetensors`
    - `mtp-dense.safetensors`
    - `mtp-native.safetensors`
    - plus `model.safetensors.index.json` or any extra `*.safetensors` in `model_dir`.

  Maps:
    - Native tensors (`hc_*`, norms, `attn_sink`, `engram.{q,k}_weight`, `gate.{weight,bias}`,
      `compressor.*`, `indexer.{wk,weights_proj}`, `confidence_head.proj`, etc.) directly to
      `DSV41Model` parameters.
    - EXL3 linear groups (`{prefix}.{trellis,suh,svh,out_scales,mul1}`, including all 8
      `attn.wo_a.slice.0..7` projections!) to `exl3_linear_factory(prefix, group_records)`
      or unquantized `.weight` tensors directly onto `DenseLinear`.
  """

  def __init__(self, model_dir: str | Path):
    self.model_dir = Path(model_dir).expanduser().resolve()
    self.records: dict[str, SafetensorRecord] = {}
    self.shard_files: list[Path] = []
    self._mmaps: dict[Path, tuple[Any, mmap.mmap]] = {}
    self._index_shards()

  def _discover_shards(self) -> list[Path]:
    ordered: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
      rp = p.resolve()
      if rp.is_file() and rp not in seen:
        seen.add(rp)
        ordered.append(rp)

    # Preferred One-DGX-Spark ordering
    for name in ("native.safetensors", "mtp-native.safetensors", "mtp-dense.safetensors"):
      _add(self.model_dir / name)
    for p in sorted(self.model_dir.glob("dense-*.safetensors")):
      _add(p)

    # Also honor model.safetensors.index.json if present
    idx_path = self.model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
      with open(idx_path, "r", encoding="utf-8") as f:
        wm = json.load(f).get("weight_map", {})
      for fname in sorted(set(wm.values())):
        _add(self.model_dir / fname)

    # Fallback: pick up any remaining top-level safetensors (excluding external engram/expert packs unless present)
    for p in sorted(self.model_dir.glob("*.safetensors")):
      _add(p)
    return ordered

  def _index_shards(self) -> None:
    self.shard_files = self._discover_shards()
    for path in self.shard_files:
      with open(path, "rb") as f:
        hdr_len_b = f.read(8)
        if len(hdr_len_b) < 8:
          continue
        hdr_len = struct.unpack("<Q", hdr_len_b)[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
      data_base = 8 + hdr_len
      for raw_key, meta in header.items():
        if raw_key == "__metadata__":
          continue
        start, end = meta["data_offsets"]
        norm_key = _normalize_spark_key(raw_key)
        self.records[norm_key] = SafetensorRecord(
          file_path=path,
          key=norm_key,
          dtype=meta["dtype"],
          shape=tuple(int(s) for s in meta["shape"]),
          data_offset=data_base + int(start),
          nbytes=int(end) - int(start),
        )

  def close(self) -> None:
    for f_obj, mm in self._mmaps.values():
      mm.close()
      f_obj.close()
    self._mmaps.clear()

  def read_bytes(self, rec: SafetensorRecord) -> memoryview:
    entry = self._mmaps.get(rec.file_path)
    if entry is None:
      f_obj = open(rec.file_path, "rb")
      mm = mmap.mmap(f_obj.fileno(), 0, access=mmap.ACCESS_READ)
      entry = (f_obj, mm)
      self._mmaps[rec.file_path] = entry
    _, mm = entry
    return memoryview(mm)[rec.data_offset : rec.data_offset + rec.nbytes]

  def load_tensor(self, key: str, *, device: str = "CPU", dtype: Any = dtypes.float32) -> Tensor:
    rec = self.records[key]
    raw = self.read_bytes(rec)
    vals = _decode_raw_bytes_to_f32_list(raw, rec.dtype)
    t = Tensor(vals, dtype=dtypes.float32, device=device).reshape(*rec.shape)
    return (t if dtype == dtypes.float32 else t.cast(dtype)).realize()

  def collect_exl3_groups(self) -> dict[str, dict[str, SafetensorRecord]]:
    """Group EXL3 tensor components (`trellis`, `suh`, `svh`, `out_scales`, `mul1`, `mcg`, `signs`) by linear prefix."""
    groups: dict[str, dict[str, SafetensorRecord]] = {}
    for key, rec in self.records.items():
      for suf in _EXL3_SUFFIXES:
        if key.endswith(suf):
          prefix = key[: -len(suf)]
          groups.setdefault(prefix, {})[suf[1:]] = rec
          break
    return groups

  @staticmethod
  def resolve_target(model: DSV41Model, prefix: str) -> tuple[Any, str] | None:
    """Resolve a canonical module prefix (e.g. `layers.2.attn.wo_a.slice.3`, `mtp.0.main_proj`, `head`)
    to `(parent_obj, attr_or_index)` on `DSV41Model`."""
    parts = prefix.split(".")
    if parts == ["embed"]:
      return (model, "embed")
    if parts == ["head"]:
      return (model, "head")
    if parts == ["norm"]:
      return (model, "norm")

    if parts[0] in ("layers", "mtp") and len(parts) >= 3:
      idx = int(parts[1])
      container = model.layers if parts[0] == "layers" else model.mtp
      if idx >= len(container):
        return None
      blk = container[idx]
      rest = parts[2:]

      if len(rest) == 1:
        return (blk, rest[0])

      head = rest[0]
      if head == "engram" and blk.engram is not None:
        return (blk.engram, rest[1]) if len(rest) == 2 else None
      if head == "attn":
        if len(rest) == 2:
          return (blk.attn, rest[1])
        if rest[1] == "wo_a" and len(rest) == 4 and rest[2] == "slice":
          return (blk.attn.wo_a_slices, int(rest[3]))
        if rest[1] == "compressor" and blk.attn.compressor is not None and len(rest) == 3:
          return (blk.attn.compressor, rest[2])
        if rest[1] == "indexer" and blk.attn.indexer is not None and len(rest) == 3:
          return (blk.attn.indexer, rest[2])
      if head == "ffn":
        if rest[1] == "gate" and len(rest) == 3:
          return (blk.ffn.gate, rest[2])
        if rest[1] == "shared_experts" and len(rest) == 3:
          return (blk.ffn.shared_experts, rest[2])
        if rest[1] == "experts" and len(rest) == 4:
          exp_idx = int(rest[2])
          if exp_idx < len(blk.ffn.experts):
            return (blk.ffn.experts[exp_idx], rest[3])
      if head == "markov_head" and getattr(blk, "markov_head", None) is not None and len(rest) == 2:
        return (blk.markov_head, rest[1])
      if head == "confidence_head" and getattr(blk, "confidence_head", None) is not None and len(rest) == 2:
        return (blk.confidence_head, rest[1])
    return None

  def _assign_linear(
    self,
    model: DSV41Model,
    prefix: str,
    linear_obj: LinearProtocol,
  ) -> bool:
    target = self.resolve_target(model, prefix)
    if target is None:
      return False
    parent, attr = target
    if isinstance(parent, list) and isinstance(attr, int):
      parent[attr] = linear_obj
      return True
    assert isinstance(attr, str)
    cur = getattr(parent, attr, None)
    if isinstance(cur, DSV41Head):
      cur.proj = linear_obj
      return True
    if isinstance(cur, DenseEmbedding):
      cur.embed_fn = linear_obj
      return True
    setattr(parent, attr, linear_obj)
    return True

  def load_into(
    self,
    model: DSV41Model,
    *,
    exl3_linear_factory: Callable[[str, dict[str, SafetensorRecord]], LinearProtocol] | None = None,
    expert_backend: ExpertBackendProtocol | None = None,
    engram_reader: EngramReaderProtocol | None = None,
    device: str | None = None,
    dtype: Any | None = None,
  ) -> dict[str, int]:
    """Load all indexed native tensors and EXL3/dense linears into `model`.

    Returns summary counts `{"native_loaded": ..., "dense_loaded": ..., "exl3_loaded": ..., "unmatched": ...}`.
    """
    dev = model.device if device is None else device
    dt = model.dtype if dtype is None else dtype
    stats = {"native_loaded": 0, "dense_loaded": 0, "exl3_loaded": 0, "unmatched": 0}

    # 1. Bind EXL3 linear groups (from dense-00..40, mtp-dense, etc.)
    exl3_groups = self.collect_exl3_groups()
    exl3_keys: set[str] = set()
    for prefix, grp in exl3_groups.items():
      for rec in grp.values():
        exl3_keys.add(rec.key)
      if exl3_linear_factory is not None:
        lin = exl3_linear_factory(prefix, grp)
        if self._assign_linear(model, prefix, lin):
          stats["exl3_loaded"] += 1
        else:
          stats["unmatched"] += 1

    # 2. Load native & unquantized dense tensors
    fp32_param_names = {
      "hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
      "attn_sink", "q_weight", "k_weight", "bias", "bias_vl",
    }
    for key, rec in self.records.items():
      if key in exl3_keys:
        continue

      # Handle `.weight` on module targets (DenseLinear, RMSNorm, DenseEmbedding, DSV41Head, Gate, fused wo_a)
      if key.endswith(".weight"):
        prefix = key[: -len(".weight")]
        # Direct Gate.weight (`layers.i.ffn.gate.weight`)
        if prefix.endswith(".gate"):
          t = self.load_tensor(key, device=dev, dtype=dtypes.float32)
          target = self.resolve_target(model, f"{prefix}.weight")
          if target is not None:
            setattr(target[0], target[1], t)
            stats["native_loaded"] += 1
            continue
        # Fused `wo_a.weight` fallback (when not already split into `wo_a.slice.0..7`)
        if prefix.endswith(".attn.wo_a"):
          attn_target = self.resolve_target(model, prefix[: -len(".wo_a")])
          if attn_target is not None:
            attn_mod = getattr(attn_target[0], attn_target[1])
            attn_mod.load_fused_wo_a(self.load_tensor(key, device=dev, dtype=dt))
            stats["dense_loaded"] += 1
            continue

        target = self.resolve_target(model, prefix)
        if target is None:
          stats["unmatched"] += 1
          continue
        parent, attr = target
        obj = parent[attr] if isinstance(parent, list) else getattr(parent, attr, None)
        if isinstance(obj, DenseLinear):
          w_dt = dtypes.float32 if obj.compute_dtype == dtypes.float32 else dt
          obj.load_weight(self.load_tensor(key, device=dev, dtype=w_dt))
          stats["dense_loaded"] += 1
        elif isinstance(obj, DSV41RMSNorm):
          obj.load_weight(self.load_tensor(key, device=dev, dtype=dt))
          stats["native_loaded"] += 1
        elif isinstance(obj, DenseEmbedding):
          obj.load_weight(self.load_tensor(key, device=dev, dtype=dt))
          stats["native_loaded"] += 1
        elif isinstance(obj, DSV41Head):
          obj.weight = self.load_tensor(key, device=dev, dtype=dtypes.float32)
          stats["dense_loaded"] += 1
        else:
          stats["unmatched"] += 1
        continue

      # Direct parameter keys (`hc_*`, `attn_sink`, `q_weight`, `k_weight`, `gate.bias`, etc.)
      target = self.resolve_target(model, key)
      if target is None:
        stats["unmatched"] += 1
        continue
      parent, attr = target
      assert isinstance(attr, str)
      p_dt = dtypes.float32 if attr in fp32_param_names else dt
      setattr(parent, attr, self.load_tensor(key, device=dev, dtype=p_dt))
      stats["native_loaded"] += 1

    if expert_backend is not None:
      model.set_expert_backend(expert_backend)
    if engram_reader is not None:
      model.set_engram_reader(engram_reader)
    return stats
