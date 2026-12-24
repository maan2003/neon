#!/usr/bin/env python3
"""Production & Stage-1 Bringup Runner for DeepSeek-V4.1-Flash-1214 on TinyGrad AMD:0.

Wires together:
  - `model_dsv41.py` (40L CSA2 + 4-stream mHC + Engram + MoE + 3L DSpark MTP)
  - `rdna3_dsv41_kernels.py` (RDNA3 EXL3 mul1 K∈{1.0..8.0}, SwiGLU MoE, Sinkhorn, CSA2)
  - `pack_dsv41.py` (4096B-aligned variable-K experts.bin + mtp_experts.bin)
  - `engram_cp2.py` (2-bit QTIP trellis Engram pread decoder)

Supports:
  1. Stage-1 Early Bringup (`--mirror-layer0 --skip-engram`): loads all 40 real dense
     shards (`dense-00..40`, `4.47 GiB`), `native.safetensors` (`embed` CPU mmap, `0.30 GiB`
     GPU), all 3 real DSpark MTP shards (`mtp-*`), and real Layer-0 `routed-00` (mirrored
     to layers 1..39 for early 40L timing, VRAM audit, and DSpark bringup!).
  2. Full 763B Production Mode: uses full 40-layer `experts.bin` + `mtp_experts.bin` +
     packed 2-bit CP2 Engram (`engram_L1.cp2`, `engram_L14.cp2`, `cp2_tlut.bin`).
"""

from __future__ import annotations

import argparse
import collections
import json
import mmap
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
from tinygrad import Tensor, dtypes

import model_dsv41 as M
import rdna3_dsv41_kernels as K
from engram_cp2 import CP2EngramReader, NgramHashState
from pack_dsv41 import PackedExpertsReader


# ---------------------------------------------------------------------------
# Fast Zero-Copy / Vectorized Safetensors Helpers
# ---------------------------------------------------------------------------
def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (u16.astype(np.uint32) << 16).view(np.float32)


def _bf16_u16_to_f16(u16: np.ndarray) -> np.ndarray:
  return _bf16_u16_to_f32(u16).astype(np.float16)


class FastShardIndex:
  """Fast mmap safetensors reader supporting zero-copy NumPy slices."""

  def __init__(self, paths: list[Path]):
    self._files: list[tuple[Any, mmap.mmap]] = []
    self.records: dict[str, tuple[mmap.mmap, str, tuple[int, ...], int, int]] = {}
    for p in paths:
      if not p.is_file():
        continue
      f = open(p, "rb")
      mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
      self._files.append((f, mm))
      hlen = struct.unpack("<Q", mm[:8])[0]
      hdr = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
      base = 8 + hlen
      for raw_k, meta in hdr.items():
        if raw_k == "__metadata__":
          continue
        o0, o1 = meta["data_offsets"]
        nk = M._normalize_spark_key(raw_k)
        self.records[nk] = (mm, meta["dtype"], tuple(int(s) for s in meta["shape"]), base + int(o0), int(o1) - int(o0))

  def close(self) -> None:
    for f, mm in self._files:
      mm.close()
      f.close()
    self._files.clear()

  def numpy_view(self, key: str) -> tuple[np.ndarray, str]:
    mm, dt, shape, off, nbytes = self.records[key]
    buf = memoryview(mm)[off : off + nbytes]
    if dt == "F32":
      return np.frombuffer(buf, dtype=np.float32).reshape(shape), dt
    if dt == "F16":
      return np.frombuffer(buf, dtype=np.float16).reshape(shape), dt
    if dt == "BF16":
      return np.frombuffer(buf, dtype=np.uint16).reshape(shape), dt
    if dt == "I16":
      return np.frombuffer(buf, dtype=np.int16).reshape(shape), dt
    if dt == "I32":
      return np.frombuffer(buf, dtype=np.int32).reshape(shape), dt
    raise ValueError(f"Unsupported safetensors dtype {dt} for {key}")

  def to_tensor(self, key: str, *, device: str = "AMD:0", dtype: Any = dtypes.float16) -> Tensor:
    arr, st_dt = self.numpy_view(key)
    if st_dt == "BF16":
      if dtype == dtypes.float32:
        arr = _bf16_u16_to_f32(arr)
      else:
        arr = _bf16_u16_to_f16(arr)
    elif dtype == dtypes.float32 and arr.dtype != np.float32:
      arr = arr.astype(np.float32)
    elif dtype == dtypes.float16 and arr.dtype != np.float16:
      arr = arr.astype(np.float16)
    else:
      arr = np.ascontiguousarray(arr)
    return Tensor(arr, device=device).realize()


# ---------------------------------------------------------------------------
# CPU-mmap Embedding (0 MiB VRAM!)
# ---------------------------------------------------------------------------
class CPUMmapEmbedding:
  """Zero-VRAM BF16/F16 embedding table backed directly by safetensors mmap."""

  def __init__(self, table_arr: np.ndarray, st_dtype: str, *, device: str = "AMD:0", out_dtype: Any = dtypes.float16):
    self.table = table_arr  # [vocab, dim]
    self.st_dtype = st_dtype
    self.device = device
    self.out_dtype = out_dtype

  def __call__(self, input_ids: Tensor) -> Tensor:
    ids_np = input_ids.numpy().astype(np.int64)
    rows = self.table[ids_np]
    if self.st_dtype == "BF16":
      arr = _bf16_u16_to_f32(rows) if self.out_dtype == dtypes.float32 else _bf16_u16_to_f16(rows)
    else:
      arr = rows.astype(np.float32 if self.out_dtype == dtypes.float32 else np.float16)
    return Tensor(np.ascontiguousarray(arr), device=self.device).realize()


# ---------------------------------------------------------------------------
# EXL3 mul1 Dense Linear on AMD:0 (T=1..16 native, chunked for S > 16)
# ---------------------------------------------------------------------------
class EXL3LinearAMD:
  """EXL3 mul1 linear projection running our custom RDNA3 HIP GEMV/WMMA kernels."""

  def __init__(
    self,
    trellis: Tensor,
    suh: Tensor,
    svh: Tensor,
    k_half: int,
    out_features: int,
    in_features: int,
    *,
    out_fp16: bool = True,
  ):
    self.trellis = trellis
    self.suh = suh
    self.svh = svh
    self.k_half = int(k_half)
    self.out_features = int(out_features)
    self.in_features = int(in_features)
    self.out_fp16 = bool(out_fp16)

  def __call__(self, x: Tensor) -> Tensor:
    orig_shape = x.shape
    orig_dtype = x.dtype
    x2 = x.reshape(-1, self.in_features)
    n_tok = x2.shape[0]
    x_f16 = x2 if x2.dtype == dtypes.float16 else x2.cast(dtypes.float16)
    want_fp16 = self.out_fp16 and (orig_dtype != dtypes.float32)

    if n_tok <= 16:
      y = K.exl3_gemv_mul1(
        x_f16, self.trellis, self.suh, self.svh, self.k_half,
        self.out_features, self.in_features, out_fp16=want_fp16,
      )
    else:
      chunks = []
      for s in range(0, n_tok, 16):
        c = x_f16[s : min(s + 16, n_tok)].contiguous()
        yc = K.exl3_gemv_mul1(
          c, self.trellis, self.suh, self.svh, self.k_half,
          self.out_features, self.in_features, out_fp16=want_fp16,
        )
        chunks.append(yc)
      y = Tensor.cat(*chunks, dim=0)

    if orig_dtype == dtypes.float32 and y.dtype != dtypes.float32:
      y = y.cast(dtypes.float32)
    return y.reshape(*orig_shape[:-1], self.out_features)


# ---------------------------------------------------------------------------
# 2-Tier Cached Variable-K EXL3 Routed MoE Backend (VRAM LRU + RAM LRU + Disk)
# ---------------------------------------------------------------------------
class DSV41EXL3MoEBackend:
  """Token-indexed LRU VRAM + RAM + NVMe backend for DSV4.1 routed & MTP experts."""

  def __init__(
    self,
    model_dir: Path,
    *,
    device: str = "AMD:0",
    vram_cap: int = 240,
    ram_cap: int = 1024,
    mirror_layer0: bool = False,
    n_backbone_layers: int = 40,
    swiglu_limit: float = 10.0,
  ):
    self.model_dir = model_dir
    self.device = device
    self.vram_cap = vram_cap
    self.ram_cap = ram_cap
    self.mirror_layer0 = mirror_layer0
    self.n_backbone_layers = n_backbone_layers
    self.swiglu_limit = swiglu_limit

    # Packed binaries if present
    self.routed_reader: PackedExpertsReader | None = None
    exp_bin = model_dir / "experts.bin"
    exp_idx = model_dir / "experts.idx"
    if exp_bin.is_file() and exp_idx.is_file():
      self.routed_reader = PackedExpertsReader(exp_bin, exp_idx)

    self.mtp_reader: PackedExpertsReader | None = None
    mtp_bin = model_dir / "mtp_experts.bin"
    mtp_idx = model_dir / "mtp_experts.idx"
    if mtp_bin.is_file() and mtp_idx.is_file():
      self.mtp_reader = PackedExpertsReader(mtp_bin, mtp_idx)

    # Fallback direct safetensors handles (for Stage-1 routed-00 or unpacked mtp-adaptive*)
    self._raw_shards: dict[int, FastShardIndex] = {}

    # LRU caches: key = (layer_id, exp_id)
    # VRAM entry: (w1_t, w1_suh, w1_svh, k1, w3_t, w3_suh, w3_svh, k3, w2_t, w2_suh, w2_svh, k2)
    self.vram_cache: collections.OrderedDict[tuple[int, int], tuple[Any, ...]] = collections.OrderedDict()
    # RAM entry: numpy tuple of same 12 items
    self.ram_cache: collections.OrderedDict[tuple[int, int], tuple[Any, ...]] = collections.OrderedDict()

    # Stats
    self.stats = {
      "vram_hits": 0, "ram_hits": 0, "disk_misses": 0,
      "disk_bytes": 0, "disk_ms": 0.0, "h2d_ms": 0.0, "gpu_ms": 0.0,
    }

  def reset_stats(self) -> None:
    for k in self.stats:
      self.stats[k] = 0.0 if isinstance(self.stats[k], float) else 0

  def close(self) -> None:
    if self.routed_reader is not None:
      self.routed_reader.close()
      self.routed_reader = None
    if self.mtp_reader is not None:
      self.mtp_reader.close()
      self.mtp_reader = None
    for sh in self._raw_shards.values():
      sh.close()
    self._raw_shards.clear()

  def _load_from_packed(self, reader: PackedExpertsReader, layer_idx: int, exp_id: int) -> tuple[Any, ...]:
    t0 = time.perf_counter()
    d = reader.read_expert(layer_idx, exp_id)
    self.stats["disk_ms"] += (time.perf_counter() - t0) * 1000.0
    self.stats["disk_bytes"] += d["entry"].blob_bytes
    return (
      d["w1.trellis"], d["w1.suh"], d["w1.svh"], d["k2_w1"],
      d["w3.trellis"], d["w3.suh"], d["w3.svh"], d["k2_w3"],
      d["w2.trellis"], d["w2.suh"], d["w2.svh"], d["k2_w2"],
    )

  def _load_from_raw_shard(self, layer_id: int, exp_id: int) -> tuple[Any, ...]:
    is_mtp = layer_id >= self.n_backbone_layers
    src_layer = (layer_id - self.n_backbone_layers) if is_mtp else (0 if self.mirror_layer0 else layer_id)
    shard_key = (1000 + src_layer) if is_mtp else src_layer
    sh = self._raw_shards.get(shard_key)
    if sh is None:
      fname = f"mtp-adaptive{src_layer}.safetensors" if is_mtp else f"routed-{src_layer:02d}.safetensors"
      p = self.model_dir / fname
      if not p.is_file():
        raise FileNotFoundError(f"Missing expert shard {p} (use --mirror-layer0 if Stage 3 is still downloading)")
      sh = FastShardIndex([p])
      self._raw_shards[shard_key] = sh

    t0 = time.perf_counter()
    pref = f"mtp.{src_layer}.ffn.experts.{exp_id}" if is_mtp else f"layers.{src_layer}.ffn.experts.{exp_id}"
    out = []
    nbytes = 0
    for m in ("w1", "w3", "w2"):
      tr, _ = sh.numpy_view(f"{pref}.{m}.trellis")
      suh, _ = sh.numpy_view(f"{pref}.{m}.suh")
      svh, _ = sh.numpy_view(f"{pref}.{m}.svh")
      tr_c = np.ascontiguousarray(tr)
      suh_c = np.ascontiguousarray(suh)
      svh_c = np.ascontiguousarray(svh)
      nbytes += tr_c.nbytes + suh_c.nbytes + svh_c.nbytes
      k2 = tr_c.shape[2] // 8
      out.extend([tr_c, suh_c, svh_c, k2])
    self.stats["disk_ms"] += (time.perf_counter() - t0) * 1000.0
    self.stats["disk_bytes"] += nbytes
    return tuple(out)

  def _get_expert_gpu(self, layer_id: int, exp_id: int) -> tuple[Any, ...]:
    is_mtp = layer_id >= self.n_backbone_layers
    # In mirror_layer0 mode, cache by logical (layer_id, exp_id) OR physical (0, exp_id)?
    # Using logical key simulates real 40-layer cache capacity; physical key avoids redundant disk reads.
    cache_key = (layer_id, exp_id)

    v = self.vram_cache.get(cache_key)
    if v is not None:
      self.stats["vram_hits"] += 1
      self.vram_cache.move_to_end(cache_key)
      return v

    r = self.ram_cache.get(cache_key)
    if r is not None:
      self.stats["ram_hits"] += 1
      self.ram_cache.move_to_end(cache_key)
    else:
      self.stats["disk_misses"] += 1
      if is_mtp and self.mtp_reader is not None:
        r = self._load_from_packed(self.mtp_reader, layer_id - self.n_backbone_layers, exp_id)
      elif (not is_mtp) and self.routed_reader is not None:
        phys_l = 0 if self.mirror_layer0 else layer_id
        r = self._load_from_packed(self.routed_reader, phys_l, exp_id)
      else:
        r = self._load_from_raw_shard(layer_id, exp_id)
      if self.ram_cap > 0:
        if len(self.ram_cache) >= self.ram_cap:
          self.ram_cache.popitem(last=False)
        self.ram_cache[cache_key] = r

    # Upload to AMD:0
    t0 = time.perf_counter()
    w1_tr, w1_suh, w1_svh, k1, w3_tr, w3_suh, w3_svh, k3, w2_tr, w2_suh, w2_svh, k2 = r
    gpu_tup = (
      Tensor(w1_tr, device=self.device).realize(),
      Tensor(w1_suh, device=self.device).realize(),
      Tensor(w1_svh, device=self.device).realize(),
      k1,
      Tensor(w3_tr, device=self.device).realize(),
      Tensor(w3_suh, device=self.device).realize(),
      Tensor(w3_svh, device=self.device).realize(),
      k3,
      Tensor(w2_tr, device=self.device).realize(),
      Tensor(w2_suh, device=self.device).realize(),
      Tensor(w2_svh, device=self.device).realize(),
      k2,
    )
    self.stats["h2d_ms"] += (time.perf_counter() - t0) * 1000.0

    if self.vram_cap > 0:
      if len(self.vram_cache) >= self.vram_cap:
        self.vram_cache.popitem(last=False)
      self.vram_cache[cache_key] = gpu_tup
    return gpu_tup

  def __call__(self, layer_id: int, x_2d: Tensor, weights: Tensor, indices: Tensor) -> Tensor:
    n_tok, dim = x_2d.shape
    x_f16 = x_2d if x_2d.dtype == dtypes.float16 else x_2d.cast(dtypes.float16)
    idx_np = indices.numpy()   # [N, K]
    w_np = weights.numpy()     # [N, K]

    buckets: dict[int, tuple[list[int], list[float]]] = {}
    for ti in range(n_tok):
      for ki in range(idx_np.shape[1]):
        eid = int(idx_np[ti, ki])
        wv = float(w_np[ti, ki])
        b = buckets.get(eid)
        if b is None:
          buckets[eid] = ([ti], [wv])
        else:
          b[0].append(ti)
          b[1].append(wv)

    y_acc = Tensor.zeros(n_tok, dim, dtype=dtypes.float32, device=self.device)
    for eid, (tok_ids, w_vals) in buckets.items():
      w1_t, w1_suh, w1_svh, k1, w3_t, w3_suh, w3_svh, k3, w2_t, w2_suh, w2_svh, k2 = self._get_expert_gpu(layer_id, eid)
      tg0 = time.perf_counter()
      m_tok = len(tok_ids)
      if n_tok == 1:
        xe = x_f16
        we = Tensor(np.array(w_vals, dtype=np.float32), device=self.device)
        out_e = K.dsv41_moe_expert_swiglu(
          xe, w1_t, w1_suh, w1_svh, k1, w3_t, w3_suh, w3_svh, k3, w2_t, w2_suh, w2_svh, k2,
          weight=we, swiglu_limit=self.swiglu_limit,
        ).cast(dtypes.float32)
        y_acc = (y_acc + out_e).realize()
      else:
        # Chunk at 16 for our EXL3 kernel
        tok_t = Tensor(np.array(tok_ids, dtype=np.int32), device=self.device)
        xe_all = x_f16[tok_t].contiguous()
        outs = []
        for s in range(0, m_tok, 16):
          e_idx = min(s + 16, m_tok)
          xe_c = xe_all[s:e_idx].contiguous()
          we_c = Tensor(np.array(w_vals[s:e_idx], dtype=np.float32), device=self.device)
          outs.append(
            K.dsv41_moe_expert_swiglu(
              xe_c, w1_t, w1_suh, w1_svh, k1, w3_t, w3_suh, w3_svh, k3, w2_t, w2_suh, w2_svh, k2,
              weight=we_c, swiglu_limit=self.swiglu_limit,
            ).cast(dtypes.float32)
          )
        out_e = outs[0] if len(outs) == 1 else Tensor.cat(*outs, dim=0)
        sc_idx = tok_t.reshape(m_tok, 1).expand(m_tok, dim)
        y_acc = (y_acc + Tensor.zeros(n_tok, dim, dtype=dtypes.float32, device=self.device).scatter(0, sc_idx, out_e)).realize()
      self.stats["gpu_ms"] += (time.perf_counter() - tg0) * 1000.0
    return y_acc


# ---------------------------------------------------------------------------
# Fast Production Model Loader for One-DGX-Spark
# ---------------------------------------------------------------------------
def load_dsv41_one_dgx_spark(
  model_dir: Path,
  *,
  device: str = "AMD:0",
  max_seq_len: int = 4096,
  load_mtp: bool = True,
  vram_cap: int = 240,
  ram_cap: int = 1024,
  mirror_layer0: bool = False,
  engram_dir: Path | None = None,
  fast_kernels: bool = True,
) -> tuple[M.DSV41Model, DSV41EXL3MoEBackend, FastShardIndex, CP2EngramReader | None, NgramHashState | None]:
  t0 = time.perf_counter()
  cfg = M.DSV41Config.from_json(model_dir / "config.json")
  cfg.max_batch_size = 1
  cfg.max_seq_len = max_seq_len
  cfg.vision_n_layers = 0  # text-only
  if not load_mtp:
    cfg.n_mtp_layers = 0
    cfg.dspark_block_size = 0

  if fast_kernels:
    # Patch model_dsv41 to use our silicon-verified RDNA3 HIP kernels!
    M.hc_split_sinkhorn = lambda mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters=20, eps=1e-6: (
      K.hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=hc_mult, sinkhorn_iters=sinkhorn_iters, eps=eps)
    )
    M.sparse_attn = lambda q, kv, attn_sink, topk_idxs, softmax_scale: (
      K.csa2_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale=softmax_scale)
    )

  M._LAZY_WEIGHT_INIT = True
  try:
    model = M.DSV41Model(cfg, device=device, dtype=dtypes.float16, allocate_dense_experts=False)
  finally:
    M._LAZY_WEIGHT_INIT = False

  shards = [model_dir / "native.safetensors"]
  for i in range(41):
    shards.append(model_dir / f"dense-{i:02d}.safetensors")
  if load_mtp:
    shards.append(model_dir / "mtp-native.safetensors")
    shards.append(model_dir / "mtp-dense.safetensors")

  idx = FastShardIndex(shards)

  # 1. CPU-mmap embed.weight (0 MiB VRAM!)
  emb_arr, emb_dt = idx.numpy_view("embed.weight")
  cpu_emb = CPUMmapEmbedding(emb_arr, emb_dt, device=device, out_dtype=dtypes.float16)
  model.embed = cpu_emb  # type: ignore[assignment]
  for m_blk in model.mtp:
    m_blk.embed = cpu_emb  # type: ignore[assignment]

  # 2. Group EXL3 dense linears
  exl3_groups: dict[str, dict[str, str]] = {}
  exl3_keys: set[str] = set()
  for k in idx.records:
    for suf in (".trellis", ".suh", ".svh", ".mul1"):
      if k.endswith(suf):
        pref = k[: -len(suf)]
        exl3_groups.setdefault(pref, {})[suf[1:]] = k
        exl3_keys.add(k)
        break

  exl3_bytes = 0
  exl3_count = 0
  for pref, grp in exl3_groups.items():
    tr_arr, _ = idx.numpy_view(grp["trellis"])
    suh_arr, _ = idx.numpy_view(grp["suh"])
    svh_arr, _ = idx.numpy_view(grp["svh"])
    in_f = int(suh_arr.shape[0])
    out_f = int(svh_arr.shape[0])
    k_half = int(tr_arr.shape[2] // 8)
    tr_t = Tensor(np.ascontiguousarray(tr_arr), device=device).realize()
    suh_t = Tensor(np.ascontiguousarray(suh_arr), device=device).realize()
    svh_t = Tensor(np.ascontiguousarray(svh_arr), device=device).realize()
    exl3_bytes += tr_arr.nbytes + suh_arr.nbytes + svh_arr.nbytes
    is_head = pref == "head"
    lin = EXL3LinearAMD(tr_t, suh_t, svh_t, k_half, out_f, in_f, out_fp16=(not is_head))
    target = M.OneDGXSparkWeightLoader.resolve_target(model, pref)
    assert target is not None, f"Could not resolve EXL3 target {pref}"
    parent, attr = target
    if isinstance(parent, list) and isinstance(attr, int):
      parent[attr] = lin
    else:
      cur = getattr(parent, attr, None)
      if isinstance(cur, M.DSV41Head):
        cur.proj = lin
      else:
        setattr(parent, attr, lin)
    exl3_count += 1

  # 3. Native tensors (norms, routers, hc_*, attn_sink, engram q/k, mtp markov/confidence)
  fp32_names = {
    "hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
    "attn_sink", "q_weight", "k_weight", "bias", "bias_vl",
  }
  native_bytes = 0
  native_count = 0
  skipped = 0
  for k in idx.records:
    if k in exl3_keys or k == "embed.weight":
      continue
    if k.startswith("vision.") or k.startswith("aligner.") or k.startswith("image_") or k.endswith(".bias_vl"):
      skipped += 1
      continue
    # Keep mtp.2.markov_head.embed on CPU mmap (saves 66 MiB VRAM!)
    if k == "mtp.2.markov_head.embed.weight" and len(model.mtp) >= 3:
      ma, mdt = idx.numpy_view(k)
      model.mtp[-1].markov_head.embed = CPUMmapEmbedding(ma, mdt, device=device, out_dtype=dtypes.float32)  # type: ignore[assignment]
      native_count += 1
      continue
    if k == "mtp.2.markov_head.head.weight" and len(model.mtp) >= 3:
      # Store F16 on GPU (66 MiB) instead of 132 MiB FP32
      t = idx.to_tensor(k, device=device, dtype=dtypes.float16)
      proj = model.mtp[-1].markov_head.head.proj
      proj.compute_dtype = None
      proj.load_weight(t)
      native_bytes += t.nbytes()
      native_count += 1
      continue

    if k.endswith(".weight"):
      pref = k[: -len(".weight")]
      if pref.endswith(".gate"):
        t = idx.to_tensor(k, device=device, dtype=dtypes.float32)
        target = M.OneDGXSparkWeightLoader.resolve_target(model, f"{pref}.weight")
        assert target is not None, f"Unresolved gate {k}"
        setattr(target[0], target[1], t)
        native_bytes += t.nbytes()
        native_count += 1
        continue
      target = M.OneDGXSparkWeightLoader.resolve_target(model, pref)
      if target is None:
        skipped += 1
        continue
      parent, attr = target
      obj = parent[attr] if isinstance(parent, list) else getattr(parent, attr, None)
      if isinstance(obj, M.DenseLinear):
        w_dt = dtypes.float32 if obj.compute_dtype == dtypes.float32 else dtypes.float16
        t = idx.to_tensor(k, device=device, dtype=w_dt)
        obj.load_weight(t)
        native_bytes += t.nbytes()
        native_count += 1
      elif isinstance(obj, M.DSV41RMSNorm):
        t = idx.to_tensor(k, device=device, dtype=dtypes.float16)
        obj.load_weight(t)
        native_bytes += t.nbytes()
        native_count += 1
      else:
        skipped += 1
      continue

    target = M.OneDGXSparkWeightLoader.resolve_target(model, k)
    if target is None:
      skipped += 1
      continue
    parent, attr = target
    p_dt = dtypes.float32 if attr in fp32_names else dtypes.float16
    t = idx.to_tensor(k, device=device, dtype=p_dt)
    setattr(parent, attr, t)
    native_bytes += t.nbytes()
    native_count += 1

  # 4. MoE Expert Backend
  backend = DSV41EXL3MoEBackend(
    model_dir,
    device=device,
    vram_cap=vram_cap,
    ram_cap=ram_cap,
    mirror_layer0=mirror_layer0,
    n_backbone_layers=cfg.n_layers,
    swiglu_limit=cfg.swiglu_limit,
  )
  model.set_expert_backend(backend)

  # 5. Optional CP2 Engram
  engram_reader: CP2EngramReader | None = None
  ngram_state: NgramHashState | None = None
  if engram_dir is not None and (engram_dir / "engram_L1.cp2").is_file() and (engram_dir / "engram_L14.cp2").is_file():
    engram_reader = CP2EngramReader(engram_dir)
    tmap_path = engram_dir / "engram_token_map.bin"
    if not tmap_path.is_file():
      from engram_cp2 import build_compressed_token_map, save_token_map
      tmap, cv = build_compressed_token_map(model_dir / "tokenizer.json")
      save_token_map(tmap_path, tmap, cv, cfg.engram_pad_id)
    ngram_state = NgramHashState.from_token_map_file(tmap_path, cfg.engram_layer_ids, cfg.engram_max_ngram_size, cfg.engram_vocab_size, cfg.engram_n_heads, cfg.engram_pad_id)

  dt_s = time.perf_counter() - t0
  print(
    f"[LOAD] DSV4.1-Flash loaded in {dt_s:.2f}s | "
    f"EXL3 dense: {exl3_count} mats ({exl3_bytes/1024**3:.3f} GiB) | "
    f"Native GPU: {native_count} ({native_bytes/1024**2:.1f} MiB) | "
    f"Total GPU weights: {(exl3_bytes+native_bytes)/1024**3:.3f} GiB | skipped={skipped} | "
    f"engram={'CP2' if engram_reader else 'OFF'}"
  )
  return model, backend, idx, engram_reader, ngram_state


def main() -> None:
  ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 TinyGrad AMD:0 Runner")
  ap.add_argument("--model-dir", type=Path, required=True)
  ap.add_argument("--engram-dir", type=Path, default=None)
  ap.add_argument("--max-seq-len", type=int, default=4096)
  ap.add_argument("--vram-cap", type=int, default=200)
  ap.add_argument("--ram-cap", type=int, default=512)
  ap.add_argument("--mirror-layer0", action="store_true", help="Mirror routed-00 across layers 1..39 for Stage-1 early bringup")
  ap.add_argument("--no-mtp", action="store_true")
  ap.add_argument("--no-fast-kernels", action="store_true")
  ap.add_argument("--prompt-ids", type=str, default="0,128798,3594,374,264,1296")
  ap.add_argument("--decode-steps", type=int, default=5)
  ap.add_argument("--check-dspark", action="store_true")
  args = ap.parse_args()

  model, backend, idx, engram_reader, ngram_state = load_dsv41_one_dgx_spark(
    args.model_dir,
    max_seq_len=args.max_seq_len,
    load_mtp=(not args.no_mtp),
    vram_cap=args.vram_cap,
    ram_cap=args.ram_cap,
    mirror_layer0=args.mirror_layer0,
    engram_dir=args.engram_dir,
    fast_kernels=(not args.no_fast_kernels),
  )

  prompt_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()]
  inp = Tensor(np.array([prompt_ids], dtype=np.int32), device="AMD:0").realize()

  def _fetch_engram(ids_list: list[int], start_pos: int) -> dict[int, Tensor] | None:
    if engram_reader is None or ngram_state is None:
      return None
    ids_np = np.array([ids_list], dtype=np.int64)
    hashes = ngram_state.forward(ids_np, start_pos)  # [1, S, 2, 24]
    out: dict[int, Tensor] = {}
    for li, layer_id in enumerate(model.cfg.engram_layer_ids):
      rows = engram_reader.lookup(layer_id, hashes[0, :, li, :])  # [S, 24, 256] f32
      out[layer_id] = Tensor(rows.reshape(1, len(ids_list), -1).astype(np.float16), device="AMD:0").realize()
    return out

  backend.reset_stats()
  t0 = time.perf_counter()
  eng_p = _fetch_engram(prompt_ids, 0)
  out_id, logits, main_h = model.forward(inp, start_pos=0, engram_embs=eng_p, temperature=0.0)
  tok = int(out_id.numpy()[0])
  logits_np = logits.numpy()
  t_pp = (time.perf_counter() - t0) * 1000.0
  n_nan = int(np.isnan(logits_np).sum()) + int(np.isinf(logits_np).sum())
  top5 = np.argsort(logits_np[0])[-5:][::-1].tolist()
  print(f"[PREFILL] S={len(prompt_ids)} | {t_pp:.1f} ms | next_tok={tok} top5={top5} nan_inf={n_nan} | moe={backend.stats}")
  assert n_nan == 0, f"NaN/Inf in prefill logits ({n_nan})!"

  if args.check_dspark and not args.no_mtp:
    ts0 = time.perf_counter()
    model.forward_spec(out_id, main_h, start_pos=0, temperature=0.0)
    print(f"[DSPARK PREFILL SEED] {(time.perf_counter()-ts0)*1000.0:.1f} ms")

  pos = len(prompt_ids)
  gen = [tok]
  for step in range(args.decode_steps):
    if args.check_dspark and not args.no_mtp:
      ts0 = time.perf_counter()
      draft_ids, draft_logits, draft_conf = model.forward_spec(
        Tensor(np.array([tok], dtype=np.int32), device="AMD:0"),
        main_h[:, -1:, :],
        start_pos=pos - 1,
        temperature=0.0,
      )
      d_ids = draft_ids.numpy()[0].tolist()
      d_conf = [round(float(c), 3) for c in draft_conf.numpy()[0]]
      d_ms = (time.perf_counter() - ts0) * 1000.0
      print(f"  [DSPARK step={step}] {d_ms:.1f} ms | draft_ids={d_ids[1:]} conf={d_conf}")

    backend.reset_stats()
    t0 = time.perf_counter()
    eng_d = _fetch_engram([tok], pos)
    in_t = Tensor(np.array([[tok]], dtype=np.int32), device="AMD:0").realize()
    out_id, logits, main_h = model.forward(in_t, start_pos=pos, engram_embs=eng_d, temperature=0.0)
    tok = int(out_id.numpy()[0])
    logits_np = logits.numpy()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    n_nan = int(np.isnan(logits_np).sum()) + int(np.isinf(logits_np).sum())
    st = backend.stats
    tot_e = max(1, st["vram_hits"] + st["ram_hits"] + st["disk_misses"])
    print(
      f"[DECODE step={step} pos={pos}] {dt_ms:.1f} ms ({1000.0/dt_ms:.2f} t/s) | tok={tok} nan={n_nan} | "
      f"vram={st['vram_hits']}/{tot_e} ram={st['ram_hits']}/{tot_e} disk={st['disk_misses']}/{tot_e} "
      f"(disk={st['disk_ms']:.1f}ms h2d={st['h2d_ms']:.1f}ms gpu={st['gpu_ms']:.1f}ms)"
    )
    assert n_nan == 0, f"NaN/Inf in decode step {step}!"
    gen.append(tok)
    pos += 1

  print(f"[DONE] generated token ids: {gen}")
  backend.close()
  idx.close()


if __name__ == "__main__":
  main()
