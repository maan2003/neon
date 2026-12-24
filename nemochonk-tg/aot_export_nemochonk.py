#!/usr/bin/env python3
"""NemoChonk-Nano-95B-A7B-Preview AOT Bundle Exporter -> Zero-Python `nemochonk-rs`.

Captures all `@TinyJit` HCQ2 subgraphs of `NemoChonkTextModel` (`embed`, grouped
`nonmoe_run`, 28x ShortcutMoE `prep`/`a0`/`a1_t1`/`a1_t2_add`/`a1_t2_only`/`epi`/
`epi_next_prep`, `head`, `head_argmax`, `taps_cat`, and speculative `commit_linear`/
`commit_tree`/`compact_kv`) for each requested tree/batch size `T` (e.g. `1,2,4,6,8`).

Every persistent GPU buffer in every captured graph is bound to one of:
  1. `safetensors_binding` (EXL3 `trellis`/`suh`/`svh`, `embed_tokens`, dense norms/projections
     with shard filename, byte_offset, nbytes, src_dtype, dst_dtype, transform),
  2. `runtime_slot` (shared persistent slots: `tier0_bank`, `host_bank`, `tok_buf_t{T}`,
     `topk_out_buf_t{T}`, `t0/t1/t2_slot_buf_t{T}`, `zin/w/zram_a0/a1_t{T}`, `tree_par/mask`,
     `conv_state_*`, `recur_state_*`, `snap_recur_*`, `verify_{k,v,b,d,cw}_*`,
     `key/value/idx_k_cache_*`, `keep_idx_buf`, ping-pong `streams_{a,b}`, `streams_mid`,
     `u_shared`, `z0`, `tap_stream_*`, `logits_io`, `argmax_io`, `taps_io`),
  3. `init_data/buf_<id>.bin` (tiny precomputed constants).

Usage on `no-plastic` (live AMD:0 gfx1102 + AMD:1 gfx1103):
  PYTHONPATH=~/src/qwen4-tg/tinygrad:~/src/qwen4-tg:~/src/nemochonk-tg \\
    python3 aot_export_nemochonk.py \\
      --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview-exl3 \\
      --experts-bin /path/to/experts.bin \\
      --out-dir /path/to/nemochonk-aot-bundle \\
      --tree-sizes 1,2,4,6,8

Local dry-run / plan check (zero GPU, works without tinygrad):
  python3 aot_export_nemochonk.py --dry-run --tree-sizes 1,2,4,6,8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_QWEN4_TG = _THIS_DIR.parent / "qwen4-tg"
for _p in (str(_THIS_DIR), str(_QWEN4_TG)):
  if _p not in sys.path:
    sys.path.insert(0, _p)


DEFAULT_HYBRID_PATTERN = (
  "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def parse_layer_pattern_standalone(pattern: str = DEFAULT_HYBRID_PATTERN) -> list[dict[str, Any]]:
  """Pure-stdlib hybrid_layer_pattern parser (used by `--dry-run` even without tinygrad)."""
  blocks: list[dict[str, Any]] = []
  moe_idx = 0
  for sub_idx, ch in enumerate(pattern):
    if ch in ("M", "*"):
      blocks.append({
        "block_idx": len(blocks),
        "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
        "ffn_type": "none",
        "moe_layer_idx": None,
      })
    elif ch in ("-", "E"):
      blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
      if ch == "E":
        blocks[-1]["moe_layer_idx"] = moe_idx
        moe_idx += 1
    else:
      raise ValueError(f"Unknown char {ch!r} at {sub_idx}")
  return blocks


def plan_forward_steps(
  layer_specs: list[dict[str, Any]],
  *,
  target_layer_ids: tuple[int, ...] = (4, 12, 20, 28, 36),
  tap_after_layer: bool = True,
  fuse_nonmoe_groups: bool = True,
  fuse_nonmoe_next_prep: bool = True,
  fuse_epi_next_prep: bool = True,
) -> list[dict[str, Any]]:
  """Compute the exact grouped non-MoE + 28x MoE step schedule matching `_forward_hcq_jit`."""
  tap_set = set(target_layer_ids)
  n_layers = len(layer_specs)
  steps: list[dict[str, Any]] = []
  idx = 0
  prep_fused_by_prev = False

  while idx < n_layers:
    ls = layer_specs[idx]
    li = ls["block_idx"]
    if ls["ffn_type"] != "moe":
      prep_fused_by_prev = False
      run = [ls]
      if fuse_nonmoe_groups and li not in tap_set:
        j = idx + 1
        while j < n_layers and layer_specs[j]["ffn_type"] != "moe" and layer_specs[j]["block_idx"] not in tap_set:
          run.append(layer_specs[j])
          j += 1
      next_idx = idx + len(run)
      next_moe_li: int | None = None
      if (
        fuse_nonmoe_next_prep
        and next_idx < n_layers
        and layer_specs[next_idx]["ffn_type"] == "moe"
        and not (tap_after_layer and run[-1]["block_idx"] in tap_set)
        and not (not tap_after_layer and layer_specs[next_idx]["block_idx"] in tap_set)
      ):
        next_moe_li = layer_specs[next_idx]["block_idx"]
        prep_fused_by_prev = True
      steps.append({
        "kind": "nonmoe_run",
        "layer_ids": [x["block_idx"] for x in run],
        "has_mqa": any(x["mixer_type"] == "sparse_mqa" for x in run),
        "fused_next_moe_layer": next_moe_li,
      })
      idx = next_idx
    else:
      next_ls = layer_specs[idx + 1] if (idx + 1) < n_layers else None
      can_fuse_epi = bool(
        fuse_epi_next_prep
        and next_ls is not None
        and next_ls["ffn_type"] == "moe"
        and not (not tap_after_layer and next_ls["block_idx"] in tap_set)
      )
      steps.append({
        "kind": "moe_layer",
        "layer_idx": li,
        "moe_layer_idx": int(ls["moe_layer_idx"]),
        "mixer_type": ls["mixer_type"],
        "need_standalone_prep": not prep_fused_by_prev,
        "fuse_epi_next_prep": can_fuse_epi,
        "next_moe_layer_idx": next_ls["block_idx"] if can_fuse_epi and next_ls is not None else None,
      })
      prep_fused_by_prev = can_fuse_epi
      idx += 1
  return steps


def _dtype_to_st_tag(dt: Any) -> str:
  name = str(getattr(dt, "name", dt)).lower()
  mapping = {
    "float": "F32",
    "float32": "F32",
    "half": "F16",
    "float16": "F16",
    "bfloat16": "BF16",
    "short": "I16",
    "int16": "I16",
    "ushort": "U16",
    "uint16": "U16",
    "uchar": "U8",
    "uint8": "U8",
    "int": "I32",
    "int32": "I32",
  }
  return mapping.get(name, name.upper())


def _safe_uop_buffer(u: Any) -> Any | None:
  from tinygrad.uop.ops import Ops
  if u is None:
    return None
  ub = u.base
  if ub.op is Ops.BUFFER:
    try:
      return ub.buffer
    except (AssertionError, AttributeError):
      return None
  return None


class NemoChonkBufferRegistry:
  """Maps TinyGrad `Buffer` / `UOp` identities to `safetensors_binding` or `runtime_slot`."""

  def __init__(self, device_map: dict[str, str] | None = None) -> None:
    self.device_map = device_map or {}
    self.st_by_buf: dict[int, dict[str, Any]] = {}
    self.st_by_uop: dict[Any, dict[str, Any]] = {}
    self.slot_by_buf: dict[int, dict[str, Any]] = {}
    self.slot_by_uop: dict[Any, dict[str, Any]] = {}
    self.shared_slot_specs: dict[str, dict[str, Any]] = {}

  def _norm_dev(self, dev: str) -> str:
    if dev in self.device_map:
      return self.device_map[dev]
    if dev in ("NULL", "NULL:0", "CPU"):
      return "AMD:0"
    if dev.startswith("NULL:"):
      return "AMD:" + dev.split(":", 1)[1]
    from tinygrad import Device
    return Device.canonicalize(dev)

  @staticmethod
  def _extract(obj: Any) -> tuple[Any | None, Any | None]:
    from tinygrad import Tensor, UOp
    if obj is None:
      return None, None
    if isinstance(obj, Tensor):
      u = obj.uop.base
      return _safe_uop_buffer(u), u
    if isinstance(obj, UOp):
      u = obj.base
      return _safe_uop_buffer(u), u
    if hasattr(obj, "nbytes") and hasattr(obj, "device"):
      return obj, None
    return None, None

  def register_safetensors(
    self,
    tensor_obj: Any,
    entry: Any,
    *,
    transform: str | None = None,
    dst_dtype: str | None = None,
  ) -> None:
    buf, uop = self._extract(tensor_obj)
    if buf is None and uop is None:
      return
    dst_dt = dst_dtype or (_dtype_to_st_tag(tensor_obj.dtype) if hasattr(tensor_obj, "dtype") else entry.dtype)
    src_dt = str(entry.dtype)
    if transform is None:
      if src_dt == "BF16" and dst_dt == "F32":
        transform = "bf16_to_f32"
      elif src_dt == "F16" and dst_dt == "F32":
        transform = "f16_to_f32"
      elif src_dt == "BF16" and dst_dt == "F16":
        transform = "bf16_to_f16"
      elif src_dt == "F32" and dst_dt == "F16":
        transform = "f32_to_f16"
      else:
        transform = "none"
    nbytes = int(tensor_obj.nbytes()) if hasattr(tensor_obj, "nbytes") and callable(tensor_obj.nbytes) else int(entry.nbytes)
    meta = {
      "tensor": entry.name,
      "shard": Path(entry.shard_path).name,
      "byte_offset": 0,
      "nbytes": nbytes,
      "src_dtype": src_dt,
      "dst_dtype": dst_dt,
      "transform": transform,
    }
    if buf is not None:
      self.st_by_buf[id(buf)] = meta
    if uop is not None:
      self.st_by_uop[uop] = meta

  def register_exl3_linear(self, lin_mod: Any, lin_spec: Any) -> None:
    self.register_safetensors(lin_mod.trellis, lin_spec.trellis, transform="none")
    self.register_safetensors(lin_mod.suh, lin_spec.suh, transform="none")
    self.register_safetensors(lin_mod.svh, lin_spec.svh, transform="none")

  def register_slot(
    self,
    obj: Any,
    name: str,
    kind: str,
    device: str,
    size_bytes: int,
    *,
    host: bool = False,
    uncached: bool = False,
    cpu_access: bool = True,
    layer: int | None = None,
  ) -> None:
    buf, uop = self._extract(obj)
    slot_meta: dict[str, Any] = {"kind": kind, "name": name, "shared": True}
    if layer is not None:
      slot_meta["layer"] = int(layer)
    if buf is not None:
      self.slot_by_buf[id(buf)] = slot_meta
      opts = getattr(buf, "options", None)
      if opts is not None:
        host = host or bool(getattr(opts, "host", False))
        uncached = uncached or bool(getattr(opts, "uncached", False))
        cpu_access = cpu_access or bool(getattr(opts, "cpu_access", False))
    if uop is not None:
      self.slot_by_uop[uop] = slot_meta
    self.register_slot_spec(
      name=name,
      kind=kind,
      device=device,
      size_bytes=size_bytes,
      host=host,
      uncached=uncached,
      cpu_access=cpu_access,
    )

  def register_slot_spec(
    self,
    *,
    name: str,
    kind: str,
    device: str,
    size_bytes: int,
    host: bool = False,
    uncached: bool = False,
    cpu_access: bool = True,
  ) -> None:
    self.shared_slot_specs[name] = {
      "name": name,
      "kind": kind,
      "device": self._norm_dev(str(device)),
      "size_bytes": int(size_bytes),
      "host": bool(host),
      "uncached": bool(uncached),
      "cpu_access": bool(cpu_access),
    }

  def lookup_safetensors(self, u: Any) -> dict[str, Any] | None:
    ub = u.base
    b = _safe_uop_buffer(ub)
    return self.st_by_uop.get(ub) or (self.st_by_buf.get(id(b)) if b is not None else None)

  def lookup_slot(self, u: Any) -> dict[str, Any] | None:
    ub = u.base
    b = _safe_uop_buffer(ub)
    return self.slot_by_uop.get(ub) or (self.slot_by_buf.get(id(b)) if b is not None else None)


def index_nemochonk_buffers(
  model: Any,
  spec: Any,
  cache: Any,
  expert_cache: Any,
  tree_sizes: list[int],
  device_map: dict[str, str],
  spec_prefetch_k: int = 0,
  spec_prefetch_depth: int = 1,
  prefill_batch: int = 0,
  prefill_max_pairs: int = 768,
  prefill_max_tiles: int = 768,
) -> NemoChonkBufferRegistry:
  """Register EVERY weight tensor and persistent runtime buffer across model, cache, and expert_cache."""
  reg = NemoChonkBufferRegistry(device_map=device_map)

  # 1. Token embedding, final readout, final norm, lm_head
  reg.register_safetensors(model.embed_tokens.trellis, spec.embed_trellis, transform="none")
  reg.register_safetensors(model.embed_tokens.signs, spec.embed_signs, transform="none")
  reg.register_safetensors(model.wide_residual_readout.read_logit, spec.wide_residual_readout)
  reg.register_safetensors(model.final_norm, spec.final_norm)
  reg.register_exl3_linear(model.lm_head, spec.lm_head)

  # 2. All 40 decoder layers
  for layer, ls in zip(model.layers, spec.layers):
    reg.register_safetensors(layer.attn_reader.read_logit, ls.dense_tensors["attn_read_logit"])
    reg.register_safetensors(layer.attn_writer.write_logit, ls.dense_tensors["attn_write_logit"])
    reg.register_safetensors(layer.attn_writer.retention_logit, ls.dense_tensors["attn_retention_logit"])
    reg.register_safetensors(layer.attention_norm, ls.dense_tensors["attention_norm"])

    if ls.mixer_type == "gdp":
      mx = layer.mixer
      for proj in ("q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj"):
        reg.register_exl3_linear(getattr(mx, proj), ls.exl3_linears[f"mixer.{proj}"])
      a_ent = ls.dense_tensors["mixer.A_log"]
      reg.register_safetensors(mx.A_log, a_ent)
      neg_tr = {
        "F32": "neg_exp_f32",
        "BF16": "neg_exp_bf16_to_f32",
        "F16": "neg_exp_f16_to_f32",
      }.get(a_ent.dtype, "neg_exp_f32")
      reg.register_safetensors(mx.neg_exp_A, a_ent, transform=neg_tr, dst_dtype="F32")
      reg.register_safetensors(mx.dt_bias, ls.dense_tensors["mixer.dt_bias"])
      reg.register_safetensors(mx.conv1d, ls.dense_tensors["mixer.conv1d"])
      reg.register_safetensors(mx.beta_proj, ls.dense_tensors["mixer.beta_proj"])
      reg.register_safetensors(mx.decay_proj, ls.dense_tensors["mixer.decay_proj"])
      reg.register_safetensors(mx.o_norm, ls.dense_tensors["mixer.o_norm"])
    else:
      mx = layer.mixer
      for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        reg.register_exl3_linear(getattr(mx, proj), ls.exl3_linears[f"mixer.{proj}"])
      reg.register_safetensors(mx.idx_q_norm_w, ls.dense_tensors["mixer.indexer_q_input_norm.weight"])
      reg.register_safetensors(mx.idx_q_norm_b, ls.dense_tensors["mixer.indexer_q_input_norm.bias"])
      reg.register_safetensors(mx.idx_wq_b, ls.dense_tensors["mixer.indexer_wq_b"])
      reg.register_safetensors(mx.idx_wk, ls.dense_tensors["mixer.indexer_wk"])
      reg.register_safetensors(mx.idx_k_norm_w, ls.dense_tensors["mixer.indexer_k_norm.weight"])
      reg.register_safetensors(mx.idx_k_norm_b, ls.dense_tensors["mixer.indexer_k_norm.bias"])
      reg.register_safetensors(mx.idx_w_proj, ls.dense_tensors["mixer.indexer_weights_proj"])

    if ls.ffn_type != "none":
      reg.register_safetensors(layer.ffn_reader.read_logit, ls.dense_tensors["ffn_read_logit"])
      reg.register_safetensors(layer.ffn_writer.write_logit, ls.dense_tensors["ffn_write_logit"])
      reg.register_safetensors(layer.ffn_writer.retention_logit, ls.dense_tensors["ffn_retention_logit"])
      reg.register_safetensors(layer.ffn_norm, ls.dense_tensors["ffn_norm"])

    if ls.ffn_type == "dense":
      reg.register_exl3_linear(layer.ffn.w1, ls.exl3_linears["ffn.w1"])
      reg.register_exl3_linear(layer.ffn.w2, ls.exl3_linears["ffn.w2"])
    elif ls.ffn_type == "moe":
      moe = layer.ffn
      reg.register_safetensors(moe.shortcut_reader.read_logit, ls.dense_tensors["ffn.shortcut_read_logit"])
      reg.register_safetensors(moe.shortcut_pre_norm, ls.dense_tensors["ffn.shortcut_pre_norm"])
      reg.register_safetensors(moe.gate, ls.dense_tensors["ffn.gate"], dst_dtype="F16")
      reg.register_safetensors(moe.router_biases, ls.dense_tensors["ffn.router_biases"])
      reg.register_exl3_linear(moe.routed_down_proj, ls.exl3_linears["ffn.routed_expert_down_proj"])
      reg.register_safetensors(moe.routed_expert_norm, ls.dense_tensors["ffn.routed_expert_norm"])
      reg.register_exl3_linear(moe.routed_up_proj, ls.exl3_linears["ffn.routed_expert_up_proj"])
      reg.register_exl3_linear(moe.shared_w1, ls.exl3_linears["ffn.shared_w1"])
      reg.register_exl3_linear(moe.shared_w2, ls.exl3_linears["ffn.shared_w2"])

  # 3. 3-Tier Expert Cache banks (`tier0_bank` on AMD:0 VRAM, `host_bank` on AMD:1 DDR5)
  if getattr(expert_cache, "tier0_bank", None) is not None:
    t0 = expert_cache.tier0_bank
    reg.register_slot(
      t0, "tier0_bank", "tier0_bank", expert_cache.vram_device, int(t0.nbytes()),
      host=False, uncached=False, cpu_access=True,
    )
    if getattr(expert_cache, "_tier0_buf", None) is not None:
      reg.register_slot(
        expert_cache._tier0_buf, "tier0_bank", "tier0_bank", expert_cache.vram_device,
        int(expert_cache._tier0_buf.nbytes), host=False, uncached=False, cpu_access=True,
      )
  if getattr(expert_cache, "host_bank", None) is not None:
    hb = expert_cache.host_bank
    reg.register_slot(
      hb, "host_bank", "host_bank", expert_cache.ram_device, int(hb.nbytes()),
      host=True, uncached=False, cpu_access=True,
    )
    if getattr(expert_cache, "_host_buf", None) is not None:
      reg.register_slot(
        expert_cache._host_buf, "host_bank", "host_bank", expert_cache.ram_device,
        int(expert_cache._host_buf.nbytes), host=True, uncached=False, cpu_access=True,
      )

  # 4. NemoChonkCache persistent state buffers (32 GDP + 8 Sparse MQA + speculative verify bufs)
  for li, t in cache.conv_states.items():
    reg.register_slot(t, f"conv_state_{li}", "conv_state", cache.device, int(t.nbytes()), cpu_access=True, layer=li)
  for li, t in cache.recur_states.items():
    reg.register_slot(t, f"recur_state_{li}", "recur_state", cache.device, int(t.nbytes()), cpu_access=True, layer=li)
  for li, t in cache.key_cache.items():
    reg.register_slot(t, f"key_cache_{li}", "key_cache", cache.device, int(t.nbytes()), cpu_access=True, layer=li)
  for li, t in cache.value_cache.items():
    reg.register_slot(t, f"value_cache_{li}", "value_cache", cache.device, int(t.nbytes()), cpu_access=True, layer=li)
  for li, t in cache.indexer_k_cache.items():
    reg.register_slot(t, f"idx_k_cache_{li}", "idx_k_cache", cache.device, int(t.nbytes()), cpu_access=True, layer=li)

  ki_buf = cache._get_keep_idx_buf()
  reg.register_slot(
    ki_buf.tensor, "keep_idx_buf", "keep_idx_buf", cache.device, int(ki_buf.tensor.nbytes()),
    host=True, uncached=True, cpu_access=True,
  )

  for T in tree_sizes:
    cache.ensure_verify_bufs(T)
    for li, t in cache._snap_recur.items():
      reg.register_slot(t, f"snap_recur_{li}", "snap_recur", cache.device, int(t.nbytes()), cpu_access=False, layer=li)
    for (li, t_i), (kb, vb, bb, db, cwb) in cache._hip_verify_static.items():
      if t_i != T:
        continue
      for tag, ten in (("k", kb), ("v", vb), ("b", bb), ("d", db), ("cw", cwb)):
        reg.register_slot(
          ten, f"verify_{tag}_{li}_t{T}", f"verify_{tag}", cache.device, int(ten.nbytes()),
          cpu_access=False, layer=li,
        )

    # Per-T static I/O & exchange buffers
    from nemochonk_model import _StaticInt32Buf
    if T not in model._tok_bufs:
      model._tok_bufs[T] = _StaticInt32Buf((1, T), model.vram_device)
    tok_b = model._tok_bufs[T]
    reg.register_slot(
      tok_b.tensor, f"tok_buf_t{T}", "tok_buf", model.vram_device, int(tok_b.tensor.nbytes()),
      host=True, uncached=True, cpu_access=True,
    )
    tk_out = model._get_topk_out_buf(T)
    reg.register_slot(
      tk_out.tensor, f"topk_out_buf_t{T}", "topk_out_buf", model.vram_device, int(tk_out.tensor.nbytes()),
      host=True, uncached=True, cpu_access=True,
    )
    if spec_prefetch_k > 0:
      sp_out = model._get_spec_topk_buf(T, max(1, int(spec_prefetch_depth)), spec_prefetch_k)
      reg.register_slot(
        sp_out.tensor, f"spec_topk_buf_t{T}", "spec_topk_buf", model.vram_device, int(sp_out.tensor.nbytes()),
        host=True, uncached=True, cpu_access=True,
      )
    t0_b, t1_b, t2_b = model._get_slot_bufs(T)
    reg.register_slot(
      t0_b.tensor, f"t0_slot_buf_t{T}", "t0_slot_buf", model.vram_device, int(t0_b.tensor.nbytes()),
      host=True, uncached=True, cpu_access=True,
    )
    reg.register_slot(
      t1_b.tensor, f"t1_slot_buf_t{T}", "t1_slot_buf", model.ram_device, int(t1_b.tensor.nbytes()),
      host=True, uncached=True, cpu_access=True,
    )
    reg.register_slot(
      t2_b.tensor, f"t2_slot_buf_t{T}", "t2_slot_buf", model.ram_device, int(t2_b.tensor.nbytes()),
      host=True, uncached=True, cpu_access=True,
    )
    tp_b, tm_b = model._get_tree_bufs(T)
    reg.register_slot(
      tp_b.tensor, f"tree_par_buf_t{T}", "tree_par_buf", model.vram_device, int(tp_b.tensor.nbytes()),
      host=True, uncached=True, cpu_access=True,
    )
    reg.register_slot(
      tm_b.tensor, f"tree_mask_buf_t{T}", "tree_mask_buf", model.vram_device, int(tm_b.tensor.nbytes()),
      host=True, uncached=True, cpu_access=True,
    )
    xchg = model._get_xchg_bufs(T)
    same_xchg = (xchg["zin_a0"] is xchg["zin_a1"])
    for k_name, dev_s in [
      ("zin_a0", model.vram_device),
      ("w_a0", model.vram_device),
      ("zram_a0", model.vram_device),
      ("zin_a1", model.ram_device),
      ("w_a1", model.ram_device),
      ("zram_a1", model.ram_device),
    ]:
      if same_xchg and k_name.endswith("_a1"):
        continue
      xb = xchg[k_name]
      reg.register_slot(
        xb.tensor, f"{k_name}_t{T}", k_name, dev_s, int(xb.nbytes),
        host=True, uncached=True, cpu_access=True,
      )

  # 5. Optional linear batched prefill buffers (NO verify_*, NO tap_stream_*, host-pinned taps_io_t{B}!)
  if prefill_batch > 0:
    B = int(prefill_batch)
    from nemochonk_model import _StaticInt32Buf
    if B not in model._tok_bufs:
      model._tok_bufs[B] = _StaticInt32Buf((1, B), model.vram_device)
    tok_b = model._tok_bufs[B]
    reg.register_slot(
      tok_b.tensor, f"tok_buf_t{B}", "tok_buf", model.vram_device, int(tok_b.tensor.nbytes()),
      host=True, uncached=True, cpu_access=True,
    )
    tk_out = model._get_topk_out_buf(B)
    reg.register_slot(
      tk_out.tensor, f"topk_out_buf_t{B}", "topk_out_buf", model.vram_device, int(tk_out.tensor.nbytes()),
      host=True, uncached=True, cpu_access=True,
    )
    xchg_p = model._get_xchg_bufs(B)
    same_xchg_p = (xchg_p["zin_a0"] is xchg_p["zin_a1"])
    for k_name, dev_s in [
      ("zin_a0", model.vram_device),
      ("w_a0", model.vram_device),
      ("zram_a0", model.vram_device),
      ("zin_a1", model.ram_device),
      ("zram_a1", model.ram_device),
    ]:
      if same_xchg_p and k_name.endswith("_a1"):
        continue
      xb = xchg_p[k_name]
      reg.register_slot(
        xb.tensor, f"{k_name}_t{B}", k_name, dev_s, int(xb.nbytes),
        host=True, uncached=True, cpu_access=True,
      )
    z0_p = model._get_prefill_z0_buf(B)
    reg.register_slot(
      z0_p, f"z0_t{B}", "z0", model.vram_device, int(z0_p.nbytes()),
      host=False, uncached=False, cpu_access=True,
    )
    taps_p = model._get_prefill_taps_io_buf(B)
    reg.register_slot(
      taps_p.tensor, f"taps_io_t{B}", "taps_io", model.vram_device, int(taps_p.nbytes),
      host=True, uncached=True, cpu_access=True,
    )
    for tag, dev_s in (("t0", model.vram_device), ("a1", model.ram_device)):
      gbufs = model._get_prefill_grp_bufs(
        B, dev_s, tag=tag, max_pairs=prefill_max_pairs, max_tiles=prefill_max_tiles,
      )
      for gkey, gobj in gbufs.items():
        nbytes_g = int(gobj.nbytes) if hasattr(gobj, "nbytes") else int(gobj.tensor.nbytes())
        reg.register_slot(
          gobj.tensor, f"grp_{tag}_{gkey}_t{B}", f"grp_{gkey}", dev_s, nbytes_g,
          host=True, uncached=True, cpu_access=True,
        )

  return reg


def _annotate_and_save_manifest(
  sub_dir: Path,
  manifest: dict[str, Any],
  captured_jit: Any,
  reg: NemoChonkBufferRegistry,
  *,
  input_slot_names: dict[int, tuple[str, str]] | None = None,
  output_slot_names: dict[int, tuple[str, str, bool]] | None = None,
  shared_kernels_dir: Path | None = None,
) -> dict[str, Any]:
  """Annotate every buffer in `manifest` with `safetensors_binding`, `runtime_slot`, or `init_file`."""
  input_slot_names = input_slot_names or {}
  output_slot_names = output_slot_names or {}

  n_inputs = len(captured_jit.expected_input_info) if captured_jit is not None else 0
  init_dir = sub_dir / "init_data"

  out_id_to_idx = {bid: oi for oi, bid in enumerate(manifest.get("output_buf_ids", []))}

  for b in manifest["buffers"]:
    bid = b["id"]
    kind = b["kind"]
    slot = b["slot"]

    # 1. Explicit inter-graph input slot mapping (by input arg index)
    if kind == "input" and slot in input_slot_names:
      sname, skind = input_slot_names[slot]
      b["role"] = f"slot:{sname}"
      b["runtime_slot"] = {"kind": skind, "name": sname, "shared": True}
      if sname not in reg.shared_slot_specs:
        reg.register_slot_spec(
          name=sname, kind=skind, device=b["device"], size_bytes=b["size_bytes"],
          host=b["host"], uncached=b["uncached"], cpu_access=b["cpu_access"],
        )
      continue

    # 2. Explicit inter-graph output slot mapping (by output index)
    if bid in out_id_to_idx and out_id_to_idx[bid] in output_slot_names:
      sname, skind, need_cpu = output_slot_names[out_id_to_idx[bid]]
      b["role"] = f"slot:{sname}"
      b["runtime_slot"] = {"kind": skind, "name": sname, "shared": True}
      if sname not in reg.shared_slot_specs:
        reg.register_slot_spec(
          name=sname, kind=skind, device=b["device"], size_bytes=b["size_bytes"],
          host=b["host"], uncached=b["uncached"], cpu_access=(b["cpu_access"] or need_cpu),
        )
      continue

    # 3. Held persistent buffers -> lookup in registry (`safetensors_binding` | `runtime_slot` | `init_data`)
    if kind == "held" and captured_jit is not None:
      hidx = slot - n_inputs
      if 0 <= hidx < len(captured_jit._externs):
        hu = captured_jit._externs[hidx]
        rs = reg.lookup_slot(hu)
        if rs is not None:
          b["role"] = f"slot:{rs['name']}"
          b["runtime_slot"] = dict(rs)
          continue
        sb = reg.lookup_safetensors(hu)
        if sb is not None:
          b["role"] = f"st:{sb['tensor']}"
          b["safetensors_binding"] = dict(sb)
          continue
        # Fallback for tiny derived constants (e.g. WideResidual alpha/w/gamma <= 1 MiB)
        if bid not in out_id_to_idx:
          buf_obj = _safe_uop_buffer(hu)
          if buf_obj is not None and b["size_bytes"] <= 4 * 1024 * 1024:
            try:
              raw = bytes(buf_obj.as_buffer())
              init_dir.mkdir(parents=True, exist_ok=True)
              rel = f"init_data/buf_{bid}.bin"
              (sub_dir / rel).write_bytes(raw)
              b["init_file"] = rel
              b["role"] = f"init_const:{bid}"
            except Exception:
              pass

  # Optionally deduplicate `.hsaco` files into one top-level `kernels/` directory
  if shared_kernels_dir is not None:
    shared_kernels_dir.mkdir(parents=True, exist_ok=True)
    local_kdir = sub_dir / "kernels"
    for km in manifest.get("kernels", []):
      sha = km["sha256"]
      src_elf = local_kdir / f"{sha}.hsaco"
      dst_elf = shared_kernels_dir / f"{sha}.hsaco"
      if src_elf.is_file():
        if not dst_elf.is_file():
          shutil.move(str(src_elf), str(dst_elf))
        else:
          src_elf.unlink()
    if local_kdir.is_dir():
      try:
        local_kdir.rmdir()
      except OSError:
        pass

  (sub_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
  return manifest


def _capture_jit(
  recorder: Any,
  jit_fn: Any,
  call_fn: Any,
  out_dir: Path,
  name: str,
  device_map: dict[str, str],
  reg: NemoChonkBufferRegistry,
  *,
  input_slot_names: dict[int, tuple[str, str]] | None = None,
  output_slot_names: dict[int, tuple[str, str, bool]] | None = None,
  shared_kernels_dir: Path | None = None,
) -> dict[str, Any]:
  from aot_export import export_linear_to_bundle

  jit_fn.reset()
  for step_i in range(3):
    call_fn(step_i)
  rl = recorder.by_jit.get(id(jit_fn)) or recorder.latest_jit_linear()
  m = export_linear_to_bundle(
    rl.linear,
    out_dir,
    name=name,
    captured_jit=jit_fn.captured,
    device_map=device_map,
    compile_time_s=rl.compile_time_s,
  )
  return _annotate_and_save_manifest(
    out_dir,
    m,
    jit_fn.captured,
    reg,
    input_slot_names=input_slot_names,
    output_slot_names=output_slot_names,
    shared_kernels_dir=shared_kernels_dir,
  )


def run_dry_run(args: argparse.Namespace) -> None:
  """Validate layer schedule, ping-pong slot layout, and graph count without live GPUs or tinygrad."""
  tree_sizes = [int(x.strip()) for x in args.tree_sizes.split(",") if x.strip()]
  layer_specs = parse_layer_pattern_standalone(DEFAULT_HYBRID_PATTERN)
  target_layer_ids = tuple(int(x.strip()) for x in args.target_layer_ids.split(",") if x.strip())
  steps = plan_forward_steps(
    layer_specs,
    target_layer_ids=target_layer_ids,
    fuse_nonmoe_groups=True,
    fuse_nonmoe_next_prep=True,
    fuse_epi_next_prep=args.fuse_epi_next_prep,
  )
  n_nonmoe = sum(1 for s in steps if s["kind"] == "nonmoe_run")
  n_moe = sum(1 for s in steps if s["kind"] == "moe_layer")
  n_standalone_prep = sum(1 for s in steps if s["kind"] == "moe_layer" and s["need_standalone_prep"])
  n_fused_epi = sum(1 for s in steps if s["kind"] == "moe_layer" and s["fuse_epi_next_prep"])
  n_mqa_moe = sum(1 for s in steps if s["kind"] == "moe_layer" and s["mixer_type"] == "sparse_mqa")

  graphs_per_t = (
    1  # embed
    + n_nonmoe * (2 if args.include_sparse else 1)
    + n_standalone_prep
    + n_moe  # a0_dense
    + (n_mqa_moe if args.include_sparse else 0)  # a0_sparse
    + n_moe  # epi
    + n_fused_epi  # epi_next_prep
    + 3  # moe_a1_t1, moe_a1_t2_add, moe_a1_t2_only
    + 3  # head, head_argmax, taps_cat
    + (3 if args.include_verify else 0)  # commit_linear, commit_tree, compact_kv
  )

  print("[aot_export_nemochonk --dry-run] NemoChonk-Nano-95B-A7B AOT Export Plan:")
  print(f"  Total layers:       {len(layer_specs)} (28 ShortcutMoE + 4 Dense + 8 Mixer-only)")
  print(f"  Tap layers / mode:  {list(target_layer_ids)} / {args.tap_mode}")
  print(f"  Forward steps:      {len(steps)} ({n_nonmoe} nonmoe_run + {n_moe} moe_layer)")
  print(f"  Fused epi+prep:     {n_fused_epi}/{n_moe} (standalone prep={n_standalone_prep})")
  print(f"  Tree sizes (T):     {tree_sizes}")
  print(f"  Subgraphs per T:    {graphs_per_t} (total={graphs_per_t * len(tree_sizes)})")
  print(f"  Sparse MQA graphs:  {args.include_sparse} | Verify/Commit graphs: {args.include_verify}")
  if int(getattr(args, "prefill_batch", 0)) > 0:
    pb = int(args.prefill_batch)
    p_graphs = (
      1  # embed
      + n_nonmoe * (2 if args.include_sparse else 1)
      + n_standalone_prep
      + n_moe  # a0_dense
      + (n_mqa_moe if args.include_sparse else 0)  # a0_sparse
      + n_moe  # epi
      + n_fused_epi  # epi_next_prep
      + 4  # moe_t0_grp_set, moe_t0_grp_add, moe_a1_grp_set, moe_a1_grp_add
      + 1  # head_last_argmax
    )
    print(
      f"  Prefill bundle (B): {pb} (max_pairs={args.prefill_max_pairs}, max_tiles={args.prefill_max_tiles}, "
      f"subgraphs={p_graphs}, vars=[toks, n_tiles, nc_sp, nc_kv_len])"
    )
  print("  Step schedule:")
  for i, s in enumerate(steps):
    if s["kind"] == "nonmoe_run":
      print(f"    [{i:2d}] nonmoe_run layers={s['layer_ids']} fused_next_moe={s['fused_next_moe_layer']}")
    else:
      print(
        f"    [{i:2d}] moe_layer L{s['layer_idx']:02d} (ml={s['moe_layer_idx']:02d}, {s['mixer_type']}) "
        f"prep={s['need_standalone_prep']} fuse_epi_next={s['fuse_epi_next_prep']}"
      )
  print("[aot_export_nemochonk --dry-run] OK")


def export_nemochonk_bundle(args: argparse.Namespace) -> dict[str, Any]:
  from tinygrad import Device, Tensor, dtypes
  from aot_export import AOTRecorder
  from nemochonk_model import (
    NemoChonkCache,
    TinyGradThreeTierExpertCache,
    load_nemochonk_exl3_model,
  )

  t_start = time.perf_counter()
  out_dir = Path(args.out_dir).expanduser().resolve()
  out_dir.mkdir(parents=True, exist_ok=True)
  shared_kdir = out_dir / "kernels"
  shared_kdir.mkdir(parents=True, exist_ok=True)

  tree_sizes = [int(x.strip()) for x in args.tree_sizes.split(",") if x.strip()]
  vdev = args.vram_device
  rdev = args.ram_device

  expert_cache = TinyGradThreeTierExpertCache(
    args.experts_bin,
    tier0_experts_bin_path=args.tier0_experts_bin,
    tier0_capacity=args.tier0_cap,
    tier1_capacity=args.tier1_cap,
    bounce_capacity=args.bounce_cap,
    vram_device=vdev,
    ram_device=rdev,
    n_io_threads=8,
    prefer_uring=False,
  )
  target_layer_ids = tuple(int(x.strip()) for x in args.target_layer_ids.split(",") if x.strip())
  assert len(target_layer_ids) == 5, f"--target-layer-ids must have 5 layer indices, got {target_layer_ids}"
  model, spec = load_nemochonk_exl3_model(
    args.model_dir,
    expert_cache,
    vram_device=vdev,
    ram_device=rdev,
    embed_host=True,
    use_hip_kernels=True,
    target_layer_ids=target_layer_ids,
    tap_mode=args.tap_mode,
  )
  model.fuse_epi_next_prep = bool(args.fuse_epi_next_prep)
  model.moe_slot_bound = 16384
  skip_indexer = not bool(args.include_sparse)
  cache = NemoChonkCache(spec.config, max_context=args.max_context, device=vdev, skip_indexer=skip_indexer)
  kmod = model.layers[0].mixer._kmod
  assert kmod is not None, "RDNA3 HIP kernels (`rdna3_nemochonk_kernels.py`) are required for AOT export"

  device_map = {
    "NULL": "AMD:0",
    "NULL:0": "AMD:0",
    "NULL:1": "AMD:1",
    "AMD": "AMD:0",
  }
  spec_k = max(0, int(getattr(args, "spec_prefetch_k", 0)))
  spec_depth = max(1, int(getattr(args, "spec_prefetch_depth", 1))) if spec_k > 0 else 0
  prefill_batch = max(0, int(getattr(args, "prefill_batch", 0)))
  prefill_max_pairs = max(16, int(getattr(args, "prefill_max_pairs", 768)))
  prefill_max_tiles = max(1, int(getattr(args, "prefill_max_tiles", 768)))
  if prefill_batch > 0:
    assert prefill_batch >= 32 and (prefill_batch % 32 == 0), (
      f"--prefill-batch must be 0 or a multiple of 32 >= 32, got {prefill_batch}"
    )
  reg = index_nemochonk_buffers(
    model, spec, cache, expert_cache, tree_sizes, device_map,
    spec_prefetch_k=spec_k, spec_prefetch_depth=spec_depth,
    prefill_batch=prefill_batch, prefill_max_pairs=prefill_max_pairs, prefill_max_tiles=prefill_max_tiles,
  )

  layer_specs = spec.config.layer_specs
  step_plan = plan_forward_steps(
    layer_specs,
    target_layer_ids=model.target_layer_ids,
    tap_after_layer=model.tap_after_layer,
    fuse_nonmoe_groups=model.fuse_nonmoe_groups,
    fuse_nonmoe_next_prep=model.fuse_nonmoe_next_prep,
    fuse_epi_next_prep=args.fuse_epi_next_prep,
  )
  tap_idx_by_layer = {li: k for k, li in enumerate(model.target_layer_ids)}
  same_dev = (Device.canonicalize(rdev) == Device.canonicalize(vdev))

  tree_bundles_json: dict[str, Any] = {}
  stream_dt = dtypes.float32 if spec.config.residual_in_fp32 else dtypes.float16
  S = spec.config.wide_residual_num_streams
  D = spec.config.hidden_size
  lat = spec.config.moe_expert_latent_dim
  top_k = spec.config.moe_num_experts_per_tok

  with AOTRecorder() as rec:
    for T in tree_sizes:
      print(f"\n[aot_export_nemochonk] === Exporting T={T} ===", flush=True)
      t_dir = out_dir / f"t{T}"
      t_dir.mkdir(parents=True, exist_ok=True)
      tree_mode = bool(args.include_verify and T > 1)
      rec_gdp = bool(args.include_verify and T > 1)

      tok_slot = f"tok_buf_t{T}"
      topk_slot = f"topk_out_buf_t{T}"
      t0_slot = f"t0_slot_buf_t{T}"
      t1_slot = f"t1_slot_buf_t{T}"
      t2_slot = f"t2_slot_buf_t{T}"
      zin_a0_slot = f"zin_a0_t{T}"
      w_a0_slot = f"w_a0_t{T}"
      zram_a0_slot = f"zram_a0_t{T}"
      zin_a1_slot = zin_a0_slot if same_dev else f"zin_a1_t{T}"
      w_a1_slot = w_a0_slot if same_dev else f"w_a1_t{T}"
      zram_a1_slot = zram_a0_slot if same_dev else f"zram_a1_t{T}"

      streams_a = f"streams_a_t{T}"
      streams_b = f"streams_b_t{T}"
      streams_mid = f"streams_mid_t{T}"
      u_shared_s = f"u_shared_t{T}"
      z0_s = f"z0_t{T}"

      # Dummy realized tensors on GPU with exact shapes for JIT capture
      dummy_streams = Tensor.zeros(1, T, S, D, dtype=stream_dt, device=vdev).realize()
      dummy_u_shared = Tensor.zeros(1, T, D, dtype=dtypes.float32, device=vdev).realize()
      dummy_z0 = Tensor.zeros(T, lat, dtype=dtypes.float32, device=vdev).realize()
      xchg = model._get_xchg_bufs(T)
      t0_b, t1_b, t2_b = model._get_slot_bufs(T)
      tok_b = model._tok_bufs[T]
      tok_b.write([1] * T)
      t0_b.write([-1] * (T * top_k))
      t1_b.write([-1] * (T * top_k))
      t2_b.write([-1] * (T * top_k))

      # 1. Embed graph
      j_embed = model._get_jit_embed(T)
      _capture_jit(
        rec, j_embed, lambda _i: j_embed(tok_b.tensor),
        t_dir / "embed", f"nemochonk_embed_t{T}", device_map, reg,
        input_slot_names={0: (tok_slot, "tok_buf")},
        output_slot_names={0: (streams_a, "streams", False)},
        shared_kernels_dir=shared_kdir,
      )
      cur_stream = streams_a
      other_stream = lambda c: streams_b if c == streams_a else streams_a

      # 2. Shared AMD:1 MoE Tier-1 / Tier-2 graphs (only 3 graphs for all 28 layers!)
      j_a1_t1 = model._get_jit_moe_a1_t1(T)
      _capture_jit(
        rec, j_a1_t1, lambda _i: j_a1_t1(xchg["zin_a1"].tensor, xchg["w_a1"].tensor, t1_b.tensor),
        t_dir / "moe_a1_t1", f"nemochonk_moe_a1_t1_t{T}", device_map, reg,
        input_slot_names={0: (zin_a1_slot, "zin_a1"), 1: (w_a1_slot, "w_a1"), 2: (t1_slot, "t1_slot_buf")},
        output_slot_names={0: (zram_a1_slot, "zram_a1", True)},
        shared_kernels_dir=shared_kdir,
      )
      j_a1_t2_add = model._get_jit_moe_a1_t2_add(T)
      _capture_jit(
        rec, j_a1_t2_add, lambda _i: j_a1_t2_add(xchg["zin_a1"].tensor, xchg["w_a1"].tensor, t2_b.tensor),
        t_dir / "moe_a1_t2_add", f"nemochonk_moe_a1_t2_add_t{T}", device_map, reg,
        input_slot_names={0: (zin_a1_slot, "zin_a1"), 1: (w_a1_slot, "w_a1"), 2: (t2_slot, "t2_slot_buf")},
        output_slot_names={0: (zram_a1_slot, "zram_a1", True)},
        shared_kernels_dir=shared_kdir,
      )
      j_a1_t2_only = model._get_jit_moe_a1_t2_only(T)
      _capture_jit(
        rec, j_a1_t2_only, lambda _i: j_a1_t2_only(xchg["zin_a1"].tensor, xchg["w_a1"].tensor, t2_b.tensor),
        t_dir / "moe_a1_t2_only", f"nemochonk_moe_a1_t2_only_t{T}", device_map, reg,
        input_slot_names={0: (zin_a1_slot, "zin_a1"), 1: (w_a1_slot, "w_a1"), 2: (t2_slot, "t2_slot_buf")},
        output_slot_names={0: (zram_a1_slot, "zram_a1", True)},
        shared_kernels_dir=shared_kdir,
      )

      # 3. Walk all 40 layers following `step_plan`
      exported_steps: list[dict[str, Any]] = []
      for s_idx, st in enumerate(step_plan):
        if st["kind"] == "nonmoe_run":
          lids = st["layer_ids"]
          run_mods = [model.layers[li] for li in lids]
          nm_li = st["fused_next_moe_layer"]
          nm_mod = model.layers[nm_li] if nm_li is not None else None
          last_li = lids[-1]
          out_stream = f"tap_stream_{tap_idx_by_layer[last_li]}_t{T}" if (model.tap_after_layer and last_li in tap_idx_by_layer) else other_stream(cur_stream)

          tag = f"nonmoe_{lids[0]}_{lids[-1]}"
          j_dense = model._get_jit_nonmoe_run(
            run_mods, cache, T, rec_gdp, False, tree_mode=tree_mode, next_moe_layer=nm_mod,
            spec_k=spec_k if nm_mod is not None else 0,
            spec_depth=spec_depth if nm_mod is not None else 0,
          )
          _capture_jit(
            rec, j_dense,
            lambda i, fn=j_dense: fn(dummy_streams, model._sp_uop.bind(i + 1), model._kl_uop.bind(i + 1 + T)),
            t_dir / f"{tag}_dense", f"nemochonk_{tag}_dense_t{T}", device_map, reg,
            input_slot_names={0: (cur_stream, "streams")},
            output_slot_names={0: (out_stream, "streams", False)},
            shared_kernels_dir=shared_kdir,
          )
          sparse_rel: str | None = None
          if args.include_sparse and st["has_mqa"] and args.max_context > spec.config.dsa_topk:
            j_sp = model._get_jit_nonmoe_run(
              run_mods, cache, T, rec_gdp, True, tree_mode=tree_mode, next_moe_layer=nm_mod,
              spec_k=spec_k if nm_mod is not None else 0,
              spec_depth=spec_depth if nm_mod is not None else 0,
            )
            sp_base = spec.config.dsa_topk + 16
            _capture_jit(
              rec, j_sp,
              lambda i, fn=j_sp: fn(dummy_streams, model._sp_uop.bind(sp_base + i), model._kl_uop.bind(sp_base + i + T)),
              t_dir / f"{tag}_sparse", f"nemochonk_{tag}_sparse_t{T}", device_map, reg,
              input_slot_names={0: (cur_stream, "streams")},
              output_slot_names={0: (out_stream, "streams", False)},
              shared_kernels_dir=shared_kdir,
            )
            sparse_rel = f"t{T}/{tag}_sparse"

          exported_steps.append({
            "kind": "nonmoe_run",
            "layer_ids": lids,
            "fused_next_moe_layer": nm_li,
            "dense_dir": f"t{T}/{tag}_dense",
            "sparse_dir": sparse_rel,
          })
          cur_stream = out_stream
        else:
          li = st["layer_idx"]
          ml = st["moe_layer_idx"]
          lyr = model.layers[li]
          out_stream = f"tap_stream_{tap_idx_by_layer[li]}_t{T}" if (model.tap_after_layer and li in tap_idx_by_layer) else other_stream(cur_stream)

          prep_rel: str | None = None
          if st["need_standalone_prep"]:
            j_prep = model._get_jit_moe_prep(
              lyr, T, spec_depth=(spec_depth if spec_k > 0 else 0), spec_k=max(1, spec_k),
              fixed_spec_slots=(spec_depth if spec_k > 0 else 0),
            )
            _capture_jit(
              rec, j_prep, lambda _i, fn=j_prep: fn(dummy_streams),
              t_dir / f"moe_l{li:02d}_prep", f"nemochonk_moe_l{li:02d}_prep_t{T}", device_map, reg,
              input_slot_names={0: (cur_stream, "streams")},
              shared_kernels_dir=shared_kdir,
            )
            prep_rel = f"t{T}/moe_l{li:02d}_prep"

          j_a0_d = model._get_jit_moe_a0(lyr, cache, T, rec_gdp, False, tree_mode=tree_mode)
          _capture_jit(
            rec, j_a0_d,
            lambda i, fn=j_a0_d: fn(
              dummy_streams, xchg["zin_a0"].tensor, xchg["w_a0"].tensor, t0_b.tensor,
              model._sp_uop.bind(i + 1), model._kl_uop.bind(i + 1 + T),
            ),
            t_dir / f"moe_l{li:02d}_a0_dense", f"nemochonk_moe_l{li:02d}_a0_dense_t{T}", device_map, reg,
            input_slot_names={
              0: (cur_stream, "streams"),
              1: (zin_a0_slot, "zin_a0"),
              2: (w_a0_slot, "w_a0"),
              3: (t0_slot, "t0_slot_buf"),
            },
            output_slot_names={
              0: (streams_mid, "streams_mid", False),
              1: (u_shared_s, "u_shared", False),
              2: (z0_s, "z0", False),
            },
            shared_kernels_dir=shared_kdir,
          )

          a0_sp_rel: str | None = None
          if args.include_sparse and lyr.mixer_type == "sparse_mqa" and args.max_context > spec.config.dsa_topk:
            j_a0_s = model._get_jit_moe_a0(lyr, cache, T, rec_gdp, True, tree_mode=tree_mode)
            sp_base = spec.config.dsa_topk + 16
            _capture_jit(
              rec, j_a0_s,
              lambda i, fn=j_a0_s: fn(
                dummy_streams, xchg["zin_a0"].tensor, xchg["w_a0"].tensor, t0_b.tensor,
                model._sp_uop.bind(sp_base + i), model._kl_uop.bind(sp_base + i + T),
              ),
              t_dir / f"moe_l{li:02d}_a0_sparse", f"nemochonk_moe_l{li:02d}_a0_sparse_t{T}", device_map, reg,
              input_slot_names={
                0: (cur_stream, "streams"),
                1: (zin_a0_slot, "zin_a0"),
                2: (w_a0_slot, "w_a0"),
                3: (t0_slot, "t0_slot_buf"),
              },
              output_slot_names={
                0: (streams_mid, "streams_mid", False),
                1: (u_shared_s, "u_shared", False),
                2: (z0_s, "z0", False),
              },
              shared_kernels_dir=shared_kdir,
            )
            a0_sp_rel = f"t{T}/moe_l{li:02d}_a0_sparse"

          j_epi = model._get_jit_moe_epi(lyr, T, with_ram=True)
          _capture_jit(
            rec, j_epi,
            lambda _i, fn=j_epi: fn(dummy_streams, dummy_u_shared, dummy_z0, xchg["zram_a0"].tensor),
            t_dir / f"moe_l{li:02d}_epi", f"nemochonk_moe_l{li:02d}_epi_t{T}", device_map, reg,
            input_slot_names={
              0: (streams_mid, "streams_mid"),
              1: (u_shared_s, "u_shared"),
              2: (z0_s, "z0"),
              3: (zram_a0_slot, "zram_a0"),
            },
            output_slot_names={0: (out_stream, "streams", False)},
            shared_kernels_dir=shared_kdir,
          )

          epi_np_rel: str | None = None
          if st["fuse_epi_next_prep"] and st["next_moe_layer_idx"] is not None:
            next_lyr = model.layers[st["next_moe_layer_idx"]]
            j_enp = model._get_jit_moe_epi_next_prep(
              lyr, next_lyr, T,
              spec_depth=(spec_depth if spec_k > 0 else 0),
              spec_k=max(1, spec_k),
              fixed_spec_slots=(spec_depth if spec_k > 0 else 0),
            )
            _capture_jit(
              rec, j_enp,
              lambda _i, fn=j_enp: fn(dummy_streams, dummy_u_shared, dummy_z0, xchg["zram_a0"].tensor),
              t_dir / f"moe_l{li:02d}_epi_next_prep", f"nemochonk_moe_l{li:02d}_epi_next_prep_t{T}", device_map, reg,
              input_slot_names={
                0: (streams_mid, "streams_mid"),
                1: (u_shared_s, "u_shared"),
                2: (z0_s, "z0"),
                3: (zram_a0_slot, "zram_a0"),
              },
              output_slot_names={0: (out_stream, "streams", False)},
              shared_kernels_dir=shared_kdir,
            )
            epi_np_rel = f"t{T}/moe_l{li:02d}_epi_next_prep"

          exported_steps.append({
            "kind": "moe_layer",
            "layer_idx": li,
            "moe_layer_idx": ml,
            "mixer_type": lyr.mixer_type,
            "prep_dir": prep_rel,
            "a0_dense_dir": f"t{T}/moe_l{li:02d}_a0_dense",
            "a0_sparse_dir": a0_sp_rel,
            "epi_dir": f"t{T}/moe_l{li:02d}_epi",
            "epi_next_prep_dir": epi_np_rel,
          })
          cur_stream = out_stream

      # 4. Head (logits + greedy argmax) & taps_cat
      logits_slot = f"logits_io_t{T}"
      argmax_slot = f"argmax_io_t{T}"
      taps_slot = f"taps_io_t{T}"

      j_head = model._get_jit_head(T, last_only=False, greedy_argmax=False)
      _capture_jit(
        rec, j_head, lambda _i: j_head(dummy_streams),
        t_dir / "head", f"nemochonk_head_t{T}", device_map, reg,
        input_slot_names={0: (cur_stream, "streams")},
        output_slot_names={0: (logits_slot, "logits_io", True)},
        shared_kernels_dir=shared_kdir,
      )
      j_head_am = model._get_jit_head(T, last_only=False, greedy_argmax=True)
      _capture_jit(
        rec, j_head_am, lambda _i: j_head_am(dummy_streams),
        t_dir / "head_argmax", f"nemochonk_head_argmax_t{T}", device_map, reg,
        input_slot_names={0: (cur_stream, "streams")},
        output_slot_names={0: (argmax_slot, "argmax_io", True)},
        shared_kernels_dir=shared_kdir,
      )
      j_taps = model._get_jit_taps_cat(T)
      dummy_taps = [Tensor.zeros(1, T, S, D, dtype=stream_dt, device=vdev).realize() for _ in range(5)]
      _capture_jit(
        rec, j_taps, lambda _i: j_taps(*dummy_taps),
        t_dir / "taps_cat", f"nemochonk_taps_cat_t{T}", device_map, reg,
        input_slot_names={k: (f"tap_stream_{k}_t{T}", "streams") for k in range(5)},
        output_slot_names={0: (taps_slot, "taps_io", True)},
        shared_kernels_dir=shared_kdir,
      )

      # 5. Optional speculative verify commit / KV compact graphs
      commit_lin_rel = commit_tree_rel = compact_kv_rel = None
      if args.include_verify and T > 1:
        j_cl = cache._get_jit_commit_linear(T, kmod)
        _capture_jit(
          rec, j_cl, lambda i: j_cl(cache._nk_uop.bind(min(i + 1, T))),
          t_dir / "commit_linear", f"nemochonk_commit_linear_t{T}", device_map, reg,
          shared_kernels_dir=shared_kdir,
        )
        commit_lin_rel = f"t{T}/commit_linear"

        j_ct = cache._get_jit_commit_tree(T, kmod)
        _capture_jit(
          rec, j_ct, lambda i: j_ct(cache._nk_uop.bind(min(i + 1, T))),
          t_dir / "commit_tree", f"nemochonk_commit_tree_t{T}", device_map, reg,
          shared_kernels_dir=shared_kdir,
        )
        commit_tree_rel = f"t{T}/commit_tree"

        j_ck = cache._get_jit_compact_kv(kmod)
        _capture_jit(
          rec, j_ck, lambda i: j_ck(cache._sp_compact_uop.bind(i + 1), cache._nk_uop.bind(min(i + 1, T))),
          t_dir / "compact_kv", f"nemochonk_compact_kv_t{T}", device_map, reg,
          shared_kernels_dir=shared_kdir,
        )
        compact_kv_rel = f"t{T}/compact_kv"

      tree_bundles_json[str(T)] = {
        "tree_mode": tree_mode,
        "record_gdp_history": rec_gdp,
        "embed_dir": f"t{T}/embed",
        "steps": exported_steps,
        "moe_a1_t1_dir": f"t{T}/moe_a1_t1",
        "moe_a1_t2_add_dir": f"t{T}/moe_a1_t2_add",
        "moe_a1_t2_only_dir": f"t{T}/moe_a1_t2_only",
        "head_dir": f"t{T}/head",
        "head_argmax_dir": f"t{T}/head_argmax",
        "taps_cat_dir": f"t{T}/taps_cat",
        "commit_linear_dir": commit_lin_rel,
        "commit_tree_dir": commit_tree_rel,
        "compact_kv_dir": compact_kv_rel,
        "tok_slot": tok_slot,
        "topk_out_slot": topk_slot,
        "spec_prefetch_k": spec_k,
        "spec_prefetch_depth": spec_depth,
        "spec_topk_slot": f"spec_topk_buf_t{T}" if spec_k > 0 else None,
        "t0_slots_slot": t0_slot,
        "t1_slots_slot": t1_slot,
        "t2_slots_slot": t2_slot,
        "zin_a0_slot": zin_a0_slot,
        "zin_a1_slot": zin_a1_slot,
        "w_a0_slot": w_a0_slot,
        "w_a1_slot": w_a1_slot,
        "zram_a0_slot": zram_a0_slot,
        "zram_a1_slot": zram_a1_slot,
        "tree_par_slot": f"tree_par_buf_t{T}" if tree_mode else None,
        "tree_mask_slot": f"tree_mask_buf_t{T}" if tree_mode else None,
        "keep_idx_slot": "keep_idx_buf",
        "logits_slot": logits_slot,
        "argmax_slot": argmax_slot,
        "taps_slot": taps_slot,
      }

    # Optional dynamic linear batched prefill bundle (e.g. B=256; 2 ping-pong streams, 0 verify_*, 0 tap_stream_*)
    prefill_bundle_json: dict[str, Any] | None = None
    if prefill_batch > 0:
      B = prefill_batch
      print(
        f"\n[aot_export_nemochonk] === Exporting Prefill Bundle B={B} "
        f"(max_pairs={prefill_max_pairs}, max_tiles={prefill_max_tiles}) ===",
        flush=True,
      )
      p_dir = out_dir / f"prefill_b{B}"
      p_dir.mkdir(parents=True, exist_ok=True)
      p_rel = f"prefill_b{B}"

      p_tok_slot = f"tok_buf_t{B}"
      p_topk_slot = f"topk_out_buf_t{B}"
      p_zin_a0_slot = f"zin_a0_t{B}"
      p_w_a0_slot = f"w_a0_t{B}"
      p_zram_a0_slot = f"zram_a0_t{B}"
      p_zin_a1_slot = p_zin_a0_slot if same_dev else f"zin_a1_t{B}"
      p_zram_a1_slot = p_zram_a0_slot if same_dev else f"zram_a1_t{B}"
      p_streams_a = f"streams_a_t{B}"
      p_streams_b = f"streams_b_t{B}"
      p_u_shared = f"u_shared_t{B}"
      p_z0_slot = f"z0_t{B}"
      p_taps_slot = f"taps_io_t{B}"
      p_argmax_last_slot = f"argmax_last_io_t{B}"

      t0_grp_slots = {
        k: f"grp_t0_{k}_t{B}"
        for k in ("sorted_tok", "sorted_w", "tile_slot", "tile_start", "tile_count", "tok_pair_idx")
      }
      a1_grp_slots = {
        k: f"grp_a1_{k}_t{B}"
        for k in ("sorted_tok", "sorted_w", "tile_slot", "tile_start", "tile_count", "tok_pair_idx")
      }

      dummy_p_streams = Tensor.zeros(1, B, S, D, dtype=stream_dt, device=vdev).realize()
      dummy_p_u_shared = Tensor.zeros(1, B, D, dtype=dtypes.float32, device=vdev).realize()
      p_z0_t = model._get_prefill_z0_buf(B)
      xchg_p = model._get_xchg_bufs(B)
      tok_bp = model._tok_bufs[B]
      tok_bp.write([1] * B)
      t0_gbufs = model._get_prefill_grp_bufs(
        B, vdev, tag="t0", max_pairs=prefill_max_pairs, max_tiles=prefill_max_tiles,
      )
      a1_gbufs = model._get_prefill_grp_bufs(
        B, rdev, tag="a1", max_pairs=prefill_max_pairs, max_tiles=prefill_max_tiles,
      )
      for gb in (t0_gbufs, a1_gbufs):
        gb["sorted_tok"].write([0] * prefill_max_pairs)
        gb["sorted_w"].zero()
        gb["tile_slot"].write([-1] * prefill_max_tiles)
        gb["tile_start"].write([0] * prefill_max_tiles)
        gb["tile_count"].write([1] * prefill_max_tiles)
        gb["tok_pair_idx"].write([-1] * (B * top_k))

      toks_uop = model._get_prefill_toks_uop(B)
      ntiles_uop = model._get_prefill_ntiles_uop(prefill_max_tiles)
      kv_uop_p = model._prefill_kv_len_uop
      tok_samples = [min(B, 32), min(B, 96), min(B, 160)]
      if len(set(tok_samples)) < 3:
        tok_samples = [1, min(B, 2), min(B, 3)]

      # 1. Prefill embed graph -> streams_a_t{B}
      jp_embed = model._get_jit_prefill_embed(B)
      _capture_jit(
        rec, jp_embed, lambda _i: jp_embed(tok_bp.tensor),
        p_dir / "embed", f"nemochonk_prefill_embed_b{B}", device_map, reg,
        input_slot_names={0: (p_tok_slot, "tok_buf")},
        output_slot_names={0: (p_streams_a, "streams", False)},
        shared_kernels_dir=shared_kdir,
      )
      p_cur = p_streams_a
      p_other = lambda c: p_streams_b if c == p_streams_a else p_streams_a

      # 2. Shared grouped MoE graphs (2 on AMD:0 Tier-0, 2 on AMD:1 Tier-1/Tier-2)
      grp_t0_in = {
        0: (p_zin_a0_slot, "zin_a0"),
        1: (t0_grp_slots["sorted_tok"], "grp_sorted_tok"),
        2: (t0_grp_slots["sorted_w"], "grp_sorted_w"),
        3: (t0_grp_slots["tile_slot"], "grp_tile_slot"),
        4: (t0_grp_slots["tile_start"], "grp_tile_start"),
        5: (t0_grp_slots["tile_count"], "grp_tile_count"),
        6: (t0_grp_slots["tok_pair_idx"], "grp_tok_pair_idx"),
      }
      grp_a1_in = {
        0: (p_zin_a1_slot, "zin_a1"),
        1: (a1_grp_slots["sorted_tok"], "grp_sorted_tok"),
        2: (a1_grp_slots["sorted_w"], "grp_sorted_w"),
        3: (a1_grp_slots["tile_slot"], "grp_tile_slot"),
        4: (a1_grp_slots["tile_start"], "grp_tile_start"),
        5: (a1_grp_slots["tile_count"], "grp_tile_count"),
        6: (a1_grp_slots["tok_pair_idx"], "grp_tok_pair_idx"),
      }
      for sub_name, add_flag in (("moe_t0_grp_set", False), ("moe_t0_grp_add", True)):
        jp_t0 = model._get_jit_prefill_moe_t0_grp(
          B, max_pairs=prefill_max_pairs, max_tiles=prefill_max_tiles, add_into=add_flag,
        )
        _capture_jit(
          rec, jp_t0,
          lambda i, fn=jp_t0: fn(
            xchg_p["zin_a0"].tensor,
            t0_gbufs["sorted_tok"].tensor,
            t0_gbufs["sorted_w"].tensor,
            t0_gbufs["tile_slot"].tensor,
            t0_gbufs["tile_start"].tensor,
            t0_gbufs["tile_count"].tensor,
            t0_gbufs["tok_pair_idx"].tensor,
            ntiles_uop.bind(i + 1),
            toks_uop.bind(tok_samples[i]),
          ),
          p_dir / sub_name, f"nemochonk_prefill_{sub_name}_b{B}", device_map, reg,
          input_slot_names=grp_t0_in,
          output_slot_names={0: (p_z0_slot, "z0", False)},
          shared_kernels_dir=shared_kdir,
        )
      for sub_name, fn_builder in (
        ("moe_a1_grp_set", model._get_jit_prefill_moe_a1_grp_set),
        ("moe_a1_grp_add", model._get_jit_prefill_moe_a1_grp_add),
      ):
        jp_a1 = fn_builder(B, max_pairs=prefill_max_pairs, max_tiles=prefill_max_tiles)
        _capture_jit(
          rec, jp_a1,
          lambda i, fn=jp_a1: fn(
            xchg_p["zin_a1"].tensor,
            a1_gbufs["sorted_tok"].tensor,
            a1_gbufs["sorted_w"].tensor,
            a1_gbufs["tile_slot"].tensor,
            a1_gbufs["tile_start"].tensor,
            a1_gbufs["tile_count"].tensor,
            a1_gbufs["tok_pair_idx"].tensor,
            ntiles_uop.bind(i + 1),
            toks_uop.bind(tok_samples[i]),
          ),
          p_dir / sub_name, f"nemochonk_prefill_{sub_name}_b{B}", device_map, reg,
          input_slot_names=grp_a1_in,
          output_slot_names={0: (p_zram_a1_slot, "zram_a1", True)},
          shared_kernels_dir=shared_kdir,
        )

      # 3. Walk all 40 layers using ONLY 2 ping-pong streams_{a,b}_t{B} buffers (inline tap scatter!)
      p_exported_steps: list[dict[str, Any]] = []
      for st in step_plan:
        if st["kind"] == "nonmoe_run":
          lids = st["layer_ids"]
          run_mods = [model.layers[li] for li in lids]
          nm_li = st["fused_next_moe_layer"]
          nm_mod = model.layers[nm_li] if nm_li is not None else None
          p_out = p_other(p_cur)
          tag = f"nonmoe_{lids[0]}_{lids[-1]}"
          jp_dense = model._get_jit_prefill_nonmoe_run(
            run_mods, cache, B, False, next_moe_layer=nm_mod, tap_idx_by_layer=tap_idx_by_layer,
          )
          _capture_jit(
            rec, jp_dense,
            lambda i, fn=jp_dense: fn(
              dummy_p_streams,
              model._sp_uop.bind(i + 1),
              kv_uop_p.bind(min(args.max_context, i + 1 + tok_samples[i])),
              toks_uop.bind(tok_samples[i]),
            ),
            p_dir / f"{tag}_dense", f"nemochonk_prefill_{tag}_dense_b{B}", device_map, reg,
            input_slot_names={0: (p_cur, "streams")},
            output_slot_names={0: (p_out, "streams", False)},
            shared_kernels_dir=shared_kdir,
          )
          p_sparse_rel: str | None = None
          if args.include_sparse and st["has_mqa"] and args.max_context > spec.config.dsa_topk:
            jp_sp = model._get_jit_prefill_nonmoe_run(
              run_mods, cache, B, True, next_moe_layer=nm_mod, tap_idx_by_layer=tap_idx_by_layer,
            )
            sp_base = min(spec.config.dsa_topk + 16, max(1, args.max_context - B))
            _capture_jit(
              rec, jp_sp,
              lambda i, fn=jp_sp: fn(
                dummy_p_streams,
                model._sp_uop.bind(sp_base + i),
                kv_uop_p.bind(min(args.max_context, sp_base + i + tok_samples[i])),
                toks_uop.bind(tok_samples[i]),
              ),
              p_dir / f"{tag}_sparse", f"nemochonk_prefill_{tag}_sparse_b{B}", device_map, reg,
              input_slot_names={0: (p_cur, "streams")},
              output_slot_names={0: (p_out, "streams", False)},
              shared_kernels_dir=shared_kdir,
            )
            p_sparse_rel = f"{p_rel}/{tag}_sparse"

          p_exported_steps.append({
            "kind": "nonmoe_run",
            "layer_ids": lids,
            "fused_next_moe_layer": nm_li,
            "dense_dir": f"{p_rel}/{tag}_dense",
            "sparse_dir": p_sparse_rel,
          })
          p_cur = p_out
        else:
          li = st["layer_idx"]
          ml = st["moe_layer_idx"]
          lyr = model.layers[li]
          p_mid = p_other(p_cur)
          tap_k = tap_idx_by_layer.get(li) if model.tap_after_layer else None

          p_prep_rel: str | None = None
          if st["need_standalone_prep"]:
            jp_prep = model._get_jit_prefill_moe_prep(lyr, B)
            _capture_jit(
              rec, jp_prep,
              lambda i, fn=jp_prep: fn(dummy_p_streams, toks_uop.bind(tok_samples[i])),
              p_dir / f"moe_l{li:02d}_prep", f"nemochonk_prefill_moe_l{li:02d}_prep_b{B}", device_map, reg,
              input_slot_names={0: (p_cur, "streams")},
              shared_kernels_dir=shared_kdir,
            )
            p_prep_rel = f"{p_rel}/moe_l{li:02d}_prep"

          jp_a0_d = model._get_jit_prefill_moe_a0(lyr, cache, B, False)
          _capture_jit(
            rec, jp_a0_d,
            lambda i, fn=jp_a0_d: fn(
              dummy_p_streams,
              model._sp_uop.bind(i + 1),
              kv_uop_p.bind(min(args.max_context, i + 1 + tok_samples[i])),
              toks_uop.bind(tok_samples[i]),
            ),
            p_dir / f"moe_l{li:02d}_a0_dense", f"nemochonk_prefill_moe_l{li:02d}_a0_dense_b{B}", device_map, reg,
            input_slot_names={0: (p_cur, "streams")},
            output_slot_names={
              0: (p_mid, "streams", False),
              1: (p_u_shared, "u_shared", False),
            },
            shared_kernels_dir=shared_kdir,
          )

          p_a0_sp_rel: str | None = None
          if args.include_sparse and lyr.mixer_type == "sparse_mqa" and args.max_context > spec.config.dsa_topk:
            jp_a0_s = model._get_jit_prefill_moe_a0(lyr, cache, B, True)
            sp_base = min(spec.config.dsa_topk + 16, max(1, args.max_context - B))
            _capture_jit(
              rec, jp_a0_s,
              lambda i, fn=jp_a0_s: fn(
                dummy_p_streams,
                model._sp_uop.bind(sp_base + i),
                kv_uop_p.bind(min(args.max_context, sp_base + i + tok_samples[i])),
                toks_uop.bind(tok_samples[i]),
              ),
              p_dir / f"moe_l{li:02d}_a0_sparse", f"nemochonk_prefill_moe_l{li:02d}_a0_sparse_b{B}", device_map, reg,
              input_slot_names={0: (p_cur, "streams")},
              output_slot_names={
                0: (p_mid, "streams", False),
                1: (p_u_shared, "u_shared", False),
              },
              shared_kernels_dir=shared_kdir,
            )
            p_a0_sp_rel = f"{p_rel}/moe_l{li:02d}_a0_sparse"

          jp_epi = model._get_jit_prefill_moe_epi(lyr, B, next_layer=None, tap_idx=tap_k)
          _capture_jit(
            rec, jp_epi,
            lambda i, fn=jp_epi: fn(
              dummy_p_streams, dummy_p_u_shared, p_z0_t, xchg_p["zram_a0"].tensor, toks_uop.bind(tok_samples[i]),
            ),
            p_dir / f"moe_l{li:02d}_epi", f"nemochonk_prefill_moe_l{li:02d}_epi_b{B}", device_map, reg,
            input_slot_names={
              0: (p_mid, "streams"),
              1: (p_u_shared, "u_shared"),
              2: (p_z0_slot, "z0"),
              3: (p_zram_a0_slot, "zram_a0"),
            },
            output_slot_names={0: (p_cur, "streams", False)},
            shared_kernels_dir=shared_kdir,
          )

          p_epi_np_rel: str | None = None
          if st["fuse_epi_next_prep"] and st["next_moe_layer_idx"] is not None:
            next_lyr = model.layers[st["next_moe_layer_idx"]]
            jp_enp = model._get_jit_prefill_moe_epi(lyr, B, next_layer=next_lyr, tap_idx=tap_k)
            _capture_jit(
              rec, jp_enp,
              lambda i, fn=jp_enp: fn(
                dummy_p_streams, dummy_p_u_shared, p_z0_t, xchg_p["zram_a0"].tensor, toks_uop.bind(tok_samples[i]),
              ),
              p_dir / f"moe_l{li:02d}_epi_next_prep", f"nemochonk_prefill_moe_l{li:02d}_epi_next_prep_b{B}", device_map, reg,
              input_slot_names={
                0: (p_mid, "streams"),
                1: (p_u_shared, "u_shared"),
                2: (p_z0_slot, "z0"),
                3: (p_zram_a0_slot, "zram_a0"),
              },
              output_slot_names={0: (p_cur, "streams", False)},
              shared_kernels_dir=shared_kdir,
            )
            p_epi_np_rel = f"{p_rel}/moe_l{li:02d}_epi_next_prep"

          p_exported_steps.append({
            "kind": "moe_layer",
            "layer_idx": li,
            "moe_layer_idx": ml,
            "mixer_type": lyr.mixer_type,
            "tap_idx": tap_k,
            "prep_dir": p_prep_rel,
            "a0_dense_dir": f"{p_rel}/moe_l{li:02d}_a0_dense",
            "a0_sparse_dir": p_a0_sp_rel,
            "epi_dir": f"{p_rel}/moe_l{li:02d}_epi",
            "epi_next_prep_dir": p_epi_np_rel,
          })
          # Note: moe_epi wrote back into p_cur, so p_cur stays unchanged across MoE layers!

      # 4. 1-token last-position head_argmax (reads row `toks - 1` -> lm_head(nt=True) -> argmax)
      jp_head_last = model._get_jit_prefill_head_last_argmax(B)
      _capture_jit(
        rec, jp_head_last,
        lambda i, fn=jp_head_last: fn(dummy_p_streams, toks_uop.bind(tok_samples[i])),
        p_dir / "head_last_argmax", f"nemochonk_prefill_head_last_argmax_b{B}", device_map, reg,
        input_slot_names={0: (p_cur, "streams")},
        output_slot_names={0: (p_argmax_last_slot, "argmax_io", True)},
        shared_kernels_dir=shared_kdir,
      )

      prefill_bundle_json = {
        "batch_size": B,
        "max_pairs": prefill_max_pairs,
        "max_tiles": prefill_max_tiles,
        "dynamic_vars": ["toks", "n_tiles", "nc_sp", "nc_kv_len"],
        "embed_dir": f"{p_rel}/embed",
        "steps": p_exported_steps,
        "moe_t0_grp_set_dir": f"{p_rel}/moe_t0_grp_set",
        "moe_t0_grp_add_dir": f"{p_rel}/moe_t0_grp_add",
        "moe_a1_grp_set_dir": f"{p_rel}/moe_a1_grp_set",
        "moe_a1_grp_add_dir": f"{p_rel}/moe_a1_grp_add",
        "head_last_argmax_dir": f"{p_rel}/head_last_argmax",
        "tok_slot": p_tok_slot,
        "topk_out_slot": p_topk_slot,
        "zin_a0_slot": p_zin_a0_slot,
        "zin_a1_slot": p_zin_a1_slot,
        "w_a0_slot": p_w_a0_slot,
        "z0_slot": p_z0_slot,
        "zram_a0_slot": p_zram_a0_slot,
        "zram_a1_slot": p_zram_a1_slot,
        "streams_a_slot": p_streams_a,
        "streams_b_slot": p_streams_b,
        "u_shared_slot": p_u_shared,
        "taps_slot": p_taps_slot,
        "argmax_last_slot": p_argmax_last_slot,
        "t0_grp_slots": t0_grp_slots,
        "a1_grp_slots": a1_grp_slots,
      }

  engine_json: dict[str, Any] = {
    "format_version": 1,
    "name": "nemochonk_nano_95b_a7b_aot",
    "hidden_size": spec.config.hidden_size,
    "n_layers": spec.config.num_hidden_layers,
    "n_moe_layers": spec.config.num_moe_layers,
    "n_experts": spec.config.moe_num_experts,
    "top_k": spec.config.moe_num_experts_per_tok,
    "latent_dim": spec.config.moe_expert_latent_dim,
    "vocab_size": spec.config.vocab_size,
    "max_context": args.max_context,
    "dsa_topk": spec.config.dsa_topk,
    "skip_indexer": skip_indexer,
    "target_layer_ids": list(model.target_layer_ids),
    "tap_mode": str(model.tap_mode),
    "tier0_k_bits": int(expert_cache.tier0_k_bits),
    "host_k_bits": int(expert_cache.host_k_bits),
    "tier0_capacity": int(expert_cache.tier0_capacity),
    "tier1_capacity": int(expert_cache.tier1_capacity),
    "bounce_capacity": int(expert_cache.bounce_capacity),
    "vram_device": reg._norm_dev(vdev),
    "ram_device": reg._norm_dev(rdev),
    "model_dir": str(Path(args.model_dir).expanduser().resolve()),
    "shared_slots": list(reg.shared_slot_specs.values()),
    "tree_bundles": tree_bundles_json,
  }
  if prefill_bundle_json is not None:
    engine_json["prefill_bundle"] = prefill_bundle_json
  (out_dir / "engine.json").write_text(json.dumps(engine_json, indent=2), encoding="utf-8")

  dt = time.perf_counter() - t_start
  n_hsaco = len(list(shared_kdir.glob("*.hsaco")))
  print(
    f"\n[aot_export_nemochonk] Exported NemoChonk AOT bundle to {out_dir} "
    f"(T={tree_sizes}, unique .hsaco={n_hsaco}, shared_slots={len(reg.shared_slot_specs)}) in {dt:.1f}s",
    flush=True,
  )
  return engine_json


def main() -> None:
  ap = argparse.ArgumentParser(description="NemoChonk-Nano-95B-A7B TinyGrad -> Rust KFD AOT Exporter")
  ap.add_argument("--model-dir", type=str, default="", help="Path to EXL3 safetensors model directory")
  ap.add_argument("--experts-bin", type=str, default="", help="Path to packed host experts.bin")
  ap.add_argument("--tier0-experts-bin", type=str, default=None, help="Optional separate Tier-0 VRAM experts.bin")
  ap.add_argument("--out-dir", type=str, default="/tmp/nemochonk-aot-bundle", help="Output AOT bundle directory")
  ap.add_argument("--tree-sizes", type=str, default="1,2,4,6,8", help="Comma-separated T sizes to capture")
  ap.add_argument("--max-context", type=int, default=4096, help="KV cache max_context")
  ap.add_argument("--tier0-cap", type=int, default=1500, help="Tier-0 VRAM expert slot capacity")
  ap.add_argument("--tier1-cap", type=int, default=4800, help="Tier-1 DDR5 expert slot capacity")
  ap.add_argument("--bounce-cap", type=int, default=128, help="Tier-2 NVMe bounce slot capacity")
  ap.add_argument("--vram-device", type=str, default="AMD:0", help="Primary VRAM GPU device")
  ap.add_argument("--ram-device", type=str, default="AMD:1", help="Secondary host-RAM GPU device")
  ap.add_argument("--fuse-epi-next-prep", dest="fuse_epi_next_prep", action="store_true", default=False)
  ap.add_argument("--no-fuse-epi-next-prep", dest="fuse_epi_next_prep", action="store_false")
  ap.add_argument("--include-sparse", action="store_true", default=False, help="Also export is_sparse=True MQA graphs")
  ap.add_argument("--include-verify", action="store_true", default=True, help="Export verify/tree/commit/compact graphs")
  ap.add_argument("--no-include-verify", dest="include_verify", action="store_false")
  ap.add_argument("--spec-prefetch-k", type=int, default=6, help="L+1..D Wave32 speculative router top-k (0 to disable)")
  ap.add_argument("--spec-prefetch-depth", type=int, default=3, help="Multi-depth speculative router lookahead (1=L+1, 2=L+1..2, 3=L+1..3)")
  ap.add_argument("--prefill-batch", type=int, default=0, help="Export optional dynamic linear batched prefill bundle (e.g. 256; 0 to disable)")
  ap.add_argument("--prefill-max-pairs", type=int, default=768, help="Max pairs per grouped MoE prefill chunk (default 768)")
  ap.add_argument("--prefill-max-tiles", type=int, default=768, help="Max tiles per grouped MoE prefill chunk (default 768)")
  ap.add_argument("--target-layer-ids", type=str, default="0,10,19,29,39", help="Comma-separated 5 tap layer indices (TensorFold/sh0wie DFlash2: 0,10,19,29,39)")
  ap.add_argument("--tap-mode", type=str, default="block_readout", choices=["block_readout", "stream_mean", "final_readout", "stream0"], help="Wide-residual tap reduction mode (TensorFold/sh0wie DFlash2: block_readout)")
  ap.add_argument("--dry-run", action="store_true", help="Validate export plan locally without GPU/tinygrad")
  ap.add_argument("--syntax-check", action="store_true", help="Alias for --dry-run")
  args = ap.parse_args()

  if args.dry_run or args.syntax_check:
    run_dry_run(args)
    return

  if not args.model_dir or not args.experts_bin:
    ap.error("--model-dir and --experts-bin are required (or pass --dry-run)")

  export_nemochonk_bundle(args)


if __name__ == "__main__":
  main()
