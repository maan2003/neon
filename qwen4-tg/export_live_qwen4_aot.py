#!/usr/bin/env python3
"""Live Qwen4-35B-A3B Engine AOT Exporter (`Qwen4Engine` -> Zero-Python `qwen4-rs` Bundle).

Captures the REAL 40-layer Qwen4-35B-A3B TinyJit graphs directly from a live `Qwen4Engine`:
  - `prefill/` (`prefill_step`)
  - `draft/`   (`draft_all_greedy(K=2)`)
  - `verify/`  (`verify_step(T=3)`)

Matches EVERY persistent GPU buffer by Python `Buffer` / `UOp` identity to:
  1. `gguf_binding`: exact GGUF tensor name + `byte_offset` + `nbytes` + `ggml_type` + `realize_fp16`
     - Handles ALL raw quant tensors (`IQ3_XXS`/`IQ3_S`/`IQ4_NL`/`IQ4_XS`/`Q4_K`/`Q6_K`/`Q8_0`),
     - Handles ALL 80 zero-padded `_PaddedOutLinear` (`hc_*_down_inject`, 260->272 rows: `nbytes` = exact
       disk bytes, `size_bytes` = padded VRAM bytes; `qwen4-rs` `pread`s `nbytes` and zero-fills the tail!),
     - Handles ALL realized FP16 dense linears (`realize_fp16=True`, converted on-the-fly by `qwen4-rs`!),
     - Handles ALL dict-wrapped weights (`ffn_gate_inp_shexp["weight"]`, `hc.base/scale`, `ssm_dt`, `ssm_conv1d`, `ple.conv1d`),
     - Handles `blk.40` MTP head (`nextn.*`, `hc_head.*`, `blk.40.*`, `ffn_*_exps.weight`).
  2. `runtime_slot`: shared persistent GPU buffers across `prefill`/`draft`/`verify`:
     - `moe_vram_bank_{0,1,2}`, `moe_ram_bank_{0,1,2}` (`AMD:1` `USERPTR`)
     - `moe_slot_map_vram`, `moe_slot_map_ram`, `moe_slot_map_ram_rdev_*`, `moe_route_log`, `moe_prefill_log`
     - `kv_state_{layer}`, `gdn_state_conv_{layer}`, `gdn_state_ssm_{layer}`, `cache_kp_{layer}`, `cache_kg_{layer}`
     - `ple_conv_state_{layer}`, `ple_input_{layer}`, `gdn_rb_*_{layer}`, `ple_rb_win_{layer}`
     - `io_tokens`, `io_draft_tokens`, `io_verify_tokens`, `io_hidden`, `io_tok_mtp_*`
  3. `init_data/buf_<id>.bin`: small precomputed constants (`freqs_cis`, `_iq_lut` tables <= 16 MiB).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.llm.gguf import ggml_data_to_tensor, gguf_parse
from tinygrad.uop.ops import Ops

from aot_export import AOTRecorder, export_linear_to_bundle


# ---------------------------------------------------------------------------
# 0. Safe UOp/Buffer & Zero-MMAP GGUF Header Helpers
# ---------------------------------------------------------------------------

def _safe_uop_buffer(u: UOp | None) -> Any | None:
  """Safely extract the underlying TinyGrad `Buffer` ONLY when `u.base.op is Ops.BUFFER`.
  Never triggers `AssertionError: must be a realized BUFFER` on `Ops.ALLOC` or lazy views."""
  if u is None:
    return None
  ub = u.base
  if ub.op is Ops.BUFFER:
    try:
      return ub.buffer
    except (AssertionError, AttributeError):
      return None
  return None


def _find_backing_buffer_uop(u: UOp | None, expected_nbytes: int | None = None) -> UOp | None:
  """Unwrap movement / BITCAST / lazy CAST / ggml_data_to_tensor to find the underlying realized Ops.BUFFER."""
  if u is None:
    return None
  ub = u.base
  if ub.op is Ops.BUFFER:
    return ub
  bufs = [x for x in u.toposort() if x.op is Ops.BUFFER]
  if not bufs:
    return None
  if len(bufs) == 1:
    return bufs[0]
  if expected_nbytes is not None:
    for b in bufs:
      if int(b.max_numel()) * int(b.dtype.itemsize) == expected_nbytes:
        return b
  return max(bufs, key=lambda b: int(b.max_numel()) * int(b.dtype.itemsize))


def _parse_gguf_entries(gguf_path: str | Path) -> dict[str, tuple[int, tuple[int, ...], int]]:
  """Return `{tensor_name: (disk_nbytes, shape, ggml_type)}` with zero mmap when possible."""
  try:
    import direct_loader_helper as _dlh
    _, raw_entries = _dlh.parse_gguf_header_nommap(gguf_path)
    return {k: (int(v[2]), tuple(int(d) for d in v[3]), int(v[4])) for k, v in raw_entries.items()}
  except Exception:
    _, entries = gguf_parse(str(gguf_path))
    return {k: (int(v[0].nbytes()), tuple(int(d) for d in v[1]), int(v[2])) for k, v in entries.items()}


def _gguf_to_model_key(k: str) -> str:
  """Exact forward key remap matching `Transformer.from_gguf` (`model.py:1570-1589`) for `qwen4exp`."""
  k = re.sub(r"(hc_attn|hc_ffn|output_hc|\.ple)_", r"\1.", k)
  k = k.replace(".engram_", ".ple.")
  k = k.replace(".indexer_compressor_", ".indexer.compressor_")
  k = k.replace(".indexer.q_proj", ".indexer.attn_q_b").replace(".indexer.k_proj", ".indexer.attn_k")
  return k


def _gguf_to_mtp_key(k: str, prefix: str = "blk.40.") -> str:
  """Exact forward key remap matching `Qwen4MTPHead._remap_key` (`mtp_qwen4.py:1078-1087`)."""
  sub = k[len(prefix):]
  if sub.startswith("nextn."):
    remapped = sub[len("nextn."):]
    if remapped.startswith("hc_head_"):
      remapped = "hc_head." + remapped[len("hc_head_"):]
    return remapped
  remapped = re.sub(r"^(hc_attn|hc_ffn)_", r"\1.", sub)
  remapped = remapped.replace("indexer.q_proj", "indexer.attn_q_b").replace("indexer.k_proj", "indexer.attn_k")
  return "block." + remapped


# ---------------------------------------------------------------------------
# 1. Buffer Identity Registry (maps Python Buffer/UOp -> gguf_binding | runtime_slot)
# ---------------------------------------------------------------------------

class LiveBufferRegistry:
  """Tracks persistent `Buffer` / `UOp` identities from a `Qwen4Engine` (or synthetic model)."""

  def __init__(self) -> None:
    self.gguf_by_buf: dict[int, dict[str, Any]] = {}
    self.gguf_by_uop: dict[UOp, dict[str, Any]] = {}
    self.slot_by_buf: dict[int, dict[str, Any]] = {}
    self.slot_by_uop: dict[UOp, dict[str, Any]] = {}
    self.file_by_buf: dict[int, dict[str, Any]] = {}
    self.file_by_uop: dict[UOp, dict[str, Any]] = {}
    self.st_by_buf: dict[int, dict[str, Any]] = {}
    self.st_by_uop: dict[UOp, dict[str, Any]] = {}
    self.shared_slot_specs: dict[str, dict[str, Any]] = {}

  @staticmethod
  def _extract_buf_and_uop(obj: Any) -> tuple[Any | None, UOp | None]:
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

  def register_gguf(
    self,
    obj: Any,
    tensor_name: str,
    nbytes: int,
    ggml_type: int,
    *,
    byte_offset: int = 0,
    realize_fp16: bool = False,
  ) -> bool:
    buf, uop = self._extract_buf_and_uop(obj)
    if buf is None and (uop is None or uop.op is not Ops.BUFFER):
      return False
    meta = {
      "tensor": tensor_name,
      "byte_offset": int(byte_offset),
      "nbytes": int(nbytes),
      "ggml_type": int(ggml_type),
      "realize_fp16": bool(realize_fp16),
    }
    if buf is not None:
      self.gguf_by_buf[id(buf)] = meta
    if uop is not None:
      self.gguf_by_uop[uop] = meta
    return True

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
    shared: bool = True,
  ) -> None:
    buf, uop = self._extract_buf_and_uop(obj)
    if buf is None and uop is None:
      return
    slot_meta: dict[str, Any] = {"kind": kind, "name": name, "shared": bool(shared)}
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
    dev_s = str(device)
    if dev_s.startswith("NULL"):
      dev_norm = "AMD:0"
    elif dev_s == "CPU":
      dev_norm = "AMD:0"
      host = True
      uncached = True
      cpu_access = True
    else:
      dev_norm = Device.canonicalize(dev_s)
    self.shared_slot_specs[name] = {
      "name": name,
      "kind": kind,
      "device": dev_norm,
      "size_bytes": int(size_bytes),
      "host": bool(host),
      "uncached": bool(uncached),
      "cpu_access": bool(cpu_access),
    }

  def register_file_binding(
    self,
    obj: Any,
    path: str,
    offset: int,
    nbytes: int,
    name: str,
  ) -> None:
    buf, uop = self._extract_buf_and_uop(obj)
    meta = {"name": name, "path": str(path), "offset": int(offset), "nbytes": int(nbytes)}
    if buf is not None:
      self.file_by_buf[id(buf)] = meta
    if uop is not None:
      self.file_by_uop[uop] = meta

  def lookup_uop(self, u: UOp) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    ub = u.base
    b = _safe_uop_buffer(ub)
    gb = self.gguf_by_uop.get(ub) or (self.gguf_by_buf.get(id(b)) if b is not None else None)
    rs = self.slot_by_uop.get(ub) or (self.slot_by_buf.get(id(b)) if b is not None else None)
    return gb, rs

  def register_safetensors(
    self,
    obj: Any,
    tensors: list[str],
    nbytes: int,
    transform: str = "none",
    *,
    byte_offset: int = 0,
    **extra: Any,
  ) -> bool:
    buf, uop = self._extract_buf_and_uop(obj)
    if buf is None and (uop is None or uop.op is not Ops.BUFFER):
      return False
    meta: dict[str, Any] = {
      "tensors": list(tensors),
      "byte_offset": int(byte_offset),
      "nbytes": int(nbytes),
      "transform": str(transform),
    }
    meta.update(extra)
    if buf is not None:
      self.st_by_buf[id(buf)] = meta
    if uop is not None:
      self.st_by_uop[uop] = meta
    return True

  def lookup_file_binding(self, u: UOp) -> dict[str, Any] | None:
    ub = u.base
    b = _safe_uop_buffer(ub)
    return self.file_by_uop.get(ub) or (self.file_by_buf.get(id(b)) if b is not None else None)

  def lookup_safetensors(self, u: UOp) -> dict[str, Any] | None:
    ub = u.base
    b = _safe_uop_buffer(ub)
    return self.st_by_uop.get(ub) or (self.st_by_buf.get(id(b)) if b is not None else None)


def index_qwen4_engine_buffers(
  engine: Any,
  gguf_entries: dict[str, tuple[int, tuple[int, ...], int]],
  runner: Any | None = None,
  out_dir: Path | None = None,
) -> LiveBufferRegistry:
  """Walk a live `Qwen4Engine` (`model`, `mtp_head`, `moe_cache`, `runner`) and register every
  persistent GPU buffer to either `gguf_binding` (incl. `realize_fp16` & padded `_PaddedOutLinear`)
  or `runtime_slot`."""
  reg = LiveBufferRegistry()

  # 1. ExclusiveMoECache VRAM + RAM banks + coherent per-layer view control buffers
  # NOTE: Qwen4Engine stores it on `engine.cache` (fallback `engine.moe_cache`).
  mc = getattr(engine, "cache", None)
  if mc is None:
    mc = getattr(engine, "moe_cache", None)
  moe_banks_meta: list[dict[str, Any]] = []
  if mc is not None:
    proj_index = {"gate": 0, "up": 1, "down": 2, "gate_up": 0}
    for g_idx, bank in enumerate(getattr(mc, "banks", [])):
      multi = len(mc.banks) > 1
      projs_meta: list[dict[str, Any]] = []
      for pname, proj in bank.vram_projs.items():
        pi = proj_index.get(pname, 0)
        sname = f"moe_vram_bank_{g_idx}_{pi}" if multi else f"moe_vram_bank_{pi}"
        vdev = str(proj.buf.device) if getattr(proj, "buf", None) is not None else str(bank.vram_device)
        reg.register_slot(proj.buf, sname, "moe_vram_bank", vdev, proj.raw_bytes, host=False, uncached=False, cpu_access=True)
        if getattr(proj, "tensor", None) is not None:
          reg.register_slot(proj.tensor, sname, "moe_vram_bank", vdev, proj.raw_bytes, host=False, uncached=False, cpu_access=True)
      for pname, proj in bank.ram_projs.items():
        pi = proj_index.get(pname, 0)
        sname = f"moe_ram_bank_{g_idx}_{pi}" if multi else f"moe_ram_bank_{pi}"
        rdev = str(proj.buf.device) if getattr(proj, "buf", None) is not None else str(bank.ram_device)
        reg.register_slot(proj.buf, sname, "moe_ram_bank", rdev, proj.raw_bytes, host=True, uncached=False, cpu_access=True)
        if getattr(proj, "tensor", None) is not None:
          reg.register_slot(proj.tensor, sname, "moe_ram_bank", rdev, proj.raw_bytes, host=True, uncached=False, cpu_access=True)
        v_sname = f"moe_vram_bank_{g_idx}_{pi}" if multi else f"moe_vram_bank_{pi}"
        p_entry: dict[str, Any] = {
          "idx": pi,
          "name": pname,
          "ggml_type": int(proj.ggml_type),
          "expert_bytes": int(proj.expert_bytes),
          "vram_slot": v_sname,
          "ram_slot": sname,
        }
        if int(proj.ggml_type) >= 1000:
          p_entry["source_format"] = "exl3_packed_proj"
          p_entry["exl3_k"] = (int(proj.ggml_type) - 1000) / 2.0
          p_entry["hf_proj"] = f"{pname}_proj"
        projs_meta.append(p_entry)
      projs_meta.sort(key=lambda x: x["idx"])
      vdev_norm = "AMD:0" if str(bank.vram_device).startswith("NULL") else Device.canonicalize(str(bank.vram_device))
      rdev_norm = "AMD:0" if str(bank.ram_device).startswith("NULL") else Device.canonicalize(str(bank.ram_device))
      bank_entry: dict[str, Any] = {
        "group_id": int(bank.group_id),
        "layer_ids": [int(l) for l in bank.layer_ids],
        "n_vram_slots": int(bank.n_vram_slots),
        "n_ram_slots": int(bank.n_ram_slots),
        "n_spare_ram_slots": int(getattr(bank, "n_spare_ram_slots", 0)),
        "vram_device": vdev_norm,
        "ram_device": rdev_norm,
        "projs": projs_meta,
      }
      if projs_meta and projs_meta[0].get("source_format") == "exl3_packed_proj":
        bank_entry["source_format"] = "exl3_packed_proj"
        bank_entry["exl3_k"] = projs_meta[0]["exl3_k"]
        bank_entry["expert_bytes"] = projs_meta[0]["expert_bytes"]
      moe_banks_meta.append(bank_entry)

    # Register top-level coherent control buffers
    for attr, sname, skind in [
      ("slot_map_vram_buf", "moe_slot_map_vram", "moe_slot_map_vram"),
      ("slot_map_ram_buf", "moe_slot_map_ram", "moe_slot_map_ram"),
      ("route_log_buf", "moe_route_log", "moe_route_log"),
      ("prefill_log_buf", "moe_prefill_log", "moe_prefill_log"),
    ]:
      obj = getattr(mc, attr, None)
      if obj is not None:
        reg.register_slot(obj, sname, skind, str(obj.device), int(obj.nbytes), host=True, uncached=True, cpu_access=True)

    for dev_k, buf in getattr(mc, "_slot_map_ram_rdev_bufs", {}).items():
      reg.register_slot(
        buf, f"moe_slot_map_ram_rdev_{dev_k.replace(':', '_')}", "moe_slot_map_ram",
        str(buf.device), int(buf.nbytes), host=True, uncached=True, cpu_access=True,
      )

    # Register ALL per-layer Buffer.view objects (ExclusiveCachedLayer holds unique view Buffers!)
    for cl in getattr(mc, "layers", []):
      li = int(cl.layer_id)
      for attr, sname, skind in [
        ("slot_map_vram_buf", f"moe_slot_map_vram_{li}", "moe_slot_map_vram"),
        ("slot_map_vram_tensor", f"moe_slot_map_vram_{li}", "moe_slot_map_vram"),
        ("slot_map_ram_buf", f"moe_slot_map_ram_{li}", "moe_slot_map_ram"),
        ("slot_map_ram_tensor", f"moe_slot_map_ram_{li}", "moe_slot_map_ram"),
        ("slot_map_ram_rdev_buf", f"moe_slot_map_ram_rdev_{li}", "moe_slot_map_ram"),
        ("slot_map_ram_rdev_tensor", f"moe_slot_map_ram_rdev_{li}", "moe_slot_map_ram"),
        ("route_log_buf", f"moe_route_log_{li}", "moe_route_log"),
        ("route_log_tensor", f"moe_route_log_{li}", "moe_route_log"),
        ("prefill_log_buf", f"moe_prefill_log_{li}", "moe_prefill_log"),
        ("prefill_log_tensor", f"moe_prefill_log_{li}", "moe_prefill_log"),
      ]:
        obj = getattr(cl, attr, None)
        if obj is not None:
          nb = int(obj.nbytes()) if isinstance(obj, Tensor) else int(obj.nbytes)
          reg.register_slot(obj, sname, skind, str(obj.device), nb, host=True, uncached=True, cpu_access=True, layer=li)

  reg.moe_banks_meta = moe_banks_meta

  # 2. Transformer + blk.40 stateful caches (exact model.py attribute names!)
  def _register_block_states(blk: Any, layer_idx: int) -> None:
    kv_host_flag = bool(getattr(blk, "_kv_host_pinned", False))
    for attr, sname, skind in [
      ("cache_kv", f"kv_state_{layer_idx}", "kv_state"),
      ("conv_state", f"gdn_state_conv_{layer_idx}", "gdn_state"),
      ("cache_conv", f"gdn_state_conv_{layer_idx}", "gdn_state"),
      ("recurrent_state", f"gdn_state_ssm_{layer_idx}", "gdn_state"),
      ("cache_ssm", f"gdn_state_ssm_{layer_idx}", "gdn_state"),
    ]:
      t = getattr(blk, attr, None)
      if isinstance(t, Tensor) and _safe_uop_buffer(t.uop) is not None:
        is_kv_host = kv_host_flag if skind == "kv_state" else False
        reg.register_slot(t, sname, skind, str(t.device), int(t.nbytes()), host=is_kv_host, layer=layer_idx)

    idx_mod = getattr(blk, "indexer", None)
    if idx_mod is not None:
      idx_kv_host = bool(getattr(idx_mod, "_kv_host_pinned", kv_host_flag))
      kp_vram_flag = bool(getattr(idx_mod, "_kp_vram", getattr(blk, "_kp_vram", False)))
      for attr, prefix in (("cache_kp", "cache_kp"), ("cache_kg", "cache_kg")):
        t = getattr(idx_mod, attr, None)
        if isinstance(t, Tensor) and _safe_uop_buffer(t.uop) is not None:
          is_h = (prefix == "cache_kg") or (idx_kv_host and not (prefix == "cache_kp" and kp_vram_flag))
          reg.register_slot(t, f"{prefix}_{layer_idx}", prefix, str(t.device), int(t.nbytes()), host=is_h, layer=layer_idx)

    ple_mod = getattr(blk, "ple", None)
    if ple_mod is not None:
      for attr in ("conv_state", "cache_conv"):
        t = getattr(ple_mod, attr, None)
        if isinstance(t, Tensor) and _safe_uop_buffer(t.uop) is not None:
          reg.register_slot(t, f"ple_conv_state_{layer_idx}", "ple_state", str(t.device), int(t.nbytes()), layer=layer_idx)
      tbl = getattr(ple_mod, "table", None)
      if tbl is not None:
        rows_t = getattr(tbl, "rows", None)
        if isinstance(rows_t, Tensor) and _safe_uop_buffer(rows_t.uop) is not None:
          reg.register_slot(
            rows_t, f"ple_input_{layer_idx}", "ple_input", str(rows_t.device), int(rows_t.nbytes()),
            host=True, uncached=True, cpu_access=True, layer=layer_idx,
          )

  # 3. Exact forward GGUF key tables (`model_key -> gguf_name`, `mtp_key -> gguf_name`)
  model_key_to_gguf: dict[str, str] = {_gguf_to_model_key(g): g for g in gguf_entries}
  mtp_key_to_gguf: dict[str, str] = {_gguf_to_mtp_key(g): g for g in gguf_entries if g.startswith("blk.40.")}

  def _try_bind_tensor(t: Tensor, key_candidates: list[str], key_map: dict[str, str], *, is_packed: bool = False) -> bool:
    for cand in key_candidates:
      gname = key_map.get(cand) or (cand if cand in gguf_entries else None)
      if gname is None:
        continue
      disk_nb, _, typ = gguf_entries[gname]
      backing = _find_backing_buffer_uop(t.uop, expected_nbytes=disk_nb)
      if backing is None:
        return False
      backing_nb = int(backing.max_numel()) * int(backing.dtype.itemsize)
      if is_packed:
        # Handles regular packed weights AND zero-padded `_PaddedOutLinear` (`hc_*_down_inject` 260->272)!
        return reg.register_gguf(backing, gname, min(backing_nb, disk_nb), typ, realize_fp16=False)
      # Only mark realize_fp16=True when the ACTUAL backing buffer on GPU is materialized float16
      # (NOT a lazy `.cast('float16')` wrapping raw F32/BF16/quant GGUF bytes!).
      is_direct_buf = (t.uop.base is backing)
      realize_fp16 = bool(is_direct_buf and backing.dtype == dtypes.float16 and typ != 1)
      nb = backing_nb if realize_fp16 else min(backing_nb, disk_nb)
      return reg.register_gguf(backing, gname, nb, typ, realize_fp16=realize_fp16)
    return False

  def _walk_weights(obj: Any, prefix: str, key_map: dict[str, str], visited: set[int]) -> None:
    if obj is None or id(obj) in visited:
      return
    visited.add(id(obj))

    if isinstance(obj, dict):
      for k, v in obj.items():
        if not isinstance(k, str):
          continue
        sub = f"{prefix}.{k}" if prefix else k
        if isinstance(v, Tensor):
          _try_bind_tensor(v, [sub, f"{sub}.weight"], key_map, is_packed=False)
        elif hasattr(v, "__dict__") or isinstance(v, (list, dict)):
          _walk_weights(v, sub, key_map, visited)
      return

    if isinstance(obj, list):
      for i, item in enumerate(obj):
        sub = f"{prefix}.{i}" if prefix else str(i)
        _walk_weights(item, sub, key_map, visited)
      return

    if not hasattr(obj, "__dict__"):
      return

    packed = getattr(obj, "packed", None)
    if isinstance(packed, Tensor) and _safe_uop_buffer(packed.uop) is not None:
      _try_bind_tensor(packed, [f"{prefix}.weight", prefix], key_map, is_packed=True)

    for attr_name, val in vars(obj).items():
      if attr_name.startswith("_") or val is None or attr_name in ("config", "table", "packed"):
        continue
      if attr_name in ("cache_kv", "conv_state", "cache_conv", "recurrent_state", "cache_ssm", "cache_kp", "cache_kg", "freqs_cis"):
        continue
      sub = f"{prefix}.{attr_name}" if prefix else attr_name
      if isinstance(val, Tensor):
        if attr_name == "weight" and isinstance(packed, Tensor) and _safe_uop_buffer(packed.uop) is not None:
          continue
        _try_bind_tensor(val, [sub, f"{sub}.weight"], key_map, is_packed=False)
      elif isinstance(val, (list, dict)) or (hasattr(val, "__dict__") and not isinstance(val, UOp)):
        _walk_weights(val, sub, key_map, visited)

  model = getattr(engine, "model", None)
  if model is not None:
    for i, blk in enumerate(getattr(model, "blk", [])):
      _register_block_states(blk, i)
    exl3_bindings = getattr(model, "_exl3_st_bindings", None)
    if exl3_bindings:
      for t_obj, sb in exl3_bindings:
        backing = _find_backing_buffer_uop(t_obj.uop) if isinstance(t_obj, Tensor) else None
        extra = {k: v for k, v in sb.items() if k not in ("tensors", "nbytes", "transform", "byte_offset")}
        reg.register_safetensors(
          backing if backing is not None else t_obj,
          sb["tensors"],
          sb["nbytes"],
          sb.get("transform", "none"),
          byte_offset=sb.get("byte_offset", 0),
          **extra,
        )
    if gguf_entries:
      _walk_weights(model, "", model_key_to_gguf, set())
    if hasattr(model, "_packed_tok_embd") and model._packed_tok_embd is not None and "token_embd.weight" in gguf_entries:
      disk_nb, _, typ = gguf_entries["token_embd.weight"]
      reg.register_gguf(model._packed_tok_embd[0], "token_embd.weight", disk_nb, typ)

  mtp = getattr(engine, "mtp_head", None)
  if mtp is not None:
    if hasattr(mtp, "block"):
      _register_block_states(mtp.block, 40)
    _walk_weights(mtp, "", mtp_key_to_gguf, set())

  # 3b. Pack unique RoPE `freqs_cis` / `_kv_freqs_cis` tables ONCE into `freqs_cis.bin` (file_binding)!
  #     Critical for 128K+ context where `freqs_cis` is 33.75 MiB (> 16 MiB init_data cap) and would
  #     otherwise be duplicated across 30+ subgraphs (~1 GiB disk & ~1 GiB cold-boot reads)!
  if out_dir is not None:
    rope_tensors: list[tuple[str, Any, Any]] = []
    rope_seen: set[int] = set()
    rope_blks = list(getattr(model, "blk", [])) if model is not None else []
    if mtp is not None and hasattr(mtp, "block"):
      rope_blks.append(mtp.block)
    for bi, blk in enumerate(rope_blks):
      for attr in ("freqs_cis", "_kv_freqs_cis"):
        ft = getattr(blk, attr, None)
        if isinstance(ft, Tensor):
          u_f = _find_backing_buffer_uop(ft.uop)
          b_f = _safe_uop_buffer(u_f)
          if b_f is not None and id(b_f) not in rope_seen:
            rope_seen.add(id(b_f))
            rope_tensors.append((f"{attr}_{bi}", b_f, u_f))
    if rope_tensors:
      fc_path = out_dir / "freqs_cis.bin"
      fc_off = 0
      fc_cnt = 0
      with open(fc_path, "wb") as fcf:
        for rname, b_obj, u_obj in rope_tensors:
          raw = _read_buffer_bytes(b_obj)
          if raw is None or len(raw) == 0:
            continue
          pad = (64 - (fc_off % 64)) % 64
          if pad:
            fcf.write(bytes(pad))
            fc_off += pad
          fcf.write(raw)
          reg.register_file_binding(b_obj, "freqs_cis.bin", fc_off, len(raw), rname)
          reg.register_file_binding(u_obj, "freqs_cis.bin", fc_off, len(raw), rname)
          fc_off += len(raw)
          fc_cnt += 1
      if fc_cnt > 0:
        print(f"  [RoPE] Packed {fc_cnt} unique freqs_cis table(s) ({fc_off / 1048576:.2f} MiB) -> {fc_path.name}", flush=True)

  # 4. Speculative runner persistent rollback (single-K & dynamic-K `_rollbacks`) + static token/param buffers
  if runner is not None:
    def _reg_rollback(rb_obj: Any, k_suffix: str) -> None:
      for layer_idx, gbuf in getattr(rb_obj, "gdn_bufs", {}).items():
        for fname, val in vars(gbuf).items():
          if isinstance(val, Tensor) and _safe_uop_buffer(val.uop) is not None:
            # Shared 60 MiB `saved_S` across dynamic-K rollbacks stays bound to the primary slot!
            if k_suffix and reg.lookup_uop(val.uop)[1] is not None:
              continue
            reg.register_slot(
              val, f"gdn_rb{k_suffix}_{fname}_{layer_idx}", "gdn_rollback",
              str(val.device), int(val.nbytes()), layer=layer_idx,
            )
      for layer_idx, pbuf in getattr(rb_obj, "ple_bufs", {}).items():
        for fname, val in vars(pbuf).items():
          if isinstance(val, Tensor) and _safe_uop_buffer(val.uop) is not None:
            if k_suffix and reg.lookup_uop(val.uop)[1] is not None:
              continue
            reg.register_slot(
              val, f"ple_rb{k_suffix}_{fname}_{layer_idx}", "ple_rollback",
              str(val.device), int(val.nbytes()), layer=layer_idx,
            )

    k_lo_rb = getattr(runner, "k_lo", getattr(runner, "n_draft", None))
    rollbacks_map = getattr(runner, "_rollbacks", None)
    if isinstance(rollbacks_map, dict) and rollbacks_map:
      # NOTE: In DFlash2SpeculativeRunner, `runner.rollback` is `_rollbacks[k_max]` (e.g. K=5), NOT `k_lo` (K=3)!
      # Register `k_lo` FIRST under primary `gdn_rb_*`/`ple_rb_*`, then every other `k_opt` under `_k{k_opt}`
      # (shared 60 MiB `saved_S` is deduplicated via `lookup_uop` so it stays shared ONCE across all K!).
      if k_lo_rb in rollbacks_map:
        _reg_rollback(rollbacks_map[k_lo_rb], "")
      for k_opt, rb_k in sorted(rollbacks_map.items()):
        if k_opt == k_lo_rb:
          continue
        _reg_rollback(rb_k, f"_k{k_opt}")
    else:
      base_rb = getattr(runner, "rollback", None)
      if base_rb is not None:
        _reg_rollback(base_rb, "")

    for k_opt, sbuf in sorted(getattr(runner, "_tok_verify_bufs", {}).items()):
      t = getattr(sbuf, "tensor", None); t = getattr(sbuf, "t", None) if t is None else t
      if isinstance(t, Tensor) and _safe_uop_buffer(t.uop) is not None:
        sname = "io_verify_in_tokens" if k_opt == k_lo_rb else f"io_verify_in_tokens_k{k_opt}"
        reg.register_slot(t, sname, "io_tokens", str(t.device), int(t.nbytes()), host=True, uncached=True, cpu_access=True)
    for attr, sname in (
      ("sample_params_buf", "io_sample_params"),
      ("u_prefill_buf", "io_u_prefill"),
      ("tree_meta_buf", "io_tree_meta"),
      ("commit_meta_buf", "io_commit_meta"),
    ):
      sbuf = getattr(runner, attr, None)
      if sbuf is not None:
        t = getattr(sbuf, "tensor", None); t = getattr(sbuf, "t", None) if t is None else t
        if isinstance(t, Tensor) and _safe_uop_buffer(t.uop) is not None:
          reg.register_slot(t, sname, "io_params", str(t.device), int(t.nbytes()), host=True, uncached=True, cpu_access=True)
    for sl, sbuf in getattr(runner, "tok_mtp_bufs", {}).items():
      t = getattr(sbuf, "tensor", None); t = getattr(sbuf, "t", None) if t is None else t
      if isinstance(t, Tensor) and _safe_uop_buffer(t.uop) is not None:
        reg.register_slot(t, f"io_tok_mtp_{sl}", "io_tokens", str(t.device), int(t.nbytes()), host=True, uncached=True, cpu_access=True)

  # 5. DFlash-2 Head: persistent KV cache + static scalar bufs + zero-copy safetensors codebooks + packed q8 weights!
  dflash = getattr(engine, "dflash_head", None)
  if dflash is None and runner is not None:
    dflash = getattr(runner, "dflash", None)
  if dflash is not None:
    df_skip_buf_ids: set[int] = set()
    for li, ck in enumerate(getattr(dflash, "cache_k", []) or []):
      if isinstance(ck, Tensor):
        reg.register_slot(ck, f"df_cache_k_{li}", "dflash_kv", str(ck.device), int(ck.nbytes()), layer=li)
        b = _safe_uop_buffer(_find_backing_buffer_uop(ck.uop))
        if b is not None: df_skip_buf_ids.add(id(b))
    for li, cv in enumerate(getattr(dflash, "cache_v", []) or []):
      if isinstance(cv, Tensor):
        reg.register_slot(cv, f"df_cache_v_{li}", "dflash_kv", str(cv.device), int(cv.nbytes()), layer=li)
        b = _safe_uop_buffer(_find_backing_buffer_uop(cv.uop))
        if b is not None: df_skip_buf_ids.add(id(b))
    cpos = getattr(dflash, "cache_pos", None)
    if isinstance(cpos, Tensor):
      reg.register_slot(cpos, "df_cache_pos", "dflash_kv", str(cpos.device), int(cpos.nbytes()), host=False, uncached=False, cpu_access=True)
      b = _safe_uop_buffer(_find_backing_buffer_uop(cpos.uop))
      if b is not None: df_skip_buf_ids.add(id(b))

    for attr, sname, skind in [
      ("_anchor_buf", "io_df_anchor", "io_tokens"),
      ("_temp_buf", "io_df_temp", "io_params"),
      ("_commit_sp_buf", "io_df_commit_sp", "io_params"),
      ("_commit_nc_buf", "io_df_commit_nc", "io_params"),
    ]:
      sbuf = getattr(dflash, attr, None)
      if sbuf is not None:
        t = getattr(sbuf, "tensor", None); t = getattr(sbuf, "t", None) if t is None else t
        if isinstance(t, Tensor) and _safe_uop_buffer(t.uop) is not None:
          reg.register_slot(t, sname, skind, str(t.device), int(t.nbytes()), host=True, uncached=True, cpu_access=True)
          b = _safe_uop_buffer(_find_backing_buffer_uop(t.uop))
          if b is not None: df_skip_buf_ids.add(id(b))
    for uk, ubuf in getattr(dflash, "_u_bufs", {}).items():
      t = getattr(ubuf, "tensor", None); t = getattr(ubuf, "t", None) if t is None else t
      if isinstance(t, Tensor) and _safe_uop_buffer(t.uop) is not None:
        reg.register_slot(t, f"io_df_u_{uk}", "io_params", str(t.device), int(t.nbytes()), host=True, uncached=True, cpu_access=True)
        b = _safe_uop_buffer(_find_backing_buffer_uop(t.uop))
        if b is not None: df_skip_buf_ids.add(id(b))

    df_dir = Path(getattr(getattr(engine, "config", None), "dflash_dir", "/home/user/models/qwen4-35b-dflash2"))
    st_path = df_dir / "model.safetensors"
    if st_path.exists():
      from dflash2_qwen4 import parse_safetensors_header
      data_off, st_hdr, _ = parse_safetensors_header(st_path)
      for attr_t, attr_u16, st_key, rname in [
        ("predecessor_codebook", "_pred_cb_u16", "candidate_selector.predecessor_codebook", "df_pred_codebook"),
        ("successor_codebook", "_succ_cb_u16", "candidate_selector.successor_codebook", "df_succ_codebook"),
      ]:
        if st_key in st_hdr:
          s_off, e_off = st_hdr[st_key]["data_offsets"]
          nb = int(e_off - s_off)
          for a in (attr_t, attr_u16):
            t_cb = getattr(dflash, a, None)
            if isinstance(t_cb, Tensor):
              u_cb = _find_backing_buffer_uop(t_cb.uop)
              b_cb = _safe_uop_buffer(u_cb)
              if b_cb is not None and int(b_cb.nbytes) == nb:
                reg.register_file_binding(t_cb, str(st_path.resolve()), int(data_off + s_off), nb, rname)
                reg.register_file_binding(b_cb, str(st_path.resolve()), int(data_off + s_off), nb, rname)
                df_skip_buf_ids.add(id(b_cb))

    df_weight_tensors: list[tuple[str, Any, Any]] = []
    df_seen_objs: set[int] = set()
    df_seen_bufs: set[int] = set(df_skip_buf_ids)
    def _walk_df(obj: Any, prefix: str) -> None:
      if obj is None or id(obj) in df_seen_objs:
        return
      if isinstance(obj, (int, float, str, bytes, bool)):
        return
      if isinstance(obj, Tensor):
        u_b = _find_backing_buffer_uop(obj.uop)
        b_b = _safe_uop_buffer(u_b)
        if b_b is not None and id(b_b) not in df_seen_bufs:
          gb, rs = reg.lookup_uop(u_b)
          if gb is None and rs is None and reg.lookup_file_binding(u_b) is None:
            df_seen_bufs.add(id(b_b))
            df_weight_tensors.append((prefix, b_b, u_b))
        return
      df_seen_objs.add(id(obj))
      if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
          _walk_df(item, f"{prefix}[{idx}]")
      elif isinstance(obj, dict):
        for k, v in obj.items():
          if isinstance(k, str) and (k.startswith("_") or "jit" in k.lower()):
            continue
          _walk_df(v, f"{prefix}.{k}")
      elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
          if k in ("cache_k", "cache_v", "cache_pos", "_host_bufs", "_embed_fn", "_lm_head_fn", "cfg"):
            continue
          if "jit" in k.lower() or k.endswith("_buf") or k.endswith("_bufs") or k.endswith("_uop"):
            continue
          _walk_df(v, f"{prefix}.{k}" if prefix else k)

    _walk_df(dflash, "dflash")
    reg.df_weight_count = len(df_weight_tensors)
    if df_weight_tensors and out_dir is not None:
      bin_path = out_dir / "dflash_weights.bin"
      off = 0
      written_cnt = 0
      with open(bin_path, "wb") as bf:
        for wname, b_obj, u_obj in df_weight_tensors:
          raw = _read_buffer_bytes(b_obj)
          if raw is None or len(raw) == 0:
            continue
          pad = (64 - (off % 64)) % 64
          if pad:
            bf.write(bytes(pad))
            off += pad
          bf.write(raw)
          reg.register_file_binding(b_obj, "dflash_weights.bin", off, len(raw), wname)
          reg.register_file_binding(u_obj, "dflash_weights.bin", off, len(raw), wname)
          off += len(raw)
          written_cnt += 1
      print(f"  [DFlash2] Packed {written_cnt} DFlash-2 weight buffers ({off / 1048576:.2f} MiB) -> {bin_path.name}", flush=True)

  return reg


def _read_buffer_bytes(buf_obj: Any) -> bytes | None:
  """Read raw bytes from a TinyGrad Buffer (works on BOTH host-mapped AND VRAM buffers!)."""
  if buf_obj is None or not buf_obj.is_allocated():
    return None
  try:
    mv = buf_obj.as_memoryview(allow_zero_copy=True)
    return bytes(mv)
  except Exception:
    pass
  try:
    ba = bytearray(int(buf_obj.nbytes))
    buf_obj.copyout(memoryview(ba))
    return bytes(ba)
  except Exception:
    return None


def annotate_and_finalize_graph(
  linear: UOp,
  cjit: Any,
  out_sub_dir: Path,
  name: str,
  registry: LiveBufferRegistry,
  *,
  device_map: dict[str, str] | None = None,
  input_slot_names: dict[int, tuple[str, str]] | None = None,
  output_slot_names: dict[int, tuple[str, str]] | None = None,
  gpu_only_slots: set[str] | None = None,
  save_small_unmatched_max_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
  """Export one TinyJit graph and bind EVERY buffer to `gguf_binding`, `runtime_slot`, or `init_data`."""
  m = export_linear_to_bundle(
    linear, out_sub_dir, name=name, captured_jit=cjit, device_map=device_map,
  )
  init_dir = out_sub_dir / "init_data"
  n_inputs = len(cjit.expected_input_info) if cjit is not None else 0

  stats = {
    "gguf_bound": 0, "gguf_padded_zero_tail": 0, "realize_fp16": 0,
    "safetensors_bound": 0, "file_bound": 0, "runtime_slots": 0, "init_const": 0, "scratch": 0, "unresolved": 0,
  }
  gpu_only = gpu_only_slots or set()
  unresolved_info: list[dict[str, Any]] = []

  for b in m["buffers"]:
    bid = b["id"]
    if b["kind"] == "scratch":
      stats["scratch"] += 1
      continue

    if b["kind"] == "input" and input_slot_names and b["slot"] in input_slot_names:
      sname, skind = input_slot_names[b["slot"]]
      is_gpu_only = sname in gpu_only
      b["role"] = f"slot:{sname}"
      b["runtime_slot"] = {"kind": skind, "name": sname, "shared": True}
      registry.shared_slot_specs.setdefault(sname, {
        "name": sname, "kind": skind, "device": b["device"], "size_bytes": b["size_bytes"],
        "host": not is_gpu_only, "uncached": not is_gpu_only, "cpu_access": not is_gpu_only,
      })
      stats["runtime_slots"] += 1
      continue

    if output_slot_names and bid in m["output_buf_ids"]:
      out_idx = m["output_buf_ids"].index(bid)
      if out_idx in output_slot_names:
        sname, skind = output_slot_names[out_idx]
        is_gpu_only = sname in gpu_only
        b["role"] = f"slot:{sname}"
        b["runtime_slot"] = {"kind": skind, "name": sname, "shared": True}
        registry.shared_slot_specs.setdefault(sname, {
          "name": sname, "kind": skind, "device": b["device"], "size_bytes": b["size_bytes"],
          "host": not is_gpu_only, "uncached": not is_gpu_only, "cpu_access": not is_gpu_only,
        })
        stats["runtime_slots"] += 1
        continue

    if b["kind"] == "held" and cjit is not None:
      hidx = b["slot"] - n_inputs
      if 0 <= hidx < len(cjit._externs):
        hu = cjit._externs[hidx]
        gb, rs = registry.lookup_uop(hu)
        if gb is not None:
          b["role"] = f"gguf:{gb['tensor']}"
          b["gguf_binding"] = gb
          stats["gguf_bound"] += 1
          if gb.get("realize_fp16"):
            stats["realize_fp16"] += 1
          if b["size_bytes"] > gb["nbytes"] and not gb.get("realize_fp16"):
            stats["gguf_padded_zero_tail"] += 1
          continue
        if rs is not None:
          b["role"] = f"slot:{rs['name']}"
          b["runtime_slot"] = rs
          spec = registry.shared_slot_specs.get(rs["name"])
          if spec is not None:
            b["host"] = bool(b.get("host", False) or spec.get("host", False))
            b["uncached"] = bool(b.get("uncached", False) or spec.get("uncached", False))
            b["cpu_access"] = bool(b.get("cpu_access", False) or spec.get("cpu_access", False))
          stats["runtime_slots"] += 1
          continue
        sb = registry.lookup_safetensors(hu)
        if sb is not None:
          b["role"] = f"safetensors:{sb['tensors'][0]}"
          b["safetensors_binding"] = {k: v for k, v in sb.items() if k != "host"}
          if sb.get("host"):
            b["host"] = True
            b["cpu_access"] = True
          stats["safetensors_bound"] += 1
          continue
        fb = registry.lookup_file_binding(hu)
        if fb is not None:
          b["role"] = f"file:{fb['name']}"
          b["file_binding"] = {"path": fb["path"], "offset": fb["offset"], "nbytes": fb["nbytes"]}
          stats["file_bound"] += 1
          continue

        buf_obj = _safe_uop_buffer(hu)
        if buf_obj is not None and b["size_bytes"] <= save_small_unmatched_max_bytes:
          raw = _read_buffer_bytes(buf_obj)
          if raw is not None:
            init_dir.mkdir(parents=True, exist_ok=True)
            (init_dir / f"buf_{bid}.bin").write_bytes(raw)
            b["init_file"] = f"init_data/buf_{bid}.bin"
            b["role"] = f"const_init:{bid}"
            stats["init_const"] += 1
            continue
        unresolved_info.append({
          "id": bid, "slot": b["slot"], "device": b["device"],
          "size_bytes": b["size_bytes"], "dtype": b["dtype"], "uop": str(hu)[:120],
        })
    stats["unresolved"] += 1

  # Promote CPU-op output staging buffers (e.g. PLE row slice on CPU -> AMD:0 SDMA) to named host runtime_slots
  if m.get("cpu_ops"):
    buf_by_id = {b["id"]: b for b in m["buffers"]}
    for ci, cop in enumerate(m["cpu_ops"]):
      in_roles = [buf_by_id[bid].get("role", "") for bid in cop.get("in_bufs", []) if bid in buf_by_id]
      is_ple = any("ple_input" in r for r in in_roles)
      for obid in cop.get("out_bufs", []):
        ob = buf_by_id.get(obid)
        if ob is not None and ob.get("runtime_slot") is None and ob.get("gguf_binding") is None:
          sname = f"ple_input_staged_{name}" if is_ple else f"cpu_staged_{name}_{ci}_{obid}"
          skind = "ple_input" if is_ple else "cpu_staged"
          ob["role"] = f"slot:{sname}"
          ob["runtime_slot"] = {"kind": skind, "name": sname, "shared": True}
          ob["host"] = True
          ob["uncached"] = True
          ob["cpu_access"] = True
          registry.shared_slot_specs.setdefault(sname, {
            "name": sname, "kind": skind, "device": ob["device"], "size_bytes": ob["size_bytes"],
            "host": True, "uncached": True, "cpu_access": True,
          })
          stats["runtime_slots"] += 1
          if ob["kind"] == "scratch" and stats["scratch"] > 0:
            stats["scratch"] -= 1
    print(f"  [{name}] Handled {len(m['cpu_ops'])} CPU host op(s) -> promoted staging slots for zero-Python Rust", flush=True)

  m["binding_stats"] = stats
  if unresolved_info:
    m["unresolved_samples"] = unresolved_info[:20]
    print(f"  [WARN] {name}: {len(unresolved_info)} unresolved held buffers; samples={unresolved_info[:5]}", flush=True)
  (out_sub_dir / "manifest.json").write_text(json.dumps(m, indent=2))
  return m


def _extract_ple_config(engine: Any) -> dict[str, Any] | None:
  model = getattr(engine, "model", None)
  exl3_ple = getattr(model, "_exl3_ple_meta", None) if model is not None else None
  if exl3_ple is not None:
    return dict(exl3_ple)
  cfg = getattr(model, "config", None) if model is not None else None
  ple = getattr(cfg, "ple", None) if cfg is not None else None
  if ple is None:
    return None
  layers = [int(x) for x in getattr(ple, "layers", ())]
  if not layers:
    return None
  l0 = layers[0]
  lple = ple.layer(l0) if hasattr(ple, "layer") else ple
  row_bytes = 72
  if hasattr(model, "blk") and l0 < len(model.blk) and hasattr(model.blk[l0], "ple"):
    tbl = getattr(model.blk[l0].ple, "table", None)
    if tbl is not None and hasattr(tbl, "row_bytes"):
      row_bytes = int(tbl.row_bytes)
  tmap = getattr(lple, "token_map", None)
  return {
    "tensor": "per_layer_token_embd.weight",
    "layers": layers,
    "multipliers": [int(x) for x in getattr(lple, "multipliers", ())],
    "vocab_sizes": [int(x) for x in getattr(lple, "vocab_sizes", ())],
    "offset": int(getattr(lple, "offset", 0)),
    "pad": int(getattr(lple, "pad", 0)),
    "cut_at_pad": bool(getattr(lple, "cut_at_pad", True)),
    "row_bytes": row_bytes,
    "has_token_map": bool(tmap),
  }


def _extract_state_buffers(registry: LiveBufferRegistry) -> dict[str, Any]:
  """Summarize persistent recurrent/KV/DFlash state slots for exact multi-turn prefix checkpointing in Rust."""
  gdn_states: list[dict[str, Any]] = []
  conv_states: list[dict[str, Any]] = []
  ple_states: list[dict[str, Any]] = []
  kv_caches: list[dict[str, Any]] = []
  dflash_kv_caches: list[dict[str, Any]] = []

  def _parse_layer(name: str) -> int | None:
    tail = name.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None

  for sname, spec in registry.shared_slot_specs.items():
    kind = spec.get("kind", "")
    entry: dict[str, Any] = {
      "slot": sname,
      "layer": _parse_layer(sname),
      "device": spec["device"],
      "size_bytes": int(spec["size_bytes"]),
      "host": bool(spec.get("host", False)),
      "uncached": bool(spec.get("uncached", False)),
      "cpu_access": bool(spec.get("cpu_access", True)),
    }
    if kind == "gdn_state" and sname.startswith("gdn_state_ssm_"):
      gdn_states.append(entry)
    elif kind == "gdn_state" and sname.startswith("gdn_state_conv_"):
      conv_states.append(entry)
    elif kind == "ple_state":
      ple_states.append(entry)
    elif kind in ("kv_state", "cache_kp", "cache_kg"):
      entry["subkind"] = "cache_kv" if kind == "kv_state" else kind
      kv_caches.append(entry)
    elif kind == "dflash_kv":
      if sname.startswith("df_cache_k_"):
        entry["subkind"] = "cache_k"
      elif sname.startswith("df_cache_v_"):
        entry["subkind"] = "cache_v"
      else:
        entry["subkind"] = "cache_pos"
        entry["layer"] = None
      dflash_kv_caches.append(entry)

  def _sort_key(e: dict[str, Any]) -> tuple[int, str]:
    li = e["layer"]
    return (li if li is not None else 9999, e["slot"])

  gdn_states.sort(key=_sort_key)
  conv_states.sort(key=_sort_key)
  ple_states.sort(key=_sort_key)
  kv_caches.sort(key=_sort_key)
  dflash_kv_caches.sort(key=_sort_key)

  gdn_b = sum(e["size_bytes"] for e in gdn_states)
  conv_b = sum(e["size_bytes"] for e in conv_states)
  ple_b = sum(e["size_bytes"] for e in ple_states)
  kv_b = sum(e["size_bytes"] for e in kv_caches)
  df_b = sum(e["size_bytes"] for e in dflash_kv_caches)
  return {
    "gdn_states": gdn_states,
    "conv_states": conv_states,
    "ple_states": ple_states,
    "kv_caches": kv_caches,
    "dflash_kv_caches": dflash_kv_caches,
    "summary": {
      "n_gdn_layers": len(gdn_states),
      "n_conv_layers": len(conv_states),
      "n_ple_state_layers": len(ple_states),
      "n_kv_buffers": len(kv_caches),
      "n_dflash_kv_buffers": len(dflash_kv_caches),
      "gdn_total_bytes": gdn_b,
      "conv_total_bytes": conv_b,
      "ple_state_total_bytes": ple_b,
      "kv_total_bytes": kv_b,
      "dflash_kv_total_bytes": df_b,
      "checkpoint_total_bytes": gdn_b + conv_b + ple_b + df_b,
    },
  }


def export_from_qwen4_engine(
  engine: Any,
  out_dir: str | Path,
  gguf_path: str | Path,
  *,
  runner: Any | None = None,
  prefill_rec: tuple[UOp, Any] | None = None,
  draft_rec: tuple[UOp, Any],
  verify_rec: tuple[UOp, Any],
  extra_draft_recs: dict[int, tuple[UOp, Any]] | None = None,
  rewind_recs: dict[int, tuple[UOp, Any]] | None = None,
  n_draft: int = 2,
  device_map: dict[str, str] | None = None,
  exl3_dir: str | Path | None = None,
) -> dict[str, Any]:
  """Export captured `prefill` + `draft(1..K+1)` + `verify` + `rewind(1..K)` TinyJits from a live `Qwen4Engine`."""
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  eff_exl3 = exl3_dir or getattr(getattr(engine, "model", None), "_exl3_dir", None)
  if eff_exl3 is not None:
    gguf_path_s = ""
    entries: dict[str, tuple[int, tuple[int, ...], int]] = {}
  else:
    gguf_path_s = str(Path(gguf_path).resolve())
    entries = _parse_gguf_entries(gguf_path_s)
  registry = index_qwen4_engine_buffers(engine, entries, runner=runner)

  sub_stats: dict[str, Any] = {}
  prefill_dir_rel = None
  if prefill_rec is not None:
    m_pre = annotate_and_finalize_graph(
      prefill_rec[0], prefill_rec[1], out / "prefill", "qwen4_40L_prefill", registry,
      device_map=device_map,
      input_slot_names={0: ("io_tokens", "io_tokens"), 1: ("io_pending_h_in", "io_hidden")},
      output_slot_names={0: ("io_prefill_logits", "io_logits"), 1: ("io_pending_h_out", "io_hidden"), 2: ("io_mtp_anchor", "io_hidden")},
    )
    sub_stats["prefill"] = {"stats": m_pre["stats"], "bindings": m_pre["binding_stats"]}
    prefill_dir_rel = "prefill"

  m_draft = annotate_and_finalize_graph(
    draft_rec[0], draft_rec[1], out / "draft", f"qwen4_blk40_draft_k{n_draft}_s1", registry,
    device_map=device_map,
    input_slot_names={0: ("io_draft_in_tokens_1", "io_tokens"), 1: ("io_hidden", "io_hidden")},
    output_slot_names={0: ("io_draft_tokens", "io_draft_tokens")},
  )
  sub_stats["draft"] = {"stats": m_draft["stats"], "bindings": m_draft["binding_stats"]}
  draft_dirs: dict[str, str] = {"1": "draft"}

  if extra_draft_recs:
    for sl, drec in sorted(extra_draft_recs.items()):
      if sl == 1:
        continue
      drel = f"draft_{sl}"
      md = annotate_and_finalize_graph(
        drec[0], drec[1], out / drel, f"qwen4_blk40_draft_k{n_draft}_s{sl}", registry,
        device_map=device_map,
        input_slot_names={0: (f"io_draft_in_tokens_{sl}", "io_tokens"), 1: ("io_hidden", "io_hidden")},
        output_slot_names={0: ("io_draft_tokens", "io_draft_tokens")},
      )
      sub_stats[drel] = {"stats": md["stats"], "bindings": md["binding_stats"]}
      draft_dirs[str(sl)] = drel

  m_verify = annotate_and_finalize_graph(
    verify_rec[0], verify_rec[1], out / "verify", f"qwen4_40L_verify_t{n_draft + 1}", registry,
    device_map=device_map,
    input_slot_names={0: ("io_verify_in_tokens", "io_tokens")},
    output_slot_names={0: ("io_verify_tokens", "io_verify_tokens"), 1: ("io_hidden", "io_hidden")},
  )
  sub_stats["verify"] = {"stats": m_verify["stats"], "bindings": m_verify["binding_stats"]}

  rewind_dirs: dict[str, str] = {}
  if rewind_recs:
    for nk, rrec in sorted(rewind_recs.items()):
      rrel = f"rewind_{nk}"
      mr = annotate_and_finalize_graph(
        rrec[0], rrec[1], out / rrel, f"qwen4_40L_rewind_k{nk}", registry,
        device_map=device_map,
      )
      sub_stats[rrel] = {"stats": mr["stats"], "bindings": mr["binding_stats"]}
      rewind_dirs[str(nk)] = rrel

  eng_json: dict[str, Any] = {
    "format_version": 1,
    "name": "qwen4_35b_live_40L_engine",
    "gguf_path": gguf_path_s,
    "dim": 2048,
    "n_layers": len(getattr(getattr(engine, "model", None), "blk", [])) or 40,
    "n_experts": 256,
    "k_active": 8,
    "n_draft": n_draft,
    "vocab_size": 248320,
    "draft_dir": "draft",
    "draft_dirs": draft_dirs,
    "verify_dir": "verify",
    "rewind_dirs": rewind_dirs,
    "shared_slots": list(registry.shared_slot_specs.values()),
    "moe_banks": getattr(registry, "moe_banks_meta", []),
    "sub_stats": sub_stats,
  }
  eng_cfg = getattr(engine, "config", None)
  if eng_cfg is not None:
    eng_json["max_context"] = int(getattr(eng_cfg, "max_context", 4096))
    eng_json["kv_device"] = str(getattr(eng_cfg, "kv_device", "AMD:0"))
    eng_json["chunk_size"] = int(getattr(eng_cfg, "chunk_size", 64))
  eng_json["state_buffers"] = _extract_state_buffers(registry)
  ple_cfg = _extract_ple_config(engine)
  if ple_cfg is not None:
    eng_json["ple"] = ple_cfg
  if eff_exl3 is not None:
    eng_json["weight_format"] = "exl3_safetensors"
    eng_json["exl3_dir"] = str(Path(eff_exl3).resolve())
    eng_json["gdn_repeat_interleave"] = True
    eng_json["kv_q8"] = bool(int(os.environ.get("QWEN4_KV_Q8", "0")))
  if prefill_dir_rel is not None:
    eng_json["prefill_dir"] = prefill_dir_rel
  (out / "engine.json").write_text(json.dumps(eng_json, indent=2))
  return eng_json


def export_dflash2_from_qwen4_engine(
  engine: Any,
  out_dir: str | Path,
  gguf_path: str | Path,
  *,
  runner: Any,
  prefill_rec: tuple[UOp, Any],
  project_last_rec: tuple[UOp, Any],
  commit_prefill_rec: tuple[UOp, Any],
  commit_decode_rec: tuple[UOp, Any],
  draft_stoch_rec: tuple[UOp, Any],
  verify_stoch_rec: tuple[UOp, Any],
  draft_greedy_rec: tuple[UOp, Any] | None = None,
  verify_greedy_rec: tuple[UOp, Any] | None = None,
  rewind_recs: dict[int, tuple[UOp, Any]] | None = None,
  prefill_sparse_rec: tuple[UOp, Any] | None = None,
  commit_prefill_sparse_rec: tuple[UOp, Any] | None = None,
  prefill_tail_rec: tuple[UOp, Any] | None = None,
  prefill_tail_sparse_rec: tuple[UOp, Any] | None = None,
  commit_prefill_tail_rec: tuple[UOp, Any] | None = None,
  tail_chunk_size: int = 0,
  verify_sparse_stoch_rec: tuple[UOp, Any] | None = None,
  verify_sparse_greedy_rec: tuple[UOp, Any] | None = None,
  extra_k_recs: dict[int, dict[str, Any]] | None = None,
  tree_recs: dict[str, Any] | None = None,
  tree_t6_recs: dict[str, Any] | None = None,
  tree_t4_recs: dict[str, Any] | None = None,
  dynamic_k: tuple[int, ...] | None = None,
  dynamic_k_thresh: float = 0.35,
  n_draft: int = 3,
  compact_m: int = 32,
  device_map: dict[str, str] | None = None,
  exl3_dir: str | Path | None = None,
) -> dict[str, Any]:
  """Export complete zero-Python DFlash-2 bundle (4K..32K dense+sparse QSA, single-K or dynamic-K)."""
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  eff_exl3 = exl3_dir or getattr(getattr(engine, "model", None), "_exl3_dir", None)
  if eff_exl3 is not None:
    gguf_path_s = ""
    entries: dict[str, tuple[int, tuple[int, ...], int]] = {}
  else:
    gguf_path_s = str(Path(gguf_path).resolve())
    entries = _parse_gguf_entries(gguf_path_s)
  registry = index_qwen4_engine_buffers(engine, entries, runner=runner, out_dir=out)

  extra_ks = sorted(extra_k_recs.keys()) if extra_k_recs else []
  gpu_only = {"io_df_aux_prefill", "io_df_aux_prefill_sparse", "io_df_aux_prefill_tail", "io_df_aux_verify", "io_df_last_h"}
  for ek in extra_ks:
    gpu_only.add(f"io_df_aux_verify_k{ek}")
  if tree_recs:
    t8_sfx_pre = "" if int(n_draft) == 7 else "_k7"
    gpu_only.add(f"io_df_aux_verify{t8_sfx_pre}")
  if tree_t6_recs:
    t6_sfx_pre = "" if int(n_draft) == 5 else "_k5"
    gpu_only.add(f"io_df_aux_verify{t6_sfx_pre}")
  if tree_t4_recs:
    t4_sfx_pre = "" if int(n_draft) == 3 else "_k3"
    gpu_only.add(f"io_df_aux_verify{t4_sfx_pre}")
  sub_stats: dict[str, Any] = {}

  # 1. Dense QSA prefill (`pos + nt <= 2051`)
  m_pre = annotate_and_finalize_graph(
    prefill_rec[0], prefill_rec[1], out / "prefill", "qwen4_40L_df_prefill", registry,
    device_map=device_map, gpu_only_slots=gpu_only,
    input_slot_names={0: ("io_tokens", "io_tokens")},
    output_slot_names={0: ("io_df_last_h", "io_hidden"), 1: ("io_df_aux_prefill", "io_hidden")},
  )
  sub_stats["prefill"] = {"stats": m_pre["stats"], "bindings": m_pre["binding_stats"]}

  # 1b. Sparse QSA prefill (`pos + nt > 2051`, 32K ctx!)
  prefill_sparse_dir: str | None = None
  commit_prefill_sparse_dir: str | None = None
  chunk_sz = int(getattr(runner, "chunk_size", 64))
  sparse_chunk_sz = int(getattr(runner, "sparse_chunk_size", chunk_sz))
  if prefill_sparse_rec is not None:
    sp_tok_slot = "io_tokens" if sparse_chunk_sz == chunk_sz else "io_tokens_sparse"
    sp_aux_slot = "io_df_aux_prefill" if sparse_chunk_sz == chunk_sz else "io_df_aux_prefill_sparse"
    m_pre_sp = annotate_and_finalize_graph(
      prefill_sparse_rec[0], prefill_sparse_rec[1], out / "prefill_sparse", "qwen4_40L_df_prefill_sparse", registry,
      device_map=device_map, gpu_only_slots=gpu_only,
      input_slot_names={0: (sp_tok_slot, "io_tokens")},
      output_slot_names={0: ("io_df_last_h", "io_hidden"), 1: (sp_aux_slot, "io_hidden")},
    )
    sub_stats["prefill_sparse"] = {"stats": m_pre_sp["stats"], "bindings": m_pre_sp["binding_stats"]}
    prefill_sparse_dir = "prefill_sparse"

  # 1c. Optional short-turn tail prefill (`tail_chunk_size < chunk_size`, e.g. 128 when chunk_size=512)
  prefill_tail_dir: str | None = None
  prefill_tail_sparse_dir: str | None = None
  commit_prefill_tail_dir: str | None = None
  if prefill_tail_rec is not None:
    m_pre_t = annotate_and_finalize_graph(
      prefill_tail_rec[0], prefill_tail_rec[1], out / "prefill_tail", "qwen4_40L_df_prefill_tail", registry,
      device_map=device_map, gpu_only_slots=gpu_only,
      input_slot_names={0: ("io_tokens_tail", "io_tokens")},
      output_slot_names={0: ("io_df_last_h", "io_hidden"), 1: ("io_df_aux_prefill_tail", "io_hidden")},
    )
    sub_stats["prefill_tail"] = {"stats": m_pre_t["stats"], "bindings": m_pre_t["binding_stats"]}
    prefill_tail_dir = "prefill_tail"

  if prefill_tail_sparse_rec is not None:
    m_pre_tsp = annotate_and_finalize_graph(
      prefill_tail_sparse_rec[0], prefill_tail_sparse_rec[1], out / "prefill_tail_sparse", "qwen4_40L_df_prefill_tail_sparse", registry,
      device_map=device_map, gpu_only_slots=gpu_only,
      input_slot_names={0: ("io_tokens_tail", "io_tokens")},
      output_slot_names={0: ("io_df_last_h", "io_hidden"), 1: ("io_df_aux_prefill_tail", "io_hidden")},
    )
    sub_stats["prefill_tail_sparse"] = {"stats": m_pre_tsp["stats"], "bindings": m_pre_tsp["binding_stats"]}
    prefill_tail_sparse_dir = "prefill_tail_sparse"

  # 2. Final-token logit projection (`io_df_last_h -> io_prefill_logits`)
  m_proj = annotate_and_finalize_graph(
    project_last_rec[0], project_last_rec[1], out / "project_last", "qwen4_40L_df_project_last", registry,
    device_map=device_map, gpu_only_slots=gpu_only,
    input_slot_names={0: ("io_df_last_h", "io_hidden")},
    output_slot_names={0: ("io_prefill_logits", "io_logits")},
  )
  sub_stats["project_last"] = {"stats": m_proj["stats"], "bindings": m_proj["binding_stats"]}

  # 3. DFlash-2 prefill context commit (`commit_prefill`, plus `commit_prefill_sparse` if chunk sizes differ)
  cp_inputs = {0: ("io_df_aux_prefill", "io_hidden")}
  if len(commit_prefill_rec[1].expected_input_info) >= 3:
    cp_inputs[1] = ("io_df_commit_sp", "io_params")
    cp_inputs[2] = ("io_df_commit_nc", "io_params")
  m_cp = annotate_and_finalize_graph(
    commit_prefill_rec[0], commit_prefill_rec[1], out / "commit_prefill", "qwen4_df_commit_prefill", registry,
    device_map=device_map, gpu_only_slots=gpu_only,
    input_slot_names=cp_inputs,
  )
  sub_stats["commit_prefill"] = {"stats": m_cp["stats"], "bindings": m_cp["binding_stats"]}

  if commit_prefill_sparse_rec is not None:
    sp_aux_slot = "io_df_aux_prefill" if sparse_chunk_sz == chunk_sz else "io_df_aux_prefill_sparse"
    cps_inputs = {0: (sp_aux_slot, "io_hidden")}
    if len(commit_prefill_sparse_rec[1].expected_input_info) >= 3:
      cps_inputs[1] = ("io_df_commit_sp", "io_params")
      cps_inputs[2] = ("io_df_commit_nc", "io_params")
    m_cps = annotate_and_finalize_graph(
      commit_prefill_sparse_rec[0], commit_prefill_sparse_rec[1], out / "commit_prefill_sparse",
      "qwen4_df_commit_prefill_sparse", registry,
      device_map=device_map, gpu_only_slots=gpu_only,
      input_slot_names=cps_inputs,
    )
    sub_stats["commit_prefill_sparse"] = {"stats": m_cps["stats"], "bindings": m_cps["binding_stats"]}
    commit_prefill_sparse_dir = "commit_prefill_sparse"
  elif prefill_sparse_dir is not None and sparse_chunk_sz == chunk_sz:
    commit_prefill_sparse_dir = "commit_prefill"

  if commit_prefill_tail_rec is not None:
    cpt_inputs = {0: ("io_df_aux_prefill_tail", "io_hidden")}
    if len(commit_prefill_tail_rec[1].expected_input_info) >= 3:
      cpt_inputs[1] = ("io_df_commit_sp", "io_params")
      cpt_inputs[2] = ("io_df_commit_nc", "io_params")
    m_cpt = annotate_and_finalize_graph(
      commit_prefill_tail_rec[0], commit_prefill_tail_rec[1], out / "commit_prefill_tail",
      "qwen4_df_commit_prefill_tail", registry,
      device_map=device_map, gpu_only_slots=gpu_only,
      input_slot_names=cpt_inputs,
    )
    sub_stats["commit_prefill_tail"] = {"stats": m_cpt["stats"], "bindings": m_cpt["binding_stats"]}
    commit_prefill_tail_dir = "commit_prefill_tail"

  def _export_k_bundle(
    k_val: int,
    *,
    is_primary: bool,
    drf_s: tuple[UOp, Any],
    ver_s: tuple[UOp, Any],
    cd_r: tuple[UOp, Any],
    drf_g: tuple[UOp, Any] | None = None,
    ver_g: tuple[UOp, Any] | None = None,
    ver_sp_s: tuple[UOp, Any] | None = None,
    ver_sp_g: tuple[UOp, Any] | None = None,
    rew_map: dict[int, tuple[UOp, Any]] | None = None,
  ) -> dict[str, Any]:
    sfx = "" if is_primary else f"_k{k_val}"
    aux_slot = f"io_df_aux_verify{sfx}"
    vin_slot = f"io_verify_in_tokens{sfx}"
    vq_slot = f"io_verify_qpacked{sfx}"
    vg_slot = f"io_verify_tokens{sfx}"
    dp_slot = f"io_df_draft_packed{sfx}"
    dg_slot = f"io_draft_tokens{sfx}"

    cd_dir = f"commit_decode{sfx}"
    cd_inputs = {0: (aux_slot, "io_hidden")}
    if len(cd_r[1].expected_input_info) >= 3:
      cd_inputs[1] = ("io_df_commit_sp", "io_params")
      cd_inputs[2] = ("io_df_commit_nc", "io_params")
    m_cd = annotate_and_finalize_graph(
      cd_r[0], cd_r[1], out / cd_dir, f"qwen4_df_commit_decode_t{k_val + 1}", registry,
      device_map=device_map, gpu_only_slots=gpu_only,
      input_slot_names=cd_inputs,
    )
    sub_stats[cd_dir] = {"stats": m_cd["stats"], "bindings": m_cd["binding_stats"]}

    drf_dir = f"draft{sfx}"
    m_drf = annotate_and_finalize_graph(
      drf_s[0], drf_s[1], out / drf_dir, f"qwen4_df_draft_stoch_k{k_val}", registry,
      device_map=device_map, gpu_only_slots=gpu_only,
      input_slot_names={0: ("io_df_anchor", "io_tokens"), 1: ("io_df_temp", "io_params"), 2: (f"io_df_u_{k_val}", "io_params")},
      output_slot_names={0: (dp_slot, "io_draft_tokens")},
    )
    sub_stats[drf_dir] = {"stats": m_drf["stats"], "bindings": m_drf["binding_stats"]}

    drf_g_dir: str | None = None
    if drf_g is not None:
      drf_g_dir = f"draft_greedy{sfx}"
      m_dg = annotate_and_finalize_graph(
        drf_g[0], drf_g[1], out / drf_g_dir, f"qwen4_df_draft_greedy_k{k_val}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: ("io_df_anchor", "io_tokens")},
        output_slot_names={0: (dg_slot, "io_draft_tokens")},
      )
      sub_stats[drf_g_dir] = {"stats": m_dg["stats"], "bindings": m_dg["binding_stats"]}

    ver_dir = f"verify{sfx}"
    m_ver = annotate_and_finalize_graph(
      ver_s[0], ver_s[1], out / ver_dir, f"qwen4_40L_df_verify_stoch_t{k_val + 1}", registry,
      device_map=device_map, gpu_only_slots=gpu_only,
      input_slot_names={0: (vin_slot, "io_tokens"), 1: ("io_sample_params", "io_params")},
      output_slot_names={0: (vq_slot, "io_verify_tokens"), 1: (aux_slot, "io_hidden")},
    )
    assert m_ver["binding_stats"]["init_const"] <= 16, (
      f"{ver_dir} captured {m_ver['binding_stats']['init_const']} const_init buffers (unregistered K={k_val} rollback buffers?!)"
    )
    sub_stats[ver_dir] = {"stats": m_ver["stats"], "bindings": m_ver["binding_stats"]}

    ver_sp_dir: str | None = None
    if ver_sp_s is not None:
      ver_sp_dir = f"verify_sparse{sfx}"
      m_vsp = annotate_and_finalize_graph(
        ver_sp_s[0], ver_sp_s[1], out / ver_sp_dir, f"qwen4_40L_df_verify_sparse_stoch_t{k_val + 1}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: (vin_slot, "io_tokens"), 1: ("io_sample_params", "io_params")},
        output_slot_names={0: (vq_slot, "io_verify_tokens"), 1: (aux_slot, "io_hidden")},
      )
      assert m_vsp["binding_stats"]["init_const"] <= 16, (
        f"{ver_sp_dir} captured {m_vsp['binding_stats']['init_const']} const_init buffers (unregistered K={k_val} rollback buffers?!)"
      )
      sub_stats[ver_sp_dir] = {"stats": m_vsp["stats"], "bindings": m_vsp["binding_stats"]}

    ver_g_dir: str | None = None
    if ver_g is not None:
      ver_g_dir = f"verify_greedy{sfx}"
      m_vg = annotate_and_finalize_graph(
        ver_g[0], ver_g[1], out / ver_g_dir, f"qwen4_40L_df_verify_greedy_t{k_val + 1}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: (vin_slot, "io_tokens")},
        output_slot_names={0: (vg_slot, "io_verify_tokens"), 1: (aux_slot, "io_hidden")},
      )
      sub_stats[ver_g_dir] = {"stats": m_vg["stats"], "bindings": m_vg["binding_stats"]}

    ver_g_sp_dir: str | None = None
    if ver_sp_g is not None:
      ver_g_sp_dir = f"verify_greedy_sparse{sfx}"
      m_vgsp = annotate_and_finalize_graph(
        ver_sp_g[0], ver_sp_g[1], out / ver_g_sp_dir, f"qwen4_40L_df_verify_sparse_greedy_t{k_val + 1}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: (vin_slot, "io_tokens")},
        output_slot_names={0: (vg_slot, "io_verify_tokens"), 1: (aux_slot, "io_hidden")},
      )
      sub_stats[ver_g_sp_dir] = {"stats": m_vgsp["stats"], "bindings": m_vgsp["binding_stats"]}

    rdirs: dict[str, str] = {}
    if rew_map:
      for nk, rrec in sorted(rew_map.items()):
        rrel = f"rewind_{nk}" if is_primary else f"rewind_k{k_val}_{nk}"
        mr = annotate_and_finalize_graph(
          rrec[0], rrec[1], out / rrel, f"qwen4_40L_rewind{sfx}_k{nk}", registry,
          device_map=device_map, gpu_only_slots=gpu_only,
        )
        assert mr["binding_stats"]["init_const"] <= 8, (
          f"{rrel} unexpectedly captured {mr['binding_stats']['init_const']} const_init buffers "
          f"(unregistered rollback buffers for K={k_val}?!)"
        )
        sub_stats[rrel] = {"stats": mr["stats"], "bindings": mr["binding_stats"]}
        rdirs[str(nk)] = rrel

    kb: dict[str, Any] = {
      "n_draft": int(k_val),
      "draft_dir": drf_dir,
      "verify_dir": ver_dir,
      "commit_decode_dir": cd_dir,
      "rewind_dirs": rdirs,
    }
    if drf_g_dir is not None:
      kb["draft_greedy_dir"] = drf_g_dir
    if ver_sp_dir is not None:
      kb["verify_sparse_dir"] = ver_sp_dir
    if ver_g_dir is not None:
      kb["verify_greedy_dir"] = ver_g_dir
    if ver_g_sp_dir is not None:
      kb["verify_greedy_sparse_dir"] = ver_g_sp_dir
    return kb

  # 4. Primary K bundle (backwards-compatible directory names!)
  k_bundles: dict[str, dict[str, Any]] = {}
  primary_kb = _export_k_bundle(
    n_draft,
    is_primary=True,
    drf_s=draft_stoch_rec,
    ver_s=verify_stoch_rec,
    cd_r=commit_decode_rec,
    drf_g=draft_greedy_rec,
    ver_g=verify_greedy_rec,
    ver_sp_s=verify_sparse_stoch_rec,
    ver_sp_g=verify_sparse_greedy_rec,
    rew_map=rewind_recs,
  )
  k_bundles[str(n_draft)] = primary_kb

  # 5. Extra dynamic-K bundles (e.g. K=5 when `--dynamic-k 3,5`)
  if extra_k_recs:
    for ek in sorted(extra_k_recs.keys()):
      erec = extra_k_recs[ek]
      k_bundles[str(ek)] = _export_k_bundle(
        ek,
        is_primary=False,
        drf_s=erec["draft_stoch"],
        ver_s=erec["verify_stoch"],
        cd_r=erec["commit_decode"],
        drf_g=erec.get("draft_greedy"),
        ver_g=erec.get("verify_greedy"),
        ver_sp_s=erec.get("verify_sparse_stoch"),
        ver_sp_g=erec.get("verify_sparse_greedy"),
        rew_map=erec.get("rewinds"),
      )

  # 6. Optional T=8 & T=6 DDTree verification bundles (--tree-verify, 0.00 MiB extra weight/scratch VRAM!)
  tree_json_fields: dict[str, Any] = {}

  def _export_tree_bundle(t_sz: int, trecs: dict[str, Any]) -> None:
    vk_t = t_sz - 1
    sfx = "" if int(n_draft) == vk_t else f"_k{vk_t}"
    vin_slot = f"io_verify_in_tokens{sfx}"
    vq_slot = f"io_verify_qpacked{sfx}"
    aux_slot = f"io_df_aux_verify{sfx}"
    packed_slot = "io_df_tree_packed" if t_sz == 8 else f"io_df_tree_packed_t{t_sz}"
    key_sfx = "" if t_sz == 8 else f"_t{t_sz}"
    tree_json_fields[f"tree_verify_t{'' if t_sz == 8 else t_sz}"] = t_sz

    if trecs.get("draft_tree") is not None:
      dt_rec = trecs["draft_tree"]
      d_dir = f"draft_tree_t{t_sz}"
      m_dt = annotate_and_finalize_graph(
        dt_rec[0], dt_rec[1], out / d_dir, f"qwen4_df_draft_tree_t{t_sz}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: ("io_df_anchor", "io_tokens"), 1: ("io_df_temp", "io_params"), 2: (f"io_df_u_{vk_t}", "io_params")},
        output_slot_names={0: (packed_slot, "io_draft_tokens")},
      )
      assert m_dt["binding_stats"]["unresolved"] == 0, f"{d_dir} has unresolved buffers: {m_dt['binding_stats']}"
      sub_stats[d_dir] = {"stats": m_dt["stats"], "bindings": m_dt["binding_stats"]}
      tree_json_fields[f"draft_tree{key_sfx}_dir"] = d_dir

    if trecs.get("verify_tree") is not None:
      vt_rec = trecs["verify_tree"]
      v_dir = f"verify_tree_t{t_sz}"
      m_vt = annotate_and_finalize_graph(
        vt_rec[0], vt_rec[1], out / v_dir, f"qwen4_40L_df_verify_tree_t{t_sz}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: (vin_slot, "io_tokens"), 1: ("io_sample_params", "io_params"), 2: ("io_tree_meta", "io_params")},
        output_slot_names={0: (vq_slot, "io_verify_tokens"), 1: (aux_slot, "io_hidden")},
      )
      assert m_vt["binding_stats"]["unresolved"] == 0, f"{v_dir} has unresolved buffers: {m_vt['binding_stats']}"
      assert m_vt["binding_stats"]["init_const"] <= 16, (
        f"{v_dir} captured {m_vt['binding_stats']['init_const']} const_init buffers (unregistered K={vk_t} rollback buffers?!)"
      )
      sub_stats[v_dir] = {"stats": m_vt["stats"], "bindings": m_vt["binding_stats"]}
      tree_json_fields[f"verify_tree{key_sfx}_dir"] = v_dir

    if trecs.get("verify_tree_sparse") is not None:
      vts_rec = trecs["verify_tree_sparse"]
      vs_dir = f"verify_tree_sparse_t{t_sz}"
      m_vts = annotate_and_finalize_graph(
        vts_rec[0], vts_rec[1], out / vs_dir, f"qwen4_40L_df_verify_tree_sparse_t{t_sz}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: (vin_slot, "io_tokens"), 1: ("io_sample_params", "io_params"), 2: ("io_tree_meta", "io_params")},
        output_slot_names={0: (vq_slot, "io_verify_tokens"), 1: (aux_slot, "io_hidden")},
      )
      assert m_vts["binding_stats"]["unresolved"] == 0, f"{vs_dir} has unresolved buffers: {m_vts['binding_stats']}"
      assert m_vts["binding_stats"]["init_const"] <= 16, (
        f"{vs_dir} captured {m_vts['binding_stats']['init_const']} const_init buffers (unregistered K={vk_t} rollback buffers?!)"
      )
      sub_stats[vs_dir] = {"stats": m_vts["stats"], "bindings": m_vts["binding_stats"]}
      tree_json_fields[f"verify_tree_sparse{key_sfx}_dir"] = vs_dir

    if trecs.get("commit_leaf") is not None:
      cl_rec = trecs["commit_leaf"]
      cl_dir = f"commit_leaf_t{t_sz}"
      m_cl = annotate_and_finalize_graph(
        cl_rec[0], cl_rec[1], out / cl_dir, f"qwen4_40L_commit_leaf_t{t_sz}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: ("io_commit_meta", "io_params")},
      )
      assert m_cl["binding_stats"]["unresolved"] == 0, f"{cl_dir} has unresolved buffers: {m_cl['binding_stats']}"
      assert m_cl["binding_stats"]["init_const"] <= 8, (
        f"{cl_dir} captured {m_cl['binding_stats']['init_const']} const_init buffers (unregistered K={vk_t} rollback buffers?!)"
      )
      sub_stats[cl_dir] = {"stats": m_cl["stats"], "bindings": m_cl["binding_stats"]}
      tree_json_fields[f"commit_leaf{key_sfx}_dir"] = cl_dir

    if trecs.get("commit_leaf_sparse") is not None:
      cls_rec = trecs["commit_leaf_sparse"]
      cls_dir = f"commit_leaf_sparse_t{t_sz}"
      m_cls = annotate_and_finalize_graph(
        cls_rec[0], cls_rec[1], out / cls_dir, f"qwen4_40L_commit_leaf_sparse_t{t_sz}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: ("io_commit_meta", "io_params")},
      )
      assert m_cls["binding_stats"]["unresolved"] == 0, f"{cls_dir} has unresolved buffers: {m_cls['binding_stats']}"
      assert m_cls["binding_stats"]["init_const"] <= 8, (
        f"{cls_dir} captured {m_cls['binding_stats']['init_const']} const_init buffers (unregistered K={vk_t} rollback buffers?!)"
      )
      sub_stats[cls_dir] = {"stats": m_cls["stats"], "bindings": m_cls["binding_stats"]}
      tree_json_fields[f"commit_leaf_sparse{key_sfx}_dir"] = cls_dir

    if trecs.get("commit_decode_tree") is not None:
      cdt_rec = trecs["commit_decode_tree"]
      cd_dir = f"commit_decode_tree_t{t_sz}"
      m_cdt = annotate_and_finalize_graph(
        cdt_rec[0], cdt_rec[1], out / cd_dir, f"qwen4_df_commit_decode_tree_t{t_sz}", registry,
        device_map=device_map, gpu_only_slots=gpu_only,
        input_slot_names={0: (aux_slot, "io_hidden"), 1: ("io_df_commit_sp", "io_params"), 2: ("io_commit_meta", "io_params")},
      )
      assert m_cdt["binding_stats"]["unresolved"] == 0, f"{cd_dir} has unresolved buffers: {m_cdt['binding_stats']}"
      sub_stats[cd_dir] = {"stats": m_cdt["stats"], "bindings": m_cdt["binding_stats"]}
      tree_json_fields[f"commit_decode_tree{key_sfx}_dir"] = cd_dir

  if tree_recs:
    _export_tree_bundle(8, tree_recs)
  if tree_t6_recs:
    _export_tree_bundle(6, tree_t6_recs)
  if tree_t4_recs:
    _export_tree_bundle(4, tree_t4_recs)
  dflash = getattr(engine, "dflash_head", None) or getattr(runner, "dflash", None)
  kv_win = int(getattr(dflash, "kv_window", 2048)) if dflash is not None else 2048
  sel_k = int(getattr(getattr(dflash, "cfg", None), "selector_top_k", 16)) if dflash is not None else 16
  eng_cfg = getattr(engine, "config", None)
  max_ctx = int(getattr(eng_cfg, "max_context", getattr(runner, "max_context", 4096)))
  kv_dev = str(getattr(eng_cfg, "kv_device", "AMD:0"))
  qsa_thresh = int(getattr(runner, "qsa_top_k", 2048))
  dyn_choices = list(dynamic_k) if dynamic_k else [int(k) for k in sorted(int(x) for x in k_bundles)]

  eng_json: dict[str, Any] = {
    "format_version": 1,
    "name": f"qwen4_35b_dflash2_k{n_draft}_engine",
    "drafter": "dflash2",
    "gguf_path": gguf_path_s,
    "dim": 2048,
    "n_layers": len(getattr(getattr(engine, "model", None), "blk", [])) or 40,
    "n_experts": 256,
    "k_active": 8,
    "n_draft": n_draft,
    "dynamic_k": dyn_choices,
    "dynamic_k_thresh": float(dynamic_k_thresh),
    "vocab_size": 248320,
    "max_context": max_ctx,
    "kv_device": kv_dev,
    "chunk_size": chunk_sz,
    "sparse_chunk_size": sparse_chunk_sz,
    "qsa_sparse_threshold": qsa_thresh,
    "dflash_kv_window": kv_win,
    "selector_top_k": sel_k,
    "compact_m": compact_m,
    "prefill_dir": "prefill",
    "project_last_dir": "project_last",
    "commit_prefill_dir": "commit_prefill",
    "commit_decode_dir": primary_kb["commit_decode_dir"],
    "draft_dir": primary_kb["draft_dir"],
    "draft_dirs": {"1": primary_kb["draft_dir"]},
    "verify_dir": primary_kb["verify_dir"],
    "rewind_dirs": primary_kb["rewind_dirs"],
    "k_bundles": k_bundles,
    "state_buffers": _extract_state_buffers(registry),
    "shared_slots": list(registry.shared_slot_specs.values()),
    "moe_banks": getattr(registry, "moe_banks_meta", []),
    "sub_stats": sub_stats,
  }
  if prefill_sparse_dir is not None:
    eng_json["prefill_sparse_dir"] = prefill_sparse_dir
  if commit_prefill_sparse_dir is not None:
    eng_json["commit_prefill_sparse_dir"] = commit_prefill_sparse_dir
  if prefill_tail_dir is not None:
    eng_json["tail_chunk_size"] = int(tail_chunk_size)
    eng_json["prefill_tail_dir"] = prefill_tail_dir
  if prefill_tail_sparse_dir is not None:
    eng_json["prefill_tail_sparse_dir"] = prefill_tail_sparse_dir
  if commit_prefill_tail_dir is not None:
    eng_json["commit_prefill_tail_dir"] = commit_prefill_tail_dir
  if "draft_greedy_dir" in primary_kb:
    eng_json["draft_greedy_dir"] = primary_kb["draft_greedy_dir"]
  if "verify_greedy_dir" in primary_kb:
    eng_json["verify_greedy_dir"] = primary_kb["verify_greedy_dir"]
  if "verify_sparse_dir" in primary_kb:
    eng_json["verify_sparse_dir"] = primary_kb["verify_sparse_dir"]
  if "verify_greedy_sparse_dir" in primary_kb:
    eng_json["verify_greedy_sparse_dir"] = primary_kb["verify_greedy_sparse_dir"]
  if tree_json_fields:
    eng_json.update(tree_json_fields)
  if eff_exl3 is not None:
    eng_json["weight_format"] = "exl3_safetensors"
    eng_json["exl3_dir"] = str(Path(eff_exl3).resolve())
    eng_json["gdn_repeat_interleave"] = True
    eng_json["kv_q8"] = bool(int(os.environ.get("QWEN4_KV_Q8", "0")))
  ple_cfg = _extract_ple_config(engine)
  if ple_cfg is not None:
    eng_json["ple"] = ple_cfg
  (out / "engine.json").write_text(json.dumps(eng_json, indent=2))
  return eng_json


# ---------------------------------------------------------------------------
# 2. Pure-CPU Synthetic 2-Layer `qwen4exp` 3-Graph Exporter Verification
# ---------------------------------------------------------------------------

def export_synthetic_2L_qwen4_bundle(out_dir: str | Path, gguf_path: str | Path) -> dict[str, Any]:
  """Pure-CPU (`DEV=NULL:HIP:gfx1102`) end-to-end verification of the FULL 3-graph
  (`prefill(T=1)` + `draft(K=2)` + `verify(T=3)`) exporter with:
    - Real GGUF bindings (raw `Q4_K`/`F32`, `realize_fp16=True` `BF16->F16`, AND zero-padded `hc_*_down_inject`!)
    - Shared persistent runtime slots across all 3 graphs
    - Exact 1-to-1 `AOTRecorder.by_jit` matching & ZERO unresolved buffers!
  """
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  gguf_path = str(Path(gguf_path).resolve())
  entries = _parse_gguf_entries(gguf_path)

  DIM = 2048
  K_DRAFT = 2
  T_VER = 3
  N_LAYERS = 2
  N_EXP = 256
  K_ACT = 8

  reg = LiveBufferRegistry()

  raw_enorm = Tensor.zeros(entries["blk.40.nextn.enorm.weight"][0], dtype=dtypes.uint8).contiguous().realize()
  raw_gate = Tensor.zeros(entries["blk.40.ffn_gate_shexp.weight"][0], dtype=dtypes.uint8).contiguous().realize()
  raw_up = Tensor.zeros(entries["blk.40.ffn_up_shexp.weight"][0], dtype=dtypes.uint8).contiguous().realize()
  fp16_idx_k = Tensor.zeros(128, DIM, dtype=dtypes.float16).contiguous().realize()
  hc_disk_nb, _, hc_typ = entries["blk.0.hc_attn_down_inject.weight"]
  hc_padded_nb = hc_disk_nb + 12 * (hc_disk_nb // 260)
  raw_hc_padded = Tensor.zeros(hc_padded_nb, dtype=dtypes.uint8).contiguous().realize()

  # Verify Ops.ALLOC unrealized tensor is safely ignored (no AssertionError!)
  unrealized_alloc = Tensor.empty(16384, DIM, dtype=dtypes.float16)
  assert not reg.register_gguf(unrealized_alloc, "blk.40.nextn.enorm.weight", 16384 * DIM * 2, 1)

  assert reg.register_gguf(raw_enorm, "blk.40.nextn.enorm.weight", raw_enorm.nbytes(), entries["blk.40.nextn.enorm.weight"][2], realize_fp16=False)
  assert reg.register_gguf(raw_gate, "blk.40.ffn_gate_shexp.weight", raw_gate.nbytes(), entries["blk.40.ffn_gate_shexp.weight"][2], realize_fp16=False)
  assert reg.register_gguf(raw_up, "blk.40.ffn_up_shexp.weight", raw_up.nbytes(), entries["blk.40.ffn_up_shexp.weight"][2], realize_fp16=False)
  assert reg.register_gguf(fp16_idx_k, "blk.40.indexer.k_proj.weight", fp16_idx_k.nbytes(), entries["blk.40.indexer.k_proj.weight"][2], realize_fp16=True)
  assert reg.register_gguf(raw_hc_padded, "blk.0.hc_attn_down_inject.weight", hc_disk_nb, hc_typ, realize_fp16=False)

  kv_state_1 = Tensor.zeros(2, 1, 2, 64, 256, dtype=dtypes.float16).contiguous().realize()
  gdn_conv_0 = Tensor.zeros(1, DIM, 3, dtype=dtypes.float32).contiguous().realize()
  gdn_ssm_0 = Tensor.zeros(1, 32, 64, dtype=dtypes.float32).contiguous().realize()
  cache_kp_1 = Tensor.zeros(1, 16, 128, dtype=dtypes.float16).contiguous().realize()
  ple_input = Tensor.zeros(T_VER, DIM, dtype=dtypes.float32).contiguous().realize()
  ple_conv_1 = Tensor.zeros(1, DIM, 2, dtype=dtypes.float32).contiguous().realize()
  moe_slot_vram = Tensor.full((N_LAYERS, N_EXP), -1, dtype=dtypes.int32).contiguous().realize()
  moe_slot_ram = Tensor.arange(N_LAYERS * N_EXP, dtype=dtypes.int32).reshape(N_LAYERS, N_EXP).contiguous().realize()
  moe_route_log = Tensor.zeros(N_LAYERS, T_VER, K_ACT, dtype=dtypes.int32).contiguous().realize()
  io_tokens = Tensor.zeros(T_VER, dtype=dtypes.int32).contiguous().realize()
  io_draft_out = Tensor.zeros(K_DRAFT, dtype=dtypes.int32).contiguous().realize()
  io_verify_out = Tensor.zeros(T_VER, dtype=dtypes.int32).contiguous().realize()
  io_hidden = Tensor.zeros(T_VER, DIM, dtype=dtypes.float32).contiguous().realize()

  for obj, name, kind, host, uncached in [
    (kv_state_1, "kv_state_1", "kv_state", False, False),
    (gdn_conv_0, "gdn_state_conv_0", "gdn_state", False, False),
    (gdn_ssm_0, "gdn_state_ssm_0", "gdn_state", False, False),
    (cache_kp_1, "cache_kp_1", "cache_kp", False, False),
    (ple_input, "ple_input", "ple_input", True, True),
    (ple_conv_1, "ple_conv_state_1", "ple_state", False, False),
    (moe_slot_vram, "moe_slot_map_vram", "moe_slot_map_vram", True, True),
    (moe_slot_ram, "moe_slot_map_ram", "moe_slot_map_ram", True, True),
    (moe_route_log, "moe_route_log", "moe_route_log", True, True),
    (io_tokens, "io_tokens", "io_tokens", True, True),
    (io_draft_out, "io_draft_tokens", "io_draft_tokens", True, True),
    (io_verify_out, "io_verify_tokens", "io_verify_tokens", True, True),
    (io_hidden, "io_hidden", "io_hidden", True, True),
  ]:
    reg.register_slot(obj, name, kind, str(obj.device), obj.nbytes(), host=host, uncached=uncached, cpu_access=True)

  enorm_f32 = raw_enorm.bitcast(dtypes.float32)

  @TinyJit
  def prefill_step(pos: UOp):
    tok = io_tokens[0].cast(dtypes.float32)
    h = (ple_input[0] + tok * 1e-4) * enorm_f32
    hc_s = raw_hc_padded[:32].cast(dtypes.float32).mean() * 1e-4
    gdn_conv_0.assign(gdn_conv_0 * 0.5 + h.reshape(1, DIM, 1) + hc_s)
    gdn_ssm_0.assign(gdn_ssm_0 * 0.9 + h.reshape(1, 32, 64))
    idx_k = (h.cast(dtypes.float16) @ fp16_idx_k.T).reshape(1, 1, 128)
    cache_kp_1.assign(cache_kp_1 + idx_k)
    kv_state_1.assign(kv_state_1 + (h[:256].cast(dtypes.float16)).reshape(1, 1, 1, 1, 256))
    ple_conv_1.assign(ple_conv_1 * 0.5 + h.reshape(1, DIM, 1))
    io_hidden.assign(io_hidden + h.reshape(1, DIM))
    Tensor.realize(gdn_conv_0, gdn_ssm_0, cache_kp_1, kv_state_1, ple_conv_1, io_hidden)
    return io_hidden

  @TinyJit
  def draft_k2(pos: UOp):
    h0 = io_hidden[0] * enorm_f32
    wg_s = raw_gate[:2048].cast(dtypes.float32) * 1e-3
    wu_s = raw_up[:2048].cast(dtypes.float32) * 1e-3
    s0 = (h0 * (wg_s + wu_s)).sum().cast(dtypes.int32)
    idx_s = (h0.cast(dtypes.float16) @ fp16_idx_k.T).sum().cast(dtypes.int32)
    d0 = (s0 + idx_s + Tensor(pos).cast(dtypes.int32)) % 248320
    d1 = (d0 + 7) % 248320
    io_draft_out.assign(Tensor.stack(d0, d1).cast(dtypes.int32))
    Tensor.realize(io_draft_out)
    return io_draft_out

  @TinyJit
  def verify_t3(pos: UOp):
    toks_f = io_tokens.cast(dtypes.float32).reshape(T_VER, 1)
    h = (ple_input + toks_f * 1e-4) * enorm_f32.reshape(1, DIM)
    idx_proj = (h.cast(dtypes.float16) @ fp16_idx_k.T).float()
    route_base = (io_tokens.reshape(1, T_VER, 1) + Tensor.arange(K_ACT, dtype=dtypes.int32).reshape(1, 1, K_ACT) + Tensor(pos).cast(dtypes.int32)) % N_EXP
    route_all = Tensor.stack(route_base[0], (route_base[0] + 13) % N_EXP, dim=0)
    moe_route_log.assign(route_all)
    slots_bias = (moe_slot_vram[0, 0] + moe_slot_ram[0, 0]).cast(dtypes.float32) * 0.0
    io_hidden.assign(h + slots_bias)
    out_ids = ((h.sum(axis=-1) + idx_proj.sum(axis=-1)).cast(dtypes.int32).abs() + Tensor(pos).cast(dtypes.int32)) % 248320
    io_verify_out.assign(out_ids.cast(dtypes.int32))
    Tensor.realize(io_verify_out, moe_route_log, io_hidden)
    return io_verify_out

  with AOTRecorder() as rec:
    for p in (1, 2, 3):
      _ = prefill_step(UOp.variable("pos", 0, 4096).bind(p))
    for p in (4, 5, 6):
      _ = draft_k2(UOp.variable("pos", 0, 4096).bind(p))
    for p in (4, 7, 10):
      _ = verify_t3(UOp.variable("pos", 0, 4096).bind(p))

  rl_pre = rec.by_jit[id(prefill_step)]
  rl_draft = rec.by_jit[id(draft_k2)]
  rl_ver = rec.by_jit[id(verify_t3)]

  dmap = {"NULL": "AMD:0", "NULL:0": "AMD:0"}
  m_pre = annotate_and_finalize_graph(rl_pre.linear, prefill_step.captured, out / "prefill", "qwen4_2L_prefill_t1", reg, device_map=dmap)
  m_drf = annotate_and_finalize_graph(rl_draft.linear, draft_k2.captured, out / "draft", "qwen4_2L_draft_k2", reg, device_map=dmap)
  m_ver = annotate_and_finalize_graph(rl_ver.linear, verify_t3.captured, out / "verify", "qwen4_2L_verify_t3", reg, device_map=dmap)

  for label, m in (("prefill", m_pre), ("draft", m_drf), ("verify", m_ver)):
    assert m["binding_stats"]["unresolved"] == 0, f"{label} has unresolved buffers: {m['binding_stats']}"
  assert m_pre["binding_stats"]["gguf_padded_zero_tail"] == 1, f"expected 1 padded zero-tail binding, got {m_pre['binding_stats']}"

  eng_json = {
    "format_version": 1,
    "name": "qwen4_2L_synthetic_qwen4exp_engine",
    "gguf_path": gguf_path,
    "dim": DIM,
    "n_layers": N_LAYERS,
    "n_experts": N_EXP,
    "k_active": K_ACT,
    "n_draft": K_DRAFT,
    "vocab_size": 248320,
    "prefill_dir": "prefill",
    "draft_dir": "draft",
    "verify_dir": "verify",
    "shared_slots": list(reg.shared_slot_specs.values()),
    "sub_stats": {
      "prefill": {"stats": m_pre["stats"], "bindings": m_pre["binding_stats"]},
      "draft": {"stats": m_drf["stats"], "bindings": m_drf["binding_stats"]},
      "verify": {"stats": m_ver["stats"], "bindings": m_ver["binding_stats"]},
    },
  }
  (out / "engine.json").write_text(json.dumps(eng_json, indent=2))
  print(f"[export_live_qwen4_aot] Exported 3-graph synthetic 2L qwen4exp bundle to {out}")
  print(json.dumps(eng_json["sub_stats"], indent=2))
  return eng_json


def export_synthetic_2L_exl3_bundle(out_dir: str | Path) -> dict[str, Any]:
  """Pure-CPU (`DEV=NULL:HIP:gfx1102`) end-to-end verification of a REAL 2-layer EXL3 Qwen4 bundle:
    - Generates a real 2L EXL3 safetensors fixture (`model-00001-of-00001.safetensors` + `ngram_embedding.safetensors`)
      with Layer 0 = GDN + PLE (`K=7` dense, `K=3.5` MoE) and Layer 1 = QSA + Indexer (`K=7` dense, `K=3.5` MoE),
      `lm_head` (`K=5`), `embed_tokens` (`K=6`), and `hc_attn`/`hc_ffn`/`output_hc` (`F16 -> Q8_0`).
    - Loads via `load_exclusive_exl3_model` into 1 uniform `ExclusiveMoECache` bank.
    - Captures & exports REAL `prefill(T=32)`, `verify(T=4)`, `verify_tree(T=8)`, and `draft(T=3)` `@TinyJit` graphs
      on `DEV=NULL:HIP:gfx1102` (compiling REAL `gfx1102` HIP kernels via `comgr`, ZERO GPU access!).
    - Verifies `0` unresolved buffers across all 4 graphs, all `safetensors_binding` transforms present,
      and valid `engine.json` (`weight_format=exl3_safetensors`, `source_format=exl3_packed_proj`, `ple.format=exl3_ngram_trellis`).
  """
  import struct as _struct
  import tempfile as _tempfile
  from types import SimpleNamespace
  from exl3_safetensors import write_safetensors_file
  from exl3_model import load_exclusive_exl3_model
  from exclusive_moe_cache import ExclusiveCacheConfig
  from hcq_lab.rdna3_tree_kernels import encode_tree_meta_u32, pack_tree_meta_hl_dfs
  from mtp_qwen4 import _GDNBuffers, _PLEBuffers, _embed_tokens, _project_logits

  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  dev = Device.DEFAULT

  DIM = 2048
  HIDDEN = 512
  N_EXP = 32
  K_ACT = 8
  VOCAB = 256
  MAX_CTX = 256
  N_HEADS = 16
  N_KV_HEADS = 2
  HEAD_DIM = 256
  HC_COUNT = 4
  HC_LR = 256

  with _tempfile.TemporaryDirectory(prefix="exl3_synth_2L_") as td:
    fdir = Path(td)
    cfg_json = {
      "text_config": {
        "model_type": "qwen4_moe_text",
        "hidden_size": DIM,
        "moe_intermediate_size": HIDDEN,
        "shared_expert_intermediate_size": HIDDEN,
        "num_attention_heads": N_HEADS,
        "num_key_value_heads": N_KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB,
        "num_hidden_layers": 2,
        "num_experts": N_EXP,
        "num_experts_per_tok": K_ACT,
        "eos_token_id": 2,
        "hc_count": HC_COUNT,
        "hc_lowrank": HC_LR,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "output_gate_type": "sigmoid",
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": DIM,
        "ple_layer_ids": [1],
        "layer_types": ["linear_attention", "full_attention"],
        "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
      }
    }
    (fdir / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")

    # Build model-00001-of-00001.safetensors
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    def _add_exl3(pfx: str, in_f: int, out_f: int, bpw: float) -> None:
      tw = int(round(bpw * 16))
      tr_shape = (in_f // 16, out_f // 16, tw)
      tensors[f"{pfx}.trellis"] = ("I16", tr_shape, bytes(tr_shape[0] * tr_shape[1] * tr_shape[2] * 2))
      tensors[f"{pfx}.suh"] = ("F16", (in_f,), bytes(in_f * 2))
      tensors[f"{pfx}.svh"] = ("F16", (out_f,), bytes(out_f * 2))
      tensors[f"{pfx}.mul1"] = ("U32", (1,), _struct.pack("<I", 0x83DCD12D))

    def _add_hc(pfx: str, with_inject: bool) -> None:
      tensors[f"{pfx}.hc_norm.weight"] = ("F16", (HC_COUNT * DIM,), bytes(HC_COUNT * DIM * 2))
      tensors[f"{pfx}.input_mix_weight_down.weight"] = ("F16", (HC_LR, HC_COUNT * DIM), bytes(HC_LR * HC_COUNT * DIM * 2))
      tensors[f"{pfx}.input_mix_weight_up.weight"] = ("F16", (HC_COUNT * DIM, HC_LR), bytes(HC_COUNT * DIM * HC_LR * 2))
      if with_inject:
        tensors[f"{pfx}.block_inject_weight.weight"] = ("F16", (HC_COUNT, HC_COUNT * DIM), bytes(HC_COUNT * HC_COUNT * DIM * 2))

    # Top-level embed_tokens (K=6, 8x256 -> 776 u16/row), lm_head (K=5), output_hc
    tensors["model.language_model.embed_tokens.trellis"] = ("I16", (VOCAB, 776), bytes(VOCAB * 776 * 2))
    tensors["model.language_model.embed_tokens.signs"] = ("F16", (8, 256), bytes(8 * 256 * 2))
    _add_exl3("lm_head", DIM, VOCAB, 5.0)
    _add_hc("model.language_model.hyper_connection_mixer", with_inject=False)

    for li, ltype in ((0, "linear_attention"), (1, "full_attention")):
      lp = f"model.language_model.layers.{li}"
      _add_hc(f"{lp}.attn_hyper_connection", with_inject=True)
      _add_hc(f"{lp}.mlp_hyper_connection", with_inject=True)
      if ltype == "linear_attention":
        _add_exl3(f"{lp}.linear_attn.in_proj_qkv", DIM, 8192, 7.0)
        _add_exl3(f"{lp}.linear_attn.in_proj_z", DIM, 4096, 7.0)
        _add_exl3(f"{lp}.linear_attn.out_proj", 4096, DIM, 7.0)
        tensors[f"{lp}.linear_attn.in_proj_a.weight"] = ("F16", (32, DIM), bytes(32 * DIM * 2))
        tensors[f"{lp}.linear_attn.in_proj_b.weight"] = ("F16", (32, DIM), bytes(32 * DIM * 2))
        tensors[f"{lp}.linear_attn.conv1d.weight"] = ("BF16", (8192, 1, 4), bytes(8192 * 4 * 2))
        tensors[f"{lp}.linear_attn.A_log"] = ("BF16", (32,), bytes(32 * 2))
        tensors[f"{lp}.linear_attn.dt_bias"] = ("BF16", (32,), bytes(32 * 2))
        tensors[f"{lp}.linear_attn.norm.weight"] = ("BF16", (128,), bytes(128 * 2))
      else:
        _add_exl3(f"{lp}.self_attn.q_proj", DIM, 8192, 7.0)
        _add_exl3(f"{lp}.self_attn.k_proj", DIM, 512, 7.0)
        _add_exl3(f"{lp}.self_attn.v_proj", DIM, 512, 7.0)
        _add_exl3(f"{lp}.self_attn.o_proj", 4096, DIM, 7.0)
        _add_exl3(f"{lp}.self_attn.indexer.index_qk_proj", DIM, 640, 7.0)
        tensors[f"{lp}.self_attn.q_norm.weight"] = ("BF16", (256,), bytes(256 * 2))
        tensors[f"{lp}.self_attn.k_norm.weight"] = ("BF16", (256,), bytes(256 * 2))
        tensors[f"{lp}.self_attn.indexer.q_layernorm.weight"] = ("BF16", (128,), bytes(128 * 2))
        tensors[f"{lp}.self_attn.indexer.k_layernorm.weight"] = ("BF16", (128,), bytes(128 * 2))
      if li == 0:
        tensors[f"{lp}.ple.conv1d.weight"] = ("F16", (8192, 1, 4), bytes(8192 * 4 * 2))
        tensors[f"{lp}.ple.key_proj.weight"] = ("F16", (8192, DIM), bytes(8192 * DIM * 2))
        tensors[f"{lp}.ple.value_proj.weight"] = ("F16", (DIM, DIM), bytes(DIM * DIM * 2))
        tensors[f"{lp}.ple.norm_conv.weight"] = ("BF16", (8192,), bytes(8192 * 2))
        tensors[f"{lp}.ple.norm_key.weight"] = ("BF16", (8192,), bytes(8192 * 2))
        tensors[f"{lp}.ple.norm_query.weight"] = ("BF16", (8192,), bytes(8192 * 2))
      tensors[f"{lp}.mlp.gate.weight"] = ("F16", (N_EXP, DIM), bytes(N_EXP * DIM * 2))
      tensors[f"{lp}.mlp.shared_expert_gate.weight"] = ("F16", (1, DIM), bytes(DIM * 2))
      _add_exl3(f"{lp}.mlp.shared_expert.gate_proj", DIM, HIDDEN, 7.0)
      _add_exl3(f"{lp}.mlp.shared_expert.up_proj", DIM, HIDDEN, 7.0)
      _add_exl3(f"{lp}.mlp.shared_expert.down_proj", HIDDEN, DIM, 7.0)
      for eid in range(N_EXP):
        _add_exl3(f"{lp}.mlp.experts.{eid}.gate_proj", DIM, HIDDEN, 3.5)
        _add_exl3(f"{lp}.mlp.experts.{eid}.up_proj", DIM, HIDDEN, 3.5)
        _add_exl3(f"{lp}.mlp.experts.{eid}.down_proj", HIDDEN, DIM, 3.5)

    write_safetensors_file(fdir / "model-00001-of-00001.safetensors", tensors)

    # Build tiny ngram_embedding.safetensors (K=8, 16 heads x 128 dim, 2 shards x 256 rows)
    ng_pfx = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
    h_vocab = [32] * 16
    h_offs = [32 * i for i in range(16)]
    ng_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
      f"{ng_pfx}.head_bias": ("F16", (16, 128), bytes(16 * 128 * 2)),
      f"{ng_pfx}.head_offsets": ("I64", (16,), _struct.pack("<16q", *h_offs)),
      f"{ng_pfx}.head_vocab_sizes": ("I64", (16,), _struct.pack("<16q", *h_vocab)),
      f"{ng_pfx}.layer_multipliers": ("I64", (3,), _struct.pack("<3q", 23703573157769, 20109073645365, 8052911324071)),
      f"{ng_pfx}.shard_0.trellis": ("I16", (256, 65), bytes(256 * 65 * 2)),
      f"{ng_pfx}.shard_1.trellis": ("I16", (256, 65), bytes(256 * 65 * 2)),
    }
    write_safetensors_file(fdir / "ngram_embedding.safetensors", ng_tensors)

    # Load REAL 2L EXL3 model via load_exclusive_exl3_model!
    cache_cfg = ExclusiveCacheConfig(
      vram_device=dev,
      ram_device=dev,
      ram_fallback_device=dev,
      vram_budget_mb=45.0,
      sync_swaps=True,
      max_prefill_chunk=32,
    )
    model, kv, cache, ple_tables = load_exclusive_exl3_model(
      fdir, max_context=MAX_CTX, config=cache_cfg, embed_device=dev, verbose=True,
    )

    # Pre-populate PLE table rows & init recurrent/KV caches so all state buffers exist!
    model.blk[0].ple.write_rows([1] * (MAX_CTX + 32), 0, 64, 32)
    dummy_x = Tensor.zeros(1, 1, DIM, dtype=dtypes.float32, device=dev).realize()
    for blk in model.blk:
      blk._init_state(dummy_x)
      if hasattr(blk, "ple"):
        blk.ple._init_state(Tensor.zeros(1, 1, HC_COUNT, DIM, dtype=dtypes.float32, device=dev))
      if hasattr(blk, "cache_kv"):
        blk.cache_kv.realize()
      if hasattr(blk, "indexer") and blk.indexer is not None:
        blk.indexer._init_state(dummy_x)
        if hasattr(blk.indexer, "cache_kg"): blk.indexer.cache_kg.realize()
        if hasattr(blk.indexer, "cache_kp"): blk.indexer.cache_kp.realize()
      for a in ("conv_state", "recurrent_state"):
        if hasattr(blk, a): getattr(blk, a).realize()
      if hasattr(blk, "ple") and hasattr(blk.ple, "conv_state"):
        blk.ple.conv_state.realize()

    # Rollback buffers for T=8 verify_tree
    gdn_rb = _GDNBuffers(
      block_idx=0,
      saved_conv_win=Tensor.zeros(1, 3 + 8, 8192, dtype=dtypes.float32, device=dev).contiguous().realize(),
      saved_S=Tensor.zeros(1, 32, 128, 128, dtype=dtypes.float32, device=dev).contiguous().realize(),
      saved_k=Tensor.zeros(1, 32, 8, 128, dtype=dtypes.float32, device=dev).contiguous().realize(),
      saved_v=Tensor.zeros(1, 32, 8, 128, dtype=dtypes.float32, device=dev).contiguous().realize(),
      saved_beta=Tensor.zeros(1, 32, 8, dtype=dtypes.float32, device=dev).contiguous().realize(),
      saved_alpha=Tensor.zeros(1, 32, 8, 1, dtype=dtypes.float32, device=dev).contiguous().realize(),
      alpha_k=1,
    )
    ple_rb = _PLEBuffers(
      block_idx=0,
      saved_conv_win=Tensor.zeros(1, 9 + 8, 8192, dtype=dtypes.float32, device=dev).contiguous().realize(),
    )
    io_tree_meta = Tensor(
      encode_tree_meta_u32(pack_tree_meta_hl_dfs([-1, 0, 1, 2, 0, 4, 1, 2], T=8)),
      dtype=dtypes.uint32, device=dev,
    ).contiguous().realize()
    io_tok_pre = Tensor.ones(1, 32, dtype=dtypes.int32, device=dev).contiguous().realize()
    io_tok_ver = Tensor.ones(1, 4, dtype=dtypes.int32, device=dev).contiguous().realize()
    io_tok_tree = Tensor.ones(1, 8, dtype=dtypes.int32, device=dev).contiguous().realize()
    io_tok_drf = Tensor.ones(1, 3, dtype=dtypes.int32, device=dev).contiguous().realize()

    @TinyJit
    def prefill_step(toks: Tensor, pos: UOp) -> Tensor:
      x = _embed_tokens(model, toks)
      xs = x.unsqueeze(2).expand(1, 32, HC_COUNT, DIM).contiguous()
      for blk in model.blk:
        xs, _, _ = blk(xs, (pos,), None, toks)
      h = model.output_hc.mix(xs)[0]
      return _project_logits(model, h[:, -1:, :], dev).realize()

    @TinyJit
    def verify_step(toks: Tensor, pos: UOp) -> Tensor:
      x = _embed_tokens(model, toks)
      xs = x.unsqueeze(2).expand(1, 4, HC_COUNT, DIM).contiguous()
      for blk in model.blk:
        xs, _, _ = blk(xs, (pos,), None, toks)
      h = model.output_hc.mix(xs)[0]
      return _project_logits(model, h, dev).realize()

    @TinyJit
    def verify_tree_step(toks: Tensor, tmeta: Tensor, pos: UOp) -> Tensor:
      logits = model.forward_verify_tree(
        toks, pos, tmeta, rb_gdn={0: gdn_rb}, rb_ple={0: ple_rb},
        sparse_qsa=False, capture_blk_ids=(),
      )
      return logits.realize()

    @TinyJit
    def draft_step(toks: Tensor) -> Tensor:
      x = _embed_tokens(model, toks)
      return _project_logits(model, x, dev).realize()

    with AOTRecorder() as rec:
      for rep in range(3):
        p = UOp.variable("pos", 0, MAX_CTX - 32).bind(rep * 32)
        _ = prefill_step(io_tok_pre, p)
      for rep in range(3):
        p = UOp.variable("pos", 0, MAX_CTX - 8).bind(32 + rep * 4)
        _ = verify_step(io_tok_ver, p)
      for rep in range(3):
        p = UOp.variable("pos", 0, MAX_CTX - 8).bind(32 + rep * 8)
        _ = verify_tree_step(io_tok_tree, io_tree_meta, p)
      for _ in range(3):
        _ = draft_step(io_tok_drf)

    fake_eng = SimpleNamespace(model=model, cache=cache, mtp_head=None, dflash_head=None)
    fake_runner = SimpleNamespace(
      rollback=SimpleNamespace(gdn_bufs={0: gdn_rb}, ple_bufs={0: ple_rb}),
      tree_meta_buf=SimpleNamespace(t=io_tree_meta),
    )
    reg = index_qwen4_engine_buffers(fake_eng, {}, runner=fake_runner)

    dmap = {"NULL": "AMD:0", "NULL:0": "AMD:0"}
    m_pre = annotate_and_finalize_graph(
      rec.by_jit[id(prefill_step)].linear, prefill_step.captured, out / "prefill", "qwen4_2L_exl3_prefill_t32", reg,
      device_map=dmap, input_slot_names={0: ("io_tokens", "io_tokens")}, output_slot_names={0: ("io_prefill_logits", "io_logits")},
    )
    m_ver = annotate_and_finalize_graph(
      rec.by_jit[id(verify_step)].linear, verify_step.captured, out / "verify", "qwen4_2L_exl3_verify_t4", reg,
      device_map=dmap, input_slot_names={0: ("io_verify_in_tokens", "io_tokens")}, output_slot_names={0: ("io_verify_logits", "io_logits")},
    )
    m_tree = annotate_and_finalize_graph(
      rec.by_jit[id(verify_tree_step)].linear, verify_tree_step.captured, out / "verify_tree_t8", "qwen4_2L_exl3_verify_tree_t8", reg,
      device_map=dmap, input_slot_names={0: ("io_verify_in_tokens_k7", "io_tokens"), 1: ("io_tree_meta", "io_params")},
      output_slot_names={0: ("io_verify_tree_logits", "io_logits")},
    )
    m_drf = annotate_and_finalize_graph(
      rec.by_jit[id(draft_step)].linear, draft_step.captured, out / "draft", "qwen4_2L_exl3_draft_t3", reg,
      device_map=dmap, input_slot_names={0: ("io_df_anchor", "io_tokens")}, output_slot_names={0: ("io_draft_logits", "io_logits")},
    )

    seen_transforms: set[str] = set()
    for label, m in (("prefill", m_pre), ("verify", m_ver), ("verify_tree_t8", m_tree), ("draft", m_drf)):
      assert m["binding_stats"]["unresolved"] == 0, f"{label} has unresolved buffers: {m['binding_stats']}"
      assert m["binding_stats"]["safetensors_bound"] > 0, f"{label} has 0 safetensors_bound!"
      for b in m["buffers"]:
        sb = b.get("safetensors_binding")
        if sb is not None:
          seen_transforms.add(sb["transform"])

    expected_xforms = {"none", "f16_to_q8_0", "concat_f16", "f16_to_f32", "f16_to_f32_add1", "bf16_to_f32", "bf16_to_f32_add1", "neg_exp_bf16_to_f32"}
    assert expected_xforms.issubset(seen_transforms), f"missing transforms: {expected_xforms - seen_transforms} (got {seen_transforms})"

    eng_json = {
      "format_version": 1,
      "name": "qwen4_2L_synthetic_exl3_engine",
      "weight_format": "exl3_safetensors",
      "exl3_dir": str(fdir),
      "gguf_path": "",
      "gdn_repeat_interleave": True,
      "kv_q8": bool(int(os.environ.get("QWEN4_KV_Q8", "0"))),
      "dim": DIM,
      "n_layers": 2,
      "n_experts": N_EXP,
      "k_active": K_ACT,
      "vocab_size": VOCAB,
      "max_context": MAX_CTX,
      "prefill_dir": "prefill",
      "verify_dir": "verify",
      "verify_tree_dir": "verify_tree_t8",
      "draft_dir": "draft",
      "ple": _extract_ple_config(fake_eng),
      "state_buffers": _extract_state_buffers(reg),
      "shared_slots": list(reg.shared_slot_specs.values()),
      "moe_banks": getattr(reg, "moe_banks_meta", []),
      "sub_stats": {
        "prefill": {"stats": m_pre["stats"], "bindings": m_pre["binding_stats"]},
        "verify": {"stats": m_ver["stats"], "bindings": m_ver["binding_stats"]},
        "verify_tree_t8": {"stats": m_tree["stats"], "bindings": m_tree["binding_stats"]},
        "draft": {"stats": m_drf["stats"], "bindings": m_drf["binding_stats"]},
      },
    }
    assert eng_json["moe_banks"][0]["source_format"] == "exl3_packed_proj"
    assert eng_json["moe_banks"][0]["exl3_k"] == 3.5
    assert eng_json["ple"]["format"] == "exl3_ngram_trellis"
    (out / "engine.json").write_text(json.dumps(eng_json, indent=2))
    cache.close()
    for pt in ple_tables:
      pt.close()
    model._exl3_store_ref.close()
    print(f"[export_live_qwen4_aot] Exported 4-graph synthetic 2L EXL3 bundle -> {out} (transforms={sorted(seen_transforms)})")
    print(json.dumps(eng_json["sub_stats"], indent=2))
    return eng_json


def main() -> None:
  ap = argparse.ArgumentParser(description="Export Qwen4-35B-A3B TinyJit graphs to zero-Python Rust AOT bundle")
  ap.add_argument("--test-synthetic-2L", type=str, help="Pure-CPU export of 3-graph synthetic 2L qwen4exp bundle")
  ap.add_argument("--test-synthetic-2L-exl3", type=str, help="Pure-CPU (DEV=NULL:HIP:gfx1102) export of 4-graph synthetic 2L EXL3 bundle")
  ap.add_argument("--live", action="store_true", help="Capture & export a live 40-layer Qwen4Engine (requires GPU lock)")
  ap.add_argument("--out-dir", type=str, default="/home/user/qwen4-aot-40L", help="Output bundle dir for --live")
  ap.add_argument("--gguf", type=str, default="/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")
  ap.add_argument("--exl3-dir", type=str, default=None, help="Optional EXL3 safetensors directory (turboderp/Qwen4-35B-A3B-exl3); keeps --gguf intact")
  ap.add_argument("--drafter", choices=("mtp", "dflash2"), default="mtp")
  ap.add_argument("--max-context", type=int, default=4096, help="Max context window (e.g. 32768 for 32K, 131072 for 128K dense+sparse export)")
  ap.add_argument("--kv-device", type=str, default="AMD:0", help="QSA KV cache placement (e.g. AMD:0, AMD:0:host, AMD:0:host:kpvram, or auto)")
  ap.add_argument("--chunk-size", type=int, default=64, help="Prefill chunk size (e.g. 512 for bulk 32K prefill)")
  ap.add_argument("--tail-chunk-size", type=int, default=0, help="Optional smaller tail prefill chunk size (e.g. 128 when --chunk-size 512; 0 = disabled)")
  ap.add_argument("--vram-budget-mb", type=float, default=0.0, help="Dynamic VRAM cache budget MiB (0 = auto-max)")
  ap.add_argument("--verify-k", type=int, default=None, help="Speculative verify K (defaults to 3 for dflash2, 2 for mtp)")
  ap.add_argument("--dynamic-k", type=str, default=None, help="Confidence-gated dynamic verify K choices for DFlash-2 (e.g. '3,5')")
  ap.add_argument("--dynamic-k-thresh", type=float, default=0.35, help="Prefix draft probability threshold for dynamic K extension")
  ap.add_argument("--drafts", type=int, default=2)
  ap.add_argument("--dflash-dir", type=str, default="/home/user/models/qwen4-35b-dflash2")
  ap.add_argument("--dflash-dtype", choices=("q8", "fp16", "bf16"), default="q8")
  ap.add_argument("--dflash-codebooks-device", choices=("host", "vram", "cpu"), default="host")
  ap.add_argument("--dflash-kv-window", type=int, default=2048, help="DFlash-2 sliding-window KV size (max 2048)")
  ap.add_argument("--tree-verify", action="store_true", help="Also export T=4, T=6 & T=8 DDTree speculative verification & single-graph leaf commit bundles (0 MiB extra VRAM)")
  args = ap.parse_args()

  if args.test_synthetic_2L:
    export_synthetic_2L_qwen4_bundle(args.test_synthetic_2L, args.gguf)
    return

  if args.test_synthetic_2L_exl3:
    export_synthetic_2L_exl3_bundle(args.test_synthetic_2L_exl3)
    return

  if args.live and args.drafter == "dflash2":
    t0 = time.perf_counter()
    from dflash2_qwen4 import parse_dynamic_k
    from engine import EngineConfig, Qwen4Engine

    dyn_k = parse_dynamic_k(args.dynamic_k) if args.dynamic_k else None
    vk = dyn_k[0] if dyn_k is not None else int(args.verify_k if args.verify_k is not None else 3)
    cfg = EngineConfig(
      model_path=args.gguf,
      max_context=args.max_context,
      vram_budget_mb=args.vram_budget_mb,
      kv_device=args.kv_device,
      chunk_size=args.chunk_size,
      n_draft=vk,
      drafter="dflash2",
      blk40_vram=False,
      dflash_dir=os.path.expanduser(args.dflash_dir),
      dflash_dtype=args.dflash_dtype,
      dflash_codebooks_device=args.dflash_codebooks_device,
      dflash_block_verification=True,
      dflash_kv_window=args.dflash_kv_window,
      dflash_dynamic_k=dyn_k,
      dflash_dynamic_k_thresh=args.dynamic_k_thresh,
      exl3_dir=args.exl3_dir,
    )
    eng = Qwen4Engine.from_exl3(cfg, verbose=True) if args.exl3_dir else Qwen4Engine.from_gguf(cfg, verbose=True)
    runner = eng.get_runner(vk)
    dflash = runner.dflash
    k_choices = list(runner.dynamic_k_choices)
    need_sparse = int(runner.max_context) > (int(runner.qsa_top_k) + int(runner.qsa_kpool) - 1)
    tail_chunk = int(args.tail_chunk_size)
    if tail_chunk < 0:
      raise ValueError(f"--tail-chunk-size must be >= 0 (got {tail_chunk})")
    if tail_chunk > 0 and tail_chunk >= int(runner.chunk_size):
      raise ValueError(f"--tail-chunk-size ({tail_chunk}) must be strictly smaller than --chunk-size ({runner.chunk_size})")
    compact_m = 32
    prompt_ids = eng.encode("Write a Rust LRU cache.")

    def _is_rec(j: Any, rec_map: dict[int, Any]) -> bool:
      return j is not None and j.captured is not None and id(j) in rec_map

    def _find_verify_stoch(k_val: int, mode: str, rec_map: dict[int, Any]) -> Any | None:
      for (jk, jmode, _hp, jcm, _rdna), j in runner._verify_stoch_jits.items():
        if jk == k_val and jmode == mode and jcm == compact_m and _is_rec(j, rec_map):
          return j
      return None

    def _free_jit_scratch(*jits: Any) -> None:
      """Release linked HCQ intermediate scratch VRAM while keeping `_externs`/`var_vals`/`ret` intact for AOT export."""
      freed = 0
      for j in jits:
        if j is not None and getattr(j, "captured", None) is not None:
          if getattr(j.captured, "_linked", None) is not None or getattr(j.captured, "_copies", None):
            freed += 1
      if freed:
        try:
          Device[runner.dev].synchronize()
        except Exception:
          pass
        for j in jits:
          if j is not None and getattr(j, "captured", None) is not None:
            j.captured.free_intermediates()
        gc.collect()

    with AOTRecorder() as rec:
      # 1. Warm dense prefill, project_last, commit_prefill, primary draft/verify (stoch + greedy)
      _ = list(eng.generate_tokens(prompt_ids, max_tokens=8, temperature=1.0, top_p=0.95, top_k=20, n_draft=vk, seed=42))
      eng.reset()
      _ = list(eng.generate_tokens(prompt_ids, max_tokens=8, temperature=1.0, top_p=0.95, top_k=20, n_draft=vk, seed=43))

      eng.reset()
      _ = list(eng.generate_tokens(prompt_ids, max_tokens=8, temperature=0.0, n_draft=vk, seed=42))
      eng.reset()
      _ = list(eng.generate_tokens(prompt_ids, max_tokens=8, temperature=0.0, n_draft=vk, seed=43))

      # Release dense prefill's ~163 MiB + commit_prefill's ~14 MiB scratch VRAM before sparse prefill & multi-K capture!
      _free_jit_scratch(
        *runner._prefill_jits.values(),
        runner._project_last_jit,
        dflash._commit_jits.get(int(runner.chunk_size)),
        *runner._first_tok_jits.values(),
      )

      # 2. Explicitly capture sparse QSA prefill (`fast_qsa=False`, symbolic `nt` & `pos`) when max_context > 2051!
      if need_sparse:
        sp_chunk = int(runner.sparse_chunk_size)
        use_sp_var = sp_chunk < int(runner.chunk_size)
        t_len = int(runner.max_context) + int(runner.chunk_size)
        t_dummy = Tensor.ones(1, t_len, dtype=dtypes.int32, device=runner.tok_dev).contiguous().realize()
        sp_pos_base = int(runner.qsa_top_k) + 4
        sp_nts = [min(8, sp_chunk), min(16, sp_chunk), min(32, sp_chunk)]
        for rep, nt_val in enumerate(sp_nts):
          j_pre_sp = runner._prefill_jits.get((False, sp_chunk))
          if _is_rec(j_pre_sp, rec.by_jit):
            break
          pos_i = sp_pos_base + rep * 32
          sp_b = runner.v_prefill_pos.bind(pos_i)
          nt_b = (runner.v_prefill_toks_sparse if use_sp_var else runner.v_prefill_toks).bind(nt_val)
          _, aux_sp = runner.prefill_step(t_dummy[:, sp_b : sp_b + nt_b].contiguous(), pos_i, nt_val, eff_chunk=sp_chunk)
          if sp_chunk != int(runner.chunk_size):
            dflash.commit_context(aux_sp, start_pos=pos_i, n_commit=nt_val)
        # Release sparse prefill's ~163 MiB scratch VRAM before multi-K (K=3,5,7) capture!
        _free_jit_scratch(
          runner._prefill_jits.get((False, sp_chunk)),
          dflash._commit_jits.get(sp_chunk) if sp_chunk != int(runner.chunk_size) else None,
        )
        del t_dummy

      # 2b. Optional short-turn tail prefill (`tail_chunk < chunk_size`, e.g. 128) for fast short turns!
      if tail_chunk > 0:
        v_toks_tail = UOp.variable("toks", 1, tail_chunk)
        t_len_tail = int(runner.max_context) + int(runner.chunk_size)
        t_dummy_tail = Tensor.ones(1, t_len_tail, dtype=dtypes.int32, device=runner.tok_dev).contiguous().realize()
        tail_nts = [min(8, tail_chunk), min(16, tail_chunk), min(32, tail_chunk)]
        # 2b-i. Dense QSA tail prefill + commit_prefill_tail
        for rep, nt_val in enumerate(tail_nts):
          j_pre_t = runner._prefill_jits.get((True, tail_chunk))
          j_cp_t = dflash._commit_jits.get(tail_chunk)
          if _is_rec(j_pre_t, rec.by_jit) and _is_rec(j_cp_t, rec.by_jit):
            break
          pos_i = 16 + rep * 32
          sp_b = runner.v_prefill_pos.bind(pos_i)
          nt_b = v_toks_tail.bind(nt_val)
          _, aux_t = runner.prefill_step(t_dummy_tail[:, sp_b : sp_b + nt_b].contiguous(), pos_i, nt_val, eff_chunk=tail_chunk)
          dflash.commit_context(aux_t, start_pos=pos_i, n_commit=nt_val)
        _free_jit_scratch(
          runner._prefill_jits.get((True, tail_chunk)),
          dflash._commit_jits.get(tail_chunk),
        )
        # 2b-ii. Sparse QSA tail prefill (`pos + nt > 2051`) when max_context > 2051
        if need_sparse:
          sp_pos_base = int(runner.qsa_top_k) + 4
          for rep, nt_val in enumerate(tail_nts):
            j_pre_tsp = runner._prefill_jits.get((False, tail_chunk))
            if _is_rec(j_pre_tsp, rec.by_jit):
              break
            pos_i = sp_pos_base + rep * 32
            sp_b = runner.v_prefill_pos.bind(pos_i)
            nt_b = v_toks_tail.bind(nt_val)
            _ = runner.prefill_step(t_dummy_tail[:, sp_b : sp_b + nt_b].contiguous(), pos_i, nt_val, eff_chunk=tail_chunk)
          _free_jit_scratch(runner._prefill_jits.get((False, tail_chunk)))
        del t_dummy_tail

      # 3. Explicitly capture ALL K in dynamic_k_choices (draft, commit_decode, dense+sparse verify, rewinds)!
      params_t = runner.sample_params_buf.write([1.0, 20.0, 0.95])
      for k_opt in k_choices:
        # 3a. Draft stoch & greedy for k_opt
        for rep in range(3):
          if _is_rec(dflash._draft_stoch_jits.get(k_opt), rec.by_jit):
            break
          _ = dflash.draft_block_stochastic(1, pos=16 + rep * 4, temperature=1.0, rng_u=[0.5] * k_opt, verify_k=k_opt)
        for rep in range(3):
          if _is_rec(dflash._draft_greedy_jits.get(k_opt), rec.by_jit):
            break
          _ = dflash.draft_block_greedy(1, pos=16 + rep * 4, verify_k=k_opt)

        # 3b. Dense verify stoch & greedy for k_opt + commit_decode(k_opt + 1)
        aux_sample = None
        for rep in range(3):
          vs_j = _find_verify_stoch(k_opt, "fast", rec.by_jit)
          if vs_j is not None:
            break
          toks_v = runner._tok_verify_bufs[k_opt].write([1] * (k_opt + 1))
          vjit, _ = runner._get_verify_stoch_jit("fast", True, compact_m, verify_k=k_opt)
          out_vs = vjit(toks_v, params_t, runner._v_verify_pos_by_k[k_opt].bind(16 + rep * 4))
          aux_sample = out_vs[-1]
        for rep in range(3):
          if _is_rec(runner._verify_greedy_jits.get((k_opt, "fast")), rec.by_jit):
            break
          toks_v = runner._tok_verify_bufs[k_opt].write([1] * (k_opt + 1))
          vjit = runner._get_verify_greedy_jit("fast", verify_k=k_opt)
          _, aux_sample = vjit(toks_v, runner._v_verify_pos_by_k[k_opt].bind(16 + rep * 4))

        if aux_sample is None:
          aux_sample = Tensor.zeros(1, k_opt + 1, 5 * 2048, dtype=dflash.compute_dtype, device=runner.dev).contiguous().realize()
        for rep in range(3):
          if _is_rec(dflash._commit_jits.get(k_opt + 1), rec.by_jit):
            break
          dflash.commit_context(aux_sample, start_pos=16 + rep * 4, n_commit=min(rep + 1, k_opt + 1))

        # 3c. Sparse verify stoch & greedy for k_opt (`pos >= 2048`, 32K ctx!)
        if need_sparse:
          sp_v_base = int(runner.qsa_top_k) + 8
          for rep in range(3):
            if _find_verify_stoch(k_opt, "sparse", rec.by_jit) is not None:
              break
            pos_v = sp_v_base + rep * 5
            toks_v = runner._tok_verify_bufs[k_opt].write([1] * (k_opt + 1))
            tails = tuple(runner.v_verify_tails[j].bind((pos_v + j + 1) % runner.qsa_kpool) for j in range(k_opt + 1))
            vjit, _ = runner._get_verify_stoch_jit("sparse", True, compact_m, verify_k=k_opt)
            _ = vjit(toks_v, params_t, runner._v_verify_pos_by_k[k_opt].bind(pos_v), *tails)
          for rep in range(3):
            if _is_rec(runner._verify_greedy_jits.get((k_opt, "sparse")), rec.by_jit):
              break
            pos_v = sp_v_base + rep * 5
            toks_v = runner._tok_verify_bufs[k_opt].write([1] * (k_opt + 1))
            tails = tuple(runner.v_verify_tails[j].bind((pos_v + j + 1) % runner.qsa_kpool) for j in range(k_opt + 1))
            vjit = runner._get_verify_greedy_jit("sparse", verify_k=k_opt)
            _ = vjit(toks_v, runner._v_verify_pos_by_k[k_opt].bind(pos_v), *tails)

        # 3d. Rewind graphs for k_opt (`nk = 1..k_opt`)
        rb_k = runner._rollbacks[k_opt]
        for nk in range(1, k_opt + 1):
          for _ in range(3):
            j = rb_k._rewind_jits.get(nk)
            if _is_rec(j, rec.by_jit):
              break
            rb_k.rewind(nk)

        # Free this K's linked HCQ scratch (~25-55 MiB per K) before capturing the next K!
        _free_jit_scratch(
          dflash._draft_stoch_jits.get(k_opt),
          dflash._draft_greedy_jits.get(k_opt),
          dflash._commit_jits.get(k_opt + 1),
          _find_verify_stoch(k_opt, "fast", rec.by_jit),
          runner._verify_greedy_jits.get((k_opt, "fast")),
          _find_verify_stoch(k_opt, "sparse", rec.by_jit) if need_sparse else None,
          runner._verify_greedy_jits.get((k_opt, "sparse")) if need_sparse else None,
          *rb_k._rewind_jits.values(),
        )

      # 4. Optional T=8 & T=6 DDTree verification bundles (--tree-verify, staged _free_jit_scratch -> 0 MiB extra peak VRAM!)
      if args.tree_verify:
        from hcq_lab.rdna3_tree_kernels import (
          encode_commit_meta_u32, encode_tree_meta_u32, pack_commit_meta, pack_tree_meta_hl_dfs,
        )
        for t_sz, sample_parents, win_leaf in (
          (8, [-1, 0, 1, 2, 0, 4, 1, 2], 3),
          (6, [-1, 0, 1, 2, 0, 4], 3),
          (4, [-1, 0, 1, 0], 2),
        ):
          vk_t = t_sz - 1
          runner.ensure_tree_buffers(t_sz)
          # 4a. draft_tree_t{t_sz} (DFlash-2 K={vk_t} backbone + 1-WG DDTree selector -> io_df_tree_packed[_t6])
          for rep in range(3):
            if _is_rec(dflash._draft_tree_jits.get(t_sz), rec.by_jit):
              break
            _ = dflash.draft_tree_step(
              1, pos=16 + rep * 8, u_tree=[0.5] * vk_t, temp=1.0, T_tree=t_sz, verify_k=vk_t, return_tensor=True,
            )
          _free_jit_scratch(dflash._draft_tree_jits.get(t_sz))

          # 4b. Dense verify_tree_t{t_sz} + commit_decode_tree_t{t_sz} + commit_leaf_t{t_sz}
          tmeta_cap = pack_tree_meta_hl_dfs(sample_parents, T=t_sz)
          tm_u32 = encode_tree_meta_u32(tmeta_cap)
          cm_u32 = encode_commit_meta_u32(pack_commit_meta(tmeta_cap, win_leaf))
          assert runner.commit_meta_buf is not None
          cm_t = runner.commit_meta_buf.write(cm_u32)
          for rep in range(3):
            j_vt = runner._verify_tree_jits.get((t_sz, "fast", True, compact_m))
            j_cdt = dflash._commit_tree_jits.get(t_sz)
            j_cl = runner._commit_leaf_jits.get((t_sz, "fast"))
            if _is_rec(j_vt, rec.by_jit) and _is_rec(j_cdt, rec.by_jit) and _is_rec(j_cl, rec.by_jit):
              break
            pos_i = 16 + rep * 8
            _, aux_t = runner.verify_tree_step(
              [1 + rep] * t_sz, pos_i, tm_u32,
              T_tree=t_sz, temperature=1.0, top_k=20, top_p=0.95, sparse_qsa=False, compact_m=compact_m,
            )
            dflash.commit_decode_tree(aux_t, pos_i, cm_t)
            _ = runner.commit_leaf_step(pos_i, cm_u32, T_tree=t_sz, sparse_qsa=False)
          _free_jit_scratch(
            runner._verify_tree_jits.get((t_sz, "fast", True, compact_m)),
            dflash._commit_tree_jits.get(t_sz),
            runner._commit_leaf_jits.get((t_sz, "fast")),
          )

          # 4c. Sparse verify_tree_sparse_t{t_sz} + commit_leaf_sparse_t{t_sz} (when max_context > 2051)
          if need_sparse:
            sp_pos_base = int(runner.qsa_top_k) + 4
            for rep in range(3):
              j_vt_sp = runner._verify_tree_jits.get((t_sz, "sparse", True, compact_m))
              j_cl_sp = runner._commit_leaf_jits.get((t_sz, "sparse"))
              if _is_rec(j_vt_sp, rec.by_jit) and _is_rec(j_cl_sp, rec.by_jit):
                break
              pos_i = sp_pos_base + rep * 8
              _ = runner.verify_tree_step(
                [1 + rep] * t_sz, pos_i, tm_u32,
                T_tree=t_sz, temperature=1.0, top_k=20, top_p=0.95, sparse_qsa=True, compact_m=compact_m,
              )
              _ = runner.commit_leaf_step(pos_i, cm_u32, T_tree=t_sz, sparse_qsa=True)
            _free_jit_scratch(
              runner._verify_tree_jits.get((t_sz, "sparse", True, compact_m)),
              runner._commit_leaf_jits.get((t_sz, "sparse")),
            )
    def _rec_pair(j: Any) -> tuple[UOp, Any] | None:
      return (rec.by_jit[id(j)].linear, j.captured) if _is_rec(j, rec.by_jit) else None

    pre_jit = runner._prefill_jits.get((True, int(runner.chunk_size)))
    if not _is_rec(pre_jit, rec.by_jit):
      pre_jit = next((j for (fq, _), j in runner._prefill_jits.items() if fq and _is_rec(j, rec.by_jit)), None)
    pre_sp_jit = runner._prefill_jits.get((False, int(runner.sparse_chunk_size))) if need_sparse else None
    proj_jit = runner._project_last_jit
    cp_jit = dflash._commit_jits.get(int(runner.chunk_size))
    cps_jit = (
      dflash._commit_jits.get(int(runner.sparse_chunk_size))
      if (need_sparse and int(runner.sparse_chunk_size) != int(runner.chunk_size))
      else None
    )
    pre_tail_jit = runner._prefill_jits.get((True, tail_chunk)) if tail_chunk > 0 else None
    pre_tail_sp_jit = runner._prefill_jits.get((False, tail_chunk)) if (tail_chunk > 0 and need_sparse) else None
    cpt_jit = dflash._commit_jits.get(tail_chunk) if tail_chunk > 0 else None

    def _collect_k(k_val: int) -> dict[str, Any]:
      rb_k = runner._rollbacks[k_val]
      rew = {nk: _rec_pair(rb_k._rewind_jits.get(nk)) for nk in range(1, k_val + 1)}
      rew_clean = {nk: p_r for nk, p_r in rew.items() if p_r is not None}
      return {
        "draft_stoch": _rec_pair(dflash._draft_stoch_jits.get(k_val)),
        "draft_greedy": _rec_pair(dflash._draft_greedy_jits.get(k_val)),
        "commit_decode": _rec_pair(dflash._commit_jits.get(k_val + 1)),
        "verify_stoch": _rec_pair(_find_verify_stoch(k_val, "fast", rec.by_jit)),
        "verify_greedy": _rec_pair(runner._verify_greedy_jits.get((k_val, "fast"))),
        "verify_sparse_stoch": _rec_pair(_find_verify_stoch(k_val, "sparse", rec.by_jit)) if need_sparse else None,
        "verify_sparse_greedy": _rec_pair(runner._verify_greedy_jits.get((k_val, "sparse"))) if need_sparse else None,
        "rewinds": rew_clean,
      }

    primary_k = _collect_k(vk)
    extra_k_map = {ek: _collect_k(ek) for ek in k_choices if ek != vk}

    for nm, pair in [
      ("prefill", _rec_pair(pre_jit)),
      ("project_last", _rec_pair(proj_jit)),
      ("commit_prefill", _rec_pair(cp_jit)),
      ("commit_decode", primary_k["commit_decode"]),
      ("draft_stoch", primary_k["draft_stoch"]),
      ("verify_stoch", primary_k["verify_stoch"]),
    ]:
      assert pair is not None, f"DFlash-2 export missing required {nm} JIT! recorded={len(rec.by_jit)}"
    if need_sparse:
      assert _rec_pair(pre_sp_jit) is not None, f"32K export missing prefill_sparse JIT! keys={list(runner._prefill_jits.keys())}"
      assert primary_k["verify_sparse_stoch"] is not None, f"32K export missing verify_sparse_stoch K={vk} JIT!"
    if tail_chunk > 0:
      assert _rec_pair(pre_tail_jit) is not None, f"Tail export missing prefill_tail (chunk={tail_chunk}) JIT! keys={list(runner._prefill_jits.keys())}"
      assert _rec_pair(cpt_jit) is not None, f"Tail export missing commit_prefill_tail (chunk={tail_chunk}) JIT! keys={list(dflash._commit_jits.keys())}"
      if need_sparse:
        assert _rec_pair(pre_tail_sp_jit) is not None, f"32K tail export missing prefill_tail_sparse (chunk={tail_chunk}) JIT! keys={list(runner._prefill_jits.keys())}"
    for ek, ek_rec in extra_k_map.items():
      for nm in ("draft_stoch", "commit_decode", "verify_stoch"):
        assert ek_rec[nm] is not None, f"Dynamic-K export missing {nm} for K={ek}!"
      if need_sparse:
        assert ek_rec["verify_sparse_stoch"] is not None, f"Dynamic-K 32K export missing verify_sparse_stoch for K={ek}!"

    tree_recs_map: dict[str, Any] | None = None
    tree_t6_recs_map: dict[str, Any] | None = None
    tree_t4_recs_map: dict[str, Any] | None = None
    if args.tree_verify:
      def _collect_tree(t_sz: int) -> dict[str, Any]:
        rm = {
          "draft_tree": _rec_pair(dflash._draft_tree_jits.get(t_sz)),
          "verify_tree": _rec_pair(runner._verify_tree_jits.get((t_sz, "fast", True, compact_m))),
          "verify_tree_sparse": _rec_pair(runner._verify_tree_jits.get((t_sz, "sparse", True, compact_m))) if need_sparse else None,
          "commit_leaf": _rec_pair(runner._commit_leaf_jits.get((t_sz, "fast"))),
          "commit_leaf_sparse": _rec_pair(runner._commit_leaf_jits.get((t_sz, "sparse"))) if need_sparse else None,
          "commit_decode_tree": _rec_pair(dflash._commit_tree_jits.get(t_sz)),
        }
        for tnm in ("draft_tree", "verify_tree", "commit_leaf", "commit_decode_tree"):
          assert rm[tnm] is not None, f"--tree-verify export missing required {tnm} (T={t_sz}) JIT!"
        if need_sparse:
          for tnm in ("verify_tree_sparse", "commit_leaf_sparse"):
            assert rm[tnm] is not None, f"--tree-verify 32K export missing required {tnm} (T={t_sz}) JIT!"
        return rm
      tree_recs_map = _collect_tree(8)
      tree_t6_recs_map = _collect_tree(6)
      tree_t4_recs_map = _collect_tree(4)

    eng_json = export_dflash2_from_qwen4_engine(
      eng, args.out_dir, args.gguf,
      runner=runner,
      prefill_rec=_rec_pair(pre_jit),
      project_last_rec=_rec_pair(proj_jit),
      commit_prefill_rec=_rec_pair(cp_jit),
      commit_decode_rec=primary_k["commit_decode"],
      draft_stoch_rec=primary_k["draft_stoch"],
      verify_stoch_rec=primary_k["verify_stoch"],
      draft_greedy_rec=primary_k["draft_greedy"],
      verify_greedy_rec=primary_k["verify_greedy"],
      rewind_recs=primary_k["rewinds"],
      prefill_sparse_rec=_rec_pair(pre_sp_jit),
      commit_prefill_sparse_rec=_rec_pair(cps_jit),
      prefill_tail_rec=_rec_pair(pre_tail_jit),
      prefill_tail_sparse_rec=_rec_pair(pre_tail_sp_jit),
      commit_prefill_tail_rec=_rec_pair(cpt_jit),
      tail_chunk_size=tail_chunk,
      verify_sparse_stoch_rec=primary_k["verify_sparse_stoch"],
      verify_sparse_greedy_rec=primary_k["verify_sparse_greedy"],
      extra_k_recs=extra_k_map or None,
      tree_recs=tree_recs_map,
      tree_t6_recs=tree_t6_recs_map,
      tree_t4_recs=tree_t4_recs_map,
      dynamic_k=tuple(k_choices),
      dynamic_k_thresh=args.dynamic_k_thresh,
      n_draft=vk,
      compact_m=compact_m,
      exl3_dir=args.exl3_dir,
    )
    dt = time.perf_counter() - t0
    k_str = ",".join(str(x) for x in k_choices)
    print(
      f"[export_live_qwen4_aot] Live 40L DFlash-2 K=[{k_str}] ctx={args.max_context} kv={args.kv_device} "
      f"chunk={runner.chunk_size}/{runner.sparse_chunk_size} tail={tail_chunk} tree={int(bool(args.tree_verify))} export complete in {dt:.1f}s -> {args.out_dir}",
      flush=True,
    )
    print(json.dumps(eng_json["sub_stats"], indent=2), flush=True)
    return

  if args.live:
    t0 = time.perf_counter()
    from engine import EngineConfig, Qwen4Engine
    cfg = EngineConfig(
      model_path=args.gguf,
      max_context=args.max_context,
      vram_budget_mb=args.vram_budget_mb,
      kv_device=args.kv_device,
      chunk_size=args.chunk_size,
      n_draft=(args.verify_k if args.verify_k is not None else args.drafts),
      exl3_dir=args.exl3_dir,
    )
    eng = Qwen4Engine.from_exl3(cfg, verbose=True) if args.exl3_dir else Qwen4Engine.from_gguf(cfg, verbose=True)
    runner = eng.get_runner(args.drafts)
    prompt_ids = eng.encode("Write a Rust LRU cache.")
    # Run 2 short sessions under AOTRecorder so prefill_jits, draft_all_jits, verify_jits,
    # AND all step_len=1..K+1 draft + n_keep=1..K rewind TinyJits complete JIT capture (call #2)!
    with AOTRecorder() as rec:
      _ = list(eng.generate_tokens(prompt_ids, max_tokens=6, n_draft=args.drafts))
      eng.reset()
      _ = list(eng.generate_tokens(prompt_ids, max_tokens=6, n_draft=args.drafts))
      # Explicitly warm & capture any missing draft step_len (1..K+1) and rewind (1..K) TinyJits!
      h_dummy = Tensor.zeros(
        1, args.drafts + 1, eng.mtp_head.hc, eng.mtp_head.dim, dtype=dtypes.float32, device=runner.dev
      ).contiguous().realize()
      for sl in range(1, args.drafts + 2):
        for rep in range(3):
          j = runner.draft_all_jits.get((sl, True, False))
          if j is not None and j.captured is not None and id(j) in rec.by_jit:
            break
          _ = runner.draft_all_greedy([1] * sl, h_dummy, 8 + rep, 8 + rep + sl - 1).tolist()
      for nk in range(1, args.drafts + 1):
        for rep in range(3):
          j = runner.rollback._rewind_jits.get(nk)
          if j is not None and j.captured is not None and id(j) in rec.by_jit:
            break
          runner.rollback.rewind(nk)

    pre_jit = next((j for j in runner.prefill_jits.values() if j.captured is not None and id(j) in rec.by_jit), None)
    ver_jit = next((j for j in runner.verify_jits.values() if j.captured is not None and id(j) in rec.by_jit), None)
    draft_by_sl: dict[int, tuple[UOp, Any]] = {}
    for sl in range(1, args.drafts + 2):
      j = runner.draft_all_jits.get((sl, True, False))
      if j is not None and j.captured is not None and id(j) in rec.by_jit:
        draft_by_sl[sl] = (rec.by_jit[id(j)].linear, j.captured)
    if 1 not in draft_by_sl:
      drf_any = next((j for j in runner.draft_all_jits.values() if j.captured is not None and id(j) in rec.by_jit), None)
      if drf_any is not None:
        draft_by_sl[1] = (rec.by_jit[id(drf_any)].linear, drf_any.captured)
    rewind_by_nk: dict[int, tuple[UOp, Any]] = {}
    for nk in range(1, args.drafts + 1):
      j = runner.rollback._rewind_jits.get(nk)
      if j is not None and j.captured is not None and id(j) in rec.by_jit:
        rewind_by_nk[nk] = (rec.by_jit[id(j)].linear, j.captured)

    assert 1 in draft_by_sl and ver_jit is not None, (
      f"failed to capture draft/verify TinyJits: pre={len(runner.prefill_jits)} drf={list(draft_by_sl.keys())} "
      f"ver={len(runner.verify_jits)} rew={list(rewind_by_nk.keys())} recorded_jits={len(rec.by_jit)}"
    )
    print(
      f"[export_live_qwen4_aot] Captured graphs: prefill={pre_jit is not None} draft_lens={sorted(draft_by_sl.keys())} "
      f"verify=True rewinds={sorted(rewind_by_nk.keys())}",
      flush=True,
    )

    eng_json = export_from_qwen4_engine(
      eng, args.out_dir, args.gguf,
      runner=runner,
      prefill_rec=(rec.by_jit[id(pre_jit)].linear, pre_jit.captured) if pre_jit is not None else None,
      draft_rec=draft_by_sl[1],
      extra_draft_recs={k: v for k, v in draft_by_sl.items() if k != 1},
      verify_rec=(rec.by_jit[id(ver_jit)].linear, ver_jit.captured),
      rewind_recs=rewind_by_nk,
      n_draft=args.drafts,
      exl3_dir=args.exl3_dir,
    )
    dt = time.perf_counter() - t0
    print(f"[export_live_qwen4_aot] Live 40L export complete in {dt:.1f}s -> {args.out_dir}", flush=True)
    print(json.dumps(eng_json["sub_stats"], indent=2), flush=True)
    return

  ap.print_help()


if __name__ == "__main__":
  main()
