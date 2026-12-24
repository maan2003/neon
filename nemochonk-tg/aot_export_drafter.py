#!/usr/bin/env python3
"""NemoChonk DFlash-2 (B-Line DBlaze-V2) AOT Bundle Exporter -> Zero-Python `nemochonk-rs`.

Captures the DBlaze-V2 speculative drafter `@TinyJit` HCQ2 subgraphs onto `AMD:0`:
  - `draft_tree_t{T}` (default `T=8`, `eff_k=7`, `eff_bsz=8`, `max_branch=4`, `greedy=True`,
    `Q5_K` v3 + `64K` shortlist EXL3 `lm_head` + 1-WG GPU Heavy-Light DFS DDTree selector)
  - `commit_ctx_t{1,2,4,6,8}` (linear context commit & prefill chunks reading `taps_io_t{T}`)
  - `commit_tree_t{2,4,6,8}` (arbitrary DDTree accepted-path gather + scatter commit)

Memory & binding design (zero redundant multi-hundred-MB copies):
  1. Target `embed_tokens` (`trellis`, `signs`) -> `safetensors_binding` (ZERO duplicate 610 MB file;
     deduplicated directly inside `nemochonk-rs`'s `SharedGraphMemory`!).
  2. Target `lm_head`:
     - ALWAYS binds the full target `lm_head` (`trellis`, `suh`, `svh`) via `safetensors_binding`
       matching `aot_export_nemochonk.py` byte-for-byte -> deduplicated directly inside
       `nemochonk-rs`'s `SharedGraphMemory` to **0 MiB extra VRAM** and 0 duplicate `.bin` files!
     - When `--vocab-shortlist > 0` (e.g. `65536`, `98304`, `131072`, any 128-aligned prefix),
       `exl3_dense_decode(..., full_out_features=vocab_size, shortlist_prefix=sl, special_base=0)`
       evaluates only `[0..sl)` directly from the shared full `lm_head`!
  3. Drafter weights (`q5`/`q4_1`/`q8`/`fp16` packed linears, norms, conv base kernels,
     `selector_hidden_proj`, `inv_freq`) + pinned host codebooks (`predecessor_codebook`,
     `successor_codebook`) -> raw `.bin` files in `<out_dir>/drafter/weights/` via `file_binding`
     (loaded with 8 MiB `pread` by `nemochonk-rs/src/runner.rs`!).
  4. Shared runtime slots (`df_kv_k_0..4`, `df_kv_v_0..4`, `df_kv_pos`, `df_anchor`, `df_temp`,
     `df_u_{T-1}`, `df_packed_out_t{T}`, `df_commit_sp`, `df_commit_nc`, `df_commit_meta`, and
     zero-copy shared target `taps_io_t{T}`) -> described in `<out_dir>/drafter/drafter.json`.

Usage on `no-plastic` (live AMD:0 gfx1102):
  DEV=KFD+AMD PYTHONPATH=~/src/qwen4-tg/tinygrad:~/src/qwen4-tg:~/src/nemochonk-tg \\
    python3 aot_export_drafter.py \\
      --model-dir ~/models/nemochonk-95b-exl3-3.12bpw \\
      --drafter-dir ~/models/nemochonk-dblaze-v2/hf-dflash2-v2-step4000 \\
      --out-dir ~/models/nemochonk-aot-bundle \\
      --drafter-quant q5 \\
      --vocab-shortlist 65536 \\
      --tree-size 8 \\
      --commit-sizes 1,2,4,6,8

Local dry-run / plan check (zero GPU, works without tinygrad):
  python3 aot_export_drafter.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_QWEN4_TG = _THIS_DIR.parent / "qwen4-tg"
for _p in (str(_QWEN4_TG / "tinygrad"), str(_QWEN4_TG), str(_THIS_DIR)):
  if Path(_p).exists() and _p not in sys.path:
    sys.path.insert(0, _p)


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


def _read_buffer_bytes(buf: Any) -> bytes:
  """Read raw bytes from a TinyGrad Buffer (supports both host-pinned and VRAM buffers)."""
  try:
    host_obj = getattr(buf, "host", None)
  except Exception:
    host_obj = None
  mv = getattr(host_obj, "mv", None) if host_obj is not None else None
  if mv is not None:
    return bytes(mv.cast("B")[: int(buf.nbytes)])
  from tinygrad import Tensor, UOp, dtypes
  return bytes(Tensor(UOp.from_buffer(buf, dtypes.uint8)).to("CPU").realize().data().cast("B")[: int(buf.nbytes)])


class DrafterBufferRegistry:
  """Maps TinyGrad Buffer / UOp identities to `safetensors_binding`, `file_binding`, or `runtime_slot`."""

  def __init__(self, weights_dir: Path, device_map: dict[str, str] | None = None) -> None:
    self.weights_dir = weights_dir
    self.device_map = device_map or {}
    self.st_by_buf: dict[int, dict[str, Any]] = {}
    self.st_by_uop: dict[Any, dict[str, Any]] = {}
    self.fb_by_buf: dict[int, dict[str, Any]] = {}
    self.fb_by_uop: dict[Any, dict[str, Any]] = {}
    self.fb_host_override: dict[int, bool] = {}
    self.slot_by_buf: dict[int, dict[str, Any]] = {}
    self.slot_by_uop: dict[Any, dict[str, Any]] = {}
    self.shared_slot_specs: dict[str, dict[str, Any]] = {}
    self.saved_weight_files: dict[str, int] = {}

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
    transform: str = "none",
    dst_dtype: str | None = None,
  ) -> None:
    buf, uop = self._extract(tensor_obj)
    if buf is None and uop is None:
      return
    dst_dt = dst_dtype or (_dtype_to_st_tag(tensor_obj.dtype) if hasattr(tensor_obj, "dtype") else entry.dtype)
    nbytes = int(tensor_obj.nbytes()) if hasattr(tensor_obj, "nbytes") and callable(tensor_obj.nbytes) else int(entry.nbytes)
    meta = {
      "tensor": entry.name,
      "shard": Path(entry.shard_path).name,
      "byte_offset": 0,
      "nbytes": nbytes,
      "src_dtype": str(entry.dtype),
      "dst_dtype": dst_dt,
      "transform": transform,
    }
    if buf is not None:
      self.st_by_buf[id(buf)] = meta
    if uop is not None:
      self.st_by_uop[uop] = meta

  def register_file_weight(
    self,
    name: str,
    *objs: Any,
    force_host: bool | None = None,
  ) -> int:
    """Dump raw bytes of a realized drafter weight tensor to `weights/<name>.bin` and bind all aliases."""
    self.weights_dir.mkdir(parents=True, exist_ok=True)
    primary_buf = None
    extracted: list[tuple[Any | None, Any | None]] = []
    for obj in objs:
      buf, uop = self._extract(obj)
      if buf is not None or uop is not None:
        extracted.append((buf, uop))
        if primary_buf is None and buf is not None:
          primary_buf = buf
    if primary_buf is None:
      return 0

    raw = _read_buffer_bytes(primary_buf)
    rel_path = f"weights/{name}.bin"
    out_path = self.weights_dir / f"{name}.bin"
    out_path.write_bytes(raw)
    self.saved_weight_files[rel_path] = len(raw)

    fb_meta = {
      "path": rel_path,
      "offset": 0,
      "nbytes": len(raw),
    }
    for buf, uop in extracted:
      if buf is not None:
        self.fb_by_buf[id(buf)] = fb_meta
        if force_host is not None:
          self.fb_host_override[id(buf)] = bool(force_host)
      if uop is not None:
        self.fb_by_uop[uop] = fb_meta
    return len(raw)

  def register_quant_linear(self, name: str, lin: Any) -> int:
    if lin is None:
      return 0
    tot = 0
    if lin.packed is not None:
      tot += self.register_file_weight(name, lin.packed)
    if getattr(lin, "w_d", None) is not None:
      tot += self.register_file_weight(f"{name}_wd", lin.w_d)
    if tot > 0:
      return tot
    if lin.weight is not None:
      return self.register_file_weight(name, lin.weight)
    return 0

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

  def lookup_file_binding(self, u: Any) -> tuple[dict[str, Any] | None, bool | None]:
    ub = u.base
    b = _safe_uop_buffer(ub)
    fb = self.fb_by_uop.get(ub) or (self.fb_by_buf.get(id(b)) if b is not None else None)
    host_ov = self.fb_host_override.get(id(b)) if b is not None else None
    return fb, host_ov

  def lookup_slot(self, u: Any) -> dict[str, Any] | None:
    ub = u.base
    b = _safe_uop_buffer(ub)
    return self.slot_by_uop.get(ub) or (self.slot_by_buf.get(id(b)) if b is not None else None)


def _load_minimal_target(model_dir: str | Path, vdev: str, *, embed_host: bool = True) -> tuple[Any, Any]:
  """Load ONLY target `embed_tokens` (host-pinned EXL3 K=6) + `lm_head` (EXL3 K=4) for fast drafter export."""
  from tinygrad import Device, dtypes
  from exl3_model import Exl3TokenEmbedding, _bytes_to_device_tensor
  from nemochonk_model import _upload_exl3_linear
  from nemochonk_safetensors import load_nemochonk_exl3_spec, open_embed_cpu_table

  t0 = time.perf_counter()
  spec = load_nemochonk_exl3_spec(model_dir, load_expert_refs=False)
  cfg = spec.config
  dev_c = vdev if vdev.startswith("NULL") else Device.canonicalize(vdev)

  emb_t = _bytes_to_device_tensor(
    spec.store.get_view(spec.embed_trellis.name),
    spec.embed_trellis.shape,
    dtypes.uint16,
    dev_c,
    host_pinned=(embed_host and not dev_c.startswith("NULL")),
  )
  emb_s = _bytes_to_device_tensor(
    spec.store.get_view(spec.embed_signs.name),
    spec.embed_signs.shape,
    dtypes.float16,
    dev_c,
    host_pinned=(embed_host and not dev_c.startswith("NULL")),
  )
  embed_tokens = Exl3TokenEmbedding(
    trellis=emb_t,
    signs=emb_s,
    vocab_size=cfg.vocab_size,
    groups=spec.embed_groups,
    group_dim=256,
    k_bits=spec.embed_k_bits,
    out_device=dev_c,
    cpu_table=open_embed_cpu_table(spec),
  )
  lm_head = _upload_exl3_linear(spec, spec.lm_head, dev_c, out_fp16=False)

  class _MinimalTarget:
    pass

  target = _MinimalTarget()
  target.config = cfg
  target.embed_tokens = embed_tokens
  target.lm_head = lm_head
  target.target_layer_ids = (4, 12, 20, 28, 36)
  target.tap_mode = "stream_mean"
  print(
    f"[aot_export_drafter] Loaded minimal target (embed_tokens host={embed_host} + lm_head) in {time.perf_counter() - t0:.2f}s",
    flush=True,
  )
  return target, spec


def _index_drafter_buffers(
  drafter: Any,
  target: Any,
  target_spec: Any,
  weights_dir: Path,
  device_map: dict[str, str],
  tree_size: int,
  commit_meta_buf: Any,
) -> DrafterBufferRegistry:
  """Save all drafter weights/codebooks/shortlist slices to `.bin` and register all slots & target bindings."""
  reg = DrafterBufferRegistry(weights_dir=weights_dir, device_map=device_map)
  vdev = drafter.device

  # 1. Shared target embed_tokens via safetensors_binding (ZERO duplicate 610 MB file!)
  reg.register_safetensors(target.embed_tokens.trellis, target_spec.embed_trellis, transform="none")
  reg.register_safetensors(target.embed_tokens.signs, target_spec.embed_signs, transform="none")

  # 2. Target lm_head OR drafter-only Q4_0 WMMA shortlist lm_head
  if getattr(drafter, "_q40_lm_head", None) is not None:
    w_q, w_d, vmap, _ = drafter._q40_lm_head
    reg.register_file_weight("q40_lm_head_wq", w_q)
    reg.register_file_weight("q40_lm_head_wd", w_d)
    reg.register_file_weight("q40_lm_head_vmap", vmap)
  else:
    reg.register_safetensors(target.lm_head.trellis, target_spec.lm_head.trellis, transform="none")
    reg.register_safetensors(target.lm_head.suh, target_spec.lm_head.suh, transform="none")
    reg.register_safetensors(target.lm_head.svh, target_spec.lm_head.svh, transform="none")

  # 3. Drafter top-level weights & constants -> file_binding
  reg.register_quant_linear("fc", drafter.fc)
  reg.register_file_weight("hidden_norm", drafter.hidden_norm)
  reg.register_file_weight("norm", drafter.norm)
  reg.register_file_weight("inv_freq", drafter.inv_freq)
  reg.register_quant_linear("selector_hidden_proj", drafter.selector_hidden_proj)

  # 4. Pinned host codebooks (BF16 256 MiB OR int8+f32 129 MiB, host=True -> 0 MiB VRAM!) -> file_binding
  cb_is_host = (drafter.codebooks_device == "host")
  if getattr(drafter, "_cb_i8", None) is not None:
    p_i8, p_sc, s_i8, s_sc = drafter._cb_i8
    hb = getattr(drafter, "_host_bufs", [])
    reg.register_file_weight("pred_cb_i8", p_i8, *(hb[0:1] if len(hb) >= 4 else ()), force_host=cb_is_host)
    reg.register_file_weight("pred_cb_sc", p_sc, *(hb[1:2] if len(hb) >= 4 else ()), force_host=cb_is_host)
    reg.register_file_weight("succ_cb_i8", s_i8, *(hb[2:3] if len(hb) >= 4 else ()), force_host=cb_is_host)
    reg.register_file_weight("succ_cb_sc", s_sc, *(hb[3:4] if len(hb) >= 4 else ()), force_host=cb_is_host)
  else:
    pred_objs = [drafter._pred_cb_u16, drafter.predecessor_codebook]
    succ_objs = [drafter._succ_cb_u16, drafter.successor_codebook]
    if len(getattr(drafter, "_host_bufs", [])) >= 2:
      pred_objs.append(drafter._host_bufs[0])
      succ_objs.append(drafter._host_bufs[1])
    reg.register_file_weight("predecessor_codebook", *pred_objs, force_host=cb_is_host)
    reg.register_file_weight("successor_codebook", *succ_objs, force_host=cb_is_host)

  # 5. Per-layer drafter weights -> file_binding
  for li, layer in enumerate(drafter.layers):
    p = f"layer{li}"
    reg.register_file_weight(f"{p}_input_layernorm", layer.input_layernorm)
    reg.register_file_weight(f"{p}_post_attention_layernorm", layer.post_attention_layernorm)
    reg.register_file_weight(f"{p}_q_norm", layer.q_norm)
    reg.register_file_weight(f"{p}_k_norm", layer.k_norm)

    for cname, conv in (("attn_conv", layer.attention_conv), ("mlp_conv", layer.mlp_conv)):
      reg.register_quant_linear(f"{p}_{cname}_kproj", conv.kernel_proj)
      reg.register_file_weight(f"{p}_{cname}_base_kernel", conv.base_kernel)
      reg.register_file_weight(f"{p}_{cname}_base0_f32", conv.base0_f32)
      reg.register_file_weight(f"{p}_{cname}_base1_f32", conv.base1_f32)

    reg.register_quant_linear(f"{p}_qkv_proj", layer.qkv_proj)
    # Only write separate kv_proj when it owns its own buffer (e.g. quantized contiguous slice)
    if layer.kv_proj is not None:
      kv_b, _ = reg._extract(layer.kv_proj.packed if layer.kv_proj.packed is not None else layer.kv_proj.weight)
      qkv_b, _ = reg._extract(layer.qkv_proj.packed if layer.qkv_proj.packed is not None else layer.qkv_proj.weight)
      if kv_b is not None and (qkv_b is None or id(kv_b) != id(qkv_b)):
        reg.register_quant_linear(f"{p}_kv_proj", layer.kv_proj)
    reg.register_quant_linear(f"{p}_o_proj", layer.o_proj)
    reg.register_quant_linear(f"{p}_gate_up_proj", layer.gate_up_proj)
    reg.register_quant_linear(f"{p}_down_proj", layer.down_proj)

  # 6. Persistent drafter KV cache ring buffers (VramRebar cpu_access=True for instant reset())
  for li, ck in enumerate(drafter.cache_k):
    reg.register_slot(
      ck, f"df_kv_k_{li}", "df_kv_k", vdev, int(ck.nbytes()),
      host=False, uncached=False, cpu_access=True, layer=li,
    )
  for li, cv in enumerate(drafter.cache_v):
    reg.register_slot(
      cv, f"df_kv_v_{li}", "df_kv_v", vdev, int(cv.nbytes()),
      host=False, uncached=False, cpu_access=True, layer=li,
    )
  reg.register_slot(
    drafter.cache_pos, "df_kv_pos", "df_kv_pos", vdev, int(drafter.cache_pos.nbytes()),
    host=False, uncached=False, cpu_access=True,
  )

  # 7. Pre-register host scalar input slots so drafter.json marks them host+uncached+cpu_access
  u_len = tree_size - 1
  reg.register_slot_spec(name="df_anchor", kind="df_anchor", device=vdev, size_bytes=4, host=True, uncached=True, cpu_access=True)
  reg.register_slot_spec(name="df_temp", kind="df_temp", device=vdev, size_bytes=4, host=True, uncached=True, cpu_access=True)
  reg.register_slot_spec(name=f"df_u_{u_len}", kind="df_u", device=vdev, size_bytes=u_len * 4, host=True, uncached=True, cpu_access=True)
  reg.register_slot_spec(name="df_commit_sp", kind="df_commit_sp", device=vdev, size_bytes=4, host=True, uncached=True, cpu_access=True)
  reg.register_slot_spec(name="df_commit_nc", kind="df_commit_nc", device=vdev, size_bytes=4, host=True, uncached=True, cpu_access=True)
  reg.register_slot_spec(
    name="df_commit_meta", kind="df_commit_meta", device=vdev,
    size_bytes=int(commit_meta_buf.tensor.nbytes()), host=True, uncached=True, cpu_access=True,
  )

  return reg


def _annotate_and_save_manifest(
  sub_dir: Path,
  manifest: dict[str, Any],
  captured_jit: Any,
  reg: DrafterBufferRegistry,
  *,
  input_slot_names: dict[int, tuple[str, str]] | None = None,
  output_slot_names: dict[int, tuple[str, str, bool]] | None = None,
  shared_kernels_dir: Path | None = None,
) -> dict[str, Any]:
  """Annotate every buffer in `manifest` with `runtime_slot`, `file_binding`, `safetensors_binding`, or `init_file`."""
  input_slot_names = input_slot_names or {}
  output_slot_names = output_slot_names or {}

  n_inputs = len(captured_jit.expected_input_info) if captured_jit is not None else 0
  init_dir = sub_dir / "init_data"
  out_id_to_idx = {bid: oi for oi, bid in enumerate(manifest.get("output_buf_ids", []))}

  for b in manifest["buffers"]:
    bid = b["id"]
    kind = b["kind"]
    slot = b["slot"]

    # 1. Explicit input slot mapping
    if kind == "input" and slot in input_slot_names:
      sname, skind = input_slot_names[slot]
      b["role"] = f"slot:{sname}"
      b["runtime_slot"] = {"kind": skind, "name": sname, "shared": True}
      if sname not in reg.shared_slot_specs:
        reg.register_slot_spec(
          name=sname, kind=skind, device=b["device"], size_bytes=b["size_bytes"],
          host=b["host"], uncached=b["uncached"], cpu_access=b["cpu_access"],
        )
      else:
        reg.shared_slot_specs[sname]["size_bytes"] = max(
          int(reg.shared_slot_specs[sname]["size_bytes"]), int(b["size_bytes"])
        )
      continue

    # 2. Explicit output slot mapping
    if bid in out_id_to_idx and out_id_to_idx[bid] in output_slot_names:
      sname, skind, need_cpu = output_slot_names[out_id_to_idx[bid]]
      b["role"] = f"slot:{sname}"
      b["runtime_slot"] = {"kind": skind, "name": sname, "shared": True}
      if sname not in reg.shared_slot_specs:
        reg.register_slot_spec(
          name=sname, kind=skind, device=b["device"], size_bytes=b["size_bytes"],
          host=b["host"], uncached=b["uncached"], cpu_access=(b["cpu_access"] or need_cpu),
        )
      else:
        reg.shared_slot_specs[sname]["size_bytes"] = max(
          int(reg.shared_slot_specs[sname]["size_bytes"]), int(b["size_bytes"])
        )
        if need_cpu:
          reg.shared_slot_specs[sname]["cpu_access"] = True
      continue

    # 3. Held persistent buffers -> runtime_slot | file_binding | safetensors_binding | init_data
    if kind == "held" and captured_jit is not None:
      hidx = slot - n_inputs
      if 0 <= hidx < len(captured_jit._externs):
        hu = captured_jit._externs[hidx]
        rs = reg.lookup_slot(hu)
        if rs is not None:
          b["role"] = f"slot:{rs['name']}"
          b["runtime_slot"] = dict(rs)
          continue
        fb, host_ov = reg.lookup_file_binding(hu)
        if fb is not None:
          b["role"] = f"file:{fb['path']}"
          b["file_binding"] = dict(fb)
          if host_ov is not None:
            b["host"] = bool(host_ov)
            if host_ov:
              b["cpu_access"] = True
          continue
        sb = reg.lookup_safetensors(hu)
        if sb is not None:
          b["role"] = f"st:{sb['tensor']}"
          b["safetensors_binding"] = dict(sb)
          continue
        # Fallback for tiny derived constants (e.g. mask_tail, ar_t, ar_step, cos_id/sin_id <= 4 MiB)
        if bid not in out_id_to_idx:
          buf_obj = _safe_uop_buffer(hu)
          if buf_obj is not None and b["size_bytes"] <= 4 * 1024 * 1024:
            try:
              raw = _read_buffer_bytes(buf_obj)
              init_dir.mkdir(parents=True, exist_ok=True)
              rel = f"init_data/buf_{bid}.bin"
              (sub_dir / rel).write_bytes(raw)
              b["init_file"] = rel
              b["role"] = f"init_const:{bid}"
              continue
            except Exception:
              pass
          print(
            f"[aot_export_drafter WARNING] Unbound held buffer id={bid} ({b['size_bytes']} B, dev={b['device']}) in {sub_dir.name}",
            flush=True,
          )

  # Deduplicate `.hsaco` binaries into `<out_dir>/drafter/kernels/`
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
  reg: DrafterBufferRegistry,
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


def _parse_int_csv(spec: str) -> list[int]:
  return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _validate_vocab_shortlist(sl: int, vocab_size: int = 262144) -> int:
  sl = int(sl)
  if sl <= 0 or sl >= vocab_size:
    return 0
  if sl < 1256 or (sl % 128) != 0:
    raise ValueError(
      f"--vocab-shortlist={sl} must be 0, >= {vocab_size}, or satisfy "
      f"1256 <= sl < {vocab_size} and sl % 128 == 0 (e.g. 65536, 98304, 131072)"
    )
  return sl


def run_dry_run(args: argparse.Namespace) -> None:
  """Validate drafter AOT export plan locally without GPU or tinygrad."""
  commit_sizes = sorted(set(_parse_int_csv(args.commit_sizes)))
  tree_commit_sizes = [t for t in commit_sizes if t > 1]
  t_tree = int(args.tree_size)
  eff_k = int(args.eff_k) if args.eff_k is not None else (t_tree - 1)
  ov_bsz = getattr(args, "eff_bsz", None)
  eff_bsz = (
    int(ov_bsz) if (ov_bsz is not None and int(ov_bsz) >= eff_k + 1)
    else (min(16, max(8, eff_k + 1)) if bool(args.compact_block_size) else 16)
  )
  sl = _validate_vocab_shortlist(args.vocab_shortlist, vocab_size=262144)
  top_k = 16
  packed_i32 = 5 * t_tree + eff_k * top_k + t_tree * top_k
  out_root = Path(args.out_dir)
  drafter_root = out_root if out_root.name == "drafter" else (out_root / "drafter")

  print("[aot_export_drafter --dry-run] NemoChonk DFlash-2 (B-Line DBlaze-V2) AOT Export Plan:")
  print(f"  Output root:        {drafter_root}")
  print(f"  Device:             {args.device} | Quant: {args.drafter_quant} | Codebooks: {args.codebooks_device}")
  print(
    f"  Vocab shortlist:    {sl} ("
    f"{f'zero-copy {sl}-prefix via full lm_head safetensors_binding (0 extra VRAM!)' if sl > 0 else 'full 262K via safetensors_binding (0 extra VRAM!)'}"
    f")"
  )
  print(f"  Embed binding:      safetensors_binding (zero duplicate 610 MB embed file!)")
  print(f"  Draft tree graph:   draft_tree_t{t_tree} (T_tree={t_tree}, eff_k={eff_k}, eff_bsz={eff_bsz}, max_branch={args.max_branch}, greedy={args.greedy})")
  print(f"    packed output:    {packed_i32} i32s ({packed_i32 * 4} bytes) -> slot df_packed_out_t{t_tree}")
  print(f"  Commit ctx graphs:  {[f'commit_ctx_t{t}' for t in commit_sizes]} (zero-copy input taps_io_t{{T}})")
  print(f"  Commit tree graphs: {[f'commit_tree_t{t}' for t in tree_commit_sizes]} (arbitrary DDTree path gather)")
  print(f"  Total subgraphs:    {1 + len(commit_sizes) + len(tree_commit_sizes)}")
  print(f"  KV cache slots:     df_kv_k_0..4, df_kv_v_0..4, df_kv_pos (W={args.kv_window})")
  print(f"  Scalar slots:       df_anchor, df_temp, df_u_{t_tree - 1}, df_commit_sp, df_commit_nc, df_commit_meta")
  print("[aot_export_drafter --dry-run] OK")


def export_drafter_bundle(args: argparse.Namespace) -> dict[str, Any]:
  from tinygrad import Tensor, dtypes
  from aot_export import AOTRecorder
  from dflash2_nemochonk import NemoChonkDFlash2Head, _StaticScalarBuf, build_tekken_ascii_shortlist, ddtree_packed_i32_len

  t_start = time.perf_counter()
  out_root = Path(args.out_dir).expanduser().resolve()
  drafter_dir = out_root if out_root.name == "drafter" else (out_root / "drafter")
  weights_dir = drafter_dir / "weights"
  shared_kdir = drafter_dir / "kernels"
  drafter_dir.mkdir(parents=True, exist_ok=True)
  weights_dir.mkdir(parents=True, exist_ok=True)
  shared_kdir.mkdir(parents=True, exist_ok=True)

  vdev = args.device
  t_tree = int(args.tree_size)
  eff_k = int(args.eff_k) if args.eff_k is not None else (t_tree - 1)
  max_branch = int(args.max_branch)
  greedy = bool(args.greedy)
  commit_sizes = sorted(set(_parse_int_csv(args.commit_sizes)))
  assert 2 <= t_tree <= 16 and 1 <= eff_k <= 15

  req_sl = _validate_vocab_shortlist(args.vocab_shortlist, vocab_size=262144)
  os.environ["NEMOCHONK_DFLASH_VOCAB_SHORTLIST"] = str(req_sl)

  # 1. Load minimal target (embed_tokens + lm_head only) & DBlaze-V2 drafter
  target, target_spec = _load_minimal_target(args.model_dir, vdev, embed_host=True)
  drafter = NemoChonkDFlash2Head.from_dir(
    Path(args.drafter_dir).expanduser().resolve(),
    device=vdev,
    weight_dtype=args.drafter_quant,
    codebooks_device=args.codebooks_device,
    kv_window=args.kv_window,
    verbose=True,
  )
  drafter.compact_block_size = bool(args.compact_block_size)
  if getattr(args, "eff_bsz", None) is not None:
    drafter.eff_bsz_override = int(args.eff_bsz)
  drafter.attach_target(target)
  if int(getattr(args, "ascii_shortlist_q40", 0)) > 0:
    sl_ids = build_tekken_ascii_shortlist(Path(args.model_dir).expanduser().resolve() / "tekken.json", int(args.ascii_shortlist_q40))
    drafter.attach_q40_shortlist_lm_head(target.lm_head, sl_ids)
  drafter.reset()

  cfg = drafter.cfg
  u_len = t_tree - 1
  u_buf = drafter._u_bufs.get(u_len)
  if u_buf is None:
    u_buf = _StaticScalarBuf((u_len,), dtypes.float32, "f", drafter.device)
    drafter._u_bufs[u_len] = u_buf
  commit_meta_buf = _StaticScalarBuf((16,), dtypes.int32, "I", drafter.device)

  device_map = {
    "NULL": "AMD:0",
    "NULL:0": "AMD:0",
    "NULL:1": "AMD:1",
    "AMD": "AMD:0",
  }
  reg = _index_drafter_buffers(
    drafter, target, target_spec, weights_dir, device_map, t_tree, commit_meta_buf
  )

  # Pre-register zero-copy target taps_io_t{T} slots (FP16 [1, T, 5*3072])
  taps_dim = cfg.num_context_features * cfg.hidden_size
  for t_sz in commit_sizes:
    reg.register_slot_spec(
      name=f"taps_io_t{t_sz}",
      kind="taps_io",
      device=vdev,
      size_bytes=t_sz * taps_dim * 2,
      host=False,
      uncached=False,
      cpu_access=True,
    )

  ov_bsz = getattr(drafter, "eff_bsz_override", None)
  eff_bsz = (
    int(ov_bsz) if (ov_bsz is not None and int(ov_bsz) >= eff_k + 1)
    else (
      (eff_k + 1)
      if cfg.is_causal
      else (min(cfg.block_size, max(8, eff_k + 1)) if getattr(drafter, "compact_block_size", True) else cfg.block_size)
    )
  )
  packed_i32_len = ddtree_packed_i32_len(t_tree, eff_k, cfg.selector_top_k)

  commit_ctx_dirs: dict[str, str] = {}
  commit_tree_dirs: dict[str, str] = {}
  commit_fused = False

  with AOTRecorder() as rec:
    # 2. Capture `draft_tree_t{T}` (Q5K_v3/Q4_1_v3 + eff_bsz + zero-copy shortlist lm_head + 1-WG GPU DDTree selector)
    draft_name = f"draft_tree_t{t_tree}"
    print(
      f"\n[aot_export_drafter] === Capturing {draft_name} "
      f"(eff_k={eff_k}, eff_bsz={eff_bsz}, max_branch={max_branch}, greedy={greedy}, "
      f"shortlist={drafter._vocab_shortlist}, zero_copy_lm_head={getattr(drafter, '_shortlist_zero_copy', drafter._vocab_shortlist == 0)}) ===",
      flush=True,
    )
    j_tree = drafter._get_draft_tree_gpu_jit(t_tree, eff_k, max_branch, greedy=greedy)

    def _call_draft_tree(step_i: int) -> Any:
      anc_t = drafter._anchor_buf.write([1])
      tmp_t = drafter._temp_buf.write([1.5])
      u_t = u_buf.write([0.5] * u_len)
      return j_tree(anc_t, drafter._static_pos_uop.bind(step_i + 1), tmp_t, u_t)

    _capture_jit(
      rec,
      j_tree,
      _call_draft_tree,
      drafter_dir / draft_name,
      f"nemochonk_df_{draft_name}",
      device_map,
      reg,
      input_slot_names={
        0: ("df_anchor", "df_anchor"),
        1: ("df_temp", "df_temp"),
        2: (f"df_u_{u_len}", "df_u"),
      },
      output_slot_names={
        0: (f"df_packed_out_t{t_tree}", "df_packed_out", True),
      },
      shared_kernels_dir=shared_kdir,
    )

    # 3. Capture `commit_ctx_t{T}` (linear context commit / prefill chunks)
    for t_sz in commit_sizes:
      cname = f"commit_ctx_t{t_sz}"
      print(f"[aot_export_drafter] === Capturing {cname} ===", flush=True)
      dummy_taps = Tensor.zeros(1, t_sz, taps_dim, dtype=dtypes.float16, device=vdev).realize()
      j_commit = drafter._get_commit_jit(t_sz)
      is_fused = bool(drafter._commit_jit_fused.get(t_sz, False))
      commit_fused = commit_fused or is_fused

      if is_fused:
        def _call_commit(step_i: int, fn: Any = j_commit, dt: Any = dummy_taps, ts: int = t_sz) -> Any:
          sp_t = drafter._commit_sp_buf.write([step_i + 1])
          nc_t = drafter._commit_nc_buf.write([ts])
          return fn(dt, drafter._static_pos_uop.bind(step_i + 1), sp_t, nc_t)

        in_slots = {
          0: (f"taps_io_t{t_sz}", "taps_io"),
          1: ("df_commit_sp", "df_commit_sp"),
          2: ("df_commit_nc", "df_commit_nc"),
        }
      else:
        def _call_commit(step_i: int, fn: Any = j_commit, dt: Any = dummy_taps, ts: int = t_sz) -> Any:
          return fn(
            dt,
            drafter._static_pos_uop.bind(step_i + 1),
            drafter._static_ncommit_uop[ts].bind(min(step_i + 1, ts)),
          )

        in_slots = {0: (f"taps_io_t{t_sz}", "taps_io")}

      _capture_jit(
        rec,
        j_commit,
        _call_commit,
        drafter_dir / cname,
        f"nemochonk_df_{cname}",
        device_map,
        reg,
        input_slot_names=in_slots,
        shared_kernels_dir=shared_kdir,
      )
      commit_ctx_dirs[str(t_sz)] = cname

    # 4. Capture `commit_tree_t{T}` (arbitrary DDTree accepted-path gather + scatter commit)
    for t_sz in commit_sizes:
      if t_sz <= 1:
        continue
      ctname = f"commit_tree_t{t_sz}"
      print(f"[aot_export_drafter] === Capturing {ctname} ===", flush=True)
      dummy_taps = Tensor.zeros(1, t_sz, taps_dim, dtype=dtypes.float16, device=vdev).realize()
      j_ctree = drafter._get_commit_tree_jit(t_sz)

      def _call_ctree(step_i: int, fn: Any = j_ctree, dt: Any = dummy_taps) -> Any:
        sp_t = drafter._commit_sp_buf.write([step_i + 1])
        cm_t = commit_meta_buf.write([1, 0] + [0] * 14)
        return fn(dt, drafter._static_pos_uop.bind(step_i + 1), sp_t, cm_t)

      _capture_jit(
        rec,
        j_ctree,
        _call_ctree,
        drafter_dir / ctname,
        f"nemochonk_df_{ctname}",
        device_map,
        reg,
        input_slot_names={
          0: (f"taps_io_t{t_sz}", "taps_io"),
          1: ("df_commit_sp", "df_commit_sp"),
          2: ("df_commit_meta", "df_commit_meta"),
        },
        shared_kernels_dir=shared_kdir,
      )
      commit_tree_dirs[str(t_sz)] = ctname

  drafter_json = {
    "format_version": 1,
    "name": "nemochonk_dflash2_drafter",
    "device": reg._norm_dev(vdev),
    "weight_dtype": drafter.weight_dtype,
    "codebooks_device": drafter.codebooks_device,
    "vocab_shortlist": int(drafter._vocab_shortlist),
    "lm_head_zero_copy": bool(getattr(drafter, "_shortlist_zero_copy", drafter._vocab_shortlist == 0)),
    "hidden_size": int(cfg.hidden_size),
    "intermediate_size": int(cfg.intermediate_size),
    "n_layers": int(cfg.num_hidden_layers),
    "num_attention_heads": int(cfg.num_attention_heads),
    "num_key_value_heads": int(cfg.num_key_value_heads),
    "head_dim": int(cfg.head_dim),
    "vocab_size": int(cfg.vocab_size),
    "block_size": int(cfg.block_size),
    "eff_bsz": int(eff_bsz),
    "selector_rank": int(cfg.selector_rank),
    "selector_top_k": int(cfg.selector_top_k),
    "sliding_window": int(cfg.sliding_window),
    "kv_window": int(drafter.kv_window),
    "mask_token_id": int(cfg.mask_token_id),
    "target_layer_ids": [int(x) for x in cfg.target_layer_ids],
    "pos_var_name": "nc_dflash_pos",
    "tree_size": int(t_tree),
    "eff_k": int(eff_k),
    "max_branch": int(max_branch),
    "greedy_tree": bool(greedy),
    "packed_i32_len": int(packed_i32_len),
    "draft_tree_dir": draft_name,
    "commit_ctx_dirs": commit_ctx_dirs,
    "commit_tree_dirs": commit_tree_dirs,
    "commit_fused": bool(commit_fused),
    "slots": {
      "anchor": "df_anchor",
      "temp": "df_temp",
      "u": f"df_u_{u_len}",
      "packed_out": f"df_packed_out_t{t_tree}",
      "commit_sp": "df_commit_sp",
      "commit_nc": "df_commit_nc",
      "commit_meta": "df_commit_meta",
      "kv_pos": "df_kv_pos",
      "kv_k_prefix": "df_kv_k_",
      "kv_v_prefix": "df_kv_v_",
      "taps_in_prefix": "taps_io_t",
    },
    "shared_slots": list(reg.shared_slot_specs.values()),
  }
  (drafter_dir / "drafter.json").write_text(json.dumps(drafter_json, indent=2), encoding="utf-8")

  dt = time.perf_counter() - t_start
  n_hsaco = len(list(shared_kdir.glob("*.hsaco")))
  tot_w_mb = sum(reg.saved_weight_files.values()) / (1024 * 1024)
  print(
    f"\n[aot_export_drafter] Exported DFlash-2 AOT drafter to {drafter_dir}\n"
    f"  weights={len(reg.saved_weight_files)} files ({tot_w_mb:.1f} MiB) | unique .hsaco={n_hsaco} | "
    f"shared_slots={len(reg.shared_slot_specs)} | time={dt:.1f}s",
    flush=True,
  )
  return drafter_json


def main() -> None:
  ap = argparse.ArgumentParser(description="NemoChonk DFlash-2 (DBlaze-V2) TinyGrad -> Rust KFD AOT Exporter")
  ap.add_argument("--model-dir", type=str, default="", help="Path to NemoChonk EXL3 safetensors model directory")
  ap.add_argument("--drafter-dir", type=str, default="", help="Path to B-Line DBlaze-V2 safetensors directory")
  ap.add_argument("--out-dir", type=str, default="/tmp/nemochonk-aot-bundle", help="Output AOT bundle directory (writes <out-dir>/drafter/)")
  ap.add_argument("--device", type=str, default="AMD:0", help="Primary VRAM GPU device (default: AMD:0)")
  ap.add_argument("--drafter-quant", type=str, default="q5", choices=("q4_1", "q40w", "q5", "q8", "fp16", "bf16", "fp32"))
  ap.add_argument("--codebooks-device", type=str, default="host", choices=("host", "vram"))
  ap.add_argument("--vocab-shortlist", type=int, default=65536, help="Contiguous 128-aligned Tekken prefix shortlist (65536/98304/131072 zero-copy via full lm_head, 0 = full 262K)")
  ap.add_argument("--ascii-shortlist-q40", type=int, default=0, help="General Tekken special+ASCII+top-UTF8 Q4_0 WMMA drafter-only lm_head (e.g. 124928 -> 99.5%% cov in 1.04ms!)")
  ap.add_argument("--tree-size", type=int, default=8, help="DDTree size T_tree to capture (default: 8)")
  ap.add_argument("--eff-k", type=int, default=None, help="Effective draft depth K (default: tree_size - 1)")
  ap.add_argument("--max-branch", type=int, default=4, help="DDTree max children per node (default: 4)")
  ap.add_argument("--greedy", dest="greedy", action="store_true", default=True, help="Capture greedy DDTree selector (default: True)")
  ap.add_argument("--stochastic", dest="greedy", action="store_false", help="Capture stochastic DDTree selector")
  ap.add_argument("--compact-block-size", dest="compact_block_size", action="store_true", default=True, help="Use eff_bsz=8 for T_tree=8 (default: True)")
  ap.add_argument("--full-block-size", dest="compact_block_size", action="store_false")
  ap.add_argument("--eff-bsz", type=int, default=None, help="Optional explicit block size override (e.g. 4 for T_tree=4)")
  ap.add_argument("--kv-window", type=int, default=2048, help="Drafter sliding window KV size (default: 2048)")
  ap.add_argument("--commit-sizes", type=str, default="1,2,4,6,8", help="Comma-separated T sizes for commit_ctx / commit_tree")
  ap.add_argument("--dry-run", action="store_true", help="Validate drafter export plan locally without GPU/tinygrad")
  ap.add_argument("--syntax-check", action="store_true", help="Alias for --dry-run")
  args = ap.parse_args()

  if args.dry_run or args.syntax_check:
    run_dry_run(args)
    return

  if not args.model_dir or not args.drafter_dir:
    ap.error("--model-dir and --drafter-dir are required (or pass --dry-run)")

  export_drafter_bundle(args)


if __name__ == "__main__":
  main()
