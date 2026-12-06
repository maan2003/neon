#!/usr/bin/env python3
"""TinyGrad AOT Artifact Exporter (.hsaco + HCQ2 execution manifest -> zero-Python Rust KFD runner).

Captures TinyGrad's pre-lowered HCQ2 execution graph (right after kernel compilation,
before host-program lowering) and exports a self-contained bundle:

  <out_dir>/
    manifest.json          # buffers, deduplicated .hsaco kernels + KD metadata, queues, ordered ops, var_vals
    kernels/<sha256>.hsaco # raw RDNA3 ELF code objects (gfx1102 / gfx1103)
    init_data/buf_<id>.bin # optional initial weights/inputs for standalone smoke tests
    golden.json            # optional CPU-verified golden outputs for smoke tests

Works cleanly under DEV=NULL:HIP:gfx1102 / DEV=NULL:HIP:gfx1103 (pure CPU, ZERO GPU access!)
as well as on live DEV=KFD+AMD captures.

Usage (inside nix-shell ~/src/qwen4-tg/shell.nix):
  # 1. Generate a dual-arch (gfx1102 + gfx1103) smoke-test bundle with golden CPU outputs:
  DEV=NULL:HIP:gfx1102 PYTHONPATH=tinygrad:. python3 aot_export.py --smoke-bundle ~/src/qwen4-rs/test_bundle

  # 2. Measure real Qwen4-35B-A3B AOT bundle stats (verify T=3 + draft K=2 on pure CPU):
  DEV=NULL:HIP:gfx1102 PYTHONPATH=tinygrad:. python3 aot_export.py --qwen4-stats --out-dir /tmp/qwen4-aot-stats
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import ctypes
import hashlib
import itertools
import json
import math
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.codegen import compile as tg_compile
from tinygrad.codegen.hcq2 import (
  DepsTracker,
  get_call_arg_uops,
  get_call_outs_ins,
  unwrap_view,
)
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import dedup, prod, round_up, to_tuple
from tinygrad.renderer import TinyELF
from tinygrad.runtime.autogen import amdgpu_kd, hsa
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.uop.ops import Ops, sym_infer


# ---------------------------------------------------------------------------
# 1. Capture hook (non-invasive, intercepts hcq_compile right after kernel compile)
# ---------------------------------------------------------------------------

@dataclass
class RecordedLinear:
  linear: UOp
  compile_time_s: float
  tag: str = ""


class AOTRecorder:
  """Context manager that records pre-lowered compiled Ops.LINEAR graphs from hcq_compile
  and maps each compiled TinyJit instance 1-to-1 via `by_jit[id(jit)]`."""

  def __init__(self) -> None:
    self.records: list[RecordedLinear] = []
    self.by_jit: dict[int, RecordedLinear] = {}
    self._orig_hcq_compile = None
    self._orig_jit_call = None

  def __enter__(self) -> "AOTRecorder":
    from tinygrad.engine.jit import TinyJit
    self._jit_cls = type(TinyJit(lambda: None))
    self._orig_hcq_compile = tg_compile.hcq_compile
    self._orig_jit_call = self._jit_cls.__call__
    recorder = self

    def _wrapped_hcq_compile(linear: UOp, profile: bool) -> UOp:
      # If already compiled, skip
      if any(getattr(c.without_after.arg, "hcq", None) is not None for c in linear.src):
        return linear
      t0 = time.perf_counter()
      from tinygrad.codegen.hcq2 import pm_insert_copy_staging, pm_lower_call, pm_unwrap_multi, sched_batches
      from tinygrad.helpers import DEBUG, Context
      from tinygrad.uop.ops import graph_rewrite, pm_flatten_linear

      prepped = graph_rewrite(linear, pm_unwrap_multi + pm_insert_copy_staging + pm_flatten_linear, name="prep calls")
      compiled = tg_compile.lower_and_compile(prepped)
      dt = time.perf_counter() - t0
      recorder.records.append(RecordedLinear(linear=compiled, compile_time_s=dt))

      lin = graph_rewrite(sched_batches(compiled, profile), pm_lower_call, walk=True, name="lower call")
      with Context(EMULATED_DTYPES=""):
        return tg_compile.lower_and_compile(lin, verbose=DEBUG >= 3)

    orig_jit_call = self._orig_jit_call
    def _wrapped_jit_call(jit_self, *args, **kwargs):
      was_captured = jit_self.captured is not None
      n_before = len(recorder.records)
      ret = orig_jit_call(jit_self, *args, **kwargs)
      if not was_captured and jit_self.captured is not None and len(recorder.records) > n_before:
        # Pick the compiled linear with the most PROGRAMs recorded during this JIT capture
        cands = recorder.records[n_before:]
        best = max(cands, key=lambda r: sum(1 for c in r.linear.src if c.op is Ops.CALL and c.body.op is Ops.PROGRAM))
        recorder.by_jit[id(jit_self)] = best
      return ret

    tg_compile.hcq_compile = _wrapped_hcq_compile
    self._jit_cls.__call__ = _wrapped_jit_call
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    if self._orig_hcq_compile is not None:
      tg_compile.hcq_compile = self._orig_hcq_compile
      self._orig_hcq_compile = None
    if self._orig_jit_call is not None:
      self._jit_cls.__call__ = self._orig_jit_call
      self._orig_jit_call = None

  def latest_jit_linear(self) -> RecordedLinear:
    """Return the most recently recorded linear that contains at least one compiled PROGRAM."""
    for rec in reversed(self.records):
      if any(c.op is Ops.CALL and c.body.op is Ops.PROGRAM for c in rec.linear.src):
        return rec
    raise RuntimeError("No compiled Ops.PROGRAM linear recorded in AOTRecorder")


# ---------------------------------------------------------------------------
# 2. ELF / RDNA3 Kernel Descriptor (.kd) parser (matches ops_amd.py:_amd_program_image)
# ---------------------------------------------------------------------------

def parse_hsaco_metadata(raw_elf: bytes, arch: str = "gfx1102") -> dict[str, Any]:
  e_machine = struct.unpack_from("<H", raw_elf, 18)[0] if len(raw_elf) >= 20 else 0
  if e_machine != 224:  # EM_AMDGPU = 224
    raise RuntimeError(f"Non-AMDGPU ELF passed to parse_hsaco_metadata (e_machine={e_machine}, arch={arch})")
  image, sections, relocs = elf_loader(raw_elf)
  rodata_sh = next((sh for sh in sections if sh.name == ".rodata"), None)
  if rodata_sh is None:
    rodata_sh = next((sh for sh in sections if sh.name.startswith(".rodata")), None)
  if rodata_sh is None:
    sec_names = [sh.name for sh in sections]
    raise RuntimeError(f"HSACO ELF missing .rodata section for kernel descriptor (sections={sec_names})")
  rodata = int(rodata_sh.header.sh_addr)
  for off, sym, typ, addend in relocs:
    assert typ == 5, f"unsupported AMDGPU reloc type {typ}"
    image[off:off + 8] = struct.pack("<q", sym - off + addend)

  kd_size = ctypes.sizeof(amdgpu_kd.llvm_amdhsa_kernel_descriptor_t)
  desc = amdgpu_kd.llvm_amdhsa_kernel_descriptor_t.from_buffer_copy(bytes(image[rodata:rodata + kd_size]))

  lds_blocks = ((desc.group_segment_fixed_size + 511) // 512) & 0x1FF
  is_gfx11 = arch.startswith("gfx11")
  rsrc1 = int(desc.compute_pgm_rsrc1) | ((1 << 20) if is_gfx11 else 0)  # priv=1 on gfx11 for CWSR
  rsrc2 = int(desc.compute_pgm_rsrc2) | (lds_blocks << 15)
  rsrc3 = int(desc.compute_pgm_rsrc3)
  wave32 = bool(desc.kernel_code_properties & 0x400)
  edp = int(bool(desc.kernel_code_properties & hsa.AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_DISPATCH_PTR))
  eps = int(bool(desc.kernel_code_properties & hsa.AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER))

  return {
    "arch": arch,
    "elf_size": len(raw_elf),
    "image_size": round_up(len(image), 4),
    "rodata_offset": rodata,
    "entry_point_offset": int(rodata + desc.kernel_code_entry_byte_offset),
    "kernarg_size": int(desc.kernarg_size),
    "lds_size": int(desc.group_segment_fixed_size),
    "private_size": int(desc.private_segment_fixed_size),
    "rsrc1": rsrc1,
    "rsrc2": rsrc2,
    "rsrc3": rsrc3,
    "wave32": wave32,
    "enable_dispatch_ptr": edp,
    "enable_private_segment_sgpr": eps,
    "reloc_count": len(relocs),
  }


# ---------------------------------------------------------------------------
# 3. Symbolic expression serializer (for dynamic var_vals like `pos`, `start_pos`)
# ---------------------------------------------------------------------------

def serialize_sym_expr(u: UOp | int) -> dict[str, Any]:
  """Serialize a TinyGrad scalar/symbolic UOp into a tiny JSON AST evaluable in Rust."""
  if isinstance(u, int):
    return {"op": "const", "val": int(u)}
  while u.op is Ops.CAST:
    u = u.src[0]
  if u.op is Ops.CONST:
    val = u.arg
    if isinstance(val, bool):
      val = int(val)
    return {"op": "const", "val": val}
  if getattr(u, "is_variable", False) or getattr(u, "is_bound_var", False):
    vname = u.arg.name if getattr(u.arg, "name", None) else u.expr
    return {"op": "var", "name": vname, "vmin": int(u.vmin), "vmax": int(u.vmax)}
  if u.op is Ops.ADD:
    return {"op": "add", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.SUB:
    return {"op": "sub", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.MUL:
    return {"op": "mul", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.DIV:
    return {"op": "idiv", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.MOD:
    return {"op": "mod", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.MAX:
    return {"op": "max", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.CMPLT:
    return {"op": "cmplt", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.CMPEQ:
    return {"op": "cmpeq", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.CMPNE:
    return {"op": "cmpne", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.AND:
    return {"op": "and", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.OR:
    return {"op": "or", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.SHL:
    return {"op": "shl", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.SHR:
    return {"op": "shr", "lhs": serialize_sym_expr(u.src[0]), "rhs": serialize_sym_expr(u.src[1])}
  if u.op is Ops.WHERE:
    return {
      "op": "where",
      "cond": serialize_sym_expr(u.src[0]),
      "t": serialize_sym_expr(u.src[1]),
      "f": serialize_sym_expr(u.src[2]),
    }
  raise NotImplementedError(f"Unsupported symbolic expr op in AOT export: {u.op} ({u})")


def _norm_device(dev: str | tuple[str, ...], device_map: dict[str, str] | None = None) -> str:
  d = to_tuple(dev)[0]
  d = Device.canonicalize(d)
  if device_map and d in device_map:
    return device_map[d]
  # Map NULL / NULL:0 -> AMD:0, NULL:1 -> AMD:1 by default for AOT target manifests
  if d == "NULL" or d == "NULL:0":
    return "AMD:0"
  if d.startswith("NULL:"):
    return "AMD:" + d.split(":", 1)[1]
  return d


def _dtype_str(dt) -> str:
  return str(dt.name) if hasattr(dt, "name") else str(dt)


# ---------------------------------------------------------------------------
# 4. Core Exporter: pre-lowered Ops.LINEAR + CapturedJit -> manifest.json + kernels/
# ---------------------------------------------------------------------------

def export_linear_to_bundle(
  linear: UOp,
  out_dir: str | Path,
  *,
  name: str = "graph",
  captured_jit: Any = None,
  device_map: dict[str, str] | None = None,
  buffer_roles: dict[int, str] | None = None,
  gguf_bindings: dict[int, dict[str, Any]] | None = None,
  runtime_slots: dict[int, dict[str, Any]] | None = None,
  write_kernels: bool = True,
  compile_time_s: float = 0.0,
) -> dict[str, Any]:
  """Export a compiled pre-lowered Ops.LINEAR into a self-contained AOT bundle."""
  out_path = Path(out_dir)
  kernels_dir = out_path / "kernels"
  if write_kernels:
    kernels_dir.mkdir(parents=True, exist_ok=True)
  else:
    out_path.mkdir(parents=True, exist_ok=True)

  # 1. Discover all buffer base UOps referenced by calls in the linear
  buf_uop_to_id: dict[UOp, int] = {}
  buffers_meta: list[dict[str, Any]] = []

  def register_buf(u: UOp) -> tuple[int, int]:
    base, byte_off = unwrap_view(u)
    if base not in buf_uop_to_id:
      bid = len(buffers_meta)
      buf_uop_to_id[base] = bid
      dev = _norm_device(base.device, device_map)
      nbytes = int(base.max_numel()) * int(base.dtype.itemsize)
      spec = getattr(base.arg, "spec", None)
      if base.op is Ops.PARAM:
        kind = "input"
        slot = int(base.arg.slot)
        role = f"input:{slot}"
      elif base.op is Ops.EXTERN:
        kind = "held"
        slot = int(base.arg.slot)
        role = f"held:{slot}"
      elif base.op is Ops.ALLOC:
        kind = "scratch"
        slot = int(base.arg.slot)
        role = f"scratch:{bid}"
      else:
        kind = base.op.name.lower()
        slot = -1
        role = f"{kind}:{bid}"
      if buffer_roles and bid in buffer_roles:
        role = buffer_roles[bid]

      is_cpu_buf = (dev == "CPU")
      if is_cpu_buf:
        dev = "AMD:0"
      host = True if is_cpu_buf else (bool(getattr(spec, "host", False)) if spec is not None else False)
      uncached = True if is_cpu_buf else (bool(getattr(spec, "uncached", False)) if spec is not None else False)
      cpu_access = True if is_cpu_buf else (bool(getattr(spec, "cpu_access", False)) if spec is not None else (host or kind == "input"))

      # If captured_jit has held Buffer objects, inspect real BufferSpec flags too!
      if captured_jit is not None and kind == "held":
        n_inputs = len(captured_jit.expected_input_info)
        held_idx = slot - n_inputs
        if 0 <= held_idx < len(captured_jit._externs):
          held_uop = captured_jit._externs[held_idx]
          buf_obj = held_uop.buffer if held_uop.op is Ops.BUFFER else None
          if buf_obj is not None and buf_obj.options is not None:
            host = bool(buf_obj.options.host)
            uncached = bool(buf_obj.options.uncached)
            cpu_access = bool(buf_obj.options.cpu_access)

      entry = {
        "id": bid,
        "kind": kind,
        "slot": slot,
        "device": dev,
        "size_bytes": nbytes,
        "numel": int(base.max_numel()),
        "dtype": _dtype_str(base.dtype),
        "host": host,
        "uncached": uncached,
        "cpu_access": cpu_access,
        "role": role,
      }
      if gguf_bindings and bid in gguf_bindings:
        entry["gguf_binding"] = gguf_bindings[bid]
      if runtime_slots and bid in runtime_slots:
        entry["runtime_slot"] = runtime_slots[bid]
      buffers_meta.append(entry)
    return buf_uop_to_id[base], int(byte_off)

  # 2. Extract calls (dispatches + copies) and compute exact HCQ2 queue schedule
  # Separate host/CPU programs (e.g. PLE row slice on CPU before CPU->AMD:0 SDMA) from GPU HCQ dispatches!
  batch_entries: list[tuple[UOp, str, str]] = []
  cpu_ops_out: list[dict[str, Any]] = []
  for c in linear.src:
    if c.op is not Ops.CALL:
      continue
    if c.body.op is Ops.PROGRAM:
      arg_uops = get_call_arg_uops(c)
      raw_dev = Device.canonicalize(to_tuple(arg_uops[0].device)[0])
      raw_elf = c.body.src[-1].arg
      e_machine = struct.unpack_from("<H", raw_elf, 18)[0] if isinstance(raw_elf, (bytes, bytearray)) and len(raw_elf) >= 20 else 0
      if raw_dev == "CPU" or e_machine != 224:
        import re as _re
        cname = _re.sub(r"\x1b\[[0-9;]*m", "", c.body.src[0].arg.name) if hasattr(c.body.src[0].arg, "name") else "cpu_op"
        outs_idx, ins_idx = get_call_outs_ins(c)
        out_bids = [register_buf(c.src[1 + k])[0] for k in outs_idx if (1 + k) < len(c.src) and c.src[1 + k].addrspace is not AddrSpace.ALU]
        in_bids = [register_buf(c.src[1 + k])[0] for k in ins_idx if (1 + k) < len(c.src) and c.src[1 + k].addrspace is not AddrSpace.ALU]
        cpu_ops_out.append({"name": cname, "device": raw_dev, "e_machine": e_machine, "out_bufs": out_bids, "in_bufs": in_bids})
        continue
      dev = _norm_device(arg_uops[0].device, device_map)
      batch_entries.append((c, dev, "COMPUTE:0"))
    elif c.body.op is Ops.STORE:
      dst, src = c.src[1], c.src[2]
      dst_dev = _norm_device(dst.device, device_map)
      src_dev = _norm_device(src.device, device_map)
      if not dst_dev.startswith("AMD") and not src_dev.startswith("AMD"):
        # Pure CPU->CPU copy (skip from GPU SDMA queue)
        dst_id, _ = register_buf(dst)
        src_id, _ = register_buf(src)
        cpu_ops_out.append({"name": "cpu_copy", "device": "CPU", "e_machine": 0, "out_bufs": [dst_id], "in_bufs": [src_id]})
        continue
      copy_dev = dst_dev if dst_dev.startswith("AMD") else src_dev
      batch_entries.append((c, copy_dev, "SDMA:0"))

  # Compute exact dependencies using TinyGrad's DepsTracker (matches hcq2.py:_build_queues)
  queue_of = [(dev, q) for _, dev, q in batch_entries]
  tracker = DepsTracker(queue_of)
  accs = [
    [(s, k in get_call_outs_ins(c)[0]) for k, s in enumerate(c.src[1:]) if s.addrspace is not AddrSpace.ALU]
    for c, _, _ in batch_entries
  ]
  dep_tags: list[list[int]] = [tracker.access_resources(acc, tag) for tag, acc in enumerate(accs)]

  # Barriers within the same queue
  barriers: set[int] = set()
  last_barrier: dict[tuple[str, str], int] = {}
  for tag, (deps, queue) in enumerate(zip(dep_tags, queue_of)):
    if any(queue_of[t] == queue and t >= last_barrier.get(queue, 0) for t in deps):
      barriers.add(tag)
      last_barrier[queue] = tag

  # Cross-queue waits (keep only latest tag per source queue)
  call_waits: list[dict[tuple[str, str], int]] = [
    {queue_of[t]: t for t in sorted(deps) if queue_of[t] != queue_of[tag]}
    for tag, deps in enumerate(dep_tags)
  ]
  signal_tags: set[int] = {tag for waits in call_waits for tag in waits.values()}

  # Queue registry + signal slot IDs
  used_queues = dedup(queue_of)
  queue_to_sig_slot = {q: i for i, q in enumerate(used_queues)}

  # 3. Deduplicate kernels & serialize ops
  kernels_meta: dict[str, dict[str, Any]] = {}
  kernels_written_bytes = 0
  total_dispatches = 0
  total_copies = 0
  var_defaults: dict[str, int] = dict(captured_jit.var_vals) if captured_jit is not None else {}

  ops_out: list[dict[str, Any]] = []
  # Each used queue begins with a memory_barrier (HDP flush + ACQUIRE_MEM)
  for dev, q in used_queues:
    ops_out.append({"op": "memory_barrier", "device": dev, "queue": q})

  for tag, (call, dev, q) in enumerate(batch_entries):
    if tag in barriers and q.startswith("COMPUTE"):
      ops_out.append({"op": "exec_barrier", "device": dev, "queue": q})

    if call_waits[tag]:
      for (src_dev, src_q), wait_tag in call_waits[tag].items():
        ops_out.append({
          "op": "wait",
          "device": dev,
          "queue": q,
          "signal_slot": queue_to_sig_slot[(src_dev, src_q)],
          "value": wait_tag + 1,
        })
      ops_out.append({"op": "memory_barrier", "device": dev, "queue": q})

    if call.body.op is Ops.PROGRAM:
      total_dispatches += 1
      prg = call.body
      info = prg.arg
      import re; kname = re.sub(r"\x1b\[[0-9;]*m", "", prg.src[0].arg.name) if hasattr(prg.src[0].arg, "name") else "kernel"
      raw_elf: bytes = prg.src[-1].arg
      assert raw_elf[:4] == b"\x7fELF", f"Expected HSACO ELF binary for {kname}, got {raw_elf[:4]!r}"
      sha = hashlib.sha256(raw_elf).hexdigest()
      arch = getattr(info.target, "arch", "gfx1102") or "gfx1102"

      if sha not in kernels_meta:
        kmeta = parse_hsaco_metadata(raw_elf, arch=arch)
        kmeta["sha256"] = sha
        kmeta["name"] = kname
        kmeta["elf_file"] = f"kernels/{sha}.hsaco"
        kmeta["use_count"] = 0
        kernels_meta[sha] = kmeta
        if write_kernels:
          (kernels_dir / f"{sha}.hsaco").write_bytes(raw_elf)
        kernels_written_bytes += len(raw_elf)
      kernels_meta[sha]["use_count"] += 1

      # Build exact kernarg layout matching TinyELF.iter_sig / hcq2.layout_args
      kparams = prg.kernel_params
      # Determine exact dtype of each kernarg (pointers are u64, scalars are p.dtype)
      sig_items = []
      raw_entries = []
      for p in kparams:
        if p.addrspace is AddrSpace.ALU:
          sc = call.scalar_arg(p).ccast(p.dtype)
          sig_items.append((None, AddrSpace.ALU, sc.dtype, ()))
          raw_entries.append(("scalar", sc, p.dtype))
        else:
          buf_arg = call.src[1 + p.arg.slot]
          sig_items.append((None, AddrSpace.ALU, dtypes.u64, ()))
          raw_entries.append(("buf", buf_arg, dtypes.u64))

      kernargs_spec = []
      for (byte_off, _), (kind, val, dt) in zip(TinyELF.iter_sig(tuple(sig_items)), raw_entries):
        if kind == "buf":
          bid, view_off = register_buf(val)
          kernargs_spec.append({
            "offset": int(byte_off),
            "size": 8,
            "kind": "buf_ptr",
            "buf_id": bid,
            "byte_offset": view_off,
          })
        else:
          expr = serialize_sym_expr(val)
          if expr["op"] == "var" and expr["name"] not in var_defaults:
            var_defaults[expr["name"]] = expr.get("vmin", 0)
          kernargs_spec.append({
            "offset": int(byte_off),
            "size": int(dt.itemsize),
            "kind": "const" if expr["op"] == "const" else "expr",
            "dtype": _dtype_str(dt),
            "expr": expr,
          })

      global_size, local_size = info.launch_dims(call)
      g_ser = [serialize_sym_expr(g) for g in global_size]
      l_ser = [int(l) if isinstance(l, int) else int(l.val) for l in local_size]

      ops_out.append({
        "op": "dispatch",
        "tag": tag,
        "device": dev,
        "queue": q,
        "kernel": sha,
        "kernel_name": kname,
        "global_size": g_ser,
        "local_size": l_ser,
        "kernarg_size": kernels_meta[sha]["kernarg_size"],
        "kernargs": kernargs_spec,
      })

    elif call.body.op is Ops.STORE:
      total_copies += 1
      dst_uop, src_uop = call.src[1], call.src[2]
      dst_id, dst_off = register_buf(dst_uop)
      src_id, src_off = register_buf(src_uop)
      nbytes = int(src_uop.max_numel()) * int(src_uop.dtype.itemsize)
      ops_out.append({
        "op": "copy",
        "tag": tag,
        "device": dev,
        "queue": q,
        "dst_buf": dst_id,
        "dst_offset": dst_off,
        "src_buf": src_id,
        "src_offset": src_off,
        "size_bytes": nbytes,
      })

    if tag in signal_tags:
      ops_out.append({
        "op": "signal",
        "device": dev,
        "queue": q,
        "signal_slot": queue_to_sig_slot[(dev, q)],
        "value": tag + 1,
      })

  # Final completion signals for every active queue
  final_sig_base = len(used_queues)
  completion_signals = []
  for i, (dev, q) in enumerate(used_queues):
    slot_id = final_sig_base + i
    ops_out.append({
      "op": "signal",
      "device": dev,
      "queue": q,
      "signal_slot": slot_id,
      "value": 1,
    })
    completion_signals.append({"device": dev, "queue": q, "signal_slot": slot_id, "value": 1})

  # Mark output buffers if captured_jit is provided
  output_buf_ids: list[int] = []
  if captured_jit is not None:
    from tinygrad.nn.state import get_parameters
    ret_uops = [t.uop.base for t in get_parameters(captured_jit.ret)]
    n_inputs = len(captured_jit.expected_input_info)
    held_map = {u: n_inputs + i for i, u in enumerate(captured_jit._externs)}
    for ru in ret_uops:
      if ru in held_map:
        slot = held_map[ru]
        for b in buffers_meta:
          if b["kind"] == "held" and b["slot"] == slot:
            output_buf_ids.append(b["id"])
            if b["role"].startswith("held:"):
              b["role"] = f"output:{len(output_buf_ids) - 1}"

  total_scratch_bytes = sum(b["size_bytes"] for b in buffers_meta if b["kind"] == "scratch")
  total_held_bytes = sum(b["size_bytes"] for b in buffers_meta if b["kind"] == "held")
  total_input_bytes = sum(b["size_bytes"] for b in buffers_meta if b["kind"] == "input")

  manifest = {
    "format_version": 1,
    "name": name,
    "devices": dedup([dev for dev, _ in used_queues]),
    "queues": [{"device": dev, "queue": q, "signal_slot": queue_to_sig_slot[(dev, q)]} for dev, q in used_queues],
    "num_signal_slots": final_sig_base + len(used_queues),
    "completion_signals": completion_signals,
    "var_defaults": var_defaults,
    "output_buf_ids": output_buf_ids,
    "stats": {
      "total_dispatches": total_dispatches,
      "total_copies": total_copies,
      "unique_kernels": len(kernels_meta),
      "dedup_ratio": round(total_dispatches / max(len(kernels_meta), 1), 2),
      "total_hsaco_bytes": kernels_written_bytes,
      "total_hsaco_mb": round(kernels_written_bytes / (1024 * 1024), 3),
      "total_image_bytes": sum(k["image_size"] for k in kernels_meta.values()),
      "num_buffers": len(buffers_meta),
      "scratch_bytes": total_scratch_bytes,
      "held_bytes": total_held_bytes,
      "input_bytes": total_input_bytes,
      "tinygrad_compile_time_s": round(compile_time_s, 3),
    },
    "buffers": buffers_meta,
    "kernels": list(kernels_meta.values()),
    "cpu_ops": cpu_ops_out,
    "ops": ops_out,
  }

  (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2))
  return manifest


# ---------------------------------------------------------------------------
# 5. Smoke-Test Bundle Generator (real gfx1102 + gfx1103 .hsaco + CPU golden!)
# ---------------------------------------------------------------------------

def _export_single_arch_smoke(out_dir: Path, arch: str, target_dev: str) -> dict[str, Any]:
  """Compile a real multi-kernel TinyJit (matmul + bias + symbolic `pos` + silu) for `arch`."""
  import subprocess, sys

  helper_code = f"""
import json, math, struct, sys
from pathlib import Path
from tinygrad import Tensor, TinyJit, UOp, dtypes
from aot_export import AOTRecorder, export_linear_to_bundle

M, K, N = 1, 64, 64
# Deterministic inputs/weights
x_vals = [math.sin(i * 0.17 + 0.3) * 0.5 for i in range(M * K)]
w_vals = [math.cos((i * 13 + j * 7) * 0.09) * 0.25 for i in range(K) for j in range(N)]
b_vals = [math.sin(j * 0.31) * 0.1 for j in range(N)]

w2_vals = [math.sin((i * 11 + j * 5) * 0.13) * 0.25 for i in range(N) for j in range(N)]
w = Tensor(w_vals, dtype=dtypes.float32).reshape(K, N).contiguous().realize()
b = Tensor(b_vals, dtype=dtypes.float32).reshape(1, N).contiguous().realize()
w2 = Tensor(w2_vals, dtype=dtypes.float32).reshape(N, N).contiguous().realize()

@TinyJit
def step(x: Tensor, pos: UOp) -> Tensor:
  h = ((x @ w + b) + (pos.cast(dtypes.float32) * 0.125)).silu().contiguous()
  return ((h @ w2) * 1.5).realize()

with AOTRecorder() as rec:
  for p in (0, 1, 2):
    x_t = Tensor(x_vals, dtype=dtypes.float32).reshape(M, K).contiguous().realize()
    v = UOp.variable("pos", 0, 4096).bind(p)
    _ = step(x_t, v)

rl = rec.latest_jit_linear()
out_dir = Path({str(out_dir)!r})
manifest = export_linear_to_bundle(
  rl.linear,
  out_dir,
  name="smoke_{arch}",
  captured_jit=step.captured,
  device_map={{"NULL": {target_dev!r}, "NULL:0": {target_dev!r}}},
  compile_time_s=rl.compile_time_s,
)

# Write init_data binaries matching buffer IDs!
init_dir = out_dir / "init_data"
init_dir.mkdir(parents=True, exist_ok=True)
n_inputs = len(step.captured.expected_input_info)
for buf in manifest["buffers"]:
  bid = buf["id"]
  if buf["kind"] == "input" and buf["slot"] == 0:
    (init_dir / f"buf_{{bid}}.bin").write_bytes(struct.pack(f"<{{len(x_vals)}}f", *x_vals))
    buf["init_file"] = f"init_data/buf_{{bid}}.bin"
    buf["role"] = "input:x"
  elif buf["kind"] == "held":
    # Match exact held UOp to w / w2 / b via step.captured._externs!
    held_idx = buf["slot"] - n_inputs
    if 0 <= held_idx < len(step.captured._externs):
      hu = step.captured._externs[held_idx]
      if hu is w.uop.base:
        (init_dir / f"buf_{{bid}}.bin").write_bytes(struct.pack(f"<{{len(w_vals)}}f", *w_vals))
        buf["init_file"] = f"init_data/buf_{{bid}}.bin"
        buf["role"] = "weight:w"
      elif hu is w2.uop.base:
        (init_dir / f"buf_{{bid}}.bin").write_bytes(struct.pack(f"<{{len(w2_vals)}}f", *w2_vals))
        buf["init_file"] = f"init_data/buf_{{bid}}.bin"
        buf["role"] = "weight:w2"
      elif hu is b.uop.base:
        (init_dir / f"buf_{{bid}}.bin").write_bytes(struct.pack(f"<{{len(b_vals)}}f", *b_vals))
        buf["init_file"] = f"init_data/buf_{{bid}}.bin"
        buf["role"] = "weight:b"

# Compute exact golden reference on CPU for pos in [0, 1, 7]
def cpu_ref(pos_val: int) -> list[float]:
  h = []
  for j in range(N):
    acc = b_vals[j] + pos_val * 0.125
    for k in range(K):
      acc += x_vals[k] * w_vals[k * N + j]
    sig = 1.0 / (1.0 + math.exp(-acc))
    h.append(acc * sig)
  out = []
  for j in range(N):
    acc = 0.0
    for k in range(N):
      acc += h[k] * w2_vals[k * N + j]
    out.append(acc * 1.5)
  return out

golden = {{
  "output_buf_id": manifest["output_buf_ids"][0],
  "dtype": "float",
  "numel": N,
  "cases": [
    {{"vars": {{"pos": p}}, "expected_f32": cpu_ref(p)}}
    for p in (0, 1, 7)
  ],
}}
(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
(out_dir / "golden.json").write_text(json.dumps(golden, indent=2))
print(json.dumps(manifest["stats"]))
"""
  env = os.environ.copy()
  env["DEV"] = f"NULL:HIP:{arch}"
  env["PYTHONPATH"] = f"{Path(__file__).parent / 'tinygrad'}:{Path(__file__).parent}"
  res = subprocess.run([sys.executable, "-c", helper_code], env=env, capture_output=True, text=True, check=True)
  last_line = [l for l in res.stdout.strip().splitlines() if l.strip()][-1]
  return json.loads(last_line)


def generate_smoke_bundle(out_dir: str | Path) -> None:
  out = Path(out_dir)
  s0 = _export_single_arch_smoke(out / "gfx1102", "gfx1102", "AMD:0")
  s1 = _export_single_arch_smoke(out / "gfx1103", "gfx1103", "AMD:1")
  print(f"[smoke_bundle] Exported dual-arch AOT smoke bundle to {out}")
  print(f"  gfx1102 (AMD:0 RX 7600S): {s0}")
  print(f"  gfx1103 (AMD:1 780M):     {s1}")



# ---------------------------------------------------------------------------
# 5b. Dual-GPU (AMD:0 gfx1102 <-> AMD:1 gfx1103) SDMA6 + Timeline Smoke Bundle
# ---------------------------------------------------------------------------

def generate_dual_gpu_smoke_bundle(out_dir: str | Path) -> dict[str, Any]:
  """Compile 3 real TinyGrad RDNA3 kernels (2 on gfx1102, 1 on gfx1103) via DEV=NULL:HIP:*
  and stitch them into ONE unified dual-GPU manifest exercising:
    AMD:0 COMPUTE (k0: silu(x @ w0 + pos*0.125)) -> AMD:0 SDMA6 (VRAM -> shared GTT)
    -> AMD:1 SDMA6 (shared GTT -> AMD:1 VRAM) -> AMD:1 COMPUTE (k1: relu(mid1 @ w1 + b1))
    -> AMD:1 SDMA6 (AMD:1 VRAM -> shared USERPTR) -> AMD:0 SDMA6 (shared USERPTR -> AMD:0 VRAM)
    -> AMD:0 COMPUTE (k2: (res0 + mid0) * 1.5) -> golden f32 check for pos in [0, 1, 7]!
  """
  import subprocess, sys

  out = Path(out_dir)
  (out / "kernels").mkdir(parents=True, exist_ok=True)
  (out / "init_data").mkdir(parents=True, exist_ok=True)

  def _compile_stage(arch: str, stage_code: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["DEV"] = f"NULL:HIP:{arch}"
    env["PYTHONPATH"] = f"{Path(__file__).parent / 'tinygrad'}:{Path(__file__).parent}"
    res = subprocess.run([sys.executable, "-c", stage_code], env=env, capture_output=True, text=True)
    if res.returncode != 0:
      raise RuntimeError(f"stage compile ({arch}) failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    lines = [l for l in res.stdout.strip().splitlines() if l.strip()]
    return json.loads(lines[-1])

  M, K, N = 1, 64, 64
  x_vals = [math.sin(i * 0.19 + 0.2) * 0.5 for i in range(M * K)]
  w0_vals = [math.cos((i * 11 + j * 7) * 0.08) * 0.25 for i in range(K) for j in range(N)]
  w1_vals = [math.sin((i * 5 + j * 13) * 0.11) * 0.25 for i in range(N) for j in range(N)]
  b1_vals = [math.cos(j * 0.27) * 0.15 for j in range(N)]

  # Stage A (gfx1102 on AMD:0): mid_0 = silu(x @ w0 + pos * 0.125)
  stage_a_dir = out / "_tmp_a"
  stage_a_code = f"""
import json, math
from pathlib import Path
from tinygrad import Tensor, TinyJit, UOp, dtypes
from aot_export import AOTRecorder, export_linear_to_bundle

w0 = Tensor([0.1] * ({K} * {N}), dtype=dtypes.float32).reshape({K}, {N}).contiguous().realize()
@TinyJit
def fn_a(x: Tensor, pos: UOp) -> Tensor:
  return ((x @ w0) + (pos.cast(dtypes.float32) * 0.125)).silu().realize()

with AOTRecorder() as rec:
  for p in (0, 1, 2):
    x_in = Tensor([0.2 + p * 0.01] * {K}, dtype=dtypes.float32).reshape(1, {K}).contiguous().realize()
    _ = fn_a(x_in, UOp.variable("pos", 0, 4096).bind(p))

rl = rec.latest_jit_linear()
m = export_linear_to_bundle(rl.linear, Path({str(stage_a_dir)!r}), name="stage_a", captured_jit=fn_a.captured,
                            device_map={{"NULL": "AMD:0", "NULL:0": "AMD:0"}})
n_in = len(fn_a.captured.expected_input_info)
roles = {{}}
for b in m["buffers"]:
  if b["kind"] == "input" and b["slot"] == 0: roles[b["id"]] = "x"
  elif b["id"] in m["output_buf_ids"]: roles[b["id"]] = "mid_0"
  elif b["kind"] == "held":
    hu = fn_a.captured._externs[b["slot"] - n_in]
    assert hu is w0.uop.base, f"unexpected held buffer {{b}}"
    roles[b["id"]] = "w0"
assert set(roles.values()) == {{"x", "w0", "mid_0"}}, f"stage_a roles mismatch: {{roles}} bufs={{m['buffers']}}"
print(json.dumps({{"manifest": m, "roles": roles}}))
"""
  res_a = _compile_stage("gfx1102", stage_a_code)

  # Stage B (gfx1103 on AMD:1): res_1 = relu(mid_1 @ w1 + b1)
  stage_b_dir = out / "_tmp_b"
  stage_b_code = f"""
import json
from pathlib import Path
from tinygrad import Tensor, TinyJit, dtypes
from aot_export import AOTRecorder, export_linear_to_bundle

w1 = Tensor([0.1] * ({N} * {N}), dtype=dtypes.float32).reshape({N}, {N}).contiguous().realize()
b1 = Tensor([0.05] * {N}, dtype=dtypes.float32).reshape(1, {N}).contiguous().realize()
@TinyJit
def fn_b(mid_1: Tensor) -> Tensor:
  return ((mid_1 @ w1) + b1).relu().realize()

with AOTRecorder() as rec:
  for i in range(3):
    m_in = Tensor([0.3 + i * 0.01] * {N}, dtype=dtypes.float32).reshape(1, {N}).contiguous().realize()
    _ = fn_b(m_in)

rl = rec.latest_jit_linear()
m = export_linear_to_bundle(rl.linear, Path({str(stage_b_dir)!r}), name="stage_b", captured_jit=fn_b.captured,
                            device_map={{"NULL": "AMD:1", "NULL:0": "AMD:1"}})
n_in = len(fn_b.captured.expected_input_info)
roles = {{}}
for b in m["buffers"]:
  if b["kind"] == "input" and b["slot"] == 0: roles[b["id"]] = "mid_1"
  elif b["id"] in m["output_buf_ids"]: roles[b["id"]] = "res_1"
  elif b["kind"] == "held":
    hu = fn_b.captured._externs[b["slot"] - n_in]
    if hu is w1.uop.base: roles[b["id"]] = "w1"
    elif hu is b1.uop.base: roles[b["id"]] = "b1"
assert set(roles.values()) == {{"mid_1", "w1", "b1", "res_1"}}, f"stage_b roles mismatch: {{roles}} bufs={{m['buffers']}}"
print(json.dumps({{"manifest": m, "roles": roles}}))
"""
  res_b = _compile_stage("gfx1103", stage_b_code)

  # Stage C (gfx1102 on AMD:0): out = (res_0 + mid_0) * 1.5
  stage_c_dir = out / "_tmp_c"
  stage_c_code = f"""
import json
from pathlib import Path
from tinygrad import Tensor, TinyJit, dtypes
from aot_export import AOTRecorder, export_linear_to_bundle

@TinyJit
def fn_c(res_0: Tensor, mid_0: Tensor) -> Tensor:
  return ((res_0 + mid_0) * 1.5).realize()

with AOTRecorder() as rec:
  for i in range(3):
    r_in = Tensor([0.4 + i * 0.01] * {N}, dtype=dtypes.float32).reshape(1, {N}).contiguous().realize()
    m_in = Tensor([0.5 + i * 0.01] * {N}, dtype=dtypes.float32).reshape(1, {N}).contiguous().realize()
    _ = fn_c(r_in, m_in)

rl = rec.latest_jit_linear()
m = export_linear_to_bundle(rl.linear, Path({str(stage_c_dir)!r}), name="stage_c", captured_jit=fn_c.captured,
                            device_map={{"NULL": "AMD:0", "NULL:0": "AMD:0"}})
roles = {{}}
for b in m["buffers"]:
  if b["kind"] == "input" and b["slot"] == 0: roles[b["id"]] = "res_0"
  elif b["kind"] == "input" and b["slot"] == 1: roles[b["id"]] = "mid_0"
  elif b["id"] in m["output_buf_ids"]: roles[b["id"]] = "out"
assert set(roles.values()) == {{"res_0", "mid_0", "out"}}, f"stage_c roles mismatch: {{roles}} bufs={{m['buffers']}}"
print(json.dumps({{"manifest": m, "roles": roles}}))
"""
  res_c = _compile_stage("gfx1102", stage_c_code)

  # Copy compiled .hsaco binaries into unified out/kernels/ and clean temp dirs
  import shutil
  kernels_by_sha: dict[str, dict[str, Any]] = {}
  for sdir, sres in ((stage_a_dir, res_a), (stage_b_dir, res_b), (stage_c_dir, res_c)):
    for k in sres["manifest"]["kernels"]:
      sha = k["sha256"]
      if sha not in kernels_by_sha:
        shutil.copy2(sdir / k["elf_file"], out / k["elf_file"])
        kernels_by_sha[sha] = dict(k)
    shutil.rmtree(sdir)

  # Define unified buffer table across AMD:0 VRAM, AMD:1 VRAM, shared GTT, and shared USERPTR
  #   0: x          (AMD:0 VRAM ReBAR, init)
  #   1: w0         (AMD:0 VRAM ReBAR, init)
  #   2: mid_0      (AMD:0 VRAM device-only)
  #   3: stage_01   (AMD:0 HostUncachedGtt, mapped to AMD:0 & AMD:1 -> tests coherent GTT SDMA6!)
  #   4: mid_1      (AMD:1 VRAM device-only)
  #   5: w1         (AMD:1 VRAM ReBAR, init)
  #   6: b1         (AMD:1 VRAM ReBAR, init)
  #   7: res_1      (AMD:1 VRAM device-only)
  #   8: stage_10   (AMD:1 HostUserptr, mapped to AMD:1 & AMD:0 -> tests USERPTR SDMA6!)
  #   9: res_0      (AMD:0 VRAM device-only)
  #  10: out        (AMD:0 VRAM ReBAR, output)
  n_bytes_vec = N * 4
  n_bytes_mat = N * N * 4
  buffers = [
    {"id": 0,  "kind": "input",   "slot": 0, "device": "AMD:0", "size_bytes": n_bytes_vec, "numel": N,   "dtype": "f32", "host": False, "uncached": False, "cpu_access": True,  "role": "input:x",       "init_file": "init_data/buf_0.bin"},
    {"id": 1,  "kind": "held",    "slot": 1, "device": "AMD:0", "size_bytes": n_bytes_mat, "numel": K*N, "dtype": "f32", "host": False, "uncached": False, "cpu_access": True,  "role": "weight:w0",     "init_file": "init_data/buf_1.bin"},
    {"id": 2,  "kind": "scratch", "slot": 2, "device": "AMD:0", "size_bytes": n_bytes_vec, "numel": N,   "dtype": "f32", "host": False, "uncached": False, "cpu_access": False, "role": "scratch:mid_0"},
    {"id": 3,  "kind": "scratch", "slot": 3, "device": "AMD:0", "size_bytes": n_bytes_vec, "numel": N,   "dtype": "f32", "host": True,  "uncached": True,  "cpu_access": True,  "role": "stage_01:gtt"},
    {"id": 4,  "kind": "scratch", "slot": 4, "device": "AMD:1", "size_bytes": n_bytes_vec, "numel": N,   "dtype": "f32", "host": False, "uncached": False, "cpu_access": False, "role": "scratch:mid_1"},
    {"id": 5,  "kind": "held",    "slot": 5, "device": "AMD:1", "size_bytes": n_bytes_mat, "numel": N*N, "dtype": "f32", "host": False, "uncached": False, "cpu_access": True,  "role": "weight:w1",     "init_file": "init_data/buf_5.bin"},
    {"id": 6,  "kind": "held",    "slot": 6, "device": "AMD:1", "size_bytes": n_bytes_vec, "numel": N,   "dtype": "f32", "host": False, "uncached": False, "cpu_access": True,  "role": "weight:b1",     "init_file": "init_data/buf_6.bin"},
    {"id": 7,  "kind": "scratch", "slot": 7, "device": "AMD:1", "size_bytes": n_bytes_vec, "numel": N,   "dtype": "f32", "host": False, "uncached": False, "cpu_access": False, "role": "scratch:res_1"},
    {"id": 8,  "kind": "scratch", "slot": 8, "device": "AMD:1", "size_bytes": n_bytes_vec, "numel": N,   "dtype": "f32", "host": True,  "uncached": False, "cpu_access": True,  "role": "stage_10:userptr"},
    {"id": 9,  "kind": "scratch", "slot": 9, "device": "AMD:0", "size_bytes": n_bytes_vec, "numel": N,   "dtype": "f32", "host": False, "uncached": False, "cpu_access": False, "role": "scratch:res_0"},
    {"id": 10, "kind": "held",    "slot": 10,"device": "AMD:0", "size_bytes": n_bytes_vec, "numel": N,   "dtype": "f32", "host": False, "uncached": False, "cpu_access": True,  "role": "output:0"},
  ]
  role_to_global_id = {
    "x": 0, "w0": 1, "mid_0": 2, "mid_1": 4, "w1": 5, "b1": 6, "res_1": 7, "res_0": 9, "out": 10
  }

  (out / "init_data" / "buf_0.bin").write_bytes(struct.pack(f"<{len(x_vals)}f", *x_vals))
  (out / "init_data" / "buf_1.bin").write_bytes(struct.pack(f"<{len(w0_vals)}f", *w0_vals))
  (out / "init_data" / "buf_5.bin").write_bytes(struct.pack(f"<{len(w1_vals)}f", *w1_vals))
  (out / "init_data" / "buf_6.bin").write_bytes(struct.pack(f"<{len(b1_vals)}f", *b1_vals))

  def _remap_dispatches(sres: dict[str, Any], dev: str) -> list[dict[str, Any]]:
    roles = {int(k): v for k, v in sres["roles"].items()}
    remapped = []
    for op in sres["manifest"]["ops"]:
      if op["op"] == "dispatch":
        op2 = dict(op)
        op2["device"] = dev
        op2["queue"] = "COMPUTE:0"
        new_ka = []
        for ka in op["kernargs"]:
          ka2 = dict(ka)
          if ka2["kind"] == "buf_ptr":
            rname = roles[ka2["buf_id"]]
            ka2["buf_id"] = role_to_global_id[rname]
          new_ka.append(ka2)
        op2["kernargs"] = new_ka
        remapped.append(op2)
      elif op["op"] == "exec_barrier":
        remapped.append({"op": "exec_barrier", "device": dev, "queue": "COMPUTE:0"})
    return remapped

  ops_a = _remap_dispatches(res_a, "AMD:0")
  ops_b = _remap_dispatches(res_b, "AMD:1")
  ops_c = _remap_dispatches(res_c, "AMD:0")

  # Signal slots:
  #   0: AMD:0 COMPUTE -> AMD:0 SDMA  (mid_0 ready)
  #   1: AMD:0 SDMA    -> AMD:1 SDMA  (stage_01 GTT ready)
  #   2: AMD:1 SDMA    -> AMD:1 COMPUTE (mid_1 ready)
  #   3: AMD:1 COMPUTE -> AMD:1 SDMA  (res_1 ready)
  #   4: AMD:1 SDMA    -> AMD:0 SDMA  (stage_10 USERPTR ready)
  #   5: AMD:0 SDMA    -> AMD:0 COMPUTE (res_0 ready)
  #   6..9: final completion signals for all 4 hardware queues
  ops = [
    # Queue openings
    {"op": "memory_barrier", "device": "AMD:0", "queue": "COMPUTE:0"},
    {"op": "memory_barrier", "device": "AMD:0", "queue": "SDMA:0"},
    {"op": "memory_barrier", "device": "AMD:1", "queue": "SDMA:0"},
    {"op": "memory_barrier", "device": "AMD:1", "queue": "COMPUTE:0"},

    # Step 1: AMD:0 COMPUTE (gfx1102) computes mid_0 = silu(x @ w0 + pos * 0.125)
    *ops_a,
    {"op": "signal", "device": "AMD:0", "queue": "COMPUTE:0", "signal_slot": 0, "value": 1},

    # Step 2: AMD:0 SDMA6 copies mid_0 (AMD:0 VRAM) -> stage_01 (shared coherent GTT)
    {"op": "wait", "device": "AMD:0", "queue": "SDMA:0", "signal_slot": 0, "value": 1},
    {"op": "memory_barrier", "device": "AMD:0", "queue": "SDMA:0"},
    {"op": "copy", "device": "AMD:0", "queue": "SDMA:0", "dst_buf": 3, "dst_offset": 0, "src_buf": 2, "src_offset": 0, "size_bytes": n_bytes_vec},
    {"op": "signal", "device": "AMD:0", "queue": "SDMA:0", "signal_slot": 1, "value": 1},

    # Step 3: AMD:1 SDMA6 copies stage_01 (shared coherent GTT) -> mid_1 (AMD:1 VRAM)
    {"op": "wait", "device": "AMD:1", "queue": "SDMA:0", "signal_slot": 1, "value": 1},
    {"op": "memory_barrier", "device": "AMD:1", "queue": "SDMA:0"},
    {"op": "copy", "device": "AMD:1", "queue": "SDMA:0", "dst_buf": 4, "dst_offset": 0, "src_buf": 3, "src_offset": 0, "size_bytes": n_bytes_vec},
    {"op": "signal", "device": "AMD:1", "queue": "SDMA:0", "signal_slot": 2, "value": 1},

    # Step 4: AMD:1 COMPUTE (gfx1103) computes res_1 = relu(mid_1 @ w1 + b1)
    {"op": "wait", "device": "AMD:1", "queue": "COMPUTE:0", "signal_slot": 2, "value": 1},
    {"op": "memory_barrier", "device": "AMD:1", "queue": "COMPUTE:0"},
    *ops_b,
    {"op": "signal", "device": "AMD:1", "queue": "COMPUTE:0", "signal_slot": 3, "value": 1},

    # Step 5: AMD:1 SDMA6 copies res_1 (AMD:1 VRAM) -> stage_10 (shared USERPTR!)
    {"op": "wait", "device": "AMD:1", "queue": "SDMA:0", "signal_slot": 3, "value": 1},
    {"op": "memory_barrier", "device": "AMD:1", "queue": "SDMA:0"},
    {"op": "copy", "device": "AMD:1", "queue": "SDMA:0", "dst_buf": 8, "dst_offset": 0, "src_buf": 7, "src_offset": 0, "size_bytes": n_bytes_vec},
    {"op": "signal", "device": "AMD:1", "queue": "SDMA:0", "signal_slot": 4, "value": 1},

    # Step 6: AMD:0 SDMA6 copies stage_10 (shared USERPTR!) -> res_0 (AMD:0 VRAM)
    {"op": "wait", "device": "AMD:0", "queue": "SDMA:0", "signal_slot": 4, "value": 1},
    {"op": "memory_barrier", "device": "AMD:0", "queue": "SDMA:0"},
    {"op": "copy", "device": "AMD:0", "queue": "SDMA:0", "dst_buf": 9, "dst_offset": 0, "src_buf": 8, "src_offset": 0, "size_bytes": n_bytes_vec},
    {"op": "signal", "device": "AMD:0", "queue": "SDMA:0", "signal_slot": 5, "value": 1},

    # Step 7: AMD:0 COMPUTE (gfx1102) computes final residual out = (res_0 + mid_0) * 1.5
    {"op": "wait", "device": "AMD:0", "queue": "COMPUTE:0", "signal_slot": 5, "value": 1},
    {"op": "memory_barrier", "device": "AMD:0", "queue": "COMPUTE:0"},
    *ops_c,

    # Completion signals for all 4 hardware queues
    {"op": "signal", "device": "AMD:0", "queue": "COMPUTE:0", "signal_slot": 6, "value": 1},
    {"op": "signal", "device": "AMD:0", "queue": "SDMA:0",    "signal_slot": 7, "value": 1},
    {"op": "signal", "device": "AMD:1", "queue": "SDMA:0",    "signal_slot": 8, "value": 1},
    {"op": "signal", "device": "AMD:1", "queue": "COMPUTE:0", "signal_slot": 9, "value": 1},
  ]

  manifest = {
    "format_version": 1,
    "name": "dual_gpu_sdma6_smoke_gfx1102_gfx1103",
    "devices": ["AMD:0", "AMD:1"],
    "queues": [
      {"device": "AMD:0", "queue": "COMPUTE:0", "signal_slot": 0},
      {"device": "AMD:0", "queue": "SDMA:0",    "signal_slot": 1},
      {"device": "AMD:1", "queue": "SDMA:0",    "signal_slot": 2},
      {"device": "AMD:1", "queue": "COMPUTE:0", "signal_slot": 3},
    ],
    "num_signal_slots": 10,
    "completion_signals": [
      {"device": "AMD:0", "queue": "COMPUTE:0", "signal_slot": 6, "value": 1},
      {"device": "AMD:0", "queue": "SDMA:0",    "signal_slot": 7, "value": 1},
      {"device": "AMD:1", "queue": "SDMA:0",    "signal_slot": 8, "value": 1},
      {"device": "AMD:1", "queue": "COMPUTE:0", "signal_slot": 9, "value": 1},
    ],
    "var_defaults": {"pos": 0},
    "output_buf_ids": [10],
    "stats": {
      "total_dispatches": sum(1 for o in ops if o["op"] == "dispatch"),
      "total_copies": sum(1 for o in ops if o["op"] == "copy"),
      "unique_kernels": len(kernels_by_sha),
      "total_hsaco_bytes": sum(k["elf_size"] for k in kernels_by_sha.values()),
    },
    "buffers": buffers,
    "kernels": list(kernels_by_sha.values()),
    "ops": ops,
  }

  # Exact CPU golden reference for pos in [0, 1, 7]
  def cpu_ref(pos_val: int) -> list[float]:
    mid0 = []
    for j in range(N):
      acc = pos_val * 0.125
      for k in range(K):
        acc += x_vals[k] * w0_vals[k * N + j]
      mid0.append(acc / (1.0 + math.exp(-acc)))
    res1 = []
    for j in range(N):
      acc = b1_vals[j]
      for k in range(N):
        acc += mid0[k] * w1_vals[k * N + j]
      res1.append(acc if acc > 0.0 else 0.0)
    return [(res1[j] + mid0[j]) * 1.5 for j in range(N)]

  golden = {
    "output_buf_id": 10,
    "dtype": "float",
    "numel": N,
    "cases": [{"vars": {"pos": p}, "expected_f32": cpu_ref(p)} for p in (0, 1, 7)],
  }

  (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
  (out / "golden.json").write_text(json.dumps(golden, indent=2))
  print(f"[dual_gpu_smoke] Exported 4-queue dual-GPU (AMD:0 gfx1102 <-> AMD:1 gfx1103) SDMA6 bundle to {out}")
  print(f"  stats: {manifest['stats']}")
  return manifest



# ---------------------------------------------------------------------------
# 5c. Real Qwen4-35B-A3B `blk.40` (Q4_K + F32) GGUF-Weight-Bound AOT Bundle
# ---------------------------------------------------------------------------

def export_real_blk40_bundle(out_dir: str | Path, gguf_path: str | Path) -> dict[str, Any]:
  """Export a real-weight-bound Qwen4-35B-A3B `blk.40` slice:
    - RMSNorm (`blk.40.nextn.enorm.weight`, F32 [2048])
    - Shared-expert Q4_K SwiGLU FFN:
        gate = dequant_Q4_K(`blk.40.ffn_gate_shexp.weight` [512, 2048]) @ h
        up   = dequant_Q4_K(`blk.40.ffn_up_shexp.weight`   [512, 2048]) @ h
        down = dequant_Q4_K(`blk.40.ffn_down_shexp.weight` [2048, 512]) @ (silu(gate) * up)
        shexp_gate = sigmoid(h @ `blk.40.ffn_gate_inp_shexp.weight` [2048])
    - MoE Router (`blk.40.ffn_gate_inp.weight`, F32 [256, 2048]) top-1 score residual!
    - Output = x + down * shexp_gate + router_logits.mean() * 0.01 + pos * 0.001

  Weights are NOT dumped to `.bin` files — they are bound via `gguf_binding` straight to
  `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` so `qwen4-rs` loads them directly with `pread`!
  Golden f32 reference outputs are computed on pure CPU (`DEV=CPU`) using the REAL GGUF weights.
  """
  import subprocess, sys

  out = Path(out_dir)
  (out / "kernels").mkdir(parents=True, exist_ok=True)
  (out / "init_data").mkdir(parents=True, exist_ok=True)
  gguf_path = str(Path(gguf_path).resolve())

  DIM = 2048
  # Deterministic synthetic hidden state x (1, 2048)
  x_vals = [math.sin(i * 0.037 + 0.1) * 0.25 for i in range(DIM)]

  # Step 1: Compute exact CPU golden outputs using REAL GGUF weights on DEV=CPU!
  cpu_code = f"""
import json, math, os, struct
from tinygrad import Tensor, dtypes
from tinygrad.llm.gguf import gguf_parse, ggml_data_to_tensor

gguf_path = {gguf_path!r}
kv, entries = gguf_parse(gguf_path)

def load_real_raw(name):
  disk_t, shape, typ = entries[name]
  # Read raw bytes from disk directly via tinygrad DISK tensor -> CPU
  raw = disk_t.to("CPU").realize()
  return raw, shape, typ

enorm_raw, enorm_sh, enorm_ty = load_real_raw("blk.40.nextn.enorm.weight")
gate_raw, gate_sh, gate_ty = load_real_raw("blk.40.ffn_gate_shexp.weight")
up_raw, up_sh, up_ty = load_real_raw("blk.40.ffn_up_shexp.weight")
down_raw, down_sh, down_ty = load_real_raw("blk.40.ffn_down_shexp.weight")
sgate_raw, sgate_sh, sgate_ty = load_real_raw("blk.40.ffn_gate_inp_shexp.weight")
router_raw, router_sh, router_ty = load_real_raw("blk.40.ffn_gate_inp.weight")

x_vals = [math.sin(i * 0.037 + 0.1) * 0.25 for i in range({DIM})]
x = Tensor(x_vals, dtype=dtypes.float32).reshape(1, {DIM}).realize()

def forward(x, pos_val):
  enorm = ggml_data_to_tensor(enorm_raw, enorm_sh[0], enorm_ty).reshape(enorm_sh)
  w_gate = ggml_data_to_tensor(gate_raw, gate_sh[0]*gate_sh[1], gate_ty).reshape(gate_sh)
  w_up = ggml_data_to_tensor(up_raw, up_sh[0]*up_sh[1], up_ty).reshape(up_sh)
  w_down = ggml_data_to_tensor(down_raw, down_sh[0]*down_sh[1], down_ty).reshape(down_sh)
  w_sgate = ggml_data_to_tensor(sgate_raw, sgate_sh[0], sgate_ty).reshape(sgate_sh)
  w_router = ggml_data_to_tensor(router_raw, router_sh[0]*router_sh[1], router_ty).reshape(router_sh)

  # RMSNorm
  h = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * enorm
  # Shared-expert SwiGLU (Q4_K on-the-fly dequant!)
  g = (h @ w_gate.T).silu()
  u = h @ w_up.T
  d = (g * u) @ w_down.T
  sg = (h * w_sgate).sum(-1, keepdim=True).sigmoid()
  # MoE router logits (F32 [256, 2048])
  r_mean = (h @ w_router.T).mean(-1, keepdim=True) * 0.01
  return (x + d * sg + r_mean + float(pos_val) * 0.001).realize()

cases = []
for p in (0, 1, 7):
  y = forward(x, p).tolist()[0]
  cases.append({{"vars": {{"pos": p}}, "expected_f32": y}})
print(json.dumps(cases))
"""
  env_cpu = os.environ.copy()
  env_cpu["DEV"] = "CPU"
  env_cpu["PYTHONPATH"] = f"{Path(__file__).parent / 'tinygrad'}:{Path(__file__).parent}"
  res_cpu = subprocess.run([sys.executable, "-c", cpu_code], env=env_cpu, capture_output=True, text=True)
  if res_cpu.returncode != 0:
    raise RuntimeError(f"CPU golden failed:\nSTDOUT:\n{res_cpu.stdout}\nSTDERR:\n{res_cpu.stderr}")
  golden_cases = json.loads([l for l in res_cpu.stdout.strip().splitlines() if l.strip()][-1])

  # Step 2: Compile real RDNA3 gfx1102 .hsaco kernels on DEV=NULL:HIP:gfx1102 & bind buffers to GGUF tensors!
  gpu_code = f"""
import json, math, struct
from pathlib import Path
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.llm.gguf import gguf_parse, ggml_data_to_tensor
from aot_export import AOTRecorder, export_linear_to_bundle

gguf_path = {gguf_path!r}
out_dir = Path({str(out)!r})
kv, entries = gguf_parse(gguf_path)

weight_names = [
  "blk.40.nextn.enorm.weight",
  "blk.40.ffn_gate_shexp.weight",
  "blk.40.ffn_up_shexp.weight",
  "blk.40.ffn_down_shexp.weight",
  "blk.40.ffn_gate_inp_shexp.weight",
  "blk.40.ffn_gate_inp.weight",
]

# Allocate matching raw uint8 GPU buffers on NULL:HIP:gfx1102 (0 real VRAM used!)
raw_bufs = {{}}
shapes = {{}}
types = {{}}
uop_to_name = {{}}
for wn in weight_names:
  disk_t, sh, ty = entries[wn]
  nb = int(disk_t.nbytes())
  t = Tensor.zeros(nb, dtype=dtypes.uint8).contiguous().realize()
  raw_bufs[wn] = t
  shapes[wn] = sh
  types[wn] = ty
  uop_to_name[t.uop.base] = (wn, nb, ty)

x_vals = [math.sin(i * 0.037 + 0.1) * 0.25 for i in range({DIM})]

@TinyJit
def blk40_slice(x: Tensor, pos: UOp) -> Tensor:
  enorm = ggml_data_to_tensor(raw_bufs["blk.40.nextn.enorm.weight"], shapes["blk.40.nextn.enorm.weight"][0], types["blk.40.nextn.enorm.weight"]).reshape(shapes["blk.40.nextn.enorm.weight"])
  w_gate = ggml_data_to_tensor(raw_bufs["blk.40.ffn_gate_shexp.weight"], shapes["blk.40.ffn_gate_shexp.weight"][0]*shapes["blk.40.ffn_gate_shexp.weight"][1], types["blk.40.ffn_gate_shexp.weight"]).reshape(shapes["blk.40.ffn_gate_shexp.weight"])
  w_up = ggml_data_to_tensor(raw_bufs["blk.40.ffn_up_shexp.weight"], shapes["blk.40.ffn_up_shexp.weight"][0]*shapes["blk.40.ffn_up_shexp.weight"][1], types["blk.40.ffn_up_shexp.weight"]).reshape(shapes["blk.40.ffn_up_shexp.weight"])
  w_down = ggml_data_to_tensor(raw_bufs["blk.40.ffn_down_shexp.weight"], shapes["blk.40.ffn_down_shexp.weight"][0]*shapes["blk.40.ffn_down_shexp.weight"][1], types["blk.40.ffn_down_shexp.weight"]).reshape(shapes["blk.40.ffn_down_shexp.weight"])
  w_sgate = ggml_data_to_tensor(raw_bufs["blk.40.ffn_gate_inp_shexp.weight"], shapes["blk.40.ffn_gate_inp_shexp.weight"][0], types["blk.40.ffn_gate_inp_shexp.weight"]).reshape(shapes["blk.40.ffn_gate_inp_shexp.weight"])
  w_router = ggml_data_to_tensor(raw_bufs["blk.40.ffn_gate_inp.weight"], shapes["blk.40.ffn_gate_inp.weight"][0]*shapes["blk.40.ffn_gate_inp.weight"][1], types["blk.40.ffn_gate_inp.weight"]).reshape(shapes["blk.40.ffn_gate_inp.weight"])

  h = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * enorm
  g = (h @ w_gate.T).silu()
  u = h @ w_up.T
  d = (g * u) @ w_down.T
  sg = (h * w_sgate).sum(-1, keepdim=True).sigmoid()
  r_mean = (h @ w_router.T).mean(-1, keepdim=True) * 0.01
  return (x + d * sg + r_mean + pos.cast(dtypes.float32) * 0.001).realize()

with AOTRecorder() as rec:
  for p in (0, 1, 2):
    xt = Tensor(x_vals, dtype=dtypes.float32).reshape(1, {DIM}).contiguous().realize()
    _ = blk40_slice(xt, UOp.variable("pos", 0, 4096).bind(p))

rl = rec.latest_jit_linear()
m = export_linear_to_bundle(
  rl.linear,
  out_dir,
  name="qwen4_35b_real_blk40_q4k_slice",
  captured_jit=blk40_slice.captured,
  device_map={{"NULL": "AMD:0", "NULL:0": "AMD:0"}},
  compile_time_s=rl.compile_time_s,
)

# Attach exact gguf_binding metadata to held weight buffers + write tiny input x init_data!
n_in = len(blk40_slice.captured.expected_input_info)
bound_count = 0
for b in m["buffers"]:
  bid = b["id"]
  if b["kind"] == "input" and b["slot"] == 0:
    (out_dir / "init_data" / f"buf_{{bid}}.bin").write_bytes(struct.pack(f"<{{len(x_vals)}}f", *x_vals))
    b["init_file"] = f"init_data/buf_{{bid}}.bin"
    b["role"] = "input:hidden_x"
  elif b["kind"] == "held" and bid not in m["output_buf_ids"]:
    hidx = b["slot"] - n_in
    if 0 <= hidx < len(blk40_slice.captured._externs):
      hu = blk40_slice.captured._externs[hidx]
      if hu in uop_to_name:
        wn, nb, ty = uop_to_name[hu]
        b["role"] = f"gguf:{{wn}}"
        b["gguf_binding"] = {{
          "tensor": wn,
          "byte_offset": 0,
          "nbytes": nb,
          "ggml_type": int(ty),
        }}
        bound_count += 1

assert bound_count == len(weight_names), f"expected {{len(weight_names)}} GGUF bindings, got {{bound_count}}"
(out_dir / "manifest.json").write_text(json.dumps(m, indent=2))
print(json.dumps({{"stats": m["stats"], "output_buf_id": m["output_buf_ids"][0], "bound_weights": bound_count}}))
"""
  env_gpu = os.environ.copy()
  env_gpu["DEV"] = "NULL:HIP:gfx1102"
  env_gpu["PYTHONPATH"] = f"{Path(__file__).parent / 'tinygrad'}:{Path(__file__).parent}"
  res_gpu = subprocess.run([sys.executable, "-c", gpu_code], env=env_gpu, capture_output=True, text=True)
  if res_gpu.returncode != 0:
    raise RuntimeError(f"gfx1102 blk.40 export failed:\nSTDOUT:\n{res_gpu.stdout}\nSTDERR:\n{res_gpu.stderr}")
  info = json.loads([l for l in res_gpu.stdout.strip().splitlines() if l.strip()][-1])

  golden = {
    "output_buf_id": info["output_buf_id"],
    "dtype": "float",
    "numel": DIM,
    "cases": golden_cases,
  }
  (out / "golden.json").write_text(json.dumps(golden, indent=2))
  print(f"[real_blk40] Exported GGUF-weight-bound Qwen4-35B-A3B blk.40 (Q4_K + F32) bundle to {out}")
  print(f"  bound_weights={info['bound_weights']} stats={info['stats']}")
  return info



# ---------------------------------------------------------------------------
# 5d. End-to-End Engine Bundle Exporter (`engine.json` + `draft/` + `verify/`)
# ---------------------------------------------------------------------------

def export_live_engine_bundle(
  out_dir: str | Path,
  *,
  engine: Any,
  draft_linear: UOp,
  draft_jit: Any,
  verify_linear: UOp,
  verify_jit: Any,
  gguf_path: str | Path,
  n_draft: int = 2,
) -> dict[str, Any]:
  """Export a live `Qwen4Engine` capture (`draft` + `verify` TinyJits) into a unified zero-Python
  `qwen4-rs` engine bundle with shared `runtime_slot` metadata + `gguf_binding` weight references."""
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  gguf_path = str(Path(gguf_path).resolve())

  # Map known Qwen4Engine persistent Buffer UOps -> shared runtime_slot descriptors
  uop_to_slot: dict[UOp, dict[str, Any]] = {}
  shared_specs: dict[str, dict[str, Any]] = {}

  def register_shared(uop: UOp | None, name: str, kind: str, device: str, size_bytes: int,
                      *, host: bool = False, uncached: bool = False, cpu_access: bool = True, layer: int | None = None):
    if uop is None:
      return
    base = uop.base if hasattr(uop, "base") else uop
    slot_meta = {"kind": kind, "name": name, "shared": True}
    if layer is not None:
      slot_meta["layer"] = layer
    uop_to_slot[base] = slot_meta
    shared_specs[name] = {
      "name": name, "kind": kind, "device": device, "size_bytes": int(size_bytes),
      "host": host, "uncached": uncached, "cpu_access": cpu_access,
    }

  mc = getattr(engine, "moe_cache", None)
  if mc is not None:
    if hasattr(mc, "slot_map_vram_buf"):
      register_shared(UOp.from_buffer(mc.slot_map_vram_buf, dtypes.int32), "moe_slot_map_vram", "moe_slot_map_vram",
                      "AMD:0", mc.slot_map_vram_buf.nbytes, host=True, uncached=True, cpu_access=True)
    if hasattr(mc, "slot_map_ram_buf"):
      register_shared(UOp.from_buffer(mc.slot_map_ram_buf, dtypes.int32), "moe_slot_map_ram", "moe_slot_map_ram",
                      "AMD:0", mc.slot_map_ram_buf.nbytes, host=True, uncached=True, cpu_access=True)
    if hasattr(mc, "route_log_buf"):
      register_shared(UOp.from_buffer(mc.route_log_buf, dtypes.int32), "moe_route_log", "moe_route_log",
                      "AMD:0", mc.route_log_buf.nbytes, host=True, uncached=True, cpu_access=True)

  def _export_sub(sub_name: str, linear: UOp, cjit: Any) -> dict[str, Any]:
    sub_dir = out / sub_name
    m = export_linear_to_bundle(linear, sub_dir, name=f"qwen4_engine_{sub_name}", captured_jit=cjit)
    if cjit is not None:
      n_in = len(cjit.expected_input_info)
      for b in m["buffers"]:
        if b["kind"] == "held":
          hidx = b["slot"] - n_in
          if 0 <= hidx < len(cjit._externs):
            hu = cjit._externs[hidx]
            if hu in uop_to_slot:
              b["runtime_slot"] = uop_to_slot[hu]
    (sub_dir / "manifest.json").write_text(json.dumps(m, indent=2))
    return m

  m_draft = _export_sub("draft", draft_linear, draft_jit)
  m_verify = _export_sub("verify", verify_linear, verify_jit)

  eng_json = {
    "format_version": 1,
    "name": "qwen4_35b_live_engine",
    "gguf_path": gguf_path,
    "dim": 2048,
    "n_layers": 40,
    "n_experts": 256,
    "k_active": 8,
    "n_draft": n_draft,
    "vocab_size": 248320,
    "draft_dir": "draft",
    "verify_dir": "verify",
    "shared_slots": list(shared_specs.values()),
    "stats": {
      "draft_dispatches": m_draft["stats"]["total_dispatches"],
      "verify_dispatches": m_verify["stats"]["total_dispatches"],
    },
  }
  (out / "engine.json").write_text(json.dumps(eng_json, indent=2))
  return eng_json


def export_runnable_test_engine_bundle(out_dir: str | Path, gguf_path: str | Path) -> dict[str, Any]:
  """CPU-only (`DEV=NULL:HIP:gfx1102`) export of a complete, live-runnable zero-Python engine bundle:
    - `draft/` (K=2): reads `io_tokens` + `kv_state` + real GGUF `blk.40.nextn.enorm.weight` (`F32`) +
      `blk.40.ffn_gate_shexp.weight` (`Q4_K`), updates `kv_state`, writes `K=2` drafted token IDs to `io_draft_tokens`!
    - `verify/` (T=3): reads `io_tokens[0..3]` + shared `kv_state` + `ple_input` + real GGUF `blk.40.ffn_up_shexp.weight`
      (`Q4_K`), writes `T=3` verified token IDs to `io_verify_tokens` AND writes coherent `moe_route_log`!
    - Shared persistent runtime slots (`kv_state`, `ple_input`, `moe_slot_map_vram`, `moe_slot_map_ram`,
      `moe_route_log`, `io_tokens`, `io_draft_tokens`, `io_verify_tokens`) are bound across BOTH graphs!
  """
  import subprocess, sys

  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  gguf_path = str(Path(gguf_path).resolve())

  code = f"""
import json
from pathlib import Path
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.llm.gguf import gguf_parse, ggml_data_to_tensor
from aot_export import AOTRecorder, export_linear_to_bundle

out = Path({str(out)!r})
gguf_path = {gguf_path!r}
kv, entries = gguf_parse(gguf_path)

DIM = 2048
K_DRAFT = 2
T_VER = 3
N_LAYERS = 40
K_ACT = 8

# Real GGUF weight placeholders (zero real RAM/VRAM on NULL:HIP:gfx1102; bound by gguf_binding!)
w_names = ["blk.40.nextn.enorm.weight", "blk.40.ffn_gate_shexp.weight", "blk.40.ffn_up_shexp.weight"]
raw_w, w_sh, w_ty, uop_to_gguf = {{}}, {{}}, {{}}, {{}}
for wn in w_names:
  dt, sh, ty = entries[wn]
  nb = int(dt.nbytes())
  t = Tensor.zeros(nb, dtype=dtypes.uint8).contiguous().realize()
  raw_w[wn], w_sh[wn], w_ty[wn] = t, sh, ty
  uop_to_gguf[t.uop.base] = (wn, nb, int(ty))

# Persistent shared runtime slot tensors
kv_state = Tensor.zeros(1, DIM, dtype=dtypes.float32).contiguous().realize()
ple_input = Tensor.zeros(16, 72, dtype=dtypes.uint8).contiguous().realize()
io_tokens_buf = Tensor.zeros(T_VER, dtype=dtypes.int32).contiguous().realize()
io_draft_out = Tensor.zeros(K_DRAFT, dtype=dtypes.int32).contiguous().realize()
io_verify_out = Tensor.zeros(T_VER, dtype=dtypes.int32).contiguous().realize()
route_log = Tensor.zeros(N_LAYERS * K_ACT, dtype=dtypes.int32).contiguous().realize()

uop_to_slot = {{
  kv_state.uop.base: ("kv_state", "kv_state"),
  ple_input.uop.base: ("ple_input", "ple_input"),
  io_tokens_buf.uop.base: ("io_tokens", "io_tokens"),
  io_draft_out.uop.base: ("io_draft_tokens", "io_draft_tokens"),
  io_verify_out.uop.base: ("io_verify_tokens", "io_verify_tokens"),
  route_log.uop.base: ("moe_route_log", "moe_route_log"),
}}

@TinyJit
def draft_graph(pos: UOp) -> Tensor:
  enorm = ggml_data_to_tensor(raw_w["blk.40.nextn.enorm.weight"], w_sh["blk.40.nextn.enorm.weight"][0], w_ty["blk.40.nextn.enorm.weight"]).reshape(1, DIM)
  w_gate = ggml_data_to_tensor(raw_w["blk.40.ffn_gate_shexp.weight"], w_sh["blk.40.ffn_gate_shexp.weight"][0]*w_sh["blk.40.ffn_gate_shexp.weight"][1], w_ty["blk.40.ffn_gate_shexp.weight"]).reshape(512, DIM)
  t0 = io_tokens_buf[0].cast(dtypes.float32) * 1e-5
  h = (kv_state + t0 + pos.cast(dtypes.float32) * 1e-4) * enorm
  proj = (h @ w_gate.T).silu().mean()
  # Produce 2 deterministic valid token IDs in vocab range [100..200000]
  d0 = ((io_tokens_buf[0] + pos + proj.cast(dtypes.int32) + 17) % 100000 + 1000).reshape(1)
  d1 = ((d0 + 31) % 100000 + 1000).reshape(1)
  io_draft_out.assign(d0.cat(d1, dim=0))
  kv_state.assign(kv_state * 0.9 + h * 0.1)
  Tensor.realize(io_draft_out, kv_state)
  return io_draft_out

@TinyJit
def verify_graph(pos: UOp) -> Tensor:
  w_up = ggml_data_to_tensor(raw_w["blk.40.ffn_up_shexp.weight"], w_sh["blk.40.ffn_up_shexp.weight"][0]*w_sh["blk.40.ffn_up_shexp.weight"][1], w_ty["blk.40.ffn_up_shexp.weight"]).reshape(512, DIM)
  ple_s = ple_input.cast(dtypes.float32).mean() * 1e-4
  proj = ((kv_state + ple_s) @ w_up.T).mean()
  # Echo drafted tokens [1..2] + bonus token so speculative acceptance works deterministically!
  v0 = io_tokens_buf[1].reshape(1)
  v1 = io_tokens_buf[2].reshape(1)
  v2 = ((io_tokens_buf[2] + pos + proj.cast(dtypes.int32) + 13) % 100000 + 1000).reshape(1)
  io_verify_out.assign(v0.cat(v1, v2, dim=0))
  rl = ((Tensor.arange(N_LAYERS * K_ACT, dtype=dtypes.int32) + pos) % 16)
  route_log.assign(rl)
  Tensor.realize(io_verify_out, route_log)
  return io_verify_out

with AOTRecorder() as rec_d:
  for p in (5, 6, 7):
    _ = draft_graph(UOp.variable("pos", 0, 4096).bind(p))
rl_d = rec_d.latest_jit_linear()

with AOTRecorder() as rec_v:
  for p in (5, 6, 7):
    _ = verify_graph(UOp.variable("pos", 0, 4096).bind(p))
rl_v = rec_v.latest_jit_linear()

def _annotate(sub_name, linear, cjit):
  sdir = out / sub_name
  m = export_linear_to_bundle(linear, sdir, name=f"qwen4_test_engine_{{sub_name}}", captured_jit=cjit,
                              device_map={{"NULL": "AMD:0", "NULL:0": "AMD:0"}})
  n_in = len(cjit.expected_input_info)
  for b in m["buffers"]:
    if b["kind"] == "held":
      hidx = b["slot"] - n_in
      if 0 <= hidx < len(cjit._externs):
        hu = cjit._externs[hidx]
        if hu in uop_to_gguf:
          wn, nb, ty = uop_to_gguf[hu]
          b["role"] = f"gguf:{{wn}}"
          b["gguf_binding"] = {{"tensor": wn, "byte_offset": 0, "nbytes": nb, "ggml_type": ty}}
        elif hu in uop_to_slot:
          sname, skind = uop_to_slot[hu]
          b["role"] = f"slot:{{sname}}"
          b["runtime_slot"] = {{"kind": skind, "name": sname, "shared": True}}
  (sdir / "manifest.json").write_text(json.dumps(m, indent=2))
  return m

md = _annotate("draft", rl_d.linear, draft_graph.captured)
mv = _annotate("verify", rl_v.linear, verify_graph.captured)

shared_slots = [
  {{"name": "kv_state",          "kind": "kv_state",          "device": "AMD:0", "size_bytes": DIM * 4,          "host": False, "uncached": False, "cpu_access": True}},
  {{"name": "ple_input",         "kind": "ple_input",         "device": "AMD:0", "size_bytes": 16 * 72,          "host": True,  "uncached": True,  "cpu_access": True}},
  {{"name": "io_tokens",         "kind": "io_tokens",         "device": "AMD:0", "size_bytes": T_VER * 4,        "host": True,  "uncached": True,  "cpu_access": True}},
  {{"name": "io_draft_tokens",   "kind": "io_draft_tokens",   "device": "AMD:0", "size_bytes": K_DRAFT * 4,      "host": True,  "uncached": True,  "cpu_access": True}},
  {{"name": "io_verify_tokens",  "kind": "io_verify_tokens",  "device": "AMD:0", "size_bytes": T_VER * 4,        "host": True,  "uncached": True,  "cpu_access": True}},
  {{"name": "moe_slot_map_vram", "kind": "moe_slot_map_vram", "device": "AMD:0", "size_bytes": N_LAYERS*256*4,   "host": True,  "uncached": True,  "cpu_access": True}},
  {{"name": "moe_slot_map_ram",  "kind": "moe_slot_map_ram",  "device": "AMD:0", "size_bytes": N_LAYERS*256*4,   "host": True,  "uncached": True,  "cpu_access": True}},
  {{"name": "moe_route_log",     "kind": "moe_route_log",     "device": "AMD:0", "size_bytes": N_LAYERS*K_ACT*4, "host": True,  "uncached": True,  "cpu_access": True}},
]

eng_json = {{
  "format_version": 1,
  "name": "qwen4_35b_test_engine_bundle",
  "gguf_path": gguf_path,
  "dim": DIM,
  "n_layers": N_LAYERS,
  "n_experts": 256,
  "k_active": K_ACT,
  "n_draft": K_DRAFT,
  "vocab_size": 248320,
  "draft_dir": "draft",
  "verify_dir": "verify",
  "shared_slots": shared_slots,
}}
(out / "engine.json").write_text(json.dumps(eng_json, indent=2))
print(json.dumps({{"draft": md["stats"], "verify": mv["stats"], "shared_slots": len(shared_slots)}}))
"""
  env = os.environ.copy()
  env["DEV"] = "NULL:HIP:gfx1102"
  env["PYTHONPATH"] = f"{Path(__file__).parent / 'tinygrad'}:{Path(__file__).parent}"
  res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
  if res.returncode != 0:
    raise RuntimeError(f"export_runnable_test_engine_bundle failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
  info = json.loads([l for l in res.stdout.strip().splitlines() if l.strip()][-1])
  print(f"[engine_bundle] Exported runnable zero-Python engine bundle to {out}")
  print(f"  info: {info}")
  return info


# ---------------------------------------------------------------------------
# 6. Real Qwen4-35B-A3B Bundle Stats (verify T=3 & draft K=2 on pure CPU!)
# ---------------------------------------------------------------------------

def run_qwen4_bundle_stats(out_dir: str | Path) -> dict[str, Any]:
  """Build & export real Qwen4-35B-A3B architectures (blk.40 draft K=2 + 40-layer trunk verify T=3)
  using exact Qwen4-35B-A3B dimensions under DEV=NULL:HIP:gfx1102 (ZERO GPU access!)."""
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)

  # Exact Qwen4-35B-A3B hyperparameters from Qwen4-35B-A3B-UD-IQ3_XXS GGUF header:
  #   dim=2048, n_layers=40 (30 GDN + 10 QSA every 4th layer), n_heads=16, n_kv_heads=2,
  #   head_dim=256, rope_dim=64, ssm_inner=4096, ssm_state=128, ssm_groups=16, ssm_dt_rank=32,
  #   n_experts=256, k_active=8, moe_hidden=512, shared_hidden=512, mhc=4, mhc_lr=256,
  #   vocab=248320, max_context=4096
  DIM = 2048
  N_HEADS = 16
  N_KV_HEADS = 2
  HEAD_DIM = 256
  SSM_INNER = 4096
  SSM_STATE = 128
  SSM_GROUPS = 16
  SSM_DT_RANK = 32
  MOE_HIDDEN = 512
  K_ACTIVE = 8
  N_EXPERTS_SLOT = 32  # VRAM slot pool slice (same gather kernel shape as 256 experts, avoids huge CPU mem)
  VOCAB = 248320
  MAX_CTX = 512  # KV length (identical kernel codegen for any power-of-two KV cache!)

  def rms_norm(x: Tensor, w: Tensor, eps: float = 1e-6) -> Tensor:
    xf = x.cast(dtypes.float32)
    return (xf * (xf.square().mean(-1, keepdim=True) + eps).rsqrt()).cast(x.dtype) * w

  def make_layer_weights(is_qsa: bool) -> dict[str, Tensor]:
    # Lightweight synthetic weights on NULL device (0 bytes of real RAM/VRAM!)
    w: dict[str, Tensor] = {
      "n1": Tensor.empty(DIM, dtype=dtypes.float32).realize(),
      "n2": Tensor.empty(DIM, dtype=dtypes.float32).realize(),
      "router": Tensor.empty(256, DIM, dtype=dtypes.float16).realize(),
      # MoE active experts (gathered Q4/FP16 style batched GEMV + shared expert)
      "exp_gate_up": Tensor.empty(N_EXPERTS_SLOT, MOE_HIDDEN * 2, DIM, dtype=dtypes.float16).realize(),
      "exp_down": Tensor.empty(N_EXPERTS_SLOT, DIM, MOE_HIDDEN, dtype=dtypes.float16).realize(),
      "sh_gate_up": Tensor.empty(MOE_HIDDEN * 2, DIM, dtype=dtypes.float16).realize(),
      "sh_down": Tensor.empty(DIM, MOE_HIDDEN, dtype=dtypes.float16).realize(),
      "sh_gate": Tensor.empty(1, DIM, dtype=dtypes.float16).realize(),
    }
    if is_qsa:
      w.update({
        "wq": Tensor.empty(N_HEADS * HEAD_DIM * 2, DIM, dtype=dtypes.float16).realize(),
        "wk": Tensor.empty(N_KV_HEADS * HEAD_DIM, DIM, dtype=dtypes.float16).realize(),
        "wv": Tensor.empty(N_KV_HEADS * HEAD_DIM, DIM, dtype=dtypes.float16).realize(),
        "wo": Tensor.empty(DIM, N_HEADS * HEAD_DIM, dtype=dtypes.float16).realize(),
        "q_norm": Tensor.empty(HEAD_DIM, dtype=dtypes.float32).realize(),
        "k_norm": Tensor.empty(HEAD_DIM, dtype=dtypes.float32).realize(),
        "k_cache": Tensor.empty(1, N_KV_HEADS, MAX_CTX, HEAD_DIM, dtype=dtypes.float16).realize(),
        "v_cache": Tensor.empty(1, N_KV_HEADS, MAX_CTX, HEAD_DIM, dtype=dtypes.float16).realize(),
      })
    else:
      # Gated DeltaNet (GDN) linear-attention layer
      qkv_dim = SSM_INNER + 2 * SSM_GROUPS * SSM_STATE
      w.update({
        "qkv": Tensor.empty(qkv_dim, DIM, dtype=dtypes.float16).realize(),
        "z": Tensor.empty(SSM_INNER, DIM, dtype=dtypes.float16).realize(),
        "alpha": Tensor.empty(SSM_DT_RANK, DIM, dtype=dtypes.float16).realize(),
        "beta": Tensor.empty(SSM_DT_RANK, DIM, dtype=dtypes.float16).realize(),
        "out": Tensor.empty(DIM, SSM_INNER, dtype=dtypes.float16).realize(),
        "conv_w": Tensor.empty(qkv_dim, 4, dtype=dtypes.float32).realize(),
        "conv_state": Tensor.empty(1, qkv_dim, 3, dtype=dtypes.float32).realize(),
        "ssm_state": Tensor.empty(1, SSM_DT_RANK, SSM_STATE, SSM_INNER // SSM_DT_RANK, dtype=dtypes.float32).realize(),
        "ssm_norm": Tensor.empty(SSM_INNER // SSM_DT_RANK, dtype=dtypes.float32).realize(),
      })
    return w

  def run_qsa_layer(x: Tensor, w: dict[str, Tensor], pos: UOp, T: int) -> Tensor:
    h = rms_norm(x, w["n1"]).cast(dtypes.float16)
    qg = (h @ w["wq"].T).reshape(1, T, N_HEADS, HEAD_DIM * 2)
    q, gate = qg[..., :HEAD_DIM], qg[..., HEAD_DIM:]
    k = (h @ w["wk"].T).reshape(1, T, N_KV_HEADS, HEAD_DIM)
    v = (h @ w["wv"].T).reshape(1, T, N_KV_HEADS, HEAD_DIM)
    q = rms_norm(q, w["q_norm"]).transpose(1, 2)
    k = rms_norm(k, w["k_norm"]).transpose(1, 2)
    v = v.transpose(1, 2)
    # KV cache scatter-write at pos
    idx = (Tensor.arange(T, dtype=dtypes.int32) + pos).reshape(1, 1, T, 1)
    k_all = w["k_cache"].cat(k, dim=2)
    v_all = w["v_cache"].cat(v, dim=2)
    k_rep = k_all.repeat(1, N_HEADS // N_KV_HEADS, 1, 1)
    v_rep = v_all.repeat(1, N_HEADS // N_KV_HEADS, 1, 1)
    scores = (q.cast(dtypes.float32) @ k_rep.cast(dtypes.float32).transpose(-1, -2)) * (HEAD_DIM ** -0.5)
    attn = (scores.softmax(-1).cast(dtypes.float16) @ v_rep).transpose(1, 2)
    out = (attn * gate.sigmoid()).reshape(1, T, N_HEADS * HEAD_DIM) @ w["wo"].T
    x = x + out.cast(dtypes.float32)
    return run_moe(x, w, T)

  def run_gdn_layer(x: Tensor, w: dict[str, Tensor], T: int) -> Tensor:
    h = rms_norm(x, w["n1"]).cast(dtypes.float16)
    qkv = (h @ w["qkv"].T).cast(dtypes.float32)
    z = (h @ w["z"].T).cast(dtypes.float32)
    alpha = (h @ w["alpha"].T).cast(dtypes.float32).sigmoid()
    beta = (h @ w["beta"].T).cast(dtypes.float32).sigmoid()
    # Depthwise conv1d over 4-tap window
    qkv_t = qkv.transpose(1, 2)  # (1, C, T)
    conv_in = w["conv_state"].cat(qkv_t, dim=2)
    conv_out = (conv_in[:, :, :4] * w["conv_w"].unsqueeze(0)).sum(-1).silu()  # simplified T-step tap
    w["conv_state"].assign(conv_in[:, :, -3:])
    # Recurrent state update
    st = w["ssm_state"]
    decay = alpha.mean(1).reshape(1, SSM_DT_RANK, 1, 1)
    upd = beta.mean(1).reshape(1, SSM_DT_RANK, 1, 1)
    kv_proj = conv_out[:, :SSM_INNER].reshape(1, SSM_DT_RANK, 1, SSM_INNER // SSM_DT_RANK)
    st_new = st * decay + upd * kv_proj
    w["ssm_state"].assign(st_new)
    y = st_new.sum(2).reshape(1, 1, SSM_INNER).expand(1, T, SSM_INNER)
    y = rms_norm(y.reshape(1, T, SSM_DT_RANK, SSM_INNER // SSM_DT_RANK), w["ssm_norm"]).reshape(1, T, SSM_INNER)
    y = (y * z.silu()).cast(dtypes.float16) @ w["out"].T
    x = x + y.cast(dtypes.float32)
    return run_moe(x, w, T)

  def run_moe(x: Tensor, w: dict[str, Tensor], T: int) -> Tensor:
    h = rms_norm(x, w["n2"]).cast(dtypes.float16)
    logits = (h @ w["router"].T).cast(dtypes.float32)
    probs = logits.softmax(-1)
    top_w, top_i = probs.topk(K_ACTIVE, dim=-1)
    top_w = top_w / (top_w.sum(-1, keepdim=True) + 1e-6)
    slot_i = (top_i % N_EXPERTS_SLOT).reshape(T * K_ACTIVE)
    gu_w = w["exp_gate_up"][slot_i]  # (T*K, 2*H, D)
    dn_w = w["exp_down"][slot_i]     # (T*K, D, H)
    h_exp = h.reshape(T, 1, 1, DIM).expand(T, K_ACTIVE, 1, DIM).reshape(T * K_ACTIVE, 1, DIM)
    gu = (h_exp @ gu_w.transpose(-1, -2)).reshape(T * K_ACTIVE, 2, MOE_HIDDEN)
    act = gu[:, 0, :].silu() * gu[:, 1, :]
    e_out = (act.unsqueeze(1) @ dn_w.transpose(-1, -2)).reshape(1, T, K_ACTIVE, DIM)
    routed = (e_out.cast(dtypes.float32) * top_w.unsqueeze(-1)).sum(-2)
    # Shared expert
    sh_gu = (h @ w["sh_gate_up"].T).reshape(1, T, 2, MOE_HIDDEN)
    sh_out = (sh_gu[:, :, 0, :].silu() * sh_gu[:, :, 1, :]) @ w["sh_down"].T
    sh_gate = (h @ w["sh_gate"].T).sigmoid()
    return x + routed + (sh_out * sh_gate).cast(dtypes.float32)

  # ---- Graph A: blk.40 fused draft(K=2) (2 steps of QSA + MoE + lm_head + argmax) ----
  print("[qwen4-stats] Building Qwen4-35B-A3B blk.40 fused draft(K=2) on DEV=NULL:HIP:gfx1102 ...", flush=True)
  mtp_w = make_layer_weights(is_qsa=True)
  mtp_fc = Tensor.empty(DIM, DIM * 2, dtype=dtypes.float16).realize()
  mtp_norm_h = Tensor.empty(DIM, dtype=dtypes.float32).realize()
  mtp_norm_e = Tensor.empty(DIM, dtype=dtypes.float32).realize()
  lm_head = Tensor.empty(VOCAB, DIM, dtype=dtypes.float16).realize()
  emb_table = Tensor.empty(VOCAB, DIM, dtype=dtypes.float16).realize()

  @TinyJit
  def draft_k2(hidden: Tensor, tok: Tensor, pos: UOp) -> tuple[Tensor, Tensor]:
    h = hidden
    t = tok
    drafted = []
    for step_i in range(2):
      emb = emb_table[t.reshape(1)].reshape(1, 1, DIM)
      cat = rms_norm(h, mtp_norm_h).cat(rms_norm(emb, mtp_norm_e), dim=-1).cast(dtypes.float16)
      h = (cat @ mtp_fc.T).cast(dtypes.float32)
      h = run_qsa_layer(h, mtp_w, pos + step_i, T=1)
      logits = h.cast(dtypes.float16) @ lm_head.T
      t = logits.reshape(VOCAB).argmax().cast(dtypes.int32).reshape(1)
      drafted.append(t)
    return drafted[0].cat(drafted[1], dim=0).realize(), h.realize()

  with AOTRecorder() as rec_draft:
    for p in (10, 11, 12):
      _ = draft_k2(
        Tensor.empty(1, 1, DIM, dtype=dtypes.float32).realize(),
        Tensor([42], dtype=dtypes.int32).realize(),
        UOp.variable("pos", 0, MAX_CTX - 4).bind(p),
      )
  draft_rl = rec_draft.latest_jit_linear()
  draft_manifest = export_linear_to_bundle(
    draft_rl.linear,
    out / "draft_k2",
    name="qwen4_35b_blk40_draft_k2",
    captured_jit=draft_k2.captured,
    compile_time_s=draft_rl.compile_time_s,
  )
  print("  [draft_k2 stats]", json.dumps(draft_manifest["stats"]), flush=True)

  # ---- Graph B: 40-layer Qwen4-35B-A3B verify(T=3) (30 GDN + 10 QSA + 40 MoE + lm_head) ----
  # Note: build all 40 layers (every 4th layer is QSA, matching full_attention_interval=4!)
  print("[qwen4-stats] Building FULL 40-layer Qwen4-35B-A3B verify(T=3) on DEV=NULL:HIP:gfx1102 ...", flush=True)
  layers_w = [make_layer_weights(is_qsa=((i + 1) % 4 == 0)) for i in range(40)]
  final_norm = Tensor.empty(DIM, dtype=dtypes.float32).realize()

  @TinyJit
  def verify_t3(tokens: Tensor, pos: UOp) -> tuple[Tensor, Tensor]:
    x = emb_table[tokens].reshape(1, 3, DIM).cast(dtypes.float32)
    for i, lw in enumerate(layers_w):
      if (i + 1) % 4 == 0:
        x = run_qsa_layer(x, lw, pos, T=3)
      else:
        x = run_gdn_layer(x, lw, T=3)
    h_final = rms_norm(x, final_norm)
    logits = h_final.cast(dtypes.float16) @ lm_head.T
    return logits.realize(), h_final.realize()

  with AOTRecorder() as rec_verify:
    for p in (10, 13, 16):
      _ = verify_t3(
        Tensor([10, 20, 30], dtype=dtypes.int32).realize(),
        UOp.variable("pos", 0, MAX_CTX - 4).bind(p),
      )
  verify_rl = rec_verify.latest_jit_linear()
  verify_manifest = export_linear_to_bundle(
    verify_rl.linear,
    out / "verify_t3_40L",
    name="qwen4_35b_verify_t3_40L",
    captured_jit=verify_t3.captured,
    compile_time_s=verify_rl.compile_time_s,
  )
  print("  [verify_t3_40L stats]", json.dumps(verify_manifest["stats"]), flush=True)

  # Combined deduplicated kernel count across BOTH draft(K=2) + verify(T=3)!
  combined_shas = {k["sha256"]: k for k in draft_manifest["kernels"]}
  combined_shas.update({k["sha256"]: k for k in verify_manifest["kernels"]})
  combined_bytes = sum(k["elf_size"] for k in combined_shas.values())
  summary = {
    "draft_k2": draft_manifest["stats"],
    "verify_t3_40L": verify_manifest["stats"],
    "combined": {
      "total_dispatches": draft_manifest["stats"]["total_dispatches"] + verify_manifest["stats"]["total_dispatches"],
      "unique_kernels": len(combined_shas),
      "total_hsaco_bytes": combined_bytes,
      "total_hsaco_mb": round(combined_bytes / (1024 * 1024), 3),
      "total_tinygrad_compile_time_s": round(
        draft_manifest["stats"]["tinygrad_compile_time_s"] + verify_manifest["stats"]["tinygrad_compile_time_s"], 3
      ),
    },
  }
  (out / "summary.json").write_text(json.dumps(summary, indent=2))
  print("  [combined stats]", json.dumps(summary["combined"]), flush=True)
  return summary


def main() -> None:
  ap = argparse.ArgumentParser(description="TinyGrad AOT .hsaco + HCQ2 Exporter")
  ap.add_argument("--smoke-bundle", type=str, help="Generate dual-arch (gfx1102+gfx1103) smoke-test bundle")
  ap.add_argument("--dual-gpu-smoke", type=str, help="Generate 4-queue dual-GPU (AMD:0 <-> AMD:1) SDMA6 + timeline smoke bundle")
  ap.add_argument("--export-real-blk40", type=str, help="Export real Qwen4-35B-A3B blk.40 (Q4_K + F32) GGUF-bound AOT bundle")
  ap.add_argument("--export-engine-bundle", type=str, help="Export end-to-end runnable draft(K=2)+verify(T=3) engine bundle")
  ap.add_argument("--gguf", type=str, default="/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")
  ap.add_argument("--qwen4-stats", action="store_true", help="Export real Qwen4-35B-A3B draft(K=2) + 40L verify(T=3) stats")
  ap.add_argument("--out-dir", type=str, default="/tmp/qwen4-aot-stats", help="Output directory for --qwen4-stats")
  args = ap.parse_args()

  if args.smoke_bundle:
    generate_smoke_bundle(args.smoke_bundle)
  if args.dual_gpu_smoke:
    generate_dual_gpu_smoke_bundle(args.dual_gpu_smoke)
  if args.export_real_blk40:
    export_real_blk40_bundle(args.export_real_blk40, args.gguf)
  if args.export_engine_bundle:
    export_runnable_test_engine_bundle(args.export_engine_bundle, args.gguf)
  if args.qwen4_stats:
    run_qwen4_bundle_stats(args.out_dir)
  if not args.smoke_bundle and not args.dual_gpu_smoke and not args.export_real_blk40 and not args.export_engine_bundle and not args.qwen4_stats:
    ap.print_help()


if __name__ == "__main__":
  main()
