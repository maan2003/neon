"""First-class DFlash-2 Speculative Decoding Runner for Qwen4Engine & server.py.

Implements ``DFlash2SpeculativeRunner`` matching the exact ``MTPSpeculativeRunner``
contract consumed by ``engine.py`` and ``server.py``:
  - ``prefill_range(seq, start_pos=0, init_pending_h=None, *, on_prefill_chunk=None)``
  - ``generate_rounds(tokens, *, max_tokens=None, start_pos=0, init_pending_h=None, ...)``
  - ``last_committed_ids`` / ``last_pending_h`` exact multi-turn prefix reuse
  - Full ``max_context = 32768`` (``fast_qsa``, ``sparse_qsa`` / ``RDNA3_QSA_INDEXER=1``,
    ``--kv-device AMD:0:host``, chunked ``@TinyJit`` prefill + pipelined NVMe PLE prefetch)
  - Fast 2-kernel RDNA3 ``rdna3_compact_topk_topp_sample`` for stochastic ``T = K + 1``
    verification (replaces slow ~2.0 ms TinyGrad ``_compact_filtered_probs_gpu`` with
    ~0.08 ms hand-forged HIP kernels and zero JIT recompiles across temperature changes!)
  - Rock-solid ``ExclusiveMoECache`` async swap ordering (exact GPU sync before
    ``on_prefill_chunk`` and before ``finally: on_before_verify()``, plus full accounting
    of both ``on_before_verify`` and ``on_verify_step`` in ``MTPStats``).
"""

from __future__ import annotations

import os
import random
import struct
import time
from typing import Any, Callable, Iterator

from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.helpers import unwrap
from tinygrad.llm.model import GatedDeltaNetBlock, Transformer, TransformerBlock, _amd_target, precompute_freqs_cis

from dflash2_qwen4 import DEFAULT_DFLASH2_DIR, Qwen4DFlash2Head, choose_dynamic_k, parse_dynamic_k, verify_stochastic_sparse
from mtp_qwen4 import (
  MTPStats,
  _RecurrentRollback,
  _StaticFloat32Buf,
  _StaticInt32Buf,
  _attend_fast_qsa,
  _attend_sparse_qsa,
  _attend_sparse_qsa_prefill,
  _can_fused_hc_trunk,
  _compact_filtered_probs_gpu,
  _embed_tokens,
  _gdn_attention_capture,
  _hc_mix_from_xn_fused,
  _model_device,
  _pad_sdot4_context,
  _ple_forward_capture,
  _project_logits,
  _qsa_block_fast,
  _qsa_block_sparse_prefill,
  _token_input_device,
)

try:
  from rdna3_sampling_kernels import (
    is_rdna3_sampling_supported as _rdna3_samp_ok,
    rdna3_argmax_vocab as _rdna3_argmax,
    rdna3_compact_topk_topp_sample as _rdna3_topk_topp,
  )
except Exception:
  def _rdna3_samp_ok(dev: str) -> bool: return False
  _rdna3_argmax = None  # type: ignore
  _rdna3_topk_topp = None  # type: ignore


class _DFlashPrefixSentinel:
  """Non-None marker stored in ``last_pending_h`` so ``Qwen4Engine._compute_prefix_resume``
  recognizes warm multi-turn trunk + DFlash-2 KV prefix state without allocating a dummy Tensor."""

  def __repr__(self) -> str:
    return "<DFlash2PrefixReady>"


DFLASH_PREFIX_SENTINEL = _DFlashPrefixSentinel()


class _StaticUint32Buf:
  """Preallocated (n,) uint32 Tensor directly on target device (host=True on AMD) for io_tree_meta / io_commit_meta."""

  def __init__(self, n: int, device: str = "CPU"):
    self.n = int(n)
    self._fmt = f"<{self.n}I"
    dev = Device.canonicalize(device)
    self.device = dev
    self._mv = None
    if dev.startswith("AMD"):
      buf = Buffer(dev, self.n * 4, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True)
      self._buf = buf
      self._mv = buf.host.mv
      self.tensor = Tensor(UOp.from_buffer(buf, dtypes.uint32))
      struct.pack_into(self._fmt, self._mv, 0, *([0] * self.n))
    elif dev == "CPU":
      self.tensor = Tensor.zeros(self.n, dtype=dtypes.uint32, device="CPU").contiguous().realize()
      self._buf = self.tensor._buffer()
      self._mv = self._buf.as_memoryview(allow_zero_copy=True)
    else:
      self.tensor = Tensor.zeros(self.n, dtype=dtypes.uint32, device=dev).contiguous().realize()
      self._buf = self.tensor._buffer()

  def write(self, vals: list[int]) -> Tensor:
    padded = [int(v) & 0xFFFFFFFF for v in vals[: self.n]]
    if len(padded) < self.n:
      padded.extend([0] * (self.n - len(padded)))
    if self._mv is not None:
      struct.pack_into(self._fmt, self._mv, 0, *padded)
    else:
      self.tensor.assign(Tensor(padded, dtype=dtypes.uint32, device=self.device)).realize()
    return self.tensor


def estimate_dflash2_vram_mb(
  weight_dtype: str = "q8",
  codebooks_device: str = "host",
  kv_window: int = 2048,
) -> float:
  """Conservative VRAM footprint estimate (MiB) for ``Qwen4DFlash2Head`` on AMD:0.

  Includes weights + sliding-window ring KV + activation/headroom margin so
  ``ExclusiveMoECache`` auto-sizing stays safely within 8 GiB VRAM even at 32K context.
  """
  wt = (weight_dtype or "q8").lower()
  if wt == "q8":
    weights_mb = 290.0
  elif wt == "fp32":
    weights_mb = 1050.0
  else:
    weights_mb = 525.0
  kv_bytes = 5 * 2 * 2 * int(kv_window) * 128 * (4 if wt == "fp32" else 2) + int(kv_window) * 4
  kv_mb = kv_bytes / 1048576.0
  cb_mb = 245.0 if (codebooks_device or "host").lower() == "vram" else 0.0
  # 54 MiB headroom for DFlash-2 activations + T=4 verify peak scratch
  return weights_mb + kv_mb + cb_mb + 54.0


def _ensure_trunk_states_initialized(
  model: Transformer,
  dev: str,
  max_t: int,
  kv_device: str | None = None,
) -> None:
  """Allocate & realize all 40L trunk stateful buffers + shared ``freqs_cis`` (no blk.40!)."""
  hc_cnt = model.config.hc.count if model.config.hc is not None else 1
  dummy = Tensor.zeros(1, max_t, hc_cnt, model.config.dim, dtype=dtypes.float32, device=dev)
  min_freqs = model.max_context + max_t

  kv_target_dev: str | None = None
  kv_host_pinned = False
  kp_vram = False
  if kv_device is not None and kv_device.strip():
    try:
      from exclusive_moe_cache import resolve_kv_device, resolve_kv_kp_vram
      kv_target_dev, kv_host_pinned, _ = resolve_kv_device(kv_device, model.max_context)
      kp_vram = resolve_kv_kp_vram(kv_device, model.max_context)
    except ImportError:
      kv_target_dev = kv_device.strip()
      kv_host_pinned = kv_target_dev.upper().startswith("AMD:1")
    if Device.canonicalize(kv_target_dev) == Device.canonicalize(dev) and not kv_host_pinned:
      kv_target_dev = None

  to_realize: list[Tensor] = []
  shared_freqs: dict[tuple, Tensor] = {}
  shared_kv_freqs: dict[tuple, Tensor] = {}
  for blk in model.blk:
    if isinstance(blk, TransformerBlock) and kv_target_dev is not None:
      if not hasattr(blk, "cache_kv"):
        blk._kv_device = kv_target_dev
        blk._kv_host_pinned = kv_host_pinned
        blk._kp_vram = kp_vram
    blk._init_state(dummy)
    if hasattr(blk, "ple"):
      blk.ple._init_state(dummy)
      if hasattr(blk.ple, "conv_state") and not blk.ple.conv_state.uop.is_realized:
        to_realize.append(blk.ple.conv_state)
    if isinstance(blk, GatedDeltaNetBlock):
      if not blk.recurrent_state.uop.is_realized:
        to_realize.append(blk.recurrent_state)
      if hasattr(blk, "conv_state") and not blk.conv_state.uop.is_realized:
        to_realize.append(blk.conv_state)
    if isinstance(blk, TransformerBlock):
      # Share 1x freqs_cis across all 10 QSA layers (+144 MiB VRAM @ 32K!)
      fkey = (blk.config.rope_dim, min_freqs, blk.config.rope_theta, blk.config.yarn, str(blk.freqs_cis.device))
      if fkey not in shared_freqs:
        if int(blk.freqs_cis.shape[0]) < min_freqs:
          blk.freqs_cis = precompute_freqs_cis(
            blk.config.rope_dim, min_freqs, blk.config.rope_theta,
            device=blk.freqs_cis.device, yarn=blk.config.yarn,
          )
        shared_freqs[fkey] = blk.freqs_cis
        if not blk.freqs_cis.uop.is_realized:
          to_realize.append(blk.freqs_cis)
      else:
        blk.freqs_cis = shared_freqs[fkey]
      # Share 1x _kv_freqs_cis on kv_dev when cache_kv is offloaded to another device
      b_kv_dev = blk.cache_kv.device
      if isinstance(b_kv_dev, str) and Device.canonicalize(b_kv_dev) != Device.canonicalize(dev):
        kfkey = (blk.config.rope_dim, min_freqs, blk.config.rope_theta, blk.config.yarn, str(b_kv_dev))
        if kfkey not in shared_kv_freqs:
          b_kv_host = bool(getattr(blk, "_kv_host_pinned", False))
          if b_kv_host and b_kv_dev.split(":")[0] == "AMD":
            import ctypes as _ctypes
            from tinygrad.llm.model import _alloc_zero_buf
            fc_cpu = precompute_freqs_cis(
              blk.config.rope_dim, min_freqs, blk.config.rope_theta,
              device="CPU", yarn=blk.config.yarn,
            ).contiguous().realize()
            fc_kv = _alloc_zero_buf(tuple(int(d) for d in fc_cpu.shape), fc_cpu.dtype, b_kv_dev, host_pinned=True)
            _ctypes.memmove(fc_kv.uop.buffer.host.addr, bytes(fc_cpu.uop.buffer.as_memoryview()), fc_cpu.nbytes())
            shared_kv_freqs[kfkey] = fc_kv
          else:
            fc_kv = precompute_freqs_cis(
              blk.config.rope_dim, min_freqs, blk.config.rope_theta,
              device=b_kv_dev, yarn=blk.config.yarn,
            )
            shared_kv_freqs[kfkey] = fc_kv
            to_realize.append(fc_kv)
        blk._kv_freqs_cis = shared_kv_freqs[kfkey]
      if not blk.cache_kv.uop.is_realized:
        to_realize.append(blk.cache_kv)
      if hasattr(blk, "_attn_sinks_kv") and not blk._attn_sinks_kv.uop.is_realized:
        to_realize.append(blk._attn_sinks_kv)
      if blk.indexer is not None and hasattr(blk.indexer, "cache_kg") and not blk.indexer.cache_kg.uop.is_realized:
        to_realize.append(blk.indexer.cache_kg)
      if blk.indexer is not None and hasattr(blk.indexer, "cache_kp") and not blk.indexer.cache_kp.uop.is_realized:
        to_realize.append(blk.indexer.cache_kp)
      if blk.indexer is not None and hasattr(blk.indexer, "_k_norm_w_kv") and not blk.indexer._k_norm_w_kv.uop.is_realized:
        to_realize.append(blk.indexer._k_norm_w_kv)

  # Pre-realize tiny 1D norm/conv weights once at init so RDNA3 fused microkernels emit 0 runtime cast kernels
  if int(os.environ.get("AMD_FUSED_MICROKERNELS", "1")) and (_amd_target(dev) or (0,))[0] == 11:
    for blk in model.blk:
      for hcn in ("hc_attn", "hc_ffn"):
        hc = getattr(blk, hcn, None)
        if hc is not None and hasattr(hc, "norm") and (not hc.norm.weight.uop.is_realized or hc.norm.weight.dtype != dtypes.float32):
          hc.norm.weight = hc.norm.weight.float().contiguous()
          to_realize.append(hc.norm.weight)
      for nrm_n in ("attn_norm", "ffn_norm"):
        nrm = getattr(blk, nrm_n, None)
        if nrm is not None and getattr(nrm, "weight", None) is not None and (not nrm.weight.uop.is_realized or nrm.weight.dtype != dtypes.float32):
          nrm.weight = nrm.weight.float().contiguous()
          to_realize.append(nrm.weight)
      if hasattr(blk, "ffn_gate_inp_shexp") and isinstance(blk.ffn_gate_inp_shexp, dict) and "weight" in blk.ffn_gate_inp_shexp:
        w_sh = blk.ffn_gate_inp_shexp["weight"]
        if not w_sh.uop.is_realized or w_sh.dtype != dtypes.float32:
          blk.ffn_gate_inp_shexp["weight"] = w_sh.float().contiguous()
          to_realize.append(blk.ffn_gate_inp_shexp["weight"])
      if isinstance(blk, GatedDeltaNetBlock):
        if not blk.ssm_norm.weight.uop.is_realized or blk.ssm_norm.weight.dtype != dtypes.float32:
          blk.ssm_norm.weight = blk.ssm_norm.weight.float().contiguous()
          to_realize.append(blk.ssm_norm.weight)
        if not blk.ssm_conv1d["weight"].uop.is_realized or blk.ssm_conv1d["weight"].dtype != dtypes.float32:
          blk.ssm_conv1d["weight"] = blk.ssm_conv1d["weight"].float().contiguous()
          to_realize.append(blk.ssm_conv1d["weight"])
        if not blk.ssm_dt["bias"].uop.is_realized or blk.ssm_dt["bias"].dtype != dtypes.float32:
          blk.ssm_dt["bias"] = blk.ssm_dt["bias"].float().contiguous()
          to_realize.append(blk.ssm_dt["bias"])
        if not blk.ssm_a.uop.is_realized or blk.ssm_a.dtype != dtypes.float32:
          blk.ssm_a = blk.ssm_a.float().contiguous()
          to_realize.append(blk.ssm_a)
    if hasattr(model, "output_hc") and hasattr(model.output_hc, "norm"):
      if not model.output_hc.norm.weight.uop.is_realized or model.output_hc.norm.weight.dtype != dtypes.float32:
        model.output_hc.norm.weight = model.output_hc.norm.weight.float().contiguous()
        to_realize.append(model.output_hc.norm.weight)

  if to_realize:
    Tensor.realize(*to_realize)


def _reset_trunk_states(model: Transformer) -> None:
  """Zero recurrent/conv states in place (preserves buffer addresses for @TinyJit)."""
  to_realize: list[Tensor] = []
  for blk in model.blk:
    if isinstance(blk, GatedDeltaNetBlock):
      to_realize.append(blk.recurrent_state.assign(Tensor.zeros_like(blk.recurrent_state)))
      if hasattr(blk, "conv_state"):
        to_realize.append(blk.conv_state.assign(Tensor.zeros_like(blk.conv_state)))
    if hasattr(blk, "ple") and hasattr(blk.ple, "conv_state"):
      to_realize.append(blk.ple.conv_state.assign(Tensor.zeros_like(blk.ple.conv_state)))
  if to_realize:
    Tensor.realize(*to_realize)


def _prefill_trunk_with_taps(
  model: Transformer,
  toks_c: Tensor,
  sp: int | UOp,
  capture_blk_ids: tuple[int, ...],
  *,
  fast_qsa: bool,
  use_rdna3_sparse_prefill: bool,
  max_chunk: int,
  aux_dtype: Any,
) -> tuple[Tensor, Tensor]:
  """Run Qwen4 40L trunk prefill chunk (symbolic or static T <= max_chunk) matching MTPSpeculativeRunner.

  Uses the exact battle-tested ``blk`` / ``_qsa_block_fast`` / ``_qsa_block_sparse_prefill`` path
  on all non-tapped layers (sharing ``@function(precompile=True)`` + ``RDNA3_WMMA_V3`` ``Tm=max_chunk``!)
  and taps exact ``mixed_a`` at ``capture_blk_ids``.

  Returns ``(last_h [1, 1, D], aux_pad [1, max_chunk, 5*D] cast to aux_dtype)``.
  """
  x = _embed_tokens(model, toks_c)
  need_tok = any(hasattr(blk, "ffn_gate_tid2eid") for blk in model.blk)
  t = (toks_c.to(x.device) if toks_c.device != x.device else toks_c) if need_tok else None
  if hasattr(model, "token_embd_norm"):
    x = model.token_embd_norm(x)
  hc_cfg = unwrap(model.config.hc)
  xs = x.unsqueeze(2).expand(*x.shape[:2], hc_cfg.count, x.shape[-1]).contiguous()
  idx_mask = None
  pre = None
  captured: list[Tensor] = []
  cap_set = set(capture_blk_ids)

  if (
    _can_fused_hc_trunk(model, str(x.device))
    and int(xs.shape[0]) == 1
    and os.environ.get("AMD_FUSED_HC_PREFILL", "1") != "0"
    and all(hasattr(b, "attn_norm") and hasattr(b, "ffn_norm") for b in model.blk)
  ):
    from hcq_lab.amd_fused_microkernels import (
      run_amd_rmsnorm_dyn, run_amd_hc_down_silu_f16_dyn,
      run_amd_hc_mix_rmsnorm_dyn, run_amd_q80_hcmix_wmma_dyn,
      run_amd_hc_residual_rmsnorm_dyn,
    )
    _fuse_hc_up_mix = os.environ.get("AMD_FUSED_HC_UP_MIX", "1") != "0"
    for blk in model.blk:
      blk._init_state(xs)
      if hasattr(blk, "ple"):
        blk.ple._init_state(xs)
    xn: Tensor | None = None
    for i, blk in enumerate(model.blk):
      if hasattr(blk, "ple"):
        xs = xs + blk.ple(xs, (sp,))
        xn = None
      if xn is None:
        xn = run_amd_rmsnorm_dyn(xs, blk.hc_attn.norm.weight, blk.hc_attn.norm.eps, out_f16=True)

      di_a = blk.hc_attn.down_inject(xn.flatten(2))
      ds_a = run_amd_hc_down_silu_f16_dyn(di_a, blk.hc_attn.low_rank, blk.hc_attn.count)
      an_w = getattr(blk.attn_norm, "weight", None)
      an_eps = float(getattr(blk.attn_norm, "eps", 1e-6))
      if (
        _fuse_hc_up_mix and an_w is None
        and getattr(blk.hc_attn.up, "ggml_type", None) == 8 and hasattr(blk.hc_attn.up, "packed")
        and blk.hc_attn.count == 4 and blk.hc_attn.low_rank % 64 == 0 and blk.hc_attn.dim % 16 == 0
      ):
        h_attn, mixed_tap, _ = run_amd_q80_hcmix_wmma_dyn(
          ds_a, blk.hc_attn.up.packed, xn, blk.hc_attn.count, blk.hc_attn.dim, blk.hc_attn.low_rank,
          out_f16=True, save_mixed=(i in cap_set), mixed_dtype=aux_dtype,
        )
      else:
        up_a = blk.hc_attn.up(ds_a)
        h_attn, mixed_tap, _ = run_amd_hc_mix_rmsnorm_dyn(
          up_a, xn, blk.hc_attn.count, blk.hc_attn.dim,
          an_w, an_eps,
          out_f16=True, save_mixed=(i in cap_set), mixed_dtype=aux_dtype,
        )
      if mixed_tap is not None:
        captured.append(mixed_tap)

      if fast_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None:
        attn_out, _ = _attend_fast_qsa(blk, h_attn, (sp,))
      elif use_rdna3_sparse_prefill and isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa and not blk.config.sliding_window:
        attn_out, _ = _attend_sparse_qsa_prefill(blk, h_attn, (sp,))
      else:
        attn_out, idx_mask = blk._attend(h_attn, (sp,), idx_mask)
        if isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
          idx_mask = None

      xs, xn = run_amd_hc_residual_rmsnorm_dyn(
        xs, attn_out, di_a, blk.hc_ffn.norm.weight, blk.hc_ffn.norm.eps,
        inject_off=blk.hc_attn.low_rank, inject_scale=1.0 / blk.hc_attn.count,
        xn_f16=True, compute_xn=True,
      )
      assert xn is not None

      di_f = blk.hc_ffn.down_inject(xn.flatten(2))
      ds_f = run_amd_hc_down_silu_f16_dyn(di_f, blk.hc_ffn.low_rank, blk.hc_ffn.count)
      sh_gl_w = (
        blk.ffn_gate_inp_shexp["weight"]
        if (hasattr(blk, "ffn_gate_shexp") and hasattr(blk, "ffn_gate_inp_shexp") and not blk.config.expert_latent_dim)
        else None
      )
      fn_w = getattr(blk.ffn_norm, "weight", None)
      fn_eps = float(getattr(blk.ffn_norm, "eps", 1e-6))
      if (
        _fuse_hc_up_mix and fn_w is None
        and getattr(blk.hc_ffn.up, "ggml_type", None) == 8 and hasattr(blk.hc_ffn.up, "packed")
        and blk.hc_ffn.count == 4 and blk.hc_ffn.low_rank % 64 == 0 and blk.hc_ffn.dim % 16 == 0
      ):
        h_ffn, _, sh_gl_pre = run_amd_q80_hcmix_wmma_dyn(
          ds_f, blk.hc_ffn.up.packed, xn, blk.hc_ffn.count, blk.hc_ffn.dim, blk.hc_ffn.low_rank,
          out_f16=True, save_mixed=False, dot_w=sh_gl_w,
        )
      else:
        up_f = blk.hc_ffn.up(ds_f)
        h_ffn, _, sh_gl_pre = run_amd_hc_mix_rmsnorm_dyn(
          up_f, xn, blk.hc_ffn.count, blk.hc_ffn.dim,
          fn_w, fn_eps,
          out_f16=True, save_mixed=False, dot_w=sh_gl_w,
        )

      tok_arg = t if hasattr(blk, "ffn_gate_tid2eid") else None
      try:
        ffn_outs, sh_gl = blk._feed_forward(h_ffn, tok_arg, return_parts=True, sh_gl_pre=sh_gl_pre)
      except TypeError:
        try:
          ffn_outs, sh_gl = blk._feed_forward(h_ffn, tok_arg, return_parts=True)
        except TypeError:
          ffn_outs, sh_gl = blk._feed_forward(h_ffn, tok_arg), None

      is_last = (i + 1 >= len(model.blk))
      nxt_has_ple = (not is_last) and hasattr(model.blk[i + 1], "ple")
      if nxt_has_ple or is_last:
        xs, _ = run_amd_hc_residual_rmsnorm_dyn(
          xs, ffn_outs, di_f, None, blk.hc_ffn.norm.eps,
          inject_off=blk.hc_ffn.low_rank, inject_scale=1.0 / blk.hc_ffn.count,
          gated_out_idx=1 if (isinstance(ffn_outs, tuple) and len(ffn_outs) == 3 and sh_gl is not None) else -1,
          gate_logit=sh_gl, compute_xn=False,
        )
        xn = None
      else:
        nxt_hc = model.blk[i + 1].hc_attn
        xs, xn = run_amd_hc_residual_rmsnorm_dyn(
          xs, ffn_outs, di_f, nxt_hc.norm.weight, nxt_hc.norm.eps,
          inject_off=blk.hc_ffn.low_rank, inject_scale=1.0 / blk.hc_ffn.count,
          gated_out_idx=1 if (isinstance(ffn_outs, tuple) and len(ffn_outs) == 3 and sh_gl is not None) else -1,
          gate_logit=sh_gl, xn_f16=True, compute_xn=True,
        )

    last_xs = xs[:, -1:].contiguous()
    last_h = (model.output_hc.mix(last_xs)[0] if hasattr(model, "output_hc") else last_xs.mean(2)).contiguous()
    aux_cat = Tensor.cat(*captured, dim=-1)
    aux_pad = (
      aux_cat
      if isinstance(aux_cat.shape[1], int) and int(aux_cat.shape[1]) == max_chunk
      else aux_cat.pad_to((1, max_chunk, int(aux_cat.shape[-1])))
    ).cast(aux_dtype).contiguous()
    return last_h, aux_pad

  for i, blk in enumerate(model.blk):
    if i not in cap_set:
      if fast_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None:
        xs, idx_mask, pre = _qsa_block_fast(blk, xs, (sp,), t, pre)
      elif use_rdna3_sparse_prefill and isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa and not blk.config.sliding_window:
        xs, idx_mask, pre = _qsa_block_sparse_prefill(blk, xs, (sp,), t, pre)
      else:
        xs, idx_mask, pre = blk(xs, (sp,), idx_mask, t, pre)
        if isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
          idx_mask = None
      continue

    # Tapped layer (blk[20, 24, 28, 32, 36]): capture exact hc_attn mixed_a input to attention!
    if hasattr(blk, "ple"):
      xs = xs + blk.ple(xs, (sp,))
      pre = None

    def _tap_attend(h: Tensor, _blk=blk):
      captured.append(h)
      if fast_qsa and isinstance(_blk, TransformerBlock) and _blk.indexer is not None:
        return _attend_fast_qsa(_blk, _blk.attn_norm(h), (sp,))
      if use_rdna3_sparse_prefill and isinstance(_blk, TransformerBlock) and _blk.indexer is not None and _blk.indexer.idx.qsa and not _blk.config.sliding_window:
        return _attend_sparse_qsa_prefill(_blk, _blk.attn_norm(h), (sp,))
      return _blk._attend(_blk.attn_norm(h), (sp,), idx_mask)

    xs, idx_mask, pre = blk.hc_attn(xs, _tap_attend, pre)
    if isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
      idx_mask = None
    tok_arg = t if hasattr(blk, "ffn_gate_tid2eid") else None
    xs, _, pre = blk.hc_ffn(xs, lambda h, _blk=blk, _ta=tok_arg: (_blk._feed_forward(_blk.ffn_norm(h), _ta), None), pre)

  # Compute output_hc ONLY on the final token (static shape [1, 1, D] even for symbolic nt!)
  last_xs = xs[:, -1:].contiguous()
  last_h = (model.output_hc.mix(last_xs)[0] if hasattr(model, "output_hc") else last_xs.mean(2)).contiguous()
  aux_cat = Tensor.cat(*captured, dim=-1)
  aux_pad = (
    aux_cat
    if isinstance(aux_cat.shape[1], int) and int(aux_cat.shape[1]) == max_chunk
    else aux_cat.pad_to((1, max_chunk, int(aux_cat.shape[-1])))
  ).cast(aux_dtype).contiguous()
  return last_h, aux_pad


def _verify_trunk_with_taps(
  model: Transformer,
  rb: _RecurrentRollback,
  toks_v: Tensor,
  sp: UOp,
  tails: tuple[UOp, ...],
  n_draft: int,
  fast_qsa: bool,
  sparse_qsa: bool,
  capture_blk_ids: tuple[int, ...],
  aux_dtype: Any,
) -> tuple[Tensor, Tensor]:
  """40L target verify trunk + zero-cost DFlash-2 ``mixed_a`` tap (fused RDNA3 + generic fallback).

  Fuses ``Tensor.cat(*captured, dim=-1).cast(aux_dtype).contiguous()`` into a single kernel!
  """
  x = _embed_tokens(model, toks_v)
  need_tok = any(hasattr(blk, "ffn_gate_tid2eid") for blk in model.blk)
  t = (toks_v.to(x.device) if toks_v.device != x.device else toks_v) if need_tok else None
  if hasattr(model, "token_embd_norm"):
    x = model.token_embd_norm(x)
  hc_cfg = unwrap(model.config.hc)
  xs = x.unsqueeze(2).expand(*x.shape[:2], hc_cfg.count, x.shape[-1]).contiguous()
  idx_mask = None
  captured: list[Tensor] = []
  cap_set = set(capture_blk_ids)

  if _can_fused_hc_trunk(model, str(x.device)):
    from hcq_lab.amd_fused_microkernels import run_amd_hc_residual_rmsnorm, run_amd_rmsnorm
    xn: Tensor | None = None
    for i, blk in enumerate(model.blk):
      if hasattr(blk, "ple"):
        xs = xs + _ple_forward_capture(blk.ple, xs, (sp,), rb.ple_bufs.get(i))
        xn = None
      if xn is None:
        xn = run_amd_rmsnorm(xs, blk.hc_attn.norm.weight, blk.hc_attn.norm.eps)

      mixed_a, di_a = _hc_mix_from_xn_fused(blk.hc_attn, xn)
      assert di_a is not None
      if i in cap_set:
        captured.append(mixed_a)

      if isinstance(blk, GatedDeltaNetBlock):
        buf = rb.gdn_bufs[i]
        attn_out = _gdn_attention_capture(blk, blk.attn_norm(mixed_a), (sp,), buf, None, n_draft)
      elif fast_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None:
        attn_out, _ = _attend_fast_qsa(blk, blk.attn_norm(mixed_a), (sp,))
      elif sparse_qsa and isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
        attn_out, _ = _attend_sparse_qsa(blk, blk.attn_norm(mixed_a), (sp,), tails)
      else:
        attn_out, idx_mask = blk._attend(blk.attn_norm(mixed_a), (sp,), idx_mask)
        if isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
          idx_mask = None

      xs, xn = run_amd_hc_residual_rmsnorm(
        xs, attn_out, di_a, blk.hc_ffn.norm.weight, blk.hc_ffn.norm.eps,
        inject_off=blk.hc_attn.low_rank, inject_scale=1.0 / blk.hc_attn.count,
      )

      mixed_f, di_f = _hc_mix_from_xn_fused(blk.hc_ffn, xn)
      assert di_f is not None
      tok_arg = t if hasattr(blk, "ffn_gate_tid2eid") else None
      ff_in = blk.ffn_norm(mixed_f)
      try:
        ffn_outs, sh_gl = blk._feed_forward(ff_in, tok_arg, return_parts=True)
      except TypeError:
        ffn_outs, sh_gl = blk._feed_forward(ff_in, tok_arg), None

      nxt_has_ple = (i + 1 < len(model.blk)) and hasattr(model.blk[i + 1], "ple")
      if nxt_has_ple:
        if isinstance(ffn_outs, tuple):
          if len(ffn_outs) == 3:
            shexp_t = ffn_outs[1] * sh_gl.unsqueeze(-1).sigmoid() if sh_gl is not None else ffn_outs[1]
            ffn_sum = ffn_outs[0] + shexp_t + ffn_outs[2]
          else:
            ffn_sum = ffn_outs[0] + ffn_outs[1]
        else:
          ffn_sum = ffn_outs
        inj = di_f[:, :, blk.hc_ffn.low_rank : blk.hc_ffn.low_rank + blk.hc_ffn.count] * (1.0 / blk.hc_ffn.count)
        xs = (xs + ffn_sum.unsqueeze(2) * inj.sigmoid().unsqueeze(-1) * 2).contiguous()
        xn = None
      else:
        nxt_hc = model.blk[i + 1].hc_attn if (i + 1 < len(model.blk)) else model.output_hc
        xs, xn = run_amd_hc_residual_rmsnorm(
          xs, ffn_outs, di_f, nxt_hc.norm.weight, nxt_hc.norm.eps,
          inject_off=blk.hc_ffn.low_rank, inject_scale=1.0 / blk.hc_ffn.count,
          gated_out_idx=1 if (isinstance(ffn_outs, tuple) and len(ffn_outs) == 3 and sh_gl is not None) else -1,
          gate_logit=sh_gl,
        )

    assert xn is not None
    mixed_out, _ = _hc_mix_from_xn_fused(model.output_hc, xn)
    return mixed_out, Tensor.cat(*captured, dim=-1).cast(aux_dtype).contiguous()

  # Generic non-fused fallback (CPU / non-RDNA3)
  pre = None
  for i, blk in enumerate(model.blk):
    if hasattr(blk, "ple"):
      xs = xs + _ple_forward_capture(blk.ple, xs, (sp,), rb.ple_bufs.get(i))
      pre = None

    def _tap_verify_attend(h: Tensor, _blk=blk, _i=i):
      if _i in cap_set:
        captured.append(h)
      if isinstance(_blk, GatedDeltaNetBlock):
        buf = rb.gdn_bufs[_i]
        snap_dep = Tensor(buf.saved_S.uop.after(buf.saved_S.uop.store(_blk.recurrent_state.cast(buf.saved_S.dtype).uop)))
        return _gdn_attention_capture(_blk, _blk.attn_norm(h), (sp,), buf, snap_dep, n_draft), None
      if fast_qsa and isinstance(_blk, TransformerBlock) and _blk.indexer is not None:
        return _attend_fast_qsa(_blk, _blk.attn_norm(h), (sp,))
      if sparse_qsa and isinstance(_blk, TransformerBlock) and _blk.indexer is not None and _blk.indexer.idx.qsa:
        return _attend_sparse_qsa(_blk, _blk.attn_norm(h), (sp,), tails)
      return _blk._attend(_blk.attn_norm(h), (sp,), idx_mask)

    xs, idx_mask, pre = blk.hc_attn(xs, _tap_verify_attend, pre)
    if isinstance(blk, TransformerBlock) and blk.indexer is not None and blk.indexer.idx.qsa:
      idx_mask = None
    tok_arg = t if hasattr(blk, "ffn_gate_tid2eid") else None
    xs, _, pre = blk.hc_ffn(xs, lambda h, _blk=blk, _ta=tok_arg: (_blk._feed_forward(_blk.ffn_norm(h), _ta), None), pre)

  mixed_out = model.output_hc.mix(xs)[0] if hasattr(model, "output_hc") else xs.mean(2)
  return mixed_out, Tensor.cat(*captured, dim=-1).cast(aux_dtype).contiguous()


def _unpack_rdna3_qpacked(qp_list: list[list[list[float]]]) -> tuple[list[list[int]], list[list[float]]]:
  """Convert ``rdna3_compact_topk_topp_sample`` ``(N, 2, M)`` output into clean sparse ``(ids, probs)`` lists."""
  t_ids_list: list[list[int]] = []
  t_probs_list: list[list[float]] = []
  for row in qp_list:
    ps, ids = row[0], row[1]
    r_ids: list[int] = []
    r_ps: list[float] = []
    for pv, iv in zip(ps, ids):
      if pv > 0.0 and iv >= 0.0:
        r_ids.append(int(iv))
        r_ps.append(float(pv))
    if not r_ids:
      r_ids.append(int(ids[0]) if (ids and ids[0] >= 0.0) else 0)
      r_ps.append(1.0)
    t_ids_list.append(r_ids)
    t_probs_list.append(r_ps)
  return t_ids_list, t_probs_list


def _make_shared_rollback(base_rb: _RecurrentRollback, n_draft: int) -> _RecurrentRollback:
  """Create a lightweight ``_RecurrentRollback`` for ``n_draft`` sharing ``base_rb``'s 60 MiB ``saved_S`` buffers!

  Only allocates the tiny (~0.5 MiB total) ``T = n_draft + 1`` conv/k/v/beta/alpha/PLE rolling buffers.
  """
  rb = object.__new__(_RecurrentRollback)
  rb.model = base_rb.model
  rb.n_draft = int(n_draft)
  rb.dev = base_rb.dev
  rb.snap_dev = base_rb.snap_dev
  rb.gdn_bufs = {}
  rb.ple_bufs = {}
  rb._rewind_jits = {}

  T = rb.n_draft + 1
  dev = rb.dev
  allocs: list[Tensor] = []
  for i, base_g in base_rb.gdn_bufs.items():
    blk = rb.model.blk[i]
    saved_conv_win = Tensor.zeros(1, blk.ssm_conv_kernel - 1 + T, blk.conv_channels, dtype=dtypes.float32, device=dev).contiguous()
    saved_k = Tensor.zeros(1, blk.num_v_heads, T, blk.head_k_dim, dtype=dtypes.float32, device=dev).contiguous()
    saved_v = Tensor.zeros(1, blk.num_v_heads, T, blk.head_v_dim, dtype=dtypes.float32, device=dev).contiguous()
    saved_beta = Tensor.zeros(1, blk.num_v_heads, T, dtype=dtypes.float32, device=dev).contiguous()
    saved_alpha = Tensor.zeros(1, blk.num_v_heads, T, base_g.alpha_k, dtype=dtypes.float32, device=dev).contiguous()
    allocs.extend([saved_conv_win, saved_k, saved_v, saved_beta, saved_alpha])
    rb.gdn_bufs[i] = type(base_g)(i, base_g.saved_S, saved_conv_win, saved_k, saved_v, saved_beta, saved_alpha, base_g.alpha_k)
  for i, base_p in base_rb.ple_bufs.items():
    ple = rb.model.blk[i].ple
    saved_ple_win = Tensor.zeros(1, ple.hist + T, ple.count * ple.dim, dtype=dtypes.float32, device=dev).contiguous()
    allocs.append(saved_ple_win)
    rb.ple_bufs[i] = type(base_p)(i, saved_ple_win)
  if allocs:
    Tensor.realize(*allocs)
  return rb


class DFlash2SpeculativeRunner:
  """First-class Qwen4-35B-A3B + DFlash-2 runner with full ``MTPSpeculativeRunner`` contract."""

  def __init__(
    self,
    model: Transformer,
    dflash: Qwen4DFlash2Head,
    *,
    n_draft: int = 3,
    dynamic_k: str | tuple[int, ...] | list[int] | None = None,
    dynamic_k_thresh: float = 0.20,
    chunk_size: int = 64,
    snapshot_device: str | None = "AMD:0",
    pad_sdot4: bool = True,
    kv_device: str | None = None,
    block_verification: bool = True,
    on_reset: Callable[[], Any] | None = None,
  ):
    max_blk_k = dflash.cfg.block_size - 1
    assert 1 <= int(n_draft) <= max_blk_k, f"n_draft={n_draft} must be in 1..{max_blk_k}"
    dyn_choices = parse_dynamic_k(dynamic_k, max_k=max_blk_k)
    self.model = model
    self.dflash = dflash
    self.dynamic_k_choices: tuple[int, ...] = dyn_choices if dyn_choices is not None else (int(n_draft),)
    self.k_lo = self.dynamic_k_choices[0]
    self.k_max = self.dynamic_k_choices[-1]
    self.dynamic_k_enabled = len(self.dynamic_k_choices) > 1
    self.dynamic_k_thresh = float(dynamic_k_thresh)
    self.n_draft = self.k_lo if self.dynamic_k_enabled else int(n_draft)
    self.verify_k = self.n_draft
    self.chunk_size = int(chunk_size)
    self.pad_sdot4 = bool(pad_sdot4)
    self.kv_device = kv_device
    self.block_verification = bool(block_verification)
    self.on_reset = on_reset

    self.dev = _model_device(model)
    self.tok_dev = _token_input_device(model)
    self.max_context = int(model.max_context)
    self.ple_layers = [i for i, b in enumerate(model.blk) if hasattr(b, "ple")]
    self.ple_pad = max(self.chunk_size, self.k_max + 1)
    self.capture_blk_ids = dflash.cfg.capture_blk_ids

    self.qsa_top_k = model.config.indexer.top_k if model.config.indexer is not None else 0
    self.qsa_kpool = model.config.indexer.kpool if model.config.indexer is not None else 1
    self.qsa_is_qsa = bool(model.config.indexer is not None and model.config.indexer.qsa)

    _ensure_trunk_states_initialized(model, self.dev, self.ple_pad, kv_device=kv_device)

    # Guard long-context (>top_k) sparse prefill across ALL kv_device modes (identical to MTPSpeculativeRunner)
    self.kv_offloaded_apu = any(
      isinstance(b, TransformerBlock) and hasattr(b, "cache_kv")
      and isinstance(b.cache_kv.device, str) and ":1" in b.cache_kv.device
      for b in model.blk
    )
    try:
      from rdna3_sparse_flash_decode import can_sparse_prefill as _can_sp_pref
      self.has_rdna3_sparse_prefill = any(
        isinstance(b, TransformerBlock) and b.indexer is not None and b.indexer.idx.qsa
        and hasattr(b, "cache_kv") and not b.config.sliding_window
        and _can_sp_pref(b.cache_kv.device, b.config.n_heads, b.config.n_kv_heads, b.config.head_dim, b.indexer.idx.kpool)
        for b in model.blk
      )
    except ImportError:
      self.has_rdna3_sparse_prefill = False

    if self.qsa_top_k > 0 and self.max_context > self.qsa_top_k:
      if self.has_rdna3_sparse_prefill:
        if self.kv_offloaded_apu:
          self.sparse_chunk_size = min(self.chunk_size, 128 if self.max_context <= 32768 else 64)
        else:
          self.sparse_chunk_size = min(self.chunk_size, int(os.environ.get("QWEN4_SPARSE_CHUNK_CAP", "1024" if self.max_context <= 32768 else "512")))
      else:
        if self.kv_offloaded_apu:
          self.sparse_chunk_size = min(self.chunk_size, 32 if self.max_context <= 32768 else 16)
        else:
          self.sparse_chunk_size = min(self.chunk_size, 64 if self.max_context <= 32768 else 32)
    else:
      self.sparse_chunk_size = self.chunk_size

    # Share ONE 60 MiB saved_S across all dynamic_k choices (+0.5 MiB per extra K!)
    self.rollback = _RecurrentRollback(model, self.k_max, self.dev, snapshot_device=snapshot_device)
    self._rollbacks: dict[int, _RecurrentRollback] = {self.k_max: self.rollback}
    for k_opt in self.dynamic_k_choices:
      if k_opt not in self._rollbacks:
        self._rollbacks[k_opt] = _make_shared_rollback(self.rollback, k_opt)

    # Preallocated static pinned host buffers (0.1 us CPU write, 0 eager allocs per round!)
    self._tok_verify_bufs: dict[int, _StaticInt32Buf] = {
      k_opt: _StaticInt32Buf(k_opt + 1, device=self.tok_dev) for k_opt in self.dynamic_k_choices
    }
    self.tok_verify_buf = self._tok_verify_bufs[self.k_max]
    self.sample_params_buf = _StaticFloat32Buf(3, device=self.dev)
    self.u_prefill_buf = _StaticFloat32Buf(1, device=self.dev)

    # Symbolic position / chunk-length / QSA tail variables (mirrors MTPSpeculativeRunner!)
    self.v_prefill_pos = UOp.variable("start_pos", 0, max(1, self.max_context - 1))
    self.v_prefill_toks = UOp.variable("toks", 1, self.chunk_size)
    self.v_prefill_toks_sparse = UOp.variable("toks_sp", 1, self.sparse_chunk_size)
    self._v_verify_pos_by_k: dict[int, UOp] = {
      k_opt: UOp.variable("start_pos", 0, max(1, self.max_context - (k_opt + 1)))
      for k_opt in self.dynamic_k_choices
    }
    self.v_verify_pos = self._v_verify_pos_by_k[self.k_max]
    self.v_verify_tails = [
      UOp.variable(f"qsa_tail_{j}", 0, max(1, self.qsa_kpool - 1))
      for j in range(self.k_max + 1)
    ]

    # JIT caches (ONE prefill JIT per (fast_qsa, eff_chunk) serves EVERY prompt length 1..32768!)
    self._prefill_jits: dict[tuple[bool, int], TinyJit] = {}
    self._project_last_jit: TinyJit | None = None
    self._first_tok_jits: dict[tuple[bool, bool, int], TinyJit] = {}
    self._verify_greedy_jits: dict[tuple[int, str], TinyJit] = {}
    self._verify_stoch_jits: dict[tuple[int, str, bool, int, bool], TinyJit] = {}
    # Optional T=4|6|8 DDTree verification buffers & JITs (allocated lazily on first tree call -> 0B when unused!)
    self.tree_meta_buf: _StaticUint32Buf | None = None
    self.commit_meta_buf: _StaticUint32Buf | None = None
    self._verify_tree_jits: dict[tuple[int, str, bool, int], TinyJit] = {}
    self._commit_leaf_jits: dict[tuple[int, str], TinyJit] = {}
    self._verify_tree_t8_jits: dict[tuple[str, bool, int], TinyJit] = {}
    self._commit_leaf_t8_jits: dict[str, TinyJit] = {}

    # Exact multi-turn prefix cache state & dynamic-K telemetry (read by Qwen4Engine after every turn)
    self.last_committed_ids: list[int] = []
    self.last_pending_h: Any | None = None
    self.last_k_hist: dict[int, int] = {}

  def can_fast_qsa(self, end_pos: int) -> bool:
    return self.qsa_top_k > 0 and self.max_context > self.qsa_top_k and end_pos <= self.qsa_top_k + self.qsa_kpool - 1

  def can_sparse_qsa(self, start_pos: int, end_pos: int) -> bool:
    return self.qsa_is_qsa and self.qsa_top_k > 0 and self.max_context > self.qsa_top_k and (start_pos + 1) >= self.qsa_top_k

  def _qsa_mode(self, start_pos: int, end_pos: int) -> str:
    if self.qsa_top_k <= 0 or self.max_context <= self.qsa_top_k:
      return "std"
    if self.can_fast_qsa(end_pos):
      return "fast"
    if self.can_sparse_qsa(start_pos, end_pos):
      return "sparse"
    return "std"

  def prefill_step(
    self,
    tokens_chunk: Tensor,
    pos: int,
    n_toks: int,
    *,
    eff_chunk: int,
  ) -> tuple[Tensor, Tensor]:
    """Single symbolic-nt ``@TinyJit`` prefill step serving EVERY chunk length ``1..eff_chunk``."""
    fast_qsa = self.can_fast_qsa(pos + n_toks)
    key = (fast_qsa, eff_chunk)
    jit = self._prefill_jits.get(key)
    if jit is None:
      model, cap_ids, aux_dt = self.model, self.capture_blk_ids, self.dflash.compute_dtype
      use_rdna3_sp = self.has_rdna3_sparse_prefill and not fast_qsa

      @TinyJit
      def _prefill_chunk(toks_c: Tensor, sp: UOp) -> tuple[Tensor, Tensor]:
        with _pad_sdot4_context(False):
          return _prefill_trunk_with_taps(
            model,
            toks_c,
            sp,
            cap_ids,
            fast_qsa=fast_qsa,
            use_rdna3_sparse_prefill=use_rdna3_sp,
            max_chunk=eff_chunk,
            aux_dtype=aux_dt,
          )

      jit = _prefill_chunk
      self._prefill_jits[key] = jit
    return jit(tokens_chunk, self.v_prefill_pos.bind(pos))

  def _project_last_logits(self, last_h: Tensor) -> Tensor:
    if self._project_last_jit is None:
      model, dev = self.model, self.dev

      @TinyJit
      def _proj(h1: Tensor) -> Tensor:
        return _project_logits(model, h1, dev).contiguous()

      self._project_last_jit = _proj
    return self._project_last_jit(last_h)

  def _get_verify_greedy_jit(self, qsa_mode: str, verify_k: int | None = None) -> TinyJit:
    vk = self.n_draft if verify_k is None else int(verify_k)
    key = (vk, qsa_mode)
    jit = self._verify_greedy_jits.get(key)
    if jit is not None:
      return jit

    fast_qsa = qsa_mode == "fast"
    sparse_qsa = qsa_mode == "sparse"
    model, rb, dev = self.model, self._rollbacks[vk], self.dev
    pad_sdot4, cap_ids = self.pad_sdot4, self.capture_blk_ids
    aux_dt = self.dflash.compute_dtype
    use_rdna3_arg = _rdna3_samp_ok(dev) and _rdna3_argmax is not None and int(model.config.vocab_size) >= 1024

    @TinyJit
    def _run_verify_greedy(toks_v: Tensor, sp: UOp, *tails: UOp) -> tuple[Tensor, Tensor]:
      with _pad_sdot4_context(pad_sdot4):
        h_out, aux_5l = _verify_trunk_with_taps(
          model, rb, toks_v, sp, tails, vk,
          fast_qsa=fast_qsa, sparse_qsa=sparse_qsa, capture_blk_ids=cap_ids, aux_dtype=aux_dt,
        )
        logits = _project_logits(model, h_out, dev)  # [1, K+1, V]
        if use_rdna3_arg:
          assert _rdna3_argmax is not None
          return _rdna3_argmax(logits[0]), aux_5l
        return logits[0].argmax(-1).cast(dtypes.int32).contiguous(), aux_5l

    self._verify_greedy_jits[key] = _run_verify_greedy
    return _run_verify_greedy

  def _get_verify_stoch_jit(
    self, qsa_mode: str, has_top_p: bool, compact_m: int, verify_k: int | None = None
  ) -> tuple[TinyJit, bool]:
    vk = self.n_draft if verify_k is None else int(verify_k)
    use_rdna3_samp = (
      _rdna3_samp_ok(self.dev)
      and _rdna3_topk_topp is not None
      and compact_m > 0
      and int(self.model.config.vocab_size) >= 1024
    )
    key = (vk, qsa_mode, has_top_p, compact_m, use_rdna3_samp)
    jit = self._verify_stoch_jits.get(key)
    if jit is not None:
      return jit, use_rdna3_samp

    fast_qsa = qsa_mode == "fast"
    sparse_qsa = qsa_mode == "sparse"
    model, rb, dev = self.model, self._rollbacks[vk], self.dev
    pad_sdot4, cap_ids = self.pad_sdot4, self.capture_blk_ids
    aux_dt = self.dflash.compute_dtype

    if use_rdna3_samp:
      @TinyJit
      def _run_verify_stoch_rdna3(toks_v: Tensor, params: Tensor, sp: UOp, *tails: UOp) -> tuple[Tensor, Tensor]:
        with _pad_sdot4_context(pad_sdot4):
          h_out, aux_5l = _verify_trunk_with_taps(
            model, rb, toks_v, sp, tails, vk,
            fast_qsa=fast_qsa, sparse_qsa=sparse_qsa, capture_blk_ids=cap_ids, aux_dtype=aux_dt,
          )
          logits = _project_logits(model, h_out, dev).reshape(vk + 1, -1).float()
          assert _rdna3_topk_topp is not None
          qpacked, _ = _rdna3_topk_topp(logits, params, None, m_slots=compact_m, has_top_p=has_top_p)
          return qpacked.contiguous(), aux_5l

      self._verify_stoch_jits[key] = _run_verify_stoch_rdna3
      return _run_verify_stoch_rdna3, True

    @TinyJit
    def _run_verify_stoch_generic(toks_v: Tensor, params: Tensor, sp: UOp, *tails: UOp) -> tuple[Tensor, Tensor, Tensor]:
      with _pad_sdot4_context(pad_sdot4):
        h_out, aux_5l = _verify_trunk_with_taps(
          model, rb, toks_v, sp, tails, vk,
          fast_qsa=fast_qsa, sparse_qsa=sparse_qsa, capture_blk_ids=cap_ids, aux_dtype=aux_dt,
        )
        logits = _project_logits(model, h_out, dev).reshape(vk + 1, -1).float()
        c_ids, c_probs = _compact_filtered_probs_gpu(
          logits, params[0], params[1], params[2], m_slots=compact_m, has_top_p=has_top_p,
        )
        return c_ids.contiguous(), c_probs.contiguous(), aux_5l

    self._verify_stoch_jits[key] = _run_verify_stoch_generic
    return _run_verify_stoch_generic, False

  # -------------------------------------------------------------------------
  # T=4|6|8 Speculative Tree Verification & Single-Graph Leaf Commit (0 MiB VRAM)
  # -------------------------------------------------------------------------
  def ensure_tree_buffers(self, T_tree: int = 8) -> tuple[_StaticInt32Buf, _StaticUint32Buf, _StaticUint32Buf, _RecurrentRollback]:
    """Ensure `T_tree` (`K = T_tree - 1`, e.g. T=4/K=3, T=6/K=5, or T=8/K=7) rollback, token, and 64B meta buffers exist."""
    assert 2 <= int(T_tree) <= 8, f"unsupported T_tree={T_tree} (expected 2..8)"
    vk = int(T_tree) - 1
    if vk not in self._rollbacks:
      self._rollbacks[vk] = _make_shared_rollback(self.rollback, vk)
    if vk not in self._tok_verify_bufs:
      self._tok_verify_bufs[vk] = _StaticInt32Buf(int(T_tree), device=self.tok_dev)
    if vk not in self._v_verify_pos_by_k:
      self._v_verify_pos_by_k[vk] = UOp.variable("start_pos", 0, max(1, self.max_context - int(T_tree)))
    if self.tree_meta_buf is None:
      self.tree_meta_buf = _StaticUint32Buf(16, device=self.dev)
    if self.commit_meta_buf is None:
      self.commit_meta_buf = _StaticUint32Buf(16, device=self.dev)
    return self._tok_verify_bufs[vk], self.tree_meta_buf, self.commit_meta_buf, self._rollbacks[vk]

  def ensure_tree_t8_buffers(self) -> tuple[_StaticInt32Buf, _StaticUint32Buf, _StaticUint32Buf, _RecurrentRollback]:
    """Backward-compatible wrapper for `ensure_tree_buffers(8)`."""
    return self.ensure_tree_buffers(8)

  def _get_verify_tree_jit(self, T_tree: int, qsa_mode: str, *, compact_m: int = 32, has_top_p: bool = True) -> TinyJit:
    assert qsa_mode in ("fast", "sparse"), f"unsupported tree qsa_mode={qsa_mode}"
    t_sz = int(T_tree)
    key = (t_sz, qsa_mode, bool(has_top_p), int(compact_m))
    jit = self._verify_tree_jits.get(key)
    if jit is not None:
      return jit

    _, _, _, rb_t = self.ensure_tree_buffers(t_sz)
    sparse_qsa = qsa_mode == "sparse"
    model, dev = self.model, self.dev
    pad_sdot4, cap_ids = self.pad_sdot4, self.capture_blk_ids
    aux_dt = self.dflash.compute_dtype

    @TinyJit
    def _run_verify_tree(toks_v: Tensor, params: Tensor, tree_meta: Tensor, sp: UOp) -> tuple[Tensor, Tensor]:
      with _pad_sdot4_context(pad_sdot4):
        logits, aux_5l = model.forward_verify_tree(
          toks_v, sp, tree_meta,
          rb_gdn=rb_t.gdn_bufs, rb_ple=rb_t.ple_bufs,
          sparse_qsa=sparse_qsa, capture_blk_ids=cap_ids, aux_dtype=aux_dt,
        )
        if logits.device != dev:
          logits = logits.to(dev)
        if (pad := int(logits.shape[-1]) - model.config.vocab_size) > 0:
          logits = logits[..., :model.config.vocab_size].pad(
            ((0, 0),) * (logits.ndim - 1) + ((0, pad),), value=float("-inf")
          )
        logits_2d = logits.reshape(t_sz, -1).float()
        assert _rdna3_topk_topp is not None, f"RDNA3 compact sampling kernel required for verify_tree_t{t_sz}"
        qpacked, _ = _rdna3_topk_topp(logits_2d, params, None, m_slots=compact_m, has_top_p=has_top_p)
        return qpacked.contiguous(), aux_5l

    self._verify_tree_jits[key] = _run_verify_tree
    if t_sz == 8:
      self._verify_tree_t8_jits[(qsa_mode, bool(has_top_p), int(compact_m))] = _run_verify_tree
    return _run_verify_tree

  def _get_verify_tree_t8_jit(self, qsa_mode: str, *, compact_m: int = 32, has_top_p: bool = True) -> TinyJit:
    return self._get_verify_tree_jit(8, qsa_mode, compact_m=compact_m, has_top_p=has_top_p)

  def verify_tree_step(
    self,
    tokens_t: list[int],
    pos: int,
    tree_meta_u32: list[int],
    *,
    T_tree: int = 8,
    temperature: float = 1.0,
    top_k: int = 20,
    top_p: float = 0.95,
    sparse_qsa: bool = False,
    compact_m: int = 32,
  ) -> tuple[Tensor, Tensor]:
    """Run static `T=4|6|8` tree verification -> `(qpacked [T, 2*M] f32, aux_5l [1, T, 10240] f16)`."""
    t_sz = int(T_tree)
    vk = t_sz - 1
    tok_buf, tm_buf, _, _ = self.ensure_tree_buffers(t_sz)
    tok_t = tok_buf.write(tokens_t)
    params_t = self.sample_params_buf.write([float(temperature), float(top_k), float(top_p)])
    tm_t = tm_buf.write(tree_meta_u32)
    qsa_mode = "sparse" if sparse_qsa else "fast"
    jit = self._get_verify_tree_jit(t_sz, qsa_mode, compact_m=compact_m, has_top_p=(top_p < 1.0))
    return jit(tok_t, params_t, tm_t, self._v_verify_pos_by_k[vk].bind(int(pos)))

  def verify_tree_t8_step(
    self,
    tokens_8: list[int],
    pos: int,
    tree_meta_u32: list[int],
    *,
    temperature: float = 1.0,
    top_k: int = 20,
    top_p: float = 0.95,
    sparse_qsa: bool = False,
    compact_m: int = 32,
  ) -> tuple[Tensor, Tensor]:
    return self.verify_tree_step(
      tokens_8, pos, tree_meta_u32, T_tree=8,
      temperature=temperature, top_k=top_k, top_p=top_p, sparse_qsa=sparse_qsa, compact_m=compact_m,
    )

  def _get_commit_leaf_jit(self, T_tree: int, qsa_mode: str) -> TinyJit:
    assert qsa_mode in ("fast", "sparse"), f"unsupported commit_leaf qsa_mode={qsa_mode}"
    t_sz = int(T_tree)
    key = (t_sz, qsa_mode)
    jit = self._commit_leaf_jits.get(key)
    if jit is not None:
      return jit

    _, _, _, rb_t = self.ensure_tree_buffers(t_sz)
    sparse_qsa = qsa_mode == "sparse"
    model = self.model

    @TinyJit
    def _run_commit_leaf(commit_meta: Tensor, sp: UOp) -> Tensor:
      return model.commit_tree_leaf(
        sp, commit_meta,
        rb_gdn=rb_t.gdn_bufs, rb_ple=rb_t.ple_bufs,
        sparse_qsa=sparse_qsa, T_max=t_sz,
      )

    self._commit_leaf_jits[key] = _run_commit_leaf
    if t_sz == 8:
      self._commit_leaf_t8_jits[qsa_mode] = _run_commit_leaf
    return _run_commit_leaf

  def _get_commit_leaf_t8_jit(self, qsa_mode: str) -> TinyJit:
    return self._get_commit_leaf_jit(8, qsa_mode)

  def commit_leaf_step(
    self,
    pos: int,
    commit_meta_u32: list[int],
    *,
    T_tree: int = 8,
    sparse_qsa: bool = False,
  ) -> Tensor:
    """Run single static `commit_leaf_t{4|6|8}` graph committing the winning leaf across 30 GDN + 1 PLE + 10 QSA layers."""
    t_sz = int(T_tree)
    vk = t_sz - 1
    _, _, cm_buf, _ = self.ensure_tree_buffers(t_sz)
    cm_t = cm_buf.write(commit_meta_u32)
    qsa_mode = "sparse" if sparse_qsa else "fast"
    jit = self._get_commit_leaf_jit(t_sz, qsa_mode)
    return jit(cm_t, self._v_verify_pos_by_k[vk].bind(int(pos)))

  def commit_leaf_t8_step(
    self,
    pos: int,
    commit_meta_u32: list[int],
    *,
    sparse_qsa: bool = False,
  ) -> Tensor:
    return self.commit_leaf_step(pos, commit_meta_u32, T_tree=8, sparse_qsa=sparse_qsa)
  def prefill_range(
    self,
    seq: list[int],
    start_pos: int = 0,
    init_pending_h: Any | None = None,
    *,
    on_prefill_chunk: Callable[..., Any] | None = None,
  ) -> tuple[Tensor, Any]:
    """Prefill ``seq[start_pos:]`` in chunks, updating 40L trunk + DFlash-2 sliding-window KV.

    Supports exact multi-turn prefix reuse:
      - ``start_pos == 0``: resets trunk recurrent/PLE states & DFlash-2 KV cache.
      - ``start_pos > 0``: preserves warm trunk + DFlash-2 KV cache and appends only ``seq[start_pos:]``.

    Returns ``(last_logits [1, 1, V], DFLASH_PREFIX_SENTINEL)``.
    """
    model, dev, tok_dev = self.model, self.dev, self.tok_dev
    prompt_len = len(seq)
    assert 0 <= start_pos < prompt_len <= self.max_context, f"invalid prefill range [{start_pos}, {prompt_len})"

    if start_pos == 0:
      if self.on_reset is not None:
        self.on_reset()
      self.dflash.reset()

    t_buf_len = self.max_context + self.chunk_size
    t_buf = Tensor(seq + [0] * (t_buf_len - prompt_len), dtype=dtypes.int32, device=tok_dev).reshape(1, t_buf_len).realize()

    kv_keep_from = max(start_pos, prompt_len - self.dflash.kv_window)
    pos = start_pos
    last_h: Tensor | None = None

    while pos < prompt_len:
      use_sparse_chunk = (
        self.sparse_chunk_size < self.chunk_size
        and not self.can_fast_qsa(pos + min(self.chunk_size, prompt_len - pos))
      )
      eff_chunk = self.sparse_chunk_size if use_sparse_chunk else self.chunk_size
      n_toks = min(eff_chunk, prompt_len - pos)
      end = pos + n_toks

      for pi in self.ple_layers:
        model.blk[pi].ple.write_rows(seq, pos, n_toks, self.ple_pad)

      # Pipelined 2-chunk-ahead async NVMe PLE prefetch (runs completely in parallel with GPU chunk!)
      if self.ple_layers and end < prompt_len:
        pf1 = min(eff_chunk, prompt_len - end)
        next2_pos = end + pf1
        pf2 = min(eff_chunk, prompt_len - next2_pos) if next2_pos < prompt_len else 0
        for pi in self.ple_layers:
          ple_mod = model.blk[pi].ple
          if hasattr(ple_mod.table, "prefetch_range"):
            ple_mod.table.prefetch_range(ple_mod.ple, seq, end, pf1)
            if pf2 > 0:
              ple_mod.table.prefetch_range(ple_mod.ple, seq, next2_pos, pf2)

      sp = self.v_prefill_pos.bind(pos)
      nt = (self.v_prefill_toks_sparse if use_sparse_chunk else self.v_prefill_toks).bind(n_toks)
      last_h, aux_pad = self.prefill_step(t_buf[:, sp : sp + nt].contiguous(), pos, n_toks, eff_chunk=eff_chunk)

      # Only populate DFlash-2 sliding-window KV for positions inside the final kv_window!
      # Uses ONE single @TinyJit (commit_context max_t=eff_chunk) for ALL n_toks in 1..eff_chunk -> ZERO recompiles!
      if end > kv_keep_from:
        if pos < kv_keep_from:
          skip = kv_keep_from - pos
          self.dflash.prefill_context(aux_pad[:, skip:n_toks, :].contiguous(), start_pos=pos + skip)
        else:
          self.dflash.commit_context(aux_pad, start_pos=pos, n_commit=n_toks)

      is_last = end >= prompt_len
      if on_prefill_chunk is not None:
        Device[dev].synchronize()
        try:
          on_prefill_chunk(is_last)
        except TypeError:
          on_prefill_chunk()
      pos = end

    assert last_h is not None
    # Project output.weight ONCE at the very end of prefill via @TinyJit (0 wasted 398 MiB reads on intermediate chunks!)
    last_logits = self._project_last_logits(last_h)
    return last_logits, DFLASH_PREFIX_SENTINEL

  def _sample_first_token(
    self,
    last_logits: Tensor,
    *,
    greedy: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    rng: random.Random,
  ) -> int:
    V = int(last_logits.shape[-1])
    if greedy or temperature <= 0.0:
      if _rdna3_samp_ok(self.dev) and _rdna3_argmax is not None and V >= 1024:
        jkey = (True, False, 0)
        jit = self._first_tok_jits.get(jkey)
        if jit is None:
          @TinyJit
          def _arg(lg: Tensor) -> Tensor:
            assert _rdna3_argmax is not None
            return _rdna3_argmax(lg.reshape(1, -1).float()).contiguous()
          jit = _arg
          self._first_tok_jits[jkey] = jit
        return int(jit(last_logits).item())
      return int(last_logits.reshape(1, -1).float().argmax(-1).item())

    has_top_p = 0.0 < top_p < 0.99999
    has_top_k = 0 < top_k < V
    eff_k = min(int(top_k), 64) if has_top_k else 64
    compact_m = 32 if eff_k <= 32 else 64
    u0 = (rng.getrandbits(24) + 0.5) / (1 << 24)
    if _rdna3_samp_ok(self.dev) and _rdna3_topk_topp is not None and V >= 1024:
      jkey = (False, has_top_p, compact_m)
      jit = self._first_tok_jits.get(jkey)
      if jit is None:
        @TinyJit
        def _samp(lg: Tensor, params: Tensor, u_d: Tensor) -> Tensor:
          assert _rdna3_topk_topp is not None
          _, tok_t = _rdna3_topk_topp(lg.reshape(1, -1).float(), params, u_d, u_offset=0, m_slots=compact_m, has_top_p=has_top_p)
          assert tok_t is not None
          return tok_t.contiguous()
        jit = _samp
        self._first_tok_jits[jkey] = jit
      params_t = self.sample_params_buf.write([1.0 / max(float(temperature), 1e-5), float(eff_k), float(top_p)])
      u_t = self.u_prefill_buf.write([u0])
      return int(jit(last_logits, params_t, u_t).item())

    logits_2d = last_logits.reshape(1, -1).float()
    c_ids, c_probs = _compact_filtered_probs_gpu(
      logits_2d,
      Tensor([1.0 / max(float(temperature), 1e-5)], dtype=dtypes.float32, device=self.dev),
      Tensor([float(eff_k)], dtype=dtypes.float32, device=self.dev),
      Tensor([float(top_p)], dtype=dtypes.float32, device=self.dev),
      m_slots=compact_m,
      has_top_p=has_top_p,
    )
    ids0 = c_ids[0].tolist()
    ps0 = c_probs[0].tolist()
    acc = 0.0
    for tid, pv in zip(ids0, ps0):
      acc += pv
      if u0 < acc:
        return int(tid)
    return int(ids0[-1])

  def generate_rounds(
    self,
    tokens: list[int],
    *,
    max_tokens: int | None = None,
    start_pos: int = 0,
    init_pending_h: Any | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    stop_ids: set[int] | frozenset[int] | None = None,
    seed: int = 0,
    stats: MTPStats | None = None,
    on_prefill_chunk: Callable[..., Any] | None = None,
    on_verify_step: Callable[[], Any] | None = None,
    on_before_verify: Callable[[], Any] | None = None,
  ) -> Iterator[tuple[list[int], dict[str, Any]]]:
    """Streaming speculative generator with exact multi-turn prefix commit on stop/close."""
    model = self.model
    n_draft = self.n_draft
    greedy = temperature <= 0.0
    rng = random.Random(seed)
    seq = list(tokens)
    prompt_len = len(seq)
    assert prompt_len >= 1

    committed_len = start_pos
    try:
      # 1. Prefill uncached suffix (or full prompt if start_pos == 0)
      t_p0 = time.perf_counter()
      last_logits, _ = self.prefill_range(
        seq,
        start_pos=start_pos,
        init_pending_h=init_pending_h,
        on_prefill_chunk=on_prefill_chunk,
      )
      first_tok = self._sample_first_token(
        last_logits, greedy=greedy, temperature=temperature, top_p=top_p, top_k=top_k, rng=rng
      )
      dt_prefill = time.perf_counter() - t_p0
      if stats is not None:
        stats.t_prefill += dt_prefill
        stats.emitted += 1

      # Trunk & DFlash-2 KV are now 100% exact through 0 .. prompt_len - 1
      committed_len = prompt_len
      seq.append(first_tok)
      emitted_total = 1
      pos = prompt_len
      anchor = first_tok

      prefill_meta = {
        "phase": "prefill",
        "prefill_ms": dt_prefill * 1000.0,
        "cached_prefix": start_pos,
        "prefill_tokens": prompt_len - start_pos,
      }
      if (stop_ids is not None and first_tok in stop_ids) or (max_tokens is not None and emitted_total >= max_tokens):
        yield [first_tok], prefill_meta
        return
      yield [first_tok], prefill_meta

      V = int(model.config.vocab_size)
      has_top_p = (not greedy) and (0.0 < top_p < 0.99999)
      has_top_k = (not greedy) and (0 < top_k < V)
      eff_k = min(int(top_k), 64) if has_top_k else 64
      compact_m = 32 if eff_k <= 32 else 64

      # 2. Speculative draft -> confidence-gated dynamic K -> verify -> rollback -> commit_context loop
      k_hist: dict[int, int] = {}
      self.last_k_hist = k_hist
      k_draft_max = self.k_max
      k_lo = self.k_lo

      while (max_tokens is None or emitted_total < max_tokens) and (pos + k_lo + 1 <= self.max_context):
        prev_pos = pos
        max_k_allowed = min(k_draft_max, self.max_context - pos - 1)

        # 2a. Draft k_draft_max tokens ONCE in a single DFlash-2 block forward pass!
        #     (Ends with .tolist() -> AMD:0 is 100% synced before on_before_verify ReBAR swaps!)
        t_d0 = time.perf_counter()
        if greedy:
          draft_all = self.dflash.draft_block_greedy(anchor, pos=pos, verify_k=k_draft_max)
          cand_all = None
          q_all = None
        else:
          u_draft = [(rng.getrandbits(24) + 0.5) / (1 << 24) for _ in range(k_draft_max)]
          draft_all, cand_all, q_all = self.dflash.draft_block_stochastic(
            anchor, pos=pos, temperature=temperature, rng_u=u_draft, verify_k=k_draft_max
          )
        dt_draft = time.perf_counter() - t_d0

        # 2a0. 100% lossless confidence-gated dynamic K (uses ONLY draft prefix q_chosen[:k_lo]!)
        if self.dynamic_k_enabled:
          if greedy or cand_all is None or q_all is None:
            k_cur = max((k for k in self.dynamic_k_choices if k <= max_k_allowed), default=k_lo)
            draft_conf = 1.0
          else:
            k_cur, draft_conf = choose_dynamic_k(
              self.dynamic_k_choices,
              draft_all,
              cand_all,
              q_all,
              self.dynamic_k_thresh,
              max_allowed=max_k_allowed,
            )
          draft_ids = draft_all[:k_cur]
          cand_ids = cand_all[:k_cur] if cand_all is not None else None
          q_rows = q_all[:k_cur] if q_all is not None else None
        else:
          k_cur = k_draft_max
          draft_conf = 1.0
          draft_ids = draft_all
          cand_ids = cand_all
          q_rows = q_all

        # 2a'. Finalize previous round's draft-overlapped cache swaps right before verify!
        dt_cache_fin = 0.0
        if on_before_verify is not None:
          t_cf0 = time.perf_counter()
          on_before_verify()
          dt_cache_fin = time.perf_counter() - t_cf0
          if stats is not None:
            stats.t_cache_ctrl += dt_cache_fin

        # 2b. Verify [anchor, d_0, ..., d_{k_cur-1}] in ONE T = k_cur + 1 target trunk pass
        t_v0 = time.perf_counter()
        verify_tokens = [anchor, *draft_ids]
        if self.ple_layers:
          verify_seq = seq + draft_ids
          for pi in self.ple_layers:
            model.blk[pi].ple.write_rows(verify_seq, pos, k_cur + 1, self.ple_pad)
        toks_v = self._tok_verify_bufs[k_cur].write(verify_tokens)
        qsa_mode = self._qsa_mode(pos, pos + k_cur + 1)
        sp_u = self._v_verify_pos_by_k[k_cur].bind(pos)
        tail_args: tuple[UOp, ...] = (
          tuple(self.v_verify_tails[j].bind((pos + j + 1) % self.qsa_kpool) for j in range(k_cur + 1))
          if qsa_mode == "sparse"
          else ()
        )

        if greedy:
          vjit = self._get_verify_greedy_jit(qsa_mode, verify_k=k_cur)
          if getattr(vjit, "cnt", 2) < 2:
            Device[self.dev].synchronize()
          preds_t, aux_5l = vjit(toks_v, sp_u, *tail_args)
          preds = [int(x) for x in preds_t.tolist()]
          dt_verify = time.perf_counter() - t_v0
          n_acc = 0
          for j in range(k_cur):
            if preds[j] == draft_ids[j]:
              n_acc += 1
            else:
              break
          bonus = int(preds[n_acc])
        else:
          vjit, is_rdna3_samp = self._get_verify_stoch_jit(qsa_mode, has_top_p, compact_m, verify_k=k_cur)
          if getattr(vjit, "cnt", 2) < 2:
            Device[self.dev].synchronize()
          params_t = self.sample_params_buf.write([1.0 / max(float(temperature), 1e-5), float(eff_k), float(top_p)])
          if is_rdna3_samp:
            qp_t, aux_5l = vjit(toks_v, params_t, sp_u, *tail_args)
            t_ids_list, t_probs_list = _unpack_rdna3_qpacked(qp_t.tolist())
          else:
            c_ids_t, c_probs_t, aux_5l = vjit(toks_v, params_t, sp_u, *tail_args)
            t_ids_list = c_ids_t.tolist()
            t_probs_list = c_probs_t.tolist()
          dt_verify = time.perf_counter() - t_v0
          assert cand_ids is not None and q_rows is not None
          u_acc = [(rng.getrandbits(24) + 0.5) / (1 << 24) for _ in range(k_cur)]
          u_fin = (rng.getrandbits(24) + 0.5) / (1 << 24)
          n_acc, bonus = verify_stochastic_sparse(
            draft_tokens=draft_ids,
            candidate_ids=cand_ids,
            q_rows=q_rows,
            target_ids=t_ids_list,
            target_probs=t_probs_list,
            u_accept=u_acc,
            u_final=u_fin,
            block_verification=self.block_verification,
          )

        if stats is not None:
          stats.t_verify += dt_verify

        # 2c. ExclusiveMoECache step hook (AMD:0 + AMD:1 ALREADY synced by verify readback!)
        dt_cache = dt_cache_fin
        cache_step_res = None
        if on_verify_step is not None:
          t_c0 = time.perf_counter()
          cache_step_res = on_verify_step()
          dt_sub = time.perf_counter() - t_c0
          dt_cache += dt_sub
          if stats is not None:
            stats.t_cache_ctrl += dt_sub

        # 2d. Trim emitted chunk against stop_ids / max_tokens BEFORE rewind + commit_context
        #     so trunk GDN/PLE AND DFlash-2 KV are ALWAYS 100% exact through prev_pos + len(kept) - 1!
        emitted = [*draft_ids[:n_acc], bonus]
        kept: list[int] = []
        hit_stop = False
        for tok in emitted:
          kept.append(tok)
          emitted_total += 1
          if (stop_ids is not None and tok in stop_ids) or (max_tokens is not None and emitted_total >= max_tokens):
            hit_stop = True
            break

        n_commit = len(kept)  # 1 <= n_commit <= n_acc + 1 <= k_cur + 1

        # 2e. Rewind trunk DeltaNet + PLE if fewer than (k_cur + 1) positions kept
        dt_rewind = 0.0
        if n_commit < k_cur + 1:
          t_r0 = time.perf_counter()
          self._rollbacks[k_cur].rewind(n_commit)
          dt_rewind = time.perf_counter() - t_r0
          if stats is not None:
            stats.t_rewind += dt_rewind

        # 2f. Commit ONLY the kept verified hidden rows to DFlash-2 sliding-window KV!
        t_ctx0 = time.perf_counter()
        self.dflash.commit_context(aux_5l, start_pos=prev_pos, n_commit=n_commit)
        dt_ctx = time.perf_counter() - t_ctx0

        k_hist[k_cur] = k_hist.get(k_cur, 0) + 1
        if stats is not None:
          stats.t_draft += dt_draft + dt_ctx
          stats.rounds += 1
          stats.drafted += k_cur
          stats.accepted += n_acc
          stats.emitted += n_commit
          stats.accept_hist[n_acc] = stats.accept_hist.get(n_acc, 0) + 1
          # Include dt_ctx in draft slot so engine.py steady_tg_tps reflects exact end-to-end round wall time!
          stats.round_times.append((dt_draft + dt_ctx, dt_verify, dt_rewind, n_acc))
          stats.cache_ctrl_times.append(dt_cache)

        seq.extend(kept)
        pos = prev_pos + n_commit
        committed_len = pos  # Trunk & DFlash-2 KV are exact through 0 .. pos - 1 (seq[:pos])!
        anchor = kept[-1]

        meta = {
          "phase": "decode",
          "draft_ms": dt_draft * 1000.0,
          "ctx_ms": dt_ctx * 1000.0,
          "verify_ms": dt_verify * 1000.0,
          "rewind_ms": dt_rewind * 1000.0,
          "cache_ctrl_ms": dt_cache * 1000.0,
          "n_acc": n_acc,
          "n_draft": k_cur,
          "verify_k": k_cur,
          "draft_conf": draft_conf,
          "n_kept": n_commit,
          "cache_step": cache_step_res,
        }

        if hit_stop or (pos + k_lo + 1 > self.max_context):
          yield kept, meta
          return
        yield kept, meta
    finally:
      # Sync GPU BEFORE and AFTER finalizing any pending swaps so commit_context/rewind AND any SDMA6 copyouts are 100% drained!
      if on_before_verify is not None:
        try:
          Device[self.dev].synchronize()
          on_before_verify()
          Device[self.dev].synchronize()
        except Exception:
          pass
      self.last_committed_ids = seq[:committed_len]
      self.last_pending_h = DFLASH_PREFIX_SENTINEL if committed_len > 0 else None
