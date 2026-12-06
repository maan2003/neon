"""Unified Qwen4-35B-A3B Inference Engine combining:
  1. ExclusiveMoECache (VRAM XOR RAM, 2-phase zero-wait async SDMA + ReBAR across all 40 layers)
  2. ple_cache (parallel os.pread + lightweight direct-mapped row cache for blk.1 PLE)
  3. Embedded blk.40 MTP speculative decoding (fused GPU greedy + lossless GPU stochastic temp/top_k/top_p)
  4. Exact multi-turn KV/GDN/PLE/MTP prefix reuse for chat / OpenAI server / tau bash harness

Usage (inside nix-shell shell.nix on no-plastic, acquiring ~/np-gpu.lock):
  # Full warm benchmark (runs greedy + Qwen recommended temp=0.7 top_p=0.95 top_k=20):
  PYTHONPATH=tinygrad:. python3 engine.py --bench --warmup-tokens 128 --max-tokens 128 --drafts 2

  # Specific sampling config:
  PYTHONPATH=tinygrad:. python3 engine.py --bench --max-tokens 128 --drafts 2 --temperature 0.7 --top-p 0.95 --top-k 20

  # Single prompt generation:
  PYTHONPATH=tinygrad:. python3 engine.py --prompt "Write a Rust LRU cache." --max-tokens 256 --temperature 0.7 --top-p 0.95 --top-k 20
"""
from __future__ import annotations

import argparse
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from tinygrad import Device, Tensor
from tinygrad.llm.model import Transformer
from tinygrad.llm.tokenizer import SimpleTokenizer

from exclusive_moe_cache import ExclusiveCacheConfig, ExclusiveMoECache, compute_auto_vram_budget_mb, load_exclusive_model, pad_hc_down_inject_for_wmma
from mtp_qwen4 import MTPStats, MTPSpeculativeRunner, Qwen4MTPHead
from ple_cache import CachedGGUFPackedTable, install_ple_cache

DEFAULT_MODEL = "/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
DEFAULT_DFLASH2_DIR = "/home/user/models/qwen4-35b-dflash2"

BENCH_PROMPTS = {
  "warmup": (
    "Write a well-structured Rust module implementing a generic RingBuffer<T> with push, pop, "
    "peek, len, is_empty, and an Iterator implementation, including brief doc comments."
  ),
  "lru_rust": (
    "Write a clean Rust implementation of an LRU cache with O(1) get and put, plus a brief explanation."
  ),
  "quicksort": "Write a short Python quicksort.",
}


@dataclass
class EngineConfig:
  model_path: str = DEFAULT_MODEL
  max_context: int = 4096
  # ExclusiveMoECache (40 trunk layers, VRAM XOR RAM)
  vram_device: str = "AMD:0"
  ram_device: str = "AMD:1"
  ram_fallback_device: str = "AMD:0"
  vram_budget_mb: float = 0.0  # <= 0 -> auto-max (~5120 @ 4K, ~4842 @ 16K, ~4471 @ 32K)
  evict_mode: str = "sdma"
  sync_swaps: bool = False
  max_promotes_per_step: int = 4
  max_promotes_prefill: int = 128
  hot_profile_path: str | None = None
  # PLE cache (blk.1)
  ple_cache_mb: int = 20
  ple_workers: int = 24
  # Embedded blk.40 MTP speculative decoding
  n_draft: int = 2
  chunk_size: int = 64
  blk40_vram: bool = True
  snapshot_device: str | None = "AMD:0"
  pad_sdot4: bool = True
  fuse_draft: bool = True
  # Embedding placement ("AMD:0:host" = 273 MiB GTT, 0 VRAM, pure single-HCQ AMD:0 draft_all!; or "CPU")
  embed_device: str = "AMD:0:host"
  # QSA KV cache placement ("AMD:0"=VRAM, "AMD:1"=780M USERPTR DDR5 +660 MiB @ 32K, "AMD:1:all", "AMD:0:host", "auto")
  kv_device: str = "AMD:0"
  # Speculative drafter: "mtp" (embedded blk.40) or "dflash2" (external DFlash-2, 0 blk.40 loaded!)
  drafter: str = "mtp"
  dflash_dir: str = DEFAULT_DFLASH2_DIR
  dflash_dtype: str = "q8"
  dflash_codebooks_device: str = "host"
  dflash_block_verification: bool = True
  dflash_kv_window: int = 2048
  dflash_dynamic_k: tuple[int, ...] | None = None
  dflash_dynamic_k_thresh: float = 0.20
  # Optional EXL3 safetensors directory (turboderp/Qwen4-35B-A3B-exl3)
  exl3_dir: str | None = None


@dataclass
class TurnMetrics:
  prompt_tokens: int = 0
  cached_prefix_tokens: int = 0
  prefill_tokens: int = 0
  generated_tokens: int = 0
  ttft_s: float = 0.0
  prefill_s: float = 0.0
  pp_tps: float = 0.0
  total_s: float = 0.0
  steady_tg_tps: float = 0.0
  steady_ms_per_tok: float = 0.0
  rounds: int = 0
  accepted: int = 0
  drafted: int = 0
  accept_rate: float = 0.0
  tok_per_round: float = 0.0
  accept_hist: dict[int, int] = field(default_factory=dict)
  k_hist: dict[int, int] = field(default_factory=dict)
  med_draft_ms: float = 0.0
  med_verify_ms: float = 0.0
  med_rewind_ms: float = 0.0
  med_cache_ctrl_ms: float = 0.0
  cache_decode_hit_rate: float = 0.0
  cache_swaps: int = 0
  ple_hit_rate: float = 0.0

  def format_line(self, tag: str) -> str:
    hist_str = ", ".join(f"{k}:{v}" for k, v in sorted(self.accept_hist.items()))
    k_str = (
      " k_hist={" + ", ".join(f"{k}:{v}" for k, v in sorted(self.k_hist.items())) + "}"
      if len(self.k_hist) > 1
      else ""
    )
    return (
      f"[{tag}] gen={self.generated_tokens} tok (prompt={self.prompt_tokens}, cached={self.cached_prefix_tokens}, "
      f"pp={self.prefill_tokens} @ {self.pp_tps:.1f} t/s, ttft={self.ttft_s*1000:.1f}ms) | "
      f"steady_tg={self.steady_tg_tps:.2f} t/s ({self.steady_ms_per_tok:.2f} ms/tok) | "
      f"acc={self.accepted}/{self.drafted} ({self.accept_rate*100:.1f}%) tok/rnd={self.tok_per_round:.2f} hist=[{hist_str}]{k_str} | "
      f"med(d={self.med_draft_ms:.2f}ms v={self.med_verify_ms:.2f}ms r={self.med_rewind_ms:.2f}ms c={self.med_cache_ctrl_ms:.2f}ms)"
    )


def format_chat(messages: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
  parts: list[str] = []
  for msg in messages:
    role = msg.get("role", "user")
    content = msg.get("content", "")
    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
  if add_generation_prompt:
    parts.append("<|im_start|>assistant\n")
  return "".join(parts)


class Qwen4Engine:
  """Unified Qwen4-35B-A3B engine: ExclusiveMoECache + ple_cache + blk.40 MTP + exact multi-turn prefix reuse."""

  def __init__(
    self,
    model: Transformer,
    kv: dict[str, Any],
    cache: ExclusiveMoECache | None,
    mtp_head: Qwen4MTPHead | None,
    ple_tables: list[CachedGGUFPackedTable],
    tokenizer: SimpleTokenizer | None,
    config: EngineConfig,
    load_time_s: float = 0.0,
    dflash_head: Any | None = None,
  ):
    self.model = model
    self.kv = kv
    self.cache = cache
    self.mtp_head = mtp_head
    self.dflash_head = dflash_head
    self.ple_tables = ple_tables
    self.tokenizer = tokenizer
    self.config = config
    self.load_time_s = load_time_s

    self._runners: dict[int, Any] = {}
    self.cached_ids: list[int] = []
    self._pending_h: Tensor | None = None
    self.last_metrics: TurnMetrics = TurnMetrics()
    self._closed = False

    # Pre-build default runner so static token/sampling buffers are ready immediately
    self.get_runner(config.n_draft)

  @classmethod
  def from_gguf(cls, config: EngineConfig | None = None, *, verbose: bool = True) -> "Qwen4Engine":
    cfg = config if config is not None else EngineConfig()
    t0 = time.perf_counter()

    is_dflash = (cfg.drafter or "mtp").lower() == "dflash2"
    # 1. Load trunk with ExclusiveMoECache (VRAM XOR RAM, 0 weight duplication)
    if cfg.vram_budget_mb <= 0.0:
      if is_dflash:
        from dflash_runner import estimate_dflash2_vram_mb
        from exclusive_moe_cache import resolve_kv_device
        base_no_blk40 = compute_auto_vram_budget_mb(
          cfg.max_context, blk40_vram=False, kv_device=cfg.kv_device, ram_device=cfg.ram_device, chunk_size=cfg.chunk_size,
        )
        kv_dev_r, kv_host_r, _ = resolve_kv_device(cfg.kv_device, cfg.max_context, cfg.ram_device)
        kv_offloaded = kv_host_r or (kv_dev_r.upper() != "AMD:0")
        blk40_kv_saved_mb = 0.0 if kv_offloaded else (
          (2 * 2 * cfg.max_context * 256 * 2 + (cfg.max_context // 4 * 128 * 2 if cfg.max_context > 2048 else 0)) / 1048576.0
        )
        df_vram_mb = estimate_dflash2_vram_mb(
          cfg.dflash_dtype, cfg.dflash_codebooks_device, min(cfg.dflash_kv_window, cfg.max_context),
        )
        eff_vram_mb = round(max(512.0, base_no_blk40 + blk40_kv_saved_mb - df_vram_mb), 1)
        if verbose:
          print(
            f"[Engine] Auto VRAM budget for DFlash-2 ({cfg.dflash_dtype}, cb={cfg.dflash_codebooks_device}, "
            f"max_context={cfg.max_context}, kv_device={cfg.kv_device}, blk40=SKIPPED): "
            f"{base_no_blk40:.1f} + {blk40_kv_saved_mb:.1f} - {df_vram_mb:.1f} = {eff_vram_mb:.1f} MiB",
            flush=True,
          )
      else:
        eff_vram_mb = compute_auto_vram_budget_mb(
          cfg.max_context, blk40_vram=cfg.blk40_vram, kv_device=cfg.kv_device, ram_device=cfg.ram_device, chunk_size=cfg.chunk_size,
        )
        if verbose:
          print(f"[Engine] Auto VRAM budget for max_context={cfg.max_context} (blk40_vram={cfg.blk40_vram}, kv_device={cfg.kv_device}): {eff_vram_mb:.1f} MiB", flush=True)
    else:
      eff_vram_mb = cfg.vram_budget_mb
    cache_cfg = ExclusiveCacheConfig(
      vram_device=cfg.vram_device,
      ram_device=cfg.ram_device,
      ram_fallback_device=cfg.ram_fallback_device,
      vram_budget_mb=eff_vram_mb,
      evict_mode=cfg.evict_mode,
      sync_swaps=cfg.sync_swaps,
      max_promotes_per_step=cfg.max_promotes_per_step,
      max_promotes_prefill=cfg.max_promotes_prefill,
      max_prefill_chunk=cfg.chunk_size,
      hot_profile_path=cfg.hot_profile_path,
    )
    ed_spec = cfg.embed_device
    if ed_spec.endswith(":host"):
      emb_dev: str | tuple[str, bool] = (ed_spec[:-5], True)
    elif ed_spec.endswith(":vram"):
      emb_dev = (ed_spec[:-5], False)
    else:
      emb_dev = (ed_spec, False)
    model, kv, cache = load_exclusive_model(
      cfg.model_path,
      max_context=cfg.max_context,
      config=cache_cfg,
      embed_device=emb_dev,
    )

    # 2. Install lightweight parallel-pread PLE cache on blk.1
    ple_tables = install_ple_cache(model, cache_mb=cfg.ple_cache_mb, workers=cfg.ple_workers)

    # 3. Load speculative drafter: DFlash-2 (ZERO blk.40 loaded!) or embedded blk.40 MTP
    mtp_head: Qwen4MTPHead | None = None
    dflash_head: Any | None = None
    if is_dflash:
      from dflash2_qwen4 import Qwen4DFlash2Head
      dflash_head = Qwen4DFlash2Head.from_dir(
        os.path.expanduser(cfg.dflash_dir),
        device=cfg.vram_device,
        weight_dtype=cfg.dflash_dtype,
        codebooks_device=cfg.dflash_codebooks_device,
        kv_window=min(cfg.dflash_kv_window, cfg.max_context),
        verbose=verbose,
      )
      dflash_head.attach_target(model)
    else:
      exp_dev = (Device.canonicalize(cfg.vram_device), not cfg.blk40_vram)
      mtp_head = Qwen4MTPHead.from_gguf(cfg.model_path, model, expert_device=exp_dev, verbose=verbose)
      pad_hc_down_inject_for_wmma(mtp_head.block, verbose=False)

    # 4. Tokenizer from GGUF metadata
    tokenizer = SimpleTokenizer.from_gguf_kv(kv)

    load_s = time.perf_counter() - t0
    eng = cls(model, kv, cache, mtp_head, ple_tables, tokenizer, cfg, load_time_s=load_s, dflash_head=dflash_head)
    if verbose:
      print(eng.footprint_summary(), flush=True)
    return eng

  @classmethod
  def from_exl3(cls, config: EngineConfig | None = None, *, verbose: bool = True) -> "Qwen4Engine":
    from exl3_model import compute_exl3_auto_vram_budget_mb, load_exclusive_exl3_model

    cfg = config if config is not None else EngineConfig()
    assert cfg.exl3_dir, "EngineConfig.exl3_dir must be set for Qwen4Engine.from_exl3()"
    exl3_dir = os.path.expanduser(cfg.exl3_dir)
    t0 = time.perf_counter()

    is_dflash = (cfg.drafter or "dflash2").lower() == "dflash2"
    kv_q8 = bool(int(os.environ.get("QWEN4_KV_Q8", "0")))
    if cfg.vram_budget_mb <= 0.0:
      df_vram_mb = 0.0
      if is_dflash:
        from dflash_runner import estimate_dflash2_vram_mb
        df_vram_mb = estimate_dflash2_vram_mb(
          cfg.dflash_dtype, cfg.dflash_codebooks_device, min(cfg.dflash_kv_window, cfg.max_context),
        )
      eff_vram_mb = compute_exl3_auto_vram_budget_mb(
        cfg.max_context,
        kv_device=cfg.kv_device,
        ram_device=cfg.ram_device,
        chunk_size=cfg.chunk_size,
        kv_q8=kv_q8,
        dflash_vram_mb=df_vram_mb,
      )
      if verbose:
        print(
          f"[Engine] Auto VRAM budget for EXL3 ({os.path.basename(exl3_dir)}, kv_q8={int(kv_q8)}, "
          f"dflash={df_vram_mb:.1f}MiB, max_context={cfg.max_context}): {eff_vram_mb:.1f} MiB",
          flush=True,
        )
    else:
      eff_vram_mb = cfg.vram_budget_mb

    cache_cfg = ExclusiveCacheConfig(
      vram_device=cfg.vram_device,
      ram_device=cfg.ram_device,
      ram_fallback_device=cfg.ram_fallback_device,
      vram_budget_mb=eff_vram_mb,
      evict_mode=cfg.evict_mode,
      sync_swaps=cfg.sync_swaps,
      max_promotes_per_step=cfg.max_promotes_per_step,
      max_promotes_prefill=cfg.max_promotes_prefill,
      max_prefill_chunk=cfg.chunk_size,
      hot_profile_path=cfg.hot_profile_path,
    )
    ed_spec = cfg.embed_device
    if ed_spec.endswith(":host"):
      emb_dev: str | tuple[str, bool] = (ed_spec[:-5], True)
    elif ed_spec.endswith(":vram"):
      emb_dev = (ed_spec[:-5], False)
    else:
      emb_dev = (ed_spec, False)

    model, kv, cache, ple_tables = load_exclusive_exl3_model(
      exl3_dir,
      max_context=cfg.max_context,
      config=cache_cfg,
      embed_device=emb_dev,
      verbose=verbose,
    )

    dflash_head: Any | None = None
    if is_dflash:
      from dflash2_qwen4 import Qwen4DFlash2Head
      dflash_head = Qwen4DFlash2Head.from_dir(
        os.path.expanduser(cfg.dflash_dir),
        device=cfg.vram_device,
        weight_dtype=cfg.dflash_dtype,
        codebooks_device=cfg.dflash_codebooks_device,
        kv_window=min(cfg.dflash_kv_window, cfg.max_context),
        verbose=verbose,
      )
      dflash_head.attach_target(model)

    tokenizer: SimpleTokenizer | None = None
    if os.path.isfile(os.path.join(exl3_dir, "tokenizer.json")):
      tokenizer = SimpleTokenizer.from_hf(exl3_dir, "qwen4")
      if getattr(tokenizer, "eos_id", 0) == 0 and kv.get("eos_token_id"):
        tokenizer.eos_id = int(kv["eos_token_id"])

    load_s = time.perf_counter() - t0
    eng = cls(model, kv, cache, None, ple_tables, tokenizer, cfg, load_time_s=load_s, dflash_head=dflash_head)
    if verbose:
      print(eng.footprint_summary(), flush=True)
    return eng

  @classmethod
  def from_components(
    cls,
    model: Transformer,
    kv: dict[str, Any],
    cache: ExclusiveMoECache | None,
    mtp_head: Qwen4MTPHead | None = None,
    ple_tables: list[CachedGGUFPackedTable] | None = None,
    tokenizer: SimpleTokenizer | None = None,
    config: EngineConfig | None = None,
    dflash_head: Any | None = None,
  ) -> "Qwen4Engine":
    cfg = config if config is not None else EngineConfig(vram_device="CPU", ram_device="CPU", snapshot_device="CPU")
    return cls(model, kv, cache, mtp_head, ple_tables or [], tokenizer, cfg, load_time_s=0.0, dflash_head=dflash_head)

  def get_runner(self, n_draft: int | None = None) -> Any:
    k = self.config.n_draft if n_draft is None else int(n_draft)
    runner = self._runners.get(k)
    if runner is None:
      dev = self.model._packed_tok_embd[3] if hasattr(self.model, "_packed_tok_embd") else str(self.model.output.weight.device)
      from tinygrad.llm.model import amd_custom_kernels_supported
      chunk_size = 1 if (self.model.has_recurrent_block and not amd_custom_kernels_supported(dev)) else self.config.chunk_size
      if self.dflash_head is not None:
        from dflash_runner import DFlash2SpeculativeRunner
        runner = DFlash2SpeculativeRunner(
          self.model,
          self.dflash_head,
          n_draft=k,
          dynamic_k=self.config.dflash_dynamic_k,
          dynamic_k_thresh=self.config.dflash_dynamic_k_thresh,
          chunk_size=chunk_size,
          snapshot_device=self.config.snapshot_device,
          pad_sdot4=self.config.pad_sdot4,
          kv_device=self.config.kv_device,
          block_verification=self.config.dflash_block_verification,
          on_reset=(self.cache.flush_pending_swaps if self.cache is not None else None),
        )
      else:
        assert self.mtp_head is not None
        runner = MTPSpeculativeRunner(
          self.model,
          self.mtp_head,
          n_draft=k,
          chunk_size=chunk_size,
          snapshot_device=self.config.snapshot_device,
          pad_sdot4=self.config.pad_sdot4,
          fuse_draft=self.config.fuse_draft,
          kv_device=self.config.kv_device,
        )
      self._runners[k] = runner
    return runner

  def reset(self) -> None:
    """Clear multi-turn prefix cache state (next prefill starts cleanly from pos=0)."""
    self.cached_ids = []
    self._pending_h = None
    self.model._cached_tokens = []
    if self.cache is not None:
      self.cache.flush_pending_swaps()
    if self.dflash_head is not None:
      self.dflash_head.reset()

  def encode(self, text: str) -> list[int]:
    assert self.tokenizer is not None, "tokenizer not loaded"
    return self.tokenizer.encode(text)

  def decode(self, ids: list[int]) -> str:
    assert self.tokenizer is not None, "tokenizer not loaded"
    return self.tokenizer.decode(ids)

  def _on_prefill_chunk(self, is_last: bool = True) -> Any:
    if self.cache is not None:
      return self.cache.step(as_decode=False, log_only=(not is_last))
    return None

  def _on_verify_step(self) -> Any:
    if self.cache is not None:
      # Pure-CPU/ctypes phase runs on _ctrl_pool concurrently with next round's blk.40 draft_all (~5.5ms)!
      return self.cache.begin_step_async(as_decode=True)
    return None

  def _on_before_verify(self) -> Any:
    if self.cache is not None:
      return self.cache.finish_step_async()
    return None

  def _compute_prefix_resume(self, prompt_ids: list[int]) -> tuple[int, Tensor | None]:
    L = len(self.cached_ids)
    if L > 0 and self._pending_h is not None and len(prompt_ids) > L and prompt_ids[:L] == self.cached_ids:
      return L, self._pending_h
    return 0, None

  def prefill(self, token_ids: list[int], *, n_draft: int | None = None) -> dict[str, Any]:
    """Explicitly prefill uncached suffix tokens so KV/GDN/PLE/MTP states are warm up to `token_ids`."""
    assert len(token_ids) >= 1, "token_ids must be non-empty"
    runner = self.get_runner(n_draft)
    start_pos, init_h = self._compute_prefix_resume(token_ids)
    t0 = time.perf_counter()
    _, pending_h = runner.prefill_range(
      list(token_ids),
      start_pos=start_pos,
      init_pending_h=init_h,
      on_prefill_chunk=self._on_prefill_chunk,
    )
    dt = time.perf_counter() - t0
    self.cached_ids = list(token_ids)
    self._pending_h = pending_h
    n_pref = len(token_ids) - start_pos
    return {
      "prompt_tokens": len(token_ids),
      "cached_prefix_tokens": start_pos,
      "prefill_tokens": n_pref,
      "prefill_s": dt,
      "pp_tps": n_pref / max(dt, 1e-9),
    }

  def generate_tokens(
    self,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    n_draft: int | None = None,
    stop_ids: set[int] | frozenset[int] | list[int] | None = None,
    seed: int = 0,
  ) -> Iterator[tuple[list[int], dict[str, Any]]]:
    """Generate tokens yielding `(token_ids_chunk, round_meta)` per speculative round.

    Automatically reuses the committed multi-turn KV/GDN/PLE/MTP prefix whenever `prompt_ids`
    strictly extends `self.cached_ids`, and commits exact prefix state on completion or early stop.
    """
    assert len(prompt_ids) >= 1, "prompt_ids must be non-empty"
    runner = self.get_runner(n_draft)
    start_pos, init_h = self._compute_prefix_resume(prompt_ids)
    stop_set: frozenset[int] | None = None
    if stop_ids is not None:
      stop_set = frozenset(stop_ids)
    elif self.tokenizer is not None and getattr(self.tokenizer, "eos_id", None) is not None:
      stop_set = frozenset({int(self.tokenizer.eos_id)})

    stats = MTPStats()
    t_start = time.perf_counter()
    t_first: float | None = None
    gen_count = 0

    try:
      for chunk, meta in runner.generate_rounds(
        prompt_ids,
        max_tokens=max_tokens,
        start_pos=start_pos,
        init_pending_h=init_h,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        stop_ids=stop_set,
        seed=seed,
        stats=stats,
        on_prefill_chunk=self._on_prefill_chunk,
        on_verify_step=self._on_verify_step,
        on_before_verify=self._on_before_verify,
      ):
        if t_first is None:
          t_first = time.perf_counter()
        gen_count += len(chunk)
        yield chunk, meta
    finally:
      t_end = time.perf_counter()
      # Commit exact multi-turn prefix state from runner
      self.cached_ids = list(getattr(runner, "last_committed_ids", []))
      self._pending_h = getattr(runner, "last_pending_h", None)

      # Populate comprehensive TurnMetrics
      prefill_toks = len(prompt_ids) - start_pos
      ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
      prefill_s = stats.t_prefill if stats.t_prefill > 0 else ttft_s

      # Steady-state round stats (skip first 3 warmup/capture rounds when enough rounds exist)
      n_r = len(stats.round_times)
      skip = 3 if n_r >= 6 else (1 if n_r >= 3 else 0)
      tail_r = stats.round_times[skip:]
      tail_c = stats.cache_ctrl_times[skip:] if len(stats.cache_ctrl_times) == n_r else [0.0] * len(tail_r)
      if tail_r:
        med_d = statistics.median(x[0] for x in tail_r) * 1000.0
        med_v = statistics.median(x[1] for x in tail_r) * 1000.0
        med_r = statistics.median(x[2] for x in tail_r) * 1000.0
        med_c = statistics.median(tail_c) * 1000.0
        steady_toks = sum(x[3] + 1 for x in tail_r)
        steady_s = sum(x[0] + x[1] + x[2] for x in tail_r) + sum(tail_c)
        steady_tps = steady_toks / max(steady_s, 1e-9)
      else:
        med_d = med_v = med_r = med_c = 0.0
        steady_s = max(t_end - (t_first or t_start), 1e-9)
        steady_tps = max(gen_count - 1, 0) / steady_s

      csum = self.cache.stats() if self.cache is not None else {}
      ple_hr = 0.0
      if self.ple_tables:
        h_tot = sum(t.stats()["hits"] for t in self.ple_tables)
        m_tot = sum(t.stats()["misses"] for t in self.ple_tables)
        ple_hr = h_tot / (h_tot + m_tot) if (h_tot + m_tot) > 0 else 0.0

      self.last_metrics = TurnMetrics(
        prompt_tokens=len(prompt_ids),
        cached_prefix_tokens=start_pos,
        prefill_tokens=prefill_toks,
        generated_tokens=gen_count,
        ttft_s=ttft_s,
        prefill_s=prefill_s,
        pp_tps=prefill_toks / max(prefill_s, 1e-9),
        total_s=t_end - t_start,
        steady_tg_tps=steady_tps,
        steady_ms_per_tok=(1000.0 / steady_tps) if steady_tps > 0 else 0.0,
        rounds=stats.rounds,
        accepted=stats.accepted,
        drafted=stats.drafted,
        accept_rate=stats.accept_rate,
        tok_per_round=stats.mean_tokens_per_round,
        accept_hist=dict(stats.accept_hist),
        k_hist=dict(getattr(runner, "last_k_hist", {})),
        med_draft_ms=med_d,
        med_verify_ms=med_v,
        med_rewind_ms=med_r,
        med_cache_ctrl_ms=med_c,
        cache_decode_hit_rate=float(csum.get("decode_hit_rate", 0.0)),
        cache_swaps=int(csum.get("swaps", 0)),
        ple_hit_rate=ple_hr,
      )

  def generate_text(
    self,
    messages_or_prompt: str | list[dict[str, str]],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    n_draft: int | None = None,
    stop_ids: set[int] | frozenset[int] | list[int] | None = None,
    seed: int = 0,
  ) -> tuple[str, TurnMetrics]:
    prompt_str = (
      format_chat([{"role": "user", "content": messages_or_prompt}])
      if isinstance(messages_or_prompt, str)
      else format_chat(messages_or_prompt)
    )
    prompt_ids = self.encode(prompt_str)
    out_ids: list[int] = []
    for chunk, _ in self.generate_tokens(
      prompt_ids,
      max_tokens=max_tokens,
      temperature=temperature,
      top_p=top_p,
      top_k=top_k,
      n_draft=n_draft,
      stop_ids=stop_ids,
      seed=seed,
    ):
      out_ids.extend(chunk)
    return self.decode(out_ids), self.last_metrics

  def ple_summary(self) -> str:
    if not self.ple_tables:
      return "ple_cache: disabled"
    parts = []
    for idx, t in enumerate(self.ple_tables):
      s = t.stats()
      parts.append(
        f"ple[{idx}]: hit={s['hit_rate']*100:.1f}% ({s['hits']}/{s['hits']+s['misses']}) "
        f"cache={s['cache_mib']:.1f}MiB workers={s['workers']} pread={s['pread']}"
      )
    return " | ".join(parts)

  def footprint_summary(self) -> str:
    lines = [f"=== Qwen4Engine loaded in {self.load_time_s:.2f}s ==="]
    if self.dflash_head is not None:
      df = self.dflash_head
      df_vram = (getattr(df, "vram_weight_bytes", 0) + getattr(df, "kv_cache_bytes", 0)) / 1048576.0
      df_host = getattr(df, "host_weight_bytes", 0) / 1048576.0
      dyn_str = (
        f"dynamic_k={','.join(str(x) for x in self.config.dflash_dynamic_k)}@{self.config.dflash_dynamic_k_thresh:.2f}"
        if self.config.dflash_dynamic_k
        else f"verify_k={self.config.n_draft}"
      )
      lines.append(
        f"  DFlash-2: dtype={self.config.dflash_dtype} | vram={df_vram:.1f}MiB | host_cb={df_host:.1f}MiB | "
        f"{dyn_str} | block_verify={self.config.dflash_block_verification} | "
        f"kv_win={df.kv_window} | blk.40=SKIPPED | snapshot={self.config.snapshot_device}"
      )
    else:
      blk40_loc = f"{self.config.vram_device}:VRAM" if self.config.blk40_vram else f"{self.config.vram_device}:GTT"
      lines.append(
        f"  MTP: blk.40 experts={blk40_loc} | n_draft={self.config.n_draft} | "
        f"fuse_draft={self.config.fuse_draft} | pad_sdot4={self.config.pad_sdot4} | "
        f"snapshot={self.config.snapshot_device}"
      )
    if self.cache is not None:
      lines.append(self.cache.summary())
    lines.append(f"  {self.ple_summary()}")
    try:
      with open("/proc/self/status", "r") as f:
        for line in f:
          if line.startswith(("VmRSS:", "VmHWM:")):
            lines.append(f"  proc {line.strip()}")
    except OSError:
      pass
    return "\n".join(lines)

  def close(self) -> None:
    if self._closed:
      return
    self._closed = True
    if self.cache is not None:
      self.cache.close()
    for t in self.ple_tables:
      t.close()


def run_benchmark(engine: Qwen4Engine, args: argparse.Namespace) -> int:
  drafts = [int(x.strip()) for x in args.drafts.split(",") if x.strip()]
  prompt_names = [x.strip() for x in args.prompts.split(",") if x.strip()]

  # Sampling configs: if user gave explicit --temperature, run that; else run BOTH greedy & Qwen recommended!
  if args.temperature is not None:
    sampling_cfgs = [
      (
        f"T={args.temperature:.2f},p={args.top_p:.2f},k={args.top_k}",
        args.temperature,
        args.top_p,
        args.top_k,
      )
    ]
  else:
    sampling_cfgs = [
      ("greedy", 0.0, 1.0, 0),
      ("rec(T=0.7,p=0.95,k=20)", 0.7, 0.95, 20),
    ]

  # 1. Warmup coding session (warms ExclusiveMoECache VRAM slots + ple_cache + TinyJits!)
  if args.warmup_tokens > 0:
    w_k = drafts[0]
    w_tag, w_temp, w_p, w_tk = sampling_cfgs[0]
    print(f"\n=== Warmup ({args.warmup_tokens} tok, K={w_k}, {w_tag}) ===", flush=True)
    engine.reset()
    _, wm = engine.generate_text(
      BENCH_PROMPTS["warmup"],
      max_tokens=args.warmup_tokens,
      temperature=w_temp,
      top_p=w_p,
      top_k=w_tk,
      n_draft=w_k,
      seed=args.seed,
    )
    print(wm.format_line(f"WARMUP-K{w_k}:{w_tag}"), flush=True)

  # 2. Timed benchmarks
  for k in drafts:
    for s_tag, temp, top_p, top_k in sampling_cfgs:
      print(f"\n=== Bench K={k} | {s_tag} ===", flush=True)
      for pname in prompt_names:
        prompt = BENCH_PROMPTS.get(pname, pname)
        engine.reset()
        text, m = engine.generate_text(
          prompt,
          max_tokens=args.max_tokens,
          temperature=temp,
          top_p=top_p,
          top_k=top_k,
          n_draft=k,
          seed=args.seed,
        )
        print(m.format_line(f"K{k}:{s_tag}:{pname}"), flush=True)
        preview = text[:160].replace("\n", "\\n")
        print(f"    preview: {preview!r}", flush=True)

  # 3. Optional 2-turn KV prefix reuse test
  if args.multi_turn:
    k = drafts[0]
    s_tag, temp, top_p, top_k = sampling_cfgs[-1]
    print(f"\n=== Multi-Turn Prefix Reuse Check (K={k}, {s_tag}) ===", flush=True)
    engine.reset()
    msgs = [{"role": "user", "content": BENCH_PROMPTS["quicksort"]}]
    reply1, m1 = engine.generate_text(
      msgs, max_tokens=64, temperature=temp, top_p=top_p, top_k=top_k, n_draft=k, seed=args.seed
    )
    print(m1.format_line("TURN-1"), flush=True)
    msgs.append({"role": "assistant", "content": reply1})
    msgs.append({"role": "user", "content": "Now add 3 concise unit tests for it."})
    reply2, m2 = engine.generate_text(
      msgs, max_tokens=64, temperature=temp, top_p=top_p, top_k=top_k, n_draft=k, seed=args.seed + 1
    )
    print(m2.format_line("TURN-2(prefix-reuse)"), flush=True)
    print(f"    turn2 preview: {reply2[:140].replace(chr(10), ' ')!r}", flush=True)

  # 4. Final telemetry summary
  print("\n=== Final Engine Telemetry ===", flush=True)
  if engine.cache is not None:
    print(engine.cache.summary(), flush=True)
  print(f"  {engine.ple_summary()}", flush=True)
  return 0


def main() -> int:
  ap = argparse.ArgumentParser(description="Unified Qwen4-35B-A3B Engine (ExclusiveMoECache + ple_cache + blk.40 MTP)")
  ap.add_argument("--model", default=DEFAULT_MODEL)
  ap.add_argument("--exl3-dir", default=None, help="Optional EXL3 safetensors model directory (uses Qwen4Engine.from_exl3)")
  ap.add_argument("--max-context", type=int, default=4096)
  ap.add_argument("--vram-budget-mb", type=float, default=0.0, help="Dynamic MoE VRAM budget MiB (0 = auto-max for max_context)")
  ap.add_argument("--evict-mode", choices=("sdma", "nvme"), default="sdma")
  ap.add_argument("--sync-swaps", action="store_true")
  ap.add_argument("--max-promotes-per-step", type=int, default=4)
  ap.add_argument("--hot-profile", default=None, help="Load initial hot experts straight into VRAM from JSON profile")
  ap.add_argument("--save-hot-profile", default=None, help="Save updated hot expert profile JSON on exit")
  ap.add_argument("--ple-cache-mb", type=int, default=20)
  ap.add_argument("--ple-workers", type=int, default=24)
  ap.add_argument("--blk40-vram", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--pad-sdot4", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--fuse-draft", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--snapshot-device", default="AMD:0")
  ap.add_argument("--embed-device", default="AMD:0:host", help="token_embd placement: AMD:0:host (default, 0 VRAM, pure GPU HCQ) or CPU")
  ap.add_argument("--kv-device", default="AMD:0", help="QSA KV cache placement: AMD:0 (VRAM), AMD:0:host (PCIe DDR5 +660 MiB @ 32K, 0 hops!), AMD:0:host:all, AMD:1, auto")
  ap.add_argument("--chunk-size", type=int, default=64)

  # Run modes
  ap.add_argument("--bench", action="store_true", help="Run warm coding benchmark")
  ap.add_argument("--warmup-tokens", type=int, default=128)
  ap.add_argument("--max-tokens", type=int, default=128)
  ap.add_argument("--drafter", choices=("mtp", "dflash2"), default="mtp", help="Speculative drafter: mtp (blk.40) or dflash2 (0 blk.40 loaded)")
  ap.add_argument("--verify-k", default=None, help="Comma-separated verify K values (e.g. '3' or '3,5'; overrides --drafts)")
  ap.add_argument("--dynamic-k", default=None, help="Confidence-gated dynamic verify K choices for DFlash-2 (e.g. '3,5' or '3,4')")
  ap.add_argument("--dynamic-k-thresh", type=float, default=0.20, help="Prefix draft probability threshold for dynamic K extension (default: 0.20)")
  ap.add_argument("--dflash-dir", default=DEFAULT_DFLASH2_DIR, help="Path to RadixArk/Qwen4-35B-A3B-Dflash2 directory")
  ap.add_argument("--dflash-dtype", choices=("q8", "fp16", "bf16"), default="q8", help="DFlash-2 weight dtype (default: q8 = 290 MiB VRAM)")
  ap.add_argument("--dflash-codebooks-device", choices=("host", "vram", "cpu"), default="host", help="DFlash-2 selector codebooks placement (default: host = 0 VRAM)")
  ap.add_argument("--block-verification", action=argparse.BooleanOptionalAction, default=True, help="Lossless SGLang block verification for stochastic DFlash-2")
  ap.add_argument("--dflash-kv-window", type=int, default=2048, help="DFlash-2 sliding-window KV size (max 2048)")
  ap.add_argument("--drafts", default=None, help="Comma-separated K values (default: '3' for dflash2, '2' for mtp)")
  ap.add_argument("--prompts", default="lru_rust,quicksort", help="Comma-separated benchmark prompts")
  ap.add_argument("--multi-turn", action="store_true", help="Also run 2-turn KV prefix reuse test")
  ap.add_argument("--prompt", default=None, help="Run a single interactive prompt")
  ap.add_argument("--temperature", type=float, default=None, help="Sampling temperature (0.0=greedy; omit in --bench to run both greedy & 0.7)")
  ap.add_argument("--top-p", type=float, default=0.95)
  ap.add_argument("--top-k", type=int, default=20)
  ap.add_argument("--seed", type=int, default=42)
  args = ap.parse_args()

  eff_drafts = args.verify_k if args.verify_k is not None else (args.drafts if args.drafts is not None else ("3" if args.drafter == "dflash2" else "2"))
  args.drafts = eff_drafts
  dyn_k_tuple = None
  if args.dynamic_k:
    from dflash2_qwen4 import parse_dynamic_k
    dyn_k_tuple = parse_dynamic_k(args.dynamic_k)
  first_draft = dyn_k_tuple[0] if dyn_k_tuple is not None else int(eff_drafts.split(",")[0].strip())
  cfg = EngineConfig(
    model_path=args.model,
    max_context=args.max_context,
    vram_budget_mb=args.vram_budget_mb,
    evict_mode=args.evict_mode,
    sync_swaps=args.sync_swaps,
    max_promotes_per_step=args.max_promotes_per_step,
    hot_profile_path=args.hot_profile,
    ple_cache_mb=args.ple_cache_mb,
    ple_workers=args.ple_workers,
    n_draft=first_draft,
    chunk_size=args.chunk_size,
    blk40_vram=(False if args.drafter == "dflash2" else args.blk40_vram),
    snapshot_device=args.snapshot_device,
    embed_device=args.embed_device,
    kv_device=args.kv_device,
    pad_sdot4=args.pad_sdot4,
    fuse_draft=args.fuse_draft,
    drafter=args.drafter,
    dflash_dir=os.path.expanduser(args.dflash_dir),
    dflash_dtype=args.dflash_dtype,
    dflash_codebooks_device=args.dflash_codebooks_device,
    dflash_block_verification=args.block_verification,
    dflash_kv_window=args.dflash_kv_window,
    dflash_dynamic_k=dyn_k_tuple,
    dflash_dynamic_k_thresh=args.dynamic_k_thresh,
    exl3_dir=args.exl3_dir,
  )

  engine = Qwen4Engine.from_exl3(cfg, verbose=True) if args.exl3_dir else Qwen4Engine.from_gguf(cfg, verbose=True)
  try:
    if args.bench or args.prompt is None:
      return run_benchmark(engine, args)
    temp = 0.0 if args.temperature is None else args.temperature
    text, m = engine.generate_text(
      args.prompt,
      max_tokens=args.max_tokens,
      temperature=temp,
      top_p=args.top_p,
      top_k=args.top_k,
      n_draft=first_draft,
      seed=args.seed,
    )
    print(text, flush=True)
    print("\n" + m.format_line(f"GEN-K{first_draft}"), flush=True)
    if engine.cache is not None:
      print(engine.cache.summary(), flush=True)
    return 0
  finally:
    if args.save_hot_profile and engine.cache is not None:
      saved = engine.cache.save_hot_profile(args.save_hot_profile)
      print(f"Saved hot expert profile -> {saved} ({saved.stat().st_size / 1024:.1f} KiB)", flush=True)
    engine.close()


if __name__ == "__main__":
  raise SystemExit(main())
