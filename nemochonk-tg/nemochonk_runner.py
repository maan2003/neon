"""End-to-end NemoChonk-Nano-95B-A7B-Preview inference engine & CLI runner.

Wires together:
  - `nemochonk_safetensors.py` + `nemochonk_model.py` (40-layer 3-tier EXL3 + `shortcut_moe_pos1` overlap)
  - `nvme_streamer.py` (`io_uring` / `O_DIRECT` `pread_pool` + unified zero-copy `AMD:1` host pool)
  - `rdna3_nemochonk_kernels.py` (78-build 0-spill RDNA3 HIP kernels)
  - `dflash2_nemochonk.py` (`B-Line-DBlaze-V2`, `dynamic_k=(3,5,7)`, `DDTree T=8..16`, `PLDMixer`)
  - `tekken_v6.py` (pure-Python Tekken v6 tokenizer + `chat_template.jinja`)

Example usage on `no-plastic`:
  DEV=KFD+AMD python3 nemochonk_runner.py \
    --model-dir ~/models/nemochonk-95b-exl3-3.12bpw \
    --experts-bin ~/models/nemochonk-95b-exl3-3.12bpw/experts.bin \
    --drafter-dir ~/models/nemochonk-dblaze2-v2 \
    --mode dblaze --dynamic-k 3,5,7 --pld \
    --prompt "Write a fast Rust lock-free ring buffer." --max-tokens 128
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterator, Sequence

_THIS_DIR = str(Path(__file__).resolve().parent)
_QWEN4_TG = str(Path(__file__).resolve().parent.parent / "qwen4-tg")
_TG_DIR = str(Path(__file__).resolve().parent.parent / "qwen4-tg" / "tinygrad")
for _p in (_THIS_DIR, _QWEN4_TG, _TG_DIR):
  if _p not in sys.path:
    sys.path.insert(0, _p)

from tinygrad import Device, Tensor, dtypes

from dflash2_nemochonk import (
  DDTree,
  NemoChonkDFlash2Head,
  PLDMixer,
  SuffixAutomatonDraft,
  choose_dynamic_k,
  choose_dynamic_tree_size,
  parse_dynamic_k,
  prune_ddtree,
  verify_stochastic_sparse,
  verify_tree_stochastic_sparse,
)
from nemochonk_model import (
  NemoChonkCache,
  NemoChonkTextModel,
  TinyGradThreeTierExpertCache,
  load_nemochonk_exl3_model,
)
from tekken_v6 import TekkenV6Tokenizer


# ---------------------------------------------------------------------------
# Sampling Helpers (Greedy & Temperature / Top-K)
# ---------------------------------------------------------------------------
def _logits_to_topk_probs(
  logits_row: Tensor,
  temperature: float,
  top_k: int = 64,
) -> tuple[list[int], list[float]]:
  """Extract top-K `(ids, probs)` from `[vocab]` logits row."""
  if temperature <= 0.0:
    tid = int(logits_row.argmax().item())
    return [tid], [1.0]
  vals, idxs = logits_row.cast(dtypes.float32).topk(top_k, dim=-1)
  vs = [float(v) / temperature for v in vals.tolist()]
  ids = [int(i) for i in idxs.tolist()]
  m = max(vs)
  exps = [math.exp(v - m) for v in vs]
  s = sum(exps) or 1.0
  return ids, [e / s for e in exps]


def _sample_from_logits(logits_row: Tensor, temperature: float, rng: random.Random) -> int:
  if temperature <= 0.0:
    return int(logits_row.argmax().item())
  ids, probs = _logits_to_topk_probs(logits_row, temperature, top_k=64)
  u = rng.random()
  cdf = 0.0
  for tid, p in zip(ids, probs):
    cdf += p
    if u <= cdf:
      return tid
  return ids[-1]


def _extract_sparse_target_dist(
  logits: Tensor,  # [1, T, vocab]
  temperature: float,
  top_k: int = 64,
) -> tuple[list[list[int]], list[list[float]]]:
  """Extract per-position sparse top-K `(ids, probs)` for lossless speculative verification."""
  T = int(logits.shape[1])
  all_ids: list[list[int]] = []
  all_probs: list[list[float]] = []
  if temperature <= 0.0:
    argm = logits[0].argmax(axis=-1).tolist()
    for tid in argm:
      all_ids.append([int(tid)])
      all_probs.append([1.0])
    return all_ids, all_probs

  vals, idxs = logits[0].cast(dtypes.float32).topk(top_k, dim=-1)
  v_rows = vals.tolist()
  i_rows = idxs.tolist()
  for t in range(T):
    vs = [float(v) / temperature for v in v_rows[t]]
    ids = [int(i) for i in i_rows[t]]
    m = max(vs)
    exps = [math.exp(v - m) for v in vs]
    s = sum(exps) or 1.0
    all_ids.append(ids)
    all_probs.append([e / s for e in exps])
  return all_ids, all_probs


def _concat_taps(taps: list[Tensor] | None) -> Tensor:
  assert taps is not None
  if len(taps) == 1:
    return taps[0]
  assert len(taps) == 5
  return Tensor.cat(*taps, dim=-1).contiguous()


# ---------------------------------------------------------------------------
# Engine Stats & Runner
# ---------------------------------------------------------------------------
@dataclass
class RunStats:
  prompt_tokens: int = 0
  generated_tokens: int = 0
  prefill_s: float = 0.0
  decode_s: float = 0.0
  verify_steps: int = 0
  pld_steps: int = 0
  draft_s: float = 0.0
  verify_s: float = 0.0
  commit_verify_s: float = 0.0
  commit_ctx_s: float = 0.0
  steady_tokens: int = 0
  steady_s: float = 0.0
  steady_steps: int = 0
  mean_accept: float = 0.0
  moe_stats: dict[str, Any] | None = None
  phase_ms: dict[str, float] | None = None


class NemoChonkEngine:
  """High-level inference engine for NemoChonk-Nano-95B-A7B + B-Line-DBlaze-V2 + PLD."""

  def __init__(
    self,
    model: NemoChonkTextModel,
    cache: NemoChonkCache,
    tokenizer: TekkenV6Tokenizer,
    drafter: NemoChonkDFlash2Head | None = None,
  ):
    self.model = model
    self.cache = cache
    self.tokenizer = tokenizer
    self.drafter = drafter
    if self.drafter is not None:
      self.drafter.attach_target(self.model)

  def prefill(self, prompt_ids: Sequence[int], *, chunk_size: int = 16) -> tuple[int, Tensor | None]:
    """Prefill prompt tokens in chunks; return `(first_logits_row_argmax_or_logits, last_taps)`."""
    self.cache.reset()
    if self.drafter is not None:
      self.drafter.reset()

    n = len(prompt_ids)
    assert n >= 1
    last_logits: Tensor | None = None
    # Prevent long prefills from polluting Tier-1 decode cache with one-off prompt experts!
    ec_inner = getattr(self.model.expert_cache, "cache", None)
    old_auto_prom = getattr(ec_inner, "auto_promote_tier1", None)
    if ec_inner is not None and old_auto_prom is not None and n > 8:
      ec_inner.auto_promote_tier1 = False
    pos = 0
    try:
      while pos < n:
        end = min(n, pos + chunk_size)
        chunk = list(prompt_ids[pos:end])
        is_last = (end == n)
        logits, taps = self.model.forward(
          chunk,
          self.cache,
          capture_hidden_taps=(self.drafter is not None),
          last_token_only_logits=is_last,
          advance_seen=True,
        )
        if self.drafter is not None and taps is not None:
          self.drafter.prefill_context(_concat_taps(taps), pos)
        if is_last:
          last_logits = logits
        pos = end
    finally:
      if ec_inner is not None and old_auto_prom is not None:
        ec_inner.auto_promote_tier1 = old_auto_prom
    assert last_logits is not None
    return last_logits[0, -1, :]

  def generate_stream(
    self,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 128,
    mode: str = "dblaze",            # "t1" | "dblaze" | "ddtree"
    temperature: float = 0.0,
    dynamic_k: tuple[int, ...] = (3, 5, 7),
    dynamic_k_thresh: float = 0.35,
    tree_size: int = 8,
    dynamic_tree_sizes: tuple[int, ...] | None = None,
    use_pld: bool = True,
    chunk_size: int = 16,
    seed: int = 42,
    stop_token_ids: Sequence[int] | None = None,
  ) -> tuple[Iterator[int], RunStats]:
    stats = RunStats(prompt_tokens=len(prompt_ids))
    stop_set = set(stop_token_ids if stop_token_ids is not None else [self.model.config.eos_token_id])
    rng = random.Random(seed)
    self.model.reset_moe_stats()

    def _gen() -> Iterator[int]:
      t_pre0 = time.perf_counter()
      first_logits = self.prefill(prompt_ids, chunk_size=chunk_size)
      first_tok = _sample_from_logits(first_logits, temperature, rng)
      stats.prefill_s = time.perf_counter() - t_pre0

      seq = list(prompt_ids) + [first_tok]
      stats.generated_tokens = 1
      yield first_tok
      if first_tok in stop_set or max_tokens <= 1:
        stats.moe_stats = self.model.moe_stats_summary()
        return

      sam = SuffixAutomatonDraft() if use_pld else None
      if sam is not None:
        sam.sync_up_to(seq, len(seq))

      t_dec0 = time.perf_counter()
      cur_tok = first_tok
      eff_mode = mode if (self.drafter is not None or mode == "t1") else "t1"
      step_idx = 0
      dyn_tree = tuple(sorted({int(t) for t in dynamic_tree_sizes if 2 <= int(t) <= 16})) if dynamic_tree_sizes else None
      tree_cost_ema: dict[int, float] = {2: 110.0, 3: 125.0, 4: 145.0, 6: 175.0, 8: 205.0}
      tree_size_counts: dict[int, int] = {}
      setattr(stats, "tree_size_counts", tree_size_counts)

      while stats.generated_tokens < max_tokens:
        rem = max_tokens - stats.generated_tokens
        if self.cache.seen_tokens + 16 >= self.cache.max_context:
          break
        t_step0 = time.perf_counter()
        gen_before = stats.generated_tokens

        # ---- Mode 1: Vanilla T=1 decode ----
        if eff_mode == "t1" or rem <= 1:
          t0 = time.perf_counter()
          is_greedy = (temperature <= 0.0)
          logits, _ = self.model.forward([cur_tok], self.cache, greedy_argmax=is_greedy, advance_seen=True)
          nxt = int(logits.tolist()[0]) if is_greedy else _sample_from_logits(logits[0, 0, :], temperature, rng)
          stats.verify_s += time.perf_counter() - t0
          stats.verify_steps += 1
          cur_tok = nxt
          seq.append(nxt)
          stats.generated_tokens += 1
          if step_idx >= 3:
            stats.steady_tokens += 1
            stats.steady_s += time.perf_counter() - t_step0
            stats.steady_steps += 1
          step_idx += 1
          yield nxt
          if nxt in stop_set:
            break
          continue

        assert self.drafter is not None
        base_pos = self.cache.seen_tokens

        # ---- Optional SAM (Suffix Automaton) fast path (zero drafter compute on suffix match!) ----
        pld_draft_toks: list[int] | None = None
        if sam is not None:
          if eff_mode == "tree":
            pld_choices = tuple(t - 1 for t in (dyn_tree if dyn_tree else (min(int(tree_size), 16),)) if t >= 2)
          else:
            pld_choices = dynamic_k
          if pld_choices:
            pld_res = sam.draft_linear(seq, k_choices=pld_choices, min_match_len=4, max_k=min(max(pld_choices), rem - 1))
            if pld_res is not None and len(pld_res.tokens) in pld_choices:
              pld_draft_toks = list(pld_res.tokens)

        # ---- Mode 2: DBlaze-V2 dynamic_k=(3,5,7) chain verify (or PLD chain in dblaze mode) ----
        if eff_mode == "dblaze":
          t_d0 = time.perf_counter()
          if pld_draft_toks is not None:
            draft_toks = pld_draft_toks
            cand_ids = None
            q_rows = None
            used_pld = True
            stats.pld_steps += 1
          else:
            used_pld = False
            max_k = min(max(dynamic_k), rem - 1, self.drafter.cfg.block_size - 1)
            if temperature <= 0.0:
              if len(dynamic_k) > 1 and hasattr(self.drafter, "draft_block_greedy_conf"):
                draft_toks, g_cands, g_qrows = self.drafter.draft_block_greedy_conf(
                  cur_tok, base_pos, verify_k=max_k
                )
                k_pick, _ = choose_dynamic_k(
                  dynamic_k, draft_toks, g_cands, g_qrows, dynamic_k_thresh, max_allowed=max_k
                )
                draft_toks = draft_toks[:k_pick]
              else:
                draft_toks = self.drafter.draft_block_greedy(cur_tok, base_pos, verify_k=max_k)
              cand_ids = None
              q_rows = None
            else:
              u_draft = [rng.random() for _ in range(max_k)]
              draft_toks, cand_ids, q_rows = self.drafter.draft_block_stochastic(
                cur_tok, base_pos, temperature, u_draft, verify_k=max_k
              )
              k_pick, _ = choose_dynamic_k(
                dynamic_k, draft_toks, cand_ids, q_rows, dynamic_k_thresh, max_allowed=max_k
              )
              draft_toks = draft_toks[:k_pick]
              cand_ids = cand_ids[:k_pick]
              q_rows = q_rows[:k_pick]
          stats.draft_s += time.perf_counter() - t_d0

          # Verify [anchor=cur_tok, *draft_toks] in ONE batched forward pass!
          t_v0 = time.perf_counter()
          verify_toks = [cur_tok] + list(draft_toks)
          T_ver = len(verify_toks)
          self.cache.snapshot_for_verify()
          is_greedy = (temperature <= 0.0)
          logits, taps = self.model.forward(
            verify_toks,
            self.cache,
            record_gdp_history=True,
            capture_hidden_taps=True,
            greedy_argmax=is_greedy,
            advance_seen=False,
          )
          if is_greedy:
            argm = logits.tolist()
            t_ids = [[int(tid)] for tid in argm]
            t_probs = [[1.0] for _ in argm]
          else:
            t_ids, t_probs = _extract_sparse_target_dist(logits, temperature)
          stats.verify_s += time.perf_counter() - t_v0
          stats.verify_steps += 1

          if used_pld or temperature <= 0.0 or cand_ids is None or q_rows is None:
            u_acc = [rng.random() for _ in range(len(draft_toks))]
            u_bon = rng.random()
            if temperature <= 0.0:
              # Exact greedy match
              emitted: list[int] = []
              n_acc = 0
              for j, dt in enumerate(draft_toks):
                tgt = t_ids[j][0]
                if tgt == dt:
                  emitted.append(dt)
                  n_acc += 1
                else:
                  emitted.append(tgt)
                  break
              else:
                emitted.append(t_ids[len(draft_toks)][0])
            else:
              n_acc, bonus_tok = PLDMixer.verify_pld_stochastic(draft_toks, t_ids, t_probs, u_acc, u_bon)
              emitted = list(draft_toks[:n_acc]) + [bonus_tok]
          else:
            u_acc = [rng.random() for _ in range(len(draft_toks))]
            u_fin = rng.random()
            n_acc, bonus_tok = verify_stochastic_sparse(
              draft_toks, cand_ids, q_rows, t_ids, t_probs, u_acc, u_fin, block_verification=True
            )
            emitted = list(draft_toks[:n_acc]) + [bonus_tok]

          # Commit accepted prefix [0 .. n_acc] (anchor + n_acc accepted drafts => n_acc + 1 verified positions!)
          n_commit = n_acc + 1
          t_cv0 = time.perf_counter()
          self.cache.commit_verify_step(accepted_node_idx=n_acc, new_seen_tokens=base_pos + n_commit)
          if hasattr(self.model, "commit_accepted_experts"):
            self.model.commit_accepted_experts(range(n_commit))
          t_cv1 = time.perf_counter()
          stats.commit_verify_s += (t_cv1 - t_cv0)
          if taps is not None:
            self.drafter.commit_context(_concat_taps(taps), base_pos, n_commit)
          stats.commit_ctx_s += (time.perf_counter() - t_cv1)

          stopped = False
          for tok in emitted:
            if stats.generated_tokens >= max_tokens:
              break
            seq.append(tok)
            stats.generated_tokens += 1
            cur_tok = tok
            yield tok
            if tok in stop_set:
              stopped = True
              break
          if step_idx == 2 and self.model.profile_phases:
            self.model.reset_phase_profile()
          if step_idx >= 3:
            stats.steady_tokens += (stats.generated_tokens - gen_before)
            stats.steady_s += time.perf_counter() - t_step0
            stats.steady_steps += 1
          step_idx += 1
          if stopped:
            break
          continue

        # ---- Mode 3: DBlaze-V2 Single-Pass DDTree (static or Bayes-optimal dynamic_tree_sizes!) ----
        t_d0 = time.perf_counter()
        used_pld_tree = False
        if pld_draft_toks is not None and temperature <= 0.0:
          # Reuse the exact compiled tree graph for PLD (zero extra linear-mode JIT compiles!)
          T_pld = 1 + len(pld_draft_toks)
          tree = DDTree(
            T_tree=T_pld,
            K=len(pld_draft_toks),
            top_k=1,
            node_tok=[cur_tok] + list(pld_draft_toks),
            parent_idx=[-1] + list(range(len(pld_draft_toks))),
            depth=list(range(T_pld)),
            child_rank=[-1] + [0] * len(pld_draft_toks),
            ancestor_mask=[(1 << (i + 1)) - 1 for i in range(T_pld)],
            cand_ids=[[int(t)] for t in pld_draft_toks],
            q_node=[[1.0] for _ in range(T_pld)],
          )
          used_pld_tree = True
          stats.pld_steps += 1
        else:
          eff_tree = min(max(dyn_tree) if dyn_tree else int(tree_size), 16)
          u_tree = [rng.random() for _ in range(eff_tree - 1)]
          tree = self.drafter.draft_tree(
            cur_tok, base_pos, u_tree, max(temperature, 1e-5),
            T_tree=eff_tree, greedy=(temperature <= 0.0),
          )
          if dyn_tree is not None and len(dyn_tree) > 1:
            t_pick = choose_dynamic_tree_size(tree, dyn_tree, tree_cost_ema)
            if t_pick < tree.T_tree:
              tree = prune_ddtree(tree, t_pick)
        stats.draft_s += time.perf_counter() - t_d0
        tree_size_counts[len(tree.node_tok)] = tree_size_counts.get(len(tree.node_tok), 0) + 1

        # Fast `@TinyJit` DDTree verify: pass list[int] tokens + parent_idx + ancestor_mask bitmask (ZERO eager Tensors!)
        T_tr = len(tree.node_tok)
        parent_idx = [-1] + [int(p) for p in tree.parent_idx[1:]]
        t_v0 = time.perf_counter()
        self.cache.snapshot_for_verify()
        is_greedy = (temperature <= 0.0)
        logits, taps = self.model.forward(
          list(tree.node_tok),
          self.cache,
          parent_idx=parent_idx,
          tree_mask_u32=list(tree.ancestor_mask),
          record_gdp_history=True,
          capture_hidden_taps=True,
          greedy_argmax=is_greedy,
          advance_seen=False,
        )
        if is_greedy:
          argm = logits.tolist()
          t_ids = [[int(tid)] for tid in argm]
          t_probs = [[1.0] for _ in argm]
        else:
          t_ids, t_probs = _extract_sparse_target_dist(logits, temperature)
        stats.verify_s += time.perf_counter() - t_v0
        stats.verify_steps += 1

        # Lossless tree verification along Heavy-Light DFS tree
        if is_greedy:
          # Exact greedy walk down the tree matching target argmax at each node
          children = tree.children_in_draw_order()
          accepted_nodes = [0]
          emitted_tree: list[int] = []
          u = 0
          while True:
            tgt = t_ids[u][0]
            emitted_tree.append(tgt)
            hit = None
            for v in children[u]:
              if tree.node_tok[v] == tgt:
                hit = v
                break
            if hit is None:
              break
            accepted_nodes.append(hit)
            u = hit
        else:
          accepted_nodes, bonus_tok = verify_tree_stochastic_sparse(
            tree, t_ids, t_probs, [rng.random() for _ in range(T_tr)], rng.random(),
          )
          emitted_tree = [tree.node_tok[v] for v in accepted_nodes[1:]] + [bonus_tok]
        # accepted_nodes includes root 0 + accepted draft node indices
        n_commit = len(accepted_nodes)
        t_cv0 = time.perf_counter()
        self.cache.compact_kv_branch(base_pos, accepted_nodes)
        self.cache.commit_verify_step(
          accepted_node_idx=accepted_nodes[-1],
          new_seen_tokens=base_pos + n_commit,
          accepted_path=accepted_nodes,
        )
        if hasattr(self.model, "commit_accepted_experts"):
          self.model.commit_accepted_experts(accepted_nodes)
        t_cv1 = time.perf_counter()
        stats.commit_verify_s += (t_cv1 - t_cv0)
        if taps is not None:
          if not hasattr(self, "_commit_meta_buf"):
            from dflash2_nemochonk import _StaticScalarBuf
            self._commit_meta_buf = _StaticScalarBuf((2,), dtypes.int32, "I", self.model.vram_device)
          packed_idx = 0
          for i, slot in enumerate(accepted_nodes[:8]):
            packed_idx |= (int(slot) & 0xF) << (4 * i)
          cm_t = self._commit_meta_buf.write([int(n_commit), int(packed_idx)])
          self.drafter.commit_decode_tree(_concat_taps(taps), base_pos, cm_t, win_len=n_commit)
        stats.commit_ctx_s += (time.perf_counter() - t_cv1)

        stopped = False
        for tok in emitted_tree:
          if stats.generated_tokens >= max_tokens:
            break
          seq.append(tok)
          stats.generated_tokens += 1
          cur_tok = tok
          yield tok
          if tok in stop_set:
            stopped = True
            break
        if step_idx == 2 and self.model.profile_phases:
          self.model.reset_phase_profile()
        if step_idx >= 3:
          step_dt = time.perf_counter() - t_step0
          stats.steady_tokens += (stats.generated_tokens - gen_before)
          stats.steady_s += step_dt
          stats.steady_steps += 1
          if dyn_tree is not None and not used_pld_tree:
            prev_c = tree_cost_ema.get(T_tr, step_dt * 1000.0)
            tree_cost_ema[T_tr] = 0.8 * prev_c + 0.2 * (step_dt * 1000.0)
        step_idx += 1
        if stopped:
          break

      stats.decode_s = time.perf_counter() - t_dec0
      if stats.verify_steps > 0:
        stats.mean_accept = max(0, stats.generated_tokens - 1) / float(stats.verify_steps)
      stats.moe_stats = self.model.moe_stats_summary()
      if self.model.profile_phases:
        stats.phase_ms = self.model.phase_profile_summary()

    return _gen(), stats


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
  ap = argparse.ArgumentParser(description="NemoChonk-Nano-95B-A7B TinyGrad 3-Tier NVMe + DBlaze-V2 Runner")
  ap.add_argument("--model-dir", type=str, required=True, help="Path to NemoChonk EXL3 model directory")
  ap.add_argument("--experts-bin", type=str, default=None, help="Path to packed 4K-aligned experts.bin")
  ap.add_argument("--drafter-dir", type=str, default=None, help="Path to B-Line-DBlaze-V2 directory")
  ap.add_argument("--drafter-quant", type=str, default="q4_1", choices=("q4_1", "q5", "q8", "fp16"))
  ap.add_argument("--mode", type=str, default="dblaze", choices=("t1", "dblaze", "ddtree"))
  ap.add_argument("--dynamic-k", type=str, default="3,5,7")
  ap.add_argument("--tree-size", type=int, default=8)
  ap.add_argument("--pld", action="store_true", help="Enable PLD n-gram copy lookup")
  ap.add_argument("--prompt", type=str, default="Explain how io_uring works in Linux in 4 concise bullet points.")
  ap.add_argument("--raw-prompt", action="store_true", help="Skip chat template wrapping")
  ap.add_argument("--max-tokens", type=int, default=128)
  ap.add_argument("--max-context", type=int, default=4096)
  ap.add_argument("--temperature", type=float, default=0.0)
  ap.add_argument("--vram-device", type=str, default="AMD:0")
  ap.add_argument("--ram-device", type=str, default="AMD:1")
  ap.add_argument("--tier0-slots", type=int, default=1500, help="Tier-0 AMD:0 VRAM expert slots (~2.38 MiB each)")
  ap.add_argument("--tier1-slots", type=int, default=4800, help="Tier-1 AMD:1 DDR5 expert slots (~2.38 MiB each)")
  ap.add_argument("--bounce-slots", type=int, default=128, help="Tier-2 NVMe async bounce slots")
  ap.add_argument("--io-threads", type=int, default=12)
  ap.add_argument("--hot-profile", type=str, default=None, help="Optional JSON hot expert profile to preload")
  ap.add_argument("--save-hot-profile", type=str, default=None, help="Save observed Zipf hot profile JSON")
  ap.add_argument("--preload-sequential", action="store_true", help="Preload first N experts sequentially if no hot-profile")
  ap.add_argument("--no-hip-kernels", action="store_true", help="Disable custom HIP kernels (use pure TinyGrad)")
  ap.add_argument("--profile", action="store_true", help="Print per-phase steady-state ms/step breakdown")
  args = ap.parse_args()

  model_dir = Path(args.model_dir).expanduser().resolve()
  experts_bin = Path(args.experts_bin).expanduser().resolve() if args.experts_bin else (model_dir / "experts.bin")
  assert experts_bin.is_file(), f"Missing packed experts.bin at {experts_bin} — run pack_experts.py first!"

  tok = TekkenV6Tokenizer.from_dir(model_dir)
  if args.raw_prompt:
    prompt_ids = tok.encode(args.prompt, add_bos=True)
  else:
    prompt_ids = tok.encode_chat([{"role": "user", "content": args.prompt}])

  expert_cache = TinyGradThreeTierExpertCache(
    experts_bin,
    tier0_capacity=args.tier0_slots,
    tier1_capacity=args.tier1_slots,
    bounce_capacity=args.bounce_slots,
    vram_device=args.vram_device,
    ram_device=args.ram_device,
    n_io_threads=args.io_threads,
  )

  # Preload Tier-0 & Tier-1 experts
  if args.hot_profile and Path(args.hot_profile).is_file():
    hot_keys = expert_cache.load_hot_profile(args.hot_profile)
    expert_cache.preload_experts(
      tier0_keys=hot_keys[: args.tier0_slots],
      tier1_keys=hot_keys[args.tier0_slots : args.tier0_slots + args.tier1_slots],
    )
  elif args.preload_sequential:
    all_keys = [(ml, eid) for eid in range(512) for ml in range(28)]
    expert_cache.preload_experts(
      tier0_keys=all_keys[: args.tier0_slots],
      tier1_keys=all_keys[args.tier0_slots : args.tier0_slots + args.tier1_slots],
    )

  model, _ = load_nemochonk_exl3_model(
    model_dir,
    expert_cache,
    vram_device=args.vram_device,
    ram_device=args.ram_device,
    use_hip_kernels=(not args.no_hip_kernels),
  )
  model.profile_phases = bool(args.profile)
  if args.profile:
    model.reset_phase_profile()
  cache = NemoChonkCache(model.config, max_context=args.max_context, device=model.vram_device)

  drafter: NemoChonkDFlash2Head | None = None
  if args.drafter_dir and args.mode != "t1":
    drafter = NemoChonkDFlash2Head.from_dir(
      Path(args.drafter_dir).expanduser().resolve(),
      device=model.vram_device,
      weight_dtype=args.drafter_quant,
      codebooks_device="host",
    )

  engine = NemoChonkEngine(model, cache, tok, drafter=drafter)
  dyn_k = parse_dynamic_k(args.dynamic_k, max_k=15)

  stream, stats = engine.generate_stream(
    prompt_ids,
    max_tokens=args.max_tokens,
    mode=args.mode,
    temperature=args.temperature,
    dynamic_k=dyn_k,
    tree_size=args.tree_size,
    use_pld=args.pld,
  )

  dec = tok.stream_decoder()
  print("\n--- NemoChonk Output ---", flush=True)
  for tid in stream:
    piece = dec.push(tid)
    if piece:
      sys.stdout.write(piece)
      sys.stdout.flush()
  tail = dec.flush()
  if tail:
    sys.stdout.write(tail)
  print("\n------------------------", flush=True)

  gen_after_first = max(0, stats.generated_tokens - 1)
  dec_tps = gen_after_first / max(stats.decode_s, 1e-6)
  steady_tps = stats.steady_tokens / max(stats.steady_s, 1e-6) if stats.steady_steps > 0 else dec_tps
  pre_tps = stats.prompt_tokens / max(stats.prefill_s, 1e-6)
  ms = stats.moe_stats or {}
  print(
    f"[stats] prompt={stats.prompt_tokens} tok ({pre_tps:.1f} tok/s, {stats.prefill_s:.2f}s) | "
    f"gen={stats.generated_tokens} tok | decode={dec_tps:.2f} tok/s (steady={steady_tps:.2f} tok/s over {stats.steady_tokens} tok / {stats.steady_steps} steps) | "
    f"steps={stats.verify_steps}, mean_acc={stats.mean_accept:.2f}, pld_steps={stats.pld_steps} | "
    f"draft={stats.draft_s:.2f}s verify={stats.verify_s:.2f}s commit_v={stats.commit_verify_s:.2f}s commit_c={stats.commit_ctx_s:.2f}s",
    flush=True,
  )
  if stats.phase_ms:
    pm = stats.phase_ms
    tot_pm = sum(pm.values())
    parts = " | ".join(f"{k}={v:.1f}ms" for k, v in pm.items())
    print(f"[profile steady ms/step (sum={tot_pm:.1f}ms)] {parts}", flush=True)
  print(
    f"[cache] Tier0={ms.get('tier0_rate', 0.0)*100:.1f}% ({ms.get('tier0_hits', 0)}) | "
    f"Tier1={ms.get('tier1_rate', 0.0)*100:.1f}% ({ms.get('tier1_hits', 0)}) | "
    f"RAM+VRAM={ms.get('ram_plus_vram_rate', 0.0)*100:.1f}% | "
    f"NVMe_miss={ms.get('tier2_rate', 0.0)*100:.1f}% ({ms.get('tier2_misses', 0)}) | "
    f"exposed_nvme_wait={ms.get('nvme_wait_ms_total', 0.0):.1f} ms",
    flush=True,
  )

  if args.save_hot_profile:
    expert_cache.save_hot_profile(args.save_hot_profile)
    print(f"[cache] Saved Zipf hot profile to {args.save_hot_profile}", flush=True)

  expert_cache.close()


if __name__ == "__main__":
  main()
