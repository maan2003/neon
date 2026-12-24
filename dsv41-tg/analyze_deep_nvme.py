#!/usr/bin/env python3
"""Deep causal policy exploration + per-n_tok NVMe cost + Belady OPT decomposition on tau_routing.csv."""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
import heapq
import math
import sys

from analyze_routing_trace import (
  build_size_classes,
  load_experts_idx,
  parse_trace,
  partition_budget_weighted,
  sim_belady_unified_bytes,
)

TRACE = "/home/maan2003/.gemini/antigravity-cli/brain/32b42f47-6c79-4b80-83c6-04724f1bbf5c/scratch/tau_routing.csv"
IDX = "/home/maan2003/.gemini/antigravity-cli/brain/32b42f47-6c79-4b80-83c6-04724f1bbf5c/scratch/experts.idx"
BUDGET = 11090 * 1024 * 1024


def sim_ewma_lfu(
  events,
  blob_bytes,
  budget_bytes: int,
  half_life_steps: float = 8.0,
  admit_mode: str = "always_if_better",  # "always_if_better", "min2", "ghost_or_better"
  size_exp: float = 0.0,  # priority = score * (b_mb ** size_exp); 0.0 = benefit/byte!
  layer_guard: bool = False,
  use_token_count: bool = False,  # weight by raw token occurrences in batch instead of 1!
  epl: int = 384,
):
  """Unified byte-budget cache using fast-decaying EWMA frequency (tracks local 4-16 step bursts!)."""
  alpha = 2.0 ** (-1.0 / half_life_steps) if half_life_steps > 0 else 1.0
  inv_alpha = 1.0 / alpha if alpha > 0 else 1.0
  scale = 1.0
  scores = [0.0] * len(blob_bytes)
  last_st_seen = [-1000] * len(blob_bytes)
  seen_cnt = [0] * len(blob_bytes)
  resident: set[int] = set()
  used = 0
  ver = [0] * len(blob_bytes)
  heap: list[tuple[float, int, int, int]] = []  # (prio, last_st, k, ver)

  def prio(k: int) -> float:
    b_mb = blob_bytes[k] / 1_048_576.0
    if size_exp == 0.0:
      return scores[k]
    return scores[k] * (b_mb ** size_exp)

  def pop_min_valid(cur_layer: int) -> int | None:
    skipped = []
    out = None
    while heap:
      p, ls, vk, vv = heapq.heappop(heap)
      if vk not in resident or ver[vk] != vv:
        continue
      if layer_guard:
        vl = vk // epl
        dist = (vl - cur_layer) % 40
        # Avoid evicting an expert from a layer about to run in the next 1..15 layers if recently used
        if 1 <= dist <= 15 and len(skipped) < 32:
          skipped.append((p, ls, vk, vv))
          continue
      out = vk
      break
    for item in skipped:
      heapq.heappush(heap, item)
    if out is None and heap:
      while heap:
        p, ls, vk, vv = heapq.heappop(heap)
        if vk in resident and ver[vk] == vv:
          out = vk
          break
    return out

  m_reqs = 0
  m_hits = 0
  m_tot_b = 0
  m_nvme_b = 0
  per_ntok_reqs = Counter()
  per_ntok_hits = Counter()
  per_ntok_nvme = Counter()
  per_ntok_totb = Counter()

  step_idx = 0
  prev_st = -1
  for ph, st, l, nt, raw, uniq in events:
    if ph != "D":
      continue
    if st != prev_st:
      prev_st = st
      step_idx += 1
      scale *= inv_alpha
      if scale > 1e100:
        inv = 1.0 / scale
        for i in range(len(scores)):
          scores[i] *= inv
        scale = 1.0
        heap = []
        for rk in resident:
          ver[rk] += 1
          heapq.heappush(heap, (prio(rk), last_st_seen[rk], rk, ver[rk]))
    base = l * epl
    tok_mult = Counter(raw) if use_token_count else None
    for eid in uniq:
      k = base + eid
      b = blob_bytes[k]
      m_reqs += 1
      m_tot_b += b
      per_ntok_reqs[nt] += 1
      per_ntok_totb[nt] += b
      inc = (tok_mult[eid] if tok_mult else 1.0) * scale
      scores[k] += inc
      last_st_seen[k] = step_idx
      seen_cnt[k] += 1
      if k in resident:
        m_hits += 1
        per_ntok_hits[nt] += 1
        ver[k] += 1
        heapq.heappush(heap, (prio(k), step_idx, k, ver[k]))
      else:
        m_nvme_b += b
        per_ntok_nvme[nt] += b
        if admit_mode == "min2" and seen_cnt[k] < 2 and used + b > budget_bytes:
          continue
        if used + b <= budget_bytes:
          resident.add(k)
          used += b
          ver[k] += 1
          heapq.heappush(heap, (prio(k), step_idx, k, ver[k]))
        else:
          victims = []
          freed = 0
          while used - freed + b > budget_bytes:
            vk = pop_min_valid(l)
            if vk is None:
              break
            victims.append(vk)
            freed += blob_bytes[vk]
          cand_val = scores[k] * b if size_exp == 0.0 else prio(k) * b
          vic_val = sum((scores[v] * blob_bytes[v] if size_exp == 0.0 else prio(v) * blob_bytes[v]) for v in victims)
          if used - freed + b <= budget_bytes and cand_val >= vic_val:
            for v in victims:
              resident.remove(v)
              used -= blob_bytes[v]
            resident.add(k)
            used += b
            ver[k] += 1
            heapq.heappush(heap, (prio(k), step_idx, k, ver[k]))
          else:
            for v in victims:
              ver[v] += 1
              heapq.heappush(heap, (prio(v), last_st_seen[v], v, ver[v]))
  req_h = 100.0 * m_hits / max(m_reqs, 1)
  byte_h = 100.0 * (m_tot_b - m_nvme_b) / max(m_tot_b, 1)
  return req_h, byte_h, m_nvme_b / (1024 ** 3), (per_ntok_reqs, per_ntok_hits, per_ntok_totb, per_ntok_nvme)


def sim_class_ewma(
  events,
  blob_bytes,
  slot_sizes,
  class_counts,
  exp_class,
  budget_bytes: int,
  size_power: float = 3.0,
  half_life_steps: float = 16.0,
  epl: int = 384,
):
  """6-size-class cache using fast-decaying EWMA frequency eviction (ZERO fragmentation, O(log C) per miss!)."""
  caps = partition_budget_weighted(slot_sizes, class_counts, budget_bytes, 1, size_power)
  nc = len(slot_sizes)
  alpha = 2.0 ** (-1.0 / half_life_steps) if half_life_steps > 0 else 1.0
  inv_alpha = 1.0 / alpha
  scale = 1.0
  scores = [0.0] * len(blob_bytes)
  last_st_seen = [-1000] * len(blob_bytes)
  res = [set() for _ in range(nc)]
  heaps: list[list[tuple[float, int, int, int]]] = [[] for _ in range(nc)]
  ver = [0] * len(blob_bytes)

  m_reqs = 0
  m_hits = 0
  m_tot_b = 0
  m_nvme_b = 0
  step_idx = 0
  prev_st = -1
  for ph, st, l, nt, raw, uniq in events:
    if ph != "D":
      continue
    if st != prev_st:
      prev_st = st
      step_idx += 1
      scale *= inv_alpha
      if scale > 1e100:
        inv = 1.0 / scale
        for i in range(len(scores)):
          scores[i] *= inv
        scale = 1.0
        for c in range(nc):
          heaps[c] = []
          for rk in res[c]:
            ver[rk] += 1
            heapq.heappush(heaps[c], (scores[rk], last_st_seen[rk], rk, ver[rk]))
    base = l * epl
    for eid in uniq:
      k = base + eid
      b = blob_bytes[k]
      c = exp_class[k]
      m_reqs += 1
      m_tot_b += b
      scores[k] += scale
      last_st_seen[k] = step_idx
      if k in res[c]:
        m_hits += 1
        ver[k] += 1
        heapq.heappush(heaps[c], (scores[k], step_idx, k, ver[k]))
      else:
        m_nvme_b += b
        if len(res[c]) < caps[c]:
          res[c].add(k)
          ver[k] += 1
          heapq.heappush(heaps[c], (scores[k], step_idx, k, ver[k]))
        else:
          # Pop min valid in class c
          vk = None
          while heaps[c]:
            sc, ls, cand_v, vv = heapq.heappop(heaps[c])
            if cand_v in res[c] and ver[cand_v] == vv:
              vk = cand_v
              break
          if vk is not None and scores[k] >= scores[vk]:
            res[c].remove(vk)
            res[c].add(k)
            ver[k] += 1
            heapq.heappush(heaps[c], (scores[k], step_idx, k, ver[k]))
          elif vk is not None:
            ver[vk] += 1
            heapq.heappush(heaps[c], (scores[vk], last_st_seen[vk], vk, ver[vk]))
  return 100.0 * m_hits / max(m_reqs, 1), 100.0 * (m_tot_b - m_nvme_b) / max(m_tot_b, 1), m_nvme_b / (1024 ** 3)


def sim_per_layer_fixed_ewma(events, blob_bytes, budget_bytes: int, half_life_steps: float = 16.0, epl: int = 384):
  """Check if per-layer isolated budgets beat global byte-pool."""
  per_l_budget = budget_bytes // 40
  # Run independent EWMA per layer
  tot_reqs = tot_hits = tot_b = nvme_b = 0
  by_l = [[] for _ in range(40)]
  for ev in events:
    if ev[0] == "D":
      by_l[ev[2]].append(ev)
  for l in range(40):
    rh, bh, gb, (pr, ph, ptb, pnv) = sim_ewma_lfu(by_l[l], blob_bytes, per_l_budget, half_life_steps=half_life_steps, epl=epl)
    tot_reqs += sum(pr.values())
    tot_hits += sum(ph.values())
    tot_b += sum(ptb.values())
    nvme_b += sum(pnv.values())
  return 100.0 * tot_hits / max(tot_reqs, 1), 100.0 * (tot_b - nvme_b) / max(tot_b, 1), nvme_b / (1024 ** 3)


def sim_window_belady_ceiling(events, blob_bytes, budget_bytes: int, lookahead_steps: int, epl: int = 384):
  """How much of Belady OPT's 71.62% comes from knowing the next 1, 2, 4, 8, 16 steps vs infinite future?"""
  # Map step_id -> ordinal step
  d_ev = [e for e in events if e[0] == "D"]
  step_ids = sorted(set(e[1] for e in d_ev))
  st_ord = {s: i for i, s in enumerate(step_ids)}
  seq = []
  for _ph, st, l, _nt, _raw, uniq in d_ev:
    so = st_ord[st]
    base = l * epl
    for e in uniq:
      seq.append((so, base + e))
  n = len(seq)
  next_dist = [999999] * n
  last_p: dict[int, tuple[int, int]] = {}
  for i in range(n - 1, -1, -1):
    so, k = seq[i]
    if k in last_p:
      nso, ni = last_p[k]
      if nso - so <= lookahead_steps:
        next_dist[i] = ni
    last_p[k] = (so, i)

  # Evict farthest (or unknown = 999999, broken by LRU!)
  resident: set[int] = set()
  used = 0
  heap: list[tuple[int, int, int]] = []  # (-next_dist, last_i, k) -> wait: for unknown, evict oldest!
  latest: dict[int, tuple[int, int]] = {}
  m_reqs = m_hits = m_tot_b = m_nvme_b = 0
  for i, (so, k) in enumerate(seq):
    nd = next_dist[i]
    b = blob_bytes[k]
    m_reqs += 1
    m_tot_b += b
    if k in resident:
      m_hits += 1
      latest[k] = (nd, i)
      heapq.heappush(heap, (-nd, i, k))
    else:
      m_nvme_b += b
      if nd < 999999 or used + b <= budget_bytes:
        while used + b > budget_bytes and heap:
          nnd, li, vk = heapq.heappop(heap)
          if vk in resident and latest.get(vk) == (-nnd, li):
            if -nnd <= nd:
              heapq.heappush(heap, (nnd, li, vk))
              break
            resident.remove(vk)
            del latest[vk]
            used -= blob_bytes[vk]
        if used + b <= budget_bytes:
          resident.add(k)
          used += b
          latest[k] = (nd, i)
          heapq.heappush(heap, (-nd, i, k))
  return 100.0 * m_hits / max(m_reqs, 1), 100.0 * (m_tot_b - m_nvme_b) / max(m_tot_b, 1), m_nvme_b / (1024 ** 3)


def main():
  blob_bytes, _ = load_experts_idx(IDX)
  slot_sizes, class_counts, exp_class = build_size_classes(blob_bytes, 6)
  events = parse_trace(TRACE)
  d_only = [e for e in events if e[0] == "D"]

  print("=== 1. FAST-DECAYING EWMA-LFU HALF-LIFE SWEEP (Unified 10.83 GiB Bytes) ===")
  best_info = None
  for hl in (2, 4, 8, 12, 16, 24, 32, 48, 64, 128, 256):
    rh, bh, gb, info = sim_ewma_lfu(d_only, blob_bytes, BUDGET, half_life_steps=hl)
    print(f"  Unified EWMA hl={hl:3d} steps         : req_hit={rh:5.2f}%  byte_hit={bh:5.2f}%  NVMe={gb:6.2f} GiB")
    if hl == 16:
      best_info = info

  print("\n=== 2. EWMA VARIANTS (hl=16: token-count weighting, size_exp, layer_guard, per-layer) ===")
  for name, res in [
    ("Unified EWMA hl=16 tok_cnt=True", sim_ewma_lfu(d_only, blob_bytes, BUDGET, half_life_steps=16, use_token_count=True)[:3]),
    ("Unified EWMA hl=16 size_exp=+0.5", sim_ewma_lfu(d_only, blob_bytes, BUDGET, half_life_steps=16, size_exp=0.5)[:3]),
    ("Unified EWMA hl=16 size_exp=-0.5", sim_ewma_lfu(d_only, blob_bytes, BUDGET, half_life_steps=16, size_exp=-0.5)[:3]),
    ("Unified EWMA hl=16 layer_guard", sim_ewma_lfu(d_only, blob_bytes, BUDGET, half_life_steps=16, layer_guard=True)[:3]),
    ("Unified EWMA hl=16 min2", sim_ewma_lfu(d_only, blob_bytes, BUDGET, half_life_steps=16, admit_mode="min2")[:3]),
    ("Per-Layer Fixed Budget EWMA hl=16", sim_per_layer_fixed_ewma(d_only, blob_bytes, BUDGET, half_life_steps=16)),
    ("6-cls EWMA sp=3.0 hl=8", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, size_power=3.0, half_life_steps=8)),
    ("6-cls EWMA sp=3.0 hl=16", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, size_power=3.0, half_life_steps=16)),
    ("6-cls EWMA sp=3.0 hl=32", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, size_power=3.0, half_life_steps=32)),
    ("6-cls EWMA sp=3.5 hl=16", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, size_power=3.5, half_life_steps=16)),
    ("6-cls EWMA sp=4.0 hl=16", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, size_power=4.0, half_life_steps=16)),
  ]:
    print(f"  {name:35s}: req_hit={res[0]:5.2f}%  byte_hit={res[1]:5.2f}%  NVMe={res[2]:6.2f} GiB")

  print("\n=== 3. PER-n_tok NVMe BREAKDOWN (Unified EWMA hl=16 — Tree vs Linear Verify!!) ===")
  pr, ph, ptb, pnv = best_info
  tot_nvme = sum(pnv.values())
  for nt in sorted(pr):
    n_steps = sum(1 for e in d_only if e[3] == nt) // 40
    gb = pnv[nt] / (1024 ** 3)
    bh = 100.0 * (ptb[nt] - pnv[nt]) / max(ptb[nt], 1)
    mb_per_step = pnv[nt] / max(n_steps, 1) / 1_048_576.0
    print(
      f"  n_tok={nt:2d} ({n_steps:3d} steps): byte_hit={bh:5.2f}%  NVMe={gb:6.2f} GiB ({100*pnv[nt]/max(tot_nvme,1):4.1f}% of total)  "
      f"= {mb_per_step:6.0f} MiB/step ({mb_per_step/3.2:5.0f} ms/step @ 3.2 GB/s)"
    )

  print("\n=== 4. BELADY OPT HORIZON DECOMPOSITION (how far into the future does OPT need to see?) ===")
  for la in (1, 2, 4, 8, 16, 32, 64, 999):
    rh, bh, gb = sim_window_belady_ceiling(d_only, blob_bytes, BUDGET, lookahead_steps=la)
    print(f"  Belady lookahead={la:3d} steps          : req_hit={rh:5.2f}%  byte_hit={bh:5.2f}%  NVMe={gb:6.2f} GiB")


if __name__ == "__main__":
  main()
