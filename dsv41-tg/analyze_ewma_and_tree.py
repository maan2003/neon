#!/usr/bin/env python3
"""Test (1) 6-cls EWMA hl=2..8 + 2-timescale EWMA, (2) Tree vs Linear trunk NVMe cost, (3) Prefill+Decode total NVMe."""
from __future__ import annotations

from collections import Counter
import heapq

from analyze_routing_trace import (
  build_size_classes,
  load_experts_idx,
  parse_trace,
  partition_budget_weighted,
  sim_belady_unified_bytes,
  sim_class_cache,
)
from analyze_deep_nvme import sim_class_ewma, sim_ewma_lfu

TRACE = "/home/maan2003/.gemini/antigravity-cli/brain/32b42f47-6c79-4b80-83c6-04724f1bbf5c/scratch/tau_routing.csv"
IDX = "/home/maan2003/.gemini/antigravity-cli/brain/32b42f47-6c79-4b80-83c6-04724f1bbf5c/scratch/experts.idx"
BUDGET = 11090 * 1024 * 1024


def sim_class_2scale_ewma(
  events,
  blob_bytes,
  slot_sizes,
  class_counts,
  exp_class,
  budget_bytes: int,
  size_power: float = 3.0,
  hl_fast: float = 3.0,
  hl_slow: float = 32.0,
  w_slow: float = 0.25,
  admit_min_ratio: float = 1.0,  # admit if cand_score >= admit_min_ratio * victim_score
  prefill_policy: str = "top16",
  measure_phase: str = "D",
  epl: int = 384,
):
  """6-size-class 2-timescale EWMA (fast local burst + slow global Zipf!)."""
  caps = partition_budget_weighted(slot_sizes, class_counts, budget_bytes, 1, size_power)
  nc = len(slot_sizes)
  a_f = 2.0 ** (-1.0 / hl_fast)
  a_s = 2.0 ** (-1.0 / hl_slow)
  # Update scores lazily per key using step_idx so no O(15360) decay scan ever needed!
  n_exp = len(blob_bytes)
  s_fast = [0.0] * n_exp
  s_slow = [0.0] * n_exp
  last_upd = [0] * n_exp
  res = [set() for _ in range(nc)]
  # Store exact priority in a small list/heap? Since each class has <= 500 slots, let's use lazy heap with periodic rebuild or rescaling!
  # Better: exact multiplicative scale trick for fast & slow? No, 2 scales don't share one monotone order unless we decay resident on step or scan 24?
  # Wait: in Rust on real hardware, class size is only ~50..500 slots! Scanning or maintaining a min-heap per class with periodic rescore is ~2 us/layer!
  # Here in Python, let's decay `s_fast[k]` and `s_slow[k]` lazily and maintain exact score at current step!
  # Wait: for fast Python simulation across 370 steps (only 370 steps!), multiplying ALL 15360 floats once per step takes 0.5 ms * 370 = 0.18s!
  # Wait — even simpler: store resident in a set and find min(res[c]) ONLY on miss when full? No, 150k misses * 400 = 60M ops (~3s). Let's use a 2-heap or bucketed check?
  # Actually, let's test single-scale fast EWMA in `sim_class_ewma` (which uses exact heapq in O(log C)!) AND test 2-scale by updating heap entries on step boundary (370 * 1500 = 550k ops = 0.3s total!!).
  step_idx = 0
  prev_st = (-1, "")
  heaps: list[list[tuple[float, int, int]]] = [[] for _ in range(nc)]  # (score, last_upd, k)
  ver = [0] * n_exp

  def cur_score(k: int) -> float:
    dt = step_idx - last_upd[k]
    if dt > 0:
      s_fast[k] *= (a_f ** dt)
      s_slow[k] *= (a_s ** dt)
      last_upd[k] = step_idx
    return s_fast[k] + w_slow * s_slow[k]

  def rebuild_heaps() -> None:
    for c in range(nc):
      h = []
      for rk in res[c]:
        sc = cur_score(rk)
        ver[rk] += 1
        h.append((sc, last_upd[rk], rk, ver[rk]))
      heapq.heapify(h)
      heaps[c] = h

  m_reqs = m_hits = m_tot_b = m_nvme_b = 0
  for ph, st, l, nt, raw, uniq in events:
    if (st, ph) != prev_st:
      prev_st = (st, ph)
      step_idx += 1
      # Exact heap refresh once per step (only ~1500 resident items!)
      rebuild_heaps()
    is_m = (measure_phase == "ALL" or ph == measure_phase)
    base = l * epl
    pf_allow = None
    if ph == "P":
      if prefill_policy == "none":
        pf_allow = set()
      elif prefill_policy.startswith("top"):
        pf_allow = set(e for e, _ in Counter(raw).most_common(int(prefill_policy[3:])))
    for eid in uniq:
      k = base + eid
      b = blob_bytes[k]
      c = exp_class[k]
      if is_m:
        m_reqs += 1
        m_tot_b += b
      sc_before = cur_score(k)
      if ph == "D" or (pf_allow is None or eid in pf_allow):
        s_fast[k] += 1.0
        s_slow[k] += 1.0
      sc_now = s_fast[k] + w_slow * s_slow[k]
      if k in res[c]:
        if is_m:
          m_hits += 1
        ver[k] += 1
        heapq.heappush(heaps[c], (sc_now, step_idx, k, ver[k]))
      else:
        if is_m:
          m_nvme_b += b
        if pf_allow is not None and eid not in pf_allow:
          continue
        if len(res[c]) < caps[c]:
          res[c].add(k)
          ver[k] += 1
          heapq.heappush(heaps[c], (sc_now, step_idx, k, ver[k]))
        else:
          vk = None
          vsc = 0.0
          while heaps[c]:
            cand_sc, _, cand_k, vv = heapq.heappop(heaps[c])
            if cand_k in res[c] and ver[cand_k] == vv:
              vk = cand_k
              vsc = cand_sc
              break
          if vk is not None and sc_now >= admit_min_ratio * vsc:
            res[c].remove(vk)
            res[c].add(k)
            ver[k] += 1
            heapq.heappush(heaps[c], (sc_now, step_idx, k, ver[k]))
          elif vk is not None:
            ver[vk] += 1
            heapq.heappush(heaps[c], (vsc, last_upd[vk], vk, ver[vk]))
  return 100.0 * m_hits / max(m_reqs, 1), 100.0 * (m_tot_b - m_nvme_b) / max(m_tot_b, 1), m_nvme_b / (1024 ** 3)


def main():
  blob_bytes, _ = load_experts_idx(IDX)
  slot_sizes, class_counts, exp_class = build_size_classes(blob_bytes, 6)
  events = parse_trace(TRACE)
  d_only = [e for e in events if e[0] == "D"]

  print("=== 1. 6-CLS FAST EWMA & 2-TIMESCALE EWMA ON DECODE (10.83 GiB) ===")
  for name, res in [
    ("6-cls EWMA sp=3.0 hl=2", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.0, 2.0)),
    ("6-cls EWMA sp=3.0 hl=3", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.0, 3.0)),
    ("6-cls EWMA sp=3.0 hl=4", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.0, 4.0)),
    ("6-cls EWMA sp=3.0 hl=5", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.0, 5.0)),
    ("6-cls EWMA sp=3.0 hl=6", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.0, 6.0)),
    ("6-cls EWMA sp=3.5 hl=4", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.5, 4.0)),
    ("6-cls EWMA sp=4.0 hl=4", sim_class_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 4.0, 4.0)),
    ("6-cls 2-scale (3/32 w=0.25) sp=3.0", sim_class_2scale_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.0, 3.0, 32.0, 0.25)),
    ("6-cls 2-scale (3/32 w=0.15) sp=3.5", sim_class_2scale_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.5, 3.0, 32.0, 0.15)),
    ("6-cls 2-scale (4/64 w=0.20) sp=3.5", sim_class_2scale_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.5, 4.0, 64.0, 0.20)),
    ("6-cls 2-scale (3/32 w=0.25) ratio=1.2", sim_class_2scale_ewma(d_only, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.5, 3.0, 32.0, 0.25, admit_min_ratio=1.2)),
    ("6-cls 2-scale (P+D -> D, pf=top16)", sim_class_2scale_ewma(events, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.5, 3.0, 32.0, 0.20, prefill_policy="top16", measure_phase="D")),
    ("6-cls 2-scale (P+D -> D, pf=none)", sim_class_2scale_ewma(events, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.5, 3.0, 32.0, 0.20, prefill_policy="none", measure_phase="D")),
    ("6-cls 2-scale (P+D -> ALL, pf=top16)", sim_class_2scale_ewma(events, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.5, 3.0, 32.0, 0.20, prefill_policy="top16", measure_phase="ALL")),
  ]:
    print(f"  {name:38s}: req_hit={res[0]:5.2f}%  byte_hit={res[1]:5.2f}%  NVMe={res[2]:6.2f} GiB")

  print("\n=== 2. TREE-STRIPPED (LINEAR TRUNK MAX n_tok=6) COUNTERFACTUAL!! ===")
  # Slice every decode event with n_tok > 6 down to its first K tokens (trunk only!)
  for cap_nt in (4, 5, 6, 8, 16):
    sliced = []
    tot_raw_bytes = 0
    for ph, st, l, nt, raw, uniq in d_only:
      use_nt = min(nt, cap_nt)
      sub_raw = raw[: use_nt * 6]
      sub_uniq = list(dict.fromkeys(sub_raw))
      for eid in sub_uniq:
        tot_raw_bytes += blob_bytes[l * 384 + eid]
      sliced.append((ph, st, l, use_nt, sub_raw, sub_uniq))
    opt = sim_belady_unified_bytes(sliced, BUDGET, blob_bytes, measure_phase="D")
    ewma_u = sim_ewma_lfu(sliced, blob_bytes, BUDGET, half_life_steps=4.0)[:3]
    ewma_6 = sim_class_ewma(sliced, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.5, 4.0)
    old_lru = sim_class_cache(sliced, blob_bytes, slot_sizes, class_counts, exp_class, BUDGET, 3.0, 1, 0)
    print(
      f"  max_n_tok={cap_nt:2d} (raw={tot_raw_bytes/(1024**3):6.1f} GiB): "
      f"oldLRU={old_lru[1]:5.1f}% ({old_lru[2]:6.1f}G) | "
      f"6cls-EWMA4={ewma_6[1]:5.1f}% ({ewma_6[2]:6.1f}G) | "
      f"Unif-EWMA4={ewma_u[1]:5.1f}% ({ewma_u[2]:6.1f}G) | "
      f"OPT={opt[1]:5.1f}% ({opt[2]:6.1f}G)"
    )


if __name__ == "__main__":
  main()
