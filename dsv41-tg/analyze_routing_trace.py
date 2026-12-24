#!/usr/bin/env python3
"""Deep offline NVMe & routing physics analyzer for DeepSeek-V4.1-Flash (`tau_routing.csv` + `experts.idx`)."""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict, deque
import heapq
import math
import struct
import sys


def load_experts_idx(idx_path: str | None, n_layers: int = 40, epl: int = 384) -> tuple[list[int], list[tuple[int, int, int]]]:
  """Load exact `blob_bytes` and `(k2_w1, k2_w3, k2_w2)` from `experts.idx` (`DSV41EXP`)."""
  default_sz = 6 * 1024 * 1024
  if not idx_path:
    return [default_sz] * (n_layers * epl), [(3, 3, 3)] * (n_layers * epl)
  with open(idx_path, "rb") as f:
    hdr = f.read(64)
    vals = struct.unpack_from("<8s12IQ", hdr, 0)
    magic = vals[0]
    nl, ne = vals[3], vals[4]
    assert magic == b"DSV41EXP", f"bad idx magic {magic!r}"
    out_sz = [default_sz] * (nl * ne)
    out_k2 = [(3, 3, 3)] * (nl * ne)
    for k in range(nl * ne):
      ent = f.read(64)
      if len(ent) < 64:
        break
      blob_bytes = struct.unpack_from("<I", ent, 8)[0]
      k2_w1, k2_w3, k2_w2 = struct.unpack_from("<3B", ent, 52)
      out_sz[k] = blob_bytes
      out_k2[k] = (k2_w1, k2_w3, k2_w2)
    return out_sz, out_k2


def build_size_classes(blob_bytes: list[int], max_classes: int = 6) -> tuple[list[int], list[int], list[int]]:
  """Exact replica of `SizeClassPlan::from_index` in `experts_idx.rs`."""
  hist = Counter(blob_bytes)
  sizes = sorted(hist.keys())
  counts = [hist[s] for s in sizes]
  d = len(sizes)
  k = min(max_classes, d)
  pref_cnt = [0] * (d + 1)
  pref_bytes = [0] * (d + 1)
  for i in range(d):
    pref_cnt[i + 1] = pref_cnt[i] + counts[i]
    pref_bytes[i + 1] = pref_bytes[i] + counts[i] * sizes[i]

  def range_waste(l: int, r: int) -> int:
    cnt = pref_cnt[r] - pref_cnt[l]
    actual = pref_bytes[r] - pref_bytes[l]
    return cnt * sizes[r - 1] - actual

  INF = 1 << 60
  dp = [[INF] * (d + 1) for _ in range(k + 1)]
  split = [[0] * (d + 1) for _ in range(k + 1)]
  dp[0][0] = 0
  for c in range(1, k + 1):
    for r in range(c, d + 1):
      best = INF
      best_l = c - 1
      for l in range(c - 1, r):
        cand = dp[c - 1][l] + range_waste(l, r)
        if cand < best:
          best = cand
          best_l = l
      dp[c][r] = best
      split[c][r] = best_l

  slot_sizes = [0] * k
  r = d
  for c in range(k, 0, -1):
    slot_sizes[c - 1] = sizes[r - 1]
    r = split[c][r]

  exp_class = [0] * len(blob_bytes)
  class_counts = [0] * k
  for i, b in enumerate(blob_bytes):
    for cid, sb in enumerate(slot_sizes):
      if b <= sb:
        exp_class[i] = cid
        class_counts[cid] += 1
        break
  return slot_sizes, class_counts, exp_class


def partition_budget_weighted(
  slot_sizes: list[int],
  class_counts: list[int],
  total_bytes: int,
  min_slots: int,
  size_power: float,
) -> list[int]:
  """Exact replica of `SizeClassPlan::partition_byte_budget_weighted`."""
  nc = len(slot_sizes)
  counts = [0] * nc
  used = 0
  if min_slots > 0:
    for c in range(nc):
      need = min_slots * slot_sizes[c]
      if used + need <= total_bytes:
        counts[c] = min_slots
        used += need
  rem = total_bytes - used
  p = size_power if size_power > 0 else 0.0
  weights = [
    class_counts[c] * ((slot_sizes[c] / 1_048_576.0) ** p) if class_counts[c] > 0 else 0.0
    for c in range(nc)
  ]
  tot_w = sum(weights)
  if tot_w > 0 and rem > 0:
    for c in range(nc):
      share = rem * (weights[c] / tot_w)
      add = int(math.floor(share / slot_sizes[c]))
      counts[c] += add
      used += add * slot_sizes[c]
  while True:
    left = total_bytes - used
    best_c = None
    best_ratio = float("inf")
    for c in range(nc):
      if slot_sizes[c] <= left and weights[c] > 0:
        ratio = (counts[c] * slot_sizes[c]) / weights[c]
        if ratio < best_ratio:
          best_ratio = ratio
          best_c = c
    if best_c is None:
      break
    counts[best_c] += 1
    used += slot_sizes[best_c]
  return counts


def parse_trace(path: str) -> list[tuple[str, int, int, int, list[int], list[int]]]:
  """Return list of `(phase, step_id, layer_id, n_tok, raw_eids, unique_eids)`."""
  events: list[tuple[str, int, int, int, list[int], list[int]]] = []
  with open(path, "r") as f:
    for line in f:
      s = line.strip()
      if not s or s.startswith("#"):
        continue
      parts = s.split(",")
      if len(parts) < 5:
        continue
      if parts[0] in ("D", "P"):
        phase = parts[0]
        step = int(parts[1])
        layer = int(parts[2])
        n_tok = int(parts[3])
        raw = [int(x) for x in parts[4:] if x and int(x) < 100000]
      else:
        phase = "D"
        step = int(parts[0])
        layer = int(parts[1])
        n_tok = int(parts[2])
        raw = [int(x) for x in parts[3:] if x and int(x) < 100000]
      uniq = list(dict.fromkeys(raw))
      events.append((phase, step, layer, n_tok, raw, uniq))
  return events


def analyze_basics_and_size_correlation(
  events: list[tuple[str, int, int, int, list[int], list[int]]],
  blob_bytes: list[int],
  slot_sizes: list[int],
  class_counts: list[int],
  exp_class: list[int],
  budget_bytes: int,
  n_layers: int = 40,
  epl: int = 384,
) -> None:
  p_ev = [e for e in events if e[0] == "P"]
  d_ev = [e for e in events if e[0] == "D"]
  p_steps = sorted(set(e[1] for e in p_ev))
  d_steps = sorted(set(e[1] for e in d_ev))
  print(f"=== TRACE OVERVIEW ===")
  print(f"  Total events: {len(events)} (P={len(p_ev)} across {len(p_steps)} steps, D={len(d_ev)} across {len(d_steps)} steps)")
  d_ntoks = Counter(e[3] for e in d_ev)
  print(f"  Decode n_tok distribution (layer-events): {dict(sorted(d_ntoks.items()))}")
  d_k_per_tok = set(len(e[4]) // max(e[3], 1) for e in d_ev if e[3] > 0)
  print(f"  Top-K per token in trace: {sorted(d_k_per_tok)}")

  d_uniq_tot = sum(len(e[5]) for e in d_ev)
  d_raw_bytes = sum(blob_bytes[e[2] * epl + eid] for e in d_ev for eid in e[5])
  p_uniq_tot = sum(len(e[5]) for e in p_ev)
  p_raw_bytes = sum(blob_bytes[e[2] * epl + eid] for e in p_ev for eid in e[5])
  print(f"  Zero-cache Decode volume : {d_uniq_tot:,} unique exp-layer reads = {d_raw_bytes/(1024**3):.2f} GiB (avg {d_uniq_tot/max(len(d_ev),1):.2f} uniq exp/layer-step, avg {d_raw_bytes/max(d_uniq_tot,1)/1048576:.2f} MiB/exp)")
  print(f"  Zero-cache Prefill volume: {p_uniq_tot:,} unique exp-layer reads = {p_raw_bytes/(1024**3):.2f} GiB (avg {p_uniq_tot/max(len(p_ev),1):.2f} uniq exp/layer-step)")

  # Size class demand vs index count
  nc = len(slot_sizes)
  d_cls_reqs = [0] * nc
  d_cls_bytes = [0] * nc
  d_cls_uniq = [set() for _ in range(nc)]
  for _ph, _st, l, _nt, _raw, uniq in d_ev:
    base = l * epl
    for eid in uniq:
      k = base + eid
      c = exp_class[k]
      d_cls_reqs[c] += 1
      d_cls_bytes[c] += blob_bytes[k]
      d_cls_uniq[c].add(k)

  print(f"\n=== SIZE CLASS PHYSICS (6 DP classes, total experts={len(blob_bytes)}, avg blob={sum(blob_bytes)/len(blob_bytes)/1048576:.2f} MiB) ===")
  sp3 = partition_budget_weighted(slot_sizes, class_counts, budget_bytes, 1, 3.0)
  sp15 = partition_budget_weighted(slot_sizes, class_counts, budget_bytes, 1, 1.5)
  sp10 = partition_budget_weighted(slot_sizes, class_counts, budget_bytes, 1, 1.0)
  print(f"  {'Cls':>3} {'SlotMiB':>7} {'IdxCnt':>6} {'Idx%':>5} {'D_Uniq':>6} {'D_Req%':>6} {'D_Byte%':>7} {'Req/Exp':>7} | {'sp=1.0':>6} {'sp=1.5':>6} {'sp=3.0':>6}")
  for c in range(nc):
    rpe = d_cls_reqs[c] / max(class_counts[c], 1)
    print(
      f"  {c:3d} {slot_sizes[c]/1048576:7.2f} {class_counts[c]:6d} {100*class_counts[c]/len(blob_bytes):5.1f} "
      f"{len(d_cls_uniq[c]):6d} {100*d_cls_reqs[c]/max(d_uniq_tot,1):6.1f} {100*d_cls_bytes[c]/max(d_raw_bytes,1):7.1f} "
      f"{rpe:7.1f} | {sp10[c]:6d} {sp15[c]:6d} {sp3[c]:6d}"
    )
  print(f"  Total slots in {budget_bytes/(1024**3):.2f} GiB: sp=1.0 -> {sum(sp10)}, sp=1.5 -> {sum(sp15)}, sp=3.0 -> {sum(sp3)}")

  # Per-layer Zipf & working-set analysis on DECODE
  per_layer = [Counter() for _ in range(n_layers)]
  for _ph, _st, l, _nt, _raw, uniq in d_ev:
    for eid in uniq:
      per_layer[l][eid] += 1

  print(f"\n=== PER-LAYER DECODE CONCENTRATION (40 layers) ===")
  print(f"  {'L':>2} {'Uniq':>4} {'Top16%':>6} {'Top32%':>6} {'Top48%':>6} {'Top64%':>6} {'Top96%':>6} {'MeanMiB_D':>9}")
  layer_stats = []
  for l in range(n_layers):
    c = per_layer[l]
    s = sum(c.values())
    ranked = [cnt for _, cnt in c.most_common()]
    cov = [100.0 * sum(ranked[:k]) / max(s, 1) for k in (16, 32, 48, 64, 96)]
    mean_b = sum(cnt * blob_bytes[l * epl + e] for e, cnt in c.items()) / max(s, 1) / 1048576.0
    layer_stats.append((l, len(c), cov, mean_b))
    if l < 10 or l >= 32 or l % 5 == 0:
      print(f"  {l:2d} {len(c):4d} {cov[0]:6.1f} {cov[1]:6.1f} {cov[2]:6.1f} {cov[3]:6.1f} {cov[4]:6.1f} {mean_b:9.2f}")
  print(f"  --- Summary across all 40 layers ---")
  for idx, k in enumerate((16, 32, 48, 64, 96)):
    vals = [x[2][idx] for x in layer_stats]
    print(f"  Top-{k:2d}/layer ({k*n_layers:4d} slots): mean={sum(vals)/len(vals):5.1f}%  min={min(vals):5.1f}% (L{min(range(n_layers), key=lambda i: layer_stats[i][2][idx])})  max={max(vals):5.1f}% (L{max(range(n_layers), key=lambda i: layer_stats[i][2][idx])})")

  # Global static byte-budget upper bound (greedy by hits_bytes / blob_bytes == hits!! Wait: let's check!)
  all_items = []
  for l in range(n_layers):
    for eid, cnt in per_layer[l].items():
      k = l * epl + eid
      all_items.append((cnt, blob_bytes[k], l, eid))
  # Benefit per byte = (cnt * blob_bytes) / blob_bytes = cnt!
  all_items.sort(key=lambda x: x[0], reverse=True)
  used_b = 0
  hit_reqs = 0
  hit_bytes = 0
  per_l_cnt = Counter()
  per_c_cnt = Counter()
  n_kept = 0
  for cnt, b, l, eid in all_items:
    if used_b + b <= budget_bytes:
      used_b += b
      hit_reqs += cnt
      hit_bytes += cnt * b
      per_l_cnt[l] += 1
      per_c_cnt[exp_class[l * epl + eid]] += 1
      n_kept += 1
  print(f"\n=== STATIC ORACLE BYTE-BUDGET ({budget_bytes/(1024**3):.2f} GiB) ON DECODE ===")
  print(f"  Kept {n_kept} experts ({used_b/(1024**3):.2f} GiB): req_hit={100*hit_reqs/max(d_uniq_tot,1):.2f}%, byte_hit={100*hit_bytes/max(d_raw_bytes,1):.2f}%, NVMe={(d_raw_bytes-hit_bytes)/(1024**3):.2f} GiB")
  print(f"  Oracle per-class slot allocation: {[per_c_cnt[c] for c in range(nc)]}")
  print(f"  Oracle per-layer slot min={min(per_l_cnt.get(l,0) for l in range(n_layers))}, max={max(per_l_cnt.get(l,0) for l in range(n_layers))}")
  print(f"  Oracle per-layer slots (L0..39): {[per_l_cnt.get(l,0) for l in range(n_layers)]}")

  # Rank-0..5 concentration on decode
  k_tok = len(d_ev[0][4]) // max(d_ev[0][3], 1) if d_ev else 6
  print(f"\n=== DECODE RANK-0..{k_tok-1} & T=6 BATCH OVERLAP ===")
  uniq_per_step = []
  raw_per_step = []
  rank_sets = [set() for _ in range(k_tok)]
  rank_reqs = [0] * k_tok
  # Check how much of total unique reads is covered if you only look at rank 0..r
  by_step_layer_n = defaultdict(list)
  for _ph, _st, l, nt, raw, uniq in d_ev:
    uniq_per_step.append(len(uniq))
    raw_per_step.append(len(raw))
    by_step_layer_n[nt].append(len(uniq))
    for t in range(nt):
      for r in range(k_tok):
        idx = t * k_tok + r
        if idx < len(raw):
          rank_sets[r].add((l, raw[idx]))
          rank_reqs[r] += 1
  for nt in sorted(by_step_layer_n):
    vals = by_step_layer_n[nt]
    print(f"  n_tok={nt:2d}: count={len(vals):5d} layer-steps, mean_uniq={sum(vals)/len(vals):5.2f} / {nt*k_tok:2d} raw ({sum(vals)/len(vals)/nt:.2f} uniq/tok)")
  for r in range(k_tok):
    print(f"  Rank {r}: {len(rank_sets[r]):5d} distinct (L,E) touched across whole run")

  # Reuse distance histogram (in decode steps!)
  last_step_seen: dict[int, int] = {}
  rd_buckets = Counter()
  d_step_idx = 0
  prev_st = -1
  for _ph, st, l, _nt, _raw, uniq in d_ev:
    if st != prev_st:
      prev_st = st
      d_step_idx += 1
    base = l * epl
    for eid in uniq:
      k = base + eid
      if k not in last_step_seen:
        rd_buckets["cold (1st)"] += 1
      else:
        dt = d_step_idx - last_step_seen[k]
        if dt <= 1:
          rd_buckets["1 step"] += 1
        elif dt <= 4:
          rd_buckets["2-4 steps"] += 1
        elif dt <= 16:
          rd_buckets["5-16 steps"] += 1
        elif dt <= 64:
          rd_buckets["17-64 steps"] += 1
        else:
          rd_buckets[">64 steps"] += 1
      last_step_seen[k] = d_step_idx
  print(f"\n=== DECODE TEMPORAL REUSE DISTANCE (in decode steps) ===")
  cum = 0
  for bname in ("1 step", "2-4 steps", "5-16 steps", "17-64 steps", ">64 steps", "cold (1st)"):
    v = rd_buckets[bname]
    cum += v
    print(f"  {bname:12s}: {v:7d} ({100*v/max(d_uniq_tot,1):5.2f}%)  cum={100*cum/max(d_uniq_tot,1):5.2f}%")


def sim_belady_unified_bytes(
  events: list[tuple[str, int, int, int, list[int], list[int]]],
  budget_bytes: int,
  blob_bytes: list[int],
  epl: int = 384,
  measure_phase: str = "D",
) -> tuple[float, float, float]:
  """Clairvoyant Belady OPT with exact byte budget (evicting farthest-next-use until space fits)."""
  seq: list[tuple[str, int]] = []
  for ph, _st, l, _nt, _raw, uniq in events:
    base = l * epl
    for e in uniq:
      seq.append((ph, base + e))
  n = len(seq)
  next_use = [n + 1] * n
  last_pos: dict[int, int] = {}
  for i in range(n - 1, -1, -1):
    k = seq[i][1]
    if k in last_pos:
      next_use[i] = last_pos[k]
    last_pos[k] = i

  resident: set[int] = set()
  used_bytes = 0
  heap: list[tuple[int, int]] = []
  latest_next: dict[int, int] = {}
  m_reqs = 0
  m_hits = 0
  m_tot_bytes = 0
  m_nvme_bytes = 0
  for i, (ph, k) in enumerate(seq):
    nu = next_use[i]
    b = blob_bytes[k]
    is_m = (measure_phase == "ALL" or ph == measure_phase)
    if is_m:
      m_reqs += 1
      m_tot_bytes += b
    if k in resident:
      if is_m:
        m_hits += 1
      latest_next[k] = nu
      heapq.heappush(heap, (-nu, k))
    else:
      if is_m:
        m_nvme_bytes += b
      # Only admit if next_use is sooner than farthest resident (or cache not full)
      if nu <= n:
        while used_bytes + b > budget_bytes and heap:
          neg_p, vk = heapq.heappop(heap)
          if vk in resident and latest_next.get(vk) == -neg_p:
            if -neg_p <= nu:
              # Candidate is farther than farthest resident -> don't evict, push back and skip admit
              heapq.heappush(heap, (neg_p, vk))
              break
            resident.remove(vk)
            del latest_next[vk]
            used_bytes -= blob_bytes[vk]
        if used_bytes + b <= budget_bytes:
          resident.add(k)
          used_bytes += b
          latest_next[k] = nu
          heapq.heappush(heap, (-nu, k))
  req_hit = 100.0 * m_hits / max(m_reqs, 1)
  byte_hit = 100.0 * (m_tot_bytes - m_nvme_bytes) / max(m_tot_bytes, 1)
  return req_hit, byte_hit, m_nvme_bytes / (1024 ** 3)


def sim_class_cache(
  events: list[tuple[str, int, int, int, list[int], list[int]]],
  blob_bytes: list[int],
  slot_sizes: list[int],
  class_counts: list[int],
  exp_class: list[int],
  budget_bytes: int,
  size_power: float = 3.0,
  promote_min_hits: int = 1,
  evict_guard_age: int = 0,
  prefill_policy: str = "top16",  # "all", "none", "top16", "top32"
  decay_every: int = 64,
  epl: int = 384,
  measure_phase: str = "D",
) -> tuple[float, float, float]:
  """Faithful replay of our 6-size-class `Dsv41MoECache` with cyclic layer protection & step-granular LRU."""
  caps = partition_budget_weighted(slot_sizes, class_counts, budget_bytes, 1, size_power)
  nc = len(slot_sizes)
  caches: list[OrderedDict[int, tuple[int, int]]] = [OrderedDict() for _ in range(nc)]  # k -> (last_step, l)
  hits_cnt: list[int] = [0] * len(blob_bytes)
  m_reqs = 0
  m_hits = 0
  m_tot_bytes = 0
  m_nvme_bytes = 0
  step_seq = 0
  last_st = (-1, "")

  for ph, st, l, nt, raw, uniq in events:
    if (st, ph) != last_st:
      last_st = (st, ph)
      step_seq += 1
      if decay_every > 0 and step_seq % decay_every == 0:
        for i in range(len(hits_cnt)):
          if hits_cnt[i] > 1:
            hits_cnt[i] >>= 1
    is_m = (measure_phase == "ALL" or ph == measure_phase)
    base = l * epl
    # Determine prefill promotion whitelist if prefill_policy is topK
    pf_allow: set[int] | None = None
    if ph == "P":
      if prefill_policy == "none":
        pf_allow = set()
      elif prefill_policy.startswith("top"):
        k_lim = int(prefill_policy[3:])
        c_tok = Counter(raw)
        pf_allow = set(eid for eid, _ in c_tok.most_common(k_lim))

    misses: list[int] = []
    for eid in uniq:
      k = base + eid
      b = blob_bytes[k]
      c = exp_class[k]
      if is_m:
        m_reqs += 1
        m_tot_bytes += b
      if ph == "D":
        hits_cnt[k] = min(hits_cnt[k] + 1, 65535)
      if k in caches[c]:
        if is_m:
          m_hits += 1
        caches[c].move_to_end(k)
        caches[c][k] = (step_seq, l)
      else:
        if is_m:
          m_nvme_bytes += b
        if pf_allow is None or eid in pf_allow:
          misses.append(k)

    # Promote misses at end of layer
    for k in misses:
      c = exp_class[k]
      cap = caps[c]
      if cap <= 0:
        continue
      od = caches[c]
      if len(od) < cap:
        od[k] = (step_seq, l)
        continue
      if ph == "D" and hits_cnt[k] < promote_min_hits:
        continue
      # Tail scan (up to 24 oldest) matching evict_one_tier1_in_class_guarded_at
      victim = None
      best_fb = None
      scanned = 0
      for vk, (v_st, v_l) in od.items():
        if best_fb is None:
          best_fb = vk
        dist = (v_l - l) % 40
        age = step_seq - v_st
        # Guard check
        guarded = (evict_guard_age > 0 and hits_cnt[vk] > hits_cnt[k] and age < evict_guard_age)
        if not guarded and (dist == 0 or dist > 15):
          victim = vk
          break
        scanned += 1
        if scanned >= 24:
          break
      if victim is None:
        if evict_guard_age > 0 and best_fb is not None:
          v_st, _ = od[best_fb]
          if hits_cnt[best_fb] > hits_cnt[k] and (step_seq - v_st) < evict_guard_age:
            continue
        victim = best_fb
      if victim is not None:
        del od[victim]
        od[k] = (step_seq, l)

  req_hit = 100.0 * m_hits / max(m_reqs, 1)
  byte_hit = 100.0 * (m_tot_bytes - m_nvme_bytes) / max(m_tot_bytes, 1)
  return req_hit, byte_hit, m_nvme_bytes / (1024 ** 3)


def sim_unified_bytes(
  events: list[tuple[str, int, int, int, list[int], list[int]]],
  blob_bytes: list[int],
  budget_bytes: int,
  policy: str = "lru",  # "lru", "lru2", "s3fifo", "lfu", "gdsf", "tinylfu"
  prefill_policy: str = "none",
  decay_every: int = 128,
  epl: int = 384,
  measure_phase: str = "D",
) -> tuple[float, float, float]:
  """Unified variable-size byte-budget cache (NO rigid size-class walls!)."""
  m_reqs = 0
  m_hits = 0
  m_tot_bytes = 0
  m_nvme_bytes = 0
  step_seq = 0
  last_st = (-1, "")

  if policy in ("lru", "lru2", "tinylfu"):
    od: OrderedDict[int, int] = OrderedDict()
    used = 0
    hits_cnt = [0] * len(blob_bytes)
    min_h = 2 if policy == "lru2" else 1
    for ph, st, l, nt, raw, uniq in events:
      if (st, ph) != last_st:
        last_st = (st, ph)
        step_seq += 1
        if decay_every > 0 and step_seq % decay_every == 0:
          for i in range(len(hits_cnt)):
            if hits_cnt[i] > 1:
              hits_cnt[i] >>= 1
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
        if is_m:
          m_reqs += 1
          m_tot_bytes += b
        hits_cnt[k] += 1
        if k in od:
          if is_m:
            m_hits += 1
          od.move_to_end(k)
          od[k] = step_seq
        else:
          if is_m:
            m_nvme_bytes += b
          if pf_allow is not None and eid not in pf_allow:
            continue
          if used + b <= budget_bytes:
            od[k] = step_seq
            used += b
          elif policy == "tinylfu":
            # Compare candidate freq against LRU victim(s) needed to fit b
            victims = []
            freed = 0
            v_freq_sum = 0
            for vk in od:
              victims.append(vk)
              freed += blob_bytes[vk]
              v_freq_sum += hits_cnt[vk]
              if used - freed + b <= budget_bytes:
                break
            # Weighted by bytes: admit if hits_cnt[k] * b >= sum(hits_cnt[v] * blob_bytes[v])?
            # Benefit of k is hits_cnt[k] * b; loss of victims is sum(hits_cnt[v] * blob_bytes[v])!
            loss = sum(hits_cnt[v] * blob_bytes[v] for v in victims)
            if hits_cnt[k] * b >= loss:
              for v in victims:
                del od[v]
                used -= blob_bytes[v]
              od[k] = step_seq
              used += b
          else:
            if hits_cnt[k] < min_h:
              continue
            while used + b > budget_bytes and od:
              vk, _ = od.popitem(last=False)
              used -= blob_bytes[vk]
            if used + b <= budget_bytes:
              od[k] = step_seq
              used += b

  elif policy == "s3fifo":
    small_cap = int(budget_bytes * 0.15)
    main_cap = budget_bytes - small_cap
    ghost_cap = 3000
    small_q: deque[int] = deque()
    main_q: deque[int] = deque()
    ghost_q: deque[int] = deque()
    small_set: set[int] = set()
    main_set: set[int] = set()
    ghost_set: set[int] = set()
    freq: dict[int, int] = {}
    small_b = 0
    main_b = 0

    def evict_main_for(need: int) -> None:
      nonlocal main_b
      while main_b + need > main_cap and main_q:
        vk = main_q.popleft()
        f = freq.get(vk, 0)
        if f > 0:
          freq[vk] = f - 1
          main_q.append(vk)
        else:
          main_set.remove(vk)
          freq.pop(vk, None)
          main_b -= blob_bytes[vk]

    def insert_main(k: int) -> None:
      nonlocal main_b
      b = blob_bytes[k]
      evict_main_for(b)
      if main_b + b <= main_cap:
        main_q.append(k)
        main_set.add(k)
        freq[k] = 0
        main_b += b

    def evict_small_for(need: int) -> None:
      nonlocal small_b
      while small_b + need > small_cap and small_q:
        vk = small_q.popleft()
        small_set.remove(vk)
        small_b -= blob_bytes[vk]
        f = freq.pop(vk, 0)
        if f > 0:
          insert_main(vk)
        else:
          if len(ghost_set) >= ghost_cap and ghost_q:
            ghost_set.discard(ghost_q.popleft())
          ghost_q.append(vk)
          ghost_set.add(vk)

    for ph, st, l, nt, raw, uniq in events:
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
        if is_m:
          m_reqs += 1
          m_tot_bytes += b
        if k in small_set or k in main_set:
          if is_m:
            m_hits += 1
          freq[k] = min(freq.get(k, 0) + 1, 3)
        else:
          if is_m:
            m_nvme_bytes += b
          if pf_allow is not None and eid not in pf_allow:
            continue
          if k in ghost_set:
            ghost_set.remove(k)
            insert_main(k)
          else:
            evict_small_for(b)
            if small_b + b <= small_cap:
              small_q.append(k)
              small_set.add(k)
              freq[k] = 0
              small_b += b

  elif policy in ("lfu", "gdsf"):
    # Fast lazy-heap unified byte-budget decaying LFU (benefit/byte = freq!)
    resident: set[int] = set()
    used = 0
    hits_cnt = [0.0] * len(blob_bytes)
    last_use = [0] * len(blob_bytes)
    ver = [0] * len(blob_bytes)
    heap: list[tuple[float, int, int, int]] = []  # (scaled_score, last_use, key, ver)
    scale = 1.0  # multiply new increments by scale instead of scanning all 15360 on decay!
    tick = 0

    def pop_min_valid() -> int | None:
      while heap:
        _sc, _lu, vk, vv = heapq.heappop(heap)
        if vk in resident and ver[vk] == vv:
          return vk
      return None

    for ph, st, l, nt, raw, uniq in events:
      if (st, ph) != last_st:
        last_st = (st, ph)
        step_seq += 1
        if decay_every > 0 and step_seq % decay_every == 0:
          scale *= 2.0
          if scale > 1e12:
            inv = 1.0 / scale
            for i in range(len(hits_cnt)):
              hits_cnt[i] *= inv
            scale = 1.0
            heap = []
            for rk in resident:
              ver[rk] += 1
              s = hits_cnt[rk] if policy == "lfu" else hits_cnt[rk] * (blob_bytes[rk] / 1_048_576.0)
              heapq.heappush(heap, (s, last_use[rk], rk, ver[rk]))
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
        tick += 1
        if is_m:
          m_reqs += 1
          m_tot_bytes += b
        hits_cnt[k] += scale
        last_use[k] = tick
        if k in resident:
          if is_m:
            m_hits += 1
          ver[k] += 1
          s = hits_cnt[k] if policy == "lfu" else hits_cnt[k] * (b / 1_048_576.0)
          heapq.heappush(heap, (s, tick, k, ver[k]))
        else:
          if is_m:
            m_nvme_bytes += b
          if pf_allow is not None and eid not in pf_allow:
            continue
          if used + b <= budget_bytes:
            resident.add(k)
            used += b
            ver[k] += 1
            s = hits_cnt[k] if policy == "lfu" else hits_cnt[k] * (b / 1_048_576.0)
            heapq.heappush(heap, (s, tick, k, ver[k]))
          else:
            cand_s = hits_cnt[k] if policy == "lfu" else hits_cnt[k] * (b / 1_048_576.0)
            victims = []
            freed = 0
            while used - freed + b > budget_bytes:
              vk = pop_min_valid()
              if vk is None:
                break
              victims.append(vk)
              freed += blob_bytes[vk]
            if used - freed + b <= budget_bytes and hits_cnt[k] * b >= sum(hits_cnt[v] * blob_bytes[v] for v in victims):
              for v in victims:
                resident.remove(v)
                used -= blob_bytes[v]
              resident.add(k)
              used += b
              ver[k] += 1
              heapq.heappush(heap, (cand_s, tick, k, ver[k]))
            else:
              # Put victims back
              for v in victims:
                ver[v] += 1
                sv = hits_cnt[v] if policy == "lfu" else hits_cnt[v] * (blob_bytes[v] / 1_048_576.0)
                heapq.heappush(heap, (sv, last_use[v], v, ver[v]))

  req_hit = 100.0 * m_hits / max(m_reqs, 1)
  byte_hit = 100.0 * (m_tot_bytes - m_nvme_bytes) / max(m_tot_bytes, 1)
  return req_hit, byte_hit, m_nvme_bytes / (1024 ** 3)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("trace_csv")
  ap.add_argument("--idx", required=True)
  ap.add_argument("--budget-mb", type=int, default=11090, help="Total RAM+VRAM MiB (default 10240+850=11090)")
  args = ap.parse_args()

  blob_bytes, _k2 = load_experts_idx(args.idx)
  slot_sizes, class_counts, exp_class = build_size_classes(blob_bytes, max_classes=6)
  events = parse_trace(args.trace_csv)
  budget_bytes = args.budget_mb * 1024 * 1024

  analyze_basics_and_size_correlation(events, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes)

  d_only = [e for e in events if e[0] == "D"]
  print(f"\n=== DECODE-ONLY REPLAY (budget={args.budget_mb} MiB = {budget_bytes/(1024**3):.2f} GiB) ===")
  rows = [
    ("Belady OPT (unified bytes)", sim_belady_unified_bytes(d_only, budget_bytes, blob_bytes, measure_phase="D")),
    ("6-cls LRU sp=0.0 mh=1 g=0", sim_class_cache(d_only, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=0.0, promote_min_hits=1, evict_guard_age=0)),
    ("6-cls LRU sp=1.0 mh=1 g=0", sim_class_cache(d_only, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=1.0, promote_min_hits=1, evict_guard_age=0)),
    ("6-cls LRU sp=1.5 mh=1 g=0", sim_class_cache(d_only, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=1.5, promote_min_hits=1, evict_guard_age=0)),
    ("6-cls LRU sp=1.5 mh=2 g=16 (nvme1)", sim_class_cache(d_only, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=1.5, promote_min_hits=2, evict_guard_age=16)),
    ("6-cls LRU sp=2.0 mh=1 g=0", sim_class_cache(d_only, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=2.0, promote_min_hits=1, evict_guard_age=0)),
    ("6-cls LRU sp=3.0 mh=1 g=0 (opt3)", sim_class_cache(d_only, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=3.0, promote_min_hits=1, evict_guard_age=0)),
    ("6-cls LRU sp=3.0 mh=2 g=16", sim_class_cache(d_only, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=3.0, promote_min_hits=2, evict_guard_age=16)),
    ("6-cls LRU sp=4.0 mh=1 g=0", sim_class_cache(d_only, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=4.0, promote_min_hits=1, evict_guard_age=0)),
    ("6-cls LRU sp=5.0 mh=1 g=0", sim_class_cache(d_only, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=5.0, promote_min_hits=1, evict_guard_age=0)),
    ("Unified-Bytes LRU (mh=1)", sim_unified_bytes(d_only, blob_bytes, budget_bytes, policy="lru")),
    ("Unified-Bytes LRU-2 (mh=2)", sim_unified_bytes(d_only, blob_bytes, budget_bytes, policy="lru2")),
    ("Unified-Bytes TinyLFU-Bytes", sim_unified_bytes(d_only, blob_bytes, budget_bytes, policy="tinylfu")),
    ("Unified-Bytes S3-FIFO", sim_unified_bytes(d_only, blob_bytes, budget_bytes, policy="s3fifo")),
    ("Unified-Bytes Decay-LFU(128)", sim_unified_bytes(d_only, blob_bytes, budget_bytes, policy="lfu", decay_every=128)),
    ("Unified-Bytes Decay-LFU(512)", sim_unified_bytes(d_only, blob_bytes, budget_bytes, policy="lfu", decay_every=512)),
    ("Unified-Bytes Pure-LFU(inf)", sim_unified_bytes(d_only, blob_bytes, budget_bytes, policy="lfu", decay_every=0)),
  ]
  for name, (rh, bh, gb) in rows:
    print(f"  {name:35s}: req_hit={rh:5.2f}%  byte_hit={bh:5.2f}%  NVMe={gb:6.2f} GiB")

  print(f"\n=== FULL MULTI-TURN (P+D) REPLAY -> MEASURING DECODE NVMe (prefill pollution test!) ===")
  rows_all = [
    ("Belady OPT (P+D -> D NVMe)", sim_belady_unified_bytes(events, budget_bytes, blob_bytes, measure_phase="D")),
    ("6-cls sp=3.0 mh=1 pf=all (opt3)", sim_class_cache(events, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=3.0, promote_min_hits=1, evict_guard_age=0, prefill_policy="all")),
    ("6-cls sp=3.0 mh=1 pf=top16", sim_class_cache(events, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=3.0, promote_min_hits=1, evict_guard_age=0, prefill_policy="top16")),
    ("6-cls sp=3.0 mh=1 pf=none", sim_class_cache(events, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=3.0, promote_min_hits=1, evict_guard_age=0, prefill_policy="none")),
    ("6-cls sp=1.5 mh=2 g=16 pf=top16", sim_class_cache(events, blob_bytes, slot_sizes, class_counts, exp_class, budget_bytes, size_power=1.5, promote_min_hits=2, evict_guard_age=16, prefill_policy="top16")),
    ("Unified TinyLFU pf=top16", sim_unified_bytes(events, blob_bytes, budget_bytes, policy="tinylfu", prefill_policy="top16")),
    ("Unified S3-FIFO pf=none", sim_unified_bytes(events, blob_bytes, budget_bytes, policy="s3fifo", prefill_policy="none")),
    ("Unified Decay-LFU(512) pf=top16", sim_unified_bytes(events, blob_bytes, budget_bytes, policy="lfu", prefill_policy="top16", decay_every=512)),
    ("Unified Decay-LFU(512) pf=none", sim_unified_bytes(events, blob_bytes, budget_bytes, policy="lfu", prefill_policy="none", decay_every=512)),
  ]
  for name, (rh, bh, gb) in rows_all:
    print(f"  {name:35s}: req_hit={rh:5.2f}%  byte_hit={bh:5.2f}%  D_NVMe={gb:6.2f} GiB")

  print(f"\n=== BUDGET SENSITIVITY (Unified Decay-LFU(512) vs Belady OPT on DECODE) ===")
  for mb in (8192, 10240, 11090, 11800, 12500, 14000, 16384):
    bb = mb * 1024 * 1024
    opt = sim_belady_unified_bytes(d_only, bb, blob_bytes, measure_phase="D")
    lfu = sim_unified_bytes(d_only, blob_bytes, bb, policy="lfu", decay_every=512)
    print(f"  Budget={mb:5d} MiB ({bb/(1024**3):5.2f} GiB): OPT={opt[1]:5.2f}% ({opt[2]:5.2f} GiB)  |  LFU={lfu[1]:5.2f}% ({lfu[2]:5.2f} GiB)")


if __name__ == "__main__":
  main()
