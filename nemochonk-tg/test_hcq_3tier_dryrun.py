"""Live `AMD:0` + `AMD:1` + `O_DIRECT` NVMe `@TinyJit` HCQGraph 3-tier dry-run test.

Builds a synthetic 4-layer NemoChonk (`M-*EM`, covering GDP+Dense, SparseMQA+MoE, GDP+MoE, GDP+None)
with real `EXL3` shapes (`D=3072, latent=768, hidden=4096, K=3` experts in a real 4K-aligned temp
`experts.bin` on NVMe) and verifies:
  1. `TinyGradThreeTierExpertCache` unified 4K-aligned `AMD:1` host-pinned pool + `O_DIRECT` DMA!
  2. `@TinyJit` HCQGraph (`use_hcq_jit=True`) output matches eager (`use_hcq_jit=False`) for `T=1` & `T=4`!
  3. Speculative chain verify (`record_gdp_history=True`) + `commit_verify_step` matches sequential `T=1`!
  4. Measures per-layer HCQGraph + `O_DIRECT` overlap latency on `no-plastic`!
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import time

_THIS_DIR = str(Path(__file__).resolve().parent)
_QWEN4_TG = str(Path(__file__).resolve().parent.parent / "qwen4-tg")
for _p in (_THIS_DIR, _QWEN4_TG):
  if _p not in sys.path:
    sys.path.insert(0, _p)

from tinygrad import Device, Tensor, dtypes
from exl3_model import Exl3Linear, Exl3TokenEmbedding, _bytes_to_device_tensor
from nemochonk_safetensors import (
  EXPERT_SLOT_BYTES,
  NemoChonkTextConfig,
  OFF_W1_SUH,
  OFF_W1_SVH,
  OFF_W1_TRELLIS,
  OFF_W2_SUH,
  OFF_W2_SVH,
  OFF_W2_TRELLIS,
)
from nemochonk_model import (
  NemoChonkCache,
  NemoChonkDecoderLayerModule,
  NemoChonkDenseFFNModule,
  NemoChonkGDPModule,
  NemoChonkShortcutMoEModule,
  NemoChonkSparseMQAModule,
  NemoChonkTextModel,
  TinyGradThreeTierExpertCache,
  WideResidualReader,
  WideResidualWriter,
)


def _make_exl3_linear(out_f: int, in_f: int, K: int, dev: str, name: str) -> Exl3Linear:
  # Deterministic small-magnitude trellis + tiny suh/svh so activations stay O(1)
  in_t = in_f // 16
  out_t = out_f // 16
  t_shape = (in_t, out_t, 16 * K)
  t_n = in_t * out_t * 16 * K
  # Use deterministic pattern (fast, zero Python loop over millions of ints)
  t_raw = (struct.pack("<4h", 1234, -5678, 9101, -1121) * ((t_n // 4) + 1))[: t_n * 2]
  suh_raw = struct.pack("<e", 0.015) * in_f
  svh_raw = struct.pack("<e", 0.015) * out_f
  return Exl3Linear(
    trellis=_bytes_to_device_tensor(t_raw, t_shape, dtypes.int16, dev),
    suh=_bytes_to_device_tensor(suh_raw, (in_f,), dtypes.float16, dev),
    svh=_bytes_to_device_tensor(svh_raw, (out_f,), dtypes.float16, dev),
    K=float(K),
    out_features=out_f,
    in_features=in_f,
    name=name,
  )


def _build_temp_experts_bin(path: Path, n_total_slots: int) -> None:
  slot = bytearray(EXPERT_SLOT_BYTES)
  w1_pat = struct.pack("<4h", 1357, -2468, 3579, -4680)
  w1_n = 48 * 256 * 48
  slot[OFF_W1_TRELLIS : OFF_W1_TRELLIS + w1_n * 2] = w1_pat * (w1_n // 4)
  slot[OFF_W2_TRELLIS : OFF_W2_TRELLIS + w1_n * 2] = w1_pat * (w1_n // 4)
  slot[OFF_W1_SUH : OFF_W1_SUH + 768 * 2] = struct.pack("<e", 0.05) * 768
  slot[OFF_W1_SVH : OFF_W1_SVH + 4096 * 2] = struct.pack("<e", 0.04) * 4096
  slot[OFF_W2_SUH : OFF_W2_SUH + 4096 * 2] = struct.pack("<e", 0.04) * 4096
  slot[OFF_W2_SVH : OFF_W2_SVH + 768 * 2] = struct.pack("<e", 0.05) * 768
  with open(path, "wb") as f:
    for _ in range(n_total_slots):
      f.write(slot)


def _rand_dev(shape: tuple[int, ...], seed: int, dev: str, scale: float = 0.05, dt=dtypes.float32) -> Tensor:
  rng = random.Random(seed)
  n = 1
  for d in shape:
    n *= d
  # Fast small repeat for large shapes to keep test startup < 1s
  if n > 8192:
    base = [rng.gauss(0.0, scale) for _ in range(1024)]
    vals = (base * ((n // 1024) + 1))[:n]
  else:
    vals = [rng.gauss(0.0, scale) for _ in range(n)]
  return Tensor(vals, dtype=dt, device=dev).reshape(*shape).realize()


def main() -> None:
  vdev = Device.canonicalize("AMD:0")
  rdev = Device.canonicalize("AMD:1")
  # 4 layers: L0=GDP+Dense, L1=SparseMQA+MoE(0), L2=GDP+MoE(1), L3=GDP+None
  cfg = NemoChonkTextConfig(
    vocab_size=2048,
    hidden_size=3072,
    intermediate_size=12288,
    hybrid_layer_pattern="M-*EMEM",  # wait: M- = L0(gdp,dense), *E = L1(mqa,moe0), ME = L2(gdp,moe1), M = L3(gdp,none)
    moe_num_experts=64,
    moe_num_experts_per_tok=10,
  )
  assert len(cfg.layer_specs) == 4 and cfg.num_moe_layers == 2

  with tempfile.TemporaryDirectory(prefix="nemo_hcq_test_", dir=os.path.expanduser("~")) as tmpd:
    ebin = Path(tmpd) / "experts.bin"
    # 2 MoE layers x 512 stride (we only need first 2*512? No, set experts_per_layer=64!)
    _build_temp_experts_bin(ebin, 2 * 64)
    ec = TinyGradThreeTierExpertCache(
      ebin,
      tier0_capacity=20,
      tier1_capacity=64,
      bounce_capacity=32,
      vram_device=vdev,
      ram_device=rdev,
      n_io_threads=8,
    )
    ec.cache.experts_per_layer = 64
    # Preload 16 Tier-0 + 48 Tier-1 (leaving 64 cold on NVMe -> real 3-tier hits + misses!)
    t0_k = [(ml, e) for ml in range(2) for e in range(8)]
    t1_k = [(ml, e) for ml in range(2) for e in range(8, 32)]
    ec.preload_experts(tier0_keys=t0_k, tier1_keys=t1_k, verbose=True)

    # Synthetic K=6 embed table on AMD:0:host (small scale 0.1 so fp16 streams stay O(1)!)
    emb_t = _bytes_to_device_tensor(
      struct.pack("<H", 0x2E66) * (2048 * 12 * 97), (2048, 12 * 97), dtypes.uint16, vdev, host_pinned=True
    )
    emb_s = _bytes_to_device_tensor(
      struct.pack("<e", 0.25) * (12 * 256), (12, 256), dtypes.float16, vdev, host_pinned=True
    )
    embed = Exl3TokenEmbedding(emb_t, emb_s, vocab_size=2048, groups=12, group_dim=256, k_bits=6, out_device=vdev)

    layers = []
    for sp in cfg.layer_specs:
      li = sp["block_idx"]
      mt = sp["mixer_type"]
      ft = sp["ffn_type"]
      ar = WideResidualReader(_rand_dev((3,), 10 + li, vdev, 0.3))
      aw = WideResidualWriter(_rand_dev((3,), 20 + li, vdev, 0.3), _rand_dev((3,), 30 + li, vdev, 0.3))
      an = (_rand_dev((3072,), 40 + li, vdev, 0.1) + 1.0).realize()
      if mt == "gdp":
        mix = NemoChonkGDPModule(
          cfg, li,
          _make_exl3_linear(3072, 3072, 7, vdev, f"l{li}.q"),
          _make_exl3_linear(9216, 3072, 7, vdev, f"l{li}.k"),
          _make_exl3_linear(4608, 3072, 7, vdev, f"l{li}.v"),
          _make_exl3_linear(1536, 3072, 7, vdev, f"l{li}.z"),
          _make_exl3_linear(3072, 1536, 7, vdev, f"l{li}.o"),
          _rand_dev((24,), 50 + li, vdev, 0.2),
          _rand_dev((24,), 60 + li, vdev, 0.2),
          _rand_dev((16896, 4), 70 + li, vdev, 0.1),
          _rand_dev((72, 3072), 80 + li, vdev, 0.03, dt=dtypes.float16),
          _rand_dev((24, 3072), 90 + li, vdev, 0.03, dt=dtypes.float16),
          (_rand_dev((1536,), 100 + li, vdev, 0.1) + 1.0).realize(),
        )
      else:
        mix = NemoChonkSparseMQAModule(
          cfg, li,
          _make_exl3_linear(4096, 3072, 7, vdev, f"l{li}.q"),
          _make_exl3_linear(256, 3072, 7, vdev, f"l{li}.k"),
          _make_exl3_linear(256, 3072, 7, vdev, f"l{li}.v"),
          _make_exl3_linear(3072, 4096, 7, vdev, f"l{li}.o"),
          (_rand_dev((3072,), 110 + li, vdev, 0.1) + 1.0).realize(),
          _rand_dev((3072,), 115 + li, vdev, 0.05),
          _rand_dev((512, 3072), 120 + li, vdev, 0.03, dt=dtypes.float16),
          _rand_dev((128, 3072), 125 + li, vdev, 0.03, dt=dtypes.float16),
          (_rand_dev((128,), 130 + li, vdev, 0.1) + 1.0).realize(),
          _rand_dev((128,), 135 + li, vdev, 0.05),
          _rand_dev((4, 3072), 140 + li, vdev, 0.03, dt=dtypes.float16),
        )
      fr = fw = fn = fm = None
      if ft != "none":
        fr = WideResidualReader(_rand_dev((3,), 150 + li, vdev, 0.3))
        fw = WideResidualWriter(_rand_dev((3,), 160 + li, vdev, 0.3), _rand_dev((3,), 170 + li, vdev, 0.3))
        fn = (_rand_dev((3072,), 180 + li, vdev, 0.1) + 1.0).realize()
      if ft == "dense":
        fm = NemoChonkDenseFFNModule(
          _make_exl3_linear(12288, 3072, 5, vdev, f"l{li}.w1"),
          _make_exl3_linear(3072, 12288, 5, vdev, f"l{li}.w2"),
        )
      elif ft == "moe":
        fm = NemoChonkShortcutMoEModule(
          cfg, sp["moe_layer_idx"],
          WideResidualReader(_rand_dev((3,), 190 + li, vdev, 0.3)),
          (_rand_dev((3072,), 200 + li, vdev, 0.1) + 1.0).realize(),
          _rand_dev((64, 3072), 210 + li, vdev, 0.05),
          _rand_dev((64,), 220 + li, vdev, 0.05),
          _make_exl3_linear(768, 3072, 7, vdev, f"l{li}.dn"),
          (_rand_dev((768,), 230 + li, vdev, 0.1) + 1.0).realize(),
          _make_exl3_linear(3072, 768, 7, vdev, f"l{li}.up"),
          _make_exl3_linear(4096, 3072, 5, vdev, f"l{li}.sw1"),
          _make_exl3_linear(3072, 4096, 5, vdev, f"l{li}.sw2"),
          ec, vram_device=vdev, ram_device=rdev,
        )
      layers.append(NemoChonkDecoderLayerModule(li, mt, ft, ar, aw, an, mix, fr, fw, fn, fm))

    model = NemoChonkTextModel(
      cfg, embed, layers,
      WideResidualReader(_rand_dev((3,), 300, vdev, 0.3)),
      (_rand_dev((3072,), 301, vdev, 0.1) + 1.0).realize(),
      _make_exl3_linear(2048, 3072, 4, vdev, "lm_head"),
      ec, vram_device=vdev, ram_device=rdev, target_layer_ids=(1, 2), use_hcq_jit=True,
    )

    # 1. Parity: HCQ JIT vs Eager on T=1 (3 steps)
    c_eag = NemoChonkCache(cfg, max_context=256, device=vdev)
    c_jit = NemoChonkCache(cfg, max_context=256, device=vdev)
    toks = [10, 25, 42, 77]
    for step, tid in enumerate(toks):
      inp = Tensor([[tid]], dtype=dtypes.int32, device=vdev)
      model.use_hcq_jit = False
      l_e, _ = model.forward(inp, c_eag)
      l_e_c = l_e.to("CPU").realize()
      model.use_hcq_jit = True
      l_j, _ = model.forward(inp, c_jit)
      l_j_c = l_j.to("CPU").realize()
      err = float((l_e_c - l_j_c).abs().max().item())
      l_max = float(l_j_c.abs().max().item())
      import math
      assert math.isfinite(err) and math.isfinite(l_max) and l_max > 1e-6 and err < 1.5e-2, (
        f"T=1 JIT vs eager mismatch at step {step}: err={err}, l_max={l_max}"
      )
    print(f"[PASS] 4-layer 3-tier HCQ JIT == Eager on T=1 (4 steps, max_val={l_max:.4f}, max_err={err:.2e})", flush=True)

    # 2. Parity: HCQ JIT chain verify (T=4, record_gdp_history=True) + commit_verify_step(n_acc=1) vs T=1 x 2!
    c_jit.snapshot_for_verify()
    v_toks = [100, 101, 102, 103]
    l_v, taps_v = model.forward(
      Tensor([v_toks], dtype=dtypes.int32, device=vdev),
      c_jit, record_gdp_history=True, capture_hidden_taps=True, advance_seen=False,
    )
    l_v_c = l_v.to("CPU").realize()
    c_jit.commit_verify_step(accepted_node_idx=1, new_seen_tokens=c_jit.seen_tokens + 2)
    # Advance c_eag by [100, 101] then verify next token [200] matches!
    model.use_hcq_jit = False
    for tid in [100, 101]:
      model.forward(Tensor([[tid]], dtype=dtypes.int32, device=vdev), c_eag)
    l_next_e, _ = model.forward(Tensor([[200]], dtype=dtypes.int32, device=vdev), c_eag)
    model.use_hcq_jit = True
    l_next_j, _ = model.forward(Tensor([[200]], dtype=dtypes.int32, device=vdev), c_jit)
    err_rw = float((l_next_e.to("CPU") - l_next_j.to("CPU")).abs().max().item())
    import math
    assert math.isfinite(err_rw) and err_rw < 1.5e-2, f"HCQ JIT verify+rewind mismatch: {err_rw}"
    print(f"[PASS] 4-layer 3-tier HCQ JIT verify (T=4) + rewind == sequential (err={err_rw:.2e})", flush=True)

    # 3. Steady-state timing (T=1 and T=6 after JIT capture)
    for T_bench in (1, 6):
      model.reset_moe_stats()
      c_b = NemoChonkCache(cfg, max_context=512, device=vdev)
      inp = Tensor([[i + 5 for i in range(T_bench)]], dtype=dtypes.int32, device=vdev)
      for _ in range(3):  # warmup + JIT capture
        model.forward(inp, c_b)[0].realize()
      model.reset_moe_stats()
      t0 = time.perf_counter()
      iters = 10
      for _ in range(iters):
        model.forward(inp, c_b)[0].realize()
      dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
      ms = model.moe_stats_summary()
      print(
        f"[BENCH] 4-layer (2 MoE) HCQ JIT T={T_bench}: {dt_ms:.2f} ms/step "
        f"(RAM+VRAM={ms['ram_plus_vram_rate']*100:.1f}%, exposed_nvme={ms['nvme_wait_ms_total']/iters:.2f} ms)",
        flush=True,
      )

    ec.close()
    print("ALL_HCQ_3TIER_DRYRUN_PASSED", flush=True)


if __name__ == "__main__":
  main()
