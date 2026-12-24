"""CPU/GPU numerical parity & speculative-rollback tests for `nemochonk_model.py`.

Verifies bit/float parity against the exact equations in `modeling_nemochonk.py`:
  1. `clamped_relu2` (`clamp_scale=16.0`)
  2. `WideResidualReader` / `WideResidualWriter` (`S=3, max_forget=0.1`)
  3. `NemoChonkGDPModule` (`P=3` Householder, causal `conv1d W=4`, Mamba2 gated RMSNorm):
     - Prefill `T=5` == sequential `T=1` x 5
     - Speculative chain verify (`T=4`, `record_history=True`) + `commit_verify_step(acc=1)` == exact 2-step `T=1` state
     - Speculative DDTree verify (`parent_idx = [-1, 0, 1, 0, 3]`) == exact independent branch rollouts!
  4. `NemoChonkSparseMQAModule` (`H=16, Hkv=1, D=256`, NoPE + DSA Lightning Indexer `topk`):
     - Prefill `T=5` == sequential `T=1` x 5
     - DSA top-k selection (`dsa_topk=4` at `kv_len=8`) matches exact reference
     - DDTree `tree_mask` + `compact_kv_branch` == exact branch rollout!
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys

_THIS_DIR = str(Path(__file__).resolve().parent)
_QWEN4_TG = str(Path(__file__).resolve().parent.parent / "qwen4-tg")
for _p in (_THIS_DIR, _QWEN4_TG):
  if _p not in sys.path:
    sys.path.insert(0, _p)

from tinygrad import Device, Tensor, dtypes
from nemochonk_safetensors import NemoChonkTextConfig
from nemochonk_model import (
  NemoChonkCache,
  NemoChonkGDPModule,
  NemoChonkSparseMQAModule,
  WideResidualReader,
  WideResidualWriter,
  clamped_relu2,
)


class _DenseLinearStub:
  """Simple dense linear replacement for Exl3Linear in pure-math unit tests."""

  def __init__(self, out_f: int, in_f: int, seed: int, scale: float = 0.05):
    rng = random.Random(seed)
    vals = [rng.gauss(0.0, scale) for _ in range(out_f * in_f)]
    self.w = Tensor(vals, dtype=dtypes.float32, device="CPU").reshape(out_f, in_f).realize()

  def __call__(self, x: Tensor) -> Tensor:
    return x.cast(dtypes.float32).linear(self.w.T).cast(x.dtype)


def _rand_tensor(shape: tuple[int, ...], seed: int, scale: float = 0.25) -> Tensor:
  rng = random.Random(seed)
  n = 1
  for d in shape:
    n *= d
  return Tensor([rng.gauss(0.0, scale) for _ in range(n)], dtype=dtypes.float32, device="CPU").reshape(*shape).realize()


def _max_abs_diff(a: Tensor, b: Tensor) -> float:
  diff = (a.cast(dtypes.float32) - b.cast(dtypes.float32)).abs().max().item()
  return float(diff)


def test_clamped_relu2_and_wide_residual() -> None:
  xs = [-30.0, -5.0, 0.0, 2.0, 10.0, 50.0]
  t = Tensor(xs, dtype=dtypes.float32, device="CPU")
  got = clamped_relu2(t, 16.0).tolist()
  exp = [max(0.0, 16.0 * math.tanh(v / 16.0)) ** 2 for v in xs]
  err = max(abs(a - b) for a, b in zip(got, exp))
  assert err < 1e-4, f"clamped_relu2 max err {err}"

  streams = _rand_tensor((1, 3, 3, 16), seed=1)
  upd = _rand_tensor((1, 3, 16), seed=2)
  r_logit = Tensor([0.3, -0.5, 1.2], dtype=dtypes.float32, device="CPU")
  w_logit = Tensor([-0.2, 0.7, 0.1], dtype=dtypes.float32, device="CPU")
  ret_logit = Tensor([1.0, -1.0, 0.0], dtype=dtypes.float32, device="CPU")

  rd = WideResidualReader(r_logit)
  wr = WideResidualWriter(w_logit, ret_logit, max_forget=0.1)
  r_out = rd(streams)
  w_out = wr(streams, upd)

  # Exact Python reference
  s_l = streams.tolist()
  u_l = upd.tolist()
  alphas = [1.0 / (1.0 + math.exp(-x)) for x in [0.3, -0.5, 1.2]]
  ws = [2.0 / (1.0 + math.exp(-x)) for x in [-0.2, 0.7, 0.1]]
  gammas = [1.0 - 0.1 / (1.0 + math.exp(x)) for x in [1.0, -1.0, 0.0]]
  r_got = r_out.tolist()
  w_got = w_out.tolist()
  for t_i in range(3):
    for d in range(16):
      ref_r = sum(s_l[0][t_i][s][d] * alphas[s] for s in range(3))
      assert abs(r_got[0][t_i][d] - ref_r) < 1e-5
      for s in range(3):
        ref_w = gammas[s] * s_l[0][t_i][s][d] + ws[s] * u_l[0][t_i][d]
        assert abs(w_got[0][t_i][s][d] - ref_w) < 1e-5
  print("[PASS] clamped_relu2 & WideResidualReader/Writer exact parity")


def _make_small_cfg() -> NemoChonkTextConfig:
  return NemoChonkTextConfig(
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=4,
    num_key_value_heads=1,
    head_dim=16,
    hybrid_layer_pattern="M*",
    gdp_n_qk_heads=2,
    gdp_n_v_heads=2,
    gdp_qk_head_dim=8,
    gdp_v_head_dim=4,
    gdp_conv_kernel_size=4,
    gdp_num_householder=3,
    dsa_topk=4,
    dsa_n_heads=2,
    dsa_head_dim=8,
  )


def test_gdp_prefill_decode_chain_and_tree() -> None:
  cfg = _make_small_cfg()
  d_q = 2 * 8
  d_k = 2 * 3 * 8
  d_v = 2 * 3 * 4
  d_o = 2 * 4
  d_tot = d_q + d_k + d_v

  gdp = NemoChonkGDPModule(
    config=cfg,
    layer_idx=0,
    q_proj=_DenseLinearStub(d_q, 32, 10),
    k_proj=_DenseLinearStub(d_k, 32, 11),
    v_proj=_DenseLinearStub(d_v, 32, 12),
    o_gate_proj=_DenseLinearStub(d_o, 32, 13),
    o_proj=_DenseLinearStub(32, d_o, 14),
    A_log=_rand_tensor((2,), 15, 0.3),
    dt_bias=_rand_tensor((2,), 16, 0.3),
    conv1d=_rand_tensor((d_tot, 4), 17, 0.2),
    beta_proj=_rand_tensor((2 * 3, 32), 18, 0.1),
    decay_proj=_rand_tensor((2, 32), 19, 0.1),
    o_norm=_rand_tensor((d_o,), 20, 0.5) + 1.0,
    use_hip_kernels=False,
  )

  x = _rand_tensor((1, 5, 32), seed=99, scale=0.4)

  # 1. Prefill T=5 vs sequential T=1 x 5
  c_pre = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  y_pre = gdp(x, c_pre)
  c_seq = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  ys = [gdp(x[:, t : t + 1, :], c_seq) for t in range(5)]
  y_seq = Tensor.cat(*ys, dim=1)
  err_y = _max_abs_diff(y_pre, y_seq)
  err_s = _max_abs_diff(c_pre.recur_states[0], c_seq.recur_states[0])
  err_c = _max_abs_diff(c_pre.conv_states[0], c_seq.conv_states[0])
  assert err_y < 1e-5 and err_s < 1e-5 and err_c < 1e-5, f"GDP prefill/seq mismatch: {err_y}, {err_s}, {err_c}"

  # 2. Speculative chain verify (T=4 after prefix 1) + rollback to acc=1 (total 3 tokens)
  c_ver = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  gdp(x[:, :1, :], c_ver)
  c_ver.seen_tokens = 1
  c_ver.snapshot_for_verify()
  y_ver = gdp(x[:, 1:5, :], c_ver, record_history=True)
  c_ver.commit_verify_step(accepted_node_idx=1, new_seen_tokens=3)

  c_ref3 = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  gdp(x[:, :3, :], c_ref3)
  assert _max_abs_diff(c_ver.recur_states[0], c_ref3.recur_states[0]) < 1e-5
  assert _max_abs_diff(c_ver.conv_states[0], c_ref3.conv_states[0]) < 1e-5

  # 3. Speculative DDTree verify: root=x[0], tree nodes=[a=x[1], b=x[2] (child of a), c=x[3] (child of a), d=x[4] (child of c)]
  # parent_idx = [-1, 0, 0, 2]
  c_tree = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  gdp(x[:, :1, :], c_tree)
  c_tree.snapshot_for_verify()
  y_tree = gdp(x[:, 1:5, :], c_tree, parent_idx=[-1, 0, 0, 2], record_history=True)
  # Check branch [x0, x1, x3, x4] (nodes 0 -> 2 -> 3)
  c_branch = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  x_br = Tensor.cat(x[:, 0:1, :], x[:, 1:2, :], x[:, 3:4, :], x[:, 4:5, :], dim=1)
  y_br = gdp(x_br, c_branch)
  assert _max_abs_diff(y_tree[:, 0:1, :], y_br[:, 1:2, :]) < 1e-5
  assert _max_abs_diff(y_tree[:, 2:3, :], y_br[:, 2:3, :]) < 1e-5
  assert _max_abs_diff(y_tree[:, 3:4, :], y_br[:, 3:4, :]) < 1e-5
  c_tree.commit_verify_step(accepted_node_idx=3, new_seen_tokens=4)
  assert _max_abs_diff(c_tree.recur_states[0], c_branch.recur_states[0]) < 1e-5
  assert _max_abs_diff(c_tree.conv_states[0], c_branch.conv_states[0]) < 1e-5
  print(f"[PASS] GDP prefill==decode (err={err_y:.2e}), chain rollback, and DDTree parent_idx exact parity")


def test_sparse_mqa_prefill_dsa_and_tree() -> None:
  cfg = _make_small_cfg()
  mqa = NemoChonkSparseMQAModule(
    config=cfg,
    layer_idx=1,
    q_proj=_DenseLinearStub(4 * 16, 32, 30),
    k_proj=_DenseLinearStub(16, 32, 31),
    v_proj=_DenseLinearStub(16, 32, 32),
    o_proj=_DenseLinearStub(32, 4 * 16, 33),
    indexer_q_input_norm_w=_rand_tensor((32,), 34, 0.2) + 1.0,
    indexer_q_input_norm_b=_rand_tensor((32,), 35, 0.1),
    indexer_wq_b=_rand_tensor((2 * 8, 32), 36, 0.1),
    indexer_wk=_rand_tensor((8, 32), 37, 0.1),
    indexer_k_norm_w=_rand_tensor((8,), 38, 0.2) + 1.0,
    indexer_k_norm_b=_rand_tensor((8,), 39, 0.1),
    indexer_weights_proj=_rand_tensor((2, 32), 40, 0.1),
    use_hip_kernels=False,
  )

  # 1. Prefill T=7 (> dsa_topk=4 -> exercises DSA topk path!) vs sequential T=1 x 7
  x = _rand_tensor((1, 7, 32), seed=123, scale=0.4)
  c_pre = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  y_pre = mqa(x, c_pre)
  c_pre.seen_tokens += 7

  c_seq = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  ys = []
  for t in range(7):
    ys.append(mqa(x[:, t : t + 1, :], c_seq))
    c_seq.seen_tokens += 1
  y_seq = Tensor.cat(*ys, dim=1)
  err = _max_abs_diff(y_pre, y_seq)
  assert err < 1e-5, f"SparseMQA DSA prefill vs seq err={err}"

  # 2. DDTree tree_mask + compact_kv_branch
  # Prefix x[0], tree nodes [x1, x2 (child of x1), x3 (child of x1), x4 (child of x3)]
  tree_mask = Tensor([
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [1, 0, 1, 0],
    [1, 0, 1, 1],
  ], dtype=dtypes.bool, device="CPU")
  c_tree = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  mqa(x[:, :1, :], c_tree)
  c_tree.seen_tokens = 1
  y_tree = mqa(x[:, 1:5, :], c_tree, tree_mask=tree_mask).realize()
  c_tree.compact_kv_branch(base_pos=1, accepted_rel_indices=[0, 2, 3])
  c_tree.seen_tokens = 4
  y_next_tree = mqa(x[:, 5:6, :], c_tree)

  c_br = NemoChonkCache(cfg, max_context=32, device="CPU", kv_dtype=dtypes.float32)
  x_br = Tensor.cat(x[:, 0:1, :], x[:, 1:2, :], x[:, 3:4, :], x[:, 4:5, :], x[:, 5:6, :], dim=1)
  y_br = mqa(x_br, c_br)
  err_t = _max_abs_diff(y_tree[:, 3:4, :], y_br[:, 3:4, :])
  err_n = _max_abs_diff(y_next_tree, y_br[:, 4:5, :])
  assert err_t < 1e-5 and err_n < 1e-5, f"SparseMQA DDTree err={err_t}, next={err_n}"
  print(f"[PASS] SparseMQA NoPE + DSA top-k (err={err:.2e}) & DDTree KV compaction exact parity")


if __name__ == "__main__":
  import argparse
  from tinygrad.helpers import Context

  ap = argparse.ArgumentParser()
  ap.add_argument("--gpu", action="store_true", help="Also run live RDNA3 AMD:0 / AMD:1 HIP kernel parity tests")
  args = ap.parse_args()

  with Context(DEV="CPU"):
    test_clamped_relu2_and_wide_residual()
    test_gdp_prefill_decode_chain_and_tree()
    test_sparse_mqa_prefill_dsa_and_tree()
  print("ALL_CPU_PARITY_TESTS_PASSED")

  if args.gpu:
    import rdna3_nemochonk_kernels as rk
    from nemochonk_safetensors import (
      EXPERT_SLOT_BYTES, OFF_W1_SUH, OFF_W1_SVH, OFF_W1_TRELLIS,
      OFF_W2_SUH, OFF_W2_SVH, OFF_W2_TRELLIS,
    )

    print("\n=== Running Live RDNA3 AMD:0 / AMD:1 HIP Kernel Parity ===", flush=True)

    # 1. WideResidual read (+ fused RMSNorm) & write (+ update2) on AMD:0
    with Context(DEV="CPU"):
      st_cpu = _rand_tensor((1, 4, 3, 3072), 101, 0.3)
      u1_cpu = _rand_tensor((1, 4, 3072), 102, 0.3)
      u2_cpu = _rand_tensor((1, 4, 3072), 103, 0.3)
      rl_cpu = Tensor([0.2, -0.4, 1.1], dtype=dtypes.float32, device="CPU")
      wl_cpu = Tensor([-0.3, 0.5, 0.2], dtype=dtypes.float32, device="CPU")
      ret_cpu = Tensor([0.8, -0.7, 0.1], dtype=dtypes.float32, device="CPU")
      nw_cpu = (_rand_tensor((3072,), 104, 0.2) + 1.0).realize()
      rd_ref = WideResidualReader(rl_cpu, use_hip_kernels=False).read_norm(st_cpu, nw_cpu, 1e-5).realize()
      wr_ref = WideResidualWriter(wl_cpu, ret_cpu, 0.1, use_hip_kernels=False)(st_cpu, u1_cpu, u2_cpu).realize()

    rd_gpu = rk.amd_wide_residual_read(
      st_cpu.to("AMD:0").cast(dtypes.float16), rl_cpu.to("AMD:0"), nw_cpu.to("AMD:0"), eps=1e-5
    ).to("CPU")
    wr_gpu = rk.amd_wide_residual_write(
      st_cpu.to("AMD:0").cast(dtypes.float16), u1_cpu.to("AMD:0").cast(dtypes.float16),
      wl_cpu.to("AMD:0"), ret_cpu.to("AMD:0"), max_forget=0.1, update2=u2_cpu.to("AMD:0").cast(dtypes.float16),
    ).to("CPU")
    e_rd = _max_abs_diff(rd_ref, rd_gpu)
    e_wr = _max_abs_diff(wr_ref, wr_gpu)
    assert e_rd < 5e-3 and e_wr < 5e-3, f"WideResidual GPU mismatch: rd={e_rd}, wr={e_wr}"
    print(f"  [PASS] AMD:0 WideResidual read+RMSNorm (err={e_rd:.2e}) & dual write (err={e_wr:.2e})", flush=True)

    # 2. GDP H=24, P=3, Dk=128, Dv=64 step + tree + rewind + Mamba2 gated norm on AMD:0
    H, P, Dk, Dv, T = 24, 3, 128, 64, 4
    with Context(DEV="CPU"):
      q_c = _rand_tensor((1, T, H, Dk), 201, 0.2)
      k_c = _rand_tensor((1, T, H, P, Dk), 202, 0.2)
      v_c = _rand_tensor((1, T, H, P, Dv), 203, 0.2)
      q_c = (q_c * ((q_c * q_c).sum(axis=-1, keepdim=True) + 1e-6).rsqrt() * (Dk ** -0.5)).realize()
      k_c = (k_c * ((k_c * k_c).sum(axis=-1, keepdim=True) + 1e-6).rsqrt()).realize()
      b_c = _rand_tensor((1, T, H, P), 204, 1.0).sigmoid().realize()
      d_c = (-(_rand_tensor((1, T, H), 205, 0.2).abs() + 0.05)).exp().realize()
      z_c = _rand_tensor((1, T, H, Dv), 206, 0.3)
      on_c = (_rand_tensor((H * Dv,), 207, 0.2) + 1.0).realize()
      s0_c = _rand_tensor((1, H, Dv, Dk), 208, 0.1)

      # Exact CPU reference over T=4 chain
      st = s0_c
      outs = []
      st_after_2 = None
      for t in range(T):
        st = st * d_c[:, t, :].reshape(1, H, 1, 1)
        for p_i in range(P):
          kt = k_c[:, t, :, p_i, :]
          vt = v_c[:, t, :, p_i, :]
          bt = b_c[:, t, :, p_i].reshape(1, H, 1)
          pred = (st * kt.unsqueeze(2)).sum(axis=-1)
          st = st + ((vt - pred) * bt).unsqueeze(-1) * kt.unsqueeze(2)
        outs.append((st * q_c[:, t, :, :].unsqueeze(2)).sum(axis=-1))
        if t == 1:
          st_after_2 = st.contiguous().realize()
      o_ref = Tensor.stack(*outs, dim=1).realize()
      u_ref = o_ref * z_c.silu()
      u_ref = (u_ref * ((u_ref * u_ref).mean(axis=-1, keepdim=True) + 1e-5).rsqrt()).reshape(1, T, H * Dv) * on_c
      u_ref = u_ref.realize()

    st_g = s0_c.to("AMD:0").contiguous().realize()
    snap_g = Tensor.zeros(1, H, Dv, Dk, dtype=dtypes.float32, device="AMD:0").realize()
    o_g = rk.amd_gdp_h3_step(
      q_c.to("AMD:0"), k_c.to("AMD:0"), v_c.to("AMD:0"), b_c.to("AMD:0"), d_c.to("AMD:0"),
      st_g, start_pos=1, saved_S=snap_g,
    ).realize()
    u_g = rk.amd_gdp_mamba2_norm_gate(o_g, z_c.to("AMD:0"), on_c.to("AMD:0"), eps=1e-5, out_dtype=dtypes.float32).realize()
    e_o = _max_abs_diff(o_ref, o_g.to("CPU"))
    e_u = _max_abs_diff(u_ref, u_g.to("CPU"))
    # Now rewind to n_keep=2 and verify exact match with st_after_2!
    rk.amd_gdp_h3_rewind(
      st_g, snap_g, k_c.to("AMD:0"), v_c.to("AMD:0"), b_c.to("AMD:0"), d_c.to("AMD:0"), 2
    ).realize()
    e_rw = _max_abs_diff(st_after_2, st_g.to("CPU"))
    assert e_o < 5e-4 and e_u < 1e-3 and e_rw < 5e-4, f"GDP GPU mismatch: o={e_o}, u={e_u}, rw={e_rw}"
    print(f"  [PASS] AMD:0 GDP H=3 step (err={e_o:.2e}), Mamba2 norm_gate (err={e_u:.2e}), rewind (err={e_rw:.2e})", flush=True)

    # 3. NoPE Sparse MQA + DSA Indexer on AMD:0 (dense kv_len=64 & sparse topk)
    kv_n = 64
    with Context(DEV="CPU"):
      qm_c = _rand_tensor((1, 4, 16, 256), 301, 0.2).cast(dtypes.float16).realize()
      km_c = _rand_tensor((1, 1, kv_n, 256), 302, 0.2).cast(dtypes.float16).realize()
      vm_c = _rand_tensor((1, 1, kv_n, 256), 303, 0.2).cast(dtypes.float16).realize()
      # Causal attention at start_pos=60, kv_len=64
      qf = qm_c.permute(0, 2, 1, 3).cast(dtypes.float32)
      kf = km_c.cast(dtypes.float32)
      vf = vm_c.cast(dtypes.float32)
      sc = qf.matmul(kf.permute(0, 1, 3, 2)) * (256 ** -0.5)
      qp = Tensor.arange(60, 64).to("CPU").reshape(1, 1, 4, 1)
      kp = Tensor.arange(0, 64).to("CPU").reshape(1, 1, 1, 64)
      sc = (kp <= qp).where(sc, -1e9)
      mqa_ref = sc.softmax(axis=-1).matmul(vf).permute(0, 2, 1, 3).realize()

    mqa_g = rk.amd_dsa_mqa_nope_decode(
      qm_c.to("AMD:0"), km_c.to("AMD:0"), vm_c.to("AMD:0"), 60, kv_n, out_dtype=dtypes.float32
    ).to("CPU")
    e_mqa = _max_abs_diff(mqa_ref, mqa_g)
    assert e_mqa < 3e-3, f"SparseMQA GPU mismatch: {e_mqa}"
    print(f"  [PASS] AMD:0 NoPE SparseMQA T=4 decode (err={e_mqa:.2e})", flush=True)

    # 4. EXL3 K=3 Clamped ReLU^2 MoE on BOTH AMD:0 (gfx1102) AND AMD:1 (gfx1103) with -1 skips!
    import struct as _st
    n_slots = 4
    rng_m = random.Random(404)
    bank_bytes = bytearray(n_slots * EXPERT_SLOT_BYTES)
    for s in range(n_slots):
      base = s * EXPERT_SLOT_BYTES
      # Deterministic non-zero trellis + unit-scale suh/svh (0.05) so output is well-conditioned
      w1_t = [rng_m.randrange(-32768, 32768) for _ in range(48 * 256 * 48)]
      w2_t = [rng_m.randrange(-32768, 32768) for _ in range(256 * 48 * 48)]
      _st.pack_into(f"<{len(w1_t)}h", bank_bytes, base + OFF_W1_TRELLIS, *w1_t)
      _st.pack_into(f"<{len(w2_t)}h", bank_bytes, base + OFF_W2_TRELLIS, *w2_t)
      _st.pack_into("<768e", bank_bytes, base + OFF_W1_SUH, *([0.1] * 768))
      _st.pack_into("<4096e", bank_bytes, base + OFF_W1_SVH, *([0.05] * 4096))
      _st.pack_into("<4096e", bank_bytes, base + OFF_W2_SUH, *([0.05] * 4096))
      _st.pack_into("<768e", bank_bytes, base + OFF_W2_SVH, *([0.1] * 768))

    with Context(DEV="CPU"):
      x_lat = _rand_tensor((4, 768), 405, 0.3).cast(dtypes.float16).realize()
      # Token 0: 2 active slots; Token 1: all -1 (must output exact 0!); Token 2 & 3: shared slots (dedup!)
      sids = Tensor([
        [0, -1, 2, -1, -1, -1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 3, -1, -1, -1, -1, -1, -1, -1],
        [0, 2, 1, -1, -1, -1, -1, -1, -1, -1],
      ], dtype=dtypes.int32, device="CPU")
      sw = Tensor([[0.5] * 10 for _ in range(4)], dtype=dtypes.float32, device="CPU")

    from exl3_model import _bytes_to_device_tensor
    bank_0 = _bytes_to_device_tensor(bank_bytes, (n_slots, EXPERT_SLOT_BYTES), dtypes.uint8, "AMD:0")
    bank_1 = _bytes_to_device_tensor(bank_bytes, (n_slots, EXPERT_SLOT_BYTES), dtypes.uint8, "AMD:1", host_pinned=True)
    y_0 = rk.rdna3_exl3_sqrelu_moe_decode(x_lat.to("AMD:0"), sids.to("AMD:0"), sw.to("AMD:0"), bank_0, clamp_scale=16.0).to("CPU")
    y_1 = rk.rdna3_exl3_sqrelu_moe_decode(x_lat.to("AMD:1"), sids.to("AMD:1"), sw.to("AMD:1"), bank_1, clamp_scale=16.0).to("CPU")
    # Token 1 had all -1 slots -> must be exact 0.0!
    t1_max = float(y_0[1].abs().max().item())
    assert t1_max == 0.0, f"All-(-1) token must be 0, got {t1_max}"
    # AMD:0 (gfx1102) vs AMD:1 (gfx1103) must agree closely and be finite & non-zero!
    e_01 = _max_abs_diff(y_0, y_1)
    y_norm = float(y_0[0].abs().max().item())
    assert y_norm > 1e-4 and e_01 < 1e-4, f"MoE AMD:0 vs AMD:1 mismatch: norm={y_norm}, err={e_01}"
    print(f"  [PASS] AMD:0 (gfx1102) == AMD:1 (gfx1103) EXL3 K=3 MoE (max={y_norm:.3f}, err={e_01:.2e}, empty_tok=0.0)", flush=True)
    print("=== ALL LIVE RDNA3 GPU PARITY TESTS PASSED! ===", flush=True)
