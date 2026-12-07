#!/usr/bin/env python3
"""Single-pass RDNA3 (gfx1102 / gfx1103) fused microkernels for Qwen4-35B-A3B verify_jit(T=3).

All kernels use RDNA3-safe __builtin_amdgcn_ds_swizzle(x, 0x1f | (mask << 10)) (NEVER RDNA4-only ROW_XMASK
or permlanex16!). Zero-LDS wave32 reductions wherever possible.
"""
from __future__ import annotations
import functools, math
from tinygrad import Tensor, UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import KernelInfo, AxisType, Ops

_LOG2E = 1.4426950408889634


def _ds_swizzle_xor_f32(x: UOp, mask: int) -> UOp:
  ctrl = 0x1F | (mask << 10)
  xb = x.bitcast(dtypes.int32)
  sb = UOp.native(f"__builtin_amdgcn_ds_swizzle({{0}}, {ctrl})", dtype=dtypes.int32, fmt=True).call(xb)
  return sb.bitcast(dtypes.float32)


def _ds_swizzle_xor_i32(x: UOp, mask: int) -> UOp:
  ctrl = 0x1F | (mask << 10)
  return UOp.native(f"__builtin_amdgcn_ds_swizzle({{0}}, {ctrl})", dtype=dtypes.int32, fmt=True).call(x)


def _wave32_sum(x: UOp) -> UOp:
  for m in (16, 8, 4, 2, 1):
    x = x + _ds_swizzle_xor_f32(x, m)
  return x


def _sigmoid_f32(x: UOp) -> UOp:
  return (UOp.const(1.0, dtypes.float32) + (x * UOp.const(-_LOG2E, dtypes.float32)).exp2()).reciprocal()


def _silu_f32(x: UOp) -> UOp:
  return x * _sigmoid_f32(x)


def _softplus_f32(x: UOp) -> UOp:
  zero = UOp.const(0.0, dtypes.float32)
  ax = (x > zero).where(x, -x)
  pos = (x > zero).where(x, zero)
  return pos + (UOp.const(1.0, dtypes.float32) + (ax * UOp.const(-_LOG2E, dtypes.float32)).exp2()).log2() * UOp.const(math.log(2.0), dtypes.float32)


def _ensure_contig_f32(t: Tensor) -> Tensor:
  t = t if t.dtype == dtypes.float32 else t.float()
  u = t.uop
  while u.op in (Ops.RESHAPE, Ops.AFTER): u = u.src[0]
  if u.op in (Ops.BUFFER, Ops.ALLOC): return t
  return t.contiguous()


def _ensure_contig_w(w: Tensor) -> tuple[Tensor, bool]:
  if w.uop.is_realized and w.uop.op is Ops.BUFFER:
    if w.dtype == dtypes.float16: return w, True
    if w.dtype == dtypes.float32: return w, False
  if w.dtype == dtypes.float16: return w.contiguous(), True
  return w.float().contiguous(), False


# ============================================================================
# 1. Single-pass GroupedRMSNorm (12 WGs x 128 threads, 16 B LDS)
# ============================================================================
@functools.cache
def make_amd_rmsnorm_kernel(rows: int, dim: int, w_rows: int, eps: float, w_is_f16: bool = False) -> UOp:
  lsize = 128 if dim >= 512 else 32
  n_waves = lsize // 32
  assert dim % lsize == 0
  epl = dim // lsize
  w_dt = dtypes.float16 if w_is_f16 else dtypes.float32

  out = UOp.param(0, dtypes.float32, (rows, dim))
  inp = UOp.param(1, dtypes.float32, (rows, dim))
  w = UOp.param(2, w_dt, (w_rows, dim))

  g = UOp.special(rows, "gidx0")
  tid = UOp.special(lsize, "lidx0")
  w_row = g % w_rows if w_rows > 1 else UOp.const(0, dtypes.int32)

  vals = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  init_acc = acc[0].store(UOp.const(0.0, dtypes.float32))

  k = UOp.range(epl, 0, AxisType.LOOP)
  d = tid + k * lsize
  xv = inp[g, d].load()
  st_v = vals[k].store(xv)
  st_a = acc.after(init_acc)[0].store(acc.after(init_acc)[0].load() + xv * xv)
  p1 = UOp.group(st_v, st_a).end(k)

  wsum = _wave32_sum(acc.after(p1)[0].load())
  if n_waves > 1:
    smem = UOp.alloc((n_waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    st_s = smem[tid // 32].store(wsum).barrier()
    total_ss = smem.after(st_s)[0].load()
    for wi in range(1, n_waves):
      total_ss = total_ss + smem.after(st_s)[wi].load()
  else:
    total_ss = wsum

  inv_rms = (total_ss * UOp.const(1.0 / dim, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  k2 = UOp.range(epl, 1, AxisType.LOOP)
  d2 = tid + k2 * lsize
  wv = w[w_row, d2].load()
  if w_is_f16: wv = wv.cast(dtypes.float32)
  st_out = out[g, d2].store(vals.after(p1)[k2].load() * inv_rms * wv).end(k2)
  tag = "f16" if w_is_f16 else "f32"
  return st_out.sink(arg=KernelInfo(f"amd_rmsnorm_{rows}x{dim}_w{w_rows}_{tag}", opts_to_apply=()))


def run_amd_rmsnorm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
  orig_shape = x.shape
  dim = int(orig_shape[-1])
  rows = math.prod(int(s) for s in orig_shape[:-1])
  w_rows = int(weight.numel()) // dim
  xf = _ensure_contig_f32(x).reshape(rows, dim)
  wf, w_is_f16 = _ensure_contig_w(weight)
  wf = wf.reshape(w_rows, dim)
  kern = make_amd_rmsnorm_kernel(rows, dim, w_rows, float(eps), w_is_f16=w_is_f16)
  out = UOp.alloc((rows, dim), dtypes.float32, device=xf.device)
  res = Tensor(out.after(kern.call(out, xf.uop, wf.uop))).reshape(orig_shape)
  return res.cast(x.dtype) if x.dtype != dtypes.float32 else res


# ============================================================================
# 2. Fused HC Residual Inject+Add + GroupedRMSNorm (2 outputs in 1 kernel!)
# ============================================================================
@functools.cache
def make_amd_hc_residual_rmsnorm_kernel(
  BT: int, C: int, dim: int, eps: float, w_is_f16: bool = False, inject_stride: int = 4, inject_off: int = 0, inject_scale: float = 1.0, n_outs: int = 1, gated_out_idx: int = -1, sub_out_f16_mask: int = 0
) -> UOp:
  lsize = 128 if dim >= 512 else 32
  n_waves = lsize // 32
  assert dim % lsize == 0 and n_outs >= 1
  epl = dim // lsize
  w_dt = dtypes.float16 if w_is_f16 else dtypes.float32

  xs_next = UOp.param(0, dtypes.float32, (BT, C, dim))
  xn_next = UOp.param(1, dtypes.float32, (BT, C, dim))
  xs = UOp.param(2, dtypes.float32, (BT, C, dim))
  sub_outs = [UOp.param(3 + i, dtypes.float16 if ((sub_out_f16_mask >> i) & 1) else dtypes.float32, (BT, dim)) for i in range(n_outs)]
  inject = UOp.param(3 + n_outs, dtypes.float32, (BT, inject_stride))
  w = UOp.param(4 + n_outs, w_dt, (C, dim))
  gate_logit = UOp.param(5 + n_outs, dtypes.float32, (BT,)) if gated_out_idx >= 0 else None

  g = UOp.special(BT * C, "gidx0")
  tid = UOp.special(lsize, "lidx0")
  bt = g // C
  c = g % C

  inj_raw = inject[bt, UOp.const(inject_off, dtypes.int32) + c].load()
  if inject_scale != 1.0:
    inj_raw = inj_raw * UOp.const(inject_scale, dtypes.float32)
  scale2 = _sigmoid_f32(inj_raw) * UOp.const(2.0, dtypes.float32)

  vals = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  init_acc = acc[0].store(UOp.const(0.0, dtypes.float32))

  k = UOp.range(epl, 0, AxisType.LOOP)
  d = tid + k * lsize
  g_sig = _sigmoid_f32(gate_logit[bt].load()) if gate_logit is not None else None
  ov0 = sub_outs[0][bt, d].load()
  if (sub_out_f16_mask & 1): ov0 = ov0.cast(dtypes.float32)
  ov = ov0 * g_sig if gated_out_idx == 0 else ov0
  for oi in range(1, n_outs):
    term = sub_outs[oi][bt, d].load()
    if ((sub_out_f16_mask >> oi) & 1): term = term.cast(dtypes.float32)
    if oi == gated_out_idx: term = term * g_sig
    ov = ov + term
  xv = xs[bt, c, d].load() + ov * scale2
  st_xs = xs_next[bt, c, d].store(xv)
  st_v = vals[k].store(xv)
  st_a = acc.after(init_acc)[0].store(acc.after(init_acc)[0].load() + xv * xv)
  p1 = UOp.group(st_xs, st_v, st_a).end(k)

  wsum = _wave32_sum(acc.after(p1)[0].load())
  if n_waves > 1:
    smem = UOp.alloc((n_waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    st_s = smem[tid // 32].store(wsum).barrier()
    total_ss = smem.after(st_s)[0].load()
    for wi in range(1, n_waves):
      total_ss = total_ss + smem.after(st_s)[wi].load()
  else:
    total_ss = wsum

  inv_rms = (total_ss * UOp.const(1.0 / dim, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  k2 = UOp.range(epl, 1, AxisType.LOOP)
  d2 = tid + k2 * lsize
  wv = w[c, d2].load()
  if w_is_f16: wv = wv.cast(dtypes.float32)
  st_xn = xn_next[bt, c, d2].store(vals.after(p1)[k2].load() * inv_rms * wv).end(k2)
  tag = "f16" if w_is_f16 else "f32"
  gtag = f"_g{gated_out_idx}" if gated_out_idx >= 0 else ""
  ftag = f"_o{sub_out_f16_mask}" if sub_out_f16_mask else ""
  return UOp.group(p1, st_xn).sink(arg=KernelInfo(f"amd_hc_res{n_outs}{gtag}_rmsnorm_{BT}x{C}x{dim}_{tag}{ftag}", opts_to_apply=()))


def run_amd_hc_residual_rmsnorm(
  xs: Tensor, sub_out: Tensor | tuple[Tensor, ...], inject: Tensor, weight: Tensor, eps: float,
  inject_off: int = 0, inject_scale: float = 1.0, extra_dep: UOp | None = None,
  gated_out_idx: int = -1, gate_logit: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
  B, T, C, D = (int(s) for s in xs.shape)
  BT = B * T
  xs_f = _ensure_contig_f32(xs).reshape(BT, C, D)
  outs_t = sub_out if isinstance(sub_out, tuple) else (sub_out,)
  sub_f16_mask = 0
  outs_f = []
  for oi, o in enumerate(outs_t):
    if o.dtype == dtypes.float16:
      sub_f16_mask |= (1 << oi)
      ou = o.uop
      while ou.op in (Ops.RESHAPE, Ops.AFTER): ou = ou.src[0]
      outs_f.append((o if ou.op in (Ops.BUFFER, Ops.ALLOC) else o.contiguous()).reshape(BT, D))
    else:
      outs_f.append(_ensure_contig_f32(o).reshape(BT, D))
  # Unwrap trailing-dim SHRINK (and any outer RESHAPE) on down_inject (e.g. padded 272 -> 260) for ZERO copy kernel!
  iu = inject.uop
  while iu.op in (Ops.RESHAPE, Ops.AFTER): iu = iu.src[0]
  if iu.op is Ops.SHRINK and iu.dtype == dtypes.float32:
    raw_u = iu.src[0]
    raw_base = raw_u
    while raw_base.op in (Ops.RESHAPE, Ops.AFTER): raw_base = raw_base.src[0]
    if raw_base.op in (Ops.BUFFER, Ops.ALLOC):
      inj_stride = int(raw_u.shape[-1])
      inj_f = Tensor(raw_u).reshape(BT, inj_stride)
    else:
      inj_f = _ensure_contig_f32(inject)
      inj_stride = int(inj_f.shape[-1])
      inj_f = inj_f.reshape(BT, inj_stride)
  else:
    inj_f = _ensure_contig_f32(inject)
    inj_stride = int(inj_f.shape[-1])
    inj_f = inj_f.reshape(BT, inj_stride)
  wf, w_is_f16 = _ensure_contig_w(weight)
  wf = wf.reshape(C, D)
  gl_f = _ensure_contig_f32(gate_logit).reshape(BT,) if (gated_out_idx >= 0 and gate_logit is not None) else None
  kern = make_amd_hc_residual_rmsnorm_kernel(BT, C, D, float(eps), w_is_f16=w_is_f16, inject_stride=inj_stride, inject_off=inject_off, inject_scale=float(inject_scale), n_outs=len(outs_f), gated_out_idx=gated_out_idx if gl_f is not None else -1, sub_out_f16_mask=sub_f16_mask)
  xs_next = UOp.alloc((BT, C, D), dtypes.float32, device=xs_f.device)
  xn_next = UOp.alloc((BT, C, D), dtypes.float32, device=xs_f.device)
  call_args = [xs_next, xn_next, xs_f.uop, *[o.uop for o in outs_f], inj_f.uop, wf.uop]
  if gl_f is not None: call_args.append(gl_f.uop)
  call = kern.call(*call_args)
  if extra_dep is not None:
    xs_u = xs_next.after(call, extra_dep)
    xn_u = xn_next.after(call, extra_dep)
  else:
    xs_u = xs_next.after(call)
    xn_u = xn_next.after(call)
  return Tensor(xs_u).reshape(B, T, C, D), Tensor(xn_u).reshape(B, T, C, D)


# ============================================================================
# 3. Single-pass GatedResidual Mix: (sigmoid(up) * xn).reshape(B,T,C,D).mean(2)
# ============================================================================
@functools.cache
def make_amd_hc_mix_kernel(BT: int, C: int, dim: int) -> UOp:
  lsize = 64
  assert dim % lsize == 0
  n_blk = dim // lsize
  out = UOp.param(0, dtypes.float32, (BT, dim))
  up = UOp.param(1, dtypes.float32, (BT, C, dim))
  xn = UOp.param(2, dtypes.float32, (BT, C, dim))

  bt = UOp.special(BT, "gidx0")
  blk = UOp.special(n_blk, "gidx1")
  tid = UOp.special(lsize, "lidx0")
  d = blk * lsize + tid

  acc = _sigmoid_f32(up[bt, 0, d].load()) * xn[bt, 0, d].load()
  for ci in range(1, C):
    acc = acc + _sigmoid_f32(up[bt, ci, d].load()) * xn[bt, ci, d].load()
  st = out[bt, d].store(acc * UOp.const(1.0 / C, dtypes.float32))
  return st.sink(arg=KernelInfo(f"amd_hc_mix_{BT}x{C}x{dim}", opts_to_apply=()))


def run_amd_hc_mix(up: Tensor, xn: Tensor, count: int, dim: int) -> Tensor:
  B, T = int(up.shape[0]), int(up.shape[1])
  BT = B * T
  up_f = _ensure_contig_f32(up).reshape(BT, count, dim)
  xn_f = _ensure_contig_f32(xn).reshape(BT, count, dim)
  kern = make_amd_hc_mix_kernel(BT, count, dim)
  out = UOp.alloc((BT, dim), dtypes.float32, device=up_f.device)
  return Tensor(out.after(kern.call(out, up_f.uop, xn_f.uop))).reshape(B, T, dim)


# ============================================================================
# 4. Zero-LDS Wave32 MoE Router Top-K=8 + Softmax + VRAM/RAM LUT + Route Log!
# ============================================================================
@functools.cache
def make_amd_moe_router_topk8_kernel(
  BT: int, num_experts: int, k: int, log_rows: int, scale: float = 1.0, write_log: bool = True, pack_ram_route: bool = False
) -> UOp:
  assert num_experts % 32 == 0 and k <= 32
  epl = num_experts // 32

  sel_gpu = UOp.param(0, dtypes.int32, (BT, k))
  sel_ram = UOp.param(1, dtypes.uint32, (2, BT, k)) if pack_ram_route else UOp.param(1, dtypes.int32, (BT, k))
  probs = UOp.param(2, dtypes.float32, (BT, k))
  next_p = 3
  if write_log:
    route_log = UOp.param(next_p, dtypes.int32, (log_rows, k))
    next_p += 1
  logits = UOp.param(next_p, dtypes.float32, (BT, num_experts))
  sm_vram = UOp.param(next_p + 1, dtypes.int32, (num_experts,))
  sm_ram = UOp.param(next_p + 2, dtypes.int32, (num_experts,))

  bt = UOp.special(BT, "gidx0")
  tid = UOp.special(32, "lidx0")

  neg_inf = UOp.const(-3.4028234e38, dtypes.float32)
  vals = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  loaded = UOp.group(*[vals[j].store(logits[bt, tid * epl + j].load()) for j in range(epl)])

  top_v = UOp.alloc((k,), dtypes.float32, addrspace=AddrSpace.REG)
  top_i = UOp.alloc((k,), dtypes.int32, addrspace=AddrSpace.REG)

  cur_v = vals.after(loaded)
  prev_dep = loaded
  for r in range(k):
    mval = cur_v[0].load()
    midx = tid * epl
    for j in range(1, epl):
      vj = cur_v[j].load()
      ij = tid * epl + j
      better = vj > mval
      mval = better.where(vj, mval)
      midx = better.where(ij, midx)

    for m in (16, 8, 4, 2, 1):
      ov = _ds_swizzle_xor_f32(mval, m)
      oi = _ds_swizzle_xor_i32(midx, m)
      better = (ov > mval) | (ov.eq(mval) & (oi < midx))
      mval = better.where(ov, mval)
      midx = better.where(oi, midx)

    slot = k - 1 - r
    stv = top_v.after(prev_dep)[slot].store(mval)
    sti = top_i.after(prev_dep)[slot].store(midx)
    mask_ops = [cur_v[j].store((tid * epl + j).eq(midx).where(neg_inf, cur_v[j].load())) for j in range(epl)]
    prev_dep = UOp.group(stv, sti, *mask_ops)
    cur_v = vals.after(prev_dep)

  tv = top_v.after(prev_dep)
  ti = top_i.after(prev_dep)
  vmax = tv[k - 1].load()
  exps = [((tv[j].load() - vmax) * UOp.const(_LOG2E, dtypes.float32)).exp2() for j in range(k)]
  esum = exps[0]
  for j in range(1, k):
    esum = esum + exps[j]
  inv_esum = esum.reciprocal() * UOp.const(scale, dtypes.float32)

  p_arr = UOp.alloc((k,), dtypes.float32, addrspace=AddrSpace.REG)
  st_p = UOp.group(*[p_arr[j].store(exps[j] * inv_esum) for j in range(k)])
  in_k = tid < k
  safe_t = in_k.where(tid, UOp.const(0, dtypes.int32))
  eid = ti[safe_t].load()
  pv = p_arr.after(st_p)[safe_t].load()
  w_gpu = sel_gpu.flatten().index((bt * k + safe_t).valid(in_k)).store(sm_vram[eid].load())
  w_prb = probs.flatten().index((bt * k + safe_t).valid(in_k)).store(pv)
  if pack_ram_route:
    w_ram0 = sel_ram.flatten().index((bt * k + safe_t).valid(in_k)).store(sm_ram[eid].load().bitcast(dtypes.uint32))
    w_ram1 = sel_ram.flatten().index((UOp.const(BT * k, dtypes.int32) + bt * k + safe_t).valid(in_k)).store(pv.bitcast(dtypes.uint32))
    outs = [w_gpu, w_ram0, w_ram1, w_prb]
  else:
    w_ram = sel_ram.flatten().index((bt * k + safe_t).valid(in_k)).store(sm_ram[eid].load())
    outs = [w_gpu, w_ram, w_prb]
  if write_log:
    w_log = route_log.flatten().index((bt * k + safe_t).valid(in_k)).store(eid)
    outs.append(w_log)
    if log_rows > BT:
      pad_r = UOp.range(log_rows - BT, 0, AxisType.LOOP)
      w_pad = route_log.flatten().index(((UOp.const(BT, dtypes.int32) + pad_r) * k + safe_t).valid(bt.eq(0) & in_k)).store(UOp.const(-1, dtypes.int32)).end(pad_r)
      outs.append(w_pad)

  return UOp.group(*outs).sink(
    arg=KernelInfo(f"amd_moe_router_top{k}_{BT}x{num_experts}_L{log_rows if write_log else 0}{'_pk' if pack_ram_route else ''}", opts_to_apply=())
  )


def run_amd_moe_router_topk8(
  logits: Tensor,
  slot_map_vram: Tensor,
  slot_map_ram: Tensor,
  route_log_tensor: Tensor | None = None,
  scale: float = 1.0,
  k: int = 8,
  pack_ram_route: bool = False,
) -> tuple[Tensor, Tensor, Tensor, UOp | None]:
  B, T, E = (int(s) for s in logits.shape)
  BT = B * T
  lf = _ensure_contig_f32(logits).reshape(BT, E)
  smv = slot_map_vram if slot_map_vram.uop.is_realized else slot_map_vram.contiguous()
  smr = slot_map_ram if slot_map_ram.uop.is_realized else slot_map_ram.contiguous()
  write_log = route_log_tensor is not None
  log_rows = int(route_log_tensor.shape[0]) if (write_log and route_log_tensor.ndim == 2) else (1 if write_log else 0)
  kern = make_amd_moe_router_topk8_kernel(BT, E, k, log_rows, float(scale), write_log=write_log, pack_ram_route=pack_ram_route)
  dev = lf.device
  sel_gpu = UOp.alloc((BT, k), dtypes.int32, device=dev)
  sel_ram = UOp.alloc((2, BT, k), dtypes.uint32, device=dev) if pack_ram_route else UOp.alloc((BT, k), dtypes.int32, device=dev)
  probs = UOp.alloc((BT, k), dtypes.float32, device=dev)
  if write_log:
    log_uop = route_log_tensor.reshape(log_rows, k).uop
    call = kern.call(sel_gpu, sel_ram, probs, log_uop, lf.uop, smv.uop, smr.uop)
    log_done = route_log_tensor.uop.after(call)
  else:
    call = kern.call(sel_gpu, sel_ram, probs, lf.uop, smv.uop, smr.uop)
    log_done = None
  return (
    Tensor(sel_gpu.after(call)).reshape(B, T, k),
    Tensor(sel_ram.after(call)).reshape(2, B, T, k) if pack_ram_route else Tensor(sel_ram.after(call)).reshape(B, T, k),
    Tensor(probs.after(call)).reshape(B, T, k),
    log_done,
  )


# ============================================================================
# 5. Zero-LDS Wave32 GDN Conv1d + SiLU + Q/K L2-Norm/Repeat/Transpose + V Transpose
#    + saved_conv_win + in-place conv_state update!
# ============================================================================
@functools.cache
def make_amd_gdn_conv_qkv_kernel(
  B: int, T: int, K_conv: int, num_k_heads: int, num_v_heads: int, head_dim: int,
  qkv_stride: int, w_is_f16: bool = False, save_win: bool = True, repeat_interleave: bool = False,
) -> UOp:
  assert B == 1 and head_dim % 32 == 0 and num_v_heads % num_k_heads == 0
  hist = K_conv - 1
  win_len = hist + T
  rep = num_v_heads // num_k_heads
  epl = head_dim // 32
  conv_ch = (2 * num_k_heads + num_v_heads) * head_dim
  total_heads = 2 * num_k_heads + num_v_heads
  w_dt = dtypes.float16 if w_is_f16 else dtypes.float32

  q_out = UOp.param(0, dtypes.float32, (B, num_v_heads, T, head_dim))
  k_out = UOp.param(1, dtypes.float32, (B, num_v_heads, T, head_dim))
  v_out = UOp.param(2, dtypes.float32, (B, num_v_heads, T, head_dim))
  conv_state = UOp.param(3, dtypes.float32, (B, hist, conv_ch))
  next_p = 4
  if save_win:
    saved_win = UOp.param(next_p, dtypes.float32, (B, win_len, conv_ch))
    next_p += 1
  qkv_gate = UOp.param(next_p, dtypes.float32, (B, T, qkv_stride))
  w_conv = UOp.param(next_p + 1, w_dt, (conv_ch, K_conv))
  pos_var = UOp.param(next_p + 2, dtypes.int32, (), addrspace=AddrSpace.ALU)

  gh = UOp.special(total_heads, "gidx0")
  tid = UOp.special(32, "lidx0")
  is_init = pos_var.eq(0)

  co = UOp.alloc((T, epl), dtypes.float32, addrspace=AddrSpace.REG)
  ss = UOp.alloc((T,), dtypes.float32, addrspace=AddrSpace.REG)
  init_ss = UOp.group(*[ss[t].store(UOp.const(0.0, dtypes.float32)) for t in range(T)])

  k_reg = UOp.range(epl, 0, AxisType.LOOP)
  d = tid + k_reg * 32
  c = gh * head_dim + d

  # Load old conv_state into REG first, then order conv_state in-place writes strictly AFTER all loads!
  wreg = UOp.alloc((win_len,), dtypes.float32, addrspace=AddrSpace.REG)
  load_ops = []
  for i in range(hist):
    v_i = is_init.where(UOp.const(0.0, dtypes.float32), conv_state[0, i, c].load())
    load_ops.append(wreg[i].store(v_i))
  for t in range(T):
    load_ops.append(wreg[hist + t].store(qkv_gate[0, t, c].load()))
  loaded_w = UOp.group(*load_ops)
  wr = wreg.after(loaded_w)
  wvals = [wr[j].load() for j in range(win_len)]

  side_writes = []
  if save_win:
    for j in range(win_len):
      side_writes.append(saved_win[0, j, c].store(wvals[j]))
  cs_w = conv_state.after(loaded_w)
  for i in range(hist):
    side_writes.append(cs_w[0, i, c].store(wvals[T + i]))

  cw = [w_conv[c, j].load().cast(dtypes.float32) if w_is_f16 else w_conv[c, j].load() for j in range(K_conv)]
  co_ops = []
  ss_ops = []
  cur_ss = ss.after(init_ss)
  for t in range(T):
    acc = wvals[t] * cw[0]
    for j in range(1, K_conv):
      acc = acc + wvals[t + j] * cw[j]
    yv = _silu_f32(acc)
    co_ops.append(co[t, k_reg].store(yv))
    ss_ops.append(cur_ss[t].store(cur_ss[t].load() + yv * yv))

  p1 = UOp.group(*side_writes, *co_ops, *ss_ops).end(k_reg)

  inv_l2 = [(_wave32_sum(ss.after(p1)[t].load()) + UOp.const(1e-6, dtypes.float32)).rsqrt() for t in range(T)]
  q_scale = UOp.const(head_dim ** -0.5, dtypes.float32)

  is_q = gh < num_k_heads
  is_k = (gh >= num_k_heads) & (gh < 2 * num_k_heads)
  is_v = gh >= 2 * num_k_heads
  hq = is_q.where(gh, UOp.const(0, dtypes.int32))
  hk = is_k.where(gh - num_k_heads, UOp.const(0, dtypes.int32))
  hv = is_v.where(gh - 2 * num_k_heads, UOp.const(0, dtypes.int32))

  k2 = UOp.range(epl, 1, AxisType.LOOP)
  d2 = tid + k2 * 32
  out_ops = []
  co_a = co.after(p1)
  for t in range(T):
    yv = co_a[t, k2].load()
    qv = yv * inv_l2[t] * q_scale
    kv = yv * inv_l2[t]
    for r in range(rep):
      qh_dst = (hq * rep + r) if repeat_interleave else (hq + r * num_k_heads)
      kh_dst = (hk * rep + r) if repeat_interleave else (hk + r * num_k_heads)
      out_ops.append(q_out.flatten().index(((qh_dst * T + t) * head_dim + d2).valid(is_q)).store(qv))
      out_ops.append(k_out.flatten().index(((kh_dst * T + t) * head_dim + d2).valid(is_k)).store(kv))
    out_ops.append(v_out.flatten().index(((hv * T + t) * head_dim + d2).valid(is_v)).store(yv))
  p2 = UOp.group(*out_ops).end(k2)
  tag = "f16" if w_is_f16 else "f32"
  ri_tag = "_ri" if repeat_interleave else ""
  return UOp.group(p1, p2).sink(arg=KernelInfo(f"amd_gdn_conv_qkv_T{T}_H{num_v_heads}_{tag}{ri_tag}", opts_to_apply=()))


def run_amd_gdn_conv_qkv(
  qkv_gate: Tensor,
  conv_state: Tensor,
  saved_conv_win: Tensor | None,
  w_conv: Tensor,
  pos: UOp,
  num_k_heads: int,
  num_v_heads: int,
  head_dim: int,
  saved_k: Tensor | None = None,
  saved_v: Tensor | None = None,
  repeat_interleave: bool = False,
) -> tuple[Tensor, Tensor, Tensor, UOp, UOp | None]:
  B, T, stride = (int(s) for s in qkv_gate.shape)
  K_conv = int(w_conv.shape[-1])
  qg_f = _ensure_contig_f32(qkv_gate)
  wf, w_is_f16 = _ensure_contig_w(w_conv.flatten(1))
  save_win = saved_conv_win is not None
  kern = make_amd_gdn_conv_qkv_kernel(B, T, K_conv, num_k_heads, num_v_heads, head_dim, stride, w_is_f16=w_is_f16, save_win=save_win, repeat_interleave=repeat_interleave)
  dev = qg_f.device
  q_buf = UOp.alloc((B, num_v_heads, T, head_dim), dtypes.float32, device=dev)
  k_buf = saved_k.uop if (saved_k is not None and tuple(int(s) for s in saved_k.shape) == (B, num_v_heads, T, head_dim)) else UOp.alloc((B, num_v_heads, T, head_dim), dtypes.float32, device=dev)
  v_buf = saved_v.uop if (saved_v is not None and tuple(int(s) for s in saved_v.shape) == (B, num_v_heads, T, head_dim)) else UOp.alloc((B, num_v_heads, T, head_dim), dtypes.float32, device=dev)
  pos_uop = pos if isinstance(pos, UOp) else UOp.const(int(pos), dtypes.int32)
  if save_win:
    call = kern.call(q_buf, k_buf, v_buf, conv_state.uop, saved_conv_win.uop, qg_f.uop, wf.uop, pos_uop)
    win_done = saved_conv_win.uop.after(call)
  else:
    call = kern.call(q_buf, k_buf, v_buf, conv_state.uop, qg_f.uop, wf.uop, pos_uop)
    win_done = None
  cs_done = conv_state.uop.after(call)
  return (
    Tensor(q_buf.after(call)),
    Tensor(k_buf.after(call)),
    Tensor(v_buf.after(call)),
    cs_done,
    win_done,
  )


# ============================================================================
# 6. Zero-LDS 1-WG Wave32 GDN Beta + Alpha Prep
# ============================================================================
@functools.cache
def make_amd_gdn_ba_kernel(B: int, T: int, H: int, gate_lower_bound: float | None = None, bias_f16: bool = False, a_f16: bool = False) -> UOp:
  assert B == 1 and H <= 64
  lsize = 32 if H <= 32 else 64
  b_dt = dtypes.float16 if bias_f16 else dtypes.float32
  a_dt = dtypes.float16 if a_f16 else dtypes.float32

  beta_out = UOp.param(0, dtypes.float32, (B, H, T))
  alpha_out = UOp.param(1, dtypes.float32, (B, H, T, 1))
  ba = UOp.param(2, dtypes.float32, (B, T, 2 * H))
  dt_bias = UOp.param(3, b_dt, (H,))
  ssm_a = UOp.param(4, a_dt, (H,))

  tid = UOp.special(lsize, "lidx0")
  in_h = tid < H
  h = in_h.where(tid, UOp.const(0, dtypes.int32))
  bv = dt_bias[h].load().cast(dtypes.float32) if bias_f16 else dt_bias[h].load()
  av = ssm_a[h].load().cast(dtypes.float32) if a_f16 else ssm_a[h].load()
  av_abs = (av >= UOp.const(0.0, dtypes.float32)).where(av, -av)

  ops = []
  for t in range(T):
    beta_raw = ba[0, t, h].load()
    alpha_raw = ba[0, t, UOp.const(H, dtypes.int32) + h].load()
    g = alpha_raw + bv
    if gate_lower_bound is None:
      log_a = _softplus_f32(g) * av
    else:
      log_a = _sigmoid_f32(g * av_abs) * UOp.const(gate_lower_bound, dtypes.float32)
    alpha_val = (log_a * UOp.const(_LOG2E, dtypes.float32)).exp2()
    ops.append(beta_out.flatten().index((h * T + t).valid(in_h)).store(_sigmoid_f32(beta_raw)))
    ops.append(alpha_out.flatten().index((h * T + t).valid(in_h)).store(alpha_val))
  return UOp.group(*ops).sink(arg=KernelInfo(f"amd_gdn_ba_T{T}_H{H}", opts_to_apply=()))


def run_amd_gdn_ba(
  ba: Tensor, dt_bias: Tensor, ssm_a: Tensor, gate_lower_bound: float | None = None,
  saved_beta: Tensor | None = None, saved_alpha: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
  B, T, twoH = (int(s) for s in ba.shape)
  H = twoH // 2
  baf = _ensure_contig_f32(ba)
  bf, b_f16 = _ensure_contig_w(dt_bias.flatten())
  af, a_f16 = _ensure_contig_w(ssm_a.flatten())
  kern = make_amd_gdn_ba_kernel(B, T, H, gate_lower_bound, bias_f16=b_f16, a_f16=a_f16)
  dev = baf.device
  b_buf = saved_beta.uop if (saved_beta is not None and tuple(int(s) for s in saved_beta.shape) == (B, H, T)) else UOp.alloc((B, H, T), dtypes.float32, device=dev)
  a_buf = saved_alpha.uop if (saved_alpha is not None and tuple(int(s) for s in saved_alpha.shape) == (B, H, T, 1)) else UOp.alloc((B, H, T, 1), dtypes.float32, device=dev)
  call = kern.call(b_buf, a_buf, baf.uop, bf.uop, af.uop)
  return Tensor(b_buf.after(call)), Tensor(a_buf.after(call))


# ============================================================================
# 7. Zero-LDS Wave32 GDN SSM Norm + Out-Gate + Transpose
# ============================================================================
@functools.cache
def make_amd_ssm_norm_gate_kernel(
  B: int, T: int, H: int, Dv: int, gate_stride: int, gate_offset: int, eps: float, silu_gate: bool = False, w_is_f16: bool = False
) -> UOp:
  lsize = 32
  assert Dv % lsize == 0
  epl = Dv // lsize
  w_dt = dtypes.float16 if w_is_f16 else dtypes.float32

  out = UOp.param(0, dtypes.float32, (B * T, H, Dv))
  core = UOp.param(1, dtypes.float32, (B, H, T, Dv))
  w = UOp.param(2, w_dt, (Dv,))
  qkv_gate = UOp.param(3, dtypes.float32, (B * T, gate_stride))

  g_bt = UOp.special(B * T, "gidx0")
  g_h = UOp.special(H, "gidx1")
  tid = UOp.special(lsize, "lidx0")
  b_idx = g_bt // T if B > 1 else UOp.const(0, dtypes.int32)
  t_idx = g_bt % T if B > 1 else g_bt

  vals = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  init_acc = acc[0].store(UOp.const(0.0, dtypes.float32))

  k = UOp.range(epl, 0, AxisType.LOOP)
  d = tid + k * lsize
  cv = core[b_idx, g_h, t_idx, d].load()
  st_v = vals[k].store(cv)
  st_a = acc.after(init_acc)[0].store(acc.after(init_acc)[0].load() + cv * cv)
  p1 = UOp.group(st_v, st_a).end(k)

  total_ss = _wave32_sum(acc.after(p1)[0].load())
  inv_rms = (total_ss * UOp.const(1.0 / Dv, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  k2 = UOp.range(epl, 1, AxisType.LOOP)
  d2 = tid + k2 * lsize
  wv = w[d2].load()
  if w_is_f16: wv = wv.cast(dtypes.float32)
  gv = qkv_gate[g_bt, UOp.const(gate_offset, dtypes.int32) + g_h * Dv + d2].load()
  sig = _sigmoid_f32(gv)
  g_act = (gv * sig) if silu_gate else sig
  st_out = out[g_bt, g_h, d2].store(vals.after(p1)[k2].load() * inv_rms * wv * g_act).end(k2)
  tag = "f16" if w_is_f16 else "f32"
  return st_out.sink(arg=KernelInfo(f"amd_ssm_norm_gate_{B*T}x{H}x{Dv}_{tag}", opts_to_apply=()))


def run_amd_ssm_norm_gate(
  core_bhtd: Tensor, weight: Tensor, qkv_gate_btC: Tensor, gate_offset: int, eps: float, silu_gate: bool = False
) -> Tensor:
  B, H, T, Dv = (int(s) for s in core_bhtd.shape)
  gate_stride = int(qkv_gate_btC.shape[-1])
  cf = _ensure_contig_f32(core_bhtd)
  qf = _ensure_contig_f32(qkv_gate_btC).reshape(B * T, gate_stride)
  wf, w_is_f16 = _ensure_contig_w(weight)
  wf = wf.reshape(Dv,)
  kern = make_amd_ssm_norm_gate_kernel(B, T, H, Dv, gate_stride, gate_offset, float(eps), silu_gate=silu_gate, w_is_f16=w_is_f16)
  out = UOp.alloc((B * T, H, Dv), dtypes.float32, device=cf.device)
  return Tensor(out.after(kern.call(out, cf.uop, wf.uop, qf.uop))).reshape(B, T, H * Dv)



# ============================================================================
# 7. Fused RDNA3 Gated DeltaNet + Non-Temporal saved_S Snapshot (-29x E_4096_32_4!)
# ============================================================================
@functools.cache
def _gen_rdna3_gated_delta_snap(H: int, T: int, Dv: int, Dk: int, nt_snap: bool = True) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  assert Dv % 4 == 0 and Dk == 128 and T in (1, 2, 3, 4, 5, 6, 7, 8)
  v_tiles = Dv // 4
  kname = f"rdna3_gated_delta_snap_H{H}_T{T}_Dv{Dv}_Dk{Dk}{'_nt' if nt_snap else ''}"
  snap_st = (
    """  __builtin_nontemporal_store(s0, (float4*)(saved_S + s_base));
  __builtin_nontemporal_store(s1, (float4*)(saved_S + s_base + 128));
  __builtin_nontemporal_store(s2, (float4*)(saved_S + s_base + 256));
  __builtin_nontemporal_store(s3, (float4*)(saved_S + s_base + 384));"""
    if nt_snap else
    """  *((float4*)(saved_S + s_base))       = s0;
  *((float4*)(saved_S + s_base + 128)) = s1;
  *((float4*)(saved_S + s_base + 256)) = s2;
  *((float4*)(saved_S + s_base + 384)) = s3;"""
  )
  src = f"""
typedef long unsigned int size_t;
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
typedef float float4 __attribute__((ext_vector_type(4)));

static inline __attribute__((device)) float wave32_sum_f32(float x) {{
  int xi = __builtin_bit_cast(int, x);
  xi = __builtin_bit_cast(int, x + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f)));
  return __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
}}

extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    float* __restrict__ out,
    float* __restrict__ state,
    float* __restrict__ saved_S,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const int start_pos) {{
  int v_tile = (int)__ockl_get_group_id(0);
  int head   = (int)__ockl_get_group_id(1);
  int lane   = (int)__ockl_get_local_id(0);
  int k_off  = lane << 2;
  int s_base = (head << 14) + (v_tile << 9) + k_off;

  float4 s0 = *((const float4*)(state + s_base));
  float4 s1 = *((const float4*)(state + s_base + 128));
  float4 s2 = *((const float4*)(state + s_base + 256));
  float4 s3 = *((const float4*)(state + s_base + 384));
  if (start_pos == 0) {{
    s0 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s1 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s2 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s3 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
  }}
{snap_st}

  int h_t_base = head * ({T} * 128);
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    int ht = head * {T} + t;
    float b = beta[ht];
    float a = alpha[ht];
    int qk_off = h_t_base + t * 128 + k_off;
    float4 qv = *((const float4*)(q + qk_off));
    float4 kv = *((const float4*)(k + qk_off));
    int vo_off = h_t_base + t * 128 + (v_tile << 2);
    float4 vv = *((const float4*)(v + vo_off));

    float q0 = wave32_sum_f32((s0.x*qv.x + s0.y*qv.y + s0.z*qv.z + s0.w*qv.w) * a);
    float k0 = wave32_sum_f32((s0.x*kv.x + s0.y*kv.y + s0.z*kv.z + s0.w*kv.w) * a);
    float q1 = wave32_sum_f32((s1.x*qv.x + s1.y*qv.y + s1.z*qv.z + s1.w*qv.w) * a);
    float k1 = wave32_sum_f32((s1.x*kv.x + s1.y*kv.y + s1.z*kv.z + s1.w*kv.w) * a);
    float q2 = wave32_sum_f32((s2.x*qv.x + s2.y*qv.y + s2.z*qv.z + s2.w*qv.w) * a);
    float k2 = wave32_sum_f32((s2.x*kv.x + s2.y*kv.y + s2.z*kv.z + s2.w*kv.w) * a);
    float q3 = wave32_sum_f32((s3.x*qv.x + s3.y*qv.y + s3.z*qv.z + s3.w*qv.w) * a);
    float k3 = wave32_sum_f32((s3.x*kv.x + s3.y*kv.y + s3.z*kv.z + s3.w*kv.w) * a);
    float qk = wave32_sum_f32(kv.x*qv.x + kv.y*qv.y + kv.z*qv.z + kv.w*qv.w);

    float d0 = (vv.x - k0) * b;
    float d1 = (vv.y - k1) * b;
    float d2 = (vv.z - k2) * b;
    float d3 = (vv.w - k3) * b;

    s0 = s0 * a + kv * d0;
    s1 = s1 * a + kv * d1;
    s2 = s2 * a + kv * d2;
    s3 = s3 * a + kv * d3;

    if (lane == 0) {{
      *((float4*)(out + vo_off)) = (float4){{q0 + d0*qk, q1 + d1*qk, q2 + d2*qk, q3 + d3*qk}};
    }}
  }}
  *((float4*)(state + s_base))       = s0;
  *((float4*)(state + s_base + 128)) = s1;
  *((float4*)(state + s_base + 256)) = s2;
  *((float4*)(state + s_base + 384)) = s3;
}}
"""
  return src, (v_tiles, H, 1), (32, 1, 1), kname


def run_amd_gated_delta_snap(
  q: Tensor, k: Tensor, v: Tensor, beta: Tensor, alpha: Tensor,
  state: Tensor, saved_S: Tensor, pos: UOp | int, *, nt_snap: bool = True,
) -> Tensor:
  """Single-pass RDNA3 GDN update + non-temporal saved_S snapshot (replaces E_4096_32_4 + gated_delta_scalar)."""
  from tinygrad.uop.ops import ProgramInfo
  B, H, T, Dv = (int(s) for s in q.shape)
  Dk = int(k.shape[-1])
  assert B == 1 and Dv == int(v.shape[-1]) and Dk == 128 and int(alpha.shape[-1]) == 1 and T in (1, 2, 3, 4, 5, 6, 7, 8)
  qf, kf, vf = _ensure_contig_f32(q), _ensure_contig_f32(k), _ensure_contig_f32(v)
  bf, af = _ensure_contig_f32(beta), _ensure_contig_f32(alpha)
  src, gsize, lsize, kname = _gen_rdna3_gated_delta_snap(H, T, Dv, Dk, nt_snap=nt_snap)
  pos_uop = pos if isinstance(pos, UOp) else UOp.const(int(pos), dtypes.int32)
  out_u = UOp.alloc((1, H, T, Dv), dtypes.float32, device=qf.device)
  raw_p = (
    UOp.param(0, dtypes.float32, (1, H, T, Dv)),
    UOp.param(1, dtypes.float32, (1, H, Dv, Dk)),
    UOp.param(2, dtypes.float32, (1, H, Dv, Dk)),
    UOp.param(3, dtypes.float32, (1, H, T, Dk)),
    UOp.param(4, dtypes.float32, (1, H, T, Dk)),
    UOp.param(5, dtypes.float32, (1, H, T, Dv)),
    UOp.param(6, dtypes.float32, (1, H, T)),
    UOp.param(7, dtypes.float32, (1, H, T, 1)),
    UOp.param(8, dtypes.int32, (), addrspace=AddrSpace.ALU),
  )
  all_p = tuple(p.base for p in raw_p)
  sink = UOp.sink(*all_p, arg=KernelInfo(kname))
  pinfo = ProgramInfo(
    global_size=gsize, local_size=lsize,
    params=all_p, globals=(0, 1, 2, 3, 4, 5, 6, 7),
    outs=(0, 1, 2), ins=(1, 3, 4, 5, 6, 7),
  )
  prg = UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)
  call = prg.call(out_u, state.uop, saved_S.uop, qf.uop, kf.uop, vf.uop, bf.uop, af.uop, pos_uop)
  return Tensor(out_u.after(call))




@functools.cache
def _gen_rdna3_gated_delta_snap_ba(
  H: int, T: int, Dv: int, Dk: int,
  *, nt_snap: bool = True, gate_lower_bound: float | None = None,
  bias_f16: bool = False, a_f16: bool = False, save_ba: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Fused RDNA3 GDN update + non-temporal saved_S snapshot + fused beta/alpha prep (-30x amd_gdn_ba!)."""
  assert Dv % 4 == 0 and Dk == 128 and T in (1, 2, 3, 4, 5, 6, 7, 8)
  v_tiles = Dv // 4
  b_ct = "_Float16" if bias_f16 else "float"
  a_ct = "_Float16" if a_f16 else "float"
  lb_tag = "" if gate_lower_bound is None else f"_lb{abs(gate_lower_bound):.3f}".replace(".", "p")
  dt_tag = f"_{'h' if bias_f16 else 'f'}{'h' if a_f16 else 'f'}"
  sb_tag = "_sba" if save_ba else ""
  kname = f"rdna3_gated_delta_snap_ba_H{H}_T{T}_Dv{Dv}_Dk{Dk}{'_nt' if nt_snap else ''}{lb_tag}{dt_tag}{sb_tag}"
  snap_st = (
    """  __builtin_nontemporal_store(s0, (float4*)(saved_S + s_base));
  __builtin_nontemporal_store(s1, (float4*)(saved_S + s_base + 128));
  __builtin_nontemporal_store(s2, (float4*)(saved_S + s_base + 256));
  __builtin_nontemporal_store(s3, (float4*)(saved_S + s_base + 384));"""
    if nt_snap else
    """  *((float4*)(saved_S + s_base))       = s0;
  *((float4*)(saved_S + s_base + 128)) = s1;
  *((float4*)(saved_S + s_base + 256)) = s2;
  *((float4*)(saved_S + s_base + 384)) = s3;"""
  )
  if gate_lower_bound is None:
    alpha_expr = """float g = ba[t * (2 * H_DIM) + H_DIM + head] + bv;
    float sp = (g > 20.0f) ? g : (__builtin_log2f(1.0f + __builtin_exp2f(1.4426950408889634f * g)) * 0.6931471805599453f);
    float a = __builtin_exp2f(sp * av * 1.4426950408889634f);"""
  else:
    lb_lit = f"{float(gate_lower_bound):.9e}f"
    alpha_expr = f"""float g = ba[t * (2 * H_DIM) + H_DIM + head] + bv;
    float av_abs = (av >= 0.0f) ? av : -av;
    float log_a = fast_sig(g * av_abs) * {lb_lit};
    float a = __builtin_exp2f(log_a * 1.4426950408889634f);"""
  sb_params = (
    ",\n    float* __restrict__ saved_beta,\n    float* __restrict__ saved_alpha"
    if save_ba else ""
  )
  sb_store = (
    f"\n    if (v_tile == 0 && lane == 0) {{ saved_beta[head * {T} + t] = b; saved_alpha[head * {T} + t] = a; }}"
    if save_ba else ""
  )
  src = f"""
typedef long unsigned int size_t;
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
typedef float float4 __attribute__((ext_vector_type(4)));
#define H_DIM {H}

static inline __attribute__((device)) float wave32_sum_f32(float x) {{
  int xi = __builtin_bit_cast(int, x);
  xi = __builtin_bit_cast(int, x + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f)));
  return __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
}}
static inline __attribute__((device)) float fast_sig(float x) {{
  return __builtin_amdgcn_rcpf(1.0f + __builtin_exp2f(-1.4426950408889634f * x));
}}

extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    float* __restrict__ out,
    float* __restrict__ state,
    float* __restrict__ saved_S{sb_params},
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ ba,
    const {b_ct}* __restrict__ dt_bias,
    const {a_ct}* __restrict__ ssm_a,
    const int start_pos) {{
  int v_tile = (int)__ockl_get_group_id(0);
  int head   = (int)__ockl_get_group_id(1);
  int lane   = (int)__ockl_get_local_id(0);
  int k_off  = lane << 2;
  int s_base = (head << 14) + (v_tile << 9) + k_off;

  float4 s0 = *((const float4*)(state + s_base));
  float4 s1 = *((const float4*)(state + s_base + 128));
  float4 s2 = *((const float4*)(state + s_base + 256));
  float4 s3 = *((const float4*)(state + s_base + 384));
  if (start_pos == 0) {{
    s0 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s1 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s2 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
    s3 = (float4){{0.0f, 0.0f, 0.0f, 0.0f}};
  }}
{snap_st}

  float bv = (float)dt_bias[head];
  float av = (float)ssm_a[head];
  int h_t_base = head * ({T} * 128);
  #pragma unroll
  for (int t = 0; t < {T}; t++) {{
    float b = fast_sig(ba[t * (2 * H_DIM) + head]);
    {alpha_expr}{sb_store}
    int qk_off = h_t_base + t * 128 + k_off;
    float4 qv = *((const float4*)(q + qk_off));
    float4 kv = *((const float4*)(k + qk_off));
    int vo_off = h_t_base + t * 128 + (v_tile << 2);
    float4 vv = *((const float4*)(v + vo_off));

    float q0 = wave32_sum_f32((s0.x*qv.x + s0.y*qv.y + s0.z*qv.z + s0.w*qv.w) * a);
    float k0 = wave32_sum_f32((s0.x*kv.x + s0.y*kv.y + s0.z*kv.z + s0.w*kv.w) * a);
    float q1 = wave32_sum_f32((s1.x*qv.x + s1.y*qv.y + s1.z*qv.z + s1.w*qv.w) * a);
    float k1 = wave32_sum_f32((s1.x*kv.x + s1.y*kv.y + s1.z*kv.z + s1.w*kv.w) * a);
    float q2 = wave32_sum_f32((s2.x*qv.x + s2.y*qv.y + s2.z*qv.z + s2.w*qv.w) * a);
    float k2 = wave32_sum_f32((s2.x*kv.x + s2.y*kv.y + s2.z*kv.z + s2.w*kv.w) * a);
    float q3 = wave32_sum_f32((s3.x*qv.x + s3.y*qv.y + s3.z*qv.z + s3.w*qv.w) * a);
    float k3 = wave32_sum_f32((s3.x*kv.x + s3.y*kv.y + s3.z*kv.z + s3.w*kv.w) * a);
    float qk = wave32_sum_f32(kv.x*qv.x + kv.y*qv.y + kv.z*qv.z + kv.w*qv.w);

    float d0 = (vv.x - k0) * b;
    float d1 = (vv.y - k1) * b;
    float d2 = (vv.z - k2) * b;
    float d3 = (vv.w - k3) * b;

    s0 = s0 * a + kv * d0;
    s1 = s1 * a + kv * d1;
    s2 = s2 * a + kv * d2;
    s3 = s3 * a + kv * d3;

    if (lane == 0) {{
      *((float4*)(out + vo_off)) = (float4){{q0 + d0*qk, q1 + d1*qk, q2 + d2*qk, q3 + d3*qk}};
    }}
  }}
  *((float4*)(state + s_base))       = s0;
  *((float4*)(state + s_base + 128)) = s1;
  *((float4*)(state + s_base + 256)) = s2;
  *((float4*)(state + s_base + 384)) = s3;
}}
"""
  return src, (v_tiles, H, 1), (32, 1, 1), kname


def run_amd_gated_delta_snap_ba(
  q: Tensor, k: Tensor, v: Tensor, ba: Tensor, dt_bias: Tensor, ssm_a: Tensor,
  state: Tensor, saved_S: Tensor, pos: UOp | int,
  *, gate_lower_bound: float | None = None,
  saved_beta: Tensor | None = None, saved_alpha: Tensor | None = None,
  nt_snap: bool = True,
) -> Tensor:
  """Single-pass RDNA3 GDN update + non-temporal saved_S snapshot + fused beta/alpha prep (-30x amd_gdn_ba!)."""
  from tinygrad.uop.ops import ProgramInfo
  B, H, T, Dv = (int(s) for s in q.shape)
  Dk = int(k.shape[-1])
  assert B == 1 and Dv == int(v.shape[-1]) and Dk == 128 and T in (1, 2, 3, 4, 5, 6, 7, 8)
  qf, kf, vf = _ensure_contig_f32(q), _ensure_contig_f32(k), _ensure_contig_f32(v)
  baf = _ensure_contig_f32(ba)
  bf, b_f16 = _ensure_contig_w(dt_bias.flatten())
  af, a_f16 = _ensure_contig_w(ssm_a.flatten())
  save_ba = (
    saved_beta is not None and saved_alpha is not None
    and tuple(int(s) for s in saved_beta.shape) == (B, H, T)
    and tuple(int(s) for s in saved_alpha.shape) == (B, H, T, 1)
  )
  src, gsize, lsize, kname = _gen_rdna3_gated_delta_snap_ba(
    H, T, Dv, Dk, nt_snap=nt_snap, gate_lower_bound=gate_lower_bound,
    bias_f16=b_f16, a_f16=a_f16, save_ba=save_ba,
  )
  pos_uop = pos if isinstance(pos, UOp) else UOp.const(int(pos), dtypes.int32)
  out_u = UOp.alloc((1, H, T, Dv), dtypes.float32, device=qf.device)
  b_dt = dtypes.float16 if b_f16 else dtypes.float32
  a_dt = dtypes.float16 if a_f16 else dtypes.float32
  if save_ba:
    raw_p = (
      UOp.param(0, dtypes.float32, (1, H, T, Dv)),
      UOp.param(1, dtypes.float32, (1, H, Dv, Dk)),
      UOp.param(2, dtypes.float32, (1, H, Dv, Dk)),
      UOp.param(3, dtypes.float32, (1, H, T)),
      UOp.param(4, dtypes.float32, (1, H, T, 1)),
      UOp.param(5, dtypes.float32, (1, H, T, Dk)),
      UOp.param(6, dtypes.float32, (1, H, T, Dk)),
      UOp.param(7, dtypes.float32, (1, H, T, Dv)),
      UOp.param(8, dtypes.float32, (1, T, 2 * H)),
      UOp.param(9, b_dt, (H,)),
      UOp.param(10, a_dt, (H,)),
      UOp.param(11, dtypes.int32, (), addrspace=AddrSpace.ALU),
    )
    all_p = tuple(p.base for p in raw_p)
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize, params=all_p,
      globals=tuple(range(11)), outs=(0, 1, 2, 3, 4), ins=(1, 5, 6, 7, 8, 9, 10),
    )
    call_args = (out_u, state.uop, saved_S.uop, saved_beta.uop, saved_alpha.uop, qf.uop, kf.uop, vf.uop, baf.uop, bf.uop, af.uop, pos_uop)
  else:
    raw_p = (
      UOp.param(0, dtypes.float32, (1, H, T, Dv)),
      UOp.param(1, dtypes.float32, (1, H, Dv, Dk)),
      UOp.param(2, dtypes.float32, (1, H, Dv, Dk)),
      UOp.param(3, dtypes.float32, (1, H, T, Dk)),
      UOp.param(4, dtypes.float32, (1, H, T, Dk)),
      UOp.param(5, dtypes.float32, (1, H, T, Dv)),
      UOp.param(6, dtypes.float32, (1, T, 2 * H)),
      UOp.param(7, b_dt, (H,)),
      UOp.param(8, a_dt, (H,)),
      UOp.param(9, dtypes.int32, (), addrspace=AddrSpace.ALU),
    )
    all_p = tuple(p.base for p in raw_p)
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize, params=all_p,
      globals=tuple(range(9)), outs=(0, 1, 2), ins=(1, 3, 4, 5, 6, 7, 8),
    )
    call_args = (out_u, state.uop, saved_S.uop, qf.uop, kf.uop, vf.uop, baf.uop, bf.uop, af.uop, pos_uop)
  sink = UOp.sink(*all_p, arg=KernelInfo(kname))
  prg = UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)
  call = prg.call(*call_args)
  return Tensor(out_u.after(call))


# ============================================================================
# 8. Fused RDNA3 Gated DeltaNet + Conv Rewind (302 -> 31 dispatches, -60 MiB!)
#    Reads saved_S directly (non-temporal) + updates recurrent_state & conv_state
#    in ONE Wave32 launch per layer (0B scratch spill, 0B LDS, 0 intermediate buffers!).
# ============================================================================
@functools.cache
def _gen_rdna3_gated_delta_rewind(
  H: int, n_keep: int, T_max: int, Dv: int, Dk: int, hist: int, C: int,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  assert Dv % 4 == 0 and Dk == 128 and 1 <= n_keep <= T_max <= 8 and hist >= 1 and C >= 1
  v_tiles = Dv // 4
  tot_threads = v_tiles * H * 32
  conv_elems = hist * C
  conv_off = n_keep * C
  kname = f"rdna3_gated_delta_rewind_H{H}_nk{n_keep}_T{T_max}_Dv{Dv}_Dk{Dk}_hc{hist}x{C}"
  src = f"""
typedef long unsigned int size_t;
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
typedef float float4 __attribute__((ext_vector_type(4)));

static inline __attribute__((device)) float wave32_sum_f32(float x) {{
  int xi = __builtin_bit_cast(int, x);
  xi = __builtin_bit_cast(int, x + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f)));
  return __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
}}

extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) {kname}(
    float* __restrict__ state,
    float* __restrict__ conv_state,
    const float* __restrict__ saved_S,
    const float* __restrict__ saved_cw,
    const float* __restrict__ saved_k,
    const float* __restrict__ saved_v,
    const float* __restrict__ saved_beta,
    const float* __restrict__ saved_alpha) {{
  int v_tile = (int)__ockl_get_group_id(0);
  int head   = (int)__ockl_get_group_id(1);
  int lane   = (int)__ockl_get_local_id(0);

  // Piggyback conv_state rewind in the same launch (0 extra dispatches/barriers!)
  int gid = (head * {v_tiles} + v_tile) * 32 + lane;
  for (int i = gid; i < {conv_elems}; i += {tot_threads}) {{
    conv_state[i] = saved_cw[{conv_off} + i];
  }}

  int k_off  = lane << 2;
  int s_base = (head << 14) + (v_tile << 9) + k_off;
  float4 s0 = __builtin_nontemporal_load((const float4*)(saved_S + s_base));
  float4 s1 = __builtin_nontemporal_load((const float4*)(saved_S + s_base + 128));
  float4 s2 = __builtin_nontemporal_load((const float4*)(saved_S + s_base + 256));
  float4 s3 = __builtin_nontemporal_load((const float4*)(saved_S + s_base + 384));

  int h_t_base = head * ({T_max} * 128);
  #pragma unroll
  for (int t = 0; t < {n_keep}; t++) {{
    int ht = head * {T_max} + t;
    float b = saved_beta[ht];
    float a = saved_alpha[ht];
    int k_idx = h_t_base + t * 128 + k_off;
    float4 kv = *((const float4*)(saved_k + k_idx));
    int v_idx = h_t_base + t * 128 + (v_tile << 2);
    float4 vv = *((const float4*)(saved_v + v_idx));

    float k0 = wave32_sum_f32((s0.x*kv.x + s0.y*kv.y + s0.z*kv.z + s0.w*kv.w) * a);
    float k1 = wave32_sum_f32((s1.x*kv.x + s1.y*kv.y + s1.z*kv.z + s1.w*kv.w) * a);
    float k2 = wave32_sum_f32((s2.x*kv.x + s2.y*kv.y + s2.z*kv.z + s2.w*kv.w) * a);
    float k3 = wave32_sum_f32((s3.x*kv.x + s3.y*kv.y + s3.z*kv.z + s3.w*kv.w) * a);

    float d0 = (vv.x - k0) * b;
    float d1 = (vv.y - k1) * b;
    float d2 = (vv.z - k2) * b;
    float d3 = (vv.w - k3) * b;

    s0 = s0 * a + kv * d0;
    s1 = s1 * a + kv * d1;
    s2 = s2 * a + kv * d2;
    s3 = s3 * a + kv * d3;
  }}

  *((float4*)(state + s_base))       = s0;
  *((float4*)(state + s_base + 128)) = s1;
  *((float4*)(state + s_base + 256)) = s2;
  *((float4*)(state + s_base + 384)) = s3;
}}
"""
  return src, (v_tiles, H, 1), (32, 1, 1), kname


def run_amd_gated_delta_rewind(
  rec_state: Tensor,
  conv_state: Tensor,
  saved_S: Tensor,
  saved_conv_win: Tensor,
  saved_k: Tensor,
  saved_v: Tensor,
  saved_beta: Tensor,
  saved_alpha: Tensor,
  n_keep: int,
) -> UOp:
  """Single-pass RDNA3 GDN+conv rewind directly from saved_S -> rec_state (returns call UOp; 0 temp bufs!)."""
  from tinygrad.uop.ops import ProgramInfo
  B, H, Dv, Dk = (int(s) for s in rec_state.shape)
  T_max = int(saved_k.shape[2])
  hist, C = int(conv_state.shape[1]), int(conv_state.shape[2])
  assert B == 1 and Dk == 128 and Dv % 4 == 0 and int(saved_alpha.shape[-1]) == 1 and 1 <= n_keep <= T_max <= 8
  src, gsize, lsize, kname = _gen_rdna3_gated_delta_rewind(H, n_keep, T_max, Dv, Dk, hist, C)
  raw_p = (
    UOp.param(0, dtypes.float32, (1, H, Dv, Dk)),
    UOp.param(1, dtypes.float32, (1, hist, C)),
    UOp.param(2, dtypes.float32, (1, H, Dv, Dk)),
    UOp.param(3, dtypes.float32, (1, hist + T_max, C)),
    UOp.param(4, dtypes.float32, (1, H, T_max, Dk)),
    UOp.param(5, dtypes.float32, (1, H, T_max, Dv)),
    UOp.param(6, dtypes.float32, (1, H, T_max)),
    UOp.param(7, dtypes.float32, (1, H, T_max, 1)),
  )
  all_p = tuple(p.base for p in raw_p)
  sink = UOp.sink(*all_p, arg=KernelInfo(kname))
  pinfo = ProgramInfo(
    global_size=gsize, local_size=lsize,
    params=all_p, globals=(0, 1, 2, 3, 4, 5, 6, 7),
    outs=(0, 1), ins=(2, 3, 4, 5, 6, 7),
  )
  prg = UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)
  return prg.call(
    rec_state.uop, conv_state.uop, saved_S.uop, saved_conv_win.uop,
    saved_k.uop, saved_v.uop, saved_beta.uop, saved_alpha.uop,
  )



# =============================================================================
# 9. RDNA3 QSA Micro-Fusions (Win #3a & #3b):
#    - amd_qsa_qk_norm_rope_kv : fuses Q/K RMSNorm + RoPE + FP16 cast + cache_kv store (5 -> 1!)
#    - amd_qsa_idx_prep        : fuses iq RMSNorm+RoPE + cache_kg store + pool mean + k_norm+RoPE + cache_kp store (6 -> 1 / 4 -> 1!)
#    Zero LDS, zero shuffle for RoPE, 0B scratch spill, direct raw GGUF u8/f32 norm weight binding!
# =============================================================================

def _unwrap_norm_weight_f32_or_u8(w: Tensor, D: int) -> tuple[Tensor, bool]:
  """Unwrap raw GGUF BITCAST(BUFFER(u8, D*4), f32) -> (Tensor(u8_buf), True) so 0 casts & 0 init_const!"""
  u = w.uop
  if u.dtype == dtypes.float32:
    cur = u
    while cur.op in (Ops.RESHAPE, Ops.EXPAND, Ops.BITCAST):
      if cur.op is Ops.BITCAST and cur.src[0].dtype == dtypes.uint8:
        raw = cur.src[0]
        while raw.op is Ops.RESHAPE:
          raw = raw.src[0]
        if raw.op is Ops.BUFFER and int(raw.numel()) == D * 4:
          return Tensor(raw), True
      cur = cur.src[0]
  return w.float().reshape(D).contiguous(), False


def _split_sp_i32(start_pos, N_phys: int) -> tuple[UOp, int]:
  pos_off = 0
  cur = start_pos
  if isinstance(cur, UOp) and cur.op is Ops.ADD and len(cur.src) == 2:
    a, b = cur.src
    if b.op is Ops.CONST:
      cur, pos_off = a, int(b.arg)
    elif a.op is Ops.CONST:
      cur, pos_off = b, int(a.arg)
  if isinstance(cur, UOp):
    if cur.op is Ops.CONST:
      return UOp.variable("start_pos", 0, max(N_phys, 1)).bind(int(cur.arg)), pos_off
    return cur, pos_off
  return UOp.variable("start_pos", 0, max(N_phys, 1)).bind(int(cur)), pos_off


def _qsa_microfuse_enabled() -> bool:
  import os
  return os.environ.get("RDNA3_QSA_MICROFUSE", "1") != "0"


def _qsa_rope_supported(D: int, rope_dim: int, freqs_dim: int, rope_interleave: bool) -> bool:
  if D < 32 or D > 512 or D % 32 != 0:
    return False
  if freqs_dim <= 0 or freqs_dim % 2 != 0:
    return False
  rot_dim = min(rope_dim, freqs_dim)
  if rot_dim != freqs_dim or rot_dim > D:
    return False
  half_r = rot_dim // 2
  return (rot_dim % 64 == 0) if rope_interleave else (half_r % 32 == 0)


def can_amd_qsa_qk_norm_rope_kv(
  device, H: int, H_KV: int, T_q, T, D: int, rope_dim: int, freqs_dim: int, rope_interleave: bool,
) -> bool:
  if not _qsa_microfuse_enabled():
    return False
  if not isinstance(device, str) or not (device.startswith("AMD") or device.startswith("NULL")):
    return False
  if not (isinstance(T, int) and isinstance(T_q, int) and 1 <= T_q <= T <= 8):
    return False
  if not _qsa_rope_supported(D, rope_dim, freqs_dim, rope_interleave):
    return False
  try:
    from tinygrad import Device
    tgt = str(Device.target_for(device)).lower()
    return ("gfx11" in tgt) or ("gfx12" in tgt) or ("(11," in tgt) or ("(12," in tgt)
  except Exception:
    return False


def _gen_rope_block_cpp(D: int, freqs_dim: int, rope_interleave: bool) -> tuple[str, str, str, str]:
  """Return (d_expr, load_body, rope_body, store_d_expr) for zero-LDS in-register Wave32 RoPE."""
  kDPL = D // 32
  half_r = freqs_dim // 2
  if not rope_interleave:
    half_k = half_r // 32
    d_expr = "k * 32 + lane"
    rope_body = f"""
    const float* fr = freqs + (size_t)pos * {freqs_dim};
    #pragma unroll
    for (int k = 0; k < {half_k}; ++k) {{
      const int fi = k * 32 + lane;
      const float c = fr[fi];
      const float s = fr[fi + {half_r}];
      const float a = v[k];
      const float b = v[k + {half_k}];
      v[k]          = a * c - b * s;
      v[k + {half_k}] = b * c + a * s;
    }}"""
    return d_expr, "", rope_body, d_expr
  else:
    rot_pairs = freqs_dim // 64
    d_expr = "(k >> 1) * 64 + lane * 2 + (k & 1)"
    rope_body = f"""
    const float* fr = freqs + (size_t)pos * {freqs_dim};
    #pragma unroll
    for (int p = 0; p < {rot_pairs}; ++p) {{
      const int fi = p * 32 + lane;
      const float c = fr[fi];
      const float s = fr[fi + {half_r}];
      const float a = v[2 * p];
      const float b = v[2 * p + 1];
      v[2 * p]     = a * c - b * s;
      v[2 * p + 1] = b * c + a * s;
    }}"""
    return d_expr, "", rope_body, d_expr


@functools.cache
def _gen_amd_qsa_qk_norm_rope_kv(
  H: int, H_KV: int, T_q: int, T: int, D: int, N_phys: int,
  freqs_dim: int, eps: float, has_gate: bool, rope_interleave: bool,
  qw_u8: bool, kw_u8: bool, pos_off: int, kv_q8: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  kDPL = D // 32
  q_wgs = H * T_q
  total_wgs = q_wgs + H_KV * T
  q_pos_off = T - T_q
  q_head_mul = 2 if has_gate else 1
  d_expr, _, rope_body, _ = _gen_rope_block_cpp(D, freqs_dim, rope_interleave)
  qw_arg = "const unsigned char* __restrict__ qw_raw" if qw_u8 else "const float* __restrict__ qw"
  kw_arg = "const unsigned char* __restrict__ kw_raw" if kw_u8 else "const float* __restrict__ kw"
  qw_cast = "const float* qw = (const float*)qw_raw;" if qw_u8 else ""
  kw_cast = "const float* kw = (const float*)kw_raw;" if kw_u8 else ""
  q8_tag = "_q8" if kv_q8 else ""
  tag = f"g{1 if has_gate else 0}_i{1 if rope_interleave else 0}_u{1 if qw_u8 else 0}{1 if kw_u8 else 0}_o{pos_off}{q8_tag}"
  kname = f"amd_qsa_qk_norm_rope_kv_H{H}_HKV{H_KV}_Tq{T_q}_T{T}_D{D}_N{N_phys}_F{freqs_dim}_{tag}"
  inv_d_lit = f"{1.0 / D:.9e}f"
  eps_lit = f"{eps:.9e}f"
  kv_ptr_type = "unsigned char* __restrict__ cache_kv" if kv_q8 else "half* __restrict__ cache_kv"
  q8_helpers = """
static inline __attribute__((device)) float qsa_fabsf(float x) {
  return (x < 0.0f) ? -x : x;
}
static inline __attribute__((device)) float qsa_w32_max(float x) {
  int xi = __builtin_bit_cast(int, x);
  float a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
  return (a > x) ? a : x;
}
static inline __attribute__((device)) float qsa_w16_max(float x) {
  int xi = __builtin_bit_cast(int, x);
  float a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
  return (a > x) ? a : x;
}
static inline __attribute__((device)) signed char qsa_quant_i8(float x, float inv_s) {
  float s = x * inv_s;
  if (s > 127.0f) s = 127.0f;
  if (s < -127.0f) s = -127.0f;
  return (signed char)(int)(s + ((s >= 0.0f) ? 0.5f : -0.5f));
}
""" if kv_q8 else ""
  if not kv_q8:
    kv_store_body = f"""
      const size_t k_dst = ((size_t)hkv * {N_phys} + pos) * {D};
      const size_t v_dst = ((size_t)({H_KV} + hkv) * {N_phys} + pos) * {D};
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        cache_kv[k_dst + d] = (half)v[k];
        cache_kv[v_dst + d] = (half)v_raw[kv_src + d];
      }}"""
  elif not rope_interleave:
    row_bytes = D + (D // 32) * 2
    kv_store_body = f"""
      const size_t k_dst = ((size_t)hkv * {N_phys} + pos) * {row_bytes};
      const size_t v_dst = ((size_t)({H_KV} + hkv) * {N_phys} + pos) * {row_bytes};
      signed char* k_q = (signed char*)(cache_kv + k_dst);
      half* k_s = (half*)(cache_kv + k_dst + {D});
      signed char* v_q = (signed char*)(cache_kv + v_dst);
      half* v_s = (half*)(cache_kv + v_dst + {D});
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = k * 32 + lane;
        const float kf = v[k];
        const float kamax = qsa_w32_max(qsa_fabsf(kf));
        float ks_raw = kamax * (1.0f / 127.0f);
        if (ks_raw > 65504.0f) ks_raw = 65504.0f;
        const half ksh = (kamax > 0.0f) ? (half)ks_raw : (half)0.0f;
        const float ksf = (float)ksh;
        const float kinv = (ksf > 0.0f) ? (1.0f / ksf) : 0.0f;
        k_q[d] = qsa_quant_i8(kf, kinv);
        if (lane == 0) k_s[k] = ksh;

        const float vf = v_raw[kv_src + d];
        const float vamax = qsa_w32_max(qsa_fabsf(vf));
        float vs_raw = vamax * (1.0f / 127.0f);
        if (vs_raw > 65504.0f) vs_raw = 65504.0f;
        const half vsh = (vamax > 0.0f) ? (half)vs_raw : (half)0.0f;
        const float vsf = (float)vsh;
        const float vinv = (vsf > 0.0f) ? (1.0f / vsf) : 0.0f;
        v_q[d] = qsa_quant_i8(vf, vinv);
        if (lane == 0) v_s[k] = vsh;
      }}"""
  else:
    row_bytes = D + (D // 32) * 2
    n_pairs = kDPL // 2
    kv_store_body = f"""
      const size_t k_dst = ((size_t)hkv * {N_phys} + pos) * {row_bytes};
      const size_t v_dst = ((size_t)({H_KV} + hkv) * {N_phys} + pos) * {row_bytes};
      signed char* k_q = (signed char*)(cache_kv + k_dst);
      half* k_s = (half*)(cache_kv + k_dst + {D});
      signed char* v_q = (signed char*)(cache_kv + v_dst);
      half* v_s = (half*)(cache_kv + v_dst + {D});
      #pragma unroll
      for (int p = 0; p < {n_pairs}; ++p) {{
        const int d0 = p * 64 + lane * 2;
        const int d1 = d0 + 1;
        const float k0 = v[2 * p];
        const float k1 = v[2 * p + 1];
        const float ka0 = qsa_fabsf(k0);
        const float ka1 = qsa_fabsf(k1);
        const float kamax = qsa_w16_max((ka0 > ka1) ? ka0 : ka1);
        float ks_raw = kamax * (1.0f / 127.0f);
        if (ks_raw > 65504.0f) ks_raw = 65504.0f;
        const half ksh = (kamax > 0.0f) ? (half)ks_raw : (half)0.0f;
        const float ksf = (float)ksh;
        const float kinv = (ksf > 0.0f) ? (1.0f / ksf) : 0.0f;
        k_q[d0] = qsa_quant_i8(k0, kinv);
        k_q[d1] = qsa_quant_i8(k1, kinv);
        if ((lane & 15) == 0) k_s[2 * p + (lane >> 4)] = ksh;

        const float v0 = v_raw[kv_src + d0];
        const float v1 = v_raw[kv_src + d1];
        const float va0 = qsa_fabsf(v0);
        const float va1 = qsa_fabsf(v1);
        const float vamax = qsa_w16_max((va0 > va1) ? va0 : va1);
        float vs_raw = vamax * (1.0f / 127.0f);
        if (vs_raw > 65504.0f) vs_raw = 65504.0f;
        const half vsh = (vamax > 0.0f) ? (half)vs_raw : (half)0.0f;
        const float vsf = (float)vsh;
        const float vinv = (vsf > 0.0f) ? (1.0f / vsf) : 0.0f;
        v_q[d0] = qsa_quant_i8(v0, vinv);
        v_q[d1] = qsa_quant_i8(v1, vinv);
        if ((lane & 15) == 0) v_s[2 * p + (lane >> 4)] = vsh;
      }}"""
  src = f"""
typedef long unsigned int size_t;
#define half _Float16
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);

static inline __attribute__((device)) float qsa_w32_sum(float x) {{
  int xi = __builtin_bit_cast(int, x);
  xi = __builtin_bit_cast(int, x + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f)));
  return __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
}}
{q8_helpers}
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    half* __restrict__ q_out,
    {kv_ptr_type},
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    {qw_arg},
    {kw_arg},
    const float* __restrict__ freqs,
    int start_pos_in) {{
  const int wid = (int)__ockl_get_group_id(0);
  const int lane = (int)__ockl_get_local_id(0);
  const int sp = start_pos_in + {pos_off};

  if (wid < {q_wgs}) {{
    {qw_cast}
    const int t = wid / {H};
    const int h = wid % {H};
    const int pos = sp + {q_pos_off} + t;
    const size_t q_src = (((size_t)t * {H} + h) * {q_head_mul}) * {D};
    float v[{kDPL}];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      const float x = q_raw[q_src + d];
      v[k] = x;
      ss += x * x;
    }}
    const float inv = __builtin_amdgcn_rsqf(qsa_w32_sum(ss) * {inv_d_lit} + {eps_lit});
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      v[k] = v[k] * inv * qw[d];
    }}
    {rope_body}
    const size_t q_dst = ((size_t)h * {T_q} + t) * {D};
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      q_out[q_dst + d] = (half)v[k];
    }}
  }} else {{
    {kw_cast}
    const int kv_idx = wid - {q_wgs};
    const int t = kv_idx / {H_KV};
    const int hkv = kv_idx % {H_KV};
    const int pos = sp + t;
    if (pos >= 0 && pos < {N_phys}) {{
      const size_t kv_src = ((size_t)t * {H_KV} + hkv) * {D};
      float v[{kDPL}];
      float ss = 0.0f;
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        const float x = k_raw[kv_src + d];
        v[k] = x;
        ss += x * x;
      }}
      const float inv = __builtin_amdgcn_rsqf(qsa_w32_sum(ss) * {inv_d_lit} + {eps_lit});
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        v[k] = v[k] * inv * kw[d];
      }}
      {rope_body}
      {kv_store_body}
    }}
  }}
}}
"""
  return src, (total_wgs, 1, 1), (32, 1, 1), kname


def run_amd_qsa_qk_norm_rope_kv(
  q_raw: Tensor,
  k_raw: Tensor,
  v_raw: Tensor,
  qw: Tensor,
  kw: Tensor,
  freqs_cis: Tensor,
  cache_kv: Tensor,
  start_pos,
  *,
  H: int,
  H_KV: int,
  D: int,
  rope_dim: int,
  eps: float,
  has_gate: bool,
  rope_interleave: bool,
) -> tuple[Tensor, Tensor]:
  """Fused Q/K RMSNorm + RoPE + FP16/Q8_0 cast + in-place cache_kv store -> (q_h (1,H,T_q,D) f16, cache_kv_after)."""
  from dataclasses import replace as _dc_replace
  from tinygrad.uop.ops import ProgramInfo

  dev = cache_kv.device
  T_q = int(q_raw.shape[1])
  T = int(k_raw.shape[1])
  N_phys = int(cache_kv.shape[3])
  freqs_dim = int(freqs_cis.shape[-1])
  kv_q8 = (cache_kv.dtype == dtypes.uint8)

  q_in = q_raw.float().contiguous() if q_raw.dtype != dtypes.float32 else (q_raw if q_raw.uop.op in (Ops.BUFFER, Ops.AFTER, Ops.RESHAPE) else q_raw.contiguous())
  k_in = k_raw.float().contiguous() if k_raw.dtype != dtypes.float32 else (k_raw if k_raw.uop.op in (Ops.BUFFER, Ops.AFTER, Ops.RESHAPE) else k_raw.contiguous())
  v_in = v_raw.float().contiguous() if v_raw.dtype != dtypes.float32 else (v_raw if v_raw.uop.op in (Ops.BUFFER, Ops.AFTER, Ops.RESHAPE) else v_raw.contiguous())
  qw_t, qw_u8 = _unwrap_norm_weight_f32_or_u8(qw, D)
  kw_t, kw_u8 = _unwrap_norm_weight_f32_or_u8(kw, D)
  f_in = freqs_cis.float().contiguous() if freqs_cis.dtype != dtypes.float32 else freqs_cis
  sp_uop, pos_off = _split_sp_i32(start_pos, N_phys)

  src, gsize, lsize, kname = _gen_amd_qsa_qk_norm_rope_kv(
    H, H_KV, T_q, T, D, N_phys, freqs_dim, float(eps), bool(has_gate), bool(rope_interleave),
    qw_u8, kw_u8, pos_off, kv_q8=kv_q8,
  )
  q_out = Tensor.empty(1, H, T_q, D, dtype=dtypes.half, device=dev)
  all_uops = (q_out.uop, cache_kv.uop, q_in.uop, k_in.uop, v_in.uop, qw_t.uop, kw_t.uop, f_in.uop, sp_uop)

  def _fxn(*params: UOp) -> UOp:
    bparams = tuple(
      p.base if i < 8 else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
      for i, p in enumerate(params)
    )
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize,
      params=bparams, globals=(0, 1, 2, 3, 4, 5, 6, 7),
      outs=(0, 1), ins=(2, 3, 4, 5, 6, 7),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

  res = UOp.custom_kernel(*all_uops, fxn=_fxn)
  return Tensor(res[0]), Tensor(res[1])


@functools.cache
def _gen_amd_qsa_kv_store_q8(
  B: int, H_KV: int, T_max: int, D: int, N_phys: int, in_f16: bool, pos_off: int,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Standalone RDNA3 Wave32 Q8_0 KV writer for prefill (static or symbolic T) and MTP catchup_kv."""
  assert D % 32 == 0 and D >= 32
  kDPL = D // 32
  row_bytes = D + kDPL * 2
  in_ty = "half" if in_f16 else "float"
  ftag = "f16" if in_f16 else "f32"
  kname = f"amd_qsa_kv_store_q8_B{B}_HKV{H_KV}_TM{T_max}_D{D}_N{N_phys}_{ftag}_o{pos_off}"
  src = f"""
typedef long unsigned int size_t;
#define half _Float16
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);

static inline __attribute__((device)) float qsa_fabsf(float x) {{
  return (x < 0.0f) ? -x : x;
}}
static inline __attribute__((device)) float qsa_w32_max(float x) {{
  int xi = __builtin_bit_cast(int, x);
  float a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f));
  x = (a > x) ? a : x;
  xi = __builtin_bit_cast(int, x);
  a = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
  return (a > x) ? a : x;
}}
static inline __attribute__((device)) signed char qsa_quant_i8(float x, float inv_s) {{
  float s = x * inv_s;
  if (s > 127.0f) s = 127.0f;
  if (s < -127.0f) s = -127.0f;
  return (signed char)(int)(s + ((s >= 0.0f) ? 0.5f : -0.5f));
}}

extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    unsigned char* __restrict__ cache_kv,
    const {in_ty}* __restrict__ k_in,
    const {in_ty}* __restrict__ v_in,
    int start_pos_in,
    int t_real) {{
  const int t = (int)__ockl_get_group_id(0);
  const int bh_plane = (int)__ockl_get_group_id(1);
  const int lane = (int)__ockl_get_local_id(0);
  if (t >= t_real) return;
  const int pos = start_pos_in + {pos_off} + t;
  if (pos < 0 || pos >= {N_phys}) return;

  const int bh_tot = {B * H_KV};
  const int is_v = (bh_plane >= bh_tot) ? 1 : 0;
  const int bh = is_v ? (bh_plane - bh_tot) : bh_plane;
  const {in_ty}* src = (is_v ? v_in : k_in) + ((size_t)bh * {T_max} + t) * {D};
  const size_t dst_off = ((size_t)bh_plane * {N_phys} + pos) * {row_bytes};
  signed char* dst_q = (signed char*)(cache_kv + dst_off);
  half* dst_s = (half*)(cache_kv + dst_off + {D});

  #pragma unroll
  for (int k = 0; k < {kDPL}; ++k) {{
    const int d = k * 32 + lane;
    const float xf = (float)src[d];
    const float amax = qsa_w32_max(qsa_fabsf(xf));
    float s_raw = amax * (1.0f / 127.0f);
    if (s_raw > 65504.0f) s_raw = 65504.0f;
    const half sh = (amax > 0.0f) ? (half)s_raw : (half)0.0f;
    const float sf = (float)sh;
    const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    dst_q[d] = qsa_quant_i8(xf, inv_s);
    if (lane == 0) dst_s[k] = sh;
  }}
}}
"""
  return src, (T_max, 2 * B * H_KV, 1), (32, 1, 1), kname


def run_amd_qsa_kv_store_q8(
  k_kv: Tensor,
  v_kv: Tensor,
  cache_kv: Tensor,
  start_pos,
) -> Tensor:
  """Quantize `(B, H_KV, T, D)` K/V into row-inline Q8_0 `cache_kv` `(2, B, H_KV, N_phys, D+2*(D//32))` uint8."""
  from dataclasses import replace as _dc_replace
  from tinygrad.uop.ops import ProgramInfo

  T_real = k_kv.shape[2]
  B, H_KV, T_max, D = (int(d) for d in k_kv.max_shape)
  N_phys = int(cache_kv.shape[3])
  dev = cache_kv.device

  if isinstance(dev, str) and (dev.startswith("AMD") or dev.startswith("NULL")):
    in_f16 = (k_kv.dtype == dtypes.float16 and v_kv.dtype == dtypes.float16)
    k_pad = k_kv.pad_to((B, H_KV, T_max, D)) if isinstance(T_real, UOp) else k_kv
    v_pad = v_kv.pad_to((B, H_KV, T_max, D)) if isinstance(T_real, UOp) else v_kv
    k_in = (k_pad.half() if in_f16 else k_pad.float()).contiguous()
    v_in = (v_pad.half() if in_f16 else v_pad.float()).contiguous()
    sp_uop, pos_off = _split_sp_i32(start_pos, N_phys)
    tr_uop, tr_off = _split_sp_i32(T_real, T_max + 1)
    assert tr_off == 0, f"kv_store_q8 expects bare T_real, got offset {tr_off}"
    src, gsize, lsize, kname = _gen_amd_qsa_kv_store_q8(B, H_KV, T_max, D, N_phys, in_f16, pos_off)
    all_uops = (cache_kv.uop, k_in.uop, v_in.uop, sp_uop, tr_uop)

    def _fxn(*params: UOp) -> UOp:
      bparams = tuple(
        p.base if i < 3 else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
        for i, p in enumerate(params)
      )
      sink = UOp.sink(*bparams, arg=KernelInfo(kname))
      pinfo = ProgramInfo(
        global_size=gsize, local_size=lsize,
        params=bparams, globals=(0, 1, 2),
        outs=(0,), ins=(1, 2),
      )
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

    res = UOp.custom_kernel(*all_uops, fxn=_fxn)
    return Tensor(res[0])

  # Generic CPU/non-AMD fallback using pure TinyGrad ops
  from tinygrad.llm.model import _update_cache
  kv = Tensor.stack(k_kv, v_kv).float()
  n_blks = D // 32
  kv_b = kv.reshape(*kv.shape[:-1], n_blks, 32)
  amax = kv_b.abs().max(axis=-1, keepdim=True)
  s_h = (amax * (1.0 / 127.0)).clip(0.0, 65504.0).cast(dtypes.float16)
  s_f = s_h.cast(dtypes.float32)
  inv_s = (s_f > 0.0).where(1.0 / s_f.maximum(1e-30), 0.0)
  q_i8 = (kv_b * inv_s).clip(-127.0, 127.0).round().cast(dtypes.int8)
  q_u8 = q_i8.reshape(*kv.shape[:-1], D).contiguous().bitcast(dtypes.uint8)
  s_u8 = s_h.reshape(*kv.shape[:-1], n_blks).contiguous().bitcast(dtypes.uint8)
  packed = q_u8.cat(s_u8, dim=-1).transpose(0, 1)
  assigned = _update_cache(cache_kv.transpose(0, 1), packed, (start_pos,), 3)
  return Tensor(cache_kv.uop.after(assigned.uop))


def can_amd_qsa_idx_prep(
  device, H_idx: int, T_q, T, D: int, kpool: int, rope_dim: int, freqs_dim: int, rope_interleave: bool,
) -> bool:
  if not _qsa_microfuse_enabled():
    return False
  if not isinstance(device, str) or not (device.startswith("AMD") or device.startswith("NULL")):
    return False
  if not (isinstance(T, int) and isinstance(T_q, int) and 1 <= T <= 8 and 0 <= T_q <= T):
    return False
  if kpool < 1 or kpool > 16:
    return False
  if not _qsa_rope_supported(D, rope_dim, freqs_dim, rope_interleave):
    return False
  try:
    from tinygrad import Device
    tgt = str(Device.target_for(device)).lower()
    return ("gfx11" in tgt) or ("gfx12" in tgt) or ("(11," in tgt) or ("(12," in tgt)
  except Exception:
    return False


@functools.cache
def _gen_amd_qsa_idx_prep(
  H_idx: int, T_q: int, T: int, D: int, N_kg: int, P: int, kpool: int,
  freqs_dim: int, eps: float, with_iq: bool, rope_interleave: bool,
  qw_u8: bool, kw_u8: bool, pos_off: int,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  kDPL = D // 32
  n_upd = min((T + 2 * kpool - 2) // kpool, P)
  iq_wgs = (H_idx * T_q) if with_iq else 0
  total_wgs = iq_wgs + T + n_upd
  q_pos_off = (T - T_q) if with_iq else 0
  d_expr, _, rope_body, _ = _gen_rope_block_cpp(D, freqs_dim, rope_interleave)
  qw_arg = "const unsigned char* __restrict__ qw_raw," if (with_iq and qw_u8) else ("const float* __restrict__ qw," if with_iq else "")
  kw_arg = "const unsigned char* __restrict__ kw_raw" if kw_u8 else "const float* __restrict__ kw"
  qw_cast = "const float* qw = (const float*)qw_raw;" if (with_iq and qw_u8) else ""
  kw_cast = "const float* kw = (const float*)kw_raw;" if kw_u8 else ""
  iq_out_arg = "float* __restrict__ iq_out," if with_iq else ""
  iq_in_arg = "const float* __restrict__ iq_raw," if with_iq else ""
  inv_d_lit = f"{1.0 / D:.9e}f"
  inv_kp_lit = f"{1.0 / kpool:.9e}f"
  eps_lit = f"{eps:.9e}f"
  tag = f"q{1 if with_iq else 0}_i{1 if rope_interleave else 0}_u{1 if qw_u8 else 0}{1 if kw_u8 else 0}_o{pos_off}"
  kname = f"amd_qsa_idx_prep_H{H_idx}_Tq{T_q}_T{T}_D{D}_P{P}_kp{kpool}_F{freqs_dim}_{tag}"
  iq_branch = ""
  if with_iq:
    iq_branch = f"""
  if (wid < {iq_wgs}) {{
    {qw_cast}
    const int t = wid / {H_idx};
    const int h = wid % {H_idx};
    const int pos = sp + {q_pos_off} + t;
    const size_t row = ((size_t)t * {H_idx} + h) * {D};
    float v[{kDPL}];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      const float x = iq_raw[row + d];
      v[k] = x;
      ss += x * x;
    }}
    const float inv = __builtin_amdgcn_rsqf(qsa_idx_w32_sum(ss) * {inv_d_lit} + {eps_lit});
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      v[k] = v[k] * inv * qw[d];
    }}
    {rope_body}
    #pragma unroll
    for (int k = 0; k < {kDPL}; ++k) {{
      const int d = {d_expr};
      iq_out[row + d] = v[k];
    }}
    return;
  }}"""
  src = f"""
typedef long unsigned int size_t;
#define half _Float16
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);

static inline __attribute__((device)) float qsa_idx_w32_sum(float x) {{
  int xi = __builtin_bit_cast(int, x);
  xi = __builtin_bit_cast(int, x + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x401f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x201f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x101f)));
  xi = __builtin_bit_cast(int, __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x081f)));
  return __builtin_bit_cast(float, xi) + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(xi, 0x041f));
}}

extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    {iq_out_arg}
    half* __restrict__ cache_kg,
    half* __restrict__ cache_kp,
    {iq_in_arg}
    const float* __restrict__ k_raw,
    {qw_arg}
    {kw_arg},
    const float* __restrict__ freqs,
    int start_pos_in) {{
  const int wid = (int)__ockl_get_group_id(0);
  const int lane = (int)__ockl_get_local_id(0);
  const int sp = start_pos_in + {pos_off};
  {iq_branch}

  if (wid < {iq_wgs + T}) {{
    const int t = wid - {iq_wgs};
    const int pos = sp + t;
    if (pos >= 0 && pos < {N_kg}) {{
      const size_t src_off = (size_t)t * {D};
      const size_t dst_off = (size_t)pos * {D};
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        cache_kg[dst_off + d] = (half)k_raw[src_off + d];
      }}
    }}
    return;
  }}

  // Pool update WGs: read [sp, sp+T) directly from k_raw (with exact fp16 round-trip) -> ZERO race with cache_kg WGs!
  {{
    {kw_cast}
    const int u = wid - {iq_wgs + T};
    const int p0 = sp / {kpool};
    const int p_start = (p0 < ({P} - {n_upd})) ? p0 : ({P} - {n_upd});
    const int p = p_start + u;
    if (p >= 0 && p < {P}) {{
      float v[{kDPL}];
      float ss = 0.0f;
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < {kpool}; ++j) {{
          const int pos_j = p * {kpool} + j;
          float vj;
          if (pos_j >= sp && pos_j < sp + {T}) {{
            vj = (float)((half)k_raw[(size_t)(pos_j - sp) * {D} + d]);
          }} else {{
            vj = (float)cache_kg[(size_t)pos_j * {D} + d];
          }}
          acc += vj;
        }}
        const float m = acc * {inv_kp_lit};
        v[k] = m;
        ss += m * m;
      }}
      const float inv = __builtin_amdgcn_rsqf(qsa_idx_w32_sum(ss) * {inv_d_lit} + {eps_lit});
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        v[k] = v[k] * inv * kw[d];
      }}
      const int pos = p * {kpool};
      {rope_body}
      const size_t kp_dst = (size_t)p * {D};
      #pragma unroll
      for (int k = 0; k < {kDPL}; ++k) {{
        const int d = {d_expr};
        cache_kp[kp_dst + d] = (half)v[k];
      }}
    }}
  }}
}}
"""
  return src, (total_wgs, 1, 1), (32, 1, 1), kname


def run_amd_qsa_idx_prep(
  k_raw: Tensor,
  kw: Tensor,
  freqs_cis: Tensor,
  cache_kg: Tensor,
  cache_kp: Tensor,
  start_pos,
  *,
  kpool: int,
  rope_dim: int,
  eps: float,
  rope_interleave: bool,
  iq_raw: Tensor | None = None,
  qw: Tensor | None = None,
  H_idx: int = 0,
) -> tuple[Tensor | None, Tensor]:
  """Fused QSA Indexer prep: (optional iq RMSNorm+RoPE) + cache_kg store + touched cache_kp pool mean+norm+RoPE."""
  from dataclasses import replace as _dc_replace
  from tinygrad.uop.ops import ProgramInfo

  dev = cache_kp.device
  with_iq = (iq_raw is not None and qw is not None and H_idx > 0)
  T = int(k_raw.shape[1])
  D = int(k_raw.shape[-1])
  T_q = int(iq_raw.shape[1]) if with_iq else 0
  N_kg = int(cache_kg.shape[1])
  P = int(cache_kp.shape[1])
  freqs_dim = int(freqs_cis.shape[-1])

  k_in = k_raw.float().contiguous() if k_raw.dtype != dtypes.float32 else (k_raw if k_raw.uop.op in (Ops.BUFFER, Ops.AFTER, Ops.RESHAPE) else k_raw.contiguous())
  kw_t, kw_u8 = _unwrap_norm_weight_f32_or_u8(kw, D)
  f_in = freqs_cis.float().contiguous() if freqs_cis.dtype != dtypes.float32 else freqs_cis
  sp_uop, pos_off = _split_sp_i32(start_pos, N_kg)

  if with_iq:
    iq_in = iq_raw.float().contiguous() if iq_raw.dtype != dtypes.float32 else (iq_raw if iq_raw.uop.op in (Ops.BUFFER, Ops.AFTER, Ops.RESHAPE) else iq_raw.contiguous())
    qw_t, qw_u8 = _unwrap_norm_weight_f32_or_u8(qw, D)
    src, gsize, lsize, kname = _gen_amd_qsa_idx_prep(
      H_idx, T_q, T, D, N_kg, P, kpool, freqs_dim, float(eps), True, bool(rope_interleave),
      qw_u8, kw_u8, pos_off,
    )
    iq_out = Tensor.empty(1, T_q, H_idx, D, dtype=dtypes.float32, device=dev)
    all_uops = (iq_out.uop, cache_kg.uop, cache_kp.uop, iq_in.uop, k_in.uop, qw_t.uop, kw_t.uop, f_in.uop, sp_uop)

    def _fxn(*params: UOp) -> UOp:
      bparams = tuple(
        p.base if i < 8 else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
        for i, p in enumerate(params)
      )
      sink = UOp.sink(*bparams, arg=KernelInfo(kname))
      pinfo = ProgramInfo(
        global_size=gsize, local_size=lsize,
        params=bparams, globals=(0, 1, 2, 3, 4, 5, 6, 7),
        outs=(0, 1, 2), ins=(1, 3, 4, 5, 6, 7),
      )
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

    res = UOp.custom_kernel(*all_uops, fxn=_fxn)
    return Tensor(res[0]), Tensor(res[2])
  else:
    src, gsize, lsize, kname = _gen_amd_qsa_idx_prep(
      0, 0, T, D, N_kg, P, kpool, freqs_dim, float(eps), False, bool(rope_interleave),
      False, kw_u8, pos_off,
    )
    all_uops = (cache_kg.uop, cache_kp.uop, k_in.uop, kw_t.uop, f_in.uop, sp_uop)

    def _fxn(*params: UOp) -> UOp:
      bparams = tuple(
        p.base if i < 5 else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
        for i, p in enumerate(params)
      )
      sink = UOp.sink(*bparams, arg=KernelInfo(kname))
      pinfo = ProgramInfo(
        global_size=gsize, local_size=lsize,
        params=bparams, globals=(0, 1, 2, 3, 4),
        outs=(0, 1), ins=(0, 2, 3, 4),
      )
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)), arg=pinfo)

    res = UOp.custom_kernel(*all_uops, fxn=_fxn)
    return None, Tensor(res[1])


# ============================================================================
# 10. Zero-LDS Wave32 Grouped Prefill MoE Router Top-K=8 (Symbolic valid_t!)
#     Replaces pairwise_topk + gather + softmax + pad + slot_map_vram/ram masks
#     + prefill_log store (~15-20 kernels/layer = 600-800 dispatches!) with
#     1 single Wave32 kernel (0B LDS, 0B scratch, <=32 VGPRs)!
# ============================================================================
@functools.cache
def _gen_amd_moe_prefill_router_topk8(
  Tm: int,
  num_experts: int,
  k: int,
  log_rows: int,
  scale: float = 1.0,
  is_f16: bool = False,
  write_log: bool = True,
  has_valid_t: bool = True,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  assert num_experts % 32 == 0 and 1 <= k <= 32
  epl = num_experts // 32
  in_ty = "half" if is_f16 else "float"
  scale_lit = f"{float(scale):.9e}f"
  # Minimum XOR reduction masks covering lanes 0..k-1
  red_masks = []
  m = 1
  while m < k:
    m <<= 1
  m >>= 1
  while m >= 1:
    red_masks.append(0x001F | (m << 10))
    m >>= 1
  sum_lines = "\n".join(
    f"  esum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, esum), 0x{msk:04x}));"
    for msk in red_masks
  )
  log_arg = "    int* __restrict__ prefill_log,\n" if write_log else ""
  vt_arg = ",\n    int valid_t" if has_valid_t else ""
  vt_expr = "valid_t" if has_valid_t else str(Tm)
  log_tail_clear = ""
  if write_log and log_rows > Tm:
    log_tail_clear = f"""
  if (lane < {k}) {{
    for (int r = {Tm} + bt; r < {log_rows}; r += {Tm}) {{
      prefill_log[r * {k} + lane] = -1;
    }}
  }}"""
  log_pad_write = f"      if (bt < {log_rows}) prefill_log[bt * {k} + lane] = -1;" if write_log else ""
  log_act_write = f"    if (bt < {log_rows}) prefill_log[bt * {k} + lane] = eid;" if write_log else ""
  tag = "f16" if is_f16 else "f32"
  kname = f"amd_moe_prefill_router_top{k}_M{Tm}_E{num_experts}_L{log_rows if write_log else 0}_{tag}_{'sym' if has_valid_t else 'stat'}"

  src_cpp = f"""
typedef long unsigned int size_t;
#define half _Float16
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);

extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(32, 32))) {kname}(
    int* __restrict__ sel_local_vram,
    int* __restrict__ sel_local_ram,
    float* __restrict__ probs,
{log_arg}    const {in_ty}* __restrict__ logits,
    const int* __restrict__ sm_vram,
    const int* __restrict__ sm_ram{vt_arg}) {{
  const int bt = (int)__ockl_get_group_id(0);
  const int lane = (int)__ockl_get_local_id(0);
{log_tail_clear}
  if (bt >= {vt_expr}) {{
    if (lane < {k}) {{
      sel_local_vram[bt * {k} + lane] = -1;
      sel_local_ram[bt * {k} + lane] = -1;
      probs[bt * {k} + lane] = 0.0f;
{log_pad_write}
    }}
    return;
  }}

  const {in_ty}* row = logits + (size_t)bt * {num_experts}ull;
  float vals[{epl}];
  #pragma unroll
  for (int j = 0; j < {epl}; j++) {{
    vals[j] = (float)row[lane + j * 32];
  }}

  float my_v = 0.0f;
  int my_i = 0;
  float vmax = -__builtin_inff();

  #pragma unroll
  for (int r = 0; r < {k}; r++) {{
    float mval = vals[0];
    int midx = lane;
    #pragma unroll
    for (int j = 1; j < {epl}; j++) {{
      float vj = vals[j];
      if (vj > mval) {{
        mval = vj;
        midx = lane + j * 32;
      }}
    }}
    #define BFLY_MAX(MASK) do {{ \
      float ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mval), MASK)); \
      int oi = __builtin_amdgcn_ds_swizzle(midx, MASK); \
      bool better = (ov > mval) || (ov == mval && oi < midx); \
      mval = better ? ov : mval; \
      midx = better ? oi : midx; \
    }} while (0)
    BFLY_MAX(0x401f); BFLY_MAX(0x201f); BFLY_MAX(0x101f); BFLY_MAX(0x081f); BFLY_MAX(0x041f);
    #undef BFLY_MAX
    const int slot = {k - 1} - r;
    if (lane == slot) {{
      my_v = mval;
      my_i = midx;
    }}
    if (r == 0) vmax = mval;
    #pragma unroll
    for (int j = 0; j < {epl}; j++) {{
      if ((lane + j * 32) == midx) vals[j] = -__builtin_inff();
    }}
  }}

  float ev = (lane < {k}) ? __builtin_expf(my_v - vmax) : 0.0f;
  float esum = ev;
{sum_lines}

  if (lane < {k}) {{
    const int eid = my_i;
    const float pv = (ev / esum) * {scale_lit};
    const int sv = sm_vram[eid];
    const int sr = sm_ram[eid];
    sel_local_vram[bt * {k} + lane] = (sv >= 0) ? eid : -1;
    sel_local_ram[bt * {k} + lane] = (sr >= 0) ? eid : -1;
    probs[bt * {k} + lane] = pv;
{log_act_write}
  }}
}}
"""
  return src_cpp, (Tm, 1, 1), (32, 1, 1), kname


def run_amd_moe_prefill_router_topk8(
  logits: Tensor,
  slot_map_vram: Tensor,
  slot_map_ram: Tensor,
  prefill_log_tensor: Tensor | None = None,
  scale: float = 1.0,
  k: int = 8,
) -> tuple[Tensor, Tensor, Tensor, UOp | None]:
  """Fused Wave32 grouped-prefill MoE top-k router supporting BOTH symbolic and static T.

  Returns static-padded ``(sel_local_vram [B,Tm,k], sel_local_ram [B,Tm,k], probs [B,Tm,k], log_done)``
  with ``-1`` / ``0.0f`` in rows ``T..Tm-1`` and ``prefill_log`` populated in-place!
  """
  from dataclasses import replace as _dc_replace
  from tinygrad.uop.ops import ProgramInfo

  B = int(logits.shape[0])
  T = logits.shape[1]
  E = int(logits.shape[2])
  assert B == 1 and E % 32 == 0 and 1 <= k <= 32
  is_sym = not isinstance(T, int)
  Tm = int(logits.max_shape[1]) if is_sym else int(T)
  dev = logits.device

  # Avoid redundant pad_to kernel if logits is already a symbolic SHRINK of a (1, Tm, E) buffer!
  if is_sym and logits.uop.op is Ops.SHRINK and tuple(logits.uop.src[0].shape) == (B, Tm, E):
    lf_base = Tensor(logits.uop.src[0])
  else:
    lf_base = logits.pad_to((B, Tm, E)) if is_sym else logits
  is_f16 = lf_base.dtype == dtypes.float16
  lf = (lf_base if is_f16 else _ensure_contig_f32(lf_base)).reshape(Tm, E).contiguous()

  smv = slot_map_vram if slot_map_vram.uop.is_realized else slot_map_vram.contiguous()
  smr = slot_map_ram if slot_map_ram.uop.is_realized else slot_map_ram.contiguous()
  write_log = prefill_log_tensor is not None
  log_rows = int(prefill_log_tensor.shape[0]) if (write_log and prefill_log_tensor.ndim == 2) else (1 if write_log else 0)

  src_cpp, gsize, lsize, kname = _gen_amd_moe_prefill_router_topk8(
    Tm, E, k, log_rows, float(scale), is_f16=is_f16, write_log=write_log, has_valid_t=is_sym,
  )

  sel_vram = Tensor.empty(Tm, k, dtype=dtypes.int32, device=dev)
  sel_ram = Tensor.empty(Tm, k, dtype=dtypes.int32, device=dev)
  probs = Tensor.empty(Tm, k, dtype=dtypes.float32, device=dev)

  if write_log:
    log_uop = prefill_log_tensor.reshape(log_rows, k).uop
    buf_uops = (sel_vram.uop, sel_ram.uop, probs.uop, log_uop, lf.uop, smv.uop, smr.uop)
    n_bufs = 7
    outs_idx = (0, 1, 2, 3)
    ins_idx = (4, 5, 6)
  else:
    buf_uops = (sel_vram.uop, sel_ram.uop, probs.uop, lf.uop, smv.uop, smr.uop)
    n_bufs = 6
    outs_idx = (0, 1, 2)
    ins_idx = (3, 4, 5)

  all_uops = buf_uops + ((T,) if is_sym else ())

  def _fxn(*params: UOp) -> UOp:
    bparams = tuple(
      p.base if i < n_bufs else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
      for i, p in enumerate(params)
    )
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize,
      params=bparams, globals=tuple(range(n_bufs)),
      outs=outs_idx, ins=ins_idx,
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src_cpp)), arg=pinfo)

  res = UOp.custom_kernel(*all_uops, fxn=_fxn)
  log_done = prefill_log_tensor.uop.after(res[3]) if write_log else None
  return (
    Tensor(res[0]).reshape(B, Tm, k),
    Tensor(res[1]).reshape(B, Tm, k),
    Tensor(res[2]).reshape(B, Tm, k),
    log_done,
  )




@functools.cache
def make_amd_vec_dot_f16_dyn_kernel(max_bt: int, dim: int, *, x_f16: bool = True, w_f16: bool = False) -> UOp:
  """Tiny Wave32 FP32 row dot product `dot_out[t] = sum_d(x[t, d] * w[d])` (16B LDS, ~3 us/call from IC)."""
  lsize = 128 if dim >= 512 else 32
  n_waves = lsize // 32
  assert dim % lsize == 0
  epl = dim // lsize
  x_dt = dtypes.float16 if x_f16 else dtypes.float32
  w_dt = dtypes.float16 if w_f16 else dtypes.float32
  dot_out = UOp.param(0, dtypes.float32, (max_bt,))
  x_p = UOp.param(1, x_dt, (max_bt, dim))
  w_p = UOp.param(2, w_dt, (dim,))
  t_real = UOp.param(3, dtypes.int32, (), addrspace=AddrSpace.ALU)
  bt = UOp.special(t_real, "gidx0")
  tid = UOp.special(lsize, "lidx0")
  dacc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  init_d = dacc[0].store(UOp.const(0.0, dtypes.float32))
  k = UOp.range(epl, 0, AxisType.LOOP)
  d = tid + k * lsize
  xv = x_p[bt, d].load()
  if x_f16: xv = xv.cast(dtypes.float32)
  wv = w_p[d].load()
  if w_f16: wv = wv.cast(dtypes.float32)
  p1 = dacc.after(init_d)[0].store(dacc.after(init_d)[0].load() + xv * wv).end(k)
  wsum = _wave32_sum(dacc.after(p1)[0].load())
  if n_waves > 1:
    smem = UOp.alloc((n_waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    st_s = smem[tid // 32].store(wsum).barrier()
    tot = smem.after(st_s)[0].load()
    for wi in range(1, n_waves):
      tot = tot + smem.after(st_s)[wi].load()
  else:
    tot = wsum
  st_o = dot_out[bt.valid(tid.eq(0))].store(tot)
  tag = f"{'h' if x_f16 else 'f'}{'h' if w_f16 else 'f'}"
  return UOp.group(p1, st_o).sink(arg=KernelInfo(f"amd_vec_dot_dyn_{max_bt}x{dim}_{tag}", opts_to_apply=()))


def _is_rdna4_device(dev: str | None) -> bool:
  if not isinstance(dev, str):
    return False
  try:
    from tinygrad import Device
    tgt = str(Device.target_for(Device.canonicalize(dev))).lower()
    return ("gfx12" in tgt) or ("(12," in tgt)
  except Exception:
    try:
      from tinygrad import Device
      tgt = str(Device[Device.canonicalize(dev)].renderer.target).lower()
      return ("gfx12" in tgt) or ("(12," in tgt)
    except Exception:
      return "gfx12" in dev.lower()


@functools.cache
def _gen_rdna3_q80_hcmix_wmma_dyn(
  max_bt: int, C: int, dim: int, in_f: int,
  *, xn_f16: bool = True, out_f16: bool = True, has_sym_t: bool = True,
  rdna4: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Fused RDNA3/RDNA4 Wave32 Q8_0 hc_up (C*dim x in_f) WMMA + hc_mix (sigmoid * xn + mean_c).

  Eliminates the entire 32 MiB FP32 intermediate `up` tensor at T=1024 (-32 MiB scratch VRAM,
  -5.12 GB GDDR6 write+read across 80 calls, zero 32 MB Infinity Cache eviction!).
  Geometry: bm=64 (4 waves x 16 tok), bd=16, C=4 -> 8 KB LDS (8-half XOR swizzle, 0% bank conflicts),
  1 Q8_0 block/thread per bk=64 tile, ping-pong prefetch (vm0=0 in K-loop).
  """
  assert C == 4 and dim % 16 == 0 and in_f % 64 == 0 and in_f >= 64
  k_tiles = in_f // 64
  row_bytes = (in_f // 32) * 34
  inv_c_lit = f"{1.0 / float(C):.9e}f"
  xn_ty = "half" if xn_f16 else "float"
  out_ty = "half" if out_f16 else "float"
  t_param = ",\n    int t_real" if has_sym_t else ""
  t_lim = "t_real" if has_sym_t else str(max_bt)
  tag = f"{'h' if xn_f16 else 'f'}{'h' if out_f16 else 'f'}_{'sym' if has_sym_t else 'stat'}"
  arch_pfx = "rdna4" if rdna4 else "rdna3"
  kname = f"{arch_pfx}_q80_hcmix_wmma_dyn_{max_bt}x{C}x{dim}_k{in_f}_{tag}"
  if rdna4:
    wmma_kk_body = """      const half* ap = ds_row_base + (size_t)(kt * 64 + kk * 16 + lg * 8);
      half8 af = *(const half8*)(ap);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        int br = c * 16 + col;
        int bswz = br & 7;
        half8 bf = *(const half8*)&B_lds[buf][br][((kk * 2 + lg) ^ bswz) * 8];
        acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc[c]);
      }"""
    t_out_expr = "bm_base + wave_m * 16 + lg * 8 + i"
  else:
    wmma_kk_body = """      const half* ap = ds_row_base + (size_t)(kt * 64 + kk * 16);
      half8 a0 = *(const half8*)(ap);
      half8 a1 = *(const half8*)(ap + 8);
      half16 af = (half16){
        a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], a0[6], a0[7],
        a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], a1[6], a1[7]
      };
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        int br = c * 16 + col;
        int bswz = br & 7;
        half8 b0 = *(const half8*)&B_lds[buf][br][((kk * 2) ^ bswz) * 8];
        half8 b1 = *(const half8*)&B_lds[buf][br][((kk * 2 + 1) ^ bswz) * 8];
        half16 bf = (half16){
          b0[0], b0[1], b0[2], b0[3], b0[4], b0[5], b0[6], b0[7],
          b1[0], b1[1], b1[2], b1[3], b1[4], b1[5], b1[6], b1[7]
        };
        acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[c]);
      }"""
    t_out_expr = "bm_base + wave_m * 16 + i * 2 + lg"

  if xn_f16:
    xn_load_helper = """static __attribute__((device, always_inline)) inline float hcmix_load_xn(
    const half* __restrict__ xn, size_t idx) {
  const unsigned int* p32 = (const unsigned int*)xn;
  unsigned int pair = p32[idx >> 1];
  unsigned int bits = (idx & 1u) ? (pair >> 16) : (pair & 0xffffu);
  float out;
  __asm__("v_cvt_f32_f16 %0, %1" : "=v"(out) : "v"(bits));
  return out;
}"""
  else:
    xn_load_helper = """static __attribute__((device, always_inline)) inline float hcmix_load_xn(
    const float* __restrict__ xn, size_t idx) {
  return xn[idx];
}"""

  src_cpp = f"""
typedef long unsigned int size_t;
#define half _Float16
typedef half half2 __attribute__((ext_vector_type(2)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef half half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4), aligned(4)));

#define WG_BARRIER() do {{ \\
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); \\
  __builtin_amdgcn_s_barrier(); \\
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); \\
}} while (0)

static __attribute__((device, always_inline)) inline half8 hcmix_deq8(
    unsigned int w0, unsigned int w1, half2 d_h2) {{
  const half2 bias = (half2){{(half)(-1152.0f), (half)(-1152.0f)}};
  unsigned int x0 = w0 ^ 0x80808080u;
  unsigned int x1 = w1 ^ 0x80808080u;
  unsigned int p0 = __builtin_amdgcn_perm(0x64006400u, x0, 0x05010500u);
  unsigned int p1 = __builtin_amdgcn_perm(0x64006400u, x0, 0x05030502u);
  unsigned int p2 = __builtin_amdgcn_perm(0x64006400u, x1, 0x05010500u);
  unsigned int p3 = __builtin_amdgcn_perm(0x64006400u, x1, 0x05030502u);
  half2 h0 = (__builtin_bit_cast(half2, p0) + bias) * d_h2;
  half2 h1 = (__builtin_bit_cast(half2, p1) + bias) * d_h2;
  half2 h2 = (__builtin_bit_cast(half2, p2) + bias) * d_h2;
  half2 h3 = (__builtin_bit_cast(half2, p3) + bias) * d_h2;
  return (half8){{h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1]}};
}}

static __attribute__((device, always_inline)) inline float hcmix_sigmoid(float x) {{
  float e;
  __asm__("v_exp_f32 %0, %1" : "=v"(e) : "v"(-x * 1.4426950408889634f));
  return __builtin_amdgcn_rcpf(1.0f + e);
}}

{xn_load_helper}

extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(128, 128))) {kname}(
    {out_ty}* __restrict__ out,
    const unsigned char* __restrict__ w_q8,
    const half* __restrict__ ds,
    const {xn_ty}* __restrict__ xn{t_param}) {{
  const int bm_base = (int)__builtin_amdgcn_workgroup_id_x() * 64;
  const int bd_base = (int)__builtin_amdgcn_workgroup_id_y() * 16;
  const int t_lim = {t_lim};
  if (bm_base >= t_lim) return;

  const int tid = (int)__builtin_amdgcn_workitem_id_x();
  const int wave_m = tid >> 5;
  const int lane = tid & 31;
  const int col = lane & 15;
  const int lg = lane >> 4;

  // Double-buffered LDS + 4B-aligned Q8_0 loads + aligned u32->v_cvt_f32_f16 xn loads
  // avoid RDNA3 global_load_d16_b16 + v_fma_mix_f32 partial-VGPR/unaligned hazards.
  __attribute__((shared)) half B_lds[2][64][64];

  const int r_ld = tid >> 1;
  const int kg_ld = tid & 1;
  const int r_swz = r_ld & 7;
  const int c_ld = r_ld >> 4;
  const int d_ld = r_ld & 15;
  const int gn = c_ld * {dim} + bd_base + d_ld;
  const unsigned char* w_row_base = w_q8 + (size_t)gn * {row_bytes}u;

  int tm_row = bm_base + wave_m * 16 + col;
  if (tm_row >= t_lim) tm_row = t_lim - 1;
  const half* ds_row_base = ds + (size_t)tm_row * {in_f}u;

  float8 acc[4];
  #pragma unroll
  for (int c = 0; c < 4; ++c) {{
    acc[c] = (float8){{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  }}

  for (int kt = 0; kt < {k_tiles}; ++kt) {{
    const int buf = kt & 1;
    const unsigned char* bp = w_row_base + (size_t)(kt * 2 + kg_ld) * 34u;
    unsigned short dc;
    u32x4 qlo, qhi;
    if (kg_ld == 0) {{
      const unsigned int* p4 = (const unsigned int*)bp;
      u32x4 v0 = *(const u32x4*)(p4 + 0);
      u32x4 v1 = *(const u32x4*)(p4 + 4);
      unsigned int v8 = p4[8];
      dc = (unsigned short)(v0[0] & 0xffffu);
      qlo = (u32x4){{
        (v0[0] >> 16) | (v0[1] << 16),
        (v0[1] >> 16) | (v0[2] << 16),
        (v0[2] >> 16) | (v0[3] << 16),
        (v0[3] >> 16) | (v1[0] << 16),
      }};
      qhi = (u32x4){{
        (v1[0] >> 16) | (v1[1] << 16),
        (v1[1] >> 16) | (v1[2] << 16),
        (v1[2] >> 16) | (v1[3] << 16),
        (v1[3] >> 16) | (v8    << 16),
      }};
    }} else {{
      dc = (unsigned short)((*(const unsigned int*)(bp - 2u)) >> 16);
      qlo = *(const u32x4*)(bp + 2u);
      qhi = *(const u32x4*)(bp + 18u);
    }}
    half dh = __builtin_bit_cast(half, dc);
    half2 dh2 = (half2){{dh, dh}};
    *(half8*)&B_lds[buf][r_ld][((kg_ld * 4 + 0) ^ r_swz) * 8] = hcmix_deq8(qlo[0], qlo[1], dh2);
    *(half8*)&B_lds[buf][r_ld][((kg_ld * 4 + 1) ^ r_swz) * 8] = hcmix_deq8(qlo[2], qlo[3], dh2);
    *(half8*)&B_lds[buf][r_ld][((kg_ld * 4 + 2) ^ r_swz) * 8] = hcmix_deq8(qhi[0], qhi[1], dh2);
    *(half8*)&B_lds[buf][r_ld][((kg_ld * 4 + 3) ^ r_swz) * 8] = hcmix_deq8(qhi[2], qhi[3], dh2);
    WG_BARRIER();

    #pragma nounroll
    for (int kk = 0; kk < 4; ++kk) {{
{wmma_kk_body}
    }}
    if (kt >= 1) WG_BARRIER();
  }}

  const int d_out = bd_base + col;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {{
    const int t = {t_out_expr};
    if (t < t_lim) {{
      float m_acc = 0.0f;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {{
        float xv = hcmix_load_xn(xn, ((size_t)t * 4u + (size_t)c) * {dim}u + (size_t)d_out);
        m_acc = __builtin_fmaf(hcmix_sigmoid(acc[c][i]), xv, m_acc);
      }}
      out[(size_t)t * {dim}u + (size_t)d_out] = ({out_ty})(m_acc * {inv_c_lit});
    }}
  }}
}}
"""
  gsize = ((max_bt + 63) // 64, dim // 16, 1)
  lsize = (128, 1, 1)
  return src_cpp, gsize, lsize, kname


def run_amd_q80_hcmix_wmma_dyn(
  ds: Tensor,
  w_q8_packed: Tensor,
  xn: Tensor,
  count: int,
  dim: int,
  low_rank: int,
  *,
  out_f16: bool = True,
  save_mixed: bool = False,
  mixed_dtype: Any = dtypes.float16,
  dot_w: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
  """Fused Q8_0 `hc_up` WMMA + `hc_mix` (+ optional exact `dot_w`), ZERO 32 MiB `up` tensor!"""
  from dataclasses import replace as _dc_replace
  from tinygrad.uop.ops import ProgramInfo

  B, T_max, T_real = _sym_t_info(ds)
  assert B == 1 and count == 4 and dim % 16 == 0 and low_rank % 64 == 0
  ds_u, _, ds_f16 = _prep_sym_buf(ds, T_max, low_rank, allow_f16=True)
  if not ds_f16:
    ds_u = Tensor(ds_u).half().contiguous().uop
  xn_u, _, xn_f16 = _prep_sym_buf(xn, T_max, count * dim, allow_f16=True)
  w_u = w_q8_packed.uop if w_q8_packed.uop.is_realized else w_q8_packed.contiguous().uop

  is_sym = isinstance(T_real, UOp)
  src_cpp, gsize, lsize, kname = _gen_rdna3_q80_hcmix_wmma_dyn(
    T_max, count, dim, low_rank, xn_f16=xn_f16, out_f16=out_f16, has_sym_t=is_sym,
    rdna4=_is_rdna4_device(ds.device),
  )
  out_dt = dtypes.float16 if out_f16 else dtypes.float32
  out_buf = UOp.alloc((T_max, dim), out_dt, device=ds.device)
  all_uops = (out_buf, w_u, ds_u, xn_u) + ((T_real,) if is_sym else ())

  def _fxn(*params: UOp) -> UOp:
    bparams = tuple(
      p.base if i < 4 else UOp(Ops.PARAM, src=p.src, arg=_dc_replace(p.arg, dtype=dtypes.int32))
      for i, p in enumerate(params)
    )
    sink = UOp.sink(*bparams, arg=KernelInfo(kname))
    pinfo = ProgramInfo(
      global_size=gsize, local_size=lsize,
      params=bparams, globals=(0, 1, 2, 3),
      outs=(0,), ins=(1, 2, 3),
    )
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src_cpp)), arg=pinfo)

  res = UOp.custom_kernel(*all_uops, fxn=_fxn)
  out_u_done = res[0]
  out_full = Tensor(out_u_done).reshape(1, T_max, dim)
  out_ret = out_full[:, :T_real, :] if is_sym else out_full
  mixed_ret = (out_ret.cast(mixed_dtype) if out_ret.dtype != mixed_dtype else out_ret) if save_mixed else None

  dot_ret = None
  if dot_w is not None:
    dwf, dw_f16 = _ensure_contig_w(dot_w)
    dwf = dwf.reshape(dim)
    t_uop = T_real if is_sym else UOp.const(dtypes.int32, int(T_real))
    dkern = make_amd_vec_dot_f16_dyn_kernel(T_max, dim, x_f16=out_f16, w_f16=dw_f16)
    dot_buf = UOp.alloc((T_max,), dtypes.float32, device=ds.device)
    dcall = dkern.call(dot_buf, out_u_done, dwf.uop, t_uop)
    df = Tensor(dot_buf.after(dcall)).reshape(1, T_max)
    dot_ret = df[:, :T_real] if is_sym else df

  return out_ret, mixed_ret, dot_ret


if __name__ == "__main__":
  import os, time
  os.environ["DEV"] = "NULL:HIP:gfx1102"
  from tinygrad import Device
  from tinygrad.codegen import to_program

  ren = Device["NULL:0"].renderer
  specs = [
    ("1. amd_rmsnorm", make_amd_rmsnorm_kernel(12, 2048, 4, 1e-6, False)),
    ("2. amd_hc_residual_rmsnorm", make_amd_hc_residual_rmsnorm_kernel(3, 4, 2048, 1e-6, False, 260, 256, 0.25)),
    ("3. amd_hc_mix", make_amd_hc_mix_kernel(3, 4, 2048)),
    ("4. amd_moe_router_topk8", make_amd_moe_router_topk8_kernel(3, 256, 8, 32, 1.0, True)),
    ("5. amd_gdn_conv_qkv", make_amd_gdn_conv_qkv_kernel(1, 3, 4, 16, 32, 128, 12288, False, True)),
    ("6. amd_gdn_ba", make_amd_gdn_ba_kernel(1, 3, 32, None, False, False)),
    ("7. amd_ssm_norm_gate", make_amd_ssm_norm_gate_kernel(1, 3, 32, 128, 12288, 8192, 1e-6, False, False)),
  ]
  for nm, k in specs:
    t0 = time.perf_counter()
    prg = to_program(k, ren)
    lib = Device["NULL:0"].compiler.compile(prg.src[2].arg)
    dt = (time.perf_counter() - t0) * 1000
    assert "ROW_XMASK" not in prg.src[2].arg and "permlanex16" not in prg.src[2].arg and "0x160" not in prg.src[2].arg, f"RDNA4-only op in {nm}!"
    print(f"  PASS {nm:28s}: HIP={len(prg.src[2].arg):5d} chars | HSACO={len(lib):6d} B | {dt:6.1f} ms")
  print("\nALL 7 RDNA3 MICROKERNELS COMPILED CLEANLY TO gfx1102 HSACO!")


# ============================================================================
# 11. Symbolic-T Prefill Fused HC / RMSNorm / Mix+RMSNorm / DownSiLU / AttnGate
#     (Win #3b: replaces ~440 half-wave ls=(16,1,1) + ls=(4,1,1) + ~270 pad+cast
#      dispatches in prefill/prefill_sparse/prefill_tail with full Wave32/64
#      kernels using dynamic global_size = toks / toks*4, 0B spills, 0 MiB VRAM!)
# ============================================================================
def unwrap_padded_tok_buf(
  t: Tensor,
  max_bt: int,
  tail_elems: int,
  *,
  want_f16: bool | None = None,
  allow_trailing_shrink: bool = False,
) -> tuple[UOp, int, bool] | None:
  """Zero-copy unwrap of a symbolic-T tensor backed by a contiguous `(max_bt, ...)` buffer.

  Peels outer `AFTER` (preserving deps!), `RESHAPE`, optional trailing-dim `SHRINK` (e.g. 272 -> 260),
  and the single token-dim `SHRINK((0, toks))` from a contiguous `(max_bt, ...)` allocation/buffer.
  Returns `(raw_uop_with_deps, last_stride, is_f16)` or `None` if not safely unwrappable.
  """
  if t.uop.axis is not None:
    return None
  is_f16 = (t.dtype == dtypes.float16)
  if want_f16 is True and not is_f16:
    return None
  if want_f16 is False and t.dtype != dtypes.float32:
    return None
  if t.dtype not in (dtypes.float16, dtypes.float32):
    return None

  u = t.uop
  deps: list[UOp] = []
  last_stride: int | None = None
  saw_tok_shrink = False

  for _ in range(12):
    if u.op is Ops.AFTER:
      deps.extend(u.src[1:])
      u = u.src[0]
      continue
    if u.op is Ops.RESHAPE:
      u = u.src[0]
      continue
    if u.op is Ops.SHRINK:
      bounds = u.marg
      src_u = u.src[0]
      s_shape = src_u.shape
      if not isinstance(bounds, tuple) or len(bounds) != len(s_shape):
        return None
      # Verify every dim starts at 0 and classify shrunk dim(s): token dim (sd==max_bt) and/or trailing dim
      for di, ((lo, hi), sd) in enumerate(zip(bounds, s_shape)):
        if lo != 0:
          return None
        if hi == sd:
          continue
        if allow_trailing_shrink and di == len(s_shape) - 1 and isinstance(hi, int) and isinstance(sd, int) and last_stride is None:
          last_stride = int(sd)
        elif not saw_tok_shrink and isinstance(sd, int) and int(sd) == max_bt:
          saw_tok_shrink = True
        else:
          return None
      u = src_u
      continue
    break

  # Verify underlying UOp is a contiguous buffer/alloc/call (no permute/expand/cast/alu!)
  base = u
  while base.op in (Ops.RESHAPE, Ops.AFTER):
    if base.op is Ops.AFTER:
      deps.extend(base.src[1:])
    base = base.src[0]
  if base.op not in (Ops.ALLOC, Ops.BUFFER, Ops.CALL):
    return None
  if u.dtype != t.dtype:
    return None
  stride_eff = last_stride if last_stride is not None else tail_elems
  try:
    tot_elems = math.prod(int(d) for d in u.shape)
  except TypeError:
    return None
  if tot_elems != max_bt * stride_eff:
    return None
  out_u = u.after(*deps) if deps else u
  return out_u, stride_eff, is_f16


def _prep_sym_buf(
  t: Tensor,
  max_bt: int,
  tail_elems: int,
  *,
  allow_f16: bool = False,
  allow_trailing_shrink: bool = False,
) -> tuple[UOp, int, bool]:
  """Prepare a `(max_bt, ...)` contiguous buffer UOp for a symbolic-T fused microkernel (zero-copy when possible!)."""
  uw = unwrap_padded_tok_buf(
    t, max_bt, tail_elems,
    want_f16=None if allow_f16 else False,
    allow_trailing_shrink=allow_trailing_shrink,
  )
  if uw is not None:
    return uw
  tp = t if isinstance(t.numel(), int) else t.pad_to(t.max_shape)
  if allow_f16 and tp.dtype == dtypes.float16:
    tc = tp.contiguous()
    return tc.uop, tail_elems, True
  tc = _ensure_contig_f32(tp)
  return tc.uop, tail_elems, False


def _sym_t_info(t: Tensor) -> tuple[int, int, UOp | int]:
  """Extract `(B=1, T_max, T_real)` from a `(B, T, ...)` tensor."""
  B = int(t.shape[0])
  assert B == 1, f"Symbolic-T fused microkernels expect B=1, got B={B}"
  T_real = t.shape[1]
  T_max = int(t.max_shape[1]) if isinstance(T_real, UOp) else int(T_real)
  return B, T_max, T_real


@functools.cache
def make_amd_rmsnorm_dyn_kernel(
  max_bt: int, C: int, dim: int, eps: float,
  in_f16: bool = False, w_is_f16: bool = False, out_f16: bool = False,
) -> UOp:
  lsize = 128 if dim >= 512 else 32
  n_waves = lsize // 32
  assert dim % lsize == 0
  epl = dim // lsize
  in_dt = dtypes.float16 if in_f16 else dtypes.float32
  w_dt = dtypes.float16 if w_is_f16 else dtypes.float32
  out_dt = dtypes.float16 if out_f16 else dtypes.float32

  out = UOp.param(0, out_dt, (max_bt * C, dim))
  inp = UOp.param(1, in_dt, (max_bt * C, dim))
  w = UOp.param(2, w_dt, (C, dim))
  t_real = UOp.param(3, dtypes.int32, (), addrspace=AddrSpace.ALU)

  g = UOp.special(t_real * C if C > 1 else t_real, "gidx0")
  tid = UOp.special(lsize, "lidx0")
  w_row = g % C if C > 1 else UOp.const(0, dtypes.int32)

  vals = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  init_acc = acc[0].store(UOp.const(0.0, dtypes.float32))

  k = UOp.range(epl, 0, AxisType.LOOP)
  d = tid + k * lsize
  xv = inp[g, d].load()
  if in_f16: xv = xv.cast(dtypes.float32)
  st_v = vals[k].store(xv)
  st_a = acc.after(init_acc)[0].store(acc.after(init_acc)[0].load() + xv * xv)
  p1 = UOp.group(st_v, st_a).end(k)

  wsum = _wave32_sum(acc.after(p1)[0].load())
  if n_waves > 1:
    smem = UOp.alloc((n_waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    st_s = smem[tid // 32].store(wsum).barrier()
    total_ss = smem.after(st_s)[0].load()
    for wi in range(1, n_waves):
      total_ss = total_ss + smem.after(st_s)[wi].load()
  else:
    total_ss = wsum

  inv_rms = (total_ss * UOp.const(1.0 / dim, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  k2 = UOp.range(epl, 1, AxisType.LOOP)
  d2 = tid + k2 * lsize
  wv = w[w_row, d2].load()
  if w_is_f16: wv = wv.cast(dtypes.float32)
  ov = vals.after(p1)[k2].load() * inv_rms * wv
  if out_f16: ov = ov.cast(dtypes.float16)
  st_out = out[g, d2].store(ov).end(k2)
  itag = "f16" if in_f16 else "f32"
  wtag = "f16" if w_is_f16 else "f32"
  otag = "f16" if out_f16 else "f32"
  return st_out.sink(arg=KernelInfo(f"amd_rmsnorm_dyn_{max_bt}x{C}x{dim}_{itag}_{wtag}_{otag}", opts_to_apply=()))


def run_amd_rmsnorm_dyn(x: Tensor, weight: Tensor, eps: float, *, out_f16: bool = False) -> Tensor:
  """Symbolic-T (or static-T) single-pass Wave32 RMSNorm / GroupedRMSNorm with dynamic `gs = toks * C`."""
  B, T_max, T_real = _sym_t_info(x)
  dim = int(x.shape[-1])
  C = int(weight.numel()) // dim
  assert len(x.shape) in (3, 4)
  in_u, _, in_f16 = _prep_sym_buf(x, T_max, C * dim, allow_f16=True)
  in_u = in_u.reshape((T_max * C, dim))
  wf, w_is_f16 = _ensure_contig_w(weight)
  wf = wf.reshape(C, dim)
  t_uop = T_real if isinstance(T_real, UOp) else UOp.const(dtypes.int32, int(T_real))
  kern = make_amd_rmsnorm_dyn_kernel(T_max, C, dim, float(eps), in_f16=in_f16, w_is_f16=w_is_f16, out_f16=out_f16)
  out_dt = dtypes.float16 if out_f16 else dtypes.float32
  out = UOp.alloc((T_max * C, dim), out_dt, device=x.device)
  res_full = Tensor(out.after(kern.call(out, in_u, wf.uop, t_uop)))
  if len(x.shape) == 4:
    res_full = res_full.reshape(1, T_max, C, dim)
    return res_full[:, :T_real, :, :] if isinstance(T_real, UOp) else res_full
  res_full = res_full.reshape(1, T_max, dim)
  return res_full[:, :T_real, :] if isinstance(T_real, UOp) else res_full


@functools.cache
def make_amd_hc_down_silu_f16_dyn_kernel(max_bt: int, inj_stride: int, low_rank: int, inv_count: float) -> UOp:
  assert low_rank <= 256 and low_rank % 32 == 0
  out = UOp.param(0, dtypes.float16, (max_bt, low_rank))
  di = UOp.param(1, dtypes.float32, (max_bt, inj_stride))
  t_real = UOp.param(2, dtypes.int32, (), addrspace=AddrSpace.ALU)

  bt = UOp.special(t_real, "gidx0")
  tid = UOp.special(low_rank, "lidx0")
  v = di[bt, tid].load() * UOp.const(inv_count, dtypes.float32)
  st = out[bt, tid].store(_silu_f32(v).cast(dtypes.float16))
  return st.sink(arg=KernelInfo(f"amd_hc_down_silu_f16_dyn_{max_bt}x{low_rank}_s{inj_stride}", opts_to_apply=()))


def run_amd_hc_down_silu_f16_dyn(di: Tensor, low_rank: int, count: int) -> Tensor:
  """Single-pass Wave32 `(di[:, :, :low_rank] / count).silu().half()` with zero-copy `272->260` & `T_max->toks` unwrap!"""
  B, T_max, T_real = _sym_t_info(di)
  di_u, inj_stride, _ = _prep_sym_buf(di, T_max, int(di.shape[-1]), allow_f16=False, allow_trailing_shrink=True)
  di_u = di_u.reshape((T_max, inj_stride))
  t_uop = T_real if isinstance(T_real, UOp) else UOp.const(dtypes.int32, int(T_real))
  kern = make_amd_hc_down_silu_f16_dyn_kernel(T_max, inj_stride, low_rank, 1.0 / float(count))
  out = UOp.alloc((T_max, low_rank), dtypes.float16, device=di.device)
  res_full = Tensor(out.after(kern.call(out, di_u, t_uop))).reshape(1, T_max, low_rank)
  return res_full[:, :T_real, :] if isinstance(T_real, UOp) else res_full


@functools.cache
def make_amd_hc_mix_rmsnorm_dyn_kernel(
  max_bt: int, C: int, dim: int, eps: float,
  xn_f16: bool = True, w_is_f16: bool = False, out_f16: bool = True,
  save_mixed: bool = False, mixed_f16: bool = True,
  has_dot_w: bool = False, dot_w_f16: bool = False,
) -> UOp:
  lsize = 128 if dim >= 512 else 32
  n_waves = lsize // 32
  assert dim % lsize == 0
  epl = dim // lsize
  xn_dt = dtypes.float16 if xn_f16 else dtypes.float32
  w_dt = dtypes.float16 if w_is_f16 else dtypes.float32
  out_dt = dtypes.float16 if out_f16 else dtypes.float32
  mix_dt = dtypes.float16 if mixed_f16 else dtypes.float32
  dw_dt = dtypes.float16 if dot_w_f16 else dtypes.float32

  slot = 0
  normed_out = UOp.param(slot, out_dt, (max_bt, dim)); slot += 1
  mixed_out = UOp.param(slot, mix_dt, (max_bt, dim)) if save_mixed else None
  if save_mixed: slot += 1
  dot_out = UOp.param(slot, dtypes.float32, (max_bt,)) if has_dot_w else None
  if has_dot_w: slot += 1
  up = UOp.param(slot, dtypes.float32, (max_bt, C, dim)); slot += 1
  xn = UOp.param(slot, xn_dt, (max_bt, C, dim)); slot += 1
  w = UOp.param(slot, w_dt, (dim,)); slot += 1
  dot_w = UOp.param(slot, dw_dt, (dim,)) if has_dot_w else None
  if has_dot_w: slot += 1
  t_real = UOp.param(slot, dtypes.int32, (), addrspace=AddrSpace.ALU)

  bt = UOp.special(t_real, "gidx0")
  tid = UOp.special(lsize, "lidx0")

  vals = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  init_acc = acc[0].store(UOp.const(0.0, dtypes.float32))
  inv_c = UOp.const(1.0 / C, dtypes.float32)

  k = UOp.range(epl, 0, AxisType.LOOP)
  d = tid + k * lsize
  x0 = xn[bt, 0, d].load()
  if xn_f16: x0 = x0.cast(dtypes.float32)
  m_acc = _sigmoid_f32(up[bt, 0, d].load()) * x0
  for ci in range(1, C):
    xc = xn[bt, ci, d].load()
    if xn_f16: xc = xc.cast(dtypes.float32)
    m_acc = m_acc + _sigmoid_f32(up[bt, ci, d].load()) * xc
  mv = m_acc * inv_c
  st_v = vals[k].store(mv)
  st_a = acc.after(init_acc)[0].store(acc.after(init_acc)[0].load() + mv * mv)
  p1_ops = [st_v, st_a]
  if save_mixed and mixed_out is not None:
    p1_ops.append(mixed_out[bt, d].store(mv.cast(dtypes.float16) if mixed_f16 else mv))
  p1 = UOp.group(*p1_ops).end(k)

  wsum = _wave32_sum(acc.after(p1)[0].load())
  if n_waves > 1:
    smem = UOp.alloc((n_waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    st_s = smem[tid // 32].store(wsum).barrier()
    total_ss = smem.after(st_s)[0].load()
    for wi in range(1, n_waves):
      total_ss = total_ss + smem.after(st_s)[wi].load()
  else:
    smem = None
    total_ss = wsum

  inv_rms = (total_ss * UOp.const(1.0 / dim, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  k2 = UOp.range(epl, 1, AxisType.LOOP)
  d2 = tid + k2 * lsize
  wv = w[d2].load()
  if w_is_f16: wv = wv.cast(dtypes.float32)
  nv = vals.after(p1)[k2].load() * inv_rms * wv
  st_n = normed_out[bt, d2].store(nv.cast(dtypes.float16) if out_f16 else nv)

  if has_dot_w and dot_w is not None and dot_out is not None:
    dacc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
    init_d = dacc[0].store(UOp.const(0.0, dtypes.float32))
    dwv = dot_w[d2].load()
    if dot_w_f16: dwv = dwv.cast(dtypes.float32)
    st_dacc = dacc.after(init_d)[0].store(dacc.after(init_d)[0].load() + nv * dwv)
    p2 = UOp.group(st_n, st_dacc).end(k2)
    dwsum = _wave32_sum(dacc.after(p2)[0].load())
    if n_waves > 1:
      smem2 = UOp.alloc((n_waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
      st_s2 = smem2[tid // 32].store(dwsum).barrier()
      tot_d = smem2.after(st_s2)[0].load()
      for wi in range(1, n_waves):
        tot_d = tot_d + smem2.after(st_s2)[wi].load()
    else:
      tot_d = dwsum
    st_dot = dot_out[bt.valid(tid.eq(0))].store(tot_d)
    final_u = UOp.group(p1, p2, st_dot)
  else:
    p2 = st_n.end(k2)
    final_u = UOp.group(p1, p2)

  tag = f"{'h' if xn_f16 else 'f'}{'h' if out_f16 else 'f'}{'m' if save_mixed else ''}{'d' if has_dot_w else ''}"
  return final_u.sink(arg=KernelInfo(f"amd_hc_mix_rmsnorm_dyn_{max_bt}x{C}x{dim}_{tag}", opts_to_apply=()))


@functools.cache
def make_amd_hc_mix_dyn_kernel(
  max_bt: int, C: int, dim: int,
  xn_f16: bool = True, out_f16: bool = True,
  has_dot_w: bool = False, dot_w_f16: bool = False,
) -> UOp:
  """Single-pass Wave32 `mean_c(sigmoid(up[c]) * xn[c])` (+ optional FP32 `shexp_gate_inp` dot), 0/16B LDS!"""
  lsize = 128 if dim >= 512 else 32
  n_waves = lsize // 32
  assert dim % lsize == 0
  epl = dim // lsize
  xn_dt = dtypes.float16 if xn_f16 else dtypes.float32
  out_dt = dtypes.float16 if out_f16 else dtypes.float32
  dw_dt = dtypes.float16 if dot_w_f16 else dtypes.float32

  slot = 0
  out_p = UOp.param(slot, out_dt, (max_bt, dim)); slot += 1
  dot_out = UOp.param(slot, dtypes.float32, (max_bt,)) if has_dot_w else None
  if has_dot_w: slot += 1
  up = UOp.param(slot, dtypes.float32, (max_bt, C, dim)); slot += 1
  xn = UOp.param(slot, xn_dt, (max_bt, C, dim)); slot += 1
  dot_w = UOp.param(slot, dw_dt, (dim,)) if has_dot_w else None
  if has_dot_w: slot += 1
  t_real = UOp.param(slot, dtypes.int32, (), addrspace=AddrSpace.ALU)

  bt = UOp.special(t_real, "gidx0")
  tid = UOp.special(lsize, "lidx0")
  inv_c = UOp.const(1.0 / C, dtypes.float32)

  dacc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG) if has_dot_w else None
  init_d = dacc[0].store(UOp.const(0.0, dtypes.float32)) if dacc is not None else None

  k = UOp.range(epl, 0, AxisType.LOOP)
  d = tid + k * lsize
  x0 = xn[bt, 0, d].load()
  if xn_f16: x0 = x0.cast(dtypes.float32)
  m_acc = _sigmoid_f32(up[bt, 0, d].load()) * x0
  for ci in range(1, C):
    xc = xn[bt, ci, d].load()
    if xn_f16: xc = xc.cast(dtypes.float32)
    m_acc = m_acc + _sigmoid_f32(up[bt, ci, d].load()) * xc
  mv = m_acc * inv_c
  st_o = out_p[bt, d].store(mv.cast(dtypes.float16) if out_f16 else mv)

  if has_dot_w and dacc is not None and init_d is not None and dot_w is not None and dot_out is not None:
    dwv = dot_w[d].load()
    if dot_w_f16: dwv = dwv.cast(dtypes.float32)
    st_da = dacc.after(init_d)[0].store(dacc.after(init_d)[0].load() + mv * dwv)
    p1 = UOp.group(st_o, st_da).end(k)
    dwsum = _wave32_sum(dacc.after(p1)[0].load())
    if n_waves > 1:
      smem = UOp.alloc((n_waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
      st_s = smem[tid // 32].store(dwsum).barrier()
      tot_d = smem.after(st_s)[0].load()
      for wi in range(1, n_waves):
        tot_d = tot_d + smem.after(st_s)[wi].load()
    else:
      tot_d = dwsum
    st_dot = dot_out[bt.valid(tid.eq(0))].store(tot_d)
    final_u = UOp.group(p1, st_dot)
  else:
    final_u = st_o.end(k)

  tag = f"{'h' if xn_f16 else 'f'}{'h' if out_f16 else 'f'}{'d' if has_dot_w else ''}"
  return final_u.sink(arg=KernelInfo(f"amd_hc_mix_dyn_{max_bt}x{C}x{dim}_{tag}", opts_to_apply=()))


def run_amd_hc_mix_rmsnorm_dyn(
  up: Tensor,
  xn: Tensor,
  count: int,
  dim: int,
  norm_weight: Tensor | None = None,
  norm_eps: float = 1e-6,
  *,
  out_f16: bool = True,
  save_mixed: bool = False,
  mixed_dtype: Any = dtypes.float16,
  dot_w: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
  """Single-pass Wave32 `hc_mix` + `attn_norm`/`ffn_norm` (+ optional DFlash tap + optional `sh_gl` FP32 dot)!

  Returns `(normed, mixed_or_None, dot_or_None)`.
  """
  B, T_max, T_real = _sym_t_info(up)
  up_u, _, _ = _prep_sym_buf(up, T_max, count * dim, allow_f16=False)
  up_u = up_u.reshape((T_max, count, dim))
  xn_u, _, xn_f16 = _prep_sym_buf(xn, T_max, count * dim, allow_f16=True)
  xn_u = xn_u.reshape((T_max, count, dim))
  dwf, dw_f16 = (_ensure_contig_w(dot_w) if dot_w is not None else (None, False))
  if dwf is not None: dwf = dwf.reshape(dim)
  t_uop = T_real if isinstance(T_real, UOp) else UOp.const(dtypes.int32, int(T_real))
  if norm_weight is None:
    kern = make_amd_hc_mix_dyn_kernel(
      T_max, count, dim, xn_f16=xn_f16, out_f16=out_f16,
      has_dot_w=(dwf is not None), dot_w_f16=dw_f16,
    )
    out_dt = dtypes.float16 if out_f16 else dtypes.float32
    out_buf = UOp.alloc((T_max, dim), out_dt, device=up.device)
    call_args_m: list[UOp] = [out_buf]
    dot_buf = UOp.alloc((T_max,), dtypes.float32, device=up.device) if dwf is not None else None
    if dot_buf is not None: call_args_m.append(dot_buf)
    call_args_m.extend([up_u, xn_u])
    if dwf is not None: call_args_m.append(dwf.uop)
    call_args_m.append(t_uop)
    call = kern.call(*call_args_m)
    out_full = Tensor(out_buf.after(call)).reshape(1, T_max, dim)
    out_ret = out_full[:, :T_real, :] if isinstance(T_real, UOp) else out_full
    mixed_ret = (out_ret.cast(mixed_dtype) if out_ret.dtype != mixed_dtype else out_ret) if save_mixed else None
    dot_ret = None
    if dot_buf is not None:
      df = Tensor(dot_buf.after(call)).reshape(1, T_max)
      dot_ret = df[:, :T_real] if isinstance(T_real, UOp) else df
    return out_ret, mixed_ret, dot_ret
  wf, w_is_f16 = _ensure_contig_w(norm_weight)
  wf = wf.reshape(dim)
  mixed_f16 = (mixed_dtype == dtypes.float16)
  kern = make_amd_hc_mix_rmsnorm_dyn_kernel(
    T_max, count, dim, float(norm_eps),
    xn_f16=xn_f16, w_is_f16=w_is_f16, out_f16=out_f16,
    save_mixed=save_mixed, mixed_f16=mixed_f16,
    has_dot_w=(dwf is not None), dot_w_f16=dw_f16,
  )
  out_dt = dtypes.float16 if out_f16 else dtypes.float32
  normed_buf = UOp.alloc((T_max, dim), out_dt, device=up.device)
  call_args: list[UOp] = [normed_buf]
  mixed_buf = UOp.alloc((T_max, dim), dtypes.float16 if mixed_f16 else dtypes.float32, device=up.device) if save_mixed else None
  if mixed_buf is not None: call_args.append(mixed_buf)
  dot_buf = UOp.alloc((T_max,), dtypes.float32, device=up.device) if dwf is not None else None
  if dot_buf is not None: call_args.append(dot_buf)
  call_args.extend([up_u, xn_u, wf.uop])
  if dwf is not None: call_args.append(dwf.uop)
  call_args.append(t_uop)
  call = kern.call(*call_args)

  normed_full = Tensor(normed_buf.after(call)).reshape(1, T_max, dim)
  normed_ret = normed_full[:, :T_real, :] if isinstance(T_real, UOp) else normed_full
  mixed_ret = None
  if mixed_buf is not None:
    mf = Tensor(mixed_buf.after(call)).reshape(1, T_max, dim)
    mixed_ret = mf[:, :T_real, :] if isinstance(T_real, UOp) else mf
  dot_ret = None
  if dot_buf is not None:
    df = Tensor(dot_buf.after(call)).reshape(1, T_max)
    dot_ret = df[:, :T_real] if isinstance(T_real, UOp) else df
  return normed_ret, mixed_ret, dot_ret


@functools.cache
def make_amd_hc_residual_rmsnorm_dyn_kernel(
  max_bt: int, C: int, dim: int, eps: float,
  w_is_f16: bool = False, inject_stride: int = 4, inject_off: int = 0, inject_scale: float = 1.0,
  n_outs: int = 1, out_f16_mask: int = 0, gated_out_idx: int = -1,
  xn_f16: bool = True, compute_xn: bool = True,
) -> UOp:
  lsize = 128 if dim >= 512 else 32
  n_waves = lsize // 32
  assert dim % lsize == 0 and n_outs >= 1
  epl = dim // lsize
  w_dt = dtypes.float16 if w_is_f16 else dtypes.float32
  xn_dt = dtypes.float16 if xn_f16 else dtypes.float32

  slot = 0
  xs_next = UOp.param(slot, dtypes.float32, (max_bt, C, dim)); slot += 1
  xn_next = UOp.param(slot, xn_dt, (max_bt, C, dim)) if compute_xn else None
  if compute_xn: slot += 1
  xs = UOp.param(slot, dtypes.float32, (max_bt, C, dim)); slot += 1
  sub_outs = []
  for oi in range(n_outs):
    odt = dtypes.float16 if ((out_f16_mask >> oi) & 1) else dtypes.float32
    sub_outs.append(UOp.param(slot, odt, (max_bt, dim))); slot += 1
  inject = UOp.param(slot, dtypes.float32, (max_bt, inject_stride)); slot += 1
  w = UOp.param(slot, w_dt, (C, dim)) if compute_xn else None
  if compute_xn: slot += 1
  gate_logit = UOp.param(slot, dtypes.float32, (max_bt,)) if gated_out_idx >= 0 else None
  if gated_out_idx >= 0: slot += 1
  t_real = UOp.param(slot, dtypes.int32, (), addrspace=AddrSpace.ALU)

  g = UOp.special(t_real * C, "gidx0")
  tid = UOp.special(lsize, "lidx0")
  bt = g // C
  c = g % C

  inj_raw = inject[bt, UOp.const(inject_off, dtypes.int32) + c].load()
  if inject_scale != 1.0:
    inj_raw = inj_raw * UOp.const(inject_scale, dtypes.float32)
  scale2 = _sigmoid_f32(inj_raw) * UOp.const(2.0, dtypes.float32)
  g_sig = _sigmoid_f32(gate_logit[bt].load()) if gate_logit is not None else None

  def _load_o(oi: int, d_idx: UOp) -> UOp:
    v = sub_outs[oi][bt, d_idx].load()
    if (out_f16_mask >> oi) & 1:
      v = v.cast(dtypes.float32)
    return v * g_sig if oi == gated_out_idx else v

  if not compute_xn:
    k = UOp.range(epl, 0, AxisType.LOOP)
    d = tid + k * lsize
    ov = _load_o(0, d)
    for oi in range(1, n_outs):
      ov = ov + _load_o(oi, d)
    st_xs = xs_next[bt, c, d].store(xs[bt, c, d].load() + ov * scale2).end(k)
    gtag = f"_g{gated_out_idx}" if gated_out_idx >= 0 else ""
    return st_xs.sink(arg=KernelInfo(f"amd_hc_res{n_outs}{gtag}_dyn_{max_bt}x{C}x{dim}_m{out_f16_mask}", opts_to_apply=()))

  vals = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  init_acc = acc[0].store(UOp.const(0.0, dtypes.float32))

  k = UOp.range(epl, 0, AxisType.LOOP)
  d = tid + k * lsize
  ov = _load_o(0, d)
  for oi in range(1, n_outs):
    ov = ov + _load_o(oi, d)
  xv = xs[bt, c, d].load() + ov * scale2
  st_xs = xs_next[bt, c, d].store(xv)
  st_v = vals[k].store(xv)
  st_a = acc.after(init_acc)[0].store(acc.after(init_acc)[0].load() + xv * xv)
  p1 = UOp.group(st_xs, st_v, st_a).end(k)

  wsum = _wave32_sum(acc.after(p1)[0].load())
  if n_waves > 1:
    smem = UOp.alloc((n_waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    st_s = smem[tid // 32].store(wsum).barrier()
    total_ss = smem.after(st_s)[0].load()
    for wi in range(1, n_waves):
      total_ss = total_ss + smem.after(st_s)[wi].load()
  else:
    total_ss = wsum

  inv_rms = (total_ss * UOp.const(1.0 / dim, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  k2 = UOp.range(epl, 1, AxisType.LOOP)
  d2 = tid + k2 * lsize
  assert w is not None and xn_next is not None
  wv = w[c, d2].load()
  if w_is_f16: wv = wv.cast(dtypes.float32)
  xnv = vals.after(p1)[k2].load() * inv_rms * wv
  st_xn = xn_next[bt, c, d2].store(xnv.cast(dtypes.float16) if xn_f16 else xnv).end(k2)
  tag = f"{'h' if w_is_f16 else 'f'}{'h' if xn_f16 else 'f'}_m{out_f16_mask}"
  gtag = f"_g{gated_out_idx}" if gated_out_idx >= 0 else ""
  return UOp.group(p1, st_xn).sink(arg=KernelInfo(f"amd_hc_res{n_outs}{gtag}_rmsnorm_dyn_{max_bt}x{C}x{dim}_{tag}", opts_to_apply=()))


def run_amd_hc_residual_rmsnorm_dyn(
  xs: Tensor, sub_out: Tensor | tuple[Tensor, ...], inject: Tensor,
  weight: Tensor | None, eps: float,
  inject_off: int = 0, inject_scale: float = 1.0, extra_dep: UOp | None = None,
  gated_out_idx: int = -1, gate_logit: Tensor | None = None,
  xn_f16: bool = True, compute_xn: bool = True,
) -> tuple[Tensor, Tensor | None]:
  """Symbolic-T (or static-T) fused HC Residual Inject+Add (+ MoE+Shexp+Gate) + GroupedRMSNorm (`gs = toks * C`)!"""
  B, T_max, T_real = _sym_t_info(xs)
  C, D = int(xs.shape[2]), int(xs.shape[3])
  xs_u, _, _ = _prep_sym_buf(xs, T_max, C * D, allow_f16=False)
  xs_u = xs_u.reshape((T_max, C, D))

  outs_t = sub_out if isinstance(sub_out, tuple) else (sub_out,)
  out_uops: list[UOp] = []
  out_f16_mask = 0
  for oi, o in enumerate(outs_t):
    ou, _, is_h = _prep_sym_buf(o, T_max, D, allow_f16=True)
    out_uops.append(ou.reshape((T_max, D)))
    if is_h:
      out_f16_mask |= (1 << oi)

  inj_u, inj_stride, _ = _prep_sym_buf(inject, T_max, int(inject.shape[-1]), allow_f16=False, allow_trailing_shrink=True)
  inj_u = inj_u.reshape((T_max, inj_stride))

  wf, w_is_f16 = (_ensure_contig_w(weight) if (compute_xn and weight is not None) else (None, False))
  if wf is not None: wf = wf.reshape(C, D)

  gl_u: UOp | None = None
  if gated_out_idx >= 0 and gate_logit is not None:
    gl_u, _, _ = _prep_sym_buf(gate_logit, T_max, 1, allow_f16=False)
    gl_u = gl_u.reshape((T_max,))

  t_uop = T_real if isinstance(T_real, UOp) else UOp.const(dtypes.int32, int(T_real))
  kern = make_amd_hc_residual_rmsnorm_dyn_kernel(
    T_max, C, D, float(eps),
    w_is_f16=w_is_f16, inject_stride=inj_stride, inject_off=inject_off, inject_scale=float(inject_scale),
    n_outs=len(out_uops), out_f16_mask=out_f16_mask,
    gated_out_idx=gated_out_idx if gl_u is not None else -1,
    xn_f16=xn_f16, compute_xn=compute_xn,
  )
  xs_next = UOp.alloc((T_max, C, D), dtypes.float32, device=xs.device)
  xn_next = UOp.alloc((T_max, C, D), dtypes.float16 if xn_f16 else dtypes.float32, device=xs.device) if compute_xn else None
  call_args: list[UOp] = [xs_next]
  if xn_next is not None: call_args.append(xn_next)
  call_args.append(xs_u)
  call_args.extend(out_uops)
  call_args.append(inj_u)
  if wf is not None: call_args.append(wf.uop)
  if gl_u is not None: call_args.append(gl_u)
  call_args.append(t_uop)
  call = kern.call(*call_args)

  deps = (call, extra_dep) if extra_dep is not None else (call,)
  xs_full = Tensor(xs_next.after(*deps)).reshape(1, T_max, C, D)
  xs_ret = xs_full[:, :T_real, :, :] if isinstance(T_real, UOp) else xs_full
  xn_ret = None
  if xn_next is not None:
    xn_full = Tensor(xn_next.after(*deps)).reshape(1, T_max, C, D)
    xn_ret = xn_full[:, :T_real, :, :] if isinstance(T_real, UOp) else xn_full
  return xs_ret, xn_ret


@functools.cache
def make_amd_attn_gate_f16_dyn_kernel(max_bt: int, n_heads: int, head_dim: int, attn_f16: bool = False) -> UOp:
  assert head_dim <= 256 and head_dim % 32 == 0
  a_dt = dtypes.float16 if attn_f16 else dtypes.float32
  out = UOp.param(0, dtypes.float16, (max_bt, n_heads, head_dim))
  attn = UOp.param(1, a_dt, (n_heads, max_bt, head_dim))
  q_raw = UOp.param(2, dtypes.float32, (max_bt, n_heads, 2, head_dim))
  t_real = UOp.param(3, dtypes.int32, (), addrspace=AddrSpace.ALU)

  g = UOp.special(t_real * n_heads, "gidx0")
  d = UOp.special(head_dim, "lidx0")
  bt = g // n_heads
  h = g % n_heads

  av = attn[h, bt, d].load()
  if attn_f16: av = av.cast(dtypes.float32)
  gv = _sigmoid_f32(q_raw[bt, h, 1, d].load())
  st = out[bt, h, d].store((av * gv).cast(dtypes.float16))
  return st.sink(arg=KernelInfo(f"amd_attn_gate_f16_dyn_{max_bt}x{n_heads}x{head_dim}_{'h' if attn_f16 else 'f'}", opts_to_apply=()))


def run_amd_attn_gate_f16_dyn(
  attn_bh: Tensor,
  q_raw: Tensor,
  n_heads: int,
  head_dim: int,
  *,
  extra_dep: UOp | None = None,
) -> Tensor:
  """Single-pass Wave32 `(attn.transpose(1,2) * gate.sigmoid()).half()` (`gs = toks * H, ls = D`)!

  Replaces `E_512_2_4_8_16_4` + `E_(p2*256)_4_4` (12.5% SIMD `ls=[4,1,1]`) + `pad_to` + `.half()` with 1 kernel!
  """
  B = int(attn_bh.shape[0])
  assert B == 1 and int(attn_bh.shape[1]) == n_heads and int(attn_bh.shape[3]) == head_dim
  T_real = attn_bh.shape[2]
  T_max = int(attn_bh.max_shape[2]) if isinstance(T_real, UOp) else int(T_real)

  # Unwrap attn_bh (1, H, T_real, D) from (1, H, T_max, D) with ZERO copy!
  au = unwrap_padded_tok_buf(attn_bh, T_max, n_heads * head_dim, want_f16=None)
  if au is not None:
    a_uop, _, a_f16 = au
  else:
    ap = attn_bh if isinstance(attn_bh.numel(), int) else attn_bh.pad_to((1, n_heads, T_max, head_dim))
    if ap.dtype == dtypes.float16:
      a_uop, a_f16 = ap.contiguous().uop, True
    else:
      a_uop, a_f16 = _ensure_contig_f32(ap).uop, False
  a_uop = a_uop.reshape((n_heads, T_max, head_dim))

  q_uop, _, _ = _prep_sym_buf(q_raw, T_max, n_heads * 2 * head_dim, allow_f16=False)
  q_uop = q_uop.reshape((T_max, n_heads, 2, head_dim))

  t_uop = T_real if isinstance(T_real, UOp) else UOp.const(dtypes.int32, int(T_real))
  kern = make_amd_attn_gate_f16_dyn_kernel(T_max, n_heads, head_dim, attn_f16=a_f16)
  out = UOp.alloc((T_max, n_heads, head_dim), dtypes.float16, device=attn_bh.device)
  call = kern.call(out, a_uop, q_uop, t_uop)
  deps = (call, extra_dep) if extra_dep is not None else (call,)
  res_full = Tensor(out.after(*deps)).reshape(1, T_max, n_heads * head_dim)
  return res_full[:, :T_real, :] if isinstance(T_real, UOp) else res_full
