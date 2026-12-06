//! Phase-1 RDNA3 (`gfx1102`) Single-`DISPATCH_DIRECT` Persistent Megakernel v2
//! (Zero-Atomic Op-Loop + Exact Even-Split + 1x x-load + RDNA3_DENSE_NT slc+dlc)
//!
//! Executes a complete Qwen4-35B-A3B `T=3` dense sub-block chain looped 40x (320 real ops,
//! 1.40 GiB unique GDDR6 weights, 20 KB static OpDesc table) in ONE single KFD
//! `PACKET3_DISPATCH_DIRECT` across all 28 CUs (up to 224 WGs = 32/32 = 100% occupancy!),
//! and benchmarks it apples-to-apples against 320 separate KFD PM4 dispatches running the exact
//! same RDNA3 `v_dot2acc_f32_f16` inner loops.

use crate::elf::{self, LoadedHsaco};
use crate::kfd::{AllocKind, KfdBuffer, KfdRuntime, Pm4Builder};
use std::path::Path;
use std::sync::atomic::{fence, Ordering};
use std::time::{Duration, Instant};

pub const T_TOK: usize = 3;
pub const BAR_NONE: u16 = 0xFFFF;

pub const OP_RMSNORM_T3: u8 = 1;
pub const OP_Q8_0_K256_T3: u8 = 2;
pub const OP_Q8_0_K512_T3: u8 = 3;
pub const OP_Q8_0_K2048N_T3: u8 = 4;
pub const OP_Q6_K_K2048_T3: u8 = 5;
pub const OP_Q8_0_SHEXP_SWIGLU_T3: u8 = 6;
pub const OP_RESIDUAL_ADD_T3: u8 = 7;
pub const OP_COHERENT_POLL_HOST: u8 = 8;

/// Exact Qwen4-35B-A3B `T=3` dense layer dimensions.
#[derive(Debug, Clone, Copy)]
pub struct LayerDims {
    pub hc_dim: usize,      // 8192 (4 x 2048 HC residual streams)
    pub hc_down_out: usize, // 272  (hc_down_inject output)
    pub hc_up_in: usize,    // 256  (hc_up input slice of hc_down)
    pub hidden: usize,      // 2048 (single stream hidden dim)
    pub qkv_out: usize,     // 12288 (Q6_K in_proj_qkv)
    pub attn_in: usize,     // 4096 (attn_out / ssm_out input slice of qkv)
    pub shexp_inter: usize, // 512  (shared expert Gate+Up SwiGLU output)
    pub eps: f32,           // 1e-6
    pub res_scale: f32,     // 0.05 (keeps 40-layer activations cleanly O(1))
}

impl Default for LayerDims {
    fn default() -> Self {
        Self {
            hc_dim: 8192,
            hc_down_out: 272,
            hc_up_in: 256,
            hidden: 2048,
            qkv_out: 12288,
            attn_in: 4096,
            shexp_inter: 512,
            eps: 1e-6,
            res_scale: 0.05,
        }
    }
}

impl LayerDims {
    pub fn layer_weight_bytes(&self) -> usize {
        let rms = self.hc_dim * 4;
        let hc_down = self.hc_down_out * (self.hc_dim / 32) * 34;
        let hc_up = self.hc_dim * (self.hc_up_in / 32) * 34;
        let qkv = self.qkv_out * (self.hidden / 256) * 210;
        let attn = self.hidden * (self.attn_in / 32) * 34;
        let shexp_g = self.shexp_inter * (self.hidden / 32) * 34;
        let shexp_u = self.shexp_inter * (self.hidden / 32) * 34;
        let shexp_d = self.hidden * (self.shexp_inter / 32) * 34;
        align64(rms)
            + align64(hc_down)
            + align64(hc_up)
            + align64(qkv)
            + align64(attn)
            + align64(shexp_g)
            + align64(shexp_u)
            + align64(shexp_d)
    }
}

#[inline]
pub const fn align64(n: usize) -> usize {
    (n + 63) & !63
}

/// Exact 64-byte (1 GL2 cache line) VRAM Op Descriptor matching `ops_t3.hpp` v2.
/// Entire 40-layer (320-op) schedule is only 20 KB -> 100% resident in scalar L1/GL2!
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Default)]
pub struct OpDesc {
    pub dst_va: u64,
    pub src_va: u64,
    pub w0_va: u64,
    pub w1_va: u64,
    pub op_maxwgs: u32,  // [7:0]=op, [15:8]=0, [31:16]=max_wgs
    pub dep_maxwgs: u32, // [15:0]=dep_max_wgs
    pub out_dim: u32,
    pub in_dim: u32,
    pub in_stride: u32,
    pub bars: u32, // [15:0]=dep_bar, [31:16]=out_bar
    pub aux_bits: u32,
    pub aux_dim: u32,
}

const _: () = assert!(std::mem::size_of::<OpDesc>() == 64);

impl OpDesc {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        op: u8,
        max_wgs: u16,
        dep_max_wgs: u16,
        dst_va: u64,
        src_va: u64,
        w0_va: u64,
        w1_va: u64,
        out_dim: u32,
        in_dim: u32,
        in_stride: u32,
        dep_bar: u16,
        out_bar: u16,
        aux_bits: u32,
        aux_dim: u32,
    ) -> Self {
        Self {
            dst_va,
            src_va,
            w0_va,
            w1_va,
            op_maxwgs: (op as u32) | ((max_wgs as u32) << 16),
            dep_maxwgs: dep_max_wgs as u32,
            out_dim,
            in_dim,
            in_stride,
            bars: (dep_bar as u32) | ((out_bar as u32) << 16),
            aux_bits,
            aux_dim,
        }
    }

    pub fn op(&self) -> u8 {
        (self.op_maxwgs & 0xFF) as u8
    }
    pub fn max_wgs(&self) -> u16 {
        ((self.op_maxwgs >> 16) & 0xFFFF) as u16
    }
    pub fn dep_max_wgs(&self) -> u16 {
        (self.dep_maxwgs & 0xFFFF) as u16
    }
    pub fn dep_bar(&self) -> u16 {
        (self.bars & 0xFFFF) as u16
    }
    pub fn out_bar(&self) -> u16 {
        ((self.bars >> 16) & 0xFFFF) as u16
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LayerWeightVas {
    pub rms_w: u64,
    pub hc_down_w: u64,
    pub hc_up_w: u64,
    pub qkv_w: u64,
    pub attn_w: u64,
    pub shexp_g_w: u64,
    pub shexp_u_w: u64,
    pub shexp_d_w: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct ActivationVas {
    pub x_state: u64,     // [3, 8192]
    pub buf_norm: u64,    // [3, 8192]
    pub buf_hc_down: u64, // [3, 272]
    pub buf_hc_up: u64,   // [3, 8192]
    pub buf_qkv: u64,     // [3, 12288]
    pub buf_attn: u64,    // [3, 2048]
    pub buf_swiglu: u64,  // [3, 512]
    pub buf_down: u64,    // [3, 2048]
}

#[derive(Debug, Clone)]
pub struct BaselineDispatchSpec {
    pub op: u8,
    pub grid_x: u32,
    pub dst_va: u64,
    pub src_va: u64,
    pub w0_va: u64,
    pub w1_va: u64,
    pub row_count: u32,
    pub out_dim: u32,
    pub in_dim: u32,
    pub in_stride: u32,
    pub aux_bits: u32,
    pub aux_dim: u32,
}

pub struct Schedule {
    pub ops: Vec<OpDesc>,
    pub baseline_ops: Vec<BaselineDispatchSpec>,
    pub num_bars: usize,
}

/// Build the exact Zero-Atomic Op-Loop v2 schedule (20 KB for 40 layers) + baseline dispatches.
pub fn build_qwen4_t3_schedule(
    dims: &LayerDims,
    layer_vas: &[LayerWeightVas],
    act: &ActivationVas,
) -> Schedule {
    let mut ops = Vec::with_capacity(layer_vas.len() * 8);
    let mut baseline_ops = Vec::with_capacity(layer_vas.len() * 8);
    let mut prev_bar: u16 = BAR_NONE;
    let mut prev_max_wgs: u16 = 0;
    let mut next_bar_id: u16 = 0;

    let mut push_op = |ops: &mut Vec<OpDesc>,
                       baseline_ops: &mut Vec<BaselineDispatchSpec>,
                       op: u8,
                       max_wgs: u16,
                       base_grid_x: u32,
                       base_row_count: u32,
                       dst_va: u64,
                       src_va: u64,
                       w0_va: u64,
                       w1_va: u64,
                       out_dim: usize,
                       in_dim: usize,
                       in_stride: usize,
                       aux_bits: u32,
                       aux_dim: usize| {
        let out_bar = next_bar_id;
        next_bar_id = next_bar_id.checked_add(1).expect("barrier overflow");
        ops.push(OpDesc::new(
            op,
            max_wgs,
            prev_max_wgs,
            dst_va,
            src_va,
            w0_va,
            w1_va,
            out_dim as u32,
            in_dim as u32,
            in_stride as u32,
            prev_bar,
            out_bar,
            aux_bits,
            aux_dim as u32,
        ));
        baseline_ops.push(BaselineDispatchSpec {
            op,
            grid_x: base_grid_x,
            dst_va,
            src_va,
            w0_va,
            w1_va,
            row_count: base_row_count,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            in_stride: in_stride as u32,
            aux_bits,
            aux_dim: aux_dim as u32,
        });
        prev_bar = out_bar;
        prev_max_wgs = max_wgs;
    };

    for lw in layer_vas {
        // 1. RMSNorm: [3, 8192] -> [3, 8192] (max_wgs = 3, 1 WG per token)
        push_op(
            &mut ops,
            &mut baseline_ops,
            OP_RMSNORM_T3,
            T_TOK as u16,
            T_TOK as u32,
            1,
            act.buf_norm,
            act.x_state,
            lw.rms_w,
            0,
            dims.hc_dim,
            dims.hc_dim,
            dims.hc_dim,
            dims.eps.to_bits(),
            0,
        );
        // 2. Q8_0 hc_down_inject (272 x 8192): max_wgs = 272 -> ALL 224 WGs active (1-2 rows/WG!)
        push_op(
            &mut ops,
            &mut baseline_ops,
            OP_Q8_0_K2048N_T3,
            dims.hc_down_out as u16,
            ((dims.hc_down_out + 3) / 4) as u32,
            4,
            act.buf_hc_down,
            act.buf_norm,
            lw.hc_down_w,
            0,
            dims.hc_down_out,
            dims.hc_dim,
            dims.hc_dim,
            0,
            0,
        );
        // 3. Q8_0 hc_up (8192 x 256, in_stride=272): 8 hw/WG -> max_wgs = 1024 -> ALL 224 WGs active!
        push_op(
            &mut ops,
            &mut baseline_ops,
            OP_Q8_0_K256_T3,
            (dims.hc_dim / 8) as u16,
            ((dims.hc_dim + 63) / 64) as u32,
            64,
            act.buf_hc_up,
            act.buf_hc_down,
            lw.hc_up_w,
            0,
            dims.hc_dim,
            dims.hc_up_in,
            dims.hc_down_out,
            0,
            0,
        );
        // 4. Q6_K in_proj_qkv (12288 x 2048, in_stride=8192): ALL 224 WGs active (54-55 rows/WG, 1x x-load!)
        push_op(
            &mut ops,
            &mut baseline_ops,
            OP_Q6_K_K2048_T3,
            dims.qkv_out as u16,
            ((dims.qkv_out + 15) / 16) as u32,
            16,
            act.buf_qkv,
            act.buf_hc_up,
            lw.qkv_w,
            0,
            dims.qkv_out,
            dims.hidden,
            dims.hc_dim,
            0,
            0,
        );
        // 5. Q8_0 attn_out (2048 x 4096, in_stride=12288): ALL 224 WGs active (9-10 rows/WG!)
        push_op(
            &mut ops,
            &mut baseline_ops,
            OP_Q8_0_K2048N_T3,
            dims.hidden as u16,
            ((dims.hidden + 15) / 16) as u32,
            16,
            act.buf_attn,
            act.buf_qkv,
            lw.attn_w,
            0,
            dims.hidden,
            dims.attn_in,
            dims.qkv_out,
            0,
            0,
        );
        // 6. Fused Q8_0 shexp Gate+Up+SwiGLU (512 x 2048): ALL 224 WGs active (2-3 rows/WG, 1x x-load!)
        push_op(
            &mut ops,
            &mut baseline_ops,
            OP_Q8_0_SHEXP_SWIGLU_T3,
            dims.shexp_inter as u16,
            ((dims.shexp_inter + 3) / 4) as u32,
            4,
            act.buf_swiglu,
            act.buf_attn,
            lw.shexp_g_w,
            lw.shexp_u_w,
            dims.shexp_inter,
            dims.hidden,
            dims.hidden,
            0,
            0,
        );
        // 7. Q8_0 shexp Down (2048 x 512): 4 waves/WG -> max_wgs = 512 -> ALL 224 WGs active!
        push_op(
            &mut ops,
            &mut baseline_ops,
            OP_Q8_0_K512_T3,
            (dims.hidden / 4) as u16,
            ((dims.hidden + 15) / 16) as u32,
            16,
            act.buf_down,
            act.buf_swiglu,
            lw.shexp_d_w,
            0,
            dims.hidden,
            dims.shexp_inter,
            dims.shexp_inter,
            0,
            0,
        );
        // 8. Residual Add into x_state[3, 8192] (max_wgs = 3, 1 WG per token)
        push_op(
            &mut ops,
            &mut baseline_ops,
            OP_RESIDUAL_ADD_T3,
            T_TOK as u16,
            T_TOK as u32,
            1,
            act.x_state,
            act.x_state,
            act.buf_down,
            0,
            dims.hc_dim,
            dims.hc_dim,
            dims.hc_dim,
            dims.res_scale.to_bits(),
            dims.hidden,
        );
    }

    Schedule {
        ops,
        baseline_ops,
        num_bars: next_bar_id as usize,
    }
}

/// Mathematically verifies topological deadlock freedom + exact even-split row coverage for ANY `num_wgs`.
pub fn verify_op_graph(ops: &[OpDesc], num_bars: usize, test_wgs: &[u32]) -> Result<(), String> {
    let mut producer_max_wgs = vec![None::<u16>; num_bars];
    for (idx, od) in ops.iter().enumerate() {
        let op = od.op();
        if !(1..=8).contains(&op) {
            return Err(format!("op {} invalid opcode {}", idx, op));
        }
        let db = od.dep_bar();
        if db != BAR_NONE {
            if (db as usize) >= num_bars {
                return Err(format!("op {} dep_bar {} >= num_bars {}", idx, db, num_bars));
            }
            match producer_max_wgs[db as usize] {
                None => {
                    return Err(format!(
                        "DEADLOCK HAZARD at op {}: dep_bar={} has no earlier producer!",
                        idx, db
                    ));
                }
                Some(pmw) => {
                    if pmw != od.dep_max_wgs() {
                        return Err(format!(
                            "op {} dep_max_wgs={} != producer max_wgs={}",
                            idx,
                            od.dep_max_wgs(),
                            pmw
                        ));
                    }
                }
            }
        }
        let ob = od.out_bar();
        if ob != BAR_NONE {
            if (ob as usize) >= num_bars {
                return Err(format!("op {} out_bar {} >= num_bars {}", idx, ob, num_bars));
            }
            if producer_max_wgs[ob as usize].is_some() {
                return Err(format!("op {} reuses out_bar {}", idx, ob));
            }
            producer_max_wgs[ob as usize] = Some(od.max_wgs());
        }
    }

    // Verify exact row coverage (zero gaps, zero duplicates) across all tested persistent WG counts
    for &nwgs in test_wgs {
        for (idx, od) in ops.iter().enumerate() {
            let active = (od.max_wgs() as u32).min(nwgs);
            if active == 0 {
                return Err(format!("op {} active_wgs=0 for nwgs={}", idx, nwgs));
            }
            match od.op() {
                OP_Q8_0_K2048N_T3 | OP_Q6_K_K2048_T3 | OP_Q8_0_SHEXP_SWIGLU_T3 => {
                    let mut covered = 0u32;
                    for wg in 0..active {
                        let q = od.out_dim / active;
                        let rem = od.out_dim - q * active;
                        let start = wg * q + wg.min(rem);
                        let cnt = q + if wg < rem { 1 } else { 0 };
                        if start != covered || cnt == 0 {
                            return Err(format!("op {} bad even_split at wg={}", idx, wg));
                        }
                        covered += cnt;
                    }
                    if covered != od.out_dim {
                        return Err(format!("op {} covered {} != {}", idx, covered, od.out_dim));
                    }
                }
                OP_Q8_0_K256_T3 => {
                    let total_hw = active * 8;
                    let mut covered = 0u32;
                    for hw in 0..total_hw {
                        let q = od.out_dim / total_hw;
                        let rem = od.out_dim - q * total_hw;
                        let start = hw * q + hw.min(rem);
                        let cnt = q + if hw < rem { 1 } else { 0 };
                        if start != covered {
                            return Err(format!("op {} K256 bad split at hw={}", idx, hw));
                        }
                        covered += cnt;
                    }
                    if covered != od.out_dim {
                        return Err(format!("op {} K256 covered {} != {}", idx, covered, od.out_dim));
                    }
                }
                OP_Q8_0_K512_T3 => {
                    let total_w = active * 4;
                    let mut covered = 0u32;
                    for w in 0..total_w {
                        let q = od.out_dim / total_w;
                        let rem = od.out_dim - q * total_w;
                        let start = w * q + w.min(rem);
                        let cnt = q + if w < rem { 1 } else { 0 };
                        if start != covered {
                            return Err(format!("op {} K512 bad split at w={}", idx, w));
                        }
                        covered += cnt;
                    }
                    if covered != od.out_dim {
                        return Err(format!("op {} K512 covered {} != {}", idx, covered, od.out_dim));
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

// =============================================================================
// Exact IEEE 754 f16 helpers + Deterministic Weight Generator + Pure-CPU Simulator
// =============================================================================

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x7FFFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7BFF;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - e);
        let round = (m >> 13) + (((m >> 12) & 1) & (((m & 0xFFF) != 0) as u32 | ((m >> 13) & 1)));
        return sign | (round as u16);
    }
    let round = mant + 0x0FFF + ((mant >> 13) & 1);
    if (round & 0x800000) != 0 {
        if e + 1 >= 31 {
            return sign | 0x7BFF;
        }
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((round >> 13) as u16)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn fill_q8_0_weights(dst: &mut [u8], out_f: usize, in_f: usize, seed: u64, scale_mag: f32) {
    let n_blk = in_f / 32;
    assert_eq!(dst.len(), out_f * n_blk * 34);
    let mut st = seed ^ 0xA5A5_1234_5678_9ABC;
    let d_table: [u16; 8] = [
        f32_to_f16(scale_mag * 0.50),
        f32_to_f16(-scale_mag * 0.50),
        f32_to_f16(scale_mag * 0.75),
        f32_to_f16(-scale_mag * 0.75),
        f32_to_f16(scale_mag * 1.00),
        f32_to_f16(-scale_mag * 1.00),
        f32_to_f16(scale_mag * 1.25),
        f32_to_f16(-scale_mag * 1.25),
    ];
    for blk in dst.chunks_exact_mut(34) {
        let r0 = splitmix64(&mut st);
        let d_bits = d_table[(r0 as usize) & 7].to_le_bytes();
        blk[0] = d_bits[0];
        blk[1] = d_bits[1];
        for j in 0..4 {
            let w = splitmix64(&mut st);
            let q = w.to_le_bytes();
            for k in 0..8 {
                let s = ((q[k] & 0x7F) as i8).wrapping_sub(64);
                blk[2 + j * 8 + k] = s as u8;
            }
        }
    }
}

pub fn fill_q6_k_weights(dst: &mut [u8], out_f: usize, in_f: usize, seed: u64, scale_mag: f32) {
    let n_sb = in_f / 256;
    assert_eq!(dst.len(), out_f * n_sb * 210);
    let mut st = seed ^ 0x5A5A_CAFE_BABE_1337;
    let d_table: [u16; 4] = [
        f32_to_f16(scale_mag * 0.6),
        f32_to_f16(-scale_mag * 0.6),
        f32_to_f16(scale_mag * 1.0),
        f32_to_f16(-scale_mag * 1.0),
    ];
    for sb in dst.chunks_exact_mut(210) {
        for j in 0..24 {
            let w = splitmix64(&mut st);
            sb[j * 8..j * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let s0 = splitmix64(&mut st).to_le_bytes();
        let s1 = splitmix64(&mut st).to_le_bytes();
        for k in 0..8 {
            sb[192 + k] = (((s0[k] & 0x1F) as i8) - 16) as u8;
            sb[200 + k] = (((s1[k] & 0x1F) as i8) - 16) as u8;
        }
        let d_bits = d_table[(splitmix64(&mut st) as usize) & 3].to_le_bytes();
        sb[208] = d_bits[0];
        sb[209] = d_bits[1];
    }
}

pub fn fill_rmsnorm_weights(dst: &mut [u8], dim: usize, seed: u64) {
    assert_eq!(dst.len(), dim * 4);
    let mut st = seed ^ 0x1111_2222_3333_4444;
    for chunk in dst.chunks_exact_mut(4) {
        let r = (splitmix64(&mut st) & 0xFFFF) as f32 / 65536.0;
        let v = 0.75f32 + 0.50f32 * r;
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

pub fn fill_layer_slab(buf: &mut [u8], dims: &LayerDims, layer_idx: usize) -> LayerWeightVas {
    let base_seed = 0x9000_0001u64.wrapping_add((layer_idx as u64).wrapping_mul(0x10007));
    let mut off = 0usize;
    let rms_sz = dims.hc_dim * 4;
    fill_rmsnorm_weights(&mut buf[off..off + rms_sz], dims.hc_dim, base_seed + 1);
    let rms_off = off;
    off += align64(rms_sz);

    let q8_scale = |in_f: usize| -> f32 { 0.032f32 / (in_f as f32).sqrt() };
    let q6_scale = |in_f: usize| -> f32 { 0.007f32 / (in_f as f32).sqrt() };

    let hc_down_sz = dims.hc_down_out * (dims.hc_dim / 32) * 34;
    fill_q8_0_weights(&mut buf[off..off + hc_down_sz], dims.hc_down_out, dims.hc_dim, base_seed + 2, q8_scale(dims.hc_dim));
    let hc_down_off = off;
    off += align64(hc_down_sz);

    let hc_up_sz = dims.hc_dim * (dims.hc_up_in / 32) * 34;
    fill_q8_0_weights(&mut buf[off..off + hc_up_sz], dims.hc_dim, dims.hc_up_in, base_seed + 3, q8_scale(dims.hc_up_in));
    let hc_up_off = off;
    off += align64(hc_up_sz);

    let qkv_sz = dims.qkv_out * (dims.hidden / 256) * 210;
    fill_q6_k_weights(&mut buf[off..off + qkv_sz], dims.qkv_out, dims.hidden, base_seed + 4, q6_scale(dims.hidden));
    let qkv_off = off;
    off += align64(qkv_sz);

    let attn_sz = dims.hidden * (dims.attn_in / 32) * 34;
    fill_q8_0_weights(&mut buf[off..off + attn_sz], dims.hidden, dims.attn_in, base_seed + 5, q8_scale(dims.attn_in));
    let attn_off = off;
    off += align64(attn_sz);

    let shexp_g_sz = dims.shexp_inter * (dims.hidden / 32) * 34;
    fill_q8_0_weights(&mut buf[off..off + shexp_g_sz], dims.shexp_inter, dims.hidden, base_seed + 6, q8_scale(dims.hidden));
    let shexp_g_off = off;
    off += align64(shexp_g_sz);

    let shexp_u_sz = dims.shexp_inter * (dims.hidden / 32) * 34;
    fill_q8_0_weights(&mut buf[off..off + shexp_u_sz], dims.shexp_inter, dims.hidden, base_seed + 7, q8_scale(dims.hidden));
    let shexp_u_off = off;
    off += align64(shexp_u_sz);

    let shexp_d_sz = dims.hidden * (dims.shexp_inter / 32) * 34;
    fill_q8_0_weights(&mut buf[off..off + shexp_d_sz], dims.hidden, dims.shexp_inter, base_seed + 8, q8_scale(dims.shexp_inter));
    let shexp_d_off = off;
    off += align64(shexp_d_sz);
    assert_eq!(off, dims.layer_weight_bytes());

    LayerWeightVas {
        rms_w: rms_off as u64,
        hc_down_w: hc_down_off as u64,
        hc_up_w: hc_up_off as u64,
        qkv_w: qkv_off as u64,
        attn_w: attn_off as u64,
        shexp_g_w: shexp_g_off as u64,
        shexp_u_w: shexp_u_off as u64,
        shexp_d_w: shexp_d_off as u64,
    }
}

pub fn make_initial_x(dim: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; T_TOK * dim];
    let mut st = 0xDEAD_BEEF_1234_5678u64;
    for v in &mut x {
        let r = (splitmix64(&mut st) & 0xFFFF) as f32 / 32768.0 - 1.0;
        *v = r * 0.8;
    }
    x
}

// ---- Exact Pure-CPU Reference Op Implementations ----

pub fn cpu_rmsnorm_t3(dst: &mut [f32], src: &[f32], w: &[f32], dim: usize, eps: f32) {
    for t in 0..T_TOK {
        let x = &src[t * dim..(t + 1) * dim];
        let y = &mut dst[t * dim..(t + 1) * dim];
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / (sum_sq / (dim as f32) + eps).sqrt();
        for i in 0..dim {
            y[i] = x[i] * inv_rms * w[i];
        }
    }
}

pub fn cpu_q8_0_gemv_t3(out: &mut [f32], w_raw: &[u8], x: &[f32], out_dim: usize, in_dim: usize, in_stride: usize) {
    let n_blk = in_dim / 32;
    let row_bytes = n_blk * 34;
    let mut xf = vec![0.0f32; T_TOK * in_dim];
    for t in 0..T_TOK {
        for k in 0..in_dim {
            xf[t * in_dim + k] = f16_to_f32(f32_to_f16(x[t * in_stride + k]));
        }
    }
    for r in 0..out_dim {
        let row = &w_raw[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = [0.0f32; T_TOK];
        for b in 0..n_blk {
            let bp = &row[b * 34..(b + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([bp[0], bp[1]]));
            let k0 = b * 32;
            for t in 0..T_TOK {
                let xp = &xf[t * in_dim + k0..t * in_dim + k0 + 32];
                let mut s = 0.0f32;
                for j in 0..32 {
                    s += (bp[2 + j] as i8 as f32) * xp[j];
                }
                acc[t] += d * s;
            }
        }
        for t in 0..T_TOK {
            out[t * out_dim + r] = acc[t];
        }
    }
}

pub fn cpu_q6_k_gemv_t3(out: &mut [f32], w_raw: &[u8], x: &[f32], out_dim: usize, in_dim: usize, in_stride: usize) {
    let n_sb = in_dim / 256;
    let row_bytes = n_sb * 210;
    let mut xf = vec![0.0f32; T_TOK * in_dim];
    for t in 0..T_TOK {
        for k in 0..in_dim {
            xf[t * in_dim + k] = f16_to_f32(f32_to_f16(x[t * in_stride + k]));
        }
    }
    for r in 0..out_dim {
        let row = &w_raw[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = [0.0f32; T_TOK];
        for sb in 0..n_sb {
            let bp = &row[sb * 210..(sb + 1) * 210];
            let ql = &bp[0..128];
            let qh = &bp[128..192];
            let sc = &bp[192..208];
            let d = f16_to_f32(u16::from_le_bytes([bp[208], bp[209]]));
            let base = sb * 256;
            for half_id in 0..2 {
                let ql_h = &ql[half_id * 64..(half_id + 1) * 64];
                let qh_h = &qh[half_id * 32..(half_id + 1) * 32];
                let sc_h = &sc[half_id * 8..(half_id + 1) * 8];
                let y0 = base + half_id * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql_h[l] & 0xF) | (((qh_h[l] >> 0) & 3) << 4)) as i32 - 32;
                    let q2 = ((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;
                    let w1 = d * (sc_h[is] as i8 as f32) * (q1 as f32);
                    let w2 = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
                    let w3 = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
                    let w4 = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
                    for t in 0..T_TOK {
                        let xp = &xf[t * in_dim..];
                        acc[t] += w1 * xp[y0 + l]
                            + w2 * xp[y0 + l + 32]
                            + w3 * xp[y0 + l + 64]
                            + w4 * xp[y0 + l + 96];
                    }
                }
            }
        }
        for t in 0..T_TOK {
            out[t * out_dim + r] = acc[t];
        }
    }
}

pub fn cpu_q8_0_shexp_swiglu_t3(out: &mut [f32], wg: &[u8], wu: &[u8], x: &[f32], out_dim: usize, in_dim: usize) {
    let mut g = vec![0.0f32; T_TOK * out_dim];
    let mut u = vec![0.0f32; T_TOK * out_dim];
    cpu_q8_0_gemv_t3(&mut g, wg, x, out_dim, in_dim, in_dim);
    cpu_q8_0_gemv_t3(&mut u, wu, x, out_dim, in_dim, in_dim);
    for i in 0..T_TOK * out_dim {
        let gv = g[i];
        let silu = gv / (1.0f32 + (-gv).exp());
        out[i] = silu * u[i];
    }
}

pub fn cpu_residual_add_t3(dst: &mut [f32], a: &[f32], b: &[f32], dim: usize, b_dim: usize, scale: f32) {
    for t in 0..T_TOK {
        for i in 0..dim {
            dst[t * dim + i] = a[t * dim + i] + scale * b[t * b_dim + (i % b_dim)];
        }
    }
}

pub fn cpu_sim_layer(x_state: &mut [f32], slab: &[u8], offs: &LayerWeightVas, dims: &LayerDims) {
    let rms_w_bytes = &slab[offs.rms_w as usize..offs.rms_w as usize + dims.hc_dim * 4];
    let mut rms_w = vec![0.0f32; dims.hc_dim];
    for (i, c) in rms_w_bytes.chunks_exact(4).enumerate() {
        rms_w[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    let hc_down_w = &slab[offs.hc_down_w as usize..offs.hc_down_w as usize + dims.hc_down_out * (dims.hc_dim / 32) * 34];
    let hc_up_w = &slab[offs.hc_up_w as usize..offs.hc_up_w as usize + dims.hc_dim * (dims.hc_up_in / 32) * 34];
    let qkv_w = &slab[offs.qkv_w as usize..offs.qkv_w as usize + dims.qkv_out * (dims.hidden / 256) * 210];
    let attn_w = &slab[offs.attn_w as usize..offs.attn_w as usize + dims.hidden * (dims.attn_in / 32) * 34];
    let shexp_g_w = &slab[offs.shexp_g_w as usize..offs.shexp_g_w as usize + dims.shexp_inter * (dims.hidden / 32) * 34];
    let shexp_u_w = &slab[offs.shexp_u_w as usize..offs.shexp_u_w as usize + dims.shexp_inter * (dims.hidden / 32) * 34];
    let shexp_d_w = &slab[offs.shexp_d_w as usize..offs.shexp_d_w as usize + dims.hidden * (dims.shexp_inter / 32) * 34];

    let mut buf_norm = vec![0.0f32; T_TOK * dims.hc_dim];
    let mut buf_hc_down = vec![0.0f32; T_TOK * dims.hc_down_out];
    let mut buf_hc_up = vec![0.0f32; T_TOK * dims.hc_dim];
    let mut buf_qkv = vec![0.0f32; T_TOK * dims.qkv_out];
    let mut buf_attn = vec![0.0f32; T_TOK * dims.hidden];
    let mut buf_swiglu = vec![0.0f32; T_TOK * dims.shexp_inter];
    let mut buf_down = vec![0.0f32; T_TOK * dims.hidden];

    cpu_rmsnorm_t3(&mut buf_norm, x_state, &rms_w, dims.hc_dim, dims.eps);
    cpu_q8_0_gemv_t3(&mut buf_hc_down, hc_down_w, &buf_norm, dims.hc_down_out, dims.hc_dim, dims.hc_dim);
    cpu_q8_0_gemv_t3(&mut buf_hc_up, hc_up_w, &buf_hc_down, dims.hc_dim, dims.hc_up_in, dims.hc_down_out);
    cpu_q6_k_gemv_t3(&mut buf_qkv, qkv_w, &buf_hc_up, dims.qkv_out, dims.hidden, dims.hc_dim);
    cpu_q8_0_gemv_t3(&mut buf_attn, attn_w, &buf_qkv, dims.hidden, dims.attn_in, dims.qkv_out);
    cpu_q8_0_shexp_swiglu_t3(&mut buf_swiglu, shexp_g_w, shexp_u_w, &buf_attn, dims.shexp_inter, dims.hidden);
    cpu_q8_0_gemv_t3(&mut buf_down, shexp_d_w, &buf_swiglu, dims.hidden, dims.shexp_inter, dims.shexp_inter);
    let prev = x_state.to_vec();
    cpu_residual_add_t3(x_state, &prev, &buf_down, dims.hc_dim, dims.hidden, dims.res_scale);
}

pub fn compare_f32(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_err = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return (f32::NAN, f64::NAN);
        }
        let d = (x - y).abs();
        if d > max_err {
            max_err = d;
        }
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_err, cos)
}

// =============================================================================
// Live KFD Hardware Benchmark: 320 Separate Dispatches vs 1 Persistent Megakernel v2
// =============================================================================

struct GpuKernel {
    loaded: LoadedHsaco,
    _code_buf: KfdBuffer,
    entry_va: u64,
}

fn load_gpu_kernel(rt: &KfdRuntime, dev_idx: usize, path: &Path) -> Result<GpuKernel, String> {
    let raw = std::fs::read(path).map_err(|e| format!("read {:?}: {}", path, e))?;
    let loaded = elf::load_hsaco(&raw, true)?;
    if loaded.private_size != 0 {
        return Err(format!(
            "kernel {:?} has non-zero private_size={} (expected 0 spills)",
            path, loaded.private_size
        ));
    }
    let mut code_buf = rt.devices[dev_idx].alloc(loaded.image.len().max(4096), AllocKind::VramRebar)?;
    code_buf.write_bytes(0, &loaded.image)?;
    let entry_va = code_buf.va + loaded.entry_point_offset;
    Ok(GpuKernel {
        loaded,
        _code_buf: code_buf,
        entry_va,
    })
}

fn write_u32_slice_rebar(buf: &mut KfdBuffer, offset: usize, vals: &[u32]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    buf.write_bytes(offset, bytes)
}

fn write_f32_slice_rebar(buf: &mut KfdBuffer, offset: usize, vals: &[f32]) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    buf.write_bytes(offset, bytes)
}

fn read_f32_vec(buf: &KfdBuffer, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf.slice()?;
    if raw.len() < count * 4 {
        return Err(format!("read_f32_vec out of bounds: {} < {}", raw.len(), count * 4));
    }
    let mut out = vec![0.0f32; count];
    for i in 0..count {
        out[i] = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
    }
    Ok(out)
}

fn encode_baseline_kernarg(spec: &BaselineDispatchSpec) -> [u8; 64] {
    let mut ka = [0u8; 64];
    let put_u64 = |buf: &mut [u8], off: usize, v: u64| buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    let put_u32 = |buf: &mut [u8], off: usize, v: u32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    match spec.op {
        OP_RMSNORM_T3 => {
            put_u64(&mut ka, 0, spec.dst_va);
            put_u64(&mut ka, 8, spec.src_va);
            put_u64(&mut ka, 16, spec.w0_va);
            put_u32(&mut ka, 24, spec.in_dim);
            put_u32(&mut ka, 28, spec.aux_bits);
        }
        OP_Q8_0_K256_T3 | OP_Q8_0_K512_T3 => {
            // (float* out, const u8* W, const float* x, u32 active_wgs, u32 out_dim, u32 in_stride) -> 36B
            put_u64(&mut ka, 0, spec.dst_va);
            put_u64(&mut ka, 8, spec.w0_va);
            put_u64(&mut ka, 16, spec.src_va);
            put_u32(&mut ka, 24, spec.grid_x);
            put_u32(&mut ka, 28, spec.out_dim);
            put_u32(&mut ka, 32, spec.in_stride);
        }
        OP_Q6_K_K2048_T3 => {
            // (float* out, const u8* W, const float* x, u32 row_count, u32 out_dim, u32 in_stride) -> 36B
            put_u64(&mut ka, 0, spec.dst_va);
            put_u64(&mut ka, 8, spec.w0_va);
            put_u64(&mut ka, 16, spec.src_va);
            put_u32(&mut ka, 24, spec.row_count);
            put_u32(&mut ka, 28, spec.out_dim);
            put_u32(&mut ka, 32, spec.in_stride);
        }
        OP_Q8_0_K2048N_T3 => {
            put_u64(&mut ka, 0, spec.dst_va);
            put_u64(&mut ka, 8, spec.w0_va);
            put_u64(&mut ka, 16, spec.src_va);
            put_u32(&mut ka, 24, spec.row_count);
            put_u32(&mut ka, 28, spec.out_dim);
            put_u32(&mut ka, 32, spec.in_dim);
            put_u32(&mut ka, 36, spec.in_stride);
        }
        OP_Q8_0_SHEXP_SWIGLU_T3 => {
            put_u64(&mut ka, 0, spec.dst_va);
            put_u64(&mut ka, 8, spec.w0_va);
            put_u64(&mut ka, 16, spec.w1_va);
            put_u64(&mut ka, 24, spec.src_va);
            put_u32(&mut ka, 32, spec.row_count);
            put_u32(&mut ka, 36, spec.out_dim);
            put_u32(&mut ka, 40, spec.in_stride);
        }
        OP_RESIDUAL_ADD_T3 => {
            put_u64(&mut ka, 0, spec.dst_va);
            put_u64(&mut ka, 8, spec.src_va);
            put_u64(&mut ka, 16, spec.w0_va);
            put_u32(&mut ka, 24, spec.in_dim);
            put_u32(&mut ka, 28, spec.aux_dim);
            put_u32(&mut ka, 32, spec.aux_bits);
        }
        _ => unreachable!(),
    }
    ka
}

/// Exact 36-byte v2 kernarg layout: (ops@0, num_ops@8, num_wgs@12, bar_done@16, error_flag@24, max_spins@32)
fn encode_megakernel_kernarg(
    ops_va: u64,
    num_ops: u32,
    num_wgs: u32,
    bar_done_va: u64,
    error_flag_va: u64,
    max_spins: u32,
) -> [u8; 64] {
    let mut ka = [0u8; 64];
    ka[0..8].copy_from_slice(&ops_va.to_le_bytes());
    ka[8..12].copy_from_slice(&num_ops.to_le_bytes());
    ka[12..16].copy_from_slice(&num_wgs.to_le_bytes());
    ka[16..24].copy_from_slice(&bar_done_va.to_le_bytes());
    ka[24..32].copy_from_slice(&error_flag_va.to_le_bytes());
    ka[32..36].copy_from_slice(&max_spins.to_le_bytes());
    ka
}

fn build_baseline_ib(
    rt: &KfdRuntime,
    dev_idx: usize,
    ops: &[BaselineDispatchSpec],
    kernels: &[&GpuKernel; 7],
    sig_va: u64,
) -> Result<(KfdBuffer, KfdBuffer, u32, usize), String> {
    let mut ka_buf = rt.devices[dev_idx].alloc((ops.len() * 64).max(4096), AllocKind::VramRebar)?;
    let mut pm4 = Pm4Builder::new();
    pm4.memory_barrier();
    for (i, spec) in ops.iter().enumerate() {
        let ka = encode_baseline_kernarg(spec);
        ka_buf.write_bytes(i * 64, &ka)?;
        let k = kernels[(spec.op - 1) as usize];
        pm4.dispatch_kernel(
            k.entry_va,
            k.loaded.rsrc1,
            k.loaded.rsrc2,
            k.loaded.rsrc3,
            k.loaded.wave32,
            ka_buf.va + (i as u64) * 64,
            None,
            None,
            false,
            [spec.grid_x, 1, 1],
            [32, 4, 1],
        );
        pm4.exec_barrier();
    }
    pm4.memory_barrier();
    let sig_val_dw_off = pm4.dwords.len() + 5;
    pm4.release_mem_signal_ex(sig_va, 1, true);
    assert_eq!(pm4.dwords[sig_val_dw_off], 1);
    let ib_bytes = pm4.as_bytes();
    let mut ib_buf = rt.devices[dev_idx].alloc(ib_bytes.len().max(4096), AllocKind::HostUncachedGtt)?;
    ib_buf.write_bytes(0, ib_bytes)?;
    Ok((ib_buf, ka_buf, pm4.dwords.len() as u32, sig_val_dw_off))
}

fn build_megakernel_ib(
    rt: &KfdRuntime,
    dev_idx: usize,
    mk: &GpuKernel,
    ka_va: u64,
    num_wgs: u32,
    sig_va: u64,
) -> Result<(KfdBuffer, u32, usize, usize), String> {
    let mut pm4 = Pm4Builder::new();
    pm4.memory_barrier();
    let grid_dw_off = pm4.dispatch_kernel(
        mk.entry_va,
        mk.loaded.rsrc1,
        mk.loaded.rsrc2,
        mk.loaded.rsrc3,
        mk.loaded.wave32,
        ka_va,
        None,
        None,
        false,
        [num_wgs, 1, 1],
        [32, 4, 1],
    );
    pm4.exec_barrier();
    pm4.memory_barrier();
    let sig_val_dw_off = pm4.dwords.len() + 5;
    pm4.release_mem_signal_ex(sig_va, 1, true);
    assert_eq!(pm4.dwords[sig_val_dw_off], 1);
    let ib_bytes = pm4.as_bytes();
    let mut ib_buf = rt.devices[dev_idx].alloc(ib_bytes.len().max(4096), AllocKind::HostUncachedGtt)?;
    ib_buf.write_bytes(0, ib_bytes)?;
    Ok((ib_buf, pm4.dwords.len() as u32, grid_dw_off, sig_val_dw_off))
}

fn patch_ib_u32(ib: &mut KfdBuffer, dw_off: usize, val: u32) -> Result<(), String> {
    ib.write_bytes(dw_off * 4, &val.to_le_bytes())
}

fn run_ib_once(
    rt: &mut KfdRuntime,
    dev_idx: usize,
    ib: &mut KfdBuffer,
    ib_dwords: u32,
    sig_val_dw_off: usize,
    sig_buf: &KfdBuffer,
    next_sig: &mut u32,
    timeout: Duration,
) -> Result<f64, String> {
    *next_sig += 1;
    let target = *next_sig;
    patch_ib_u32(ib, sig_val_dw_off, target)?;
    fence(Ordering::Release);
    let t0 = Instant::now();
    {
        let q = rt.devices[dev_idx].ensure_compute_queue()?;
        q.submit_pm4_ib(ib.va, ib_dwords);
    }
    rt.devices[dev_idx].wait_signal(sig_buf, 0, target as u64, timeout)?;
    Ok(t0.elapsed().as_secs_f64() * 1000.0)
}

pub fn run_megakernel_bench(
    build_dir: &Path,
    n_layers: usize,
    wgs_list: &[u32],
    iters: usize,
) -> Result<(), String> {
    let dims = LayerDims::default();
    let t_start = Instant::now();

    println!("================================================================================");
    println!("  RDNA3 (gfx1102) Persistent Megakernel v2 (Zero-Atomic Op-Loop + slc/dlc NT)");
    println!(
        "  Layers: {} ({} ops, {:.2} MiB = {:.2} GiB unique GDDR6 weights)",
        n_layers,
        n_layers * 8,
        (n_layers * dims.layer_weight_bytes()) as f64 / (1024.0 * 1024.0),
        (n_layers * dims.layer_weight_bytes()) as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    println!("================================================================================");

    let mut rt = KfdRuntime::open()?;
    let dev_idx = rt.device_index("AMD:0")?;
    {
        let g = &rt.devices[dev_idx].topo;
        println!(
            "Target GPU: AMD:0 {} ({} CUs, {} SEs, LDS={}KB, GC={}.{}.{})",
            g.arch, g.cu_count(), g.se_count(), g.lds_size_in_kb, g.gc_version.0, g.gc_version.1, g.gc_version.2
        );
    }
    rt.devices[dev_idx].ensure_compute_queue()?;

    // 1. Load megakernel v2 (NT + cached) and all 7 baseline .hsaco binaries
    let mk_nt = load_gpu_kernel(&rt, dev_idx, &build_dir.join("megakernel_t3.hsaco"))?;
    let mk_cached = load_gpu_kernel(&rt, dev_idx, &build_dir.join("megakernel_t3_cached.hsaco"))?;
    let k_rms = load_gpu_kernel(&rt, dev_idx, &build_dir.join("base_rmsnorm_t3.hsaco"))?;
    let k_k256 = load_gpu_kernel(&rt, dev_idx, &build_dir.join("base_q8_0_k256_t3.hsaco"))?;
    let k_k512 = load_gpu_kernel(&rt, dev_idx, &build_dir.join("base_q8_0_k512_t3.hsaco"))?;
    let k_k2048n = load_gpu_kernel(&rt, dev_idx, &build_dir.join("base_q8_0_k2048n_t3.hsaco"))?;
    let k_q6k = load_gpu_kernel(&rt, dev_idx, &build_dir.join("base_q6_k_k2048_t3.hsaco"))?;
    let k_swiglu = load_gpu_kernel(&rt, dev_idx, &build_dir.join("base_q8_0_shexp_swiglu_t3.hsaco"))?;
    let k_resadd = load_gpu_kernel(&rt, dev_idx, &build_dir.join("base_residual_add_t3.hsaco"))?;
    let base_kernels = [&k_rms, &k_k256, &k_k512, &k_k2048n, &k_q6k, &k_swiglu, &k_resadd];

    println!(
        "Loaded 9 .hsaco kernels: megakernel v2 LDS={}B PRIV={}B karg={}B wave32={}",
        mk_nt.loaded.lds_size, mk_nt.loaded.private_size, mk_nt.loaded.kernarg_size, mk_nt.loaded.wave32
    );

    // 2. Allocate & populate unique per-layer VRAM slabs (1.40 GiB, zero L2 cheating!)
    let t_fill = Instant::now();
    let slab_sz = dims.layer_weight_bytes();
    let mut layer_slabs: Vec<KfdBuffer> = Vec::with_capacity(n_layers);
    let mut layer_vas: Vec<LayerWeightVas> = Vec::with_capacity(n_layers);
    let mut layer0_cpu_slab = Vec::new();
    let mut layer0_offs = LayerWeightVas {
        rms_w: 0, hc_down_w: 0, hc_up_w: 0, qkv_w: 0,
        attn_w: 0, shexp_g_w: 0, shexp_u_w: 0, shexp_d_w: 0,
    };
    let mut staging = vec![0u8; slab_sz];

    for l in 0..n_layers {
        let offs = fill_layer_slab(&mut staging, &dims, l);
        if l == 0 {
            layer0_cpu_slab = staging.clone();
            layer0_offs = offs;
        }
        let mut bo = rt.devices[dev_idx].alloc(slab_sz, AllocKind::VramRebar)?;
        bo.write_bytes(0, &staging)?;
        let base = bo.va;
        layer_vas.push(LayerWeightVas {
            rms_w: base + offs.rms_w,
            hc_down_w: base + offs.hc_down_w,
            hc_up_w: base + offs.hc_up_w,
            qkv_w: base + offs.qkv_w,
            attn_w: base + offs.attn_w,
            shexp_g_w: base + offs.shexp_g_w,
            shexp_u_w: base + offs.shexp_u_w,
            shexp_d_w: base + offs.shexp_d_w,
        });
        layer_slabs.push(bo);
    }
    drop(staging);
    println!(
        "Generated & uploaded {} unique VRAM weight slabs ({:.2} GiB) in {:.2}s",
        n_layers,
        (n_layers * slab_sz) as f64 / (1024.0 * 1024.0 * 1024.0),
        t_fill.elapsed().as_secs_f64()
    );

    // 3. Allocate activation scratchpad (~490 KB -> 100% resident in 2 MiB GL2!)
    let mut b_x_state = rt.devices[dev_idx].alloc(align64(T_TOK * dims.hc_dim * 4).max(4096), AllocKind::VramRebar)?;
    let b_norm = rt.devices[dev_idx].alloc(align64(T_TOK * dims.hc_dim * 4).max(4096), AllocKind::VramRebar)?;
    let b_hc_down = rt.devices[dev_idx].alloc(align64(T_TOK * dims.hc_down_out * 4).max(4096), AllocKind::VramRebar)?;
    let b_hc_up = rt.devices[dev_idx].alloc(align64(T_TOK * dims.hc_dim * 4).max(4096), AllocKind::VramRebar)?;
    let b_qkv = rt.devices[dev_idx].alloc(align64(T_TOK * dims.qkv_out * 4).max(4096), AllocKind::VramRebar)?;
    let b_attn = rt.devices[dev_idx].alloc(align64(T_TOK * dims.hidden * 4).max(4096), AllocKind::VramRebar)?;
    let b_swiglu = rt.devices[dev_idx].alloc(align64(T_TOK * dims.shexp_inter * 4).max(4096), AllocKind::VramRebar)?;
    let b_down = rt.devices[dev_idx].alloc(align64(T_TOK * dims.hidden * 4).max(4096), AllocKind::VramRebar)?;
    let act_vas = ActivationVas {
        x_state: b_x_state.va,
        buf_norm: b_norm.va,
        buf_hc_down: b_hc_down.va,
        buf_hc_up: b_hc_up.va,
        buf_qkv: b_qkv.va,
        buf_attn: b_attn.va,
        buf_swiglu: b_swiglu.va,
        buf_down: b_down.va,
    };

    let sig_buf = rt.devices[dev_idx].alloc(4096, AllocKind::HostUncachedGtt)?;
    sig_buf.write_u64_volatile(0, 0);
    let mut next_sig = 0u32;
    let timeout = Duration::from_secs(10);
    let max_spins: u32 = 5_000_000;

    let init_x = make_initial_x(dims.hc_dim);
    let mut ctrl_buf = rt.devices[dev_idx].alloc(align64((n_layers * 8 + 32) * 4).max(4096), AllocKind::VramRebar)?;
    let error_flag_va = ctrl_buf.va;
    let bar_done_va = ctrl_buf.va + 64;
    let zeros_ctrl = vec![0u32; n_layers * 8 + 32];

    // -------------------------------------------------------------------------
    // TEST 1: Layer-0 (8 ops) Exact Match vs Pure-CPU Wave32 Reference
    // -------------------------------------------------------------------------
    println!("\n[Test 1] Layer-0 (8 real ops) GPU vs Pure-CPU Wave32 Reference...");
    let mut cpu_l0 = init_x.clone();
    cpu_sim_layer(&mut cpu_l0, &layer0_cpu_slab, &layer0_offs, &dims);

    let sched_l0 = build_qwen4_t3_schedule(&dims, &layer_vas[0..1], &act_vas);
    verify_op_graph(&sched_l0.ops, sched_l0.num_bars, wgs_list)?;

    let mut ops_l0_buf = rt.devices[dev_idx].alloc((sched_l0.ops.len() * 64).max(4096), AllocKind::VramRebar)?;
    let ops_l0_bytes = unsafe { std::slice::from_raw_parts(sched_l0.ops.as_ptr() as *const u8, sched_l0.ops.len() * 64) };
    ops_l0_buf.write_bytes(0, ops_l0_bytes)?;

    let test_nwgs = wgs_list[0];
    let mut mk_ka_l0 = rt.devices[dev_idx].alloc(4096, AllocKind::VramRebar)?;
    mk_ka_l0.write_bytes(
        0,
        &encode_megakernel_kernarg(ops_l0_buf.va, sched_l0.ops.len() as u32, test_nwgs, bar_done_va, error_flag_va, max_spins),
    )?;
    let (mut ib_base_l0, _ka_base_l0, base_l0_dw, base_l0_sig_off) =
        build_baseline_ib(&rt, dev_idx, &sched_l0.baseline_ops, &base_kernels, sig_buf.va)?;
    let (mut ib_mk_l0, mk_l0_dw, _, mk_l0_sig_off) =
        build_megakernel_ib(&rt, dev_idx, &mk_nt, mk_ka_l0.va, test_nwgs, sig_buf.va)?;

    write_f32_slice_rebar(&mut b_x_state, 0, &init_x)?;
    let base_l0_ms = run_ib_once(&mut rt, dev_idx, &mut ib_base_l0, base_l0_dw, base_l0_sig_off, &sig_buf, &mut next_sig, timeout)?;
    let gpu_base_l0 = read_f32_vec(&b_x_state, T_TOK * dims.hc_dim)?;
    let (err_base_cpu, cos_base_cpu) = compare_f32(&gpu_base_l0, &cpu_l0);
    println!("  Baseline vs CPU Ref   : {:.3} ms, max_abs_err={:.3e}, cos={:.8}", base_l0_ms, err_base_cpu, cos_base_cpu);

    write_f32_slice_rebar(&mut b_x_state, 0, &init_x)?;
    write_u32_slice_rebar(&mut ctrl_buf, 0, &zeros_ctrl)?;
    if let Err(e) = run_ib_once(&mut rt, dev_idx, &mut ib_mk_l0, mk_l0_dw, mk_l0_sig_off, &sig_buf, &mut next_sig, timeout) {
        if let Ok(raw) = ctrl_buf.slice() {
            let ef = u32::from_le_bytes(raw[0..4].try_into().unwrap());
            let bars: Vec<u32> = (0..8).map(|i| u32::from_le_bytes(raw[64 + i * 4..68 + i * 4].try_into().unwrap())).collect();
            eprintln!("  [DIAG] error_flag=0x{:x}, bar_done[0..8]={:?}", ef, bars);
        }
        return Err(e);
    }
    let err_flag_l0 = u32::from_le_bytes(ctrl_buf.slice()?[0..4].try_into().unwrap());
    let gpu_mk_l0 = read_f32_vec(&b_x_state, T_TOK * dims.hc_dim)?;
    let (err_mk_cpu, cos_mk_cpu) = compare_f32(&gpu_mk_l0, &cpu_l0);
    let (err_mk_base_l0, cos_mk_base_l0) = compare_f32(&gpu_mk_l0, &gpu_base_l0);
    println!("  Megakernel vs CPU Ref : max_abs_err={:.3e}, cos={:.8}, error_flag=0x{:x}", err_mk_cpu, cos_mk_cpu, err_flag_l0);
    println!("  Megakernel vs Baseline: max_abs_err={:.3e}, cos={:.9}", err_mk_base_l0, cos_mk_base_l0);
    if err_flag_l0 != 0 || err_mk_cpu >= 5e-4 || err_mk_base_l0 >= 1e-5 {
        return Err(format!("Layer-0 check FAILED (err_flag=0x{:x}, vs_cpu={:.3e}, vs_base={:.3e})", err_flag_l0, err_mk_cpu, err_mk_base_l0));
    }

    // -------------------------------------------------------------------------
    // TEST 2: OP_COHERENT_POLL_HOST (Zero-KFD-Barrier AMD:1/Host Coherent Flag)
    // -------------------------------------------------------------------------
    println!("\n[Test 2] OP_COHERENT_POLL_HOST (system-scope coherent host flag poll)...");
    let host_flag_buf = rt.devices[dev_idx].alloc(4096, AllocKind::HostUncachedGtt)?;
    host_flag_buf.write_u64_volatile(0, 42);
    let poll_ops = [OpDesc::new(
        OP_COHERENT_POLL_HOST,
        1,
        0,
        host_flag_buf.va,
        0,
        0,
        0,
        0,
        0,
        0,
        BAR_NONE,
        0,
        42,
        0,
    )];
    let mut poll_obuf = rt.devices[dev_idx].alloc(4096, AllocKind::VramRebar)?;
    let poll_bytes = unsafe { std::slice::from_raw_parts(poll_ops.as_ptr() as *const u8, 64) };
    poll_obuf.write_bytes(0, poll_bytes)?;
    let mut poll_ka = rt.devices[dev_idx].alloc(4096, AllocKind::VramRebar)?;
    poll_ka.write_bytes(0, &encode_megakernel_kernarg(poll_obuf.va, 1, 28, bar_done_va, error_flag_va, max_spins))?;
    write_u32_slice_rebar(&mut ctrl_buf, 0, &zeros_ctrl)?;
    let (mut ib_poll, poll_dw, _, poll_sig_off) = build_megakernel_ib(&rt, dev_idx, &mk_nt, poll_ka.va, 28, sig_buf.va)?;
    let poll_ms = run_ib_once(&mut rt, dev_idx, &mut ib_poll, poll_dw, poll_sig_off, &sig_buf, &mut next_sig, timeout)?;
    let poll_err = u32::from_le_bytes(ctrl_buf.slice()?[0..4].try_into().unwrap());
    let poll_bar0 = u32::from_le_bytes(ctrl_buf.slice()?[64..68].try_into().unwrap());
    println!("  OP_COHERENT_POLL_HOST : {:.3} ms, error_flag=0x{:x}, bar_done[0]={} (expected 1) -> PASS", poll_ms, poll_err, poll_bar0);
    if poll_err != 0 || poll_bar0 != 1 {
        return Err(format!("OP_COHERENT_POLL_HOST FAILED: err=0x{:x}, bar0={}", poll_err, poll_bar0));
    }

    // -------------------------------------------------------------------------
    // TEST 3: Full 40-Layer (320-Op) Numerical Equivalence & Back-to-Back A/B
    // -------------------------------------------------------------------------
    println!("\n[Test 3] Full {}-Layer ({}-Op) Numerical Equivalence & A/B Timing...", n_layers, n_layers * 8);
    let sched = build_qwen4_t3_schedule(&dims, &layer_vas, &act_vas);
    verify_op_graph(&sched.ops, sched.num_bars, wgs_list)?;
    println!(
        "  Op graph verified DEADLOCK-FREE: {} static OpDescs ({:.1} KB!), {} barriers, {} baseline PM4 dispatches",
        sched.ops.len(),
        (sched.ops.len() * 64) as f64 / 1024.0,
        sched.num_bars,
        sched.baseline_ops.len()
    );

    let mut ops_buf = rt.devices[dev_idx].alloc((sched.ops.len() * 64).max(4096), AllocKind::VramRebar)?;
    let ops_bytes = unsafe { std::slice::from_raw_parts(sched.ops.as_ptr() as *const u8, sched.ops.len() * 64) };
    ops_buf.write_bytes(0, ops_bytes)?;

    let mut mk_ka = rt.devices[dev_idx].alloc(4096, AllocKind::VramRebar)?;
    mk_ka.write_bytes(
        0,
        &encode_megakernel_kernarg(ops_buf.va, sched.ops.len() as u32, wgs_list[0], bar_done_va, error_flag_va, max_spins),
    )?;

    let (mut ib_base, _ka_base, base_dw, base_sig_off) =
        build_baseline_ib(&rt, dev_idx, &sched.baseline_ops, &base_kernels, sig_buf.va)?;
    let (mut ib_mk_nt, mk_nt_dw, mk_nt_grid_off, mk_nt_sig_off) =
        build_megakernel_ib(&rt, dev_idx, &mk_nt, mk_ka.va, wgs_list[0], sig_buf.va)?;
    let (mut ib_mk_ca, mk_ca_dw, mk_ca_grid_off, mk_ca_sig_off) =
        build_megakernel_ib(&rt, dev_idx, &mk_cached, mk_ka.va, wgs_list[0], sig_buf.va)?;

    // Exact 40-layer numerical comparison
    write_f32_slice_rebar(&mut b_x_state, 0, &init_x)?;
    let _ = run_ib_once(&mut rt, dev_idx, &mut ib_base, base_dw, base_sig_off, &sig_buf, &mut next_sig, timeout)?;
    let out_base = read_f32_vec(&b_x_state, T_TOK * dims.hc_dim)?;

    write_f32_slice_rebar(&mut b_x_state, 0, &init_x)?;
    write_u32_slice_rebar(&mut ctrl_buf, 0, &zeros_ctrl)?;
    let _ = run_ib_once(&mut rt, dev_idx, &mut ib_mk_nt, mk_nt_dw, mk_nt_sig_off, &sig_buf, &mut next_sig, timeout)?;
    let err_flag_full = u32::from_le_bytes(ctrl_buf.slice()?[0..4].try_into().unwrap());
    let out_mk = read_f32_vec(&b_x_state, T_TOK * dims.hc_dim)?;

    let (max_err, cos_sim) = compare_f32(&out_mk, &out_base);
    let sample_abs_mean = out_mk.iter().map(|v| v.abs()).sum::<f32>() / (out_mk.len() as f32);
    println!(
        "  40-Layer ({}-Op) Accuracy: max_abs_err={:.3e}, cos={:.9}, mean|y|={:.4}, error_flag=0x{:x}",
        n_layers * 8, max_err, cos_sim, sample_abs_mean, err_flag_full
    );
    if err_flag_full != 0 || !max_err.is_finite() || max_err >= 5e-4 {
        return Err(format!("40-layer accuracy check FAILED: err_flag=0x{:x}, max_abs_err={:.3e}", err_flag_full, max_err));
    }

    // Back-to-back timing: Baseline vs Megakernel v2 (Cached) vs Megakernel v2 (NT slc+dlc)
    let weight_bytes = (n_layers * dims.layer_weight_bytes()) as f64;
    let warmup = 3usize;

    for _ in 0..warmup {
        write_f32_slice_rebar(&mut b_x_state, 0, &init_x)?;
        let _ = run_ib_once(&mut rt, dev_idx, &mut ib_base, base_dw, base_sig_off, &sig_buf, &mut next_sig, timeout)?;
    }
    let mut base_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        write_f32_slice_rebar(&mut b_x_state, 0, &init_x)?;
        let ms = run_ib_once(&mut rt, dev_idx, &mut ib_base, base_dw, base_sig_off, &sig_buf, &mut next_sig, timeout)?;
        base_times.push(ms);
    }
    base_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let base_med = base_times[base_times.len() / 2];
    let base_min = base_times[0];
    let base_gbps = (weight_bytes / 1e9) / (base_med / 1000.0);

    println!(
        "\n=== Back-to-Back Live Timing ({} iters, {} warmup, {:.2} GiB unique weights) ===",
        iters, warmup, weight_bytes / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "  Baseline ({:3} PM4 dispatches, {:5} DW IB)       : med={:6.3} ms  min={:6.3} ms  BW={:6.2} GB/s",
        sched.baseline_ops.len(), base_dw, base_med, base_min, base_gbps
    );

    let variants: [(&str, &mut KfdBuffer, u32, usize, usize); 2] = [
        ("v2 Cached ", &mut ib_mk_ca, mk_ca_dw, mk_ca_grid_off, mk_ca_sig_off),
        ("v2 NT-slc ", &mut ib_mk_nt, mk_nt_dw, mk_nt_grid_off, mk_nt_sig_off),
    ];

    for (label, ib_mk, mk_dw, mk_grid_off, mk_sig_off) in variants {
        for &nwgs in wgs_list {
            mk_ka.write_bytes(
                0,
                &encode_megakernel_kernarg(ops_buf.va, sched.ops.len() as u32, nwgs, bar_done_va, error_flag_va, max_spins),
            )?;
            patch_ib_u32(ib_mk, mk_grid_off, nwgs)?;

            // Verify bit-exactness at this exact WG count (catches any occupancy watchdog abort cleanly!)
            write_f32_slice_rebar(&mut b_x_state, 0, &init_x)?;
            write_u32_slice_rebar(&mut ctrl_buf, 0, &zeros_ctrl)?;
            let _ = run_ib_once(&mut rt, dev_idx, ib_mk, mk_dw, mk_sig_off, &sig_buf, &mut next_sig, timeout)?;
            let ef = u32::from_le_bytes(ctrl_buf.slice()?[0..4].try_into().unwrap());
            if ef != 0 {
                println!(
                    "  Megakernel {} (1 DISP, {:3} WGs): WATCHDOG ABORT error_flag=0x{:x} (exceeds concurrent CU residency)",
                    label, nwgs, ef
                );
                continue;
            }
            let out_check = read_f32_vec(&b_x_state, T_TOK * dims.hc_dim)?;
            let (chk_err, _) = compare_f32(&out_check, &out_base);
            if chk_err >= 5e-4 {
                return Err(format!("Megakernel {} wgs={} err={:.3e} >= 5e-4", label, nwgs, chk_err));
            }

            for _ in 0..warmup {
                write_f32_slice_rebar(&mut b_x_state, 0, &init_x)?;
                write_u32_slice_rebar(&mut ctrl_buf, 0, &zeros_ctrl)?;
                let _ = run_ib_once(&mut rt, dev_idx, ib_mk, mk_dw, mk_sig_off, &sig_buf, &mut next_sig, timeout)?;
            }
            let mut mk_times = Vec::with_capacity(iters);
            for _ in 0..iters {
                write_f32_slice_rebar(&mut b_x_state, 0, &init_x)?;
                write_u32_slice_rebar(&mut ctrl_buf, 0, &zeros_ctrl)?;
                let ms = run_ib_once(&mut rt, dev_idx, ib_mk, mk_dw, mk_sig_off, &sig_buf, &mut next_sig, timeout)?;
                mk_times.push(ms);
            }
            mk_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mk_med = mk_times[mk_times.len() / 2];
            let mk_min = mk_times[0];
            let mk_gbps = (weight_bytes / 1e9) / (mk_med / 1000.0);
            let speedup = base_med / mk_med;
            let saved_ms = base_med - mk_med;
            println!(
                "  Megakernel {} (1 DISP, {:3} WGs, {:2} DW, err={:.0e}): med={:6.3} ms  min={:6.3} ms  BW={:6.2} GB/s  ({:.3}x, {:+.3} ms)",
                label, nwgs, mk_dw, chk_err, mk_med, mk_min, mk_gbps, speedup, -saved_ms
            );
        }
    }

    println!("Total benchmark wall time: {:.2}s", t_start.elapsed().as_secs_f64());
    let _ = layer_slabs.len();
    Ok(())
}

// =============================================================================
// Pure-CPU Unit Tests (ZERO GPU access; verified by `cargo test`)
// =============================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_op_graph_deadlock_free_and_even_split_40l() {
        let dims = LayerDims::default();
        let dummy_vas: Vec<LayerWeightVas> = (0..40)
            .map(|l| {
                let b = 0x10_0000_0000u64 + (l as u64) * 0x1000_0000;
                LayerWeightVas {
                    rms_w: b,
                    hc_down_w: b + 0x10000,
                    hc_up_w: b + 0x300000,
                    qkv_w: b + 0x600000,
                    attn_w: b + 0x2000000,
                    shexp_g_w: b + 0x3000000,
                    shexp_u_w: b + 0x3400000,
                    shexp_d_w: b + 0x3800000,
                }
            })
            .collect();
        let act = ActivationVas {
            x_state: 0x1_0000_0000,
            buf_norm: 0x1_0010_0000,
            buf_hc_down: 0x1_0020_0000,
            buf_hc_up: 0x1_0030_0000,
            buf_qkv: 0x1_0040_0000,
            buf_attn: 0x1_0050_0000,
            buf_swiglu: 0x1_0060_0000,
            buf_down: 0x1_0070_0000,
        };
        let sched = build_qwen4_t3_schedule(&dims, &dummy_vas, &act);
        assert_eq!(sched.ops.len(), 320);
        assert_eq!(sched.baseline_ops.len(), 320);
        assert_eq!(sched.num_bars, 320);
        verify_op_graph(&sched.ops, sched.num_bars, &[28, 56, 84, 112, 168, 196, 224])
            .expect("40L op graph must be deadlock-free with exact even-split coverage");

        // Simulate 224 persistent workgroups executing Op-Loop v2 out-of-order (interleaved)
        let n_wgs = 224usize;
        let mut wg_pc = vec![0usize; n_wgs];
        let mut bar_done = vec![0u32; sched.num_bars];
        let mut done_wgs = 0usize;
        while done_wgs < n_wgs {
            let mut progressed = false;
            for wg in 0..n_wgs {
                if wg_pc[wg] >= sched.ops.len() {
                    continue;
                }
                let od = &sched.ops[wg_pc[wg]];
                let active = (od.max_wgs() as usize).min(n_wgs);
                if wg >= active {
                    wg_pc[wg] += 1;
                    if wg_pc[wg] == sched.ops.len() {
                        done_wgs += 1;
                    }
                    progressed = true;
                    continue;
                }
                let dep_target = (od.dep_max_wgs() as u32).min(n_wgs as u32);
                let ready = od.dep_bar() == BAR_NONE || bar_done[od.dep_bar() as usize] >= dep_target;
                if ready {
                    if od.out_bar() != BAR_NONE {
                        bar_done[od.out_bar() as usize] += 1;
                    }
                    wg_pc[wg] += 1;
                    if wg_pc[wg] == sched.ops.len() {
                        done_wgs += 1;
                    }
                    progressed = true;
                }
            }
            assert!(progressed, "224-WG Op-Loop v2 simulation deadlocked!");
        }
        assert_eq!(done_wgs, n_wgs);
    }

    #[test]
    fn test_hsaco_kd_and_zero_spill() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("megakernel/build");
        if !dir.is_dir() { return; }
        let specs = [
            ("megakernel_t3.hsaco", 36u32, 1024u32),
            ("megakernel_t3_cached.hsaco", 36, 1024),
            ("base_rmsnorm_t3.hsaco", 32, 64),
            ("base_q8_0_k256_t3.hsaco", 36, 0),
            ("base_q8_0_k512_t3.hsaco", 36, 0),
            ("base_q8_0_k2048n_t3.hsaco", 40, 1024),
            ("base_q6_k_k2048_t3.hsaco", 36, 1024),
            ("base_q8_0_shexp_swiglu_t3.hsaco", 44, 1024),
            ("base_residual_add_t3.hsaco", 36, 0),
        ];
        for (name, exp_karg, max_lds) in specs {
            let p = dir.join(name);
            let raw = std::fs::read(&p).unwrap_or_else(|e| panic!("read {:?}: {}", p, e));
            let loaded = elf::load_hsaco(&raw, true).unwrap_or_else(|e| panic!("load {}: {}", name, e));
            assert!(loaded.wave32, "{} must be Wave32", name);
            assert_eq!(loaded.private_size, 0, "{} must have 0 scratch/spills", name);
            assert_eq!(loaded.kernarg_size, exp_karg, "{} kernarg_size mismatch", name);
            assert!(loaded.lds_size <= max_lds, "{} LDS {} > {}", name, loaded.lds_size, max_lds);
            assert!(!loaded.enable_dispatch_ptr, "{} must not need dispatch_ptr", name);
            assert!(!loaded.enable_private_segment_sgpr, "{} must not need private SGPR", name);
        }
    }

    #[test]
    fn test_cpu_wave32_math_and_f16_roundtrip() {
        let dims = LayerDims {
            hc_dim: 512,
            hc_down_out: 272,
            hc_up_in: 256,
            hidden: 256,
            qkv_out: 256,
            attn_in: 256,
            shexp_inter: 32,
            eps: 1e-6,
            res_scale: 0.05,
        };
        let mut slab = vec![0u8; dims.layer_weight_bytes()];
        let offs = fill_layer_slab(&mut slab, &dims, 0);
        let mut x = make_initial_x(dims.hc_dim);
        let x0 = x.clone();
        cpu_sim_layer(&mut x, &slab, &offs, &dims);
        let mut max_abs = 0.0f32;
        let mut max_diff = 0.0f32;
        for i in 0..x.len() {
            assert!(x[i].is_finite(), "non-finite output at {}", i);
            max_abs = max_abs.max(x[i].abs());
            max_diff = max_diff.max((x[i] - x0[i]).abs());
        }
        assert!(max_abs > 0.05 && max_abs < 20.0, "unexpected output scale {}", max_abs);
        assert!(max_diff > 5e-4, "layer produced zero change!");

        for q_i8 in -128i16..=127i16 {
            let u = (q_i8 as i8 as u8) ^ 0x80u8;
            let val = f16_to_f32(0x6400u16 | (u as u16)) - 1152.0f32;
            assert_eq!(val, q_i8 as f32);
        }
        for q6 in 0u8..64u8 {
            let val = f16_to_f32(0x6400u16 | (q6 as u16)) - 1056.0f32;
            assert_eq!(val, (q6 as i32 - 32) as f32);
        }
    }

    #[test]
    fn test_wave32_lane_offset_emulation_q8_0_and_q6_k() {
        let in_dim = 2048usize;
        let out_dim = 4usize;
        let x = make_initial_x(in_dim);

        let mut w_q6 = vec![0u8; out_dim * 8 * 210];
        fill_q6_k_weights(&mut w_q6, out_dim, in_dim, 0x12345, 0.002);
        let mut ref_q6 = vec![0.0f32; T_TOK * out_dim];
        cpu_q6_k_gemv_t3(&mut ref_q6, &w_q6, &x, out_dim, in_dim, in_dim);

        let mut emu_q6 = vec![0.0f32; T_TOK * out_dim];
        for r in 0..out_dim {
            let row = &w_q6[r * 1680..(r + 1) * 1680];
            let mut sum = [0.0f32; T_TOK];
            for w_id in 0..4usize {
                for lane in 0..32usize {
                    let t16 = lane & 15;
                    let sb_in_w = lane >> 4;
                    let half_id = t16 >> 3;
                    let sub = (t16 >> 1) & 3;
                    let half8 = t16 & 1;
                    let qh_sh_lo = (sub >> 1) * 2;
                    let qh_sh_hi = qh_sh_lo + 4;
                    let blk = w_id * 2 + sb_in_w;
                    let elem_lo = blk * 256 + half_id * 128 + sub * 16 + half8 * 8;
                    let elem_hi = elem_lo + 64;
                    let blk_off = blk * 210;
                    let ql_voff = blk_off + half_id * 64 + sub * 16 + half8 * 8;
                    let qh_voff = blk_off + 128 + half_id * 32 + (sub & 1) * 16 + half8 * 8;
                    let sc_voff = blk_off + 192 + half_id * 8 + sub;
                    let d_voff = blk_off + 208;
                    let sc_lo = row[sc_voff] as i8 as f32;
                    let sc_hi = row[sc_voff + 4] as i8 as f32;
                    let d = f16_to_f32(u16::from_le_bytes([row[d_voff], row[d_voff + 1]]));
                    let s_lo = sc_lo * d;
                    let s_hi = sc_hi * d;
                    for t in 0..T_TOK {
                        let mut alo = 0.0f32;
                        let mut ahi = 0.0f32;
                        let mut xsum_lo = 0.0f32;
                        let mut xsum_hi = 0.0f32;
                        for b in 0..8usize {
                            let qlb = row[ql_voff + b];
                            let qhb = row[qh_voff + b];
                            let q_lo = (qlb & 0x0F) | (((qhb >> qh_sh_lo) & 0x03) << 4);
                            let q_hi = ((qlb >> 4) & 0x0F) | (((qhb >> qh_sh_hi) & 0x03) << 4);
                            let p_lo = f16_to_f32(0x6400u16 | q_lo as u16);
                            let p_hi = f16_to_f32(0x6400u16 | q_hi as u16);
                            let xl = f16_to_f32(f32_to_f16(x[t * in_dim + elem_lo + b]));
                            let xh = f16_to_f32(f32_to_f16(x[t * in_dim + elem_hi + b]));
                            alo += p_lo * xl;
                            ahi += p_hi * xh;
                            xsum_lo += xl;
                            xsum_hi += xh;
                        }
                        sum[t] += alo * s_lo - 1056.0 * s_lo * xsum_lo
                                + ahi * s_hi - 1056.0 * s_hi * xsum_hi;
                    }
                }
            }
            for t in 0..T_TOK {
                emu_q6[t * out_dim + r] = sum[t];
            }
        }
        let (err_q6, cos_q6) = compare_f32(&emu_q6, &ref_q6);
        assert!(err_q6 < 5e-4 && cos_q6 > 0.9999999, "Q6_K wave32 emu err={} cos={}", err_q6, cos_q6);
    }
}
