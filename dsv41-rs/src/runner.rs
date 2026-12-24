//! Dual-GPU Linux `/dev/kfd` PM4 Compute + SDMA6 Execution Runner for `DeepSeek-V4.1-Flash-1214`.
//!
//! Wraps `crate::kfd` (`AMD:0` discrete `gfx1102` + optional `AMD:1` iGPU `gfx1103` coherent host RAM)
//! with:
//! - Pre-allocated executable `VramRebar` `.hsaco` code slabs loaded from `AotManifest`
//! - Pre-allocated `HostUncachedGtt` kernarg & PM4 indirect-buffer ring pools
//! - Async dual-GPU batch submission (`submit_async` + `wait`) so `AMD:0` (Tier-0 VRAM MoE +
//!   shared expert) and `AMD:1` (Tier-1/Tier-2 coherent RAM MoE) execute concurrently
//! - Exact `#[repr(C, packed(4))]` kernarg structs with compile-time `size_of` + `offset_of`
//!   assertions matching every single one of the 114 kernels in `dsv41_aot_hip_v1` byte-for-byte.

#![allow(dead_code)]

use crate::kfd::{wc_sfence, AllocKind, KfdBuffer, KfdRuntime, Pm4Builder, Sdma6Builder};
use crate::manifest::{AotManifest, KernelHandle};
use std::collections::HashMap;
use std::mem::{offset_of, size_of};
use std::time::Duration;

pub const GPU_TIMEOUT: Duration = Duration::from_secs(30);
const KERNARG_RING_BYTES: usize = 8 * 1024 * 1024;
const IB_RING_BYTES: usize = 8 * 1024 * 1024;

#[inline]
pub const fn div_ceil_u32(a: u32, b: u32) -> u32 {
    (a + b - 1) / b
}

#[inline]
fn round_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[inline]
unsafe fn struct_as_bytes<T: Copy>(val: &T) -> &[u8] {
    std::slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>())
}

// ============================================================================
// Exact AMDGPU C-ABI Kernarg Structs (all 64-bit pointers first, 32-bit scalars after)
// `#[repr(C, packed(4))]` matches `.kd` `kernarg_size` with zero trailing 8B padding!
// ============================================================================

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormArgs {
    pub out: u64,
    pub x: u64,
    pub weight: u64,
    pub n_tok: i32,
    pub dim: i32,
    pub eps: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct HcInitArgs {
    pub h_out: u64,
    pub pre_mix_out: u64,
    pub x_in: u64,
    pub n_tok: i32,
    pub dim: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct HcMixesProjArgs {
    pub mixes_out: u64,
    pub x: u64,
    pub hc_fn: u64,
    pub n_tok: i32,
    pub hc_dim: i32,
    pub mix_hc: i32,
    pub eps: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct HcSplitSinkhornArgs {
    pub pre_out: u64,
    pub post_out: u64,
    pub comb_out: u64,
    pub mixes: u64,
    pub hc_scale: u64,
    pub hc_base: u64,
    pub n_tok: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct HcPreArgs {
    pub out: u64,
    pub x: u64,
    pub pre: u64,
    pub n_tok: i32,
    pub dim: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct HcPostArgs {
    pub out: u64,
    pub sub_out: u64,
    pub res: u64,
    pub post: u64,
    pub comb: u64,
    pub n_tok: i32,
    pub dim: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct HcPreRmsNormArgs {
    pub out: u64,
    pub x: u64,
    pub pre: u64,
    pub weight: u64,
    pub n_tok: i32,
    pub dim: i32,
    pub eps: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct MoeMergeHcPostArgs {
    pub out: u64,
    pub res: u64,
    pub se_out: u64,
    pub p0: u64,
    pub p1: u64,
    pub p2: u64,
    pub p3: u64,
    pub post: u64,
    pub comb: u64,
    pub n_tok: i32,
    pub dim: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct HcMeanTapArgs {
    pub tap_out: u64,
    pub h: u64,
    pub n_tok: i32,
    pub dim: i32,
    pub out_stride: i32,
    pub out_col_offset: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct EngramGateAddArgs {
    pub h_out: u64,
    pub h: u64,
    pub kv: u64,
    pub qw: u64,
    pub kw: u64,
    pub token_mask: u64,
    pub n_tok: i32,
    pub dim: i32,
    pub use_mask: i32,
    pub eps: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct RopeTailArgs {
    pub x: u64,
    pub cos_tbl: u64,
    pub sin_tbl: u64,
    pub pos_ids: u64,
    pub n_tok: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub rope_dim: i32,
    pub inverse: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct KvRingScatterArgs {
    pub window_kv_cache: u64,
    pub window_topk_idxs: u64,
    pub kv: u64,
    pub n_tok: i32,
    pub start_pos: i32,
    pub window_size: i32,
    pub head_dim: i32,
    pub win_k: i32,
    pub write_idxs: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct CompressorR2PoolArgs {
    pub out: u64,
    pub kv_state: u64,
    pub score_state: u64,
    pub kv_in: u64,
    pub score_in: u64,
    pub norm_w: u64,
    pub n_tok: i32,
    pub start_pos: i32,
    pub head_dim: i32,
    pub eps: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct IndexerWeightsScaleArgs {
    pub weights_out: u64,
    pub x: u64,
    pub w_proj: u64,
    pub n_tok: i32,
    pub n_heads: i32,
    pub dim: i32,
    pub scale: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct Csa2IndexerScoreArgs {
    pub scores_out: u64,
    pub q: u64,
    pub k: u64,
    pub w: u64,
    pub m: i32,
    pub n: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct IndexerMaskCandidateTopkArgs {
    pub out_idxs: u64,
    pub scores: u64,
    pub cand_mask: u64,
    pub m: i32,
    pub tc: i32,
    pub start_pos: i32,
    pub ratio: i32,
    pub index_topk: i32,
    pub offset: i32,
    pub mode: i32,
    pub cand_topk_blocks: i32,
    pub cand_block_size: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct Csa2SparseAttnC1Args {
    pub o_out: u64,
    pub q: u64,
    pub kv_win: u64,
    pub kv_comp: u64,
    pub attn_sink: u64,
    pub topk_idxs: u64,
    pub m: i32,
    pub win_n: i32,
    pub comp_n: i32,
    pub topk: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct Csa2SparseAttnSplitArgs {
    pub part_o: u64,
    pub part_ml: u64,
    pub q: u64,
    pub kv_win: u64,
    pub kv_comp: u64,
    pub topk_idxs: u64,
    pub m: i32,
    pub win_n: i32,
    pub comp_n: i32,
    pub topk: i32,
    pub split_c: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct Csa2SparseAttnCombineArgs {
    pub o_out: u64,
    pub part_o: u64,
    pub part_ml: u64,
    pub attn_sink: u64,
    pub m: i32,
    pub split_c: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct Exl3GemvMul1SkArgs {
    pub out_part: u64,
    pub trellis: u64,
    pub x_rot: u64,
    pub svh: u64,
    pub out_features: i32,
    pub in_features: i32,
    pub n_tok_actual: i32,
    pub k_splits: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct SkReduceF16Args {
    pub out: u64,
    pub part: u64,
    pub n_tok: i32,
    pub out_features: i32,
    pub k_splits: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct MoeGateGemvScoresArgs {
    pub scores_out: u64,
    pub biased_out: u64,
    pub x: u64,
    pub gate_w: u64,
    pub bias: u64,
    pub n_tok: i32,
    pub n_experts: i32,
    pub dim: i32,
    pub inv_gate_temp: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct MoeGateTopkArgs {
    pub top_idx: u64,
    pub top_w: u64,
    pub scores: u64,
    pub biased: u64,
    pub n_tok: i32,
    pub n_experts: i32,
    pub top_k: i32,
    pub route_scale: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct MoeGateSqrtSoftplusArgs {
    pub top_idx: u64,
    pub top_w: u64,
    pub x: u64,
    pub gate_w: u64,
    pub bias: u64,
    pub n_tok: i32,
    pub n_experts: i32,
    pub dim: i32,
    pub top_k: i32,
    pub inv_gate_temp: f32,
    pub route_scale: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct GemvF16Args {
    pub out: u64,
    pub x: u64,
    pub w: u64,
    pub n_tok: i32,
    pub n: i32,
    pub k: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct VecAddArgs {
    pub out: u64,
    pub a: u64,
    pub b: u64,
    pub n: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct SwigluClampArgs {
    pub out: u64,
    pub gate: u64,
    pub up: u64,
    pub n: i32,
    pub limit: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct TransposeTgdArgs {
    pub out: u64,
    pub inp: u64,
    pub a: i32,
    pub b: i32,
    pub d: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct Concat2dI32Args {
    pub out: u64,
    pub a: u64,
    pub b: u64,
    pub m: i32,
    pub wa: i32,
    pub wb: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct ArgmaxP1Args {
    pub part_val: u64,
    pub part_idx: u64,
    pub logits: u64,
    pub n: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct ArgmaxReduceArgs {
    pub out_id: u64,
    pub part_val: u64,
    pub part_idx: u64,
    pub num_parts: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct DsparkMarkovGemvP1Args {
    pub out_logits: u64,
    pub part_val: u64,
    pub part_idx: u64,
    pub markov_w2: u64,
    pub markov_emb: u64,
    pub base_logits: u64,
    pub vocab_size: i32,
    pub rank: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct DsparkConfDotArgs {
    pub conf_out: u64,
    pub x: u64,
    pub markov_emb: u64,
    pub proj: u64,
    pub n_tok: i32,
    pub dim: i32,
    pub rank: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct PackedMoeP1Args {
    pub mid_out: u64,
    pub x_in: u64,
    pub blob_ptrs: u64,
    pub metas: u64,
    pub tok_idx: u64,
    pub slot_w: u64,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct PackedMoeP2Args {
    pub slot_out: u64,
    pub mid_in: u64,
    pub blob_ptrs: u64,
    pub metas: u64,
    pub tok_idx: u64,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct PackedMoeReduceArgs {
    pub out: u64,
    pub slot_out: u64,
    pub tok_idx: u64,
    pub top_k: i32,
    pub dim: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct PackedMoeGrpP1Args {
    pub mid_out: u64,
    pub x_in: u64,
    pub blob_ptrs: u64,
    pub metas: u64,
    pub grp_tok_off: u64,
    pub grp_tok_cnt: u64,
    pub slot_tok_idx: u64,
    pub slot_w: u64,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct PackedMoeGrpP2Args {
    pub slot_out: u64,
    pub mid_in: u64,
    pub blob_ptrs: u64,
    pub metas: u64,
    pub grp_tok_off: u64,
    pub grp_tok_cnt: u64,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct PackedMoeGrpReduceArgs {
    pub out: u64,
    pub slot_out: u64,
    pub tok_slot_map: u64,
    pub top_k: i32,
    pub dim: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct Exl3Had128Args {
    pub x_rot: u64,
    pub x: u64,
    pub suh: u64,
    pub n_tok: i32,
    pub in_features: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct Exl3GemvMul1Args {
    pub out: u64,
    pub trellis: u64,
    pub x_rot: u64,
    pub svh: u64,
    pub out_features: i32,
    pub in_features: i32,
    pub n_tok_actual: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct WoAGroupedArgs {
    pub out: u64,
    pub inp: u64,
    pub trellis_ptrs: u64,
    pub suh_ptrs: u64,
    pub svh_ptrs: u64,
    pub n_tok_actual: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct HcMixesProjSkArgs {
    pub part_buf: u64,
    pub x: u64,
    pub hc_fn: u64,
    pub n_tok: i32,
    pub hc_dim: i32,
    pub mix_hc: i32,
    pub k_splits: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct HcSplitSinkhornSkArgs {
    pub pre_out: u64,
    pub post_out: u64,
    pub comb_out: u64,
    pub part_buf: u64,
    pub hc_scale: u64,
    pub hc_base: u64,
    pub n_tok: i32,
    pub hc_dim: i32,
    pub k_splits: i32,
    pub rms_eps: f32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct WoAGroupedSkArgs {
    pub out_part: u64,
    pub inp: u64,
    pub trellis_ptrs: u64,
    pub suh_ptrs: u64,
    pub n_tok_actual: i32,
    pub k_splits: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct WoASkReduceHadArgs {
    pub out: u64,
    pub part: u64,
    pub svh_ptrs: u64,
    pub n_tok: i32,
    pub k_splits: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct Exl3SkHadArgs {
    pub out_part: u64,
    pub trellis: u64,
    pub x_in: u64,
    pub suh: u64,
    pub out_features: i32,
    pub in_features: i32,
    pub n_tok_actual: i32,
    pub k_splits: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct SkReduceHadF16Args {
    pub out: u64,
    pub part: u64,
    pub svh: u64,
    pub n_tok: i32,
    pub out_features: i32,
    pub k_splits: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct SharedP1SkArgs {
    pub out_part: u64,
    pub w1_trellis: u64,
    pub w1_suh: u64,
    pub w3_trellis: u64,
    pub w3_suh: u64,
    pub x_in: u64,
    pub inter_dim: i32,
    pub in_features: i32,
    pub n_tok_actual: i32,
    pub k_splits: i32,
}

#[repr(C, packed(4))]
#[derive(Debug, Clone, Copy)]
pub struct SharedP1ReduceHadSwigluArgs {
    pub mid_out: u64,
    pub part: u64,
    pub w1_svh: u64,
    pub w3_svh: u64,
    pub n_tok: i32,
    pub inter_dim: i32,
    pub k_splits: i32,
    pub limit: f32,
}

// Compile-time ABI size and key-offset assertions matching `dsv41_aot_hip_v1` manifest byte-for-byte!
const _: () = {
    assert!(size_of::<RmsNormArgs>() == 36);
    assert!(offset_of!(RmsNormArgs, eps) == 32);
    assert!(size_of::<HcInitArgs>() == 32);
    assert!(offset_of!(HcInitArgs, dim) == 28);
    assert!(size_of::<HcMixesProjArgs>() == 40);
    assert!(offset_of!(HcMixesProjArgs, eps) == 36);
    assert!(size_of::<HcSplitSinkhornArgs>() == 52);
    assert!(offset_of!(HcSplitSinkhornArgs, n_tok) == 48);
    assert!(size_of::<HcPreArgs>() == 32);
    assert!(offset_of!(HcPreArgs, dim) == 28);
    assert!(size_of::<HcPostArgs>() == 48);
    assert!(offset_of!(HcPostArgs, dim) == 44);
    assert!(size_of::<HcMeanTapArgs>() == 32);
    assert!(offset_of!(HcMeanTapArgs, out_col_offset) == 28);
    assert!(size_of::<EngramGateAddArgs>() == 64);
    assert!(offset_of!(EngramGateAddArgs, eps) == 60);
    assert!(size_of::<RopeTailArgs>() == 52);
    assert!(offset_of!(RopeTailArgs, inverse) == 48);
    assert!(size_of::<KvRingScatterArgs>() == 48);
    assert!(offset_of!(KvRingScatterArgs, write_idxs) == 44);
    assert!(size_of::<CompressorR2PoolArgs>() == 64);
    assert!(offset_of!(CompressorR2PoolArgs, eps) == 60);
    assert!(size_of::<IndexerWeightsScaleArgs>() == 40);
    assert!(offset_of!(IndexerWeightsScaleArgs, scale) == 36);
    assert!(size_of::<Csa2IndexerScoreArgs>() == 40);
    assert!(offset_of!(Csa2IndexerScoreArgs, n) == 36);
    assert!(size_of::<IndexerMaskCandidateTopkArgs>() == 60);
    assert!(offset_of!(IndexerMaskCandidateTopkArgs, cand_block_size) == 56);
    assert!(size_of::<Csa2SparseAttnC1Args>() == 64);
    assert!(offset_of!(Csa2SparseAttnC1Args, topk) == 60);
    assert!(size_of::<Csa2SparseAttnSplitArgs>() == 68);
    assert!(offset_of!(Csa2SparseAttnSplitArgs, split_c) == 64);
    assert!(size_of::<Csa2SparseAttnCombineArgs>() == 40);
    assert!(offset_of!(Csa2SparseAttnCombineArgs, split_c) == 36);
    assert!(size_of::<MoeGateGemvScoresArgs>() == 56);
    assert!(offset_of!(MoeGateGemvScoresArgs, inv_gate_temp) == 52);
    assert!(size_of::<MoeGateTopkArgs>() == 48);
    assert!(offset_of!(MoeGateTopkArgs, route_scale) == 44);
    assert!(size_of::<MoeGateSqrtSoftplusArgs>() == 64);
    assert!(offset_of!(MoeGateSqrtSoftplusArgs, route_scale) == 60);
    assert!(size_of::<GemvF16Args>() == 36);
    assert!(offset_of!(GemvF16Args, k) == 32);
    assert!(size_of::<VecAddArgs>() == 28);
    assert!(offset_of!(VecAddArgs, n) == 24);
    assert!(size_of::<SwigluClampArgs>() == 32);
    assert!(offset_of!(SwigluClampArgs, limit) == 28);
    assert!(size_of::<TransposeTgdArgs>() == 28);
    assert!(offset_of!(TransposeTgdArgs, d) == 24);
    assert!(size_of::<Concat2dI32Args>() == 36);
    assert!(offset_of!(Concat2dI32Args, wb) == 32);
    assert!(size_of::<ArgmaxP1Args>() == 28);
    assert!(offset_of!(ArgmaxP1Args, n) == 24);
    assert!(size_of::<ArgmaxReduceArgs>() == 28);
    assert!(offset_of!(ArgmaxReduceArgs, num_parts) == 24);
    assert!(size_of::<DsparkMarkovGemvP1Args>() == 56);
    assert!(offset_of!(DsparkMarkovGemvP1Args, rank) == 52);
    assert!(size_of::<DsparkConfDotArgs>() == 44);
    assert!(offset_of!(DsparkConfDotArgs, rank) == 40);
    assert!(size_of::<PackedMoeP1Args>() == 48);
    assert!(offset_of!(PackedMoeP1Args, slot_w) == 40);
    assert!(size_of::<PackedMoeP2Args>() == 40);
    assert!(offset_of!(PackedMoeP2Args, tok_idx) == 32);
    assert!(size_of::<PackedMoeReduceArgs>() == 32);
    assert!(offset_of!(PackedMoeReduceArgs, dim) == 28);
    assert!(size_of::<PackedMoeGrpP1Args>() == 64);
    assert!(offset_of!(PackedMoeGrpP1Args, slot_w) == 56);
    assert!(size_of::<PackedMoeGrpP2Args>() == 48);
    assert!(offset_of!(PackedMoeGrpP2Args, grp_tok_cnt) == 40);
    assert!(size_of::<PackedMoeGrpReduceArgs>() == 32);
    assert!(offset_of!(PackedMoeGrpReduceArgs, dim) == 28);
    assert!(size_of::<Exl3Had128Args>() == 32);
    assert!(offset_of!(Exl3Had128Args, in_features) == 28);
    assert!(size_of::<Exl3GemvMul1Args>() == 44);
    assert!(offset_of!(Exl3GemvMul1Args, n_tok_actual) == 40);
    assert!(size_of::<WoAGroupedArgs>() == 44);
    assert!(offset_of!(WoAGroupedArgs, n_tok_actual) == 40);
    assert!(size_of::<HcMixesProjSkArgs>() == 40);
    assert!(offset_of!(HcMixesProjSkArgs, k_splits) == 36);
    assert!(size_of::<HcSplitSinkhornSkArgs>() == 64);
    assert!(offset_of!(HcSplitSinkhornSkArgs, rms_eps) == 60);
    assert!(size_of::<WoAGroupedSkArgs>() == 40);
    assert!(offset_of!(WoAGroupedSkArgs, k_splits) == 36);
    assert!(size_of::<WoASkReduceHadArgs>() == 32);
    assert!(offset_of!(WoASkReduceHadArgs, k_splits) == 28);
    assert!(size_of::<Exl3SkHadArgs>() == 48);
    assert!(offset_of!(Exl3SkHadArgs, k_splits) == 44);
    assert!(size_of::<SkReduceHadF16Args>() == 36);
    assert!(offset_of!(SkReduceHadF16Args, k_splits) == 32);
    assert!(size_of::<SharedP1SkArgs>() == 64);
    assert!(offset_of!(SharedP1SkArgs, k_splits) == 60);
    assert!(size_of::<SharedP1ReduceHadSwigluArgs>() == 48);
    assert!(offset_of!(SharedP1ReduceHadSwigluArgs, limit) == 44);
};

/// Return the Rust `size_of::<...>()` expected for any kernel name in `dsv41_aot_hip_v1`.
pub fn expected_kernarg_size_for_kernel(name: &str) -> Option<usize> {
    match name {
        "rms_norm_f16" | "rms_norm_f16_wf32" => Some(size_of::<RmsNormArgs>()),
        "hc_init_f16" => Some(size_of::<HcInitArgs>()),
        "hc_mixes_proj" => Some(size_of::<HcMixesProjArgs>()),
        "hc_mixes_proj_sk" => Some(size_of::<HcMixesProjSkArgs>()),
        "hc_split_sinkhorn_dyn" => Some(size_of::<HcSplitSinkhornArgs>()),
        "hc_split_sinkhorn_sk" => Some(size_of::<HcSplitSinkhornSkArgs>()),
        "hc_pre_f16" => Some(size_of::<HcPreArgs>()),
        "hc_post_f16" => Some(size_of::<HcPostArgs>()),
        "hc_pre_rms_norm_f16" => Some(size_of::<HcPreRmsNormArgs>()),
        "moe_merge_hc_post_f16" => Some(size_of::<MoeMergeHcPostArgs>()),
        "hc_mean_tap_f16" => Some(size_of::<HcMeanTapArgs>()),
        "engram_gate_add_f16" => Some(size_of::<EngramGateAddArgs>()),
        "rope_tail_f16" => Some(size_of::<RopeTailArgs>()),
        "kv_ring_scatter_f16" => Some(size_of::<KvRingScatterArgs>()),
        "compressor_r2_pool_f16" => Some(size_of::<CompressorR2PoolArgs>()),
        "indexer_weights_scale_f16" => Some(size_of::<IndexerWeightsScaleArgs>()),
        "csa2_indexer_score_dyn_f16" | "csa2_indexer_score_wmma_f16" => {
            Some(size_of::<Csa2IndexerScoreArgs>())
        }
        "indexer_mask_candidate_topk" => Some(size_of::<IndexerMaskCandidateTopkArgs>()),
        "csa2_sparse_attn_dyn_c1_f16" | "csa2_sparse_attn_wmma_c1_f16" => {
            Some(size_of::<Csa2SparseAttnC1Args>())
        }
        "csa2_sparse_attn_dyn_split_f16" | "csa2_sparse_attn_wmma_split_f16" => {
            Some(size_of::<Csa2SparseAttnSplitArgs>())
        }
        "csa2_sparse_attn_combine_dyn_f16" => Some(size_of::<Csa2SparseAttnCombineArgs>()),
        "moe_gate_gemv_scores" => Some(size_of::<MoeGateGemvScoresArgs>()),
        "moe_gate_topk" => Some(size_of::<MoeGateTopkArgs>()),
        "moe_gate_sqrtsoftplus" => Some(size_of::<MoeGateSqrtSoftplusArgs>()),
        "gemv_f16_w16" | "gemv_f16_wf32" => Some(size_of::<GemvF16Args>()),
        "vec_add_f16" | "vec_add_f32" | "vec_add_f32_to_f16" | "vec_add_f32_f16_to_f16" => {
            Some(size_of::<VecAddArgs>())
        }
        "swiglu_clamp_f16" => Some(size_of::<SwigluClampArgs>()),
        "transpose_tgd_f16" => Some(size_of::<TransposeTgdArgs>()),
        "concat_2d_i32" => Some(size_of::<Concat2dI32Args>()),
        "argmax_f32_p1" => Some(size_of::<ArgmaxP1Args>()),
        "argmax_reduce_f32" => Some(size_of::<ArgmaxReduceArgs>()),
        "dspark_markov_gemv_p1" => Some(size_of::<DsparkMarkovGemvP1Args>()),
        "dspark_conf_dot" => Some(size_of::<DsparkConfDotArgs>()),
        "dsv41_packed_moe_p1"
        | "dsv41_packed_moe_p1_nt"
        | "dsv41_packed_moe_p1_par"
        | "dsv41_packed_moe_p2_swiglu" => Some(size_of::<PackedMoeP1Args>()),
        "dsv41_packed_moe_p2" | "dsv41_packed_moe_p2_nt" => Some(size_of::<PackedMoeP2Args>()),
        "dsv41_packed_moe_reduce" => Some(size_of::<PackedMoeReduceArgs>()),
        "dsv41_packed_moe_grp_p1"
        | "dsv41_packed_moe_grp_p1_nt"
        | "dsv41_packed_moe_grp6_p1"
        | "dsv41_packed_moe_grp6_p1_nt" => Some(size_of::<PackedMoeGrpP1Args>()),
        "dsv41_packed_moe_grp_p2"
        | "dsv41_packed_moe_grp_p2_nt"
        | "dsv41_packed_moe_grp6_p2"
        | "dsv41_packed_moe_grp6_p2_nt" => Some(size_of::<PackedMoeGrpP2Args>()),
        "dsv41_packed_moe_grp_reduce" => Some(size_of::<PackedMoeGrpReduceArgs>()),
        "exl3_had128_suh_dyn_f16" | "exl3_had128_suh_dyn_f32" => Some(size_of::<Exl3Had128Args>()),
        "dsv41_wo_a_grouped_k10_f16" | "dsv41_wo_a_grouped_k10_t6_f16" => {
            Some(size_of::<WoAGroupedArgs>())
        }
        "dsv41_wo_a_grouped_sk_k10_t1_f32"
        | "dsv41_wo_a_grouped_sk_k10_t3_f32"
        | "dsv41_wo_a_grouped_sk_k10_t6_f32"
        | "dsv41_wo_a_grouped_sk_k10_t8_f32"
        | "dsv41_wo_a_grouped_sk_k10_t16_f32" => Some(size_of::<WoAGroupedSkArgs>()),
        "wo_a_sk_reduce_had_f16" => Some(size_of::<WoASkReduceHadArgs>()),
        "sk_reduce_f16" => Some(size_of::<SkReduceF16Args>()),
        "sk_reduce_had_f16" => Some(size_of::<SkReduceHadF16Args>()),
        "shared_p1_reduce_had_swiglu_f16" => Some(size_of::<SharedP1ReduceHadSwigluArgs>()),
        s if s.starts_with("dsv41_exl3_sk_had_") => Some(size_of::<Exl3SkHadArgs>()),
        s if s.starts_with("dsv41_shared_p1_sk_") => Some(size_of::<SharedP1SkArgs>()),
        s if s.starts_with("exl3_gemv_mul1_sk_") => Some(size_of::<Exl3GemvMul1SkArgs>()),
        s if s.starts_with("exl3_gemv_mul1_dyn_") => Some(size_of::<Exl3GemvMul1Args>()),
        _ => None,
    }
}

/// Validate every kernel in an `AotManifest` against our compiled Rust ABI structs.
pub fn verify_manifest_kernarg_abi(manifest: &AotManifest) -> Result<usize, String> {
    for k in &manifest.kernels {
        let Some(exp_sz) = expected_kernarg_size_for_kernel(&k.name) else {
            return Err(format!("unrecognized kernel '{}' in manifest", k.name));
        };
        if k.kernarg_size as usize != exp_sz {
            return Err(format!(
                "ABI kernarg_size mismatch for '{}' ({}): manifest={} != rust={}",
                k.name, k.arch, k.kernarg_size, exp_sz
            ));
        }
    }
    Ok(manifest.kernels.len())
}

// ============================================================================
// Dual-GPU PM4 Compute + SDMA6 Runner (`Dsv41Runner`)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct SyncToken {
    pub dev_idx: usize,
    pub sig_slot: usize,
    pub sig_val: u64,
}

#[derive(Debug, Clone, Copy)]
pub enum VecAddKind {
    F16,
    F32,
    F32ToF16,
    F32F16ToF16,
}

impl VecAddKind {
    pub const fn kernel_name(self) -> &'static str {
        match self {
            VecAddKind::F16 => "vec_add_f16",
            VecAddKind::F32 => "vec_add_f32",
            VecAddKind::F32ToF16 => "vec_add_f32_to_f16",
            VecAddKind::F32F16ToF16 => "vec_add_f32_f16_to_f16",
        }
    }
}

struct GpuStream {
    dev_idx: usize,
    arch: String,
    _code_slab: KfdBuffer,
    kernels: HashMap<String, KernelHandle>,
    kernarg_ring: KfdBuffer,
    kernarg_cursor: usize,
    ib_ring: KfdBuffer,
    ib_cursor: usize,
    pm4: Pm4Builder,
    batch_has_ops: bool,
    compute_sig_slot: usize,
    next_compute_sig: u64,
    sdma_sig_slot: usize,
    next_sdma_sig: u64,
}

pub struct Dsv41Runner {
    pub rt: KfdRuntime,
    signals: KfdBuffer,
    streams: Vec<GpuStream>,
    sk_part_va: u64,
    sk_part_bytes: usize,
}

impl Dsv41Runner {
    /// Open `/dev/kfd`, load all AOT `.hsaco` kernels for `AMD:0` (`gfx1102`) and optional
    /// `AMD:1` (`gfx1103`) into executable VRAM slabs, and initialize hardware queues & rings.
    pub fn open(manifest: &AotManifest) -> Result<Self, String> {
        Self::open_with_options(manifest, true)
    }

    /// Open `/dev/kfd` with explicit control over whether secondary `AMD:1` iGPU is initialized.
    pub fn open_with_options(manifest: &AotManifest, enable_igpu: bool) -> Result<Self, String> {
        verify_manifest_kernarg_abi(manifest)?;

        let max_pasid_tries = 1usize;
        let mut last_err = String::new();
        for pasid_try in 0..max_pasid_tries {
            match Self::open_with_options_once(manifest, enable_igpu) {
                Ok(runner) => {
                    if pasid_try > 0 {
                        eprintln!(
                            "[runner] acquired healthy KFD PASID on attempt {}/{}",
                            pasid_try + 1,
                            max_pasid_tries
                        );
                    }
                    if std::env::var_os("DSV41_KFD_PING_ONLY").is_some() {
                        println!("KFD_PING_OK");
                        std::process::exit(0);
                    }
                    return Ok(runner);
                }
                Err(e) => {
                    last_err = e;
                    // Fresh `/dev/kfd` + `/dev/dri/renderD*` open yields a new PASID & GPU VM
                    // (works around post-reset `gfx1103` `CPF PERMISSION_FAULTS: 0x3` on stale PASIDs).
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
        Err(format!(
            "failed to acquire healthy KFD PASID after {} attempts: {}",
            max_pasid_tries, last_err
        ))
    }

    fn open_with_options_once(manifest: &AotManifest, enable_igpu: bool) -> Result<Self, String> {
        let mut rt = KfdRuntime::open()?;
        if rt.devices.is_empty() {
            return Err("no AMD KFD GPUs available".to_string());
        }

        let max_gpus = if enable_igpu { rt.devices.len().min(2) } else { 1 };

        // Shared signal page mapped to all active GPUs (slots 0..8, 16 bytes each)
        let mut signals = rt.devices[0].alloc(4096, AllocKind::HostUncachedGtt)?;
        signals.slice_mut()?.fill(0);
        for d in 1..max_gpus {
            let gid = rt.devices[d].topo.gpu_id;
            signals.map_to_gpu(gid)?;
        }

        let mut streams = Vec::new();
        for dev_idx in 0..max_gpus {
            let arch = rt.devices[dev_idx].topo.arch.clone();
            let bins = match manifest.load_arch_binaries(&arch) {
                Ok(b) => b,
                Err(e) => {
                    if dev_idx == 0 {
                        return Err(format!("failed to load primary GPU ({}) kernels: {}", arch, e));
                    }
                    // Secondary GPU arch not in manifest -> skip gracefully
                    eprintln!("[runner] skipping AMD:{} ({}): {}", dev_idx, arch, e);
                    continue;
                }
            };

            let mut total_code = 0usize;
            for kb in &bins {
                total_code += round_up(kb.loaded.image.len().max(1), 4096);
            }
            let mut code_slab = rt.devices[dev_idx].alloc(total_code.max(4096), AllocKind::VramRebar)?;
            let mut kernels = HashMap::with_capacity(bins.len());
            let mut off = 0usize;
            for kb in &bins {
                code_slab.write_bytes(off, &kb.loaded.image)?;
                let code_va = code_slab.va + off as u64;
                let handle = kb.bind_at(code_va);
                kernels.insert(kb.entry.name.clone(), handle);
                off += round_up(kb.loaded.image.len().max(1), 4096);
            }
            wc_sfence();

            let mut kernarg_ring = rt.devices[dev_idx].alloc(KERNARG_RING_BYTES, AllocKind::HostUncachedGtt)?;
            kernarg_ring.slice_mut()?.fill(0);
            let mut ib_ring = rt.devices[dev_idx].alloc(IB_RING_BYTES, AllocKind::HostUncachedGtt)?;
            ib_ring.slice_mut()?.fill(0);
            wc_sfence();

            // Create compute queues on ALL active GPUs at startup (before multi-GiB USERPTR
            // allocations) so `ring`/`gart`/`eop`/`cwsr` are pinned cleanly in low-pressure VM.
            rt.devices[dev_idx].ensure_compute_queue()?;
            if dev_idx == 0 {
                rt.devices[dev_idx].ensure_sdma_queue()?;
            }

            streams.push(GpuStream {
                dev_idx,
                arch,
                _code_slab: code_slab,
                kernels,
                kernarg_ring,
                kernarg_cursor: 0,
                ib_ring,
                ib_cursor: 0,
                pm4: Pm4Builder::new(),
                batch_has_ops: false,
                compute_sig_slot: dev_idx * 2,
                next_compute_sig: 1,
                sdma_sig_slot: dev_idx * 2 + 1,
                next_sdma_sig: 1,
            });
        }

        let mut runner = Self {
            rt,
            signals,
            streams,
            sk_part_va: 0,
            sk_part_bytes: 0,
        };
        // Hardware-verify every compute queue (`AMD:0` and optional `AMD:1`) with a fast
        // 1-packet `memory_barrier` ping at startup (80 ms timeout).
        let probe_timeout = Duration::from_millis(80);
        for d in 0..runner.streams.len() {
            runner.memory_barrier(d);
            if let Some(tok) = runner.submit_async(d)? {
                runner.rt.devices[tok.dev_idx].wait_signal(
                    &runner.signals,
                    tok.sig_slot * 16,
                    tok.sig_val,
                    probe_timeout,
                )?;
            }
        }
        Ok(runner)
    }

    #[inline]
    pub fn set_sk_part_buf(&mut self, va: u64, bytes: usize) {
        self.sk_part_va = va;
        self.sk_part_bytes = bytes;
    }

    #[inline]
    pub fn sk_part_buf(&self) -> (u64, usize) {
        (self.sk_part_va, self.sk_part_bytes)
    }

    #[inline]
    pub fn exl3_sk_k10_splits(
        &self,
        k2: u8,
        out_features: usize,
        in_features: usize,
        chunk: usize,
        out_fp16: bool,
    ) -> usize {
        if self.sk_part_va == 0
            || k2 != 10
            || !out_fp16
            || out_features > 5120
            || in_features < 1024
            || chunk == 0
            || chunk > 16
            || !self.has_kernel(0, "sk_reduce_f16")
            || std::env::var("DSV41_EXL3_SK").ok().as_deref() == Some("0")
        {
            return 1;
        }
        let k_splits = if in_features >= 2048 { 4 } else { 2 };
        let need_bytes = k_splits * chunk * out_features * 4;
        if need_bytes > self.sk_part_bytes {
            return 1;
        }
        k_splits
    }

    #[inline]
    pub fn has_gpu1(&self) -> bool {
        self.streams.len() > 1
    }

    #[inline]
    pub fn num_gpus(&self) -> usize {
        self.streams.len()
    }

    #[inline]
    pub fn gpu_arch(&self, dev_idx: usize) -> &str {
        &self.streams[dev_idx].arch
    }

    /// Preferred device for Tier-1/Tier-2 host-RAM MoE (`AMD:1` when available, else `AMD:0`).
    #[inline]
    pub fn host_moe_dev(&self) -> usize {
        if self.has_gpu1() { 1 } else { 0 }
    }

    pub fn kernel_handle(&self, dev_idx: usize, name: &str) -> Result<KernelHandle, String> {
        self.streams[dev_idx]
            .kernels
            .get(name)
            .copied()
            .ok_or_else(|| {
                format!(
                    "kernel '{}' not found on AMD:{} ({})",
                    name, dev_idx, self.streams[dev_idx].arch
                )
            })
    }

    pub fn has_kernel(&self, dev_idx: usize, name: &str) -> bool {
        self.streams[dev_idx].kernels.contains_key(name)
    }

    // ------------------------------------------------------------------------
    // Memory Allocation Helpers
    // ------------------------------------------------------------------------

    pub fn alloc_vram(&self, dev_idx: usize, size: usize) -> Result<KfdBuffer, String> {
        self.rt.devices[dev_idx].alloc(size, AllocKind::VramDeviceOnly)
    }

    pub fn alloc_vram_rebar(&self, dev_idx: usize, size: usize) -> Result<KfdBuffer, String> {
        self.rt.devices[dev_idx].alloc(size, AllocKind::VramRebar)
    }

    /// Allocate fine-grained uncached coherent GTT mapped to ALL active GPUs (ideal for
    /// CPU-polled outputs like `router_idx`, `argmax_out`, `dspark_conf_out`).
    pub fn alloc_host_coherent_shared(&self, size: usize) -> Result<KfdBuffer, String> {
        let mut buf = self.rt.devices[0].alloc(size, AllocKind::HostUncachedGtt)?;
        buf.slice_mut()?.fill(0);
        for d in 1..self.streams.len() {
            let gid = self.rt.devices[d].topo.gpu_id;
            buf.map_to_gpu(gid)?;
        }
        Ok(buf)
    }

    /// Allocate L2-cached host GTT mapped to ALL active GPUs (ideal for `AMD:1` iGPU scratch
    /// buffers `g1_mid`/`g1_slot_out`/`moe_x_shared` and metadata — relies on PM4 `memory_barrier()`
    /// GL2 invalidate at each batch boundary for CPU<->GPU and GPU0<->GPU1 coherency!).
    pub fn alloc_host_cached_shared(&self, size: usize) -> Result<KfdBuffer, String> {
        let primary = self.host_moe_dev();
        let mut buf = self.rt.devices[primary].alloc(size, AllocKind::HostCachedGtt)?;
        buf.slice_mut()?.fill(0);
        for d in 0..self.streams.len() {
            if d != primary {
                let gid = self.rt.devices[d].topo.gpu_id;
                buf.map_to_gpu(gid)?;
            }
        }
        Ok(buf)
    }

    /// Allocate large 4K-aligned anonymous host-RAM USERPTR buffer mapped to ALL active GPUs
    /// (compatible with Linux `O_DIRECT` NVMe reads AND L1/L2-cached full-bandwidth DDR5 access
    /// on `AMD:1` — PM4 `memory_barrier()` invalidates GL2 before each batch!).
    pub fn alloc_host_userptr_shared(&self, size: usize) -> Result<KfdBuffer, String> {
        let primary = self.host_moe_dev();
        let mut buf = self.rt.devices[primary].alloc(size, AllocKind::HostUserptr)?;
        for d in 0..self.streams.len() {
            if d != primary {
                let gid = self.rt.devices[d].topo.gpu_id;
                buf.map_to_gpu(gid)?;
            }
        }
        Ok(buf)
    }

    // ------------------------------------------------------------------------
    // Low-Level PM4 Batch Recording, Async Submit, Sync Wait & SDMA6 Copy
    // ------------------------------------------------------------------------

    pub fn exec_barrier(&mut self, dev_idx: usize) {
        let st = &mut self.streams[dev_idx];
        if st.batch_has_ops {
            st.pm4.exec_barrier();
        }
    }

    pub fn memory_barrier(&mut self, dev_idx: usize) {
        let st = &mut self.streams[dev_idx];
        st.pm4.memory_barrier();
        st.batch_has_ops = true;
    }

    /// Enqueue one kernel dispatch on `dev_idx` with raw kernarg bytes.
    pub fn enqueue_raw(
        &mut self,
        dev_idx: usize,
        kernel_name: &str,
        grid: [u32; 3],
        kernarg_bytes: &[u8],
        barrier_after: bool,
    ) -> Result<(), String> {
        if grid[0] == 0 || grid[1] == 0 || grid[2] == 0 {
            return Ok(());
        }
        let st = &mut self.streams[dev_idx];
        let handle = *st.kernels.get(kernel_name).ok_or_else(|| {
            format!(
                "kernel '{}' missing on AMD:{} ({})",
                kernel_name, dev_idx, st.arch
            )
        })?;
        if kernarg_bytes.len() != handle.kernarg_size as usize {
            return Err(format!(
                "kernarg size mismatch for '{}': got {} bytes, expected {}",
                kernel_name,
                kernarg_bytes.len(),
                handle.kernarg_size
            ));
        }

        if !st.batch_has_ops {
            st.pm4.exec_barrier();
            st.pm4.memory_barrier();
            st.batch_has_ops = true;
        }

        let need = round_up(kernarg_bytes.len().max(1), 128);
        if st.kernarg_cursor + need > st.kernarg_ring.size {
            st.kernarg_cursor = 0;
        }
        let ka_off = st.kernarg_cursor;
        st.kernarg_cursor += need;
        st.kernarg_ring.write_bytes(ka_off, kernarg_bytes)?;
        let ka_va = st.kernarg_ring.va + ka_off as u64;

        st.pm4.dispatch_kernel(
            handle.entry_va,
            handle.rsrc1,
            handle.rsrc2,
            handle.rsrc3,
            handle.wave32,
            ka_va,
            None,
            None,
            false,
            grid,
            handle.block_dim,
        );
        if barrier_after {
            st.pm4.exec_barrier();
        }
        Ok(())
    }

    pub fn enqueue_typed<T: Copy>(
        &mut self,
        dev_idx: usize,
        kernel_name: &str,
        grid: [u32; 3],
        args: &T,
        barrier_after: bool,
    ) -> Result<(), String> {
        let bytes = unsafe { struct_as_bytes(args) };
        self.enqueue_raw(dev_idx, kernel_name, grid, bytes, barrier_after)
    }

    /// Submit all recorded PM4 dispatches on `dev_idx` asynchronously and return a `SyncToken`.
    pub fn submit_async(&mut self, dev_idx: usize) -> Result<Option<SyncToken>, String> {
        let st = &mut self.streams[dev_idx];
        if !st.batch_has_ops {
            return Ok(None);
        }

        let sig_slot = st.compute_sig_slot;
        let sig_val = st.next_compute_sig;
        st.next_compute_sig += 1;
        let sig_va = self.signals.va + (sig_slot as u64) * 16;

        st.pm4.release_mem_signal_ex(sig_va, sig_val as u32, true);

        let ib_bytes = st.pm4.as_bytes();
        let ib_dwords = st.pm4.dwords.len() as u32;
        let need = round_up(ib_bytes.len(), 256);
        if need > st.ib_ring.size {
            return Err(format!(
                "PM4 batch ({} B) exceeds IB ring ({} B)",
                need, st.ib_ring.size
            ));
        }
        if st.ib_cursor + need > st.ib_ring.size {
            st.ib_cursor = 0;
        }
        let ib_off = st.ib_cursor;
        st.ib_cursor += need;
        st.ib_ring.write_bytes(ib_off, ib_bytes)?;
        let ib_va = st.ib_ring.va + ib_off as u64;

        wc_sfence();
        let q = self.rt.devices[dev_idx].ensure_compute_queue()?;
        q.submit_pm4_ib(ib_va, ib_dwords);

        st.pm4 = Pm4Builder::new();
        st.batch_has_ops = false;

        Ok(Some(SyncToken {
            dev_idx,
            sig_slot,
            sig_val,
        }))
    }

    /// Block until an async submission token completes on hardware.
    pub fn wait(&mut self, tok: SyncToken) -> Result<(), String> {
        self.rt.devices[tok.dev_idx].wait_signal(
            &self.signals,
            tok.sig_slot * 16,
            tok.sig_val,
            GPU_TIMEOUT,
        )
    }

    /// Submit current recorded batch on `dev_idx` (if non-empty) and wait for completion.
    pub fn flush_and_wait(&mut self, dev_idx: usize) -> Result<(), String> {
        if let Some(tok) = self.submit_async(dev_idx)? {
            self.wait(tok)?;
        }
        Ok(())
    }

    /// Submit one or more linear SDMA6 copies asynchronously on `dev_idx` and return a `SyncToken`.
    /// Note: caller must flush compute work that produces `src_va` before calling this, and must
    /// keep `src_va` immutable until `wait(tok)` completes!
    pub fn sdma_copies_async(
        &mut self,
        dev_idx: usize,
        copies: &[(u64, u64, usize)],
    ) -> Result<Option<SyncToken>, String> {
        let mut sdma = Sdma6Builder::new();
        let mut any = false;
        sdma.memory_barrier();
        for &(dst_va, src_va, nbytes) in copies {
            if nbytes > 0 {
                if any {
                    sdma.memory_barrier();
                }
                sdma.copy_linear(dst_va, src_va, nbytes);
                any = true;
            }
        }
        if !any {
            return Ok(None);
        }
        let st = &mut self.streams[dev_idx];
        let sig_slot = st.sdma_sig_slot;
        let sig_val = st.next_sdma_sig;
        st.next_sdma_sig += 1;
        let sig_va = self.signals.va + (sig_slot as u64) * 16;
        sdma.signal_ex(sig_va, sig_val as u32, true);
        let q = self.rt.devices[dev_idx].ensure_sdma_queue()?;
        q.submit_sdma6(&sdma.dwords)?;
        Ok(Some(SyncToken {
            dev_idx,
            sig_slot,
            sig_val,
        }))
    }

    /// Execute one or more linear SDMA6 copies synchronously on `dev_idx`.
    /// Note: caller must flush compute work that produces `src_va` before calling this.
    pub fn sdma_copies_sync(&mut self, dev_idx: usize, copies: &[(u64, u64, usize)]) -> Result<(), String> {
        if let Some(tok) = self.sdma_copies_async(dev_idx, copies)? {
            self.wait(tok)?;
        }
        Ok(())
    }

    pub fn sdma_copy_sync(&mut self, dev_idx: usize, dst_va: u64, src_va: u64, nbytes: usize) -> Result<(), String> {
        self.sdma_copies_sync(dev_idx, &[(dst_va, src_va, nbytes)])
    }

    // ========================================================================
    // High-Level Typed Kernel Helpers
    // ========================================================================

    pub fn rms_norm(
        &mut self,
        out_va: u64,
        x_va: u64,
        weight_va: u64,
        n_tok: usize,
        dim: usize,
        eps: f32,
        weight_fp32: bool,
    ) -> Result<(), String> {
        self.rms_norm_ex(out_va, x_va, weight_va, n_tok, dim, eps, weight_fp32, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_ex(
        &mut self,
        out_va: u64,
        x_va: u64,
        weight_va: u64,
        n_tok: usize,
        dim: usize,
        eps: f32,
        weight_fp32: bool,
        barrier_after: bool,
    ) -> Result<(), String> {
        let kname = if weight_fp32 { "rms_norm_f16_wf32" } else { "rms_norm_f16" };
        let args = RmsNormArgs {
            out: out_va,
            x: x_va,
            weight: weight_va,
            n_tok: n_tok as i32,
            dim: dim as i32,
            eps,
        };
        self.enqueue_typed(0, kname, [n_tok as u32, 1, 1], &args, barrier_after)
    }

    /// Stage 1 of EXL3 linear (`H_128(x * suh) -> x_rot`) with explicit `barrier_after` for concurrent batching.
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_had128(
        &mut self,
        x_rot_va: u64,
        x_va: u64,
        suh_va: u64,
        in_features: usize,
        n_tok: usize,
        in_fp16: bool,
        barrier_after: bool,
    ) -> Result<(), String> {
        let had_kname = if in_fp16 {
            "exl3_had128_suh_dyn_f16"
        } else {
            "exl3_had128_suh_dyn_f32"
        };
        let had_args = Exl3Had128Args {
            x_rot: x_rot_va,
            x: x_va,
            suh: suh_va,
            n_tok: n_tok as i32,
            in_features: in_features as i32,
        };
        self.enqueue_typed(
            0,
            had_kname,
            [(in_features / 128) as u32, n_tok as u32, 1],
            &had_args,
            barrier_after,
        )
    }

    /// Stage 2 of EXL3 linear (`trellis @ x_rot * svh -> out`, `1 <= chunk <= 16`) with explicit `barrier_after`.
    #[allow(clippy::too_many_arguments)]
    /// 1-launch fused 8-group `wo_a.slice.0..7` (k2=10, 4096->1024) reading `attn_o [M, 32768]`
    /// directly and writing `wo_a_out [M, 8192]` directly (eliminates 17 launches + both transposes!).
    pub fn wo_a_grouped_k10(
        &mut self,
        out_va: u64,
        inp_va: u64,
        trellis_ptrs_va: u64,
        suh_ptrs_va: u64,
        svh_ptrs_va: u64,
        n_tok: usize,
    ) -> Result<(), String> {
        let use_sk = self.sk_part_va != 0
            && n_tok >= 1
            && n_tok <= 16
            && self.has_kernel(0, "wo_a_sk_reduce_had_f16")
            && self.has_kernel(0, "dsv41_wo_a_grouped_sk_k10_t6_f32")
            && self.has_kernel(0, "dsv41_wo_a_grouped_sk_k10_t16_f32")
            && std::env::var("DSV41_WOA_SK").ok().as_deref() != Some("0");
        if use_sk {
            let max_ks = (self.sk_part_bytes / (n_tok * 8192 * 4)).min(4);
            let want_ks = std::env::var("DSV41_WOA_KS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let ks = want_ks.min(max_ks).max(1);
            if ks >= 2 {
                let sk_args = WoAGroupedSkArgs {
                    out_part: self.sk_part_va,
                    inp: inp_va,
                    trellis_ptrs: trellis_ptrs_va,
                    suh_ptrs: suh_ptrs_va,
                    n_tok_actual: n_tok as i32,
                    k_splits: ks as i32,
                };
                let kname = if n_tok == 1 && self.has_kernel(0, "dsv41_wo_a_grouped_sk_k10_t1_f32") {
                    "dsv41_wo_a_grouped_sk_k10_t1_f32"
                } else if n_tok <= 3 && self.has_kernel(0, "dsv41_wo_a_grouped_sk_k10_t3_f32") {
                    "dsv41_wo_a_grouped_sk_k10_t3_f32"
                } else if n_tok <= 8 && self.has_kernel(0, "dsv41_wo_a_grouped_sk_k10_t8_f32") {
                    "dsv41_wo_a_grouped_sk_k10_t8_f32"
                } else if n_tok <= 6 {
                    "dsv41_wo_a_grouped_sk_k10_t6_f32"
                } else {
                    "dsv41_wo_a_grouped_sk_k10_t16_f32"
                };
                self.enqueue_typed(0, kname, [8, 8, ks as u32], &sk_args, true)?;
                let red_args = WoASkReduceHadArgs {
                    out: out_va,
                    part: self.sk_part_va,
                    svh_ptrs: svh_ptrs_va,
                    n_tok: n_tok as i32,
                    k_splits: ks as i32,
                };
                return self.enqueue_typed(
                    0,
                    "wo_a_sk_reduce_had_f16",
                    [64, n_tok as u32, 1],
                    &red_args,
                    true,
                );
            }
        }
        let args = WoAGroupedArgs {
            out: out_va,
            inp: inp_va,
            trellis_ptrs: trellis_ptrs_va,
            suh_ptrs: suh_ptrs_va,
            svh_ptrs: svh_ptrs_va,
            n_tok_actual: n_tok as i32,
        };
        let kname = if n_tok <= 6 && self.has_kernel(0, "dsv41_wo_a_grouped_k10_t6_f16") {
            "dsv41_wo_a_grouped_k10_t6_f16"
        } else {
            "dsv41_wo_a_grouped_k10_f16"
        };
        self.enqueue_typed(0, kname, [8, 8, 1], &args, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_gemv_sk_k10_chunk(
        &mut self,
        out_part_va: u64,
        x_rot_va: u64,
        trellis_va: u64,
        svh_va: u64,
        out_features: usize,
        in_features: usize,
        chunk: usize,
        k_splits: usize,
        barrier_after: bool,
    ) -> Result<(), String> {
        let kname = if chunk <= 3 && self.has_kernel(0, "exl3_gemv_mul1_sk_k10_t3_f32") {
            "exl3_gemv_mul1_sk_k10_t3_f32"
        } else if chunk <= 6 && self.has_kernel(0, "exl3_gemv_mul1_sk_k10_t6_f32") {
            "exl3_gemv_mul1_sk_k10_t6_f32"
        } else {
            "exl3_gemv_mul1_sk_k10_t16_f32"
        };
        let args = Exl3GemvMul1SkArgs {
            out_part: out_part_va,
            trellis: trellis_va,
            x_rot: x_rot_va,
            svh: svh_va,
            out_features: out_features as i32,
            in_features: in_features as i32,
            n_tok_actual: chunk as i32,
            k_splits: k_splits as i32,
        };
        self.enqueue_typed(
            0,
            kname,
            [(out_features / 128) as u32, k_splits as u32, 1],
            &args,
            barrier_after,
        )
    }

    pub fn sk_reduce_f16(
        &mut self,
        out_va: u64,
        part_va: u64,
        n_tok: usize,
        out_features: usize,
        k_splits: usize,
        barrier_after: bool,
    ) -> Result<(), String> {
        let args = SkReduceF16Args {
            out: out_va,
            part: part_va,
            n_tok: n_tok as i32,
            out_features: out_features as i32,
            k_splits: k_splits as i32,
        };
        self.enqueue_typed(
            0,
            "sk_reduce_f16",
            [(out_features / 128) as u32, n_tok as u32, 1],
            &args,
            barrier_after,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_sk_had_k10_linear(
        &mut self,
        out_va: u64,
        x_va: u64,
        trellis_va: u64,
        suh_va: u64,
        svh_va: u64,
        out_features: usize,
        in_features: usize,
        chunk: usize,
        k_splits: usize,
    ) -> Result<(), String> {
        let kname = if chunk == 1 && self.has_kernel(0, "dsv41_exl3_sk_had_k10_t1_f32") {
            "dsv41_exl3_sk_had_k10_t1_f32"
        } else if chunk <= 3 && self.has_kernel(0, "dsv41_exl3_sk_had_k10_t3_f32") {
            "dsv41_exl3_sk_had_k10_t3_f32"
        } else if chunk <= 8 && self.has_kernel(0, "dsv41_exl3_sk_had_k10_t8_f32") {
            "dsv41_exl3_sk_had_k10_t8_f32"
        } else {
            "dsv41_exl3_sk_had_k10_t16_f32"
        };
        let args = Exl3SkHadArgs {
            out_part: self.sk_part_va,
            trellis: trellis_va,
            x_in: x_va,
            suh: suh_va,
            out_features: out_features as i32,
            in_features: in_features as i32,
            n_tok_actual: chunk as i32,
            k_splits: k_splits as i32,
        };
        self.enqueue_typed(
            0,
            kname,
            [(out_features / 128) as u32, k_splits as u32, 1],
            &args,
            true,
        )?;
        let rargs = SkReduceHadF16Args {
            out: out_va,
            part: self.sk_part_va,
            svh: svh_va,
            n_tok: chunk as i32,
            out_features: out_features as i32,
            k_splits: k_splits as i32,
        };
        self.enqueue_typed(
            0,
            "sk_reduce_had_f16",
            [(out_features / 128) as u32, chunk as u32, 1],
            &rargs,
            true,
        )
    }

    /// 1-launch fused `shared.w1 + shared.w3` inline-Hadamard Split-K + fused H_128*svh+SwiGLU -> `shared.w2`!
    #[allow(clippy::too_many_arguments)]
    pub fn shared_p1_fused_k10(
        &mut self,
        mid_out_va: u64,
        x_va: u64,
        w1_tr: u64,
        w1_suh: u64,
        w1_svh: u64,
        w3_tr: u64,
        w3_suh: u64,
        w3_svh: u64,
        inter_dim: usize,
        in_features: usize,
        n_tok: usize,
        limit: f32,
    ) -> Result<(), String> {
        if self.sk_part_va == 0 {
            return Err("shared_p1_fused_k10 requires sk_part_buf to be configured".to_string());
        }
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(16);
            let max_ks = (self.sk_part_bytes / (2 * chunk * inter_dim * 4)).min(4);
            let want_ks = std::env::var("DSV41_SHARED_KS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let ks = want_ks.min(max_ks).max(1);
            let x_c = x_va + (off as u64) * (in_features as u64) * 2;
            let mid_c = mid_out_va + (off as u64) * (inter_dim as u64) * 2;
            let kname = if chunk == 1 {
                "dsv41_shared_p1_sk_k10_t1_f32"
            } else if chunk <= 3 {
                "dsv41_shared_p1_sk_k10_t3_f32"
            } else if chunk <= 8 {
                "dsv41_shared_p1_sk_k10_t8_f32"
            } else {
                "dsv41_shared_p1_sk_k10_t16_f32"
            };
            let args = SharedP1SkArgs {
                out_part: self.sk_part_va,
                w1_trellis: w1_tr,
                w1_suh,
                w3_trellis: w3_tr,
                w3_suh,
                x_in: x_c,
                inter_dim: inter_dim as i32,
                in_features: in_features as i32,
                n_tok_actual: chunk as i32,
                k_splits: ks as i32,
            };
            self.enqueue_typed(
                0,
                kname,
                [(inter_dim / 128) as u32, 2, ks as u32],
                &args,
                true,
            )?;
            let rargs = SharedP1ReduceHadSwigluArgs {
                mid_out: mid_c,
                part: self.sk_part_va,
                w1_svh,
                w3_svh,
                n_tok: chunk as i32,
                inter_dim: inter_dim as i32,
                k_splits: ks as i32,
                limit,
            };
            self.enqueue_typed(
                0,
                "shared_p1_reduce_had_swiglu_f16",
                [(inter_dim / 128) as u32, chunk as u32, 1],
                &rargs,
                true,
            )?;
            off += chunk;
        }
        Ok(())
    }

    pub fn exl3_gemv_chunk(
        &mut self,
        out_va: u64,
        x_rot_va: u64,
        trellis_va: u64,
        svh_va: u64,
        k2: u8,
        out_features: usize,
        in_features: usize,
        chunk: usize,
        out_fp16: bool,
        barrier_after: bool,
    ) -> Result<(), String> {
        if barrier_after {
            let ks = self.exl3_sk_k10_splits(k2, out_features, in_features, chunk, out_fp16);
            if ks > 1 {
                let pva = self.sk_part_va;
                self.exl3_gemv_sk_k10_chunk(
                    pva,
                    x_rot_va,
                    trellis_va,
                    svh_va,
                    out_features,
                    in_features,
                    chunk,
                    ks,
                    true,
                )?;
                return self.sk_reduce_f16(out_va, pva, chunk, out_features, ks, true);
            }
        }
        let dt_tag = if out_fp16 { "f16" } else { "f32" };
        // Prefer register-only fdot2 for T=1..8 (dedicated t3 for 2-wave DSpark & t8 for 2-wave SAM!) and t16 WMMA for T>=9!
        let pref_t = match chunk {
            1 => [1, 3, 16, 5, 6, 8],
            2..=3 => [3, 5, 6, 8, 16, 1],
            4..=5 => [5, 6, 8, 16, 3, 1],
            6 => [6, 8, 16, 5, 3, 1],
            7..=8 => [8, 16, 6, 5, 3, 1],
            _ => [16, 8, 6, 5, 3, 1],
        };
        let mut chosen: Option<String> = None;
        for t in pref_t {
            let cand = format!("exl3_gemv_mul1_dyn_k{}_t{}_{}", k2, t, dt_tag);
            if self.has_kernel(0, &cand) {
                chosen = Some(cand);
                break;
            }
        }
        let gemv_kname = chosen.ok_or_else(|| {
            format!(
                "no EXL3 kernel for k2={} chunk={} out_fp16={}",
                k2, chunk, out_fp16
            )
        })?;
        let gemv_args = Exl3GemvMul1Args {
            out: out_va,
            trellis: trellis_va,
            x_rot: x_rot_va,
            svh: svh_va,
            out_features: out_features as i32,
            in_features: in_features as i32,
            n_tok_actual: chunk as i32,
        };
        self.enqueue_typed(
            0,
            &gemv_kname,
            [(out_features / 128) as u32, 1, 1],
            &gemv_args,
            barrier_after,
        )
    }

    /// Execute an EXL3 `mul1` linear layer (`y = x @ W^T`) on `AMD:0`, automatically selecting
    /// `t1` (fdot2) for `T=1` and `t16` (RDNA3 WMMA) for `T>=2`, chunking `n_tok > 16`.
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_linear(
        &mut self,
        out_va: u64,
        x_va: u64,
        x_rot_va: u64,
        trellis_va: u64,
        suh_va: u64,
        svh_va: u64,
        k2: u8,
        out_features: usize,
        in_features: usize,
        n_tok: usize,
        out_fp16: bool,
        in_fp16: bool,
    ) -> Result<(), String> {
        let in_elem = if in_fp16 { 2u64 } else { 4u64 };
        let out_elem = if out_fp16 { 2u64 } else { 4u64 };

        let use_sk_had = self.sk_part_va != 0
            && k2 == 10
            && out_fp16
            && in_fp16
            && out_features <= 5120
            && in_features >= 1024
            && self.has_kernel(0, "sk_reduce_had_f16")
            && self.has_kernel(0, "dsv41_exl3_sk_had_k10_t1_f32")
            && std::env::var("DSV41_SK_HAD").ok().as_deref() != Some("0");

        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(16);
            let x_chunk_va = x_va + (off as u64) * (in_features as u64) * in_elem;
            let out_chunk_va = out_va + (off as u64) * (out_features as u64) * out_elem;

            if use_sk_had {
                let want_ks = std::env::var("DSV41_SK_KS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(4);
                let max_ks = (self.sk_part_bytes / (chunk * out_features * 4)).min(4);
                let ks = want_ks.min(max_ks).max(1);
                if ks >= 2 {
                    self.exl3_sk_had_k10_linear(
                        out_chunk_va,
                        x_chunk_va,
                        trellis_va,
                        suh_va,
                        svh_va,
                        out_features,
                        in_features,
                        chunk,
                        ks,
                    )?;
                    off += chunk;
                    continue;
                }
            }

            self.exl3_had128(x_rot_va, x_chunk_va, suh_va, in_features, chunk, in_fp16, true)?;
            self.exl3_gemv_chunk(
                out_chunk_va,
                x_rot_va,
                trellis_va,
                svh_va,
                k2,
                out_features,
                in_features,
                chunk,
                out_fp16,
                true,
            )?;

            off += chunk;
        }
        Ok(())
    }

    pub fn gemv_f16(
        &mut self,
        out_va: u64,
        x_va: u64,
        w_va: u64,
        n_tok: usize,
        out_features: usize,
        in_features: usize,
        weight_fp32: bool,
    ) -> Result<(), String> {
        self.gemv_f16_ex(
            out_va,
            x_va,
            w_va,
            n_tok,
            out_features,
            in_features,
            weight_fp32,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f16_ex(
        &mut self,
        out_va: u64,
        x_va: u64,
        w_va: u64,
        n_tok: usize,
        out_features: usize,
        in_features: usize,
        weight_fp32: bool,
        barrier_after: bool,
    ) -> Result<(), String> {
        let kname = if weight_fp32 { "gemv_f16_wf32" } else { "gemv_f16_w16" };
        let args = GemvF16Args {
            out: out_va,
            x: x_va,
            w: w_va,
            n_tok: n_tok as i32,
            n: out_features as i32,
            k: in_features as i32,
        };
        self.enqueue_typed(
            0,
            kname,
            [
                div_ceil_u32(out_features as u32, 8),
                div_ceil_u32(n_tok as u32, 8),
                1,
            ],
            &args,
            barrier_after,
        )
    }

    pub fn hc_init(&mut self, h_out_va: u64, pre_mix_va: u64, x_in_va: u64, n_tok: usize, dim: usize) -> Result<(), String> {
        let args = HcInitArgs {
            h_out: h_out_va,
            pre_mix_out: pre_mix_va,
            x_in: x_in_va,
            n_tok: n_tok as i32,
            dim: dim as i32,
        };
        self.enqueue_typed(
            0,
            "hc_init_f16",
            [div_ceil_u32(dim as u32, 256), n_tok as u32, 1],
            &args,
            true,
        )
    }

    pub fn hc_mixes_proj(
        &mut self,
        mixes_out_va: u64,
        x_va: u64,
        hc_fn_va: u64,
        n_tok: usize,
        hc_dim: usize,
        mix_hc: usize,
        eps: f32,
    ) -> Result<(), String> {
        self.hc_mixes_proj_ex(mixes_out_va, x_va, hc_fn_va, n_tok, hc_dim, mix_hc, eps, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mixes_proj_ex(
        &mut self,
        mixes_out_va: u64,
        x_va: u64,
        hc_fn_va: u64,
        n_tok: usize,
        hc_dim: usize,
        mix_hc: usize,
        eps: f32,
        barrier_after: bool,
    ) -> Result<(), String> {
        let args = HcMixesProjArgs {
            mixes_out: mixes_out_va,
            x: x_va,
            hc_fn: hc_fn_va,
            n_tok: n_tok as i32,
            hc_dim: hc_dim as i32,
            mix_hc: mix_hc as i32,
            eps,
        };
        self.enqueue_typed(
            0,
            "hc_mixes_proj",
            [mix_hc as u32, div_ceil_u32(n_tok as u32, 8), 1],
            &args,
            barrier_after,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mixes_proj_sk_ex(
        &mut self,
        part_buf_va: u64,
        x_va: u64,
        hc_fn_va: u64,
        n_tok: usize,
        hc_dim: usize,
        mix_hc: usize,
        k_splits: usize,
        barrier_after: bool,
    ) -> Result<(), String> {
        let args = HcMixesProjSkArgs {
            part_buf: part_buf_va,
            x: x_va,
            hc_fn: hc_fn_va,
            n_tok: n_tok as i32,
            hc_dim: hc_dim as i32,
            mix_hc: mix_hc as i32,
            k_splits: k_splits as i32,
        };
        self.enqueue_typed(
            0,
            "hc_mixes_proj_sk",
            [mix_hc as u32, k_splits as u32, div_ceil_u32(n_tok as u32, 8)],
            &args,
            barrier_after,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_split_sinkhorn_sk_ex(
        &mut self,
        pre_out_va: u64,
        post_out_va: u64,
        comb_out_va: u64,
        part_buf_va: u64,
        hc_scale_va: u64,
        hc_base_va: u64,
        n_tok: usize,
        hc_dim: usize,
        k_splits: usize,
        rms_eps: f32,
        barrier_after: bool,
    ) -> Result<(), String> {
        let args = HcSplitSinkhornSkArgs {
            pre_out: pre_out_va,
            post_out: post_out_va,
            comb_out: comb_out_va,
            part_buf: part_buf_va,
            hc_scale: hc_scale_va,
            hc_base: hc_base_va,
            n_tok: n_tok as i32,
            hc_dim: hc_dim as i32,
            k_splits: k_splits as i32,
            rms_eps,
        };
        self.enqueue_typed(
            0,
            "hc_split_sinkhorn_sk",
            [div_ceil_u32(n_tok as u32, 32), 1, 1],
            &args,
            barrier_after,
        )
    }

    pub fn hc_split_sinkhorn(
        &mut self,
        pre_out_va: u64,
        post_out_va: u64,
        comb_out_va: u64,
        mixes_va: u64,
        hc_scale_va: u64,
        hc_base_va: u64,
        n_tok: usize,
    ) -> Result<(), String> {
        self.hc_split_sinkhorn_ex(
            pre_out_va,
            post_out_va,
            comb_out_va,
            mixes_va,
            hc_scale_va,
            hc_base_va,
            n_tok,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_split_sinkhorn_ex(
        &mut self,
        pre_out_va: u64,
        post_out_va: u64,
        comb_out_va: u64,
        mixes_va: u64,
        hc_scale_va: u64,
        hc_base_va: u64,
        n_tok: usize,
        barrier_after: bool,
    ) -> Result<(), String> {
        let args = HcSplitSinkhornArgs {
            pre_out: pre_out_va,
            post_out: post_out_va,
            comb_out: comb_out_va,
            mixes: mixes_va,
            hc_scale: hc_scale_va,
            hc_base: hc_base_va,
            n_tok: n_tok as i32,
        };
        self.enqueue_typed(
            0,
            "hc_split_sinkhorn_dyn",
            [div_ceil_u32(n_tok as u32, 32), 1, 1],
            &args,
            barrier_after,
        )
    }

    pub fn hc_pre(&mut self, out_va: u64, x_va: u64, pre_va: u64, n_tok: usize, dim: usize) -> Result<(), String> {
        self.hc_pre_ex(out_va, x_va, pre_va, n_tok, dim, true)
    }

    pub fn hc_pre_ex(
        &mut self,
        out_va: u64,
        x_va: u64,
        pre_va: u64,
        n_tok: usize,
        dim: usize,
        barrier_after: bool,
    ) -> Result<(), String> {
        let args = HcPreArgs {
            out: out_va,
            x: x_va,
            pre: pre_va,
            n_tok: n_tok as i32,
            dim: dim as i32,
        };
        self.enqueue_typed(
            0,
            "hc_pre_f16",
            [div_ceil_u32(dim as u32, 256), n_tok as u32, 1],
            &args,
            barrier_after,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_post(
        &mut self,
        out_va: u64,
        sub_out_va: u64,
        res_va: u64,
        post_va: u64,
        comb_va: u64,
        n_tok: usize,
        dim: usize,
    ) -> Result<(), String> {
        let args = HcPostArgs {
            out: out_va,
            sub_out: sub_out_va,
            res: res_va,
            post: post_va,
            comb: comb_va,
            n_tok: n_tok as i32,
            dim: dim as i32,
        };
        self.enqueue_typed(
            0,
            "hc_post_f16",
            [div_ceil_u32(dim as u32, 256), n_tok as u32, 1],
            &args,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_pre_rms_norm_ex(
        &mut self,
        out_va: u64,
        x_va: u64,
        pre_va: u64,
        weight_va: u64,
        n_tok: usize,
        dim: usize,
        eps: f32,
        barrier_after: bool,
    ) -> Result<(), String> {
        let args = HcPreRmsNormArgs {
            out: out_va,
            x: x_va,
            pre: pre_va,
            weight: weight_va,
            n_tok: n_tok as i32,
            dim: dim as i32,
            eps,
        };
        self.enqueue_typed(
            0,
            "hc_pre_rms_norm_f16",
            [n_tok as u32, 1, 1],
            &args,
            barrier_after,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_merge_hc_post(
        &mut self,
        out_va: u64,
        res_va: u64,
        se_out_va: u64,
        p0_va: u64,
        p1_va: u64,
        p2_va: u64,
        p3_va: u64,
        post_va: u64,
        comb_va: u64,
        n_tok: usize,
        dim: usize,
    ) -> Result<(), String> {
        let args = MoeMergeHcPostArgs {
            out: out_va,
            res: res_va,
            se_out: se_out_va,
            p0: p0_va,
            p1: p1_va,
            p2: p2_va,
            p3: p3_va,
            post: post_va,
            comb: comb_va,
            n_tok: n_tok as i32,
            dim: dim as i32,
        };
        self.enqueue_typed(
            0,
            "moe_merge_hc_post_f16",
            [div_ceil_u32(dim as u32, 256), n_tok as u32, 1],
            &args,
            true,
        )
    }

    pub fn hc_mean_tap(
        &mut self,
        tap_out_va: u64,
        h_va: u64,
        n_tok: usize,
        dim: usize,
        out_stride: usize,
        out_col_offset: usize,
    ) -> Result<(), String> {
        let args = HcMeanTapArgs {
            tap_out: tap_out_va,
            h: h_va,
            n_tok: n_tok as i32,
            dim: dim as i32,
            out_stride: out_stride as i32,
            out_col_offset: out_col_offset as i32,
        };
        self.enqueue_typed(
            0,
            "hc_mean_tap_f16",
            [div_ceil_u32(dim as u32, 256), n_tok as u32, 1],
            &args,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn engram_gate_add(
        &mut self,
        h_out_va: u64,
        h_va: u64,
        kv_va: u64,
        qw_va: u64,
        kw_va: u64,
        token_mask_va: u64,
        n_tok: usize,
        dim: usize,
        use_mask: bool,
        eps: f32,
    ) -> Result<(), String> {
        let args = EngramGateAddArgs {
            h_out: h_out_va,
            h: h_va,
            kv: kv_va,
            qw: qw_va,
            kw: kw_va,
            token_mask: token_mask_va,
            n_tok: n_tok as i32,
            dim: dim as i32,
            use_mask: i32::from(use_mask),
            eps,
        };
        self.enqueue_typed(0, "engram_gate_add_f16", [4, n_tok as u32, 1], &args, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_tail(
        &mut self,
        x_va: u64,
        cos_va: u64,
        sin_va: u64,
        pos_ids_va: u64,
        n_tok: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        inverse: bool,
    ) -> Result<(), String> {
        self.rope_tail_ex(x_va, cos_va, sin_va, pos_ids_va, n_tok, n_heads, head_dim, rope_dim, inverse, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_tail_ex(
        &mut self,
        x_va: u64,
        cos_va: u64,
        sin_va: u64,
        pos_ids_va: u64,
        n_tok: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        inverse: bool,
        barrier_after: bool,
    ) -> Result<(), String> {
        let args = RopeTailArgs {
            x: x_va,
            cos_tbl: cos_va,
            sin_tbl: sin_va,
            pos_ids: pos_ids_va,
            n_tok: n_tok as i32,
            n_heads: n_heads as i32,
            head_dim: head_dim as i32,
            rope_dim: rope_dim as i32,
            inverse: i32::from(inverse),
        };
        self.enqueue_typed(
            0,
            "rope_tail_f16",
            [n_heads as u32, n_tok as u32, 1],
            &args,
            barrier_after,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_ring_scatter(
        &mut self,
        window_kv_cache_va: u64,
        window_topk_idxs_va: u64,
        kv_va: u64,
        n_tok: usize,
        start_pos: usize,
        window_size: usize,
        head_dim: usize,
        win_k: usize,
        write_idxs: bool,
    ) -> Result<(), String> {
        let args = KvRingScatterArgs {
            window_kv_cache: window_kv_cache_va,
            window_topk_idxs: window_topk_idxs_va,
            kv: kv_va,
            n_tok: n_tok as i32,
            start_pos: start_pos as i32,
            window_size: window_size as i32,
            head_dim: head_dim as i32,
            win_k: win_k as i32,
            write_idxs: i32::from(write_idxs),
        };
        let gx = div_ceil_u32(head_dim as u32, 256).max(div_ceil_u32(win_k.max(1) as u32, 256));
        self.enqueue_typed(0, "kv_ring_scatter_f16", [gx, n_tok as u32, 1], &args, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compressor_r2_pool(
        &mut self,
        out_va: u64,
        kv_state_va: u64,
        score_state_va: u64,
        kv_in_va: u64,
        score_in_va: u64,
        norm_w_va: u64,
        n_tok: usize,
        start_pos: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), String> {
        let args = CompressorR2PoolArgs {
            out: out_va,
            kv_state: kv_state_va,
            score_state: score_state_va,
            kv_in: kv_in_va,
            score_in: score_in_va,
            norm_w: norm_w_va,
            n_tok: n_tok as i32,
            start_pos: start_pos as i32,
            head_dim: head_dim as i32,
            eps,
        };
        let gx = if start_pos == 0 {
            ((n_tok / 2) + (n_tok % 2)) as u32
        } else {
            1
        };
        self.enqueue_typed(0, "compressor_r2_pool_f16", [gx, 1, 1], &args, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_weights_scale(
        &mut self,
        weights_out_va: u64,
        x_va: u64,
        w_proj_va: u64,
        n_tok: usize,
        n_heads: usize,
        dim: usize,
        scale: f32,
    ) -> Result<(), String> {
        let args = IndexerWeightsScaleArgs {
            weights_out: weights_out_va,
            x: x_va,
            w_proj: w_proj_va,
            n_tok: n_tok as i32,
            n_heads: n_heads as i32,
            dim: dim as i32,
            scale,
        };
        self.enqueue_typed(
            0,
            "indexer_weights_scale_f16",
            [n_heads as u32, div_ceil_u32(n_tok as u32, 8), 1],
            &args,
            true,
        )
    }

    pub fn csa2_indexer_score(
        &mut self,
        scores_out_va: u64,
        q_va: u64,
        k_va: u64,
        w_va: u64,
        m: usize,
        n: usize,
    ) -> Result<(), String> {
        let args = Csa2IndexerScoreArgs {
            scores_out: scores_out_va,
            q: q_va,
            k: k_va,
            w: w_va,
            m: m as i32,
            n: n as i32,
        };
        let use_wmma = self.has_kernel(0, "csa2_indexer_score_wmma_f16")
            && std::env::var("DSV41_IDX_WMMA").ok().as_deref() != Some("0");
        if use_wmma {
            self.enqueue_typed(
                0,
                "csa2_indexer_score_wmma_f16",
                [div_ceil_u32(n as u32, 128), div_ceil_u32(m as u32, 4), 1],
                &args,
                true,
            )
        } else {
            self.enqueue_typed(
                0,
                "csa2_indexer_score_dyn_f16",
                [div_ceil_u32(n as u32, 32), m as u32, 1],
                &args,
                true,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_mask_candidate_topk(
        &mut self,
        out_idxs_va: u64,
        scores_va: u64,
        cand_mask_va: u64,
        m: usize,
        tc: usize,
        start_pos: i32,
        ratio: usize,
        index_topk: usize,
        offset: usize,
        mode: i32,
        cand_topk_blocks: usize,
        cand_block_size: usize,
    ) -> Result<(), String> {
        let args = IndexerMaskCandidateTopkArgs {
            out_idxs: out_idxs_va,
            scores: scores_va,
            cand_mask: cand_mask_va,
            m: m as i32,
            tc: tc as i32,
            start_pos,
            ratio: ratio as i32,
            index_topk: index_topk as i32,
            offset: offset as i32,
            mode,
            cand_topk_blocks: cand_topk_blocks as i32,
            cand_block_size: cand_block_size as i32,
        };
        self.enqueue_typed(
            0,
            "indexer_mask_candidate_topk",
            [m as u32, 1, 1],
            &args,
            true,
        )
    }

    /// Run CSA2 Sparse Attention (`H=64, D=512`), selecting fused `c1` or Split-K `split_c=4` + combine.
    #[allow(clippy::too_many_arguments)]
    pub fn csa2_sparse_attn(
        &mut self,
        o_out_va: u64,
        q_va: u64,
        kv_win_va: u64,
        kv_comp_va: u64,
        attn_sink_va: u64,
        topk_idxs_va: u64,
        part_o_va: u64,
        part_ml_va: u64,
        m: usize,
        win_n: usize,
        comp_n: usize,
        topk: usize,
        split_c: usize,
    ) -> Result<(), String> {
        let use_wmma = self.has_kernel(0, "csa2_sparse_attn_wmma_c1_f16")
            && std::env::var("DSV41_ATTN_WMMA").ok().as_deref() != Some("0");
        if split_c <= 1 || topk < 64 {
            let args = Csa2SparseAttnC1Args {
                o_out: o_out_va,
                q: q_va,
                kv_win: kv_win_va,
                kv_comp: kv_comp_va,
                attn_sink: attn_sink_va,
                topk_idxs: topk_idxs_va,
                m: m as i32,
                win_n: win_n as i32,
                comp_n: comp_n as i32,
                topk: topk as i32,
            };
            let (kname, h_blks) = if use_wmma {
                ("csa2_sparse_attn_wmma_c1_f16", 4u32)
            } else {
                ("csa2_sparse_attn_dyn_c1_f16", 8u32)
            };
            self.enqueue_typed(0, kname, [h_blks, 1, m as u32], &args, true)
        } else {
            let split_args = Csa2SparseAttnSplitArgs {
                part_o: part_o_va,
                part_ml: part_ml_va,
                q: q_va,
                kv_win: kv_win_va,
                kv_comp: kv_comp_va,
                topk_idxs: topk_idxs_va,
                m: m as i32,
                win_n: win_n as i32,
                comp_n: comp_n as i32,
                topk: topk as i32,
                split_c: split_c as i32,
            };
            let (kname, h_blks) = if use_wmma {
                ("csa2_sparse_attn_wmma_split_f16", 4u32)
            } else {
                ("csa2_sparse_attn_dyn_split_f16", 8u32)
            };
            self.enqueue_typed(
                0,
                kname,
                [h_blks, split_c as u32, m as u32],
                &split_args,
                true,
            )?;
            let comb_args = Csa2SparseAttnCombineArgs {
                o_out: o_out_va,
                part_o: part_o_va,
                part_ml: part_ml_va,
                attn_sink: attn_sink_va,
                m: m as i32,
                split_c: split_c as i32,
            };
            self.enqueue_typed(
                0,
                "csa2_sparse_attn_combine_dyn_f16",
                [64, m as u32, 1],
                &comb_args,
                true,
            )
        }
    }

    /// Run fast 2-stage MoE router (`moe_gate_gemv_scores` across all CUs + `moe_gate_topk`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_sqrtsoftplus(
        &mut self,
        top_idx_va: u64,
        top_w_va: u64,
        scores_scratch_va: u64,
        biased_scratch_va: u64,
        x_va: u64,
        gate_w_va: u64,
        bias_va: u64,
        n_tok: usize,
        n_experts: usize,
        dim: usize,
        top_k: usize,
        inv_gate_temp: f32,
        route_scale: f32,
    ) -> Result<(), String> {
        let s1 = MoeGateGemvScoresArgs {
            scores_out: scores_scratch_va,
            biased_out: biased_scratch_va,
            x: x_va,
            gate_w: gate_w_va,
            bias: bias_va,
            n_tok: n_tok as i32,
            n_experts: n_experts as i32,
            dim: dim as i32,
            inv_gate_temp,
        };
        self.enqueue_typed(
            0,
            "moe_gate_gemv_scores",
            [div_ceil_u32(n_experts as u32, 4), div_ceil_u32(n_tok as u32, 16), 1],
            &s1,
            true,
        )?;
        let s2 = MoeGateTopkArgs {
            top_idx: top_idx_va,
            top_w: top_w_va,
            scores: scores_scratch_va,
            biased: biased_scratch_va,
            n_tok: n_tok as i32,
            n_experts: n_experts as i32,
            top_k: top_k as i32,
            route_scale,
        };
        self.enqueue_typed(0, "moe_gate_topk", [n_tok as u32, 1, 1], &s2, true)
    }

    /// Run single-launch fused `moe_gate_sqrtsoftplus` (when no scores scratch is needed).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_sqrtsoftplus_fused(
        &mut self,
        top_idx_va: u64,
        top_w_va: u64,
        x_va: u64,
        gate_w_va: u64,
        bias_va: u64,
        n_tok: usize,
        n_experts: usize,
        dim: usize,
        top_k: usize,
        inv_gate_temp: f32,
        route_scale: f32,
    ) -> Result<(), String> {
        let args = MoeGateSqrtSoftplusArgs {
            top_idx: top_idx_va,
            top_w: top_w_va,
            x: x_va,
            gate_w: gate_w_va,
            bias: bias_va,
            n_tok: n_tok as i32,
            n_experts: n_experts as i32,
            dim: dim as i32,
            top_k: top_k as i32,
            inv_gate_temp,
            route_scale,
        };
        self.enqueue_typed(0, "moe_gate_sqrtsoftplus", [n_tok as u32, 1, 1], &args, true)
    }

    /// Run zero-copy `pack_dsv41.py` routed MoE (`p1 -> p2 -> reduce`) on `dev_idx` (`AMD:0` OR `AMD:1`!).
    #[allow(clippy::too_many_arguments)]
    pub fn packed_moe_run(
        &mut self,
        dev_idx: usize,
        out_va: u64,
        mid_va: u64,
        slot_out_va: u64,
        x_in_va: u64,
        blob_ptrs_va: u64,
        metas_va: u64,
        tok_idx_va: u64,
        slot_w_va: u64,
        n_tok: usize,
        top_k: usize,
        dim: usize,
        inter_dim: usize,
        non_temporal: bool,
    ) -> Result<(), String> {
        let n_slots = n_tok * top_k;
        let non_temporal = non_temporal
            && !(dev_idx == 1 && std::env::var("DSV41_IGPU_NT").ok().as_deref() == Some("0"));
        let k_p1 = if non_temporal {
            "dsv41_packed_moe_p1_nt"
        } else {
            "dsv41_packed_moe_p1"
        };
        let k_p2 = if non_temporal {
            "dsv41_packed_moe_p2_nt"
        } else {
            "dsv41_packed_moe_p2"
        };

        let a1 = PackedMoeP1Args {
            mid_out: mid_va,
            x_in: x_in_va,
            blob_ptrs: blob_ptrs_va,
            metas: metas_va,
            tok_idx: tok_idx_va,
            slot_w: slot_w_va,
        };
        self.enqueue_typed(
            dev_idx,
            k_p1,
            [(inter_dim / 128) as u32, n_slots as u32, 1],
            &a1,
            true,
        )?;

        let a2 = PackedMoeP2Args {
            slot_out: slot_out_va,
            mid_in: mid_va,
            blob_ptrs: blob_ptrs_va,
            metas: metas_va,
            tok_idx: tok_idx_va,
        };
        self.enqueue_typed(
            dev_idx,
            k_p2,
            [(dim / 128) as u32, n_slots as u32, 1],
            &a2,
            true,
        )?;

        let ar = PackedMoeReduceArgs {
            out: out_va,
            slot_out: slot_out_va,
            tok_idx: tok_idx_va,
            top_k: top_k as i32,
            dim: dim as i32,
        };
        self.enqueue_typed(
            dev_idx,
            "dsv41_packed_moe_reduce",
            [(dim / 128) as u32, n_tok as u32, 1],
            &ar,
            true,
        )
    }

    /// Run compact `cnt == 1` routed MoE (`p1 -> p2` over ONLY `n_active_slots` active experts -> `grp_reduce`)
    /// at peak `occ=16` (45 VGPRs, 1.5 KiB LDS, zero dummy `-1` WGs!).
    #[allow(clippy::too_many_arguments)]
    pub fn packed_moe_compact_c1_run(
        &mut self,
        dev_idx: usize,
        out_va: u64,
        mid_va: u64,
        slot_out_va: u64,
        x_in_va: u64,
        blob_ptrs_va: u64,
        metas_va: u64,
        slot_tok_idx_va: u64,
        slot_w_va: u64,
        tok_slot_map_va: u64,
        n_active_slots: usize,
        n_tok: usize,
        top_k: usize,
        dim: usize,
        inter_dim: usize,
        non_temporal: bool,
    ) -> Result<(), String> {
        let use_par = n_active_slots <= 48
            && self.has_kernel(dev_idx, "dsv41_packed_moe_p1_par")
            && self.has_kernel(dev_idx, "dsv41_packed_moe_p2_swiglu")
            && std::env::var("DSV41_MOE_PAR").ok().as_deref() != Some("0");
        if use_par {
            let a1 = PackedMoeP1Args {
                mid_out: mid_va,
                x_in: x_in_va,
                blob_ptrs: blob_ptrs_va,
                metas: metas_va,
                tok_idx: slot_tok_idx_va,
                slot_w: slot_w_va,
            };
            self.enqueue_typed(
                dev_idx,
                "dsv41_packed_moe_p1_par",
                [(inter_dim / 128) as u32, n_active_slots as u32, 2],
                &a1,
                true,
            )?;
            let a2 = PackedMoeP1Args {
                mid_out: slot_out_va,
                x_in: mid_va,
                blob_ptrs: blob_ptrs_va,
                metas: metas_va,
                tok_idx: slot_tok_idx_va,
                slot_w: slot_w_va,
            };
            self.enqueue_typed(
                dev_idx,
                "dsv41_packed_moe_p2_swiglu",
                [(dim / 128) as u32, n_active_slots as u32, 1],
                &a2,
                true,
            )?;
        } else {
            let non_temporal = non_temporal
                && !(dev_idx == 1 && std::env::var("DSV41_IGPU_NT").ok().as_deref() == Some("0"));
            let k_p1 = if non_temporal {
                "dsv41_packed_moe_p1_nt"
            } else {
                "dsv41_packed_moe_p1"
            };
            let k_p2 = if non_temporal {
                "dsv41_packed_moe_p2_nt"
            } else {
                "dsv41_packed_moe_p2"
            };

            let a1 = PackedMoeP1Args {
                mid_out: mid_va,
                x_in: x_in_va,
                blob_ptrs: blob_ptrs_va,
                metas: metas_va,
                tok_idx: slot_tok_idx_va,
                slot_w: slot_w_va,
            };
            self.enqueue_typed(
                dev_idx,
                k_p1,
                [(inter_dim / 128) as u32, n_active_slots as u32, 1],
                &a1,
                true,
            )?;

            let a2 = PackedMoeP2Args {
                slot_out: slot_out_va,
                mid_in: mid_va,
                blob_ptrs: blob_ptrs_va,
                metas: metas_va,
                tok_idx: slot_tok_idx_va,
            };
            self.enqueue_typed(
                dev_idx,
                k_p2,
                [(dim / 128) as u32, n_active_slots as u32, 1],
                &a2,
                true,
            )?;
        }

        let ar = PackedMoeGrpReduceArgs {
            out: out_va,
            slot_out: slot_out_va,
            tok_slot_map: tok_slot_map_va,
            top_k: top_k as i32,
            dim: dim as i32,
        };
        self.enqueue_typed(
            dev_idx,
            "dsv41_packed_moe_grp_reduce",
            [(dim / 128) as u32, n_tok as u32, 1],
            &ar,
            true,
        )
    }

    /// Run Lean Register-Only fdot2 Grouped Multi-Token MoE (`cnt <= 6`, ZERO WMMA, 6 KB / 3 KB LDS!)
    #[allow(clippy::too_many_arguments)]
    pub fn packed_moe_grp6_run(
        &mut self,
        dev_idx: usize,
        out_va: u64,
        mid_va: u64,
        slot_out_va: u64,
        x_in_va: u64,
        blob_ptrs_va: u64,
        metas_va: u64,
        grp_tok_off_va: u64,
        grp_tok_cnt_va: u64,
        slot_tok_idx_va: u64,
        slot_w_va: u64,
        tok_slot_map_va: u64,
        n_groups: usize,
        n_tok: usize,
        top_k: usize,
        dim: usize,
        inter_dim: usize,
        non_temporal: bool,
    ) -> Result<(), String> {
        let non_temporal = non_temporal
            && !(dev_idx == 1 && std::env::var("DSV41_IGPU_NT").ok().as_deref() == Some("0"));
        let k_p1 = if non_temporal {
            "dsv41_packed_moe_grp6_p1_nt"
        } else {
            "dsv41_packed_moe_grp6_p1"
        };
        let k_p2 = if non_temporal {
            "dsv41_packed_moe_grp6_p2_nt"
        } else {
            "dsv41_packed_moe_grp6_p2"
        };

        let a1 = PackedMoeGrpP1Args {
            mid_out: mid_va,
            x_in: x_in_va,
            blob_ptrs: blob_ptrs_va,
            metas: metas_va,
            grp_tok_off: grp_tok_off_va,
            grp_tok_cnt: grp_tok_cnt_va,
            slot_tok_idx: slot_tok_idx_va,
            slot_w: slot_w_va,
        };
        self.enqueue_typed(
            dev_idx,
            k_p1,
            [(inter_dim / 128) as u32, n_groups as u32, 1],
            &a1,
            true,
        )?;

        let a2 = PackedMoeGrpP2Args {
            slot_out: slot_out_va,
            mid_in: mid_va,
            blob_ptrs: blob_ptrs_va,
            metas: metas_va,
            grp_tok_off: grp_tok_off_va,
            grp_tok_cnt: grp_tok_cnt_va,
        };
        self.enqueue_typed(
            dev_idx,
            k_p2,
            [(dim / 128) as u32, n_groups as u32, 1],
            &a2,
            true,
        )?;

        let ar = PackedMoeGrpReduceArgs {
            out: out_va,
            slot_out: slot_out_va,
            tok_slot_map: tok_slot_map_va,
            top_k: top_k as i32,
            dim: dim as i32,
        };
        self.enqueue_typed(
            dev_idx,
            "dsv41_packed_moe_grp_reduce",
            [(dim / 128) as u32, n_tok as u32, 1],
            &ar,
            true,
        )
    }

    /// Run Grouped Multi-Token zero-copy `pack_dsv41.py` routed MoE (`grp_p1 -> grp_p2 -> grp_reduce`)
    /// on `dev_idx` (`AMD:0` OR `AMD:1`!), reading each unique expert's EXL3 weights ONCE across up to 16 tokens!
    #[allow(clippy::too_many_arguments)]
    pub fn packed_moe_grp_run(
        &mut self,
        dev_idx: usize,
        out_va: u64,
        mid_va: u64,
        slot_out_va: u64,
        x_in_va: u64,
        blob_ptrs_va: u64,
        metas_va: u64,
        grp_tok_off_va: u64,
        grp_tok_cnt_va: u64,
        slot_tok_idx_va: u64,
        slot_w_va: u64,
        tok_slot_map_va: u64,
        n_groups: usize,
        n_tok: usize,
        top_k: usize,
        dim: usize,
        inter_dim: usize,
        non_temporal: bool,
    ) -> Result<(), String> {
        let non_temporal = non_temporal
            && !(dev_idx == 1 && std::env::var("DSV41_IGPU_NT").ok().as_deref() == Some("0"));
        let k_p1 = if non_temporal {
            "dsv41_packed_moe_grp_p1_nt"
        } else {
            "dsv41_packed_moe_grp_p1"
        };
        let k_p2 = if non_temporal {
            "dsv41_packed_moe_grp_p2_nt"
        } else {
            "dsv41_packed_moe_grp_p2"
        };

        let a1 = PackedMoeGrpP1Args {
            mid_out: mid_va,
            x_in: x_in_va,
            blob_ptrs: blob_ptrs_va,
            metas: metas_va,
            grp_tok_off: grp_tok_off_va,
            grp_tok_cnt: grp_tok_cnt_va,
            slot_tok_idx: slot_tok_idx_va,
            slot_w: slot_w_va,
        };
        self.enqueue_typed(
            dev_idx,
            k_p1,
            [(inter_dim / 128) as u32, n_groups as u32, 1],
            &a1,
            true,
        )?;

        let a2 = PackedMoeGrpP2Args {
            slot_out: slot_out_va,
            mid_in: mid_va,
            blob_ptrs: blob_ptrs_va,
            metas: metas_va,
            grp_tok_off: grp_tok_off_va,
            grp_tok_cnt: grp_tok_cnt_va,
        };
        self.enqueue_typed(
            dev_idx,
            k_p2,
            [(dim / 128) as u32, n_groups as u32, 1],
            &a2,
            true,
        )?;

        let ar = PackedMoeGrpReduceArgs {
            out: out_va,
            slot_out: slot_out_va,
            tok_slot_map: tok_slot_map_va,
            top_k: top_k as i32,
            dim: dim as i32,
        };
        self.enqueue_typed(
            dev_idx,
            "dsv41_packed_moe_grp_reduce",
            [(dim / 128) as u32, n_tok as u32, 1],
            &ar,
            true,
        )
    }

    pub fn vec_add(
        &mut self,
        dev_idx: usize,
        kind: VecAddKind,
        out_va: u64,
        a_va: u64,
        b_va: u64,
        n: usize,
    ) -> Result<(), String> {
        self.vec_add_ex(dev_idx, kind, out_va, a_va, b_va, n, true)
    }

    pub fn vec_add_ex(
        &mut self,
        dev_idx: usize,
        kind: VecAddKind,
        out_va: u64,
        a_va: u64,
        b_va: u64,
        n: usize,
        barrier_after: bool,
    ) -> Result<(), String> {
        let args = VecAddArgs {
            out: out_va,
            a: a_va,
            b: b_va,
            n: n as i32,
        };
        self.enqueue_typed(
            dev_idx,
            kind.kernel_name(),
            [div_ceil_u32(n as u32, 256), 1, 1],
            &args,
            barrier_after,
        )
    }

    pub fn swiglu_clamp(
        &mut self,
        out_va: u64,
        gate_va: u64,
        up_va: u64,
        n: usize,
        limit: f32,
    ) -> Result<(), String> {
        let args = SwigluClampArgs {
            out: out_va,
            gate: gate_va,
            up: up_va,
            n: n as i32,
            limit,
        };
        self.enqueue_typed(
            0,
            "swiglu_clamp_f16",
            [div_ceil_u32(n as u32, 256), 1, 1],
            &args,
            true,
        )
    }

    pub fn transpose_tgd(&mut self, out_va: u64, inp_va: u64, a: usize, b: usize, d: usize) -> Result<(), String> {
        let args = TransposeTgdArgs {
            out: out_va,
            inp: inp_va,
            a: a as i32,
            b: b as i32,
            d: d as i32,
        };
        self.enqueue_typed(
            0,
            "transpose_tgd_f16",
            [div_ceil_u32(d as u32, 256), a as u32, b as u32],
            &args,
            true,
        )
    }

    pub fn concat_2d_i32(
        &mut self,
        out_va: u64,
        a_va: u64,
        b_va: u64,
        m: usize,
        wa: usize,
        wb: usize,
    ) -> Result<(), String> {
        let args = Concat2dI32Args {
            out: out_va,
            a: a_va,
            b: b_va,
            m: m as i32,
            wa: wa as i32,
            wb: wb as i32,
        };
        self.enqueue_typed(
            0,
            "concat_2d_i32",
            [div_ceil_u32((wa + wb) as u32, 256), m as u32, 1],
            &args,
            true,
        )
    }

    pub fn argmax(
        &mut self,
        out_id_va: u64,
        part_val_va: u64,
        part_idx_va: u64,
        logits_va: u64,
        n: usize,
    ) -> Result<(), String> {
        let n_parts = div_ceil_u32(n as u32, 256);
        let a1 = ArgmaxP1Args {
            part_val: part_val_va,
            part_idx: part_idx_va,
            logits: logits_va,
            n: n as i32,
        };
        self.enqueue_typed(0, "argmax_f32_p1", [n_parts, 1, 1], &a1, true)?;
        let a2 = ArgmaxReduceArgs {
            out_id: out_id_va,
            part_val: part_val_va,
            part_idx: part_idx_va,
            num_parts: n_parts as i32,
        };
        self.enqueue_typed(0, "argmax_reduce_f32", [1, 1, 1], &a2, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dspark_markov_step(
        &mut self,
        out_id_va: u64,
        out_logits_va: u64,
        part_val_va: u64,
        part_idx_va: u64,
        markov_w2_va: u64,
        markov_emb_va: u64,
        base_logits_va: u64,
        vocab_size: usize,
        rank: usize,
    ) -> Result<(), String> {
        let n_parts = div_ceil_u32(vocab_size as u32, 256);
        let a1 = DsparkMarkovGemvP1Args {
            out_logits: out_logits_va,
            part_val: part_val_va,
            part_idx: part_idx_va,
            markov_w2: markov_w2_va,
            markov_emb: markov_emb_va,
            base_logits: base_logits_va,
            vocab_size: vocab_size as i32,
            rank: rank as i32,
        };
        self.enqueue_typed(0, "dspark_markov_gemv_p1", [n_parts, 1, 1], &a1, true)?;
        let a2 = ArgmaxReduceArgs {
            out_id: out_id_va,
            part_val: part_val_va,
            part_idx: part_idx_va,
            num_parts: n_parts as i32,
        };
        self.enqueue_typed(0, "argmax_reduce_f32", [1, 1, 1], &a2, true)
    }

    pub fn dspark_conf_dot(
        &mut self,
        conf_out_va: u64,
        x_va: u64,
        markov_emb_va: u64,
        proj_va: u64,
        n_tok: usize,
        dim: usize,
        rank: usize,
    ) -> Result<(), String> {
        let args = DsparkConfDotArgs {
            conf_out: conf_out_va,
            x: x_va,
            markov_emb: markov_emb_va,
            proj: proj_va,
            n_tok: n_tok as i32,
            dim: dim as i32,
            rank: rank as i32,
        };
        self.enqueue_typed(0, "dspark_conf_dot", [n_tok as u32, 1, 1], &args, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_all_124_manifest_kernarg_abi_exact() {
        let candidates = [
            Path::new("/home/maan2003/src/neon/dsv41-aot"),
            Path::new("/tmp/dsv41_aot_test"),
        ];
        let dir = candidates
            .iter()
            .copied()
            .find(|p| p.join("manifest.json").is_file())
            .expect("expected generated dsv41-aot manifest.json to exist");

        let manifest = AotManifest::load(dir).expect("AotManifest::load failed");
        let n_checked = verify_manifest_kernarg_abi(&manifest)
            .expect("kernarg ABI validation failed");
        assert_eq!(n_checked, 169);

        // Also validate field offsets for critical multi-arg structs against manifest JSON
        let check_offsets = |kname: &str, expected: &[(&str, usize, usize)]| {
            let entry = manifest
                .find("gfx1102", kname)
                .unwrap_or_else(|| panic!("missing kernel '{}'", kname));
            assert_eq!(entry.kernarg_signature.len(), expected.len(), "arity mismatch for {}", kname);
            for (f, &(en, eo, es)) in entry.kernarg_signature.iter().zip(expected.iter()) {
                assert_eq!(f.name, en, "{} field name", kname);
                assert_eq!(f.offset, eo, "{}.{} offset", kname, en);
                assert_eq!(f.size, es, "{}.{} size", kname, en);
            }
        };

        check_offsets(
            "indexer_mask_candidate_topk",
            &[
                ("out_idxs", offset_of!(IndexerMaskCandidateTopkArgs, out_idxs), 8),
                ("scores", offset_of!(IndexerMaskCandidateTopkArgs, scores), 8),
                ("cand_mask", offset_of!(IndexerMaskCandidateTopkArgs, cand_mask), 8),
                ("M", offset_of!(IndexerMaskCandidateTopkArgs, m), 4),
                ("Tc", offset_of!(IndexerMaskCandidateTopkArgs, tc), 4),
                ("start_pos", offset_of!(IndexerMaskCandidateTopkArgs, start_pos), 4),
                ("ratio", offset_of!(IndexerMaskCandidateTopkArgs, ratio), 4),
                ("index_topk", offset_of!(IndexerMaskCandidateTopkArgs, index_topk), 4),
                ("offset", offset_of!(IndexerMaskCandidateTopkArgs, offset), 4),
                ("mode", offset_of!(IndexerMaskCandidateTopkArgs, mode), 4),
                ("cand_topk_blocks", offset_of!(IndexerMaskCandidateTopkArgs, cand_topk_blocks), 4),
                ("cand_block_size", offset_of!(IndexerMaskCandidateTopkArgs, cand_block_size), 4),
            ],
        );

        check_offsets(
            "dsv41_packed_moe_p1",
            &[
                ("mid_out", offset_of!(PackedMoeP1Args, mid_out), 8),
                ("x_in", offset_of!(PackedMoeP1Args, x_in), 8),
                ("blob_ptrs", offset_of!(PackedMoeP1Args, blob_ptrs), 8),
                ("metas", offset_of!(PackedMoeP1Args, metas), 8),
                ("tok_idx", offset_of!(PackedMoeP1Args, tok_idx), 8),
                ("slot_w", offset_of!(PackedMoeP1Args, slot_w), 8),
            ],
        );

        check_offsets(
            "dsv41_packed_moe_grp_p1",
            &[
                ("mid_out", offset_of!(PackedMoeGrpP1Args, mid_out), 8),
                ("x_in", offset_of!(PackedMoeGrpP1Args, x_in), 8),
                ("blob_ptrs", offset_of!(PackedMoeGrpP1Args, blob_ptrs), 8),
                ("metas", offset_of!(PackedMoeGrpP1Args, metas), 8),
                ("grp_tok_off", offset_of!(PackedMoeGrpP1Args, grp_tok_off), 8),
                ("grp_tok_cnt", offset_of!(PackedMoeGrpP1Args, grp_tok_cnt), 8),
                ("slot_tok_idx", offset_of!(PackedMoeGrpP1Args, slot_tok_idx), 8),
                ("slot_w", offset_of!(PackedMoeGrpP1Args, slot_w), 8),
            ],
        );

        check_offsets(
            "dsv41_packed_moe_grp_p2",
            &[
                ("slot_out", offset_of!(PackedMoeGrpP2Args, slot_out), 8),
                ("mid_in", offset_of!(PackedMoeGrpP2Args, mid_in), 8),
                ("blob_ptrs", offset_of!(PackedMoeGrpP2Args, blob_ptrs), 8),
                ("metas", offset_of!(PackedMoeGrpP2Args, metas), 8),
                ("grp_tok_off", offset_of!(PackedMoeGrpP2Args, grp_tok_off), 8),
                ("grp_tok_cnt", offset_of!(PackedMoeGrpP2Args, grp_tok_cnt), 8),
            ],
        );

        check_offsets(
            "dsv41_packed_moe_grp_reduce",
            &[
                ("out", offset_of!(PackedMoeGrpReduceArgs, out), 8),
                ("slot_out", offset_of!(PackedMoeGrpReduceArgs, slot_out), 8),
                ("tok_slot_map", offset_of!(PackedMoeGrpReduceArgs, tok_slot_map), 8),
                ("top_k", offset_of!(PackedMoeGrpReduceArgs, top_k), 4),
                ("dim", offset_of!(PackedMoeGrpReduceArgs, dim), 4),
            ],
        );

        check_offsets(
            "exl3_gemv_mul1_dyn_k8_t16_f32",
            &[
                ("out", offset_of!(Exl3GemvMul1Args, out), 8),
                ("trellis", offset_of!(Exl3GemvMul1Args, trellis), 8),
                ("x_rot", offset_of!(Exl3GemvMul1Args, x_rot), 8),
                ("svh", offset_of!(Exl3GemvMul1Args, svh), 8),
                ("out_features", offset_of!(Exl3GemvMul1Args, out_features), 4),
                ("in_features", offset_of!(Exl3GemvMul1Args, in_features), 4),
                ("n_tok_actual", offset_of!(Exl3GemvMul1Args, n_tok_actual), 4),
            ],
        );

        check_offsets(
            "dsv41_wo_a_grouped_k10_f16",
            &[
                ("out", offset_of!(WoAGroupedArgs, out), 8),
                ("inp", offset_of!(WoAGroupedArgs, inp), 8),
                ("trellis_ptrs", offset_of!(WoAGroupedArgs, trellis_ptrs), 8),
                ("suh_ptrs", offset_of!(WoAGroupedArgs, suh_ptrs), 8),
                ("svh_ptrs", offset_of!(WoAGroupedArgs, svh_ptrs), 8),
                ("n_tok_actual", offset_of!(WoAGroupedArgs, n_tok_actual), 4),
            ],
        );
    }
}
