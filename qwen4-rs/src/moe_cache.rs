//! Pure-Rust 40-Layer `ExclusiveMoECache` (VRAM XOR RAM, EMA + Adaptive Throttle + ReBAR Promote + SDMA6 Evict).
//!
//! Mirrors `~/src/qwen4-tg/exclusive_moe_cache.py` for zero-Python Qwen4-35B-A3B runtime:
//!   - Strict Exclusive Invariant: every `(layer, expert)` lives in EITHER `AMD:0` VRAM
//!     (`slot_map_vram[l, e] >= 0, slot_map_ram[l, e] == -1`) OR `AMD:1` RAM USERPTR
//!     (`slot_map_vram[l, e] == -1, slot_map_ram[l, e] >= 0`).
//!   - Coherent `route_log` burst-scan (`40 * 8` i32s = 1.28 KB per token), EMA hotness update,
//!     and rolling hit-rate `adaptive_throttle`:
//!       * `hr < 0.75` -> up to `max_promotes_per_step` every step @ base hysteresis
//!       * `0.75 <= hr < 0.85` -> at most 1 promote/step @ base hysteresis
//!       * `hr >= 0.85` -> at most 1 promote every 4 steps @ `max(base_hyst, 2.5)` hysteresis!
//!   - Pre-baked 3-projection (`gate`, `up`, `down`) `Sdma6Builder` VRAM->host eviction templates
//!     paired with `RebarSlotCopier` host->VRAM promotion.

#![allow(dead_code)]

use crate::kfd::Sdma6Builder;
use crate::weights::{GgmlType, GgufModel, RebarSlotCopier};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct ExclusiveCacheConfig {
    pub num_layers: usize,
    pub num_experts: usize,
    pub k_active: usize,
    pub vram_budget_mb: f64,
    pub max_promotes_per_step: usize,
    pub max_promotes_prefill: usize,
    pub update_interval: usize,
    pub ema_decay: f32,
    pub hysteresis: f32,
    pub adaptive_throttle: bool,
    pub rolling_alpha: f32,
    pub spare_ram_slots: usize,
}

impl Default for ExclusiveCacheConfig {
    fn default() -> Self {
        Self {
            num_layers: 40,
            num_experts: 256,
            k_active: 8,
            vram_budget_mb: 4300.0,
            max_promotes_per_step: 4,
            max_promotes_prefill: 256,
            update_interval: 1,
            ema_decay: 0.96,
            hysteresis: 1.15,
            adaptive_throttle: true,
            rolling_alpha: 0.125,
            spare_ram_slots: 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExpertProjSource {
    pub proj_name: &'static str,
    pub shard_path: PathBuf,
    pub base_offset: u64,
    pub expert_bytes: usize,
    pub ggml_type: GgmlType,
}

#[derive(Debug, Clone)]
pub struct LayerExpertSpec {
    pub layer_id: usize,
    pub projs: [ExpertProjSource; 3], // gate, up, down
    pub total_expert_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct PlannedSwap {
    pub layer: usize,
    pub promote_expert: usize,
    pub promote_from_ram_slot: usize,
    pub evict_layer: usize,
    pub evict_expert: usize,
    pub vram_slot: usize,
    pub spare_ram_slot: usize,
}

#[derive(Debug, Default, Clone)]
pub struct StepTelemetry {
    pub selections: usize,
    pub hits: usize,
    pub misses: usize,
    pub hit_rate: f64,
    pub rolling_hit_rate: f64,
    pub swaps_planned: usize,
    pub throttled_max_swaps: usize,
    pub effective_hysteresis: f32,
}

pub struct ExclusiveMoECache {
    pub cfg: ExclusiveCacheConfig,
    pub layers: Vec<LayerExpertSpec>,
    pub total_vram_slots: usize,
    pub total_ram_slots: usize,
    pub expert_bytes_per_slot: usize,

    /// Exclusive slot maps (flat `[layer * num_experts + expert]`), mirroring GPU coherent buffers.
    pub slot_map_vram: Vec<i32>,
    pub slot_map_ram: Vec<i32>,

    /// Reverse ownership tables: `vram_owner[slot] = Some((layer, expert))`.
    pub vram_owner: Vec<Option<(usize, usize)>>,
    pub ram_owner: Vec<Option<(usize, usize)>>,
    pub free_ram_slots: Vec<usize>,

    /// EMA hotness score & hit counter per `(layer, expert)`.
    pub scores: Vec<f32>,
    pub hits: Vec<u64>,

    pub step_counter: usize,
    pub rolling_hit_rate: Option<f32>,
}

impl ExclusiveMoECache {
    /// Discover all 40 trunk layers (`blk.0..blk.39`) MoE expert tensors from the real Qwen4 GGUF
    /// and compute exact per-expert byte sizes + optimal exclusive VRAM/RAM slot counts.
    pub fn from_gguf(gguf: &GgufModel, mut cfg: ExclusiveCacheConfig) -> Result<Self, String> {
        let mut layers = Vec::new();
        for il in 0..cfg.num_layers {
            let names = [
                ("gate", format!("blk.{}.ffn_gate_exps.weight", il)),
                ("up", format!("blk.{}.ffn_up_exps.weight", il)),
                ("down", format!("blk.{}.ffn_down_exps.weight", il)),
            ];
            let mut projs_vec = Vec::with_capacity(3);
            let mut total_eb = 0usize;
            for (pname, tname) in names {
                let t = gguf
                    .tensors
                    .get(&tname)
                    .ok_or_else(|| format!("GGUF missing MoE tensor '{}'", tname))?;
                let ne = t.shape[0] as usize;
                if il == 0 {
                    cfg.num_experts = ne;
                } else if ne != cfg.num_experts {
                    return Err(format!("expert count mismatch at layer {}: {} != {}", il, ne, cfg.num_experts));
                }
                let eb = (t.nbytes / (ne as u64)) as usize;
                total_eb += eb;
                projs_vec.push(ExpertProjSource {
                    proj_name: pname,
                    shard_path: t.shard_path.clone(),
                    base_offset: t.abs_file_offset,
                    expert_bytes: eb,
                    ggml_type: t.ggml_type,
                });
            }
            let projs: [ExpertProjSource; 3] = projs_vec.try_into().unwrap();
            layers.push(LayerExpertSpec {
                layer_id: il,
                projs,
                total_expert_bytes: total_eb,
            });
        }

        let eb = layers[0].total_expert_bytes;
        let total_experts = cfg.num_layers * cfg.num_experts;
        let budget_bytes = (cfg.vram_budget_mb * 1024.0 * 1024.0) as usize;
        let max_vram = total_experts.saturating_sub(1);
        let vram_slots = (budget_bytes / eb.max(1)).clamp(1, max_vram);
        Ok(Self::new_with_slots(cfg, layers, vram_slots, eb))
    }

    /// Create a synthetic/in-memory cache instance (useful for unit tests & standalone simulations).
    pub fn new_synthetic(cfg: ExclusiveCacheConfig, vram_slots: usize, expert_bytes: usize) -> Self {
        let layers = (0..cfg.num_layers)
            .map(|il| {
                let p = |name: &'static str| ExpertProjSource {
                    proj_name: name,
                    shard_path: PathBuf::new(),
                    base_offset: 0,
                    expert_bytes: expert_bytes / 3,
                    ggml_type: GgmlType(18),
                };
                LayerExpertSpec {
                    layer_id: il,
                    projs: [p("gate"), p("up"), p("down")],
                    total_expert_bytes: expert_bytes,
                }
            })
            .collect();
        Self::new_with_slots(cfg, layers, vram_slots, expert_bytes)
    }

    fn new_with_slots(
        cfg: ExclusiveCacheConfig,
        layers: Vec<LayerExpertSpec>,
        total_vram_slots: usize,
        expert_bytes_per_slot: usize,
    ) -> Self {
        let total_experts = cfg.num_layers * cfg.num_experts;
        let ram_data_slots = total_experts.saturating_sub(total_vram_slots);
        let total_ram_slots = ram_data_slots + cfg.spare_ram_slots;

        let mut slot_map_vram = vec![-1i32; total_experts];
        let mut slot_map_ram = vec![-1i32; total_experts];
        let mut vram_owner = vec![None; total_vram_slots];
        let mut ram_owner = vec![None; total_ram_slots];

        // Deterministic initial placement: distribute VRAM slots evenly across all layers
        let mut v_cur = 0usize;
        let mut r_cur = 0usize;
        let per_layer_vram = total_vram_slots / cfg.num_layers.max(1);
        let extra = total_vram_slots % cfg.num_layers.max(1);

        for l in 0..cfg.num_layers {
            let l_vram = per_layer_vram + usize::from(l < extra);
            for e in 0..cfg.num_experts {
                let flat = l * cfg.num_experts + e;
                if e < l_vram && v_cur < total_vram_slots {
                    slot_map_vram[flat] = v_cur as i32;
                    vram_owner[v_cur] = Some((l, e));
                    v_cur += 1;
                } else {
                    slot_map_ram[flat] = r_cur as i32;
                    ram_owner[r_cur] = Some((l, e));
                    r_cur += 1;
                }
            }
        }
        let free_ram_slots: Vec<usize> = (r_cur..total_ram_slots).collect();

        Self {
            cfg,
            layers,
            total_vram_slots,
            total_ram_slots,
            expert_bytes_per_slot,
            slot_map_vram,
            slot_map_ram,
            vram_owner,
            ram_owner,
            free_ram_slots,
            scores: vec![0.0f32; total_experts],
            hits: vec![0u64; total_experts],
            step_counter: 0,
            rolling_hit_rate: None,
        }
    }

    /// Assert the fundamental ExclusiveMoECache XOR invariant across all `num_layers * num_experts`.
    pub fn verify_xor_invariant(&self) -> Result<(), String> {
        let total = self.cfg.num_layers * self.cfg.num_experts;
        for flat in 0..total {
            let v = self.slot_map_vram[flat];
            let r = self.slot_map_ram[flat];
            if (v >= 0) == (r >= 0) {
                return Err(format!(
                    "XOR invariant violated at flat {}: vram_slot={}, ram_slot={}",
                    flat, v, r
                ));
            }
        }
        Ok(())
    }

    /// Exact port of `ExclusiveMoECache._adaptive_swap_budget` (`exclusive_moe_cache.py:1611-1630`).
    pub fn adaptive_swap_budget(
        &self,
        is_prefill: bool,
        force_swap: bool,
        step_counter: usize,
    ) -> (bool, usize, f32) {
        let base_hyst = self.cfg.hysteresis;
        if is_prefill {
            return (true, self.cfg.max_promotes_prefill, base_hyst);
        }
        let base_max = self.cfg.max_promotes_per_step;
        let interval = self.cfg.update_interval.max(1);
        let Some(hr) = self.rolling_hit_rate else {
            return (force_swap || step_counter % interval == 0, base_max, base_hyst);
        };
        if force_swap || !self.cfg.adaptive_throttle {
            return (force_swap || step_counter % interval == 0, base_max, base_hyst);
        }
        if hr < 0.75 {
            return (step_counter % interval == 0, base_max, base_hyst);
        }
        if hr < 0.85 {
            return (step_counter % interval == 0, base_max.min(1), base_hyst);
        }
        let warm_interval = interval.max(4);
        (step_counter % warm_interval == 0, base_max.min(1), base_hyst.max(2.5))
    }

    /// Burst-scan the GPU `route_log` (`num_layers * k_active` i32s), decay & update EMAs,
    /// update rolling hit rate, and select up to `max_swaps` optimal `(promote, evict)` swaps.
    pub fn scan_route_log(
        &mut self,
        route_log: &[i32],
        is_prefill: bool,
        force_swap: bool,
    ) -> (StepTelemetry, Vec<PlannedSwap>) {
        let nl = self.cfg.num_layers;
        let ne = self.cfg.num_experts;
        let k = self.cfg.k_active;
        self.step_counter += 1;

        // 1. Decay EMA scores
        let decay = self.cfg.ema_decay;
        for s in &mut self.scores {
            *s *= decay;
        }

        // 2. Scan route_log & collect misses
        let mut selections = 0usize;
        let mut hits = 0usize;
        let mut miss_candidates: Vec<(usize, usize)> = Vec::new();

        for l in 0..nl {
            let base_rl = l * k;
            if base_rl + k > route_log.len() {
                break;
            }
            for j in 0..k {
                let e_i32 = route_log[base_rl + j];
                if e_i32 < 0 || (e_i32 as usize) >= ne {
                    continue;
                }
                let e = e_i32 as usize;
                let flat = l * ne + e;
                self.scores[flat] += 1.0;
                self.hits[flat] += 1;
                selections += 1;
                if self.slot_map_vram[flat] >= 0 {
                    hits += 1;
                } else {
                    miss_candidates.push((l, e));
                }
            }
        }

        let misses = selections.saturating_sub(hits);
        let hr = if selections > 0 { hits as f64 / selections as f64 } else { 0.0 };
        if selections > 0 && !is_prefill {
            let alpha = self.cfg.rolling_alpha;
            self.rolling_hit_rate = Some(match self.rolling_hit_rate {
                None => hr as f32,
                Some(prev) => (1.0 - alpha) * prev + alpha * (hr as f32),
            });
        }

        let (should_swap, max_swaps, hyst) =
            self.adaptive_swap_budget(is_prefill, force_swap, self.step_counter);

        let mut swaps = Vec::new();
        if should_swap && max_swaps > 0 && !miss_candidates.is_empty() {
            // Dedup & sort miss candidates by descending EMA score
            miss_candidates.sort_unstable();
            miss_candidates.dedup();
            miss_candidates.sort_by(|&(l1, e1), &(l2, e2)| {
                let s1 = self.scores[l1 * ne + e1];
                let s2 = self.scores[l2 * ne + e2];
                s2.total_cmp(&s1)
            });

            // Pick lowest-EMA VRAM victims
            let mut vram_victims: Vec<(f32, usize, usize, usize)> = self
                .vram_owner
                .iter()
                .enumerate()
                .filter_map(|(vslot, owner)| {
                    owner.map(|(l, e)| (self.scores[l * ne + e], vslot, l, e))
                })
                .collect();
            vram_victims.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut vic_idx = 0usize;
            for (cand_l, cand_e) in miss_candidates {
                if swaps.len() >= max_swaps || vic_idx >= vram_victims.len() {
                    break;
                }
                let cand_score = self.scores[cand_l * ne + cand_e];
                let (vic_score, vslot, vic_l, vic_e) = vram_victims[vic_idx];
                if cand_score <= vic_score * hyst {
                    break;
                }
                let Some(spare_ram) = self.free_ram_slots.pop() else {
                    break;
                };
                let prom_ram_slot = self.slot_map_ram[cand_l * ne + cand_e] as usize;
                swaps.push(PlannedSwap {
                    layer: cand_l,
                    promote_expert: cand_e,
                    promote_from_ram_slot: prom_ram_slot,
                    evict_layer: vic_l,
                    evict_expert: vic_e,
                    vram_slot: vslot,
                    spare_ram_slot: spare_ram,
                });
                vic_idx += 1;
            }
        }

        let tel = StepTelemetry {
            selections,
            hits,
            misses,
            hit_rate: hr,
            rolling_hit_rate: self.rolling_hit_rate.unwrap_or(hr as f32) as f64,
            swaps_planned: swaps.len(),
            throttled_max_swaps: max_swaps,
            effective_hysteresis: hyst,
        };
        (tel, swaps)
    }

    /// Commit a completed swap atomically in the exclusive slot maps (preserving VRAM XOR RAM).
    pub fn commit_swap(&mut self, sw: PlannedSwap) -> Result<(), String> {
        let ne = self.cfg.num_experts;
        let prom_flat = sw.layer * ne + sw.promote_expert;
        let evict_flat = sw.evict_layer * ne + sw.evict_expert;

        // Evicted expert moves from VRAM slot -> spare RAM slot
        self.slot_map_vram[evict_flat] = -1;
        self.slot_map_ram[evict_flat] = sw.spare_ram_slot as i32;
        self.ram_owner[sw.spare_ram_slot] = Some((sw.evict_layer, sw.evict_expert));

        // Promoted expert moves from its old RAM slot -> VRAM slot
        self.slot_map_ram[prom_flat] = -1;
        self.slot_map_vram[prom_flat] = sw.vram_slot as i32;
        self.vram_owner[sw.vram_slot] = Some((sw.layer, sw.promote_expert));

        // Old RAM slot of promoted expert becomes a free spare RAM slot
        self.ram_owner[sw.promote_from_ram_slot] = None;
        self.free_ram_slots.push(sw.promote_from_ram_slot);
        Ok(())
    }

    /// Build a pre-baked 3-projection (`gate`, `up`, `down`) pipelined SDMA6 VRAM->staging eviction packet stream!
    pub fn build_evict_sdma6(
        vram_proj_vas: [u64; 3],
        staging_proj_vas: [u64; 3],
        proj_bytes: [usize; 3],
        signal_va: u64,
        signal_val: u32,
    ) -> Sdma6Builder {
        let mut sdma = Sdma6Builder::new();
        sdma.memory_barrier();
        for i in 0..3 {
            if proj_bytes[i] > 0 {
                sdma.copy_linear(staging_proj_vas[i], vram_proj_vas[i], proj_bytes[i]);
            }
        }
        sdma.signal(signal_va, signal_val);
        sdma
    }

    /// Execute the ReBAR host->VRAM promotion phase for all 3 projections of a swap.
    pub fn promote_via_rebar(
        copiers: &mut [RebarSlotCopier; 3],
        vram_slot: usize,
        proj_blobs: [&[u8]; 3],
    ) -> Result<(), String> {
        for i in 0..3 {
            copiers[i].promote_slot(vram_slot, proj_blobs[i])?;
        }
        Ok(())
    }
}
