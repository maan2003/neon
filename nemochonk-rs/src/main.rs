mod drafter;
mod elf;
mod engine;
mod json;
mod kfd;
mod manifest;
mod moe_cache;
mod nvme;
mod runner;
mod safetensors;
mod sam;
mod tree;

use crate::engine::{EngineLoadOptions, NemoChonkEngine};
use crate::moe_cache::{EvictionPolicy, MoeCacheConfig, ThreeTierMoeCache};
use crate::nvme::{AlignedBuffer, NvmeExpertStreamer, PAGE_SIZE};
use crate::safetensors::{f32_to_f16_rn, ParallelSafetensorsLoader, SafetensorLoadJob, SafetensorsStore};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn print_usage() {
    eprintln!(
        "nemochonk-rs — Zero-Python Rust /dev/kfd AOT + NVMe 3-tier MoE runtime for NemoChonk-Nano-95B-A7B\n\
         \n\
         Usage:\n\
           nemochonk-rs --self-test\n\
           nemochonk-rs --bundle <dir> --model-dir <dir> --experts-bin <path> [OPTIONS]\n\
         \n\
         Options:\n\
           --bundle <dir>            Exported NemoChonk AOT bundle directory (contains engine.json)\n\
           --model-dir <dir>         EXL3 safetensors model directory\n\
           --experts-bin <path>      Packed host experts.bin (K=3 or K=2)\n\
           --tier0-experts-bin <p>   Optional separate Tier-0 VRAM experts.bin (hybrid K=3 VRAM + K=2 Host)\n\
           --hot-profile <path>      Optional hot_profile.json for Tier-0 + Tier-1 O_DIRECT preload\n\
           --tree-size <T>           Tree/batch size to benchmark (default: 1)\n\
           --bench <N>               Number of benchmark forward steps (default: 10)\n\
           --warmup <W>              Warmup forward steps before timing (default: 2)\n\
           --prompt-tokens <csv>     Comma-separated initial token IDs (default: 1)\n\
           --tier0-cap <N>           Override Tier-0 VRAM expert slot capacity\n\
           --tier1-cap <N>           Override Tier-1 DDR5 expert slot capacity\n\
           --bounce-cap <N>          Override Tier-2 NVMe bounce slot capacity\n\
           --io-threads <N>          NVMe O_DIRECT pread worker threads (default: 16)\n\
           --prefer-uring            Prefer Linux io_uring backend over pread_pool\n\
           --greedy-argmax           Use argmax head graph instead of full FP32 logits\n\
           --no-batched-prefill      Disable B=256 batched prefill bundle (fallback to T=16/T=1)\n\
           --superbatch-max <N>      Max tokens per layer-outer super-batch prefill (default: 3072, 0=off)\n\
           --self-test               Run offline NVMe + Hybrid 3-tier cache + safetensors self-test"
    );
}

fn run_self_test() -> Result<(), String> {
    println!("[nemochonk-rs --self-test] Running offline verification (zero GPU required)...");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let work_dir = env::temp_dir().join(format!("nemochonk_selftest_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;

    let cleanup = || {
        let _ = fs::remove_dir_all(&work_dir);
    };

    let res = (|| -> Result<(), String> {
        // 1. Real libnemo_nvme.a round-trip + Hybrid K=3/K=2 ThreeTierMoeCache test
        let t0_sb = 4 * PAGE_SIZE; // 16 KiB
        let h_sb = 2 * PAGE_SIZE;  // 8 KiB
        let epl = 16usize;
        let t0_bin = work_dir.join("experts_k3.bin");
        let h_bin = work_dir.join("experts_k2.bin");
        {
            let mut f0 = File::create(&t0_bin).map_err(|e| e.to_string())?;
            let mut fh = File::create(&h_bin).map_err(|e| e.to_string())?;
            for s in 0..(2 * epl) {
                let mut p0 = vec![(s as u8).wrapping_mul(17).wrapping_add(3); t0_sb];
                p0[0..8].copy_from_slice(&(s as u64).to_le_bytes());
                f0.write_all(&p0).map_err(|e| e.to_string())?;
                let mut ph = vec![(s as u8).wrapping_mul(31).wrapping_add(5); h_sb];
                ph[0..8].copy_from_slice(&(s as u64).to_le_bytes());
                fh.write_all(&ph).map_err(|e| e.to_string())?;
            }
        }
        let t0_vram = AlignedBuffer::new(4 * t0_sb)?;
        let st_h = NvmeExpertStreamer::open(&h_bin, h_sb, 4, false)?;
        let st_0 = NvmeExpertStreamer::open(&t0_bin, t0_sb, 4, false)?;
        let mut cache = ThreeTierMoeCache::new(
            MoeCacheConfig {
                num_moe_layers: 2,
                experts_per_layer: epl,
                tier0_capacity: 4,
                tier1_capacity: 4,
                bounce_capacity: 8,
                host_slot_bytes: h_sb,
                tier0_slot_bytes: t0_sb,
                promote_min_hits: 2,
                heat_decay_interval: 1024,
                eviction_policy: EvictionPolicy::Lfu,
                auto_promote_tier1: true,
                host_layer_remap: None,
                tier0_layer_remap: None,
            },
            st_h,
            Some(st_0),
            t0_vram.as_ptr() as *mut u8,
            std::ptr::null_mut(),
        )?;
        let (lt0, lt1) = cache.preload_experts(&[(0, 0), (0, 1)], &[(0, 2), (0, 3)], 4)?;
        if (lt0, lt1) != (2, 2) {
            return Err(format!("unexpected preload counts: ({}, {})", lt0, lt1));
        }
        let mut t0_s = [-1i32; 4];
        let mut t1_s = [-1i32; 4];
        let mut t2_s = [-1i32; 4];
        let t_plan = Instant::now();
        let mut h = cache.plan_layer(0, &[0, 2, 4, 5], &mut t0_s, &mut t1_s, &mut t2_s)?;
        let plan_us = t_plan.elapsed().as_secs_f64() * 1e6;
        cache.wait_layer(&mut h)?;
        let prom = cache.finish_layer(&mut h)?;
        if h.n_t0_active != 1 || h.n_t1_active != 1 || h.n_t2_active != 2 || prom != 2 {
            return Err("unexpected 3-tier cache counts".to_string());
        }
        println!(
            "  [PASS] libnemo_nvme.a ({}) + Hybrid 3-tier cache (plan={:.2} us, promoted={})",
            cache.streamer.backend(),
            plan_us,
            prom
        );

        // 2. Safetensors loader + BF16->F32 & F16->F32 cast test
        let st_dir = work_dir.join("st_model");
        fs::create_dir_all(&st_dir).map_err(|e| e.to_string())?;
        let vals = [1.5f32, -2.0, 0.25, 4.0];
        let bf_b: Vec<u8> = vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let f16_b: Vec<u8> = vals
            .iter()
            .flat_map(|v| f32_to_f16_rn(*v).to_le_bytes())
            .collect();
        let hdr = format!(
            "{{\"w_bf\":{{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,{}]}},\"w_f16\":{{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[{},{}]}}}}",
            bf_b.len(),
            bf_b.len(),
            bf_b.len() + f16_b.len()
        );
        {
            let mut sf = File::create(st_dir.join("model.safetensors")).map_err(|e| e.to_string())?;
            sf.write_all(&(hdr.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            sf.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
            sf.write_all(&bf_b).map_err(|e| e.to_string())?;
            sf.write_all(&f16_b).map_err(|e| e.to_string())?;
        }
        let store = SafetensorsStore::open_dir(&st_dir)?;
        let loader = ParallelSafetensorsLoader::new(&store, 2)?;
        let mut out_bf = vec![0u8; 16];
        let mut out_f16 = vec![0u8; 16];
        let jobs = vec![
            SafetensorLoadJob {
                tensors: vec!["w_bf".to_string()],
                shard: None,
                byte_offset: 0,
                nbytes: 16,
                src_dtype: Some("BF16".to_string()),
                dst_dtype: Some("F32".to_string()),
                transform: "none".to_string(),
                dst_ptr: out_bf.as_mut_ptr(),
                dst_size: 16,
                is_vram_rebar: false,
            },
            SafetensorLoadJob {
                tensors: vec!["w_f16".to_string()],
                shard: None,
                byte_offset: 0,
                nbytes: 16,
                src_dtype: Some("F16".to_string()),
                dst_dtype: Some("F32".to_string()),
                transform: "none".to_string(),
                dst_ptr: out_f16.as_mut_ptr(),
                dst_size: 16,
                is_vram_rebar: false,
            },
        ];
        unsafe {
            loader.load_jobs(&store, &jobs)?;
        }
        for i in 0..4 {
            let a = f32::from_le_bytes(out_bf[i * 4..i * 4 + 4].try_into().unwrap());
            let b = f32::from_le_bytes(out_f16[i * 4..i * 4 + 4].try_into().unwrap());
            if a != vals[i] || b != vals[i] {
                return Err(format!("safetensors cast mismatch at {}: {} / {} != {}", i, a, b, vals[i]));
            }
        }
        println!("  [PASS] EXL3 safetensors parallel pread + BF16->F32 / F16->F32 casts");
        Ok(())
    })();

    cleanup();
    res?;
    println!("[nemochonk-rs --self-test] ALL CHECKS PASSED!");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() <= 1 || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return;
    }

    let mut self_test = false;
    let mut bundle_dir: Option<PathBuf> = None;
    let mut model_dir: Option<PathBuf> = None;
    let mut experts_bin: Option<PathBuf> = None;
    let mut tier0_experts_bin: Option<PathBuf> = None;
    let mut hot_profile: Option<PathBuf> = None;
    let mut save_hot_profile: Option<PathBuf> = None;
    let mut drafter_dir: Option<PathBuf> = None;
    let mut tree_size: usize = 1;
    let mut dyn_tree_sizes: Option<Vec<usize>> = None;
    let mut max_tokens: usize = 160;
    let mut use_sam = true;
    let mut sam_max_t: usize = 0;
    let mut alpha: f64 = 1.0;
    let mut tree_temp: f32 = 1.0;
    let mut runs: usize = 1;
    let mut promote_t0: usize = 0;
    let mut promote_min_hits: u32 = 1;
    let mut eviction_policy = EvictionPolicy::Lfu;
    let mut spec_max_reads: usize = 0;
    let mut spec_max_rank: usize = 4;
    let mut spec_depth: usize = 3;
    let mut spec_l2_rank: usize = 3;
    let mut spec_l3_rank: usize = 2;
    let mut defer_heat = false;
    let mut tau_turns_file: Option<PathBuf> = None;
    let mut tau_turn_lo: usize = 0;
    let mut tau_turn_hi: usize = usize::MAX;
    let mut prefill_ts: Vec<usize> = Vec::new();
    let mut bench_steps: usize = 10;
    let mut warmup_steps: usize = 2;
    let mut prompt_tokens: Vec<i32> = vec![1];
    let mut tier0_cap: Option<usize> = None;
    let mut tier1_cap: Option<usize> = None;
    let mut bounce_cap: Option<usize> = None;
    let mut io_threads: i32 = 16;
    let mut prefer_uring = false;
    let mut greedy_argmax = false;
    let mut no_batched_prefill = false;
    let mut superbatch_max: usize = 3072;
    let mut no_sparse = false;
    let mut use_pipeline = false;
    let mut use_exact_prefetch = false;
    let mut exact_min_t2: usize = 1;
    let mut slru_prob_admit = false;
    let mut cost_exp: f64 = 0.60;
    let mut prune_cold: f64 = 0.0;
    let mut prune_sam = false;
    let mut sam_min_mlen: usize = 4;
    let mut sam_t16_mlen: usize = 8;
    let mut sam_graft_mlen: usize = 0;
    let mut stdio_worker = false;

    let mut i = 1usize;
    while i < args.len() {
        let next_val = |idx: &mut usize, flag: &str| -> String {
            *idx += 1;
            if *idx >= args.len() {
                eprintln!("Missing value for {}", flag);
                std::process::exit(2);
            }
            args[*idx].clone()
        };
        match args[i].as_str() {
            "--self-test" => self_test = true,
            "--bundle" => bundle_dir = Some(PathBuf::from(next_val(&mut i, "--bundle"))),
            "--model-dir" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model-dir"))),
            "--experts-bin" => experts_bin = Some(PathBuf::from(next_val(&mut i, "--experts-bin"))),
            "--tier0-experts-bin" => tier0_experts_bin = Some(PathBuf::from(next_val(&mut i, "--tier0-experts-bin"))),
            "--hot-profile" => hot_profile = Some(PathBuf::from(next_val(&mut i, "--hot-profile"))),
            "--save-hot-profile" => save_hot_profile = Some(PathBuf::from(next_val(&mut i, "--save-hot-profile"))),
            "--drafter-dir" => drafter_dir = Some(PathBuf::from(next_val(&mut i, "--drafter-dir"))),
            "--tree-size" => tree_size = next_val(&mut i, "--tree-size").parse().unwrap_or(1),
            "--dynamic-tree-sizes" => {
                let csv = next_val(&mut i, "--dynamic-tree-sizes");
                dyn_tree_sizes = Some(
                    csv.split(',')
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| s.trim().parse::<usize>().unwrap_or(4))
                        .collect(),
                );
            }
            "--max-tokens" => max_tokens = next_val(&mut i, "--max-tokens").parse().unwrap_or(160),
            "--sam" => use_sam = true,
            "--no-sam" => use_sam = false,
            "--sam-max-t" => sam_max_t = next_val(&mut i, "--sam-max-t").parse().unwrap_or(0),
            "--alpha" => alpha = next_val(&mut i, "--alpha").parse().unwrap_or(1.0),
            "--tree-temp" => tree_temp = next_val(&mut i, "--tree-temp").parse().unwrap_or(1.0),
            "--runs" => runs = next_val(&mut i, "--runs").parse().unwrap_or(1),
            "--promote-t0" => promote_t0 = next_val(&mut i, "--promote-t0").parse().unwrap_or(128),
            "--promote-min-hits" => promote_min_hits = next_val(&mut i, "--promote-min-hits").parse().unwrap_or(1),
            "--spec-max-reads" => spec_max_reads = next_val(&mut i, "--spec-max-reads").parse().unwrap_or(0),
            "--spec-max-rank" => spec_max_rank = next_val(&mut i, "--spec-max-rank").parse().unwrap_or(4),
            "--spec-depth" => spec_depth = next_val(&mut i, "--spec-depth").parse().unwrap_or(3),
            "--spec-l2-rank" => spec_l2_rank = next_val(&mut i, "--spec-l2-rank").parse().unwrap_or(3),
            "--spec-l3-rank" => spec_l3_rank = next_val(&mut i, "--spec-l3-rank").parse().unwrap_or(2),
            "--defer-heat" => defer_heat = true,
            "--tau-turns-file" => tau_turns_file = Some(PathBuf::from(next_val(&mut i, "--tau-turns-file"))),
            "--tau-turns" => {
                let sp = next_val(&mut i, "--tau-turns");
                if let Some((a, b)) = sp.split_once('-') {
                    tau_turn_lo = a.trim().parse().unwrap_or(0);
                    tau_turn_hi = b.trim().parse().unwrap_or(usize::MAX);
                } else {
                    let v = sp.trim().parse().unwrap_or(0);
                    tau_turn_lo = v;
                    tau_turn_hi = v;
                }
            }
            "--prefill-t" => {
                let csv = next_val(&mut i, "--prefill-t");
                for p in csv.split(',').filter(|s| !s.trim().is_empty()) {
                    if let Ok(v) = p.trim().parse::<usize>() {
                        prefill_ts.push(v);
                    }
                }
            }
            "--eviction" => {
                let v = next_val(&mut i, "--eviction");
                eviction_policy = if v.eq_ignore_ascii_case("lru") { EvictionPolicy::Lru } else { EvictionPolicy::Lfu };
            }
            "--bench" => bench_steps = next_val(&mut i, "--bench").parse().unwrap_or(10),
            "--warmup" => warmup_steps = next_val(&mut i, "--warmup").parse().unwrap_or(2),
            "--prompt-tokens" => {
                let csv = next_val(&mut i, "--prompt-tokens");
                prompt_tokens = csv
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<i32>().unwrap_or(1))
                    .collect();
            }
            "--tier0-cap" => tier0_cap = Some(next_val(&mut i, "--tier0-cap").parse().unwrap_or(1500)),
            "--tier1-cap" => tier1_cap = Some(next_val(&mut i, "--tier1-cap").parse().unwrap_or(4800)),
            "--bounce-cap" => bounce_cap = Some(next_val(&mut i, "--bounce-cap").parse().unwrap_or(128)),
            "--io-threads" => io_threads = next_val(&mut i, "--io-threads").parse().unwrap_or(16),
            "--prefer-uring" => prefer_uring = true,
            "--greedy-argmax" => greedy_argmax = true,
            "--no-batched-prefill" => no_batched_prefill = true,
            "--superbatch-max" => superbatch_max = next_val(&mut i, "--superbatch-max").parse().unwrap_or(3072),
            "--no-sparse" => no_sparse = true,
            "--pipeline" => use_pipeline = true,
            "--exact-prefetch" => use_exact_prefetch = true,
            "--exact-min-t2" => exact_min_t2 = next_val(&mut i, "--exact-min-t2").parse().unwrap_or(1),
            "--slru-prob-admit" => slru_prob_admit = true,
            "--cost-exp" => cost_exp = next_val(&mut i, "--cost-exp").parse().unwrap_or(0.60),
            "--prune-cold" => prune_cold = next_val(&mut i, "--prune-cold").parse().unwrap_or(1.0),
            "--prune-sam" => prune_sam = true,
            "--sam-min-mlen" => sam_min_mlen = next_val(&mut i, "--sam-min-mlen").parse().unwrap_or(4),
            "--sam-t16-mlen" => sam_t16_mlen = next_val(&mut i, "--sam-t16-mlen").parse().unwrap_or(8),
            "--sam-graft-mlen" => sam_graft_mlen = next_val(&mut i, "--sam-graft-mlen").parse().unwrap_or(0),
            "--stdio-worker" => stdio_worker = true,
            other => {
                eprintln!("Unknown argument: {}", other);
                print_usage();
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if self_test {
        if let Err(e) = run_self_test() {
            eprintln!("[nemochonk-rs] SELF-TEST FAILED: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let (Some(bdir), Some(mdir), Some(ebin)) = (bundle_dir, model_dir, experts_bin) else {
        eprintln!("Error: --bundle, --model-dir, and --experts-bin are required (or pass --self-test)");
        print_usage();
        std::process::exit(2);
    };

    let tree_filter: Option<Vec<usize>> = if drafter_dir.is_some() {
        let raw_ts = dyn_tree_sizes.clone().unwrap_or_else(|| vec![tree_size.max(2)]);
        let mut ts: Vec<usize> = Vec::new();
        for &t in &raw_ts {
            if use_pipeline && t >= 3 {
                if !ts.contains(&(t - 1)) {
                    ts.push(t - 1);
                }
                if t != 5 && t != 7 && !ts.contains(&t) {
                    ts.push(t);
                }
            } else if !ts.contains(&t) {
                ts.push(t);
            }
        }
        if !ts.contains(&1) {
            ts.push(1);
        }
        for &pt in &prefill_ts {
            if !ts.contains(&pt) {
                ts.push(pt);
            }
        }
        if use_sam && sam_max_t >= 6 {
            for &st in &[6usize, 8usize, 16usize] {
                if st <= sam_max_t && !ts.contains(&st) {
                    ts.push(st);
                }
            }
        }
        ts.sort_unstable();
        ts.dedup();
        Some(ts)
    } else {
        Some(vec![tree_size])
    };

    let mut eng = match NemoChonkEngine::load(EngineLoadOptions {
        bundle_dir: bdir,
        model_dir: mdir,
        experts_bin: ebin,
        tier0_experts_bin,
        hot_profile,
        tier0_capacity: tier0_cap,
        tier1_capacity: tier1_cap,
        bounce_capacity: bounce_cap,
        n_io_threads: io_threads,
        prefer_uring,
        load_workers: 16,
        tree_sizes_filter: tree_filter,
        drafter_dir: drafter_dir.clone(),
        promote_min_hits,
        eviction_policy,
        spec_max_reads,
        spec_max_rank,
        spec_depth,
        spec_l2_rank,
        spec_l3_rank,
        defer_heat,
    }) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[nemochonk-rs] Engine load failed: {}", e);
            std::process::exit(1);
        }
    };
    if no_batched_prefill {
        eng.use_batched_prefill = false;
    }
    eng.superbatch_max_tokens = superbatch_max;
    eng.mid_turn_promote_t0 = if promote_t0 > 0 { (promote_t0 / 2).min(64) } else { 0 };
    if no_sparse {
        eng.disable_sparse = true;
    }
    if use_pipeline {
        eng.use_pipeline = true;
    }
    if use_exact_prefetch {
        eng.use_exact_prefetch = true;
    }
    eng.exact_min_t2 = exact_min_t2.max(1);
    eng.moe_cache.slru_prob_admit = slru_prob_admit;
    eng.cost_exp = cost_exp;
    eng.prune_cold_mult = prune_cold;
    eng.prune_sam = prune_sam;
    eng.sam_min_mlen = sam_min_mlen.max(2);
    eng.sam_t16_mlen = sam_t16_mlen.max(6);
    eng.sam_graft_mlen = sam_graft_mlen;

    if drafter_dir.is_some() {
        let cand_ts = dyn_tree_sizes.unwrap_or_else(|| vec![tree_size.max(2)]);
        if stdio_worker {
            let stdout = io::stdout();
            let mut out = io::BufWriter::new(stdout.lock());
            writeln!(out, "READY").unwrap();
            out.flush().unwrap();
            let stdin = io::stdin();
            let mut req_idx = 0usize;
            for line_res in stdin.lock().lines() {
                let line = match line_res {
                    Ok(l) => l,
                    Err(_) => break,
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let req = match crate::json::parse(trimmed) {
                    Ok(v) => v,
                    Err(e) => {
                        writeln!(out, "{{\"error\":{:?}}}", e).unwrap();
                        out.flush().unwrap();
                        continue;
                    }
                };
                let p_ids: Vec<i32> = match req.get("prompt_ids").and_then(|v| v.as_arr()) {
                    Ok(arr) => arr.iter().filter_map(|x| x.as_i64().ok().map(|v| v as i32)).collect(),
                    Err(e) => {
                        writeln!(out, "{{\"error\":{:?}}}", e).unwrap();
                        out.flush().unwrap();
                        continue;
                    }
                };
                let req_max_tok = req
                    .get_opt("max_tokens")
                    .and_then(|v| v.as_u64().ok())
                    .map(|v| v as usize)
                    .unwrap_or(max_tokens);
                let req_prom = req
                    .get_opt("promote_t0")
                    .and_then(|v| v.as_u64().ok())
                    .map(|v| v as usize)
                    .unwrap_or(promote_t0);
                if req_idx > 0 && req_prom > 0 {
                    let sw_n = if req_idx <= 2 { req_prom.max(192) } else { req_prom };
                    let _ = eng.moe_cache.promote_hot_to_tier0(sw_n, 1.2);
                }
                req_idx += 1;
                let res = eng.generate_spec_stream(
                    &p_ids,
                    req_max_tok,
                    &cand_ts,
                    use_sam,
                    tree_temp,
                    alpha,
                    2,
                    true,
                    &mut |tok| {
                        let _ = writeln!(out, "{{\"t\":{}}}", tok);
                        let _ = out.flush();
                    },
                );
                match res {
                    Ok((_gen_toks, st)) => {
                        let mean_acc = if st.verify_steps > 0 {
                            (st.generated_tokens.saturating_sub(1)) as f64 / st.verify_steps as f64
                        } else {
                            0.0
                        };
                        let cs = eng.moe_cache.snapshot_stats();
                        let tot_e = (cs.tier0_hits + cs.tier1_hits + cs.tier2_misses).max(1) as f64;
                        let rv = 100.0 * (cs.tier0_hits + cs.tier1_hits) as f64 / tot_e;
                        let t0 = 100.0 * cs.tier0_hits as f64 / tot_e;
                        let _ = writeln!(
                            out,
                            "{{\"done\":true,\"gen\":{},\"steps\":{},\"sam\":{},\"acc\":{:.4},\"prefill_s\":{:.6},\"decode_s\":{:.6},\"new_pp\":{},\"cached\":{},\"rv\":{:.2},\"t0\":{:.2}}}",
                            st.generated_tokens, st.verify_steps, st.sam_steps, mean_acc,
                            st.prefill_s, st.decode_s, st.new_pp_toks, st.cached_toks, rv, t0
                        );
                        let _ = out.flush();
                    }
                    Err(e) => {
                        let _ = writeln!(out, "{{\"error\":{:?}}}", e);
                        let _ = out.flush();
                    }
                }
            }
            return;
        }
        if let Some(ref tau_path) = tau_turns_file {
            let txt = fs::read_to_string(tau_path).unwrap_or_else(|e| {
                eprintln!("[nemochonk-rs] Failed to read {:?}: {}", tau_path, e);
                std::process::exit(1);
            });
            let mut turns: Vec<(usize, Vec<i32>)> = Vec::new();
            for line in txt.lines() {
                let s = line.trim();
                if s.is_empty() {
                    continue;
                }
                if let Some((t_s, csv)) = s.split_once('\t') {
                    let tidx: usize = t_s.trim().parse().unwrap_or(turns.len());
                    if tidx < tau_turn_lo || tidx > tau_turn_hi {
                        continue;
                    }
                    let ids: Vec<i32> = csv
                        .split(',')
                        .filter(|x| !x.trim().is_empty())
                        .map(|x| x.trim().parse::<i32>().unwrap_or(1))
                        .collect();
                    turns.push((tidx, ids));
                }
            }
            let pp_mode = match eng.prefill_batch_size() {
                Some(b) if eng.superbatch_max_tokens > b => {
                    format!("B{}/sb{}", b, eng.superbatch_max_tokens)
                }
                Some(b) => format!("B{}", b),
                None => "T-fallback".to_string(),
            };
            println!(
                "\n[nemochonk-rs TAU REPLAY] turns={} ({}..={}) | max_tok={} | dyn_T={:?} pp={} temp={:.2} defer_heat={} promote_t0={}",
                turns.len(), tau_turn_lo, tau_turn_hi.min(turns.last().map(|x| x.0).unwrap_or(0)),
                max_tokens, cand_ts, pp_mode, tree_temp, defer_heat, promote_t0
            );
            let mut tot_prompt = 0usize;
            let mut tot_cached = 0usize;
            let mut tot_new_pp = 0usize;
            let mut tot_gen = 0usize;
            let mut tot_steps = 0usize;
            let mut tot_pp_s = 0.0f64;
            let mut tot_dec_s = 0.0f64;
            let mut tot_prom_s = 0.0f64;
            let mut tg_list: Vec<f64> = Vec::new();
            let mut wall_tg_list: Vec<f64> = Vec::new();
            let mut acc_list: Vec<f64> = Vec::new();
            let mut rv_list: Vec<f64> = Vec::new();
            let mut t0_list: Vec<f64> = Vec::new();

            for (idx_i, (tidx, ids)) in turns.iter().enumerate() {
                let mut prom_sw = 0usize;
                let mut prom_ms = 0.0f64;
                if idx_i > 0 && promote_t0 > 0 {
                    let tp = Instant::now();
                    prom_sw = eng.moe_cache.promote_hot_to_tier0(promote_t0, 1.2);
                    prom_ms = tp.elapsed().as_secs_f64() * 1000.0;
                    tot_prom_s += prom_ms / 1000.0;
                }
                match eng.generate_spec_ex(ids, max_tokens, &cand_ts, use_sam, tree_temp, alpha, 2, true) {
                    Ok((gen_toks, st)) => {
                        if std::env::var("NEMO_TOK_HASH").is_ok() {
                            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                            for &t in &gen_toks {
                                h ^= (t as u32) as u64;
                                h = h.wrapping_mul(0x0000_0100_0000_01b3);
                            }
                            println!("    [tok_check turn {:02}] len={} hash={:016x} first8={:?} last4={:?}",
                                tidx, gen_toks.len(), h,
                                &gen_toks[..gen_toks.len().min(8)],
                                &gen_toks[gen_toks.len().saturating_sub(4)..]);
                        }
                        let steady_tps = if st.steady_s > 0.0 {
                            st.steady_tokens as f64 / st.steady_s
                        } else {
                            0.0
                        };
                        let wall_tps = if st.decode_s > 0.0 {
                            st.generated_tokens.saturating_sub(1) as f64 / st.decode_s
                        } else {
                            0.0
                        };
                        let pp_tps = if st.prefill_s > 0.0 {
                            st.new_pp_toks as f64 / st.prefill_s
                        } else {
                            0.0
                        };
                        let mean_acc = if st.verify_steps > 0 {
                            (st.generated_tokens.saturating_sub(1)) as f64 / st.verify_steps as f64
                        } else {
                            0.0
                        };
                        let n_st = st.steady_steps.max(1) as f64;
                        let ph = &st.steady_timing;
                        let gpu_ms = (ph.embed_ms + ph.nonmoe_ms + ph.moe_prep_ms + ph.moe_plan_ms
                            + ph.moe_mix_a0_ms + ph.moe_t2_a1_ms + ph.moe_epi_ms + ph.head_ms) / n_st;
                        let nvme_ms = ph.nvme_wait_ms / n_st;
                        let draft_calls = st.verify_steps.saturating_sub(st.sam_steps).max(1) as f64;
                        let draft_ms = st.draft_ms / draft_calls;
                        let cs = eng.moe_cache.snapshot_stats();
                        let tot_e = (cs.tier0_hits + cs.tier1_hits + cs.tier2_misses).max(1) as f64;
                        let rv = 100.0 * (cs.tier0_hits + cs.tier1_hits) as f64 / tot_e;
                        let t0 = 100.0 * cs.tier0_hits as f64 / tot_e;
                        println!(
                            "[turn {:02}] prompt={:5} cached={:5} new_pp={:4} ttft={:6.0}ms pp={:5.1}t/s | gen={:3} steady_tg={:5.2}t/s wall_tg={:5.2}t/s | acc={:.2} sam={} | RV={:.1}% (T0={:.1}%) spec={}/{} prom={}({:.0}ms) | gpu={:.1}ms nvme={:.1}ms draft={:.1}ms | sizes={:?}",
                            tidx, ids.len(), st.cached_toks, st.new_pp_toks,
                            st.prefill_s * 1000.0, pp_tps,
                            st.generated_tokens, steady_tps, wall_tps,
                            mean_acc, st.sam_steps, rv, t0,
                            cs.spec_hits, cs.spec_submitted, prom_sw, prom_ms,
                            gpu_ms, nvme_ms, draft_ms, st.tree_size_counts,
                        );
                        if std::env::var("NEMO_PROF_GPU").is_ok() || gpu_ms > 32.0 {
                            println!(
                                "    [gpu breakdown] emb={:.2} nonmoe={:.1} prep={:.1} plan={:.2} a0={:.1} t2_a1={:.1} epi={:.1} head={:.1} nvme={:.1} tot={:.1}",
                                ph.embed_ms / n_st, ph.nonmoe_ms / n_st, ph.moe_prep_ms / n_st, ph.moe_plan_ms / n_st,
                                ph.moe_mix_a0_ms / n_st, ph.moe_t2_a1_ms / n_st, ph.moe_epi_ms / n_st, ph.head_ms / n_st,
                                ph.nvme_wait_ms / n_st, ph.total_ms / n_st,
                            );
                        }
                        tot_prompt += ids.len();
                        tot_cached += st.cached_toks;
                        tot_new_pp += st.new_pp_toks;
                        tot_gen += st.generated_tokens;
                        tot_steps += st.verify_steps;
                        tot_pp_s += st.prefill_s;
                        tot_dec_s += st.decode_s;
                        if st.generated_tokens > 4 {
                            tg_list.push(steady_tps);
                            wall_tg_list.push(wall_tps);
                            acc_list.push(mean_acc);
                            rv_list.push(rv);
                            t0_list.push(t0);
                        }
                    }
                    Err(e) => {
                        eprintln!("[nemochonk-rs] Tau turn {} failed: {}", tidx, e);
                        std::process::exit(1);
                    }
                }
            }
            let median = |v: &mut Vec<f64>| -> f64 {
                if v.is_empty() { return 0.0; }
                v.sort_by(|a, b| a.total_cmp(b));
                let m = v.len() / 2;
                if v.len() % 2 == 1 { v[m] } else { 0.5 * (v[m - 1] + v[m]) }
            };
            let agg_wall_tg = if tot_dec_s > 0.0 { tot_gen as f64 / tot_dec_s } else { 0.0 };
            let agg_acc = if tot_steps > 0 { (tot_gen.saturating_sub(turns.len())) as f64 / tot_steps as f64 } else { 0.0 };
            let agg_pp = if tot_pp_s > 0.0 { tot_new_pp as f64 / tot_pp_s } else { 0.0 };
            println!(
                "\n[TAU SUMMARY] turns={} | prompt={} cached={} new_pp={} ({:.1} pp t/s) | gen={} tok in {:.2}s decode -> agg_wall_tg={:.2} t/s | agg_acc={:.2} | med_steady_tg={:.2} t/s | med_wall_tg={:.2} t/s | med_acc={:.2} | med_RV={:.1}% (T0={:.1}%) | prom={:.2}s | total_wall={:.2}s",
                turns.len(), tot_prompt, tot_cached, tot_new_pp, agg_pp,
                tot_gen, tot_dec_s, agg_wall_tg, agg_acc,
                median(&mut tg_list), median(&mut wall_tg_list),
                median(&mut acc_list), median(&mut rv_list), median(&mut t0_list),
                tot_prom_s, tot_pp_s + tot_dec_s + tot_prom_s,
            );
            if let Some(ref spath) = save_hot_profile {
                match eng.moe_cache.save_hot_profile(spath) {
                    Ok(n) => eprintln!("[nemochonk-rs] Saved {} hot experts to {:?}", n, spath),
                    Err(e) => eprintln!("[nemochonk-rs] Failed to save hot profile: {}", e),
                }
            }
            return;
        }
        for run_i in 0..runs.max(1) {
            if run_i > 0 && promote_t0 > 0 {
                let tp = Instant::now();
                let sw = eng.moe_cache.promote_hot_to_tier0(promote_t0, 1.2);
                eprintln!(
                    "[nemochonk-rs] promote_hot_to_tier0 swapped={} in {:.1} ms",
                    sw,
                    tp.elapsed().as_secs_f64() * 1000.0
                );
            }
            match eng.generate_spec(&prompt_tokens, max_tokens, &cand_ts, use_sam, tree_temp, alpha, 2) {
                Ok((gen_toks, st)) => {
                    let steady_tps = if st.steady_s > 0.0 {
                        st.steady_tokens as f64 / st.steady_s
                    } else {
                        0.0
                    };
                    let mean_acc = if st.verify_steps > 0 {
                        (st.generated_tokens.saturating_sub(1)) as f64 / st.verify_steps as f64
                    } else {
                        0.0
                    };
                    let n_st = st.steady_steps.max(1) as f64;
                    let ph = &st.steady_timing;
                    let gpu_ms = (ph.embed_ms + ph.nonmoe_ms + ph.moe_prep_ms + ph.moe_plan_ms
                        + ph.moe_mix_a0_ms + ph.moe_t2_a1_ms + ph.moe_epi_ms + ph.head_ms) / n_st;
                    let nvme_ms = ph.nvme_wait_ms / n_st;
                    let draft_calls = st.verify_steps.saturating_sub(st.sam_steps).max(1) as f64;
                    let draft_ms = st.draft_ms / draft_calls;
                    let commit_ms = st.commit_ms / st.verify_steps.max(1) as f64;
                    let cs = eng.moe_cache.snapshot_stats();
                    let tot_e = (cs.tier0_hits + cs.tier1_hits + cs.tier2_misses).max(1) as f64;
                    let rv = 100.0 * (cs.tier0_hits + cs.tier1_hits) as f64 / tot_e;
                    let t0 = 100.0 * cs.tier0_hits as f64 / tot_e;
                    println!(
                        "\n[nemochonk-rs SPEC run={}] steady={:.2} tok/s | total={} tok (prefill={:.2}s, decode={:.2}s) | acc={:.2} | steps={} (sam={}) | RV={:.1}% (T0={:.1}%) spec={}/{} | gpu={:.1}ms nvme={:.1}ms draft={:.1}ms commit={:.1}ms | sizes={:?}",
                        run_i, steady_tps, st.generated_tokens, st.prefill_s, st.decode_s,
                        mean_acc, st.verify_steps, st.sam_steps, rv, t0,
                        cs.spec_hits, cs.spec_submitted,
                        gpu_ms, nvme_ms, draft_ms, commit_ms, st.tree_size_counts,
                    );
                    println!(
                        "  Phases (ms/step): embed={:.2} nonmoe={:.2} prep={:.2} plan={:.3} mix_a0={:.2} nvme_wait={:.2} t2_a1={:.2} epi={:.2} head={:.2}",
                        ph.embed_ms / n_st, ph.nonmoe_ms / n_st, ph.moe_prep_ms / n_st, ph.moe_plan_ms / n_st,
                        ph.moe_mix_a0_ms / n_st, nvme_ms, ph.moe_t2_a1_ms / n_st, ph.moe_epi_ms / n_st, ph.head_ms / n_st,
                    );
                    println!("  Generated token IDs: {:?}", gen_toks);
                }
                Err(e) => {
                    eprintln!("[nemochonk-rs] generate_spec failed: {}", e);
                    std::process::exit(1);
                }
            }
        }
        if let Some(ref spath) = save_hot_profile {
            match eng.moe_cache.save_hot_profile(spath) {
                Ok(n) => eprintln!("[nemochonk-rs] Saved {} hot experts to {:?}", n, spath),
                Err(e) => eprintln!("[nemochonk-rs] Failed to save hot profile: {}", e),
            }
        }
        return;
    }

    let mut cur_toks = vec![1i32; tree_size];
    let tree_parent: Option<Vec<i32>> = if tree_size > 1 {
        Some((0..tree_size as i32).map(|k| k - 1).collect())
    } else {
        None
    };

    // Prefill full prompt_tokens when T=1 (or chunks of tree_size)
    let mut last_tok = *prompt_tokens.last().unwrap_or(&1);
    if prompt_tokens.len() > 1 {
        let mut pos = 0usize;
        while pos + tree_size <= prompt_tokens.len() {
            let chunk = &prompt_tokens[pos..pos + tree_size];
            match eng.forward_step(chunk, tree_parent.as_deref(), None, false, greedy_argmax, true) {
                Ok(out) => {
                    if let Some(&l) = out.argmax_tokens.last() {
                        last_tok = l;
                    }
                }
                Err(e) => {
                    eprintln!("[nemochonk-rs] Prefill failed at pos {}: {}", pos, e);
                    std::process::exit(1);
                }
            }
            pos += tree_size;
        }
        cur_toks.fill(last_tok);
        if pos < prompt_tokens.len() {
            for (i, &t) in prompt_tokens[pos..].iter().enumerate() {
                cur_toks[i] = t;
            }
        }
    } else {
        cur_toks[0] = last_tok;
    }

    // Warmup
    for _ in 0..warmup_steps {
        match eng.forward_step(&cur_toks, tree_parent.as_deref(), None, false, greedy_argmax, true) {
            Ok(out) => {
                if let Some(&last) = out.argmax_tokens.last() {
                    cur_toks[0] = last;
                }
            }
            Err(e) => {
                eprintln!("[nemochonk-rs] Warmup failed: {}", e);
                std::process::exit(1);
            }
        }
    }
    eng.moe_cache.stats = Default::default();

    // Benchmark
    let mut sum_ms = 0.0f64;
    let mut sum_embed = 0.0f64;
    let mut sum_nonmoe = 0.0f64;
    let mut sum_prep = 0.0f64;
    let mut sum_plan = 0.0f64;
    let mut sum_mix = 0.0f64;
    let mut sum_nvme = 0.0f64;
    let mut sum_t2 = 0.0f64;
    let mut sum_epi = 0.0f64;
    let mut sum_head = 0.0f64;
    let mut gen_toks: Vec<i32> = Vec::with_capacity(bench_steps);

    for _ in 0..bench_steps {
        match eng.forward_step(&cur_toks, tree_parent.as_deref(), None, false, greedy_argmax, true) {
            Ok(out) => {
                sum_ms += out.timing.total_ms;
                sum_embed += out.timing.embed_ms;
                sum_nonmoe += out.timing.nonmoe_ms;
                sum_prep += out.timing.moe_prep_ms;
                sum_plan += out.timing.moe_plan_ms;
                sum_mix += out.timing.moe_mix_a0_ms;
                sum_nvme += out.timing.nvme_wait_ms;
                sum_t2 += out.timing.moe_t2_a1_ms;
                sum_epi += out.timing.moe_epi_ms;
                sum_head += out.timing.head_ms;
                if let Some(&last) = out.argmax_tokens.last() {
                    gen_toks.push(last);
                    cur_toks[0] = last;
                }
            }
            Err(e) => {
                eprintln!("[nemochonk-rs] Bench step failed: {}", e);
                std::process::exit(1);
            }
        }
    }

    let n = bench_steps.max(1) as f64;
    let avg_ms = sum_ms / n;
    let tok_s = (tree_size as f64 * 1000.0) / avg_ms.max(1e-6);
    let cst = eng.moe_cache.snapshot_stats();
    let tot_exp = (cst.tier0_hits + cst.tier1_hits + cst.tier2_misses).max(1) as f64;

    println!(
        "\n[nemochonk-rs BENCH] T={} | {} steps | avg={:.2} ms/step | {:.2} tok/s (batch-throughput)",
        tree_size, bench_steps, avg_ms, tok_s
    );
    println!(
        "  Phases (ms/step): embed={:.2} nonmoe={:.2} prep={:.2} plan={:.3} mix_a0={:.2} nvme_wait={:.2} t2_a1={:.2} epi={:.2} head={:.2}",
        sum_embed / n,
        sum_nonmoe / n,
        sum_prep / n,
        sum_plan / n,
        sum_mix / n,
        sum_nvme / n,
        sum_t2 / n,
        sum_epi / n,
        sum_head / n,
    );
    println!(
        "  3-Tier MoE Cache: T0={:.1}% ({}) | T1={:.1}% ({}) | T2_miss={:.1}% ({}) | NVMe={:.2} GB",
        100.0 * cst.tier0_hits as f64 / tot_exp,
        cst.tier0_hits,
        100.0 * cst.tier1_hits as f64 / tot_exp,
        cst.tier1_hits,
        100.0 * cst.tier2_misses as f64 / tot_exp,
        cst.tier2_misses,
        cst.nvme_bytes_read as f64 / 1e9,
    );
    if !gen_toks.is_empty() {
        println!("  Generated token IDs: {:?}", gen_toks);
    }
}
