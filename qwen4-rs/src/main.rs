mod chat;
mod elf;
mod engine;
mod exl3;
#[cfg(feature = "iroh")]
mod rho_backend;
mod json;
mod kfd;
mod loader;
mod manifest;
mod megakernel;
mod moe_cache;
mod pld;
mod ple;
mod runner;
mod server;
mod tokenizer;
mod tree;
mod weights;

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn cmd_topology() -> Result<(), String> {
    let gpus = kfd::discover_kfd_gpus()?;
    println!("Discovered {} AMD KFD GPU(s) (sysfs read-only, role-ordered):", gpus.len());
    for (i, g) in gpus.iter().enumerate() {
        println!(
            "  AMD:{i} -> {} (node={}, gpu_id={}, renderD{}, CUs={}, SEs={}, scratch_waves={}, LDS={}KB, GC={}.{}.{})",
            g.arch,
            g.node_index,
            g.gpu_id,
            g.drm_render_minor,
            g.cu_count(),
            g.se_count(),
            g.scratch_waves(),
            g.lds_size_in_kb,
            g.gc_version.0,
            g.gc_version.1,
            g.gc_version.2
        );
    }
    Ok(())
}

fn cmd_inspect(bundle_dir: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let m = manifest::Manifest::load(&bundle_dir.join("manifest.json"))?;
    let mut total_elf_bytes = 0usize;
    let mut total_image_bytes = 0usize;
    for k in &m.kernels {
        let raw = fs::read(bundle_dir.join(&k.elf_file))
            .map_err(|e| format!("read {:?}: {}", k.elf_file, e))?;
        let loaded = elf::load_hsaco(&raw, k.arch.starts_with("gfx11"))?;
        if loaded.entry_point_offset != k.entry_point_offset
            || loaded.rsrc1 != k.rsrc1
            || loaded.rsrc2 != k.rsrc2
            || loaded.rsrc3 != k.rsrc3
            || loaded.kernarg_size != k.kernarg_size
            || loaded.lds_size != k.lds_size
            || loaded.private_size != k.private_size
            || loaded.wave32 != k.wave32
        {
            return Err(format!("ELF KD mismatch on kernel '{}'", k.name));
        }
        total_elf_bytes += raw.len();
        total_image_bytes += loaded.image.len();
    }

    let comp_slots: HashSet<usize> = m.completion_signals.iter().map(|c| c.signal_slot).collect();
    let dummy_vas: Vec<u64> = m
        .buffers
        .iter()
        .enumerate()
        .map(|(i, _)| 0x1_0000_0000u64 + (i as u64) * 0x100_0000)
        .collect();
    let mut pm4 = kfd::Pm4Builder::new();
    let mut sdma = kfd::Sdma6Builder::new();
    let mut dispatches = 0usize;
    let mut copies = 0usize;
    let k_by_sha: std::collections::HashMap<&str, &manifest::KernelMeta> =
        m.kernels.iter().map(|k| (k.sha256.as_str(), k)).collect();

    for op in &m.ops {
        match op {
            manifest::ManifestOp::MemoryBarrier { queue, .. } => {
                if queue.starts_with("COMPUTE") {
                    pm4.memory_barrier();
                } else {
                    sdma.memory_barrier();
                }
            }
            manifest::ManifestOp::ExecBarrier { .. } => pm4.exec_barrier(),
            manifest::ManifestOp::Wait { queue, signal_slot, value, .. } => {
                let va = 0x2_0000_0000u64 + (*signal_slot as u64) * 16;
                if queue.starts_with("COMPUTE") {
                    pm4.wait_signal(va, *value);
                } else {
                    sdma.wait_signal(va, *value);
                }
            }
            manifest::ManifestOp::Signal { queue, signal_slot, value, .. } => {
                let va = 0x2_0000_0000u64 + (*signal_slot as u64) * 16;
                let is_final = comp_slots.contains(signal_slot);
                if queue.starts_with("COMPUTE") {
                    pm4.release_mem_signal_ex(va, *value, is_final);
                } else {
                    sdma.signal_ex(va, *value, is_final);
                }
            }
            manifest::ManifestOp::Copy { dst_buf, dst_offset, src_buf, src_offset, size_bytes, .. } => {
                copies += 1;
                sdma.copy_linear(
                    dummy_vas[*dst_buf] + dst_offset,
                    dummy_vas[*src_buf] + src_offset,
                    *size_bytes,
                );
            }
            manifest::ManifestOp::Dispatch {
                kernel_sha,
                global_size,
                local_size,
                kernarg_size,
                kernargs,
                ..
            } => {
                dispatches += 1;
                let km = k_by_sha[kernel_sha.as_str()];
                let _ka = manifest::pack_kernargs(*kernarg_size, kernargs, &dummy_vas, &m.var_defaults)?;
                let g = [
                    global_size[0].eval(&m.var_defaults)? as u32,
                    global_size[1].eval(&m.var_defaults)? as u32,
                    global_size[2].eval(&m.var_defaults)? as u32,
                ];
                pm4.dispatch_kernel(
                    0x3_0000_0000 + km.entry_point_offset,
                    km.rsrc1,
                    km.rsrc2,
                    km.rsrc3,
                    km.wave32,
                    0x4_0000_0000,
                    None,
                    None,
                    km.enable_private_segment_sgpr,
                    g,
                    *local_size,
                );
            }
        }
    }

    let bound_gguf = m.buffers.iter().filter(|b| b.gguf_binding.is_some()).count();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[inspect] '{}': devices={:?}, {} dispatches ({} unique .hsaco, {:.3} MB ELF), {} SDMA6 copies, {} buffers ({} GGUF-bound) | PM4={} dwords ({:.1} KB; shadowed_sh={}, skipped_acq={}, noint_sig={}, int_sig={}) | SDMA6={} dwords (notrap={}, trap={}) — {:.2} ms",
        m.name,
        m.devices,
        dispatches,
        m.kernels.len(),
        total_elf_bytes as f64 / (1024.0 * 1024.0),
        copies,
        m.buffers.len(),
        bound_gguf,
        pm4.dwords.len(),
        (pm4.dwords.len() * 4) as f64 / 1024.0,
        pm4.stats.shadowed_sh_writes,
        pm4.stats.skipped_acquires,
        pm4.stats.internal_signals_noint,
        pm4.stats.final_signals_int,
        sdma.dwords.len(),
        sdma.internal_signals_notrap,
        sdma.final_signals_trap,
        elapsed_ms
    );
    let _ = total_image_bytes;
    Ok(())
}

fn cmd_inspect_gguf(gguf_path: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let gguf = weights::GgufModel::open(gguf_path)?;
    let parse_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let total_gb = gguf.total_tensor_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "[inspect-gguf] GGUF v{} arch='{}' shards={} tensors={} total={:.2} GiB (header parsed in {:.2} ms, ZERO mmap!)",
        gguf.version,
        gguf.arch(),
        gguf.shards.len(),
        gguf.tensors.len(),
        total_gb,
        parse_ms
    );

    let mut by_type: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
    for t in gguf.tensors.values() {
        let e = by_type.entry(t.ggml_type.name()).or_insert((0, 0));
        e.0 += 1;
        e.1 += t.nbytes;
    }
    println!("  Quantization breakdown:");
    for (tname, (cnt, nb)) in &by_type {
        println!("    {:8}: {:4} tensors, {:8.2} MiB", tname, cnt, (*nb as f64) / (1024.0 * 1024.0));
    }

    if gguf.tensors.contains_key("per_layer_token_embd.weight") {
        let mut ple_cache = ple::PlePreadCache::from_gguf(&gguf, 20)?;
        let sample_rows: [u64; 16] = [
            0, 1, 42, 1024, 65535, 1_000_000, 10_000_000, 25_000_000,
            50_000_000, 75_000_000, 100_000_000, 120_000_000, 130_000_000, 140_000_000, 150_000_000, 159_999_999,
        ];
        let mut dst = vec![0u8; sample_rows.len() * ple_cache.row_bytes];
        let tp0 = Instant::now();
        ple_cache.fetch_rows(&sample_rows, &mut dst)?;
        let cold_us = tp0.elapsed().as_secs_f64() * 1e6;
        let tp1 = Instant::now();
        ple_cache.fetch_rows(&sample_rows, &mut dst)?;
        let hot_us = tp1.elapsed().as_secs_f64() * 1e6;
        println!(
            "  PLE cache: rows={} width={} type={} row_bytes={} cache_slots={} ({:.1} MiB) | 16-row pread cold={:.1} us, hot={:.1} us",
            ple_cache.num_rows,
            ple_cache.width,
            ple_cache.ggml_type_name,
            ple_cache.row_bytes,
            ple_cache.cache_slots,
            (ple_cache.cache_slots * (ple_cache.row_bytes + 8)) as f64 / (1024.0 * 1024.0),
            cold_us,
            hot_us
        );
    }

    if gguf.tensors.contains_key("blk.0.ffn_gate_exps.weight") {
        let cache = moe_cache::ExclusiveMoECache::from_gguf(&gguf, moe_cache::ExclusiveCacheConfig::default())?;
        cache.verify_xor_invariant()?;
        let total_experts = cache.cfg.num_layers * cache.cfg.num_experts;
        let vram_mb = (cache.total_vram_slots * cache.expert_bytes_per_slot) as f64 / (1024.0 * 1024.0);
        let ram_mb = (cache.total_ram_slots * cache.expert_bytes_per_slot) as f64 / (1024.0 * 1024.0);
        println!(
            "  ExclusiveMoECache (40L x 256E = {} experts): {:.1} KB/expert | VRAM={} slots ({:.1} MiB, {:.1}% capacity) XOR RAM={} slots ({:.1} MiB, incl. {} spare)",
            total_experts,
            cache.expert_bytes_per_slot as f64 / 1024.0,
            cache.total_vram_slots,
            vram_mb,
            100.0 * (cache.total_vram_slots as f64) / (total_experts as f64),
            cache.total_ram_slots,
            ram_mb,
            cache.cfg.spare_ram_slots
        );
    }

    Ok(())
}

fn cmd_tokenize(gguf_path: &Path, text: &str) -> Result<(), String> {
    let t0 = Instant::now();
    let tok = tokenizer::Qwen4Tokenizer::from_path(gguf_path)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let ids = tok.encode(text)?;
    let enc_us = t1.elapsed().as_secs_f64() * 1e6;
    let decoded = tok.decode(&ids);
    println!(
        "[tokenize] vocab={} merges={} loaded in {:.1} ms | encoded {} chars -> {} tokens in {:.1} us",
        tok.vocab_size,
        tok.merge_ranks.len(),
        load_ms,
        text.len(),
        ids.len(),
        enc_us
    );
    println!("  ids:     {:?}", ids);
    println!("  decoded: {:?} (exact_roundtrip={})", decoded, decoded == text);
    Ok(())
}

fn cmd_run_engine(args: &[String], stream_stdout: bool) -> Result<(), String> {
    if args.len() < 4 {
        return Err(
            "usage: qwen4-rs --generate <engine_dir> <gguf_path> [--prompt <str>] [--max-tokens <n>] [--warmup-tokens <n>] [--temperature <f32>] [--top-p <f32>] [--top-k <n>] [--seed <u64>] [--no-block-verification] [--moe-swaps <n>]".to_string()
        );
    }
    let engine_dir = PathBuf::from(&args[2]);
    let gguf_path = PathBuf::from(&args[3]);
    let mut prompt = "Write a Rust LRU cache.".to_string();
    let mut max_tokens = if stream_stdout { 64usize } else { 12usize };
    let mut warmup_tokens = 0usize;
    let mut ple_cache_mb = 384usize;
    let mut vram_extra_mb = 0usize;
    let mut gtt_2hop = false;
    let mut max_context_override: Option<usize> = None;
    let mut kv_placement = engine::KvPlacement::Bundle;
    let mut gcfg = engine::GenerateConfig::default();
    let mut i = 4usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--warmup-tokens" if i + 1 < args.len() => {
                warmup_tokens = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--temperature" if i + 1 < args.len() => {
                gcfg.temperature = args[i + 1].parse::<f32>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                gcfg.top_p = args[i + 1].parse::<f32>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                gcfg.top_k = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                gcfg.seed = args[i + 1].parse::<u64>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--no-block-verification" => {
                gcfg.block_verification = false;
                i += 1;
            }
            "--no-adaptive-moe-swaps" => {
                gcfg.adaptive_moe_swaps = false;
                i += 1;
            }
            "--min-p" if i + 1 < args.len() => {
                gcfg.min_p = args[i + 1].parse::<f32>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--dynamic-k" if i + 1 < args.len() => {
                let (ks, ts) = engine::parse_dynamic_k_spec(&args[i + 1])?;
                gcfg.dynamic_k_choices = Some(ks);
                if let Some(ts) = ts {
                    gcfg.dynamic_k_thresholds = Some(ts);
                }
                i += 2;
            }
            "--dynamic-k-thresh" if i + 1 < args.len() => {
                gcfg.dynamic_k_thresholds = Some(engine::parse_dynamic_k_thresholds(&args[i + 1])?);
                i += 2;
            }
            "--dynamic-k-streak" | "--streak-dynamic-k" if i + 1 < args.len() => {
                gcfg.dynamic_k_streak = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--profile-verify" => {
                gcfg.profile_verify = true;
                i += 1;
            }
            "--profile-draft" => {
                gcfg.profile_draft = true;
                i += 1;
            }
            "--profile-prefill" => {
                gcfg.profile_prefill = true;
                i += 1;
            }
            "--pld" => {
                gcfg.pld_enabled = true;
                i += 1;
            }
            "--pld-ngram" if i + 1 < args.len() => {
                gcfg.pld_enabled = true;
                gcfg.pld_ngram = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?.max(1);
                i += 2;
            }
            "--pld-min-ngram" if i + 1 < args.len() => {
                gcfg.pld_enabled = true;
                gcfg.pld_min_ngram = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?.max(1);
                i += 2;
            }
            "--pld-confirmed-3gram" => {
                gcfg.pld_enabled = true;
                gcfg.pld_confirmed_3gram = true;
                i += 1;
            }
            "--pld-k7-min-mlen" if i + 1 < args.len() => {
                gcfg.pld_enabled = true;
                gcfg.pld_k7_min_mlen = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?.max(3);
                i += 2;
            }
            "--tree-verify" => {
                if i + 1 < args.len()
                    && !args[i + 1].starts_with('-')
                    && args[i + 1].chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false)
                {
                    let (modes, maybe_ts) = tree::parse_tree_verify_spec(&args[i + 1])?;
                    gcfg.tree_verify_modes = Some(modes);
                    if let Some(ts) = maybe_ts {
                        gcfg.dynamic_k_thresholds = Some(ts);
                    }
                    i += 2;
                } else {
                    gcfg.tree_verify_modes = Some(Vec::new());
                    i += 1;
                }
            }
            "--ple-cache-mb" if i + 1 < args.len() => {
                ple_cache_mb = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--vram-extra-mb" if i + 1 < args.len() => {
                vram_extra_mb = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--max-context" if i + 1 < args.len() => {
                max_context_override = Some(args[i + 1].parse::<usize>().map_err(|e| e.to_string())?);
                i += 2;
            }
            "--kv-placement" if i + 1 < args.len() => {
                kv_placement = engine::KvPlacement::parse(&args[i + 1])?;
                i += 2;
            }
            "--gtt-2hop" => {
                gtt_2hop = true;
                i += 1;
            }
            "--moe-swaps" if i + 1 < args.len() => {
                gcfg.max_moe_swaps_per_step = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut eng = engine::Qwen4RustEngine::open_with_engine_options(
        &engine_dir,
        &gguf_path,
        engine::EngineOpenOptions {
            ple_cache_mb,
            vram_extra_mb,
            gtt_2hop,
            max_context: max_context_override,
            kv_placement,
        },
    )?;
    if warmup_tokens > 0 {
        let warm_prompt = "Write a well-structured Rust module implementing a generic RingBuffer<T> with push, pop, peek, len, is_empty, and an Iterator implementation, including brief doc comments.";
        let warm_chat = eng.tokenizer.format_chat_prompt(warm_prompt);
        let mut wcfg = gcfg.clone();
        wcfg.seed = gcfg.seed.wrapping_add(1000);
        wcfg.profile_verify = false;
        wcfg.profile_draft = false;
        wcfg.profile_prefill = false;
        let wst = eng.generate_with_config(&warm_chat, warmup_tokens, false, &wcfg)?;
        eprintln!(
            "[qwen4-rs warmup] {} tok in {} rnds ({:.1} tok/s, ple={:.2} ms [hr={:.1}%], {} moe swaps [hr={:.1}%])",
            wst.generated_tokens,
            wst.rounds,
            wst.tok_per_s,
            wst.ple_us / 1000.0,
            wst.ple_hit_rate * 100.0,
            wst.moe_swaps,
            wst.moe_hit_rate * 100.0,
        );
    }
    let chat = eng.tokenizer.format_chat_prompt(&prompt);
    let st = eng.generate_with_config(&chat, max_tokens, stream_stdout, &gcfg)?;
    println!(
        "[qwen4-rs] load={:.2} ms | prefill={} tok ({:.2} ms) | decode={} tok in {} rnds ({:.2} tok/rnd, hist={:?}, {:.2} ms, {:.1} tok/s) | draft={:.2} ms, verify={:.2} ms, rewind={:.2} ms, ple={:.2} ms (hr={:.1}%), moe={:.2} ms ({} swaps, hr={:.1}%) [T={:.2} p={:.2} k={} bv={} ZERO Python!]",
        st.load_ms,
        st.prompt_tokens,
        st.prefill_ms,
        st.generated_tokens,
        st.rounds,
        st.accept_per_round,
        st.accept_hist,
        st.decode_ms,
        st.tok_per_s,
        st.draft_ms,
        st.verify_ms,
        st.rewind_ms,
        st.ple_us / 1000.0,
        st.ple_hit_rate * 100.0,
        st.moe_us / 1000.0,
        st.moe_swaps,
        st.moe_hit_rate * 100.0,
        gcfg.temperature,
        gcfg.top_p,
        gcfg.top_k,
        gcfg.block_verification,
    );
    if !stream_stdout {
        println!("  token_ids: {:?}", st.token_ids);
        println!("  decoded:   {:?}", st.text);
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if args.len() < 5 {
        return Err(
            "usage: qwen4-rs --serve <HOST:PORT|unix:///path.sock> <engine_dir> <gguf_path> [--model-id <name>] [--max-context <n>] [--kv-placement <bundle|vram|host-kpvram|host>] [--warmup-tokens <n>] [--temperature <f32>] [--top-p <f32>] [--top-k <n>] [--min-p <f32>] [--max-tokens <n>] [--moe-swaps <n>] [--dynamic-k <3,5,7[@0.35,0.65]>] [--dynamic-k-thresh <f64[,f64]>] [--dynamic-k-streak <n>] [--tree-verify [4|6|8|4,6|4,8|6,8|3,8|3,6,8|4,6,8[@0.35,0.45]]] [--pld] [--pld-ngram <n>] [--pld-confirmed-3gram] [--vram-extra-mb <n>] [--gtt-2hop] [--dpm-card <sysfs_path>] [--dpm-idle-secs <n>] [--no-block-verification]".to_string()
        );
    }
    let mut cfg = server::ServerConfig::default();
    cfg.bind_addr = args[2].clone();
    let engine_dir = PathBuf::from(&args[3]);
    let gguf_path = PathBuf::from(&args[4]);
    let mut ple_cache_mb = 384usize;
    let mut vram_extra_mb = 0usize;
    let mut gtt_2hop = false;
    let mut max_context_override: Option<usize> = None;
    let mut kv_placement = engine::KvPlacement::Bundle;

    let mut i = 5usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model-id" | "--model" if i + 1 < args.len() => {
                cfg.model_id = args[i + 1].clone();
                i += 2;
            }
            "--warmup-tokens" if i + 1 < args.len() => {
                cfg.warmup_tokens = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--temperature" if i + 1 < args.len() => {
                cfg.default_temperature = args[i + 1].parse::<f32>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                cfg.default_top_p = args[i + 1].parse::<f32>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                cfg.default_top_k = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--min-p" if i + 1 < args.len() => {
                cfg.default_min_p = args[i + 1].parse::<f32>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                cfg.default_max_tokens = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--ple-cache-mb" if i + 1 < args.len() => {
                ple_cache_mb = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--vram-extra-mb" if i + 1 < args.len() => {
                vram_extra_mb = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--max-context" if i + 1 < args.len() => {
                max_context_override = Some(args[i + 1].parse::<usize>().map_err(|e| e.to_string())?);
                i += 2;
            }
            "--kv-placement" if i + 1 < args.len() => {
                kv_placement = engine::KvPlacement::parse(&args[i + 1])?;
                i += 2;
            }
            "--gtt-2hop" => {
                gtt_2hop = true;
                i += 1;
            }
            "--moe-swaps" if i + 1 < args.len() => {
                cfg.max_moe_swaps_per_step = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--dynamic-k" if i + 1 < args.len() => {
                let (ks, ts) = engine::parse_dynamic_k_spec(&args[i + 1])?;
                cfg.dynamic_k_choices = Some(ks);
                if let Some(ts) = ts {
                    cfg.dynamic_k_thresholds = Some(ts);
                }
                i += 2;
            }
            "--dynamic-k-thresh" if i + 1 < args.len() => {
                cfg.dynamic_k_thresholds = Some(engine::parse_dynamic_k_thresholds(&args[i + 1])?);
                i += 2;
            }
            "--dynamic-k-streak" | "--streak-dynamic-k" if i + 1 < args.len() => {
                cfg.dynamic_k_streak = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--pld" => {
                cfg.pld_enabled = true;
                i += 1;
            }
            "--pld-ngram" if i + 1 < args.len() => {
                cfg.pld_enabled = true;
                cfg.pld_ngram = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?.max(1);
                i += 2;
            }
            "--pld-min-ngram" if i + 1 < args.len() => {
                cfg.pld_enabled = true;
                cfg.pld_min_ngram = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?.max(1);
                i += 2;
            }
            "--pld-confirmed-3gram" => {
                cfg.pld_enabled = true;
                cfg.pld_confirmed_3gram = true;
                i += 1;
            }
            "--pld-k7-min-mlen" if i + 1 < args.len() => {
                cfg.pld_enabled = true;
                cfg.pld_k7_min_mlen = args[i + 1].parse::<usize>().map_err(|e| e.to_string())?.max(3);
                i += 2;
            }
            "--tree-verify" => {
                if i + 1 < args.len()
                    && !args[i + 1].starts_with('-')
                    && args[i + 1].chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false)
                {
                    let (modes, maybe_ts) = tree::parse_tree_verify_spec(&args[i + 1])?;
                    cfg.tree_verify_modes = Some(modes);
                    if let Some(ts) = maybe_ts {
                        cfg.dynamic_k_thresholds = Some(ts);
                    }
                    i += 2;
                } else {
                    cfg.tree_verify_modes = Some(Vec::new());
                    i += 1;
                }
            }
            "--no-block-verification" => {
                cfg.block_verification = false;
                i += 1;
            }
            "--no-adaptive-moe-swaps" => {
                cfg.adaptive_moe_swaps = false;
                i += 1;
            }
            "--dpm-card" if i + 1 < args.len() => {
                cfg.dpm_card = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--dpm-idle-secs" if i + 1 < args.len() => {
                cfg.dpm_idle_secs = args[i + 1].parse::<u64>().map_err(|e| e.to_string())?.max(1);
                i += 2;
            }
            "--iroh" => {
                cfg.iroh_enabled = true;
                i += 1;
            }
            "--iroh-state" if i + 1 < args.len() => {
                cfg.iroh_enabled = true;
                cfg.iroh_state_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => return Err(format!("unknown --serve flag '{}'", other)),
        }
    }

    let eng = engine::Qwen4RustEngine::open_with_engine_options(
        &engine_dir,
        &gguf_path,
        engine::EngineOpenOptions {
            ple_cache_mb,
            vram_extra_mb,
            gtt_2hop,
            max_context: max_context_override,
            kv_placement,
        },
    )?;
    server::run_openai_server(eng, cfg)
}

fn cmd_bench_megakernel(args: &[String]) -> Result<(), String> {
    let mut build_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("megakernel/build");
    let mut n_layers: usize = 40;
    let mut iters: usize = 10;
    let mut wgs_list: Vec<u32> = vec![112, 168, 196, 224];
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--layers" if i + 1 < args.len() => {
                n_layers = args[i + 1].parse().map_err(|_| "invalid --layers")?;
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().map_err(|_| "invalid --iters")?;
                i += 2;
            }
            "--wgs" if i + 1 < args.len() => {
                wgs_list = args[i + 1]
                    .split(',')
                    .map(|v| v.parse::<u32>().map_err(|_| "invalid --wgs".to_string()))
                    .collect::<Result<Vec<_>, _>>()?;
                i += 2;
            }
            "--dir" if i + 1 < args.len() => {
                build_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            other if !other.starts_with("--") => {
                build_dir = PathBuf::from(other);
                i += 1;
            }
            other => return Err(format!("unknown --bench-megakernel arg: {}", other)),
        }
    }
    megakernel::run_megakernel_bench(&build_dir, n_layers, &wgs_list, iters)
}

fn usage() {
    eprintln!("Usage:");
    eprintln!("  qwen4-rs --topology                                        Read-only KFD sysfs GPU topology");
    eprintln!("  qwen4-rs --inspect <bundle_dir>                            Pure-CPU verify manifest + .hsaco + PM4/SDMA6");
    eprintln!("  qwen4-rs --inspect-engine <engine_dir>                     Pure-CPU verify engine.json + draft/verify bundles");
    eprintln!("  qwen4-rs --inspect-gguf <gguf_path>                        Pure-CPU multi-shard GGUF + PLE + 40L MoE");
    eprintln!("  qwen4-rs --tokenize <gguf_path> <text>                     Pure-CPU Qwen4 BPE encode/decode");
    eprintln!("  qwen4-rs --bench-load-cpu <gguf_path>                      Pure-CPU 16-worker pread sample benchmark");
    eprintln!("  qwen4-rs --bench-load <gguf_path>                          LIVE KFD 16-worker + fadvise + THP cold-load benchmark");
    eprintln!("  qwen4-rs --smoke-test <bundle_dir>                         LIVE single-GPU .hsaco smoke test (AMD:0 & AMD:1)");
    eprintln!("  qwen4-rs --dual-gpu-smoke <bundle_dir>                     LIVE 4-queue dual-GPU SDMA6 + IRQ-free sync smoke test");
    eprintln!("  qwen4-rs --smoke-real-layer <bundle_dir> <gguf_path>       LIVE real Qwen4 blk.40 Q4_K GGUF->RDNA3 execution");
    eprintln!("  qwen4-rs --run-engine <engine_dir> <gguf_path> [opts]      LIVE zero-Python speculative decode test (non-streaming)");
    eprintln!("  qwen4-rs --generate <engine_dir> <gguf_path> [opts]        LIVE zero-Python prefill + speculative decode streaming!");
    eprintln!("  qwen4-rs --serve <HOST:PORT> <engine_dir> <gguf_path>      LIVE zero-Python OpenAI /v1/chat/completions HTTP+SSE server!");
    eprintln!("  qwen4-rs --bench-megakernel [dir] [--layers 40] [--wgs 28,56,84,112] [--iters 10]");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "--topology" => cmd_topology(),
        "--inspect" if args.len() >= 3 => cmd_inspect(&PathBuf::from(&args[2])),
        "--inspect-engine" if args.len() >= 3 => engine::inspect_engine_bundle(&PathBuf::from(&args[2])),
        "--inspect-gguf" if args.len() >= 3 => cmd_inspect_gguf(&PathBuf::from(&args[2])),
        "--tokenize" if args.len() >= 4 => cmd_tokenize(&PathBuf::from(&args[2]), &args[3]),
        "--bench-load-cpu" if args.len() >= 3 => loader::bench_cold_load(&PathBuf::from(&args[2]), false, 16),
        "--bench-load" if args.len() >= 3 => loader::bench_cold_load(&PathBuf::from(&args[2]), true, 16),
        "--smoke-test" if args.len() >= 3 => runner::run_smoke_test(&PathBuf::from(&args[2])),
        "--dual-gpu-smoke" if args.len() >= 3 => runner::run_dual_gpu_smoke(&PathBuf::from(&args[2])),
        "--smoke-real-layer" if args.len() >= 4 => {
            runner::run_real_layer_smoke(&PathBuf::from(&args[2]), &PathBuf::from(&args[3]))
        }
        "--run-engine" => cmd_run_engine(&args, false),
        "--generate" => cmd_run_engine(&args, true),
        "--serve" => cmd_serve(&args),
        #[cfg(feature = "iroh")]
        cmd @ ("--iroh-id" | "--iroh-pair" | "--iroh-approve" | "--iroh-revoke" | "--iroh-clients") => {
            rho_backend::cmd_iroh_ctl(cmd, &args)
        }
        "--bench-megakernel" => cmd_bench_megakernel(&args),
        _ => {
            usage();
            std::process::exit(1);
        }
    };
    if let Err(e) = res {
        eprintln!("[qwen4-rs ERROR] {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;
    use std::os::unix::fs::FileExt;

    #[test]
    fn test_kfd_ioctl_struct_sizes_match_linux_abi() {
        assert_eq!(size_of::<kfd::KfdGetVersionArgs>(), 8);
        assert_eq!(size_of::<kfd::KfdCreateQueueArgs>(), 96);
        assert_eq!(size_of::<kfd::KfdDestroyQueueArgs>(), 8);
        assert_eq!(size_of::<kfd::KfdCreateEventArgs>(), 32);
        assert_eq!(size_of::<kfd::KfdWaitEventsArgs>(), 24);
        assert_eq!(size_of::<kfd::KfdAcquireVmArgs>(), 8);
        assert_eq!(size_of::<kfd::KfdAllocMemoryArgs>(), 40);
        assert_eq!(size_of::<kfd::KfdFreeMemoryArgs>(), 8);
        assert_eq!(size_of::<kfd::KfdMapMemoryArgs>(), 24);
        assert_eq!(size_of::<kfd::KfdRuntimeEnableArgs>(), 16);
        assert_eq!(size_of::<kfd::AqlDispatchPacket>(), 64);
    }

    #[test]
    fn test_pm4_shadowing_gated_acquire_and_irq_free_internal_signals() {
        let mut pm4 = kfd::Pm4Builder::new();
        pm4.memory_barrier(); // sets needs_acquire = false
        // Dispatch 1 (same kernel & local_size as Dispatch 2, no barrier in between!)
        pm4.dispatch_kernel(0x1000_0000, 0xc0bf_0005, 0x9e, 0x50, true, 0x2000_0000, None, None, false, [4, 1, 1], [32, 1, 1]);
        pm4.dispatch_kernel(0x1000_0000, 0xc0bf_0005, 0x9e, 0x50, true, 0x2000_0100, None, None, false, [4, 1, 1], [32, 1, 1]);
        // Internal signal: send_data_after_write_confirm (0x2300_0000, NO IRQ), Final signal: INT (0x2200_0000)
        let internal_pos = pm4.dwords.len();
        pm4.release_mem_signal_ex(0x3000_0000, 1, false);
        assert_eq!(pm4.dwords[internal_pos + 2], kfd::pm4::RELEASE_MEM_MEMSEL_32LO_NOINT);

        pm4.exec_barrier(); // sets needs_acquire = true
        pm4.dispatch_kernel(0x1000_0000, 0xc0bf_0005, 0x9e, 0x50, true, 0x2000_0200, None, None, false, [4, 1, 1], [32, 1, 1]);
        let final_pos = pm4.dwords.len();
        pm4.release_mem_signal_ex(0x3000_0010, 1, true);
        assert_eq!(pm4.dwords[final_pos + 2], kfd::pm4::RELEASE_MEM_MEMSEL_32LO_INT);

        assert_eq!(pm4.stats.dispatches, 3);
        assert_eq!(pm4.stats.skipped_acquires, 2); // dispatch 1 (after memory_barrier) + dispatch 2 (no barrier)
        assert_eq!(pm4.stats.shadowed_sh_writes, 10); // 5 SH groups shadowed on dispatch 2 + 5 on dispatch 3 (RESTART_X never shadowed for CWSR safety!)
        assert_eq!(pm4.stats.internal_signals_noint, 1);
        assert_eq!(pm4.stats.final_signals_int, 1);

        // SDMA6 internal signal = 4 dwords (no TRAP), final signal = 6 dwords (with TRAP)
        let mut sdma = kfd::Sdma6Builder::new();
        sdma.signal_ex(0x3000_0000, 1, false);
        assert_eq!(sdma.dwords.len(), 4);
        assert_eq!(sdma.internal_signals_notrap, 1);
        sdma.signal_ex(0x3000_0010, 1, true);
        assert_eq!(sdma.dwords.len(), 10);
        assert_eq!(sdma.final_signals_trap, 1);
    }

    #[test]
    fn test_scratch_waves_per_se_formula() {
        let Ok(gpus) = kfd::discover_kfd_gpus() else {
            return;
        };
        if gpus.len() >= 2 && gpus[0].arch == "gfx1102" && gpus[1].arch == "gfx1103" {
            assert_eq!(gpus[0].se_count(), 2);
            assert_eq!(gpus[0].scratch_waves(), 448);
            assert_eq!(gpus[1].se_count(), 1);
            assert_eq!(gpus[1].scratch_waves(), 384);
        }
    }

    #[test]
    fn test_smoke_dual_gpu_and_engine_bundles() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for sub in ["test_bundle/gfx1102", "test_bundle/gfx1103", "test_dual_gpu_bundle", "real_blk40_bundle"] {
            if root.join(sub).join("manifest.json").exists() {
                cmd_inspect(&root.join(sub)).unwrap();
            }
        }
        let eng = root.join("test_engine_bundle");
        if eng.join("engine.json").exists() {
            engine::inspect_engine_bundle(&eng).unwrap();
        }
    }

    #[test]
    fn test_real_blk40_q4k_gguf_bound_bundle() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("real_blk40_bundle");
        if !dir.join("manifest.json").exists() {
            return;
        }
        let m = manifest::Manifest::load(&dir.join("manifest.json")).unwrap();
        let bound: Vec<&manifest::GgufBinding> = m.buffers.iter().filter_map(|b| b.gguf_binding.as_ref()).collect();
        assert_eq!(bound.len(), 6);

        let gguf_path = PathBuf::from("/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        if gguf_path.exists() {
            let gguf = weights::GgufModel::open(&gguf_path).unwrap();
            let ldr = loader::ParallelGgufLoader::new(&gguf, 4).unwrap();
            for gb in bound {
                let t = gguf.tensors.get(&gb.tensor).unwrap();
                assert_eq!(t.nbytes as usize, gb.nbytes);
                let mut dst = vec![0u8; gb.nbytes];
                unsafe {
                    ldr.load_range(&t.shard_path, t.abs_file_offset + gb.byte_offset, gb.nbytes, dst.as_mut_ptr(), false).unwrap();
                }
                let mut ref64 = [0u8; 64];
                fs::File::open(&t.shard_path).unwrap().read_exact_at(&mut ref64, t.abs_file_offset).unwrap();
                assert_eq!(&dst[..64], &ref64);
            }
        }
    }

    #[test]
    fn test_real_qwen4_bpe_tokenizer_roundtrip() {
        let gguf_path = PathBuf::from("/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        if !gguf_path.exists() {
            return;
        }
        let tok = tokenizer::Qwen4Tokenizer::from_gguf(&gguf_path).unwrap();
        assert_eq!(tok.vocab_size, 248_320);
        assert_eq!(tok.eos_id, 248_046);
        let chat = "<|im_start|>user\nWrite a Rust LRU cache.<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let ids = tok.encode(chat).unwrap();
        assert_eq!(
            ids,
            vec![248045, 846, 198, 7734, 264, 32671, 436, 34810, 6297, 13, 248046, 198, 248045, 74455, 198, 248068, 198]
        );
        assert_eq!(tok.decode(&ids), chat);
    }

    #[test]
    fn test_real_qwen4_gguf_ple_and_moe_cache_cpu_only() {
        let gguf_path = PathBuf::from("/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        if !gguf_path.exists() {
            return;
        }
        let gguf = weights::GgufModel::open(&gguf_path).unwrap();
        assert_eq!(gguf.arch(), "qwen4exp");
        assert_eq!(gguf.tensors.len(), 912);
        let cache = moe_cache::ExclusiveMoECache::from_gguf(&gguf, moe_cache::ExclusiveCacheConfig::default()).unwrap();
        cache.verify_xor_invariant().unwrap();
    }

    #[test]
    fn test_3graph_synthetic_2l_qwen4exp_engine_and_realize_fp16() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let eng2 = root.join("test_2L_qwen4_engine");
        if eng2.join("engine.json").exists() {
            engine::inspect_engine_bundle(&eng2).unwrap();
            let em = manifest::EngineManifest::load(&eng2.join("engine.json")).unwrap();
            assert_eq!(em.prefill_dir.as_deref(), Some("prefill"));
            assert!(em.shared_slots.len() >= 12);
            let m_pre = manifest::Manifest::load(&eng2.join("prefill/manifest.json")).unwrap();
            assert!(m_pre.buffers.iter().any(|b| b.gguf_binding.as_ref().map(|g| g.realize_fp16).unwrap_or(false)));
        }

        // Verify real BF16->F16 conversion on real Qwen4 GGUF tensor `blk.40.indexer.k_proj.weight`
        let gguf_path = PathBuf::from("/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        if gguf_path.exists() {
            let gguf = weights::GgufModel::open(&gguf_path).unwrap();
            let t = gguf.tensors.get("blk.40.indexer.k_proj.weight").unwrap();
            assert_eq!(t.ggml_type.0, 30); // BF16
            let mut raw = vec![0u8; 256];
            fs::File::open(&t.shard_path).unwrap().read_exact_at(&mut raw, t.abs_file_offset).unwrap();
            let f16 = loader::convert_raw_to_f16_bytes(&raw, 30, 128).unwrap();
            assert_eq!(f16.len(), 256);
            // Verify Q8_0 -> F16 block conversion (scale=1.0 in f16=0x3c00, q=[1, -2, 0, ...])
            let mut q8 = vec![0u8; 34];
            q8[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            q8[2] = 1u8;
            q8[3] = (-2i8) as u8;
            let q8_f16 = loader::convert_raw_to_f16_bytes(&q8, 8, 32).unwrap();
            assert_eq!(u16::from_le_bytes([q8_f16[0], q8_f16[1]]), 0x3c00); // 1.0
            assert_eq!(u16::from_le_bytes([q8_f16[2], q8_f16[3]]), 0xc000); // -2.0
        }
    }

    #[test]
    fn test_bf16_f32_to_f16_conversion() {
        assert_eq!(loader::f32_to_f16(1.0), 0x3c00);
        assert_eq!(loader::f32_to_f16(-2.0), 0xc000);
        assert_eq!(loader::bf16_to_f16(0x3f80), 0x3c00);
        assert_eq!(loader::bf16_to_f16(0x4000), 0x4000);
    }

    #[test]
    fn test_qwen4_103_hsaco_pm4_shadowing_savings() {
        let stats_dir = PathBuf::from("/tmp/qwen4-aot-stats");
        for sub in ["draft_k2", "verify_t3_40L"] {
            let d = stats_dir.join(sub);
            if d.join("manifest.json").exists() {
                cmd_inspect(&d).unwrap();
            }
        }
    }

    #[test]
    fn test_chat_stop_token_ids_only_im_end() {
        let gguf_p = Path::new("/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        if !gguf_p.exists() {
            return;
        }
        let tok = tokenizer::Qwen4Tokenizer::from_gguf(gguf_p).unwrap();
        assert_eq!(tok.chat_stop_token_ids(), vec![248046]);
    }
}
