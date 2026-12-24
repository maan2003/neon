//! Zero-Python Rust `/dev/kfd` AOT + CP2 Engram + Variable-K NVMe 3-tier MoE + DSpark/SAM CLI
//! for `DeepSeek-V4.1-Flash-1214`.

use dsv41_rs::engine::{Dsv41Engine, EngineLoadOptions, ProfileStats};
use dsv41_rs::engram::{
    Cp2StateTable, EngramLayout, EngramTokenMap, NgramHashState, CP2_D, CP2_ROW_BYTES,
};
use dsv41_rs::experts_idx::{
    compute_expert_blob_layout, Dsv41CacheConfig, Dsv41MoECache, ExpertIndex, ExpertIndexEntry,
    ExpertIndexHeader, DEFAULT_HIDDEN_SIZE, DEFAULT_INTER_SIZE, DEFAULT_MUL1, FLAG_ROUTED,
    IDX_ENTRY_BYTES, IDX_MAGIC, IDX_PAGE_SIZE, IDX_SUB_ALIGN, IDX_VERSION,
};
use dsv41_rs::manifest::AotManifest;
use dsv41_rs::nvme::NvmeExpertStreamer;
use dsv41_rs::runner::{verify_manifest_kernarg_abi, Dsv41Runner, VecAddKind};
use dsv41_rs::tokenizer::{Dsv41Tokenizer, StreamDecoder, EOS_TOKEN_ID};
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_AOT_DIR: &str = "/home/maan2003/src/neon/dsv41-aot";
const DEFAULT_PROMPT_IDS: &str = "0,128798,3594,374,264,1296";

fn print_usage() {
    println!(
        "dsv41-rs — Zero-Python Rust /dev/kfd AOT + CP2 Engram + 3-Tier Variable-K MoE + DSpark/SAM Runtime\n\
         \n\
         USAGE:\n\
           dsv41-rs --self-test [--aot-dir <dir>]\n\
           dsv41-rs --aot-dir <dir> --model-dir <dir> [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --aot-dir <dir>         Path to compiled dsv41_aot_hip_v1 bundle (manifest.json + kernels/)\n\
           --model-dir <dir>       Path to One-DGX-Spark checkpoint directory (config.json, dense-*.safetensors, ...)\n\
           --engram-dir <dir>      Optional packed CP2 Engram directory (engram_L1.cp2, engram_L14.cp2, cp2_tlut.bin)\n\
           --experts-bin <path>    Override routed experts binary pack path\n\
           --experts-idx <path>    Override routed experts index path\n\
           --mirror-layer0         Mirror routed_L0 (layer 0) across all 40 layers for bringup/benchmarking\n\
           --max-seq-len <N>       Maximum sequence length (default: 4096)\n\
           --vram-cache-mb <MB>    Tier-0 AMD:0 VRAM MoE cache budget in MiB (default: 2350)\n\
           --ram-cache-mb <MB>     Tier-1 AMD:1 KFD DDR5 RAM MoE cache budget in MiB (default: 9728)\n\
           --cpu-cache-mb <MB>     Tier-1.5 plain CPU RAM victim/admission MoE cache in MiB (default: 0)\n\
           --cache-gate-rank <K>   Cache-aware tail-miss gating: always run all resident experts (0..6), only NVMe-fetch misses with rank < K (default: 6 = lossless)\n\
           --cache-gate-renorm     Renormalize kept expert weights when cold tail misses are gated\n\
           --cache-gate-weight <f> Relative weight threshold for rank >= 1 NVMe fetches (default: 0.0)\n\
           --cache-gate-min-cov <f> Minimum kept router weight coverage floor (0.0..1.0, default: 0.0)\n\
           --cache-gate-min-layer <L> First MoE layer to apply cache-aware gating (default: 0)\n\
           --prefetch-max <N>      Zero-contention L+1 residual-stream NVMe prefetch cap per layer (default: 0)\n\
           --tau-turns-file <path> Multi-turn Tau agentic replay TSV (`turn_id\\tid0,id1,...`) with bit-exact CSA2 prefix cache\n\
           --tau-turns <lo..=hi>   Subset of Tau turn IDs to replay (e.g. `0..=5` or `0..=21`)\n\
           --stdio-worker          Persistent stdin/stdout JSON-line worker for OpenAI HTTP / real dpc/tau CLI\n\
           --encode-tau-texts <in> <out> Encode `\\0`-delimited `turn_id\\ttext` records with --tokenizer into Tau TSV\n\
           --tokenizer <path>      Path to DeepSeek-V4.1 tokenizer.json (auto-detected in --model-dir)\n\
           --prompt <text>         Raw text prompt to encode with tokenizer.json\n\
           --chat <text>           User chat prompt formatted with DeepSeek-V4.1 chat template\n\
           --system <text>         Optional system prompt for --chat\n\
           --no-think              Disable <think> reasoning block for --chat\n\
           --stop-eos              Stop decoding on EOS token (id=1; enabled by default for --chat)\n\
           --prompt-ids <csv>      Comma-separated prompt token IDs (default: {})\n\
           --decode-steps <N>      Number of output tokens to generate (default: 16)\n\
           --dspark                Enable native 3-layer DSpark MTP speculative drafting\n\
           --dspark-min-conf <f>   Prune DSpark draft tail where sigmoid(conf) < f (default: 0.0 = off)\n\
           --tree                  Enable confidence-gated DSpark Markov micro-tree verification\n\
           --tree-max-nodes <N>    Max total nodes in DSpark micro-tree verify batch (default: 6)\n\
           --sam                   Enable O(1) Suffix Automaton (SAM) speculative drafting/extension\n\
           --no-ced                Disable CED prefill cutoff (run all 40 layers on all prompt tokens)\n\
           --no-igpu               Disable secondary AMD:1 iGPU (run all MoE on AMD:0)\n\
           --profile               Enable detailed per-stage GPU timing breakdown (mhc/qkv/attn/wo/router/moe/lm_head/dspark)\n\
           --self-test             Run built-in Engram + 3-tier cache + 134-kernel AOT ABI self-test\n\
           -h, --help              Show this help message",
        DEFAULT_PROMPT_IDS
    );
}

fn run_self_test(aot_dir_opt: Option<&Path>) -> Result<(), String> {
    println!("[dsv41-rs --self-test] Verifying Engram CP2 + Variable-K DSV41EXP + O_DIRECT 3-tier cache + AOT ABI...");

    // 1. Engram layout + CP2 24-row AVX2+F16C decode latency check
    let layout = EngramLayout::default_dsv41();
    println!(
        "  [engram] default layout: layers={:?}, num_embeddings={:?}, hash_cols={}",
        layout.layer_ids,
        layout.num_embeddings,
        layout.n_hash_cols()
    );
    let tlut = [[0.5f32, -0.5f32]; 512];
    let stbl = Cp2StateTable::from_tlut(&tlut);
    let raw_24 = vec![0x3Cu8; 24 * CP2_ROW_BYTES];
    let mut out_f16 = vec![0u16; 24 * CP2_D];
    let t0 = Instant::now();
    for _ in 0..1000 {
        stbl.decode_rows_f16(&raw_24, &mut out_f16)?;
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;
    println!(
        "  [engram] cp2_decode_rows_f16(24 rows -> f16[6144]): {:.2} us/call",
        us
    );

    let tm = EngramTokenMap::from_vec((0..64).collect(), 64, 2);
    let mut hs = NgramHashState::new(&tm, layout, 1, 16)?;
    let h0 = hs.hash_single_token(10, 0, 0, true)?;
    assert_eq!(h0.len(), 48);

    // 2. Variable-K DSV41EXP + 3-tier cache round-trip
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("dsv41_selftest_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

    let cache_res = (|| -> Result<(), String> {
        let bin_path = dir.join("experts.bin");
        let k2s = [(2, 2, 2), (3, 3, 3), (4, 4, 4), (3, 4, 5)];
        let mut entries = Vec::new();
        let mut cur_off = 0u64;
        let mut max_blob = 0u32;
        {
            let mut f = File::create(&bin_path).map_err(|e| e.to_string())?;
            for (eid, &(k1, k3, k2)) in k2s.iter().enumerate() {
                let lay = compute_expert_blob_layout(
                    k1,
                    k3,
                    k2,
                    128,
                    64,
                    IDX_SUB_ALIGN,
                    IDX_PAGE_SIZE,
                );
                max_blob = max_blob.max(lay.blob_bytes);
                let mut blob =
                    vec![(eid as u8).wrapping_mul(19).wrapping_add(1); lay.blob_bytes as usize];
                blob[0..4].copy_from_slice(&(eid as u32).to_le_bytes());
                f.write_all(&blob).map_err(|e| e.to_string())?;
                entries.push(ExpertIndexEntry {
                    file_offset: cur_off,
                    blob_bytes: lay.blob_bytes,
                    raw_bytes: lay.raw_bytes,
                    off_w1_trellis: lay.off_w1_trellis,
                    off_w3_trellis: lay.off_w3_trellis,
                    off_w2_trellis: lay.off_w2_trellis,
                    off_w1_suh: lay.off_w1_suh,
                    off_w1_svh: lay.off_w1_svh,
                    off_w3_suh: lay.off_w3_suh,
                    off_w3_svh: lay.off_w3_svh,
                    off_w2_suh: lay.off_w2_suh,
                    off_w2_svh: lay.off_w2_svh,
                    k2_w1: k1,
                    k2_w3: k3,
                    k2_w2: k2,
                    reserved_u8: 0,
                    layer_id: 0,
                    exp_id: eid as u32,
                });
                cur_off += lay.blob_bytes as u64;
            }
            f.sync_all().map_err(|e| e.to_string())?;
        }
        let hdr = ExpertIndexHeader {
            magic: *IDX_MAGIC,
            version: IDX_VERSION,
            flags: FLAG_ROUTED,
            num_layers: 1,
            experts_per_layer: k2s.len() as u32,
            hidden_size: 128,
            inter_size: 64,
            page_size: IDX_PAGE_SIZE,
            sub_align: IDX_SUB_ALIGN,
            entry_bytes: IDX_ENTRY_BYTES as u32,
            mul1: DEFAULT_MUL1,
            max_blob_bytes: max_blob,
            reserved: 0,
            total_bin_bytes: cur_off,
        };
        let idx = ExpertIndex::from_parts(hdr, entries)?;
        let streamer = NvmeExpertStreamer::open_variable(&bin_path, 4, false)?;
        let cfg = Dsv41CacheConfig {
            tier0_bytes: 0,
            tier1_bytes: (max_blob as usize) * 4,
            tier15_bytes: 0,
            bounce_slots_per_class: 2,
            max_size_classes: 3,
            promote_min_hits: 1,
            auto_promote_tier1: true,
            size_weight_power: 1.0,
            evict_guard_age: 0,
            ewma_half_life: 0.0,
            ewma_admit_ratio: 1.0,
        };
        let mut cache = Dsv41MoECache::new(
            cfg,
            idx,
            streamer,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )?;
        let mut plan = cache.plan_layer(0, &[0, 1, 2, 3])?;
        cache.wait_layer(&mut plan)?;
        cache.finish_layer(&mut plan)?;
        println!(
            "  [experts_idx] 3-tier variable-K cache OK (classes={}, t1_resident={}, nvme_read={} B)",
            cache.size_plan.num_classes(),
            cache.tier1_resident(),
            cache.stats.nvme_bytes_read
        );
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    let _ = (DEFAULT_HIDDEN_SIZE, DEFAULT_INTER_SIZE);
    cache_res?;

    // 3. Manifest + Runner ABI verification across all 114 `.hsaco` ELFs
    let aot_dir = aot_dir_opt.unwrap_or_else(|| Path::new(DEFAULT_AOT_DIR));
    if aot_dir.join("manifest.json").is_file() {
        let manifest = AotManifest::load(aot_dir)?;
        let checked = verify_manifest_kernarg_abi(&manifest)?;
        let bins = manifest.load_all_binaries()?;
        println!(
            "  [manifest+runner] {} AOT kernels verified (archs={:?}, abi_checked={}, elf_validated={}, 0 spills)",
            manifest.kernel_count(),
            manifest.archs,
            checked,
            bins.len()
        );
    } else {
        println!(
            "  [manifest+runner] skipped (manifest.json not found at {:?})",
            aot_dir
        );
    }
    Ok(())
}

struct CliArgs {
    self_test: bool,
    aot_dir: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    engram_dir: Option<PathBuf>,
    experts_bin: Option<PathBuf>,
    experts_idx: Option<PathBuf>,
    mirror_layer0: bool,
    max_seq_len: usize,
    vram_cache_mb: usize,
    ram_cache_mb: usize,
    cpu_cache_mb: usize,
    cache_gate_rank: Option<usize>,
    cache_gate_renorm: bool,
    cache_gate_weight: Option<f32>,
    cache_gate_min_cov: Option<f32>,
    cache_gate_min_layer: Option<usize>,
    cache_gate_peak_w: Option<f32>,
    prefill_min_cov: Option<f32>,
    size_power: Option<f64>,
    ewma_hl: Option<f32>,
    ewma_admit_ratio: Option<f32>,
    promote_min_hits: Option<u32>,
    evict_guard_age: Option<u32>,
    prefetch_max: Option<usize>,
    tau_turns_file: Option<PathBuf>,
    tau_turn_lo: usize,
    tau_turn_hi: usize,
    stdio_worker: bool,
    encode_tau_texts: Option<(PathBuf, PathBuf)>,
    tokenizer: Option<PathBuf>,
    prompt_text: Option<String>,
    chat_text: Option<String>,
    system_text: Option<String>,
    no_think: bool,
    stop_eos: bool,
    prompt_ids: Vec<u32>,
    decode_steps: usize,
    dspark: bool,
    dspark_min_conf: f32,
    tree: bool,
    tree_max_nodes: usize,
    sam: bool,
    no_ced: bool,
    no_igpu: bool,
    profile: bool,
    bench_dense: bool,
    temperature: f32,
    top_p: f32,
    seed: u64,
}

fn parse_prompt_ids(s: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let id: u32 = p
            .parse()
            .map_err(|_| format!("invalid token id '{}' in --prompt-ids", p))?;
        out.push(id);
    }
    if out.is_empty() {
        return Err("--prompt-ids must contain at least one token id".to_string());
    }
    Ok(out)
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    if raw.is_empty() || raw.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(None);
    }

    let mut cli = CliArgs {
        self_test: false,
        aot_dir: None,
        model_dir: None,
        engram_dir: None,
        experts_bin: None,
        experts_idx: None,
        mirror_layer0: false,
        max_seq_len: 4096,
        vram_cache_mb: 2350,
        ram_cache_mb: 9728,
        cpu_cache_mb: 0,
        cache_gate_rank: None,
        cache_gate_renorm: false,
        cache_gate_weight: None,
        cache_gate_min_cov: None,
        cache_gate_min_layer: None,
        cache_gate_peak_w: None,
        prefill_min_cov: None,
        size_power: None,
        ewma_hl: None,
        ewma_admit_ratio: None,
        promote_min_hits: None,
        evict_guard_age: None,
        prefetch_max: None,
        tau_turns_file: None,
        tau_turn_lo: 0,
        tau_turn_hi: usize::MAX,
        stdio_worker: false,
        encode_tau_texts: None,
        tokenizer: None,
        prompt_text: None,
        chat_text: None,
        system_text: None,
        no_think: false,
        stop_eos: false,
        prompt_ids: parse_prompt_ids(DEFAULT_PROMPT_IDS)?,
        decode_steps: 16,
        dspark: false,
        dspark_min_conf: 0.0,
        tree: false,
        tree_max_nodes: 6,
        sam: false,
        no_ced: false,
        no_igpu: false,
        profile: false,
        bench_dense: false,
        temperature: 0.0,
        top_p: 1.0,
        seed: 73501,
    };

    let mut i = 0usize;
    while i < raw.len() {
        let a = raw[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            raw.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {}", flag))
        };
        match a {
            "--self-test" => cli.self_test = true,
            "--aot-dir" => cli.aot_dir = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--model-dir" => cli.model_dir = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--engram-dir" => cli.engram_dir = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--experts-bin" => cli.experts_bin = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--experts-idx" => cli.experts_idx = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--mirror-layer0" => cli.mirror_layer0 = true,
            "--max-seq-len" => {
                cli.max_seq_len = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --max-seq-len".to_string())?;
            }
            "--vram-cache-mb" => {
                cli.vram_cache_mb = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --vram-cache-mb".to_string())?;
            }
            "--ram-cache-mb" => {
                cli.ram_cache_mb = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --ram-cache-mb".to_string())?;
            }
            "--cpu-cache-mb" => {
                cli.cpu_cache_mb = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --cpu-cache-mb".to_string())?;
            }
            "--cache-gate-rank" => {
                cli.cache_gate_rank = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --cache-gate-rank".to_string())?,
                );
            }
            "--cache-gate-renorm" => cli.cache_gate_renorm = true,
            "--cache-gate-weight" => {
                cli.cache_gate_weight = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --cache-gate-weight".to_string())?,
                );
            }
            "--cache-gate-min-cov" => {
                cli.cache_gate_min_cov = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --cache-gate-min-cov".to_string())?,
                );
            }
            "--cache-gate-min-layer" => {
                cli.cache_gate_min_layer = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --cache-gate-min-layer".to_string())?,
                );
            }
            "--cache-gate-peak-w" => {
                cli.cache_gate_peak_w = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --cache-gate-peak-w".to_string())?,
                );
            }
            "--prefill-min-cov" => {
                cli.prefill_min_cov = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --prefill-min-cov".to_string())?,
                );
            }
            "--size-power" => {
                cli.size_power = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --size-power".to_string())?,
                );
            }
            "--ewma-hl" => {
                cli.ewma_hl = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --ewma-hl".to_string())?,
                );
            }
            "--ewma-admit-ratio" => {
                cli.ewma_admit_ratio = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --ewma-admit-ratio".to_string())?,
                );
            }
            "--promote-min-hits" => {
                cli.promote_min_hits = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --promote-min-hits".to_string())?,
                );
            }
            "--evict-guard-age" => {
                cli.evict_guard_age = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --evict-guard-age".to_string())?,
                );
            }
            "--prefetch-max" => {
                cli.prefetch_max = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --prefetch-max".to_string())?,
                );
            }
            "--tau-turns-file" => {
                cli.tau_turns_file = Some(PathBuf::from(next_val(&mut i, a)?));
                cli.stop_eos = true;
            }
            "--tau-turns" => {
                let sp = next_val(&mut i, a)?;
                if let Some((lo_s, hi_s)) = sp.split_once("..=") {
                    cli.tau_turn_lo = lo_s.trim().parse().map_err(|_| "invalid --tau-turns")?;
                    cli.tau_turn_hi = hi_s.trim().parse().map_err(|_| "invalid --tau-turns")?;
                } else if let Some((lo_s, hi_s)) = sp.split_once("..") {
                    cli.tau_turn_lo = lo_s.trim().parse().map_err(|_| "invalid --tau-turns")?;
                    let hi: usize = hi_s.trim().parse().map_err(|_| "invalid --tau-turns")?;
                    cli.tau_turn_hi = hi.saturating_sub(1);
                } else if let Some((lo_s, hi_s)) = sp.split_once('-') {
                    cli.tau_turn_lo = lo_s.trim().parse().map_err(|_| "invalid --tau-turns")?;
                    cli.tau_turn_hi = hi_s.trim().parse().map_err(|_| "invalid --tau-turns")?;
                } else {
                    let v: usize = sp.trim().parse().map_err(|_| "invalid --tau-turns")?;
                    cli.tau_turn_lo = v;
                    cli.tau_turn_hi = v;
                }
            }
            "--stdio-worker" => {
                cli.stdio_worker = true;
                cli.stop_eos = true;
            }
            "--encode-tau-texts" => {
                let inp = PathBuf::from(next_val(&mut i, a)?);
                let outp = PathBuf::from(next_val(&mut i, a)?);
                cli.encode_tau_texts = Some((inp, outp));
            }
            "--tokenizer" => cli.tokenizer = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--prompt" => cli.prompt_text = Some(next_val(&mut i, a)?),
            "--chat" => {
                cli.chat_text = Some(next_val(&mut i, a)?);
                cli.stop_eos = true;
            }
            "--system" => cli.system_text = Some(next_val(&mut i, a)?),
            "--no-think" => cli.no_think = true,
            "--stop-eos" => cli.stop_eos = true,
            "--prompt-ids" => cli.prompt_ids = parse_prompt_ids(&next_val(&mut i, a)?)?,
            "--decode-steps" => {
                cli.decode_steps = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --decode-steps".to_string())?;
            }
            "--dspark" => cli.dspark = true,
            "--dspark-min-conf" => {
                cli.dspark_min_conf = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --dspark-min-conf".to_string())?;
            }
            "--tree" => cli.tree = true,
            "--tree-max-nodes" => {
                cli.tree_max_nodes = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --tree-max-nodes".to_string())?;
            }
            "--sam" => cli.sam = true,
            "--no-ced" => cli.no_ced = true,
            "--no-igpu" => cli.no_igpu = true,
            "--profile" => cli.profile = true,
            "--bench-dense" => cli.bench_dense = true,
            "--temperature" => {
                cli.temperature = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --temperature".to_string())?;
            }
            "--top-p" => {
                cli.top_p = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --top-p".to_string())?;
            }
            "--seed" => {
                cli.seed = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --seed".to_string())?;
            }
            other => return Err(format!("unknown argument '{}' (use --help)", other)),
        }
        i += 1;
    }

    Ok(Some(cli))
}

fn hit_pct(n: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        (n as f64) * 100.0 / (total as f64)
    }
}

fn format_profile_lines(label: &str, p: &ProfileStats, divisor: f64) -> (String, Option<String>) {
    let d = divisor.max(1.0);
    let grp_ratio = |slots: u64, grps: u64| -> f64 {
        if grps == 0 {
            0.0
        } else {
            (slots as f64) / (grps as f64)
        }
    };
    let main_line = format!(
        "[PROFILE {}] mhc={:.2} qkv={:.2} csa2_idx_attn={:.2} wo={:.2} router={:.2} \
         shared={:.2} moe_t0={:.2} moe_t1={:.2} nvme={:.2} lm_head={:.2} cpu={:.2} engram={:.2} ms | \
         moe_grp t0={}/{} ({:.2}x) t1={}/{} ({:.2}x)",
        label,
        p.mhc_ms / d,
        p.qkv_ms / d,
        p.csa2_idx_attn_ms / d,
        p.wo_ms / d,
        p.router_ms / d,
        p.shared_ms / d,
        p.moe_t0_ms / d,
        p.moe_t1_ms / d,
        p.nvme_ms / d,
        p.lm_head_ms / d,
        p.cpu_prep_ms / d,
        p.engram_ms / d,
        p.moe_slots_t0,
        p.moe_groups_t0,
        grp_ratio(p.moe_slots_t0, p.moe_groups_t0),
        p.moe_slots_t1,
        p.moe_groups_t1,
        grp_ratio(p.moe_slots_t1, p.moe_groups_t1),
    );
    let dspark_line = if p.mtp_dense_ms > 0.0 || p.mtp_moe_ms > 0.0 || p.markov_ms > 0.0 {
        Some(format!(
            "[PROFILE {} DSPARK] mtp_dense={:.2} mtp_moe={:.2} mtp_lm_head={:.2} markov={:.2} ms",
            label,
            p.mtp_dense_ms / d,
            p.mtp_moe_ms / d,
            p.mtp_lm_head_ms / d,
            p.markov_ms / d,
        ))
    } else {
        None
    };
    (main_line, dspark_line)
}

fn print_profile(label: &str, p: &ProfileStats, divisor: f64) {
    let (l1, l2) = format_profile_lines(label, p, divisor);
    println!("{}", l1);
    if let Some(s) = l2 {
        println!("{}", s);
    }
}

fn eprint_profile(label: &str, p: &ProfileStats, divisor: f64) {
    let (l1, l2) = format_profile_lines(label, p, divisor);
    eprintln!("{}", l1);
    if let Some(s) = l2 {
        eprintln!("{}", s);
    }
}

fn run_inference(cli: CliArgs) -> Result<(), String> {
    let aot_dir = cli
        .aot_dir
        .ok_or_else(|| "missing required --aot-dir <dir>".to_string())?;
    let model_dir = cli
        .model_dir
        .ok_or_else(|| "missing required --model-dir <dir>".to_string())?;

    // Optional tokenizer load (explicit --tokenizer or auto-detected <model_dir>/tokenizer.json)
    let tok_path = cli.tokenizer.clone().or_else(|| {
        let p = model_dir.join("tokenizer.json");
        if p.is_file() { Some(p) } else { None }
    });
    let tokenizer = if let Some(ref tp) = tok_path {
        Some(Dsv41Tokenizer::from_file(tp)?)
    } else {
        None
    };

    let prompt_ids: Vec<u32> = if let Some(ref chat) = cli.chat_text {
        let tok = tokenizer
            .as_ref()
            .ok_or_else(|| "--chat requires tokenizer.json (pass --tokenizer <path>)".to_string())?;
        tok.encode_chat(chat, cli.system_text.as_deref(), !cli.no_think)
    } else if let Some(ref ptxt) = cli.prompt_text {
        let tok = tokenizer
            .as_ref()
            .ok_or_else(|| "--prompt requires tokenizer.json (pass --tokenizer <path>)".to_string())?;
        tok.encode(ptxt, true)
    } else {
        cli.prompt_ids.clone()
    };

    if let Some(v) = cli.cache_gate_rank {
        env::set_var("DSV41_CACHE_GATE_RANK", v.to_string());
    }
    if cli.cache_gate_renorm {
        env::set_var("DSV41_CACHE_GATE_RENORM", "1");
    }
    if let Some(v) = cli.cache_gate_weight {
        env::set_var("DSV41_CACHE_GATE_WEIGHT", v.to_string());
    }
    if let Some(v) = cli.cache_gate_min_cov {
        env::set_var("DSV41_CACHE_GATE_MIN_COV", v.to_string());
    }
    if let Some(v) = cli.cache_gate_min_layer {
        env::set_var("DSV41_CACHE_GATE_MIN_LAYER", v.to_string());
    }
    if let Some(v) = cli.cache_gate_peak_w {
        env::set_var("DSV41_CACHE_GATE_PEAK_W", v.to_string());
    }
    if let Some(v) = cli.prefill_min_cov {
        env::set_var("DSV41_PREFILL_MIN_COV", v.to_string());
    }
    if let Some(v) = cli.size_power {
        env::set_var("DSV41_SIZE_POWER", v.to_string());
    }
    if let Some(v) = cli.ewma_hl {
        env::set_var("DSV41_EWMA_HL", v.to_string());
    }
    if let Some(v) = cli.ewma_admit_ratio {
        env::set_var("DSV41_EWMA_ADMIT_RATIO", v.to_string());
    }
    if let Some(v) = cli.promote_min_hits {
        env::set_var("DSV41_PROMOTE_MIN_HITS", v.to_string());
    }
    if let Some(v) = cli.evict_guard_age {
        env::set_var("DSV41_EVICT_GUARD_AGE", v.to_string());
    }
    if let Some(v) = cli.prefetch_max {
        env::set_var("DSV41_PREFETCH_MAX", v.to_string());
    }

    let opts = EngineLoadOptions {
        aot_dir,
        model_dir,
        engram_dir: cli.engram_dir,
        experts_bin: cli.experts_bin,
        experts_idx: cli.experts_idx,
        mirror_layer0: cli.mirror_layer0,
        max_seq_len: cli.max_seq_len,
        vram_cache_mb: cli.vram_cache_mb,
        ram_cache_mb: cli.ram_cache_mb,
        cpu_cache_mb: cli.cpu_cache_mb,
        enable_dspark: cli.dspark,
        enable_sam: cli.sam,
        enable_tree: cli.tree,
        tree_max_nodes: cli.tree_max_nodes,
        dspark_min_conf: cli.dspark_min_conf,
        no_ced: cli.no_ced,
        no_igpu: cli.no_igpu,
        enable_profile: cli.profile,
        temperature: cli.temperature,
        top_p: cli.top_p,
        seed: cli.seed,
    };

    let mut engine = Dsv41Engine::load(&opts)?;
    let ls = &engine.load_summary;
    let gib = (ls.gpu_weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    println!(
        "[LOAD] {:.2}s | gpu0={} gpu1={} | EXL3={} native={} ({:.3} GiB VRAM) | \
         MoE cache: vram={} (preloaded={}) ram={} cpu={} | mtp={} (preloaded={}) | engram={} | ced={}",
        ls.load_secs,
        ls.gpu0_arch,
        ls.gpu1_arch.as_deref().unwrap_or("OFF"),
        ls.exl3_mats,
        ls.native_tensors,
        gib,
        ls.vram_cache_experts,
        ls.vram_preloaded,
        ls.ram_cache_experts,
        ls.cpu_cache_experts,
        if ls.mtp_loaded { "ON" } else { "OFF" },
        ls.mtp_preloaded,
        if ls.engram_enabled { "CP2" } else { "OFF" },
        if cli.no_ced { "OFF" } else { "ON" },
    );

    // 0a. Persistent stdio JSON-line worker mode (`--stdio-worker`) for real dpc/tau CLI via OpenAI server
    if cli.stdio_worker {
        use std::io::BufRead;
        let tok = tokenizer
            .as_ref()
            .ok_or_else(|| "--stdio-worker requires tokenizer.json".to_string())?;
        let use_spec = cli.dspark || cli.sam;
        println!("READY");
        let _ = std::io::stdout().flush();

        let escape_json = |s: &str| -> String {
            let mut out = String::with_capacity(s.len() + 8);
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out
        };
        let decode_hex = |hex: &str| -> Result<String, String> {
            let b = hex.as_bytes();
            if b.len() % 2 != 0 {
                return Err("odd hex length".to_string());
            }
            let mut out = Vec::with_capacity(b.len() / 2);
            let hval = |c: u8| -> Result<u8, String> {
                match c {
                    b'0'..=b'9' => Ok(c - b'0'),
                    b'a'..=b'f' => Ok(c - b'a' + 10),
                    b'A'..=b'F' => Ok(c - b'A' + 10),
                    _ => Err(format!("invalid hex byte {}", c)),
                }
            };
            for i in (0..b.len()).step_by(2) {
                out.push((hval(b[i])? << 4) | hval(b[i + 1])?);
            }
            String::from_utf8(out).map_err(|e| format!("utf8 decode: {}", e))
        };

        let stdin = std::io::stdin();
        let mut stdout = std::io::stdout();
        let mut worker_turn = 0usize;
        let mut worker_agg_pp_prof = ProfileStats::default();
        let mut worker_agg_dec_prof = ProfileStats::default();
        let mut worker_agg_dec_steps = 0usize;
        for line_res in stdin.lock().lines() {
            let line = line_res.map_err(|e| format!("stdin read: {}", e))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            // Wire protocol: `<max_tokens>\t<hex_utf8_prompt>[\t<temp>\t<top_p>\t<seed>]`
            let parts: Vec<&str> = trimmed.split('\t').collect();
            if parts.len() < 2 {
                let _ = writeln!(stdout, "{{\"error\":\"expected max_tokens\\\\thex_prompt\"}}");
                let _ = stdout.flush();
                continue;
            }
            let max_tokens: usize = parts[0].trim().parse().unwrap_or(1024).max(1);
            let hex_prompt = parts[1];
            if parts.len() >= 5 {
                let req_temp: f32 = parts[2].trim().parse().unwrap_or(cli.temperature);
                let req_top_p: f32 = parts[3].trim().parse().unwrap_or(cli.top_p);
                let req_seed: u64 = parts[4].trim().parse().unwrap_or(cli.seed.wrapping_add(worker_turn as u64));
                engine.set_sampling(req_temp, req_top_p, req_seed);
            }
            let prompt_text = match decode_hex(hex_prompt.trim()) {
                Ok(s) => s,
                Err(e) => {
                    let _ = writeln!(stdout, "{{\"error\":\"{}\"}}", escape_json(&e));
                    let _ = stdout.flush();
                    continue;
                }
            };
            let prompt_ids = tok.encode(&prompt_text, true);
            let (st_pre_pp, mtp_pre_pp) = engine.cache_stats();
            let (pp, cached_toks, new_pp_toks) = match engine.prefill_incremental(&prompt_ids) {
                Ok(v) => v,
                Err(e) => {
                    let _ = writeln!(stdout, "{{\"error\":\"{}\"}}", escape_json(&e));
                    let _ = stdout.flush();
                    continue;
                }
            };
            let (st_post_pp, mtp_post_pp) = engine.cache_stats();
            if pp.nan_inf > 0 {
                let _ = writeln!(stdout, "{{\"error\":\"NaN/Inf in prefill\"}}");
                let _ = stdout.flush();
                continue;
            }
            let mut cur_tok = *pp.pred_tokens.first().unwrap_or(&EOS_TOKEN_ID);
            worker_turn += 1;
            {
                let pp_bytes = st_post_pp.nvme_bytes_read.saturating_sub(st_pre_pp.nvme_bytes_read);
                let pp_gib = (pp_bytes as f64) / 1073741824.0;
                let pp_eff = if pp.nvme_ms > 0.0 { pp_gib / (pp.nvme_ms / 1000.0) } else { 0.0 };
                let pf_sub = st_post_pp.prefetch_submitted.saturating_sub(st_pre_pp.prefetch_submitted);
                let pf_ad = st_post_pp.prefetch_adopted.saturating_sub(st_pre_pp.prefetch_adopted);
                let pf_wb = st_post_pp.prefetch_wasted_bytes.saturating_sub(st_pre_pp.prefetch_wasted_bytes);
                let pp_t0 = st_post_pp.tier0_hits.saturating_sub(st_pre_pp.tier0_hits);
                let pp_t1 = st_post_pp.tier1_hits.saturating_sub(st_pre_pp.tier1_hits);
                let pp_t2 = st_post_pp.tier2_misses.saturating_sub(st_pre_pp.tier2_misses);
                let _ = (mtp_pre_pp, mtp_post_pp);
                eprintln!(
                    "[XRAY_PP T{:02}] new={} nvme={:.2}GiB ({:.2}GiB/s) | dense={:.0}ms moe_gpu={:.0}ms nvme={:.0}ms | uniq_hit={:.1}% (t0={} t1={} t2={}) | pf={}/{} ({:.0}% waste={:.0}MiB)",
                    worker_turn,
                    new_pp_toks,
                    pp_gib,
                    pp_eff,
                    pp.dense_ms,
                    (pp.moe_ms - pp.nvme_ms).max(0.0),
                    pp.nvme_ms,
                    hit_pct(pp_t0 + pp_t1, pp_t0 + pp_t1 + pp_t2),
                    pp_t0,
                    pp_t1,
                    pp_t2,
                    pf_ad,
                    pf_sub,
                    hit_pct(pf_ad, pf_sub),
                    (pf_wb as f64) / 1048576.0,
                );
            }
            if cli.profile {
                worker_agg_pp_prof.add_assign(&pp.profile);
                eprint_profile(&format!("TAU_T{:02}_PP", worker_turn), &pp.profile, 1.0);
            }
            let mut turn_dec_prof = ProfileStats::default();
            let mut sd = StreamDecoder::new();
            let first_s = sd.push_token(tok, cur_tok, false);
            let _ = writeln!(stdout, "{{\"t\":{},\"s\":\"{}\"}}", cur_tok, escape_json(&first_s));
            let _ = stdout.flush();

            let mut gen_n = 1usize;
            let mut steps = 0usize;
            let mut sam_steps = 0usize;
            let mut dec_ms = 0.0f64;
            let mut dense_ms = 0.0f64;
            let mut moe_ms = 0.0f64;
            let mut nvme_ms = 0.0f64;
            let mut dspark_ms = 0.0f64;
            let mut t0 = 0u64;
            let mut t1 = 0u64;
            let mut t15 = 0u64;
            let mut t2 = 0u64;
            let mut b6_steps = 0usize;
            let mut b6_acc = 0usize;
            let mut b6_nvme_b = 0u64;
            let mut b6_nvme_ms = 0.0f64;
            let mut b7_steps = 0usize;
            let mut b7_acc = 0usize;
            let mut b7_nvme_b = 0u64;
            let mut b7_nvme_ms = 0.0f64;
            let mut hit_eos = cur_tok == EOS_TOKEN_ID || cur_tok == 128805;

            while !hit_eos && gen_n < max_tokens {
                let remaining = max_tokens - gen_n;
                steps += 1;
                if use_spec {
                    let (st_b, _) = engine.cache_stats();
                    let sr = match engine.speculative_decode_step(cur_tok, remaining) {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = writeln!(stdout, "{{\"error\":\"{}\"}}", escape_json(&e));
                            let _ = stdout.flush();
                            break;
                        }
                    };
                    let (st_a, _) = engine.cache_stats();
                    let step_nb = st_a.nvme_bytes_read.saturating_sub(st_b.nvme_bytes_read);
                    dec_ms += sr.dspark_ms + sr.verify_ms;
                    dense_ms += sr.dense_ms;
                    moe_ms += sr.moe_ms;
                    nvme_ms += sr.nvme_ms;
                    dspark_ms += sr.dspark_ms;
                    t0 += sr.t0_hits;
                    t1 += sr.t1_hits;
                    t15 += sr.t15_hits;
                    t2 += sr.t2_misses;
                    turn_dec_prof.add_assign(&sr.profile);
                    if sr.used_sam {
                        sam_steps += 1;
                    }
                    let n_acc = sr.accepted_tokens.len().min(remaining);
                    if sr.draft_len + 1 <= 6 {
                        b6_steps += 1;
                        b6_acc += n_acc;
                        b6_nvme_b += step_nb;
                        b6_nvme_ms += sr.nvme_ms;
                    } else {
                        b7_steps += 1;
                        b7_acc += n_acc;
                        b7_nvme_b += step_nb;
                        b7_nvme_ms += sr.nvme_ms;
                    }
                    for &tid in sr.accepted_tokens.iter().take(n_acc) {
                        cur_tok = tid;
                        gen_n += 1;
                        let s = sd.push_token(tok, tid, false);
                        let _ = writeln!(stdout, "{{\"t\":{},\"s\":\"{}\"}}", tid, escape_json(&s));
                        if tid == EOS_TOKEN_ID || tid == 128805 {
                            hit_eos = true;
                            break;
                        }
                    }
                    let _ = stdout.flush();
                } else {
                    let dr = match engine.decode_one(cur_tok) {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = writeln!(stdout, "{{\"error\":\"{}\"}}", escape_json(&e));
                            let _ = stdout.flush();
                            break;
                        }
                    };
                    let tid = *dr.pred_tokens.first().unwrap_or(&EOS_TOKEN_ID);
                    dec_ms += dr.total_ms;
                    dense_ms += dr.dense_ms;
                    moe_ms += dr.moe_ms;
                    nvme_ms += dr.nvme_ms;
                    t0 += dr.t0_hits;
                    t1 += dr.t1_hits;
                    t15 += dr.t15_hits;
                    t2 += dr.t2_misses;
                    turn_dec_prof.add_assign(&dr.profile);
                    cur_tok = tid;
                    gen_n += 1;
                    let s = sd.push_token(tok, tid, false);
                    let _ = writeln!(stdout, "{{\"t\":{},\"s\":\"{}\"}}", tid, escape_json(&s));
                    let _ = stdout.flush();
                    if tid == EOS_TOKEN_ID || tid == 128805 {
                        hit_eos = true;
                    }
                }
            }
            let rem_s = sd.flush();
            if !rem_s.is_empty() {
                let _ = writeln!(stdout, "{{\"t\":-1,\"s\":\"{}\"}}", escape_json(&rem_s));
            }
            let tot_e = t0 + t1 + t15 + t2;
            let rv = hit_pct(t0 + t1 + t15, tot_e);
            let t0p = hit_pct(t0, tot_e);
            let acc = if steps > 0 {
                gen_n.saturating_sub(1) as f64 / steps as f64
            } else {
                0.0
            };
            let n_st = steps.max(1) as f64;
            {
                let (st_end, mtp_end) = engine.cache_stats();
                let d_bytes = st_end.nvme_bytes_read.saturating_sub(st_post_pp.nvme_bytes_read);
                let d_dem = st_end.nvme_bytes_demand.saturating_sub(st_post_pp.nvme_bytes_demand);
                let d_pf = st_end.nvme_bytes_prefetch.saturating_sub(st_post_pp.nvme_bytes_prefetch);
                let d_mib_st = (d_bytes as f64) / 1048576.0 / n_st;
                let d_eff = if nvme_ms > 0.0 {
                    ((d_bytes as f64) / 1073741824.0) / (nvme_ms / 1000.0)
                } else {
                    0.0
                };
                let u_t0 = st_end.tier0_hits.saturating_sub(st_post_pp.tier0_hits);
                let u_t1 = st_end.tier1_hits.saturating_sub(st_post_pp.tier1_hits);
                let u_t2 = st_end.tier2_misses.saturating_sub(st_post_pp.tier2_misses);
                let pf_sub = st_end.prefetch_submitted.saturating_sub(st_post_pp.prefetch_submitted);
                let pf_ad = st_end.prefetch_adopted.saturating_sub(st_post_pp.prefetch_adopted);
                let pf_wb = st_end.prefetch_wasted_bytes.saturating_sub(st_post_pp.prefetch_wasted_bytes);
                let mtp_b = match (mtp_end, mtp_post_pp) {
                    (Some(a), Some(b)) => a.nvme_bytes_read.saturating_sub(b.nvme_bytes_read),
                    _ => 0,
                };
                let mh = [
                    st_end.layer_miss_hist[0].saturating_sub(st_post_pp.layer_miss_hist[0]),
                    st_end.layer_miss_hist[1].saturating_sub(st_post_pp.layer_miss_hist[1]),
                    st_end.layer_miss_hist[2].saturating_sub(st_post_pp.layer_miss_hist[2]),
                    st_end.layer_miss_hist[3].saturating_sub(st_post_pp.layer_miss_hist[3]),
                    st_end.layer_miss_hist[4].saturating_sub(st_post_pp.layer_miss_hist[4]),
                ];
                let b6_mb_tok = if b6_acc > 0 { (b6_nvme_b as f64) / 1048576.0 / (b6_acc as f64) } else { 0.0 };
                let b7_mb_tok = if b7_acc > 0 { (b7_nvme_b as f64) / 1048576.0 / (b7_acc as f64) } else { 0.0 };
                let _ = (b6_nvme_ms, b7_nvme_ms);
                eprintln!(
                    "[XRAY_DEC T{:02}] st={} nvme={:.0}MiB/st (dem={:.0} pf={:.0} eff={:.2}GiB/s) | uniq_RV={:.1}% (t0={} t1={} t2={}) | pf={}/{} ({:.0}% waste={:.0}MiB) | mtp={:.0}MiB | mh(0/1/2/3-4/5+)={}/{}/{}/{}/{} | T<=6:{}st acc={:.1} {:.0}MiB/tok | T>=7:{}st acc={:.1} {:.0}MiB/tok",
                    worker_turn,
                    steps,
                    d_mib_st,
                    (d_dem as f64) / 1048576.0 / n_st,
                    (d_pf as f64) / 1048576.0 / n_st,
                    d_eff,
                    hit_pct(u_t0 + u_t1, u_t0 + u_t1 + u_t2),
                    u_t0,
                    u_t1,
                    u_t2,
                    pf_ad,
                    pf_sub,
                    hit_pct(pf_ad, pf_sub),
                    (pf_wb as f64) / 1048576.0,
                    (mtp_b as f64) / 1048576.0,
                    mh[0], mh[1], mh[2], mh[3], mh[4],
                    b6_steps,
                    if b6_steps > 0 { b6_acc as f64 / b6_steps as f64 } else { 0.0 },
                    b6_mb_tok,
                    b7_steps,
                    if b7_steps > 0 { b7_acc as f64 / b7_steps as f64 } else { 0.0 },
                    b7_mb_tok,
                );
                if worker_turn % 4 == 0 {
                    let mut layers: Vec<(usize, u64, u64, u64)> = (0..40)
                        .map(|l| (l, st_end.per_layer_misses[l], st_end.per_layer_nvme_bytes[l], st_end.per_layer_unique_reqs[l]))
                        .collect();
                    layers.sort_by(|a, b| b.2.cmp(&a.2));
                    let top8: Vec<String> = layers.iter().take(8).map(|&(l, m, b, r)| {
                        format!("L{}:{}m/{:.0}M({:.0}%)", l, m, (b as f64) / 1048576.0, hit_pct(r.saturating_sub(m), r))
                    }).collect();
                    let bot4: Vec<String> = layers.iter().rev().take(4).map(|&(l, m, b, r)| {
                        format!("L{}:{}m/{:.0}M({:.0}%)", l, m, (b as f64) / 1048576.0, hit_pct(r.saturating_sub(m), r))
                    }).collect();
                    eprintln!("[XRAY_LAYERS T{:02}] HOT=[{}] | COLD=[{}]", worker_turn, top8.join(" "), bot4.join(" "));
                }
            }
            if cli.profile && steps > 0 {
                worker_agg_dec_prof.add_assign(&turn_dec_prof);
                worker_agg_dec_steps += steps;
                eprint_profile(&format!("TAU_T{:02}_DEC_AVG", worker_turn), &turn_dec_prof, n_st);
                eprint_profile(
                    "TAU_CUM_DEC_AVG",
                    &worker_agg_dec_prof,
                    worker_agg_dec_steps.max(1) as f64,
                );
                eprint_profile("TAU_CUM_PP_TOT", &worker_agg_pp_prof, 1.0);
            }
            let _ = writeln!(
                stdout,
                "{{\"done\":true,\"prompt\":{},\"cached\":{},\"new_pp\":{},\"prefill_s\":{:.4},\"gen\":{},\"steps\":{},\"decode_s\":{:.4},\"acc\":{:.3},\"sam\":{},\"rv\":{:.2},\"t0\":{:.2},\"dense_ms\":{:.2},\"moe_gpu_ms\":{:.2},\"nvme_ms\":{:.2},\"dspark_ms\":{:.2},\"pp_dense_ms\":{:.1},\"pp_nvme_ms\":{:.1}}}",
                prompt_ids.len(),
                cached_toks,
                new_pp_toks,
                pp.total_ms / 1000.0,
                gen_n,
                steps,
                dec_ms / 1000.0,
                acc,
                sam_steps,
                rv,
                t0p,
                dense_ms / n_st,
                (moe_ms - nvme_ms).max(0.0) / n_st,
                nvme_ms / n_st,
                dspark_ms / n_st,
                pp.dense_ms,
                pp.nvme_ms,
            );
            let _ = stdout.flush();
        }
        return Ok(());
    }

    // 0. Multi-turn Tau Agentic Replay mode (`--tau-turns-file`)
    if let Some(ref tau_path) = cli.tau_turns_file {
        let txt = fs::read_to_string(tau_path)
            .map_err(|e| format!("failed to read tau turns '{}': {}", tau_path.display(), e))?;
        let mut turns: Vec<(usize, Vec<u32>)> = Vec::new();
        for line in txt.lines() {
            let s = line.trim();
            if s.is_empty() {
                continue;
            }
            if let Some((t_s, csv)) = s.split_once('\t') {
                let tidx: usize = t_s.trim().parse().unwrap_or(turns.len());
                if tidx < cli.tau_turn_lo || tidx > cli.tau_turn_hi {
                    continue;
                }
                let ids: Vec<u32> = csv
                    .split(',')
                    .filter(|x| !x.trim().is_empty())
                    .map(|x| x.trim().parse::<u32>().unwrap_or(1))
                    .collect();
                if !ids.is_empty() {
                    turns.push((tidx, ids));
                }
            }
        }
        println!(
            "\n[dsv41-rs TAU REPLAY] turns={} ({}..={}) | max_tok={} | dspark={} min_conf={:.2} sam={} tree={} | gate_rank={} renorm={}",
            turns.len(),
            turns.first().map(|x| x.0).unwrap_or(0),
            turns.last().map(|x| x.0).unwrap_or(0),
            cli.decode_steps,
            cli.dspark,
            cli.dspark_min_conf,
            cli.sam,
            cli.tree,
            env::var("DSV41_CACHE_GATE_RANK").unwrap_or_else(|_| "6".to_string()),
            env::var("DSV41_CACHE_GATE_RENORM").unwrap_or_else(|_| "0".to_string()),
        );
        let use_spec = cli.dspark || cli.sam;
        let mut tot_prompt = 0usize;
        let mut tot_cached = 0usize;
        let mut tot_new_pp = 0usize;
        let mut tot_gen = 0usize;
        let mut tot_steps = 0usize;
        let mut tot_pp_ms = 0.0f64;
        let mut tot_dec_ms = 0.0f64;
        let tot_nan = 0usize;
        let mut wall_tg_list: Vec<f64> = Vec::new();
        let mut steady_tg_list: Vec<f64> = Vec::new();
        let mut acc_list: Vec<f64> = Vec::new();
        let mut rv_list: Vec<f64> = Vec::new();
        let mut t0_list: Vec<f64> = Vec::new();
        let mut agg_tau_prof = ProfileStats::default();
        let mut agg_tau_steps = 0usize;

        for (tidx, ids) in &turns {
            let (pp, cached_toks, new_pp_toks) = engine.prefill_incremental(ids)?;
            if pp.nan_inf > 0 {
                return Err(format!("NaN/Inf in Tau turn {} prefill ({})", tidx, pp.nan_inf));
            }
            let pp_tps = if pp.total_ms > 0.0 {
                (new_pp_toks as f64) * 1000.0 / pp.total_ms
            } else {
                0.0
            };
            let mut cur_tok = *pp
                .pred_tokens
                .first()
                .ok_or_else(|| format!("Tau turn {} prefill produced no token", tidx))?;
            let mut gen_toks = vec![cur_tok];
            let mut turn_dec_ms = 0.0f64;
            let mut turn_dense_ms = 0.0f64;
            let mut turn_moe_ms = 0.0f64;
            let mut turn_nvme_ms = 0.0f64;
            let mut turn_dspark_ms = 0.0f64;
            let mut turn_t0 = 0u64;
            let mut turn_t1 = 0u64;
            let mut turn_t15 = 0u64;
            let mut turn_t2 = 0u64;
            let mut turn_steps = 0usize;
            let mut turn_sam = 0usize;
            let mut turn_produced = 0usize;
            let mut steady_ms = 0.0f64;
            let mut steady_toks = 0usize;
            let mut turn_prof = ProfileStats::default();

            while turn_produced < cli.decode_steps {
                let remaining = cli.decode_steps - turn_produced;
                turn_steps += 1;
                if use_spec {
                    let sr = engine.speculative_decode_step(cur_tok, remaining)?;
                    if sr.nan_inf > 0 {
                        return Err(format!("NaN/Inf in Tau turn {} step {}", tidx, turn_steps));
                    }
                    let step_ms = sr.dspark_ms + sr.verify_ms;
                    let n_acc = sr.accepted_tokens.len().min(remaining);
                    if turn_steps > 2 {
                        steady_ms += step_ms;
                        steady_toks += n_acc;
                    }
                    turn_dec_ms += step_ms;
                    turn_dense_ms += sr.dense_ms;
                    turn_moe_ms += sr.moe_ms;
                    turn_nvme_ms += sr.nvme_ms;
                    turn_dspark_ms += sr.dspark_ms;
                    turn_t0 += sr.t0_hits;
                    turn_t1 += sr.t1_hits;
                    turn_t15 += sr.t15_hits;
                    turn_t2 += sr.t2_misses;
                    if sr.used_sam {
                        turn_sam += 1;
                    }
                    turn_prof.add_assign(&sr.profile);
                    agg_tau_prof.add_assign(&sr.profile);
                    agg_tau_steps += 1;
                    let mut hit_eos = false;
                    for &t in sr.accepted_tokens.iter().take(n_acc) {
                        gen_toks.push(t);
                        cur_tok = t;
                        turn_produced += 1;
                        if cli.stop_eos && (t == EOS_TOKEN_ID || t == 128805) {
                            hit_eos = true;
                            break;
                        }
                    }
                    if hit_eos {
                        break;
                    }
                } else {
                    let dr = engine.decode_one(cur_tok)?;
                    if dr.nan_inf > 0 {
                        return Err(format!("NaN/Inf in Tau turn {} step {}", tidx, turn_steps));
                    }
                    let next_tok = *dr.pred_tokens.first().unwrap_or(&EOS_TOKEN_ID);
                    if turn_steps > 2 {
                        steady_ms += dr.total_ms;
                        steady_toks += 1;
                    }
                    turn_dec_ms += dr.total_ms;
                    turn_dense_ms += dr.dense_ms;
                    turn_moe_ms += dr.moe_ms;
                    turn_nvme_ms += dr.nvme_ms;
                    turn_t0 += dr.t0_hits;
                    turn_t1 += dr.t1_hits;
                    turn_t15 += dr.t15_hits;
                    turn_t2 += dr.t2_misses;
                    turn_prof.add_assign(&dr.profile);
                    agg_tau_prof.add_assign(&dr.profile);
                    agg_tau_steps += 1;
                    gen_toks.push(next_tok);
                    cur_tok = next_tok;
                    turn_produced += 1;
                    if cli.stop_eos && (next_tok == EOS_TOKEN_ID || next_tok == 128805) {
                        break;
                    }
                }
            }

            let wall_tg = if turn_dec_ms > 0.0 {
                (turn_produced as f64) * 1000.0 / turn_dec_ms
            } else {
                0.0
            };
            let steady_tg = if steady_ms > 0.0 {
                (steady_toks as f64) * 1000.0 / steady_ms
            } else {
                wall_tg
            };
            let mean_acc = if turn_steps > 0 {
                (turn_produced as f64) / (turn_steps as f64)
            } else {
                0.0
            };
            let tot_e = turn_t0 + turn_t1 + turn_t15 + turn_t2;
            let rv = hit_pct(turn_t0 + turn_t1 + turn_t15, tot_e);
            let t0p = hit_pct(turn_t0, tot_e);
            let n_st = turn_steps.max(1) as f64;
            println!(
                "[turn {:02}] prompt={:5} cached={:5} new_pp={:4} ttft={:6.0}ms pp={:5.1}t/s | gen={:3} steady_tg={:5.2}t/s wall_tg={:5.2}t/s | acc={:.2} sam={} | RV={:.1}% (T0={:.1}%) | dense={:.1}ms moe_gpu={:.1}ms nvme={:.1}ms dspark={:.1}ms",
                tidx,
                ids.len(),
                cached_toks,
                new_pp_toks,
                pp.total_ms,
                pp_tps,
                turn_produced,
                steady_tg,
                wall_tg,
                mean_acc,
                turn_sam,
                rv,
                t0p,
                turn_dense_ms / n_st,
                (turn_moe_ms - turn_nvme_ms).max(0.0) / n_st,
                turn_nvme_ms / n_st,
                turn_dspark_ms / n_st,
            );
            if cli.profile && turn_steps > 0 {
                print_profile(&format!("TURN {:02} PP", tidx), &pp.profile, 1.0);
                print_profile(&format!("TURN {:02} DEC", tidx), &turn_prof, n_st);
            }
            let _ = std::io::stdout().flush();
            if let Some(ref tok) = tokenizer {
                if env::var("DSV41_TAU_PRINT_TEXT").ok().as_deref() == Some("1") {
                    let mut sd = StreamDecoder::new();
                    let mut out_s = String::new();
                    for &id in &gen_toks {
                        out_s.push_str(&sd.push_token(tok, id, false));
                    }
                    out_s.push_str(&sd.flush());
                    let preview: String = out_s.replace('\n', "\\n").chars().take(180).collect();
                    println!("    [turn {:02} text] {}", tidx, preview);
                }
            }
            tot_prompt += ids.len();
            tot_cached += cached_toks;
            tot_new_pp += new_pp_toks;
            tot_gen += turn_produced;
            tot_steps += turn_steps;
            tot_pp_ms += pp.total_ms;
            tot_dec_ms += turn_dec_ms;
            if turn_produced >= 4 {
                wall_tg_list.push(wall_tg);
                steady_tg_list.push(steady_tg);
                acc_list.push(mean_acc);
                rv_list.push(rv);
                t0_list.push(t0p);
            }
        }

        let median = |v: &mut Vec<f64>| -> f64 {
            if v.is_empty() {
                return 0.0;
            }
            v.sort_by(|a, b| a.total_cmp(b));
            let m = v.len() / 2;
            if v.len() % 2 == 1 {
                v[m]
            } else {
                0.5 * (v[m - 1] + v[m])
            }
        };
        let agg_wall_tg = if tot_dec_ms > 0.0 {
            (tot_gen as f64) * 1000.0 / tot_dec_ms
        } else {
            0.0
        };
        let agg_acc = if tot_steps > 0 {
            (tot_gen as f64) / (tot_steps as f64)
        } else {
            0.0
        };
        let agg_pp = if tot_pp_ms > 0.0 {
            (tot_new_pp as f64) * 1000.0 / tot_pp_ms
        } else {
            0.0
        };
        println!(
            "\n[TAU SUMMARY] turns={} | prompt={} cached={} new_pp={} ({:.1} pp t/s) | gen={} tok in {:.2}s decode -> agg_wall_tg={:.2} t/s | agg_acc={:.2} | med_steady_tg={:.2} t/s | med_wall_tg={:.2} t/s | med_acc={:.2} | med_RV={:.1}% (T0={:.1}%) | total_wall={:.2}s | nan_inf={}",
            turns.len(),
            tot_prompt,
            tot_cached,
            tot_new_pp,
            agg_pp,
            tot_gen,
            tot_dec_ms / 1000.0,
            agg_wall_tg,
            agg_acc,
            median(&mut steady_tg_list),
            median(&mut wall_tg_list),
            median(&mut acc_list),
            median(&mut rv_list),
            median(&mut t0_list),
            (tot_pp_ms + tot_dec_ms) / 1000.0,
            tot_nan,
        );
        if cli.profile && agg_tau_steps > 0 {
            print_profile("TAU_DECODE_AVG", &agg_tau_prof, agg_tau_steps as f64);
        }
        return Ok(());
    }

    // 1. Prefill
    let pp = engine.prefill(&prompt_ids)?;
    let pp_len = prompt_ids.len();
    let pp_tps = if pp.total_ms > 0.0 {
        (pp_len as f64) * 1000.0 / pp.total_ms
    } else {
        0.0
    };
    let pp_tot_e = pp.t0_hits + pp.t1_hits + pp.t15_hits + pp.t2_misses;
    let mut cur_tok = *pp
        .pred_tokens
        .first()
        .ok_or_else(|| "prefill produced no output token".to_string())?;
    println!(
        "[PREFILL] S={} | {:.1} ms ({:.2} pp/s) | next_tok={} nan_inf={} | \
         dense_ms={:.1} moe_ms={:.1} nvme_ms={:.1} engram_ms={:.2} | \
         vram={:.1}% ram={:.1}% cpu={:.1}% nvme={:.1}%",
        pp_len,
        pp.total_ms,
        pp_tps,
        cur_tok,
        pp.nan_inf,
        pp.dense_ms,
        pp.moe_ms,
        pp.nvme_ms,
        pp.engram_ms,
        hit_pct(pp.t0_hits, pp_tot_e),
        hit_pct(pp.t1_hits, pp_tot_e),
        hit_pct(pp.t15_hits, pp_tot_e),
        hit_pct(pp.t2_misses, pp_tot_e),
    );
    if pp.nan_inf > 0 {
        return Err(format!("NaN/Inf detected in prefill logits ({})", pp.nan_inf));
    }
    if cli.profile {
        print_profile("PREFILL", &pp.profile, 1.0);
    }

    // 2. Decode loop (autoregressive or DSpark/SAM speculative)
    let mut generated = vec![cur_tok];
    let use_spec = cli.dspark || cli.sam;
    let mut total_dec_ms = 0.0f64;
    let mut total_dense_ms = 0.0f64;
    let mut total_moe_ms = 0.0f64;
    let mut total_nvme_ms = 0.0f64;
    let mut total_dspark_ms = 0.0f64;
    let mut total_t0 = 0u64;
    let mut total_t1 = 0u64;
    let mut total_t15 = 0u64;
    let mut total_t2 = 0u64;
    let mut total_nan = 0usize;
    let mut total_steps = 0usize;
    let mut produced_tokens = 0usize;
    let mut agg_prof = ProfileStats::default();

    while produced_tokens < cli.decode_steps {
        let remaining = cli.decode_steps - produced_tokens;
        let step_idx = total_steps;
        total_steps += 1;

        if use_spec {
            let sr = engine.speculative_decode_step(cur_tok, remaining)?;
            let step_ms = sr.dspark_ms + sr.verify_ms;
            let n_acc = sr.accepted_tokens.len().min(remaining);
            let step_tps = if step_ms > 0.0 {
                (n_acc as f64) * 1000.0 / step_ms
            } else {
                0.0
            };
            let tot_e = sr.t0_hits + sr.t1_hits + sr.t15_hits + sr.t2_misses;

            total_dec_ms += step_ms;
            total_dense_ms += sr.dense_ms;
            total_moe_ms += sr.moe_ms;
            total_nvme_ms += sr.nvme_ms;
            total_dspark_ms += sr.dspark_ms;
            total_t0 += sr.t0_hits;
            total_t1 += sr.t1_hits;
            total_t15 += sr.t15_hits;
            total_t2 += sr.t2_misses;
            total_nan += sr.nan_inf;
            agg_prof.add_assign(&sr.profile);

            let mut hit_eos = false;
            for &t in &sr.accepted_tokens[..n_acc] {
                generated.push(t);
                cur_tok = t;
                if cli.stop_eos && t == EOS_TOKEN_ID {
                    hit_eos = true;
                    break;
                }
            }
            produced_tokens += n_acc;

            println!(
                "[DECODE step={} pos={}] {:.1} ms ({:.2} t/s) | accept={}/{} sam={} toks={:?} nan_inf={} | \
                 dense_ms={:.1} moe_ms={:.1} nvme_ms={:.1} dspark_ms={:.1} | \
                 vram={:.1}% ram={:.1}% cpu={:.1}% nvme={:.1}%",
                step_idx,
                engine.cur_pos,
                step_ms,
                step_tps,
                n_acc,
                sr.draft_len + 1,
                if sr.used_sam { 1 } else { 0 },
                &sr.accepted_tokens[..n_acc],
                sr.nan_inf,
                sr.dense_ms,
                sr.moe_ms,
                sr.nvme_ms,
                sr.dspark_ms,
                hit_pct(sr.t0_hits, tot_e),
                hit_pct(sr.t1_hits, tot_e),
                hit_pct(sr.t15_hits, tot_e),
                hit_pct(sr.t2_misses, tot_e),
            );
            if sr.nan_inf > 0 {
                return Err(format!("NaN/Inf detected at decode step {}", step_idx));
            }
            if cli.profile {
                print_profile(&format!("STEP {}", step_idx), &sr.profile, 1.0);
            }
            if hit_eos {
                break;
            }
        } else {
            let dr = engine.decode_one(cur_tok)?;
            let next_tok = dr.pred_tokens[0];
            let step_tps = if dr.total_ms > 0.0 {
                1000.0 / dr.total_ms
            } else {
                0.0
            };
            let tot_e = dr.t0_hits + dr.t1_hits + dr.t15_hits + dr.t2_misses;

            total_dec_ms += dr.total_ms;
            total_dense_ms += dr.dense_ms;
            total_moe_ms += dr.moe_ms;
            total_nvme_ms += dr.nvme_ms;
            total_t0 += dr.t0_hits;
            total_t1 += dr.t1_hits;
            total_t15 += dr.t15_hits;
            total_t2 += dr.t2_misses;
            total_nan += dr.nan_inf;
            agg_prof.add_assign(&dr.profile);

            generated.push(next_tok);
            cur_tok = next_tok;
            produced_tokens += 1;

            println!(
                "[DECODE step={} pos={}] {:.1} ms ({:.2} t/s) | tok={} nan_inf={} | \
                 dense_ms={:.1} moe_ms={:.1} nvme_ms={:.1} dspark_ms=0.0 | \
                 vram={:.1}% ram={:.1}% cpu={:.1}% nvme={:.1}%",
                step_idx,
                engine.cur_pos,
                dr.total_ms,
                step_tps,
                next_tok,
                dr.nan_inf,
                dr.dense_ms,
                dr.moe_ms,
                dr.nvme_ms,
                hit_pct(dr.t0_hits, tot_e),
                hit_pct(dr.t1_hits, tot_e),
                hit_pct(dr.t15_hits, tot_e),
                hit_pct(dr.t2_misses, tot_e),
            );
            if dr.nan_inf > 0 {
                return Err(format!("NaN/Inf detected at decode step {}", step_idx));
            }
            if cli.profile {
                print_profile(&format!("STEP {}", step_idx), &dr.profile, 1.0);
            }
            if cli.stop_eos && next_tok == EOS_TOKEN_ID {
                break;
            }
        }
    }

    // 3. Aggregate decode summary
    let agg_tps = if total_dec_ms > 0.0 {
        (produced_tokens as f64) * 1000.0 / total_dec_ms
    } else {
        0.0
    };
    let agg_accept = if total_steps > 0 {
        (produced_tokens as f64) / (total_steps as f64)
    } else {
        0.0
    };
    let agg_e = total_t0 + total_t1 + total_t15 + total_t2;
    println!(
        "[SUMMARY] DECODE {:.2} t/s ({} tok / {} steps, accept_len={:.2}) | \
         total_ms={:.1} dense_ms={:.1} moe_ms={:.1} nvme_ms={:.1} dspark_ms={:.1} | \
         vram={:.1}% ram={:.1}% cpu={:.1}% nvme={:.1}% | nan_inf={}",
        agg_tps,
        produced_tokens,
        total_steps,
        agg_accept,
        total_dec_ms,
        total_dense_ms,
        total_moe_ms,
        total_nvme_ms,
        total_dspark_ms,
        hit_pct(total_t0, agg_e),
        hit_pct(total_t1, agg_e),
        hit_pct(total_t15, agg_e),
        hit_pct(total_t2, agg_e),
        total_nan,
    );
    println!("[TOKENS] {:?}", generated);
    if let Some(ref tok) = tokenizer {
        let mut sd = StreamDecoder::new();
        let mut text = String::new();
        for &id in &generated {
            text.push_str(&sd.push_token(tok, id, false));
        }
        text.push_str(&sd.flush());
        println!("[TEXT] {}", text);
    }
    if cli.profile && total_steps > 0 {
        print_profile("DECODE_AVG", &agg_prof, total_steps as f64);
    }
    Ok(())
}

fn run_bench_dense(aot_dir: &Path) -> Result<(), String> {
    let manifest = AotManifest::load(aot_dir)?;
    let mut runner = Dsv41Runner::open_with_options(&manifest, true)?;
    println!(
        "[bench-dense] AMD:0={} ({} GPUs active)",
        runner.gpu_arch(0),
        runner.num_gpus()
    );

    // 1. Raw GDDR6 STREAM (vec_add_f32 across 4 x 16 MiB = 64 MiB per array -> 192 MiB R+W, busts 32 MiB Infinity Cache!)
    {
        let n_elems = 16usize * 1024 * 1024 / 4; // 16 MiB f32
        let a = runner.alloc_vram(0, n_elems * 4 * 4)?;
        let b = runner.alloc_vram(0, n_elems * 4 * 4)?;
        let c = runner.alloc_vram(0, n_elems * 4 * 4)?;
        let stride = (n_elems * 4) as u64;
        for i in 0..8usize {
            let off = ((i % 4) as u64) * stride;
            runner.vec_add(0, VecAddKind::F32, c.va + off, a.va + off, b.va + off, n_elems)?;
        }
        runner.flush_and_wait(0)?;
        let iters = 64usize;
        let t0 = Instant::now();
        for i in 0..iters {
            let off = ((i % 4) as u64) * stride;
            runner.vec_add(0, VecAddKind::F32, c.va + off, a.va + off, b.va + off, n_elems)?;
        }
        runner.flush_and_wait(0)?;
        let dt = t0.elapsed().as_secs_f64();
        let bytes = (iters as f64) * (n_elems as f64) * 4.0 * 3.0;
        println!(
            "  RAW GDDR6 STREAM (vec_add_f32 192 MiB ring): {:.2} GB/s ({:.3} ms/16MiB*3)",
            bytes / dt / 1e9,
            dt * 1000.0 / (iters as f64)
        );
    }

    // Shared scratch buffers for dense projections
    let sk_part = runner.alloc_vram(0, 2 * 1024 * 1024)?;
    runner.set_sk_part_buf(sk_part.va, sk_part.size);
    let max_t = 16usize;
    let x_buf = runner.alloc_vram(0, max_t * 32768 * 2)?;
    let x_rot = runner.alloc_vram(0, max_t * 32768 * 2)?;
    let out_buf = runner.alloc_vram(0, max_t * 32768 * 2)?;
    let suh_buf = runner.alloc_vram(0, 32768 * 2)?;
    let svh_buf = runner.alloc_vram(0, 32768 * 2)?;
    let scores_buf = runner.alloc_vram(0, max_t * 512 * 4)?;
    let biased_buf = runner.alloc_vram(0, max_t * 512 * 4)?;
    let bias_buf = runner.alloc_vram(0, 512 * 4)?;
    let hc_mix = runner.alloc_vram(0, max_t * 24 * 4)?;
    let hc_pre = runner.alloc_vram(0, max_t * 4 * 4)?;
    let hc_post = runner.alloc_vram(0, max_t * 4 * 4)?;
    let hc_comb = runner.alloc_vram(0, max_t * 16 * 4)?;
    let hc_scale = runner.alloc_vram(0, 16)?;
    let hc_base = runner.alloc_vram(0, 24 * 4)?;

    // 4 rotated copies of 32 MiB weight pool (= 128 MiB >> 32 MiB Infinity Cache!)
    let slot_bytes = 32usize * 1024 * 1024;
    let n_slots = 4usize;
    let w_pool = runner.alloc_vram(0, slot_bytes * n_slots)?;

    // Build wo_a pointer tables for 4 rotated slots
    let mut woa_t_ptrs = Vec::with_capacity(n_slots);
    let mut woa_suh_ptrs = Vec::with_capacity(n_slots);
    let mut woa_svh_ptrs = Vec::with_capacity(n_slots);
    for s in 0..n_slots {
        let base = w_pool.va + (s * slot_bytes) as u64;
        let slice_b = 256u64 * 64 * 80 * 2; // 2,621,440 bytes
        let mut tp = runner.alloc_host_coherent_shared(8 * 8)?;
        let mut up = runner.alloc_host_coherent_shared(8 * 8)?;
        let mut vp = runner.alloc_host_coherent_shared(8 * 8)?;
        let t_arr: Vec<u64> = (0..8u64).map(|g| base + g * slice_b).collect();
        let u_arr: Vec<u64> = (0..8u64).map(|_| suh_buf.va).collect();
        let v_arr: Vec<u64> = (0..8u64).map(|_| svh_buf.va).collect();
        unsafe {
            tp.write_bytes(0, std::slice::from_raw_parts(t_arr.as_ptr() as *const u8, 64))?;
            up.write_bytes(0, std::slice::from_raw_parts(u_arr.as_ptr() as *const u8, 64))?;
            vp.write_bytes(0, std::slice::from_raw_parts(v_arr.as_ptr() as *const u8, 64))?;
        }
        woa_t_ptrs.push(tp);
        woa_suh_ptrs.push(up);
        woa_svh_ptrs.push(vp);
    }

    let tok_list = [1usize, 3, 6, 8, 12, 16];
    let iters = 40usize;

    // 2. wq_b (1280 -> 32768, k2=10, 26.2144 MB)
    println!("\n--- wq_b (1280->32768, k2=10, 26.21 MB/L = 1049 MB / 40L) ---");
    for &t in &tok_list {
        for i in 0..4usize {
            let wva = w_pool.va + ((i % n_slots) * slot_bytes) as u64;
            runner.exl3_linear(out_buf.va, x_buf.va, x_rot.va, wva, suh_buf.va, svh_buf.va, 10, 32768, 1280, t, true, true)?;
        }
        runner.flush_and_wait(0)?;
        let t0 = Instant::now();
        for i in 0..iters {
            let wva = w_pool.va + ((i % n_slots) * slot_bytes) as u64;
            runner.exl3_linear(out_buf.va, x_buf.va, x_rot.va, wva, suh_buf.va, svh_buf.va, 10, 32768, 1280, t, true, true)?;
        }
        runner.flush_and_wait(0)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let bw = 26.2144 / ms;
        println!("  T={:2}: {:.3} ms/L | x40={:5.2} ms | {:6.1} GB/s", t, ms, ms * 40.0, bw);
    }

    // 3. wo_b (8192 -> 5120, k2=10, 26.2144 MB)
    println!("\n--- wo_b (8192->5120, k2=10, 26.21 MB/L = 1049 MB / 40L) ---");
    for &t in &tok_list {
        for i in 0..4usize {
            let wva = w_pool.va + ((i % n_slots) * slot_bytes) as u64;
            runner.exl3_linear(out_buf.va, x_buf.va, x_rot.va, wva, suh_buf.va, svh_buf.va, 10, 5120, 8192, t, true, true)?;
        }
        runner.flush_and_wait(0)?;
        let t0 = Instant::now();
        for i in 0..iters {
            let wva = w_pool.va + ((i % n_slots) * slot_bytes) as u64;
            runner.exl3_linear(out_buf.va, x_buf.va, x_rot.va, wva, suh_buf.va, svh_buf.va, 10, 5120, 8192, t, true, true)?;
        }
        runner.flush_and_wait(0)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let bw = 26.2144 / ms;
        println!("  T={:2}: {:.3} ms/L | x40={:5.2} ms | {:6.1} GB/s", t, ms, ms * 40.0, bw);
    }

    // 4. wo_a grouped (8 x 4096 -> 1024, k2=10, 20.9715 MB)
    println!("\n--- wo_a grouped (8x 4096->1024, k2=10, 20.97 MB/L = 839 MB / 40L) ---");
    for &t in &tok_list {
        for i in 0..4usize {
            let s = i % n_slots;
            runner.wo_a_grouped_k10(out_buf.va, x_buf.va, woa_t_ptrs[s].va, woa_suh_ptrs[s].va, woa_svh_ptrs[s].va, t)?;
        }
        runner.flush_and_wait(0)?;
        let t0 = Instant::now();
        for i in 0..iters {
            let s = i % n_slots;
            runner.wo_a_grouped_k10(out_buf.va, x_buf.va, woa_t_ptrs[s].va, woa_suh_ptrs[s].va, woa_svh_ptrs[s].va, t)?;
        }
        runner.flush_and_wait(0)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let bw = 20.97152 / ms;
        println!("  T={:2}: {:.3} ms/L | x40={:5.2} ms | {:6.1} GB/s", t, ms, ms * 40.0, bw);
    }

    // 5. shared fused p1 (w1+w3+swiglu) + w2 (22.12 MB/L = 885 MB / 40L)
    println!("\n--- shared fused w1+w3+swiglu + w2 (22.12 MB/L = 885 MB / 40L) ---");
    for &t in &tok_list {
        for i in 0..4usize {
            let base = w_pool.va + ((i % n_slots) * slot_bytes) as u64;
            runner.shared_p1_fused_k10(x_rot.va, x_buf.va, base, suh_buf.va, svh_buf.va, base + 8_000_000, suh_buf.va, svh_buf.va, 2304, 5120, t, 7.0)?;
            runner.exl3_linear(out_buf.va, x_rot.va, x_rot.va, base + 16_000_000, suh_buf.va, svh_buf.va, 10, 5120, 2304, t, true, true)?;
        }
        runner.flush_and_wait(0)?;
        let t0 = Instant::now();
        for i in 0..iters {
            let base = w_pool.va + ((i % n_slots) * slot_bytes) as u64;
            runner.shared_p1_fused_k10(x_rot.va, x_buf.va, base, suh_buf.va, svh_buf.va, base + 8_000_000, suh_buf.va, svh_buf.va, 2304, 5120, t, 7.0)?;
            runner.exl3_linear(out_buf.va, x_rot.va, x_rot.va, base + 16_000_000, suh_buf.va, svh_buf.va, 10, 5120, 2304, t, true, true)?;
        }
        runner.flush_and_wait(0)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let bw = 22.1184 / ms;
        println!("  T={:2}: {:.3} ms/L | x40={:5.2} ms | {:6.1} GB/s", t, ms, ms * 40.0, bw);
    }

    // 6. hc_mixes_proj (20480 -> 24, f32 = 1.966 MB, x80 calls/step!)
    println!("\n--- hc_mixes_proj (20480->24, F32 1.97 MB/call = 157 MB / 80 calls) ---");
    for &t in &tok_list {
        for i in 0..8usize {
            let wva = w_pool.va + ((i % 32) * 2_097_152) as u64;
            runner.hc_mixes_proj(hc_mix.va, x_buf.va, wva, t, 20480, 24, 1e-6)?;
            runner.hc_split_sinkhorn(hc_pre.va, hc_post.va, hc_comb.va, hc_mix.va, hc_scale.va, hc_base.va, t)?;
        }
        runner.flush_and_wait(0)?;
        let it = 80usize;
        let t0 = Instant::now();
        for i in 0..it {
            let wva = w_pool.va + ((i % 32) * 2_097_152) as u64;
            runner.hc_mixes_proj(hc_mix.va, x_buf.va, wva, t, 20480, 24, 1e-6)?;
            runner.hc_split_sinkhorn(hc_pre.va, hc_post.va, hc_comb.va, hc_mix.va, hc_scale.va, hc_base.va, t)?;
        }
        runner.flush_and_wait(0)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (it as f64);
        let bw = 1.96608 / ms;
        println!("  T={:2}: {:.3} ms/call | x80={:5.2} ms | {:6.1} GB/s", t, ms, ms * 80.0, bw);
    }

    // 7. moe_gate_gemv_scores + topk (5120 -> 384, f32 = 7.864 MB, x40 calls/step!)
    println!("\n--- moe_gate_gemv_scores+topk (5120->384, F32 7.86 MB/L = 315 MB / 40L) ---");
    for &t in &tok_list {
        for i in 0..8usize {
            let wva = w_pool.va + ((i % 12) * 8_388_608) as u64;
            runner.moe_gate_sqrtsoftplus(hc_pre.va, hc_post.va, scores_buf.va, biased_buf.va, x_buf.va, wva, bias_buf.va, t, 384, 5120, 6, 1.0, 2.5)?;
        }
        runner.flush_and_wait(0)?;
        let t0 = Instant::now();
        for i in 0..iters {
            let wva = w_pool.va + ((i % 12) * 8_388_608) as u64;
            runner.moe_gate_sqrtsoftplus(hc_pre.va, hc_post.va, scores_buf.va, biased_buf.va, x_buf.va, wva, bias_buf.va, t, 384, 5120, 6, 1.0, 2.5)?;
        }
        runner.flush_and_wait(0)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let bw = 7.86432 / ms;
        println!("  T={:2}: {:.3} ms/L | x40={:5.2} ms | {:6.1} GB/s", t, ms, ms * 40.0, bw);
    }

    // 8. AMD:1 iGPU DDR5 STREAM + MoE GB/s (if present)
    if runner.has_gpu1() {
        println!("\n=== AMD:1 ({}) DDR5 STREAM & MoE BENCH ===", runner.gpu_arch(1));
        let n_elems = 16usize * 1024 * 1024 / 4; // 16 MiB f32
        let a1 = runner.alloc_host_cached_shared(n_elems * 4 * 2)?;
        let b1 = runner.alloc_host_cached_shared(n_elems * 4 * 2)?;
        let c1 = runner.alloc_host_cached_shared(n_elems * 4 * 2)?;
        let stride = (n_elems * 4) as u64;
        for i in 0..4usize {
            let off = ((i % 2) as u64) * stride;
            runner.vec_add(1, VecAddKind::F32, c1.va + off, a1.va + off, b1.va + off, n_elems)?;
        }
        runner.flush_and_wait(1)?;
        let iters1 = 16usize;
        let t0 = Instant::now();
        for i in 0..iters1 {
            let off = ((i % 2) as u64) * stride;
            runner.vec_add(1, VecAddKind::F32, c1.va + off, a1.va + off, b1.va + off, n_elems)?;
        }
        runner.flush_and_wait(1)?;
        let dt = t0.elapsed().as_secs_f64();
        let bytes = (iters1 as f64) * (n_elems as f64) * 4.0 * 3.0;
        println!(
            "  RAW iGPU DDR5 STREAM (vec_add_f32 96 MiB ring): {:.2} GB/s ({:.3} ms/16MiB*3)",
            bytes / dt / 1e9,
            dt * 1000.0 / (iters1 as f64)
        );

        // Benchmark packed MoE on AMD:1 across 16 distinct 6.9 MiB experts (110 MiB >> L2!)
        // k2 = 3 (1.5 bpw: w1/w3/w2 = 2.212 MB each = 6.64 MB/expert)
        let lay = compute_expert_blob_layout(
            3,
            3,
            3,
            DEFAULT_HIDDEN_SIZE,
            DEFAULT_INTER_SIZE,
            IDX_SUB_ALIGN,
            IDX_PAGE_SIZE,
        );
        let blob_sz = lay.blob_bytes as usize;
        let h_sz = DEFAULT_HIDDEN_SIZE as usize;
        let i_sz = DEFAULT_INTER_SIZE as usize;
        let n_exp = 16usize;
        let exp_pool = runner.alloc_host_cached_shared(blob_sz * n_exp)?;
        let mut x1 = runner.alloc_host_cached_shared(16 * h_sz * 2)?;
        x1.slice_mut()?.fill(0);
        let mid1 = runner.alloc_host_cached_shared(16 * 16 * i_sz * 2)?;
        let sout1 = runner.alloc_host_cached_shared(16 * 16 * h_sz * 4)?;
        let out1 = runner.alloc_host_cached_shared(16 * h_sz * 4)?;
        let mut bptrs = runner.alloc_host_coherent_shared(n_exp * 8)?;
        let mut metas = runner.alloc_host_coherent_shared(n_exp * std::mem::size_of::<ExpertIndexEntry>())?;
        let mut goff = runner.alloc_host_coherent_shared(n_exp * 4)?;
        let mut gcnt = runner.alloc_host_coherent_shared(n_exp * 4)?;
        let mut tidx = runner.alloc_host_coherent_shared(n_exp * 16 * 4)?;
        let mut sw = runner.alloc_host_coherent_shared(n_exp * 16 * 4)?;
        let mut smap = runner.alloc_host_coherent_shared(16 * 8 * 4)?;

        let ptrs_v: Vec<u64> = (0..n_exp).map(|e| exp_pool.va + (e * blob_sz) as u64).collect();
        let meta_entry = ExpertIndexEntry {
            file_offset: 0,
            blob_bytes: lay.blob_bytes,
            raw_bytes: lay.raw_bytes,
            off_w1_trellis: lay.off_w1_trellis,
            off_w3_trellis: lay.off_w3_trellis,
            off_w2_trellis: lay.off_w2_trellis,
            off_w1_suh: lay.off_w1_suh,
            off_w1_svh: lay.off_w1_svh,
            off_w3_suh: lay.off_w3_suh,
            off_w3_svh: lay.off_w3_svh,
            off_w2_suh: lay.off_w2_suh,
            off_w2_svh: lay.off_w2_svh,
            k2_w1: 3,
            k2_w3: 3,
            k2_w2: 3,
            reserved_u8: 0,
            layer_id: 0,
            exp_id: 0,
        };
        let metas_v = vec![meta_entry; n_exp];
        unsafe {
            bptrs.write_bytes(0, std::slice::from_raw_parts(ptrs_v.as_ptr() as *const u8, n_exp * 8))?;
            metas.write_bytes(0, std::slice::from_raw_parts(metas_v.as_ptr() as *const u8, n_exp * std::mem::size_of::<ExpertIndexEntry>()))?;
        }
        smap.write_i32_slice(&vec![0i32; 16 * 8])?;

        for &(label, grps, cnt_per_grp, use_nt, force_wmma) in &[
            ("c1   (1 grp,  T=1 miss)   ", 1usize, 1usize, false, false),
            ("c1   (4 grps, T=1)        ", 4usize, 1usize, false, false),
            ("c1   (16 grps, T=1)       ", 16usize, 1usize, false, false),
            ("c1   (16 grps, T=1, NT)   ", 16usize, 1usize, true, false),
            ("grp8 (16 grps, cnt=2)     ", 16usize, 2usize, false, false),
            ("grp8 (16 grps, cnt=3)     ", 16usize, 3usize, false, false),
            ("grp8 (16 grps, cnt=4)     ", 16usize, 4usize, false, false),
            ("grp8 (16 grps, cnt=6)     ", 16usize, 6usize, false, false),
            ("grp8 (16 grps, cnt=8)     ", 16usize, 8usize, false, false),
            ("wmma (16 grps, cnt=8)     ", 16usize, 8usize, false, true),
            ("wmma (16 grps, cnt=16)    ", 16usize, 16usize, false, true),
        ] {
            let offs_v: Vec<i32> = (0..grps).map(|g| (g * cnt_per_grp) as i32).collect();
            let cnts_v: Vec<i32> = vec![cnt_per_grp as i32; grps];
            let mut tidx_v = Vec::with_capacity(grps * cnt_per_grp);
            let mut sw_v = Vec::with_capacity(grps * cnt_per_grp);
            for _ in 0..grps {
                for t in 0..cnt_per_grp {
                    tidx_v.push(t as i32);
                    sw_v.push(1.0f32);
                }
            }
            goff.write_i32_slice(&offs_v)?;
            gcnt.write_i32_slice(&cnts_v)?;
            tidx.write_i32_slice(&tidx_v)?;
            unsafe {
                sw.write_bytes(0, std::slice::from_raw_parts(sw_v.as_ptr() as *const u8, sw_v.len() * 4))?;
            }
            let run_once = |r: &mut Dsv41Runner| -> Result<(), String> {
                if cnt_per_grp == 1 {
                    r.packed_moe_compact_c1_run(1, out1.va, mid1.va, sout1.va, x1.va, bptrs.va, metas.va, tidx.va, sw.va, smap.va, grps, 1, 1, h_sz, i_sz, use_nt)
                } else if cnt_per_grp <= 6 && !force_wmma {
                    r.packed_moe_grp6_run(1, out1.va, mid1.va, sout1.va, x1.va, bptrs.va, metas.va, goff.va, gcnt.va, tidx.va, sw.va, smap.va, grps, cnt_per_grp, 1, h_sz, i_sz, use_nt)
                } else {
                    r.packed_moe_grp_run(1, out1.va, mid1.va, sout1.va, x1.va, bptrs.va, metas.va, goff.va, gcnt.va, tidx.va, sw.va, smap.va, grps, cnt_per_grp, 1, h_sz, i_sz, use_nt)
                }
            };
            for _ in 0..2 {
                run_once(&mut runner)?;
            }
            runner.flush_and_wait(1)?;
            let it_m = if grps == 1 { 40usize } else { 10usize };
            let t0 = Instant::now();
            for _ in 0..it_m {
                run_once(&mut runner)?;
            }
            runner.flush_and_wait(1)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (it_m as f64);
            let bytes_read = (grps as f64) * (blob_sz as f64);
            println!(
                "  MoE k2=3 {}: {:.3} ms ({:.2} MB) | {:5.1} GB/s",
                label,
                ms,
                bytes_read / 1e6,
                bytes_read / (ms * 1e6)
            );
        }
    }

    Ok(())
}

fn main() {
    let cli = match parse_args() {
        Ok(Some(c)) => c,
        Ok(None) => return,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(2);
        }
    };

    if cli.bench_dense {
        let aot = cli
            .aot_dir
            .unwrap_or_else(|| PathBuf::from(DEFAULT_AOT_DIR));
        if let Err(e) = run_bench_dense(&aot) {
            eprintln!("bench-dense FAILED: {}", e);
            std::process::exit(1);
        }
        return;
    }

    if cli.self_test {
        if let Err(e) = run_self_test(cli.aot_dir.as_deref()) {
            eprintln!("self-test FAILED: {}", e);
            std::process::exit(1);
        }
        println!("[dsv41-rs --self-test] ALL PASSED!");
        return;
    }

    if let Some((ref inp, ref outp)) = cli.encode_tau_texts {
        let tok_path = cli
            .tokenizer
            .as_ref()
            .ok_or_else(|| "--encode-tau-texts requires --tokenizer <path>".to_string())
            .unwrap_or_else(|e| {
                eprintln!("error: {}", e);
                std::process::exit(2);
            });
        let tok = Dsv41Tokenizer::from_file(tok_path).unwrap_or_else(|e| {
            eprintln!("error loading tokenizer: {}", e);
            std::process::exit(1);
        });
        let raw = fs::read(inp).unwrap_or_else(|e| {
            eprintln!("error reading '{}': {}", inp.display(), e);
            std::process::exit(1);
        });
        let mut out_f = File::create(outp).unwrap_or_else(|e| {
            eprintln!("error creating '{}': {}", outp.display(), e);
            std::process::exit(1);
        });
        let mut n_turns = 0usize;
        for rec in raw.split(|&b| b == 0) {
            if rec.is_empty() {
                continue;
            }
            let s = std::str::from_utf8(rec).unwrap_or_else(|e| {
                eprintln!("invalid utf8 in tau record: {}", e);
                std::process::exit(1);
            });
            if let Some((tid_s, text)) = s.split_once('\t') {
                let ids = tok.encode(text, true);
                let csv: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
                writeln!(out_f, "{}\t{}", tid_s.trim(), csv.join(",")).unwrap();
                println!("  turn {:>2}: {} tokens", tid_s.trim(), ids.len());
                n_turns += 1;
            }
        }
        println!("[encode-tau-texts] wrote {} turns -> {}", n_turns, outp.display());
        return;
    }

    if let Err(e) = run_inference(cli) {
        eprintln!("[ERROR] {}", e);
        std::process::exit(1);
    }
}
