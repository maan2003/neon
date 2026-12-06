# neon

Zero-Python Rust HCQ/KFD/PM4/SDMA6 inference engine + `tinygrad` AOT graph exporter + custom RDNA3 Wave32 HIP kernels for **Qwen4-35B-A3B** (hybrid Gated DeltaNet + Sparse QSA + 256-expert MoE + Per-Layer Embeddings) on consumer AMD laptops.

## Target Hardware

- **Discrete GPU (`AMD:0`)**: AMD Radeon RX 7600S (`gfx1102`, 8 GB VRAM, ReBAR)
- **Integrated GPU (`AMD:1`)**: AMD Radeon 780M iGPU (`gfx1103`, shared unified system RAM)
- **Host Memory**: 14.84 GiB system RAM + NVMe SSD (`O_DIRECT` + `io_uring`)

## Verified Benchmarks

Full cold-start **tau 0.3.0** multi-turn coding benchmark (`seed=73501`, 32K context, lossless sampling `T=1.0, top_p=0.95, top_k=20`, thinking ON, **`23/23` `unittest` PASS**, `0` WARNs):

| Build / Quant | Weighted TG | Peak TG | Round | Prompt Processing (PP) | `tau 0.3.0` Wall | Cold Boot | Quality / Tests |
|---|---:|---:|---:|---:|---:|---:|---|
| `llama.cpp` baseline (`UD-IQ3_XXS`) | ~22 t/s | — | — | — | — | — | baseline |
| Python `qwen4-tg` baseline | — | — | — | — | 674.6s | — | `23/23` PASS |
| **`neon` GGUF `UD-IQ3_XXS` (`v11-hp4` / `v11-q4df-hp2`)** | **99.35 t/s** (`99.63 tot/s`) | **183.0 t/s** | **29.47 ms/rnd** | **993 / 1,181 t/s** | **95.3s** | — | `23/23` PASS, `0` WARNs |
| **`neon` EXL3 `3.65bpw_h5_ng8` (`v15-exl3`)** | **93.3–96.5 t/s** | **187.9 t/s** | **30.48 ms/rnd** | **1,293.5 t/s** raw 1K (`791.7 ms`) / **1,155.6 t/s** peak turn | **66.28s** (**10.2×** vs Python) | **13.4s** (`3,999` VRAM experts) | `-30%` KLD (`0.0630`), `23/23` PASS, `0` WARNs |

## Architecture

```
neon/
├── qwen4-rs/                      # Zero-dependency Rust KFD/PM4/SDMA6 AOT runtime & OpenAI HTTP server
├── qwen4-tg/                      # tinygrad AOT graph exporter + custom RDNA3 Wave32 HIP kernels
│   ├── exl3_model.py              # EXL3 (3.65bpw_h5_ng8) model builder & Hadamard/WMMA dispatch
│   ├── exl3_safetensors.py        # Direct EXL3 safetensors reader & PLE/MoE shard loader
│   ├── rdna3_exl3_kernels.py      # RDNA3 EXL3 kernels (m_tile=64 MoE WMMA, sk=4 dense decode, H_128)
│   ├── hotpatch_bundle_kernels.py # Universal <2s offline comgr .hsaco hot-patcher (EXL3, GGUF, DFlash-2)
│   ├── quantize_dflash_q4_1.py    # Zero-reexport DFlash-2 Q8_0 -> Q4_1 converter + kernel patcher
│   ├── hcq_lab/                   # Fused dense GEMV/WMMA, Hyper-Connections/RMSNorm, GDN, and tree kernels
│   └── dflash_lab/                # DFlash-2 speculative drafter kernels (linear + tree + Q4_1)
├── patches/
│   ├── TINYGRAD_BASE              # Exact upstream tinygrad remote + commit SHA
│   └── tinygrad.patch             # Minimal 9-file patch set (HCQ2, split copy lanes, RDNA3 LLM hooks)
└── scripts/
    └── setup_tinygrad.sh          # Clones exact upstream tinygrad SHA and applies patches/tinygrad.patch
```

### Key Subsystems

- **Zero-Python Rust HCQ Runtime & Daily-Driver Server (`qwen4-rs`)**:
  - Compiles offline with **zero external crate dependencies** (`67/67` unit tests passing).
  - Drives KFD queues directly via pre-encoded RDNA3 **PM4** compute IBs (SH register shadowing, gated `ACQUIRE_MEM`, `int_sel=3` internal signals) and **SDMA6** command rings.
  - **Lamport Vector-Clock (`vclock`) sync elision** (`optimize_manifest_ops`): provably sound transitive wait/signal/barrier elision across multi-GPU compute + SDMA queues.
  - **Async MoE cache overlap**: background `MoESwapWorker` + asynchronous `moe_prefill_swap` warmup overlapped behind speculative verify/draft rounds.
  - **`io_uring` (`QD=128`) + 32-thread `worker_pool` `O_DIRECT` NVMe PLE cache** (`ple.rs`) supporting both GGUF and EXL3 safetensors PLE layouts.
  - **Daily-driver OpenAI HTTP+SSE server (`server.rs`)**: `<1 µs` `MSG_PEEK` mid-stream `Ctrl-C` cancel keeping KV cache clean, `/health`, `prompt_tokens_details.cached_tokens`, concurrent request queuing, and 30s timeouts.
  - Built-in per-phase GPU dispatch profilers: `--profile-verify`, `--profile-draft`, `--profile-prefill`.
- **Full EXL3 (`3.65bpw_h5_ng8`) & GGUF RDNA3 Wave32 Kernels (`qwen4-tg`)**:
  - **EXL3 RDNA3 kernels** (`rdna3_exl3_kernels.py`, `exl3_model.py`): `m_tile=64` EXL3 MoE WMMA prefill, `sk=4` Split-K dense decode (`o8192/o4096`), `H_128` Hadamard transforms, and Split-K `gu32`/`dn32` dual-GPU decode.
  - **GGUF + shared fused kernels**: `Q8_0`, `Q6_K`, `F16`, `IQ3_XXS`, `IQ3_S` (with 32-bit `d16` hazard fix), `IQ4_XS`, `Q4_K`; `hc_down` `c_n16_hi`; fused `rdna3_q80_hcmix_wmma_dyn`; row-inline `Q8_0` KV cache + fused QSA indexer & sparse flash decode; `DFLASH_COMMIT_Q8`.
- **Speculative Decoding & Fast Offline Iteration**:
  - **DFlash-2** dynamic-`K` (`K=3, 5, 7`) linear & tree speculative decoding + **Hybrid PLD** (`--pld-confirmed-3gram`, `--pld-k7-min-mlen`).
  - **Universal `<2s` `.hsaco` hot-patcher (`hotpatch_bundle_kernels.py`)**: recompiles matched kernels offline via `comgr`, checks VGPR/SGPR/LDS/0B spills/kernarg ABI, and patches bundles non-destructively via hardlink clones.
  - **Zero-reexport `Q4_1` DFlash-2 converter (`quantize_dflash_q4_1.py`)**: converts draft-only `Q8_0` weights to `Q4_1` (1.70× smaller, freeing ~103 MiB VRAM for extra hot MoE experts) and hot-patches draft kernels offline.

## Quickstart

### 1. Build & Test the Rust Runtime (`qwen4-rs`)

```bash
cd qwen4-rs
cargo build --release
cargo test --release
./target/release/qwen4-rs --topology
```

### 2. Set Up Patched `tinygrad` (for AOT Export / Offline Kernel Hot-Patching)

```bash
./scripts/setup_tinygrad.sh
```

### 3. Export an AOT Engine Bundle

**EXL3 (`3.65bpw_h5_ng8`)**:

```bash
cd qwen4-tg
nix-shell shell.nix --run '
  PYTHONPATH=tinygrad:. \
  EXCL_FUSED_PREFILL_ROUTER=1 \
  TINYGRAD_SPLIT_COPY_LANES=1 \
  python3 export_live_qwen4_aot.py \
    --live \
    --exl3-dir /path/to/qwen4-35b-exl3-3.65bpw \
    --drafter dflash2 \
    --dflash-dir /path/to/qwen4-35b-dflash2 \
    --max-context 32768 --chunk-size 512 --tail-chunk-size 128 \
    --dynamic-k 3,5,7 --tree-verify \
    --out-dir /path/to/qwen4-aot-exl3
'
```

**GGUF (`UD-IQ3_XXS`)**:

```bash
cd qwen4-tg
nix-shell shell.nix --run '
  PYTHONPATH=tinygrad:. \
  EXCL_FUSED_PREFILL_ROUTER=1 \
  RDNA3_WMMA_V3_MTILE=32 \
  TINYGRAD_SPLIT_COPY_LANES=1 \
  python3 export_live_qwen4_aot.py \
    --live \
    --gguf /path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
    --drafter dflash2 \
    --dflash-dir /path/to/qwen4-35b-dflash2 \
    --max-context 32768 --chunk-size 512 --tail-chunk-size 128 \
    --dynamic-k 3,5,7 --tree-verify \
    --out-dir /path/to/qwen4-aot-gguf
'
```

### 4. Serve OpenAI-Compatible Chat API (Zero Python)

Pass either an EXL3 safetensors directory or a GGUF file as the weights path:

```bash
./qwen4-rs/target/release/qwen4-rs --serve 127.0.0.1:8080 \
  /path/to/qwen4-aot-exl3 \
  /path/to/qwen4-35b-exl3-3.65bpw \
  --model-id qwen4-35b-a3b \
  --vram-extra-mb 580 \
  --dynamic-k 3,5,7@0.35,0.45 \
  --dynamic-k-streak 1 \
  --pld --pld-ngram 5 --pld-confirmed-3gram --pld-k7-min-mlen 5
```

### 5. Fast `<2s` Offline `.hsaco` Hot-Patching & `Q4_1` DFlash-2 Conversion

**Recompile & hot-patch matched kernels without a full re-export (CPU-only)**:

```bash
cd qwen4-tg
nix-shell shell.nix --run '
  DEV=NULL PYTHONPATH=tinygrad:. python3 hotpatch_bundle_kernels.py \
    --bundle /path/to/qwen4-aot-exl3 \
    --out-bundle /path/to/qwen4-aot-exl3-patched \
    --match "rdna3_(exl3_dense|q80_h16_coop)"
'
```

**Zero-reexport `Q8_0 -> Q4_1` DFlash-2 drafter conversion (CPU-only, frees ~103 MiB VRAM)**:

```bash
cd qwen4-tg
nix-shell shell.nix --run '
  DEV=NULL PYTHONPATH=tinygrad:. python3 quantize_dflash_q4_1.py \
    --src-bundle /path/to/qwen4-aot-gguf \
    --out-bundle /path/to/qwen4-aot-gguf-q4df
'
```

### Daily-Driver Unix Socket + Idle-Aware DPM (`systemd --user`)

`qwen4-rs --serve` natively binds Unix domain sockets (`--serve unix:///path/to/neon.sock`, `0600` perms, clean `SIGTERM`/`SIGINT` unlink) and manages iGPU DPM on demand (`--dpm-card` flips to `high` on active requests and automatically returns to `auto` after `--dpm-idle-secs` idle):

```bash
qwen4-rs --serve unix:///run/user/1000/neon.sock \
  /path/to/qwen4-aot-40L-df2-32k-v15-exl3 \
  /path/to/qwen4-35b-exl3-3.65bpw \
  --model-id inkling \
  --dynamic-k 3,5,7@0.35,0.45 --dynamic-k-streak 1 \
  --pld --pld-ngram 4 --pld-confirmed-3gram \
  --moe-swaps 2 --vram-extra-mb 840 \
  --dpm-card /sys/class/drm/card2/device/power_dpm_force_performance_level \
  --dpm-idle-secs 30
```
