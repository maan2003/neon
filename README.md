# neon

Zero-Python Rust HCQ/KFD/PM4/SDMA6 inference engine + `tinygrad` AOT graph exporter + custom RDNA3 Wave32 HIP kernels for **Qwen4-35B-A3B** (hybrid Gated DeltaNet + Sparse QSA + 256-expert MoE + Per-Layer Embeddings) on consumer AMD laptops.

## Target Hardware

- **Discrete GPU (`AMD:0`)**: AMD Radeon RX 7600S (`gfx1102`, 8 GB VRAM, ReBAR)
- **Integrated GPU (`AMD:1`)**: AMD Radeon 780M iGPU (`gfx1103`, shared unified system RAM)
- **Host Memory**: 14.84 GiB system RAM + NVMe SSD (`O_DIRECT`)

## Architecture

```
neon/
├── qwen4-rs/            # Zero-dependency Rust KFD/PM4/SDMA6 AOT runtime & OpenAI-compatible HTTP server
├── qwen4-tg/            # tinygrad AOT graph exporter + custom RDNA3 Wave32 HIP kernels
│   ├── hcq_lab/         # Fused dense GEMV/WMMA, Hyper-Connections/RMSNorm, GDN, and tree kernels
│   └── dflash_lab/      # DFlash-2 speculative drafter kernels (linear + tree)
├── patches/
│   ├── TINYGRAD_BASE    # Exact upstream tinygrad remote + commit SHA
│   └── tinygrad.patch   # Minimal 9-file patch set (HCQ2, split copy lanes, RDNA3 LLM hooks)
└── scripts/
    └── setup_tinygrad.sh # Clones exact upstream tinygrad SHA and applies patches/tinygrad.patch
```

### Key Subsystems

- **Zero-Python Rust HCQ Runtime (`qwen4-rs`)**:
  - Compiles offline with **zero external crate dependencies**.
  - Drives KFD queues directly via pre-encoded RDNA3 **PM4** compute IBs (SH register shadowing, gated `ACQUIRE_MEM`, `int_sel=3` internal signals) and **SDMA6** command rings.
  - **Lamport Vector-Clock (`vclock`) sync elision** (`optimize_manifest_ops`): provably sound transitive wait/signal/barrier elision across multi-GPU compute + SDMA queues.
  - **Unified VRAM pooling**: shared scratch arenas, deduplicated `.hsaco` executable code slabs, deduplicated `init_file` constants, and rollback-into-prefill-scratch slot aliasing.
- **Custom RDNA3 Wave32 HIP Kernels (`qwen4-tg`)**:
  - Quantized GEMV/WMMA kernels for `Q8_0`, `Q6_K`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, plus **EXL3** (`mul1` + `H_128` Hadamard + WMMA) support (`rdna3_exl3_kernels.py`, `exl3_safetensors.py`, `qwen4-rs/src/exl3.rs`).
  - **Row-inline `Q8_0` KV cache** with fused QSA indexer + sparse flash decode (`rdna3_qsa_indexer.py`, `rdna3_sparse_flash_decode.py`).
  - Fused Hyper-Connections (`hc_mix`, `hc_res1/3`), Gated DeltaNet (`conv_qkv`, `gated_delta_snap_ba`, `ssm_norm_gate`), and fused MoE router + dual-GPU Gate/Up/Down pipelines.
- **Exclusive VRAM XOR RAM MoE Cache**:
  - Hot experts reside in RX 7600S VRAM (`AMD:0`); cold experts reside exclusively in unified RAM executed directly by the 780M iGPU (`AMD:1`) in parallel.
  - Dynamic VRAM promotion via ReBAR + asynchronous **SDMA6** eviction overlapped behind speculative verify/draft rounds, plus `TINYGRAD_SPLIT_COPY_LANES=1` to separate SDMA copy-in and copy-out buffers.
- **Speculative Decoding & Memory Hierarchy**:
  - **DFlash-2** dynamic-`K` (`K=3, 5, 7`) linear & tree speculative decoding + **Hybrid PLD** (n-gram prompt lookup drafting).
  - **24-worker `O_DIRECT` NVMe PLE cache** (`ple.rs` / `ple_cache.py`) with 4-way RAM caching for Per-Layer Embeddings.

## Verified Benchmarks

Full cold-start **tau 0.3.0** multi-turn coding benchmark (`seed=73501`, 32K context, lossless sampling `T=1.0, top_p=0.95, top_k=20`, thinking ON, **`23/23` `unittest` PASS**):

| Engine / Build | Weighted TG | Peak TG | Weighted PP | Correctness |
|---|---:|---:|---:|---|
| `llama.cpp` baseline | ~22 t/s | — | — | baseline |
| `neon` (`v9d`) | **97.33 t/s** | — | **983.0 t/s** | `23/23` PASS |
| `neon` (`v11`) | **98.81 t/s** | **120.2 t/s** | **983–1,145 t/s** | `23/23` PASS |

## Quickstart

### 1. Build the Rust Runtime (`qwen4-rs`)

```bash
cd qwen4-rs
cargo build --release
./target/release/qwen4-rs topology
```

### 2. Set Up Patched `tinygrad` (for AOT Export)

```bash
./scripts/setup_tinygrad.sh
```

### 3. Export an AOT Engine Bundle

```bash
cd qwen4-tg
nix-shell shell.nix --run '
  PYTHONPATH=tinygrad:. \
  EXCL_FUSED_PREFILL_ROUTER=1 \
  RDNA3_WMMA_V3_MTILE=32 \
  TINYGRAD_SPLIT_COPY_LANES=1 \
  python3 export_live_qwen4_aot.py \
    --gguf /path/to/qwen4-35b-a3b.gguf \
    --dflash-dir /path/to/qwen4-35b-dflash2 \
    --out /path/to/qwen4-aot-bundle
'
```

### 4. Serve OpenAI-Compatible Chat API (Zero Python)

```bash
./qwen4-rs/target/release/qwen4-rs serve \
  --engine /path/to/qwen4-aot-bundle \
  --gguf /path/to/qwen4-35b-a3b.gguf \
  --ple-file /path/to/qwen4-ple-iq4nl.bin \
  --bind 127.0.0.1:8080 \
  --vram-extra-mb 580 \
  --dynamic-k 3,5,7@0.35,0.45 \
  --dynamic-k-streak 1 \
  --pld --pld-ngram 5
```
