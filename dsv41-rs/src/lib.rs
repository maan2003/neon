//! `dsv41-rs`: Zero-Python Rust `/dev/kfd` AOT + CP2 Engram + Variable-K NVMe 3-tier MoE
//! core runtime infrastructure for `DeepSeek-V4.1-Flash-1214`.

pub mod elf;
pub mod engine;
pub mod engram;
pub mod experts_idx;
pub mod json;
pub mod kfd;
pub mod manifest;
pub mod nvme;
pub mod runner;
pub mod safetensors;
pub mod sam;
pub mod timeline;
pub mod tokenizer;
