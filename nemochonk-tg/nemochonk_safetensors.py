"""Zero-copy multi-shard EXL3 `.safetensors` loader & spec mapper for NemoChonk-Nano-95B-A7B-Preview.

Supports `turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3` (`sc_3.12bpw`, `sc_2.60bpw`, `sc_3.60bpw`,
`sc_4.12bpw`, `sc_2.12bpw`) and reuses `qwen4-tg/exl3_safetensors.py` for zero-copy mmap shard I/O
and `Exl3TokenEmbedTable` (`K=6`, `groups=12`, `group_dim=256`, `WHT_256`).

Locked packed MoE expert slot ABI (4096-byte aligned for O_DIRECT / io_uring):
  - `OFF_W1_TRELLIS = 0`          (`1,179,648` B for K=3: `[48, 256, 48]` int16)
  - `OFF_W2_TRELLIS = 1,179,648`  (`1,179,648` B for K=3: `[256, 48, 48]` int16)
  - `OFF_W1_SUH     = 2,359,296`  (`1,536` B: `[768]` fp16)
  - `OFF_W1_SVH     = 2,360,832`  (`8,192` B: `[4096]` fp16)
  - `OFF_W2_SUH     = 2,369,024`  (`8,192` B: `[4096]` fp16)
  - `OFF_W2_SVH     = 2,377,216`  (`1,536` B: `[768]` fp16)
  - `EXPERT_RAW_BYTES  = 2,378,752`
  - `EXPERT_SLOT_BYTES = 2,379,776` (`581 * 4096`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any

_QWEN4_TG = str(Path(__file__).resolve().parent.parent / "qwen4-tg")
if _QWEN4_TG not in sys.path:
  sys.path.insert(0, _QWEN4_TG)

from exl3_safetensors import (  # noqa: E402
  Exl3LinearSpec,
  Exl3SafetensorsStore,
  Exl3TokenEmbedTable,
  SafetensorEntry,
)

# Locked K=3 (sc_3.12bpw) 4K-aligned expert slot ABI (shared with pack_experts.py, nvme_streamer.py, rdna3_nemochonk_kernels.py)
OFF_W1_TRELLIS = 0
W1_TRELLIS_BYTES = 48 * 256 * 48 * 2      # 1,179,648 B
OFF_W2_TRELLIS = OFF_W1_TRELLIS + W1_TRELLIS_BYTES  # 1,179,648
W2_TRELLIS_BYTES = 256 * 48 * 48 * 2      # 1,179,648 B
OFF_W1_SUH = OFF_W2_TRELLIS + W2_TRELLIS_BYTES      # 2,359,296
W1_SUH_BYTES = 768 * 2                    # 1,536 B
OFF_W1_SVH = OFF_W1_SUH + W1_SUH_BYTES              # 2,360,832
W1_SVH_BYTES = 4096 * 2                   # 8,192 B
OFF_W2_SUH = OFF_W1_SVH + W1_SVH_BYTES              # 2,369,024
W2_SUH_BYTES = 4096 * 2                   # 8,192 B
OFF_W2_SVH = OFF_W2_SUH + W2_SUH_BYTES              # 2,377,216
W2_SVH_BYTES = 768 * 2                    # 1,536 B
EXPERT_RAW_BYTES = OFF_W2_SVH + W2_SVH_BYTES        # 2,378,752 B
EXPERT_SLOT_BYTES = ((EXPERT_RAW_BYTES + 4095) // 4096) * 4096  # 2,379,776 B (581 * 4096)


DEFAULT_HYBRID_PATTERN = (
  "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def parse_hybrid_layer_pattern(pattern: str) -> list[dict[str, Any]]:
  """Parse Mistral 5 `hybrid_layer_pattern` into 40 decoder block specs."""
  blocks: list[dict[str, Any]] = []
  moe_idx = 0
  for sublayer_idx, ch in enumerate(pattern):
    if ch in ("M", "*"):
      blocks.append({
        "block_idx": len(blocks),
        "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
        "mixer_sublayer_idx": sublayer_idx,
        "ffn_type": "none",
        "ffn_sublayer_idx": None,
        "moe_layer_idx": None,
      })
    elif ch in ("-", "E"):
      if not blocks or blocks[-1]["ffn_type"] != "none":
        raise ValueError(f"Invalid FFN '{ch}' at sublayer {sublayer_idx} in {pattern!r}")
      blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
      blocks[-1]["ffn_sublayer_idx"] = sublayer_idx
      if ch == "E":
        blocks[-1]["moe_layer_idx"] = moe_idx
        moe_idx += 1
    else:
      raise ValueError(f"Unknown char {ch!r} in hybrid_layer_pattern")
  return blocks


@dataclass
class NemoChonkTextConfig:
  vocab_size: int = 262144
  hidden_size: int = 3072
  intermediate_size: int = 12288
  num_hidden_layers: int = 40
  num_attention_heads: int = 16
  num_key_value_heads: int = 1
  head_dim: int = 256
  max_position_embeddings: int = 1048576
  rms_norm_eps: float = 1e-5
  squared_relu_tanh_clamp_scale: float = 16.0
  hybrid_layer_pattern: str = DEFAULT_HYBRID_PATTERN
  # GDP
  gdp_n_qk_heads: int = 24
  gdp_n_v_heads: int = 24
  gdp_qk_head_dim: int = 128
  gdp_v_head_dim: int = 64
  gdp_conv_kernel_size: int = 4
  gdp_num_householder: int = 3
  gdp_decay_lower_bound: float | None = None
  # DSA Sparse MQA
  dsa_topk: int = 2048
  dsa_n_heads: int = 4
  dsa_head_dim: int = 128
  dsa_norm_eps: float = 1e-6
  # MoE
  moe_num_experts: int = 512
  moe_num_experts_per_tok: int = 10
  moe_routed_scale: float = 3.16
  moe_expert_hidden_dim: int = 4096
  moe_expert_latent_dim: int = 768
  moe_router_bias_space: str = "score"
  # Wide residual
  wide_residual_num_streams: int = 3
  wide_residual_max_forget: float = 0.1
  residual_in_fp32: bool = False
  # Special tokens
  bos_token_id: int = 1
  eos_token_id: int = 2
  pad_token_id: int = 11

  @classmethod
  def from_hf_config(cls, raw: dict[str, Any]) -> "NemoChonkTextConfig":
    tc = raw.get("text_config", raw)
    kw = {}
    for f_name in cls.__dataclass_fields__:
      if f_name in tc:
        kw[f_name] = tc[f_name]
    cfg = cls(**kw)
    cfg.num_hidden_layers = len(parse_hybrid_layer_pattern(cfg.hybrid_layer_pattern))
    return cfg

  @property
  def layer_specs(self) -> list[dict[str, Any]]:
    return parse_hybrid_layer_pattern(self.hybrid_layer_pattern)

  @property
  def num_moe_layers(self) -> int:
    return sum(1 for s in self.layer_specs if s["ffn_type"] == "moe")


@dataclass
class NemoChonkLayerSpec:
  layer_idx: int
  mixer_type: str                 # "gdp" | "sparse_mqa"
  ffn_type: str                   # "none" | "dense" | "moe"
  moe_layer_idx: int | None       # 0..27 when ffn_type == "moe"
  exl3_linears: dict[str, Exl3LinearSpec] = field(default_factory=dict)
  dense_tensors: dict[str, SafetensorEntry] = field(default_factory=dict)
  expert_w1: list[Exl3LinearSpec] = field(default_factory=list)
  expert_w2: list[Exl3LinearSpec] = field(default_factory=list)


@dataclass
class NemoChonkExl3ModelSpec:
  model_dir: Path
  config: NemoChonkTextConfig
  store: Exl3SafetensorsStore
  embed_trellis: SafetensorEntry
  embed_signs: SafetensorEntry
  embed_k_bits: int
  embed_groups: int
  lm_head: Exl3LinearSpec
  final_norm: SafetensorEntry
  wide_residual_readout: SafetensorEntry
  layers: list[NemoChonkLayerSpec]
  expert_k_bits: float = 3.0


def _make_exl3_spec(store: Exl3SafetensorsStore, internal_name: str, hf_prefix: str) -> Exl3LinearSpec:
  t_e = store.get_entry(f"{hf_prefix}.trellis")
  suh_e = store.get_entry(f"{hf_prefix}.suh")
  svh_e = store.get_entry(f"{hf_prefix}.svh")
  if store.has(f"{hf_prefix}.mul1"):
    codebook = "mul1"
  elif store.has(f"{hf_prefix}.mcg"):
    codebook = "mcg"
  else:
    codebook = "3inst"
  # trellis shape: [in_tiles, out_tiles, 16 * K] int16
  assert len(t_e.shape) == 3, f"Unexpected EXL3 trellis shape {t_e.shape} for {hf_prefix}"
  in_f = t_e.shape[0] * 16
  out_f = t_e.shape[1] * 16
  bpw = t_e.shape[2] / 16.0
  return Exl3LinearSpec(
    internal_name=internal_name,
    hf_prefix=hf_prefix,
    trellis=t_e,
    suh=suh_e,
    svh=svh_e,
    codebook=codebook,
    bpw=bpw,
    in_features=in_f,
    out_features=out_f,
  )


def load_nemochonk_exl3_spec(
  model_dir: str | Path,
  *,
  load_expert_refs: bool = True,
) -> NemoChonkExl3ModelSpec:
  """Parse `config.json` + safetensors shards for a NemoChonk EXL3 directory."""
  mdir = Path(model_dir).expanduser().resolve()
  with open(mdir / "config.json", "r", encoding="utf-8") as f:
    raw_cfg = json.load(f)
  cfg = NemoChonkTextConfig.from_hf_config(raw_cfg)
  store = Exl3SafetensorsStore(mdir, include_ngram=False)

  emb_t = store.get_entry("model.language_model.embed_tokens.trellis")
  emb_s = store.get_entry("model.language_model.embed_tokens.signs")
  emb_groups = int(emb_s.shape[0])
  emb_gdim = int(emb_s.shape[1])
  assert emb_groups * emb_gdim == cfg.hidden_size, f"embed signs {emb_s.shape} != hidden {cfg.hidden_size}"
  ring_words = int(emb_t.shape[1]) // emb_groups
  emb_k_bits = ((ring_words - 1) * 16) // emb_gdim

  lm_head = _make_exl3_spec(store, "lm_head", "lm_head")
  final_norm = store.get_entry("model.language_model.norm.weight")
  wr_readout = store.get_entry("model.language_model.wide_residual_readout.read_logit")

  layers: list[NemoChonkLayerSpec] = []
  expert_k_bits = 3.0
  for spec_d in cfg.layer_specs:
    li = spec_d["block_idx"]
    mt = spec_d["mixer_type"]
    ft = spec_d["ffn_type"]
    p = f"model.language_model.layers.{li}"
    ls = NemoChonkLayerSpec(
      layer_idx=li,
      mixer_type=mt,
      ffn_type=ft,
      moe_layer_idx=spec_d["moe_layer_idx"],
    )

    # Attention / mixer WideResidual + norm
    for short, key in [
      ("attn_read_logit", f"{p}.attention_connection.reader.read_logit"),
      ("attn_write_logit", f"{p}.attention_connection.writer.write_logit"),
      ("attn_retention_logit", f"{p}.attention_connection.writer.retention_logit"),
      ("attention_norm", f"{p}.attention_norm.weight"),
    ]:
      ls.dense_tensors[short] = store.get_entry(key)

    if mt == "gdp":
      for proj in ("q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj"):
        ls.exl3_linears[f"mixer.{proj}"] = _make_exl3_spec(store, f"blk.{li}.mixer.{proj}", f"{p}.mixer.{proj}")
      for short, key in [
        ("mixer.A_log", f"{p}.mixer.A_log"),
        ("mixer.dt_bias", f"{p}.mixer.dt_bias"),
        ("mixer.conv1d", f"{p}.mixer.conv1d.weight"),
        ("mixer.beta_proj", f"{p}.mixer.beta_proj.weight"),
        ("mixer.decay_proj", f"{p}.mixer.decay_proj.weight"),
        ("mixer.o_norm", f"{p}.mixer.o_norm.weight"),
      ]:
        ls.dense_tensors[short] = store.get_entry(key)
    else:
      for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        ls.exl3_linears[f"mixer.{proj}"] = _make_exl3_spec(store, f"blk.{li}.mixer.{proj}", f"{p}.mixer.{proj}")
      for short, key in [
        ("mixer.indexer_q_input_norm.weight", f"{p}.mixer.indexer_q_input_norm.weight"),
        ("mixer.indexer_q_input_norm.bias", f"{p}.mixer.indexer_q_input_norm.bias"),
        ("mixer.indexer_wq_b", f"{p}.mixer.indexer_wq_b.weight"),
        ("mixer.indexer_wk", f"{p}.mixer.indexer_wk.weight"),
        ("mixer.indexer_k_norm.weight", f"{p}.mixer.indexer_k_norm.weight"),
        ("mixer.indexer_k_norm.bias", f"{p}.mixer.indexer_k_norm.bias"),
        ("mixer.indexer_weights_proj", f"{p}.mixer.indexer_weights_proj.weight"),
      ]:
        ls.dense_tensors[short] = store.get_entry(key)

    if ft != "none":
      for short, key in [
        ("ffn_read_logit", f"{p}.ffn_connection.reader.read_logit"),
        ("ffn_write_logit", f"{p}.ffn_connection.writer.write_logit"),
        ("ffn_retention_logit", f"{p}.ffn_connection.writer.retention_logit"),
        ("ffn_norm", f"{p}.ffn_norm.weight"),
      ]:
        ls.dense_tensors[short] = store.get_entry(key)

    if ft == "dense":
      ls.exl3_linears["ffn.w1"] = _make_exl3_spec(store, f"blk.{li}.ffn.w1", f"{p}.ffn.w1")
      ls.exl3_linears["ffn.w2"] = _make_exl3_spec(store, f"blk.{li}.ffn.w2", f"{p}.ffn.w2")
    elif ft == "moe":
      for short, key in [
        ("ffn.shortcut_read_logit", f"{p}.ffn.shortcut_moe_reader.read_logit"),
        ("ffn.shortcut_pre_norm", f"{p}.ffn.shortcut_moe_pre_norm.weight"),
        ("ffn.gate", f"{p}.ffn.gate.weight"),
        ("ffn.router_biases", f"{p}.ffn.router_biases"),
        ("ffn.routed_expert_norm", f"{p}.ffn.routed_expert_norm.weight"),
      ]:
        ls.dense_tensors[short] = store.get_entry(key)
      for proj in ("routed_expert_down_proj", "routed_expert_up_proj", "shared_w1", "shared_w2"):
        ls.exl3_linears[f"ffn.{proj}"] = _make_exl3_spec(store, f"blk.{li}.ffn.{proj}", f"{p}.ffn.{proj}")
      if load_expert_refs:
        for eid in range(cfg.moe_num_experts):
          w1_ref = _make_exl3_spec(store, f"blk.{li}.ffn.experts.{eid}.w1", f"{p}.ffn.experts.{eid}.w1")
          w2_ref = _make_exl3_spec(store, f"blk.{li}.ffn.experts.{eid}.w2", f"{p}.ffn.experts.{eid}.w2")
          ls.expert_w1.append(w1_ref)
          ls.expert_w2.append(w2_ref)
          if eid == 0:
            expert_k_bits = w1_ref.bpw

    layers.append(ls)

  return NemoChonkExl3ModelSpec(
    model_dir=mdir,
    config=cfg,
    store=store,
    embed_trellis=emb_t,
    embed_signs=emb_s,
    embed_k_bits=emb_k_bits,
    embed_groups=emb_groups,
    lm_head=lm_head,
    final_norm=final_norm,
    wide_residual_readout=wr_readout,
    layers=layers,
    expert_k_bits=expert_k_bits,
  )


def open_embed_cpu_table(spec: NemoChonkExl3ModelSpec) -> Exl3TokenEmbedTable:
  """Return a pure-Python CPU EXL3 `K=6` embedding decoder (bit-exact oracle)."""
  return Exl3TokenEmbedTable(spec.store, key="model.language_model.embed_tokens")


if __name__ == "__main__":
  if len(sys.argv) < 2:
    print("Usage: python3 nemochonk_safetensors.py <model_dir>")
    raise SystemExit(1)
  sp = load_nemochonk_exl3_spec(sys.argv[1])
  print(
    f"Loaded NemoChonk EXL3 spec: layers={len(sp.layers)} "
    f"(moe={sp.config.num_moe_layers}, gdp={sum(l.mixer_type=='gdp' for l in sp.layers)}, "
    f"mqa={sum(l.mixer_type=='sparse_mqa' for l in sp.layers)}) "
    f"embed_k={sp.embed_k_bits} groups={sp.embed_groups} lm_head_k={sp.lm_head.bpw} "
    f"expert_k={sp.expert_k_bits} slot_bytes={EXPERT_SLOT_BYTES}"
  )
