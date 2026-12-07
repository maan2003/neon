#!/usr/bin/env python3
"""
Fast (~1-3s) CPU-only `.hsaco` hot-patcher for exported `qwen4-rs` AOT bundles.

Recompiles ONLY matched RDNA3 HIP kernels offline via TinyGrad's `comgr`
(`compile_hip`), verifies ELF KD metadata + kernarg ABI + zero register spills,
and patches `kernels/<sha>.hsaco` + `manifest.json` across every subgraph in the
bundle (in-place or non-destructively via hardlink-cloned `--out-bundle`).

Supported kernel families:
  - EXL3 (`rdna3_exl3_*` in `rdna3_exl3_kernels.py`, `exl3_model.py`)
  - Shared Q8_0 / HC-Mix / SwiGLU / F16 / Q6_K (`rdna3_q80_*`, `rdna3_f16_*`,
    `rdna3_q6k_*` in `hcq_lab/rdna3_dense_t3.py`)
  - GGUF MoE & Q6_K 2w-pipe (`rdna3_moe_gu_*`, `rdna3_moe_dn_*`,
    `rdna3_q6k_2w_pipe_*` in `rdna3_moe_kernels.py`)
  - DFlash-2 draft GEMM/GEMV (`rdna3_df_q8_*`, `rdna3_df_q6k_*`,
    `rdna3_df_dense_*` in `dflash_lab/rdna3_dflash_kernels.py`)

Examples:
  # Dry-run compile & ABI/VGPR/spill check on v11 GGUF bundle (~2s, ZERO GPU):
  cd ~/src/qwen4-tg && nix-shell shell.nix --run '
    PYTHONPATH=tinygrad:. python3 hotpatch_bundle_kernels.py \
      --bundle /home/user/qwen4-aot-40L-df2-32k-vram-v11 \
      --match "rdna3_(q6k|q80|f16|moe_gu|moe_dn)_" \
      --dry-run
  '

  # Non-destructive hardlink clone + hot-patch (~2s):
  cd ~/src/qwen4-tg && nix-shell shell.nix --run '
    PYTHONPATH=tinygrad:. python3 hotpatch_bundle_kernels.py \
      --bundle /home/user/qwen4-aot-40L-df2-32k-v13-exl3 \
      --out-bundle /home/user/qwen4-aot-40L-df2-32k-v13-exl3-test \
      --match "rdna3_q80_h16_coop"
  '
"""
from __future__ import annotations

import os

# Enforce strictly CPU-only execution before importing TinyGrad (never open /dev/kfd!).
os.environ["DEV"] = "NULL"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import time
from typing import Any


# ---------------------------------------------------------------------------
# 1. Exact parser mapping kernel names -> HIP generator call
# ---------------------------------------------------------------------------

def _parse_k_tag(ktag: str) -> int | float:
  if "p" in ktag:
    val = float(ktag.replace("p", "."))
    return int(val) if val.is_integer() else val
  return int(ktag)


# --- 1A. EXL3 kernels (`rdna3_exl3_kernels.py` / `exl3_model.py`) ---

_RE_DENSE = re.compile(
  r"^rdna3_exl3_dense_t(?P<t>\d+)_k(?P<k>[0-9p]+)_o(?P<o>\d+)_i(?P<i>\d+)"
  r"(?:_sk(?P<sk>\d+))?"
  r"(?P<pf>_pf)?"
  r"(?:_sl(?P<sl>\d+)_sb(?P<sb>\d+)_fo(?P<fo>\d+))?"
  r"_(?P<dt>f16|f32)(?P<nt>_nt)?$"
)

_RE_HAD128 = re.compile(
  r"^rdna3_exl3_had128_suh_t(?P<t>\d+)_i(?P<i>\d+)_(?P<dt>f16|f32)"
  r"(?:_z(?P<z>\d+))?"
  r"(?P<dyn>_dyn)?$"
)

_RE_WMMA = re.compile(
  r"^rdna3_exl3_wmma_t(?P<t>\d+)(?P<m64>_m64)?_k(?P<k>[0-9p]+)_o(?P<o>\d+)_i(?P<i>\d+)"
  r"_(?P<dt>f16|f32)(?P<nt>_nt)?(?P<dyn>_dyn)?$"
)

_RE_MOE_GU32 = re.compile(
  r"^rdna3_exl3_moe_gu32_t(?P<t>\d+)_k(?P<k>[0-9p]+)_f32p_s(?P<s>\d+)_y(?P<y>\d+)"
  r"(?P<z>_zdnd|_zdn)?"
  r"(?P<nt>_nt)?_pk_(?P<in_dt>if16|if32)$"
)

_RE_MOE_GU_LEGACY = re.compile(
  r"^rdna3_exl3_moe_gu_t(?P<t>\d+)_k(?P<k>[0-9p]+)_f16_s(?P<s>\d+)_y(?P<y>\d+)"
  r"(?P<z>_zdn)?(?P<nt>_nt)?_pk_(?P<in_dt>if16|if32)$"
)

_RE_MOE_DN32 = re.compile(
  r"^rdna3_exl3_moe_dn32_t(?P<t>\d+)_k(?P<k>[0-9p]+)_f16_s(?P<s>\d+)"
  r"_(?:y(?P<y>\d+)(?P<f16ep>f16)?|py(?P<py>\d+))"
  r"(?P<nt>_nt)?_pk_(?P<out_dt>of16|of32)$"
)

_RE_MOE_DN_LEGACY = re.compile(
  r"^rdna3_exl3_moe_dn_t(?P<t>\d+)_k(?P<k>[0-9p]+)_f16_s(?P<s>\d+)"
  r"_(?:y(?P<y>\d+)|py(?P<py>\d+))"
  r"(?P<nt>_nt)?_pk_(?P<out_dt>of16|of32)$"
)

_RE_MOE_GU_WMMA = re.compile(
  r"^rdna3_exl3_moe_gu_wmma(?:_m(?P<mtile>32|64))?_k(?P<k>[0-9p]+)_s(?P<s>\d+)_mt(?P<mt>\d+)"
  r"(?P<nt>_nt)?_(?P<in_dt>if16|if32)$"
)

_RE_MOE_DN_WMMA = re.compile(
  r"^(?P<arch>rdna[34])_exl3_moe_dn_wmma(?:_m(?P<mtile>32|64))?_k(?P<k>[0-9p]+)_s(?P<s>\d+)_mt(?P<mt>\d+)"
  r"(?P<nt>_nt)?(?P<ord>_ord)?$"
)

_RE_EMBED = re.compile(
  r"^rdna3_exl3_embed_k(?P<k>\d+)_g(?P<g>\d+)_t(?P<t>\d+)_(?P<dt>f16|f32)$"
)

_RE_ZERO = re.compile(
  r"^rdna3_exl3_zero_f32_n(?P<n>\d+)$"
)


# --- 1B. Shared Q8_0 / HC-Mix / SwiGLU / F16 / Q6_K (`hcq_lab/rdna3_dense_t3.py`) ---

_RE_Q80_HCMIX_PT2 = re.compile(
  r"^rdna3_q80_h16_coop_pt2_w(?P<w>\d+)r(?P<r>\d+)_p1b_hcmix_s(?P<s>\d+)"
  r"_o(?P<o>\d+)_i(?P<i>\d+)_t(?P<t>\d+)_(?P<dt>h|f)(?P<nt>_nt)?$"
)

_RE_Q80_HCMIX_COOP = re.compile(
  r"^rdna3_q80_h16_coop_silu_hcmix_s(?P<s>\d+)"
  r"_o(?P<o>\d+)_i(?P<i>\d+)_t(?P<t>\d+)_(?P<dt>h|f)(?P<nt>_nt)?$"
)

_RE_Q80_SWIGLU = re.compile(
  r"^rdna3_q80_swiglu(?:_pt2)?_w(?P<w>\d+)_r(?P<r>\d+)_g(?P<g>\d+)"
  r"_o(?P<o>\d+)_i(?P<i>\d+)_t(?P<t>\d+)_(?P<dt>h|f)"
  r"(?P<gl>_glf|_glh|_glu)?(?P<nt>_nt)?(?P<dep>_d)?$"
)

_RE_Q80_H16_COOP_SILU = re.compile(
  r"^rdna3_q80_h16_coop_pt2_w(?P<w>\d+)r(?P<r>\d+)(?:_p1b)?_silu_s(?P<s>\d+)"
  r"_o(?P<o>\d+)_i(?P<i>\d+)_t(?P<t>\d+)_(?P<dt>h|f)(?P<nt>_nt)?$"
)

_RE_Q80_H16 = re.compile(
  r"^rdna3_q80_h16(?P<silu>_silu)?(?:_s(?P<s>\d+))?_r(?P<r>\d+)"
  r"_o(?P<o>\d+)_i(?P<i>\d+)_t(?P<t>\d+)_(?P<dt>h|f)(?P<nt>_nt)?$"
)

_RE_Q80_DENSE = re.compile(
  r"^rdna3_q80_(?:f16_w\d+_c\d+_r\d+(?:_g\d+|_p2)(?:_v4)?|pt_w\d+_c\d+_r\d+|coop_pt2_w\d+r\d+)"
  r"_o(?P<o>\d+)_i(?P<i>\d+)_t(?P<t>\d+)_(?P<dt>h|f)(?P<nt>_nt)?$"
)

_RE_F16_DENSE = re.compile(
  r"^rdna3_f16_w(?P<w>\d+)_c(?P<c>\d+)_r(?P<r>\d+)_g(?P<g>\d+)"
  r"_o(?P<o>\d+)_i(?P<i>\d+)_t(?P<t>\d+)_(?P<dt>h|f)(?P<nt>_nt)?$"
)

_RE_Q6K_DENSE = re.compile(
  r"^rdna3_q6k_(?:bcf_r\d+|lds_r\d+|w\d+_c\d+_r\d+|r\d+)"
  r"_o(?P<o>\d+)_i(?P<i>\d+)_t(?P<t>\d+)_(?P<dt>h|f)(?P<nt>_nt)?$"
)


# --- 1C. GGUF MoE & Q6_K 2w-pipe (`rdna3_moe_kernels.py`) ---

_GGUF_MOE_QTYPE_MAP = {
  "iq3xxs": 18,
  "iq3s": 21,
  "iq4xs": 23,
  "q4k": 12,
}

_RE_Q6K_2W_PIPE = re.compile(
  r"^rdna3_q6k_2w_pipe_r(?P<r>\d+)_g(?P<g>\d+)_o(?P<o>\d+)$"
)

_RE_MOE_GU_APU_L0H = re.compile(
  r"^rdna3_moe_gu_apu_l0h_t(?P<t>\d+)_(?P<q>iq3xxs|iq3s|iq4xs)_f16_s(?P<s>\d+)"
  r"_w(?P<w>\d+)_y(?P<y>\d+)_r(?P<r>\d+)(?P<nt>_nt)?_pk_if16$"
)

_RE_MOE_GU_L0H = re.compile(
  r"^rdna3_moe_gu_l0h_t(?P<t>\d+)_(?P<q>iq3xxs|iq3s|iq4xs)_(?P<dt>f16|f32)_s(?P<s>\d+)"
  r"_w(?P<w>\d+)_y(?P<y>\d+)_r(?P<r>\d+)(?P<pk>_pk)?$"
)

_RE_MOE_GU_TN = re.compile(
  r"^rdna3_moe_gu_t(?P<t>\d+)_(?P<q>iq3xxs|iq3s|iq4xs|q4k)_(?P<dt>f16|f32)_s(?P<s>\d+)"
  r"_y(?P<y>\d+)_r(?P<r>\d+)(?P<hsx>_8k|_16k)?(?P<pk>_pk)?(?P<if16>_if16)?$"
)

_RE_MOE_DN_APU_CMP = re.compile(
  r"^rdna3_moe_dn_apu_cmp_t(?P<t>\d+)_(?P<q>iq3s|iq4xs|q4k)_f16_s(?P<s>\d+)"
  r"_w(?P<w>\d+)_r(?P<r>\d+)(?P<nt>_nt)?_pk_of16$"
)

_RE_MOE_DN_TN = re.compile(
  r"^rdna3_moe_dn_t(?P<t>\d+)_(?P<q>iq3s|iq4xs|q4k)_(?P<dt>f16|f32)_s(?P<s>\d+)"
  r"_w(?P<w>\d+)(?:_r(?P<r>\d+))?(?P<pk>_pk)?(?P<of16>_of16)?$"
)


# --- 1D. DFlash-2 draft GEMM/GEMV (`dflash_lab/rdna3_dflash_kernels.py`) ---

_RE_DF_Q8 = re.compile(
  r"^rdna3_df_q8_c(?P<c>\d+)_r(?P<r>\d+)_o(?P<o>\d+)_i(?P<i>\d+)_w(?P<w>\d+)_t(?P<t>\d+)"
  r"_(?P<dt>h|f)(?P<nt>_nt)?(?:_(?P<fuse>convprep|swiglu))?$"
)

_RE_DF_Q6K = re.compile(
  r"^rdna3_df_q6k_c(?P<c>\d+)_r(?P<r>\d+)_o(?P<o>\d+)_i(?P<i>\d+)_w(?P<w>\d+)_t(?P<t>\d+)"
  r"_(?P<dt>h|f)(?P<nt>_nt)?(?:_sl(?P<sl>\d+))?$"
)

_RE_DF_DENSE = re.compile(
  r"^rdna3_df_dense_c(?P<c>\d+)_r(?P<r>\d+)_o(?P<o>\d+)_i(?P<i>\d+)_w(?P<w>\d+)_t(?P<t>\d+)"
  r"_(?P<wdt>h|b)(?P<xdt>h|f)$"
)


def generate_exl3_kernel_source(
  kname: str,
  vocab_size: int = 248320,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Parse a `rdna3_exl3_*` kernel name and invoke its HIP source generator.

  Returns `(hip_src, global_size_tuple, local_size_tuple, new_kname)`.
  Raises `ValueError` with a clear explanation if the name cannot be parsed or
  belongs to an incompatible legacy ABI.
  """
  import rdna3_exl3_kernels as ek

  if m := _RE_DENSE.match(kname):
    return ek._gen_exl3_dense_decode(
      n_tok=int(m.group("t")),
      K=_parse_k_tag(m.group("k")),
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      out_fp16=(m.group("dt") == "f16"),
      nt=bool(m.group("nt")),
      k_splits=int(m.group("sk")) if m.group("sk") else 1,
      prefetch=bool(m.group("pf")),
      shortlist_prefix=int(m.group("sl")) if m.group("sl") else 0,
      special_base=int(m.group("sb")) if m.group("sb") else 0,
      full_out_features=int(m.group("fo")) if m.group("fo") else 0,
    )

  if m := _RE_HAD128.match(kname):
    return ek._gen_exl3_had128_suh(
      n_tok=int(m.group("t")),
      in_features=int(m.group("i")),
      in_fp16=(m.group("dt") == "f16"),
      zero_out_features=int(m.group("z")) if m.group("z") else 0,
      dyn_tok=bool(m.group("dyn")),
    )

  if m := _RE_WMMA.match(kname):
    return ek._gen_exl3_dense_wmma(
      K=_parse_k_tag(m.group("k")),
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      n_tok=int(m.group("t")),
      out_fp16=(m.group("dt") == "f16"),
      nt=bool(m.group("nt")),
      m_tile=64 if m.group("m64") else 32,
      dyn_tok=bool(m.group("dyn")),
    )

  if m := _RE_MOE_GU32.match(kname):
    z = m.group("z")
    return ek._gen_exl3_moe_gu_decode(
      n_tok=int(m.group("t")),
      K=_parse_k_tag(m.group("k")),
      n_slots=int(m.group("s")),
      y_slices=int(m.group("y")),
      in_fp16=(m.group("in_dt") == "if16"),
      nt=bool(m.group("nt")),
      zero_dn_out=(z in ("_zdn", "_zdnd")),
      zero_dn_done=(z == "_zdnd"),
    )

  if _RE_MOE_GU_LEGACY.match(kname):
    raise ValueError(
      f"Kernel '{kname}' uses legacy v2 fp16 intermediate ABI (`moe_gu_*_f16`), "
      f"whereas current `rdna3_exl3_kernels._gen_exl3_moe_gu_decode` emits v3 Split-K fp32 partials "
      f"(`moe_gu32_*_f32p`, incompatible intermediate buffer size/layout). Re-export bundle for v3 ABI."
    )

  if m := _RE_MOE_DN32.match(kname):
    if m.group("y"):
      y_slices = int(m.group("y"))
      pad_wg_y = 1
      fused_fp16_ep = bool(m.group("f16ep"))
    else:
      y_slices = 1
      pad_wg_y = int(m.group("py"))
      fused_fp16_ep = False
    return ek._gen_exl3_moe_dn_decode(
      n_tok=int(m.group("t")),
      K=_parse_k_tag(m.group("k")),
      n_slots=int(m.group("s")),
      y_slices=y_slices,
      pad_wg_y=pad_wg_y,
      out_fp16=(m.group("out_dt") == "of16"),
      nt=bool(m.group("nt")),
      fused_fp16_ep=fused_fp16_ep,
    )

  if _RE_MOE_DN_LEGACY.match(kname):
    raise ValueError(
      f"Kernel '{kname}' uses legacy v2 fp16 intermediate ABI (`moe_dn_*`), "
      f"whereas current `rdna3_exl3_kernels._gen_exl3_moe_dn_decode` expects v3 `gu32` fp32 partials "
      f"(`moe_dn32_*`, incompatible intermediate buffer layout). Re-export bundle for v3 ABI."
    )

  if m := _RE_MOE_GU_WMMA.match(kname):
    return ek._gen_exl3_moe_gu_wmma(
      K=_parse_k_tag(m.group("k")),
      n_slots=int(m.group("s")),
      max_tiles=int(m.group("mt")),
      nt=bool(m.group("nt")),
      in_fp16=(m.group("in_dt") == "if16"),
      m_tile=int(m.group("mtile")) if m.group("mtile") else 16,
    )

  if m := _RE_MOE_DN_WMMA.match(kname):
    return ek._gen_exl3_moe_dn_wmma(
      K=_parse_k_tag(m.group("k")),
      n_slots=int(m.group("s")),
      max_tiles=int(m.group("mt")),
      nt=bool(m.group("nt")),
      m_tile=int(m.group("mtile")) if m.group("mtile") else 16,
      rdna4=(m.group("arch") == "rdna4"),
      ordered=bool(m.group("ord")),
    )

  if m := _RE_EMBED.match(kname):
    import exl3_model as em
    return em._gen_exl3_embed_k6_256(
      n_tok=int(m.group("t")),
      vocab_size=vocab_size,
      groups=int(m.group("g")),
      group_dim=256,
      k_bits=int(m.group("k")),
      out_fp16=(m.group("dt") == "f16"),
    )

  if m := _RE_ZERO.match(kname):
    import exl3_model as em
    return em._gen_exl3_zero_f32(n_floats=int(m.group("n")))

  raise ValueError(
    f"Unrecognized EXL3 kernel name '{kname}': cannot map to an EXL3 HIP generator in "
    f"rdna3_exl3_kernels.py / exl3_model.py."
  )


def generate_kernel_source(
  kname: str,
  vocab_size: int = 248320,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int], str]:
  """Parse any supported RDNA3 kernel name and invoke its HIP source generator.

  Returns `(hip_src, global_size_tuple, local_size_tuple, new_kname)`.
  """
  if kname.startswith("rdna3_exl3_"):
    return generate_exl3_kernel_source(kname, vocab_size=vocab_size)

  # --- Shared Q8_0 / HC-Mix / SwiGLU / F16 / Q6_K (`hcq_lab/rdna3_dense_t3.py`) ---
  if m := _RE_Q80_HCMIX_PT2.match(kname):
    from hcq_lab import rdna3_dense_t3 as dt3
    out_f = int(m.group("o"))
    count = 4
    assert out_f % count == 0, f"Unexpected hcmix out_features={out_f} for {kname}"
    w = int(m.group("w"))
    # Respect RDNA3_HCMIX_MODE if set; otherwise let _gen_q8_0_hcmix_t3's default run for w=8,
    # or explicitly request pt2_w4 if the existing bundle kernel used w=4.
    mode = "" if (os.environ.get("RDNA3_HCMIX_MODE") or w == 8) else f"pt2_w{w}"
    return dt3._gen_q8_0_hcmix_t3(
      count=count,
      dim=out_f // count,
      in_features=int(m.group("i")),
      T=int(m.group("t")),
      x_stride=int(m.group("s")),
      x_silu_scale=1.0 / count,
      x_is_f16=(m.group("dt") == "h"),
      nt=bool(m.group("nt")),
      mode=mode,
    )

  if m := _RE_Q80_HCMIX_COOP.match(kname):
    from hcq_lab import rdna3_dense_t3 as dt3
    out_f = int(m.group("o"))
    count = 4
    assert out_f % count == 0, f"Unexpected hcmix out_features={out_f} for {kname}"
    mode = "" if os.environ.get("RDNA3_HCMIX_MODE") else "coop_r4"
    return dt3._gen_q8_0_hcmix_t3(
      count=count,
      dim=out_f // count,
      in_features=int(m.group("i")),
      T=int(m.group("t")),
      x_stride=int(m.group("s")),
      x_silu_scale=1.0 / count,
      x_is_f16=(m.group("dt") == "h"),
      nt=bool(m.group("nt")),
      mode=mode,
    )

  if m := _RE_Q80_SWIGLU.match(kname):
    from hcq_lab import rdna3_dense_t3 as dt3
    gl = m.group("gl")
    return dt3._gen_q8_0_gate_up_swiglu_t3(
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      x_is_f16=(m.group("dt") == "h"),
      T=int(m.group("t")),
      with_gl=bool(gl),
      gl_is_f16=(gl == "_glh"),
      nt=bool(m.group("nt")),
      has_dep=bool(m.group("dep")),
      gl_raw_u8=(gl == "_glu"),
    )

  if m := _RE_Q80_H16_COOP_SILU.match(kname):
    from hcq_lab import rdna3_dense_t3 as dt3
    return dt3._gen_q8_0_t3(
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      x_is_f16=(m.group("dt") == "h"),
      T=int(m.group("t")),
      x_stride=int(m.group("s")),
      x_silu_scale=0.25,
      nt=bool(m.group("nt")),
    )

  if m := _RE_Q80_H16.match(kname):
    from hcq_lab import rdna3_dense_t3 as dt3
    return dt3._gen_q8_0_t3(
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      x_is_f16=(m.group("dt") == "h"),
      T=int(m.group("t")),
      x_stride=int(m.group("s")) if m.group("s") else 0,
      x_silu_scale=0.25 if m.group("silu") else 0.0,
      nt=bool(m.group("nt")),
    )

  if m := _RE_Q80_DENSE.match(kname):
    from hcq_lab import rdna3_dense_t3 as dt3
    return dt3._gen_q8_0_t3(
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      x_is_f16=(m.group("dt") == "h"),
      T=int(m.group("t")),
      nt=bool(m.group("nt")),
    )

  if m := _RE_F16_DENSE.match(kname):
    from hcq_lab import rdna3_dense_t3 as dt3
    return dt3._gen_f16_t3(
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      x_is_f16=(m.group("dt") == "h"),
      T=int(m.group("t")),
      nt=bool(m.group("nt")),
    )

  if m := _RE_Q6K_DENSE.match(kname):
    from hcq_lab import rdna3_dense_t3 as dt3
    return dt3._gen_q6k_t3(
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      x_is_f16=(m.group("dt") == "h"),
      T=int(m.group("t")),
      nt=bool(m.group("nt")),
    )

  # --- GGUF MoE & Q6_K 2w-pipe (`rdna3_moe_kernels.py`) ---
  if m := _RE_Q6K_2W_PIPE.match(kname):
    import rdna3_moe_kernels as mk
    return mk._gen_q6k_2w_pipe(
      out_features=int(m.group("o")),
      in_features=2048,
      rows_per_group=int(m.group("r")),
      groups_per_wg=int(m.group("g")),
    )

  if m := _RE_MOE_GU_APU_L0H.match(kname):
    import rdna3_moe_kernels as mk
    return mk._gen_apu_gu_l0h_if16_tn(
      n_tok=int(m.group("t")),
      qtype=_GGUF_MOE_QTYPE_MAP[m.group("q")],
      n_slots=int(m.group("s")),
      waves_per_wg=int(m.group("w")),
      y_slices=int(m.group("y")),
      rows_per_wave=int(m.group("r")),
      nt=bool(m.group("nt")),
    )

  if m := _RE_MOE_GU_L0H.match(kname):
    import rdna3_moe_kernels as mk
    return mk._gen_fused_gu_l0h_tn(
      n_tok=int(m.group("t")),
      qtype=_GGUF_MOE_QTYPE_MAP[m.group("q")],
      n_slots=int(m.group("s")),
      out_fp16=(m.group("dt") == "f16"),
      waves_per_wg=int(m.group("w")),
      y_slices=int(m.group("y")),
      rows_per_wave=int(m.group("r")),
      packed_route=bool(m.group("pk")),
    )

  if m := _RE_MOE_GU_TN.match(kname):
    import rdna3_moe_kernels as mk
    hsx = m.group("hsx")
    use_half_sx = True if hsx == "_8k" else (False if hsx == "_16k" else None)
    return mk._gen_fused_gu_swiglu_tn(
      n_tok=int(m.group("t")),
      qtype=_GGUF_MOE_QTYPE_MAP[m.group("q")],
      n_slots=int(m.group("s")),
      out_fp16=(m.group("dt") == "f16"),
      y_slices=int(m.group("y")),
      rows_per_wave=int(m.group("r")),
      packed_route=bool(m.group("pk")),
      use_half_sx=use_half_sx,
      in_fp16=bool(m.group("if16")),
    )

  if m := _RE_MOE_DN_APU_CMP.match(kname):
    import rdna3_moe_kernels as mk
    return mk._gen_apu_dn_cmp_of16_tn(
      n_tok=int(m.group("t")),
      qtype=_GGUF_MOE_QTYPE_MAP[m.group("q")],
      n_slots=int(m.group("s")),
      waves_per_wg=int(m.group("w")),
      rows_per_hw=int(m.group("r")),
      nt=bool(m.group("nt")),
    )

  if m := _RE_MOE_DN_TN.match(kname):
    import rdna3_moe_kernels as mk
    return mk._gen_fused_down_reduce_tn(
      n_tok=int(m.group("t")),
      qtype=_GGUF_MOE_QTYPE_MAP[m.group("q")],
      n_slots=int(m.group("s")),
      in_fp16=(m.group("dt") == "f16"),
      waves_per_wg=int(m.group("w")),
      packed_route=bool(m.group("pk")),
      rows_per_hw=int(m.group("r")) if m.group("r") else 1,
      out_fp16=bool(m.group("of16")),
    )

  # --- DFlash-2 draft GEMM/GEMV (`dflash_lab/rdna3_dflash_kernels.py`) ---
  if m := _RE_DF_Q8.match(kname):
    from dflash_lab import rdna3_dflash_kernels as dfk
    return dfk._gen_dflash_q8(
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      T=int(m.group("t")),
      x_is_f16=(m.group("dt") == "h"),
      nt=bool(m.group("nt")),
      fuse_mode=m.group("fuse") or "",
    )

  if m := _RE_DF_Q6K.match(kname):
    from dflash_lab import rdna3_dflash_kernels as dfk
    return dfk._gen_dflash_q6k(
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      T=int(m.group("t")),
      x_is_f16=(m.group("dt") == "h"),
      nt=bool(m.group("nt")),
      shortlist_prefix=int(m.group("sl")) if m.group("sl") else 0,
    )

  if m := _RE_DF_DENSE.match(kname):
    from dflash_lab import rdna3_dflash_kernels as dfk
    return dfk._gen_dflash_dense(
      out_features=int(m.group("o")),
      in_features=int(m.group("i")),
      T=int(m.group("t")),
      w_is_f16=(m.group("wdt") == "h"),
      x_is_f16=(m.group("xdt") == "h"),
    )

  raise ValueError(
    f"Unrecognized kernel name '{kname}': cannot map to a supported HIP generator in "
    f"rdna3_exl3_kernels.py, exl3_model.py, hcq_lab/rdna3_dense_t3.py, "
    f"rdna3_moe_kernels.py, or dflash_lab/rdna3_dflash_kernels.py."
  )


# ---------------------------------------------------------------------------
# 2. AMDHSA ELF `.note` VGPR/SGPR extraction + offline `comgr` compile worker
# ---------------------------------------------------------------------------

def _decode_msgpack_uint(buf: bytes, pos: int) -> int | None:
  if pos >= len(buf):
    return None
  b = buf[pos]
  if b <= 0x7F:
    return b
  if b == 0xCC and pos + 2 <= len(buf):
    return buf[pos + 1]
  if b == 0xCD and pos + 3 <= len(buf):
    return struct.unpack_from(">H", buf, pos + 1)[0]
  if b == 0xCE and pos + 5 <= len(buf):
    return struct.unpack_from(">I", buf, pos + 1)[0]
  return None


def extract_vgpr_sgpr(raw_elf: bytes, kmeta: dict[str, Any]) -> tuple[int, int]:
  """Extract exact (vgpr_count, sgpr_count) from AMDHSA msgpack note, falling back to rsrc1."""
  vgpr = None
  sgpr = None
  for key, target in ((b".vgpr_count", "v"), (b".sgpr_count", "s")):
    idx = raw_elf.find(key)
    if idx != -1:
      val = _decode_msgpack_uint(raw_elf, idx + len(key))
      if val is not None:
        if target == "v":
          vgpr = val
        else:
          sgpr = val
  if vgpr is None:
    gran = int(kmeta["rsrc1"]) & 0x3F
    vgpr = (gran + 1) * (8 if kmeta.get("wave32", True) else 4)
  if sgpr is None:
    sgpr = (((int(kmeta["rsrc1"]) >> 6) & 0xF) + 1) * 8
  return vgpr, sgpr


def _compile_worker(job: tuple[str, str, int]) -> dict[str, Any]:
  """Compile one unique `(old_kname, arch)` job offline via `comgr`."""
  os.environ["DEV"] = "NULL"
  old_kname, arch, vocab_size = job
  t0 = time.perf_counter()
  src, grid, lsize, new_kname = generate_kernel_source(old_kname, vocab_size=vocab_size)

  from tinygrad.runtime.support.compiler_amd import compile_hip
  from aot_export import parse_hsaco_metadata

  raw_elf = compile_hip(src, arch=arch)
  if raw_elf[:4] != b"\x7fELF":
    raise RuntimeError(f"comgr did not return ELF binary for {new_kname} ({arch})")

  sha = hashlib.sha256(raw_elf).hexdigest()
  kmeta = parse_hsaco_metadata(raw_elf, arch=arch)
  kmeta["sha256"] = sha
  kmeta["name"] = new_kname
  kmeta["elf_file"] = f"kernels/{sha}.hsaco"
  vgpr, sgpr = extract_vgpr_sgpr(raw_elf, kmeta)
  dt_ms = (time.perf_counter() - t0) * 1000.0
  return {
    "old_kname": old_kname,
    "new_kname": new_kname,
    "arch": arch,
    "sha256": sha,
    "raw_elf": raw_elf,
    "kmeta": kmeta,
    "grid": list(grid),
    "lsize": list(lsize),
    "vgpr": vgpr,
    "sgpr": sgpr,
    "compile_ms": dt_ms,
  }


# ---------------------------------------------------------------------------
# 3. Safe bundle discovery, hardlink cloning, and atomic patching
# ---------------------------------------------------------------------------

def discover_manifests(bundle_dir: Path) -> list[Path]:
  direct = bundle_dir / "manifest.json"
  if direct.is_file():
    return [direct]
  mans = sorted(bundle_dir.glob("*/manifest.json"))
  if not mans:
    raise FileNotFoundError(f"No manifest.json found in {bundle_dir} or its subdirectories")
  return mans


def clone_bundle_hardlink(src: Path, dst: Path, overwrite: bool = False) -> tuple[int, float]:
  """Fast non-destructive bundle clone using hardlinks (fallback to copy2 cross-device)."""
  t0 = time.perf_counter()
  if dst.exists():
    if not overwrite:
      raise FileExistsError(f"--out-bundle '{dst}' already exists (pass --overwrite to replace)")
    shutil.rmtree(dst)

  n_files = 0
  for dirpath, dirnames, filenames in os.walk(src):
    rel = Path(dirpath).relative_to(src)
    out_dir = dst / rel
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in filenames:
      sp = Path(dirpath) / fn
      dp = out_dir / fn
      try:
        os.link(sp, dp)
      except OSError:
        shutil.copy2(sp, dp)
      n_files += 1
  return n_files, (time.perf_counter() - t0) * 1000.0


def atomic_write_bytes(path: Path, data: bytes) -> None:
  """Write to a temp file and atomically replace `path` (NEVER mutates hardlinked sources!)."""
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.tmp.")
  try:
    with os.fdopen(fd, "wb") as f:
      f.write(data)
    os.replace(tmp_name, path)
  except BaseException:
    try:
      os.unlink(tmp_name)
    except OSError:
      pass
    raise


def infer_arch(kmeta: dict[str, Any], op_devices: set[str], arch_override: str | None) -> str:
  if arch_override:
    return arch_override
  has_amd0 = any(d in ("AMD", "AMD:0") for d in op_devices)
  has_amd1 = any(d == "AMD:1" for d in op_devices)
  if has_amd1 and not has_amd0:
    return "gfx1103"
  if has_amd0 and not has_amd1:
    return "gfx1102"
  if kmeta.get("arch"):
    return str(kmeta["arch"])
  return "gfx1102"


def main() -> int:
  ap = argparse.ArgumentParser(description="Fast (~2s) CPU-only .hsaco hot-patcher for qwen4-rs AOT bundles")
  ap.add_argument("--bundle", required=True, type=Path, help="Input exported AOT bundle directory")
  ap.add_argument("--match", required=True, type=str, help="Regex matched against kernel names (re.search)")
  ap.add_argument("--out-bundle", type=Path, default=None, help="Optional non-destructive output bundle (hardlink clone)")
  ap.add_argument("--overwrite", action="store_true", help="Overwrite --out-bundle if it already exists")
  ap.add_argument("--dry-run", action="store_true", help="Compile & verify ABI/spills without writing any files")
  ap.add_argument("--list", action="store_true", help="List matched kernels without compiling")
  ap.add_argument("--allow-spills", action="store_true", help="Allow private_size > 0 (default: fail on spills)")
  ap.add_argument("--allow-kernarg-change", action="store_true", help="Allow kernarg_size mismatch vs manifest")
  ap.add_argument("--arch-override", type=str, default=None, help="Force target arch (e.g. gfx1102 or gfx1103)")
  ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Parallel comgr worker processes (default: 4)")
  args = ap.parse_args()

  t_wall0 = time.perf_counter()
  src_bundle = args.bundle.resolve()
  if not src_bundle.is_dir():
    print(f"[hotpatch] ERROR: bundle dir does not exist: {src_bundle}", file=sys.stderr)
    return 1

  rx = re.compile(args.match)

  vocab_size = 248320
  eng_path = src_bundle / "engine.json"
  if eng_path.is_file():
    try:
      vocab_size = int(json.loads(eng_path.read_text()).get("vocab_size", vocab_size))
    except Exception:
      pass

  src_manifests = discover_manifests(src_bundle)

  # 1. Scan all manifests for unique matched (kernel_name, arch) pairs & record existing ABI/grids
  unique_jobs: dict[tuple[str, str], dict[str, Any]] = {}
  matched_subgraphs: list[str] = []

  for mp in src_manifests:
    sg = mp.parent.name if mp.parent != src_bundle else "."
    m = json.loads(mp.read_text())
    devs_by_sha: dict[str, set[str]] = {}
    disps_by_sha: dict[str, list[dict[str, Any]]] = {}
    for op in m.get("ops", []):
      if op.get("op") == "dispatch":
        sha = op["kernel"]
        devs_by_sha.setdefault(sha, set()).add(op.get("device", "AMD"))
        disps_by_sha.setdefault(sha, []).append(op)

    sg_hit = False
    for k in m.get("kernels", []):
      kname = k["name"]
      if not rx.search(kname):
        continue
      sg_hit = True
      sha = k["sha256"]
      arch = infer_arch(k, devs_by_sha.get(sha, set()), args.arch_override)
      key = (kname, arch)
      rec = unique_jobs.setdefault(key, {
        "old_shas": set(),
        "old_kernarg_sizes": set(),
        "old_lsizes": set(),
        "old_const_grids": set(),
        "subgraphs": set(),
        "dispatches": 0,
      })
      rec["old_shas"].add(sha)
      rec["old_kernarg_sizes"].add(int(k["kernarg_size"]))
      rec["subgraphs"].add(sg)
      for dop in disps_by_sha.get(sha, []):
        rec["dispatches"] += 1
        rec["old_lsizes"].add(tuple(dop["local_size"]))
        if all(g.get("op") == "const" for g in dop["global_size"]):
          rec["old_const_grids"].add(tuple(int(g["val"]) for g in dop["global_size"]))
    if sg_hit:
      matched_subgraphs.append(sg)

  if not unique_jobs:
    print(f"[hotpatch] No kernels matched /{args.match}/ across {len(src_manifests)} manifest(s) in {src_bundle}")
    return 1

  print(
    f"[hotpatch] Matched {len(unique_jobs)} unique (kernel, arch) pair(s) across "
    f"{len(matched_subgraphs)}/{len(src_manifests)} subgraph(s) in {src_bundle.name}"
  )
  if args.list:
    for (kname, arch), rec in sorted(unique_jobs.items()):
      print(f"  [{arch}] {kname}  (subgraphs={len(rec['subgraphs'])}, dispatches={rec['dispatches']}, ka={sorted(rec['old_kernarg_sizes'])})")
    return 0

  # 2. Build compile jobs
  job_list = [(kname, arch, vocab_size) for (kname, arch) in sorted(unique_jobs.keys())]

  # 3. Compile unique matched kernels offline via comgr
  t_comp0 = time.perf_counter()
  compiled: dict[tuple[str, str], dict[str, Any]] = {}
  n_workers = max(1, min(args.workers, len(job_list)))

  try:
    if n_workers == 1:
      for job in job_list:
        res = _compile_worker(job)
        compiled[(res["old_kname"], res["arch"])] = res
    else:
      with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_compile_worker, job): job for job in job_list}
        for fut in as_completed(futs):
          res = fut.result()
          compiled[(res["old_kname"], res["arch"])] = res
  except Exception as e:
    print(f"[hotpatch] ERROR during generate/compile: {e}", file=sys.stderr)
    return 1

  comp_s = time.perf_counter() - t_comp0

  # 4. Verify spills + kernarg ABI & print clean diagnostic table
  print(f"\n{'Kernel':<58s} {'Arch':<7s} {'VGPR':>4s} {'SGPR':>4s} {'LDS':>6s} {'Spill':>6s} {'KA(B)':>9s} {'ms':>6s} {'Status'}")
  print("-" * 120)
  errors: list[str] = []
  for key in sorted(unique_jobs.keys()):
    kname, arch = key
    rec = unique_jobs[key]
    res = compiled[key]
    km = res["kmeta"]
    old_kas = sorted(rec["old_kernarg_sizes"])
    new_ka = int(km["kernarg_size"])
    ka_match = all(oka == new_ka for oka in old_kas)
    ka_str = f"{old_kas[0]}->{new_ka}" if not ka_match else f"{new_ka} (OK)"
    spill = int(km["private_size"])
    old_sha_match = (res["sha256"] in rec["old_shas"] and len(rec["old_shas"]) == 1)
    status = "BIT-EXACT" if old_sha_match else f"NEW {res['sha256'][:10]}"
    if spill > 0:
      status += " [SPILL!]"
      if not args.allow_spills:
        errors.append(f"{kname} ({arch}): private_size={spill}B > 0 (pass --allow-spills to override)")
    if not ka_match:
      status += " [KA-MISMATCH!]"
      if not args.allow_kernarg_change:
        errors.append(f"{kname} ({arch}): kernarg_size changed {old_kas} -> {new_ka} (pass --allow-kernarg-change to override)")
    disp_name = kname if len(kname) <= 58 else kname[:55] + "..."
    print(
      f"{disp_name:<58s} {arch:<7s} {res['vgpr']:>4d} {res['sgpr']:>4d} "
      f"{int(km['lds_size']):>5d}B {spill:>5d}B {ka_str:>9s} {res['compile_ms']:>6.0f} {status}"
    )
    if res["new_kname"] != kname:
      print(f"    renamed: {kname} -> {res['new_kname']}")
    if rec["old_lsizes"] != {tuple(res["lsize"])}:
      print(f"    lsize:   {sorted(rec['old_lsizes'])} -> {res['lsize']}")
    if rec["old_const_grids"] and rec["old_const_grids"] != {tuple(res["grid"])}:
      print(f"    grid:    {sorted(rec['old_const_grids'])} -> {res['grid']}")

  print("-" * 120)
  print(f"[hotpatch] Offline comgr compile: {len(compiled)} kernel(s) in {comp_s:.2f}s (workers={n_workers})")

  if errors:
    print("\n[hotpatch] ABORTED due to verification error(s):", file=sys.stderr)
    for err in errors:
      print(f"  - {err}", file=sys.stderr)
    return 2

  if args.dry_run:
    print(f"[hotpatch] --dry-run complete in {time.perf_counter() - t_wall0:.2f}s (0 files modified).")
    return 0

  # 5. Prepare target bundle (non-destructive hardlink clone if --out-bundle given)
  if args.out_bundle is not None:
    target_bundle = args.out_bundle.resolve()
    if target_bundle == src_bundle:
      print("[hotpatch] ERROR: --out-bundle must differ from --bundle", file=sys.stderr)
      return 1
    n_linked, clone_ms = clone_bundle_hardlink(src_bundle, target_bundle, overwrite=args.overwrite)
    print(f"[hotpatch] Hardlink-cloned {n_linked} files -> {target_bundle} in {clone_ms:.1f} ms")
  else:
    target_bundle = src_bundle

  # 6. Patch matching subgraphs atomically
  target_manifests = discover_manifests(target_bundle)
  patched_manifests = 0
  patched_dispatches = 0
  written_hsacos = 0
  removed_orphans = 0

  for mp in target_manifests:
    m = json.loads(mp.read_text())
    devs_by_sha: dict[str, set[str]] = {}
    for op in m.get("ops", []):
      if op.get("op") == "dispatch":
        devs_by_sha.setdefault(op["kernel"], set()).add(op.get("device", "AMD"))

    # Map old_sha -> compiled result for kernels matched in this manifest
    old_sha_to_res: dict[str, dict[str, Any]] = {}
    for k in m.get("kernels", []):
      kname = k["name"]
      arch = infer_arch(k, devs_by_sha.get(k["sha256"], set()), args.arch_override)
      key = (kname, arch)
      if key in compiled:
        old_sha_to_res[k["sha256"]] = compiled[key]

    if not old_sha_to_res:
      continue

    sg_dir = mp.parent
    # Write new .hsaco files atomically (never mutating hardlinked old files!)
    written_shas: set[str] = set()
    for res in old_sha_to_res.values():
      nsha = res["sha256"]
      if nsha not in written_shas:
        atomic_write_bytes(sg_dir / "kernels" / f"{nsha}.hsaco", res["raw_elf"])
        written_shas.add(nsha)
        written_hsacos += 1

    # Rebuild manifest["kernels"] preserving order and deduplicating if two old shas merged
    new_kernels: list[dict[str, Any]] = []
    idx_by_sha: dict[str, int] = {}
    old_elf_files: set[str] = set()
    for k in m.get("kernels", []):
      osha = k["sha256"]
      if osha in old_sha_to_res:
        res = old_sha_to_res[osha]
        nsha = res["sha256"]
        if nsha != osha:
          old_elf_files.add(k["elf_file"])
        if nsha in idx_by_sha:
          new_kernels[idx_by_sha[nsha]]["use_count"] += int(k.get("use_count", 0))
        else:
          nk = dict(res["kmeta"])
          nk["use_count"] = int(k.get("use_count", 0))
          idx_by_sha[nsha] = len(new_kernels)
          new_kernels.append(nk)
      else:
        if osha in idx_by_sha:
          new_kernels[idx_by_sha[osha]]["use_count"] += int(k.get("use_count", 0))
        else:
          idx_by_sha[osha] = len(new_kernels)
          new_kernels.append(k)
    m["kernels"] = new_kernels

    # Update every matching dispatch op's kernel sha, name, local_size, const global_size axes, kernarg_size
    for op in m.get("ops", []):
      if op.get("op") == "dispatch" and op["kernel"] in old_sha_to_res:
        res = old_sha_to_res[op["kernel"]]
        op["kernel"] = res["sha256"]
        op["kernel_name"] = res["new_kname"]
        op["local_size"] = list(res["lsize"])
        op["kernarg_size"] = int(res["kmeta"]["kernarg_size"])
        new_gs = []
        for ax, expr in enumerate(op["global_size"]):
          if expr.get("op") == "const":
            new_gs.append({"op": "const", "val": int(res["grid"][ax])})
          else:
            # Preserve dynamic SymExpr axis (e.g. dynamic prefill Y-grid)
            new_gs.append(expr)
        op["global_size"] = new_gs
        patched_dispatches += 1

    # Write updated manifest.json atomically (breaks hardlink cleanly!)
    atomic_write_bytes(mp, (json.dumps(m, indent=2) + "\n").encode("utf-8"))
    patched_manifests += 1

    # Remove orphaned old .hsaco files no longer referenced by this manifest
    live_elfs = {k["elf_file"] for k in m["kernels"]}
    for oelf in old_elf_files - live_elfs:
      op_path = sg_dir / oelf
      if op_path.is_file():
        op_path.unlink()
        removed_orphans += 1

  total_s = time.perf_counter() - t_wall0
  print(
    f"[hotpatch] DONE in {total_s:.2f}s -> {target_bundle}\n"
    f"           patched {patched_manifests} manifest(s), {patched_dispatches} dispatch(es), "
    f"wrote {written_hsacos} .hsaco file(s), removed {removed_orphans} orphan .hsaco(s)."
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
