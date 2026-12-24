#!/usr/bin/env python3
"""Comprehensive unit tests for DeepSeek-V4.1 Engram CP2 & Variable-K EXL3 Packer.

Verifies:
  1. Pure-Python/NumPy `engram_cp2.py` & `pack_dsv41.py` import cleanly WITHOUT PyTorch or SymPy.
  2. Deterministic 64-bit prime generator & `EngramLayout` match `ref/inference/engram.py`
     and `spark_config.json` (`384,006,168` & `384,016,682`) bit-for-bit.
  3. `compute_hash_multipliers`, `build_compressed_token_map`, `save_token_map`/`load_token_map`,
     and `NgramHashState` (prefill, incremental decode, batch > 1, DEAD/image token masks,
     `hash_single_token` fast path) match `ref/inference/engram.py` bit-for-bit!
  4. Vectorized pure-NumPy CP2 `state_table`, `unpack_states`, `decode_cp2`, and
     `decode_packed_rows` match `ref/cp2/cp2.py` bit-for-bit (`max_abs_diff == 0.0`) on:
       - random codes + edge-case bf16 scales (0, -0, subnormal, large, negative),
       - real `ref/cp2/cp2.py` `Encoder.encode()` Viterbi outputs!
  5. End-to-end `pack_engram_cp2` (multi-shard streaming with small chunks, both prefixed and
     bare tensor names, verified `delete_raw=True`) + `verify_packed_engram_cp2` +
     `CP2EngramReader` (`os.pread`, zero RAM bloat, deduplicated & direct fetch).
  6. `pack_dsv41.py` variable-K EXL3 routed & MTP packer round-trip self-test (all K in
     {1.0, 1.5, 2.0, 2.5}, 4096B blob alignment, 64B sub-tensor alignment, `mul1` validation,
     and `--delete-raw-shard` safety on mixed dense+expert MTP shards).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import types

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REF_ENGRAM_DIR = THIS_DIR / "ref" / "inference"
REF_CP2_DIR = THIS_DIR / "ref" / "cp2"

sys.path.insert(0, str(THIS_DIR))
import engram_cp2
import pack_dsv41


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
  header: dict = {"__metadata__": {"format": "pt"}}
  off = 0
  payloads = []
  for name, (dtype, shape, data) in tensors.items():
    header[name] = {
        "dtype": dtype,
        "shape": list(shape),
        "data_offsets": [off, off + len(data)],
    }
    payloads.append(data)
    off += len(data)
  hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(hdr_bytes)))
    f.write(hdr_bytes)
    for p in payloads:
      f.write(p)


def test_no_torch_dependency() -> None:
  """Verify engram_cp2 and pack_dsv41 never import torch or sympy at runtime."""
  code = (
      "import sys; sys.path.insert(0, %r); "
      "import engram_cp2, pack_dsv41; "
      "assert 'torch' not in sys.modules, 'torch imported!'; "
      "assert 'sympy' not in sys.modules, 'sympy imported!'; "
      "lay = engram_cp2.EngramLayout.default(); "
      "assert lay.num_embeddings == (384006168, 384016682)"
  ) % str(THIS_DIR)
  proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
  assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  print("[PASS] test_no_torch_dependency")


def test_primes_layout_and_multipliers_vs_ref() -> None:
  """Compare prime generation, EngramLayout, offsets, and multipliers vs ref/inference/engram.py."""
  sys.path.insert(0, str(REF_ENGRAM_DIR))
  import engram as ref_engram

  # Verify deterministic Miller-Rabin against sympy.isprime around 16,000,000 and small/large numbers
  from sympy import isprime as sympy_isprime
  for n in list(range(0, 200)) + list(range(15_999_950, 16_002_000)):
    assert engram_cp2.is_prime(n) == bool(sympy_isprime(n)), f"is_prime mismatch at {n}"

  args = types.SimpleNamespace(
      engram_layer_ids=(1, 14),
      engram_num_embeddings=(384006168, 384016682),
      engram_max_ngram_size=4,
      engram_vocab_size=16000000,
      engram_n_heads=8,
      engram_head_dim=256,
  )
  ref_layout = ref_engram.EngramLayout.from_args(args)
  our_layout = engram_cp2.EngramLayout.from_spark_config(THIS_DIR / "ref" / "spark_config.json")
  def_layout = engram_cp2.EngramLayout.default()

  assert our_layout.layer_ids == ref_layout.layer_ids == (1, 14)
  assert our_layout.num_embeddings == ref_layout.num_embeddings == (384006168, 384016682)
  assert our_layout.primes == ref_layout.primes == def_layout.primes
  assert our_layout.n_hash_cols == 24

  # Verify offsets match ref_engram.NgramHashState offset formula
  ref_flat = [[p for per_ngram in layer for p in per_ngram] for layer in ref_layout.primes]
  ref_offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in ref_flat], dtype=np.int64)
  assert np.array_equal(our_layout.offsets_array, ref_offsets)

  # Verify multipliers match ref_engram.compute_hash_multipliers bit-for-bit
  ref_mult = ref_engram.compute_hash_multipliers((1, 14), 4, 99092).numpy()
  our_mult = engram_cp2.compute_hash_multipliers((1, 14), 4, 99092)
  assert np.array_equal(our_mult, ref_mult), f"Multiplier mismatch:\n{our_mult}\nvs\n{ref_mult}"
  assert np.all(our_mult > 0) and np.all((our_mult & 1) == 1)
  print("[PASS] test_primes_layout_and_multipliers_vs_ref")


def _build_synthetic_hf_tokenizer():
  """Create a real `tokenizers.Tokenizer` covering all normalization & UTF-8 edge cases."""
  from tokenizers import Tokenizer, decoders, models, pre_tokenizers

  # Deliberately exercise:
  #   - special tokens (id 0, 1, 2 = pad)
  #   - case folding ("The", "the", "THE", " The")
  #   - whitespace collapsing ("  hello", "\thello\n", "hello")
  #   - single-space sentinel (" " vs "   " vs "")
  #   - NFKC & NFD + StripAccents ("café", "cafe\u0301", "cafe", "ﬁle", "file")
  #   - raw partial UTF-8 byte tokens producing U+FFFD on decode (ByteLevel byte 0xC3, 0x80)
  vocab = {
      "<bos>": 0,
      "<eos>": 1,
      "<pad>": 2,
      "Ġ": 3,           # single space after ByteLevel decode -> sentinel!
      "ĠĠ": 4,          # two spaces -> collapses to single space -> merges with id 3!
      "The": 5,
      "the": 6,
      "THE": 7,
      "ĠThe": 8,        # " The" -> stripped to "the" -> merges with id 5!
      "hello": 9,
      "Ġhello": 10,
      "Ċhello": 11,     # "\nhello" -> collapses & strips to "hello"
      "cafÃ©": 12,      # ByteLevel UTF-8 for "café" -> strips accent -> "cafe"
      "cafe": 13,       # merges with id 12!
      "ï¬ģle": 14,      # ByteLevel UTF-8 for "ﬁle" (U+FB01) -> NFKC -> "file"
      "file": 15,       # merges with id 14!
      "Ã": 16,          # single UTF-8 lead byte 0xC3 -> decodes with U+FFFD -> raw token key!
      "Ģ": 17,          # another invalid byte 0x82 -> decodes with U+FFFD -> distinct raw key!
      "world": 18,
      "123": 19,
      "alpha": 20,
      "beta": 21,
      "gamma": 22,
      "delta": 23,
  }
  tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
  tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
  tok.decoder = decoders.ByteLevel()

  class _HFWrapper:
    def __init__(self, backend):
      self.backend_tokenizer = backend

    def __len__(self):
      return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)

  return tok, _HFWrapper(tok)


def test_token_map_and_ngram_hash_state_vs_ref() -> None:
  """Compare compressed token map + NgramHashState bit-for-bit vs ref/inference/engram.py."""
  import torch
  sys.path.insert(0, str(REF_ENGRAM_DIR))
  import engram as ref_engram

  raw_tok, hf_tok = _build_synthetic_hf_tokenizer()

  with tempfile.TemporaryDirectory(prefix="dsv41_tok_test_") as td:
    tok_json = Path(td) / "tokenizer.json"
    raw_tok.save(str(tok_json))

    ref_map, ref_comp_vocab = ref_engram.build_compressed_token_map(hf_tok)
    our_map_path, our_comp_path = engram_cp2.build_compressed_token_map(tok_json)
    our_map_obj, our_comp_obj = engram_cp2.build_compressed_token_map(hf_tok)

    assert our_comp_path == ref_comp_vocab == our_comp_obj
    assert np.array_equal(our_map_path, np.array(ref_map, dtype=np.int32))
    assert np.array_equal(our_map_obj, np.array(ref_map, dtype=np.int32))

    # Sanity-check expected collapses:
    assert our_map_path[5] == our_map_path[6] == our_map_path[7] == our_map_path[8]  # The/the/THE/ The
    assert our_map_path[3] == our_map_path[4]                                        # " " and "  " via sentinel
    assert our_map_path[12] == our_map_path[13]                                      # café == cafe
    assert our_map_path[14] == our_map_path[15]                                      # ﬁle == file
    assert our_map_path[16] != our_map_path[17]                                      # distinct invalid UTF-8 bytes

    # Verify save_token_map / load_token_map round-trip across binary, npy, json
    for ext in (".bin", ".npy", ".json"):
      p = Path(td) / f"tmap{ext}"
      engram_cp2.save_token_map(p, our_map_path, our_comp_path, pad_id=2)
      loaded_map, loaded_comp = engram_cp2.load_token_map(p)
      assert np.array_equal(loaded_map, our_map_path)
      assert loaded_comp == our_comp_path

    # Build both reference (PyTorch) and our (NumPy) NgramHashState
    args = types.SimpleNamespace(
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(384006168, 384016682),
        engram_max_ngram_size=4,
        engram_vocab_size=16000000,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_pad_id=2,
        engram_compressed_vocab_size=ref_comp_vocab,
        max_batch_size=4,
        max_seq_len=64,
    )
    ref_layout = ref_engram.EngramLayout.from_args(args)
    ref_state = ref_engram.NgramHashState(args, ref_layout, hf_tok)

    our_state = engram_cp2.NgramHashState.from_token_map_file(
        Path(td) / "tmap.bin",
        layout=engram_cp2.EngramLayout.default(),
        pad_token_id=2,
        max_batch_size=2,   # intentionally smaller than B=3 to test auto-grow!
        max_seq_len=8,      # intentionally smaller than seqlen to test auto-grow!
    )

    rng = np.random.default_rng(777)
    B, L_prefill, L_decode = 3, 12, 8
    vocab_n = len(ref_map)
    full_ids = rng.integers(0, vocab_n, size=(B, L_prefill + L_decode), dtype=np.int64)
    # Include image/DEAD spans in token_mask (False = image token)
    full_mask = np.ones((B, L_prefill + L_decode), dtype=np.bool_)
    full_mask[0, 3:5] = False
    full_mask[1, 0] = False
    full_mask[2, 11:13] = False  # spans across the prefill/decode boundary!

    # 1. Prefill [0 : L_prefill]
    ref_pre = ref_state(
        torch.from_numpy(full_ids[:, :L_prefill]),
        start_pos=0,
        token_mask=torch.from_numpy(full_mask[:, :L_prefill]),
    ).numpy()
    our_pre = our_state(full_ids[:, :L_prefill], start_pos=0, token_mask=full_mask[:, :L_prefill])
    assert np.array_equal(our_pre, ref_pre), "Prefill hash IDs mismatch vs ref/inference/engram.py!"

    # 2. Step-by-step decode [L_prefill : L_prefill + L_decode]
    for step in range(L_decode):
      pos = L_prefill + step
      ref_dec = ref_state(
          torch.from_numpy(full_ids[:, pos : pos + 1]),
          start_pos=pos,
          token_mask=torch.from_numpy(full_mask[:, pos : pos + 1]),
      ).numpy()
      our_dec = our_state(full_ids[:, pos : pos + 1], start_pos=pos, token_mask=full_mask[:, pos : pos + 1])
      assert np.array_equal(our_dec, ref_dec), f"Decode step {step} (pos={pos}) mismatch!"

    # 3. Verify hash_single_token fast path matches batch=1 forward bit-for-bit
    our_single = engram_cp2.NgramHashState.from_token_map_file(Path(td) / "tmap.bin")
    ref_full_b0 = ref_engram.NgramHashState(args, ref_layout, hf_tok)(
        torch.from_numpy(full_ids[:1]),
        start_pos=0,
        token_mask=torch.from_numpy(full_mask[:1]),
    ).numpy()[0]  # [L_total, 2, 24]
    for pos in range(L_prefill + L_decode):
      got_1 = our_single.hash_single_token(int(full_ids[0, pos]), pos, is_valid=bool(full_mask[0, pos]))
      assert np.array_equal(got_1, ref_full_b0[pos]), f"hash_single_token mismatch at pos={pos}"

    # Optional: if user passes DSV41_TOKENIZER_JSON env var, verify real DeepSeek-V4.1 tokenizer == 99092!
    real_tok_path = os.environ.get("DSV41_TOKENIZER_JSON")
    if real_tok_path and Path(real_tok_path).exists():
      real_map, real_comp = engram_cp2.build_compressed_token_map(
          real_tok_path,
          expected_compressed_vocab_size=engram_cp2.DEFAULT_COMPRESSED_VOCAB_SIZE,
      )
      assert real_comp == 99092
      print(f"  [bonus] Verified real tokenizer {real_tok_path}: {len(real_map)} -> {real_comp}")

  print("[PASS] test_token_map_and_ngram_hash_state_vs_ref")


def test_cp2_decode_bit_exact_vs_ref() -> None:
  """Verify state_table, unpack_states, and decode_cp2 are bit-exact (max_abs_diff == 0.0) vs ref/cp2/cp2.py."""
  import torch
  sys.path.insert(0, str(REF_CP2_DIR))
  import cp2 as ref_cp2

  rng = np.random.default_rng(2026)
  tlut_np = rng.standard_normal((512, 2)).astype(np.float32)
  tlut_t = torch.from_numpy(tlut_np)

  # 1. state_table exactness
  ref_F = ref_cp2.state_table(tlut_t).numpy()
  our_F = engram_cp2.state_table(tlut_np)
  assert np.array_equal(our_F, ref_F), f"state_table max diff = {np.max(np.abs(our_F - ref_F))}"

  # 2. Random words + edge-case bf16 scales (zeros, negatives, subnormals, normal values, all-0 & all-1 codes)
  B = 128
  words_u16 = rng.integers(0, 65536, size=(B, 32), dtype=np.uint16)
  words_u16[0, :] = 0x0000
  words_u16[1, :] = 0xFFFF
  words_u16[2, :] = 0xAAAA
  words_u16[3, :] = 0x5555
  words_i16 = words_u16.view(np.int16)

  scales_f32 = rng.standard_normal(B).astype(np.float32) * 3.0
  scales_f32[0] = 0.0
  scales_f32[1] = -0.0
  scales_f32[2] = 1e-40  # subnormal in bf16
  scales_bf16_t = torch.from_numpy(scales_f32).to(torch.bfloat16)
  scales_u16 = scales_bf16_t.view(torch.uint16).numpy()

  ref_st = ref_cp2.unpack(torch.from_numpy(words_i16)).numpy()
  our_st = engram_cp2.unpack_states(words_i16)
  assert np.array_equal(our_st.astype(np.int64), ref_st)

  ref_dec = ref_cp2.decode(torch.from_numpy(words_i16), scales_bf16_t, tlut_t).numpy()
  our_dec = engram_cp2.decode_cp2(words_i16, scales_u16, our_F)
  max_diff = float(np.max(np.abs(our_dec - ref_dec)))
  assert max_diff == 0.0, f"decode_cp2 mismatch: max_abs_diff={max_diff}"
  assert np.array_equal(our_dec.view(np.uint32), ref_dec.view(np.uint32)), "Bit pattern mismatch!"

  # 3. End-to-end encode with real ref/cp2/cp2.py Viterbi Encoder -> decode with our pure NumPy decoder!
  enc = ref_cp2.Encoder(tlut_t, device="cpu", use_triton=False)
  E = torch.from_numpy(rng.standard_normal((4, 256)).astype(np.float32))
  E[3].zero_()  # zero-norm row edge case!
  codes_t, sc_bf16_t, recon_t = enc.encode(E)
  our_recon = engram_cp2.decode_cp2(
      codes_t.numpy(),
      sc_bf16_t.view(torch.uint16).numpy(),
      our_F,
  )
  enc_diff = float(np.max(np.abs(our_recon - recon_t.numpy())))
  assert enc_diff == 0.0, f"Encoder recon vs pure-NumPy decode mismatch: {enc_diff}"

  # 4. Benchmark 24-row decode latency (1 token, 1 engram layer)
  w24 = words_u16[:24]
  s24 = scales_u16[:24]
  raw24 = np.empty((24, engram_cp2.CP2_ROW_BYTES), dtype=np.uint8)
  raw24[:, :64] = w24.view(np.uint8)
  raw24[:, 64:66] = s24.view(np.uint8).reshape(24, 2)
  raw24_bytes = raw24.tobytes()
  # Warmup
  for _ in range(20):
    _ = engram_cp2.decode_packed_rows(raw24_bytes, our_F)
  iters = 500
  t0 = time.perf_counter()
  for _ in range(iters):
    _ = engram_cp2.decode_packed_rows(raw24_bytes, our_F)
  us_per_24 = (time.perf_counter() - t0) * 1e6 / iters
  print(f"[PASS] test_cp2_decode_bit_exact_vs_ref (max_abs_diff=0.0, 24-row NumPy decode={us_per_24:.1f} us)")


def test_pack_and_read_engram_cp2() -> None:
  """End-to-end streaming pack_engram_cp2 + verify + CP2EngramReader vs ref/cp2/cp2.decode."""
  import torch
  sys.path.insert(0, str(REF_CP2_DIR))
  import cp2 as ref_cp2

  rng = np.random.default_rng(999)
  tlut_np = rng.standard_normal((512, 2)).astype(np.float32)

  with tempfile.TemporaryDirectory(prefix="dsv41_cp2_pack_") as td:
    root = Path(td)
    src_dir = root / "raw_cp2"
    dst_dir = root / "packed_cp2"
    src_dir.mkdir()

    _write_safetensors(
        src_dir / "cp2_tlut.safetensors",
        {"tlut": ("F32", (512, 2), tlut_np.astype("<f4").tobytes())},
    )

    # Create 2 shards per layer (L1 uses prefixed tensor names, L14 uses bare codes/scale!)
    layer_specs = {
        "1": {
            "prefix": "layers.1.engram.embed.",
            "use_prefix": True,
            "shards": [("engram-cp2-L1-00-of-02.safetensors", 0, 150), ("engram-cp2-L1-01-of-02.safetensors", 150, 320)],
        },
        "14": {
            "prefix": "layers.14.engram.embed.",
            "use_prefix": False,
            "shards": [("engram-cp2-L14-00-of-02.safetensors", 0, 100), ("engram-cp2-L14-01-of-02.safetensors", 100, 275)],
        },
    }

    cp2_index = {"format": "cp2-hyb-L16-K2-V2-Q9-tailbiting", "tlut": "cp2_tlut.safetensors", "layers": {}}
    ref_tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for lkey, cfg in layer_specs.items():
      lid = int(lkey)
      total_rows = cfg["shards"][-1][2]
      all_codes = rng.integers(-32768, 32768, size=(total_rows, 32), dtype=np.int16)
      all_scales_bf16 = torch.from_numpy(rng.standard_normal(total_rows).astype(np.float32)).to(torch.bfloat16)
      all_scales_u16 = all_scales_bf16.view(torch.uint16).numpy()
      ref_tables[lid] = (all_codes, all_scales_u16)

      shard_entries = []
      for fname, r0, r1 in cfg["shards"]:
        c_key = f"{cfg['prefix']}codes" if cfg["use_prefix"] else "codes"
        s_key = f"{cfg['prefix']}scale" if cfg["use_prefix"] else "scale"
        _write_safetensors(
            src_dir / fname,
            {
                c_key: ("I16", (r1 - r0, 32), all_codes[r0:r1].astype("<i2").tobytes()),
                s_key: ("BF16", (r1 - r0,), all_scales_u16[r0:r1].astype("<u2").tobytes()),
            },
        )
        shard_entries.append({"file": fname, "row_start": r0, "row_end": r1})

      cp2_index["layers"][lkey] = {
          "tensor_prefix": cfg["prefix"],
          "rows": total_rows,
          "dim": 256,
          "shards": shard_entries,
      }

    (src_dir / "cp2_index.json").write_text(json.dumps(cp2_index, indent=2), encoding="utf-8")

    # Pack with small chunk_rows=64 to exercise multi-chunk boundary stitching + delete_raw=True!
    meta = engram_cp2.pack_engram_cp2(
        src_dir,
        dst_dir,
        delete_raw=True,
        verify=True,
        chunk_rows=64,
        quiet=True,
    )
    assert meta["complete"] is True
    assert (dst_dir / "engram_L1.cp2").stat().st_size == 320 * 66
    assert (dst_dir / "engram_L14.cp2").stat().st_size == 275 * 66
    assert (dst_dir / "cp2_tlut.bin").stat().st_size == 4096

    # Confirm raw shards were deleted after verified pack!
    for cfg in layer_specs.values():
      for fname, _, _ in cfg["shards"]:
        assert not (src_dir / fname).exists(), f"Expected raw shard {fname} to be deleted"

    # Full SHA-256 verification
    engram_cp2.verify_packed_engram_cp2(dst_dir, quiet=True)

    # Read back random 24-col hash batches (both direct and deduplicated) via CP2EngramReader
    tlut_t = torch.from_numpy(tlut_np)
    with engram_cp2.CP2EngramReader(dst_dir) as reader:
      for lid in (1, 14):
        all_codes, all_scales_u16 = ref_tables[lid]
        nrows = all_codes.shape[0]

        # Small decode batch: shape (1, 1, 24) -> 24 rows (direct pread path)
        h_small = rng.integers(0, nrows, size=(1, 1, 24), dtype=np.int64)
        got_small = reader.fetch_rows(lid, h_small)
        flat = h_small.ravel()
        ref_small = ref_cp2.decode(
            torch.from_numpy(all_codes[flat]),
            torch.from_numpy(all_scales_u16[flat]).view(torch.bfloat16),
            tlut_t,
        ).numpy().reshape(1, 1, 24, 256)
        assert float(np.max(np.abs(got_small - ref_small))) == 0.0

        # Larger prefill batch with deliberate duplicates: shape (2, 4, 24) -> 192 rows (dedup path)
        h_big = rng.integers(0, min(nrows, 40), size=(2, 4, 24), dtype=np.int64)
        got_concat = reader.fetch_layer_concat(lid, h_big)
        flat_big = h_big.ravel()
        ref_big = ref_cp2.decode(
            torch.from_numpy(all_codes[flat_big]),
            torch.from_numpy(all_scales_u16[flat_big]).view(torch.bfloat16),
            tlut_t,
        ).numpy().reshape(2, 4, 24 * 256)
        assert float(np.max(np.abs(got_concat - ref_big))) == 0.0

  print("[PASS] test_pack_and_read_engram_cp2")


def test_pack_dsv41_self_test() -> None:
  """Run pack_dsv41.py variable-K routed & MTP self-test."""
  pack_dsv41.run_self_test(quiet=True)
  print("[PASS] test_pack_dsv41_self_test")


def main() -> None:
  t0 = time.perf_counter()
  test_no_torch_dependency()
  test_primes_layout_and_multipliers_vs_ref()
  test_token_map_and_ngram_hash_state_vs_ref()
  test_cp2_decode_bit_exact_vs_ref()
  test_pack_and_read_engram_cp2()
  test_pack_dsv41_self_test()
  print(f"\nALL TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
  main()
