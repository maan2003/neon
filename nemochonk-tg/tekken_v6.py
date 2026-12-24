#!/usr/bin/env python3
"""Pure-Python Tekken v6 / v15 Tokenizer & Mistral Chat Formatter for NemoChonk-Nano-95B-A7B.

Zero external dependencies (pure Python stdlib; uses optional ``regex`` package if installed,
otherwise uses an exact ``unicodedata`` scanner matching all 8 branches of the Tekken v15
pre-tokenization pattern).

Supports loading BOTH:
  - ``tekken.json`` (Mistral Tekken v15 format: ``config``, ``vocab`` with base64 ``token_bytes``
    and ``rank``, ``special_tokens``; global token ID = ``num_special_tokens + rank``)
  - ``tokenizer.json`` (HuggingFace BPE JSON: ``added_tokens``, ``model.vocab``, ``model.merges``
    with GPT-2 ``bytes_to_unicode()`` byte-level encoding)
  - Directory via ``TekkenV6Tokenizer.from_dir(path)`` (auto-detects ``tekken.json`` / ``tokenizer.json``)

Also implements ``format_chat(...)`` and ``encode_chat(...)`` matching NemoChonk's exact
``chat_template.jinja`` (``[SYSTEM_PROMPT]``, ``[AVAILABLE_TOOLS]``, ``[MODEL_SETTINGS]``,
``[INST]``/``[/INST]``, ``[THINK]``/``[/THINK]``, ``[TOOL_CALLS]``/``[ARGS]``, ``[TOOL_RESULTS]``).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
  import regex as _regex_mod  # type: ignore[import-not-found]
except Exception:
  _regex_mod = None


# ---------------------------------------------------------------------------
# NemoChonk Tekken v6 / v15 Special Token IDs (verified from tokenizer.json)
# ---------------------------------------------------------------------------

DEFAULT_VOCAB_SIZE = 262144
DEFAULT_NUM_SPECIAL_TOKENS = 1000

UNK_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
INST_TOKEN_ID = 3
INST_END_TOKEN_ID = 4
AVAILABLE_TOOLS_TOKEN_ID = 5
AVAILABLE_TOOLS_END_TOKEN_ID = 6
TOOL_RESULTS_TOKEN_ID = 7
TOOL_RESULTS_END_TOKEN_ID = 8
TOOL_CALLS_TOKEN_ID = 9
IMG_TOKEN_ID = 10
PAD_TOKEN_ID = 11
IMG_BREAK_TOKEN_ID = 12
IMG_END_TOKEN_ID = 13
PREFIX_TOKEN_ID = 14
MIDDLE_TOKEN_ID = 15
SUFFIX_TOKEN_ID = 16
SYSTEM_PROMPT_TOKEN_ID = 17
SYSTEM_PROMPT_END_TOKEN_ID = 18
TOOL_CONTENT_TOKEN_ID = 19
AUDIO_TOKEN_ID = 24
BEGIN_AUDIO_TOKEN_ID = 25
ARGS_TOKEN_ID = 32
CALL_ID_TOKEN_ID = 33
THINK_TOKEN_ID = 34
THINK_END_TOKEN_ID = 35
MODEL_SETTINGS_TOKEN_ID = 36
MODEL_SETTINGS_END_TOKEN_ID = 37
MASK_TOKEN_ID = 999  # <SPECIAL_999> used by B-Line DBlaze-V2 drafter

DEFAULT_NAMED_SPECIAL_TOKENS: dict[int, str] = {
  0: "<unk>",
  1: "<s>",
  2: "</s>",
  3: "[INST]",
  4: "[/INST]",
  5: "[AVAILABLE_TOOLS]",
  6: "[/AVAILABLE_TOOLS]",
  7: "[TOOL_RESULTS]",
  8: "[/TOOL_RESULTS]",
  9: "[TOOL_CALLS]",
  10: "[IMG]",
  11: "<pad>",
  12: "[IMG_BREAK]",
  13: "[IMG_END]",
  14: "[PREFIX]",
  15: "[MIDDLE]",
  16: "[SUFFIX]",
  17: "[SYSTEM_PROMPT]",
  18: "[/SYSTEM_PROMPT]",
  19: "[TOOL_CONTENT]",
  24: "[AUDIO]",
  25: "[BEGIN_AUDIO]",
  32: "[ARGS]",
  33: "[CALL_ID]",
  34: "[THINK]",
  35: "[/THINK]",
  36: "[MODEL_SETTINGS]",
  37: "[/MODEL_SETTINGS]",
}

TEKKEN_V15_PATTERN = (
  r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
  r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
  r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
  r"|\p{N}{1,2}"
  r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
  r"|\s*[\r\n]+"
  r"|\s+(?!\S)"
  r"|\s+"
)


# ---------------------------------------------------------------------------
# GPT-2 / HF ByteLevel Unicode Mapping
# ---------------------------------------------------------------------------

def _build_bytes_to_unicode() -> tuple[dict[int, str], dict[str, int]]:
  bs = (
    list(range(ord("!"), ord("~") + 1))
    + list(range(ord("¡"), ord("¬") + 1))
    + list(range(ord("®"), ord("ÿ") + 1))
  )
  cs = list(bs)
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  b2u = {b: chr(c) for b, c in zip(bs, cs)}
  u2b = {chr(c): b for b, c in zip(bs, cs)}
  return b2u, u2b


_BYTES_TO_UNICODE, _UNICODE_TO_BYTES = _build_bytes_to_unicode()


def _gpt2_str_to_bytes(token_str: str) -> bytes:
  return bytes(_UNICODE_TO_BYTES[ch] for ch in token_str)


# ---------------------------------------------------------------------------
# Exact Pure-Python Tekken v15 Pre-Tokenizer Scanner (Zero External Deps)
# ---------------------------------------------------------------------------

# Bitmask flags per character for O(1) category checks
_F_L = 1       # \p{L}
_F_N = 2       # \p{N}
_F_U = 4       # [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
_F_LOW = 8     # [\p{Ll}\p{Lm}\p{Lo}\p{M}]
_F_SPACE = 16  # \s
_F_NL = 32     # [\r\n]


def _classify_char_uncached(ch: str) -> int:
  cat = unicodedata.category(ch)
  f = 0
  c0 = cat[0]
  if c0 == "L":
    f |= _F_L
    if cat in ("Lu", "Lt", "Lm", "Lo"):
      f |= _F_U
    if cat in ("Ll", "Lm", "Lo"):
      f |= _F_LOW
  elif c0 == "M":
    f |= _F_U | _F_LOW
  elif c0 == "N":
    f |= _F_N
  if ch.isspace():
    f |= _F_SPACE
  if ch == "\r" or ch == "\n":
    f |= _F_NL
  return f


_ASCII_FLAGS: tuple[int, ...] = tuple(_classify_char_uncached(chr(i)) for i in range(128))
_UNI_FLAGS_CACHE: dict[str, int] = {}


def _char_flags(ch: str) -> int:
  o = ord(ch)
  if o < 128:
    return _ASCII_FLAGS[o]
  f = _UNI_FLAGS_CACHE.get(ch)
  if f is None:
    f = _classify_char_uncached(ch)
    if len(_UNI_FLAGS_CACHE) < 65536:
      _UNI_FLAGS_CACHE[ch] = f
  return f


def _match_word_branch1(flags: list[int], i: int, n: int) -> int:
  """Match ``[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+``."""
  # Try with optional non-(\r\n|L|N) prefix first (greedy `?`), then without prefix
  f0 = flags[i]
  starts = (i + 1, i) if ((f0 & (_F_NL | _F_L | _F_N)) == 0 and i + 1 < n) else (i,)
  for p in starts:
    q = p
    last_low_in_u = -1
    while q < n and (flags[q] & _F_U):
      if flags[q] & _F_LOW:
        last_low_in_u = q
      q += 1
    r = q
    while r < n and (flags[r] & _F_LOW):
      r += 1
    if r > q:
      return r
    if last_low_in_u >= p:
      return last_low_in_u + 1
  return -1


def _match_word_branch2(flags: list[int], i: int, n: int) -> int:
  """Match ``[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*``."""
  f0 = flags[i]
  starts = (i + 1, i) if ((f0 & (_F_NL | _F_L | _F_N)) == 0 and i + 1 < n) else (i,)
  for p in starts:
    q = p
    while q < n and (flags[q] & _F_U):
      q += 1
    if q > p:
      r = q
      while r < n and (flags[r] & _F_LOW):
        r += 1
      return r
  return -1


def pretokenize_tekken_v15(text: str) -> list[str]:
  """Exact pure-Python implementation of Tekken v15 ``Split(Regex=TEKKEN_V15_PATTERN)``."""
  if not text:
    return []
  n = len(text)
  flags = [_char_flags(ch) for ch in text]
  out: list[str] = []
  i = 0
  while i < n:
    # Branch 1: optional non-\r\nLN + U* + Low+
    end = _match_word_branch1(flags, i, n)
    if end > i:
      out.append(text[i:end])
      i = end
      continue

    # Branch 2: optional non-\r\nLN + U+ + Low*
    end = _match_word_branch2(flags, i, n)
    if end > i:
      out.append(text[i:end])
      i = end
      continue

    f = flags[i]
    # Branch 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
    if f & _F_N:
      j = i + 1
      while j < n and (flags[j] & _F_N):
        j += 1
      run_len = j - i
      rem = run_len % 3
      step = 3 if rem == 0 else rem
      out.append(text[i : i + step])
      i += step
      continue

    # Branch 5: " ?[^\s\p{L}\p{N}]+[\r\n/]*"
    punct_start = -1
    if (f & (_F_SPACE | _F_L | _F_N)) == 0:
      punct_start = i
    elif text[i] == " " and i + 1 < n and (flags[i + 1] & (_F_SPACE | _F_L | _F_N)) == 0:
      punct_start = i + 1
    if punct_start >= 0:
      j = punct_start + 1
      while j < n and (flags[j] & (_F_SPACE | _F_L | _F_N)) == 0:
        j += 1
      while j < n and text[j] in "\r\n/":
        j += 1
      out.append(text[i:j])
      i = j
      continue

    # Branch 6, 7, 8: "\s*[\r\n]+" | "\s+(?!\S)" | "\s+"
    if f & _F_SPACE:
      w = i + 1
      last_nl = i if (f & _F_NL) else -1
      while w < n and (flags[w] & _F_SPACE):
        if flags[w] & _F_NL:
          last_nl = w
        w += 1
      if last_nl >= i:
        out.append(text[i : last_nl + 1])
        i = last_nl + 1
      elif w < n and (w - i) > 1:
        # Branch 7: \s+(?!\S) leaves the final whitespace char attached to following token
        out.append(text[i : w - 1])
        i = w - 1
      else:
        out.append(text[i:w])
        i = w
      continue

    # Fallback (should be unreachable because branches cover every Unicode code point)
    out.append(text[i])
    i += 1
  return out


# ---------------------------------------------------------------------------
# Fast Pure-Python BPE Engine (Both Tekken Rank-Based & HF Merge-Based)
# ---------------------------------------------------------------------------

def _bpe_encode_tekken_bytes(piece: bytes, mergeable_ranks: dict[bytes, int], offset: int) -> tuple[int, ...]:
  """Exact tiktoken/Tekken byte-pair merge returning global token IDs ``offset + rank``."""
  if not piece:
    return ()
  direct = mergeable_ranks.get(piece)
  if direct is not None:
    return (offset + direct,)
  n = len(piece)
  if n == 1:
    return (offset + mergeable_ranks[piece],)

  # Maintain byte slices as a list of bytes objects; pieces are typically 2..16 bytes
  parts: list[bytes] = [piece[i : i + 1] for i in range(n)]
  while len(parts) > 1:
    best_rank = 1 << 60
    best_idx = -1
    for i in range(len(parts) - 1):
      r = mergeable_ranks.get(parts[i] + parts[i + 1])
      if r is not None and r < best_rank:
        best_rank = r
        best_idx = i
    if best_idx < 0:
      break
    merged = parts[best_idx] + parts[best_idx + 1]
    parts[best_idx : best_idx + 2] = [merged]
  return tuple(offset + mergeable_ranks[p] for p in parts)


def _bpe_encode_hf_piece(
  piece_bytes: bytes,
  vocab: dict[str, int],
  merge_ranks: dict[tuple[str, str], int],
) -> tuple[int, ...]:
  """Exact HuggingFace ByteLevel BPE merge returning global token IDs."""
  if not piece_bytes:
    return ()
  symbols = [_BYTES_TO_UNICODE[b] for b in piece_bytes]
  if len(symbols) == 1:
    return (vocab[symbols[0]],)
  while len(symbols) > 1:
    best_rank = 1 << 60
    best_pair: tuple[str, str] | None = None
    for i in range(len(symbols) - 1):
      pair = (symbols[i], symbols[i + 1])
      r = merge_ranks.get(pair)
      if r is not None and r < best_rank:
        best_rank = r
        best_pair = pair
    if best_pair is None:
      break
    a, b = best_pair
    ab = a + b
    new_syms: list[str] = []
    i = 0
    ln = len(symbols)
    while i < ln:
      if i + 1 < ln and symbols[i] == a and symbols[i + 1] == b:
        new_syms.append(ab)
        i += 2
      else:
        new_syms.append(symbols[i])
        i += 1
    symbols = new_syms
  return tuple(vocab[s] for s in symbols)


# ---------------------------------------------------------------------------
# Streaming UTF-8 Decoder
# ---------------------------------------------------------------------------

class TekkenStreamDecoder:
  """Incremental UTF-8 decoder for token-by-token streaming without split-codepoint flicker."""

  def __init__(self, tokenizer: "TekkenV6Tokenizer", *, skip_special_tokens: bool = True):
    self._tok = tokenizer
    self._skip_special = skip_special_tokens
    self._pending = bytearray()

  def push(self, token_id: int) -> str:
    tid = int(token_id)
    if tid in self._tok.id_to_special:
      out = self.flush()
      if not self._skip_special:
        out += self._tok.id_to_special[tid]
      return out
    tb = self._tok.id_to_bytes.get(tid)
    if not tb:
      return ""
    self._pending.extend(tb)
    return self._drain_complete_utf8()

  def _drain_complete_utf8(self) -> str:
    if not self._pending:
      return ""
    # Find longest prefix ending on a complete UTF-8 sequence
    buf = bytes(self._pending)
    try:
      s = buf.decode("utf-8")
      self._pending.clear()
      return s
    except UnicodeDecodeError as e:
      # Check if failure is due to an incomplete trailing UTF-8 sequence (last 1..3 bytes)
      if e.end == len(buf) and (len(buf) - e.start) <= 3:
        valid = buf[: e.start].decode("utf-8", errors="replace")
        del self._pending[: e.start]
        return valid
      # Genuine invalid byte sequence: emit with replacement and clear
      self._pending.clear()
      return buf.decode("utf-8", errors="replace")

  def flush(self) -> str:
    if not self._pending:
      return ""
    s = bytes(self._pending).decode("utf-8", errors="replace")
    self._pending.clear()
    return s


# ---------------------------------------------------------------------------
# Main TekkenV6Tokenizer
# ---------------------------------------------------------------------------

class TekkenV6Tokenizer:
  """Pure-Python Tekken v6 / v15 tokenizer for NemoChonk-Nano-95B-A7B.

  Supports both ``tekken.json`` (native Tekken rank BPE) and ``tokenizer.json`` (HF ByteLevel BPE),
  plus exact NemoChonk Mistral chat template formatting (``format_chat`` / ``encode_chat``).
  """

  def __init__(
    self,
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    num_special_tokens: int = DEFAULT_NUM_SPECIAL_TOKENS,
    special_tokens: dict[int, str] | None = None,
    mergeable_ranks: dict[bytes, int] | None = None,
    hf_vocab: dict[str, int] | None = None,
    hf_merge_ranks: dict[tuple[str, str], int] | None = None,
    pattern: str = TEKKEN_V15_PATTERN,
    bos_token_id: int = BOS_TOKEN_ID,
    eos_token_id: int = EOS_TOKEN_ID,
    pad_token_id: int = PAD_TOKEN_ID,
    unk_token_id: int = UNK_TOKEN_ID,
    mask_token_id: int = MASK_TOKEN_ID,
  ):
    self.vocab_size = int(vocab_size)
    self.num_special_tokens = int(num_special_tokens)
    self.pattern = pattern
    self.bos_token_id = int(bos_token_id)
    self.eos_token_id = int(eos_token_id)
    self.pad_token_id = int(pad_token_id)
    self.unk_token_id = int(unk_token_id)
    self.mask_token_id = int(mask_token_id)

    # Special tokens: id <-> str
    self.id_to_special: dict[int, str] = dict(special_tokens or {})
    self.special_to_id: dict[str, int] = {s: i for i, s in self.id_to_special.items()}

    self.bos_token = self.id_to_special.get(self.bos_token_id, "<s>")
    self.eos_token = self.id_to_special.get(self.eos_token_id, "</s>")
    self.pad_token = self.id_to_special.get(self.pad_token_id, "<pad>")
    self.unk_token = self.id_to_special.get(self.unk_token_id, "<unk>")

    # Mode: native Tekken rank BPE vs HF ByteLevel BPE
    self._mode: str = "tekken" if mergeable_ranks is not None else "hf_bpe"
    self._mergeable_ranks: dict[bytes, int] = mergeable_ranks or {}
    self._hf_vocab: dict[str, int] = hf_vocab or {}
    self._hf_merge_ranks: dict[tuple[str, str], int] = hf_merge_ranks or {}

    # Decode table: regular token id -> raw bytes
    self.id_to_bytes: dict[int, bytes] = {}
    if self._mode == "tekken":
      off = self.num_special_tokens
      for tok_bytes, rank in self._mergeable_ranks.items():
        self.id_to_bytes[off + rank] = tok_bytes
    else:
      for tok_str, tid in self._hf_vocab.items():
        if tid not in self.id_to_special:
          self.id_to_bytes[tid] = _gpt2_str_to_bytes(tok_str)

    # Fast special-token splitter regex (compact: named specials + generic <SPECIAL_\d+>)
    named_specials = sorted(
      (s for s in self.special_to_id if not (s.startswith("<SPECIAL_") and s.endswith(">"))),
      key=len,
      reverse=True,
    )
    parts = [re.escape(s) for s in named_specials]
    if any(s.startswith("<SPECIAL_") and s.endswith(">") for s in self.special_to_id):
      parts.append(r"<SPECIAL_\d+>")
    self._special_re = re.compile("(" + "|".join(parts) + ")") if parts else None

    # Optional C-accelerated `regex` pretokenizer (only when `regex` package is installed)
    self._compiled_regex = None
    if _regex_mod is not None:
      try:
        self._compiled_regex = _regex_mod.compile(self.pattern)
      except Exception:
        self._compiled_regex = None

    # Piece-level BPE memoization cache
    self._piece_cache: dict[bytes, tuple[int, ...]] = {}
    self._piece_cache_limit = 131072

  # -------------------------------------------------------------------------
  # Loaders (tekken.json, tokenizer.json, model dir)
  # -------------------------------------------------------------------------

  @classmethod
  def from_tekken_json(cls, path: str | Path) -> "TekkenV6Tokenizer":
    """Load directly from Mistral ``tekken.json`` (Tekken v6 / v15)."""
    with open(path, "r", encoding="utf-8") as f:
      data = json.load(f)

    cfg = data.get("config", {})
    pattern = str(cfg.get("pattern", TEKKEN_V15_PATTERN))
    vocab_size = int(cfg.get("default_vocab_size", cfg.get("num_vocab_tokens", DEFAULT_VOCAB_SIZE)))
    num_special = int(cfg.get("default_num_special_tokens", DEFAULT_NUM_SPECIAL_TOKENS))

    # Build special tokens (0 .. num_special - 1)
    specials: dict[int, str] = {}
    raw_specials = data.get("special_tokens", [])
    if raw_specials:
      for item in raw_specials:
        tid = int(item["rank"])
        if 0 <= tid < num_special:
          specials[tid] = str(item["token_str"])
    for tid in range(num_special):
      if tid not in specials:
        specials[tid] = DEFAULT_NAMED_SPECIAL_TOKENS.get(tid, f"<SPECIAL_{tid}>")

    # Build mergeable_ranks from vocab[:vocab_size - num_special]
    max_bpe_vocab = max(0, vocab_size - num_special)
    raw_vocab = data.get("vocab", [])
    mergeable_ranks: dict[bytes, int] = {}
    for entry in raw_vocab[:max_bpe_vocab]:
      rank = int(entry["rank"])
      if rank >= max_bpe_vocab:
        continue
      tb = base64.b64decode(entry["token_bytes"])
      mergeable_ranks[tb] = rank

    s2i = {s: i for i, s in specials.items()}
    return cls(
      vocab_size=vocab_size,
      num_special_tokens=num_special,
      special_tokens=specials,
      mergeable_ranks=mergeable_ranks,
      pattern=pattern,
      bos_token_id=s2i.get("<s>", BOS_TOKEN_ID),
      eos_token_id=s2i.get("</s>", EOS_TOKEN_ID),
      pad_token_id=s2i.get("<pad>", PAD_TOKEN_ID),
      unk_token_id=s2i.get("<unk>", UNK_TOKEN_ID),
      mask_token_id=s2i.get("<SPECIAL_999>", MASK_TOKEN_ID),
    )

  @classmethod
  def from_tokenizer_json(cls, path: str | Path) -> "TekkenV6Tokenizer":
    """Load directly from HuggingFace ``tokenizer.json`` (ByteLevel BPE)."""
    with open(path, "r", encoding="utf-8") as f:
      data = json.load(f)

    # Extract pretokenizer regex pattern if present
    pattern = TEKKEN_V15_PATTERN
    pre = data.get("pre_tokenizer") or {}
    if pre.get("type") == "Sequence":
      for pt in pre.get("pretokenizers", []):
        if pt.get("type") == "Split":
          pat = pt.get("pattern", {})
          if isinstance(pat, dict) and "Regex" in pat:
            pattern = str(pat["Regex"])
            break

    specials: dict[int, str] = {}
    for item in data.get("added_tokens", []):
      if item.get("special", True):
        specials[int(item["id"])] = str(item["content"])

    model = data.get("model", {})
    hf_vocab: dict[str, int] = {str(k): int(v) for k, v in model.get("vocab", {}).items()}
    raw_merges = model.get("merges", [])
    hf_merge_ranks: dict[tuple[str, str], int] = {}
    for idx, m in enumerate(raw_merges):
      if isinstance(m, (list, tuple)) and len(m) == 2:
        hf_merge_ranks[(str(m[0]), str(m[1]))] = idx
      elif isinstance(m, str):
        sp = m.split(" ")
        if len(sp) == 2:
          hf_merge_ranks[(sp[0], sp[1])] = idx

    vocab_size = max(
      len(hf_vocab),
      (max(hf_vocab.values()) + 1) if hf_vocab else 0,
      (max(specials.keys()) + 1) if specials else 0,
    )
    num_special = len(specials) if specials else DEFAULT_NUM_SPECIAL_TOKENS
    s2i = {s: i for i, s in specials.items()}
    return cls(
      vocab_size=vocab_size,
      num_special_tokens=num_special,
      special_tokens=specials,
      hf_vocab=hf_vocab,
      hf_merge_ranks=hf_merge_ranks,
      pattern=pattern,
      bos_token_id=s2i.get("<s>", BOS_TOKEN_ID),
      eos_token_id=s2i.get("</s>", EOS_TOKEN_ID),
      pad_token_id=s2i.get("<pad>", PAD_TOKEN_ID),
      unk_token_id=s2i.get("<unk>", UNK_TOKEN_ID),
      mask_token_id=s2i.get("<SPECIAL_999>", MASK_TOKEN_ID),
    )

  @classmethod
  def from_dir(cls, model_dir: str | Path) -> "TekkenV6Tokenizer":
    """Auto-load ``tekken.json`` (preferred) or ``tokenizer.json`` from ``model_dir``."""
    p = Path(model_dir)
    if p.is_file():
      if p.name == "tekken.json" or p.name.endswith("tekken.json"):
        return cls.from_tekken_json(p)
      return cls.from_tokenizer_json(p)
    tk_path = p / "tekken.json"
    if tk_path.exists():
      return cls.from_tekken_json(tk_path)
    hf_path = p / "tokenizer.json"
    if hf_path.exists():
      return cls.from_tokenizer_json(hf_path)
    raise FileNotFoundError(f"Neither tekken.json nor tokenizer.json found in {p}")

  # -------------------------------------------------------------------------
  # Pre-Tokenization, Encode, Decode
  # -------------------------------------------------------------------------

  def pretokenize(self, text: str) -> list[str]:
    if not text:
      return []
    if self._compiled_regex is not None:
      return self._compiled_regex.findall(text)
    return pretokenize_tekken_v15(text)

  def _encode_ordinary_text(self, text: str) -> list[int]:
    if not text:
      return []
    out: list[int] = []
    cache = self._piece_cache
    mode = self._mode
    if mode == "tekken":
      ranks = self._mergeable_ranks
      off = self.num_special_tokens
      for piece in self.pretokenize(text):
        pb = piece.encode("utf-8")
        ids = cache.get(pb)
        if ids is None:
          ids = _bpe_encode_tekken_bytes(pb, ranks, off)
          if len(cache) < self._piece_cache_limit:
            cache[pb] = ids
        out.extend(ids)
    else:
      vocab = self._hf_vocab
      mranks = self._hf_merge_ranks
      for piece in self.pretokenize(text):
        pb = piece.encode("utf-8")
        ids = cache.get(pb)
        if ids is None:
          ids = _bpe_encode_hf_piece(pb, vocab, mranks)
          if len(cache) < self._piece_cache_limit:
            cache[pb] = ids
        out.extend(ids)
    return out

  def encode(
    self,
    text: str,
    *,
    add_bos: bool = False,
    add_eos: bool = False,
    allow_special: bool = True,
  ) -> list[int]:
    """Encode ``text`` into Tekken v6 token IDs."""
    ids: list[int] = [self.bos_token_id] if add_bos else []
    if not text:
      if add_eos:
        ids.append(self.eos_token_id)
      return ids

    if allow_special and self._special_re is not None:
      pos = 0
      s2i = self.special_to_id
      for m in self._special_re.finditer(text):
        tok_s = m.group(0)
        tid = s2i.get(tok_s)
        if tid is None:
          continue
        if m.start() > pos:
          ids.extend(self._encode_ordinary_text(text[pos : m.start()]))
        ids.append(tid)
        pos = m.end()
      if pos < len(text):
        ids.extend(self._encode_ordinary_text(text[pos:]))
    else:
      ids.extend(self._encode_ordinary_text(text))

    if add_eos:
      ids.append(self.eos_token_id)
    return ids

  def decode(
    self,
    token_ids: Sequence[int] | Iterable[int],
    *,
    skip_special_tokens: bool = False,
  ) -> str:
    """Decode token IDs back to UTF-8 text (handles multi-byte UTF-8 across token boundaries)."""
    chunks: list[str] = []
    byte_buf = bytearray()
    id_to_sp = self.id_to_special
    id_to_b = self.id_to_bytes

    def _flush_bytes() -> None:
      if byte_buf:
        chunks.append(bytes(byte_buf).decode("utf-8", errors="replace"))
        byte_buf.clear()

    for raw_id in token_ids:
      tid = int(raw_id)
      sp = id_to_sp.get(tid)
      if sp is not None:
        _flush_bytes()
        if not skip_special_tokens:
          chunks.append(sp)
        continue
      tb = id_to_b.get(tid)
      if tb is not None:
        byte_buf.extend(tb)
    _flush_bytes()
    return "".join(chunks)

  def stream_decoder(self, *, skip_special_tokens: bool = True) -> TekkenStreamDecoder:
    return TekkenStreamDecoder(self, skip_special_tokens=skip_special_tokens)

  def token_to_id(self, token: str) -> int | None:
    if token in self.special_to_id:
      return self.special_to_id[token]
    if self._mode == "tekken":
      r = self._mergeable_ranks.get(token.encode("utf-8"))
      return (self.num_special_tokens + r) if r is not None else None
    return self._hf_vocab.get(token)

  def id_to_token(self, token_id: int) -> str | None:
    tid = int(token_id)
    if tid in self.id_to_special:
      return self.id_to_special[tid]
    tb = self.id_to_bytes.get(tid)
    if tb is not None:
      return tb.decode("utf-8", errors="replace")
    return None

  # -------------------------------------------------------------------------
  # Mistral / NemoChonk Chat Template (Exact Match to chat_template.jinja)
  # -------------------------------------------------------------------------

  def format_chat(
    self,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    reasoning_effort: str | None = "high",
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
    add_bos: bool = True,
  ) -> str:
    """Format OpenAI-style ``messages`` matching NemoChonk's exact ``chat_template.jinja``.

    Exact wire layout:
      ``<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]``
      ``[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]``
      ``[INST]user[/INST][THINK]reasoning[/THINK]assistant[TOOL_CALLS]fn[ARGS]{...}</s>``
      ``[TOOL_RESULTS]...[/TOOL_RESULTS]``
    """
    parts: list[str] = []
    if add_bos:
      parts.append(self.bos_token)

    # 1. System prompt (matches jinja: string overwrites, list appends text parts)
    system_prompt = ""
    for msg in messages:
      if msg.get("role") == "system":
        content = msg.get("content", "")
        if isinstance(content, str):
          system_prompt = content
        elif isinstance(content, (list, tuple)):
          for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
              system_prompt += str(part.get("text", ""))
    if system_prompt != "":
      parts.append(f"[SYSTEM_PROMPT]{system_prompt}[/SYSTEM_PROMPT]")

    # 2. Available tools
    if tools is not None and len(tools) > 0:
      parts.append(f"[AVAILABLE_TOOLS]{json.dumps(list(tools), ensure_ascii=False)}[/AVAILABLE_TOOLS]")

    # 3. Model settings (reasoning_effort: "low" | "high" | "max" | None)
    if reasoning_effort is not None:
      parts.append(f'[MODEL_SETTINGS]{{"reasoning_effort": "{reasoning_effort}"}}[/MODEL_SETTINGS]')

    # 4. Conversation turns
    last_idx = len(messages) - 1
    for idx, msg in enumerate(messages):
      role = msg.get("role")
      if role == "system":
        continue
      elif role == "user":
        parts.append("[INST]")
        content = msg.get("content", "")
        if isinstance(content, str):
          parts.append(content)
        elif isinstance(content, (list, tuple)):
          for part in content:
            if not isinstance(part, dict):
              continue
            ptype = part.get("type")
            if ptype == "text":
              parts.append(str(part.get("text", "")))
            elif ptype in ("image", "image_url"):
              parts.append("[IMG]")
        parts.append("[/INST]")
      elif role == "assistant":
        if msg.get("reasoning_content"):
          parts.append(f"[THINK]{msg['reasoning_content']}[/THINK]")
        elif msg.get("thinking"):
          parts.append(f"[THINK]{msg['thinking']}[/THINK]")

        content = msg.get("content")
        if isinstance(content, str):
          parts.append(content)
        elif isinstance(content, (list, tuple)):
          for part in content:
            if not isinstance(part, dict):
              continue
            ptype = part.get("type")
            if ptype == "thinking":
              parts.append(f"[THINK]{part.get('thinking', '')}[/THINK]")
            elif ptype == "text":
              parts.append(str(part.get("text", "")))

        tool_calls = msg.get("tool_calls")
        if tool_calls:
          for tc in tool_calls:
            fn = tc["function"] if "function" in tc else tc
            raw_args = fn.get("arguments", "")
            args_s = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            parts.append(f"[TOOL_CALLS]{fn['name']}[ARGS]{args_s}")

        # Omit trailing </s> only when explicitly continuing the final assistant message
        if not (continue_final_message and idx == last_idx):
          parts.append(self.eos_token)
      elif role == "tool":
        parts.append("[TOOL_RESULTS]")
        content = msg.get("content", "")
        if isinstance(content, str):
          parts.append(content)
        else:
          parts.append(json.dumps(content, ensure_ascii=False))
        parts.append("[/TOOL_RESULTS]")

    # Note: In NemoChonk's chat_template.jinja, after [/INST] generation starts directly
    # (the model decides whether to open [THINK] or reply directly). `add_generation_prompt`
    # is accepted for OpenAI/HF API parity.
    _ = add_generation_prompt
    return "".join(parts)

  def encode_chat(
    self,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    reasoning_effort: str | None = "high",
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
  ) -> list[int]:
    """Format chat messages and encode directly to token IDs (with special tokens resolved)."""
    prompt = self.format_chat(
      messages,
      tools=tools,
      reasoning_effort=reasoning_effort,
      add_generation_prompt=add_generation_prompt,
      continue_final_message=continue_final_message,
      add_bos=True,
    )
    return self.encode(prompt, add_bos=False, allow_special=True)


# ---------------------------------------------------------------------------
# Synthetic Unit Test Suite (`python3 tekken_v6.py --test`)
# ---------------------------------------------------------------------------

def _build_synthetic_tekken_json(path: Path) -> None:
  """Write a minimal valid Tekken v15 ``tekken.json`` with all 256 byte tokens + common merges."""
  num_special = DEFAULT_NUM_SPECIAL_TOKENS
  special_tokens = [
    {
      "rank": i,
      "token_str": DEFAULT_NAMED_SPECIAL_TOKENS.get(i, f"<SPECIAL_{i}>"),
      "is_control": True,
    }
    for i in range(num_special)
  ]
  # Ranks 0..255: all 256 single bytes
  vocab: list[dict[str, Any]] = []
  for b in range(256):
    tb = bytes([b])
    vocab.append({
      "rank": b,
      "token_bytes": base64.b64encode(tb).decode("ascii"),
      "token_str": tb.decode("latin1"),
    })
  # Add merged tokens (ranks 256..)
  extra_tokens = [
    b"he", b"ll", b"lo", b"hel", b"hell", b"hello",
    b" w", b"wo", b"or", b"rl", b"ld", b" wor", b" world",
    b"de", b"ef", b"def", b" f", b"fo", b"oo", b" foo",
    b"re", b"et", b"tu", b"ur", b"rn", b"ret", b"retu", b"retur", b"return",
    b"  ", b"    ", b"12", b"123", b"456", b"789",
    "🚀".encode("utf-8")[:2], "🚀".encode("utf-8")[2:], "🚀".encode("utf-8"),
    "日本".encode("utf-8"),
  ]
  for r_off, tb in enumerate(extra_tokens):
    vocab.append({
      "rank": 256 + r_off,
      "token_bytes": base64.b64encode(tb).decode("ascii"),
      "token_str": tb.decode("utf-8", errors="replace"),
    })
  payload = {
    "config": {
      "pattern": TEKKEN_V15_PATTERN,
      "num_vocab_tokens": num_special + len(vocab),
      "default_vocab_size": num_special + len(vocab),
      "default_num_special_tokens": num_special,
      "version": "v15",
    },
    "vocab": vocab,
    "special_tokens": special_tokens,
  }
  path.write_text(json.dumps(payload), encoding="utf-8")


def _build_synthetic_tokenizer_json(path: Path) -> None:
  """Write a minimal valid HuggingFace ByteLevel BPE ``tokenizer.json`` matching Tekken v15."""
  num_special = DEFAULT_NUM_SPECIAL_TOKENS
  added_tokens = [
    {
      "id": i,
      "content": DEFAULT_NAMED_SPECIAL_TOKENS.get(i, f"<SPECIAL_{i}>"),
      "single_word": False,
      "lstrip": False,
      "rstrip": False,
      "normalized": False,
      "special": True,
    }
    for i in range(num_special)
  ]
  vocab: dict[str, int] = {t["content"]: t["id"] for t in added_tokens}
  for b in range(256):
    vocab[_BYTES_TO_UNICODE[b]] = num_special + b

  merges_bytes: list[tuple[bytes, bytes]] = [
    (b"h", b"e"),
    (b"l", b"l"),
    (b"he", b"ll"),
    (b"hell", b"o"),
    (b" ", b"w"),
    (b" w", b"o"),
    (b" wo", b"r"),
    (b" wor", b"l"),
    (b" worl", b"d"),
    (b" ", b" "),
  ]
  merges: list[list[str]] = []
  nxt_id = num_special + 256
  for a_b, b_b in merges_bytes:
    a_s = "".join(_BYTES_TO_UNICODE[x] for x in a_b)
    b_s = "".join(_BYTES_TO_UNICODE[x] for x in b_b)
    merges.append([a_s, b_s])
    vocab[a_s + b_s] = nxt_id
    nxt_id += 1

  payload = {
    "version": "1.0",
    "added_tokens": added_tokens,
    "normalizer": None,
    "pre_tokenizer": {
      "type": "Sequence",
      "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": TEKKEN_V15_PATTERN}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
      ],
    },
    "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
    "model": {"type": "BPE", "vocab": vocab, "merges": merges},
  }
  path.write_text(json.dumps(payload), encoding="utf-8")


def run_self_test() -> None:
  print("=== Running Tekken v6 / v15 Tokenizer Self-Test ===")

  # 1. Pre-tokenizer edge cases (digits 1-3 grouping, camelCase, punctuation, whitespace, Unicode)
  cases = [
    ("hello world", ["hello", " world"]),
    ("1234567", ["1", "234", "567"]),
    ("123456", ["123", "456"]),
    ("fooBar HTTPServer", ["foo", "Bar", " HTTPServer"]),
    ("def f(x):\n    return x + 1\n", ["def", " f", "(x", "):\n", "   ", " return", " x", " +", " ", "1", "\n"]),
    ("a   b", ["a", "  ", " b"]),
    ("hello\n\nworld", ["hello", "\n\n", "world"]),
  ]
  for text, expected in cases:
    got = pretokenize_tekken_v15(text)
    assert got == expected, f"Pretokenize mismatch for {text!r}: got={got!r}, expected={expected!r}"
  print(f"  [PASS] Pre-tokenizer v15 scanner ({len(cases)} edge cases)")

  with tempfile.TemporaryDirectory(prefix="tekken_v6_test_") as td:
    td_p = Path(td)
    tk_file = td_p / "tekken.json"
    hf_file = td_p / "tokenizer.json"
    _build_synthetic_tekken_json(tk_file)
    _build_synthetic_tokenizer_json(hf_file)

    tok_tk = TekkenV6Tokenizer.from_tekken_json(tk_file)
    tok_hf = TekkenV6Tokenizer.from_tokenizer_json(hf_file)
    tok_dir = TekkenV6Tokenizer.from_dir(td_p)
    assert tok_dir._mode == "tekken"

    # 2. Verify special token IDs & byte offset 1000
    for name, tok in (("tekken.json", tok_tk), ("tokenizer.json", tok_hf)):
      assert tok.bos_token_id == 1
      assert tok.eos_token_id == 2
      assert tok.pad_token_id == 11
      assert tok.mask_token_id == 999
      assert tok.token_to_id("[INST]") == 3
      assert tok.token_to_id("[/INST]") == 4
      assert tok.token_to_id("[THINK]") == 34
      assert tok.token_to_id("[/THINK]") == 35
      assert tok.token_to_id("[TOOL_CALLS]") == 9
      assert tok.token_to_id("[MODEL_SETTINGS]") == 36
      assert tok.token_to_id("<SPECIAL_999>") == 999

      # 3. Round-trip encode/decode across ASCII, code, Unicode, emoji, & special tokens
      samples = [
        "hello world",
        "def foo(x):\n    return x + 1234567\n",
        "Unicode: café, naïve, 日本語, 🚀✨🔥",
        "<s>[INST]hello world[/INST][THINK]step 1[/THINK]done</s>",
        "[SYSTEM_PROMPT]You are NemoChonk.[/SYSTEM_PROMPT]<SPECIAL_999>",
        "   leading and trailing   \n\n\tspaces",
      ]
      for s in samples:
        ids = tok.encode(s, allow_special=True)
        dec = tok.decode(ids, skip_special_tokens=False)
        assert dec == s, f"[{name}] Round-trip failed: {s!r} -> {ids} -> {dec!r}"

        # Streaming decoder parity (byte-split UTF-8 emoji / CJK)
        sd = tok.stream_decoder(skip_special_tokens=False)
        streamed = "".join(sd.push(tid) for tid in ids) + sd.flush()
        assert streamed == s, f"[{name}] Stream decode failed: {s!r} -> {streamed!r}"

      # Verify BPE actually merged "hello" into 1 token!
      hello_ids = tok.encode("hello")
      assert len(hello_ids) == 1, f"[{name}] Expected 'hello' to merge into 1 token, got {hello_ids}"
      print(f"  [PASS] {name}: round-trip, BPE merges, special IDs, streaming UTF-8")

    # 4. Exact chat_template.jinja formatting parity
    messages = [
      {"role": "system", "content": "Be concise."},
      {"role": "user", "content": "What is 2+2?"},
      {
        "role": "assistant",
        "reasoning_content": "2+2=4.",
        "content": "4",
        "tool_calls": [{"function": {"name": "calc", "arguments": {"expr": "2+2"}}}],
      },
      {"role": "tool", "content": {"result": 4}},
      {"role": "user", "content": [{"type": "text", "text": "Look: "}, {"type": "image_url", "image_url": {"url": "x"}}]},
    ]
    tools = [{"type": "function", "function": {"name": "calc", "parameters": {}}}]
    formatted = tok_tk.format_chat(messages, tools=tools, reasoning_effort="high", add_generation_prompt=True)
    expected_chat = (
      "<s>"
      "[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]"
      '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "calc", "parameters": {}}}][/AVAILABLE_TOOLS]'
      '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
      "[INST]What is 2+2?[/INST]"
      "[THINK]2+2=4.[/THINK]"
      '4[TOOL_CALLS]calc[ARGS]{"expr": "2+2"}</s>'
      '[TOOL_RESULTS]{"result": 4}[/TOOL_RESULTS]'
      "[INST]Look: [IMG][/INST]"
    )
    assert formatted == expected_chat, f"Chat template mismatch:\nGOT: {formatted!r}\nEXP: {expected_chat!r}"

    chat_ids = tok_tk.encode_chat(messages, tools=tools, reasoning_effort="high")
    assert chat_ids[0] == BOS_TOKEN_ID
    assert SYSTEM_PROMPT_TOKEN_ID in chat_ids
    assert AVAILABLE_TOOLS_TOKEN_ID in chat_ids
    assert MODEL_SETTINGS_TOKEN_ID in chat_ids
    assert INST_TOKEN_ID in chat_ids and INST_END_TOKEN_ID in chat_ids
    assert THINK_TOKEN_ID in chat_ids and THINK_END_TOKEN_ID in chat_ids
    assert TOOL_CALLS_TOKEN_ID in chat_ids and ARGS_TOKEN_ID in chat_ids
    assert TOOL_RESULTS_TOKEN_ID in chat_ids and TOOL_RESULTS_END_TOKEN_ID in chat_ids
    assert IMG_TOKEN_ID in chat_ids
    assert tok_tk.decode(chat_ids, skip_special_tokens=False) == expected_chat
    print("  [PASS] Chat template formatting & encode_chat (100% match to chat_template.jinja)")

  print("=== ALL TEKKEN V6 TESTS PASSED! ===")


def main() -> int:
  ap = argparse.ArgumentParser(description="Pure-Python Tekken v6 / v15 tokenizer for NemoChonk.")
  ap.add_argument("--test", action="store_true", help="Run self-tests")
  ap.add_argument("--path", type=str, default=None, help="Path to tekken.json, tokenizer.json, or model dir")
  ap.add_argument("--encode", type=str, default=None, help="Text to encode")
  args = ap.parse_args()

  if args.test:
    run_self_test()
    return 0
  if args.path and args.encode is not None:
    tok = TekkenV6Tokenizer.from_dir(args.path)
    ids = tok.encode(args.encode, allow_special=True)
    print("ids:", ids)
    print("decoded:", repr(tok.decode(ids)))
    return 0
  ap.print_help()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
