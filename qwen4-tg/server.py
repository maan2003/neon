"""OpenAI-compatible HTTP streaming server wrapping Qwen4Engine (ExclusiveMoECache + ple_cache + blk.40 MTP).

Designed for agentic tool-use harnesses such as `tau` (`~/src/inkling-agent-trials/full-one.sh`,
defaulting to `http://127.0.0.1:18474/v1`) as well as standard OpenAI Chat Completions clients.

Features:
  - Renders messages & tool schemas with Qwen4's exact GGUF Jinja2 `tokenizer.chat_template`
  - Streams `<think>...</think>` as `delta.reasoning_content`, `<tool_call><function=...><parameter=...>...</tool_call>`
    as OpenAI `delta.tool_calls` (with schema-aware parameter type coercion), and prose as `delta.content`
  - Exact multi-turn KV/GDN/PLE/MTP prefix reuse across tool turns (even if clients omit/reformat reasoning_content
    or re-serialize tool_call arguments!)
  - Startup JIT warmup before announcing readiness on `GET /v1/models`
  - ThreadingHTTPServer so `/v1/models` health checks never block behind active generation
  - Per-turn `CHAT_METRIC` structured JSON telemetry

Usage on no-plastic (acquiring ~/np-gpu.lock):
  cd ~/src/qwen4-tg && nix-shell shell.nix --run \
    "PYTHONPATH=tinygrad:. DEV=AMD python3 server.py --port 18474 --max-context 32768 --vram-budget-mb 3600"
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
import uuid

from jinja2.sandbox import ImmutableSandboxedEnvironment

_ROOT = Path(__file__).resolve().parent
if str(_ROOT / "tinygrad") not in sys.path:
  sys.path.insert(0, str(_ROOT / "tinygrad"))
if str(_ROOT) not in sys.path:
  sys.path.insert(0, str(_ROOT))


# ---------------------------------------------------------------------------
# Qwen4 Jinja2 Chat Template Compiler & Message Normalization
# ---------------------------------------------------------------------------

def compile_chat_template(source: str):
  """Compile Qwen4's GGUF Jinja2 chat_template in an ImmutableSandboxedEnvironment."""
  env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, autoescape=False)
  env.filters["tojson"] = lambda x, **kwargs: json.dumps(x, ensure_ascii=False, **kwargs)
  env.filters["items"] = lambda d: list(d.items()) if isinstance(d, dict) else list(d)

  def _reject(message: str):
    raise ValueError(message)

  env.globals["raise_exception"] = _reject
  # Qwen4 GGUF template uses HF training-mask markers `{%- generation -%}` / `{%- endgeneration -%}`
  cleaned = (
    source.replace("{%- generation -%}", "")
    .replace("{%- endgeneration -%}", "")
    .replace("{% generation %}", "")
    .replace("{% endgeneration %}", "")
  )
  return env.from_string(cleaned)


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Normalize OpenAI messages for Qwen4's GGUF chat template.

  Crucially, Qwen4's template requires `tool_calls[].function.arguments` to be a dict
  (not a JSON string as OpenAI clients send back on subsequent tool turns).
  """
  out = copy.deepcopy(messages)
  for msg in out:
    if "reasoning" in msg and "reasoning_content" not in msg:
      msg["reasoning_content"] = msg.pop("reasoning")
    for call in msg.get("tool_calls") or ():
      fn = call.get("function") if isinstance(call, dict) else None
      if not isinstance(fn, dict):
        continue
      args = fn.get("arguments")
      if isinstance(args, str):
        s = args.strip()
        if not s:
          fn["arguments"] = {}
        else:
          try:
            parsed = json.loads(s)
            fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
          except json.JSONDecodeError:
            fn["arguments"] = {"raw": args}
      elif args is None:
        fn["arguments"] = {}
  return out


def _canonical_msg_signature(msg: dict[str, Any]) -> dict[str, Any]:
  """Semantic signature of a normalized message ignoring omitted reasoning_content on assistant turns."""
  role = "system" if msg.get("role") == "developer" else msg.get("role")
  sig: dict[str, Any] = {"role": role, "content": msg.get("content") or ""}
  if role == "tool" and msg.get("tool_call_id") is not None:
    sig["tool_call_id"] = str(msg["tool_call_id"])
  if msg.get("tool_calls"):
    tcs = []
    for tc in msg["tool_calls"]:
      fn = tc.get("function") or {}
      tcs.append({"name": fn.get("name", ""), "arguments": fn.get("arguments")})
    sig["tool_calls"] = tcs
  return sig


def _build_tool_param_types(tools: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
  """Map tool_name -> {param_name: json_schema_type} for faithful Qwen4 XML parameter decoding."""
  schema_map: dict[str, dict[str, str]] = {}
  for tool in tools or ():
    if not isinstance(tool, dict):
      continue
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = fn.get("name")
    if not isinstance(name, str) or not name:
      continue
    params = fn.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else None
    ptypes: dict[str, str] = {}
    if isinstance(props, dict):
      for pname, pspec in props.items():
        if isinstance(pspec, dict):
          t = pspec.get("type")
          if isinstance(t, str):
            ptypes[pname] = t
          elif isinstance(t, list):
            non_null = [x for x in t if x != "null"]
            if len(non_null) == 1 and isinstance(non_null[0], str):
              ptypes[pname] = non_null[0]
    schema_map[name] = ptypes
  return schema_map


# ---------------------------------------------------------------------------
# Qwen4 XML Tool Call & Streaming Reasoning/Content Parser
# ---------------------------------------------------------------------------

_FUNC_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)(?:</function>|\Z)", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)


def parse_qwen4_tool_call(
  body: str,
  tool_param_types: dict[str, dict[str, str]] | None = None,
) -> tuple[str, dict[str, Any]] | None:
  """Parse a single Qwen4 `<tool_call>...</tool_call>` inner body into `(fn_name, args_dict)`.

  Supports Qwen4's native XML format:
    <function=shell>
    <parameter=command>
    ls -la
    </parameter>
    </function>
  and gracefully falls back to JSON `{"name": ..., "arguments": ...}` if a model emits JSON.
  """
  text = body.strip()
  if not text:
    return None

  # 1. Native Qwen4 XML `<function=...><parameter=...>...</parameter></function>`
  m = _FUNC_RE.search(text)
  if m is not None:
    fn_name = m.group(1).strip()
    inner = m.group(2)
    ptypes = (tool_param_types or {}).get(fn_name, {})
    args: dict[str, Any] = {}
    for pm in _PARAM_RE.finditer(inner):
      pname = pm.group(1).strip()
      raw_val = pm.group(2)
      # Qwen4 template wraps values as `<parameter=name>\n{val}\n</parameter>` -> strip at most 1 boundary newline!
      if raw_val.startswith("\n"):
        raw_val = raw_val[1:]
      if raw_val.endswith("\n"):
        raw_val = raw_val[:-1]
      expected_type = ptypes.get(pname)
      if expected_type == "string":
        args[pname] = raw_val
      elif expected_type in ("integer", "number", "boolean", "array", "object"):
        try:
          args[pname] = json.loads(raw_val)
        except json.JSONDecodeError:
          args[pname] = raw_val
      else:
        # Unknown/unspecified schema: preserve strings as-is, only decode unambiguous JSON container/bool/null/int if needed?
        # Keep string by default to avoid mangling numeric strings unless schema asks for non-string.
        args[pname] = raw_val
    return fn_name, args

  # 2. Fallback JSON format `{"name": "...", "arguments": {...}}`
  try:
    obj = json.loads(text)
    if isinstance(obj, dict) and isinstance(obj.get("name"), str):
      raw_args = obj.get("arguments", obj.get("args", {}))
      if isinstance(raw_args, str):
        raw_args = json.loads(raw_args) if raw_args.strip() else {}
      if not isinstance(raw_args, dict):
        raw_args = {"value": raw_args}
      return obj["name"], raw_args
  except json.JSONDecodeError:
    pass

  return None


def _partial_tag_suffix_len(text: str, tags: tuple[str, ...]) -> int:
  """Return length of the longest suffix of `text` that is a proper prefix of any tag in `tags`."""
  if not text or "<" not in text:
    return 0
  max_hold = 0
  for tag in tags:
    upper = min(len(text), len(tag) - 1)
    for n in range(upper, 0, -1):
      if text.endswith(tag[:n]):
        if n > max_hold:
          max_hold = n
        break
  return max_hold


class Qwen4StreamParser:
  """Incremental streaming parser for Qwen4 assistant output.

  Handles:
    - Initial `<think>` already injected by `add_generation_prompt=True` (`start_in_think=True`)
    - `</think>` transition into content (buffering post-`</think>` whitespace so pure tool-call turns
      don't emit spurious blank content before `<tool_call>`)
    - `<tool_call>...</tool_call>` blocks parsed into OpenAI `tool_calls` deltas
    - Special tokens emitted either atomically or split across arbitrary piece boundaries
  """
  STATE_THINK = "think"
  STATE_CONTENT = "content"
  STATE_TOOL = "tool"

  _THINK_TAGS = ("</think>",)
  _CONTENT_TAGS = ("<tool_call>", "<think>")
  _TOOL_TAGS = ("</tool_call>",)
  _STOP_STRINGS = ("<|im_end|>", "<|endoftext|>")

  def __init__(
    self,
    *,
    start_in_think: bool = True,
    call_prefix: str = "call_",
    tool_param_types: dict[str, dict[str, str]] | None = None,
    allowed_tools: set[str] | None = None,
  ):
    self.state = self.STATE_THINK if start_in_think else self.STATE_CONTENT
    self.call_prefix = call_prefix
    self.tool_param_types = tool_param_types or {}
    self.allowed_tools = allowed_tools

    self._buf = ""
    self._tool_buf = ""
    self._pending_ws = ""
    self._suppress_leading_ws = not start_in_think

    self.thinking_parts: list[str] = []
    self.content_parts: list[str] = []
    self.calls: list[dict[str, Any]] = []

  def feed(self, piece: str) -> list[dict[str, Any]]:
    """Feed a decoded text piece and return 0 or more OpenAI SSE `delta` dicts."""
    if not piece or piece in self._STOP_STRINGS:
      return []
    self._buf += piece
    return self._drain(final=False)

  def finish(self) -> list[dict[str, Any]]:
    """Flush any remaining buffered text at end of generation."""
    return self._drain(final=True)

  def _emit_content(self, text: str, deltas: list[dict[str, Any]]) -> None:
    if not text:
      return
    if self._suppress_leading_ws:
      stripped = text.lstrip(" \t\r\n")
      if not stripped:
        self._pending_ws += text
        return
      # Non-whitespace arrived: emit content cleanly (drop pure separator newlines right after </think>)
      self._suppress_leading_ws = False
      self._pending_ws = ""
      text = stripped
    self.content_parts.append(text)
    deltas.append({"content": text})

  def _drain(self, *, final: bool) -> list[dict[str, Any]]:
    deltas: list[dict[str, Any]] = []

    while self._buf:
      if self.state == self.STATE_THINK:
        idx = self._buf.find("</think>")
        if idx != -1:
          before = self._buf[:idx]
          if before:
            self.thinking_parts.append(before)
            deltas.append({"reasoning_content": before})
          self._buf = self._buf[idx + len("</think>") :]
          self.state = self.STATE_CONTENT
          self._suppress_leading_ws = True
          self._pending_ws = ""
          continue
        hold = 0 if final else _partial_tag_suffix_len(self._buf, self._THINK_TAGS)
        emit_len = len(self._buf) - hold
        if emit_len > 0:
          chunk = self._buf[:emit_len]
          self._buf = self._buf[emit_len:]
          self.thinking_parts.append(chunk)
          deltas.append({"reasoning_content": chunk})
        break

      if self.state == self.STATE_CONTENT:
        idx_tc = self._buf.find("<tool_call>")
        idx_th = self._buf.find("<think>")
        # Choose earliest tag if any
        candidates = [(i, tag) for i, tag in ((idx_tc, "<tool_call>"), (idx_th, "<think>")) if i != -1]
        if candidates:
          idx, tag = min(candidates, key=lambda x: x[0])
          before = self._buf[:idx]
          if before:
            self._emit_content(before, deltas)
          self._buf = self._buf[idx + len(tag) :]
          if tag == "<tool_call>":
            self.state = self.STATE_TOOL
            self._tool_buf = ""
            self._pending_ws = ""
          else:
            self.state = self.STATE_THINK
          continue
        hold = 0 if final else _partial_tag_suffix_len(self._buf, self._CONTENT_TAGS)
        emit_len = len(self._buf) - hold
        if emit_len > 0:
          chunk = self._buf[:emit_len]
          self._buf = self._buf[emit_len:]
          self._emit_content(chunk, deltas)
        break

      if self.state == self.STATE_TOOL:
        idx = self._buf.find("</tool_call>")
        if idx != -1:
          self._tool_buf += self._buf[:idx]
          self._buf = self._buf[idx + len("</tool_call>") :]
          parsed = parse_qwen4_tool_call(self._tool_buf, self.tool_param_types)
          if parsed is not None:
            fn_name, args_dict = parsed
            ix = len(self.calls)
            call_id = f"{self.call_prefix}{ix}"
            args_json = json.dumps(args_dict, ensure_ascii=False)
            call = {
              "id": call_id,
              "type": "function",
              "function": {"name": fn_name, "arguments": args_json},
            }
            self.calls.append(call)
            deltas.append({"tool_calls": [{"index": ix, **call}]})
          else:
            # Malformed tool call: surface raw text as content rather than silently dropping it
            raw_fallback = f"<tool_call>{self._tool_buf}</tool_call>"
            self._suppress_leading_ws = False
            self._emit_content(raw_fallback, deltas)
          self._tool_buf = ""
          self.state = self.STATE_CONTENT
          self._suppress_leading_ws = True
          self._pending_ws = ""
          continue
        if final:
          # Stream ended mid-tool-call (e.g. max_tokens): try best-effort parse if <function=...> present, else emit raw
          self._tool_buf += self._buf
          self._buf = ""
          if self._tool_buf:
            self._suppress_leading_ws = False
            self._emit_content(f"<tool_call>{self._tool_buf}", deltas)
            self._tool_buf = ""
          break
        hold = _partial_tag_suffix_len(self._buf, self._TOOL_TAGS)
        take = len(self._buf) - hold
        if take > 0:
          self._tool_buf += self._buf[:take]
          self._buf = self._buf[take:]
        break

    return deltas

  def assistant_message(self) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(self.content_parts) or None}
    if self.thinking_parts:
      msg["reasoning_content"] = "".join(self.thinking_parts)
    if self.calls:
      msg["tool_calls"] = self.calls
    return msg


# ---------------------------------------------------------------------------
# Multi-Turn Chat Session Controller
# ---------------------------------------------------------------------------

class ChatController:
  """Bridges OpenAI Chat Completions requests to `Qwen4Engine` with exact multi-turn prefix reuse."""

  def __init__(
    self,
    engine: Any,
    *,
    model_ids: tuple[str, ...] = ("inkling", "qwen4-35b-a3b"),
    default_temperature: float = 0.7,
    default_top_p: float = 0.95,
    default_top_k: int = 20,
    default_max_tokens: int = 4096,
  ):
    self.engine = engine
    self.tok = engine.tokenizer
    self.model_ids = model_ids
    self.default_temperature = default_temperature
    self.default_top_p = default_top_p
    self.default_top_k = default_top_k
    self.default_max_tokens = default_max_tokens
    self._lock = threading.Lock()

    tmpl_src = getattr(self.tok, "chat_template", None) or (getattr(engine, "kv", {}) or {}).get("tokenizer.chat_template")
    if not tmpl_src:
      raise ValueError("Qwen4 chat_template missing from tokenizer / GGUF kv")
    self.template = compile_chat_template(tmpl_src)

    # Stop token IDs: `<|im_end|>` (248046) and `<|endoftext|>` (248044)
    stop_ids: set[int] = set()
    if getattr(self.tok, "eos_id", None) is not None:
      stop_ids.add(int(self.tok.eos_id))
    specials = getattr(self.tok, "_special_tokens", {}) or {}
    for s_tok in ("<|im_end|>", "<|endoftext|>"):
      if s_tok in specials:
        stop_ids.add(int(specials[s_tok]))
    self.stop_ids = frozenset(stop_ids)
    self.im_end_id = int(specials.get("<|im_end|>", getattr(self.tok, "eos_id", 0)))

    # Previous turn state for robust multi-turn KV prefix reuse even if clients strip reasoning_content
    # Tuple: (tools_sig, effort_key, n_msgs, canonical_sigs, rendered_prefix, committed_ids, trailing_uncommitted)
    self._prev: tuple[str, tuple[Any, ...], int, list[dict[str, Any]], str, list[int], list[int]] | None = None

  def _render(
    self,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    reasoning_effort: str | None,
    enable_thinking: bool | None,
    preserve_thinking: bool | None,
  ) -> str:
    kwargs: dict[str, Any] = {
      "messages": messages,
      "tools": tools or None,
      "add_generation_prompt": add_generation_prompt,
    }
    if reasoning_effort is not None:
      kwargs["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
      kwargs["enable_thinking"] = enable_thinking
    if preserve_thinking is not None:
      kwargs["preserve_thinking"] = preserve_thinking
    return self.template.render(**kwargs)

  def _resolve_prompt_ids(
    self,
    norm_messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    reasoning_effort: str | None,
    enable_thinking: bool | None,
    preserve_thinking: bool | None,
  ) -> tuple[list[int], bool, str]:
    """Build exact token IDs, reusing engine.cached_ids seamlessly when this turn extends the last turn."""
    tools_sig = json.dumps(tools, sort_keys=True, ensure_ascii=False)
    effort_key = (reasoning_effort, enable_thinking, preserve_thinking)
    full_prompt = self._render(
      norm_messages,
      tools,
      add_generation_prompt=True,
      reasoning_effort=reasoning_effort,
      enable_thinking=enable_thinking,
      preserve_thinking=preserve_thinking,
    )

    prev = self._prev
    if (
      prev is not None
      and prev[0] == tools_sig
      and prev[1] == effort_key
      and len(norm_messages) > prev[2]
      and self.engine.cached_ids == prev[5]
      and len(prev[5]) > 0
    ):
      old_n, old_sigs, old_rendered, old_cached, old_trailing = prev[2], prev[3], prev[4], prev[5], prev[6]
      # Check semantic prefix match (works both when client echoes reasoning_content AND when client strips it!)
      cur_prefix_sigs = [_canonical_msg_signature(m) for m in norm_messages[:old_n]]
      if cur_prefix_sigs == old_sigs:
        # Render the client's prefix so we slice off the EXACT new suffix messages!
        cur_rendered_prefix = self._render(
          norm_messages[:old_n],
          tools,
          add_generation_prompt=False,
          reasoning_effort=reasoning_effort,
          enable_thinking=enable_thinking,
          preserve_thinking=preserve_thinking,
        )
        if full_prompt.startswith(cur_rendered_prefix):
          suffix_text = full_prompt[len(cur_rendered_prefix) :]
          # Note: rendered assistant turn ends with `<|im_end|>\n`; sampled tokens end at `<|im_end|>` (no `\n`).
          # Combine any uncommitted trailing tokens (e.g. `<|im_end|>`) + `\n` + suffix_text!
          if old_trailing:
            glue_ids = list(old_trailing)
            if glue_ids[-1] == self.im_end_id:
              suffix_ids = self.tok.encode("\n" + suffix_text)
            else:
              suffix_ids = self.tok.encode("<|im_end|>\n" + suffix_text)
          elif old_cached[-1] == self.im_end_id:
            glue_ids = []
            suffix_ids = self.tok.encode("\n" + suffix_text)
          else:
            glue_ids = []
            suffix_ids = self.tok.encode("<|im_end|>\n" + suffix_text)
          return list(old_cached) + glue_ids + suffix_ids, True, full_prompt

    return self.tok.encode(full_prompt), False, full_prompt

  def complete(
    self,
    req: dict[str, Any],
    emit: Callable[[dict[str, Any] | None, str | None, dict[str, Any] | None], None],
  ) -> dict[str, Any]:
    """Execute one OpenAI Chat Completions turn (streaming via `emit` and returning final summary dict)."""
    with self._lock:
      t_req = time.perf_counter()
      raw_messages = req.get("messages")
      if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages must be a non-empty list")

      tool_choice = req.get("tool_choice", "auto")
      tools = [] if tool_choice == "none" else (req.get("tools") or [])
      norm_messages = normalize_messages(raw_messages)

      reasoning_effort = req.get("reasoning_effort")
      enable_thinking = req.get("enable_thinking")
      preserve_thinking = req.get("preserve_thinking")
      if reasoning_effort is None and isinstance(req.get("chat_template_kwargs"), dict):
        ctk = req["chat_template_kwargs"]
        reasoning_effort = ctk.get("reasoning_effort")
        if enable_thinking is None:
          enable_thinking = ctk.get("enable_thinking")
        if preserve_thinking is None:
          preserve_thinking = ctk.get("preserve_thinking")

      prompt_ids, reused, full_prompt = self._resolve_prompt_ids(
        norm_messages,
        tools,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking,
      )
      if not reused:
        self.engine.reset()
      self._prev = None

      max_ctx = int(getattr(self.engine.config, "max_context", 32768))
      avail_ctx = max_ctx - len(prompt_ids)
      if avail_ctx < 1:
        raise ValueError(f"prompt length ({len(prompt_ids)}) exceeds max_context ({max_ctx})")

      req_max = req.get("max_completion_tokens")
      if req_max is None:
        req_max = req.get("max_tokens")
      max_tokens = min(avail_ctx, int(req_max) if req_max is not None else self.default_max_tokens)
      if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")

      temperature = self.default_temperature if req.get("temperature") is None else float(req["temperature"])
      top_p = self.default_top_p if req.get("top_p") is None else float(req["top_p"])
      top_k = self.default_top_k if req.get("top_k") is None else int(req["top_k"])
      seed = int(req.get("seed") or 0)

      # Check whether prompt ended with `<think>` (thinking active) or `</think>` (effort=off)
      start_in_think = full_prompt.endswith("<think>")
      rid = uuid.uuid4().hex
      tool_param_types = _build_tool_param_types(tools)
      allowed_tools = set(tool_param_types.keys()) if tools else None
      parser = Qwen4StreamParser(
        start_in_think=start_in_think,
        call_prefix=f"call_{rid[:12]}_",
        tool_param_types=tool_param_types,
        allowed_tools=allowed_tools,
      )

      decode = self.tok.stream_decoder()
      emit({"role": "assistant"}, None, None)

      emitted_ids: list[int] = []
      hit_stop = False
      t_first_tok: float | None = None
      t_first_delta: float | None = None
      t_gen_start: float | None = None

      for chunk, meta in self.engine.generate_tokens(
        prompt_ids,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        stop_ids=self.stop_ids,
      ):
        now = time.perf_counter()
        if t_first_tok is None:
          t_first_tok = now
          t_gen_start = now
        for tid in chunk:
          emitted_ids.append(int(tid))
          if tid in self.stop_ids:
            hit_stop = True
            break
          piece = decode(tid)
          for delta in parser.feed(piece):
            emit(delta, None, None)
            if t_first_delta is None:
              t_first_delta = time.perf_counter() - t_req
        if hit_stop:
          break

      # Flush incremental UTF-8 decoder & parser tail
      tail_piece = decode(None)
      if tail_piece:
        for delta in parser.feed(tail_piece):
          emit(delta, None, None)
          if t_first_delta is None:
            t_first_delta = time.perf_counter() - t_req
      for delta in parser.finish():
        emit(delta, None, None)
        if t_first_delta is None:
          t_first_delta = time.perf_counter() - t_req

      t_end = time.perf_counter()
      m = self.engine.last_metrics
      finish_reason = "length" if (not hit_stop and len(emitted_ids) >= max_tokens) else ("tool_calls" if parser.calls else "stop")

      # Save reusable multi-turn prefix state on clean completion
      if finish_reason != "length" and self.engine.cached_ids:
        all_ids = prompt_ids + emitted_ids
        committed = list(self.engine.cached_ids)
        if len(committed) <= len(all_ids) and all_ids[: len(committed)] == committed:
          trailing = all_ids[len(committed) :]
          transcript = norm_messages + [normalize_messages([parser.assistant_message()])[0]]
          tools_sig = json.dumps(tools, sort_keys=True, ensure_ascii=False)
          effort_key = (reasoning_effort, enable_thinking, preserve_thinking)
          sigs = [_canonical_msg_signature(msg) for msg in transcript]
          rendered_prefix = self._render(
            transcript,
            tools,
            add_generation_prompt=False,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
          )
          self._prev = (tools_sig, effort_key, len(transcript), sigs, rendered_prefix, committed, trailing)

      gen_count = len(emitted_ids)
      gen_s = (t_end - t_gen_start) if t_gen_start is not None else 0.0
      cached_toks = int(getattr(m, "cached_prefix_tokens", 0))
      new_toks = int(getattr(m, "prefill_tokens", len(prompt_ids) - cached_toks))
      pp_s = float(getattr(m, "prefill_s", 0.0))
      pp_tok_s = float(getattr(m, "pp_tps", new_toks / max(pp_s, 1e-9)))
      ttft_s = (t_first_tok - t_req) if t_first_tok is not None else (t_end - t_req)
      tg_tok_s = float(getattr(m, "steady_tg_tps", gen_count / max(gen_s, 1e-9)))
      if tg_tok_s <= 0.0 and gen_count > 0:
        tg_tok_s = gen_count / max(gen_s, 1e-9)

      usage = {
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": gen_count,
        "total_tokens": len(prompt_ids) + gen_count,
        "prompt_tokens_details": {"cached_tokens": cached_toks},
      }
      metric_row = {
        "request": rid,
        "seed": seed,
        "reused": bool(reused),
        "cached_tokens": cached_toks,
        "new_tokens": new_toks,
        "pp_s": round(pp_s, 4),
        "pp_tok_s": round(pp_tok_s, 2),
        "ttft_s": round(ttft_s, 4),
        "first_delta_s": round(t_first_delta, 4) if t_first_delta is not None else None,
        "generated": gen_count,
        "gen_s": round(gen_s, 4),
        "tg_tok_s": round(tg_tok_s, 2),
        "tok_per_round": round(float(getattr(m, "tok_per_round", 1.0)), 3),
        "acceptance_rate": round(float(getattr(m, "accept_rate", 0.0)), 4),
        "accept_hist": getattr(m, "accept_hist", {}),
        "moe_hit_rate": round(float(getattr(m, "cache_decode_hit_rate", 0.0)), 4),
        "ple_hit_rate": round(float(getattr(m, "ple_hit_rate", 0.0)), 4),
        "tools": len(parser.calls),
        "finish_reason": finish_reason,
        "wall_s": round(t_end - t_req, 4),
      }
      print("CHAT_METRIC", json.dumps(metric_row, ensure_ascii=False), flush=True)

      emit({}, finish_reason, None)
      if isinstance(req.get("stream_options"), dict) and req["stream_options"].get("include_usage"):
        emit(None, None, usage)

      return {
        "message": parser.assistant_message(),
        "finish_reason": finish_reason,
        "usage": usage,
        "metric": metric_row,
      }


# ---------------------------------------------------------------------------
# HTTP Server (ThreadingHTTPServer so /v1/models never blocks!)
# ---------------------------------------------------------------------------

def make_http_server(
  controller: ChatController,
  host: str = "127.0.0.1",
  port: int = 18474,
  record_requests: str | None = None,
) -> ThreadingHTTPServer:
  """Construct a ThreadingHTTPServer serving `/v1/models`, `/health`, and `/v1/chat/completions`."""
  record_path = Path(record_requests) if record_requests else None
  record_lock = threading.Lock()
  record_turn = [0]
  if record_path is not None:
    record_path.parent.mkdir(parents=True, exist_ok=True)

  class OpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
      # Keep server stdout clean for CHAT_READY / CHAT_METRIC lines
      return

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
      body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
      self.send_response(code)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Connection", "close")
      self.end_headers()
      self.wfile.write(body)

    def do_GET(self) -> None:
      path = self.path.split("?", 1)[0]
      if path in ("/v1/models", "/models"):
        now = int(time.time())
        self._send_json(200, {
          "object": "list",
          "data": [
            {"id": mid, "object": "model", "created": now, "owned_by": "local"}
            for mid in controller.model_ids
          ],
        })
        return
      if path in ("/health", "/v1/health"):
        self._send_json(200, {"status": "ok", "models": list(controller.model_ids)})
        return
      self._send_json(404, {"error": {"message": f"unknown path: {path}", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
      path = self.path.split("?", 1)[0]
      if path not in ("/v1/chat/completions", "/chat/completions"):
        self._send_json(404, {"error": {"message": f"unknown path: {path}", "type": "invalid_request_error"}})
        return

      try:
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= (16 << 20):
          raise ValueError(f"invalid Content-Length: {length}")
        req = json.loads(self.rfile.read(length))
        if not isinstance(req, dict):
          raise ValueError("request body must be a JSON object")
      except (ValueError, json.JSONDecodeError) as exc:
        self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
        return

      if record_path is not None:
        with record_lock:
          rec = {"turn": record_turn[0], "ts": time.time(), "body": req}
          record_turn[0] += 1
          with record_path.open("a", encoding="utf-8") as rf:
            rf.write(json.dumps(rec, ensure_ascii=False) + "\n")

      req_model = str(req.get("model") or controller.model_ids[0])
      stream = bool(req.get("stream", False))
      stream_id = "chatcmpl-" + uuid.uuid4().hex
      created = int(time.time())

      if not stream:
        try:
          res = controller.complete(req, lambda _d, _f, _u: None)
          self._send_json(200, {
            "id": stream_id,
            "object": "chat.completion",
            "created": created,
            "model": req_model,
            "choices": [{
              "index": 0,
              "message": res["message"],
              "finish_reason": res["finish_reason"],
            }],
            "usage": res["usage"],
          })
        except Exception as exc:
          traceback.print_exc()
          self._send_json(500, {"error": {"message": str(exc), "type": "inference_error"}})
        return

      # Streaming SSE response (chunked-free close-delimited SSE, matches chat_api.py / tau expectations!)
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("Connection", "close")
      self.end_headers()

      def _send_sse(data: str) -> None:
        self.wfile.write(("data: " + data + "\n\n").encode("utf-8"))
        self.wfile.flush()

      def _emit(delta: dict[str, Any] | None, finish: str | None, usage: dict[str, Any] | None) -> None:
        chunk_obj: dict[str, Any] = {
          "id": stream_id,
          "object": "chat.completion.chunk",
          "created": created,
          "model": req_model,
          "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if usage is not None:
          chunk_obj["usage"] = usage
        _send_sse(json.dumps(chunk_obj, ensure_ascii=False))

      try:
        controller.complete(req, _emit)
        _send_sse("[DONE]")
      except (BrokenPipeError, ConnectionResetError):
        pass
      except Exception as exc:
        traceback.print_exc()
        try:
          _send_sse(json.dumps({"error": {"message": str(exc), "type": "inference_error"}}, ensure_ascii=False))
        except (BrokenPipeError, ConnectionResetError):
          pass

  class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

  return ReusableThreadingHTTPServer((host, port), OpenAIHandler)


# ---------------------------------------------------------------------------
# Startup JIT Warmup & CLI Entrypoint
# ---------------------------------------------------------------------------

def warmup_engine(
  engine: Any,
  warmup_tokens: int = 16,
  *,
  temperature: float = 0.7,
  warmup_sparse: bool = False,
) -> None:
  """Capture prefill, verify, and drafter TinyJits before opening `/v1/models`."""
  if warmup_tokens <= 0:
    return
  t0 = time.perf_counter()
  tok = engine.tokenizer
  chunk_size = int(getattr(engine.config, "chunk_size", 32))
  # Exercise both full chunk prefill (chunk_size) and tail prefill (+5) + several speculative rounds!
  seed_text = "Write a short hello world in Python. " * 6
  base_ids = tok.encode(seed_text)
  def _tile_ids(n: int) -> list[int]:
    if len(base_ids) < n:
      return (base_ids * (n // max(len(base_ids), 1) + 1))[:n]
    return base_ids[:n]

  ids = _tile_ids(chunk_size + 5)
  engine.reset()
  for _chunk, _meta in engine.generate_tokens(
    ids,
    max_tokens=warmup_tokens,
    temperature=temperature,
    top_p=0.95,
    top_k=20,
    seed=1,
  ):
    pass
  max_ctx = int(getattr(engine.config, "max_context", 0))
  sparse_tag = ""
  if warmup_sparse and max_ctx > 2056:
    sparse_len = min(max_ctx - max(warmup_tokens, 8), max(2052 + 5, chunk_size + 5))
    engine.reset()
    for _chunk, _meta in engine.generate_tokens(
      _tile_ids(sparse_len),
      max_tokens=min(warmup_tokens, 8),
      temperature=temperature,
      top_p=0.95,
      top_k=20,
      seed=2,
    ):
      pass
    sparse_tag = f" +sparse({sparse_len})"
  engine.reset()
  print(f"CHAT_WARMUP {time.perf_counter() - t0:.2f}s ({warmup_tokens} tok{sparse_tag})", flush=True)


def main() -> int:
  from engine import DEFAULT_DFLASH2_DIR, DEFAULT_MODEL, EngineConfig, Qwen4Engine

  ap = argparse.ArgumentParser(description="OpenAI-compatible streaming server for Qwen4-35B-A3B (Qwen4Engine)")
  ap.add_argument("--host", default="127.0.0.1")
  ap.add_argument("--port", type=int, default=18474)
  ap.add_argument("--model", default=DEFAULT_MODEL)
  ap.add_argument("--model-ids", default="inkling,qwen4-35b-a3b", help="Comma-separated model IDs advertised on /v1/models")
  ap.add_argument("--max-context", type=int, default=32768)
  ap.add_argument("--vram-budget-mb", type=float, default=0.0, help="Dynamic VRAM cache budget MiB (0 = auto-max: ~4471 @ 32k, ~4842 @ 16k, ~5120 @ 4k)")
  ap.add_argument("--evict-mode", choices=("sdma", "nvme"), default="sdma")
  ap.add_argument("--sync-swaps", action="store_true")
  ap.add_argument("--max-promotes-per-step", type=int, default=4)
  ap.add_argument("--ple-cache-mb", type=int, default=20)
  ap.add_argument("--ple-workers", type=int, default=24)
  ap.add_argument("--drafter", choices=("mtp", "dflash2"), default="mtp", help="Speculative drafter: mtp (blk.40) or dflash2 (0 blk.40 loaded)")
  ap.add_argument("--verify-k", type=int, default=None, help="DFlash-2 / speculative K (overrides --drafts; default 3 for dflash2)")
  ap.add_argument("--dynamic-k", default=None, help="Confidence-gated dynamic verify K choices for DFlash-2 (e.g. '3,5' or '3,4')")
  ap.add_argument("--dynamic-k-thresh", type=float, default=0.35, help="Prefix draft probability threshold for dynamic K extension (default: 0.35)")
  ap.add_argument("--dflash-dir", default=DEFAULT_DFLASH2_DIR, help="Path to RadixArk/Qwen4-35B-A3B-Dflash2 directory")
  ap.add_argument("--dflash-dtype", choices=("q8", "fp16", "bf16"), default="q8", help="DFlash-2 weight dtype (default: q8 = 290 MiB VRAM)")
  ap.add_argument("--dflash-codebooks-device", choices=("host", "vram", "cpu"), default="host", help="DFlash-2 selector codebooks placement (default: host = 0 VRAM)")
  ap.add_argument("--block-verification", action=argparse.BooleanOptionalAction, default=True, help="Lossless SGLang block verification for stochastic DFlash-2")
  ap.add_argument("--dflash-kv-window", type=int, default=2048, help="DFlash-2 sliding-window KV size (max 2048)")
  ap.add_argument("--drafts", type=int, default=None, help="Speculative K (default: 3 for dflash2, 2 for mtp)")
  ap.add_argument("--chunk-size", type=int, default=64)
  ap.add_argument("--blk40-vram", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--pad-sdot4", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--fuse-draft", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--snapshot-device", default="AMD:0")
  ap.add_argument("--kv-device", default="AMD:0", help="QSA KV cache placement: AMD:0 (VRAM), AMD:0:host (PCIe DDR5 +660 MiB @ 32K, 0 hops!), AMD:0:host:all, AMD:1, auto")
  ap.add_argument("--warmup-tokens", type=int, default=16, help="Tokens to warm up TinyJit before binding /v1/models")
  ap.add_argument("--warmup-sparse", action="store_true", help="Also pre-warm sparse QSA prefill/verify JIT (>2048 ctx) during startup warmup")
  ap.add_argument("--default-temperature", type=float, default=0.7)
  ap.add_argument("--default-top-p", type=float, default=0.95)
  ap.add_argument("--default-top-k", type=int, default=20)
  ap.add_argument("--hot-profile", default=None, help="Optional JSON hot-expert profile to preload straight into VRAM at startup")
  ap.add_argument("--save-hot-profile", default=None, help="Optional path to save updated hot-expert profile JSON on clean shutdown")
  ap.add_argument("--stop-file", default=None, help="Optional sentinel file path; server exits cleanly when it appears")
  ap.add_argument("--record-requests", default=None, help="Optional JSONL path to append each /v1/chat/completions request ({turn, ts, body})")
  args = ap.parse_args()

  dyn_k = None
  if args.dynamic_k:
    from dflash2_qwen4 import parse_dynamic_k
    dyn_k = parse_dynamic_k(args.dynamic_k)
  eff_drafts = dyn_k[0] if dyn_k is not None else (args.verify_k if args.verify_k is not None else (args.drafts if args.drafts is not None else (3 if args.drafter == "dflash2" else 2)))
  cfg = EngineConfig(
    model_path=args.model,
    max_context=args.max_context,
    vram_budget_mb=args.vram_budget_mb,
    evict_mode=args.evict_mode,
    sync_swaps=args.sync_swaps,
    max_promotes_per_step=args.max_promotes_per_step,
    hot_profile_path=args.hot_profile,
    ple_cache_mb=args.ple_cache_mb,
    ple_workers=args.ple_workers,
    n_draft=eff_drafts,
    chunk_size=args.chunk_size,
    blk40_vram=(False if args.drafter == "dflash2" else args.blk40_vram),
    snapshot_device=args.snapshot_device,
    kv_device=args.kv_device,
    pad_sdot4=args.pad_sdot4,
    fuse_draft=args.fuse_draft,
    drafter=args.drafter,
    dflash_dir=os.path.expanduser(args.dflash_dir),
    dflash_dtype=args.dflash_dtype,
    dflash_codebooks_device=args.dflash_codebooks_device,
    dflash_block_verification=args.block_verification,
    dflash_kv_window=args.dflash_kv_window,
    dflash_dynamic_k=dyn_k,
    dflash_dynamic_k_thresh=args.dynamic_k_thresh,
  )

  engine = Qwen4Engine.from_gguf(cfg, verbose=True)
  try:
    warmup_engine(
      engine,
      warmup_tokens=args.warmup_tokens,
      temperature=args.default_temperature,
      warmup_sparse=args.warmup_sparse,
    )
    model_ids = tuple(m.strip() for m in args.model_ids.split(",") if m.strip())
    controller = ChatController(
      engine,
      model_ids=model_ids or ("inkling", "qwen4-35b-a3b"),
      default_temperature=args.default_temperature,
      default_top_p=args.default_top_p,
      default_top_k=args.default_top_k,
    )
    httpd = make_http_server(controller, host=args.host, port=args.port, record_requests=args.record_requests)
    stop_event = threading.Event()

    def _handle_sig(_signum, _frame):
      stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    rec_tag = f" record={args.record_requests}" if args.record_requests else ""
    k_tag = f"dynamic_k={','.join(str(x) for x in dyn_k)}@{args.dynamic_k_thresh:.2f}" if dyn_k is not None else f"k={eff_drafts}"
    print(f"CHAT_READY http://{args.host}:{args.port}/v1 models={list(controller.model_ids)} max_context={args.max_context} drafter={args.drafter} {k_tag}{rec_tag}", flush=True)
    stop_path = Path(args.stop_file) if args.stop_file else None
    httpd.timeout = 0.25
    try:
      while not stop_event.is_set():
        if stop_path is not None and stop_path.exists():
          break
        httpd.handle_request()
    finally:
      httpd.server_close()
  finally:
    if args.save_hot_profile and engine.cache is not None:
      try:
        saved = engine.cache.save_hot_profile(args.save_hot_profile)
        print(f"CHAT_HOT_PROFILE_SAVED {saved} ({saved.stat().st_size / 1024:.1f} KiB)", flush=True)
      except Exception:
        traceback.print_exc()
    engine.close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
