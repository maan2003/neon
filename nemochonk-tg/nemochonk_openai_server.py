#!/usr/bin/env python3
"""OpenAI-compatible /v1/chat/completions HTTP/1.1 + SSE server backed by `nemochonk-rs --stdio-worker`.

Supports real upstream Tau (`run_tau.py`) with:
  - Exact Tekken v6 tokenizer + `chat_template.jinja` (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`,
    `[MODEL_SETTINGS]`, `[INST]`, `[THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[TOOL_RESULTS]`)
  - Real-time SSE token streaming (`delta.reasoning_content`, `delta.content`, `delta.tool_calls`)
  - Semantic multi-turn reasoning preservation so live GPU prefix cache stays ~100% hot even
    when a client strips `reasoning_content` from assistant history
  - Per-turn & cumulative aggregate decode t/s, acceptance rate (`acc`), and prefill pp/s logs
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tekken_v6 import TekkenV6Tokenizer

TOK_EOS = 2
TOK_THINK_OPEN = 34
TOK_THINK_CLOSE = 35
TOK_TOOL_CALLS = 9
TOK_ARGS = 32


class StreamUtf8:
  """Incremental UTF-8 decoder safe across multi-byte token boundaries."""

  def __init__(self) -> None:
    self._buf = bytearray()

  def push(self, b: bytes) -> str:
    if not b:
      return ""
    self._buf.extend(b)
    # Find longest valid UTF-8 prefix
    n = len(self._buf)
    for cut in range(n, max(0, n - 4) - 1, -1):
      try:
        s = bytes(self._buf[:cut]).decode("utf-8")
        del self._buf[:cut]
        return s
      except UnicodeDecodeError:
        continue
    return ""

  def flush(self) -> str:
    if not self._buf:
      return ""
    s = bytes(self._buf).decode("utf-8", errors="replace")
    self._buf.clear()
    return s


def normalize_messages(messages: list[dict], prev_reasoning_by_idx: dict[int, str]) -> list[dict]:
  """Normalize OpenAI/Tau messages (developer->system, preserve prior assistant reasoning)."""
  out: list[dict] = []
  for idx, m in enumerate(messages):
    nm = dict(m)
    if nm.get("role") == "developer":
      nm["role"] = "system"
    if nm.get("role") == "assistant" and not nm.get("reasoning_content") and not nm.get("thinking"):
      if idx in prev_reasoning_by_idx:
        nm["reasoning_content"] = prev_reasoning_by_idx[idx]
    out.append(nm)
  return out


class NemoChonkWorker:
  def __init__(self, cmd: list[str], tok: TekkenV6Tokenizer, default_max_tokens: int, max_context: int):
    self.tok = tok
    self.default_max_tokens = default_max_tokens
    self.max_context = max_context
    self.lock = threading.Lock()
    self.proc = subprocess.Popen(
      cmd,
      stdin=subprocess.PIPE,
      stdout=subprocess.PIPE,
      stderr=sys.stderr,
      text=True,
      bufsize=1,
    )
    assert self.proc.stdout is not None and self.proc.stdin is not None
    ready = self.proc.stdout.readline().strip()
    if ready != "READY":
      raise RuntimeError(f"nemochonk-rs worker failed to become READY (got {ready!r})")

    # Multi-turn reasoning cache + aggregate telemetry
    self.prev_reasoning_by_idx: dict[int, str] = {}
    self.prev_msg_count: int = 0
    self.turn_num: int = 0
    self.tot_gen: int = 0
    self.tot_steps: int = 0
    self.tot_dec_s: float = 0.0
    self.tot_new_pp: int = 0
    self.tot_pp_s: float = 0.0

  def generate_stream(self, prompt_ids: list[int], max_tokens: int):
    assert self.proc.stdin is not None and self.proc.stdout is not None
    req = json.dumps({"prompt_ids": prompt_ids, "max_tokens": max_tokens})
    self.proc.stdin.write(req + "\n")
    self.proc.stdin.flush()
    while True:
      line = self.proc.stdout.readline()
      if not line:
        raise RuntimeError("nemochonk-rs worker EOF")
      obj = json.loads(line)
      if "error" in obj:
        raise RuntimeError(obj["error"])
      if "t" in obj:
        yield ("tok", int(obj["t"]))
      elif obj.get("done"):
        yield ("done", obj)
        break


def make_handler(worker: NemoChonkWorker, model_id: str, reasoning_effort: str):
  class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
      pass

    def _send_json(self, code: int, obj: dict) -> None:
      body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
      self.send_response(code)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
      self.wfile.flush()

    def _read_body(self) -> bytes:
      te = (self.headers.get("Transfer-Encoding") or "").lower()
      if "chunked" in te:
        chunks = bytearray()
        while True:
          sz_line = self.rfile.readline()
          if not sz_line:
            break
          sz = int(sz_line.split(b";", 1)[0].strip(), 16)
          if sz == 0:
            self.rfile.readline()
            break
          chunks.extend(self.rfile.read(sz))
          self.rfile.readline()
        return bytes(chunks)
      cl = int(self.headers.get("Content-Length") or "0")
      return self.rfile.read(cl) if cl > 0 else b""

    def do_GET(self) -> None:
      if self.path == "/health":
        self._send_json(200, {"status": "ok", "model": model_id})
      elif self.path in ("/v1/models", "/models"):
        self._send_json(200, {
          "object": "list",
          "data": [{"id": model_id, "object": "model", "owned_by": "nemochonk-rs"}],
        })
      else:
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
      if self.path not in ("/v1/chat/completions", "/chat/completions"):
        self._send_json(404, {"error": "not found"})
        return

      raw = self._read_body()
      try:
        req = json.loads(raw.decode("utf-8"))
      except Exception as e:
        self._send_json(400, {"error": f"invalid json: {e}"})
        return

      messages = req.get("messages") or []
      tools = req.get("tools") or None
      stream = bool(req.get("stream", False))
      req_model = req.get("model") or model_id
      req_max = req.get("max_completion_tokens") or req.get("max_tokens") or worker.default_max_tokens
      req_eff = req.get("reasoning_effort") or reasoning_effort

      with worker.lock:
        if len(messages) <= worker.prev_msg_count:
          worker.prev_reasoning_by_idx.clear()
        norm_msgs = normalize_messages(messages, worker.prev_reasoning_by_idx)
        prompt_ids = worker.tok.encode_chat(
          norm_msgs,
          tools=tools,
          reasoning_effort=req_eff,
          add_generation_prompt=True,
        )
        avail = max(1, worker.max_context - len(prompt_ids) - 16)
        max_tok = min(int(req_max), avail)

        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if stream:
          self.send_response(200)
          self.send_header("Content-Type", "text/event-stream; charset=utf-8")
          self.send_header("Cache-Control", "no-cache")
          self.send_header("Connection", "close")
          self.end_headers()
          self.close_connection = True

        def send_sse(delta: dict, finish_reason: str | None = None, usage: dict | None = None) -> None:
          if not stream:
            return
          chunk: dict = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req_model,
            "choices": [{
              "index": 0,
              "delta": delta,
              "finish_reason": finish_reason,
            }],
          }
          if usage is not None:
            chunk["usage"] = usage
          payload = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
          try:
            self.wfile.write(payload)
            self.wfile.flush()
          except (BrokenPipeError, ConnectionResetError):
            pass

        send_sse({"role": "assistant"})

        # State machine over Tekken v6 special tokens:
        # "content" | "think" | "tc_name" | "tc_args"
        state = "content"
        utf8 = StreamUtf8()
        reasoning_acc: list[str] = []
        content_acc: list[str] = []
        tool_calls_acc: list[dict] = []
        cur_tc_name: list[str] = []
        cur_tc_args: list[str] = []
        cur_tc_idx: int = -1
        cur_tc_id: str = ""
        sent_tc_header = False
        stats_obj: dict = {}
        hit_eos = False

        def emit_text(text: str) -> None:
          nonlocal sent_tc_header
          if not text:
            return
          if state == "think":
            reasoning_acc.append(text)
            send_sse({"reasoning_content": text})
          elif state == "content":
            content_acc.append(text)
            send_sse({"content": text})
          elif state == "tc_name":
            cur_tc_name.append(text)
          elif state == "tc_args":
            if not sent_tc_header:
              fn_name = "".join(cur_tc_name).strip()
              send_sse({
                "tool_calls": [{
                  "index": cur_tc_idx,
                  "id": cur_tc_id,
                  "type": "function",
                  "function": {"name": fn_name, "arguments": ""},
                }]
              })
              sent_tc_header = True
            cur_tc_args.append(text)
            send_sse({
              "tool_calls": [{
                "index": cur_tc_idx,
                "function": {"arguments": text},
              }]
            })

        def flush_current_tc() -> None:
          nonlocal sent_tc_header
          if cur_tc_idx < 0:
            return
          fn_name = "".join(cur_tc_name).strip()
          fn_args = "".join(cur_tc_args)
          if not sent_tc_header and fn_name:
            send_sse({
              "tool_calls": [{
                "index": cur_tc_idx,
                "id": cur_tc_id,
                "type": "function",
                "function": {"name": fn_name, "arguments": fn_args},
              }]
            })
            sent_tc_header = True
          tool_calls_acc.append({
            "id": cur_tc_id,
            "type": "function",
            "function": {"name": fn_name, "arguments": fn_args},
          })

        for kind, val in worker.generate_stream(prompt_ids, max_tok):
          if kind == "done":
            stats_obj = val
            break
          if hit_eos:
            continue
          tid = int(val)
          if tid == TOK_EOS:
            emit_text(utf8.flush())
            hit_eos = True
            continue
          if tid == TOK_THINK_OPEN:
            emit_text(utf8.flush())
            state = "think"
            continue
          if tid == TOK_THINK_CLOSE:
            emit_text(utf8.flush())
            state = "content"
            continue
          if tid == TOK_TOOL_CALLS:
            emit_text(utf8.flush())
            if state in ("tc_name", "tc_args"):
              flush_current_tc()
            cur_tc_idx += 1
            cur_tc_id = f"call_{uuid.uuid4().hex[:12]}"
            cur_tc_name = []
            cur_tc_args = []
            sent_tc_header = False
            state = "tc_name"
            continue
          if tid == TOK_ARGS:
            emit_text(utf8.flush())
            fn_name = "".join(cur_tc_name).strip()
            send_sse({
              "tool_calls": [{
                "index": cur_tc_idx,
                "id": cur_tc_id,
                "type": "function",
                "function": {"name": fn_name, "arguments": ""},
              }]
            })
            sent_tc_header = True
            state = "tc_args"
            continue
          if tid in worker.tok.id_to_special:
            continue
          tb = worker.tok.id_to_bytes.get(tid)
          if tb is not None:
            s = utf8.push(tb)
            if s:
              emit_text(s)

        emit_text(utf8.flush())
        if state in ("tc_name", "tc_args"):
          flush_current_tc()

        finish_reason = "tool_calls" if tool_calls_acc else ("stop" if hit_eos else "length")
        gen_n = int(stats_obj.get("gen", 0))
        steps_n = int(stats_obj.get("steps", 0))
        dec_s = float(stats_obj.get("decode_s", 0.0))
        pp_s = float(stats_obj.get("prefill_s", 0.0))
        new_pp = int(stats_obj.get("new_pp", 0))
        cached = int(stats_obj.get("cached", 0))
        turn_acc = float(stats_obj.get("acc", 0.0))

        # Remember reasoning for the assistant message Tau will send back at index `len(messages)`
        full_reasoning = "".join(reasoning_acc)
        if full_reasoning:
          worker.prev_reasoning_by_idx[len(messages)] = full_reasoning
        worker.prev_msg_count = len(messages)

        worker.turn_num += 1
        worker.tot_gen += gen_n
        worker.tot_steps += steps_n
        worker.tot_dec_s += dec_s
        worker.tot_new_pp += new_pp
        worker.tot_pp_s += pp_s
        turn_tg = max(0, gen_n - 1) / dec_s if dec_s > 0 else 0.0
        turn_pp = new_pp / pp_s if pp_s > 0 else 0.0
        agg_tg = worker.tot_gen / worker.tot_dec_s if worker.tot_dec_s > 0 else 0.0
        agg_acc = (worker.tot_gen - worker.turn_num) / worker.tot_steps if worker.tot_steps > 0 else 0.0
        agg_pp = worker.tot_new_pp / worker.tot_pp_s if worker.tot_pp_s > 0 else 0.0
        print(
          f"[LIVE TAU turn={worker.turn_num:02d}] prompt={len(prompt_ids)} (cached={cached} new={new_pp} pp={turn_pp:.1f}t/s) | "
          f"gen={gen_n} tg={turn_tg:.2f}t/s acc={turn_acc:.2f} sam={stats_obj.get('sam', 0)} RV={stats_obj.get('rv', 0):.1f}% finish={finish_reason} | "
          f"AGG: tg={agg_tg:.2f}t/s acc={agg_acc:.2f} pp={agg_pp:.1f}t/s",
          flush=True,
        )

        usage = {
          "prompt_tokens": len(prompt_ids),
          "completion_tokens": gen_n,
          "total_tokens": len(prompt_ids) + gen_n,
        }
        if stream:
          send_sse({}, finish_reason=finish_reason, usage=usage)
          try:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
          except (BrokenPipeError, ConnectionResetError):
            pass
        else:
          msg_out: dict = {
            "role": "assistant",
            "content": "".join(content_acc) if content_acc else None,
          }
          if full_reasoning:
            msg_out["reasoning_content"] = full_reasoning
          if tool_calls_acc:
            msg_out["tool_calls"] = tool_calls_acc
          self._send_json(200, {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": req_model,
            "choices": [{
              "index": 0,
              "message": msg_out,
              "finish_reason": finish_reason,
            }],
            "usage": usage,
          })

  return Handler


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--host", default="127.0.0.1")
  ap.add_argument("--port", type=int, default=18473)
  ap.add_argument("--model-id", default="inkling")
  ap.add_argument("--model-dir", required=True)
  ap.add_argument("--max-tokens", type=int, default=4096)
  ap.add_argument("--max-context", type=int, default=24576)
  ap.add_argument("--reasoning-effort", default="high")
  ap.add_argument("worker_cmd", nargs=argparse.REMAINDER)
  args = ap.parse_args()

  wcmd = args.worker_cmd
  if wcmd and wcmd[0] == "--":
    wcmd = wcmd[1:]
  if not wcmd:
    ap.error("Provide nemochonk-rs --stdio-worker command after --")

  tok = TekkenV6Tokenizer.from_dir(args.model_dir)
  worker = NemoChonkWorker(wcmd, tok, args.max_tokens, args.max_context)
  server = ThreadingHTTPServer((args.host, args.port), make_handler(worker, args.model_id, args.reasoning_effort))
  print(f"[nemochonk-openai] READY on http://{args.host}:{args.port}/v1 (model={args.model_id})", flush=True)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    server.server_close()
    worker.proc.terminate()


if __name__ == "__main__":
  main()
