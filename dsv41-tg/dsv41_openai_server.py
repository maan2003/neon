#!/usr/bin/env python3
"""OpenAI-compatible /v1/chat/completions HTTP/1.1 + SSE server backed by `dsv41-rs --stdio-worker`.

Built for real upstream `dpc/tau` (`run_tau_bash.py`) with:
  - DeepSeek-V4.1 native chat + tool-calling format (`<｜User｜>`, `<｜Assistant｜>`, `<think>`,
    `</think>`, `<｜DSML｜function_calls>` / `<｜DSML｜ calls>` / `<｜tool▁calls▁begin｜>`)
  - Real-time SSE token streaming (`delta.reasoning_content`, `delta.content`, `delta.tool_calls`)
  - Exact multi-turn CSA2 prefix cache alignment (preserves consistent prompt prefix across turns!)
  - Per-turn & cumulative aggregate decode t/s, prefill pp/s, acc, RV%, dense/moe_gpu/nvme/dspark ms
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import subprocess
import sys
import threading
import time
import uuid

TOK_EOS = 1
TOK_EOT = 128805
TOK_THINK_OPEN = 128821
TOK_THINK_CLOSE = 128822


def format_tools_system(tools: list[dict] | None) -> str:
    """Exact DeepSeek-V4.1 official chat_template.jinja `render_tools` macro."""
    if not tools:
        return ""
    schemas: list[str] = []
    for t in tools:
        fn = t.get("function") or t
        d = {k: v for k, v in fn.items() if k != "namespace"}
        schemas.append(json.dumps(d, ensure_ascii=False))
    return (
        "\n\n## Tools\n\n"
        "You have access to a set of tools to help answer the user's question. "
        "You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
        "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
        "...\n"
        "</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
        "...\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>\n\n"
        "String parameters should be specified as is and set `string=\"true\"`. "
        "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
        "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
        "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        "### Available Tool Schemas\n\n"
        + "\n".join(schemas)
        + "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
    )


EFFORT_MAP = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}


def parse_effort_budget(effort: str | int | None) -> int:
    if effort is None:
        return 75
    if isinstance(effort, int):
        return max(1, min(100, effort))
    s = str(effort).strip().lower()
    if s in EFFORT_MAP:
        return EFFORT_MAP[s]
    try:
        return max(1, min(100, int(s)))
    except ValueError:
        return 75


def format_dsv41_prompt(messages: list[dict], tools: list[dict] | None, thinking: bool, effort_budget: int = 75) -> str:
    """Format OpenAI messages + tools matching DeepSeek-V4.1 official `chat_template.jinja`
    character-for-character (omitting leading BOS because `dsv41-rs` encodes with `add_bos=true`)."""
    sys_parts: list[str] = []
    conv: list[dict] = []
    for m in messages:
        r = m.get("role", "")
        if r in ("system", "developer"):
            c = m.get("content") or ""
            if c:
                sys_parts.append(c)
        else:
            conv.append(m)

    out: list[str] = []
    sys_content = "\n\n".join(sys_parts)
    if thinking or sys_content or tools:
        out.append("<｜System｜>")
        if thinking:
            out.append(f"Reasoning Effort: {effort_budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
        out.append(sys_content)
        if tools:
            out.append(format_tools_system(tools))

    # Merge consecutive user / tool messages into user turns matching chat_template.jinja
    merged: list[dict] = []
    for m in conv:
        r = m.get("role", "")
        if r == "tool":
            tblock = f"<tool_result>{m.get('content') or ''}</tool_result>"
            if merged and merged[-1]["role"] == "user":
                merged[-1]["parts"].append(tblock)
            else:
                merged.append({"role": "user", "parts": [tblock]})
        elif r == "user":
            txt = m.get("content") or ""
            if merged and merged[-1]["role"] == "user":
                merged[-1]["parts"].append(txt)
            else:
                merged.append({"role": "user", "parts": [txt]})
        else:
            merged.append(m)

    for idx, m in enumerate(merged):
        r = m.get("role", "")
        if r == "user":
            out.append("<｜User｜>" + "\n\n".join(m["parts"]))
            is_last = idx == len(merged) - 1
            next_is_asst = (not is_last) and merged[idx + 1].get("role") == "assistant"
            if is_last or next_is_asst:
                out.append("<｜Assistant｜>" + ("<think>" if thinking else "</think>"))
        elif r == "assistant":
            if thinking:
                rc = m.get("reasoning_content") or m.get("thinking") or ""
                out.append(rc + "</think>")
            content = m.get("content") or ""
            if content:
                out.append(content)
            tcs = m.get("tool_calls") or []
            if tcs:
                inv_lines: list[str] = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    name = fn.get("name", "shell")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception:
                        parsed = {"command": str(raw_args)}
                    param_lines: list[str] = []
                    if isinstance(parsed, dict):
                        for k, v in parsed.items():
                            is_str = "true" if isinstance(v, str) else "false"
                            v_txt = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                            param_lines.append(
                                f'<｜DSML｜ parameter name="{k}" string="{is_str}">{v_txt}</｜DSML｜ parameter>'
                            )
                    inv_lines.append(
                        f'<｜DSML｜ invoke name="{name}">\n'
                        + "\n".join(param_lines)
                        + "\n</｜DSML｜ invoke>"
                    )
                out.append("\n\n<｜DSML｜ calls>\n" + "\n".join(inv_lines) + "\n</｜DSML｜ calls>")
            out.append("<｜end▁of▁sentence｜>")

    return "".join(out)


def parse_dsv41_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Extract DeepSeek-V4.1 DSML / tool_call / fenced-JSON tool calls from assistant content."""
    tool_calls: list[dict] = []

    # Pattern 1: DeepSeek-V4.1 native DSML (<｜DSML｜function_calls> or <｜DSML｜ calls>)
    dsml_block_re = re.compile(
        r"<｜DSML｜\s*(?:function_)?calls>(.*?)</｜DSML｜\s*(?:function_)?calls>",
        re.S,
    )
    invoke_re = re.compile(
        r'<｜DSML｜\s*invoke\s+name="([^"]+)"\s*>(.*?)</｜DSML｜\s*invoke>',
        re.S,
    )
    param_re = re.compile(
        r'<｜DSML｜\s*parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>(.*?)</｜DSML｜\s*parameter>',
        re.S,
    )

    clean_text = text
    for bm in dsml_block_re.finditer(text):
        for im in invoke_re.finditer(bm.group(1)):
            fn_name = im.group(1).strip()
            args_dict: dict = {}
            for pm in param_re.finditer(im.group(2)):
                pk = pm.group(1).strip()
                is_str = pm.group(2) != "false"
                pv = pm.group(3)
                if not is_str:
                    try:
                        args_dict[pk] = json.loads(pv)
                    except Exception:
                        args_dict[pk] = pv
                else:
                    args_dict[pk] = pv
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
            })
        clean_text = clean_text.replace(bm.group(0), "")

    # Also catch unclosed DSML invoke if model stopped right at </｜DSML｜invoke>
    if not tool_calls and "<｜DSML｜" in text:
        for im in invoke_re.finditer(text):
            fn_name = im.group(1).strip()
            args_dict = {}
            for pm in param_re.finditer(im.group(2)):
                pk = pm.group(1).strip()
                is_str = pm.group(2) != "false"
                pv = pm.group(3)
                if not is_str:
                    try:
                        args_dict[pk] = json.loads(pv)
                    except Exception:
                        args_dict[pk] = pv
                else:
                    args_dict[pk] = pv
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
            })
        if tool_calls:
            idx = text.find("<｜DSML｜")
            clean_text = text[:idx]

    # Pattern 2: Classic DeepSeek `<｜tool▁call▁begin｜>function<｜tool▁sep｜>name\n```json\n{...}\n```<｜tool▁call▁end｜>`
    if not tool_calls and "<｜tool▁call▁begin｜>" in text:
        tc_re = re.compile(
            r"<｜tool▁call▁begin｜>\s*function<｜tool▁sep｜>([^\n<]+)\s*(?:```json\s*)?(\{.*?\})(?:\s*```)?\s*<｜tool▁call▁end｜>",
            re.S,
        )
        for m in tc_re.finditer(text):
            fn_name = m.group(1).strip()
            args_raw = m.group(2).strip()
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": fn_name, "arguments": args_raw},
            })
        if tool_calls:
            idx = text.find("<｜tool▁calls▁begin｜>")
            if idx < 0:
                idx = text.find("<｜tool▁call▁begin｜>")
            clean_text = text[:idx]

    # Pattern 3: Fenced JSON with `{"command": ...}` when model uses plain JSON for `shell`
    if not tool_calls:
        fenced_re = re.compile(r"```json\s*(\{\s*\"command\"\s*:.*?\})\s*```", re.S)
        fm = fenced_re.search(text)
        if fm:
            try:
                obj = json.loads(fm.group(1))
                if isinstance(obj, dict) and "command" in obj:
                    tool_calls.append({
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": "shell", "arguments": json.dumps(obj, ensure_ascii=False)},
                    })
                    clean_text = text[:fm.start()]
            except Exception:
                pass

    return clean_text.strip(), tool_calls


class Dsv41Worker:
    def __init__(
        self,
        cmd: list[str],
        default_max_tokens: int,
        thinking: bool,
        effort_budget: int = 75,
        default_temperature: float = 1.0,
        default_top_p: float = 1.0,
        default_seed: int = 73501,
    ):
        self.default_max_tokens = default_max_tokens
        self.thinking = thinking
        self.effort_budget = effort_budget
        self.default_temperature = default_temperature
        self.default_top_p = default_top_p
        self.default_seed = default_seed
        self.lock = threading.Lock()
        self.proc = None
        last_err = "unknown"
        for attempt in range(1, 33):
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None and proc.stdin is not None
            ready = False
            while True:
                line = proc.stdout.readline()
                if not line:
                    rc = proc.wait()
                    last_err = f"dsv41-rs exited rc={rc} on attempt {attempt}"
                    break
                s = line.strip()
                if s == "READY":
                    ready = True
                    break
                print(f"[dsv41-worker] {s}", flush=True)
            if ready:
                if attempt > 1:
                    print(f"[dsv41-worker] acquired healthy KFD PASID on spawn attempt {attempt}", flush=True)
                self.proc = proc
                break
            time.sleep(0.05)
        if self.proc is None:
            raise RuntimeError(f"dsv41-rs worker failed to reach READY: {last_err}")

        self.turn_num = 0
        self.tot_gen = 0
        self.tot_steps = 0
        self.tot_dec_s = 0.0
        self.tot_new_pp = 0
        self.tot_pp_s = 0.0

    def generate_stream(
        self,
        prompt_text: str,
        max_tokens: int,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ):
        assert self.proc.stdin is not None and self.proc.stdout is not None
        hex_p = prompt_text.encode("utf-8").hex()
        t_val = self.default_temperature if temperature is None else float(temperature)
        p_val = self.default_top_p if top_p is None else float(top_p)
        s_val = (self.default_seed if seed is None else int(seed)) + self.turn_num
        self.proc.stdin.write(f"{max_tokens}\t{hex_p}\t{t_val:.6f}\t{p_val:.6f}\t{s_val}\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("dsv41-rs worker EOF")
            obj = json.loads(line)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            if obj.get("done"):
                yield ("done", obj)
                break
            yield ("tok", (int(obj["t"]), obj.get("s", "")))


def make_handler(worker: Dsv41Worker, model_id: str):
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
                    "data": [{"id": model_id, "object": "model", "owned_by": "dsv41-rs"}],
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
            req_max = int(req.get("max_completion_tokens") or req.get("max_tokens") or worker.default_max_tokens)
            max_tok = min(req_max, worker.default_max_tokens)
            req_temp = req.get("temperature")
            req_top_p = req.get("top_p")
            req_seed = req.get("seed")
            t_use = worker.default_temperature if req_temp is None else float(req_temp)
            p_use = worker.default_top_p if req_top_p is None else float(req_top_p)
            s_use = worker.default_seed if req_seed is None else int(req_seed)
            eff_use = parse_effort_budget(req.get("reasoning_effort")) if req.get("reasoning_effort") is not None else worker.effort_budget

            with worker.lock:
                prompt_text = format_dsv41_prompt(messages, tools, thinking=worker.thinking, effort_budget=eff_use)
                print(
                    f"[LIVE TAU req={worker.turn_num + 1:02d}] msgs={len(messages)} chars={len(prompt_text)} stream={stream} max_tok={max_tok} temp={t_use:.2f} top_p={p_use:.2f} effort={eff_use}",
                    flush=True,
                )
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
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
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

                in_think = worker.thinking
                reasoning_acc: list[str] = []
                content_acc: list[str] = []
                stats_obj: dict = {}
                hit_eos = False

                for kind, val in worker.generate_stream(prompt_text, max_tok, temperature=t_use, top_p=p_use, seed=s_use):
                    if kind == "done":
                        stats_obj = val
                        break
                    tid, delta_s = val
                    if tid in (TOK_EOS, TOK_EOT):
                        hit_eos = True
                        continue
                    if tid == TOK_THINK_OPEN:
                        in_think = True
                        continue
                    if tid == TOK_THINK_CLOSE:
                        in_think = False
                        continue
                    if not delta_s:
                        continue
                    if in_think:
                        reasoning_acc.append(delta_s)
                        send_sse({"reasoning_content": delta_s})
                    else:
                        content_acc.append(delta_s)

                raw_content = "".join(content_acc)
                clean_content, tool_calls = parse_dsv41_tool_calls(raw_content)
                if clean_content:
                    send_sse({"content": clean_content})
                for idx, tc in enumerate(tool_calls):
                    send_sse({
                        "tool_calls": [{
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"],
                            },
                        }]
                    })

                finish_reason = "tool_calls" if tool_calls else ("stop" if hit_eos else "length")
                prompt_n = int(stats_obj.get("prompt", 0))
                cached_n = int(stats_obj.get("cached", 0))
                new_pp_n = int(stats_obj.get("new_pp", 0))
                pp_s = float(stats_obj.get("prefill_s", 0.0))
                gen_n = int(stats_obj.get("gen", 0))
                steps_n = int(stats_obj.get("steps", 0))
                dec_s = float(stats_obj.get("decode_s", 0.0))
                turn_acc = float(stats_obj.get("acc", 0.0))

                worker.turn_num += 1
                worker.tot_gen += gen_n
                worker.tot_steps += steps_n
                worker.tot_dec_s += dec_s
                worker.tot_new_pp += new_pp_n
                worker.tot_pp_s += pp_s
                turn_tg = max(0, gen_n - 1) / dec_s if dec_s > 0 else 0.0
                turn_pp = new_pp_n / pp_s if pp_s > 0 else 0.0
                agg_tg = worker.tot_gen / worker.tot_dec_s if worker.tot_dec_s > 0 else 0.0
                agg_acc = max(0, worker.tot_gen - worker.turn_num) / worker.tot_steps if worker.tot_steps > 0 else 0.0
                agg_pp = worker.tot_new_pp / worker.tot_pp_s if worker.tot_pp_s > 0 else 0.0

                tc_preview = ""
                if tool_calls:
                    fn0 = tool_calls[0].get("function") or {}
                    tc_preview = f" | cmd={fn0.get('name','')}({str(fn0.get('arguments',''))[:120].replace(chr(10),' ')})"
                elif clean_content:
                    tc_preview = f" | txt={clean_content[:100].replace(chr(10),' ')}"
                print(
                    f"[LIVE TAU turn={worker.turn_num:02d}] prompt={prompt_n} (cached={cached_n} new={new_pp_n} ttft={pp_s:.2f}s pp={turn_pp:.1f}t/s) | "
                    f"gen={gen_n} tg={turn_tg:.2f}t/s acc={turn_acc:.2f} sam={stats_obj.get('sam', 0)} RV={stats_obj.get('rv', 0):.1f}% (T0={stats_obj.get('t0', 0):.1f}%) | "
                    f"dense={stats_obj.get('dense_ms', 0):.1f} moe_gpu={stats_obj.get('moe_gpu_ms', 0):.1f} nvme={stats_obj.get('nvme_ms', 0):.1f} dspark={stats_obj.get('dspark_ms', 0):.1f}ms | "
                    f"finish={finish_reason} tc={len(tool_calls)} | AGG: tg={agg_tg:.2f}t/s acc={agg_acc:.2f} pp={agg_pp:.1f}t/s{tc_preview}",
                    flush=True,
                )

                usage = {
                    "prompt_tokens": prompt_n,
                    "completion_tokens": gen_n,
                    "total_tokens": prompt_n + gen_n,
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
                        "content": clean_content if clean_content else None,
                    }
                    full_r = "".join(reasoning_acc)
                    if full_r:
                        msg_out["reasoning_content"] = full_r
                    if tool_calls:
                        msg_out["tool_calls"] = tool_calls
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
    ap.add_argument("--port", type=int, default=18474)
    ap.add_argument("--model-id", default="inkling")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--think", action="store_true", help="Enable <think> reasoning mode")
    ap.add_argument("--reasoning-effort", default="high", help="DeepSeek-V4.1 reasoning effort: low(50), high(75), max(100), or 1..100")
    ap.add_argument("--temperature", type=float, default=1.0, help="Official DeepSeek-V4.1 default temperature=1.0")
    ap.add_argument("--top-p", type=float, default=1.0, help="Official DeepSeek-V4.1 default top_p=1.0")
    ap.add_argument("--seed", type=int, default=73501, help="Base deterministic PRNG seed")
    ap.add_argument("worker_cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    wcmd = args.worker_cmd
    if wcmd and wcmd[0] == "--":
        wcmd = wcmd[1:]
    if not wcmd:
        ap.error("Provide dsv41-rs --stdio-worker command after --")

    effort_budget = parse_effort_budget(args.reasoning_effort)
    worker = Dsv41Worker(
        wcmd,
        args.max_tokens,
        thinking=args.think,
        effort_budget=effort_budget,
        default_temperature=args.temperature,
        default_top_p=args.top_p,
        default_seed=args.seed,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(worker, args.model_id))
    print(
        f"[dsv41-openai] READY on http://{args.host}:{args.port}/v1 (model={args.model_id} think={args.think} effort={effort_budget} temp={args.temperature} top_p={args.top_p})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        worker.proc.terminate()


if __name__ == "__main__":
    main()
