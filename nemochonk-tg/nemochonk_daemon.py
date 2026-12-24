#!/usr/bin/env python3
"""Persistent NemoChonk-Nano-95B daemon on no-plastic for instant (<3s) benchmark/chat iterations.

Loads the 40-layer EXL3 model + Tier-0/1 expert pools + B-Line-DBlaze-V2 ONCE, then serves
Unix-socket JSON commands (`gen`, `eval`, `save_hot`, `ping`, `shutdown`) without paying the
~38s model load + preload penalty on every experiment!

Usage:
  Start daemon:
    DEV=KFD+AMD python3 nemochonk_daemon.py serve --model-dir ~/models/nemochonk-95b-exl3-3.12bpw \
      --drafter-dir ~/models/nemochonk-dblaze2-v2 --hot-profile ~/models/nemochonk-95b-exl3-3.12bpw/hot_profile.json
  Send request:
    python3 nemochonk_daemon.py gen --prompt "..." --mode dblaze --max-tokens 192 --profile
    python3 nemochonk_daemon.py eval "print(engine.model.moe_stats_summary())"
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback

_THIS_DIR = str(Path(__file__).resolve().parent)
_QWEN4_TG = str(Path(__file__).resolve().parent.parent / "qwen4-tg")
_TG_DIR = str(Path(__file__).resolve().parent.parent / "qwen4-tg" / "tinygrad")
for _p in (_THIS_DIR, _QWEN4_TG, _TG_DIR):
  if _p not in sys.path:
    sys.path.insert(0, _p)

SOCK_PATH = "/tmp/nemochonk_daemon.sock"


def _send_msg(conn: socket.socket, obj: dict) -> None:
  data = (json.dumps(obj) + "\n").encode("utf-8")
  conn.sendall(data)


def _recv_msg(conn: socket.socket) -> dict | None:
  buf = bytearray()
  while True:
    chunk = conn.recv(65536)
    if not chunk:
      break
    buf.extend(chunk)
    if b"\n" in chunk:
      break
  if not buf:
    return None
  return json.loads(buf.decode("utf-8").splitlines()[0])


def serve(args: argparse.Namespace) -> None:
  from dflash2_nemochonk import NemoChonkDFlash2Head, parse_dynamic_k
  from nemochonk_model import NemoChonkCache, TinyGradThreeTierExpertCache, load_nemochonk_exl3_model
  from nemochonk_runner import NemoChonkEngine
  from tekken_v6 import TekkenV6Tokenizer

  model_dir = Path(args.model_dir).expanduser().resolve()
  experts_bin = Path(args.experts_bin).expanduser().resolve() if args.experts_bin else (model_dir / "experts.bin")
  t0_experts_bin = Path(args.tier0_experts_bin).expanduser().resolve() if args.tier0_experts_bin else None
  tok = TekkenV6Tokenizer.from_dir(model_dir)
  expert_cache = TinyGradThreeTierExpertCache(
    experts_bin,
    tier0_experts_bin_path=t0_experts_bin,
    tier0_capacity=args.tier0_slots,
    tier1_capacity=args.tier1_slots,
    bounce_capacity=args.bounce_slots,
    vram_device=args.vram_device,
    ram_device=args.ram_device,
    n_io_threads=args.io_threads,
  )
  if args.hot_profile and Path(args.hot_profile).expanduser().is_file():
    hot_keys = expert_cache.load_hot_profile(Path(args.hot_profile).expanduser())
    expert_cache.preload_experts(
      tier0_keys=hot_keys[: args.tier0_slots],
      tier1_keys=hot_keys[args.tier0_slots : args.tier0_slots + args.tier1_slots],
    )
  model, _ = load_nemochonk_exl3_model(
    model_dir,
    expert_cache,
    vram_device=args.vram_device,
    ram_device=args.ram_device,
    use_hip_kernels=True,
  )
  cache = NemoChonkCache(model.config, max_context=args.max_context, device=model.vram_device)
  drafter = None
  if args.drafter_dir:
    drafter = NemoChonkDFlash2Head.from_dir(
      Path(args.drafter_dir).expanduser().resolve(),
      device=model.vram_device,
      weight_dtype=args.drafter_quant,
      codebooks_device="host",
    )
  engine = NemoChonkEngine(model, cache, tok, drafter=drafter)

  sock_path = Path(args.socket)
  if sock_path.exists():
    sock_path.unlink()
  srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
  srv.bind(str(sock_path))
  srv.listen(4)
  print(f"[nemochonk-daemon] READY on {sock_path}", flush=True)

  ns = {
    "engine": engine,
    "model": model,
    "cache": cache,
    "tok": tok,
    "drafter": drafter,
    "expert_cache": expert_cache,
  }

  try:
    while True:
      conn, _ = srv.accept()
      with conn:
        req = _recv_msg(conn)
        if not req:
          continue
        cmd = req.get("cmd", "ping")
        try:
          if cmd == "ping":
            _send_msg(conn, {"ok": True, "ready": True})
          elif cmd == "shutdown":
            _send_msg(conn, {"ok": True, "msg": "shutting down"})
            break
          elif cmd == "save_hot":
            out_p = Path(req["path"]).expanduser()
            expert_cache.save_hot_profile(out_p)
            _send_msg(conn, {"ok": True, "path": str(out_p)})
          elif cmd == "promote_tier0":
            swaps = expert_cache.promote_hot_to_tier0(
              max_swaps=int(req.get("max_swaps", 128)),
              min_freq_ratio=float(req.get("min_freq_ratio", 1.5)),
            )
            _send_msg(conn, {"ok": True, "swaps": swaps})
          elif cmd == "eval":
            buf = io.StringIO()
            old_out, old_err = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = buf
            try:
              exec(req["code"], ns)
            finally:
              sys.stdout, sys.stderr = old_out, old_err
            _send_msg(conn, {"ok": True, "output": buf.getvalue()})
          elif cmd == "gen":
            prompt = req["prompt"]
            raw = bool(req.get("raw_prompt", False))
            prompt_ids = tok.encode(prompt, add_bos=True) if raw else tok.encode_chat([{"role": "user", "content": prompt}])
            model.profile_phases = bool(req.get("profile", False))
            if model.profile_phases:
              model.reset_phase_profile()
            dk_raw = str(req.get("dynamic_k", "3,5,7"))
            dyn_k = parse_dynamic_k(dk_raw, max_k=15)
            if not dyn_k:
              dyn_k = (int(dk_raw),)
            dts_raw = req.get("dynamic_tree_sizes")
            dyn_tree = tuple(int(x) for x in str(dts_raw).split(",") if x.strip()) if dts_raw else None
            stream, stats = engine.generate_stream(
              prompt_ids,
              max_tokens=int(req.get("max_tokens", 128)),
              mode=str(req.get("mode", "dblaze")),
              temperature=float(req.get("temperature", 0.0)),
              dynamic_k=dyn_k,
              tree_size=int(req.get("tree_size", 8)),
              dynamic_tree_sizes=dyn_tree,
              use_pld=bool(req.get("pld", False)),
            )
            dec = tok.stream_decoder()
            pieces = []
            for tid in stream:
              p = dec.push(tid)
              if p:
                pieces.append(p)
            tail = dec.flush()
            if tail:
              pieces.append(tail)
            gen_after = max(0, stats.generated_tokens - 1)
            dec_tps = gen_after / max(stats.decode_s, 1e-6)
            steady_tps = stats.steady_tokens / max(stats.steady_s, 1e-6) if stats.steady_steps > 0 else dec_tps
            _send_msg(conn, {
              "ok": True,
              "text": "".join(pieces),
              "stats": {
                "prompt_tokens": stats.prompt_tokens,
                "generated_tokens": stats.generated_tokens,
                "prefill_s": round(stats.prefill_s, 3),
                "decode_s": round(stats.decode_s, 3),
                "decode_tps": round(dec_tps, 2),
                "steady_tps": round(steady_tps, 2),
                "steady_tokens": stats.steady_tokens,
                "steady_steps": stats.steady_steps,
                "verify_steps": stats.verify_steps,
                "pld_steps": stats.pld_steps,
                "mean_accept": round(stats.mean_accept, 3),
                "draft_s": round(stats.draft_s, 3),
                "verify_s": round(stats.verify_s, 3),
                "commit_verify_s": round(stats.commit_verify_s, 3),
                "commit_ctx_s": round(stats.commit_ctx_s, 3),
                "moe_stats": stats.moe_stats,
                "phase_ms": stats.phase_ms,
                "tree_size_counts": getattr(stats, "tree_size_counts", None),
              },
            })
          else:
            _send_msg(conn, {"ok": False, "error": f"Unknown cmd: {cmd}"})
        except Exception as e:
          _send_msg(conn, {"ok": False, "error": str(e), "traceback": traceback.format_exc()})
  finally:
    srv.close()
    if sock_path.exists():
      sock_path.unlink()
    expert_cache.close()


def rpc(sock_path: str, req: dict) -> dict:
  cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
  cli.connect(sock_path)
  with cli:
    _send_msg(cli, req)
    res = _recv_msg(cli)
    assert res is not None
    return res


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--socket", default=SOCK_PATH)
  sub = ap.add_subparsers(dest="sub", required=True)

  p_srv = sub.add_parser("serve")
  p_srv.add_argument("--model-dir", required=True)
  p_srv.add_argument("--experts-bin", default=None)
  p_srv.add_argument("--tier0-experts-bin", default=None)
  p_srv.add_argument("--drafter-dir", default=None)
  p_srv.add_argument("--drafter-quant", default="q4_1")
  p_srv.add_argument("--hot-profile", default=None)
  p_srv.add_argument("--tier0-slots", type=int, default=1000)
  p_srv.add_argument("--tier1-slots", type=int, default=3800)
  p_srv.add_argument("--bounce-slots", type=int, default=256)
  p_srv.add_argument("--max-context", type=int, default=4096)
  p_srv.add_argument("--io-threads", type=int, default=16)
  p_srv.add_argument("--vram-device", default="AMD:0")
  p_srv.add_argument("--ram-device", default="AMD:1")

  p_gen = sub.add_parser("gen")
  p_gen.add_argument("--prompt", default="Write a fast Rust lock-free SPSC ring buffer with atomics and explain memory ordering.")
  p_gen.add_argument("--mode", default="dblaze")
  p_gen.add_argument("--dynamic-k", default="3,5,7")
  p_gen.add_argument("--tree-size", type=int, default=8)
  p_gen.add_argument("--dynamic-tree-sizes", default=None)
  p_gen.add_argument("--max-tokens", type=int, default=192)
  p_gen.add_argument("--temperature", type=float, default=0.0)
  p_gen.add_argument("--pld", action="store_true")
  p_gen.add_argument("--profile", action="store_true")
  p_gen.add_argument("--raw-prompt", action="store_true")

  p_ev = sub.add_parser("eval")
  p_ev.add_argument("code")

  p_sh = sub.add_parser("save_hot")
  p_sh.add_argument("path")

  sub.add_parser("ping")
  sub.add_parser("shutdown")

  args = ap.parse_args()
  if args.sub == "serve":
    serve(args)
  elif args.sub == "gen":
    res = rpc(args.socket, {
      "cmd": "gen", "prompt": args.prompt, "mode": args.mode, "dynamic_k": args.dynamic_k,
      "tree_size": args.tree_size, "dynamic_tree_sizes": args.dynamic_tree_sizes,
      "max_tokens": args.max_tokens, "temperature": args.temperature,
      "pld": args.pld, "profile": args.profile, "raw_prompt": args.raw_prompt,
    })
    if not res.get("ok"):
      print(res.get("traceback") or res.get("error"), file=sys.stderr)
      sys.exit(1)
    print(res["text"])
    print("\n--- STATS ---")
    print(json.dumps(res["stats"], indent=2))
  elif args.sub == "eval":
    res = rpc(args.socket, {"cmd": "eval", "code": args.code})
    if not res.get("ok"):
      print(res.get("traceback") or res.get("error"), file=sys.stderr)
      sys.exit(1)
    sys.stdout.write(res["output"])
  elif args.sub == "save_hot":
    print(json.dumps(rpc(args.socket, {"cmd": "save_hot", "path": args.path})))
  else:
    print(json.dumps(rpc(args.socket, {"cmd": args.sub})))


if __name__ == "__main__":
  main()
