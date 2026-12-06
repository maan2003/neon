import sys, time, re
from tinygrad import Device, Tensor
from tinygrad.llm.model import Transformer
from tinygrad.llm.tokenizer import SimpleTokenizer

M = "/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
N_GPU0_MOE = int(sys.argv[1]) if len(sys.argv) > 1 else 16

def device_map(name: str) -> tuple[str, bool]:
  if name == "token_embd.weight":
    return ("CPU", False)
  m = re.match(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$", name)
  if m:
    il = int(m.group(1))
    if il < N_GPU0_MOE:
      return ("AMD:0", False)   # RX 7600S VRAM (blk.0..15 = 4896 MiB + 2150 MiB dense = 7046 MiB)
    if il == 38:
      return ("AMD:1", False)   # Radeon 780M 512 MiB UMA VRAM (356 MiB)
    if il == 39:
      return ("AMD:0", True)    # RX 7600S GTT (356 MiB)
    return ("AMD:1", True)      # Radeon 780M KFD USERPTR DDR5 (blk.16..37 = 7912 MiB)
  return ("AMD:0", False)

t0 = time.perf_counter()
model, kv = Transformer.from_gguf(M, max_context=4096, device_map=device_map)
t_load = time.perf_counter() - t0
print(f"Loaded Qwen4-35B-A3B in {t_load:.2f}s", flush=True)

tok = SimpleTokenizer.from_gguf_kv(kv)

def run_prompt(prompt: str, max_tokens: int = 128, label: str = "run"):
  text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
  ids = tok.encode(text)
  t_start = time.perf_counter()
  gen = model.generate(list(ids), chunk_size=32, temperature=0.0)
  out_ids = []
  t_first = None
  t_after_jit = None
  for i, tid in enumerate(gen):
    now = time.perf_counter()
    if i == 0:
      t_first = now
      print(f"[{label}] TTFT (prefill {len(ids)} tok + 1st tok + compile): {t_first - t_start:.2f}s", flush=True)
    if i == 3:
      t_after_jit = now
    out_ids.append(tid)
    if tid == tok.eos_id or len(out_ids) >= max_tokens:
      break
  t_end = time.perf_counter()
  steady_n = max(len(out_ids) - 4, 1)
  steady_s = (t_end - t_after_jit) if t_after_jit else 1e-9
  all_s = (t_end - t_first) if t_first else 1e-9
  print(f"[{label}] total_gen={len(out_ids)} tok | all_tg={max(len(out_ids)-1,1)/all_s:.2f} t/s | steady_tg({steady_n} tok)={steady_n/steady_s:.2f} t/s ({steady_s*1000/steady_n:.2f} ms/tok)", flush=True)
  print(f"[{label}] TEXT: {tok.decode(out_ids)[:500]!r}", flush=True)

run_prompt("Write a short Python quicksort.", max_tokens=48, label="warmup")
run_prompt("Write a clean Rust implementation of an LRU cache with O(1) get and put, plus a brief explanation.", max_tokens=128, label="timed")
