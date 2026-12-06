import os, re, struct, pathlib, math, ctypes
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.llm.gguf import _GGML_NATIVE, _GGML_QUANT, ggml_data_to_tensor

def _read_exact(f, mv):
  off = 0
  n = len(mv)
  while off < n:
    r = f.readinto(mv[off:])
    if not r: raise EOFError("unexpected EOF reading GGUF tensor")
    off += r

def parse_gguf_header_nommap(path: str | pathlib.Path):
  path = pathlib.Path(path)
  files = [path]
  kv_all = {}
  entries = {}

  def read_u32(f): return struct.unpack("<I", f.read(4))[0]
  def read_i32(f): return struct.unpack("<i", f.read(4))[0]
  def read_u64(f): return struct.unpack("<Q", f.read(8))[0]
  def read_str(f): return f.read(read_u64(f)).decode("utf-8")

  fmts = {0:"<B", 1:"<b", 2:"<H", 3:"<h", 4:"<I", 5:"<i", 6:"<f", 7:"<?", 10:"<Q", 11:"<q", 12:"<d"}
  sizes = {k: struct.calcsize(v) for k, v in fmts.items()}

  def read_val(f, t):
    if t == 8: return read_str(f)
    if t == 9:
      et = read_u32(f); n = read_u64(f)
      if et in fmts:
        data = f.read(n * sizes[et])
        return list(struct.unpack("<" + str(n) + fmts[et][1], data))
      return [read_val(f, et) for _ in range(n)]
    return struct.unpack(fmts[t], f.read(sizes[t]))[0]

  idx = 0
  while idx < len(files):
    fp = files[idx]; idx += 1
    with open(fp, "rb") as f:
      magic = f.read(4)
      assert magic == b"GGUF", f"bad magic {magic}"
      ver = read_u32(f)
      assert ver in (2, 3)
      n_tensors = read_u64(f)
      n_kv = read_u64(f)
      kv = {}
      for _ in range(n_kv):
        k = read_str(f)
        vt = read_u32(f)
        kv[k] = read_val(f, vt)
      if idx == 1:
        kv_all = kv
        total = kv.get("split.count", 1)
        if total > 1:
          m = re.match(r"^(.*)-00001-of-\d{5}\.gguf$", str(fp))
          assert m, f"bad split filename: {fp}"
          files.extend(pathlib.Path(f"{m.group(1)}-{part:05d}-of-{total:05d}.gguf") for part in range(2, total+1))
      t_infos = []
      for _ in range(n_tensors):
        name = read_str(f)
        nd = read_u32(f)
        dims = tuple(read_u64(f) for _ in range(nd))
        typ = read_i32(f)
        off = read_u64(f)
        t_infos.append((name, dims, typ, off))
      align = kv.get("general.alignment", 32)
      pos = f.tell()
      data_start = (pos + align - 1) // align * align
      for name, dims, typ, off in t_infos:
        if typ in _GGML_NATIVE: blk, sz = 1, _GGML_NATIVE[typ].itemsize
        elif typ in _GGML_QUANT: blk, sz = _GGML_QUANT[typ]
        else: raise ValueError(f"unsupported ggml type {typ}")
        nbytes = math.prod(dims) // blk * sz
        entries[name] = (str(fp), data_start + off, nbytes, tuple(reversed(dims)), typ)
  return kv_all, entries

def load_entries_nommap(entries, device_map, primary_dev="AMD:0"):
  by_file = {}
  for name, info in entries.items():
    by_file.setdefault(info[0], []).append((info[1], name, info))
  state_dict = {}
  dev_bytes = {}
  packed_tok_info = None
  for fp, items in by_file.items():
    items.sort()
    with open(fp, "rb", buffering=0) as f:
      fd = f.fileno()
      for i, (off, name, (_, _, nbytes, shape, typ)) in enumerate(items):
        dev, use_host = device_map(name)
        dev = Device.canonicalize(dev)
        f.seek(off)
        if dev == "CPU":
          buf = Buffer("CPU", nbytes, options=BufferSpec(nolru=True), preallocate=True)
          _read_exact(f, buf.host.mv)
          raw = Tensor(UOp.from_buffer(buf, dtypes.uint8))
        elif use_host:
          try:
            buf = Buffer(dev, nbytes, options=BufferSpec(host=True, cpu_access=True, nolru=True), preallocate=True)
          except BlockingIOError:
            try:
              buf = Buffer(dev, nbytes, options=BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True), preallocate=True)
            except BlockingIOError:
              dev, use_host = "CPU", False
              buf = Buffer("CPU", nbytes, options=BufferSpec(nolru=True), preallocate=True)
          _read_exact(f, buf.host.mv)
          raw = Tensor(UOp.from_buffer(buf, dtypes.uint8))
        else:
          buf = Buffer(dev, nbytes, options=BufferSpec(host=False, cpu_access=True, nolru=True), preallocate=True)
          _read_exact(f, buf.host.mv)
          raw = Tensor(UOp.from_buffer(buf, dtypes.uint8))
        if i % 16 == 15:
          os.posix_fadvise(fd, 0, off + nbytes, os.POSIX_FADV_DONTNEED)
        key = f"{dev}:host={int(use_host)}"
        dev_bytes[key] = dev_bytes.get(key, 0) + nbytes
        if name == "token_embd.weight" and typ in _GGML_QUANT:
          packed_tok_info = (raw.reshape(shape[0], nbytes // shape[0]), typ, shape[1], Device.canonicalize(primary_dev))
          state_dict[name] = Tensor.empty(shape, dtype=dtypes.float16, device="CPU")
        else:
          state_dict[name] = ggml_data_to_tensor(raw.flatten(), math.prod(shape), typ).reshape(shape)
      os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
  for d in set(k.split(":host=")[0] for k in dev_bytes):
    Device[d].allocator.free_cache()
  print("NOMMAP_DEVICE_MAP_BYTES:", {k: f"{v/1048576:.1f} MiB" for k, v in sorted(dev_bytes.items())}, flush=True)
  return state_dict, packed_tok_info
