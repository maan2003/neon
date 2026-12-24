# cp2.py: "Conditional Program" (CP) 2-bit row codes for Engram n-gram tables, after
# "N-Gram Memories at Two Bits" (arXiv 2610.21810), whose trellis is QTIP's HYB bitshift code
# (Tseng et al. 2024, lib/codebook/bitshift.py: decode_mode="quantlut_sym").
#
# Per row e (d=256 values):  z = sqrt(d) * e / ||e||           (no rotation)
#   codes  = tail-biting Viterbi path through a 16-bit bitshift trellis, V=2 values per step, K=2 bits per value
#            (each step shifts in K*V=4 bits), minimizing ||c*z - f(path)||^2 with code scale c (0.95 at 2 bits)
#   scale  = ||e|| / ||f(path)||  (bf16, norm-restoring)
#   decode = scale * f(path)
# f(state) = HYB: h = (state+1)*state;  entry = tlut[(h >> 6) & 511];  entry[0] *= (1 - 2*((h >> 15) & 1))
# tlut = 512x2 k-means codebook of a 2-D standard Gaussian, rescaled to std 0.9682458365518543 (as QTIP).
# Packed record: 512 bits = 32 x uint16, MSB first, QTIP pack_trellis layout (state0's 16 bits, then the low
# 4 bits of states 1..127, minus the last 12 bits which wrap around to the start).
import math
import torch

L, K, V, Q = 16, 2, 2, 9
KV = K * V
D = 256
T = D // V                    # 128 trellis steps per row
NS = 1 << L                   # 65536 states
TLUT_STD = 0.9682458365518543


def make_tlut(seed=0, samples=1 << 20, iters=100, device="cpu"):
    """512x2 k-means codebook of N(0, I_2) (Lloyd iterations), rescaled like QTIP."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    data = torch.randn(samples, 2, generator=g).to(device)
    cent = torch.randn(1 << Q, 2, generator=g).to(device)
    for _ in range(iters):
        a = torch.cdist(data, cent).argmin(1)
        s = torch.zeros_like(cent).index_add_(0, a, data)
        n = torch.bincount(a, minlength=1 << Q).clamp(min=1).unsqueeze(1).to(data.dtype)
        cent = s / n
    cent = cent / cent.std(unbiased=False) * TLUT_STD
    return cent.cpu().float()


def state_table(tlut):
    """f(state) for all 65536 states -> (65536, 2) float32 (QTIP quantlut_sym)."""
    s = torch.arange(NS, dtype=torch.int64)
    h = (s + 1) * s
    flip = 1 - ((h >> 15) & 1) * 2
    idx = (h >> (16 - Q - 1)) & ((1 << Q) - 1)
    f = tlut[idx].clone()
    f[:, 0] = f[:, 0] * flip
    return f


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _step_kernel(cost_ptr, new_ptr, back_ptr, x_ptr, f0_ptr, f1_ptr, t2,
                     NSTATE: tl.constexpr, NGROUP: tl.constexpr, BLOCK: tl.constexpr, TSTEPS: tl.constexpr):
        # one row b, BLOCK groups (low 12 bits of the predecessor). Predecessors of group g: (h << 12) | g.
        b = tl.program_id(0)
        g = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        row = cost_ptr + b.to(tl.int64) * NSTATE
        best = tl.load(row + g)
        arg = tl.zeros([BLOCK], dtype=tl.int32)
        for h in tl.static_range(1, 16):
            c = tl.load(row + h * NGROUP + g)
            better = c < best
            best = tl.where(better, c, best)
            arg = tl.where(better, h, arg)
        tl.store(back_ptr + b.to(tl.int64) * NGROUP + g, arg.to(tl.uint8))
        x0 = tl.load(x_ptr + b.to(tl.int64) * (TSTEPS * 2) + t2)
        x1 = tl.load(x_ptr + b.to(tl.int64) * (TSTEPS * 2) + t2 + 1)
        s = g[:, None] * 16 + tl.arange(0, 16)[None, :]        # new states (BLOCK, 16), contiguous
        d0 = x0 - tl.load(f0_ptr + s)
        d1 = x1 - tl.load(f1_ptr + s)
        tl.store(new_ptr + b.to(tl.int64) * NSTATE + s, best[:, None] + d0 * d0 + d1 * d1)
    HAVE_TRITON = True
except Exception:  # pragma: no cover
    HAVE_TRITON = False


class Encoder:
    def __init__(self, tlut, device, code_scale=0.95, use_triton=True, block=256):
        self.dev = device
        self.F = state_table(tlut).to(device)            # (NS, 2)
        self.F0, self.F1 = self.F[:, 0].contiguous(), self.F[:, 1].contiguous()
        self.c = code_scale
        self.ar16 = torch.arange(16, device=device)
        self.use_triton = use_triton and HAVE_TRITON and torch.device(device).type == "cuda"
        self.block = block

    def _err(self, x):  # x: (B, 2) target pair -> (B, NS) squared error of every state
        return (x[:, :1] - self.F0).square_() + (x[:, 1:] - self.F1).square_()

    def viterbi(self, X, overlap=None):
        """X: (B, T, 2) targets. overlap: (B,) top-12-bit boundary or None. Returns states (B, T) int64."""
        B = X.shape[0]
        cost = self._err(X[:, 0])
        inf = torch.tensor(float("inf"), device=self.dev)
        if overlap is not None:   # start state must be (overlap << 4) | b
            allow = (overlap.unsqueeze(1) << KV) + self.ar16
            m = torch.full((B, NS), float("inf"), device=self.dev)
            m.scatter_(1, allow, 0.0)
            cost = cost + m
        back = torch.empty(T, B, NS >> KV, dtype=torch.uint8, device=self.dev)
        if self.use_triton:
            cost = cost.contiguous()
            other = torch.empty_like(cost)
            Xc = X.contiguous()
            grid = (B, (NS >> KV) // self.block)
            for t in range(1, T):
                _step_kernel[grid](cost, other, back[t], Xc, self.F0, self.F1, 2 * t,
                                   NSTATE=NS, NGROUP=NS >> KV, BLOCK=self.block, TSTEPS=T)
                cost, other = other, cost
        else:
            for t in range(1, T):
                # predecessors of new state s' = (low12 << 4) | b are (h << 12) | low12, h in 0..15
                best, arg = cost.view(B, 16, NS >> KV).min(dim=1)
                back[t] = arg.to(torch.uint8)
                cost = (best.unsqueeze(-1).expand(B, NS >> KV, 16).reshape(B, NS) + self._err(X[:, t]))
        if overlap is not None:   # final state must have low 12 bits == overlap
            allow = overlap.unsqueeze(1) + (self.ar16 << (L - KV))
            m = torch.full((B, NS), float("inf"), device=self.dev)
            m.scatter_(1, allow, 0.0)
            cost = cost + m
        st = torch.empty(B, T, dtype=torch.int64, device=self.dev)
        st[:, T - 1] = cost.argmin(1)
        for t in range(T - 1, 0, -1):
            low12 = st[:, t] >> KV
            h = back[t].gather(1, low12.unsqueeze(1)).squeeze(1).to(torch.int64)
            st[:, t - 1] = (h << (L - KV)) | low12
        return st

    @torch.no_grad()
    def encode(self, E):
        """E: (B, 256) float32 rows. Returns packed codes (B, 32) int16-view-of-uint16, scales (B,) bf16, recon (B,256)."""
        E = E.to(self.dev, torch.float32)
        B = E.shape[0]
        nrm = E.norm(dim=1)
        zero = nrm == 0
        Z = torch.where(zero.unsqueeze(1), torch.zeros_like(E), E * (math.sqrt(D) / nrm.clamp(min=1e-30)).unsqueeze(1))
        X = (Z * self.c).view(B, T, V)
        # pass 1 on the sequence rolled by half: its middle state is the original wrap-around boundary
        Xr = torch.roll(X, T // 2, dims=1)
        st1 = self.viterbi(Xr)
        overlap = st1[:, T // 2] >> KV
        st = self.viterbi(X, overlap)
        fz = self.F[st].reshape(B, D)                       # f(path), unscaled
        fn = fz.norm(dim=1)
        scale = torch.where(zero | (fn == 0), torch.zeros_like(nrm), nrm / fn.clamp(min=1e-30))
        scale_bf = scale.to(torch.bfloat16)
        recon = fz * scale_bf.float().unsqueeze(1)
        return pack(st), scale_bf, recon


def pack(st):
    """states (B, T) -> (B, 32) int16 (bit pattern of uint16), QTIP pack_trellis layout, MSB first."""
    B = st.shape[0]
    # circular bitstream: bits[0:16] = state0; then low 4 bits of state t (t=1..T-1); keep first T*KV bits
    first = st[:, 0]
    bits = torch.empty(B, T * KV + L - KV, dtype=torch.int64, device=st.device)
    sh16 = torch.arange(L - 1, -1, -1, device=st.device)
    bits[:, :L] = (first.unsqueeze(1) >> sh16) & 1
    sh4 = torch.arange(KV - 1, -1, -1, device=st.device)
    low = (st[:, 1:] & ((1 << KV) - 1)).unsqueeze(2) >> sh4         # (B, T-1, 4)
    bits[:, L:] = (low & 1).reshape(B, -1)
    bits = bits[:, : T * KV]                                          # 512 bits
    w = (bits.view(B, -1, 16) << sh16).sum(-1)                         # (B, 32) values 0..65535
    return w.to(torch.int32).to(torch.int16)                          # same bits as uint16


def unpack(words):
    """(B, 32) int16/uint16 bit patterns -> states (B, T) int64 (reference decoder)."""
    w = words.to(torch.int64) & 0xFFFF
    B = w.shape[0]
    sh16 = torch.arange(15, -1, -1, device=w.device)
    bits = ((w.unsqueeze(2) >> sh16) & 1).reshape(B, -1)              # (B, 512)
    bits = torch.cat([bits, bits[:, : L - KV]], dim=1)                # wrap the tail-biting overlap
    st = torch.empty(B, T, dtype=torch.int64, device=w.device)
    st[:, 0] = (bits[:, :L] << sh16).sum(1)
    sh4 = torch.arange(KV - 1, -1, -1, device=w.device)
    nib = (bits[:, L:].view(B, T - 1, KV) << sh4).sum(2)
    for t in range(1, T):
        st[:, t] = ((st[:, t - 1] << KV) & (NS - 1)) | nib[:, t - 1]
    return st


def decode(words, scales, tlut):
    """Reference decoder: (B,32) codes + (B,) bf16 scales -> (B,256) float32 rows."""
    F = state_table(tlut).to(words.device)
    st = unpack(words)
    return F[st].reshape(words.shape[0], D) * scales.float().unsqueeze(1)


def dequant_fp8_rows(w_u8, s_u8):
    """FP8 E4M3 rows (B,256) raw bytes + E8M0 block scales (B,8) raw bytes -> float32 (B,256)."""
    w = w_u8.view(torch.float8_e4m3fn).float()
    s = torch.exp2(s_u8.to(torch.float32) - 127.0)
    return (w.view(-1, 8, 32) * s.unsqueeze(2)).view(-1, 256)
