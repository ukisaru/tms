# -*- coding: utf-8 -*-
"""Custom operators used by the P1 factors (Triton kernels registered with torch.library).

Only the operators that the P1 FX passes insert are defined here:

  p1::mm_skinny       split-K GEMM for small row counts (factor: small_m_gemm_form = splitk_triton<=16)
  p1::rope_qk_tok     RoPE for q and k in one program per token (factor: rope_qk_joint, torch 2.13 graph form)
  p1::rope_qk_tok_cs  same, reading per-token cos/sin inputs (factor: rope_qk_joint, torch 2.16 graph form)

The kernels and launch parameters are copied unchanged from the measuring rig. Only the operator
namespace was renamed (the rig used a different namespace); the namespace does not appear in FX node
names, buffer names or kernel names, so it does not change any compile decision.
"""
import torch

DEVICE = 'cuda'

# Split count S for the split-K GEMM. S is the smallest power of two with ceil(N/64)*S >= 8*n_sm and
# K/S >= 256. If no S satisfies both, the largest S with K/S >= 256 is used (1 if K < 256) and the entry is
# marked clamped. S depends only on (N, K, n_sm), never on the input.
_SPLITK_S = {}
_SPLITK_RED_BLOCK = 1024      # elements per program of the reduction kernel

# (number of qkv columns, head dim) -> (H_q, H_kv); filled by the torch 2.13 RoPE pass from the FX split sizes
ROPE_HEADS = {}

_REG = {}


def splitk_S(N, K, dev):
    key = (int(N), int(K), str(dev))
    if key in _SPLITK_S:
        return _SPLITK_S[key]
    n_sm = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    nb = -(-int(N) // 64)
    S, best, last_ok = 1, None, None
    while int(K) >= 256 * S:
        last_ok = S
        if nb * S >= 8 * n_sm:
            best = S
            break
        S *= 2
    if best is not None:
        r = (best, False, n_sm)
    else:
        r = (last_ok or 1, True, n_sm)
    _SPLITK_S[key] = r
    return r


def register(family):
    """Register the operators once per process. family: '2.13' or '2.16'."""
    if 'base' not in _REG:
        _register_base()
        _REG['base'] = True
    if family == '2.16' and '216' not in _REG:
        _register_216()
        _REG['216'] = True


def _register_base():
    import triton
    import triton.language as tl

    # ---- RoPE, one program per token covering all q and k heads; cos/sin row read once per token
    @triton.jit
    def _rope_tok_k(src, dstq, dstk, pos, cache, ld_src, ld_q, ld_k, ld_cache, H_TOT, H_Q,
                    HB: tl.constexpr, HALF: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        h = tl.arange(0, HB)[:, None]
        d = tl.arange(0, HALF)[None, :]
        hm = h < H_TOT
        ps = tl.load(pos + t).to(tl.int64)
        cs = cache + ps * ld_cache
        cos = tl.load(cs + d).to(tl.float32)            # [1, HALF], read once
        sin = tl.load(cs + HALF + d).to(tl.float32)
        base = src + t * ld_src + h * (2 * HALF)         # q heads and k heads are contiguous in the qkv row
        x1 = tl.load(base + d, mask=hm, other=0.0).to(tl.float32)
        x2 = tl.load(base + HALF + d, mask=hm, other=0.0).to(tl.float32)
        o1 = (x1 * cos - x2 * sin).to(src.dtype.element_ty)
        o2 = (x2 * cos + x1 * sin).to(src.dtype.element_ty)
        mq = hm & (h < H_Q)
        mk = hm & (h >= H_Q)
        qb = dstq + t * ld_q + h * (2 * HALF)
        tl.store(qb + d, o1, mask=mq)
        tl.store(qb + HALF + d, o2, mask=mq)
        kb = dstk + t * ld_k + (h - H_Q) * (2 * HALF)
        tl.store(kb + d, o1, mask=mk)
        tl.store(kb + HALF + d, o2, mask=mk)

    def _heads(qkv, cache):
        D = int(cache.shape[-1])
        hq, hkv = ROPE_HEADS[(int(qkv.shape[1]), D)]
        return D, hq, hkv

    @torch.library.custom_op('p1::rope_qk_tok', mutates_args=())
    def rope_qk_tok(qkv: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor,
                    num_warps: int) -> tuple[torch.Tensor, torch.Tensor]:
        M = qkv.shape[0]
        D, hq, hkv = _heads(qkv, cos_sin_cache)
        q = torch.empty((M, hq * D), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((M, hkv * D), dtype=qkv.dtype, device=qkv.device)
        if M > 0:
            ht = hq + hkv
            hb = 1
            while hb < ht:
                hb *= 2
            _rope_tok_k[(M,)](qkv, q, k, positions, cos_sin_cache, qkv.stride(0), q.stride(0), k.stride(0),
                              cos_sin_cache.stride(0), ht, hq, HB=hb, HALF=D // 2, num_warps=int(num_warps))
        return q, k

    @rope_qk_tok.register_fake
    def _(qkv, positions, cos_sin_cache, num_warps):
        D, hq, hkv = _heads(qkv, cos_sin_cache)
        M = qkv.shape[0]
        return qkv.new_empty((M, hq * D)), qkv.new_empty((M, hkv * D))

    # ---- split-K skinny GEMM. BLOCK_M = thr, BLOCK_N 64, BLOCK_K 128, Triton default num_warps/num_stages.
    @triton.jit
    def _skinny_splitk_k(A, W, WS, M, N, K, KS, lda0, lda1, ldw0, ldw1,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        # Program (n, s) reads rows 0..M-1 of A and rows [n0, n0+BLOCK_N) of W over K range
        # [s*KS, min((s+1)*KS, K)), accumulates in fp32 and writes ws[s, :M, n0:n0+BLOCK_N] (no atomics).
        pid_n = tl.program_id(0)
        s = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)
        k_lo = s * KS
        k_hi = tl.minimum(k_lo + KS, K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_K):
            kk = k0 + rk
            a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1,
                        mask=(rm[:, None] < M) & (kk[None, :] < k_hi), other=0.0)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1,
                        mask=(rn[:, None] < N) & (kk[None, :] < k_hi), other=0.0)
            acc += tl.dot(a, tl.trans(w))
        base = WS + s.to(tl.int64) * M * N
        tl.store(base + rm[:, None].to(tl.int64) * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def _skinny_reduce_k(WS, O, MN, N, ldo, S, BLOCK: tl.constexpr):
        # Sum s = 0..S-1 in a fixed order, round once to the output dtype, write (M, N) row-major
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < MN
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in range(0, S):
            acc += tl.load(WS + offs + s * MN, mask=m, other=0.0)
        r = offs // N
        c = offs % N
        tl.store(O + r * ldo + c, acc.to(O.dtype.element_ty), mask=m)

    @torch.library.custom_op('p1::mm_skinny', mutates_args=())
    def mm_skinny(A: torch.Tensor, W: torch.Tensor, thr: int) -> torch.Tensor:
        M, K = A.shape
        N = W.shape[0]
        if M == 0:
            return A.new_empty((0, N))
        if M > thr:
            return torch.mm(A, W.t())
        S = splitk_S(int(N), int(K), A.device)[0]
        KS = triton.cdiv(K, S)
        ws = torch.empty((S, M, N), dtype=torch.float32, device=A.device)
        _skinny_splitk_k[(triton.cdiv(N, 64), S)](A, W, ws, M, N, K, KS, A.stride(0), A.stride(1), W.stride(0), W.stride(1),
                                                  BLOCK_M=int(thr), BLOCK_N=64, BLOCK_K=128)
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
        _skinny_reduce_k[(triton.cdiv(M * N, _SPLITK_RED_BLOCK),)](ws, out, M * N, N, out.stride(0), S,
                                                                   BLOCK=_SPLITK_RED_BLOCK)
        return out

    @mm_skinny.register_fake
    def _(A, W, thr):
        return A.new_empty((A.shape[0], W.shape[0]))


def _register_216():
    import triton
    import triton.language as tl

    # ---- RoPE for the torch 2.16 graph form: cos and sin are per-token inputs [*, D] (no position gather)
    @triton.jit
    def _rope_tok_cs_k(src, dstq, dstk, cos, sin, ld_src, ld_q, ld_k, ld_cs, H_TOT, H_Q,
                       HB: tl.constexpr, HALF: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        h = tl.arange(0, HB)[:, None]
        d = tl.arange(0, HALF)[None, :]
        hm = h < H_TOT
        cb = cos + t * ld_cs
        sb = sin + t * ld_cs
        c1 = tl.load(cb + d).to(tl.float32)              # [1, HALF], read once per token, broadcast to all heads
        c2 = tl.load(cb + HALF + d).to(tl.float32)
        s1 = tl.load(sb + d).to(tl.float32)
        s2 = tl.load(sb + HALF + d).to(tl.float32)
        base = src + t * ld_src + h * (2 * HALF)
        x1 = tl.load(base + d, mask=hm, other=0.0).to(tl.float32)
        x2 = tl.load(base + HALF + d, mask=hm, other=0.0).to(tl.float32)
        o1 = (x1 * c1 - x2 * s1).to(src.dtype.element_ty)      # first half of x*cos + rotate_half(x)*sin
        o2 = (x2 * c2 + x1 * s2).to(src.dtype.element_ty)      # second half
        mq = hm & (h < H_Q)
        mk = hm & (h >= H_Q)
        qb = dstq + t * ld_q + h * (2 * HALF)
        tl.store(qb + d, o1, mask=mq)
        tl.store(qb + HALF + d, o2, mask=mq)
        kb = dstk + t * ld_k + (h - H_Q) * (2 * HALF)
        tl.store(kb + d, o1, mask=mk)
        tl.store(kb + HALF + d, o2, mask=mk)

    @torch.library.custom_op('p1::rope_qk_tok_cs', mutates_args=())
    def rope_qk_tok_cs(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, hq: int, hkv: int,
                       num_warps: int) -> tuple[torch.Tensor, torch.Tensor]:
        M = qkv.shape[0]
        D = int(cos.shape[-1])
        q = torch.empty((M, hq * D), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((M, hkv * D), dtype=qkv.dtype, device=qkv.device)
        if M > 0:
            c2 = cos.reshape(-1, D)
            s2 = sin.reshape(-1, D)
            if c2.stride(-1) != 1 or s2.stride(-1) != 1 or c2.stride(0) != s2.stride(0):
                c2 = c2.contiguous()
                s2 = s2.contiguous()
            ht = hq + hkv
            hb = 1
            while hb < ht:
                hb *= 2
            _rope_tok_cs_k[(M,)](qkv, q, k, c2, s2, qkv.stride(0), q.stride(0), k.stride(0), c2.stride(0),
                                 ht, hq, HB=hb, HALF=D // 2, num_warps=int(num_warps))
        return q, k

    @rope_qk_tok_cs.register_fake
    def _(qkv, cos, sin, hq, hkv, num_warps):
        D = int(cos.shape[-1])
        M = qkv.shape[0]
        return qkv.new_empty((M, hq * D)), qkv.new_empty((M, hkv * D))
