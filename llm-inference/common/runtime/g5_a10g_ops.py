# Runtime library of the custom operators (torch.ops.g5.*) that the generated sources call.
# Loaded by ../loader/gen_sources_load.py when GEN_OPS names this file.
import torch


class ACC:
    DEVICE = 'cuda'
    current_stream = staticmethod(torch.cuda.current_stream)



_G5_OPS = {}


_SKINNY_CFG = {}


_ROPE_HEADS = {(6144, 128): (32, 8)}


def _g5_ops():
    if _G5_OPS:
        return _G5_OPS
    import triton
    import triton.language as tl

    @triton.jit
    def _silu_mul_k(gu, act, n_el, I, ld_gu, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_el
        r = offs // I
        c = offs % I
        gate = tl.load(gu + r * ld_gu + c, mask=m, other=0.0).to(tl.float32)
        up = tl.load(gu + r * ld_gu + I + c, mask=m, other=0.0).to(tl.float32)
        y = gate * tl.sigmoid(gate) * up
        tl.store(act + r * I + c, y.to(act.dtype.element_ty), mask=m)

    @torch.library.custom_op('g5::mlp_chunked', mutates_args=())
    def mlp_chunked(x: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor, C: int) -> torch.Tensor:
        M = x.shape[0]
        H = w_down.shape[0]
        I2 = w_gu.shape[0]
        I = I2 // 2
        out = torch.empty((M, H), dtype=x.dtype, device=x.device)
        if M == 0:
            return out
        n0 = min(M, C)
        gu = torch.empty((n0, I2), dtype=x.dtype, device=x.device)
        act = torch.empty((n0, I), dtype=x.dtype, device=x.device)
        for s in range(0, M, C):
            e = min(M, s + C)
            n = e - s
            torch.mm(x[s:e], w_gu.t(), out=gu[:n])
            nel = n * I
            _silu_mul_k[triton.cdiv(nel, 512),](gu, act, nel, I, I2, BLOCK=512, num_warps=8)
            torch.mm(act[:n], w_down.t(), out=out[s:e])
        return out

    @mlp_chunked.register_fake
    def _(x, w_gu, w_down, C):
        return x.new_empty((x.shape[0], w_down.shape[0]))

    @triton.jit
    def _skinny_k(A, W, O, M, N, K, lda, ldw, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        n0 = tl.program_id(0) * BLOCK_N
        rn = n0 + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        for m0 in range(0, M, BLOCK_M):
            rm = m0 + tl.arange(0, BLOCK_M)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                kk = k0 + rk
                a = tl.load(A + rm[:, None].to(tl.int64) * lda + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
                w = tl.load(W + rn[:, None].to(tl.int64) * ldw + kk[None, :], mask=(rn[:, None] < N) & (kk[None, :] < K), other=0.0)
                acc += tl.dot(a, tl.trans(w))
            tl.store(O + rm[:, None].to(tl.int64) * ldo + rn[None, :], acc.to(O.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))

    def _skinny_launch(A, W, out, bn):
        M, K = A.shape
        N = W.shape[0]
        _skinny_k[triton.cdiv(N, bn),](A, W, out, M, N, K, A.stride(0), W.stride(0), out.stride(0), BLOCK_M=16, BLOCK_N=bn, BLOCK_K=256, num_warps=4)

    @torch.library.custom_op('g5::mm_small_m', mutates_args=())
    def mm_small_m(A: torch.Tensor, W: torch.Tensor, T: int) -> torch.Tensor:
        M = A.shape[0]
        N, K = W.shape
        if M <= T:
            A_ = A if A.stride(-1) == 1 else A.contiguous()
            out = torch.empty((M, N), dtype=A.dtype, device=A.device)
            if M > 0:
                _skinny_launch(A_, W, out, _SKINNY_CFG.get((N, K), 32))
            return out
        return torch.mm(A, W.t())

    @mm_small_m.register_fake
    def _(A, W, T):
        return A.new_empty((A.shape[0], W.shape[0]))

    def skinny_pick(W):
        N, K = (int(W.shape[0]), int(W.shape[1]))
        if (N, K) in _SKINNY_CFG:
            return _SKINNY_CFG[N, K]
        from triton.testing import do_bench
        from torch._subclasses.fake_tensor import unset_fake_temporarily
        dev = ACC.DEVICE
        best = None
        with unset_fake_temporarily():
            A = torch.randn((16, K), dtype=torch.bfloat16, device=dev)
            Wr = torch.randn((N, K), dtype=torch.bfloat16, device=dev)
            out = torch.empty((16, N), dtype=torch.bfloat16, device=dev)
            for bn in (16, 32, 64):
                t = min((do_bench(lambda: _skinny_launch(A, Wr, out, bn)) for _ in range(3)))
                if best is None or t < best[0]:
                    best = (t, bn)
        _SKINNY_CFG[N, K] = best[1]
        return best[1]

    @triton.jit
    def _rope_k(src, dstq, dstk, pos, cache, ld_src, ld_q, ld_k, ld_cache, H_TOT, H_Q, HALF: tl.constexpr, INPLACE: tl.constexpr):
        p = tl.program_id(0)
        t = (p // H_TOT).to(tl.int64)
        h = p % H_TOT
        offs = tl.arange(0, HALF)
        base = src + t * ld_src + h * (2 * HALF)
        x1 = tl.load(base + offs).to(tl.float32)
        x2 = tl.load(base + HALF + offs).to(tl.float32)
        ps = tl.load(pos + t).to(tl.int64)
        cs = cache + ps * ld_cache
        cos = tl.load(cs + offs).to(tl.float32)
        sin = tl.load(cs + HALF + offs).to(tl.float32)
        o1 = (x1 * cos - x2 * sin).to(src.dtype.element_ty)
        o2 = (x2 * cos + x1 * sin).to(src.dtype.element_ty)
        if INPLACE:
            tl.store(base + offs, o1)
            tl.store(base + HALF + offs, o2)
        elif h < H_Q:
            ob = dstq + t * ld_q + h * (2 * HALF)
            tl.store(ob + offs, o1)
            tl.store(ob + HALF + offs, o2)
        else:
            ob = dstk + t * ld_k + (h - H_Q) * (2 * HALF)
            tl.store(ob + offs, o1)
            tl.store(ob + HALF + offs, o2)

    def _heads(qkv, cache):
        D = int(cache.shape[-1])
        hq, hkv = _ROPE_HEADS[int(qkv.shape[1]), D]
        return (D, hq, hkv)

    @torch.library.custom_op('g5::rope_qk_inplace', mutates_args=('qkv',))
    def rope_qk_inplace(qkv: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor) -> None:
        M = qkv.shape[0]
        D, hq, hkv = _heads(qkv, cos_sin_cache)
        if M == 0:
            return
        _rope_k[M * (hq + hkv),](qkv, qkv, qkv, positions, cos_sin_cache, qkv.stride(0), qkv.stride(0), qkv.stride(0), cos_sin_cache.stride(0), hq + hkv, hq, HALF=D // 2, INPLACE=True)

    @rope_qk_inplace.register_fake
    def _(qkv, positions, cos_sin_cache):
        return None

    @torch.library.custom_op('g5::rope_qk', mutates_args=())
    def rope_qk(qkv: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        M = qkv.shape[0]
        D, hq, hkv = _heads(qkv, cos_sin_cache)
        q = torch.empty((M, hq * D), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((M, hkv * D), dtype=qkv.dtype, device=qkv.device)
        if M > 0:
            _rope_k[M * (hq + hkv),](qkv, q, k, positions, cos_sin_cache, qkv.stride(0), q.stride(0), k.stride(0), cos_sin_cache.stride(0), hq + hkv, hq, HALF=D // 2, INPLACE=False)
        return (q, k)

    @rope_qk.register_fake
    def _(qkv, positions, cos_sin_cache):
        D, hq, hkv = _heads(qkv, cos_sin_cache)
        M = qkv.shape[0]
        return (qkv.new_empty((M, hq * D)), qkv.new_empty((M, hkv * D)))

    @torch.library.custom_op('g5::addmm_res', mutates_args=())
    def addmm_res(res: torch.Tensor, A: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return torch.addmm(res, A, W.t())

    @addmm_res.register_fake
    def _(res, A, W):
        return res.new_empty(res.shape)

    @triton.jit
    def _rope_tok_k(src, dstq, dstk, pos, cache, ld_src, ld_q, ld_k, ld_cache, H_TOT, H_Q, HB: tl.constexpr, HALF: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        h = tl.arange(0, HB)[:, None]
        d = tl.arange(0, HALF)[None, :]
        hm = h < H_TOT
        ps = tl.load(pos + t).to(tl.int64)
        cs = cache + ps * ld_cache
        cos = tl.load(cs + d).to(tl.float32)
        sin = tl.load(cs + HALF + d).to(tl.float32)
        base = src + t * ld_src + h * (2 * HALF)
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

    @torch.library.custom_op('g5::rope_qk_tok', mutates_args=())
    def rope_qk_tok(qkv: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, num_warps: int) -> tuple[torch.Tensor, torch.Tensor]:
        M = qkv.shape[0]
        D, hq, hkv = _heads(qkv, cos_sin_cache)
        q = torch.empty((M, hq * D), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((M, hkv * D), dtype=qkv.dtype, device=qkv.device)
        if M > 0:
            ht = hq + hkv
            hb = 1
            while hb < ht:
                hb *= 2
            _rope_tok_k[M,](qkv, q, k, positions, cos_sin_cache, qkv.stride(0), q.stride(0), k.stride(0), cos_sin_cache.stride(0), ht, hq, HB=hb, HALF=D // 2, num_warps=int(num_warps))
        return (q, k)

    @rope_qk_tok.register_fake
    def _(qkv, positions, cos_sin_cache, num_warps):
        D, hq, hkv = _heads(qkv, cos_sin_cache)
        M = qkv.shape[0]
        return (qkv.new_empty((M, hq * D)), qkv.new_empty((M, hkv * D)))

    @torch.library.custom_op('g5::addmm_inplace', mutates_args=('P',))
    def addmm_inplace(P: torch.Tensor, A: torch.Tensor, W: torch.Tensor) -> None:
        torch.addmm(P, A, W.t(), beta=1, alpha=1, out=P)

    @addmm_inplace.register_fake
    def _(P, A, W):
        return None

    @triton.jit
    def _skinny_splitk_k(A, W, WS, M, N, K, KS, lda0, lda1, ldw0, ldw1, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, W_EVICT: tl.constexpr='', W_CG: tl.constexpr='', A_EVICT: tl.constexpr=''):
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
            a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1, mask=(rm[:, None] < M) & (kk[None, :] < k_hi), other=0.0, eviction_policy=A_EVICT)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < k_hi), other=0.0, cache_modifier=W_CG, eviction_policy=W_EVICT)
            acc += tl.dot(a, tl.trans(w))
        base = WS + s.to(tl.int64) * M * N
        tl.store(base + rm[:, None].to(tl.int64) * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def _skinny_fixup_k(A, W, O, WS, CNT, M, N, K, KS, S, lda0, lda1, ldw0, ldw1, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DIRECT: tl.constexpr, WS_CG: tl.constexpr='', W_EVICT: tl.constexpr='', W_CG: tl.constexpr='', A_EVICT: tl.constexpr=''):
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
            a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1, mask=(rm[:, None] < M) & (kk[None, :] < k_hi), other=0.0, eviction_policy=A_EVICT)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < k_hi), other=0.0, cache_modifier=W_CG, eviction_policy=W_EVICT)
            acc += tl.dot(a, tl.trans(w))
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        o_offs = rm[:, None].to(tl.int64) * ldo + rn[None, :]
        if DIRECT:
            tl.store(O + o_offs, acc.to(O.dtype.element_ty), mask=mask)
        else:
            offs = rm[:, None].to(tl.int64) * N + rn[None, :]
            tl.store(WS + s.to(tl.int64) * M * N + offs, acc, mask=mask)
            tl.debug_barrier()
            old = tl.atomic_add(CNT + pid_n, 1, sem='acq_rel')
            if old == S - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for t in range(0, S):
                    tot += tl.load(WS + t.to(tl.int64) * M * N + offs, mask=mask, other=0.0, cache_modifier=WS_CG)
                tl.store(O + o_offs, tot.to(O.dtype.element_ty), mask=mask)
                tl.store(CNT + pid_n, 0)

    @triton.jit
    def _skinny_reduce_k(WS, O, MN, N, ldo, S, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < MN
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in range(0, S):
            acc += tl.load(WS + offs + s * MN, mask=m, other=0.0)
        r = offs // N
        c = offs % N
        tl.store(O + r * ldo + c, acc.to(O.dtype.element_ty), mask=m)

    @torch.library.custom_op('g5::mm_skinny', mutates_args=())
    def mm_skinny(A: torch.Tensor, W: torch.Tensor, thr: int) -> torch.Tensor:
        M, K = A.shape
        N = W.shape[0]
        if M == 0:
            return A.new_empty((0, N))
        if M > thr:
            return torch.mm(A, W.t())
        S = _splitk_S(int(N), int(K), A.device)[0]
        KS = triton.cdiv(K, S)
        ws = torch.empty((S, M, N), dtype=torch.float32, device=A.device)
        _skinny_splitk_k[triton.cdiv(N, 64), S](A, W, ws, M, N, K, KS, A.stride(0), A.stride(1), W.stride(0), W.stride(1), BLOCK_M=int(thr), BLOCK_N=64, BLOCK_K=128)
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
        _skinny_reduce_k[triton.cdiv(M * N, _SPLITK_RED_BLOCK),](ws, out, M * N, N, out.stride(0), S, BLOCK=_SPLITK_RED_BLOCK)
        return out

    @mm_skinny.register_fake
    def _(A, W, thr):
        return A.new_empty((A.shape[0], W.shape[0]))
    _G5_OPS.update({'skinny_pick': skinny_pick, '_splitk_k': _skinny_splitk_k, '_reduce_k': _skinny_reduce_k, '_fixup_k': _skinny_fixup_k})
    _z_ops()
    return _G5_OPS


_SPLITK_S = {}


_SPLITK_RED_BLOCK = 1024


def _splitk_S(N, K, dev, part=None, bn=64, bk=128):
    key = (int(N), int(K), str(dev))
    if part is not None and part[0] != 'stock_rule':
        key2 = key + tuple(part)
        if key2 not in _SPLITK_S:
            pl = _y03_plan(N, K, part[3], bn, bk, part[4], part[5], 'exact_fill', part[1], part[2], dev)
            _SPLITK_S[key2] = (pl.get('S'), bool(pl.get('clamped')), pl.get('n_sm'))
        return _SPLITK_S[key2]
    if key in _SPLITK_S:
        return _SPLITK_S[key]
    n_sm = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    nb = -(-int(N) // 64)
    S, best, last_ok = (1, None, None)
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


_CFGT_S = {}


_CFGT_CFG = {}


_CFGT_SMAX = {}


_XOPS = {}


def _np2(v):
    p = 1
    while p < int(v):
        p *= 2
    return p


def _cfg_block_m(thr):
    return max(16, _np2(thr))


def _cfg_smax(dev):
    key = str(dev)
    if key not in _CFGT_SMAX:
        import triton
        d = torch.device(dev)
        idx = d.index if d.index is not None else torch.cuda.current_device()
        _CFGT_SMAX[key] = int(triton.runtime.driver.active.utils.get_device_properties(idx)['max_shared_mem'])
    return _CFGT_SMAX[key]


def _cfg_split(N, K, bn, bk, waves, dev, part=None):
    key = (int(N), int(K), int(bn), int(bk), int(waves), str(dev))
    if part is not None and part[0] != 'stock_rule':
        key2 = key + tuple(part)
        if key2 not in _CFGT_S:
            _CFGT_S[key2] = _y03_plan(N, K, part[3], bn, bk, part[4], part[5], 'exact_fill', part[1], part[2], dev).get('S')
        return _CFGT_S[key2]
    if key in _CFGT_S:
        return _CFGT_S[key]
    if int(waves) == 0:
        _CFGT_S[key] = 1
        return 1
    n_sm = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    nb = -(-int(N) // int(bn))
    S, last_ok, best = (1, 1, None)
    while int(K) >= int(bk) * S:
        last_ok = S
        if nb * S >= int(waves) * n_sm:
            best = S
            break
        S *= 2
    _CFGT_S[key] = best if best is not None else last_ok
    return _CFGT_S[key]


def _cfg_cfg(s):
    if s not in _CFGT_CFG:
        import json
        _CFGT_CFG[s] = json.loads(s) if s else {}
    return _CFGT_CFG[s]


def _cfg_compute(A, W, thr, means, c, ex=None, PF=None):
    import triton
    M, K = A.shape
    N = W.shape[0]
    if means == 'a_colmajor_copy':
        A2 = torch.empty_strided((M, K), (1, max(M, 1)), dtype=A.dtype, device=A.device)
        A2.copy_(A)
        return torch.mm(A2, W.t())
    if means == 'swap_ab':
        return torch.mm(W, A.t()).t().contiguous()
    if means == 'cublaslt':
        prev = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library('cublaslt')
        try:
            out = torch.mm(A, W.t())
        finally:
            torch.backends.cuda.preferred_blas_library(prev)
        return out
    if means == 'triton_splitk':
        if c.get('partition') not in (None, 'stock_rule'):
            return _y03_run(A, W, 'small_m_means', _cfg_block_m(thr), int(c['bn']), int(c['bk']), int(c['warps']), int(c['stages']), int(c['waves']), c, ex=ex, PF=PF)
        ops = _g5_ops()
        bn, bk = (int(c['bn']), int(c['bk']))
        S = _cfg_split(N, K, bn, bk, int(c['waves']), A.device)
        KS = triton.cdiv(K, S)
        if ex or c.get('lp'):
            return _z_splitk_run(A, W, S, KS, _cfg_block_m(thr), bn, bk, {'num_warps': int(c['warps']), 'num_stages': int(c['stages'])}, _z_ex(ex, c), PF)
        ws = torch.empty((S, M, N), dtype=torch.float32, device=A.device)
        ops['_splitk_k'][triton.cdiv(N, bn), S](A, W, ws, M, N, K, KS, A.stride(0), A.stride(1), W.stride(0), W.stride(1), BLOCK_M=_cfg_block_m(thr), BLOCK_N=bn, BLOCK_K=bk, num_warps=int(c['warps']), num_stages=int(c['stages']))
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
        ops['_reduce_k'][triton.cdiv(M * N, _SPLITK_RED_BLOCK),](ws, out, M * N, N, out.stride(0), S, BLOCK=_SPLITK_RED_BLOCK)
        return out
    return torch.mm(A, W.t())


def _x_ops():
    if _XOPS:
        return _XOPS
    import triton
    import triton.language as tl
    _g5_ops()
    if _XOPS:
        return _XOPS

    @torch.library.custom_op('g5::mm_small_m_means', mutates_args=())
    def mm_small_m_means(A: torch.Tensor, W: torch.Tensor, thr: int, mode: str, cfg: str) -> torch.Tensor:
        M, K = A.shape
        N = W.shape[0]
        if M == 0:
            return A.new_empty((0, N))
        if M > thr:
            return torch.mm(A, W.t())
        c = _cfg_cfg(cfg)
        means = c.get('means', 'mm') if mode == 'best_of_means_per_shape' else mode
        return _cfg_compute(A, W, int(thr), means, c)

    @mm_small_m_means.register_fake
    def _(A, W, thr, mode, cfg):
        return A.new_empty((A.shape[0], W.shape[0]))

    @triton.jit
    def _embed_rms_k(ids, table, wt, h, y, M, eps, ld_t, D: tl.constexpr, ROWS: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        d = tl.arange(0, D)
        wv = tl.load(wt + d).to(tl.float32)
        for i in tl.static_range(ROWS):
            r = pid * ROWS + i
            m = r < M
            idx = tl.load(ids + r, mask=m, other=0).to(tl.int64)
            x = tl.load(table + idx * ld_t + d, mask=m & (d < D), other=0.0).to(tl.float32)
            tl.store(h + r * D + d, x.to(h.dtype.element_ty), mask=m & (d < D))
            var = tl.sum(x * x, axis=0) / D
            yn = (x * tl.rsqrt(var + eps)).to(y.dtype.element_ty).to(tl.float32)
            tl.store(y + r * D + d, (yn * wv).to(y.dtype.element_ty), mask=m & (d < D))

    @torch.library.custom_op('g5::embed_rmsnorm_cfg', mutates_args=())
    def embed_rmsnorm_cfg(ids: torch.Tensor, table: torch.Tensor, w: torch.Tensor, eps: float, warps: int, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        M = ids.shape[0]
        D = table.shape[1]
        h = table.new_empty((M, D))
        y = table.new_empty((M, D))
        if M > 0:
            _embed_rms_k[triton.cdiv(M, int(rows)),](ids, table, w, h, y, M, float(eps), table.stride(0), D=int(D), ROWS=int(rows), num_warps=int(warps))
        return (h, y)

    @embed_rmsnorm_cfg.register_fake
    def _(ids, table, w, eps, warps, rows):
        return (table.new_empty((ids.shape[0], table.shape[1])), table.new_empty((ids.shape[0], table.shape[1])))

    @torch.library.custom_op('g5::store_residual_sum', mutates_args=('dst',))
    def store_residual_sum(dst: torch.Tensor, src: torch.Tensor) -> None:
        dst.copy_(src)

    @store_residual_sum.register_fake
    def _(dst, src):
        return None
    _XOPS.update({'ok': True})
    return _XOPS


def _y_cdiv(a, b):
    return -(-int(a) // int(b))


_Y03_PROPS = {}


_Y03_PLAN = {}


_TRITON_DEFAULT_WARPS = 4


_TRITON_DEFAULT_STAGES = 3


def _y03_props(dev):
    key = str(dev)
    if key not in _Y03_PROPS:
        p = torch.cuda.get_device_properties(dev)
        _Y03_PROPS[key] = {'n_sm': int(p.multi_processor_count), 'max_thr_sm': int(p.max_threads_per_multi_processor), 'smax': int(_cfg_smax(dev))}
    return _Y03_PROPS[key]


def _y03_exact_S(N, K, bn, bk, occ_eff, n_sm, max_split):
    import math
    nb = _y_cdiv(N, bn)
    best_S, best_f = (None, -1.0)
    for S in range(1, int(max_split) + 1):
        if int(K) < int(bk) * S:
            break
        w = nb * S / float(n_sm * occ_eff)
        f = w / math.ceil(w)
        if f > best_f + 1e-12:
            best_S, best_f = (S, f)
    return best_S


def _y03_plan(N, K, bm, bn, bk, warps, stages, part, occ, ms, dev):
    key = (int(N), int(K), int(bm), int(bn), int(bk), int(warps), int(stages), str(part), int(occ), int(ms), str(dev))
    if key in _Y03_PLAN:
        return _Y03_PLAN[key]
    pr = _y03_props(dev)
    smem = int(stages) * (int(bm) * int(bk) + int(bn) * int(bk)) * 2
    lim = min(pr['smax'] // smem if smem > 0 else 0, pr['max_thr_sm'] // (32 * int(warps)))
    occ_eff = min(int(occ), lim)
    plan = {'partition': part, 'occ': int(occ), 'occ_eff': occ_eff, 'max_split': int(ms), 'n_sm': pr['n_sm'], 'clamped': occ_eff < int(occ)}
    if occ_eff < 1:
        plan.update(mode='stock_mm', clamped=True, why='resource limit (smem %d)' % smem)
        _Y03_PLAN[key] = plan
        return plan
    if part == 'persistent_streamk':
        G = pr['n_sm'] * occ_eff
        nb, kb = (_y_cdiv(N, bn), _y_cdiv(K, bk))
        T = nb * kb
        MS = _y_cdiv(T, G * kb) + 1
        if G * MS * int(bn) <= int(ms) * int(N):
            plan.update(mode='streamk', G=G, T=T, kb=kb, MS=MS)
            _Y03_PLAN[key] = plan
            return plan
        plan.update(streamk_fallback=True, clamped=True)
    S = _y03_exact_S(N, K, bn, bk, occ_eff, pr['n_sm'], ms)
    if S is None:
        plan.update(mode='stock_mm', clamped=True, why='K < bk')
    else:
        plan.update(mode='exact', S=S, KS=_y_cdiv(_y_cdiv(K, S), bk) * int(bk))
    _Y03_PLAN[key] = plan
    return plan


def _y03_run(A, W, kind, bm, bn, bk, warps, stages, waves, c, ex=None, PF=None):
    import triton
    M, K = A.shape
    N = W.shape[0]
    w_eff = _TRITON_DEFAULT_WARPS if warps is None else int(warps)
    s_eff = _TRITON_DEFAULT_STAGES if stages is None else int(stages)
    plan = _y03_plan(N, K, bm, bn, bk, w_eff, s_eff, c['partition'], int(c.get('occ', 1)), int(c.get('max_split', 1)), A.device)
    if plan['mode'] == 'stock_mm':
        return torch.mm(A, W.t())
    ops = _g5_ops()
    yops = _y_ops()
    kw = {} if warps is None else {'num_warps': int(warps), 'num_stages': int(stages)}
    out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    if plan['mode'] == 'streamk':
        G, T, kb, MS = (plan['G'], plan['T'], plan['kb'], plan['MS'])
        ws = torch.empty((G, MS, M, bn), dtype=torch.float32, device=A.device)
        _z_launch('_streamk_k', yops['_streamk_k'], (G,), (A, W, ws, M, N, K, T, G, kb, MS, A.stride(0), A.stride(1), W.stride(0), W.stride(1)), dict(kw, BLOCK_M=int(bm), BLOCK_N=int(bn), BLOCK_K=int(bk)), _z_ex(ex, c).get('lp'))
        yops['_streamk_reduce_k'][_y_cdiv(N, bn), triton.cdiv(M * bn, _SPLITK_RED_BLOCK)](ws, out, M, N, out.stride(0), T, G, kb, MS, BLOCK_N=int(bn), BLOCK=_SPLITK_RED_BLOCK)
        return out
    part = (str(c['partition']), int(c.get('occ', 1)), int(c.get('max_split', 1)), int(bm), w_eff, s_eff)
    if kind == 'small_m_means':
        S = _cfg_split(N, K, bn, bk, int(waves), A.device, part=part)
    else:
        S = _splitk_S(N, K, A.device, part=part, bn=bn, bk=bk)[0]
    if S is None:
        return torch.mm(A, W.t())
    KS = _y_cdiv(_y_cdiv(K, S), bk) * int(bk)
    if ex or c.get('lp'):
        return _z_splitk_run(A, W, S, KS, int(bm), int(bn), int(bk), kw, _z_ex(ex, c), PF)
    ws = torch.empty((S, M, N), dtype=torch.float32, device=A.device)
    ops['_splitk_k'][triton.cdiv(N, bn), S](A, W, ws, M, N, K, KS, A.stride(0), A.stride(1), W.stride(0), W.stride(1), BLOCK_M=int(bm), BLOCK_N=int(bn), BLOCK_K=int(bk), **kw)
    ops['_reduce_k'][triton.cdiv(M * N, _SPLITK_RED_BLOCK),](ws, out, M * N, N, out.stride(0), S, BLOCK=_SPLITK_RED_BLOCK)
    return out


_YOPS = {}


def _y_ops():
    if _YOPS:
        return _YOPS
    import triton
    import triton.language as tl
    _g5_ops()
    _x_ops()
    if _YOPS:
        return _YOPS

    @triton.jit
    def _streamk_k(A, W, WS, M, N, K, T, G, KB, MS, lda0, lda1, ldw0, ldw1, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, W_EVICT: tl.constexpr='', W_CG: tl.constexpr='', A_EVICT: tl.constexpr=''):
        p = tl.program_id(0).to(tl.int64)
        t0 = p * T // G
        t1 = (p + 1) * T // G
        rm = tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)
        cn = tl.arange(0, BLOCK_N)
        if t1 > t0:
            j0 = t0 // KB
            j1 = (t1 - 1) // KB
            for j in range(j0, j1 + 1):
                rn = j * BLOCK_N + cn
                it0 = tl.maximum(t0, j * KB)
                it1 = tl.minimum(t1, (j + 1) * KB)
                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for it in range(it0, it1):
                    kk = (it - j * KB) * BLOCK_K + rk
                    a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1, mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0, eviction_policy=A_EVICT)
                    w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < K), other=0.0, cache_modifier=W_CG, eviction_policy=W_EVICT)
                    acc += tl.dot(a, tl.trans(w))
                slot = j - j0
                base = WS + (p * MS + slot) * M * BLOCK_N
                tl.store(base + rm[:, None].to(tl.int64) * BLOCK_N + cn[None, :], acc, mask=rm[:, None] < M)

    @triton.jit
    def _streamk_reduce_k(WS, O, M, N, ldo, T, G, KB, MS, BLOCK_N: tl.constexpr, BLOCK: tl.constexpr):
        j = tl.program_id(0).to(tl.int64)
        e = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        me = e < M * BLOCK_N
        r = e // BLOCK_N
        c = e % BLOCK_N
        col = j * BLOCK_N + c
        lo = j * KB
        hi = (j + 1) * KB
        p_lo = lo * G // T
        while (p_lo + 1) * T // G <= lo:
            p_lo += 1
        p_hi = p_lo
        while (p_hi + 1 < G) & ((p_hi + 1) * T // G < hi):
            p_hi += 1
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for q in range(p_lo, p_hi + 1):
            t0 = q * T // G
            t1 = (q + 1) * T // G
            if t1 > t0:
                slot = j - t0 // KB
                acc += tl.load(WS + (q * MS + slot) * M * BLOCK_N + e, mask=me, other=0.0)
        tl.store(O + r * ldo + col, acc.to(O.dtype.element_ty), mask=me & (col < N))

    @torch.library.custom_op('g5::mm_skinny_p', mutates_args=())
    def mm_skinny_p(A: torch.Tensor, W: torch.Tensor, thr: int, cfg: str) -> torch.Tensor:
        M, K = A.shape
        N = W.shape[0]
        if M == 0:
            return A.new_empty((0, N))
        if M > thr:
            return torch.mm(A, W.t())
        c = _cfg_cfg(cfg)
        if c.get('partition') in (None, 'stock_rule'):
            if c.get('lp'):
                return torch.ops.g5.mm_skinny_lp(A, W, thr, _z_dumps(c['lp']))
            return torch.ops.g5.mm_skinny(A, W, thr)
        return _y03_run(A, W, 'skinny', int(thr), 64, 128, None, None, 0, c)

    @mm_skinny_p.register_fake
    def _(A, W, thr, cfg):
        return A.new_empty((A.shape[0], W.shape[0]))

    @triton.jit
    def _y64_finish(tot, P, OUT, PART, GCNT, RSTD, rm, rn, mask, M, N, NB, eps, ldp, ldo, pid_n):
        pv = tl.load(P + rm[:, None].to(tl.int64) * ldp + rn[None, :], mask=mask, other=0.0).to(tl.float32)
        o = (tot + pv).to(OUT.dtype.element_ty)
        tl.store(OUT + rm[:, None].to(tl.int64) * ldo + rn[None, :], o, mask=mask)
        of = o.to(tl.float32)
        q = tl.sum(tl.where(mask, of * of, 0.0), axis=1)
        tl.store(PART + pid_n.to(tl.int64) * M + rm, q, mask=rm < M)
        tl.debug_barrier()
        g = tl.atomic_add(GCNT, 1, sem='acq_rel')
        if g == NB - 1:
            ssum = tl.zeros_like(q)
            for jj in range(0, NB):
                ssum += tl.load(PART + jj * M + rm, mask=rm < M, other=0.0, cache_modifier='.cg')
            tl.store(RSTD + rm, tl.rsqrt(ssum / N + eps), mask=rm < M)

    @triton.jit
    def _skinny_fixup_stats_k(A, W, P, WS, OUT, PART, CNT, GCNT, RSTD, M, N, K, KS, S, NB, eps, lda0, lda1, ldw0, ldw1, ldp, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DIRECT: tl.constexpr, W_EVICT: tl.constexpr='', W_CG: tl.constexpr='', A_EVICT: tl.constexpr=''):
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
            a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1, mask=(rm[:, None] < M) & (kk[None, :] < k_hi), other=0.0, eviction_policy=A_EVICT)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < k_hi), other=0.0, cache_modifier=W_CG, eviction_policy=W_EVICT)
            acc += tl.dot(a, tl.trans(w))
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        if DIRECT:
            _y64_finish(acc, P, OUT, PART, GCNT, RSTD, rm, rn, mask, M, N, NB, eps, ldp, ldo, pid_n)
        else:
            offs = rm[:, None].to(tl.int64) * N + rn[None, :]
            tl.store(WS + s.to(tl.int64) * M * N + offs, acc, mask=mask)
            tl.debug_barrier()
            old = tl.atomic_add(CNT + pid_n, 1, sem='acq_rel')
            if old == S - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for t in range(0, S):
                    tot += tl.load(WS + t.to(tl.int64) * M * N + offs, mask=mask, other=0.0, cache_modifier='.cg')
                _y64_finish(tot, P, OUT, PART, GCNT, RSTD, rm, rn, mask, M, N, NB, eps, ldp, ldo, pid_n)

    @triton.jit
    def _skinny_prologue_k(R, RSTD, WN, W, WS, OUT, CNT, M, N, K, KS, S, ldr, ldw0, ldw1, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DIRECT: tl.constexpr, W_EVICT: tl.constexpr='', W_CG: tl.constexpr='', A_EVICT: tl.constexpr=''):
        pid_n = tl.program_id(0)
        s = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)
        k_lo = s * KS
        k_hi = tl.minimum(k_lo + KS, K)
        rs = tl.load(RSTD + rm, mask=rm < M, other=0.0, eviction_policy=A_EVICT)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_K):
            kk = k0 + rk
            mk = (rm[:, None] < M) & (kk[None, :] < k_hi)
            x = tl.load(R + rm[:, None].to(tl.int64) * ldr + kk[None, :], mask=mk, other=0.0, eviction_policy=A_EVICT).to(tl.float32)
            wv = tl.load(WN + kk, mask=kk < k_hi, other=0.0, eviction_policy=A_EVICT).to(tl.float32)
            a = ((x * rs[:, None]).to(R.dtype.element_ty).to(tl.float32) * wv[None, :]).to(R.dtype.element_ty)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < k_hi), other=0.0, cache_modifier=W_CG, eviction_policy=W_EVICT)
            acc += tl.dot(a, tl.trans(w))
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        o_offs = rm[:, None].to(tl.int64) * ldo + rn[None, :]
        if DIRECT:
            tl.store(OUT + o_offs, acc.to(OUT.dtype.element_ty), mask=mask)
        else:
            offs = rm[:, None].to(tl.int64) * N + rn[None, :]
            tl.store(WS + s.to(tl.int64) * M * N + offs, acc, mask=mask)
            tl.debug_barrier()
            old = tl.atomic_add(CNT + pid_n, 1, sem='acq_rel')
            if old == S - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for t in range(0, S):
                    tot += tl.load(WS + t.to(tl.int64) * M * N + offs, mask=mask, other=0.0, cache_modifier='.cg')
                tl.store(OUT + o_offs, tot.to(OUT.dtype.element_ty), mask=mask)

    @triton.jit
    def _y64_finish_reset(tot, P, OUT, PART, GCNT, RSTD, rm, rn, mask, M, N, NB, eps, ldp, ldo, pid_n):
        pv = tl.load(P + rm[:, None].to(tl.int64) * ldp + rn[None, :], mask=mask, other=0.0).to(tl.float32)
        o = (tot + pv).to(OUT.dtype.element_ty)
        tl.store(OUT + rm[:, None].to(tl.int64) * ldo + rn[None, :], o, mask=mask)
        of = o.to(tl.float32)
        q = tl.sum(tl.where(mask, of * of, 0.0), axis=1)
        tl.store(PART + pid_n.to(tl.int64) * M + rm, q, mask=rm < M)
        tl.debug_barrier()
        g = tl.atomic_add(GCNT, 1, sem='acq_rel')
        if g == NB - 1:
            ssum = tl.zeros_like(q)
            for jj in range(0, NB):
                ssum += tl.load(PART + jj * M + rm, mask=rm < M, other=0.0, cache_modifier='.cg')
            tl.store(RSTD + rm, tl.rsqrt(ssum / N + eps), mask=rm < M)
            tl.store(GCNT, 0)

    @triton.jit
    def _skinny_fixup_stats_reset_k(A, W, P, WS, OUT, PART, CNT, GCNT, RSTD, M, N, K, KS, S, NB, eps, lda0, lda1, ldw0, ldw1, ldp, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DIRECT: tl.constexpr, W_EVICT: tl.constexpr='', W_CG: tl.constexpr='', A_EVICT: tl.constexpr=''):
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
            a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1, mask=(rm[:, None] < M) & (kk[None, :] < k_hi), other=0.0, eviction_policy=A_EVICT)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < k_hi), other=0.0, cache_modifier=W_CG, eviction_policy=W_EVICT)
            acc += tl.dot(a, tl.trans(w))
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        if DIRECT:
            _y64_finish_reset(acc, P, OUT, PART, GCNT, RSTD, rm, rn, mask, M, N, NB, eps, ldp, ldo, pid_n)
        else:
            offs = rm[:, None].to(tl.int64) * N + rn[None, :]
            tl.store(WS + s.to(tl.int64) * M * N + offs, acc, mask=mask)
            tl.debug_barrier()
            old = tl.atomic_add(CNT + pid_n, 1, sem='acq_rel')
            if old == S - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for t in range(0, S):
                    tot += tl.load(WS + t.to(tl.int64) * M * N + offs, mask=mask, other=0.0, cache_modifier='.cg')
                _y64_finish_reset(tot, P, OUT, PART, GCNT, RSTD, rm, rn, mask, M, N, NB, eps, ldp, ldo, pid_n)
                tl.store(CNT + pid_n, 0)

    @triton.jit
    def _skinny_prologue_reset_k(R, RSTD, WN, W, WS, OUT, CNT, M, N, K, KS, S, ldr, ldw0, ldw1, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DIRECT: tl.constexpr, W_EVICT: tl.constexpr='', W_CG: tl.constexpr='', A_EVICT: tl.constexpr=''):
        pid_n = tl.program_id(0)
        s = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)
        k_lo = s * KS
        k_hi = tl.minimum(k_lo + KS, K)
        rs = tl.load(RSTD + rm, mask=rm < M, other=0.0, eviction_policy=A_EVICT)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_K):
            kk = k0 + rk
            mk = (rm[:, None] < M) & (kk[None, :] < k_hi)
            x = tl.load(R + rm[:, None].to(tl.int64) * ldr + kk[None, :], mask=mk, other=0.0, eviction_policy=A_EVICT).to(tl.float32)
            wv = tl.load(WN + kk, mask=kk < k_hi, other=0.0, eviction_policy=A_EVICT).to(tl.float32)
            a = ((x * rs[:, None]).to(R.dtype.element_ty).to(tl.float32) * wv[None, :]).to(R.dtype.element_ty)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < k_hi), other=0.0, cache_modifier=W_CG, eviction_policy=W_EVICT)
            acc += tl.dot(a, tl.trans(w))
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        o_offs = rm[:, None].to(tl.int64) * ldo + rn[None, :]
        if DIRECT:
            tl.store(OUT + o_offs, acc.to(OUT.dtype.element_ty), mask=mask)
        else:
            offs = rm[:, None].to(tl.int64) * N + rn[None, :]
            tl.store(WS + s.to(tl.int64) * M * N + offs, acc, mask=mask)
            tl.debug_barrier()
            old = tl.atomic_add(CNT + pid_n, 1, sem='acq_rel')
            if old == S - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for t in range(0, S):
                    tot += tl.load(WS + t.to(tl.int64) * M * N + offs, mask=mask, other=0.0, cache_modifier='.cg')
                tl.store(OUT + o_offs, tot.to(OUT.dtype.element_ty), mask=mask)
                tl.store(CNT + pid_n, 0)

    @triton.jit
    def _y64_pid(M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
        pid = tl.program_id(0)
        num_m = tl.cdiv(M, BLOCK_M)
        num_n = tl.cdiv(N, BLOCK_N)
        width = GROUP_M * num_n
        gid = pid // width
        first_m = gid * GROUP_M
        gsz = tl.minimum(num_m - first_m, GROUP_M)
        pid_m = first_m + pid % width % gsz
        pid_n = pid % width // gsz
        return (pid_m, pid_n)

    @triton.jit
    def _gemm_res_stats_k(A, W, P, OUT, PART, M, N, K, lda0, lda1, ldw0, ldw1, ldp, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
        pid_m, pid_n = _y64_pid(M, N, BLOCK_M, BLOCK_N, GROUP_M)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + rk
            a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1, mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < K), other=0.0)
            acc += tl.dot(a, tl.trans(w))
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        pv = tl.load(P + rm[:, None].to(tl.int64) * ldp + rn[None, :], mask=mask, other=0.0).to(tl.float32)
        o = (acc + pv).to(OUT.dtype.element_ty)
        tl.store(OUT + rm[:, None].to(tl.int64) * ldo + rn[None, :], o, mask=mask)
        of = o.to(tl.float32)
        q = tl.sum(tl.where(mask, of * of, 0.0), axis=1)
        tl.store(PART + pid_n.to(tl.int64) * M + rm, q, mask=rm < M)

    @triton.jit
    def _gemm_norm_prologue_k(R, RSTD, WN, W, O, M, N, K, ldr, ldw0, ldw1, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
        pid_m, pid_n = _y64_pid(M, N, BLOCK_M, BLOCK_N, GROUP_M)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        rs = tl.load(RSTD + rm, mask=rm < M, other=0.0)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + rk
            mk = (rm[:, None] < M) & (kk[None, :] < K)
            x = tl.load(R + rm[:, None].to(tl.int64) * ldr + kk[None, :], mask=mk, other=0.0).to(tl.float32)
            wv = tl.load(WN + kk, mask=kk < K, other=0.0).to(tl.float32)
            a = ((x * rs[:, None]).to(R.dtype.element_ty).to(tl.float32) * wv[None, :]).to(R.dtype.element_ty)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < K), other=0.0)
            acc += tl.dot(a, tl.trans(w))
        tl.store(O + rm[:, None].to(tl.int64) * ldo + rn[None, :], acc.to(O.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))

    def _y64_dec(kind, thr, mode, cfg_s, N, K, dev):
        if kind in ('skinny', 'skinny_p'):
            return {'bm': int(thr), 'bn': 64, 'bk': 128, 'kw': {}, 'S': int(_splitk_S(N, K, dev)[0])}
        if kind == 'small_m_means':
            c = _cfg_cfg(cfg_s)
            means = c.get('means', 'mm') if mode == 'best_of_means_per_shape' else mode
            if means != 'triton_splitk' or 'bn' not in c:
                return None
            bn, bk = (int(c['bn']), int(c['bk']))
            return {'bm': _cfg_block_m(thr), 'bn': bn, 'bk': bk, 'kw': {'num_warps': int(c['warps']), 'num_stages': int(c['stages'])}, 'S': int(_cfg_split(N, K, bn, bk, int(c['waves']), dev))}
        return None

    def _y64_orig_call(kind, A, W, thr, mode, cfg_s):
        if kind == 'small_m_means':
            return torch.ops.g5.mm_small_m_means(A, W, int(thr), str(mode), str(cfg_s))
        if kind == 'skinny':
            lp = _cfg_cfg(str(cfg_s)).get('lp')
            if lp:
                return torch.ops.g5.mm_skinny_lp(A, W, int(thr), _z_dumps(lp))
            return torch.ops.g5.mm_skinny(A, W, int(thr))
        if kind == 'skinny_p':
            return torch.ops.g5.mm_skinny_p(A, W, int(thr), str(cfg_s))
        return torch.mm(A, W.t())

    @torch.library.custom_op('g5::gemm_res_stats', mutates_args=())
    def gemm_res_stats(P: torch.Tensor, A: torch.Tensor, W: torch.Tensor, thr: int, cfg: str, min_m: int, ecfg: str) -> tuple[torch.Tensor, torch.Tensor]:
        M, K = A.shape
        N = W.shape[0]
        c = _cfg_cfg(cfg)
        e = _cfg_cfg(ecfg)
        eps = float(e['eps'])
        kind = c.get('kind', 'mm')
        res = torch.empty((M, N), dtype=P.dtype, device=A.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=A.device)
        if M == 0:
            return (res, rstd)
        P_ = P if P.stride(-1) == 1 else P.contiguous()
        if M <= int(thr):
            d = _y64_dec(kind, thr, c.get('mode', ''), c.get('cfg', ''), N, K, A.device) if c.get('dec') else None
            if d is not None:
                S = max(1, int(d['S']))
                KS = triton.cdiv(K, S)
                nb = triton.cdiv(N, d['bn'])
                part = torch.empty((nb, M), dtype=torch.float32, device=A.device)
                fcr = bool(c.get('fcr'))
                if fcr:
                    tk = _z_ticket(_FCR, A.device, c['site'], nb + 1)
                    cnt, gcnt = (tk[:nb], tk[nb:])
                else:
                    cnt = torch.zeros((nb,), dtype=torch.int32, device=A.device)
                    gcnt = torch.zeros((1,), dtype=torch.int32, device=A.device)
                ws = torch.empty((S, M, N), dtype=torch.float32, device=A.device) if S > 1 else rstd
                _z_launch('_skinny_fixup_stats_reset_k' if fcr else '_skinny_fixup_stats_k', _skinny_fixup_stats_reset_k if fcr else _skinny_fixup_stats_k, (nb, S), (A, W, P_, ws, res, part, cnt, gcnt, rstd, M, N, K, KS, S, nb, eps, A.stride(0), A.stride(1), W.stride(0), W.stride(1), P_.stride(0), res.stride(0)), dict(d['kw'], BLOCK_M=d['bm'], BLOCK_N=d['bn'], BLOCK_K=d['bk'], DIRECT=S == 1), c.get('lp'))
                return (res, rstd)
            y = _y64_orig_call(kind, A, W, thr, c.get('mode', ''), c.get('cfg', ''))
            res.copy_((y.float() + P_.float()).to(P.dtype))
        elif M >= int(min_m) and e.get('prefill'):
            bm, bn, bk, gm = (int(e['bm']), int(e['bn']), int(e['bk']), int(e['group_m']))
            nb = triton.cdiv(N, bn)
            part = torch.empty((nb, M), dtype=torch.float32, device=A.device)
            grid = (triton.cdiv(M, bm) * nb,)
            _gemm_res_stats_k[grid](A, W, P_, res, part, M, N, K, A.stride(0), A.stride(1), W.stride(0), W.stride(1), P_.stride(0), res.stride(0), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, num_warps=int(e['warps']), num_stages=int(e['stages']))
            ssum = part[0].clone()
            for j in range(1, nb):
                ssum += part[j]
            torch.rsqrt(ssum / N + eps, out=rstd)
            return (res, rstd)
        else:
            torch.addmm(P_, A, W.t(), out=res)
        torch.rsqrt(res.float().pow(2).mean(-1) + eps, out=rstd)
        return (res, rstd)

    @gemm_res_stats.register_fake
    def _(P, A, W, thr, cfg, min_m, ecfg):
        return (P.new_empty((A.shape[0], W.shape[0])), A.new_empty((A.shape[0],), dtype=torch.float32))

    @torch.library.custom_op('g5::gemm_norm_prologue', mutates_args=())
    def gemm_norm_prologue(res: torch.Tensor, rstd: torch.Tensor, w: torch.Tensor, eps: float, W: torch.Tensor, kind: str, thr: int, mode: str, cfg: str) -> torch.Tensor:
        M, K = res.shape
        N = W.shape[0]
        c = _cfg_cfg(cfg)
        e = c.get('ecfg') or {}
        if M == 0:
            return res.new_empty((0, N))
        R = res if res.stride(-1) == 1 else res.contiguous()
        if M <= int(thr) and c.get('dec'):
            d = _y64_dec(kind, thr, mode, c.get('orig', ''), N, K, res.device)
            if d is not None:
                S = max(1, int(d['S']))
                KS = triton.cdiv(K, S)
                nb = triton.cdiv(N, d['bn'])
                out = torch.empty((M, N), dtype=res.dtype, device=res.device)
                ws = torch.empty((S, M, N), dtype=torch.float32, device=res.device) if S > 1 else rstd
                fcr = bool(c.get('fcr'))
                if not fcr:
                    cnt = torch.zeros((nb,), dtype=torch.int32, device=res.device)
                else:
                    cnt = _z_ticket(_FCR, res.device, c['site'], nb) if S > 1 else out
                _z_launch('_skinny_prologue_reset_k' if fcr else '_skinny_prologue_k', _skinny_prologue_reset_k if fcr else _skinny_prologue_k, (nb, S), (R, rstd, w, W, ws, out, cnt, M, N, K, KS, S, R.stride(0), W.stride(0), W.stride(1), out.stride(0)), dict(d['kw'], BLOCK_M=d['bm'], BLOCK_N=d['bn'], BLOCK_K=d['bk'], DIRECT=S == 1), c.get('lp'))
                return out
        elif M >= int(c.get('min_m', 2 ** 31)) and e.get('prefill'):
            bm, bn, bk, gm = (int(e['bm']), int(e['bn']), int(e['bk']), int(e['group_m']))
            out = torch.empty((M, N), dtype=res.dtype, device=res.device)
            grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
            _gemm_norm_prologue_k[grid](R, rstd, w, W, out, M, N, K, R.stride(0), W.stride(0), W.stride(1), out.stride(0), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, num_warps=int(e['warps']), num_stages=int(e['stages']))
            return out
        a = ((R.float() * rstd[:, None]).to(res.dtype).float() * w.float()).to(res.dtype)
        return _y64_orig_call(kind, a, W, thr, mode, c.get('orig', ''))

    @gemm_norm_prologue.register_fake
    def _(res, rstd, w, eps, W, kind, thr, mode, cfg):
        return res.new_empty((res.shape[0], W.shape[0]))

    @torch.library.custom_op('g5::down_acc_inplace', mutates_args=('S',))
    def down_acc_inplace(S: torch.Tensor, X: torch.Tensor, W: torch.Tensor, kind: str, thr: int, mode: str, cfg: str) -> None:
        M = X.shape[0]
        if M == 0:
            return
        if kind == 'mm' or M > int(thr):
            torch.addmm(S, X, W.t(), beta=1, alpha=1, out=S)
            return
        y = _y64_orig_call(kind, X, W, thr, mode, cfg)
        S.copy_((S.float() + y.float()).to(S.dtype))

    @down_acc_inplace.register_fake
    def _(S, X, W, kind, thr, mode, cfg):
        return None

    @triton.jit
    def _silu_mul_inplace_k(GU, I, ld, BLOCK: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = j < I
        g = tl.load(GU + t * ld + j, mask=m, other=0.0).to(tl.float32)
        u = tl.load(GU + t * ld + I + j, mask=m, other=0.0).to(tl.float32)
        sg = (g * tl.sigmoid(g)).to(GU.dtype.element_ty).to(tl.float32)
        tl.store(GU + t * ld + j, (sg * u).to(GU.dtype.element_ty), mask=m)

    @torch.library.custom_op('g5::silu_mul_inplace', mutates_args=('gu',))
    def silu_mul_inplace(gu: torch.Tensor) -> None:
        M = gu.shape[0]
        I = gu.shape[1] // 2
        if M == 0:
            return
        _silu_mul_inplace_k[M, triton.cdiv(I, 1024)](gu, I, gu.stride(0), BLOCK=1024)

    @silu_mul_inplace.register_fake
    def _(gu):
        return None
    _YOPS.update({'_streamk_k': _streamk_k, '_streamk_reduce_k': _streamk_reduce_k, '_y64_dec': _y64_dec, '_y64_orig_call': _y64_orig_call, '_y64_pid': _y64_pid})
    return _YOPS


_SFS_CNT = {}


_SAD_CNT = {}


_FCR = {}


_LPR = {}


_PF_STREAM = {}


_PF_EV = {}


_ZOPS = {}


def _z_capturing():
    return bool(torch.cuda.is_current_stream_capturing())


def _z_ticket(reg, dev, site, n):
    key = (str(dev), int(site), int(n))
    t = reg.get(key)
    if t is None:
        t = torch.zeros((int(n),), dtype=torch.int32, device=dev)
        if not _z_capturing():
            reg[key] = t
    return t


def _z_lp_consts(w, a):
    return {'W_EVICT': 'evict_first' if w in ('evict_first', 'evict_first_cg') else '', 'W_CG': '.cg' if w in ('cg', 'evict_first_cg') else '', 'A_EVICT': 'evict_last' if a == 'evict_last' else ''}


def _z_launch(name, kernel, grid, args, kw, lp):
    if not lp:
        kernel[grid](*args, **kw)
        return
    w, a = (str(lp.get('w', 'none')), str(lp.get('a', 'none')))
    if w == 'evict_first_cg':
        if name not in _LPR:
            try:
                kernel[grid](*args, **kw, **_z_lp_consts(w, a))
                _LPR[name] = w
                return
            except Exception:
                kernel[grid](*args, **kw, **_z_lp_consts('cg', a))
                _LPR[name] = 'cg'
                return
        w = _LPR[name]
    kernel[grid](*args, **kw, **_z_lp_consts(w, a))


def _z_ex(ex, c):
    d = dict(ex or {})
    if c and c.get('lp') and ('lp' not in d):
        d['lp'] = c['lp']
    return d


def _z_splitk_run(A, W, S, KS, bm, bn, bk, kw, ex, PF=None):
    import triton
    ops = _g5_ops()
    M, K = A.shape
    N = W.shape[0]
    fs, lp, pf = (ex.get('fs') or {}, ex.get('lp'), ex.get('pf'))
    v = fs.get('v', 'two_stage')
    direct = S == 1 and v in ('direct_when_s1', 'last_cta_fixup')
    fix = S > 1 and v == 'last_cta_fixup'
    nb = triton.cdiv(N, bn)
    out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    blk = dict(kw, BLOCK_M=int(bm), BLOCK_N=int(bn), BLOCK_K=int(bk))
    if direct or fix:
        ws = torch.empty((S, M, N), dtype=torch.float32, device=A.device) if fix else out
        cnt = _z_ticket(_SFS_CNT, A.device, fs.get('site', 0), nb) if fix else out
        _z_launch('_skinny_fixup_k', ops['_fixup_k'], (nb, S), (A, W, out, ws, cnt, M, N, K, KS, S, A.stride(0), A.stride(1), W.stride(0), W.stride(1), out.stride(0)), dict(blk, DIRECT=bool(direct), WS_CG='.cg' if fs.get('w') == 'cg' else ''), lp)
        return out
    ws = torch.empty((S, M, N), dtype=torch.float32, device=A.device)
    _z_launch('_skinny_splitk_k', ops['_splitk_k'], (nb, S), (A, W, ws, M, N, K, KS, A.stride(0), A.stride(1), W.stride(0), W.stride(1)), blk, lp)
    nred = triton.cdiv(M * N, _SPLITK_RED_BLOCK)
    if pf and PF is not None:
        ops['_reduce_pf_k'][nred,](ws, out, M * N, N, out.stride(0), S, PF, int(pf['nb']), int(pf['ctas']), BLOCK=_SPLITK_RED_BLOCK)
    else:
        ops['_reduce_k'][nred,](ws, out, M * N, N, out.stride(0), S, BLOCK=_SPLITK_RED_BLOCK)
    return out


def _z_decode(kind, A, W, thr, mode, cfg, ex, PF=None):
    import triton
    M, K = A.shape
    N = W.shape[0]
    if M == 0:
        return A.new_empty((0, N))
    if M > int(thr):
        return torch.mm(A, W.t())
    c = _cfg_cfg(cfg) if cfg else {}
    ex = _z_ex(ex, c)
    if kind == 'small_m_means':
        means = c.get('means', 'mm') if mode == 'best_of_means_per_shape' else mode
        return _cfg_compute(A, W, int(thr), means, c, ex=ex, PF=PF)
    if kind == 'skinny_p' and c.get('partition') not in (None, 'stock_rule'):
        return _y03_run(A, W, 'skinny', int(thr), 64, 128, None, None, 0, c, ex=ex, PF=PF)
    S = _splitk_S(int(N), int(K), A.device)[0]
    return _z_splitk_run(A, W, S, triton.cdiv(K, S), int(thr), 64, 128, {}, ex, PF)


def _z_orig(d, A, W):
    return _yops_get('_y64_orig_call')(d['kind'], A, W, int(d['thr']), d['mode'], d['cfg'])


def _yops_get(name):
    return _y_ops()[name]


def _z_ops():
    if _ZOPS:
        return _ZOPS
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    _g5_ops()
    _x_ops()
    yops = _y_ops()
    if _ZOPS:
        return _ZOPS
    _y64_pid, _y64_dec = (yops['_y64_pid'], yops['_y64_dec'])

    @torch.library.custom_op('g5::mm_skinny_lp', mutates_args=())
    def mm_skinny_lp(A: torch.Tensor, W: torch.Tensor, thr: int, lp: str) -> torch.Tensor:
        return _z_decode('skinny', A, W, thr, '', '', {'lp': _cfg_cfg(lp)})

    @mm_skinny_lp.register_fake
    def _(A, W, thr, lp):
        return A.new_empty((A.shape[0], W.shape[0]))

    def _fs_ex(fs):
        f = _cfg_cfg(fs)
        return {'fs': f, 'lp': f['lp']} if f.get('lp') else {'fs': f}

    @torch.library.custom_op('g5::mm_skinny_fs', mutates_args=())
    def mm_skinny_fs(A: torch.Tensor, W: torch.Tensor, thr: int, fs: str) -> torch.Tensor:
        return _z_decode('skinny', A, W, thr, '', '', _fs_ex(fs))

    @mm_skinny_fs.register_fake
    def _(A, W, thr, fs):
        return A.new_empty((A.shape[0], W.shape[0]))

    @torch.library.custom_op('g5::mm_skinny_p_fs', mutates_args=())
    def mm_skinny_p_fs(A: torch.Tensor, W: torch.Tensor, thr: int, cfg: str, fs: str) -> torch.Tensor:
        return _z_decode('skinny_p', A, W, thr, '', cfg, _fs_ex(fs))

    @mm_skinny_p_fs.register_fake
    def _(A, W, thr, cfg, fs):
        return A.new_empty((A.shape[0], W.shape[0]))

    @torch.library.custom_op('g5::mm_small_m_means_fs', mutates_args=())
    def mm_small_m_means_fs(A: torch.Tensor, W: torch.Tensor, thr: int, mode: str, cfg: str, fs: str) -> torch.Tensor:
        return _z_decode('small_m_means', A, W, thr, mode, cfg, _fs_ex(fs))

    @mm_small_m_means_fs.register_fake
    def _(A, W, thr, mode, cfg, fs):
        return A.new_empty((A.shape[0], W.shape[0]))

    @triton.jit
    def _l2_prefetch_k(PF, NBYTES, CTAS, BLOCK: tl.constexpr, ESIZE: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        chunk = tl.cdiv(NBYTES, CTAS)
        lo = pid * chunk
        hi = tl.minimum(lo + chunk, NBYTES)
        line = tl.arange(0, BLOCK // 128) * 128
        for b in range(lo, hi, BLOCK):
            x = tl.minimum(b + line, NBYTES - 128)
            tl.inline_asm_elementwise('prefetch.global.L2::evict_last [$1]; mov.u32 $0, 0;', '=r,l', [PF + x // ESIZE], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _skinny_reduce_pf_k(WS, O, MN, N, ldo, S, PF, PFN, PF_CTAS, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        if pid < PF_CTAS:
            chunk = tl.cdiv(PFN, PF_CTAS)
            lo = pid * chunk
            hi = tl.minimum(lo + chunk, PFN)
            line = tl.arange(0, 32) * 128
            for b in range(lo, hi, 4096):
                x = tl.minimum(b + line, PFN - 128)
                tl.inline_asm_elementwise('prefetch.global.L2::evict_last [$1]; mov.u32 $0, 0;', '=r,l', [PF + x // 2], dtype=tl.int32, is_pure=False, pack=1)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < MN
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in range(0, S):
            acc += tl.load(WS + offs + s * MN, mask=m, other=0.0)
        r = offs // N
        c = offs % N
        tl.store(O + r * ldo + c, acc.to(O.dtype.element_ty), mask=m)
    _G5_OPS['_reduce_pf_k'] = _skinny_reduce_pf_k

    @torch.library.custom_op('g5::mm_skinny_pf', mutates_args=())
    def mm_skinny_pf(A: torch.Tensor, W: torch.Tensor, PF: torch.Tensor, thr: int, ex: str) -> torch.Tensor:
        return _z_decode('skinny', A, W, thr, '', '', _cfg_cfg(ex), PF)

    @mm_skinny_pf.register_fake
    def _(A, W, PF, thr, ex):
        return A.new_empty((A.shape[0], W.shape[0]))

    @torch.library.custom_op('g5::mm_skinny_p_pf', mutates_args=())
    def mm_skinny_p_pf(A: torch.Tensor, W: torch.Tensor, PF: torch.Tensor, thr: int, cfg: str, ex: str) -> torch.Tensor:
        return _z_decode('skinny_p', A, W, thr, '', cfg, _cfg_cfg(ex), PF)

    @mm_skinny_p_pf.register_fake
    def _(A, W, PF, thr, cfg, ex):
        return A.new_empty((A.shape[0], W.shape[0]))

    @torch.library.custom_op('g5::mm_small_m_means_pf', mutates_args=())
    def mm_small_m_means_pf(A: torch.Tensor, W: torch.Tensor, PF: torch.Tensor, thr: int, mode: str, cfg: str, ex: str) -> torch.Tensor:
        return _z_decode('small_m_means', A, W, thr, mode, cfg, _cfg_cfg(ex), PF)

    @mm_small_m_means_pf.register_fake
    def _(A, W, PF, thr, mode, cfg, ex):
        return A.new_empty((A.shape[0], W.shape[0]))

    @torch.library.custom_op('g5::l2_prefetch', mutates_args=())
    def l2_prefetch(y: torch.Tensor, W_next: torch.Tensor, thr: int, nbytes: int, ctas: int) -> torch.Tensor:
        tok = torch.empty((1,), dtype=torch.int32, device=W_next.device)
        M = y.shape[0]
        if M == 0 or M > int(thr):
            return tok
        dev = W_next.device
        side = _z_side_stream(dev)
        main = torch.cuda.current_stream(dev)
        e0 = torch.cuda.Event()
        main.record_event(e0)
        side.wait_event(e0)
        with torch.cuda.stream(side):
            _l2_prefetch_k[int(ctas),](W_next, int(nbytes), int(ctas), BLOCK=4096, ESIZE=int(W_next.element_size()))
        e1 = torch.cuda.Event()
        side.record_event(e1)
        _PF_EV[int(tok.data_ptr())] = (e0, e1)
        return tok

    @l2_prefetch.register_fake
    def _(y, W_next, thr, nbytes, ctas):
        return W_next.new_empty((1,), dtype=torch.int32)

    @torch.library.custom_op('g5::l2_prefetch_join', mutates_args=('tok',))
    def l2_prefetch_join(tok: torch.Tensor) -> None:
        ev = _PF_EV.pop(int(tok.data_ptr()), None)
        if ev is not None:
            torch.cuda.current_stream(tok.device).wait_event(ev[1])

    @l2_prefetch_join.register_fake
    def _(tok):
        return None

    @triton.jit
    def _skinny_addmm_k(A, W, P, OUT, WS, CNT, M, N, K, KS, S, lda0, lda1, ldw0, ldw1, ldp, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DIRECT: tl.constexpr, W_EVICT: tl.constexpr='', W_CG: tl.constexpr='', A_EVICT: tl.constexpr=''):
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
            a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1, mask=(rm[:, None] < M) & (kk[None, :] < k_hi), other=0.0, eviction_policy=A_EVICT)
            w = tl.load(W + rn[:, None].to(tl.int64) * ldw0 + kk[None, :].to(tl.int64) * ldw1, mask=(rn[:, None] < N) & (kk[None, :] < k_hi), other=0.0, cache_modifier=W_CG, eviction_policy=W_EVICT)
            acc += tl.dot(a, tl.trans(w))
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        p_offs = rm[:, None].to(tl.int64) * ldp + rn[None, :]
        o_offs = rm[:, None].to(tl.int64) * ldo + rn[None, :]
        if DIRECT:
            pv = tl.load(P + p_offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(OUT + o_offs, (acc + pv).to(OUT.dtype.element_ty), mask=mask)
        else:
            offs = rm[:, None].to(tl.int64) * N + rn[None, :]
            tl.store(WS + s.to(tl.int64) * M * N + offs, acc, mask=mask)
            tl.debug_barrier()
            old = tl.atomic_add(CNT + pid_n, 1, sem='acq_rel')
            if old == S - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for t in range(0, S):
                    tot += tl.load(WS + t.to(tl.int64) * M * N + offs, mask=mask, other=0.0, cache_modifier='.cg')
                pv = tl.load(P + p_offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(OUT + o_offs, (tot + pv).to(OUT.dtype.element_ty), mask=mask)
                tl.store(CNT + pid_n, 0)

    def _z_addmm_run(P, OUT, A, W, thr, cfg, site):
        M, K = A.shape
        N = W.shape[0]
        c = _cfg_cfg(cfg)
        if M > int(thr) or P.stride(-1) != 1 or OUT.stride(-1) != 1:
            return False
        d = _y64_dec(c['kind'], int(thr), c['mode'], c['cfg'], N, K, A.device)
        if d is None:
            return False
        S = max(1, int(d['S']))
        nb = triton.cdiv(N, d['bn'])
        direct = S == 1
        ws = OUT if direct else torch.empty((S, M, N), dtype=torch.float32, device=A.device)
        cnt = OUT if direct else _z_ticket(_SAD_CNT, A.device, int(site), nb)
        _z_launch('_skinny_addmm_k', _skinny_addmm_k, (nb, S), (A, W, P, OUT, ws, cnt, M, N, K, triton.cdiv(K, S), S, A.stride(0), A.stride(1), W.stride(0), W.stride(1), P.stride(0), OUT.stride(0)), dict(d['kw'], BLOCK_M=d['bm'], BLOCK_N=d['bn'], BLOCK_K=d['bk'], DIRECT=direct), c.get('lp'))
        return True

    @torch.library.custom_op('g5::skinny_addmm', mutates_args=('P',))
    def skinny_addmm(P: torch.Tensor, A: torch.Tensor, W: torch.Tensor, thr: int, cfg: str, site: int) -> None:
        M = A.shape[0]
        if M == 0 or _z_addmm_run(P, P, A, W, thr, cfg, site):
            return
        c = _cfg_cfg(cfg)
        if M <= int(thr) and c.get('src') == 'down_acc_inplace':
            y = _z_orig(dict(c, thr=thr), A, W)
            P.copy_((P.float() + y.float()).to(P.dtype))
            return
        torch.addmm(P, A, W.t(), beta=1, alpha=1, out=P)

    @skinny_addmm.register_fake
    def _(P, A, W, thr, cfg, site):
        return None

    @torch.library.custom_op('g5::skinny_addmm_out', mutates_args=())
    def skinny_addmm_out(P: torch.Tensor, A: torch.Tensor, W: torch.Tensor, thr: int, cfg: str, site: int) -> torch.Tensor:
        out = torch.empty((A.shape[0], W.shape[0]), dtype=P.dtype, device=P.device)
        if A.shape[0] == 0 or _z_addmm_run(P, out, A, W, thr, cfg, site):
            return out
        return torch.addmm(P, A, W.t(), out=out)

    @skinny_addmm_out.register_fake
    def _(P, A, W, thr, cfg, site):
        return P.new_empty((A.shape[0], W.shape[0]))

    @triton.jit
    def _dual_gemm_silu_k(A, W, O, M, I, K, lda0, lda1, ldw0, ldw1, ldo, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr, FORM: tl.constexpr):
        pid_m, pid_n = _y64_pid(M, I, BLOCK_M, BLOCK_N, GROUP_M)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        wg = W + rn[:, None].to(tl.int64) * ldw0
        wu = W + (I + rn[:, None]).to(tl.int64) * ldw0
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + rk
            a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1, mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
            mw = (rn[:, None] < I) & (kk[None, :] < K)
            g_ = tl.load(wg + kk[None, :].to(tl.int64) * ldw1, mask=mw, other=0.0)
            u_ = tl.load(wu + kk[None, :].to(tl.int64) * ldw1, mask=mw, other=0.0)
            acc_g += tl.dot(a, tl.trans(g_))
            acc_u += tl.dot(a, tl.trans(u_))
        g = acc_g.to(O.dtype.element_ty).to(tl.float32)
        u = acc_u.to(O.dtype.element_ty).to(tl.float32)
        if FORM == 0:
            y = g / (1.0 + libdevice.exp(-g)) * u
        else:
            y = (g * tl.sigmoid(g)).to(O.dtype.element_ty).to(tl.float32) * u
        tl.store(O + rm[:, None].to(tl.int64) * ldo + rn[None, :], y.to(O.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < I))

    @triton.jit
    def _silu_mul_form_k(GU, O, I, ldg, ldo, BLOCK: tl.constexpr, FORM: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = j < I
        g = tl.load(GU + t * ldg + j, mask=m, other=0.0).to(tl.float32)
        u = tl.load(GU + t * ldg + I + j, mask=m, other=0.0).to(tl.float32)
        if FORM == 0:
            y = g / (1.0 + libdevice.exp(-g)) * u
        else:
            y = (g * tl.sigmoid(g)).to(O.dtype.element_ty).to(tl.float32) * u
        tl.store(O + t * ldo + j, y.to(O.dtype.element_ty), mask=m)

    def _silu_run(gu, act, form):
        I = act.shape[1]
        _silu_mul_form_k[gu.shape[0], triton.cdiv(I, 1024)](gu, act, I, gu.stride(0), act.stride(0), BLOCK=1024, FORM=int(form))

    @torch.library.custom_op('g5::gated_mlp_dual', mutates_args=())
    def gated_mlp_dual(A: torch.Tensor, Wgu: torch.Tensor, thr: int, cfg: str, form: int, pitch: int) -> torch.Tensor:
        M, K = A.shape
        I = Wgu.shape[0] // 2
        c = _cfg_cfg(cfg)
        out = torch.empty_strided((M, I), (int(pitch), 1), dtype=A.dtype, device=A.device)
        if M == 0:
            return out
        if c.get('ok') and M >= int(c['min_m']):
            grid = (triton.cdiv(M, c['bm']) * triton.cdiv(I, c['bn']),)
            _dual_gemm_silu_k[grid](A, Wgu, out, M, I, K, A.stride(0), A.stride(1), Wgu.stride(0), Wgu.stride(1), out.stride(0), BLOCK_M=int(c['bm']), BLOCK_N=int(c['bn']), BLOCK_K=int(c['bk']), GROUP_M=int(c['group_m']), FORM=int(form), num_warps=int(c['warps']), num_stages=int(c['stages']))
            return out
        gu = _z_orig(dict(c['gu'], thr=thr), A, Wgu)
        _silu_run(gu, out, form)
        return out

    @gated_mlp_dual.register_fake
    def _(A, Wgu, thr, cfg, form, pitch):
        return torch.empty_strided((A.shape[0], Wgu.shape[0] // 2), (int(pitch), 1), dtype=A.dtype, device=A.device)

    @torch.library.custom_op('g5::gated_mlp_chunked', mutates_args=())
    def gated_mlp_chunked(A: torch.Tensor, Wgu: torch.Tensor, Wd: torch.Tensor, cfg: str) -> torch.Tensor:
        M = A.shape[0]
        I2 = Wgu.shape[0]
        I, H = (I2 // 2, Wd.shape[0])
        c = _cfg_cfg(cfg)
        C, form = (int(c['C']), int(c['form']))
        if M == 0:
            return A.new_empty((0, H))
        if M <= C:
            gu = _z_orig(c['gu'], A, Wgu)
            act = torch.empty((M, I), dtype=A.dtype, device=A.device)
            _silu_run(gu, act, form)
            del gu
            return _z_orig(c['dn'], act, Wd)
        out = torch.empty((M, H), dtype=A.dtype, device=A.device)
        gu_c = torch.empty((C, I2), dtype=A.dtype, device=A.device)
        act_c = torch.empty((C, I), dtype=A.dtype, device=A.device)
        for s in range(0, M, C):
            e = min(M, s + C)
            n = e - s
            torch.mm(A[s:e], Wgu.t(), out=gu_c[:n])
            _silu_run(gu_c[:n], act_c[:n], form)
            torch.mm(act_c[:n], Wd.t(), out=out[s:e])
        return out

    @gated_mlp_chunked.register_fake
    def _(A, Wgu, Wd, cfg):
        return A.new_empty((A.shape[0], Wd.shape[0]))

    @triton.jit
    def _qkv_rope_prefill_k(A, W, Q, K_, QKV, POS, CACHE, M, K, lda0, lda1, ldw0, ldw1, ldq, ldk, ldqkv, ldc, H_Q, H_KV, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr, OUT_FORM: tl.constexpr, HALF: tl.constexpr):
        pid_m, h = _y64_pid(M, H_Q + 2 * H_KV, BLOCK_M, 1, GROUP_M)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        d = tl.arange(0, HALF)
        rk = tl.arange(0, BLOCK_K)
        col = h * (2 * HALF)
        acc1 = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
        w1 = W + (col + d[:, None]).to(tl.int64) * ldw0
        w2 = W + (col + HALF + d[:, None]).to(tl.int64) * ldw0
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + rk
            a = tl.load(A + rm[:, None].to(tl.int64) * lda0 + kk[None, :].to(tl.int64) * lda1, mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
            b1 = tl.load(w1 + kk[None, :].to(tl.int64) * ldw1, mask=kk[None, :] < K, other=0.0)
            b2 = tl.load(w2 + kk[None, :].to(tl.int64) * ldw1, mask=kk[None, :] < K, other=0.0)
            acc1 += tl.dot(a, tl.trans(b1))
            acc2 += tl.dot(a, tl.trans(b2))
        mask = rm[:, None] < M
        x1b = acc1.to(QKV.dtype.element_ty)
        x2b = acc2.to(QKV.dtype.element_ty)
        row = rm[:, None].to(tl.int64)
        fb = QKV + row * ldqkv + col + d[None, :]
        if h < H_Q + H_KV:
            ps = tl.load(POS + rm, mask=rm < M, other=0).to(tl.int64)
            cs = CACHE + ps[:, None] * ldc + d[None, :]
            cos = tl.load(cs, mask=mask, other=0.0).to(tl.float32)
            sin = tl.load(cs + HALF, mask=mask, other=0.0).to(tl.float32)
            x1 = x1b.to(tl.float32)
            x2 = x2b.to(tl.float32)
            o1 = (x1 * cos - x2 * sin).to(QKV.dtype.element_ty)
            o2 = (x2 * cos + x1 * sin).to(QKV.dtype.element_ty)
            if OUT_FORM == 1:
                tl.store(fb, o1, mask=mask)
                tl.store(fb + HALF, o2, mask=mask)
            elif h < H_Q:
                ob = Q + row * ldq + col + d[None, :]
                tl.store(ob, o1, mask=mask)
                tl.store(ob + HALF, o2, mask=mask)
            else:
                ob = K_ + row * ldk + (h - H_Q) * (2 * HALF) + d[None, :]
                tl.store(ob, o1, mask=mask)
                tl.store(ob + HALF, o2, mask=mask)
        else:
            tl.store(fb, x1b, mask=mask)
            tl.store(fb + HALF, x2b, mask=mask)

    @torch.library.custom_op('g5::qkv_rope_prefill', mutates_args=())
    def qkv_rope_prefill(A: torch.Tensor, W: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, thr: int, cfg: str, out_form: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M, K = A.shape
        N = W.shape[0]
        c = _cfg_cfg(cfg)
        hq, hkv, D = (int(c['hq']), int(c['hkv']), int(c['D']))
        if M == 0 or not c.get('ok') or M < int(c['min_m']) or (M <= int(thr)):
            qkv = _z_orig(dict(c['gemm'], thr=thr), A, W)
            _ROPE_HEADS.setdefault((int(N), D), (hq, hkv))
            if int(out_form) == 1:
                torch.ops.g5.rope_qk_inplace(qkv, positions, cos_sin_cache)
                return (A.new_empty((0, hq * D)), A.new_empty((0, hkv * D)), qkv)
            q, k = torch.ops.g5.rope_qk_tok(qkv, positions, cos_sin_cache, int(c['rope_warps']))
            return (q, k, qkv)
        mq = 0 if int(out_form) == 1 else M
        qkv = torch.empty((M, N), dtype=A.dtype, device=A.device)
        q = torch.empty((mq, hq * D), dtype=A.dtype, device=A.device)
        k = torch.empty((mq, hkv * D), dtype=A.dtype, device=A.device)
        qp, kp = (qkv, qkv) if int(out_form) == 1 else (q, k)
        _qkv_rope_prefill_k[triton.cdiv(M, c['bm']) * (hq + 2 * hkv),](A, W, qp, kp, qkv, positions, cos_sin_cache, M, K, A.stride(0), A.stride(1), W.stride(0), W.stride(1), qp.stride(0), kp.stride(0), qkv.stride(0), cos_sin_cache.stride(0), hq, hkv, BLOCK_M=int(c['bm']), BLOCK_K=int(c['bk']), GROUP_M=int(c['group_m']), OUT_FORM=int(out_form), HALF=D // 2, num_warps=int(c['warps']), num_stages=int(c['stages']))
        return (q, k, qkv)

    @qkv_rope_prefill.register_fake
    def _(A, W, positions, cos_sin_cache, thr, cfg, out_form):
        c = _cfg_cfg(cfg)
        D = int(c['D'])
        M = A.shape[0]
        mq = 0 if int(out_form) == 1 else M
        return (A.new_empty((mq, int(c['hq']) * D)), A.new_empty((mq, int(c['hkv']) * D)), A.new_empty((M, W.shape[0])))
    _ZOPS.update({'_l2_prefetch_k': _l2_prefetch_k, '_skinny_addmm_k': _skinny_addmm_k})
    return _ZOPS


def _z_side_stream(dev):
    d = torch.device(dev)
    key = torch.cuda.current_device() if d.index is None else int(d.index)
    if key not in _PF_STREAM:
        _PF_STREAM[key] = torch.cuda.Stream(device=key)
    return _PF_STREAM[key]


def _z_dumps(d):
    import json
    return json.dumps(d, sort_keys=True)


_g5_ops()
_x_ops()
_y_ops()
_z_ops()
