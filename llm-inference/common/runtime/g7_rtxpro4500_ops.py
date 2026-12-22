# Runtime library of the custom operators (torch.ops.g7.*) that the generated sources call.
# Loaded by ../loader/gen_sources_load.py when GEN_OPS names this file.
import torch
import math as _math
import functools as _functools
import ctypes as _ct
import json as _json
import os as _os


class ACC:
    DEVICE = 'cuda'
    current_stream = staticmethod(torch.cuda.current_stream)



try:
    import triton as _triton
    import triton.language as tl
    from torch._inductor.runtime.triton_helpers import libdevice as _libdevice

    @_triton.jit
    def _g7_gateup_act_kernel(X, W, Y, T, N, K, sxm, sxk, swn, swk, sym, syn, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
        pid = tl.program_id(0)
        grid_m = tl.cdiv(T, BM)
        grid_n = tl.cdiv(N, BN)
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + pid % group_size
        pid_n = pid % width // group_size
        rm = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        rn = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        rk = tl.arange(0, BK).to(tl.int64)
        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            a = tl.load(X + rm[:, None] * sxm + kk[None, :] * sxk, mask=(rm[:, None] < T) & (kk[None, :] < K), other=0.0)
            bmask = (rn[None, :] < N) & (kk[:, None] < K)
            bg = tl.load(W + rn[None, :] * swn + kk[:, None] * swk, mask=bmask, other=0.0)
            bu = tl.load(W + (rn[None, :] + N) * swn + kk[:, None] * swk, mask=bmask, other=0.0)
            acc_g += tl.dot(a, bg)
            acc_u += tl.dot(a, bu)
        g = acc_g.to(tl.bfloat16).to(tl.float32)
        v = acc_u.to(tl.bfloat16).to(tl.float32)
        y = g / (1.0 + _libdevice.exp(-g)) * v
        tl.store(Y + rm[:, None] * sym + rn[None, :] * syn, y.to(Y.dtype.element_ty), mask=(rm[:, None] < T) & (rn[None, :] < N))

    @_triton.jit
    def _g7_rope_pair_kernel(QKV, POS, CACHE, OUT, n_pairs, H, D, half, o_r, n_tab, s_qt, s_qc, s_pt, s_ct, s_cd, s_ot, s_oh, s_od, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        i = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = i < n_pairs
        t = i // (H * half)
        h = i // half % H
        d = i % half
        col = o_r + h * D + d
        a = tl.load(QKV + t * s_qt + col * s_qc, mask=m, other=0.0).to(tl.float32)
        b = tl.load(QKV + t * s_qt + (col + half) * s_qc, mask=m, other=0.0).to(tl.float32)
        p = tl.load(POS + t * s_pt, mask=m, other=0).to(tl.int64)
        p = tl.where(p < 0, p + n_tab, p)
        c = tl.load(CACHE + p * s_ct + d * s_cd, mask=m, other=0.0).to(tl.float32)
        s = tl.load(CACHE + p * s_ct + (half + d) * s_cd, mask=m, other=0.0).to(tl.float32)
        o1 = a * c - b * s
        o2 = b * c + a * s
        tl.store(OUT + t * s_ot + h * s_oh + d * s_od, o1.to(OUT.dtype.element_ty), mask=m)
        tl.store(OUT + t * s_ot + h * s_oh + (d + half) * s_od, o2.to(OUT.dtype.element_ty), mask=m)
except Exception:
    _g7_gateup_act_kernel = None
    _g7_rope_pair_kernel = None


def _g7_has(name):
    try:
        getattr(torch.ops.g7, name)
        return True
    except Exception:
        return False


if not _g7_has('mm_route'):

    @torch.library.custom_op('g7::mm_route', mutates_args=())
    def _g7_mm_route(A: torch.Tensor, W: torch.Tensor, route: str, split: int) -> torch.Tensor:
        M = A.shape[0]
        lib = route if split == 0 or M <= split else None
        if lib is None:
            return torch.mm(A, W.t())
        prev = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library(lib)
        try:
            out = torch.mm(A, W.t())
        finally:
            torch.backends.cuda.preferred_blas_library(prev)
        return out

    @_g7_mm_route.register_fake
    def _g7_mm_route_fake(A, W, route, split):
        return A.new_empty((A.shape[0], W.shape[0]))


if not _g7_has('addmm_into'):

    @torch.library.custom_op('g7::addmm_into', mutates_args=('c',))
    def _g7_addmm_into(c: torch.Tensor, A: torch.Tensor, W: torch.Tensor) -> None:
        torch.addmm(c, A, W.t(), out=c)

    @_g7_addmm_into.register_fake
    def _g7_addmm_into_fake(c, A, W):
        return None


if not _g7_has('gateup_act_gemm'):

    @torch.library.custom_op('g7::gateup_act_gemm', mutates_args=())
    def _g7_gateup_act_gemm(x: torch.Tensor, W: torch.Tensor, N: int) -> torch.Tensor:
        T = x.shape[0]
        out = torch.empty((T, N), dtype=x.dtype, device=x.device)
        if T == 0 or N == 0:
            return out
        K = x.shape[1]
        grid = ((T + 63) // 64 * ((N + 63) // 64),)
        _g7_gateup_act_kernel[grid](x, W, out, T, N, K, x.stride(0), x.stride(1), W.stride(0), W.stride(1), out.stride(0), out.stride(1), BM=64, BN=64, BK=32, GROUP_M=8, num_warps=4, num_stages=3)
        return out

    @_g7_gateup_act_gemm.register_fake
    def _g7_gateup_act_gemm_fake(x, W, N):
        return x.new_empty((x.shape[0], N))


if not _g7_has('rope_pairwise'):

    @torch.library.custom_op('g7::rope_pairwise', mutates_args=())
    def _g7_rope_pairwise(qkv: torch.Tensor, pos: torch.Tensor, cache: torch.Tensor, o_r: int, H_r: int, D: int) -> torch.Tensor:
        T = qkv.shape[0]
        out = torch.empty((T, H_r, D), dtype=qkv.dtype, device=qkv.device)
        n_pairs = T * H_r * (D // 2)
        if n_pairs == 0:
            return out
        grid = ((n_pairs + 511) // 512,)
        _g7_rope_pair_kernel[grid](qkv, pos, cache, out, n_pairs, H_r, D, D // 2, o_r, cache.shape[0], qkv.stride(0), qkv.stride(1), pos.stride(0), cache.stride(0), cache.stride(1), out.stride(0), out.stride(1), out.stride(2), BLOCK=512, num_warps=4)
        return out

    @_g7_rope_pairwise.register_fake
    def _g7_rope_pairwise_fake(qkv, pos, cache, o_r, H_r, D):
        return qkv.new_empty((qkv.shape[0], H_r, D))


def _cdiv(a, b):
    return (a + b - 1) // b


try:
    if _g7_gateup_act_kernel is None:
        raise ImportError('triton')

    @_triton.jit
    def _g7_mm_kernel(A, W, Y, M, N, K, sam, sak, swn, swk, sym, syn, step_n, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr, EVICT: tl.constexpr, INTER: tl.constexpr):
        pid = tl.program_id(0)
        grid_m = tl.cdiv(M, BM)
        grid_n = tl.cdiv(N, BN)
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + pid % group_size
        pid_n = pid % width // group_size
        if INTER:
            pid_n = pid_n * step_n % grid_n
        rm = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        rn = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        rk = tl.arange(0, BK).to(tl.int64)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            amask = (rm[:, None] < M) & (kk[None, :] < K)
            bmask = (rn[None, :] < N) & (kk[:, None] < K)
            if EVICT:
                a = tl.load(A + rm[:, None] * sam + kk[None, :] * sak, mask=amask, other=0.0, eviction_policy='evict_last')
                b = tl.load(W + rn[None, :] * swn + kk[:, None] * swk, mask=bmask, other=0.0, eviction_policy='evict_first')
            else:
                a = tl.load(A + rm[:, None] * sam + kk[None, :] * sak, mask=amask, other=0.0)
                b = tl.load(W + rn[None, :] * swn + kk[:, None] * swk, mask=bmask, other=0.0)
            acc += tl.dot(a, b)
        tl.store(Y + rm[:, None] * sym + rn[None, :] * syn, acc.to(Y.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))

    @_triton.jit
    def _g7_mm_part_kernel(A, W, P, M, N, K, L, sam, sak, swn, swk, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr, EVICT: tl.constexpr):
        pid0 = tl.program_id(0)
        grid_m = tl.cdiv(M, BM)
        grid_n = tl.cdiv(N, BN)
        j = pid0 // (grid_m * grid_n)
        pid = pid0 % (grid_m * grid_n)
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + pid % group_size
        pid_n = pid % width // group_size
        rm = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        rn = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        rk = tl.arange(0, BK).to(tl.int64)
        k_lo = j * L
        k_hi = tl.minimum(K, k_lo + L)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BK):
            kk = k0 + rk
            amask = (rm[:, None] < M) & (kk[None, :] < k_hi)
            bmask = (rn[None, :] < N) & (kk[:, None] < k_hi)
            if EVICT:
                a = tl.load(A + rm[:, None] * sam + kk[None, :] * sak, mask=amask, other=0.0, eviction_policy='evict_last')
                b = tl.load(W + rn[None, :] * swn + kk[:, None] * swk, mask=bmask, other=0.0, eviction_policy='evict_first')
            else:
                a = tl.load(A + rm[:, None] * sam + kk[None, :] * sak, mask=amask, other=0.0)
                b = tl.load(W + rn[None, :] * swn + kk[:, None] * swk, mask=bmask, other=0.0)
            acc += tl.dot(a, b)
        base = j.to(tl.int64) * M * N
        tl.store(P + base + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

    @_triton.jit
    def _g7_mm_sum_kernel(P, Y, n, N, sym, syn, S: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = i < n
        acc = tl.load(P + i, mask=m, other=0.0)
        for j in range(1, S):
            acc = acc + tl.load(P + j * n + i, mask=m, other=0.0)
        tl.store(Y + i // N * sym + i % N * syn, acc.to(Y.dtype.element_ty), mask=m)

    @_triton.jit
    def _g7_silu_mul_kernel(G_, U_, O_, n, N, sg, su, so, ROUND: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = i < n
        t = i // N
        c = i % N
        g = tl.load(G_ + t * sg + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(U_ + t * su + c, mask=m, other=0.0).to(tl.float32)
        s = g / (1.0 + _libdevice.exp(-g))
        if ROUND:
            s = s.to(tl.bfloat16).to(tl.float32)
        tl.store(O_ + t * so + c, (s * u).to(O_.dtype.element_ty), mask=m)

    @_triton.jit
    def _g7_down_act_kernel(GU, W, Y, M, N, K, sgt, sgc, swn, swk, sym, syn, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
        pid = tl.program_id(0)
        grid_m = tl.cdiv(M, BM)
        grid_n = tl.cdiv(N, BN)
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + pid % group_size
        pid_n = pid % width // group_size
        rm = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        rn = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        rk = tl.arange(0, BK).to(tl.int64)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            amask = (rm[:, None] < M) & (kk[None, :] < K)
            g = tl.load(GU + rm[:, None] * sgt + kk[None, :] * sgc, mask=amask, other=0.0).to(tl.float32)
            v = tl.load(GU + rm[:, None] * sgt + (kk[None, :] + K) * sgc, mask=amask, other=0.0).to(tl.float32)
            s = (g / (1.0 + _libdevice.exp(-g))).to(tl.bfloat16).to(tl.float32)
            a = (s * v).to(tl.bfloat16)
            b = tl.load(W + rn[None, :] * swn + kk[:, None] * swk, mask=(rn[None, :] < N) & (kk[:, None] < K), other=0.0)
            acc += tl.dot(a, b)
        tl.store(Y + rm[:, None] * sym + rn[None, :] * syn, acc.to(Y.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))

    @_triton.jit
    def _g7_rope_pack_kernel(QKV, POS, CACHE, O1, O2, O3, n_pairs, half, D, n_tab, s_qt, s_qc, s_pt, s_ct, s_cd, o1, o2, o3, H1, H2, H3, R1: tl.constexpr, R2: tl.constexpr, R3: tl.constexpr, BLOCK: tl.constexpr):
        H = H1 + H2 + H3
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = i < n_pairs
        t = i // (H * half)
        h = i // half % H
        d = i % half
        p1 = h < H1
        p2 = (h >= H1) & (h < H1 + H2)
        p3 = h >= H1 + H2
        hl = tl.where(p1, h, tl.where(p2, h - H1, h - H1 - H2))
        off = tl.where(p1, o1, tl.where(p2, o2, o3))
        col = off + hl * D + d
        a = tl.load(QKV + t * s_qt + col * s_qc, mask=m, other=0.0).to(tl.float32)
        b = tl.load(QKV + t * s_qt + (col + half) * s_qc, mask=m, other=0.0).to(tl.float32)
        rot = p1 & (R1 == 1) | p2 & (R2 == 1) | p3 & (R3 == 1)
        p = tl.load(POS + t * s_pt, mask=m & rot, other=0).to(tl.int64)
        p = tl.where(p < 0, p + n_tab, p)
        c = tl.load(CACHE + p * s_ct + d * s_cd, mask=m & rot, other=0.0).to(tl.float32)
        s = tl.load(CACHE + p * s_ct + (half + d) * s_cd, mask=m & rot, other=0.0).to(tl.float32)
        y1 = tl.where(rot, a * c - b * s, a).to(O1.dtype.element_ty)
        y2 = tl.where(rot, b * c + a * s, b).to(O1.dtype.element_ty)
        tl.store(O1 + t * (H1 * D) + hl * D + d, y1, mask=m & p1)
        tl.store(O1 + t * (H1 * D) + hl * D + d + half, y2, mask=m & p1)
        tl.store(O2 + t * (H2 * D) + hl * D + d, y1, mask=m & p2)
        tl.store(O2 + t * (H2 * D) + hl * D + d + half, y2, mask=m & p2)
        tl.store(O3 + t * (H3 * D) + hl * D + d, y1, mask=m & p3)
        tl.store(O3 + t * (H3 * D) + hl * D + d + half, y2, mask=m & p3)

    @_triton.jit
    def _g7_rope_row_kernel(QKV, POS, CACHE, O1, O2, o1, o2, H1, H2, D, n_tab, s_qt, s_qc, s_pt, s_ct, s_cd, HALF: tl.constexpr, HB: tl.constexpr):
        pid = tl.program_id(0)
        nb = tl.cdiv(H1 + H2, HB)
        t = (pid // nb).to(tl.int64)
        h = (pid % nb * HB + tl.arange(0, HB)).to(tl.int64)
        d = tl.arange(0, HALF).to(tl.int64)
        p = tl.load(POS + t * s_pt).to(tl.int64)
        p = tl.where(p < 0, p + n_tab, p)
        c = tl.load(CACHE + p * s_ct + d * s_cd).to(tl.float32)[None, :]
        s = tl.load(CACHE + p * s_ct + (HALF + d) * s_cd).to(tl.float32)[None, :]
        is1 = h < H1
        hl = tl.where(is1, h, h - H1)
        col = (tl.where(is1, o1, o2) + hl * D)[:, None] + d[None, :]
        m = (h < H1 + H2)[:, None] & (d[None, :] < HALF)
        a = tl.load(QKV + t * s_qt + col * s_qc, mask=m, other=0.0).to(tl.float32)
        b = tl.load(QKV + t * s_qt + (col + HALF) * s_qc, mask=m, other=0.0).to(tl.float32)
        y1 = (a * c - b * s).to(O1.dtype.element_ty)
        y2 = (b * c + a * s).to(O1.dtype.element_ty)
        q = (hl * D)[:, None] + d[None, :]
        m1 = m & is1[:, None]
        m2 = m & (h >= H1)[:, None]
        tl.store(O1 + t * (H1 * D) + q, y1, mask=m1)
        tl.store(O1 + t * (H1 * D) + q + HALF, y2, mask=m1)
        tl.store(O2 + t * (H2 * D) + q, y1, mask=m2)
        tl.store(O2 + t * (H2 * D) + q + HALF, y2, mask=m2)

    @_triton.jit
    def _g7_qkv_rope_kernel(X, W, POS, CACHE, O1, O2, O3, T, N, K, n_tab, sxm, sxk, swn, swk, s_pt, s_ct, s_cd, h1, h2, h3, H1, H2, H3, BM: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
        pid = tl.program_id(0)
        grid_m = tl.cdiv(T, BM)
        grid_n = tl.cdiv(N, D)
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + pid % group_size
        h = pid % width // group_size
        rm = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        rn = (h * D + tl.arange(0, D)).to(tl.int64)
        rk = tl.arange(0, BK).to(tl.int64)
        acc = tl.zeros((BM, D), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            a = tl.load(X + rm[:, None] * sxm + kk[None, :] * sxk, mask=(rm[:, None] < T) & (kk[None, :] < K), other=0.0)
            b = tl.load(W + rn[None, :] * swn + kk[:, None] * swk, mask=(rn[None, :] < N) & (kk[:, None] < K), other=0.0)
            acc += tl.dot(a, b)
        y = acc.to(tl.bfloat16).to(tl.float32)
        d = tl.arange(0, HALF).to(tl.int64)
        rmask = rm < T
        p = tl.load(POS + rm * s_pt, mask=rmask, other=0).to(tl.int64)
        p = tl.where(p < 0, p + n_tab, p)
        tmask = rmask[:, None] & (d[None, :] < HALF)
        c = tl.load(CACHE + p[:, None] * s_ct + d[None, :] * s_cd, mask=tmask, other=0.0).to(tl.float32)
        s = tl.load(CACHE + p[:, None] * s_ct + (d[None, :] + HALF) * s_cd, mask=tmask, other=0.0).to(tl.float32)
        u, w = tl.split(tl.permute(tl.reshape(y, (BM, 2, HALF)), (0, 2, 1)))
        r1 = u * c - w * s
        r2 = w * c + u * s
        rot = tl.reshape(tl.permute(tl.join(r1, r2), (0, 2, 1)), (BM, D)).to(O1.dtype.element_ty)
        raw = y.to(O1.dtype.element_ty)
        dd = tl.arange(0, D).to(tl.int64)
        m = rmask[:, None] & (dd[None, :] < D)
        if (h >= h1) & (h < h1 + H1):
            tl.store(O1 + rm[:, None] * (H1 * D) + (h - h1) * D + dd[None, :], rot, mask=m)
        if (h >= h2) & (h < h2 + H2):
            tl.store(O2 + rm[:, None] * (H2 * D) + (h - h2) * D + dd[None, :], rot, mask=m)
        if (h >= h3) & (h < h3 + H3):
            tl.store(O3 + rm[:, None] * (H3 * D) + (h - h3) * D + dd[None, :], raw, mask=m)
    _I2_KERNELS = True
except Exception:
    _I2_KERNELS = False


def _interleave_step(grid_n):
    s = max(1, _math.isqrt(grid_n))
    if s * s < grid_n:
        s += 1
    while _math.gcd(s, grid_n) != 1:
        s += 1
    return s


def _launch_mm(A, W, out, bm, bn, bk, warps, stages, ks=1, evict=False, inter=False):
    M, K, N = (int(A.shape[0]), int(A.shape[1]), int(W.shape[0]))
    if out is None:
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    gm, gn = (_cdiv(M, bm), _cdiv(N, bn))
    if ks > 1 and ks * M * N * 4 > 16 << 20:
        ks = 1
    if ks > 1:
        part = torch.empty((ks, M, N), dtype=torch.float32, device=A.device)
        L = bk * _cdiv(_cdiv(K, bk), ks)
        _g7_mm_part_kernel[gm * gn * ks,](A, W, part, M, N, K, L, A.stride(0), A.stride(1), W.stride(0), W.stride(1), BM=bm, BN=bn, BK=bk, GROUP_M=8, EVICT=bool(evict), num_warps=warps, num_stages=stages)
        n = M * N
        _g7_mm_sum_kernel[_cdiv(n, 1024),](part, out, n, N, out.stride(0), out.stride(1), S=ks, BLOCK=1024, num_warps=4)
        return out
    _g7_mm_kernel[gm * gn,](A, W, out, M, N, K, A.stride(0), A.stride(1), W.stride(0), W.stride(1), out.stride(0), out.stride(1), _interleave_step(gn) if inter else 1, BM=bm, BN=bn, BK=bk, GROUP_M=8, EVICT=bool(evict), INTER=bool(inter), num_warps=warps, num_stages=stages)
    return out


def _plain_mm(A, W, out=None):
    return torch.mm(A, W.t()) if out is None else torch.mm(A, W.t(), out=out)


def _mm_split(A, W, s, out=None):
    M, N = (int(A.shape[0]), int(W.shape[0]))
    if s <= 1 or M >= 1024:
        return _plain_mm(A, W, out)
    if out is None:
        out = A.new_empty((M, N))
    c = _cdiv(N, s)
    for j in range(s):
        a, b = (j * c, min(N, j * c + c))
        if a < b:
            torch.mm(A, W[a:b].t(), out=out[:, a:b])
    return out


def _mm_pad(A, W, P, s, out=None):
    M, K = (int(A.shape[0]), int(A.shape[1]))
    if not 0 < M < P:
        return _mm_split(A, W, s, out)
    A2 = torch.zeros((P, K), dtype=A.dtype, device=A.device)
    A2[:M].copy_(A)
    r = _mm_split(A2, W, s)[:M]
    if out is None:
        return r.clone()
    out.copy_(r)
    return out


def _blas_mm(A, W, route, split, out=None):
    M = int(A.shape[0])
    if not (split == 0 or M <= split):
        return _plain_mm(A, W, out)
    prev = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library(route)
    try:
        return _plain_mm(A, W, out)
    finally:
        torch.backends.cuda.preferred_blas_library(prev)


@_functools.lru_cache(maxsize=512)
def _g7_cfg(s):
    return _json.loads(s) if s else {}


def _tab_ge(tab, M):
    for m, c in tab or []:
        if m >= M:
            return c
    return None


def _tab_le(tab, M):
    r = None
    for m, c in tab or []:
        if m <= M:
            r = c
    return r


def _run_tile(A, W, c, out):
    if not isinstance(c, (list, tuple)):
        return _plain_mm(A, W, out)
    bm, bn, bk, w, st, ks, ev, it = c
    return _launch_mm(A, W, out, bm, bn, bk, w, st, ks, bool(ev), bool(it))


def _route(r, A, W, M, out, below):
    if 'tab' in r:
        tab = r['tab'].get('%dx%d' % (int(W.shape[0]), int(W.shape[1])))
        return _run_tile(A, W, _tab_ge(tab, M) if below else _tab_le(tab, M), out)
    return _run_tile(A, W, r.get('c'), out)


def _g7_mm(A, W, cfg, out=None):
    c = _g7_cfg(cfg)
    M, N = (int(A.shape[0]), int(W.shape[0]))
    if M == 0 or N == 0:
        return A.new_empty((M, N)) if out is None else out
    r = c.get('s')
    if r and M <= r['max']:
        return _route(r, A, W, M, out, True)
    r = c.get('l')
    if r and M >= r['min']:
        return _route(r, A, W, M, out, False)
    r = c.get('p')
    if r:
        if 'tab' in r:
            q = _tab_ge(r['tab'].get('%dx%d' % (N, int(W.shape[1]))), M)
            if isinstance(q, (list, tuple)) and M < q[0]:
                return _mm_pad(A, W, q[0], q[1], out)
        elif 0 < M < r['P'] or (r['s'] > 1 and M < 1024):
            return _mm_pad(A, W, r['P'], r['s'], out)
    r = c.get('d')
    if r and M <= r['max']:
        return _route(r, A, W, M, out, True)
    r = c.get('r')
    if r and M >= r['min']:
        return _route(r, A, W, M, out, False)
    r = c.get('b')
    if r:
        return _blas_mm(A, W, r[0], int(r[1]), out)
    return _plain_mm(A, W, out)


def _act(G_, U_, O_, n, N, block, warps, rnd):
    if n * N == 0:
        return O_
    _g7_silu_mul_kernel[_cdiv(n * N, block),](G_, U_, O_, n * N, N, G_.stride(0), U_.stride(0), O_.stride(0), ROUND=bool(rnd), BLOCK=block, num_warps=warps)
    return O_


_LT_R32F, _LT_R16BF, _LT_COMPUTE_32F, _LT_OP_N, _LT_OP_T = (0, 14, 68, 0, 1)


_LT_DESC_TRANSA, _LT_DESC_TRANSB, _LT_PREF_MAX_WS = (3, 4, 1)


class _LtAlgo(_ct.Structure):
    _fields_ = [('data', _ct.c_uint64 * 8)]


class _LtHeur(_ct.Structure):
    _fields_ = [('algo', _LtAlgo), ('workspaceSize', _ct.c_size_t), ('state', _ct.c_int), ('wavesCount', _ct.c_float), ('reserved', _ct.c_int * 4)]


class _Lt(object):
    lib = None
    handle = None
    err = None
    lists = {}

    @classmethod
    def _paths(cls):
        out = []
        try:
            with open('/proc/self/maps') as f:
                out += sorted({ln.split()[-1] for ln in f if 'libcublasLt.so' in ln})
        except Exception:
            pass
        d = _os.path.join(_os.path.dirname(torch.__file__), 'lib')
        try:
            out += [_os.path.join(d, x) for x in sorted(_os.listdir(d)) if x.lower().startswith(('cublaslt64_', 'libcublaslt.so'))]
        except Exception:
            pass
        return out + ['libcublasLt.so.13', 'libcublasLt.so.12']

    @classmethod
    def open(cls):
        if cls.handle is not None:
            return True
        if cls.err is not None:
            return False
        for p in cls._paths():
            try:
                lib = _ct.CDLL(p)
                h = _ct.c_void_p()
                v, pv, i = (_ct.c_void_p, _ct.POINTER(_ct.c_void_p), _ct.c_int)
                lib.cublasLtCreate.argtypes = [pv]
                lib.cublasLtMatmulDescCreate.argtypes = [pv, i, i]
                lib.cublasLtMatmulDescSetAttribute.argtypes = [v, i, v, _ct.c_size_t]
                lib.cublasLtMatrixLayoutCreate.argtypes = [pv, i, _ct.c_uint64, _ct.c_uint64, _ct.c_int64]
                lib.cublasLtMatmulPreferenceCreate.argtypes = [pv]
                lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [v, i, v, _ct.c_size_t]
                lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [v] * 7 + [i, _ct.POINTER(_LtHeur), _ct.POINTER(i)]
                lib.cublasLtMatmul.argtypes = [v] * 14 + [_ct.c_size_t, v]
                if lib.cublasLtCreate(_ct.byref(h)) == 0:
                    cls.lib, cls.handle = (lib, h)
                    return True
            except Exception:
                continue
        cls.err = 'cannot open cublasLt'
        return False

    @classmethod
    def algos(cls, M, N, K, lda, ldw):
        key = (M, N, K, lda, ldw)
        if key in cls.lists:
            return cls.lists[key]
        cls.lists[key] = None
        if not cls.open():
            return None
        L, v = (cls.lib, _ct.c_void_p)
        d, la, lb, lc, pref = (v(), v(), v(), v(), v())
        op_t, op_n, ws = (_ct.c_int(_LT_OP_T), _ct.c_int(_LT_OP_N), _ct.c_size_t(0))
        rc = [L.cublasLtMatmulDescCreate(_ct.byref(d), _LT_COMPUTE_32F, _LT_R32F), L.cublasLtMatrixLayoutCreate(_ct.byref(la), _LT_R16BF, K, N, ldw), L.cublasLtMatrixLayoutCreate(_ct.byref(lb), _LT_R16BF, K, M, lda), L.cublasLtMatrixLayoutCreate(_ct.byref(lc), _LT_R16BF, N, M, N), L.cublasLtMatmulPreferenceCreate(_ct.byref(pref))]
        if any(rc):
            return None
        rc = [L.cublasLtMatmulDescSetAttribute(d, _LT_DESC_TRANSA, _ct.byref(op_t), _ct.sizeof(op_t)), L.cublasLtMatmulDescSetAttribute(d, _LT_DESC_TRANSB, _ct.byref(op_n), _ct.sizeof(op_n)), L.cublasLtMatmulPreferenceSetAttribute(pref, _LT_PREF_MAX_WS, _ct.byref(ws), _ct.sizeof(ws))]
        if any(rc):
            return None
        res, n = ((_LtHeur * 16)(), _ct.c_int(0))
        if L.cublasLtMatmulAlgoGetHeuristic(cls.handle, d, la, lb, lc, lc, pref, 16, res, _ct.byref(n)) != 0 or n.value < 1:
            return None
        cls.lists[key] = (d, la, lb, lc, res, int(n.value))
        return cls.lists[key]


def _lt_mm(A, W, rank):
    M, K, N = (int(A.shape[0]), int(A.shape[1]), int(W.shape[0]))
    if M == 0 or N == 0:
        return A.new_empty((M, N))
    if rank is None or rank < 0 or A.stride(1) != 1 or (W.stride(1) != 1) or (A.dtype != torch.bfloat16) or (W.dtype != torch.bfloat16) or A.data_ptr() % 16 or W.data_ptr() % 16:
        return torch.mm(A, W.t())
    lda = max(int(A.stride(0)), K)
    h = _Lt.algos(M, N, K, lda, int(W.stride(0)))
    if h is None:
        return torch.mm(A, W.t())
    d, la, lb, lc, res, n = h
    out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    if out.data_ptr() % 16:
        return torch.mm(A, W.t())
    r = res[0 if n <= rank else rank]
    if r.state != 0:
        return torch.mm(A, W.t())
    one, zero = (_ct.c_float(1.0), _ct.c_float(0.0))
    v = _ct.c_void_p
    rc = _Lt.lib.cublasLtMatmul(_Lt.handle, d, _ct.cast(_ct.byref(one), v), v(W.data_ptr()), la, v(A.data_ptr()), lb, _ct.cast(_ct.byref(zero), v), v(out.data_ptr()), lc, v(out.data_ptr()), lc, _ct.cast(_ct.byref(r.algo), v), v(None), 0, v(ACC.current_stream().cuda_stream))
    return out if rc == 0 else torch.mm(A, W.t())


def _g7_gua2_plain(x, W, N):
    T = int(x.shape[0])
    g = torch.mm(x, W.t())
    out = torch.empty((T, N), dtype=x.dtype, device=x.device)
    return _act(g[:, :N], g[:, N:], out, T, N, 1024, 4, True)


def _g7_gua2_tile(x, W, N, c):
    T, K = (int(x.shape[0]), int(x.shape[1]))
    out = torch.empty((T, N), dtype=x.dtype, device=x.device)
    bm, bn, bk, w, st = c
    _g7_gateup_act_kernel[_cdiv(T, bm) * _cdiv(N, bn),](x, W, out, T, N, K, x.stride(0), x.stride(1), W.stride(0), W.stride(1), out.stride(0), out.stride(1), BM=bm, BN=bn, BK=bk, GROUP_M=8, num_warps=w, num_stages=st)
    return out


def _g7_gua2(x, W, N, cfg):
    T = int(x.shape[0])
    if T == 0:
        return x.new_empty((0, N))
    a = _g7_cfg(cfg)
    c = _tab_le(a['tab'], T) if 'tab' in a else a['c'] if T >= a['min'] else None
    if not isinstance(c, (list, tuple)):
        return _g7_gua2_plain(x, W, N)
    return _g7_gua2_tile(x, W, N, c)


if not _g7_has('mm'):

    @torch.library.custom_op('g7::mm', mutates_args=())
    def _g7_mm_op(A: torch.Tensor, W: torch.Tensor, cfg: str) -> torch.Tensor:
        return _g7_mm(A, W, cfg)

    @_g7_mm_op.register_fake
    def _g7_mm_op_fake(A, W, cfg):
        return A.new_empty((A.shape[0], W.shape[0]))


if not _g7_has('mm_long_run'):

    @torch.library.custom_op('g7::mm_long_run', mutates_args=())
    def _g7_mm_long_run(A: torch.Tensor, W: torch.Tensor, cfg: str) -> torch.Tensor:
        return _g7_mm(A, W, cfg)

    @_g7_mm_long_run.register_fake
    def _g7_mm_long_run_fake(A, W, cfg):
        return A.new_empty((A.shape[0], W.shape[0]))


if not _g7_has('mm_resident'):

    @torch.library.custom_op('g7::mm_resident', mutates_args=())
    def _g7_mm_resident(A: torch.Tensor, W: torch.Tensor, cfg: str) -> torch.Tensor:
        return _g7_mm(A, W, cfg)

    @_g7_mm_resident.register_fake
    def _g7_mm_resident_fake(A, W, cfg):
        return A.new_empty((A.shape[0], W.shape[0]))


if not _g7_has('mm_lt'):

    @torch.library.custom_op('g7::mm_lt', mutates_args=())
    def _g7_mm_lt(A: torch.Tensor, W: torch.Tensor, small_rank: int, large_rank: int, split: int, table: str) -> torch.Tensor:
        M = int(A.shape[0])
        if table:
            m, c = min(_g7_cfg(table)['tab'], key=lambda x: (abs(x[0] - M), -x[0]))
            return _lt_mm(A, W, c if isinstance(c, int) else None)
        return _lt_mm(A, W, small_rank if M < split else large_rank)

    @_g7_mm_lt.register_fake
    def _g7_mm_lt_fake(A, W, small_rank, large_rank, split, table):
        return A.new_empty((A.shape[0], W.shape[0]))


if not _g7_has('down_act_gemm'):

    @torch.library.custom_op('g7::down_act_gemm', mutates_args=())
    def _g7_down_act_gemm(gu: torch.Tensor, W: torch.Tensor, N: int, cfg: str) -> torch.Tensor:
        T, nd = (int(gu.shape[0]), int(W.shape[0]))
        if T == 0:
            return gu.new_empty((0, nd))
        a = _g7_cfg(cfg)['a']
        if T < a['min'] or not a['ok']:
            h = torch.empty((T, N), dtype=gu.dtype, device=gu.device)
            _act(gu[:, :N], gu[:, N:], h, T, N, 1024, 2, False)
            return _g7_mm(h, W, cfg)
        out = torch.empty((T, nd), dtype=gu.dtype, device=gu.device)
        bm, bn, bk, w, st = a['c']
        _g7_down_act_kernel[_cdiv(T, bm) * _cdiv(nd, bn),](gu, W, out, T, nd, N, gu.stride(0), gu.stride(1), W.stride(0), W.stride(1), out.stride(0), out.stride(1), BM=bm, BN=bn, BK=bk, GROUP_M=8, num_warps=w, num_stages=st)
        return out

    @_g7_down_act_gemm.register_fake
    def _g7_down_act_gemm_fake(gu, W, N, cfg):
        return gu.new_empty((gu.shape[0], W.shape[0]))


if not _g7_has('mlp_chunked'):

    @torch.library.custom_op('g7::mlp_chunked', mutates_args=())
    def _g7_mlp_chunked(x: torch.Tensor, Wg: torch.Tensor, Wd: torch.Tensor, N: int, R: int, place: str, block: int, warps: int, cfg: str) -> torch.Tensor:
        T = int(x.shape[0])
        out = torch.empty((T, int(Wd.shape[0])), dtype=x.dtype, device=x.device)
        if T == 0:
            return out
        r = min(R, T)
        g = torch.empty((r, 2 * N), dtype=x.dtype, device=x.device)
        hb = torch.empty((r, N), dtype=x.dtype, device=x.device) if place == 'separate' else None
        for s in range(0, T, R):
            e = min(T, s + R)
            n = e - s
            gn = g[:n]
            _g7_mm(x[s:e], Wg, cfg, out=gn)
            h = hb[:n] if hb is not None else gn[:, :N]
            _act(gn[:, :N], gn[:, N:], h, n, N, block, warps, False)
            _g7_mm(h, Wd, cfg, out=out[s:e])
        return out

    @_g7_mlp_chunked.register_fake
    def _g7_mlp_chunked_fake(x, Wg, Wd, N, R, place, block, warps, cfg):
        return x.new_empty((x.shape[0], Wd.shape[0]))


if not _g7_has('gateup_act_gemm2'):

    @torch.library.custom_op('g7::gateup_act_gemm2', mutates_args=())
    def _g7_gateup_act_gemm2(x: torch.Tensor, W: torch.Tensor, N: int, cfg: str) -> torch.Tensor:
        return _g7_gua2(x, W, N, cfg)

    @_g7_gateup_act_gemm2.register_fake
    def _g7_gateup_act_gemm2_fake(x, W, N, cfg):
        return x.new_empty((x.shape[0], N))


if not _g7_has('silu_mul_front_'):

    @torch.library.custom_op('g7::silu_mul_front_', mutates_args=('m',))
    def _g7_silu_mul_front(m: torch.Tensor, N: int, block: int, warps: int) -> None:
        T = int(m.shape[0])
        if T:
            _act(m[:, :N], m[:, N:], m[:, :N], T, N, block, warps, True)

    @_g7_silu_mul_front.register_fake
    def _g7_silu_mul_front_fake(m, N, block, warps):
        return None


if not _g7_has('mlp_feat'):

    @torch.library.custom_op('g7::mlp_feat', mutates_args=())
    def _g7_mlp_feat(x: torch.Tensor, Wg: torch.Tensor, Wd: torch.Tensor, N: int, s: int, min_rows: int, block: int, warps: int) -> torch.Tensor:
        T = int(x.shape[0])
        nd = int(Wd.shape[0])
        if T == 0:
            return x.new_empty((0, nd))
        if T < min_rows:
            g = torch.mm(x, Wg.t())
            h = torch.empty((T, N), dtype=x.dtype, device=x.device)
            _act(g[:, :N], g[:, N:], h, T, N, block, warps, True)
            return torch.mm(h, Wd.t())
        F = _cdiv(_cdiv(N, s), 256) * 256
        g = torch.empty((T, F), dtype=x.dtype, device=x.device)
        u = torch.empty((T, F), dtype=x.dtype, device=x.device)
        acc = torch.empty((T, nd), dtype=x.dtype, device=x.device)
        for j in range(s):
            a, b = (j * F, min(N, j * F + F))
            if a >= b:
                break
            f = b - a
            g2, u2 = (g.view(-1)[:T * f].view(T, f), u.view(-1)[:T * f].view(T, f))
            torch.mm(x, Wg[a:b].t(), out=g2)
            torch.mm(x, Wg[N + a:N + b].t(), out=u2)
            _act(g2, u2, g2, T, f, block, warps, True)
            if j == 0:
                torch.mm(g2, Wd[:, a:b].t(), out=acc)
            else:
                torch.addmm(acc, g2, Wd[:, a:b].t(), out=acc)
        return acc

    @_g7_mlp_feat.register_fake
    def _g7_mlp_feat_fake(x, Wg, Wd, N, s, min_rows, block, warps):
        return x.new_empty((x.shape[0], Wd.shape[0]))


if not _g7_has('rope_pack'):

    @torch.library.custom_op('g7::rope_pack', mutates_args=())
    def _g7_rope_pack(qkv: torch.Tensor, pos: torch.Tensor, cache: torch.Tensor, o_list: list[int], H_list: list[int], D: int, kinds: list[int], block: int, warps: int) -> list[torch.Tensor]:
        T = int(qkv.shape[0])
        outs = [torch.empty((T, h, D), dtype=qkv.dtype, device=qkv.device) for h in H_list]
        half = D // 2
        n = T * sum(H_list) * half
        if n == 0:
            return outs
        o, H, k = (list(o_list), list(H_list), list(kinds))
        t3 = outs + [outs[0]] * (3 - len(outs))
        while len(o) < 3:
            o.append(0)
            H.append(0)
            k.append(0)
        _g7_rope_pack_kernel[_cdiv(n, block),](qkv, pos, cache, t3[0], t3[1], t3[2], n, half, D, cache.shape[0], qkv.stride(0), qkv.stride(1), pos.stride(0), cache.stride(0), cache.stride(1), o[0], o[1], o[2], H[0], H[1], H[2], R1=k[0], R2=k[1], R3=k[2], BLOCK=block, num_warps=warps)
        return outs

    @_g7_rope_pack.register_fake
    def _g7_rope_pack_fake(qkv, pos, cache, o_list, H_list, D, kinds, block, warps):
        return [qkv.new_empty((qkv.shape[0], h, D)) for h in H_list]


if not _g7_has('rope_row_shared'):

    @torch.library.custom_op('g7::rope_row_shared', mutates_args=())
    def _g7_rope_row_shared(qkv: torch.Tensor, pos: torch.Tensor, cache: torch.Tensor, o1: int, H1: int, o2: int, H2: int, D: int) -> list[torch.Tensor]:
        T = int(qkv.shape[0])
        outs = [torch.empty((T, h, D), dtype=qkv.dtype, device=qkv.device) for h in (H1, H2)]
        if T == 0:
            return outs
        _g7_rope_row_kernel[T * _cdiv(H1 + H2, 8),](qkv, pos, cache, outs[0], outs[1], o1, o2, H1, H2, D, cache.shape[0], qkv.stride(0), qkv.stride(1), pos.stride(0), cache.stride(0), cache.stride(1), HALF=D // 2, HB=8, num_warps=4)
        return outs

    @_g7_rope_row_shared.register_fake
    def _g7_rope_row_shared_fake(qkv, pos, cache, o1, H1, o2, H2, D):
        return [qkv.new_empty((qkv.shape[0], h, D)) for h in (H1, H2)]


if not _g7_has('qkv_rope_gemm'):

    @torch.library.custom_op('g7::qkv_rope_gemm', mutates_args=())
    def _g7_qkv_rope_gemm(x: torch.Tensor, W: torch.Tensor, pos: torch.Tensor, cache: torch.Tensor, h_list: list[int], H_list: list[int], D: int) -> list[torch.Tensor]:
        T, K, N = (int(x.shape[0]), int(x.shape[1]), int(W.shape[0]))
        outs = [torch.empty((T, h, D), dtype=x.dtype, device=x.device) for h in H_list]
        if T == 0:
            return outs
        _g7_qkv_rope_kernel[_cdiv(T, 64) * _cdiv(N, D),](x, W, pos, cache, outs[0], outs[1], outs[2], T, N, K, cache.shape[0], x.stride(0), x.stride(1), W.stride(0), W.stride(1), pos.stride(0), cache.stride(0), cache.stride(1), h_list[0], h_list[1], h_list[2], H_list[0], H_list[1], H_list[2], BM=64, D=D, HALF=D // 2, BK=32, GROUP_M=8, num_warps=4, num_stages=3)
        return outs

    @_g7_qkv_rope_gemm.register_fake
    def _g7_qkv_rope_gemm_fake(x, W, pos, cache, h_list, H_list, D):
        return [x.new_empty((x.shape[0], h, D)) for h in H_list]


