"""Decode GEMM of the TMS individual Y_10 on NVIDIA L40S (SM89, 142 SMs).

Source: llm-inference/common/runtime/g6e_l40s_ops_1.py (operator `g6e::mm_small_m`, called by
llm-inference/llama-3.1-8b-instruct__torch-2.13/g6e_l40s/individuals/Y_10/source/middle.py as
`mm_small_m(a, w.T, 64, 'gemv', -1, 'middle')`). Kernels `_g6e_gemv_kernel`, `_g6e_splitk_reduce`
and the launcher `_gemv_run` are unchanged. In the individual the setting is chosen per weight shape
the first time the shape is used, by timing every candidate of GRID against torch.mm (`tune` below,
same procedure). SETTINGS holds the choices of our L40S run of 2026-12-24 so the kernels can be run
without tuning; a second tuning run may pick a neighbouring setting (we saw SPLIT_K 8 instead of 4
for gate_up in an earlier tuning).

Structure: one program per (BLOCK_N columns, K slice, 16 rows); BLOCK_K up to 512; the activation
tile is loaded with evict_last, the weight optionally with evict_first; with SPLIT_K > 1 the K slices
are combined either through an fp32 workspace and a second kernel ("workspace") or by fp32
atomic_add into a zeroed buffer followed by a cast kernel ("atomic_fp32").
"""
import itertools
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def _g6e_gemv_kernel(a_ptr, b_ptr, c_ptr, ws_ptr, M, N, K, KC, sam, sak, sbk, sbn, scm, scn,
                     BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr, STAGES: tl.constexpr,
                     WEVICT: tl.constexpr, ATOMIC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    rm = pid_m * 16 + tl.arange(0, 16)
    rn = pid_n * BN + tl.arange(0, BN)
    k0 = pid_k * KC
    k1 = tl.minimum(k0 + KC, K)
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for kk in tl.range(k0, k1, BK, num_stages=STAGES):
        rk = kk + tl.arange(0, BK)
        km = rk < k1
        a = tl.load(a_ptr + rm[:, None] * sam + rk[None, :] * sak, mask=(rm[:, None] < M) & km[None, :], other=0.0, eviction_policy='evict_last')
        if WEVICT:
            b = tl.load(b_ptr + rk[:, None] * sbk + rn[None, :] * sbn, mask=km[:, None] & (rn[None, :] < N), other=0.0, eviction_policy='evict_first')
        else:
            b = tl.load(b_ptr + rk[:, None] * sbk + rn[None, :] * sbn, mask=km[:, None] & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    cm = (rm[:, None] < M) & (rn[None, :] < N)
    if SPLIT_K == 1:
        tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(c_ptr.dtype.element_ty), mask=cm)
    elif ATOMIC:
        tl.atomic_add(ws_ptr + rm[:, None] * N + rn[None, :], acc, mask=cm)
    else:
        tl.store(ws_ptr + pid_k * M * N + rm[:, None] * N + rn[None, :], acc, mask=cm)


@triton.jit
def _g6e_splitk_reduce(ws_ptr, c_ptr, M, N, scm, scn, SPLIT_K: tl.constexpr, ATOMIC: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < M * N
    mi = idx // N
    ni = idx % N
    if ATOMIC:
        s = tl.load(ws_ptr + idx, mask=mask, other=0.0)
    else:
        s = tl.zeros([BLOCK], dtype=tl.float32)
        for i in tl.static_range(SPLIT_K):
            s += tl.load(ws_ptr + i * M * N + idx, mask=mask, other=0.0)
    tl.store(c_ptr + mi * scm + ni * scn, s.to(c_ptr.dtype.element_ty), mask=mask)


def gemv_run(a: torch.Tensor, b: torch.Tensor, c) -> torch.Tensor:
    """`a [M, K] @ b [K, N]`; c = (BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages, weight_evict, splitk_reduce)."""
    BN, BK, SK, W, ST, EV, RED = c
    M, K = a.shape
    N = b.shape[1]
    out = torch.empty((M, N), dtype=a.dtype, device=a.device)
    KC = ((K + SK - 1) // SK + BK - 1) // BK * BK
    atomic = RED == 'atomic_fp32'
    if SK == 1:
        ws = out
    elif atomic:
        ws = torch.zeros((M, N), dtype=torch.float32, device=a.device)
    else:
        ws = torch.empty((SK, M, N), dtype=torch.float32, device=a.device)
    grid = ((N + BN - 1) // BN, SK, (M + 15) // 16)
    _g6e_gemv_kernel[grid](a, b, out, ws, M, N, K, KC, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                           out.stride(0), out.stride(1), BN=BN, BK=BK, SPLIT_K=SK, STAGES=ST,
                           WEVICT=EV == 'evict_first', ATOMIC=atomic, num_warps=W, num_stages=ST)
    if SK > 1:
        _g6e_splitk_reduce[(M * N + 1023) // 1024,](ws, out, M, N, out.stride(0), out.stride(1), SPLIT_K=SK, ATOMIC=atomic, BLOCK=1024, num_warps=4)
    return out


# Settings chosen by `tune` on our L40S (2026-12-24, SM clock 1,200 MHz), per weight (N, K).
SETTINGS = {
    (6144, 4096): (16, 512, 1, 4, 2, 'none', 'workspace'),           # qkv
    (4096, 4096): (16, 512, 1, 4, 2, 'none', 'workspace'),           # o_proj
    (28672, 4096): (16, 512, 4, 4, 1, 'evict_first', 'atomic_fp32'), # gate_up
    (4096, 14336): (32, 512, 1, 8, 1, 'evict_first', 'workspace'),   # down
}


def tms_l40s_gemm(x: torch.Tensor, w: torch.Tensor, cfg=None) -> torch.Tensor:
    """`x [M, K] @ w [N, K].T` with the Y_10 kernel; cfg defaults to SETTINGS[(N, K)]."""
    N, K = w.shape
    return gemv_run(x, w.t(), cfg or SETTINGS[(N, K)])


# ---- per-shape choice as in the individual (first use of a weight shape) ----
GRID = {'block_n': [16, 32, 64, 128, 256], 'block_k': [64, 128, 256, 512], 'split_k': [1, 2, 4, 8, 16],
        'num_warps': [1, 2, 4, 8], 'num_stages': [1, 2, 3, 4, 5], 'weight_evict': ['none', 'evict_first'],
        'splitk_reduce': ['workspace', 'atomic_fp32']}


def _fits(c, smem):
    BN, BK, SK, W, ST, EV, RED = c
    if smem is not None and ST * (16 * BK + BK * BN) * 2 > smem:
        return False
    return BN * BK / (32.0 * W) <= 64


def tune(N: int, K: int, dtype=torch.bfloat16, device="cuda", flush_mb: int = 192):
    """Time every candidate on a 16-row input (median of 20, L2 flushed by writing flush_mb before each
    call) against torch.mm and return the fastest setting, or 'stock' if torch.mm is fastest."""
    dev = torch.device(device)
    w = torch.randn((N, K), dtype=dtype, device=dev)
    b = w.t()
    a = torch.randn((16, K), dtype=dtype, device=dev)
    flush = torch.empty((flush_mb << 20) // 2, dtype=torch.bfloat16, device=dev)
    smem = torch.cuda.get_device_properties(dev).shared_memory_per_block_optin

    def bench(fn):
        fn()
        torch.cuda.synchronize(dev)
        ts = []
        for _ in range(20):
            flush.zero_()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); fn(); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1))
        return statistics.median(ts)

    best = ('stock', bench(lambda: torch.mm(a, b)))
    for c in itertools.product(*GRID.values()):
        if not _fits(c, smem) or (c[2] == 1 and c[6] != GRID['splitk_reduce'][0]):
            continue
        try:
            t = bench(lambda c=c: gemv_run(a, b, c))
        except Exception:
            continue
        if t < best[1]:
            best = (c, t)
    return best[0]
