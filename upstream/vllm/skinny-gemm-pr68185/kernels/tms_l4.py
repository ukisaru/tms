"""Decode GEMM of the TMS individual Y_01 on NVIDIA L4 (SM89, 58 SMs).

Source: llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4/individuals/Y_01/source/middle.py
(kernels `_a1_gemm_stream_sk`, `_a1_splitk_reduce`, launcher `_a1_mm_stream_cfg` and the four
`functools.partial(..., T=16, cfg=...)` settings). Kernels are unchanged; the launcher takes the
weight in its stored [N, K] layout instead of the generated code's `b = w.t()` view (same strides).

Structure: one program per BLOCK_N columns (and per K slice when SPLIT_K > 1), all M rows (<= 16)
in one BLOCK_M tile, weight loaded with eviction_policy="evict_first"; with SPLIT_K > 1 the slices
write fp32 partials to a workspace and a second kernel sums them.

Not included: in Y_01 these GEMMs run next to a side-stream kernel that reads the next layer's weight
into L2 (`_a3_prefetch`). This folder measures the GEMM alone.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _a1_gemm_stream_sk(a_ptr, w_ptr, c_ptr, ws_ptr, M, N, K, KS, sam, sak, swn, swk, scm, scn,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    rm = tl.arange(0, BM)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(pid_k * KS, (pid_k + 1) * KS, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * sam + rk[None, :] * sak, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rn[:, None] * swn + rk[None, :] * swk, mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0, eviction_policy="evict_first")
        acc += tl.dot(a, tl.trans(w))
    if SPLIT_K == 1:
        tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))
    else:
        tl.store(ws_ptr + pid_k * M * N + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _a1_splitk_reduce(ws_ptr, c_ptr, M, N, scm, scn, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    msk = idx < M * N
    i = idx // N
    j = idx % N
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    for t in tl.static_range(SPLIT_K):
        s += tl.load(ws_ptr + t * M * N + idx, mask=msk, other=0.0)
    tl.store(c_ptr + i * scm + j * scn, s.to(tl.bfloat16), mask=msk)


# Launch settings of Y_01 per weight (N, K): (BLOCK_N, BLOCK_K, num_warps, num_stages, SPLIT_K).
# Y_01 uses this kernel for M <= 16 (T=16); BLOCK_M is 16 for M <= 16.
SETTINGS = {
    (6144, 4096): (32, 128, 4, 4, 1),    # qkv
    (4096, 4096): (32, 128, 4, 4, 2),    # o_proj
    (28672, 4096): (64, 128, 4, 4, 1),   # gate_up
    (4096, 14336): (32, 128, 4, 4, 4),   # down
}


def tms_l4_gemm(x: torch.Tensor, w: torch.Tensor, cfg=None) -> torch.Tensor:
    """`x [M, K] @ w [N, K].T` with the Y_01 kernel; cfg defaults to SETTINGS[(N, K)]."""
    m, K = x.shape
    N = w.shape[0]
    BN, BK, W, ST, SK = cfg or SETTINGS[(N, K)]
    BM = 16 if m <= 16 else (32 if m <= 32 else 64)
    assert K % (SK * BK) == 0
    out = torch.empty((m, N), dtype=x.dtype, device=x.device)
    KS = K // SK
    grid = (triton.cdiv(N, BN), SK)
    if SK == 1:
        _a1_gemm_stream_sk[grid](x, w, out, out, m, N, K, KS, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                                 out.stride(0), out.stride(1), BM=BM, BN=BN, BK=BK, SPLIT_K=1, num_warps=W, num_stages=ST)
    else:
        ws = torch.empty((SK, m, N), dtype=torch.float32, device=x.device)
        _a1_gemm_stream_sk[grid](x, w, out, ws, m, N, K, KS, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                                 out.stride(0), out.stride(1), BM=BM, BN=BN, BK=BK, SPLIT_K=SK, num_warps=W, num_stages=ST)
        _a1_splitk_reduce[(triton.cdiv(m * N, 1024),)](ws, out, m, N, out.stride(0), out.stride(1), SPLIT_K=SK, BLOCK=1024)
    return out
