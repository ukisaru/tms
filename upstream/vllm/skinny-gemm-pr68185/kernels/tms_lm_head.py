"""lm_head GEMM used with the TMS individuals for M <= 16 (both GPUs).

The kernel replaces vLLM's lm_head matmul (`UnquantizedEmbeddingMethod.apply`) when the input has
at most 16 rows, the weight more than 100,000 rows, the dtype is bf16 and there is no bias; it is the
"L" change of reports/where-the-time-goes/admit-to-finish. Setting (BLOCK_N, BLOCK_K, num_warps,
num_stages) = (64, 128, 4, 5), BLOCK_M = 16.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _lm_mm(A, B, C, M, N, K, sam, sak, sbk, sbn, scm, scn, BM: tl.constexpr, BN_: tl.constexpr, BK_: tl.constexpr):
    pn = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = pn * BN_ + tl.arange(0, BN_)
    acc = tl.zeros((BM, BN_), dtype=tl.float32)
    for k in range(0, K, BK_):
        rk = k + tl.arange(0, BK_)
        a = tl.load(A + rm[:, None] * sam + rk[None, :] * sak, mask=rm[:, None] < M, other=0.)
        b = tl.load(B + rk[:, None] * sbk + rn[None, :] * sbn, mask=rn[None, :] < N, other=0.)
        acc += tl.dot(a, b)
    tl.store(C + rm[:, None] * scm + rn[None, :] * scn, acc.to(C.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


SETTING = (64, 128, 4, 5)


def tms_lm_head_gemm(x: torch.Tensor, w: torch.Tensor, cfg=SETTING) -> torch.Tensor:
    """`x [M <= 16, K] @ w [N, K].T`."""
    M, K = x.shape
    N = w.shape[0]
    assert M <= 16
    b = w.t()
    BN, BK, NW, NS = cfg
    c = torch.empty(M, N, device=x.device, dtype=x.dtype)
    _lm_mm[(triton.cdiv(N, BN),)](x, b, c, M, N, K, x.stride(0), x.stride(1), b.stride(0), b.stride(1),
                                  c.stride(0), c.stride(1), BM=16, BN_=BN, BK_=BK, num_warps=NW, num_stages=NS)
    return c
