# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Triton skinny GEMM of vLLM PR #68185, outside vLLM.

Kernel, launcher and tuning grid are copied from the PR head
(Medhavin38/vllm@ae5ef0727701ab8a63a35d80de4b03ad2e93b4ef):
  vllm/model_executor/kernels/linear/triton_skinny_gemm.py  (kernel, launcher)
  benchmarks/kernels/benchmark_triton_skinny_gemm.py       (config_grid)
Only the imports were changed (plain `triton` instead of `vllm.triton_utils`) and the
config is passed as a tuple (block_m, block_n, block_k, num_warps, num_stages).
"""
import itertools

import torch
import triton
import triton.language as tl


@triton.jit
def _skinny_gemm_kernel(
    a_ptr, w_ptr, c_ptr, M, N, K, stride_am, stride_wn, stride_cm,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            mask_k = offs_k < K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc = tl.dot(a, w, acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def pr_skinny_gemm(x: torch.Tensor, weight: torch.Tensor, config) -> torch.Tensor:
    """`x [M, K] @ weight [N, K].T`; config = (block_m, block_n, block_k, num_warps, num_stages)."""
    bm, bn, bk, nw, ns = config
    M, K = x.shape
    N = weight.shape[0]
    assert x.stride(1) == 1 and weight.stride(1) == 1
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    _skinny_gemm_kernel[grid](
        x, weight, out, M, N, K, x.stride(0), weight.stride(0), out.stride(0),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, EVEN_K=K % bk == 0, num_warps=nw, num_stages=ns,
    )
    return out


def pr_config_grid(num_tokens: int):
    """The PR's `--tune` search space (config_grid of benchmark_triton_skinny_gemm.py)."""
    props = torch.cuda.get_device_properties()
    smem = getattr(props, "shared_memory_per_block_optin", 99 * 1024)
    for bm, bn, bk, warps, stages in itertools.product(
        (16, 32, 64, 128), (16, 32, 64, 128, 256), (64, 128), (4, 8), (2, 3, 4, 5)
    ):
        if bm > max(16, num_tokens) or stages * (bm + bn) * bk * 2 > smem:
            continue
        if (warps == 4 and bm * bn >= 128 * 128) or (warps == 8 and bm * bn < 2048):
            continue
        yield (bm, bn, bk, warps, stages)
