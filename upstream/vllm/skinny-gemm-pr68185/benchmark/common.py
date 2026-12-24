"""Shared pieces: shapes, the four implementations, the PR's timing, GPU state."""
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "kernels"))
from pr_skinny_gemm import pr_config_grid, pr_skinny_gemm  # noqa: E402
from tms_lm_head import tms_lm_head_gemm  # noqa: E402

# Llama-3.1-8B-Instruct, TP=1, bf16, no bias: name -> (N, K) of the weight [N, K]
SHAPES = {
    "qkv": (6144, 4096),
    "o_proj": (4096, 4096),
    "gate_up": (28672, 4096),
    "down": (4096, 14336),
    "lm_head": (128256, 4096),
}
TOLERANCE = 1e-2  # max |out - ref| / max |ref|, the PR benchmark's check


def graph_time_us(fn, weights, x, replays):
    """The PR's timing (benchmark_triton_skinny_gemm.py, graph_time_us): one CUDA graph calls fn once per
    entry of `weights`, replayed `replays` times; returns µs per call."""
    for w in weights[:2]:
        fn(x, w)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for w in weights:
            fn(x, w)
    graph.replay()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    t = start.elapsed_time(end) * 1e3 / (replays * len(weights))
    del graph
    return t


def weight_copies(N, K, rotate_mb=512):
    """Number of weight copies so that one pass reads >= rotate_mb (the PR's rule)."""
    return max(2, -(-rotate_mb * 2**20 // (N * K * 2)))


def rel_err(out, ref):
    return float((out.float() - ref).abs().max() / ref.abs().max())


_QUERY = "temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,clocks_event_reasons.active"


def gpu_state():
    """dict of temperature (C), SM and memory clock (MHz), power draw and limit (W), active clock event reasons."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=" + _QUERY, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        v = [s.strip() for s in out.split(",")]
        return {"temp_c": float(v[0]), "sm_mhz": float(v[1]), "mem_mhz": float(v[2]), "power_w": float(v[3]),
                "power_limit_w": float(v[4]), "clock_event_reasons": v[5]}
    except Exception as e:  # keep measuring; record why the state is missing
        return {"error": repr(e)}


def other_gpu_processes():
    try:
        rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.split()
        return [r for r in rows if r.strip() != str(os.getpid())]
    except Exception:
        return []


def gpu_kind():
    name = torch.cuda.get_device_name()
    if "L40S" in name:
        return "L40S"
    if "L4" in name:
        return "L4"
    return name


def tms_impl(shape_name, N, K):
    """(callable, description) of the TMS GEMM for this GPU and shape, or (None, reason)."""
    if shape_name == "lm_head":
        return tms_lm_head_gemm, "lm_head Triton GEMM (64, 128, 4, 5)"
    kind = gpu_kind()
    if kind == "L4":
        from tms_l4 import SETTINGS, tms_l4_gemm
        return tms_l4_gemm, "Y_01 streaming GEMM (BN, BK, warps, stages, split_k) = %s" % (SETTINGS[(N, K)],)
    if kind == "L40S":
        from tms_l40s import SETTINGS, tms_l40s_gemm
        return tms_l40s_gemm, "Y_10 gemv (BN, BK, split_k, warps, stages, evict, reduce) = %s" % (SETTINGS[(N, K)],)
    return None, "no TMS kernel for this GPU"


def inductor_impl(x, w):
    """F.linear compiled by Inductor with max-autotune for this exact (M, N, K); returns (fn, choice)."""
    import torch._dynamo
    import torch._inductor.utils as iu
    torch._dynamo.reset()
    fn = torch.compile(lambda a, b: F.linear(a, b), mode="max-autotune-no-cudagraphs", dynamic=False, fullgraph=True)
    _, codes = iu.run_and_get_code(fn, x, w)
    code = "\n".join(codes)
    big = None
    try:
        big = bool(iu.is_big_gpu(0))
    except Exception:
        pass
    if "extern_kernels.mm" in code or "extern_kernels.addmm" in code:
        choice = "cuBLAS (extern mm)"
    elif "triton_tem" in code:
        choice = "Triton template"
    else:
        choice = "other"
    if big is False:
        choice += "; max-autotune GEMM skipped (Inductor: not enough SMs)"
    return fn, choice


def pr_tuned(x, weights, replays=5):
    """Best config of the PR's own --tune grid for this (M, N, K), timed under the PR's condition
    (weights rotated through >= 512 MB). Returns (config, µs, number of valid configs)."""
    ref = (x.float() @ weights[0].float().t())
    best, n = None, 0
    for c in pr_config_grid(x.shape[0]):
        try:
            out = pr_skinny_gemm(x, weights[0], c)
        except Exception:
            continue
        if rel_err(out, ref) >= TOLERANCE:
            continue
        t = graph_time_us(lambda a, b, c=c: pr_skinny_gemm(a, b, c), weights, x, replays)
        n += 1
        if best is None or t < best[1]:
            best = (c, t)
    return best[0], best[1], n


def cublas(x, w):
    return F.linear(x, w)
