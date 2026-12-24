"""Numerical check of every implementation against an FP32 reference.

For each shape and M, out = impl(x, w) in bf16 is compared with x.float() @ w.float().T:
max |out - ref| / max |ref| must be below 1e-2 (the PR benchmark's check). Inputs: x ~ N(0, 1),
w ~ N(0, 1) / 64, fixed seeds. Also checked: the PR's own table entries for the Llama shapes.

  python benchmark/check_correctness.py --plans environment/pr_plans_sm89_llama.json --csv results/correctness_l4.csv
"""
import argparse
import csv
import json

import torch

from common import SHAPES, TOLERANCE, cublas, gpu_kind, inductor_impl, pr_tuned, rel_err, tms_impl, weight_copies
from pr_skinny_gemm import pr_skinny_gemm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ms", default="8,16")
    a = ap.parse_args()
    plans = json.load(open(a.plans))["entries"]
    gpu = gpu_kind()
    rows = []

    def add(shape, M, impl, detail, err):
        rows.append({"gpu": gpu, "shape": shape, "M": M, "impl": impl, "detail": detail, "max_rel_err": err,
                     "criterion": "max|out-ref|/max|ref| < %g" % TOLERANCE, "pass": err < TOLERANCE})

    for shape, (N, K) in SHAPES.items():
        torch.manual_seed(0)
        weights = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / 64 for _ in range(weight_copies(N, K))]
        w = weights[0]
        for M in map(int, a.ms.split(",")):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            ref = x.float() @ w.float().t()
            add(shape, M, "F.linear", "cuBLAS", rel_err(cublas(x, w), ref))
            fn, choice = inductor_impl(x, w)
            add(shape, M, "inductor", choice, rel_err(fn(x, w), ref))
            cfg, _, _ = pr_tuned(x, weights)
            add(shape, M, "pr_tuned", str(cfg), rel_err(pr_skinny_gemm(x, w, cfg), ref))
            fn, desc = tms_impl(shape, N, K)
            if fn is not None:
                add(shape, M, "tms", desc, rel_err(fn(x, w), ref))
        for m, cfg in plans.get(shape, {}).items():
            x = torch.randn(int(m), K, device="cuda", dtype=torch.bfloat16)
            add(shape, int(m), "pr_table", str(tuple(cfg)), rel_err(pr_skinny_gemm(x, w, tuple(cfg)), x.float() @ w.float().t()))
        del weights
        torch.cuda.empty_cache()
    with open(a.csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("rows %d, failed %d" % (len(rows), sum(not r["pass"] for r in rows)))


if __name__ == "__main__":
    main()
