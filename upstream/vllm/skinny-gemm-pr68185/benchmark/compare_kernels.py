"""Compare F.linear, Inductor max-autotune, the PR kernel and the TMS kernel on the decode GEMMs of
Llama-3.1-8B (5 shapes x M in {8, 16}) under two weight-cache conditions.

  A (dram):  the graph calls the GEMM once per weight copy, copies totalling >= 512 MB (the PR's condition)
  B (reuse): the graph calls the GEMM the same number of times on one weight (the weight may stay in L2)

PR kernel: the PR table's entry where the table has one for this (N, K, M) ("pr_table"), and in every
case the best config of the PR's own --tune grid tuned here under condition A ("pr_tuned").
Each implementation is timed `--rounds` times per condition; the order of implementations is rotated and
reversed between rounds. Every timing is written with its round, position in the order and the GPU state.

  python benchmark/compare_kernels.py --plans environment/pr_plans_sm89_llama.json \
      --csv results/kernel_comparison_l4.csv --raw results/raw/kernel_comparison_l4.jsonl --clock "locked 900 MHz"
"""
import argparse
import csv
import json
import statistics
import time

import torch

from common import (SHAPES, cublas, gpu_kind, gpu_state, graph_time_us, inductor_impl, other_gpu_processes,
                    pr_tuned, tms_impl, weight_copies)
from pr_skinny_gemm import pr_skinny_gemm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--clock", required=True)
    ap.add_argument("--ms", default="8,16")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--replays", type=int, default=20)
    a = ap.parse_args()
    torch.manual_seed(0)
    plans = json.load(open(a.plans))["entries"]
    gpu = gpu_kind()
    raw = open(a.raw, "w")
    rows = []
    for shape, (N, K) in SHAPES.items():
        copies = weight_copies(N, K)
        weights = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / 64 for _ in range(copies)]
        conds = {"A_dram": weights, "B_reuse": [weights[0]] * copies}
        for M in map(int, a.ms.split(",")):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            impls, note = {"F.linear": cublas}, {"F.linear": "cuBLAS"}
            fn, choice = inductor_impl(x, weights[0])
            impls["inductor"], note["inductor"] = fn, choice
            entry = plans.get(shape, {}).get(str(M))
            if entry:
                impls["pr_table"] = lambda p, q, c=tuple(entry): pr_skinny_gemm(p, q, c)
                note["pr_table"] = "PR table entry %s" % (tuple(entry),)
            else:
                note["pr_table"] = "no entry in the PR table for (N=%d, K=%d, M=%d)" % (N, K, M)
            cfg, _, n_cfg = pr_tuned(x, weights)
            impls["pr_tuned"] = lambda p, q, c=cfg: pr_skinny_gemm(p, q, c)
            note["pr_tuned"] = "PR kernel, best of the PR grid (%d valid configs) tuned here: %s" % (n_cfg, cfg)
            fn, desc = tms_impl(shape, N, K)
            if fn is not None:
                impls["tms"] = fn
            note["tms"] = desc
            names = list(impls)
            for cond, ws in conds.items():
                t = {k: [] for k in names}
                for r in range(a.rounds):
                    order = names[r % len(names):] + names[:r % len(names)]
                    if r % 2:
                        order = order[::-1]
                    for pos, k in enumerate(order):
                        us = graph_time_us(impls[k], ws, x, a.replays)
                        t[k].append(us)
                        raw.write(json.dumps({"gpu": gpu, "clock": a.clock, "shape": shape, "M": M, "N": N, "K": K,
                                              "condition": cond, "round": r, "order": pos, "impl": k, "us": us,
                                              "time": time.strftime("%H:%M:%S"), "state": gpu_state()}) + "\n")
                raw.flush()
                others = len(other_gpu_processes())
                base = statistics.median(t["F.linear"])
                for k in ["F.linear", "inductor", "pr_table", "pr_tuned", "tms"]:
                    row = {"gpu": gpu, "clock": a.clock, "shape": shape, "M": M, "N": N, "K": K, "condition": cond,
                           "impl": k, "note": note.get(k, "")}
                    if k in t:
                        med = statistics.median(t[k])
                        row.update({"status": "measured", "median_us": round(med, 2), "min_us": round(min(t[k]), 2),
                                    "max_us": round(max(t[k]), 2), "n": len(t[k]),
                                    "vs_f_linear_pct": round((med / base - 1) * 100, 2)})
                    else:
                        row.update({"status": "not measured", "median_us": "", "min_us": "", "max_us": "", "n": 0,
                                    "vs_f_linear_pct": ""})
                    row["other_gpu_processes"] = others
                    rows.append(row)
                print(shape, M, cond, {k: round(statistics.median(v), 1) for k, v in t.items()}, flush=True)
        del weights, conds
        torch.cuda.empty_cache()
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
