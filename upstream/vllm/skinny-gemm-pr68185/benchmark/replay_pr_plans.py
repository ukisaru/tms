"""Re-time every SM89 entry of PR #68185 for the Llama-3.1-8B shapes against F.linear.

Same timing as the PR's default benchmark mode (CUDA graph replay over weight copies totalling >= 512 MB,
so the weight comes from DRAM). Each entry is timed `--rounds` times for both F.linear and the PR kernel,
alternating which goes first. Writes one CSV row per entry and the raw rounds as JSON lines.

  python benchmark/replay_pr_plans.py --plans environment/pr_plans_sm89_llama.json \
      --csv results/pr_plans_l4.csv --raw results/raw/pr_plans_l4.jsonl --clock "locked 900 MHz"
"""
import argparse
import csv
import json
import statistics
import time

import torch

from common import SHAPES, TOLERANCE, cublas, gpu_kind, gpu_state, graph_time_us, other_gpu_processes, rel_err, weight_copies
from pr_skinny_gemm import pr_skinny_gemm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--clock", required=True, help="clock setting of this run, written to every row")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--replays", type=int, default=20)
    a = ap.parse_args()
    torch.manual_seed(0)
    plans = json.load(open(a.plans))
    gpu = gpu_kind()
    raw = open(a.raw, "w")
    rows = []
    for shape, entries in plans["entries"].items():
        N, K = SHAPES[shape]
        ws = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / 64 for _ in range(weight_copies(N, K))]
        for m, cfg in entries.items():
            m, cfg = int(m), tuple(cfg)
            x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
            err = rel_err(pr_skinny_gemm(x, ws[0], cfg), x.float() @ ws[0].float().t())
            t = {"F.linear": [], "PR": []}
            for r in range(a.rounds):
                order = [("F.linear", cublas), ("PR", lambda p, q, c=cfg: pr_skinny_gemm(p, q, c))]
                if r % 2:
                    order.reverse()
                for pos, (name, fn) in enumerate(order):
                    us = graph_time_us(fn, ws, x, a.replays)
                    t[name].append(us)
                    raw.write(json.dumps({"gpu": gpu, "clock": a.clock, "shape": shape, "M": m, "N": N, "K": K,
                                          "config": cfg, "round": r, "order": pos, "impl": name, "us": us,
                                          "time": time.strftime("%H:%M:%S"), "state": gpu_state()}) + "\n")
            c, p = statistics.median(t["F.linear"]), statistics.median(t["PR"])
            rows.append({"gpu": gpu, "clock": a.clock, "shape": shape, "M": m, "N": N, "K": K,
                         "pr_config(block_m,block_n,block_k,warps,stages)": " ".join(map(str, cfg)),
                         "f_linear_us": round(c, 2), "f_linear_min_us": round(min(t["F.linear"]), 2), "f_linear_max_us": round(max(t["F.linear"]), 2),
                         "pr_us": round(p, 2), "pr_min_us": round(min(t["PR"]), 2), "pr_max_us": round(max(t["PR"]), 2),
                         "speedup": round(c / p, 4), "meets_5pct_rule": c / p > 1.05, "faster_than_f_linear": c / p > 1.0,
                         "max_rel_err": err, "rel_err_ok": err < TOLERANCE, "rounds": a.rounds,
                         "other_gpu_processes": len(other_gpu_processes())})
            print(shape, m, cfg, "%.3fx" % (c / p), flush=True)
        del ws
        torch.cuda.empty_cache()
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
