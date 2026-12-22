# -*- coding: utf-8 -*-
"""Recomputes the predicted throughput gain of every measured run and splits predicted vs measured.

    python predict.py [predicted_vs_measured.csv] [W.json]

Prediction (same formula on every GPU):
    s = stock_fragment_sum_us / fragment_sum_us          speed per step, from the timed compiled fragments
    n = floor(kv_cache_gib_predicted * 8192 / 2112)      requests that fit in the KV cache without preemption
    P = s * Wmono(n) - 1                                 Wmono(n) = max W(m) for m <= n (W.json); 1.0 if only 12 fit with preemption
Measured: G = stock median time / median time - 1.
Split of G - P:
    concurrency = (Wmono(n_run) - Wmono(n)) * s,  n_run = floor(measured KV cache tokens / 2112)
    rest        = speed per step (runs without preemption) or preemption (runs with preemption)"""
import csv
import json
import os
import sys

H = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, 'predicted_vs_measured.csv'))))
W = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(H, 'W.json')))['W']


def wmono(g, n, tokens):
    t = {int(k): v for k, v in W[g].items()}
    ok = [v for k, v in t.items() if k <= n]
    if ok:
        return max(ok)
    return 1.0 if tokens >= 12 * 2048 else None


print('%-14s %-12s %8s %8s %8s %6s %6s %9s %9s %6s' % ('gpu', 'run', 'P %', 'G %', 'G-P', 'n', 'n_run', 'concur.', 'rest', 'preem'))
for r in rows:
    g = r['gpu']
    s = float(r['stock_fragment_sum_us']) / float(r['fragment_sum_us'])
    kv = float(r['kv_cache_gib_predicted'])
    n = int(kv * 8192 // 2112)
    wp = wmono(g, n, kv * 8192)
    P = (s * wp - 1) * 100
    G = float(r['gain_measured_percent'])
    kt = int(r['kv_cache_tokens'])
    nr = kt // 2112
    wm = wmono(g, nr, kt)
    conc = (wm - wp) * s * 100 if wm is not None else G - P
    print('%-14s %-12s %8.2f %8.2f %+8.2f %6d %6d %+9.2f %+9.2f %6s' % (g, r['run'], P, G, G - P, n, nr, conc, G - P - conc, r['preemptions_per_process']))
