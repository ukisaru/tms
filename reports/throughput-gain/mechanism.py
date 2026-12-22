# -*- coding: utf-8 -*-
"""time to finish = number of scheduler steps x time per step, from the end-to-end runs of each GPU.

    python mechanism.py [cell folder]     default: the four GPU cells of Llama 3.1 8B, PyTorch 2.13

For stock and the best run: KV cache tokens, requests that fit (2,112 tokens each), rounds = ceil(156 / max running),
scheduler steps of one timed generation, steps that carry decode only, average time per step."""
import csv
import glob
import json
import math
import os
import sys

H = os.path.dirname(os.path.abspath(__file__))
cells = sys.argv[1:] or sorted(glob.glob(os.path.join(H, '..', '..', 'llm-inference', 'llama-3.1-8b-instruct__torch-2.13', 'g*')))
for c in cells:
    rr = list(csv.DictReader(open(os.path.join(c, 'end_to_end_20261222', 'runs.csv'))))
    print(os.path.basename(c))
    for r in (rr[0], rr[1]):
        d = json.load(open(os.path.join(c, 'end_to_end_20261222', 'runs', r['run'] + '.json')))
        steps = d['scheduler_steps_per_generation']
        seq = d['steps_running_and_tokens']
        a = steps[0]
        gen = seq[a:a + steps[1]]
        dec = sum(1 for n, t in gen if t == n)
        n = d['kv_cache_tokens'] // 2112
        t = d['median_s']
        print('  %-12s %7.3f s  KV %6d tokens  fits %2d  rounds %2d  max running %2d  preemptions %3d  steps %4d (decode only %4d)  %.2f ms/step'
              % (r['run'], t, d['kv_cache_tokens'], n, math.ceil(156 / d['max_running']), d['max_running'], d['preemptions_per_process'], steps[1], dec, t / steps[1] * 1000))
