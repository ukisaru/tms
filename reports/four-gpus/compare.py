# -*- coding: utf-8 -*-
"""Recomputes the tables of the four-GPU report from the public data of each GPU cell.

    python compare.py            prints the tables and writes summary.csv

Inputs: gpu_specs.csv (this folder), ../../results.json, and for each GPU
../../llm-inference/llama-3.1-8b-instruct__torch-2.13/<gpu>/conditions.json and end_to_end_20261222/runs.csv."""
import csv
import json
import os

H = os.path.dirname(os.path.abspath(__file__))
PUB = os.path.join(H, '..', '..')
ROW = 'llama-3.1-8b-instruct__torch-2.13'
CELLS = ['g5_a10g', 'g6_l4', 'g6e_l40s', 'g7_rtxpro4500']
TOK = 2112          # KV cache tokens per request: 2,048 input + 64 output
NREQ = 156

spec = {r['aws_instance'].split('.')[0]: r for r in csv.DictReader(open(os.path.join(H, 'gpu_specs.csv')))}
res = {c['hw']: c for c in json.load(open(os.path.join(PUB, 'results.json'), encoding='utf-8'))['cells']
       if c.get('row') == ROW and c.get('state') == 'results'}
out = []
for gd in CELLS:
    g = gd.split('_')[0]
    s = spec[g]
    cell = os.path.join(PUB, 'llm-inference', ROW, gd)
    cond = json.load(open(os.path.join(cell, 'conditions.json')))
    runs = list(csv.DictReader(open(os.path.join(cell, 'end_to_end_20261222', 'runs.csv'))))
    st = runs[0]
    best = max(runs[1:], key=lambda r: float(r['gain_percent']))
    sm, bw, clk = int(s['sm_count']), float(s['memory_bandwidth_gb_s']), float(s['sm_clock_mhz_measured'])
    ts = float(st['median_s']) / int(st['scheduler_steps_per_generation'])
    tb = float(best['median_s']) / int(best['scheduler_steps_per_generation'])
    out.append({
        'gpu': gd,
        'sm_cycles_per_byte': round(sm * clk * 1e6 / (bw * 1e9), 3),
        'bandwidth_per_sm_gb_s': round(bw / sm, 2),
        'gpu_memory_utilization': cond['end_to_end_gpu_memory_utilization'],
        'stock_compiler_memory_mib': cond['stock_gpu_memory_mib'],
        'exploration_configurations': res[gd]['configurations'],
        'exploration_fastest_percent': res[gd]['faster_pct'],
        'exploration_less_memory_at_no_time_loss_percent': res[gd]['less_memory_pct'],
        'stock_kv_tokens': int(st['kv_cache_tokens']),
        'stock_requests_that_fit': int(st['kv_cache_tokens']) // TOK,
        'stock_max_running': int(st['max_running']),
        'stock_preemptions': int(st['preemptions_per_process']),
        'stock_steps_per_generation': int(st['scheduler_steps_per_generation']),
        'stock_ms_per_step': round(ts * 1000, 2),
        'best_run': best['run'],
        'best_form': best['form'],
        'best_kv_tokens': int(best['kv_cache_tokens']),
        'best_kv_vs_stock_percent': round((int(best['kv_cache_tokens']) / int(st['kv_cache_tokens']) - 1) * 100, 1),
        'best_max_running': int(best['max_running']),
        'best_preemptions': int(best['preemptions_per_process']),
        'best_steps_per_generation': int(best['scheduler_steps_per_generation']),
        'best_ms_per_step': round(tb * 1000, 2),
        'steps_vs_stock_percent': round((int(best['scheduler_steps_per_generation']) / int(st['scheduler_steps_per_generation']) - 1) * 100, 1),
        'time_per_step_vs_stock_percent': round((tb / ts - 1) * 100, 1),
        'throughput_gain_percent': float(best['gain_percent']),
    })
with open(os.path.join(H, 'summary.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)
keys = list(out[0].keys())
for k in keys:
    print('%-48s' % k + ''.join('%16s' % o[k] for o in out))
print('\n12 requests need %d KV tokens; rounds for %d requests: 12 -> %d, 13 -> %d, 14 -> %d, 15 -> %d'
      % (12 * TOK, NREQ, -(-NREQ // 12), -(-NREQ // 13), -(-NREQ // 14), -(-NREQ // 15)))
W = json.load(open(os.path.join(H, '..', 'throughput-gain', 'W.json')))['W']
print('W(n), stock code over the steps of a measured run with n running, against stock (12 running, preempting):')
for gd in CELLS:
    print('  %-14s %s' % (gd, '  '.join('n=%s %.4f' % kv for kv in sorted(W[gd].items()))))
