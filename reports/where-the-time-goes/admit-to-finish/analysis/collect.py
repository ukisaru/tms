"""Turn the outputs of code/run_case.py into a CSV with the columns of results/four_gpus_runs.csv, for analysis/why.py.

    python analysis/collect.py "RTX PRO 4500" out > my_runs.csv
    python analysis/why.py my_runs.csv

Files: <out>/<configuration>_r<round>.json. first_tokens_equal_to_stock counts against the stock run of the lowest round.
Compare your stock first tokens with results/stock_first_tokens.json to check that the weights and workload match ours.
"""
import csv
import json
import os
import re
import sys

gpu, d = sys.argv[1], sys.argv[2]
runs = []
for f in os.listdir(d):
    m = re.fullmatch(r'(.+)_r(\d+)\.json', f)
    if m:
        runs.append((m.group(1), int(m.group(2)), json.load(open(os.path.join(d, f), encoding='utf-8'))))
runs.sort(key=lambda x: (x[0], x[1]))
stock = [j for c, r, j in sorted(runs, key=lambda x: x[1]) if c == 'stock']
ref = stock[0]['first_tokens'] if stock else None
cols = ['gpu', 'configuration', 'run', 'time_s_1', 'time_s_2', 'time_s_3', 'kv_cache_blocks', 'block_size', 'scheduler_steps', 'preemptions',
        'max_running', 'prefill_tokens', 'decode_only_steps', 'first_tokens_equal_to_stock', 'requests']
w = csv.DictWriter(sys.stdout, fieldnames=cols)
w.writeheader()
n = {}
for c, r, j in runs:
    n[c] = n.get(c, 0) + 1
    t = j['time_s']
    w.writerow({'gpu': gpu, 'configuration': c, 'run': n[c], 'time_s_1': '%.3f' % t[0], 'time_s_2': '%.3f' % t[1], 'time_s_3': '%.3f' % t[2],
                'kv_cache_blocks': j['kv_cache_blocks'], 'block_size': j['block_size'], 'scheduler_steps': j['scheduler_steps'],
                'preemptions': j['preemptions'], 'max_running': j['max_running'], 'prefill_tokens': j['prefill_tokens'],
                'decode_only_steps': j['decode_only_steps'],
                'first_tokens_equal_to_stock': sum(a == b for a, b in zip(j['first_tokens'], ref)) if ref else '',
                'requests': len(j['first_tokens'])})
