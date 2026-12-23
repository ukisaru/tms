"""Case 2 (admit to finish + tuned decode): why it beat the best compiled code. Every number of Case 2 of the report, from the per-run CSVs.

    python analysis/why.py                      # our runs
    python analysis/why.py my_runs.csv          # your runs, from analysis/collect.py

1. Results per GPU: median of 9 timings (3 runs x 3), against stock and against the best compiled code.
2. Same schedule: runs with exactly the same scheduler steps, prompt tokens and decode-only steps differ only in their kernels.
3. Stock kernels on another schedule: on each GPU, the runs with stock kernels (stock in its rounds with different KV cache sizes)
   fit  time = a x prompt tokens computed + b x decode-only steps  (per run; all counters cover the whole run).
   The fit gives what stock kernels would take on the schedule of any other run; the rest is the kernels' effect.
"""
import csv
import os
import statistics as st

import numpy as np

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
R = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, 'results', 'four_gpus_runs.csv'), encoding='utf-8')))   # or your own CSV from collect.py
if len(sys.argv) == 1:      # our runs: add the A10G runs of December 16-17
    A10 = list(csv.DictReader(open(os.path.join(H, 'results', 'a10g_runs.csv'), encoding='utf-8')))
    for r in A10:
        r['gpu'] = 'A10G (Dec 16-17)'
    R += A10
GPUS = [g for g in ['A10G (Dec 16-17)', 'A10G', 'L4', 'L40S', 'RTX PRO 4500'] if any(r['gpu'] == g for r in R)]
GPUS += sorted({r['gpu'] for r in R} - set(GPUS))


def times(rows):
    return [float(r['time_s_%d' % i]) for r in rows for i in (1, 2, 3)]


def num(r, k):
    return int(r[k]) if r.get(k) not in (None, '') else None


print('## 1. Results')
for g in GPUS:
    rows = [r for r in R if r['gpu'] == g]
    by = {}
    for r in rows:
        by.setdefault(r['configuration'], []).append(r)
    s = st.median(times(by['stock']))
    b = st.median(times(by['best_code_found_by_TMS'])) if 'best_code_found_by_TMS' in by else None
    print('\n### %s' % g)
    print('| configuration | median s | vs stock | vs best code | all 9 shorter than best code | steps per run | preemptions | max running | first tokens equal to stock |')
    print('|---|---|---|---|---|---|---|---|---|')
    for c, rr in by.items():
        t = times(rr)
        m = st.median(t)
        vb = '%+.2f%%' % (100 * (m / b - 1)) if b and c != 'best_code_found_by_TMS' else ''
        sh = ('yes' if max(t) < min(times(by['best_code_found_by_TMS'])) else 'no') if vb else ''
        print('| %s | %.3f | %+.2f%% | %s | %s | %s | %s | %s | %s |' % (c, m, 100 * (m / s - 1), vb, sh, [num(r, 'scheduler_steps') for r in rr],
              [num(r, 'preemptions') for r in rr], [num(r, 'max_running') for r in rr], [r['first_tokens_equal_to_stock'] for r in rr]))

print('\n## 2. Same schedule, different kernels')
for g in GPUS:
    rows = [r for r in R if r['gpu'] == g and r.get('scheduler_steps')]
    key = lambda r: (r['scheduler_steps'], r.get('prefill_tokens'), r.get('decode_only_steps'), r['preemptions'])
    groups = {}
    for r in rows:
        groups.setdefault(key(r), {}).setdefault(r['configuration'], []).append(r)
    for k, cfg in groups.items():
        if len(cfg) > 1:
            base = 'stock' if 'stock' in cfg else sorted(cfg)[0]
            m0 = st.median(times(cfg[base]))
            print('%s, steps %s, preemptions %s: ' % (g, k[0], k[3]) + ', '.join('%s %.3f s (%+.2f%% vs %s)' % (c, st.median(times(v)), 100 * (st.median(times(v)) / m0 - 1), base)
                                                                          for c, v in sorted(cfg.items())))

print('\n## 3. Stock kernels on another schedule')
for g in [x for x in GPUS if x != 'A10G (Dec 16-17)']:
    rows = [r for r in R if r['gpu'] == g and r.get('prefill_tokens')]
    stock = [r for r in rows if r['configuration'] in ('stock', 'stock_on_the_TMS_runner')]
    if len({(r['prefill_tokens'], r['decode_only_steps']) for r in stock}) < 2:
        print('\n### %s: needs stock runs with at least two different schedules (the first, cold run usually differs)' % g)
        continue
    X = np.array([[float(r['prefill_tokens']), float(r['decode_only_steps'])] for r in stock])
    y = np.array([st.median(times([r])) for r in stock])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    print('\n### %s: %.1f us per prompt token, %.2f ms per decode-only step (per run of 4 generations); residuals of the stock runs %s s'
          % (g, c[0] * 1e6, c[1] * 1e3, np.round(y - X @ c, 3).tolist()))
    for cfg in ('best_code_found_by_TMS', 'admit_to_finish_tuned_decode', 'decode_size_autotune', 'attention_by_step', 'lm_head_triton'):
        rr = [r for r in rows if r['configuration'] == cfg]
        if not rr:
            print('%s: no scheduler record' % cfg)
            continue
        eff = []
        for r in rr:
            p = float(r['prefill_tokens']) * c[0] + float(r['decode_only_steps']) * c[1]
            eff.append(100 * (st.median(times([r])) / p - 1))
        print('%s: kernels vs stock kernels on the same schedule %s %%' % (cfg, ['%+.2f' % e for e in eff]))
