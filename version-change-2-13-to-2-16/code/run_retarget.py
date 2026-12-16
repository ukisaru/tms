# -*- coding: utf-8 -*-
"""Controlled comparison of stock vLLM and vLLM with the two re-targeted rewrites, one process per run.

    python run_retarget.py compare --model /path/to/Llama-3.1-8B-Instruct --out results
        runs stock and stock + rewrites alternately (--repeats times each), then writes
        results/results.csv and results/summary.md
    python run_retarget.py one --mode stock|retarget --model ... --out run.json
        a single run (used by `compare`)

Both modes use the same engine settings and the same requests, and both go through retarget_hook
(same post-grad pass slot, same form counting, Inductor caches off in both). The only difference is that the
retarget mode rewrites (retarget_hook.install(apply=True)); the stock mode only counts. Set the GPU clock before
running (README.md, section 4).
"""
import argparse
import csv
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# engine settings (README.md, section 2)
INPUT_TOKENS, OUTPUT_TOKENS, MAX_MODEL_LEN = 2048, 64, 2176
GPU_MEMORY_UTILIZATION = 0.9
WARMUP, TIMED = 1, 3

PATTERNS = {
    'kv_cache_gib': re.compile(r'Available KV cache memory: ([\d.]+) GiB'),
    'max_concurrency': re.compile(r'Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x'),
    'peak_activation_gib': re.compile(r'([\d.]+) GiB for peak activation'),
}


class _Grab(logging.Handler):
    """Reads the values that vLLM prints while it starts (same process)."""

    def __init__(self):
        super().__init__()
        self.values = {}

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:      # noqa: BLE001
            return
        for k, rx in PATTERNS.items():
            m = rx.search(msg)
            if m and k not in self.values:
                self.values[k] = float(m.group(1))


def gpu_state():
    q = 'name,driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used'
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=' + q, '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:      # noqa: BLE001
        return 'nvidia-smi failed: %s' % e


def run_one(a):
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')      # retarget_hook needs the engine in this process
    os.environ.setdefault('VLLM_DISABLE_COMPILE_CACHE', '1')          # compile every time
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
    os.environ.setdefault('TORCHINDUCTOR_FORCE_DISABLE_CACHES', '1')     # Inductor recompiles every graph in both modes
    out = {'mode': a.mode, 'ok': False, 'requests': a.requests, 'gpu_before': gpu_state()}
    t0 = time.perf_counter()
    sys.path.insert(0, HERE)
    import retarget_hook
    retarget_hook.install(apply=(a.mode == 'retarget'))
    import random
    import torch
    import triton
    import vllm
    from vllm import LLM, SamplingParams
    grab = _Grab()      # after importing vllm: vLLM sets up its loggers on import
    logging.getLogger('vllm').addHandler(grab)
    out['versions'] = {'torch': torch.__version__, 'torch_git': getattr(torch.version, 'git_version', None),
                       'cuda': torch.version.cuda, 'triton': triton.__version__, 'vllm': vllm.__version__}
    llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
              seed=0, enable_prefix_caching=False)
    out['startup_s'] = round(time.perf_counter() - t0, 1)
    out.update(grab.values)
    vocab = llm.get_tokenizer().vocab_size
    rnd = random.Random(0)      # the same requests in every run
    prompts = [{'prompt_token_ids': [rnd.randrange(100, min(30000, vocab)) for _ in range(INPUT_TOKENS)]} for _ in range(a.requests)]
    sp = SamplingParams(max_tokens=OUTPUT_TOKENS, min_tokens=OUTPUT_TOKENS, ignore_eos=True, temperature=0.0)
    for _ in range(WARMUP):
        llm.generate(prompts, sp, use_tqdm=False)
    ts = []
    for _ in range(TIMED):
        t1 = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)
        ts.append(round(time.perf_counter() - t1, 3))
    out['time_s'] = ts
    g = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False)
    out['first_tokens'] = [x.outputs[0].token_ids[0] for x in g]
    out['first_logprobs'] = [{str(t): round(float(getattr(v, 'logprob', v)), 5) for t, v in (x.outputs[0].logprobs[0] or {}).items()} for x in g]
    L = retarget_hook.LOG
    out['graphs_compiled'] = len(L)
    for k in ('rope_2_13_form', 'rope_2_16_form', 'residual_2_13_form', 'residual_2_16_form', 'rope_qk', 'residual_o_proj', 'residual_down'):
        out[k] = sum(e.get(k, 0) for e in L)
    out['retarget_log'] = L
    out['gpu_after'] = gpu_state()
    out['ok'] = out.get('kv_cache_gib') is not None and bool(out.get('time_s')) and (a.mode == 'stock' or (out['rope_qk'] > 0 and out['residual_o_proj'] > 0))
    # with `compare`, values missing here are taken from this run's log afterwards (fill_from_log)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print('RUN_DONE %s ok=%s kv=%s time=%s' % (a.mode, out['ok'], out.get('kv_cache_gib'), ts), flush=True)


def fill_from_log(json_path, log_path):
    """Takes the start-up values from the run's own log when the in-process log handler did not see them
    (vLLM versions differ in how they set up their loggers), then rewrites the run JSON."""
    x = json.load(open(json_path, encoding='utf-8'))
    text = open(log_path, encoding='utf-8', errors='replace').read()
    for k, rx in PATTERNS.items():
        if x.get(k) is None:
            m = rx.search(text)
            if m:
                x[k] = float(m.group(1))
    x['ok'] = x.get('kv_cache_gib') is not None and bool(x.get('time_s')) and (x['mode'] == 'stock' or (x.get('rope_qk', 0) > 0 and x.get('residual_o_proj', 0) > 0))
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(x, f, indent=1)
    return x


def compare(a):
    os.makedirs(a.out, exist_ok=True)
    runs = []
    for r in range(a.repeats):
        for mode in ('stock', 'retarget'):
            p = os.path.join(a.out, '%s_%d.json' % (mode, r + 1))
            with open(os.path.join(a.out, '%s_%d.log' % (mode, r + 1)), 'w') as lg:
                rc = subprocess.run([sys.executable, os.path.abspath(__file__), 'one', '--mode', mode, '--model', a.model,
                                     '--requests', str(a.requests), '--out', p], stdout=lg, stderr=subprocess.STDOUT).returncode
            if rc != 0 or not os.path.exists(p):
                sys.exit('run %s %d failed (rc=%d), see %s_%d.log' % (mode, r + 1, rc, mode, r + 1))
            runs.append(fill_from_log(p, os.path.join(a.out, '%s_%d.log' % (mode, r + 1))))
    cols = ['mode', 'ok', 'kv_cache_gib', 'max_concurrency', 'peak_activation_gib', 'startup_s', 'time_s_1', 'time_s_2', 'time_s_3',
            'graphs_compiled', 'rope_2_13_form', 'rope_2_16_form', 'residual_2_13_form', 'residual_2_16_form',
            'rope_qk', 'residual_o_proj', 'residual_down', 'gpu_before']
    with open(os.path.join(a.out, 'results.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for x in runs:
            w.writerow([x.get('mode'), x.get('ok'), x.get('kv_cache_gib'), x.get('max_concurrency'), x.get('peak_activation_gib'),
                        x.get('startup_s')] + x['time_s'] + [x.get(k, '') for k in cols[9:-1]] + [x.get('gpu_before')])
    s = [x for x in runs if x['mode'] == 'stock']
    f0 = [x for x in runs if x['mode'] == 'retarget']

    def med(rs):
        return statistics.median(t for x in rs for t in x['time_s'])
    same = [sum(p == q for p, q in zip(x['first_tokens'], y['first_tokens'])) for x, y in zip(s, f0)]
    v = runs[0]['versions']
    lines = ['# stock vs stock + re-targeted rewrites', '',
             'torch %s (git %s), CUDA %s, Triton %s, vLLM %s, %d requests' % (v['torch'], v['torch_git'], v['cuda'], v['triton'], v['vllm'], a.requests),
             'GPU before the first run: %s' % runs[0]['gpu_before'], '',
             '| | stock | stock + rewrites | difference |', '|---|---|---|---|',
             '| KV cache (GiB) | %s | %s | %+.2f |' % ([x['kv_cache_gib'] for x in s], [x['kv_cache_gib'] for x in f0],
                                                    statistics.median(x['kv_cache_gib'] for x in f0) - statistics.median(x['kv_cache_gib'] for x in s)),
             '| max. concurrency | %s | %s | |' % ([x.get('max_concurrency') for x in s], [x.get('max_concurrency') for x in f0]),
             '| peak activation at start-up (GiB) | %s | %s | |' % ([x.get('peak_activation_gib') for x in s], [x.get('peak_activation_gib') for x in f0]),
             '| time, median of all timed generations (s) | %.3f | %.3f | %+.1f%% |' % (med(s), med(f0), (med(f0) / med(s) - 1) * 100),
             '| places in the 2.13 form (rope, residual) | %s | %s | |' % ([(x['rope_2_13_form'], x['residual_2_13_form']) for x in s], [(x['rope_2_13_form'], x['residual_2_13_form']) for x in f0]),
             '| places in the 2.16 form (rope, residual) | %s | %s | |' % ([(x['rope_2_16_form'], x['residual_2_16_form']) for x in s], [(x['rope_2_16_form'], x['residual_2_16_form']) for x in f0]),
             '| places rewritten (rope, o_proj, down) | | %s | |' % ([(x['rope_qk'], x['residual_o_proj'], x['residual_down']) for x in f0]),
             '| same first token as stock (per pair) | | %s of %d | |' % (same, a.requests),
             '', 'all runs ok: %s' % all(x['ok'] for x in runs)]
    with open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('compare')
    c.add_argument('--model', required=True)
    c.add_argument('--requests', type=int, default=143)
    c.add_argument('--repeats', type=int, default=1)
    c.add_argument('--out', default='results')
    o = sub.add_parser('one')
    o.add_argument('--mode', choices=('stock', 'retarget'), required=True)
    o.add_argument('--model', required=True)
    o.add_argument('--requests', type=int, default=143)
    o.add_argument('--out', required=True)
    a = ap.parse_args()
    (compare if a.cmd == 'compare' else run_one)(a)


if __name__ == '__main__':
    main()
