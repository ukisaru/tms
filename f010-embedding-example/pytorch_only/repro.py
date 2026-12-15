# -*- coding: utf-8 -*-
"""Minimal reproducer: Inductor allocates a full-size example of the embedding table while it autotunes at compile time.

PyTorch only (no vLLM). The model is an embedding followed by an RMSNorm, the first operations of Llama-3.1-8B-Instruct
(vocabulary 128,256 x hidden 4,096, bfloat16). It is compiled with torch.compile, dynamic number of tokens, and
torch._inductor.config.triton.autotune_at_compile_time = True (vLLM compiles through torch._inductor.standalone_compile,
which sets the same option).

    python repro.py all --out results            # every condition and vocabulary size, one process each
    python repro.py one --cond B --out b.json    # one condition

Conditions (each in its own process, same inputs and weights):
    A  eager, no compilation
    B  torch.compile, autotune_at_compile_time=True                       (stock)
    C  torch.compile, autotune_at_compile_time=False                      (compile-time autotuning off)
    D  as B, with the example of the embedding table made 1 row           (workaround, ../code/f010_apply.py)
"""
import argparse
import csv
import difflib
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HIDDEN = 4096
TOKENS = 8192          # tokens in the call that triggers compilation (vLLM profiles start-up memory with 8,192 tokens)
EPS = 1e-5
MiB = 2 ** 20


def build(vocab, dev):
    import torch

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, HIDDEN)
            self.norm_w = torch.nn.Parameter(torch.ones(HIDDEN))

        def forward(self, ids):
            h = self.embed(ids)
            x = h.float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
            return x.to(h.dtype) * self.norm_w.to(h.dtype)

    torch.manual_seed(0)
    m = M().to(device=dev, dtype=torch.bfloat16).eval()
    g = torch.Generator(device='cpu').manual_seed(1)
    ids = torch.randint(0, vocab, (TOKENS,), generator=g).to(dev)        # real indices, not 0
    return m, ids


def capture_autotune_code(store):
    """Keeps the code Inductor runs to autotune at compile time (the block that allocates the examples)."""
    from torch._inductor.codegen import wrapper as W
    orig = W.PythonWrapperCodegen.generate_and_run_autotune_block

    def wrapped(self):
        store.append(self.kernel_autotune_defs.getvalue() + '\n' + self.kernel_autotune_calls.getvalue())
        return orig(self)
    W.PythonWrapperCodegen.generate_and_run_autotune_block = wrapped


def run_one(a):
    import torch
    dev = 'cuda'
    out = {'cond': a.cond, 'vocab': a.vocab, 'hidden': HIDDEN, 'tokens': TOKENS, 'dtype': 'bfloat16',
           'table_example_mib': round(a.vocab * HIDDEN * 2 / MiB, 1),
           'torch': torch.__version__, 'torch_git': getattr(torch.version, 'git_version', None), 'cuda': torch.version.cuda,
           'gpu': torch.cuda.get_device_name(0)}
    try:
        import triton
        out['triton'] = triton.__version__
    except Exception:      # noqa: BLE001
        out['triton'] = None
    m, ids = build(a.vocab, dev)
    with torch.inference_mode():
        ref = m(ids).clone()            # eager output, kept for the comparison
    code = []
    f010_log = {}
    if a.cond != 'A':
        import torch._inductor.config as IC
        IC.triton.autotune_at_compile_time = a.cond in ('B', 'D')
        IC.fx_graph_cache = False
        IC.force_disable_caches = True
        capture_autotune_code(code)
        torch._dynamo.mark_dynamic(ids, 0)
        fn = torch.compile(m, fullgraph=True)
    else:
        fn = m
    ctx = None
    if a.cond == 'D':
        sys.path.insert(0, os.path.join(HERE, '..', 'code'))
        import f010_apply
        ctx = f010_apply.applied(f010_log)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    before_res = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    if a.memhist:
        torch.cuda.memory._record_memory_history(max_entries=200000)
    t0 = time.perf_counter()
    with torch.inference_mode():
        if ctx is not None:
            with ctx:
                y = fn(ids)
        else:
            y = fn(ids)
    torch.cuda.synchronize()
    first_s = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated()
    peak_res = torch.cuda.max_memory_reserved()
    if a.memhist:
        torch.cuda.memory._dump_snapshot(a.memhist)
        torch.cuda.memory._record_memory_history(enabled=None)
    after = torch.cuda.memory_allocated()
    chosen = chosen_configs()
    # run time of the compiled (or eager) function
    ts = []
    with torch.inference_mode():
        for _ in range(5):
            fn(ids)
        for _ in range(50):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn(ids)
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
    diff = (y.float() - ref.float()).abs().max().item()
    out.update({'before_allocated_mib': round(before / MiB, 1), 'before_reserved_mib': round(before_res / MiB, 1),
                'peak_allocated_mib': round(peak / MiB, 1), 'extra_peak_mib': round((peak - before) / MiB, 1),
                'peak_reserved_mib': round(peak_res / MiB, 1), 'after_allocated_mib': round(after / MiB, 1),
                'first_call_s': round(first_s, 2), 'run_ms_median': round(statistics.median(ts), 4),
                'max_abs_diff_vs_eager': diff, 'equal_to_eager': bool(torch.equal(y, ref)),
                'output_sha256': __import__('hashlib').sha256(y.float().cpu().numpy().tobytes()).hexdigest(),
                'autotune_blocks': len(code), 'chosen_configs': chosen, 'f010': f010_log.get('compile_autotune_example_shrink')})
    if a.code_out and code:
        with open(a.code_out, 'w', encoding='utf-8') as f:
            f.write('\n\n# ---- next autotune block ----\n\n'.join(code))
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print('DONE', json.dumps({k: out[k] for k in ('cond', 'vocab', 'extra_peak_mib', 'first_call_s', 'equal_to_eager')}), flush=True)


def chosen_configs():
    """Launch configurations Triton kernels of this process ended up with (one entry per kernel)."""
    import gc
    try:
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    except ImportError:
        return None
    got = []
    for o in gc.get_objects():
        try:
            if not isinstance(o, CachingAutotuner):
                continue
        except ReferenceError:      # dead weak proxies
            continue
        got.append({'kernel': getattr(o.fn, '__name__', '?'),
                    'configs': sorted(str(getattr(l, 'config', l)) for l in (o.launchers or []))})
    return sorted(got, key=lambda x: x['kernel'])


def big_allocations(pickle_path, min_mib=64):
    """Allocations of at least min_mib in a CUDA memory snapshot, with their Python stacks and where they were freed."""
    import pickle
    s = pickle.load(open(pickle_path, 'rb'))
    lines = []

    def stack(e):
        return '\n'.join(['    %s:%s %s' % (f['filename'].split('site-packages/')[-1], f.get('line'), f['name'])
                          for f in e.get('frames', []) if f['filename'].endswith('.py')][:14])
    for tr in s.get('device_traces', []):
        for i, e in enumerate(tr):
            if e.get('action') == 'alloc' and e.get('size', 0) >= min_mib * MiB:
                fr = next((x for x in tr[i + 1:] if x.get('action') in ('free_requested', 'free_completed') and x.get('addr') == e.get('addr')), None)
                life = ('freed %.3f s later, at:\n%s' % ((fr['time_us'] - e['time_us']) / 1e6, stack(fr))
                        if fr and 'time_us' in fr and 'time_us' in e else ('freed at:\n%s' % stack(fr) if fr else 'not freed while recording'))
                lines.append('alloc %d bytes (%.1f MiB)\n%s\n  %s' % (e['size'], e['size'] / MiB, stack(e), life))
    return lines


def run_all(a):
    os.makedirs(a.out, exist_ok=True)
    rows = []

    def one(cond, vocab, tag, extra=()):
        p = os.path.join(a.out, '%s.json' % tag)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), 'one', '--cond', cond, '--vocab', str(vocab), '--out', p] + list(extra),
                           capture_output=True, text=True)
        with open(os.path.join(a.out, '%s.log' % tag), 'w', encoding='utf-8') as f:
            f.write(r.stdout + r.stderr)
        if r.returncode != 0:
            sys.exit('%s failed, see %s.log' % (tag, tag))
        x = json.load(open(p, encoding='utf-8'))
        rows.append(x)
        return x

    V = 128256
    for c in 'ABCD':
        extra = ['--code-out', os.path.join(a.out, 'autotune_code_%s.py' % c)] if c in 'BD' else []
        if c in 'BD':
            extra += ['--memhist', os.path.join(a.out, 'memhist_%s.pickle' % c)]
        one(c, V, 'cond_%s' % c, extra)
    for v in (32768, 65536, 262144):
        for c in 'BD':
            one(c, v, 'size_%d_%s' % (v, c))
    cols = ['cond', 'vocab', 'table_example_mib', 'before_allocated_mib', 'peak_allocated_mib', 'extra_peak_mib', 'peak_reserved_mib',
            'after_allocated_mib', 'first_call_s', 'run_ms_median', 'max_abs_diff_vs_eager', 'equal_to_eager', 'output_sha256', 'autotune_blocks']
    with open(os.path.join(a.out, 'results.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for x in rows:
            if x['vocab'] == V:
                w.writerow([x[k] for k in cols])
    with open(os.path.join(a.out, 'embedding_size_results.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['vocab', 'table_example_mib', 'extra_peak_mib_B', 'extra_peak_mib_D', 'difference_mib'])
        for v in sorted({x['vocab'] for x in rows}):
            b = next(x for x in rows if x['vocab'] == v and x['cond'] == 'B')
            d = next(x for x in rows if x['vocab'] == v and x['cond'] == 'D')
            w.writerow([v, b['table_example_mib'], b['extra_peak_mib'], d['extra_peak_mib'], round(b['extra_peak_mib'] - d['extra_peak_mib'], 1)])
    tr = []
    for c in 'BD':
        p = os.path.join(a.out, 'memhist_%s.pickle' % c)
        tr.append('==== condition %s: allocations >= 64 MiB during the first call (compile + run) ====\n' % c)
        tr += big_allocations(p)
    with open(os.path.join(a.out, 'allocation_trace.txt'), 'w', encoding='utf-8') as f:
        f.write('\n\n'.join(tr) + '\n')
    import re
    hide = re.compile(r'/tmp/torchinductor_[^/]+/[^/]+/')      # local cache directory names differ per run and machine
    for c in 'BD':
        p = os.path.join(a.out, 'autotune_code_%s.py' % c)
        t = hide.sub('<inductor-cache>/', open(p, encoding='utf-8').read())
        open(p, 'w', encoding='utf-8').write(t)
    b = open(os.path.join(a.out, 'autotune_code_B.py'), encoding='utf-8').read().splitlines(keepends=True)
    d = open(os.path.join(a.out, 'autotune_code_D.py'), encoding='utf-8').read().splitlines(keepends=True)
    with open(os.path.join(a.out, 'workaround.diff'), 'w', encoding='utf-8') as f:
        f.writelines(difflib.unified_diff(b, d, 'generated_before.py (B)', 'generated_after.py (D)'))
    os.replace(os.path.join(a.out, 'autotune_code_B.py'), os.path.join(a.out, 'generated_before.py'))
    os.replace(os.path.join(a.out, 'autotune_code_D.py'), os.path.join(a.out, 'generated_after.py'))
    # TORCH_TRACE of condition B (structured compile log; the autotune block is the artifact 'inductor_autotune_at_compile_time_code')
    subprocess.run([sys.executable, os.path.abspath(__file__), 'one', '--cond', 'B', '--out', os.path.join(a.out, 'trace_run_B.json')],
                   env=dict(os.environ, TORCH_TRACE=os.path.join(a.out, 'torch_trace')), capture_output=True, text=True)
    bs = next(x for x in rows if x['vocab'] == V and x['cond'] == 'B')
    ds = next(x for x in rows if x['vocab'] == V and x['cond'] == 'D')
    print('B and D outputs identical:', bs['output_sha256'] == ds['output_sha256'])
    env = subprocess.run([sys.executable, '-m', 'torch.utils.collect_env'], capture_output=True, text=True)
    with open(os.path.join(a.out, 'collect_env.txt'), 'w', encoding='utf-8') as f:
        f.write(env.stdout + env.stderr)
    print('ALL_DONE', a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('one')
    o.add_argument('--cond', choices=list('ABCD'), required=True)
    o.add_argument('--vocab', type=int, default=128256)
    o.add_argument('--out', required=True)
    o.add_argument('--code-out')
    o.add_argument('--memhist')
    al = sub.add_parser('all')
    al.add_argument('--out', default='results')
    a = ap.parse_args()
    (run_one if a.cmd == 'one' else run_all)(a)


if __name__ == '__main__':
    main()
