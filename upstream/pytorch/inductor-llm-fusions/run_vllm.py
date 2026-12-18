# -*- coding: utf-8 -*-
"""Measure vLLM end-to-end with or without the P1 Inductor factors.

    python run_vllm.py --model <path> --mode {stock,stock-noat,factors} --torch {2.13,2.16} [--extensible-kv] --out X.json

One invocation = one fresh process = one engine build (every piece compiled with caches disabled) + 1 warm-up
generate + 3 timed generates. Run stock and factors as separate invocations.

Workload: 156 requests at once, each 2,048 random prompt token ids (random.Random(0), ids in [100, min(30000, vocab))),
64 output tokens (min_tokens = max_tokens = 64, ignore_eos, greedy), seed 0, prefix caching off,
gpu_memory_utilization 0.9, max_model_len 2048 + 128, dtype bfloat16.
total_us[i] = wall time of the i-th timed llm.generate() call in microseconds (time.perf_counter()).
After the timed calls, one more generate with max_tokens=1 records the first output token of every request.
"""
import argparse
import io
import json
import os
import platform
import sys
import time

N_REQ = 156
IN_LEN = 2048
OUT_LEN = 64
MAX_LEN_MARGIN = 128
GPU_UTIL = 0.9
REPS = 3

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--mode', required=True, choices=('stock', 'stock-noat', 'factors'))
    ap.add_argument('--torch', required=True, choices=('2.13', '2.16'))
    ap.add_argument('--extensible-kv', action='store_true')
    ap.add_argument('--out', required=True)
    return ap.parse_args()


def set_env(a):
    # must be set before vllm / torch are imported
    env = {
        'VLLM_ENABLE_V1_MULTIPROCESSING': '0',      # compile in this process so the hooks apply
        'TORCHINDUCTOR_COMPILE_THREADS': '1',
        'VLLM_DISABLE_COMPILE_CACHE': '1',
        'VLLM_USE_FLASHINFER_SAMPLER': '0',
        'VLLM_NO_USAGE_STATS': '1',
        'DO_NOT_TRACK': '1',
        'HF_HUB_OFFLINE': '1',
    }
    if a.torch == '2.16':
        env.update({'NCCL_CUMEM_ENABLE': '0', 'NCCL_BUFFSIZE': '65536'})
    for k, v in env.items():
        os.environ[k] = v
    return env


def install_sched_counters(st):
    from vllm.v1.core.sched import scheduler as _SCM
    o_s = _SCM.Scheduler.schedule

    def s_wrap(self, *a, **k):
        out = o_s(self, *a, **k)
        n = len(self.running)
        st['running'][n] = st['running'].get(n, 0) + 1
        st['steps'] += 1
        return out
    _SCM.Scheduler.schedule = s_wrap
    o_p = _SCM.Scheduler._preempt_request

    def p_wrap(self, *a, **k):
        st['preempt'] += 1
        return o_p(self, *a, **k)
    _SCM.Scheduler._preempt_request = p_wrap


def num_gpu_blocks(llm):
    for path in (('llm_engine', 'vllm_config', 'cache_config', 'num_gpu_blocks'),
                 ('llm_engine', 'cache_config', 'num_gpu_blocks')):
        o = llm
        try:
            for p in path:
                o = getattr(o, p)
            if o is not None:
                return int(o)
        except Exception:      # noqa: BLE001
            continue
    return None


def versions():
    v = {'python': platform.python_version()}
    for m in ('torch', 'vllm', 'triton', 'transformers'):
        try:
            v[m] = __import__(m).__version__
        except Exception as e:      # noqa: BLE001
            v[m] = 'unavailable: %s' % type(e).__name__
    try:
        import torch
        v['cuda'] = torch.version.cuda
        v['gpu'] = torch.cuda.get_device_name(0)
    except Exception:      # noqa: BLE001
        pass
    return v


def main():
    a = parse()
    env = set_env(a)
    res = {'ok': False, 'errors': [], 'mode': a.mode, 'torch_family': a.torch, 'extensible_kv': bool(a.extensible_kv),
           'workload': {'requests': N_REQ, 'input_tokens': IN_LEN, 'output_tokens': OUT_LEN, 'ignore_eos': True,
                        'seed': 0, 'prefix_caching': False, 'gpu_memory_utilization': GPU_UTIL,
                        'max_model_len': IN_LEN + MAX_LEN_MARGIN, 'warmup': 1, 'timed': REPS},
           'env': env}
    sched = {'running': {}, 'preempt': 0, 'steps': 0}
    t0 = time.perf_counter()
    try:
        sys.path.insert(0, HERE)
        import p1_factors as P1
        P1.install(a.torch, factors=(a.mode == 'factors'), noat=(a.mode == 'stock-noat'))
        install_sched_counters(sched)
        from vllm import LLM, SamplingParams
        kw = {'enable_prefix_caching': False}
        if a.torch == '2.16' and not a.extensible_kv:
            kw['enable_extensible_kv_cache'] = False
        res['llm_kwargs'] = dict(kw)
        llm = LLM(model=a.model, dtype='bfloat16', max_model_len=IN_LEN + MAX_LEN_MARGIN,
                  gpu_memory_utilization=GPU_UTIL, seed=0, **kw)
        res['t_engine_s'] = round(time.perf_counter() - t0, 1)
        res['num_gpu_blocks'] = num_gpu_blocks(llm)
        import random
        rnd = random.Random(0)
        vocab = llm.get_tokenizer().vocab_size
        prompts = [{'prompt_token_ids': [rnd.randrange(100, min(30000, vocab)) for _ in range(IN_LEN)]}
                   for _ in range(N_REQ)]
        sp = SamplingParams(max_tokens=OUT_LEN, min_tokens=OUT_LEN, ignore_eos=True, temperature=0.0)
        llm.generate(prompts, sp, use_tqdm=False)      # warm-up
        ts = []
        for _ in range(REPS):
            t1 = time.perf_counter()
            llm.generate(prompts, sp, use_tqdm=False)
            ts.append(round((time.perf_counter() - t1) * 1e6, 1))
        res['total_us'] = ts
        g = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False)
        res['first_tokens'] = [x.outputs[0].token_ids[0] for x in g]
        res['log'] = {'factors': dict(P1.LOG['factors']), 'codegen': dict(P1.LOG['codegen']),
                      'pieces': list(P1.LOG['pieces']), 'detail': P1.LOG['detail'], 'errors': list(P1.LOG['errors'])}
    except Exception as e:      # noqa: BLE001
        import traceback
        res['errors'].append('%s: %s' % (type(e).__name__, str(e)[:300]))
        res['traceback'] = traceback.format_exc()[-2500:]
    res['scheduler'] = {'preempt': sched['preempt'],
                        'max_running': max(sched['running']) if sched['running'] else None,
                        'running_hist': {str(k): v for k, v in sorted(sched['running'].items())},
                        'steps': sched['steps'],
                        'note': 'counted over warm-up, timed and first-token generate calls'}
    res['versions'] = versions()
    res['ok'] = not res['errors'] and 'total_us' in res
    res['elapsed_s'] = round(time.perf_counter() - t0, 1)
    io.open(a.out, 'w', encoding='utf-8').write(json.dumps(res, ensure_ascii=False, default=str, indent=1))
    print('RUN_DONE ok=%s total_us=%s' % (res['ok'], res.get('total_us')), flush=True)
    os._exit(0)      # skip interpreter teardown of the engine (same as the measuring script)


if __name__ == '__main__':
    main()
