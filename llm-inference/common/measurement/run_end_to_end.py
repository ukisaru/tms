# -*- coding: utf-8 -*-
"""End-to-end run of vLLM 0.31.0 (Llama-3.1-8B-Instruct), the runner of the 2026-12-22 measurements.

usage: python run_end_to_end.py <model_path> <conditions.json> <out.json> [--requests 156] [--kv-blocks N]

One process = 1 warm-up and 3 timed generations of all requests at once
(2,048 random input tokens, 64 output tokens, greedy, ignore_eos, prefix caching off),
then 1 generation of one token with logprobs for the output check.
Records: the three times, the KV cache size, running requests per scheduler step,
scheduled tokens per step, preemptions, the first generated token of every request.

To run an individual or the stock sources, set GEN_SOURCES (../loader/README.md).
Before every process: lock the SM clock and power limit of conditions.json, remove compile caches."""
import argparse
import collections
import json
import os
import random
import time

os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')      # scheduler in this process (needed for the scheduler record)
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')

ap = argparse.ArgumentParser()
ap.add_argument('model')
ap.add_argument('conditions')
ap.add_argument('out')
ap.add_argument('--requests', type=int, default=156)
ap.add_argument('--input-tokens', type=int, default=2048)
ap.add_argument('--output-tokens', type=int, default=64)
ap.add_argument('--max-model-len', type=int, default=2176)
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--kv-blocks', type=int, default=None, help='fix the KV cache to this many blocks of 16 tokens (num_gpu_blocks_override)')
a = ap.parse_args()
cond = json.load(open(a.conditions))

from vllm.v1.core.sched import scheduler as S      # noqa: E402

REC = {'running': collections.Counter(), 'preempt': 0, 'steps': 0, 'seq': []}
_sched = S.Scheduler.schedule


def schedule(self, *x, **k):
    out = _sched(self, *x, **k)
    n = len(self.running)
    REC['running'][n] += 1
    REC['steps'] += 1
    if len(REC['seq']) < 200000:
        REC['seq'].append([n, int(getattr(out, 'total_num_scheduled_tokens', 0) or 0)])
    return out


_preempt = S.Scheduler._preempt_request


def preempt(self, *x, **k):
    REC['preempt'] += 1
    return _preempt(self, *x, **k)


S.Scheduler.schedule = schedule
S.Scheduler._preempt_request = preempt

from vllm import LLM, SamplingParams      # noqa: E402

t0 = time.perf_counter()
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=a.max_model_len, seed=0,
          gpu_memory_utilization=float(cond['end_to_end_gpu_memory_utilization']), enable_prefix_caching=False,
          **({'num_gpu_blocks_override': a.kv_blocks} if a.kv_blocks else {}))
res = {'requests': a.requests, 'input_tokens': a.input_tokens, 'output_tokens': a.output_tokens,
       'gen_sources': os.environ.get('GEN_SOURCES'), 'engine_start_s': round(time.perf_counter() - t0, 1)}
try:
    cc = llm.llm_engine.vllm_config.cache_config
    res['kv_cache_tokens'] = int(cc.num_gpu_blocks) * int(cc.block_size)
except Exception:      # noqa: BLE001
    res['kv_cache_tokens'] = None      # then read "KV cache size: N tokens" from the vLLM log
rnd = random.Random(0)
vocab = llm.get_tokenizer().vocab_size
prompts = [{'prompt_token_ids': [rnd.randrange(100, min(30000, vocab)) for _ in range(a.input_tokens)]} for _ in range(a.requests)]
sp = SamplingParams(max_tokens=a.output_tokens, min_tokens=a.output_tokens, ignore_eos=True, temperature=0.0)
llm.generate(prompts, sp, use_tqdm=False)      # warm-up
REC.update(running=collections.Counter(), preempt=0, steps=0, seq=[])      # count the timed generations only
ts = []
for _ in range(a.reps):
    t1 = time.perf_counter()
    llm.generate(prompts, sp, use_tqdm=False)
    ts.append(round((time.perf_counter() - t1) * 1e6, 1))
res['timed_generations_us'] = ts
res.update(max_running=max(REC['running']), running_histogram={str(k): v for k, v in sorted(REC['running'].items())},
           preemptions=REC['preempt'], scheduler_steps=REC['steps'], steps_running_and_tokens=REC['seq'])
g = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False)
res['first_tokens'] = [x.outputs[0].token_ids[0] for x in g]
with open(a.out, 'w') as h:
    json.dump(res, h)
print('median %.3f s, KV %s tokens, max running %d, preemptions %d' % (sorted(ts)[len(ts) // 2] / 1e6, res['kv_cache_tokens'], res['max_running'], res['preemptions']))
os._exit(0)
