"""One measured run of one configuration (vLLM 0.31.0, PyTorch 2.13.0), on any of the four GPUs.

    source ../configs/<configuration>.env      # if the configuration has one
    python run_case.py --model <Llama-3.1-8B-Instruct> --kw "$(cat ../configs/<configuration>.json)" \
        --requests <156, or 143 on L4> --gpu-memory-utilization <see README> --out <configuration>_<round>.json

Workload: requests submitted at once, 2,048 random prompt tokens each (random.Random(0)), 64 output tokens (ignore_eos), greedy,
max_model_len 2,176. One warm-up generate, then 3 timed generates, then a 1-token pass that records the first output token of
every request. Scheduler counters cover the whole run (warm-up, 3 timed generates, the 1-token pass): steps, preemptions,
requests running per step, prompt tokens computed in steps that contain a prefill, and decode-only steps.
Start a fresh process for every run and lock the SM clock before it.
"""
import argparse
import json
import os
import random
import time

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--kw', default='{"enable_prefix_caching": false}')
ap.add_argument('--requests', type=int, default=156)
ap.add_argument('--gpu-memory-utilization', type=float, default=0.9)
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')   # the scheduler runs in this process, so it can be counted and patched
os.environ.setdefault('VLLM_DISABLE_COMPILE_CACHE', '1')
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')                    # as in the measured runs
os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')

import vllm  # noqa: E402,F401
import serving_patches  # noqa: E402
applied = serving_patches.install()
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.v1.core.sched import scheduler as _SCM  # noqa: E402

SCHED = {'running': {}, 'preempt': 0, 'steps': 0, 'prefill_tokens': 0, 'decode_only_steps': 0}
_o_s, _o_p = _SCM.Scheduler.schedule, _SCM.Scheduler._preempt_request


def _s(self, *x, **k):
    out = _o_s(self, *x, **k)
    n = len(self.running)
    t = int(getattr(out, 'total_num_scheduled_tokens', 0) or 0)
    SCHED['running'][n] = SCHED['running'].get(n, 0) + 1
    SCHED['steps'] += 1
    if t > n:
        SCHED['prefill_tokens'] += t
    else:
        SCHED['decode_only_steps'] += 1
    return out


def _p(self, *x, **k):
    SCHED['preempt'] += 1
    return _o_p(self, *x, **k)


_SCM.Scheduler.schedule, _SCM.Scheduler._preempt_request = _s, _p

IN_LEN, OUT_LEN = 2048, 64
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=IN_LEN + 128, gpu_memory_utilization=a.gpu_memory_utilization, seed=0, **json.loads(a.kw))
rnd = random.Random(0)
V = llm.get_tokenizer().vocab_size
prompts = [{'prompt_token_ids': [rnd.randrange(100, min(30000, V)) for _ in range(IN_LEN)]} for _ in range(a.requests)]
sp = SamplingParams(max_tokens=OUT_LEN, min_tokens=OUT_LEN, ignore_eos=True, temperature=0.0)
llm.generate(prompts, sp, use_tqdm=False)                       # warm-up
ts = []
for _ in range(a.reps):
    t0 = time.perf_counter()
    llm.generate(prompts, sp, use_tqdm=False)
    ts.append(time.perf_counter() - t0)
g = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
cc = llm.llm_engine.vllm_config.cache_config
json.dump({'kw': json.loads(a.kw), 'patches': applied, 'patch_stats': serving_patches.STATS,
           'env': {k: v for k, v in os.environ.items() if k.startswith('VLLM_') or k in ('ATTENTION_PREFILL_FLASH', 'LM_HEAD_TRITON', 'RESERVE_OUTPUT_AT_ADMISSION')},
           'time_s': ts, 'kv_cache_blocks': cc.num_gpu_blocks, 'block_size': cc.block_size,
           'scheduler_steps': SCHED['steps'], 'preemptions': SCHED['preempt'], 'max_running': max(SCHED['running']),
           'prefill_tokens': SCHED['prefill_tokens'], 'decode_only_steps': SCHED['decode_only_steps'],
           'running_histogram': SCHED['running'], 'first_tokens': [x.outputs[0].token_ids[0] for x in g]}, open(a.out, 'w'), indent=1)
print('times', ['%.3f' % t for t in ts], 'kv_blocks', cc.num_gpu_blocks, 'preemptions', SCHED['preempt'], 'patches', applied)
