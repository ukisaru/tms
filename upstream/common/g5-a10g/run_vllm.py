"""One measured run of vLLM on the shared workload (see README.md in this folder).

    python run_vllm.py --model <path of Llama-3.1-8B-Instruct> --kw '<JSON of extra LLM() arguments>' --out run.json

Workload: 156 requests submitted at once, 2,048 random prompt tokens each (random.Random(0)), 64 output tokens
(ignore_eos), greedy. One warm-up generate, then 3 timed generates. Records the times, the KV cache size,
scheduler steps and preemptions (counted over the whole run: warm-up, the 3 timed generates and a final 1-token
pass), the largest number of running requests, and the first output token of every request.
Start a fresh process for every run; lock the GPU clock before it.
"""
import argparse, json, os, random, time

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--kw', default='{"enable_prefix_caching": false}')
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')   # scheduler counters below run in this process

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.v1.core.sched import scheduler as _SCM  # noqa: E402

SCHED = {'running': {}, 'preempt': 0, 'steps': 0}
_o_s, _o_p = _SCM.Scheduler.schedule, _SCM.Scheduler._preempt_request
def _s(self, *x, **k):
    out = _o_s(self, *x, **k); n = len(self.running)
    SCHED['running'][n] = SCHED['running'].get(n, 0) + 1; SCHED['steps'] += 1
    return out
def _p(self, *x, **k):
    SCHED['preempt'] += 1
    return _o_p(self, *x, **k)
_SCM.Scheduler.schedule, _SCM.Scheduler._preempt_request = _s, _p

B, IN_LEN, OUT_LEN = 156, 2048, 64
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=IN_LEN + 128, gpu_memory_utilization=0.9, seed=0, **json.loads(a.kw))
rnd = random.Random(0)
V = llm.get_tokenizer().vocab_size
prompts = [{'prompt_token_ids': [rnd.randrange(100, min(30000, V)) for _ in range(IN_LEN)]} for _ in range(B)]
sp = SamplingParams(max_tokens=OUT_LEN, min_tokens=OUT_LEN, ignore_eos=True, temperature=0.0)
llm.generate(prompts, sp, use_tqdm=False)                       # warm-up
ts = []
for _ in range(a.reps):
    t = time.perf_counter()
    llm.generate(prompts, sp, use_tqdm=False)
    ts.append(time.perf_counter() - t)
g = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
cc = llm.llm_engine.vllm_config.cache_config
json.dump({'kw': json.loads(a.kw), 'time_s': ts, 'kv_cache_blocks': cc.num_gpu_blocks, 'block_size': cc.block_size,
           'scheduler_steps': SCHED['steps'], 'preemptions': SCHED['preempt'], 'max_running': max(SCHED['running']),
           'running_histogram': SCHED['running'], 'first_tokens': [x.outputs[0].token_ids[0] for x in g]}, open(a.out, 'w'), indent=1)
print('times', ['%.3f' % t for t in ts], 'kv_blocks', cc.num_gpu_blocks)
