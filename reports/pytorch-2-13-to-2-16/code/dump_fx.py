# -*- coding: utf-8 -*-
"""Captures the post-grad FX graphs that vLLM compiles for Llama 3.1 8B (stock, no rewrites), for a side-by-side look at
PyTorch 2.13 / vLLM 0.31.0 and PyTorch 2.16 / vLLM 0.35.0. Run it once in each environment.

    python dump_fx.py --model /path/to/Llama-3.1-8B-Instruct --out fx_mine.txt

The engine is started in a child process with TORCH_LOGS=post_grad_graphs and Inductor caches off; the graph text is
taken from its log, without the log prefixes. Compare with ../fx/*_post_grad.txt. What to look for:
  - fused_add_rms_norm split into rms_norm and a separate add (2.16)
  - cos and sin as graph inputs, q and k rotated separately with cat(-x2, x1) (2.16), instead of index_select on cos_sin_cache (2.13)
"""
import argparse
import os
import re
import subprocess
import sys

CHILD = r'''
import sys
from vllm import LLM, SamplingParams
llm = LLM(model=sys.argv[1], dtype='bfloat16', max_model_len=2176, gpu_memory_utilization=0.9, seed=0, enable_prefix_caching=False)
llm.generate([{'prompt_token_ids': [100] * 16}], SamplingParams(max_tokens=1), use_tqdm=False)
print('DUMP_FX_DONE', flush=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', default='fx_mine.txt')
    a = ap.parse_args()
    env = dict(os.environ, TORCH_LOGS='post_grad_graphs', VLLM_DISABLE_COMPILE_CACHE='1',
               TORCHINDUCTOR_FORCE_DISABLE_CACHES='1', VLLM_ENABLE_V1_MULTIPROCESSING='0')
    p = subprocess.run([sys.executable, '-c', CHILD, a.model], env=env, capture_output=True, text=True)
    log = p.stdout + p.stderr
    if 'DUMP_FX_DONE' not in log:
        sys.exit(log[-4000:])
    lines = []
    for ln in log.splitlines():
        if '[__post_grad_graphs]' in ln:
            t = ln.split('[__post_grad_graphs]', 1)[1]
            t = t[1:] if t.startswith(' ') else t
            lines.append(re.sub(r'/[^ :]*/site-packages/', 'site-packages/', t))
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    text = '\n'.join(lines)
    print('graphs: %d  index_select: %d  fused_add_rms_norm: %d  aten.neg: %d  -> %s' % (
        text.count('TRACED GRAPH'), text.count('index_select'), text.count('fused_add_rms_norm'), text.count('aten.neg'), a.out))


if __name__ == '__main__':
    main()
