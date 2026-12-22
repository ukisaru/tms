# Throughput gain: how memory and time savings raise throughput

Page: https://tugw.jp/throughput/

At full load, vLLM finishes a batch in (number of scheduler steps) x (time per step).
- A **time saving** (faster compiled code) shortens each step.
- A **memory saving** (less compiler-dependent memory at start-up) leaves more KV cache. Each request needs 2,112 tokens of KV cache (2,048 input + 64 output). When one more request fits, more requests run at once, stock's preemptions stop, and the batch needs fewer steps.

The throughput gain potential on the map combines the two:

```
s = stock fragment time / fragment time        (speed per step, from the timed compiled fragments)
n = floor(KV cache tokens / 2,112)             (requests that fit without preemption)
P = s x Wmono(n) - 1                           (W.json: stock code over the steps of n running, against stock)
```

## Files

| File | Content |
|---|---|
| `W.json` | W(n) for each GPU: stock code timed over the scheduler steps of a measured run with n running and no preemption, against stock's own steps. Experiment 1 below measures the same thing end to end |
| `predicted_vs_measured.csv` | every end-to-end run of 2026-12-22 on the four GPUs: inputs of the prediction (fragment times of stock and of the individual, predicted KV cache), measured gain, KV cache, max running, preemptions, scheduler steps per generation |
| `predict.py` | recomputes P for every run and splits measured - predicted into concurrency (KV cache) and the rest (speed per step, or preemption) |
| `mechanism.py` | for stock and the best run of each GPU: KV cache, requests that fit, rounds, scheduler steps of one generation, steps with decode only, average time per step |

The runs themselves (times, KV cache, running requests and scheduled tokens of every step, first tokens) are in each GPU cell: `../../llm-inference/llama-3.1-8b-instruct__torch-2.13/<gpu>/end_to_end_20261222/`.

```
python predict.py
python mechanism.py
```

## Controlled experiments

All with `../../llm-inference/common/measurement/run_end_to_end.py`: 156 requests at once, 2,048 input and 64 output tokens, greedy, prefix caching off, the GPU conditions of the cell (`conditions.json`: SM clock, power limit, `gpu_memory_utilization`). One process per run, compile caches removed, runs alternated.

### 1. Memory only: same code, KV cache fixed per band

Stock code; `--kv-blocks N` fixes the KV cache (blocks of 16 tokens). n requests need n x 132 blocks.

| Band | `--kv-blocks` | Expected |
|---|---|---|
| 12 requests, preempting (stock) | none (stock's own KV cache, about 1,580) | preemptions, ~910 scheduler steps per generation |
| 12, no preemption | 1,584 | no preemption, throughput x W(12) |
| 13 | 1,716 | 13 running, ~784 steps, x W(13) |
| 14 | 1,848 | 14 running, ~780 steps, x W(14) |
| 15 | 1,980 | 15 running, x W(15) |

Throughput against the stock run of the same session gives W(n) of your GPU. 13 -> 14 does not cut a round (156 requests: 12 rounds either way), so W rises little; 14 -> 15 cuts one.

### 2. Time only: individual code, stock's KV cache

Individual sources through the loader (`../../llm-inference/common/loader/`) with `--kv-blocks` set to the stock band, against stock sources through the loader with the same value. The ratio is the speed per step s.

### 3. Both

Individual sources with their own KV cache against stock sources: the gain of the cell's `end_to_end_20261222/runs.csv`. Compare with P from `predict.py`.
