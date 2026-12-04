# Measurement

Draft.

## Intent

The differences to resolve are about 0.1-1% of stock. Clock drops, other work on the GPU and CPU delays each exceed that by themselves. The procedure therefore protects four properties:

- **A. Only the generated code differs.** Anything else that changes the time is fixed or divided out.
- **B. A broken measurement is discarded, not averaged.**
- **C. A wrong computation never counts as fast.**
- **D. What is fast in a fragment is fast in serving.**

## What is measured

Model: Llama-3.1-8B-Instruct, bfloat16, vLLM 0.31.0. Workload: batch 16, 2048 input tokens, 64 output tokens, greedy, `ignore_eos`. Each request set takes 4 prefill steps of 8192 tokens and 64 decode steps.

| Value | Scope |
|---|---|
| End-to-end time (primary) | One complete `generate` call with real weights, including attention and sampling. |
| Fragment time (supporting) | Three compiled fragments at 16 and 8192 tokens, summed as `64 x (first16 + 31 x middle16 + last16) + 4 x (first8192 + 31 x middle8192 + last8192)`. |
| GPU memory: KV cache (primary) | What vLLM reports as available for the KV cache at start-up, same `gpu_memory_utilization` for stock and individual. The total used by the process is not informative: vLLM fills the configured share in any case. |
| GPU memory: working memory (supporting) | Peak allocated by each fragment in one 8192-token call, inputs excluded. |
| GPU memory: CUDA graphs (supporting) | Captured in a fresh process for the middle fragment, by vLLM's start-up estimate. |

Speed and GPU memory are reported together. Memory counts because a smaller KV cache lowers the number of requests that run together.

The fragments are the ones vLLM itself compiles, not a stand-in benchmark: a hand-made one-layer benchmark did not rank variants as vLLM does (D).

## Conditions and why

| | Condition | Why |
|---|---|---|
| A | Fixed SM clock | Otherwise time is a function of temperature and boost. |
| A | Clock chosen by the lowest clock and the spread under load | A lock command can succeed and still not hold under load, because of the power limit. |
| A | GPU used for nothing else | Other GPU work, or host-GPU transfers alone, change the result. |
| A | Same warm-up for stock and individual | A cold GPU is several times slower; warming one side only biases the ratio. |
| A | CUDA graph replay, timed with GPU events | vLLM runs CUDA graphs; CPU launch cost is excluded. |
| A | Replays queued behind a GPU wait | A late CPU leaves the GPU idle and inflates decode only. |
| A | One launch setting per kernel | Runtime autotuning can pick differently on each run. |
| A | Stock measured between individuals; ratio to its median | Removes host, process and time drift. |
| B | Clock, power, temperature and throttle reason every 200 ms | Setting a clock and holding it are different things; coarse sampling misses drops. |
| D | Same input shapes, strides and offsets as vLLM | Contiguous inputs hide a slow BLAS path that vLLM triggers. |
| D | CUDA graph memory measured in a fresh process | Some allocations appear once per process. They reduce the KV cache and thus the number of concurrent requests. |
| D | End-to-end: one process per variant, one warm-up call, fixed output length | vLLM compiles once at start-up; a varying length would change the work. |

## Your environment

Cooling, ambient temperature and the individual board change power draw at the same clock. A clock that holds on our machines may throttle on yours, and a higher one may hold. The clock we used is recorded as a condition of our results; it is not a setting to copy.

1. Run stock under load at several clock values until the temperature settles.
2. Keep the values at which the lowest observed clock stays at the setting and no throttle reason appears, and choose the one with the smallest spread.
3. Use that clock for both stock and the individual, alternating between them in one run.
4. Compare the ratio to stock, not absolute times. Report your clock, temperature and power with it.

Before measuring, complete [PRECALIBRATION.md](PRECALIBRATION.md): clock, GPU memory, stock spread.

The ratio is the quantity to reproduce, but it depends on the clock: prefill is compute-bound and follows the clock, decode is memory-bound and hardly moves. Expect a somewhat different ratio at a different clock.

## A result is valid only if

| | Check | What it rejects |
|---|---|---|
| B | Lowest clock within tolerance | Throttled runs |
| B | Power within limit plus tolerance | Runs measured outside the intended conditions |
| B | Enough samples | Runs whose bad interval was not seen |
| B | Stock values within 0.5% | An inflated denominator that makes an individual look fast |
| A | Code that ran matches the published source | Measuring stock by mistake |

## An individual is correct only if

| | Check | What it rejects |
|---|---|---|
| C | Output differs from stock by less than 5% (`max\|diff\| / max\|stock\|`) | Wrong computation. The reference is bfloat16 stock: vLLM fragments do not run in fp32. |
| C | Output buffers filled with NaN before the run | Code that writes nothing and reuses an earlier correct result |
| C | Output count, shapes and dtypes match | Code that returns nothing to compare |
| C | Inputs unchanged; rerun bit-exact where stock is | In-place damage, non-determinism |
| C | Extra inputs at 16 tokens: two seeds, zeros, 50x, constant | Correct only on ordinary data |
| C | Top-20 first-token log-probabilities within 0.05 of stock, whole model | Errors outside the fragments |

The fourth output of the first and middle fragments is an uninitialized buffer for attention and is not compared.
