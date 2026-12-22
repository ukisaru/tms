# End to end, 2026-12-22 (NVIDIA A10G, AWS g5)

Stock and the individuals selected from the exploration, run in vLLM 0.31.0 on the same host: 156 requests at once, 2,048 input and 64 output tokens, greedy, ignore_eos, prefix caching off. One process per run: 1 warm-up and 3 timed generations. Conditions: `../conditions.json`.

Best: **Y_04_A, +14.68%** (124.999 s -> 108.995 s). KV cache 25,280 -> 28,400 tokens, max running 12 -> 13, preemptions per process 60 -> 0, scheduler steps per timed generation 909 -> 784.

## Files

| File | Content |
|---|---|
| `runs.csv` | one row per run: median time, throughput gain = stock median / median - 1, KV cache, max running, preemptions per process (warm-up, 3 timed generations and the output check), scheduler steps per timed generation, first tokens equal to stock |
| `runs/<run>.json` | the three timed generations, KV cache size reported by vLLM, running requests per scheduler step and scheduled tokens per step, scheduler steps and tokens per generation, preemptions per process, first generated token of every request |

## Forms

| Form | What runs |
|---|---|
| A | the individual with the memory factors found on the other GPUs added (F008 MLP rows in chunks, and F010 one-row embedding example or F009 no tuning on examples while compiling, as applicable) |
| B | as A, with another MLP chunk size |

Generated sources in `../individuals/` are the "as found" form. The sources of forms A, B and M are not published yet.
