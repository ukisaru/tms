# End to end, 2026-12-22 (NVIDIA L40S, AWS g6e)

Stock and the individuals selected from the exploration, run in vLLM 0.31.0 on the same host: 156 requests at once, 2,048 input and 64 output tokens, greedy, ignore_eos, prefix caching off. One process per run: 1 warm-up and 3 timed generations. Conditions: `../conditions.json`.

Best: **Y_09_A, +11.33%** (58.631 s -> 52.662 s). KV cache 25,232 -> 30,240 tokens, max running 12 -> 14, preemptions per process 52 -> 0, scheduler steps per timed generation 910 -> 780.

## Files

| File | Content |
|---|---|
| `runs.csv` | one row per run: median time, throughput gain = stock median / median - 1, KV cache, max running, preemptions per process (warm-up, 3 timed generations and the output check), scheduler steps per timed generation, first tokens equal to stock |
| `runs/<run>.json` | the three timed generations, KV cache size reported by vLLM, running requests per scheduler step and scheduled tokens per step, scheduler steps and tokens per generation, preemptions per process, first generated token of every request |

## Forms

| Form | What runs |
|---|---|
| as found | the individual as found by the exploration |
| A | the individual with the memory factors found on the other GPUs added (F008 MLP rows in chunks, and F010 one-row embedding example or F009 no tuning on examples while compiling, as applicable) |
| B | as A, with another MLP chunk size |
| M | as A, with Inductor memory planning off |

Generated sources in `../individuals/` are the "as found" form. The sources of forms A, B and M are not published yet.
