# End to end, 2026-12-22 (NVIDIA L4, AWS g6)

Stock and the individuals selected from the exploration, run in vLLM 0.31.0 on the same host: 156 requests at once, 2,048 input and 64 output tokens, greedy, ignore_eos, prefix caching off. One process per run: 1 warm-up and 3 timed generations. Conditions: `../conditions.json`.

Best: **Y_05_A, +10.87%** (175.235 s -> 158.058 s). KV cache 25,216 -> 28,784 tokens, max running 12 -> 13, preemptions per process 52 -> 0, scheduler steps per timed generation 910 -> 784.

## Files

| File | Content |
|---|---|
| `runs.csv` | one row per run: median time, throughput gain = stock median / median - 1, KV cache, max running, preemptions per process (warm-up, 3 timed generations and the output check), scheduler steps per timed generation, first tokens equal to stock |
| `runs/<run>.json` | the three timed generations, KV cache size reported by vLLM, running requests per scheduler step and scheduled tokens per step, scheduler steps and tokens per generation, preemptions per process, first generated token of every request |

## Forms

| Form | What runs |
|---|---|
| as found | the individual as found by the exploration |
| A | the individual with memory changes found on the other GPUs added while compiling (MLP rows in chunks, and the compile-time change of this GPU below) |
| B | as A, with another MLP chunk size |

For the individuals in `../individuals/` (those whose generated sources were saved by the exploration), forms A and B run the same generated code as "as found": the code rewrite of form A (MLP rows in chunks), applied to the saved sources, changes nothing. They differ only while compiling: MLP rows in chunks and compile-time tuning examples of the middle and last fragments capped at 1,024 rows.
