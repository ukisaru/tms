# Y_10 (NVIDIA L40S)

Generated sources of the individual as found by the exploration, one launch setting per kernel.

- `source/`: the individual (first.py, middle.py, last.py)
- `diff/`: difference from `../../stock/b5dcf36d7a14/`
- `results.json`: our exploration record (estimated time, compiler-dependent memory, KV cache, fragment time, correctness) and the end-to-end runs of 2026-12-22

| End-to-end run (2026-12-22) | Form | Throughput gain | KV cache (tokens) | Max running | Preemptions per process |
|---|---|---|---|---|---|
| Y_10_M | M | +10.62% | 30,128 | 14 | 0 |
| Y_10_A | A | +8.74% | 26,656 | 12 | 0 |

Forms: "as found" is exactly these sources. Forms A, B and M add changes on top (see `../../end_to_end_20261222/README.md`); their generated sources are not in this folder.
