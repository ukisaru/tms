# Y_01 (NVIDIA L40S)

Generated sources of the individual as found by the exploration, one launch setting per kernel.

- `source/`: the individual (first.py, middle.py, last.py)
- `diff/`: difference from `../../stock/b5dcf36d7a14/`
- `results.json`: our exploration record (estimated time, compiler-dependent memory, KV cache, fragment time, correctness) and the end-to-end runs of 2026-12-22

| End-to-end run (2026-12-22) | Form | Throughput gain | KV cache (tokens) | Max running | Preemptions per process |
|---|---|---|---|---|---|
| Y_01_M | M | +10.55% | 30,240 | 14 | 0 |
| Y_01_A | A | +4.19% | 26,816 | 13 | 48 |
| Y_01_found | as found | +4.18% | 26,816 | 13 | 48 |
| Y_01_B | B | +4.15% | 26,816 | 13 | 48 |

Forms: "as found" and forms A and B run exactly these sources; A and B differ only in memory while compiling (see `../../end_to_end_20261222/README.md`). Form M (memory planning off) changes the generated code.

The sources call custom operators; load `../../../../common/runtime/g6e_l40s_ops_2.py` with them (`GEN_OPS`, see the loader README).
