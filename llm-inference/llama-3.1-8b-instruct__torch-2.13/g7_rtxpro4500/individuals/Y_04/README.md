# Y_04 (NVIDIA RTX PRO 4500 Blackwell Server Edition)

Generated sources of the individual as found by the exploration, one launch setting per kernel.

- `source/`: the individual (first.py, middle.py, last.py)
- `diff/`: difference from `../../stock/a78cbb5f897f/`
- `results.json`: our exploration record (estimated time, compiler-dependent memory, KV cache, fragment time, correctness) and the end-to-end runs of 2026-12-22

| End-to-end run (2026-12-22) | Form | Throughput gain | KV cache (tokens) | Max running | Preemptions per process |
|---|---|---|---|---|---|
| Y_04_A | A | +12.41% | 30,592 | 14 | 0 |
| Y_04_found | as found | +10.12% | 25,984 | 12 | 0 |

Forms: "as found" and forms A and B run exactly these sources; A and B differ only in memory while compiling (see `../../end_to_end_20261222/README.md`).

The sources call custom operators; load `../../../../common/runtime/g7_rtxpro4500_ops.py` with them (`GEN_OPS`, see the loader README).
