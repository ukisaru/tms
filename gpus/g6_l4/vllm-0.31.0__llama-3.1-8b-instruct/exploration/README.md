# Exploration data (NVIDIA L4, vLLM 0.31.0, Llama 3.1 8B Instruct)

Data behind the chart on https://tugw.jp (exploration data, 2026-12-08, all exploration rounds so far).

- Time is the exploration-stage estimated inference time (`full_s`), not end-to-end measured performance.
- Memory is GPU working memory, not total GPU memory.
- Stock (default): vLLM as is, 19.329 s, 1774 MiB.
- Stock (max-autotune): vLLM with Inductor `max_autotune` and `max_autotune_gemm`, one row per machine. Memory is the same as the default stock.
- `time_reduction_percent` = (19.329 - full_s) / 19.329 x 100. Positive is faster.
- `memory_change_percent` = (working memory - 1774) / 1774 x 100. Negative is less memory.

| File | Content |
|---|---|
| `points.csv` | 230,985 explored configurations that passed the correctness check (median per generated source). `pareto` = 1 on the Pareto frontier |
| `stocks.csv` | the two stocks |
| `individuals.csv` | individuals 002 (speed) and 003 (memory) in the same terms. Sources in `../individuals/` |
