# Exploration to 2026-12-21 (NVIDIA RTX PRO 4500 Blackwell Server Edition)

`points.csv`: every valid configuration explored (152,062 rows), one row each.

| Column | Meaning |
|---|---|
| memory_vs_stock_percent | compiler-dependent GPU memory against stock (negative = less) |
| time_reduction_percent | estimated end-to-end time reduction against stock (positive = faster), from the measured fragment times |
| pareto | 1 if on the Pareto frontier (no other configuration is both faster and lower in memory) |

Chart: https://tugw.jp/r/g7_rtxpro4500__vllm-0.31.0__llama-3.1-8b-instruct/
