# Exploration to 2026-12-21 (NVIDIA L40S)

`points.csv`: every valid configuration explored (181,075 rows), one row each.

| Column | Meaning |
|---|---|
| memory_vs_stock_percent | compiler-dependent GPU memory against stock (negative = less) |
| time_reduction_percent | estimated end-to-end time reduction against stock (positive = faster), from the measured fragment times |
| pareto | 1 if on the Pareto frontier (no other configuration is both faster and lower in memory) |

Chart: https://tugw.jp/r/g6e_l40s__vllm-0.31.0__llama-3.1-8b-instruct/
