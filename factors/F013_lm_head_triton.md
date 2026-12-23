# F013 lm_head as a Triton matrix multiply

**What it does.** The lm_head matrix multiply of decode (12–16 rows × 4,096 → 128,256) runs as a Triton kernel: one program per 64 output columns, K in blocks of 128, fp32 accumulation, 4 warps, 5 stages. Used only for 2-D bf16 input with at most 16 rows, a weight with more than 100,000 rows and no bias; otherwise cuBLAS as in stock. Code: `LM_HEAD_TRITON=64,128,4,5` in [`serving_patches.py`](../reports/where-the-time-goes/admit-to-finish/code/serving_patches.py).

**Effect.** The kernel alone on A10G: 2,089–2,097 µs against 2,179–2,185 µs for cuBLAS (−4.0 to −4.3%). Whole run against stock, same steps: A10G −0.04%, L4 −0.02%, L40S −0.04%, RTX PRO 4500 −0.5%.

**Why so little.** It is one matrix multiply among hundreds of kernels in a step.

**Part of.** Admit to finish + tuned decode (use all the memory, admit only what can finish, tune the decode kernels), Case 2 of *Outside the compiler*: [report](https://tugw.jp/reports/where-the-time-goes/#case2).
