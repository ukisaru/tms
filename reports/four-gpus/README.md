# Same model, four GPUs: what carries over and what does not

Page: https://tugw.jp/reports/four-gpus/

Llama 3.1 8B Instruct, PyTorch 2.13, vLLM 0.31.0 on NVIDIA A10G, L4, L40S and RTX PRO 4500 Blackwell Server Edition. In total 925,362 compiler configurations were explored across the four GPUs, and the best were measured end to end in vLLM on 2026-12-22. This report compares the factors behind the time savings, the memory savings and the throughput gains: which are the same on every GPU, which differ, and which GPU properties explain the differences.

## Results

| | A10G | L4 | L40S | RTX PRO 4500 |
|---|---|---|---|---|
| Configurations explored | 250,059 | 342,166 | 181,075 | 152,062 |
| Fastest (compiled code, vs. stock) | 3.05% | 1.12% | 3.61% | 2.47% |
| Less compiler memory, no time lost | 26.9% | 26.3% | 7.2% | 37.3% |
| Throughput gain, measured end to end | **+14.68%** | **+10.87%** | **+11.33%** | **+13.25%** |

## Same on every GPU

**1. The memory the compiler needs.** Stock needs 1,774-1,786 MiB on all four GPUs. Three peaks set it, and their size comes from the model's shape, not from the GPU: the compile-time example of the embedding table (1,130 MiB; the copy of [A hidden 1 GB copy at compile time](../../upstream/pytorch/embedding-autotune-copy)), the compile-time examples of 8,192 rows (800 MiB) and the MLP intermediate at run time (736 MiB). On A10G, L4 and RTX PRO 4500, the individuals found lowered the same three peaks, each GPU with different code, to the same depth: 370-440 MiB. For the table: the embedding as an ATen fallback, which has no tuning example (A10G; the same factor as in [the version report](../pytorch-2-13-to-2-16)), a one-row example (L4; the fix of [A hidden 1 GB copy at compile time](../../upstream/pytorch/embedding-autotune-copy)), a small example (RTX PRO 4500). Memory savings carry over from GPU to GPU.

**2. How memory becomes throughput.** With 2,112 tokens of KV cache per request, stock fits 11 requests on every GPU (25,216-25,280 tokens). vLLM admits a 12th because its 2,048-token prompt fits, then preempts it again and again: 52-60 preemptions and 909-910 scheduler steps per generation on all four. The best individuals give 13 or 14 requests room: 0 preemptions and 784 or 780 steps, 14% fewer, on all four. W(n), stock code timed over the scheduler steps of a measured run with n running against stock's own steps, agrees within 1% across the GPUs: x1.089-1.098 for 14 requests on all four, x1.088-1.096 for 13. It is a property of the workload and the scheduler, not of the GPU. An end-to-end run of stock code with the KV cache fixed is experiment 1 of [`../throughput-gain/`](../throughput-gain/). Whether a run preempts follows one rule on all four GPUs, without exception in the 56 runs of 2026-12-22: it preempts when its KV cache is between n x 2,048 and n x 2,112 tokens (n = requests running), room for the prompts of n requests but not for their outputs. It is the same trap as the run 64 tokens short of a 13th request in [Can changes outside the compiler beat the best compiled code?](../where-the-time-goes), section 5.

The preemption rule disappears when a request is admitted only if its output also fits. With that reservation and vLLM's CUDA graph estimate turned off, a combination of five changes outside the compiler ran 14 requests with 0 preemptions on L4, L40S, RTX PRO 4500 and A10G and beat the best code of each GPU: [Can changes outside the compiler beat the best compiled code?](../where-the-time-goes).

**3. Where time is saved.** On every GPU the main time saving is in the decode matrix multiplies with 16 rows. They read all weights once per step, so memory bandwidth sets their time.

## Different by GPU, and why

| | A10G | L4 | L40S | RTX PRO 4500 |
|---|---|---|---|---|
| Architecture | Ampere | Ada Lovelace | Ada Lovelace | Blackwell |
| SMs | 80 | 58 | 142 | 82 |
| Memory bandwidth | 600 GB/s | 300 GB/s | 864 GB/s | 800 GB/s |
| SM clock in the runs | 1,590 MHz | 900 MHz (72 W) | 1,200 MHz | 682-697 MHz (165 W) |
| SM cycles per byte of bandwidth | 0.21 | 0.17 | 0.20 | 0.07 |
| What made decode faster | split-K for up to 16 rows (as in [the version report](../pytorch-2-13-to-2-16)), best means per shape | streaming small-M GEMM, activations kept in L2 | matrix-vector kernel tuned per shape at build time | matrix-multiply algorithm chosen per shape at build time |
| Decode fragments vs. stock | -14 to -15% | -3.5 to -4.5% | -12 to -14.5% | -4 to -6% |

**4. The decode gain follows the SM count.** A 16-row matrix multiply has few output tiles. The more SMs a GPU has, the more of them stock code leaves idle, and the more there is to gain by splitting the work along K or by tuning the tile per shape. The gain is largest on L40S (142 SMs, -3.6%) and smallest on L4 (58 SMs, -1.1%), which also has the least bandwidth per SM (5.2 GB/s), so stock code comes closest to keeping its SMs busy.

**5. L2 decides whether keeping activations on chip pays.** Keeping decode activations in L2 (F002) helped on L4. On A10G it was slower: Ampere's L2 is several times smaller than Ada's and Blackwell's.

**6. A low clock makes compute and launches count.** RTX PRO 4500 ran at 682-697 MHz under its 165 W limit: 0.07 SM cycles per byte against 0.17-0.21 on the others. Only there did fusing the normalization shorten prefill (-1.5 to -2.3%). There too, the memory changes cost the most speed (+2.5 to +2.9 points against at most +1.2 elsewhere): splitting the MLP into chunks adds launches and smaller matrix multiplies, which weigh more where compute is scarce.

**7. The cost of more requests per step differs.** The steps fell by 14% everywhere; the time per step rose by 1.1% on A10G, 4.7% on L4, 4.8% on L40S and 3.0% on RTX PRO 4500. That is why A10G gained the most throughput (+14.68%) and L4 the least (+10.87%). The time-only experiment of [`../throughput-gain/`](../throughput-gain/) separates how much of this is the code and how much the extra requests.

## What four GPUs show that one could not

1. **Share memory knowledge as is.** The peaks are the same on every GPU, and the same mechanisms reach the same depth on different GPUs. Each GPU reached the band that pays: 13 requests running on A10G and L4, 14 on L40S and RTX PRO 4500, with no preemption. On L40S the band was reached by compile-time changes: the one-row example of the embedding table ([A hidden 1 GB copy at compile time](../../upstream/pytorch/embedding-autotune-copy)) and no tuning on examples while compiling (the same setting as in [Can changes outside the compiler beat the best compiled code?](../where-the-time-goes), section 5).
2. **Combining the four GPUs' memory knowledge leaves room.** The next band that pays is 15 requests: 156 requests in 11 rounds instead of 12, on L4 W(15) = x1.121 against x1.095 for 14 (+2.4%), from the steps of a run with 15 running. It needs 31,680 tokens of KV cache. At 128 KiB per token, L40S is 1,440 tokens (180 MiB) short, RTX PRO 4500 800 tokens (100 MiB), L4 2,896 tokens (362 MiB), A10G 3,280 tokens (410 MiB). On L40S the largest peak of the code found is still 1,006 MiB, against 370-440 MiB on the other three; their table and MLP mechanisms do not depend on the hardware. Not measured yet: how much speed these changes cost on L40S.
3. **Share time knowledge as a method, not a setting.** The winning decode kernel differs on every GPU and follows the SM count, the L2 and the clock. What carried over is the method: measure each shape on the target GPU at build time. On three of the four GPUs the best code chose its matrix multiply per shape this way.
4. **Count memory in requests.** On every GPU the same steps: ending the preemptions of 12 requests is worth about 7-8%, a 13th request (12 rounds of 156 instead of 13) about 1.8% more, a 14th only 0.1% (still 12 rounds). A saving pays when it crosses a band, and a small loss that falls into the preemption zone costs the whole gain.
5. **Choose the best per GPU, including how it is compiled.** On L4 the best code ran +2.4% as found (64 preemptions) and +10.9% with the compile-time memory change of form A. On RTX PRO 4500 the best code ran best as found (+13.25%); form A lowered its KV cache into the preemption zone (+6.9%).

## Conditions

Same model, software and workload on every GPU: 156 requests submitted at once, 2,048 input and 64 output tokens each, greedy, prefix caching off, bf16, one process per run, SM clock and power limit fixed per GPU. `gpu_memory_utilization` was set per GPU so that stock gets the same KV cache, 3.08-3.09 GiB, on all four: 0.9 (the default) on A10G and L4, 0.4478 on L40S and 0.6335 on RTX PRO 4500. The larger GPUs are therefore run as tight as the 24 GB ones, as when they serve a larger model, longer contexts or several replicas.

## Files

| File | Content |
|---|---|
| `compare.py` | recomputes the tables above from the data of each GPU cell, writes `summary.csv` |
| `summary.csv` | per GPU: exploration results, stock and best end-to-end run, KV cache, running requests, preemptions, steps, time per step |
| `gpu_specs.csv` | SMs, bandwidth, power and the clock of the runs, with sources |
| `factors_by_gpu.csv` | the memory peak or time part each GPU's best code changed, and how |

Each GPU's sources, runs and steps: [A10G](../../llm-inference/llama-3.1-8b-instruct__torch-2.13/g5_a10g) · [L4](../../llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4) · [L40S](../../llm-inference/llama-3.1-8b-instruct__torch-2.13/g6e_l40s) · [RTX PRO 4500](../../llm-inference/llama-3.1-8b-instruct__torch-2.13/g7_rtxpro4500). W(n) and the controlled experiments for throughput: [`../throughput-gain/`](../throughput-gain/).
