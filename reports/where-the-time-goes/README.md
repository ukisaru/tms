# Outside the compiler: what else decides LLM serving time

Report page: https://tugw.jp/reports/where-the-time-goes/

TMS explores how PyTorch compiles a model and finds faster or leaner code for each GPU. Part of the serving time is decided elsewhere: by how vLLM sizes its KV cache, which requests it admits, and which kernels it uses outside the compiled graph.

| The best code | Outside the compiler | And |
|---|---|---|
| **Gained through fewer steps.** Its kernels on the same steps were as fast as stock or slower: +0.2% to +2.4% on the three GPUs with a record. | **Memory, admission and decode kernels beat it.** The same fewer steps, with faster kernels: −0.61% to −3.89% against the best code on four GPUs. | **Faster kernels still count.** Decode kernel tuning alone: −2.8% on A10G, −1.7% on RTX PRO 4500 on the same steps; little on L4. |

![Time against stock split into fewer steps and kernels on the same steps, best code and the five changes, four GPUs](figures/split.svg)

Time against stock, split into two parts: fewer scheduler steps, and the kernels on the same steps. Kernels: measured on A10G (runs with identical steps), estimated on L40S, RTX PRO 4500 and L4 from stock runs with different schedules (within about 0.2% where checked). Fewer steps = total ÷ kernels. The best code has no scheduler record on L4. The best code and the five changes were not combined. Numbers: [`admit-to-finish/analysis/why.py`](admit-to-finish/analysis/why.py).

The best code found by exploring the compiler beat stock with fewer steps; on the same steps its kernels were as fast as stock or slower. Five changes around vLLM reached the same fewer steps through memory and admission and made the decode kernels faster, and beat the best code on all four GPUs. Faster kernels still pay: tuning the decode kernels alone cut 2.8% on A10G, and a code-generation change for decode cut 1.49% on PyTorch 2.16 ([PyTorch #210220](https://github.com/pytorch/pytorch/issues/210220)).

## Two cases

- **Case 1. Faster steps or fewer steps** (A10G, December 16–17): [below](#case-1-faster-steps-or-fewer-steps), configurations and runs in this folder. Already reported: [vLLM RFC #68546](https://github.com/vllm-project/vllm/issues/68546), [PyTorch #210220](https://github.com/pytorch/pytorch/issues/210220).
- **Case 2. Admit to finish + tuned decode: use all the memory, admit only what can finish, tune the decode kernels** (four GPUs, December 22–23): [below](#case-2-admit-to-finish--tuned-decode), everything to repeat the comparison in [`admit-to-finish/`](admit-to-finish/). New; factors [F011](../../factors/F011_decode_size_autotune.md)–[F015](../../factors/F015_reserve_output_at_admission.md).

## Case 2. Admit to finish + tuned decode

One idea in two halves. **Memory and admission:** give the KV cache all the memory vLLM reserves by estimate, and admit a request only when its whole output will fit, so every admitted request finishes without preemption and as many run at once as the memory allows. **Decode kernels:** pick, on each GPU, the fastest kernels for the small shapes that run in every decode step.

![Serving time is steps times time per step; which change acts on which](figures/where.svg)

| Half | Factor | Change | Where the change is |
|---|---|---|---|
| decode kernels | [F011](../../factors/F011_decode_size_autotune.md) | autotune at decode sizes | vLLM setting that runs Inductor's autotune |
| decode kernels | [F012](../../factors/F012_attention_by_step.md) | attention by step | vLLM's choice of attention kernel (similar routing: vLLM PR #74362) |
| decode kernels | [F013](../../factors/F013_lm_head_triton.md) | lm_head in Triton | a kernel outside vLLM |
| memory | [F014](../../factors/F014_no_cudagraph_estimate.md) | no CUDA graph estimate | vLLM setting, not on by default |
| admission | [F015](../../factors/F015_reserve_output_at_admission.md) | reserve the output at admission | vLLM scheduler (similar mechanism: vLLM PR #66680) |

PyTorch 2.13.0, vLLM 0.31.0, Llama-3.1-8B-Instruct, median of 9 timings (3 runs × 3). Only the first output token of every request was compared with stock.

| | L4 | L40S | RTX PRO 4500 | A10G |
|---|---|---|---|---|
| stock | 158.04 s | 57.08 s | 138.18 s | 113.60 s |
| best code found by TMS | 146.86 s | 54.55 s | 129.77 s | 112.10 s |
| **the five changes** | **145.97 s** | **52.43 s** | **127.53 s** | **108.95 s** |
| the five changes vs. best code | **−0.61%** | **−3.89%** | **−1.73%** | **−2.81%** |

All 9 timings of the five changes were shorter than all 9 of the best code on every GPU. Why, change by change, the configurations, the patches, the runner, every run and the raw outputs: [`admit-to-finish/`](admit-to-finish/).

## Case 1. Faster steps or fewer steps

The end-to-end time of a batch in vLLM is the number of scheduler steps times the time per step. How many requests run at once, which the KV cache memory decides, sets the number of steps. The kernels set the time per step. Splitting each measurement this way shows which of the two a change actually moved.

## Results (PyTorch 2.13.0, vLLM 0.31.0, NVIDIA A10G, Llama-3.1-8B-Instruct)

| Configuration | Runs (timings) | Time, median | vs. stock | KV cache | Max running | Scheduler steps | Time per step vs. stock | First tokens equal to stock |
|---|---|---|---|---|---|---|---|---|
| stock | 3 (9) | 113.602 s | — | 27,456 tokens | 13 | 3,224 | — | 156/156 |
| decode_size_autotune | 3 (9) | 110.437 s | −2.79% | 27,456 tokens | 13 | 3,224 | −2.8% | 156/156 |
| autotune_everywhere | 1 (3) | 132.126 s | +16.3% | 25,312 tokens | 12 | 3,612 | +3.8% | 152/156 |
| lm_head_triton | 3 (9) | 113.557 s | −0.04% | 27,456 tokens | 13 | 3,224 | −0.04% | 156/156 |
| fewer_cudagraph_sizes | 1 (3) | 111.898 s | −1.50% | 30,416 tokens | 14 | 3,160 | +0.5% | 156/156 |
| kv_cache_fp8 | 3 (9) | 96.132 s | −15.4% | 49,248 tokens | 23 | 1,880 | +45% | 150/156 |

- Scheduler steps are counted over the whole run: the warm-up generate, the 3 timed generates and a final 1-token pass. Every configuration has the same structure, so the ratio of steps is the ratio per generate. Time per step vs. stock = (time ratio) / (steps ratio).
- `decode_size_autotune` and `lm_head_triton`: all 9 timings are shorter than all 9 timings of stock.
- Per-run values: [`results/runs.csv`](results/runs.csv).

## Configurations

Each file in [`configs/`](configs/) is the set of extra `LLM()` arguments.

| File | Change |
|---|---|
| `stock.json` | none (prefix caching off, as in every configuration) |
| `decode_size_autotune.json` | `compile_sizes=[8, 16]`: compile the decode batch sizes separately; vLLM 0.31.0 applies max-autotune and coordinate-descent tuning to single-size compiles |
| `autotune_everywhere.json` | max-autotune and coordinate-descent tuning for the whole dynamic-shape graph |
| `fewer_cudagraph_sizes.json` | capture CUDA graphs only for sizes 1, 2, 4, 8, 16 |
| `kv_cache_fp8.json` | KV cache in fp8 (vLLM switches the attention backend to FlashInfer). FlashInfer compiles at start-up: set `CUDA_HOME` to a CUDA toolkit whose headers match its compiler |

`lm_head_triton` replaces the lm_head matrix multiply (M 12–16 × K 4,096 → N 128,256) with a Triton kernel (BLOCK_N 64, BLOCK_K 128, 4 warps, 5 stages). That kernel alone took 2,089–2,097 µs against 2,179–2,185 µs for cuBLAS (−4.0 to −4.3%). The code that swaps it into vLLM is not in this folder.

## Run it yourself

Conditions, environment and the runner are shared with the other studies on A10G: [`../../upstream/common/g5-a10g/`](../../upstream/common/g5-a10g/).

```
python ../../upstream/common/g5-a10g/run_vllm.py --model <Llama-3.1-8B-Instruct> --kw "$(cat configs/stock.json)" --out stock_1.json
python ../../upstream/common/g5-a10g/run_vllm.py --model <Llama-3.1-8B-Instruct> --kw "$(cat configs/decode_size_autotune.json)" --out decode_1.json
```

Use a fresh process for every run, lock the SM clock (1,590 MHz on A10G) before each, and alternate the configurations.

## PyTorch 2.16

With PyTorch 2.16.0 and vLLM 0.35.0 (`NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=65536`, extensible KV cache off), `decode_size_autotune` lowered the KV cache from 3.49 to 3.35 GiB, because the extra compilations raise the memory peak that vLLM measures at start-up. The run crossed the concurrency step: 68 preemptions and 118.99 s against 111.94 s for stock (a single run of this configuration).
