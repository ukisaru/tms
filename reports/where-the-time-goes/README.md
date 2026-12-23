# Can changes outside the compiler beat the best compiled code?

Report page: https://tugw.jp/reports/where-the-time-goes/

TMS explores how PyTorch compiles the model. Part of the serving time is decided outside the compiler: how vLLM sizes its KV cache, which requests it admits, and which kernels it uses outside the compiled graph. This folder holds what a third party needs to repeat the comparison of five such changes with stock vLLM on four GPUs. The best code TMS found for each GPU is not here; its runs are in the tables for comparison.

## Answer

PyTorch 2.13.0, vLLM 0.31.0, Llama-3.1-8B-Instruct, median of 9 timings (3 runs × 3).

| | L4 | L40S | RTX PRO 4500 | A10G |
|---|---|---|---|---|
| stock | 158.04 s | 57.08 s | 138.18 s | 113.60 s |
| best code found by TMS | 146.86 s (−7.07%) | 54.55 s (−4.42%) | 129.77 s (−6.09%) | 112.10 s (−1.32%) |
| **outside_the_compiler** | **145.97 s (−7.64%)** | **52.43 s (−8.14%)** | **127.53 s (−7.71%)** | **108.95 s (−4.09%)** |
| outside_the_compiler vs. best code | **−0.61%** | **−3.89%** | **−1.73%** | **−2.81%** |
| first tokens equal to stock (best code / outside) | — / 143 of 143 | 153 / 156 of 156 | 154 / 156 of 156 | 151 / 156 of 156 |

All 9 timings of `outside_the_compiler` are shorter than all 9 of the best code on every GPU. Answers were checked by the first output token of every request only (a 1-token pass after the timings); later tokens were not compared. A10G was measured on December 16–17, the other three on December 22–23.

## Why

End-to-end time = scheduler steps × time per step.

| steps per generation, running, preemptions | L4 | L40S | RTX PRO 4500 | A10G |
|---|---|---|---|---|
| stock | 788, 13, 52 | 854, 13, 56 | 858, 13, 48 | 806, 13, 4 |
| best code | not recorded | 790, 14, 0 | 794, 13, 0 | 790, 14, 0 |
| outside_the_compiler | 724, 14, 0 | 790, 14, 0 | 790, 14, 0 | 790, 14, 0 |
| kernels vs. stock kernels on the same steps: best code | — | ≈ +2.4% | ≈ +0.3 to +0.5% | +0.18% |
| kernels vs. stock kernels on the same steps: outside_the_compiler | ≈ −0.8% | ≈ −1.6% | ≈ −0.6 to −1.3% | −2.64% |

1. **Same steps as the best code.** Stock's KV cache has room for the prompts of one more request than it can finish (a run preempts when its KV cache is between n × 2,048 and n × 2,112 tokens, n requests running). Turning off vLLM's CUDA graph estimate adds about 0.4 GiB of KV cache; reserving the output at admission means a request is admitted only if it can finish. Together: 14 running, 0 preemptions, on every GPU. More memory alone is slower: on A10G, the estimate off without the reservation admitted 15 requests into 30,976 tokens (prompts 30,720, outputs 31,680) and preempted 44 times, +3.68%.
2. **Faster kernels than the best code.** On the same steps, the kernels of the combination are faster than stock and those of the best code are not (A10G and L40S: identical steps, so the difference is all kernel time). The best code had gained against stock by memory.
3. **Why it differs by GPU.** Autotuning at decode sizes replaces cuBLAS for the 16-row matrix multiplies by tuned Triton kernels ([`results/decode_gemm_autotune.csv`](results/decode_gemm_autotune.csv)): −5.8 to −14.6% per GEMM on A10G, −5.2 to −8.9% on RTX PRO 4500, −1.2 to −9.4% on L40S (−1.2% on gate/up, more than half of the weights). On L4, Inductor logs `Not enough SMs to use max_autotune_gemm mode` and does not tune, so the change does nothing there. The decode attention kernel (Triton instead of FlashAttention) was faster on RTX PRO 4500 (−1.4%) and slower on L4 (+0.23%).

The "same steps" rows: A10G compares runs with exactly the same steps (`cudagraph_estimate_off_reserve_output`, stock kernels, 111.91 s). On L4, L40S and RTX PRO 4500 (≈), stock runs with different KV cache sizes give the time of stock kernels per prompt token and per decode step; that predicts stock kernels on any other schedule (on L40S and RTX PRO 4500, where a third stock schedule was measured, within about 0.2%). [`analysis/why.py`](analysis/why.py) prints every number above.

## The five changes

| Configuration part | How |
|---|---|
| autotune at decode sizes | `compilation_config={"compile_sizes": [8, 16]}` |
| attention by step | `attention_config={"backend": "TRITON_ATTN"}` and `ATTENTION_PREFILL_FLASH=1`: steps with a prefill call FlashAttention on the same KV cache, decode stays on Triton |
| lm_head in Triton | `LM_HEAD_TRITON=64,128,4,5`: Triton matrix multiply for up to 16 rows |
| no CUDA graph estimate | `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` (vLLM's own variable) |
| reserve the output at admission | `RESERVE_OUTPUT_AT_ADMISSION=1`: blocks for the new request's output and for the remaining outputs of the running requests must be free |

[`code/serving_patches.py`](code/serving_patches.py) holds the three patches; [`configs/four_gpus/`](configs/four_gpus/) the `LLM()` arguments (`.json`) and environment (`.env`) of every configuration.

The patches in `serving_patches.py` are the code of the measured runs, moved into one module with public variable names. The module itself has not been run on a GPU yet; it records which patches it applied (`patches` in the output) and how often the reservation refused a request (`patch_stats`).

## Run it yourself

1. One GPU: AWS g5.4xlarge (A10G), g6.4xlarge (L4), g6e.4xlarge (L40S) or g7.4xlarge (RTX PRO 4500), us-east-1, Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04).
2. torch 2.13.0+cu130, Triton 3.7.1, vLLM 0.31.0: [`../../upstream/common/g5-a10g/env/torch-2.13_vllm-0.31.0/`](../../upstream/common/g5-a10g/env/torch-2.13_vllm-0.31.0/).
3. For each configuration, in a fresh process, with the SM clock locked (1,590 / 900 / 1,200 / 720 MHz):

```
cd code
source ../configs/four_gpus/outside_the_compiler.env      # only for configurations with an .env
python run_case.py --model <Llama-3.1-8B-Instruct> --kw "$(cat ../configs/four_gpus/outside_the_compiler.json)" \
    --requests 156 --gpu-memory-utilization 0.4478 --out outside_the_compiler_1.json
```

| GPU | `--requests` | `--gpu-memory-utilization` |
|---|---|---|
| A10G | 156 | 0.9 |
| L4 | 143 | 0.9 |
| L40S | 156 | 0.4478 |
| RTX PRO 4500 | 156 | 0.6335 |

4. 3 runs per configuration, configurations alternated in 3 rounds. A configuration is faster when all 9 of its timings are shorter than all 9 of the other.

The first run on a machine compiles with an empty Inductor cache and gets about 0.25 GiB less KV cache than later runs (vLLM's compile cache is off, Inductor's is not). That moves stock across the preemption zones: L4 stock 150.53 s in its first run (25,344 tokens, 4 preemptions) and 158.04 s later (27,408 tokens, 52). Keep the order of the rounds, or clear `/tmp/torchinductor_$USER` before every run if you want every run cold.

## Results

| File | Content |
|---|---|
| [`results/four_gpus_runs.csv`](results/four_gpus_runs.csv) | every run on four GPUs (December 22–23): times, KV cache blocks, scheduler steps, preemptions, max running, prompt tokens computed, decode-only steps, first tokens equal to the first stock run. `stock_on_the_TMS_runner`: stock kernels run with the exploration's measuring tool (the runner of the best code) |
| [`results/runs.csv`](results/runs.csv) | the A10G runs of December 16–17 (below) |
| [`results/decode_gemm_autotune.csv`](results/decode_gemm_autotune.csv) | the 16-row decode matrix multiplies: best Triton kernel and cuBLAS, from the start-up logs of the first `decode_size_autotune` run |

Also on A10G (December 22–23): adding 8,192 to `compile_sizes` raised the start-up peak by 0.13 GiB; the first run got 25,232 tokens and 52 preemptions (119.41 s). With the KV cache fixed (`kv_cache_memory_bytes` 3,447,717,888 for both), it was 0.20% faster than `[8, 16]`, with 152 of 156 first tokens equal to stock.

## A10G, change by change (December 16–17)

| Configuration | Runs (timings) | Time, median | vs. stock | KV cache | Max running | Scheduler steps | Time per step vs. stock | First tokens equal to stock |
|---|---|---|---|---|---|---|---|---|
| stock | 3 (9) | 113.602 s | — | 27,456 tokens | 13 | 3,224 | — | 156/156 |
| decode_size_autotune | 3 (9) | 110.437 s | −2.79% | 27,456 tokens | 13 | 3,224 | −2.8% | 156/156 |
| autotune_everywhere | 1 (3) | 132.126 s | +16.3% | 25,312 tokens | 12 | 3,612 | +3.8% | 152/156 |
| lm_head_triton | 3 (9) | 113.557 s | −0.04% | 27,456 tokens | 13 | 3,224 | −0.04% | 156/156 |
| fewer_cudagraph_sizes | 1 (3) | 111.898 s | −1.50% | 30,416 tokens | 14 | 3,160 | +0.5% | 156/156 |
| cudagraph_estimate_off | 3 (9) | 117.778 s | +3.68% | 30,976 tokens | 15 | 3,160 | +5.8% | 156/156 |
| cudagraph_estimate_off_reserve_output | 3 (9) | 111.906 s | −1.49% | 30,976 tokens | 14 | 3,160 | +0.5% | 156/156 |
| outside_the_compiler | 3 (9) | 108.951 s | −4.09% | 30,976 tokens | 14 | 3,160 | −2.2% | 156/156 |
| best_code_found_by_TMS | 3 (9) | 112.104 s | −1.32% | — | 14 | 3,160 | +0.7% | 151/156 |
| kv_cache_fp8 | 3 (9) | 96.132 s | −15.4% | 49,248 tokens | 23 | 1,880 | +45% | 150/156 |

- Scheduler steps are counted over the whole run: the warm-up generate, the 3 timed generates and a final 1-token pass. Time per step vs. stock = (time ratio) / (steps ratio).
- `cudagraph_estimate_off`: the same steps as with the reservation, but 44 preemptions; every preempted request computes its prompt again.
- Configurations without patches are in [`configs/`](configs/) and run with the shared A10G runner [`../../upstream/common/g5-a10g/run_vllm.py`](../../upstream/common/g5-a10g/run_vllm.py). `lm_head_triton`, `cudagraph_estimate_off`, `cudagraph_estimate_off_reserve_output` and `outside_the_compiler` are in [`configs/four_gpus/`](configs/four_gpus/) and run with `code/run_case.py`, the same runner with the patches and the GPU options.

## PyTorch 2.16

With PyTorch 2.16.0 and vLLM 0.35.0 (`NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=65536`, extensible KV cache off), `decode_size_autotune` lowered the KV cache from 3.49 to 3.35 GiB, because the extra compilations raise the memory peak that vLLM measures at start-up. The run crossed the concurrency step: 68 preemptions and 118.99 s against 111.94 s for stock (a single run of this configuration).
