# Admit to finish + tuned decode: use all the memory, admit only what can finish, tune the decode kernels

Case 2 of the report *Outside the compiler*: https://tugw.jp/reports/where-the-time-goes/#case2 (Case 1, *Faster steps or fewer steps*, is in [the parent folder](../)).

**What it means.** One idea in two halves.
- **Memory and admission:** give the KV cache all the memory vLLM reserves by estimate, and admit a request only when its whole output will fit. Every admitted request finishes without preemption, and as many run at once as the memory allows.
- **Decode kernels:** pick, on each GPU, the fastest kernels for the small shapes that run in every decode step.

Five changes carry it out: autotune at decode sizes ([F011](../../../factors/F011_decode_size_autotune.md)), attention by step ([F012](../../../factors/F012_attention_by_step.md)), lm_head in Triton ([F013](../../../factors/F013_lm_head_triton.md)), no CUDA graph estimate ([F014](../../../factors/F014_no_cudagraph_estimate.md)), reserve the output at admission ([F015](../../../factors/F015_reserve_output_at_admission.md)).

TMS explores how PyTorch compiles the model. Part of the serving time is decided outside the compiler: how vLLM sizes its KV cache, which requests it admits, and which kernels it uses outside the compiled graph. This folder holds what a third party needs to repeat the comparison of the five changes with stock vLLM on four GPUs. The best code TMS found for each GPU is not here; its runs are in the tables for comparison.

## Answer

PyTorch 2.13.0, vLLM 0.31.0, Llama-3.1-8B-Instruct, median of 9 timings (3 runs × 3).

| | L4 | L40S | RTX PRO 4500 | A10G |
|---|---|---|---|---|
| stock | 158.04 s | 57.08 s | 138.18 s | 113.60 s |
| best code found by TMS | 146.86 s (−7.07%) | 54.55 s (−4.42%) | 129.77 s (−6.09%) | 112.10 s (−1.32%) |
| **admit_to_finish_tuned_decode** | **145.97 s (−7.64%)** | **52.43 s (−8.14%)** | **127.53 s (−7.71%)** | **108.95 s (−4.09%)** |
| admit_to_finish_tuned_decode vs. best code | **−0.61%** | **−3.89%** | **−1.73%** | **−2.81%** |
| first tokens equal to stock (best code / admit_to_finish_tuned_decode) | — / 143 of 143 | 153 / 156 of 156 | 154 / 156 of 156 | 151 / 156 of 156 |

All 9 timings of `admit_to_finish_tuned_decode` are shorter than all 9 of the best code on every GPU. Answers were checked by the first output token of every request only; later tokens were not compared. A10G was measured on December 16–17, the other three on December 22–23.

## Why

End-to-end time = scheduler steps × time per step.

| steps per generation, running, preemptions | L4 | L40S | RTX PRO 4500 | A10G |
|---|---|---|---|---|
| stock | 788, 13, 52 | 854, 13, 56 | 858, 13, 48 | 806, 13, 4 |
| best code | not recorded | 790, 14, 0 | 794, 13, 0 | 790, 14, 0 |
| admit_to_finish_tuned_decode | 724, 14, 0 | 790, 14, 0 | 790, 14, 0 | 790, 14, 0 |
| kernels vs. stock kernels on the same steps: best code | — | ≈ +2.4% | ≈ +0.3 to +0.5% | +0.18% |
| kernels vs. stock kernels on the same steps: admit_to_finish_tuned_decode | ≈ −0.8% | ≈ −1.6% | ≈ −0.6 to −1.3% | −2.64% |

1. **Same steps as the best code.** Stock's KV cache has room for the prompts of one more request than it can finish (a run preempts when its KV cache is between n × 2,048 and n × 2,112 tokens, n requests running). Turning off vLLM's CUDA graph estimate adds about 0.4 GiB of KV cache; reserving the output at admission means a request is admitted only if it can finish. Together: 14 running, 0 preemptions, on every GPU. More memory alone is slower: on A10G, the estimate off without the reservation admitted 15 requests into 30,976 tokens (prompts 30,720, outputs 31,680) and preempted 44 times, +3.68%.
2. **Faster kernels than the best code.** On the same steps, the kernels of the combination are faster than stock and those of the best code are not (A10G and L40S: identical steps, so the difference is all kernel time). The best code had gained against stock by memory.
3. **Why it differs by GPU.** Autotuning at decode sizes replaces cuBLAS for the 16-row matrix multiplies by tuned Triton kernels ([`results/decode_gemm_autotune.csv`](results/decode_gemm_autotune.csv)): −5.8 to −14.6% per GEMM on A10G, −5.2 to −8.9% on RTX PRO 4500, −1.2 to −9.4% on L40S (−1.2% on gate/up, more than half of the weights). On L4, Inductor logs `Not enough SMs to use max_autotune_gemm mode` and does not tune, so the change does nothing there. The decode attention kernel (Triton instead of FlashAttention) was faster on RTX PRO 4500 (−1.4%) and slower on L4 (+0.23%).

The "same steps" rows: A10G compares runs with exactly the same steps (`no_cudagraph_estimate_reserve_output`, stock kernels, 111.91 s). On L4, L40S and RTX PRO 4500 (≈), stock runs with different KV cache sizes give the time of stock kernels per prompt token and per decode step; that predicts stock kernels on any other schedule (on L40S and RTX PRO 4500, where a third stock schedule was measured, within about 0.2%). [`analysis/why.py`](analysis/why.py) prints every number above.

## The five changes

| Half | Change | How |
|---|---|---|
| decode kernels | autotune at decode sizes | `compilation_config={"compile_sizes": [8, 16]}` |
| decode kernels | attention by step | `attention_config={"backend": "TRITON_ATTN"}` and `ATTENTION_PREFILL_FLASH=1`: steps with a prefill call FlashAttention on the same KV cache, decode stays on Triton |
| decode kernels | lm_head in Triton | `LM_HEAD_TRITON=64,128,4,5`: Triton matrix multiply for up to 16 rows |
| memory | no CUDA graph estimate | `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` (vLLM's own variable) |
| admission | reserve the output at admission | `RESERVE_OUTPUT_AT_ADMISSION=1`: blocks for the new request's output and for the remaining outputs of the running requests must be free |

[`code/serving_patches.py`](code/serving_patches.py) holds the three patches; [`configs/`](configs/) the `LLM()` arguments (`.json`) and environment (`.env`) of every configuration.

## Run it yourself

What you need besides this folder: one GPU and the model weights.

1. One GPU: AWS g5.4xlarge (A10G), g6.4xlarge (L4), g6e.4xlarge (L40S) or g7.4xlarge (RTX PRO 4500), us-east-1, Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04), NVIDIA driver 595.112.07.
2. Python 3.12 with torch 2.13.0+cu130, Triton 3.7.1 and vLLM 0.31.0, exactly as in [`pip_freeze.txt`](../../../upstream/common/g5-a10g/env/torch-2.13_vllm-0.31.0/pip_freeze.txt) ([`collect_env.txt`](../../../upstream/common/g5-a10g/env/torch-2.13_vllm-0.31.0/collect_env.txt)). All four machines had the same versions. We set `CUDA_HOME` to the CUDA 13 toolkit of the pip wheels (`<venv>/lib/python3.12/site-packages/nvidia/cu13`) and put its `bin` on `PATH`.
3. Model: [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) from Hugging Face, in a local directory. We did not record the revision. Check yours with the first output tokens of stock: [`results/stock_first_tokens.json`](results/stock_first_tokens.json) (the same on all four GPUs).
4. All runs of one GPU, in our order (configurations alternated in 3 rounds, a fresh process and a locked SM clock for every run):

```
cd code
bash run_all.sh <a10g|l4|l40s|rtxpro4500> /path/to/Llama-3.1-8B-Instruct out
python ../analysis/collect.py "RTX PRO 4500" out > my_runs.csv
python ../analysis/why.py my_runs.csv
```

`run_all.sh` sets, per GPU:

| GPU | SM clock (`nvidia-smi -lgc`) | `--requests` | `--gpu-memory-utilization` |
|---|---|---|---|
| A10G | 1,590 MHz | 156 | 0.9 |
| L4 | 900 MHz | 143 | 0.9 |
| L40S | 1,200 MHz | 156 | 0.4478 |
| RTX PRO 4500 | 727 MHz requested, reads 720 MHz | 156 | 0.6335 |

One run by hand:

```
cd code
source ../configs/admit_to_finish_tuned_decode.env      # only for configurations with an .env
python run_case.py --model /path/to/Llama-3.1-8B-Instruct --kw "$(cat ../configs/admit_to_finish_tuned_decode.json)" \
    --requests 156 --gpu-memory-utilization 0.4478 --out admit_to_finish_tuned_decode_r0.json
```

`run_case.py` sets `VLLM_ENABLE_V1_MULTIPROCESSING=0` (the scheduler runs in the same process, so it can be counted and patched), `VLLM_DISABLE_COMPILE_CACHE=1`, `TORCHINDUCTOR_COMPILE_THREADS=1` and `VLLM_USE_FLASHINFER_SAMPLER=0`, as in our runs. A configuration is faster when all 9 of its timings are shorter than all 9 of the other, decided before measuring.

`analysis/why.py` needs stock runs with at least two different schedules to estimate the kernels on the same steps. The first run on a machine compiles with an empty Inductor cache and gets about 0.25 GiB less KV cache than later runs (vLLM's compile cache is off, Inductor's is not), which gives the second schedule. That also moves stock across the preemption zones: L4 stock 150.53 s in its first run (25,344 tokens, 4 preemptions) and 158.04 s later (27,408 tokens, 52). Keep the order of the rounds.

`run_case.py` and `serving_patches.py` are the code of the measured runs with public names, moved into two files. These two files themselves have not been run on a GPU yet; `run_case.py` records which patches it applied (`patches`) and how often the reservation refused a request (`patch_stats`). We checked `collect.py` and `why.py` on our own runs written in the `run_case.py` format.

## Results

| File | Content |
|---|---|
| [`results/four_gpus_runs.csv`](results/four_gpus_runs.csv) | every run on four GPUs (December 22–23): times, KV cache blocks, scheduler steps, preemptions, max running, prompt tokens computed, decode-only steps, first tokens equal to the first stock run. `stock_on_the_TMS_runner`: stock kernels run with the exploration's measuring tool (the runner of the best code) |
| [`results/a10g_runs.csv`](results/a10g_runs.csv) | the A10G runs of December 16–17 (below) |
| [`results/raw/`](results/raw/) | every run as measured, one folder per GPU and date: the vLLM log (`.log`: KV cache size, start-up memory, the autotune tables of `decode_size_autotune`), the scheduler record of every step (`.sched.json`: requests running and tokens scheduled per step, preemptions), the result (`.json`: the 3 times, KV cache blocks, first output token and its top-20 log-probabilities, patches applied, reservation counts) and `clocks.csv` (SM clock read before every run). File names: `<configuration>_r<position in the run order>`. The runs of the best code are not included |
| [`results/stock_first_tokens.json`](results/stock_first_tokens.json) | the first output token of every request in the first stock run of each GPU, to check your weights and workload |
| [`results/decode_gemm_autotune.csv`](results/decode_gemm_autotune.csv) | the 16-row decode matrix multiplies: best Triton kernel and cuBLAS, from the start-up logs of the first `decode_size_autotune` run |

Also on A10G (December 22–23): adding 8,192 to `compile_sizes` (`decode_size_autotune_with_8192`) raised the start-up peak by 0.13 GiB; the first run got 25,232 tokens and 52 preemptions (119.41 s). With the KV cache fixed (`..._fixed_kv`: `kv_cache_memory_bytes` 3,447,717,888), it was 0.20% faster than `[8, 16]`, with 152 of 156 first tokens equal to stock, so it is not one of the five changes.

## A10G, memory and admission step by step (December 16–17)

| Configuration | Runs (timings) | Time, median | vs. stock | KV cache | Max running | Preemptions per run | Scheduler steps | First tokens equal to stock |
|---|---|---|---|---|---|---|---|---|
| stock | 3 (9) | 113.602 s | — | 27,456 tokens | 13 | 4 | 3,224 | 156/156 |
| no_cudagraph_estimate | 3 (9) | 117.778 s | +3.68% | 30,976 tokens | 15 | 44 | 3,160 | 156/156 |
| no_cudagraph_estimate_reserve_output | 3 (9) | 111.906 s | −1.49% | 30,976 tokens | 14 | 0 | 3,160 | 156/156 |
| admit_to_finish_tuned_decode | 3 (9) | 108.951 s | −4.09% | 30,976 tokens | 14 | 0 | 3,160 | 156/156 |
| best_code_found_by_TMS | 3 (9) | 112.104 s | −1.32% | — | 14 | 0 | 3,160 | 151/156 |

- `no_cudagraph_estimate` alone: room for the prompts of 15 requests (30,720 tokens) but not their outputs (31,680); every preempted request computes its prompt again. With the reservation, 14 run and none is preempted.
- `no_cudagraph_estimate_reserve_output` and `admit_to_finish_tuned_decode` have the same steps, so −2.64% between them is kernel time (the three kernel changes).
- Per run: [`results/a10g_runs.csv`](results/a10g_runs.csv). Scheduler steps are counted over the whole run: the warm-up generate, the 3 timed generates and a final 1-token pass.
