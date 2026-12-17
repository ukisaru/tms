# nccl2 creates a communicator for every process group at creation time (torch 2.16.0)

Related: pytorch/pytorch#199957 (open), pytorch/pytorch#203904 (closed in favor of a vLLM-side fix), vllm-project/vllm#60751 (open, the vLLM-side fix).
Our comments with this data: [pytorch/pytorch#199957](https://github.com/pytorch/pytorch/issues/199957#issuecomment-7807206283), [vllm-project/vllm#60751](https://github.com/vllm-project/vllm/pull/60751#issuecomment-7807206908).

## What we observed

On the torch 2.16.0 release, the default `nccl` backend (nccl2) allocates GPU memory for a communicator at `init_process_group` and at every `new_group`, even on one GPU and even if the group never runs a collective. torch 2.13 allocates nothing until the first collective.

With vLLM 0.35.0 on one NVIDIA A10G, this costs 2.77 GiB during distributed initialization (0.49 GiB at `init_process_group`, 0.38 GiB for each of the six groups world, tp, dcp, pcp, pp, dp). vLLM 0.35.0 then cannot start with `gpu_memory_utilization=0.9`:

```
ValueError: Free memory on device cuda:0 (19.02/22.06 GiB) on startup is less than desired GPU memory utilization (0.9, 19.85 GiB).
```

`TORCH_DIST_USE_NCCL2=0`, suggested when #203904 was closed, did not help on the release wheel we used (the other suggestion, `ProcessGroupNCCL.Options(lazy_init=True)`, was not tested). Two NCCL environment variables together did:

| Setting (torch 2.16.0+cu132, NCCL 2.32.3) | GPU memory taken by `init_process_group` + one `new_group` + one `all_reduce` |
|---|---|
| default | 0.873 GiB |
| `TORCH_DIST_USE_NCCL2=0` | 0.873 GiB (no change) |
| backend `nccl-lazy` | 0.873 GiB (no change) |
| without HealthCheckHook and the flight recorder | 0.873 GiB (no change) |
| `NCCL_BUFFSIZE=65536` | 0.873 GiB (no change) |
| `NCCL_CUMEM_ENABLE=0` | 1.117 GiB (more) |
| `NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=65536` | **0.133 GiB** |

vLLM 0.35.0 distributed initialization on one GPU (free memory before → after):

| Setting | Taken |
|---|---|
| default | 2.768 GiB (21.808 → 19.040) |
| `NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=65536` | **0.172 GiB** (21.808 → 21.636) |
| `VLLM_DISTRIBUTED_USE_SPLIT_GROUP=1` | 5.043 GiB (21.808 → 16.765, 0.758 GiB per group) |

`NCCL_COMM_SPLIT_SHARE_RESOURCES=1`, mentioned in #199957, was not measured here.

Without vLLM (`probe_pg.py`, free GPU memory in GiB):

| Step | torch 2.13.0+cu130 (NCCL 2.29.7) | torch 2.16.0+cu132 (NCCL 2.32.3) |
|---|---|---|
| CUDA context | 21.808 | 21.808 |
| `init_process_group('nccl')` | 21.808 | 21.316 |
| `new_group` × 3 | 21.808 | 20.179 (−0.379 each) |
| `all_reduce` on the world group | 21.320 | 20.177 |
| `all_reduce` on the last group | 20.941 | 20.177 |

## Environment

NVIDIA A10G 23 GB (AWS g5.4xlarge), one GPU, driver 595.112.07. torch 2.16.0+cu132 with vLLM 0.35.0, and torch 2.13.0+cu130 with vLLM 0.31.0. Model Llama-3.1-8B-Instruct, bfloat16. Package lists, wheel hashes and `collect_env` output: [`../../common/g5-a10g/env/`](../../common/g5-a10g/env/).

## Run it yourself

```
PY216=<python of torch 2.16 + vLLM 0.35> PY213=<python of torch 2.13 + vLLM 0.31> MODEL=<path of Llama-3.1-8B-Instruct> bash code/run_all.sh
```

| File | What it measures |
|---|---|
| `code/probe_pg.py` | free GPU memory after `init_process_group`, three `new_group` and two `all_reduce` (no vLLM) |
| `code/probe_pg2.py` | the same with one group, for environment variables, backends and with the hooks removed |
| `code/probe_vllm_init.py` | free GPU memory at each step of vLLM's distributed initialization |
| `code/run_all.sh` | runs all of the above and writes `results/` |

## Raw results

`results/` holds the raw output of the run on 2026-12-17. Host names, private addresses and local paths are replaced by placeholders such as `HOST` and `<venv-torch-2.16>`; nothing else is changed. `40_vllm_start_util09_t216.txt` is the start-up error of vLLM 0.35.0 at `gpu_memory_utilization=0.9`, from a separate run with the same environment.
