# L4 (g6), PyTorch 2.10

NVIDIA L4 (AWS g6.4xlarge, one GPU, clock locked at 900 MHz). PyTorch 2.10.0+cu128, vLLM 0.19.0, Triton 3.6.0, CUDA 12.8; environment: [env/torch-2.10](../../../env/torch-2.10/ENVIRONMENT.md).

## vLLM

| Runs | Change | KV cache, without -> with (GiB) | Peak activation at start-up (GiB) | Folder |
|---|---|---|---|---|
| measured, stock 3 / change 1 processes | F010 | 3.66 -> 3.91 (**+0.25**) | not printed | [vllm/measured](vllm/measured) |
| check with `code/run_f010.py`, 1 process each | F010 (applied in 1 of 33 graphs) | 3.66 -> 3.86 (**+0.20**) | not printed | [vllm/check](vllm/check) |

`measured/`: our measurement tool, kernel launch settings fixed from the stock record (`stock_run1.log`). `check/`: `code/run_f010.py` of this repository (`summary.md`, `results.csv`, run JSON files with the GPU state before and after each run).
