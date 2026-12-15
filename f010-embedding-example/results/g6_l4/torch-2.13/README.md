# L4 (g6), PyTorch 2.13

NVIDIA L4 (AWS g6.4xlarge, one GPU, clock locked at 900 MHz). PyTorch 2.13.0+cu130, vLLM 0.31.0, Triton 3.7.1, CUDA 13.0; environment: [env/torch-2.13](../../../env/torch-2.13/ENVIRONMENT.md).

## vLLM

| Runs | Change | KV cache, without -> with (GiB) | Peak activation at start-up (GiB) | Folder |
|---|---|---|---|---|
| measured, stock 3 / change 3 processes | F010 | 3.08 -> 3.33 (**+0.25**) | 1.54 -> 1.29 | [vllm/measured](vllm/measured) |
| check with `code/run_f010.py`, 1 process each | F010 (applied in 1 of 33 graphs) | 3.09 -> 3.34 (**+0.25**) | 1.52 -> 1.27 | [vllm/check](vllm/check) |

`measured/`: our measurement tool, kernel launch settings fixed from the stock record (`stock_run1.log`). `check/`: `code/run_f010.py` of this repository (`summary.md`, `results.csv`, run JSON files with the GPU state before and after each run).
