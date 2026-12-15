# L4 (g6), PyTorch 2.16

NVIDIA L4 (AWS g6.4xlarge, one GPU, clock locked at 900 MHz). PyTorch 2.16.0+cu132, vLLM 0.35.0, Triton 3.9.0, CUDA 13.2; environment: [env/torch-2.16](../../../env/torch-2.16/ENVIRONMENT.md).

## vLLM

| Runs | Change | KV cache, without -> with (GiB) | Peak activation at start-up (GiB) | Folder |
|---|---|---|---|---|
| measured, stock 1 / change 1 processes | F010 | 3.62 -> 3.88 (**+0.26**) | 1.06 -> 0.82 | [vllm/measured](vllm/measured) |
| check with `code/run_f010.py`, 1 process each | F010 (applied in 1 of 33 graphs) | 3.62 -> 3.88 (**+0.26**) | 1.06 -> 0.80 | [vllm/check](vllm/check) |

`measured/`: our measurement tool, kernel launch settings fixed from the stock record (`stock_run1.log`). `check/`: `code/run_f010.py` of this repository (`summary.md`, `results.csv`, run JSON files with the GPU state before and after each run).
