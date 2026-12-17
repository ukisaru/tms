# RTX PRO 4500 Blackwell (g7), PyTorch 2.16

NVIDIA RTX PRO 4500 Blackwell Server Edition (32 GB) (AWS g7.4xlarge, one GPU, clock locked at 727 MHz). PyTorch 2.16.0+cu132, vLLM 0.35.0, Triton 3.9.0, CUDA 13.2; environment: [env/torch-2.16](../../../env/torch-2.16/ENVIRONMENT.md).

## vLLM

| Runs | Change | KV cache, without -> with (GiB) | Peak activation at start-up (GiB) | Folder |
|---|---|---|---|---|
| check with `code/run_f010.py`, 1 process each | F010 (applied in 1 of 33 graphs) | 12.03 -> 12.28 (**+0.25**) | 1.06 -> 0.81 | [vllm](vllm) |

143 requests, run with `code/run_f010.py` of this repository (`summary.md`, `results.csv`, run JSON files with the GPU state before and after each run).
