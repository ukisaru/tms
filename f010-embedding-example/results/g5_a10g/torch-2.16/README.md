# A10G (g5), PyTorch 2.16

NVIDIA A10G (AWS g5.4xlarge, one GPU, clock locked at 1590 MHz). PyTorch 2.16.0+cu132, vLLM 0.35.0, Triton 3.9.0, CUDA 13.2; environment: [env/torch-2.16](../../../env/torch-2.16/ENVIRONMENT.md).

## vLLM

| Runs | Change | KV cache, without -> with (GiB) | Peak activation at start-up (GiB) | Folder |
|---|---|---|---|---|
| measured, stock 1 / change 1 processes | autotuning off while compiling | 3.64 -> 3.89 (**+0.25**) | 1.06 -> 0.82 | [vllm](vllm) |

The change in these runs is compile-time autotuning switched off (condition C of [pytorch_only](../../../pytorch_only/README.md)). Like F010, it removes the full-size example of the embedding table; it is not F010 itself. The configuration of the change runs has other changes as well; none of them changes start-up memory (the stock runs and the change runs use the same tool and the same settings).

156 requests. `stock_run1.log` is the stock run that recorded the kernel launch settings.

## PyTorch only

Extra peak allocated memory of the first call, MiB ([pytorch_only/README.md](../../../pytorch_only/README.md)):

| A eager | B stock | C autotune at compile time off | D F010 | B - D | Outputs of B and D identical | Launch configurations, B vs D |
|---|---|---|---|---|---|---|
| 320.0 | 1072.1 | 70.0 | 70.1 | **1002.0** | yes | same |

Files in [pytorch_only](pytorch_only): `cond_A-D.json`, `size_*.json` and `embedding_size_results.csv` (size of the table), `allocation_trace.txt` (stack of the 1,002 MiB block), `generated_before.py` / `generated_after.py` / `workaround.diff` (autotune code of B and D), `torch_trace_B.log`, `collect_env.txt`.
