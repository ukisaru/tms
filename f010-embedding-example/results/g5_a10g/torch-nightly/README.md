# A10G (g5), PyTorch nightly

NVIDIA A10G (AWS g5.4xlarge). PyTorch 2.17.0.dev20261214+cu132 (nightly). PyTorch only; vLLM was not run with this version.

## PyTorch only

Extra peak allocated memory of the first call, MiB ([pytorch_only/README.md](../../../pytorch_only/README.md)):

| A eager | B stock | C autotune at compile time off | D F010 | B - D | Outputs of B and D identical | Launch configurations, B vs D |
|---|---|---|---|---|---|---|
| 320.0 | 1072.1 | 70.0 | 70.1 | **1002.0** | yes | same |

Files in [pytorch_only](pytorch_only): `cond_A-D.json`, `size_*.json` and `embedding_size_results.csv` (size of the table), `allocation_trace.txt` (stack of the 1,002 MiB block), `generated_before.py` / `generated_after.py` / `workaround.diff` (autotune code of B and D), `torch_trace_B.log`, `collect_env.txt`.
