# runtime

The generated sources of some individuals call custom operators (`torch.ops.g5.*`, `torch.ops.g6e.*`, `torch.ops.g7.*`): matrix products, RoPE and MLP kernels written in Triton or calling cuBLASLt. Each file here registers the operators of one GPU. Their settings come from the arguments in the generated sources.

| File | Used by |
|---|---|
| `g5_a10g_ops.py` | A10G individuals |
| `g6e_l40s_ops_1.py` | L40S `Y_10` |
| `g6e_l40s_ops_2.py` | L40S `Y_01` |
| `g7_rtxpro4500_ops.py` | RTX PRO 4500 individuals |

Each individual's `manifest.json` names its file (`runtime_ops`). The loader loads it when `GEN_OPS` is set (`../loader/README.md`). The L4 individuals and stock need none.

L40S: the operator for small-batch matrix products picks its launch setting by timing the candidates on the GPU the first time each weight shape is used outside CUDA graph capture, as the measured runs did while compiling.
