# Upstream contributions

What TMS exploration found that belongs in PyTorch or vLLM themselves. Each folder states one finding, links the upstream issue, and holds what a third party needs to run the controlled experiment: code, environment and raw results. Nothing in these folders is part of the TMS search itself.

| Upstream | Issue | Finding | Folder |
|---|---|---|---|
| PyTorch | [#209762](https://github.com/pytorch/pytorch/issues/209762) (ours, open) | Compile-time autotuning allocates a full-size copy of the embedding table (1,002 MiB for Llama 3.1 8B); vLLM gives the KV cache that much less | [`pytorch/embedding-autotune-copy/`](pytorch/embedding-autotune-copy/) |
| PyTorch | [#199957](https://github.com/pytorch/pytorch/issues/199957) (open) | torch 2.16.0's nccl2 takes 2.77 GiB in vLLM 0.35's distributed initialization on one GPU; the documented workarounds have no effect on the release, two NCCL variables bring it to 0.17 GiB | [`pytorch/nccl2-eager-communicators/`](pytorch/nccl2-eager-communicators/) |

Conditions shared by all folders measured on NVIDIA A10G (environment records of torch 2.13 + vLLM 0.31 and torch 2.16 + vLLM 0.35): [`common/g5-a10g/`](common/g5-a10g/).
