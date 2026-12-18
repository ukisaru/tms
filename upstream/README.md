# Upstream contributions

What TMS exploration found that belongs in PyTorch or vLLM themselves. Each folder states one finding, links the upstream issue, and holds what a third party needs to run the controlled experiment: code, environment and raw results. Nothing in these folders is part of the TMS search itself.

| Upstream | Issue | Finding | Folder |
|---|---|---|---|
| PyTorch | [#209762](https://github.com/pytorch/pytorch/issues/209762) (ours, open) | Compile-time autotuning allocates a full-size copy of the embedding table (1,002 MiB for Llama 3.1 8B). In vLLM the KV cache is about 0.25 GiB (0.19–0.26) smaller because of it | [`pytorch/embedding-autotune-copy/`](pytorch/embedding-autotune-copy/) |
| PyTorch | [#199957](https://github.com/pytorch/pytorch/issues/199957) (open) | torch 2.16.0's nccl2 takes 2.77 GiB in vLLM 0.35's distributed initialization on one GPU; `TORCH_DIST_USE_NCCL2=0` has no effect on the release, two NCCL variables bring it to 0.17 GiB ([our data](https://github.com/pytorch/pytorch/issues/199957#issuecomment-7807206283)) | [`pytorch/nccl2-eager-communicators/`](pytorch/nccl2-eager-communicators/) |
| vLLM | [#60751](https://github.com/vllm-project/vllm/pull/60751) (PR, open) | The vLLM-side fix for the above; vLLM 0.35.0 does not include it ([our data](https://github.com/vllm-project/vllm/pull/60751#issuecomment-7807206908)) | [`pytorch/nccl2-eager-communicators/`](pytorch/nccl2-eager-communicators/) |
| PyTorch | (new issue, link added when filed) | Inductor code-generation changes for small-M decode (RoPE q/k in one kernel, split-K GEMM for M ≤ 16, single-read RMSNorm, extern embedding): −1.49% end-to-end in vLLM 0.35 on A10G | [`pytorch/inductor-llm-fusions/`](pytorch/inductor-llm-fusions/) |
| PyTorch | [#141265](https://github.com/pytorch/pytorch/issues/141265) (open) | RoPE for q and k in one kernel: one of the changes above | [`pytorch/inductor-llm-fusions/`](pytorch/inductor-llm-fusions/) |
| vLLM | [#66193](https://github.com/vllm-project/vllm/issues/66193) (open) | Extensible KV cache alone costs 3% of the KV cache and no time on one A10G; the large cut came with the NCCL memory above | [`vllm/extensible-kv-cache/`](vllm/extensible-kv-cache/) |
| vLLM | [#68546](https://github.com/vllm-project/vllm/issues/68546) (RFC, open) | Preemption cliff: 48 fewer KV tokens (0.17%) came with 56 preemptions and a 7% longer run when the KV cache falls just below concurrency × request length ([our data](https://github.com/vllm-project/vllm/issues/68546#issuecomment-7807207489)) | [`vllm/preemption-cliff/`](vllm/preemption-cliff/) |

Conditions shared by all folders measured on NVIDIA A10G (environment records of torch 2.13 + vLLM 0.31 and torch 2.16 + vLLM 0.35): [`common/g5-a10g/`](common/g5-a10g/).
