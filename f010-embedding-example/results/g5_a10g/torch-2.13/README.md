# A10G (g5), PyTorch 2.13

NVIDIA A10G (AWS g5.4xlarge, one GPU, clock locked at 1590 MHz). PyTorch 2.13.0+cu130, vLLM 0.31.0, Triton 3.7.1, CUDA 13.0; environment: [env/torch-2.13](../../../env/torch-2.13/ENVIRONMENT.md).

## vLLM

| Runs | Change | KV cache, without -> with (GiB) | Peak activation at start-up (GiB) | Folder |
|---|---|---|---|---|
| measured, 3 processes each | example shrink, with vs without | 3.08 -> 3.34 (**+0.26**) | - | [vllm](vllm) |

`vllm/runs.log` is the record of one session with four configurations run in turn, three processes each:
`stock`; `decode_kernels_tuned` (another configuration, not used here); `without_change` (two decode-kernel changes);
`with_change` (the same two decode-kernel changes plus the shrunk example of the embedding table and its post-grad pass).
The gain is `with_change` minus `without_change`. The two decode-kernel changes alone leave the KV cache at stock (3.08 vs 3.09 GiB).
Only the vLLM line with the KV cache was recorded for each process. The labels of the configurations were renamed for this repository and one line with an internal checksum was removed.
