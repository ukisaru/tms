# Extensible KV cache on one A10G: its own cost, separated from NCCL

Upstream: [vllm-project/vllm#66193](https://github.com/vllm-project/vllm/issues/66193). Our comment: [#issuecomment-7840687607](https://github.com/vllm-project/vllm/issues/66193#issuecomment-7840687607).

vLLM 0.35.0 + torch 2.16.0, one A10G, Llama-3.1-8B-Instruct, `gpu_memory_utilization=0.9`, 156 requests × 2,048 in / 64 out. Conditions: [`../../common/g5-a10g/`](../../common/g5-a10g/). 3 runs × 3 timings each, alternated.

With `NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=65536` (so torch 2.16's NCCL backend does not take 2.77 GiB at start-up):

| | KV cache | Max running | Time, 9 timings | Logs |
|---|---|---|---|---|
| extensible KV cache off | 26,432 tokens | 12 | 114.092–114.114 s | [`S16_*`](../../pytorch/inductor-llm-fusions/results/) |
| extensible KV cache on (default) | 25,600 tokens (400 blocks; "1.06 GiB kept for transient activations") | 12 | 114.078–114.087 s | [`E16_*`](../../pytorch/inductor-llm-fusions/results/) |

The extensible KV cache cost 3% of the KV cache and no time on this workload.

Without the two NCCL variables, the NCCL backend takes 2.77 GiB during vLLM's start-up on one GPU ([`../../pytorch/nccl2-eager-communicators/`](../../pytorch/nccl2-eager-communicators/)). In that state the default start-up extended the KV cache to only 168 blocks (10,752 tokens) and took 156.66 s (one run).

The runs were made with the kit in [`../../pytorch/inductor-llm-fusions/`](../../pytorch/inductor-llm-fusions/): `python run_vllm.py --mode stock --torch 2.16` (off) and the same with `--extensible-kv` (on).
