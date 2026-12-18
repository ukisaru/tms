# Preemption cliff: KV cache just below concurrency × request length

Upstream: [vllm-project/vllm#68546](https://github.com/vllm-project/vllm/issues/68546) (RFC). Our comment: [#issuecomment-7807207489](https://github.com/vllm-project/vllm/issues/68546#issuecomment-7807207489), follow-up [#issuecomment-7840687987](https://github.com/vllm-project/vllm/issues/68546#issuecomment-7840687987).

Every request in this workload needs 2,112 tokens of KV at the end (2,048 in + 64 out). If the KV cache holds N × 2,112 tokens, N requests run at once without preemption. If it holds slightly less, the scheduler admits N requests anyway and then preempts repeatedly.

## Reproduced with stock settings only

vLLM 0.31.0 + torch 2.13.0, one A10G. 3 runs × 3 timings each. Logs: [`S13_*` and `N13_*`](../../pytorch/inductor-llm-fusions/results/), run with [`../../pytorch/inductor-llm-fusions/run_vllm.py`](../../pytorch/inductor-llm-fusions/run_vllm.py) (`--mode stock` and `--mode stock-noat`).

| | KV cache | Concurrency × 2,112 | Max running | Preemptions | Time, 9 timings |
|---|---|---|---|---|---|
| stock | 25,376 tokens | 12 × 2,112 = 25,344 (fits) | 12 | 0 | 114.291–114.321 s |
| stock + `triton.autotune_at_compile_time=False` | 27,392 tokens | 64 tokens below 13 × 2,112 | 13 | 56 | 121.789–121.828 s (+6.6%) |

The setting adds 2,016 tokens of KV cache, 64 tokens short of room for a 13th request, and the run becomes 6.6% slower.

## Admission cap

Compile-time autotuning switched off by our own patch (KV 27,408 tokens, 56 preemptions, 121.8 s), plus `max_num_seqs=12`: KV 31,184 tokens, 12 running, 0 preemptions, 114.31–114.36 s (3 runs). The cap removed the preemptions and the slowdown, but it also changed the KV cache size, so this is not a KV-only control.

## What we observed (not yet a controlled experiment)

PyTorch 2.13.0, vLLM 0.31.0, one A10G, Llama-3.1-8B-Instruct. Conditions and environment: [`../../common/g5-a10g/`](../../common/g5-a10g/). One run (3 timings) each.

| KV cache (tokens) | Concurrency × 2,112 | Preemptions | Time for 156 requests |
|---|---|---|---|
| 27,456 | 13 × 2,112 = 27,456 (fits) | 4 | 113.6 s |
| 27,408 | 48 tokens (0.17%) below 13 × 2,112 | 56 | 121.8 s (+7%) |
| 25,392 | 12 × 2,112 = 25,344 (fits) | 0 | 114.3 s |
| 25,280 | 64 tokens below 12 × 2,112 | 60 | 126.5 s (+11%) |
| 25,120 | 224 tokens below 12 × 2,112 | 60 | 124.2 s (+9%) |

These runs differ in compile or allocator settings, not only in the KV size:

| KV cache (tokens) | What differed |
|---|---|
| 27,456 | the embedding-table change of [`../../pytorch/embedding-autotune-copy/`](../../pytorch/embedding-autotune-copy/) |
| 27,408 | compile-time autotuning switched off inside vLLM's compilation |
| 25,392 | stock |
| 25,280 | a change to the compiled MLP that we have not published |
| 25,120 | stock with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

So the time differences cannot yet be attributed to the KV size alone.

## The control: change only the KV size

[`configs/`](configs/) fixes the KV cache with `kv_cache_memory_bytes` (131,072 bytes per token for Llama-3.1-8B in bf16), so stock vLLM runs with exactly the token counts above and nothing else changes. The `_cap` variants also set `max_num_seqs` to the number of requests that fit, to test whether limiting admission removes the cliff.

| Config | KV tokens | max_num_seqs |
|---|---|---|
| `kv_27456_tokens.json` | 27,456 | default |
| `kv_27408_tokens.json` | 27,408 | default |
| `kv_27408_tokens_cap.json` | 27,408 | 12 |
| `kv_25344_tokens.json` | 25,344 | default |
| `kv_25280_tokens.json` | 25,280 | default |
| `kv_25280_tokens_cap.json` | 25,280 | 11 |

```
python ../../common/g5-a10g/run_vllm.py --model <Llama-3.1-8B-Instruct> --kw "$(cat configs/kv_27408_tokens.json)" --out kv_27408_1.json
```

The runner records the KV cache blocks vLLM actually allocated (check that blocks × 16 equals the intended tokens), preemptions, scheduler steps and the first output tokens.

**Status: not run yet.** Results will be added here.
