# NVIDIA L4 (AWS g6) - Llama 3.1 8B Instruct, PyTorch 2.13, vLLM 0.31.0

Results page: https://tugw.jp/r/g6_l4__vllm-0.31.0__llama-3.1-8b-instruct/

## Controlled experiment, 2026-12-21/22

| Folder | Content |
|---|---|
| `conditions.json` | GPU, AWS instance, image, driver, SM clock lock, power limit, `gpu_memory_utilization` of the end-to-end runs |
| `stock/<sha12>/` | stock generated sources (`stock/results.json`: stock fragment times of the exploration) |
| `individuals/Y_NN/` | generated sources of the individuals run end to end (as found), diff from stock, results |
| `end_to_end_20261222/` | every end-to-end run: times, KV cache, running requests and scheduled tokens per step, preemptions, first tokens |
| `exploration_20261221/` | every valid configuration explored: memory and estimated time against stock |

Run it yourself (vLLM 0.31.0 environment: `../../common/environment/vllm-0.31.0/ENVIRONMENT.md`):

1. Lock the SM clock and power limit of `conditions.json`; install the loader (`../../common/loader/README.md`).
2. Stock: `python ../../common/measurement/run_end_to_end.py <model> conditions.json stock.json`
3. Stock sources (loader control): `GEN_SOURCES=stock/<sha12> python ../../common/measurement/run_end_to_end.py <model> conditions.json stocksrc.json`
4. Individual: `GEN_SOURCES=individuals/Y_NN/source GEN_OPS=<runtime_ops of its manifest.json> python ../../common/measurement/run_end_to_end.py <model> conditions.json Y_NN.json`
5. Alternate stock and individual in rounds; remove compile caches before every process. Throughput gain = median time of stock / median time of the individual - 1.

Compare with `end_to_end_20261222/runs.csv`. Forms "as found", A and B run the same generated sources (A and B differed only while compiling), so through the loader they are one run.

## Earlier release, 2026-12-08

PyTorch 2.13 · vLLM 0.31.0 · exploration data of 2026-12-08 · chart: https://tugw.jp/r/g6_l4__vllm-0.31.0__llama-3.1-8b-instruct/

### Result vs. stock

**Same memory → 1.0% faster. Same speed → 10.9% less memory.**

| | Time | Time reduction vs. stock | GPU working memory |
|---|---|---|---|
| Stock (vLLM as is) | 19.329 s | 0 | 1774 MiB |
| Stock with Inductor max-autotune (5 machines) | 19.319 – 19.321 s | +0.04 – +0.05% | 1774 MiB |
| [002](individuals/002) (speed) | 19.169 s | +0.83% | 1774 MiB (±0%) |
| [003](individuals/003) (memory) | 19.191 s | +0.71% | 1580.5 MiB (−10.9%) |

Time is the exploration-stage estimated inference time; memory is GPU working memory, not total GPU memory. Definitions: [exploration/README.md](exploration/README.md).

### Factors

[F001](../../../factors/F001_small_batch_streaming_gemm.md) small-M GEMM · [F002](../../../factors/F002_decode_activation_l2_retention.md) L2 retention of activations in decode · [F003](../../../factors/F003_rope_thread_load.md) rotary-embedding launch setting. Measured effects per individual: `individuals/<id>/FACTORS.md`.

### Folders

| Folder | Content |
|---|---|
| [stock/](stock) | stock generated sources of this cell |
| [individuals/](individuals) | generated sources, diff against stock, measured values, factors |
| [exploration/](exploration) | all explored configurations, the two stocks, individuals 002 and 003 |
| [../../common/](../../common) | environment, workload, measurement procedure shared by LLM inference cells |
