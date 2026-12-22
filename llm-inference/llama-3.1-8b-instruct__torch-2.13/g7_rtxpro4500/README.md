# NVIDIA RTX PRO 4500 Blackwell Server Edition (AWS g7) - Llama 3.1 8B Instruct, PyTorch 2.13, vLLM 0.31.0

Results page: https://tugw.jp/r/g7_rtxpro4500__vllm-0.31.0__llama-3.1-8b-instruct/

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
