# TMS — machine-discovered speedups over stock, per GPU × model × software version

**We automatically discover new ways to optimize computational performance.**
For every GPU, model and PyTorch / vLLM version, we find generated sources that beat that environment's own stock, publish them with the factors behind them, and keep adding environments.

## Results vs. stock

| GPU | Model | PyTorch · vLLM | Result vs. stock | Factors | Data | Date |
|---|---|---|---|---|---|---|
| NVIDIA L4 (AWS g6) | Llama 3.1 8B Instruct | 2.13 · 0.31.0 | **Same memory → 1.0% faster**<br>**Same speed → 10.9% less memory** | [F001](common/factors/F001_small_batch_streaming_gemm.md) small-M GEMM, [F002](common/factors/F002_decode_activation_l2_retention.md) L2 retention, [F003](common/factors/F003_rope_thread_load.md) RoPE thread load | [individuals](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals) · [230,985 configurations](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/exploration) | 2026-12-08 |
| NVIDIA L4 (AWS g6) | Llama 3.1 8B Instruct | 2.11, 2.12 | Scheduled | | | |
| NVIDIA A10G (AWS g5) | Llama 3.1 8B Instruct | 2.11 – 2.13 | Scheduled | | | |
| NVIDIA L40S (AWS g6e) | Llama 3.1 8B Instruct | 2.11 – 2.13 | Scheduled | | | |
| NVIDIA RTX PRO 4500 (AWS g7) | Llama 3.1 8B Instruct | 2.11 – 2.13 | Scheduled | | | |

Stock = vLLM as is, in the same environment. Charts: https://tugw.jp

## Check it yourself

Every individual ships its generated source, the stock source it is compared against, the diff, and what we measured. Run both on your GPU and compare.

- `common/`: environment, workload, measurement procedure, factors
- `gpus/<gpu>/<environment>__<model>/`: stock sources, individuals and exploration data
- `INDEX.md`: list of everything

## Want it for your environment?

Your GPU, model or version: [Optimization Requests](../../discussions/categories/optimization-requests). Commercial use, joint evaluation, private environments: ukiuki@tugw.jp

## Talk to us

| | Where |
|---|---|
| Questions, performance analysis | [Discussions](../../discussions) |
| Reproduction reports (worked or not) | [Discussions → Reproduction Reports](../../discussions/categories/reproduction-reports) |
| Optimization requests (your GPU, model, version) | [Discussions → Optimization Requests](../../discussions/categories/optimization-requests) |
| A package does not run or reproduce | [Issues](../../issues/new/choose) |
| Collaboration, commercial use, private environments | ukiuki@tugw.jp |
