# TMS — Optimization Discovery Map

**We automatically discover new ways to optimize computational performance.**
For every hardware, workload, model and software version, TMS explores implementation alternatives automatically, discovers performance factors continuously, and reaches points beyond that environment's own stock.

![TMS Optimization Discovery Map](docs/discovery_map.png)

<!-- map:start -->
| | g5<br><sub>NVIDIA A10G</sub> | g6<br><sub>NVIDIA L4</sub> | g6e<br><sub>NVIDIA L40S</sub> | g7<br><sub>NVIDIA RTX PRO 4500</sub> |
|---|---|---|---|---|
| **LLM Inference** · Llama 8B PyTorch 2.13 | 🟨 In progress | [🟩 **1% Faster / 10% Low memory**](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4) | 🟨 In progress | 🟨 In progress |
| Llama 8B PyTorch 2.10 | 🟨 In progress | ⬛ | ⬛ | ⬛ |
| Qwen PyTorch 2.13 | ⬛ | ⬛ | ⬛ | ⬛ |
| **Video Generation** | 🟨 In progress | ⬛ | ⬛ | ⬛ |
| **MoE Inference** | ⬛ | ⬛ | ⬛ | ⬛ |
| **Training** | ⬛ | ⬛ | ⬛ | ⬛ |

🟩 Results available · 🟨 In progress (under exploration) · ⬛ Not started (planned)

### Results

| Cell | Result vs. stock | Factors | Data | Date |
|---|---|---|---|---|
| [NVIDIA L4 (AWS g6) · Llama 3.1 8B Instruct<br>PyTorch 2.13 · vLLM 0.31.0](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4) | **Same memory → 1.0% faster**<br>**Same speed → 10.9% less memory** | [F001](factors/F001_small_batch_streaming_gemm.md), [F002](factors/F002_decode_activation_l2_retention.md), [F003](factors/F003_rope_thread_load.md) | [individuals](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4/individuals) · [230,985 configurations](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4/exploration) | 2026-12-08 |
<!-- map:end -->

Stock = the same software as is, in the same environment. Charts: https://tugw.jp

## How this repository is organized

The folders follow the map: `<workload>/<model>__<software>/<hardware>/`. One folder per cell with results.

| Folder | Content |
|---|---|
| `<workload>/<model>__<software>/<hardware>/` | one cell: `stock/` sources, `individuals/` (generated sources, diff against stock, measured values, factors), `exploration/` data |
| `<workload>/common/` | shared by the cells of one workload: environment, workload definition, measurement procedure |
| `factors/` | performance factors: mechanism and where they apply |
| `results.json` | every cell of the map: state and results (the map and the tables above are generated from it) |

## Check it yourself

Every individual ships its generated source, the stock source it is compared against, the diff, and what we measured. Run both on your GPU and compare.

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
