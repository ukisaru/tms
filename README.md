# TMS — Test, Mine, Synthesize

**More computing power from your existing infrastructure.**
We automatically discover optimal solutions through the acquisition and accumulation of knowledge.

- **Unlock hidden performance:** draw out the performance headroom buried in the software you already run.
- **Protect your performance gains:** keep the performance advantage you have gained when GPUs and software change.
- **Reduce engineering effort:** lighten the load of continuous tuning by specialist engineers.

## Optimization Discovery Map

![TMS Optimization Discovery Map](docs/discovery_map_20261223.png)

<!-- map:start -->
| | g5<br><sub>NVIDIA A10G</sub> | g6<br><sub>NVIDIA L4</sub> | g6e<br><sub>NVIDIA L40S</sub> | g7<br><sub>NVIDIA RTX PRO 4500</sub> |
|---|---|---|---|---|
| **LLM Inference** · Llama 8B PyTorch 2.11 | ⬛ | ⬛ | ⬛ | ⬛ |
| Llama 8B PyTorch 2.13 | [🟩 **+14.7%**](llm-inference/llama-3.1-8b-instruct__torch-2.13/g5_a10g)<br><sub>measured</sub> | [🟩 **+10.9%**](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4)<br><sub>measured</sub> | [🟩 **+11.3%**](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6e_l40s)<br><sub>measured</sub> | [🟩 **+13.3%**](llm-inference/llama-3.1-8b-instruct__torch-2.13/g7_rtxpro4500)<br><sub>measured</sub> |
| Llama 8B PyTorch 2.16 | [🟩 **+10.5%**](https://tugw.jp/r/g5_a10g__vllm-0.35.0__llama-3.1-8b-instruct/)<br><sub>estimated</sub> | ⬛ | ⬛ | ⬛ |
| Qwen PyTorch 2.13 | ⬛ | ⬛ | ⬛ | ⬛ |
| **Video Generation** | 🟨 In progress | ⬛ | ⬛ | ⬛ |
| **MoE Inference** | ⬛ | ⬛ | 🟨 In progress | ⬛ |
| **Training** | ⬛ | ⬛ | ⬛ | ⬛ |

🟩 Throughput gain potential vs. stock ([how it is valued](https://tugw.jp/throughput/)) · 🟨 In progress (under exploration) · ⬛ Not started (planned)

### Results

| Cell | Throughput gain potential | Details | Data |
|---|---|---|---|
| NVIDIA L4 (AWS g6) · Llama 3.1 8B Instruct<br>PyTorch 2.13 · vLLM 0.31.0 | **+10.9%** (measured) | Same memory → 1.1% faster<br>Same speed → 26.3% less memory | [individuals](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4/individuals) · [342,166 configurations](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4/exploration_20261221) · [end-to-end runs](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4/end_to_end_20261222) · factors [F001](factors/F001_small_batch_streaming_gemm.md), [F002](factors/F002_decode_activation_l2_retention.md), [F003](factors/F003_rope_thread_load.md) · 2026-12-22 |
| NVIDIA A10G (AWS g5) · Llama 3.1 8B Instruct<br>PyTorch 2.13 · vLLM 0.31.0 | **+14.7%** (measured) | Same memory → 3.0% faster<br>Same speed → 26.9% less memory | [individuals](llm-inference/llama-3.1-8b-instruct__torch-2.13/g5_a10g/individuals) · [250,059 configurations](llm-inference/llama-3.1-8b-instruct__torch-2.13/g5_a10g/exploration_20261221) · [end-to-end runs](llm-inference/llama-3.1-8b-instruct__torch-2.13/g5_a10g/end_to_end_20261222) · 2026-12-22 |
| NVIDIA L40S (AWS g6e) · Llama 3.1 8B Instruct<br>PyTorch 2.13 · vLLM 0.31.0 | **+11.3%** (measured) | Same memory → 3.6% faster<br>Same speed → 7.2% less memory | [individuals](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6e_l40s/individuals) · [181,075 configurations](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6e_l40s/exploration_20261221) · [end-to-end runs](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6e_l40s/end_to_end_20261222) · 2026-12-22 |
| NVIDIA A10G (AWS g5) · Llama 3.1 8B Instruct<br>PyTorch 2.16 · vLLM 0.35.0 | **+10.5%** (estimated) |  | [results page](https://tugw.jp/r/g5_a10g__vllm-0.35.0__llama-3.1-8b-instruct/) |
| NVIDIA RTX PRO 4500 (AWS g7) · Llama 3.1 8B Instruct<br>PyTorch 2.13 · vLLM 0.31.0 | **+13.3%** (measured) | Same memory → 2.5% faster<br>Same speed → 37.3% less memory | [individuals](llm-inference/llama-3.1-8b-instruct__torch-2.13/g7_rtxpro4500/individuals) · [152,062 configurations](llm-inference/llama-3.1-8b-instruct__torch-2.13/g7_rtxpro4500/exploration_20261221) · [end-to-end runs](llm-inference/llama-3.1-8b-instruct__torch-2.13/g7_rtxpro4500/end_to_end_20261222) · 2026-12-22 |

### Technical reports

| Report | Folder |
|---|---|
| [**A hidden 1 GB copy at compile time**](https://tugw.jp/reports/embedding-table-copy/)<br>PyTorch copies the embedding table to tune one kernel; vLLM loses KV cache. A10G · L4 · RTX PRO 4500 · PyTorch 2.10–2.16. | [upstream/pytorch/embedding-autotune-copy/](upstream/pytorch/embedding-autotune-copy) |
| [**Compiler tuning can break across versions. Optimization knowledge survives.**](https://tugw.jp/reports/pytorch-2-13-to-2-16/)<br>PyTorch 2.13 → 2.16, vLLM 0.31.0 → 0.35.0 on A10G: what broke, how it was re-targeted, and a controlled experiment. | [reports/pytorch-2-13-to-2-16/](reports/pytorch-2-13-to-2-16) |
| [**Same model, four GPUs: what carries over and what does not**](https://tugw.jp/reports/four-gpus/)<br>A10G · L4 · L40S · RTX PRO 4500: memory savings are the same on every GPU; time savings follow the SM count, the L2 and the clock. | [reports/four-gpus/](reports/four-gpus) |
<!-- map:end -->

Stock = the same software as is, in the same environment. Charts and details: https://tugw.jp

## How this repository is organized

The folders follow the map: `<workload>/<model>__<software>/<hardware>/`. One folder per cell with results.

| Folder | Content |
|---|---|
| `<workload>/<model>__<software>/<hardware>/` | one cell: `stock/` sources, `individuals/` (generated sources, diff against stock, measured values, factors), `exploration/` data |
| `<workload>/common/` | shared by the cells of one workload: environment, workload definition, measurement procedure |
| `factors/` | performance factors: mechanism and where they apply |
| `reports/` | technical reports from TMS exploration, each with its data and a controlled experiment |
| `upstream/` | findings proposed to PyTorch and vLLM, each with a controlled experiment anyone can run ([index](upstream/README.md)) |
| `results.json` | every cell of the map: state and results (the map and the tables above are generated from it) |

## Check it yourself

Every individual ships its generated source, the stock source it is compared against, the diff, and what we measured. Run both on your GPU and compare. Each technical report folder has its own controlled experiment.

Per GPU: each cell's README has the steps (conditions, loader for the generated sources, runtime library of custom operators, end-to-end runner) and every end-to-end run of 2026-12-22 to compare with: [A10G](llm-inference/llama-3.1-8b-instruct__torch-2.13/g5_a10g) · [L4](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6_l4) · [L40S](llm-inference/llama-3.1-8b-instruct__torch-2.13/g6e_l40s) · [RTX PRO 4500](llm-inference/llama-3.1-8b-instruct__torch-2.13/g7_rtxpro4500).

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
