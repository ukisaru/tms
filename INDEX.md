# Index

## Shared by every GPU

| Folder | Content | Status |
|---|---|---|
| [common/environment/vllm-0.31.0](common/environment/vllm-0.31.0) | Software environment (one file). No measurement conditions. | 3 files |
| [common/loader](common/loader) | Loads the generated sources into vLLM. No search, no knobs. Stops when shape, GPU or version does not match. | empty |
| [common/measurement](common/measurement) | precalibrate.py runs the pre-calibration. Read in order: PRECALIBRATION.md (what to fix on your GPU first, and why), CLOCK_SELECTION.md (how to choose the clock), MEASUREMENT.md (what is measured, conditions, acceptance). | 4 files |
| [common/validation](common/validation) | Correctness check and source-identity check. | empty |
| [common/workloads/llama-3.1-8b-instruct](common/workloads/llama-3.1-8b-instruct) | workload.json: model, batch, input and output lengths. Same for every GPU. | 1 files |
| [common/factors](common/factors) | One file per performance factor: mechanism and where it applies. Individuals refer to factors by ID. | 3 files |

## Code and documents in common/measurement

| File | Content |
|---|---|
| [PRECALIBRATION.md](common/measurement/PRECALIBRATION.md) | Purpose and steps of the pre-calibration: clock, GPU memory, stock spread |
| [precalibrate.py](common/measurement/precalibrate.py) | Runs the pre-calibration (clock / memory / spread) on one GPU and writes precalibration.json |
| [CLOCK_SELECTION.md](common/measurement/CLOCK_SELECTION.md) | How the clock is chosen, with our values for reference |
| [MEASUREMENT.md](common/measurement/MEASUREMENT.md) | What is measured (speed and GPU memory), conditions and why, acceptance |

## Per GPU

| GPU | Folder | Conditions | Stock sources | Individuals |
|---|---|---|---|---|
| NVIDIA A10G (AWS g5) | [gpus/g5_a10g/vllm-0.31.0__llama-3.1-8b-instruct](gpus/g5_a10g/vllm-0.31.0__llama-3.1-8b-instruct) | not yet | not yet | not yet |
| NVIDIA L4 (AWS g6) | [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct) | not yet | 4 | 1 |
| NVIDIA L40S (AWS g6e) | [gpus/g6e_l40s/vllm-0.31.0__llama-3.1-8b-instruct](gpus/g6e_l40s/vllm-0.31.0__llama-3.1-8b-instruct) | not yet | not yet | not yet |
| NVIDIA RTX PRO 4500 Blackwell Server Edition (AWS g7) | [gpus/g7_rtxpro4500/vllm-0.31.0__llama-3.1-8b-instruct](gpus/g7_rtxpro4500/vllm-0.31.0__llama-3.1-8b-instruct) | not yet | not yet | not yet |

## Every file

| File | Content |
|---|---|
| [common/environment/vllm-0.31.0/ENVIRONMENT.md](common/environment/vllm-0.31.0/ENVIRONMENT.md) | software environment, installation and check, in one file |
| [common/environment/vllm-0.31.0/tms_inject.pth](common/environment/vllm-0.31.0/tms_inject.pth) | loads the start-up hook |
| [common/environment/vllm-0.31.0/tms_inject.py](common/environment/vllm-0.31.0/tms_inject.py) | start-up hook (fragment measurement only) |
| [common/factors/F001_small_batch_streaming_gemm.md](common/factors/F001_small_batch_streaming_gemm.md) | factor F001: mechanism, location, effect |
| [common/factors/F002_decode_activation_l2_retention.md](common/factors/F002_decode_activation_l2_retention.md) | factor F002: mechanism, location, effect |
| [common/factors/F003_rope_thread_load.md](common/factors/F003_rope_thread_load.md) | factor F003: mechanism, location, effect (not resolved) |
| [common/measurement/CLOCK_SELECTION.md](common/measurement/CLOCK_SELECTION.md) | How the clock is chosen, with our values for reference |
| [common/measurement/MEASUREMENT.md](common/measurement/MEASUREMENT.md) | What is measured (speed and GPU memory), conditions and why, acceptance |
| [common/measurement/PRECALIBRATION.md](common/measurement/PRECALIBRATION.md) | Purpose and steps of the pre-calibration: clock, GPU memory, stock spread |
| [common/measurement/precalibrate.py](common/measurement/precalibrate.py) | Runs the pre-calibration (clock / memory / spread) on one GPU and writes precalibration.json |
| [common/workloads/llama-3.1-8b-instruct/workload.json](common/workloads/llama-3.1-8b-instruct/workload.json) | model, batch, token lengths, seeds |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/FACTORS.md](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/FACTORS.md) | why the individual is faster: factors, where, measured effect; GPU memory against stock |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/README.md](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/README.md) | summary |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/factors.json](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/factors.json) | IDs of the factors used, with their settings |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/knobs.json](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/knobs.json) | knob values (explanation) |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/manifest.json](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/manifest.json) | ID, GPU, environment, model, hash of every file |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/results.json](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/results.json) | measured values (speed and GPU memory), kind of measurement, conditions |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/diff/first.diff](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/diff/first.diff) | difference from stock, first fragment |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/diff/last.diff](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/diff/last.diff) | difference from stock, last fragment |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/diff/middle.diff](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/diff/middle.diff) | difference from stock, middle fragment |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/source/first.py](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/source/first.py) | generated source, first fragment |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/source/last.py](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/source/last.py) | generated source, last fragment |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/source/middle.py](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/individuals/001/source/middle.py) | generated source, middle fragment |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/stock/first.py](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/stock/first.py) | generated source, first fragment |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/stock/hashes.json](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/stock/hashes.json) | hash of every stock source |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/stock/last.py](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/stock/last.py) | generated source, last fragment |
| [gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/stock/middle.py](gpus/g6_l4/vllm-0.31.0__llama-3.1-8b-instruct/stock/middle.py) | generated source, middle fragment |
