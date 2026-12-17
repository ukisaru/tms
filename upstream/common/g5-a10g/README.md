# Measurement conditions on NVIDIA A10G (AWS g5)

Shared by the folders in `upstream/` that were measured on A10G.

| Item | Value |
|---|---|
| Machine | AWS EC2 g5.4xlarge, one NVIDIA A10G 23 GB (sm_86, 80 SMs), us-east-1 |
| OS image | Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261103, driver 595.112.07 |
| Clock | SM clock locked at 1,590 MHz before every run (`sudo nvidia-smi -lgc 1590,1590`), checked before each run |
| Model | Llama-3.1-8B-Instruct, bfloat16, offline (`HF_HUB_OFFLINE=1`) |
| torch 2.13 stack | torch 2.13.0+cu130, Triton 3.7.1, vLLM 0.31.0 ([env/torch-2.13_vllm-0.31.0/](env/torch-2.13_vllm-0.31.0/)) |
| torch 2.16 stack | torch 2.16.0+cu132, Triton 3.9.0, vLLM 0.35.0 ([env/torch-2.16_vllm-0.35.0/](env/torch-2.16_vllm-0.35.0/)) |
| Workload | 156 requests submitted at once, 2,048 random input tokens each (`random.Random(0)`), 64 output tokens (`ignore_eos`), greedy, prefix caching off, `max_model_len` 2,176, `gpu_memory_utilization` 0.9 |
| One run | a fresh process; one warm-up generate, then 3 timed generates |
| Repetition | 3 runs per configuration, configurations alternated in 3 rounds, so 9 timings each |

Each `env/` folder has `pip_freeze.txt` and `collect_env.txt`; the torch 2.16 folder also has the requirements and the SHA-256 of every wheel installed.

`run_vllm.py` runs one measurement of this workload with any extra `LLM()` arguments (`--kw`) and records the times, KV cache size, scheduler steps, preemptions and first output tokens.
