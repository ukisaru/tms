#!/bin/bash
# Runs every measurement of this folder and writes the raw output to ./results.
# PY216 = python of the torch 2.16 + vLLM 0.35 environment, PY213 = python of torch 2.13 + vLLM 0.31,
# MODEL = local path of Llama-3.1-8B-Instruct. Run on an idle GPU.
set -u
D=$(cd "$(dirname "$0")" && pwd); O=$D/../results; mkdir -p $O; cd $D
nvidia-smi > $O/00_nvidia_smi.txt 2>&1
$PY216 -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version())" > $O/00_versions.txt 2>&1
$PY213 -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version())" >> $O/00_versions.txt 2>&1
timeout 120 $PY216 probe_pg.py > $O/10_pg_t216_default.txt 2>&1
timeout 120 $PY213 probe_pg.py > $O/11_pg_t213_default.txt 2>&1
for e in "X=1" "TORCH_DIST_USE_NCCL2=0" "BK=nccl-lazy" "NCCL_CUMEM_ENABLE=0" "NCCL_BUFFSIZE=65536" "NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=65536"; do
  echo "== env: $e" >> $O/20_pg2_t216_env.txt; env $e timeout 120 $PY216 probe_pg2.py x >> $O/20_pg2_t216_env.txt 2>&1
done
for m in h f hf; do echo "== drop hooks: $m" >> $O/21_pg2_t216_hooks.txt; timeout 120 $PY216 probe_pg2.py $m >> $O/21_pg2_t216_hooks.txt 2>&1; done
NCCL_DEBUG=INFO timeout 120 $PY216 probe_pg2.py x > $O/22_pg2_t216_nccl_debug.txt 2>&1
U=0.9 timeout 400 $PY216 probe_vllm_init.py > $O/30_vllm_init_t216_default.txt 2>&1
NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=65536 U=0.9 timeout 400 $PY216 probe_vllm_init.py > $O/31_vllm_init_t216_nccl_env.txt 2>&1
VLLM_DISTRIBUTED_USE_SPLIT_GROUP=1 U=0.9 timeout 400 $PY216 probe_vllm_init.py > $O/32_vllm_init_t216_split_group.txt 2>&1
