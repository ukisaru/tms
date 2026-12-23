#!/usr/bin/env bash
# All runs of one GPU in the order we used: configurations alternated in 3 rounds, a fresh process and a locked SM clock for every run.
#   bash run_all.sh <a10g|l4|l40s|rtxpro4500> <path to Llama-3.1-8B-Instruct> [out dir]
# Outputs: <out>/<configuration>_r<round>.json. Then: python ../analysis/collect.py <GPU name> <out> > my_runs.csv
# Keep the order: the first run on a machine compiles with an empty Inductor cache and gets about 0.25 GiB less KV cache (see README).
set -u
G=$1; M=$2; OUT=${3:-out}
case $G in
  a10g)       MHZ=1590; N=156; U=0.9;    CFGS="stock decode_size_autotune lm_head_triton no_cudagraph_estimate no_cudagraph_estimate_reserve_output admit_to_finish_tuned_decode";;   # the 8,192 and fixed-KV configurations: run by hand
  l4)         MHZ=900;  N=143; U=0.9;    CFGS="stock decode_size_autotune attention_by_step lm_head_triton admit_to_finish_tuned_decode";;
  l40s)       MHZ=1200; N=156; U=0.4478; CFGS="stock decode_size_autotune attention_by_step lm_head_triton admit_to_finish_tuned_decode";;
  rtxpro4500) MHZ=727;  N=156; U=0.6335; CFGS="stock decode_size_autotune attention_by_step lm_head_triton admit_to_finish_tuned_decode";;   # 727 requested, reads 720 MHz
  *) echo "GPU: a10g | l4 | l40s | rtxpro4500"; exit 1;;
esac
H=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
for r in 0 1 2; do
  for c in $CFGS; do
    sudo nvidia-smi -lgc $MHZ,$MHZ >/dev/null
    echo "$(date +%T) $c r$r clock $(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader)"
    ( cd "$H/code"
      [ -f "$H/configs/$c.env" ] && . "$H/configs/$c.env"
      python run_case.py --model "$M" --kw "$(cat "$H/configs/$c.json")" --requests $N --gpu-memory-utilization $U --out "$OUT/${c}_r$r.json" )
  done
done
sudo nvidia-smi -rgc >/dev/null
