#!/usr/bin/env bash
# Run everything on one GPU (L4 or L40S). Needs sudo for nvidia-smi clock locking.
#   bash run_all.sh <tag> <locked SM MHz>     e.g.  bash run_all.sh l4 900   |   bash run_all.sh l40s 1200
# Writes environment/<tag>.txt, results/*_<tag>*.csv and results/raw/*.jsonl.
# The default-clock runs reset the lock (nvidia-smi -rgc); the script leaves the GPU unlocked at the end.
set -euo pipefail
cd "$(dirname "$0")"
TAG=$1; MHZ=$2; PY=${PYTHON:-python}
PLANS=environment/pr_plans_sm89_llama.json
mkdir -p results/raw
$PY environment/collect_env.py > environment/$TAG.txt
sudo nvidia-smi -lgc $MHZ,$MHZ
(cd benchmark && $PY check_correctness.py --plans ../$PLANS --csv ../results/correctness_$TAG.csv)
(cd benchmark && $PY replay_pr_plans.py --plans ../$PLANS --csv ../results/pr_plans_${TAG}_locked.csv --raw ../results/raw/pr_plans_${TAG}_locked.jsonl --clock "locked $MHZ MHz")
(cd benchmark && $PY compare_kernels.py --plans ../$PLANS --csv ../results/kernel_comparison_${TAG}_locked.csv --raw ../results/raw/kernel_comparison_${TAG}_locked.jsonl --clock "locked $MHZ MHz")
sudo nvidia-smi -rgc
(cd benchmark && $PY replay_pr_plans.py --plans ../$PLANS --csv ../results/pr_plans_${TAG}_default.csv --raw ../results/raw/pr_plans_${TAG}_default.jsonl --clock "default (not locked)")
(cd benchmark && $PY compare_kernels.py --plans ../$PLANS --csv ../results/kernel_comparison_${TAG}_default.csv --raw ../results/raw/kernel_comparison_${TAG}_default.jsonl --clock "default (not locked)")
echo finished
