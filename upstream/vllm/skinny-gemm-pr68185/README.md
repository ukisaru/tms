# Decode skinny GEMMs of vLLM PR #68185 under the PR's weight-rotation timing

vLLM [PR #68185](https://github.com/vllm-project/vllm/pull/68185) adds a Triton GEMM and per-GPU tables of
launch settings for decode-sized BF16 linear layers. Our earlier numbers in the PR thread came from
Inductor's autotuning, where the weight is reused between calls; the author's entries were timed with weights
rotated through 512 MB so they load from DRAM. This folder repeats the comparison under the PR's own timing,
on the two SM89 GPUs the PR's table covers (L40S, L4), for Llama-3.1-8B-Instruct (TP=1, bf16, no bias).

Nothing in this folder is part of the TMS search. The TMS kernels are copies of kernels from published
generated sources (paths in each file).

## What is compared

| | Implementation | Where |
|---|---|---|
| F.linear | cuBLAS through `torch.nn.functional.linear` (the PR's baseline) | `benchmark/common.py` |
| inductor | `torch.compile(F.linear, mode="max-autotune-no-cudagraphs")`, compiled for each exact (M, N, K) | `benchmark/common.py` |
| pr_table | the PR's kernel with the PR's SM89 table entry, where the table has one | `kernels/pr_skinny_gemm.py`, `environment/pr_plans_sm89_llama.json` |
| pr_tuned | the PR's kernel with the best config of the PR's own `--tune` grid, tuned here under the PR's timing | same |
| tms | L40S: kernel of individual Y_10; L4: kernel of individual Y_01; lm_head on both: a Triton GEMM | `kernels/tms_l40s.py`, `kernels/tms_l4.py`, `kernels/tms_lm_head.py` |

Shapes (weight [N, K]): qkv (6144, 4096), o_proj (4096, 4096), gate_up (28672, 4096), down (4096, 14336),
lm_head (128256, 4096). M = 8 and 16, the CUDA graph sizes of decode with up to 16 running requests.

TMS kernels, structure:

- L40S (Y_10): one program per (BLOCK_N columns, K slice, 16 rows), BLOCK_K up to 512, activation tile
  loaded `evict_last`, weight optionally `evict_first`, split-K combined through an fp32 workspace or by fp32
  `atomic_add`. Settings used here (chosen per shape by the individual's own first-use timing, `tune()`):
  qkv and o_proj (BN 16, BK 512, split 1, 4 warps, 2 stages); gate_up (16, 512, split 4, 4 warps, 1 stage,
  `evict_first`, fp32 atomic); down (32, 512, split 1, 8 warps, 1 stage, `evict_first`). BLOCK_K 512, split-K
  and the eviction hint are outside the PR's grid (BLOCK_K 64/128, no split-K).
- L4 (Y_01): one program per (BLOCK_N columns, K slice), 16-row tile, weight `evict_first`, split-K through an
  fp32 workspace. Settings per shape in `kernels/tms_l4.py`. In the individual these GEMMs run next to a
  side-stream kernel that reads the next layer's weight into L2; that kernel is not included here.

## Timing

`graph_time_us` of the PR's `benchmarks/kernels/benchmark_triton_skinny_gemm.py`: one CUDA graph calls the GEMM
once per weight copy and is replayed 20 times; the result is µs per call.

- A_dram: weight copies totalling >= 512 MB (the PR's condition; 2 copies for lm_head, 3 for gate_up).
- B_reuse: the same number of calls on one weight. L2 is 96 MB on L40S and 48 MB on L4, so qkv (50.3 MB)
  and o_proj (33.6 MB) can stay in L2 on L40S; gate_up, down and lm_head cannot on either GPU.

Every implementation is timed 6 times per condition (`compare_kernels.py`) or 5 times (`replay_pr_plans.py`),
rotating and reversing the order between rounds. Each timing is stored in `results/raw/` with its round,
position in the order, SM clock, power, temperature, power limit and active clock event reasons, read with
`nvidia-smi` right after the timing. Runs with the SM clock locked (`nvidia-smi -lgc`) and with default clocks.

Accuracy: every implementation's bf16 output against `x.float() @ w.float().T`; max |out − ref| / max |ref| must
be below 1e-2 (the PR benchmark's check). `results/correctness_<gpu>.csv`.

## Results

### L40S (AWS g6e.4xlarge, SM clock locked at 1,200 MHz)

**The PR's SM89 entries for the Llama shapes, re-timed against F.linear** (`results/pr_plans_l40s_locked.csv`):
95 entries; 51 faster by more than 5%; 39 slower than F.linear; speedup 0.59x to 1.23x.

| Shape | Entries | > 1.05x | < 1.00x | M of the entries slower than F.linear |
|---|---|---|---|---|
| qkv | 16 | 4 | 12 | 72 80 88 96 104 112 120 128 168 184 192 200 |
| o_proj | 12 | 5 | 7 | 80 104 112 120 128 144 192 |
| gate_up | 22 | 16 | 4 | 56 120 128 208 |
| down | 14 | 4 | 10 | 80 88 104 112 128 144 152 168 176 192 |
| lm_head | 31 | 22 | 6 | 200 208 216 224 232 240 |

The PR reports all 362 SM89 entries at 1.032x to 1.225x on its L40S. The software of the PR's runs is not
stated in the PR; ours is in `environment/l40s.txt` (torch 2.13.0+cu130, cuBLAS 13.1.1.3, Triton 3.7.1).

**Four implementations, M = 8 and 16** (`results/kernel_comparison_l40s_locked.csv`; µs per call, median of 6,
in brackets vs. F.linear):

A_dram (weights from DRAM):

| Shape | M | F.linear | inductor | pr_table | pr_tuned | tms | Fastest |
|---|---|---|---|---|---|---|---|
| qkv | 8 | 75.25 | 73.16 (−2.77%) | no entry | 72.10 (−4.18%) | 72.29 (−3.92%) | pr_tuned |
| qkv | 16 | 75.27 | 73.24 (−2.71%) | no entry | 72.16 (−4.14%) | 71.82 (−4.59%) | tms |
| o_proj | 8 | 52.75 | 48.56 (−7.95%) | no entry | 48.88 (−7.34%) | 49.06 (−7.00%) | inductor |
| o_proj | 16 | 52.80 | 48.53 (−8.08%) | no entry | 48.91 (−7.37%) | 48.58 (−7.99%) | inductor |
| gate_up | 8 | 332.34 | 329.40 (−0.89%) | no entry | 328.95 (−1.02%) | 319.85 (−3.76%) | tms |
| gate_up | 16 | 335.03 | 330.96 (−1.21%) | no entry | 330.41 (−1.38%) | 319.80 (−4.54%) | tms |
| down | 8 | 169.36 | 169.70 (+0.20%) | no entry | 165.22 (−2.45%) | 161.46 (−4.66%) | tms |
| down | 16 | 169.85 | 167.22 (−1.55%) | no entry | 165.75 (−2.41%) | 160.92 (−5.25%) | tms |
| lm_head | 8 | 1466.42 | 1452.28 (−0.96%) | 1442.93 (−1.60%) | 1442.96 (−1.60%) | 1451.01 (−1.05%) | pr_table |
| lm_head | 16 | 1481.70 | 1464.08 (−1.19%) | no entry | 1456.72 (−1.69%) | 1464.90 (−1.13%) | pr_tuned |

B_reuse (same weight every call):

| Shape | M | F.linear | inductor | pr_table | pr_tuned | tms | Fastest |
|---|---|---|---|---|---|---|---|
| qkv | 8 | 40.13 | 28.23 (−29.64%) | no entry | 24.33 (−39.36%) | 36.36 (−9.38%) | pr_tuned |
| qkv | 16 | 41.72 | 27.96 (−32.97%) | no entry | 27.68 (−33.66%) | 41.64 (−0.18%) | pr_tuned |
| o_proj | 8 | 35.06 | 18.05 (−48.52%) | no entry | 17.57 (−49.90%) | 28.85 (−17.71%) | pr_tuned |
| o_proj | 16 | 35.84 | 17.72 (−50.56%) | no entry | 22.94 (−36.00%) | 32.90 (−8.20%) | inductor |
| gate_up | 8 | 332.48 | 329.13 (−1.01%) | no entry | 328.54 (−1.18%) | 319.85 (−3.80%) | tms |
| gate_up | 16 | 335.55 | 331.40 (−1.24%) | no entry | 330.54 (−1.49%) | 319.40 (−4.81%) | tms |
| down | 8 | 168.67 | 169.00 (+0.20%) | no entry | 164.82 (−2.28%) | 160.85 (−4.64%) | tms |
| down | 16 | 169.02 | 168.32 (−0.41%) | no entry | 165.28 (−2.21%) | 160.33 (−5.14%) | tms |
| lm_head | 8 | 1466.33 | 1452.63 (−0.93%) | 1442.16 (−1.65%) | 1442.38 (−1.63%) | 1451.19 (−1.03%) | pr_table |
| lm_head | 16 | 1481.40 | 1463.83 (−1.19%) | no entry | 1456.52 (−1.68%) | 1464.55 (−1.14%) | pr_tuned |

- The PR's table has an entry for one of the 20 cases (lm_head, M = 8): −1.60%, under the PR's 5% rule.
- With the PR's own grid, o_proj at M = 8 and 16 is 7.3% faster than F.linear on L40S.
- Inductor's max-autotune picks a Triton template in all 20 cases on L40S.
- gate_up and down: the TMS kernel is 2.3–3.3% faster than the best config of the PR's grid, in both conditions.
- When the weight fits in L2 (qkv, o_proj under B_reuse) the order changes: the PR kernel and Inductor gain
  30–50% over F.linear, the TMS kernel 0–18%.
- Accuracy: 135 checks, all pass, largest relative error 3.6e-3 (`results/correctness_l40s.csv`).

### L4 (AWS g6.4xlarge, SM clock locked at 900 MHz)

The L4 numbers come from our run of 2026-12-24 (10:12–10:20 JST) with the first version of these scripts,
before they were split into the files of this folder. Same kernels, settings, timing function, weight copies,
rounds (6 and 5), order rotation and replays (20); no other process on the GPU. Differences in the raw files:
the GPU state was read once per (shape, M, condition) and once per PR entry instead of after every timing, and
the PR-entry rounds are kept as min and max only (`results/raw/*_l4_*.jsonl`, format of that version:
`kind` = env / block / sample / cond_end / end, `state` = "temperature, SM clock, memory clock, power, power
limit, clock event reasons"). `bash run_all.sh l4 900` reproduces them with this folder's code.

**The PR's SM89 entries for the Llama shapes, re-timed against F.linear** (`results/pr_plans_l4_locked.csv`):
95 entries; 27 faster by more than 5%; 52 slower than F.linear; speedup 0.60x to 1.18x.
With default clocks: 29 and 55, 0.68x to 1.15x (`results/pr_plans_l4_default.csv`).

| Shape | Entries | > 1.05x | < 1.00x | M of the entries slower than F.linear |
|---|---|---|---|---|
| qkv | 16 | 4 | 12 | 72 80 88 96 104 112 120 128 168 184 192 200 |
| o_proj | 12 | 0 | 9 | 72 80 96 104 112 120 128 144 192 |
| gate_up | 22 | 5 | 13 | 56 72 96 120 128 136 152 160 168 176 184 192 208 |
| down | 14 | 0 | 8 | 104 112 128 144 152 168 176 192 |
| lm_head | 31 | 18 | 10 | 72 96 200 208 216 224 232 240 248 256 |

**Four implementations, M = 8 and 16** (`results/kernel_comparison_l4_locked.csv`):

A_dram (weights from DRAM):

| Shape | M | F.linear | inductor | pr_table | pr_tuned | tms | Fastest |
|---|---|---|---|---|---|---|---|
| qkv | 8 | 207.46 | 207.41 (−0.02%) | no entry | 203.80 (−1.76%) | 204.10 (−1.62%) | pr_tuned |
| qkv | 16 | 209.52 | 209.57 (+0.02%) | no entry | 204.33 (−2.48%) | 204.57 (−2.36%) | pr_tuned |
| o_proj | 8 | 139.37 | 139.34 (−0.02%) | no entry | 135.99 (−2.42%) | 140.53 (+0.84%) | pr_tuned |
| o_proj | 16 | 139.89 | 139.85 (−0.03%) | no entry | 136.23 (−2.62%) | 142.16 (+1.62%) | pr_tuned |
| gate_up | 8 | 961.63 | 961.66 (+0.00%) | no entry | 928.61 (−3.43%) | 930.81 (−3.21%) | pr_tuned |
| gate_up | 16 | 972.18 | 972.19 (+0.00%) | no entry | 934.87 (−3.84%) | 937.42 (−3.58%) | pr_tuned |
| down | 8 | 475.21 | 475.21 (−0.00%) | no entry | 470.64 (−0.96%) | 479.03 (+0.80%) | pr_tuned |
| down | 16 | 477.17 | 477.24 (+0.01%) | no entry | 472.50 (−0.98%) | 485.13 (+1.67%) | pr_tuned |
| lm_head | 8 | 4191.96 | 4191.90 (−0.00%) | 4101.04 (−2.17%) | 4101.29 (−2.16%) | 4139.93 (−1.24%) | pr_table |
| lm_head | 16 | 4217.95 | 4219.29 (+0.03%) | no entry | 4137.77 (−1.90%) | 4172.48 (−1.08%) | pr_tuned |

B_reuse (same weight every call):

| Shape | M | F.linear | inductor | pr_table | pr_tuned | tms | Fastest |
|---|---|---|---|---|---|---|---|
| qkv | 8 | 82.82 | 82.76 (−0.08%) | no entry | 67.83 (−18.10%) | 70.14 (−15.31%) | pr_tuned |
| qkv | 16 | 88.51 | 88.45 (−0.07%) | no entry | 88.29 (−0.26%) | 82.50 (−6.80%) | tms |
| o_proj | 8 | 65.35 | 65.54 (+0.28%) | no entry | 62.52 (−4.32%) | 57.59 (−11.88%) | tms |
| o_proj | 16 | 68.11 | 68.26 (+0.23%) | no entry | 70.13 (+2.97%) | 68.39 (+0.41%) | F.linear |
| gate_up | 8 | 961.31 | 961.37 (+0.01%) | no entry | 928.15 (−3.45%) | 930.76 (−3.18%) | pr_tuned |
| gate_up | 16 | 971.32 | 971.49 (+0.02%) | no entry | 934.49 (−3.79%) | 937.45 (−3.49%) | pr_tuned |
| down | 8 | 475.48 | 475.50 (+0.01%) | no entry | 470.76 (−0.99%) | 479.31 (+0.81%) | pr_tuned |
| down | 16 | 477.41 | 477.41 (+0.00%) | no entry | 472.48 (−1.03%) | 485.31 (+1.65%) | pr_tuned |
| lm_head | 8 | 4192.24 | 4192.55 (+0.01%) | 4101.25 (−2.17%) | 4100.99 (−2.18%) | 4140.40 (−1.24%) | pr_tuned |
| lm_head | 16 | 4217.77 | 4219.60 (+0.04%) | no entry | 4137.77 (−1.90%) | 4173.56 (−1.05%) | pr_tuned |

- Inductor's max-autotune does not run on L4: Inductor skips it ("not enough SMs", 58 SMs) and calls cuBLAS,
  so the inductor column equals F.linear in all 20 cases.
- The PR's table entry for lm_head M = 8 is −2.2% on L4 (−1.6% on L40S), under the 5% rule on both GPUs.
- Under A_dram the best config of the PR's grid is the fastest in 9 of 10 cases, 1.0–3.8% faster than F.linear.
- The TMS kernel (without its L2 prefetch) is within 0.1–4.4% of the PR's best config under A_dram; under
  B_reuse it is fastest for qkv M = 16 (−6.8%) and o_proj M = 8 (−11.9%).
- Accuracy: 136 checks, all pass, largest relative error 3.5e-3 (`results/correctness_l4.csv`).

### Both GPUs

| | L4 | L40S |
|---|---|---|
| PR entries (Llama shapes) > 1.05x / < 1.00x of 95 | 27 / 52 | 51 / 39 |
| Inductor max-autotune | skipped, cuBLAS | Triton template |
| Fastest under A_dram, 10 cases | pr_tuned 9, pr_table 1 | tms 5, inductor 2, pr_tuned 2, pr_table 1 |
| Largest relative error | 3.5e-3 | 3.6e-3 |

## Measurement notes

- L40S with default clocks: every timing of `*_l40s_default.*` was followed by an SM clock reading of 405 MHz,
  and F.linear took 1.5–2x its time at 1,200 MHz. These runs are kept in `results/` and are **not** used for
  comparison.
- L4 runs at its 72 W power limit under load; with default clocks its SM clock changes with what ran before
  (also noted by the PR author): the default-clock run read 1,455–1,725 MHz after the conditions, and its B_reuse
  timings move with it. The locked run read 900 MHz after every condition and is the one compared above.
- The PR kernel and the TMS kernels are called directly, not through vLLM. Inductor is compiled for each exact
  (M, N, K) with static shapes.
- `pr_tuned` is tuned on the same machine under A_dram with the PR's grid; it shows what the PR's method would
  put in the table for these shapes, not an entry of the PR.

## Run it

Python 3.12, torch 2.13.0 (CUDA 13.0), Triton 3.7.1, one L4 or L40S, `sudo` for `nvidia-smi -lgc`.

```
bash run_all.sh l40s 1200      # or: bash run_all.sh l4 900
```

`run_all.sh` writes `environment/<gpu>.txt`, checks accuracy, re-times the PR entries and compares the
implementations with the clock locked, then repeats the timings with default clocks. About 15 minutes on L40S.
To re-pick the L40S TMS settings as the individual does: `python -c "import sys; sys.path.insert(0,'kernels');
import tms_l40s; print(tms_l40s.tune(28672, 4096))"`.

`environment/extract_pr_plans.py` rebuilds `environment/pr_plans_sm89_llama.json` from the PR commit in
`environment/pr_commit.txt`.

## Files

| Path | Content |
|---|---|
| `benchmark/replay_pr_plans.py` | the PR's SM89 entries for the Llama shapes vs. F.linear |
| `benchmark/compare_kernels.py` | five implementations, two cache conditions |
| `benchmark/check_correctness.py` | errors against FP32 |
| `benchmark/common.py` | shapes, timing, implementations, GPU state |
| `kernels/` | PR kernel and grid, TMS kernels with their settings |
| `results/pr_plans_<gpu>_<clock>.csv` | one row per PR entry: M, N, K, config, F.linear and PR µs (median, min, max), speedup, 5% rule |
| `results/kernel_comparison_<gpu>_<clock>.csv` | one row per (shape, M, condition, implementation), with "no entry" rows |
| `results/correctness_<gpu>.csv` | max relative error, criterion, pass |
| `results/raw/*.jsonl` | every timing with round, order and GPU state |
| `environment/` | GPU and software of each run, PR commit, PR table entries |
