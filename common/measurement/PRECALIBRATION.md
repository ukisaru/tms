# Pre-calibration

## Purpose

Find the conditions under which **your** GPU can resolve the difference between stock and an individual, and fix them before measuring any individual.

Your board differs from ours in power limit, cooling and usable memory, so our settings do not carry over. Without this step, a difference of 0.1-1% cannot be told apart from clock drops, a change in the number of concurrent requests, or ordinary run-to-run spread. Pre-calibration uses stock only. It does not tune anything for the individual and is never repeated to obtain a better ratio.

| Step | Purpose of the step | Result to record |
|---|---|---|
| 1. Clock | Keep the GPU state constant, so that time is not a function of temperature and power | Clock, tolerance, power limit |
| 2. GPU memory | Keep the amount of work constant, so that stock and the individual run the same number of decode passes | `gpu_memory_utilization`, KV cache size, concurrency |
| 3. Stock spread | Know the smallest difference your setup can resolve | Spread, number of repetitions |

Do them in this order. Each step assumes the previous one. Redo all three when the GPU, driver, cooling, model or workload changes.

## Running it

```bash
python precalibrate.py clock  --model /path/to/Llama-3.1-8B-Instruct
python precalibrate.py memory --model /path/to/Llama-3.1-8B-Instruct
python precalibrate.py spread --model /path/to/Llama-3.1-8B-Instruct
```

Linux, the Python of the environment in `common/environment`, and root or password-less `sudo` for `nvidia-smi`. `clock` replaces earlier results of all steps; each step refuses to start until the previous one is ready. The clock lock is released at the end, also after an error. If the process is killed with SIGKILL, release it with `sudo nvidia-smi -rgc`. A clock lock that was set before is not restored.

| Command | What it does | Takes |
|---|---|---|
| `clock` | Scans clocks with whole-run generation as the load, picks the highest clock on the plateau, confirms it for 60 minutes | scan plus 1 hour |
| `memory` | Starts stock 3 times and reads the KV cache size from the log | 3 starts |
| `spread` | 10 stock processes, 1 warm-up and 3 timed calls each | 10 starts |

Several boards: run `clock` on each, take the lowest of the results, then confirm it on every board with `clock --clocks <MHz> --fixed`.

The plateau rule: level = median spread (coefficient of variation) of the lower half of the clocks that held; the chosen clock is the highest for which neither it nor any lower one exceeds 1.5 times that level. The whole table is kept in `precalibration.json`.

Prefix caching is switched off in these runs. The same prompts are generated again, and on a GPU with much memory a cache hit would remove the prefill being timed. Use the same setting when measuring individuals.

The script has been tested only against a simulated GPU and engine; it has not yet run on real hardware.

## 1. Clock

Follow [CLOCK_SELECTION.md](CLOCK_SELECTION.md). Read the power limit from your own GPU. Set the tolerance from the lowest clock seen under load at the chosen setting; do not widen it to accept more runs.

## 2. GPU memory

**Why:** the memory left for the KV cache decides how many requests run together. When that number falls below a threshold, the batch needs another pass of decode and the total time jumps. On our L4 one such step costs about 4 s of 18 s, far more than any individual changes.

1. Choose a `gpu_memory_utilization` at which vLLM starts with stock and the workload. Nothing else may use the GPU.
2. From the vLLM start-up log, record the available KV cache memory. Restart several times; the value should repeat.
3. Compute the number of requests that fit and the number of passes: `c = floor(KV bytes / (2112 tokens x 131072 bytes))`, `passes = ceil(16 / c)`. (2112 = 2048 input + 64 output tokens; 131072 = KV bytes per token for this model.)
4. Use the same setting for stock and the individual, and record both KV sizes. If the number of passes differs between them, the individual's memory use has changed the amount of work: report that together with the time.

## 3. Stock spread

**Why:** a ratio means nothing until it is larger than what stock does against itself.

1. At the fixed clock and memory setting, run stock end to end 10 times, one process each, one warm-up call before the timed calls.
2. Record median and range. Compare the first and second half for drift.
3. Choose the number of repetitions so that the standard error of the median is well below the difference you want to report. Keep the same number for stock and the individual.
4. If stock within one run varies by more than 0.5%, return to steps 1 and 2. Do not widen the line.

Reference from our machines (stock, 10 runs, end to end): range 0.019% on L4, 0.077% on A10G.

## Not needed by readers

| Our search also calibrates | Why you do not need it |
|---|---|
| Prediction of whole-run time (formula and constants) and the variants measured to fit it | Published values are whole-run measurements |
| Launch settings recorded from stock | Already written into the sources; re-recording would produce a different individual |
| Memory for two resident processes, parallel compilation, watchdog times | Needed only to run a search |
| Selection thresholds | Needed only to run a search |

The workload, the 0.5% stock line and the correctness checks are fixed and supplied; they are not calibrated.
