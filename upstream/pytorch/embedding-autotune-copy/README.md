# Compile-time autotuning allocates a full-size copy of the embedding table: same effect on every GPU and PyTorch version tested

Reported upstream: [pytorch/pytorch#209762](https://github.com/pytorch/pytorch/issues/209762).

While a model is compiled with `torch.compile`, Inductor benchmarks the generated kernels on example inputs
(`autotune_at_compile_time`, which vLLM switches on). For the kernel that reads the embedding table, the example is a second,
random, full-size buffer: 1,002 MiB for the 128,256 x 4,096 bfloat16 table of Llama-3.1-8B. The kernel only gathers rows of the
table, so a one-row example is enough to time it. vLLM counts that buffer in the start-up memory peak and gives less memory to the KV cache.

**F010** ([F010.md](F010.md), code in [code/f010_apply.py](code/f010_apply.py)) makes that example one row and fills the example
indices with 0. The model weights and the tensors used at run time are not changed.

**Result.** The saving does not depend on the GPU or on the PyTorch version:
- PyTorch alone: the extra memory of compilation falls by exactly the size of the table, 1,002.0 MiB, on PyTorch 2.10, 2.16 and nightly 2.17.
- vLLM: the KV cache grows by about 0.25 GiB (0.19 to 0.26) on A10G, L4 and RTX PRO 4500 Blackwell, with PyTorch 2.10, 2.13 and 2.16.

## 1. vLLM: KV cache, stock -> with the change (GiB)

Llama-3.1-8B-Instruct, bfloat16, one GPU, gpu_memory_utilization 0.9, input 2,048 tokens, output 64, prefix caching off,
compile cache off (every run compiles). Each cell links to its folder with all logs.

| GPU (AWS instance, clock) | PyTorch 2.10 (vLLM 0.19.0) | PyTorch 2.13 (vLLM 0.31.0) | PyTorch 2.16 (vLLM 0.35.0) |
|---|---|---|---|
| A10G (g5.4xlarge, 1590 MHz) | [3.67 -> 3.86 (**+0.19**)<br>PyTorch only: 1002.0 MiB](results/g5_a10g/torch-2.10/README.md) | [3.08 -> 3.34 (**+0.26**)](results/g5_a10g/torch-2.13/README.md) | [3.64 -> 3.89 (**+0.25**)<br>PyTorch only: 1002.0 MiB](results/g5_a10g/torch-2.16/README.md) |
| L4 (g6.4xlarge, 900 MHz) | [3.66 -> 3.91 (**+0.25**)<br>check: 3.66 -> 3.86 (**+0.20**)](results/g6_l4/torch-2.10/README.md) | [3.08 -> 3.33 (**+0.25**)<br>check: 3.09 -> 3.34 (**+0.25**)](results/g6_l4/torch-2.13/README.md) | [3.62 -> 3.88 (**+0.26**)<br>check: 3.62 -> 3.88 (**+0.26**)](results/g6_l4/torch-2.16/README.md) |
| RTX PRO 4500 Blackwell (g7.4xlarge, 727 MHz) | not run | not run | [check: 12.03 -> 12.28 (**+0.25**)](results/g7_rtxpro4500/torch-2.16/README.md) |

- First value: measured runs. `check:` the same comparison run with nothing but this repository ([section 4](#4-run-the-controlled-experiment-yourself)).
- Where vLLM prints it (vLLM 0.31.0 and later), the start-up peak activation falls by the same amount, for example
  1.54 -> 1.29 GiB (L4, 2.13) and 1.06 -> 0.81 GiB (RTX PRO 4500, 2.16).
- F010 applied to 1 of the 33 graphs that vLLM compiles (the graph with the embedding), on every version.
- The RTX PRO 4500 has about 12 GiB of KV cache, four times the other two GPUs; the gain is the same +0.25 GiB.
- On A10G the change is not F010 in every cell; see the README of each cell.
- Every value: [matrix.json](matrix.json).

**Throughput (L4, measured runs).** Same requests, time to finish all of them (median), stock -> stock + F010:
- PyTorch 2.10: 145.949 -> 143.282 s, **+1.9%** throughput (143 requests)
- PyTorch 2.13: 148.872 -> 143.760 s, **+3.6%** throughput (132 requests)
- PyTorch 2.16: 155.156 -> 149.989 s, **+3.4%** throughput (143 requests)
Measured with kernel launch settings fixed from a stock record (section 6); the check runs do not fix them and are not used for time.

## 2. PyTorch only (no vLLM)

[pytorch_only/repro.py](pytorch_only/repro.py): `nn.Embedding(128256, 4096)` followed by an RMSNorm, bfloat16, 8,192 tokens,
`torch.compile`. Extra peak allocated memory of the first call (compilation and one run), MiB.
A: eager. B: stock, compile-time autotuning on. C: compile-time autotuning off. D: B with F010.

| PyTorch | GPU | A | B | C | D | B - D | Outputs of B and D identical | Launch configurations chosen, B vs D |
|---|---|---|---|---|---|---|---|---|
| 2.10.0+cu128 | A10G | 320.0 | 1072.1 | 70.0 | 70.1 | **1002.0** | yes | same |
| 2.16.0+cu132 | A10G | 320.0 | 1072.1 | 70.0 | 70.1 | **1002.0** | yes | same |
| 2.17.0.dev20261214+cu132 | A10G | 320.0 | 1072.1 | 70.0 | 70.1 | **1002.0** | yes | same |

B - D by size of the table (hidden 4,096, bfloat16), MiB:

| PyTorch | 32,768 rows (256 MiB) | 65,536 (512 MiB) | 128,256 (1,002 MiB) | 262,144 (2,048 MiB) |
|---|---|---|---|---|
| 2.10.0+cu128 | 256.0 | 512.0 | 1002.0 | 2048.0 |
| 2.16.0+cu132 | 256.0 | 512.0 | 1002.0 | 2048.0 |
| 2.17.0.dev20261214+cu132 | 256.0 | 512.0 | 1002.0 | 2048.0 |

Details, allocation stack and generated code: [pytorch_only/README.md](pytorch_only/README.md); files in `results/g5_a10g/torch-*/pytorch_only/`.

## 3. Layout

```
code/            f010_apply.py (F010), f010_hook.py (wraps vLLM's Inductor compile), run_f010.py (stock vs stock + F010)
pytorch_only/    repro.py and its README (PyTorch only, conditions A-D)
env/torch-*/     environment of each PyTorch version: ENVIRONMENT.md, install_check.log, wheels_sha256.txt
model_sha256.txt SHA-256 of every model file used
results/<gpu>/<pytorch>/
    README.md        conditions and values of the cell
    vllm/            vLLM logs of stock and of the change (L4: measured/ and check/)
    pytorch_only/    run files of pytorch_only/repro.py (A10G)
matrix.json      every value of sections 1 and 2
```

## 4. Run the controlled experiment yourself

Both experiments run stock and the change in separate processes, with the same settings, the same inputs and caches off.

1. Build the environment of the PyTorch version: [env/torch-2.10](env/torch-2.10/ENVIRONMENT.md),
   [env/torch-2.13](env/torch-2.13/ENVIRONMENT.md), [env/torch-2.16](env/torch-2.16/ENVIRONMENT.md).
   Each was installed as written in a new venv and passed its check (`install_check.log`).
2. Model: `meta-llama/Llama-3.1-8B-Instruct` from Hugging Face (gated; accept the license and download it with your own account).
   Compare with [model_sha256.txt](model_sha256.txt). The requests are token ids, so no text is tokenized.
3. Lock the GPU clock (it changes the time, not the KV cache):

   ```bash
   sudo nvidia-smi -pm 1
   sudo nvidia-smi -lgc 1590,1590   # A10G
   sudo nvidia-smi -lgc 900,900     # L4
   sudo nvidia-smi -lgc 727,727     # RTX PRO 4500 Blackwell
   ```
4. vLLM, stock vs stock + F010:

   ```bash
   . ./env.sh            # from section 5 of ENVIRONMENT.md of the chosen version
   python code/run_f010.py compare --model /path/to/Llama-3.1-8B-Instruct --requests 143 --out results_mine
   ```

   143 requests of 2,048 token ids drawn with `random.Random(0)` from `[100, 30000)`, 64 output tokens each (greedy,
   `ignore_eos=True`). Each mode starts the engine, makes 1 warm-up and 3 timed generations, then one generation of 1 token with
   log-probabilities. Both modes go through `code/f010_hook.py`, which wraps vLLM's Inductor compile call and switches the Inductor
   caches off; only stock + F010 applies F010 inside it. `--repeats N` runs N pairs. A pair takes about 25 minutes on L4 at 900 MHz.

   Expected: `results_mine/summary.md` shows the KV cache of stock + F010 about 0.25 GiB larger than stock, and F010 applied in
   1 of 33 compiled graphs.
5. PyTorch only:

   ```bash
   python pytorch_only/repro.py all --out results_pt
   ```

   Expected: B - D = 1002.0 MiB for the 128,256 x 4,096 table.

## 5. Software

| PyTorch | vLLM | Triton | CUDA | Environment |
|---|---|---|---|---|
| 2.10.0+cu128 | 0.19.0 | 3.6.0 | 12.8 | [env/torch-2.10](env/torch-2.10/ENVIRONMENT.md) |
| 2.13.0+cu130 | 0.31.0 | 3.7.1 | 13.0 | [env/torch-2.13](env/torch-2.13/ENVIRONMENT.md) |
| 2.16.0+cu132 | 0.35.0 | 3.9.0 | 13.2 | [env/torch-2.16](env/torch-2.16/ENVIRONMENT.md) |

All: Ubuntu 24.04.5, Python 3.12.3, NVIDIA driver 595.112.07. PyTorch-only runs also on 2.17.0.dev20261214+cu132.
The PyTorch 2.16.0 wheels are a release candidate from the PyTorch test index; the files there were replaced after our download,
and `env/torch-2.16/wheels_sha256.txt` identifies the files used.

## 6. Notes on the records

- **Measured runs** (L4 `vllm/measured/`, A10G `vllm/`) used our own measurement tool. On L4 it fixed the kernel launch settings of
  stock and of stock + F010 from a record made on a stock run of the same stack. `code/run_f010.py` lets Inductor choose them in both
  modes (L4 `vllm/check/`, RTX PRO 4500).
- **L4, PyTorch 2.10:** measured +0.25 GiB, check +0.20 GiB (stock + F010 3.91 vs 3.86 GiB; stock 3.66 in both).
- **L4, PyTorch 2.13, measured:** 132 requests; all other runs 143 (L4, RTX PRO 4500) or 156 (A10G). The KV cache is set at start-up
  and does not depend on the number of requests.
- Logs: local paths replaced by `<model-dir>`, `<work>`, `$VENV`, `/path/to/...`; file names changed to `stock_runN.log` and
  `f010_runN.log` / `change_runN.log`. The contents are otherwise unchanged, except where a cell README says so.
