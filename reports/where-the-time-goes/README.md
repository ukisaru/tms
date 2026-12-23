# Outside the compiler: what else decides LLM serving time

Report page: https://tugw.jp/reports/where-the-time-goes/

Besides the compiled code, the serving time depends on how vLLM sizes its KV cache, which requests it admits, and which kernels it uses outside the compiled graph. The report has two cases:

- **Case 1. Faster steps or fewer steps** (A10G, December 16–17): this folder. Reported in [vLLM RFC #68546](https://github.com/vllm-project/vllm/issues/68546) and [PyTorch #210220](https://github.com/pytorch/pytorch/issues/210220).
- **Case 2. Admit to finish + tuned decode: use all the memory, admit only what can finish, tune the decode kernels** (four GPUs, December 22–23): [`admit-to-finish/`](admit-to-finish/). Five changes outside the compiler (factors [F011](../../factors/F011_decode_size_autotune.md)–[F015](../../factors/F015_reserve_output_at_admission.md)) that beat the best code TMS found on all four GPUs.

## Case 1. Faster steps or fewer steps

The end-to-end time of a batch in vLLM is the number of scheduler steps times the time per step. How many requests run at once, which the KV cache memory decides, sets the number of steps. The kernels set the time per step. Splitting each measurement this way shows which of the two a change actually moved.

## Results (PyTorch 2.13.0, vLLM 0.31.0, NVIDIA A10G, Llama-3.1-8B-Instruct)

| Configuration | Runs (timings) | Time, median | vs. stock | KV cache | Max running | Scheduler steps | Time per step vs. stock | First tokens equal to stock |
|---|---|---|---|---|---|---|---|---|
| stock | 3 (9) | 113.602 s | — | 27,456 tokens | 13 | 3,224 | — | 156/156 |
| decode_size_autotune | 3 (9) | 110.437 s | −2.79% | 27,456 tokens | 13 | 3,224 | −2.8% | 156/156 |
| autotune_everywhere | 1 (3) | 132.126 s | +16.3% | 25,312 tokens | 12 | 3,612 | +3.8% | 152/156 |
| lm_head_triton | 3 (9) | 113.557 s | −0.04% | 27,456 tokens | 13 | 3,224 | −0.04% | 156/156 |
| fewer_cudagraph_sizes | 1 (3) | 111.898 s | −1.50% | 30,416 tokens | 14 | 3,160 | +0.5% | 156/156 |
| kv_cache_fp8 | 3 (9) | 96.132 s | −15.4% | 49,248 tokens | 23 | 1,880 | +45% | 150/156 |

- Scheduler steps are counted over the whole run: the warm-up generate, the 3 timed generates and a final 1-token pass. Every configuration has the same structure, so the ratio of steps is the ratio per generate. Time per step vs. stock = (time ratio) / (steps ratio).
- `decode_size_autotune` and `lm_head_triton`: all 9 timings are shorter than all 9 timings of stock.
- Per-run values: [`results/runs.csv`](results/runs.csv).

## Configurations

Each file in [`configs/`](configs/) is the set of extra `LLM()` arguments.

| File | Change |
|---|---|
| `stock.json` | none (prefix caching off, as in every configuration) |
| `decode_size_autotune.json` | `compile_sizes=[8, 16]`: compile the decode batch sizes separately; vLLM 0.31.0 applies max-autotune and coordinate-descent tuning to single-size compiles |
| `autotune_everywhere.json` | max-autotune and coordinate-descent tuning for the whole dynamic-shape graph |
| `fewer_cudagraph_sizes.json` | capture CUDA graphs only for sizes 1, 2, 4, 8, 16 |
| `kv_cache_fp8.json` | KV cache in fp8 (vLLM switches the attention backend to FlashInfer). FlashInfer compiles at start-up: set `CUDA_HOME` to a CUDA toolkit whose headers match its compiler |

`lm_head_triton` replaces the lm_head matrix multiply (M 12–16 × K 4,096 → N 128,256) with a Triton kernel (BLOCK_N 64, BLOCK_K 128, 4 warps, 5 stages). That kernel alone took 2,089–2,097 µs against 2,179–2,185 µs for cuBLAS (−4.0 to −4.3%). The code that swaps it into vLLM is not in this folder.

## Run it yourself

Conditions, environment and the runner are shared with the other studies on A10G: [`../../upstream/common/g5-a10g/`](../../upstream/common/g5-a10g/).

```
python ../../upstream/common/g5-a10g/run_vllm.py --model <Llama-3.1-8B-Instruct> --kw "$(cat configs/stock.json)" --out stock_1.json
python ../../upstream/common/g5-a10g/run_vllm.py --model <Llama-3.1-8B-Instruct> --kw "$(cat configs/decode_size_autotune.json)" --out decode_1.json
```

Use a fresh process for every run, lock the SM clock (1,590 MHz on A10G) before each, and alternate the configurations.

## PyTorch 2.16

With PyTorch 2.16.0 and vLLM 0.35.0 (`NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=65536`, extensible KV cache off), `decode_size_autotune` lowered the KV cache from 3.49 to 3.35 GiB, because the extra compilations raise the memory peak that vLLM measures at start-up. The run crossed the concurrency step: 68 preemptions and 118.99 s against 111.94 s for stock (a single run of this configuration).
