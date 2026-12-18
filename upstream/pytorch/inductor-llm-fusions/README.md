# Inductor code-generation changes for LLM decode: −1.5% end-to-end time in vLLM on A10G

Upstream: [pytorch/pytorch#210220](https://github.com/pytorch/pytorch/issues/210220). Comment on #141265: [#issuecomment-7840687263](https://github.com/pytorch/pytorch/issues/141265#issuecomment-7840687263). Related: [pytorch/pytorch#141265](https://github.com/pytorch/pytorch/issues/141265) (RoPE q/k in one kernel).

This kit applies one fixed set of TorchInductor code-generation changes ("factors") to every graph piece that vLLM compiles, and measures vLLM end to end with and without them. The factor values are constants in `p1_factors/__init__.py`.

The changes that are active in the measured runs:

- **RoPE for q and k in one Triton kernel**, one program per token; the cos/sin row is read once for all heads (`p1::rope_qk_tok`, `p1::rope_qk_tok_cs`).
- **Split-K Triton GEMM for M ≤ 16** with a static bf16 weight (decode), fixed-order reduction; `torch.mm` otherwise (`p1::mm_skinny`).
- **Persistent reduction for RMSNorm** with `reduction_numel ≤ 4096` (one read of the row).
- **Embedding as an ATen fallback** instead of an Inductor gather.
- **Kernels autotune at run time** (`triton.autotune_at_compile_time=False`), and `memory_planning=True`.
- A fixed set of scheduler-node order swaps and buffer row paddings (listed in the code).

## Result (Llama-3.1-8B-Instruct, bf16, one A10G, 156 requests × 2,048 in / 64 out)

Conditions and environment: [`../../common/g5-a10g/`](../../common/g5-a10g/). Three runs of 3 timings per arm, alternated in 3 rounds; every run is a fresh process with the Inductor caches disabled.

`stock-noat` is stock with only `triton.autotune_at_compile_time=False`. That setting alone changes the KV cache size (compile-time autotuning allocates example inputs that vLLM counts in its memory peak), so **`factors` vs `stock-noat` is the effect of the code-generation changes**; `factors` vs `stock` mixes in the KV change.

| torch / vLLM | arm | time, 9 timings | median | KV cache | max running | preemptions |
|---|---|---|---|---|---|---|
| 2.16.0 / 0.35.0 | stock | 114.092–114.114 s | 114.095 s | 26,432 tokens | 12 | 0 |
| | stock-noat | 111.950–111.962 s | 111.954 s | 28,416 tokens | 13 | 0 |
| | **factors** | **110.283–110.290 s** | **110.286 s** | 28,224 tokens | 13 | 0 |
| 2.13.0 / 0.31.0 | stock | 114.291–114.321 s | 114.304 s | 25,376 tokens | 12 | 0 |
| | stock-noat | 121.789–121.828 s | 121.803 s | 27,392 tokens | 13 | 56 |
| | **factors** | **112.071–112.087 s** | **112.082 s** | 30,352 tokens | 14 | 0 |

- **torch 2.16: factors vs stock-noat −1.49%**, same KV-cache concurrency (13), all 9 timings shorter.
- torch 2.13: stock-noat falls into a preemption cliff (KV 32 tokens below 13 × 2,112; see [`../../vllm/preemption-cliff/`](../../vllm/preemption-cliff/)), so the effect of the code-generation changes alone cannot be read from this pair. Against stock, factors is −1.94% (all 9 shorter), which includes the larger KV cache.
- On torch 2.16, the MLP row chunking does not match the generated code and is inactive (see below).
- The contribution of each change separately has not been measured.
- First output tokens: stock vs stock already differs between runs (156, 152, 152 of 156 equal on 2.13), from bf16 non-determinism; factors runs give 151–152 of 156 equal to the first stock run.
- On torch 2.16 the runs set `NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=65536` and turn off the extensible KV cache (see [`../nccl2-eager-communicators/`](../nccl2-eager-communicators/)).

Per-run JSON and logs: [`results/`](results/) (`S` stock, `N` stock-noat, `K` factors, `E` stock with vLLM's default extensible KV cache; `13`/`16` torch version).

## Layout

```
p1_factors/
  __init__.py         P1 values, install(), applied(), LOG
  ops.py              Triton custom ops: p1::rope_qk_tok, p1::rope_qk_tok_cs, p1::mm_skinny
  fx_passes.py        post-grad FX passes (RoPE joint, split-K GEMM) and the hook that appends them
  inductor_hooks.py   scheduler order swaps, layout padding, norm single-read heuristic, extern embedding lowering
  wrapper_rewrite.py  generated-wrapper rewrites (MLP row chunking, compile-time autotune off)
run_vllm.py           the measurement entry point
```

## Running

Requirements: vLLM built against the chosen torch, Triton, and a local model directory. The script sets the
environment itself (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, `TORCHINDUCTOR_COMPILE_THREADS=1`,
`VLLM_DISABLE_COMPILE_CACHE=1`, and the two NCCL variables for 2.16) before importing vLLM.

```
python run_vllm.py --model /path/to/Llama-3.1-8B-Instruct --mode stock   --torch 2.16 --out s.json
python run_vllm.py --model /path/to/Llama-3.1-8B-Instruct --mode factors --torch 2.16 --out f.json
python run_vllm.py --model /path/to/Llama-3.1-8B-Instruct --mode stock-noat --torch 2.16 --out n.json
```

- Each invocation is one fresh process: an engine build, 1 warm-up generate, then 3 timed generates. Alternate stock
  and factors runs, and fix the GPU clock (`nvidia-smi -lgc`) for comparisons.
- `--extensible-kv` (2.16 only) keeps vLLM's default for `enable_extensible_kv_cache` instead of forcing it off.
- `--mode stock-noat` is `stock` plus only `triton.autotune_at_compile_time=False` while the wrapper is generated.
  `factors` also sets this, and it removes the compile-time autotune allocations that otherwise lower the KV cache
  (P3). Comparing `factors` with `stock-noat` therefore isolates the speed factors; `factors` vs `stock` mixes the
  speed factors with the P3 memory effect.
- In every mode every piece is compiled with the Inductor caches disabled. Without this, a cache hit would skip the
  passes.

Output JSON:

| key | meaning |
|---|---|
| `total_us` | 3 values; wall time of each timed `llm.generate()` in microseconds |
| `first_tokens` | first greedy output token of each request (separate `max_tokens=1` call after timing) |
| `num_gpu_blocks` | KV cache blocks allocated by vLLM |
| `scheduler.preempt`, `scheduler.max_running` | preemptions and largest running batch (all generate calls) |
| `log.factors` | hit count per factor (definitions below) |
| `log.codegen` | call sites found in the generated wrapper code |
| `log.pieces` | one entry per compiled piece: `<fx node count>|<compile range>` |
| `versions` | python, torch, vllm, triton, CUDA, GPU |

## The factors

"Piece" means one Inductor compile of a vLLM graph piece. Llama-3.1-8B gives 33 per run: first, 31 middle, last.

| factor | value | what it does | `log.factors` counts |
|---|---|---|---|
| memory_planning | true | Inductor `memory_planning=True` (static memory pools in the wrapper) | pieces |
| order | frac 0.3, seed 2 | After fusion, and again after combo-kernel creation, adjacent scheduler nodes are swapped when an md5 hash of an origin-FX-node pair selects them and they share no buffer. Sets `reorder_for_peak_memory=False`. | swaps |
| layout_pad | frac 0.3, pad 64, seed 1 | A hash-selected 2-D+ `FlexibleLayout` buffer (not a graph output) gets row pitch `size[-1] + 64` | buffers padded |
| norm_single_read | one pass, <= 4096 | RMSNorm reductions (rsqrt origin) with constant `reduction_numel <= 4096` use a persistent reduction | reductions switched to persistent |
| rope_qk_joint | num_warps 4 | The q and k RoPE subgraph after the qkv GEMM becomes one Triton op, one program per token. The cos/sin row is read once per token for all heads. torch 2.13 graph form: `p1::rope_qk_tok` (gathers cos/sin by position). torch 2.16 graph form: `p1::rope_qk_tok_cs` (cos/sin are piece inputs). | pieces rewritten |
| ka216_form | true (2.16) | Enables the torch 2.16 graph forms of the passes above | pieces rewritten with the 2.16 form |
| small_m_gemm_form | split-K Triton, M <= 16 | Every `aten.mm(A, W^T)` with a static bf16 weight becomes `p1::mm_skinny`. At run time it uses a deterministic split-K Triton GEMM (fp32 workspace, fixed-order reduction) when M <= 16, and `torch.mm` otherwise. | GEMMs replaced |
| large_input_gather_lowering | extern | `aten.embedding` is lowered as an ATen fallback instead of an Inductor gather | extern embedding calls in the generated code |
| mlp_rows_chunk_skinny | 2048 | Rewrites the generated wrapper so that, when the token count exceeds 2048, the gate_up GEMM, activation and down GEMM run 2048 rows at a time. This lowers peak activation memory. | MLP regions rewritten |
| autotune_at_compile_time_off | true | `triton.autotune_at_compile_time=False` while the wrapper is generated: kernels autotune at run time on real arguments | wrapper generations |
| residual_into_gemm_epilogue | oproj_addmm | see "Inactive factors" | 0 |
| embed_norm_fused | true | see "Inactive factors" | 0 |
| norm_out_row_pitch_middle | 4096 (no padding) | see "Inactive factors" | 0 |
| embed_gather_inline | true | Has no effect: an extern embedding (above) cannot be fused | 0 |
| skinny_block_n, skinny_warps | 256, 2 | Parameters of a GEMM form that P1 does not select; no effect | 0 |

### Inactive factors

`residual_into_gemm_epilogue`, `embed_norm_fused` and `norm_out_row_pitch_middle` act only on a piece with a known
role (first, middle or last). vLLM's piecewise compile does not pass that role here, so they do nothing in these runs;
the first two log `skipped: piece`, the third is not hooked. They are kept so that the configuration is complete.

### MLP row chunking per torch version

The wrapper matcher is written for the torch 2.13 generated code. On torch 2.16 it finds no matching row symbol,
logs `no s72 in call()` and leaves the code unchanged. This is the configuration measured below.

## Expected hit counts (Llama-3.1-8B-Instruct, 33 pieces)

| factor | torch 2.16 | torch 2.13 |
|---|---|---|
| pieces (`log.pieces`) | 33 | 33 |
| rope_qk_joint | 32 (all with the 2.16 form) | 32 |
| small_m_gemm_form | 128 (1 + 31 x 4 + 3) | 128 |
| mlp_rows_chunk_skinny | 0 (`no s72 in call()` in all 33) | 32 |
| autotune_at_compile_time_off | 33 | 33 |
| large_input_gather_lowering | 1 | 1 |
| residual_into_gemm_epilogue, embed_norm_fused | 0 | 0 |
| order | 3 | 64 |
| layout_pad | 129 | 64 |
| norm_single_read | 65 | 65 |
