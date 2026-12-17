# Inductor compile-time autotuning allocates a full-size random copy of the embedding table

Draft for a PyTorch issue (pt2 bug report). Not filed yet.

## Summary

With `torch._inductor.config.triton.autotune_at_compile_time = True`, Inductor benchmarks each generated Triton kernel on example tensors that it allocates with `generate_example_value` (random data, full size). For a kernel that reads an embedding table, this allocates a second, random copy of the whole table on the GPU during compilation. For a 128,256 x 4,096 bfloat16 table (the shape of Llama-3.1-8B) that is 1,002 MiB that exists only for the benchmark. The kernel only gathers a few rows of the table, so a 1-row example is enough to time it.

Measured with the reproducer below: the extra peak GPU memory of the first call grows by exactly the size of the table (1072.1 MiB stock vs 70.1 MiB with a 1-row example, 2.17.0.dev20261214+cu132, NVIDIA A10G). Seen on: 2.10.0+cu128 on A10G, 2.16.0+cu132 on A10G, 2.17.0.dev20261214+cu132 on A10G.

## Reproducer

[repro.py](repro.py) needs only PyTorch with CUDA (no other packages). The model is `nn.Embedding(vocab, 4096)` followed by an RMSNorm, bfloat16, 8,192 token ids (seeded), `torch.compile(fullgraph=True)`, dimension 0 marked dynamic, run under `torch.inference_mode()`, with `fx_graph_cache=False` and `force_disable_caches=True` so that every condition compiles from scratch. Each condition runs in its own process.

```bash
python repro.py all --out results            # conditions A-D at vocab 128256, B and D at 32768/65536/262144, traces
python repro.py one --cond B --out b.json     # a single condition
```

| Condition | What it is |
|---|---|
| A | eager (no compile) |
| B | stock Inductor, `triton.autotune_at_compile_time=True` |
| C | stock Inductor, `triton.autotune_at_compile_time=False` |
| D | B, with the example of the embedding table shrunk to 1 row and the example index set to 0 (workaround below) |

Measurement: `torch.cuda.synchronize()`, `reset_peak_memory_stats()`, then the first call (compilation and one run). Extra peak = `max_memory_allocated()` minus `memory_allocated()` before the call. The run time is the median of 50 calls (CUDA events) after 5 warm-up calls.

## Expected behavior

Compile-time autotuning should not need a full-size random copy of a large input that the kernel only gathers from; the extra memory of compilation should not grow with the size of the embedding table.

## Actual behavior (2.17.0.dev20261214+cu132, NVIDIA A10G)

| Condition | allocated before (MiB) | peak allocated (MiB) | extra peak (MiB) | peak reserved (MiB) | allocated after (MiB) | first call (s) | run (ms, median) | max abs diff vs eager | output identical to B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 1066.1 | 1386.1 | 320.0 | 1452.0 | 1130.1 | 0.00 | 2.8390 | 0 | no |
| B | 1066.1 | 2138.1 | 1072.1 | 2326.0 | 1130.1 | 3.03 | 0.3502 | 0.015625 | yes |
| C | 1066.1 | 1136.1 | 70.0 | 1324.0 | 1130.1 | 3.03 | 0.3502 | 0.015625 | yes |
| D | 1066.1 | 1136.1 | 70.1 | 1324.0 | 1130.1 | 3.06 | 0.3492 | 0.015625 | yes |

All runs of this table and of the other versions: [../README.md](../README.md), section 2; files in `../results/g5_a10g/torch-*/pytorch_only/`.

Dependence on the vocabulary size (hidden 4,096, bfloat16): the difference B - D equals the size of the table at every size. See [../README.md](../README.md), section 2, and `embedding_size_results.csv` in each results folder.

## Where the memory goes

Allocation stack of the 1,002 MiB block (CUDA memory history of condition B, `allocation_trace.txt`):

```
alloc 1050673152 bytes (1002.0 MiB)
    torch/_dynamo/testing.py:469 rand_strided
    torch/_inductor/select_algorithm.py:6896 generate_example_value
    torch/_inductor/codegen/wrapper.py:4066 generate_and_run_autotune_block
    <repro-dir>/repro.py:64 wrapped
    torch/_inductor/codegen/wrapper.py:3967 _generate
    torch/_inductor/codegen/wrapper.py:3861 generate
    torch/_inductor/graph.py:3166 codegen
    torch/_inductor/graph.py:3223 _compile_to_module
    torch/_inductor/graph.py:3217 compile_to_module
    torch/_inductor/compile_fx.py:1972 codegen_and_compile
    torch/_inductor/compile_fx.py:2229 fx_codegen_and_compile
    torch/_inductor/compile_fx.py:1347 _compile_fx_inner
    torch/_dynamo/repro/after_aot.py:330 debug_wrapper
    torch/_inductor/compile_fx.py:1119 compile_fx_inner
```

The block lives only while the autotune block runs: it is freed 0.041 s later, in `generate_and_run_autotune_block` (the full free stack is in `allocation_trace.txt`). It still adds to the peak memory of the process.

Generated autotune block (`generated_before.py` is condition B, `generated_after.py` is condition D, diff in `workaround.diff`):

```diff
--- generated_before.py (B)
+++ generated_after.py (D)
@@ -113,8 +113,9 @@
 raw_stream0 = get_raw_stream(0)
 _autotune_storage_0 = generate_example_value((8192,), (1,), 'cuda:0', torch.int64, 0, (8192,))
 arg2_1 = torch.as_strided(_autotune_storage_0, (8192,), (1,), 0)
-_autotune_storage_1 = generate_example_value((525336576,), (1,), 'cuda:0', torch.bfloat16, 0, (525336576,))
-arg0_1 = torch.as_strided(_autotune_storage_1, (128256, 4096), (4096, 1), 0)
+arg2_1.zero_()
+_autotune_storage_1 = generate_example_value((4096,), (1,), 'cuda:0', torch.bfloat16, 0, (4096,))
+arg0_1 = torch.as_strided(_autotune_storage_1, (1, 4096), (4096, 1), 0)
 _autotune_storage_2 = generate_example_value((4096,), (1,), 'cuda:0', torch.bfloat16, 0, (4096,))
 arg3_1 = torch.as_strided(_autotune_storage_2, (4096,), (1,), 0)
 _autotune_storage_3 = generate_example_value((33554432,), (1,), 'cuda:0', torch.bfloat16, 0, (33554432,))
```

`arg0_1` is the embedding table. The benchmark allocates it with `generate_example_value` at full size and random content; the real weight is already on the GPU but is not used for the benchmark. Extra peak of B (1072.1 MiB) = this example (1,002.0 MiB) + the 70.1 MiB that D also needs (the 8,192 x 4,096 bfloat16 output buffer `buf1`, 64 MiB, and small tensors).

## Workaround and its side effects

- C (compile-time autotuning off) removes the allocation, but the kernels are then tuned at run time on the real inputs.
- D (used for this report only, not a proposed fix): before the autotune block is generated, the example of the table is reduced to shape (1, 4096) and the example index tensor is set to 0, so every gather reads row 0. The real weight is not changed. In D the outputs are bit-identical to B (`output_sha256`), and the launch configurations chosen by autotuning are the same (`chosen_configs` in `cond_B.json` and `cond_D.json`). Reading only row 0 changes the memory access pattern during the benchmark, so in general D could choose a different configuration than B; that equivalence is not proven.
- Code of the workaround: [`../code/f010_apply.py`](../code/f010_apply.py).

## Downstream impact (vLLM, for context only)

vLLM compiles the model with `standalone_compile`, which sets `autotune_at_compile_time=True`. vLLM measures the peak memory of its start-up profiling run and gives the rest to the KV cache, so the example table reduces the KV cache. On an NVIDIA L4 (Llama-3.1-8B-Instruct, bfloat16, gpu_memory_utilization 0.9), the 1-row example gave about +0.25 GiB of KV cache with PyTorch 2.10, 2.13 and 2.16 ([../README.md](../README.md)). That is a consequence on the vLLM side and is separate from this report. On the vLLM side, vllm-project/vllm#54122 (closed) reported that compile-time allocations are charged as activation memory; vllm-project/vllm#54209 (merged 2026-12-08) excludes the compile peak on the AOT compile path, and vllm-project/vllm#67155 (open) covers the other compile paths. Those changes stop vLLM from counting the peak; the allocation itself, and the peak memory of compilation, remain.

## Related issues and pull requests (searched 2026-12-15)

- #181176 (merged): `aot_inductor.autotune_per_kernel_alloc` allocates examples per kernel and frees them after the kernel; AOTInductor only, and a single kernel still gets the full-size table.
- #197053 / #198398 (merged): one backing allocation per buffer for views (the `_autotune_storage_N` + `as_strided` form seen in 2.16); does not change the size of the table example.
- #193498 (open): AOTInductor, do not launch kernels with indirect access on synthetic tensors (motivated by invalid indices, not memory).
- #202804 (open): flip the AOTInductor default of `autotune_at_compile_time` to False.
- No existing issue found about the memory of the embedding table example.

## Environment

Each results folder has `collect_env.txt`. Versions and commits: [../README.md](../README.md), section 2. Structured compile log of condition B: `torch_trace_B.log` in each results folder (TORCH_TRACE; the autotune block is the artifact `inductor_autotune_at_compile_time_code` in 2.16 and later).
