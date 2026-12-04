# F001 Small-batch streaming GEMM

**What it does.** In decode, the up-projection of the MLP (4096 -> 28672) multiplies a 16-row activation by a 235 MB weight. The stock code calls cuBLAS. This factor replaces that one call, for up to 16 rows, by a single-stage Triton kernel that reads the weight once, in order.

**Where.** `_a1_gemm_stream` and the call `a1_mm_stream_16(...)` in `middle.py` and `last.py`. `first.py` has no MLP and is unchanged. Above 16 rows (prefill) the call goes to the original cuBLAS path.

**How it is built.**

- One program covers 64 output columns and loops over K in blocks of 128, accumulating in fp32 and converting to bfloat16 at the end; 4 warps, 4 stages.
- No split along K, so no atomic adds.
- The weight is loaded with `evict_first`: it is used once per step and should not push activations out of the L2 cache.
- The kernel is compiled when the module is loaded, so compilation is not part of the timed run.

**Effect (L4, 900 MHz, sum of compiled fragments, alone against stock).** -0.51% (median of 17 measurements on 5 machines, -0.65 to -0.48%). Decode middle fragment -1.9%, last fragment -2.2%; prefill unchanged (0.0%).

**Proposed explanation, not measured directly.** At 16 rows the product is bound by reading the weight from memory. One ordered pass uses the bandwidth better than the cuBLAS path.

**GPU memory (L4, alone against stock).** No change in peak working memory of any fragment or in CUDA graph memory (24 measurements).

**Applies to.** Fixed for the L4 sources of the individual that lists it. The column block and warp count were chosen for this shape and GPU; they are not claimed to be good elsewhere.
