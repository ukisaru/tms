# F002 L2 retention of activations in decode

**What it does.** Each Triton kernel of the middle and last fragments exists in two versions with the same body. For up to 64 rows the second version runs, in which loads and stores of row-indexed activations are marked `evict_last`, asking the L2 cache to keep them.

**Where.** Kernels with the suffix `_r` in `middle.py` and `last.py`, chosen at launch by `if s72 <= 64`. `first.py` has no such pair. Above 64 rows (prefill) the original kernels run.

**Why only small row counts.** In prefill the activations are far larger than the cache; keeping them was not used there.

**Effect (L4, 900 MHz, sum of compiled fragments, alone against stock).** -0.33% (median of 7 measurements on 2 machines, -0.37 to -0.24%). Decode middle fragment -1.2%, last fragment -1.3%; prefill unchanged (within 0.02%).

**Proposed explanation, not measured directly.** In decode the small activations share the cache with the weights being streamed. If they are evicted they are written to memory and read back, which takes bandwidth from the weights.

**GPU memory (L4, alone against stock).** No change in peak working memory of any fragment or in CUDA graph memory (9 measurements).

**Applies to.** Fixed for the L4 sources of the individual that lists it. The L4 has 48 MB of L2; another cache size may change the result.
