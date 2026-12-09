# F003 Elements per thread in the rotary-embedding kernels

**What it does.** The two rotary-embedding kernels are launched with `XBLOCK = 1024, num_warps = 4` instead of `512, 8`: 8 elements per thread instead of 2. The generated code is the same; only the launch setting differs.

**Where.** The two `triton_poi_fused_add_cat_index_select_..._view` kernels of `middle.py`, and one of the two in `first.py` (the other already used 1024, 4 in stock).

**Effect (L4, 900 MHz, sum of compiled fragments, alone against stock).** Median -0.057% of 9 measurements on 3 machines (-0.14 to +0.01%). Prefill middle fragment -0.08%. **This is not resolved by these runs:** a control whose code and launch settings are identical to stock showed -0.06% in 5 measurements. Two other measurements of the same setting gave about -0.07% each.

**GPU memory (L4, alone against stock).** No change in peak working memory of any fragment or in CUDA graph memory (15 measurements).

**Applies to.** Fixed for the L4 sources of the individual that lists it.
