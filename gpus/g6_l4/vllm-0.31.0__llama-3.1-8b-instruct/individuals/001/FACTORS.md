# Why 001 is faster, and what it costs in GPU memory (NVIDIA L4)

Every speed number is a ratio to stock measured in the same request, at 900 MHz, as the weighted sum of the compiled fragments (workload: batch 16, 2048 input and 64 output tokens). They are not end-to-end times. Each figure is a median; the spread in brackets is the lowest and highest measurement.

## Speed

| | Total | Decode share | Prefill share |
|---|---|---|---|
| 001 (9 measurements, 5 machines) | **-0.97%** (-1.05 to -0.89%) | -121 ms | -7 ms |

Stock against stock in the same kind of runs: median 0.00%, standard deviation 0.045% (475 measurements, 5 machines). `results.json` holds the single measurement by which 001 was selected, -1.05%, the best of the nine. The value to expect is the median of the nine.

## GPU memory

Measured, in MiB. Weights and KV cache are not included. Eight measurements of 001 gave identical values, as did the stock measured with them.

| | Stock | 001 | Difference |
|---|---|---|---|
| Peak working memory, middle fragment, 8192 tokens | 736 | 738 | +2 |
| Peak working memory, last fragment, 8192 tokens | 736 | 738 | +2 |
| Peak working memory, first fragment, 8192 tokens | 304 | 306 | +2 |
| CUDA graphs, estimated by the procedure vLLM uses at start-up | 406 | 408 | +2 |

F001 and F002, alone and together, and the F003 setting leave all four unchanged. The wider row pitch alone gives the same +2 in all four. The KV cache that remains in a running vLLM process has not been measured for 001.

## Factors that explain the speed

| Factor | Alone | Where the time is saved |
|---|---|---|
| [F001](../../../../../common/factors/F001_small_batch_streaming_gemm.md) small-batch streaming GEMM | **-0.51%** | decode, MLP up-projection |
| [F002](../../../../../common/factors/F002_decode_activation_l2_retention.md) L2 retention of activations in decode | **-0.33%** | decode, all middle and last kernels |
| F001 + F002 (9 measurements, 2 machines) | **-0.89%** (-0.99 to -0.85%) | decode -117 ms, prefill -1 ms |
| [F003](../../../../../common/factors/F003_rope_thread_load.md) rotary-embedding launch setting | -0.06%, not resolved | prefill |

F001 and F002 are close to additive (0.51 + 0.33 = 0.84 against 0.89 measured together) and make up about nine tenths of the total. The decode gain per middle fragment is 1.9% + 1.2%, 3.1% measured together, 3.3% in 001.

## Other differences in the sources

| Change | Measured alone | Comment |
|---|---|---|
| Row pitch of two matrix-product outputs 28672 -> 28736 and 6144 -> 6208 | -0.04% (3 measurements, 1 machine, -0.09 to 0.00%) | within the spread |
| Buffers are allocated instead of reused; integer index types in the rotary kernels | 0.00%, +0.01% | no effect found |
| First and last fragments: a fused kernel is split in two | costs: first fragment in prefill +1.8%, last +1.1%, first in decode +3.1% (001 against stock) | about 3.5 ms in prefill and 0.2 ms in decode lost |

The split comes from a limit of 4 input and output buffers per kernel. Alone that limit costs 1.4% in total, almost all in prefill, because the kernels of the middle fragment are split as well. In 001 the middle fragment keeps the kernels of stock (compare the kernel list in `diff/middle.diff`), so only the first and last fragments pay.

## Settings with no counterpart in the sources

`knobs.json` lists 13 settings. Five of them (`combo_pointwise_merge`, `act_region_kernels`, `norm_reduction_passes`, `rope_rotate_keep_whole`, `norm_side_pointwise_kernels`) leave the code of every fragment unchanged when used alone on stock. `small_m_blas_route` alone changes the code but not the time (+0.01%), and no routed call is present in 001. They may act only in combination with the others; their contribution in 001 has not been separated. The individual was not measured with one setting removed at a time.

## Remainder

001 is 0.08% faster than F001 + F002 alone (129 ms against 119 ms). About half of the difference is in decode (121 against 117 ms) and half in prefill (7 against 1 ms); none of the small effects behind it is resolved separately.
