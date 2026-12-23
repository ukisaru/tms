# factors

One file per performance factor: mechanism and where it applies. Individuals refer to factors by ID.

| ID | Factor | Where |
|---|---|---|
| [F001](F001_small_batch_streaming_gemm.md) | Small-batch streaming GEMM | compiled code (L4) |
| [F002](F002_decode_activation_l2_retention.md) | L2 retention of activations in decode | compiled code (L4) |
| [F003](F003_rope_thread_load.md) | Elements per thread in the rotary-embedding kernels | compiled code (L4) |
| [F011](F011_decode_size_autotune.md) | Autotune at the decode sizes (Z of ZALCR) | vLLM setting |
| [F012](F012_attention_by_step.md) | Attention by step (A of ZALCR) | around vLLM |
| [F013](F013_lm_head_triton.md) | lm_head as a Triton matrix multiply (L of ZALCR) | around vLLM |
| [F014](F014_no_cudagraph_estimate.md) | No CUDA graph memory estimate (C of ZALCR) | vLLM setting |
| [F015](F015_reserve_output_at_admission.md) | Reserve the output at admission (R of ZALCR) | vLLM scheduler |

ZALCR (F011–F015): use all the memory, admit only what can finish, tune the decode kernels. [Report](https://tugw.jp/reports/where-the-time-goes/#zalcr), [kit](../reports/where-the-time-goes/zalcr/).
