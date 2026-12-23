# F011 Autotune at the decode sizes

**What it does.** `compilation_config={"compile_sizes": [8, 16]}` makes vLLM 0.31.0 compile the batch sizes 8 and 16 as separate graphs. vLLM compiles single sizes with max-autotune and coordinate-descent tuning, so Inductor times Triton templates against cuBLAS for the 16-row matrix multiplies of every decode step and keeps the fastest. An existing vLLM setting; no code.

**Effect (whole run against stock, same scheduler steps, PyTorch 2.13.0, vLLM 0.31.0, Llama-3.1-8B-Instruct).** A10G −2.8%, RTX PRO 4500 −1.7%, L40S −0.5%, L4 −0.02%.

**Why it differs by GPU.** Best Triton kernel against cuBLAS, from the start-up logs ([`decode_gemm_autotune.csv`](../reports/where-the-time-goes/admit-to-finish/results/decode_gemm_autotune.csv)): A10G −5.8 to −14.6% per matrix multiply (gate and up −14.6%), RTX PRO 4500 −5.2 to −8.9%, L40S −1.2 to −9.4% (gate and up, more than half of the weights, only −1.2%). On L4 Inductor logs `Not enough SMs to use max_autotune_gemm mode` (58 SMs) and keeps cuBLAS, so nothing changes.

**Memory.** The extra graphs raise vLLM's start-up peak. With PyTorch 2.16.0 and vLLM 0.35.0 on A10G this lowered the KV cache from 3.49 to 3.35 GiB and the run preempted 68 times. Adding 8,192 to the sizes raised the peak by 0.13 GiB more.

**Part of.** Admit to finish + tuned decode (use all the memory, admit only what can finish, tune the decode kernels), Case 2 of *Outside the compiler*: [report](https://tugw.jp/reports/where-the-time-goes/#case2), [kit](../reports/where-the-time-goes/admit-to-finish/).
