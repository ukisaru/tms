# F014 No CUDA graph memory estimate

**What it does.** `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`, an existing vLLM variable: vLLM does not set memory aside for CUDA graphs before sizing the KV cache. The KV cache grows by about 0.4 GiB (A10G 3.35 → 3.78 GiB, 27,456 → 30,976 tokens).

**Effect alone: slower.** A10G, 9 timings: +3.68%. 30,976 tokens is room for the prompts of 15 requests (30,720) but not their outputs (31,680); vLLM admitted 15 and preempted 44 times, and every preempted request computed its prompt again.

**With F015: faster.** A10G −1.49%, 14 running, 0 preemptions. With all five changes on L4, L40S and RTX PRO 4500: 30,464–30,976 tokens, 14 running, 0 preemptions.

**Part of.** Admit to finish + tuned decode (use all the memory, admit only what can finish, tune the decode kernels), Case 2 of *Outside the compiler*: [report](https://tugw.jp/reports/where-the-time-goes/#case2).
