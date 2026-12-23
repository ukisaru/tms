# F015 Reserve the output at admission

**What it does.** When the scheduler allocates blocks for a request that is waiting or was preempted, it also reserves the blocks that every running request still needs to finish its output (prompt + max_tokens) and the blocks the new request needs for its own output. If they do not fit, the request is not admitted in this step. An admitted request is never preempted. Code: `RESERVE_OUTPUT_AT_ADMISSION=1` in [`serving_patches.py`](../reports/where-the-time-goes/admit-to-finish/code/serving_patches.py) (the `reserved_blocks` argument of `KVCacheManager.allocate_slots`, vLLM 0.31.0).

**Why.** Stock vLLM admits a request when its prompt fits. A run whose KV cache is between n × 2,048 and n × 2,112 tokens (n running) admits n requests that cannot all finish, and preempts again and again ([four GPUs](https://tugw.jp/reports/four-gpus/), [vLLM RFC #68546](https://github.com/vllm-project/vllm/issues/68546)). With the reservation the KV cache size no longer decides whether a run preempts.

**Effect.** With F014 on A10G: 0 preemptions instead of 44, −1.49% against stock instead of +3.68%. With all five changes: 0 preemptions in every run on all four GPUs; stock had 0 to 56 depending on the run. Not measured alone.

**Related upstream.** vLLM PR #66680 (lifecycle-aware KV admission, for #64460) reserves prompt + max_tokens the same way.

**Part of.** Admit to finish + tuned decode (use all the memory, admit only what can finish, tune the decode kernels), Case 2 of *Outside the compiler*: [report](https://tugw.jp/reports/where-the-time-goes/#case2).
