# F012 Attention by step

**What it does.** The attention backend is set to Triton (`attention_config={"backend": "TRITON_ATTN"}`). In steps that contain a prefill (`max_query_len > 1`) the Triton backend calls FlashAttention instead, on the same paged KV cache. So prefill stays on FlashAttention as in stock, and decode-only steps use the Triton kernel. Code: `ATTENTION_PREFILL_FLASH=1` in [`serving_patches.py`](../reports/where-the-time-goes/admit-to-finish/code/serving_patches.py).

**Effect (whole run against stock, same scheduler steps).** RTX PRO 4500 −1.4%, L40S −0.36%, A10G +0.07%, L4 +0.23%.

**Why it differs by GPU.** Only the decode attention kernel changes. Which of the two is faster at this size (12–14 requests, up to 2,112 tokens each) depends on the GPU; it was measured, not predicted.

**Related upstream.** vLLM PR #74362 (`TRITON_FA2`: FlashAttention 2 for prefill, Triton for decode on SM8x) routes batches the same way.

**Part of.** Admit to finish + tuned decode (use all the memory, admit only what can finish, tune the decode kernels), Case 2 of *Outside the compiler*: [report](https://tugw.jp/reports/where-the-time-goes/#case2).
