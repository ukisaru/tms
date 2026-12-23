"""Three of the five changes of Case 2 (attention by step, lm_head in Triton, reserve the output at admission), applied to vLLM 0.31.0 in the same process (VLLM_ENABLE_V1_MULTIPROCESSING=0).

Call install() after `import vllm` and before creating the LLM. Each change is switched on by its own environment variable:

  ATTENTION_PREFILL_FLASH=1
      For use with attention_config={"backend": "TRITON_ATTN"}. In steps that contain a prefill (max_query_len > 1) the Triton
      attention backend calls FlashAttention (vllm.vllm_flash_attn.flash_attn_varlen_func) on the same paged KV cache instead.
      Decode-only steps stay on the Triton kernel. Stock vLLM uses FlashAttention for both.

  LM_HEAD_TRITON=BN,BK,WARPS,STAGES   (the runs used 64,128,4,5)
      The lm_head matrix multiply runs as a Triton kernel when the input is 2-D bf16 with at most 16 rows, the weight has more
      than 100,000 rows and there is no bias (decode steps of Llama-3.1-8B: M <= 16, K 4,096, N 128,256). Otherwise cuBLAS as in stock.

  RESERVE_OUTPUT_AT_ADMISSION=1
      When the scheduler allocates blocks for a request that is WAITING or PREEMPTED (admission), it also reserves the blocks that
      every running request still needs to finish its output (prompt + max_tokens, capped at max_model_len) and the blocks the new
      request needs for its own output. If they do not fit, the request is not admitted in this step. An admitted request is never
      preempted. Uses the reserved_blocks argument of KVCacheManager.allocate_slots in vLLM 0.31.0.

The other two are compilation_config={"compile_sizes": [8, 16]} and vLLM's own
VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0; neither needs code.
"""
import math
import os

STATS = {'admission_calls': 0, 'admission_refused': 0, 'reserved_blocks_max': 0}
APPLIED = []


def _attention_prefill_flash():
    from vllm.v1.attention.backends import triton_attn as TA
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
    fa_version = get_flash_attn_version()
    original = TA.TritonAttentionImpl.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None):
        if attn_metadata is None or attn_metadata.max_query_len <= 1 or self._is_per_token_head_quant or output_scale is not None:
            return original(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale)
        n = attn_metadata.num_actual_tokens
        k_cache, v_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        flash_attn_varlen_func(q=query[:n], k=k_cache, v=v_cache, out=output[:n], cu_seqlens_q=attn_metadata.query_start_loc,
                               max_seqlen_q=attn_metadata.max_query_len, seqused_k=attn_metadata.seq_lens,
                               max_seqlen_k=attn_metadata.max_seq_len, softmax_scale=self.scale, causal=True,
                               block_table=attn_metadata.block_table, fa_version=fa_version)
        return output
    TA.TritonAttentionImpl.forward = forward
    APPLIED.append('attention_prefill_flash')


def _lm_head_triton(spec):
    import torch
    import triton
    import triton.language as tl
    from vllm.model_executor.layers import vocab_parallel_embedding as VE
    BN, BK, NW, NS = (int(v) for v in spec.split(','))

    @triton.jit
    def _mm(A, B, C, M, N, K, sam, sak, sbk, sbn, scm, scn, BM: tl.constexpr, BN_: tl.constexpr, BK_: tl.constexpr):
        pn = tl.program_id(0)
        rm = tl.arange(0, BM)
        rn = pn * BN_ + tl.arange(0, BN_)
        acc = tl.zeros((BM, BN_), dtype=tl.float32)
        for k in range(0, K, BK_):
            rk = k + tl.arange(0, BK_)
            a = tl.load(A + rm[:, None] * sam + rk[None, :] * sak, mask=rm[:, None] < M, other=0.)
            b = tl.load(B + rk[:, None] * sbk + rn[None, :] * sbn, mask=rn[None, :] < N, other=0.)
            acc += tl.dot(a, b)
        tl.store(C + rm[:, None] * scm + rn[None, :] * scn, acc.to(C.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))

    original = VE.UnquantizedEmbeddingMethod.apply

    def apply(self, layer, x, bias=None):
        w = layer.weight
        if bias is None and x.dim() == 2 and x.shape[0] <= 16 and w.shape[0] > 100000 and x.dtype == torch.bfloat16:
            M, K = x.shape
            N = w.shape[0]
            b = w.t()
            c = torch.empty(M, N, device=x.device, dtype=x.dtype)
            _mm[(triton.cdiv(N, BN),)](x, b, c, M, N, K, x.stride(0), x.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                                      BM=16, BN_=BN, BK_=BK, num_warps=NW, num_stages=NS)
            return c
        return original(self, layer, x, bias)
    VE.UnquantizedEmbeddingMethod.apply = apply
    APPLIED.append('lm_head_triton')


def _reserve_output_at_admission():
    from vllm.v1.core.sched import scheduler as SCM
    from vllm.v1.core import kv_cache_manager as KCM
    from vllm.v1.request import RequestStatus
    current = [None]
    original_schedule = SCM.Scheduler.schedule

    def schedule(self, *a, **k):
        current[0] = self
        return original_schedule(self, *a, **k)
    SCM.Scheduler.schedule = schedule
    original_allocate = KCM.KVCacheManager.allocate_slots

    def allocate_slots(self, request, num_new_tokens, *a, **k):
        s = current[0]
        if s is None or request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
            return original_allocate(self, request, num_new_tokens, *a, **k)
        bs, mml = s.block_size, s.max_model_len
        need = 0
        for r in s.running:                                   # what the running requests still need to finish
            target = math.ceil(min(r.num_prompt_tokens + r.max_tokens, mml) / bs)
            have = len(self.get_block_ids(r.request_id)[0])
            need += max(0, target - have)
        own_full = math.ceil(min(request.num_prompt_tokens + request.max_tokens, mml) / bs)
        own_now = math.ceil(min(request.num_computed_tokens + num_new_tokens, mml) / bs)
        extra = need + max(0, own_full - own_now)            # plus the new request's own output
        k['reserved_blocks'] = int(k.get('reserved_blocks') or 0) + extra
        STATS['admission_calls'] += 1
        STATS['reserved_blocks_max'] = max(STATS['reserved_blocks_max'], extra)
        out = original_allocate(self, request, num_new_tokens, *a, **k)
        if out is None:
            STATS['admission_refused'] += 1
        return out
    KCM.KVCacheManager.allocate_slots = allocate_slots
    APPLIED.append('reserve_output_at_admission')


def install():
    if os.environ.get('ATTENTION_PREFILL_FLASH') == '1':
        _attention_prefill_flash()
    if os.environ.get('LM_HEAD_TRITON'):
        _lm_head_triton(os.environ['LM_HEAD_TRITON'])
    if os.environ.get('RESERVE_OUTPUT_AT_ADMISSION') == '1':
        _reserve_output_at_admission()
    return list(APPLIED)
