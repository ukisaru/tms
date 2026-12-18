# -*- coding: utf-8 -*-
"""P1: a fixed set of Inductor code-generation factors applied to every piece that vLLM compiles.

Usage (before vllm.LLM(...) is constructed, in the same process; requires VLLM_ENABLE_V1_MULTIPROCESSING=0 so that
the model is compiled in this process):

    import p1_factors
    p1_factors.install('2.16')          # or '2.13'
    ...
    print(p1_factors.LOG['factors'])     # hit counts per factor

install() wraps vllm.compilation.compiler_interface.InductorStandaloneAdaptor.compile. Every piece is compiled with
the Inductor FX graph cache and all other caches disabled (otherwise a cache hit would skip the passes), inside the
`applied()` context below.

The factor values are fixed (P1); nothing here searches or samples.
"""
import contextlib

from . import ops as OPS
from . import fx_passes as FXP
from . import inductor_hooks as IH
from . import wrapper_rewrite as WR

# ---------------------------------------------------------------- the P1 factor values
P1 = {
    'memory_planning': True,
    'order': [0.3, 2],                                   # [fraction, seed]
    'layout_pad': [0.3, 64, 1],                          # [fraction, pad elements, seed]
    'norm_single_read': {'mode': 'one_pass', 'rmax': 4096},
    'rope_qk_joint': {'num_warps': 4},
    'residual_into_gemm_epilogue': 'oproj_addmm',
    'small_m_gemm_form': {'splitk_triton_max_rows': 16},
    'embed_norm_fused': True,
    'norm_out_row_pitch_middle': 4096,                   # 4096 = no padding
    'embed_gather_inline': True,
    'large_input_gather_lowering': 'extern',
    'skinny_block_n': 256,
    'skinny_warps': 2,
    'mlp_rows_chunk_skinny': 2048,
    'autotune_at_compile_time_off': True,
    'ka216_form': True,                                  # torch 2.16 only: graph-form variants of the passes
}

# ---------------------------------------------------------------- hit log
LOG = {'torch_family': None, 'pieces': [], 'factors': {}, 'detail': {}, 'codegen': {}, 'errors': []}

_STATE = {'family': None, 'installed': False}

FACTOR_NAMES = ('memory_planning', 'order', 'layout_pad', 'norm_single_read', 'rope_qk_joint',
                'residual_into_gemm_epilogue', 'small_m_gemm_form', 'embed_norm_fused', 'norm_out_row_pitch_middle',
                'embed_gather_inline', 'large_input_gather_lowering', 'skinny_block_n', 'skinny_warps',
                'mlp_rows_chunk_skinny', 'autotune_at_compile_time_off', 'ka216_form')


# ---------------------------------------------------------------- passes that are piece-gated in the rig
# The measured configuration compiled every piece with no piece role assigned (first / middle / last), and these two
# passes only act on a piece with a role. In the measured runs they therefore did nothing in every piece. They are
# kept here with exactly that behaviour (record "skipped: piece" and return); their bodies are not shipped.
def _residual_into_gemm_epilogue_pass_factory(st):
    def residual_into_gemm_epilogue_pass(graph):
        st.append({'piece': None, 'replaced': 0, 'skipped': 'piece'})
    return residual_into_gemm_epilogue_pass


def _embed_norm_cfg_pass_factory(st):
    def embed_norm_cfg_pass(graph):
        st.append({'piece': None, 'replaced': 0, 'skipped': 'piece'})
    return embed_norm_cfg_pass


# ---------------------------------------------------------------- read-only scan of the generated wrapper code
_SCAN = {
    'p1.rope_qk_tok': 'torch.ops.p1.rope_qk_tok.default(',
    'p1.rope_qk_tok_cs': 'torch.ops.p1.rope_qk_tok_cs.default(',
    'p1.mm_skinny': 'torch.ops.p1.mm_skinny.default(',
    'aten.embedding (extern)': 'torch.ops.aten.embedding.default(',
    'extern_kernels.mm': 'extern_kernels.mm(',
    'mlp row-chunk branch': 'for a8_i0 in range(0, s72,',
}


@contextlib.contextmanager
def _codegen_scan(per_piece):
    from torch._inductor.codegen import wrapper as _wr
    o_gen = _wr.PythonWrapperCodegen.generate

    def gen(self, is_inference):
        out = o_gen(self, is_inference)
        try:
            text = out[0].value
            for k, pat in _SCAN.items():
                c = text.count(pat)
                per_piece[k] = per_piece.get(k, 0) + c
                LOG['codegen'][k] = LOG['codegen'].get(k, 0) + c
        except Exception as e:      # noqa: BLE001
            LOG['errors'].append('codegen_scan %s: %s' % (type(e).__name__, str(e)[:80]))
        return out
    _wr.PythonWrapperCodegen.generate = gen
    try:
        yield
    finally:
        _wr.PythonWrapperCodegen.generate = o_gen


# ---------------------------------------------------------------- one compile
@contextlib.contextmanager
def applied(family, piece_kind=None):
    """Apply all P1 factors to the Inductor compile that runs inside this context."""
    from torch._inductor import config as IC
    g = P1
    cfg = {'memory_planning': bool(g['memory_planning'])}
    if g['order']:
        cfg['reorder_for_peak_memory'] = False      # otherwise the peak-memory reorder overwrites the swaps
    fx_st = {'rope_qk_joint': [], 'residual_into_gemm_epilogue': [], 'small_m_gemm_form': [], 'embed_norm_fused': []}
    order_swaps, order_swaps_combo, pads = [], [], []
    nsr = {'applied': []}
    ext = {}
    wr_log = {'errors': LOG['errors']}
    scan = {}
    passes = [
        FXP.rope_qk_joint_pass_factory(family if g['ka216_form'] else '2.13', g['rope_qk_joint']['num_warps'],
                                       fx_st['rope_qk_joint']),
        _residual_into_gemm_epilogue_pass_factory(fx_st['residual_into_gemm_epilogue']),
        FXP.splitk_pass_factory(g['small_m_gemm_form']['splitk_triton_max_rows'], fx_st['small_m_gemm_form']),
        _embed_norm_cfg_pass_factory(fx_st['embed_norm_fused']),
    ]
    rec_chain = {}
    with contextlib.ExitStack() as es:
        es.enter_context(IC.patch(cfg))
        es.enter_context(IH.order_post_fusion(g['order'], order_swaps))
        es.enter_context(IH.order_after_combo(g['order'], order_swaps_combo))
        es.enter_context(IH.layout_pad(g['layout_pad'], pads))
        es.enter_context(IH.norm_single_read(g['norm_single_read']['rmax'], nsr, LOG['errors']))
        es.enter_context(FXP.fx_chain(passes, rec_chain))
        es.enter_context(IH.embedding_extern(ext))
        es.enter_context(WR.mlp_rows_chunk(g['mlp_rows_chunk_skinny'], wr_log))
        es.enter_context(WR.autotune_at_compile_time_off(wr_log))
        es.enter_context(_codegen_scan(scan))
        yield
    _account(piece_kind, fx_st, order_swaps, order_swaps_combo, pads, nsr, ext, wr_log, rec_chain, scan)


def _account(piece_kind, fx_st, order_swaps, order_swaps_combo, pads, nsr, ext, wr_log, rec_chain, scan):
    LOG['pieces'].append(piece_kind)
    f = LOG['factors']

    def add(name, n):
        f[name] = f.get(name, 0) + int(n)

    add('memory_planning', 1)                                     # compiles with memory_planning=True
    add('order', len(order_swaps) + len(order_swaps_combo))       # swaps performed
    add('layout_pad', len(pads))                                  # buffers padded
    add('norm_single_read', sum(1 for x in nsr['applied'] if x['after'] and not x['before']))   # reductions switched to one pass
    rope = fx_st['rope_qk_joint']
    add('rope_qk_joint', sum(1 for x in rope if x.get('replaced')))     # pieces where q/k RoPE became one op
    add('residual_into_gemm_epilogue', sum(int(x.get('replaced') or 0) for x in fx_st['residual_into_gemm_epilogue']))
    add('small_m_gemm_form', sum(int(x.get('replaced') or 0) for x in fx_st['small_m_gemm_form']))   # aten.mm replaced
    add('embed_norm_fused', sum(int(x.get('replaced') or 0) for x in fx_st['embed_norm_fused']))
    add('norm_out_row_pitch_middle', 0)       # acts only on a 'middle' piece; no piece role in this configuration
    add('embed_gather_inline', 0)             # clamped: an extern embedding cannot be fused (large_input_gather_lowering)
    add('large_input_gather_lowering', scan.get('aten.embedding (extern)', 0))   # extern embedding calls in the code
    add('skinny_block_n', 0)                  # parameter of a GEMM form that is not selected (no effect)
    add('skinny_warps', 0)                    # same
    mr = wr_log.get('mlp_rows_chunk_skinny', {'rewritten': [], 'clamped': []})
    add('mlp_rows_chunk_skinny', sum(mr['rewritten']) + sum(mr.get('ext_rewritten', [])))   # MLP regions chunked
    add('autotune_at_compile_time_off', len(wr_log.get('autotune_at_compile_time_was', [])))
    add('ka216_form', sum(1 for x in rope if x.get('form') == 't216'))
    d = LOG['detail']
    d.setdefault('rope_qk_joint', []).extend(rope)
    d.setdefault('residual_into_gemm_epilogue', []).extend(fx_st['residual_into_gemm_epilogue'])
    d.setdefault('small_m_gemm_form', []).extend(fx_st['small_m_gemm_form'])
    d.setdefault('embed_norm_fused', []).extend(fx_st['embed_norm_fused'])
    d.setdefault('norm_single_read', []).extend(nsr['applied'])
    if nsr.get('clamped'):
        d['norm_single_read_clamped'] = d.get('norm_single_read_clamped', 0) + nsr['clamped']
    d.setdefault('order', []).append({'post_fusion': len(order_swaps), 'after_combo': len(order_swaps_combo)})
    d.setdefault('layout_pad', []).append(len(pads))
    d.setdefault('mlp_rows_chunk_skinny', []).append({'rewritten': list(mr['rewritten']), 'clamped': list(mr['clamped']),
                                                      'ext_rewritten': list(mr.get('ext_rewritten', []))})
    d.setdefault('autotune_at_compile_time_was', []).extend(wr_log.get('autotune_at_compile_time_was', []))
    d.setdefault('fx_chain_calls', []).append(rec_chain.get('fx_chain_calls', 0))
    d.setdefault('codegen_per_piece', []).append(dict(scan))


# ---------------------------------------------------------------- install
def install(torch_version_family, factors=True, noat=False):
    """Wrap vLLM's per-piece Inductor compile. torch_version_family: '2.13' or '2.16'.
    factors=False only disables the compile caches (the stock arm of a comparison).
    noat=True (stock arm only) additionally turns off triton.autotune_at_compile_time, so the stock
    arm carries no compile-time autotune allocations either (isolates the speed factors from P3)."""
    fam = str(torch_version_family)
    if fam not in ('2.13', '2.16'):
        raise ValueError('torch_version_family must be 2.13 or 2.16, got %r' % fam)
    if _STATE['installed']:
        raise RuntimeError('p1_factors.install() was already called in this process')
    import torch
    tv = torch.__version__.split('+')[0]
    if not tv.startswith(fam + '.') and tv != fam:
        LOG['errors'].append('torch %s does not match the requested family %s' % (torch.__version__, fam))
    if factors:
        OPS.register(fam)
    from vllm.compilation import compiler_interface as CI
    orig = CI.InductorStandaloneAdaptor.compile

    def compile_piece(self, graph, example_inputs, compiler_config, compile_range, key=None):
        kind = '%d|%s' % (len(graph.graph.nodes), compile_range)
        compiler_config = dict(compiler_config, fx_graph_cache=False, force_disable_caches=True)
        if not factors:
            LOG['pieces'].append(kind)
            if noat:
                wl = {'errors': LOG['errors']}
                with WR.autotune_at_compile_time_off(wl):
                    out = orig(self, graph, example_inputs, compiler_config, compile_range, key)
                LOG['factors']['autotune_at_compile_time_off'] = LOG['factors'].get('autotune_at_compile_time_off', 0) + len(wl.get('autotune_at_compile_time_was', []))
                return out
            return orig(self, graph, example_inputs, compiler_config, compile_range, key)
        with applied(fam, kind):
            return orig(self, graph, example_inputs, compiler_config, compile_range, key)
    CI.InductorStandaloneAdaptor.compile = compile_piece
    LOG['torch_family'] = fam
    LOG['mode'] = 'factors' if factors else ('stock-noat' if noat else 'stock')
    _STATE.update({'family': fam, 'installed': True})
