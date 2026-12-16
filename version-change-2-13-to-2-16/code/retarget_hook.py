# -*- coding: utf-8 -*-
"""Runs the two re-targeted rewrites (retarget_passes.py) inside vLLM's Inductor compile.

Where: Inductor's post-grad custom passes. torch._inductor.fx_passes.post_grad.get_custom_graph_passes is wrapped so that,
at the post-pass call site inside post_grad_passes, our pass runs after vLLM's own post-grad pass manager.
Every compiled graph gets one LOG entry with the form counts (before rewriting) and the number of places rewritten.

    export VLLM_ENABLE_V1_MULTIPROCESSING=0          # engine in this process, so LOG is visible here
    import retarget_hook; retarget_hook.install()     # before vllm.LLM(...); install(apply=False) for the stock run
    ...
    print(retarget_hook.LOG)

install(apply=False) keeps the same wrapper and the same counting, and rewrites nothing, so a stock run and a
re-targeted run differ only in the rewrites. As in run_retarget.py, Inductor caches should be off in both.
"""
import inspect
import sys

import retarget_passes as RP

LOG = []
_STATE = {'installed': False}


def _make_pass(apply):
    def retarget_pass(graph):
        e = {'nodes': len(graph.nodes)}
        e.update(RP.count_forms(graph))
        if apply:
            RP.rope_qk_pass(graph, e)
            RP.residual_addmm_pass(graph, e, down=True)
        LOG.append(e)
    return retarget_pass


def install(apply=True):
    if _STATE['installed']:
        return
    from torch._inductor.fx_passes import post_grad as pg
    if apply:
        RP.register_ops()
    orig = pg.get_custom_graph_passes
    src, first = inspect.getsourcelines(pg.post_grad_passes)
    calls = [first + i for i, s in enumerate(src) if 'get_custom_graph_passes(' in s]
    if not calls:
        raise RuntimeError('post_grad_passes has no get_custom_graph_passes call in this PyTorch version')
    post_line = max(calls)          # the post pass is the last call; the pre pass is the first
    p = _make_pass(apply)

    def gcp(custom_pass):
        r = tuple(orig(custom_pass))
        f = sys._getframe(1)
        if f.f_code is pg.post_grad_passes.__code__ and min(calls, key=lambda ln: abs(ln - f.f_lineno)) == post_line:
            r = r + (p,)
        return r
    pg.get_custom_graph_passes = gcp
    _STATE['installed'] = True
