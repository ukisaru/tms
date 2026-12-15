# -*- coding: utf-8 -*-
"""Applies F010 to every graph that vLLM compiles, in the same place as the measured runs:
vllm.compilation.compiler_interface.InductorStandaloneAdaptor.compile is wrapped, and each call runs inside
f010_apply.applied(log). As in the measured runs, the Inductor graph cache is switched off for the call.

The measured runs also fixed the kernel launch settings of stock and of stock + F010 from a record made on a stock
run (see ../README.md, section 6). That part is not included here.

Use (engine in the same process):
    export VLLM_ENABLE_V1_MULTIPROCESSING=0
    import f010_hook; f010_hook.install()     # before vllm.LLM(...) is created; install(apply=False) for the stock run
    ...
    print(f010_hook.LOG)                      # one entry per compiled graph: shrunk / zeroed / clamped
"""
import f010_apply

LOG = []


def install(apply=True):
    """Wraps vLLM's Inductor compile. apply=False keeps the same wrapper (caches off, one LOG entry per graph)
    without F010, so a stock run and an F010 run differ only in F010."""
    from vllm.compilation import compiler_interface as CI
    orig = CI.InductorStandaloneAdaptor.compile
    if getattr(orig, '_f010', False):
        return

    def compile(self, graph, example_inputs, compiler_config, compile_range, key=None):
        compiler_config = dict(compiler_config or {}, fx_graph_cache=False, force_disable_caches=True)
        log = {}
        if apply:
            with f010_apply.applied(log):
                out = orig(self, graph, example_inputs, compiler_config, compile_range, key)
        else:
            out = orig(self, graph, example_inputs, compiler_config, compile_range, key)
        LOG.append({'range': str(compile_range), 'nodes': len(graph.graph.nodes), 'f010': log.get('compile_autotune_example_shrink')})
        return out
    compile._f010 = True
    CI.InductorStandaloneAdaptor.compile = compile
