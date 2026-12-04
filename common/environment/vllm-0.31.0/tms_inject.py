# -*- coding: utf-8 -*-
"""Start-up hook: captures the graphs that vLLM passes to the compiler.
Inactive unless TMS_PIECE_CAPTURE is set."""
import os

if os.environ.get('TMS_PIECE_CAPTURE'):
    _captured = []

    def _install_capture():
        from vllm.compilation import compiler_interface as _CI
        _o = _CI.InductorStandaloneAdaptor.compile

        def _c(self, graph, example_inputs, compiler_config, compile_range, key=None):
            import copy as _copy
            try:
                _g = _copy.deepcopy(graph)
            except Exception:      # noqa: BLE001
                _g = None
            _captured.append({'adaptor': self, 'graph': _g, 'example_inputs': list(example_inputs),
                              'config': dict(compiler_config or {}), 'range': compile_range,
                              'n_nodes': len(graph.graph.nodes)})
            return _o(self, graph, example_inputs, compiler_config, compile_range, key)
        _CI.InductorStandaloneAdaptor.compile = _c

    import builtins as _b2
    import sys as _sys2
    _oimp2 = _b2.__import__
    _done2 = {'v': False}

    def _imp2(name, *a, **k):
        m = _oimp2(name, *a, **k)
        _cm = _sys2.modules.get('vllm.compilation.compiler_interface')
        if not _done2['v'] and _cm is not None and hasattr(_cm, 'InductorStandaloneAdaptor'):
            _done2['v'] = True
            _install_capture()
        return m
    _b2.__import__ = _imp2
