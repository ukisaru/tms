# -*- coding: utf-8 -*-
"""Loads saved generated sources into vLLM in place of the ones Inductor writes.

Inactive unless GEN_SOURCES is set to a folder holding first.py, middle.py and last.py
(a published individual's source/ folder, or a stock/<sha12>/ folder).

When Inductor loads a wrapper module, the wrapper's input-shape assertions
(the assert_size_stride(arg...) lines of call) are compared with those of the saved
sources. On a match the saved source is written in place and loaded instead.
Nothing else is changed: no search, no settings.

GEN_OPS (optional): a file of ../runtime/ that registers the custom operators the sources call
(the individual's manifest.json names it as runtime_ops). It is loaded before the first substitution.

GEN_SOURCES_LOG (default: <GEN_SOURCES>/../load.log) receives one line per wrapper:
  subst <key>   the saved source was loaded
  nomatch <key> no saved source has this wrapper's input shapes (Inductor's own code runs)
A run is valid only with 3 or more 'subst' lines and no 'nomatch' line.

Compile-time tuning is switched off while GEN_SOURCES is set: the saved sources carry one fixed launch
setting per kernel, so Inductor's tuning on example inputs would only allocate memory and be discarded.
Compare stock sources and individual sources loaded the same way.
Remove compile caches before every process (~/.cache/vllm, /tmp/torchinductor_$USER)."""
import os

_DIR = os.environ.get('GEN_SOURCES')
if _DIR:
    import hashlib
    import re

    _LOG = os.environ.get('GEN_SOURCES_LOG') or os.path.join(os.path.dirname(os.path.abspath(_DIR)), 'load.log')

    def _key(src):
        src = re.sub(r'^r"""\nCompile-time auto-tuning block:.*?\n"""\n', '', src, count=1, flags=re.S)
        i = src.find('def call(')
        body = src[i:i + 20000] if i >= 0 else src
        lines = sorted(set(l.strip() for l in body.splitlines() if l.strip().startswith('assert_size_stride(arg')))
        return hashlib.md5('\n'.join(lines).encode()).hexdigest()

    _saved = {}
    for _f in ('first.py', 'middle.py', 'last.py'):
        with open(os.path.join(_DIR, _f)) as _h:
            _s = _h.read()
        _saved[_key(_s)] = _s

    _OPS = os.environ.get('GEN_OPS')
    _ops_loaded = [False]

    def _load_ops():
        if _OPS and not _ops_loaded[0]:
            _ops_loaded[0] = True
            import importlib.util
            spec = importlib.util.spec_from_file_location('gen_sources_ops', _OPS)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            with open(_LOG, 'a') as h:
                h.write('ops %s\n' % os.path.basename(_OPS))

    def _is_wrapper(src):
        return '\nclass Runner:' in src or ('\ndef call(args):' in src and 'assert_size_stride(arg' in src)

    def _install():
        from torch._inductor import codecache
        _orig = codecache.PyCodeCache.load_by_key_path

        def load_by_key_path(cls, key, path, *a, **k):
            with open(path) as h:
                src = h.read()
            if _is_wrapper(src):
                kk = _key(src)
                rep = _saved.get(kk)
                with open(_LOG, 'a') as h:
                    h.write('%s %s\n' % ('subst' if rep is not None else 'nomatch', kk[:16]))
                if rep is not None:
                    _load_ops()
                    with open(path, 'w') as h:
                        h.write(rep)
            return _orig.__func__(cls, key, path, *a, **k)
        codecache.PyCodeCache.load_by_key_path = classmethod(load_by_key_path)

        from torch._inductor import config as IC
        from torch._inductor.codegen import wrapper as W
        _gen = W.PythonWrapperCodegen.generate

        def generate(self, is_inference):
            with IC.patch({'triton.autotune_at_compile_time': False}):
                return _gen(self, is_inference)
        W.PythonWrapperCodegen.generate = generate

    import builtins
    import sys
    _oimp = builtins.__import__
    _done = {'v': False}

    def _imp(name, *a, **k):
        m = _oimp(name, *a, **k)
        cc = sys.modules.get('torch._inductor.codecache')
        if not _done['v'] and cc is not None and hasattr(cc, 'PyCodeCache'):
            _done['v'] = True
            _install()
        return m
    builtins.__import__ = _imp

