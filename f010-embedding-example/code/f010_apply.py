# -*- coding: utf-8 -*-
"""F010: one-row example of the embedding table while compiling.

Excerpt of the code that applied F010 in the measured runs.
Function bodies are copied unchanged, except:
  - the gate that switched the factor on for one individual is removed (here it is always on),
  - two internal names are renamed (_f010_target, ROWS_MIN_F010),
  - Japanese comments and docstrings are removed and log strings are translated to English.

How it works: while Inductor writes the benchmark code that tunes kernel launch settings at compile time
(PythonWrapperCodegen.generate_example_arg_value), the example of the embedding table (a graph input whose
first dimension is static and >= 32768, read only by a gather in one kernel) is replaced by a 1-row example,
and the example of the int32/int64 index tensor of that kernel is filled with 0. The tensors used when the
compiled code runs are not changed. Two forms of the example line are handled:
  torch 2.10 / 2.13:  NAME = generate_example_value(size, stride, dev, dtype, offset, alloc)
  torch 2.16:         _autotune_storage_N = generate_example_value((S,), (1,), ...) and NAME = torch.as_strided(...)

Use: run each Inductor compilation inside `with applied(log):` (see f010_hook.py).
"""
import contextlib
import re

import torch
from torch._inductor.virtualized import V


ROWS_MIN_F010 = 32768


def _static_int(x):
    try:
        if isinstance(x, bool):
            return None
        if isinstance(x, int):
            return int(x)
        if getattr(x, 'is_Integer', False):
            return int(x)
    except Exception:      # noqa: BLE001
        pass
    return None


def _load_spans(body):
    spans, i = [], 0
    while True:
        a = body.find('tl.load(', i)
        if a < 0:
            break
        k, depth, q = a + len('tl.load('), 1, None
        while k < len(body) and depth:
            ch = body[k]
            if q:
                if ch == q:
                    q = None
            elif ch in '\'"':
                q = ch
            elif ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            k += 1
        if depth:
            break
        spans.append((a, k))
        i = k
    return spans


def _first_arg(inner):
    depth, q = 0, None
    for i, ch in enumerate(inner):
        if q:
            if ch == q:
                q = None
        elif ch in '\'"':
            q = ch
        elif ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        elif ch == ',' and depth == 0:
            return inner[:i]
    return inner


def _f010_target(name, kernels):
    import torch as _torch
    try:
        buf = V.graph.graph_inputs.get(name) or V.graph.get_buffer(name)
        size = list(buf.get_size())
    except Exception:      # noqa: BLE001
        return None, 'cannot read the shape'
    r0 = _static_int(size[0]) if size else None
    if r0 is None or r0 < ROWS_MIN_F010:
        return None, None
    readers = set()
    for sn in getattr(V.graph.scheduler, 'nodes', []) or []:
        for x in sn.get_nodes():
            try:
                if name in {d.name for d in x.read_writes.reads}:
                    readers.add(x.get_name())
            except Exception:      # noqa: BLE001
                pass
    ks = [(kn, kv) for kn, kv in kernels.items() if name in kv['inputs']]
    if len(ks) != 1 or not readers or not readers <= ks[0][1]['nodes']:
        return None, 'nodes reading %s are not in one kernel (%d kernels)' % (name, len(ks))
    kn, kv = ks[0]
    ptr = kv['inputs'][name]
    if not re.match(r'^in_ptr\d+$', ptr):
        return None, 'argument of %s is not an in_ptr (%s)' % (name, ptr)
    body = kv['src']
    loads = [body[a + len('tl.load('):b - 1] for a, b in _load_spans(body)]
    mine = [x for x in loads if re.match(r'^\s*%s\b' % re.escape(ptr), _first_arg(x))]
    if not mine or not all(re.search(r'\btmp\d+\b', _first_arg(x)) for x in mine):
        return None, 'read of %s is not indexed by a value read from another argument (gather)' % ptr
    if re.search(r'tl\.store\(\s*%s\b' % re.escape(ptr), body):
        return None, 'writes to %s' % ptr
    idx = set()
    for b2, p2 in kv['inputs'].items():
        if b2 == name:
            continue
        try:
            dt = V.graph.get_dtype(b2)
        except Exception:      # noqa: BLE001
            continue
        if dt in (_torch.int32, _torch.int64):
            idx.add(b2)
    if not idx:
        return None, 'no int32/int64 index argument for the gather'
    return idx, None


_ASS_RE = re.compile(r"^(?P<name>\w+) = torch\.as_strided\((?P<st>_autotune_storage_\d+), [\(\[](?P<size>[^()\[\]]*)[\)\]], [\(\[](?P<stride>[^()\[\]]*)[\)\]], (?P<off>\d+)\)$")


_STO_RE = re.compile(r"^(?P<st>_autotune_storage_\d+) = generate_example_value\(\((?P<n>\d+),\), \(1,\), '(?P<dev>[^']*)', (?P<dt>torch\.\w+), 0, \((?P=n),\)\)$")


def _shrink216(L, ms, last):
    st = ms.group('st')
    sz = [int(x) for x in re.findall(r'\d+', ms.group('size'))]
    sd = [int(x) for x in re.findall(r'\d+', ms.group('stride'))]
    if int(ms.group('off')) != 0 or len(sz) != 2 or sd != [sz[1], 1]:
        return 'torch 2.16: table example is not a contiguous 2-D tensor'
    js = [j for j, l2 in enumerate(L) if isinstance(l2, str) and re.search(r'\b%s\b' % st, l2)]
    if len(js) != 2 or js[1] != len(L) - 1:
        return 'torch 2.16: storage %s is used by other lines' % st
    sm = _STO_RE.match(L[js[0]].strip())
    if sm is None or int(sm.group('n')) != sz[0] * sz[1]:
        return 'torch 2.16: cannot read the storage line'
    W = sz[1]
    l0 = L[js[0]]
    L[js[0]] = "%s%s = generate_example_value((%d,), (1,), '%s', %s, 0, (%d,))" % (l0[:len(l0) - len(l0.lstrip())], st, W, sm.group('dev'), sm.group('dt'), W)
    L[-1] = '%s%s = torch.as_strided(%s, (1, %d), (%d, 1), 0)' % (last[:len(last) - len(last.lstrip())], ms.group('name'), st, W, W)
    return None


_EXV_RE = re.compile(r"^(?P<name>\w+) = generate_example_value\((?P<size>\([^()]*\)), (?P<stride>\([^()]*\)), '(?P<dev>[^']*)', "
                     r"(?P<dt>torch\.\w+), (?P<off>\d+), (?P<alloc>\([^()]*\))\)$")


@contextlib.contextmanager
def applied(log):
    lg = log.setdefault('compile_autotune_example_shrink', {'shrunk': [], 'zeroed': [], 'clamped': [], 'cfg_off': []})
    from torch._inductor.codegen import wrapper as _wr
    from torch._inductor.codegen import triton as _tri
    orig = _wr.PythonWrapperCodegen.generate_example_arg_value
    o_tdk = _tri.TritonScheduling.define_kernel
    kernels = {}
    state = {'tabs': {}, 'idx': set(), 'seen': set()}

    def tdk(self, src_code, node_schedule, kernel, *a, **k):
        name = o_tdk(self, src_code, node_schedule, kernel, *a, **k)
        try:
            nodes = set()
            for n in (node_schedule or []):
                if hasattr(n, 'get_name') and hasattr(n, 'read_writes'):
                    nodes.add(n.get_name())
            kernels[name] = {'inputs': dict(getattr(kernel.args, 'input_buffers', {}) or {}), 'src': src_code, 'nodes': nodes}
        except Exception as e:      # noqa: BLE001
            lg['clamped'].append({'kernel': str(name), 'why': 'kernel source record %s: %s' % (type(e).__name__, str(e)[:80])})
        return name

    def targets():
        if not state['seen']:
            names = list(getattr(V.graph, 'graph_inputs', {}) or {})
            state['seen'].update(names or ['-'])
            for nm in names:
                try:
                    idx, why = _f010_target(nm, kernels)
                    if idx:
                        state['tabs'][nm] = idx
                        state['idx'] |= idx
                    elif why:
                        lg['clamped'].append({'arg': nm, 'why': why})
                except Exception as e:      # noqa: BLE001
                    lg['clamped'].append({'arg': nm, 'why': 'target check %s: %s' % (type(e).__name__, str(e)[:80])})
        return state['tabs'], state['idx']

    def gea(self, arg, arg_type, raw_arg=None, **kw):
        out = orig(self, arg, arg_type, raw_arg, **kw)
        try:
            if isinstance(arg_type, torch.dtype) and isinstance(out, str):
                tabs, idxs = targets()
                if out in tabs:
                    L = self.kernel_autotune_calls._lines
                    last = L[-1] if L else None
                    m = _EXV_RE.match(last.strip()) if isinstance(last, str) else None
                    ms = _ASS_RE.match(last.strip()) if (m is None and isinstance(last, str)) else None
                    if ms is not None and ms.group('name') == out:
                        why = _shrink216(L, ms, last)
                        if why:
                            lg['clamped'].append({'arg': out, 'why': why})
                        elif out not in lg['shrunk']:
                            lg['shrunk'].append(out)
                    elif m is None or m.group('name') != out:
                        lg['clamped'].append({'arg': out, 'why': 'last line is not an example-value line'})
                    elif int(m.group('off')) != 0:
                        lg['clamped'].append({'arg': out, 'why': 'example offset is not 0'})
                    else:
                        sz = [int(x) for x in re.findall(r'\d+', m.group('size'))]
                        new_sz = '(%s)' % ', '.join(str(x) for x in ([1] + sz[1:])) if len(sz) > 1 else '(1,)'
                        lead = last[:len(last) - len(last.lstrip())]
                        L[-1] = "%s%s = generate_example_value(%s, %s, '%s', %s, 0, %s)" % (
                            lead, out, new_sz, m.group('stride'), m.group('dev'), m.group('dt'), new_sz)
                        if out not in lg['shrunk']:
                            lg['shrunk'].append(out)
                elif out in idxs:
                    self.kernel_autotune_calls.writeline('%s.zero_()' % out)
                    if out not in lg['zeroed']:
                        lg['zeroed'].append(out)
        except Exception as e:      # noqa: BLE001
            lg['clamped'].append({'arg': str(arg)[:40], 'why': '%s: %s' % (type(e).__name__, str(e)[:80])})
        return out
    _wr.PythonWrapperCodegen.generate_example_arg_value = gea
    _tri.TritonScheduling.define_kernel = tdk
    try:
        yield
    finally:
        _wr.PythonWrapperCodegen.generate_example_arg_value = orig
        _tri.TritonScheduling.define_kernel = o_tdk
