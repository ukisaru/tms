# -*- coding: utf-8 -*-
"""Scheduler / lowering / layout / heuristic hooks of the P1 factors.

  order            hash-selected swaps of adjacent independent scheduler nodes (after fusion and again after
                   combo-kernel creation)
  layout_pad       hash-selected buffers get a row pitch of size[-1] + 64 elements (graph outputs excluded)
  norm_single_read RMSNorm reductions (origin contains aten.rsqrt) with reduction_numel <= 4096 are forced to a
                   persistent (single-read) reduction
  large_input_gather_lowering = extern
                   aten.embedding is lowered as an ATen fallback (extern kernel) instead of an Inductor gather

Selection by hash: hit(key, frac, seed) is md5('%s|%s' % (seed, key)), first 8 hex digits, modulo 10000, compared
with frac * 10000. Keys are FX origin node names, so the selection does not depend on fusion boundaries.
All logic is copied from the measuring rig; only comments and log keys were translated.
"""
import contextlib
import hashlib

import torch


# ---------------------------------------------------------------- hash selection
def hit(key, frac, seed):
    h = int(hashlib.md5(('%s|%s' % (seed, key)).encode()).hexdigest()[:8], 16)
    return (h % 10000) < frac * 10000


def _origins(n):
    s = set()
    try:
        for x in n.get_nodes():
            try:
                s |= {o.name for o in x.node.get_origins()}
            except Exception:      # noqa: BLE001
                s.add(x.get_name())
    except Exception:      # noqa: BLE001
        s.add(str(n))
    return s


def basepairs(a, b):
    """Pairs of origin FX nodes spanning the two scheduler nodes ('x#y' with the smaller name first)."""
    oa, ob = _origins(a), _origins(b)
    return sorted({('%s#%s' % (x, y)) if x < y else ('%s#%s' % (y, x)) for x in oa for y in ob if x != y})


def pair_hit(a, b, frac, seed):
    return [k for k in basepairs(a, b) if hit(k, frac, seed)]


def layout_hit(axis, name, frac, seed):
    return hit('%s|%s' % (axis, name), frac, seed)


# ---------------------------------------------------------------- order
def order_pass(order, out_list, prev):
    """order = [frac, seed]. Walks the node list; a selected adjacent pair (a, b) with no read/write dependency
    and no shared output is swapped, then the walk skips past both."""
    def names_out(n):
        try:
            return set(n.get_buffer_names())
        except Exception:      # noqa: BLE001
            return {n.get_name()}

    def names_in(n):
        try:
            return {d.name for d in n.read_writes.reads}
        except Exception:      # noqa: BLE001
            return set()

    def p(nodes):
        nodes = prev(nodes) if prev is not None else nodes
        nodes = list(nodes)
        i = 0
        while i < len(nodes) - 1:
            a, b = nodes[i], nodes[i + 1]
            ks = pair_hit(a, b, order[0], order[1]) if order else []
            k = ks[0] if ks else None
            if ks:
                ao, bo, ai, bi = names_out(a), names_out(b), names_in(a), names_in(b)
                if not (ao & bi or bo & ai or ao & bo):
                    nodes[i], nodes[i + 1] = b, a
                    out_list.append(k)
                    i += 2
                    continue
            i += 1
        return nodes
    return p


@contextlib.contextmanager
def order_post_fusion(order, out_list):
    """Chain the swap pass on config._post_fusion_custom_pass (runs after fusion)."""
    from torch._inductor import config as IC
    keep = IC._post_fusion_custom_pass
    IC._post_fusion_custom_pass = order_pass(order, out_list, keep)
    try:
        yield
    finally:
        IC._post_fusion_custom_pass = keep


@contextlib.contextmanager
def order_after_combo(order, out_list):
    """vLLM compiles pieces with combo_kernels=True; the min_order sort at the end of create_combo_kernel_nodes undoes
    the swaps, so the same swap pass runs once more after it."""
    from torch._inductor.scheduler import Scheduler
    orig = Scheduler.create_combo_kernel_nodes
    swap = order_pass(order, out_list, None)

    def ck(self, *a, **k):
        r = orig(self, *a, **k)
        self.nodes = swap(self.nodes)
        return r
    Scheduler.create_combo_kernel_nodes = ck
    try:
        yield
    finally:
        Scheduler.create_combo_kernel_nodes = orig


# ---------------------------------------------------------------- layout_pad
def _pad_strides(size, pad):
    """Exact strides with row pitch size[-1] + pad (innermost 1, outer = product of the inner sizes)."""
    strides = [1] * len(size)
    strides[-2] = size[-1] + int(pad)
    for i in range(len(size) - 3, -1, -1):
        strides[i] = strides[i + 1] * size[i + 1]
    return strides


@contextlib.contextmanager
def layout_pad(pd, out_list):
    """pd = [frac, unit, seed]. Replaces ComputedBuffer.decide_layout / Buffer.freeze_layout: a FlexibleLayout buffer
    with >= 2 dims whose smallest origin name is selected (and which is not a graph output) is frozen with exact
    strides padded by `unit` elements per row."""
    from torch._inductor import ir as _ir
    from torch._inductor.virtualized import V
    o_dec, o_frz = _ir.ComputedBuffer.decide_layout, _ir.Buffer.freeze_layout

    def _is_out():
        try:
            return any(u.op == 'output' for u in V.get_current_node().users)
        except Exception:      # noqa: BLE001
            return False

    def _try(buf):
        if not isinstance(buf, _ir.ComputedBuffer) or not isinstance(buf.layout, _ir.FlexibleLayout):
            return False
        size = list(buf.layout.size)
        if len(size) < 2:
            return False
        try:
            names = sorted({o.name for o in buf.get_origins()})
        except Exception:      # noqa: BLE001
            return False
        if pd and not _is_out() and layout_hit('layout_pad', names[0], pd[0], pd[2]):
            buf.freeze_layout_with_exact_strides(_pad_strides(size, pd[1]))
            out_list.append({'nodes': names, 'op': 'pad', 'unit': int(pd[1])})
            return True
        return False

    def dec(self):
        return None if _try(self) else o_dec(self)

    def frz(self):
        return None if _try(self) else o_frz(self)
    _ir.ComputedBuffer.decide_layout = dec
    _ir.Buffer.freeze_layout = frz
    try:
        yield
    finally:
        _ir.ComputedBuffer.decide_layout = o_dec
        _ir.Buffer.freeze_layout = o_frz


# ---------------------------------------------------------------- norm_single_read
def _is_norm_features(features):
    """Whether a SchedulerNode in features.node_schedule has aten.rsqrt.default among its origins."""
    from torch._inductor import scheduler as _sch
    rs = torch.ops.aten.rsqrt.default
    names = []
    found = False
    for n in getattr(features, 'node_schedule', None) or []:
        if not isinstance(n, _sch.SchedulerNode):
            continue
        names.append(n.get_name())
        try:
            if any(getattr(o, 'target', None) is rs for o in n.node.get_origins()):
                found = True
        except Exception:      # noqa: BLE001
            pass
    return found, tuple(names)


@contextlib.contextmanager
def norm_single_read(rmax, rec, errors):
    """Override should_use_persistent_reduction of the active InductorChoices class: for a non-cooperative reduction
    whose nodes come from an RMSNorm (rsqrt origin) and whose reduction_numel is a constant <= rmax, return True
    (one pass, the row is read once). Larger or symbolic sizes keep the stock decision (recorded as clamped)."""
    import sympy
    from torch._inductor import config as IC
    from torch._inductor.virtualized import V
    keep = getattr(IC, 'inductor_choices_class', None)
    if keep is not None:
        base_factory = keep
    else:
        from torch._inductor.choices import InductorChoices
        base_factory = InductorChoices
    seen = {}

    def wrap(inst):
        Base = type(inst)
        base_fn = Base.should_use_persistent_reduction

        class NormSingleRead(Base):
            @staticmethod
            def should_use_persistent_reduction(features, cooperative_reduction):
                before = base_fn(features, cooperative_reduction)
                if cooperative_reduction:
                    return before
                try:
                    is_norm, names = _is_norm_features(features)
                    if not is_norm:
                        return before
                    rn = features.reduction_numel
                    if isinstance(rn, (int, sympy.Integer)) and int(rn) <= rmax:
                        after = True
                    else:
                        rec['clamped'] = rec.get('clamped', 0) + 1
                        after = before
                    if names not in seen:
                        seen[names] = True
                        rec['applied'].append({'nodes': list(names), 'before': bool(before), 'after': bool(after),
                                               'reduction_numel': str(features.reduction_numel)})
                    return after
                except Exception as e:      # noqa: BLE001
                    errors.append('norm_single_read %s: %s' % (type(e).__name__, str(e)[:80]))
                    return before

        inst.__class__ = NormSingleRead
        return inst
    IC.inductor_choices_class = lambda: wrap(base_factory())
    V.set_choices_handler(wrap(base_factory()))
    try:
        yield
    finally:
        IC.inductor_choices_class = keep


# ---------------------------------------------------------------- large_input_gather_lowering = extern
@contextlib.contextmanager
def embedding_extern(rec):
    """Replace the Inductor lowering of aten.embedding.default by the ATen fallback for the duration of one compile.
    Whether the fallback was actually used is counted from the generated wrapper code (see codegen_scan)."""
    from torch._inductor import lowering as L
    key = torch.ops.aten.embedding.default
    had = key in L.lowerings
    saved = L.lowerings.get(key)
    L.lowerings[key] = L.fallback_handler(key, add_to_fallback_set=False)
    rec['compiles_with_extern_lowering'] = rec.get('compiles_with_extern_lowering', 0) + 1
    try:
        yield
    finally:
        if had:
            L.lowerings[key] = saved
        else:
            L.lowerings.pop(key, None)
