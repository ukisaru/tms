# -*- coding: utf-8 -*-
"""Post-grad FX passes of the P1 factors and the hook that appends them to Inductor's post-grad pipeline.

Passes, in the order the rig runs them (after vLLM's own post-grad passes):
  1. rope_qk_joint                (q/k RoPE -> one custom op, one program per token)
  2. small_m_gemm_form splitk<=16 (every aten.mm with a static 2-D bf16 weight -> p1::mm_skinny)

The order matters: the RoPE matcher looks for the qkv aten.mm, which the split-K pass replaces afterwards.
"""
import contextlib
import inspect
import operator
import sys

import torch

from . import ops as OPS

_AT = torch.ops.aten


# ---------------------------------------------------------------- FX helpers
def _fx_is(n, *targets):
    return isinstance(n, torch.fx.Node) and n.op == 'call_function' and n.target in targets


def _fx_val(n):
    return n.meta.get('val') if isinstance(n, torch.fx.Node) else None


def _static_shape(v):
    return isinstance(v, torch.Tensor) and all(isinstance(s, int) for s in v.shape)


def _fx_weight(bt):
    """If bt is permute(W, [1, 0]) (or t(W)) and W is a 2-D placeholder whose shape has no token symbol, return W."""
    if _fx_is(bt, _AT.permute.default) and list(bt.args[1]) == [1, 0]:
        w = bt.args[0]
    elif _fx_is(bt, _AT.t.default):
        w = bt.args[0]
    else:
        return None
    v = _fx_val(w)
    if isinstance(w, torch.fx.Node) and w.op == 'placeholder' and _static_shape(v) and v.dim() == 2:
        return w
    return None


def _fx_meta(node):
    """Compute meta['val'] of a new FX node under the graph's fake mode."""
    from torch._guards import detect_fake_mode
    vals = [a.meta.get('val') for a in node.all_input_nodes]
    fm = detect_fake_mode(vals)

    def conv(a):
        return a.meta['val'] if isinstance(a, torch.fx.Node) else a
    args = torch.fx.node.map_arg(node.args, conv)
    kwargs = torch.fx.node.map_arg(node.kwargs, conv)
    with (fm if fm is not None else contextlib.nullcontext()):
        node.meta['val'] = node.target(*args, **kwargs)
    return node


def _fx_ancestors(n, depth):
    """FX nodes reachable from n through arguments, up to depth levels."""
    seen, frontier = [], [n]
    for _ in range(depth):
        nxt = []
        for x in frontier:
            for a in x.all_input_nodes:
                if a not in seen:
                    seen.append(a)
                    nxt.append(a)
        frontier = nxt
    return seen


# ---------------------------------------------------------------- appending passes to post_grad_passes
@contextlib.contextmanager
def fx_chain(passes, rec):
    """Append `passes` to the tuple returned by torch._inductor.fx_passes.post_grad.get_custom_graph_passes when it
    is called for post_grad_custom_post_pass inside post_grad_passes (so they run after vLLM's pass manager).
    The pre-pass call site in the same function is told apart by its source line."""
    if not passes:
        yield
        return
    from torch._inductor.fx_passes import post_grad as _pg
    orig = _pg.get_custom_graph_passes
    lines = inspect.getsourcelines(_pg.post_grad_passes)
    calls = [lines[1] + i for i, s in enumerate(lines[0]) if 'get_custom_graph_passes(' in s]
    post_line = max(calls) if calls else None

    def gcp(custom_pass):
        r = tuple(orig(custom_pass))
        f = sys._getframe(1)
        if f.f_code is _pg.post_grad_passes.__code__ and post_line is not None and calls:
            near = min(calls, key=lambda ln: abs(ln - f.f_lineno))
            if near == post_line:
                r = r + tuple(passes)
                rec['fx_chain_calls'] = rec.get('fx_chain_calls', 0) + 1
        return r
    _pg.get_custom_graph_passes = gcp
    try:
        yield
    finally:
        _pg.get_custom_graph_passes = orig


# ---------------------------------------------------------------- rope_qk_joint, torch 2.13 graph form
def _rope_find(graph):
    """Find the q/k RoPE subgraph. Returns (qkv mm, [(cat, 'q'|'k', col start, col width)], positions,
    cos_sin_cache, (H_q, H_kv, D)) or None. Pattern: mm with (H_q + 2*H_kv)*D columns -> split_with_sizes ->
    index_select / index (cos_sin_cache[positions]) -> rotation mul/sub/add -> cat."""
    for mm in graph.nodes:
        if not _fx_is(mm, _AT.mm.default):
            continue
        sp = [u for u in mm.users if _fx_is(u, _AT.split_with_sizes.default)]
        if len(sp) != 1:
            continue
        sizes = [int(s) for s in sp[0].args[1]]
        if len(sizes) != 3 or sizes[1] != sizes[2]:
            continue
        starts = [0, sizes[0], sizes[0] + sizes[1]]
        gi = {}
        for u in sp[0].users:
            if u.op == 'call_function' and u.target is operator.getitem:
                gi[int(u.args[1])] = u
        cats = []
        pos = cache = None
        for c in graph.nodes:
            if not _fx_is(c, _AT.cat.default):
                continue
            anc = _fx_ancestors(c, 10)
            idx = [a for a in anc if _fx_is(a, _AT.index_select.default, _AT.index.Tensor)]
            if not idx or mm not in anc:
                continue
            which = [j for j in (0, 1) if gi.get(j) in anc]
            if len(which) != 1 or (2 in gi and gi[2] in anc):
                continue
            ix = idx[0]
            if ix.target is _AT.index_select.default:
                cache_, pos_ = ix.args[0], ix.args[2]
            else:
                cache_, pos_ = ix.args[0], ix.args[1][0]
            pos, cache = pos_, cache_
            j = which[0]
            cats.append((c, 'qk'[j], starts[j], sizes[j]))
        if len(cats) == 2 and pos is not None:
            cv = _fx_val(cache)
            if cv is None or not isinstance(cv.shape[-1], int):
                continue
            D = int(cv.shape[-1])
            if sizes[0] % D or sizes[1] % D:
                continue
            return mm, cats, pos, cache, (sizes[0] // D, sizes[1] // D, D)
    return None


def _rope213(graph, num_warps, st):
    f = _rope_find(graph)
    if f is None:
        st.append({'replaced': 0})
        return
    mm, cats, pos, cache, (hq, hkv, D) = f
    OPS.ROPE_HEADS[(int(_fx_val(mm).shape[1]), D)] = (hq, hkv)
    first_cat = min((c for c, _, _, _ in cats), key=lambda c: list(graph.nodes).index(c))
    with graph.inserting_before(first_cat):
        rq = _fx_meta(graph.call_function(torch.ops.p1.rope_qk_tok.default, (mm, pos, cache, int(num_warps))))
    outs = {}
    for j, nm in enumerate('qk'):
        with graph.inserting_after(rq):
            outs[nm] = graph.call_function(operator.getitem, (rq, j))
        outs[nm].meta['val'] = rq.meta['val'][j]
    for cat, which, start, width in cats:
        cv = _fx_val(cat)
        src = outs[which]
        if cv.dim() != 2:
            with graph.inserting_after(src):
                src = _fx_meta(graph.call_function(_AT.view.default, (src, [-1] + [int(s) for s in cv.shape[1:]])))
        cat.replace_all_uses_with(src)
    graph.eliminate_dead_code()
    graph.lint()
    st.append({'replaced': len(cats), 'form': 't213', 'heads': [hq, hkv, D], 'num_warps': int(num_warps)})


# ---------------------------------------------------------------- rope_qk_joint, torch 2.16 graph form
# qkv mm -> reshape -> split_with_sizes([Hq*D, Hkv*D, Hkv*D]) -> q and k each reshape -> permute [0,2,1,3] ->
# mul(x, unsqueeze(cos)) + mul(cat(neg(x[..., D/2:]), x[..., :D/2]), unsqueeze(sin)) -> permute -> reshape [-1, H, D].
# cos and sin are piece inputs (bf16 [1, s, D]); there is no index_select, so _rope_find does not match.
def _strip_view(n):
    while _fx_is(n, _AT.reshape.default, _AT.view.default):
        n = n.args[0]
    return n


def _rope_find216(graph):
    """Returns (qkv mm, cos, sin, [(final reshape, 'q'|'k', H)], (Hq, Hkv, D)) or None."""
    for sp in graph.nodes:
        if not _fx_is(sp, _AT.split_with_sizes.default):
            continue
        sizes = [int(s) for s in sp.args[1]] if all(isinstance(s, int) for s in sp.args[1]) else None
        if not sizes or len(sizes) != 3 or sizes[1] != sizes[2]:
            continue
        mm = _strip_view(sp.args[0])
        if not _fx_is(mm, _AT.mm.default) or _fx_weight(mm.args[1]) is None:
            continue
        gi = {int(u.args[1]): u for u in sp.users if u.op == 'call_function' and u.target is operator.getitem}
        outs, cs = [], None
        for j in (0, 1):
            g = gi.get(j)
            if g is None:
                break
            rs = [u for u in g.users if _fx_is(u, _AT.reshape.default, _AT.view.default)]
            if len(rs) != 1:
                break
            pm = [u for u in rs[0].users if _fx_is(u, _AT.permute.default) and list(u.args[1]) == [0, 2, 1, 3]]
            if len(pm) != 1:
                break
            P = pm[0]
            muls = [u for u in P.users if _fx_is(u, _AT.mul.Tensor)]
            if len(muls) != 1:
                break
            m_cos = muls[0]
            adds = [u for u in m_cos.users if _fx_is(u, _AT.add.Tensor)]
            if len(adds) != 1:
                break
            ad = adds[0]
            m_sin = ad.args[1] if ad.args[0] is m_cos else ad.args[0]
            if not _fx_is(m_sin, _AT.mul.Tensor):
                break
            cat_ = m_sin.args[0] if _fx_is(m_sin.args[0], _AT.cat.default) else m_sin.args[1]
            if not _fx_is(cat_, _AT.cat.default) or P not in _fx_ancestors(cat_, 3):
                break
            uc = m_cos.args[1] if m_cos.args[0] is P else m_cos.args[0]
            us = m_sin.args[1] if m_sin.args[0] is cat_ else m_sin.args[0]
            if not (_fx_is(uc, _AT.unsqueeze.default) and _fx_is(us, _AT.unsqueeze.default)):
                break
            cos_, sin_ = uc.args[0], us.args[0]
            if not (isinstance(cos_, torch.fx.Node) and cos_.op == 'placeholder' and isinstance(sin_, torch.fx.Node) and sin_.op == 'placeholder'):
                break
            if cs is not None and cs != (cos_, sin_):
                break
            cs = (cos_, sin_)
            p2 = [u for u in ad.users if _fx_is(u, _AT.permute.default) and list(u.args[1]) == [0, 2, 1, 3]]
            if len(p2) != 1 or len(ad.users) != 1:
                break
            fin = [u for u in p2[0].users if _fx_is(u, _AT.reshape.default, _AT.view.default)]
            if len(fin) != 1 or len(p2[0].users) != 1:
                break
            fv = _fx_val(fin[0])
            if fv is None or fv.dim() != 3 or not isinstance(fv.shape[1], int) or not isinstance(fv.shape[2], int):
                break
            outs.append((fin[0], 'qk'[j], int(fv.shape[1])))
        if len(outs) != 2 or cs is None:
            continue
        cv = _fx_val(cs[0])
        if cv is None or not isinstance(cv.shape[-1], int):
            continue
        D = int(cv.shape[-1])
        hq, hkv = outs[0][2], outs[1][2]
        if hq * D != sizes[0] or hkv * D != sizes[1]:
            continue
        return mm, cs[0], cs[1], outs, (hq, hkv, D)
    return None


def _rope216(graph, num_warps, st):
    f = _rope_find216(graph)
    if f is None:
        return
    mm, cos_, sin_, outs, (hq, hkv, D) = f
    OPS.register('2.16')
    order = {x: i for i, x in enumerate(graph.nodes)}
    first = min((o for o, _, _ in outs), key=lambda o: order[o])
    with graph.inserting_before(first):
        rq = _fx_meta(graph.call_function(torch.ops.p1.rope_qk_tok_cs.default, (mm, cos_, sin_, hq, hkv, int(num_warps))))
    res = {}
    for j, nm in enumerate('qk'):
        with graph.inserting_after(rq):
            res[nm] = graph.call_function(operator.getitem, (rq, j))
        res[nm].meta['val'] = rq.meta['val'][j]
    for fin, which, H in outs:
        with graph.inserting_after(res[which]):
            v = _fx_meta(graph.call_function(_AT.reshape.default, (res[which], [-1, H, D])))
        fin.replace_all_uses_with(v)
    graph.eliminate_dead_code()
    graph.lint()
    st[-1] = {'replaced': len(outs), 'form': 't216', 'heads': [hq, hkv, D], 'num_warps': int(num_warps)}


def rope_qk_joint_pass_factory(family, num_warps, st):
    """The torch 2.13 form is tried first; the torch 2.16 form is tried only on 2.16 and only if the 2.13 form
    replaced nothing in this piece (same as the rig)."""
    def rope_qk_joint_pass(graph):
        _rope213(graph, num_warps, st)
        if family != '2.16' or (st and st[-1].get('replaced')):
            return
        _rope216(graph, num_warps, st)
    return rope_qk_joint_pass


# ---------------------------------------------------------------- small_m_gemm_form = splitk_triton<=thr
def splitk_pass_factory(thr, st):
    """Replace every aten.mm(A, permute(W)) whose W is a static 2-D bf16 placeholder by p1::mm_skinny(A, W, thr).
    At run time the op uses split-K when the row count M <= thr, and torch.mm otherwise. All pieces."""
    def small_m_gemm_form_splitk_pass(graph):
        n_rep, cfg = 0, {}
        for m in list(graph.nodes):
            if not _fx_is(m, _AT.mm.default):
                continue
            w = _fx_weight(m.args[1])
            if w is None:
                continue
            wv = _fx_val(w)
            if wv.dtype != torch.bfloat16:
                continue
            N, K = int(wv.shape[0]), int(wv.shape[1])
            try:
                S, cl, n_sm = OPS.splitk_S(N, K, OPS.DEVICE)
                cfg['%dx%d' % (N, K)] = {'S': S, 'clamped': bool(cl), 'n_sm': n_sm}
            except Exception as e:      # noqa: BLE001  device properties unavailable; S is decided at run time by the same rule
                cfg['%dx%d' % (N, K)] = {'S': None, 'why': '%s: %s' % (type(e).__name__, str(e)[:60])}
            with graph.inserting_before(m):
                nn = _fx_meta(graph.call_function(torch.ops.p1.mm_skinny.default, (m.args[0], w, int(thr))))
            m.replace_all_uses_with(nn)
            graph.erase_node(m)
            n_rep += 1
        graph.eliminate_dead_code()
        graph.lint()
        st.append({'replaced': n_rep, 'thr': int(thr), 'cfg': cfg,
                   'S_clamped': any(v.get('clamped') for v in cfg.values())})
    return small_m_gemm_form_splitk_pass
