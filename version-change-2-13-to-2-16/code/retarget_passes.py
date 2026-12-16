# -*- coding: utf-8 -*-
"""The two rewrites that were re-targeted to the PyTorch 2.16 / vLLM 0.35.0 graph (Llama 3.1 8B, post-grad FX).

1. Rotary q and k in one kernel
   2.16 form: qkv = mm(x, Wqkv^T) -> split_with_sizes([Hq*D, Hkv*D, Hkv*D]); q and k each go
              reshape [1, s, H, D] -> permute [0, 2, 1, 3] -> x*cos + cat(-x2, x1)*sin -> permute -> reshape [-1, H, D],
              with cos and sin as graph inputs (bf16 [1, s, D]).
   Replaced with: one custom op, tug::rope_qk, that rotates all q and k heads of a token in one Triton program
              (cos and sin read once per token, fp32 math, one rounding to bf16).

2. Residual add folded into the matrix multiplication
   2.16 form: add(residual, reshape(mm(A, W^T))) in bf16 (attention output projection), and
              add(previous sum, reshape(mm(A, W^T))) (MLP down projection).
   Replaced with: addmm(residual, A, W^T), so the add runs in the GEMM epilogue.

count_forms() also counts the forms these rewrites looked for on PyTorch 2.13 / vLLM 0.31.0
(cos/sin taken with index_select from a cos_sin_cache; mm -> fp32 -> add for the residual), so a run shows
how many places each form has in the graph being compiled.

Nothing here depends on vLLM; the passes take a torch.fx.Graph. retarget_hook.py installs them into vLLM.
"""
import operator

import torch

AT = torch.ops.aten
NUM_WARPS = 4


# ---------------------------------------------------------------- FX helpers
def is_op(n, *targets):
    return isinstance(n, torch.fx.Node) and n.op == 'call_function' and n.target in targets


def val(n):
    return n.meta.get('val') if isinstance(n, torch.fx.Node) else None


def weight_of(bt):
    """bt = permute(W, [1, 0]) or t(W) with W a 2-D graph input of static shape -> W, else None"""
    if is_op(bt, AT.permute.default) and list(bt.args[1]) == [1, 0]:
        w = bt.args[0]
    elif is_op(bt, AT.t.default):
        w = bt.args[0]
    else:
        return None
    v = val(w)
    if isinstance(w, torch.fx.Node) and w.op == 'placeholder' and isinstance(v, torch.Tensor) \
            and v.dim() == 2 and all(isinstance(s, int) for s in v.shape):
        return w
    return None


def with_meta(node):
    """Computes meta['val'] of a new node with the graph's fake mode."""
    import contextlib
    from torch._guards import detect_fake_mode
    fm = detect_fake_mode([a.meta.get('val') for a in node.all_input_nodes])

    def conv(a):
        return a.meta['val'] if isinstance(a, torch.fx.Node) else a
    args = torch.fx.node.map_arg(node.args, conv)
    kwargs = torch.fx.node.map_arg(node.kwargs, conv)
    with (fm if fm is not None else contextlib.nullcontext()):
        node.meta['val'] = node.target(*args, **kwargs)
    return node


def ancestors(n, depth):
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


def strip_view(n):
    while is_op(n, AT.reshape.default, AT.view.default):
        n = n.args[0]
    return n


# ---------------------------------------------------------------- the rotary op
_OPS = {}


def register_ops():
    """Registers tug::rope_qk. Call it in every process that runs or captures the compiled graph."""
    if _OPS:
        return
    import triton
    import triton.language as tl

    @triton.jit
    def _rope_qk_kernel(src, dstq, dstk, cos, sin, ld_src, ld_q, ld_k, ld_cs, H_TOT, H_Q,
                        HB: tl.constexpr, HALF: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)          # one program per token, all heads
        h = tl.arange(0, HB)[:, None]
        d = tl.arange(0, HALF)[None, :]
        hm = h < H_TOT
        cb = cos + t * ld_cs
        sb = sin + t * ld_cs
        c1 = tl.load(cb + d).to(tl.float32)        # cos/sin read once per token, broadcast over heads
        c2 = tl.load(cb + HALF + d).to(tl.float32)
        s1 = tl.load(sb + d).to(tl.float32)
        s2 = tl.load(sb + HALF + d).to(tl.float32)
        base = src + t * ld_src + h * (2 * HALF)
        x1 = tl.load(base + d, mask=hm, other=0.0).to(tl.float32)
        x2 = tl.load(base + HALF + d, mask=hm, other=0.0).to(tl.float32)
        o1 = (x1 * c1 - x2 * s1).to(src.dtype.element_ty)     # x*cos + cat(-x2, x1)*sin, first half
        o2 = (x2 * c2 + x1 * s2).to(src.dtype.element_ty)     # second half
        mq = hm & (h < H_Q)
        mk = hm & (h >= H_Q)
        qb = dstq + t * ld_q + h * (2 * HALF)
        tl.store(qb + d, o1, mask=mq)
        tl.store(qb + HALF + d, o2, mask=mq)
        kb = dstk + t * ld_k + (h - H_Q) * (2 * HALF)
        tl.store(kb + d, o1, mask=mk)
        tl.store(kb + HALF + d, o2, mask=mk)

    @torch.library.custom_op('tug::rope_qk', mutates_args=())
    def rope_qk(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, hq: int, hkv: int,
                num_warps: int) -> tuple[torch.Tensor, torch.Tensor]:
        M = qkv.shape[0]
        D = int(cos.shape[-1])
        q = torch.empty((M, hq * D), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((M, hkv * D), dtype=qkv.dtype, device=qkv.device)
        if M > 0:
            c2 = cos.reshape(-1, D)
            s2 = sin.reshape(-1, D)
            if c2.stride(-1) != 1 or s2.stride(-1) != 1 or c2.stride(0) != s2.stride(0):
                c2, s2 = c2.contiguous(), s2.contiguous()
            ht = hq + hkv
            hb = 1
            while hb < ht:
                hb *= 2
            _rope_qk_kernel[(M,)](qkv, q, k, c2, s2, qkv.stride(0), q.stride(0), k.stride(0), c2.stride(0),
                                  ht, hq, HB=hb, HALF=D // 2, num_warps=int(num_warps))
        return q, k

    @rope_qk.register_fake
    def _(qkv, cos, sin, hq, hkv, num_warps):
        D = int(cos.shape[-1])
        return qkv.new_empty((qkv.shape[0], hq * D)), qkv.new_empty((qkv.shape[0], hkv * D))

    _OPS['rope_qk'] = rope_qk


def rope_reference(qkv, cos, sin, hq, hkv):
    """The same computation as the 2.16 graph, in plain PyTorch (for the correctness test)."""
    D = cos.shape[-1]
    s = qkv.shape[0]
    q, k, _ = qkv.reshape(1, s, -1).split([hq * D, hkv * D, hkv * D], -1)
    out = []
    for x, H in ((q, hq), (k, hkv)):
        p = x.reshape(1, s, H, D).permute(0, 2, 1, 3)
        r = torch.cat([-p[..., D // 2:], p[..., :D // 2]], -1)
        a = p * cos.unsqueeze(1) + r * sin.unsqueeze(1)
        out.append(a.permute(0, 2, 1, 3).reshape(s, H * D))
    return out


# ---------------------------------------------------------------- finders
def find_rope_216(graph):
    """-> (qkv mm, cos, sin, [(final reshape, 'q'|'k', H)], (Hq, Hkv, D)) or None"""
    for sp in graph.nodes:
        if not is_op(sp, AT.split_with_sizes.default):
            continue
        sizes = [int(s) for s in sp.args[1]] if all(isinstance(s, int) for s in sp.args[1]) else None
        if not sizes or len(sizes) != 3 or sizes[1] != sizes[2]:
            continue
        mm = strip_view(sp.args[0])
        if not is_op(mm, AT.mm.default) or weight_of(mm.args[1]) is None:
            continue
        gi = {int(u.args[1]): u for u in sp.users if u.op == 'call_function' and u.target is operator.getitem}
        outs, cs = [], None
        for j in (0, 1):
            g = gi.get(j)
            if g is None:
                break
            rs = [u for u in g.users if is_op(u, AT.reshape.default, AT.view.default)]
            if len(rs) != 1:
                break
            pm = [u for u in rs[0].users if is_op(u, AT.permute.default) and list(u.args[1]) == [0, 2, 1, 3]]
            if len(pm) != 1:
                break
            P = pm[0]
            muls = [u for u in P.users if is_op(u, AT.mul.Tensor)]
            if len(muls) != 1:
                break
            m_cos = muls[0]
            adds = [u for u in m_cos.users if is_op(u, AT.add.Tensor)]
            if len(adds) != 1:
                break
            ad = adds[0]
            m_sin = ad.args[1] if ad.args[0] is m_cos else ad.args[0]
            if not is_op(m_sin, AT.mul.Tensor):
                break
            cat_ = m_sin.args[0] if is_op(m_sin.args[0], AT.cat.default) else m_sin.args[1]
            if not is_op(cat_, AT.cat.default) or P not in ancestors(cat_, 3):
                break
            uc = m_cos.args[1] if m_cos.args[0] is P else m_cos.args[0]
            us = m_sin.args[1] if m_sin.args[0] is cat_ else m_sin.args[0]
            if not (is_op(uc, AT.unsqueeze.default) and is_op(us, AT.unsqueeze.default)):
                break
            cos_, sin_ = uc.args[0], us.args[0]
            if not (isinstance(cos_, torch.fx.Node) and cos_.op == 'placeholder'
                    and isinstance(sin_, torch.fx.Node) and sin_.op == 'placeholder'):
                break
            if cs is not None and cs != (cos_, sin_):
                break
            cs = (cos_, sin_)
            p2 = [u for u in ad.users if is_op(u, AT.permute.default) and list(u.args[1]) == [0, 2, 1, 3]]
            if len(p2) != 1 or len(ad.users) != 1:
                break
            fin = [u for u in p2[0].users if is_op(u, AT.reshape.default, AT.view.default)]
            if len(fin) != 1 or len(p2[0].users) != 1:
                break
            fv = val(fin[0])
            if fv is None or fv.dim() != 3 or not isinstance(fv.shape[1], int) or not isinstance(fv.shape[2], int):
                break
            outs.append((fin[0], 'qk'[j], int(fv.shape[1])))
        if len(outs) != 2 or cs is None:
            continue
        cv = val(cs[0])
        if cv is None or not isinstance(cv.shape[-1], int):
            continue
        D = int(cv.shape[-1])
        hq, hkv = outs[0][2], outs[1][2]
        if hq * D != sizes[0] or hkv * D != sizes[1]:
            continue
        return mm, cs[0], cs[1], outs, (hq, hkv, D)
    return None


def residual_mm(add_):
    """add_ = add(a, b) with one side reshape(mm(A, W^T)) used only here -> (other side, mm), else None"""
    for x, y in ((add_.args[0], add_.args[1]), (add_.args[1], add_.args[0])):
        if not is_op(y, AT.reshape.default, AT.view.default):
            continue
        m = y.args[0]
        if is_op(m, AT.mm.default) and len(m.users) == 1 and len(y.users) == 1 and weight_of(m.args[1]) is not None:
            return x, m
    return None


def count_forms(graph):
    """How many places of each form the graph has. The 2.13 forms are counted, not rewritten."""
    n = {'rope_2_13_form': 0, 'rope_2_16_form': 0, 'residual_2_13_form': 0, 'residual_2_16_form': 0}
    for x in graph.nodes:
        # 2.13: cos/sin taken from a 2-D cos_sin_cache input with index_select(positions)
        if is_op(x, AT.index_select.default) and isinstance(x.args[0], torch.fx.Node) and x.args[0].op == 'placeholder':
            v = val(x.args[0])
            if v is not None and v.dim() == 2:
                n['rope_2_13_form'] += 1
        # 2.13: residual + fp32(mm)
        if is_op(x, AT.add.Tensor):
            for y in x.args[:2]:
                if is_op(y, torch.ops.prims.convert_element_type.default) and is_op(strip_view(y.args[0]), AT.mm.default):
                    n['residual_2_13_form'] += 1
                    break
            r = residual_mm(x)
            vx = val(x)
            if r is not None and vx is not None and vx.dtype == torch.bfloat16:
                n['residual_2_16_form'] += 1
    if find_rope_216(graph) is not None:
        n['rope_2_16_form'] = 2
    return n


# ---------------------------------------------------------------- passes
def rope_qk_pass(graph, log):
    f = find_rope_216(graph)
    if f is None:
        log['rope_qk'] = 0
        return
    mm, cos_, sin_, outs, (hq, hkv, D) = f
    register_ops()
    order = {x: i for i, x in enumerate(graph.nodes)}
    first = min((o for o, _, _ in outs), key=lambda o: order[o])
    with graph.inserting_before(first):
        rq = with_meta(graph.call_function(torch.ops.tug.rope_qk.default, (mm, cos_, sin_, hq, hkv, NUM_WARPS)))
    res = {}
    for j, nm in enumerate('qk'):
        with graph.inserting_after(rq):
            res[nm] = graph.call_function(operator.getitem, (rq, j))
        res[nm].meta['val'] = rq.meta['val'][j]
    for fin, which, H in outs:
        with graph.inserting_after(res[which]):
            v = with_meta(graph.call_function(AT.reshape.default, (res[which], [-1, H, D])))
        fin.replace_all_uses_with(v)
    graph.eliminate_dead_code()
    graph.lint()
    log['rope_qk'] = len(outs)


def residual_addmm_pass(graph, log, down=True):
    n_o, n_d, sums = 0, 0, {}
    for a in list(graph.nodes):
        if not is_op(a, AT.add.Tensor):
            continue
        hit = residual_mm(a)
        if hit is None:
            continue
        P, m = hit
        pv, av = val(P), val(a)
        # the residual must be a graph input (attention output projection of a layer)
        if not (isinstance(P, torch.fx.Node) and P.op == 'placeholder') or pv is None or av is None \
                or pv.dtype != torch.bfloat16 or av.dtype != torch.bfloat16 or pv.dim() != 3 or tuple(pv.shape) != tuple(av.shape):
            continue
        Hd = int(pv.shape[-1])
        with graph.inserting_before(m):
            p2 = with_meta(graph.call_function(AT.reshape.default, (P, [-1, Hd])))
        with graph.inserting_after(p2):
            S = with_meta(graph.call_function(AT.addmm.default, (p2, m.args[0], m.args[1])))
        with graph.inserting_after(S):
            R = with_meta(graph.call_function(AT.reshape.default, (S, [1, -1, Hd])))
        a.replace_all_uses_with(R)
        sums[R] = S
        n_o += 1
    if down and sums:
        for a in list(graph.nodes):
            if not is_op(a, AT.add.Tensor):
                continue
            hit = residual_mm(a)
            if hit is None or hit[0] not in sums:
                continue
            Rb, m = hit
            av = val(a)
            if av is None or av.dtype != torch.bfloat16:
                continue
            Hd = int(av.shape[-1])
            with graph.inserting_before(a):
                h = with_meta(graph.call_function(AT.addmm.default, (sums[Rb], m.args[0], m.args[1])))
            with graph.inserting_after(h):
                hr = with_meta(graph.call_function(AT.reshape.default, (h, [1, -1, Hd])))
            a.replace_all_uses_with(hr)
            n_d += 1
    graph.eliminate_dead_code()
    graph.lint()
    log['residual_o_proj'] = n_o
    log['residual_down'] = n_d
