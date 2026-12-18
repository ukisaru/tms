# -*- coding: utf-8 -*-
"""Two factors that act on Inductor's generated wrapper code (PythonWrapperCodegen.generate):

  mlp_rows_chunk_skinny = 2048
      Inside call(), the region  G = <custom op>(X, W_gate_up, ...) -> [G2 = G] -> pool / A = alloc_from_pool(...)
      -> K.run(G2, A, xnumel) -> D = <custom op>(A, W_down, ...) -> [D2 = D]  is rewritten so that, when the
      token count s72 > C, D2 is allocated as (s72, N) and the MLP runs C rows at a time (G and A are (C, .)).
      s72 <= C (including every CUDA-graph captured size) keeps the original lines.
      The matcher is written for the torch 2.13 generated code (row symbol 's72'). On torch 2.16 the row symbol is
      different, the matcher reports "no s72 in call()" and leaves the code unchanged. That is exactly what the
      measured torch 2.16 configuration did (the rewrite for the 2.16 form was deliberately NOT applied).

  autotune_at_compile_time_off
      triton.autotune_at_compile_time is forced to False while the wrapper is generated, so kernels are
      autotuned at run time with real arguments instead of with example inputs allocated during compilation.

The regular expressions and rewrite logic are copied unchanged from the measuring rig; only messages were
translated to English.
"""
import contextlib
import dataclasses
import re


def _replace_value(res, new_text):
    try:
        return dataclasses.replace(res, value=new_text)
    except Exception:      # noqa: BLE001
        from torch._inductor.utils import ValueWithLineMap
        return ValueWithLineMap(new_text, res.line_map)


# ---------------------------------------------------------------- MLP row chunking (custom-op GEMM form)
_OP = r'torch\.ops\.\w+\.\w+\.default'
_MM_RE = re.compile(r'^(?P<i>[ \t]*)(?P<out>buf\d+) = (?P<op>%s)\((?P<x>\w+), (?P<w>arg\d+_1), (?P<rest>[^()]*)\)[ \t]*$' % _OP)
_ALIAS_RE = re.compile(r'^[ \t]*(?P<a>buf\d+) = (?P<b>buf\d+)[ \t]*$')
_POOL_RE = re.compile(r'^[ \t]*(?P<p>pool\d+) = empty_strided_cuda\(.*torch\.uint8\)[ \t]*$')
_AFP_RE = re.compile(r'^[ \t]*(?P<a>buf\d+) = alloc_from_pool\((?P<p>pool\d+), 0, torch\.bfloat16, \(s72, (?P<I>\d+)\), \((?P=I), 1\)\)[ \t]*$')
_RUN_RE = re.compile(r'^[ \t]*(?P<k>triton_\w+)\.run\((?P<g>buf\d+), (?P<a>buf\d+), (?P<xn>\w+), stream=raw_stream0\)[ \t]*$')
_XN_RE = re.compile(r'^[ \t]*(?P<n>\w+_xnumel) = (?P<I>\d+)\*s72[ \t]*$')
_ASZ_RE = re.compile(r'^[ \t]*assert_size_stride\((?P<b>\w+), \(s72, (?P<N>\d+)\), \((?P=N), 1\)')


def rewrite(src, C, lg):
    """Returns the new source. Appends to lg['rewritten'] / lg['clamped']."""
    a = src.find('    def call(self, args):')
    if a < 0:
        a = src.find('def call(args):')
    if a < 0 or not re.search(r'^[ \t]*s72 = ', src[a:], re.M):
        lg['clamped'].append('no s72 in call()')
        return src
    lines = src[a:].split('\n')
    out, i, n = [], 0, 0
    while i < len(lines):
        m = _MM_RE.match(lines[i])
        if not m:
            out.append(lines[i]); i += 1
            continue
        r = _one(lines, i, m, C)
        if isinstance(r, str):
            if r:
                lg['clamped'].append(r)
            out.append(lines[i]); i += 1
            continue
        new, j, pf = r
        if pf is not None:
            k = len(out) - (i - pf[0])      # lines before the region are already in out
            out[k] = pf[1]
        out.extend(new); i = j + 1; n += 1
    lg['rewritten'].append(n)
    return src[:a] + '\n'.join(out)


def _one(lines, i, m, C):
    ind, G, op, X, Wgu, rest = m.group('i'), m.group('out'), m.group('op'), m.group('x'), m.group('w'), m.group('rest')
    end = min(len(lines), i + 45)
    names_g = {G}
    jr = ja = jp = jxn = jd = None
    for j in range(i + 1, end):
        l2 = lines[j]
        am = _ALIAS_RE.match(l2)
        if am and am.group('b') in names_g and jr is None:
            names_g.add(am.group('a'))
        rm = _RUN_RE.match(l2)
        if rm and rm.group('g') in names_g:
            jr, rmm = j, rm
            break
    if jr is None:
        return ''      # not the gate_up GEMM (out of scope)
    A, K, XN = rmm.group('a'), rmm.group('k'), rmm.group('xn')
    for j in range(i + 1, jr):
        pm = _POOL_RE.match(lines[j])
        if pm:
            jp, P = j, pm.group('p')
        fm = _AFP_RE.match(lines[j])
        if fm and fm.group('a') == A:
            ja, I, P2 = j, int(fm.group('I')), fm.group('p')
        xm = _XN_RE.match(lines[j])
        if xm and xm.group('n') == XN:
            jxn = j
    if ja is None or jxn is None:
        return 'cannot read allocation / xnumel of A=%s (%s)' % (A, K)
    md = None
    for j in range(jr + 1, end):
        mm2 = _MM_RE.match(lines[j])
        if mm2:
            if mm2.group('x') != A:
                return 'next GEMM after A=%s does not read A' % A
            jd, md = j, mm2
            break
    if jd is None:
        return 'no down GEMM'
    D, Wd = md.group('out'), md.group('w')
    names_d, jend, N = {D}, jd, None
    for j in range(jd + 1, end):
        l2 = lines[j]
        am = _ALIAS_RE.match(l2)
        if am and am.group('b') in names_d:
            names_d.add(am.group('a')); jend = j; continue
        sm = _ASZ_RE.match(l2)
        if sm and sm.group('b') in names_d:
            N = int(sm.group('N')); jend = j; continue
        if l2.strip().startswith('assert_alignment(') and any(x in l2 for x in names_d):
            jend = j; continue
        if l2.strip() == 'del %s' % D:
            jend = j; continue
        if re.match(r'^del arg\d+_1$', l2.strip()):
            jend = j; continue
        dm = re.match(r'^del ([\w, ]+)$', l2.strip())
        if dm and not (set(x.strip() for x in dm.group(1).split(',')) & names_d):
            jend = j; continue
        break
    D2 = sorted(names_d - {D})[-1] if len(names_d) > 1 else D
    if N is None:
        return 'cannot read width of D'
    blk = lines[i:jend + 1]
    gone_g = names_g - {X}
    later_pool = []      # (off, size, stride) taken from the same pool after the region
    for j, l2 in enumerate(lines):
        if i <= j <= jend:
            continue
        if any(re.search(r'\b%s\b' % x, l2) for x in gone_g):
            return '%s used outside the region: %s' % (sorted(gone_g), l2.strip()[:60])
        if re.search(r'\b%s\b' % A, l2) and not re.match(r'^[ \t]*del [\w, ]+$', l2):
            return 'A=%s used outside the region: %s' % (A, l2.strip()[:60])
        if j > jend:
            pm2 = re.match(r'^[ \t]*\w+ = alloc_from_pool\(%s, (?P<off>\d+), torch\.(?P<dt>\w+), \((?P<sz>[^()]*)\), \((?P<st>[^()]*)\)\)' % P2, l2)
            if pm2:
                later_pool.append(pm2)
    # Lines inside the region: weight checks/copies go before, weight dels after; only known line kinds are dropped
    pre, post = [], []
    for l2 in blk:
        s = l2.strip()
        if re.match(r'^assert_size_stride\(arg\d+_1, ', s) or re.match(r'^(arg\d+_1) = copy_if_misaligned\(\1\)$', s):
            pre.append(s)
        elif re.match(r'^del [\w, ]+$', s):
            nm = set(x.strip() for x in s[4:].split(','))
            if not (nm & (names_g | names_d)):
                post.append(s)
            elif nm & (names_g | names_d) and nm - (names_g | names_d):
                return 'del inside the region mixes G/D with others: %s' % s[:60]
    used_x_after = any(re.search(r'\bdel %s\b' % X, l2) for l2 in blk)
    if used_x_after:
        return 'X=%s is deleted inside the region' % X
    i4, i8 = ind + '    ', ind + '        '
    # A lives in a bf16 pool ((s72, W), (W, 1)) allocated before the region: for s72 > C allocate the pool with the
    # width of the other users only (rewrite that line)
    pool_fix = None
    if jp is None:
        for j in range(i - 1, -1, -1):
            pm3 = re.match(r'^(?P<i>[ \t]*)%s = empty_strided_cuda\(\(s72, (?P<W>\d+)\), \((?P=W), 1\), torch\.bfloat16\)[ \t]*$' % P2, lines[j])
            if pm3:
                ws = []
                for l3 in lines:
                    um = re.match(r'^[ \t]*(?P<b>\w+) = alloc_from_pool\(%s, 0, torch\.bfloat16, \(s72, (?P<w>\d+)\), \((?P=w), 1\)\)' % P2, l3)
                    if um and um.group('b') != A:
                        ws.append(int(um.group('w')))
                    elif re.search(r'alloc_from_pool\(%s,' % P2, l3) and not (um and um.group('b') == A):
                        ws = None
                        break
                if ws:
                    w = max(ws)
                    pool_fix = (j, '%s%s = empty_strided_cuda((s72, %d), (%d, 1), torch.bfloat16) if s72 > %d else empty_strided_cuda((s72, %s), (%s, 1), torch.bfloat16)'
                                % (pm3.group('i'), P2, w, w, C, pm3.group('W'), pm3.group('W')))
                break
    new = ['%sif s72 > %d:' % (ind, C)]
    new += [i4 + s for s in pre]
    new.append('%s%s = empty_strided_cuda((s72, %d), (%d, 1), torch.bfloat16)' % (i4, D2, N, N))
    new.append('%sraw_stream0 = get_raw_stream(0)' % i4)
    new.append('%sfor a8_i0 in range(0, s72, %d):' % (i4, C))
    new.append('%sa8_mc = min(%d, s72 - a8_i0)' % (i8, C))
    new.append('%sa3g = %s(%s[a8_i0:a8_i0 + a8_mc], %s, %s)' % (i8, op, X, Wgu, rest))
    new.append('%sa3a = empty_strided_cuda((a8_mc, %d), (%d, 1), torch.bfloat16)' % (i8, I, I))
    new.append('%s%s.run(a3g, a3a, %d*a8_mc, stream=raw_stream0)' % (i8, K, I))
    new.append('%sdel a3g' % i8)
    new.append('%s%s[a8_i0:a8_i0 + a8_mc].copy_(%s(a3a, %s, %s))' % (i8, D2, md.group('op'), Wd, md.group('rest')))
    new.append('%sdel a3a' % i8)
    if jp is not None and P2 == P:
        # The pool reused later is allocated after the loop with only the size its later users need (A is not
        # allocated; None is assigned for the later del)
        isz = {'bfloat16': 2, 'float16': 2, 'float32': 4, 'int32': 4, 'int64': 8, 'uint8': 1}
        need = []
        for pm2 in later_pool:
            sz = [x.strip() for x in pm2.group('sz').split(',') if x.strip()]
            st = [x.strip() for x in pm2.group('st').split(',') if x.strip()]
            if pm2.group('dt') not in isz or len(sz) != len(st):
                return 'cannot read later pool use: %s' % pm2.group(0)[:60]
            need.append('%s + %d*(1 + %s)' % (pm2.group('off'), isz[pm2.group('dt')], ' + '.join('((%s) - 1)*(%s)' % (a_, b_) for a_, b_ in zip(sz, st))))
        if need:
            new.append('%s%s = empty_strided_cuda((max(%s), ), (1, ), torch.uint8)' % (i4, P, ', '.join(need) + (', 1' if len(need) == 1 else '')))
        else:
            new.append(i4 + lines[jp].strip())
    new.append('%s%s = None' % (i4, A))
    new += [i4 + s for s in post]
    new.append('%selse:' % ind)
    new += [('    ' + l2) if l2.strip() else l2 for l2 in blk]
    return new, jend, pool_fix


# ---- extern_kernels.mm(..., out=) form (gate_up and activation taken from a uint8 pool under memory_planning)
_EMM_RE = re.compile(r'^(?P<i>[ \t]*)extern_kernels\.mm\((?P<x>\w+), (?P<w>reinterpret_tensor\((?P<wa>arg\d+_1), \((?P<k>\d+), (?P<n>\d+)\), \(1, (?P=k)\), 0\)), out=(?P<o>\w+)\)[ \t]*$')
_UPOOL_RE = re.compile(r'^(?P<i>[ \t]*)(?P<p>pool\d+) = empty_strided_cuda\(\((?P<b>\d+)\*s72, \), \(1, \), torch\.uint8\)[ \t]*$')
_AFPX_RE = re.compile(r'^[ \t]*(?P<a>buf\d+) = alloc_from_pool\((?P<p>pool\d+), (?P<off>0|\d+\*s72), torch\.bfloat16, \(s72, (?P<w>\d+)\), \((?P=w), 1\)\)[ \t]*$')
_ANY_AFP = re.compile(r'alloc_from_pool\((pool\d+),')


def _used(lines, name, lo, hi, skip_del=True):
    pat = re.compile(r'\b%s\b' % re.escape(name))
    for l in lines[lo:hi]:
        if skip_del and re.match(r'^[ \t]*del [\w, ]+$', l):
            continue
        if pat.search(l):
            return True
    return False


def rewrite_ext(src, C, lg):
    a = src.find('    def call(self, args):')
    if a < 0:
        a = src.find('def call(args):')
    if a < 0 or not re.search(r'^[ \t]*s72 = ', src[a:], re.M):
        return src
    lines = src[a:].split('\n')
    n = 0
    i = 0
    while i < len(lines):
        m1 = _EMM_RE.match(lines[i])
        r = _ext_one(lines, i, m1, C) if m1 else None
        if isinstance(r, str):
            lg.setdefault('ext_clamped', []).append(r)
            r = None
        if r is None:
            i += 1
            continue
        lines, i = r
        n += 1
    lg.setdefault('ext_rewritten', []).append(n)
    return src[:a] + '\n'.join(lines)


def _ext_one(lines, i, m1, C):
    """From the gate_up mm (line i) to the down mm, run C rows at a time when s72 > C. Returns (new lines, next
    index) / a reason string / None (different shape)."""
    ind, X, W1, wa1, GU, G = m1.group('i'), m1.group('x'), m1.group('w'), m1.group('wa'), int(m1.group('n')), m1.group('o')
    # G is taken from the head of a uint8 pool right before (comments may be in between)
    j = i - 1
    while j >= 0 and lines[j].strip().startswith('#'):
        j -= 1
    mg = _AFPX_RE.match(lines[j]) if j >= 0 else None
    if not mg or mg.group('a') != G or mg.group('off') != '0' or int(mg.group('w')) != GU:
        return None
    P = mg.group('p'); jg = j
    jp = None
    for k in range(jg - 1, -1, -1):
        mp = _UPOOL_RE.match(lines[k])
        if mp and mp.group('p') == P:
            jp = k; break
    if jp is None:
        return None
    # then: del wa1 / A = alloc_from_pool(P, ..., (s72, I)) / xnumel / K.run(G, A, xn)
    k = i + 1; dels = []
    run = None; A = None; I = None
    while k < len(lines) and k < i + 12:
        s = lines[k].strip()
        ma = _AFPX_RE.match(lines[k])
        mr = re.match(r'^(?P<k>triton_\w+)\.run\((?P<g>\w+), (?P<a>\w+), (?P<xn>\w+), stream=raw_stream0\)$', s)
        if s == 'del %s' % wa1:
            dels.append(s)
        elif ma and ma.group('p') == P and A is None:
            A = ma.group('a'); I = int(ma.group('w'))
        elif re.match(r'^\w+_xnumel = \d+\*s72$', s) or s.startswith('#') or s == 'raw_stream0 = get_raw_stream(0)':
            pass
        elif mr and mr.group('g') == G and mr.group('a') == A:
            run = (k, mr.group('k')); break
        else:
            return None
        k += 1
    if run is None or I is None or GU != 2 * I:
        return None
    kr, KN = run
    # down mm: extern_kernels.mm(A, reinterpret_tensor(w2, (I, N), (1, I), 0), out=D)
    pre = []
    k = kr + 1; m2 = None
    while k < len(lines) and k < kr + 14:
        s = lines[k].strip()
        mm = _EMM_RE.match(lines[k])
        if mm and mm.group('x') == A:
            m2 = mm; break
        if re.search(r'\b(%s|%s)\b' % (G, A), s):
            return 'G/A used inside the region: %s' % s[:60]
        if not s.startswith('#'):
            pre.append(s)
        k += 1
    if m2 is None or int(m2.group('k')) != I:
        return None
    km2 = k; W2, wa2, N, D = m2.group('w'), m2.group('wa'), int(m2.group('n')), m2.group('o')
    kend = km2
    if kend + 1 < len(lines) and lines[kend + 1].strip() == 'del %s' % wa2:
        kend += 1; dels.append('del %s' % wa2)
    # G and A are not used later except in del. Other users of P are bf16 from the head
    if _used(lines, G, kend + 1, len(lines)) or _used(lines, A, kend + 1, len(lines)):
        return 'G/A used later'
    # Users of P other than G and A (before, inside and after). For s72 > C they are packed from the head
    others = []          # (line, name, original offset expression, width)
    for k2, l in enumerate(lines):
        if re.search(r'alloc_from_pool\(%s,' % P, l):
            mu = _AFPX_RE.match(l)
            if not mu:
                return 'cannot read pool use: %s' % l.strip()[:60]
            if mu.group('a') in (G, A):
                continue
            others.append((k2, mu.group('a'), mu.group('off'), int(mu.group('w'))))
    newoff = {}; need = 0
    for k2, nm, off, w in others:
        if nm not in newoff:
            newoff[nm] = need; need += 2 * w
    need = max(need, 2)

    def _reoff(l, nm, cond):
        no = '0' if newoff[nm] == 0 else '%d*s72' % (newoff[nm] // 1)
        m3 = re.match(r'^(?P<h>[ \t]*\w+ = alloc_from_pool\(%s, )(?P<off>[^,]+)(?P<t>, .*)$' % P, l)
        if cond:
            return '%s(%s if s72 > %d else %s)%s' % (m3.group('h'), no, C, m3.group('off'), m3.group('t'))
        return '%s%s%s' % (m3.group('h'), no, m3.group('t'))
    mp = _UPOOL_RE.match(lines[jp])
    newpool = '%s%s = empty_strided_cuda((%d*s72, ), (1, ), torch.uint8) if s72 > %d else empty_strided_cuda((%s*s72, ), (1, ), torch.uint8)' % (
        mp.group('i'), P, need, C, mp.group('b'))
    i2 = ind + '    '; i3 = i2 + '    '
    new = ['%sif s72 > %d:' % (ind, C)]
    pre2 = []
    for s_ in pre:
        mu = _AFPX_RE.match(s_)
        pre2.append(_reoff(s_, mu.group('a'), False).strip() if (mu and mu.group('p') == P) else s_)
    new += [i2 + s_ for s_ in pre2]
    new += [i2 + 'raw_stream0 = get_raw_stream(0)',
            i2 + 'for a8_i0 in range(0, s72, %d):' % C,
            i3 + 'a8_mc = min(%d, s72 - a8_i0)' % C,
            i3 + 'a3g = empty_strided_cuda((a8_mc, %d), (%d, 1), torch.bfloat16)' % (GU, GU),
            i3 + 'extern_kernels.mm(%s[a8_i0:a8_i0 + a8_mc], %s, out=a3g)' % (X, W1),
            i3 + 'a3a = empty_strided_cuda((a8_mc, %d), (%d, 1), torch.bfloat16)' % (I, I),
            i3 + '%s.run(a3g, a3a, %d*a8_mc, stream=raw_stream0)' % (KN, I),
            i3 + 'del a3g',
            i3 + 'extern_kernels.mm(a3a, %s, out=%s[a8_i0:a8_i0 + a8_mc])' % (W2, D),
            i3 + 'del a3a',
            i2 + '%s = None' % G, i2 + '%s = None' % A]
    new += [i2 + s for s in dels]
    new += ['%selse:' % ind] + ['    ' + l if l.strip() else l for l in lines[jg:kend + 1]]
    outside = {k2: nm for k2, nm, off, w in others if k2 < jg or k2 > kend}
    fix = lambda k2, l: _reoff(l, outside[k2], True) if k2 in outside else l      # noqa: E731
    out = ([fix(k2, l) for k2, l in enumerate(lines[:jp])] + [newpool] + [fix(k2, l) for k2, l in enumerate(lines[jp + 1:jg], jp + 1)]
           + new + [fix(k2, l) for k2, l in enumerate(lines[kend + 1:], kend + 1)])
    return out, jp + 1 + (jg - jp - 1) + len(new)


# ---------------------------------------------------------------- the two generate() wrappers
@contextlib.contextmanager
def mlp_rows_chunk(C, lg):
    from torch._inductor.codegen import wrapper as _wr
    d = lg.setdefault('mlp_rows_chunk_skinny', {'rewritten': [], 'clamped': []})
    o_gen = _wr.PythonWrapperCodegen.generate

    def gen(self, is_inference):
        out = o_gen(self, is_inference)
        try:
            res, decls = out
            new = rewrite_ext(rewrite(res.value, int(C), d), int(C), d)
            if new != res.value:
                return (_replace_value(res, new), decls)
        except Exception as e:      # noqa: BLE001
            lg['errors'].append('mlp_rows_chunk %s: %s' % (type(e).__name__, str(e)[:80]))
        return out
    _wr.PythonWrapperCodegen.generate = gen
    try:
        yield
    finally:
        _wr.PythonWrapperCodegen.generate = o_gen


@contextlib.contextmanager
def autotune_at_compile_time_off(lg):
    # standalone_compile re-enables autotune_at_compile_time inside its own context, so the flag is forced off
    # only while generate() writes the wrapper
    from torch._inductor import config as _IC
    from torch._inductor.codegen import wrapper as _wr
    o_gen = _wr.PythonWrapperCodegen.generate
    seen = lg.setdefault('autotune_at_compile_time_was', [])

    def gen(self, is_inference):
        seen.append(getattr(_IC.triton, 'autotune_at_compile_time', None))
        with _IC.patch({'triton.autotune_at_compile_time': False}):
            return o_gen(self, is_inference)
    _wr.PythonWrapperCodegen.generate = gen
    try:
        yield
    finally:
        _wr.PythonWrapperCodegen.generate = o_gen
