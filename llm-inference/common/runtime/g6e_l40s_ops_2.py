# Runtime library of the custom operators (torch.ops.g6e.*) that the generated sources call.
# Loaded by ../loader/gen_sources_load.py when GEN_OPS names this file.
import os
import sys
import torch
import ctypes as _ctypes
import json
import types as _types

_GRID1 = {'gemv_block_n': [16, 32, 64, 128, 256], 'gemv_block_k': [64, 128, 256, 512], 'gemv_split_k': [1, 2, 4, 8, 16], 'gemv_num_warps': [1, 2, 4, 8], 'gemv_num_stages': [1, 2, 3, 4, 5], 'gemv_weight_evict': ['none', 'evict_first'], 'gemv_splitk_reduce': ['workspace', 'atomic_fp32']}
_NEW = {}

def _bump(k, n=1):
    _NEW[k] = _NEW.get(k, 0) + n
try:
    import triton as _triton
    import triton.language as _tl
except Exception:
    _triton = None
    _tl = None
_SH = sys.modules.get('_g6e_shared')
if _SH is None:
    _SH = _types.ModuleType('_g6e_shared')
    sys.modules['_g6e_shared'] = _SH
for _a, _d in (('gemv_tuned', {}), ('gemv_fail', set()), ('l2', {'cudart': None, 'err': None, 'limit_mb': None}), ('rt', {})):
    if not hasattr(_SH, _a):
        setattr(_SH, _a, _d)

def _rt_bump(k, n=1):
    _SH.rt[k] = _SH.rt.get(k, 0) + n

def _has_op(name):
    try:
        getattr(torch.ops.g6e, name)
        return True
    except (AttributeError, RuntimeError):
        return False

class _APW(_ctypes.Structure):
    _fields_ = [('base_ptr', _ctypes.c_void_p), ('num_bytes', _ctypes.c_size_t), ('hitRatio', _ctypes.c_float), ('hitProp', _ctypes.c_int), ('missProp', _ctypes.c_int)]

class _SAV(_ctypes.Union):
    _fields_ = [('accessPolicyWindow', _APW), ('_pad', _ctypes.c_char * 64)]

def _cudart():
    st = _SH.l2
    if st['cudart'] is not None or st['err'] is not None:
        return st['cudart']
    import glob
    names = ['libcudart.so'] if os.name != 'nt' else []
    tdir = os.path.dirname(torch.__file__)
    for pat in ('lib/libcudart.so*', 'lib/cudart64_*.dll', '../nvidia/cuda_runtime/lib/libcudart.so*', '../nvidia/cuda_runtime/bin/cudart64_*.dll'):
        names += sorted(glob.glob(os.path.join(tdir, pat)))
    for nm in names:
        try:
            lib = _ctypes.CDLL(nm)
            lib.cudaDeviceSetLimit.argtypes = [_ctypes.c_int, _ctypes.c_size_t]
            lib.cudaStreamSetAttribute.argtypes = [_ctypes.c_void_p, _ctypes.c_int, _ctypes.POINTER(_SAV)]
            st['cudart'] = lib
            return lib
        except Exception:
            continue
    st['err'] = 'cannot open cudart'
    return None

def _mm_l2_impl(a, b, hit, persist_mb, max_m):
    if a.shape[0] > max_m or not a.is_cuda:
        return torch.mm(a, b)
    cr = _cudart()
    if cr is None:
        _rt_bump('mm_l2_no_cudart')
        return torch.mm(a, b)
    try:
        if _SH.l2['limit_mb'] != int(persist_mb):
            cr.cudaDeviceSetLimit(6, int(persist_mb) << 20)
            _SH.l2['limit_mb'] = int(persist_mb)
        sv = _SAV()
        sv.accessPolicyWindow.base_ptr = a.data_ptr()
        sv.accessPolicyWindow.num_bytes = min(a.numel() * a.element_size(), int(persist_mb) << 20)
        sv.accessPolicyWindow.hitRatio = float(hit)
        sv.accessPolicyWindow.hitProp = 2
        sv.accessPolicyWindow.missProp = 1
        stream = _ctypes.c_void_p(torch.cuda.current_stream(a.device).cuda_stream)
        rc = cr.cudaStreamSetAttribute(stream, 1, _ctypes.byref(sv))
        out = torch.mm(a, b)
        sv.accessPolicyWindow.num_bytes = 0
        cr.cudaStreamSetAttribute(stream, 1, _ctypes.byref(sv))
        _rt_bump('mm_l2_window' if rc == 0 else 'mm_l2_window_rc%d' % rc)
        return out
    except Exception:
        _rt_bump('mm_l2_error')
        return torch.mm(a, b)

def _ensure_mm_l2():
    if _has_op('mm_l2'):
        return

    @torch.library.custom_op('g6e::mm_l2', mutates_args=())
    def _op(a: torch.Tensor, b: torch.Tensor, hit: float, persist_mb: int, max_m: int) -> torch.Tensor:
        return _mm_l2_impl(a, b, hit, persist_mb, max_m)

    @_op.register_fake
    def _fake(a, b, hit, persist_mb, max_m):
        return a.new_empty((a.shape[0], b.shape[1]))
if _triton is not None:

    @_triton.jit
    def _g6e_rope_kernel(qkv_ptr, pos_ptr, cache_ptr, qo_ptr, ko_ptr, s_qkv, s_cache, s_qo, s_ko, HQ: _tl.constexpr, HK: _tl.constexpr, D: _tl.constexpr, RH: _tl.constexpr, HP2: _tl.constexpr, RHP2: _tl.constexpr, PASS: _tl.constexpr, PP2: _tl.constexpr):
        t = _tl.program_id(0).to(_tl.int64)
        pos = _tl.load(pos_ptr + t).to(_tl.int64)
        j = _tl.arange(0, RHP2)
        jm = j < RH
        odt = qo_ptr.dtype.element_ty
        c = _tl.load(cache_ptr + pos * s_cache + j, mask=jm, other=0.0).to(odt).to(_tl.float32)
        s = _tl.load(cache_ptr + pos * s_cache + RH + j, mask=jm, other=0.0).to(odt).to(_tl.float32)
        h = _tl.arange(0, HP2)
        m2 = (h < HQ)[:, None] & jm[None, :]
        src = qkv_ptr + t * s_qkv + h[:, None] * D + j[None, :]
        x1 = _tl.load(src, mask=m2, other=0.0).to(_tl.float32)
        x2 = _tl.load(src + RH, mask=m2, other=0.0).to(_tl.float32)
        dst = qo_ptr + t * s_qo + h[:, None] * D + j[None, :]
        _tl.store(dst, (x1 * c[None, :] - x2 * s[None, :]).to(odt), mask=m2)
        _tl.store(dst + RH, (x2 * c[None, :] + x1 * s[None, :]).to(odt), mask=m2)
        if PASS > 0:
            p = _tl.arange(0, PP2)
            mp = (h < HQ)[:, None] & (p < PASS)[None, :]
            v = _tl.load(qkv_ptr + t * s_qkv + h[:, None] * D + 2 * RH + p[None, :], mask=mp, other=0.0)
            _tl.store(qo_ptr + t * s_qo + h[:, None] * D + 2 * RH + p[None, :], v, mask=mp)
        m2k = (h < HK)[:, None] & jm[None, :]
        srck = qkv_ptr + t * s_qkv + HQ * D + h[:, None] * D + j[None, :]
        y1 = _tl.load(srck, mask=m2k, other=0.0).to(_tl.float32)
        y2 = _tl.load(srck + RH, mask=m2k, other=0.0).to(_tl.float32)
        dstk = ko_ptr + t * s_ko + h[:, None] * D + j[None, :]
        _tl.store(dstk, (y1 * c[None, :] - y2 * s[None, :]).to(odt), mask=m2k)
        _tl.store(dstk + RH, (y2 * c[None, :] + y1 * s[None, :]).to(odt), mask=m2k)
        if PASS > 0:
            p = _tl.arange(0, PP2)
            mpk = (h < HK)[:, None] & (p < PASS)[None, :]
            v = _tl.load(qkv_ptr + t * s_qkv + HQ * D + h[:, None] * D + 2 * RH + p[None, :], mask=mpk, other=0.0)
            _tl.store(ko_ptr + t * s_ko + h[:, None] * D + 2 * RH + p[None, :], v, mask=mpk)

    @_triton.jit
    def _g6e_gemv_kernel(a_ptr, b_ptr, c_ptr, ws_ptr, M, N, K, KC, sam, sak, sbk, sbn, scm, scn, BN: _tl.constexpr, BK: _tl.constexpr, SPLIT_K: _tl.constexpr, STAGES: _tl.constexpr, WEVICT: _tl.constexpr, ATOMIC: _tl.constexpr, HAS_C: _tl.constexpr=False):
        pid_n = _tl.program_id(0)
        pid_k = _tl.program_id(1)
        pid_m = _tl.program_id(2)
        rm = pid_m * 16 + _tl.arange(0, 16)
        rn = pid_n * BN + _tl.arange(0, BN)
        k0 = pid_k * KC
        k1 = _tl.minimum(k0 + KC, K)
        acc = _tl.zeros((16, BN), dtype=_tl.float32)
        for kk in _tl.range(k0, k1, BK, num_stages=STAGES):
            rk = kk + _tl.arange(0, BK)
            km = rk < k1
            a = _tl.load(a_ptr + rm[:, None] * sam + rk[None, :] * sak, mask=(rm[:, None] < M) & km[None, :], other=0.0, eviction_policy='evict_last')
            if WEVICT:
                b = _tl.load(b_ptr + rk[:, None] * sbk + rn[None, :] * sbn, mask=km[:, None] & (rn[None, :] < N), other=0.0, eviction_policy='evict_first')
            else:
                b = _tl.load(b_ptr + rk[:, None] * sbk + rn[None, :] * sbn, mask=km[:, None] & (rn[None, :] < N), other=0.0)
            acc += _tl.dot(a, b)
        cm = (rm[:, None] < M) & (rn[None, :] < N)
        if SPLIT_K == 1:
            if HAS_C:
                acc += _tl.load(c_ptr + rm[:, None] * scm + rn[None, :] * scn, mask=cm, other=0.0).to(_tl.float32)
            _tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(c_ptr.dtype.element_ty), mask=cm)
        elif ATOMIC:
            _tl.atomic_add(ws_ptr + rm[:, None] * N + rn[None, :], acc, mask=cm)
        else:
            _tl.store(ws_ptr + pid_k * M * N + rm[:, None] * N + rn[None, :], acc, mask=cm)

    @_triton.jit
    def _g6e_splitk_reduce(ws_ptr, c_ptr, M, N, scm, scn, SPLIT_K: _tl.constexpr, ATOMIC: _tl.constexpr, BLOCK: _tl.constexpr, HAS_C: _tl.constexpr=False):
        idx = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        mask = idx < M * N
        mi = idx // N
        ni = idx % N
        if ATOMIC:
            s = _tl.load(ws_ptr + idx, mask=mask, other=0.0)
        else:
            s = _tl.zeros([BLOCK], dtype=_tl.float32)
            for i in _tl.static_range(SPLIT_K):
                s += _tl.load(ws_ptr + i * M * N + idx, mask=mask, other=0.0)
        if HAS_C:
            s += _tl.load(c_ptr + mi * scm + ni * scn, mask=mask, other=0.0).to(_tl.float32)
        _tl.store(c_ptr + mi * scm + ni * scn, s.to(c_ptr.dtype.element_ty), mask=mask)

def _p2(x):
    n = 1
    while n < x:
        n *= 2
    return n

def _rope_ref(x2d, pos, cache, H, D, R, dtype):
    T = x2d.shape[0]
    x = x2d.reshape(T, H, D).float()
    cs = cache[pos.reshape(-1).long()]
    c = cs[:, :R // 2].to(dtype).float()[:, None, :]
    s = cs[:, R // 2:R].to(dtype).float()[:, None, :]
    x1, x2 = (x[..., :R // 2], x[..., R // 2:R])
    o = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., R:]], -1)
    return o.reshape(T, H * D).to(dtype)

def _rope_bcast_impl(qkv, positions, cache, hq, hk, d, rot):
    M = qkv.shape[0]
    qo = qkv.new_empty((M, hq * d))
    ko = qkv.new_empty((M, hk * d))
    if M == 0:
        return (qo, ko)
    pos = positions.reshape(-1)
    if _triton is None or not qkv.is_cuda or pos.numel() != M or (qkv.stride(1) != 1) or (cache.stride(1) != 1) or rot % 2 or (rot > d):
        qo.copy_(_rope_ref(qkv[:, :hq * d], pos, cache, hq, d, rot, qkv.dtype))
        ko.copy_(_rope_ref(qkv[:, hq * d:(hq + hk) * d], pos, cache, hk, d, rot, qkv.dtype))
        _rt_bump('rope_bcast_torch')
        return (qo, ko)
    rh, ps = (rot // 2, d - rot)
    _g6e_rope_kernel[M,](qkv, pos, cache, qo, ko, qkv.stride(0), cache.stride(0), qo.stride(0), ko.stride(0), HQ=hq, HK=hk, D=d, RH=rh, HP2=_p2(max(hq, hk)), RHP2=_p2(rh), PASS=ps, PP2=_p2(max(ps, 1)), num_warps=4)
    _rt_bump('rope_bcast_triton')
    return (qo, ko)

def _ensure_rope_op():
    if _has_op('rope_bcast'):
        return

    @torch.library.custom_op('g6e::rope_bcast', mutates_args=())
    def _op(qkv: torch.Tensor, positions: torch.Tensor, cache: torch.Tensor, hq: int, hk: int, d: int, rot: int) -> tuple[torch.Tensor, torch.Tensor]:
        return _rope_bcast_impl(qkv, positions, cache, hq, hk, d, rot)

    @_op.register_fake
    def _fake(qkv, positions, cache, hq, hk, d, rot):
        return (qkv.new_empty((qkv.shape[0], hq * d)), qkv.new_empty((qkv.shape[0], hk * d)))
_GEMV_AXES = ('gemv_block_n', 'gemv_block_k', 'gemv_split_k', 'gemv_num_warps', 'gemv_num_stages', 'gemv_weight_evict', 'gemv_splitk_reduce')

def _gemv_vals():
    return [_GRID1[a] for a in _GEMV_AXES]

def _gemv_all():
    import itertools
    return itertools.product(*_gemv_vals())

def _gemv_at(i):
    vals = _gemv_vals()
    n = 1
    for v in vals:
        n *= len(v)
    if i >= n + _gemv_n_sk():
        return _glk_at(i - n - _gemv_n_sk())
    if i >= n:
        return _gemv_sk_at(i - n)
    if not 0 <= i < n:
        raise IndexError('gemv cfg %r out of range' % (i,))
    out = []
    for v in reversed(vals):
        i, r = divmod(i, len(v))
        out.append(v[r])
    return tuple(reversed(out))

def _max_smem(dev=0):
    memo = _SH.__dict__.setdefault('smem', {})
    if dev in memo:
        return memo[dev]
    try:
        v = int(_triton.runtime.driver.active.utils.get_device_properties(dev)['max_shared_mem'])
    except Exception:
        return None
    memo[dev] = v
    return v

def _gemv_res(c, smem):
    if len(c) == 9:
        c = (c[1], c[2], c[3], c[4], c[5], c[6], c[7])
    BN, BK, SK, W, ST, EV, RED = c
    if smem is not None and ST * (16 * BK + BK * BN) * 2 > smem:
        return False
    return BN * BK / (32.0 * W) <= 64

def _gemv_run(a, b, c, cacc=None, T=None, piece=None):
    if len(c) == 9:
        return _gemv_run_sk(a, b, c, T, piece)
    BN, BK, SK, W, ST, EV, RED = c
    M, K = a.shape
    N = b.shape[1]
    out = torch.empty((M, N), dtype=a.dtype, device=a.device) if cacc is None else cacc
    KC = ((K + SK - 1) // SK + BK - 1) // BK * BK
    atomic = RED == 'atomic_fp32'
    if SK == 1:
        ws = out
    elif atomic:
        ws = torch.zeros((M, N), dtype=torch.float32, device=a.device)
    else:
        ws = torch.empty((SK, M, N), dtype=torch.float32, device=a.device)
    grid = ((N + BN - 1) // BN, SK, (M + 15) // 16)
    _g6e_gemv_kernel[grid](a, b, out, ws, M, N, K, KC, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1), BN=BN, BK=BK, SPLIT_K=min(SK, 2), STAGES=ST, WEVICT=EV == 'evict_first', ATOMIC=atomic, num_warps=W, num_stages=ST, **{'HAS_C': True} if cacc is not None else {})
    if SK > 1:
        _g6e_splitk_reduce[(M * N + 1023) // 1024,](ws, out, M, N, out.stride(0), out.stride(1), SPLIT_K=SK, ATOMIC=atomic, BLOCK=1024, num_warps=4, **{'HAS_C': True} if cacc is not None else {})
    return out

def _mm_small_impl(a, b, T, mode, cfg, piece):
    M = a.shape[0]
    if M > T or M == 0 or (not a.is_cuda):
        return torch.mm(a, b)
    if mode == 'cublaslt':
        prev = torch.backends.cuda.preferred_blas_library()
        try:
            torch.backends.cuda.preferred_blas_library('cublaslt')
            _rt_bump('mm_small_cublaslt')
            return torch.mm(a, b)
        finally:
            torch.backends.cuda.preferred_blas_library(prev)
    K, N = b.shape
    if cfg < 0:
        c = _SH.gemv_tuned.get((piece, int(K), int(N)))
        if c is None and (not torch.cuda.is_current_stream_capturing()):
            c = _gemv_tune(piece, int(K), int(N), b.dtype, b.device, {'errors': []})
        if c is None or c == 'stock':
            return torch.mm(a, b)
    else:
        c = _gemv_at(cfg)
    if _triton is None or a.dtype not in (torch.bfloat16, torch.float16) or b.dtype != a.dtype or (a.dim() != 2) or ((c, int(K), int(N)) in _SH.gemv_fail) or (not _gemv_res(c, _max_smem(a.device.index or 0))):
        _rt_bump('mm_small_stock')
        return torch.mm(a, b)
    try:
        out = _gemv_run(a, b, c, T=T, piece=piece)
        _rt_bump('mm_small_gemv')
        return out
    except Exception:
        _SH.gemv_fail.add((c, int(K), int(N)))
        _rt_bump('mm_small_gemv_failed')
        return torch.mm(a, b)

def _ensure_mm_small():
    if _has_op('mm_small_m'):
        return

    @torch.library.custom_op('g6e::mm_small_m', mutates_args=())
    def _op(a: torch.Tensor, b: torch.Tensor, T: int, mode: str, cfg: int, piece: str) -> torch.Tensor:
        return _mm_small_impl(a, b, T, mode, cfg, piece)

    @_op.register_fake
    def _fake(a, b, T, mode, cfg, piece):
        return a.new_empty((a.shape[0], b.shape[1]))

def _gemv_tune(piece, K, N, dtype, device, log, opts=None):
    if opts:
        return _gemv_tune_i2(piece, K, N, dtype, device, log, opts)
    import statistics
    from torch._subclasses.fake_tensor import unset_fake_temporarily
    key = (piece, int(K), int(N))
    if key in _SH.gemv_tuned:
        return _SH.gemv_tuned[key]
    with unset_fake_temporarily():
        try:
            dev = torch.device(device)
            w = torch.randn((N, K), dtype=dtype, device=dev)
            b = w.t()
            a = torch.randn((16, K), dtype=dtype, device=dev)
            flush = torch.empty((192 << 20) // 2, dtype=torch.bfloat16, device=dev) if piece in ('middle', 'last') else None
            smem = _max_smem(dev.index or 0)

            def bench(fn):
                fn()
                torch.cuda.synchronize(dev)
                ts = []
                for _ in range(20):
                    if flush is not None:
                        flush.zero_()
                    e0, e1 = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    e0.record()
                    fn()
                    e1.record()
                    e1.synchronize()
                    ts.append(e0.elapsed_time(e1))
                return statistics.median(ts)
            best = ('stock', bench(lambda: torch.mm(a, b)))
            n_c = 0
            for c in _gemv_all():
                if not _gemv_res(c, smem) or (c[2] == 1 and c[6] != _GRID1['gemv_splitk_reduce'][0]):
                    continue
                try:
                    t = bench(lambda c=c: _gemv_run(a, b, c))
                except Exception:
                    continue
                n_c += 1
                if t < best[1]:
                    best = (c, t)
            _SH.gemv_tuned[key] = best[0]
            log.setdefault('decode_gemm_choice', []).append({'key': list(key), 'pick': list(best[0]) if best[0] != 'stock' else 'stock', 'ms': best[1], 'n_cand': n_c})
        except Exception as e:
            _SH.gemv_tuned[key] = 'stock'
            log['errors'].append('gemv_tune %s: %s' % (type(e).__name__, str(e)[:80]))
    return _SH.gemv_tuned[key]
_GRID2 = {'sk_ctas_per_sm': [1, 2, 3, 4, 6, 8]}
_I2 = {'flush': {}, 'sink': {}}

def _n_sm(dev):
    memo = _SH.__dict__.setdefault('n_sm', {})
    k = str(dev)
    if k not in memo:
        memo[k] = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return memo[k]

def _l2_bytes(dev):
    memo = _SH.__dict__.setdefault('l2b', {})
    k = str(dev)
    if k not in memo:
        memo[k] = int(getattr(torch.cuda.get_device_properties(dev), 'L2_cache_size', 0) or 0)
    return memo[k]

def _cdiv(a, b):
    return (a + b - 1) // b

def _sk_vals():
    V1 = _GRID1
    return [V1['gemv_block_n'], V1['gemv_block_k'], V1['gemv_num_warps'], V1['gemv_num_stages'], V1['gemv_weight_evict'], _GRID2['sk_ctas_per_sm']]

def _gemv_sk_at(j):
    vals = _sk_vals()
    m = 1
    for v in vals:
        m *= len(v)
    if not 0 <= j < m:
        raise IndexError('gemv sk cfg %r out of range' % (j,))
    out = []
    for v in reversed(vals):
        j, r = divmod(j, len(v))
        out.append(v[r])
    BN, BK, W, ST, EV, CPS = tuple(reversed(out))
    return ('stream_k', BN, BK, 1, W, ST, EV, _GRID1['gemv_splitk_reduce'][0], CPS)

def _gemv_sk_all():
    import itertools
    for BN, BK, W, ST, EV, CPS in itertools.product(*_sk_vals()):
        yield ('stream_k', BN, BK, 1, W, ST, EV, _GRID1['gemv_splitk_reduce'][0], CPS)

def _sk_boxes(dev, T, N, piece):
    st = _SH.__dict__.setdefault('sk_box', {})
    k = str(dev)
    nmax = max(int(N), int(_SH.__dict__.get('sk_nmax', {}).get(piece, 0) or 0))
    need = _cdiv(int(T), 16) * _cdiv(nmax, 16)
    cur = st.get(k)
    if cur is not None and cur['cnt'].numel() >= need:
        return cur
    if torch.cuda.is_current_stream_capturing():
        return None
    ws = cur['ws'] if cur is not None else torch.zeros((_n_sm(dev) * 8 * 2 * 16 * 256,), dtype=torch.float32, device=dev)
    cnt = torch.zeros((max(need, 1),), dtype=torch.int32, device=dev)
    if cur is not None:
        st.setdefault('_old', []).append(cur['cnt'])
    st[k] = {'ws': ws, 'cnt': cnt}
    return st[k]

def _gemv_run_sk(a, b, c, T, piece):
    _sch, BN, BK, _SK, W, ST, EV, _RED, CPS = c
    M, K = a.shape
    N = b.shape[1]
    dev = a.device
    T = int(T) if T is not None else int(M)
    box = _sk_boxes(dev, max(T, int(M)), int(N), str(piece))
    if box is None:
        _rt_bump('gemv_sk_fallback_grid')
        return _gemv_run(a, b, (BN, BK, 1, W, ST, EV, _RED))
    n_sm = _n_sm(dev)
    NTN = _cdiv(int(N), BN)
    NT = NTN * _cdiv(int(M), 16)
    KB = _cdiv(int(K), BK)
    U = NT * KB
    P = min(n_sm * int(CPS), U)
    if P < n_sm * int(CPS):
        _rt_bump('gemv_sk_P_clamped')
    out = torch.empty((M, N), dtype=a.dtype, device=dev)
    _g6e_gemv_sk_kernel[P,](a, b, out, box['ws'], box['cnt'], M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1), NTN, KB, U, P, BN=BN, BK=BK, STAGES=ST, WEVICT=EV == 'evict_first', BNMAX=256, num_warps=W, num_stages=ST)
    _rt_bump('gemv_sk_launch')
    return out
if _triton is not None:

    @_triton.jit
    def _g6e_gemv_sk_kernel(a_ptr, b_ptr, c_ptr, ws_ptr, cnt_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, NTN, KB, U, P, BN: _tl.constexpr, BK: _tl.constexpr, STAGES: _tl.constexpr, WEVICT: _tl.constexpr, BNMAX: _tl.constexpr):
        p = _tl.program_id(0)
        u0 = p * U // P
        u1 = (p + 1) * U // P
        t_first = u0 // KB
        r16 = _tl.arange(0, 16)
        cb = _tl.arange(0, BN)
        u = u0
        while u < u1:
            t = u // KB
            kb0 = u % KB
            kb1 = _tl.minimum(KB, kb0 + (u1 - u))
            mb = t // NTN
            nb = t % NTN
            rm = mb * 16 + r16
            rn = nb * BN + cb
            acc = _tl.zeros((16, BN), dtype=_tl.float32)
            for kb in _tl.range(kb0, kb1, num_stages=STAGES):
                rk = kb * BK + _tl.arange(0, BK)
                km = rk < K
                av = _tl.load(a_ptr + rm[:, None] * sam + rk[None, :] * sak, mask=(rm[:, None] < M) & km[None, :], other=0.0, eviction_policy='evict_last')
                if WEVICT:
                    bv = _tl.load(b_ptr + rk[:, None] * sbk + rn[None, :] * sbn, mask=km[:, None] & (rn[None, :] < N), other=0.0, eviction_policy='evict_first')
                else:
                    bv = _tl.load(b_ptr + rk[:, None] * sbk + rn[None, :] * sbn, mask=km[:, None] & (rn[None, :] < N), other=0.0)
                acc += _tl.dot(av, bv)
            cm = (rm[:, None] < M) & (rn[None, :] < N)
            if (kb0 == 0) & (kb1 == KB):
                _tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(c_ptr.dtype.element_ty), mask=cm)
            else:
                j = _tl.where(t == t_first, 0, 1)
                wb = ws_ptr + (p * 2 + j) * 16 * BNMAX
                _tl.store(wb + r16[:, None] * BNMAX + cb[None, :], acc, cache_modifier='.cg')
                _tl.debug_barrier()
                old = _tl.atomic_add(cnt_ptr + t, 1, sem='acq_rel', scope='gpu')
                pf = ((t * KB + 1) * P + U - 1) // U - 1
                pl = ((t + 1) * KB * P + U - 1) // U - 1
                if old == pl - pf:
                    s = _tl.zeros((16, BN), dtype=_tl.float32)
                    for q in range(pf, pl + 1):
                        jq = _tl.where(t == q * U // P // KB, 0, 1)
                        qb = ws_ptr + (q * 2 + jq) * 16 * BNMAX
                        s += _tl.load(qb + r16[:, None] * BNMAX + cb[None, :], cache_modifier='.cg')
                    _tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, s.to(c_ptr.dtype.element_ty), mask=cm)
                    _tl.atomic_xchg(cnt_ptr + t, 0)
            u += kb1 - kb0

def _i2_flush(dev, clean):
    k = (str(dev), bool(clean))
    if k not in _I2['flush']:
        n = (192 << 20) // 2
        _I2['flush'][k] = torch.randn(n, dtype=torch.bfloat16, device=dev) if clean else torch.empty(n, dtype=torch.bfloat16, device=dev)
    if str(dev) not in _I2['sink']:
        _I2['sink'][str(dev)] = torch.empty((), dtype=torch.float32, device=dev)
    return (_I2['flush'][k], _I2['sink'][str(dev)])

def _bench_eager(fn, reps, pre, dev):
    import statistics
    fn()
    torch.cuda.synchronize(dev)
    ts = []
    for _ in range(int(reps)):
        if pre is not None:
            pre()
        e0, e1 = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)

def _replay_median(gr, reps):
    import statistics
    ts = []
    for _ in range(int(reps)):
        e0, e1 = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        e0.record()
        gr.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)

def _bench_graph(fn, reps, flush, sink, dev, R=10):
    fn()
    torch.cuda.synchronize(dev)
    pool = torch.cuda.graph_pool_handle()
    gf, gc = (torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph())
    try:
        with torch.cuda.graph(gf, pool=pool):
            for _ in range(R):
                torch.sum(flush, dtype=torch.float32, out=sink)
        with torch.cuda.graph(gc, pool=pool):
            for _ in range(R):
                torch.sum(flush, dtype=torch.float32, out=sink)
                fn()
        tf = _replay_median(gf, reps)
        tc = _replay_median(gc, reps)
        return (tc - tf) / R
    finally:
        del gf, gc, pool

def _gemv_tune_i2(piece_key, K, N, dtype, device, log, opts):
    from torch._subclasses.fake_tensor import unset_fake_temporarily
    key = (piece_key, int(K), int(N))
    if key in _SH.gemv_tuned:
        return _SH.gemv_tuned[key]
    real_piece = str(piece_key).split('#')[0]
    bench_mode, reps, topk = (opts['bench'], int(opts['reps']), int(opts['top']))
    graph_mode = bench_mode in ('graph_clean_flush', 'graph_in_sequence')
    with unset_fake_temporarily():
        try:
            dev = torch.device(device)
            w = torch.randn((N, K), dtype=dtype, device=dev)
            b = w.t()
            a = torch.randn((16, K), dtype=dtype, device=dev)
            smem = _max_smem(dev.index or 0)
            evict_piece = real_piece in ('middle', 'last')
            if bench_mode == 'eager_dirty_flush':
                flush = torch.empty((192 << 20) // 2, dtype=torch.bfloat16, device=dev) if evict_piece else None
                pre = flush.zero_ if flush is not None else None
            else:
                flush, sink = _i2_flush(dev, clean=True)
                pre = (lambda: torch.sum(flush, dtype=torch.float32, out=sink)) if graph_mode or evict_piece else None

            def measure(fn):
                if graph_mode:
                    return _bench_graph(fn, reps, flush, sink, dev)
                return _bench_eager(fn, reps, pre, dev)
            cands = [c for c in _gemv_all() if _gemv_res(c, smem) and (not (c[2] == 1 and c[6] != _GRID1['gemv_splitk_reduce'][0]))]
            if opts.get('sk'):
                cands += [c for c in _gemv_sk_all() if _gemv_res(c, smem)]
            if opts.get('glk'):
                cands += [c for c in _glk_all(opts['glk']) if _gemv_res(c, smem)]
            fell_back = False
            try:
                t_stock = measure(lambda: torch.mm(a, b))
            except Exception as e:
                if not graph_mode:
                    raise
                fell_back = True
                _bump('gemv_tune_bench_fallback_keys')
                log['errors'].append('gemv_tune graph %s: %s' % (type(e).__name__, str(e)[:80]))
                graph_mode = False
                flush, sink = _i2_flush(dev, clean=True)
                pre = (lambda: torch.sum(flush, dtype=torch.float32, out=sink)) if evict_piece else None
                t_stock = measure(lambda: torch.mm(a, b))
            scored = [('stock', t_stock)]
            n_fail = 0
            for c in cands:
                try:
                    t = measure(lambda c=c: _gemv_run(a, b, c, T=16, piece=piece_key))
                except Exception:
                    n_fail += 1
                    continue
                scored.append((c, t))
            scored.sort(key=lambda x: x[1])
            best = scored[0]
            _SH.gemv_tuned[key] = best[0]
            top = [c for c, _t in scored if c != 'stock'][:topk]
            if 'stock' not in top:
                top = top + ['stock']
            _SH.__dict__.setdefault('gemv_top', {})[key] = sorted(top, key=lambda c: dict(scored)[c] if c in dict(scored) else 0)
            _bump('gemv_tune_bench_keys')
            log.setdefault('decode_gemm_choice', []).append({'key': list(key), 'pick': list(best[0]) if best[0] != 'stock' else 'stock', 'ms': best[1], 'n_cand': len(scored) - 1, 'bench': 'eager_clean_flush' if fell_back else bench_mode, 'reps': reps, 'n_failed': n_fail, 'n_stream_k': sum((1 for c, _t in scored if c != 'stock' and len(c) == 9))})
            if any((c != 'stock' and len(c) == 9 for c, _t in scored)):
                _bump('gemv_schedule_sk_cands')
        except Exception as e:
            _SH.gemv_tuned[key] = 'stock'
            log['errors'].append('gemv_tune_i2 %s: %s' % (type(e).__name__, str(e)[:80]))
    return _SH.gemv_tuned[key]

def _mm_l2_call(a, hit, persist_mb, max_m, fn):
    if a.shape[0] > max_m or not a.is_cuda:
        return fn()
    cr = _cudart()
    if cr is None:
        return fn()
    try:
        if _SH.l2['limit_mb'] != int(persist_mb):
            cr.cudaDeviceSetLimit(6, int(persist_mb) << 20)
            _SH.l2['limit_mb'] = int(persist_mb)
        sv = _SAV()
        sv.accessPolicyWindow.base_ptr = a.data_ptr()
        sv.accessPolicyWindow.num_bytes = min(a.numel() * a.element_size(), int(persist_mb) << 20)
        sv.accessPolicyWindow.hitRatio = float(hit)
        sv.accessPolicyWindow.hitProp = 2
        sv.accessPolicyWindow.missProp = 1
        stream = _ctypes.c_void_p(torch.cuda.current_stream(a.device).cuda_stream)
        cr.cudaStreamSetAttribute(stream, 1, _ctypes.byref(sv))
        try:
            return fn()
        finally:
            sv.accessPolicyWindow.num_bytes = 0
            cr.cudaStreamSetAttribute(stream, 1, _ctypes.byref(sv))
    except Exception:
        return fn()

def _mm_add_impl(c, a, b, T, dec):
    d = json.loads(dec)
    M = a.shape[0]
    if M <= T and M > 0 and a.is_cuda and (d['impl'] == 'triton_splitk_gemv'):
        K, N = b.shape
        cfg = int(d['cfg'])
        cc = _SH.gemv_tuned.get((d['piece'], int(K), int(N))) if cfg < 0 else _gemv_at(cfg)
        if cc is None and cfg < 0 and (not torch.cuda.is_current_stream_capturing()):
            cc = _gemv_tune(d['piece'], int(K), int(N), b.dtype, b.device, {'errors': []})
        if cc is not None and cc != 'stock' and (len(cc) == 7) and (_triton is not None) and (a.dtype in (torch.bfloat16, torch.float16)) and (b.dtype == a.dtype) and (c.dtype == a.dtype) and ((cc, int(K), int(N)) not in _SH.gemv_fail) and _gemv_res(cc, _max_smem(a.device.index or 0)):
            try:
                _gemv_run(a, b, cc, cacc=c)
                _rt_bump('mm_add_gemv')
                return
            except Exception:
                _SH.gemv_fail.add((cc, int(K), int(N)))
                _rt_bump('mm_add_gemv_failed')
        if cc is not None and cc != 'stock' and (len(cc) == 9):
            _rt_bump('mm_add_sk_to_addmm')
        c.addmm_(a, b)
        _rt_bump('mm_add_addmm_small')
        return
    if M <= T and M > 0 and a.is_cuda and (d['impl'] == 'cublaslt'):
        prev = torch.backends.cuda.preferred_blas_library()
        try:
            torch.backends.cuda.preferred_blas_library('cublaslt')
            c.addmm_(a, b)
            _rt_bump('mm_add_cublaslt')
        finally:
            torch.backends.cuda.preferred_blas_library(prev)
        return
    if d.get('l2'):
        hit, pmb, mxm = d['l2']
        _mm_l2_call(a, hit, pmb, mxm, lambda: c.addmm_(a, b))
        _rt_bump('mm_add_addmm_l2')
        return
    c.addmm_(a, b)
    _rt_bump('mm_add_addmm')

def _ensure_mm_add():
    if _has_op('mm_add_'):
        return

    @torch.library.custom_op('g6e::mm_add_', mutates_args=('c',))
    def _op(c: torch.Tensor, a: torch.Tensor, b: torch.Tensor, T: int, dec: str) -> None:
        _mm_add_impl(c, a, b, T, dec)

    @_op.register_fake
    def _fake(c, a, b, T, dec):
        return None

def _add_rms_norm_ext_impl(x, r, w, eps):
    x_c = x.clone()
    r_c = r.clone()
    torch.ops._C.fused_add_rms_norm(x_c, r_c, w, eps)
    return (x_c, r_c)

def _ensure_add_rms_norm_ext():
    if _has_op('add_rms_norm_ext'):
        return

    @torch.library.custom_op('g6e::add_rms_norm_ext', mutates_args=())
    def _op(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        return _add_rms_norm_ext_impl(x, r, w, eps)

    @_op.register_fake
    def _fake(x, r, w, eps):
        return (x.new_empty(x.shape), x.new_empty(x.shape))
for _a, _d in (('pf_stream', {}), ('pf_sink', {}), ('pf_ev', {}), ('pf_trial', {})):
    if not hasattr(_SH, _a):
        setattr(_SH, _a, _d)
if _triton is not None:

    @_triton.jit
    def _g6e_prefetch_kernel(p, sink, n, BLOCK: _tl.constexpr):
        pid = _tl.program_id(0)
        npg = _tl.num_programs(0)
        off = pid * BLOCK + _tl.arange(0, BLOCK)
        acc = _tl.zeros((BLOCK,), dtype=_tl.float32)
        for s in range(0, n, npg * BLOCK):
            o = s + off
            v = _tl.load(p + o, mask=o < n, other=0, eviction_policy='evict_last')
            acc += v.to(_tl.float32)
        _tl.atomic_add(sink, _tl.sum(acc, axis=0))
else:
    _g6e_prefetch_kernel = None

def _pf_capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False

def _pf_side(dev):
    k = str(dev)
    if k not in _SH.pf_stream:
        if _pf_capturing():
            return (None, None)
        _SH.pf_stream[k] = torch.cuda.Stream(device=dev)
        _SH.pf_sink[k] = torch.zeros(1, dtype=torch.float32, device=dev)
    return (_SH.pf_stream[k], _SH.pf_sink[k])

def _pf_begin_impl(w, x, token, T, pf_mb, pf_ctas):
    try:
        if _g6e_prefetch_kernel is None or not w.is_cuda or int(x.shape[0]) > int(T) or (not w.is_contiguous()):
            _rt_bump('pf_skip')
            return
        dev = w.device
        nbytes = w.numel() * w.element_size()
        L2 = _l2_bytes(dev)
        P = min(int(pf_mb) << 20, nbytes)
        if L2 and P > L2 // 2:
            P = L2 // 2
            _rt_bump('pf_P_clamped_l2')
        n = P // 4
        if n <= 0:
            _rt_bump('pf_skip')
            return
        ss, sink = _pf_side(dev)
        if ss is None:
            _rt_bump('pf_skip_no_stream')
            return
        wi = w.reshape(-1).view(torch.uint8)[:n * 4].view(torch.int32)
        cur = torch.cuda.current_stream(dev)
        ev0 = torch.cuda.Event()
        ev0.record(cur)
        ss.wait_event(ev0)
        with torch.cuda.stream(ss):
            _g6e_prefetch_kernel[int(pf_ctas),](wi, sink, n, BLOCK=1024, num_warps=4)
        ev1 = torch.cuda.Event()
        ev1.record(ss)
        _SH.pf_ev[token.data_ptr()] = ev1
        _rt_bump('pf_launch')
    except Exception:
        _rt_bump('pf_failed')

def _pf_end_impl(token):
    ev = _SH.pf_ev.pop(token.data_ptr(), None)
    if ev is not None:
        torch.cuda.current_stream(token.device).wait_event(ev)

def _ensure_prefetch_ops():
    if _has_op('prefetch_begin') and _has_op('prefetch_end'):
        return

    @torch.library.custom_op('g6e::prefetch_begin', mutates_args=('token',))
    def _pb(w: torch.Tensor, x: torch.Tensor, token: torch.Tensor, T: int, pf_mb: int, pf_ctas: int) -> None:
        _pf_begin_impl(w, x, token, T, pf_mb, pf_ctas)

    @_pb.register_fake
    def _pbf(w, x, token, T, pf_mb, pf_ctas):
        return None

    @torch.library.custom_op('g6e::prefetch_end', mutates_args=('token',))
    def _pe(token: torch.Tensor) -> None:
        _pf_end_impl(token)

    @_pe.register_fake
    def _pef(token):
        return None
_GRID3 = {'rp_streams': [1, 2, 3, 4], 'gemv_long_k': ['off', 1024, 2048], 'glk_block_n': [4, 8, 16, 32], 'glk_num_warps': [1, 2, 4, 8, 16], 'glk_num_stages': [1, 2, 3], 'wp_ctas': [16, 32, 64, 142]}
for _a, _d in (('sw_tuned', {}), ('sw_fail', set()), ('pg_tuned', {}), ('pg_fail', set()), ('pg_box', {}), ('pg_box_old', []), ('i3_cfg', {}), ('wp_stream', {}), ('wp_sink', {}), ('wp_live', set()), ('wp_probe', {}), ('rp_ctx', [None]), ('rp_streams', {}), ('qk_stream', {}), ('qk_live', [None]), ('g2s_done', set())):
    if not hasattr(_SH, _a):
        setattr(_SH, _a, _d)

def _i3_cfg(s):
    d = _SH.i3_cfg.get(s)
    if d is None:
        d = _SH.i3_cfg[s] = json.loads(s)
    return d

def _is_16bit_pair(a, b):
    return a.is_cuda and b.is_cuda and (a.dim() == 2) and (b.dim() == 2) and (a.dtype in (torch.bfloat16, torch.float16)) and (b.dtype == a.dtype)

def _call_inner(a, b, inner):
    if not inner:
        return torch.mm(a, b)
    name, rest = _i3_cfg(inner)
    return getattr(torch.ops.g6e, name).default(a, b, *rest)
if _triton is not None:

    @_triton.jit
    def _g6e_swiglu_kernel(a_ptr, b_ptr, y_ptr, M, H, K, sam, sak, sbk, sbn, sym, syn, BM: _tl.constexpr, BN: _tl.constexpr, BK: _tl.constexpr, STAGES: _tl.constexpr, WEVICT: _tl.constexpr):
        pid_n = _tl.program_id(0)
        pid_m = _tl.program_id(2)
        rm = pid_m.to(_tl.int64) * BM + _tl.arange(0, BM)
        rn = pid_n.to(_tl.int64) * BN + _tl.arange(0, BN)
        acc_g = _tl.zeros((BM, BN), dtype=_tl.float32)
        acc_u = _tl.zeros((BM, BN), dtype=_tl.float32)
        mm = rm[:, None] < M
        mn = rn[None, :] < H
        for kk in _tl.range(0, K, BK, num_stages=STAGES):
            rk = kk + _tl.arange(0, BK).to(_tl.int64)
            km = rk < K
            av = _tl.load(a_ptr + rm[:, None] * sam + rk[None, :] * sak, mask=mm & km[None, :], other=0.0, eviction_policy='evict_last')
            pb = b_ptr + rk[:, None] * sbk + rn[None, :] * sbn
            if WEVICT:
                bg = _tl.load(pb, mask=km[:, None] & mn, other=0.0, eviction_policy='evict_first')
                bu = _tl.load(pb + H * sbn, mask=km[:, None] & mn, other=0.0, eviction_policy='evict_first')
            else:
                bg = _tl.load(pb, mask=km[:, None] & mn, other=0.0)
                bu = _tl.load(pb + H * sbn, mask=km[:, None] & mn, other=0.0)
            acc_g += _tl.dot(av, bg)
            acc_u += _tl.dot(av, bu)
        g = acc_g.to(y_ptr.dtype.element_ty).to(_tl.float32)
        u = acc_u.to(y_ptr.dtype.element_ty).to(_tl.float32)
        y = g / (_tl.exp(-g) + 1.0) * u
        _tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, y.to(y_ptr.dtype.element_ty), mask=mm & mn)

    @_triton.jit
    def _g6e_pgemm_kernel(a_ptr, b_ptr, c_ptr, ws_ptr, M, N, K, KC, sam, sak, sbk, sbn, scm, scn, BM: _tl.constexpr, BN: _tl.constexpr, BK: _tl.constexpr, SPLIT_K: _tl.constexpr, STAGES: _tl.constexpr):
        pid_n = _tl.program_id(0)
        pid_k = _tl.program_id(1).to(_tl.int64)
        pid_m = _tl.program_id(2)
        rm = pid_m.to(_tl.int64) * BM + _tl.arange(0, BM)
        rn = pid_n.to(_tl.int64) * BN + _tl.arange(0, BN)
        k0 = pid_k * KC
        k1 = _tl.minimum(k0 + KC, K)
        acc = _tl.zeros((BM, BN), dtype=_tl.float32)
        for kk in _tl.range(k0, k1, BK, num_stages=STAGES):
            rk = kk + _tl.arange(0, BK)
            km = rk < k1
            av = _tl.load(a_ptr + rm[:, None] * sam + rk[None, :] * sak, mask=(rm[:, None] < M) & km[None, :], other=0.0, eviction_policy='evict_last')
            bv = _tl.load(b_ptr + rk[:, None] * sbk + rn[None, :] * sbn, mask=km[:, None] & (rn[None, :] < N), other=0.0, eviction_policy='evict_first')
            acc += _tl.dot(av, bv)
        cm = (rm[:, None] < M) & (rn[None, :] < N)
        if SPLIT_K == 1:
            _tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(c_ptr.dtype.element_ty), mask=cm)
        else:
            _tl.store(ws_ptr + pid_k * M * N + rm[:, None] * N + rn[None, :], acc, mask=cm)

    @_triton.jit
    def _g6e_pg_sk_kernel(a_ptr, b_ptr, c_ptr, ws_ptr, cnt_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, NTN, KB, U, P, BM: _tl.constexpr, BN: _tl.constexpr, BK: _tl.constexpr, STAGES: _tl.constexpr, BNMAX: _tl.constexpr):
        p = _tl.program_id(0).to(_tl.int64)
        u0 = p * U // P
        u1 = (p + 1) * U // P
        t_first = u0 // KB
        rb = _tl.arange(0, BM)
        cb = _tl.arange(0, BN)
        u = u0
        while u < u1:
            t = u // KB
            kb0 = u % KB
            kb1 = _tl.minimum(kb0 + (u1 - u), KB)
            rm = t // NTN * BM + rb
            rn = t % NTN * BN + cb
            acc = _tl.zeros((BM, BN), dtype=_tl.float32)
            for kb in _tl.range(kb0, kb1, num_stages=STAGES):
                rk = kb * BK + _tl.arange(0, BK)
                km = rk < K
                av = _tl.load(a_ptr + rm[:, None] * sam + rk[None, :] * sak, mask=(rm[:, None] < M) & km[None, :], other=0.0, eviction_policy='evict_last')
                bv = _tl.load(b_ptr + rk[:, None] * sbk + rn[None, :] * sbn, mask=km[:, None] & (rn[None, :] < N), other=0.0, eviction_policy='evict_first')
                acc += _tl.dot(av, bv)
            cm = (rm[:, None] < M) & (rn[None, :] < N)
            if (kb0 == 0) & (kb1 == KB):
                _tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(c_ptr.dtype.element_ty), mask=cm)
            else:
                j = _tl.where(t == t_first, 0, 1)
                wb = ws_ptr + (p * 2 + j) * BM * BNMAX
                _tl.store(wb + rb[:, None] * BNMAX + cb[None, :], acc, cache_modifier='.cg')
                _tl.debug_barrier()
                old = _tl.atomic_add(cnt_ptr + t, 1, sem='acq_rel', scope='gpu')
                pf = ((t * KB + 1) * P + U - 1) // U - 1
                pl = ((t + 1) * KB * P + U - 1) // U - 1
                if old == pl - pf:
                    s = _tl.zeros((BM, BN), dtype=_tl.float32)
                    for q in _tl.range(pf, pl + 1):
                        jq = _tl.where(t == q * U // P // KB, 0, 1)
                        qb = ws_ptr + (q * 2 + jq) * BM * BNMAX
                        s += _tl.load(qb + rb[:, None] * BNMAX + cb[None, :], cache_modifier='.cg')
                    _tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, s.to(c_ptr.dtype.element_ty), mask=cm)
                    _tl.atomic_xchg(cnt_ptr + t, 0)
            u += kb1 - kb0

    @_triton.jit
    def _g6e_wp_kernel(p, sink, n, per, BLOCK: _tl.constexpr):
        pid = _tl.program_id(0)
        k0 = pid * per
        k1 = _tl.minimum(k0 + per, n)
        acc = _tl.zeros((BLOCK,), dtype=_tl.float32)
        for s in _tl.range(k0, k1, BLOCK):
            idx = s + _tl.arange(0, BLOCK)
            v = _tl.load(p + idx, mask=idx < k1, other=0, eviction_policy='evict_last')
            acc += v.to(_tl.float32)
        _tl.store(sink + pid, _tl.sum(acc, axis=0))
else:
    _g6e_swiglu_kernel = _g6e_pgemm_kernel = _g6e_pg_sk_kernel = _g6e_wp_kernel = None

def _tuned_row(tab, M):
    if not tab:
        return None
    ge = [m for m in tab if m >= M]
    return tab[min(ge) if ge else max(tab)]

def _sw_res(c, smem):
    BM, BN, BK, W, ST, _EV = c
    if smem is not None and ST * (BM + 2 * BN) * BK * 2 > smem:
        return False
    return 2 * BM * BN / (32.0 * W) <= 128

def _sw_torch(a, b):
    x = torch.mm(a, b)
    H = b.shape[1] // 2
    gt = x[:, :H].to(torch.float32)
    return (gt / (torch.exp(-gt) + 1.0) * x[:, H:].to(torch.float32)).to(x.dtype)

def _sw_run(a, b, c):
    BM, BN, BK, W, ST, EV = c
    M, K = a.shape
    H = b.shape[1] // 2
    out = torch.empty((M, H), dtype=a.dtype, device=a.device)
    _g6e_swiglu_kernel[_cdiv(H, BN), 1, _cdiv(M, BM)](a, b, out, M, H, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1), BM=BM, BN=BN, BK=BK, STAGES=ST, WEVICT=EV == 'evict_first', num_warps=W, num_stages=ST)
    return out

def _mm_swiglu_impl(a, b, cfg):
    d = _i3_cfg(cfg)
    M, (K, N) = (int(a.shape[0]), b.shape)
    c = d['c']
    if M >= d['mm'] and M > 0 and d['t']:
        c = _tuned_row(_SH.sw_tuned.get((d['t'], int(K), int(N))), M)
    if M < d['mm'] or M == 0 or c is None or (c == 'stock') or (_g6e_swiglu_kernel is None) or (not _is_16bit_pair(a, b)):
        _rt_bump('mm_swiglu_torch')
        return _sw_torch(a, b)
    c = tuple(c)
    if (c, int(K), int(N)) in _SH.sw_fail or not _sw_res(c, _max_smem(a.device.index or 0)):
        _rt_bump('mm_swiglu_torch')
        return _sw_torch(a, b)
    try:
        out = _sw_run(a, b, c)
        _rt_bump('mm_swiglu_kernel')
        return out
    except Exception:
        _SH.sw_fail.add((c, int(K), int(N)))
        _rt_bump('mm_swiglu_failed')
        return _sw_torch(a, b)

def _ensure_mm_swiglu():
    if _has_op('mm_swiglu'):
        return

    @torch.library.custom_op('g6e::mm_swiglu', mutates_args=())
    def _op(a: torch.Tensor, b: torch.Tensor, cfg: str) -> torch.Tensor:
        return _mm_swiglu_impl(a, b, cfg)

    @_op.register_fake
    def _fake(a, b, cfg):
        return a.new_empty((a.shape[0], b.shape[1] // 2))

def _pg_res(c, smem):
    BM, BN, BK, _SK, W, ST, _CPS = c
    if smem is not None and ST * (BM + BN) * BK * 2 > smem:
        return False
    return BM * BN / (32.0 * W) <= 128

def _pgemm(a, b, out, c, SK):
    BM, BN, BK, _SK, W, ST, _CPS = c
    M, K = a.shape
    N = b.shape[1]
    ws = out if SK == 1 else torch.empty((SK, M, N), dtype=torch.float32, device=a.device)
    KC = _cdiv(_cdiv(int(K), SK), BK) * BK
    _g6e_pgemm_kernel[_cdiv(int(N), BN), SK, _cdiv(int(M), BM)](a, b, out, ws, M, N, K, KC, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1), BM=BM, BN=BN, BK=BK, SPLIT_K=min(SK, 2), STAGES=ST, num_warps=W, num_stages=ST)
    if SK > 1:
        _g6e_splitk_reduce[_cdiv(int(M) * int(N), 1024),](ws, out, M, N, out.stride(0), out.stride(1), SPLIT_K=SK, ATOMIC=False, BLOCK=1024, num_warps=4)
    return out

def _pg_tail(a, b, c, guard):
    BM, BN, _BK, SK, _W, _ST, _CPS = c
    M, N = (int(a.shape[0]), int(b.shape[1]))
    n_sm = _n_sm(a.device)
    NTc = _cdiv(N, 128)
    W = _cdiv(M, 256) * NTc // n_sm
    M1 = min(M, W * n_sm // NTc * 256)
    while SK > 1 and SK * (M - M1) * N * 4 > 128 << 20:
        SK //= 2
    if guard:
        q = _cdiv(M - M1, BM) * _cdiv(N, BN) * SK
        base = _cdiv(_cdiv(M, 256) * NTc, n_sm)
        new = _cdiv(_cdiv(M1, 256) * NTc, n_sm) + _cdiv(q, n_sm) * (BM * BN / 32768.0) / SK
        if new >= base:
            _rt_bump('pg_wave_guard_stock')
            return torch.mm(a, b)
    out = torch.empty((M, N), dtype=a.dtype, device=a.device)
    if M1 > 0:
        torch.mm(a[:M1], b, out=out[:M1])
    if M1 < M:
        _pgemm(a[M1:], b, out[M1:], c, SK)
    _rt_bump('pg_tail_splitk')
    return out

def _pg_boxes(dev, BM, BN, CPS, n_ws, n_cnt):
    k = (str(dev), BM, BN, CPS)
    cur = _SH.pg_box.get(k)
    if cur is not None and cur[0].numel() >= n_ws and (cur[1].numel() >= n_cnt):
        return cur
    if _pf_capturing():
        return None
    if cur is not None:
        _SH.pg_box_old.append(cur)
    _SH.pg_box[k] = (torch.zeros((n_ws,), dtype=torch.float32, device=dev), torch.zeros((n_cnt,), dtype=torch.int32, device=dev))
    return _SH.pg_box[k]

def _pg_stream_k(a, b, c):
    BM, BN, BK, _SK, W, ST, CPS = c
    M, K, N, dev = (int(a.shape[0]), int(a.shape[1]), int(b.shape[1]), a.device)
    n_sm = _n_sm(dev)
    NTN = _cdiv(N, BN)
    NT, KB = (_cdiv(M, BM) * NTN, _cdiv(K, BK))
    U = NT * KB
    P = min(n_sm * CPS, U)
    out = torch.empty((M, N), dtype=a.dtype, device=dev)
    box = _pg_boxes(dev, BM, BN, CPS, n_sm * CPS * 2 * BM * 256, NT)
    if box is None:
        _rt_bump('pg_stream_k_fallback_grid')
        return _pgemm(a, b, out, c, 1)
    _g6e_pg_sk_kernel[P,](a, b, out, box[0], box[1], M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1), NTN, KB, U, P, BM=BM, BN=BN, BK=BK, STAGES=ST, BNMAX=256, num_warps=W, num_stages=ST)
    _rt_bump('pg_stream_k')
    return out

def _pg_run(a, b, sched, c, guard):
    if sched == 'cublaslt':
        prev = torch.backends.cuda.preferred_blas_library()
        try:
            torch.backends.cuda.preferred_blas_library('cublaslt')
            _rt_bump('pg_cublaslt')
            return torch.mm(a, b)
        finally:
            torch.backends.cuda.preferred_blas_library(prev)
    if sched == 'tail_splitk':
        return _pg_tail(a, b, c, guard)
    if sched == 'triton_grid':
        _rt_bump('pg_triton_grid')
        return _pgemm(a, b, torch.empty((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device), c, 1)
    return _pg_stream_k(a, b, c)

def _pg_mm_impl(a, b, cfg, inner):
    d = _i3_cfg(cfg)
    M, (K, N) = (int(a.shape[0]), b.shape)
    if M <= d['mm']:
        return _call_inner(a, b, inner)
    c = d['c']
    if d['t']:
        c = _tuned_row(_SH.pg_tuned.get((d['t'], int(K), int(N))), M)
    if c is None or c == 'stock' or (not a.is_cuda):
        _rt_bump('pg_stock')
        return torch.mm(a, b)
    c = tuple(c)
    key = (d['s'], c, int(K), int(N))
    if d['s'] != 'cublaslt' and (_g6e_pgemm_kernel is None or not _is_16bit_pair(a, b) or key in _SH.pg_fail or (not _pg_res(c, _max_smem(a.device.index or 0)))):
        _rt_bump('pg_stock')
        return torch.mm(a, b)
    try:
        return _pg_run(a, b, d['s'], c, d['g'])
    except Exception:
        _SH.pg_fail.add(key)
        _rt_bump('pg_failed')
        return torch.mm(a, b)

def _ensure_pg_mm():
    if _has_op('pg_mm'):
        return

    @torch.library.custom_op('g6e::pg_mm', mutates_args=())
    def _op(a: torch.Tensor, b: torch.Tensor, cfg: str, inner: str) -> torch.Tensor:
        return _pg_mm_impl(a, b, cfg, inner)

    @_op.register_fake
    def _fake(a, b, cfg, inner):
        return a.new_empty((a.shape[0], b.shape[1]))

def _glk_vals():
    V3 = _GRID3
    return [V3['gemv_long_k'][1:], V3['glk_block_n'], V3['glk_num_warps'], V3['glk_num_stages'], _GRID1['gemv_weight_evict']]

def _gemv_n_sk():
    n = 1
    for v in _sk_vals():
        n *= len(v)
    return n

def _glk_at(j):
    vals = _glk_vals()
    n = 1
    for v in vals:
        n *= len(v)
    if not 0 <= j < n:
        raise IndexError('gemv glk cfg %r out of range' % (j,))
    out = []
    for v in reversed(vals):
        j, r = divmod(j, len(v))
        out.append(v[r])
    BK, BN, W, ST, EV = tuple(reversed(out))
    return (BN, BK, 1, W, ST, EV, _GRID1['gemv_splitk_reduce'][0])

def _glk_all(max_bk):
    import itertools
    for BK, BN, W, ST, EV in itertools.product(*_glk_vals()):
        if BK <= int(max_bk):
            yield (BN, BK, 1, W, ST, EV, _GRID1['gemv_splitk_reduce'][0])

def _wp_side(dev):
    k = str(dev)
    if k not in _SH.wp_stream:
        if _pf_capturing():
            return (None, None)
        _SH.wp_stream[k] = torch.cuda.Stream(device=dev)
        _SH.wp_sink[k] = torch.zeros(max(_GRID3['wp_ctas']), dtype=torch.float32, device=dev)
    return (_SH.wp_stream[k], _SH.wp_sink[k])

def _wp_launch(w, P_mb, ctas, warps, cur):
    if _g6e_wp_kernel is None or not w.is_cuda:
        return False
    s2, sink = _wp_side(w.device)
    if s2 is None:
        return False
    n = min(int(P_mb) << 20, w.numel() * w.element_size()) // 4
    if n <= 0 or not w.is_contiguous():
        return False
    wi = w.reshape(-1).view(torch.uint8)[:n * 4].view(torch.int32)
    s2.wait_stream(cur)
    with torch.cuda.stream(s2):
        _g6e_wp_kernel[int(ctas),](wi, sink, n, _cdiv(n, int(ctas)), BLOCK=4096, num_warps=int(warps))
    return True

def _pf_start_impl(w, x, P, ctas, warps, max_m):
    h = torch.empty((1,), dtype=torch.float32, device=x.device)
    if not x.is_cuda or int(x.shape[0]) > int(max_m) or int(x.shape[0]) == 0:
        return h
    _SH.wp_live.discard(h.data_ptr())
    try:
        if _wp_launch(w, P, ctas, warps, torch.cuda.current_stream(x.device)):
            _SH.wp_live.add(h.data_ptr())
            _rt_bump('wp_launch')
        else:
            _rt_bump('wp_skip')
    except Exception:
        _rt_bump('wp_failed')
    return h

def _wrap_mm_impl(a, b, h, max_m, inner):
    if int(a.shape[0]) <= int(max_m) and h.is_cuda and (h.data_ptr() in _SH.wp_live):
        _SH.wp_live.discard(h.data_ptr())
        torch.cuda.current_stream(a.device).wait_stream(_SH.wp_stream[str(a.device)])
        _rt_bump('wp_join')
    return _call_inner(a, b, inner)

def _ensure_wp_ops():
    if _has_op('pf_start') and _has_op('wrap_mm'):
        return

    @torch.library.custom_op('g6e::pf_start', mutates_args=())
    def _ps(w: torch.Tensor, x: torch.Tensor, P: int, ctas: int, warps: int, max_m: int) -> torch.Tensor:
        return _pf_start_impl(w, x, P, ctas, warps, max_m)

    @_ps.register_fake
    def _psf(w, x, P, ctas, warps, max_m):
        return x.new_empty((1,), dtype=torch.float32)

    @torch.library.custom_op('g6e::wrap_mm', mutates_args=())
    def _wm(a: torch.Tensor, b: torch.Tensor, h: torch.Tensor, max_m: int, inner: str) -> torch.Tensor:
        return _wrap_mm_impl(a, b, h, max_m, inner)

    @_wm.register_fake
    def _wmf(a, b, h, max_m, inner):
        N = b.shape[1]
        if inner and json.loads(inner)[0] == 'mm_swiglu':
            N = N // 2
        return a.new_empty((a.shape[0], N))
_ensure_mm_l2()
_ensure_rope_op()
_ensure_mm_small()
_ensure_mm_add()
_ensure_add_rms_norm_ext()
_ensure_prefetch_ops()
_ensure_mm_swiglu()
_ensure_pg_mm()
_ensure_wp_ops()