# Runtime library of the custom operators (torch.ops.g6e.*) that the generated sources call.
# Loaded by ../loader/gen_sources_load.py when GEN_OPS names this file.
import os
import sys
import torch
import ctypes as _ctypes
import types as _types

_GRID1 = {'gemv_block_n': [16, 32, 64, 128, 256], 'gemv_block_k': [64, 128, 256, 512], 'gemv_split_k': [1, 2, 4, 8, 16], 'gemv_num_warps': [1, 2, 4, 8], 'gemv_num_stages': [1, 2, 3, 4, 5], 'gemv_weight_evict': ['none', 'evict_first'], 'gemv_splitk_reduce': ['workspace', 'atomic_fp32']}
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
    def _g6e_gemv_kernel(a_ptr, b_ptr, c_ptr, ws_ptr, M, N, K, KC, sam, sak, sbk, sbn, scm, scn, BN: _tl.constexpr, BK: _tl.constexpr, SPLIT_K: _tl.constexpr, STAGES: _tl.constexpr, WEVICT: _tl.constexpr, ATOMIC: _tl.constexpr):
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
            _tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(c_ptr.dtype.element_ty), mask=cm)
        elif ATOMIC:
            _tl.atomic_add(ws_ptr + rm[:, None] * N + rn[None, :], acc, mask=cm)
        else:
            _tl.store(ws_ptr + pid_k * M * N + rm[:, None] * N + rn[None, :], acc, mask=cm)

    @_triton.jit
    def _g6e_splitk_reduce(ws_ptr, c_ptr, M, N, scm, scn, SPLIT_K: _tl.constexpr, ATOMIC: _tl.constexpr, BLOCK: _tl.constexpr):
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
    BN, BK, SK, W, ST, EV, RED = c
    if smem is not None and ST * (16 * BK + BK * BN) * 2 > smem:
        return False
    return BN * BK / (32.0 * W) <= 64

def _gemv_run(a, b, c):
    BN, BK, SK, W, ST, EV, RED = c
    M, K = a.shape
    N = b.shape[1]
    out = torch.empty((M, N), dtype=a.dtype, device=a.device)
    KC = ((K + SK - 1) // SK + BK - 1) // BK * BK
    atomic = RED == 'atomic_fp32'
    if SK == 1:
        ws = out
    elif atomic:
        ws = torch.zeros((M, N), dtype=torch.float32, device=a.device)
    else:
        ws = torch.empty((SK, M, N), dtype=torch.float32, device=a.device)
    grid = ((N + BN - 1) // BN, SK, (M + 15) // 16)
    _g6e_gemv_kernel[grid](a, b, out, ws, M, N, K, KC, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1), BN=BN, BK=BK, SPLIT_K=SK, STAGES=ST, WEVICT=EV == 'evict_first', ATOMIC=atomic, num_warps=W, num_stages=ST)
    if SK > 1:
        _g6e_splitk_reduce[(M * N + 1023) // 1024,](ws, out, M, N, out.stride(0), out.stride(1), SPLIT_K=SK, ATOMIC=atomic, BLOCK=1024, num_warps=4)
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
        out = _gemv_run(a, b, c)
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

def _gemv_tune(piece, K, N, dtype, device, log):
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
_ensure_mm_l2()
_ensure_rope_op()
_ensure_mm_small()