# -*- coding: utf-8 -*-
"""Checks the two rewrites without vLLM.

1. Match (CPU, no GPU needed): builds the post-grad graph of one middle piece in the PyTorch 2.16 / vLLM 0.35.0 form
   (as in ../fx/torch-2.16_vllm-0.35.0_post_grad.txt, Llama 3.1 8B shapes) with fake tensors, counts the forms,
   runs both passes, and expects 2 rotary outputs (q, k), 1 o_proj and 1 down rewrite.
2. Numerics (only with a CUDA GPU and Triton): tug::rope_qk against the 2.16 computation in plain PyTorch.

    python test_rewrites.py
"""
import operator

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import retarget_passes as RP

AT = torch.ops.aten


def build_216_middle_piece(S=7):
    fm = FakeTensorMode(allow_non_fake_inputs=True)
    G = torch.fx.Graph()

    def ph(name, shape, dt=torch.bfloat16):
        n = G.placeholder(name)
        n.meta['val'] = fm.from_tensor(torch.empty(shape, dtype=dt))
        return n

    def cf(t, *a):
        return RP.with_meta(G.call_function(t, a))
    attn = ph('attn_out', (S, 32, 128))
    Wo = ph('w_o_proj', (4096, 4096))
    res = ph('residual', (1, S, 4096))
    ln = ph('w_norm', (4096,))
    Wgu = ph('w_gate_up', (28672, 4096))
    Wd = ph('w_down', (4096, 14336))
    ln2 = ph('w_norm2', (4096,))
    Wqkv = ph('w_qkv', (6144, 4096))
    cos = ph('cos', (1, S, 128))
    sin = ph('sin', (1, S, 128))
    mm = cf(AT.mm.default, cf(AT.reshape.default, attn, [-1, 4096]), cf(AT.permute.default, Wo, [1, 0]))
    add = cf(AT.add.Tensor, res, cf(AT.reshape.default, mm, [1, S, -1]))                 # residual + o_proj (2.16 form)
    h = cf(AT.mul.Tensor, add, ln)                                                         # stands in for rms_norm
    mm1 = cf(AT.mm.default, cf(AT.reshape.default, h, [-1, 4096]), cf(AT.permute.default, Wgu, [1, 0]))
    act = cf(AT.slice.Tensor, cf(AT.reshape.default, mm1, [1, S, -1]), 2, 0, 14336)
    mm2 = cf(AT.mm.default, cf(AT.reshape.default, act, [-1, 14336]), cf(AT.permute.default, Wd, [1, 0]))
    add2 = cf(AT.add.Tensor, add, cf(AT.reshape.default, mm2, [1, S, -1]))               # + down (2.16 form)
    h2 = cf(AT.mul.Tensor, add2, ln2)
    mm3 = cf(AT.mm.default, cf(AT.reshape.default, h2, [-1, 4096]), cf(AT.permute.default, Wqkv, [1, 0]))
    sp = cf(AT.split_with_sizes.default, cf(AT.reshape.default, mm3, [1, S, -1]), [4096, 1024, 1024], -1)
    gis = []
    for j in range(3):
        gi = G.call_function(operator.getitem, (sp, j))
        gi.meta['val'] = sp.meta['val'][j]
        gis.append(gi)
    uc = cf(AT.unsqueeze.default, cos, 1)
    us = cf(AT.unsqueeze.default, sin, 1)
    fins = []
    for j, H in ((0, 32), (1, 8)):                                                         # rotary, 2.16 form
        p = cf(AT.permute.default, cf(AT.reshape.default, gis[j], [1, S, -1, 128]), [0, 2, 1, 3])
        m1 = cf(AT.mul.Tensor, p, uc)
        ct = cf(AT.cat.default, [cf(AT.neg.default, cf(AT.slice.Tensor, p, 3, 64, 2 ** 63 - 1)), cf(AT.slice.Tensor, p, 3, 0, 64)], -1)
        a = cf(AT.add.Tensor, m1, cf(AT.mul.Tensor, ct, us))
        fins.append(cf(AT.reshape.default, cf(AT.permute.default, a, [0, 2, 1, 3]), [-1, H, 128]))
    G.output((fins[0], fins[1], cf(AT.reshape.default, gis[2], [-1, 8, 128]), add2))
    G.lint()
    return G


def test_match():
    torch.library.define('tug::rope_qk', '(Tensor qkv, Tensor cos, Tensor sin, int hq, int hkv, int num_warps) -> (Tensor, Tensor)') \
        if not torch.cuda.is_available() else RP.register_ops()
    if not torch.cuda.is_available():
        @torch.library.register_fake('tug::rope_qk')
        def _(qkv, cos, sin, hq, hkv, num_warps):
            D = cos.shape[-1]
            return qkv.new_empty((qkv.shape[0], hq * D)), qkv.new_empty((qkv.shape[0], hkv * D))
        RP._OPS['rope_qk'] = True          # the op is declared; the kernel itself needs a GPU
    G = build_216_middle_piece()
    forms = RP.count_forms(G)
    log = {}
    RP.rope_qk_pass(G, log)
    RP.residual_addmm_pass(G, log)
    print('forms before rewriting:', forms)
    print('rewritten:', log)
    assert forms == {'rope_2_13_form': 0, 'rope_2_16_form': 2, 'residual_2_13_form': 0, 'residual_2_16_form': 2}, forms
    assert log == {'rope_qk': 2, 'residual_o_proj': 1, 'residual_down': 1}, log
    print('MATCH OK')


def test_numerics():
    if not torch.cuda.is_available():
        print('NUMERICS SKIPPED (no CUDA GPU)')
        return
    torch.manual_seed(0)
    for s in (1, 7, 512, 8192):
        qkv = torch.randn(s, 6144, device='cuda', dtype=torch.bfloat16)
        ang = torch.rand(1, s, 64, device='cuda') * 6.3
        cos = torch.cat([ang.cos(), ang.cos()], -1).to(torch.bfloat16)
        sin = torch.cat([ang.sin(), ang.sin()], -1).to(torch.bfloat16)
        q, k = torch.ops.tug.rope_qk(qkv, cos, sin, 32, 8, RP.NUM_WARPS)
        rq, rk = RP.rope_reference(qkv, cos, sin, 32, 8)
        e = max((q.float() - rq.float()).abs().max().item(), (k.float() - rk.float()).abs().max().item())
        print('tokens %5d  max |op - reference| = %.4g' % (s, e))
        assert e <= 0.0625, e          # one bf16 rounding in the op vs. per-step bf16 rounding in the reference
    print('NUMERICS OK')


if __name__ == '__main__':
    test_match()
    test_numerics()
