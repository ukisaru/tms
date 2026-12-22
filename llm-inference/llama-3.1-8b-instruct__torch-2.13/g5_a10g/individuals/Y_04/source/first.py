from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._C._dynamo.guards import copy_if_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# Topologically Sorted Source Nodes: [long], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   long => convert_element_type
# Graph fragment:
#   %arg0_1 : Tensor "i32[s72][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convert_element_type : Tensor "i64[s72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg0_1, torch.int64), kwargs = {})
#   return %convert_element_type
triton_poi_fused__to_copy_0 = async_compile.triton('triton_poi_fused__to_copy_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.cached_autotune(None, [triton.Config({"XBLOCK": 256}, num_warps=1, num_stages=1), triton.Config({'XBLOCK': 128}, num_warps=1, num_stages=1), triton.Config({'XBLOCK': 128}, num_warps=2, num_stages=1), triton.Config({'XBLOCK': 128}, num_warps=4, num_stages=1), triton.Config({'XBLOCK': 256}, num_warps=2, num_stages=1), triton.Config({'XBLOCK': 256}, num_warps=4, num_stages=1), triton.Config({'XBLOCK': 256}, num_warps=8, num_stages=1), triton.Config({'XBLOCK': 512}, num_warps=2, num_stages=1), triton.Config({'XBLOCK': 512}, num_warps=4, num_stages=1), triton.Config({'XBLOCK': 512}, num_warps=8, num_stages=1), triton.Config({'XBLOCK': 1024}, num_warps=4, num_stages=1), triton.Config({'XBLOCK': 1024}, num_warps=8, num_stages=1), triton.Config({'XBLOCK': 2048}, num_warps=8, num_stages=1)], heuristic_type=triton_heuristics.HeuristicType.POINTWISE, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i32', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=80, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 163840}, 'kernel_num_gb': 9.8304e-05, 'kernel_flop': 0, 'backend_hash': '5AC87545237B69B99BDD038D5349F4899684E13C8CDB69786C27F9D868C0C0F6', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_poi_fused__to_copy_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.int64)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1 = args
        args.clear()
        s72 = arg1_1
        s80 = s72
        assert_size_stride(arg0_1, (s72, ), (1, ), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            pool0 = empty_strided_cuda((s72, 4096), (4096, 1), torch.bfloat16)
            buf0 = alloc_from_pool(pool0, 0, torch.int64, (s72, ), (1, ))
            # Topologically Sorted Source Nodes: [long], Original ATen: [aten._to_copy]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(arg0_1, buf0, s72, stream=raw_stream0)
            del arg0_1
            assert_size_stride(arg2_1, (128256, 4096), (4096, 1), 'input')
            assert_size_stride(arg3_1, (4096, ), (1, ), 'input')
            arg2_1 = copy_if_misaligned(arg2_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            # Topologically Sorted Source Nodes: [long], Original ATen: [aten._to_copy]
            buf1 = torch.ops.g5.embed_rmsnorm_cfg.default(buf0, arg2_1, arg3_1, 1e-05, 8, 1)
            del arg2_1
            del arg3_1
            buf2 = buf1[0]
            assert_size_stride(buf2, (s72, 4096), (4096, 1), 'torch.ops.g5.embed_rmsnorm_cfg.default')
            assert_alignment(buf2, 16, 'torch.ops.g5.embed_rmsnorm_cfg.default')
            buf3 = buf1[1]
            assert_size_stride(buf3, (s72, 4096), (4096, 1), 'torch.ops.g5.embed_rmsnorm_cfg.default')
            assert_alignment(buf3, 16, 'torch.ops.g5.embed_rmsnorm_cfg.default')
            del buf1
            assert_size_stride(arg4_1, (6144, 4096), (4096, 1), 'input')
            arg4_1 = copy_if_misaligned(arg4_1)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            buf4 = torch.ops.g5.mm_skinny_p_fs.default(buf3, arg4_1, 16, '{"max_split": 1, "occ": 1, "partition": "exact_fill"}', '{"site": 0, "v": "last_cta_fixup", "w": "default"}')
            del arg4_1
            del buf3
            buf5 = buf4
            assert_size_stride(buf5, (s72, 6144), (6144, 1), 'torch.ops.g5.mm_skinny_p_fs.default')
            assert_alignment(buf5, 16, 'torch.ops.g5.mm_skinny_p_fs.default')
            del buf4
            assert_size_stride(arg5_1, (s72, ), (1, ), 'input')
            assert_size_stride(arg6_1, (131072, 128), (128, 1), 'input')
            arg5_1 = copy_if_misaligned(arg5_1)
            arg6_1 = copy_if_misaligned(arg6_1)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            buf6 = torch.ops.g5.rope_qk_tok.default(buf5, arg5_1, arg6_1, 4)
            del arg5_1
            del arg6_1
            buf7 = buf6[0]
            assert_size_stride(buf7, (s72, 4096), (4096, 1), 'torch.ops.g5.rope_qk_tok.default')
            assert_alignment(buf7, 16, 'torch.ops.g5.rope_qk_tok.default')
            buf8 = buf6[1]
            assert_size_stride(buf8, (s72, 1024), (1024, 1), 'torch.ops.g5.rope_qk_tok.default')
            assert_alignment(buf8, 16, 'torch.ops.g5.rope_qk_tok.default')
            del buf6
            buf9 = alloc_from_pool(pool0, 0, torch.bfloat16, (s72, 4096), (4096, 1))
        return (reinterpret_tensor(buf8, (s72, 8, 128), (1024, 128, 1), 0), reinterpret_tensor(buf5, (s72, 8, 128), (6144, 128, 1), 5120), reinterpret_tensor(buf7, (s72, 32, 128), (4096, 128, 1), 0), reinterpret_tensor(buf9, (s72, 32, 128), (4096, 128, 1), 0), buf2, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.int32)
    arg1_1 = 8192
    arg2_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg3_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg4_1 = rand_strided((6144, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg5_1 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg6_1 = rand_strided((131072, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
