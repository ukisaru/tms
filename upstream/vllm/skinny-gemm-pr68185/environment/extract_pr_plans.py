"""Write the PR #68185 SM89 table entries for the Llama-3.1-8B shapes to JSON.

  git clone https://github.com/Medhavin38/vllm && git -C vllm checkout ae5ef0727701ab8a63a35d80de4b03ad2e93b4ef
  python environment/extract_pr_plans.py vllm/vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py \
      environment/pr_plans_sm89_llama.json

The table file imports vLLM; this script loads it with those three imports stubbed, so vLLM need not be installed.
"""
import dataclasses
import json
import sys
import types


def _mod(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    return m


@dataclasses.dataclass(frozen=True)
class SkinnyGemmConfig:  # CuTe DSL config; not used on SM89
    m: int
    n: int
    s: int
    k_unroll: int = 1
    vector_width: int = 1
    static_k: int = 0


@dataclasses.dataclass(frozen=True)
class TritonSkinnyGemmConfig:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


for n in ["vllm", "vllm.model_executor", "vllm.model_executor.kernels", "vllm.model_executor.kernels.linear",
          "vllm.model_executor.kernels.linear.cute_dsl"]:
    _mod(n)
sk = _mod("vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm")
sk.SkinnyGemmConfig, sk.shape_dynamic_skinny_gemm = SkinnyGemmConfig, None
_mod("vllm.model_executor.kernels.linear.triton_skinny_gemm").TritonSkinnyGemmConfig = TritonSkinnyGemmConfig
_mod("vllm.platforms").current_platform = None

src, out = sys.argv[1], sys.argv[2]
g = {"__name__": "plans"}
exec(compile(open(src, encoding="utf-8").read(), src, "exec"), g)
shapes = {"qkv": (6144, 4096), "o_proj": (4096, 4096), "gate_up": (28672, 4096), "down": (4096, 14336), "lm_head": (128256, 4096)}
table = g["SM89_TRITON_SKINNY_GEMM_PLANS"]
entries = {name: {str(m): dataclasses.astuple(c) for m, c in sorted(table.get(nk, {}).items())} for name, nk in shapes.items()}
json.dump({"pr": "vllm-project/vllm#68185", "commit": "ae5ef0727701ab8a63a35d80de4b03ad2e93b4ef",
           "table": "SM89_TRITON_SKINNY_GEMM_PLANS", "config": "(block_m, block_n, block_k, num_warps, num_stages)",
           "entries": entries}, open(out, "w"), indent=1)
print({k: len(v) for k, v in entries.items()})
