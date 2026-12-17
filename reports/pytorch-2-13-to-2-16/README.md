# A version change broke two graph rewrites; re-targeting them to the new graph

NVIDIA A10G (AWS g5) · Llama 3.1 8B Instruct · **PyTorch 2.13 + vLLM 0.31.0 → PyTorch 2.16 + vLLM 0.35.0**

Report: https://tugw.jp/reports/pytorch-2-13-to-2-16/

This folder holds what a third party needs to check the graph change and to run a controlled experiment with the two
re-targeted rewrites. It does not contain the search that found these rewrites or the tuned configurations of the report;
the numbers for those configurations in the report come from that search's own measurements and are not reproduced here.

## 1. What changed in the graph

Post-grad FX graphs of stock vLLM (no rewrites), three compiled pieces each:
[fx/torch-2.13_vllm-0.31.0_post_grad.txt](fx/torch-2.13_vllm-0.31.0_post_grad.txt) and
[fx/torch-2.16_vllm-0.35.0_post_grad.txt](fx/torch-2.16_vllm-0.35.0_post_grad.txt).

| | PyTorch 2.13 + vLLM 0.31.0 | PyTorch 2.16 + vLLM 0.35.0 |
|---|---|---|
| Model code that was traced (the `# File:` lines) | vLLM `models/llama.py`, `layers/rotary_embedding/` | Transformers `models/llama/modeling_llama.py` (`apply_rotary_pos_emb`, `rotate_half`) through vLLM `models/transformers/` |
| Rotary embedding | cos/sin taken from `cos_sin_cache` with `index_select` (2 places) | `cos`, `sin` are graph inputs; q and k each `reshape → permute → x·cos + cat(−x2, x1)·sin` (`index_select`: 0) |
| Residual add after o_proj and down | `add(residual, convert_element_type(mm, fp32))` (4 places) | `add(residual, reshape(mm))` in bf16 (fp32 form: 0) |

The rewrites were written for the left column. On the right they find nothing to change and raise no error.
Which part of the change comes from PyTorch and which from vLLM was not separated, but the `# File:` lines show that in
this environment vLLM 0.35.0 traced Llama through the Transformers model code, while vLLM 0.31.0 traced its own.

To capture the graphs yourself, run [code/dump_fx.py](code/dump_fx.py) once in each environment (section 4).

## 2. The two rewrites, re-targeted to the 2.16 / 0.35.0 graph

[code/retarget_passes.py](code/retarget_passes.py), plain `torch.fx`, no vLLM dependency.

| Rewrite | Matches (2.16 form) | Replaced with |
|---|---|---|
| Rotary q and k in one kernel | `mm(qkv) → split_with_sizes → (reshape → permute → x·cos + cat(−x2, x1)·sin → permute → reshape)` for q and for k | `tug::rope_qk`: one Triton program per token rotates all q and k heads, reads cos/sin once, computes in fp32 and rounds once |
| Residual add in the GEMM epilogue | `add(residual, reshape(mm(A, Wᵀ)))` with the residual a graph input (o_proj), and the following `add(sum, reshape(mm(A, Wᵀ)))` (down) | `addmm(residual, A, Wᵀ)` |

`count_forms()` counts the places in the 2.13 form and in the 2.16 form in each compiled graph, before rewriting, so
every run records which form the graph had.

[code/retarget_hook.py](code/retarget_hook.py) runs the passes in vLLM: it adds one pass to Inductor's post-grad custom
passes, after vLLM's own pass manager. `install(apply=False)` keeps the same slot and the same counting but rewrites nothing.

## 3. Check the rewrites without vLLM

```bash
cd code
python test_rewrites.py
```

1. Match (CPU is enough): builds one middle piece in the 2.16 form with Llama 3.1 8B shapes and fake tensors. Expected:
   forms before rewriting `rope_2_16_form 2, residual_2_16_form 2, rope_2_13_form 0, residual_2_13_form 0`, then
   `rope_qk 2, residual_o_proj 1, residual_down 1`, `MATCH OK`.
2. Numerics (CUDA GPU): `tug::rope_qk` against the same computation in plain PyTorch, 1 to 8,192 tokens. Expected `NUMERICS OK`.

## 4. Run the controlled experiment

Stock vLLM and vLLM with the two rewrites, in separate processes, the same settings, the same requests, caches off.

1. Environment: PyTorch 2.16.0+cu132, Triton 3.9.0, vLLM 0.35.0, transformers 5.25.1. Install guide:
   [../../upstream/pytorch/embedding-autotune-copy/env/torch-2.16/ENVIRONMENT.md](../../upstream/pytorch/embedding-autotune-copy/env/torch-2.16/ENVIRONMENT.md).
   The measured environment: [../../upstream/common/g5-a10g/env/torch-2.16_vllm-0.35.0/](../../upstream/common/g5-a10g/env/torch-2.16_vllm-0.35.0/) (`collect_env.txt`,
   `requirements.txt`, `wheels_sha256.txt`, `pip_freeze.txt`). For the 2.13 side (graph capture only):
   [../../upstream/pytorch/embedding-autotune-copy/env/torch-2.13/ENVIRONMENT.md](../../upstream/pytorch/embedding-autotune-copy/env/torch-2.13/ENVIRONMENT.md) and
   [../../upstream/common/g5-a10g/env/torch-2.13_vllm-0.31.0/](../../upstream/common/g5-a10g/env/torch-2.13_vllm-0.31.0/).
2. Model: `meta-llama/Llama-3.1-8B-Instruct` from Hugging Face (gated; download it with your own account). Checksums:
   [../../upstream/pytorch/embedding-autotune-copy/model_sha256.txt](../../upstream/pytorch/embedding-autotune-copy/model_sha256.txt).
3. GPU: one NVIDIA A10G (AWS g5.4xlarge). Lock the clock:

   ```bash
   sudo nvidia-smi -pm 1
   sudo nvidia-smi -lgc 1590,1590
   ```
4. Run:

   ```bash
   cd code
   python run_retarget.py compare --model /path/to/Llama-3.1-8B-Instruct --requests 143 --repeats 3 --out ../results_mine
   ```

   143 requests of 2,048 token ids drawn with `random.Random(0)` from `[100, 30000)`, 64 output tokens each (greedy,
   `ignore_eos=True`). Each run starts the engine, makes 1 warm-up and 3 timed generations, then one generation of 1 token
   with log-probabilities. Stock and rewrites alternate; `--repeats N` runs N pairs.

   `results_mine/summary.md` lists, for each mode: KV cache, maximum concurrency, start-up peak activation, the median time of
   all timed generations and its difference, the places in the 2.13 and 2.16 forms, the places rewritten, and how many first
   tokens match stock. A run of the rewrites counts as `ok` only if both rewrites applied.

## 5. Reference results

Not yet added. The match check of section 3 has been run (CPU); the GPU numerics check and the controlled experiment of section 4
have not yet been run by us with this code. Reference results will be placed in `results/` with the logs of every run.

## 6. Files

| Path | Content |
|---|---|
| `code/retarget_passes.py` | The two rewrites, the rotary Triton op, the form counter |
| `code/retarget_hook.py` | Installs the passes in vLLM's Inductor compile |
| `code/run_retarget.py` | Controlled experiment, stock vs rewrites |
| `code/test_rewrites.py` | Match and numerics checks without vLLM |
| `code/dump_fx.py` | Captures the post-grad FX graphs of stock vLLM |
| `fx/` | The captured graphs, 2.13 + 0.31.0 and 2.16 + 0.35.0 (log prefixes and install paths removed) |
| [`../../upstream/common/g5-a10g/env/`](../../upstream/common/g5-a10g/env/) | Environment records of both measured environments (shared with the upstream proposals) |
