# Environment (vllm-0.35.0)

Everything that has to be installed before the code in this repository can run with vLLM 0.35.0 and PyTorch 2.16.0.
This file covers the **environment only**. Measurement conditions (GPU clock, power and temperature limits, model, batch and token lengths, warm-up, repetitions) are defined separately and are not part of this file.
It belongs to the study in `../../` (README.md there).

## 1. System

| Item | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS, x86_64 |
| Python | 3.12.3 (system `/usr/bin/python3`, used through `venv`) |
| NVIDIA driver | 595.112.07 |
| CUDA | 13.2, from the Python packages in section 3; no separate CUDA installation is used |
| GPU | NVIDIA L4 in the measured runs (attention implementation: FLASH_ATTN) |

## 2. Main components

| Component | Version |
|---|---|
| vLLM | 0.35.0 |
| PyTorch | 2.16.0 (build +cu132 (release candidate from the PyTorch test index)) |
| Triton | 3.9.0 |
| transformers | 5.25.1 |
| flashinfer-python | 0.7.6.post1 |

Package sources: `torch` and `triton` from the PyTorch test index for CUDA 13.2 (<https://download.pytorch.org/whl/test/cu132>, release candidate), `torchcodec` from the PyTorch index for CUDA 13.0 (<https://download.pytorch.org/whl/cu130>), all others from PyPI only (the PyTorch indexes also carry `+cu132` builds of `torchaudio` and `torchvision`, which are not the ones used; section 4 therefore installs in three steps). The release-candidate files on the test index were replaced after we downloaded them; `wheels_sha256.txt` identifies the exact files used, and a later candidate or the final release may differ.

## 3. Python packages

All 200 packages, pinned. Install with `--no-deps`: the list is complete, and dependency resolution must not change any version. The SHA-256 of every wheel file used is in `wheels_sha256.txt`.

<!-- requirements:begin -->
```text
agent-detector==2.0.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-doc==0.0.7
annotated-types==0.8.0
anthropic==2.19.0
anyio==4.16.0
apache-tvm-ffi==0.1.11
astor==0.8.1
attrs==26.1.0
blake3==1.0.12
cachetools==8.0.5
cbor2==6.3.0
certifi==2026.11.20
cffi==2.1.1
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
compressed-tensors==0.20.1
cryptography==51.0.1
cuda-bindings==13.5.1
cuda-core==1.3.1
cuda-pathfinder==1.9.1
cuda-python==13.5.1
cuda-tile==1.8.1
cuda-toolkit==13.2.2
depyf==0.20.0
detect-installer==0.2.1
dill==0.4.1
dnspython==2.9.2
docstring_parser==0.18.0
einops==0.8.2
email-validator==2.4.0
fastapi-cli==0.0.34
fastapi-cloud-cli==0.29.1
fastapi==0.136.3
fastar==0.12.0
fastsafetensors==0.5.0
filelock==4.4.2
flashinfer-python==0.7.6.post1
frozenlist==1.8.0
fsspec==2026.9.0
googleapis-common-protos==1.76.0
grpcio==1.86.0
h11==0.16.0
hf-xet==1.8.2
httpcore2==2.18.1
httpcore==1.0.9
httptools==0.9.0
httpx2==2.18.1
httpx==0.29.0
huggingface_hub==2.6.0
humming-kernels==0.1.20
idna==3.21
ijson==3.6.0
instanttensor==0.2.3
Jinja2==3.1.6
jiter==0.19.0
jmespath==1.1.0
jsonschema-specifications==2025.9.1
jsonschema==4.26.0
kernels==0.19.1
lark==1.2.2
llguidance==1.7.6
llvmlite==0.47.0
loguru==0.8.0
markdown-it-py==4.3.0
MarkupSafe==3.0.4
mcp-types==2.3.0
mcp==2.3.0
mdurl==0.1.2
mistral_common==1.13.1
ml_dtypes==0.7.0
model-hosting-container-standards==0.1.16
mpmath==1.3.0
msgspec==0.23.0
multidict==7.2.1
nccl-extensions==0.3.0
nccl4py==0.7.0
networkx==3.7
ninja==1.13.2
numba==0.65.0
numpy==2.3.5
nvidia-cublas==13.4.3.11
nvidia-cuda-cccl==13.3.5.0.6
nvidia-cuda-crt==13.0.88
nvidia-cuda-cupti==13.2.86
nvidia-cuda-nvcc==13.0.88
nvidia-cuda-nvrtc==13.2.86
nvidia-cuda-runtime==13.2.86
nvidia-cudnn-cu13==9.28.1.4
nvidia-cudnn-frontend==1.34.0
nvidia-cufft==12.2.0.57
nvidia-cufile==1.17.1.22
nvidia-curand==10.4.0.35
nvidia-cusolver==12.2.0.11
nvidia-cusparse==12.7.10.12
nvidia-cusparselt-cu13==0.8.1.post1
nvidia-cutlass-dsl-libs-base==4.8.0
nvidia-cutlass-dsl-libs-core==4.8.0
nvidia-cutlass-dsl-libs-cu12==4.8.0
nvidia-cutlass-dsl-libs-cu13==4.8.0
nvidia-cutlass-dsl==4.8.0
nvidia-ml-py==13.615.71
nvidia-nccl-cu13==2.32.3
nvidia-nvjitlink==13.5.79
nvidia-nvshmem-cu13==3.8.0
nvidia-nvtx==13.2.86
nvidia-nvvm==13.0.88
nvtx==0.2.15
openai==3.66.0
opencv-python-headless==5.1.0.95
opentelemetry-api==1.46.1
opentelemetry-exporter-http-transport==0.67b1
opentelemetry-exporter-otlp-common==0.67b1
opentelemetry-exporter-otlp-proto-common==1.46.1
opentelemetry-exporter-otlp-proto-grpc==1.46.1
opentelemetry-exporter-otlp-proto-http==1.46.1
opentelemetry-exporter-otlp==1.46.1
opentelemetry-proto==1.46.1
opentelemetry-sdk==1.46.1
opentelemetry-semantic-conventions-ai==0.5.1
opentelemetry-semantic-conventions==0.67b1
orjson==3.13.0
oss-harmony==0.0.12
outlines_core==0.2.14
packaging==26.4
partial-json-parser==0.2.1.1.post7
pillow==13.0.0
portalocker==4.4.2
prometheus-fastapi-instrumentator==8.1.1
prometheus_client==0.26.0
propcache==0.5.4
protobuf==7.37.0
psutil==7.2.2
py-cpuinfo==9.0.0
pybase64==1.5.2
pycountry==26.2.16
pycparser==3.12
pydantic-extra-types==2.11.1
pydantic-settings==2.16.4
pydantic==2.14.4
pydantic_core==2.50.5
Pygments==2.21.0
PyJWT==2.15.1
pynvvideocodec==2.2.4
python-dotenv==1.2.4
python-json-logger==4.2.0
python-multipart==0.0.34
PyYAML==6.0.4
pyzmq==27.3.0
quack-kernels==0.6.5
referencing==0.37.0
regex==2026.12.8
requests==2.34.2
rich-toolkit==0.20.6
rich==15.0.0
rignore==0.8.1
rpds-py==2026.9.1
safetensors==0.8.0
sentencepiece==0.2.3
sentry-sdk==3.0.2
setproctitle==1.3.8
setuptools==80.10.2
shellingham==1.5.4
six==1.17.0
sniffio==1.3.1
sse-starlette==3.7.1
starlette==1.10.0
supervisor==4.3.0
sympy==1.14.0
tabulate==0.10.0
tiktoken==0.14.0
tilelang==0.1.12
tokenizers==0.23.3
tokenspeed-mla==2.0.3
tokenspeed-triton==3.9.10.post20261028
tomlkit==0.15.3
torch==2.16.0+cu132
torch_c_dlpack_ext==0.1.5
torchaudio==2.11.1
torchcodec==1.0.0+cu130
torchvision==0.29.2
tqdm==4.70.1
transformers==5.25.1
triton==3.9.0
truststore==0.10.5
typer==0.29.3
typing-inspection==0.4.5
typing_extensions==4.16.0
urllib3==2.8.0
uvicorn==0.56.0
uvloop==0.24.0
vllm==0.35.0
watchfiles==1.3.0
websockets==17.4
xgrammar==0.2.9
yarl==1.25.1
z3-solver==4.15.4.0
```
<!-- requirements:end -->

## 4. Installation

`vllm==0.35.0` declares `torch==2.14.0`. The measured environment installs PyTorch 2.16.0 on purpose, so `--no-deps` is required; without it pip stops with ResolutionImpossible.

Install the NVIDIA driver of section 1 first and confirm it with `nvidia-smi`. Then run the following in the directory that contains this file. `VENV` can be any path you can write to.

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv
export VENV="$HOME/vllm-0.35.0"
/usr/bin/python3 -m venv "$VENV"
sed -n '/^<!-- requirements:begin/,/^<!-- requirements:end/p' ENVIRONMENT.md | grep '==' > requirements.txt
grep -v -E '^(torch|triton|torchcodec)==' requirements.txt > requirements_pypi.txt
"$VENV/bin/python" -m pip install --no-deps torch==2.16.0+cu132 triton==3.9.0 --index-url https://download.pytorch.org/whl/test/cu132
"$VENV/bin/python" -m pip install --no-deps torchcodec==1.0.0+cu130 --index-url https://download.pytorch.org/whl/cu130
"$VENV/bin/python" -m pip install --no-deps -r requirements_pypi.txt --index-url https://pypi.org/simple
```

## 5. Environment variables

| Variable | Value | Purpose |
|---|---|---|
| `CUDA_HOME` | `$VENV/lib/python3.12/site-packages/nvidia/cu13` | CUDA from the Python packages |
| `PATH` | `$VENV/bin:$CUDA_HOME/bin:$PATH` | |
| `VLLM_USE_FLASHINFER_SAMPLER` | `0` | use the vLLM sampler, not the FlashInfer one |
| `HF_HUB_OFFLINE` | `1` | no network access at run time (the model must already be on disk) |
| `VLLM_NO_USAGE_STATS` | `1` | no telemetry |
| `DO_NOT_TRACK` | `1` | no telemetry |
| `VLLM_DISABLE_COMPILE_CACHE` | `1` | always compile, never reuse a cached compilation |
| `VLLM_ALLOW_INSECURE_SERIALIZATION` | `1` | allow passing Python objects to the engine worker |
| `NCCL_CUMEM_ENABLE` | `0` | used in the measured runs |
| `NCCL_BUFFSIZE` | `1048576` | used in the measured runs |
| `NCCL_MAX_NCHANNELS` | `2` | used in the measured runs |
| `TORCHINDUCTOR_COMPILE_THREADS` | `1` | compile in a single thread |
| `VLLM_ENABLE_V1_MULTIPROCESSING` | `0` | run the engine in the same process (needed by `../../code/f010_hook.py`) |

```bash
cat > env.sh <<'EOF'
export VENV="${VENV:-$HOME/vllm-0.35.0}"
export CUDA_HOME="$VENV/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export NCCL_CUMEM_ENABLE=0
export NCCL_BUFFSIZE=1048576
export NCCL_MAX_NCHANNELS=2
export TORCHINDUCTOR_COMPILE_THREADS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
EOF
. ./env.sh
```

## 6. Check

```bash
. /etc/os-release && echo "$PRETTY_NAME"
"$VENV/bin/python" -V
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
"$VENV/bin/python" -c "import torch, triton, vllm; print(torch.__version__, torch.version.cuda, triton.__version__, vllm.__version__)"
"$VENV/bin/python" -m pip freeze | sort -f | diff <(sort -f requirements.txt) - && echo "packages: OK"
```

Expected from the fourth line: `2.16.0+cu132 13.2 3.9.0 0.35.0`.
