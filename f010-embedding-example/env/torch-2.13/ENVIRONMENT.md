# Environment (vllm-0.31.0)

Everything that has to be installed before the code in this repository can run with vLLM 0.31.0 and PyTorch 2.13.0.
This file covers the **environment only**. Measurement conditions (GPU clock, power and temperature limits, model, batch and token lengths, warm-up, repetitions) are defined separately and are not part of this file.
It belongs to the study in `../../` (README.md there).

## 1. System

| Item | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS, x86_64 |
| Python | 3.12.3 (system `/usr/bin/python3`, used through `venv`) |
| NVIDIA driver | 595.112.07 |
| CUDA | 13.0, from the Python packages in section 3; no separate CUDA installation is used |
| GPU | NVIDIA L4 in the measured runs (attention implementation: FLASH_ATTN) |

## 2. Main components

| Component | Version |
|---|---|
| vLLM | 0.31.0 |
| PyTorch | 2.13.0 (build +cu130 (the default build on PyPI)) |
| Triton | 3.7.1 |
| transformers | 5.17.0 |
| flashinfer-python | 0.7.0.post1 |

Package sources: all packages from PyPI. The list is the same as the main environment of this repository (`common/environment/vllm-0.31.0`); the start-up hook of that environment is not needed here. `wheels_sha256.txt` lists the PyPI files of these pinned versions, downloaded on 2026-12-15.

## 3. Python packages

All 199 packages, pinned. Install with `--no-deps`: the list is complete, and dependency resolution must not change any version. The SHA-256 of every wheel file used is in `wheels_sha256.txt`.

<!-- requirements:begin -->
```text
agent-detector==2.0.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.4
aiosignal==1.4.0
annotated-doc==0.0.5
annotated-types==0.8.0
anthropic==1.12.1
anyio==4.15.1
apache-tvm-ffi==0.1.11
astor==0.8.1
attrs==26.1.0
blake3==1.0.11
cachetools==7.2.1
cbor2==6.1.5
certifi==2026.7.22
cffi==2.1.1
charset-normalizer==3.5.2
click==8.5.0
cloudpickle==3.1.2
compressed-tensors==0.17.0
cryptography==50.0.2
cuda-bindings==13.4.3
cuda-core==1.2.1
cuda-pathfinder==1.8.3
cuda-python==13.4.1
cuda-tile==1.6.0
cuda-toolkit==13.0.3.0
depyf==0.20.0
detect-installer==0.2.1
dill==0.4.1
dnspython==2.9.0
docstring_parser==0.18.0
einops==0.8.2
email-validator==2.3.0
fastapi-cli==0.0.32
fastapi-cloud-cli==0.26.0
fastapi==0.136.3
fastar==0.12.0
fastsafetensors==0.4.0
filelock==4.0.12
flashinfer-python==0.7.0.post1
frozenlist==1.8.0
fsspec==2026.9.0
googleapis-common-protos==1.75.5
grpcio==1.84.0
h11==0.16.0
hf-xet==1.7.0
httpcore2==2.13.1
httpcore==1.0.9
httptools==0.8.0
httpx2==2.13.1
httpx==0.28.1
huggingface_hub==1.33.0
humming-kernels==0.1.16
idna==3.20
ijson==3.5.1
instanttensor==0.2.1
interegular==0.3.3
Jinja2==3.1.6
jiter==0.17.0
jmespath==1.1.0
jsonschema-specifications==2025.9.1
jsonschema==4.26.0
lark==1.2.2
llguidance==1.7.6
llvmlite==0.47.0
lm-format-enforcer==0.11.3
loguru==0.7.3
markdown-it-py==4.2.0
MarkupSafe==3.0.4
mcp-types==2.3.0
mcp==2.3.0
mdurl==0.1.2
mistral_common==1.12.0
ml_dtypes==0.6.0
model-hosting-container-standards==0.1.16
mpmath==1.3.0
msgspec==0.22.0
multidict==6.9.1
nccl-extensions==0.1.0
nccl4py==0.6.0
networkx==3.7
ninja==1.13.2
numba==0.65.0
numpy==2.3.5
nvidia-cublas==13.1.1.3
nvidia-cuda-cccl==13.3.4.3.1
nvidia-cuda-crt==13.4.92
nvidia-cuda-cupti==13.0.85
nvidia-cuda-nvcc==13.4.92
nvidia-cuda-nvdisasm==13.4.92
nvidia-cuda-nvrtc==13.0.88
nvidia-cuda-runtime==13.0.96
nvidia-cudnn-cu13==9.20.0.48
nvidia-cudnn-frontend==1.31.0
nvidia-cufft==12.0.0.61
nvidia-cufile==1.15.1.6
nvidia-curand==10.4.0.35
nvidia-cusolver==12.0.4.66
nvidia-cusparse==12.6.3.3
nvidia-cusparselt-cu13==0.8.1
nvidia-cutlass-dsl-libs-base==4.7.1
nvidia-cutlass-dsl-libs-core==4.7.1
nvidia-cutlass-dsl-libs-cu12==4.7.1
nvidia-cutlass-dsl-libs-cu13==4.7.1
nvidia-cutlass-dsl==4.7.1
nvidia-ml-py==13.615.71
nvidia-nccl-cu13==2.29.7
nvidia-nvjitlink==13.4.92
nvidia-nvshmem-cu13==3.4.5
nvidia-nvtx==13.0.85
nvidia-nvvm==13.4.92
nvtx==0.2.15
openai==3.26.1
opencv-python-headless==5.0.0.93
opentelemetry-api==1.45.1
opentelemetry-exporter-http-transport==0.66b1
opentelemetry-exporter-otlp-common==0.66b1
opentelemetry-exporter-otlp-proto-common==1.45.1
opentelemetry-exporter-otlp-proto-grpc==1.45.1
opentelemetry-exporter-otlp-proto-http==1.45.1
opentelemetry-exporter-otlp==1.45.1
opentelemetry-proto==1.45.1
opentelemetry-sdk==1.45.1
opentelemetry-semantic-conventions-ai==0.5.1
opentelemetry-semantic-conventions==0.66b1
oss-harmony==0.0.11
outlines_core==0.2.14
packaging==26.3
partial-json-parser==0.2.1.1.post7
pillow==12.3.0
prometheus-fastapi-instrumentator==8.1.0
prometheus_client==0.26.0
propcache==0.5.4
protobuf==7.36.2
psutil==7.2.2
py-cpuinfo==9.0.0
pybase64==1.5.1
pycountry==26.2.16
pycparser==3.1
pydantic-extra-types==2.11.1
pydantic-settings==2.15.0
pydantic==2.14.0
pydantic_core==2.50.0
Pygments==2.21.0
PyJWT==2.15.1
pynvvideocodec==2.0.4
python-dotenv==1.2.4
python-json-logger==4.2.0
python-multipart==0.0.32
PyYAML==6.0.3
pyzmq==27.2.0
quack-kernels==0.6.5
referencing==0.37.0
regex==2026.9.29
requests==2.34.2
rich-toolkit==0.20.6
rich==15.0.0
rignore==0.8.1
rpds-py==2026.9.1
safetensors==0.8.0
sentencepiece==0.2.2
sentry-sdk==2.71.0
setproctitle==1.3.8
setuptools==80.10.2
shellingham==1.5.4
six==1.17.0
sniffio==1.3.1
sse-starlette==3.5.0
starlette==1.7.0
supervisor==4.3.0
sympy==1.14.0
tabulate==0.10.0
tiktoken==0.14.0
tilelang==0.1.12
tokenizers==0.23.2
tokenspeed-mla==0.1.8
tokenspeed-triton==3.8.10.post20260920
torch==2.13.0
torch_c_dlpack_ext==0.1.5
torchaudio==2.11.0
torchcodec==0.17.0
torchvision==0.28.0
tqdm==4.70.1
transformers==5.17.0
triton==3.7.1
truststore==0.10.4
typer==0.27.3
typing-inspection==0.4.4
typing_extensions==4.16.0
urllib3==2.8.0
uvicorn==0.54.0
uvloop==0.23.0
vllm==0.31.0
watchfiles==1.3.0
websockets==17.2
xgrammar==0.2.7
yarl==1.25.1
z3-solver==4.15.4.0
```
<!-- requirements:end -->

## 4. Installation

Install the NVIDIA driver of section 1 first and confirm it with `nvidia-smi`. Then run the following in the directory that contains this file. `VENV` can be any path you can write to.

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv
export VENV="$HOME/vllm-0.31.0"
/usr/bin/python3 -m venv "$VENV"
sed -n '/^<!-- requirements:begin/,/^<!-- requirements:end/p' ENVIRONMENT.md | grep '==' > requirements.txt
"$VENV/bin/python" -m pip install --no-deps -r requirements.txt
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
| `TORCHINDUCTOR_COMPILE_THREADS` | `1` | compile in a single thread |
| `VLLM_ENABLE_V1_MULTIPROCESSING` | `0` | run the engine in the same process (needed by `../../code/f010_hook.py`) |

```bash
cat > env.sh <<'EOF'
export VENV="${VENV:-$HOME/vllm-0.31.0}"
export CUDA_HOME="$VENV/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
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

Expected from the fourth line: `2.13.0+cu130 13.0 3.7.1 0.31.0`.
