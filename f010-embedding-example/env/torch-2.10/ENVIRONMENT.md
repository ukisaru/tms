# Environment (vllm-0.19.0)

Everything that has to be installed before the code in this repository can run with vLLM 0.19.0 and PyTorch 2.10.0.
This file covers the **environment only**. Measurement conditions (GPU clock, power and temperature limits, model, batch and token lengths, warm-up, repetitions) are defined separately and are not part of this file.
It belongs to the study in `../../` (README.md there).

## 1. System

| Item | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS, x86_64 |
| Python | 3.12.3 (system `/usr/bin/python3`, used through `venv`) |
| NVIDIA driver | 595.112.07 |
| CUDA | 12.8, from the Python packages in section 3; no separate CUDA installation is used |
| GPU | NVIDIA L4 in the measured runs (attention implementation: FLASH_ATTN) |

## 2. Main components

| Component | Version |
|---|---|
| vLLM | 0.19.0 |
| PyTorch | 2.10.0 (build +cu128 (the default build on PyPI)) |
| Triton | 3.6.0 |
| transformers | 4.57.6 |
| flashinfer-python | 0.6.6 |

Package sources: all packages from PyPI.

## 3. Python packages

All 175 packages, pinned. Install with `--no-deps`: the list is complete, and dependency resolution must not change any version. The SHA-256 of every wheel file used is in `wheels_sha256.txt`.

<!-- requirements:begin -->
```text
agent-detector==2.0.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-doc==0.0.7
annotated-types==0.8.0
anthropic==2.17.0
anyio==4.16.0
apache-tvm-ffi==0.1.16
astor==0.8.1
attrs==26.1.0
blake3==1.0.12
cachetools==8.0.5
cbor2==6.3.0
certifi==2026.11.20
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
compressed-tensors==0.14.0.1
cuda-bindings==12.9.4
cuda-pathfinder==1.9.1
depyf==0.20.0
detect-installer==0.2.1
dill==0.4.1
diskcache==5.6.3
dnspython==2.9.2
docstring_parser==0.18.0
einops==0.8.2
email-validator==2.4.0
fastapi-cli==0.0.34
fastapi-cloud-cli==0.29.0
fastapi==0.165.2
fastar==0.12.0
filelock==4.3.3
flashinfer-cubin==0.6.6
flashinfer-python==0.6.6
frozenlist==1.8.0
fsspec==2026.9.0
gguf==0.19.0
googleapis-common-protos==1.76.0
grpcio==1.86.0
h11==0.16.0
hf-xet==1.8.0
httpcore2==2.18.0
httpcore==1.0.9
httptools==0.9.0
httpx-sse==0.4.3
httpx2==2.18.0
httpx==0.29.0
huggingface_hub==0.36.2
idna==3.21
ijson==3.6.0
interegular==0.3.3
Jinja2==3.1.6
jiter==0.19.0
jmespath==1.1.0
jsonschema-specifications==2025.9.1
jsonschema==4.26.0
lark==1.2.2
llguidance==1.3.0
llvmlite==0.44.0
lm-format-enforcer==0.11.3
loguru==0.8.0
markdown-it-py==4.3.0
MarkupSafe==3.0.4
mcp==1.10.1
mdurl==0.1.2
mistral_common==1.13.1
model-hosting-container-standards==0.1.16
mpmath==1.3.0
msgspec==0.23.0
multidict==7.2.1
networkx==3.7
ninja==1.13.2
numba==0.61.2
numpy==2.2.6
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.10.2.21
nvidia-cudnn-frontend==1.18.0
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-cutlass-dsl-libs-base==4.9.0
nvidia-cutlass-dsl-libs-core==4.9.0
nvidia-cutlass-dsl-libs-cu12==4.9.0
nvidia-cutlass-dsl==4.9.0
nvidia-ml-py==13.615.71
nvidia-nccl-cu12==2.27.5
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.8.90
openai-harmony==0.0.8
openai==3.65.0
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
outlines_core==0.2.11
packaging==26.4
partial-json-parser==0.2.1.1.post7
pillow==13.0.0
prometheus-fastapi-instrumentator==8.1.0
prometheus_client==0.26.0
propcache==0.5.4
protobuf==7.36.2
psutil==7.2.2
py-cpuinfo==9.0.0
pybase64==1.5.2
pycountry==26.2.16
pydantic-extra-types==2.11.1
pydantic-settings==2.16.4
pydantic==2.14.4
pydantic_core==2.50.5
Pygments==2.21.0
python-dotenv==1.2.4
python-json-logger==4.2.0
python-multipart==0.0.34
PyYAML==6.0.4
pyzmq==27.3.0
quack-kernels==0.6.5
referencing==0.37.0
regex==2026.12.6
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
tokenizers==0.22.2
torch==2.10.0
torch_c_dlpack_ext==0.1.5
torchaudio==2.10.0
torchvision==0.25.0
tqdm==4.70.1
transformers==4.57.6
triton==3.6.0
truststore==0.10.5
typer==0.29.3
typing-inspection==0.4.5
typing_extensions==4.16.0
urllib3==2.8.0
uvicorn==0.55.0
uvloop==0.23.0
vllm==0.19.0
watchfiles==1.3.0
websockets==17.4
xgrammar==0.2.9
yarl==1.25.1
```
<!-- requirements:end -->

## 4. Installation

Install the NVIDIA driver of section 1 first and confirm it with `nvidia-smi`. Then run the following in the directory that contains this file. `VENV` can be any path you can write to.

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv
export VENV="$HOME/vllm-0.19.0"
/usr/bin/python3 -m venv "$VENV"
sed -n '/^<!-- requirements:begin/,/^<!-- requirements:end/p' ENVIRONMENT.md | grep '==' > requirements.txt
"$VENV/bin/python" -m pip install --no-deps -r requirements.txt
```

## 5. Environment variables

| Variable | Value | Purpose |
|---|---|---|
| `CUDA_HOME` | `$VENV/lib/python3.12/site-packages/nvidia/cuda_runtime` | CUDA from the Python packages |
| `PATH` | `$VENV/bin:$PATH` | |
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
export VENV="${VENV:-$HOME/vllm-0.19.0}"
export CUDA_HOME="$VENV/lib/python3.12/site-packages/nvidia/cuda_runtime"
export PATH="$VENV/bin:$PATH"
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

Expected from the fourth line: `2.10.0+cu128 12.8 3.6.0 0.19.0`.
