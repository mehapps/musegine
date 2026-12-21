# syntax=docker/dockerfile:1
# musegine runtime image: Python + the GPU venv's packages + the CUDA extension built here (AOT, sm_120a). The engine's
# Python code is NOT baked in: compose mounts the repo read-only at /app, so Python changes need a restart, not a
# rebuild. Kernel (csrc) changes need a rebuild: the image records the sha of the csrc it built (CSRC_SHA) and
# musegine_ext refuses to load against a mounted tree with other csrc (the container fails its healthcheck).
# Build from the repo root (context = repo root; deploy/Dockerfile.dockerignore keeps it to the build inputs):
#   docker build -t musegine:local -f deploy/Dockerfile .
# Needs network once: ~6 GB of torch cu132 / NVIDIA wheels + ~0.4 GB pip CUDA toolkit, then the nvcc build of csrc/.
# CPU smoke test (no GPU): docker run --rm -e CUDA_VISIBLE_DEVICES= -v "$PWD:/app:ro" musegine:local python -c "import server"
#
# Why build in the image (not ship the host's .so): the .so must match the image's torch ABI (2.15.0+cu132) and
# Python (3.13); the dev box links it against a CPU torch plus extracted cu132 libs. The toolkit is the same pip CUDA
# 13.2 the dev box uses (csrc/toolchain.py), installed in the build stage only. CUTLASS (third_party/cutlass) is not
# copied: no csrc file includes it (the GEMMs are hand-written), so it isn't a build input.
# No CUDA base image: the torch cu132 wheels bring the CUDA runtime; libcuda comes from the NVIDIA container runtime.
ARG PY=python:3.13.18-slim-trixie

FROM ${PY} AS base
COPY deploy/requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu132 -r /tmp/requirements.lock \
 && rm /tmp/requirements.lock \
 && python -c "import torch, xgrammar, starlette, uvicorn, tokenizers, PIL, pypdfium2, torchvision; \
assert torch.__version__ == '2.15.0+cu132' and torch.version.cuda.startswith('13.2'), torch.__version__"

FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --target /opt/cuda-13.2 nvidia-cuda-nvcc==13.2.86 nvidia-cuda-runtime==13.2.86 \
    nvidia-cuda-cccl==13.2.86 nvidia-cuda-crt==13.2.86 nvidia-nvvm==13.2.86
ENV CUDA_HOME=/opt/cuda-13.2/nvidia/cu13 TORCH_CUDA_ARCH_LIST=12.0a
WORKDIR /src
COPY setup.py ./
COPY csrc csrc
COPY musegine_ext/__init__.py musegine_ext/
RUN python setup.py build_ext --inplace \
 && mkdir -p /opt/musegine_ext \
 && cp musegine_ext/_C*.so /opt/musegine_ext/_C.so \
 && python -c "import sys; sys.path.insert(0, 'csrc'); import toolchain; print(toolchain.sources_sha())" \
    > /opt/musegine_ext/CSRC_SHA

FROM base
# ffmpeg / ffprobe: video input (media.py)
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/musegine_ext /opt/musegine_ext
ENV MG_EXT_SO=/opt/musegine_ext/_C.so PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
EXPOSE 30000
CMD ["python", "server.py"]
