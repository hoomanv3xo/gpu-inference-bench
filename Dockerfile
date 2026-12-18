# Runs every benchmark on any Linux machine with an NVIDIA GPU
# (a cloud GPU server, for example). Google Colab can't run Docker, so on
# Colab use the notebook instead.
#
# Needs the NVIDIA Container Toolkit on the host so the container can see the GPU:
#   docker build -t gpu-inference-bench .
#   docker run --rm --gpus all -v "$PWD/results:/app/results" gpu-inference-bench
#
# Extra arguments are passed to bench_llm.py, for example:
#   docker run --rm --gpus all -v "$PWD/results:/app/results" gpu-inference-bench --batch-sizes 1,8,32

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv python3-pip make git \
 && rm -rf /var/lib/apt/lists/*

# A virtual environment keeps our packages apart from the system Python.
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /app

# vLLM 0.32.0 is the last release built for CUDA 12.x drivers.
# On a host whose driver supports CUDA 13, you can build with
#   docker build --build-arg VLLM_VERSION=<newer version> .
ARG VLLM_VERSION=0.32.0
COPY requirements.txt .
RUN pip install "vllm==${VLLM_VERSION}" -r requirements.txt

COPY . .

# Build the CUDA program for several GPU generations at once:
# T4 (sm_75), A100 (sm_80), A10/RTX 30 (sm_86), L4/RTX 40 (sm_89), H100 (sm_90).
RUN make -C cuda GENCODE="-gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=[sm_90,compute_90]"

ENTRYPOINT ["bash", "scripts/run_all.sh"]
