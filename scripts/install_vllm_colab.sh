#!/usr/bin/env bash
# Installs vLLM in Google Colab (or any Linux machine with an NVIDIA GPU).
#
# Why this script exists: each vLLM release is built against one CUDA
# version, and the GPU driver has to support it. Newer vLLM wheels need a
# CUDA 13 driver; vLLM 0.32.0 is the last release built for CUDA 12.9.
# So we read the driver's CUDA version from nvidia-smi and pick a release
# that matches. To force a version:  VLLM_VERSION=0.32.0 bash scripts/install_vllm_colab.sh
set -euo pipefail

driver_cuda=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+' || echo 0)
echo "Driver supports CUDA ${driver_cuda}.x"

if [[ -n "${VLLM_VERSION:-}" ]]; then
  spec="vllm==${VLLM_VERSION}"
elif [[ "${driver_cuda}" -ge 13 ]]; then
  spec="vllm"
else
  spec="vllm==0.32.0"
fi

check() {
  python -c "import torch, vllm; assert torch.cuda.is_available(), 'no GPU visible'; print('OK: vllm', vllm.__version__, '| torch', torch.__version__, '|', torch.cuda.get_device_name(0))"
}

echo "Installing ${spec} (this takes a few minutes)..."
pip install -q "${spec}" "pandas" "matplotlib" "tabulate"

if ! check; then
  # Someone reported vLLM 0.19.0 working on Colab's CUDA 12.8 image in 2026.
  echo "That vLLM build did not load on this machine. Trying vllm==0.19.0 instead..."
  pip install -q "vllm==0.19.0"
  check
fi
