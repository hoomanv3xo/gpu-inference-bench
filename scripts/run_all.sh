#!/usr/bin/env bash
# Runs every benchmark and draws the charts. Used by the Docker image.
# Run from the project folder:  bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

echo "== Part 1: CUDA matrix multiply =="
make -C cuda
./cuda/matmul --csv results/matmul.csv

echo "== Part 2: LLM inference, vLLM =="
python inference/bench_llm.py --backend vllm "$@"

echo "== Part 2: LLM inference, Hugging Face Transformers =="
python inference/bench_llm.py --backend hf "$@"

echo "== Charts =="
python scripts/plot_results.py
