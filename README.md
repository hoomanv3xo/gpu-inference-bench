# GPU Inference Bench

Two small benchmarks that show **where GPU speed comes from**, run on a free Google Colab Tesla T4:

1. **CUDA matrix multiply (C++):** a naive kernel vs a tiled shared-memory kernel vs NVIDIA cuBLAS, to show the effect of the GPU memory hierarchy.
2. **LLM inference (Python):** the same open model served with **vLLM** and with plain **Hugging Face Transformers**, measured at batch sizes 1 to 64, to show the effect of batching and an inference engine.

> **Status:** run on a free Google Colab Tesla T4 on Dec 18, 2026. Every number below comes from `results/*.csv` produced by this code.

---

## What it measures, and why

### Part 1: the memory hierarchy (`cuda/matmul.cu`)

A GPU has thousands of cores, but they can only work as fast as data reaches them. Data lives in two kinds of memory that matter here:

| Memory | Where | Size on a T4 | Speed |
|---|---|---|---|
| **Global memory** (GDDR6) | off-chip | 16 GB | slow (~320 GB/s for the whole GPU) |
| **Shared memory** | on each multiprocessor | 48 KB per block by default | much faster, shared by the threads of one block |

Multiplying two n x n matrices takes **2n³** floating-point operations (one multiply and one add for each of n³ products).

- **Naive kernel:** one thread per output element. Each thread reads a whole row of A and a whole column of B from **global memory**. Every number is fetched again and again, so the kernel spends most of its time waiting for memory.
- **Tiled kernel:** a block of 16 x 16 (or 32 x 32) threads loads one *tile* of A and one tile of B into **shared memory** together, waits (`__syncthreads()`), then every thread reuses those tiles for 16 (or 32) multiply-adds. Global memory traffic drops by roughly the tile size.
- **cuBLAS:** NVIDIA's own library, tuned by experts. It shows how much further optimisation can go (register tiling, vectorised loads, and more).

The program checks every kernel's answer (against a CPU reference for n ≤ 1024, against cuBLAS above that), times it with **CUDA events** (a clock on the GPU itself), and reports **GFLOP/s** = 2n³ / time.

`tests/test_tiling_logic.py` runs the same tiling algorithm in NumPy, step by step, so you can follow what each block and thread does without a GPU.

### Part 2: batching and inference engines (`inference/bench_llm.py`)

A language model generates text **one token at a time**. For each new token it must read **all of its weights** from GPU memory. For a small model, the arithmetic is quick and the memory reads are the bottleneck.

Back-of-envelope ceiling (not a measurement): `Qwen2.5-0.5B` has about 0.5 billion parameters, about 1 GB in float16. At ~320 GB/s, a T4 can read those weights at most ~320 times a second, so **one request alone can't exceed roughly 320 tokens/s** however fast the cores are.

**Batching** is the way around this: process many requests together, and each weight read from memory serves every request in the batch. Total throughput rises with batch size until the GPU runs out of compute or memory, while each individual request gets a bit slower.

The script compares two ways to run the model:

- **Hugging Face Transformers** `model.generate()`: simple and common, but it pads the batch to one shape and keeps the attention cache in one big block per request.
- **vLLM**: an inference engine built for serving. **PagedAttention** stores the attention (KV) cache in small fixed-size pages, like virtual memory in an operating system, so little memory is wasted and more requests fit. **Continuous batching** schedules work token by token. It also captures **CUDA graphs** to cut the CPU cost of launching kernels.

For each batch size it records:

| Column in `results/llm.csv` | Meaning |
|---|---|
| `latency_s_median` | seconds to finish the whole batch (median of 3 runs) |
| `throughput_tok_s` | all new tokens in the batch / latency: how much work the GPU gets done |
| `per_request_tok_s` | throughput / batch size: how fast it feels to one user |

To keep the comparison fair: same model, `float16`, 128 prompt tokens, **exactly** 128 generated tokens per request (greedy decoding, end-of-text ignored), every prompt different, and vLLM's prefix cache turned off so repeated runs can't reuse earlier work.

---

## Results

GPU: Tesla T4 (Google Colab) · Model: `Qwen/Qwen2.5-0.5B-Instruct` · dtype: float16 · vLLM 0.35.0 · Transformers 5.24.1 · PyTorch 2.14.0+cu130

### CUDA matrix multiply (GFLOP/s, higher is better)

| n | naive | tiled 16x16 | tiled 32x32 | cuBLAS |
|---|---|---|---|---|
| 256 | 270 | 398 | 397 | 845 |
| 512 | 256 | 397 | 417 | 2,232 |
| 1024 | 238 | 389 | 425 | 2,721 |
| 2048 | 438 | 675 | 899 | 6,840 |
| 4096 | 431 | 672 | 895 | 3,853 |

Every kernel's answer matched the reference. cuBLAS dropped at 4096, likely because the free T4 lowers its clock under sustained load.

### LLM total throughput (tokens/s, higher is better)

| Batch size | HF Transformers | vLLM |
|---|---|---|
| 1 | 36.6 | 176.9 |
| 2 | 77.5 | 353.0 |
| 4 | 154.1 | 676.3 |
| 8 | 305.3 | 1,192.4 |
| 16 | 576.5 | 1,928.9 |
| 32 | 1,022.7 | 2,907.4 |
| 64 | 1,874.1 | 4,030.0 |

Seconds per batch: vLLM 0.72 s at batch 1 and 2.03 s at batch 64; Transformers 3.50 s and 4.37 s.

![LLM throughput](results/llm_throughput.png)
![LLM latency](results/llm_latency.png)
![Matrix multiply GFLOP/s](results/matmul_gflops.png)

Charts: `results/matmul_gflops.png`, `results/llm_throughput.png`, `results/llm_latency.png`

### What I learned

-Tiling the matrix multiplication using shared memory nearly doubled performance, increasing throughput from 431 to 895 GFLOP/s at 4096×4096. This improvement came from reusing data within each tile, reducing repeated accesses to slower global memory.

-Even my best kernel achieved only around 13% of cuBLAS performance at 2048×2048 (899 vs. 6,840 GFLOP/s), highlighting the level of optimization required to match a highly tuned production library.

-Transformers maintained nearly constant execution times of 3.3–3.5 seconds per batch as batch size increased from 1 to 16. This suggests that memory access was a major bottleneck and that increasing the batch size added very little overhead.

-vLLM outperformed Transformers at every tested batch size, achieving 4.8× higher throughput at batch size 1 (177 vs. 37 tokens/s) and 2.2× at batch size 64 (4,030 vs. 1,874 tokens/s). Its performance advantage was therefore most significant at smaller batch sizes.

-Throughput continued to increase at batch size 64 for both frameworks, indicating that the T4 GPU had not yet reached its maximum capacity. Further testing with larger batches and measuring time to first token using vLLM's serving benchmark would be useful next steps.



## How to run it on Google Colab (free, no GPU of your own needed)

1. Push this project to GitHub (see the bottom of this file), or keep the zip handy.
2. Go to [colab.research.google.com](https://colab.research.google.com), choose **File > Upload notebook**, and pick `notebooks/gpu_inference_bench_colab.ipynb`. (Once the repo is on GitHub you can also use **File > Open notebook > GitHub**.)
3. Choose **Runtime > Change runtime type > T4 GPU > Save**.
4. Run the cells from top to bottom with **Shift+Enter**:
   - Step 1 shows the GPU (`nvidia-smi`).
   - Step 2 clones the repo (or uploads the zip).
   - Part 1 compiles and runs the CUDA program.
   - Part 2 installs vLLM (a few minutes), then runs the vLLM and Transformers benchmarks.
   - Part 3 draws the charts and prints Markdown tables.
   - Step 3 downloads `results.zip`.
5. Copy the `results/` folder into your local repo, paste the printed tables into the **Results** section above, and push.

Colab's free GPU time is limited and sessions end when idle, so download the results as soon as they finish.

### Changing the settings

```bash
# fewer batch sizes and shorter outputs, for a quick try
python inference/bench_llm.py --backend vllm --batch-sizes 1,8,32 --output-tokens 64

# a different model (must fit in 16 GB and work in float16)
python inference/bench_llm.py --backend hf --model <hugging-face-model-id>

# other matrix sizes and more timing runs
./cuda/matmul --sizes 512,1024,2048 --repeats 20 --csv results/matmul.csv
```

Run `python inference/bench_llm.py --help` or `./cuda/matmul --help` for every option. Results are **appended** to the CSV files; the chart script uses the latest row for each setting.

---

## Project layout

```
cuda/
  matmul.cu            naive, tiled and cuBLAS matrix multiply, with checks and timing
  Makefile             make (T4), make ARCH=sm_80 (A100), make run, make clean
inference/
  bench_llm.py         vLLM vs Transformers benchmark (one backend per run)
  bench_utils.py       prompt building, statistics, CSV writing (no GPU needed)
scripts/
  install_vllm_colab.sh  installs a vLLM version that matches the GPU driver
  plot_results.py        charts + Markdown tables from results/*.csv
  run_all.sh             runs everything (used by Docker)
notebooks/
  gpu_inference_bench_colab.ipynb   the Colab notebook
tests/                 unit tests that run on any computer
results/               CSVs and charts land here
Dockerfile             run everything on any Linux machine with an NVIDIA GPU
.github/workflows/ci.yml   lint, tests and a CUDA compile check on every push
```

---

## Tests and linting (any computer, no GPU)

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

The tests cover the parts that don't need a GPU: prompt building, the throughput and latency maths, CSV writing, the chart script, the command-line options, and the tiling algorithm in NumPy.

## Continuous integration (GitHub Actions)

GitHub's free runners have **no GPU**, so CI can't run the benchmarks. On every push it:

1. lints the Python with `ruff` and runs `pytest`;
2. compiles `cuda/matmul.cu` inside NVIDIA's official `nvidia/cuda` image (compiling needs no GPU) and checks that the program starts.

The real numbers only come from running on a GPU (Colab or a cloud machine).

## Docker

The `Dockerfile` packages everything for **any Linux machine with an NVIDIA GPU**, such as a rented cloud GPU. **Google Colab can't run Docker**, so use the notebook there.

The host needs the NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
docker build -t gpu-inference-bench .
docker run --rm --gpus all -v "$PWD/results:/app/results" gpu-inference-bench
```

The image is based on `nvidia/cuda:12.8.1-devel-ubuntu24.04`, installs vLLM 0.32.0 (the last release built for CUDA 12 drivers; pass `--build-arg VLLM_VERSION=...` for a newer one on a CUDA 13 driver), and compiles the CUDA program for T4, A100, A10, L4 and H100 GPUs.

---

## Notes and limits

- **float16, not bfloat16:** the T4 (Turing, compute capability 7.5) has no bfloat16 support. vLLM needs compute capability 7.5 or newer, so the T4 is the oldest GPU it supports.
- **vLLM versions move fast.** If `install_vllm_colab.sh` fails, run it with a fixed version, for example `VLLM_VERSION=0.32.0 bash scripts/install_vllm_colab.sh`.
- **Offline batches, not a live server:** this times whole batches. It does not measure time to first token or behaviour under a stream of requests arriving at random times. vLLM's own `vllm bench serve` tool does that, and is a good next step.
- **FP32 matrix multiply only:** the T4's tensor cores do float16 matrix maths much faster than FP32. A float16 / tensor core (WMMA) kernel is another good next step.

## Ideas for next steps

- Profile the two kernels with **Nsight Compute** (`ncu ./cuda/matmul --sizes 1024`) and compare memory throughput.
- Add a float16 tensor core kernel using WMMA.
- Measure time to first token and inter-token latency with `vllm bench serve`.
- Try a quantised model (AWQ or GPTQ) and compare throughput and memory use.

## Glossary

- **Kernel:** a function that runs on the GPU, launched over many threads at once.
- **Thread / block / grid:** a thread runs the kernel once; threads are grouped into blocks that share fast memory; blocks form the grid.
- **GFLOP/s:** billions of floating-point operations per second.
- **Token:** a piece of a word; models read and write text as tokens.
- **KV cache:** stored attention data for the tokens seen so far, so the model doesn't recompute it at every step.
- **Throughput vs latency:** how much total work gets done per second vs how long one request waits.

---

## Pushing this project to GitHub

```bash
cd gpu-inference-bench
git init
git add .
git commit -m "GPU inference benchmark: CUDA matmul and vLLM vs Transformers"
gh repo create gpu-inference-bench --public --source=. --push
```

Check `pwd` first: you should be inside the `gpu-inference-bench` folder, not your home folder.
