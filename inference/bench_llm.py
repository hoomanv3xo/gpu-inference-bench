"""Part 2 of gpu-inference-bench: how fast can a GPU generate text?

Runs the same small language model two ways and measures speed at several
batch sizes (how many requests are processed together):

  --backend hf     Hugging Face Transformers `model.generate()`: the plain,
                   straightforward way most tutorials use.
  --backend vllm   vLLM, an inference engine built for serving. It uses
                   PagedAttention (stores the attention cache in small pages,
                   like an operating system's virtual memory) and continuous
                   batching (starts new requests as soon as others finish).

For every batch size it records:
  latency     seconds to finish the whole batch
  throughput  total new tokens per second across the batch
  per-request tokens per second, which is what one user would feel

Every request is forced to produce exactly --output-tokens tokens (greedy
decoding, end-of-text ignored) so both backends do the same amount of work.

Run each backend in its own process (the Colab notebook does this), because
vLLM reserves most of the GPU memory for itself:

  python inference/bench_llm.py --backend vllm
  python inference/bench_llm.py --backend hf

Results are appended to results/llm.csv.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

# Make `import bench_utils` work no matter which folder you run from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_utils import append_rows, build_prompts, parse_batch_sizes, summarize  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backend", choices=["vllm", "hf"], required=True)
    p.add_argument(
        "--model", default=DEFAULT_MODEL, help="Hugging Face model id (default: %(default)s)"
    )
    p.add_argument(
        "--dtype", default="float16", help="float16 for a T4 (it has no bfloat16 support)"
    )
    p.add_argument(
        "--batch-sizes",
        default="1,2,4,8,16,32,64",
        type=parse_batch_sizes,
        help="comma-separated list (default: %(default)s)",
    )
    p.add_argument("--input-tokens", type=int, default=128)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument(
        "--repeats", type=int, default=3, help="timed runs per batch size; the median is reported"
    )
    p.add_argument(
        "--warmup", type=int, default=1, help="untimed runs per batch size before timing"
    )
    p.add_argument("--csv", default="results/llm.csv")
    # vLLM only
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="vLLM: share of GPU memory vLLM may reserve",
    )
    p.add_argument(
        "--enforce-eager",
        action="store_true",
        help="vLLM: turn off CUDA graphs (slower, but starts faster)",
    )
    # Transformers only
    p.add_argument("--device", default="cuda", help="hf: cuda or cpu")
    args = p.parse_args(argv)
    if args.repeats < 1 or args.input_tokens < 1 or args.output_tokens < 1:
        p.error("--repeats, --input-tokens and --output-tokens must be at least 1")
    return args


def time_batch(run, warmup: int, repeats: int) -> tuple[list[float], list[int], list[float]]:
    """Call run() warmup + repeats times; return latencies, token counts, input lengths.

    run() must block until the GPU is done and return
    (new_tokens_generated, mean_prompt_length).
    """
    for _ in range(warmup):
        run()
    latencies, tokens, input_lens = [], [], []
    for _ in range(repeats):
        start = time.perf_counter()
        new_tokens, prompt_len = run()
        latencies.append(time.perf_counter() - start)
        tokens.append(new_tokens)
        input_lens.append(prompt_len)
    return latencies, tokens, input_lens


def bench_vllm(args: argparse.Namespace) -> list[dict]:
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.input_tokens + args.output_tokens + 64,
        # Off so that repeated runs can't reuse cached prompt work.
        enable_prefix_caching=False,
        enforce_eager=args.enforce_eager,
        seed=0,
    )
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(
        temperature=0.0,  # greedy: always pick the most likely token
        max_tokens=args.output_tokens,
        ignore_eos=True,  # always generate exactly max_tokens
    )
    gpu = torch.cuda.get_device_name(0)
    versions = f"vllm={vllm.__version__};torch={torch.__version__}"

    rows = []
    for bs in args.batch_sizes:
        prompts = build_prompts(
            bs,
            args.input_tokens,
            lambda t: tokenizer.encode(t, add_special_tokens=False),
            tokenizer.decode,
        )

        def run(prompts=prompts):
            outputs = llm.generate(prompts, params, use_tqdm=False)
            new_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
            prompt_len = statistics.mean(len(o.prompt_token_ids) for o in outputs)
            return new_tokens, prompt_len

        lat, tok, inp = time_batch(run, args.warmup, args.repeats)
        row = summarize(
            backend="vllm",
            model=args.model,
            dtype=args.dtype,
            gpu=gpu,
            batch_size=bs,
            latencies_s=lat,
            output_tokens_per_run=tok,
            input_tokens_mean=statistics.mean(inp),
            library_versions=versions,
        )
        print_row(row)
        rows.append(row)
    return rows


def bench_hf(args: argparse.Namespace) -> list[dict]:
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    torch_dtype = getattr(torch, args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"  # decoder models need padding on the left
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Newer Transformers call this argument `dtype`, older ones `torch_dtype`.
    dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(args.model, **{dtype_kw: torch_dtype})
    model.to(device).eval()

    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    versions = f"transformers={transformers.__version__};torch={torch.__version__}"

    rows = []
    for bs in args.batch_sizes:
        prompts = build_prompts(
            bs,
            args.input_tokens,
            lambda t: tokenizer.encode(t, add_special_tokens=False),
            tokenizer.decode,
        )
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)

        def run(inputs=inputs, bs=bs):
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=args.output_tokens,
                    min_new_tokens=args.output_tokens,  # same work as vLLM
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            if device == "cuda":
                torch.cuda.synchronize()  # wait for the GPU before stopping the clock
            new_tokens = (out.shape[1] - inputs["input_ids"].shape[1]) * bs
            prompt_len = inputs["attention_mask"].sum(dim=1).float().mean().item()
            return new_tokens, prompt_len

        lat, tok, inp = time_batch(run, args.warmup, args.repeats)
        row = summarize(
            backend="hf",
            model=args.model,
            dtype=args.dtype,
            gpu=gpu,
            batch_size=bs,
            latencies_s=lat,
            output_tokens_per_run=tok,
            input_tokens_mean=statistics.mean(inp),
            library_versions=versions,
        )
        print_row(row)
        rows.append(row)
    return rows


def print_row(row: dict) -> None:
    print(
        f"{row['backend']:>5} batch={row['batch_size']:>3}  "
        f"latency={row['latency_s_median']:.3f}s  "
        f"throughput={row['throughput_tok_s']:.1f} tok/s  "
        f"per-request={row['per_request_tok_s']:.1f} tok/s",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print(f"Benchmarking {args.model} with {args.backend}, batch sizes {args.batch_sizes}")
    rows = bench_vllm(args) if args.backend == "vllm" else bench_hf(args)
    append_rows(args.csv, rows)
    print(f"Appended {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
