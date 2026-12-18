"""Small helpers for bench_llm.py that need no GPU, so they can be unit-tested.

Nothing in here imports torch, vLLM or transformers.
"""

from __future__ import annotations

import csv
import statistics
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

# Columns of results/llm.csv, in order.
FIELDNAMES = [
    "timestamp_utc",
    "backend",
    "model",
    "dtype",
    "gpu",
    "batch_size",
    "input_tokens_mean",
    "output_tokens_per_request",
    "repeats",
    "latency_s_median",
    "latency_s_min",
    "throughput_tok_s",
    "per_request_tok_s",
    "library_versions",
]

# Filler text used to build prompts. Its content does not matter much; what
# matters is that every prompt has the same number of tokens.
BASE_TEXT = (
    "A graphics processing unit runs thousands of small threads at once. "
    "Large language models spend most of their time multiplying matrices and "
    "moving weights between memory and the compute units. Serving many "
    "requests together, called batching, lets the GPU reuse each weight it "
    "loads for several requests instead of one. "
)


def build_prompts(
    num_prompts: int,
    input_tokens: int,
    encode: Callable[[str], Sequence[int]],
    decode: Callable[[Sequence[int]], str],
) -> list[str]:
    """Return `num_prompts` different prompts, each about `input_tokens` long.

    `encode` and `decode` are the model tokenizer's functions. Each prompt
    starts with its own request number so that no two prompts are identical
    (identical prompts could be served from a cache and look unfairly fast).
    """
    if num_prompts < 1 or input_tokens < 1:
        raise ValueError("num_prompts and input_tokens must be at least 1")
    prompts = []
    for i in range(num_prompts):
        text = f"Request {i}. "
        # Repeat the filler until there are enough tokens, then cut exactly.
        while len(encode(text)) < input_tokens:
            text += BASE_TEXT
        prompts.append(decode(list(encode(text))[:input_tokens]))
    return prompts


def summarize(
    *,
    backend: str,
    model: str,
    dtype: str,
    gpu: str,
    batch_size: int,
    latencies_s: Sequence[float],
    output_tokens_per_run: Sequence[int],
    input_tokens_mean: float,
    library_versions: str = "",
) -> dict:
    """Turn the timings of repeated runs of one batch into one CSV row.

    latencies_s           wall-clock seconds for each run of the whole batch
    output_tokens_per_run total new tokens generated in each run (all requests)
    """
    if not latencies_s or len(latencies_s) != len(output_tokens_per_run):
        raise ValueError("need one token count per latency, and at least one run")
    if any(t <= 0 for t in latencies_s):
        raise ValueError("latencies must be positive")

    latency_median = statistics.median(latencies_s)
    tokens_median = statistics.median(output_tokens_per_run)
    # Throughput = all new tokens produced per second of wall-clock time.
    throughput = tokens_median / latency_median
    return {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": backend,
        "model": model,
        "dtype": dtype,
        "gpu": gpu,
        "batch_size": batch_size,
        "input_tokens_mean": round(input_tokens_mean, 1),
        "output_tokens_per_request": round(tokens_median / batch_size, 1),
        "repeats": len(latencies_s),
        "latency_s_median": round(latency_median, 4),
        "latency_s_min": round(min(latencies_s), 4),
        "throughput_tok_s": round(throughput, 1),
        # What one user would see: their own tokens per second.
        "per_request_tok_s": round(throughput / batch_size, 1),
        "library_versions": library_versions,
    }


def append_rows(csv_path: str | Path, rows: Iterable[dict]) -> None:
    """Append rows to a CSV file, writing the header only for a new file."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_batch_sizes(text: str) -> list[int]:
    """'1,2,4' -> [1, 2, 4]. Rejects zero, negatives and duplicates."""
    sizes = [int(part) for part in text.split(",") if part.strip()]
    if not sizes or any(s < 1 for s in sizes):
        raise ValueError(f"bad batch sizes: {text!r}")
    if len(set(sizes)) != len(sizes):
        raise ValueError(f"duplicate batch sizes: {text!r}")
    return sizes
