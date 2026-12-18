"""Draw charts from the benchmark CSVs and print a Markdown table for the README.

  python scripts/plot_results.py                 # reads results/, writes PNGs there
  python scripts/plot_results.py --results-dir some/other/folder

Makes (only for the CSVs that exist):
  results/matmul_gflops.png     GFLOP/s of each CUDA kernel by matrix size
  results/llm_throughput.png    total tokens/s by batch size, vLLM vs Transformers
  results/llm_latency.png       seconds per batch by batch size
and prints Markdown tables you can paste into README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no screen needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BACKEND_LABELS = {"vllm": "vLLM", "hf": "HF Transformers"}


def kernel_label(row: pd.Series) -> str:
    if row["kernel"] == "tiled":
        return f"tiled {int(row['block'])}x{int(row['block'])}"
    return str(row["kernel"])


def load_matmul(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["label"] = df.apply(kernel_label, axis=1)
    # If you ran it more than once, keep the latest run of each kernel/size.
    return df.drop_duplicates(subset=["gpu", "label", "n"], keep="last")


def load_llm(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop_duplicates(subset=["gpu", "backend", "model", "batch_size"], keep="last")


def plot_matmul(df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, g in df.groupby("label", sort=False):
        g = g.sort_values("n")
        ax.plot(g["n"], g["gflops"], marker="o", label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(df["n"].unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Matrix size n (n x n)")
    ax.set_ylabel("GFLOP/s (higher is better)")
    ax.set_title(f"FP32 matrix multiply on {df['gpu'].iloc[0]}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out / "matmul_gflops.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_llm(df: pd.DataFrame, column: str, ylabel: str, filename: str, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for backend, g in df.groupby("backend", sort=False):
        g = g.sort_values("batch_size")
        ax.plot(g["batch_size"], g[column], marker="o", label=BACKEND_LABELS.get(backend, backend))
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(df["batch_size"].unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Batch size (requests processed together)")
    ax.set_ylabel(ylabel)
    model = df["model"].iloc[0].split("/")[-1]
    ax.set_title(f"{model} on {df['gpu'].iloc[0]}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def markdown_matmul(df: pd.DataFrame) -> str:
    table = df.pivot_table(index="n", columns="label", values="gflops", sort=False)
    table = table.sort_index().round(0)
    return "GFLOP/s by matrix size:\n\n" + table.to_markdown()


def markdown_llm(df: pd.DataFrame) -> str:
    table = df.pivot_table(
        index="batch_size", columns="backend", values="throughput_tok_s", sort=False
    )
    table = table.rename(columns=BACKEND_LABELS).sort_index().round(1)
    return "Total throughput (tokens/s) by batch size:\n\n" + table.to_markdown()


def main(argv: list[str] | None = None) -> list[Path]:
    p = argparse.ArgumentParser(description="Plot benchmark results.")
    p.add_argument("--results-dir", default="results")
    args = p.parse_args(argv)
    out = Path(args.results_dir)

    made: list[Path] = []
    matmul_csv, llm_csv = out / "matmul.csv", out / "llm.csv"
    if matmul_csv.exists():
        df = load_matmul(matmul_csv)
        made.append(plot_matmul(df, out))
        print(markdown_matmul(df), end="\n\n")
    else:
        print(f"Skipping CUDA chart: {matmul_csv} not found")
    if llm_csv.exists():
        df = load_llm(llm_csv)
        made.append(
            plot_llm(
                df,
                "throughput_tok_s",
                "Total tokens/s (higher is better)",
                "llm_throughput.png",
                out,
            )
        )
        made.append(
            plot_llm(
                df,
                "latency_s_median",
                "Seconds per batch (lower is better)",
                "llm_latency.png",
                out,
            )
        )
        print(markdown_llm(df), end="\n\n")
    else:
        print(f"Skipping LLM charts: {llm_csv} not found")
    for path in made:
        print(f"Saved {path}")
    return made


if __name__ == "__main__":
    main()
