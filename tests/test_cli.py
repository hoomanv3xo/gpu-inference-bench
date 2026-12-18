"""The benchmark script must start (and show --help) without torch or vLLM."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_help_runs_without_gpu_libraries():
    out = subprocess.run(
        [sys.executable, str(ROOT / "inference" / "bench_llm.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--backend" in out.stdout


def test_parse_args_defaults():
    from bench_llm import DEFAULT_MODEL, parse_args

    args = parse_args(["--backend", "hf", "--batch-sizes", "1,8"])
    assert args.model == DEFAULT_MODEL
    assert args.batch_sizes == [1, 8]
    assert args.dtype == "float16"
