"""Tests for the GPU-free helpers in inference/bench_utils.py."""

import csv

import pytest
from bench_utils import FIELDNAMES, append_rows, build_prompts, parse_batch_sizes, summarize


# A stand-in tokenizer: one "token" per word. Real tokenizers split words into
# smaller pieces, but the prompt builder only needs encode/decode to agree.
def encode(text):
    return text.split()


def decode(tokens):
    return " ".join(tokens)


def test_prompts_have_exact_length_and_are_all_different():
    prompts = build_prompts(5, 40, encode, decode)
    assert len(prompts) == 5
    assert all(len(encode(p)) == 40 for p in prompts)
    assert len(set(prompts)) == 5


def test_prompts_are_the_same_every_run():
    assert build_prompts(3, 20, encode, decode) == build_prompts(3, 20, encode, decode)


def test_prompts_reject_bad_input():
    with pytest.raises(ValueError):
        build_prompts(0, 10, encode, decode)


def test_summarize_uses_median_and_divides_by_batch():
    row = summarize(
        backend="hf",
        model="m",
        dtype="float16",
        gpu="test",
        batch_size=4,
        latencies_s=[2.0, 1.0, 4.0],
        output_tokens_per_run=[512, 512, 512],
        input_tokens_mean=128,
    )
    assert row["latency_s_median"] == 2.0
    assert row["latency_s_min"] == 1.0
    assert row["throughput_tok_s"] == 256.0  # 512 tokens / 2 s
    assert row["per_request_tok_s"] == 64.0  # 256 / 4 requests
    assert row["output_tokens_per_request"] == 128.0
    assert set(row) == set(FIELDNAMES)


@pytest.mark.parametrize("lat, tok", [([], []), ([1.0], [1, 2]), ([0.0], [5])])
def test_summarize_rejects_bad_runs(lat, tok):
    with pytest.raises(ValueError):
        summarize(
            backend="hf",
            model="m",
            dtype="f",
            gpu="g",
            batch_size=1,
            latencies_s=lat,
            output_tokens_per_run=tok,
            input_tokens_mean=1,
        )


def test_append_rows_writes_header_once(tmp_path):
    path = tmp_path / "sub" / "llm.csv"
    row = summarize(
        backend="vllm",
        model="m",
        dtype="float16",
        gpu="test",
        batch_size=1,
        latencies_s=[1.0],
        output_tokens_per_run=[10],
        input_tokens_mean=5,
    )
    append_rows(path, [row])
    append_rows(path, [row, row])
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert path.read_text().count("timestamp_utc") == 1


def test_parse_batch_sizes():
    assert parse_batch_sizes("1, 2,4") == [1, 2, 4]
    for bad in ["", "0,1", "2,2", "-1"]:
        with pytest.raises(ValueError):
            parse_batch_sizes(bad)
