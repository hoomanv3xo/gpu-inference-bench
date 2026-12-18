"""Checks that the plotting script runs. The numbers below are made-up test
input, only here to exercise the code; they are not benchmark results."""

import plot_results

MATMUL_CSV = """gpu,kernel,n,block,time_ms,gflops,max_abs_err,checked_against,passed
TestGPU,naive,256,16,1,1,0,cpu,true
TestGPU,tiled,256,16,1,2,0,cpu,true
TestGPU,cublas,256,0,1,3,0,cpu,true
TestGPU,naive,512,16,1,1,0,cpu,true
TestGPU,tiled,512,16,1,2,0,cpu,true
TestGPU,cublas,512,0,1,3,0,cpu,true
"""


def write_llm_csv(path):
    from bench_utils import append_rows, summarize

    rows = [
        summarize(
            backend=b,
            model="org/test-model",
            dtype="float16",
            gpu="TestGPU",
            batch_size=bs,
            latencies_s=[1.0],
            output_tokens_per_run=[bs * 10],
            input_tokens_mean=10,
        )
        for b in ("vllm", "hf")
        for bs in (1, 2, 4)
    ]
    append_rows(path, rows)


def test_plots_and_tables(tmp_path, capsys):
    (tmp_path / "matmul.csv").write_text(MATMUL_CSV)
    write_llm_csv(tmp_path / "llm.csv")
    made = plot_results.main(["--results-dir", str(tmp_path)])
    names = sorted(p.name for p in made)
    assert names == ["llm_latency.png", "llm_throughput.png", "matmul_gflops.png"]
    assert all(p.stat().st_size > 0 for p in made)
    out = capsys.readouterr().out
    assert "tiled 16x16" in out and "vLLM" in out


def test_missing_csvs_are_skipped(tmp_path, capsys):
    assert plot_results.main(["--results-dir", str(tmp_path)]) == []
    assert "Skipping" in capsys.readouterr().out
