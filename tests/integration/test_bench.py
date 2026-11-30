"""The micro-benchmark runs and reports sensible quantities (timings themselves are machine-dependent)."""
import bench


def test_the_benchmark_reports_the_engine_cost_per_answer(real_bank, capsys):
    r = bench.measure(real_bank, interviews=10)
    assert r["interviews"] == 10 and 40 <= r["turns"] <= 60  # 4 to 6 answers per interview
    assert 0 < r["ms_per_turn"] < r["ms_per_interview"] and r["ms_replay_per_interview"] > 0
    bench.main(["--interviews", "3"])
    assert "engine per answer" in capsys.readouterr().out
