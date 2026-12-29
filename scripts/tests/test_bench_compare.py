"""Tests for the report half of scripts/bench_compare.py.

The report decides whether a branch made inference faster, slower or changed
its output. A wrong verdict here sends a regression to main or holds back a
real improvement, so the noise rule and the output check are pinned.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bench_compare  # noqa: E402


def result(label: str, decode: list[float], hashes: list[str] | None = None, errors: int = 0) -> dict:
    """A nodea-bench result with one `decode` scenario, one run per value."""
    hashes = hashes or ["aaaa"] * len(decode)
    return {
        "schema": bench_compare.SCHEMA,
        "label": label,
        "model": {"name": "tools", "file": "Qwen3-0.6B-Q4_K_M.gguf"},
        "load": {"n_ctx": 8192, "n_gpu_layers": 999, "load_s": 1.0},
        "machine": {"cpu": "Test CPU", "total_memory_mb": 16384, "os": "macos", "arch": "aarch64"},
        "repeats": len(decode),
        "warmup": 1,
        "scenarios": [
            {
                "name": "decode",
                "runs": [
                    {
                        "decode_tps": value,
                        "wall_s": 256 / value,
                        "peak_rss_mb": 1000,
                        "errors": errors,
                        "requests": [{"output_sha": sha}],
                    }
                    for value, sha in zip(decode, hashes)
                ],
            }
        ],
    }


def row(report: str, scenario: str, label: str) -> list[str]:
    for line in report.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[:2] == [scenario, label]:
            return cells
    raise AssertionError(f"no row {scenario}/{label} in\n{report}")


def test_a_steady_speedup_is_better():
    report = bench_compare.render_report(
        [result("main", [100, 101, 99])], [result("feat", [130, 131, 129])]
    )
    cells = row(report, "decode", "decode tok/s")
    assert cells[2:] == ["100", "130", "+30.0%", "better"]


def test_raw_speed_scenarios_show_only_their_rate_and_memory():
    report = bench_compare.render_report([result("main", [100])], [result("feat", [130])])
    with pytest.raises(AssertionError):
        row(report, "decode", "wall s")
    row(report, "decode", "peak RSS MB")


def test_a_slowdown_is_worse():
    report = bench_compare.render_report([result("main", [100, 100])], [result("feat", [80, 80])])
    assert row(report, "decode", "decode tok/s")[-1] == "WORSE"


def test_a_change_within_the_spread_is_noise():
    # Base ranges 80-120 (20% noise): a 10% gain proves nothing.
    report = bench_compare.render_report([result("main", [80, 100, 120])], [result("feat", [110, 110, 110])])
    assert row(report, "decode", "decode tok/s")[-1] == "~"


def test_a_tiny_change_is_noise_even_when_steady():
    report = bench_compare.render_report([result("main", [100, 100])], [result("feat", [102, 102])])
    assert row(report, "decode", "decode tok/s")[-1] == "~"


def test_rounds_that_disagree_are_noise():
    # Steady within each process, but the two base processes differ by 20%.
    base = [result("main", [90, 90]), result("main", [110, 110])]
    head = [result("feat", [110, 110]), result("feat", [110, 110])]
    report = bench_compare.render_report(base, head)
    assert row(report, "decode", "decode tok/s")[-1] == "~"


def test_memory_needs_ten_percent_to_count():
    base, head = result("main", [100, 100]), result("feat", [100, 100])
    for run in base["scenarios"][0]["runs"]:
        run["peak_rss_mb"] = 1000
    for run in head["scenarios"][0]["runs"]:
        run["peak_rss_mb"] = 1060
    report = bench_compare.render_report([base], [head])
    assert row(report, "decode", "peak RSS MB")[-1] == "~"


def test_rounds_are_pooled_per_side():
    base = [result("main", [100, 100]), result("main", [100, 100])]
    head = [result("feat", [150, 150]), result("feat", [150, 150])]
    report = bench_compare.render_report(base, head)
    assert "2 rounds x 2 repeats" in report
    assert row(report, "decode", "decode tok/s")[-1] == "better"


def test_same_outputs_are_reported_same():
    report = bench_compare.render_report([result("main", [100])], [result("feat", [100])])
    assert "- decode: same" in report


def test_changed_outputs_are_flagged():
    report = bench_compare.render_report(
        [result("main", [100, 100], ["aaaa", "bbbb"])], [result("feat", [100, 100], ["aaaa", "cccc"])]
    )
    assert "- decode: CHANGED in 1 of 2 requests" in report


def test_outputs_compare_by_session_not_by_set():
    # Run 0 and run 1 use different sessions, so their outputs differ
    # legitimately; swapping them between sides is a change.
    report = bench_compare.render_report(
        [result("main", [100, 100], ["aaaa", "bbbb"])], [result("feat", [100, 100], ["bbbb", "aaaa"])]
    )
    assert "CHANGED in 2 of 2" in report


def test_a_side_that_disagrees_with_itself_is_not_a_change():
    base = [result("main", [100], ["aaaa"]), result("main", [100], ["zzzz"])]
    head = [result("feat", [100], ["aaaa"]), result("feat", [100], ["aaaa"])]
    report = bench_compare.render_report(base, head)
    assert "- decode: same; 1 of 1 requests vary between runs" in report


def test_failed_requests_are_listed():
    report = bench_compare.render_report([result("main", [100])], [result("feat", [100], errors=2)])
    assert "- decode: 2 failed requests on head" in report


def test_different_models_are_refused():
    head = result("feat", [100])
    head["model"]["file"] = "other.gguf"
    with pytest.raises(bench_compare.BenchError, match="different models"):
        bench_compare.render_report([result("main", [100])], [head])


def test_a_result_from_another_schema_is_refused(tmp_path: Path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({**result("main", [100]), "schema": 0}))
    with pytest.raises(bench_compare.BenchError, match="schema"):
        bench_compare.load_results([path])


def test_report_command_reads_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    base, head = tmp_path / "base.json", tmp_path / "head.json"
    base.write_text(json.dumps(result("main", [100])))
    head.write_text(json.dumps(result("feat", [200])))
    assert bench_compare.main(["report", "--base", str(base), "--head", str(head)]) == 0
    out = capsys.readouterr().out
    assert "**base**: main" in out and "**head**: feat" in out


def turns(label: str, runs: list[list[float]], name: str = "agent_replay") -> dict:
    """A result with one scenario whose runs are lists of request TTFTs."""
    data = result(label, [100])
    data["repeats"] = len(runs)
    data["scenarios"] = [
        {
            "name": name,
            "runs": [
                {
                    "wall_s": sum(ttfts) / 1000,
                    "ttft_ms": sum(ttfts) / len(ttfts),
                    "throughput_tps": 10,
                    "peak_rss_mb": 1000,
                    "errors": 0,
                    "requests": [{"ttft_ms": t, "output_sha": f"s{i}"} for i, t in enumerate(ttfts)],
                }
                for ttfts in runs
            ],
        }
    ]
    return data


def test_percentile_interpolates_between_ranks():
    assert bench_compare.percentile([10, 20, 30, 40], 50) == 25
    assert bench_compare.percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)
    assert bench_compare.percentile([7], 95) == 7


def test_ttft_percentiles_pool_every_request_of_a_round():
    # Two runs of four requests: p95 is taken over all eight, not per run.
    base = turns("main", [[100, 100, 100, 100], [100, 100, 100, 1000]], name="concurrent_4")
    head = turns("feat", [[100, 100, 100, 100], [100, 100, 100, 100]], name="concurrent_4")
    report = bench_compare.render_report([base], [head])
    assert row(report, "concurrent_4", "TTFT p50 ms")[2:] == ["100", "100", "+0.0%", "~"]
    p95 = row(report, "concurrent_4", "TTFT p95 ms")
    assert p95[2] == "685" and p95[3] == "100" and p95[-1] == "better"


def test_a_slower_tail_is_worse_even_when_the_median_holds():
    base = turns("main", [[100, 100, 100, 100]], name="concurrent_4")
    head = turns("feat", [[100, 100, 100, 400]], name="concurrent_4")
    report = bench_compare.render_report([base], [head])
    assert row(report, "concurrent_4", "TTFT p50 ms")[-1] == "~"
    assert row(report, "concurrent_4", "TTFT p95 ms")[-1] == "WORSE"


def test_raw_speed_scenarios_have_no_ttft_percentiles():
    report = bench_compare.render_report([result("main", [100])], [result("feat", [130])])
    with pytest.raises(AssertionError):
        row(report, "decode", "TTFT p95 ms")


def test_agent_replay_reports_each_turn_and_the_total():
    base = turns("main", [[3000, 3200, 3400], [3000, 3200, 3400]])
    head = turns("feat", [[3000, 400, 450], [3000, 400, 450]])
    report = bench_compare.render_report([base], [head])
    assert row(report, "agent_replay", "turn 1 TTFT ms")[-1] == "~"
    assert row(report, "agent_replay", "turn 2 TTFT ms")[2:] == ["3,200", "400", "-87.5%", "better"]
    assert row(report, "agent_replay", "turn 3 TTFT ms")[-1] == "better"
    assert row(report, "agent_replay", "TTFT total ms")[2:4] == ["9,600", "3,850"]


def test_other_scenarios_have_no_per_turn_rows():
    report = bench_compare.render_report(
        [turns("main", [[100, 200]], name="multi_turn")], [turns("feat", [[100, 200]], name="multi_turn")]
    )
    row(report, "multi_turn", "TTFT p50 ms")
    with pytest.raises(AssertionError):
        row(report, "multi_turn", "turn 1 TTFT ms")


def test_the_kv_cache_of_each_side_is_shown_and_an_older_harness_is_f16():
    head = result("feat", [100])
    head["load"]["kv_cache"] = "q8_0"
    report = bench_compare.render_report([result("main", [100])], [head])
    assert "- **KV cache**: base f16, head q8_0" in report
