"""Chunk resume, job identity, and a locked holdout."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest_system.search.grid import Grid
from backtest_system.search.runner import SearchConfig, run_search
from backtest_system.search.scheduler import JobConflict, job_id
from backtest_system.search.universe import classify, synthetic_ohlcv
from backtest_system.search.walkforward import HoldoutLockedError, guard_holdout


def _grids():
    return {
        "ma_cross": Grid(
            "ma_cross",
            {
                "short": np.array([5, 8], dtype=np.int64),
                "long": np.array([15, 20], dtype=np.int64),
                "ma": np.array([0, 1], dtype=np.int64),
            },
        ),
        "donchian": Grid(
            "donchian",
            {
                "entry": np.array([10, 15], dtype=np.int64),
                "exit": np.array([5, 6], dtype=np.int64),
            },
        ),
    }


def _config(tmp_path, **overrides):
    base = dict(
        mode="quick",
        backend="cpu",
        start="2019-01-01",
        end="2022-01-01",
        symbols=("SPY", "0050.TW"),
        train_months=12,
        test_months=3,
        gap_days=5,
        holdout_months=4,
        rows_per_chunk=1,
        top_k=2,
        n_bootstrap=20,
        cscv_slices=4,
        force_synthetic=True,
        cache_dir=str(tmp_path / "cache"),
        grid_tag="resume-test",
        open_holdout=False,
    )
    base.update(overrides)
    return SearchConfig(**base)


def test_second_run_does_not_rewrite_finished_chunks(tmp_path):
    output = tmp_path / "search"
    config = _config(tmp_path)
    first = run_search(config, output, grids=_grids())
    stamps = {path: path.stat().st_mtime_ns for path in (output / "chunks").glob("*.parquet")}
    assert stamps
    second = run_search(config, output, grids=_grids())
    assert second["job_id"] == first["job_id"]
    again = {path: path.stat().st_mtime_ns for path in (output / "chunks").glob("*.parquet")}
    assert again == stamps
    table = pd.read_parquet(output / "results.parquet")
    assert len(table) == len(first["table"])
    pd.testing.assert_frame_equal(table, second["table"], check_dtype=False)
    assert (output / "report.html").stat().st_size > 10_000
    assert "plotly" in (output / "report.html").read_text(encoding="utf-8")
    log = json.loads((output / "holdout_log.json").read_text())
    assert log["event"] == "holdout_left_locked"
    assert not list(output.glob("holdout_*.csv"))


def test_missing_ok_marker_is_recomputed(tmp_path):
    output = tmp_path / "search"
    config = _config(tmp_path)
    run_search(config, output, grids=_grids())
    marker = next((output / "chunks").glob("*.ok"))
    parquet = marker.with_suffix(".parquet")
    marker.unlink()
    parquet.write_bytes(b"not a parquet")
    run_search(config, output, grids=_grids())
    assert marker.exists()
    reloaded = pd.read_parquet(parquet)
    assert len(reloaded) == 1


def test_a_different_config_does_not_reuse_the_directory(tmp_path):
    output = tmp_path / "search"
    run_search(_config(tmp_path), output, grids=_grids())
    other = _config(tmp_path, end="2022-06-01")
    with pytest.raises(JobConflict):
        run_search(other, output, grids=_grids())


def test_job_id_ignores_the_output_path_and_changes_with_the_data():
    left = {"mode": "quick", "symbols": ["SPY"], "start": "2020-01-01", "end": "2021-01-01"}
    assert job_id(left, "abc") == job_id(dict(left), "abc")
    assert job_id(left, "abc") != job_id(left, "def")
    assert job_id(left, "abc") != job_id({**left, "end": "2021-06-01"}, "abc")


def test_holdout_stays_closed_until_asked(tmp_path):
    with pytest.raises(HoldoutLockedError):
        guard_holdout("2021-06-01", "2021-01-01", allow=False)
    guard_holdout("2021-01-01", "2021-01-01", allow=False)
    output = tmp_path / "open"
    result = run_search(_config(tmp_path, open_holdout=True), output, grids=_grids())
    log = json.loads((output / "holdout_log.json").read_text())
    assert log["event"] == "holdout_opened"
    assert log["open_holdout"] is True
    assert log["finalists"]
    assert list(output.glob("holdout_*.csv"))
    # The train chunks themselves still stop at the holdout.
    table = result["table"]
    assert table["train_end"].max() <= log["holdout_start"]


def test_tradability_flags_and_synthetic_label(tmp_path):
    assert classify("2330.TW").tradable is False
    assert classify("0050.TW").tradable is True
    assert classify("BTC-USD").research_only is True
    assert classify("BTC-USD").tradable is False
    assert classify("SPY").tradable is True
    assert classify("^TWII", market="FUTURES").tradable is True
    frames = synthetic_ohlcv(["SPY", "BTC-USD"], "2021-01-01", "2021-04-01", seed=20260315)
    again = synthetic_ohlcv(["SPY", "BTC-USD"], "2021-01-01", "2021-04-01", seed=20260315)
    pd.testing.assert_frame_equal(frames["SPY"], again["SPY"])

    class Boom:
        name = "yahoo"

        def fetch_ohlcv(self, symbol, start, end):
            raise ConnectionError("offline")

    from backtest_system.search.universe import load_prices

    panel = load_prices(
        (classify("SPY"),),
        "2020-01-01",
        "2020-06-01",
        tmp_path / "cache2",
        provider=Boom(),
    )
    assert panel.synthetic is True
    assert panel.source == "SYNTHETIC"
    assert "offline" in panel.reason


def test_benchmark_skips_sizes_and_does_not_invent_a_gpu_speedup(tmp_path):
    from backtest_system.search.benchmark import run_benchmark

    payload = run_benchmark(
        tmp_path / "benchmark.json",
        sizes=((32, 40), (10**7, 10**6)),
        memory_limit=200_000,
    )
    assert payload["runs"][0]["status"] == "measured"
    assert payload["runs"][0]["cpu_seconds"] > 0
    assert payload["runs"][1]["status"] == "skipped"
    if not payload["gpu_available"]:
        assert payload["runs"][0]["gpu_status"] == "skipped"
        assert "cpu_seconds_per_gpu_second" not in payload["runs"][0]
    text = (tmp_path / "benchmark.json").read_text()
    assert "skipped" in text
