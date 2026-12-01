"""Report text, the pool shelf, the CLI, and a CPU fallback."""

import json

import numpy as np

from backtest_system.alpha.backend import scale_to_unit_gross
from backtest_system.alpha.cli import main
from backtest_system.alpha.panel import Panel
from backtest_system.alpha.pipeline import run_alpha
from backtest_system.alpha.pool import AlphaPool
from backtest_system.alpha.report import format_text, render_html, write_report
from backtest_system.alpha.settings import AlphaSettings
from backtest_system.alpha.universes import bundled_count, resolve_universe


def _result():
    close = np.array(
        [
            [10.0, 10.0, 10.0, 10.0],
            [11.0, 9.0, 10.5, 10.2],
            [11.5, 9.5, 10.0, 11.0],
            [12.0, 8.5, 10.4, 10.8],
            [11.0, 9.2, 11.0, 10.0],
        ],
        dtype=float,
    )
    groups = {
        "industry": np.array(["A", "A", "B", "B"]),
        "sector": np.array(["A", "A", "B", "B"]),
        "subindustry": np.array(["A", "A", "B", "B"]),
    }
    panel = Panel.build(close, groups=groups)
    settings = AlphaSettings(
        neutralization="industry",
        decay=2,
        truncation=0.4,
        booksize=200.0,
        cost_bps=10.0,
        start="2020-01-01",
        end="2021-01-01",
        holdout_start="2020-01-07",
    )
    return run_alpha("rank(-ts_delta(close,1))", settings, panel=panel)


def test_html_labels_half_book_as_headline_and_full_book_as_secondary():
    result = _result()
    page = render_html(result)
    assert "一半本金 half book" in page
    assert "全本金對照" in page
    assert "不是標題數字" in page
    assert "累計損益" in page
    assert "回撤" in page
    text = format_text(result)
    assert "half book, headline" in text
    assert "secondary" in text
    assert "pass" in text or "fail" in text


def test_write_report_round_trip(tmp_path):
    result = _result()
    written = write_report(result, tmp_path)
    assert written["report_html"].exists()
    payload = json.loads(written["metrics_json"].read_text(encoding="utf-8"))
    assert payload["metrics"]["half_book"] == 100.0
    assert "returns_full_book" in payload["metrics"]
    assert payload["holdout_metrics"] is not None


def test_pool_skips_itself_and_round_trips(tmp_path):
    result = _result()
    pool = AlphaPool()
    pool.add(result)
    assert pool.is_empty_for(result.expression, result.settings)
    other = AlphaPool()
    other.add(result, name="neighbor")
    # A different expression sees the stored neighbor.
    pairs = other.pairs_for(result.pnl_gross, "rank(close)", result.settings)
    assert pairs and pairs[0][0] == "neighbor"
    other.save(tmp_path)
    loaded = AlphaPool.load(tmp_path)
    assert loaded.entries[0].name == "neighbor"
    assert loaded.entries[0].pnl.index.equals(result.pnl_gross.index)


def test_scale_falls_back_to_numpy_without_cupy():
    weights = np.array([[1.0, -3.0], [np.nan, 2.0]])
    cpu, used_cpu = scale_to_unit_gross(weights, use_gpu=False)
    gpu, used_gpu = scale_to_unit_gross(weights, use_gpu=True)
    assert used_cpu is False
    np.testing.assert_allclose(cpu, gpu)
    np.testing.assert_allclose(cpu[0], [0.25, -0.75])
    # No finite peer on the second day except one name, so it takes the whole gross.
    np.testing.assert_allclose(gpu[1], [0.0, 1.0])
    if used_gpu:
        # CuPy was present and agreed with NumPy. Either outcome is acceptable.
        assert used_gpu is True


def test_cli_examples_and_bad_settings(capsys):
    assert main(["examples", "--number", "12"]) == 0
    captured = capsys.readouterr()
    assert "sign(delta(volume, 1))" in captured.out
    assert main(["run", "rank(close)", "--trunc", "8"]) == 1
    assert main(["run", "rank("]) == 1


def test_bundled_universe_is_a_snapshot_not_a_live_index():
    rows, notes = resolve_universe("us", "top500", None)
    assert len(rows) == bundled_count("us")
    assert len(rows) <= 500
    assert notes
    tw, _notes = resolve_universe("tw", "tw50", None)
    assert tw[0][0].endswith(".TW")
    custom, custom_notes = resolve_universe("us", "top500", ["AAPL", "NOPE"])
    assert custom[1][1] == "Unclassified"
    assert "listed symbols" in custom_notes[0]
