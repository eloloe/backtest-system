"""Pipeline order, delay-1 profit, and a small end-to-end run."""

import numpy as np
import pandas as pd

from backtest_system.alpha.panel import Panel
from backtest_system.alpha.pipeline import build_weights, run_alpha, simulate
from backtest_system.alpha.settings import AlphaSettings


def _settings(**overrides) -> AlphaSettings:
    values = dict(
        region="us",
        universe="top30",
        neutralization="none",
        decay=0,
        truncation=None,
        rescale_after_truncation=True,
        pasteurize=True,
        nan_handling="off",
        booksize=20.0,
        cost_bps=0.0,
        start="2020-01-01",
        end="2021-01-01",
    )
    values.update(overrides)
    settings = AlphaSettings(**values)
    settings.validate()
    return settings


def test_stages_follow_the_documented_order():
    raw = np.array(
        [
            [1.0, 3.0],
            [3.0, 1.0],
            [2.0, 2.0],
        ]
    )
    groups = {"industry": np.array(["A", "A"])}
    universe = np.ones_like(raw, dtype=bool)
    settings = _settings(neutralization="market", decay=2, truncation=0.1)
    _final, stages, gpu = build_weights(raw, settings, groups, universe)
    assert list(stages) == ["clean", "neutral", "scale", "decay", "truncate", "final"]
    assert gpu is False

    # Market mean is 2 every day.
    np.testing.assert_allclose(stages["neutral"][0], [-1.0, 1.0])
    np.testing.assert_allclose(stages["scale"][0], [-0.5, 0.5])
    np.testing.assert_allclose(stages["scale"][1], [0.5, -0.5])

    # Decay 2 on day 2: (1 * day1 + 2 * day2) / 3.
    np.testing.assert_allclose(stages["decay"][1], [1.0 / 6.0, -1.0 / 6.0])
    # Two names cannot sum to 1 and both stay inside 0.1. The cap wins.
    np.testing.assert_allclose(stages["truncate"][1], [0.1, -0.1])
    np.testing.assert_allclose(stages["final"][1], [0.1, -0.1])
    np.testing.assert_allclose(stages["final"][0], [-0.1, 0.1])
    assert np.max(np.abs(stages["final"])) <= 0.1 + 1e-12


def test_nan_handling_changes_the_group_mean():
    raw = np.array([[1.0, np.nan, 3.0]])
    universe = np.ones_like(raw, dtype=bool)
    groups = {"industry": np.array(["A", "A", "A"])}
    off = _settings(neutralization="market", nan_handling="off")
    on = _settings(neutralization="market", nan_handling="on")
    final_off, _, _ = build_weights(raw, off, groups, universe)
    final_on, _, _ = build_weights(raw, on, groups, universe)
    # Off: mean of the two finite names is 2, then scale.
    np.testing.assert_allclose(final_off[0], [-0.5, 0.0, 0.5])
    # On: the hole becomes 0 before the mean. Centered [-1/3, -4/3, 5/3].
    np.testing.assert_allclose(final_on[0], [-0.1, -0.4, 0.5])


def test_delay1_profit_matches_a_hand_position():
    weights = np.array(
        [
            [0.5, -0.5],
            [0.5, -0.5],
            [0.5, -0.5],
        ]
    )
    close = np.array(
        [
            [10.0, 10.0],
            [12.0, 8.0],
            [12.0, 10.0],
        ]
    )
    gross, net, traded = simulate(weights, close, booksize=20.0, cost_bps=0.0)
    # Day-0 book is long 10 and short 10. Next close: +20% and -20%.
    # Profit 10*0.2 + (-10)*(-0.2) = 4.
    assert abs(gross[0] - 4.0) < 1e-12
    # Same book, second move is 0% and +25%. Short loses 2.5.
    assert abs(gross[1] - (-2.5)) < 1e-12
    assert traded[0] == 20.0
    assert traded[1] == 0.0
    np.testing.assert_allclose(net, gross)

    costly, net_cost, _traded = simulate(weights, close, booksize=20.0, cost_bps=50.0)
    # 50 bps of the opening 20 is 0.1, charged against the first profit.
    assert abs(costly[0] - 4.0) < 1e-12
    assert abs(net_cost[0] - 3.9) < 1e-9


def test_run_writes_half_book_headline_and_a_subuniverse():
    rng = np.random.default_rng(3)
    close = 20.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(40, 6)), axis=0))
    volume = np.tile(np.array([1, 1, 1, 5, 5, 5], dtype=float), (40, 1))
    groups = {
        "industry": np.array(["Soft", "Soft", "Bank", "Bank", "Oil", "Oil"]),
        "sector": np.array(["T", "T", "F", "F", "E", "E"]),
        "subindustry": np.array(["Soft", "Soft", "Bank", "Bank", "Oil", "Oil"]),
    }
    panel = Panel.build(close, volume=volume, groups=groups)
    settings = _settings(
        neutralization="industry",
        decay=4,
        truncation=0.08,
        booksize=20_000_000.0,
        cost_bps=5.0,
    )
    result = run_alpha("rank(-ts_delta(close,5))", settings, panel=panel, keep_stages=True)
    assert result.metrics["half_book"] == 10_000_000.0
    assert abs(result.metrics["returns"] - 2.0 * result.metrics["returns_full_book"]) < 1e-9
    assert abs(result.metrics["drawdown"] - 2.0 * result.metrics["drawdown_full_book"]) < 1e-9
    assert result.sub_size == 3
    assert result.univ_size == 6
    assert len(result.checks) == 6
    assert result.stages["final"].shape == close.shape
    assert result.pnl_gross.index[0] == panel.dates[1]
    final = result.stages["final"]
    assert np.nanmax(np.abs(final)) <= 0.08 + 1e-8


def test_iterative_truncation_restores_gross_without_breaking_the_cap():
    raw = np.array([[10.0, 1.0, 1.0, 1.0, 1.0]])
    universe = np.ones_like(raw, dtype=bool)
    groups = {"industry": np.array(["A", "A", "A", "A", "A"])}
    settings = _settings(neutralization="none", truncation=0.3)
    final, _stages, _gpu = build_weights(raw, settings, groups, universe)
    assert np.max(np.abs(final)) <= 0.3 + 1e-8
    np.testing.assert_allclose(np.abs(final).sum(), 1.0, atol=1e-8)
    np.testing.assert_allclose(final[0, 0], 0.3, atol=1e-8)

    clipped = _settings(neutralization="none", truncation=0.3, rescale_after_truncation=False)
    once, _stages, _gpu = build_weights(raw, clipped, groups, universe)
    assert np.max(np.abs(once)) <= 0.3 + 1e-8
    assert np.abs(once).sum() < 1.0
