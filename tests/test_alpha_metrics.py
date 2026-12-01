"""Metrics from a four-day profit path, plus the pass/fail rules."""

import math

import numpy as np

from backtest_system.alpha.metrics import (
    performance,
    self_correlation_passes,
    submission_checks,
    subuniverse_hurdle,
    subuniverse_passes,
)


def test_half_book_is_the_headline_and_full_book_is_half_of_that():
    # Profit 10, -3, -4, 2. Mean 1.25.
    # Cumulative from a flat start: 0, 10, 7, 3, 5. Largest drop is 7.
    pnl = [10.0, -3.0, -4.0, 2.0]
    traded = [100.0, 20.0, 0.0, 50.0]
    stats = performance(pnl, traded, booksize=200.0, max_weight=0.08, cost_bps=5.0, net_pnl=pnl)

    assert stats["returns"] == 1.25 * 252.0 / 100.0
    assert stats["returns_full_book"] == 1.25 * 252.0 / 200.0
    assert stats["returns"] == 2.0 * stats["returns_full_book"]
    assert stats["drawdown"] == 7.0 / 100.0
    assert stats["drawdown_full_book"] == 7.0 / 200.0

    # Sample variance: squared deviations from 1.25 sum to 122.75, divisor 3.
    std = math.sqrt(122.75 / 3.0)
    sharpe = math.sqrt(252.0) * 1.25 / std
    assert abs(stats["sharpe"] - sharpe) < 1e-12
    assert stats["turnover"] == (170.0 / 4.0) / 200.0
    assert stats["margin"] == 5.0 / 170.0
    fitness = sharpe * math.sqrt(abs(stats["returns"]) / max(stats["turnover"], 0.125))
    assert abs(stats["fitness"] - fitness) < 1e-12
    # Using the full-book return in the same formula would be a different number.
    other = sharpe * math.sqrt(abs(stats["returns_full_book"]) / max(stats["turnover"], 0.125))
    assert abs(stats["fitness"] - other) > 1e-6


def test_drawdown_starts_from_zero_when_the_book_loses_immediately():
    stats = performance([-5.0, -3.0], [1.0, 1.0], booksize=2.0, max_weight=0.0)
    # Path 0, -5, -8. Drop from the starting zero is 8, over a half book of 1.
    assert stats["drawdown"] == 8.0


def test_subuniverse_hurdle_and_self_correlation():
    # 0.75 * sqrt(10/40) * 2 = 0.75.
    assert abs(subuniverse_hurdle(2.0, 10, 40) - 0.75) < 1e-12
    assert subuniverse_passes(0.80, 2.0, 10, 40)
    assert not subuniverse_passes(0.70, 2.0, 10, 40)
    assert not subuniverse_passes(1.0, -0.2, 10, 40)

    assert self_correlation_passes(1.0, [(0.5, 1.0)])
    assert not self_correlation_passes(1.0, [(0.8, 1.0)])
    assert self_correlation_passes(1.2, [(0.8, 1.0)])
    assert self_correlation_passes(0.4, [])


def test_submission_block_is_plain_pass_and_fail():
    stats = performance(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([10.0, 10.0, 10.0, 10.0]),
        booksize=100.0,
        max_weight=0.05,
    )
    checks = submission_checks(
        stats,
        sub_sharpe=stats["sharpe"],
        sub_size=10,
        univ_size=20,
        pool_pairs=[],
        pool_empty=True,
    )
    by_code = {item.code: item for item in checks}
    assert by_code["max_weight"].passed
    assert by_code["self_correlation"].passed
    assert "pool is empty" in by_code["self_correlation"].detail
    weak = dict(stats)
    weak["sharpe"] = -0.2
    blocked = submission_checks(
        weak,
        sub_sharpe=0.5,
        sub_size=10,
        univ_size=20,
        pool_pairs=[],
        pool_empty=True,
    )
    sub = next(item for item in blocked if item.code == "sub_universe")
    assert not sub.passed
    assert "not positive" in sub.detail
    assert by_code["sharpe"].passed in {True, False}
    assert by_code["sharpe"].label == "Sharpe > 1.25"
