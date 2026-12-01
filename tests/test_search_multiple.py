"""DSR, CSCV, and the bootstrap reality checks. CPU only in CI."""

import math

import numpy as np
import pandas as pd
import pytest

from backtest_system.research.multiple_testing import assess_sharpe, expected_maximum_sharpe
from backtest_system.search.multiple_testing import (
    deflated_sharpe_batch,
    hansen_spa,
    probability_of_backtest_overfitting,
    reality_check,
)


def test_batch_dsr_matches_assess_sharpe():
    rng = np.random.default_rng(4)
    series = rng.normal(0.0008, 0.01, size=400)
    returns = np.column_stack([series, series * 0.5])
    batch = deflated_sharpe_batch(returns, n_trials=25)
    single = assess_sharpe(pd.Series(series), n_trials=25, risk_free_rate=0.0)
    assert batch["dsr"][0] == pytest.approx(single.dsr, rel=1e-6, abs=1e-8)
    assert batch["psr"][0] == pytest.approx(single.psr, rel=1e-6, abs=1e-8)
    assert batch["sharpe"][0] == pytest.approx(single.observed_sharpe, rel=1e-6, abs=1e-8)
    hurdle = expected_maximum_sharpe(25, math.sqrt(single.sharpe_variance))
    assert batch["hurdle"][0] == pytest.approx(hurdle, rel=1e-6, abs=1e-8)
    wider = deflated_sharpe_batch(returns, n_trials=200)
    assert wider["dsr"][0] < batch["dsr"][0]


def test_cscv_is_zero_for_a_dominant_strategy_and_known_for_a_mirror():
    rng = np.random.default_rng(1)
    dominant = np.column_stack([
        np.full(64, 0.01),
        rng.normal(0.0, 0.001, size=64),
        rng.normal(-0.001, 0.001, size=64),
    ])
    clean = probability_of_backtest_overfitting(dominant, slices=4)
    assert clean["pbo"] == 0.0

    block = 8
    blocks = 4
    plus = np.ones(block)
    minus = -np.ones(block)
    left = np.concatenate([plus, plus, minus, minus])
    right = -left
    mirror = np.column_stack([left, right])
    got = probability_of_backtest_overfitting(mirror, slices=blocks)
    assert got["n_combinations"] == 6
    assert got["pbo"] == pytest.approx(1.0 / 3.0)


def test_reality_check_on_degenerate_books():
    zeros = np.zeros((80, 5))
    white = reality_check(zeros, n_boot=30, block_length=5, seed=1)
    assert white["statistic"] == pytest.approx(0.0)
    assert white["p_value"] == pytest.approx(1.0)
    spa = hansen_spa(zeros, n_boot=30, block_length=5, seed=1)
    assert spa["statistic"] == pytest.approx(0.0)
    assert spa["p_value"] == pytest.approx(1.0)

    strong = np.zeros((120, 4))
    strong[:, 0] = 0.02
    white_strong = reality_check(strong, n_boot=25, block_length=8, seed=2)
    assert white_strong["p_value"] == 0.0
    spa_strong = hansen_spa(strong + np.array([0.0, 0.0, 0.0, 0.0]), n_boot=25, block_length=8, seed=2)
    # Constant books have no dispersion on the winner; the studentized stat is huge.
    assert spa_strong["p_value"] == 0.0

    rng = np.random.default_rng(8)
    noise = rng.normal(0.0, 0.01, size=(150, 6))
    noisy = reality_check(noise, n_boot=40, block_length=10, seed=3)
    assert 0.0 <= noisy["p_value"] <= 1.0
    assert math.isfinite(noisy["statistic"])


def test_gpu_multiple_testing_matches_numpy_when_a_device_exists():
    cupy = pytest.importorskip("cupy")
    try:
        if int(cupy.cuda.runtime.getDeviceCount()) < 1:
            pytest.skip("no CUDA device")
    except Exception as exc:
        pytest.skip(f"CUDA is not usable: {exc}")
    rng = np.random.default_rng(5)
    returns = rng.normal(0.0005, 0.01, size=(180, 3))
    cpu = deflated_sharpe_batch(returns, n_trials=10)
    gpu = deflated_sharpe_batch(returns, n_trials=10, xp=cupy)
    np.testing.assert_allclose(gpu["dsr"], cpu["dsr"], rtol=1e-6, atol=1e-8)
