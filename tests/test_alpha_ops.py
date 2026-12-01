"""Hand-checked time-series and cross-sectional operators."""

import numpy as np

from backtest_system.alpha.ops_cs import (
    group_neutralize,
    group_rank,
    if_else,
    normalize,
    rank,
    scale,
    signed_power,
    winsorize,
    zscore,
)
from backtest_system.alpha.ops_ts import (
    ts_argmax,
    ts_corr,
    ts_covariance,
    ts_decay_linear,
    ts_delay,
    ts_delta,
    ts_mean,
    ts_rank,
    ts_std_dev,
    ts_zscore,
)


def test_delay_and_delta_by_hand():
    values = np.array([[1.0, 2.0], [4.0, 2.0], [7.0, 0.0]])
    delayed = ts_delay(values, 1)
    assert np.isnan(delayed[0]).all()
    np.testing.assert_allclose(delayed[1], [1.0, 2.0])
    np.testing.assert_allclose(delayed[2], [4.0, 2.0])
    delta = ts_delta(values, 1)
    assert np.isnan(delta[0]).all()
    np.testing.assert_allclose(delta[1], [3.0, 0.0])
    np.testing.assert_allclose(delta[2], [3.0, -2.0])


def test_mean_skips_a_window_with_a_hole():
    values = np.array([[1.0], [np.nan], [3.0], [4.0]])
    out = ts_mean(values, 2)
    assert np.isnan(out[0, 0])
    assert np.isnan(out[1, 0])
    assert np.isnan(out[2, 0])
    assert out[3, 0] == 3.5


def test_sample_std_and_zscore():
    # Window [1, 2, 3]. Mean 2. Squared devs 1, 0, 1. Sample variance 1.
    values = np.array([[1.0], [2.0], [3.0], [4.0]])
    spread = ts_std_dev(values, 3)
    assert np.isnan(spread[1, 0])
    assert spread[2, 0] == 1.0
    # Today is 4 against [2, 3, 4]: mean 3, sample std 1, z-score 1.
    scored = ts_zscore(values, 3)
    assert scored[3, 0] == 1.0


def test_rank_in_time_and_argmax_numbering():
    # Newest value 2 sits above one of three observations: average rank 2, / 3.
    series = np.array([[1.0], [3.0], [2.0], [4.0]])
    ranked = ts_rank(series, 3)
    assert abs(ranked[2, 0] - 2.0 / 3.0) < 1e-12
    assert ranked[3, 0] == 1.0

    # Oldest day is 1, today is d. A tie keeps the earlier day.
    peaked = np.array([[1.0], [5.0], [5.0], [0.0]])
    where = ts_argmax(peaked, 3)
    assert where[2, 0] == 2.0  # [1, 5, 5], first 5 is the middle day
    assert where[3, 0] == 1.0  # [5, 5, 0], first 5 is the oldest day


def test_decay_puts_the_largest_weight_on_today():
    # Kernel 1, 2, 3 sums to 6. [0, 0, 6] -> 18/6 = 3.
    values = np.array([[0.0], [0.0], [6.0]])
    out = ts_decay_linear(values, 3)
    assert out[2, 0] == 3.0
    flat = ts_decay_linear(np.array([[1.0], [1.0], [1.0]]), 3)
    assert flat[2, 0] == 1.0


def test_correlation_and_covariance():
    left = np.array([[1.0], [2.0], [3.0], [4.0]])
    right = np.array([[2.0], [4.0], [6.0], [8.0]])
    assert abs(ts_corr(left, right, 4)[3, 0] - 1.0) < 1e-12
    # Deviations of x: -1.5, -0.5, 0.5, 1.5. Of y: twice that.
    # Products sum to 10. Sample covariance is 10/3.
    cov = ts_covariance(left, right, 4)[3, 0]
    assert abs(cov - 10.0 / 3.0) < 1e-12


def test_cross_section_rank_zscore_scale_normalize():
    row = np.array([[10.0, 30.0, 20.0, 20.0]])
    out = rank(row)[0]
    assert abs(out[0] - 0.25) < 1e-12
    assert out[1] == 1.0
    assert abs(out[2] - 0.625) < 1e-12
    assert abs(out[3] - 0.625) < 1e-12

    # Mean 2, sample std 1.
    scored = zscore(np.array([[1.0, 2.0, 3.0]]))[0]
    np.testing.assert_allclose(scored, [-1.0, 0.0, 1.0])

    scaled = scale(np.array([[1.0, -3.0, 0.0]]))[0]
    np.testing.assert_allclose(scaled, [0.25, -0.75, 0.0])

    # Demean to [-1, 0, 1], absolute sum 2.
    centered = normalize(np.array([[1.0, 2.0, 3.0]]))[0]
    np.testing.assert_allclose(centered, [-0.5, 0.0, 0.5])


def test_winsorize_and_groups_and_sign_power():
    # Mean 2.5, sample variance 25, std 5. Width 1 clips 10 down to 7.5.
    clipped = winsorize(np.array([[0.0, 0.0, 0.0, 10.0]]), 1.0)[0]
    np.testing.assert_allclose(clipped, [0.0, 0.0, 0.0, 7.5])

    labels = np.array(["A", "A", "B"])
    neutral = group_neutralize(np.array([[3.0, 1.0, 5.0]]), labels)[0]
    np.testing.assert_allclose(neutral, [1.0, -1.0, 0.0])
    ranked = group_rank(np.array([[3.0, 1.0, 5.0]]), labels)[0]
    assert abs(ranked[0] - 1.0) < 1e-12
    assert abs(ranked[1] - 0.5) < 1e-12
    assert ranked[2] == 1.0

    # Sign stays, so a square of a negative number stays negative.
    powered = signed_power(np.array([-2.0, 3.0]), 2)
    np.testing.assert_allclose(powered, [-4.0, 9.0])

    chosen = if_else(np.array([1.0, 0.0, np.nan]), np.array([5.0, 5.0, 5.0]), 7.0)
    assert chosen[0] == 5.0
    assert chosen[1] == 7.0
    assert np.isnan(chosen[2])
