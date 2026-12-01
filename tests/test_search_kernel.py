"""Kernel against the one-path reference, costs, and look-ahead."""

import numpy as np
import pandas as pd
import pytest

from backtest_system.engine.backtester import run_long_flat
from backtest_system.engine.costs import resolve_costs
from backtest_system.search.costs import costs_for
from backtest_system.search.grid import build_grids, grid_size
from backtest_system.search.indicators import ewm_mean, rolling_mean, wilder_atr
from backtest_system.search.kernel import run_batch
from backtest_system.search.reference import rebalance, run_reference, run_weights
from backtest_system.search.universe import DEFAULT_UNIVERSE
from backtest_system.strategies import MACross, TrendStop


def _prices(n=90, seed=3):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.012, size=n)
    close = 50.0 * np.exp(np.cumsum(rets))
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.002, size=n - 1))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.003, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.003, size=n)))
    return open_, high, low, close


def _frame(open_, high, low, close):
    index = pd.bdate_range("2020-01-01", periods=len(close))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1.0},
        index=index,
    )


def _batch_params(family, rows):
    columns = {}
    keys = rows[0].keys()
    for key in keys:
        values = [row[key] for row in rows]
        if key == "ma":
            columns[key] = np.array([0 if v == "SMA" else 1 for v in values], dtype=np.int64)
        elif key in {"target", "atr_mult"}:
            columns[key] = np.asarray(values, dtype=np.float64)
        else:
            columns[key] = np.asarray(values, dtype=np.int64)
    return columns


CASES = [
    ("ma_cross", {"short": 5, "long": 15, "ma": "SMA"}),
    ("ma_cross", {"short": 4, "long": 12, "ma": "EMA"}),
    ("donchian", {"entry": 10, "exit": 5}),
    ("tsmom", {"lookback": 15, "vol": 10, "skip": 0, "target": 0.2}),
    ("tsmom", {"lookback": 20, "vol": 8, "skip": 3, "target": 0.4}),
    ("atr_stop", {"trend": 12, "atr_period": 7, "atr_mult": 2.5, "ma": "SMA"}),
    ("atr_stop", {"trend": 8, "atr_period": 5, "atr_mult": 3.0, "ma": "EMA"}),
]


@pytest.mark.parametrize("family,params", CASES)
def test_batch_matches_the_reference_loop(family, params):
    open_, high, low, close = _prices()
    costs = costs_for("SPY", "US")
    ref = run_reference(open_, high, low, close, family, params, costs, 50_000.0)
    batch = run_batch(
        open_, high, low, close, family, _batch_params(family, [params]), costs, 50_000.0, collect_equity=True
    )
    assert batch["equity"].shape[1] == 1
    np.testing.assert_allclose(batch["equity"][:, 0], ref["equity"], rtol=1e-8, atol=1e-6)
    assert batch["n_fills"][0] == ref["n_fills"]
    assert batch["sharpe"][0] == pytest.approx(ref["sharpe"], rel=1e-6, abs=1e-8)
    assert batch["max_drawdown"][0] == pytest.approx(ref["max_drawdown"], rel=1e-6, abs=1e-8)
    assert batch["cagr"][0] == pytest.approx(ref["cagr"], rel=1e-6, abs=1e-8)


def test_several_parameters_in_one_batch():
    open_, high, low, close = _prices(seed=11)
    rows = [
        {"short": 5, "long": 12, "ma": "SMA"},
        {"short": 8, "long": 20, "ma": "EMA"},
        {"short": 3, "long": 9, "ma": "SMA"},
    ]
    costs = costs_for("AAPL", "US")
    batch = run_batch(
        open_, high, low, close, "ma_cross", _batch_params("ma_cross", rows), costs, 20_000.0, collect_equity=True
    )
    for i, params in enumerate(rows):
        ref = run_reference(open_, high, low, close, "ma_cross", params, costs, 20_000.0)
        np.testing.assert_allclose(batch["equity"][:, i], ref["equity"], rtol=1e-8, atol=1e-6)


@pytest.mark.parametrize("family,params", CASES)
def test_future_prices_do_not_change_earlier_equity(family, params):
    open_, high, low, close = _prices(n=70, seed=5)
    costs = costs_for("SPY", "US")
    base = run_reference(open_, high, low, close, family, params, costs, 25_000.0)
    cut = 40
    bumped_close = close.copy()
    bumped_high = high.copy()
    bumped_low = low.copy()
    bumped_close[cut:] *= 1.4
    bumped_high[cut:] *= 1.4
    bumped_low[cut:] *= 1.4
    bumped = run_reference(open_, high, low, bumped_close, family, params, costs, 25_000.0)
    # Bar `cut` is the first bar allowed to notice the new close.
    np.testing.assert_allclose(base["equity"][:cut], bumped["equity"][:cut], rtol=1e-10, atol=1e-8)
    batch = run_batch(
        open_, high, bumped_low, bumped_close, family, _batch_params(family, [params]), costs, 25_000.0,
        collect_equity=True,
    )
    np.testing.assert_allclose(batch["equity"][:cut, 0], base["equity"][:cut], rtol=1e-8, atol=1e-6)


def test_us_costs_match_the_engine_for_long_flat():
    open_, high, low, close = _prices(n=40, seed=9)
    weights = np.zeros(len(close))
    weights[5:25] = 1.0
    costs = costs_for("SPY", "US", commission_bps=10, slippage_bps=5)
    equity = run_weights(open_, close, weights, costs, 100_000.0)
    resolved = resolve_costs(symbol="SPY", market="US", commission_bps=10, slippage_bps=5)
    index = pd.RangeIndex(len(close))
    engine, _trades = run_long_flat(100_000.0, resolved, index, open_, close, weights.astype(int))
    np.testing.assert_allclose(equity, engine, rtol=1e-8, atol=1e-5)


def test_taiwan_etf_tax_is_charged_on_the_sell():
    open_ = np.array([100.0, 100.0, 100.0, 110.0])
    close = np.array([100.0, 105.0, 108.0, 110.0])
    weights = np.array([1.0, 1.0, 0.0, 0.0])
    costs = costs_for("0050.TW", "TW", slippage_bps=0)
    equity = run_weights(open_, close, weights, costs, 1_000_000.0)
    resolved = resolve_costs(symbol="0050.TW", market="TW", slippage_bps=0)
    engine, trades = run_long_flat(1_000_000.0, resolved, pd.RangeIndex(4), open_, close, weights.astype(int))
    np.testing.assert_allclose(equity, engine, rtol=1e-8, atol=1e-4)
    sells = [row for row in trades if row["action"] == "SELL"]
    buys = [row for row in trades if row["action"] == "BUY"]
    assert sells and buys
    assert sells[0]["fee"] > buys[0]["fee"]


def test_higher_commission_lowers_terminal_wealth_when_the_book_trades():
    open_, high, low, close = _prices(n=60, seed=2)
    cheap = costs_for("SPY", "US", commission_bps=0, slippage_bps=0)
    costly = costs_for("SPY", "US", commission_bps=50, slippage_bps=20)
    params = {"short": 4, "long": 12, "ma": "SMA"}
    left = run_reference(open_, high, low, close, "ma_cross", params, cheap, 30_000.0)
    right = run_reference(open_, high, low, close, "ma_cross", params, costly, 30_000.0)
    assert left["n_fills"] > 0
    assert right["final_equity"] < left["final_equity"]


def test_partial_weight_matches_between_scalar_and_batch():
    costs = costs_for("BTC-USD", "US", commission_bps=10, slippage_bps=10)
    rng = np.random.default_rng(1)
    cash = rng.uniform(1_000.0, 50_000.0, size=20)
    shares = rng.uniform(0.0, 5.0, size=20)
    weights = rng.uniform(0.0, 1.0, size=20)
    for i in range(20):
        c1, s1, n1 = rebalance(float(cash[i]), float(shares[i]), float(weights[i]), 40.0, costs)
        from backtest_system.search.kernel import rebalance_batch

        c2, s2, n2 = rebalance_batch(
            np.array([cash[i]]), np.array([shares[i]]), np.array([weights[i]]), 40.0, costs, np
        )
        assert c2[0] == pytest.approx(c1, rel=1e-10, abs=1e-6)
        assert s2[0] == pytest.approx(s1, rel=1e-10, abs=1e-8)
        assert n2[0] == pytest.approx(n1, rel=1e-10, abs=1e-6)


def test_ma_and_atr_signals_match_the_existing_strategies():
    open_, high, low, close = _prices(n=80, seed=4)
    frame = _frame(open_, high, low, close)
    ma = MACross(short_window=5, long_window=15, ma_type="SMA").generate_signals(frame).to_numpy()
    ref = run_reference(
        open_, high, low, close, "ma_cross",
        {"short": 5, "long": 15, "ma": "SMA"}, costs_for("SPY", "US"), 10_000.0,
    )
    # A long signal at the close is a fill on the next open, so the book is
    # in the position on the following bar. Compare the signal path itself.
    from backtest_system.search.reference import _Signal

    signal = _Signal("ma_cross", {"short": 5, "long": 15, "ma": "SMA"}, open_, high, low, close, 252)
    got = np.array([signal.at(t) for t in range(len(close))])
    np.testing.assert_array_equal(got, ma)

    trend = TrendStop(trend_window=12, ma_type="SMA", stop_mode="atr", atr_period=7, atr_mult=2.5)
    expected = trend.generate_signals(frame).to_numpy()
    atr = _Signal(
        "atr_stop",
        {"trend": 12, "atr_period": 7, "atr_mult": 2.5, "ma": "SMA"},
        open_, high, low, close, 252,
    )
    got_atr = np.array([atr.at(t) for t in range(len(close))])
    np.testing.assert_array_equal(got_atr, expected)
    assert len(ref["equity"]) == len(close)


def test_indicator_helpers_match_pandas():
    close = np.linspace(10, 20, 30) + np.sin(np.arange(30))
    high = close + 0.4
    low = close - 0.4
    series = pd.Series(close)
    np.testing.assert_allclose(rolling_mean(close, 5), series.rolling(5).mean().to_numpy(), equal_nan=True)
    np.testing.assert_allclose(ewm_mean(close, 6), series.ewm(span=6, adjust=False).mean().to_numpy())
    frame = pd.DataFrame({"High": high, "Low": low, "Close": close})
    from backtest_system.strategies import wilder_atr as package_atr

    np.testing.assert_allclose(wilder_atr(high, low, close, 5), package_atr(frame, 5).to_numpy())


def test_full_grid_is_at_least_a_million_asset_trials():
    sizes = grid_size("full")
    assert sum(sizes.values()) * len(DEFAULT_UNIVERSE) >= 1_000_000
    quick = build_grids("quick")
    assert sum(len(grid) for grid in quick.values()) < 30


def test_explicit_gpu_request_fails_without_a_device():
    from backtest_system.search.backend import GpuUnavailableError, resolve_backend

    try:
        import cupy
        if int(cupy.cuda.runtime.getDeviceCount()) > 0:
            pytest.skip("a CUDA device is present")
    except Exception:
        pass
    with pytest.raises(GpuUnavailableError):
        resolve_backend("gpu")
    backend = resolve_backend("auto")
    assert backend.name == "numpy"
    assert backend.info.backend == "numpy"
    assert backend.info.numpy_version


def test_gpu_kernel_matches_the_reference_when_a_device_exists():
    cupy = pytest.importorskip("cupy")
    try:
        if int(cupy.cuda.runtime.getDeviceCount()) < 1:
            pytest.skip("no CUDA device")
    except Exception as exc:
        pytest.skip(f"CUDA is not usable: {exc}")
    open_, high, low, close = _prices(n=60, seed=6)
    params = {"entry": 12, "exit": 6}
    costs = costs_for("SPY", "US")
    ref = run_reference(open_, high, low, close, "donchian", params, costs, 40_000.0)
    batch = run_batch(
        open_, high, low, close, "donchian", _batch_params("donchian", [params]), costs, 40_000.0,
        xp=cupy, to_numpy=cupy.asnumpy, collect_equity=True,
    )
    np.testing.assert_allclose(batch["equity"][:, 0], ref["equity"], rtol=1e-6, atol=1e-4)
