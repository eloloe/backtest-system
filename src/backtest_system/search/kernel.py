"""Vectorized bar scan over a batch of parameter sets.

State is O(parameters), not O(parameters × bars × assets). Signals that
only need a rolling window are gathered from a stack indexed by the
distinct windows in the batch. That stack is tiny next to the grid.
The time loop itself is the same arithmetic as ``reference.py``; ``xp``
is NumPy or CuPy.

A full ``(parameters, bars, assets)`` tensor is not allocated. Asking
for the equity path of a batch larger than two million cells raises,
which keeps the test hook from becoming the production path.
"""

from __future__ import annotations

import math

import numpy as np

from backtest_system.search.costs import SearchCosts
from backtest_system.search.indicators import (
    ewm_mean,
    prior_rolling_max,
    prior_rolling_min,
    return_prefix,
    rolling_mean,
    wilder_atr,
)

_EQUITY_CELL_LIMIT = 2_000_000


def run_batch(
    open_,
    high,
    low,
    close,
    family: str,
    columns: dict,
    costs: SearchCosts,
    initial_capital: float,
    *,
    start: int = 0,
    end: int | None = None,
    periods: int = 252,
    risk_free_rate: float = 0.0,
    collect_equity: bool = False,
    xp=np,
    to_numpy=None,
) -> dict:
    open_ = np.asarray(open_, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    n = int(close.shape[0])
    end = n if end is None else int(end)
    start = int(start)
    width = _width(columns, family)
    if collect_equity and width * max(end - start, 0) > _EQUITY_CELL_LIMIT:
        raise MemoryError(
            "refusing to materialize an equity path for this batch; "
            "score with running statistics, and keep paths for the shortlist only"
        )
    to_numpy = np.asarray if to_numpy is None else to_numpy
    signal = _BatchSignal(family, columns, high, low, close, periods, xp)
    cash = xp.full(width, float(initial_capital), dtype=xp.float64)
    shares = xp.zeros(width, dtype=xp.float64)
    broker = xp.zeros(width, dtype=xp.float64)
    sum1 = xp.zeros(width, dtype=xp.float64)
    sum2 = xp.zeros(width, dtype=xp.float64)
    count = xp.zeros(width, dtype=xp.float64)
    max_dd = xp.zeros(width, dtype=xp.float64)
    turnover = xp.zeros(width, dtype=xp.float64)
    fills = xp.zeros(width, dtype=xp.float64)
    peak = None
    equity_prev = None
    final = xp.full(width, float(initial_capital), dtype=xp.float64)
    path = []
    mult = float(costs.multiplier)
    for t in range(end):
        in_window = t >= start
        if in_window and t > start and _open_ok(open_[t]):
            before = cash + shares * float(open_[t]) * mult
            cash, shares, traded = rebalance_batch(
                cash, shares, broker, float(open_[t]), costs, xp
            )
            took = traded > 0
            turnover = xp.where(took & (before > 0), turnover + traded / before, turnover)
            fills = xp.where(took, fills + 1.0, fills)
        if in_window:
            final = cash + shares * float(close[t]) * mult
            if equity_prev is None:
                peak = final
                equity_prev = final
            else:
                peak = xp.maximum(peak, final)
                dd = xp.where(peak > 0, final / peak - 1.0, 0.0)
                max_dd = xp.minimum(max_dd, dd)
                raw_r = final / equity_prev - 1.0
                ok = xp.isfinite(raw_r) & xp.isfinite(final) & (equity_prev != 0)
                sum1 = xp.where(ok, sum1 + raw_r, sum1)
                sum2 = xp.where(ok, sum2 + raw_r * raw_r, sum2)
                count = xp.where(ok, count + 1.0, count)
                equity_prev = final
            if collect_equity:
                path.append(np.asarray(to_numpy(final), dtype=np.float64).copy())
        fresh = signal.at(t)
        broker = fresh if in_window else xp.zeros(width, dtype=xp.float64)
    n_bars = max(end - start, 0)
    stats = _finalize(
        final, sum1, sum2, count, max_dd, turnover, fills,
        float(initial_capital), n_bars, periods, risk_free_rate, xp, to_numpy,
    )
    if collect_equity:
        stats["equity"] = np.stack(path, axis=0) if path else np.zeros((0, width))
    return stats


def rebalance_batch(cash, shares, target_w, open_price: float, costs: SearchCosts, xp):
    """Same trades as ``reference.rebalance``, one row per parameter."""
    mult = float(costs.multiplier)
    equity = cash + shares * open_price * mult
    target = xp.clip(target_w, 0.0, 1.0)
    alive = xp.isfinite(equity) & (equity > 0)
    dust_cash = max(costs.flat, costs.minimum, 0.0)
    # Per-row piece of the tolerance. The cash floor is the larger of the
    # schedule minimum and a billionth of equity.
    floor = xp.maximum(xp.full(cash.shape, dust_cash), 1e-9 * xp.maximum(equity, 1.0))
    already_long = (target >= 1.0 - 1e-12) & (shares > 0) & (cash <= floor + 1e-6)
    already_flat = (target <= 1e-12) & (shares <= 1e-12)
    desired = target * equity / (open_price * mult)
    gap = xp.abs(desired - shares) * open_price * mult
    tiny = gap <= xp.maximum(equity, 1.0) * 1e-10
    buy = alive & ~already_long & ~already_flat & ~tiny & (desired > shares)
    sell = alive & ~already_long & ~already_flat & ~tiny & (desired < shares)

    buy_cash, buy_shares, buy_notional = _buy_batch(
        cash, shares, desired, open_price, costs, xp
    )
    sell_cash, sell_shares, sell_notional = _sell_batch(
        cash, shares, desired, open_price, costs, xp
    )
    out_cash = xp.where(buy, buy_cash, xp.where(sell, sell_cash, cash))
    out_shares = xp.where(buy, buy_shares, xp.where(sell, sell_shares, shares))
    traded = xp.where(buy, buy_notional, xp.where(sell, sell_notional, 0.0))
    traded = xp.where(buy | sell, traded, 0.0)
    return out_cash, out_shares, traded


def _buy_batch(cash, shares, desired, open_price, costs: SearchCosts, xp):
    fill = open_price * (1.0 + costs.slippage)
    unit = fill * costs.multiplier
    need = desired - shares
    if costs.minimum > 0 and costs.flat == 0:
        denom = unit * (1.0 + costs.buy_rate)
        q = xp.minimum(need, cash / denom)
        q = xp.maximum(q, 0.0)
        notional = q * unit
        binds = (q > 0) & (notional * costs.buy_rate < costs.minimum)
        q_min = xp.minimum(need, (cash - costs.minimum) / unit)
        q_min = xp.where(cash > costs.minimum, xp.maximum(q_min, 0.0), 0.0)
        q = xp.where(binds, q_min, q)
        q = xp.where(q > 1e-15, q, 0.0)
        notional = q * unit
        fee = xp.where(q > 0, xp.maximum(notional * costs.buy_rate, costs.minimum), 0.0)
        return cash - notional - fee, shares + q, notional
    room = cash - costs.flat
    q = xp.minimum(need, room / (unit * (1.0 + costs.buy_rate)))
    q = xp.where(room > 0, xp.maximum(q, 0.0), 0.0)
    q = xp.where(q > 1e-15, q, 0.0)
    notional = q * unit
    fee = costs.buy_rate * notional + xp.where(q > 0, costs.flat, 0.0)
    return cash - notional - fee, shares + q, notional


def _sell_batch(cash, shares, desired, open_price, costs: SearchCosts, xp):
    fill = open_price * (1.0 - costs.slippage)
    unit = fill * costs.multiplier
    q = xp.minimum(shares - desired, shares)
    q = xp.where(q > 1e-15, q, 0.0)
    notional = q * unit
    if costs.minimum > 0 and costs.flat == 0:
        brokerage = xp.maximum(notional * costs.buy_rate, xp.where(q > 0, costs.minimum, 0.0))
        fee = brokerage + notional * costs.sell_extra
    else:
        fee = costs.buy_rate * notional + xp.where(q > 0, costs.flat, 0.0) + notional * costs.sell_extra
    return cash + notional - fee, shares - q, notional


def _finalize(final, sum1, sum2, count, max_dd, turnover, fills, initial, n_bars, periods, rf, xp, to_numpy):
    n = count
    mean = xp.where(n > 0, sum1 / xp.maximum(n, 1.0), xp.nan)
    var = xp.where(n >= 2, (sum2 - sum1 * sum1 / xp.maximum(n, 1.0)) / (n - 1.0), xp.nan)
    std = xp.sqrt(xp.where(var > 0, var, xp.nan))
    ann_vol = std * math.sqrt(periods)
    sharpe = xp.where(ann_vol > 0, (mean * periods - rf) / ann_vol, xp.nan)
    total = xp.where(xp.isfinite(final), final / initial - 1.0, xp.nan) if initial > 0 else xp.full(final.shape, xp.nan)
    if n_bars > 0 and initial > 0:
        cagr = xp.where(final > 0, (final / initial) ** (periods / n_bars) - 1.0, xp.nan)
    else:
        cagr = xp.full(final.shape, xp.nan)
    ann_turn = turnover * periods / n_bars if n_bars else turnover
    out = {
        "sharpe": to_numpy(sharpe),
        "cagr": to_numpy(cagr),
        "total_return": to_numpy(total),
        "max_drawdown": to_numpy(max_dd),
        "ann_vol": to_numpy(ann_vol),
        "turnover": to_numpy(ann_turn),
        "n_fills": np.asarray(to_numpy(fills), dtype=np.int64),
        "n_obs": np.asarray(to_numpy(count), dtype=np.int64),
        "n_bars": int(n_bars),
        "final_equity": to_numpy(final),
    }
    return {key: np.asarray(value) for key, value in out.items()}


def _open_ok(open_price: float) -> bool:
    return math.isfinite(open_price) and open_price > 0


def _width(columns: dict, family: str) -> int:
    if family == "preset":
        weights = np.asarray(columns["weights"], dtype=np.float64)
        if weights.ndim == 1:
            return 1
        return int(weights.shape[1])
    first = next(iter(columns.values()))
    return int(len(first))


class _BatchSignal:
    def __init__(self, family, columns, high, low, close, periods, xp):
        self.family = family
        self.xp = xp
        self.close_np = close
        self.periods = periods
        self.n = close.shape[0]
        self.width = _width(columns, family)
        if family == "ma_cross":
            self._prep_ma(columns, close, xp)
        elif family == "donchian":
            self._prep_donchian(columns, high, low, xp)
        elif family == "tsmom":
            self._prep_tsmom(columns, close, xp)
        elif family == "atr_stop":
            self._prep_atr(columns, high, low, close, xp)
        elif family == "preset":
            weights = np.asarray(columns["weights"], dtype=np.float64)
            if weights.ndim == 1:
                weights = weights.reshape(-1, 1)
            self.weights = xp.asarray(weights, dtype=xp.float64)
        else:
            raise ValueError(f"unknown family {family}")

    def at(self, t: int):
        family = self.family
        xp = self.xp
        if family == "preset":
            return self.weights[t]
        if family == "ma_cross":
            return self._ma(t)
        if family == "donchian":
            return self._donchian(t)
        if family == "tsmom":
            return self._tsmom(t)
        if family == "atr_stop":
            return self._atr(t)
        raise ValueError(family)

    def _prep_ma(self, columns, close, xp):
        short = np.asarray(columns["short"], dtype=np.int64)
        long = np.asarray(columns["long"], dtype=np.int64)
        ma = np.asarray(columns["ma"], dtype=np.int64)
        self.is_ema = xp.asarray(ma == 1)
        self.sma_fast, self.sma_fast_i = _stack(close, short, rolling_mean, xp)
        self.sma_slow, self.sma_slow_i = _stack(close, long, rolling_mean, xp)
        self.ema_fast, self.ema_fast_i = _stack(close, short, ewm_mean, xp)
        self.ema_slow, self.ema_slow_i = _stack(close, long, ewm_mean, xp)

    def _ma(self, t):
        xp = self.xp
        fast = xp.where(self.is_ema, self.ema_fast[self.ema_fast_i, t], self.sma_fast[self.sma_fast_i, t])
        slow = xp.where(self.is_ema, self.ema_slow[self.ema_slow_i, t], self.sma_slow[self.sma_slow_i, t])
        ok = xp.isfinite(fast) & xp.isfinite(slow)
        return xp.where(ok & (fast > slow), 1.0, 0.0)

    def _prep_donchian(self, columns, high, low, xp):
        entry = np.asarray(columns["entry"], dtype=np.int64)
        exit_ = np.asarray(columns["exit"], dtype=np.int64)
        self.hi, self.hi_i = _stack(high, entry, prior_rolling_max, xp)
        self.lo, self.lo_i = _stack(low, exit_, prior_rolling_min, xp)
        self.held = xp.zeros(entry.shape[0], dtype=xp.float64)

    def _donchian(self, t):
        xp = self.xp
        price = float(self.close_np[t])
        hi = self.hi[self.hi_i, t]
        lo = self.lo[self.lo_i, t]
        enter = (self.held == 0) & xp.isfinite(hi) & (price > hi)
        leave = (self.held == 1) & xp.isfinite(lo) & (price < lo)
        self.held = xp.where(enter, 1.0, xp.where(leave, 0.0, self.held))
        return self.held

    def _prep_tsmom(self, columns, close, xp):
        _r, csum, csum2 = return_prefix(close)
        self.csum = xp.asarray(csum)
        self.csum2 = xp.asarray(csum2)
        self.lookback = xp.asarray(columns["lookback"], dtype=xp.int64)
        self.vol_w = xp.asarray(columns["vol"], dtype=xp.int64)
        self.skip = xp.asarray(columns["skip"], dtype=xp.int64)
        self.target = xp.asarray(columns["target"], dtype=xp.float64)
        self.close_x = xp.asarray(close)

    def _tsmom(self, t):
        xp = self.xp
        end = t - self.skip
        start = end - self.lookback
        n = self.n
        end_c = xp.clip(end, 0, n - 1)
        start_c = xp.clip(start, 0, n - 1)
        price_end = self.close_x[end_c]
        price_start = self.close_x[start_c]
        mom = price_end / price_start - 1.0
        valid = (
            (start >= 0)
            & (end >= 0)
            & (end < n)
            & xp.isfinite(price_start)
            & (price_start != 0)
            & xp.isfinite(price_end)
            & (mom > 0)
        )
        left = t - self.vol_w
        left_c = xp.clip(left, 0, n - 1)
        vol_ok = (self.vol_w >= 2) & (left >= 0) & (t < n)
        s = self.csum[t] - self.csum[left_c]
        ss = self.csum2[t] - self.csum2[left_c]
        var = (ss - s * s / self.vol_w) / (self.vol_w - 1)
        ann = xp.sqrt(xp.where(var > 0, var, xp.nan)) * math.sqrt(self.periods)
        raw = self.target / ann
        weight = xp.minimum(1.0, raw)
        ok = valid & vol_ok & (var > 0) & xp.isfinite(ann) & (ann > 0)
        return xp.where(ok, weight, 0.0)

    def _prep_atr(self, columns, high, low, close, xp):
        trend = np.asarray(columns["trend"], dtype=np.int64)
        period = np.asarray(columns["atr_period"], dtype=np.int64)
        ma = np.asarray(columns["ma"], dtype=np.int64)
        self.is_ema = xp.asarray(ma == 1)
        self.mult = xp.asarray(columns["atr_mult"], dtype=xp.float64)
        self.sma, self.sma_i = _stack(close, trend, rolling_mean, xp)
        self.ema, self.ema_i = _stack(close, trend, ewm_mean, xp)

        def _atr(series, window):
            return wilder_atr(high, low, close, int(window))

        self.atr, self.atr_i = _stack_pair(high, period, _atr, xp)
        width = trend.shape[0]
        self.held = xp.zeros(width, dtype=xp.float64)
        self.armed = xp.ones(width, dtype=xp.float64)
        self.peak = xp.full(width, xp.nan, dtype=xp.float64)

    def _atr(self, t):
        xp = self.xp
        price = float(self.close_np[t])
        line = xp.where(self.is_ema, self.ema[self.ema_i, t], self.sma[self.sma_i, t])
        valid = xp.isfinite(line) & math.isfinite(price)
        above = price > line
        enter = valid & (self.held == 0) & (self.armed == 1) & above
        peak_in = xp.where(xp.isfinite(self.peak), xp.maximum(self.peak, price), price)
        a = self.atr[self.atr_i, t]
        hit = xp.isfinite(a) & (a > 0) & (price < peak_in - self.mult * a)
        leave = valid & (self.held == 1) & (hit | ~above)
        stay = valid & (self.held == 1) & ~leave
        new_held = self.held
        new_held = xp.where(enter, 1.0, new_held)
        new_held = xp.where(leave, 0.0, new_held)
        new_armed = self.armed
        new_armed = xp.where(valid & (self.held == 0) & ~above, 1.0, new_armed)
        new_armed = xp.where(enter, 0.0, new_armed)
        new_armed = xp.where(leave, xp.where(above, 0.0, 1.0), new_armed)
        new_peak = self.peak
        new_peak = xp.where(enter, price, new_peak)
        new_peak = xp.where(stay, peak_in, new_peak)
        new_peak = xp.where(leave, xp.nan, new_peak)
        self.held = xp.where(valid, new_held, self.held)
        self.armed = xp.where(valid, new_armed, self.armed)
        self.peak = xp.where(valid, new_peak, self.peak)
        return xp.where(valid, self.held, 0.0)


def _stack(series, windows, builder, xp):
    windows = np.asarray(windows)
    uniq, index = _codes(windows)
    rows = [builder(series, int(window)) for window in uniq]
    stack = np.vstack(rows) if rows else np.zeros((1, series.shape[0]))
    return xp.asarray(stack), xp.asarray(index, dtype=xp.int64)


def _stack_pair(series, windows, builder, xp):
    """``builder`` ignores its series argument and closes over high/low/close."""
    return _stack(series, windows, builder, xp)


def _codes(values: np.ndarray):
    uniq = []
    mapping = {}
    for value in values.tolist():
        key = int(value)
        if key not in mapping:
            mapping[key] = len(uniq)
            uniq.append(key)
    index = np.fromiter((mapping[int(v)] for v in values.tolist()), dtype=np.int64, count=len(values))
    return uniq, index
