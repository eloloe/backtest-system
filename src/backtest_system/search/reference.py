"""One-parameter reference backtest.

Signal at the close of bar t, fill at the open of bar t+1. Bar t is marked
with the position already on from the previous close. The first bar of a
window does not fill: signals that belong to the warmup are cleared, the
same way ``portfolio.simulate_signals`` zeros them.

This loop is the check on the vectorized kernel. It is not the fast path.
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


def run_reference(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    family: str,
    params: dict,
    costs: SearchCosts,
    initial_capital: float,
    *,
    start: int = 0,
    end: int | None = None,
    periods: int = 252,
    risk_free_rate: float = 0.0,
    collect_equity: bool = True,
) -> dict:
    """Simulate one parameter set. ``start:end`` is the scored window."""
    open_ = np.asarray(open_, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    n = int(close.shape[0])
    end = n if end is None else int(end)
    start = int(start)
    return _run_clean(
        open_, high, low, close, family, params, costs, float(initial_capital),
        start, end, periods, risk_free_rate, collect_equity,
    )


def _run_clean(
    open_, high, low, close, family, params, costs, initial_capital,
    start, end, periods, risk_free_rate, collect_equity,
) -> dict:
    signal = _Signal(family, params, open_, high, low, close, periods)
    cash = float(initial_capital)
    shares = 0.0
    broker = 0.0
    equity_path = []
    sum1 = sum2 = 0.0
    count = 0
    peak = None
    max_dd = 0.0
    turnover = 0.0
    fills = 0
    final = float(initial_capital)
    for t in range(end):
        in_window = start <= t
        if in_window and t > start and _tradable_open(open_[t]):
            before = cash + shares * float(open_[t]) * costs.multiplier
            cash, shares, traded = rebalance(cash, shares, broker, float(open_[t]), costs)
            if traded > 0 and before > 0:
                turnover += traded / before
                fills += 1
        if in_window:
            final = cash + shares * float(close[t]) * costs.multiplier
            if peak is None:
                peak = final
            else:
                peak = max(peak, final)
                if peak > 0:
                    max_dd = min(max_dd, final / peak - 1.0)
            if equity_path:
                prev = equity_path[-1]
                if prev != 0 and math.isfinite(prev) and math.isfinite(final):
                    r = final / prev - 1.0
                    if math.isfinite(r):
                        sum1 += r
                        sum2 += r * r
                        count += 1
            equity_path.append(final)
        raw = signal.at(t)
        broker = raw if in_window else 0.0
    n_bars = max(end - start, 0)
    stats = _stats(
        final, initial_capital, n_bars, sum1, sum2, count, max_dd,
        turnover, fills, periods, risk_free_rate,
    )
    if collect_equity:
        stats["equity"] = np.asarray(equity_path, dtype=np.float64)
    return stats


def run_weights(
    open_: np.ndarray,
    close: np.ndarray,
    weights: np.ndarray,
    costs: SearchCosts,
    initial_capital: float,
    *,
    start: int = 0,
    end: int | None = None,
) -> np.ndarray:
    """Fill a precomputed close-of-bar weight. Used to check costs against ``run_long_flat``."""
    open_ = np.asarray(open_, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n = close.shape[0]
    end = n if end is None else int(end)
    cash = float(initial_capital)
    shares = 0.0
    broker = 0.0
    equity = np.empty(end - start, dtype=np.float64)
    k = 0
    for t in range(end):
        if t >= start:
            if t > start and _tradable_open(open_[t]):
                cash, shares, _traded = rebalance(cash, shares, broker, float(open_[t]), costs)
            equity[k] = cash + shares * float(close[t]) * costs.multiplier
            k += 1
            broker = float(weights[t])
        else:
            broker = 0.0
    return equity


def rebalance(cash: float, shares: float, target_w: float, open_price: float, costs: SearchCosts):
    """Trade toward ``target_w`` of equity marked at the raw open.

    Returns ``(cash, shares, traded_notional)``. A weight already at 0 or 1
    does not churn: all-in keeps the shares, flat stays flat.
    """
    mult = costs.multiplier
    if not _tradable_open(open_price):
        return cash, shares, 0.0
    equity = cash + shares * open_price * mult
    if not math.isfinite(equity) or equity <= 0:
        return cash, shares, 0.0
    target = min(1.0, max(0.0, float(target_w)))
    dust_cash = max(costs.flat, costs.minimum, 1e-9 * max(equity, 1.0))
    if target >= 1.0 - 1e-12 and shares > 0 and cash <= dust_cash + 1e-6:
        return cash, shares, 0.0
    if target <= 1e-12 and shares <= 1e-12:
        return cash, shares, 0.0
    desired = target * equity / (open_price * mult)
    if abs(desired - shares) * open_price * mult <= max(equity, 1.0) * 1e-10:
        return cash, shares, 0.0
    if desired > shares:
        return _buy(cash, shares, desired, open_price, costs)
    return _sell(cash, shares, desired, open_price, costs)


def _buy(cash, shares, desired, open_price, costs: SearchCosts):
    fill = open_price * (1.0 + costs.slippage)
    unit = fill * costs.multiplier
    need = desired - shares
    if unit <= 0 or need <= 0:
        return cash, shares, 0.0
    if costs.minimum > 0 and costs.flat == 0:
        q = min(need, cash / (unit * (1.0 + costs.buy_rate))) if costs.buy_rate >= 0 else 0.0
        if q < 0:
            q = 0.0
        notional = q * unit
        fee = notional * costs.buy_rate
        if 0 < q and fee < costs.minimum:
            if cash <= costs.minimum:
                return cash, shares, 0.0
            q = min(need, (cash - costs.minimum) / unit)
            if q <= 1e-15:
                return cash, shares, 0.0
            notional = q * unit
            fee = costs.minimum
        if q <= 1e-15:
            return cash, shares, 0.0
        return cash - notional - fee, shares + q, notional
    room = cash - costs.flat
    if room <= 0:
        return cash, shares, 0.0
    q = min(need, room / (unit * (1.0 + costs.buy_rate)))
    if q <= 1e-15:
        return cash, shares, 0.0
    notional = q * unit
    fee = costs.buy_rate * notional + costs.flat
    return cash - notional - fee, shares + q, notional


def _sell(cash, shares, desired, open_price, costs: SearchCosts):
    fill = open_price * (1.0 - costs.slippage)
    unit = fill * costs.multiplier
    q = min(shares - desired, shares)
    if unit <= 0 or q <= 1e-15:
        return cash, shares, 0.0
    notional = q * unit
    if costs.minimum > 0 and costs.flat == 0:
        brokerage = max(notional * costs.buy_rate, costs.minimum)
        fee = brokerage + notional * costs.sell_extra
    else:
        fee = costs.buy_rate * notional + costs.flat + notional * costs.sell_extra
    return cash + notional - fee, shares - q, notional


def _tradable_open(open_price: float) -> bool:
    return isinstance(open_price, (int, float)) and math.isfinite(open_price) and open_price > 0


def _stats(final, initial, n_bars, sum1, sum2, count, max_dd, turnover, fills, periods, rf) -> dict:
    sharpe = cagr = ann_vol = total = math.nan
    if initial > 0 and math.isfinite(final):
        total = final / initial - 1.0
        if n_bars > 0 and final > 0:
            cagr = (final / initial) ** (periods / n_bars) - 1.0
    if count >= 2:
        mean = sum1 / count
        var = (sum2 - sum1 * sum1 / count) / (count - 1)
        if var > 0 and math.isfinite(var):
            std = math.sqrt(var)
            ann_vol = std * math.sqrt(periods)
            excess = mean * periods - rf
            sharpe = excess / ann_vol if ann_vol > 0 else math.nan
    ann_turnover = turnover * periods / n_bars if n_bars else 0.0
    return {
        "sharpe": sharpe,
        "cagr": cagr,
        "total_return": total,
        "max_drawdown": max_dd,
        "ann_vol": ann_vol,
        "turnover": ann_turnover,
        "n_fills": int(fills),
        "n_obs": int(count),
        "n_bars": int(n_bars),
        "final_equity": float(final),
    }


class _Signal:
    """Close-of-bar target weight in ``[0, 1]`` for one parameter set."""

    def __init__(self, family, params, open_, high, low, close, periods):
        self.family = family
        self.params = params
        self.close = close
        self.high = high
        self.low = low
        self.periods = periods
        self.held = 0
        self.armed = True
        self.peak = None
        self._prep()

    def _prep(self):
        close = self.close
        p = self.params
        family = self.family
        if family == "ma_cross":
            span_s = int(p["short"])
            span_l = int(p["long"])
            if str(p.get("ma", "SMA")).upper() == "EMA":
                self.fast = ewm_mean(close, span_s)
                self.slow = ewm_mean(close, span_l)
            else:
                self.fast = rolling_mean(close, span_s)
                self.slow = rolling_mean(close, span_l)
        elif family == "donchian":
            self.hi = prior_rolling_max(self.high, int(p["entry"]))
            self.lo = prior_rolling_min(self.low, int(p["exit"]))
        elif family == "tsmom":
            _r, self.csum, self.csum2 = return_prefix(close)
        elif family == "atr_stop":
            window = int(p["trend"])
            if str(p.get("ma", "SMA")).upper() == "EMA":
                self.trend = ewm_mean(close, window)
            else:
                self.trend = rolling_mean(close, window)
            self.atr = wilder_atr(self.high, self.low, close, int(p["atr_period"]))
        elif family == "preset":
            self.weights = np.asarray(p["weights"], dtype=np.float64)
        else:
            raise ValueError(f"unknown family {family}")

    def at(self, t: int) -> float:
        family = self.family
        close = self.close
        if family == "preset":
            return float(self.weights[t])
        if family == "ma_cross":
            fast = self.fast[t]
            slow = self.slow[t]
            if not math.isfinite(fast) or not math.isfinite(slow):
                return 0.0
            return 1.0 if fast > slow else 0.0
        if family == "donchian":
            price = close[t]
            if self.held == 0:
                level = self.hi[t]
                if math.isfinite(level) and price > level:
                    self.held = 1
            else:
                level = self.lo[t]
                if math.isfinite(level) and price < level:
                    self.held = 0
            return float(self.held)
        if family == "tsmom":
            return _tsmom_weight(
                close, self.csum, self.csum2, t,
                int(self.params["lookback"]),
                int(self.params["vol"]),
                int(self.params.get("skip", 0)),
                float(self.params["target"]),
                self.periods,
            )
        if family == "atr_stop":
            return self._atr(t)
        raise ValueError(family)

    def _atr(self, t: int) -> float:
        price = float(self.close[t])
        line = float(self.trend[t])
        if not math.isfinite(price) or not math.isfinite(line):
            return 0.0
        above = price > line
        if self.held == 0:
            if not above:
                self.armed = True
            elif self.armed and above:
                self.held = 1
                self.peak = price
                self.armed = False
            return float(self.held)
        self.peak = price if self.peak is None else max(self.peak, price)
        a = float(self.atr[t])
        mult = float(self.params["atr_mult"])
        hit = math.isfinite(a) and a > 0 and price < self.peak - mult * a
        if hit or not above:
            self.held = 0
            self.peak = None
            self.armed = not above
        return float(self.held)


def _tsmom_weight(close, csum, csum2, t, lookback, vol_w, skip, target, periods) -> float:
    end = t - skip
    start = end - lookback
    if start < 0 or end < 0 or end >= len(close):
        return 0.0
    base = close[start]
    if not math.isfinite(base) or base == 0 or not math.isfinite(close[end]):
        return 0.0
    mom = close[end] / base - 1.0
    if not (mom > 0):
        return 0.0
    if vol_w < 2 or t < vol_w:
        return 0.0
    s = csum[t] - csum[t - vol_w]
    ss = csum2[t] - csum2[t - vol_w]
    var = (ss - s * s / vol_w) / (vol_w - 1)
    if not (var > 0) or not math.isfinite(var):
        return 0.0
    ann = math.sqrt(var) * math.sqrt(periods)
    if not (ann > 0):
        return 0.0
    return float(min(1.0, target / ann))
