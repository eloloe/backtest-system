"""Trend and allocation strategies that sit next to the original set.

Each class is a long-or-flat signal, or a book that names target weights.
Weights are decided on the close and filled at the next open. A one-line
description lives in ``BLURB``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from backtest_system.strategies.base import BaseStrategy, wilder_atr


def blurb(key: str) -> str:
    return BLURB.get(key, "")


def default_universe(key: str) -> list[str]:
    return list(UNIVERSE.get(key, ["SPY"]))


BLURB = {
    "buy_and_hold": "從頭到尾持有。",
    "ma_cross": "短均線在長均線上面就持有。",
    "ema_cross": "快的指數均線在慢的上面就持有。",
    "donchian": "收盤創一段新高就持有，跌破一段新低就出場。",
    "turtle": "突破進場，用波動決定買多少，並從進場價設停損。",
    "keltner": "收盤站上通道上緣就持有，跌回中線就出場。",
    "bollinger_breakout": "收盤站上布林上軌就持有，跌回中線就出場。",
    "tsmom": "過去一年上漲才持有，波動大就少買。",
    "cross_section": "定期換成最近比較強的幾檔。",
    "etf_rotation": "每月換成過去一年較強的 ETF。",
    "dual_momentum": "先挑最強的；它自己也在漲才持有，否則現金。",
    "supertrend": "收盤在趨勢線上面就持有。",
    "adx": "趨勢夠明顯、而且多方較強才持有。",
    "rsi": "跌深了就買，漲多了就賣。",
    "bollinger": "跌破下軌就買，站上上軌就賣。",
    "macd": "快線向上穿越慢線就持有。",
    "trend_stop": "順著均線持有，從高點回落就停損。",
    "risk_parity": "波動大的少拿，波動小的多拿。",
    "core_satellite": "一開始把資金切開，之後各算各的。",
}

UNIVERSE = {
    "cross_section": ["AAPL", "MSFT", "GOOGL", "AMZN"],
    "core_satellite": ["AAPL", "MSFT", "GOOGL", "AMZN"],
    "etf_rotation": ["SPY", "QQQ", "IWM", "EFA", "TLT"],
    "dual_momentum": ["SPY", "EFA", "AGG"],
    "risk_parity": ["SPY", "IEF", "GLD"],
}

PARAMS = {
    "ema_cross": {"fast", "slow"},
    "donchian": {"entry", "exit"},
    "turtle": {"entry", "exit", "atr_period", "atr_mult", "risk_fraction"},
    "keltner": {"period", "atr_mult"},
    "bollinger_breakout": {"period", "std_dev"},
    "tsmom": {"lookback", "skip", "vol_lookback", "target_vol", "rebalance_months"},
    "etf_rotation": {"top_n", "lookback", "skip", "rebalance_months"},
    "dual_momentum": {"lookback", "skip", "rebalance_months"},
    "supertrend": {"period", "multiplier"},
    "adx": {"period", "threshold"},
    "risk_parity": {"vol_lookback", "rebalance_months"},
}

GRIDS = {
    "ema_cross": (
        {"fast": 12, "slow": 26},
        {"fast": 10, "slow": 30},
    ),
    "donchian": (
        {"entry": 20, "exit": 10},
        {"entry": 55, "exit": 20},
    ),
    "turtle": (
        {"entry": 20, "exit": 10, "atr_period": 20, "atr_mult": 2.0, "risk_fraction": 0.01},
        {"entry": 55, "exit": 20, "atr_period": 20, "atr_mult": 2.0, "risk_fraction": 0.01},
    ),
    "keltner": (
        {"period": 20, "atr_mult": 2.0},
        {"period": 20, "atr_mult": 1.5},
    ),
    "bollinger_breakout": (
        {"period": 20, "std_dev": 2.0},
        {"period": 20, "std_dev": 2.5},
    ),
    "tsmom": (
        {"lookback": 252, "skip": 21, "vol_lookback": 63, "target_vol": 0.10, "rebalance_months": 1},
        {"lookback": 126, "skip": 21, "vol_lookback": 63, "target_vol": 0.15, "rebalance_months": 1},
    ),
    "etf_rotation": (
        {"top_n": 1, "lookback": 252, "skip": 21, "rebalance_months": 1},
        {"top_n": 2, "lookback": 126, "skip": 21, "rebalance_months": 1},
    ),
    "dual_momentum": (
        {"lookback": 252, "skip": 21, "rebalance_months": 1},
        {"lookback": 126, "skip": 21, "rebalance_months": 1},
    ),
    "supertrend": (
        {"period": 10, "multiplier": 3.0},
        {"period": 14, "multiplier": 2.0},
    ),
    "adx": (
        {"period": 14, "threshold": 20},
        {"period": 14, "threshold": 25},
    ),
    "risk_parity": (
        {"vol_lookback": 63, "rebalance_months": 1},
        {"vol_lookback": 126, "rebalance_months": 3},
    ),
}


class EMACross(BaseStrategy):
    """快的指數均線在慢的上面就持有。"""

    def __init__(self, fast: int = 12, slow: int = 26):
        self.fast = _as_int("fast", fast, 2)
        self.slow = _as_int("slow", slow, self.fast + 1)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"].astype(float)
        fast = close.ewm(span=self.fast, adjust=False).mean()
        slow = close.ewm(span=self.slow, adjust=False).mean()
        signal = pd.Series(0, index=data.index, dtype=int)
        signal[fast > slow] = 1
        signal[fast.isna() | slow.isna()] = 0
        return signal


class DonchianBreakout(BaseStrategy):
    """收盤創一段新高就持有，跌破一段新低就出場。"""

    def __init__(self, entry: int = 20, exit: int = 10):
        self.entry = _as_int("entry", entry, 2)
        self.exit = _as_int("exit", exit, 2)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"].astype(float)
        enter = close > close.rolling(self.entry).max().shift(1)
        leave = close < close.rolling(self.exit).min().shift(1)
        return _hold(close.index, enter, leave)


class Turtle(BaseStrategy):
    """突破進場。部位是帳戶的一小段風險除以 ATR，停損設在進場價下方。"""

    manages_book = True

    def __init__(
        self,
        entry: int = 20,
        exit: int = 10,
        atr_period: int = 20,
        atr_mult: float = 2.0,
        risk_fraction: float = 0.01,
    ):
        self.entry = _as_int("entry", entry, 2)
        self.exit = _as_int("exit", exit, 2)
        self.atr_period = _as_int("atr_period", atr_period, 2)
        self.atr_mult = _positive("atr_mult", atr_mult)
        self.risk_fraction = _positive("risk_fraction", risk_fraction)
        if self.risk_fraction > 1:
            raise ValueError("risk_fraction must be <= 1")

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        raise ValueError("turtle sizes a book; it does not emit a single 0/1 signal")

    def run_book(self, prices, symbols, start, end, **kwargs):
        names = [str(symbol) for symbol in symbols]
        series = {}
        for symbol in names:
            frame = prices.get(symbol)
            if frame is None or frame.empty:
                continue
            series[symbol] = _turtle_weight(
                frame,
                entry=self.entry,
                exit_n=self.exit,
                atr_period=self.atr_period,
                atr_mult=self.atr_mult,
                risk=self.risk_fraction,
            )
        weights = _combine(series, names)
        note = (
            f"海龜：{self.entry} 日突破進場，{self.exit} 日新低或 "
            f"{self.atr_mult:g} 倍 ATR 停損出場。"
            f"每檔風險約帳戶的 {self.risk_fraction:.1%}。"
        )
        return _run_weights(prices, names, weights, start, end, kwargs, [note])


class KeltnerBreakout(BaseStrategy):
    """收盤站上通道上緣就持有，跌回中線就出場。"""

    def __init__(self, period: int = 20, atr_mult: float = 2.0):
        self.period = _as_int("period", period, 2)
        self.atr_mult = _positive("atr_mult", atr_mult)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"].astype(float)
        mid = close.ewm(span=self.period, adjust=False).mean()
        upper = mid + self.atr_mult * wilder_atr(data, self.period)
        enter = close > upper
        leave = close < mid
        return _hold(close.index, enter, leave)


class BollingerBreakout(BaseStrategy):
    """收盤站上布林上軌就持有，跌回中線就出場。"""

    def __init__(self, period: int = 20, std_dev: float = 2.0):
        self.period = _as_int("period", period, 2)
        self.std_dev = _positive("std_dev", std_dev)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"].astype(float)
        mid = close.rolling(self.period).mean()
        upper = mid + self.std_dev * close.rolling(self.period).std()
        return _hold(close.index, close > upper, close < mid)


class Supertrend(BaseStrategy):
    """收盤在趨勢線上面就持有。"""

    def __init__(self, period: int = 10, multiplier: float = 3.0):
        self.period = _as_int("period", period, 2)
        self.multiplier = _positive("multiplier", multiplier)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"].astype(float)
        high = data["High"].astype(float) if "High" in data.columns else close
        low = data["Low"].astype(float) if "Low" in data.columns else close
        atr = wilder_atr(data, self.period)
        basic_up = ((high + low) / 2.0 + self.multiplier * atr).to_numpy(dtype=float)
        basic_dn = ((high + low) / 2.0 - self.multiplier * atr).to_numpy(dtype=float)
        final_up = basic_up.copy()
        final_dn = basic_dn.copy()
        prices = close.to_numpy(dtype=float)
        direction = np.zeros(len(close), dtype=int)
        for i in range(1, len(close)):
            if not math.isfinite(prices[i]) or not math.isfinite(final_up[i]):
                direction[i] = 0
                continue
            if not (basic_up[i] < final_up[i - 1] or prices[i - 1] > final_up[i - 1]):
                final_up[i] = final_up[i - 1]
            if not (basic_dn[i] > final_dn[i - 1] or prices[i - 1] < final_dn[i - 1]):
                final_dn[i] = final_dn[i - 1]
            if direction[i - 1] == 0:
                direction[i] = 1 if prices[i] > final_up[i] else 0
            else:
                direction[i] = 0 if prices[i] < final_dn[i] else 1
        return pd.Series(direction, index=close.index, dtype=int)


class ADXTrend(BaseStrategy):
    """趨勢夠明顯、而且多方較強才持有。"""

    def __init__(self, period: int = 14, threshold: float = 20.0):
        self.period = _as_int("period", period, 2)
        self.threshold = _positive("threshold", threshold)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        adx, plus_di, minus_di = _adx(data, self.period)
        long = (adx >= self.threshold) & (plus_di > minus_di)
        signal = long.fillna(False).astype(int)
        signal.index = data.index
        return signal


class TimeSeriesMomentum(BaseStrategy):
    """過去一年上漲才持有，部位跟波動成反比。每月調一次。"""

    manages_book = True

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        vol_lookback: int = 63,
        target_vol: float = 0.10,
        rebalance_months: int = 1,
    ):
        self.lookback = _as_int("lookback", lookback, 2)
        self.skip = _as_int("skip", skip, 0)
        self.vol_lookback = _as_int("vol_lookback", vol_lookback, 2)
        self.target_vol = _positive("target_vol", target_vol)
        self.rebalance_months = _as_int("rebalance_months", rebalance_months, 1)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        raise ValueError("tsmom sizes a book; it does not emit a single 0/1 signal")

    def run_book(self, prices, symbols, start, end, **kwargs):
        names = [str(symbol) for symbol in symbols]
        rows, dates = _rebalance_rows(prices, names, start, end, self.rebalance_months)
        records = []
        for as_of in dates:
            row = {}
            for symbol in names:
                close = _closes_through(prices.get(symbol), as_of)
                momentum = _momentum(close, self.lookback, self.skip)
                vol = _annual_vol(close, self.vol_lookback)
                if momentum > 0 and vol > 0:
                    row[symbol] = min(1.0, self.target_vol / vol)
                else:
                    row[symbol] = 0.0
            records.append(_cap(row, names))
        weights = _frame(records, dates, names)
        note = (
            f"時間序列動能：過去 {self.lookback} 個交易日、略過最近 {self.skip} 日。"
            f"上漲才持有，目標波動約 {self.target_vol:.0%}。"
        )
        return _run_weights(prices, names, weights, start, end, kwargs, [note])


class ETFRotation(BaseStrategy):
    """每月換成過去一年較強的幾檔。"""

    manages_book = True

    def __init__(
        self,
        top_n: int = 1,
        lookback: int = 252,
        skip: int = 21,
        rebalance_months: int = 1,
    ):
        self.top_n = _as_int("top_n", top_n, 1)
        self.lookback = _as_int("lookback", lookback, 2)
        self.skip = _as_int("skip", skip, 0)
        self.rebalance_months = _as_int("rebalance_months", rebalance_months, 1)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        raise ValueError("etf_rotation ranks a book; it does not emit a single 0/1 signal")

    def run_book(self, prices, symbols, start, end, **kwargs):
        names = [str(symbol) for symbol in symbols]
        _rows, dates = _rebalance_rows(prices, names, start, end, self.rebalance_months)
        records = []
        for as_of in dates:
            scored = []
            for symbol in names:
                momentum = _momentum(_closes_through(prices.get(symbol), as_of), self.lookback, self.skip)
                if math.isfinite(momentum):
                    scored.append((momentum, symbol))
            scored.sort(key=lambda item: (-item[0], item[1]))
            picked = [symbol for _mom, symbol in scored[: self.top_n]]
            weight = 1.0 / len(picked) if picked else 0.0
            records.append({symbol: (weight if symbol in picked else 0.0) for symbol in names})
        weights = _frame(records, dates, names)
        note = f"ETF 輪動：持有過去 {self.lookback} 日較強的前 {self.top_n} 檔，略過最近 {self.skip} 日。"
        return _run_weights(prices, names, weights, start, end, kwargs, [note])


class DualMomentum(BaseStrategy):
    """先挑最強的；它自己也在漲才持有，否則現金。"""

    manages_book = True

    def __init__(self, lookback: int = 252, skip: int = 21, rebalance_months: int = 1):
        self.lookback = _as_int("lookback", lookback, 2)
        self.skip = _as_int("skip", skip, 0)
        self.rebalance_months = _as_int("rebalance_months", rebalance_months, 1)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        raise ValueError("dual_momentum ranks a book; it does not emit a single 0/1 signal")

    def run_book(self, prices, symbols, start, end, **kwargs):
        names = [str(symbol) for symbol in symbols]
        _rows, dates = _rebalance_rows(prices, names, start, end, self.rebalance_months)
        records = []
        for as_of in dates:
            scored = []
            for symbol in names:
                momentum = _momentum(_closes_through(prices.get(symbol), as_of), self.lookback, self.skip)
                if math.isfinite(momentum):
                    scored.append((momentum, symbol))
            row = {symbol: 0.0 for symbol in names}
            if scored:
                scored.sort(key=lambda item: (-item[0], item[1]))
                best_return, best = scored[0]
                if best_return > 0:
                    row[best] = 1.0
            records.append(row)
        weights = _frame(records, dates, names)
        note = "雙重動能：相對最強、而且本身上漲才全額持有，否則現金。"
        return _run_weights(prices, names, weights, start, end, kwargs, [note])


class RiskParity(BaseStrategy):
    """波動大的少拿，波動小的多拿。每月調一次。"""

    manages_book = True

    def __init__(self, vol_lookback: int = 63, rebalance_months: int = 1):
        self.vol_lookback = _as_int("vol_lookback", vol_lookback, 2)
        self.rebalance_months = _as_int("rebalance_months", rebalance_months, 1)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        raise ValueError("risk_parity sizes a book; it does not emit a single 0/1 signal")

    def run_book(self, prices, symbols, start, end, **kwargs):
        names = [str(symbol) for symbol in symbols]
        _rows, dates = _rebalance_rows(prices, names, start, end, self.rebalance_months)
        records = []
        for as_of in dates:
            inverse = {}
            for symbol in names:
                vol = _annual_vol(_closes_through(prices.get(symbol), as_of), self.vol_lookback)
                if vol > 0:
                    inverse[symbol] = 1.0 / vol
            total = sum(inverse.values())
            if total <= 0:
                records.append({symbol: 0.0 for symbol in names})
            else:
                records.append({symbol: inverse.get(symbol, 0.0) / total for symbol in names})
        weights = _frame(records, dates, names)
        note = f"風險平價：用過去 {self.vol_lookback} 日的波動倒數分配，加總為 1。"
        return _run_weights(prices, names, weights, start, end, kwargs, [note])


def build(key: str, raw: Mapping) -> BaseStrategy:
    if key == "ema_cross":
        return EMACross(fast=int(raw.get("fast", 12)), slow=int(raw.get("slow", 26)))
    if key == "donchian":
        return DonchianBreakout(entry=int(raw.get("entry", 20)), exit=int(raw.get("exit", 10)))
    if key == "turtle":
        return Turtle(
            entry=int(raw.get("entry", 20)),
            exit=int(raw.get("exit", 10)),
            atr_period=int(raw.get("atr_period", 20)),
            atr_mult=float(raw.get("atr_mult", 2.0)),
            risk_fraction=float(raw.get("risk_fraction", 0.01)),
        )
    if key == "keltner":
        return KeltnerBreakout(period=int(raw.get("period", 20)), atr_mult=float(raw.get("atr_mult", 2.0)))
    if key == "bollinger_breakout":
        return BollingerBreakout(period=int(raw.get("period", 20)), std_dev=float(raw.get("std_dev", 2.0)))
    if key == "tsmom":
        return TimeSeriesMomentum(
            lookback=int(raw.get("lookback", 252)),
            skip=int(raw.get("skip", 21)),
            vol_lookback=int(raw.get("vol_lookback", 63)),
            target_vol=float(raw.get("target_vol", 0.10)),
            rebalance_months=int(raw.get("rebalance_months", 1)),
        )
    if key == "etf_rotation":
        return ETFRotation(
            top_n=int(raw.get("top_n", 1)),
            lookback=int(raw.get("lookback", 252)),
            skip=int(raw.get("skip", 21)),
            rebalance_months=int(raw.get("rebalance_months", 1)),
        )
    if key == "dual_momentum":
        return DualMomentum(
            lookback=int(raw.get("lookback", 252)),
            skip=int(raw.get("skip", 21)),
            rebalance_months=int(raw.get("rebalance_months", 1)),
        )
    if key == "supertrend":
        return Supertrend(period=int(raw.get("period", 10)), multiplier=float(raw.get("multiplier", 3.0)))
    if key == "adx":
        return ADXTrend(period=int(raw.get("period", 14)), threshold=float(raw.get("threshold", 20)))
    if key == "risk_parity":
        return RiskParity(
            vol_lookback=int(raw.get("vol_lookback", 63)),
            rebalance_months=int(raw.get("rebalance_months", 1)),
        )
    raise ValueError(f"unknown strategy: {key}")


def _hold(index, enter: pd.Series, leave: pd.Series) -> pd.Series:
    position = 0
    signals = []
    for i in range(len(index)):
        step_in = bool(enter.iloc[i]) if pd.notna(enter.iloc[i]) else False
        step_out = bool(leave.iloc[i]) if pd.notna(leave.iloc[i]) else False
        if position == 0 and step_in:
            position = 1
        elif position == 1 and step_out:
            position = 0
        signals.append(position)
    return pd.Series(signals, index=index, dtype=int)


def _turtle_weight(data, *, entry, exit_n, atr_period, atr_mult, risk) -> pd.Series:
    close = data["Close"].astype(float)
    atr = wilder_atr(data, atr_period)
    high = close.rolling(entry).max().shift(1)
    low = close.rolling(exit_n).min().shift(1)
    in_pos = False
    armed = True
    stop = None
    weight = 0.0
    values = []
    for i in range(len(close)):
        price = close.iloc[i]
        band = high.iloc[i]
        floor = low.iloc[i]
        width = atr.iloc[i]
        if pd.isna(price):
            values.append(0.0)
            continue
        if not in_pos:
            if pd.notna(band) and float(price) < float(band):
                armed = True
            if armed and pd.notna(band) and pd.notna(width) and float(price) > float(band) and float(width) > 0:
                in_pos = True
                armed = False
                unit = risk / (float(width) / float(price))
                weight = min(1.0, unit)
                stop = float(price) - atr_mult * float(width)
            else:
                weight = 0.0
        else:
            hit_stop = stop is not None and float(price) < stop
            hit_exit = pd.notna(floor) and float(price) < float(floor)
            if hit_stop or hit_exit:
                in_pos = False
                weight = 0.0
                stop = None
                armed = pd.isna(band) or float(price) < float(band)
        values.append(weight)
    return pd.Series(values, index=close.index, dtype=float)


def _adx(data: pd.DataFrame, period: int):
    close = data["Close"].astype(float)
    high = data["High"].astype(float) if "High" in data.columns else close
    low = data["Low"].astype(float) if "Low" in data.columns else close
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = wilder_atr(data, period).replace(0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx, plus_di, minus_di


def _combine(series: dict[str, pd.Series], symbols: Sequence[str]) -> pd.DataFrame:
    frames = [item.rename(symbol) for symbol, item in series.items() if item is not None and len(item)]
    if not frames:
        return pd.DataFrame(columns=list(symbols))
    wide = pd.concat(frames, axis=1).sort_index().ffill().fillna(0.0)
    for symbol in symbols:
        if symbol not in wide.columns:
            wide[symbol] = 0.0
    wide = wide.loc[:, list(symbols)]
    totals = wide.sum(axis=1)
    over = totals > 1.0
    if over.any():
        wide.loc[over] = wide.loc[over].div(totals[over], axis=0)
    return _changes(wide)


def _changes(wide: pd.DataFrame) -> pd.DataFrame:
    kept = []
    previous = None
    for stamp, row in wide.iterrows():
        key = tuple(round(float(row[col]), 6) for col in wide.columns)
        if key != previous:
            kept.append((stamp, row))
            previous = key
    if not kept:
        return wide.iloc[0:0]
    frame = pd.DataFrame([row for _stamp, row in kept], index=pd.DatetimeIndex([stamp for stamp, _row in kept]))
    frame.index.name = wide.index.name
    return frame


def _rebalance_rows(prices, symbols, start, end, every: int):
    from backtest_system.engine.portfolio import month_end_dates

    start_day = pd.Timestamp(start).normalize()
    end_day = pd.Timestamp(end).normalize()
    calendar = pd.DatetimeIndex([])
    for symbol in symbols:
        frame = prices.get(symbol)
        if frame is None or frame.empty:
            continue
        calendar = calendar.union(pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None).normalize())
    dates = [
        stamp
        for stamp in month_end_dates(calendar.sort_values(), start_day, end_day, every=every)
        if start_day <= stamp < end_day
    ]
    return calendar, dates


def _frame(records: list[dict], dates: list, symbols: Sequence[str]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=list(symbols))
    return pd.DataFrame(records, index=pd.DatetimeIndex(dates)).loc[:, list(symbols)]


def _run_weights(prices, symbols, weights, start, end, kwargs, notes: list[str]):
    from backtest_system.engine.portfolio import simulate_target_weights

    book = simulate_target_weights(
        prices,
        weights,
        list(symbols),
        start,
        end,
        initial_capital=kwargs["initial_capital"],
        commission=kwargs.get("commission", 0.001),
        slippage=kwargs.get("slippage", 0.0005),
        market=kwargs.get("market"),
        backtester_kwargs=kwargs.get("backtester_kwargs"),
    )
    book.notes = list(notes) + list(book.notes)
    return book


def _cap(row: dict, symbols: Sequence[str]) -> dict:
    total = sum(row.get(symbol, 0.0) for symbol in symbols)
    if total <= 1:
        return {symbol: float(row.get(symbol, 0.0)) for symbol in symbols}
    return {symbol: float(row.get(symbol, 0.0)) / total for symbol in symbols}


def _closes_through(frame: pd.DataFrame | None, as_of: pd.Timestamp) -> pd.Series:
    if frame is None or frame.empty or "Close" not in frame.columns:
        return pd.Series(dtype=float)
    close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    index = pd.DatetimeIndex(pd.to_datetime(close.index))
    if index.tz is not None:
        index = pd.DatetimeIndex(index.strftime("%Y-%m-%d"))
    close.index = index.normalize()
    close = close[close.index <= pd.Timestamp(as_of).normalize()]
    close = close[~close.index.duplicated(keep="last")].sort_index()
    return close.astype(float)


def _momentum(close: pd.Series, lookback: int, skip: int) -> float:
    if len(close) <= lookback + skip:
        return math.nan
    end = float(close.iloc[-1 - skip])
    start = float(close.iloc[-1 - skip - lookback])
    if not math.isfinite(start) or start <= 0 or not math.isfinite(end):
        return math.nan
    return end / start - 1.0


def _annual_vol(close: pd.Series, window: int) -> float:
    returns = close.pct_change().dropna()
    if len(returns) < 2:
        return math.nan
    sample = returns.iloc[-window:]
    if len(sample) < 2:
        return math.nan
    vol = float(sample.std(ddof=0) * math.sqrt(252))
    if not math.isfinite(vol) or vol <= 0:
        return math.nan
    return vol


def _as_int(name: str, value, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{name} must be an integer >= {minimum}")
    whole = int(number)
    if whole < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return whole


def _positive(name: str, value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number > 0") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite number > 0")
    return number
