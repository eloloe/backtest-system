"""A date by instrument panel of daily prices.

``vwap`` is the typical price (high + low + close) / 3. Daily bars do not
carry a real volume-weighted price, so every formula that says ``vwap``
is using that stand-in. ``adv{d}`` is the average of close times volume
over ``d`` sessions. ``returns`` is the close-to-close move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest_system.alpha.ops_ts import ts_mean

ADV_WINDOWS = (5, 10, 15, 20, 30, 40, 60, 120, 180)


class PanelError(ValueError):
    """Prices could not be assembled into a panel."""


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    instruments: pd.Index
    fields: dict[str, np.ndarray]
    groups: dict[str, np.ndarray]
    universe: np.ndarray

    @property
    def close(self) -> np.ndarray:
        return self.fields["close"]

    @classmethod
    def build(
        cls,
        close,
        *,
        open_=None,
        high=None,
        low=None,
        volume=None,
        groups=None,
        names=None,
        dates=None,
    ) -> "Panel":
        prices = np.asarray(close, dtype=float)
        if prices.ndim != 2:
            raise PanelError("close must be a date by instrument matrix")
        rows, cols = prices.shape
        if dates is None:
            index = pd.bdate_range("2020-01-01", periods=rows)
        else:
            index = _naive_dates(dates)
        if len(index) != rows:
            raise PanelError("dates and close have different lengths")
        if names is None:
            labels = [f"S{i}" for i in range(cols)]
        else:
            labels = [str(name) for name in names]
        if len(labels) != cols:
            raise PanelError("names and close have different widths")

        opened = prices if open_ is None else np.asarray(open_, dtype=float)
        high_px = np.maximum(opened, prices) if high is None else np.asarray(high, dtype=float)
        low_px = np.minimum(opened, prices) if low is None else np.asarray(low, dtype=float)
        shares = np.ones_like(prices) if volume is None else np.asarray(volume, dtype=float)
        fields = {
            "open": opened,
            "high": high_px,
            "low": low_px,
            "close": prices,
            "volume": shares,
        }
        derive_fields(fields)
        group_map = _groups(groups, labels)
        mask = np.isfinite(prices) & (prices > 0)
        return cls(
            dates=index,
            instruments=pd.Index(labels, name="instrument"),
            fields=fields,
            groups=group_map,
            universe=mask,
        )

    def subset(self, names: list[str]) -> "Panel":
        positions = [self.instruments.get_loc(name) for name in names]
        idx = np.asarray(positions, dtype=int)
        fields = {key: value[:, idx] for key, value in self.fields.items()}
        groups = {key: np.asarray(value)[idx] for key, value in self.groups.items()}
        return Panel(
            dates=self.dates,
            instruments=self.instruments[idx],
            fields=fields,
            groups=groups,
            universe=self.universe[:, idx],
        )


def derive_fields(fields: dict[str, np.ndarray]) -> None:
    high = fields["high"]
    low = fields["low"]
    close = fields["close"]
    volume = fields["volume"]
    fields["vwap"] = (high + low + close) / 3.0
    fields["dollar_volume"] = close * volume
    returns = np.full_like(close, np.nan)
    if close.shape[0] > 1:
        prev = close[:-1]
        nxt = close[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = nxt / prev - 1.0
        ok = np.isfinite(raw) & np.isfinite(prev) & (prev > 0) & np.isfinite(nxt)
        returns[1:] = np.where(ok, raw, np.nan)
    fields["returns"] = returns
    dollar = fields["dollar_volume"]
    for window in ADV_WINDOWS:
        fields[f"adv{window}"] = ts_mean(dollar, window)


def _groups(groups, names: list[str]) -> dict[str, np.ndarray]:
    if groups is None:
        blank = np.array(["Unclassified"] * len(names), dtype=object)
        return {"sector": blank.copy(), "industry": blank.copy(), "subindustry": blank.copy()}
    out = {}
    for key in ("sector", "industry", "subindustry"):
        if key not in groups:
            out[key] = np.array(["Unclassified"] * len(names), dtype=object)
            continue
        labels = np.asarray(groups[key], dtype=object)
        if len(labels) != len(names):
            raise PanelError(f"{key} labels do not match the instruments")
        out[key] = labels
    return out


def load_panel(settings) -> Panel:
    """Pull daily bars through the project's price loader and align them."""
    from backtest_system.alpha.universes import liquidity_mask, resolve_universe
    from backtest_system.data import fetch_data

    rows, top_n = resolve_universe(settings.region, settings.universe, _listed(settings.symbols))
    frames = _fetch_all(rows, settings, fetch_data)
    if not frames:
        raise PanelError("沒有價格")
    kept = [row for row in rows if row[0] in frames]
    dates = _union_dates(frames, kept)
    if len(dates) < 2:
        raise PanelError("至少需要兩個交易日")

    names = [row[0] for row in kept]
    fields = {
        "open": _column(frames, names, dates, "Open"),
        "high": _column(frames, names, dates, "High"),
        "low": _column(frames, names, dates, "Low"),
        "close": _column(frames, names, dates, "Close"),
        "volume": _column(frames, names, dates, "Volume"),
    }
    derive_fields(fields)
    groups = {
        "sector": np.array([row[1] for row in kept], dtype=object),
        "industry": np.array([row[2] for row in kept], dtype=object),
        "subindustry": np.array([row[3] for row in kept], dtype=object),
    }
    tradable = np.isfinite(fields["close"]) & (fields["close"] > 0)
    if top_n is None:
        universe = tradable
    else:
        ranked = liquidity_mask(
            fields["dollar_volume"],
            dates,
            top_n,
            frequency=getattr(settings, "rank_frequency", "M"),
        )
        universe = tradable & ranked
    return Panel(
        dates=dates,
        instruments=pd.Index(names, name="instrument"),
        fields=fields,
        groups=groups,
        universe=universe,
    )


def _listed(symbols):
    if not symbols:
        return None
    return list(symbols)


def _fetch_all(rows, settings, fetch_data):
    symbols = []
    seen = set()
    for symbol, *_rest in rows:
        if symbol not in seen:
            seen.add(symbol)
            symbols.append(symbol)
    provider = (settings.provider or "yahoo").strip().lower()
    if provider == "yahoo":
        found, missing = _read_cached(symbols, settings)
        if missing:
            print(f"{len(found)} cached, {len(missing)} to fetch", flush=True)
        chunk = 40
        for start_at in range(0, len(missing), chunk):
            found.update(_fetch_yahoo(missing[start_at : start_at + chunk], settings.start, settings.end))
        _store_cache(
            {symbol: frame for symbol, frame in found.items() if symbol in set(missing)},
            settings,
        )
        return found
    return _fetch_threaded(symbols, settings, fetch_data)


def _read_cached(symbols, settings):
    from backtest_system.providers import get_provider

    client = get_provider(settings.provider)
    cached = getattr(client, "cached", None)
    found = {}
    if cached is None:
        return found, list(symbols)
    missing = []
    for symbol in symbols:
        frame = cached(symbol, settings.start, settings.end)
        if frame is None or frame.empty:
            missing.append(symbol)
            continue
        found[symbol] = _normalize_frame(frame)
    return found, missing


def _fetch_threaded(symbols, settings, fetch_data):
    from concurrent.futures import ThreadPoolExecutor

    def one(symbol):
        frame = fetch_data(symbol, settings.start, settings.end, settings.provider)
        if frame is None or frame.empty:
            frame = fetch_data(symbol, settings.start, settings.end, settings.provider)
        return symbol, frame

    found = {}
    workers = min(8, max(len(symbols), 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for symbol, frame in pool.map(one, symbols):
            if frame is None or frame.empty:
                continue
            found[symbol] = _normalize_frame(frame)
    return found


def _fetch_yahoo(symbols, start, end):
    if not symbols:
        return {}
    if len(symbols) == 1:
        return _fetch_yahoo_one(symbols[0], start, end)
    try:
        import yfinance as yf

        data = yf.download(
            symbols,
            start=start,
            end=end,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
    except Exception:
        mid = len(symbols) // 2
        found = _fetch_yahoo(symbols[:mid], start, end)
        found.update(_fetch_yahoo(symbols[mid:], start, end))
        return found
    found = _split_yahoo(data, symbols, start, end)
    missing = [symbol for symbol in symbols if symbol not in found]
    if not missing:
        return found
    if len(missing) == len(symbols):
        mid = len(symbols) // 2
        left = _fetch_yahoo(symbols[:mid], start, end)
        left.update(_fetch_yahoo(symbols[mid:], start, end))
        return left
    found.update(_fetch_yahoo(missing, start, end))
    return found


def _fetch_yahoo_one(symbol, start, end):
    from backtest_system.providers.base import finalize_ohlcv
    import yfinance as yf

    try:
        history = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=True)
        frame = finalize_ohlcv(history, start, end)
    except Exception:
        return {}
    if frame.empty:
        return {}
    return {symbol: frame}


def _split_yahoo(data, symbols, start, end):
    from backtest_system.providers.base import finalize_ohlcv

    found = {}
    if data is None or len(data) == 0:
        return found
    if not isinstance(data.columns, pd.MultiIndex):
        frame = finalize_ohlcv(data, start, end)
        if len(symbols) == 1 and not frame.empty:
            found[symbols[0]] = frame
        return found
    tickers = set(data.columns.get_level_values(0))
    for symbol in symbols:
        if symbol not in tickers:
            continue
        piece = data[symbol].dropna(how="all")
        if piece.empty:
            continue
        try:
            frame = finalize_ohlcv(piece, start, end)
        except Exception:
            continue
        if frame.empty:
            continue
        found[symbol] = frame
    return found


def _store_cache(frames, settings) -> None:
    if not frames:
        return
    from backtest_system.providers import get_provider

    client = get_provider(settings.provider)
    store = getattr(client, "store", None)
    if store is None:
        return
    for symbol, frame in frames.items():
        store(symbol, settings.start, settings.end, frame)


def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.index = _naive_dates(out.index)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _union_dates(frames, rows) -> pd.DatetimeIndex:
    pieces = [frames[row[0]].index for row in rows]
    dates = pieces[0]
    for piece in pieces[1:]:
        dates = dates.union(piece)
    return pd.DatetimeIndex(dates).sort_values()


def _naive_dates(values) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.to_datetime(values))
    if index.tz is not None:
        index = pd.DatetimeIndex(index.strftime("%Y-%m-%d"))
    return index.normalize()


def _column(frames, names, dates, column: str) -> np.ndarray:
    stacks = []
    for name in names:
        series = frames[name][column].reindex(dates).astype(float)
        stacks.append(series.to_numpy(dtype=float))
    return np.column_stack(stacks)
