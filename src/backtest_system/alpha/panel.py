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


def load_panel(settings) -> tuple[Panel, list[str]]:
    """Pull daily bars through the project's price loader and align them."""
    from backtest_system.alpha.universes import resolve_universe
    from backtest_system.data import fetch_data

    rows, notes = resolve_universe(settings.region, settings.universe, _listed(settings.symbols))
    frames = _fetch_all(rows, settings, fetch_data)
    if not frames:
        raise PanelError(
            "no prices came back. Check the symbols, the dates, and the data provider."
        )
    missing = [symbol for symbol, *_rest in rows if symbol not in frames]
    if missing:
        preview = ", ".join(missing[:8])
        extra = "" if len(missing) <= 8 else f" and {len(missing) - 8} more"
        notes.append(f"no prices for {preview}{extra}")

    kept = [row for row in rows if row[0] in frames]
    dates = _union_dates(frames, kept)
    if len(dates) < 2:
        raise PanelError("need at least two sessions to earn a next-day return")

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
    panel = Panel(
        dates=dates,
        instruments=pd.Index(names, name="instrument"),
        fields=fields,
        groups=groups,
        universe=np.isfinite(fields["close"]) & (fields["close"] > 0),
    )
    notes.append(f"{len(names)} names, {len(dates)} sessions")
    return panel, notes


def _listed(symbols):
    if not symbols:
        return None
    return list(symbols)


def _fetch_all(rows, settings, fetch_data):
    from concurrent.futures import ThreadPoolExecutor

    symbols = []
    seen = set()
    for symbol, *_rest in rows:
        if symbol not in seen:
            seen.add(symbol)
            symbols.append(symbol)

    def one(symbol):
        frame = fetch_data(symbol, settings.start, settings.end, settings.provider)
        return symbol, frame

    found = {}
    workers = min(4, max(len(symbols), 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for symbol, frame in pool.map(one, symbols):
            if frame is None or frame.empty:
                continue
            found[symbol] = _normalize_frame(frame)
    return found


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
