"""Shared strategy base and the ATR used by stops and channels."""

from __future__ import annotations

import pandas as pd


class BaseStrategy:
    # True when the strategy sizes a book itself instead of emitting 0/1.
    manages_book = False

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        raise NotImplementedError


def wilder_atr(data: pd.DataFrame, period: int) -> pd.Series:
    """Wilder ATR. Missing High/Low falls back to the close, so the range is the gap."""
    close = data["Close"].astype(float)
    high = data["High"].astype(float) if "High" in data.columns else close
    low = data["Low"].astype(float) if "Low" in data.columns else close
    prev = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - prev).abs(), (low - prev).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False).mean()
