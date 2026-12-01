"""Causal indicators shared by the reference loop and the vectorized kernel.

A value at bar ``t`` uses prices through ``t`` only. Rolling channels
exclude the current bar: a Donchian breakout compares today's close with
the prior window, because today's high is at least today's close.
"""

from __future__ import annotations

import numpy as np


def rolling_mean(close: np.ndarray, window: int) -> np.ndarray:
    """Simple moving average. The first ``window - 1`` bars are NaN."""
    close = np.asarray(close, dtype=np.float64)
    out = np.full(close.shape[0], np.nan, dtype=np.float64)
    window = int(window)
    if window < 1 or close.shape[0] < window:
        return out
    csum = np.cumsum(close)
    sums = np.empty(close.shape[0], dtype=np.float64)
    sums[window - 1] = csum[window - 1]
    if close.shape[0] > window:
        sums[window:] = csum[window:] - csum[:-window]
    out[window - 1 :] = sums[window - 1 :] / window
    return out


def ewm_mean(close: np.ndarray, span: int) -> np.ndarray:
    """EMA with ``adjust=False``, alpha ``2 / (span + 1)``. Defined from bar 0."""
    close = np.asarray(close, dtype=np.float64)
    span = int(span)
    if span < 1:
        raise ValueError("span must be >= 1")
    alpha = 2.0 / (span + 1.0)
    out = np.empty(close.shape[0], dtype=np.float64)
    if close.shape[0] == 0:
        return out
    out[0] = close[0]
    for t in range(1, close.shape[0]):
        out[t] = alpha * close[t] + (1.0 - alpha) * out[t - 1]
    return out


def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """Wilder ATR. Bar 0 uses the high-low range; later bars smooth the true range."""
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    period = int(period)
    n = close.shape[0]
    tr = np.empty(n, dtype=np.float64)
    if n == 0:
        return tr
    tr[0] = high[0] - low[0]
    if n > 1:
        prev = close[:-1]
        hl = high[1:] - low[1:]
        hc = np.abs(high[1:] - prev)
        lc = np.abs(low[1:] - prev)
        tr[1:] = np.maximum(hl, np.maximum(hc, lc))
    alpha = 1.0 / period
    out = np.empty(n, dtype=np.float64)
    out[0] = tr[0]
    for t in range(1, n):
        out[t] = alpha * tr[t] + (1.0 - alpha) * out[t - 1]
    return out


def prior_rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    """Max of the previous ``window`` bars, excluding today. NaN until the window exists."""
    return _prior_rolling(values, window, np.maximum)


def prior_rolling_min(values: np.ndarray, window: int) -> np.ndarray:
    return _prior_rolling(values, window, np.minimum)


def _prior_rolling(values: np.ndarray, window: int, reduce) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    window = int(window)
    if window < 1 or n <= window:
        return out
    view = np.lib.stride_tricks.sliding_window_view(values, window)
    # view[i] is values[i:i+window]. The prior window for bar t=window+i is view[i].
    reduced = view[0 : n - window]
    for i in range(window):
        if i == 0:
            acc = reduced[:, 0].copy()
        else:
            acc = reduce(acc, reduced[:, i])
    out[window:] = acc
    return out


def return_prefix(close: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close-to-close simple returns and their prefix sums.

    ``r[0]`` is 0 and is not a return. ``csum[t]`` is the sum of ``r[1]...r[t]``.
    """
    close = np.asarray(close, dtype=np.float64)
    r = np.zeros(close.shape[0], dtype=np.float64)
    if close.shape[0] > 1:
        prev = close[:-1]
        ok = prev != 0
        r[1:] = np.where(ok, close[1:] / np.where(ok, prev, 1.0) - 1.0, np.nan)
    csum = np.cumsum(np.where(np.isfinite(r), r, 0.0))
    csum2 = np.cumsum(np.where(np.isfinite(r), r * r, 0.0))
    return r, csum, csum2
