"""Time-series operators along the date axis, one instrument at a time.

A window of ``d`` days is used only when every day in it is finite.
``d`` is floored, the same way a fractional lookback is shortened to a
whole number of sessions. The current day is the last day of the window.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def window_length(d) -> int:
    try:
        value = float(d)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"window must be a number, got {d!r}") from exc
    if not np.isfinite(value):
        raise ValueError("window is not a finite number")
    length = int(np.floor(value))
    if length < 1:
        raise ValueError("window must be at least 1 day")
    return length


def as_panel(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("expected a date by instrument matrix")
    return arr


def _ending(x: np.ndarray, d: int):
    """Windows that end on each date from ``d - 1`` onward. Shape (T-d+1, N, d)."""
    if x.shape[0] < d:
        return None
    return sliding_window_view(x, window_shape=d, axis=0)


def _reduce(x, d, reduce):
    values = as_panel(x)
    length = window_length(d)
    out = np.full(values.shape, np.nan, dtype=float)
    view = _ending(values, length)
    if view is None:
        return out
    reduced = reduce(view)
    valid = np.isfinite(view).all(axis=-1)
    out[length - 1 :] = np.where(valid, reduced, np.nan)
    return out


def ts_delay(x, d):
    """Value from ``d`` sessions ago. The first ``d`` rows are missing."""
    values = as_panel(x)
    length = window_length(d)
    out = np.full(values.shape, np.nan, dtype=float)
    if length < values.shape[0]:
        out[length:] = values[:-length]
    elif length == values.shape[0]:
        # Nothing is ``d`` days before the first row. Still well defined.
        pass
    return out


def ts_delta(x, d):
    """Today minus the value ``d`` sessions ago."""
    values = as_panel(x)
    return values - ts_delay(values, d)


def ts_sum(x, d):
    return _reduce(x, d, lambda view: np.sum(view, axis=-1))


def ts_mean(x, d):
    return _reduce(x, d, lambda view: np.mean(view, axis=-1))


def ts_std_dev(x, d):
    """Sample standard deviation inside the window (divisor ``d - 1``).

    A one-day window has no deviation, so the result is missing.
    """
    length = window_length(d)
    if length < 2:
        return np.full(as_panel(x).shape, np.nan, dtype=float)
    return _reduce(x, length, lambda view: np.std(view, axis=-1, ddof=1))


def ts_min(x, d):
    return _reduce(x, d, lambda view: np.min(view, axis=-1))


def ts_max(x, d):
    return _reduce(x, d, lambda view: np.max(view, axis=-1))


def ts_product(x, d):
    return _reduce(x, d, lambda view: np.prod(view, axis=-1))


def _argmax_from_oldest(view: np.ndarray) -> np.ndarray:
    # Replace holes before argmax. The caller throws the window away unless
    # every entry was finite, so the fill never becomes an answer.
    filled = np.where(np.isfinite(view), view, -np.inf)
    # 0 is the oldest day in the window. Ties keep the earliest day.
    return np.argmax(filled, axis=-1) + 1


def _argmin_from_oldest(view: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(view), view, np.inf)
    return np.argmin(filled, axis=-1) + 1


def ts_argmax(x, d):
    """Which day inside the window holds the maximum.

    Numbering runs from the past toward today: the oldest day is 1 and
    today is ``d``. A tie goes to the earlier day.
    """
    return _reduce(x, d, _argmax_from_oldest)


def ts_argmin(x, d):
    """Which day inside the window holds the minimum. Same numbering as ``ts_argmax``."""
    return _reduce(x, d, _argmin_from_oldest)


def _rank_last(view: np.ndarray) -> np.ndarray:
    """Average rank of the newest value, divided by the window length.

    The result sits in (0, 1]. The newest maximum is 1. Ties share the
    average of the ranks they cover.
    """
    last = view[..., -1][..., None]
    less = np.sum(view < last, axis=-1)
    equal = np.sum(view == last, axis=-1)
    average = less + (equal + 1.0) / 2.0
    return average / view.shape[-1]


def ts_rank(x, d):
    return _reduce(x, d, _rank_last)


def _corr_last(view_x, view_y):
    x = view_x - np.mean(view_x, axis=-1, keepdims=True)
    y = view_y - np.mean(view_y, axis=-1, keepdims=True)
    cov = np.sum(x * y, axis=-1) / (view_x.shape[-1] - 1)
    sx = np.sqrt(np.sum(x * x, axis=-1) / (view_x.shape[-1] - 1))
    sy = np.sqrt(np.sum(y * y, axis=-1) / (view_y.shape[-1] - 1))
    out = np.full(cov.shape, np.nan, dtype=float)
    ok = (sx > 0) & (sy > 0)
    out[ok] = cov[ok] / (sx[ok] * sy[ok])
    return out


def _cov_last(view_x, view_y):
    x = view_x - np.mean(view_x, axis=-1, keepdims=True)
    y = view_y - np.mean(view_y, axis=-1, keepdims=True)
    return np.sum(x * y, axis=-1) / (view_x.shape[-1] - 1)


def _pair(x, y, d, reduce):
    left = as_panel(x)
    right = as_panel(y)
    if left.shape != right.shape:
        raise ValueError("the two series must share a shape")
    length = window_length(d)
    out = np.full(left.shape, np.nan, dtype=float)
    if length < 2 or left.shape[0] < length:
        return out
    vx = _ending(left, length)
    vy = _ending(right, length)
    valid = np.isfinite(vx).all(axis=-1) & np.isfinite(vy).all(axis=-1)
    out[length - 1 :] = np.where(valid, reduce(vx, vy), np.nan)
    return out


def ts_corr(x, y, d):
    """Pearson correlation over the last ``d`` sessions. Sample divisor."""
    return _pair(x, y, d, _corr_last)


def ts_covariance(x, y, d):
    """Sample covariance over the last ``d`` sessions."""
    return _pair(x, y, d, _cov_last)


def ts_zscore(x, d):
    """Today, measured against the mean and sample deviation of its window."""
    values = as_panel(x)
    center = ts_mean(values, d)
    spread = ts_std_dev(values, d)
    out = np.full(values.shape, np.nan, dtype=float)
    ok = np.isfinite(center) & np.isfinite(spread) & (spread > 0) & np.isfinite(values)
    out[ok] = (values[ok] - center[ok]) / spread[ok]
    return out


def linear_kernel(length: int) -> np.ndarray:
    """Weights ``1 .. length`` from oldest to newest, summing to 1.

    Today, the last day, carries the largest weight.
    """
    kernel = np.arange(1, length + 1, dtype=float)
    kernel /= kernel.sum()
    return kernel


def ts_decay_linear(x, d):
    """Linearly weighted average. Today has weight ``d``, then ``d-1``, down to 1."""
    values = as_panel(x)
    length = window_length(d)
    out = np.full(values.shape, np.nan, dtype=float)
    view = _ending(values, length)
    if view is None:
        return out
    kernel = linear_kernel(length)
    mixed = np.einsum("tnk,k->tn", view, kernel)
    valid = np.isfinite(view).all(axis=-1)
    out[length - 1 :] = np.where(valid, mixed, np.nan)
    return out


def decay_weights(weights: np.ndarray, d: int) -> np.ndarray:
    """Same linear weights, applied to a book of positions.

    A missing weight is a flat name (zero), not a hole, because the book
    has to add up. The first days use the kernel that fits the history
    available so far, scaled so those weights still sum to 1.
    """
    values = np.where(np.isfinite(weights), weights, 0.0)
    length = 1 if d is None else int(d)
    if length <= 1:
        return values.copy()
    total_rows = values.shape[0]
    out = np.zeros_like(values)
    head = min(length - 1, total_rows)
    for t in range(head):
        kernel = linear_kernel(t + 1)
        out[t] = values[: t + 1].T @ kernel
    if total_rows >= length:
        kernel = linear_kernel(length)
        view = sliding_window_view(values, window_shape=length, axis=0)
        out[length - 1 :] = np.einsum("tnk,k->tn", view, kernel)
    return out
