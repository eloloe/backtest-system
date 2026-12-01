"""Cross-sectional operators, plus the same-day arithmetic.

Ranks use average ties and are divided by the number of finite names, so
the result lies in (0, 1]. The largest name on the day is 1. Missing
values stay missing and do not take a rank.
"""

from __future__ import annotations

import numpy as np

from backtest_system.alpha.ops_ts import as_panel


def rank(x):
    values = as_panel(x)
    out = np.full(values.shape, np.nan, dtype=float)
    for t in range(values.shape[0]):
        row = values[t]
        finite = np.isfinite(row)
        count = int(finite.sum())
        if count == 0:
            continue
        picked = row[finite]
        order = np.argsort(picked, kind="mergesort")
        ordered = picked[order]
        ranks = np.empty(count, dtype=float)
        i = 0
        while i < count:
            j = i + 1
            while j < count and ordered[j] == ordered[i]:
                j += 1
            # 1-based ranks i+1 through j, shared as their average.
            ranks[order[i:j]] = (i + 1 + j) / 2.0
            i = j
        out[t, finite] = ranks / count
    return out


def _row_mean_std(x: np.ndarray):
    finite = np.isfinite(x)
    count = finite.sum(axis=1)
    filled = np.where(finite, x, 0.0)
    mean = np.divide(filled.sum(axis=1), count, out=np.zeros(x.shape[0]), where=count > 0)
    centered = np.where(finite, x - mean[:, None], 0.0)
    var = np.divide(
        (centered ** 2).sum(axis=1),
        count - 1,
        out=np.zeros(x.shape[0]),
        where=count > 1,
    )
    return finite, count, mean, np.sqrt(var)


def zscore(x):
    """(value - cross-sectional mean) / sample deviation, per day."""
    values = as_panel(x)
    finite, count, mean, std = _row_mean_std(values)
    ok = finite & (count > 1)[:, None] & (std > 0)[:, None]
    centered = values - mean[:, None]
    out = np.full(values.shape, np.nan, dtype=float)
    np.divide(centered, std[:, None], out=out, where=ok)
    return out


def scale(x, a=1.0):
    """Rescale the day so the sum of absolute values equals ``a``."""
    values = as_panel(x)
    gross = float(a)
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    denom = np.abs(filled).sum(axis=1)
    out = np.zeros_like(filled)
    np.divide(filled, denom[:, None], out=out, where=denom[:, None] > 0)
    out *= gross
    return np.where(finite, out, np.nan)


def normalize(x):
    """Take out the day's mean, then scale so absolute values sum to 1."""
    values = as_panel(x)
    finite, count, mean, _std = _row_mean_std(values)
    centered = np.where(finite & (count > 0)[:, None], values - mean[:, None], np.nan)
    return scale(centered, 1.0)


def winsorize(x, k=4.0):
    """Clip each day to mean ± ``k`` sample deviations. Default ``k`` is 4.

    A day with no spread is left as it is.
    """
    values = as_panel(x)
    width = float(k)
    finite, count, mean, std = _row_mean_std(values)
    lo = mean - width * std
    hi = mean + width * std
    clipped = np.clip(values, lo[:, None], hi[:, None])
    can = (count > 1) & (std > 0)
    out = np.where(finite, values, np.nan)
    return np.where(finite & can[:, None], clipped, out)


def _label_array(labels, n_instruments: int) -> np.ndarray:
    groups = np.asarray(labels)
    if groups.shape != (n_instruments,):
        raise ValueError("groups must provide one label per instrument")
    return groups


def group_neutralize(x, labels):
    """Subtract each group's mean. Missing values are not part of the mean."""
    values = as_panel(x)
    groups = _label_array(labels, values.shape[1])
    out = np.array(values, dtype=float, copy=True)
    for lab in _unique(groups):
        cols = np.flatnonzero(groups == lab)
        block = out[:, cols]
        finite = np.isfinite(block)
        count = finite.sum(axis=1)
        filled = np.where(finite, block, 0.0)
        mean = np.divide(filled.sum(axis=1), count, out=np.zeros(out.shape[0]), where=count > 0)
        out[:, cols] = np.where(finite, block - mean[:, None], np.nan)
    return out


def group_rank(x, labels):
    """Percentile rank inside each group. A group of one is 1."""
    values = as_panel(x)
    groups = _label_array(labels, values.shape[1])
    out = np.full(values.shape, np.nan, dtype=float)
    for lab in _unique(groups):
        cols = np.flatnonzero(groups == lab)
        out[:, cols] = rank(values[:, cols])
    return out


def _unique(labels: np.ndarray):
    seen = []
    known = set()
    for lab in labels.tolist():
        if lab not in known:
            known.add(lab)
            seen.append(lab)
    return seen


def absolute(x):
    values = np.asarray(x, dtype=float)
    return np.where(np.isfinite(values), np.abs(values), np.nan)


def logarithm(x):
    """Natural log. Non-positive inputs are missing."""
    values = np.asarray(x, dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    ok = np.isfinite(values) & (values > 0)
    out[ok] = np.log(values[ok])
    return out


def sign(x):
    values = np.asarray(x, dtype=float)
    out = np.sign(values)
    return np.where(np.isfinite(values), out, np.nan)


def signed_power(x, a):
    """Keep the sign, and raise the magnitude to ``a``.

    ``signed_power(-2, 2)`` is -4, not 4. A positive input matches an
    ordinary power, which is what the squared-close examples need.
    """
    values = np.asarray(x, dtype=float)
    power = float(a)
    magnitude = np.abs(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        raised = np.power(magnitude, power)
    out = np.sign(values) * raised
    return np.where(np.isfinite(values) & np.isfinite(out), out, np.nan)


def minimum(a, b):
    return _pair(a, b, np.minimum)


def maximum(a, b):
    return _pair(a, b, np.maximum)


def _pair(a, b, fn):
    left, right = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    out = fn(left, right)
    ok = np.isfinite(left) & np.isfinite(right)
    return np.where(ok, out, np.nan)


def if_else(cond, a, b):
    """First branch when the condition is finite and not zero, else the second.

    A missing condition stays missing. Zero is the false branch.
    """
    condition, yes, no = np.broadcast_arrays(
        np.asarray(cond, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
    )
    out = np.full(condition.shape, np.nan, dtype=float)
    true = np.isfinite(condition) & (condition != 0)
    false = np.isfinite(condition) & (condition == 0)
    out = np.where(true, yes, out)
    out = np.where(false, no, out)
    return out


def add(a, b):
    return np.asarray(a, dtype=float) + np.asarray(b, dtype=float)


def sub(a, b):
    return np.asarray(a, dtype=float) - np.asarray(b, dtype=float)


def mul(a, b):
    return np.asarray(a, dtype=float) * np.asarray(b, dtype=float)


def div(a, b):
    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return left / right
