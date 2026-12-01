"""Deflated Sharpe, CSCV, and the reality check / SPA on a short return matrix.

The heavy steps (moments, combinatorial block sums, stationary bootstrap)
go through ``xp``, so the same function runs on NumPy or CuPy. Trial
selection for the Deflated Sharpe still uses the Bailey and López de Prado
haircut. CSCV follows Bailey, Borwein, López de Prado, and Zhu: the
fraction of symmetric splits whose in-sample winner lands below the
out-of-sample median. White's reality check recenters every strategy at
its sample mean. Hansen's SPA studentizes and only recenters strategies
that are clearly negative (the consistent ``SPA_c`` threshold).

These routines see the shortlist, not the full grid. Callers pass the
full trial count into the Deflated Sharpe separately.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy.stats import norm

_EULER = 0.5772156649015328606


def deflated_sharpe_batch(
    returns,
    n_trials: int,
    *,
    xp=np,
    risk_free_rate: float = 0.0,
    periods: int = 252,
) -> dict:
    """Per-column PSR and DSR. Sharpe inside the formula is per observation."""
    x = xp.asarray(returns, dtype=xp.float64)
    if x.ndim != 2:
        raise ValueError("returns must have shape (observations, strategies)")
    n_obs, n_strategies = int(x.shape[0]), int(x.shape[1])
    if n_obs < 4:
        empty = xp.full(n_strategies, xp.nan)
        return {
            "n_obs": n_obs,
            "n_trials": int(n_trials),
            "n_strategies": n_strategies,
            "sharpe": _np(empty, xp),
            "skew": _np(empty, xp),
            "kurtosis": _np(empty, xp),
            "psr": _np(empty, xp),
            "dsr": _np(empty, xp),
            "hurdle": _np(empty, xp),
            "haircut": 0.0,
        }
    if risk_free_rate:
        x = x - float(risk_free_rate) / float(periods)
    sr, skew, kurt, var_term = _moments(x, xp)
    sr_var = var_term / (n_obs - 1)
    haircut = _haircut(int(n_trials)) if int(n_trials) > 1 else 0.0
    hurdle = xp.sqrt(xp.where(sr_var > 0, sr_var, xp.nan)) * haircut
    psr = _psr(sr, xp.zeros(n_strategies, dtype=xp.float64), n_obs, var_term, xp)
    if int(n_trials) > 1:
        dsr = _psr(sr, hurdle, n_obs, var_term, xp)
    else:
        dsr = xp.full(n_strategies, xp.nan)
    return {
        "n_obs": n_obs,
        "n_trials": int(n_trials),
        "n_strategies": n_strategies,
        "sharpe": _np(sr, xp),
        "skew": _np(skew, xp),
        "kurtosis": _np(kurt, xp),
        "psr": _np(psr, xp),
        "dsr": _np(dsr, xp),
        "hurdle": _np(hurdle, xp),
        "haircut": haircut,
    }


def probability_of_backtest_overfitting(returns, *, slices: int = 16, xp=np) -> dict:
    """PBO from combinatorially symmetric splits of a (T, K) return matrix."""
    x = xp.asarray(returns, dtype=xp.float64)
    if x.ndim != 2:
        raise ValueError("returns must have shape (observations, strategies)")
    t_obs, k = int(x.shape[0]), int(x.shape[1])
    if k < 2:
        return {"pbo": None, "note": "CSCV 需要至少兩條策略。", "n_strategies": k, "slices": 0}
    blocks = _fit_slices(t_obs, int(slices))
    if blocks < 4:
        return {"pbo": None, "note": "樣本太短，CSCV 沒有跑。", "n_strategies": k, "slices": 0}
    length = t_obs // blocks
    used = length * blocks
    shaped = x[:used].reshape(blocks, length, k)
    block_sum = shaped.sum(axis=1)
    block_sq = (shaped * shaped).sum(axis=1)
    combos = np.asarray(list(combinations(range(blocks), blocks // 2)), dtype=np.int64)
    combos_x = xp.asarray(combos)
    train_sum = block_sum[combos_x].sum(axis=1)
    train_sq = block_sq[combos_x].sum(axis=1)
    total_sum = block_sum.sum(axis=0)
    total_sq = block_sq.sum(axis=0)
    n_train = length * (blocks // 2)
    n_test = used - n_train
    train_sr = _sharpe_from_sums(train_sum, train_sq, n_train, xp)
    test_sr = _sharpe_from_sums(total_sum - train_sum, total_sq - train_sq, n_test, xp)
    winner = xp.argmax(train_sr, axis=1)
    rows = xp.arange(combos.shape[0])
    selected = test_sr[rows, winner]
    median = xp.median(test_sr, axis=1)
    below = selected < median
    rank = (test_sr < selected[:, None]).sum(axis=1)
    weight = (rank + 1.0) / (k + 1.0)
    logit = xp.log(weight / (1.0 - weight))
    return {
        "pbo": float(_np(below, xp).mean()),
        "mean_logit": float(_np(logit, xp).mean()),
        "n_combinations": int(combos.shape[0]),
        "slices": blocks,
        "block_length": length,
        "n_obs_used": used,
        "n_strategies": k,
        "note": (
            "PBO 是樣本內冠軍在樣本外落在中位數之下的比例"
            "（Bailey, Borwein, López de Prado, Zhu）。"
            "這只在送進來的策略之間比較。"
        ),
    }


def reality_check(excess, *, n_boot: int, block_length: float, seed: int, xp=np) -> dict:
    """White's reality check. ``excess`` is strategy minus benchmark, shape (T, K)."""
    x = xp.asarray(excess, dtype=xp.float64)
    t_obs = int(x.shape[0])
    mu = x.mean(axis=0)
    stat = float(_np(mu, xp).max())
    centered = x - mu
    idx = stationary_indices(t_obs, block_length, int(n_boot), int(seed), xp)
    boots = _bootstrap_max_mean(centered, idx, xp)
    p_value = float(_np(boots >= stat, xp).mean())
    return {
        "test": "white",
        "statistic": stat,
        "p_value": p_value,
        "n_boot": int(n_boot),
        "block_length": float(block_length),
        "note": "White reality check：平穩自助法，每個策略先扣掉自己的樣本平均。",
    }


def hansen_spa(excess, *, n_boot: int, block_length: float, seed: int, xp=np) -> dict:
    """Hansen's SPA with the consistent recentering threshold."""
    x = xp.asarray(excess, dtype=xp.float64)
    t_obs, _k = int(x.shape[0]), int(x.shape[1])
    mu = x.mean(axis=0)
    sigma = xp.sqrt(((x - mu) ** 2).sum(axis=0) / (t_obs - 1))
    sqrt_t = math.sqrt(t_obs)
    safe = xp.where(sigma > 0, sigma, 1.0)
    student = xp.where(
        sigma > 0,
        sqrt_t * mu / safe,
        xp.where(mu > 0, 1.0e12, xp.where(mu < 0, -1.0e12, 0.0)),
    )
    stat = float(max(_np(student, xp).max(), 0.0))
    if t_obs > 16:
        q = math.sqrt(2.0 * math.log(math.log(t_obs)))
    else:
        q = 0.0
    threshold = -sigma * q / sqrt_t
    recenter = xp.where((sigma > 0) & (mu <= threshold), mu, 0.0)
    demeaned = x - mu
    idx = stationary_indices(t_obs, block_length, int(n_boot), int(seed) + 1, xp)
    boots = []
    step = 32
    for begin in range(0, int(n_boot), step):
        take = idx[begin : begin + step]
        sample = demeaned[take]
        boot_mu = sample.mean(axis=1) + recenter
        boot_student = xp.where(sigma > 0, sqrt_t * boot_mu / xp.where(sigma > 0, sigma, 1.0), 0.0)
        boot_stat = xp.maximum(boot_student.max(axis=1), 0.0)
        boots.append(boot_stat)
    stacked = xp.concatenate(boots)
    p_value = float(_np(stacked >= stat, xp).mean())
    return {
        "test": "hansen_spa",
        "statistic": stat,
        "p_value": p_value,
        "n_boot": int(n_boot),
        "block_length": float(block_length),
        "note": "Hansen SPA（一致門檻）：學生化，並且只把明顯為負的策略拉回樣本平均。",
    }


def stationary_indices(n_obs: int, block_length: float, n_boot: int, seed: int, xp=np):
    """Politis–Romano stationary bootstrap indices, shape (n_boot, n_obs)."""
    length = max(float(block_length), 1.0)
    probability = 1.0 / length
    if getattr(xp, "__name__", "") == "cupy":
        generator = xp.random.RandomState(int(seed))
        start = generator.randint(0, n_obs, size=n_boot)
        restart = generator.rand(n_boot, n_obs) < probability
        jump = generator.randint(0, n_obs, size=(n_boot, n_obs))
        start = xp.asarray(start, dtype=xp.int64)
        jump = xp.asarray(jump, dtype=xp.int64)
        restart = xp.asarray(restart)
    else:
        rng = np.random.default_rng(int(seed))
        start = xp.asarray(rng.integers(0, n_obs, size=n_boot), dtype=xp.int64)
        restart = xp.asarray(rng.random((n_boot, n_obs)) < probability)
        jump = xp.asarray(rng.integers(0, n_obs, size=(n_boot, n_obs)), dtype=xp.int64)
    idx = xp.empty((n_boot, n_obs), dtype=xp.int64)
    idx[:, 0] = start
    for t in range(1, n_obs):
        continued = (idx[:, t - 1] + 1) % n_obs
        idx[:, t] = xp.where(restart[:, t], jump[:, t], continued)
    return idx


def _bootstrap_max_mean(centered, idx, xp):
    pieces = []
    step = 32
    n_boot = int(idx.shape[0])
    for begin in range(0, n_boot, step):
        sample = centered[idx[begin : begin + step]]
        pieces.append(sample.mean(axis=1).max(axis=1))
    return xp.concatenate(pieces)


def _moments(x, xp):
    n_obs = int(x.shape[0])
    mean = x.mean(axis=0)
    centered = x - mean
    m2 = (centered ** 2).mean(axis=0)
    m3 = (centered ** 3).mean(axis=0)
    m4 = (centered ** 4).mean(axis=0)
    var = (centered ** 2).sum(axis=0) / (n_obs - 1)
    std = xp.sqrt(xp.where(var > 0, var, xp.nan))
    sr = mean / std
    skew_z = m3 / (m2 ** 1.5)
    skew = math.sqrt(n_obs * (n_obs - 1)) / (n_obs - 2) * skew_z
    raw = m4 / (m2 ** 2)
    kurt_excess = ((n_obs ** 2 - 1) / ((n_obs - 2) * (n_obs - 3))) * raw - 3 * (n_obs - 1) ** 2 / (
        (n_obs - 2) * (n_obs - 3)
    )
    kurt = kurt_excess + 3.0
    usable = (m2 > 0) & xp.isfinite(sr) & xp.isfinite(skew) & xp.isfinite(kurt)
    sr = xp.where(usable, sr, xp.nan)
    skew = xp.where(usable, skew, xp.nan)
    kurt = xp.where(usable, kurt, xp.nan)
    var_term = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    var_term = xp.where(usable, var_term, xp.nan)
    return sr, skew, kurt, var_term


def _psr(observed, benchmark, n_obs: int, var_term, xp):
    denom = xp.sqrt(var_term)
    z = (observed - benchmark) * math.sqrt(n_obs - 1) / denom
    z = xp.where((var_term > 0) & xp.isfinite(z), z, xp.nan)
    return _norm_cdf(z, xp)


def _norm_cdf(z, xp):
    return 0.5 * (1.0 + _erf(z / math.sqrt(2.0), xp))


def _erf(z, xp):
    if getattr(xp, "__name__", "") == "cupy":
        special = getattr(xp, "special", None)
        if special is not None and hasattr(special, "erf"):
            return special.erf(z)
        return xp.erf(z)
    from scipy.special import erf

    return erf(np.asarray(z))


def _sharpe_from_sums(sum_, sumsq, n_obs: int, xp):
    mean = sum_ / n_obs
    var = (sumsq - sum_ * sum_ / n_obs) / (n_obs - 1)
    sr = mean / xp.sqrt(xp.where(var > 0, var, xp.nan))
    sr = xp.where(var > 0, sr, xp.where(mean > 0, 1.0e6, -1.0e6))
    return xp.where(xp.isfinite(sr), sr, -1.0e6)


def _haircut(n_trials: int) -> float:
    if n_trials <= 1:
        return 0.0
    z_one = float(norm.ppf(1.0 - 1.0 / n_trials))
    z_two = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return (1.0 - _EULER) * z_one + _EULER * z_two


def _fit_slices(n_obs: int, requested: int) -> int:
    blocks = requested if requested % 2 == 0 else requested - 1
    while blocks >= 4 and n_obs // blocks < 2:
        blocks -= 2
    if blocks < 4 or n_obs // blocks < 2:
        return 0
    return blocks


def _np(value, xp) -> np.ndarray:
    if getattr(xp, "__name__", "") == "cupy":
        return xp.asnumpy(value)
    return np.asarray(value)
