"""Performance numbers for a constant book.

Sharpe is sqrt(252) times mean daily profit over its sample deviation.
Headline returns and drawdown divide by half the book (10,000,000 when
the book is 20,000,000). Fitness uses that headline return:

    Sharpe * sqrt(|Returns| / max(Turnover, 0.125))

Full-book returns and drawdown divide by the whole book instead. They are
there so a long-only reader can compare, and they are not the headline.
Turnover is the average of dollars traded divided by the book. Margin is
total profit divided by dollars traded. Profit is not reinvested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Check:
    code: str
    label: str
    passed: bool
    detail: str


def performance(
    pnl,
    dollars_traded,
    booksize: float,
    max_weight: float,
    cost_bps: float = 0.0,
    net_pnl=None,
) -> dict[str, float]:
    profit = _finite(pnl)
    traded = _finite(dollars_traded)
    book = float(booksize)
    if book <= 0:
        raise ValueError("booksize must be positive")
    half = book / 2.0
    mean = float(np.mean(profit)) if profit.size else float("nan")
    sharpe = _sharpe(profit)
    drawdown_dollars = _peak_to_trough(profit)
    returns = mean * 252.0 / half if profit.size else float("nan")
    out = {
        "sharpe": sharpe,
        "returns": returns,
        "drawdown": drawdown_dollars / half if np.isfinite(drawdown_dollars) else float("nan"),
        "turnover": float(np.mean(traded) / book) if traded.size else float("nan"),
        "margin": _margin(profit, traded),
        "returns_full_book": mean * 252.0 / book if profit.size else float("nan"),
        "drawdown_full_book": (
            drawdown_dollars / book if np.isfinite(drawdown_dollars) else float("nan")
        ),
        "max_weight": float(max_weight),
        "booksize": book,
        "half_book": half,
        "days": int(profit.size),
        "cost_bps": float(cost_bps),
        "pnl_sum": float(np.sum(profit)) if profit.size else float("nan"),
    }
    out["fitness"] = _fitness(out["sharpe"], out["returns"], out["turnover"])
    if net_pnl is None:
        out["net_sharpe"] = float("nan")
        out["net_returns"] = float("nan")
        out["net_drawdown"] = float("nan")
    else:
        net = _finite(net_pnl)
        net_mean = float(np.mean(net)) if net.size else float("nan")
        out["net_sharpe"] = _sharpe(net)
        out["net_returns"] = net_mean * 252.0 / half if net.size else float("nan")
        net_dd = _peak_to_trough(net)
        out["net_drawdown"] = net_dd / half if np.isfinite(net_dd) else float("nan")
    return out


def submission_checks(
    metrics: dict,
    *,
    sub_sharpe: float | None,
    sub_size: int,
    univ_size: int,
    pool_pairs: list[tuple[str, float, float]],
    pool_empty: bool,
) -> list[Check]:
    """Plain pass/fail rules in the spirit of a delay-1 submission.

    Self-correlation passes when nothing in the pool is at 0.7 or higher,
    or when this Sharpe is at least 10% above each of those neighbors.
    An empty pool has nothing to collide with, so that rule passes.
    """
    sharpe = float(metrics["sharpe"])
    checks = [
        _cmp("sharpe", "Sharpe > 1.25", sharpe, 1.25, above=True),
        _cmp("fitness", "Fitness > 1", float(metrics["fitness"]), 1.0, above=True),
        _band(
            "turnover",
            "Turnover between 1% and 70%",
            float(metrics["turnover"]),
            0.01,
            0.70,
        ),
        Check(
            "max_weight",
            "Max weight < 10%",
            bool(np.isfinite(metrics["max_weight"]) and float(metrics["max_weight"]) < 0.10),
            _num(metrics["max_weight"], pct=True),
        ),
        _subuniverse(sharpe, sub_sharpe, sub_size, univ_size),
        _self_corr(sharpe, pool_pairs, pool_empty),
    ]
    return checks


def subuniverse_hurdle(full_sharpe: float, sub_size: int, univ_size: int) -> float:
    """0.75 * sqrt(sub_size / univ_size) * full Sharpe."""
    if univ_size <= 0 or sub_size <= 0 or not np.isfinite(full_sharpe):
        return float("nan")
    return 0.75 * np.sqrt(sub_size / univ_size) * full_sharpe


def subuniverse_passes(sub_sharpe: float, full_sharpe: float, sub_size: int, univ_size: int) -> bool:
    if not np.isfinite(full_sharpe) or full_sharpe <= 0:
        return False
    hurdle = subuniverse_hurdle(full_sharpe, sub_size, univ_size)
    return bool(np.isfinite(sub_sharpe) and sub_sharpe >= hurdle)


def self_correlation_passes(sharpe: float, pairs: list[tuple[float, float]]) -> bool:
    """``pairs`` is (correlation, other Sharpe).

    Only a correlation of 0.7 or more can fail the rule. It still passes
    when this Sharpe is at least 1.1 times that neighbor's Sharpe.
    """
    for corr, other in pairs:
        if np.isfinite(corr) and corr >= 0.7:
            need = 1.1 * other
            if not (np.isfinite(sharpe) and np.isfinite(need) and sharpe >= need):
                return False
    return True


def yearly_table(pnl: "pd.Series", traded: "pd.Series", booksize: float) -> "pd.DataFrame":
    import pandas as pd

    frame = pd.DataFrame({"pnl": pnl, "traded": traded}).dropna(how="all")
    if frame.empty:
        return pd.DataFrame(columns=["year", "pnl", "sharpe", "returns", "drawdown", "turnover", "days"])
    rows = []
    for year, block in frame.groupby(frame.index.year):
        stats = performance(
            block["pnl"].to_numpy(),
            block["traded"].to_numpy(),
            booksize,
            max_weight=float("nan"),
        )
        rows.append(
            {
                "year": int(year),
                "pnl": stats["pnl_sum"],
                "sharpe": stats["sharpe"],
                "returns": stats["returns"],
                "drawdown": stats["drawdown"],
                "turnover": stats["turnover"],
                "days": stats["days"],
            }
        )
    return pd.DataFrame(rows)


def _sharpe(pnl: np.ndarray) -> float:
    if pnl.size < 2:
        return float("nan")
    spread = float(np.std(pnl, ddof=1))
    if spread == 0 or not np.isfinite(spread):
        return float("nan")
    return float(np.sqrt(252.0) * np.mean(pnl) / spread)


def _peak_to_trough(pnl: np.ndarray) -> float:
    """Largest drop of cumulative profit, starting from a flat book of zero."""
    if pnl.size == 0:
        return float("nan")
    equity = np.cumsum(np.concatenate([np.array([0.0]), pnl]))
    peak = np.maximum.accumulate(equity)
    drop = peak - equity
    return float(np.max(drop))


def _fitness(sharpe: float, returns: float, turnover: float) -> float:
    if not (np.isfinite(sharpe) and np.isfinite(returns) and np.isfinite(turnover)):
        return float("nan")
    floor = max(float(turnover), 0.125)
    return float(sharpe * np.sqrt(abs(returns) / floor))


def _margin(pnl: np.ndarray, traded: np.ndarray) -> float:
    if pnl.size == 0 or traded.size == 0:
        return float("nan")
    gross = float(np.sum(traded))
    if gross == 0 or not np.isfinite(gross):
        return float("nan")
    return float(np.sum(pnl) / gross)


def _finite(values) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    return array[np.isfinite(array)]


def _cmp(code, label, value, hurdle, *, above: bool) -> Check:
    ok = bool(np.isfinite(value) and (value > hurdle if above else value < hurdle))
    return Check(code, label, ok, _num(value))


def _band(code, label, value, lo, hi) -> Check:
    ok = bool(np.isfinite(value) and lo <= value <= hi)
    return Check(code, label, ok, _num(value, pct=True))


def _subuniverse(full, sub, sub_size, univ_size) -> Check:
    label = "Sub-universe Sharpe"
    if univ_size < 4 or sub is None:
        return Check(
            "sub_universe",
            label,
            False,
            "need at least 4 names to split a liquid subset",
        )
    if not np.isfinite(full) or full <= 0:
        return Check(
            "sub_universe",
            label,
            False,
            f"full Sharpe {_num(full)} is not positive, so the subset test does not apply",
        )
    hurdle = subuniverse_hurdle(full, sub_size, univ_size)
    passed = subuniverse_passes(sub, full, sub_size, univ_size)
    detail = (
        f"subset Sharpe {_num(sub)} vs hurdle {_num(hurdle)} "
        f"({sub_size}/{univ_size} names)"
    )
    return Check("sub_universe", label, passed, detail)


def _self_corr(sharpe, pairs, pool_empty) -> Check:
    label = "Self-correlation < 0.7, or Sharpe 10% higher"
    if pool_empty:
        return Check("self_correlation", label, True, "pool is empty, nothing to compare")
    finite = [(name, corr, other) for name, corr, other in pairs if np.isfinite(corr)]
    if not finite:
        return Check("self_correlation", label, True, "no overlapping pool pnl")
    worst = max(finite, key=lambda item: item[1])
    passed = self_correlation_passes(sharpe, [(corr, other) for _n, corr, other in finite])
    detail = f"highest correlation {_num(worst[1])} vs {worst[0]}"
    if worst[1] >= 0.7:
        detail += f"; need Sharpe {_num(1.1 * worst[2])}, have {_num(sharpe)}"
    return Check("self_correlation", label, passed, detail)


def _num(value, pct: bool = False) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    if pct:
        return f"{number:.2%}"
    return f"{number:.3f}"
