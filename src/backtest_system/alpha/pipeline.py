"""From an expression to a constant-book profit series.

The order is fixed:

1. Evaluate the expression on day t.
2. Pasteurize: names outside the universe become missing.
3. Optionally fill remaining holes inside the universe with zero.
4. Group-neutralize by subtracting the group mean.
5. Scale so the day's absolute weights sum to 1.
6. Apply linear decay to those normalized weights.
7. Truncate each name.
8. Scale again, unless that second scale is turned off.
9. Multiply by the book. The book does not grow with profits.
10. Profit on the next session is the position times that session's
   close-to-close return. That is delay 1: today's close is known,
   and it does not earn today's already-finished move.

Gross profit has no cost. Net profit subtracts ``cost_bps`` for each
dollar traded when the position was set.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtest_system.alpha.backend import scale_to_unit_gross
from backtest_system.alpha.metrics import Check, performance, submission_checks, yearly_table
from backtest_system.alpha.ops_cs import group_neutralize
from backtest_system.alpha.ops_ts import decay_weights
from backtest_system.alpha.parser import ExpressionError, evaluate
from backtest_system.alpha.settings import AlphaSettings


class PipelineError(ValueError):
    """The book could not be built from this expression."""


@dataclass
class AlphaResult:
    expression: str
    settings: AlphaSettings
    instruments: tuple[str, ...]
    pnl_gross: pd.Series
    pnl_net: pd.Series
    dollars_traded: pd.Series
    metrics: dict
    holdout_metrics: dict | None
    checks: list[Check]
    yearly: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    pool_pairs: list[tuple[str, float, float]] = field(default_factory=list)
    sub_sharpe: float | None = None
    sub_size: int = 0
    univ_size: int = 0
    gpu_used: bool = False
    stages: dict | None = None


def run_alpha(
    expression: str,
    settings: AlphaSettings,
    panel=None,
    pool=None,
    *,
    keep_stages: bool = False,
    run_checks: bool = True,
) -> AlphaResult:
    settings.validate()
    notes: list[str] = []
    if panel is None:
        from backtest_system.alpha.panel import load_panel

        panel, loaded = load_panel(settings)
        notes.extend(loaded)
    notes.extend(_group_notes(settings, panel))

    try:
        raw = evaluate(expression, panel)
    except ExpressionError as exc:
        raise PipelineError(str(exc)) from exc

    weights, stages, gpu = build_weights(raw, settings, panel.groups, panel.universe)
    if settings.use_gpu and not gpu:
        notes.append("CuPy was not used. Weight scaling stayed on the CPU.")
    gross, net, traded = simulate(weights, panel.fields["close"], settings.booksize, settings.cost_bps)
    pnl_index = panel.dates[1:]
    gross_s = pd.Series(gross, index=pnl_index, name="pnl_gross")
    net_s = pd.Series(net, index=pnl_index, name="pnl_net")
    # The trade that sets the position earning day's profit. The last
    # rebalance has no following close, so it is left out of both series.
    traded_s = pd.Series(traded[:-1], index=pnl_index, name="dollars_traded")

    test_gross, test_net, test_traded, test_weights = _window(
        gross_s, net_s, traded_s, weights, panel.dates, settings.start, settings.holdout_start or settings.end
    )
    if len(test_gross) == 0:
        raise PipelineError("no profit days inside the test window. Check start, end, and holdout.")
    max_weight = _max_weight(test_weights)
    metrics = performance(
        test_gross.to_numpy(),
        test_traded.to_numpy(),
        settings.booksize,
        max_weight,
        cost_bps=settings.cost_bps,
        net_pnl=test_net.to_numpy(),
    )
    holdout_metrics = None
    if settings.holdout_start:
        hold_g, hold_n, hold_t, hold_w = _window(
            gross_s,
            net_s,
            traded_s,
            weights,
            panel.dates,
            settings.holdout_start,
            settings.end,
        )
        if len(hold_g) == 0:
            notes.append("holdout window has no profit days")
        else:
            holdout_metrics = performance(
                hold_g.to_numpy(),
                hold_t.to_numpy(),
                settings.booksize,
                _max_weight(hold_w),
                cost_bps=settings.cost_bps,
                net_pnl=hold_n.to_numpy(),
            )
            notes.append("pass/fail uses the test window only; the holdout is reported beside it")

    sub_sharpe = None
    sub_size = 0
    univ_size = int(panel.instruments.size)
    if run_checks and univ_size >= 4:
        liquid = _liquid_names(panel)
        sub_size = len(liquid)
        sub_panel = panel.subset(liquid)
        sub_raw = evaluate(expression, sub_panel)
        sub_w, _sub_stages, _gpu = build_weights(
            sub_raw, settings, sub_panel.groups, sub_panel.universe
        )
        sub_gross, _sub_net, sub_traded = simulate(
            sub_w, sub_panel.fields["close"], settings.booksize, settings.cost_bps
        )
        sub_index = sub_panel.dates[1:]
        sub_g = pd.Series(sub_gross, index=sub_index)
        sub_t = pd.Series(sub_traded[:-1], index=sub_index)
        cut_g, _n, cut_t, _w = _window(
            sub_g, sub_g, sub_t, sub_w, sub_panel.dates, settings.start, settings.holdout_start or settings.end
        )
        sub_metrics = performance(cut_g.to_numpy(), cut_t.to_numpy(), settings.booksize, 0.0)
        sub_sharpe = sub_metrics["sharpe"]
        notes.append(
            f"sub-universe keeps the {sub_size} names with higher average dollar volume"
        )

    pool_pairs: list[tuple[str, float, float]] = []
    pool_empty = True
    if pool is not None:
        pool_pairs = pool.pairs_for(test_gross, expression, settings)
        pool_empty = pool.is_empty_for(expression, settings)

    checks = []
    if run_checks:
        checks = submission_checks(
            metrics,
            sub_sharpe=sub_sharpe,
            sub_size=sub_size,
            univ_size=univ_size,
            pool_pairs=pool_pairs,
            pool_empty=pool_empty,
        )

    yearly = yearly_table(test_gross, test_traded, settings.booksize)
    return AlphaResult(
        expression=expression.strip(),
        settings=settings,
        instruments=tuple(panel.instruments.astype(str)),
        pnl_gross=test_gross,
        pnl_net=test_net,
        dollars_traded=test_traded,
        metrics=metrics,
        holdout_metrics=holdout_metrics,
        checks=checks,
        yearly=yearly,
        notes=notes,
        pool_pairs=pool_pairs,
        sub_sharpe=sub_sharpe,
        sub_size=sub_size,
        univ_size=univ_size,
        gpu_used=gpu,
        stages=stages if keep_stages else None,
    )


def build_weights(raw, settings: AlphaSettings, groups, universe) -> tuple[np.ndarray, dict, bool]:
    values = np.asarray(raw, dtype=float)
    if values.shape != universe.shape:
        raise PipelineError(
            f"expression shape {values.shape} does not match the universe {universe.shape}"
        )
    clean = np.where(np.isfinite(values), values, np.nan)
    if settings.pasteurize:
        clean = np.where(universe, clean, np.nan)
    if settings.nan_handling == "on":
        holes = universe & ~np.isfinite(clean)
        clean = clean.copy()
        clean[holes] = 0.0

    labels = _neutral_labels(settings, groups, clean.shape[1])
    neutral = clean if labels is None else group_neutralize(clean, labels)
    scaled, gpu = scale_to_unit_gross(neutral, use_gpu=settings.use_gpu)
    decayed = decay_weights(scaled, int(settings.decay))
    truncated = decayed
    if settings.truncation is not None:
        limit = float(settings.truncation)
        truncated = np.clip(decayed, -limit, limit)
    if settings.rescale_after_truncation:
        final, gpu_again = scale_to_unit_gross(truncated, use_gpu=settings.use_gpu)
        gpu = gpu or gpu_again
    else:
        final = np.where(np.isfinite(truncated), truncated, 0.0)
    stages = {
        "clean": clean,
        "neutral": neutral,
        "scale": scaled,
        "decay": decayed,
        "truncate": truncated,
        "final": final,
    }
    return final, stages, gpu


def simulate(weights, close, booksize: float, cost_bps: float):
    """Constant book. Position at the close of t earns the return to t+1."""
    position = np.asarray(weights, dtype=float) * float(booksize)
    position = np.where(np.isfinite(position), position, 0.0)
    prices = np.asarray(close, dtype=float)
    prev = prices[:-1]
    nxt = prices[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = nxt / prev - 1.0
    ok = np.isfinite(ret) & np.isfinite(prev) & (prev > 0) & np.isfinite(nxt)
    ret = np.where(ok, ret, 0.0)
    gross = np.sum(position[:-1] * ret, axis=1)

    traded = np.zeros(position.shape[0], dtype=float)
    traded[0] = np.sum(np.abs(position[0]))
    if position.shape[0] > 1:
        traded[1:] = np.sum(np.abs(np.diff(position, axis=0)), axis=1)
    cost = traded[:-1] * (float(cost_bps) / 10_000.0)
    net = gross - cost
    return gross, net, traded


def _neutral_labels(settings: AlphaSettings, groups, n: int):
    kind = settings.neutralization
    if kind == "none":
        return None
    if kind == "market":
        return np.array(["market"] * n, dtype=object)
    if not groups or kind not in groups:
        raise PipelineError(f"neutralization {kind} needs a group column on the panel")
    labels = np.asarray(groups[kind])
    if len(labels) != n:
        raise PipelineError("group labels do not match the instruments")
    return labels


def _group_notes(settings: AlphaSettings, panel) -> list[str]:
    kind = settings.neutralization
    if kind in {"none", "market"}:
        return []
    labels = np.asarray(panel.groups.get(kind, []))
    if labels.size == 0:
        return []
    unique = {str(item) for item in labels.tolist()}
    notes = []
    if unique <= {"Unclassified"}:
        notes.append(f"every name is Unclassified, so {kind} neutralization matches the market")
    elif kind == "subindustry":
        industry = np.asarray(panel.groups.get("industry", []))
        if industry.shape == labels.shape and np.array_equal(industry.astype(str), labels.astype(str)):
            notes.append("this snapshot's subindustry labels repeat industry, so the two settings match")
    return notes


def _liquid_names(panel) -> list[str]:
    dollar = panel.fields["dollar_volume"]
    with np.errstate(all="ignore"):
        average = np.nanmean(np.where(np.isfinite(dollar), dollar, np.nan), axis=0)
    average = np.where(np.isfinite(average), average, -np.inf)
    order = np.argsort(-average)
    count = max(len(order) // 2, 1)
    picked = [str(panel.instruments[i]) for i in order[:count]]
    return picked


def _window(gross, net, traded, weights, weight_dates, start, end):
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    mask = (gross.index >= start_ts) & (gross.index < end_ts)
    # Weight rows are dated on the close that set the position, one session
    # before the profit date. Keep the weights whose profit date is in range.
    profit_dates = pd.DatetimeIndex(weight_dates[1:])
    weight_mask = (profit_dates >= start_ts) & (profit_dates < end_ts)
    return gross.loc[mask], net.loc[mask], traded.loc[mask], weights[:-1][np.asarray(weight_mask)]


def _max_weight(weights: np.ndarray) -> float:
    if weights.size == 0:
        return float("nan")
    finite = np.where(np.isfinite(weights), np.abs(weights), 0.0)
    return float(np.max(finite))
