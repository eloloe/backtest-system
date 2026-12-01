"""Walk-forward windows for the search, and the locked-holdout guard.

Folds come from the existing ``build_folds`` cutter: train, then a calendar
gap, then test. The holdout tail is not a fold. Scoring a window that
crosses into that tail raises ``HoldoutLockedError`` unless the caller
has opened it on purpose.
"""

from __future__ import annotations

import pandas as pd

from backtest_system.research.walk_forward import HoldoutLockedError, build_folds

__all__ = [
    "HoldoutLockedError",
    "build_folds",
    "fold_winners",
    "guard_holdout",
    "locate_window",
    "per_fold_top",
    "shortlist_table",
]


def guard_holdout(window_end, holdout_start, *, allow: bool) -> None:
    if holdout_start is None or allow:
        return
    if pd.Timestamp(window_end) > pd.Timestamp(holdout_start):
        raise HoldoutLockedError(
            "鎖定的 holdout 還沒打開。搜尋、樣本外測試和多重檢定都不能讀這一段。"
            "最後要評入選策略時，明確傳 open_holdout=True。"
        )


def locate_window(index: pd.DatetimeIndex, start, end, warmup_bars: int) -> tuple[int, int, int]:
    """Return ``(warmup_iloc, start_iloc, end_iloc)`` on ``index`` for ``[start, end)``."""
    stamps = pd.DatetimeIndex(pd.to_datetime(index))
    if stamps.tz is not None:
        stamps = pd.DatetimeIndex(stamps.strftime("%Y-%m-%d"))
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    start_iloc = int(stamps.searchsorted(start_ts, side="left"))
    end_iloc = int(stamps.searchsorted(end_ts, side="left"))
    warm = max(0, start_iloc - int(warmup_bars))
    return warm, start_iloc, end_iloc


def per_fold_top(table: pd.DataFrame, k: int, *, tradable_only: bool = False) -> pd.DataFrame:
    frame = table
    if tradable_only:
        frame = table.loc[table["tradable"].astype(bool)]
    if frame.empty:
        return frame
    pieces = []
    for _fold, part in frame.groupby("fold_id", sort=True):
        ordered = part.sort_values(
            ["sharpe", "param_index"],
            ascending=[False, True],
            na_position="last",
        )
        pieces.append(ordered.head(int(k)))
    return pd.concat(pieces, ignore_index=True)


def fold_winners(table: pd.DataFrame, *, tradable_only: bool = False) -> pd.DataFrame:
    return per_fold_top(table, 1, tradable_only=tradable_only)


def shortlist_table(table: pd.DataFrame, k: int) -> pd.DataFrame:
    """Mean train Sharpe across folds, one row per (family, symbol, params)."""
    work = table.dropna(subset=["sharpe"]).copy()
    if work.empty:
        return work
    grouped = (
        work.groupby(["family", "symbol", "params"], as_index=False)
        .agg(sharpe=("sharpe", "mean"), param_index=("param_index", "min"), n_folds=("fold_id", "nunique"))
        .sort_values(["sharpe", "family", "symbol"], ascending=[False, True, True])
    )
    return grouped.head(int(k)).reset_index(drop=True)
