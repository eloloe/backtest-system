"""Parameter grids.

Quick mode is a handful of hand-picked trend rules. Full mode is the
Cartesian product below. With the default twelve-name universe the full
product is more than a million (parameter, asset) trials. Folds multiply
the number of scored windows; they are not required to clear that line.
"""

from __future__ import annotations

import numpy as np

QUICK_ROWS: dict[str, tuple[dict, ...]] = {
    "ma_cross": (
        {"short": 10, "long": 30, "ma": "SMA"},
        {"short": 20, "long": 60, "ma": "SMA"},
        {"short": 10, "long": 40, "ma": "EMA"},
        {"short": 20, "long": 50, "ma": "EMA"},
    ),
    "donchian": (
        {"entry": 20, "exit": 10},
        {"entry": 55, "exit": 20},
    ),
    "tsmom": (
        {"lookback": 60, "vol": 20, "skip": 0, "target": 0.15},
        {"lookback": 120, "vol": 60, "skip": 21, "target": 0.20},
    ),
    "atr_stop": (
        {"trend": 50, "atr_period": 14, "atr_mult": 3.0, "ma": "SMA"},
        {"trend": 100, "atr_period": 14, "atr_mult": 2.5, "ma": "SMA"},
    ),
}


class Grid:
    def __init__(self, family: str, columns: dict[str, np.ndarray]):
        lengths = {len(values) for values in columns.values()}
        if len(lengths) != 1:
            raise ValueError(f"{family} columns disagree on length")
        self.family = family
        self.columns = {name: np.asarray(values) for name, values in columns.items()}

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return int(len(next(iter(self.columns.values()))))

    def slice(self, start: int, end: int) -> "Grid":
        return Grid(self.family, {name: values[start:end] for name, values in self.columns.items()})

    def params_dict(self, index: int) -> dict:
        return _label(self.family, {name: values[index] for name, values in self.columns.items()})


def build_grids(mode: str) -> dict[str, Grid]:
    key = mode.strip().lower()
    if key == "quick":
        return {family: _from_rows(family, rows) for family, rows in QUICK_ROWS.items()}
    if key == "full":
        return _full_grids()
    raise ValueError("mode must be quick or full")


def grid_size(mode: str) -> dict[str, int]:
    grids = build_grids(mode)
    return {family: len(grid) for family, grid in grids.items()}


def max_lookback(grids: dict[str, Grid]) -> int:
    longest = 1
    for grid in grids.values():
        for name in ("long", "short", "entry", "exit", "lookback", "vol", "skip", "trend", "atr_period"):
            if name in grid.columns and len(grid):
                longest = max(longest, int(np.max(grid.columns[name])))
        if "lookback" in grid.columns and "skip" in grid.columns and len(grid):
            longest = max(longest, int(np.max(grid.columns["lookback"] + grid.columns["skip"])))
    return int(longest)


def _full_grids() -> dict[str, Grid]:
    short = np.arange(3, 121)
    long = np.arange(15, 301)
    ss, ll = np.meshgrid(short, long, indexing="ij")
    keep = ll >= ss + 5
    ss = ss[keep].ravel()
    ll = ll[keep].ravel()
    ma = np.concatenate([np.zeros(ss.shape[0], dtype=np.int64), np.ones(ss.shape[0], dtype=np.int64)])
    ma_grid = Grid(
        "ma_cross",
        {
            "short": np.concatenate([ss, ss]).astype(np.int64),
            "long": np.concatenate([ll, ll]).astype(np.int64),
            "ma": ma,
        },
    )

    entry = np.arange(10, 241)
    exit_rows = []
    entry_rows = []
    for window in entry:
        exits = np.arange(5, int(window))
        if exits.size == 0:
            continue
        exit_rows.append(exits)
        entry_rows.append(np.full(exits.shape[0], window, dtype=np.int64))
    donchian = Grid(
        "donchian",
        {"entry": np.concatenate(entry_rows).astype(np.int64), "exit": np.concatenate(exit_rows).astype(np.int64)},
    )

    lookback = np.arange(20, 253, 2)
    vol = np.array([10, 15, 20, 30, 40, 60, 90, 120], dtype=np.int64)
    skip = np.array([0, 5, 21], dtype=np.int64)
    target = np.array([0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50], dtype=np.float64)
    lb, vv, sk, tg = np.meshgrid(lookback, vol, skip, target, indexing="ij")
    tsmom = Grid(
        "tsmom",
        {
            "lookback": lb.ravel().astype(np.int64),
            "vol": vv.ravel().astype(np.int64),
            "skip": sk.ravel().astype(np.int64),
            "target": tg.ravel().astype(np.float64),
        },
    )

    trend = np.arange(20, 201, 5)
    period = np.array([7, 10, 14, 20, 28], dtype=np.int64)
    mult = np.round(np.arange(1.5, 5.01, 0.25), 2)
    kind = np.array([0, 1], dtype=np.int64)
    tr, pe, mu, kd = np.meshgrid(trend, period, mult, kind, indexing="ij")
    atr = Grid(
        "atr_stop",
        {
            "trend": tr.ravel().astype(np.int64),
            "atr_period": pe.ravel().astype(np.int64),
            "atr_mult": mu.ravel().astype(np.float64),
            "ma": kd.ravel().astype(np.int64),
        },
    )
    return {"ma_cross": ma_grid, "donchian": donchian, "tsmom": tsmom, "atr_stop": atr}


def _from_rows(family: str, rows: tuple[dict, ...]) -> Grid:
    keys = list(rows[0].keys())
    columns = {}
    for key in keys:
        values = [row[key] for row in rows]
        if key == "ma":
            columns[key] = np.array([0 if str(v).upper() == "SMA" else 1 for v in values], dtype=np.int64)
        elif key == "target" or key == "atr_mult":
            columns[key] = np.array(values, dtype=np.float64)
        else:
            columns[key] = np.array(values, dtype=np.int64)
    return Grid(family, columns)


def _label(family: str, raw: dict) -> dict:
    if family in {"ma_cross", "atr_stop"}:
        out = {}
        for key, value in raw.items():
            if key == "ma":
                out[key] = "EMA" if int(value) == 1 else "SMA"
            elif key in {"atr_mult"}:
                out[key] = float(value)
            else:
                out[key] = int(value)
        return out
    if family == "tsmom":
        return {
            "lookback": int(raw["lookback"]),
            "vol": int(raw["vol"]),
            "skip": int(raw["skip"]),
            "target": float(raw["target"]),
        }
    if family == "donchian":
        return {"entry": int(raw["entry"]), "exit": int(raw["exit"])}
    raise ValueError(family)
