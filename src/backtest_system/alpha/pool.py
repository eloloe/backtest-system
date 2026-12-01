"""A small shelf of alphas, kept so a new one can be compared with the old.

Daily gross profit is stored as CSV. Two alphas are the same shelf entry
when the expression, region, universe, and explicit symbol list match, so
re-running one idea does not count as a collision with itself.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MIN_OVERLAP = 10


@dataclass
class PoolEntry:
    id: str
    name: str
    expression: str
    region: str
    universe: str
    symbols: str
    sharpe: float
    pnl: pd.Series


class AlphaPool:
    def __init__(self, entries: list[PoolEntry] | None = None):
        self.entries = list(entries or [])

    def is_empty_for(self, expression: str, settings) -> bool:
        return not self._others(expression, settings)

    def pairs_for(self, pnl: pd.Series, expression: str, settings) -> list[tuple[str, float, float]]:
        pairs = []
        for entry in self._others(expression, settings):
            pairs.append((entry.name, _correlation(pnl, entry.pnl), entry.sharpe))
        return pairs

    def add(self, result, name: str | None = None) -> PoolEntry:
        identity = _identity(result.expression, result.settings)
        entry = PoolEntry(
            id=_digest(identity),
            name=name or _short_name(result.expression),
            expression=result.expression,
            region=result.settings.region.strip().lower(),
            universe=result.settings.universe,
            symbols=_symbols(result.settings),
            sharpe=float(result.metrics["sharpe"]),
            pnl=result.pnl_gross.copy(),
        )
        self.entries = [item for item in self.entries if item.id != entry.id]
        self.entries.append(entry)
        return entry

    def save(self, directory) -> Path:
        root = Path(directory)
        pnl_dir = root / "pnl"
        pnl_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for entry in self.entries:
            frame = entry.pnl.rename("pnl").to_frame()
            frame.index.name = "date"
            frame.to_csv(pnl_dir / f"{entry.id}.csv")
            manifest.append(
                {
                    "id": entry.id,
                    "name": entry.name,
                    "expression": entry.expression,
                    "region": entry.region,
                    "universe": entry.universe,
                    "symbols": entry.symbols,
                    "sharpe": None if not np.isfinite(entry.sharpe) else entry.sharpe,
                }
            )
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return root

    @classmethod
    def load(cls, directory) -> "AlphaPool":
        root = Path(directory)
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            return cls()
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = []
        for item in payload:
            csv_path = root / "pnl" / f"{item['id']}.csv"
            if not csv_path.exists():
                continue
            frame = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            series = frame.iloc[:, 0]
            series.index = _naive_index(series.index)
            entries.append(
                PoolEntry(
                    id=item["id"],
                    name=item["name"],
                    expression=item["expression"],
                    region=item["region"],
                    universe=item["universe"],
                    symbols=item.get("symbols", ""),
                    sharpe=_float_or_nan(item.get("sharpe")),
                    pnl=series.astype(float),
                )
            )
        return cls(entries)

    def _others(self, expression: str, settings) -> list[PoolEntry]:
        identity = _identity(expression, settings)
        digest = _digest(identity)
        return [entry for entry in self.entries if entry.id != digest]


def _identity(expression: str, settings) -> str:
    return "|".join(
        [
            settings.region.strip().lower(),
            str(settings.universe),
            _symbols(settings),
            expression.strip(),
        ]
    )


def _symbols(settings) -> str:
    if not settings.symbols:
        return ""
    return ",".join(str(symbol) for symbol in settings.symbols)


def _digest(identity: str) -> str:
    return hashlib.sha1(identity.encode("utf-8")).hexdigest()[:12]


def _short_name(expression: str) -> str:
    text = " ".join(expression.split())
    if len(text) <= 48:
        return text
    return text[:45] + "..."


def _naive_index(values) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.to_datetime(values))
    if index.tz is not None:
        index = pd.DatetimeIndex(index.strftime("%Y-%m-%d"))
    return index.normalize()


def _float_or_nan(value) -> float:
    if value is None:
        return float("nan")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number


def _correlation(left: pd.Series, right: pd.Series) -> float:
    joined = pd.concat([left.rename("a"), right.rename("b")], axis=1, join="inner").dropna()
    if len(joined) < MIN_OVERLAP:
        return float("nan")
    if float(joined["a"].std(ddof=1)) == 0 or float(joined["b"].std(ddof=1)) == 0:
        return float("nan")
    return float(joined["a"].corr(joined["b"]))
