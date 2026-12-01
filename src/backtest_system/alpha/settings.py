"""Knobs for one alpha run.

Headline returns, drawdown, and fitness all divide by half the book.
With the default book of 20,000,000 that denominator is 10,000,000.
Full-book figures are reported beside them and are not the headline.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

NEUTRALIZATIONS = ("none", "market", "sector", "industry", "subindustry")
NAN_HANDLING = ("on", "off")


class SettingsError(ValueError):
    """A setting is outside the small set this engine actually runs."""


@dataclass
class AlphaSettings:
    region: str = "us"
    universe: str = "top100"
    # M: re-rank the liquid names at each month-end. Q: each quarter-end.
    rank_frequency: str = "M"
    symbols: tuple[str, ...] | None = None
    neutralization: str = "industry"
    decay: int = 0
    truncation: float | None = 0.1
    rescale_after_truncation: bool = True
    pasteurize: bool = True
    nan_handling: str = "off"
    booksize: float = 20_000_000.0
    cost_bps: float = 5.0
    start: str = "2021-01-01"
    end: str = "2026-01-01"
    holdout_start: str | None = None
    provider: str | None = None
    use_gpu: bool = False
    # Only delay 1 is implemented: the expression sees today's close, and
    # the book earns the next session's close-to-close move.
    delay: int = 1

    def validate(self) -> None:
        if self.region.strip().lower() not in {"us", "tw"}:
            raise SettingsError("region must be us or tw")
        key = str(self.rank_frequency).strip().upper()
        if key in {"M", "MONTH", "MONTHLY"}:
            self.rank_frequency = "M"
        elif key in {"Q", "QUARTER", "QUARTERLY"}:
            self.rank_frequency = "Q"
        else:
            raise SettingsError("rank frequency must be M or Q")
        if self.neutralization not in NEUTRALIZATIONS:
            raise SettingsError(
                "neutralization must be none, market, sector, industry, or subindustry"
            )
        if self.nan_handling not in NAN_HANDLING:
            raise SettingsError("nan handling must be on or off")
        if int(self.decay) < 0:
            raise SettingsError("decay must be zero or a positive number of days")
        if self.truncation is not None:
            trunc = float(self.truncation)
            if not (0 < trunc <= 1):
                raise SettingsError("truncation is a fraction of the book, for example 0.08")
        if float(self.booksize) <= 0:
            raise SettingsError("booksize must be positive")
        if float(self.cost_bps) < 0:
            raise SettingsError("cost must be zero or a positive number of basis points")
        if int(self.delay) != 1:
            raise SettingsError("only delay 1 is implemented")
        start = _day(self.start, "start")
        end = _day(self.end, "end")
        if start >= end:
            raise SettingsError("start must be earlier than end")
        if self.holdout_start:
            holdout = _day(self.holdout_start, "holdout")
            if not (start < holdout < end):
                raise SettingsError("holdout must sit strictly inside the sample")

    @property
    def half_book(self) -> float:
        return float(self.booksize) / 2.0

    @property
    def currency(self) -> str:
        from backtest_system.alpha.universes import currency_for

        return currency_for(self.region)


def _day(value: str, label: str) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"{label} is not a date: {value!r}") from exc
    if pd.isna(stamp):
        raise SettingsError(f"{label} is not a date: {value!r}")
    if stamp.tzinfo is not None:
        stamp = pd.Timestamp(stamp.strftime("%Y-%m-%d"))
    return stamp.normalize()
