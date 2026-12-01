"""Per-asset cost legs for the vectorized search.

Rates come from ``resolve_costs``. A weight of 0 or 1 with no residual
position reproduces that schedule: US commission (and the flat fee) on
both sides, Taiwan brokerage with its cash minimum, and the sell-side
transaction tax only on sales. Slippage moves the fill off the open,
buy up and sell down.

The kernel is fully funded. A target weight is a fraction of equity at
the raw open, clipped to ``[0, 1]``. There is no margin. The Taiwan
minimum is a cash amount, so results depend on ``initial_capital``.
"""

from __future__ import annotations

from dataclasses import dataclass

from backtest_system.engine.costs import resolve_costs


@dataclass(frozen=True)
class SearchCosts:
    market: str
    slippage: float
    buy_rate: float
    sell_extra: float
    flat: float
    minimum: float
    multiplier: float

    def as_dict(self) -> dict:
        return {
            "market": self.market,
            "slippage": self.slippage,
            "buy_rate": self.buy_rate,
            "sell_extra": self.sell_extra,
            "flat": self.flat,
            "minimum": self.minimum,
            "multiplier": self.multiplier,
        }


def costs_for(
    symbol: str,
    market: str,
    *,
    commission_bps: float | None = None,
    slippage_bps: float | None = None,
) -> SearchCosts:
    """Build one schedule. ``commission_bps`` / ``slippage_bps`` override the US leg."""
    resolved = resolve_costs(
        symbol=symbol,
        market=market,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
    )
    if resolved.market == "TW":
        return SearchCosts(
            market="TW",
            slippage=float(resolved.slippage_rate),
            buy_rate=float(resolved.brokerage_rate),
            sell_extra=float(resolved.sell_tax_rate),
            flat=0.0,
            minimum=float(resolved.brokerage_min),
            multiplier=float(resolved.contract_multiplier),
        )
    return SearchCosts(
        market=str(resolved.market),
        slippage=float(resolved.slippage_rate),
        buy_rate=float(resolved.commission_rate),
        sell_extra=0.0,
        flat=float(resolved.commission_flat),
        minimum=0.0,
        multiplier=float(resolved.contract_multiplier),
    )
