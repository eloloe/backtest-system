"""Price provider selection.

``--source`` or ``BACKTEST_DATA_PROVIDER`` picks the source. With neither,
US names use Yahoo, a Taiwan-only list uses Shioaji when both keys are
set and FinMind otherwise, and a crypto-only list uses Binance.
Tiingo, Polygon, and Shioaji raise ``MissingApiKeyError`` when their
key is unset.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence

from backtest_system.providers.base import (
    DataProviderConfigError,
    MissingApiKeyError,
    PriceProvider,
    ProviderError,
)
from backtest_system.providers.cache import CachingProvider
from backtest_system.providers.crypto import CcxtProvider
from backtest_system.providers.finmind import FinMindProvider
from backtest_system.providers.polygon import PolygonProvider
from backtest_system.providers.shioaji import ShioajiProvider
from backtest_system.providers.tiingo import TiingoProvider
from backtest_system.providers.yahoo import YahooProvider

_FACTORIES: dict[str, type[PriceProvider]] = {
    "yahoo": YahooProvider,
    "tiingo": TiingoProvider,
    "polygon": PolygonProvider,
    "shioaji": ShioajiProvider,
    "finmind": FinMindProvider,
    "ccxt": CcxtProvider,
    "binance": CcxtProvider,
    "okx": CcxtProvider,
}

_TAIWAN_ROOTS = {"TX", "TXF", "MTX", "MXF", "TXO", "TX1", "TX2", "TX4", "TX5", "TEO", "TFO"}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def choose_source(symbols: Sequence[str] | None = None, explicit: str | None = None) -> str:
    """Name to pass to :func:`get_provider`. Explicit and the env var win."""
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip().lower()
    env = os.environ.get("BACKTEST_DATA_PROVIDER", "").strip().lower()
    if env:
        return env
    names = [str(symbol).strip() for symbol in (symbols or []) if str(symbol).strip()]
    if names and all(_looks_crypto(symbol) for symbol in names):
        return "binance"
    if names and all(_looks_taiwan(symbol) for symbol in names):
        key = os.environ.get("SHIOAJI_API_KEY", "").strip()
        secret = os.environ.get("SHIOAJI_SECRET_KEY", "").strip()
        if key and secret:
            return "shioaji"
        return "finmind"
    return "yahoo"


def get_provider(name: str | None = None) -> PriceProvider:
    """Build the provider named by ``name`` or ``BACKTEST_DATA_PROVIDER``."""
    selected = name if name is not None else os.environ.get("BACKTEST_DATA_PROVIDER", "yahoo")
    key = selected.strip().lower() or "yahoo"
    factory = _FACTORIES.get(key)
    if factory is None:
        known = ", ".join(_FACTORIES)
        raise DataProviderConfigError(
            f"Unknown data provider {selected!r}. Expected one of: {known}."
        )

    if key in {"binance", "okx"}:
        provider = CcxtProvider(key)
    elif key == "ccxt":
        provider = CcxtProvider()
    else:
        provider = factory()
    if not _cache_enabled():
        return provider

    cache_dir = os.environ.get("BACKTEST_DATA_CACHE_DIR", "data_cache")
    return CachingProvider(provider, cache_dir)


def _looks_crypto(symbol: str) -> bool:
    text = symbol.strip().upper()
    if "/" in text:
        return True
    return text.endswith("-USD") or text.endswith("-USDT") or text.endswith("-USDC")


def _looks_taiwan(symbol: str) -> bool:
    text = symbol.strip().upper()
    if text.endswith(".TW") or text.endswith(".TWO"):
        return True
    if re.fullmatch(r"\d{4,6}[A-Z]?", text):
        return True
    if text in _TAIWAN_ROOTS or text.startswith("TXO"):
        return True
    if re.fullmatch(r"(TXF|MTX|MXF|TX)R[12]", text):
        return True
    if re.fullmatch(r"(TXF|MTX|MXF|TX)[A-L]\d", text):
        return True
    if re.fullmatch(r"[A-Z]{2,4}\d{3,}[A-L]\d", text):
        return True
    return False


def _cache_enabled() -> bool:
    raw = os.environ.get("BACKTEST_DATA_CACHE")
    if raw is None or raw.strip() == "":
        return True
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise DataProviderConfigError(
        f"BACKTEST_DATA_CACHE must be 0/1/true/false, got {raw!r}."
    )


__all__ = [
    "CachingProvider",
    "CcxtProvider",
    "DataProviderConfigError",
    "FinMindProvider",
    "MissingApiKeyError",
    "PolygonProvider",
    "PriceProvider",
    "ProviderError",
    "ShioajiProvider",
    "TiingoProvider",
    "YahooProvider",
    "choose_source",
    "get_provider",
]
