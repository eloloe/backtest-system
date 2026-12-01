"""Crypto daily bars from a public exchange, via ccxt.

Binance and OKX public candles do not need a key. No account, no order.
"""

from __future__ import annotations

import os

import pandas as pd

from backtest_system.providers.base import (
    DataProviderConfigError,
    OHLCV_COLUMNS,
    PriceProvider,
    ProviderError,
    empty_ohlcv,
    finalize_ohlcv,
    request_window,
)

_EXCHANGES = {"binance", "okx"}
_QUOTE = {"USD": "USDT", "USDC": "USDC", "USDT": "USDT"}


class CcxtProvider(PriceProvider):
    """Daily OHLCV from Binance or OKX. The package is imported on fetch."""

    def __init__(self, exchange: str | None = None):
        raw = exchange if exchange is not None else os.environ.get("CCXT_EXCHANGE", "binance")
        key = str(raw).strip().lower() or "binance"
        if key not in _EXCHANGES:
            known = ", ".join(sorted(_EXCHANGES))
            raise DataProviderConfigError(f"ccxt 交易所必須是 {known}，收到 {raw!r}。")
        self.exchange_id = key
        self.name = key

    def fetch_ohlcv(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        window = request_window(start, end)
        if window is None:
            return empty_ohlcv()
        start_ts, end_ts = window
        pair = _pair(symbol)
        client = _client(self.exchange_id)
        since = int(start_ts.timestamp() * 1000)
        until = int(end_ts.timestamp() * 1000)
        rows: list = []
        cursor = since
        while cursor < until:
            try:
                batch = client.fetch_ohlcv(pair, timeframe="1d", since=cursor, limit=1000)
            except Exception as exc:
                raise ProviderError(f"{self.exchange_id} 日線失敗: {exc}") from None
            if not batch:
                break
            rows.extend(batch)
            last = int(batch[-1][0])
            if last < cursor or len(batch) < 1000:
                break
            cursor = last + 1
        if not rows:
            return empty_ohlcv()
        frame = pd.DataFrame(rows, columns=["ts", *OHLCV_COLUMNS])
        frame.index = pd.to_datetime(frame["ts"], unit="ms")
        return finalize_ohlcv(frame.loc[:, OHLCV_COLUMNS], start, end)


def _pair(symbol: str) -> str:
    text = symbol.strip().upper().replace("-", "/")
    if "/" not in text:
        raise ProviderError(f"{symbol.strip()!r} 不是交易對。加密貨幣請用 BTC/USDT 或 BTC-USD。")
    base, quote = text.split("/", 1)
    quote = _QUOTE.get(quote, quote)
    if not base or not quote:
        raise ProviderError(f"無法解析交易對 {symbol.strip()!r}。")
    return f"{base}/{quote}"


def _client(exchange_id: str):
    try:
        import ccxt
    except ImportError as exc:
        raise DataProviderConfigError(
            "選了加密貨幣來源，但沒有安裝 ccxt。請執行 pip install -e \".[crypto]\"。"
        ) from exc
    factory = getattr(ccxt, exchange_id, None)
    if factory is None:
        raise DataProviderConfigError(f"這版 ccxt 沒有 {exchange_id}。")
    return factory({"enableRateLimit": True})
