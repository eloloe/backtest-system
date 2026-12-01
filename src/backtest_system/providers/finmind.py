"""Taiwan stocks, ETFs, and index futures from FinMind.

The public endpoint works without a token. ``FINMIND_TOKEN`` is sent when
it is set, which raises the free quota. Prices are exchange prints.
"""

from __future__ import annotations

import os
import re

import pandas as pd

from backtest_system.providers.base import (
    OHLCV_COLUMNS,
    PriceProvider,
    ProviderError,
    empty_ohlcv,
    finalize_ohlcv,
    request_json,
    request_window,
)

_URL = "https://api.finmindtrade.com/api/v4/data"
_EQUITY = re.compile(r"\d{4,6}[A-Z]?")
_FUTURES = {
    "TX": "TX",
    "TXF": "TX",
    "TXFR1": "TX",
    "MTX": "MTX",
    "MXF": "MTX",
    "MXFR1": "MTX",
}


class FinMindProvider(PriceProvider):
    """Daily bars from FinMind. No order calls. A token is optional."""

    name = "finmind"

    def __init__(self, token: str | None = None):
        raw = token if token is not None else os.environ.get("FINMIND_TOKEN", "")
        self._token = raw.strip()

    def fetch_ohlcv(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        if request_window(start, end) is None:
            return empty_ohlcv()
        dataset, data_id = _target(symbol)
        start_s, end_s = _dates(start, end)
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else None
        payload = request_json(
            _URL,
            params={
                "dataset": dataset,
                "data_id": data_id,
                "start_date": start_s,
                "end_date": end_s,
            },
            headers=headers,
            provider="FinMind",
        )
        if not payload:
            return empty_ohlcv()
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not rows:
            return empty_ohlcv()
        return finalize_ohlcv(_frame(rows), start, end)


def _target(symbol: str) -> tuple[str, str]:
    text = symbol.strip().upper()
    if text.endswith(".TWO"):
        text = text[: -len(".TWO")]
    elif text.endswith(".TW"):
        text = text[: -len(".TW")]
    if text in _FUTURES:
        return "TaiwanFuturesDaily", _FUTURES[text]
    if _EQUITY.fullmatch(text):
        return "TaiwanStockPrice", text
    raise ProviderError(
        f"FinMind 不涵蓋 {symbol.strip()!r}。台股與台指期用這條，其他請改 yahoo 或 ccxt。"
    )


def _dates(start: str, end: str) -> tuple[str, str]:
    window = request_window(start, end)
    if window is None:
        raise ProviderError("invalid date window")
    start_ts, end_ts = window
    # FinMind's end_date is inclusive. The last day inside [start, end) is end - 1ns.
    last = end_ts - pd.Timedelta(nanoseconds=1)
    return start_ts.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")


def _frame(rows: list) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty or "date" not in frame.columns:
        return empty_ohlcv()
    renamed = frame.rename(
        columns={
            "open": "Open",
            "max": "High",
            "min": "Low",
            "close": "Close",
            "Trading_Volume": "Volume",
            "trading_volume": "Volume",
            "volume": "Volume",
        }
    )
    renamed.index = pd.DatetimeIndex(pd.to_datetime(renamed["date"]))
    missing = [col for col in OHLCV_COLUMNS if col not in renamed.columns]
    if missing:
        raise ProviderError(f"FinMind price data missing columns: {', '.join(missing)}")
    return renamed.loc[:, OHLCV_COLUMNS]
