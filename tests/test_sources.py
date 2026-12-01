"""Data-source selection and parsers. No network."""

import pandas as pd
import pytest

from providers import (
    CcxtProvider,
    DataProviderConfigError,
    FinMindProvider,
    choose_source,
    get_provider,
)
from providers.base import ProviderError


def test_auto_source_follows_the_symbols(monkeypatch):
    monkeypatch.delenv("BACKTEST_DATA_PROVIDER", raising=False)
    monkeypatch.delenv("SHIOAJI_API_KEY", raising=False)
    monkeypatch.delenv("SHIOAJI_SECRET_KEY", raising=False)
    assert choose_source(["AAPL", "SPY"]) == "yahoo"
    assert choose_source(["2330.TW", "0050.TW"]) == "finmind"
    assert choose_source(["BTC-USD"]) == "binance"
    assert choose_source(["2330.TW"], "yahoo") == "yahoo"
    monkeypatch.setenv("SHIOAJI_API_KEY", "key")
    monkeypatch.setenv("SHIOAJI_SECRET_KEY", "secret")
    assert choose_source(["TXF"]) == "shioaji"
    monkeypatch.setenv("BACKTEST_DATA_PROVIDER", "polygon")
    assert choose_source(["2330.TW"]) == "polygon"


def test_finmind_parses_stock_rows(monkeypatch):
    seen = {}

    def fake_json(url, params, headers, provider):
        seen["params"] = params
        seen["headers"] = headers
        return {
            "data": [
                {
                    "date": "2020-01-02",
                    "open": 10,
                    "max": 12,
                    "min": 9,
                    "close": 11,
                    "Trading_Volume": 1000,
                },
                {
                    "date": "2020-01-03",
                    "open": 11,
                    "max": 11,
                    "min": 10,
                    "close": 10.5,
                    "Trading_Volume": 800,
                },
            ]
        }

    monkeypatch.setattr("backtest_system.providers.finmind.request_json", fake_json)
    frame = FinMindProvider().fetch_ohlcv("2330.TW", "2020-01-02", "2020-01-04")
    assert seen["params"]["dataset"] == "TaiwanStockPrice"
    assert seen["params"]["data_id"] == "2330"
    assert seen["headers"] is None
    assert frame["Close"].tolist() == [11.0, 10.5]
    assert list(frame.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_finmind_rejects_us_symbols():
    with pytest.raises(ProviderError, match="yahoo"):
        FinMindProvider().fetch_ohlcv("AAPL", "2020-01-01", "2020-02-01")


def test_ccxt_parses_public_candles_without_keys(monkeypatch):
    class _Exchange:
        def __init__(self, options):
            assert options["enableRateLimit"] is True
            self.calls = []

        def fetch_ohlcv(self, symbol, timeframe, since, limit):
            self.calls.append(symbol)
            if since > 1_577_923_200_000:
                return []
            # 2020-01-02 and 2020-01-03 UTC midnights.
            return [
                [1_577_923_200_000, 100, 110, 90, 105, 12],
                [1_578_009_600_000, 105, 112, 100, 108, 9],
            ]

    class _Ccxt:
        binance = _Exchange

    monkeypatch.setitem(__import__("sys").modules, "ccxt", _Ccxt)
    frame = CcxtProvider("binance").fetch_ohlcv("BTC-USD", "2020-01-02", "2020-01-05")
    assert frame["Close"].tolist() == [105.0, 108.0]
    assert frame.index[0] == pd.Timestamp("2020-01-02")


def test_missing_ccxt_is_a_config_error(monkeypatch):
    import builtins

    real = builtins.__import__

    def _blocked(name, *args, **kwargs):
        if name == "ccxt":
            raise ImportError("no ccxt")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)
    with pytest.raises(DataProviderConfigError, match="ccxt"):
        CcxtProvider("okx").fetch_ohlcv("ETH/USDT", "2020-01-01", "2020-02-01")


def test_unknown_exchange_is_rejected():
    with pytest.raises(DataProviderConfigError, match="Unknown"):
        get_provider("coinbase")
