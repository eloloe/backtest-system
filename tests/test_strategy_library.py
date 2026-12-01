"""Every named strategy can run offline and still writes equity and drawdown."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest_system.cli import quick_config
from backtest_system.research.runner import run_research, write_report
from backtest_system.strategies import canonical_strategy
from backtest_system.strategies.library import BLURB

ROOT = Path(__file__).resolve().parents[1]


def _ohlcv(close: pd.Series) -> pd.DataFrame:
    opened = close.shift(1)
    opened.iloc[0] = close.iloc[0]
    return pd.DataFrame(
        {
            "Open": opened.astype(float),
            "High": np.maximum(opened, close) * 1.01,
            "Low": np.minimum(opened, close) * 0.99,
            "Close": close.astype(float),
            "Volume": 1_000_000.0,
        },
        index=close.index,
    )


def _prices(symbols, index) -> dict:
    frames = {}
    for i, symbol in enumerate(symbols):
        rng = np.random.default_rng(i + 3)
        steps = rng.normal(0.0004, 0.01, len(index))
        close = pd.Series(100 * np.exp(np.cumsum(steps)), index=index)
        frames[symbol] = _ohlcv(close)
    return frames


@pytest.mark.parametrize("name", sorted(BLURB))
def test_strategy_writes_equity_and_drawdown(name, tmp_path):
    index = pd.bdate_range("2016-01-04", periods=420)
    config = quick_config(
        name,
        start=index[0].date().isoformat(),
        end=(index[-1] + pd.Timedelta(days=1)).date().isoformat(),
        benchmark="",
        benchmark_given=True,
        output_dir=str(tmp_path / name),
    )
    assert canonical_strategy(config.strategy) == canonical_strategy(name)
    symbols = list(dict.fromkeys([*config.tickers, "SPY"]))
    result = run_research(config, prices=_prices(symbols, index))
    written = write_report(result, tmp_path / name)
    equity = written["equity_html"].read_text(encoding="utf-8")
    drawdown = written["drawdown_html"].read_text(encoding="utf-8")
    page = written["report_html"].read_text(encoding="utf-8")
    assert "\\u6de8\\u503c" in equity
    assert "\\u56de\\u64a4" in drawdown
    assert "資料來源" in page
    assert result.equity.notna().all()
    assert len(result.equity) >= 2


def test_blurbs_are_one_line_and_have_no_emoji():
    for text in BLURB.values():
        assert text
        assert "\n" not in text
        assert len(text) < 40
        assert not any(0x1F300 <= ord(char) <= 0x1FAFF for char in text)


def test_turtle_does_not_bet_the_whole_account_when_volatility_is_wide():
    from backtest_system.strategies import build_strategy

    index = pd.bdate_range("2018-01-02", periods=80)
    close = pd.Series(100.0, index=index)
    close.iloc[30:] = np.linspace(100, 160, len(index) - 30)
    wide = _ohlcv(close)
    wide["High"] = wide["Close"] * 1.08
    wide["Low"] = wide["Close"] * 0.92
    book = build_strategy("turtle", {"entry": 10, "exit": 5, "risk_fraction": 0.01}).run_book(
        {"SPY": wide},
        ["SPY"],
        index[0],
        index[-1] + pd.Timedelta(days=1),
        initial_capital=100_000,
        commission=0.0,
        slippage=0.0,
    )
    assert book.equity.iloc[0] == pytest.approx(100_000)
    assert not book.trades.empty
    assert book.trades.iloc[0]["action"] == "BUY"
    assert book.trades.iloc[0]["shares"] * book.trades.iloc[0]["price"] < 100_000
