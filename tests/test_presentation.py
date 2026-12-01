"""Presentation: one chart theme, the HTML report, and the short command."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_system.cli import main, quick_config
from backtest_system.research.report import monthly_returns_figure, write_report
from backtest_system.research.runner import RunConfig, run_research
from backtest_system.research.theme import PAPER, apply
from backtest_system.research.walk_forward import equity_figure

ROOT = Path(__file__).resolve().parents[1]


def _ohlcv(close: pd.Series) -> pd.DataFrame:
    opened = close.shift(1)
    opened.iloc[0] = close.iloc[0]
    return pd.DataFrame(
        {
            "Open": opened.astype(float),
            "High": np.maximum(opened, close),
            "Low": np.minimum(opened, close),
            "Close": close.astype(float),
            "Volume": 1.0,
        },
        index=close.index,
    )


def test_equity_figure_keeps_its_title_and_uses_the_shared_paper():
    index = pd.bdate_range("2020-01-02", periods=12)
    equity = pd.Series(np.linspace(10, 12, len(index)), index=index)
    fig = equity_figure(equity, "淨值")
    assert fig.layout.title.text == "淨值"
    assert fig.layout.paper_bgcolor == PAPER
    again = apply(fig)
    assert again.layout.title.text == "淨值"


def test_quick_command_has_defaults_and_does_not_fetch(tmp_path):
    config = quick_config(
        "均線交叉 (MA Cross)",
        tickers="aapl, msft",
        start="2020-01-01",
        end="2021-01-01",
        output_dir=str(tmp_path),
        benchmark="",
        benchmark_given=True,
    )
    assert config.strategy == "ma_cross"
    assert config.tickers == ["AAPL", "MSFT"]
    assert config.benchmark is None
    assert config.output_dir == str(tmp_path)

    plain = quick_config("trend_stop", start="2019-01-01", end="2020-01-01")
    assert plain.tickers == ["SPY"]
    assert plain.benchmark == "SPY"
    assert plain.output_dir == "output/trend_stop"

    book = quick_config("core_satellite", start="2019-01-01", end="2020-01-01")
    assert book.core_satellite["core_symbol"] == "SPY"
    assert "AAPL" in book.tickers


def test_run_help_mentions_the_three_step_command(capsys):
    assert main(["--help"]) == 0
    assert "backtest run trend_stop --report" in capsys.readouterr().out
    assert main([]) == 2


def test_report_page_has_the_curves_and_the_chart_file_keeps_the_title(tmp_path, capsys):
    index = pd.bdate_range("2018-01-02", periods=80)
    close = pd.Series(np.linspace(20, 30, len(index)), index=index)
    bench = pd.Series(np.linspace(100, 110, len(index)), index=index)
    config = RunConfig(
        strategy="ma_cross",
        tickers=["AAA"],
        start=index[0].date().isoformat(),
        end=(index[-1] + pd.Timedelta(days=1)).date().isoformat(),
        benchmark="SPY",
        initial_capital=50_000,
        commission=0.0,
        slippage=0.0,
        risk_free_rate=0.0,
        warmup_bars=0,
        params={"short_window": 5, "long_window": 15, "ma_type": "SMA"},
        output_dir=str(tmp_path),
    )
    result = run_research(config, prices={"AAA": _ohlcv(close), "SPY": _ohlcv(bench)})
    written = write_report(result, tmp_path)
    equity_html = written["equity_html"].read_text(encoding="utf-8")
    assert "\\u6de8\\u503c" in equity_html
    page = written["report_html"].read_text(encoding="utf-8")
    assert "回測報告" in page
    assert "資料來源" in page
    assert "呼叫端提供" in page
    assert "均線交叉" in page
    assert "月報酬" in page
    assert "prefers-color-scheme: dark" in page
    assert monthly_returns_figure(result.monthly_returns).data[0].type == "heatmap"

    code = capsys.readouterr()
    assert code.out == ""


def test_user_facing_files_have_no_emoji():
    paths = [
        ROOT / "README.md",
        ROOT / "app.py",
        ROOT / "src" / "backtest_system" / "cli.py",
        ROOT / "src" / "backtest_system" / "research" / "report.py",
        ROOT / "src" / "backtest_system" / "research" / "theme.py",
        ROOT / ".streamlit" / "config.toml",
        ROOT / ".devcontainer" / "devcontainer.json",
    ]
    blocked = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if any(_is_emoji(char) for char in line):
                blocked.append(f"{path.relative_to(ROOT)}:{lineno}")
    assert blocked == []


def _is_emoji(char: str) -> bool:
    code = ord(char)
    return (
        0x1F300 <= code <= 0x1FAFF
        or 0x1F1E6 <= code <= 0x1F1FF
        or 0x2600 <= code <= 0x27BF
        or code in {0xFE0F, 0x200D}
    )


def test_app_script_parses():
    ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
