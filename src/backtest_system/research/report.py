"""Charts and files shared by the CLI and the Streamlit app.

One finished run writes an equity curve (strategy, buy-and-hold benchmark,
noise path, trade markers), a drawdown, a 252-day rolling Sharpe, a monthly
return heatmap, and one HTML report that puts those on a single page.
``metrics.json`` also carries the structured selection block.
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backtest_system.research.theme import (
    BENCHMARK,
    CROSSCHECK,
    EQUITY,
    FONT,
    HAIRLINE,
    HEATMAP,
    INK,
    MONTHS,
    MUTED,
    NEGATIVE,
    NOISE,
    PAINT_JS,
    POSITIVE,
    VOLUME,
    apply,
    chart_config,
    document,
)
from backtest_system.research.walk_forward import equity_figure
from backtest_system.strategies import canonical_strategy

_LABELS = {
    "buy_and_hold": "買進持有",
    "ma_cross": "均線交叉",
    "ema_cross": "EMA 交叉",
    "donchian": "唐奇安突破",
    "turtle": "海龜",
    "keltner": "肯特納突破",
    "bollinger_breakout": "布林突破",
    "tsmom": "時間序列動能",
    "rsi": "RSI",
    "bollinger": "布林通道",
    "macd": "MACD",
    "trend_stop": "趨勢停損",
    "cross_section": "橫截面動能",
    "etf_rotation": "ETF 輪動",
    "dual_momentum": "雙重動能",
    "supertrend": "超級趨勢",
    "adx": "ADX 過濾",
    "risk_parity": "風險平價",
    "core_satellite": "核心衛星",
}

_SOURCE_LABELS = {
    "yahoo": "Yahoo",
    "finmind": "FinMind",
    "shioaji": "永豐 Shioaji",
    "ccxt": "ccxt",
    "binance": "Binance",
    "okx": "OKX",
    "tiingo": "Tiingo",
    "polygon": "Polygon",
    "provided": "呼叫端提供",
}


def source_label(name: str | None) -> str:
    key = str(name or "").strip().lower()
    if not key:
        return "未記錄"
    return _SOURCE_LABELS.get(key, key)


def strategy_label(name: str) -> str:
    try:
        key = canonical_strategy(name)
    except ValueError:
        return str(name)
    return _LABELS.get(key, str(name))


def comparison_equity_figure(equity: pd.Series, title: str, extras: Sequence[tuple] = (), trades=None) -> go.Figure:
    """Strategy equity, then any benchmark or noise curves, then trade markers."""
    fig = equity_figure(equity, title)
    for name, series, dash, color in extras:
        if series is None or len(series) == 0:
            continue
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series,
                name=str(name),
                line=dict(color=color, width=1.5, dash=dash),
            )
        )
    if trades is not None and not getattr(trades, "empty", True) and "action" in trades.columns:
        _add_trades(fig, equity, trades)
    return fig


def rolling_sharpe_figure(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    window: int = 252,
    title: str = "滾動夏普（252 天）",
) -> go.Figure:
    """Same rolling Sharpe the single-run page used to draw inline."""
    clean = pd.Series(returns, dtype="float64").replace([float("inf"), float("-inf")], pd.NA)
    rolling = clean.rolling(int(window)).apply(
        lambda sample: _window_sharpe(sample, risk_free_rate),
        raw=False,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rolling.index,
            y=rolling,
            name="滾動夏普",
            line=dict(color=EQUITY, width=1.75),
        )
    )
    fig.add_hline(y=1, line_dash="dot", line_color=MUTED, line_width=1, annotation_text="1")
    fig.add_hline(y=0, line_dash="dot", line_color=HAIRLINE, line_width=1)
    finite = rolling.replace([float("inf"), float("-inf")], pd.NA).dropna()
    low = float(finite.min()) if len(finite) else 0.0
    high = float(finite.max()) if len(finite) else 1.0
    span = high - low
    pad = 0.2 if span == 0 else max(0.15, span * 0.08)
    fig.update_yaxes(range=[min(low, 0.0) - pad, max(high, 1.0) + pad])
    fig.update_layout(title=title, xaxis_title="日期", yaxis_title="夏普", height=320)
    return apply(fig, height=320)


def monthly_returns_figure(monthly: pd.DataFrame, title: str = "月報酬") -> go.Figure:
    """Year by month. Empty frames still get a titled, themed figure."""
    fig = go.Figure()
    if monthly is None or monthly.empty:
        fig.update_layout(title=title, height=220)
        return apply(fig, height=220, grid=False)
    values = monthly.reindex(columns=list(range(1, 13)))
    z_vals = values.to_numpy(dtype=float) * 100.0
    text = np.where(
        np.isnan(z_vals),
        "",
        np.vectorize(lambda value: "" if not np.isfinite(value) else f"{value:.1f}%")(z_vals),
    )
    fig.add_trace(
        go.Heatmap(
            z=z_vals,
            x=MONTHS,
            y=[str(year) for year in values.index],
            colorscale=HEATMAP,
            zmid=0,
            text=text,
            texttemplate="%{text}",
            textfont=dict(family=FONT, size=11, color=INK),
            colorbar=dict(title="", thickness=10, len=0.8, tickformat=".0f"),
            hovertemplate="%{y} %{x}<br>%{z:.1f}%<extra></extra>",
            xgap=4,
            ygap=4,
            showscale=True,
        )
    )
    height = max(240, 36 * len(values.index) + 140)
    fig.update_layout(title=title, height=height)
    return apply(fig, height=height, grid=False)


def annual_returns_figure(annual: pd.Series, title: str = "年報酬") -> go.Figure:
    fig = go.Figure()
    if annual is None or len(annual) == 0:
        fig.update_layout(title=title, height=260)
        return apply(fig, height=260)
    colors = [POSITIVE if float(value) >= 0 else NEGATIVE for value in annual.values]
    fig.add_trace(
        go.Bar(
            x=annual.index.year.astype(str),
            y=annual.values * 100.0,
            marker_color=colors,
            text=[f"{float(value) * 100:.1f}" for value in annual.values],
            textposition="outside",
            cliponaxis=False,
            name="年報酬",
        )
    )
    fig.add_hline(y=0, line_color=HAIRLINE, line_width=1)
    fig.update_layout(
        title=title,
        xaxis_title="年",
        yaxis_title="報酬 (%)",
        height=320,
        showlegend=False,
    )
    return apply(fig, height=320)


def returns_histogram(returns: pd.Series, *, title: str = "日報酬分布", marks: Sequence[tuple] = ()) -> go.Figure:
    """``marks`` is ``(percent, label)`` vertical lines, for VaR and the like."""
    clean = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna() * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=clean,
            nbinsx=48,
            name="日報酬",
            marker_color=EQUITY,
            marker_line_width=0,
        )
    )
    for value, name in marks:
        fig.add_vline(
            x=float(value),
            line_dash="dash",
            line_color=NEGATIVE,
            line_width=1,
            annotation_text=str(name),
            annotation_position="top left",
        )
    fig.update_layout(
        title=title,
        xaxis_title="日報酬 (%)",
        yaxis_title="天數",
        height=300,
        showlegend=False,
    )
    return apply(fig, height=300)


def rolling_volatility_figure(returns: pd.Series, window: int = 30, title: str = "滾動波動") -> go.Figure:
    roll = pd.Series(returns).rolling(int(window)).std() * math.sqrt(252) * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=roll.index,
            y=roll,
            name=f"{int(window)} 日",
            line=dict(color=BENCHMARK, width=1.75),
        )
    )
    fig.update_layout(title=title, xaxis_title="日期", yaxis_title="年化波動 (%)", height=320)
    return apply(fig, height=320)


def score_figure(symbols, scores, title: str = "因子分數") -> go.Figure:
    scores = list(scores)
    colors = [POSITIVE if float(value) >= 0 else NEGATIVE for value in scores]
    fig = go.Figure(
        go.Bar(
            x=list(symbols),
            y=scores,
            marker_color=colors,
            text=[f"{float(value):.2f}" for value in scores],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="代碼",
        yaxis_title="分數",
        height=320,
        showlegend=False,
    )
    return apply(fig, height=320)


def signal_figure(data: pd.DataFrame, trades: pd.DataFrame) -> go.Figure:
    """Price of one name, with that name's fills and volume underneath."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.74, 0.26],
        vertical_spacing=0.04,
    )
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Close"],
            name="收盤價",
            line=dict(color=EQUITY, width=1.5),
        ),
        row=1,
        col=1,
    )
    plot_trades = trades if trades is not None else pd.DataFrame()
    if not plot_trades.empty and "action" in plot_trades.columns:
        for action, name, color, symbol in (
            ("BUY", "買入", POSITIVE, "triangle-up"),
            ("SELL", "賣出", NEGATIVE, "triangle-down"),
        ):
            side = plot_trades[plot_trades["action"] == action]
            if side.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=side["date"],
                    y=data["Close"].reindex(side["date"]).values,
                    mode="markers",
                    name=name,
                    marker=dict(color=color, size=9, symbol=symbol, line=dict(width=0)),
                ),
                row=1,
                col=1,
            )
    if "Volume" in data.columns:
        fig.add_trace(
            go.Bar(x=data.index, y=data["Volume"], name="成交量", marker_color=VOLUME),
            row=2,
            col=1,
        )
    fig.update_layout(height=520)
    fig.update_yaxes(title_text="價格", row=1, col=1)
    fig.update_yaxes(title_text="量", row=2, col=1)
    fig.update_xaxes(title_text="日期", row=2, col=1)
    return apply(fig, height=520)


def reference_colors() -> dict[str, str]:
    """Line colors the runner uses when it adds a benchmark, noise, or second book."""
    return {"benchmark": BENCHMARK, "noise": NOISE, "crosscheck": CROSSCHECK}


def write_report(result, output_dir) -> dict[str, Path]:
    """Write the standard pack. Paths are absolute ``Path`` objects."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    equity_path = directory / "equity.html"
    drawdown_path = directory / "drawdown.html"
    rolling_path = directory / "rolling_sharpe.html"
    _write_figure(result.equity_figure, equity_path)
    _write_figure(result.drawdown_figure, drawdown_path)
    rolling = result.rolling_sharpe_figure
    if rolling is not None:
        _write_figure(rolling, rolling_path)
    result.equity.rename("equity").to_csv(directory / "equity.csv")

    display_frame = pd.DataFrame(list(result.metrics_display.items()), columns=["指標", "數值"])
    display_frame.to_csv(directory / "metrics.csv", index=False)
    payload = {
        "strategy": result.config.strategy,
        "symbols": result.symbols,
        "start": result.config.start,
        "end": result.config.end,
        "walk_forward": result.config.walk_forward,
        "benchmark": result.config.benchmark,
        "source": getattr(result, "source", "") or result.config.provider or "",
        "metrics": result.metrics_display,
        "metrics_raw": _jsonable(result.metrics),
        "comparison": _jsonable(getattr(result, "comparison", {}) or {}),
        "selection": _jsonable(getattr(result, "selection", None)),
        "crosscheck": _jsonable(getattr(result, "crosscheck", None)),
        "notes": result.notes,
    }
    walk = result.walk_forward
    if walk is not None and walk.holdout is not None:
        payload["holdout_selection"] = _jsonable(getattr(walk.holdout, "selection", None))
        payload["holdout_metrics"] = walk.holdout.metrics_display
    (directory / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    written = {
        "equity_html": equity_path,
        "drawdown_html": drawdown_path,
        "rolling_sharpe_html": rolling_path,
        "equity_csv": directory / "equity.csv",
        "metrics_csv": directory / "metrics.csv",
        "metrics_json": directory / "metrics.json",
    }
    monthly = monthly_returns_figure(result.monthly_returns)
    if result.monthly_returns is not None and not result.monthly_returns.empty:
        monthly_path = directory / "monthly.html"
        _write_figure(monthly, monthly_path)
        written["monthly_html"] = monthly_path
    baselines = baseline_frame(result)
    baselines.to_csv(directory / "baselines.csv", index=False)
    written["baselines_csv"] = directory / "baselines.csv"
    crosscheck = getattr(result, "crosscheck", None)
    if crosscheck:
        path = directory / "crosscheck.json"
        path.write_text(
            json.dumps(_jsonable(crosscheck), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        written["crosscheck_json"] = path
    curve = getattr(result, "crosscheck_equity", None)
    if curve is not None and len(curve):
        curve.rename("equity").to_csv(directory / "crosscheck_equity.csv")
        written["crosscheck_equity_csv"] = directory / "crosscheck_equity.csv"
    if result.trades is not None and not result.trades.empty:
        result.trades.to_csv(directory / "trades.csv", index=False)
        written["trades_csv"] = directory / "trades.csv"
    if result.holdings is not None and not result.holdings.empty:
        result.holdings.to_csv(directory / "holdings.csv", index=False)
        written["holdings_csv"] = directory / "holdings.csv"
    if walk is not None:
        fold_table(walk).to_csv(directory / "folds.csv", index=False)
        written["folds_csv"] = directory / "folds.csv"
        frame = trials_frame(getattr(walk, "trials", []), getattr(result, "selection", None))
        if frame is not None and not frame.empty:
            frame.to_csv(directory / "trials.csv", index=False)
            written["trials_csv"] = directory / "trials.csv"
        if walk.holdout is not None:
            holdout = walk.holdout
            _write_figure(holdout.equity_figure, directory / "holdout_equity.html")
            _write_figure(holdout.drawdown_figure, directory / "holdout_drawdown.html")
            written["holdout_equity_html"] = directory / "holdout_equity.html"
            written["holdout_drawdown_html"] = directory / "holdout_drawdown.html"
    report_path = directory / "report.html"
    report_path.write_text(render_report(result), encoding="utf-8")
    written["report_html"] = report_path
    return written


def render_report(result) -> str:
    """One page: four numbers, the curves, the month grid, then the full table."""
    label = strategy_label(result.config.strategy)
    symbols = "、".join(result.symbols) if result.symbols else "沒有標的"
    capital = f"{float(result.config.initial_capital):,.0f}"
    meta = (
        f"{html.escape(symbols)}"
        f" · {html.escape(str(result.config.start))} 到 {html.escape(str(result.config.end))}（不含結束日）"
        f" · 起始資金 {capital}"
        f" · 資料來源 {html.escape(source_label(getattr(result, 'source', '') or result.config.provider))}"
    )
    parts = [
        "<main>",
        '<p class="kicker">回測報告</p>',
        f"<h1>{html.escape(label)}</h1>",
        f'<p class="meta">{meta}</p>',
        _stats_html(result.metrics),
    ]
    charts = [
        (result.equity_figure, "淨值", _equity_caption(result)),
        (result.drawdown_figure, "回撤", "相對這一段的高點，帳戶少了多少。"),
    ]
    if result.rolling_sharpe_figure is not None:
        charts.append((result.rolling_sharpe_figure, "滾動夏普", "用過去約一年的每日報酬計算。虛線是 1 和 0。"))
    if result.monthly_returns is not None and not result.monthly_returns.empty:
        charts.append((monthly_returns_figure(result.monthly_returns), "月報酬", "每格是該月相對月初的變化。"))
    if result.annual_returns is not None and len(result.annual_returns):
        charts.append((annual_returns_figure(result.annual_returns), "年報酬", "每個日曆年從頭到尾的變化。"))
    first = True
    for fig, heading, caption in charts:
        shown = go.Figure(fig)
        shown.layout.title.text = ""
        fragment = shown.to_html(
            full_html=False,
            include_plotlyjs="cdn" if first else False,
            config=chart_config(),
        )
        first = False
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        parts.append(f'<p class="lede">{html.escape(caption)}</p>')
        parts.append(f'<div class="chart">{fragment}</div>')
    walk = result.walk_forward
    if walk is not None and walk.holdout is not None:
        parts.append("<h2>留白的尾段</h2>")
        parts.append('<p class="lede">這一段沒有拿來選參數，也沒有併進上面的曲線。</p>')
        for fig in (walk.holdout.equity_figure, walk.holdout.drawdown_figure):
            shown = go.Figure(fig)
            shown.layout.title.text = ""
            fragment = shown.to_html(full_html=False, include_plotlyjs=False, config=chart_config())
            parts.append(f'<div class="chart">{fragment}</div>')
    if result.notes:
        items = "".join(f"<li>{html.escape(str(note))}</li>" for note in result.notes)
        parts.append("<h2>說明</h2>")
        parts.append(f'<ul class="notes">{items}</ul>')
    parts.append("<details>")
    parts.append("<summary>全部數字</summary>")
    parts.append(_metrics_table(result.metrics_display))
    if walk is not None and walk.holdout is not None:
        parts.append("<h2>留白尾段的數字</h2>")
        parts.append(_metrics_table(walk.holdout.metrics_display))
    parts.append("</details>")
    parts.append("<footer>這份報告只用來研究。過去的結果不是以後的結果。</footer>")
    parts.append("</main>")
    title = f"{label} 回測報告"
    return document(html.escape(title), "\n".join(parts), include_plotly=False)


def baseline_frame(result) -> pd.DataFrame:
    rows = [
        {
            "name": "strategy",
            "sharpe": result.metrics.get("sharpe"),
            "total_return": result.metrics.get("total_return"),
            "max_drawdown": result.metrics.get("max_drawdown"),
        }
    ]
    comparison = getattr(result, "comparison", {}) or {}
    benchmark = comparison.get("benchmark") or {}
    if benchmark:
        rows.append(
            {
                "name": f"benchmark:{benchmark.get('symbol') or ''}",
                "sharpe": benchmark.get("sharpe"),
                "total_return": benchmark.get("total_return"),
                "max_drawdown": benchmark.get("max_drawdown"),
            }
        )
    noise = comparison.get("noise") or {}
    if noise:
        rows.append(
            {
                "name": noise.get("kind") or "noise",
                "sharpe": noise.get("sharpe_median"),
                "total_return": noise.get("total_return_median"),
                "max_drawdown": noise.get("max_drawdown_median"),
            }
        )
    return pd.DataFrame(rows)


def trials_frame(trials: Sequence, selection: Mapping | None) -> pd.DataFrame:
    if not trials:
        return pd.DataFrame()
    holm = _by_label(selection, "holm")
    bh = _by_label(selection, "bh")
    rows = []
    for trial in trials:
        label = trial.label
        left = holm.get(label, {})
        right = bh.get(label, {})
        rows.append(
            {
                "label": label,
                "fold": trial.fold_id + 1,
                "params": json.dumps(trial.params, ensure_ascii=False, default=str),
                "sharpe": trial.sharpe,
                "p_value": trial.p_value,
                "holm_rank": left.get("rank"),
                "holm_threshold": left.get("threshold"),
                "holm_adjusted_p": left.get("adjusted_p"),
                "holm_reject": left.get("reject"),
                "bh_adjusted_p": right.get("adjusted_p"),
                "bh_reject": right.get("reject"),
            }
        )
    return pd.DataFrame(rows)


def fold_table(result) -> pd.DataFrame:
    rows = []
    for fold in result.folds:
        rows.append(
            {
                "fold": fold.fold_id + 1,
                "train_start": fold.train_start.date().isoformat(),
                "train_end": fold.train_end.date().isoformat(),
                "test_start": fold.test_start.date().isoformat(),
                "test_end": fold.test_end.date().isoformat(),
                "as_of": fold.as_of.date().isoformat(),
                "symbols": ", ".join(fold.symbols),
                "params": "" if not fold.params else json.dumps(fold.params, ensure_ascii=False, default=str),
                "train_score": fold.train_score,
                "test_sharpe": fold.test_sharpe,
                "test_total_return": fold.test_total_return,
                "note": fold.note,
            }
        )
    return pd.DataFrame(rows)


def comparison_lines(comparison: Mapping) -> dict[str, str]:
    lines = {}
    benchmark = comparison.get("benchmark") or {}
    sharpe = _finite(benchmark.get("sharpe"))
    if sharpe is not None:
        symbol = benchmark.get("symbol") or "基準"
        lines["基準買進持有 Sharpe"] = f"{sharpe:.3f}（{symbol}，不含成本）"
    noise = comparison.get("noise") or {}
    median = _finite(noise.get("sharpe_median"))
    if median is not None:
        kind = "隨機進場 Sharpe" if noise.get("kind") == "random_entry" else "打亂標籤 Sharpe"
        if noise.get("degenerate"):
            lines[kind] = f"{median:.3f}（訊號沒有變化）"
        else:
            lines[kind] = f"{median:.3f}（{int(noise.get('n_perm') or 0)} 次的中位數）"
    return lines


def _write_figure(fig: go.Figure, path: Path) -> None:
    fig.write_html(
        str(path),
        include_plotlyjs="cdn",
        full_html=True,
        config=chart_config(),
    )
    text = path.read_text(encoding="utf-8")
    text = text.replace("<html>", '<html lang="zh-Hant">', 1)
    injection = (
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<style>html,body{background:#f6f4ef;margin:0}"
        "@media (prefers-color-scheme: dark){html,body{background:#141413}}</style>"
    )
    text = text.replace("<head>", "<head>" + injection, 1)
    text = text.replace("</body>", PAINT_JS, 1)
    path.write_text(text, encoding="utf-8")


def _stats_html(metrics: Mapping) -> str:
    total = _finite(metrics.get("total_return"))
    cagr = _finite(metrics.get("cagr"))
    sharpe = _finite(metrics.get("sharpe"))
    drawdown = _finite(metrics.get("max_drawdown"))
    cards = [
        ("總報酬", _pct(total), _tone(total)),
        ("年化報酬", _pct(cagr), _tone(cagr)),
        ("夏普", "—" if sharpe is None else f"{sharpe:.2f}", _tone(sharpe)),
        ("最大回撤", _pct(drawdown), "down" if drawdown is not None and drawdown < 0 else "flat"),
    ]
    body = []
    for name, value, tone in cards:
        body.append(
            f'<div class="stat {tone}"><span>{html.escape(name)}</span><b>{html.escape(value)}</b></div>'
        )
    return '<section class="stats">' + "".join(body) + "</section>"


def _metrics_table(display: Mapping) -> str:
    rows = []
    for key, value in display.items():
        rows.append(f"<tr><td>{html.escape(str(key))}</td><td>{html.escape(str(value))}</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def _equity_caption(result) -> str:
    parts = ["扣掉手續費和滑價之後的帳戶價值。"]
    comparison = getattr(result, "comparison", {}) or {}
    if comparison.get("benchmark"):
        parts.append("虛線是同一段時間抱著基準不動，不含那些費用。")
    noise = comparison.get("noise") or {}
    if not noise.get("degenerate") and noise.get("sharpe_median") is not None:
        parts.append("點線是把進出打亂之後的對照。")
    trades = getattr(result, "trades", None)
    if trades is not None and not getattr(trades, "empty", True) and not result.config.walk_forward:
        parts.append("三角是成交，向上買進，向下賣出。")
    return "".join(parts)


def _pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2%}"


def _tone(value: float | None) -> str:
    if value is None or value == 0:
        return "flat"
    return "up" if value > 0 else "down"


def _add_trades(fig: go.Figure, equity: pd.Series, trades: pd.DataFrame) -> None:
    dated = trades.copy()
    dated["date"] = pd.to_datetime(dated["date"])
    for action, name, color, symbol in (
        ("BUY", "買入", POSITIVE, "triangle-up"),
        ("SELL", "賣出", NEGATIVE, "triangle-down"),
    ):
        side = dated[dated["action"] == action]
        if side.empty:
            continue
        marks = equity.reindex(pd.DatetimeIndex(side["date"])).dropna()
        if marks.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=marks.index,
                y=marks,
                mode="markers",
                name=name,
                marker=dict(color=color, size=9, symbol=symbol, line=dict(width=0)),
            )
        )


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _window_sharpe(sample: pd.Series, risk_free_rate: float) -> float:
    std = float(sample.std())
    if not math.isfinite(std) or std <= 0:
        return 0.0
    return (float(sample.mean()) * 252 - float(risk_free_rate)) / (std * math.sqrt(252))


def _by_label(selection: Mapping | None, key: str) -> dict:
    if not selection:
        return {}
    block = selection.get(key) or {}
    return {row["label"]: row for row in block.get("rows") or []}


def _jsonable(value):
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (ValueError, AttributeError):
            pass
    return value
