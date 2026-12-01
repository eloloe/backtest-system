"""HTML report for a finished search.

Equity and drawdown charts are written into the file (Plotly inline), so
the page still draws when it is opened outside Colab. The search table,
tradability flags, benchmark, and multiple-testing block sit above them.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

import pandas as pd

from backtest_system.research.metrics import calculate_metrics
from backtest_system.research.walk_forward import drawdown_figure, equity_figure

_SHARPE_BAR = 1.5


def write_html(path: Path, payload: dict) -> Path:
    parts = [
        "<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'>",
        "<title>策略搜尋報告</title>",
        "<style>",
        "body{font-family:Georgia,serif;background:#0d1117;color:#e6edf3;margin:0;}",
        "main{max-width:1080px;margin:0 auto;padding:32px 20px 80px;}",
        "h1,h2{font-weight:500;} table{border-collapse:collapse;width:100%;font-size:14px;}",
        "th,td{border-bottom:1px solid #30363d;padding:6px 8px;text-align:left;vertical-align:top;}",
        "th{color:#8b949e;font-weight:500;} .flag{color:#d29922;} .bad{color:#f85149;} .ok{color:#3fb950;}",
        ".banner{padding:12px 14px;border:1px solid #d29922;border-radius:6px;margin:16px 0;}",
        "code{font-family:ui-monospace,monospace;font-size:13px;}",
        "</style></head><body><main>",
        "<h1>GPU 策略搜尋</h1>",
    ]
    if payload.get("synthetic"):
        reason = html.escape(str(payload.get("data_reason") or ""))
        parts.append(
            "<div class='banner'><strong>SYNTHETIC</strong>　這次用的是固定種子的合成價格，不是交易所資料。"
            f"<div>{reason}</div></div>"
        )
    parts.append(_kv_table(payload.get("summary") or {}))
    parts.append("<h2>能不能交易</h2>")
    parts.append(_frame_table(payload.get("tradability")))
    parts.append("<h2>訓練窗排名（前段）</h2>")
    parts.append("<p>每一列是一組參數、一個商品、一折訓練窗。夏普已扣成本。個股與加密貨幣沒有被拿掉，只是標出來。</p>")
    parts.append(_frame_table(payload.get("train_preview")))
    parts.append("<h2>走樣本外</h2>")
    parts.append(_kv_table(payload.get("oos_summary") or {}))
    parts.append("<h2>多重檢定</h2>")
    parts.append(_kv_table(payload.get("selection_summary") or {}))
    note = payload.get("selection_note")
    if note:
        parts.append(f"<p>{html.escape(str(note))}</p>")
    parts.append("<h2>Holdout</h2>")
    parts.append(_kv_table(payload.get("holdout_summary") or {}))

    include_js = True
    for title, equity in payload.get("curves") or []:
        if equity is None or len(equity) < 2:
            continue
        parts.append(f"<h2>{html.escape(title)}</h2>")
        equity_html = equity_figure(equity, title).to_html(
            full_html=False, include_plotlyjs="inline" if include_js else False
        )
        draw_html = drawdown_figure(equity, title + " 回撤").to_html(
            full_html=False, include_plotlyjs=False
        )
        include_js = False
        parts.append(equity_html)
        parts.append(draw_html)
        parts.append(_kv_table(_curve_metrics(equity, payload.get("benchmark_returns"), payload.get("risk_free_rate", 0.0))))

    parts.append("</main></body></html>")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts), encoding="utf-8")
    return path


def _curve_metrics(equity: pd.Series, benchmark_returns, risk_free_rate: float) -> dict:
    returns = equity.pct_change()
    display, raw = calculate_metrics(equity, returns, risk_free_rate=risk_free_rate)
    lines = {
        "總報酬": display["總報酬率"],
        "CAGR": display["年化報酬率 (CAGR)"],
        "夏普": display["夏普比率"],
        "最大回撤": display["最大回撤"],
    }
    sharpe = raw["sharpe"]
    lines["夏普 >= 1.5"] = "是" if isinstance(sharpe, float) and math.isfinite(sharpe) and sharpe >= _SHARPE_BAR else "否"
    if benchmark_returns is not None:
        aligned = pd.concat(
            [returns.rename("s"), pd.Series(benchmark_returns).rename("b")],
            axis=1,
            sort=False,
        ).dropna()
        if len(aligned) > 5 and aligned["b"].std(ddof=1) > 0:
            bench = (aligned["b"].mean() * 252 - risk_free_rate) / (aligned["b"].std(ddof=1) * math.sqrt(252))
            lines["對齊後的基準夏普"] = f"{bench:.3f}"
            lines["夏普高過這段基準"] = "是" if sharpe > bench else "否"
    return lines


def _kv_table(rows: dict) -> str:
    if not rows:
        return "<p>沒有資料。</p>"
    body = []
    for key, value in rows.items():
        body.append(f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>")
    return "<table>" + "".join(body) + "</table>"


def _frame_table(frame) -> str:
    if frame is None or len(frame) == 0:
        return "<p>沒有列。</p>"
    show = frame.head(30)
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in show.columns)
    body = []
    for _, row in show.iterrows():
        cells = "".join(f"<td>{html.escape(_cell(value))}</td>" for value in row.tolist())
        body.append(f"<tr>{cells}</tr>")
    extra = ""
    if len(frame) > len(show):
        extra = f"<p>表上只放前 {len(show)} 列，共 {len(frame)} 列。</p>"
    return f"<table><tr>{head}</tr>{''.join(body)}</table>{extra}"


def _cell(value) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.4g}"
    return str(value)
