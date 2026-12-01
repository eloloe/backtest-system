"""HTML report and the plain-text summary.

Headline returns, drawdown, and fitness use half the book. Full-book
returns and drawdown are drawn smaller, and labeled as a secondary
reference. Gross profit has no cost. The net curve charges the configured
basis points on dollars traded.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

_BG = "#0D1117"
_CARD = "#161B22"
_LINE = "#30363D"
_TEXT = "#E6EDF3"
_MUTED = "#8B949E"
_BLUE = "#58A6FF"
_ORANGE = "#F0883E"
_GREEN = "#3FB950"
_RED = "#F85149"
_PURPLE = "#BC8CFF"
_FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'
_MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'


def make_figures(result) -> dict[str, go.Figure]:
    half = result.settings.half_book
    book = result.settings.booksize
    currency = result.settings.currency
    equity = go.Figure()
    equity.add_trace(
        go.Scatter(
            x=result.pnl_gross.index,
            y=result.pnl_gross.cumsum(),
            name="毛利",
            line=dict(color=_BLUE, width=2),
        )
    )
    equity.add_trace(
        go.Scatter(
            x=result.pnl_net.index,
            y=result.pnl_net.cumsum(),
            name=f"淨利 {_num(result.settings.cost_bps, 0)} bps",
            line=dict(color=_ORANGE, width=2),
        )
    )
    _dress(equity, "累計損益", currency)

    draw = go.Figure()
    draw.add_trace(
        go.Scatter(
            x=result.pnl_gross.index,
            y=_underwater(result.pnl_gross, half),
            name="毛利",
            fill="tozeroy",
            line=dict(color=_RED, width=1.5),
            fillcolor="rgba(248, 81, 73, 0.28)",
        )
    )
    draw.add_trace(
        go.Scatter(
            x=result.pnl_net.index,
            y=_underwater(result.pnl_net, half),
            name="淨利",
            line=dict(color=_ORANGE, width=1.5),
        )
    )
    _dress(draw, "最大回撤", "一半本金")
    draw.update_yaxes(tickformat=".1%")

    turn = go.Figure()
    turn.add_trace(
        go.Scatter(
            x=result.dollars_traded.index,
            y=result.dollars_traded / book,
            name="週轉率",
            line=dict(color=_PURPLE, width=1.4),
        )
    )
    _dress(turn, "週轉率", "週轉率", height=320)
    turn.update_yaxes(tickformat=".0%")
    return {"equity": equity, "drawdown": draw, "turnover": turn}


def render_html(result) -> str:
    figures = make_figures(result)
    charts = "".join(
        [
            _panel("累計損益", _div(figures["equity"], js=True)),
            _panel("最大回撤", _div(figures["drawdown"])),
            _panel("週轉率", _div(figures["turnover"])),
        ]
    )
    metrics = result.metrics
    body = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Alpha report</title>
<style>
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: {_BG}; color: {_TEXT};
  font-family: {_FONT}; line-height: 1.5;
}}
main {{ max-width: 1080px; margin: 0 auto; padding: 36px 22px 72px; }}
.hero {{
  background: linear-gradient(135deg, #1F2937 0%, #111827 100%);
  border: 1px solid {_LINE}; border-radius: 14px; padding: 28px 32px; margin-bottom: 18px;
}}
.kicker {{ margin: 0; color: {_MUTED}; font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; }}
h1 {{
  margin: 10px 0 0; font-family: {_MONO}; font-size: 1.02rem; font-weight: 500;
  line-height: 1.5; word-break: break-word;
}}
.meta {{ margin: 12px 0 0; color: {_MUTED}; font-size: 0.88rem; }}
.kpis {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin: 14px 0; }}
.kpi {{
  background: {_CARD}; border: 1px solid {_LINE}; border-radius: 12px; padding: 16px 12px; text-align: center;
}}
.kpi .label {{ color: {_MUTED}; font-size: 0.75rem; }}
.kpi .value {{ font-family: {_MONO}; font-size: 1.45rem; font-weight: 650; margin-top: 4px; }}
.kpi .sub {{ color: {_MUTED}; font-size: 0.72rem; margin-top: 4px; }}
.pos {{ color: {_GREEN}; }}
.neg {{ color: {_RED}; }}
.neu {{ color: {_BLUE}; }}
.secondary {{
  background: {_CARD}; border: 1px solid {_LINE}; border-radius: 10px;
  padding: 10px 14px; color: {_MUTED}; font-size: 0.86rem; margin: 8px 0;
}}
.secondary strong {{ color: {_TEXT}; font-weight: 600; }}
.section {{
  background: {_CARD}; border: 1px solid {_LINE}; border-radius: 14px;
  padding: 8px 8px 4px; margin: 14px 0;
}}
.section h2 {{ font-size: 1rem; margin: 12px 16px 0; }}
.section p {{ margin: 2px 16px 8px; color: {_MUTED}; font-size: 0.85rem; }}
.checks {{ list-style: none; padding: 6px 8px 12px; margin: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
.check {{
  display: grid; grid-template-columns: 72px 1fr; gap: 8px; align-items: center;
  border: 1px solid {_LINE}; border-radius: 10px; padding: 10px 12px;
}}
.pill {{ font-family: {_MONO}; font-size: 0.75rem; letter-spacing: 0.04em; text-transform: uppercase; }}
.pill.pass {{ color: {_GREEN}; }}
.pill.fail {{ color: {_RED}; }}
.rule {{ font-size: 0.92rem; }}
.detail {{ grid-column: 2; color: {_MUTED}; font-family: {_MONO}; font-size: 0.78rem; }}
table {{ width: calc(100% - 16px); margin: 8px; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th {{ text-align: right; color: {_MUTED}; font-weight: 500; font-size: 0.75rem; padding: 8px; border-bottom: 1px solid {_LINE}; }}
th:first-child, td:first-child {{ text-align: left; }}
td {{ text-align: right; padding: 8px; border-bottom: 1px solid #21262D; font-family: {_MONO}; font-size: 0.86rem; }}
.notes {{ color: {_MUTED}; font-size: 0.85rem; }}
.notes li {{ margin: 4px 0; }}
footer {{ color: {_MUTED}; font-size: 0.8rem; margin-top: 18px; }}
@media (max-width: 900px) {{
  .kpis {{ grid-template-columns: repeat(2, 1fr); }}
  .checks {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>
<main>
  <header class="hero">
    <p class="kicker">回測</p>
    <h1>{html.escape(result.expression)}</h1>
    <p class="meta">{html.escape(_meta(result))}</p>
  </header>
  <section class="kpis">
    {_kpi("夏普值", _num(metrics["sharpe"]), "毛利", "neu")}
    {_kpi("報酬率", _pct(metrics["returns"]), "一半本金", _tone(metrics["returns"]))}
    {_kpi("最大回撤", _pct(metrics["drawdown"]), "一半本金", "neg" if _bad(metrics["drawdown"]) else "neu")}
    {_kpi("適應度", _num(metrics["fitness"]), "一半本金", "neu")}
    {_kpi("週轉率", _pct(metrics["turnover"]), "", "neu")}
    {_kpi("每元損益", _num(metrics["margin"], 4), "", _tone(metrics["margin"]))}
  </section>
  <p class="secondary">
    全本金 報酬率 <strong>{_pct(metrics["returns_full_book"])}</strong>
    最大回撤 <strong>{_pct(metrics["drawdown_full_book"])}</strong>
    淨利 夏普值 <strong>{_num(metrics["net_sharpe"])}</strong>
    報酬率 <strong>{_pct(metrics["net_returns"])}</strong>
    最大回撤 <strong>{_pct(metrics["net_drawdown"])}</strong>
  </p>
  {_checks_block(result)}
  {charts}
  {_yearly_block(result)}
  {_holdout_block(result)}
</main>
</body>
</html>
"""
    return body


def write_report(result, output_dir) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    html_path = directory / "report.html"
    html_path.write_text(render_html(result), encoding="utf-8")
    pnl = pd.DataFrame(
        {
            "pnl_gross": result.pnl_gross,
            "pnl_net": result.pnl_net,
            "dollars_traded": result.dollars_traded,
            "equity_gross": result.pnl_gross.cumsum(),
            "equity_net": result.pnl_net.cumsum(),
        }
    )
    pnl.index.name = "date"
    pnl_path = directory / "pnl.csv"
    pnl.to_csv(pnl_path)
    yearly_path = directory / "yearly.csv"
    result.yearly.to_csv(yearly_path, index=False)
    payload = {
        "expression": result.expression,
        "settings": _settings_dict(result.settings),
        "instruments": list(result.instruments),
        "metrics": _jsonable(result.metrics),
        "holdout_metrics": _jsonable(result.holdout_metrics),
        "checks": [
            {"code": item.code, "label": item.label, "passed": item.passed, "detail": item.detail}
            for item in result.checks
        ],
        "notes": result.notes,
        "pool": [
            {"name": name, "correlation": corr, "sharpe": other}
            for name, corr, other in result.pool_pairs
        ],
    }
    json_path = directory / "metrics.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "report_html": html_path,
        "pnl_csv": pnl_path,
        "yearly_csv": yearly_path,
        "metrics_json": json_path,
    }


def format_text(result) -> str:
    metrics = result.metrics
    rows = [
        ("夏普值", _num(metrics["sharpe"]), "毛利"),
        ("報酬率", _pct(metrics["returns"]), "一半本金"),
        ("最大回撤", _pct(metrics["drawdown"]), "一半本金"),
        ("適應度", _num(metrics["fitness"]), "一半本金"),
        ("週轉率", _pct(metrics["turnover"]), ""),
        ("每元損益", _num(metrics["margin"], 4), ""),
        ("全本金報酬率", _pct(metrics["returns_full_book"]), ""),
        ("全本金最大回撤", _pct(metrics["drawdown_full_book"]), ""),
        ("淨利夏普值", _num(metrics["net_sharpe"]), ""),
        ("淨利報酬率", _pct(metrics["net_returns"]), "一半本金"),
        ("最大權重", _pct(metrics["max_weight"]), ""),
    ]
    lines = [f"{label:<12}{value:>12}    {note}".rstrip() for label, value, note in rows]
    lines.append("")
    for item in result.checks:
        state = "通過" if item.passed else "未過"
        lines.append(f"{state}  {item.label}  {item.detail}")
    if result.holdout_metrics:
        hold = result.holdout_metrics
        lines.append("")
        lines.append(
            f"{'樣本外':<12}{_num(hold['sharpe']):>12}    "
            f"報酬率 {_pct(hold['returns'])}  最大回撤 {_pct(hold['drawdown'])}"
        )
    return "\n".join(lines)


def _underwater(pnl: pd.Series, half_book: float) -> pd.Series:
    equity = pnl.cumsum().to_numpy(dtype=float)
    if equity.size == 0:
        return pnl
    peak = np.maximum.accumulate(np.concatenate([np.array([0.0]), equity]))[1:]
    return pd.Series((equity - peak) / half_book, index=pnl.index)


def _dress(fig: go.Figure, title: str, y_title: str, height: int = 420) -> None:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=_TEXT)),
        paper_bgcolor=_CARD,
        plot_bgcolor=_CARD,
        font=dict(family=_FONT, color=_TEXT, size=12),
        xaxis=dict(gridcolor="#21262D", zerolinecolor=_LINE, title=""),
        yaxis=dict(gridcolor="#21262D", zerolinecolor=_LINE, title=y_title),
        legend=dict(orientation="h", y=1.12, x=0),
        height=height,
        margin=dict(t=64, b=40, l=64, r=24),
        hovermode="x unified",
    )


def _div(fig: go.Figure, js: bool = False) -> str:
    return fig.to_html(
        full_html=False,
        include_plotlyjs="inline" if js else False,
        config={"displayModeBar": False},
    )


def _panel(title: str, body: str) -> str:
    return f'<section class="section"><h2>{html.escape(title)}</h2>{body}</section>'


def _kpi(label: str, value: str, sub: str, tone: str) -> str:
    return (
        '<div class="kpi">'
        f'<div class="label">{html.escape(label)}</div>'
        f'<div class="value {tone}">{html.escape(value)}</div>'
        f'<div class="sub">{html.escape(sub)}</div>'
        "</div>"
    )


def _checks_block(result) -> str:
    if not result.checks:
        return ""
    items = []
    for item in result.checks:
        state = "pass" if item.passed else "fail"
        word = "通過" if item.passed else "未過"
        items.append(
            '<li class="check">'
            f'<span class="pill {state}">{word}</span>'
            f'<span class="rule">{html.escape(item.label)}</span>'
            f'<span class="detail">{html.escape(item.detail)}</span>'
            "</li>"
        )
    return (
        '<section class="section"><h2>檢查</h2>'
        f'<ul class="checks">{"".join(items)}</ul></section>'
    )


def _yearly_block(result) -> str:
    if result.yearly is None or result.yearly.empty:
        return ""
    header = (
        "<tr><th>年</th><th>損益</th><th>夏普值</th><th>報酬率</th>"
        "<th>最大回撤</th><th>週轉率</th><th>天數</th></tr>"
    )
    rows = []
    currency = result.settings.currency
    for rec in result.yearly.itertuples(index=False):
        rows.append(
            "<tr>"
            f"<td>{int(rec.year)}</td>"
            f"<td>{_money(rec.pnl)} {html.escape(currency)}</td>"
            f"<td>{_num(rec.sharpe)}</td>"
            f"<td>{_pct(rec.returns)}</td>"
            f"<td>{_pct(rec.drawdown)}</td>"
            f"<td>{_pct(rec.turnover)}</td>"
            f"<td>{int(rec.days)}</td>"
            "</tr>"
        )
    return (
        '<section class="section"><h2>年度</h2>'
        f"<table>{header}{''.join(rows)}</table></section>"
    )


def _holdout_block(result) -> str:
    hold = result.holdout_metrics
    if not hold:
        return ""
    return (
        '<section class="section"><h2>樣本外</h2>'
        "<table><tr><th></th><th>夏普值</th><th>報酬率</th><th>最大回撤</th><th>週轉率</th><th>適應度</th></tr>"
        f"<tr><td>樣本外</td><td>{_num(hold['sharpe'])}</td><td>{_pct(hold['returns'])}</td>"
        f"<td>{_pct(hold['drawdown'])}</td><td>{_pct(hold['turnover'])}</td>"
        f"<td>{_num(hold['fitness'])}</td></tr></table></section>"
    )


def _meta(result) -> str:
    settings = result.settings
    trunc = "不限" if settings.truncation is None else f"{settings.truncation:.0%}"
    neutral = {
        "none": "無",
        "market": "市場",
        "sector": "類股",
        "industry": "產業",
        "subindustry": "次產業",
    }.get(settings.neutralization, settings.neutralization)
    region = "台股" if settings.region.lower() == "tw" else "美股"
    rank = "每季" if str(settings.rank_frequency).upper() == "Q" else "每月"
    return (
        f"{region} · {settings.universe} · {len(result.instruments)} 檔 · "
        f"{neutral} · {rank} · 衰減 {int(settings.decay)} · "
        f"權重上限 {trunc} · "
        f"{_money(settings.booksize)} {settings.currency} · "
        f"{settings.start} 至 {settings.end}"
    )


def _settings_dict(settings) -> dict:
    return {
        "region": settings.region,
        "universe": settings.universe,
        "neutralization": settings.neutralization,
        "decay": int(settings.decay),
        "rank_frequency": settings.rank_frequency,
        "truncation": settings.truncation,
        "rescale_after_truncation": settings.rescale_after_truncation,
        "pasteurize": settings.pasteurize,
        "nan_handling": settings.nan_handling,
        "booksize": settings.booksize,
        "half_book": settings.half_book,
        "cost_bps": settings.cost_bps,
        "delay": settings.delay,
        "start": settings.start,
        "end": settings.end,
        "holdout_start": settings.holdout_start,
        "currency": settings.currency,
    }


def _tone(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "neu"
    if not np.isfinite(number) or number == 0:
        return "neu"
    return "pos" if number > 0 else "neg"


def _bad(value) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(number) and number > 0)


def _num(value, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _pct(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.2%}"


def _money(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    sign = "-" if number < 0 else ""
    return sign + f"{abs(number):,.0f}"


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value
