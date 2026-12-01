"""Expression backtest, same engine as ``python -m backtest_system.alpha``."""

from __future__ import annotations

import streamlit as st

from backtest_system.alpha.examples import EXAMPLES
from backtest_system.alpha.panel import PanelError, load_panel
from backtest_system.alpha.pipeline import PipelineError, run_alpha
from backtest_system.alpha.report import make_figures
from backtest_system.alpha.settings import NEUTRALIZATIONS, AlphaSettings, SettingsError
from backtest_system.alpha.universes import UniverseError
from backtest_system.providers.base import DataProviderConfigError

st.set_page_config(page_title="Alpha 回測", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
<style>
.stApp { background-color: #0D1117; color: #E6EDF3; }
section[data-testid="stSidebar"] { background-color: #161B22; }
section[data-testid="stSidebar"] * { color: #E6EDF3; }
.hero {
    background: linear-gradient(135deg, #1F2937 0%, #111827 100%);
    border: 1px solid #30363D; border-radius: 14px; padding: 28px 32px; margin-bottom: 18px;
}
.hero h1 { margin: 0; font-size: 1.6rem; color: #E6EDF3; }
.hero p { margin: 6px 0 0; color: #8B949E; }
.kpi-grid { display: flex; gap: 12px; flex-wrap: wrap; margin: 8px 0 14px; }
.kpi-card {
    flex: 1; min-width: 140px; background: #161B22; border: 1px solid #30363D;
    border-radius: 12px; padding: 16px 12px; text-align: center;
}
.kpi-label { font-size: 0.75rem; color: #8B949E; }
.kpi-value { font-size: 1.45rem; font-weight: 700; }
.kpi-sub { font-size: 0.72rem; color: #8B949E; margin-top: 4px; }
.pos { color: #3FB950; } .neg { color: #F85149; } .neu { color: #58A6FF; }
.note {
    background: #161B22; border: 1px solid #30363D; border-radius: 10px;
    padding: 10px 14px; color: #8B949E; font-size: 0.9rem; margin-bottom: 12px;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def _cached_panel(region, universe, symbols, start, end, provider, rank):
    settings = AlphaSettings(
        region=region,
        universe=universe,
        symbols=symbols,
        start=start,
        end=end,
        provider=provider or None,
        neutralization="none",
        rank_frequency=rank,
    )
    return load_panel(settings)


def _tone(value) -> str:
    if value is None:
        return "neu"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "neu"
    if number != number or number == 0:
        return "neu"
    return "pos" if number > 0 else "neg"


def _pct(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:
        return "n/a"
    return f"{number:.2%}"


def _num(value, digits=2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:
        return "n/a"
    return f"{number:.{digits}f}"


def _card(label, value, sub, tone) -> str:
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value {tone}">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        "</div>"
    )


st.markdown(
    """
<div class="hero">
  <h1>Alpha 回測</h1>
</div>
""",
    unsafe_allow_html=True,
)

_NEUTRAL_LABEL = {
    "none": "無",
    "market": "市場",
    "sector": "類股",
    "industry": "產業",
    "subindustry": "次產業",
}

with st.sidebar:
    st.header("式子")
    preset = st.selectbox(
        "範例",
        ["自己寫"] + [f"#{item.number}" for item in EXAMPLES],
    )
    default_expr = "rank(-ts_delta(close,5))"
    if preset != "自己寫":
        number = int(preset[1:])
        default_expr = next(item.expression for item in EXAMPLES if item.number == number)
    if st.session_state.get("alpha_preset") != preset:
        st.session_state["alpha_preset"] = preset
        st.session_state["alpha_expr"] = default_expr
    expression = st.text_area("式子", key="alpha_expr", height=120)
    region = st.selectbox("市場", ["us", "tw"], format_func=lambda key: "美股" if key == "us" else "台股")
    universe = st.selectbox("股票池", ["top500", "top100", "top50", "top30", "tw200", "tw50"])
    rank = st.selectbox("重排", ["M", "Q"], format_func=lambda key: "每月" if key == "M" else "每季")
    symbols = st.text_input("代碼", value="")
    neutral = st.selectbox("中性化", list(NEUTRALIZATIONS), index=3, format_func=lambda key: _NEUTRAL_LABEL[key])
    decay = st.number_input("衰減天數", min_value=0, max_value=60, value=4)
    trunc = st.number_input("權重上限", min_value=0.01, max_value=1.0, value=0.08, step=0.01)
    cost_bps = st.number_input("成本 bps", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
    start = st.text_input("起始日", value="2022-01-01")
    end = st.text_input("結束日", value="2026-01-01")
    holdout = st.text_input("樣本外", value="")
    nan_handling = st.selectbox("缺值", ["off", "on"])
    run = st.button("回測", type="primary")

if run:
    st.session_state["alpha_request"] = {
        "expression": expression,
        "region": region,
        "universe": universe,
        "symbols": symbols,
        "neutral": neutral,
        "decay": int(decay),
        "trunc": float(trunc),
        "cost_bps": float(cost_bps),
        "start": start,
        "end": end,
        "holdout": holdout,
        "nan_handling": nan_handling,
        "rank": rank,
    }

request = st.session_state.get("alpha_request")
if not request:
    st.markdown(
        '<div class="note">選式子，按回測。</div>',
        unsafe_allow_html=True,
    )
    st.stop()

listed = tuple(part.strip() for part in request["symbols"].split(",") if part.strip()) or None
try:
    settings = AlphaSettings(
        region=request["region"],
        universe=request["universe"],
        symbols=listed,
        neutralization=request["neutral"],
        decay=int(request["decay"]),
        truncation=float(request["trunc"]),
        rank_frequency=request.get("rank", "M"),
        nan_handling=request["nan_handling"],
        cost_bps=float(request["cost_bps"]),
        start=request["start"],
        end=request["end"],
        holdout_start=request["holdout"].strip() or None,
    )
    settings.validate()
    with st.spinner("讀價格"):
        panel = _cached_panel(
            request["region"],
            request["universe"],
            listed,
            request["start"],
            request["end"],
            None,
            request.get("rank", "M"),
        )
    with st.spinner("計算權重和損益"):
        result = run_alpha(request["expression"], settings, panel=panel)
except (SettingsError, UniverseError, PanelError, PipelineError, DataProviderConfigError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

metrics = result.metrics
cards = "".join(
    [
        _card("夏普值", _num(metrics["sharpe"]), "毛利", "neu"),
        _card("報酬率", _pct(metrics["returns"]), "一半本金", _tone(metrics["returns"])),
        _card("最大回撤", _pct(metrics["drawdown"]), "一半本金", "neg"),
        _card("適應度", _num(metrics["fitness"]), "一半本金", "neu"),
        _card("週轉率", _pct(metrics["turnover"]), "", "neu"),
        _card("每元損益", _num(metrics["margin"], 4), "", _tone(metrics["margin"])),
    ]
)
st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="note">'
    f'全本金 報酬率 <b>{_pct(metrics["returns_full_book"])}</b>'
    f'　最大回撤 <b>{_pct(metrics["drawdown_full_book"])}</b>'
    f'　淨利 夏普值 {_num(metrics["net_sharpe"])}'
    f'　報酬率 {_pct(metrics["net_returns"])}'
    "</div>",
    unsafe_allow_html=True,
)

if result.checks:
    passed = sum(1 for item in result.checks if item.passed)
    st.subheader(f"檢查  {passed} / {len(result.checks)} 通過")
    left, right = st.columns(2)
    for index, item in enumerate(result.checks):
        column = left if index % 2 == 0 else right
        state = "通過" if item.passed else "未過"
        column.markdown(f"**{state}**  {item.label}  \n{item.detail}")

figures = make_figures(result)
st.plotly_chart(figures["equity"], use_container_width=True)
st.plotly_chart(figures["drawdown"], use_container_width=True)
st.plotly_chart(figures["turnover"], use_container_width=True)

if not result.yearly.empty:
    st.subheader("年度")
    show = result.yearly.rename(
        columns={
            "year": "年",
            "pnl": "損益",
            "sharpe": "夏普值",
            "returns": "報酬率",
            "drawdown": "最大回撤",
            "turnover": "週轉率",
            "days": "天數",
        }
    )
    st.dataframe(show, use_container_width=True, hide_index=True)

if result.holdout_metrics:
    st.subheader("樣本外")
    hold = result.holdout_metrics
    st.write(
        f"夏普值 {_num(hold['sharpe'])}　報酬率 {_pct(hold['returns'])}　最大回撤 {_pct(hold['drawdown'])}"
    )
