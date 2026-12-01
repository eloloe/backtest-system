
import warnings
from datetime import datetime

import pandas as pd
import streamlit as st

from baselines import infer_benchmark
from report import (
    annual_returns_figure,
    monthly_returns_figure,
    returns_histogram,
    rolling_volatility_figure,
    signal_figure,
)
from strategies import blurb, canonical_strategy, manages_book
from runner import ResearchError, RunConfig, run_research
from walk_forward import WalkForwardError, drawdown_figure

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="回測",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
<style>
.stApp { background-color: #f6f4ef; font-variant-numeric: tabular-nums; }
section[data-testid="stSidebar"] { background-color: #efece6; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { font-weight: 560; letter-spacing: 0; }

.masthead {
    padding: 4px 0 20px;
    margin-bottom: 28px;
    border-bottom: 1px solid rgba(28, 25, 23, 0.16);
}
.masthead .kicker {
    margin: 0 0 6px;
    color: #5c5852;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.masthead h1 {
    margin: 0;
    font-size: 2rem;
    font-weight: 560;
    letter-spacing: -0.02em;
    color: #1c1917;
}
.masthead p { margin: 8px 0 0; color: #5c5852; }

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px 20px;
    margin: 4px 0 24px;
}
.kpi-card { border-top: 1px solid rgba(28, 25, 23, 0.16); padding: 10px 0 2px; }
.kpi-label { font-size: 0.78rem; color: #5c5852; }
.kpi-value { font-size: 1.45rem; font-weight: 560; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: 0.75rem; color: #5c5852; margin-top: 2px; }
.pos { color: #1d6b45; }
.neg { color: #8d3b3b; }
.neu { color: #1c1917; }
hr { border-color: rgba(28, 25, 23, 0.16); }
div[data-testid="stAlertContainer"] {
    background-color: #efece6 !important;
    color: #1c1917 !important;
    border-radius: 0 !important;
    border-left: 3px solid #1f5f73 !important;
}
div[data-testid="stAlertContentInfo"],
div[data-testid="stAlertContentInfo"] p {
    color: #1c1917 !important;
}
.stAppDeployButton { display: none; }
@media (max-width: 720px) {
    .kpi-grid { grid-template-columns: 1fr 1fr; }
    .masthead h1 { font-size: 1.6rem; }
}
</style>
""",
    unsafe_allow_html=True,
)

STRATEGY_LIST = [
    "買進持有 (Buy & Hold)",
    "均線交叉 (MA Cross)",
    "EMA 交叉",
    "唐奇安突破",
    "海龜",
    "肯特納突破",
    "布林突破",
    "時間序列動能",
    "超級趨勢",
    "ADX 過濾",
    "RSI 策略",
    "布林通道 (Bollinger Bands)",
    "MACD 策略",
    "趨勢停損 (Trend + Stop)",
    "橫截面動能",
    "ETF 輪動",
    "雙重動能",
    "風險平價",
    "核心衛星 (Core-Satellite)",
]


def _draw_signal_chart(data, plot_trades) -> None:
    st.plotly_chart(signal_figure(data, plot_trades), use_container_width=True)


def sign_class(v: float, positive_good: bool = True) -> str:
    if v > 0:
        return "pos" if positive_good else "neg"
    if v < 0:
        return "neg" if positive_good else "pos"
    return "neu"


def kpi_card(label: str, value: str, sub: str = "", css_class: str = "neu") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value {css_class}">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def _finite_text(value, pattern: str) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if number != number or number in (float("inf"), float("-inf")):
        return ""
    return pattern.format(number)


def _fmt_params(params) -> str:
    if params is None:
        return "沒有選到"
    if not params:
        return "不搜尋"
    return ", ".join(f"{key}={params[key]}" for key in sorted(params))


def _benchmark_symbol(text, tickers) -> str:
    cleaned = str(text or "").strip()
    if cleaned:
        return cleaned.upper()
    return infer_benchmark(tickers)


def _render_rigor(research, *, expanded: bool) -> None:
    """Benchmark, noise, and — once a grid was searched — DSR and Holm."""
    comparison = getattr(research, "comparison", None) or {}
    benchmark = comparison.get("benchmark") or {}
    noise = comparison.get("noise") or {}
    selection = getattr(research, "selection", None) or {}
    st.markdown("#### 對照")
    left, middle, right = st.columns(3)
    left.metric("策略 Sharpe", f"{float(research.metrics.get('sharpe') or 0):.2f}")
    bench_sharpe = benchmark.get("sharpe")
    middle.metric(
        f"基準 {benchmark.get('symbol') or '—'}",
        "—" if bench_sharpe is None else f"{float(bench_sharpe):.2f}",
    )
    noise_sharpe = noise.get("sharpe_median")
    noise_label = "隨機進場" if noise.get("kind") == "random_entry" else "打亂標籤"
    right.metric(noise_label, "—" if noise_sharpe is None else f"{float(noise_sharpe):.2f}")
    if selection.get("multiple_testing"):
        try:
            dsr_text = f"{float(selection.get('dsr')):.3f}"
        except (TypeError, ValueError):
            dsr_text = "算不出"
        holm = selection.get("holm") or {}
        st.caption(
            f"Deflated Sharpe {dsr_text}，N={selection.get('n_label')}。"
            f"Holm 存活 {holm.get('n_rejected', 0)} / {holm.get('n', 0)}。"
        )
        rows = holm.get("rows") or []
        if rows:
            table = pd.DataFrame(rows)[
                ["label", "statistic", "p_value", "threshold", "adjusted_p", "reject"]
            ].rename(
                columns={
                    "label": "變體",
                    "statistic": "訓練 Sharpe",
                    "p_value": "p",
                    "threshold": "Holm 門檻",
                    "adjusted_p": "調整後 p",
                    "reject": "存活",
                }
            )
            st.dataframe(table, use_container_width=True, hide_index=True)
    elif expanded:
        st.caption("這次沒有在參數之間做選擇，N=1，不計算 Deflated Sharpe。")


def _kpi_html(metrics_raw: dict) -> str:
    tr = metrics_raw["total_return"]
    sh = metrics_raw["sharpe"]
    md = metrics_raw["max_drawdown"]
    cg = metrics_raw["cagr"]
    wr = metrics_raw["win_rate"]
    vl = metrics_raw["annual_vol"]
    return (
        '<div class="kpi-grid">'
        + kpi_card("總報酬率", f"{tr:.2%}", f"CAGR {cg:.2%}", sign_class(tr))
        + kpi_card("夏普比率", f"{sh:.2f}", "報酬相對波動", sign_class(sh))
        + kpi_card("最大回撤", f"{md:.2%}", f"Calmar {metrics_raw['calmar']:.2f}", sign_class(md, False))
        + kpi_card("年化報酬", f"{cg:.2%}", "", sign_class(cg))
        + kpi_card("勝率", f"{wr:.1%}", f"獲利/虧損 {metrics_raw['win_loss_ratio']:.2f}x", sign_class(wr - 0.5))
        + kpi_card("年化波動", f"{vl:.2%}", f"VaR95% {metrics_raw['var_95']:.2%}", "neg" if vl > 0.25 else "neu")
        + "</div>"
    )


def render_walk_forward(
    *,
    universe,
    benchmark,
    start_date,
    end_date,
    initial_capital,
    commission,
    slippage,
    risk_free_rate,
    strategy_name,
    train_months,
    test_months,
    gap_days,
    holdout_months,
    open_holdout,
    provider,
):
    """Rolling train / embargo / test. The single full-sample path is not drawn."""
    config = RunConfig(
        strategy=strategy_name,
        tickers=list(universe),
        start=str(pd.Timestamp(start_date).date()),
        end=str(pd.Timestamp(end_date).date()),
        benchmark=_benchmark_symbol(benchmark, universe),
        initial_capital=float(initial_capital),
        commission=float(commission),
        slippage=float(slippage),
        risk_free_rate=float(risk_free_rate),
        walk_forward=True,
        train_months=int(train_months),
        test_months=int(test_months),
        gap_days=int(gap_days),
        holdout_months=int(holdout_months),
        open_holdout=bool(open_holdout),
        provider=provider,
        params=dict(strategy_params),
        cross_section=dict(cross_section_params),
        core_satellite=dict(core_satellite_params),
    )
    try:
        with st.spinner("下載報價，準備 walk-forward…"):
            research = run_research(config)
    except WalkForwardError as exc:
        st.error(f"Walk-forward 排不下去：{exc}")
        st.stop()
    except ResearchError as exc:
        st.error(str(exc))
        st.stop()
    for note in research.notes:
        st.caption(note)
    result = research.walk_forward

    st.markdown(f"### Walk-forward　｜　{strategy_name}")
    research_end = result.holdout_start or pd.Timestamp(end_date)
    if canonical_strategy(strategy_name) == "cross_section":
        selection_note = "橫截面在測試窗的再平衡日自己排名。"
    else:
        selection_note = "每一折用訓練窗選參數，測試窗才看結果。"
    st.caption(
        f"研究區間 {pd.Timestamp(start_date):%Y-%m-%d} 到 {research_end:%Y-%m-%d}（不含結束）。"
        f"每一折是訓練 {int(train_months)} 個月、禁運 {int(gap_days)} 個日曆日、測試 {int(test_months)} 個月。"
        "選參只用該折訓練窗的價格；測試窗彼此不重疊。迄日都不含當天。"
        + selection_note
    )
    st.markdown(_kpi_html(result.metrics), unsafe_allow_html=True)
    _render_rigor(research, expanded=True)
    st.plotly_chart(research.equity_figure, use_container_width=True)
    st.plotly_chart(research.drawdown_figure, use_container_width=True)
    st.plotly_chart(research.rolling_sharpe_figure, use_container_width=True)
    st.caption("淨值只接各折的測試窗。訓練、禁運，以及沒打開的 holdout，都不在這兩張圖上。每一折從現金重新開始。基準與噪音對照畫在同一張淨值上。")

    rows = []
    for fold in result.folds:
        rows.append(
            {
                "折": fold.fold_id + 1,
                "訓練起": fold.train_start.date().isoformat(),
                "訓練迄": fold.train_end.date().isoformat(),
                "測試起": fold.test_start.date().isoformat(),
                "測試迄": fold.test_end.date().isoformat(),
                "選股日": fold.as_of.date().isoformat(),
                "標的": ", ".join(fold.symbols) if fold.symbols else "無",
                "參數": _fmt_params(fold.params),
                "訓練分數": _finite_text(fold.train_score, "{:.3f}"),
                "測試 Sharpe": _finite_text(fold.test_sharpe, "{:.3f}"),
                "測試總報酬": _finite_text(fold.test_total_return, "{:.2%}"),
                "備註": fold.note,
            }
        )
    fold_table = pd.DataFrame(rows)
    st.markdown("#### 各折")
    st.dataframe(fold_table, use_container_width=True, hide_index=True)
    st.download_button(
        "下載各折",
        fold_table.to_csv(index=False).encode("utf-8-sig"),
        "walk_forward_folds.csv",
        "text/csv",
    )

    with st.expander("樣本外指標", expanded=False):
        st.dataframe(
            pd.DataFrame(list(result.metrics_display.items()), columns=["指標", "數值"]),
            use_container_width=True,
            hide_index=True,
        )

    if result.holdout_start is not None and result.holdout is None:
        st.info(
            f"末端 {result.holdout_start:%Y-%m-%d} 到 {result.holdout_end:%Y-%m-%d}（不含）"
            "留作鎖定 holdout，這次沒有打開。打開只會另表報告，不會把它併進上面的樣本外曲線，"
            "也不會再用它選參。不要拿那段結果回頭改格點或視窗。"
        )
    if result.holdout is not None:
        st.markdown("#### 鎖定 holdout")
        st.warning(
            "這一段沒有參與選參，用的是最後一折已經定下的參數。"
            "把它拿去改策略，這段就不再是留白。"
        )
        st.caption(
            f"{result.holdout.start:%Y-%m-%d} 到 {result.holdout.end:%Y-%m-%d}（不含）。"
            f"選股日改為 holdout 起點。參數：{_fmt_params(result.holdout.params)}。"
            f"標的：{', '.join(result.holdout.symbols) if result.holdout.symbols else '無'}。"
        )
        st.markdown(_kpi_html(result.holdout.metrics), unsafe_allow_html=True)
        holdout_selection = getattr(result.holdout, "selection", None) or {}
        if holdout_selection.get("multiple_testing"):
            st.caption(holdout_selection.get("note") or "")
            holdout_bits = holdout_selection.get("display") or {}
            if holdout_bits:
                st.dataframe(
                    pd.DataFrame(list(holdout_bits.items()), columns=["指標", "數值"]),
                    use_container_width=True,
                    hide_index=True,
                )
        elif holdout_selection:
            st.caption("Holdout 沿用的試驗次數是 1，不計算 Deflated Sharpe。")
        st.plotly_chart(result.holdout.equity_figure, use_container_width=True)
        st.plotly_chart(result.holdout.drawdown_figure, use_container_width=True)


# ──────────────────────────────────────────────
# 側邊欄
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 回測設定")
    st.markdown("---")

    st.markdown("### 價格來源")
    source_choice = st.selectbox(
        "來源",
        ["自動", "yahoo", "finmind", "shioaji", "binance", "okx", "tiingo", "polygon"],
        help="自動：美股用 Yahoo，台股有永豐金鑰用 Shioaji，否則 FinMind，加密貨幣用 Binance。",
    )
    provider_choice = None if source_choice == "自動" else source_choice

    st.markdown("### 標的")
    universe_str = st.text_area(
        "代碼，逗號分開",
        value="AAPL, MSFT, GOOGL, AMZN, META, TSLA, NVDA",
        help="例如：AAPL, MSFT, SPY",
    )
    universe_list = [s.strip().upper() for s in universe_str.split(",") if s.strip()]
    benchmark = st.text_input(
        "對照的指數",
        value="SPY",
        help="買進持有這檔，畫在淨值旁邊。留空則台股用 0050.TW，其餘用 SPY。",
    )

    st.markdown("### 回測期間")
    col_a, col_b = st.columns(2)
    with col_a:
        start_date = st.date_input("開始日期", value=datetime(2018, 1, 1))
    with col_b:
        end_date = st.date_input("結束日期", value=datetime.today())

    st.markdown("### 資金設定")
    initial_capital = st.number_input(
        "初始資金 (USD)", value=100_000, min_value=1_000, step=10_000
    )
    commission = (
        st.slider(
            "手續費 (%)",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.01,
            help="只用於美股與其他非台股代碼，買賣都依成交金額收取。台股（.TW / .TWO）改用券商手續費與賣出證交稅。",
        )
        / 100
    )
    slippage = (
        st.slider(
            "滑價 (%)",
            min_value=0.0,
            max_value=0.5,
            value=0.05,
            step=0.01,
            help="下一根開盤價往不利方向偏移，買入與賣出都適用。",
        )
        / 100
    )
    st.caption(
        "訊號在當根收盤決定，成交在下一根開盤，不會用同一根收盤價成交。"
        "台股預設券商手續費 0.1425%（最低 20 元）；賣出證交稅為股票 0.3%，"
        "代碼以 00 開頭的 ETF 為 0.1%。"
    )
    risk_free_rate = (
        st.slider("無風險利率 (%)", min_value=0.0, max_value=10.0, value=4.0, step=0.1) / 100
    )

    st.markdown("### 交易策略")
    strategy_name = st.selectbox("選擇策略", STRATEGY_LIST)
    st.caption(blurb(canonical_strategy(strategy_name)))
    strategy_params = {}
    cross_section_params = {}
    core_satellite_params = {}

    # 策略參數。整段回測用這裡的數字；Walk-forward 改走內建小格點。
    if strategy_name == "均線交叉 (MA Cross)":
        ma_type = st.radio("均線類型", ["SMA", "EMA"], horizontal=True)
        short_window = st.slider("短期均線", 5, 100, 20)
        long_window = st.slider("長期均線", 20, 300, 60)
        strategy_params = {
            "short_window": int(short_window),
            "long_window": int(long_window),
            "ma_type": ma_type,
        }
    elif strategy_name == "RSI 策略":
        rsi_period = st.slider("RSI 週期", 2, 50, 14)
        rsi_oversold = st.slider("超賣門檻", 10, 45, 30)
        rsi_overbought = st.slider("超買門檻", 55, 90, 70)
        strategy_params = {
            "period": int(rsi_period),
            "oversold": int(rsi_oversold),
            "overbought": int(rsi_overbought),
        }
    elif strategy_name == "布林通道 (Bollinger Bands)":
        bb_period = st.slider("週期", 5, 50, 20)
        bb_std = st.slider("標準差倍數", 1.0, 3.5, 2.0, step=0.1)
        strategy_params = {"period": int(bb_period), "std_dev": float(bb_std)}
    elif strategy_name == "MACD 策略":
        macd_fast = st.slider("快線週期", 5, 30, 12)
        macd_slow = st.slider("慢線週期", 15, 60, 26)
        macd_signal_p = st.slider("信號線週期", 3, 20, 9)
        strategy_params = {
            "fast": int(macd_fast),
            "slow": int(macd_slow),
            "signal_period": int(macd_signal_p),
        }
    elif strategy_name == "趨勢停損 (Trend + Stop)":
        trend_window = st.slider("趨勢均線", 20, 250, 100)
        stop_mode_label = st.radio("停損", ["ATR", "百分比", "較緊者"], horizontal=True)
        stop_mode = {"ATR": "atr", "百分比": "percent", "較緊者": "tighter"}[stop_mode_label]
        atr_mult = st.slider("ATR 倍數", 1.0, 5.0, 3.0, step=0.5)
        stop_pct = st.slider("百分比停損", 0.03, 0.25, 0.08, step=0.01)
        strategy_params = {
            "trend_window": int(trend_window),
            "ma_type": "SMA",
            "stop_mode": stop_mode,
            "atr_period": 14,
            "atr_mult": float(atr_mult),
            "stop_pct": float(stop_pct),
        }
        st.caption("收盤跌破停損或跌回均線下才出場。判斷在收盤，成交在下一根開盤，不是盤中觸價。")
    elif strategy_name == "橫截面動能":
        xs_top_n = st.slider("持有前 N 名", 1, max(len(universe_list), 1), min(3, len(universe_list)))
        xs_weight = st.radio("權重", ["等權", "波動倒數"], horizontal=True)
        xs_months = st.slider("每隔幾個月的月末再平衡", 1, 6, 1)
        cross_section_params = {
            "top_n": int(xs_top_n),
            "weighting": "equal" if xs_weight == "等權" else "risk",
            "rebalance_months": int(xs_months),
            "momentum_lookback": 252,
            "momentum_skip": 21,
            "vol_lookback": 63,
        }
        st.caption("用再平衡日以前的漲幅排名。漲幅算不出來的這期不排。波動倒數不是優化器。")
    elif strategy_name == "核心衛星 (Core-Satellite)":
        core_weight = st.slider("核心權重", 0.50, 0.90, 0.70, step=0.05)
        core_choice = st.selectbox("核心", ["買進持有", "慢速趨勢停損"])
        satellite_choice = st.selectbox(
            "衛星",
            ["趨勢停損", "均線交叉", "RSI", "布林通道", "MACD", "橫截面動能"],
        )
        core_symbol = st.text_input("核心代碼（空白＝跟衛星同一池）", value="SPY")
        core_key = "buy_and_hold" if core_choice == "買進持有" else "trend_stop"
        satellite_key = {
            "趨勢停損": "trend_stop",
            "均線交叉": "ma_cross",
            "RSI": "rsi",
            "布林通道": "bollinger",
            "MACD": "macd",
            "橫截面動能": "cross_section",
        }[satellite_choice]
        if satellite_key == "trend_stop":
            satellite_params = {"trend_window": 80, "stop_mode": "percent", "stop_pct": 0.08}
        elif satellite_key == "cross_section":
            satellite_params = {
                "top_n": min(3, len(universe_list)),
                "weighting": "equal",
                "rebalance_months": 1,
                "momentum_lookback": 252,
                "momentum_skip": 21,
            }
        elif satellite_key == "ma_cross":
            satellite_params = {"short_window": 20, "long_window": 60, "ma_type": "SMA"}
        elif satellite_key == "rsi":
            satellite_params = {"period": 14, "oversold": 30, "overbought": 70}
        elif satellite_key == "bollinger":
            satellite_params = {"period": 20, "std_dev": 2.0}
        else:
            satellite_params = {"fast": 12, "slow": 26, "signal_period": 9}
        core_satellite_params = {
            "core_weight": float(core_weight),
            "satellite_weight": float(round(1.0 - core_weight, 10)),
            "core": core_key,
            "satellite": satellite_key,
            "core_symbol": core_symbol.strip().upper() or None,
            "core_params": (
                {}
                if core_key == "buy_and_hold"
                else {"trend_window": 150, "stop_mode": "percent", "stop_pct": 0.12}
            ),
            "satellite_params": satellite_params,
        }
        st.caption("70/30 這類比例只在一開始切資金。之後兩袖各自漲跌，不拉回，也沒有優化器。")

    st.markdown("### 分段檢驗")
    use_walk_forward = st.checkbox(
        "先用一段選參數，再用下一段看結果",
        value=False,
        help="關掉時跑整段。打開後只報告後面沒拿來選參數的結果。",
    )
    if use_walk_forward:
        train_months = int(
            st.number_input("訓練窗（月）", min_value=1, max_value=120, value=24, step=1)
        )
        test_months = int(
            st.number_input("測試窗（月）", min_value=1, max_value=36, value=6, step=1)
        )
        gap_days = int(
            st.number_input(
                "禁運間隔（日曆日）",
                min_value=1,
                max_value=120,
                value=21,
                step=1,
                help="訓練結束到測試開始，中間這幾天不拿來選參，也不計入該折的測試損益。",
            )
        )
        holdout_months = int(
            st.number_input(
                "末端鎖定 holdout（月，0 表示不留）",
                min_value=0,
                max_value=60,
                value=12,
                step=1,
                help="從結束日往前留一段。這段不進任何折，預設也不會被計算。",
            )
        )
        open_holdout = bool(
            st.checkbox(
                "打開鎖定的 holdout",
                value=False,
                disabled=holdout_months == 0,
                help="只另表報告最後一折已選定的參數。不要用這段結果回頭改格點或視窗。",
            )
        )
        if holdout_months == 0:
            open_holdout = False
        st.caption(
            "有參數的策略在內建小格點上選，買進持有不搜尋。上面的單一參數只用於一般回測。"
            "同一折的訓練、禁運、測試不重疊；測試窗首尾相接。"
            "格點多於一組時，樣本外淨值會附上 Deflated Sharpe，訓練窗的 p 值做 Holm。"
        )
    else:
        train_months = 24
        test_months = 6
        gap_days = 21
        holdout_months = 0
        open_holdout = False

    st.markdown("---")
    run_btn = st.button("開始回測", use_container_width=True, type="primary")

# ──────────────────────────────────────────────
# 主畫面 Hero
# ──────────────────────────────────────────────
st.markdown(
    """
<div class="masthead">
  <p class="kicker">研究</p>
  <h1>回測</h1>
  <p>左邊選標的和策略，按開始。結果會畫出淨值與回撤。</p>
</div>
""",
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────
# 未執行時顯示說明
# ──────────────────────────────────────────────
if not run_btn:
    st.info("在左邊選好標的和策略，再按「開始回測」。")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            "**美股**\n"
            "- `SPY` S&P 500\n"
            "- `QQQ` Nasdaq\n"
            "- `AAPL` `MSFT` `GOOGL`\n"
            "- `GLD` `TLT` `VTI`"
        )
    with c2:
        st.markdown(
            "**指數**\n"
            "- `^GSPC` S&P 500\n"
            "- `^IXIC` Nasdaq\n"
            "- `^DJI` 道瓊\n"
            "- `^N225` 日經"
        )
    with c3:
        st.markdown(
            "**台股**\n"
            "- `0050.TW` 台灣 50\n"
            "- `0056.TW` 高股息\n"
            "- `2330.TW` 台積電\n"
            "- `2317.TW` 鴻海"
        )
    with c4:
        st.markdown(
            "**加密貨幣**\n"
            "- `BTC-USD` 比特幣\n"
            "- `ETH-USD` 以太幣\n"
            "- `SOL-USD` Solana\n"
            "- `BNB-USD` BNB"
        )
    st.stop()

if use_walk_forward:
    render_walk_forward(
        universe=universe_list,
        benchmark=benchmark,
        start_date=start_date,
        end_date=end_date,
        initial_capital=initial_capital,
        commission=commission,
        slippage=slippage,
        risk_free_rate=risk_free_rate,
        strategy_name=strategy_name,
        train_months=train_months,
        test_months=test_months,
        gap_days=gap_days,
        holdout_months=holdout_months,
        open_holdout=open_holdout,
        provider=provider_choice,
    )
    st.stop()

# ──────────────────────────────────────────────
# 執行與回測邏輯
# ──────────────────────────────────────────────
filtered_symbols = universe_list
if not filtered_symbols:
    st.error("請至少填一個代碼。")
    st.stop()

run_config = RunConfig(
    strategy=strategy_name,
    tickers=list(filtered_symbols),
    start=str(pd.Timestamp(start_date).date()),
    end=str(pd.Timestamp(end_date).date()),
    benchmark=_benchmark_symbol(benchmark, filtered_symbols),
    initial_capital=float(initial_capital),
    commission=float(commission),
    slippage=float(slippage),
    risk_free_rate=float(risk_free_rate),
    provider=provider_choice,
    walk_forward=False,
    params=dict(strategy_params),
    cross_section=dict(cross_section_params),
    core_satellite=dict(core_satellite_params),
)
try:
    with st.spinner("下載歷史報價並執行策略回測…"):
        research = run_research(run_config)
except ResearchError as exc:
    st.error(str(exc))
    st.stop()
except WalkForwardError as exc:
    st.error(str(exc))
    st.stop()

for note in research.notes:
    st.caption(note)

equity_curve = research.equity
returns = research.returns
trades = research.trades
metrics_disp = research.metrics_display
metrics_raw = research.metrics
monthly_ret = research.monthly_returns
annual_ret = research.annual_returns
data = research.chart_prices if research.chart_prices is not None else pd.DataFrame()

if research.holdings is not None and not research.holdings.empty:
    st.markdown("#### 再平衡當日可知的排名")
    st.caption(
        "as_of 是決定權重的收盤日。排名只用該日或之前的收盤。成交在下一根開盤。"
    )
    st.dataframe(research.holdings, use_container_width=True, hide_index=True)

# ──────────────────────────────────────────────
# 標題列
# ──────────────────────────────────────────────
h1, h2 = st.columns([4, 1])
with h1:
    strategy_key = canonical_strategy(strategy_name)
    if manages_book(strategy_key):
        book_title = strategy_name
    else:
        book_title = f"等權重投資組合 ({len(filtered_symbols)} 檔)　｜　{strategy_name}"
    st.markdown(f"### {book_title}")
with h2:
    csv_bytes = (
        pd.DataFrame(list(metrics_disp.items()), columns=["指標", "數值"])
        .to_csv(index=False)
        .encode("utf-8-sig")
    )
    st.download_button("下載報告", csv_bytes, f"portfolio_report.csv", "text/csv")

st.markdown("---")


# ──────────────────────────────────────────────
# KPI 卡片
# ──────────────────────────────────────────────
tr = metrics_raw["total_return"]
sh = metrics_raw["sharpe"]
md = metrics_raw["max_drawdown"]
cg = metrics_raw["cagr"]
wr = metrics_raw["win_rate"]
vl = metrics_raw["annual_vol"]

cards_html = (
    '<div class="kpi-grid">'
    + kpi_card("總報酬率", f"{tr:.2%}", f"CAGR {cg:.2%}", sign_class(tr))
    + kpi_card("夏普比率", f"{sh:.2f}", "報酬相對波動", sign_class(sh))
    + kpi_card("最大回撤", f"{md:.2%}", f"Calmar {metrics_raw['calmar']:.2f}", sign_class(md, False))
    + kpi_card("年化報酬", f"{cg:.2%}", "", sign_class(cg))
    + kpi_card("勝率", f"{wr:.1%}", f"獲利/虧損 {metrics_raw['win_loss_ratio']:.2f}x", sign_class(wr - 0.5))
    + kpi_card("年化波動", f"{vl:.2%}", f"VaR95% {metrics_raw['var_95']:.2%}", "neg" if vl > 0.25 else "neu")
    + "</div>"
)
st.markdown(cards_html, unsafe_allow_html=True)
_render_rigor(research, expanded=bool(research.selection and research.selection.get("multiple_testing")))

# ──────────────────────────────────────────────
# 頁籤
# ──────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["績效總覽", "詳細分析", "風險分析", "交易記錄"]
)

# ══════════════════════════════════════════════
# TAB 1 — 績效總覽
# ══════════════════════════════════════════════
with tab1:
    st.plotly_chart(research.equity_figure, use_container_width=True)
    st.plotly_chart(research.drawdown_figure, use_container_width=True)
    if not annual_ret.empty:
        st.plotly_chart(annual_returns_figure(annual_ret), use_container_width=True)

# ══════════════════════════════════════════════
# TAB 2 — 詳細分析
# ══════════════════════════════════════════════
with tab2:
    left, right = st.columns([1, 2])

    with left:
        st.markdown("#### 完整績效指標")
        df_metrics = pd.DataFrame(
            list(metrics_disp.items()), columns=["指標", "數值"]
        )
        st.dataframe(df_metrics, use_container_width=True, hide_index=True, height=580)

    with right:
        if not monthly_ret.empty:
            st.plotly_chart(monthly_returns_figure(monthly_ret), use_container_width=True)
        st.plotly_chart(
            returns_histogram(
                returns,
                title="日報酬分布",
                marks=((metrics_raw["var_95"] * 100, "一日最差 5%"),),
            ),
            use_container_width=True,
        )

    st.markdown("#### 滾動夏普比率 (252 天)")
    st.plotly_chart(research.rolling_sharpe_figure, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 3 — 風險分析
# ══════════════════════════════════════════════
with tab3:
    r3a, r3b = st.columns(2)

    with r3a:
        st.plotly_chart(
            returns_histogram(
                returns,
                title="一日損失",
                marks=(
                    (metrics_raw["var_95"] * 100, "最差 5%"),
                    (metrics_raw["cvar_95"] * 100, "超過那條的平均"),
                ),
            ),
            use_container_width=True,
        )

    with r3b:
        st.plotly_chart(rolling_volatility_figure(returns), use_container_width=True)

    st.plotly_chart(drawdown_figure(equity_curve, "回撤持續多久"), use_container_width=True)

    # 風險摘要
    st.markdown("#### 風險指標摘要")
    risk_table = pd.DataFrame(
        {
            "指標": ["年化波動率", "VaR (95%)", "CVaR (95%)", "最大回撤", "偏度", "超額峰度"],
            "數值": [
                f"{metrics_raw['annual_vol']:.2%}",
                f"{metrics_raw['var_95']:.2%}",
                f"{metrics_raw['cvar_95']:.2%}",
                f"{metrics_raw['max_drawdown']:.2%}",
                f"{returns.skew():.3f}",
                f"{returns.kurt():.3f}",
            ],
            "說明": [
                "年化標準差，衡量價格波動程度",
                "95% 信心水準下，單日最大可能損失",
                "超過 VaR 的平均損失（尾部風險）",
                "從高點至低點的最大跌幅",
                "報酬分布偏斜（負值表示左偏，下跌尾較重）",
                "峰態（正值表示厚尾，極端事件更多）",
            ],
        }
    )
    st.dataframe(risk_table, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
# TAB 4 — 交易記錄
# ══════════════════════════════════════════════
with tab4:
    if trades.empty:
        st.info("此策略沒有具體的交易記錄（如買進持有策略只有一次買入）。")
    else:
        n_trades = len(trades)
        n_rounds = n_trades // 2
        st.markdown(f"#### 交易記錄　｜　共 **{n_trades}** 筆，**{n_rounds}** 個完整回合")

        # 計算每回合損益
        if n_rounds > 0:
            buy_list = trades[trades["action"] == "BUY"].reset_index(drop=True)
            sell_list = trades[trades["action"] == "SELL"].reset_index(drop=True)
            pairs = min(len(buy_list), len(sell_list))
            if pairs > 0:
                pnl = sell_list["value"].iloc[:pairs].values - buy_list["value"].iloc[:pairs].values
                wins = (pnl > 0).sum()
                losses = (pnl <= 0).sum()
                c4a, c4b, c4c, c4d = st.columns(4)
                c4a.metric("總交易次數", n_rounds)
                c4b.metric("獲利次數", wins)
                c4c.metric("虧損次數", losses)
                c4d.metric("策略勝率", f"{wins/pairs:.1%}")

        # 交易表格
        td = trades.copy()
        td["date"] = pd.to_datetime(td["date"]).dt.strftime("%Y-%m-%d")
        td["price"] = td["price"].map("${:.2f}".format)
        td["shares"] = td["shares"].map("{:.4f}".format)
        td["value"] = td["value"].map("${:,.2f}".format)
        show_fee = "fee" in td.columns
        if show_fee:
            td["fee"] = td["fee"].map("${:,.2f}".format)

        columns = ["date"]
        headers = ["日期"]
        if "symbol" in td.columns:
            columns.append("symbol")
            headers.append("標的")
        columns.extend(["action", "price", "shares", "value"])
        headers.extend(["動作", "成交價", "股數", "金額"])
        if show_fee:
            columns.append("fee")
            headers.append("費用")
        td = td[columns]
        td.columns = headers

        st.dataframe(
            td,
            use_container_width=True,
            hide_index=True,
            height=300,
        )

        # 標記只畫在商品池第一檔的價格上，避免把別檔的成交點到這條線上。
        st.markdown("#### 交易信號圖")
        plot_trades = trades
        if research.chart_symbol and "symbol" in trades.columns:
            plot_trades = trades[trades["symbol"] == research.chart_symbol]
            st.caption(f"價格是 {research.chart_symbol}。其他標的的成交在上面的表格。")
        if data is None or getattr(data, "empty", True) or "Close" not in data.columns:
            st.caption("這一段沒有對得上的價格，所以不畫信號圖。")
        else:
            _draw_signal_chart(data, plot_trades)


# ──────────────────────────────────────────────
# 頁尾
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='color:#5c5852;font-size:0.85rem;'>"
    "資料來源：Yahoo Finance"
    "</p>",
    unsafe_allow_html=True,
)
