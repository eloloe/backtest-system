"""Command line for the same backtest the Streamlit app runs.

    backtest run trend_stop --report
    python cli.py --config examples/trend_stop.yaml
    python -m cli --config examples/cross_section.yaml --start 2016-01-01

Keys stay in the environment (``TIINGO_API_KEY`` and the rest). The yaml
names a provider; it does not carry the key.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import date, timedelta

from backtest_system.engine.crosscheck import OptionalEngineError
from backtest_system.research.baselines import infer_benchmark
from backtest_system.research.report import source_label, strategy_label
from backtest_system.research.runner import (
    ConfigError,
    ResearchError,
    RunConfig,
    attach_crosscheck,
    format_metrics,
    load_run_config,
    run_research,
    write_report,
)
from backtest_system.research.walk_forward import WalkForwardError
from backtest_system.strategies import canonical_strategy, default_universe

_USAGE = """\
用法
  backtest run trend_stop --report
  backtest --config examples/trend_stop.yaml

第一行會用 SPY、近五年、預設費用跑一次，並寫出 report.html。
用瀏覽器打開終端機印出的那個檔。
"""



def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(_USAGE, file=sys.stderr)
        return 2
    if args[0] in {"-h", "--help"}:
        print(_USAGE, end="")
        return 0
    if args[0] == "run":
        return _run_simple(args[1:])
    return _run_config(args)


def quick_config(
    strategy: str,
    *,
    tickers: str | list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    initial_capital: float | None = None,
    benchmark: str | None = None,
    output_dir: str | None = None,
    provider: str | None = None,
    benchmark_given: bool = False,
) -> RunConfig:
    """Defaults for ``backtest run``. ``benchmark_given`` distinguishes omit from blank."""
    try:
        key = canonical_strategy(strategy)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    names = _names(tickers, key)
    end_text = end or date.today().isoformat()
    start_text = start or (date.fromisoformat(end_text) - timedelta(days=365 * 5)).isoformat()
    _date_text(start_text, "start")
    _date_text(end_text, "end")
    if date.fromisoformat(end_text) <= date.fromisoformat(start_text):
        raise ConfigError("end must be after start")
    if benchmark_given:
        bench = None if benchmark is None or str(benchmark).strip() == "" else str(benchmark).strip().upper()
    else:
        bench = infer_benchmark(names)
    core = {}
    if key == "core_satellite":
        core = {
            "core_weight": 0.70,
            "satellite_weight": 0.30,
            "core": "buy_and_hold",
            "satellite": "trend_stop",
            "core_symbol": "SPY",
            "satellite_params": {
                "trend_window": 80,
                "stop_mode": "percent",
                "stop_pct": 0.08,
            },
        }
    return RunConfig(
        strategy=key,
        tickers=names,
        start=start_text,
        end=end_text,
        benchmark=bench,
        initial_capital=100_000.0 if initial_capital is None else float(initial_capital),
        provider=None if not provider else str(provider).strip().lower(),
        output_dir=output_dir or f"output/{key}",
        core_satellite=core,
    )


def _run_simple(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="backtest run",
        description="用預設值跑一次，寫出可以打開的報告。",
    )
    parser.add_argument(
        "strategy",
        help="例如 trend_stop、donchian、turtle、etf_rotation、dual_momentum",
    )
    parser.add_argument("--report", action="store_true", help="寫出 report.html")
    parser.add_argument("--tickers", help="逗號分隔。省略時單檔策略用 SPY")
    parser.add_argument("--start", help="起始日，含當天。省略是結束日往前五年")
    parser.add_argument("--end", help="結束日，不含當天。省略是今天")
    parser.add_argument("--capital", type=float, dest="initial_capital", help="初始資金，預設 100000")
    parser.add_argument("--benchmark", help="基準代碼。空字串表示不要")
    parser.add_argument("--output", dest="output_dir", help="輸出目錄，預設 output/<策略>")
    parser.add_argument(
        "--source",
        "--provider",
        dest="provider",
        help="價格來源。省略時美股用 yahoo，台股有永豐金鑰用 shioaji，否則 finmind，加密貨幣用 binance",
    )
    args = parser.parse_args(argv)
    try:
        config = quick_config(
            args.strategy,
            tickers=args.tickers,
            start=args.start,
            end=args.end,
            initial_capital=args.initial_capital,
            benchmark=args.benchmark,
            output_dir=args.output_dir,
            provider=args.provider,
            benchmark_given=args.benchmark is not None,
        )
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return _execute(config)


def _run_config(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="跑和畫面同一條回測，寫出淨值、回撤和一份報告。"
    )
    parser.add_argument("--config", required=True, help="YAML 設定檔")
    parser.add_argument("--strategy", help="蓋過 YAML 的策略名稱")
    parser.add_argument("--tickers", help="逗號分隔，蓋過 YAML 的商品池")
    parser.add_argument("--start", help="起始日，含當天")
    parser.add_argument("--end", help="結束日，不含當天")
    parser.add_argument("--capital", type=float, dest="initial_capital", help="初始資金")
    parser.add_argument("--benchmark", help="基準代碼。省略時依市場用 SPY 或 0050.TW；空字串表示不要")
    parser.add_argument(
        "--source",
        "--provider",
        dest="provider",
        help="價格來源。省略時依代碼自動選。金鑰仍從環境變數讀",
    )
    parser.add_argument("--output", dest="output_dir", help="圖和指標的輸出目錄")
    parser.add_argument("--report", action="store_true", help="寫出 report.html")
    parser.add_argument("--walk-forward", action="store_true", help="改跑分段檢驗")
    parser.add_argument("--no-walk-forward", action="store_true", help="即使 YAML 開了也改跑整段")
    parser.add_argument("--open-holdout", action="store_true", help="另外評鎖定的尾段，不拿它選參")
    parser.add_argument(
        "--cross-check",
        choices=["reference", "nautilus"],
        help="跑完後用第二套帳本對總損益、淨值、成交筆數和成交價",
    )
    try:
        args = parser.parse_args(argv)
        config = load_run_config(args.config, _overrides(args))
    except (ConfigError, ResearchError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return _execute(config)


def _execute(config: RunConfig) -> int:
    try:
        result = run_research(config)
    except (ConfigError, ResearchError, WalkForwardError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    report = None
    cross_error = None
    if config.cross_check:
        try:
            report = attach_crosscheck(result)
        except OptionalEngineError as exc:
            cross_error = str(exc)
            result.notes.append(str(exc))
        except (ResearchError, ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 1

    written = write_report(result, config.output_dir)
    _print_result(result, written, report, config)
    if cross_error:
        print(cross_error, file=sys.stderr)
        return 1
    if report is not None and not report.ok:
        return 2
    return 0


def _print_result(result, written, report, config) -> None:
    symbols = "、".join(result.symbols) if result.symbols else "沒有標的"
    print(strategy_label(result.config.strategy))
    print(symbols)
    print(f"{result.config.start} 到 {result.config.end}")
    print(f"資料來源  {source_label(getattr(result, 'source', '') or result.config.provider)}")
    print()
    print(format_metrics(result.metrics_display))
    holdout = None if result.walk_forward is None else result.walk_forward.holdout
    if holdout is not None:
        print()
        print("留白的尾段")
        print(format_metrics(holdout.metrics_display))
    if result.notes:
        print()
        for note in result.notes:
            print(note)
    print()
    if "report_html" in written:
        print(f"報告      {written['report_html']}")
    print(f"淨值圖    {written['equity_html']}")
    print(f"回撤圖    {written['drawdown_html']}")
    print(f"滾動夏普  {written['rolling_sharpe_html']}")
    print(f"指標      {written['metrics_json']}")
    print(f"對照      {written['baselines_csv']}")
    if "monthly_html" in written:
        print(f"月報酬    {written['monthly_html']}")
    if "trials_csv" in written:
        print(f"試驗      {written['trials_csv']}")
    if "crosscheck_json" in written:
        print(f"對帳檔    {written['crosscheck_json']}")
    if report is not None:
        state = "吻合" if report.ok else "分叉"
        print(f"對帳      {config.cross_check} {state}  最大淨值差 {_gap(report.max_abs_diff)}")


def _overrides(args: argparse.Namespace) -> dict:
    if args.walk_forward and args.no_walk_forward:
        raise ConfigError("不要同時加 --walk-forward 和 --no-walk-forward")
    picked = {}
    for name in (
        "strategy",
        "tickers",
        "start",
        "end",
        "initial_capital",
        "benchmark",
        "provider",
        "output_dir",
    ):
        value = getattr(args, name)
        if value is not None:
            picked[name] = value
    if args.walk_forward:
        picked["walk_forward"] = True
    if args.no_walk_forward:
        picked["walk_forward"] = False
    if args.open_holdout:
        picked["open_holdout"] = True
    if args.cross_check:
        picked["cross_check"] = args.cross_check
    return picked


def _names(tickers: str | list[str] | None, key: str) -> list[str]:
    if tickers is None:
        return default_universe(key)
    if isinstance(tickers, str):
        names = [part.strip().upper() for part in tickers.split(",") if part.strip()]
    else:
        names = [str(part).strip().upper() for part in tickers if str(part).strip()]
    if not names:
        raise ConfigError("tickers is empty")
    return names


def _date_text(value: str, label: str) -> None:
    try:
        date.fromisoformat(str(value))
    except ValueError as exc:
        raise ConfigError(f"{label} must be YYYY-MM-DD") from exc


def _gap(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "inf"
    if not math.isfinite(number):
        return "inf"
    return f"{number:.6g}"


if __name__ == "__main__":
    raise SystemExit(main())
