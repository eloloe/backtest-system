"""One command for an expression backtest.

    python -m backtest_system.alpha run "rank(-ts_delta(close,5))" \\
        --region us --universe top500 --neutral industry --decay 4 --trunc 0.08
"""

from __future__ import annotations

import argparse
import sys

from backtest_system.alpha.examples import EXAMPLES
from backtest_system.alpha.panel import PanelError
from backtest_system.alpha.parser import ExpressionError, parse
from backtest_system.alpha.pipeline import PipelineError, run_alpha
from backtest_system.alpha.pool import AlphaPool
from backtest_system.alpha.report import format_text, write_report
from backtest_system.alpha.settings import NEUTRALIZATIONS, AlphaSettings, SettingsError
from backtest_system.alpha.universes import UniverseError
from backtest_system.providers.base import DataProviderConfigError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backtest_system.alpha",
        description="用一條表達式做 delay-1 的固定本金回測，並寫出圖。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="跑一條表達式")
    run.add_argument("expression", help='例如 rank(-ts_delta(close,5))')
    run.add_argument("--region", default="us", choices=["us", "tw"])
    run.add_argument("--universe", default="top100")
    run.add_argument("--rank", default="M", choices=["M", "Q"], help="每月 M 或每季 Q 依成交金額重排")
    run.add_argument("--symbols", help="逗號分隔，蓋過 universe 名單")
    run.add_argument("--neutral", default="industry", choices=NEUTRALIZATIONS)
    run.add_argument("--decay", type=int, default=0, help="線性衰減的天數，0 或 1 表示不平滑")
    run.add_argument("--trunc", type=float, default=None, help="單一名稱權重上限，例如 0.08。省略時是 0.1")
    run.add_argument("--no-trunc", action="store_true", help="不做權重上限")
    run.add_argument("--no-rescale", action="store_true", help="截斷之後不再把絕對值加總拉回 1")
    run.add_argument("--no-pasteurize", action="store_true")
    run.add_argument("--nan", dest="nan_handling", default="off", choices=["on", "off"])
    run.add_argument("--booksize", type=float, default=20_000_000.0)
    run.add_argument("--cost-bps", type=float, default=5.0, help="每 1 元成交扣的成本，單位 bps。毛利不受影響")
    run.add_argument("--start", default="2021-01-01")
    run.add_argument("--end", default="2026-01-01")
    run.add_argument("--holdout", dest="holdout_start", help="這天之後只報告，不拿來判定通過與否")
    run.add_argument("--provider", help="沿用專案的價格來源，省略時看環境變數")
    run.add_argument("--output", default="output/alpha")
    run.add_argument("--pool", help="讀取既有 alpha 池，做損益相關")
    run.add_argument("--save-pool", help="跑完後把這條放進池子")
    run.add_argument("--gpu", action="store_true", help="若裝了 CuPy，權重縮放走 GPU")
    run.add_argument("--no-checks", action="store_true", help="略過子宇宙重跑")

    listed = sub.add_parser("examples", help="印出內建的十條公式")
    listed.add_argument("--number", type=int, help="只印這一號")

    args = parser.parse_args(argv)
    if args.command == "examples":
        return _print_examples(args.number)
    return _run(args)


def _run(args) -> int:
    if args.no_trunc and args.trunc is not None:
        print("不要同時加 --trunc 和 --no-trunc", file=sys.stderr)
        return 1
    symbols = None
    if args.symbols:
        symbols = tuple(part.strip() for part in args.symbols.split(",") if part.strip())
    settings = AlphaSettings(
        region=args.region,
        universe=args.universe,
        rank_frequency=args.rank,
        symbols=symbols,
        neutralization=args.neutral,
        decay=args.decay,
        truncation=None if args.no_trunc else (0.1 if args.trunc is None else args.trunc),
        rescale_after_truncation=not args.no_rescale,
        pasteurize=not args.no_pasteurize,
        nan_handling=args.nan_handling,
        booksize=args.booksize,
        cost_bps=args.cost_bps,
        start=args.start,
        end=args.end,
        holdout_start=args.holdout_start,
        provider=args.provider,
        use_gpu=args.gpu,
    )
    try:
        settings.validate()
        parse(args.expression)
        pool = AlphaPool.load(args.pool) if args.pool else None
        print(f"reading prices for {args.region} {args.universe} ...", flush=True)
        result = run_alpha(args.expression, settings, pool=pool, run_checks=not args.no_checks)
    except (SettingsError, UniverseError, PanelError, PipelineError, ExpressionError, DataProviderConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.save_pool:
        same_shelf = pool is not None and args.save_pool == args.pool
        shelf = pool if same_shelf else AlphaPool.load(args.save_pool)
        shelf.add(result)
        shelf.save(args.save_pool)

    written = write_report(result, args.output)
    print(format_text(result))
    print()
    print(f"報告    {written['report_html']}")
    print(f"損益    {written['pnl_csv']}")
    print(f"分年    {written['yearly_csv']}")
    print(f"指標    {written['metrics_json']}")
    return 0


def _print_examples(number: int | None) -> int:
    chosen = EXAMPLES
    if number is not None:
        chosen = tuple(example for example in EXAMPLES if example.number == number)
        if not chosen:
            print(f"no example {number}", file=sys.stderr)
            return 1
    for example in chosen:
        print(f"#{example.number}")
        print(example.expression)
        print(example.note)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
