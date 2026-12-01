"""Command line for the chunked strategy search.

    python -m backtest_system.search --mode quick --backend cpu --synthetic --open-holdout
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backtest_system.search.backend import GpuUnavailableError
from backtest_system.search.runner import full_config, quick_config, run_search
from backtest_system.search.scheduler import JobConflict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="大量趨勢策略搜尋。可中斷，重跑會跳過已完成的 chunk。")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default=None)
    parser.add_argument("--output", default=None, help="結果目錄。Colab 上指向 Google Drive。")
    parser.add_argument("--cache", default=None, help="價格 Parquet 快取目錄。")
    parser.add_argument("--synthetic", action="store_true", help="不要下載，用固定種子的合成價格。")
    parser.add_argument("--open-holdout", action="store_true", help="搜尋結束後才打開鎖定的 holdout。")
    parser.add_argument("--benchmark", action="store_true", help="寫 benchmark.json。沒有 GPU 就記 skipped。")
    parser.add_argument("--zip", action="store_true", help="把輸出目錄壓成 zip。")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--symbols", default=None, help="逗號分隔。省略時用該模式的預設宇宙。")
    args = parser.parse_args(argv)

    overrides = {}
    if args.backend:
        overrides["backend"] = args.backend
    if args.synthetic:
        overrides["force_synthetic"] = True
    if args.open_holdout:
        overrides["open_holdout"] = True
    if args.cache:
        overrides["cache_dir"] = args.cache
    if args.start:
        overrides["start"] = args.start
    if args.end:
        overrides["end"] = args.end
    if args.symbols:
        overrides["symbols"] = tuple(part.strip() for part in args.symbols.split(",") if part.strip())

    config = quick_config(**overrides) if args.mode == "quick" else full_config(**overrides)
    output = Path(args.output or ("output/gpu_search_quick" if args.mode == "quick" else "output/gpu_search_full"))
    try:
        result = run_search(
            config,
            output,
            run_benchmark_flag=args.benchmark,
            zip_output=args.zip,
        )
    except (GpuUnavailableError, JobConflict, RuntimeError) as exc:
        print(exc)
        return 1
    print(f"job {result['job_id']}")
    print(f"report {result['report']}")
    log = result["run_log"]
    print(
        f"backend {log['backend']}  trials {log['n_trials']}  "
        f"wall {log['wall_seconds']:.2f}s  source {log['source']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
