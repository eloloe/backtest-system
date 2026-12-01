"""Run a resumable search and the checks that follow it.

Train windows are the only prices the grid sees. Test windows are scored
after the chunks exist, for the winners of each fold. The holdout is not
read unless ``open_holdout`` is set, and that call is written to
``holdout_log.json``.
"""

from __future__ import annotations

import json
import math
import time
import zipfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from backtest_system.research.multiple_testing import assess_sharpe
from backtest_system.search.backend import resolve_backend
from backtest_system.search.benchmark import run_benchmark
from backtest_system.search.costs import costs_for
from backtest_system.search.grid import build_grids, max_lookback
from backtest_system.search.kernel import run_batch
from backtest_system.search.reference import run_reference
from backtest_system.search.report import write_html
from backtest_system.search import multiple_testing as mt
from backtest_system.search.scheduler import (
    Chunk,
    choose_chunk_rows,
    ensure_job,
    internal_batch_size,
    is_complete,
    job_id,
    load_chunks,
    read_results,
    write_chunk,
)
from backtest_system.search.universe import (
    QUICK_SYMBOLS,
    PricePanel,
    load_prices,
    specs_for,
)
from backtest_system.search.walkforward import (
    build_folds,
    fold_winners,
    guard_holdout,
    locate_window,
    per_fold_top,
    shortlist_table,
)

_COLUMNS = [
    "chunk_id", "family", "symbol", "fold_id", "param_index", "params",
    "sharpe", "cagr", "total_return", "max_drawdown", "ann_vol", "turnover",
    "n_fills", "n_obs", "n_bars", "final_equity", "asset_bh_sharpe",
    "tradable", "research_only", "asset_class", "market",
    "train_start", "train_end",
]


@dataclass(frozen=True)
class SearchConfig:
    mode: str = "quick"
    backend: str = "auto"
    start: str = "2016-01-01"
    end: str = "2024-01-01"
    symbols: tuple[str, ...] | None = None
    train_months: int = 24
    test_months: int = 6
    gap_days: int = 21
    holdout_months: int = 12
    initial_capital: float = 100_000.0
    risk_free_rate: float = 0.0
    periods_per_year: int = 252
    rows_per_chunk: int | None = None
    top_k: int = 5
    seed: int = 7
    n_bootstrap: int = 200
    block_length: float = 10.0
    cscv_slices: int = 16
    benchmark_symbol: str = "SPY"
    open_holdout: bool = False
    force_synthetic: bool = False
    cache_dir: str = "data_cache/search"
    grid_tag: str | None = None


def quick_config(**overrides) -> SearchConfig:
    base = SearchConfig(
        mode="quick",
        backend="cpu",
        symbols=QUICK_SYMBOLS,
        rows_per_chunk=100_000,
        top_k=3,
        n_bootstrap=200,
    )
    return replace(base, **overrides)


def full_config(**overrides) -> SearchConfig:
    base = SearchConfig(
        mode="full",
        backend="auto",
        symbols=None,
        rows_per_chunk=None,
        top_k=20,
        n_bootstrap=1000,
    )
    return replace(base, **overrides)


def run_search(
    config: SearchConfig,
    output_dir: str | Path,
    *,
    run_benchmark_flag: bool = False,
    zip_output: bool = False,
    grids: dict | None = None,
    provider=None,
) -> dict:
    started = time.perf_counter()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    backend = resolve_backend(config.backend)
    specs = specs_for(_symbols(config))
    panel = load_prices(
        specs,
        config.start,
        config.end,
        config.cache_dir,
        force_synthetic=config.force_synthetic,
        provider=provider,
    )
    builtin = grids is None
    if builtin:
        grids = build_grids(config.mode)
    if config.grid_tag:
        tag = config.grid_tag
    elif builtin:
        tag = config.mode
    else:
        tag = _custom_tag(grids)
    warmup = max_lookback(grids) + 2
    split = build_folds(
        config.start,
        config.end,
        train_months=config.train_months,
        test_months=config.test_months,
        gap_days=config.gap_days,
        holdout_months=config.holdout_months,
    )
    if not split.folds:
        raise RuntimeError("這段日期排不出完整的 walk-forward 折。拉長區間，或縮短訓練窗與測試窗。")
    identity = {
        "mode": config.mode,
        "grid_tag": tag,
        "symbols": [spec.symbol for spec in specs],
        "start": config.start,
        "end": config.end,
        "train_months": config.train_months,
        "test_months": config.test_months,
        "gap_days": config.gap_days,
        "holdout_months": config.holdout_months,
        "initial_capital": config.initial_capital,
        "risk_free_rate": config.risk_free_rate,
        "periods_per_year": config.periods_per_year,
        "seed": config.seed,
        "warmup_bars": warmup,
    }
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = ensure_job(directory, identity, panel.fingerprint, [], backend.info.as_dict())
        chunks = load_chunks(manifest)
    else:
        width = config.rows_per_chunk or choose_chunk_rows(backend, config.mode)
        chunks = plan_chunks(specs, grids, split, width, warmup)
        manifest = ensure_job(directory, identity, panel.fingerprint, chunks, backend.info.as_dict())
        chunks = load_chunks(manifest)
    identity_id = manifest["job_id"]
    kernel_seconds = _execute(directory, chunks, identity_id, panel, grids, backend, config, split)
    table = read_results(directory, chunks, identity_id)
    table.to_parquet(directory / "results.parquet", index=False)
    winners = fold_winners(table, tradable_only=False)
    tradable_winners = fold_winners(table, tradable_only=True)
    oos_equity, oos_rows = _walk_test(winners, panel, config, split, warmup)
    tradable_equity, _tradable_rows = _walk_test(tradable_winners, panel, config, split, warmup)
    oos_equity.rename("equity").to_csv(directory / "oos_equity.csv")
    if len(tradable_equity):
        tradable_equity.rename("equity").to_csv(directory / "oos_tradable_equity.csv")
    pd.DataFrame(oos_rows).to_csv(directory / "folds.csv", index=False)

    research_end = split.holdout_start or pd.Timestamp(config.end)
    shortlist = shortlist_table(table, config.top_k)
    returns = _materialize(
        shortlist, panel, config, warmup, config.start, research_end, split.holdout_start
    )
    if not returns.empty:
        returns.to_parquet(directory / "topk_returns.parquet")
    benchmark_symbol = _benchmark_symbol(config, panel)
    bench_returns = _benchmark_returns(panel, benchmark_symbol, returns.index if not returns.empty else oos_equity.index)
    selection = _selection(
        oos_equity, returns, bench_returns, len(table), config, backend.xp
    )
    (directory / "multiple_testing.json").write_text(json.dumps(selection, indent=2, default=_json_default))

    holdout_payload = _holdout(config, split, table, panel, warmup, directory)
    curves = []
    if len(oos_equity) > 1:
        curves.append(("樣本外政策（每折訓練冠軍，含研究用商品）", oos_equity))
    if len(tradable_equity) > 1:
        curves.append(("樣本外可交易政策", tradable_equity))
    bench_equity = _equity_from_returns(bench_returns, config.initial_capital)
    if len(bench_equity) > 1:
        curves.append((f"基準 {benchmark_symbol} 買進持有（無成本）", bench_equity))
    for title, series in holdout_payload.get("curves", []):
        curves.append((title, series))

    wall = time.perf_counter() - started
    device = backend.info.as_dict()
    run_log = {
        "job_id": identity_id,
        "device": device,
        "wall_seconds": wall,
        "kernel_seconds": kernel_seconds,
        "backend": backend.name,
        "requested_backend": config.backend,
        "source": panel.source,
        "synthetic": panel.synthetic,
        "data_reason": panel.reason,
        "fingerprint": panel.fingerprint,
        "n_trials": int(len(table)),
        "n_chunks": len(chunks),
        "n_folds": len(split.folds),
        "holdout_start": None if split.holdout_start is None else str(pd.Timestamp(split.holdout_start).date()),
        "open_holdout": bool(config.open_holdout),
    }
    (directory / "run_log.json").write_text(json.dumps(run_log, indent=2))
    (directory / "device.json").write_text(json.dumps(device, indent=2))
    tradability = pd.DataFrame([spec.as_dict() for spec in specs])
    tradability.to_csv(directory / "tradability.csv", index=False)
    preview = table.sort_values(["sharpe", "param_index"], ascending=[False, True], na_position="last").head(30)
    preview.to_csv(directory / "train_top.csv", index=False)

    benchmark_payload = None
    if run_benchmark_flag:
        benchmark_payload = run_benchmark(directory / "benchmark.json")

    summary = {
        "工作編號": identity_id,
        "後端": backend.name,
        "裝置": device.get("device_name") or "CPU",
        "顯存": device.get("vram_bytes"),
        "CUDA": device.get("cuda_version"),
        "CuPy": device.get("cupy_version"),
        "NumPy": device.get("numpy_version"),
        "資料": panel.source,
        "合成資料": panel.synthetic,
        "試驗數": int(len(table)),
        "折數": len(split.folds),
        "牆鐘秒數": round(wall, 3),
        "核秒數": round(kernel_seconds, 3),
    }
    oos_summary = _oos_blurb(oos_equity, tradable_equity, bench_equity, config.risk_free_rate)
    payload = {
        "synthetic": panel.synthetic,
        "data_reason": panel.reason,
        "summary": summary,
        "tradability": tradability,
        "train_preview": preview,
        "oos_summary": oos_summary,
        "selection_summary": _selection_lines(selection),
        "selection_note": selection.get("note"),
        "holdout_summary": holdout_payload.get("summary", {}),
        "curves": curves,
        "benchmark_returns": bench_returns,
        "risk_free_rate": config.risk_free_rate,
    }
    write_html(directory / "report.html", payload)
    archive = None
    if zip_output:
        archive = _zip(directory)
    return {
        "directory": str(directory),
        "job_id": identity_id,
        "run_log": run_log,
        "table": table,
        "oos_equity": oos_equity,
        "tradable_equity": tradable_equity,
        "selection": selection,
        "holdout": holdout_payload,
        "benchmark": benchmark_payload,
        "archive": None if archive is None else str(archive),
        "report": str(directory / "report.html"),
    }


def plan_chunks(specs, grids, split, rows: int, warmup: int) -> list[Chunk]:
    chunks = []
    width = max(int(rows), 1)
    for fold in split.folds:
        train_start = pd.Timestamp(fold.train_start).strftime("%Y-%m-%d")
        train_end = pd.Timestamp(fold.train_end).strftime("%Y-%m-%d")
        for spec in specs:
            for family, grid in grids.items():
                for begin in range(0, len(grid), width):
                    end = min(len(grid), begin + width)
                    label = _safe(f"{family}_{spec.symbol}_f{fold.fold_id:02d}_{begin:07d}")
                    chunks.append(
                        Chunk(
                            id=label,
                            family=family,
                            symbol=spec.symbol,
                            fold_id=int(fold.fold_id),
                            param_start=begin,
                            param_end=end,
                            train_start=train_start,
                            train_end=train_end,
                            warmup_bars=int(warmup),
                        )
                    )
    return chunks


def _execute(directory, chunks, identity, panel, grids, backend, config, split) -> float:
    pending = [chunk for chunk in chunks if not is_complete(directory, chunk, identity)]
    done = len(chunks) - len(pending)
    seconds = 0.0
    bar = tqdm(total=len(chunks), initial=done, desc="chunks", unit="chunk")
    try:
        for chunk in pending:
            guard_holdout(chunk.train_end, split.holdout_start, allow=False)
            started = time.perf_counter()
            frame = _score_chunk(chunk, panel, grids, backend, config)
            seconds += time.perf_counter() - started
            write_chunk(directory, chunk, identity, frame)
            bar.update(1)
    finally:
        bar.close()
    return seconds


def _score_chunk(chunk: Chunk, panel: PricePanel, grids, backend, config: SearchConfig) -> pd.DataFrame:
    spec = panel.spec_for(chunk.symbol)
    prices = panel.frames[chunk.symbol]
    grid = grids[chunk.family].slice(chunk.param_start, chunk.param_end)
    warm, start, end = locate_window(prices.index, chunk.train_start, chunk.train_end, chunk.warmup_bars)
    costs = costs_for(spec.symbol, spec.market, commission_bps=spec.commission_bps, slippage_bps=spec.slippage_bps)
    if end - start < 2:
        stats = _empty_stats(len(grid), config.initial_capital)
        bh = math.nan
    else:
        stats = _run_grid(
            prices, warm, start, end, chunk.family, grid, costs, backend, config
        )
        bh = _buy_hold_sharpe(prices["Close"].to_numpy(dtype=float)[start:end], config)
    return _rows(chunk, grid, stats, bh, spec)


def _run_grid(prices, warm, start, end, family, grid, costs, backend, config: SearchConfig) -> dict:
    open_ = prices["Open"].to_numpy(dtype=float)[warm:end]
    high = prices["High"].to_numpy(dtype=float)[warm:end]
    low = prices["Low"].to_numpy(dtype=float)[warm:end]
    close = prices["Close"].to_numpy(dtype=float)[warm:end]
    rel_start = start - warm
    rel_end = end - warm

    def once(part):
        width = len(part)
        batch = internal_batch_size(width, backend)
        if width <= batch:
            return _once_or_split(part)
        pieces = [_once_or_split(part.slice(i, min(i + batch, width))) for i in range(0, width, batch)]
        return _concat_stats(pieces)

    def _once_or_split(part):
        try:
            if backend.name == "cupy":
                backend.xp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        try:
            return run_batch(
                open_, high, low, close, family, part.columns, costs, config.initial_capital,
                start=rel_start, end=rel_end,
                periods=config.periods_per_year, risk_free_rate=config.risk_free_rate,
                xp=backend.xp, to_numpy=backend.to_numpy,
            )
        except backend.oom_type():
            if len(part) <= 1:
                raise
            mid = len(part) // 2
            return _concat_stats([
                _once_or_split(part.slice(0, mid)),
                _once_or_split(part.slice(mid, len(part))),
            ])

    return once(grid)


def _concat_stats(pieces: list[dict]) -> dict:
    keys = [key for key in pieces[0] if key != "n_bars"]
    out = {key: np.concatenate([np.asarray(piece[key]) for piece in pieces]) for key in keys}
    out["n_bars"] = pieces[0]["n_bars"]
    return out


def _empty_stats(n: int, initial: float) -> dict:
    nan = np.full(n, np.nan)
    return {
        "sharpe": nan,
        "cagr": nan,
        "total_return": nan,
        "max_drawdown": nan,
        "ann_vol": nan,
        "turnover": np.zeros(n),
        "n_fills": np.zeros(n, dtype=np.int64),
        "n_obs": np.zeros(n, dtype=np.int64),
        "n_bars": 0,
        "final_equity": np.full(n, initial),
    }


def _rows(chunk: Chunk, grid, stats: dict, bh: float, spec) -> pd.DataFrame:
    n = len(grid)
    params = [json.dumps(grid.params_dict(i), sort_keys=True) for i in range(n)]
    frame = pd.DataFrame(
        {
            "chunk_id": chunk.id,
            "family": chunk.family,
            "symbol": chunk.symbol,
            "fold_id": chunk.fold_id,
            "param_index": np.arange(chunk.param_start, chunk.param_end),
            "params": params,
            "sharpe": stats["sharpe"],
            "cagr": stats["cagr"],
            "total_return": stats["total_return"],
            "max_drawdown": stats["max_drawdown"],
            "ann_vol": stats["ann_vol"],
            "turnover": stats["turnover"],
            "n_fills": stats["n_fills"],
            "n_obs": stats["n_obs"],
            "n_bars": stats["n_bars"],
            "final_equity": stats["final_equity"],
            "asset_bh_sharpe": bh,
            "tradable": spec.tradable,
            "research_only": spec.research_only,
            "asset_class": spec.kind,
            "market": spec.market,
            "train_start": chunk.train_start,
            "train_end": chunk.train_end,
        }
    )
    return frame.loc[:, _COLUMNS]


def _walk_test(winners: pd.DataFrame, panel, config, split, warmup):
    equities = []
    rows = []
    if winners.empty:
        return pd.Series(dtype=float), rows
    for _, row in winners.sort_values("fold_id").iterrows():
        fold = next(item for item in split.folds if item.fold_id == int(row.fold_id))
        guard_holdout(fold.test_end, split.holdout_start, allow=False)
        equity, stats = _simulate_row(row, panel, config, fold.test_start, fold.test_end, warmup, allow_holdout=False, holdout_start=split.holdout_start)
        rows.append(
            {
                "fold_id": int(row.fold_id),
                "family": row.family,
                "symbol": row.symbol,
                "params": row.params,
                "train_sharpe": row.sharpe,
                "test_sharpe": stats.get("sharpe"),
                "test_start": pd.Timestamp(fold.test_start).strftime("%Y-%m-%d"),
                "test_end": pd.Timestamp(fold.test_end).strftime("%Y-%m-%d"),
                "tradable": bool(row.tradable),
                "research_only": bool(row.research_only),
            }
        )
        equities.append(equity)
    stitched = _stitch(equities, config.initial_capital)
    return stitched, rows


def _materialize(shortlist, panel, config, warmup, start, end, holdout_start) -> pd.DataFrame:
    guard_holdout(end, holdout_start, allow=False)
    columns = {}
    for _, row in shortlist.iterrows():
        equity, _stats = _simulate_labeled(
            panel, row.family, row.symbol, json.loads(row.params),
            config, start, end, warmup,
        )
        if equity.empty:
            continue
        label = f"{row.family}|{row.symbol}|{row.params}"
        columns[label] = equity.pct_change()
    if not columns:
        return pd.DataFrame()
    frame = pd.DataFrame(columns)
    return frame.dropna(how="any")


def _simulate_row(row, panel, config, start, end, warmup, allow_holdout, holdout_start):
    guard_holdout(end, holdout_start, allow=allow_holdout)
    return _simulate_labeled(
        panel, row.family, row.symbol, json.loads(row.params),
        config, start, end, warmup,
    )


def _simulate_labeled(panel, family, symbol, params, config, start, end, warmup):
    prices = panel.frames[symbol]
    warm, a, b = locate_window(prices.index, start, end, warmup)
    spec = panel.spec_for(symbol)
    costs = costs_for(spec.symbol, spec.market, commission_bps=spec.commission_bps, slippage_bps=spec.slippage_bps)
    if b - a < 2:
        return pd.Series(dtype=float), {"sharpe": math.nan}
    result = run_reference(
        prices["Open"].to_numpy(dtype=float)[warm:b],
        prices["High"].to_numpy(dtype=float)[warm:b],
        prices["Low"].to_numpy(dtype=float)[warm:b],
        prices["Close"].to_numpy(dtype=float)[warm:b],
        family,
        params,
        costs,
        config.initial_capital,
        start=a - warm,
        end=b - warm,
        periods=config.periods_per_year,
        risk_free_rate=config.risk_free_rate,
        collect_equity=True,
    )
    equity = pd.Series(result["equity"], index=prices.index[a:b], name=symbol)
    return equity, result


def _holdout(config, split, table, panel, warmup, directory: Path) -> dict:
    start = split.holdout_start
    end = split.holdout_end
    log_path = directory / "holdout_log.json"
    if start is None or end is None:
        payload = {"event": "no_holdout", "open_holdout": False}
        log_path.write_text(json.dumps(payload, indent=2))
        return {"summary": {"Holdout": "這次沒有留"}, "curves": []}
    if not config.open_holdout:
        payload = {
            "event": "holdout_left_locked",
            "open_holdout": False,
            "holdout_start": str(pd.Timestamp(start).date()),
            "holdout_end": str(pd.Timestamp(end).date()),
            "note": "搜尋沒有讀這一段。",
        }
        log_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        return {"summary": {"Holdout": "鎖定，這次沒有打開"}, "curves": []}
    finalists = per_fold_top(table, config.top_k)
    last_fold = int(finalists["fold_id"].max()) if len(finalists) else None
    frozen = finalists.loc[finalists["fold_id"] == last_fold] if last_fold is not None else finalists
    curves = []
    lines = []
    for ordinal, (_, row) in enumerate(frozen.iterrows()):
        equity, stats = _simulate_row(
            row, panel, config, start, end, warmup, allow_holdout=True, holdout_start=start
        )
        title = f"Holdout {row.family} {row.symbol}"
        curves.append((title, equity))
        lines.append(
            {
                "family": row.family,
                "symbol": row.symbol,
                "params": row.params,
                "tradable": bool(row.tradable),
                "research_only": bool(row.research_only),
                "holdout_sharpe": stats.get("sharpe"),
            }
        )
        if len(equity):
            equity.rename("equity").to_csv(
                directory / f"holdout_{ordinal:02d}_{_safe(row.family)}_{_safe(row.symbol)}.csv"
            )
    payload = {
        "event": "holdout_opened",
        "open_holdout": True,
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "holdout_start": str(pd.Timestamp(start).date()),
        "holdout_end": str(pd.Timestamp(end).date()),
        "frozen_from_fold": last_fold,
        "n_finalists": len(lines),
        "finalists": lines,
        "note": "這一段沒有參與選參。參數是最後一折訓練窗的前 K 名，原樣拿來評。",
    }
    log_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default))
    summary = {
        "狀態": "已打開，僅用於最終評分",
        "區間": f"{payload['holdout_start']} → {payload['holdout_end']}",
        "凍結自折": last_fold,
        "人數": len(lines),
    }
    if lines:
        best = max(lines, key=lambda item: item["holdout_sharpe"] if isinstance(item["holdout_sharpe"], float) and math.isfinite(item["holdout_sharpe"]) else -1e9)
        summary["最高 Holdout 夏普"] = best["holdout_sharpe"]
        summary["那一組"] = f"{best['family']} {best['symbol']} {best['params']}"
        summary["可交易"] = best["tradable"]
    return {"summary": summary, "curves": curves, "log": payload}


def _selection(oos_equity, returns, bench_returns, n_trials, config, xp) -> dict:
    out = {"n_trials": int(n_trials)}
    if len(oos_equity) > 2:
        assessment = assess_sharpe(
            oos_equity.pct_change().dropna(),
            n_trials=max(int(n_trials), 1),
            risk_free_rate=config.risk_free_rate,
            periods_per_year=config.periods_per_year,
        )
        out["policy"] = assessment.as_dict()
    if returns.shape[1] >= 1 and len(returns) >= 4:
        batch = mt.deflated_sharpe_batch(
            returns.to_numpy(dtype=float),
            n_trials=max(int(n_trials), 1),
            xp=xp,
            risk_free_rate=config.risk_free_rate,
            periods=config.periods_per_year,
        )
        batch["labels"] = list(returns.columns)
        out["shortlist_dsr"] = {key: _jsonable(value) for key, value in batch.items()}
    if returns.shape[1] >= 2 and len(returns) >= 8:
        out["cscv"] = mt.probability_of_backtest_overfitting(
            returns.to_numpy(dtype=float), slices=config.cscv_slices, xp=xp
        )
    else:
        out["cscv"] = {"pbo": None, "note": "短名單少於兩條，或對齊後的樣本太短，CSCV 沒有跑。"}
    if returns.shape[1] >= 1 and len(returns) >= 20 and bench_returns is not None:
        aligned = returns.join(bench_returns.rename("_bench"), how="inner").dropna()
        if len(aligned) >= 20:
            excess = aligned.drop(columns="_bench").sub(aligned["_bench"], axis=0)
            out["white"] = mt.reality_check(
                excess.to_numpy(dtype=float),
                n_boot=config.n_bootstrap,
                block_length=config.block_length,
                seed=config.seed,
                xp=xp,
            )
            out["spa"] = mt.hansen_spa(
                excess.to_numpy(dtype=float),
                n_boot=config.n_bootstrap,
                block_length=config.block_length,
                seed=config.seed,
                xp=xp,
            )
    out["note"] = (
        f"Deflated Sharpe 的 N={n_trials}，是評過的訓練窗試驗數，不是短名單的長度。"
        "CSCV 與 SPA 只用研究樣本（不含 holdout）上、訓練夏普前 K 名的日報酬；"
        "被丟掉的組合不會出現在這兩個檢定裡。"
    )
    return out


def _selection_lines(selection: dict) -> dict:
    lines = {"試驗數 N": selection.get("n_trials")}
    policy = selection.get("policy") or {}
    if policy:
        lines["政策 PSR"] = _fmt(policy.get("psr"))
        lines["政策 Deflated Sharpe"] = _fmt(policy.get("dsr"))
        lines["期望最大夏普（單期）"] = _fmt(policy.get("benchmark_sharpe"))
    cscv = selection.get("cscv") or {}
    lines["PBO"] = _fmt(cscv.get("pbo")) if cscv.get("pbo") is not None else cscv.get("note")
    white = selection.get("white") or {}
    if white:
        lines["White p 值"] = _fmt(white.get("p_value"))
    spa = selection.get("spa") or {}
    if spa:
        lines["Hansen SPA p 值"] = _fmt(spa.get("p_value"))
    return lines


def _oos_blurb(policy, tradable, benchmark, rf) -> dict:
    from backtest_system.research.metrics import calculate_metrics

    lines = {}
    if len(policy) > 2:
        _display, raw = calculate_metrics(policy, policy.pct_change(), risk_free_rate=rf)
        lines["政策夏普（含研究用商品）"] = f"{raw['sharpe']:.3f}"
        lines["政策 CAGR"] = f"{raw['cagr']:.2%}"
        lines["政策最大回撤"] = f"{raw['max_drawdown']:.2%}"
        lines["夏普 >= 1.5"] = "是" if raw["sharpe"] >= 1.5 else "否"
    if len(tradable) > 2:
        _display, raw = calculate_metrics(tradable, tradable.pct_change(), risk_free_rate=rf)
        lines["可交易政策夏普"] = f"{raw['sharpe']:.3f}"
        lines["可交易夏普 >= 1.5"] = "是" if raw["sharpe"] >= 1.5 else "否"
    if benchmark is not None and len(benchmark) > 2:
        _display, raw = calculate_metrics(benchmark, benchmark.pct_change(), risk_free_rate=rf)
        lines["基準夏普（無成本）"] = f"{raw['sharpe']:.3f}"
        if "政策夏普（含研究用商品）" in lines:
            lines["政策夏普高過基準"] = "是" if float(lines["政策夏普（含研究用商品）"]) > raw["sharpe"] else "否"
    return lines


def _stitch(paths: list[pd.Series], initial: float) -> pd.Series:
    usable = [path for path in paths if path is not None and len(path) >= 2]
    if not usable:
        return pd.Series(dtype=float)
    returns = pd.concat(path.pct_change().iloc[1:] for path in usable)
    returns = returns[~returns.index.duplicated(keep="first")]
    equity = initial * (1.0 + returns).cumprod()
    anchor = pd.Series({usable[0].index[0]: float(initial)})
    return pd.concat([anchor, equity]).sort_index()


def _equity_from_returns(returns: pd.Series | None, initial: float) -> pd.Series:
    if returns is None or len(returns) == 0:
        return pd.Series(dtype=float)
    clean = returns.dropna()
    if clean.empty:
        return pd.Series(dtype=float)
    equity = initial * (1.0 + clean).cumprod()
    return equity


def _benchmark_returns(panel, symbol, index) -> pd.Series | None:
    frame = panel.frames.get(symbol)
    if frame is None or len(index) == 0:
        return None
    close = frame["Close"].reindex(pd.DatetimeIndex(index), method="ffill")
    return close.pct_change()


def _benchmark_symbol(config, panel) -> str:
    if config.benchmark_symbol in panel.frames:
        return config.benchmark_symbol
    for spec in panel.specs:
        if spec.tradable and not spec.research_only:
            return spec.symbol
    return panel.specs[0].symbol


def _buy_hold_sharpe(close: np.ndarray, config: SearchConfig) -> float:
    if len(close) < 3:
        return math.nan
    prev = close[:-1]
    ok = prev != 0
    rets = np.where(ok, close[1:] / np.where(ok, prev, 1.0) - 1.0, np.nan)
    rets = rets[np.isfinite(rets)]
    if len(rets) < 2:
        return math.nan
    std = float(np.std(rets, ddof=1))
    if std <= 0:
        return math.nan
    mean = float(np.mean(rets))
    ann = std * math.sqrt(config.periods_per_year)
    return (mean * config.periods_per_year - config.risk_free_rate) / ann


def _symbols(config: SearchConfig) -> tuple[str, ...]:
    if config.symbols:
        return tuple(config.symbols)
    if config.mode == "quick":
        return QUICK_SYMBOLS
    return tuple()


def _custom_tag(grids) -> str:
    import hashlib

    payload = {}
    for name, grid in grids.items():
        payload[name] = {
            "n": len(grid),
            "first": None if len(grid) == 0 else grid.params_dict(0),
            "last": None if len(grid) == 0 else grid.params_dict(len(grid) - 1),
        }
    encoded = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def _safe(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(text))[:80]


def _fmt(value) -> str:
    if isinstance(value, float) and math.isfinite(value):
        return f"{value:.4f}"
    if value is None:
        return ""
    return str(value)


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _zip(directory: Path) -> Path:
    target = directory.parent / f"{directory.name}_artifacts.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not path.name.endswith(".tmp"):
                archive.write(path, path.relative_to(directory).as_posix())
    return target
