"""CPU and GPU timings on one workload.

A size whose working set is above the limit is skipped and written down
as skipped. When no CUDA device is visible the GPU side is skipped too.
This module does not fill in a speedup for a run that did not happen.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from backtest_system.search.backend import GpuUnavailableError, resolve_backend
from backtest_system.search.costs import costs_for
from backtest_system.search.kernel import run_batch

DEFAULT_SIZES = ((128, 250), (512, 400), (2048, 600))


def run_benchmark(
    path: str | Path,
    *,
    sizes: tuple[tuple[int, int], ...] = DEFAULT_SIZES,
    memory_limit: int = 512_000_000,
    seed: int = 0,
) -> dict:
    cpu = resolve_backend("cpu")
    gpu = None
    gpu_reason = None
    try:
        gpu = resolve_backend("gpu")
    except GpuUnavailableError as exc:
        gpu_reason = str(exc)

    runs = []
    for n_params, n_bars in sizes:
        estimate = int(n_params) * 4_096
        if estimate > memory_limit:
            runs.append(
                {
                    "n_params": int(n_params),
                    "n_bars": int(n_bars),
                    "status": "skipped",
                    "reason": f"estimated {estimate} bytes exceeds limit {memory_limit}",
                }
            )
            continue
        open_, high, low, close = _prices(int(n_bars), seed)
        columns = _columns(int(n_params))
        costs = costs_for("SPY", "US")
        cpu_seconds = _elapsed(cpu, open_, high, low, close, columns, costs)
        row = {
            "n_params": int(n_params),
            "n_bars": int(n_bars),
            "status": "measured",
            "workload": "ma_cross bar scan, 16 shared windows, one book per parameter row",
            "cpu_seconds": cpu_seconds,
            "cpu_backend": "numpy",
        }
        if gpu is None:
            row["gpu_status"] = "skipped"
            row["gpu_reason"] = gpu_reason
        else:
            gpu_seconds = _elapsed(gpu, open_, high, low, close, columns, costs)
            row["gpu_status"] = "measured"
            row["gpu_seconds"] = gpu_seconds
            row["gpu_backend"] = "cupy"
            if gpu_seconds > 0:
                row["cpu_seconds_per_gpu_second"] = cpu_seconds / gpu_seconds
        runs.append(row)

    payload = {
        "gpu_available": gpu is not None,
        "device_cpu": cpu.info.as_dict(),
        "device_gpu": None if gpu is None else gpu.info.as_dict(),
        "memory_limit_bytes": int(memory_limit),
        "runs": runs,
        "note": "同一組價格與參數。沒有跑到的那一側不填加速比。",
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2))
    return payload


def _elapsed(backend, open_, high, low, close, columns, costs) -> float:
    started = time.perf_counter()
    run_batch(
        open_, high, low, close, "ma_cross", columns, costs, 100_000.0,
        periods=252, risk_free_rate=0.0, xp=backend.xp, to_numpy=backend.to_numpy,
    )
    if backend.name == "cupy":
        backend.xp.cuda.Stream.null.synchronize()
    return time.perf_counter() - started


def _prices(n_bars: int, seed: int):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0002, 0.01, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = close * (1.0 + rng.normal(0.0, 0.001, size=n_bars))
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    return open_, high, low, close


def _columns(n_params: int) -> dict:
    windows = np.array([30 + (i % 16) * 5 for i in range(n_params)], dtype=np.int64)
    return {
        "short": np.full(n_params, 10, dtype=np.int64),
        "long": windows,
        "ma": np.zeros(n_params, dtype=np.int64),
    }
