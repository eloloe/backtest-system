"""Massive parameter search for trend-following rules.

The scan is a bar-by-bar vectorized kernel (NumPy or CuPy). It scores
parameter grids per asset, writes resumable Parquet chunks, then runs
walk-forward selection, a locked holdout, and multiple-testing checks
on a shortlisted return matrix. Nothing here imports Streamlit.
"""

from backtest_system.search.backend import GpuUnavailableError, resolve_backend

__all__ = ["GpuUnavailableError", "resolve_backend"]
