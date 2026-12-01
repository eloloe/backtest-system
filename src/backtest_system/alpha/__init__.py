"""Delay-1 expression backtest on a constant book.

Headline returns, drawdown, and fitness use half the book. The full-book
figures are a secondary reference.
"""

from backtest_system.alpha.pipeline import run_alpha
from backtest_system.alpha.settings import AlphaSettings

__all__ = ["AlphaSettings", "run_alpha"]
