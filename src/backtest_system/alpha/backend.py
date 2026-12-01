"""NumPy first, CuPy only when a run asks for it and the machine has it.

Operators stay on NumPy so a laptop and a GPU box produce the same alpha.
The one step that can move to CuPy is the row-wise rescaling of finished
weights (sum of absolute values equals 1). If CuPy is missing, that step
stays on the CPU as well.
"""

from __future__ import annotations

import numpy as np


def cupy_module():
    """Return the CuPy module, or None when it is not installed."""
    try:
        import cupy as cp
    except ImportError:
        return None
    return cp


def scale_to_unit_gross(weights: np.ndarray, use_gpu: bool = False) -> tuple[np.ndarray, bool]:
    """Divide each day by the sum of absolute values.

    Missing entries count as zero, so they take no capital and do not
    change the gross. A day with no finite values stays flat. Returns the
    scaled matrix and whether the GPU path actually ran.
    """
    if use_gpu:
        cp = cupy_module()
        if cp is not None:
            try:
                return _scale(np.asarray(weights, dtype=float), cp), True
            except Exception:
                # A broken device should not take the research run down.
                return _scale(np.asarray(weights, dtype=float), np), False
    return _scale(np.asarray(weights, dtype=float), np), False


def _scale(weights: np.ndarray, xp) -> np.ndarray:
    values = xp.asarray(weights)
    finite = xp.isfinite(values)
    filled = xp.where(finite, values, xp.zeros_like(values))
    denom = xp.sum(xp.abs(filled), axis=1, keepdims=True)
    out = xp.zeros_like(filled)
    xp.divide(filled, denom, out=out, where=denom > 0)
    if xp is np:
        return np.asarray(out, dtype=float)
    return np.asarray(out.get(), dtype=float)
