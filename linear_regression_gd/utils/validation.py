"""Validation helpers for input arrays."""

from __future__ import annotations

import numpy as np


def validate_xy(X: np.ndarray, y: np.ndarray) -> None:
    """Validate shapes and finiteness of X and y.

    Raises ValueError on invalid inputs.
    """
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    if y.ndim != 1:
        raise ValueError("y must be a 1D array")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of samples")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("X and y must contain only finite values (no NaN/Inf)")
