"""Regression metrics: MSE, R^2, MAE etc.

These are pure functions so they are easy to unit-test and reuse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _to_flat_array(y: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(y).reshape(-1)
    return arr


def mean_squared_error(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Mean squared error between y_true and y_pred."""
    y_t = _to_flat_array(y_true)
    y_p = _to_flat_array(y_pred)
    if y_t.shape != y_p.shape:
        raise ValueError("Shapes of y_true and y_pred must match")
    diff = y_t - y_p
    return float(np.mean(diff * diff))


def r2_score(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Coefficient of determination (R^2).

    R^2 = 1 - SS_res / SS_tot
    """
    y_t = _to_flat_array(y_true)
    y_p = _to_flat_array(y_pred)
    ss_res = float(((y_t - y_p) ** 2).sum())
    ss_tot = float(((y_t - y_t.mean()) ** 2).sum())
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot
