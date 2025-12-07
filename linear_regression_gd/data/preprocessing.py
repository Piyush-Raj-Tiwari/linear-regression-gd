"""Preprocessing helpers: conversions, adding bias, train-test split, scaling."""

from __future__ import annotations

from typing import Tuple, Optional

import numpy as np
import pandas as pd


def to_numpy_2d(X: pd.DataFrame | pd.Series | np.ndarray) -> np.ndarray:
    """Convert array-like or pandas objects to 2D numpy array of floats.

    Ensures a 2D shape (n_samples, n_features).
    """
    if isinstance(X, pd.Series):
        arr = X.to_numpy().reshape(-1, 1)
    elif isinstance(X, pd.DataFrame):
        arr = X.to_numpy()
    elif isinstance(X, np.ndarray):
        arr = X
    else:
        arr = np.asarray(X)

    arr = np.asarray(arr, dtype=np.float64)

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def add_bias(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones for the bias/intercept term.

    Input X shape: (m, n) -> Output shape: (m, n + 1)
    """
    m = X.shape[0]
    ones = np.ones((m, 1), dtype=np.float64)
    return np.hstack([ones, X])


def train_test_split(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    test_size: float = 0.2,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Simple train/test split without sklearn dependency.

    Returns X_train, X_test, y_train, y_test as pandas structures (DataFrame/Series).
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1")


    X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
    y_ser = pd.Series(y) if not isinstance(y, pd.Series) else y.copy()

    m = X_df.shape[0]
    rng = np.random.default_rng(random_state)
    indices = np.arange(m)
    rng.shuffle(indices)

    split = int(m * (1.0 - test_size))
    train_idx = indices[:split]
    test_idx = indices[split:]

    return (
        X_df.iloc[train_idx].reset_index(drop=True),
        X_df.iloc[test_idx].reset_index(drop=True),
        y_ser.iloc[train_idx].reset_index(drop=True),
        y_ser.iloc[test_idx].reset_index(drop=True),
    )
