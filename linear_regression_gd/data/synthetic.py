"""Synthetic data generators for linear models."""

from __future__ import annotations

from typing import Tuple, Optional

import numpy as np
import pandas as pd


def generate_linear_data(
    n_samples: int = 500,
    n_features: int = 3,
    noise_std: float = 1.0,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Generate y = intercept + X @ coefs + noise.

    Returns X (DataFrame), y (Series) and true_weights (numpy array including intercept).
    """
    rng = np.random.default_rng(random_state)
    X = rng.random(size=(n_samples, n_features))
    intercept = float(rng.uniform(-3.0, 3.0))
    coefs = rng.normal(-2.0, 2.0, size=(n_features,))
    true_weights = np.concatenate(([intercept], coefs))
    noise = rng.normal(scale=noise_std, size=(n_samples,))
    y = intercept + X @ coefs + noise

    df_X = pd.DataFrame(X, columns=[f"x{i+1}" for i in range(n_features)])
    ser_y = pd.Series(y, name="target")
    return df_X, ser_y, true_weights
