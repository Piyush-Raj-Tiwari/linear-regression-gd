
from __future__ import annotations

from typing import Optional

import math
import numpy as np
import pandas as pd

from ..data.preprocessing import add_bias, to_numpy_2d
from ..optim.gradient_descent import batch_gradient_descent
from ..utils.validation import validate_xy
from ..metrics.regression import mean_squared_error


class LinearRegressionGD:
    

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        tolerance: float = 1e-6,
        verbose: bool = False,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_iterations <= 0 or not isinstance(n_iterations, int):
            raise ValueError("n_iterations must be a positive integer")
        if tolerance < 0:
            raise ValueError("tolerance must be non-negative")


        self.learning_rate = float(learning_rate)
        self.n_iterations = int(n_iterations)
        self.tolerance = float(tolerance)
        self.verbose = bool(verbose)

        self.weights_: Optional[np.ndarray] = None
        self.cost_history_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None
        self.is_fitted_: bool = False

    def fit(self, X: pd.DataFrame | np.ndarray | pd.Series, y: pd.Series | np.ndarray) -> "LinearRegressionGD":
        
        X_arr = to_numpy_2d(X)
        y_arr = to_numpy_2d(y).reshape(-1)

        validate_xy(X_arr, y_arr)

        m, n = X_arr.shape
        self.n_features_in_ = n

        X_bias = add_bias(X_arr)

        weights, cost_history = batch_gradient_descent(
            X_bias,
            y_arr,
            lr=self.learning_rate,
            n_iters=self.n_iterations,
            tol=self.tolerance,
            verbose=self.verbose,
        )

        self.weights_ = weights
        self.cost_history_ = cost_history
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray | pd.Series) -> np.ndarray:
        
        if not self.is_fitted_ or self.weights_ is None:
            raise RuntimeError("Model is not fitted. Call `fit` first.")

        X_arr = to_numpy_2d(X)

        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Number of features in X ({X_arr.shape[1]}) does not match training data ({self.n_features_in_})."
            )

        X_bias = add_bias(X_arr)
        preds = X_bias @ self.weights_
        return preds

    def mean_squared_error(self, y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
        
        return mean_squared_error(y_true, y_pred)
