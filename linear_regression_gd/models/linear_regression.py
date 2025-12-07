"""Linear regression model implemented with batch gradient descent.

This module defines the `LinearRegressionGD` class which focuses on model
behaviour (fit/predict). It relies on utility modules for validation,
preprocessing, metrics and optimization.
"""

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
    """Multivariate Linear Regression using Batch Gradient Descent.

    This class implements a scikit-learn-like interface with `.fit()` and
    `.predict()` methods. It delegates preprocessing and optimization to
    utility modules so the class remains focused and testable.

    Parameters
    ----------
    learning_rate:
        Step size for gradient descent.
    n_iterations:
        Maximum number of iterations.
    tolerance:
        Early stopping threshold on change in cost.
    verbose:
        If True, prints training progress.

    Attributes
    ----------
    weights_:
        Learned weights including intercept (shape: n_features + 1, ).
    cost_history_:
        History of cost values recorded during training.
    n_features_in_:
        Number of features seen during fit.
    is_fitted_:
        Flag indicating whether the model has been fitted.
    """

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
        """Fit the linear regression model using batch gradient descent.

        Parameters
        ----------
        X:
            Feature matrix (m, n).
        y:
            Target vector (m, ).

        Returns
        -------
        self
        """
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
        """Make predictions using the learned weights.

        Parameters
        ----------
        X:
            Feature matrix (m, n) with the same number of features used in fit.

        Returns
        -------
        Array of predictions shape (m, ).
        """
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
        """Convenience wrapper for MSE metric."""
        return mean_squared_error(y_true, y_pred)
