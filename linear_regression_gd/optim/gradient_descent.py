"""Gradient descent optimizers.

   Currently includes a simple batch gradient descent implementation.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import math


def compute_cost(X_bias: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    m = y.shape[0]
    preds = X_bias @ weights
    errors = preds - y
    return float((errors @ errors) / (2.0 * m))


def batch_gradient_descent(
    X_bias: np.ndarray,
    y: np.ndarray,
    lr: float = 0.01,
    n_iters: int = 1000,
    tol: float = 1e-6,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run batch gradient descent and return (weights, cost_history).

    Parameters
    ----------
    X_bias
        Feature matrix with bias column (m, n+1).
    y
        Target vector shape (m, ).
    lr
        Learning rate.
    n_iters
        Maximum iterations.
    tol
        Early stopping on absolute cost change.
    verbose
        If True, prints progress.
    """
    m, n_plus_1 = X_bias.shape
    weights = np.zeros((n_plus_1,), dtype=np.float64)
    cost_history = np.zeros((n_iters,), dtype=np.float64)

    prev_cost = math.inf
    for i in range(n_iters):
        preds = X_bias @ weights
        errors = preds - y
        grad = (X_bias.T @ errors) / float(m)
        weights = weights - lr * grad
        cost = compute_cost(X_bias, y, weights)
        cost_history[i] = cost

        if verbose and (i % max(1, n_iters // 10) == 0 or i == n_iters - 1):
            print(f"Iteration {i+1}/{n_iters} | cost: {cost:.6f}")

        if abs(prev_cost - cost) <= tol:
            cost_history = cost_history[: i + 1]
            if verbose:
                print("Early stopping: cost change <= tol")
            break
        prev_cost = cost

    return weights, cost_history
