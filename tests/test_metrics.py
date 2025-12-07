"""Simple tests for regression metrics.

Run with pytest: `pytest tests/test_metrics.py`
"""

from linear_regression_gd.metrics.regression import mean_squared_error, r2_score

def test_mse_simple():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 3.0]
    assert mean_squared_error(y_true, y_pred) == 0.0

def test_r2_perfect():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 3.0]
    assert r2_score(y_true, y_pred) == 1.0
