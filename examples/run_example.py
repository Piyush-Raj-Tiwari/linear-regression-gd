"""Example script demonstrating usage of the package."""

from __future__ import annotations

import numpy as np

from linear_regression_gd import LinearRegressionGD
from linear_regression_gd.data.synthetic import generate_linear_data
from linear_regression_gd.data.preprocessing import train_test_split

def main() -> None:
    X, y, true_w = generate_linear_data(n_samples=1000, n_features=16, noise_std=1.0, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegressionGD(learning_rate=0.05, n_iterations=20000, tolerance=1e-8, verbose=True)
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_mse = model.mean_squared_error(y_train, y_pred_train)
    test_mse = model.mean_squared_error(y_test, y_pred_test)

    print("True weights (incl. intercept):", np.round(true_w, 4))
    print("Learned weights (incl. intercept):", np.round(model.weights_, 4))
    print(f"Train MSE: {train_mse:.6f}")
    print(f"Test MSE:  {test_mse:.6f}")

if __name__ == "__main__":
    main()
