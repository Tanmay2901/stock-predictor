"""Tests for the Linear Regression model."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from src.classical_models import (
    time_series_cv_linear_regression,
    train_linear_regression,
)


def make_linear_data(
    rows: int = 120,
    noise: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create features with a known linear relationship to the target."""
    generator = np.random.default_rng(seed)

    X = generator.normal(size=(rows, 3))
    coefficients = np.array([0.5, -0.25, 0.1])
    y = X @ coefficients + 0.02 + generator.normal(scale=noise, size=rows)

    return X, y, coefficients


def test_linear_regression_recovers_known_coefficients():
    """Noise-free linear data should be fitted exactly."""
    X, y, coefficients = make_linear_data()

    model = train_linear_regression(X, y)

    assert isinstance(model, LinearRegression)
    assert np.allclose(model.coef_, coefficients)
    assert model.intercept_ == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("X", "y", "message"),
    [
        (np.ones(10), np.ones(10), "X_train must be a 2D array"),
        (np.ones((10, 2)), np.ones((10, 1)), "y_train must be a 1D array"),
        (np.ones((10, 2)), np.ones(9), "same number of rows"),
    ],
)
def test_linear_regression_rejects_invalid_shapes(X, y, message):
    """Malformed training arrays should produce clear errors."""
    with pytest.raises(ValueError, match=message):
        train_linear_regression(X, y)


def test_time_series_cv_reports_one_rmse_per_fold():
    """Cross-validation should return each fold plus summary statistics."""
    X, y, _ = make_linear_data(noise=0.05)

    result = time_series_cv_linear_regression(X, y, n_splits=4)

    assert len(result["fold_RMSE"]) == 4
    assert all(rmse > 0 for rmse in result["fold_RMSE"])
    assert result["mean_RMSE"] == pytest.approx(np.mean(result["fold_RMSE"]))
    assert result["std_RMSE"] == pytest.approx(np.std(result["fold_RMSE"]))


def test_time_series_cv_never_trains_on_future_rows():
    """Changing the final block must leave every earlier fold untouched."""
    X, y, _ = make_linear_data(noise=0.05)

    original = time_series_cv_linear_regression(X, y, n_splits=4)

    *_, (_, final_block) = TimeSeriesSplit(n_splits=4).split(X)
    changed_y = y.copy()
    changed_y[final_block] += 10

    changed = time_series_cv_linear_regression(X, changed_y, n_splits=4)

    assert np.allclose(original["fold_RMSE"][:-1], changed["fold_RMSE"][:-1])
    assert changed["fold_RMSE"][-1] > original["fold_RMSE"][-1]


@pytest.mark.parametrize(
    ("n_splits", "error", "message"),
    [
        (1, ValueError, "at least 2"),
        (2.5, TypeError, "must be an integer"),
        (True, TypeError, "must be an integer"),
        (500, ValueError, "needs more than"),
    ],
)
def test_time_series_cv_rejects_invalid_n_splits(n_splits, error, message):
    """The fold count must be a usable integer."""
    X, y, _ = make_linear_data()

    with pytest.raises(error, match=message):
        time_series_cv_linear_regression(X, y, n_splits=n_splits)
