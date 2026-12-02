"""Tests for the Linear Regression and Random Forest models."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from src.classical_models import (
    time_series_cv_linear_regression,
    train_linear_regression,
    train_random_forest,
)


SMALL_FOREST_GRID = {
    "max_depth": [1, 3],
    "min_samples_leaf": [5],
}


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


def make_step_data(
    rows: int = 200,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a non-linear target that a single tree split can capture."""
    generator = np.random.default_rng(seed)

    X = generator.uniform(-1, 1, size=(rows, 3))
    y = np.where(X[:, 0] > 0, 1.0, -1.0) + generator.normal(
        scale=0.1,
        size=rows,
    )

    return X, y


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


def test_random_forest_returns_refitted_best_model():
    """The winning candidate should be refitted and ranked first."""
    X, y = make_step_data()

    model, tuning = train_random_forest(
        X,
        y,
        param_grid=SMALL_FOREST_GRID,
        n_splits=3,
        n_estimators=20,
    )

    cv_results = tuning["cv_results"]

    assert isinstance(model, RandomForestRegressor)
    assert tuning["best_params"]["max_depth"] in (1, 3)
    assert model.max_depth == tuning["best_params"]["max_depth"]

    assert len(cv_results) == 2
    assert cv_results["mean_cv_RMSE"].iloc[0] == pytest.approx(
        tuning["best_cv_RMSE"]
    )
    assert cv_results["mean_cv_RMSE"].is_monotonic_increasing

    # The refitted forest has learned the step from all training rows.
    predictions = model.predict(X)
    assert predictions.shape == y.shape
    assert np.corrcoef(predictions, y)[0, 1] > 0.9


def test_random_forest_is_reproducible_with_a_seed():
    """The same seed should produce the same forest."""
    X, y = make_step_data()

    settings = {
        "param_grid": SMALL_FOREST_GRID,
        "n_splits": 3,
        "n_estimators": 20,
        "random_state": 7,
    }

    first, _ = train_random_forest(X, y, **settings)
    second, _ = train_random_forest(X, y, **settings)

    # The trees are identical, but the forest sums their predictions in
    # parallel threads, so the summation order (and the final bit of a
    # float) can vary. A tolerance of 1e-12 still demands the same forest.
    assert first.get_params() == second.get_params()
    assert np.allclose(first.predict(X), second.predict(X), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "bad_grid",
    [
        {},
        {"max_depth": []},
    ],
)
def test_random_forest_rejects_empty_grid(bad_grid):
    """A grid without candidates cannot be searched."""
    X, y = make_step_data()

    with pytest.raises(ValueError, match="at least one value"):
        train_random_forest(X, y, param_grid=bad_grid, n_estimators=5)
