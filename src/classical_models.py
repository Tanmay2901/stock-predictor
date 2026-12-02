"""
Classical regression models.

Milestone 6 implements Linear Regression. Milestone 7 implements a tuned
Random Forest.

Linear Regression is the first learned baseline because it is fast,
interpretable, and capable of using all engineered features at once.

Random Forest is a non-linear ensemble of decision trees. It can capture
feature interactions that Linear Regression cannot, but it overfits more
easily, so its hyperparameters are tuned with time-series cross-validation
on the training partition only.

Both models predict the real (unscaled) next-day return.
"""

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Daily returns contain far more noise than signal, so the grid favors
# shallow trees and large leaves, which average many days together.
DEFAULT_RF_PARAM_GRID: dict[str, list[Any]] = {
    "max_depth": [3, 5, 8],
    "min_samples_leaf": [20, 50],
    "max_features": ["sqrt", 0.5],
}


def _validate_training_arrays(
    X_train: Any,
    y_train: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate that the training arrays are of the correct type and shape."""
    X_array = np.asarray(X_train, dtype=float)
    y_array = np.asarray(y_train, dtype=float)

    if X_array.ndim != 2:
        raise ValueError(
            f"X_train must be a 2D array, got {X_array.ndim}D array instead.")
    if y_array.ndim != 1:
        raise ValueError(
            f"y_train must be a 1D array, got {y_array.ndim}D array instead.")
    if X_array.shape[0] != y_array.shape[0]:
        raise ValueError(
            "X_train and y_train must have the same number of rows; "
            f"got {X_array.shape[0]} and {y_array.shape[0]}."
        )

    return X_array, y_array


def _validate_n_splits(
    n_splits: int,
    n_samples: int,
) -> None:
    """Require a usable number of time-series cross-validation folds."""
    if isinstance(n_splits, bool) or not isinstance(n_splits, int):
        raise TypeError("n_splits must be an integer.")

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    if n_samples <= n_splits:
        raise ValueError(
            f"n_splits={n_splits} needs more than {n_splits} training rows; "
            f"got {n_samples}."
        )


def train_linear_regression(
    X_train: Any,
    y_train: Any,
) -> LinearRegression:
    """Fit an ordinary least-squares model to next-day returns.

    The features are expected to be scaled already, using training-only
    statistics (see ``split.scale_features``). Scaling does not change
    Linear Regression's predictions, but it places every coefficient on
    the same scale, so their magnitudes can be compared.

    Args:
        X_train: Two-dimensional training features.
        y_train: One-dimensional next-day returns.

    Returns:
        A fitted ``LinearRegression`` model.
    """
    X_array, y_array = _validate_training_arrays(X_train, y_train)

    model = LinearRegression()
    model.fit(X_array, y_array)

    return model


def time_series_cv_linear_regression(
    X_train: Any,
    y_train: Any,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Estimate Linear Regression error with expanding-window validation.

    ``TimeSeriesSplit`` always trains on an earlier block and validates
    on the block that immediately follows it, so no fold looks into its
    own future.

    The scaler lives inside a ``Pipeline``. It is therefore refitted on
    each fold's training rows only, and validation statistics never leak
    into the scaling step. Pass UNSCALED features to this function.

    Args:
        X_train: Unscaled features from the outer training partition.
        y_train: Next-day returns from the outer training partition.
        n_splits: Number of chronological validation folds.

    Returns:
        A dictionary containing the RMSE of every fold, their mean, and
        their standard deviation.
    """
    X_array, y_array = _validate_training_arrays(X_train, y_train)
    _validate_n_splits(n_splits, len(y_array))

    splitter = TimeSeriesSplit(n_splits=n_splits)
    fold_rmse: list[float] = []

    for fit_rows, validation_rows in splitter.split(X_array):
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        )

        pipeline.fit(X_array[fit_rows], y_array[fit_rows])
        predictions = pipeline.predict(X_array[validation_rows])

        fold_rmse.append(
            float(
                np.sqrt(
                    mean_squared_error(
                        y_array[validation_rows],
                        predictions,
                    )
                )
            )
        )

    return {
        "fold_RMSE": fold_rmse,
        "mean_RMSE": float(np.mean(fold_rmse)),
        "std_RMSE": float(np.std(fold_rmse)),
    }


def train_random_forest(
    X_train: Any,
    y_train: Any,
    param_grid: Mapping[str, Sequence[Any]] | None = None,
    n_splits: int = 5,
    n_estimators: int = 300,
    random_state: int = 42,
) -> tuple[RandomForestRegressor, dict[str, Any]]:
    """Tune a Random Forest with time-series CV, then refit the winner.

    Every candidate in the grid is scored with the same expanding-window
    folds used for Linear Regression, so their cross-validation RMSEs are
    directly comparable. The best candidate is then refitted on the whole
    training partition.

    Trees split on thresholds, so feature scaling has no effect on them.
    Unscaled features can be supplied directly.

    Args:
        X_train: Training features.
        y_train: Next-day returns.
        param_grid: Hyperparameter grid. ``DEFAULT_RF_PARAM_GRID`` is used
            when omitted.
        n_splits: Number of chronological validation folds.
        n_estimators: Number of trees in every candidate forest.
        random_state: Seed that makes the forest reproducible.

    Returns:
        The refitted best ``RandomForestRegressor`` and a tuning summary
        containing ``best_params``, ``best_cv_RMSE``, and ``cv_results``
        (one row per candidate, best first).
    """
    X_array, y_array = _validate_training_arrays(X_train, y_train)
    _validate_n_splits(n_splits, len(y_array))

    grid = {
        name: list(values)
        for name, values in (
            DEFAULT_RF_PARAM_GRID if param_grid is None else param_grid
        ).items()
    }

    if not grid or any(len(values) == 0 for values in grid.values()):
        raise ValueError(
            "param_grid must contain at least one value per parameter.")

    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int):
        raise TypeError("n_estimators must be an integer.")

    if n_estimators < 1:
        raise ValueError("n_estimators must be at least 1.")

    # The forest parallelises its own trees with threads. The search runs
    # its candidates one after another, which avoids nested parallelism.
    forest = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )

    search = GridSearchCV(
        estimator=forest,
        param_grid=grid,
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=n_splits),
        refit=True,
    )

    search.fit(X_array, y_array)

    raw_results = pd.DataFrame(search.cv_results_)
    parameter_columns = [f"param_{name}" for name in grid]

    cv_results = raw_results[parameter_columns].copy()
    cv_results.columns = list(grid)
    cv_results["mean_cv_RMSE"] = -raw_results["mean_test_score"]
    cv_results["std_cv_RMSE"] = raw_results["std_test_score"]
    cv_results["rank"] = raw_results["rank_test_score"]

    cv_results = cv_results.sort_values(
        ["rank", "mean_cv_RMSE"],
        kind="stable",
    ).reset_index(drop=True)

    tuning = {
        "best_params": dict(search.best_params_),
        "best_cv_RMSE": float(-search.best_score_),
        "cv_results": cv_results,
    }

    return search.best_estimator_, tuning
