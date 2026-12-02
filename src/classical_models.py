"""
Classical regression models.

Milestone 6 implements Linear Regression. Random Forest remains an
explicit stub until Milestone 7.

Linear Regression is the first learned baseline because it is fast,
interpretable, and capable of using all engineered features at once.
"""

from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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


def train_random_forest(X_train, y_train):
    """Train and tune a Random Forest model.

    The complete implementation will be added in Milestone 7.
    """
    raise NotImplementedError("Milestone 7")
