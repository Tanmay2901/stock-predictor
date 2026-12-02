"""
Shared model-evaluation utilities.

Every model is evaluated on the same untouched test period and receives
the same metrics.

Return-scale metrics are the primary measures because next-day return is
the actual prediction target. Reconstructed price metrics are included
only to make results understandable in dollar terms.
"""

from typing import Any

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def _as_valid_1d_array(
    name: str,
    values,
) -> np.ndarray:
    """Convert values into a validated one-dimensional float array."""
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if array.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.isfinite(array).all():
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

    return array


def _validate_equal_lengths(
    **arrays: np.ndarray,
) -> None:
    """Require every supplied array to contain the same number of rows."""
    lengths = {
        name: len(values)
        for name, values in arrays.items()
    }

    if len(set(lengths.values())) != 1:
        raise ValueError(
            "Evaluation arrays must have equal lengths. "
            f"Received: {lengths}"
        )


def regression_metrics(
    y_true,
    y_pred,
) -> dict[str, float]:
    """Calculate RMSE, MAE, and R² for a regression prediction."""
    true_values = _as_valid_1d_array(
        "y_true",
        y_true,
    )

    predicted_values = _as_valid_1d_array(
        "y_pred",
        y_pred,
    )

    _validate_equal_lengths(
        y_true=true_values,
        y_pred=predicted_values,
    )

    if len(true_values) < 2:
        raise ValueError(
            "At least two observations are required for R²."
        )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                true_values,
                predicted_values,
            )
        )
    )

    mae = float(
        mean_absolute_error(
            true_values,
            predicted_values,
        )
    )

    r2 = float(
        r2_score(
            true_values,
            predicted_values,
        )
    )

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


def directional_accuracy(
    y_true_return,
    y_pred_return,
) -> float:
    """Return the percentage of non-flat days with correct direction.

    Positive values represent upward movement, while negative values
    represent downward movement. Predictions of exactly zero represent
    no directional position and will not match an actual non-zero move.
    """
    true_returns = _as_valid_1d_array(
        "y_true_return",
        y_true_return,
    )

    predicted_returns = _as_valid_1d_array(
        "y_pred_return",
        y_pred_return,
    )

    _validate_equal_lengths(
        y_true_return=true_returns,
        y_pred_return=predicted_returns,
    )

    # Exact zero-return market days contain no up/down direction.
    directional_days = true_returns != 0

    if not directional_days.any():
        return 0.0

    true_direction = np.sign(
        true_returns[directional_days]
    )

    predicted_direction = np.sign(
        predicted_returns[directional_days]
    )

    return float(
        np.mean(
            true_direction == predicted_direction
        )
        * 100
    )


def evaluate_model(
    name: str,
    close_test,
    target_close_test,
    y_test_ret,
    pred_ret,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate returns and reconstructed next-day prices.

    Args:
        name: Human-readable model name.
        close_test: Close price available on prediction day t.
        target_close_test: Actual Close on day t+1.
        y_test_ret: Actual return from t to t+1.
        pred_ret: Predicted return from t to t+1.

    Returns:
        A metrics dictionary and reconstructed price predictions.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Model name must be a non-empty string.")

    current_close = _as_valid_1d_array(
        "close_test",
        close_test,
    )

    actual_next_close = _as_valid_1d_array(
        "target_close_test",
        target_close_test,
    )

    actual_returns = _as_valid_1d_array(
        "y_test_ret",
        y_test_ret,
    )

    predicted_returns = _as_valid_1d_array(
        "pred_ret",
        pred_ret,
    )

    _validate_equal_lengths(
        close_test=current_close,
        target_close_test=actual_next_close,
        y_test_ret=actual_returns,
        pred_ret=predicted_returns,
    )

    if (current_close <= 0).any():
        raise ValueError(
            "close_test must contain positive prices."
        )

    if (actual_next_close <= 0).any():
        raise ValueError(
            "target_close_test must contain positive prices."
        )

    reconstructed_price = (
        current_close * (1 + predicted_returns)
    )

    return_metrics = regression_metrics(
        actual_returns,
        predicted_returns,
    )

    price_metrics = regression_metrics(
        actual_next_close,
        reconstructed_price,
    )

    direction = directional_accuracy(
        actual_returns,
        predicted_returns,
    )

    results: dict[str, Any] = {
        "model": name.strip(),
        "return_RMSE": return_metrics["RMSE"],
        "return_MAE": return_metrics["MAE"],
        "return_R2": return_metrics["R2"],
        "price_RMSE": price_metrics["RMSE"],
        "price_MAE": price_metrics["MAE"],
        "price_R2": price_metrics["R2"],
        "directional_accuracy_pct": direction,
    }

    return results, reconstructed_price


def naive_persistence_baseline(
    close_test,
    target_close_test,
) -> tuple[dict[str, Any], np.ndarray]:
    """Predict tomorrow's Close as today's Close.

    This is equivalent to predicting a zero next-day return.
    """
    current_close = _as_valid_1d_array(
        "close_test",
        close_test,
    )

    actual_next_close = _as_valid_1d_array(
        "target_close_test",
        target_close_test,
    )

    _validate_equal_lengths(
        close_test=current_close,
        target_close_test=actual_next_close,
    )

    actual_returns = (
        actual_next_close / current_close
    ) - 1

    predicted_returns = np.zeros_like(
        current_close,
        dtype=float,
    )

    return evaluate_model(
        name="Naive Persistence",
        close_test=current_close,
        target_close_test=actual_next_close,
        y_test_ret=actual_returns,
        pred_ret=predicted_returns,
    )
