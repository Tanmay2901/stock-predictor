"""Tests for shared evaluation metrics and the naive baseline."""

import numpy as np
import pytest

from src.evaluate import (
    directional_accuracy,
    evaluate_model,
    naive_persistence_baseline,
    regression_metrics,
)


# Up, down, up, down: half of the next-day moves are upward.
CLOSE = np.array([100.0, 102.0, 101.0, 104.0])
NEXT_CLOSE = np.array([102.0, 101.0, 104.0, 103.0])


def test_regression_metrics_for_a_perfect_prediction():
    """Identical arrays should have zero error and R² of one."""
    values = np.array([0.01, -0.02, 0.03, 0.0])

    metrics = regression_metrics(values, values)

    assert metrics["RMSE"] == 0
    assert metrics["MAE"] == 0
    assert metrics["R2"] == 1


def test_regression_metrics_match_hand_calculation():
    """Errors of 0, 0, and 2 give known RMSE, MAE, and R² values."""
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])

    assert metrics["RMSE"] == pytest.approx(np.sqrt(4 / 3))
    assert metrics["MAE"] == pytest.approx(2 / 3)
    assert metrics["R2"] == pytest.approx(-1.0)


def test_directional_accuracy_ignores_flat_days():
    """Days with an exactly zero actual return have no direction."""
    actual = [0.01, -0.02, 0.0, 0.03]
    predicted = [0.005, 0.01, -0.5, 0.02]

    # Scored days: right, wrong, right.
    assert directional_accuracy(actual, predicted) == pytest.approx(200 / 3)


def test_directional_accuracy_treats_zero_predictions_as_no_call():
    """Predicting exactly zero never matches an up or down move."""
    assert directional_accuracy([0.01, -0.01], [0.0, 0.0]) == 0.0


def test_evaluate_model_reconstructs_next_day_prices():
    """Predicted prices should equal today's close times (1 + return)."""
    actual_returns = NEXT_CLOSE / CLOSE - 1
    predicted_returns = np.array([0.01, -0.02, 0.0, -0.01])

    results, prices = evaluate_model(
        "Example",
        CLOSE,
        NEXT_CLOSE,
        actual_returns,
        predicted_returns,
    )

    assert np.allclose(prices, CLOSE * (1 + predicted_returns))
    assert results["model"] == "Example"
    # Right, right, no call, right.
    assert results["directional_accuracy_pct"] == pytest.approx(75.0)


@pytest.mark.parametrize(
    ("predicted", "message"),
    [
        ([0.01, 0.0, 0.0], "equal lengths"),
        ([0.01, np.nan, 0.0, 0.0], "NaN or infinite"),
    ],
)
def test_evaluate_model_rejects_invalid_predictions(predicted, message):
    """Mismatched or non-finite predictions should be rejected."""
    with pytest.raises(ValueError, match=message):
        evaluate_model(
            "Broken",
            CLOSE,
            NEXT_CLOSE,
            NEXT_CLOSE / CLOSE - 1,
            predicted,
        )


def test_naive_baseline_predicts_today_close():
    """Naive Persistence predicts no change and makes no up/down call."""
    results, prices = naive_persistence_baseline(CLOSE, NEXT_CLOSE)

    assert results["model"] == "Naive Persistence"
    assert np.allclose(prices, CLOSE)
    assert results["directional_accuracy_pct"] == 0.0
