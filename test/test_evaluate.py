"""Tests for shared evaluation metrics, baselines, and plots."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    build_results_table,
    directional_accuracy,
    evaluate_model,
    historical_mean_baseline,
    naive_persistence_baseline,
    plot_feature_importance,
    plot_model_comparison,
    plot_price_predictions,
    plot_return_scatter,
    plot_training_history,
    regression_metrics,
)


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Up, down, up, down: half of the next-day moves are upward.
CLOSE = np.array([100.0, 102.0, 101.0, 104.0])
NEXT_CLOSE = np.array([102.0, 101.0, 104.0, 103.0])


def assert_png(path) -> None:
    """The file should exist and start with the PNG signature."""
    assert path.is_file()
    assert path.read_bytes()[:8] == PNG_SIGNATURE


def make_result(model: str, return_rmse: float) -> dict:
    """Create one metrics row in the shape evaluate_model returns."""
    return {
        "model": model,
        "return_RMSE": return_rmse,
        "return_MAE": return_rmse * 0.8,
        "return_R2": -0.01,
        "price_RMSE": 2.5,
        "price_MAE": 2.0,
        "price_R2": 0.98,
        "directional_accuracy_pct": 51.0,
    }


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


def test_historical_mean_baseline_scores_the_share_of_up_days():
    """A positive mean predicts "up" daily, so accuracy = share of up days."""
    results, prices = historical_mean_baseline(
        CLOSE,
        NEXT_CLOSE,
        train_mean_return=0.001,
    )

    assert results["model"] == "Historical Mean"
    assert np.allclose(prices, CLOSE * 1.001)
    assert results["directional_accuracy_pct"] == pytest.approx(50.0)


def test_historical_mean_baseline_rejects_non_finite_mean():
    """The training mean must be a real number."""
    with pytest.raises(ValueError, match="finite"):
        historical_mean_baseline(CLOSE, NEXT_CLOSE, train_mean_return=np.nan)


def test_build_results_table_compares_rmse_with_the_reference():
    """Relative RMSE should be measured against Naive Persistence."""
    table = build_results_table(
        [
            make_result("Naive Persistence", 0.020),
            make_result("Better Model", 0.019),
        ]
    )

    assert table["model"].tolist() == ["Naive Persistence", "Better Model"]
    assert table["return_RMSE_vs_reference_pct"].tolist() == pytest.approx(
        [0.0, -5.0]
    )


def test_build_results_table_rejects_duplicate_models():
    """Each model may appear only once in the comparison."""
    with pytest.raises(ValueError, match="Duplicate"):
        build_results_table(
            [
                make_result("Same", 0.02),
                make_result("Same", 0.03),
            ]
        )


def test_plot_functions_write_png_files(tmp_path):
    """Every chart should be saved as a PNG, creating folders as needed."""
    generator = np.random.default_rng(0)
    days = 30

    dates = pd.bdate_range("2024-01-02", periods=days)
    actual_returns = generator.normal(scale=0.01, size=days)
    actual_close = 100 * np.cumprod(1 + actual_returns)

    return_predictions = {
        name: generator.normal(scale=0.002, size=days)
        for name in ("Linear Regression", "Random Forest", "LSTM")
    }
    price_predictions = {
        name: actual_close * (1 + values)
        for name, values in return_predictions.items()
    }

    results = build_results_table(
        [
            make_result("Naive Persistence", 0.0136),
            make_result("Linear Regression", 0.0139),
            make_result("LSTM", 0.0137),
        ]
    )

    paths = [
        plot_model_comparison(results, tmp_path / "comparison.png"),
        plot_price_predictions(
            dates,
            actual_close,
            price_predictions,
            tmp_path / "nested" / "prices.png",
            last_n=20,
        ),
        plot_return_scatter(
            actual_returns,
            return_predictions,
            tmp_path / "scatter.png",
        ),
        plot_feature_importance(
            [f"feature_{number}" for number in range(5)],
            [0.1, 0.4, 0.2, 0.2, 0.1],
            tmp_path / "importance.png",
            top_n=3,
        ),
        plot_training_history(
            {
                "train_loss": [1.0, 0.9, 0.8],
                "val_loss": [1.1, 1.0, 1.05],
                "best_epoch": 2,
            },
            tmp_path / "history.png",
        ),
    ]

    for path in paths:
        assert_png(path)


def test_plot_price_predictions_rejects_misaligned_predictions(tmp_path):
    """Each prediction series must cover every plotted day."""
    dates = pd.bdate_range("2024-01-02", periods=10)
    actual = np.linspace(100, 110, 10)

    with pytest.raises(ValueError, match="expected 10"):
        plot_price_predictions(
            dates,
            actual,
            {"LSTM": actual[:-1]},
            tmp_path / "prices.png",
        )
