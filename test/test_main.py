"""End-to-end test of the complete pipeline on synthetic prices."""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from src.main import format_results, run_pipeline


EXPECTED_MODELS = [
    "Naive Persistence",
    "Historical Mean",
    "Linear Regression",
    "Random Forest",
    "LSTM",
]


def write_synthetic_prices(path, rows: int = 320, seed: int = 0) -> None:
    """Write a random-walk OHLCV file in the format get_data.py saves."""
    generator = np.random.default_rng(seed)

    dates = pd.bdate_range("2020-01-02", periods=rows)
    close = 100 * np.cumprod(1 + generator.normal(0.0005, 0.015, size=rows))
    open_price = close * (1 + generator.normal(0, 0.003, size=rows))

    pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Adj Close": close * 0.98,
            "Close": close,
            "High": np.maximum(open_price, close) * 1.01,
            "Low": np.minimum(open_price, close) * 0.99,
            "Open": open_price,
            "Volume": generator.integers(1_000_000, 2_000_000, size=rows),
        }
    ).to_csv(path, index=False)


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    """Run the quick pipeline once and share its outputs."""
    folder = tmp_path_factory.mktemp("pipeline")
    data_file = folder / "prices.csv"
    output_dir = folder / "outputs"

    write_synthetic_prices(data_file)

    results = run_pipeline(
        data_path=data_file,
        output_dir=output_dir,
        quick=True,
        verbose=False,
    )

    return results, output_dir


def test_pipeline_scores_every_model(pipeline_run):
    """Baselines and all three models should be compared."""
    results, _ = pipeline_run

    assert results["model"].tolist() == EXPECTED_MODELS
    assert np.isfinite(results.select_dtypes("number").to_numpy()).all()


def test_pipeline_writes_every_output(pipeline_run):
    """Tables, plots, and models should all be saved."""
    _, output_dir = pipeline_run

    expected_files = [
        "results.csv",
        "predictions.csv",
        "rf_tuning.csv",
        "lstm_tuning.csv",
        "run_summary.json",
        "plots/model_comparison.png",
        "plots/price_predictions.png",
        "plots/return_scatter.png",
        "plots/feature_importance.png",
        "plots/lstm_training.png",
        "models/linear_regression.joblib",
        "models/random_forest.joblib",
        "models/lstm.joblib",
    ]

    missing = [
        name for name in expected_files if not (output_dir / name).is_file()
    ]

    assert not missing


def test_predictions_cover_only_the_test_period(pipeline_run):
    """Every prediction must come after training and target a later day."""
    _, output_dir = pipeline_run

    predictions = pd.read_csv(
        output_dir / "predictions.csv",
        parse_dates=["date", "target_date"],
    )
    summary = json.loads(
        (output_dir / "run_summary.json").read_text(encoding="utf-8")
    )

    assert len(predictions) == summary["split"]["testing_rows"]
    assert predictions["date"].min() > pd.Timestamp(
        summary["split"]["train_end_date"]
    )
    assert (predictions["target_date"] > predictions["date"]).all()
    assert np.allclose(
        predictions["actual_return"],
        predictions["actual_next_close"] / predictions["close"] - 1,
    )

    for model in ("linear_regression", "random_forest", "lstm"):
        assert np.allclose(
            predictions[f"{model}_pred_close"],
            predictions["close"] * (1 + predictions[f"{model}_pred_return"]),
        )


def test_format_results_lists_every_model(pipeline_run):
    """The console table should name each model and compare with naive."""
    results, _ = pipeline_run

    text = format_results(results)

    for model in EXPECTED_MODELS:
        assert model in text

    assert "RMSE vs naive" in text
