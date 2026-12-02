"""
Milestone 6 integration check.

This script runs the complete pipeline through Linear Regression:

raw data
    -> cleaning
    -> feature engineering
    -> chronological split
    -> training-only feature scaling
    -> naive baseline
    -> Linear Regression
    -> evaluation
    -> model persistence
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.classical_models import (
    time_series_cv_linear_regression,
    train_linear_regression,
)
from src.data_loader import load_raw_prices
from src.evaluate import (
    evaluate_model,
    naive_persistence_baseline,
)
from src.features import (
    build_features,
    get_feature_columns,
)
from src.split import (
    scale_features,
    time_split,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
MODEL_PATH = MODEL_DIR / "linear_regression.joblib"


def print_results(
    results: dict[str, Any],
) -> None:
    """Print one model's metrics consistently."""
    print(f"\n{results['model']}")
    print("-" * len(results["model"]))

    print(
        "Return RMSE:",
        f"{results['return_RMSE']:.8f}",
    )

    print(
        "Return MAE:",
        f"{results['return_MAE']:.8f}",
    )

    print(
        "Return R²:",
        f"{results['return_R2']:.6f}",
    )

    print(
        "Price RMSE:",
        f"${results['price_RMSE']:.4f}",
    )

    print(
        "Price MAE:",
        f"${results['price_MAE']:.4f}",
    )

    print(
        "Price R²:",
        f"{results['price_R2']:.6f}",
    )

    print(
        "Directional accuracy:",
        f"{results['directional_accuracy_pct']:.2f}%",
    )


def main() -> None:
    """Run and verify the complete Milestone 6 pipeline."""
    raw = load_raw_prices()
    features = build_features(raw)
    feature_columns = get_feature_columns(features)

    split_data = time_split(
        features,
        feature_columns,
        test_size=0.15,
    )

    # Cross-validation uses the outer training partition only.
    cv_results = time_series_cv_linear_regression(
        split_data["X_train"],
        split_data["y_train_ret"],
        n_splits=5,
    )

    # The final scaler learns from the complete outer training partition.
    X_train_scaled, X_test_scaled, feature_scaler = (
        scale_features(
            split_data["X_train"],
            split_data["X_test"],
        )
    )

    # Naive prediction: tomorrow's Close equals today's Close.
    naive_results, _ = naive_persistence_baseline(
        split_data["close_test"],
        split_data["target_close_test"],
    )

    # Linear Regression predicts real, unscaled returns.
    linear_model = train_linear_regression(
        X_train_scaled,
        split_data["y_train_ret"],
    )

    predicted_returns = linear_model.predict(
        X_test_scaled
    )

    linear_results, _ = evaluate_model(
        name="Linear Regression",
        close_test=split_data["close_test"],
        target_close_test=split_data["target_close_test"],
        y_test_ret=split_data["y_test_ret"],
        pred_ret=predicted_returns,
    )

    print("Milestone 6 — Linear Regression")
    print("================================")
    print("Training rows:", len(split_data["X_train"]))
    print("Testing rows:", len(split_data["X_test"]))
    print("Features:", len(feature_columns))
    print("Train end date:", split_data["train_end_date"])
    print("Test start date:", split_data["test_start_date"])

    print("\nTime-series cross-validation")
    print("----------------------------")

    for number, rmse in enumerate(
        cv_results["fold_RMSE"],
        start=1,
    ):
        print(
            f"Fold {number} RMSE:",
            f"{rmse:.8f}",
        )

    print(
        "Mean CV RMSE:",
        f"{cv_results['mean_RMSE']:.8f}",
    )

    print(
        "CV RMSE standard deviation:",
        f"{cv_results['std_RMSE']:.8f}",
    )

    print_results(naive_results)
    print_results(linear_results)

    coefficient_table = pd.DataFrame(
        {
            "feature": feature_columns,
            "coefficient": linear_model.coef_,
        }
    )

    coefficient_table["absolute_coefficient"] = (
        coefficient_table["coefficient"].abs()
    )

    coefficient_table = coefficient_table.sort_values(
        "absolute_coefficient",
        ascending=False,
    )

    print("\nLargest absolute coefficients")
    print("-----------------------------")
    print(
        coefficient_table[
            ["feature", "coefficient"]
        ].head(10).to_string(index=False)
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_bundle = {
        "model": linear_model,
        "feature_scaler": feature_scaler,
        "feature_columns": feature_columns,
        "target": "target_return_1d",
        "prediction_timing": "after_market_close",
        "train_end_date": split_data["train_end_date"],
        "test_start_date": split_data["test_start_date"],
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH,
    )

    print("\nSaved model bundle:", MODEL_PATH)
    print(
        "All predicted returns finite:",
        bool(np.isfinite(predicted_returns).all()),
    )


if __name__ == "__main__":
    main()