"""
main.py

The pipeline conductor: import the project's modules and call them
in the correct order.

    raw CSV -> cleaning -> features -> chronological split
        -> baselines (Naive Persistence, Historical Mean)
        -> Linear Regression (time-series CV, then a final fit)
        -> Random Forest (tuned with time-series CV)
        -> LSTM (tuned on a chronological validation block)
        -> identical evaluation on the untouched test period
        -> results table, predictions, plots, and saved models

Run from the project root:

    python -m src.main            # full run (about two minutes on a laptop)
    python -m src.main --quick    # tiny grids, for a fast smoke test
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

if __package__ in (None, ""):
    # Allow ``python src/main.py`` as well as ``python -m src.main``.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The imports below must follow the path set-up above.
# pylint: disable=wrong-import-position
import joblib
import numpy as np
import pandas as pd

from src.classical_models import (
    time_series_cv_linear_regression,
    train_linear_regression,
    train_random_forest,
)
from src.data_loader import DEFAULT_DATA_FILE, load_raw_prices
from src.evaluate import (
    build_results_table,
    evaluate_model,
    historical_mean_baseline,
    naive_persistence_baseline,
    plot_feature_importance,
    plot_model_comparison,
    plot_price_predictions,
    plot_return_scatter,
    plot_training_history,
)
from src.features import build_features, get_feature_columns
from src.lstm_model import (
    predict_lstm,
    save_lstm_bundle,
    train_lstm_with_tuning,
)
from src.split import scale_features, time_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class PipelineSettings:
    """Tuning budget for one pipeline run."""

    cv_splits: int
    rf_param_grid: Mapping[str, Sequence[Any]] | None
    rf_estimators: int
    lstm_param_grid: Mapping[str, Sequence[Any]] | None
    lstm_max_epochs: int
    lstm_patience: int


# ``None`` grids select each module's default grid.
FULL_SETTINGS = PipelineSettings(
    cv_splits=5,
    rf_param_grid=None,
    rf_estimators=300,
    lstm_param_grid=None,
    lstm_max_epochs=100,
    lstm_patience=10,
)

QUICK_SETTINGS = PipelineSettings(
    cv_splits=3,
    rf_param_grid={
        "max_depth": [3],
        "min_samples_leaf": [20],
        "max_features": ["sqrt"],
    },
    rf_estimators=50,
    lstm_param_grid={
        "lookback": [5],
        "hidden_size": [8],
        "dropout": [0.0],
        "learning_rate": [0.005],
    },
    lstm_max_epochs=5,
    lstm_patience=2,
)


def _slug(name: str) -> str:
    """Turn a model name into a column-friendly identifier."""
    return name.strip().lower().replace(" ", "_")


def _json_default(value: Any) -> Any:
    """Convert NumPy, pandas, and path objects for ``json.dumps``."""
    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(f"Cannot serialise {type(value).__name__} to JSON.")


def format_results(results: pd.DataFrame) -> str:
    """Render the comparison table for the console."""
    table = pd.DataFrame(
        {
            "Model": results["model"],
            "Return RMSE": results["return_RMSE"].map("{:.6f}".format),
            "Return MAE": results["return_MAE"].map("{:.6f}".format),
            "Return R²": results["return_R2"].map("{:.4f}".format),
            "Price RMSE": results["price_RMSE"].map("${:.2f}".format),
            "Price MAE": results["price_MAE"].map("${:.2f}".format),
            "Direction": results["directional_accuracy_pct"].map(
                "{:.1f}%".format
            ),
        }
    )

    if "return_RMSE_vs_reference_pct" in results.columns:
        table["RMSE vs naive"] = results["return_RMSE_vs_reference_pct"].map(
            "{:+.2f}%".format
        )

    return table.to_string(index=False)


def run_pipeline(
    data_path: Path | str = DEFAULT_DATA_FILE,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.15,
    quick: bool = False,
    random_state: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the complete stock-prediction pipeline and save its outputs.

    Args:
        data_path: OHLCV CSV produced by ``get_data.py``.
        output_dir: Folder for results, plots, and saved models.
        test_size: Share of feature rows reserved for the final test.
        quick: Use tiny tuning grids for a fast smoke run.
        random_state: Seed for every stochastic model.
        verbose: Print progress and the final table.

    Returns:
        The model comparison table (also saved as ``results.csv``).
    """
    log: Callable[..., None] = print if verbose else (lambda *_, **__: None)
    settings = QUICK_SETTINGS if quick else FULL_SETTINGS

    output_path = Path(output_dir)
    plot_dir = output_path / "plots"
    model_dir = output_path / "models"

    started = time.perf_counter()

    # 1. Data: load, engineer features, and split once by date.
    raw = load_raw_prices(Path(data_path))
    features = build_features(raw)
    feature_columns = get_feature_columns(features)
    split = time_split(features, feature_columns, test_size=test_size)

    X_train, X_test = split["X_train"], split["X_test"]
    y_train, y_test = split["y_train_ret"], split["y_test_ret"]
    close_test = split["close_test"]
    target_close_test = split["target_close_test"]

    # Row t predicts day t+1, the next trading day in the cleaned data.
    next_trading_day = pd.Series(raw.index[1:], index=raw.index[:-1])
    target_dates = pd.DatetimeIndex(
        next_trading_day.loc[split["test_index"]].to_numpy()
    )

    log("Stock predictor pipeline" + (" (quick mode)" if quick else ""))
    log("=" * 40)
    log(f"Data: {len(raw)} trading days, "
        f"{raw.index.min().date()} -> {raw.index.max().date()}")
    log(f"Features: {len(feature_columns)} | "
        f"training rows: {len(X_train)} | testing rows: {len(X_test)}")
    log(f"Training ends {split['train_end_date'].date()}; "
        f"testing starts {split['test_start_date'].date()}")

    # 2. Baselines.
    naive_results, _ = naive_persistence_baseline(
        close_test,
        target_close_test,
    )
    mean_results, _ = historical_mean_baseline(
        close_test,
        target_close_test,
        train_mean_return=float(np.mean(y_train)),
    )

    # 3. Linear Regression: CV estimate first, then the final fit.
    log("\n[1/3] Linear Regression ...")
    linear_cv = time_series_cv_linear_regression(
        X_train,
        y_train,
        n_splits=settings.cv_splits,
    )
    X_train_scaled, X_test_scaled, feature_scaler = scale_features(
        X_train,
        X_test,
    )
    linear_model = train_linear_regression(X_train_scaled, y_train)
    linear_returns = linear_model.predict(X_test_scaled)
    linear_results, linear_prices = evaluate_model(
        "Linear Regression",
        close_test,
        target_close_test,
        y_test,
        linear_returns,
    )
    log(f"      mean CV RMSE {linear_cv['mean_RMSE']:.6f}")

    # 4. Random Forest: trees ignore scaling, so it gets unscaled features.
    log("[2/3] Random Forest (grid search with time-series CV) ...")
    forest, forest_tuning = train_random_forest(
        X_train,
        y_train,
        param_grid=settings.rf_param_grid,
        n_splits=settings.cv_splits,
        n_estimators=settings.rf_estimators,
        random_state=random_state,
    )
    forest_returns = forest.predict(X_test)
    forest_results, forest_prices = evaluate_model(
        "Random Forest",
        close_test,
        target_close_test,
        y_test,
        forest_returns,
    )
    log(f"      best {forest_tuning['best_params']}, "
        f"CV RMSE {forest_tuning['best_cv_RMSE']:.6f}")

    # 5. LSTM: scales internally; test windows reach back into training rows.
    log("[3/3] LSTM (validation-based tuning with early stopping) ...")
    lstm_bundle, lstm_tuning = train_lstm_with_tuning(
        X_train,
        y_train,
        param_grid=settings.lstm_param_grid,
        max_epochs=settings.lstm_max_epochs,
        patience=settings.lstm_patience,
        random_state=random_state,
    )
    lstm_returns = predict_lstm(lstm_bundle, X_train, X_test)
    lstm_results, lstm_prices = evaluate_model(
        "LSTM",
        close_test,
        target_close_test,
        y_test,
        lstm_returns,
    )
    log(f"      best {lstm_tuning['best_params']}, "
        f"epochs {lstm_tuning['best_epoch']}, "
        f"validation RMSE {lstm_tuning['best_val_RMSE']:.6f}")

    # 6. Results table and per-day predictions.
    results = build_results_table(
        [
            naive_results,
            mean_results,
            linear_results,
            forest_results,
            lstm_results,
        ]
    )

    model_returns = {
        "Linear Regression": linear_returns,
        "Random Forest": forest_returns,
        "LSTM": lstm_returns,
    }
    model_prices = {
        "Linear Regression": linear_prices,
        "Random Forest": forest_prices,
        "LSTM": lstm_prices,
    }

    predictions = pd.DataFrame(
        {
            "date": split["test_index"],
            "target_date": target_dates,
            "close": close_test,
            "actual_next_close": target_close_test,
            "actual_return": y_test,
        }
    )

    for name, returns in model_returns.items():
        predictions[f"{_slug(name)}_pred_return"] = returns
        predictions[f"{_slug(name)}_pred_close"] = model_prices[name]

    output_path.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path / "results.csv", index=False)
    predictions.to_csv(output_path / "predictions.csv", index=False)
    forest_tuning["cv_results"].to_csv(
        output_path / "rf_tuning.csv",
        index=False,
    )
    lstm_tuning["trials"].to_csv(output_path / "lstm_tuning.csv", index=False)

    # 7. Plots.
    plot_model_comparison(results, plot_dir / "model_comparison.png")
    plot_price_predictions(
        target_dates,
        target_close_test,
        model_prices,
        plot_dir / "price_predictions.png",
    )
    plot_return_scatter(
        y_test,
        model_returns,
        plot_dir / "return_scatter.png",
    )
    plot_feature_importance(
        feature_columns,
        forest.feature_importances_,
        plot_dir / "feature_importance.png",
    )
    plot_training_history(
        lstm_tuning["best_history"],
        plot_dir / "lstm_training.png",
        title="LSTM training curve (best tuning candidate)",
    )

    # 8. Saved models, each with the information needed to reuse it.
    shared_metadata = {
        "feature_columns": feature_columns,
        "target": "target_return_1d",
        "prediction_timing": "after_market_close",
        "train_end_date": split["train_end_date"],
        "test_start_date": split["test_start_date"],
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": linear_model,
            "feature_scaler": feature_scaler,
            **shared_metadata,
        },
        model_dir / "linear_regression.joblib",
    )
    joblib.dump(
        {
            "model": forest,
            "best_params": forest_tuning["best_params"],
            **shared_metadata,
        },
        model_dir / "random_forest.joblib",
    )
    lstm_bundle.metadata.update(shared_metadata)
    save_lstm_bundle(lstm_bundle, model_dir / "lstm.joblib")

    # 9. Run summary.
    elapsed = time.perf_counter() - started

    # Like directional accuracy, the up-day share ignores days that closed
    # exactly unchanged, so it equals the "always up" baseline's accuracy.
    moved = y_test != 0
    test_up_share = float(np.mean(y_test[moved] > 0) * 100)

    summary = {
        "quick_mode": quick,
        "random_state": random_state,
        "runtime_seconds": round(elapsed, 1),
        "data": {
            "file": Path(data_path).name,
            "first_date": raw.index.min(),
            "last_date": raw.index.max(),
            "trading_days": len(raw),
            "feature_rows": len(features),
            "features": feature_columns,
        },
        "split": {
            "test_size": test_size,
            "training_rows": len(X_train),
            "testing_rows": len(X_test),
            "train_end_date": split["train_end_date"],
            "test_start_date": split["test_start_date"],
            "test_up_day_share_pct": test_up_share,
        },
        "linear_regression": {
            "cv_fold_RMSE": linear_cv["fold_RMSE"],
            "cv_mean_RMSE": linear_cv["mean_RMSE"],
            "cv_std_RMSE": linear_cv["std_RMSE"],
        },
        "random_forest": {
            "n_estimators": settings.rf_estimators,
            "candidates": len(forest_tuning["cv_results"]),
            "best_params": forest_tuning["best_params"],
            "best_cv_RMSE": forest_tuning["best_cv_RMSE"],
        },
        "lstm": {
            "candidates": len(lstm_tuning["trials"]),
            "best_params": lstm_tuning["best_params"],
            "best_epoch": lstm_tuning["best_epoch"],
            "validation_rows": lstm_tuning["validation_rows"],
            "best_val_RMSE": lstm_tuning["best_val_RMSE"],
        },
        "test_results": results.to_dict(orient="records"),
    }

    (output_path / "run_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default),
        encoding="utf-8",
    )

    log("\nTest-period results "
        f"({split['test_start_date'].date()} -> {target_dates.max().date()}, "
        f"{len(X_test)} predictions; the price rose on "
        f"{test_up_share:.1f}% of days that moved)")
    log(format_results(results))
    log(f"\nSaved results, plots, and models under {output_path}")
    log(f"Finished in {elapsed:.0f} s")

    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser(
        description=(
            "Train and compare Linear Regression, Random Forest, and LSTM "
            "next-day return predictors."
        ),
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_FILE,
        help="OHLCV CSV file (default: data/aapl.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder for results, plots, and models (default: outputs/)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.15,
        help="Share of rows reserved for testing (default: 0.15)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use tiny tuning grids for a fast smoke run",
    )

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the complete stock-prediction pipeline."""
    args = parse_args(argv)

    run_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        test_size=args.test_size,
        quick=args.quick,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
