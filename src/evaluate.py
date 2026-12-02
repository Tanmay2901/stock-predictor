"""
Shared model-evaluation utilities.

Every model is evaluated on the same untouched test period and receives
the same metrics.

Return-scale metrics are the primary measures because next-day return is
the actual prediction target. Reconstructed price metrics are included
only to make results understandable in dollar terms.

Two baselines put the model scores in context:

- Naive Persistence predicts no change. It is the yardstick for error.
- Historical Mean predicts the average training-period return every day.
  It is the yardstick for directional accuracy.

The plotting functions write PNG files. They use matplotlib's
object-oriented ``Figure`` API rather than ``pyplot``, so they never open
windows and work on machines without a display.
"""

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


RESULT_COLUMNS = [
    "model",
    "return_RMSE",
    "return_MAE",
    "return_R2",
    "price_RMSE",
    "price_MAE",
    "price_R2",
    "directional_accuracy_pct",
]

# Each model keeps one color in every chart. The three hues are the first
# three slots of a colorblind-validated categorical palette. Baselines and
# actual values stay neutral, so color always means "a learned model".
MODEL_COLORS = {
    "Linear Regression": "#257de0",
    "Random Forest": "#f47230",
    "LSTM": "#00b894",
}

NEUTRAL_COLOR = "#9c9c9c"
ACTUAL_COLOR = "#191919"

_TEXT_PRIMARY = "#191919"
_TEXT_SECONDARY = "#666666"
_GRID_COLOR = "#e7e7e7"
_AXIS_COLOR = "#c2c2c2"

_CHART_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Segoe UI",
        "Helvetica Neue",
        "Arial",
        "DejaVu Sans",
    ],
    "font.size": 9.5,
    "axes.edgecolor": _AXIS_COLOR,
    "axes.linewidth": 0.8,
    "axes.labelcolor": _TEXT_SECONDARY,
    "axes.titlecolor": _TEXT_PRIMARY,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": _GRID_COLOR,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": _AXIS_COLOR,
    "ytick.color": _AXIS_COLOR,
    "xtick.labelcolor": _TEXT_SECONDARY,
    "ytick.labelcolor": _TEXT_SECONDARY,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 150,
}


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


def historical_mean_baseline(
    close_test,
    target_close_test,
    train_mean_return: float,
) -> tuple[dict[str, Any], np.ndarray]:
    """Predict the average training-period return on every test day.

    Naive Persistence predicts exactly zero, so it never makes an up/down
    call and always scores 0% directional accuracy. This baseline does make
    a call: when the training-period average is positive, it predicts "up"
    every day. Its directional accuracy is then the share of up days in the
    test period, which is the figure a model must beat to show any real
    directional skill.

    Args:
        close_test: Close price available on prediction day t.
        target_close_test: Actual Close on day t+1.
        train_mean_return: Mean next-day return of the training partition.
    """
    mean_return = float(train_mean_return)

    if not np.isfinite(mean_return):
        raise ValueError("train_mean_return must be a finite number.")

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

    predicted_returns = np.full_like(
        current_close,
        mean_return,
        dtype=float,
    )

    return evaluate_model(
        name="Historical Mean",
        close_test=current_close,
        target_close_test=actual_next_close,
        y_test_ret=actual_returns,
        pred_ret=predicted_returns,
    )


def build_results_table(
    results: Sequence[Mapping[str, Any]],
    reference_model: str = "Naive Persistence",
) -> pd.DataFrame:
    """Combine per-model metric dictionaries into one comparison table.

    When ``reference_model`` is present, a ``return_RMSE_vs_reference_pct``
    column states how much larger (positive) or smaller (negative) each
    model's return RMSE is than the reference model's, in percent.
    """
    if not results:
        raise ValueError("results cannot be empty.")

    table = pd.DataFrame([dict(row) for row in results])

    missing_columns = [
        column
        for column in RESULT_COLUMNS
        if column not in table.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Result rows are missing columns: {missing_columns}"
        )

    if table["model"].duplicated().any():
        duplicates = sorted(
            table.loc[table["model"].duplicated(), "model"].unique()
        )
        raise ValueError(f"Duplicate model names: {duplicates}")

    table = table[RESULT_COLUMNS].copy()

    reference_rows = table["model"] == reference_model

    if reference_rows.any():
        reference_rmse = float(
            table.loc[reference_rows, "return_RMSE"].iloc[0]
        )
        table["return_RMSE_vs_reference_pct"] = (
            table["return_RMSE"] / reference_rmse - 1
        ) * 100

    return table.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def model_color(name: str) -> str:
    """Return a model's fixed chart color; baselines stay neutral gray."""
    return MODEL_COLORS.get(name, NEUTRAL_COLOR)


def _new_figure(
    width: float,
    height: float,
    title: str,
    subtitle: str | None = None,
) -> Figure:
    """Create a figure with a left-aligned title and an optional subtitle.

    The constrained layout engine arranges the axes below a band reserved
    for the header, so titles never collide with tick labels.
    """
    header_inches = 0.78 if subtitle else 0.48

    figure = Figure(
        figsize=(width, height),
        layout=ConstrainedLayoutEngine(
            rect=(0, 0, 1, 1 - header_inches / height),
        ),
    )

    figure.text(
        0.012,
        1 - 0.12 / height,
        title,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="semibold",
        color=_TEXT_PRIMARY,
    )

    if subtitle:
        figure.text(
            0.012,
            1 - 0.43 / height,
            subtitle,
            ha="left",
            va="top",
            fontsize=9.5,
            color=_TEXT_SECONDARY,
        )

    return figure


def _save_figure(
    figure: Figure,
    path,
) -> Path:
    """Save a figure as an image, creating parent folders when needed."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight", pad_inches=0.2)
    return output_path


def _validate_prediction_mapping(
    name: str,
    predictions: Mapping[str, Any],
    expected_length: int,
) -> dict[str, np.ndarray]:
    """Validate a {model name: 1D predictions} mapping."""
    if not predictions:
        raise ValueError(f"{name} cannot be empty.")

    validated: dict[str, np.ndarray] = {}

    for model, values in predictions.items():
        array = _as_valid_1d_array(f"{name}[{model!r}]", values)

        if len(array) != expected_length:
            raise ValueError(
                f"{name}[{model!r}] has {len(array)} values; "
                f"expected {expected_length}."
            )

        validated[model] = array

    return validated


def plot_model_comparison(
    results: pd.DataFrame,
    path,
) -> Path:
    """Draw return RMSE and directional accuracy for every model.

    The two measures have different units, so they get two side-by-side
    panels that share the model axis rather than one chart with two
    y-scales. Bars start at zero, so small differences look as small as
    they really are.
    """
    missing_columns = [
        column
        for column in ("model", "return_RMSE", "directional_accuracy_pct")
        if column not in results.columns
    ]

    if missing_columns or results.empty:
        raise ValueError(
            "results must be a non-empty table with columns "
            "'model', 'return_RMSE', and 'directional_accuracy_pct'."
        )

    models = results["model"].astype(str).tolist()
    colors = [model_color(model) for model in models]
    rmse_pct = results["return_RMSE"].to_numpy(dtype=float) * 100
    accuracy = results["directional_accuracy_pct"].to_numpy(dtype=float)
    positions = np.arange(len(models))

    with matplotlib.rc_context(_CHART_STYLE):
        figure = _new_figure(
            width=11,
            height=1.9 + 0.4 * len(models),
            title="How the models compare on the test period",
            subtitle=(
                "Left: typical size of the error in the predicted next-day "
                "return (lower is better).   Right: share of days whose "
                "up/down move was called correctly (higher is better)."
            ),
        )

        rmse_axis, accuracy_axis = figure.subplots(1, 2, sharey=True)

        rmse_axis.barh(positions, rmse_pct, height=0.42, color=colors)
        rmse_axis.set_xlim(0, rmse_pct.max() * 1.3)
        rmse_axis.xaxis.set_major_locator(
            MaxNLocator(nbins=5, steps=[1, 2, 5, 10])
        )
        rmse_axis.xaxis.set_major_formatter(PercentFormatter(decimals=1))
        rmse_axis.set_title("Return RMSE")
        rmse_axis.set_yticks(positions, labels=models)
        rmse_axis.invert_yaxis()

        for position, value in zip(positions, rmse_pct):
            rmse_axis.annotate(
                f"{value:.3f}%",
                (value, position),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                color=_TEXT_PRIMARY,
            )

        accuracy_axis.barh(positions, accuracy, height=0.42, color=colors)
        accuracy_axis.set_xlim(0, 100)
        accuracy_axis.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        accuracy_axis.set_title("Directional accuracy")

        accuracy_axis.axvline(50, color=_TEXT_SECONDARY, linewidth=0.9)
        accuracy_axis.annotate(
            "coin flip",
            (50, 1),
            xycoords=("data", "axes fraction"),
            xytext=(4, -2),
            textcoords="offset points",
            va="top",
            fontsize=8.5,
            color=_TEXT_SECONDARY,
        )

        for position, value in zip(positions, accuracy):
            label = (
                f"{value:.1f}%"
                if value > 0
                else "no up/down call (always predicts 0%)"
            )
            # The white backing keeps a label readable where the
            # coin-flip reference line passes behind it.
            accuracy_axis.annotate(
                label,
                (value, position),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                color=_TEXT_PRIMARY if value > 0 else _TEXT_SECONDARY,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                zorder=4,
            )

        for axis in (rmse_axis, accuracy_axis):
            axis.grid(axis="y", visible=False)
            axis.tick_params(axis="y", length=0)

        return _save_figure(figure, path)


def plot_price_predictions(
    dates,
    actual_close,
    price_predictions: Mapping[str, Any],
    path,
    last_n: int | None = 90,
) -> Path:
    """Draw each model's predicted next-day close against the actual close.

    One panel per model (small multiples) keeps the lines readable: drawn
    together, several near-identical price lines would hide one another.

    Args:
        dates: Date of each actual close (the day being predicted).
        actual_close: Actual closing prices.
        price_predictions: Mapping of model name to predicted closes.
        path: Output image path.
        last_n: Show only the final ``last_n`` days, or every day if None.
    """
    actual = _as_valid_1d_array("actual_close", actual_close)
    date_index = pd.DatetimeIndex(pd.to_datetime(dates))

    if len(date_index) != len(actual):
        raise ValueError("dates and actual_close must have equal lengths.")

    predictions = _validate_prediction_mapping(
        "price_predictions",
        price_predictions,
        len(actual),
    )

    if last_n is not None:
        if last_n < 2:
            raise ValueError("last_n must be at least 2.")
        window = slice(max(0, len(actual) - last_n), len(actual))
    else:
        window = slice(0, len(actual))

    shown_dates = date_index[window]
    shown_actual = actual[window]
    span = (
        f"last {len(shown_actual)} test days"
        if last_n is not None and len(shown_actual) < len(actual)
        else "whole test period"
    )

    with matplotlib.rc_context(_CHART_STYLE):
        figure = _new_figure(
            width=11,
            height=1.2 + 2.15 * len(predictions),
            title=f"Predicted vs actual closing price ({span})",
            subtitle=(
                "Each prediction starts from the previous day's close, so "
                "the predicted line closely follows the actual line about "
                "one day late."
            ),
        )

        axes = figure.subplots(
            len(predictions),
            1,
            sharex=True,
            squeeze=False,
        )[:, 0]

        dollar_formatter = FuncFormatter(lambda value, _: f"${value:,.0f}")

        for axis, (model, predicted) in zip(axes, predictions.items()):
            axis.plot(
                shown_dates,
                shown_actual,
                color=ACTUAL_COLOR,
                label="Actual close",
            )
            axis.plot(
                shown_dates,
                predicted[window],
                color=model_color(model),
                label=f"{model} prediction",
            )
            axis.set_title(model)
            axis.yaxis.set_major_formatter(dollar_formatter)
            axis.grid(axis="x", visible=False)
            # Above the plot, beside the panel title, so it never covers data.
            axis.legend(
                loc="lower right",
                bbox_to_anchor=(1, 1),
                ncols=2,
                borderaxespad=0.2,
            )

        locator = AutoDateLocator()
        axes[-1].xaxis.set_major_locator(locator)
        axes[-1].xaxis.set_major_formatter(ConciseDateFormatter(locator))

        return _save_figure(figure, path)


def plot_return_scatter(
    actual_returns,
    return_predictions: Mapping[str, Any],
    path,
) -> Path:
    """Scatter predicted against actual next-day returns, one panel per model.

    Every panel uses the same square scale. A perfect model would put every
    dot on the diagonal; a model that always predicts small moves produces
    a nearly flat band through zero.
    """
    actual = _as_valid_1d_array("actual_returns", actual_returns)

    predictions = _validate_prediction_mapping(
        "return_predictions",
        return_predictions,
        len(actual),
    )

    largest_move = max(
        float(np.abs(actual).max()),
        *(float(np.abs(values).max()) for values in predictions.values()),
    )
    limit = max(largest_move * 100 * 1.08, 0.5)

    with matplotlib.rc_context(_CHART_STYLE):
        figure = _new_figure(
            width=0.6 + 3.7 * len(predictions),
            height=4.9,
            title="Predicted vs actual next-day return",
            subtitle=(
                "Each dot is one test day. The diagonal marks a perfect "
                "prediction; r is the correlation between predicted and "
                "actual returns."
            ),
        )

        axes = figure.subplots(
            1,
            len(predictions),
            sharex=True,
            sharey=True,
            squeeze=False,
        )[0]

        for axis, (model, predicted) in zip(axes, predictions.items()):
            axis.axhline(0, color=_AXIS_COLOR, linewidth=0.8)
            axis.axvline(0, color=_AXIS_COLOR, linewidth=0.8)
            axis.plot(
                [-limit, limit],
                [-limit, limit],
                color=_TEXT_SECONDARY,
                linewidth=0.9,
            )
            axis.scatter(
                actual * 100,
                predicted * 100,
                s=16,
                color=model_color(model),
                alpha=0.75,
                edgecolors="white",
                linewidths=0.6,
            )

            if np.std(predicted) > 0 and np.std(actual) > 0:
                correlation = float(np.corrcoef(actual, predicted)[0, 1])
                axis.set_title(f"{model}   r = {correlation:.2f}")
            else:
                axis.set_title(f"{model}   r = n/a")

            axis.set_xlim(-limit, limit)
            axis.set_ylim(-limit, limit)
            axis.set_aspect("equal")
            axis.set_xlabel("Actual return")
            axis.xaxis.set_major_formatter(PercentFormatter(decimals=0))
            axis.yaxis.set_major_formatter(PercentFormatter(decimals=0))

        axes[0].set_ylabel("Predicted return")

        return _save_figure(figure, path)


def plot_feature_importance(
    feature_names: Sequence[str],
    importances,
    path,
    top_n: int = 15,
    model_name: str = "Random Forest",
) -> Path:
    """Draw the most important features as ranked horizontal bars."""
    names = [str(name) for name in feature_names]
    values = _as_valid_1d_array("importances", importances)

    if len(names) != len(values):
        raise ValueError(
            "feature_names and importances must have equal lengths."
        )

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    total = float(values.sum())

    if total <= 0:
        raise ValueError("importances must sum to a positive number.")

    order = np.argsort(values)[::-1][:top_n]
    shares = values[order] / total * 100
    labels = [names[index] for index in order]
    positions = np.arange(len(order))

    with matplotlib.rc_context(_CHART_STYLE):
        figure = _new_figure(
            width=9,
            height=1.6 + 0.3 * len(order),
            title=f"Features the {model_name} relied on most",
            subtitle=(
                f"Top {len(order)} of {len(names)} features, as a share of "
                "total impurity-based importance."
            ),
        )

        axis = figure.subplots()
        axis.barh(
            positions,
            shares,
            height=0.5,
            color=model_color(model_name),
        )
        axis.set_yticks(positions, labels=labels)
        axis.invert_yaxis()
        axis.set_xlim(0, shares.max() * 1.18)
        axis.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        axis.grid(axis="y", visible=False)
        axis.tick_params(axis="y", length=0)

        for position, share in zip(positions, shares):
            axis.annotate(
                f"{share:.1f}%",
                (share, position),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=_TEXT_PRIMARY,
            )

        return _save_figure(figure, path)


def plot_training_history(
    history: Mapping[str, Any],
    path,
    title: str = "LSTM training curve",
) -> Path:
    """Draw training and validation loss per epoch.

    Args:
        history: Mapping with ``train_loss`` and ``val_loss`` sequences
            (one value per epoch) and an optional 1-based ``best_epoch``.
        path: Output image path.
        title: Chart title.
    """
    train_loss = _as_valid_1d_array(
        "history['train_loss']",
        history.get("train_loss", []),
    )
    validation_loss = _as_valid_1d_array(
        "history['val_loss']",
        history.get("val_loss", []),
    )

    _validate_equal_lengths(
        train_loss=train_loss,
        val_loss=validation_loss,
    )

    epochs = np.arange(1, len(train_loss) + 1)
    best_epoch = history.get("best_epoch")

    with matplotlib.rc_context(_CHART_STYLE):
        figure = _new_figure(
            width=9,
            height=4.4,
            title=title,
            subtitle=(
                "Mean squared error on standardised returns. Training stops "
                "once validation loss stops improving, and the weights from "
                "the best epoch are kept."
            ),
        )

        axis = figure.subplots()
        axis.plot(
            epochs,
            train_loss,
            color=NEUTRAL_COLOR,
            label="Training loss",
        )
        axis.plot(
            epochs,
            validation_loss,
            color=MODEL_COLORS["LSTM"],
            label="Validation loss",
        )

        if best_epoch is not None and 1 <= int(best_epoch) <= len(epochs):
            best_epoch = int(best_epoch)
            best_value = validation_loss[best_epoch - 1]

            axis.scatter(
                [best_epoch],
                [best_value],
                s=48,
                color=MODEL_COLORS["LSTM"],
                edgecolors="white",
                linewidths=1.5,
                zorder=3,
            )
            axis.annotate(
                f"best epoch: {best_epoch}",
                (best_epoch, best_value),
                xytext=(0, -16),
                textcoords="offset points",
                ha="center",
                va="top",
                color=_TEXT_PRIMARY,
            )

        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss (MSE)")
        axis.set_xlim(1, max(len(epochs), 2) + 0.5)
        axis.xaxis.get_major_locator().set_params(integer=True)
        # Above the plot, so it never covers either curve.
        axis.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1),
            ncols=2,
            borderaxespad=0.2,
        )

        return _save_figure(figure, path)
