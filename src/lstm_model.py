"""
lstm_model.py

Single responsibility: create sequences and build, train,
and tune the LSTM model.

Why sequences?
--------------
Linear Regression and Random Forest see one feature row (day t) at a time.
An LSTM reads a short history instead: the rows for days
t-lookback+1, ..., t, in order. It carries a memory (its hidden state)
from one day to the next. Its prediction for row t is still the return
from day t to day t+1, so the LSTM is scored on exactly the same rows and
target as every other model.

Leakage rules
-------------
1. Scalers are fitted on training rows only. During tuning, "training
   rows" means the inner-training block, and the validation block is
   scaled with the inner-training statistics.
2. A validation or test window may begin inside the block before it.
   Those earlier rows are history that is already known when the
   prediction is made, not future information.
3. Hyperparameters are chosen on a chronological validation block carved
   from the end of the training partition. The test partition is never
   used for tuning.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.split import scale_features, scale_target


DEFAULT_LSTM_PARAM_GRID: dict[str, list[Any]] = {
    "lookback": [10, 20],
    "hidden_size": [32, 64],
    "dropout": [0.2],
    "learning_rate": [0.001],
}

REQUIRED_PARAMETERS = ("lookback", "hidden_size")


class LSTMRegressor(nn.Module):
    """An LSTM layer followed by a linear output head.

    Input shape: ``(batch, lookback, n_features)``.
    Output shape: ``(batch,)``, one predicted (scaled) return per window.
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        dropout: float = 0.0,
        num_layers: int = 1,
    ) -> None:
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            # PyTorch applies this dropout only between stacked layers.
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """Return one prediction per window."""
        sequence_output, _ = self.lstm(windows)

        # The final time step holds the memory of the whole window.
        final_step = sequence_output[:, -1, :]

        return self.head(self.dropout(final_step)).squeeze(-1)


@dataclass
class LSTMBundle:
    """Everything needed to turn unscaled feature rows into predictions."""

    model: LSTMRegressor
    feature_scaler: StandardScaler
    target_scaler: StandardScaler
    lookback: int
    params: dict[str, Any]
    n_features: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_lookback(lookback: int) -> int:
    """Require a positive integer window length."""
    if isinstance(lookback, bool) or not isinstance(
        lookback,
        (int, np.integer),
    ):
        raise TypeError("lookback must be an integer.")

    if lookback < 1:
        raise ValueError("lookback must be at least 1.")

    return int(lookback)


def _validate_positive_int(name: str, value: int) -> int:
    """Require a strictly positive integer setting."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")

    if value < 1:
        raise ValueError(f"{name} must be at least 1.")

    return int(value)


def _as_feature_matrix(name: str, values: Any) -> np.ndarray:
    """Convert values into a finite two-dimensional float array."""
    array = np.asarray(values, dtype=float)

    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional.")

    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")

    return array


def make_windows(
    X: Any,
    lookback: int,
) -> np.ndarray:
    """Slice rows into overlapping windows of consecutive rows.

    Window k contains rows k, k+1, ..., k+lookback-1, so it ends on row
    k+lookback-1.

    Returns:
        A float32 array of shape
        ``(n_rows - lookback + 1, lookback, n_features)``.
    """
    lookback = _validate_lookback(lookback)
    X_array = _as_feature_matrix("X", X).astype(np.float32)

    number_of_windows = len(X_array) - lookback + 1

    if number_of_windows < 1:
        raise ValueError(
            f"At least lookback={lookback} rows are needed to build one "
            f"window; got {len(X_array)}."
        )

    return np.stack(
        [
            X_array[start:start + lookback]
            for start in range(number_of_windows)
        ]
    )


def make_sequences(
    X: Any,
    y: Any,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build windows and label each one with the target of its last row.

    The first ``lookback - 1`` rows cannot end a complete window, so they
    receive no label.

    Returns:
        Windows of shape ``(n_rows - lookback + 1, lookback, n_features)``
        and labels of shape ``(n_rows - lookback + 1,)``.
    """
    windows = make_windows(X, lookback)

    y_array = np.asarray(y, dtype=float)

    if y_array.ndim != 1:
        raise ValueError("y must be one-dimensional.")

    if len(y_array) != len(np.asarray(X)):
        raise ValueError("X and y must contain the same number of rows.")

    if not np.isfinite(y_array).all():
        raise ValueError("y contains NaN or infinite values.")

    labels = y_array[lookback - 1:].astype(np.float32)

    return windows, labels


def _with_history(
    history_rows: np.ndarray,
    new_rows: np.ndarray,
    lookback: int,
) -> np.ndarray:
    """Prepend the rows that the first windows of ``new_rows`` reach into."""
    rows_needed = lookback - 1

    if rows_needed == 0:
        return new_rows

    if len(history_rows) < rows_needed:
        raise ValueError(
            f"At least {rows_needed} history rows are needed for "
            f"lookback={lookback}; got {len(history_rows)}."
        )

    return np.vstack(
        [
            history_rows[len(history_rows) - rows_needed:],
            new_rows,
        ]
    )


def _validated_grid(
    param_grid: Mapping[str, Sequence[Any]] | None,
) -> list[dict[str, Any]]:
    """Expand a parameter grid into candidates and validate each one."""
    grid = DEFAULT_LSTM_PARAM_GRID if param_grid is None else param_grid

    if not grid or any(len(list(values)) == 0 for values in grid.values()):
        raise ValueError(
            "param_grid must contain at least one value per parameter.")

    missing = [name for name in REQUIRED_PARAMETERS if name not in grid]

    if missing:
        raise ValueError(f"param_grid is missing parameters: {missing}")

    candidates = list(
        ParameterGrid({name: list(values) for name, values in grid.items()})
    )

    for candidate in candidates:
        _validate_lookback(candidate["lookback"])
        _validate_positive_int("hidden_size", candidate["hidden_size"])
        _validate_positive_int("num_layers", candidate.get("num_layers", 1))

        if not 0 <= float(candidate.get("dropout", 0.0)) < 1:
            raise ValueError("dropout must be at least 0 and less than 1.")

        if float(candidate.get("learning_rate", 0.001)) <= 0:
            raise ValueError("learning_rate must be positive.")

    return candidates


def _build_model(
    n_features: int,
    params: Mapping[str, Any],
) -> LSTMRegressor:
    """Create an untrained network from a hyperparameter dictionary."""
    return LSTMRegressor(
        n_features=n_features,
        hidden_size=int(params["hidden_size"]),
        dropout=float(params.get("dropout", 0.0)),
        num_layers=int(params.get("num_layers", 1)),
    )


def _mean_squared_error(
    model: LSTMRegressor,
    windows: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """Calculate MSE with dropout switched off."""
    model.eval()

    with torch.no_grad():
        return float(torch.mean((model(windows) - labels) ** 2))


def _train_network(
    windows: np.ndarray,
    labels: np.ndarray,
    params: Mapping[str, Any],
    epochs: int,
    batch_size: int,
    seed: int,
    validation_windows: np.ndarray | None = None,
    validation_labels: np.ndarray | None = None,
    patience: int | None = None,
) -> tuple[LSTMRegressor, dict[str, Any]]:
    """Train one network with mini-batch Adam.

    With a validation block, training stops after ``patience`` epochs
    without improvement, and the weights of the best epoch are restored.
    Without one, the network trains for exactly ``epochs`` epochs.
    """
    # Seeding before building the network fixes the initial weights and
    # the dropout masks. A separate generator fixes the batch order.
    torch.manual_seed(seed)
    shuffler = torch.Generator().manual_seed(seed)

    model = _build_model(windows.shape[2], params)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(params.get("learning_rate", 0.001)),
    )
    loss_function = nn.MSELoss()

    train_windows = torch.from_numpy(np.ascontiguousarray(windows))
    train_labels = torch.from_numpy(np.ascontiguousarray(labels))

    has_validation = validation_windows is not None

    if has_validation:
        val_windows = torch.from_numpy(
            np.ascontiguousarray(validation_windows)
        )
        val_labels = torch.from_numpy(
            np.ascontiguousarray(validation_labels, dtype=np.float32)
        )

    history: dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "best_epoch": None,
    }

    best_loss = np.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()

        # Shuffling whole windows is safe: each window is a self-contained
        # sample, and the validation block still lies entirely in the future.
        order = torch.randperm(len(train_windows), generator=shuffler)

        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]

            optimizer.zero_grad()
            loss = loss_function(model(train_windows[batch]), train_labels[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        history["train_loss"].append(
            _mean_squared_error(model, train_windows, train_labels)
        )

        if not has_validation:
            continue

        validation_loss = _mean_squared_error(model, val_windows, val_labels)
        history["val_loss"].append(validation_loss)

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
            }
            history["best_epoch"] = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

            if patience is not None and epochs_without_improvement >= patience:
                break

    if has_validation and best_state is not None:
        model.load_state_dict(best_state)
    else:
        history["best_epoch"] = len(history["train_loss"])

    model.eval()

    return model, history


def _predict_scaled(
    model: LSTMRegressor,
    windows: np.ndarray,
) -> np.ndarray:
    """Run the network on windows and return scaled predictions."""
    model.eval()

    with torch.no_grad():
        predictions = model(torch.from_numpy(np.ascontiguousarray(windows)))

    return predictions.numpy().astype(float)


def train_lstm_with_tuning(
    X_train_full: Any,
    y_train_full: Any,
    param_grid: Mapping[str, Sequence[Any]] | None = None,
    validation_size: float = 0.15,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 64,
    random_state: int = 42,
) -> tuple[LSTMBundle, dict[str, Any]]:
    """Create sequences and train a tuned LSTM model.

    1. The final ``validation_size`` share of the training partition is
       held out as a chronological validation block.
    2. For every grid candidate, scalers are fitted on the inner-training
       block, the network trains with early stopping on the validation
       block, and the validation RMSE is recorded in real return units.
    3. The scalers are refitted on the whole training partition, and the
       best candidate is retrained on it for the number of epochs that
       worked best during tuning, so the final model also learns from
       the most recent training data.

    Args:
        X_train_full: UNSCALED features of the whole training partition.
        y_train_full: Real next-day returns of the whole training partition.
        param_grid: Grid containing ``lookback`` and ``hidden_size`` and
            optionally ``dropout``, ``learning_rate``, and ``num_layers``.
            ``DEFAULT_LSTM_PARAM_GRID`` is used when omitted.
        validation_size: Share of training rows used for validation.
        max_epochs: Upper limit on training epochs per candidate.
        patience: Epochs without validation improvement before stopping.
        batch_size: Windows per gradient step.
        random_state: Seed that makes training reproducible.

    Returns:
        The final ``LSTMBundle`` and a tuning summary containing
        ``best_params``, ``best_val_RMSE``, ``best_epoch``, ``trials``
        (one row per candidate, best first), and ``best_history`` (the
        training curve of the winning candidate).
    """
    X_full = _as_feature_matrix("X_train_full", X_train_full)
    y_full = np.asarray(y_train_full, dtype=float)

    if y_full.ndim != 1:
        raise ValueError("y_train_full must be one-dimensional.")

    if len(X_full) != len(y_full):
        raise ValueError(
            "X_train_full and y_train_full must have the same number of rows."
        )

    if not np.isfinite(y_full).all():
        raise ValueError("y_train_full contains NaN or infinite values.")

    if not 0 < validation_size < 1:
        raise ValueError(
            "validation_size must be greater than 0 and less than 1.")

    max_epochs = _validate_positive_int("max_epochs", max_epochs)
    patience = _validate_positive_int("patience", patience)
    batch_size = _validate_positive_int("batch_size", batch_size)

    candidates = _validated_grid(param_grid)
    longest_lookback = max(int(c["lookback"]) for c in candidates)

    split_index = int(len(X_full) * (1 - validation_size))

    if split_index < longest_lookback + 1 or split_index >= len(X_full):
        raise ValueError(
            "Not enough training rows to build inner-training windows of "
            f"length {longest_lookback} and a non-empty validation block."
        )

    X_inner, X_validation = X_full[:split_index], X_full[split_index:]
    y_inner, y_validation = y_full[:split_index], y_full[split_index:]

    # Leakage rule 1: tuning scalers learn from inner-training rows only.
    X_inner_scaled, X_validation_scaled, _ = scale_features(
        X_inner,
        X_validation,
    )
    y_inner_scaled, y_validation_scaled, inner_target_scaler = scale_target(
        y_inner,
        y_validation,
    )

    trials: list[dict[str, Any]] = []
    histories: list[dict[str, Any]] = []

    for params in candidates:
        lookback = int(params["lookback"])

        windows, labels = make_sequences(
            X_inner_scaled,
            y_inner_scaled,
            lookback,
        )

        # Leakage rule 2: validation windows may reach back into the
        # inner-training rows that immediately precede them.
        validation_windows = make_windows(
            _with_history(X_inner_scaled, X_validation_scaled, lookback),
            lookback,
        )

        model, history = _train_network(
            windows,
            labels,
            params,
            epochs=max_epochs,
            batch_size=batch_size,
            seed=random_state,
            validation_windows=validation_windows,
            validation_labels=y_validation_scaled,
            patience=patience,
        )

        predicted = inner_target_scaler.inverse_transform(
            _predict_scaled(model, validation_windows).reshape(-1, 1)
        ).ravel()

        validation_rmse = float(
            np.sqrt(np.mean((predicted - y_validation) ** 2))
        )

        trials.append(
            {
                **params,
                "best_epoch": history["best_epoch"],
                "epochs_run": len(history["train_loss"]),
                "val_RMSE": validation_rmse,
            }
        )
        histories.append(history)

    best_position = int(np.argmin([trial["val_RMSE"] for trial in trials]))
    best_params = dict(candidates[best_position])
    best_epoch = int(trials[best_position]["best_epoch"])
    best_lookback = int(best_params["lookback"])

    # Final model: scalers refitted on the whole training partition.
    final_feature_scaler = StandardScaler().fit(X_full)
    final_target_scaler = StandardScaler().fit(y_full.reshape(-1, 1))

    final_windows, final_labels = make_sequences(
        final_feature_scaler.transform(X_full),
        final_target_scaler.transform(y_full.reshape(-1, 1)).ravel(),
        best_lookback,
    )

    final_model, _ = _train_network(
        final_windows,
        final_labels,
        best_params,
        epochs=best_epoch,
        batch_size=batch_size,
        seed=random_state,
    )

    bundle = LSTMBundle(
        model=final_model,
        feature_scaler=final_feature_scaler,
        target_scaler=final_target_scaler,
        lookback=best_lookback,
        params=best_params,
        n_features=X_full.shape[1],
    )

    trials_table = (
        pd.DataFrame(trials)
        .sort_values("val_RMSE", kind="stable")
        .reset_index(drop=True)
    )

    tuning = {
        "best_params": best_params,
        "best_val_RMSE": trials[best_position]["val_RMSE"],
        "best_epoch": best_epoch,
        "trials": trials_table,
        "best_history": histories[best_position],
        "validation_rows": len(X_validation),
    }

    return bundle, tuning


def predict_lstm(
    bundle: LSTMBundle,
    X_history: Any,
    X_new: Any,
) -> np.ndarray:
    """Predict real next-day returns for every row of ``X_new``.

    Args:
        bundle: A trained ``LSTMBundle``.
        X_history: UNSCALED feature rows that come immediately before
            ``X_new`` in time. At least ``lookback - 1`` rows are needed,
            because the first windows of ``X_new`` reach back into them.
        X_new: UNSCALED feature rows to predict.

    Returns:
        One predicted real (unscaled) return per row of ``X_new``.
    """
    history_rows = _as_feature_matrix("X_history", X_history)
    new_rows = _as_feature_matrix("X_new", X_new)

    if len(new_rows) == 0:
        raise ValueError("X_new cannot be empty.")

    for name, rows in (("X_history", history_rows), ("X_new", new_rows)):
        if rows.shape[1] != bundle.n_features:
            raise ValueError(
                f"{name} has {rows.shape[1]} features; the model expects "
                f"{bundle.n_features}."
            )

    context = _with_history(history_rows, new_rows, bundle.lookback)
    windows = make_windows(
        bundle.feature_scaler.transform(context),
        bundle.lookback,
    )

    scaled_predictions = _predict_scaled(bundle.model, windows)

    return bundle.target_scaler.inverse_transform(
        scaled_predictions.reshape(-1, 1)
    ).ravel()


def save_lstm_bundle(
    bundle: LSTMBundle,
    path,
) -> Path:
    """Save a bundle with joblib.

    The network is stored as plain NumPy weight arrays plus the settings
    needed to rebuild it, rather than as a pickled PyTorch object.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "state_dict": {
            name: tensor.detach().cpu().numpy()
            for name, tensor in bundle.model.state_dict().items()
        },
        "params": dict(bundle.params),
        "lookback": bundle.lookback,
        "n_features": bundle.n_features,
        "feature_scaler": bundle.feature_scaler,
        "target_scaler": bundle.target_scaler,
        "metadata": dict(bundle.metadata),
    }

    joblib.dump(payload, output_path)

    return output_path


def load_lstm_bundle(path) -> LSTMBundle:
    """Rebuild a bundle written by ``save_lstm_bundle``."""
    payload = joblib.load(Path(path))

    model = _build_model(payload["n_features"], payload["params"])
    model.load_state_dict(
        {
            name: torch.from_numpy(array)
            for name, array in payload["state_dict"].items()
        }
    )
    model.eval()

    return LSTMBundle(
        model=model,
        feature_scaler=payload["feature_scaler"],
        target_scaler=payload["target_scaler"],
        lookback=int(payload["lookback"]),
        params=dict(payload["params"]),
        n_features=int(payload["n_features"]),
        metadata=dict(payload.get("metadata", {})),
    )
