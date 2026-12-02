"""Tests for LSTM sequence building, tuning, prediction, and persistence."""

import numpy as np
import pytest

pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from src.lstm_model import (
    load_lstm_bundle,
    make_sequences,
    make_windows,
    predict_lstm,
    save_lstm_bundle,
    train_lstm_with_tuning,
)


TINY_GRID = {
    "lookback": [3],
    "hidden_size": [4],
    "dropout": [0.0],
    "learning_rate": [0.01],
}

TRAINING_SETTINGS = {
    "max_epochs": 5,
    "patience": 2,
    "batch_size": 16,
    "random_state": 3,
}


def make_series(
    rows: int = 120,
    features: int = 3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create features with a weak linear link to the target."""
    generator = np.random.default_rng(seed)

    X = generator.normal(size=(rows, features))
    y = 0.01 * X[:, 0] + 0.001 * generator.normal(size=rows)

    return X, y


@pytest.fixture(scope="module")
def trained():
    """Train one tiny model and share it between tests."""
    X, y = make_series()
    X_train, y_train, X_test = X[:100], y[:100], X[100:]

    bundle, tuning = train_lstm_with_tuning(
        X_train,
        y_train,
        param_grid=TINY_GRID,
        **TRAINING_SETTINGS,
    )

    return bundle, tuning, X_train, y_train, X_test


def test_make_windows_keeps_rows_in_order():
    """Each window should hold consecutive rows, oldest first."""
    X = np.arange(12, dtype=float).reshape(6, 2)

    windows = make_windows(X, lookback=3)

    assert windows.shape == (4, 3, 2)
    assert windows.dtype == np.float32
    assert np.array_equal(windows[0], X[0:3])
    assert np.array_equal(windows[-1], X[3:6])


def test_make_sequences_labels_each_window_with_its_last_row():
    """A window ending on row t must carry row t's target."""
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.arange(6, dtype=float) * 10

    windows, labels = make_sequences(X, y, lookback=3)

    assert labels.tolist() == [20.0, 30.0, 40.0, 50.0]
    assert np.array_equal(windows[0][-1], X[2])
    assert np.array_equal(windows[-1][-1], X[5])


def test_make_windows_rejects_too_few_rows():
    """A window cannot be longer than the available history."""
    with pytest.raises(ValueError, match="At least lookback=5"):
        make_windows(np.ones((4, 2)), lookback=5)


@pytest.mark.parametrize(
    ("lookback", "error"),
    [
        (0, ValueError),
        (2.5, TypeError),
        (True, TypeError),
    ],
)
def test_make_windows_rejects_invalid_lookback(lookback, error):
    """lookback must be a positive integer."""
    with pytest.raises(error):
        make_windows(np.ones((10, 2)), lookback=lookback)


def test_training_returns_a_usable_bundle(trained):
    """Tuning should report its choice and the bundle should predict."""
    bundle, tuning, X_train, _, X_test = trained

    predictions = predict_lstm(bundle, X_train, X_test)

    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all()

    assert bundle.lookback == 3
    assert tuning["best_params"]["hidden_size"] == 4
    assert 1 <= tuning["best_epoch"] <= TRAINING_SETTINGS["max_epochs"]
    # 100 training rows with validation_size=0.15 leave 15 validation rows.
    assert tuning["validation_rows"] == 15

    history = tuning["best_history"]
    assert len(history["train_loss"]) == len(history["val_loss"])


def test_training_is_reproducible_with_a_seed(trained):
    """The same seed and data should give identical predictions."""
    bundle, _, X_train, y_train, X_test = trained

    again, _ = train_lstm_with_tuning(
        X_train,
        y_train,
        param_grid=TINY_GRID,
        **TRAINING_SETTINGS,
    )

    assert np.array_equal(
        predict_lstm(bundle, X_train, X_test),
        predict_lstm(again, X_train, X_test),
    )


def test_predictions_do_not_depend_on_future_rows(trained):
    """Changing later rows must not change earlier predictions."""
    bundle, _, X_train, _, X_test = trained

    changed = X_test.copy()
    changed[10:] *= 50

    original = predict_lstm(bundle, X_train, X_test)
    altered = predict_lstm(bundle, X_train, changed)

    assert np.allclose(original[:10], altered[:10])
    assert not np.allclose(original[10:], altered[10:])


def test_tuning_ranks_every_candidate():
    """Every grid candidate should be scored, best first."""
    X, y = make_series()
    grid = {**TINY_GRID, "lookback": [2, 4]}

    bundle, tuning = train_lstm_with_tuning(
        X[:100],
        y[:100],
        param_grid=grid,
        **TRAINING_SETTINGS,
    )

    trials = tuning["trials"]

    assert len(trials) == 2
    assert trials["val_RMSE"].is_monotonic_increasing
    assert bundle.lookback == trials["lookback"].iloc[0]
    assert tuning["best_val_RMSE"] == pytest.approx(trials["val_RMSE"].iloc[0])


def test_predict_requires_enough_history(trained):
    """The first test window needs lookback - 1 earlier rows."""
    bundle, _, X_train, _, X_test = trained

    with pytest.raises(ValueError, match="history rows"):
        predict_lstm(bundle, X_train[:1], X_test)


def test_predict_rejects_a_different_feature_count(trained):
    """New rows must have the features the model was trained on."""
    bundle, _, X_train, _, X_test = trained

    with pytest.raises(ValueError, match="features"):
        predict_lstm(bundle, X_train, X_test[:, :2])


def test_saved_bundle_reproduces_predictions(trained, tmp_path):
    """A bundle should survive a save and load unchanged."""
    bundle, _, X_train, _, X_test = trained

    path = save_lstm_bundle(bundle, tmp_path / "models" / "lstm.joblib")
    restored = load_lstm_bundle(path)

    assert restored.lookback == bundle.lookback
    assert restored.params == bundle.params
    assert np.allclose(
        predict_lstm(restored, X_train, X_test),
        predict_lstm(bundle, X_train, X_test),
    )


def test_tuning_rejects_a_grid_without_lookback():
    """lookback and hidden_size are required grid entries."""
    X, y = make_series()

    with pytest.raises(ValueError, match="missing parameters"):
        train_lstm_with_tuning(X, y, param_grid={"hidden_size": [4]})


def test_tuning_rejects_too_few_rows():
    """There must be room for one window and a validation block."""
    X, y = make_series(rows=12)

    with pytest.raises(ValueError, match="Not enough training rows"):
        train_lstm_with_tuning(
            X,
            y,
            param_grid={**TINY_GRID, "lookback": [20]},
        )
