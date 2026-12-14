import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(_HERE)), "src"))

from deep_analyze import build_per_dgp_effects  # noqa: E402
from deep_runner import (  # noqa: E402
    build_windows,
    chronological_split,
    configure_determinism,
    dgp_seed_for,
    early_stop_scaler_end,
    fit_direct_forecaster,
    stable_seed,
)
from dgp_balanced import DGPS, make_dgp  # noqa: E402
from transformations_fixed import FixedTransformEngine  # noqa: E402


def test_windows_have_direct_horizon_shape():
    z = np.arange(120, dtype=float)
    x, y = build_windows(z, lookback=10, horizon=4)
    assert x.shape == (107, 10)
    assert y.shape == (107, 4)
    np.testing.assert_array_equal(x[0], z[:10])
    np.testing.assert_array_equal(y[0], z[10:14])


def test_chronological_split_prevents_target_overlap_without_gap():
    z = np.arange(120, dtype=float)
    lookback, horizon = 10, 4
    x, _ = build_windows(z, lookback, horizon)
    fit_idx, val_idx, v0 = chronological_split(len(x), horizon, 0.2)
    assert np.all(np.diff(fit_idx) == 1)
    assert np.all(np.diff(val_idx) == 1)
    last_train_target = int(fit_idx[-1]) + lookback + horizon - 1
    first_val_target = int(val_idx[0]) + lookback
    assert last_train_target + 1 == first_val_target
    assert val_idx[0] == v0
    assert len(val_idx) == math.ceil(0.2 * len(x))
    scaler_end = early_stop_scaler_end(fit_idx, lookback, horizon)
    assert scaler_end == int(val_idx[0]) + lookback
    assert scaler_end == int(fit_idx[-1]) + lookback + horizon


def test_inverse_roundtrip_for_matched_transform():
    rng = np.random.default_rng(123)
    series = 10 + 0.5 * np.arange(220) + rng.normal(0, 1, 220)
    train, test = series[:-12], series[-12:]
    engine = FixedTransformEngine(seasonal_period=52)
    transformed, chain = engine._fit_one(train, "linear_detrend")
    true_transformed = engine.forward_with_state(test, chain)
    recon = engine.invert_forecast(true_transformed, chain)
    np.testing.assert_allclose(recon, test, atol=1e-8)


def test_initialization_seed_is_transform_independent():
    first = stable_seed("deep-v1", 2000, 4, "gru", 52, 0)
    second = stable_seed("deep-v1", 2000, 4, "gru", 52, 0)
    assert first == second
    assert first != stable_seed("deep-v1", 2001, 4, "gru", 52, 0)
    assert first != stable_seed("deep-v1", 2000, 4, "gru", 52, 1)


def test_dgp_seed_uses_catalogue_index_not_subset_order():
    dgp_index, seed = dgp_seed_for("random_walk", 0, "author")
    assert dgp_index == DGPS.index("random_walk")
    assert seed == 1000 * DGPS.index("random_walk")
    _, new_seed = dgp_seed_for("random_walk", 0, "new")
    assert new_seed == 100000 + 1000 * DGPS.index("random_walk")


def test_fractional_difference_roundtrip_tolerance():
    rng = np.random.default_rng(123)
    series, _ = make_dgp("arfima_d40", rng)
    train, test = series[:-4], series[-4:]
    engine = FixedTransformEngine(seasonal_period=52)
    transformed, chain = engine._fit_one(train, "fractional_difference")
    true_transformed = engine.forward_with_state(test, chain)
    recon = engine.invert_forecast(true_transformed, chain)
    scale = max(1.0, float(np.ptp(train)))
    assert np.max(np.abs(recon - test)) / scale <= 1e-5


@pytest.mark.parametrize("model_name", ["mlp", "gru"])
def test_same_seed_gives_same_forecast(model_name):
    configure_determinism(1)
    rng = np.random.default_rng(7)
    z = np.sin(np.arange(90) / 6) + rng.normal(0, 0.05, 90)
    kwargs = dict(
        z=z,
        model_name=model_name,
        lookback=8,
        horizon=3,
        init_seed=12345,
        device="cpu",
        max_epochs=5,
        min_epochs=2,
        patience=3,
        min_delta=1e-8,
        batch_size=16,
        val_frac=0.2,
    )
    first, first_diag = fit_direct_forecaster(**kwargs)
    second, second_diag = fit_direct_forecaster(**kwargs)
    np.testing.assert_array_equal(first, second)
    assert first_diag["best_epoch"] == second_diag["best_epoch"]
    assert first_diag["val_loss"] == second_diag["val_loss"]
    assert first_diag["epochs_run"] == first_diag["early_stop_epoch"]


def test_per_dgp_effect_preserves_class_column():
    cells = pd.DataFrame([
        {"dgp": "d1", "cls": "trend", "rep": 0, "horizon": 4, "model": "mlp",
         "transform": "linear_detrend", "matched": True, "delta": -1.0},
        {"dgp": "d1", "cls": "trend", "rep": 0, "horizon": 4, "model": "mlp",
         "transform": "none_equivalent", "matched": False, "delta": 1.0},
    ])
    effects = build_per_dgp_effects(cells)
    assert "cls" in effects.columns
    assert effects.loc[0, "cls"] == "trend"
    assert effects.loc[0, "effect"] == pytest.approx(2.0)
