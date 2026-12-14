"""Executable environment checks for the tier-2 reproduction.

Upstream tests/ contains three zero-byte files and one dataset-validation
class with an __init__, so `pytest tests/ -q` collects nothing.  These tests
exercise the decisive invariant documented in src/test_inversion_invariant.py:
an inverse transform anchored at the forecast origin must recover the true
future levels when given the true future transformed values.
"""
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from transformations_fixed import FixedTransformEngine  # noqa: E402
from test_inversion_invariant import round_trip_error, _make  # noqa: E402


@pytest.mark.parametrize(
    "kind,transform",
    [
        ("rw", "difference"),
        ("linear_trend", "difference"),
        ("linear_trend", "none"),
    ],
)
def test_inverse_anchored_at_forecast_origin(kind, transform):
    series = _make(kind, n=220, seed=100000)
    engine = FixedTransformEngine(seasonal_period=52)
    err, reconstructed, truth = round_trip_error(
        engine, series, transform, h=12
    )
    assert err < 1e-6, (kind, transform, err)
    np.testing.assert_allclose(reconstructed, truth, atol=1e-6)
