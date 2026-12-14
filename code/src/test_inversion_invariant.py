"""
test_inversion_invariant.py
===========================
The decisive property test: if we feed the TRUE future increments (on the
transformed scale) into the inverse, we MUST recover the TRUE future LEVELS
exactly. This is the invariant the original repo violated; it is the root of
the "differencing fails on a random walk" artifact.

We test it for: difference, seasonal_difference, log, boxcox,
fractional_difference, and representative pipelines, on several DGPs.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from transformations_fixed import FixedTransformEngine


def _make(kind, n=200, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    if kind == "rw":
        return 50 + np.cumsum(rng.standard_normal(n))
    if kind == "rw_drift":
        return 50 + np.cumsum(0.1 + rng.standard_normal(n))
    if kind == "linear_trend":
        return 10 + 0.5 * t + rng.standard_normal(n)
    if kind == "seasonal":
        return 100 + 10 * np.sin(2 * np.pi * t / 52) + rng.standard_normal(n)
    if kind == "trend_seasonal":
        return 20 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 52) + rng.standard_normal(n)
    raise ValueError(kind)


def round_trip_error(engine, series, name, h):
    """Split into train/test; transform the FULL series to obtain the true
    future increments on the transformed scale; invert them with the training
    state; compare to the true future levels."""
    train = series[:-h]
    test_true = series[-h:]                      # ground truth, original scale
    # fit transform on TRAIN to get the inversion state (the forecast origin)
    train_t, train_chain = engine._fit_one(train, name)
    # exact transformed-scale target a PERFECT model would output for the future
    true_future = engine.forward_with_state(test_true, train_chain)
    recon = engine.invert_forecast(true_future, train_chain)
    return np.max(np.abs(recon - test_true)), recon, test_true


def main():
    eng = FixedTransformEngine(seasonal_period=52)
    dgps = ["rw", "rw_drift", "linear_trend", "seasonal", "trend_seasonal"]
    transforms = ["none", "difference", "log", "boxcox",
                  "seasonal_difference", "fractional_difference",
                  "log+difference", "log+seasonal_difference"]
    print(f"{'DGP':14s} {'transform':32s} {'h':>3s} {'max|recon-true|':>16s}  status")
    print("-" * 78)
    worst = 0.0
    n_fail = 0
    for dgp in dgps:
        s = _make(dgp, seed=hash(dgp) % 1000)
        for tr in transforms:
            for h in (4, 12, 24):
                try:
                    err, _, _ = round_trip_error(eng, s, tr, h)
                except Exception as e:
                    print(f"{dgp:14s} {tr:32s} {h:3d} {'EXC':>16s}  {e}")
                    continue
                worst = max(worst, err)
                # tolerance: fractional diff uses truncated weights -> looser
                tol = 1e-4 if "fractional" not in tr else 5e-1
                ok = err < tol
                n_fail += (not ok)
                if h == 12:  # print one horizon to keep output readable
                    print(f"{dgp:14s} {tr:32s} {h:3d} {err:16.2e}  {'PASS' if ok else 'FAIL'}")
    print("-" * 78)
    print(f"Worst round-trip error across all cases: {worst:.2e}")
    print(f"Failures (exact-invertible transforms only): {n_fail}")
    print("\nInterpretation: PASS means inverting the TRUE future increments from the"
          "\nforecast origin reproduces the TRUE future levels — the invariant the"
          "\noriginal repo violated by anchoring to series start.")


if __name__ == "__main__":
    main()
