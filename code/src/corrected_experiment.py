"""
corrected_experiment.py
=======================
Genuine end-to-end re-run on the key datasets with REAL models, using the
corrected origin-aware inversion and the CORRECT primary metric (MASE,
Hyndman & Koehler 2006). Ground-truth test values are the original series tail
(never re-inverted). Reproduces the exact synthetic DGPs from the repo config.
"""
import json, warnings, numpy as np, pandas as pd, sys, os
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from transformations_fixed import FixedTransformEngine
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "experiment_config.json")))

def gen(spec, seed):
    np.random.seed(seed)
    n = spec["length"]; t = np.arange(n); v = np.zeros(n)
    tr = spec.get("trend", {})
    if tr.get("type") == "linear":
        v += np.linspace(0, tr.get("slope", 1) * n, n)
    elif tr.get("type") == "random_walk":
        v += np.cumsum(np.random.normal(tr.get("drift", 0.0), tr.get("std", 1.0), n))
    seas = spec.get("seasonality", {}) or {}
    P, A = seas.get("period", 0), seas.get("amplitude", 0)
    if P and A:
        v += A * np.sin(2 * np.pi * t / P)
    var = spec.get("variance", {})
    if var.get("type") == "increasing":
        ns = np.linspace(var.get("start", 1.0), var.get("end", 5.0), n)
    elif var.get("type") == "multiplicative":
        ns = np.abs(v) * var.get("factor", 0.1) + 0.01
    else:
        ns = spec.get("noise", {}).get("std", 1.0)
    ac = spec.get("autocorrelation", {}) or {}
    coefs = ac.get("ar_coefs", [])
    if coefs:
        det = np.zeros(n)
        if tr.get("type") == "linear":
            det += np.linspace(0, tr.get("slope", 1) * n, n)
        if P and A:
            det += A * np.sin(2 * np.pi * t / P)
        innov = np.random.normal(0, spec.get("noise", {}).get("std", 1.0), n)
        arp = np.zeros(n)
        for i in range(n):
            arp[i] = innov[i] + sum(phi * arp[i-j-1] for j, phi in enumerate(coefs) if i-j-1 >= 0)
        v = det + arp
    else:
        v = v + (np.random.normal(0, 1, n) * ns if isinstance(ns, np.ndarray)
                 else np.random.normal(0, ns, n))
    return v

def mase(actual, pred, train, m=1):
    actual, pred, train = map(lambda z: np.asarray(z, float), (actual, pred, train))
    d = np.mean(np.abs(train[m:] - train[:-m]))
    return np.mean(np.abs(actual - pred)) / (d if d > 1e-12 else 1e-12)

def smape(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    den = (np.abs(actual) + np.abs(pred)) / 2
    return np.mean(np.where(den < 1e-12, 0.0, np.abs(actual - pred) / den))

def forecast_on_transformed(name, train_t, h):
    """Fit a small model bank on the transformed-train scale; return best by
    in-sample fit (mirrors the repo's tuning spirit, kept light)."""
    train_t = np.asarray(train_t, float)
    out = {}
    # AR with deterministic trend search (as in repo)
    try:
        best = None
        for lags in (1, 2, 3, 5):
            for trend in ("n", "c", "t", "ct"):
                try:
                    m = AutoReg(train_t, lags=lags, trend=trend, old_names=False).fit()
                    rmse = np.sqrt(np.mean((m.predict(start=lags, end=len(train_t)-1)
                                            - train_t[lags:])**2))
                    if best is None or rmse < best[0]:
                        best = (rmse, m, lags)
                except Exception:
                    pass
        if best:
            out["ar"] = best[1].predict(start=len(train_t), end=len(train_t)+h-1)
    except Exception:
        pass
    # ARIMA(2,1,2)
    try:
        m = ARIMA(train_t, order=(2, 1, 2)).fit()
        out["arima"] = np.asarray(m.forecast(h), float)
    except Exception:
        pass
    # ETS (additive)
    try:
        m = ExponentialSmoothing(train_t, trend="add").fit()
        out["ets"] = np.asarray(m.forecast(h), float)
    except Exception:
        pass
    return out

def run():
    eng = FixedTransformEngine(seasonal_period=52)
    names = [s["name"] for s in CFG["datasets"]["synthetic"]]
    targets = ["synthetic_random_walk", "synthetic_random_walk_drift",
               "synthetic_linear_trend", "synthetic_seasonal"]
    transforms = ["none", "difference", "seasonal_difference", "log", "boxcox",
                  "fractional_difference"]
    rows = []
    for name in targets:
        spec = CFG["datasets"]["synthetic"][names.index(name)]
        series = gen(spec, 42 + names.index(name))
        for h in (4, 12, 24):
            train = series[:-h]; test_true = series[-h:]
            tdict = eng.fit_transform(train)
            for tname in transforms:
                tt, chain = tdict[tname]
                if tt is None:
                    continue
                fcs = forecast_on_transformed(tname, tt, h)
                for model, fc_t in fcs.items():
                    try:
                        fc_levels = eng.invert_forecast(fc_t, chain)
                        if not np.all(np.isfinite(fc_levels)):
                            continue
                        rows.append(dict(dataset=name, transform=tname, model=model,
                                         h=h, MASE=mase(test_true, fc_levels, train),
                                         sMAPE=smape(test_true, fc_levels)))
                    except Exception:
                        pass
    df = pd.DataFrame(rows)
    return df

if __name__ == "__main__":
    df = run()
    pd.set_option("display.width", 120)
    print("\n=== CORRECTED results: mean MASE by dataset x transform (avg over models, horizons) ===\n")
    piv = df.pivot_table(index="dataset", columns="transform", values="MASE", aggfunc="mean")
    cols = ["none", "difference", "seasonal_difference", "fractional_difference", "log", "boxcox"]
    print(piv[[c for c in cols if c in piv.columns]].round(3).to_string())
    print("\n=== Same, mean sMAPE (for continuity with old paper) ===\n")
    pivs = df.pivot_table(index="dataset", columns="transform", values="sMAPE", aggfunc="mean")
    print(pivs[[c for c in cols if c in pivs.columns]].round(3).to_string())
    df.to_csv("/home/claude/corrected_key_results.csv", index=False)
    print("\nSaved per-config rows to corrected_key_results.csv")
