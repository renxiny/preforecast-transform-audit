from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.structural import UnobservedComponents

ROOT = Path(__file__).resolve().parents[3]
SHUJUJI = ROOT / "shujuji"
REAL = ROOT / "data" / "real"
DERIVED = REAL / "derived"
FILES = {
    "monthly": SHUJUJI / "m4_monthly_dataset.tsf",
    "daily": SHUJUJI / "m4_daily_dataset.ts",
    "hourly": SHUJUJI / "m4_hourly_dataset.ts",
}
TRAIN_LENGTH = {"monthly": 120, "daily": 120, "hourly": 240}
K = 8
HORIZONS = {"monthly": [6, 12, 18], "daily": [7, 14, 28], "hourly": [24, 48, 96]}

warnings.filterwarnings("ignore")


def load_values(frequency: str):
    out = {}
    with FILES[frequency].open(encoding="utf-8", errors="replace") as f:
        in_data = False
        for line in f:
            line = line.strip()
            if not in_data:
                if line == "@data":
                    in_data = True
                continue
            if line:
                name, _, values = line.split(":", 2)
                out[name] = np.fromstring(values, sep=",")
    return out


def mase(actual, pred, train):
    denom = np.mean(np.abs(np.diff(train)))
    return float(np.mean(np.abs(actual - pred)) / max(denom, 1e-12))


def smape(actual, pred):
    return float(np.mean(2.0 * np.abs(actual - pred) / np.maximum(np.abs(actual) + np.abs(pred), 1e-12)))


def fit_ar(train, h):
    best = None
    for lags in (1, 2, 5):
        for trend in ("n", "c", "ct"):
            try:
                model = AutoReg(train, lags=lags, trend=trend).fit()
                pred_in = model.predict(start=lags, end=len(train) - 1)
                score = np.sqrt(np.mean((pred_in - train[lags:]) ** 2))
                if best is None or score < best[0]:
                    best = (score, model)
            except Exception:
                pass
    if best is None:
        raise RuntimeError("AR failed")
    return np.asarray(best[1].predict(start=len(train), end=len(train) + h - 1), float)


def fit_arima(train, h):
    return np.asarray(ARIMA(train, order=(2, 1, 2)).fit(method_kwargs={"maxiter": 15}).forecast(h), float)


def fit_ets(train, h):
    return np.asarray(ExponentialSmoothing(train, trend="add").fit().forecast(h), float)


def fit_ucm(train, h):
    return np.asarray(UnobservedComponents(train, level="local linear trend").fit(disp=False, maxiter=15, method="lbfgs").forecast(h), float)


def fit_gb(train, h):
    lookback = 12
    if len(train) <= lookback + 5:
        raise ValueError("too short for GB")
    X = np.array([train[i - lookback:i] for i in range(lookback, len(train))])
    y = np.array([train[i] for i in range(lookback, len(train))])
    model = lgb.LGBMRegressor(n_estimators=100, num_leaves=15, max_depth=5, learning_rate=0.1, min_child_samples=5, verbose=-1)
    model.fit(X, y)
    hist = list(train[-lookback:])
    out = []
    for _ in range(h):
        value = float(model.predict(np.array(hist[-lookback:]).reshape(1, -1))[0])
        out.append(value)
        hist.append(value)
    return np.asarray(out, float)


def main():
    pilot = pd.read_csv(DERIVED / "m4_pilot_sample.csv")
    rows = []
    models = {"ar": fit_ar, "arima": fit_arima, "ets": fit_ets, "ucm": fit_ucm, "gb": fit_gb}
    for frequency in ["monthly", "daily", "hourly"]:
        values_by_name = load_values(frequency)
        first = pilot[pilot.frequency == frequency].head(5)
        for _, rec in first.iterrows():
            values = values_by_name[rec.file_series_name]
            for horizon in HORIZONS[frequency]:
                required = TRAIN_LENGTH[frequency] + K * horizon
                start_offset = len(values) - required
                for origin in (0, 7):
                    test_start = start_offset + TRAIN_LENGTH[frequency] + origin * horizon
                    test_end = test_start + horizon
                    train_start = test_start - TRAIN_LENGTH[frequency]
                    train = values[train_start:test_start]
                    test = values[test_start:test_end]
                    for model_name, fitter in models.items():
                        t0 = time.perf_counter()
                        status = "ok"
                        err = ""
                        pred = None
                        try:
                            pred = fitter(train, horizon)
                            if len(pred) != horizon or not np.all(np.isfinite(pred)):
                                status = "nonfinite_or_wrong_length"
                        except Exception as exc:
                            status = "fit_failed"
                            err = f"{type(exc).__name__}: {exc}"
                        elapsed = time.perf_counter() - t0
                        row = {
                            "frequency": frequency,
                            "m4id": rec.m4id,
                            "category": rec.category,
                            "horizon": horizon,
                            "origin": origin,
                            "model": model_name,
                            "status": status,
                            "runtime_s": elapsed,
                            "error": err,
                            "train_length": len(train),
                        }
                        if status == "ok":
                            row["MASE"] = mase(test, pred, train)
                            row["sMAPE"] = smape(test, pred)
                        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(DERIVED / "pilot_model_smoke.csv", index=False)
    ok = out[out.status.eq("ok")]
    summary = {
        "cells": int(len(out)),
        "ok": int(len(ok)),
        "failures": int(len(out) - len(ok)),
        "status_counts": {k: int(v) for k, v in out.status.value_counts().items()},
        "runtime_by_model": {k: {"mean": float(v.runtime_s.mean()), "p95": float(v.runtime_s.quantile(0.95)), "max": float(v.runtime_s.max())} for k, v in out.groupby("model")},
        "runtime_by_frequency": {k: {"mean": float(v.runtime_s.mean()), "p95": float(v.runtime_s.quantile(0.95)), "max": float(v.runtime_s.max())} for k, v in out.groupby("frequency")},
        "mase_by_model": {k: {"mean": float(v.MASE.mean()), "median": float(v.MASE.median())} for k, v in ok.groupby("model")},
        "output": str(DERIVED / "pilot_model_smoke.csv"),
    }
    (REAL / "m4_model_smoke_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
