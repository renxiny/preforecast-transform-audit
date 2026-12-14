from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
DERIVED = REAL / "derived"
CELLS = DERIVED / "classic_cells.csv"
PRIMARY = DERIVED / "m4_primary_sample.csv"
DEFAULT_OUT = DERIVED / "m4_diagnostic_map.csv"
PERIOD = {"monthly": 12, "daily": 7, "hourly": 24}

import pilot_classic_models as base


def safe_test(fn, x, **kwargs):
    try:
        result = fn(x, **kwargs)
        return float(result[1]), ""
    except Exception as exc:
        return np.nan, f"{type(exc).__name__}: {exc}"


def seasonal_strength(train: np.ndarray, period: int) -> float:
    if len(train) <= 2 * period:
        return np.nan
    try:
        result = STL(train, period=period, robust=True).fit()
        seasonal = np.asarray(result.seasonal, float)
        resid = np.asarray(result.resid, float)
        denominator = np.var(seasonal + resid)
        return float(max(0.0, 1.0 - np.var(resid) / max(denominator, 1e-12)))
    except Exception:
        return np.nan


def variance_ratio(train: np.ndarray) -> float:
    x = np.asarray(train, float)
    t = np.arange(len(x), dtype=float)
    slope, intercept = np.polyfit(t, x, 1)
    resid = x - (intercept + slope * t)
    blocks = np.array_split(resid, 4)
    variances = np.array([np.var(block) for block in blocks if len(block) > 1], float)
    if len(variances) < 2 or np.min(variances) <= 1e-12:
        return np.nan
    return float(np.max(variances) / np.min(variances))


def break_sup_t(train: np.ndarray) -> float:
    x = np.asarray(train, float)
    t = np.arange(len(x), dtype=float)
    slope, intercept = np.polyfit(t, x, 1)
    resid = x - (intercept + slope * t)
    candidates = range(max(2, int(0.2 * len(x))), min(len(x) - 2, int(0.8 * len(x))))
    best = 0.0
    for cut in candidates:
        left = resid[:cut]
        right = resid[cut:]
        se = np.sqrt(np.var(left) / len(left) + np.var(right) / len(right) + 1e-12)
        best = max(best, abs(np.mean(left) - np.mean(right)) / se)
    return float(best)


def classify(adf_p, kpss_p, adf_ct_p, kpss_trend_p, fs, vr, bt):
    adf_reject = np.isfinite(adf_p) and adf_p < 0.05
    kpss_reject = np.isfinite(kpss_p) and kpss_p < 0.05
    if not adf_reject and kpss_reject:
        stationarity = "unit_root"
    elif adf_reject and not kpss_reject:
        stationarity = "stationary_or_trend"
    elif adf_reject and kpss_reject:
        stationarity = "conflict"
    else:
        stationarity = "inconclusive"
    trend_stationary = bool(np.isfinite(adf_ct_p) and adf_ct_p < 0.05 and np.isfinite(kpss_trend_p) and kpss_trend_p > 0.05)
    seasonal_strong = bool(np.isfinite(fs) and fs > 0.6)
    variance_hetero = bool(np.isfinite(vr) and vr > 3.0)
    break_suspected = bool(np.isfinite(bt) and bt > 3.0)
    matched = []
    if stationarity == "unit_root":
        matched += ["difference", "log+difference"]
    if trend_stationary:
        matched += ["linear_detrend", "stl_detrend"]
    if seasonal_strong:
        matched += ["seasonal_difference", "log+seasonal_difference"]
    if variance_hetero:
        matched += ["log", "boxcox"]
    matched = list(dict.fromkeys(matched))
    clear = stationarity in {"unit_root", "stationary_or_trend"}
    signature = f"{stationarity}|S{int(seasonal_strong)}|V{int(variance_hetero)}|B{int(break_suspected)}"
    return {
        "adf_p": adf_p, "kpss_p": kpss_p, "adf_ct_p": adf_ct_p, "kpss_trend_p": kpss_trend_p,
        "seasonal_strength": fs, "variance_ratio": vr, "break_sup_t": bt,
        "stationarity_class": stationarity, "trend_stationary": trend_stationary,
        "seasonal_strong": seasonal_strong, "variance_hetero": variance_hetero,
        "break_suspected": break_suspected, "diagnostic_signature": signature,
        "diagnostic_clear": clear, "matched_transforms": ";".join(matched),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Build M4 diagnostic maps from fixed rolling-origin windows")
    parser.add_argument("--cells", type=Path, default=CELLS)
    parser.add_argument("--primary", type=Path, default=PRIMARY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-windows", type=int, default=0)
    args = parser.parse_args()

    cells = pd.read_csv(args.cells, usecols=["frequency", "m4id", "horizon", "origin", "train_start", "train_end", "test_start", "test_end"])
    windows = cells.drop_duplicates(["frequency", "m4id", "horizon", "origin"]).reset_index(drop=True)
    if args.max_windows:
        windows = windows.head(args.max_windows).copy()
    primary = pd.read_csv(args.primary)
    name_map = primary.set_index("m4id").file_series_name.to_dict()
    values_by_frequency = {f: base.load_values(base.FILES[f]) for f in ["monthly", "daily", "hourly"]}

    rows = []
    for i, rec in windows.iterrows():
        frequency = rec.frequency
        values = values_by_frequency[frequency][name_map[rec.m4id]]
        train = values[int(rec.train_start):int(rec.train_end)]
        adf_p, adf_err = safe_test(adfuller, train, regression="c", autolag="AIC")
        kpss_p, kpss_err = safe_test(kpss, train, regression="c", nlags="auto")
        adf_ct_p, adf_ct_err = safe_test(adfuller, train, regression="ct", autolag="AIC")
        kpss_trend_p, kpss_trend_err = safe_test(kpss, train, regression="ct", nlags="auto")
        fs = seasonal_strength(train, PERIOD[frequency])
        vr = variance_ratio(train)
        bt = break_sup_t(train)
        result = classify(adf_p, kpss_p, adf_ct_p, kpss_trend_p, fs, vr, bt)
        result.update({
            "frequency": frequency,
            "m4id": rec.m4id,
            "horizon": int(rec.horizon),
            "origin": int(rec.origin),
            "train_start": int(rec.train_start),
            "train_end": int(rec.train_end),
            "test_start": int(rec.test_start),
            "test_end": int(rec.test_end),
            "train_length": int(len(train)),
            "test_error": "; ".join(e for e in [adf_err, kpss_err, adf_ct_err, kpss_trend_err] if e),
        })
        rows.append(result)
        if (i + 1) % 250 == 0:
            print(f"diagnosed {i + 1}/{len(windows)} windows", flush=True)

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} windows to {args.out}")


if __name__ == "__main__":
    main()
