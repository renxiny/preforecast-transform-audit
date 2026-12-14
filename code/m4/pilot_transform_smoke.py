from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
DERIVED = REAL / "derived"
DEFAULT_SOURCE = Path(r"D:\xuexi\yanjiusheng\预印本复现\src")
FILES = {
    "monthly": ROOT / "shujuji" / "m4_monthly_dataset.tsf",
    "daily": ROOT / "shujuji" / "m4_daily_dataset.ts",
    "hourly": ROOT / "shujuji" / "m4_hourly_dataset.ts",
}
TRAIN_LENGTH = {"monthly": 120, "daily": 120, "hourly": 240}
K = 8
HORIZONS = {"monthly": [6, 12, 18], "daily": [7, 14, 28], "hourly": [24, 48, 96]}
SEASONAL_PERIOD = {"monthly": 12, "daily": 7, "hourly": 24}
TRANSFORMS = [
    "none",
    "difference",
    "seasonal_difference",
    "fractional_difference",
    "log",
    "boxcox",
    "linear_detrend",
    "stl_detrend",
    "log+difference",
    "log+seasonal_difference",
]
LOG_BOXCOX_TRANSFORMS = {"log", "boxcox", "log+difference", "log+seasonal_difference"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_values(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with path.open(encoding="utf-8", errors="replace") as f:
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


def state_diag(chain) -> tuple[float, float, float]:
    d_hat = np.nan
    boxcox_lambda = np.nan
    log_offset = np.nan
    for state in chain:
        if state.kind == "fractional_difference":
            d_hat = float(state.d)
        elif state.kind == "boxcox":
            boxcox_lambda = float(state.lmbda)
        elif state.kind == "log":
            log_offset = float(state.shift)
    return d_hat, boxcox_lambda, log_offset


def tolerance(transform: str) -> float:
    return 1e-5 if "fractional_difference" in transform else 1e-6


def main() -> None:
    parser = argparse.ArgumentParser(description="M4 pilot transform/inverse smoke audit")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--pilot-file", type=Path, default=DERIVED / "m4_pilot_sample.csv")
    parser.add_argument("--out", type=Path, default=DERIVED / "pilot_transform_smoke.csv")
    parser.add_argument("--summary", type=Path, default=REAL / "m4_transform_smoke_summary.json")
    parser.add_argument("--manifest", type=Path, default=REAL / "m4_transform_smoke_manifest.json")
    args = parser.parse_args()

    source_file = args.source_root / "transformations_fixed.py"
    if not source_file.exists():
        raise FileNotFoundError(f"transform source not found: {source_file}")
    sys.path.insert(0, str(args.source_root))
    from transformations_fixed import FixedTransformEngine

    pilot = pd.read_csv(args.pilot_file)
    rows = []
    started = time.time()
    for frequency in ["monthly", "daily", "hourly"]:
        values_by_name = load_values(FILES[frequency])
        engine = FixedTransformEngine(seasonal_period=SEASONAL_PERIOD[frequency])
        for _, rec in pilot[pilot.frequency == frequency].iterrows():
            values = values_by_name[rec.file_series_name]
            for horizon in HORIZONS[frequency]:
                required = TRAIN_LENGTH[frequency] + K * horizon
                if len(values) < required:
                    raise ValueError(f"{rec.m4id} is shorter than required length {required}")
                start_offset = len(values) - required
                for origin in range(K):
                    test_start = start_offset + TRAIN_LENGTH[frequency] + origin * horizon
                    test_end = test_start + horizon
                    train_start = test_start - TRAIN_LENGTH[frequency]
                    train = values[train_start:test_start]
                    test = values[test_start:test_end]
                    input_positive = bool(np.all(train > 0))
                    fitted = engine.fit_transform(train, names=TRANSFORMS)
                    for transform in TRANSFORMS:
                        cell_started = time.perf_counter()
                        transformed, chain = fitted[transform]
                        status = "ok"
                        error = ""
                        forward_success = 0
                        inverse_success = 0
                        max_abs_error = np.nan
                        max_rel_error = np.nan
                        if transformed is None or not chain or chain[0].kind == "FAILED":
                            status = "transform_fit_failed"
                            error = chain[0].msg if chain and hasattr(chain[0], "msg") else "unknown"
                        elif not np.all(np.isfinite(transformed)):
                            status = "nonfinite_transformed"
                        else:
                            try:
                                future_transformed = engine.forward_with_state(test, chain)
                                forward_success = int(np.all(np.isfinite(future_transformed)))
                                restored = engine.invert_forecast(future_transformed, chain)
                                inverse_success = int(np.all(np.isfinite(restored)))
                                if not forward_success:
                                    status = "nonfinite_forward"
                                elif not inverse_success:
                                    status = "nonfinite_restored"
                                else:
                                    max_abs_error = float(np.max(np.abs(restored - test)))
                                    scale = max(1.0, float(np.ptp(test)))
                                    max_rel_error = max_abs_error / scale
                                    if max_rel_error > tolerance(transform):
                                        status = "roundtrip_tolerance_failed"
                            except Exception as exc:
                                status = "inverse_failed"
                                error = f"{type(exc).__name__}: {exc}"
                        elapsed = time.perf_counter() - cell_started
                        d_hat, boxcox_lambda, log_offset = state_diag(chain)
                        rows.append({
                            "frequency": frequency,
                            "m4id": rec.m4id,
                            "category": rec.category,
                            "horizon": horizon,
                            "origin": origin,
                            "transform": transform,
                            "uses_log_boxcox": transform in LOG_BOXCOX_TRANSFORMS,
                            "input_positive": input_positive,
                            "train_length": int(len(train)),
                            "test_length": int(len(test)),
                            "transform_fit_success": int(transformed is not None and chain and chain[0].kind != "FAILED"),
                            "forward_success": forward_success,
                            "inverse_success": inverse_success,
                            "status": status,
                            "error": error,
                            "max_abs_roundtrip_error": max_abs_error,
                            "max_rel_roundtrip_error": max_rel_error,
                            "roundtrip_tolerance": tolerance(transform),
                            "d_hat": d_hat,
                            "boxcox_lambda": boxcox_lambda,
                            "log_offset": log_offset,
                            "runtime_s": elapsed,
                        })

    smoke = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    smoke.to_csv(args.out, index=False)
    ok = smoke[smoke.status.eq("ok")]
    failures = smoke[~smoke.status.eq("ok")]
    eligible_windows = smoke[smoke.uses_log_boxcox].drop_duplicates(
        ["frequency", "m4id", "horizon", "origin"]
    )
    by_transform = {}
    for transform, group in smoke.groupby("transform", sort=False):
        group_ok = group[group["status"].eq("ok")]
        by_transform[transform] = {
            "cells": int(len(group)),
            "ok": int(len(group_ok)),
            "failures": int((~group["status"].eq("ok")).sum()),
            "failure_rate": float((~group["status"].eq("ok")).mean()),
            "fit_success": int(group.transform_fit_success.sum()),
            "inverse_success": int(group.inverse_success.sum()),
            "runtime_s_total": float(group.runtime_s.sum()),
            "runtime_s_p50": float(group.runtime_s.quantile(0.50)),
            "runtime_s_p95": float(group.runtime_s.quantile(0.95)),
            "max_rel_roundtrip_error": float(group_ok.max_rel_roundtrip_error.max()) if group_ok.shape[0] else None,
        }
    by_frequency = {}
    for frequency, group in smoke.groupby("frequency", sort=False):
        by_frequency[frequency] = {
            "cells": int(len(group)),
            "ok": int(group.status.eq("ok").sum()),
            "failures": int((~group["status"].eq("ok")).sum()),
            "failure_rate": float((~group["status"].eq("ok")).mean()),
            "runtime_s_total": float(group.runtime_s.sum()),
        }
    summary = {
        "created_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "scope": "pilot preprocessing transform/inverse audit; no forecasting model training",
        "pilot_series": int(len(pilot)),
        "windows": int(len(smoke.drop_duplicates(["frequency", "m4id", "horizon", "origin"]))),
        "transforms": TRANSFORMS,
        "cells": int(len(smoke)),
        "ok": int(len(ok)),
        "failures": int(len(failures)),
        "status_counts": {k: int(v) for k, v in smoke.status.value_counts().items()},
        "by_frequency": by_frequency,
        "by_transform": by_transform,
        "log_boxcox": {
            "eligible_windows": int(eligible_windows.input_positive.sum()),
            "total_windows": int(len(eligible_windows)),
            "availability": float(eligible_windows.input_positive.mean()),
            "rule": "eligibility is concluded from all training values > 0; no imputation or offset classification is applied in this audit",
        },
        "boxcox_lambda": {
            "count": int(smoke.boxcox_lambda.notna().sum()),
            "min": float(smoke.boxcox_lambda.min()),
            "median": float(smoke.boxcox_lambda.median()),
            "max": float(smoke.boxcox_lambda.max()),
        },
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": version("scipy"),
            "statsmodels_version": version("statsmodels"),
        },
        "source": {
            "transform_source": str(source_file),
            "transform_source_sha256": sha256(source_file),
        },
        "runtime_s_total": round(time.time() - started, 3),
        "output": str(args.out),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "created_at": summary["created_at"],
        "files": {
            str(path): {"sha256": sha256(path), "size_bytes": path.stat().st_size}
            for path in [source_file, args.pilot_file, args.out, args.summary]
        },
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()



