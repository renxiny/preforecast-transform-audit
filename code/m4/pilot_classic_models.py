from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
DERIVED = REAL / "derived"
RAW = REAL / "raw" / "classic_pilot"
DEFAULT_SOURCE = Path(r"D:\xuexi\yanjiusheng\预印本复现\src")
FILES = {
    "monthly": ROOT / "shujuji" / "m4_monthly_dataset.tsf",
    "daily": ROOT / "shujuji" / "m4_daily_dataset.ts",
    "hourly": ROOT / "shujuji" / "m4_hourly_dataset.ts",
}
TRAIN_LENGTH = {"monthly": 120, "daily": 120, "hourly": 240}
HORIZONS = {"monthly": [6, 12, 18], "daily": [7, 14, 28], "hourly": [24, 48, 96]}
SEASONAL_PERIOD = {"monthly": 12, "daily": 7, "hourly": 24}
K = 8
MODELS = ["ar", "arima", "ets", "ucm", "gb"]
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
PROTOCOL_VERSION = "m4-classic-pilot-k8-v1"
CELLS_PER_SERIES = len(TRANSFORMS) * len(MODELS) * 24
KEYS = ["frequency", "m4id", "horizon", "origin", "transform", "model"]
COLUMNS = [
    "protocol_version", "frequency", "m4id", "category", "horizon", "origin",
    "transform", "model", "series_length", "train_start", "train_end", "test_start",
    "test_end", "train_length", "test_length", "input_positive", "uses_log_boxcox",
    "log_boxcox_eligible", "transform_fit_success", "model_fit_success", "primary_success",
    "inverse_success", "restoration_valid", "status", "roundtrip_status", "error",
    "MASE", "sMAPE", "mase_denominator", "mase_denominator_ok", "roundtrip_tolerance",
    "max_abs_roundtrip_error", "max_rel_roundtrip_error", "d_hat", "boxcox_lambda",
    "log_offset", "runtime_s", "forecast_sha256",
]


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


def roundtrip_tolerance(transform: str) -> float:
    return 1e-5 if "fractional_difference" in transform else 1e-6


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


def audit_roundtrip(engine, test, chain) -> dict:
    try:
        future_transformed = engine.forward_with_state(test, chain)
        if not np.all(np.isfinite(future_transformed)):
            return {"status": "nonfinite_forward", "ok": 0}
        restored = engine.invert_forecast(future_transformed, chain)
        if not np.all(np.isfinite(restored)):
            return {"status": "nonfinite_restored", "ok": 0}
        max_abs = float(np.max(np.abs(restored - test)))
        scale = max(1.0, float(np.ptp(test)))
        max_rel = max_abs / scale
        tol = roundtrip_tolerance(chain[0].kind if len(chain) == 1 else "+".join(s.kind for s in chain))
        status = "ok" if max_rel <= tol else "roundtrip_tolerance_failed"
        return {
            "status": status,
            "ok": int(status == "ok"),
            "max_abs_roundtrip_error": max_abs,
            "max_rel_roundtrip_error": max_rel,
            "roundtrip_tolerance": tol,
        }
    except Exception as exc:
        return {"status": "roundtrip_exception", "ok": 0, "error": f"{type(exc).__name__}: {exc}"}


def build_or_load_series(
    frequency: str,
    rec: pd.Series,
    values: np.ndarray,
    source_root: Path,
    raw_dir: Path,
    protocol_version: str = PROTOCOL_VERSION,
) -> Path:
    path = raw_dir / frequency / f"{rec.m4id}.csv"
    if path.exists():
        existing = pd.read_csv(path, usecols=["protocol_version"] + KEYS)
        versions = set(existing["protocol_version"].dropna().astype(str))
        if versions != {protocol_version}:
            raise ValueError(f"stale checkpoint protocol at {path}: {sorted(versions)}")
        if len(existing) != CELLS_PER_SERIES or existing.duplicated(KEYS).any():
            raise ValueError(f"incomplete or duplicate checkpoint at {path}; remove it before rerunning")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(source_root))
    from production_run import bank, mase, smape
    from transformations_fixed import FixedTransformEngine

    warnings.filterwarnings("ignore")
    engine = FixedTransformEngine(seasonal_period=SEASONAL_PERIOD[frequency])
    rows = []
    for horizon in HORIZONS[frequency]:
        required = TRAIN_LENGTH[frequency] + K * horizon
        if len(values) < required:
            raise ValueError(f"{rec.m4id} length {len(values)} < required {required}")
        start_offset = len(values) - required
        for origin in range(K):
            test_start = start_offset + TRAIN_LENGTH[frequency] + origin * horizon
            test_end = test_start + horizon
            train_start = test_start - TRAIN_LENGTH[frequency]
            train_end = test_start
            train = values[train_start:train_end]
            test = values[test_start:test_end]
            input_positive = bool(np.all(train > 0))
            denominator = float(np.mean(np.abs(np.diff(train))))
            denominator_ok = int(denominator > 1e-12)
            fitted = engine.fit_transform(train, names=TRANSFORMS)

            for transform in TRANSFORMS:
                transformed, chain = fitted[transform]
                transform_ok = int(
                    transformed is not None
                    and chain
                    and chain[0].kind != "FAILED"
                    and np.all(np.isfinite(transformed))
                )
                transform_error = ""
                if not transform_ok:
                    if chain and hasattr(chain[0], "msg"):
                        transform_error = f"transform_fit_failed: {chain[0].msg}"
                    else:
                        transform_error = "transform_fit_failed: nonfinite transformed train"
                d_hat, boxcox_lambda, log_offset = state_diag(chain) if chain else (np.nan, np.nan, np.nan)
                roundtrip = (
                    audit_roundtrip(engine, test, chain)
                    if transform_ok
                    else {"status": "not_run", "ok": 0}
                )
                roundtrip_error = roundtrip.get("error", "")

                forecasts = {}
                bank_elapsed = 0.0
                bank_error = ""
                if transform_ok:
                    started = time.perf_counter()
                    try:
                        forecasts = bank(transformed, horizon)
                    except Exception as exc:
                        bank_error = f"bank_failed: {type(exc).__name__}: {exc}"
                    bank_elapsed = time.perf_counter() - started
                runtime_share = bank_elapsed / len(MODELS)

                for model in MODELS:
                    status = "ok"
                    error = transform_error or bank_error or roundtrip_error
                    model_fit_success = 0
                    primary_success = 0
                    inverse_success = 0
                    restoration_valid = 0
                    mase_value = np.nan
                    smape_value = np.nan
                    forecast_hash = ""
                    if not transform_ok:
                        status = "transform_fit_failed"
                    elif model not in forecasts:
                        status = "model_fit_failed" if not bank_error else "bank_failed"
                        error = error or "model_absent_from_bank"
                    else:
                        model_fit_success = 1
                        forecast_transformed = np.asarray(forecasts[model], dtype=float)
                        if forecast_transformed.shape != (horizon,):
                            status = "forecast_shape_error"
                            error = f"expected shape {(horizon,)}, got {forecast_transformed.shape}"
                        elif not np.all(np.isfinite(forecast_transformed)):
                            status = "nonfinite_transformed_forecast"
                        else:
                            try:
                                restored = engine.invert_forecast(forecast_transformed, chain)
                                if np.all(np.isfinite(restored)):
                                    inverse_success = 1
                                    forecast_hash = hashlib.sha256(restored.tobytes()).hexdigest()[:16]
                                    if not denominator_ok:
                                        status = "mase_denominator_failure"
                                    else:
                                        mase_value = float(mase(test, restored, train))
                                        smape_value = float(smape(test, restored))
                                        if np.isfinite(mase_value) and np.isfinite(smape_value):
                                            primary_success = 1
                                            status = "ok"
                                        else:
                                            status = "nonfinite_metric"
                                else:
                                    status = "nonfinite_restored_forecast"
                            except Exception as exc:
                                status = "inverse_failed"
                                error = f"{type(exc).__name__}: {exc}"
                    restoration_valid = int(primary_success == 1 and roundtrip.get("ok", 0) == 1)
                    rows.append({
                        "protocol_version": protocol_version,
                        "frequency": frequency,
                        "m4id": rec.m4id,
                        "category": rec.category,
                        "horizon": horizon,
                        "origin": origin,
                        "transform": transform,
                        "model": model,
                        "series_length": int(len(values)),
                        "train_start": int(train_start),
                        "train_end": int(train_end),
                        "test_start": int(test_start),
                        "test_end": int(test_end),
                        "train_length": int(len(train)),
                        "test_length": int(len(test)),
                        "input_positive": input_positive,
                        "uses_log_boxcox": transform in LOG_BOXCOX_TRANSFORMS,
                        "log_boxcox_eligible": int(transform in LOG_BOXCOX_TRANSFORMS and input_positive),
                        "transform_fit_success": transform_ok,
                        "model_fit_success": model_fit_success,
                        "primary_success": primary_success,
                        "inverse_success": inverse_success,
                        "restoration_valid": restoration_valid,
                        "status": status,
                        "roundtrip_status": roundtrip["status"],
                        "error": error,
                        "MASE": mase_value,
                        "sMAPE": smape_value,
                        "mase_denominator": denominator,
                        "mase_denominator_ok": denominator_ok,
                        "roundtrip_tolerance": roundtrip.get("roundtrip_tolerance", roundtrip_tolerance(transform)),
                        "max_abs_roundtrip_error": roundtrip.get("max_abs_roundtrip_error", np.nan),
                        "max_rel_roundtrip_error": roundtrip.get("max_rel_roundtrip_error", np.nan),
                        "d_hat": d_hat,
                        "boxcox_lambda": boxcox_lambda,
                        "log_offset": log_offset,
                        "runtime_s": runtime_share,
                        "forecast_sha256": forecast_hash,
                    })
    out = pd.DataFrame(rows, columns=COLUMNS)
    out.to_csv(path, index=False)
    return path


def aggregate(raw_dir: Path, expected_series: int, source_root: Path) -> None:
    paths = sorted(raw_dir.glob("*/*.csv"))
    if len(paths) != expected_series:
        raise RuntimeError(f"expected {expected_series} completed series, found {len(paths)}")
    cells = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    if cells.duplicated(KEYS).any():
        raise ValueError("duplicate grid keys in completed pilot outputs")
    expected_cells = expected_series * CELLS_PER_SERIES
    if len(cells) != expected_cells:
        raise ValueError(f"expected {expected_cells} cells, found {len(cells)}")
    DERIVED.mkdir(parents=True, exist_ok=True)
    cells_path = DERIVED / "pilot_classic_cells.csv"
    cells.to_csv(cells_path, index=False)

    failures = cells[(cells.primary_success != 1) | (cells.restoration_valid != 1)].copy()
    failures["primary_failure"] = (failures.primary_success != 1).astype(int)
    failures["restoration_failure"] = (failures.restoration_valid != 1).astype(int)
    failures.to_csv(DERIVED / "pilot_failures.csv", index=False)

    runtime = (
        cells.groupby(["frequency", "transform", "model", "horizon"], dropna=False)
        .agg(
            cells=("model", "size"),
            model_fit_success=("model_fit_success", "sum"),
            primary_success=("primary_success", "sum"),
            restoration_valid=("restoration_valid", "sum"),
            runtime_s_total=("runtime_s", "sum"),
            runtime_s_mean=("runtime_s", "mean"),
            runtime_s_p50=("runtime_s", "median"),
            runtime_s_p95=("runtime_s", lambda x: float(x.quantile(0.95))),
            runtime_s_max=("runtime_s", "max"),
        )
        .reset_index()
    )
    runtime["model_fit_success_rate"] = runtime.model_fit_success / runtime.cells
    runtime["primary_success_rate"] = runtime.primary_success / runtime.cells
    runtime["restoration_valid_rate"] = runtime.restoration_valid / runtime.cells
    runtime.to_csv(DERIVED / "pilot_runtime.csv", index=False)

    by_frequency = {}
    for frequency, group in cells.groupby("frequency", sort=False):
        by_frequency[frequency] = {
            "cells": int(len(group)),
            "model_fit_success_rate": float(group.model_fit_success.mean()),
            "primary_success_rate": float(group.primary_success.mean()),
            "restoration_valid_rate": float(group.restoration_valid.mean()),
            "runtime_s_total": float(group.runtime_s.sum()),
        }
    by_model = {}
    for model, group in cells.groupby("model", sort=False):
        by_model[model] = {
            "cells": int(len(group)),
            "model_fit_success_rate": float(group.model_fit_success.mean()),
            "primary_success_rate": float(group.primary_success.mean()),
            "restoration_valid_rate": float(group.restoration_valid.mean()),
        }
    by_transform = {}
    for transform, group in cells.groupby("transform", sort=False):
        by_transform[transform] = {
            "cells": int(len(group)),
            "primary_success_rate": float(group.primary_success.mean()),
            "restoration_valid_rate": float(group.restoration_valid.mean()),
            "failure_count": int((group.primary_success != 1).sum()),
        }
    source_files = {
        "transformations_fixed.py": source_root / "transformations_fixed.py",
        "production_run.py": source_root / "production_run.py",
    }
    summary = {
        "created_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "scope": "M4 classical-model pilot; descriptive runtime and failure audit; no main effect",
        "runtime_definition": "per-cell runtime is bank() training time divided equally across five models; transform fitting and metric computation are excluded",
        "protocol_version": PROTOCOL_VERSION,
        "series": int(cells.m4id.nunique()),
        "cells": int(len(cells)),
        "cells_expected": int(expected_cells),
        "balanced_grid": bool(len(cells) == expected_cells and cells.groupby("m4id").size().eq(CELLS_PER_SERIES).all()),
        "model_fit_success_rate": float(cells.model_fit_success.mean()),
        "primary_success_rate": float(cells.primary_success.mean()),
        "restoration_valid_rate": float(cells.restoration_valid.mean()),
        "status_counts": {k: int(v) for k, v in cells["status"].value_counts().items()},
        "roundtrip_status_counts": {k: int(v) for k, v in cells["roundtrip_status"].value_counts().items()},
        "mase_denominator_failures": int((cells.mase_denominator_ok != 1).sum()),
        "log_boxcox_availability": {
            "eligible": int(cells.log_boxcox_eligible.sum()),
            "cells": int(cells.uses_log_boxcox.sum()),
            "availability": float(cells[cells.uses_log_boxcox == 1].log_boxcox_eligible.mean()),
        },
        "by_frequency": by_frequency,
        "by_model": by_model,
        "by_transform": by_transform,
        "runtime_s_total": float(cells.runtime_s.sum()),
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": version("scipy"),
            "statsmodels_version": version("statsmodels"),
            "lightgbm_version": version("lightgbm"),
        },
        "source": {
            "source_root": str(source_root),
            "files": {name: {"path": str(path), "sha256": sha256(path)} for name, path in source_files.items()},
        },
        "outputs": {
            "cells": str(cells_path),
            "runtime": str(DERIVED / "pilot_runtime.csv"),
            "failures": str(DERIVED / "pilot_failures.csv"),
        },
    }
    summary_path = REAL / "m4_classic_pilot_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_path = REAL / "m4_classic_pilot_manifest.json"
    manifest = {
        "created_at": summary["created_at"],
        "files": {
            str(path): {"sha256": sha256(path), "size_bytes": path.stat().st_size}
            for path in [
                source_files["transformations_fixed.py"],
                source_files["production_run.py"],
                cells_path,
                DERIVED / "pilot_runtime.csv",
                DERIVED / "pilot_failures.csv",
                summary_path,
            ]
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "cells": summary["cells"],
        "model_fit_success_rate": summary["model_fit_success_rate"],
        "primary_success_rate": summary["primary_success_rate"],
        "restoration_valid_rate": summary["restoration_valid_rate"],
        "failures": int(len(failures)),
        "outputs": summary["outputs"],
    }, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="M4 classical-model pilot with frozen K=8")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--pilot-file", type=Path, default=DERIVED / "m4_pilot_sample.csv")
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    for name in ["transformations_fixed.py", "production_run.py"]:
        path = args.source_root / name
        if not path.exists():
            raise FileNotFoundError(f"source file not found: {path}")
    pilot = pd.read_csv(args.pilot_file)
    unique_series = int(pilot.m4id.nunique())
    expected_cells = unique_series * CELLS_PER_SERIES
    plan = {
        "protocol_version": PROTOCOL_VERSION,
        "pilot_series": unique_series,
        "pilot_by_frequency": {k: int(v) for k, v in pilot.frequency.value_counts().items()},
        "K": K,
        "horizons": HORIZONS,
        "train_length": TRAIN_LENGTH,
        "transforms": TRANSFORMS,
        "models": MODELS,
        "cells_expected": expected_cells,
        "cells_per_series": CELLS_PER_SERIES,
        "source_root": str(args.source_root),
        "pilot_file": str(args.pilot_file),
        "pilot_file_sha256": sha256(args.pilot_file),
        "source_files": {
            name: {"path": str(args.source_root / name), "sha256": sha256(args.source_root / name)}
            for name in ["transformations_fixed.py", "production_run.py"]
        },
        "primary_endpoint": "finite original-scale forecast with successful inverse, finite MASE/sMAPE, and nonzero MASE denominator",
        "restoration_endpoint": "primary success plus origin-aware exact-future round-trip within frozen tolerance",
        "runtime_definition": "per-cell runtime is bank() training time divided equally across five models; transform fitting and metric computation are excluded",
        "main_effect_reporting": False,
        "training_executor": "user",
    }
    plan_path = REAL / "m4_classic_pilot_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    if args.plan_only:
        return

    started = time.time()
    for frequency in ["monthly", "daily", "hourly"]:
        values_by_name = load_values(FILES[frequency])
        for idx, (_, rec) in enumerate(pilot[pilot.frequency == frequency].iterrows(), start=1):
            print(f"[running {frequency} {idx:02d}/20] {rec.m4id}", flush=True)
            path = build_or_load_series(
                frequency, rec, values_by_name[rec.file_series_name], args.source_root, args.raw_dir
            )
            print(f"[done {frequency} {idx:02d}/20] {rec.m4id} -> {path}", flush=True)

    aggregate(args.raw_dir, unique_series, args.source_root)
    print(f"pilot completed in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()


