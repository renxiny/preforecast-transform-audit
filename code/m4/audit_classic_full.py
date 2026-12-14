from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
DERIVED = REAL / "derived"
RAW = REAL / "raw" / "classic_full"
TRANSFORMS = [
    "none", "difference", "seasonal_difference", "fractional_difference", "log",
    "boxcox", "linear_detrend", "stl_detrend", "log+difference", "log+seasonal_difference",
]
MODELS = ["ar", "arima", "ets", "ucm", "gb"]
KEYS = ["frequency", "m4id", "horizon", "origin", "transform", "model"]
CELLS_PER_SERIES = len(TRANSFORMS) * len(MODELS) * 3 * 8


def main() -> None:
    cells_path = DERIVED / "classic_cells.csv"
    runtime_path = DERIVED / "classic_runtime.csv"
    failures_path = DERIVED / "classic_failures.csv"
    summary_path = REAL / "m4_classic_full_summary.json"
    plan_path = REAL / "m4_classic_full_plan.json"
    primary_path = DERIVED / "m4_primary_sample.csv"

    cells = pd.read_csv(cells_path)
    runtime = pd.read_csv(runtime_path)
    failures = pd.read_csv(failures_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    primary = pd.read_csv(primary_path)

    checks = {}
    checks["cells_expected"] = bool(len(cells) == plan["cells_expected"] == 582000)
    checks["keys_unique"] = bool(not cells.duplicated(KEYS).any())
    series_sizes = cells.groupby("m4id").size()
    checks["series_complete"] = bool(
        cells.m4id.nunique() == 485
        and series_sizes.shape[0] == 485
        and series_sizes.eq(CELLS_PER_SERIES).all()
    )
    checks["frequency_balanced"] = bool(cells.groupby("frequency").size().to_dict() == {"monthly": 144000, "daily": 144000, "hourly": 294000})
    checks["frequency_horizon_balanced"] = bool(cells.groupby(["frequency", "horizon"]).size().to_dict() == {("monthly", 6): 48000, ("monthly", 12): 48000, ("monthly", 18): 48000, ("daily", 7): 48000, ("daily", 14): 48000, ("daily", 28): 48000, ("hourly", 24): 98000, ("hourly", 48): 98000, ("hourly", 96): 98000})
    checks["transform_balanced"] = bool(cells.groupby("transform").size().eq(58200).all())
    checks["model_balanced"] = bool(cells.groupby("model").size().eq(116400).all())
    checks["origins_complete"] = bool(sorted(cells.origin.unique().tolist()) == list(range(8)))

    checkpoint_paths = sorted(RAW.glob("*/*.csv"))
    checkpoint_counts = []
    checkpoint_duplicates = 0
    checkpoint_protocols = set()
    for path in checkpoint_paths:
        frame = pd.read_csv(path, usecols=["protocol_version"] + KEYS)
        checkpoint_counts.append(len(frame))
        checkpoint_duplicates += int(frame.duplicated(KEYS).sum())
        checkpoint_protocols.update(frame.protocol_version.dropna().astype(str).unique())
    checks["raw_checkpoints"] = bool(len(checkpoint_paths) == 485)
    checks["raw_checkpoint_rows"] = bool(len(checkpoint_counts) == 485 and set(checkpoint_counts) == {CELLS_PER_SERIES})
    checks["raw_checkpoint_unique"] = bool(checkpoint_duplicates == 0)
    checks["raw_protocol"] = bool(checkpoint_protocols == {plan["protocol_version"]})
    raw_all = pd.concat([pd.read_csv(path) for path in checkpoint_paths], ignore_index=True)
    raw_cmp = raw_all.sort_values(KEYS).reset_index(drop=True)
    cell_cmp = cells.sort_values(KEYS).reset_index(drop=True)
    raw_equal = bool(raw_cmp[KEYS].equals(cell_cmp[KEYS]))
    raw_derived_max_rel_error = 0.0
    for column in raw_cmp.columns:
        if column in KEYS:
            continue
        left = raw_cmp[column]
        right = cell_cmp[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            x = left.to_numpy(dtype=float)
            y = right.to_numpy(dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            if finite.any():
                denominator = np.maximum(np.maximum(np.abs(x[finite]), np.abs(y[finite])), 1.0)
                raw_derived_max_rel_error = max(
                    raw_derived_max_rel_error,
                    float(np.max(np.abs(x[finite] - y[finite]) / denominator)),
                )
            raw_equal = raw_equal and bool(np.allclose(x, y, equal_nan=True, rtol=1e-12, atol=1e-12))
        else:
            raw_equal = raw_equal and bool(left.fillna("__NA__").astype(str).equals(right.fillna("__NA__").astype(str)))
    checks["raw_matches_derived"] = raw_equal

    primary_ok = cells[cells["primary_success"].eq(1)]
    restoration_ok = cells[cells["restoration_valid"].eq(1)]
    checks["primary_metrics_finite"] = bool(
        np.isfinite(primary_ok.MASE).all() and np.isfinite(primary_ok.sMAPE).all()
    )
    checks["primary_denominator_valid"] = bool((cells.mase_denominator > 1e-12).all())
    checks["primary_implies_fit_and_inverse"] = bool(
        ((primary_ok.model_fit_success == 1) & (primary_ok.inverse_success == 1)).all()
    )
    checks["restoration_implies_primary"] = bool((restoration_ok.primary_success == 1).all())

    expected_failure_keys = set(
        cells.loc[(cells.primary_success != 1) | (cells.restoration_valid != 1), KEYS]
        .itertuples(index=False, name=None)
    )
    actual_failure_keys = set(failures[KEYS].itertuples(index=False, name=None))
    checks["failure_table_complete"] = bool(expected_failure_keys == actual_failure_keys)

    runtime_recomputed = (
        cells.groupby(["frequency", "transform", "model", "horizon"])
        .agg(
            cells=("model", "size"),
            runtime_s_total=("runtime_s", "sum"),
            runtime_s_mean=("runtime_s", "mean"),
            runtime_s_p50=("runtime_s", "median"),
            runtime_s_p95=("runtime_s", lambda x: float(x.quantile(0.95))),
            runtime_s_max=("runtime_s", "max"),
        )
        .reset_index()
    )
    runtime_sorted = runtime.sort_values(["frequency", "transform", "model", "horizon"]).reset_index(drop=True)
    recomputed_sorted = runtime_recomputed.sort_values(["frequency", "transform", "model", "horizon"]).reset_index(drop=True)
    checks["runtime_table_reproduced"] = bool(
        np.allclose(runtime_sorted.runtime_s_total, recomputed_sorted.runtime_s_total)
        and np.allclose(runtime_sorted.runtime_s_mean, recomputed_sorted.runtime_s_mean)
    )

    model_fit_rate = float(cells.model_fit_success.mean())
    primary_rate = float(cells.primary_success.mean())
    restoration_rate = float(cells.restoration_valid.mean())
    checks["model_fit_gate"] = bool(model_fit_rate >= 0.70)
    checks["primary_success_gate"] = bool(primary_rate >= 0.95)

    runtime_by_frequency = cells.groupby("frequency").runtime_s.sum()
    series_by_frequency = cells.groupby("frequency").m4id.nunique()
    per_series_runtime = runtime_by_frequency / series_by_frequency
    primary_counts = primary.groupby("frequency").size()
    projected_seconds = float(sum(per_series_runtime[f] * primary_counts[f] for f in ["monthly", "daily", "hourly"]))
    checks["runtime_budget_planning"] = bool(projected_seconds / 3600 <= 12.0)

    boxcox = cells[cells["transform"].eq("boxcox")]
    extreme = primary_ok[primary_ok.MASE > 1e6]
    extreme_by_transform = {k: int(v) for k, v in extreme.groupby("transform").size().items()}
    warning_flags = {
        "boxcox_restoration_failures": int((boxcox.restoration_valid != 1).sum()),
        "boxcox_restoration_failure_rate": float((boxcox.restoration_valid != 1).mean()),
        "fractional_arima_fit_failures": int(((cells["transform"] == "fractional_difference") & (cells["model"] == "arima") & (cells["model_fit_success"] == 0)).sum()),
        "extreme_mase_gt_1e6": int(len(extreme)),
        "extreme_mase_gt_1e12": int((primary_ok.MASE > 1e12).sum()),
        "max_success_MASE": float(primary_ok.MASE.max()),
        "extreme_by_transform": extreme_by_transform,
    }
    blockers = [name for name in [
        "cells_expected", "keys_unique", "series_complete", "frequency_balanced",
        "frequency_horizon_balanced", "transform_balanced", "model_balanced", "origins_complete",
        "raw_checkpoints", "raw_checkpoint_rows", "raw_checkpoint_unique", "raw_protocol",
        "raw_matches_derived", "primary_metrics_finite", "primary_denominator_valid",
        "primary_implies_fit_and_inverse", "restoration_implies_primary", "failure_table_complete",
        "runtime_table_reproduced", "model_fit_gate", "primary_success_gate",
    ] if not checks[name]]

    audit = {
        "created_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "scope": "post-run audit of M4 classical full grid; no model training; no hash checks",
        "decision": "GO_FOR_PAPER_ANALYSIS_WITH_CAVEATS" if not blockers else "NO_GO",
        "blockers": blockers,
        "checks": checks,
        "raw_derived_max_relative_difference": raw_derived_max_rel_error,
        "success_rates": {
            "model_fit": model_fit_rate,
            "primary": primary_rate,
            "restoration_valid": restoration_rate,
        },
        "failure_accounting": {
            "primary_failures": int((cells.primary_success != 1).sum()),
            "restoration_only_failures": int(((cells.primary_success == 1) & (cells.restoration_valid != 1)).sum()),
            "failure_table_rows": int(len(failures)),
            "mase_denominator_failures": int((cells.mase_denominator <= 1e-12).sum()),
        },
        "runtime": {
            "full_grid_seconds": float(runtime_by_frequency.sum()),
            "full_grid_hours": float(runtime_by_frequency.sum()) / 3600,
            "planning_budget_hours": 12.0,
            "budget_hours": 12.0,
        },
        "warnings": warning_flags,
    }
    audit_path = REAL / "audit" / "m4_classic_full_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "decision": audit["decision"],
        "blockers": blockers,
        "success_rates": audit["success_rates"],
        "runtime_hours": audit["runtime"],
        "warnings": warning_flags,
        "output": str(audit_path),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
