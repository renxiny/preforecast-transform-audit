from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
DERIVED = REAL / "derived"
RAW = REAL / "raw" / "classic_full"
SOURCE = Path(r"D:\xuexi\yanjiusheng\预印本复现\src")
PROTOCOL = "m4-classic-full-k8-v1"
EXPECTED = {"monthly": 120, "daily": 120, "hourly": 245}
N_SERIES = sum(EXPECTED.values())
N_CELLS = N_SERIES * 1200
KEYS = ["frequency", "m4id", "horizon", "origin", "transform", "model"]
THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
import pilot_classic_models as base


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def aggregate(raw_dir: Path) -> None:
    paths = sorted(raw_dir.glob("*/*.csv"))
    if len(paths) != N_SERIES:
        raise RuntimeError(f"expected {N_SERIES} series, found {len(paths)}")
    cells = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    if len(cells) != N_CELLS or cells.duplicated(KEYS).any():
        raise ValueError(f"invalid grid: rows={len(cells)}, duplicates={cells.duplicated(KEYS).sum()}")
    if not cells.groupby("m4id").size().eq(1200).all():
        raise ValueError("at least one series differs from 1,200 cells")

    cells_path = DERIVED / "classic_cells.csv"
    runtime_path = DERIVED / "classic_runtime.csv"
    failures_path = DERIVED / "classic_failures.csv"
    cells.to_csv(cells_path, index=False)

    failures = cells[(cells.primary_success != 1) | (cells.restoration_valid != 1)].copy()
    failures["primary_failure"] = (failures.primary_success != 1).astype(int)
    failures["restoration_failure"] = (failures.restoration_valid != 1).astype(int)
    failures.to_csv(failures_path, index=False)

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
    runtime.to_csv(runtime_path, index=False)

    ok = cells[cells.primary_success == 1]
    by_frequency = {
        name: {
            "cells": int(len(group)),
            "series": int(group.m4id.nunique()),
            "model_fit_success_rate": float(group.model_fit_success.mean()),
            "primary_success_rate": float(group.primary_success.mean()),
            "restoration_valid_rate": float(group.restoration_valid.mean()),
            "runtime_s_total": float(group.runtime_s.sum()),
        }
        for name, group in cells.groupby("frequency", sort=False)
    }
    by_model = {
        name: {
            "model_fit_success_rate": float(group.model_fit_success.mean()),
            "primary_success_rate": float(group.primary_success.mean()),
            "restoration_valid_rate": float(group.restoration_valid.mean()),
        }
        for name, group in cells.groupby("model", sort=False)
    }
    by_transform = {
        name: {
            "primary_success_rate": float(group.primary_success.mean()),
            "restoration_valid_rate": float(group.restoration_valid.mean()),
            "primary_failure_count": int((group.primary_success != 1).sum()),
        }
        for name, group in cells.groupby("transform", sort=False)
    }

    source_files = {
        "transformations_fixed.py": SOURCE / "transformations_fixed.py",
        "production_run.py": SOURCE / "production_run.py",
        "shared_runner.py": THIS / "pilot_classic_models.py",
        "full_runner.py": THIS / "run_classic_full.py",
    }
    summary = {
        "created_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "scope": "M4 Arm 2 classical full grid on primary sample",
        "protocol_version": PROTOCOL,
        "series": int(cells.m4id.nunique()),
        "cells": int(len(cells)),
        "cells_expected": N_CELLS,
        "balanced_grid": bool(cells.groupby("frequency").size().to_dict() == {"monthly": 144000, "daily": 144000, "hourly": 294000}),
        "model_fit_success_rate": float(cells.model_fit_success.mean()),
        "primary_success_rate": float(cells.primary_success.mean()),
        "restoration_valid_rate": float(cells.restoration_valid.mean()),
        "status_counts": {k: int(v) for k, v in cells["status"].value_counts().items()},
        "roundtrip_status_counts": {k: int(v) for k, v in cells["roundtrip_status"].value_counts().items()},
        "mase_denominator_failures": int((cells.mase_denominator <= 1e-12).sum()),
        "MASE_quantiles_primary_success": {
            str(q): float(ok.MASE.quantile(q)) for q in [0.5, 0.9, 0.95, 0.99, 0.995, 0.999, 1.0]
        },
        "extreme_MASE": {
            "gt_1e6": int((ok.MASE > 1e6).sum()),
            "gt_1e12": int((ok.MASE > 1e12).sum()),
            "max": float(ok.MASE.max()),
        },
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
            "source_root": str(SOURCE),
            "files": {name: {"path": str(path), "sha256": sha256(path)} for name, path in source_files.items()},
        },
        "outputs": {"cells": str(cells_path), "runtime": str(runtime_path), "failures": str(failures_path)},
    }
    summary_path = REAL / "m4_classic_full_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "created_at": summary["created_at"],
        "files": {
            str(path): {"sha256": sha256(path), "size_bytes": path.stat().st_size}
            for path in [*source_files.values(), cells_path, runtime_path, failures_path, summary_path]
        },
    }
    (REAL / "m4_classic_full_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "cells": summary["cells"],
        "model_fit_success_rate": summary["model_fit_success_rate"],
        "primary_success_rate": summary["primary_success_rate"],
        "restoration_valid_rate": summary["restoration_valid_rate"],
        "runtime_hours": summary["runtime_s_total"] / 3600,
        "failures": int(len(failures)),
        "outputs": summary["outputs"],
    }, indent=2, ensure_ascii=False))

def main() -> None:
    parser = argparse.ArgumentParser(description="M4 Arm 2 classical full grid with frozen K=8")
    parser.add_argument("--sample-file", type=Path, default=DERIVED / "m4_primary_sample.csv")
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    for name in ["transformations_fixed.py", "production_run.py"]:
        if not (SOURCE / name).exists():
            raise FileNotFoundError(f"source file not found: {SOURCE / name}")
    primary = pd.read_csv(args.sample_file)
    counts = {k: int(v) for k, v in primary.frequency.value_counts().items()}
    if counts != EXPECTED or len(primary) != N_SERIES:
        raise ValueError(f"unexpected primary sample: counts={counts}, rows={len(primary)}")

    plan = {
        "protocol_version": PROTOCOL,
        "scope": "Arm 2 classic full grid on frozen primary sample",
        "sample_file": str(args.sample_file),
        "sample_file_sha256": sha256(args.sample_file),
        "sample_counts": counts,
        "series_expected": N_SERIES,
        "cells_expected": N_CELLS,
        "cells_per_series": 1200,
        "K": 8,
        "horizons": base.HORIZONS,
        "train_length": base.TRAIN_LENGTH,
        "transforms": base.TRANSFORMS,
        "models": base.MODELS,
        "runtime_projection_hours_from_pilot": 7.2837,
        "budget_hours": 12.0,
        "frequency_pooling": "none",
        "official_M4_test": False,
        "extreme_value_rule": "retain finite MASE; report median and winsorized sensitivity",
        "training_executor": "user",
        "source_files": {
            name: {"path": str(SOURCE / name), "sha256": sha256(SOURCE / name)}
            for name in ["transformations_fixed.py", "production_run.py"]
        },
        "runner_files": {
            "shared_runner": {"path": str(THIS / "pilot_classic_models.py"), "sha256": sha256(THIS / "pilot_classic_models.py")},
            "full_runner": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        },
    }
    plan_path = REAL / "m4_classic_full_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    if args.plan_only:
        return

    started = time.time()
    for frequency in ["monthly", "daily", "hourly"]:
        values = base.load_values(base.FILES[frequency])
        subset = primary[primary.frequency == frequency]
        for idx, (_, rec) in enumerate(subset.iterrows(), start=1):
            print(f"[running {frequency} {idx:03d}/{EXPECTED[frequency]:03d}] {rec.m4id}", flush=True)
            path = base.build_or_load_series(
                frequency, rec, values[rec.file_series_name], SOURCE, args.raw_dir,
                protocol_version=PROTOCOL,
            )
            print(f"[done {frequency} {idx:03d}/{EXPECTED[frequency]:03d}] {rec.m4id} -> {path}", flush=True)
    aggregate(args.raw_dir)
    print(f"full grid completed in {(time.time() - started) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
