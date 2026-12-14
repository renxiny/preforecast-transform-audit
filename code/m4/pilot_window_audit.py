from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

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


def main():
    pilot = pd.read_csv(DERIVED / "m4_pilot_sample.csv")
    rows = []
    for frequency in ["monthly", "daily", "hourly"]:
        values_by_name = load_values(frequency)
        for _, rec in pilot[pilot.frequency == frequency].iterrows():
            values = values_by_name[rec.file_series_name]
            for horizon in HORIZONS[frequency]:
                required = TRAIN_LENGTH[frequency] + K * horizon
                if len(values) < required:
                    rows.append({
                        "frequency": frequency,
                        "m4id": rec.m4id,
                        "category": rec.category,
                        "horizon": horizon,
                        "status": "series_too_short",
                        "required_length": required,
                        "length": len(values),
                    })
                    continue
                start_offset = len(values) - required
                for origin in range(K):
                    test_start = start_offset + TRAIN_LENGTH[frequency] + origin * horizon
                    test_end = test_start + horizon
                    train_start = test_start - TRAIN_LENGTH[frequency]
                    train_end = test_start
                    train = values[train_start:train_end]
                    test = values[test_start:test_end]
                    diff_mae = float(np.mean(np.abs(np.diff(train))))
                    rows.append({
                        "frequency": frequency,
                        "m4id": rec.m4id,
                        "category": rec.category,
                        "horizon": horizon,
                        "origin": origin,
                        "status": "ok" if diff_mae > 1e-12 else "zero_mase_denominator",
                        "length": int(len(values)),
                        "train_start": int(train_start),
                        "train_end": int(train_end),
                        "test_start": int(test_start),
                        "test_end": int(test_end),
                        "train_length": int(len(train)),
                        "test_length": int(len(test)),
                        "mase_denominator": diff_mae,
                        "all_train_positive": bool(np.all(train > 0)),
                        "all_test_positive": bool(np.all(test > 0)),
                    })
    audit = pd.DataFrame(rows)
    audit.to_csv(DERIVED / "pilot_window_audit.csv", index=False)
    ok = audit[audit.status.eq("ok")]
    summary = {
        "series": int(pilot.shape[0]),
        "windows": int(len(audit)),
        "ok_windows": int(len(ok)),
        "status_counts": {k: int(v) for k, v in audit.status.value_counts().items()},
        "by_frequency": {k: int(v) for k, v in audit.groupby("frequency").size().items()},
        "by_horizon": {str(k): int(v) for k, v in audit.groupby("horizon").size().items()},
        "train_length_mean": float(ok.train_length.mean()) if len(ok) else None,
        "train_length_min": int(ok.train_length.min()) if len(ok) else None,
        "train_length_max": int(ok.train_length.max()) if len(ok) else None,
        "zero_mase_denominator": int((audit.mase_denominator <= 1e-12).sum()) if len(audit) else 0,
        "all_train_positive": bool(ok.all_train_positive.all()) if len(ok) else None,
        "all_test_positive": bool(ok.all_test_positive.all()) if len(ok) else None,
        "min_mase_denominator": float(ok.mase_denominator.min()) if len(ok) else None,
        "max_mase_denominator": float(ok.mase_denominator.max()) if len(ok) else None,
    }
    (REAL / "m4_pilot_window_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()