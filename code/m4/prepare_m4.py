from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from dateutil import parser

ROOT = Path(__file__).resolve().parents[3]
SHUJUJI = ROOT / "shujuji"
OUT = ROOT / "data" / "real"
DERIVED = OUT / "derived"
DERIVED.mkdir(parents=True, exist_ok=True)

SEED = 20261208
PRIMARY_TARGET = {"monthly": 120, "daily": 120, "hourly": 245}
PILOT_TARGET = {"monthly": 20, "daily": 20, "hourly": 20}
HORIZONS = {
    "monthly": [6, 12, 18],
    "daily": [7, 14, 28],
    "hourly": [24, 48, 96],
}
MIN_LENGTH = {"monthly": 300, "daily": 400, "hourly": 1008}
TRAIN_LENGTH = {"monthly": 120, "daily": 120, "hourly": 240}
MIN_ORIGINS = 8
MAX_ORIGINS = 8
FILES = {
    "monthly": (SHUJUJI / "m4_monthly_dataset.tsf", "M"),
    "daily": (SHUJUJI / "m4_daily_dataset.ts", "D"),
    "hourly": (SHUJUJI / "m4_hourly_dataset.ts", "H"),
}
INFO_PATH = SHUJUJI / "M4-info.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_start(value: str) -> datetime:
    value = value.strip()
    # M4 training files use YYYY-MM-DD HH-MM-SS.
    for fmt in ("%Y-%m-%d %H-%M-%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    return parser.parse(value)


def parse_info_date(value: str, target: datetime) -> datetime:
    # M4-info has both dd-mm-yy HH:MM and ISO dates with four-digit years.
    if re.match(r"^\d{4}-\d{2}-\d{2}", value):
        return parser.parse(value)
    dt = parser.parse(value, dayfirst=True)
    if dt.year > target.year + 50:
        dt = dt.replace(year=dt.year - 100)
    elif dt.year < target.year - 50:
        dt = dt.replace(year=dt.year + 100)
    return dt


def allocate(total: int, counts: dict[str, int]) -> dict[str, int]:
    if total > sum(counts.values()):
        raise ValueError(f"target {total} exceeds eligible population {sum(counts.values())}")
    names = list(counts)
    quotas = {k: total * counts[k] / sum(counts.values()) for k in names}
    allocation = {k: max(1, math.floor(quotas[k])) for k in names}
    # The minimum-one rule can exceed the target when a category is tiny.
    while sum(allocation.values()) > total:
        candidates = [k for k in names if allocation[k] > 1]
        if not candidates:
            raise ValueError("cannot satisfy minimum-one allocation")
        k = min(candidates, key=lambda x: (quotas[x] - allocation[x], x))
        allocation[k] -= 1
    remaining = total - sum(allocation.values())
    while remaining > 0:
        candidates = [k for k in names if allocation[k] < counts[k]]
        k = max(candidates, key=lambda x: (quotas[x] - allocation[x], counts[x], x))
        allocation[k] += 1
        remaining -= 1
    return allocation


def load_inventory():
    info = pd.read_csv(INFO_PATH)
    if info["M4id"].duplicated().any():
        raise ValueError("duplicate M4id in M4-info.csv")
    rows = []
    for frequency, (path, prefix) in FILES.items():
        meta = info[info["M4id"].str.startswith(prefix)].reset_index(drop=True)
        if frequency == "monthly" and len(meta) != 48000:
            raise ValueError(f"monthly metadata count {len(meta)}")
        if frequency == "daily" and len(meta) != 4227:
            raise ValueError(f"daily metadata count {len(meta)}")
        if frequency == "hourly" and len(meta) != 414:
            raise ValueError(f"hourly metadata count {len(meta)}")
        if meta is None or meta.empty:
            raise ValueError(f"no metadata for {frequency}")
        values_count = 0
        with path.open(encoding="utf-8", errors="replace") as f:
            in_data = False
            for line in f:
                line = line.strip()
                if not in_data:
                    if line == "@data":
                        in_data = True
                    continue
                if not line:
                    continue
                parts = line.split(":", 2)
                file_name, start_text, value_text = parts
                idx = values_count
                if idx >= len(meta):
                    raise ValueError(f"more series in {path.name} than metadata")
                values = np.fromstring(value_text, sep=",")
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"non-finite series {file_name}")
                row = meta.iloc[idx]
                file_date = parse_start(start_text)
                info_date = parse_info_date(str(row["StartingDate"]), file_date)
                date_ok = file_date.date() == info_date.date()
                length = int(len(values))
                diff_mae = float(np.mean(np.abs(np.diff(values)))) if length > 1 else 0.0
                max_origins = {h: max(0, int((length - TRAIN_LENGTH[frequency]) // h)) for h in HORIZONS[frequency]}
                required_length = TRAIN_LENGTH[frequency] + MAX_ORIGINS * max(HORIZONS[frequency])
                eligible = (
                    length >= max(MIN_LENGTH[frequency], required_length)
                    and min(max_origins.values()) >= MIN_ORIGINS
                    and diff_mae > 1e-12
                )
                rows.append({
                    "frequency": frequency,
                    "m4id": str(row["M4id"]),
                    "file_series_name": file_name,
                    "category": str(row["category"]),
                    "info_frequency_code": int(row["Frequency"]),
                    "seasonal_period_label": str(row["SP"]),
                    "official_horizon": int(row["Horizon"]),
                    "starting_date_file": file_date.isoformat(sep=" "),
                    "starting_date_info": info_date.isoformat(sep=" "),
                    "date_alignment_ok": bool(date_ok),
                    "length": length,
                    "train_length": TRAIN_LENGTH[frequency],
                    "required_length": required_length,
                    "all_positive": bool(np.all(values > 0)),
                    "min_value": float(values.min()),
                    "max_value": float(values.max()),
                    "diff_mae": diff_mae,
                    **{f"max_origins_h{h}": int(v) for h, v in max_origins.items()},
                    "eligible_primary": bool(eligible),
                })
                values_count += 1
        if values_count != len(meta):
            raise ValueError(f"series count mismatch for {frequency}: {values_count} vs {len(meta)}")
    inv = pd.DataFrame(rows)
    return inv


def sample_frame(inventory: pd.DataFrame):
    rng = np.random.default_rng(SEED)
    selected = []
    allocation_rows = []
    pilot_keys = []
    for frequency in ["monthly", "daily", "hourly"]:
        eligible = inventory[(inventory.frequency == frequency) & inventory.eligible_primary].copy()
        counts = eligible["category"].value_counts().to_dict()
        target = min(PRIMARY_TARGET[frequency], len(eligible))
        alloc = allocate(target, counts)
        for category, n in alloc.items():
            pool = eligible[eligible.category == category].sort_values("m4id")
            idx = rng.choice(len(pool), size=n, replace=False)
            pick = pool.iloc[np.sort(idx)].copy()
            pick["sample_role"] = "primary"
            selected.append(pick)
            allocation_rows.append({"frequency": frequency, "category": category, "eligible": int(counts[category]), "selected": int(n)})
    primary = pd.concat(selected, ignore_index=True)
    # Pilot is a stratified subset of the primary sample, not a fresh population.
    pilot_rows = []
    for frequency in ["monthly", "daily", "hourly"]:
        pool = primary[primary.frequency == frequency].copy()
        target = min(PILOT_TARGET[frequency], len(pool))
        counts = pool["category"].value_counts().to_dict()
        alloc = allocate(target, counts)
        for category, n in alloc.items():
            cat_pool = pool[pool.category == category].sort_values("m4id")
            idx = rng.choice(len(cat_pool), size=n, replace=False)
            pilot_rows.append(cat_pool.iloc[np.sort(idx)])
    pilot = pd.concat(pilot_rows, ignore_index=True)
    pilot["sample_role"] = "pilot"
    primary["is_pilot"] = primary["m4id"].isin(pilot["m4id"])
    return primary, pilot, pd.DataFrame(allocation_rows)


def main():
    info = pd.read_csv(INFO_PATH)
    inventory = load_inventory()
    primary, pilot, allocation = sample_frame(inventory)
    inventory.to_csv(DERIVED / "m4_series_inventory.csv", index=False)
    primary.to_csv(DERIVED / "m4_primary_sample.csv", index=False)
    pilot.to_csv(DERIVED / "m4_pilot_sample.csv", index=False)
    allocation.to_csv(DERIVED / "m4_sample_allocation.csv", index=False)

    source_files = {
        "M4-info.csv": INFO_PATH,
        "m4_monthly_dataset.tsf": FILES["monthly"][0],
        "m4_daily_dataset.ts": FILES["daily"][0],
        "m4_hourly_dataset.ts": FILES["hourly"][0],
    }
    source_manifest = {
        "manifest_version": "1.0",
        "created_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "workspace": str(ROOT),
        "source_note": "User-provided M4 training series; official test truth is not present in this directory.",
        "files": {
            name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
            for name, path in source_files.items()
        },
    }
    (OUT / "m4_source_manifest.json").write_text(json.dumps(source_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "created_at": source_manifest["created_at"],
        "inventory_rows": int(len(inventory)),
        "inventory_by_frequency": {k: int(v) for k, v in inventory.frequency.value_counts().items()},
        "eligible_by_frequency": {k: int(v) for k, v in inventory[inventory.eligible_primary].frequency.value_counts().items()},
        "primary_sample_by_frequency": {k: int(v) for k, v in primary.frequency.value_counts().items()},
        "pilot_sample_by_frequency": {k: int(v) for k, v in pilot.frequency.value_counts().items()},
        "primary_sample_by_category": {f"{k[0]}|{k[1]}": int(v) for k, v in primary.groupby(["frequency", "category"]).size().to_dict().items()},
        "sample_allocation": allocation.to_dict("records"),
        "decisions": {
            "claim": "internal rolling-origin external validation on M4 training series; not official M4 test",
            "primary_horizons": HORIZONS,
            "min_length": MIN_LENGTH,
            "train_length": TRAIN_LENGTH,
            "min_origins": MIN_ORIGINS,
            "max_origins": MAX_ORIGINS,
            "seed": SEED,
            "daily_seasonal_period_primary": 7,
            "daily_seasonal_period_sensitivity": 365,
            "hourly_h96_rule": "fixed train length 240 and K=8; only the 245 series of length 1008 enter the primary sample",
            "domain_rule": "stratified proportional with minimum one per available category; domain claims are descriptive, not inferential",
            "daily_filter_rule": "select M4id prefix D or SP == Daily; do not select Frequency == 1 alone",
            "log_boxcox_rule": "base M4 series are all positive in these files; injection may make values nonpositive, so applicability must be evaluated after injection",
        },
        "date_alignment_failures": int((~inventory.date_alignment_ok).sum()),
        "all_positive_by_frequency": {k: bool(v) for k, v in inventory.groupby("frequency").all_positive.all().items()},
        "files": {
            "inventory": str(DERIVED / "m4_series_inventory.csv"),
            "primary_sample": str(DERIVED / "m4_primary_sample.csv"),
            "pilot_sample": str(DERIVED / "m4_pilot_sample.csv"),
            "allocation": str(DERIVED / "m4_sample_allocation.csv"),
            "source_manifest": str(OUT / "m4_source_manifest.json"),
        },
    }
    (OUT / "m4_data_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["inventory_by_frequency", "eligible_by_frequency", "primary_sample_by_frequency", "pilot_sample_by_frequency", "date_alignment_failures", "all_positive_by_frequency"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()