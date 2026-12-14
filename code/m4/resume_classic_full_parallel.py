from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
RAW = REAL / "raw" / "classic_full"
SAMPLE = REAL / "derived" / "m4_primary_sample.csv"

import pilot_classic_models as base
import run_classic_full as full


def _run_one(task: tuple[str, dict]) -> str:
    frequency, rec = task
    values = base.load_values(base.FILES[frequency])
    row = pd.Series(rec)
    return str(base.build_or_load_series(
        frequency,
        row,
        values[row.file_series_name],
        full.SOURCE,
        RAW,
        protocol_version=full.PROTOCOL,
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel resume for missing full-grid series")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    sample = pd.read_csv(SAMPLE)
    done = {path.stem for path in RAW.glob("*/*.csv")}
    tasks = []
    for _, rec in sample.iterrows():
        if rec.m4id not in done:
            tasks.append((rec.frequency, rec.to_dict()))
    print(f"completed={len(done)} expected={len(sample)} missing={len(tasks)} workers={args.workers}")
    print("missing_ids=" + ",".join(task[1]["m4id"] for task in tasks))
    if args.plan_only:
        return

    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(_run_one, task): task for task in tasks}
        for future in as_completed(future_map):
            task = future_map[future]
            result = future.result()
            completed += 1
            print(f"[done {completed}/{len(tasks)}] {task[1]['m4id']} -> {result}", flush=True)

    full.aggregate(RAW)
    print(f"parallel resume complete: {completed} series", flush=True)


if __name__ == "__main__":
    main()
