"""M4 series-cluster inference and robust sMAPE diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
DERIVED = REAL / "derived"
GENERATED = ROOT / "data" / "generated"
BOOT = 10_000
SEED = 20261210
KEYS = ["frequency", "m4id", "horizon", "origin"]
PAIR_KEYS = KEYS + ["model"]


def matched_set(value) -> set[str]:
    if pd.isna(value) or not str(value):
        return set()
    return set(str(value).split(";"))


def cluster_rate_ci(frame: pd.DataFrame, event_col: str, seed: int) -> tuple[float, float, float, int, int]:
    cluster = frame.groupby("m4id", sort=True)[event_col].agg(["sum", "count"]).reset_index()
    if cluster.empty:
        return np.nan, np.nan, np.nan, 0, 0
    point = float(cluster["sum"].sum() / cluster["count"].sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cluster), size=(BOOT, len(cluster)))
    sums = cluster["sum"].to_numpy(dtype=float)[idx].sum(axis=1)
    counts = cluster["count"].to_numpy(dtype=int)[idx].sum(axis=1)
    draws = sums / counts
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), int(len(cluster)), int(len(frame))


def write_tex(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def main() -> None:
    cells = pd.read_csv(
        DERIVED / "classic_cells.csv",
        low_memory=False,
        usecols=PAIR_KEYS + ["transform", "primary_success", "MASE", "sMAPE"],
    )
    diag = pd.read_csv(DERIVED / "m4_diagnostic_map.csv", usecols=KEYS + ["diagnostic_clear", "matched_transforms"])
    baseline = cells[cells["transform"].eq("none")][PAIR_KEYS + ["MASE", "sMAPE"]].rename(
        columns={"MASE": "base_MASE", "sMAPE": "base_sMAPE"}
    )
    x = cells[cells["transform"].ne("none")].merge(baseline, on=PAIR_KEYS, how="inner")
    x = x.merge(diag, on=KEYS, how="left")
    x = x[
        x["primary_success"].eq(1)
        & np.isfinite(x["MASE"])
        & np.isfinite(x["base_MASE"])
        & np.isfinite(x["sMAPE"])
        & np.isfinite(x["base_sMAPE"])
    ].copy()
    x["delta_MASE"] = x["MASE"] - x["base_MASE"]
    x["delta_sMAPE"] = x["sMAPE"] - x["base_sMAPE"]
    x["win"] = x["delta_MASE"] < 0
    x["harm"] = x["delta_MASE"] > 0
    x["smape_win"] = x["delta_sMAPE"] < 0
    x["smape_harm"] = x["delta_sMAPE"] > 0
    x["matched"] = [
        transform in matched_set(values)
        for transform, values in zip(x["transform"], x["matched_transforms"])
    ]

    cluster_rows = []
    diag_clear = x[x["diagnostic_clear"].eq(True)].copy()
    for frequency, group in diag_clear.groupby("frequency", sort=True):
        for matched in (False, True):
            selected = group[group["matched"].eq(matched)]
            for metric, event in (
                ("win_rate", "win"),
                ("harm_rate", "harm"),
                ("smape_win_rate", "smape_win"),
                ("smape_harm_rate", "smape_harm"),
            ):
                point, low, high, n_series, n_cells = cluster_rate_ci(selected, event, SEED + len(cluster_rows))
                cluster_rows.append({
                    "frequency": frequency,
                    "matched": matched,
                    "metric": metric,
                    "point": point,
                    "ci_low": low,
                    "ci_high": high,
                    "n_series": n_series,
                    "n_cells": n_cells,
                })
    cluster = pd.DataFrame(cluster_rows)
    cluster.to_csv(DERIVED / "m4_cluster_ci.csv", index=False)

    unconditional_smape = (
        x.groupby(["frequency", "transform"], sort=True)
        .agg(
            n=("delta_sMAPE", "size"),
            median_delta_sMAPE=("delta_sMAPE", "median"),
            win_rate=("smape_win", "mean"),
            harm_rate=("smape_harm", "mean"),
        )
        .reset_index()
    )
    unconditional_smape.to_csv(DERIVED / "m4_smape_by_transform.csv", index=False)

    matched_smape = (
        diag_clear.groupby(["frequency", "matched"], sort=True)
        .agg(
            n=("delta_sMAPE", "size"),
            median_delta_sMAPE=("delta_sMAPE", "median"),
            win_rate=("smape_win", "mean"),
            harm_rate=("smape_harm", "mean"),
        )
        .reset_index()
    )
    matched_smape.to_csv(DERIVED / "m4_smape_matched.csv", index=False)

    lines = []
    for _, row in cluster.iterrows():
        lines.append(
            f"{row['frequency'].capitalize()} & {'matched' if row['matched'] else 'mismatched'} & "
            f"\\code{{{row['metric'].replace('_', r'\_')}}} & {row['point']*100:.2f}\\% "
            f"[{row['ci_low']*100:.2f}, {row['ci_high']*100:.2f}] \\\\"
        )
    text = "\n".join([
        r"\begin{longtable}{@{}lllrr@{}}",
        r"\caption{M4 diagnostic-matched win, harm, and sMAPE-direction rates with series-cluster bootstrap intervals. Origins are nested within series.} \\",
        r"\toprule",
        r"Frequency & Group & Metric & Estimate & 95\% cluster CI \\",
        r"\midrule",
        r"\endhead",
    ]) + "\n" + "\n".join(lines) + "\n" + r"\bottomrule" + "\n" + r"\end{longtable}" + "\n"
    write_tex(GENERATED / "m4_cluster_ci_table.tex", text)

    summary = {
        "bootstrap_draws": BOOT,
        "rows_used": int(len(x)),
        "diagnostic_clear_rows": int(len(diag_clear)),
        "cluster_rows": int(len(cluster)),
        "outputs": ["m4_cluster_ci.csv", "m4_smape_by_transform.csv", "m4_smape_matched.csv"],
    }
    (DERIVED / "m4_cluster_smape_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
