"""Exploratory association between M4 diagnostic stability and matched benefit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[3]
DERIVED = ROOT / "data" / "real" / "derived"
KEYS = ["frequency", "m4id", "horizon", "origin"]
PAIR_KEYS = KEYS + ["model"]


def matched_set(value) -> set[str]:
    if pd.isna(value) or not str(value):
        return set()
    return set(str(value).split(";"))


def main() -> None:
    cells = pd.read_csv(
        DERIVED / "classic_cells.csv",
        low_memory=False,
        usecols=PAIR_KEYS + ["transform", "primary_success", "MASE", "sMAPE"],
    )
    diag = pd.read_csv(DERIVED / "m4_diagnostic_map.csv", usecols=KEYS + ["diagnostic_clear", "matched_transforms"])
    baseline = cells[cells["transform"].eq("none")][PAIR_KEYS + ["MASE"]].rename(columns={"MASE": "base_MASE"})
    x = cells[cells["transform"].ne("none")].merge(baseline, on=PAIR_KEYS, how="inner")
    x = x.merge(diag, on=KEYS, how="left")
    x = x[x["primary_success"].eq(1) & np.isfinite(x["MASE"]) & np.isfinite(x["base_MASE"])].copy()
    x["delta"] = x["MASE"] - x["base_MASE"]
    x["win"] = x["delta"] < 0
    x["matched"] = [
        transform in matched_set(values)
        for transform, values in zip(x["transform"], x["matched_transforms"])
    ]
    matched = x[x["diagnostic_clear"].eq(True) & x["matched"]].copy()
    series = matched.groupby(["frequency", "m4id"], sort=True).agg(
        matched_win=("win", "mean"),
        matched_median_delta=("delta", "median"),
        n_matched=("win", "size"),
    ).reset_index()
    pairs = pd.read_csv(DERIVED / "m4_b2_origin_pairs.csv")
    stability = pairs.groupby(["frequency", "m4id"], sort=True).agg(
        signature_agreement=("signature_agree", "mean"),
        match_jaccard=("match_jaccard", "mean"),
        n_pairs=("signature_agree", "size"),
    ).reset_index()
    series = series.merge(stability, on=["frequency", "m4id"], how="inner")
    series = series[series["n_matched"].ge(10)].copy()

    rows = []
    for predictor in ("signature_agreement", "match_jaccard"):
        for frequency in ("daily", "monthly", "hourly", "pooled"):
            work = series if frequency == "pooled" else series[series["frequency"].eq(frequency)]
            formula = (
                f"matched_win ~ {predictor} + C(frequency)"
                if frequency == "pooled"
                else f"matched_win ~ {predictor}"
            )
            fit = smf.ols(formula, data=work).fit(cov_type="HC3")
            ci = fit.conf_int().loc[predictor]
            rows.append({
                "predictor": predictor,
                "stratum": frequency,
                "n_series": int(len(work)),
                "slope": float(fit.params[predictor]),
                "ci_low": float(ci.iloc[0]),
                "ci_high": float(ci.iloc[1]),
                "p_value": float(fit.pvalues[predictor]),
                "r_squared": float(fit.rsquared),
            })
    out = pd.DataFrame(rows)
    out.to_csv(DERIVED / "m4_stability_benefit_association.csv", index=False)
    series.to_csv(DERIVED / "m4_series_stability_benefit.csv", index=False)
    summary = {
        "series_used": int(len(series)),
        "minimum_matched_cells": 10,
        "interpretation": "exploratory association; stability and benefit use overlapping origins and are not an independent causal test",
        "rows": out.to_dict("records"),
    }
    (DERIVED / "m4_stability_benefit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
