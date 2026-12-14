from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[3]
DERIVED = ROOT / "data" / "real" / "derived"
CELLS = DERIVED / "classic_cells.csv"
MAP = DERIVED / "m4_diagnostic_map.csv"
KEYS = ["frequency", "m4id", "horizon", "origin"]
PAIR_KEYS = KEYS + ["model"]


def winsor_mean(x, low=0.05, high=0.95):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan
    lo, hi = np.quantile(x, [low, high])
    return float(np.mean(np.clip(x, lo, hi)))


def matched_set(value):
    return set(str(value).split(";")) if pd.notna(value) and str(value) else set()


def main():
    parser = argparse.ArgumentParser(description="B1 matched contrast and B2 diagnostic-map stability")
    parser.add_argument("--cells", type=Path, default=CELLS)
    parser.add_argument("--map", type=Path, default=MAP)
    parser.add_argument("--out", type=Path, default=DERIVED)
    args = parser.parse_args()
    cells = pd.read_csv(args.cells, low_memory=False)
    diag = pd.read_csv(args.map)

    baseline = cells[cells["transform"].eq("none")][PAIR_KEYS + ["MASE"]].rename(columns={"MASE": "base_MASE"})
    x = cells[cells["transform"].ne("none")].merge(baseline, on=PAIR_KEYS, how="inner")
    x = x.merge(diag[KEYS + ["diagnostic_clear", "matched_transforms"]], on=KEYS, how="left")
    x = x[(x["primary_success"] == 1) & np.isfinite(x["base_MASE"]) & x["diagnostic_clear"].eq(True)].copy()
    x["matched"] = [t in matched_set(s) for t, s in zip(x["transform"], x["matched_transforms"])]
    x["delta"] = x["MASE"] - x["base_MASE"]
    x["win"] = x["delta"] < 0
    x["harm"] = x["delta"] > 0

    b1 = x.groupby(["frequency", "matched"]).agg(
        n=("delta", "size"),
        mean_delta=("delta", "mean"),
        winsor_mean_delta=("delta", winsor_mean),
        median_delta=("delta", "median"),
        win_rate=("win", "mean"),
        harm_rate=("harm", "mean"),
    ).reset_index()
    b1.to_csv(args.out / "m4_b1_matched_summary.csv", index=False)

    b1_transform = x.groupby(["frequency", "transform", "matched"]).agg(
        n=("delta", "size"),
        mean_delta=("delta", "mean"),
        winsor_mean_delta=("delta", winsor_mean),
        median_delta=("delta", "median"),
        win_rate=("win", "mean"),
        harm_rate=("harm", "mean"),
    ).reset_index()
    b1_transform.to_csv(args.out / "m4_b1_by_transform.csv", index=False)

    pairs = []
    for (frequency, m4id, horizon), group in diag.groupby(["frequency", "m4id", "horizon"]):
        by_origin = {int(r.origin): r for _, r in group.iterrows()}
        for odd in [0, 2, 4, 6]:
            for even in [1, 3, 5, 7]:
                if odd not in by_origin or even not in by_origin:
                    continue
                so, se = by_origin[odd], by_origin[even]
                mo, me = matched_set(so.matched_transforms), matched_set(se.matched_transforms)
                union = mo | me
                jac = len(mo & me) / len(union) if union else 1.0
                pairs.append({
                    "frequency": frequency,
                    "m4id": m4id,
                    "horizon": horizon,
                    "signature_agree": int(so.diagnostic_signature == se.diagnostic_signature),
                    "signature_odd": so.diagnostic_signature,
                    "signature_even": se.diagnostic_signature,
                    "match_jaccard": jac,
                })
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(args.out / "m4_b2_origin_pairs.csv", index=False)

    b2 = []
    for frequency, group in pairs.groupby("frequency"):
        p = float(group.signature_agree.astype(int).mean())
        try:
            kappa = float(cohen_kappa_score(group.signature_odd, group.signature_even))
        except Exception:
            kappa = np.nan
        b2.append({
            "frequency": frequency,
            "pairs": int(len(group)),
            "signature_agreement": p,
            "matched_set_jaccard": float(group.match_jaccard.mean()),
            "cohen_kappa": kappa,
        })
    b2 = pd.DataFrame(b2)
    b2.to_csv(args.out / "m4_b2_stability.csv", index=False)

    summary = {
        "b1_rows": int(len(x)),
        "b2_pairs": int(len(pairs)),
        "b1": b1.to_dict("records"),
        "b2": b2.to_dict("records"),
    }
    (args.out / "m4_b1_b2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
