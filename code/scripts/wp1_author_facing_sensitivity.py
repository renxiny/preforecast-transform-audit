from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SPECS = {
    "primary": set(),
    "exclude_boxcox": {"boxcox"},
    "exclude_difference": {"difference"},
    "exclude_fractional_difference": {"fractional_difference"},
    "exclude_linear_detrend": {"linear_detrend"},
    "exclude_log": {"log"},
    "exclude_log+difference": {"log+difference"},
    "exclude_log+seasonal_difference": {"log+seasonal_difference"},
    "exclude_seasonal_difference": {"seasonal_difference"},
    "exclude_stl_detrend": {"stl_detrend"},
    "exclude_log_boxcox_family": {
        "boxcox",
        "log",
        "log+difference",
        "log+seasonal_difference",
    },
    "exclude_trend_sensitive": set(),
}
TREND_SENSITIVE = {
    "linear_trend",
    "quadratic_trend",
    "trend_seasonal",
    "trend_break",
    "random_walk_drift",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute classical gap sensitivity with identity excluded from mismatch."
    )
    parser.add_argument(
        "--paper-root",
        type=Path,
        default=Path(r"D:\xuexi\yanjiusheng\非平稳\boundary_paper"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"D:\xuexi\yanjiusheng\预印本复现\fuxian\output\wp1_author_facing_20261212"),
    )
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261212)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.paper_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    paths = sorted((root / "data" / "classic" / "raw").glob("replication_log_rep*.csv"))
    if len(paths) != 30:
        raise RuntimeError(f"Expected 30 classical replication files, found {len(paths)}")
    columns = ["dgp", "transform", "model", "horizon", "rep", "MASE", "sMAPE", "status"]
    frame = pd.concat([pd.read_csv(path, usecols=columns) for path in paths], ignore_index=True)
    frame = frame[
        frame["status"].eq("ok")
        & np.isfinite(frame["MASE"])
        & np.isfinite(frame["sMAPE"])
    ].copy()

    cell_summary = pd.read_csv(root / "data" / "deep" / "analysis" / "cell_summary.csv")
    author_map = {
        dgp: set(group.loc[group["matched"].astype(bool), "transform"].astype(str))
        for dgp, group in cell_summary.groupby("dgp")
    }
    frame["matched"] = [
        transform in author_map.get(dgp, set())
        for dgp, transform in zip(frame["dgp"], frame["transform"])
    ]

    all_transforms = set(frame["transform"].unique())
    rng = np.random.default_rng(args.seed)
    rows = []
    for spec, excluded in SPECS.items():
        subset = frame[frame["transform"].isin(all_transforms - excluded)]
        if spec == "exclude_trend_sensitive":
            subset = subset[~subset["dgp"].isin(TREND_SENSITIVE)]
        effects = []
        for _, group in subset.groupby("rep"):
            matched = group[group["matched"]]
            mismatched = group[(~group["matched"]) & group["transform"].ne("none")]
            if matched.empty or mismatched.empty:
                continue
            effects.append(float(mismatched["MASE"].mean() - matched["MASE"].mean()))
        effects = np.asarray(effects, dtype=float)
        draws = rng.choice(effects, size=(args.bootstrap, len(effects)), replace=True).mean(axis=1)
        rows.append(
            {
                "specification": spec,
                "n_cells": int(len(subset)),
                "effect": float(effects.mean()),
                "ci_low": float(np.quantile(draws, 0.025)),
                "ci_high": float(np.quantile(draws, 0.975)),
                "bootstrap_draws": int(args.bootstrap),
                "seed": int(args.seed),
                "mismatch_definition": "transformed_only_excludes_identity",
            }
        )

    result = pd.DataFrame(rows)
    result.to_csv(out / "classic_gap_sensitivity_author_facing.csv", index=False)
    derived = root / "data" / "derived" / "classic_gap_sensitivity_author_facing.csv"
    result.to_csv(derived, index=False)

    lines = [
        r"\begin{longtable}{@{}lrr@{}}",
        r"\caption{Classical-track gap sensitivity with the no-processing identity excluded from the mismatched group. Replication bootstrap resamples the 30 replications.} \\",
        r"\toprule",
        r"Specification & Cells & Replication effect [95\% CI] \\",
        r"\midrule",
        r"\endhead",
    ]
    for row in result.itertuples(index=False):
        name = "\\code{" + row.specification.replace("_", r"\_") + "}" if row.specification != "primary" else "\\code{primary}"
        lines.append(f"{name} & {row.n_cells:,} & {row.effect:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}] \\\\")
    lines.extend([r"\bottomrule", r"\end{longtable}"])
    (root / "data" / "generated" / "classic_gap_sensitivity_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
