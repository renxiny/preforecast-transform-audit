from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Formal balanced-design variance partition for deep seed offsets.")
    parser.add_argument(
        "--paper-root",
        type=Path,
        default=Path(r"D:\xuexi\yanjiusheng\非平稳\boundary_paper"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"D:\xuexi\yanjiusheng\预印本复现\fuxian\output\formal_variance_20261212"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.paper_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    source = root / "data" / "derived" / "deep_seed_unit_effects.csv"
    frame = pd.read_csv(source)
    frame["dgp"] = frame["dgp"].astype(str)
    frame["rep"] = frame["rep"].astype(int)
    frame["offset"] = frame["offset"].astype(int)
    frame["model"] = frame["model"].astype(str)
    frame["horizon"] = frame["horizon"].astype(int)

    rows = []
    for (model, horizon), group in frame.groupby(["model", "horizon"], sort=True):
        total_ss = float(((group["effect"] - group["effect"].mean()) ** 2).sum())
        model_fit = smf.ols(
            "effect ~ C(dgp) + C(offset) + C(dgp):C(offset) + C(dgp):C(rep)",
            data=group,
        ).fit()
        table = anova_lm(model_fit, typ=2)
        term_map = {
            "C(dgp)": "dgp",
            "C(offset)": "offset_main",
            "C(dgp):C(offset)": "dgp_x_offset",
            "C(dgp):C(rep)": "rep_within_dgp",
            "Residual": "residual",
        }
        row = {"model": model, "horizon": int(horizon), "n_obs": int(len(group)), "total_ss": total_ss}
        for term, label in term_map.items():
            ss = float(table.loc[term, "sum_sq"])
            row[f"{label}_ss"] = ss
            row[f"{label}_share"] = ss / total_ss if total_ss > 0 else np.nan
            row[f"{label}_df"] = int(table.loc[term, "df"])
            p_value = table.loc[term, "PR(>F)"]
            row[f"{label}_p"] = float(p_value) if pd.notna(p_value) else np.nan
        rows.append(row)

    result = pd.DataFrame(rows)
    result.to_csv(out / "deep_variance_partition.csv", index=False)
    result.to_csv(root / "data" / "derived" / "deep_variance_partition.csv", index=False)

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Model & $h$ & DGP & Seed main & DGP $\times$ seed & Replication & Residual\\",
        r"\midrule",
    ]
    for row in result.itertuples(index=False):
        lines.append(
            f"{row.model.upper()} & {row.horizon} & {100 * row.dgp_share:.1f}\\% & "
            f"{100 * row.offset_main_share:.2f}\\% & {100 * row.dgp_x_offset_share:.2f}\\% & "
            f"{100 * row.rep_within_dgp_share:.1f}\\% & {100 * row.residual_share:.1f}\\% \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Balanced-design ANOVA variance partition of the matched-versus-mismatched effect within each deep model--horizon stratum. Seed main is the offset main effect; DGP $\times$ seed is the DGP--offset interaction; replication is nested within DGP; residual is the offset--replication interaction. Shares sum to 100\% within each row.}",
            r"\label{tab:variance-partition}",
            r"\end{table}",
        ]
    )
    (root / "data" / "generated" / "deep_variance_partition_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    summary = {
        "source": str(source),
        "n_effect_units": int(len(frame)),
        "n_offsets": int(frame["offset"].nunique()),
        "n_dgp": int(frame["dgp"].nunique()),
        "n_rep": int(frame["rep"].nunique()),
        "method": "balanced-design Type II ANOVA sum-of-squares partition",
        "seed_main_share_range": [
            float(result["offset_main_share"].min()),
            float(result["offset_main_share"].max()),
        ],
        "dgp_x_seed_share_range": [
            float(result["dgp_x_offset_share"].min()),
            float(result["dgp_x_offset_share"].max()),
        ],
        "rep_share_range": [
            float(result["rep_within_dgp_share"].min()),
            float(result["rep_within_dgp_share"].max()),
        ],
        "residual_share_range": [
            float(result["residual_share"].min()),
            float(result["residual_share"].max()),
        ],
    }
    (out / "deep_variance_partition.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
