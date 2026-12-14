from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["frequency", "m4id", "horizon", "origin"]
PAIR_KEYS = KEYS + ["model"]
BOOT = 10000
SEED = 20261212


def matched_set(value) -> set[str]:
    if pd.isna(value) or not str(value):
        return set()
    return set(str(value).split(";"))


def cluster_summary(group: pd.DataFrame, event: str) -> tuple[float, pd.Series, pd.Series]:
    cluster = group.groupby("m4id")[event].agg(["sum", "count"]).reset_index()
    point = float(cluster["sum"].sum() / cluster["count"].sum())
    return point, cluster["sum"], cluster["count"]


def main() -> None:
    parser = argparse.ArgumentParser(description="M4 frequency heterogeneity contrasts.")
    parser.add_argument("--paper-root", type=Path, default=Path(r"D:\xuexi\yanjiusheng\非平稳\boundary_paper"))
    parser.add_argument("--out", type=Path, default=Path(r"D:\xuexi\yanjiusheng\预印本复现\fuxian\output\m4_frequency_contrast_20261212"))
    args = parser.parse_args()
    root = args.paper_root.resolve(); out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(root / "data/real/derived/classic_cells.csv", low_memory=False,
                        usecols=PAIR_KEYS + ["transform", "primary_success", "MASE"])
    diag = pd.read_csv(root / "data/real/derived/m4_diagnostic_map.csv", usecols=KEYS + ["diagnostic_clear", "matched_transforms"])
    baseline = cells[cells["transform"].eq("none")][PAIR_KEYS + ["MASE"]].rename(columns={"MASE": "base_MASE"})
    x = cells[cells["transform"].ne("none")].merge(baseline, on=PAIR_KEYS, how="inner")
    x = x.merge(diag, on=KEYS, how="left")
    x = x[x["primary_success"].eq(1) & np.isfinite(x["MASE"]) & np.isfinite(x["base_MASE"]) & x["diagnostic_clear"].eq(True)].copy()
    x["matched"] = [t in matched_set(s) for t, s in zip(x["transform"], x["matched_transforms"])]
    x["win"] = x["MASE"] < x["base_MASE"]

    freq_rows = []
    clusters = {}
    for freq, group in x.groupby("frequency", sort=True):
        m = group[group["matched"]]
        mm = group[~group["matched"]]
        mp, ms, mc = cluster_summary(m, "win")
        up, us, uc = cluster_summary(mm, "win")
        freq_rows.append({"frequency": freq, "matched_win": mp, "mismatched_win": up, "matched_minus_mismatched": mp - up,
                          "matched_cells": int(len(m)), "mismatched_cells": int(len(mm)), "series": int(group["m4id"].nunique())})
        clusters[freq] = {"matched": (ms.to_numpy(), mc.to_numpy()), "mismatched": (us.to_numpy(), uc.to_numpy())}

    freq_summary = pd.DataFrame(freq_rows)
    contrasts = []
    rng = np.random.default_rng(SEED)
    for left, right in [("hourly", "daily"), ("hourly", "monthly")]:
        lm, lmc = clusters[left]["matched"]; lu, luc = clusters[left]["mismatched"]
        rm, rmc = clusters[right]["matched"]; ru, ruc = clusters[right]["mismatched"]
        draws_m = []; draws_gap = []
        for _ in range(BOOT):
            li = rng.integers(0, len(lm), len(lm)); ri = rng.integers(0, len(rm), len(rm))
            lmj = lm[li].sum() / lmc[li].sum(); rmj = rm[ri].sum() / rmc[ri].sum()
            liu = rng.integers(0, len(lu), len(lu)); riu = rng.integers(0, len(ru), len(ru))
            luj = lu[liu].sum() / luc[liu].sum(); ruj = ru[riu].sum() / ruc[riu].sum()
            draws_m.append(lmj - rmj); draws_gap.append((lmj - luj) - (rmj - ruj))
        draws_m = np.asarray(draws_m); draws_gap = np.asarray(draws_gap)
        point_m = float(freq_summary.set_index("frequency").loc[left, "matched_win"] - freq_summary.set_index("frequency").loc[right, "matched_win"])
        point_gap = float(freq_summary.set_index("frequency").loc[left, "matched_minus_mismatched"] - freq_summary.set_index("frequency").loc[right, "matched_minus_mismatched"])
        contrasts.append({"contrast": f"{left}_minus_{right}", "matched_win_difference": point_m,
                          "matched_win_diff_low": float(np.quantile(draws_m, .025)), "matched_win_diff_high": float(np.quantile(draws_m, .975)),
                          "gap_difference": point_gap, "gap_diff_low": float(np.quantile(draws_gap, .025)), "gap_diff_high": float(np.quantile(draws_gap, .975))})
    contrast = pd.DataFrame(contrasts)
    freq_summary.to_csv(out / "m4_frequency_rates.csv", index=False)
    contrast.to_csv(out / "m4_frequency_contrasts.csv", index=False)
    freq_summary.to_csv(root / "data/real/derived/m4_frequency_rates.csv", index=False)
    contrast.to_csv(root / "data/real/derived/m4_frequency_contrasts.csv", index=False)

    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r"Frequency contrast & Matched-win difference & Gap difference & 95\% cluster CI\\", r"\midrule"]
    for row in contrast.itertuples(index=False):
        lines.append(f"{row.contrast.replace('_', r'\_')} & {100*row.matched_win_difference:.2f}\\% & {100*row.gap_difference:.2f}\\% & [{100*row.gap_diff_low:.2f}, {100*row.gap_diff_high:.2f}]\\% \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  r"\caption{M4 frequency contrasts using series-cluster bootstrap. Gap is matched win rate minus mismatched win rate; the contrast is left frequency minus right frequency. Intervals are descriptive and do not identify causal frequency effects.}",
                  r"\label{tab:m4-frequency-contrast}", r"\end{table}"])
    (root / "data/generated/m4_frequency_contrast_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(freq_summary.to_string(index=False)); print("\n" + contrast.to_string(index=False))


if __name__ == "__main__":
    main()
