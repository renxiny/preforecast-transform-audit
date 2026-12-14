from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("author_prior", "validation_selected")
KEYS = ["dgp", "model", "horizon"]
REPS = tuple(range(30))
VAL = tuple(range(15))
EVAL = tuple(range(15, 30))
NO_MATCHED = {"baseline", "stationary_ar2", "level_break"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare author-prior and validation-selected transformation policies.")
    parser.add_argument("--paper-root", type=Path, default=Path(r"D:\xuexi\yanjiusheng\非平稳\boundary_paper"))
    parser.add_argument("--out", type=Path, default=Path(r"D:\xuexi\yanjiusheng\预印本复现\fuxian\output\policy_comparison_20261212"))
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261212)
    return parser.parse_args()


def load_track(root: Path, track: str, primary_only: bool) -> pd.DataFrame:
    paths = sorted((root / "data" / track / "raw").glob("replication_log_rep*.csv"))
    cols = ["dgp", "transform", "model", "horizon", "rep", "MASE", "sMAPE", "status"]
    d = pd.concat([pd.read_csv(p, usecols=cols) for p in paths], ignore_index=True)
    d["MASE"] = pd.to_numeric(d["MASE"], errors="coerce")
    d["sMAPE"] = pd.to_numeric(d["sMAPE"], errors="coerce")
    d = d[d["status"].eq("ok") & np.isfinite(d["MASE"]) & np.isfinite(d["sMAPE"])].copy()
    if primary_only:
        d = d[~d["dgp"].isin(NO_MATCHED)].copy()
    none = d[d["transform"].eq("none")][KEYS + ["rep", "MASE"]].rename(columns={"MASE": "none_MASE"})
    d = d.merge(none, on=KEYS + ["rep"], how="left", validate="many_to_one")
    d["delta"] = d["MASE"] - d["none_MASE"]
    return d


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def evaluate_policy(root: Path, track: str, d: pd.DataFrame, primary_only: bool, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cell_summary = pd.read_csv(root / "data" / "deep" / "analysis" / "cell_summary.csv")
    author_map = {
        dgp: set(group.loc[group["matched"].astype(bool), "transform"].astype(str))
        for dgp, group in cell_summary.groupby("dgp")
    }
    all_transforms = sorted(d["transform"].unique())
    cells = d[KEYS].drop_duplicates().sort_values(KEYS).reset_index(drop=True)
    policy_rows = []
    by_dgp_rows = []
    policy_choices = {}

    for policy in METHODS:
        choices = []
        for row in cells.itertuples(index=False):
            sub = d[(d["dgp"].eq(row.dgp)) & (d["model"].eq(row.model)) & (d["horizon"].eq(int(row.horizon))) & d["rep"].isin(VAL)]
            if policy == "author_prior":
                allowed = sorted(author_map.get(row.dgp, set()))
                if not allowed:
                    allowed = ["none"]
            else:
                allowed = all_transforms
            means = sub[sub["transform"].isin(allowed)].groupby("transform")["MASE"].mean()
            selected = str(means.idxmin()) if len(means) else "none"
            choices.append({"dgp": row.dgp, "model": row.model, "horizon": int(row.horizon), "selected_transform": selected})
        chosen = pd.DataFrame(choices)
        policy_choices[policy] = chosen
        eval_long = d[d["rep"].isin(EVAL)][KEYS + ["transform", "rep", "delta"]].merge(chosen, on=KEYS, how="inner", validate="many_to_one")
        eval_long = eval_long[eval_long["transform"].eq(eval_long["selected_transform"])].copy()
        per_rep = eval_long.groupby("rep")["delta"].agg(mean_delta="mean", win_rate=lambda s: float((s < 0).mean())).reset_index()
        eval_win_rate = float((eval_long["delta"] < 0).mean())
        eval_harm_rate = float((eval_long["delta"] > 0).mean())
        eval_tie_rate = float((eval_long["delta"] == 0).mean())
        policy_mean, policy_lo, policy_hi = bootstrap_mean(per_rep["mean_delta"].to_numpy(), np.random.default_rng(seed), n_boot)
        win_mean, win_lo, win_hi = bootstrap_mean(per_rep["win_rate"].to_numpy(), np.random.default_rng(seed + 1), n_boot)
        # DGP-cluster mean and win rate.
        cluster = eval_long.groupby("dgp")["delta"].agg(mean_delta="mean", win_rate=lambda s: float((s < 0).mean()), n="size").reset_index()
        rng = np.random.default_rng(seed + 2)
        draws = rng.integers(0, len(cluster), size=(n_boot, len(cluster)))
        cluster_delta = np.array([cluster.iloc[idx]["mean_delta"].mean() for idx in draws])
        cluster_win = np.array([cluster.iloc[idx]["win_rate"].mean() for idx in draws])
        policy_rows.append({
            "track": track,
            "policy": policy,
            "n_dgp": int(chosen["dgp"].nunique()),
            "n_cells": int(len(chosen)),
            "mean_delta": policy_mean,
            "ci_low": policy_lo,
            "ci_high": policy_hi,
            "win_rate": win_mean,
            "win_ci_low": win_lo,
            "win_ci_high": win_hi,
            "evaluation_win_rate": eval_win_rate,
            "evaluation_harm_rate": eval_harm_rate,
            "evaluation_tie_rate": eval_tie_rate,
            "dgp_cluster_delta": float(cluster["mean_delta"].mean()),
            "dgp_cluster_delta_low": float(np.quantile(cluster_delta, 0.025)),
            "dgp_cluster_delta_high": float(np.quantile(cluster_delta, 0.975)),
            "dgp_cluster_win": float(cluster["win_rate"].mean()),
            "dgp_cluster_win_low": float(np.quantile(cluster_win, 0.025)),
            "dgp_cluster_win_high": float(np.quantile(cluster_win, 0.975)),
        })
        for dgp, group in eval_long.groupby("dgp"):
            by_dgp_rows.append({
                "track": track,
                "policy": policy,
                "dgp": dgp,
                "n_cells_eval": int(len(group)),
                "mean_delta": float(group["delta"].mean()),
                "win_rate": float((group["delta"] < 0).mean()),
            })

    author = policy_choices["author_prior"].rename(columns={"selected_transform": "author_transform"})
    select = policy_choices["validation_selected"].rename(columns={"selected_transform": "selected_transform"})
    paired_choices = author.merge(select, on=KEYS, validate="one_to_one")
    paired_eval = d[d["rep"].isin(EVAL)][KEYS + ["transform", "rep", "delta"]]
    author_eval = paired_eval.merge(paired_choices[KEYS + ["author_transform"]], on=KEYS, how="inner")
    author_eval = author_eval[author_eval["transform"].eq(author_eval["author_transform"])][KEYS + ["rep", "delta"]].rename(columns={"delta": "author_delta"})
    selected_eval = paired_eval.merge(paired_choices[KEYS + ["selected_transform"]], on=KEYS, how="inner")
    selected_eval = selected_eval[selected_eval["transform"].eq(selected_eval["selected_transform"])][KEYS + ["rep", "delta"]].rename(columns={"delta": "selected_delta"})
    paired = author_eval.merge(selected_eval, on=KEYS + ["rep"], validate="one_to_one")
    paired["diff"] = paired["selected_delta"] - paired["author_delta"]
    per_rep = paired.groupby("rep")["diff"].mean()
    rng = np.random.default_rng(seed + 3)
    draws = rng.choice(per_rep.to_numpy(), size=(n_boot, len(per_rep)), replace=True).mean(axis=1)
    cluster = paired.groupby("dgp")["diff"].mean()
    cluster_draws = np.array([np.mean(cluster.iloc[rng.integers(0, len(cluster), len(cluster))].to_numpy()) for _ in range(n_boot)])
    diff_row = {
        "track": track,
        "comparison": "validation_selected_minus_author_prior",
        "mean_delta": float(paired["diff"].mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "win_rate_selected_better": float((paired["diff"] < 0).mean()),
        "dgp_cluster_mean": float(cluster.mean()),
        "dgp_cluster_low": float(np.quantile(cluster_draws, 0.025)),
        "dgp_cluster_high": float(np.quantile(cluster_draws, 0.975)),
        "n_pairs": int(len(paired)),
    }
    return pd.DataFrame(policy_rows), pd.DataFrame(by_dgp_rows), pd.DataFrame([diff_row])


def main() -> None:
    args = parse_args()
    root = args.paper_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    all_summary = []
    all_by_dgp = []
    all_diff = []
    for track, primary_only in [("classic", False), ("deep", True)]:
        d = load_track(root, track, primary_only)
        summary, by_dgp, diff = evaluate_policy(root, track, d, primary_only, args.bootstrap, args.seed)
        all_summary.append(summary); all_by_dgp.append(by_dgp); all_diff.append(diff)
    summary = pd.concat(all_summary, ignore_index=True)
    by_dgp = pd.concat(all_by_dgp, ignore_index=True)
    diff = pd.concat(all_diff, ignore_index=True)
    summary.to_csv(out / "policy_summary.csv", index=False)
    by_dgp.to_csv(out / "policy_by_dgp.csv", index=False)
    diff.to_csv(out / "policy_paired_difference.csv", index=False)
    summary.to_csv(root / "data" / "derived" / "policy_summary.csv", index=False)
    diff.to_csv(root / "data" / "derived" / "policy_paired_difference.csv", index=False)

    selected = summary[summary["policy"].eq("validation_selected")].copy()
    selected = selected.merge(diff[["track", "win_rate_selected_better"]], on="track", validate="one_to_one")
    reliability = selected[[
        "track",
        "evaluation_win_rate",
        "evaluation_harm_rate",
        "evaluation_tie_rate",
        "win_rate_selected_better",
    ]].rename(columns={"win_rate_selected_better": "better_than_author_prior"})
    reliability.to_csv(root / "data" / "derived" / "policy_reliability.csv", index=False)

    lines = [
        r"\begin{table}[!htbp]", r"\centering", r"\small",
        r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
        r"Track & Policy & DGPs & Cells & Selected $\Delta$MASE & Win rate\\", r"\midrule",
    ]
    for row in summary.itertuples(index=False):
        track = "Classical" if row.track == "classic" else "Deep"
        policy = "Author prior" if row.policy == "author_prior" else "Validation selected"
        lines.append(f"{track} & {policy} & {row.n_dgp} & {row.n_cells} & {row.mean_delta:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}] & {100*row.win_rate:.1f}\\% [{100*row.win_ci_low:.1f}, {100*row.win_ci_high:.1f}] \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  r"\caption{Author-prior and validation-selected policies. Selection uses replications 0--14; evaluation uses replications 15--29. Negative $\Delta$MASE favors the selected transformation over no processing.}",
                  r"\label{tab:policy-summary}", r"\end{table}"])
    (root / "data" / "generated" / "policy_summary_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        r"\begin{table}[!htbp]", r"\centering", r"\small",
        r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Track & Paired $\Delta$MASE & Bootstrap 95\% CI & Selected-better rate\\", r"\midrule",
    ]
    for row in diff.itertuples(index=False):
        track = "Classical" if row.track == "classic" else "Deep"
        lines.append(f"{track} & {row.mean_delta:.3f} & [{row.ci_low:.3f}, {row.ci_high:.3f}] & {100*row.win_rate_selected_better:.1f}\\% \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  r"\caption{Paired policy difference: validation-selected minus author-prior, where negative values favor the validation-selected policy. The selected-better rate is the share of cell--replication pairs with a negative difference.}",
                  r"\label{tab:policy-difference}", r"\end{table}"])
    (root / "data" / "generated" / "policy_paired_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        r"\begin{table}[!htbp]", r"\centering", r"\small",
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r"Track & Win vs none & Harm vs none & Tie & Better than prior\\", r"\midrule",
    ]
    for row in reliability.itertuples(index=False):
        track = "Classical" if row.track == "classic" else "Deep"
        lines.append(
            f"{track} & {100*row.evaluation_win_rate:.2f}\\% & {100*row.evaluation_harm_rate:.2f}\\% & "
            f"{100*row.evaluation_tie_rate:.2f}\\% & {100*row.better_than_author_prior:.1f}\\% \\\\"
        )
    lines.extend([
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Cell-level reliability of the validation-selected policy. Win, harm, and tie use no processing on the same evaluation cell; better than prior is the share of cell--replication pairs with lower MASE than the author-prior policy.}",
        r"\label{tab:policy-reliability}", r"\end{table}",
    ])
    (root / "data" / "generated" / "policy_reliability_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(summary.to_string(index=False))
    print("\nPaired difference\n" + diff.to_string(index=False))


if __name__ == "__main__":
    main()
