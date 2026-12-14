from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("mean", "median", "winsor_5_95")
TRACKS = ("classic", "deep")
KEY_COLUMNS = ["dgp", "model", "horizon"]
REPS = tuple(range(30))
VALIDATION_REPS = tuple(range(15))
EVALUATION_REPS = tuple(range(15, 30))
CONCORDANCE_THRESHOLD = 0.40
NO_MATCHED_18 = {'baseline', 'stationary_ar2', 'level_break'}


@dataclass
class Panel:
    track: str
    cells: pd.DataFrame
    transforms: list[str]
    none_index: int
    author_mask: np.ndarray
    author_map_mask: np.ndarray
    mase: np.ndarray
    delta: np.ndarray
    dgp_index: np.ndarray
    dgps: list[str]
    eval_indices: np.ndarray
    validation_indices: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WP8 held-out label audit using archived simulation results only."
    )
    parser.add_argument(
        "--paper-root",
        type=Path,
        default=Path(r"D:\xuexi\yanjiusheng\非平稳\boundary_paper"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"D:\xuexi\yanjiusheng\预印本复现\fuxian\output\wp8_label_audit_20261212"),
    )
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261212)
    return parser.parse_args()


def read_track(paper_root: Path, track: str) -> pd.DataFrame:
    raw_dir = paper_root / "data" / track / "raw"
    paths = sorted(raw_dir.glob("replication_log_rep*.csv"))
    if len(paths) != 30:
        raise RuntimeError(f"Expected 30 {track} replication files, found {len(paths)}")
    columns = ["dgp", "transform", "model", "horizon", "rep", "MASE", "sMAPE", "status"]
    frame = pd.concat([pd.read_csv(path, usecols=columns) for path in paths], ignore_index=True)
    frame["MASE"] = pd.to_numeric(frame["MASE"], errors="coerce")
    frame["sMAPE"] = pd.to_numeric(frame["sMAPE"], errors="coerce")
    finite = np.isfinite(frame["MASE"]) & np.isfinite(frame["sMAPE"])
    frame = frame[frame["status"].eq("ok") & finite].copy()
    frame = frame[frame["rep"].isin(REPS)]
    if track == "deep":
        frame = frame[~frame["dgp"].isin(NO_MATCHED_18)].copy()
    return frame


def build_panel(paper_root: Path, track: str) -> Panel:
    frame = read_track(paper_root, track)
    none = (
        frame[frame["transform"].eq("none")]
        .loc[:, KEY_COLUMNS + ["rep", "MASE"]]
        .rename(columns={"MASE": "none_MASE"})
    )
    frame = frame.merge(none, on=KEY_COLUMNS + ["rep"], how="left", validate="many_to_one")
    if frame["none_MASE"].isna().any():
        raise RuntimeError(f"{track}: some rows have no paired no-processing result")
    frame["delta"] = frame["MASE"] - frame["none_MASE"]

    cell_summary = pd.read_csv(paper_root / "data" / "deep" / "analysis" / "cell_summary.csv")
    author_map = {
        dgp: set(group.loc[group["matched"].astype(bool), "transform"].astype(str))
        for dgp, group in cell_summary.groupby("dgp")
    }

    cells = (
        frame.loc[:, KEY_COLUMNS]
        .drop_duplicates()
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )
    transforms = sorted(frame["transform"].astype(str).unique())
    if "none" not in transforms:
        raise RuntimeError(f"{track}: no-processing transform is absent")
    cell_order = {tuple(row): idx for idx, row in enumerate(cells.itertuples(index=False, name=None))}
    transform_order = {name: idx for idx, name in enumerate(transforms)}
    rep_order = {rep: idx for idx, rep in enumerate(REPS)}
    mase = np.full((len(cells), len(transforms), len(REPS)), np.nan, dtype=float)
    delta = np.full_like(mase, np.nan)
    for row in frame.itertuples(index=False):
        ci = cell_order[(row.dgp, row.model, int(row.horizon))]
        ti = transform_order[row.transform]
        ri = rep_order[int(row.rep)]
        mase[ci, ti, ri] = float(row.MASE)
        delta[ci, ti, ri] = float(row.delta)

    author_map_mask = np.zeros((len(cells), len(transforms)), dtype=bool)
    for ci, row in enumerate(cells.itertuples(index=False)):
        for transform in author_map.get(row.dgp, set()):
            if transform in transform_order:
                author_map_mask[ci, transform_order[transform]] = True
    author_mask = author_map_mask.copy()
    no_match_rows = ~author_map_mask.any(axis=1)
    author_mask[no_match_rows, transform_order["none"]] = True

    dgps = sorted(cells["dgp"].unique().tolist())
    dgp_order = {dgp: idx for idx, dgp in enumerate(dgps)}
    dgp_index = np.asarray([dgp_order[dgp] for dgp in cells["dgp"]], dtype=int)
    return Panel(
        track=track,
        cells=cells,
        transforms=transforms,
        none_index=transform_order["none"],
        author_mask=author_mask,
        author_map_mask=author_map_mask,
        mase=mase,
        delta=delta,
        dgp_index=dgp_index,
        dgps=dgps,
        eval_indices=np.asarray(EVALUATION_REPS, dtype=int),
        validation_indices=np.asarray(VALIDATION_REPS, dtype=int),
    )


def winsorized_mean(values: np.ndarray, lower: float = 0.05, upper: float = 0.95) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.inf
    lo, hi = np.quantile(finite, [lower, upper])
    return float(np.clip(finite, lo, hi).mean())


def select_index(values: np.ndarray, method: str, rep_indices: np.ndarray, allowed: np.ndarray | None = None) -> int:
    sampled = values[:, rep_indices]
    score = np.full(sampled.shape[0], np.inf, dtype=float)
    for ti in range(sampled.shape[0]):
        finite = sampled[ti, np.isfinite(sampled[ti])]
        if finite.size == 0:
            continue
        if method == "mean":
            score[ti] = float(finite.mean())
        elif method == "median":
            score[ti] = float(np.median(finite))
        elif method == "winsor_5_95":
            score[ti] = winsorized_mean(finite)
        else:
            raise ValueError(method)
    if allowed is not None:
        score = np.where(allowed, score, np.inf)
    if not np.isfinite(score).any():
        return -1
    return int(np.argmin(score))


def point_selection(panel: Panel, method: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    chosen = []
    for ci, row in enumerate(panel.cells.itertuples(index=False)):
        ti = select_index(panel.mase[ci], method, panel.validation_indices)
        chosen.append({**row._asdict(), "transform_index": ti})
    chosen_frame = pd.DataFrame(chosen)
    chosen_frame["selected_transform"] = [panel.transforms[i] for i in chosen_frame["transform_index"]]
    chosen_frame["author_match"] = [
        bool(panel.author_mask[ci, ti]) if ti >= 0 else False
        for ci, ti in enumerate(chosen_frame["transform_index"])
    ]

    dgp_rows = []
    for dgp, group in chosen_frame.groupby("dgp", sort=True):
        support = group["selected_transform"].value_counts(normalize=True)
        dgp_rows.append(
            {
                "track": panel.track,
                "method": method,
                "dgp": dgp,
                "n_cells": int(len(group)),
                "author_cell_share": float(group["author_match"].mean()),
                "heldout_concordant": bool(group["author_match"].mean() >= CONCORDANCE_THRESHOLD),
                "consensus_transform": str(support.index[0]),
                "consensus_support": float(support.iloc[0]),
            }
        )
    dgp_frame = pd.DataFrame(dgp_rows)

    cell_index = np.arange(len(panel.cells))
    selected_eval = panel.delta[cell_index, chosen_frame["transform_index"].to_numpy(), :][:, panel.eval_indices]
    per_rep_delta = np.nanmean(selected_eval, axis=0)
    per_rep_win = np.nanmean(selected_eval < 0, axis=0)
    point = {
        "track": panel.track,
        "method": method,
        "n_dgp": int(dgp_frame["dgp"].nunique()),
        "n_cells": int(len(chosen_frame)),
        "n_concordant": int(dgp_frame["heldout_concordant"].sum()),
        "author_cell_share": float(chosen_frame["author_match"].mean()),
        "selected_delta": float(np.nanmean(per_rep_delta)),
        "selected_delta_ci_low": float(np.nanquantile(per_rep_delta, 0.025)),
        "selected_delta_ci_high": float(np.nanquantile(per_rep_delta, 0.975)),
        "selected_win": float(np.nanmean(per_rep_win)),
        "selected_win_ci_low": float(np.nanquantile(per_rep_win, 0.025)),
        "selected_win_ci_high": float(np.nanquantile(per_rep_win, 0.975)),
    }
    return chosen_frame, dgp_frame, point


def bootstrap_selection(panel: Panel, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    n_cells = len(panel.cells)
    cell_index = np.arange(n_cells)
    n_dgp = len(panel.dgps)
    dgp_masks = np.stack([panel.dgp_index == i for i in range(n_dgp)])
    dgp_sizes = dgp_masks.sum(axis=1)
    overall_author = {method: np.empty(n_boot) for method in METHODS}
    concordant_count = {method: np.empty(n_boot, dtype=int) for method in METHODS}
    selected_delta = {method: np.empty(n_boot) for method in METHODS}
    selected_win = {method: np.empty(n_boot) for method in METHODS}
    dgp_share = {method: np.empty((n_boot, n_dgp)) for method in METHODS}
    selection_counts = {
        method: np.zeros((n_cells, len(panel.transforms)), dtype=np.int32) for method in METHODS
    }

    for b in range(n_boot):
        sampled_reps = rng.choice(panel.validation_indices, size=len(panel.validation_indices), replace=True)
        sampled = panel.mase[:, :, sampled_reps]
        finite = np.isfinite(sampled)
        scores = {
            "mean": np.nanmean(np.where(finite, sampled, np.nan), axis=2),
            "median": np.nanmedian(np.where(finite, sampled, np.nan), axis=2),
        }
        lower = np.nanquantile(sampled, 0.05, axis=2)
        upper = np.nanquantile(sampled, 0.95, axis=2)
        lower = np.where(np.isfinite(lower), lower, -np.inf)
        upper = np.where(np.isfinite(upper), upper, np.inf)
        clipped = np.clip(sampled, lower[:, :, None], upper[:, :, None])
        scores["winsor_5_95"] = np.nanmean(clipped, axis=2)

        for method in METHODS:
            score = scores[method]
            score = np.where(np.isfinite(score), score, np.inf)
            chosen = np.argmin(score, axis=1)
            selection_counts[method][cell_index, chosen] += 1
            author_match = panel.author_mask[cell_index, chosen]
            overall_author[method][b] = float(author_match.mean())
            shares = dgp_masks.astype(float) @ author_match.astype(float) / dgp_sizes
            dgp_share[method][b] = shares
            concordant_count[method][b] = int((shares >= CONCORDANCE_THRESHOLD).sum())
            selected_eval = panel.delta[
                cell_index[:, None], chosen[:, None], panel.eval_indices[None, :]
            ]
            selected_delta[method][b] = float(np.nanmean(selected_eval))
            selected_win[method][b] = float(np.nanmean(selected_eval < 0))

    summary_rows = []
    dgp_rows = []
    diagnostics = {}
    for method in METHODS:
        counts = selection_counts[method]
        modal_probability = counts.max(axis=1) / n_boot
        method_diag = {
            "author_share_ci_low": float(np.quantile(overall_author[method], 0.025)),
            "author_share_ci_high": float(np.quantile(overall_author[method], 0.975)),
            "concordant_count_ci_low": int(np.quantile(concordant_count[method], 0.025)),
            "concordant_count_ci_high": int(np.quantile(concordant_count[method], 0.975)),
            "selected_delta_ci_low": float(np.quantile(selected_delta[method], 0.025)),
            "selected_delta_ci_high": float(np.quantile(selected_delta[method], 0.975)),
            "selected_win_ci_low": float(np.quantile(selected_win[method], 0.025)),
            "selected_win_ci_high": float(np.quantile(selected_win[method], 0.975)),
            "selection_stability_mean": float(modal_probability.mean()),
            "selection_stability_median": float(np.median(modal_probability)),
            "selection_stability_share_ge_80pct": float((modal_probability >= 0.8).mean()),
        }
        diagnostics[method] = method_diag
        summary_rows.append({"track": panel.track, "method": method, **method_diag})
        for di, dgp in enumerate(panel.dgps):
            values = dgp_share[method][:, di]
            dgp_rows.append(
                {
                    "track": panel.track,
                    "method": method,
                    "dgp": dgp,
                    "bootstrap_author_share_mean": float(values.mean()),
                    "bootstrap_author_share_ci_low": float(np.quantile(values, 0.025)),
                    "bootstrap_author_share_ci_high": float(np.quantile(values, 0.975)),
                    "concordant_probability": float((values >= CONCORDANCE_THRESHOLD).mean()),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(dgp_rows), diagnostics

def oracle_diagnostics(panel: Panel, mean_chosen: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    eval_mean_mase = np.nanmean(panel.mase[:, :, panel.eval_indices], axis=2)
    eval_mean_delta = np.nanmean(panel.delta[:, :, panel.eval_indices], axis=2)
    nonnone = np.asarray([i for i, name in enumerate(panel.transforms) if name != "none"], dtype=int)
    cell_rows = []
    for ci, row in enumerate(panel.cells.itertuples(index=False)):
        candidates = nonnone[np.isfinite(eval_mean_mase[ci, nonnone])]
        if candidates.size == 0:
            best_idx = -1
            best_delta = np.inf
        else:
            best_idx = int(candidates[np.argmin(eval_mean_mase[ci, candidates])])
            best_delta = float(eval_mean_delta[ci, best_idx])
        author_candidates = np.where(panel.author_map_mask[ci])[0]
        author_candidates = author_candidates[np.isfinite(eval_mean_mase[ci, author_candidates])]
        if author_candidates.size == 0:
            author_idx = -1
            author_best_delta = np.nan
        else:
            author_idx = int(author_candidates[np.argmin(eval_mean_mase[ci, author_candidates])])
            author_best_delta = float(eval_mean_delta[ci, author_idx])
        selected_idx = int(mean_chosen.loc[
            (mean_chosen["dgp"] == row.dgp)
            & (mean_chosen["model"] == row.model)
            & (mean_chosen["horizon"] == row.horizon),
            "transform_index",
        ].iloc[0])
        selected_delta = float(eval_mean_delta[ci, selected_idx]) if selected_idx >= 0 else np.nan
        has_benefit = bool(np.isfinite(best_delta) and best_delta < 0)
        author_has_benefit = bool(np.isfinite(author_best_delta) and author_best_delta < 0)
        selected_has_benefit = bool(np.isfinite(selected_delta) and selected_delta < 0)
        cell_rows.append(
            {
                "track": panel.track,
                "dgp": row.dgp,
                "model": row.model,
                "horizon": int(row.horizon),
                "best_nontrivial_transform": panel.transforms[best_idx] if best_idx >= 0 else "",
                "best_nontrivial_delta": best_delta,
                "author_best_transform": panel.transforms[author_idx] if author_idx >= 0 else "",
                "author_best_delta": author_best_delta,
                "mean_selected_transform": panel.transforms[selected_idx] if selected_idx >= 0 else "",
                "mean_selected_delta": selected_delta,
                "has_beneficial_transform": has_benefit,
                "author_has_beneficial_transform": author_has_benefit,
                "author_missed_benefit": bool(has_benefit and not author_has_benefit),
                "mean_selection_error": bool(has_benefit and not selected_has_benefit),
                "oracle_regret": float(selected_delta - best_delta)
                if np.isfinite(selected_delta) and np.isfinite(best_delta)
                else np.nan,
            }
        )
    cells = pd.DataFrame(cell_rows)
    mapped = cells[cells["author_best_transform"].ne("")].copy()
    n_cells = len(mapped)
    benefit = mapped["has_beneficial_transform"]
    result = {
        "track": panel.track,
        "n_cells": int(n_cells),
        "n_beneficial": int(benefit.sum()),
        "share_beneficial": float(benefit.mean()),
        "n_no_beneficial_transform": int((~benefit).sum()),
        "share_no_beneficial_transform": float((~benefit).mean()),
        "n_author_missed_benefit": int(mapped["author_missed_benefit"].sum()),
        "share_author_missed_benefit": float(mapped["author_missed_benefit"].mean()),
        "n_mean_selection_error": int(mapped["mean_selection_error"].sum()),
        "share_mean_selection_error": float(mapped["mean_selection_error"].mean()),
        "median_oracle_regret": float(mapped.loc[benefit, "oracle_regret"].median()),
        "mean_oracle_regret": float(mapped.loc[benefit, "oracle_regret"].mean()),
    }
    return result, cells


def crossfit_oracle(panel: Panel, n_boot: int, seed: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed + 101)
    nonnone = np.asarray([i for i, name in enumerate(panel.transforms) if name != "none"], dtype=int)
    all_transforms = np.arange(len(panel.transforms), dtype=int)
    comparators = {
        "crossfit_all": all_transforms,
        "crossfit_nontrivial": nonnone,
        "crossfit_author": None,
    }
    rows = []
    details = {}
    for label, allowed_indices in comparators.items():
        per_rep_delta = []
        per_rep_win = []
        valid_cells = []
        for target in panel.eval_indices:
            source_reps = panel.eval_indices[panel.eval_indices != target]
            selected = []
            deltas = []
            for ci in range(len(panel.cells)):
                if label == "crossfit_author":
                    allowed = panel.author_map_mask[ci].copy()
                    if not allowed.any():
                        continue
                else:
                    allowed = np.zeros(len(panel.transforms), dtype=bool)
                    allowed[allowed_indices] = True
                ti = select_index(panel.mase[ci], "mean", source_reps, allowed=allowed)
                if ti < 0:
                    continue
                value = panel.delta[ci, ti, target]
                if np.isfinite(value):
                    selected.append(ti)
                    deltas.append(float(value))
            valid_cells.append(len(deltas))
            per_rep_delta.append(float(np.mean(deltas)) if deltas else np.nan)
            per_rep_win.append(float(np.mean(np.asarray(deltas) < 0)) if deltas else np.nan)
        per_rep_delta = np.asarray(per_rep_delta)
        per_rep_win = np.asarray(per_rep_win)
        delta_values = per_rep_delta[np.isfinite(per_rep_delta)]
        win_values = per_rep_win[np.isfinite(per_rep_win)]
        delta_boot = rng.choice(delta_values, size=(n_boot, len(delta_values)), replace=True).mean(axis=1)
        win_boot = rng.choice(win_values, size=(n_boot, len(win_values)), replace=True).mean(axis=1)
        row = {
            "track": panel.track,
            "comparator": label,
            "mean_delta": float(np.nanmean(per_rep_delta)),
            "delta_ci_low": float(np.quantile(delta_boot, 0.025)),
            "delta_ci_high": float(np.quantile(delta_boot, 0.975)),
            "win_rate": float(np.nanmean(per_rep_win)),
            "win_ci_low": float(np.quantile(win_boot, 0.025)),
            "win_ci_high": float(np.quantile(win_boot, 0.975)),
            "mean_cells_per_origin": float(np.mean(valid_cells)),
        }
        rows.append(row)
        details[label] = row
    return pd.DataFrame(rows), details


def tex_escape(value: str) -> str:
    return (
        value.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
    )


def render_tables(out: Path, paper_root: Path, selection: pd.DataFrame, oracle: pd.DataFrame, crossfit: pd.DataFrame, boot: pd.DataFrame) -> None:
    boot = boot.rename(
        columns={
            "author_share_ci_low": "author_boot_ci_low",
            "author_share_ci_high": "author_boot_ci_high",
            "concordant_count_ci_low": "concordant_boot_ci_low",
            "concordant_count_ci_high": "concordant_boot_ci_high",
            "selected_delta_ci_low": "selection_delta_ci_low",
            "selected_delta_ci_high": "selection_delta_ci_high",
            "selected_win_ci_low": "selection_win_ci_low",
            "selected_win_ci_high": "selection_win_ci_high",
        }
    )
    merged = selection.merge(boot, on=["track", "method"], how="inner", validate="one_to_one")
    labels = {"mean": "Mean", "median": "Median", "winsor_5_95": "Winsor 5--95"}
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Track & Selection & Concordant & Author share & Selected $\Delta$MASE & Win rate\\",
        r"\midrule",
    ]
    for row in merged.itertuples(index=False):
        track = "Classical" if row.track == "classic" else "Deep"
        lines.append(
            f"{track} & {labels[row.method]} & {row.n_concordant}/{row.n_dgp} & "
            f"{100 * row.author_cell_share:.1f}\\% [{100 * row.author_boot_ci_low:.1f}, {100 * row.author_boot_ci_high:.1f}] & "
            f"{row.selected_delta:.3f} [{row.selected_delta_ci_low:.3f}, {row.selected_delta_ci_high:.3f}] & "
            f"{100 * row.selected_win:.1f}\\% [{100 * row.selected_win_ci_low:.1f}, {100 * row.selected_win_ci_high:.1f}] \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{WP8 held-out label audit across three selection rules. Author share is the share of model--horizon cells whose selected transformation belongs to the frozen author-matched set. Selection bootstrap resamples replications 0--14 within each cell. The 40\% DGP concordance threshold is descriptive. Negative $\Delta$MASE favors the selected transformation over no processing.}",
            r"\label{tab:wp8-label-selection}",
            r"\end{table}",
        ]
    )
    (paper_root / "data" / "generated" / "wp8_label_selection_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Track & No benefit & Author missed & Selector error & Median regret\\",
        r"\midrule",
    ]
    for row in oracle.itertuples(index=False):
        track = "Classical" if row.track == "classic" else "Deep"
        lines.append(
            f"{track} & {100 * row.share_no_beneficial_transform:.1f}\\% & "
            f"{100 * row.share_author_missed_benefit:.1f}\\% & "
            f"{100 * row.share_mean_selection_error:.1f}\\% & {row.median_oracle_regret:.3f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Oracle-assisted descriptive diagnostics on the 15 DGPs with a non-empty author map, using replications 15--29. ``No benefit'' means every non-identity transformation had a nonnegative mean $\Delta$MASE in that cell. ``Author missed'' means at least one transformation helped but no author-matched transformation did. ``Selector error'' means the mean-selected held-out transformation was harmful although another transformation helped. These are diagnostic categories, not identified causal effects.}",
            r"\label{tab:wp8-oracle}",
            r"\end{table}",
        ]
    )
    (paper_root / "data" / "generated" / "wp8_oracle_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    duplicates = []
    for row in selection.itertuples(index=False):
        d = crossfit[(crossfit["track"] == row.track)].set_index("comparator")
        duplicates.append(
            {
                "track": row.track,
                "method": row.method,
                "heldout_delta": row.selected_delta,
                "crossfit_all": d.loc["crossfit_all", "mean_delta"],
                "crossfit_nontrivial": d.loc["crossfit_nontrivial", "mean_delta"],
                "crossfit_author": d.loc["crossfit_author", "mean_delta"],
            }
        )
    pd.DataFrame(duplicates).to_csv(out / "wp8_crossfit_comparison.csv", index=False)

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"Track & Comparator & $\Delta$MASE [95\% CI] & Win rate [95\% CI] & Cells/origin\\",
        r"\midrule",
    ]
    comp_labels = {
        "crossfit_all": "Cross-fit, all transforms",
        "crossfit_nontrivial": "Cross-fit, non-identity",
        "crossfit_author": "Cross-fit, author-matched",
    }
    for row in crossfit.itertuples(index=False):
        track = "Classical" if row.track == "classic" else "Deep"
        lines.append(
            f"{track} & {comp_labels[row.comparator]} & "
            f"{row.mean_delta:.3f} [{row.delta_ci_low:.3f}, {row.delta_ci_high:.3f}] & "
            f"{100 * row.win_rate:.1f}\\% [{100 * row.win_ci_low:.1f}, {100 * row.win_ci_high:.1f}] & "
            f"{row.mean_cells_per_origin:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Cross-fitted oracle-assisted comparators within replications 15--29. For each target replication, the transform is selected on the other fourteen evaluation replications and evaluated only on the target replication. ``Author-matched'' restricts the candidate set to the frozen author map and therefore measures a label-prior benchmark rather than an unrestricted oracle.}",
            r"\label{tab:wp8-crossfit}",
            r"\end{table}",
        ]
    )
    (paper_root / "data" / "generated" / "wp8_crossfit_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    paper_root = args.paper_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (paper_root / "data" / "generated").mkdir(parents=True, exist_ok=True)

    selection_rows = []
    dgp_rows = []
    oracle_rows = []
    oracle_cells = []
    crossfit_rows = []
    bootstrap_rows = []
    diagnostics = {
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "bootstrap_draws": int(args.bootstrap),
        "selection_seed": int(args.seed),
        "crossfit_seed": int(args.seed + 101),
        "validation_reps": list(VALIDATION_REPS),
        "evaluation_reps": list(EVALUATION_REPS),
        "concordance_threshold": CONCORDANCE_THRESHOLD,
        "winsor_bounds": [0.05, 0.95],
        "tracks": {},
        "note": "Oracle-assisted categories use evaluation-period outcomes descriptively and are not confirmatory tests.",
    }

    for track_index, track in enumerate(TRACKS):
        panel = build_panel(paper_root, track)
        mean_chosen = None
        track_selection = []
        track_dgp = []
        for method_index, method in enumerate(METHODS):
            chosen, dgp_frame, point = point_selection(panel, method)
            if method == "mean":
                mean_chosen = chosen
            track_selection.append(point)
            track_dgp.append(dgp_frame)
        boot_summary, boot_dgp, boot_diag = bootstrap_selection(
            panel, args.bootstrap, args.seed + 1000 * track_index
        )
        selection_rows.extend(track_selection)
        dgp_rows.extend(track_dgp)
        bootstrap_rows.append(boot_summary)
        boot_dgp.to_csv(
            out / f"wp8_selection_by_dgp_bootstrap_{track}.csv",
            index=False,
        )
        oracle, oracle_cell = oracle_diagnostics(panel, mean_chosen)
        oracle_rows.append(oracle)
        oracle_cells.append(oracle_cell)
        crossfit, crossfit_diag = crossfit_oracle(panel, args.bootstrap, args.seed + 1000 * track_index)
        crossfit_rows.append(crossfit)
        diagnostics["tracks"][track] = {
            "n_cells": int(len(panel.cells)),
            "n_dgp": int(len(panel.dgps)),
            "transforms": panel.transforms,
            "selected_evaluation": {row["method"]: row for row in track_selection},
            "selection_bootstrap": boot_diag,
            "oracle_diagnostics": oracle,
            "crossfit": crossfit_diag,
        }

    selection = pd.DataFrame(selection_rows)
    boot = pd.concat(bootstrap_rows, ignore_index=True)
    dgp = pd.concat(dgp_rows, ignore_index=True)
    oracle = pd.DataFrame(oracle_rows)
    crossfit = pd.concat(crossfit_rows, ignore_index=True)

    selection.to_csv(out / "wp8_selection_summary.csv", index=False)
    dgp.to_csv(out / "wp8_selection_by_dgp_point.csv", index=False)
    boot.to_csv(out / "wp8_selection_bootstrap.csv", index=False)
    oracle.to_csv(out / "wp8_oracle_diagnostics.csv", index=False)
    pd.concat(oracle_cells, ignore_index=True).to_csv(out / "wp8_oracle_cell_diagnostics.csv", index=False)
    crossfit.to_csv(out / "wp8_crossfit_summary.csv", index=False)
    (out / "wp8_audit_manifest.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")
    render_tables(out, paper_root, selection, oracle, crossfit, boot)

    print(selection.to_string(index=False))
    print("\nOracle diagnostics\n" + oracle.to_string(index=False))
    print("\nCross-fit diagnostics\n" + crossfit.to_string(index=False))
    print(f"\nOutputs: {out}")


if __name__ == "__main__":
    main()







