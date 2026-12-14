"""Analyze paired deep-model transform effects by DGP and horizon."""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "src"))
from dgp_balanced import DGPS, make_dgp  # noqa: E402

KEY = ["dgp", "rep", "horizon", "model"]
CELL_KEY = ["dgp", "rep", "horizon", "model", "transform"]
BANK_KEY = ["dgp", "rep", "horizon", "transform"]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256sums(raw_dir):
    path = os.path.join(raw_dir, "SHA256SUMS")
    if not os.path.exists(path):
        return {"present": False, "checked": 0, "mismatches": []}
    checked = 0
    mismatches = []
    with open(path, encoding="ascii") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            expected, name = line.split(None, 1)
            target = os.path.join(raw_dir, name.strip())
            if not os.path.isfile(target) or sha256_file(target) != expected:
                mismatches.append(name.strip())
            checked += 1
    if mismatches:
        raise ValueError(f"SHA256SUMS mismatch: {mismatches}")
    return {"present": True, "checked": checked, "mismatches": []}


def mark_success(frame):
    out = frame.copy()
    out["success"] = (
        out["status"].eq("ok") & out["MASE"].notna() & np.isfinite(out["MASE"])
        & out["sMAPE"].notna() & np.isfinite(out["sMAPE"])
    )
    return out


def load_rows(raw_dir, max_reps=None):
    paths = sorted(glob.glob(os.path.join(raw_dir, "replication_log_rep*.csv")))
    if not paths:
        raise FileNotFoundError(f"no replication_log_rep*.csv under {raw_dir}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if max_reps is not None:
            frame = frame[frame["rep"] < max_reps]
        if not frame.empty:
            frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    duplicated = df.duplicated(CELL_KEY).sum()
    if duplicated:
        raise ValueError(f"duplicate cells: {duplicated}")
    return df


def matched_map():
    rng = np.random.default_rng(20261128)
    result = {}
    for name in DGPS:
        _, meta = make_dgp(name, rng)
        result[name] = set(meta["matched"])
    return result


def build_classic_comparison(deep_ok, classic_dir, max_reps=None):
    if not classic_dir or not glob.glob(os.path.join(classic_dir, "replication_log_rep*.csv")):
        return None, None, {
            "available": False,
            "reason": "no classic replication files",
            "seed_mismatches": None,
        }
    classic = mark_success(load_rows(classic_dir, max_reps))
    classic_ok = classic[classic["success"]].copy()
    if classic_ok.empty:
        return None, None, {
            "available": False,
            "reason": "no successful classic cells",
            "seed_mismatches": None,
        }

    bank = classic_ok.groupby(BANK_KEY).agg(
        bank_mean_MASE=("MASE", "mean"),
        bank_mean_sMAPE=("sMAPE", "mean"),
        bank_best_MASE=("MASE", "min"),
        bank_best_sMAPE=("sMAPE", "min"),
        n_bank_models=("model", "nunique"),
        classic_seed=("seed", "first"),
        classic_seed_n=("seed", "nunique"),
    ).reset_index()
    best_idx = classic_ok.groupby(BANK_KEY)["MASE"].idxmin()
    best_models = classic_ok.loc[best_idx, BANK_KEY + ["model"]].rename(
        columns={"model": "bank_best_model"}
    )
    bank = bank.merge(best_models, on=BANK_KEY, how="left", validate="one_to_one")

    compared = deep_ok.merge(
        bank, on=BANK_KEY, how="left", validate="many_to_one"
    )
    compared["delta_vs_bank_mean_MASE"] = (
        compared["MASE"] - compared["bank_mean_MASE"]
    )
    compared["delta_vs_bank_best_MASE"] = (
        compared["MASE"] - compared["bank_best_MASE"]
    )
    compared["delta_vs_bank_mean_sMAPE"] = (
        compared["sMAPE"] - compared["bank_mean_sMAPE"]
    )
    compared["delta_vs_bank_best_sMAPE"] = (
        compared["sMAPE"] - compared["bank_best_sMAPE"]
    )
    compared["seed_match"] = compared["dgp_seed"].eq(compared["classic_seed"])

    effects = (
        compared.dropna(subset=["bank_mean_MASE"])
        .groupby(["model", "dgp", "cls", "horizon", "transform"])
        .agg(
            n_rep=("rep", "nunique"),
            mean_deep_MASE=("MASE", "mean"),
            mean_bank_MASE=("bank_mean_MASE", "mean"),
            mean_bank_best_MASE=("bank_best_MASE", "mean"),
            mean_delta_vs_bank_mean=("delta_vs_bank_mean_MASE", "mean"),
            mean_delta_vs_bank_best=("delta_vs_bank_best_MASE", "mean"),
            mean_delta_sMAPE_vs_bank_mean=("delta_vs_bank_mean_sMAPE", "mean"),
            mean_delta_sMAPE_vs_bank_best=("delta_vs_bank_best_sMAPE", "mean"),
            mean_n_bank_models=("n_bank_models", "mean"),
        )
        .reset_index()
        .sort_values(["model", "horizon", "dgp", "transform"])
    )
    info = {
        "available": True,
        "classic_dir": os.path.abspath(classic_dir),
        "classic_models": sorted(classic["model"].unique().tolist()),
        "matched_deep_cells": int(compared["bank_mean_MASE"].notna().sum()),
        "unmatched_deep_cells": int(compared["bank_mean_MASE"].isna().sum()),
        "seed_mismatches": int((~compared["seed_match"].fillna(False)).sum()),
        "seed_missing": int(compared["seed_match"].isna().sum()),
        "best_model_is_oracle": True,
    }
    return compared, effects, info


def bootstrap_effect(effect_frame, n_boot, seed):
    grouped = {
        dgp: group["effect"].to_numpy(float)
        for dgp, group in effect_frame.groupby("dgp")
        if len(group) >= 2
    }
    if not grouped:
        return {k: np.nan for k in (
            "effect", "ci_low", "ci_high", "p_raw", "mcse", "n_dgp", "n_rep_min", "n_rep_max"
        )}
    dgp_means = np.array([values.mean() for values in grouped.values()])
    point = float(dgp_means.mean())
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    arrs = list(grouped.values())
    for b in range(n_boot):
        draw_means = np.empty(len(arrs))
        for i, values in enumerate(arrs):
            draw = rng.choice(values, size=len(values), replace=True)
            draw_means[i] = draw.mean()
        boot[b] = draw_means.mean()
    p_raw = 2.0 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0)))
    p_raw = min(1.0, max(1.0 / (n_boot + 1), p_raw))
    variance = sum(np.var(values, ddof=1) / len(values) for values in arrs)
    mcse = float(np.sqrt(variance) / len(arrs))
    return {
        "effect": point,
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "p_raw": p_raw,
        "mcse": mcse,
        "n_dgp": len(arrs),
        "n_rep_min": int(min(len(v) for v in arrs)),
        "n_rep_max": int(max(len(v) for v in arrs)),
    }


def bh_adjust(frame, family_size, label):
    out = frame.copy()
    if out.empty:
        out["p_BH"] = []
        return out
    out["p_BH"] = multipletests(out["p_raw"].fillna(1.0), method="fdr_bh")[1]
    if len(out) != family_size:
        print(
            f"[WARN] {label} family has {len(out)} estimable tests, "
            f"pre-registered size is {family_size}",
            flush=True,
        )
    return out


def build_per_dgp_effects(cells):
    def summarize(group):
        valid = group.dropna(subset=["delta", "matched"])
        matched = valid[valid["matched"]]
        mismatched = valid[~valid["matched"]]
        if matched.empty or mismatched.empty:
            return pd.Series({
                "matched_delta": np.nan,
                "mismatched_delta": np.nan,
                "effect": np.nan,
                "matched_win_rate": np.nan,
                "mismatched_win_rate": np.nan,
                "n_matched": len(matched),
                "n_mismatched": len(mismatched),
            })
        return pd.Series({
            "matched_delta": matched["delta"].mean(),
            "mismatched_delta": mismatched["delta"].mean(),
            "effect": mismatched["delta"].mean() - matched["delta"].mean(),
            "matched_win_rate": (matched["delta"] < 0).mean(),
            "mismatched_win_rate": (mismatched["delta"] < 0).mean(),
            "n_matched": len(matched),
            "n_mismatched": len(mismatched),
        })

    return (
        cells.groupby(KEY + ["cls"], dropna=False)
        .apply(summarize, include_groups=False)
        .reset_index()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--classic",
        default=os.path.join(_REPO, "fuxian", "output", "raw"),
        help="classic-model raw directory for descriptive paired comparison",
    )
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--max-reps", type=int, default=None)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("bootstrap must be >= 100")
    os.makedirs(args.out, exist_ok=True)

    sha_status = verify_sha256sums(args.raw)
    df = load_rows(args.raw, args.max_reps)
    match = matched_map()
    df["matched"] = df.apply(
        lambda row: row["transform"] in match.get(row["dgp"], set()), axis=1
    )
    df = mark_success(df)
    failures = df[~df["success"]]
    failure_summary = (
        failures.groupby(["model", "transform", "status", "failure_reason"], dropna=False)
        .size().rename("n").reset_index()
        if not failures.empty else pd.DataFrame(
            columns=["model", "transform", "status", "failure_reason", "n"]
        )
    )
    failure_summary.to_csv(os.path.join(args.out, "failure_summary.csv"), index=False)

    ok = df[df["success"]].copy()
    cell_summary = (
        ok.groupby(["model", "dgp", "cls", "horizon", "transform", "matched"])
        .agg(
            n_rep=("rep", "nunique"),
            mean_MASE=("MASE", "mean"),
            sd_MASE=("MASE", "std"),
            mean_sMAPE=("sMAPE", "mean"),
            sd_sMAPE=("sMAPE", "std"),
        )
        .reset_index()
        .sort_values(["model", "horizon", "dgp", "transform"])
    )
    cell_summary.to_csv(os.path.join(args.out, "cell_summary.csv"), index=False)

    baseline = ok[ok["transform"] == "none"][KEY + ["MASE", "sMAPE"]].rename(
        columns={"MASE": "none_MASE", "sMAPE": "none_sMAPE"}
    )
    cells = ok[ok["transform"] != "none"].merge(baseline, on=KEY, how="left")
    cells["delta"] = cells["MASE"] - cells["none_MASE"]
    cells["beats_none"] = cells["delta"] < 0
    cells.to_csv(os.path.join(args.out, "cell_effects.csv"), index=False)

    classic_cells, classic_effects, classic_info = build_classic_comparison(
        ok, args.classic, args.max_reps
    )
    if classic_cells is not None:
        classic_cells.to_csv(
            os.path.join(args.out, "classic_bank_cells.csv"), index=False
        )
        classic_effects.to_csv(
            os.path.join(args.out, "classic_bank_effects.csv"), index=False
        )

    per_dgp = build_per_dgp_effects(cells)
    per_dgp.to_csv(os.path.join(args.out, "per_dgp_effects.csv"), index=False)

    primary_rows = []
    for (model, horizon), group in per_dgp.dropna(subset=["effect"]).groupby(
        ["model", "horizon"]
    ):
        stats = bootstrap_effect(group, args.bootstrap, args.seed)
        primary_rows.append({
            "model": model,
            "horizon": int(horizon),
            **stats,
            "matched_minus_mismatched_delta": -stats["effect"],
        })
    primary = bh_adjust(pd.DataFrame(primary_rows), 6, "primary")
    primary.to_csv(os.path.join(args.out, "primary_effects.csv"), index=False)

    class_rows = []
    for (model, horizon, cls), group in per_dgp.dropna(subset=["effect"]).groupby(
        ["model", "horizon", "cls"]
    ):
        stats = bootstrap_effect(group, args.bootstrap, args.seed)
        class_rows.append({
            "model": model,
            "horizon": int(horizon),
            "cls": cls,
            **stats,
            "matched_minus_mismatched_delta": -stats["effect"],
        })
    class_effects = bh_adjust(pd.DataFrame(class_rows), 54, "class")
    class_effects.to_csv(os.path.join(args.out, "class_effects.csv"), index=False)

    transform_effects = (
        cells.groupby(["model", "dgp", "cls", "horizon", "transform", "matched"])
        .agg(
            n_rep=("rep", "nunique"),
            mean_MASE=("MASE", "mean"),
            sd_MASE=("MASE", "std"),
            mean_sMAPE=("sMAPE", "mean"),
            sd_sMAPE=("sMAPE", "std"),
            mean_delta=("delta", "mean"),
            win_rate_vs_none=("beats_none", "mean"),
        )
        .reset_index()
        .sort_values(["model", "dgp", "horizon", "mean_MASE"])
    )
    transform_effects.to_csv(
        os.path.join(args.out, "transform_effects.csv"), index=False
    )

    interaction = cells.pivot_table(
        index=["dgp", "cls", "horizon", "transform", "rep"],
        columns="model",
        values="delta",
    ).reset_index()
    if {"mlp", "gru"}.issubset(interaction.columns):
        interaction["gru_minus_mlp_delta"] = interaction["gru"] - interaction["mlp"]
        interaction_summary = (
            interaction.dropna(subset=["gru_minus_mlp_delta"])
            .groupby(["dgp", "cls", "horizon", "transform"])
            .agg(
                n_rep=("rep", "nunique"),
                mean_delta_mlp=("mlp", "mean"),
                mean_delta_gru=("gru", "mean"),
                gru_minus_mlp=("gru_minus_mlp_delta", "mean"),
            )
            .reset_index()
            .sort_values(["horizon", "cls", "dgp", "transform"])
        )
        interaction_summary.to_csv(
            os.path.join(args.out, "model_transform_interaction.csv"), index=False
        )

    ranks = ok.groupby(["model", "dgp", "rep", "horizon"]).apply(
        lambda group: group.sort_values("MASE").assign(
            rank=lambda g: np.arange(1, len(g) + 1)
        )[["transform", "rank"]],
        include_groups=False,
    ).reset_index()
    rank_summary = (
        ranks.groupby(["model", "dgp", "horizon", "transform"])
        .agg(
            n_rep_ranked=("rank", "size"),
            mean_rank=("rank", "mean"),
            sd_rank=("rank", "std"),
            top1_share=("rank", lambda values: float(np.mean(values == 1))),
        )
        .reset_index()
    )
    rank_summary.to_csv(os.path.join(args.out, "transform_rank_summary.csv"), index=False)

    meta_path = os.path.join(args.raw, "meta.json")
    run_meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            run_meta = json.load(fh)
    summary = {
        "rows": int(len(df)),
        "success_rows": int(df["success"].sum()),
        "success_rate": float(df["success"].mean()),
        "failure_rows": int((~df["success"]).sum()),
        "reps_present": sorted(int(x) for x in df["rep"].unique()),
        "models": sorted(df["model"].unique().tolist()),
        "dgps": sorted(df["dgp"].unique().tolist()),
        "horizons": sorted(int(x) for x in df["horizon"].unique()),
        "transforms": sorted(df["transform"].unique().tolist()),
        "primary_effect_definition": "mean(mismatched delta) - mean(matched delta); positive favors matched",
        "bootstrap": args.bootstrap,
        "sha256sums": sha_status,
        "classic_comparison": classic_info,
        "run_meta": run_meta,
        "warnings": [],
    }
    if not sha_status["present"]:
        summary["warnings"].append("SHA256SUMS missing; raw bytes were not verified")
    if not classic_info["available"]:
        summary["warnings"].append(
            f"classic comparison unavailable: {classic_info.get('reason')}"
        )
    elif classic_info["seed_mismatches"] or classic_info["seed_missing"]:
        summary["warnings"].append(
            "classic comparison has seed mismatches or missing classic cells; "
            "paired deltas are not on identical DGP draws for those rows"
        )
    if len(primary) != 6:
        summary["warnings"].append(
            f"primary estimable tests={len(primary)}, pre-registered family=6"
        )
    if len(class_effects) != 54:
        summary["warnings"].append(
            f"class estimable tests={len(class_effects)}, pre-registered family=54"
        )
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
