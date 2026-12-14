"""Step-7 analysis: recompute the three primary endpoints from a raw run.

Reads per-replication long tables produced by repro_runner.py, reproduces the
author's estimator definitions from protocol_extraction.md, and adds bootstrap
95% CI (resampling replications) + Monte Carlo standard error.
"""
import argparse
import glob
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "src"))

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from dgp_balanced import DGPS, make_dgp
from full_experiment import unit_root_rule_transform

AUTHOR_SELECTOR_ORDER = ["oos_validation", "unit_root_rule",
                         "blanket_detrend", "none", "blanket_difference"]
METHODS = AUTHOR_SELECTOR_ORDER


def load_raw(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "replication_log_rep*.csv")))
    if not files:
        raise SystemExit(f"no raw CSVs in {raw_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # matched depends only on the DGP (not on the random draw): rebuild the
    # author's per-cell flag from dgp_balanced.make_dgp() meta.
    matched_map = {name: make_dgp(name, np.random.default_rng(0))[1]["matched"]
                   for name in DGPS}
    df["matched"] = [t in matched_map[d]
                     for d, t in zip(df["dgp"], df["transform"])]
    return df, files


def endpoint_matched(df):
    """Win rate vs 'none' and mean MASE, matched vs mismatched.

    Primary paper口径 includes 'none' self-comparison cells in the mismatched
    group (they are always False).  Author notebook口径 excludes them.
    """
    ok = df[df["status"] == "ok"].copy()
    base = (ok[ok["transform"] == "none"][["dgp", "rep", "horizon", "model", "MASE"]]
            .rename(columns={"MASE": "none_MASE"}))
    m = ok.merge(base, on=["dgp", "rep", "horizon", "model"], how="left")
    m["beats"] = m.MASE < m.none_MASE
    rows = []
    for rep, sub in m.groupby("rep"):
        mt = sub[sub.matched]
        mm_all = sub[~sub.matched]
        mm = mm_all[mm_all["transform"] != "none"]
        rows.append(dict(
            rep=rep,
            matched_win=mt.beats.mean(),
            mismatched_win_paper=mm_all.beats.mean(),
            mismatched_win_author=mm.beats.mean(),
            matched_mean_mase=mt.MASE.mean(),
            mismatched_mean_mase_paper=mm_all.MASE.mean(),
            mismatched_mean_mase_author=mm.MASE.mean(),
            n_matched=len(mt), n_mismatched_paper=len(mm_all),
        ))
    per_rep = pd.DataFrame(rows).sort_values("rep")
    cols = [c for c in per_rep.columns if c != "rep"]
    point = per_rep[cols].mean()
    mc_se = per_rep[cols].std(ddof=1) / np.sqrt(len(per_rep))
    rng = np.random.default_rng(20261125)
    reps = per_rep.rep.values
    boot = []
    for _ in range(2000):
        pick = rng.choice(reps, size=len(reps), replace=True)
        boot.append(per_rep.set_index("rep").loc[pick, cols].mean())
    boot = pd.DataFrame(boot)
    ci = {c: tuple(np.percentile(boot[c], [2.5, 97.5])) for c in cols}
    return per_rep, point, mc_se, ci


def endpoint_selectors(df):
    ok = df[df["status"] == "ok"]
    g = ok.groupby(["dgp", "rep", "horizon", "transform"])["MASE"].mean().reset_index()
    g["oracle"] = g.groupby(["dgp", "rep", "horizon"])["MASE"].transform("min")

    # unit_root_rule needs the SAME per-(dgp,rep) random stream as the raw run.
    seed_mode = "author"
    meta_path = os.path.join(df.attrs.get("raw_dir", "."), "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            seed_mode = json.load(fh).get("seed_mode", "author")
    rule_choice = {}
    for di, name in enumerate(DGPS):
        for rep in sorted(g.rep.unique()):
            seed = (1000 * di + rep) if seed_mode == "author" else (100000 + 1000 * di + rep)
            series, _ = make_dgp(name, np.random.default_rng(seed))
            rule_choice[(name, rep)] = unit_root_rule_transform(series[:-4])

    recs = []
    for (dgp, rep, h), sub in g.groupby(["dgp", "rep", "horizon"]):
        mm = dict(zip(sub["transform"], sub.MASE))
        oracle = sub.oracle.iloc[0]
        choices = {
            "none": "none",
            "blanket_difference": "difference",
            "blanket_detrend": "linear_detrend",
            "unit_root_rule": rule_choice.get((dgp, rep), "none"),
        }
        h4 = g[(g.dgp == dgp) & (g.rep == rep) & (g.horizon == 4)]
        choices["oos_validation"] = (
            h4.loc[h4.MASE.idxmin(), "transform"] if len(h4) else "none")
        for method in METHODS:
            val = mm.get(choices[method], mm.get("none"))
            recs.append(dict(dgp=dgp, rep=rep, horizon=h, method=method,
                             chosen=choices[method], MASE=val, regret=val - oracle))
    sel = pd.DataFrame(recs)
    per_rep = sel.groupby(["rep", "method"])["regret"].mean().unstack()
    point = per_rep.mean()
    mc_se = per_rep.std(ddof=1) / np.sqrt(len(per_rep))
    rng = np.random.default_rng(20261125)
    boot = []
    reps = per_rep.index.values
    for _ in range(2000):
        boot.append(per_rep.loc[rng.choice(reps, len(reps), replace=True)].mean())
    boot = pd.DataFrame(boot)
    ci = {c: tuple(np.percentile(boot[c], [2.5, 97.5])) for c in boot.columns}
    order = list(point.sort_values().index)
    tau, tau_p = kendalltau(
        [METHODS.index(m) for m in order],
        [METHODS.index(m) for m in AUTHOR_SELECTOR_ORDER])
    return sel, per_rep, point, mc_se, ci, order, tau, tau_p


def endpoint_linear_trend(df):
    ok = df[df["status"] == "ok"]
    sub = ok[ok.dgp == "linear_trend"]
    piv = sub.groupby(["rep", "transform"])["MASE"].mean().unstack()
    per_rep = pd.DataFrame({
        "rep": piv.index,
        "none": piv["none"].values,
        "difference": piv["difference"].values,
    })
    per_rep["delta"] = per_rep.difference - per_rep.none
    point = per_rep[["none", "difference", "delta"]].mean()
    mc_se = per_rep[["none", "difference", "delta"]].std(ddof=1) / np.sqrt(len(per_rep))
    rng = np.random.default_rng(20261125)
    boot = np.array([
        per_rep.iloc[rng.choice(len(per_rep), len(per_rep), replace=True)][
            ["none", "difference", "delta"]].mean().values
        for _ in range(2000)])
    ci = {c: tuple(np.percentile(boot[:, i], [2.5, 97.5]))
          for i, c in enumerate(["none", "difference", "delta"])}
    return per_rep, point, mc_se, ci


def author_reference(grid_path):
    """Recompute the author's published endpoint values from their CSVs."""
    d = pd.read_csv(grid_path)
    matched_map = {name: make_dgp(name, np.random.default_rng(0))[1]["matched"]
                   for name in DGPS}
    d["matched"] = [t in matched_map[g] for g, t in zip(d["dgp"], d["transform"])]
    base = (d[d["transform"] == "none"][["dgp", "rep", "h", "model", "MASE"]]
            .rename(columns={"MASE": "none_MASE"}))
    m = d.merge(base, on=["dgp", "rep", "h", "model"], how="left")
    m["beats"] = m.MASE < m.none_MASE
    mt = m[m.matched]; mm = m[~m.matched]
    lt = d[d.dgp == "linear_trend"].groupby("transform")["MASE"].mean()
    sel_path = os.path.join(os.path.dirname(grid_path), "selector_results.csv")
    sel = pd.read_csv(sel_path).groupby("method")["regret"].mean().sort_values()
    return {
        "matched_win": float(mt.beats.mean()),
        "mismatched_win_paper": float(mm.beats.mean()),
        "mismatched_win_author": float(mm[mm["transform"] != "none"].beats.mean()),
        "matched_mean_mase": float(mt.MASE.mean()),
        "mismatched_mean_mase_paper": float(mm.MASE.mean()),
        "selector_order": list(sel.index),
        "selector_regret": {k: float(v) for k, v in sel.items()},
        "linear_trend_none": float(lt["none"]),
        "linear_trend_difference": float(lt["difference"]),
        "linear_trend_delta": float(lt["difference"] - lt["none"]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--author-grid", default="results/production_grid_final.csv")
    p.add_argument("--out", default="results/derived")
    p.add_argument("--max-reps", type=int, default=0,
                   help="only use reps 0..max_reps-1 (R-convergence sensitivity)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df, files = load_raw(args.raw)
    if args.max_reps:
        df = df[df["rep"] < args.max_reps].reset_index(drop=True)
    df.attrs["raw_dir"] = args.raw

    per1, pt1, se1, ci1 = endpoint_matched(df)
    sel, persel, ptsel, sesel, cisel, order, tau, tau_p = endpoint_selectors(df)
    perlt, ptlt, selt, cilt = endpoint_linear_trend(df)

    fails = df[df.status != "ok"].groupby(
        ["dgp", "transform", "model", "horizon", "status"]).size().reset_index(name="n")
    fails.to_csv(os.path.join(args.out, "failure_cells.csv"), index=False)
    per1.to_csv(os.path.join(args.out, "endpoint1_per_rep.csv"), index=False)
    perlt.to_csv(os.path.join(args.out, "linear_trend_per_rep.csv"), index=False)
    sel.to_csv(os.path.join(args.out, "selector_per_cell.csv"), index=False)

    summary = {
        "raw_dir": args.raw,
        "n_reps": int(df.rep.nunique()),
        "n_cells": len(df),
        "n_ok": int((df.status == "ok").sum()),
        "n_failed": int((df.status != "ok").sum()),
        "endpoint1": {c: {"point": float(pt1[c]), "mc_se": float(se1[c]),
                          "ci95": [float(x) for x in ci1[c]]} for c in pt1.index},
        "selector": {"order": order, "kendall_tau_vs_author": float(tau),
                     "tau_p": float(tau_p),
                     **{c: {"point": float(ptsel[c]), "mc_se": float(sesel[c]),
                            "ci95": [float(x) for x in cisel[c]]} for c in ptsel.index}},
        "linear_trend": {c: {"point": float(ptlt[c]), "mc_se": float(selt[c]),
                             "ci95": [float(x) for x in cilt[c]]} for c in ptlt.index},
        "author_reference": author_reference(args.author_grid),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
