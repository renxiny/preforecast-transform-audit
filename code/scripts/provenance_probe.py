"""Read-only provenance probe: recompute author-published numbers from results/."""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from dgp_balanced import DGPS, make_dgp  # noqa: E402
from full_experiment import unit_root_rule_transform  # noqa: E402

df = pd.read_csv(os.path.join(ROOT, "results", "production_grid_final.csv"))
print("grid rows:", len(df), "reps:", sorted(df.rep.unique()),
      "dgps:", df.dgp.nunique(), "transforms:", df["transform"].nunique(),
      "models:", sorted(df.model.unique()), "h:", sorted(df.h.unique()))

# ---- matched vs none ----
base = df[df["transform"] == "none"][["dgp", "rep", "h", "model", "MASE"]].rename(
    columns={"MASE": "none_MASE"})
m = df.merge(base, on=["dgp", "rep", "h", "model"], how="left")
m["beats_none"] = m.MASE < m.none_MASE
print("\n[matched vs none] win rate by matched flag:")
print(m.groupby("matched")["beats_none"].agg(["mean", "count"]).round(6).to_string())
print("\n[matched vs none] mean / median MASE by matched flag (all cells):")
print(m.groupby("matched")["MASE"].agg(["mean", "median", "count"]).round(6).to_string())
nonnone = m[m["transform"] != "none"]
print("\n[matched vs none] mean MASE excluding 'none' rows:")
print(nonnone.groupby("matched")["MASE"].agg(["mean", "median", "count"]).round(6).to_string())

# ---- h=24 ----
h24 = df[df.h == 24]
print("\n[h=24] mean MASE by transform:")
print(h24.groupby("transform")["MASE"].agg(["mean", "median", "count"]).round(6).sort_values("mean").to_string())
print("\n[h=24] mean MASE by matched flag:")
print(h24.groupby("matched")["MASE"].agg(["mean", "median", "count"]).round(6).to_string())

# ---- selectors recomputed from published grid ----
g = df.groupby(["dgp", "rep", "h", "transform"])["MASE"].mean().reset_index()
g["oracle"] = g.groupby(["dgp", "rep", "h"])["MASE"].transform("min")
rule_choice = {}
for di, name in enumerate(DGPS):
    for rep in df.rep.unique():
        rng = np.random.default_rng(1000 * di + rep)
        series, _ = make_dgp(name, rng)
        rule_choice[(name, rep)] = unit_root_rule_transform(series[:-4])

def regret_for(method):
    recs = []
    for (dgp, rep, h), sub in g.groupby(["dgp", "rep", "h"]):
        mm = dict(zip(sub["transform"], sub.MASE))
        oracle = sub.oracle.iloc[0]
        if method == "none":
            choice = "none"
        elif method == "blanket_difference":
            choice = "difference"
        elif method == "blanket_detrend":
            choice = "linear_detrend"
        elif method == "unit_root_rule":
            choice = rule_choice.get((dgp, rep), "none")
        elif method == "oos_validation":
            h4 = g[(g.dgp == dgp) & (g.rep == rep) & (g.h == 4)]
            choice = h4.loc[h4.MASE.idxmin(), "transform"] if len(h4) else "none"
        val = mm.get(choice, mm.get("none"))
        recs.append((method, val, val - oracle))
    return pd.DataFrame(recs, columns=["method", "MASE", "regret"])

sel = pd.concat([regret_for(x) for x in
                 ["none", "blanket_difference", "blanket_detrend",
                  "unit_root_rule", "oos_validation"]], ignore_index=True)
print("\n[selector regrets] recomputed from production_grid_final.csv:")
print(sel.groupby("method").agg(mean_MASE=("MASE", "mean"),
                                mean_regret=("regret", "mean")).round(6)
      .sort_values("mean_regret").to_string())
author_sel = pd.read_csv(os.path.join(ROOT, "results", "selector_results.csv"))
print("\n[selector regrets] author selector_results.csv:")
print(author_sel.groupby("method")["regret"].mean().round(6).sort_values().to_string())
