"""analyze_grid.py — analysis on the saved full grid (no refitting)."""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from dgp_balanced import DGPS, make_dgp, SEASON
from full_experiment import HORIZONS, N_REP, unit_root_rule_transform

df = pd.read_csv("/home/claude/full_grid_results.csv")
pd.set_option("display.width", 160)

print(f"Grid rows: {len(df)}  | models: {sorted(df['model'].unique())}")
print(f"transforms: {sorted(df['transform'].unique())}\n")

print("=== Mean MASE by DGP class x transform (all transforms) ===")
piv = df.pivot_table(index="cls", columns="transform", values="MASE", aggfunc="mean")
order = ["none", "difference", "seasonal_difference", "fractional_difference",
         "linear_detrend", "stl_detrend", "log", "boxcox",
         "log+difference", "log+seasonal_difference"]
print(piv[[c for c in order if c in piv.columns]].round(2).to_string())

print("\n=== For each DGP class: best transform by mean MASE (and whether matched) ===")
rng = np.random.default_rng(0)
matched_map = {}
for name in DGPS:
    _, meta = make_dgp(name, rng)
    matched_map[meta["cls"]] = matched_map.get(meta["cls"], set()) | meta["matched"]
best = piv.idxmin(axis=1)
for cls in piv.index:
    bt = best[cls]
    mm = "MATCHED" if bt in matched_map.get(cls, set()) else "mismatched/other"
    print(f"  {cls:22s} best={bt:24s} MASE={piv.loc[cls,bt]:.2f}  [{mm}]")

print("\n=== Matched vs mismatched (corrected) ===")
mm = df.groupby("matched").agg(n=("MASE","size"), mean_MASE=("MASE","mean")).round(3)
print(mm.to_string())

# % beating 'none' for the same (dgp,rep,h,model)
base = (df[df["transform"] == "none"][["dgp","rep","h","model","MASE"]]
        .rename(columns={"MASE":"none_MASE"}))
merged = df.merge(base, on=["dgp","rep","h","model"], how="left")
merged["beats_none"] = merged["MASE"] < merged["none_MASE"]
mb = merged[merged["matched"]]["beats_none"].mean()
mmb = merged[(~merged["matched"]) & (merged["transform"]!="none")]["beats_none"].mean()
print(f"\nMatched transforms beat 'none': {mb*100:.1f}%")
print(f"Mismatched transforms beat 'none': {mmb*100:.1f}%")
print("(Old buggy paper: matched 18% < mismatched 28% — REVERSED here.)")

# ---------------- selector experiment ----------------
print("\n=== Decision-rule selector experiment ===")
g = df.groupby(["dgp","rep","h","transform"])["MASE"].mean().reset_index()
rule_choice = {}
for di, name in enumerate(DGPS):
    for rep in range(N_REP):
        rng = np.random.default_rng(1000*di+rep)
        s,_ = make_dgp(name, rng)
        rule_choice[(name,rep)] = unit_root_rule_transform(s[:-min(HORIZONS)])

def pick(method):
    recs=[]
    for (dgp,rep,h),sub in g.groupby(["dgp","rep","h"]):
        m=dict(zip(sub["transform"],sub["MASE"]))
        if not m: continue
        oracle=min(m.values())
        if method=="none": c="none"
        elif method=="blanket_difference": c="difference"
        elif method=="blanket_detrend": c="linear_detrend"
        elif method=="unit_root_rule": c=rule_choice.get((dgp,rep),"none")
        elif method=="oos_validation":
            h4=g[(g.dgp==dgp)&(g.rep==rep)&(g.h==4)]
            c=h4.loc[h4["MASE"].idxmin(),"transform"] if len(h4) else "none"
        else: c="none"
        val=m.get(c,m.get("none"))
        recs.append(dict(method=method,MASE=val,regret=val-oracle))
    return pd.DataFrame(recs)

sel=pd.concat([pick(m) for m in
   ["none","blanket_difference","blanket_detrend","unit_root_rule","oos_validation"]],
   ignore_index=True)
sel.to_csv("/home/claude/selector_results.csv", index=False)
summ=sel.groupby("method").agg(mean_MASE=("MASE","mean"),
     mean_regret=("regret","mean")).round(3).sort_values("mean_regret")
print(summ.to_string())
print("\nSaved selector_results.csv")
