from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DGPS = ["linear_trend", "random_walk", "arfima_d40", "multiplicative_variance"]
HORIZONS = [4, 12, 24]
REPS = range(15)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--paper-root", type=Path, default=Path(r"D:\xuexi\yanjiusheng\非平稳\boundary_paper"))
    p.add_argument("--auto", type=Path, default=Path(r"D:\xuexi\yanjiusheng\预印本复现\fuxian\output\representation_bridge_full_auto_arima_20261213\bridge_cells.csv"))
    p.add_argument("--revin", type=Path, default=Path(r"D:\xuexi\yanjiusheng\预印本复现\fuxian\output\representation_bridge_full_revin_20261213\bridge_cells.csv"))
    p.add_argument("--out", type=Path, default=Path(r"D:\xuexi\yanjiusheng\预印本复现\fuxian\output\representation_bridge_analysis_20261213"))
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261213)
    return p.parse_args()


def author_map(root: Path):
    cs = pd.read_csv(root / "data/deep/analysis/cell_summary.csv")
    return {g.dgp.iloc[0]: set(g.loc[g.matched.astype(bool), "transform"]) for _, g in cs.groupby("dgp")}


def load_baseline(root: Path, track: str, model: str) -> pd.DataFrame:
    paths = sorted((root / "data" / track / "raw").glob("replication_log_rep*.csv"))
    cols = ["dgp", "transform", "model", "horizon", "rep", "MASE", "status"]
    d = pd.concat([pd.read_csv(p, usecols=cols) for p in paths], ignore_index=True)
    d = d[(d.model.eq(model)) & d.status.eq("ok") & d.dgp.isin(DGPS) & d.rep.isin(REPS)].copy()
    return d


def effect_by_rep(d: pd.DataFrame, amap: dict, stat: str = "mean") -> pd.DataFrame:
    d = d.copy()
    d["matched"] = [td in amap.get(g, set()) for g, td in zip(d["dgp"], d["transform"])]
    rows = []
    for (g, h, r), s in d.groupby(["dgp", "horizon", "rep"]):
        mt = s[s["matched"]]["MASE"].dropna()
        mm = s[(~s["matched"]) & s["transform"].ne("none")]["MASE"].dropna()
        if not len(mt) or not len(mm):
            continue
        if stat == "mean":
            m = mt.mean(); mis = mm.mean()
        elif stat == "median":
            m = mt.median(); mis = mm.median()
        else:
            raise ValueError(stat)
        rows.append({"dgp": g, "horizon": int(h), "rep": int(r), "gap": float(mis - m)})
    return pd.DataFrame(rows)


def summarize(arm: str, baseline: pd.DataFrame, bridge: pd.DataFrame, bootstrap: int, seed: int):
    base_mean = effect_by_rep(baseline, AMAP, "mean").rename(columns={"gap": "baseline_gap_mean"})
    bridge_mean = effect_by_rep(bridge, AMAP, "mean").rename(columns={"gap": "bridge_gap_mean"})
    base_med = effect_by_rep(baseline, AMAP, "median").rename(columns={"gap": "baseline_gap_median"})
    bridge_med = effect_by_rep(bridge, AMAP, "median").rename(columns={"gap": "bridge_gap_median"})
    merged = base_mean.merge(bridge_mean, on=["dgp", "horizon", "rep"], validate="one_to_one")
    merged = merged.merge(base_med, on=["dgp", "horizon", "rep"], validate="one_to_one")
    merged = merged.merge(bridge_med, on=["dgp", "horizon", "rep"], validate="one_to_one")
    merged["attenuation_mean"] = merged["baseline_gap_mean"] - merged["bridge_gap_mean"]
    merged["attenuation_median"] = merged["baseline_gap_median"] - merged["bridge_gap_median"]
    summary_rows = []
    dgp_rows = []
    rng = np.random.default_rng(seed)
    for horizon, s in merged.groupby("horizon", sort=True):
        by_dgp = s.groupby("dgp")[["attenuation_mean", "attenuation_median"]].mean().reindex(DGPS).dropna()
        draws_mean = np.array([by_dgp["attenuation_mean"].iloc[rng.integers(0, len(by_dgp), len(by_dgp))].mean() for _ in range(bootstrap)])
        draws_med = np.array([by_dgp["attenuation_median"].iloc[rng.integers(0, len(by_dgp), len(by_dgp))].mean() for _ in range(bootstrap)])
        summary_rows.append({
            "arm": arm, "horizon": int(horizon),
            "baseline_gap_mean": float(s["baseline_gap_mean"].mean()), "bridge_gap_mean": float(s["bridge_gap_mean"].mean()),
            "attenuation_mean": float(s["attenuation_mean"].mean()), "attenuation_mean_low": float(np.quantile(draws_mean, .025)), "attenuation_mean_high": float(np.quantile(draws_mean, .975)),
            "baseline_gap_median": float(s["baseline_gap_median"].mean()), "bridge_gap_median": float(s["bridge_gap_median"].mean()),
            "attenuation_median": float(s["attenuation_median"].mean()), "attenuation_median_low": float(np.quantile(draws_med, .025)), "attenuation_median_high": float(np.quantile(draws_med, .975)),
            "n_dgp": int(len(by_dgp)),
        })
        for dgp, g in s.groupby("dgp"):
            dgp_rows.append({"arm": arm, "horizon": int(horizon), "dgp": dgp,
                             "baseline_gap_mean": float(g["baseline_gap_mean"].mean()), "bridge_gap_mean": float(g["bridge_gap_mean"].mean()),
                             "attenuation_mean": float(g["attenuation_mean"].mean()), "baseline_gap_median": float(g["baseline_gap_median"].mean()),
                             "bridge_gap_median": float(g["bridge_gap_median"].mean()), "attenuation_median": float(g["attenuation_median"].mean())})
    return pd.DataFrame(summary_rows), pd.DataFrame(dgp_rows)

def main():
    args = parse_args(); root = args.paper_root.resolve(); out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    global AMAP
    AMAP = author_map(root)
    auto = pd.read_csv(args.auto)
    revin = pd.read_csv(args.revin)
    fixed_arima = load_baseline(root, "classic", "arima")
    baseline_gru = load_baseline(root, "deep", "gru")
    auto_summary, auto_dgp = summarize("auto_arima", fixed_arima, auto, args.bootstrap, args.seed)
    revin_summary, revin_dgp = summarize("gru_revin", baseline_gru, revin, args.bootstrap, args.seed + 1)
    summary = pd.concat([auto_summary, revin_summary], ignore_index=True)
    by_dgp = pd.concat([auto_dgp, revin_dgp], ignore_index=True)
    summary.to_csv(out / "bridge_gap_summary.csv", index=False); by_dgp.to_csv(out / "bridge_gap_by_dgp.csv", index=False)
    summary.to_csv(root / "data/derived/bridge_gap_summary.csv", index=False)
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small", r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Bridge & $h$ & Baseline median gap & Bridge median gap & Median attenuation & 95\% CI\\", r"\midrule"]
    for row in summary.itertuples(index=False):
        arm = "Auto-ARIMA" if row.arm == "auto_arima" else "GRU+RevIN"
        lines.append(f"{arm} & {row.horizon} & {row.baseline_gap_median:.3f} & {row.bridge_gap_median:.3f} & {row.attenuation_median:.3f} & [{row.attenuation_median_low:.3f}, {row.attenuation_median_high:.3f}] \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  r"\caption{Representation bridge on the four-DGP subset, using median MASE gaps to avoid domination by a single extreme cell. Gap is mismatched minus matched; attenuation is baseline gap minus bridge gap. Positive attenuation indicates that the stronger representation absorbs part of the matching benefit. Intervals use a four-DGP cluster bootstrap and are descriptive.}",
                  r"\label{tab:bridge-gap}", r"\end{table}"])
    (root / "data/generated/bridge_gap_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False)); print("\nBy DGP\n" + by_dgp.to_string(index=False))


if __name__ == "__main__":
    main()



