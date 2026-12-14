"""
mediation_and_tests.py
======================
Runs on whatever production_grid.csv exists (any rep count).

(1) Within-replication BH-corrected paired Wilcoxon tests: each transform vs
    'none', paired across (dgp, rep, h, model) cells -> the rigorous version of
    the old Table 4, without pooling-induced confounding.

(2) Stationarity measurement (cheap separate pass): recompute each transform on
    the training series and measure continuous trend / variance / seasonal
    stationarity ratios in [0,1] (ADF+KPSS for trend; Breusch-Pagan + ARCH for
    variance; ACF at the seasonal lag for seasonal).

(3) Per-FAMILY mediation: Path A (transform->stationarity), Path B
    (stationarity->MASE | transform), Path C (transform->MASE total), fit
    separately for differencing / detrending / variance-stabilizing / seasonal
    families -- fixing the original paper's collapse of 13 transforms into one
    binary dummy.
"""
import warnings, numpy as np, pandas as pd, sys, os, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from transformations_fixed import FixedTransformEngine
from dgp_balanced import DGPS, make_dgp, SEASON
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.stats.diagnostic import het_breuschpagan, het_arch
import statsmodels.api as sm

GRID = "/home/claude/production_grid_final.csv"
FAMILY = {
    "difference": "differencing", "seasonal_difference": "differencing",
    "fractional_difference": "differencing",
    "log+difference": "differencing", "log+seasonal_difference": "differencing",
    "linear_detrend": "detrending", "stl_detrend": "detrending",
    "log": "variance", "boxcox": "variance",
}


# ----------------------- (1) paired tests ----------------------- #
def paired_tests(df):
    base = (df[df["transform"] == "none"]
            [["dgp", "rep", "h", "model", "MASE"]].rename(columns={"MASE": "none_MASE"}))
    m = df.merge(base, on=["dgp", "rep", "h", "model"], how="inner")
    res = []
    for tname, sub in m.groupby("transform"):
        if tname == "none":
            continue
        a, b = sub["MASE"].values, sub["none_MASE"].values
        mask = np.isfinite(a) & np.isfinite(b)
        a, b = a[mask], b[mask]
        try:
            stat, p = wilcoxon(a, b)
        except Exception:
            p = np.nan
        res.append(dict(transform=tname, n=len(a),
                        mean_MASE=a.mean(), none_MASE=b.mean(),
                        mean_diff=(a - b).mean(), p_raw=p))
    out = pd.DataFrame(res)
    out["p_BH"] = multipletests(out["p_raw"].fillna(1), method="fdr_bh")[1]
    out["sig"] = out["p_BH"] < 0.05
    out["direction"] = np.where(out["mean_diff"] < 0, "improves", "worsens")
    return out.sort_values("mean_MASE")


# ----------------- (2) stationarity ratios ---------------------- #
def trend_ratio(x):
    """Fraction of trend tests indicating stationarity (ADF rejects UR -> 1;
    KPSS(ct) fails to reject stationary -> 1)."""
    s = []
    try:
        s.append(1.0 if adfuller(x, autolag="AIC")[1] < 0.05 else 0.0)
    except Exception:
        pass
    try:
        s.append(1.0 if kpss(x, regression="ct", nlags="auto")[1] >= 0.05 else 0.0)
    except Exception:
        pass
    return np.mean(s) if s else np.nan

def variance_ratio(x):
    """Stationary-variance fraction: Breusch-Pagan + ARCH fail to reject
    homoscedasticity -> 1."""
    s = []
    t = np.arange(len(x))
    X = sm.add_constant(t)
    try:
        resid = sm.OLS(x, X).fit().resid
        s.append(1.0 if het_breuschpagan(resid, X)[1] >= 0.05 else 0.0)
    except Exception:
        pass
    try:
        s.append(1.0 if het_arch(x - x.mean())[1] >= 0.05 else 0.0)
    except Exception:
        pass
    return np.mean(s) if s else np.nan

def seasonal_ratio(x, period=SEASON):
    """1 - |ACF at seasonal lag| (clipped) -> high when little seasonal autocorr."""
    try:
        if len(x) > period + 5:
            a = acf(x, nlags=period, fft=True)[period]
            return float(np.clip(1 - abs(a), 0, 1))
    except Exception:
        pass
    return np.nan

def measure_stationarity(reps):
    eng = FixedTransformEngine(seasonal_period=SEASON)
    rows = []
    for di, name in enumerate(DGPS):
        for rep in range(reps):
            rng = np.random.default_rng(1000 * di + rep)
            series, meta = make_dgp(name, rng)
            for h in (4, 12, 24):
                train = series[:-h]
                td = eng.fit_transform(train)
                for tname, (tt, chain) in td.items():
                    if tt is None:
                        continue
                    x = np.asarray(tt, float)
                    rows.append(dict(dgp=name, cls=meta["cls"], rep=rep, h=h,
                                     transform=tname,
                                     r_trend=trend_ratio(x),
                                     r_var=variance_ratio(x),
                                     r_seas=seasonal_ratio(x)))
    return pd.DataFrame(rows)


# ----------------------- (3) mediation -------------------------- #
def mediation(df_grid, df_stat):
    cell = (df_grid.groupby(["dgp", "rep", "h", "transform"])["MASE"]
            .mean().reset_index())
    d = cell.merge(df_stat, on=["dgp", "rep", "h", "transform"], how="inner")
    d["fam"] = d["transform"].map(FAMILY).fillna("none")
    none = d[d["transform"] == "none"][["dgp", "rep", "h", "r_trend", "r_var", "r_seas", "MASE"]]
    out = []
    for fam in ["differencing", "detrending", "variance", "seasonal"]:
        if fam == "seasonal":
            sub = d[d["transform"].isin(["seasonal_difference", "log+seasonal_difference"])].copy()
        else:
            sub = d[d["fam"] == fam].copy()
        pair = pd.concat([sub.assign(T=1),
                          none.assign(T=0, transform="none", fam=fam)], ignore_index=True)
        if pair["T"].nunique() < 2 or len(pair) < 30:
            continue
        # Path A: transform -> each stationarity dim
        a = {}
        for dim in ["r_trend", "r_var", "r_seas"]:
            y = pair[dim].values
            X = sm.add_constant(pair["T"].values.astype(float))
            mask = np.isfinite(y)
            if mask.sum() > 10 and y[mask].std() > 0 and X[mask][:, 1].std() > 0:
                a[dim] = sm.OLS(y[mask], X[mask]).fit().params[1]
        # Path B: stationarity -> MASE controlling for T
        sb = pair.dropna(subset=["r_trend", "r_var", "r_seas", "MASE"])
        bB = {}
        if len(sb) > 30:
            X = sm.add_constant(sb[["r_trend", "r_var", "r_seas", "T"]].values.astype(float))
            fit = sm.OLS(sb["MASE"].values, X).fit()
            bB = dict(zip(["const", "r_trend", "r_var", "r_seas", "T"], fit.params))
        # Path C: transform -> MASE total
        Xc = sm.add_constant(pair["T"].values.astype(float))
        c = sm.OLS(pair["MASE"].values, Xc).fit().params[1]
        out.append(dict(family=fam,
                        A_trend=a.get("r_trend"), A_var=a.get("r_var"), A_seas=a.get("r_seas"),
                        B_trend=bB.get("r_trend"), B_var=bB.get("r_var"), B_seas=bB.get("r_seas"),
                        C_total=c))
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = pd.read_csv(GRID)
    reps = df["rep"].max() + 1
    print(f"Loaded {len(df)} rows over {reps} reps, {df['dgp'].nunique()} DGPs, "
          f"models={sorted(df['model'].unique())}\n")

    print("=== (1) Within-replication paired Wilcoxon vs none (BH-corrected) ===")
    pt = paired_tests(df)
    print(pt.round(4).to_string(index=False))
    pt.to_csv("/home/claude/paired_tests.csv", index=False)

    print("\n=== (2) measuring stationarity ratios (separate cheap pass) ===")
    st = measure_stationarity(min(reps,15))
    st.to_csv("/home/claude/stationarity_ratios.csv", index=False)
    print(f"  measured {len(st)} (dgp,rep,h,transform) cells")

    print("\n=== (3) Per-family mediation (Path A: T->stationarity; B: stat->MASE|T; C: total) ===")
    med = mediation(df, st)
    print(med.round(3).to_string(index=False))
    med.to_csv("/home/claude/mediation_by_family.csv", index=False)
    print("\nSaved paired_tests.csv, stationarity_ratios.csv, mediation_by_family.csv")
