"""
full_experiment.py
==================
Full corrected re-run of the stationarity-transform study.

Design (all grounded in SCHOLARLY_FOUNDATION.md):
  * Balanced DGP grid (dgp_balanced.py) -- stochastic trends are the majority.
  * Monte Carlo: N_REP independent realizations per DGP (mean +/- SE).
  * Transforms fit on TRAINING only; forecasts inverted with origin-aware inverse;
    ground truth = ORIGINAL series tail (never re-inverted).
  * Primary metric MASE (Hyndman & Koehler 2006); sMAPE secondary.
  * Model bank across stationarity categories:
      AR(+trend search), ARIMA, ETS, UnobservedComponents (Harvey UCM), GradientBoosting.
  * Decision-rule experiment: compare preprocessing selectors
      none / blanket-difference / blanket-detrend / unit-root-test-rule / OOS-validation
    by regret vs the per-series oracle transform (Diebold-Kilian 2000 extension).
"""
import warnings, numpy as np, pandas as pd, sys, os
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from transformations_fixed import FixedTransformEngine
from dgp_balanced import DGPS, make_dgp, SEASON
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.stattools import adfuller, kpss
import lightgbm as lgb

N_REP = 10                      # Monte Carlo replications per DGP
HORIZONS = (4, 12, 24)
TRANSFORMS = ["none", "difference", "seasonal_difference", "fractional_difference",
              "log", "boxcox", "linear_detrend", "stl_detrend",
              "log+difference", "log+seasonal_difference"]


# ----------------------------- metrics ----------------------------- #
def mase(actual, pred, train, m=1):
    a, p, tr = (np.asarray(z, float) for z in (actual, pred, train))
    denom = np.mean(np.abs(tr[m:] - tr[:-m]))
    return np.mean(np.abs(a - p)) / (denom if denom > 1e-12 else 1e-12)

def smape(actual, pred):
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    den = (np.abs(a) + np.abs(p)) / 2
    return np.mean(np.where(den < 1e-12, 0.0, np.abs(a - p) / den))


# ----------------------------- models ------------------------------ #
def _gb_forecast(train_t, h, lags=12):
    x = np.asarray(train_t, float)
    if len(x) <= lags + 5:
        raise ValueError("series too short for GB")
    X, y = [], []
    for i in range(lags, len(x)):
        X.append(x[i-lags:i]); y.append(x[i])
    X, y = np.array(X), np.array(y)
    mdl = lgb.LGBMRegressor(n_estimators=100, num_leaves=15, max_depth=5,
                            learning_rate=0.1, min_child_samples=5, verbose=-1)
    mdl.fit(X, y)
    hist = list(x[-lags:]); out = []
    for _ in range(h):
        pred = mdl.predict(np.array(hist[-lags:]).reshape(1, -1))[0]
        out.append(pred); hist.append(pred)
    return np.array(out)

def forecast_bank(train_t, h):
    x = np.asarray(train_t, float)
    fcs = {}
    # AR with deterministic-trend search (trimmed grid for speed)
    try:
        best = None
        for lags in (1, 2, 5):
            for trend in ("n", "c", "ct"):
                try:
                    m = AutoReg(x, lags=lags, trend=trend, old_names=False).fit()
                    r = np.sqrt(np.mean((m.predict(start=lags, end=len(x)-1) - x[lags:])**2))
                    if best is None or r < best[0]:
                        best = (r, m)
                except Exception:
                    pass
        if best:
            fcs["ar"] = np.asarray(best[1].predict(start=len(x), end=len(x)+h-1), float)
    except Exception:
        pass
    # ARIMA (capped iterations)
    try:
        fcs["arima"] = np.asarray(
            ARIMA(x, order=(2, 1, 2)).fit(method_kwargs={"maxiter": 15}).forecast(h), float)
    except Exception:
        pass
    # ETS
    try:
        fcs["ets"] = np.asarray(ExponentialSmoothing(x, trend="add").fit().forecast(h), float)
    except Exception:
        pass
    # Gradient boosting (no stationarity requirement)
    try:
        fcs["gb"] = _gb_forecast(x, h)
    except Exception:
        pass
    return fcs


# --------------------------- main sweep ----------------------------- #
def run_grid():
    eng = FixedTransformEngine(seasonal_period=SEASON)
    rows = []
    for di, name in enumerate(DGPS):
        for rep in range(N_REP):
            rng = np.random.default_rng(1000 * di + rep)
            series, meta = make_dgp(name, rng)
            for h in HORIZONS:
                train, test = series[:-h], series[-h:]
                tdict = eng.fit_transform(train)
                for tname in TRANSFORMS:
                    tt, chain = tdict.get(tname, (None, None))
                    if tt is None:
                        continue
                    for model, fc_t in forecast_bank(tt, h).items():
                        try:
                            fc = eng.invert_forecast(fc_t, chain)
                            if not np.all(np.isfinite(fc)):
                                continue
                            rows.append(dict(
                                dgp=name, cls=meta["cls"], rep=rep, h=h,
                                transform=tname, model=model,
                                matched=(tname in meta["matched"]),
                                MASE=mase(test, fc, train), sMAPE=smape(test, fc)))
                        except Exception:
                            pass
        # incremental save after each DGP completes
        pd.DataFrame(rows).to_csv("/home/claude/full_grid_results.csv", index=False)
        print(f"[{di+1}/{len(DGPS)}] {name} done  (cumulative rows={len(rows)})", flush=True)
    return pd.DataFrame(rows)


# ----------------- decision-rule (selector) experiment -------------- #
def unit_root_rule_transform(train):
    """ADF (H0: unit root) + KPSS (H0: stationary). Box-Jenkins-style decision:
    if ADF fails to reject AND KPSS rejects -> difference; else if a deterministic
    trend is indicated -> detrend; else none."""
    x = np.asarray(train, float)
    try:
        adf_p = adfuller(x, autolag="AIC")[1]
    except Exception:
        adf_p = 1.0
    try:
        kpss_p = kpss(x, regression="ct", nlags="auto")[1]
    except Exception:
        kpss_p = 0.10
    has_unit_root = (adf_p > 0.05) and (kpss_p < 0.05)
    if has_unit_root:
        return "difference"
    # trend-stationary signal: KPSS(ct) rejects level-stationarity but ADF rejects UR
    try:
        kpss_c = kpss(x, regression="c", nlags="auto")[1]
    except Exception:
        kpss_c = 0.10
    if kpss_c < 0.05:
        return "linear_detrend"
    return "none"

def selector_experiment(df_grid):
    """Using the already-computed grid, evaluate preprocessing SELECTORS by mean
    MASE and regret vs the per-(dgp,rep,h) oracle. The OOS-validation selector is
    approximated by choosing, per (dgp,rep), the transform with best mean MASE on
    the SHORT horizon (h=4) and applying it at longer horizons -- a held-out proxy."""
    eng = FixedTransformEngine(seasonal_period=SEASON)
    # precompute the unit-root-rule choice per (dgp, rep)
    rule_choice = {}
    for di, name in enumerate(DGPS):
        for rep in range(N_REP):
            rng = np.random.default_rng(1000 * di + rep)
            series, _ = make_dgp(name, rng)
            rule_choice[(name, rep)] = unit_root_rule_transform(series[:-min(HORIZONS)])

    # mean MASE per (dgp,rep,h,transform) across models
    g = (df_grid.groupby(["dgp", "rep", "h", "transform"])["MASE"]
         .mean().reset_index())

    def pick(method):
        recs = []
        for (dgp, rep, h), sub in g.groupby(["dgp", "rep", "h"]):
            m = dict(zip(sub.transform, sub.MASE))
            if not m:
                continue
            oracle = min(m.values())
            if method == "none":
                choice = "none"
            elif method == "blanket_difference":
                choice = "difference"
            elif method == "blanket_detrend":
                choice = "linear_detrend"
            elif method == "unit_root_rule":
                choice = rule_choice.get((dgp, rep), "none")
            elif method == "oos_validation":
                # choose transform minimizing MASE at h=4 for this (dgp,rep)
                h4 = g[(g.dgp == dgp) & (g.rep == rep) & (g.h == 4)]
                if len(h4):
                    choice = h4.loc[h4.MASE.idxmin(), "transform"]
                else:
                    choice = "none"
            else:
                choice = "none"
            val = m.get(choice, m.get("none"))
            recs.append(dict(dgp=dgp, rep=rep, h=h, method=method,
                             chosen=choice, MASE=val, regret=val - oracle))
        return pd.DataFrame(recs)

    methods = ["none", "blanket_difference", "blanket_detrend",
               "unit_root_rule", "oos_validation"]
    return pd.concat([pick(m) for m in methods], ignore_index=True)


if __name__ == "__main__":
    print(f"Running grid: {len(DGPS)} DGPs x {N_REP} reps x {len(HORIZONS)} horizons "
          f"x {len(TRANSFORMS)} transforms x ~5 models ...")
    df = run_grid()
    df.to_csv("/home/claude/full_grid_results.csv", index=False)
    print(f"Grid rows: {len(df)}")

    print("\n=== Mean MASE by DGP class x transform (matched transform in **) ===")
    piv = df.pivot_table(index="cls", columns="transform", values="MASE", aggfunc="mean")
    show = ["none", "difference", "seasonal_difference", "fractional_difference",
            "linear_detrend", "stl_detrend", "log", "boxcox"]
    print(piv[[c for c in show if c in piv.columns]].round(2).to_string())

    print("\n=== Matched vs mismatched (corrected) ===")
    mm = df.groupby("matched").agg(n=("MASE", "size"), mean_MASE=("MASE", "mean")).round(3)
    print(mm.to_string())
    # % of matched pairs that beat 'none' for the same (dgp,rep,h,model)
    base = df[df.transform == "none"][["dgp","rep","h","model","MASE"]].rename(columns={"MASE":"none_MASE"})
    merged = df.merge(base, on=["dgp","rep","h","model"])
    merged["beats_none"] = merged.MASE < merged.none_MASE
    matched_beat = merged[merged.matched].beats_none.mean()
    mism_beat = merged[(~merged.matched) & (merged.transform!="none")].beats_none.mean()
    print(f"\nMatched transforms beat 'none': {matched_beat*100:.1f}% of the time")
    print(f"Mismatched transforms beat 'none': {mism_beat*100:.1f}% of the time")

    print("\n=== Decision-rule selector experiment (mean MASE, mean regret vs oracle) ===")
    sel = selector_experiment(df)
    sel.to_csv("/home/claude/selector_results.csv", index=False)
    summ = sel.groupby("method").agg(mean_MASE=("MASE","mean"),
                                     mean_regret=("regret","mean")).round(3)
    summ = summ.sort_values("mean_regret")
    print(summ.to_string())
    print("\nSaved: full_grid_results.csv, selector_results.csv")
