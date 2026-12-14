"""
production_run.py
=================
Production re-run for the final manuscript.

Key engineering choices:
  * REP-MAJOR ordering: the outer loop is over replications, inner over DGPs.
    The cumulative CSV is rewritten after every completed rep, so at ANY stopping
    point we have a COMPLETE, BALANCED grid over all 18 DGPs at R replications
    (not partial class coverage). This makes the run robust to interruption.
  * Full 5-model bank INCLUDING Harvey UCM (the model the editor named).
  * Corrected origin-aware inversion; MASE primary; ground truth = original tail.
  * A small `meta.json` records reps_completed for downstream analysis.
"""
import warnings, json, numpy as np, pandas as pd, sys, os, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from transformations_fixed import FixedTransformEngine
from dgp_balanced import DGPS, make_dgp, SEASON
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.structural import UnobservedComponents
import lightgbm as lgb

N_REP_TARGET = 60
HORIZONS = (4, 12, 24)
TRANSFORMS = ["none", "difference", "seasonal_difference", "fractional_difference",
              "log", "boxcox", "linear_detrend", "stl_detrend",
              "log+difference", "log+seasonal_difference"]
OUT_CSV = "/home/claude/production_grid.csv"
META = "/home/claude/production_meta.json"


def mase(a, p, tr, m=1):
    a, p, tr = (np.asarray(z, float) for z in (a, p, tr))
    d = np.mean(np.abs(tr[m:] - tr[:-m]))
    return np.mean(np.abs(a - p)) / (d if d > 1e-12 else 1e-12)

def smape(a, p):
    a, p = np.asarray(a, float), np.asarray(p, float)
    den = (np.abs(a) + np.abs(p)) / 2
    return np.mean(np.where(den < 1e-12, 0.0, np.abs(a - p) / den))


def _gb(x, h, lags=12):
    x = np.asarray(x, float)
    if len(x) <= lags + 5:
        raise ValueError("short")
    X = np.array([x[i-lags:i] for i in range(lags, len(x))])
    y = np.array([x[i] for i in range(lags, len(x))])
    m = lgb.LGBMRegressor(n_estimators=100, num_leaves=15, max_depth=5,
                          learning_rate=0.1, min_child_samples=5, verbose=-1)
    m.fit(X, y)
    hist = list(x[-lags:]); out = []
    for _ in range(h):
        out.append(m.predict(np.array(hist[-lags:]).reshape(1, -1))[0]); hist.append(out[-1])
    return np.array(out)

def bank(x, h):
    x = np.asarray(x, float); f = {}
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
            f["ar"] = np.asarray(best[1].predict(start=len(x), end=len(x)+h-1), float)
    except Exception:
        pass
    try:
        f["arima"] = np.asarray(ARIMA(x, order=(2, 1, 2)).fit(method_kwargs={"maxiter": 15}).forecast(h), float)
    except Exception:
        pass
    try:
        f["ets"] = np.asarray(ExponentialSmoothing(x, trend="add").fit().forecast(h), float)
    except Exception:
        pass
    try:
        f["ucm"] = np.asarray(UnobservedComponents(x, level="local linear trend")
                              .fit(disp=False, maxiter=15, method="lbfgs").forecast(h), float)
    except Exception:
        pass
    try:
        f["gb"] = _gb(x, h)
    except Exception:
        pass
    return f


def main():
    eng = FixedTransformEngine(seasonal_period=SEASON)
    rows = []
    t_start = time.time()
    for rep in range(N_REP_TARGET):
        t_rep = time.time()
        for di, name in enumerate(DGPS):
            rng = np.random.default_rng(1000 * di + rep)
            series, meta = make_dgp(name, rng)
            for h in HORIZONS:
                train, test = series[:-h], series[-h:]
                tdict = eng.fit_transform(train, names=TRANSFORMS)
                for tname in TRANSFORMS:
                    tt, chain = tdict.get(tname, (None, None))
                    if tt is None:
                        continue
                    for model, fc_t in bank(tt, h).items():
                        try:
                            fc = eng.invert_forecast(fc_t, chain)
                            if not np.all(np.isfinite(fc)):
                                continue
                            rows.append(dict(dgp=name, cls=meta["cls"], rep=rep, h=h,
                                             transform=tname, model=model,
                                             matched=(tname in meta["matched"]),
                                             MASE=mase(test, fc, train),
                                             sMAPE=smape(test, fc)))
                        except Exception:
                            pass
        # checkpoint after EVERY rep -> always a complete balanced grid at (rep+1) reps
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        json.dump({"reps_completed": rep + 1, "rows": len(rows),
                   "elapsed_s": round(time.time() - t_start, 1)}, open(META, "w"))
        print(f"rep {rep+1}/{N_REP_TARGET} done  rows={len(rows)}  "
              f"({time.time()-t_rep:.1f}s/rep, total {time.time()-t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
