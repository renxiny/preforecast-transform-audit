"""Independent reproduction runner for the stationarityResearch tier-2 check.

The author's production_run.py has NO CLI and hard-codes /home/claude paths.
This wrapper keeps the author's DGP generator, transform engine, metrics and
model CALL SIGNATURES (instrumented copy of bank() only to log selected AR
hyperparameters), and adds: CLI, configurable seeds/reps, per-rep checkpoint,
explicit failure cells, and full diagnostic columns.

Usage:
  python fuxian/scripts/repro_runner.py --help
  python fuxian/scripts/repro_runner.py --dgps baseline --transforms none,difference \
      --horizons 4 --reps 2 --seed-mode new --out fuxian/output/smoke/
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "src"))

import numpy as np
import pandas as pd
import lightgbm as lgb
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.structural import UnobservedComponents

from dgp_balanced import DGPS, SEASON, make_dgp
from transformations_fixed import FixedTransformEngine
from production_run import HORIZONS, TRANSFORMS, mase, smape  # author's metrics

COLS = [
    "dgp", "cls", "transform", "model", "horizon", "rep", "seed",
    "MASE", "sMAPE", "fit_success", "inverse_success",
    "n_train", "T", "ar_lag", "ar_trend", "arima_order",
    "d_hat", "boxcox_lambda", "log_offset", "yeojohnson_lambda",
    "asinh_center", "asinh_scale", "wall_time_s", "pkg_versions_hash", "status",
]


def pkg_hash():
    import scipy
    import statsmodels
    payload = json.dumps({
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "lightgbm": lgb.__version__,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def instrumented_bank(x, h):
    """Verbatim model calls from production_run.py:60-94, with AR selection logged."""
    x = np.asarray(x, float)
    f, diag = {}, {}
    try:
        best = None
        for lags in (1, 2, 5):
            for trend in ("n", "c", "ct"):
                try:
                    m = AutoReg(x, lags=lags, trend=trend, old_names=False).fit()
                    r = np.sqrt(np.mean(
                        (m.predict(start=lags, end=len(x) - 1) - x[lags:]) ** 2))
                    if best is None or r < best[0]:
                        best = (r, m, lags, trend)
                except Exception:
                    pass
        if best:
            f["ar"] = np.asarray(
                best[1].predict(start=len(x), end=len(x) + h - 1), float)
            diag["ar_lag"], diag["ar_trend"] = best[2], best[3]
    except Exception:
        pass
    try:
        f["arima"] = np.asarray(
            ARIMA(x, order=(2, 1, 2)).fit(method_kwargs={"maxiter": 15}).forecast(h),
            float)
        diag["arima_order"] = "(2,1,2)"
    except Exception:
        pass
    try:
        f["ets"] = np.asarray(
            ExponentialSmoothing(x, trend="add").fit().forecast(h), float)
    except Exception:
        pass
    try:
        f["ucm"] = np.asarray(
            UnobservedComponents(x, level="local linear trend")
            .fit(disp=False, maxiter=15, method="lbfgs").forecast(h), float)
    except Exception:
        pass
    try:
        if len(x) <= 12 + 5:
            raise ValueError("short")
        X = np.array([x[i - 12:i] for i in range(12, len(x))])
        y = np.array([x[i] for i in range(12, len(x))])
        m = lgb.LGBMRegressor(
            n_estimators=100, num_leaves=15, max_depth=5,
            learning_rate=0.1, min_child_samples=5, verbose=-1)
        m.fit(X, y)
        hist = list(x[-12:]); out = []
        for _ in range(h):
            out.append(m.predict(np.array(hist[-12:]).reshape(1, -1))[0])
            hist.append(out[-1])
        f["gb"] = np.array(out)
    except Exception:
        pass
    return f, diag


def state_diag(chain):
    d = {
        "d_hat": np.nan,
        "boxcox_lambda": np.nan,
        "log_offset": np.nan,
        "yeojohnson_lambda": np.nan,
        "asinh_center": np.nan,
        "asinh_scale": np.nan,
    }
    for st in chain:
        if st.kind == "fractional_difference":
            d["d_hat"] = st.d
        elif st.kind in ("boxcox", "boxcox_bounded"):
            d["boxcox_lambda"] = st.lmbda
        elif st.kind == "log":
            d["log_offset"] = st.shift
        elif st.kind == "yeojohnson":
            d["yeojohnson_lambda"] = st.lmbda
        elif st.kind == "asinh":
            d["asinh_center"] = st.center
            d["asinh_scale"] = st.scale
    return d


def fmt_duration(sec):
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def run_rep(rep, args, eng, vhash, out, progress=None):
    path = os.path.join(out, f"replication_log_rep{rep:03d}.csv")
    if os.path.exists(path):
        return path, len(pd.read_csv(path)), True
    rows = []
    for di, name in enumerate(args.dgps):
        seed = (1000 * di + rep) if args.seed_mode == "author" else (
            100000 + 1000 * di + rep)
        rng = np.random.default_rng(seed)
        series, meta = make_dgp(name, rng)
        for h in args.horizons:
            train, test = series[:-h], series[-h:]
            tdict = eng.fit_transform(train, names=args.transforms)
            for tname in args.transforms:
                tt, chain = tdict[tname]
                base = dict(dgp=name, cls=meta["cls"], transform=tname,
                            horizon=h, rep=rep, seed=seed,
                            n_train=len(train), T=len(series),
                            pkg_versions_hash=vhash,
                            MASE=np.nan, sMAPE=np.nan,
                            fit_success=0, inverse_success=0,
                            ar_lag=np.nan, ar_trend="", arima_order="",
                            d_hat=np.nan, boxcox_lambda=np.nan,
                            log_offset=np.nan, yeojohnson_lambda=np.nan,
                            asinh_center=np.nan, asinh_scale=np.nan,
                            wall_time_s=np.nan)
                if tt is None:
                    rows.append({**base, "model": "NA", "status": "transform_fit_failed"})
                    continue
                t0 = time.time()
                fcs, mdiag = instrumented_bank(tt, h)
                sdiag = state_diag(chain)
                elapsed = time.time() - t0
                for model in args.models:
                    row = {**base, **mdiag, **sdiag,
                           "model": model, "wall_time_s": elapsed / max(1, len(fcs))}
                    if model not in fcs:
                        rows.append({**row, "status": "model_fit_failed"})
                        continue
                    row["fit_success"] = 1
                    try:
                        fc = eng.invert_forecast(fcs[model], chain)
                        if not np.all(np.isfinite(fc)):
                            rows.append({**row, "status": "nonfinite_forecast"})
                            continue
                        row["inverse_success"] = 1
                        row["MASE"] = mase(test, fc, train)
                        row["sMAPE"] = smape(test, fc)
                        row["status"] = "ok"
                    except Exception as exc:
                        row["status"] = f"inverse_failed:{type(exc).__name__}"
                    rows.append(row)
        if progress:
            progress(f"    第 {rep + 1} 轮 · DGP {di + 1}/{len(args.dgps)} "
                     f"{name} 完成，累计 {len(rows)} 格")
    df = pd.DataFrame(rows, columns=COLS)
    df.to_csv(path, index=False)
    return path, len(df), False


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dgps", default=",".join(DGPS), help="comma-separated DGP names")
    p.add_argument("--transforms", default=",".join(TRANSFORMS))
    p.add_argument("--models", default="ar,arima,ets,ucm,gb")
    p.add_argument("--horizons", default="4,12,24")
    p.add_argument("--reps", type=int, default=13, help="R' (0-based rep ids 0..R'-1)")
    p.add_argument("--seed-mode", choices=["author", "new"], default="new",
                   help="author: 1000*di+rep; new: 100000+1000*di+rep")
    p.add_argument("--out", required=True, help="output directory (per-rep CSV checkpoints)")
    p.add_argument("--verbose-dgp", action="store_true",
                   help="also print a line after each DGP inside a replication")
    args = p.parse_args()
    args.dgps = [x.strip() for x in args.dgps.split(",") if x.strip()]
    args.transforms = [x.strip() for x in args.transforms.split(",") if x.strip()]
    args.models = [x.strip() for x in args.models.split(",") if x.strip()]
    args.horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    unknown = set(args.dgps) - set(DGPS)
    if unknown:
        p.error(f"unknown DGPs: {sorted(unknown)}")
    os.makedirs(args.out, exist_ok=True)
    progress_path = os.path.join(args.out, "progress.log")

    def progress(msg):
        line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(progress_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    expected = (args.reps * len(args.dgps) * len(args.transforms)
                * len(args.horizons) * len(args.models))
    vhash = pkg_hash()
    eng = FixedTransformEngine(seasonal_period=SEASON)
    t0 = time.time()
    total = 0
    progress("=" * 68)
    progress(f"开始重跑 | seed 模式={args.seed_mode} | R'={args.reps} | "
             f"DGP={len(args.dgps)} 变换={len(args.transforms)} "
             f"步长={len(args.horizons)} 模型={len(args.models)}")
    progress(f"预计总格子={expected} | 输出目录={args.out} | 进度文件={progress_path}")
    progress("=" * 68)
    dgp_progress = progress if args.verbose_dgp else None
    for rep in range(args.reps):
        path, n, skipped = run_rep(rep, args, eng, vhash, args.out, dgp_progress)
        total += n
        elapsed = time.time() - t0
        eta = elapsed / (rep + 1) * (args.reps - rep - 1)
        if skipped:
            progress(f"[SKIP] 第 {rep + 1}/{args.reps} 轮已存在，跳过（断点续跑） | "
                     f"本轮 {n} 格 | 累计 {total}/{expected} | 已用 {fmt_duration(elapsed)}")
        else:
            progress(f"[OK] 第 {rep + 1}/{args.reps} 轮完成 | 本轮 {n} 格 | "
                     f"累计 {total}/{expected} | 已用 {fmt_duration(elapsed)} | "
                     f"预计剩余 {fmt_duration(eta)} | {path}")
    meta = {
        "argv": sys.argv[1:],
        "seed_mode": args.seed_mode,
        "reps": args.reps,
        "dgps": args.dgps,
        "transforms": args.transforms,
        "models": args.models,
        "horizons": args.horizons,
        "pkg_versions_hash": vhash,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "elapsed_s": round(time.time() - t0, 1),
        "rows": total,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    progress(f"[DONE] 全部 {args.reps} 轮完成 | 总格子 {total} | "
             f"总用时 {fmt_duration(time.time() - t0)} | meta.json 已写入")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
