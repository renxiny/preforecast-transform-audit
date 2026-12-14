"""Step-8 check 4: wrong-anchor sensitivity for first differencing.

Correct inverse (author code): y_{T+k} = y_T + cumsum(forecast increments).
Wrong anchor:                  y_{T+k} = y_{T-1} + cumsum(...).
Only the anchor changes; DGPs, transforms, models and metrics are identical.
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "src"))

import numpy as np
import pandas as pd

from dgp_balanced import make_dgp, SEASON
from transformations_fixed import FixedTransformEngine
from production_run import mase
from repro_runner import instrumented_bank

DGPS_SUBSET = ["linear_trend", "random_walk", "near_unit_root_90"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--seed-mode", choices=["author", "new"], default="new")
    p.add_argument("--out", default="fuxian/output/derived/anchor_sensitivity.csv")
    args = p.parse_args()
    eng = FixedTransformEngine(seasonal_period=SEASON)
    rows = []
    for di, name in enumerate(DGPS_SUBSET):
        global_di = ["baseline", "stationary_ar2", "linear_trend",
                     "quadratic_trend", "trend_seasonal", "random_walk",
                     "random_walk_drift", "near_unit_root_90"].index(name)
        for rep in range(args.reps):
            seed = ((1000 * global_di + rep) if args.seed_mode == "author"
                    else (100000 + 1000 * global_di + rep))
            series, meta = make_dgp(name, np.random.default_rng(seed))
            for h in (4, 12, 24):
                train, test = series[:-h], series[-h:]
                tt, chain = eng._fit_one(train, "difference")
                fcs, _ = instrumented_bank(tt, h)
                for model, fc_t in fcs.items():
                    inc = np.asarray(fc_t, float)
                    correct = eng.invert_forecast(inc, chain)
                    wrong = train[-2] + np.cumsum(inc)
                    rows.append(dict(dgp=name, rep=rep, seed=seed, h=h, model=model,
                                     MASE_correct=mase(test, correct, train),
                                     MASE_wrong_anchor=mase(test, wrong, train)))
    df = pd.DataFrame(rows)
    df["delta"] = df.MASE_wrong_anchor - df.MASE_correct
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby("dgp")[["MASE_correct", "MASE_wrong_anchor", "delta"]]
          .mean().round(4).to_string())
    print("\nwrong anchor worsens (delta>0) in",
          int((df.delta > 0).sum()), "of", len(df), "cells")


if __name__ == "__main__":
    main()
