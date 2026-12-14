from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings("ignore")

PREPROC = Path(r"D:\xuexi\yanjiusheng\预印本复现")
FUJIAN = PREPROC / "fuxian"
PAPER = Path(r"D:\xuexi\yanjiusheng\非平稳\boundary_paper")
sys.path.insert(0, str(PREPROC / "src"))
sys.path.insert(0, str(FUJIAN / "deep"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from statsmodels.tsa.arima.model import ARIMA

from dgp_balanced import DGPS, SEASON, make_dgp
from production_run import mase, smape
from transformations_fixed import FixedTransformEngine
from deep_runner import (
    build_windows,
    chronological_split,
    configure_determinism,
    early_stop_scaler_end,
    stable_seed,
)

ALL_TRANSFORMS = [
    "none", "difference", "seasonal_difference", "fractional_difference",
    "log", "boxcox", "linear_detrend", "stl_detrend",
    "log+difference", "log+seasonal_difference",
]
FULL_DGPS = ["linear_trend", "random_walk", "arfima_d40", "multiplicative_variance"]


def parse_list(value: str, cast=str) -> list:
    out = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and cast is int:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(cast(part))
    return out


def build_series(dgp: str, rep: int):
    dgp_index = DGPS.index(dgp)
    dgp_seed = 100000 + 1000 * dgp_index + rep
    series, meta = make_dgp(dgp, np.random.default_rng(dgp_seed))
    return series, meta, dgp_index, dgp_seed


def auto_arima_forecast(x: np.ndarray, horizon: int) -> tuple[np.ndarray, tuple[int, int, int], float]:
    x = np.asarray(x, dtype=float)
    best = None
    for d in (0, 1):
        for p in (0, 1, 2):
            for q in (0, 1, 2):
                if p == 0 and q == 0 and d == 0:
                    continue
                try:
                    fit = ARIMA(
                        x,
                        order=(p, d, q),
                        trend="c" if d == 0 else "n",
                    ).fit(method_kwargs={"maxiter": 15})
                    bic = float(fit.bic)
                    if best is None or bic < best[0]:
                        best = (bic, fit, (p, d, q))
                except Exception:
                    continue
    if best is None:
        fit = ARIMA(x, order=(2, 1, 2)).fit(method_kwargs={"maxiter": 15})
        return np.asarray(fit.forecast(horizon), dtype=float), (2, 1, 2), float(fit.bic)
    return np.asarray(best[1].forecast(horizon), dtype=float), best[2], float(best[0])


class RevIN_GRU(nn.Module):
    def __init__(self, horizon: int):
        super().__init__()
        self.gru = nn.GRU(
            input_size=1,
            hidden_size=64,
            num_layers=2,
            dropout=0.1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        xn = (x - mean) / std
        out, _ = self.gru(xn.unsqueeze(-1))
        return self.head(out[:, -1, :])


def window_stats(x: torch.Tensor, y: torch.Tensor):
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
    y_norm = (y - mean) / std
    return y_norm, mean, std


def train_epoch_revin(model, x, y, optimizer, batch_size, seed, epoch, device):
    model.train()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + 1009 * epoch)
    order = torch.randperm(len(x), generator=generator).to(device)
    total = 0.0
    for start in range(0, len(x), batch_size):
        idx = order[start:start + batch_size]
        xb = x.index_select(0, idx)
        yb = y.index_select(0, idx)
        yn, _, _ = window_stats(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        pred = model(xb)
        loss = nn.functional.mse_loss(pred, yn)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach().cpu()) * len(idx)
    return total / len(x)


def eval_loss_revin(model, x, y, batch_size):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = x[start:start + batch_size]
            yb = y[start:start + batch_size]
            yn, _, _ = window_stats(xb, yb)
            loss = nn.functional.mse_loss(model(xb), yn)
            total += float(loss.cpu()) * len(xb)
    return total / len(x)


def fit_revin_gru(z: np.ndarray, lookback: int, horizon: int, init_seed: int, device, max_epochs=100,
                  min_epochs=5, patience=10, min_delta=1e-6, batch_size=32, val_frac=0.2):
    x_np, y_np = build_windows(z, lookback, horizon)
    fit_idx, val_idx, v0 = chronological_split(len(x_np), horizon, val_frac)
    scaler_end = early_stop_scaler_end(fit_idx, lookback, horizon)
    fit_mu = float(np.mean(z[:scaler_end]))
    fit_sd = float(np.std(z[:scaler_end], ddof=0))
    if not np.isfinite(fit_sd) or fit_sd <= 1e-12:
        raise ValueError(f"invalid_early_stop_scaler_sd:{fit_sd}")
    x_es = (x_np[fit_idx] - fit_mu) / fit_sd
    y_es = (y_np[fit_idx] - fit_mu) / fit_sd
    x_val = (x_np[val_idx] - fit_mu) / fit_sd
    y_val = (y_np[val_idx] - fit_mu) / fit_sd
    x_fit = torch.as_tensor(x_es, dtype=torch.float32, device=device)
    y_fit = torch.as_tensor(y_es, dtype=torch.float32, device=device)
    x_val_t = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device)
    x_all = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    y_all = torch.as_tensor(y_np, dtype=torch.float32, device=device)

    torch.manual_seed(init_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(init_seed)
    model = RevIN_GRU(horizon).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_val = float("inf")
    best_epoch = None
    stopped_epoch = max_epochs
    for epoch in range(1, max_epochs + 1):
        train_epoch_revin(model, x_fit, y_fit, optimizer, batch_size, init_seed, epoch, device)
        val_loss = eval_loss_revin(model, x_val_t, y_val_t, batch_size)
        if epoch >= min_epochs and val_loss < best_val - min_delta:
            best_val = val_loss
            best_epoch = epoch
        if epoch >= min_epochs and best_epoch is not None and epoch - best_epoch >= patience:
            stopped_epoch = epoch
            break
    if best_epoch is None:
        raise RuntimeError("early_stopping_never_improved")

    torch.manual_seed(init_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(init_seed)
    final_model = RevIN_GRU(horizon).to(device)
    final_optimizer = torch.optim.Adam(final_model.parameters(), lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, best_epoch + 1):
        train_epoch_revin(final_model, x_all, y_all, final_optimizer, batch_size, init_seed + 7919, epoch, device)

    last = torch.as_tensor(np.asarray(z[-lookback:], dtype=np.float32)[None, :], dtype=torch.float32, device=device)
    final_model.eval()
    with torch.no_grad():
        yn = final_model(last)
        mean = last.mean(dim=1, keepdim=True)
        std = last.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        fc_std = (yn * std + mean).cpu().numpy()[0].astype(float)
    return fc_std, {
        "n_windows": int(len(x_np)),
        "n_fit_windows": int(len(fit_idx)),
        "n_val_windows": int(len(val_idx)),
        "early_stop_scaler_n": int(scaler_end),
        "best_epoch": int(best_epoch),
        "early_stop_epoch": int(stopped_epoch),
        "val_loss": float(best_val),
        "n_parameters": int(sum(p.numel() for p in final_model.parameters())),
        "global_mu": fit_mu,
        "global_sd": fit_sd,
    }


def run_auto_arima(args, engine, out_rows):
    for dgp in args.dgps:
        for rep in args.reps:
            series, meta, dgp_index, dgp_seed = build_series(dgp, rep)
            for horizon in args.horizons:
                train, test = series[:-horizon], series[-horizon:]
                transformed = engine.fit_transform(train, names=args.transforms)
                for tname in args.transforms:
                    tt, chain = transformed[tname]
                    row = {
                        "arm": "auto_arima", "dgp": dgp, "transform": tname, "horizon": horizon,
                        "rep": rep, "dgp_index": dgp_index, "dgp_seed": dgp_seed,
                        "status": "not_run", "failure_reason": "", "order": "",
                        "bic": np.nan, "MASE": np.nan, "sMAPE": np.nan,
                    }
                    if tt is None or not np.all(np.isfinite(tt)):
                        row["status"] = "transform_failed"
                        row["failure_reason"] = "nonfinite_or_missing_transformed_train"
                        out_rows.append(row); continue
                    t0 = time.time()
                    try:
                        fc_t, order, bic = auto_arima_forecast(tt, horizon)
                        fc = engine.invert_forecast(fc_t, chain)
                        if not np.all(np.isfinite(fc)):
                            raise ValueError("nonfinite_after_inverse")
                        row.update({"status": "ok", "order": str(order), "bic": bic,
                                    "MASE": float(mase(test, fc, train)),
                                    "sMAPE": float(smape(test, fc))})
                    except Exception as exc:
                        row["status"] = "model_failed"; row["failure_reason"] = f"{type(exc).__name__}:{exc}"
                    row["wall_time_s"] = time.time() - t0
                    out_rows.append(row)
        pd.DataFrame(out_rows).to_csv(args.out / "bridge_cells_partial.csv", index=False)


def run_revin(args, engine, out_rows, device):
    for dgp in args.dgps:
        for rep in args.reps:
            series, meta, dgp_index, dgp_seed = build_series(dgp, rep)
            for horizon in args.horizons:
                train, test = series[:-horizon], series[-horizon:]
                transformed = engine.fit_transform(train, names=args.transforms)
                for tname in args.transforms:
                    tt, chain = transformed[tname]
                    row = {
                        "arm": "gru_revin", "dgp": dgp, "transform": tname, "horizon": horizon,
                        "rep": rep, "dgp_index": dgp_index, "dgp_seed": dgp_seed,
                        "init_seed": np.nan, "MASE": np.nan, "sMAPE": np.nan,
                        "status": "not_run", "failure_reason": "", "device": str(device),
                    }
                    if tt is None or not np.all(np.isfinite(tt)):
                        row["status"] = "transform_failed"; row["failure_reason"] = "nonfinite_or_missing_transformed_train"
                        out_rows.append(row); continue
                    z = np.asarray(tt, dtype=float)
                    mu = float(np.mean(z)); sd = float(np.std(z, ddof=0))
                    if not np.isfinite(sd) or sd <= 1e-12:
                        row["status"] = "standardization_failed"; row["failure_reason"] = f"invalid_sd:{sd}"
                        out_rows.append(row); continue
                    z_std = (z - mu) / sd
                    init_seed = stable_seed("deep-v1", dgp_seed, horizon, "gru", args.lookback, 0)
                    row["init_seed"] = init_seed
                    t0 = time.time()
                    try:
                        fc_std, diag = fit_revin_gru(z_std, args.lookback, horizon, init_seed, device)
                        fc_t = fc_std * sd + mu
                        fc = engine.invert_forecast(fc_t, chain)
                        if not np.all(np.isfinite(fc)):
                            raise ValueError("nonfinite_after_inverse")
                        row.update({k: v for k, v in diag.items() if k not in ("global_mu", "global_sd")})
                        row.update({"status": "ok", "MASE": float(mase(test, fc, train)), "sMAPE": float(smape(test, fc))})
                    except Exception as exc:
                        row["status"] = "model_failed"; row["failure_reason"] = f"{type(exc).__name__}:{exc}"
                    row["wall_time_s"] = time.time() - t0
                    out_rows.append(row)
        pd.DataFrame(out_rows).to_csv(args.out / "bridge_cells_partial.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Representation bridge pilot/full runner")
    parser.add_argument("--stage", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--arm", choices=["both", "auto_arima", "gru_revin"], default="both")
    parser.add_argument("--dgps", default="")
    parser.add_argument("--transforms", default="")
    parser.add_argument("--horizons", default="")
    parser.add_argument("--reps", default="")
    parser.add_argument("--lookback", type=int, default=52)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.stage == "pilot":
        args.dgps = parse_list(args.dgps or "linear_trend")
        args.transforms = parse_list(args.transforms or "none,linear_detrend")
        args.horizons = parse_list(args.horizons or "4,24", int)
        args.reps = parse_list(args.reps or "0,1", int)
    else:
        args.dgps = parse_list(args.dgps or ",".join(FULL_DGPS))
        args.transforms = parse_list(args.transforms or ",".join(ALL_TRANSFORMS))
        args.horizons = parse_list(args.horizons or "4,12,24", int)
        args.reps = parse_list(args.reps or "0-14", int)
    if args.out is None:
        args.out = FUJIAN / "output" / (f"representation_bridge_{args.stage}_20261213")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    configure_determinism(1)
    engine = FixedTransformEngine(seasonal_period=SEASON)
    rows = []
    started = time.time()
    if args.arm in ("both", "auto_arima"):
        run_auto_arima(args, engine, rows)
    if args.arm in ("both", "gru_revin"):
        run_revin(args, engine, rows, device)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "bridge_cells.csv", index=False)
    summary = {
        "stage": args.stage, "arm": args.arm, "dgps": args.dgps, "transforms": args.transforms,
        "horizons": args.horizons, "reps": args.reps, "device": str(device),
        "rows": int(len(frame)), "elapsed_s": round(time.time() - started, 1),
        "status_counts": frame["status"].value_counts().to_dict() if len(frame) else {},
        "arms": frame["arm"].value_counts().to_dict() if len(frame) else {},
    }
    (args.out / "bridge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

