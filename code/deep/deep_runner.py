"""MLP/GRU extension for the stationarity-transform reproduction.

The runner reuses the author's DGP generator, FixedTransformEngine, metrics,
split, and transform list.  It adds direct multi-horizon deep models, a
chronological early-stopping split that prevents target overlap, and explicit failure
rows.  See PREREGISTRATION.md before running the main experiment.
"""
import argparse
import datetime
import glob
import hashlib
import json
import math
import os
import sys
import time
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings("ignore")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "src"))

import numpy as np
import pandas as pd
import torch
from torch import nn

from dgp_balanced import DGPS, SEASON, make_dgp
from production_run import HORIZONS, TRANSFORMS, mase, smape
from transformations_fixed import EXTENDED_TRANSFORMS, FixedTransformEngine

MODELS = ("mlp", "gru")
PROTOCOL_VERSION = "deep-v1"
COLS = [
    "dgp", "cls", "transform", "model", "horizon", "rep", "dgp_index", "dgp_seed", "init_seed",
    "lookback", "n_train", "n_transformed", "n_windows", "n_fit_windows",
    "n_val_windows", "early_stop_scaler_n", "final_scaler_n", "n_parameters",
    "best_epoch", "early_stop_epoch", "epochs_run",
    "train_loss", "val_loss", "boxcox_lambda", "log_offset", "yeojohnson_lambda",
    "asinh_center", "asinh_scale", "MASE", "sMAPE", "fit_success", "inverse_success",
    "roundtrip_max_abs_error", "roundtrip_norm_error", "roundtrip_audit_error", "forecast_sha256",
    "wall_time_s", "status", "failure_reason", "device", "torch_version",
    "pkg_versions_hash",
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
        "torch": torch.__version__,
        "protocol": PROTOCOL_VERSION,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def stable_seed(*parts):
    payload = "|".join(str(v) for v in parts)
    value = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little")
    return value % (2**31 - 1) + 1


def dgp_seed_for(name, rep, seed_mode):
    """Return a DGP index and seed independent of subset ordering."""
    dgp_index = DGPS.index(name)
    if seed_mode == "author":
        return dgp_index, 1000 * dgp_index + rep
    return dgp_index, 100000 + 1000 * dgp_index + rep


def configure_determinism(threads):
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")


class MLPForecaster(nn.Module):
    def __init__(self, lookback, horizon):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(lookback, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, horizon),
        )

    def forward(self, x):
        return self.net(x)


class GRUForecaster(nn.Module):
    def __init__(self, horizon):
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

    def forward(self, x):
        out, _ = self.gru(x.unsqueeze(-1))
        return self.head(out[:, -1, :])


def build_model(model_name, lookback, horizon, seed, device):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = MLPForecaster(lookback, horizon) if model_name == "mlp" else GRUForecaster(horizon)
    return model.to(device)


def build_windows(z, lookback, horizon):
    z = np.asarray(z, dtype=np.float32)
    n_windows = len(z) - lookback - horizon + 1
    if n_windows <= 0:
        raise ValueError("short_series_for_lookback_and_horizon")
    x = np.stack([z[i:i + lookback] for i in range(n_windows)])
    y = np.stack([z[i + lookback:i + lookback + horizon] for i in range(n_windows)])
    return x, y


def early_stop_scaler_end(fit_idx, lookback, horizon):
    """Exclusive end of values used to scale the early-stopping split."""
    return int(fit_idx[-1]) + lookback + horizon


def chronological_split(n_windows, horizon, val_frac):
    n_val = max(1, int(math.ceil(val_frac * n_windows)))
    v0 = n_windows - n_val
    n_fit = v0 - horizon + 1
    if n_fit < 20:
        raise ValueError(f"too_few_fit_windows:{n_fit}")
    if n_val < 5:
        raise ValueError(f"too_few_validation_windows:{n_val}")
    return np.arange(n_fit), np.arange(v0, n_windows), v0


def _train_epoch(model, x, y, optimizer, batch_size, seed, epoch, device):
    model.train()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + 1009 * epoch)
    order = torch.randperm(len(x), generator=generator).to(device)
    total = 0.0
    for start in range(0, len(x), batch_size):
        idx = order[start:start + batch_size]
        xb = x.index_select(0, idx)
        yb = y.index_select(0, idx)
        optimizer.zero_grad(set_to_none=True)
        pred = model(xb)
        loss = nn.functional.mse_loss(pred, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach().cpu()) * len(idx)
    return total / len(x)


def evaluate_loss(model, x, y, batch_size):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = x[start:start + batch_size]
            yb = y[start:start + batch_size]
            loss = nn.functional.mse_loss(model(xb), yb)
            total += float(loss.cpu()) * len(xb)
    return total / len(x)


def train_fixed_epochs(model, x, y, epochs, optimizer, batch_size,
                       seed, device, phase_offset=0):
    final_train = np.nan
    for epoch in range(1, epochs + 1):
        final_train = _train_epoch(
            model, x, y, optimizer, batch_size,
            seed + phase_offset, epoch, device,
        )
    return final_train


def fit_direct_forecaster(z, model_name, lookback, horizon, init_seed, device,
                          max_epochs, min_epochs, patience, min_delta,
                          batch_size, val_frac):
    if max_epochs < min_epochs:
        raise ValueError("max_epochs_must_be_at_least_min_epochs")
    x_np, y_np = build_windows(z, lookback, horizon)
    fit_idx, val_idx, v0 = chronological_split(len(x_np), horizon, val_frac)

    # Early stopping must not see validation targets, including through scaling
    # statistics.  Refit the scaler on the fit-target span only.
    scaler_end = early_stop_scaler_end(fit_idx, lookback, horizon)
    scale_slice = np.asarray(z[:scaler_end], dtype=np.float32)
    fit_mu = float(np.mean(scale_slice))
    fit_sd = float(np.std(scale_slice, ddof=0))
    if not np.isfinite(fit_sd) or fit_sd <= 1e-12:
        raise ValueError(f"invalid_early_stop_scaler_sd:{fit_sd}")
    x_es = (x_np[fit_idx] - fit_mu) / fit_sd
    y_es = (y_np[fit_idx] - fit_mu) / fit_sd
    x_val = (x_np[val_idx] - fit_mu) / fit_sd
    y_val = (y_np[val_idx] - fit_mu) / fit_sd
    x_fit = torch.as_tensor(x_es, dtype=torch.float32, device=device)
    y_fit = torch.as_tensor(y_es, dtype=torch.float32, device=device)
    x_val = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    y_val = torch.as_tensor(y_val, dtype=torch.float32, device=device)
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    y = torch.as_tensor(y_np, dtype=torch.float32, device=device)

    model = build_model(model_name, lookback, horizon, init_seed, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_val = float("inf")
    best_epoch = None
    stopped_epoch = max_epochs
    for epoch in range(1, max_epochs + 1):
        _train_epoch(
            model, x_fit, y_fit, optimizer, batch_size,
            init_seed, epoch, device,
        )
        val_loss = evaluate_loss(model, x_val, y_val, batch_size)
        if epoch >= min_epochs and val_loss < best_val - min_delta:
            best_val = val_loss
            best_epoch = epoch
        if epoch >= min_epochs and best_epoch is not None and epoch - best_epoch >= patience:
            stopped_epoch = epoch
            break
    if best_epoch is None:
        raise RuntimeError("early_stopping_never_improved")

    # Refit on all training windows for the selected epoch budget.  The test
    # tail is still untouched; the chronological split only chose the budget.
    final_model = build_model(model_name, lookback, horizon, init_seed, device)
    final_optimizer = torch.optim.Adam(
        final_model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    final_train_loss = train_fixed_epochs(
        final_model, x, y, best_epoch, final_optimizer,
        batch_size, init_seed, device, phase_offset=7919,
    )

    last_window = torch.as_tensor(
        np.asarray(z[-lookback:], dtype=np.float32)[None, :],
        dtype=torch.float32,
        device=device,
    )
    final_model.eval()
    with torch.no_grad():
        forecast = final_model(last_window).cpu().numpy()[0].astype(float)
    n_params = sum(p.numel() for p in final_model.parameters())
    return forecast, {
        "n_windows": len(x_np),
        "n_fit_windows": len(fit_idx),
        "n_val_windows": len(val_idx),
        "validation_origin": int(v0),
        "early_stop_scaler_n": scaler_end,
        "final_scaler_n": len(z),
        "n_parameters": n_params,
        "best_epoch": int(best_epoch),
        "early_stop_epoch": int(stopped_epoch),
        "epochs_run": int(stopped_epoch),
        "train_loss": float(final_train_loss),
        "val_loss": float(best_val),
    }


def forecast_hash(fc):
    return hashlib.sha256(np.asarray(fc, dtype=np.float64).tobytes()).hexdigest()[:16]


def transform_diag(chain):
    diag = {
        "boxcox_lambda": np.nan,
        "log_offset": np.nan,
        "yeojohnson_lambda": np.nan,
        "asinh_center": np.nan,
        "asinh_scale": np.nan,
    }
    for st in chain:
        if st.kind in ("boxcox", "boxcox_bounded"):
            diag["boxcox_lambda"] = st.lmbda
        elif st.kind == "log":
            diag["log_offset"] = st.shift
        elif st.kind == "yeojohnson":
            diag["yeojohnson_lambda"] = st.lmbda
        elif st.kind == "asinh":
            diag["asinh_center"] = st.center
            diag["asinh_scale"] = st.scale
    return diag


def roundtrip_audit(engine, train, test, chain):
    true_transformed = engine.forward_with_state(test, chain)
    recon = engine.invert_forecast(true_transformed, chain)
    if not np.all(np.isfinite(true_transformed)) or not np.all(np.isfinite(recon)):
        return np.nan, np.nan
    max_abs = float(np.max(np.abs(recon - test)))
    scale = max(1.0, float(np.ptp(train)))
    return max_abs, max_abs / scale


def run_rep(rep, args, engine, vhash, progress=None):
    path = os.path.join(args.out, f"replication_log_rep{rep:03d}.csv")
    if os.path.exists(path) and not args.overwrite:
        return path, len(pd.read_csv(path)), True

    rows = []
    device = args.device
    for di, name in enumerate(args.dgps):
        dgp_index, dgp_seed = dgp_seed_for(name, rep, args.seed_mode)
        rng = np.random.default_rng(dgp_seed)
        series, meta = make_dgp(name, rng)
        for horizon in args.horizons:
            train, test = series[:-horizon], series[-horizon:]
            td = engine.fit_transform(train, names=args.transforms)
            for transform_name in args.transforms:
                tt, chain = td[transform_name]
                base = {
                    "dgp": name,
                    "cls": meta["cls"],
                    "transform": transform_name,
                    "horizon": horizon,
                    "rep": rep,
                    "dgp_index": dgp_index,
                    "dgp_seed": dgp_seed,
                    "lookback": args.lookback,
                    "n_train": len(train),
                    "n_transformed": np.nan,
                    "n_windows": np.nan,
                    "n_fit_windows": np.nan,
                    "n_val_windows": np.nan,
                    "early_stop_scaler_n": np.nan,
                    "final_scaler_n": np.nan,
                    "n_parameters": np.nan,
                    "best_epoch": np.nan,
                    "early_stop_epoch": np.nan,
                    "epochs_run": np.nan,
                    "train_loss": np.nan,
                    "val_loss": np.nan,
                    "boxcox_lambda": np.nan,
                    "log_offset": np.nan,
                    "yeojohnson_lambda": np.nan,
                    "asinh_center": np.nan,
                    "asinh_scale": np.nan,
                    "MASE": np.nan,
                    "sMAPE": np.nan,
                    "fit_success": 0,
                    "inverse_success": 0,
                    "roundtrip_max_abs_error": np.nan,
                    "roundtrip_norm_error": np.nan,
                    "roundtrip_audit_error": "",
                    "forecast_sha256": "",
                    "wall_time_s": np.nan,
                    "status": "not_run",
                    "failure_reason": "",
                    "device": str(device),
                    "torch_version": torch.__version__,
                    "pkg_versions_hash": vhash,
                    **transform_diag(chain),
                }
                if tt is None:
                    msg = chain[0].msg if chain and hasattr(chain[0], "msg") else "transform_failed"
                    for model_name in args.models:
                        rows.append({**base, "model": model_name,
                                     "status": "transform_failed",
                                     "failure_reason": msg})
                    continue
                z = np.asarray(tt, dtype=float)
                if not np.all(np.isfinite(z)):
                    for model_name in args.models:
                        rows.append({**base, "model": model_name,
                                     "status": "transform_nonfinite",
                                     "failure_reason": "nonfinite_transformed_train"})
                    continue
                mu = float(np.mean(z))
                sd = float(np.std(z, ddof=0))
                if not np.isfinite(sd) or sd <= 1e-12:
                    for model_name in args.models:
                        rows.append({**base, "model": model_name,
                                     "n_transformed": len(z),
                                     "status": "standardization_failed",
                                     "failure_reason": f"invalid_std:{sd}"})
                    continue
                z_std = (z - mu) / sd
                audit_done = False
                max_abs, norm_err = np.nan, np.nan
                audit_error = ""
                for model_name in args.models:
                    t0 = time.time()
                    init_seed = stable_seed(
                        PROTOCOL_VERSION, dgp_seed, horizon, model_name,
                        args.lookback, args.init_offset,
                    )
                    row = {
                        **base,
                        "model": model_name,
                        "init_seed": init_seed,
                        "n_transformed": len(z),
                    }
                    try:
                        fc_std, diag = fit_direct_forecaster(
                            z_std, model_name, args.lookback, horizon, init_seed,
                            device, args.max_epochs, args.min_epochs, args.patience,
                            args.min_delta, args.batch_size, args.val_frac,
                        )
                        row.update(diag)
                        row["fit_success"] = 1
                        # The test tail is touched only after model fitting, and
                        # the audit never changes model or transform selection.
                        if not audit_done:
                            audit_done = True
                            try:
                                max_abs, norm_err = roundtrip_audit(
                                    engine, train, test, chain
                                )
                                if not (np.isfinite(max_abs) and np.isfinite(norm_err)):
                                    audit_error = "nonfinite_roundtrip_audit"
                            except Exception as exc:
                                audit_error = f"{type(exc).__name__}:{exc}"
                                if progress:
                                    progress(
                                        f"    [WARN] {name}/{transform_name}/h={horizon} "
                                        f"闭合审计失败: {audit_error}"
                                    )
                        row["roundtrip_max_abs_error"] = max_abs
                        row["roundtrip_norm_error"] = norm_err
                        row["roundtrip_audit_error"] = audit_error

                        fc_transformed = fc_std * sd + mu
                        try:
                            fc = engine.invert_forecast(fc_transformed, chain)
                            if fc.shape != (horizon,):
                                raise ValueError(f"bad_forecast_shape:{fc.shape}")
                        except Exception as exc:
                            row["status"] = "inverse_failed"
                            row["failure_reason"] = f"{type(exc).__name__}:{exc}"
                        else:
                            if not np.all(np.isfinite(fc)):
                                row["status"] = "nonfinite_forecast"
                                row["failure_reason"] = "nonfinite_after_inverse_transform"
                            else:
                                row["inverse_success"] = 1
                                try:
                                    row["MASE"] = mase(test, fc, train)
                                    row["sMAPE"] = smape(test, fc)
                                except Exception as exc:
                                    row["status"] = "metric_failed"
                                    row["failure_reason"] = f"{type(exc).__name__}:{exc}"
                                else:
                                    row["forecast_sha256"] = forecast_hash(fc)
                                    if np.isfinite(row["MASE"]) and np.isfinite(row["sMAPE"]):
                                        row["status"] = "ok"
                                    else:
                                        row["status"] = "nonfinite_metric"
                                        row["failure_reason"] = "nonfinite_MASE_or_sMAPE"
                    except Exception as exc:
                        row["status"] = "model_failed"
                        row["failure_reason"] = f"{type(exc).__name__}:{exc}"
                    row["wall_time_s"] = time.time() - t0
                    rows.append(row)
        if progress:
            progress(f"    第 {rep + 1} 轮 · DGP {di + 1}/{len(args.dgps)} "
                     f"{name} 完成，累计 {len(rows)} 格")

    df = pd.DataFrame(rows, columns=COLS)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path, len(df), False


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256sums(out_dir):
    names = sorted(
        os.path.basename(path)
        for path in glob.glob(os.path.join(out_dir, "*"))
        if os.path.isfile(path) and os.path.basename(path) != "SHA256SUMS"
    )
    tmp = os.path.join(out_dir, "SHA256SUMS.tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as fh:
        for name in names:
            fh.write(f"{sha256_file(os.path.join(out_dir, name))}  {name}\n")
    os.replace(tmp, os.path.join(out_dir, "SHA256SUMS"))


def fmt_duration(sec):
    sec = max(0, int(round(sec)))
    hours, rem = divmod(sec, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dgps", default=",".join(DGPS))
    parser.add_argument("--transforms", default=",".join(TRANSFORMS))
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--horizons", default=",".join(str(h) for h in HORIZONS))
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--lookback", type=int, default=52)
    parser.add_argument("--seed-mode", choices=["author", "new"], default="new")
    parser.add_argument("--init-offset", type=int, default=0,
                        help="auxiliary initialization offset; main experiment must use 0")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-frac", type=float, default=0.20)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose-dgp", action="store_true")
    args = parser.parse_args()

    args.dgps = [x.strip() for x in args.dgps.split(",") if x.strip()]
    args.transforms = [x.strip() for x in args.transforms.split(",") if x.strip()]
    args.models = [x.strip() for x in args.models.split(",") if x.strip()]
    args.horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    unknown_dgps = set(args.dgps) - set(DGPS)
    unknown_models = set(args.models) - set(MODELS)
    unknown_transforms = set(args.transforms) - set(TRANSFORMS) - set(EXTENDED_TRANSFORMS)
    if unknown_dgps:
        parser.error(f"unknown DGPs: {sorted(unknown_dgps)}")
    if unknown_models:
        parser.error(f"unknown models: {sorted(unknown_models)}")
    if unknown_transforms:
        parser.error(f"unknown transforms: {sorted(unknown_transforms)}")
    if args.lookback < 1 or args.reps < 1 or args.init_offset < 0:
        parser.error("lookback, reps, and init-offset must be nonnegative")
    if not 0.0 < args.val_frac < 1.0:
        parser.error("val-frac must be in (0,1)")

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but torch.cuda.is_available() is false")
    if args.device == "cuda" and "gru" in args.models:
        # cuDNN 9.19 crashes during interpreter teardown after training a
        # two-layer GRU with dropout on Windows (0xC0000409).  The native
        # CUDA RNN path preserves the preregistered model and keeps it on GPU.
        torch.backends.cudnn.enabled = False
    configure_determinism(args.threads)
    os.makedirs(args.out, exist_ok=True)
    progress_path = os.path.join(args.out, "progress.log")

    def progress(msg):
        line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(progress_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    expected = (
        args.reps * len(args.dgps) * len(args.transforms)
        * len(args.horizons) * len(args.models)
    )
    vhash = pkg_hash()
    engine = FixedTransformEngine(seasonal_period=SEASON)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    total = 0
    progress("=" * 78)
    progress(
        f"深度扩展 {PROTOCOL_VERSION} | device={args.device} | R={args.reps} | "
        f"DGP={len(args.dgps)} 变换={len(args.transforms)} "
        f"horizon={args.horizons} 模型={args.models}"
    )
    progress(
        f"lookback={args.lookback} | init_offset={args.init_offset} | "
        f"max_epochs={args.max_epochs} | patience={args.patience} | "
        f"预计格子={expected} | out={args.out}"
    )
    progress("=" * 78)
    dgp_progress = progress if args.verbose_dgp else None
    for rep in range(args.reps):
        path, count, skipped = run_rep(rep, args, engine, vhash, dgp_progress)
        total += count
        elapsed = time.time() - t0
        eta = elapsed / (rep + 1) * (args.reps - rep - 1)
        if skipped:
            progress(f"[SKIP] rep {rep + 1}/{args.reps} 已存在 | {count} 格 | "
                     f"累计 {total}/{expected} | 已用 {fmt_duration(elapsed)}")
        else:
            progress(f"[OK] rep {rep + 1}/{args.reps} 完成 | {count} 格 | "
                     f"累计 {total}/{expected} | 已用 {fmt_duration(elapsed)} | "
                     f"预计剩余 {fmt_duration(eta)} | {path}")

    gpu_peak_mb = np.nan
    gpu_name = ""
    if torch.cuda.is_available() and args.device == "cuda":
        gpu_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        gpu_name = torch.cuda.get_device_name(0)
    meta = {
        "protocol": PROTOCOL_VERSION,
        "argv": sys.argv[1:],
        "seed_mode": args.seed_mode,
        "init_offset": args.init_offset,
        "reps": args.reps,
        "dgps": args.dgps,
        "transforms": args.transforms,
        "models": args.models,
        "horizons": args.horizons,
        "lookback": args.lookback,
        "max_epochs": args.max_epochs,
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "batch_size": args.batch_size,
        "val_frac": args.val_frac,
        "device": args.device,
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "gpu_name": gpu_name,
        "gpu_peak_allocated_mb": gpu_peak_mb,
        "torch_version": torch.__version__,
        "pkg_versions_hash": vhash,
        "elapsed_s": round(time.time() - t0, 1),
        "rows": total,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    progress(f"[DONE] 总格子 {total} | 总用时 {fmt_duration(time.time() - t0)} | "
             f"GPU峰值 {gpu_peak_mb} MB | meta.json 已写入")
    write_sha256sums(args.out)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
