"""Run the frozen deep protocol as independent (DGP, model) shards.

Each shard calls ``deep_runner.py`` unchanged.  The orchestrator only schedules
processes, merges replication logs, and records timing/failure metadata.
"""
import argparse
import concurrent.futures
import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_REPO / "src"))

from dgp_balanced import DGPS  # noqa: E402
from production_run import HORIZONS, TRANSFORMS  # noqa: E402
from transformations_fixed import EXTENDED_TRANSFORMS  # noqa: E402

MODELS = ("mlp", "gru")
PROTOCOL_VERSION = "deep-v1"
COLS = [
    "dgp", "cls", "transform", "model", "horizon", "rep", "dgp_index", "dgp_seed", "init_seed",
    "lookback", "n_train", "n_transformed", "n_windows", "n_fit_windows",
    "n_val_windows", "early_stop_scaler_n", "final_scaler_n", "n_parameters",
    "best_epoch", "early_stop_epoch", "epochs_run", "train_loss", "val_loss",
    "boxcox_lambda", "log_offset", "yeojohnson_lambda", "asinh_center", "asinh_scale",
    "MASE", "sMAPE", "fit_success", "inverse_success",
    "roundtrip_max_abs_error", "roundtrip_norm_error", "roundtrip_audit_error",
    "forecast_sha256", "wall_time_s", "status", "failure_reason", "device",
    "torch_version", "pkg_versions_hash",
]

RUNNER = _HERE / "deep_runner.py"
CONFIG_FILE = "parallel_config.json"
META_FILE = "meta.json"
PROGRESS_FILE = "progress.log"
SHA_FILE = "SHA256SUMS"
KEY_COLS = ["dgp", "rep", "horizon", "model", "transform"]


def build_shards(dgps, models, horizons, shard_key="dgp_model"):
    """Return shard descriptors; finer horizons improve worker balance."""
    if shard_key == "dgp_model":
        specs = [(dgp, model, None) for dgp, model in itertools.product(dgps, models)]
    elif shard_key == "dgp_model_horizon":
        specs = [
            (dgp, model, horizon)
            for dgp, model, horizon in itertools.product(dgps, models, horizons)
        ]
    else:
        raise ValueError(f"unknown shard_key:{shard_key}")
    shards = []
    for i, (dgp, model, horizon) in enumerate(specs):
        name = f"{dgp}__{model}" if horizon is None else f"{dgp}__{model}__h{horizon}"
        shard = {"index": i, "name": name, "dgp": dgp, "model": model}
        if horizon is not None:
            shard["horizon"] = horizon
        shards.append(shard)
    return shards


def config_from_args(args):
    """Fields that must match when resuming an existing output directory."""
    config = {
        "protocol": PROTOCOL_VERSION,
        "dgps": args.dgps,
        "transforms": args.transforms,
        "models": args.models,
        "horizons": args.horizons,
        "reps": args.reps,
        "lookback": args.lookback,
        "seed_mode": args.seed_mode,
        "init_offset": args.init_offset,
        "device": args.device,
        "threads": args.threads,
        "max_epochs": args.max_epochs,
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "batch_size": args.batch_size,
        "val_frac": args.val_frac,
    }
    if args.shard_key != "dgp_model":
        config["shard_key"] = args.shard_key
    return config


def _write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def _reset_generated(out_dir):
    """Remove only this orchestrator's known outputs, never arbitrary files."""
    root = Path(out_dir).resolve()
    shard_root = (root / "shards").resolve()
    if root not in shard_root.parents:
        raise RuntimeError(f"unsafe_shard_path:{shard_root}")
    if shard_root.exists():
        shutil.rmtree(shard_root)
    for name in (META_FILE, PROGRESS_FILE, SHA_FILE, CONFIG_FILE):
        path = root / name
        if path.exists():
            path.unlink()
    for path in root.glob("replication_log_rep*.csv"):
        path.unlink()
    for path in root.glob("*.tmp"):
        path.unlink()


def prepare_output(out_dir, config, overwrite):
    """Create or validate a run directory. Same config means resume."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / CONFIG_FILE
    if config_path.exists():
        with open(config_path, encoding="utf-8-sig") as fh:
            previous = json.load(fh)
        if previous != config and not overwrite:
            raise RuntimeError(
                "existing_output_config_mismatch; use --overwrite or a new --out"
            )
        if overwrite:
            _reset_generated(out_dir)
    elif any(out_dir.iterdir()):
        if not overwrite:
            raise RuntimeError(
                "output_directory_not_empty; use a new --out or --overwrite"
            )
        _reset_generated(out_dir)
    _write_json(config_path, config)
    return out_dir


def _runner_command(shard, config, shard_out, overwrite):
    cmd = [
        sys.executable, str(RUNNER),
        "--dgps", shard["dgp"],
        "--transforms", ",".join(config["transforms"]),
        "--models", shard["model"],
        "--horizons", str(shard["horizon"]) if "horizon" in shard else ",".join(str(x) for x in config["horizons"]),
        "--reps", str(config["reps"]),
        "--lookback", str(config["lookback"]),
        "--seed-mode", config["seed_mode"],
        "--init-offset", str(config["init_offset"]),
        "--device", config["device"],
        "--threads", str(config["threads"]),
        "--max-epochs", str(config["max_epochs"]),
        "--min-epochs", str(config["min_epochs"]),
        "--patience", str(config["patience"]),
        "--min-delta", str(config["min_delta"]),
        "--batch-size", str(config["batch_size"]),
        "--val-frac", str(config["val_frac"]),
        "--out", str(shard_out),
    ]
    if overwrite:
        cmd.append("--overwrite")
    if config.get("verbose_dgp"):
        cmd.append("--verbose-dgp")
    return cmd


def run_shard(shard, config, shard_root, overwrite):
    """Execute one shard and return machine-readable status."""
    shard_out = Path(shard_root) / shard["name"]
    shard_out.mkdir(parents=True, exist_ok=True)
    log_path = shard_out / "parallel.log"
    cmd = _runner_command(shard, config, shard_out, overwrite)
    t0 = time.time()
    returncode = -1
    failure_reason = ""
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(
                cmd,
                cwd=str(_HERE.parent.parent),
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                check=False,
            )
        returncode = proc.returncode
    except Exception as exc:
        failure_reason = f"{type(exc).__name__}:{exc}"
    elapsed = round(time.time() - t0, 1)
    meta = {}
    meta_path = shard_out / META_FILE
    if meta_path.exists():
        with open(meta_path, encoding="utf-8-sig") as fh:
            meta = json.load(fh)
    return {
        "index": shard["index"],
        "name": shard["name"],
        "dgp": shard["dgp"],
        "model": shard["model"],
        "horizon": shard.get("horizon"),
        "out": str(shard_out),
        "log": str(log_path),
        "returncode": returncode,
        "elapsed_s": elapsed,
        "rows": meta.get("rows"),
        "gpu_peak_allocated_mb": meta.get("gpu_peak_allocated_mb"),
        "pkg_versions_hash": meta.get("pkg_versions_hash"),
        "failure_reason": failure_reason,
        "status": "ok" if returncode == 0 else "failed",
    }


def run_shards(shards, config, out_dir, jobs, overwrite, progress=None):
    """Run shards with bounded process concurrency."""
    shard_root = Path(out_dir) / "shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    results = []
    workers = max(1, min(int(jobs), len(shards)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_shard, shard, config, shard_root, overwrite): shard
            for shard in shards
        }
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            if progress:
                progress(
                    f"[SHARD {result['status'].upper()}] {result['name']} | "
                    f"rows={result['rows']} | {result['elapsed_s']}s | "
                    f"rc={result['returncode']}"
                )
    return sorted(results, key=lambda item: item["index"])


def merge_replication_logs(results, config, out_dir):
    """Merge all shard CSVs and enforce exact expected-cell coverage."""
    frames = []
    for result in results:
        shard_dir = Path(result["out"])
        for rep in range(config["reps"]):
            path = shard_dir / f"replication_log_rep{rep:03d}.csv"
            if not path.exists():
                raise RuntimeError(f"missing_shard_replication:{result['name']}:rep={rep}")
            frame = pd.read_csv(path)
            if list(frame.columns) != COLS:
                raise RuntimeError(f"unexpected_columns:{path}")
            frames.append(frame)
    merged = pd.concat(frames, ignore_index=True)
    duplicates = merged.duplicated(KEY_COLS, keep=False)
    if duplicates.any():
        keys = merged.loc[duplicates, KEY_COLS].drop_duplicates().head(10)
        raise RuntimeError(f"duplicate_cells:{keys.to_dict(orient='records')}")

    expected = set(itertools.product(
        config["dgps"], range(config["reps"]), config["horizons"],
        config["models"], config["transforms"],
    ))
    actual = set(merged[KEY_COLS].itertuples(index=False, name=None))
    missing = expected - actual
    unexpected = actual - expected
    if missing or unexpected:
        raise RuntimeError(
            f"cell_coverage_mismatch:missing={len(missing)}:unexpected={len(unexpected)}"
        )

    merged["_dgp_order"] = pd.Categorical(
        merged["dgp"], categories=config["dgps"], ordered=True
    )
    merged["_transform_order"] = pd.Categorical(
        merged["transform"], categories=config["transforms"], ordered=True
    )
    merged["_model_order"] = pd.Categorical(
        merged["model"], categories=config["models"], ordered=True
    )
    merged = merged.sort_values(
        ["rep", "_dgp_order", "horizon", "_transform_order", "_model_order"],
        kind="stable",
    ).drop(columns=["_dgp_order", "_transform_order", "_model_order"])

    out_dir = Path(out_dir)
    for rep in range(config["reps"]):
        part = merged.loc[merged["rep"] == rep, COLS]
        path = out_dir / f"replication_log_rep{rep:03d}.csv"
        tmp = path.with_suffix(path.suffix + ".tmp")
        part.to_csv(tmp, index=False)
        os.replace(tmp, path)
    return int(len(merged))


def write_tree_sha256sums(out_dir):
    """Checksum every final artifact, including nested shard outputs."""
    out_dir = Path(out_dir).resolve()
    paths = []
    for path in out_dir.rglob("*"):
        if path.is_file() and path.name != SHA_FILE and not path.name.endswith(".tmp"):
            paths.append(path)
    tmp = out_dir / (SHA_FILE + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as fh:
        for path in sorted(paths, key=lambda p: p.relative_to(out_dir).as_posix()):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            fh.write(f"{digest}  {path.relative_to(out_dir).as_posix()}\n")
    os.replace(tmp, out_dir / SHA_FILE)


def _csv_values(text, cast=str):
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dgps", default=",".join(DGPS))
    parser.add_argument("--transforms", default=",".join(TRANSFORMS))
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--horizons", default=",".join(str(h) for h in HORIZONS))
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--lookback", type=int, default=52)
    parser.add_argument("--seed-mode", choices=["author", "new"], default="new")
    parser.add_argument("--init-offset", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-frac", type=float, default=0.20)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--shard-key", choices=["dgp_model", "dgp_model_horizon"], default="dgp_model")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose-dgp", action="store_true")
    args = parser.parse_args()

    args.dgps = _csv_values(args.dgps)
    args.transforms = _csv_values(args.transforms)
    args.models = _csv_values(args.models)
    args.horizons = _csv_values(args.horizons, int)
    unknown_dgps = set(args.dgps) - set(DGPS)
    unknown_models = set(args.models) - set(MODELS)
    unknown_transforms = set(args.transforms) - set(TRANSFORMS) - set(EXTENDED_TRANSFORMS)
    if unknown_dgps:
        parser.error(f"unknown DGPs: {sorted(unknown_dgps)}")
    if unknown_models:
        parser.error(f"unknown models: {sorted(unknown_models)}")
    if unknown_transforms:
        parser.error(f"unknown transforms: {sorted(unknown_transforms)}")
    if not args.dgps or not args.transforms or not args.models or not args.horizons:
        parser.error("dgps, transforms, models, and horizons must not be empty")
    if args.jobs < 1 or args.reps < 1 or args.lookback < 1 or args.init_offset < 0:
        parser.error("jobs, reps, lookback must be positive and init-offset nonnegative")
    if not 0.0 < args.val_frac < 1.0:
        parser.error("val-frac must be in (0,1)")
    return args


def main():
    args = _parse_args()
    config = {**config_from_args(args), "verbose_dgp": args.verbose_dgp}
    try:
        out_dir = prepare_output(args.out, config, args.overwrite)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    progress_path = out_dir / PROGRESS_FILE

    def progress(message):
        line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with open(progress_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    shards = build_shards(args.dgps, args.models, args.horizons, args.shard_key)
    expected = args.reps * len(args.dgps) * len(args.transforms) * len(args.horizons) * len(args.models)
    progress("=" * 78)
    progress(
        f"并行深度扩展 {PROTOCOL_VERSION} | shards={len(shards)} | jobs={args.jobs} | "
        f"预计格子={expected} | out={out_dir}"
    )
    t0 = time.time()
    results = run_shards(shards, config, out_dir, args.jobs, args.overwrite, progress)
    failures = [r for r in results if r["returncode"] != 0]
    rows = None
    status = "failed" if failures else "ok"
    failure_reason = ""
    if failures:
        failure_reason = "shard_failed:" + ",".join(r["name"] for r in failures)
    else:
        try:
            rows = merge_replication_logs(results, config, out_dir)
        except Exception as exc:
            status = "failed"
            failure_reason = f"{type(exc).__name__}:{exc}"

    elapsed = round(time.time() - t0, 1)
    peaks = [
        float(r["gpu_peak_allocated_mb"])
        for r in results
        if r.get("gpu_peak_allocated_mb") is not None
    ]
    meta = {
        "protocol": PROTOCOL_VERSION,
        "parallel": {"shard_key": args.shard_key, "jobs": args.jobs},
        "status": status,
        "failure_reason": failure_reason,
        "config": config,
        "expected_rows": expected,
        "rows": rows,
        "elapsed_s": elapsed,
        "sum_shard_elapsed_s": round(sum(r["elapsed_s"] for r in results), 1),
        "gpu_peak_allocated_mb_max_shard": max(peaks) if peaks else None,
        "shards": results,
        "argv": sys.argv[1:],
    }
    _write_json(out_dir / META_FILE, meta)
    progress(
        f"[DONE] status={status} | rows={rows} | 用时={elapsed}s | "
        f"GPU单进程峰值={meta['gpu_peak_allocated_mb_max_shard']} MB"
    )
    if status != "ok":
        progress(f"[FAILED] {failure_reason}")
    write_tree_sha256sums(out_dir)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    if status != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()


