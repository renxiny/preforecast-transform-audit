import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import deep_parallel as dp  # noqa: E402


def _config(**overrides):
    config = {
        "protocol": dp.PROTOCOL_VERSION,
        "dgps": ["d1", "d2"],
        "transforms": ["none", "difference"],
        "models": ["mlp", "gru"],
        "horizons": [4],
        "reps": 1,
        "lookback": 52,
        "seed_mode": "new",
        "init_offset": 0,
        "device": "cuda",
        "threads": 1,
        "max_epochs": 100,
        "min_epochs": 5,
        "patience": 10,
        "min_delta": 1e-6,
        "batch_size": 32,
        "val_frac": 0.2,
        "verbose_dgp": False,
    }
    config.update(overrides)
    return config


def _row(dgp, model, transform, key):
    row = {name: 0 for name in dp.COLS}
    row.update({
        "dgp": dgp,
        "transform": transform,
        "model": model,
        "horizon": 4,
        "rep": 0,
        "status": "ok",
        "forecast_sha256": f"hash-{key}",
    })
    return row


def test_build_shards_covers_each_dgp_model_once():
    shards = dp.build_shards(["d1", "d2"], ["mlp", "gru"])
    keys = [(x["dgp"], x["model"]) for x in shards]
    assert keys == [("d1", "mlp"), ("d1", "gru"), ("d2", "mlp"), ("d2", "gru")]
    assert [x["index"] for x in shards] == list(range(4))


def test_merge_validates_and_orders_complete_grid(tmp_path):
    config = _config()
    shards = dp.build_shards(config["dgps"], config["models"])
    results = []
    for shard in shards:
        shard_dir = tmp_path / "shards" / shard["name"]
        shard_dir.mkdir(parents=True)
        rows = [
            _row(shard["dgp"], shard["model"], transform, f"{shard['name']}-{transform}")
            for transform in reversed(config["transforms"])
        ]
        pd.DataFrame(rows, columns=dp.COLS).to_csv(
            shard_dir / "replication_log_rep000.csv", index=False
        )
        results.append({"out": str(shard_dir), "name": shard["name"]})
    rows = dp.merge_replication_logs(results, config, tmp_path)
    assert rows == 8
    merged = pd.read_csv(tmp_path / "replication_log_rep000.csv")
    assert list(zip(merged["dgp"], merged["model"], merged["transform"])) == [
        ("d1", "mlp", "none"), ("d1", "gru", "none"),
        ("d1", "mlp", "difference"), ("d1", "gru", "difference"),
        ("d2", "mlp", "none"), ("d2", "gru", "none"),
        ("d2", "mlp", "difference"), ("d2", "gru", "difference"),
    ]


def test_merge_rejects_duplicate_cells(tmp_path):
    config = _config(dgps=["d1"], models=["mlp"], transforms=["none"])
    shard_dir = tmp_path / "shards" / "d1__mlp"
    shard_dir.mkdir(parents=True)
    row = _row("d1", "mlp", "none", "x")
    pd.DataFrame([row, row], columns=dp.COLS).to_csv(
        shard_dir / "replication_log_rep000.csv", index=False
    )
    with pytest.raises(RuntimeError, match="duplicate_cells"):
        dp.merge_replication_logs(
            [{"out": str(shard_dir), "name": "d1__mlp"}], config, tmp_path
        )


def test_shard_nonzero_exit_is_reported(tmp_path, monkeypatch):
    config = _config()
    shard = dp.build_shards(["d1"], ["mlp"])[0]
    monkeypatch.setattr(
        dp.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 7),
    )
    result = dp.run_shard(shard, config, tmp_path / "shards", overwrite=False)
    assert result["returncode"] == 7
    assert result["status"] == "failed"
    assert Path(result["log"]).exists()

