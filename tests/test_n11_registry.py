"""N1.1 run registry: append-only SQLite rows that round-trip run_id, hashes, git sha, metrics and `simulated`."""
import sqlite3

import pytest

from t2s.registry import AdapterRecord, QualityRecord, Registry, RunRecord

DATA_HASH = "a" * 64
CONFIG_HASH = "b" * 64


def _run(**over):
    base = {"method": "lora", "model": "tiny-qwen2-random", "gpus": 1, "dist_backend": "none", "seq_len": 128,
            "micro_batch": 2, "grad_accum": 1, "lr": 1e-3, "seed": 0, "data_hash": DATA_HASH,
            "config_hash": CONFIG_HASH, "git_sha": "deadbeef", "simulated": True, "config_json": '{"x": 1}'}
    return RunRecord(**{**base, **over})


def _fill(reg):
    run_id = reg.start_run(_run())
    reg.log_metric(run_id, step=1, loss=5.5, tokens_per_s=100.0, samples_per_s=2.0, mem_alloc_mb_per_gpu=0.0,
                   wall_s=0.5)
    reg.log_metric(run_id, step=2, loss=5.25, tokens_per_s=110.0, samples_per_s=2.2, mem_alloc_mb_per_gpu=0.0,
                   wall_s=1.0)
    adapter_id = reg.add_adapter(AdapterRecord(run_id=run_id, step=2, sha256="c" * 64, size_mb=0.01,
                                               path="tmp/adapter"))
    reg.add_quality(QualityRecord(adapter_id=adapter_id, run_id=run_id, data_hash=DATA_HASH, split="eval", n=7,
                                  exec_acc=42.5, valid_sql_rate=85.0, git_sha="deadbeef", simulated=True))
    return run_id, adapter_id


def test_registry_round_trips_every_field(tmp_path):
    path = tmp_path / "registry.sqlite"
    with Registry(path) as reg:
        run_id, adapter_id = _fill(reg)
    with Registry(path) as reg:
        runs = reg.runs()
        assert len(runs) == 1
        run = runs[0]
        assert run["run_id"] == run_id and run["created_utc"]
        expected = _run().__dict__
        assert {k: run[k] for k in expected} == {**expected, "simulated": 1}
        assert [(m["step"], m["loss"], m["wall_s"]) for m in reg.metrics(run_id)] == [(1, 5.5, 0.5), (2, 5.25, 1.0)]
        (adapter,) = reg.adapters(run_id)
        assert (adapter["adapter_id"], adapter["step"], adapter["sha256"], adapter["path"]) == \
            (adapter_id, 2, "c" * 64, "tmp/adapter")
        (q,) = reg.quality(adapter_id)
        assert (q["exec_acc"], q["valid_sql_rate"], q["n"], q["data_hash"], q["simulated"], q["split"]) == \
            (42.5, 85.0, 7, DATA_HASH, 1, "eval")
        run2 = reg.start_run(_run(seed=1, simulated=False))
        assert run2 != run_id and reg.get_run(run2)["simulated"] == 0


@pytest.mark.parametrize("table", ["train_runs", "train_metrics", "adapters", "quality"])
def test_registry_is_append_only(tmp_path, table):
    path = tmp_path / "registry.sqlite"
    with Registry(path) as reg:
        _fill(reg)
    con = sqlite3.connect(path)
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        con.execute(f"UPDATE {table} SET run_id = 'x'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        con.execute(f"DELETE FROM {table}")
    assert con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] >= 1


@pytest.mark.parametrize("bad", [{"data_hash": "abc"}, {"config_hash": ""}, {"git_sha": ""},
                                 {"simulated": None}, {"simulated": 2}])
def test_registry_rejects_runs_without_provenance(tmp_path, bad):
    with Registry(tmp_path / "registry.sqlite") as reg, pytest.raises((ValueError, TypeError, sqlite3.IntegrityError)):
        reg.start_run(_run(**bad))
