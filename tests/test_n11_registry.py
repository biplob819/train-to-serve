"""N1.1 run registry: append-only SQLite rows that round-trip run_id, hashes, git sha, metrics and `simulated`."""
import sqlite3

import pytest

from t2s.registry import AdapterRecord, QualityRecord, Registry, RunRecord

DATA_HASH = "a" * 64
CONFIG_HASH = "b" * 64
# ibench QUALITY columns (inference-bench src/ibench/schema.py, tag v0.2.0, SCHEMA_VERSION "1"). The registry's
# quality table carries all of them, plus adapter_id (Tech Spec §3: "as in ibench, adapter_id instead of run_id").
IBENCH_QUALITY_COLUMNS = ["run_id", "model", "precision", "eval_set", "metric", "score", "ci_low", "ci_high",
                          "evalkit_version"]


def _run(**over):
    base = {"method": "lora", "model": "tiny-qwen2-random", "gpus": 1, "dist_backend": "none", "seq_len": 128,
            "micro_batch": 2, "grad_accum": 1, "lr": 1e-3, "seed": 0, "data_hash": DATA_HASH,
            "config_hash": CONFIG_HASH, "git_sha": "deadbeef", "simulated": True, "config_json": '{"x": 1}'}
    return RunRecord(**{**base, **over})


def _quality(adapter_id, run_id, metric="exec_acc", score=42.5, **over):
    base = {"adapter_id": adapter_id, "run_id": run_id, "model": "tiny-qwen2-random", "precision": "fp32",
            "eval_set": "gretel-test-filtered@aaaaaaaaaaaa", "metric": metric, "score": score, "ci_low": None,
            "ci_high": None, "evalkit_version": "t2s-stub", "data_hash": DATA_HASH, "n": 7, "git_sha": "deadbeef",
            "simulated": True}
    return QualityRecord(**{**base, **over})


def _fill(reg):
    run_id = reg.start_run(_run())
    reg.log_metric(run_id, step=1, loss=5.5, tokens_per_s=100.0, samples_per_s=2.0, mem_alloc_mb_per_gpu=0.0,
                   wall_s=0.5)
    reg.log_metric(run_id, step=2, loss=5.25, tokens_per_s=110.0, samples_per_s=2.2, mem_alloc_mb_per_gpu=0.0,
                   wall_s=1.0)
    adapter_id = reg.add_adapter(AdapterRecord(run_id=run_id, step=2, sha256="c" * 64, size_mb=0.01,
                                               path="tmp/adapter"))
    reg.add_quality(_quality(adapter_id, run_id, "exec_acc", 42.5, ci_low=30.0, ci_high=55.0))
    reg.add_quality(_quality(adapter_id, run_id, "valid_sql_rate", 85.0))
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
        acc, valid = reg.quality(adapter_id)
        want = _quality(adapter_id, run_id, "exec_acc", 42.5, ci_low=30.0, ci_high=55.0).__dict__
        assert {k: acc[k] for k in want} == {**want, "simulated": 1}
        assert (valid["metric"], valid["score"], valid["ci_low"]) == ("valid_sql_rate", 85.0, None)
        run2 = reg.start_run(_run(seed=1, simulated=False))
        assert run2 != run_id and reg.get_run(run2)["simulated"] == 0


def test_quality_table_carries_the_ibench_quality_columns(tmp_path):
    with Registry(tmp_path / "registry.sqlite") as reg:
        cols = [r[1] for r in reg.con.execute("PRAGMA table_info(quality)")]
    assert set(IBENCH_QUALITY_COLUMNS) <= set(cols), set(IBENCH_QUALITY_COLUMNS) - set(cols)
    assert "adapter_id" in cols and "simulated" in cols


REWRITES = [
    "UPDATE {t} SET run_id = 'x'",
    "DELETE FROM {t}",
    "INSERT OR REPLACE INTO {t} SELECT * FROM {t} LIMIT 1",
    "REPLACE INTO {t} SELECT * FROM {t} LIMIT 1",
    "INSERT INTO {t} SELECT * FROM {t} WHERE true LIMIT 1 ON CONFLICT DO UPDATE SET run_id = excluded.run_id",
    "INSERT INTO {t} SELECT * FROM {t} WHERE true LIMIT 1 ON CONFLICT DO NOTHING",
]


@pytest.mark.parametrize("table", ["train_runs", "train_metrics", "adapters", "quality"])
@pytest.mark.parametrize("sql", REWRITES, ids=["update", "delete", "insert-or-replace", "replace", "upsert",
                                               "insert-or-ignore-dup"])
def test_registry_is_append_only(tmp_path, table, sql):
    """No statement may change or remove a recorded row, including REPLACE and UPSERT on an existing key."""
    path = tmp_path / "registry.sqlite"
    with Registry(path) as reg:
        _fill(reg)
    con = sqlite3.connect(path)
    before = con.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        con.execute(sql.format(t=table))
    con.commit()
    assert con.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() == before


@pytest.mark.parametrize("bad", [{"data_hash": "abc"}, {"config_hash": ""}, {"git_sha": ""},
                                 {"simulated": None}, {"simulated": 2}])
def test_registry_rejects_runs_without_provenance(tmp_path, bad):
    with Registry(tmp_path / "registry.sqlite") as reg, pytest.raises((ValueError, TypeError, sqlite3.IntegrityError)):
        reg.start_run(_run(**bad))


@pytest.mark.parametrize("table", ["train_runs", "quality"])
@pytest.mark.parametrize("value", [None, 2, "yes"])
def test_the_database_itself_requires_simulated(tmp_path, table, value):
    """Even a raw INSERT that skips the Python checks must state simulated as 0 or 1."""
    path = tmp_path / "registry.sqlite"
    with Registry(path) as reg:
        _fill(reg)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    row = dict(con.execute(f"SELECT * FROM {table} LIMIT 1").fetchone())
    key = "run_id" if table == "train_runs" else "quality_id"
    row[key] = "fresh-run" if table == "train_runs" else None
    row["simulated"] = value
    cols = [c for c in row if not (value is None and c == "simulated")]
    with pytest.raises(sqlite3.IntegrityError):
        con.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                    [row[c] for c in cols])


def test_registry_refuses_a_file_with_another_schema_version(tmp_path):
    """An existing registry written by an older schema fails loudly instead of half-working."""
    from t2s import registry

    path = tmp_path / "registry.sqlite"
    with Registry(path) as reg:
        _fill(reg)
        assert reg.con.execute("PRAGMA user_version").fetchone()[0] == registry.SCHEMA_VERSION
    with Registry(path) as reg:  # same version: opens
        assert len(reg.runs()) == 1
    old = tmp_path / "old.sqlite"
    con = sqlite3.connect(old)
    con.execute("CREATE TABLE quality (quality_id INTEGER PRIMARY KEY, exec_acc REAL)")  # an N1.1 v1 layout
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="schema version"):
        Registry(old)
