"""N1.1 prep: eval filter (context and gold SQL must execute in SQLite), seeded split, stable data hash."""
import json
import random
from pathlib import Path

import pytest

from t2s import data

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "gretel_sample"
# Hash of the prepared fixture with seed 0 and val_size 3. Changes only when the fixture, the kept fields,
# the split or the hashing changes; any of those must be a deliberate edit here too.
FIXTURE_HASH = "85fd890838dd13e32d7d27fade4c4d355a22e82c33d2ab4df61d110e568124b5"


def _rows():
    return data.load_local(FIXTURE)


def test_eval_filter_keeps_only_rows_that_execute_in_sqlite():
    kept, dropped = data.filter_eval(_rows()["test"])
    assert [r["id"] for r in kept] == [201, 202, 203, 204, 205, 209, 210]
    assert dropped == [206, 207, 208, 211, 212, 213]


def test_eval_filter_drops_queries_with_empty_or_null_gold_results():
    """D-7 (owner): a query row whose gold result is empty or all NULL is dropped; data-changing rows stay."""
    by_id = {r["id"]: r for r in _rows()["test"]}
    assert data.eval_drop_reason(by_id[206]) == "context_fails"
    assert data.eval_drop_reason(by_id[207]) == data.eval_drop_reason(by_id[208]) == "gold_fails"
    assert data.eval_drop_reason(by_id[211]) == "empty_or_null_result"  # no rows
    assert data.eval_drop_reason(by_id[212]) == "empty_or_null_result"  # one row, all NULL
    assert data.eval_drop_reason(by_id[203]) is None and data.eval_drop_reason(by_id[201]) is None
    assert data.eval_drop_reason({**by_id[201], "sql": "SELECT NULL, NULL FROM plots"}) == "empty_or_null_result"
    assert data.eval_drop_reason({**by_id[201], "sql": "SELECT NULL, 1"}) is None  # one non-NULL value is enough
    assert data.eval_drop_reason({**by_id[201], "sql": "SELECT 0"}) is None  # zero is a value


def test_eval_filter_drops_changes_that_leave_the_database_unchanged():
    """D-8 (owner, 2026-12-06): a data- or schema-changing gold that leaves the database as it was is matched by any
    no-op output, so the row is dropped. Real changes stay."""
    by_id = {r["id"]: r for r in _rows()["test"]}
    assert data.eval_drop_reason(by_id[213]) == "noop_change"  # DELETE that matches no row
    assert data.eval_drop_reason(by_id[203]) is None and data.eval_drop_reason(by_id[209]) is None  # real changes
    assert data.eval_drop_reason({**by_id[209], "sql": "UPDATE stops SET name = name"}) == "noop_change"
    assert data.eval_drop_reason({**by_id[209], "sql": "UPDATE stops SET name = 'Quay' WHERE stop_id = 1"}) \
        == "noop_change"  # the value it already had
    assert data.eval_drop_reason({**by_id[209], "sql": "INSERT INTO stops SELECT * FROM stops WHERE 0"}) == "noop_change"
    assert data.eval_drop_reason({**by_id[209], "sql": "CREATE INDEX ix ON stops (route)"}) is None  # schema change


def test_executes_in_sqlite_checks_context_and_gold_separately():
    by_id = {r["id"]: r for r in _rows()["test"]}
    assert data.executes_in_sqlite(by_id[201])  # SELECT
    assert data.executes_in_sqlite(by_id[203])  # DELETE: data-changing gold SQL counts if it runs
    assert not data.executes_in_sqlite(by_id[206])  # context fails
    assert not data.executes_in_sqlite(by_id[207])  # gold fails (no YEAR() in SQLite)
    assert not data.executes_in_sqlite(by_id[208])  # gold fails (no such column)
    assert not data.executes_in_sqlite({**by_id[201], "sql": ""})
    assert not data.executes_in_sqlite({**by_id[201], "sql": "SELECT area_m2 FROM plots WHERE"})


def test_split_is_deterministic_and_seeded():
    rows = _rows()["train"]
    train_a, val_a = data.split_train_val(rows, seed=0, val_size=3)
    shuffled = rows[:]
    random.Random(99).shuffle(shuffled)
    train_b, val_b = data.split_train_val(shuffled, seed=0, val_size=3)
    assert (train_a, val_a) == (train_b, val_b), "the split must not depend on input order"
    ids_a = [r["id"] for r in train_a] + [r["id"] for r in val_a]
    assert sorted(ids_a) == sorted(r["id"] for r in rows) and len(set(ids_a)) == len(rows)
    assert len(val_a) == 3
    splits = {tuple(r["id"] for r in data.split_train_val(rows, seed=s, val_size=3)[1]) for s in range(6)}
    assert len(splits) > 1, "the seed must change the split"
    with pytest.raises(ValueError):
        data.split_train_val(rows, seed=0, val_size=len(rows))


def test_data_hash_is_stable_and_sensitive():
    a = data.prepare(_rows(), seed=0, val_size=3)
    b = data.prepare(_rows(), seed=0, val_size=3)
    assert a.data_hash == b.data_hash == FIXTURE_HASH
    rows = _rows()
    rows["test"][0] = {**rows["test"][0], "sql_prompt": rows["test"][0]["sql_prompt"] + " "}
    assert data.prepare(rows, seed=0, val_size=3).data_hash != a.data_hash, "a one-character edit must change it"
    assert data.prepare(_rows(), seed=1, val_size=3).data_hash != a.data_hash, "a different split must change it"
    rows = _rows()
    rows["train"].reverse()
    assert data.prepare(rows, seed=0, val_size=3).data_hash == a.data_hash, "input order must not change it"


def test_eval_rows_are_in_id_order_whatever_the_input_order():
    rows = _rows()
    random.Random(5).shuffle(rows["test"])
    p = data.prepare(rows, seed=0, val_size=3)
    ids = [r["id"] for r in p.splits["eval"]]
    assert ids == sorted(ids)
    assert p.data_hash == FIXTURE_HASH


def test_prepare_writes_splits_and_manifest_that_read_back(tmp_path):
    prepared = data.prepare(_rows(), seed=0, val_size=3, source="fixture")
    data.write_prepared(prepared, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["counts"] == {"train": 9, "val": 3, "eval": 7, "eval_dropped": 6}
    assert manifest["eval_dropped_ids"] == [206, 207, 208, 211, 212, 213]
    assert manifest["eval_dropped_by_reason"] == {"context_fails": 1, "gold_fails": 2, "empty_or_null_result": 2,
                                                  "noop_change": 1}
    # Trivial predictions scored on the kept set (D-4, D-7, D-8): with no-op changes gone, a no-op scores nothing.
    assert manifest["trivial_baselines"] == {"SELECT 1 WHERE 0": 0.0, "SELECT 1": 0.0}
    assert manifest["data_hash"] == prepared.data_hash and manifest["seed"] == 0 and manifest["source"] == "fixture"
    back = data.read_prepared(tmp_path)
    assert back.splits == prepared.splits and back.data_hash == prepared.data_hash
    assert set(back.splits["eval"][0]) == set(data.KEEP_FIELDS)


def test_prep_pins_the_dataset_revision(monkeypatch, tmp_path):
    """make prep downloads the revision pinned in configs/task.yaml, never whatever the Hub serves today."""
    import re

    import yaml

    from t2s import cli

    pinned = yaml.safe_load((ROOT / "configs" / "task.yaml").read_text())["data"]["revision"]
    assert re.fullmatch(r"[0-9a-f]{40}", pinned)
    seen = []

    def fake_load_hf(revision=None):
        seen.append(revision)
        return data.load_local(FIXTURE), revision

    monkeypatch.setattr(data, "load_hf", fake_load_hf)
    assert cli.main(["prep", "--source", "hf", "--out", str(tmp_path), "--val-size", "3"]) == 0
    assert seen == [pinned]
    assert json.loads((tmp_path / "manifest.json").read_text())["revision"] == pinned
    assert "--source hf" in (ROOT / "Makefile").read_text() and "--revision" not in (ROOT / "Makefile").read_text()
