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
    assert dropped == [206, 207, 208]  # bad context, missing function, missing column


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


def test_prepare_writes_splits_and_manifest_that_read_back(tmp_path):
    prepared = data.prepare(_rows(), seed=0, val_size=3, source="fixture")
    data.write_prepared(prepared, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["counts"] == {"train": 9, "val": 3, "eval": 7, "eval_dropped": 3}
    assert manifest["eval_dropped_ids"] == [206, 207, 208]
    assert manifest["data_hash"] == prepared.data_hash and manifest["seed"] == 0 and manifest["source"] == "fixture"
    back = data.read_prepared(tmp_path)
    assert back.splits == prepared.splits and back.data_hash == prepared.data_hash
    assert set(back.splits["eval"][0]) == set(data.KEEP_FIELDS)
