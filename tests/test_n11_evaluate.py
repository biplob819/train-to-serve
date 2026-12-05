"""N1.1 eval stub: execution accuracy and valid-SQL rate on hand-made cases; untrusted SQL is sandboxed."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from t2s import data, evaluate

ROOT = Path(__file__).resolve().parents[1]
CTX = ("CREATE TABLE plots (plot_id INT, bed TEXT, crop TEXT, area_m2 REAL); "
       "INSERT INTO plots VALUES (1, 'north', 'kale', 4.5), (2, 'north', 'leek', 3.0), "
       "(3, 'south', 'kale', 6.0), (4, 'east', 'bean', 2.5);")

MATCH_CASES = [
    # (gold, predicted, expected, why)
    ("SELECT crop FROM plots WHERE bed = 'north'", "select crop from plots where bed='north'", True, "same query"),
    ("SELECT crop FROM plots WHERE bed = 'north'", "SELECT crop FROM plots WHERE plot_id < 3", True,
     "different query, same result"),
    ("SELECT plot_id FROM plots", "SELECT plot_id FROM plots ORDER BY plot_id DESC", True,
     "gold has no ORDER BY: order ignored"),
    ("SELECT plot_id FROM plots ORDER BY area_m2 DESC", "SELECT plot_id FROM plots ORDER BY area_m2", False,
     "gold has ORDER BY: order counts"),
    ("SELECT COUNT(*) FROM plots", "SELECT COUNT(*) FROM plots WHERE crop = 'kale'", False, "wrong value"),
    ("SELECT crop FROM plots", "SELECT DISTINCT crop FROM plots", False, "duplicates count (multiset)"),
    ("SELECT COUNT(*) AS n FROM plots", "SELECT COUNT(*) FROM plots", True, "column names do not matter"),
    ("SELECT 0.3", "SELECT 0.1 + 0.2", True, "float rounding noise ignored"),
    ("SELECT crop FROM plots", "SELEC crop FROM plots", False, "syntax error"),
    ("SELECT crop FROM plots", "", False, "empty prediction"),
    ("SELECT crop FROM plots", "SELECT nope FROM plots", False, "unknown column"),
    ("DELETE FROM plots WHERE crop = 'bean'", "DELETE FROM plots WHERE plot_id = 4", True, "same end state"),
    ("DELETE FROM plots WHERE crop = 'bean'", "DELETE FROM plots WHERE crop = 'kale'", False, "different end state"),
    ("DELETE FROM plots WHERE crop = 'bean'", "SELECT * FROM plots WHERE 0", False, "no-op is not the change"),
    ("SELECT COUNT(*) FROM plots", "INSERT INTO plots VALUES (9, 'w', 'fig', 1.0); SELECT 4", False,
     "same rows but data changed"),
    ("UPDATE plots SET crop = 'chard' WHERE plot_id = 2",
     "UPDATE plots SET crop = 'chard' WHERE crop = 'leek'", True, "same update"),
    ("CREATE VIEW north AS SELECT crop FROM plots WHERE bed = 'north'",
     "create view NORTH as select crop from plots where plot_id <= 2", True, "same view, other wording"),
    ("CREATE VIEW north AS SELECT crop FROM plots WHERE bed = 'north'", "SELECT * FROM plots WHERE 0", False,
     "a no-op is not a new view"),
    ("CREATE VIEW north AS SELECT crop FROM plots WHERE bed = 'north'", "CREATE VIEW north AS SELECT crop FROM plots",
     False, "view with other contents"),
    ("CREATE INDEX idx_crop ON plots (crop)", "SELECT 1 WHERE 0", False, "a no-op is not a new index"),
    ("CREATE VIEW v AS SELECT crop FROM plots; DROP TABLE plots", "CREATE VIEW v AS SELECT 1; DROP TABLE plots", False,
     "a view over a dropped table is compared, not a crash"),
    ("CREATE VIEW v AS SELECT crop FROM plots; DROP TABLE plots",
     "CREATE VIEW v AS SELECT bed FROM plots; DROP TABLE plots", True, "both views unreadable: same end state"),
    ("CREATE TABLE harvest (plot_id INT, kg REAL)", "CREATE TABLE harvest (plot_id INT)", False,
     "new table with other columns"),
]


@pytest.mark.parametrize("gold,pred,expected,why", MATCH_CASES, ids=[c[3] for c in MATCH_CASES])
def test_execution_match_on_hand_made_cases(gold, pred, expected, why):
    assert evaluate.execution_match(CTX, gold, pred) is expected, why


VALID_CASES = [
    ("SELECT crop FROM plots", True),
    ("DELETE FROM plots WHERE plot_id = 1;", True),
    ("SELECT crop FROM plots WHERE crop = 'a;b'", True),  # a semicolon inside a string is not a split
    ("SELECT 1; SELECT crop FROM plots", True),
    ("```sql\nSELECT crop FROM plots\n```", True),  # code fences are stripped first
    ("", False),
    ("   ", False),
    ("SELEC crop FROM plots", False),
    ("SELECT crop FROM plots WHERE", False),
    ("SELECT nope FROM plots", False),  # must compile against the row's schema
    ("SELECT crop FROM gardens", False),
    ("SELECT 1; SELEC 2", False),  # every statement must compile
    ("CREATE TABLE harvest (kg REAL); INSERT INTO harvest VALUES (1.5)", True),  # sees the earlier statements
    ("INSERT INTO harvest VALUES (1.5); CREATE TABLE harvest (kg REAL)", False),
]


@pytest.mark.parametrize("pred,expected", VALID_CASES)
def test_valid_sql_on_hand_made_cases(pred, expected):
    assert evaluate.is_valid_sql(CTX, pred) is expected


def test_score_reports_execution_accuracy_and_valid_rate():
    rows = [{"sql_context": CTX, "sql": "SELECT COUNT(*) FROM plots"}] * 4
    preds = ["SELECT COUNT(*) FROM plots", "SELECT COUNT(plot_id) FROM plots", "SELECT 3", "SELEC 4"]
    s = evaluate.score(rows, preds)
    assert s.correct == [1, 1, 0, 0] and s.valid == [1, 1, 1, 0]
    assert s.exec_acc == 50.0 and s.valid_sql_rate == 75.0 and s.n == 4
    with pytest.raises(ValueError):
        evaluate.score(rows, preds[:3])
    with pytest.raises(ValueError):
        evaluate.score([], [])


def test_gold_sql_scores_full_marks_on_the_filtered_fixture():
    kept, _ = data.filter_eval(data.load_local(ROOT / "tests" / "fixtures" / "gretel_sample")["test"])
    s = evaluate.score(kept, [r["sql"] for r in kept])
    assert (s.exec_acc, s.valid_sql_rate, s.n) == (100.0, 100.0, 7)
    wrong = evaluate.score(kept, ["SELECT 1"] * len(kept))
    assert wrong.exec_acc == 0.0


RUNAWAY = ("import time; from t2s import evaluate; t = time.monotonic(); "
           "r = evaluate.execution_match('CREATE TABLE t (a INT);', 'SELECT 1', "
           "'WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r'); "
           "b = evaluate.execution_match('CREATE TABLE t (a INT);', 'SELECT 500000000', "
           "'SELECT length(randomblob(500000000))'); print(r, b, round(time.monotonic() - t, 1))")
# b: a 500 MB value would give the gold's answer; the length cap must abort it first (SQLite's own cap is 1 GB).


def test_predicted_sql_cannot_write_files_or_hang_the_eval(tmp_path, monkeypatch):
    """Model output is untrusted: ATTACH and VACUUM INTO would create files; a recursive CTE never ends."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "leak.db"
    for pred in (f"ATTACH DATABASE '{target}' AS x; CREATE TABLE x.t (a INT); SELECT 1",
                 f"VACUUM INTO '{target}'", f"SELECT 1; ATTACH '{target}' AS y", f"VACUUM INTO '{target}'; SELECT 1"):
        assert evaluate.execution_match(CTX, "SELECT 1", pred) is False, pred
        # ATTACH is refused when it compiles; VACUUM INTO compiles (its ATTACH is only authorised when it runs,
        # and the validity check never runs anything), so only "no file" is asserted for it.
        assert evaluate.is_valid_sql(CTX, pred) is ("VACUUM" in pred), pred
        assert not target.exists(), f"predicted SQL wrote a file: {pred}"
    assert os.listdir(tmp_path) == []
    # The runaway query runs in a child process so a missing guard fails the test instead of hanging it.
    t0 = time.monotonic()
    try:
        proc = subprocess.run([sys.executable, "-c", RUNAWAY], check=False, cwd=ROOT, capture_output=True, text=True,
                              timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("a runaway predicted query hung the eval")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split()[:2] == ["False", "False"], proc.stdout
    assert time.monotonic() - t0 < 60


def test_each_sandbox_layer_blocks_attach_on_its_own(tmp_path):
    """Two independent layers stop ATTACH: the authorizer and an attached-database limit of zero."""
    import sqlite3

    from t2s import sqlrun

    target = tmp_path / "leak.db"
    con = sqlrun.connect()
    con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 10)  # only the authorizer left
    with pytest.raises(sqlite3.DatabaseError):
        con.execute(f"ATTACH '{target}' AS a")
    con = sqlrun.connect()
    con.set_authorizer(None)  # only the limit left
    with pytest.raises(sqlite3.Error):
        con.execute(f"ATTACH '{target}' AS a")
    assert not target.exists()
