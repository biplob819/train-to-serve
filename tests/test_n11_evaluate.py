"""N1.1 eval stub: execution accuracy and valid-SQL rate on hand-made cases; untrusted SQL is sandboxed."""
import json
import os
import subprocess
import sys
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
    ("CREATE INDEX idx_crop ON plots (crop)", "CREATE INDEX idx_crop ON plots (bed)", False, "index on another column"),
    ("CREATE INDEX idx_crop ON plots (crop)", "create index IF NOT EXISTS IDX_CROP on plots(crop)", True,
     "same index, other wording"),
    ("CREATE UNIQUE INDEX idx_id ON plots (plot_id)", "CREATE INDEX idx_id ON plots (plot_id)", False,
     "unique index vs plain"),
    ("CREATE INDEX ix ON plots (crop) WHERE bed = 'north'", "create index IX on plots(crop) where BED = 'north'", True,
     "same partial index, other case outside the literal"),
    ("CREATE INDEX ix ON plots (crop) WHERE bed = 'north'", "CREATE INDEX ix ON plots (crop) WHERE bed = 'North'", False,
     "partial index, literal differs in case"),
    ("CREATE TRIGGER tr AFTER INSERT ON plots BEGIN DELETE FROM plots WHERE plot_id = 1; END",
     "CREATE TRIGGER tr AFTER INSERT ON plots BEGIN SELECT 1; END", False, "trigger body differs"),
    ("CREATE TABLE h (id INTEGER PRIMARY KEY, kg REAL NOT NULL)", "CREATE TABLE h (id, kg)", False,
     "column types and constraints differ"),
    ("CREATE TABLE h (id INTEGER PRIMARY KEY, kg REAL NOT NULL)", "create table h (id integer primary key, kg float not null)",
     True, "same column affinities, other spelling"),
    ("ALTER TABLE plots ADD COLUMN yield REAL DEFAULT 0", "ALTER TABLE plots ADD COLUMN yield TEXT", False,
     "added column type differs"),
    ("CREATE TABLE h (id INT, code TEXT UNIQUE)", "CREATE TABLE h (id INT, code TEXT)", False,
     "UNIQUE constraint missing (an automatic index)"),
    ("CREATE TABLE h (n INTEGER)", "CREATE TABLE h (n DECIMAL(10, 2))", False, "INTEGER vs NUMERIC affinity"),
    ("CREATE TABLE h (n INTEGER)", "CREATE TABLE h (n BIGINT)", True, "same INTEGER affinity"),
    ("SELECT COUNT(*) FROM plots", "CREATE TEMP TABLE plots AS SELECT 1; SELECT 4", False, "temp table side effect"),
    # SQLite reads the (empty) temp schema inside these; the sandbox must still allow them on the row's database.
    ("ALTER TABLE plots DROP COLUMN area_m2", "ALTER TABLE plots DROP COLUMN area_m2;", True, "ALTER TABLE DROP COLUMN"),
    ("ALTER TABLE plots RENAME TO beds", "alter table plots rename to BEDS", True, "ALTER TABLE RENAME"),
    ("ALTER TABLE plots RENAME TO beds", "ALTER TABLE plots RENAME TO bed_list", False, "renamed to another name"),
    ("SELECT COUNT(*) FROM plots", "PRAGMA foreign_keys = ON; SELECT 4", False, "pragma side effect"),
    ("SELECT plot_id FROM plots WHERE crop != 'order by'",
     "SELECT plot_id FROM plots WHERE crop != 'order by' ORDER BY plot_id DESC", True,
     "ORDER BY inside a string literal is not an ORDER BY"),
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
    ("PRAGMA table_info(plots)", False),  # no pragma is allowed in predicted SQL, read-only or not
]


@pytest.mark.parametrize("sql,ordered", [
    ("SELECT a FROM t ORDER BY a", True), ("select a from t order\n  by a", True),
    ("SELECT a FROM t WHERE b = 'order by'", False), ('SELECT "order by" FROM t', False),
    ("SELECT a FROM t -- order by a", False), ("SELECT a /* order by */ FROM t", False),
    ("SELECT a FROM t WHERE b = 'it''s order by'", False), ("SELECT a FROM t WHERE b = 'x' ORDER BY a", True),
])
def test_order_by_detection_ignores_literals_and_comments(sql, ordered):
    assert evaluate.gold_is_ordered(sql) is ordered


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


FILE_ESCAPES = ["ATTACH DATABASE '{t}' AS x; CREATE TABLE x.t (a INT); SELECT 1", "VACUUM INTO '{t}'",
                "SELECT 1; ATTACH '{t}' AS y", "VACUUM INTO '{t}'; SELECT 1",
                "PRAGMA temp_store_directory = '{d}'; SELECT 1"]
OUTSIDE_THE_ROW_DB = ["PRAGMA temp_store = FILE; SELECT 1", "PRAGMA writable_schema = ON; SELECT 1",
                      "PRAGMA foreign_keys = ON; SELECT 1", "PRAGMA max_page_count = 1000000; SELECT 1",
                      "PRAGMA hard_heap_limit = 0; SELECT 1", "SELECT load_extension('libz'); SELECT 1",
                      "CREATE TEMP TABLE x AS SELECT 1; SELECT 1", "CREATE TABLE temp.y (a INT); SELECT 1",
                      "CREATE TEMP VIEW v AS SELECT 1; SELECT 1"]
WALL_LIMIT_S = 10  # per case, with slack over the sandbox's own 2 s per database
RSS_LIMIT_MB = 400  # peak growth of the child over all the cases


def test_untrusted_sql_cannot_escape_hang_or_exhaust_memory(tmp_path, monkeypatch):
    """Model output is untrusted. It may only read and write the row's own in-memory database: no files, no pragmas,
    no temp schema, no extensions; and no query may run for long or hold much memory, even inside one VM step."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "leak.db"
    for pred in [p.format(t=target, d=tmp_path) for p in FILE_ESCAPES] + OUTSIDE_THE_ROW_DB:
        assert evaluate.execution_match(CTX, "SELECT 1", pred) is False, pred
        # VACUUM INTO compiles (SQLite authorises its ATTACH only when it runs, and is refused then), so for it only
        # "no file" is asserted; everything else is refused when it compiles.
        assert evaluate.is_valid_sql(CTX, pred) is pred.startswith("VACUUM"), pred
        assert not target.exists(), f"predicted SQL wrote a file: {pred}"
    assert os.listdir(tmp_path) == []
    # Hangs and memory blow-ups run in a child process, so a missing guard fails the test instead of the runner.
    try:
        proc = subprocess.run([sys.executable, str(ROOT / "tests" / "sandbox_probe.py")], check=False, cwd=ROOT,
                              capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"untrusted SQL hung the eval: {exc.stdout}")
    assert proc.returncode == 0, proc.stderr[-2000:]
    results = [json.loads(ln) for ln in proc.stdout.splitlines()]
    assert len(results) == 10, proc.stdout
    for r in results:
        assert r["result"] is False, r
        assert r["seconds"] < WALL_LIMIT_S, r
    assert max(r["rss_growth_mb"] for r in results) < RSS_LIMIT_MB, results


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


@pytest.mark.parametrize("layer", ["steps", "deadline", "timer"])
def test_each_time_limit_stops_a_query_on_its_own(layer):
    """The VM-step budget, the progress-handler deadline and the interrupt timer each stop a query alone."""
    try:
        proc = subprocess.run([sys.executable, str(ROOT / "tests" / "sandbox_time_probe.py"), layer], check=False,
                              cwd=ROOT, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        pytest.fail(f"with only the {layer} limit on, the query ran past 120 s")
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = proc.stdout.strip()
    assert out != "finished" and float(out) < 60, out


def test_sandbox_settings_are_in_force():
    """The limits set by pragma and setlimit, read back on a fresh sandbox (the authorizer then refuses pragmas)."""
    import sqlite3

    from t2s import sqlrun

    con = sqlrun.connect()
    con.set_authorizer(None)  # this test reads the settings; predicted SQL never can
    read = {p: con.execute(f"PRAGMA {p}").fetchone()[0]
            for p in ("max_page_count", "temp_store", "hard_heap_limit", "trusted_schema")}
    assert read == {"max_page_count": sqlrun.MAX_PAGES, "temp_store": 2, "hard_heap_limit": sqlrun.HEAP_LIMIT,
                    "trusted_schema": 0}
    assert con.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) == sqlrun.MAX_LENGTH == 100_000
    assert con.getlimit(sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH) == sqlrun.MAX_LIKE_PATTERN == 1_000
    assert con.getlimit(sqlite3.SQLITE_LIMIT_ATTACHED) == 0
    con.close()
    check = sqlrun._authorizer(sqlrun.connect())
    for fn in ("load_extension", "readfile", "writefile", "fts3_tokenizer", "LOAD_EXTENSION"):
        assert check(sqlite3.SQLITE_FUNCTION, None, fn, None, None) == sqlite3.SQLITE_DENY, fn
    assert check(sqlite3.SQLITE_FUNCTION, None, "upper", None, None) == sqlite3.SQLITE_OK


@pytest.mark.parametrize("sql", [("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c LIMIT 60000) "
                                 "SELECT x FROM c"),
                                 ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c LIMIT 400) "
                                 "SELECT randomblob(99000) FROM c")],
                         ids=["too many rows", "too many bytes"])
def test_fetch_caps_stop_large_results(sql):
    from t2s import sqlrun

    con = sqlrun.database("")
    with pytest.raises(sqlrun.SqlError, match="too large"):
        sqlrun.run(con, sql)
    con.close()
