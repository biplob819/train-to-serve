"""N2.1 scoring: the N1.1 open items (FK and CHECK in the end state, gold failure as an exclusion, gold timing),
SQL extraction from model output, and scores by query type."""
import pytest

from t2s import evaluate, sqlrun
from t2s.generate import extract_sql

CTX = ("CREATE TABLE plots (plot_id INT PRIMARY KEY, bed TEXT, crop TEXT, area_m2 REAL); "
       "INSERT INTO plots VALUES (1, 'north', 'kale', 4.5), (2, 'north', 'leek', 3.0);")

CONSTRAINT_CASES = [
    ("CREATE TABLE h (id INT, plot_id INT REFERENCES plots(plot_id))", "CREATE TABLE h (id INT, plot_id INT)", False,
     "foreign key missing"),
    ("CREATE TABLE h (id INT, plot_id INT REFERENCES plots(plot_id))",
     "create table h (id int, plot_id int, foreign key (plot_id) references PLOTS(plot_id))", True,
     "same foreign key, table-level spelling"),
    ("CREATE TABLE h (id INT, plot_id INT REFERENCES plots(plot_id) ON DELETE CASCADE)",
     "CREATE TABLE h (id INT, plot_id INT REFERENCES plots(plot_id))", False, "ON DELETE action differs"),
    ("CREATE TABLE h (id INT, kg REAL CHECK (kg >= 0))", "CREATE TABLE h (id INT, kg REAL)", False, "CHECK missing"),
    ("CREATE TABLE h (id INT, kg REAL)", "CREATE TABLE h (id INT, kg REAL CHECK (kg >= 0))", False,
     "CHECK added where gold has none"),
    ("CREATE TABLE h (id INT, kg REAL CHECK (kg >= 0))", "create table h (id int, kg real check(KG>=0))", True,
     "same CHECK, other spelling"),
    ("CREATE TABLE h (id INT, kg REAL, CONSTRAINT c1 CHECK (kg >= 0))",
     "CREATE TABLE h (id INT, kg REAL CHECK (kg >= 0))", True, "table-level and column-level CHECK, same expression"),
    ("CREATE TABLE h (id INT, kg REAL CHECK (kg >= 0))", "CREATE TABLE h (id INT, kg REAL CHECK (kg > 0))", False,
     "CHECK expression differs"),
    ("CREATE TABLE h (id INT, note TEXT CHECK (note != 'check (x)'))",
     "CREATE TABLE h (id INT, note TEXT CHECK (note != 'CHECK (X)'))", False, "literal inside CHECK keeps its case"),
    ("CREATE TABLE h (id INT, note TEXT DEFAULT 'check (1)')", "CREATE TABLE h (id INT, note TEXT DEFAULT 'check (1)')",
     True, "the word check inside a string is not a constraint"),
]


@pytest.mark.parametrize("gold,pred,expected,why", CONSTRAINT_CASES, ids=[c[3] for c in CONSTRAINT_CASES])
def test_end_state_compares_foreign_keys_and_check_constraints(gold, pred, expected, why):
    assert evaluate.execution_match(CTX, gold, pred) is expected, why


def test_check_constraints_are_extracted_outside_literals_and_comments():
    sql = ("CREATE TABLE t (a INT CHECK (a > 0), b TEXT DEFAULT 'check (b)', -- check (c)\n"
           " c INT, /* CHECK(d) */ CONSTRAINT k CHECK ((a + c) < 10))")
    assert sqlrun.check_constraints(sql) == sorted(["a>0", "(a + c)<10"])
    assert sqlrun.check_constraints(None) == []


SLOW = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 100000000) SELECT COUNT(*) FROM c"


def test_a_gold_query_that_times_out_or_fails_is_a_recorded_exclusion(monkeypatch):
    """N1.1 open item: a gold timeout raised ValueError and stopped the eval. Now it is excluded, with its reason,
    from every pass alike."""
    monkeypatch.setattr(sqlrun, "MAX_VM_STEPS", 20_000)  # the step budget ends the slow gold at once
    rows = [{"id": 1, "sql_context": CTX, "sql": "SELECT COUNT(*) FROM plots", "sql_task_type": "a"},
            {"id": 2, "sql_context": CTX, "sql": SLOW, "sql_task_type": "a"},
            {"id": 3, "sql_context": CTX, "sql": "SELECT nope FROM plots", "sql_task_type": "b"},
            {"id": 4, "sql_context": CTX, "sql": "SELECT crop FROM plots", "sql_task_type": "b"}]
    gold = evaluate.gold_outcomes(rows)
    assert [g.reason for g in gold] == [None, "limit", "error", None], "the step budget is a limit (review 2)"
    assert all(g.ms >= 0 for g in gold)
    s = evaluate.score(rows, ["SELECT 2", "SELECT 1", "SELECT 1", "SELECT 1"], gold=gold)
    assert s.excluded == {2: "limit", 3: "error"}
    assert s.correct == [1, None, None, 0] and s.valid == [1, None, None, 1]
    assert (s.n, s.n_total, s.exec_acc, s.valid_sql_rate) == (2, 4, 50.0, 100.0)
    # Without a precomputed gold the same exclusions happen (no ValueError).
    assert evaluate.score(rows, ["SELECT 2"] * 4).excluded == {2: "limit", 3: "error"}
    report = evaluate.gold_report(rows, gold)
    assert report["excluded"] == {"2": "limit", "3": "error"}
    assert report["n"] == 4 and report["n_excluded"] == 2
    assert report["sqlite_version"] == sqlrun.sqlite3.sqlite_version
    t = report["timing_ms"]
    assert t["p50"] <= t["p90"] <= t["p99"] <= t["max"] and t["n"] == 4
    assert report["wall_limit_s"] == sqlrun.WALL_SECONDS and "over_1s" in report and "over_half_limit" not in report


def test_score_by_query_type():
    rows = [{"sql_context": CTX, "sql": "SELECT COUNT(*) FROM plots", "sql_task_type": t, "id": i}
            for i, t in enumerate(["read", "read", "write", "read"])]
    s = evaluate.score(rows, ["SELECT 2", "SELECT 3", "SELECT 2", "SELEC"])
    assert evaluate.by_type(rows, s) == {
        "read": {"n": 3, "exec_acc": pytest.approx(100 / 3), "valid_sql_rate": pytest.approx(200 / 3)},
        "write": {"n": 1, "exec_acc": 100.0, "valid_sql_rate": 100.0}}


@pytest.mark.parametrize("text,sql", [
    ("SELECT 1;", "SELECT 1;"),
    ("  SELECT 1\n### Question\nwhat next", "SELECT 1"),  # the model runs on into the template: cut at ###
    ("SELECT 1 ###", "SELECT 1"),
    ("Here is the query:\n```sql\nSELECT a FROM t;\n```\nIt counts rows.", "SELECT a FROM t;"),
    ("```\nSELECT 2\n```", "SELECT 2"),
    ("```sql\nSELECT 3", "SELECT 3"),  # an unclosed fence (cut by max tokens)
    ("", ""),
    ("SELECT '###'", "SELECT '"),  # documented: the cut does not look inside literals (none in the gold SQL)
])
def test_sql_extraction_is_the_same_rule_for_every_pass(text, sql):
    assert extract_sql(text) == sql


def test_scores_from_predictions_keeps_correct_and_valid_apart():
    """On the tiny model every row is wrong and invalid, so the pipeline cannot tell the two flags apart; this can."""
    from t2s import baseline

    preds = [{"id": 1, "sql_task_type": "a", "prediction": "x", "correct": 1, "valid": 1, "excluded": None},
             {"id": 2, "sql_task_type": "a", "prediction": "x", "correct": 0, "valid": 1, "excluded": None},
             {"id": 3, "sql_task_type": "b", "prediction": "x", "correct": 0, "valid": 1, "excluded": None},
             {"id": 4, "sql_task_type": "b", "prediction": "x", "correct": None, "valid": None, "excluded": "timeout"}]
    s = baseline.scores_from_predictions(preds, seed=0)
    assert (s["n"], s["n_total"], s["n_excluded"]) == (3, 4, 1)
    assert s["exec_acc"] == pytest.approx(100 / 3) and s["valid_sql_rate"] == 100.0
    assert s["by_type"] == {"a": {"n": 2, "exec_acc": 50.0, "valid_sql_rate": 100.0},
                            "b": {"n": 1, "exec_acc": 0.0, "valid_sql_rate": 100.0}}
    assert s["exec_acc_ci"][0] <= s["exec_acc"] <= s["exec_acc_ci"][1]
