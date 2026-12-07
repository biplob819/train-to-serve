"""Eval stub: execution accuracy and valid-SQL rate (D-2, prereg), plus greedy generation for a model.

Execution accuracy (D-4): the predicted and the gold SQL each run on their own fresh, sandboxed copy of the
row's database. A prediction is correct when
  - the rows returned by its last statement equal the gold's (as a multiset, or in order when the gold SQL
    has ORDER BY; floats rounded to 6 places; column names ignored), and
  - the database contents afterwards equal the gold's, so data-changing gold SQL is scored too (floats rounded to
    6 places there as well).
Valid SQL (D-4): every statement of the output compiles against the row's schema, each compile with its own fresh
budget.

N2.1 review 2 (L-15): every scored row records `pred_error`, how its execution (`exec`) and its validity check
(`valid`) ended: `none`, `error`, `timeout` or `limit` (sqlrun.classify).

N2.1: each row's gold outcome is computed once (`gold_outcomes`) and shared by every model scored on it. A gold that
fails or hits the sandbox limits at eval time (another SQLite build, a slower CPU) is a recorded exclusion with its
reason, the same rows for every model, never a crash. Generation lives in t2s.generate.
"""

from __future__ import annotations

import re
import statistics
import time
from dataclasses import dataclass, field

from t2s import sqlrun

# Written to quality.evalkit_version. 2 (N2.1): FK and CHECK constraints in the end state; failed gold excluded.
# 3 (N2.1 review 2): per-row pred_error; end-state floats rounded; each compile in the validity check has its own budget.
EVALKIT_VERSION = "t2s-eval-3"
_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)
# Comments, string literals and quoted identifiers, removed before looking for ORDER BY.
_NOT_CODE = re.compile(r"--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]", re.DOTALL)


@dataclass
class Score:
    n: int  # rows scored (excluded rows left out)
    exec_acc: float  # 0-100, over the scored rows
    valid_sql_rate: float  # 0-100, over the scored rows
    correct: list[int | None]  # per input row; None where the row is excluded
    valid: list[int | None]
    excluded: dict = field(default_factory=dict)  # row id -> reason ("timeout" | "limit" | "error")
    n_total: int = 0
    pred_error: list[dict | None] = field(default_factory=list)  # per input row {"exec": kind, "valid": kind}


@dataclass
class Gold:
    ordered: bool
    outcome: tuple | None  # (rows, end state); None when excluded
    reason: str | None  # None, "timeout" (the wall clock), "limit" (a sandbox cap such as the VM steps) or "error"
    ms: float  # wall time of the gold run (context, gold SQL, end-state read)


def _rows(rows: list[tuple], ordered: bool) -> list:
    normed = sqlrun.norm_rows(rows)
    return normed if ordered else sorted(normed, key=repr)


def run_prediction(context: str, sql: str, ordered: bool) -> tuple[tuple[list, dict] | None, str]:
    """(rows of the last statement and the end state, or None) and how the run ended: `none`, `error`, `timeout` or
    `limit`."""
    try:
        con = sqlrun.database(context)
    except sqlrun.SqlError as exc:
        return None, exc.kind
    try:
        rows = sqlrun.run(con, sql)
        return (_rows(rows, ordered), sqlrun.state(con)), "none"
    except sqlrun.SqlError as exc:
        return None, exc.kind
    finally:
        con.close()


def _outcome(context: str, sql: str, ordered: bool) -> tuple[list, dict] | None:
    return run_prediction(context, sql, ordered)[0]


def gold_is_ordered(gold: str) -> bool:
    """True when the gold SQL has an ORDER BY in its code (not in a comment, string or quoted name)."""
    return bool(_ORDER_BY.search(_NOT_CODE.sub(" ", gold)))


def gold_outcome(row: dict) -> Gold:
    ordered = gold_is_ordered(row["sql"])
    start = time.perf_counter()
    outcome, kind = run_prediction(row["sql_context"], row["sql"], ordered)
    return Gold(ordered, outcome, None if kind == "none" else kind, 1000 * (time.perf_counter() - start))


def gold_outcomes(rows: list[dict]) -> list[Gold]:
    return [gold_outcome(r) for r in rows]


def gold_report(rows: list[dict], gold: list[Gold]) -> dict:
    """Exclusions and the gold timing distribution on this machine (an N1.1 open item: the 2 s limit depends on the
    CPU)."""
    ms = sorted(g.ms for g in gold)

    def q(p: float) -> float:
        return round(ms[min(len(ms) - 1, int(p * len(ms)))], 3)

    return {
        "sqlite_version": sqlrun.sqlite3.sqlite_version, "n": len(rows),
        "n_excluded": sum(1 for g in gold if g.reason), "wall_limit_s": sqlrun.WALL_SECONDS,
        "excluded": {str(r["id"]): g.reason for r, g in zip(rows, gold, strict=True) if g.reason},
        "timing_ms": {"n": len(ms), "mean": round(statistics.fmean(ms), 3) if ms else None,
                      "p50": q(0.50), "p90": q(0.90), "p99": q(0.99), "max": round(ms[-1], 3)} if ms else {"n": 0},
        "over_1s": sum(1 for m in ms if m > 1000),
    }


def execution_match(context: str, gold: str, predicted: str) -> bool:
    ordered = gold_is_ordered(gold)
    want = _outcome(context, gold, ordered)
    if want is None:
        raise ValueError("gold SQL does not execute; the eval set should have been filtered")
    got = _outcome(context, predicted, ordered)
    return got is not None and got == want


def validity(context: str, predicted: str) -> str:
    """How the validity check ended (sqlrun.compile_check): `none` means valid. It runs on its own fresh database,
    apart from the execution check, and every compile in it has its own budget."""
    try:
        con = sqlrun.database(context)
    except sqlrun.SqlError as exc:
        return exc.kind
    try:
        return sqlrun.compile_check(con, predicted)
    finally:
        con.close()


def is_valid_sql(context: str, predicted: str) -> bool:
    return validity(context, predicted) == "none"


def score(rows: list[dict], predictions: list[str], gold: list[Gold] | None = None) -> Score:
    """Score predictions against the rows' gold. Pass `gold` (from gold_outcomes) to share one set of gold outcomes,
    and so one set of exclusions, between models."""
    if len(rows) != len(predictions):
        raise ValueError(f"{len(rows)} rows but {len(predictions)} predictions")
    if not rows:
        raise ValueError("nothing to score")
    gold = gold_outcomes(rows) if gold is None else gold
    if len(gold) != len(rows):
        raise ValueError("gold outcomes must cover the same rows")
    correct: list[int | None] = []
    valid: list[int | None] = []
    errors: list[dict | None] = []
    excluded = {}
    for r, p, g in zip(rows, predictions, gold, strict=True):
        if g.reason:
            excluded[r.get("id")] = g.reason
            correct.append(None)
            valid.append(None)
            errors.append(None)
            continue
        got, ran = run_prediction(r["sql_context"], p, g.ordered)
        checked = validity(r["sql_context"], p)
        correct.append(int(got is not None and got == g.outcome))
        valid.append(int(checked == "none"))
        errors.append({"exec": ran, "valid": checked})
    kept_c = [c for c in correct if c is not None]
    kept_v = [v for v in valid if v is not None]
    n = len(kept_c)
    return Score(n=n, exec_acc=100.0 * sum(kept_c) / n if n else 0.0,
                 valid_sql_rate=100.0 * sum(kept_v) / n if n else 0.0, correct=correct, valid=valid,
                 excluded=excluded, n_total=len(rows), pred_error=errors)


def by_type(rows: list[dict], s: Score) -> dict:
    """Execution accuracy and valid-SQL rate per `sql_task_type`, over the scored rows (D-6: reported by type)."""
    groups: dict[str, list[tuple[int, int]]] = {}
    for r, c, v in zip(rows, s.correct, s.valid, strict=True):
        if c is not None:
            groups.setdefault(r.get("sql_task_type", "unknown"), []).append((c, v))
    return {t: {"n": len(g), "exec_acc": 100.0 * sum(c for c, _ in g) / len(g),
                "valid_sql_rate": 100.0 * sum(v for _, v in g) / len(g)} for t, g in sorted(groups.items())}


def generate_predictions(model, tok, rows: list[dict], cfg: dict) -> list[str]:
    """Greedy predictions for rows with the fixed template (one row at a time; the N1.1 smoke path)."""
    from t2s import generate

    prompts = generate.build_prompts(rows, cfg, tok, "raw")
    texts = generate.hf_generate(model, tok, prompts, int(cfg["eval"]["max_new_tokens"]), batch_size=1)
    return [generate.extract_sql(t) for t in texts]
