"""Eval stub: execution accuracy and valid-SQL rate (D-2, prereg), plus greedy generation for a model.

Execution accuracy (D-4): the predicted and the gold SQL each run on their own fresh, sandboxed copy of the
row's database. A prediction is correct when
  - the rows returned by its last statement equal the gold's (as a multiset, or in order when the gold SQL
    has ORDER BY; floats rounded to 6 places; column names ignored), and
  - the database contents afterwards equal the gold's, so data-changing gold SQL is scored too.
Valid SQL (D-4): every statement of the output compiles against the row's schema. Nothing is run.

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
EVALKIT_VERSION = "t2s-eval-2"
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
    excluded: dict = field(default_factory=dict)  # row id -> reason ("timeout" | "error")
    n_total: int = 0


@dataclass
class Gold:
    ordered: bool
    outcome: tuple | None  # (rows, end state); None when excluded
    reason: str | None  # None, "timeout" (a sandbox time or step limit) or "error"
    ms: float  # wall time of the gold run (context, gold SQL, end-state read)


def _norm(value: object) -> object:
    return round(value, 6) if isinstance(value, float) else value


def _rows(rows: list[tuple], ordered: bool) -> list:
    normed = [tuple(_norm(v) for v in r) for r in rows]
    return normed if ordered else sorted(normed, key=repr)


def _outcome(context: str, sql: str, ordered: bool) -> tuple[list, dict] | None:
    try:
        con = sqlrun.database(context)
    except sqlrun.SqlError:
        return None
    try:
        rows = sqlrun.run(con, sql)
        return _rows(rows, ordered), sqlrun.state(con)
    except sqlrun.SqlError:
        return None
    finally:
        con.close()


def gold_is_ordered(gold: str) -> bool:
    """True when the gold SQL has an ORDER BY in its code (not in a comment, string or quoted name)."""
    return bool(_ORDER_BY.search(_NOT_CODE.sub(" ", gold)))


def gold_outcome(row: dict) -> Gold:
    ordered = gold_is_ordered(row["sql"])
    start = time.perf_counter()
    try:
        con = sqlrun.database(row["sql_context"])
    except sqlrun.SqlError as exc:
        return Gold(ordered, None, _reason(exc), 1000 * (time.perf_counter() - start))
    try:
        rows = sqlrun.run(con, row["sql"])
        outcome, reason = (_rows(rows, ordered), sqlrun.state(con)), None
    except sqlrun.SqlError as exc:
        outcome, reason = None, _reason(exc)
    finally:
        con.close()
    return Gold(ordered, outcome, reason, 1000 * (time.perf_counter() - start))


def _reason(exc: Exception) -> str:
    return "timeout" if "interrupt" in str(exc).lower() else "error"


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
        "over_1s": sum(1 for m in ms if m > 1000), "over_half_limit": sum(1 for m in ms if m > 500 * sqlrun.WALL_SECONDS),
    }


def execution_match(context: str, gold: str, predicted: str) -> bool:
    ordered = gold_is_ordered(gold)
    want = _outcome(context, gold, ordered)
    if want is None:
        raise ValueError("gold SQL does not execute; the eval set should have been filtered")
    got = _outcome(context, predicted, ordered)
    return got is not None and got == want


def is_valid_sql(context: str, predicted: str) -> bool:
    try:
        con = sqlrun.database(context)
    except sqlrun.SqlError:
        return False
    try:
        return sqlrun.compiles(con, predicted)
    finally:
        con.close()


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
    excluded = {}
    for r, p, g in zip(rows, predictions, gold, strict=True):
        if g.reason:
            excluded[r.get("id")] = g.reason
            correct.append(None)
            valid.append(None)
            continue
        got = _outcome(r["sql_context"], p, g.ordered)
        correct.append(int(got is not None and got == g.outcome))
        valid.append(int(is_valid_sql(r["sql_context"], p)))
    kept_c = [c for c in correct if c is not None]
    kept_v = [v for v in valid if v is not None]
    n = len(kept_c)
    return Score(n=n, exec_acc=100.0 * sum(kept_c) / n if n else 0.0,
                 valid_sql_rate=100.0 * sum(kept_v) / n if n else 0.0, correct=correct, valid=valid,
                 excluded=excluded, n_total=len(rows))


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
