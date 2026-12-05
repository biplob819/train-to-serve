"""Eval stub: execution accuracy and valid-SQL rate (D-2, prereg), plus greedy generation for a model.

Execution accuracy (D-4): the predicted and the gold SQL each run on their own fresh, sandboxed copy of the
row's database. A prediction is correct when
  - the rows returned by its last statement equal the gold's (as a multiset, or in order when the gold SQL
    has ORDER BY; floats rounded to 6 places; column names ignored), and
  - the database contents afterwards equal the gold's, so data-changing gold SQL is scored too.
Valid SQL (D-4): every statement of the output compiles against the row's schema. Nothing is run.

The real EvalKit wrapper replaces generation and batching at N2.1; the scoring rules stay.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from t2s import sqlrun

# Written to quality.evalkit_version. The stub stands in until the EvalKit wrapper (N2.1 / N5.1) replaces it.
EVALKIT_VERSION = "t2s-evalstub-1"
_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)
# Comments, string literals and quoted identifiers, removed before looking for ORDER BY.
_NOT_CODE = re.compile(r"--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]", re.DOTALL)


@dataclass
class Score:
    n: int
    exec_acc: float  # 0-100
    valid_sql_rate: float  # 0-100
    correct: list[int]
    valid: list[int]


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


def score(rows: list[dict], predictions: list[str]) -> Score:
    if len(rows) != len(predictions):
        raise ValueError(f"{len(rows)} rows but {len(predictions)} predictions")
    if not rows:
        raise ValueError("nothing to score")
    correct = [int(execution_match(r["sql_context"], r["sql"], p)) for r, p in zip(rows, predictions, strict=True)]
    valid = [int(is_valid_sql(r["sql_context"], p)) for r, p in zip(rows, predictions, strict=True)]
    n = len(rows)
    return Score(n=n, exec_acc=100.0 * sum(correct) / n, valid_sql_rate=100.0 * sum(valid) / n,
                 correct=correct, valid=valid)


def generate_predictions(model, tok, rows: list[dict], cfg: dict) -> list[str]:
    """Greedy decoding, one row at a time (the stub favours determinism over speed)."""
    import torch

    from t2s.train import format_prompt

    max_new = int(cfg["eval"]["max_new_tokens"])
    model.eval()
    preds = []
    with torch.no_grad():
        for r in rows:
            ids = tok.encode(format_prompt(r, cfg["prompt_template"]))
            inp = torch.tensor([ids], dtype=torch.long)
            out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=max_new,
                                 do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            preds.append(sqlrun.clean(tok.decode(out[0, len(ids):].tolist())))
    return preds
