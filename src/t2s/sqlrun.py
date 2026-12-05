"""Run SQL from the dataset or from a model in a sandboxed, in-memory SQLite database.

Model output is untrusted. Every connection made here:
- lives in memory only;
- denies ATTACH and DETACH (ATTACH, and VACUUM INTO which goes through it, would create files);
- aborts once a database has used a fixed budget of SQLite VM steps (a recursive CTE can run forever);
  the budget covers everything done for one row: context, SQL and the end-state read;
- caps the size of any string or blob, so one statement cannot allocate gigabytes.
"""

from __future__ import annotations

import re
import sqlite3

# Progress handler granularity and budget, in SQLite VM instructions. Deterministic, unlike a wall clock.
_STEP = 1_000
MAX_VM_STEPS = 20_000_000
MAX_LENGTH = 1_000_000  # bytes, for any one string or blob value
_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*|\s*```\s*$")


class SqlError(Exception):
    """The SQL did not run (syntax, missing table, denied action, budget exceeded, ...)."""


def _authorizer(action: int, *_args: object) -> int:
    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(":memory:", isolation_level=None)
    con.set_authorizer(_authorizer)
    calls = [0]

    def progress() -> int:
        calls[0] += 1
        return 1 if calls[0] * _STEP > MAX_VM_STEPS else 0

    con.set_progress_handler(progress, _STEP)
    con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_LENGTH)
    con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    return con


def clean(sql: str) -> str:
    """Strip whitespace and a surrounding markdown code fence."""
    return _FENCE.sub("", sql or "").strip()


def split_statements(sql: str) -> list[str]:
    """Split on semicolons that end a complete statement (a ';' inside a string literal does not)."""
    out: list[str] = []
    buf = ""
    for piece in sql.split(";"):
        buf = f"{buf};{piece}" if buf else piece
        if sqlite3.complete_statement(buf + ";"):
            if buf.strip():
                out.append(buf.strip())
            buf = ""
    if buf.strip():
        out.append(buf.strip())  # an incomplete tail is kept so that it fails loudly
    return out


def database(context: str) -> sqlite3.Connection:
    """A fresh sandboxed database with the row's schema and data. Raises SqlError if the context fails."""
    con = connect()
    try:
        con.executescript(context or "")
    except (sqlite3.Error, ValueError) as exc:
        con.close()
        raise SqlError(f"context failed: {exc}") from exc
    return con


def run(con: sqlite3.Connection, sql: str) -> list[tuple]:
    """Run every statement; return the rows of the last one. Raises SqlError on any failure or empty SQL."""
    statements = split_statements(clean(sql))
    if not statements:
        raise SqlError("empty SQL")
    rows: list[tuple] = []
    try:
        for stmt in statements:
            rows = con.execute(stmt).fetchall()
    except (sqlite3.Error, ValueError, OverflowError) as exc:
        raise SqlError(str(exc)) from exc
    return rows


def compiles(con: sqlite3.Connection, sql: str) -> bool:
    """True if every statement compiles (is prepared by SQLite) against the schema as the statements before it
    left it. Each statement is compiled with EXPLAIN first; only then is it run (sandboxed, on this throwaway
    database) so the next one sees its schema changes. A runtime error after a clean compile, such as a
    constraint violation, does not make the SQL invalid."""
    statements = split_statements(clean(sql))
    if not statements:
        return False
    for i, stmt in enumerate(statements):
        try:
            con.execute("EXPLAIN " + stmt).fetchall()
        except (sqlite3.Error, ValueError, OverflowError):
            return False
        if i < len(statements) - 1:
            try:
                con.execute(stmt).fetchall()
            except (sqlite3.Error, ValueError, OverflowError):
                pass
    return True


def state(con: sqlite3.Connection) -> dict:
    """The database's end state, for comparing data- and schema-changing SQL: every schema object (type, name,
    table; names lower-cased as SQLite treats them), and for every table and view its column names and its
    rows (sorted). Object definitions are not compared as text, so equivalent wording matches."""
    try:
        objects = sorted((t, n.lower(), (tbl or "").lower()) for t, n, tbl in con.execute(
            "SELECT type, name, tbl_name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
    except sqlite3.Error as exc:
        raise SqlError(f"cannot read the schema: {exc}") from exc
    contents: dict[str, object] = {}
    for t, n, _ in objects:
        if t in ("table", "view"):
            quoted = n.replace('"', '""')
            try:
                cols = [r[0].lower() for r in con.execute("SELECT name FROM pragma_table_info(?)", (n,))]
                contents[n] = (cols, sorted(con.execute(f'SELECT * FROM "{quoted}"').fetchall(), key=repr))
            except sqlite3.Error:
                contents[n] = "unreadable"  # e.g. a view over a table that no longer exists
    return {"objects": objects, "contents": contents}
