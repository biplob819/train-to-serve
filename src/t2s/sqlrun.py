"""Run SQL from the dataset or from a model in a sandboxed, in-memory SQLite database.

Model output is untrusted. It may read and write the row's own in-memory database and nothing else:
- an allow-list authorizer: plain reads, writes and schema changes on `main` only. No ATTACH/DETACH (or VACUUM INTO),
  no pragmas, no temp schema, no virtual tables, no load_extension or other file functions;
- the attached-database limit is 0, as a second wall against ATTACH;
- time: a wall-clock deadline per database (progress handler plus a timer that calls interrupt()) and a budget of
  SQLite VM steps; one VM step is kept cheap by capping values at 100 KB and LIKE/GLOB patterns at 1,000 bytes.
  The validity check (`compile_check`) gives each statement's compile, and each run of an earlier statement, its own
  fresh budget (`Sandbox.rearm`), so no compile depends on wall-clock time another statement used (N2.1 review 2);
- memory: at most MAX_PAGES database pages, temp storage in memory, a process-wide SQLite heap limit, and caps on
  the rows and bytes fetched from any statement.
The pragmas that set these limits run before the authorizer is installed, and the authorizer then refuses every
pragma, so predicted SQL cannot undo them.

Every failure is classified (`classify`, the per-row `pred_error` of N2.1): `timeout` (the wall-clock deadline),
`limit` (the VM step budget, pages, heap, value length, LIKE pattern, rows or bytes fetched) or `error` (anything
else: syntax, a missing table or column, a denied action, a constraint).
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time

MAX_VM_STEPS = 20_000_000
WALL_SECONDS = 2.0  # per database: context, predicted SQL and the end-state read together
MAX_LENGTH = 100_000  # bytes, for any one string or blob value
MAX_LIKE_PATTERN = 1_000  # bytes; LIKE/GLOB cost grows with value length x pattern length
MAX_PAGES = 2_500  # x 4 KiB pages: about 10 MB per database
HEAP_LIMIT = 128 * 2**20  # bytes; process-wide (sqlite3_hard_heap_limit64), set on every new sandbox
MAX_ROWS = 50_000  # fetched from any one statement
MAX_FETCH_BYTES = 16 * 2**20  # fetched from any one statement
_PROGRESS_EVERY = 100  # VM instructions between progress-handler calls
PRED_ERRORS = ("none", "error", "timeout", "limit")  # how a run or a compile check ended
# SQLite messages for a resource cap (pages, heap, value length, LIKE pattern) and t2s's own fetch cap.
LIMIT_MESSAGES = ("database or disk is full", "out of memory", "string or blob too big", "too complex",
                  "result too large")

_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*|\s*```\s*$")
_ALLOWED = {
    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
    sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_VIEW,
    sqlite3.SQLITE_CREATE_TRIGGER, sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_VIEW,
    sqlite3.SQLITE_DROP_TRIGGER, sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_REINDEX, sqlite3.SQLITE_ANALYZE,
    sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE, sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT,
}
_DENIED_FUNCTIONS = {"load_extension", "fts3_tokenizer", "readfile", "writefile", "edit"}
# Read-only schema pragmas, allowed only while this module reads the end state (never for predicted SQL).
_STATE_PRAGMAS = {"table_xinfo", "index_list", "index_xinfo", "foreign_key_list"}


class SqlError(Exception):
    """The SQL did not run (syntax, missing table, denied action, a limit hit, ...). `kind` is `error`, `timeout`
    or `limit` (see classify)."""

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind


class Sandbox(sqlite3.Connection):
    """A connection that carries its own deadline, step count and trust flag."""

    trusted = False
    deadline = 0.0
    steps = 0
    stop_reason: str | None = None  # "timeout" or "limit" once the progress handler or the timer stopped a statement
    timer: threading.Timer | None = None
    generation = 0  # which budget a timer belongs to: a stale timer never interrupts a rearmed connection

    def rearm(self, wall_seconds: float | None = None) -> None:
        """A fresh budget from now: the deadline, the VM step count and the interrupt timer all start again."""
        wall = WALL_SECONDS if wall_seconds is None else wall_seconds
        if self.timer is not None:
            self.timer.cancel()
        self.generation += 1
        self.steps, self.stop_reason = 0, None
        self.deadline = time.monotonic() + wall
        self.timer = threading.Timer(wall, _interrupt, (self, self.generation))
        self.timer.daemon = True
        self.timer.start()

    def close(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
        super().close()


def _authorizer(con: Sandbox):
    def check(action: int, arg1: str | None, arg2: str | None, db: str | None, _source: str | None) -> int:
        if db == "temp":
            # ALTER TABLE reads and rewrites the temp schema table (for temp triggers on the table). It stays empty,
            # because nothing temp can be created, and user SQL cannot write it without writable_schema (a pragma).
            ok = action in (sqlite3.SQLITE_READ, sqlite3.SQLITE_UPDATE) and arg1 == "sqlite_temp_master"
            return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_PRAGMA:
            return sqlite3.SQLITE_OK if con.trusted and (arg1 or "").lower() in _STATE_PRAGMAS else sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY

    return check


def connect(wall_seconds: float | None = None) -> Sandbox:
    con = sqlite3.connect(":memory:", isolation_level=None, factory=Sandbox, check_same_thread=False)
    for pragma in (f"hard_heap_limit = {HEAP_LIMIT}", f"max_page_count = {MAX_PAGES}", "temp_store = MEMORY",
                   "trusted_schema = OFF", "cache_size = -2000"):
        con.execute(f"PRAGMA {pragma}").fetchall()
    con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_LENGTH)
    con.setlimit(sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH, MAX_LIKE_PATTERN)
    con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)

    def progress() -> int:
        con.steps += _PROGRESS_EVERY
        if con.steps > MAX_VM_STEPS:
            con.stop_reason = con.stop_reason or "limit"
            return 1
        if time.monotonic() > con.deadline:
            con.stop_reason = con.stop_reason or "timeout"
            return 1
        return 0

    con.set_progress_handler(progress, _PROGRESS_EVERY)
    con.rearm(wall_seconds)
    con.set_authorizer(_authorizer(con))
    return con


def _interrupt(con: Sandbox, generation: int) -> None:
    if generation != con.generation:
        return  # a budget that was replaced
    con.stop_reason = con.stop_reason or "timeout"
    try:
        con.interrupt()
    except sqlite3.ProgrammingError:
        pass  # already closed


def classify(con: Sandbox, exc: BaseException) -> str:
    """`timeout`, `limit` or `error` for a failure on this connection."""
    if isinstance(exc, SqlError) and exc.kind != "error":
        return exc.kind
    msg = str(exc).lower()
    if "interrupt" in msg:
        return getattr(con, "stop_reason", None) or "timeout"
    if isinstance(exc, MemoryError) or any(m in msg for m in LIMIT_MESSAGES):
        return "limit"
    return "error"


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


def database(context: str) -> Sandbox:
    """A fresh sandboxed database with the row's schema and data. Raises SqlError if the context fails."""
    con = connect()
    try:
        con.executescript(context or "")
    except (sqlite3.Error, ValueError, OverflowError, MemoryError) as exc:
        kind = classify(con, exc)
        con.close()
        raise SqlError(f"context failed: {exc}", kind) from exc
    return con


def _fetch(cur: sqlite3.Cursor) -> list[tuple]:
    rows: list[tuple] = []
    size = 0
    while batch := cur.fetchmany(50):
        rows.extend(batch)
        size += sum(len(v) if isinstance(v, str | bytes) else 8 for r in batch for v in r)
        if len(rows) > MAX_ROWS or size > MAX_FETCH_BYTES:
            raise SqlError(f"result too large (>{MAX_ROWS} rows or >{MAX_FETCH_BYTES} bytes)", "limit")
    return rows


def execute(con: sqlite3.Connection, sql: str) -> tuple[list[tuple], bool]:
    """Run every statement. Returns (rows of the last statement, whether the last statement is a query, i.e.
    returns a result set even if empty). Raises SqlError on any failure, limit or empty SQL."""
    statements = split_statements(clean(sql))
    if not statements:
        raise SqlError("empty SQL")
    rows: list[tuple] = []
    is_query = False
    try:
        for stmt in statements:
            cur = con.execute(stmt)
            is_query = cur.description is not None
            rows = _fetch(cur)
    except (sqlite3.Error, ValueError, OverflowError, MemoryError) as exc:
        raise SqlError(str(exc), classify(con, exc)) from exc
    return rows, is_query


def run(con: sqlite3.Connection, sql: str) -> list[tuple]:
    """Run every statement; return the rows of the last one."""
    return execute(con, sql)[0]


def compile_check(con: Sandbox, sql: str) -> str:
    """How the validity check ended: `none` when every statement compiles (is prepared by SQLite) against the schema
    as the statements before it left it; `error` when one does not (or there is no SQL); `timeout` or `limit` when a
    compile was stopped by its budget. Each statement is compiled with EXPLAIN first; only then is it run (sandboxed,
    on this throwaway database) so the next one sees its schema changes. Every statement (its compile and, for an
    earlier statement, its run) gets its own fresh budget (rearm), so the time the context or an earlier statement
    used is never left over against a later compile. A runtime failure of an earlier statement (a constraint, or its own budget) leaves the schema as it
    was before it, and does not make the SQL invalid."""
    statements = split_statements(clean(sql))
    if not statements:
        return "error"
    for i, stmt in enumerate(statements):
        con.rearm()
        try:
            con.execute("EXPLAIN " + stmt).fetchall()
        except (sqlite3.Error, ValueError, OverflowError, MemoryError) as exc:
            return classify(con, exc)
        if i < len(statements) - 1:
            try:
                _fetch(con.execute(stmt))
            except (sqlite3.Error, ValueError, OverflowError, MemoryError, SqlError):
                pass
    return "none"


def compiles(con: Sandbox, sql: str) -> bool:
    """True if every statement compiles (compile_check is `none`)."""
    return compile_check(con, sql) == "none"


def norm_value(value: object) -> object:
    """Floats rounded to 6 places, in result rows and in the end state alike (D-4)."""
    return round(value, 6) if isinstance(value, float) else value


def norm_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(norm_value(v) for v in r) for r in rows]


_LITERAL = re.compile(r"'(?:[^']|'')*'")


def normalise_sql(sql: str | None) -> str:
    """Schema SQL compared without case, spacing or IF NOT EXISTS differences; string literals kept as written."""
    if not sql:
        return ""
    parts = []
    last = 0
    for m in _LITERAL.finditer(sql):
        parts.append(sql[last:m.start()].lower())
        parts.append(m.group())
        last = m.end()
    parts.append(sql[last:].lower())
    text = re.sub(r"\s+", " ", "".join(parts)).strip().rstrip(";").strip()
    text = re.sub(r"\s*([(),;=<>])\s*", r"\1", text)
    return re.sub(r"\bif not exists\b ?", "", text)


def affinity(declared: str | None) -> str:
    """SQLite's column affinity for a declared type (https://www.sqlite.org/datatype3.html, section 3.1)."""
    t = (declared or "").upper()
    if "INT" in t:
        return "INTEGER"
    if any(k in t for k in ("CHAR", "CLOB", "TEXT")):
        return "TEXT"
    if "BLOB" in t or not t:
        return "BLOB"
    if any(k in t for k in ("REAL", "FLOA", "DOUB")):
        return "REAL"
    return "NUMERIC"


def state(con: Sandbox) -> dict:
    """The database's end state, for comparing data- and schema-changing SQL.

    - every schema object (type, name, table; names lower-cased as SQLite treats them);
    - tables: each column's name, affinity, NOT NULL, default and primary-key position, their indexes (unique,
      partial, key columns with order and collation), their foreign keys (target table and columns, ON UPDATE /
      ON DELETE, MATCH), their CHECK constraints (normalised expressions, N2.1), and their rows (sorted, floats
      rounded to 6 places as in result rows);
    - views: column names and rows (floats rounded the same way); explicit indexes and triggers: their SQL, normalised.
    Views are compared by what they return, not by their wording. An object that cannot be read because of an
    error (a view over a dropped table) is "unreadable"; the deadline or a cap hit while reading it raises SqlError
    with kind `timeout` or `limit` instead, so the run is classified like any other stopped run.
    """
    con.trusted = True
    try:
        try:
            objects = sorted((t, n.lower(), (tbl or "").lower(), sql) for t, n, tbl, sql in con.execute(
                "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
        except sqlite3.Error as exc:
            raise SqlError(f"cannot read the schema: {exc}", classify(con, exc)) from exc
        out: dict[str, object] = {"objects": [o[:3] for o in objects]}
        for t, n, _, sql in objects:
            try:
                out[f"{t}:{n}"] = _describe(con, t, n, sql)
            except (sqlite3.Error, SqlError) as exc:
                kind = classify(con, exc)
                if kind != "error":  # the deadline or a cap hit while reading the end state: that run was stopped
                    raise SqlError(f"reading the end state of {t} {n} hit a {kind}: {exc}", kind) from exc
                out[f"{t}:{n}"] = "unreadable"  # e.g. a view over a table that no longer exists
        return out
    finally:
        con.trusted = False


_CHECK_SKIP = re.compile(r"--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]", re.DOTALL)
_CHECK_KEYWORD = re.compile(r"\bcheck\s*\(", re.IGNORECASE)


def check_constraints(sql: str | None) -> list[str]:
    """The CHECK constraints of a CREATE TABLE statement, column- or table-level, as a sorted list of normalised
    expressions (constraint names ignored). The keyword is found only in code, not in literals or comments."""
    if not sql:
        return []
    code = _CHECK_SKIP.sub(lambda m: " " * len(m.group()), sql)  # same offsets, literals blanked for the search
    out = []
    for m in _CHECK_KEYWORD.finditer(code):
        depth, start = 0, m.end() - 1
        for i in range(start, len(code)):
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
                if depth == 0:
                    out.append(normalise_sql(sql[start + 1:i]))
                    break
    return sorted(out)


def _describe(con: Sandbox, kind: str, name: str, sql: str | None) -> object:
    quoted = name.replace('"', '""')
    if kind == "table":
        cols = [(r[1].lower(), affinity(r[2]), r[3], normalise_sql(r[4]), r[5])
                for r in con.execute("SELECT * FROM pragma_table_xinfo(?)", (name,))]
        indexes = []
        for _, idx, unique, origin, partial in con.execute("SELECT * FROM pragma_index_list(?)", (name,)):
            keys = [((r[2] or "").lower(), r[3], (r[4] or "").lower())
                    for r in con.execute("SELECT * FROM pragma_index_xinfo(?)", (idx,)) if r[5]]
            indexes.append((unique, origin, partial, keys))
        fks: dict[int, list] = {}
        for fid, seq, target, frm, to, on_update, on_delete, match in con.execute(
                "SELECT * FROM pragma_foreign_key_list(?)", (name,)):
            fks.setdefault(fid, []).append((seq, (target or "").lower(), (frm or "").lower(), (to or "").lower(),
                                            on_update, on_delete, match))
        foreign = sorted((tuple(sorted(v)) for v in fks.values()), key=repr)
        rows = sorted(norm_rows(_fetch(con.execute(f'SELECT * FROM "{quoted}"'))), key=repr)
        return cols, sorted(indexes, key=repr), foreign, check_constraints(sql), rows
    if kind == "view":
        cur = con.execute(f'SELECT * FROM "{quoted}"')
        return [d[0].lower() for d in cur.description], sorted(norm_rows(_fetch(cur)), key=repr)
    return normalise_sql(sql)
