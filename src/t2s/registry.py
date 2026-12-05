"""Run registry: append-only SQLite (Tech Spec §3).

Tables: train_runs, train_metrics, adapters, quality. Triggers abort every UPDATE and DELETE, so a recorded
run can only be added to, never rewritten. Every run and quality row carries the data hash, the git sha and
`simulated` (NOT NULL, no default: the writer must say). Known limit: DROP TABLE or deleting the file is not
blocked; the registry lives in git-tracked results/ once real runs exist, so history shows that.
"""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
# Bumped on any change to the tables or triggers below. 2: quality in ibench's long format, insert-key triggers.
SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS train_runs (
    run_id TEXT PRIMARY KEY, created_utc TEXT NOT NULL,
    method TEXT NOT NULL, model TEXT NOT NULL, gpus INTEGER NOT NULL, dist_backend TEXT NOT NULL,
    seq_len INTEGER NOT NULL, micro_batch INTEGER NOT NULL, grad_accum INTEGER NOT NULL, lr REAL NOT NULL,
    seed INTEGER NOT NULL,
    data_hash TEXT NOT NULL CHECK (length(data_hash) = 64),
    config_hash TEXT NOT NULL CHECK (length(config_hash) = 64),
    git_sha TEXT NOT NULL CHECK (length(git_sha) > 0),
    simulated INTEGER NOT NULL CHECK (simulated IN (0, 1)),
    config_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS train_metrics (
    run_id TEXT NOT NULL REFERENCES train_runs(run_id), step INTEGER NOT NULL, loss REAL NOT NULL,
    tokens_per_s REAL, samples_per_s REAL, mem_alloc_mb_per_gpu REAL, wall_s REAL NOT NULL,
    PRIMARY KEY (run_id, step)
);
CREATE TABLE IF NOT EXISTS adapters (
    adapter_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES train_runs(run_id), step INTEGER NOT NULL,
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64), size_mb REAL NOT NULL, path TEXT NOT NULL,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quality (
    quality_id INTEGER PRIMARY KEY AUTOINCREMENT, created_utc TEXT NOT NULL,
    adapter_id TEXT NOT NULL, run_id TEXT,
    model TEXT NOT NULL, precision TEXT NOT NULL, eval_set TEXT NOT NULL,
    metric TEXT NOT NULL CHECK (metric IN ('exec_acc', 'valid_sql_rate')),
    score REAL NOT NULL CHECK (score BETWEEN 0 AND 100),
    ci_low REAL CHECK (ci_low IS NULL OR ci_low <= score),
    ci_high REAL CHECK (ci_high IS NULL OR ci_high >= score),
    evalkit_version TEXT NOT NULL,
    data_hash TEXT NOT NULL CHECK (length(data_hash) = 64), n INTEGER NOT NULL CHECK (n > 0),
    git_sha TEXT NOT NULL CHECK (length(git_sha) > 0),
    simulated INTEGER NOT NULL CHECK (simulated IN (0, 1))
);
"""
TABLES = ("train_runs", "train_metrics", "adapters", "quality")
KEYS = {"train_runs": ("run_id",), "train_metrics": ("run_id", "step"), "adapters": ("adapter_id",),
        "quality": ("quality_id",)}
# UPDATE and DELETE abort. INSERT aborts when the key already exists, which stops INSERT OR REPLACE / REPLACE (their
# implicit delete does not fire delete triggers) and UPSERT before they can rewrite a row.
APPEND_ONLY = "".join(
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_update BEFORE UPDATE ON {t} "
    f"BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END;\n"
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_delete BEFORE DELETE ON {t} "
    f"BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END;\n"
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_rewrite BEFORE INSERT ON {t} "
    f"WHEN EXISTS (SELECT 1 FROM {t} WHERE {' AND '.join(f'{k} = NEW.{k}' for k in KEYS[t])}) "
    f"BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END;\n"
    for t in TABLES
)

@dataclass
class RunRecord:
    method: str
    model: str
    gpus: int
    dist_backend: str
    seq_len: int
    micro_batch: int
    grad_accum: int
    lr: float
    seed: int
    data_hash: str
    config_hash: str
    git_sha: str
    simulated: bool
    config_json: str


@dataclass
class AdapterRecord:
    run_id: str
    step: int
    sha256: str
    size_mb: float
    path: str


@dataclass
class QualityRecord:
    """One metric for one model on one eval set: ibench's QUALITY columns (schema version 1), plus adapter_id
    ("base:<model>" for the base model's row) and the provenance every row here carries."""

    adapter_id: str
    run_id: str | None
    model: str
    precision: str
    eval_set: str
    metric: str  # exec_acc | valid_sql_rate
    score: float  # 0-100
    ci_low: float | None
    ci_high: float | None
    evalkit_version: str
    data_hash: str
    n: int
    git_sha: str
    simulated: bool


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _flag(value: object) -> int:
    if not isinstance(value, bool):
        raise TypeError(f"simulated must be True or False, got {value!r}")
    return int(value)


def _check_hash(name: str, value: str) -> None:
    if not isinstance(value, str) or not _HEX64.match(value):
        raise ValueError(f"{name} must be a 64-character sha256 hex digest, got {value!r}")


class Registry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.path)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        version = self.con.execute("PRAGMA user_version").fetchone()[0]
        empty = self.con.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
        if not empty and version != SCHEMA_VERSION:
            self.con.close()
            raise ValueError(f"{self.path}: registry schema version {version}, this code writes {SCHEMA_VERSION}; "
                             "start a new registry file (rows are never migrated in place)")
        with self.con:
            self.con.executescript(SCHEMA + APPEND_ONLY)
            self.con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _insert(self, table: str, row: dict) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self.con:
            self.con.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(row.values()))

    def start_run(self, rec: RunRecord) -> str:
        _check_hash("data_hash", rec.data_hash)
        _check_hash("config_hash", rec.config_hash)
        if not rec.git_sha:
            raise ValueError("git_sha is required")
        run_id = f"{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}"
        self._insert("train_runs", {"run_id": run_id, "created_utc": _now(),
                                    **asdict(rec), "simulated": _flag(rec.simulated)})
        return run_id

    def log_metric(self, run_id: str, step: int, loss: float, wall_s: float, tokens_per_s: float | None = None,
                   samples_per_s: float | None = None, mem_alloc_mb_per_gpu: float | None = None) -> None:
        self._insert("train_metrics", {"run_id": run_id, "step": step, "loss": loss, "tokens_per_s": tokens_per_s,
                                       "samples_per_s": samples_per_s, "mem_alloc_mb_per_gpu": mem_alloc_mb_per_gpu,
                                       "wall_s": wall_s})

    def add_adapter(self, rec: AdapterRecord) -> str:
        _check_hash("sha256", rec.sha256)
        adapter_id = f"{rec.run_id}-step{rec.step}"
        self._insert("adapters", {"adapter_id": adapter_id, **asdict(rec), "created_utc": _now()})
        return adapter_id

    def add_quality(self, rec: QualityRecord) -> None:
        _check_hash("data_hash", rec.data_hash)
        self._insert("quality", {"created_utc": _now(), **asdict(rec), "simulated": _flag(rec.simulated)})

    def _all(self, sql: str, *args: object) -> list[dict]:
        return [dict(r) for r in self.con.execute(sql, args)]

    def runs(self) -> list[dict]:
        return self._all("SELECT * FROM train_runs ORDER BY created_utc, run_id")

    def get_run(self, run_id: str) -> dict:
        (row,) = self._all("SELECT * FROM train_runs WHERE run_id = ?", run_id)
        return row

    def metrics(self, run_id: str) -> list[dict]:
        return self._all("SELECT * FROM train_metrics WHERE run_id = ? ORDER BY step", run_id)

    def adapters(self, run_id: str) -> list[dict]:
        return self._all("SELECT * FROM adapters WHERE run_id = ? ORDER BY step", run_id)

    def quality(self, adapter_id: str) -> list[dict]:
        return self._all("SELECT * FROM quality WHERE adapter_id = ? ORDER BY quality_id", adapter_id)
