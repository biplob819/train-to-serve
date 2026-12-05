"""Data prep for gretelai/synthetic_text_to_sql (D-2): load, filter the eval set, seeded split, stable hash.

- The dataset's own `test` split is the eval set, filtered to rows whose `sql_context` and gold SQL both
  execute in SQLite (prereg). Its own `train` split is shuffled with a seed and split into train and val.
- The data hash is a sha256 over canonical JSON of every prepared split, so any change to the rows, the
  fields kept, the filter or the split changes it.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from t2s import sqlrun

DATASET = "gretelai/synthetic_text_to_sql"
KEEP_FIELDS = ("id", "domain", "sql_complexity", "sql_task_type", "sql_prompt", "sql_context", "sql")
SPLITS = ("train", "val", "eval")


@dataclass
class Prepared:
    splits: dict[str, list[dict]]
    data_hash: str
    manifest: dict = field(default_factory=dict)


def load_local(directory: Path) -> dict[str, list[dict]]:
    """Rows from <dir>/train.jsonl and <dir>/test.jsonl (the dataset's split names)."""
    directory = Path(directory)
    return {name: [json.loads(ln) for ln in (directory / f"{name}.jsonl").read_text().splitlines() if ln.strip()]
            for name in ("train", "test")}


def load_hf(revision: str | None = None) -> tuple[dict[str, list[dict]], str]:
    """Download the dataset from the Hugging Face Hub (network). Returns the rows and the resolved revision."""
    from datasets import load_dataset
    from huggingface_hub import HfApi

    resolved = HfApi().dataset_info(DATASET, revision=revision).sha
    ds = load_dataset(DATASET, revision=resolved)
    return {name: [dict(r) for r in ds[name]] for name in ("train", "test")}, resolved


def _keep(row: dict) -> dict:
    return {k: row[k] for k in KEEP_FIELDS}


def executes_in_sqlite(row: dict) -> bool:
    """True when the row's `sql_context` runs in a fresh SQLite database and its gold SQL then runs on it."""
    try:
        con = sqlrun.database(row.get("sql_context", ""))
    except sqlrun.SqlError:
        return False
    try:
        sqlrun.run(con, row.get("sql", ""))
        return True
    except sqlrun.SqlError:
        return False
    finally:
        con.close()


def filter_eval(rows: list[dict]) -> tuple[list[dict], list]:
    """(kept rows, ids of dropped rows), both in input order."""
    kept, dropped = [], []
    for r in rows:
        if executes_in_sqlite(r):
            kept.append(r)
        else:
            dropped.append(r["id"])
    return kept, dropped


def split_train_val(rows: list[dict], seed: int, val_size: int) -> tuple[list[dict], list[dict]]:
    """Sort by id, shuffle with random.Random(seed), take the first val_size rows as val."""
    if not 0 < val_size < len(rows):
        raise ValueError(f"val_size must be between 1 and {len(rows) - 1}, got {val_size}")
    ordered = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(ordered)
    return ordered[val_size:], ordered[:val_size]


def data_hash(splits: dict[str, list[dict]]) -> str:
    canon = json.dumps({name: splits[name] for name in SPLITS}, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def prepare(raw: dict[str, list[dict]], seed: int, val_size: int, source: str = "local",
            revision: str | None = None) -> Prepared:
    train, val = split_train_val([_keep(r) for r in raw["train"]], seed, val_size)
    kept, dropped = filter_eval([_keep(r) for r in raw["test"]])
    kept = sorted(kept, key=lambda r: r["id"])
    splits = {"train": train, "val": val, "eval": kept}
    h = data_hash(splits)
    manifest = {
        "dataset": DATASET, "source": source, "revision": revision, "seed": seed, "val_size": val_size,
        "eval_filter": "sql_context and gold SQL execute in SQLite (sandboxed, in memory)",
        "sqlite_version": sqlrun.sqlite3.sqlite_version, "fields": list(KEEP_FIELDS),
        "counts": {"train": len(train), "val": len(val), "eval": len(kept), "eval_dropped": len(dropped)},
        "eval_dropped_ids": dropped, "data_hash": h,
    }
    return Prepared(splits=splits, data_hash=h, manifest=manifest)


def write_prepared(prepared: Prepared, out: Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in prepared.splits[name]))
    (out / "manifest.json").write_text(json.dumps(prepared.manifest, indent=2, sort_keys=True) + "\n")


def read_prepared(directory: Path) -> Prepared:
    directory = Path(directory)
    splits = {name: [json.loads(ln) for ln in (directory / f"{name}.jsonl").read_text().splitlines() if ln.strip()]
              for name in SPLITS}
    manifest = json.loads((directory / "manifest.json").read_text())
    h = data_hash(splits)
    if h != manifest["data_hash"]:
        raise ValueError(f"{directory}: data hash {h} does not match the manifest {manifest['data_hash']}")
    return Prepared(splits=splits, data_hash=h, manifest=manifest)
