"""`python -m t2s <command>`: prep, train, smoke. The Makefile wraps these."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from t2s import data, evaluate, train
from t2s.registry import QualityRecord, Registry

ROOT = Path(__file__).resolve().parents[2]
TASK_CONFIG = ROOT / "configs" / "task.yaml"
SMOKE_CONFIG = ROOT / "configs" / "train" / "smoke.yaml"


def _prep(source: str, seed: int, val_size: int, revision: str | None = None) -> data.Prepared:
    if source == "hf":
        raw, resolved = data.load_hf(revision)
        return data.prepare(raw, seed=seed, val_size=val_size, source=f"hf:{data.DATASET}", revision=resolved)
    return data.prepare(data.load_local(Path(source)), seed=seed, val_size=val_size, source=f"local:{source}")


def cmd_prep(a: argparse.Namespace) -> int:
    import yaml

    d = yaml.safe_load(TASK_CONFIG.read_text())["data"]
    prepared = _prep(a.source, seed=d["seed"] if a.seed is None else a.seed,
                     val_size=d["val_size"] if a.val_size is None else a.val_size,
                     revision=a.revision or d["revision"])
    data.write_prepared(prepared, Path(a.out))
    print(json.dumps({"counts": prepared.manifest["counts"], "data_hash": prepared.data_hash}, indent=2))
    return 0


def evaluate_adapter(cfg: dict, result: train.TrainResult, prepared: data.Prepared, out: Path,
                     registry: Registry) -> evaluate.Score:
    rows = prepared.splits["eval"]
    preds = evaluate.generate_predictions(result.model, result.tok, rows, cfg)
    s = evaluate.score(rows, preds)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.jsonl").write_text("".join(
        json.dumps({"id": r["id"], "prediction": p, "correct": c, "valid": v}) + "\n"
        for r, p, c, v in zip(rows, preds, s.correct, s.valid, strict=True)))
    (out / "scores.json").write_text(json.dumps({"adapter_id": result.adapter_id, "n": s.n, "exec_acc": s.exec_acc,
                                                 "valid_sql_rate": s.valid_sql_rate,
                                                 "simulated": cfg["simulated"]}, indent=2) + "\n")
    sha = train.git_sha()
    for metric, value in (("exec_acc", s.exec_acc), ("valid_sql_rate", s.valid_sql_rate)):
        registry.add_quality(QualityRecord(
            adapter_id=result.adapter_id, run_id=result.run_id, model=cfg["model"]["name"],
            precision="fp16" if cfg["train"].get("fp16") else "fp32", eval_set=eval_set_name(prepared),
            metric=metric, score=value, ci_low=None, ci_high=None, evalkit_version=evaluate.EVALKIT_VERSION,
            data_hash=prepared.data_hash, n=s.n, git_sha=sha, simulated=cfg["simulated"]))
    return s


def eval_set_name(prepared: data.Prepared) -> str:
    return f"gretel-test-filtered@{prepared.data_hash[:12]}"


def cmd_train(a: argparse.Namespace) -> int:
    cfg = train.load_config(Path(a.config))
    prepared = data.read_prepared(Path(a.data))
    out = Path(a.out)
    with Registry(Path(a.registry) if a.registry else out / "registry.sqlite") as reg:
        result = train.train(cfg, prepared, out, reg)
        if a.eval:
            evaluate_adapter(cfg, result, prepared, out / "eval", reg)
    print(json.dumps({"run_id": result.run_id, "adapter": str(result.adapter_dir)}))
    return 0


def cmd_smoke(a: argparse.Namespace) -> int:
    """prep (local rows) -> train -> registry -> eval stub, all under --out."""
    cfg = train.load_config(Path(a.config))
    out = Path(a.out)
    prepared = _prep(a.source, seed=int(cfg["data"]["seed"]), val_size=int(cfg["data"]["val_size"]))
    data.write_prepared(prepared, out / "data")
    with Registry(out / "registry.sqlite") as reg:
        result = train.train(cfg, prepared, out / "run", reg)
        s = evaluate_adapter(cfg, result, prepared, out / "eval", reg)
    print(json.dumps({"run_id": result.run_id, "data_hash": prepared.data_hash, "exec_acc": s.exec_acc,
                      "valid_sql_rate": s.valid_sql_rate, "simulated": cfg["simulated"]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="t2s")
    sub = p.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("prep", help="load, filter, split and hash the dataset")
    pr.add_argument("--source", default="hf", help="'hf' (download) or a directory with train.jsonl and test.jsonl")
    pr.add_argument("--out", default="data/processed")
    pr.add_argument("--seed", type=int)
    pr.add_argument("--val-size", type=int)
    pr.add_argument("--revision", help="dataset revision (default: the one pinned in configs/task.yaml)")
    pr.set_defaults(fn=cmd_prep)
    tr = sub.add_parser("train", help="LoRA training on prepared data")
    tr.add_argument("--config", required=True)
    tr.add_argument("--data", default="data/processed")
    tr.add_argument("--out", required=True)
    tr.add_argument("--registry")
    tr.add_argument("--eval", action="store_true", help="score the adapter on the eval split afterwards")
    tr.set_defaults(fn=cmd_train)
    sm = sub.add_parser("smoke", help="CPU smoke: prep -> 2-step train -> registry -> eval stub")
    sm.add_argument("--source", default=str(ROOT / "tests" / "fixtures" / "gretel_sample"))
    sm.add_argument("--out", default="tmp/smoke")
    sm.add_argument("--config", default=str(SMOKE_CONFIG))
    sm.set_defaults(fn=cmd_smoke)
    a = p.parse_args(argv)
    return a.fn(a)
