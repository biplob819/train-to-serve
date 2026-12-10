"""Shared helpers for the N5.1 tests: a filled Amendment 3 (built from the draft's recommended values, in tests
only: the committed prereg never holds it until the owner answers), a repo root that holds it, and eval passes."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "docs" / "prereg-n51-draft.md"
SERVE_CONFIG = ROOT / "configs" / "serve" / "multilora.yaml"
HEADING = "## Amendment 3: N5.1 promotion gate and multi-LoRA serving"
_REC = re.compile(r"OWNER TO SET \((?:[^:]*?)recommended(?:, OD-\d+ [a-z])?: (?P<value>.*)\)$")


def recommended_slots() -> dict[str, str]:
    """{label: the builder's recommended value} from the draft (what a filled amendment would say)."""
    out = {}
    for m in re.finditer(r"^- \*\*(?P<label>[^*]+)\*\*: (?P<rest>.*)$", DRAFT.read_text(), re.MULTILINE):
        rec = _REC.search(m["rest"])
        assert rec, f"draft slot {m['label']!r} has no recommended value"
        out[m["label"]] = rec["value"]
    return out


def amendment(overrides: dict[str, str | None] | None = None) -> str:
    """The Amendment 3 section with the recommended values; an override of None drops the slot."""
    slots = recommended_slots()
    for k, v in (overrides or {}).items():
        if v is None:
            slots.pop(k, None)
        else:
            slots[k] = v
    lines = [HEADING, "", "The owner's answers (test fixture).", ""]
    lines += [f"- **{k}**: {v}" for k, v in slots.items()]
    lines += ["", "Amendment committed on: 2026-12-11, before any measured N5.1 run.", ""]
    return "\n".join(lines)


def prereg_with_n51(overrides: dict[str, str | None] | None = None) -> str:
    return (ROOT / "docs" / "prereg.md").read_text().rstrip("\n") + "\n\n" + amendment(overrides)


def make_root(tmp: Path, prereg: str | None = None, serve_config: str | None = None) -> Path:
    """A repo root for the guards: docs/prereg.md (with Amendment 3 unless given), the configs and the manifest."""
    root = Path(tmp) / "root"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "prereg.md").write_text(prereg_with_n51() if prereg is None else prereg)
    shutil.copytree(ROOT / "configs", root / "configs")
    if serve_config is not None:
        (root / "configs" / "serve" / "multilora.yaml").write_text(serve_config)
    (root / "results" / "data").mkdir(parents=True)
    shutil.copy(ROOT / "results" / "data" / "gretel_manifest.json", root / "results" / "data")
    for node, run in (("n21", "run-a"), ("n31", "run-2gpu"), ("n41", "run-qlora"), ("n21", "run-b"),
                      ("n31", "run-1gpu"), ("n41", "run-lora")):
        d = root / "results" / node / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "results" / node / "runs" / run / "train_summary.json", d)
    return root


def copy_pass(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("generations.jsonl", "meta.json", "predictions.jsonl", "scores.json"):
        shutil.copy(src / f, dst / f)
    return dst


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    Path(p).write_text("".join(json.dumps(r) + "\n" for r in rows))


def rescore(d: Path, seed: int = 0) -> None:
    """Rewrite scores.json from predictions.jsonl (after a test edits the per-row flags)."""
    from t2s import baseline

    preds = read_jsonl(d / "predictions.jsonl")
    old = json.loads((d / "scores.json").read_text())
    new = baseline.scores_from_predictions(preds, seed)
    (d / "scores.json").write_text(json.dumps({**old, **new}, indent=2, sort_keys=True))


def set_meta(d: Path, **kv) -> None:
    meta = json.loads((d / "meta.json").read_text())
    meta.update(kv)
    (d / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
