"""Guards for measured runs (N2.1): prereg first, the committed held-out set only, and no weights in results.

- A config with `simulated: false` may train, generate or score only when docs/prereg.md is non-empty with no
  unfilled slot, and the prepared data's hash and eval count equal the committed manifest
  (results/data/gretel_manifest.json, D-7, D-8).
- `bundle` zips a results folder and refuses if any weight file is inside it (never commit weights).
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path("results") / "data" / "gretel_manifest.json"
# The same unfilled-slot pattern as the W0.1 prereg test.
PLACEHOLDER = re.compile(r"\[[^\]\n]{0,15}\](?!\()|<[A-Za-z?]+>|\{[A-Za-z?]+\}|\bX+(?:\.X+)?%|_{3,}|\(date\)|\bTBD\b|\bTODO\b")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".onnx", ".h5")


class RefusedRun(RuntimeError):
    """A measured run, or a results bundle, that must not go ahead."""


def measured_run_problems(cfg: dict, prepared, root: Path = ROOT) -> list[str]:
    problems = []
    prereg = root / "docs" / "prereg.md"
    text = prereg.read_text() if prereg.is_file() else ""
    if not text.strip():
        problems.append("docs/prereg.md is missing or empty")
    elif m := PLACEHOLDER.search(text):
        problems.append(f"docs/prereg.md has an unfilled slot {m.group()!r}")
    manifest = root / MANIFEST
    if not manifest.is_file():
        problems.append(f"no committed manifest at {MANIFEST}")
        return problems
    committed = json.loads(manifest.read_text())
    if prepared.data_hash != committed["data_hash"]:
        problems.append(f"data hash {prepared.data_hash[:12]} is not the committed {committed['data_hash'][:12]}")
    n_eval = len(prepared.splits["eval"])
    if n_eval != committed["counts"]["eval"]:
        problems.append(f"{n_eval} eval rows, the committed held-out set has {committed['counts']['eval']}")
    return problems


def check_measured_run(cfg: dict, prepared, root: Path = ROOT) -> None:
    """Raise RefusedRun when a non-simulated config would run on an unfilled prereg or uncommitted data."""
    if cfg.get("simulated") is not False:
        return
    problems = measured_run_problems(cfg, prepared, root)
    if problems:
        raise RefusedRun("measured run refused: " + "; ".join(problems))


def bundle(results: Path, out_zip: Path, prefix: str = "n21") -> list[str]:
    """Zip `results` as <prefix>/...; refuse (and write nothing) if a weight file is inside."""
    results, out_zip = Path(results), Path(out_zip)
    files = sorted(p for p in results.rglob("*") if p.is_file())
    weights = [str(p.relative_to(results)) for p in files if p.suffix.lower() in WEIGHT_SUFFIXES]
    if weights:
        raise RefusedRun(f"weight files inside {results}: {weights[:5]}")
    names = []
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            name = f"{prefix}/{p.relative_to(results).as_posix()}"
            z.write(p, name)
            names.append(name)
    return names
