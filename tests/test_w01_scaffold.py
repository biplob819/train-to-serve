"""W0.1 checks: required documents, the owner's prereg thresholds (in prereg and PRD), and the data card."""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Train to Serve"
# Canonical Apache-2.0 text (apache.org LICENSE-2.0 as committed at W0.1); any edit or truncation fails.
LICENSE_SHA256 = "3f1af09c42387801d84b495627e52026fc78420e8c66ddc3efd5ed065b3cfb9d"
# The owner's thresholds, as committed. Each must appear verbatim in docs/prereg.md and the PRD must quote them.
PREREG_VALUES = ['at least 70% of ideal', 'by at least 5 points', 'no more than 20%', 'within 1 point', 'execution accuracy (0-100)', 'gain over the base is at least 5 points', '95% paired bootstrap confidence interval of the gain excludes zero', 'drops no more than 2 points below the base',
                 # D-7 (owner, 2026-12-05): the held-out filter, added before any measured run.
                 'minus query rows whose gold result is empty or all-NULL (D-7)',
                 # D-8 (owner, 2026-12-06): no-op changes dropped too, before any measured run.
                 'minus data-changing rows whose gold SQL leaves the database unchanged (D-8)']
PRD_VALUES = ['at least 70% of ideal (prereg)', 'by at least 5 points (prereg)', 'no more than 20% (prereg)', 'within 1 point (prereg)']
# Unfilled slots: [anything short] (not a markdown link), <X>, {X}, X%, ___, (date), TBD, TODO, OWNER TO SET (N3.1).
PLACEHOLDER = re.compile(r"\[[^\]\n]{0,15}\](?!\()|<[A-Za-z?]+>|\{[A-Za-z?]+\}|\bX+(?:\.X+)?%|_{3,}|\(date\)|\bTBD\b|\bTODO\b"
                         r"|\bOWNER TO SET\b")
REQUIRED = [f"{NAME} PRD.md", f"{NAME} Tech Spec.md", "LICENSE", "DATA_CARD.md", "docs/prereg.md",
            "docs/compute-log.md", "docs/decisions.md", "docs/lessons.md", "changelog.md"]


def document_problems(root: Path) -> list[str]:
    problems = [f"missing {rel}" for rel in REQUIRED if not (root / rel).is_file()]
    lic = root / "LICENSE"
    if lic.is_file() and hashlib.sha256(lic.read_bytes()).hexdigest() != LICENSE_SHA256:
        problems.append("LICENSE is not the canonical Apache-2.0 text")
    return problems


def test_required_documents_exist():
    assert document_problems(ROOT) == []


def test_document_check_catches_a_changed_licence(tmp_path):
    for rel in REQUIRED:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    assert document_problems(tmp_path) == []
    (tmp_path / "LICENSE").write_text((ROOT / "LICENSE").read_text()[:300])
    assert document_problems(tmp_path) == ["LICENSE is not the canonical Apache-2.0 text"]
    (tmp_path / "docs" / "prereg.md").unlink()
    assert "missing docs/prereg.md" in document_problems(tmp_path)


def threshold_problems(root: Path) -> list[str]:
    prereg = (root / "docs" / "prereg.md").read_text()
    prd = (root / f"{NAME} PRD.md").read_text()
    problems = [f"prereg lacks the owner's threshold {v!r}" for v in PREREG_VALUES if v not in prereg]
    problems += [f"PRD does not quote {v!r}" for v in PRD_VALUES if v not in prd]
    problems += [f"{name} has an unfilled slot {m!r}" for name, text in (("prereg", prereg), ("PRD", prd))
                 for m in PLACEHOLDER.findall(text)]
    return problems


def test_prereg_states_the_owner_thresholds():
    assert threshold_problems(ROOT) == []


def test_threshold_check_catches_a_missing_or_unfilled_value(tmp_path):
    (tmp_path / "docs").mkdir()
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    prd = (ROOT / f"{NAME} PRD.md").read_text()
    (tmp_path / f"{NAME} PRD.md").write_text(prd)
    (tmp_path / "docs" / "prereg.md").write_text("")
    assert len(threshold_problems(tmp_path)) == len(PREREG_VALUES)  # empty prereg
    (tmp_path / "docs" / "prereg.md").write_text(prereg.replace(PREREG_VALUES[0], ""))
    assert len(threshold_problems(tmp_path)) == 1  # one threshold line gone
    for slot in ["[X]", "[XX]", "[n]", "___", "TBD", "[XXXX]", "<X>", "{X}", "[ ]", "[?]", "[X%]", "[0.X]", "XX%",
                 "[value]", "OWNER TO SET"]:
        (tmp_path / "docs" / "prereg.md").write_text(prereg + f"\n- extra within {slot}\n")
        assert threshold_problems(tmp_path), slot
    (tmp_path / "docs" / "prereg.md").write_text(prereg)
    (tmp_path / f"{NAME} PRD.md").write_text(prd + "\n- something within [X]%\n")
    assert threshold_problems(tmp_path), "a slot in the PRD"


def measured_runs_exist(root: Path) -> bool:
    raw = root / "results" / "raw"
    return raw.is_dir() and any(p.is_file() for p in raw.rglob("*"))


def prereg_problem(root: Path) -> str | None:
    """The guard: measured runs may exist only once prereg has no unfilled slot."""
    prereg = (root / "docs" / "prereg.md").read_text()
    if measured_runs_exist(root) and (PLACEHOLDER.search(prereg) or not prereg.strip()):
        return "docs/prereg.md is unfilled but results/raw has runs"
    return None


def test_prereg_filled_before_any_measured_run():
    assert prereg_problem(ROOT) is None


def test_prereg_guard_trips(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text("spread within [X]%. Committed on: (date)")
    assert prereg_problem(tmp_path) is None  # no runs yet: an unfilled prereg is allowed
    (tmp_path / "results" / "raw").mkdir(parents=True)
    (tmp_path / "results" / "raw" / "run1.jsonl").write_text("{}")
    assert prereg_problem(tmp_path) is not None  # runs plus unfilled prereg: blocked
    (tmp_path / "docs" / "prereg.md").write_text("spread within 5%. Committed on: 2026-12-05")
    assert prereg_problem(tmp_path) is None
    (tmp_path / "docs" / "prereg.md").write_text("")
    assert prereg_problem(tmp_path) is not None


LICENCES = ("Apache-2.0", "MIT", "CC-BY-4.0", "CC-BY-SA-4.0", "NVIDIA Open Model License", "OpenMDW-1.1",
            "Llama 3.2 Community Licence")


NOTE_OK = re.compile(r'\((?:https://\S+|HF metadata|"Built with Llama")\)')


def licence_ok(cell: str) -> bool:
    """Each '+' part is an exact known licence; parentheses may hold only a link, "HF metadata" or the Llama notice;
    at least one part is a real licence ("Built with Llama" alone is a notice, not a licence)."""
    parts = [NOTE_OK.sub("", p).strip().strip('"') for p in cell.split("+")]
    if any("(" in p or ")" in p for p in parts):
        return False
    return any(p in LICENCES for p in parts) and all(p in LICENCES or p == "Built with Llama" for p in parts)


def _table_rows(text: str, heading: str) -> list[list[str]]:
    """Data rows of the markdown table under a '## heading' (header and separator rows dropped)."""
    if f"## {heading}" not in text:
        return []
    block = text.split(f"## {heading}", 1)[1].split("\n## ", 1)[0]
    rows = [ln for ln in block.splitlines() if ln.strip().startswith("|")]
    return [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows[2:]]


def data_card_problems(root: Path) -> list[str]:
    """W0.1 data choice: datasets and models, each with an https source, a known licence, and no weights shipped."""
    text = (root / "DATA_CARD.md").read_text()
    problems = []
    for heading in ("Datasets", "Models"):
        rows = [r for r in _table_rows(text, heading) if any(r)]
        if not rows:
            problems.append(f"DATA_CARD.md has no {heading.lower()} row")
        for r in rows:
            name = r[0] if r else "?"
            if len(r) < 4:
                problems.append(f"{heading} row {name!r} is missing columns")
                continue
            if not re.match(r"https://\S+\.\S+", r[1]):
                problems.append(f"{heading} row {name!r} needs an https source URL")
            if not licence_ok(r[2]):
                problems.append(f"{heading} row {name!r} has no recognised licence ({r[2]!r})")
            if heading == "Models" and not re.match(r"No(?:\.|$)", r[3]):
                problems.append(f"Models row {name!r} must not redistribute weights")
    return problems


def test_data_card_names_dataset_and_models_with_licences():
    assert document_problems(ROOT) == []
    assert data_card_problems(ROOT) == []


def test_data_card_check_catches_bad_rows(tmp_path):
    head = "## Datasets\n| Name | Source URL | Licence | Date |\n| --- | --- | --- | --- |\n{d}\n## Models\n" \
           "| Model | Source | Licence | Weights redistributed? |\n| --- | --- | --- | --- |\n{m}\n"
    good_d, good_m = "| d | https://example.org/d | MIT | x |", "| m | https://example.org/m | Apache-2.0 | No |"

    def check(d, m):
        (tmp_path / "DATA_CARD.md").write_text(head.format(d=d, m=m))
        return data_card_problems(tmp_path)

    assert check(good_d, good_m) == []
    assert len(check("", "")) == 2
    for bad in ["| d | no-url | MIT | x |", "| d | http | MIT | x |", "| d | https://example.org/d | TBD | x |",
                "| d | https://example.org/d | unknown | x |", "| d | https://example.org/d | - | x |"]:
        assert check(bad, good_m), bad
    assert check(good_d, "| m | https://example.org/m | Apache-2.0 | Yes |")
    assert check(good_d, "| m | https://example.org/m | Apache-2.0 | Not decided |")
    assert check("| d | https://example.org/d | not Apache-2.0 (research only) | x |", good_m)
    assert check("| d | https://example.org/d | Apache-2.0 + research only | x |", good_m)
    assert check("| d | https://example.org/d | MIT (TBD) | x |", good_m)
    assert check("| d | https://example.org/d | Apache-2.0 (actually non-commercial) | x |", good_m)
    assert check("| d | https://example.org/d | Built with Llama | x |", good_m)
