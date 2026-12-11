"""N6.1: diagrams, README, case study, how-i-built-it.md, walkthrough and portfolio.yml.

Every number in the README, docs/case-study.md, docs/how-i-built-it.md and portfolio.yml must be a committed number:
a numeric value in a committed results file (results/**/*.json) or a number in docs/compute-log.md. A shown number
matches a committed value when it is that value rounded to the decimals shown (a percent also as a ratio times 100),
and only as a whole number: "48.1" is not sourced by 548.1, and "0.848" is not sourced by 0.849. Per-row and
per-request files (.jsonl) are not in the corpus, because with millions of values they would source almost anything;
the changelog is not a source either.
"""

from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from t2s import diagrams

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SVG_NS = "{http://www.w3.org/2000/svg}"
REPO = "https://github.com/biplob819/train-to-serve"


# ---- diagrams ------------------------------------------------------------------------------------------------------

def test_the_three_diagrams_are_built_by_one_module():
    assert set(diagrams.BUILDERS) == {"system-design.svg", "architecture.svg", "dataflow.svg"}


@pytest.mark.parametrize("name", ["system-design.svg", "architecture.svg", "dataflow.svg"])
def test_each_diagram_is_committed_valid_svg_and_a_fresh_build(name):
    path = ROOT / "docs" / "assets" / name
    svg, boxes = diagrams.BUILDERS[name]()
    assert path.read_text() == svg, f"{path} is stale: run make diagrams"
    root = ET.fromstring(svg)
    assert root.tag == f"{SVG_NS}svg" and root.find(f"{SVG_NS}title") is not None
    assert "href" not in svg and "<script" not in svg and "@import" not in svg  # self-contained
    for b in boxes:  # every line fits its box at the stated character width
        for line in [b.title, *b.lines]:
            assert len(line) * diagrams.CHAR_W + 2 * diagrams.PAD <= b.w, (name, b.id, line)


def svg_text(name: str) -> str:
    root = ET.fromstring((ROOT / "docs" / "assets" / name).read_text())
    return " ".join(t.text or "" for t in root.iter(f"{SVG_NS}text"))


def test_each_diagram_builds_byte_identically_twice():
    for name, build in diagrams.BUILDERS.items():
        assert build()[0] == build()[0], name


def pinned_versions() -> dict[str, str]:
    """The versions the repo pins: vLLM and bitsandbytes in the Kaggle notebooks, ibench's tag in pyproject.toml."""
    nb = (ROOT / "notebooks" / "kaggle" / "n51_promote_serve.ipynb").read_text()
    q = (ROOT / "notebooks" / "kaggle" / "n41_lora_vs_qlora.ipynb").read_text()
    py = (ROOT / "pyproject.toml").read_text()
    return {"vllm": re.search(r'VLLM_PYPI = \\"([\d.]+)\\"', nb).group(1),
            "bitsandbytes": re.search(r'bitsandbytes==([\d.]+)', q).group(1),
            "ibench": re.search(r"inference-bench@v([\d.]+)", py).group(1)}


def test_the_architecture_is_the_build_view_with_boundaries_interfaces_and_data():
    root = ET.fromstring((ROOT / "docs" / "assets" / "architecture.svg").read_text())
    assert re.match(r"How .*is built", root.find(f"{SVG_NS}title").text)
    arch = " ".join(svg_text("architecture.svg").split())
    for part in ("Kaggle notebook", "2x T4", "Laptop",  # boundaries
                 "PyTorch", "PEFT", "bitsandbytes", "DDP over NCCL", "vLLM", "--enable-lora", "--max-loras",
                 "ibench load generator", "SQLite execution scoring",  # Kaggle components
                 "Landing check", "Committed results", "Dashboard", "Run registry",  # laptop components
                 "pinned git tag", "Results zip", "outside git", "OpenAI-compatible HTTP API",  # interfaces
                 "Synthetic text-to-SQL data", "held-out rows", "Adapter artifacts", "raw"):  # data
        assert part in arch, part
    v = pinned_versions()
    for want in (f"vLLM {v['vllm']}", f"bitsandbytes {v['bitsandbytes']}", f"v{v['ibench']}"):
        assert want in arch, want
    _, boxes = diagrams.BUILDERS["architecture.svg"]()
    assert {b.kind for b in boxes} == {"gpu", "cpu", "data", "out"}
    assert unsourced(numbers_in(arch)) == []  # row counts, levels, ranks: committed values; versions are not numbers


def test_the_data_flow_names_every_step_of_a_row():
    flow = svg_text("dataflow.svg")
    for part in ("held-out", "execution accuracy", "valid SQL", "promoted", "blocked", "default adapter",
                 "end-to-end latency", "overhead against base"):
        assert part in flow, part


STOP = {"the", "and", "for", "with", "from", "into", "its", "it", "is", "are", "was", "were", "one", "two", "of", "to",
        "in", "on", "a", "an", "or", "by", "at", "as", "be", "not", "this", "that", "than", "then", "each", "every",
        "here", "what", "how", "all", "any", "per", "off"}


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9-]*", text.lower()) if len(w) >= 3 and w not in STOP}


def jaccard(a: str, b: str) -> float:
    x, y = content_words(a), content_words(b)
    return len(x & y) / len(x | y)


# The owner found the two diagrams similar on 2026-12-11, when their visible content words had a Jaccard overlap of
# 0.259. The architecture and data-flow diagrams, which nobody called similar, overlap at 0.148. The bound sits just
# under that: the two views must share no more words than two diagrams already read as different. Some overlap is
# unavoidable (LoRA, QLoRA, DDP, adapter, held-out, Kaggle and laptop name the same project in both).
MAX_OVERLAP = 0.15


def test_the_system_design_and_architecture_share_little_visible_text():
    assert jaccard("LoRA adapter on one GPU", "LoRA adapter on one GPU") == 1.0
    assert jaccard("promotion gate blocks", "vLLM server streams") == 0.0
    score = jaccard(svg_text("system-design.svg"), svg_text("architecture.svg"))
    assert score < MAX_OVERLAP, score


def test_make_diagrams_target_rebuilds_them():
    mk = (ROOT / "Makefile").read_text()
    m = re.search(r"^diagrams:.*\n((?:\t.*\n)+)", mk, re.MULTILINE)
    assert m and "t2s.diagrams build" in m.group(1)
    assert diagrams.main(["check"]) == 0


# ---- number lookup -------------------------------------------------------------------------------------------------

def _leaves(node, key=""):
    if isinstance(node, dict):
        for k, v in node.items():
            if not k.endswith("_ids"):  # row id lists are identifiers, not quantities
                yield from _leaves(v, k)
    elif isinstance(node, list):
        for v in node:
            yield from _leaves(v, key)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield float(node)


TOKEN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def corpus_values() -> list[float]:
    tracked = subprocess.run(["git", "ls-files", "results"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.splitlines()
    vals = []
    for f in tracked:
        if f.endswith(".json"):
            vals += list(_leaves(json.loads((ROOT / f).read_text())))
    log = (ROOT / "docs" / "compute-log.md").read_text()
    vals += [float(m.group(0).replace(",", "")) for m in TOKEN.finditer(log)]
    return vals


class Corpus:
    """Committed values formatted at each number of decimals, kept by sign (verifier minor 1, 2026-12-11).

    A shown "+x" needs a positive committed value, a shown "-x" a negative one; an unsigned "x" may match either,
    because prose carries the sign in words ("0.70 points below LoRA"). Zero matches any sign.
    """

    def __init__(self, values: list[float]):
        def sets(scale: float, top: int) -> dict:
            out = {d: {"+": set(), "-": set()} for d in range(top)}
            for v in values:
                for d in range(top):
                    s = format(abs(v) * scale, f".{d}f")
                    if set(s) <= set("0."):
                        out[d]["+"].add(s)
                        out[d]["-"].add(s)
                    else:
                        out[d]["-" if v < 0 else "+"].add(s)
            return out

        self.plain = sets(1.0, 7)
        self.pct = sets(100.0, 5)

    def has(self, shown: str) -> bool:
        s = shown.strip().lstrip("$")
        sign = "+" if s.startswith("+") else "-" if s.startswith(("-", "\u2212")) else ""
        s = s.lstrip("+-\u2212").replace(",", "")
        pct = s.endswith("%")
        s = s.rstrip("%")
        d = len(s.split(".")[1]) if "." in s else 0
        if d > 6:
            return False
        signs = [sign] if sign else ["+", "-"]
        if any(s in self.plain[d][g] for g in signs):
            return True
        return pct and d in self.pct and any(s in self.pct[d][g] for g in signs)


_CORPUS: Corpus | None = None


def corpus() -> Corpus:
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = Corpus(corpus_values())
    return _CORPUS


NUM = re.compile(r"(?<![\w.])[-+−]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
# Names and ids, not quantities: node, decision and lesson ids, letter-digit names (p50, T4, c16, fp16, Qwen2.5),
# versions, dates and times, run ids and tags, model sizes, hex hashes.
IDENT = re.compile(
    r"\b[NW]\d\.\d\b|\b[DL]-\d+\b|\b\d{8}T\d{6}(?:-[0-9a-f]{8})?\w*|\b\d{4}-\d{2}-\d{2}(?:T[\d:]+Z?)?|"
    r"\b\d{1,2}:\d{2}(?::\d{2})?Z?|\bv?\d+\.\d+\.\d+(?:[-+][\w.]+)?|\b\d+(?:\.\d+)?B\b|"
    r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,64}\b|[\w-]*\d+[\w-]*-[A-Za-z][\w-]*|\b[A-Za-z]\w*-[\w-]*\d[\w-]*|\b[A-Za-z]+\d+[\w.]*")


def numbers_in(text: str) -> list[str]:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)  # command blocks
    text = re.sub(r"`[^`]*`", " ", text)  # code spans are identifiers or commands
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"\]\([^)]*\)", "]", text)  # link targets
    text = re.sub(r"https?://\S+", " ", text)
    text = IDENT.sub(" ", text)
    return [m.group(0) for m in NUM.finditer(text)]


SMALL = {str(i) for i in range(7)}  # small counts (GPUs, runs, setups, repeats, sessions)


def unsourced(numbers: list[str], c: Corpus | None = None) -> list[str]:
    c = c or corpus()
    return [n for n in numbers if n.lstrip("+-−$").rstrip("%") not in SMALL and not c.has(n)]


PUBLISHED = ["README.md", "docs/case-study.md", "docs/how-i-built-it.md", "portfolio.yml", "docs/walkthrough.md"]


def test_published_docs_quote_only_committed_numbers():
    """TS-06 contract: every number in the README, case study, how-i-built-it, walkthrough and portfolio.yml is a
    committed number (results/**/*.json or the compute log), to the decimals shown."""
    found = {}
    for path in PUBLISHED:
        text = (ROOT / path).read_text()
        if path.endswith(".yml"):
            text = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith(("#", "year:", "order:")))
        found[path] = numbers_in(text)
    assert sum(len(v) for v in found.values()) > 150
    assert {p: unsourced(v) for p, v in found.items()} == {p: [] for p in PUBLISHED}


def test_the_readme_names_the_run_ids_behind_the_numbers():
    for label in ("run-a", "run-b", "run-1gpu", "run-2gpu", "run-lora", "run-qlora"):
        folder = {"run-a": "n21", "run-b": "n21", "run-1gpu": "n31", "run-2gpu": "n31"}.get(label, "n41")
        run_id = json.loads((ROOT / "results" / folder / "runs" / label / "train_summary.json").read_text())["run_id"]
        assert f"`{label}` `{run_id}`" in README, label


def test_the_number_check_matches_whole_numbers_to_the_shown_decimals():
    c = Corpus([548.1, 0.849269638723963, 1324.1447264409999, 1.3843477061106277, 3579.0, -0.698519139])
    assert unsourced(["548.1", "0.849", "0.85", "1,324", "+138.4%", "3,579", "-0.70", "0.7"], c) == []
    # a fragment, a wrong rounding, a wrong digit, too many decimals
    assert unsourced(["48.1", "0.848", "0.8494", "1,325", "+138.5%", "357", "-0.69"], c) == [
        "48.1", "0.848", "0.8494", "1,325", "+138.5%", "357", "-0.69"]
    assert unsourced(["0.8493"], c) == []  # 0.849269... to four decimals


def test_the_number_check_is_sign_aware():
    c = Corpus([-0.698519139, 0.849269638723963, 0.0, 1.3843477061106277])
    assert unsourced(["-0.70", "0.70", "+0.849", "0.849", "+138.4%", "0.00", "-0.00"], c) == []
    assert unsourced(["+0.70", "-0.849", "-138.4%"], c) == ["+0.70", "-0.849", "-138.4%"]


def test_the_number_check_catches_an_invented_number_in_the_real_corpus():
    invented = "exec accuracy rose 12.34 points, efficiency 0.8512, overhead +142.0%, 7,777 tokens/s, $3.91"
    assert unsourced(numbers_in(invented)) == ["12.34", "0.8512", "+142.0%", "7,777", "$3.91"]
    published = ("+8.02 points (62.75 to 70.77), efficiency 0.849, overhead +138.4% at concurrency 1, "
                 "618 MiB saved, 3,579 rows, 1.228 hours, `D-23`, N5.1, p50, Qwen2.5-1.5B-Instruct on a T4")
    assert unsourced(numbers_in(published)) == []


def test_the_changelog_is_not_a_number_source():
    # "244 s" (the serial suite time before N5.1) is in the changelog and the decisions only, not in results/
    log = (ROOT / "changelog.md").read_text()
    assert "244 s" in log
    assert unsourced(["244"]) == ["244"]


def test_the_ids_are_not_read_as_numbers():
    assert numbers_in("N6.1 D-24 L-23 t2s-n51-v1 run-2gpu 20261209T074609-54498612 a839e74 vllm 0.34.0 "
                      "2026-12-10 21:37:01Z fp16 c16 p95 Qwen2.5-0.5B-Instruct 1.5B") == []


# ---- README --------------------------------------------------------------------------------------------------------

def readme_section(start: str) -> str:
    i = README.index(start)
    j = README.find("\n## ", i + len(start))
    return README[i: j if j > 0 else len(README)]


def test_readme_leads_with_what_it_is_the_results_and_the_dashboard():
    for heading in ("## Results at a glance", "## What the results show", "## The dashboard", "## Run it",
                    "## Limits", "## What it cost", "## Architecture", "## Walkthrough"):
        assert heading in README, heading
    dash = readme_section("## The dashboard")
    assert "https://biplob819.github.io/train-to-serve/" in dash
    assert "goes live when GitHub Pages is enabled" in " ".join(dash.split())
    run = readme_section("## Run it")
    for cmd in ("make smoke", "make test", "make site", "make diagrams"):
        assert cmd in run, cmd
    for doc in ("docs/case-study.md", "docs/how-i-built-it.md", "docs/prereg.md", "docs/walkthrough.md"):
        assert doc in README, doc


def test_readme_publishes_every_verdict_with_the_serving_fail_first():
    glance = readme_section("## Results at a glance")
    rows = [ln for ln in glance.splitlines() if ln.startswith("| ") and "---" not in ln][1:]
    assert len(rows) == 6
    assert "**fail**" in rows[0] and "Multi-LoRA" in rows[0]
    assert sum("**pass**" in r for r in rows) == 5
    for want in ("+138.4%", "+331.3%", "+259.5%", "+8.02", "0.849", "-0.70", "+0.67"):
        assert want in glance, want


def test_readme_quotes_only_committed_numbers():
    found = numbers_in(README)
    assert len(found) > 40, len(found)
    assert unsourced(found) == []


def test_readme_cost_is_the_compute_log():
    log = (ROOT / "docs" / "compute-log.md").read_text()
    rows = [r for r in log.splitlines() if r.startswith("| 2026")]
    assert [r.split("|")[5].strip() for r in rows] == ["0"] * len(rows)
    cost = readme_section("## What it cost")
    assert "$0" in cost and "Kaggle" in cost and "five" in cost


# ---- walkthrough ---------------------------------------------------------------------------------------------------

def test_walkthrough_is_a_real_recording_or_a_documented_placeholder():
    doc = (ROOT / "docs" / "walkthrough.md").read_text()
    gif = ROOT / "docs" / "assets" / "walkthrough.gif"
    if gif.exists():
        assert gif.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
        low = doc.lower()
        assert "recorded" in low and "no gpu" in low and "captured" in low
        assert "docs/assets/walkthrough.gif" in README
    else:
        assert "placeholder" in doc.lower() and "not recorded" in doc.lower()


# ---- portfolio.yml -------------------------------------------------------------------------------------------------

def portfolio() -> dict:
    return yaml.safe_load((ROOT / "portfolio.yml").read_text())


STORY = ["overview", "impact", "pain", "bet", "priorities", "evals", "improvements", "monitoring", "learnings", "next"]


def test_portfolio_has_the_site_shape_and_kind_case_study():
    """The owner, 2026-12-11: an AI builds card like the others, so kind is case-study, not open-source."""
    p = portfolio()
    for k in ("slug", "title", "tagline", "kind", "status", "year", "links", "story", "headline", "metrics"):
        assert p.get(k), k
    assert p["slug"] == "train-to-serve" and p["kind"] == "case-study" and p["status"] == "shipped"
    assert len(p["tagline"]) < 200 and p["links"]["repo"] == REPO
    assert p["links"]["site"] == "https://biplob819.github.io/train-to-serve/"
    for k, v in p["links"].items():
        assert v.startswith("https://"), k
    st = p["story"]
    assert list(st) == STORY  # the site's order, every part
    assert st["pain"]["who"] and st["pain"]["problem"] and st["pain"]["evidence"]
    assert {x["call"] for x in st["priorities"]} == {"built", "cut", "later"}
    for x in st["priorities"]:
        assert x["item"] and x["why"] and x.get("source"), x
    for e in st["evals"]:
        assert e["name"] and e["data"] and e["method"] and e["result"] and e["status"] in (
            "pass", "final", "provisional", "fail", "pending")
    for i in st["improvements"]:
        assert i["metric"] and i["before"] and i["after"] and i["change"]
    for m in st["monitoring"]:
        assert m["metric"] and m["how"] and m["kind"] in ("north-star", "adoption", "quality", "guardrail", "cost")
    for x in st["learnings"]:
        assert x["lesson"] and x["now"]
    for im in p["images"]:
        assert im["src"] and im["alt"] and (ROOT / im["src"]).exists(), im
        assert im["kind"] in ("system", "architecture", "dataflow", "result", "screenshot", "walkthrough"), im
    for pr in p["proof"]:
        assert pr["url"].startswith("https://"), pr
    (ds,) = p["datasets"]
    assert ds["name"] == "gretelai/synthetic_text_to_sql" and ds["url"].startswith("https://huggingface.co/")


def test_portfolio_priority_sources_exist():
    decisions = (ROOT / "docs" / "decisions.md").read_text()
    for x in portfolio()["story"]["priorities"]:
        refs = re.findall(r"\bD-\d+\b", x["source"])
        files = re.findall(r"[\w./ -]+\.md\b", x["source"])
        assert refs or files, x
        for ref in refs:
            assert f"## {ref}:" in decisions, ref
        for f in files:
            assert (ROOT / f.strip()).exists(), f


def test_portfolio_quotes_only_committed_numbers():
    text = (ROOT / "portfolio.yml").read_text()
    body = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith(("#", "year:", "order:")))
    found = numbers_in(body)
    assert len(found) > 30, len(found)
    assert unsourced(found) == []


def test_no_hiring_or_job_context_in_the_published_docs():
    for path in ("portfolio.yml", "docs/case-study.md", "docs/how-i-built-it.md", "docs/walkthrough.md",
                 "README.md", "site/index.html"):
        text = (ROOT / path).read_text().lower()
        for word in ("hiring manager", "recruiter", "job application", "interview", "employer", "résumé",
                     "resume", "cover letter"):
            assert word not in text, (path, word)


# ---- case study and how-i-built-it ---------------------------------------------------------------------------------

def test_case_study_uses_the_sites_fixed_headings_and_committed_numbers():
    cs = (ROOT / "docs" / "case-study.md").read_text()
    heads = re.findall(r"^## (.+)$", cs, re.MULTILINE)
    assert heads == ["What I built", "Decisions and trade-offs", "What failed", "Cost and how to reproduce"]
    found = numbers_in(cs)
    assert len(found) > 20
    assert unsourced(found) == []


def test_how_i_built_it_quotes_only_committed_numbers():
    text = (ROOT / "docs" / "how-i-built-it.md").read_text()
    found = numbers_in(text)
    assert len(found) > 10
    assert unsourced(found) == []
