"""N6.1: the owner's rules for the portfolio page (2026-12-11), one block of tests per rule.

portfolio.yml is read with a YAML loader, as the site's CLI reads it, so a comma inside an unquoted flow mapping
(which splits a label into a stray key and drops its qualifier) fails here, not on the live page.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from t2s import diagrams

ROOT = Path(__file__).resolve().parents[1]
SVG_NS = "{http://www.w3.org/2000/svg}"
REPO = "https://github.com/biplob819/train-to-serve"
SERVING = ROOT / "results" / "n51" / "serving.json"
PROMOTION = ROOT / "results" / "n21" / "promotion.json"


def portfolio() -> dict:
    return yaml.safe_load((ROOT / "portfolio.yml").read_text())


def j(path: Path) -> dict:
    return json.loads(path.read_text())


NOT_RENDERED = {"slug", "case_study", "links", "src", "url"}  # identifiers and link targets


def rendered_strings(node, path=()):
    """Every string of portfolio.yml the page shows, with where it is. priorities[].source is not rendered."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in NOT_RENDERED or (k == "source" and "priorities" in path):
                continue
            yield from rendered_strings(v, (*path, k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from rendered_strings(v, (*path, i))
    elif isinstance(node, str):
        yield path, node


def strip_links(md: str) -> str:
    md = re.sub(r"\]\([^)]*\)", "]", md)  # link targets
    return re.sub(r"https?://\S+", " ", md)


def case_study() -> str:
    return strip_links((ROOT / "docs" / "case-study.md").read_text())


def how_built() -> str:
    return strip_links((ROOT / "docs" / "how-i-built-it.md").read_text())


def svg_texts(name: str) -> list[str]:
    root = ET.fromstring((ROOT / "docs" / "assets" / name).read_text())
    return [t.text or "" for t in root.iter(f"{SVG_NS}text")] + [root.find(f"{SVG_NS}title").text]


# ---- rule 1: no ids, make targets, module names or repo paths in rendered text ---------------------------------------

ID = re.compile(r"\b[DL]-\d+\b")
INTERNAL = re.compile(
    r"\bmake [a-z][\w-]*|\b(?:t2s|ibench|harness)\.[a-z_]\w*|\bt2s [a-z][\w-]+|"
    r"\b(?:results|docs|specs|src|tests|configs|notebooks|harness|site)/[\w./<>*-]*|\b[\w-]+\.(?:md|json|jsonl|py|yaml|ipynb|tsv)\b")


def test_the_page_carries_no_ids_commands_modules_or_repo_paths():
    found = [(p, s) for p, s in rendered_strings(portfolio()) if ID.search(s) or INTERNAL.search(s)]
    assert found == []
    for name, prose in (("case study", case_study()), ("how I built it", how_built())):
        assert ID.findall(prose) == [], name
    cs = case_study()
    assert [m.group(0) for m in INTERNAL.finditer(cs)] == []
    # priorities[].source is not rendered and may keep its ids
    assert any(ID.search(x["source"]) for x in portfolio()["story"]["priorities"])


def test_no_diagram_shows_an_id_a_command_a_module_or_a_repo_path():
    found = {name: [t for t in svg_texts(name) if ID.search(t) or INTERNAL.search(t)] for name in diagrams.BUILDERS}
    assert found == {name: [] for name in diagrams.BUILDERS}


def test_the_scans_catch_what_they_are_for():
    bad = {"story": {"evals": [{"method": "read as in D-22"}], "learnings": [{"lesson": "see L-16"}],
                     "monitoring": [{"how": "make serve-report into results/n51/serving.json"}],
                     "improvements": [{"change": "t2s.gate refuses"}, {"change": "ran t2s land"}]},
           "images": [{"src": "docs/assets/a.svg", "alt": "from methods.json", "caption": "ibench.loadgen"}],
           "links": {"repo": "https://x/docs/y.md"}}
    hits = [p for p, s in rendered_strings(bad) if ID.search(s) or INTERNAL.search(s)]
    assert hits == [("story", "evals", 0, "method"), ("story", "learnings", 0, "lesson"),
                    ("story", "monitoring", 0, "how"), ("story", "improvements", 0, "change"),
                    ("story", "improvements", 1, "change"), ("images", 0, "alt"), ("images", 0, "caption")]
    for ok in ("Promotion gate", "vLLM server", "Kaggle notebook", "run registry (SQLite)"):
        assert not (ID.search(ok) or INTERNAL.search(ok)), ok


# ---- rule 2: quoted labels, qualifiers kept, no stray keys -----------------------------------------------------------

METRIC_QUALIFIERS = {
    "+138.4% to +331.3%": "against at most 20% pre-registered (fail)",
    "0.849": "against at least 0.70 pre-registered (pass)",
    "-0.70 points": "against a lower bound of -2 pre-registered (pass)",
    "+0.67 points": "blocked by the promotion gate (pass)",
    "$0": "across five free Kaggle GPU runs",
}
LABEL_KEYS = ("label", "alt", "caption", "value", "note", "text", "source")


def test_every_metric_label_keeps_its_qualifier_and_has_no_stray_keys():
    metrics = portfolio()["metrics"]
    assert [m["value"] for m in metrics] == list(METRIC_QUALIFIERS)
    for m in metrics:
        assert set(m) == {"value", "label"}, m
        assert isinstance(m["label"], str) and METRIC_QUALIFIERS[m["value"]] in m["label"], m
    assert set(portfolio()["headline"]) == {"value", "label", "note"}


def test_every_label_in_portfolio_yml_is_a_quoted_string():
    text = (ROOT / "portfolio.yml").read_text()
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("#"):
            continue
        assert not re.search(r"\{\s*\w+:", s), (i, "no flow mappings: one key per line", line)
        m = re.match(r"^(?:- )?(\w+): (.+)$", s)
        if m and m.group(1) in LABEL_KEYS:
            v = m.group(2)
            assert v.startswith('"') and v.endswith('"') or v in (">-", "|-"), (i, line)


def test_no_mapping_in_portfolio_yml_has_a_stray_key():
    p = portfolio()
    allowed = {"images": {"src", "alt", "kind", "caption"}, "proof": {"label", "url"},
               "datasets": {"name", "url", "note"}, "install": {"cmd", "note"}}
    for field, keys in allowed.items():
        for item in p.get(field, []):
            assert set(item) <= keys, (field, item)
            assert all(isinstance(v, str) and v for v in item.values()), (field, item)


# ---- rule 3: lead with the most useful true result; failures prominent ------------------------------------------------

def test_the_headline_is_the_adapter_gain_from_the_committed_promotion():
    pr = j(PROMOTION)
    assert pr["promote"] and pr["rule"]["min_gain"] == 5.0
    h = portfolio()["headline"]
    assert h["value"] == f"+{pr['gain']:.2f} points"
    d = pr["detail"]
    assert f"{d['base_exec_acc']:.2f} to {d['adapter_exec_acc']:.2f}" in h["label"]
    assert "at least 5 pre-registered (pass)" in h["label"]
    assert f"{pr['ci_low']:.2f} to {pr['ci_high']:.2f}" in h["note"]
    assert "Multi-LoRA serving failed" in h["note"]


def test_the_serving_fail_is_the_first_metric_and_a_failed_eval():
    s = j(SERVING)
    assert s["verdict"] == "FAIL"
    p = portfolio()
    first = p["metrics"][0]
    ov = s["overhead"]["multi"]
    assert first["value"] == f"+{ov['1']['p50']['e2e'] * 100:.1f}% to +{ov['4']['p50']['e2e'] * 100:.1f}%"
    assert "(fail)" in first["label"]
    (ev,) = [e for e in p["story"]["evals"] if e["name"].startswith("Multi-LoRA serving")]
    assert ev["status"] == "fail" and "20%" in ev["result"]
    assert any("failed" in x and "Multi-LoRA" in x for x in p["story"]["impact"][:2])
    cs = case_study()
    failed = cs[cs.index("## What failed"):cs.index("## Cost and how to reproduce")]
    assert "Multi-LoRA serving failed" in failed and "+138.4%" in failed


def test_failures_are_never_softened():
    p = portfolio()
    statuses = [e["status"] for e in p["story"]["evals"]]
    assert statuses.count("fail") == 1 and "pass" in statuses
    soft = re.compile(r"\b(?:nearly|almost|just missed|slightly over|minor miss|only just)\b", re.IGNORECASE)
    assert [s for _, s in rendered_strings(p) if soft.search(s)] == []
    assert not soft.search(case_study())


# ---- rule 4: what the results show ------------------------------------------------------------------------------------

SHOW_START = "What the results show someone deciding how to train and serve adapters"


def test_what_the_results_show_is_on_the_page_in_the_case_study_and_the_readme_and_quotes_the_results():
    (line,) = [x for x in portfolio()["story"]["impact"] if x.startswith(SHOW_START)]
    sc, me, ga, se = (j(ROOT / "results" / f) for f in ("n31/scaling.json", "n41/methods.json", "n51/gate.json",
                                                       "n51/serving.json"))
    pr = j(PROMOTION)
    q = me["qlora_vs_lora"]
    want = [f"+{pr['gain']:.2f} points", f"{sc['efficiency']:.3f}", f"{abs(q['exec_acc_diff']):.2f} points",
            f"{q['memory_saving_mb']:.0f} MiB", f"{q['speed_ratio']:.3f}",
            f"+{ga['decisions']['bad']['gain']:.2f} points",
            f"{se['overhead']['multi']['1']['p50']['e2e'] * 100:.1f}%",
            f"{se['overhead']['multi']['4']['p50']['e2e'] * 100:.1f}%"]
    for w in want:
        assert w in line, w
    assert "on this text-to-SQL task" in line and "20%" in line
    over = re.compile(r"\b(?:always|guarantee|production|at scale|any model|best practice|proves?)\b", re.IGNORECASE)
    assert not over.search(line)
    for doc in ("docs/case-study.md", "README.md"):
        flat = " ".join((ROOT / doc).read_text().split())
        assert line in flat, doc


# ---- rule 5: plain operational lessons ----------------------------------------------------------------------------------

WORKFLOW = re.compile(r"orchestrat|\bsessions?\b|verifier|reviewer|\bbuilder\b|blocker|\bminors?\b|question widget|"
                      r"pre-run review|(?<![-\w])node\b|\b[NW]\d\.\d\b", re.IGNORECASE)


def test_lessons_and_rendered_text_are_plain_operational_words():
    p = portfolio()
    assert [s for _, s in rendered_strings(p) if WORKFLOW.search(s)] == []
    assert not WORKFLOW.search(case_study())
    learnings = p["story"]["learnings"]
    assert len(learnings) >= 4
    joined = " ".join(x["lesson"] + " " + x["now"] for x in learnings)
    for topic in ("torchao", "process", "sorted"):
        assert topic in joined, topic


# ---- rule 6: how-i-built-it.md -------------------------------------------------------------------------------------

def test_how_i_built_it_exists_is_linked_and_reads_plainly():
    text = how_built()
    assert portfolio()["links"]["howBuilt"] == f"{REPO}/blob/main/docs/how-i-built-it.md"
    for part in ("Tests first", "Thresholds before measurements", "Independent checks", "Every number from a file",
                 "The Kaggle runs"):
        assert part in text, part
    assert ID.findall(text) == []
    assert not re.search(r"orchestrat|question widget", text, re.IGNORECASE)


# ---- rule 7: the system design diagram ---------------------------------------------------------------------------------

LEGEND = {"built": "built and tested here (Kaggle T4)", "nb": "not built here"}


def test_the_system_design_shows_the_train_evaluate_promote_serve_path_and_what_is_not_built():
    svg, boxes = diagrams.BUILDERS["system-design.svg"]()
    text = " ".join(svg_texts("system-design.svg"))
    for part in ("Train", "Evaluate", "Promote", "Serve", "LoRA", "QLoRA", "DDP", "run registry", "vLLM",
                 "multi-LoRA", "latency benchmark", "Dashboard"):
        assert part in text, part
    assert {b.kind for b in boxes} == {"built", "nb"}
    nb = " ".join(b.title for b in boxes if b.kind == "nb").lower()
    for part in ("registry", "autoscaling", "multi-node", "canary"):
        assert part in nb, part
    order = [b.id for b in boxes if b.kind == "built"]
    assert order.index("train") < order.index("evaluate") < order.index("promote") < order.index("serve")


def test_the_system_design_legend_is_solid_for_built_and_dashed_for_not_built():
    svg = (ROOT / "docs" / "assets" / "system-design.svg").read_text()
    texts = svg_texts("system-design.svg")
    for kind, label in LEGEND.items():
        assert label in texts, label
        assert re.search(rf'<rect class="box {kind}" x="[\d.]+" y="[\d.]+" width="14" height="14"', svg), kind
    style = re.search(r"<style>(.*?)</style>", svg, re.DOTALL).group(1)
    nb = re.search(r"\.nb\{([^}]*)\}", style).group(1)
    built = re.search(r"\.built\{([^}]*)\}", style).group(1)
    assert "stroke-dasharray" in nb and "stroke-dasharray" not in built


def test_the_system_design_claims_no_production_scale():
    joined = " ".join(svg_texts("system-design.svg")).lower()
    for word in ("production", "hyperscale", "fleet", "at scale", "thousands", "data centre", "datacenter",
                 "cluster of"):
        assert word not in joined, word


def test_the_page_and_readme_show_the_system_design_first():
    p = portfolio()
    assert p["links"]["architecture"] == f"{REPO}/blob/main/docs/assets/system-design.svg"
    arch = [im for im in p["images"] if im["kind"] == "architecture"]
    assert arch[0] is p["images"][0] and arch[0]["src"] == "docs/assets/system-design.svg"
    assert "not built" in arch[0]["caption"] and "dashed" in arch[0]["caption"]
    (exp,) = [im for im in p["images"] if im["src"] == "docs/assets/architecture.svg"]
    assert exp["kind"] == "architecture"
    assert exp["alt"].startswith("How the experiment is built") and exp["caption"].startswith(
        "How the experiment is built")
    readme = (ROOT / "README.md").read_text()
    sec = readme[readme.index("## Architecture"):readme.index("## Walkthrough")]
    assert sec.index("docs/assets/system-design.svg") < sec.index("docs/assets/architecture.svg")
    assert "How the experiment is built" in sec


# ---- rule 8: a caveat word once at the top, then lowercase ---------------------------------------------------------------

ACRONYMS = {"CUDA", "NCCL", "TTFT", "TPOT", "JSON", "YAML", "PEFT", "NVIDIA", "HTML", "DDP", "GPU", "GPUS", "CPU",
            "SQL", "FSDP", "MIB", "LORA", "QLORA", "SQLITE", "README", "PRD", "AWQ", "NF4", "CSS", "SVG", "GIF",
            "HTTP", "API", "PCIE", "RLHF"}


def caps(text: str) -> set[str]:
    return {w for w in re.findall(r"\b[A-Z][A-Z-]{3,}\b", text)} - ACRONYMS


def test_no_shouting_capitals_on_the_page_the_case_study_or_the_diagrams():
    p = portfolio()
    assert [(path, caps(s)) for path, s in rendered_strings(p) if caps(s)] == []
    assert caps(case_study()) == set()
    assert caps(how_built()) == set()
    for name in diagrams.BUILDERS:
        assert caps(" ".join(svg_texts(name))) == set(), name


def test_the_caveat_is_said_once_at_the_top():
    p = portfolio()
    top = p["tagline"] + " " + p["story"]["overview"]
    assert "synthetic" in top and ("single" in top or "one or two" in top)
    cs = case_study()
    intro = cs[:cs.index("\n## ")]
    assert "synthetic" in intro and "small-scale" in intro.lower()
