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
    "-0.70 points": "at most 2 points below LoRA pre-registered (pass)",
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
MIXING = "mixing three adapters in a batch roughly doubled the decode step again at concurrency 4 and 16"


def results(name: str) -> dict:
    return j(ROOT / "results" / name)


def show_line() -> str:
    (line,) = [x for x in portfolio()["story"]["impact"] if x.startswith(SHOW_START)]
    return line


def expected_show_numbers() -> list[str]:
    """Every number of the results line, in order, from the field it names (verifier minor 1, 2026-12-11)."""
    pr, rp, sc, me, ga, se = (results(f) for f in ("n21/promotion.json", "n21/repeatability.json", "n31/scaling.json",
                                                  "n41/methods.json", "n51/gate.json", "n51/serving.json"))
    q = me["qlora_vs_lora"]
    assert q["exec_acc_diff"] < 0  # the line says "below LoRA", so it shows the size of a negative difference
    single = [se["overhead"]["single"][lv]["p50"]["e2e"] * 100 for lv in ("1", "4", "16")]
    return [f"+{pr['gain']:.2f}", f"{rp['abs_diff']:.2f}", f"{sc['efficiency']:.3f}",
            f"{sc['runs']['run-2gpu']['time_to_target']['wall_s']:,.0f}",
            f"{sc['runs']['run-1gpu']['time_to_target']['wall_s']:,.0f}",
            f"{abs(q['exec_acc_diff']):.2f}", f"{q['memory_saving_mb']:.0f}", f"{q['speed_ratio']:.3f}",
            f"+{ga['decisions']['bad']['gain']:.2f}",
            f"{se['overhead']['multi']['1']['p50']['e2e'] * 100:.1f}%",
            f"{se['overhead']['multi']['4']['p50']['e2e'] * 100:.1f}%",
            f"{se['criteria']['threshold'] * 100:.0f}%", f"{min(single):.1f}%", f"{max(single):.1f}%",
            str(se["levels"][1]), str(se["levels"][2])]


def show_numbers(line: str) -> list[str]:
    import test_n61_docs as docs  # the docs' number reader

    return docs.numbers_in(line)


def test_every_number_in_the_results_line_is_its_named_field():
    line = show_line()
    assert show_numbers(line) == expected_show_numbers()
    assert "on this text-to-SQL task" in line and "peak allocated memory" in line and MIXING in line
    over = re.compile(r"\b(?:always|guarantee|production|at scale|any model|best practice|proves?)\b", re.IGNORECASE)
    assert not over.search(line)


def test_the_trace_catches_the_verifiers_coincidences_and_a_sign_flip():
    line = show_line()
    for old, new in (("landed 0.08", "landed 0.09"), ("scored 0.70 points", "scored +0.70 points"),
                     ("0.849 of ideal", "0.84 of ideal"), ("1,324 s", "2.75 s"), ("added 138.4%", "added 38.4%")):
        assert old in line, old
        assert show_numbers(line.replace(old, new)) != expected_show_numbers(), new


def test_the_results_line_is_on_the_page_once_and_in_the_readme_and_the_case_study_refers_back():
    line = show_line()
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert line in readme
    rendered = [s for _, s in rendered_strings(portfolio())]
    assert sum(s == line for s in rendered) == 1
    cs = " ".join(case_study().split())
    assert SHOW_START not in cs and "most of it" not in cs.lower()
    assert "summary at the top" in cs


def test_the_serving_overhead_is_not_called_mostly_lora_itself():
    """Blocker of 2026-12-11: at concurrency 4 and 16 one adapter is less than half of the three-adapter overhead."""
    ov = results("n51/serving.json")["overhead"]
    share = {lv: ov["single"][lv]["p50"]["e2e"] / ov["multi"][lv]["p50"]["e2e"] for lv in ("1", "4", "16")}
    assert share["1"] > 0.9 and share["4"] < 0.5 and share["16"] < 0.5
    claim = re.compile(r"most of it from LoRA|not the number of adapters|most of the (?:cost|overhead) is LoRA",
                       re.IGNORECASE)
    texts = [s for _, s in rendered_strings(portfolio())] + [
        (ROOT / f).read_text() for f in ("README.md", "docs/case-study.md", "docs/how-i-built-it.md",
                                         "site/index.html", "specs/N5.1-promotion-multilora/RUN-STATE.md")]
    assert [m.group(0) for t in texts for m in claim.finditer(" ".join(t.split()))] == []
    for doc in ("README.md", "docs/case-study.md"):
        assert "decode step again at concurrency 4 and 16" in " ".join((ROOT / doc).read_text().split()), doc


def test_the_headline_and_metrics_numbers_are_their_named_fields():
    pr, sc, me, ga, se = (results(f) for f in ("n21/promotion.json", "n31/scaling.json", "n41/methods.json",
                                              "n51/gate.json", "n51/serving.json"))
    p = portfolio()
    h = p["headline"]
    d = pr["detail"]
    assert show_numbers(h["value"]) == [f"+{pr['gain']:.2f}"]
    assert show_numbers(h["label"]) == [f"{d['base_exec_acc']:.2f}", f"{d['adapter_exec_acc']:.2f}",
                                        f"{pr['rule']['min_gain']:.0f}"]
    assert show_numbers(h["note"]) == [f"{pr['rule']['ci_level'] * 100:.0f}%", f"{pr['ci_low']:.2f}",
                                       f"{pr['ci_high']:.2f}", f"{d['n']:,}"]
    q = me["qlora_vs_lora"]
    ov = se["overhead"]["multi"]
    lv = [str(x) for x in se["levels"]]
    want = [
        ([f"+{ov['1']['p50']['e2e'] * 100:.1f}%", f"+{ov['4']['p50']['e2e'] * 100:.1f}%"],
         lv + [f"{se['criteria']['threshold'] * 100:.0f}%"]),
        ([f"{sc['efficiency']:.3f}"], [f"{sc['threshold']:.2f}"]),
        ([f"{q['exec_acc_diff']:.2f}"], [f"{q['exec_acc_diff_ci'][0]:.2f}", f"{q['exec_acc_diff_ci'][1]:.2f}",
                                         f"{me['criteria']['quality']['ci_margin']:.0f}"]),
        ([f"+{ga['decisions']['bad']['gain']:.2f}"], []),
        (["$0"], []),
    ]
    for m, (value, label) in zip(p["metrics"], want, strict=True):
        assert show_numbers(m["value"]) == value, m
        assert [n for n in show_numbers(m["label"]) if n not in ("1", "4", "16")] == [
            n for n in label if n not in ("1", "4", "16")], m


SCOPED = re.compile(r"https://github\.com/biplob819/train-to-serve/blob/main/(results/[\w./-]+\.json)$")


def scoped_items():
    """Each story item that links one committed results file, with the file."""
    st = portfolio()["story"]
    for group in (st["evals"], st["improvements"], st["pain"]["evidence"]):
        for item in group:
            m = SCOPED.match(item.get("url", ""))
            if m:
                yield item, m.group(1)


def test_each_linked_item_quotes_only_numbers_from_the_file_it_links():
    import test_n61_docs as docs

    items = list(scoped_items())
    assert len(items) >= 10
    bad = {}
    for item, src in items:
        c = docs.Corpus(list(docs._leaves(j(ROOT / src))))
        text = " ".join(v for k, v in item.items() if k != "url" and isinstance(v, str))
        miss = docs.unsourced(docs.numbers_in(text), c)
        if miss:
            bad[item.get("name") or item.get("metric") or item.get("text")[:40]] = (src, miss)
    assert bad == {}


def test_the_scoped_check_catches_a_number_from_another_file():
    import test_n61_docs as docs

    gate = docs.Corpus(list(docs._leaves(j(ROOT / "results" / "n51" / "gate.json"))))
    assert docs.unsourced(["+0.67", "0.17", "1.17"], gate) == []
    assert docs.unsourced(["0.849", "+138.4%", "-0.67"], gate) == ["0.849", "+138.4%", "-0.67"]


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


# ---- rule 7: the system design diagram, the decision view (owner's review of 2026-12-11) -----------------------------
# "The system design and architecture diagram looks similar. Arch diagram audience is Tech. System design is for PM
# and AI architect." The system design shows the decisions, their trade-offs and outcomes in words; the architecture
# (tests/test_n61_docs.py) shows the components, interfaces and data with their pinned versions.

LEGEND = {"built": "built and tested here (Kaggle T4 or laptop)", "nb": "not built here"}


def boxes_text(name: str) -> dict[str, str]:
    """Each box's visible text, title and lines joined by spaces, by box id."""
    _, boxes = diagrams.BUILDERS[name]()
    return {b.id: " ".join([b.title, *b.lines]) for b in boxes}


def test_the_system_design_is_the_decision_view():
    _, boxes = diagrams.BUILDERS["system-design.svg"]()
    text = " ".join(" ".join(svg_texts("system-design.svg")).split())
    title = (ROOT / "docs" / "assets" / "system-design.svg").read_text()
    assert "decisions" in re.search(r"<title>(.*?)</title>", title).group(1)
    for part in ("Job to be done", "tune a small open model for one task", "serve it cheaply",
                 "How to train", "LoRA on one GPU", "DDP on two GPUs", "QLoRA",
                 "How to know it is better", "held-out", "promotion gate", "set before any run", "blocks",
                 "How to serve", "one adapter", "several adapters on one server",
                 "Trade-off and outcome"):
        assert part.lower() in text.lower(), part
    assert {b.kind for b in boxes} == {"job", "built", "nb"}
    order = [b.id for b in boxes if b.kind == "built"]
    assert order.index("train") < order.index("gate") < order.index("serve")
    nb = " ".join(" ".join([b.title, *b.lines]) for b in boxes if b.kind == "nb").lower()
    for part in ("registry with sign-off", "canary on live traffic", "tuned", "kernels", "autoscaling"):
        assert part in nb, part


def test_the_system_design_outcomes_are_the_published_results():
    """Every outcome phrase is traced to its results field; the multi-LoRA wording is the corrected one."""
    pr, sc, me, ga, se = (results(f) for f in ("n21/promotion.json", "n31/scaling.json", "n41/methods.json",
                                              "n51/gate.json", "n51/serving.json"))
    q = me["qlora_vs_lora"]
    multi = [se["overhead"]["multi"][lv]["p50"]["e2e"] * 100 for lv in ("1", "4", "16")]
    single = [se["overhead"]["single"][lv]["p50"]["e2e"] * 100 for lv in ("1", "4", "16")]
    promoted = sorted((d["gain"] for d in ga["decisions"].values() if d["promote"]), reverse=True)
    out = boxes_text("system-design.svg")
    train, gate, serve = out["train-out"], out["gate-out"], out["serve-out"]
    assert f"+{pr['gain']:.2f} points" in train
    assert "a second GPU helped, but short of ideal" in train.lower() and f"{sc['efficiency']:.3f} of ideal" in train
    assert q["memory_saving_mb"] > 0 and q["speed_ratio"] < 1 and q["exec_acc_diff"] < 0
    assert "QLoRA saved little memory and was slower" in train
    assert f"{q['memory_saving_mb']:.0f} MiB" in train and f"{q['speed_ratio']:.3f} of LoRA's speed" in train
    assert f"{abs(q['exec_acc_diff']):.2f} points lower" in train
    bad = ga["decisions"]["bad"]
    assert not bad["promote"] and ga["blocked_bad"] and "the gate caught the corrupted adapter" in gate.lower()
    assert f"+{bad['gain']:.2f} points, blocked" in gate
    assert ", ".join(f"+{g:.2f}" for g in promoted[:-1]) + f" and +{promoted[-1]:.2f}" in gate
    assert ga["default"] == "run-a" and "LoRA on one GPU, became the default" in gate
    assert se["verdict"] == "FAIL"
    assert "far more latency than the bar" in serve
    assert f"+{min(multi):.1f}% to +{max(multi):.1f}%" in serve
    assert f"at most {se['criteria']['threshold'] * 100:.0f}%" in serve
    assert f"one adapter alone added {min(single):.1f}% to {max(single):.1f}%" in serve
    assert "partly LoRA itself" in serve and MIXING in serve
    claim = re.compile(r"mostly lora|most of it from lora|most of the (?:cost|overhead) is lora", re.IGNORECASE)
    assert not claim.search(serve)


def test_the_system_design_quotes_only_committed_numbers_and_no_versions_or_libraries():
    import test_n61_docs as docs

    text = " ".join(svg_texts("system-design.svg"))
    assert len(docs.numbers_in(text)) >= 15
    assert docs.unsourced(docs.numbers_in(text)) == []
    assert not re.search(r"\bv?\d+\.\d+\.\d+\b|==|\bv\d", text)  # no library versions
    libs = re.compile(r"vllm|pytorch|torch|peft|bitsandbytes|sqlite|nccl|ibench|safetensors|transformers|openai|"
                      r"hugging ?face|github|qwen|cuda|http|venv|zip", re.IGNORECASE)
    assert libs.findall(text) == []
    assert not re.search(r"\b[\w-]+\.[a-z]{2,5}\b", text.replace("e.g.", ""))  # no file or module names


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


def test_the_page_and_readme_show_the_decision_view_first_then_the_build_view():
    p = portfolio()
    assert p["links"]["architecture"] == f"{REPO}/blob/main/docs/assets/system-design.svg"
    first = p["images"][0]
    assert first["kind"] == "system" and first["src"] == "docs/assets/system-design.svg"  # labelled "System design" on the page
    assert first["caption"].startswith("The decision view")
    assert "not built" in first["caption"] and "dashed" in first["caption"]
    (exp,) = [im for im in p["images"] if im["src"] == "docs/assets/architecture.svg"]
    assert exp["kind"] == "architecture"
    assert exp["alt"].startswith("How it is built") and exp["caption"].startswith("The build view, for engineers")
    readme = (ROOT / "README.md").read_text()
    sec = readme[readme.index("## Architecture"):readme.index("## Walkthrough")]
    assert sec.index("docs/assets/system-design.svg") < sec.index("docs/assets/architecture.svg")
    assert "decision view" in sec and "build view" in sec and "How it is built" in sec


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
    assert "synthetic" in top and "one or two" in top and "Small-scale by design" in p["story"]["overview"]
    rendered = " ".join(s for _, s in rendered_strings(p)) + " " + case_study()
    assert rendered.lower().count("small-scale") == 1  # the overview only; the case study does not repeat it
