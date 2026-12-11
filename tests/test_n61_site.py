"""N6.1: the static dashboard (site/index.html) shows only numbers read from committed files.

The checker here resolves every traced element on its own (its own JSON pointer walk, its own compute-log parser), so
a bug in t2s.site's resolver cannot agree with itself. A digit in the visible text outside a traced element or an
identifier (<code>, or an SVG label with class "id") fails.
"""

from __future__ import annotations

import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from t2s import site

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "site" / "index.html"
VOID = {"meta", "br", "hr", "img", "input", "link"}
SERVING = "results/n51/serving.json"
GATE = "results/n51/gate.json"
SCALING = "results/n31/scaling.json"
METHODS = "results/n41/methods.json"


def git_tracked(root: Path) -> set[str]:
    return set(subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.splitlines())


def cost_table(text: str) -> dict:
    rows = [r for r in text.splitlines() if r.startswith("| ")]
    head = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    out = []
    for r in rows[1:]:
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        if set("".join(cells)) <= set("- "):
            continue  # the separator row
        out.append(dict(zip(head, cells, strict=True)))
    return {"rows": out}


def read_source(root: Path, src: str):
    p = root / src
    if src == "docs/compute-log.md":
        return cost_table(p.read_text())
    if src.endswith(".json"):
        return json.loads(p.read_text())
    if src.endswith(".jsonl"):
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    raise AssertionError(f"unknown source kind {src}")


NONE = object()


def walk(node, parts):
    if not parts:
        return node
    k, rest = parts[0], parts[1:]
    if k == "*":
        vals = node if isinstance(node, list) else list(node.values())
        return [v for v in (walk(x, rest) for x in vals) if v is not NONE]
    if isinstance(node, list):
        i = int(k)
        return walk(node[i], rest) if -len(node) <= i < len(node) else NONE
    return walk(node[k], rest) if isinstance(node, dict) and k in node else NONE


def pointer(ptr: str) -> list[str]:
    return [p.replace("~1", "/").replace("~0", "~") for p in ptr[1:].split("/")]


def expected_text(doc, attrs: dict) -> str | None:
    v = walk(doc, pointer(attrs["data-ptr"]))
    if v is NONE:
        return None
    agg = attrs.get("data-agg")
    if agg == "count":
        v = len(v)
    elif agg:
        v = {"sum": sum, "max": max, "min": min}[agg](float(x) for x in v)
    fmt = attrs["data-fmt"]
    if fmt == "s":
        return str(v)
    assert not isinstance(v, bool) and v is not None, attrs
    x = float(v) * float(attrs.get("data-scale", 1))
    if fmt.endswith("d"):
        assert x == int(x), attrs
        return format(int(x), fmt)
    return format(x, fmt)


class Reader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, dict]] = []
        self.traced: list[tuple[dict, list[str]]] = []
        self.loose: list[str] = []
        self.visible: list[str] = []  # every visible text outside a traced element
        self.elements: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.elements.append((tag, a))
        if tag in VOID:
            return
        self.stack.append((tag, a))
        if "data-src" in a and "data-fmt" in a:
            self.traced.append((a, []))

    def handle_startendtag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        while self.stack:
            t, _ = self.stack.pop()
            if t == tag:
                break

    def handle_data(self, data):
        if any(t == "style" for t, _ in self.stack):
            return
        for t, a in reversed(self.stack):
            if "data-src" in a and "data-fmt" in a:
                for ta, texts in reversed(self.traced):
                    if ta is a:
                        texts.append(data)
                        return
            if t == "code" or "id" in a.get("class", "").split():
                return
        self.visible.append(data)
        if re.search(r"\d", data):
            self.loose.append(data.strip())


def parse(text: str) -> Reader:
    r = Reader()
    r.feed(text)
    return r


def page_problems(text: str, root: Path, tracked: set[str]) -> list[str]:
    r = parse(text)
    problems = [f"untraced number in text: {t[:80]!r}" for t in r.loose]
    docs: dict[str, object] = {}
    for attrs, texts in r.traced:
        src = attrs["data-src"]
        if not (src.startswith("results/") or src == "docs/compute-log.md"):
            problems.append(f"source outside results/: {src}")
            continue
        if src not in tracked:
            problems.append(f"source not committed: {src}")
            continue
        if src not in docs:
            docs[src] = read_source(root, src)
        want = expected_text(docs[src], attrs)
        got = "".join(texts)
        if want is None:
            problems.append(f"{src} has nothing at {attrs['data-ptr']}")
        elif got != want:
            problems.append(f"{src} {attrs['data-ptr']}: page shows {got!r}, the file gives {want!r}")
    return problems


# ---- the committed page --------------------------------------------------------------------------------------------

def test_every_number_on_the_page_is_traced_to_a_committed_result():
    text = PAGE.read_text()
    assert page_problems(text, ROOT, git_tracked(ROOT)) == []
    r = parse(text)
    assert len(r.traced) >= 200, len(r.traced)  # the page is mostly numbers; a near-empty page is not a pass
    srcs = {a["data-src"] for a, _ in r.traced}
    for f in (SERVING, GATE, SCALING, METHODS, "results/n21/promotion.json", "results/n21/repeatability.json",
              "docs/compute-log.md"):
        assert f in srcs, f
    assert sum(s.endswith("train_metrics.jsonl") for s in srcs) == 6  # every run's last loss


def test_the_checker_fails_an_untraced_digit_a_wrong_value_and_an_uncommitted_source():
    tracked = git_tracked(ROOT)
    good = (f'<p>Efficiency <span class="n" data-src="{SCALING}" data-ptr="/efficiency" '
            f'data-fmt=".3f">0.849</span>, <code>N3.1</code>.</p>')
    assert page_problems(good, ROOT, tracked) == []
    assert page_problems(good.replace(", <code>", " on 2 GPUs, <code>"), ROOT, tracked) != []
    assert page_problems(good.replace("/efficiency", "/efficiencies"), ROOT, tracked) != []
    assert page_problems(good.replace(">0.849<", ">0.850<"), ROOT, tracked) != []
    assert page_problems(good.replace(SCALING, "results/n31/nope.json"), ROOT, tracked) != []
    assert page_problems(good.replace(SCALING, "README.md"), ROOT, tracked) != []
    svg = '<svg><text class="lbl">run-2gpu</text></svg>'
    assert page_problems(svg, ROOT, tracked) != []
    assert page_problems(svg.replace('"lbl"', '"lbl id"'), ROOT, tracked) == []


def test_the_committed_page_is_a_fresh_build():
    assert site.build(ROOT) == PAGE.read_text(), "site/index.html is stale: run make site"


def test_the_page_makes_no_external_request():
    text = PAGE.read_text()
    r = parse(text)
    assert not any(t in ("script", "link", "img", "iframe", "object", "embed") for t, _ in r.elements)
    for tag, a in r.elements:
        for k, v in a.items():
            if k in ("src", "srcset", "data", "action", "poster") or (k == "href" and tag != "a"):
                raise AssertionError(f"{tag} {k}={v}")
            assert not k.startswith("on"), (tag, k)  # no inline handlers either
    assert "url(" not in text and "@import" not in text
    links = [a["href"] for t, a in r.elements if t == "a"]
    assert links and all(h == site.REPO or h.startswith(("#", site.REPO + "/")) for h in links), links


def test_the_page_has_every_section_of_the_tech_spec():
    text = PAGE.read_text()
    for sec in ("verdicts", "scaling", "runs", "quality", "serving", "cost"):
        assert f'<section id="{sec}">' in text, sec


# ---- verdicts ------------------------------------------------------------------------------------------------------

def verdict_rows() -> dict[str, str]:
    r = parse(PAGE.read_text())
    return {a["data-verdict"]: a["data-status"] for t, a in r.elements if t == "tr" and "data-verdict" in a}


def test_every_preregistered_verdict_is_shown_as_published_and_the_serving_fail_is_visible():
    j = lambda f: json.loads((ROOT / f).read_text())
    want = {
        "adapter-gain": "pass" if j("results/n21/promotion.json")["promote"] else "fail",
        "rerun": "pass" if j("results/n21/repeatability.json")["within_tolerance"] else "fail",
        "scaling": j(SCALING)["verdict"].lower(),
        "qlora-quality": j(METHODS)["verdict"].lower(),
        "gate": j(GATE)["verdict"].lower(),
        "serving": j(SERVING)["verdict"].lower(),
    }
    assert verdict_rows() == want
    assert want["serving"] == "fail" and list(want.values()).count("pass") == 5
    text = PAGE.read_text()
    verdicts = text[text.index('<section id="verdicts">'):text.index('<section id="scaling">')]
    assert '<tr data-verdict="serving" data-status="fail">' in verdicts
    assert 'class="chip fail"' in verdicts and verdicts.count('class="chip fail"') == 1
    # the fail row is the first row of the table: a reader meets it before the passes
    first = re.search(r'<tr data-verdict="([\w-]+)"', verdicts).group(1)
    assert first == "serving"


def test_the_serving_section_shows_each_level_against_the_threshold_with_its_verdict():
    r = parse(PAGE.read_text())
    shown = {a["data-ptr"]: "".join(t) for a, t in r.traced if a["data-src"] == SERVING}
    serving = json.loads((ROOT / SERVING).read_text())
    for lvl in ("1", "4", "16"):
        ov = serving["overhead"]["multi"][lvl]["p50"]["e2e"]
        assert shown[f"/overhead/multi/{lvl}/p50/e2e"] == format(ov * 100, "+.1f")
        assert shown[f"/verdict_levels/{lvl}/value"] == format(ov * 100, "+.1f")
        for setup in ("base", "single", "multi", "base-again"):
            assert f"/setups/{setup}/{lvl}/p50/e2e" in shown, (setup, lvl)
            assert f"/setups/{setup}/{lvl}/n_failed" in shown, (setup, lvl)
    assert shown["/criteria/threshold"] == "20"
    assert shown["/verdict"] == "FAIL"


# ---- charts --------------------------------------------------------------------------------------------------------

def charts(kind: str) -> list[tuple[dict, list[tuple[str, dict]]]]:
    """Each <svg data-chart=kind> with the elements inside it."""
    r = parse(PAGE.read_text())
    out, cur = [], None
    for tag, a in r.elements:
        if tag == "svg":
            cur = (a, []) if a.get("data-chart") == kind else None
            if cur:
                out.append(cur)
        elif cur is not None:
            cur[1].append((tag, a))
    return out


def points(s: str) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in (p.split(",") for p in s.split())]


def test_each_loss_curve_is_every_step_of_its_run():
    (svg, inner), = charts("loss")
    lines = [a for t, a in inner if t == "polyline"]
    assert len(lines) == 6
    x0, w, ybase, h = (float(svg[k]) for k in ("data-x0", "data-w", "data-ybase", "data-h"))
    smax, lmax = float(svg["data-steps"]), float(svg["data-lmax"])
    tracked = git_tracked(ROOT)
    all_losses = []
    for a in lines:
        assert a["data-src"] in tracked and a["data-src"].endswith("/train_metrics.jsonl")
        rows = read_source(ROOT, a["data-src"])
        all_losses += [r["loss"] for r in rows]
        pts = points(a["points"])
        assert len(pts) == len(rows) == 1000
        for r, (x, y) in zip(rows, pts, strict=True):
            assert x == pytest.approx(x0 + r["step"] / smax * w, abs=0.01)
            assert y == pytest.approx(ybase - r["loss"] / lmax * h, abs=0.01)
    assert lmax >= max(all_losses)  # nothing drawn above the frame
    # each line carries its filter classes: method and GPU count
    classes = sorted(a["class"] for a in lines)
    assert classes == sorted(["run m-lora g-1", "run m-lora g-1", "run m-lora g-1", "run m-lora g-2",
                              "run m-lora g-1", "run m-qlora g-1"])


def test_the_runs_can_be_filtered_by_method_and_gpu_count_without_script():
    text = PAGE.read_text()
    r = parse(text)
    boxes = {a["id"] for t, a in r.elements if t == "input" and a.get("type") == "checkbox"}
    assert boxes == {"f-lora", "f-qlora", "f-g1", "f-g2"}
    for box, cls in (("f-lora", "m-lora"), ("f-qlora", "m-qlora"), ("f-g1", "g-1"), ("f-g2", "g-2")):
        assert f"body:has(#{box}:not(:checked)) .{cls}" in text, box
    assert "<script" not in text


def test_scaling_bars_are_the_committed_rates_with_the_ideal_line_at_twice_one_gpu():
    (svg, inner), = charts("scaling")
    doc = json.loads((ROOT / SCALING).read_text())
    bars = {a["data-ptr"]: a for t, a in inner if t == "rect" and "data-ptr" in a}
    vmax, x0, w = float(svg["data-vmax"]), float(svg["data-x0"]), float(svg["data-w"])
    one = doc["runs"]["run-1gpu"]["steady_tokens_per_s"]
    for run in ("run-1gpu", "run-2gpu"):
        ptr = f"/runs/{run}/steady_tokens_per_s"
        assert float(bars[ptr]["width"]) == pytest.approx(doc["runs"][run]["steady_tokens_per_s"] / vmax * w,
                                                           abs=0.01)
    (ideal,) = [a for t, a in inner if t == "line" and a.get("class") == "ideal"]
    assert float(ideal["x1"]) == pytest.approx(x0 + 2 * one / vmax * w, abs=0.01)
    assert vmax >= 2 * one


def test_latency_bars_are_the_committed_p50s():
    (svg, inner), = charts("latency")
    doc = json.loads((ROOT / SERVING).read_text())
    bars = [a for t, a in inner if t == "rect" and "data-ptr" in a]
    assert len(bars) == 12  # four setups at three levels
    vmax, w = float(svg["data-vmax"]), float(svg["data-w"])
    for b in bars:
        v = walk(doc, pointer(b["data-ptr"]))
        assert float(b["width"]) == pytest.approx(v / vmax * w, abs=0.01), b
    assert vmax >= max(walk(doc, pointer(b["data-ptr"])) for b in bars)


def test_quality_bars_are_the_gate_scores_on_a_zero_to_hundred_scale():
    (svg, inner), = charts("quality")
    doc = json.loads((ROOT / GATE).read_text())
    bars = [a for t, a in inner if t == "rect" and "data-ptr" in a]
    assert {b["data-ptr"] for b in bars} == {"/base_exec_acc"} | {
        f"/decisions/{k}/exec_acc" for k in ("run-a", "run-2gpu", "run-qlora", "bad")}
    w = float(svg["data-w"])
    for b in bars:
        assert float(b["width"]) == pytest.approx(walk(doc, pointer(b["data-ptr"])) / 100 * w, abs=0.01)


# ---- calm wording --------------------------------------------------------------------------------------------------

ACRONYMS = {"CUDA", "NCCL", "TTFT", "TPOT", "JSON", "YAML", "SQLITE", "PEFT", "QLORA", "LORA", "NVIDIA", "HTML",
            "AWQ", "PCIE", "DDP", "GPU", "GPUS", "CPU", "SQL", "FSDP"}


def test_the_page_says_synthetic_once_at_the_top_and_nothing_in_capitals():
    text = PAGE.read_text()
    r = parse(text)
    words = {w for t in r.visible for w in re.findall(r"\b[A-Z][A-Z-]{3,}\b", t)}
    assert words - ACRONYMS == set(), words - ACRONYMS
    body = " ".join(r.visible)
    intro = body[:body.index("Pre-registered thresholds")]
    assert "synthetic" in intro and "small-scale" in intro.lower()


# ---- the builder ---------------------------------------------------------------------------------------------------

def test_the_builder_refuses_sources_outside_results_or_not_committed():
    s = site.Sources(ROOT)
    with pytest.raises(site.SiteError, match="results/"):
        s.doc("README.md")
    with pytest.raises(site.SiteError, match="results/"):
        s.doc("changelog.md")
    s.tracked = s.tracked - {SCALING}
    with pytest.raises(site.SiteError, match="not committed"):
        s.doc(SCALING)


def test_the_builder_resolver_matches_the_checker():
    s = site.Sources(ROOT)
    for src, ptr, fmt, agg, scale in (
            (SCALING, "/efficiency", ".3f", None, None),
            (SERVING, "/overhead/multi/4/p50/e2e", "+.1f", None, 100.0),
            ("results/n21/runs/run-a/train_metrics.jsonl", "/-1/loss", ".4f", None, None),
            ("docs/compute-log.md", "/rows/*/Cost (USD)", ".2f", "sum", None)):
        attrs = {"data-ptr": ptr, "data-fmt": fmt}
        if agg:
            attrs["data-agg"] = agg
        if scale:
            attrs["data-scale"] = repr(scale)
        assert site.shown(s.get(src, ptr), fmt, agg, scale) == expected_text(read_source(ROOT, src), attrs)
    with pytest.raises(site.SiteError):
        site.shown(2.5, "d")
    with pytest.raises(site.SiteError):
        site.shown(True, ".1f")
    with pytest.raises(site.SiteError):
        s.get(SCALING, "/runs/nope")


def test_make_site_builds_and_checks_the_page():
    mk = (ROOT / "Makefile").read_text()
    for target, cmd in (("site", "t2s.site build"), ("site-check", "t2s.site check")):
        m = re.search(rf"^{target}:.*\n((?:\t.*\n)+)", mk, re.MULTILINE)
        assert m and cmd in m.group(1), target
    assert site.main(["check"]) == 0


def test_the_page_shows_no_decision_or_lesson_ids_or_internal_tags():
    """The owner's page rule 1, applied to the dashboard: plain words, no ids, tags, commands or module names."""
    r = parse(PAGE.read_text())
    texts = r.visible + ["".join(t) for _, t in r.traced]
    bad = re.compile(r"\b[DL]-\d+\b|\bt2s-n\d|\bmake [a-z]|\bt2s\.[a-z]|\bibench\.[a-z]|\bkernel biplob819/")
    assert [t for t in texts if bad.search(t)] == []


def test_the_serving_verdict_is_shown_once():
    """Verifier minor 5 (2026-12-11): the serving intro showed the verdict twice ("fail FAIL")."""
    text = PAGE.read_text()
    serving = text[text.index('<section id="serving">'):text.index("<h2>", text.index('<section id="serving">') + 30)]
    intro = re.sub(r"<[^>]+>", "", serving[serving.index("<p>"):serving.index("</p>")])
    tail = intro[intro.index("Verdict:"):]
    assert len(re.findall(r"\bfail\b", tail, re.IGNORECASE)) == 1, tail
