"""System design, experiment and data-flow diagrams (N6.1), written as SVG from the boxes and arrows below.

    python -m t2s.diagrams build      # docs/assets/system-design.svg, architecture.svg, dataflow.svg
    python -m t2s.diagrams check      # exit 1 if a committed SVG differs from a fresh build

Plain SVG, no fonts or scripts loaded from anywhere; the text sizes assume a sans-serif at 13 px (about 7 px per
character), and tests/test_n61_docs.py checks every line fits its box at that width. The visible text is plain words:
no decision ids, commands, module names or repo paths (tests/test_n61_page.py scans it).
"""

from __future__ import annotations

import argparse
import html
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "assets"
CHAR_W = 7.0  # px per character at 13 px sans-serif, generous
LINE_H = 17
PAD = 10


@dataclass
class Box:
    id: str
    x: float
    y: float
    w: float
    title: str
    lines: list[str] = field(default_factory=list)
    kind: str = "built"

    @property
    def h(self) -> float:
        return PAD * 2 + LINE_H * (1 + len(self.lines))


@dataclass
class Group:
    x: float
    y: float
    w: float
    h: float
    title: str
    kind: str


@dataclass
class Arrow:
    a: str
    b: str
    label: str = ""
    side: str = "down"  # down | right | left | up


STYLE = """
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;font-size:13px;fill:#191919}
.t{font-weight:600}.small{font-size:11px;fill:#555555}.gt{font-weight:700;font-size:14px}
.box{stroke-width:1.5}.built{fill:#eef5fd;stroke:#257de0}.nb{fill:#ffffff;stroke:#8a8a8a;stroke-dasharray:6 4}
.cpu{fill:#f4f4f4;stroke:#666666}.gpu{fill:#eef5fd;stroke:#257de0}.data{fill:#e8f8f3;stroke:#00a888}
.out{fill:#fff1e8;stroke:#f47230}
.grp{fill:none;stroke-width:1.2;stroke-dasharray:2 3;stroke:#8a8a8a}.grp.lane{stroke:none}
.arrow{stroke:#444444;stroke-width:1.5;fill:none;marker-end:url(#head)}
"""


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def render(title: str, width: int, height: int, groups: list[Group], boxes: list[Box], arrows: list[Arrow],
           legend: list[tuple[str, str]], subtitle: tuple[str, ...] = (), extra_style: str = "") -> str:
    by = {b.id: b for b in boxes}
    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-label="{_esc(title)}">'),
           f"<title>{_esc(title)}</title><style>{STYLE}{extra_style}</style>",
           ('<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#444444"/></marker></defs>'),
           f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text class="gt" x="16" y="24">{_esc(title)}</text>']
    for i, line in enumerate(subtitle):
        out.append(f'<text class="small" x="16" y="{42 + 15 * i}">{_esc(line)}</text>')
    for g in groups:
        out.append(f'<rect class="grp {g.kind}" x="{g.x}" y="{g.y}" width="{g.w}" height="{g.h}" rx="10"/>')
        out.append(f'<text class="gt" x="{g.x + 12}" y="{g.y + 20}">{_esc(g.title)}</text>')
    for ar in arrows:
        a, b = by[ar.a], by[ar.b]
        if ar.side == "down":
            x1, y1, x2, y2 = a.x + a.w / 2, a.y + a.h, b.x + b.w / 2, b.y
            path = (f"M{x1},{y1} V{y2 - 2}" if abs(x1 - x2) <= 1
                    else f"M{x1},{y1} V{(y1 + y2) / 2} H{x2} V{y2 - 2}")
            lx, ly = max(x1, x2) + 6, (y1 + y2) / 2 + 4
        elif ar.side == "up":
            x1, y1, x2, y2 = a.x + a.w / 2, a.y, b.x + b.w / 2, b.y + b.h
            path = (f"M{x1},{y1} V{y2 + 2}" if abs(x1 - x2) <= 1
                    else f"M{x1},{y1} V{(y1 + y2) / 2} H{x2} V{y2 + 2}")
            lx, ly = max(x1, x2) + 6, (y1 + y2) / 2 + 4
        elif ar.side == "right":
            x1, y1, x2, y2 = a.x + a.w, a.y + a.h / 2, b.x, b.y + b.h / 2
            mid = (x1 + x2) / 2
            path = f"M{x1},{y1} H{mid} V{y2} H{x2 - 2}"
            lx, ly = x1 + 6, min(y1, y2) - 6
        else:  # left
            x1, y1, x2, y2 = a.x, a.y + a.h / 2, b.x + b.w, b.y + b.h / 2
            mid = (x1 + x2) / 2
            path = f"M{x1},{y1} H{mid} V{y2} H{x2 + 2}"
            lx, ly = x2 + 6, min(y1, y2) - 6
        out.append(f'<path class="arrow" d="{path}"/>')
        if ar.label:
            out.append(f'<text class="small" x="{lx}" y="{ly}">{_esc(ar.label)}</text>')
    for b in boxes:
        out.append(f'<rect class="box {b.kind}" x="{b.x}" y="{b.y}" width="{b.w}" height="{b.h}" rx="6"/>')
        out.append(f'<text class="t" x="{b.x + PAD}" y="{b.y + PAD + 13}">{_esc(b.title)}</text>')
        for i, line in enumerate(b.lines):
            out.append(f'<text x="{b.x + PAD}" y="{b.y + PAD + 13 + LINE_H * (i + 1)}">{_esc(line)}</text>')
    lx = 16
    for kind, label in legend:
        out.append(f'<rect class="box {kind}" x="{lx}" y="{height - 26}" width="14" height="14" rx="3"/>')
        out.append(f'<text class="small" x="{lx + 20}" y="{height - 15}">{_esc(label)}</text>')
        lx += 30 + CHAR_W * len(label)
    out.append("</svg>")
    return "\n".join(out) + "\n"


def stack(specs: list[tuple[str, str, list[str]]], x: float, y: float, w: float, kind: str,
          gap: float = 26) -> list[Box]:
    boxes = []
    for bid, title, lines in specs:
        b = Box(bid, x, y, w, title, lines, kind)
        boxes.append(b)
        y += b.h + gap
    return boxes


# ---- the system design: the decision view, for a PM or an AI architect ----------------------------------------------
# Decision-level, not implementation: the job to be done, three decisions with their options, the trade-off and
# outcome of each in words (every number from a committed results file, tests/test_n61_page.py), and what a larger
# deployment would add. No library names, versions or files: those are in the architecture (the build view).
# Solid blue = built and tested here, on Kaggle T4 GPUs or on a laptop; dashed grey = not built.

SYSTEM_LEGEND = [("built", "built and tested here (Kaggle T4 or laptop)"), ("nb", "not built here")]
SYSTEM_STYLE = ".job{fill:#fff7e0;stroke:#d9a400}"


def _rows(rows: list[list[list[Box]]], y: float, gap: float) -> float:
    """Place each row's columns (a column is a stack of boxes) centred on the row; return the bottom."""
    for row in rows:
        heights = [sum(b.h for b in col) + 12 * (len(col) - 1) for col in row]
        top = max(heights)
        for col, h in zip(row, heights, strict=True):
            cy = y + (top - h) / 2
            for b in col:
                b.y = cy
                cy += b.h + 12
        y += top + gap
    return y - gap


def system_design() -> tuple[str, list[Box]]:
    a, aw, b, bw, c, cw = 40, 340, 420, 500, 980, 250
    job = Box("job", a, 80, b + bw - a, "Job to be done", [
        "Tune a small open model for one task (questions to SQL) and serve it cheaply,",
        "on one or two free GPUs, without letting a worse adapter become the default."], "job")
    train = Box("train", a, 0, aw, "1. How to train?", [
        "LoRA on one GPU", "LoRA with DDP on two GPUs", "QLoRA: a four-bit base on one GPU"])
    gate = Box("gate", a, 0, aw, "2. How to know it is better?", [
        "score each adapter on held-out data", "with a promotion gate set before any run:",
        "a minimum gain, a confidence interval", "and a validity guard; it blocks a bad",
        "adapter from becoming the default"])
    serve = Box("serve", a, 0, aw, "3. How to serve?", [
        "one adapter per server, or", "several adapters on one server,", "sharing one GPU"])
    train_out = Box("train-out", b, 0, bw, "Trade-off: speed, memory and accuracy", [
        "LoRA on one GPU: +8.02 points of accuracy over the base model.",
        "A second GPU helped, but short of ideal: 0.849 of ideal scaling,",
        "the target loss in 1,324 s instead of 2,261 s.",
        "QLoRA saved little memory and was slower: 618 MiB less memory,",
        "0.814 of LoRA's speed and 0.70 points lower accuracy."])
    gate_out = Box("gate-out", b, 0, bw, "Outcome: the gate blocked the bad adapter", [
        "The gate caught the corrupted adapter: +0.67 points, blocked.",
        "A rule asking only for a significant gain would have let it in.",
        "Three trained adapters passed (+8.02, +7.85 and +7.24 points);",
        "the best, LoRA on one GPU, became the default."])
    serve_out = Box("serve-out", b, 0, bw, "Outcome: several adapters failed the latency bar", [
        "Several adapters on one server cost far more latency than the bar:",
        "+138.4% to +331.3% median latency, against at most 20% allowed,",
        "partly LoRA itself (one adapter alone added 119.6% to 137.6%) and",
        "partly mixing adapters: mixing three adapters in a batch roughly",
        "doubled the decode step again at concurrency 4 and 16.",
        "Published as a failure at every level."])
    nb = [Box("nb-multinode", c, 0, cw, "Multi-node training", ["more than one machine; models",
                                                              "above about 2B parameters"], "nb"),
          Box("nb-registry", c, 0, cw, "Model registry with sign-off", ["versioned adapters, approvals",
                                                                     "and rollback"], "nb"),
          Box("nb-canary", c, 0, cw, "Canary on live traffic", ["the gate here sees held-out",
                                                                "data only"], "nb"),
          Box("nb-kernels", c, 0, cw, "Tuned LoRA kernels", ["the run used the default kernels"], "nb"),
          Box("nb-autoscale", c, 0, cw, "Autoscaling", ["more servers as load grows"], "nb")]
    top = job.y + job.h + 52
    bottom = _rows([[[train], [train_out], nb[:1]], [[gate], [gate_out], nb[1:3]], [[serve], [serve_out], nb[3:]]],
                   top, 34)
    boxes = [job, train, gate, serve, train_out, gate_out, serve_out, *nb]
    height = int(bottom + 56)
    lane_h = bottom - top + 44
    groups = [Group(a - 16, top - 36, aw + 32, lane_h, "The decision and its options", "lane"),
              Group(b - 16, top - 36, bw + 32, lane_h, "Trade-off and outcome, measured here", "lane"),
              Group(c - 16, top - 36, cw + 32, lane_h, "What a larger deployment would add", "lane")]
    arrows = [Arrow("train", "gate", "trained adapters"),
              Arrow("gate", "serve", "the default adapter"), Arrow("train", "train-out", "", "right"),
              Arrow("gate", "gate-out", "", "right"), Arrow("serve", "serve-out", "", "right")]
    subtitle = ("For a PM or AI architect: the decisions from a tuned adapter to a served one, the options weighed,",
                "and what the measured runs showed. Every bar was set before the runs; results are published pass or fail.")
    svg = render("Train to Serve: the decisions from training to serving", 1260, height, groups, boxes, arrows,
                 SYSTEM_LEGEND, subtitle, SYSTEM_STYLE)
    return svg, boxes


# ---- how the experiment is built ---------------------------------------------------------------------------------

EXP_LEGEND = [("gpu", "runs on Kaggle GPUs"), ("cpu", "runs on a laptop CPU"), ("data", "committed data"),
              ("out", "what readers see")]


def architecture() -> tuple[str, list[Box]]:
    kag = stack([
        ("nb", "Kaggle notebook, pinned to a tag", ["clones the code at the tag, checks the", "pre-registration, budgets each step"]),
        ("prep", "Prepare the data", ["the committed held-out ids, the same hash"]),
        ("train", "Train", ["LoRA, QLoRA; one GPU or two with DDP", "loss, tokens/s, memory at every step"]),
        ("eval", "Evaluate", ["one vLLM engine for every pass", "base and every adapter, same settings"]),
        ("gate", "Promotion gate", ["three trained adapters and a", "deliberately corrupted adapter"]),
        ("bench", "Serving benchmark", ["base, single, multi, base-again", "three levels of concurrency, repeats"]),
        ("zip", "Results zip", ["results only, never model weights"]),
    ], 40, 100, 340, "gpu", gap=22)
    for b in kag:
        if b.id == "zip":
            b.kind = "data"
    laptop = stack([
        ("cpu", "CPU pipeline and tests", ["the same steps on a tiny model,", "no GPU and no network"]),
        ("land", "Landing check", ["the zip against the tag, the", "pre-registration and the hashes"]),
        ("results", "Committed results", ["run summaries, eval passes,", "gate and serving reports"]),
        ("registry", "Run registry", ["SQLite: runs, metrics, adapters"]),
        ("site", "Dashboard", ["static page, every number traced"]),
    ], 460, 100, 320, "cpu", gap=40)
    for b in laptop:
        if b.id in ("results", "registry"):
            b.kind = "data"
        if b.id == "site":
            b.kind = "out"
    boxes = kag + laptop
    bottom = max(b.y + b.h for b in boxes)
    height = int(bottom + 60)
    groups = [Group(24, 66, 372, bottom - 50, "Kaggle, free T4 GPUs", "grp"),
              Group(444, 66, 352, bottom - 50, "Laptop", "grp")]
    arrows = [Arrow(kag[i].id, kag[i + 1].id) for i in range(len(kag) - 1)]
    arrows += [Arrow("zip", "land", "downloaded", "right"), Arrow("land", "results"), Arrow("results", "registry"),
               Arrow("registry", "site")]
    svg = render("Train to Serve: how the experiment is built", 820, height, groups, boxes, arrows, EXP_LEGEND)
    return svg, boxes


# ---- data flow: one held-out row from prompt to verdict --------------------------------------------------------------

def dataflow() -> tuple[str, list[Box]]:
    rows = stack([
        ("row", "1. A held-out row", ["question, table schema and gold SQL", "from the synthetic text-to-SQL set"]),
        ("gen", "2. Prompt and generate", ["the same template for every adapter", "greedy decoding in vLLM"]),
        ("exec", "3. Execute in SQLite", ["predicted and gold query on the row's schema",
                                          "execution accuracy: same result or end state"]),
        ("valid", "4. Check the SQL is valid", ["it prepares against the schema", "(the valid SQL rate)"]),
        ("score", "5. Score each adapter", ["share of rows correct, against the base",
                                            "paired bootstrap interval of the gain"]),
        ("rule", "6. The promotion rule", ["promoted if the gain clears the bar and the", "interval and validity hold"]),
        ("serve", "7. Serve and measure", ["the held-out prompts become the load",
                                           "end-to-end latency for every request"]),
        ("verdict", "8. Overhead and verdict", ["median latency, overhead against base", "at every level, pass or fail"]),
    ], 40, 56, 440, "gpu")
    by = {b.id: b for b in rows}
    side = [Box("blocked", 540, by["rule"].y, 300, "Not promoted: blocked", ["never served, never the default"], "out"),
            Box("default", 540, by["serve"].y, 300, "The default adapter", ["the promoted one with the highest",
                                                                           "execution accuracy"], "data")]
    for b in rows:
        if b.id in ("row",):
            b.kind = "data"
        if b.id == "verdict":
            b.kind = "out"
    arrows = [Arrow(rows[i].id, rows[i + 1].id) for i in range(len(rows) - 1)]
    arrows += [Arrow("rule", "blocked", "", "right"), Arrow("rule", "default", "", "right")]
    height = int(max(b.y + b.h for b in rows) + 60)
    svg = render("How one held-out row flows from prompt to verdict", 880, height, [], rows + side, arrows, EXP_LEGEND)
    return svg, rows + side


BUILDERS = {"system-design.svg": system_design, "architecture.svg": architecture, "dataflow.svg": dataflow}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m t2s.diagrams")
    ap.add_argument("cmd", choices=("build", "check"))
    a = ap.parse_args(argv)
    bad = 0
    for name, fn in BUILDERS.items():
        svg, _ = fn()
        path = ASSETS / name
        if a.cmd == "build":
            ASSETS.mkdir(parents=True, exist_ok=True)
            path.write_text(svg)
            print(f"wrote {path}")
        elif not path.is_file() or path.read_text() != svg:
            print(f"{path} differs from a fresh build: run make diagrams", file=sys.stderr)
            bad = 1
    return bad


if __name__ == "__main__":
    sys.exit(main())
