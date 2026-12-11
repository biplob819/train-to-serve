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
           legend: list[tuple[str, str]], subtitle: tuple[str, ...] = ()) -> str:
    by = {b.id: b for b in boxes}
    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-label="{_esc(title)}">'),
           f"<title>{_esc(title)}</title><style>{STYLE}</style>",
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


# ---- the system design: train, evaluate, promote, serve ------------------------------------------------------------
# Solid blue = built and tested here, on Kaggle T4 GPUs or on a laptop (the landing check, the dashboard and the CPU
# test suite); dashed grey = not built.

SYSTEM_LEGEND = [("built", "built and tested here (Kaggle T4 or laptop)"), ("nb", "not built here")]


def system_design() -> tuple[str, list[Box]]:
    main = stack([
        ("data", "Prepare the data", ["open synthetic text-to-SQL set, licence checked",
                                      "filtered, split with a seed, hashed"]),
        ("train", "Train: LoRA or QLoRA", ["PEFT adapters on a small open model",
                                           "one GPU, or two GPUs with PyTorch DDP"]),
        ("evaluate", "Evaluate on held-out data", ["vLLM generation for the base and each adapter",
                                                   "execution accuracy and valid SQL in SQLite"]),
        ("promote", "Promote: a pre-registered gate", ["gain, paired interval and a validity guard",
                                                      "blocks a corrupted adapter, picks a default"]),
        ("serve", "Serve: one vLLM server", ["the base model plus several adapters",
                                             "multi-LoRA, requests routed by adapter name"]),
    ], 40, 104, 400, "built")
    row = {b.id: b.y for b in main}
    mid, right = 480, 840
    side = [
        Box("registry", mid, row["train"], 320, "Run registry", ["every run in a run registry (SQLite):",
                                                                  "config, data hash, seed, adapter hash"]),
        Box("land", mid, row["evaluate"], 320, "Landing check", ["each GPU run's outputs checked against",
                                                                  "the pinned code and thresholds"]),
        Box("site", mid, row["promote"], 320, "Dashboard (GitHub Pages)", ["static page from committed results,",
                                                                            "every number traced to its file"]),
        Box("bench", mid, row["serve"], 320, "Serving latency benchmark", ["closed-loop load, held-out prompts",
                                                                            "end-to-end and first-token latency"]),
    ]
    nb = [
        Box("nb-registry", right, row["data"], 340, "Model registry with sign-off", ["versioned adapters, approvals",
                                                                                     "and rollback"], "nb"),
        Box("nb-multinode", right, row["train"], 340, "Multi-node training", ["more than one machine"], "nb"),
        Box("nb-canary", right, row["evaluate"], 340, "Live-traffic canary", ["the gate runs on held-out data only"],
            "nb"),
        Box("nb-kernels", right, row["promote"], 340, "Tuned LoRA kernels for the GPU", ["default kernels were used"],
            "nb"),
        Box("nb-autoscale", right, row["serve"], 340, "Autoscaling serving replicas", ["more servers as load grows"],
            "nb"),
    ]
    boxes = main + side + nb
    bottom = max(b.y + b.h for b in boxes)
    height = int(bottom + 60)
    groups = [Group(24, 66, 432, bottom - 52, "Built here: train, evaluate, promote, serve", "lane"),
              Group(mid - 16, 66, 352, bottom - 52, "Records, checks and results", "lane"),
              Group(right - 16, 66, 372, bottom - 52, "Not built here", "lane")]
    arrows = [Arrow("data", "train"), Arrow("train", "evaluate", "adapters"), Arrow("evaluate", "promote", "scores"),
              Arrow("promote", "serve", "default adapter"), Arrow("train", "registry", "", "right"),
              Arrow("serve", "bench", "", "right"), Arrow("bench", "site", "", "up"),
              Arrow("evaluate", "land", "", "right")]
    subtitle = ("One small model on one or two free Kaggle GPUs. The path from training to a served, gated adapter;",
                "the dashed boxes are what a larger deployment would add, and none of them is built here.")
    svg = render("Train to Serve: system design", 1200, height, groups, boxes, arrows, SYSTEM_LEGEND, subtitle)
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
