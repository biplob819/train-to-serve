"""System design (the decision view, for a PM or AI architect), architecture (the build view, for engineers) and
data-flow diagrams (N6.1, split by audience in D-26), written as SVG from the boxes and arrows below.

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
    via: tuple[tuple[float, float], ...] = ()  # explicit route (first point to last), overrides side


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
        if ar.via:
            path = "M" + " L".join(f"{x},{y}" for x, y in ar.via)
            lx, ly = ar.via[0][0] + 6, ar.via[0][1] - 6
        elif ar.side == "down":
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


# ---- how it is built: the build view, for engineers ----------------------------------------------------------------
# Components by boundary (the Kaggle notebook on two T4s, GitHub, the laptop), the interfaces between them (the
# tag-pinned clone, the results zip, adapter files outside git, the OpenAI-compatible HTTP API) and the data, with
# the versions the repo pins (tests/test_n61_docs.py reads them from the notebooks and pyproject.toml).

# the data flow's legend (unchanged since N6.1, so its SVG is byte for byte the same)
EXP_LEGEND = [("gpu", "runs on Kaggle GPUs"), ("cpu", "runs on a laptop CPU"), ("data", "committed data"),
              ("out", "what readers see")]
ARCH_LEGEND = [("gpu", "runs in the Kaggle notebook (2x T4)"), ("cpu", "runs on the laptop"),
               ("data", "data, code and artifacts"), ("out", "what readers see")]


def architecture() -> tuple[str, list[Box]]:
    c1, w1, c2, w2, c3, w3 = 40, 380, 468, 400, 940, 330
    setup = Box("setup", c1, 106, w1, "Notebook setup", [
        "clones the code at a pinned git tag", "checks the pre-registration's hash first",
        "vLLM 0.34.0 in its own venv (0.32.0 on CUDA 12)", "bitsandbytes 0.50.2 for QLoRA",
        "Kaggle's PyTorch and PEFT, versions logged", "each step a process group with a time budget"], "gpu")
    data = Box("data", c1, 0, w1, "Synthetic text-to-SQL data", [
        "Apache-2.0 dataset at a pinned Hub revision", "99,500 training rows and 500 validation rows",
        "3,579 held-out rows: gold SQL that runs in SQLite", "held-out ids committed; data hash checked"], "data")
    train = Box("train", c1, 0, w1, "Training: PyTorch + PEFT", [
        "Qwen2.5-1.5B-Instruct at a pinned revision, fp16", "LoRA rank 16 on all seven projection matrices",
        "QLoRA: NF4-quantized base through bitsandbytes", "DDP over NCCL on both T4s, launched by torchrun",
        "loss, tokens/s and peak memory logged per step"], "gpu")
    adapters = Box("adapters", c1, 0, w1, "Adapter artifacts, outside git", [
        "safetensors in the notebook's output", "sha256 in each run summary; never committed",
        "loaded into vLLM by name"], "data")
    y = setup.y + setup.h + 34
    for bx in (data, train, adapters):
        bx.y = y
        y += bx.h + 34
    evaluate = Box("eval", c2, data.y, w2, "Held-out evaluation", [
        "vLLM offline engine, greedy, every setting explicit", "base and every adapter in the same engine",
        "SQLite execution scoring: predicted against gold", "paired bootstrap CI, then the promotion gate"],
        "gpu")
    server = Box("server", c2, train.y, w2, "vLLM server on one T4", [
        "--enable-lora --max-loras 3 --max-lora-rank 16", "setups: base, base + 1 adapter, base + 3",
        "prefix caching disabled explicitly"], "gpu")
    loadgen = Box("loadgen", c2, server.y + server.h + 50, w2, "ibench load generator (inference-bench v0.4.1)", [
        "closed loop at concurrency 1, 4 and 16", "held-out prompts, 64 output tokens, 3 repeats",
        "end-to-end, first-token and per-token latency"], "gpu")
    zip_ = Box("zip", c2, loadgen.y + loadgen.h + 50, w2, "Results zip, downloaded to the laptop", [
        "summaries, eval passes, gate and serving reports,", "raw per-request runs, pip freezes; no weights"],
        "data")
    repo = Box("repo", c3, setup.y + setup.h / 2 - 35.5, w3, "Code repository (GitHub)", [
        "code, configs and the pre-registration", "one git tag per GPU run"], "data")
    laptop = [Box("land", c3, 0, w3, "Landing check", ["unzips the results and checks them against",
                                                        "the tag, the pre-registration and the hashes"], "cpu"),
              Box("results", c3, 0, w3, "Committed results", ["run summaries, eval passes, gate and",
                                                              "serving reports, raw runs"], "data"),
              Box("registry", c3, 0, w3, "Run registry", ["SQLite: runs, metrics, adapter hashes"], "data"),
              Box("site", c3, 0, w3, "Dashboard", ["static HTML from committed results only,",
                                                   "deployed to GitHub Pages"], "out")]
    y = repo.y + repo.h + 96
    for bx in laptop:
        bx.y = y
        y += bx.h + 34
    land = laptop[0]
    boxes = [setup, data, train, adapters, evaluate, server, loadgen, zip_, repo, *laptop]
    kag_bottom = zip_.y + zip_.h + 20
    height = int(max(kag_bottom, laptop[-1].y + laptop[-1].h + 20) + 56)
    groups = [Group(24, 70, 876, kag_bottom - 70, "Kaggle notebook, 2x T4 GPUs (free tier)", "grp"),
              Group(c3 - 16, 70, w3 + 32, repo.y + repo.h + 20 - 70, "GitHub", "grp"),
              Group(c3 - 16, land.y - 36, w3 + 32, laptop[-1].y + laptop[-1].h + 20 - (land.y - 36), "Laptop",
                    "grp")]
    gx = (c1 + w1 + c2) / 2  # the gap between the two Kaggle columns
    am = adapters.y + adapters.h / 2
    zx, zy, lm = c2 + w2, zip_.y + zip_.h / 2, land.y + land.h / 2
    arrows = [Arrow("repo", "setup", "git clone at a pinned tag", "left"), Arrow("setup", "data"),
              Arrow("data", "train"), Arrow("train", "adapters", "adapter files"),
              Arrow("data", "eval", "", "right"),
              Arrow("adapters", "eval", "", via=((c1 + w1, am), (gx, am), (gx, data.y + data.h / 2 + 12),
                                                 (c2 - 2, data.y + data.h / 2 + 12))),
              Arrow("adapters", "server", "", via=((gx, am), (gx, server.y + server.h / 2),
                                                   (c2 - 2, server.y + server.h / 2))),
              Arrow("loadgen", "server", "OpenAI-compatible HTTP API", "up"),
              Arrow("loadgen", "zip", "raw per-request runs"),
              Arrow("zip", "land", "", via=((zx, zy), (912, zy), (912, lm), (c3 - 2, lm))),
              Arrow("land", "results", "if every check passes"), Arrow("results", "registry"),
              Arrow("registry", "site")]
    svg = render("How Train to Serve is built: components, interfaces and data", 1300, height, groups, boxes,
                 arrows, ARCH_LEGEND)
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
