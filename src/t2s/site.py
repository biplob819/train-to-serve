"""Static results dashboard (N6.1): one self-contained `site/index.html` built from committed files only.

Every number in the page's visible text sits in an element that names where it comes from:

    <span class="n" data-src="results/n31/scaling.json" data-ptr="/efficiency" data-fmt=".3f">0.849</span>

- `data-src`: a file git tracks under `results/`, or `docs/compute-log.md` (the cost record). Nothing else.
- `data-ptr`: a JSON pointer into it. In a `.jsonl` file the first segment is the line (negative counts from the
  end); in the compute log `/rows/<i>/<column>`. A `*` segment takes every element.
- `data-agg` (with a `*`): `sum`, `count`, `max` or `min`. `data-scale`: a factor applied before formatting.
- `data-fmt`: a Python format spec; `s` shows a string as it is.

Identifiers (run ids, labels, versions, file names) are in `<code>`. `tests/test_n61_site.py` resolves every traced
element on its own, checks the shown text, and fails on a digit anywhere else in the visible text. Charts carry
`data-src` and the parameters of their scale, so the tests re-derive each series from the file. No script: the run
filters are checkboxes and CSS `:has()`.

    python -m t2s.site build [--out site]      # write site/index.html
    python -m t2s.site check [--out site]      # exit 1 if the committed page differs from a fresh build
"""

from __future__ import annotations

import argparse
import html
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/biplob819/train-to-serve"
COST_LOG = "docs/compute-log.md"
PROMOTION = "results/n21/promotion.json"
REPEAT = "results/n21/repeatability.json"
N21_SUMMARY = "results/n21/summary.json"
SCALING = "results/n31/scaling.json"
METHODS = "results/n41/methods.json"
FULL_FIT = "results/n41/full_fit.json"
GATE = "results/n51/gate.json"
SERVING = "results/n51/serving.json"
BAD = "results/n51/bad_adapter.json"
# (label, run folder, method, GPUs, what it was)
RUNS = [
    ("run-a", "results/n21/runs/run-a", "lora", 1, "LoRA baseline"),
    ("run-b", "results/n21/runs/run-b", "lora", 1, "seeded rerun of the baseline"),
    ("run-1gpu", "results/n31/runs/run-1gpu", "lora", 1, "one-GPU rate for the scaling run"),
    ("run-2gpu", "results/n31/runs/run-2gpu", "lora", 2, "two GPUs, DDP"),
    ("run-lora", "results/n41/runs/run-lora", "lora", 1, "LoRA side of the method comparison"),
    ("run-qlora", "results/n41/runs/run-qlora", "qlora", 1, "QLoRA, four-bit base"),
]
SETUPS = [("base", "base model alone"), ("single", "one adapter"), ("multi", "three adapters"),
          ("base-again", "base model, run last")]
CANDIDATES = [("run-a", "LoRA, one GPU"), ("run-2gpu", "LoRA, two GPUs (DDP)"), ("run-qlora", "QLoRA, one GPU"),
              ("bad", "deliberately corrupted (noise)")]
AGGS = {"sum": sum, "count": len, "max": max, "min": min}
# A plain label for each compute-log row, in order; the log's own "What ran" text carries tags and ids.
COST_LABELS = ["LoRA baseline, first attempt (stopped before training on a library version; not used)",
               "LoRA baseline and its seeded rerun, evaluation and promotion rule",
               "two-GPU scaling: DDP on two GPUs and the one-GPU rate",
               "LoRA against QLoRA, and the full fine-tune memory probe",
               "promotion gate and multi-LoRA serving benchmark"]


class SiteError(Exception):
    pass


# ---- sources -----------------------------------------------------------------------------------------------------

def tracked_files(root: Path) -> set[str]:
    out = subprocess.run(["git", "ls-files", "results", COST_LOG], cwd=root, capture_output=True, text=True,
                         check=True).stdout
    return set(out.splitlines())


def parse_cost_log(text: str) -> dict:
    """The compute log's table as rows of {column: cell}."""
    lines = [ln for ln in text.splitlines() if ln.startswith("|")]
    if len(lines) < 2:
        raise SiteError("compute log has no table")
    cells = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    header = cells[0]
    return {"rows": [dict(zip(header, row, strict=True)) for row in cells[2:]]}


def load(root: Path, src: str):
    p = root / src
    if src == COST_LOG:
        return parse_cost_log(p.read_text())
    if src.endswith(".jsonl"):
        return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    if src.endswith(".json"):
        return json.loads(p.read_text())
    raise SiteError(f"cannot read {src}")


def _segments(ptr: str) -> list[str]:
    if not ptr.startswith("/"):
        raise SiteError(f"pointer must start with /: {ptr}")
    return [s.replace("~1", "/").replace("~0", "~") for s in ptr[1:].split("/")]


_MISSING = object()


def _walk(node, segs: list[str]):
    if not segs:
        return node
    head, rest = segs[0], segs[1:]
    if head == "*":
        items = node if isinstance(node, list) else list(node.values())
        out = [_walk(x, rest) for x in items]
        return [x for x in out if x is not _MISSING]
    if isinstance(node, list):
        try:
            node = node[int(head)]
        except (ValueError, IndexError):
            return _MISSING
        return _walk(node, rest)
    if isinstance(node, dict) and head in node:
        return _walk(node[head], rest)
    return _MISSING


def resolve(doc, ptr: str):
    v = _walk(doc, _segments(ptr))
    if v is _MISSING:
        raise SiteError(f"no value at {ptr}")
    return v


def number(v) -> float:
    if isinstance(v, bool) or v is None:
        raise SiteError(f"not a number: {v!r}")
    return float(v)


def shown(value, fmt: str, agg: str | None = None, scale: float | None = None) -> str:
    """The text a traced element shows for a resolved value."""
    if agg:
        value = AGGS[agg]([number(x) for x in value]) if agg != "count" else len(value)
    if fmt == "s":
        return str(value)
    v = number(value)
    if scale is not None:
        v *= scale
    if fmt.endswith("d"):
        if v != int(v):
            raise SiteError(f"{v!r} is not a whole number for format {fmt!r}")
        return format(int(v), fmt)
    return format(v, fmt)


class Sources:
    def __init__(self, root: Path):
        self.root = root
        self.tracked = tracked_files(root)
        self._docs: dict[str, object] = {}

    def doc(self, src: str):
        if src != COST_LOG and not src.startswith("results/"):
            raise SiteError(f"{src}: the dashboard reads results/ and {COST_LOG} only")
        if src not in self.tracked:
            raise SiteError(f"{src} is not committed (git ls-files)")
        if src not in self._docs:
            self._docs[src] = load(self.root, src)
        return self._docs[src]

    def get(self, src: str, ptr: str):
        return resolve(self.doc(src), ptr)


# ---- page pieces -------------------------------------------------------------------------------------------------

def esc(s) -> str:
    return html.escape(str(s), quote=True)


def code(s) -> str:
    return f"<code>{esc(s)}</code>"


class Page:
    def __init__(self, sources: Sources):
        self.s = sources

    def n(self, src: str, ptr: str, fmt: str, agg: str | None = None, scale: float | None = None,
          tag: str = "span", cls: str = "n", extra: str = "") -> str:
        text = shown(self.s.get(src, ptr), fmt, agg, scale)
        attrs = f'data-src="{esc(src)}" data-ptr="{esc(ptr)}" data-fmt="{esc(fmt)}"'
        if agg:
            attrs += f' data-agg="{agg}"'
        if scale is not None:
            attrs += f' data-scale="{scale!r}"'
        return f'<{tag} class="{cls}" {attrs}{extra}>{esc(text)}</{tag}>'

    def pct(self, src: str, ptr: str, fmt: str = "+.1f") -> str:
        """A ratio shown as a percent: the file's 1.384 is shown as +138.4."""
        return self.n(src, ptr, fmt, scale=100.0) + "%"

    def value(self, src: str, ptr: str):
        return self.s.get(src, ptr)


def chip(kind: str, word: str) -> str:
    icon = {"pass": "&#10003;", "fail": "&#10007;", "info": "&#8226;"}[kind]
    return f'<span class="chip {kind}"><span aria-hidden="true">{icon}</span> {esc(word)}</span>'


def nice_max(v: float) -> float:
    """A round upper bound for a chart scale, at or above v."""
    mag = 10 ** math.floor(math.log10(v))
    return math.ceil(v / mag * 2) / 2 * mag


# ---- charts ------------------------------------------------------------------------------------------------------

def hbars(pg: Page, kind: str, title: str, rows: list[tuple[str, str, str, str]], vmax: float, src: str,
          unit: str = "", extra_svg: str = "", label_w: int = 190, w: int = 420) -> str:
    """Horizontal bars from one file: rows of (label, pointer, fmt, css class); full width is vmax."""
    row_h, gap = 22, 8
    h = len(rows) * (row_h + gap) + gap
    out = [(f'<svg class="chart" role="img" aria-label="{esc(title)}" viewBox="0 0 {label_w + w + 90} {h}" '
            f'data-chart="{kind}" data-src="{src}" data-x0="{label_w}" data-w="{w}" data-vmax="{vmax!r}">')]
    out.append(f'<line class="axis" x1="{label_w}" y1="0" x2="{label_w}" y2="{h}"/>')
    for i, (label, ptr, fmt, cls) in enumerate(rows):
        y = gap + i * (row_h + gap)
        v = number(pg.value(src, ptr))
        bw = round(v / vmax * w, 2)
        out.append(f'<text class="lbl id" x="{label_w - 8}" y="{y + row_h - 6}" text-anchor="end">{esc(label)}</text>')
        out.append(f'<rect class="bar {cls}" x="{label_w}" y="{y}" width="{bw}" height="{row_h}" rx="3" '
                   f'data-ptr="{esc(ptr)}"/>')
        out.append(f'<text class="val" x="{label_w + bw + 6}" y="{y + row_h - 6}">'
                   f'{pg.n(src, ptr, fmt, tag="tspan")}{esc(unit)}</text>')
    out.append(extra_svg.format(x0=label_w, h=h))
    out.append("</svg>")
    return "".join(out)


def scaling_chart(pg: Page) -> str:
    one = number(pg.value(SCALING, "/runs/run-1gpu/steady_tokens_per_s"))
    vmax = nice_max(2 * one * 1.05)
    w, label_w = 420, 190
    x = round(label_w + 2 * one / vmax * w, 2)
    ideal = f'<line class="ideal" x1="{x}" y1="0" x2="{x}" y2="{{h}}"/>'
    rows = [("one GPU (run-1gpu)", "/runs/run-1gpu/steady_tokens_per_s", ",.1f", "s1"),
            ("two GPUs, DDP (run-2gpu)", "/runs/run-2gpu/steady_tokens_per_s", ",.1f", "s2")]
    return hbars(pg, "scaling", "Training throughput, one GPU against two, with the ideal line", rows, vmax,
                 SCALING, extra_svg=ideal, label_w=label_w, w=w)


def loss_chart(pg: Page) -> str:
    srcs = [f"{folder}/train_metrics.jsonl" for _, folder, _, _, _ in RUNS]
    peaks = {s: max(number(r["loss"]) for r in pg.s.doc(s)) for s in srcs}
    top = max(peaks, key=peaks.get)
    lmax = peaks[top]
    steps = number(pg.value(srcs[0], "/-1/step"))
    x0, w, top_y, h = 40, 620, 10, 220
    ybase = top_y + h
    out = [(f'<svg class="chart wide" role="img" aria-label="Training loss per step, every run" '
            f'viewBox="0 0 {x0 + w + 20} {ybase + 10}" data-chart="loss" data-x0="{x0}" data-w="{w}" '
            f'data-ybase="{ybase}" data-h="{h}" data-steps="{steps!r}" data-lmax="{lmax!r}">'),
           f'<rect class="lane" x="{x0}" y="{top_y}" width="{w}" height="{h}"/>']
    for i, (label, folder, method, gpus, _) in enumerate(RUNS):
        src = f"{folder}/train_metrics.jsonl"
        pts = " ".join(f'{round(x0 + number(r["step"]) / steps * w, 2)},{round(ybase - number(r["loss"]) / lmax * h, 2)}'
                       for r in pg.s.doc(src))
        out.append(f'<polyline class="run m-{method} g-{gpus}" data-src="{src}" data-label="{label}" '
                   f'style="stroke:var(--c{i + 1})" points="{pts}"/>')
    out.append(f'<line class="axis" x1="{x0}" y1="{ybase}" x2="{x0 + w}" y2="{ybase}"/>')
    out.append("</svg>")
    caption = (f"Loss at every optimizer step, from each run's per-step metrics. The frame runs from zero loss at the "
               f"bottom to {pg.n(top, '/*/loss', '.3f', agg='max')} at the top (the highest loss of any run, at its "
               f"first steps), and from the first step to step {pg.n(srcs[0], '/-1/step', ',d')} across. The runs lie almost "
               f"on top of one another; untick boxes to compare them.")
    return "".join(out), caption


def quality_chart(pg: Page) -> str:
    rows = [("base", "/base_exec_acc", ".2f", "s0")] + [
        (label, f"/decisions/{label}/exec_acc", ".2f", "bad" if label == "bad" else "s1") for label, _ in CANDIDATES]
    return hbars(pg, "quality", "Held-out execution accuracy per adapter", rows, 100.0, GATE, label_w=110)


def latency_chart(pg: Page) -> str:
    levels = [str(x) for x in pg.value(SERVING, "/levels")]
    peak = max(number(pg.value(SERVING, f"/setups/{s}/{lv}/p50/e2e")) for s, _ in SETUPS for lv in levels)
    vmax = nice_max(peak * 1.05)
    rows = []
    for lv in levels:
        for i, (s, _) in enumerate(SETUPS):
            rows.append((f"{s} c{lv}", f"/setups/{s}/{lv}/p50/e2e", ",.0f", f"k{i}"))
    return hbars(pg, "latency", "End-to-end p50 latency per setup and concurrency", rows, vmax, SERVING,
                 unit=" ms", label_w=150)


# ---- sections ----------------------------------------------------------------------------------------------------

def section_verdicts(pg: Page) -> str:
    sv, pr, rp, sc, me, ga = SERVING, PROMOTION, REPEAT, SCALING, METHODS, GATE
    lv = [str(x) for x in pg.value(sv, "/levels")]
    rows = [
        ("serving", pg.value(sv, "/verdict") == "PASS",
         (f"Multi-LoRA serving adds at most {pg.n(sv, '/criteria/threshold', '.0f', scale=100.0)}% to the "
         f"{code('p50')} end-to-end latency of the base model alone, at every concurrency level"),
         "; ".join(f"{pg.pct(sv, f'/verdict_levels/{x}/value')} at concurrency {pg.n(sv, f'/levels/{i}', 'd')}"
                   for i, x in enumerate(lv)) + f". Verdict in the file: {pg.n(sv, '/verdict', 's')}.",
         sv),
        ("adapter-gain", pg.value(pr, "/promote"),
         (f"The tuned adapter beats the base model by at least {pg.n(pr, '/rule/min_gain', '.0f')} points of held-out "
         f"execution accuracy, with a {pg.n(pr, '/rule/ci_level', '.0f', scale=100.0)}% paired bootstrap interval "
         f"above zero"),
         (f"+{pg.n(pr, '/gain', '.2f')} points ({pg.n(pr, '/detail/base_exec_acc', '.2f')} to "
         f"{pg.n(pr, '/detail/adapter_exec_acc', '.2f')}), interval {pg.n(pr, '/ci_low', '.2f')} to "
         f"{pg.n(pr, '/ci_high', '.2f')}; {code('run-a')} against the base"), pr),
        ("rerun", pg.value(rp, "/within_tolerance"),
         f"A seeded rerun reproduces the final metric within {pg.n(rp, '/tolerance', '.0f')} point",
         (f"{pg.n(rp, '/abs_diff', '.2f')} points apart ({pg.n(rp, '/exec_acc/0', '.2f')} and "
         f"{pg.n(rp, '/exec_acc/1', '.2f')}); {pg.n(rp, '/identical_predictions', '.1f', scale=100.0)}% of "
         f"predictions identical"), rp),
        ("scaling", pg.value(sc, "/verdict") == "PASS",
         f"Two-GPU scaling efficiency is at least {pg.n(sc, '/threshold', '.2f')} of the ideal",
         (f"{pg.n(sc, '/efficiency', '.3f')} in the steady state ({pg.n(sc, '/efficiency_whole_run', '.3f')} over the "
         f"whole run); verdict in the file: {pg.n(sc, '/verdict', 's')}"), sc),
        ("qlora-quality", pg.value(me, "/verdict") == "PASS",
         (f"QLoRA is no more than {pg.n(me, '/criteria/quality/ci_margin', '.0f')} points below LoRA (lower bound of the "
         f"paired interval), and QLoRA passes the promotion rule against the base"),
         (f"{pg.n(me, '/qlora_vs_lora/exec_acc_diff', '+.2f')} points, interval "
         f"{pg.n(me, '/qlora_vs_lora/exec_acc_diff_ci/0', '+.2f')} to "
         f"{pg.n(me, '/qlora_vs_lora/exec_acc_diff_ci/1', '.2f')}; QLoRA against base "
         f"+{pg.n(me, '/vs_base/run-qlora/gain', '.2f')} points; verdict in the file: {pg.n(me, '/verdict', 's')}"), me),
        ("gate", pg.value(ga, "/verdict") == "PASS",
         "The promotion gate blocks a deliberately corrupted adapter and promotes at least one real adapter",
         (f"corrupted adapter +{pg.n(ga, '/decisions/bad/gain', '.2f')} points, blocked; {code('run-a')}, "
         f"{code('run-2gpu')} and {code('run-qlora')} promoted; default {pg.n(ga, '/default', 's', tag='code', cls='n')}; "
         f"verdict in the file: {pg.n(ga, '/verdict', 's')}"), ga),
    ]
    body = []
    for key, ok, what, result, src in rows:
        status = "pass" if ok else "fail"
        body.append(f'<tr data-verdict="{key}" data-status="{status}"><td>{what}</td>'
                    f"<td>{chip(status, status)}</td><td class='small'>{result}</td><td class='small'>{code(src)}</td></tr>")
    return f"""
<section id="verdicts"><h2>Pre-registered thresholds, as published</h2>
<p>The thresholds were committed in the pre-registration before any measured run, and every result is published as
it came out. Five pass. Multi-LoRA serving fails by a wide margin at every level and is listed first.</p>
<div class="scroll"><table><thead><tr><th>Threshold</th><th>Result</th><th>Measured</th><th>Source</th></tr></thead>
<tbody>{''.join(body)}</tbody></table></div>
</section>"""


def section_scaling(pg: Page) -> str:
    sc = SCALING
    mem_rows = []
    for run, name in (("run-1gpu", "one GPU"), ("run-2gpu", "two GPUs, DDP")):
        b = f"/runs/{run}"
        alloc = ", ".join(pg.n(sc, f"{b}/peak_mem_alloc_mb_per_gpu/{i}", ",.0f")
                          for i in range(len(pg.value(sc, f"{b}/peak_mem_alloc_mb_per_gpu"))))
        res = ", ".join(pg.n(sc, f"{b}/peak_mem_reserved_mb_per_gpu/{i}", ",.0f")
                        for i in range(len(pg.value(sc, f"{b}/peak_mem_reserved_mb_per_gpu"))))
        mem_rows.append(
            f"<tr><td>{esc(name)} {code(run)}</td><td>{pg.n(sc, b + '/steady_tokens_per_s', ',.1f')}</td>"
            f"<td>{pg.n(sc, b + '/steady_s_per_step', '.3f')}</td><td>{alloc}</td><td>{res}</td>"
            f"<td>{pg.n(sc, b + '/time_to_target/step', 'd')}</td><td>{pg.n(sc, b + '/time_to_target/wall_s', ',.0f')}</td>"
            f"<td>{pg.n(sc, b + '/wall_s', ',.0f')}</td><td>{pg.n(sc, b + '/device_hours', '.2f')}</td></tr>")
    return f"""
<section id="scaling"><h2>Scaling: one GPU against two</h2>
<p>The same LoRA training of {code('Qwen2.5-1.5B-Instruct')} on one {code('T4')} and on two with PyTorch DDP, the same
global batch of {pg.n(sc, '/runs/run-2gpu/global_batch', 'd')} and {pg.n(sc, '/runs/run-2gpu/steps', ',d')} steps,
in one Kaggle session. Throughput counts the non-pad input tokens consumed per second in the steady state, after the
first {pg.n(sc, '/runs/run-2gpu/probe_steps', 'd')} steps. The dashed line is twice the one-GPU rate, the ideal.</p>
{scaling_chart(pg)}
<p>Scaling efficiency {pg.n(sc, '/efficiency', '.3f')} of the ideal (threshold {pg.n(sc, '/threshold', '.2f')}). An
estimate from a timed all-reduce of the adapter's gradients put the upper bound at
{pg.n(sc, '/allreduce_bound/efficiency_upper_bound', '.3f')}; the rest of the gap is not broken down. The cross-check
against the earlier one-GPU baseline in another session gives a rate ratio of {pg.n(sc, '/reference/ratio', '.3f')}.</p>
<div class="scroll"><table><thead><tr><th>Run</th><th>Tokens/s</th><th>Seconds per step</th>
<th>Peak allocated per GPU (MiB)</th><th>Peak reserved per GPU (MiB)</th><th>Step at target loss</th>
<th>Seconds to target loss</th><th>Wall seconds</th><th>Device-hours</th></tr></thead>
<tbody>{''.join(mem_rows)}</tbody></table></div>
<p class="small">Target loss {pg.n(sc, '/target_loss', '.4f')}: the first step whose trailing mean training loss is at or
below it. Source: {code(sc)}.</p>
</section>"""


def section_runs(pg: Page) -> str:
    chart, caption = loss_chart(pg)
    rows = []
    for i, (label, folder, method, gpus, what) in enumerate(RUNS):
        s = f"{folder}/train_summary.json"
        m = f"{folder}/train_metrics.jsonl"
        gpu_word = "one" if gpus == 1 else "two"
        rows.append(
            f'<tr class="m-{method} g-{gpus}"><td><span class="key" style="background:var(--c{i + 1})"></span>'
            f"{code(label)}</td><td>{esc(what)}</td><td>{'QLoRA' if method == 'qlora' else 'LoRA'}</td>"
            f"<td>{gpu_word}</td><td>{pg.n(s, '/run_id', 's', tag='code', cls='n')}</td>"
            f"<td>{pg.n(m, '/-1/loss', '.4f')}</td><td>{pg.n(s, '/steady_tokens_per_s', ',.1f')}</td>"
            f"<td>{pg.n(s, '/peak_mem_alloc_mb', ',.0f')}</td><td>{pg.n(s, '/wall_s', ',.0f')}</td></tr>")
    return f"""
<section id="runs"><h2>Training runs</h2>
<p>Every measured training run, each on Kaggle {code('T4')} GPUs. Untick a box to hide runs by method or GPU count.</p>
<div class="filters"><input type="checkbox" id="f-lora" checked><label for="f-lora">LoRA</label>
<input type="checkbox" id="f-qlora" checked><label for="f-qlora">QLoRA</label>
<input type="checkbox" id="f-g1" checked><label for="f-g1">one GPU</label>
<input type="checkbox" id="f-g2" checked><label for="f-g2">two GPUs</label></div>
{chart}
<p class="small">{caption}</p>
<div class="scroll"><table><thead><tr><th>Run</th><th>What</th><th>Method</th><th>GPUs</th><th>Run id</th>
<th>Last-step loss</th><th>Steady tokens/s</th><th>Peak allocated (MiB)</th><th>Wall seconds</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="small">The two-GPU run's rate is summed over both GPUs. Sources: each run's {code('train_summary.json')} and
{code('train_metrics.jsonl')} under {code('results/')}.</p>
</section>"""


def section_quality(pg: Page) -> str:
    ga, me, ff, sm = GATE, METHODS, FULL_FIT, N21_SUMMARY
    rows = [(f"<tr><td>{code('base')}</td><td>{code('Qwen2.5-1.5B-Instruct')}, no adapter</td>"
             f"<td>{pg.n(ga, '/base_exec_acc', '.2f')}</td><td>{pg.n(ga, '/base_valid_sql_rate', '.2f')}</td>"
             f"<td></td><td></td><td>{chip('info', 'reference')}</td></tr>")]
    default = pg.value(ga, "/default")
    for label, what in CANDIDATES:
        b = f"/decisions/{label}"
        promoted = pg.value(ga, b + "/promote")
        word = "promoted" + (", default" if label == default else "") if promoted else "blocked"
        rows.append(
            f"<tr><td>{code(label)}</td><td>{esc(what)}</td><td>{pg.n(ga, b + '/exec_acc', '.2f')}</td>"
            f"<td>{pg.n(ga, b + '/valid_sql_rate', '.2f')}</td><td>{pg.n(ga, b + '/gain', '+.2f')}</td>"
            f"<td>{pg.n(ga, b + '/ci_low', '.2f')} to {pg.n(ga, b + '/ci_high', '.2f')}</td>"
            f"<td>{chip('pass' if promoted else 'fail', word)}</td></tr>")
    q = "/qlora_vs_lora"
    mrows = []
    for run, name in (("run-lora", "LoRA"), ("run-qlora", "QLoRA (four-bit base)")):
        b = f"/runs/{run}"
        mrows.append(
            f"<tr><td>{esc(name)} {code(run)}</td><td>{pg.n(me, b + '/peak_mem_alloc_mb_per_gpu/0', ',.0f')}</td>"
            f"<td>{pg.n(me, b + '/peak_mem_reserved_mb_per_gpu/0', ',.0f')}</td>"
            f"<td>{pg.n(me, b + '/steady_tokens_per_s', ',.1f')}</td><td>{pg.n(me, b + '/wall_s', ',.0f')}</td>"
            f"<td>{pg.n(me, b + '/device_hours', '.2f')}</td><td>{pg.n(me, b + '/time_to_target/step', 'd')}</td>"
            f"<td>{pg.n(me, f'/quality/{run}/exec_acc', '.2f')}</td><td>{pg.n(me, b + '/final_loss', '.4f')}</td></tr>")
    return f"""
<section id="quality"><h2>Quality and the promotion gate</h2>
<p>Execution accuracy on the held-out set of {pg.n(ga, '/decisions/run-a/n', ',d')} text-to-SQL rows: the share of
predicted queries whose result, or end state for a change, matches the gold query's in SQLite. The pre-registered
rule promotes an adapter only if it gains at least {pg.n(ga, '/rule/min_gain', '.0f')} points over the base, the
{pg.n(ga, '/rule/ci_level', '.0f', scale=100.0)}% paired bootstrap interval of the gain is above zero, and the share
of valid SQL drops no more than {pg.n(ga, '/rule/max_valid_drop', '.0f')} points. All passes ran in one vLLM engine
in one session; the default is the promoted adapter with the highest execution accuracy.</p>
{quality_chart(pg)}
<div class="scroll"><table><thead><tr><th>Adapter</th><th>Trained</th><th>Execution accuracy</th><th>Valid SQL (%)</th>
<th>Gain (points)</th><th>Interval of the gain</th><th>Gate</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>The corrupted adapter is {code('run-a')} with every LoRA B matrix replaced by seeded noise of the same norm. It
answers almost like the base and was blocked on the gain; its interval alone excludes zero, so the
{pg.n(ga, '/rule/min_gain', '.0f')}-point bar is what blocked it. Source: {code(ga)}.</p>
<h3>LoRA against QLoRA</h3>
<div class="scroll"><table><thead><tr><th>Method</th><th>Peak allocated (MiB)</th><th>Peak reserved (MiB)</th>
<th>Steady tokens/s</th><th>Wall seconds</th><th>Device-hours</th><th>Step at target loss</th>
<th>Execution accuracy</th><th>Final loss</th></tr></thead><tbody>{''.join(mrows)}</tbody></table></div>
<p>QLoRA against LoRA: peak allocated memory {pg.n(me, q + '/memory_ratio', '.3f')} of LoRA's
({pg.n(me, q + '/memory_saving_mb', ',.0f')} MiB less), peak reserved {pg.n(me, q + '/reserved_ratio', '.3f')},
steady speed {pg.n(me, q + '/speed_ratio', '.3f')}, wall time {pg.n(me, q + '/wall_ratio', '.3f')}; execution
accuracy {pg.n(me, q + '/exec_acc_diff', '+.2f')} points. The QLoRA adapter was trained against the four-bit base and
evaluated on the {code('fp16')} base. Memory and speed were reported, not judged.</p>
<p>Full fine-tune probe ({code('Qwen2.5-0.5B-Instruct')}, every weight trainable, one forward, backward and AdamW
step on one {code('T4')}): fits: {pg.n(ff, '/fits', 's')}, peak allocated {pg.n(ff, '/peak_mem_alloc_mb_step', ',.0f')}
MiB through the step, {pg.n(ff, '/peak_mem_reserved_mb', ',.0f')} MiB reserved of {pg.n(ff, '/device_total_mb', ',.0f')}.
Only a probe; no full fine-tune was trained.</p>
<p class="small">The base model with its chat template scored {pg.n(sm, '/secondary/base-chat/exec_acc', '.2f')}, a
secondary number reported after the fact; it is not part of the rule. Sources: {code(me)}, {code(ff)}, {code(sm)}.</p>
</section>"""


def section_serving(pg: Page) -> str:
    sv = SERVING
    levels = [str(x) for x in pg.value(sv, "/levels")]
    rows = []
    for i, lv in enumerate(levels):
        for s, what in SETUPS:
            b = f"/setups/{s}/{lv}"
            over = "" if s == "base" else pg.pct(sv, f"/overhead/{s}/{lv}/p50/e2e")
            rows.append(
                f"<tr class='{'judged' if s == 'multi' else ''}'><td>{pg.n(sv, f'/levels/{i}', 'd')}</td><td>{code(s)}</td>"
                f"<td>{esc(what)}</td><td>{pg.n(sv, b + '/p50/e2e', ',.0f')}</td><td>{pg.n(sv, b + '/p95/e2e', ',.0f')}</td>"
                f"<td>{pg.n(sv, b + '/p50/ttft', ',.1f')}</td><td>{pg.n(sv, b + '/output_tokens_per_s', ',.1f')}</td>"
                f"<td>{pg.n(sv, b + '/n_ok', 'd')}</td><td>{pg.n(sv, b + '/n_failed', 'd')}</td><td>{over}</td></tr>")
    kind = "pass" if pg.value(sv, "/verdict") == "PASS" else "fail"
    icon = "&#10003;" if kind == "pass" else "&#10007;"
    verdict = f'<span class="chip {kind}"><span aria-hidden="true">{icon}</span> {pg.n(sv, "/verdict", "s")}</span>'
    single = ", ".join(f"{pg.pct(sv, f'/overhead/single/{lv}/p50/e2e')}" for lv in levels)
    ttft = ", ".join(f"{pg.pct(sv, f'/overhead/single/{lv}/p50/ttft')}" for lv in levels)
    return f"""
<section id="serving"><h2>Serving: several adapters on one vLLM server</h2>
<p>One {code('T4')}, vLLM {code('0.34.0')}, four setups in turn: the base model alone, one adapter ({code('run-a')}),
three adapters ({code('run-a')}, {code('run-2gpu')}, {code('run-qlora')}, requests spread across them) and the base
model again as a drift check. Held-out prompts in committed order, {pg.n(sv, '/max_tokens', 'd')} output tokens each,
greedy; {pg.n(sv, '/requests', 'd')} measured requests per level, {pg.n(sv, '/repeats', 'd')} repeats, closed loop from
the inference-bench load generator. Judged: three adapters against the base, {code('p50')} end-to-end latency
pooled over the repeats, at most {pg.n(sv, '/criteria/threshold', '.0f', scale=100.0)}% more at every level. Verdict:
{verdict}.</p>
{latency_chart(pg)}
<div class="scroll"><table><thead><tr><th>Concurrency</th><th>Setup</th><th>What</th><th>{code('p50')} end-to-end (ms)</th>
<th>{code('p95')} end-to-end (ms)</th><th>{code('p50')} first token (ms)</th><th>Output tokens/s</th><th>Ok</th><th>Failed</th>
<th>{code('p50')} end-to-end against base</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>One adapter alone added {single} to the {code('p50')} end-to-end latency at the three levels, and {ttft} to
its time to the first token. With one request at a time, three adapters cost about the same as one. With several
requests in a batch for different adapters, one adapter alone is less than half of the three-adapter overhead: mixing
three adapters in a batch roughly doubled the decode step again at concurrency
{pg.n(sv, '/levels/1', 'd')} and {pg.n(sv, '/levels/2', 'd')}. The servers used vLLM's Punica LoRA kernels with
their default settings for this GPU; tuned kernels or another vLLM version were not tried. Per-token latency is not shown for the adapters: their answers end before the fixed
token count, and the remaining tokens stream without text, so the client-side per-token figure counts only part of
the decode.</p>
<p class="small">The base model run last stayed within {pg.pct(sv, '/overhead/base-again/1/p50/e2e', '.1f')} of the
first base run. Source: {code(sv)} and the raw runs under {code('results/n51/raw/')}.</p>
</section>"""


def section_cost(pg: Page) -> str:
    log = pg.value(COST_LOG, "/rows")
    if len(log) != len(COST_LABELS):
        raise SiteError(f"{COST_LOG} has {len(log)} rows, the page labels {len(COST_LABELS)}: label the new row")
    rows = []
    for i in range(len(log)):
        b = f"/rows/{i}"
        rows.append(f"<tr><td>{pg.n(COST_LOG, b + '/Date', 's')}</td><td class='small'>{pg.n(COST_LOG, b + '/GPU', 's')}</td>"
                    f"<td class='small'>{pg.n(COST_LOG, b + '/Hours', 's')}</td>"
                    f"<td>${pg.n(COST_LOG, b + '/Cost (USD)', '.2f')}</td>"
                    f"<td>{esc(COST_LABELS[i])}</td></tr>")
    dev = []
    for src, run, name in ((SCALING, "run-1gpu", "one GPU"), (SCALING, "run-2gpu", "two GPUs, DDP"),
                           (METHODS, "run-lora", "LoRA"), (METHODS, "run-qlora", "QLoRA")):
        b = f"/runs/{run}"
        dev.append(f"<tr><td>{esc(name)} {code(run)}</td><td>{pg.n(src, b + '/time_to_target/step', 'd')}</td>"
                   f"<td>{pg.n(src, b + '/time_to_target/wall_s', ',.0f')}</td><td>{pg.n(src, b + '/device_hours', '.2f')}</td>"
                   f"<td class='small'>{code(src)}</td></tr>")
    return f"""
<section id="cost"><h2>Cost</h2>
<p>GPU spend in this repo: <b>${pg.n(COST_LOG, '/rows/*/Cost (USD)', '.2f', agg='sum')}</b> over
{pg.n(COST_LOG, '/rows/*/Cost (USD)', 'd', agg='count')} logged Kaggle sessions on the free tier, one of which failed
before training on a library version and was logged, not used. Device-hours count each GPU's hours.</p>
<div class="scroll"><table><thead><tr><th>Run</th><th>Step at target loss</th><th>Seconds to target loss</th>
<th>Device-hours, whole run</th><th>Source</th></tr></thead><tbody>{''.join(dev)}</tbody></table></div>
<div class="scroll"><table><thead><tr><th>Date</th><th>GPU</th><th>Hours</th><th>Cost</th><th>What ran</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="small">Date, GPU, hours and cost from {code(COST_LOG)}, one row per GPU session; the full description of each is there.</p>
</section>"""


CSS = """
:root{color-scheme:light;--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#d9d9d9;--lane:#f6f6f6;
--s0:#8a8a8a;--s1:#257de0;--s2:#f47230;--bad:#c62828;--pass:#0a7d24;--fail:#c62828;
--c1:#257de0;--c2:#7fb2ee;--c3:#00a888;--c4:#f47230;--c5:#8e5bd6;--c6:#c2185b;
--k0:#8a8a8a;--k1:#7fb2ee;--k2:#f47230;--k3:#bdbdbd;}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--fg:#efefef;--muted:#9c9c9c;
--line:#383838;--lane:#222222;--pass:#3fb950;--fail:#ff6b6b;--bad:#ff6b6b;}}
body{font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);
color:var(--fg);margin:0 auto;max-width:1080px;padding:0 20px 60px}
h1{font-size:26px;margin:28px 0 4px}h2{font-size:20px;margin:36px 0 8px;border-top:1px solid var(--line);
padding-top:20px}h3{font-size:16px;margin:20px 0 6px}
.banner{background:var(--lane);border-left:4px solid var(--s1);padding:10px 14px;margin:14px 0}
nav a{margin-right:12px;color:var(--fg)}a{color:var(--s1)}
table{border-collapse:collapse;margin:8px 0;font-size:14px}th,td{border-bottom:1px solid var(--line);
padding:5px 8px;text-align:left;vertical-align:top}th{color:var(--muted);font-weight:600}
tr.judged td{background:var(--lane)}
.scroll{overflow-x:auto}.small{font-size:12.5px;color:var(--muted)}code{font-size:12.5px}
.chip{display:inline-block;padding:1px 8px;border-radius:10px;border:1px solid currentColor;white-space:nowrap}
.chip.pass{color:var(--pass)}.chip.fail{color:var(--fail);font-weight:600}.chip.info{color:var(--muted)}
.chart{width:100%;max-width:720px;height:auto;display:block;margin:8px 0}.chart.wide{max-width:900px}
.chart text{fill:var(--fg);font-size:12px}.chart .lbl{fill:var(--muted)}
.bar.s0{fill:var(--s0)}.bar.s1{fill:var(--s1)}.bar.s2{fill:var(--s2)}.bar.bad{fill:var(--bad)}
.bar.k0{fill:var(--k0)}.bar.k1{fill:var(--k1)}.bar.k2{fill:var(--k2)}.bar.k3{fill:var(--k3)}
.axis{stroke:var(--line)}.lane{fill:var(--lane)}.ideal{stroke:var(--fg);stroke-dasharray:5 4;stroke-width:1.5}
polyline.run{fill:none;stroke-width:1.2;stroke-linejoin:round;opacity:.85}
.filters{margin:8px 0;font-size:14px}.filters label{margin:0 14px 0 4px}
.key{display:inline-block;width:12px;height:12px;margin-right:6px;border-radius:2px;vertical-align:-1px}
body:has(#f-lora:not(:checked)) .m-lora{display:none}
body:has(#f-qlora:not(:checked)) .m-qlora{display:none}
body:has(#f-g1:not(:checked)) .g-1{display:none}
body:has(#f-g2:not(:checked)) .g-2{display:none}
"""


def build(root: Path = ROOT) -> str:
    pg = Page(Sources(root))
    sections = [section_verdicts(pg), section_scaling(pg), section_runs(pg), section_quality(pg),
                section_serving(pg), section_cost(pg)]
    nav = "".join(f'<a href="#{a}">{t}</a>' for a, t in (
        ("verdicts", "Thresholds"), ("scaling", "Scaling"), ("runs", "Training runs"), ("quality", "Quality"),
        ("serving", "Serving"), ("cost", "Cost")))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Train to Serve: results</title><style>{CSS}</style></head>
<body>
<h1>Train to Serve: results</h1>
<p>A small open model, {code('Qwen2.5-1.5B-Instruct')}, tuned with LoRA and QLoRA for text-to-SQL on one and two
Kaggle {code('T4')} GPUs, scored on held-out data, gated by a pre-registered promotion rule and served with several
adapters on one vLLM server. The data is {code('gretelai/synthetic_text_to_sql')}, a synthetic dataset; the
held-out metric is execution accuracy in SQLite. Repository: <a href="{REPO}">{code(REPO)}</a>.</p>
<p class="banner">Small-scale by design: a single machine, one or two free GPUs, a fixed benchmark load. Nothing here
describes a production deployment. Every number on this page is read from a committed file, named beside it or in the
page source ({code('data-src')}); the page is rebuilt from those files and a test checks each number.</p>
<nav>{nav}</nav>
{''.join(sections)}
</body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m t2s.site", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "check"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, default=ROOT / "site")
    a = ap.parse_args(argv)
    page = build(ROOT)
    target = a.out / "index.html"
    if a.cmd == "check":
        if not target.is_file() or target.read_text() != page:
            print(f"{target} differs from a fresh build: run make site", file=sys.stderr)
            return 1
        print(f"{target} is up to date")
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    target.write_text(page)
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
