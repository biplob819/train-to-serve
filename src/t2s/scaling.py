"""The N3.1 scaling report: how much of a second GPU the 2-GPU run turned into training throughput.

The metric (specs/N3.1-lora-2gpu-scaling/spec.md, "The metric"):

    R_n = non-pad input tokens consumed in steps p+1 to S, summed over the ranks,
          / seconds from the end of step p to the end of training on rank 0's clock      (p = probe_steps, 25)
    E   = R_2 / (2 x R_1)

It is reported only when the two runs are the same training: configs that differ in dist.DIST_KEYS alone with the
same global batch, the same number of steps, and the same non-pad and padded tokens at every step (the 2 ranks'
micro-batches together are the 1-GPU run's accumulated micro-batches). Otherwise `comparable` is false, the problems
say why, and there is no verdict. A missing run raises MissingRun: nothing is extrapolated (L-15).

Also reported, never in the verdict: whole-run efficiency (warm-up included), padded tokens/s, samples/s, s/step,
per-GPU peak memory, device-hours, time and step to the target loss, an all-reduce bound from dist_check.json, and
the 1-GPU rate over N2.1's (N2.1 counted the collator's tokens, which include one prefetched micro-batch).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from t2s import dist, train

TARGET_WINDOW = 50  # trailing mean of the logged loss (the N2.1 summary's final-loss window)
REFERENCE_COUNTS = "N2.1 collator count (one prefetched micro-batch at each end of the window)"
_THRESHOLD = re.compile(r"2-GPU scaling efficiency of at least (\d+(?:\.\d+)?)\s*%")
_TARGET = re.compile(r"^- \*\*Target loss\*\*:[ \t]*(?P<v>.*)$", re.MULTILINE)


class MissingRun(FileNotFoundError):
    """A run the report needs is not in the results folder."""


def threshold_from_prereg(text: str) -> float | None:
    m = _THRESHOLD.search(text)
    return round(float(m.group(1)) / 100, 6) if m else None


def target_from_prereg(text: str) -> float | None:
    """The N3.1 amendment's target loss, or None when the slot says none (or is absent)."""
    m = _TARGET.search(text)
    if not m or re.match(r"\s*none\b", m["v"], re.IGNORECASE):
        return None
    n = re.search(r"\d*\.\d+", m["v"])
    return float(n.group()) if n else None


def time_to_target(metrics: list[dict], target: float, window: int = TARGET_WINDOW) -> dict | None:
    """The first logged step whose trailing `window`-step mean loss is at or below `target` (None: never)."""
    for k in range(window, len(metrics) + 1):
        if sum(m["loss"] for m in metrics[k - window:k]) / window <= target:
            return {"step": metrics[k - 1]["step"], "wall_s": metrics[k - 1]["wall_s"]}
    return None


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def _load(results: Path, label: str) -> dict:
    d = Path(results) / "runs" / label
    f = d / "train_summary.json"
    if not f.is_file():
        raise MissingRun(f"{label}: no runs/{label}/train_summary.json: the run did not finish, nothing is "
                         "extrapolated")
    run = {"summary": json.loads(f.read_text())}
    for name in ("step_tokens", "train_metrics"):
        p = d / f"{name}.jsonl"
        run[name] = _jsonl(p) if p.is_file() else None
    return run


def _run_problems(label: str, run: dict, cfg: dict) -> list[str]:
    s, p = run["summary"], []
    world = int(cfg["gpus"])
    want_wrapper = cfg["dist_backend"] if cfg["dist_backend"] in dist.STRATEGIES else "none"
    if s.get("config_hash") != train.config_hash(cfg):
        p.append(f"{label}: config_hash is not the config's ({str(s.get('config_hash'))[:12]})")
    if s.get("world_size") != world or len(s.get("ranks") or []) != world:
        p.append(f"{label}: world_size {s.get('world_size')} with {len(s.get('ranks') or [])} ranks, the config "
                 f"asks for {world}")
    if s.get("wrapper") != want_wrapper:
        p.append(f"{label}: the Trainer's wrapper was {s.get('wrapper')!r}, the config asks for {want_wrapper!r}")
    if s.get("global_batch") != dist.global_batch(cfg):
        p.append(f"{label}: global batch {s.get('global_batch')}, the config's is {dist.global_batch(cfg)}")
    st = run["step_tokens"]
    if st is None:
        p.append(f"{label}: no step_tokens.jsonl")
    else:
        if [r["step"] for r in st] != list(range(1, len(st) + 1)) or len(st) != s.get("steps"):
            p.append(f"{label}: step_tokens.jsonl does not hold steps 1 to {s.get('steps')}")
        if sum(r["tokens"] for r in st) != s.get("consumed_tokens"):
            p.append(f"{label}: the step tokens add up to {sum(r['tokens'] for r in st)}, not the summary's "
                     f"consumed_tokens {s.get('consumed_tokens')}")
        if sum(r["padded_tokens"] for r in st) != s.get("consumed_padded_tokens"):
            p.append(f"{label}: the padded step tokens do not add up to consumed_padded_tokens")
        probe = s.get("probe_steps")
        if (isinstance(probe, int) and 0 < probe <= len(st)
                and sum(r["tokens"] for r in st[:probe]) != s.get("consumed_tokens_at_probe")):
            p.append(f"{label}: consumed_tokens_at_probe is not the step tokens of steps 1 to {probe}")
    for key in ("consumed_tokens", "consumed_padded_tokens"):
        if sum(r.get(key, 0) for r in s.get("ranks") or []) != s.get(key):
            p.append(f"{label}: the ranks' {key} do not add up to the run's")
    probe, steps = s.get("probe_steps"), s.get("steps")
    if not (isinstance(probe, int) and isinstance(steps, int) and 0 < probe < steps):
        p.append(f"{label}: probe_steps {probe} is not inside the run's {steps} steps: no steady window")
    for key in ("wall_s", "t_probe_s"):
        if not (isinstance(s.get(key), int | float) and math.isfinite(s[key]) and s[key] > 0):
            p.append(f"{label}: {key} is {s.get(key)!r}, not a positive time")
    return p


def _steady(s: dict) -> float | None:
    window = s["wall_s"] - s["t_probe_s"]
    return (s["consumed_tokens"] - s["consumed_tokens_at_probe"]) / window if window > 0 else None


def _figures(run: dict, target: float | None) -> dict:
    s = run["summary"]
    ranks = s.get("ranks") or []
    out = {
        "run_id": s.get("run_id"), "world_size": s.get("world_size"), "wrapper": s.get("wrapper"),
        "global_batch": s.get("global_batch"), "steps": s.get("steps"), "probe_steps": s.get("probe_steps"),
        "wall_s": s.get("wall_s"), "steady_window_s": None, "steady_tokens_per_s": None,
        "steady_padded_tokens_per_s": None, "steady_s_per_step": None,
        "tokens_per_s": s["consumed_tokens"] / s["wall_s"],
        "padded_tokens_per_s": s["consumed_padded_tokens"] / s["wall_s"],
        "samples_per_s": s["steps"] * s["global_batch"] / s["wall_s"],
        "peak_mem_alloc_mb_per_gpu": [r.get("peak_mem_alloc_mb") for r in ranks],
        "peak_mem_reserved_mb_per_gpu": [r.get("peak_mem_reserved_mb") for r in ranks],
        "gpu_names": [r.get("gpu_name") for r in ranks],
        "device_hours": s["wall_s"] * len(ranks) / 3600,
        "time_to_target": (time_to_target(run["train_metrics"], target) if target is not None
                           and run["train_metrics"] else None),
    }
    window = s["wall_s"] - s["t_probe_s"]
    if window > 0:
        out.update(steady_window_s=window, steady_tokens_per_s=_steady(s),
                   steady_padded_tokens_per_s=(s["consumed_padded_tokens"] - s["consumed_padded_tokens_at_probe"])
                   / window, steady_s_per_step=window / (s["steps"] - s["probe_steps"]))
    return out


def pair_problems(r1: dict, r2: dict, first: str, second: str) -> list[str]:
    """Two runs are the same training only with the same steps, steady window and data, and the same non-pad and
    padded tokens at every step (N3.1: 1 vs 2 GPUs; N4.1: LoRA vs QLoRA). `first` and `second` name the sides."""
    s1, s2 = r1["summary"], r2["summary"]
    problems = []
    if s1.get("steps") != s2.get("steps"):
        problems.append(f"steps: {s1.get('steps')} {first}, {s2.get('steps')} {second}")
    if s1.get("probe_steps") != s2.get("probe_steps"):
        problems.append("probe_steps differ: the steady windows are not the same steps")
    if s1.get("data_hash") != s2.get("data_hash"):
        problems.append("data_hash differs between the runs")
    a, b = r1["step_tokens"] or [], r2["step_tokens"] or []
    if len(a) != len(b):  # N4.1 verifier minor M-e: never compare only the steps both lists have
        problems.append(f"step_tokens: {len(a)} steps {first}, {len(b)} {second}: not the same micro-batches")
        return problems
    for x, y in zip(a, b, strict=True):
        if (x["tokens"], x["padded_tokens"]) != (y["tokens"], y["padded_tokens"]):
            problems.append(f"step {x['step']}: {x['tokens']} non-pad / {x['padded_tokens']} padded tokens {first}, "
                            f"{y['tokens']} / {y['padded_tokens']} {second}: not the same micro-batches")
            break
    return problems


def report(results: Path, one: str, two: str, cfg_one: dict, cfg_two: dict, *, threshold: float | None,
           target_loss: float | None = None, reference: Path | None = None) -> dict:
    results = Path(results)
    runs = {one: _load(results, one), two: _load(results, two)}
    problems = [f"configs: {p}" for p in dist.comparable_problems(cfg_one, cfg_two)]
    if int(cfg_one["gpus"]) != 1 or int(cfg_two["gpus"]) < 2:
        problems.append(f"configs: {cfg_one['gpus']} and {cfg_two['gpus']} GPUs, expected 1 and 2")
    problems += _run_problems(one, runs[one], cfg_one) + _run_problems(two, runs[two], cfg_two)
    s1, s2 = runs[one]["summary"], runs[two]["summary"]
    problems += pair_problems(runs[one], runs[two], "on 1 GPU", f"on {s2.get('world_size')}")
    figures = {}
    for label in (one, two):
        try:
            figures[label] = _figures(runs[label], target_loss)
        except (KeyError, TypeError, ZeroDivisionError) as exc:
            problems.append(f"{label}: its figures cannot be computed ({type(exc).__name__}: {exc})")
    comparable = not problems
    efficiency = whole = None
    if len(figures) == 2:
        r1, r2 = figures[one]["steady_tokens_per_s"], figures[two]["steady_tokens_per_s"]
        if r1 and r2:
            efficiency = r2 / (2 * r1)
        whole = figures[two]["tokens_per_s"] / (2 * figures[one]["tokens_per_s"])
    if efficiency is None:
        comparable = False
    if not comparable:
        verdict = "not comparable"
    elif threshold is None:
        verdict = "no threshold"
    else:
        verdict = "PASS" if efficiency >= threshold else "FAIL"
    p = s1.get("probe_steps")
    rep = {
        "one": one, "two": two, "comparable": comparable, "problems": problems,
        "efficiency": efficiency if comparable else None, "efficiency_whole_run": whole if comparable else None,
        "verdict": verdict, "threshold": threshold, "target_loss": target_loss,
        "metric": (f"R_n = non-pad input tokens consumed in steps {p + 1 if isinstance(p, int) else '?'} to "
                   f"{s1.get('steps')}, summed over ranks, / seconds from the end of step {p} to the end of "
                   "training on rank 0's clock; E = R_2 / (2 x R_1), with the same global batch, steps and per-step "
                   "tokens on both runs"),
        "runs": figures, "strategy": cfg_two["dist_backend"],
        "simulated": not (s1.get("simulated") is False and s2.get("simulated") is False),
        "allreduce_bound": None, "reference": None,
    }
    dc = results / "dist_check.json"
    if dc.is_file() and one in figures and figures[one]["steady_s_per_step"]:
        med = (json.loads(dc.read_text()).get("allreduce") or {}).get("median_s")
        if isinstance(med, int | float) and med > 0:
            half = figures[one]["steady_s_per_step"] / 2
            rep["allreduce_bound"] = {
                "allreduce_median_s": med, "one_gpu_s_per_step": figures[one]["steady_s_per_step"],
                "efficiency_upper_bound": half / (half + med),
                "label": ("estimate: half the 1-GPU step time plus one all-reduce of the LoRA gradients with no "
                          "overlap; DDP overlaps the sync with the backward pass, so the measured E can be higher"),
            }
    if reference is not None:
        ref = json.loads((Path(reference) / "train_summary.json").read_text())
        mine = figures.get(one, {}).get("steady_tokens_per_s")
        rep["reference"] = {"run_id": ref.get("run_id"), "steady_tokens_per_s": ref.get("steady_tokens_per_s"),
                            "ratio": mine / ref["steady_tokens_per_s"] if mine and ref.get("steady_tokens_per_s")
                            else None, "counts": REFERENCE_COUNTS}
    return rep


def write(path: Path, rep: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")


def _diff(a, b, path: str, out: list[str], name: str = "scaling.json") -> None:
    """Every difference between a committed report `a` and a recomputed one `b` (N4.1 reuses it for methods.json)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            _diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}" if path else k, out, name)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _diff(x, y, f"{path}[{i}]", out, name)
    elif (isinstance(a, int | float) and isinstance(b, int | float) and not isinstance(a, bool)
          and not isinstance(b, bool)):
        if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
            out.append(f"{name} {path} is {a!r}, the landed files give {b!r}")
    elif a != b:
        out.append(f"{name} {path} is {a!r}, the landed files give {b!r}")


def check(results: Path, cfg_one: dict, cfg_two: dict, *, threshold: float | None,
          target_loss: float | None = None) -> list[str]:
    """The committed scaling.json against a report recomputed from the run files ([] when they agree). The N2.1
    cross-check is left out: it reads another node's results."""
    f = Path(results) / "scaling.json"
    if not f.is_file():
        return ["no scaling.json"]
    committed = json.loads(f.read_text())
    try:
        fresh = report(results, committed.get("one", "run-1gpu"), committed.get("two", "run-2gpu"), cfg_one, cfg_two,
                       threshold=threshold, target_loss=target_loss)
    except MissingRun as exc:
        return [str(exc)]
    out: list[str] = []
    _diff({k: v for k, v in committed.items() if k != "reference"},
          {k: v for k, v in fresh.items() if k != "reference"}, "", out)
    return out
