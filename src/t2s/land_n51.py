"""`t2s land ZIP --node N5.1`: bring the owner's Kaggle n51 zip into results/n51, the zip treated as untrusted.

The zip rules are N2.1's (t2s.land, D-10), with one top-level folder `n51/` and only the files the N5.1 notebook
writes. The flow is N3.1's (t2s.land_n31.land_node): checked, extracted by hand into a fresh temp folder, read only as
JSON, JSONL and text, copied in whole or not at all, never over an earlier run.

Then the contract, from the repo at the tag the notebook cloned (never the working tree): the prereg there holds the
owner's Amendment 3 with every slot filled and agreeing with the serving config at the tag; the session is this tag's
Kaggle run on one T4 (CUDA_VISIBLE_DEVICES=0, PCI bus order) with ibench recorded; the vLLM smoke passed;
adapters.json holds every candidate with the sha256 of its train summary at the tag; bad_adapter.json is the config's
recipe built from that source; every eval pass covers the tag's held-out set; gate.json and serve_default.json are
exactly what the landed passes give; every raw run passes ibench's schemas, is a measured vLLM run on a T4 at the tag's
commit; and serving.json is exactly what the raw runs give. A failed step lands labelled partial and may hold nothing
a later step writes. No commit, nothing sent upstream.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from t2s import gate, generate, guards, serve
from t2s import land as n21
from t2s import land_n31 as n31
from t2s.land import DEFAULT_LIMITS, Limits, Outcome, Refused, Report, _git, _guard, _sha256

TAG = "t2s-n51-v1"
NODE = "N5.1"
TOP = "n51"
FAILABLE_STEPS = ("setup", "vllm-smoke", "prep", "adapters", "corrupt", "generate", "gate", "bench-base",
                  "bench-single", "bench-multi", "bench-base-again", "serve-report", "package")
BENCH_STEP = {s: f"bench-{s}" for s in serve.SETUPS}
TOP_FILES = ("session.json", "pip-freeze.txt", "pip-freeze-vllm.txt", "smoke.json", "adapters.json",
             "bad_adapter.json", "gold.json", "gate.json", "serve_default.json", "serve_runs.jsonl", "serving.json")
EVAL_FILES = ("generations.jsonl", "meta.json", "predictions.jsonl", "scores.json")
EVAL_SAMPLES = "eval/gpu_samples.jsonl"
RAW_FILES = ("run.json", "requests.jsonl", "gpu.jsonl")
SESSION_KEYS = ("provider", "tag", "commit", "prereg_sha256", "failed_step", "error", "gpus", "driver_cuda",
                "cuda_visible_devices", "cuda_device_order", "kernel_python", "kernel_packages", "vllm", "ibench",
                "cpu_count", "steps_min", "session_hours", "finished_at")
KERNEL_PACKAGES = ("torch", "transformers", "peft")
# The step that writes each file. session.json and the pip freezes are written whatever happened; the smoke and the
# adapters and corrupt steps write their reports pass or fail; generate writes each pass as it finishes; the gate
# scores the passes (predictions, scores, gold.json) and writes gate.json and serve_default.json; each bench step
# appends its runs to serve_runs.jsonl (the first bench creates it) and writes raw/<run_id>/; serve-report writes
# serving.json.
WRITTEN_BY_TOP = {"smoke.json": "vllm-smoke", "adapters.json": "adapters", "bad_adapter.json": "corrupt",
                  "gold.json": "gate", "gate.json": "gate", "serve_default.json": "gate",
                  "serve_runs.jsonl": "bench-base", "serving.json": "serve-report"}
EVAL_STEP = {"generations.jsonl": "generate", "meta.json": "generate", "predictions.jsonl": "gate",
             "scores.json": "gate"}
LANDING_KEYS = ("status", "failed_step", "tag", "tag_commit", "prereg_sha256", "prereg_commit", "model",
                "model_revision", "adapter_sha256", "gate_verdict", "default", "blocked_bad", "serving_verdict",
                "multi_overhead_p50", "metric", "gpus", "driver")


@dataclass(frozen=True)
class Expect:
    """What the run must be, from the repo at the tag (never from the zip)."""

    tag: str
    tag_commit: str
    prereg_sha256: str
    prereg_now_sha256: str | None
    prereg_commit: str | None
    serve_cfg: dict
    train_cfg: dict
    expected: dict
    criteria: dict
    default_rule: tuple
    data_hash: str
    n_eval: int
    provider: str = "kaggle"
    gpu_name: str = "T4"


def eval_labels(cfg: dict) -> tuple[str, ...]:
    g = cfg["gate"]
    return (g["base"], *g["candidates"], g["bad"]["label"])


# ---------- the zip's layout ----------

_LABEL = re.compile(r"(base|bad|run-[a-z0-9-]+)")


def is_allowed(parts: tuple[str, ...], is_dir: bool = False) -> bool:
    n = len(parts)
    if is_dir:
        return n == 0 or (n == 1 and parts[0] in ("eval", "raw")) or (
            n == 2 and ((parts[0] == "eval" and bool(_LABEL.fullmatch(parts[1])))
                        or (parts[0] == "raw" and bool(serve.RUN_ID.fullmatch(parts[1])))))
    if n == 1:
        return parts[0] in TOP_FILES
    if n == 2:
        return "/".join(parts) == EVAL_SAMPLES
    return n == 3 and ((parts[0] == "eval" and bool(_LABEL.fullmatch(parts[1])) and parts[2] in EVAL_FILES)
                       or (parts[0] == "raw" and bool(serve.RUN_ID.fullmatch(parts[1])) and parts[2] in RAW_FILES))


def written_by(rel: str) -> str | None:
    parts = tuple(rel.split("/"))
    if len(parts) == 1:
        return WRITTEN_BY_TOP.get(parts[0])
    if rel == EVAL_SAMPLES:
        return "generate"
    if len(parts) == 3 and parts[0] == "eval":
        return EVAL_STEP.get(parts[2])
    if len(parts) == 3 and parts[0] == "raw" and (m := serve.RUN_ID.fullmatch(parts[1])):
        return BENCH_STEP[m.group("setup")]
    return None


# ---------- what the run must be ----------


def expectations(repo: Path, tag: str = TAG) -> Expect:
    from t2s import adapters

    repo = Path(repo)
    try:
        commit = _git(repo, "rev-list", "-n", "1", tag).decode().strip()
        prereg = _git(repo, "show", f"{tag}:docs/prereg.md")
        prereg_commit = _git(repo, "rev-list", "-n", "1", tag, "--", "docs/prereg.md").decode().strip() or None
    except Exception as exc:
        raise Refused(f"cannot resolve tag {tag} and its docs/prereg.md with git ({type(exc).__name__}): run this "
                      "from the train-to-serve checkout that has the tag") from exc
    text = prereg.decode()
    slots = guards.amendment_slots(text, guards.N51_AMENDMENT)
    if slots is None:
        raise Refused(f"docs/prereg.md at {tag} has no '## {guards.N51_AMENDMENT}' section: no measured N5.1 run "
                      "can have run from this tag")
    with tempfile.TemporaryDirectory(prefix="t2s-land51-") as d:
        root = Path(d)
        (root / "docs").mkdir()
        (root / "docs" / "prereg.md").write_bytes(prereg)
        cfg_path = root / guards.SERVE_CONFIG
        cfg_path.parent.mkdir(parents=True)
        cfg_path.write_bytes(n31._at_tag(repo, tag, guards.SERVE_CONFIG.as_posix()))
        try:
            cfg = serve.load_config(cfg_path)
        except serve.ConfigError as exc:
            raise Refused(f"{guards.SERVE_CONFIG} at {tag}: {exc}") from exc
        problems = guards.n51_prereg_problems(cfg, root)
        if problems:
            raise Refused([f"prereg at {tag}: {p}" for p in problems])
        tc = n31._config_at(repo, tag, cfg["train_config"])
        for c in cfg["gate"]["candidates"].values():
            dest = root / c["summary"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(n31._at_tag(repo, tag, c["summary"]))
        try:
            specs = adapters.specs(cfg, tc, root)
        except adapters.AdapterError as exc:
            raise Refused(f"train summaries at {tag}: {exc}") from exc
    parsed = serve.parse_amendment(slots)
    manifest = json.loads(n31._at_tag(repo, tag, guards.MANIFEST.as_posix()))
    now = repo / "docs" / "prereg.md"
    return Expect(tag=tag, tag_commit=commit, prereg_sha256=_sha256(prereg),
                  prereg_now_sha256=_sha256(now.read_bytes()) if now.is_file() else None, prereg_commit=prereg_commit,
                  serve_cfg=cfg, train_cfg=tc, expected={lab: s["sha256"] for lab, s in specs.items()},
                  criteria=parsed["criteria"], default_rule=parsed["default_rule"], data_hash=manifest["data_hash"],
                  n_eval=int(manifest["counts"]["eval"]))


def gate_kwargs(expect: Expect, root: Path) -> dict:
    """gate.decide's arguments for this run: the expected sha256 from the tag (the bad adapter's from its landed
    record, which _bad_problems checks against the tag's recipe) and Amendment 3's default rule."""
    g = expect.serve_cfg["gate"]
    rec = json.loads((Path(root) / "bad_adapter.json").read_text()) if (Path(root) / "bad_adapter.json").is_file() \
        else {}
    rule, named = expect.default_rule
    return {"base": g["base"], "candidates": list(g["candidates"]),
            "expected": {**expect.expected, g["bad"]["label"]: rec.get("sha256")}, "bad": g["bad"]["label"],
            "rule": rule, "named": named, "seed": int(expect.train_cfg["eval"].get("seed", 0)),
            "model": expect.train_cfg["model"]["name"], "revision": expect.train_cfg["model"].get("revision")}


# ---------- validation ----------


def _session_problems(s, expect: Expect, mode: str) -> list[str]:
    if not isinstance(s, dict):
        return ["session.json is not a JSON object"]
    p, more = n31.session_basics(s, expect, mode, SESSION_KEYS, FAILABLE_STEPS, KERNEL_PACKAGES,
                                 ("kernel_python", "vllm", "ibench"))
    if "cpu_count" in s and not (isinstance(s["cpu_count"], int) and not isinstance(s["cpu_count"], bool)
                                 and s["cpu_count"] > 0):
        p.append(f"session cpu_count is {s['cpu_count']!r}, expected os.cpu_count()'s integer")
    if not more:
        return p
    if s.get("cuda_visible_devices", "0") != "0":
        p.append(f"session cuda_visible_devices is {s['cuda_visible_devices']!r}, the notebook sets '0'")
    if s.get("cuda_device_order", "PCI_BUS_ID") != "PCI_BUS_ID":
        p.append(f"session cuda_device_order is {s['cuda_device_order']!r}, the notebook sets 'PCI_BUS_ID'")
    if "gpus" in s:
        gpus = s["gpus"]
        if not isinstance(gpus, list) or not gpus or not all(isinstance(g, str) for g in gpus):
            p.append(f"session gpus is {gpus!r}, not a non-empty list of nvidia-smi lines")
        elif any(expect.gpu_name not in g for g in gpus):
            p.append(f"session gpus: not all {expect.gpu_name}s ({gpus})")
    return p


def _adapters_problems(d, expect: Expect) -> list[str]:
    if not isinstance(d, dict):
        return ["adapters.json is not a JSON object"]
    p = []
    if d.get("ok") is not True or d.get("problems") != []:
        p.append(f"adapters.json ok is {d.get('ok')!r} with problems {d.get('problems')!r}")
    got = d.get("adapters") if isinstance(d.get("adapters"), dict) else {}
    if sorted(got) != sorted(expect.expected):  # adapters-fetch writes its report with sorted keys
        p.append(f"adapters.json holds {sorted(got)}, the config's candidates are {sorted(expect.expected)}")
    for lab, want in expect.expected.items():
        a = got.get(lab) if isinstance(got.get(lab), dict) else {}
        for key in ("sha256", "expected_sha256"):
            if a.get(key) != want:
                p.append(f"adapters.json {lab} {key} is {a.get(key)!r}, its train summary at the tag says {want!r}")
    return p


def _bad_problems(d, expect: Expect) -> list[str]:
    if not isinstance(d, dict):
        return ["bad_adapter.json is not a JSON object"]
    b = expect.serve_cfg["gate"]["bad"]
    p = []
    for key, want in (("label", b["label"]), ("source", b["source"]), ("corruption", b["corruption"]),
                      ("seed", b["seed"]), ("scale", b["scale"]), ("source_sha256", expect.expected[b["source"]]),
                      ("simulated", False)):
        if d.get(key) != want:
            p.append(f"bad_adapter.json {key} is {d.get(key)!r}, the config at the tag says {want!r}")
    sha = d.get("sha256")
    if not (isinstance(sha, str) and n21.HEX64.fullmatch(sha)) or sha in expect.expected.values():
        p.append(f"bad_adapter.json sha256 {sha!r} is not a new adapter's sha256")
    return p


def _eval_rows_problems(root: Path, have: set[str], expect: Expect) -> list[str]:
    p = []
    for lab in eval_labels(expect.serve_cfg):
        for name in ("predictions.jsonl", "generations.jsonl"):
            rel = f"eval/{lab}/{name}"
            if rel in have:
                n = sum(1 for x in (root / rel).read_text().splitlines() if x.strip())
                if n != expect.n_eval:
                    p.append(f"eval {lab}: {n} rows in {name}, the held-out set at the tag has {expect.n_eval}")
                break
    return p


def _raw_problems(root: Path, expect: Expect) -> list[str]:
    """Every raw run: ibench's raw types and schemas, and a measured vLLM run on a T4 from this tag's commit."""
    p = list(serve.raw_schema_problems(root))
    e = expect.serve_cfg["serve"]["engine"]
    m = expect.train_cfg["model"]
    for d in sorted((root / "raw").iterdir()) if (root / "raw").is_dir() else []:
        f = d / "run.json"
        if not f.is_file():
            p.append(f"raw/{d.name}: no run.json")
            continue
        run = json.loads(f.read_text())
        w = f"raw/{d.name}/run.json"
        for key, want in (("engine", "vllm"), ("simulated", False), ("provider", expect.provider),
                          ("git_sha", expect.tag_commit), ("model", m["name"]), ("model_revision", m.get("revision")),
                          ("max_model_len", int(e["max_model_len"])),
                          ("gpu_memory_utilization", float(e["gpu_memory_utilization"])), ("prefix_cache", False)):
            if run.get(key) != want:
                p.append(f"{w} {key} is {run.get(key)!r}, expected {want!r}")
        if not (isinstance(run.get("gpu_name"), str) and expect.gpu_name in run["gpu_name"]):
            p.append(f"{w} gpu_name is {run.get('gpu_name')!r}, not a {expect.gpu_name}")
    return p


def validate(root: Path, expect: Expect) -> Report:
    root = Path(root)
    rep = Report()
    docs = n21._Docs(root, rep.problems)
    session = docs.get("session.json")
    if not (root / "session.json").is_file():
        rep.problems.append("missing session.json: this zip was not written by the N5.1 Kaggle notebook")
        session = None
    elif isinstance(session, dict) and session.get("failed_step") is not None:
        rep.mode = "partial"
    full = rep.mode == "full"
    failed_at = session.get("failed_step") if isinstance(session, dict) else None
    if session is not None:
        _guard(rep.problems, "session.json", lambda: _session_problems(session, expect, rep.mode))

    def passed(step: str) -> bool:
        return full or (failed_at in FAILABLE_STEPS and FAILABLE_STEPS.index(failed_at) > FAILABLE_STEPS.index(step))

    have = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    labels = eval_labels(expect.serve_cfg)
    required = (*TOP_FILES, *(f"eval/{lab}/{f}" for lab in labels for f in EVAL_FILES), EVAL_SAMPLES)
    if full:
        rep.problems += [f"missing {f}: a full run writes it" for f in required if f not in have]
        for f in ("pip-freeze.txt", "pip-freeze-vllm.txt"):
            if f in have and not (root / f).read_text().strip():
                rep.problems.append(f"{f} is empty")
    else:
        # serve_runs.jsonl is appended by every bench step: after a failure at a later bench it is the earlier ones'.
        by_step = lambda rel: None if rel == "serve_runs.jsonl" and passed("bench-base") else written_by(rel)
        rep.problems += n31.later_files_problems(root, failed_at, FAILABLE_STEPS, by_step)
        absent = [f for f in required if f not in have]
        if absent:
            rep.notes.append(f"the run stopped at {failed_at}; {len(absent)} files a full run has were not produced: "
                             f"{', '.join(absent)}")

    for rel, step, check in (("smoke.json", "vllm-smoke",
                              lambda d: [f"smoke: {x}" for x in generate.smoke_report_problems(d)]),
                             ("adapters.json", "adapters", lambda d: _adapters_problems(d, expect)),
                             ("bad_adapter.json", "corrupt", lambda d: _bad_problems(d, expect))):
        if rel in have:
            if passed(step):
                _guard(rep.problems, rel, lambda rel=rel, check=check: check(docs.get(rel)))
            elif failed_at == step and isinstance(docs.get(rel), dict):
                rep.notes += [f"the {step} report records why the run stopped: {x}"
                              for x in docs.get(rel).get("problems") or []]
        elif not full and passed(step):
            rep.problems.append(f"missing {rel}: the run passed {step} before it failed at {failed_at}")

    _guard(rep.problems, "eval", lambda: _eval_rows_problems(root, have, expect))
    gate_rep = None
    if "gate.json" in have and passed("gate"):
        def _gate() -> list[str]:
            nonlocal gate_rep
            gate_rep = docs.get("gate.json")
            return gate.check(root, root / "eval", **gate_kwargs(expect, root))
        _guard(rep.problems, "gate.json", _gate)
    serving = None
    if any(f.startswith("raw/") for f in have):
        _guard(rep.problems, "raw", lambda: _raw_problems(root, expect))
    if "serving.json" in have:
        def _serving() -> list[str]:
            nonlocal serving
            serving = docs.get("serving.json")
            out = serve.check(root, expect.serve_cfg, expect.criteria, expect.train_cfg)
            if isinstance(serving, dict) and serving.get("problems"):
                out += [f"serving.json: the bench is not the plan: {x}" for x in serving["problems"]]
            return out
        _guard(rep.problems, "serving.json", _serving)

    if expect.prereg_now_sha256 != expect.prereg_sha256:
        rep.problems.append("prereg: docs/prereg.md is missing or differs from the one at the tag the run cloned "
                            f"(tag {expect.prereg_sha256[:12]}, now {(expect.prereg_now_sha256 or 'none')[:12]})")
    rep.facts = _facts(rep.mode, session, gate_rep, serving, expect, docs.get("bad_adapter.json"))
    return rep


def _facts(mode: str, session, g, serving, expect: Expect, bad) -> dict:
    s = session if isinstance(session, dict) else {}
    gpus = [x for x in s.get("gpus", []) if isinstance(x, str)] if isinstance(s.get("gpus"), list) else []
    first = [x.strip() for x in gpus[0].split(",")] if gpus else []
    g = g if isinstance(g, dict) else {}
    sv = serving if isinstance(serving, dict) else {}
    metric = expect.criteria["metric"]
    multi = (sv.get("overhead") or {}).get("multi") or {}
    bad_label = expect.serve_cfg["gate"]["bad"]["label"]
    return {"status": mode, "failed_step": s.get("failed_step"), "tag": expect.tag, "tag_commit": expect.tag_commit,
            "prereg_sha256": expect.prereg_sha256, "prereg_commit": expect.prereg_commit,
            "model": expect.train_cfg["model"]["name"], "model_revision": expect.train_cfg["model"].get("revision"),
            "adapter_sha256": {**expect.expected,
                               **({bad_label: bad.get("sha256")} if isinstance(bad, dict) else {})},
            "gate_verdict": g.get("verdict"), "default": g.get("default"), "blocked_bad": g.get("blocked_bad"),
            "serving_verdict": sv.get("verdict"), "metric": metric,
            "multi_overhead_p50": {c: ((v or {}).get("p50") or {}).get(metric) for c, v in multi.items()},
            "run_ids": {}, "gpus": gpus, "gpu_name": first[0] if first else None,
            "driver": first[1] if len(first) > 1 else None, "session_hours": s.get("session_hours"),
            "finished_at": s.get("finished_at")}


# ---------- the compute-log row, the next commands, landing ----------


def compute_log_row(facts: dict) -> str:
    gpu_cell = (f"1 x T4 ({facts['gpu_name']}; CUDA_VISIBLE_DEVICES=0, {len(facts['gpus'])} listed)"
                if facts["gpus"] else "no GPU recorded (setup failed)")
    if facts["status"] == "partial":
        what = f"{NODE} promotion gate and multi-LoRA serving, PARTIAL: failed at {facts['failed_step']}"
    else:
        ov = ", ".join(f"c{c} {v:+.1%}" if isinstance(v, int | float) else f"c{c} n/a"
                       for c, v in sorted(facts["multi_overhead_p50"].items(), key=lambda kv: int(kv[0])))
        what = (f"{NODE} promotion gate and multi-LoRA serving: gate {facts['gate_verdict']} (default "
                f"{facts['default']}, bad adapter blocked: {facts['blocked_bad']}); multi-LoRA p50 {facts['metric']} "
                f"overhead against base {ov} ({facts['serving_verdict']})")
    what += f" (tag {facts['tag']})"
    cells = [(facts["finished_at"] or "")[:10], "Kaggle", gpu_cell, f"{round(facts['session_hours'] or 0, 2)}", "0",
             what, "n51 (gate.json, serving.json)"]
    return "| " + " | ".join(cells) + " |"


def next_commands(repo: Path, facts: dict) -> list[str]:
    if facts["status"] == "partial":
        msg = f"{NODE}: Kaggle run failed at {facts['failed_step']}, partial results published"
    else:
        msg = f"{NODE}: Kaggle promotion gate and multi-LoRA serving results"
    return [f"{n21.tests_command(repo)} tests/test_n51_serve_run.py", f"python3 harness/node_converge.py {NODE}",
            f"git add results/{TOP} docs/compute-log.md", f'git commit -m "{msg}"']


def land(zip_path: Path, repo: Path, *, expect: Expect | None = None, tag: str = TAG,
         limits: Limits = DEFAULT_LIMITS, now: dt.datetime | None = None) -> Outcome:
    return n31.land_node(sys.modules[__name__], zip_path, repo, expect=expect, tag=tag, limits=limits, now=now)


def format_outcome(out: Outcome) -> str:
    f = out.facts
    result = None
    if out.landed:
        result = (f"gate {f['gate_verdict']} (default {f['default']}, bad blocked {f['blocked_bad']}); serving "
                  f"{f['serving_verdict']}, multi-LoRA p50 {f['metric']} overhead {f['multi_overhead_p50']}")
    return n31.format_outcome(out, TOP, result=result, ts="TS-05")
