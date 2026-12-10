"""`t2s land ZIP --node N4.1`: bring the owner's Kaggle n41 zip into results/n41, the zip treated as untrusted.

The zip rules are N2.1's (t2s.land, D-10), with one top-level folder `n41/` and only the files the N4.1 notebook
writes. The flow is N3.1's (t2s.land_n31.land_node): checked, extracted by hand into a fresh temp folder, read only as
JSON, JSONL, text and a read-only SQLite file, copied in whole or not at all, never over an earlier run.

Then the contract, from the repo at the tag the notebook cloned (never the working tree): the prereg there holds the
owner's N4.1 amendment with every slot filled and agreeing with the configs; the session is this tag's Kaggle run on
one T4 (CUDA_VISIBLE_DEVICES=0, PCI bus order) with bitsandbytes recorded; quant_check.json passed (a 4-bit base on
the GPU before any training); the vLLM smoke passed; each run's summary is its config's run (N3.1's checks, plus the
method, the 4-bit settings, and a 4-bit base for QLoRA and none for LoRA); the registry holds both runs at the tag's
commit; each eval pass covers the tag's held-out set; methods.json is exactly what the landed files give; and
full_fit.json is the probe config's memory-fit probe on a T4 (fits, or does not fit with the stage, D-19). A failed
step lands labelled partial and may hold nothing a later step writes. No commit, nothing sent upstream.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from t2s import fullfit, generate, guards, methods, train
from t2s import land as n21
from t2s import land_n31 as n31
from t2s.land import DEFAULT_LIMITS, Limits, Outcome, Refused, Report, _git, _guard, _sha256

TAG = "t2s-n41-v1"
NODE = "N4.1"
TOP = "n41"
LORA, QLORA, BASE = methods.LORA, methods.QLORA, methods.BASE
CONFIG_LORA = "configs/train/lora_1gpu.yaml"
CONFIG_QLORA = "configs/train/qlora_1gpu.yaml"
CONFIG_FULLFIT = "configs/train/fullfit_0p5b.yaml"
# QLoRA trains first (pre-run review minor 3): a QLoRA-only Trainer failure shows before LoRA's 62 minutes are spent.
FAILABLE_STEPS = ("setup", "vllm-smoke", "prep", "train-qlora", "train-lora", "generate", "report", "full-fit",
                  "package")
# The probe needs only setup and prep: it still runs after a failure at one of these (review minor 4), and its own
# error then goes to session full_fit_error (the session's failed_step stays the first failure).
FULL_FIT_AFTER = ("train-qlora", "train-lora", "generate", "report")
TOP_FILES = ("session.json", "pip-freeze.txt", "pip-freeze-vllm.txt", "smoke.json", "quant_check.json", "gold.json",
             "methods.json", "full_fit.json", "registry.sqlite")
RUN_FILES = n31.RUN_FILES
EVAL_FILES = ("generations.jsonl", "meta.json", "predictions.jsonl", "scores.json")
EVAL_SAMPLES = "eval/gpu_samples.jsonl"
REQUIRED_FILES = (*TOP_FILES, *(f"runs/{lab}/{f}" for lab in methods.RUN_LABELS for f in RUN_FILES),
                  *(f"eval/{lab}/{f}" for lab in methods.EVAL_LABELS for f in EVAL_FILES), EVAL_SAMPLES)
SESSION_KEYS = ("provider", "tag", "commit", "prereg_sha256", "failed_step", "error", "gpus", "driver_cuda",
                "cuda_visible_devices", "cuda_device_order", "kernel_python", "kernel_packages", "vllm", "cpu_count",
                "steps_min", "full_fit_error", "session_hours", "finished_at")
KERNEL_PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "torchao_removed")
# The step that writes each file. session.json and the pip freezes are written whatever happened. quant-check runs
# in setup and vllm-smoke publishes its report, pass or fail; `t2s train` opens the registry when it starts and writes
# the run files only when it finishes; generate writes each pass as it finishes; method-report (the report step)
# scores the passes and writes gold.json and methods.json; the full-fit probe writes its report, pass or fail.
WRITTEN_BY_TOP = {"quant_check.json": "setup", "smoke.json": "vllm-smoke", "registry.sqlite": "train-qlora",
                  "gold.json": "report", "methods.json": "report", "full_fit.json": "full-fit"}
RUN_STEP = {LORA: "train-lora", QLORA: "train-qlora"}
EVAL_STEP = {"generations.jsonl": "generate", "meta.json": "generate", "predictions.jsonl": "report",
             "scores.json": "report"}
LANDING_KEYS = ("status", "failed_step", "tag", "tag_commit", "prereg_sha256", "prereg_commit", "model",
                "model_revision", "run_ids", "adapter_sha256", "verdict", "memory_ratio", "speed_ratio",
                "exec_acc_diff", "device_hours", "full_fit", "gpus", "driver")


@dataclass(frozen=True)
class Expect:
    """What the run must be, from the repo at the tag (never from the zip)."""

    tag: str
    tag_commit: str
    prereg_sha256: str
    prereg_now_sha256: str | None
    prereg_commit: str | None
    cfg_lora: dict
    cfg_qlora: dict
    cfg_fullfit: dict
    data_hash: str
    criteria: dict
    target_loss: float | None
    n_eval: int
    provider: str = "kaggle"
    gpu_name: str = "T4"


# ---------- the zip's layout ----------


def is_allowed(parts: tuple[str, ...], is_dir: bool = False) -> bool:
    n = len(parts)
    if is_dir:
        return n == 0 or (n == 1 and parts[0] in ("runs", "eval")) or (
            n == 2 and ((parts[0] == "runs" and parts[1] in RUN_STEP) or (parts[0] == "eval"
                                                                           and parts[1] in methods.EVAL_LABELS)))
    if n == 1:
        return parts[0] in TOP_FILES
    if n == 2:
        return "/".join(parts) == EVAL_SAMPLES
    return n == 3 and ((parts[0] == "runs" and parts[1] in RUN_STEP and parts[2] in RUN_FILES)
                       or (parts[0] == "eval" and parts[1] in methods.EVAL_LABELS and parts[2] in EVAL_FILES))


def written_by(rel: str) -> str | None:
    parts = tuple(rel.split("/"))
    if len(parts) == 1:
        return WRITTEN_BY_TOP.get(parts[0])
    if rel == EVAL_SAMPLES:
        return "generate"
    if len(parts) == 3 and parts[0] == "runs":
        return RUN_STEP.get(parts[1])
    if len(parts) == 3 and parts[0] == "eval":
        return EVAL_STEP.get(parts[2])
    return None


# ---------- what the run must be ----------


def expectations(repo: Path, tag: str = TAG) -> Expect:
    repo = Path(repo)
    try:
        commit = _git(repo, "rev-list", "-n", "1", tag).decode().strip()
        prereg = _git(repo, "show", f"{tag}:docs/prereg.md")
        prereg_commit = _git(repo, "rev-list", "-n", "1", tag, "--", "docs/prereg.md").decode().strip() or None
    except Exception as exc:
        raise Refused(f"cannot resolve tag {tag} and its docs/prereg.md with git ({type(exc).__name__}): run this "
                      "from the train-to-serve checkout that has the tag") from exc
    text = prereg.decode()
    slots = guards.amendment_slots(text, guards.N41_AMENDMENT)
    if slots is None:
        raise Refused(f"docs/prereg.md at {tag} has no '## {guards.N41_AMENDMENT}' section: no measured N4.1 run "
                      "can have run from this tag")
    cfg_lora = n31._config_at(repo, tag, CONFIG_LORA)
    cfg_qlora = n31._config_at(repo, tag, CONFIG_QLORA)
    cfg_fullfit = n31._config_at(repo, tag, CONFIG_FULLFIT, load=fullfit.load_config)
    with tempfile.TemporaryDirectory(prefix="t2s-land41-prereg-") as d:
        (Path(d) / "docs").mkdir()
        (Path(d) / "docs" / "prereg.md").write_bytes(prereg)
        problems = guards.n41_prereg_problems([cfg_lora, cfg_qlora], Path(d))
    if problems:
        raise Refused([f"prereg at {tag}: {p}" for p in problems])
    manifest = json.loads(n31._at_tag(repo, tag, guards.MANIFEST.as_posix()))
    now = repo / "docs" / "prereg.md"
    return Expect(tag=tag, tag_commit=commit, prereg_sha256=_sha256(prereg),
                  prereg_now_sha256=_sha256(now.read_bytes()) if now.is_file() else None, prereg_commit=prereg_commit,
                  cfg_lora=cfg_lora, cfg_qlora=cfg_qlora, cfg_fullfit=cfg_fullfit, data_hash=manifest["data_hash"],
                  criteria=methods.parse_criteria(slots), target_loss=methods.parse_target(slots["Target loss"]),
                  n_eval=int(manifest["counts"]["eval"]))


# ---------- validation ----------


def _session_problems(s, expect: Expect, mode: str) -> list[str]:
    if not isinstance(s, dict):
        return ["session.json is not a JSON object"]
    p, more = n31.session_basics(s, expect, mode, SESSION_KEYS, FAILABLE_STEPS, KERNEL_PACKAGES,
                                 ("kernel_python", "vllm"))
    if "cpu_count" in s and not (isinstance(s["cpu_count"], int) and not isinstance(s["cpu_count"], bool)
                                 and s["cpu_count"] > 0):
        p.append(f"session cpu_count is {s['cpu_count']!r}, expected os.cpu_count()'s integer")
    ffe = s.get("full_fit_error")
    if ffe is not None and (not isinstance(ffe, str) or s.get("failed_step") not in FULL_FIT_AFTER):
        p.append(f"session full_fit_error is {ffe!r}, but only a probe run after a failure at one of "
                 f"{list(FULL_FIT_AFTER)} records an error there")
    if not more:
        return p
    if s.get("cuda_visible_devices", "0") != "0":
        p.append(f"session cuda_visible_devices is {s['cuda_visible_devices']!r}, the notebook sets '0' (one T4 "
                 "for every step)")
    if s.get("cuda_device_order", "PCI_BUS_ID") != "PCI_BUS_ID":
        p.append(f"session cuda_device_order is {s['cuda_device_order']!r}, the notebook sets 'PCI_BUS_ID'")
    if "gpus" in s:
        gpus = s["gpus"]
        if not isinstance(gpus, list) or not gpus or not all(isinstance(g, str) for g in gpus):
            p.append(f"session gpus is {gpus!r}, not a non-empty list of nvidia-smi lines")
        elif any(expect.gpu_name not in g for g in gpus):
            p.append(f"session gpus: not all {expect.gpu_name}s ({gpus})")
        elif any(g.count(",") < 2 or not n21.DRIVER.fullmatch(g.split(",")[1].strip()) for g in gpus):
            p.append("session gpus lines carry no driver version")
    return p


def _method_run_problems(label: str, ts, cfg: dict) -> list[str]:
    """N4.1's keys of a run summary: its method, its 4-bit settings, and what was loaded."""
    if not isinstance(ts, dict):
        return []  # reported by N3.1's checks
    w = f"train_summary {label}"
    q = cfg["method"] == "qlora"
    p = []
    for key, want in (("method", cfg["method"]), ("quant", train.quantization_kwargs(cfg)), ("quantized", q)):
        if ts.get(key) != want:
            p.append(f"{w} {key} is {ts.get(key)!r}, expected {want!r}")
    n = ts.get("linear4bit_modules")
    if not isinstance(n, int) or isinstance(n, bool) or (n <= 0 if q else n != 0):
        p.append(f"{w} linear4bit_modules is {n!r}, expected {'a count above 0' if q else 0}")
    return p


def _quant_check_problems(d, expect: Expect) -> list[str]:
    if not isinstance(d, dict):
        return ["quant_check.json is not a JSON object"]
    p = []
    for key, want in (("ok", True), ("problems", []), ("cuda", True), ("quantized", True),
                      ("quant", train.quantization_kwargs(expect.cfg_qlora))):
        if d.get(key) != want:
            p.append(f"quant_check.json {key} is {d.get(key)!r}, expected {want!r}")
    n = d.get("linear4bit_modules")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        p.append(f"quant_check.json linear4bit_modules is {n!r}, expected a count above 0")
    return p


def _num(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def _full_fit_problems(d, expect: Expect) -> list[str]:
    """full_fit.json against the probe config at the tag: a measured probe on a T4, not judged, and either fits (both
    peaks, the optimizer state for every weight) or does not fit (the stage and the error)."""
    if not isinstance(d, dict):
        return ["full_fit.json is not a JSON object"]
    w = "full_fit.json"
    p = [f"{w} has no {k}" for k in fullfit.REPORT_KEYS if k not in d]
    f = expect.cfg_fullfit
    for key, want in (("ok", True), ("problems", []), ("simulated", False), ("cuda", True), ("judged", False),
                      ("model", f["model"]["name"]), ("model_revision", f["model"].get("revision")),
                      ("dtype", f["model"]["dtype"]), ("batch", int(f["train"]["micro_batch"])),
                      ("optimizer", f["full"]["optimizer"]), ("fused", f["full"]["fused"]),
                      ("lr", float(f["train"]["lr"]))):
        if key in d and d[key] != want:
            p.append(f"{w} {key} is {d[key]!r}, expected {want!r}")
    if "gpu_name" in d and not (isinstance(d["gpu_name"], str) and expect.gpu_name in d["gpu_name"]):
        p.append(f"{w} gpu_name is {d['gpu_name']!r}, not a {expect.gpu_name}")
    if "trainable_params" in d and not (_num(d["trainable_params"]) and d["trainable_params"] > 0
                                        and d["trainable_params"] == d.get("params")):
        p.append(f"{w} trainable_params is {d['trainable_params']!r}, expected every one of the {d.get('params')!r} "
                 "parameters")
    if "fits" not in d:
        return p
    fits = d["fits"]
    if not isinstance(fits, bool):
        return [*p, f"{w} fits is {fits!r}, expected true or false"]
    fb_fits, st_fits = d.get("fwd_bwd_fits"), d.get("step_fits")
    if not isinstance(fb_fits, bool):
        p.append(f"{w} fwd_bwd_fits is {fb_fits!r}, expected true or false")
    if st_fits is not fits:
        p.append(f"{w} step_fits is {st_fits!r}, expected fits ({fits!r}): fits is the first optimizer step's answer")
    elif isinstance(fb_fits, bool):
        want_fb = True if fits else d.get("oom_stage") == "optimizer step"
        if fb_fits is not want_fb:
            how = "fits" if fits else f"ran out of memory at {d.get('oom_stage')!r}"
            p.append(f"{w} fwd_bwd_fits is {fb_fits!r}, but the probe {how}: forward and backward "
                     f"{'must' if want_fb else 'cannot'} have fit")
    if fits:
        if d.get("oom_stage") is not None:
            p.append(f"{w} oom_stage is {d.get('oom_stage')!r}, but the probe fits")
        fb, st = d.get("peak_mem_alloc_mb_fwd_bwd"), d.get("peak_mem_alloc_mb_step")
        if not (_num(fb) and fb > 0):
            p.append(f"{w} peak_mem_alloc_mb_fwd_bwd is {fb!r}, expected a peak above 0")
        if not (_num(st) and st > 0):
            p.append(f"{w} peak_mem_alloc_mb_step is {st!r}, expected a peak above 0")
        elif _num(fb) and fb > st:
            p.append(f"{w} peak_mem_alloc_mb_fwd_bwd {fb!r} is above the step's peak {st!r} (peaks only grow)")
        n = d.get("optimizer_states")
        if not (_num(n) and n > 0 and n == d.get("trainable_tensors")):
            p.append(f"{w} optimizer_states is {n!r}, expected one for each of the {d.get('trainable_tensors')!r} "
                     "trainable weights")
    else:
        if d.get("oom_stage") not in fullfit.STAGES:
            p.append(f"{w} oom_stage is {d.get('oom_stage')!r}, expected one of {list(fullfit.STAGES)}")
        if not (isinstance(d.get("error"), str) and d["error"].strip()):
            p.append(f"{w} error is {d.get('error')!r}, expected the out-of-memory message")
    return p


def _eval_rows_problems(root: Path, have: set[str], expect: Expect) -> list[str]:
    p = []
    for lab in methods.EVAL_LABELS:
        for name in ("predictions.jsonl", "generations.jsonl"):
            rel = f"eval/{lab}/{name}"
            if rel in have:
                n = sum(1 for x in (root / rel).read_text().splitlines() if x.strip())
                if n != expect.n_eval:
                    p.append(f"eval {lab}: {n} rows in {name}, the held-out set at the tag has {expect.n_eval}")
                break
    return p


def _full_fit_landing(rep: Report, docs, have: set[str], full: bool, failed_at, passed: bool, error,
                      expect: Expect) -> None:
    """full_fit.json: checked when the probe ran and passed (a full run, a failure at package, or a failure at one
    of FULL_FIT_AFTER with no probe error); its problems are notes when the probe itself failed."""
    rel = "full_fit.json"
    after = not full and failed_at in FULL_FIT_AFTER
    if after and error is not None:
        rep.notes.append(f"the run failed at {failed_at}, and full-fit also failed: {error}")
    if rel in have:
        if (passed or after) and error is None:
            _guard(rep.problems, rel, lambda: _full_fit_problems(docs.get(rel), expect))
        elif isinstance(docs.get(rel), dict):
            rep.notes += [f"the full-fit report records why the probe failed: {x}"
                          for x in docs.get(rel).get("problems") or []]
    elif after and error is None:
        rep.problems.append(f"missing {rel}: the probe runs after a failure at {failed_at}, and session "
                            "full_fit_error records no probe error")
    elif not full and passed:
        rep.problems.append(f"missing {rel}: the run passed full-fit before it failed at {failed_at}")


def validate(root: Path, expect: Expect) -> Report:
    root = Path(root)
    rep = Report()
    docs = n21._Docs(root, rep.problems)
    session = docs.get("session.json")
    if not (root / "session.json").is_file():
        rep.problems.append("missing session.json: this zip was not written by the N4.1 Kaggle notebook")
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
    if full:
        rep.problems += [f"missing {f}: a full run writes it" for f in REQUIRED_FILES if f not in have]
        for f in ("pip-freeze.txt", "pip-freeze-vllm.txt"):
            if f in have and not (root / f).read_text().strip():
                rep.problems.append(f"{f} is empty")
    else:
        rep.problems += n31.later_files_problems(
            root, failed_at, FAILABLE_STEPS,
            lambda rel: None if rel == "full_fit.json" and failed_at in FULL_FIT_AFTER else written_by(rel))
        absent = [f for f in REQUIRED_FILES if f not in have]
        if absent:
            rep.notes.append(f"the run stopped at {failed_at}; {len(absent)} files a full run has were not produced: "
                             f"{', '.join(absent)}")

    cfgs = {LORA: expect.cfg_lora, QLORA: expect.cfg_qlora}
    summaries = {lab: docs.get(f"runs/{lab}/train_summary.json") for lab in methods.RUN_LABELS
                 if f"runs/{lab}/train_summary.json" in have}
    for lab, ts in summaries.items():
        _guard(rep.problems, f"runs/{lab}/train_summary.json",
               lambda lab=lab, ts=ts: n31._run_problems(lab, ts, cfgs[lab], expect)
               + _method_run_problems(lab, ts, cfgs[lab]))
        if f"runs/{lab}/gpu_samples.jsonl" in have:
            _guard(rep.problems, f"runs/{lab}/gpu_samples.jsonl", lambda lab=lab: n31._samples_problems(
                lab, docs.get(f"runs/{lab}/gpu_samples.jsonl"), 1))
    if summaries and "registry.sqlite" in have:
        _guard(rep.problems, "registry.sqlite", lambda: n31._registry_problems(root, summaries, expect, cfgs))

    for rel, step, check in (("quant_check.json", "setup", _quant_check_problems),
                             ("smoke.json", "vllm-smoke",
                              lambda d, e: [f"smoke: {x}" for x in generate.smoke_report_problems(d)])):
        if rel in have:
            if passed(step):
                _guard(rep.problems, rel, lambda rel=rel, check=check: check(docs.get(rel), expect))
            elif failed_at == step and isinstance(docs.get(rel), dict):
                rep.notes += [f"the {step} report records why the run stopped: {x}"
                              for x in docs.get(rel).get("problems") or []]
        elif not full and passed(step):
            rep.problems.append(f"missing {rel}: the run passed {step} before it failed at {failed_at}")

    _full_fit_landing(rep, docs, have, full, failed_at, passed("full-fit"),
                      session.get("full_fit_error") if isinstance(session, dict) else None, expect)

    _guard(rep.problems, "eval", lambda: _eval_rows_problems(root, have, expect))

    method_report = None
    if "methods.json" in have and len(summaries) == 2:
        def _methods() -> list[str]:
            nonlocal method_report
            method_report = docs.get("methods.json")
            found = methods.check(root, expect.cfg_lora, expect.cfg_qlora, criteria=expect.criteria,
                                  target_loss=expect.target_loss)
            if isinstance(method_report, dict) and method_report.get("comparable") is not True:
                rep.warnings.append(f"methods.json: the runs are not comparable ({method_report.get('problems')}): "
                                    "published as such, with no verdict; the contract test fails on this")
            return found
        _guard(rep.problems, "methods.json", _methods)

    if expect.prereg_now_sha256 != expect.prereg_sha256:
        rep.problems.append("prereg: docs/prereg.md is missing or differs from the one at the tag the run cloned "
                            f"(tag {expect.prereg_sha256[:12]}, now {(expect.prereg_now_sha256 or 'none')[:12]})")
    rep.facts = _facts(rep.mode, session, summaries, method_report, expect,
                       docs.get("full_fit.json") if "full_fit.json" in have else None)
    return rep


def _facts(mode: str, session, summaries: dict, rep, expect: Expect, fit=None) -> dict:
    s = session if isinstance(session, dict) else {}
    gpus = [g for g in s.get("gpus", []) if isinstance(g, str)] if isinstance(s.get("gpus"), list) else []
    first = [x.strip() for x in gpus[0].split(",")] if gpus else []
    rep = rep if isinstance(rep, dict) else {}
    runs = rep.get("runs") if isinstance(rep.get("runs"), dict) else {}
    vs = rep.get("qlora_vs_lora") if isinstance(rep.get("qlora_vs_lora"), dict) else {}
    return {"status": mode, "failed_step": s.get("failed_step"), "tag": expect.tag, "tag_commit": expect.tag_commit,
            "prereg_sha256": expect.prereg_sha256, "prereg_commit": expect.prereg_commit,
            "model": expect.cfg_lora["model"]["name"], "model_revision": expect.cfg_lora["model"].get("revision"),
            "run_ids": {lab: ts.get("run_id") for lab, ts in summaries.items() if isinstance(ts, dict)},
            "adapter_sha256": {lab: ts.get("adapter_sha256") for lab, ts in summaries.items() if isinstance(ts, dict)},
            "verdict": rep.get("verdict"), "memory_ratio": vs.get("memory_ratio"),
            "speed_ratio": vs.get("speed_ratio"), "exec_acc_diff": vs.get("exec_acc_diff"),
            "device_hours": {lab: r.get("device_hours") for lab, r in runs.items() if isinstance(r, dict)},
            "full_fit": ({k: fit.get(k) for k in ("fits", "fwd_bwd_fits", "step_fits", "oom_stage",
                                                  "peak_mem_alloc_mb_step", "peak_mem_alloc_mb_fwd_bwd")}
                         if isinstance(fit, dict) else None),
            "full_fit_model": expect.cfg_fullfit["model"]["name"], "gpus": gpus, "gpu_name": first[0] if first else None, "driver": first[1] if len(first) > 1 else None,
            "session_hours": s.get("session_hours"), "finished_at": s.get("finished_at")}


# ---------- the compute-log row, the next commands, landing ----------


def _fmt(x, spec: str) -> str:
    return format(x, spec) if isinstance(x, int | float) else "n/a"


def full_fit_lines(fit: dict, model: str) -> str:
    """The probe's two answers (D-20): forward+backward, then the first optimizer step, each with its peak or where it
    ran out of memory."""
    stage = fit.get("oom_stage")

    def answer(ok, peak, reached: bool, peak_name: str = "peak") -> str:
        if ok is True:
            return f"yes ({peak_name} {_fmt(peak, '.0f')} MiB)"
        return f"no (out of memory at {stage})" if reached else "no (not reached)"

    fb = answer(fit.get("fwd_bwd_fits"), fit.get("peak_mem_alloc_mb_fwd_bwd"), True)
    # L-22: the counter is reset once, before the load, so the step's figure is the peak through the step.
    st = answer(fit.get("step_fits"), fit.get("peak_mem_alloc_mb_step"), fit.get("fwd_bwd_fits") is True,
                "peak through the step")
    return (f"full fine-tune probe ({model}, fused AdamW, not judged): forward+backward fits: {fb}; "
            f"first optimizer step fits: {st}")


def compute_log_row(facts: dict) -> str:
    gpu_cell = (f"1 x T4 ({facts['gpu_name']}; CUDA_VISIBLE_DEVICES=0, {len(facts['gpus'])} listed)"
                if facts["gpus"] else "no GPU recorded (setup failed)")
    ids = [i for i in facts["run_ids"].values() if i]
    dh = ", ".join(f"{lab} {h:.2f}" for lab, h in facts["device_hours"].items() if isinstance(h, int | float))
    if facts["status"] == "partial":
        what = f"{NODE} LoRA vs QLoRA, PARTIAL: failed at {facts['failed_step']} (tag {facts['tag']})"
    elif facts["verdict"] == "not comparable":
        what = f"{NODE} LoRA vs QLoRA: not comparable (tag {facts['tag']})"
    else:
        what = (f"{NODE} LoRA vs QLoRA on one T4: QLoRA/LoRA peak memory {_fmt(facts['memory_ratio'], '.3f')}, "
                f"steady speed {_fmt(facts['speed_ratio'], '.3f')}, execution accuracy QLoRA minus LoRA "
                f"{_fmt(facts['exec_acc_diff'], '+.2f')} points ({facts['verdict']}) (tag {facts['tag']})")
    what += f"; device-hours: {dh or 'none'}"
    if isinstance(facts.get("full_fit"), dict):
        what += f"; {full_fit_lines(facts['full_fit'], facts['full_fit_model'])}"
    cells = [(facts["finished_at"] or "")[:10], "Kaggle", gpu_cell, f"{round(facts['session_hours'] or 0, 2)}", "0",
             what, ", ".join(ids) if ids else "none (no run finished)"]
    return "| " + " | ".join(cells) + " |"


def next_commands(repo: Path, facts: dict) -> list[str]:
    if facts["status"] == "partial":
        msg = f"{NODE}: Kaggle run failed at {facts['failed_step']}, partial results published"
    else:
        msg = f"{NODE}: Kaggle LoRA vs QLoRA results (run-lora, run-qlora)"
    return [f"{n21.tests_command(repo)} tests/test_n41_methods_run.py", f"python3 harness/node_converge.py {NODE}",
            f"git add results/{TOP} docs/compute-log.md", f'git commit -m "{msg}"']


def land(zip_path: Path, repo: Path, *, expect: Expect | None = None, tag: str = TAG,
         limits: Limits = DEFAULT_LIMITS, now: dt.datetime | None = None) -> Outcome:
    return n31.land_node(sys.modules[__name__], zip_path, repo, expect=expect, tag=tag, limits=limits, now=now)


def format_outcome(out: Outcome) -> str:
    f = out.facts
    result = None
    if out.landed:
        result = (f"verdict {f['verdict']}; QLoRA/LoRA peak memory {f['memory_ratio']}, steady speed "
                  f"{f['speed_ratio']}, execution accuracy difference {f['exec_acc_diff']} points")
    return n31.format_outcome(out, TOP, result=result, ts="TS-04")
