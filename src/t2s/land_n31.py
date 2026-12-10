"""`t2s land ZIP --node N3.1`: bring the owner's Kaggle n31 zip into results/n31, the zip treated as untrusted.

The zip rules are N2.1's (t2s.land, D-10): no absolute or `..` paths, no symlinks or special files, no encrypted
entries, no oversize content, no weights, one top-level folder `n31/` and only the files the N3.1 notebook writes.
It is extracted by hand into a fresh temp folder and only read as JSON, JSONL, text and a read-only SQLite file.

Then the contract, from the repo at the tag the notebook cloned (never the working tree): the prereg there holds the
owner's N3.1 amendment with every slot filled; the session is this tag's Kaggle run on two T4s with
CUDA_VISIBLE_DEVICES=0,1 and PCI bus order; dist_check.json passed; each run's summary is its config's run (config
hash, data hash, model revision, world size, the Trainer's wrapper, every rank a T4 with its peak memory, GPU samples
from every device); the registry holds both runs at the tag's commit; scaling.json is exactly what the landed files
give. A failed step lands labelled partial and may hold nothing a later step writes (nor the run files of the failed
training step, which are written only when it finishes). The tool drafts the compute-log row, prints the next
commands, makes no commit and sends nothing upstream.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import posixpath
import re
import shutil
import sys
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from t2s import baseline, guards, scaling, train
from t2s import land as n21
from t2s.land import DEFAULT_LIMITS, FINISHED, HEX64, Limits, Outcome, Refused, Report, _git, _guard, _sha256

TAG = "t2s-n31-v1"
NODE = "N3.1"
TOP = "n31"
ONE, TWO = "run-1gpu", "run-2gpu"
CONFIG_ONE = "configs/train/lora_1gpu.yaml"
CONFIG_TWO = {"ddp": "configs/train/lora_2gpu_ddp.yaml", "fsdp": "configs/train/lora_2gpu_fsdp.yaml"}
FAILABLE_STEPS = ("setup", "dist-check", "prep", "train-2gpu", "train-1gpu", "scaling", "package")
TOP_FILES = ("session.json", "pip-freeze.txt", "dist_check.json", "scaling.json", "registry.sqlite")
RUN_FILES = ("train_summary.json", "train_metrics.jsonl", "gpu_samples.jsonl", "step_tokens.jsonl")
REQUIRED_FILES = (*TOP_FILES, *(f"runs/{lab}/{f}" for lab in (TWO, ONE) for f in RUN_FILES))
SESSION_KEYS = ("provider", "tag", "commit", "prereg_sha256", "failed_step", "error", "gpus", "driver_cuda",
                "gpu_topology", "cuda_visible_devices", "cuda_device_order", "kernel_python", "kernel_packages",
                "steps_min", "session_hours", "finished_at")
KERNEL_PACKAGES = ("torch", "transformers", "peft", "accelerate", "torchao_removed")
# The step that writes each file. session.json and pip-freeze.txt are written whatever happened. dist-check and
# scaling-report write their report pass or fail; `t2s train` opens the registry when it starts and writes the run
# files only when it finishes.
WRITTEN_BY_TOP = {"dist_check.json": "dist-check", "registry.sqlite": "train-2gpu", "scaling.json": "scaling"}
RUN_STEP = {TWO: "train-2gpu", ONE: "train-1gpu"}


@dataclass(frozen=True)
class Expect:
    """What the run must be, from the repo at the tag (never from the zip)."""

    tag: str
    tag_commit: str
    prereg_sha256: str
    prereg_now_sha256: str | None
    prereg_commit: str | None
    cfg_one: dict
    cfg_two: dict
    data_hash: str
    threshold: float | None
    target_loss: float | None
    provider: str = "kaggle"
    gpu_name: str = "T4"


# ---------- the zip's layout ----------


def is_allowed(parts: tuple[str, ...], is_dir: bool = False) -> bool:
    n = len(parts)
    if is_dir:
        return n == 0 or (parts[0] == "runs" and (n == 1 or (n == 2 and parts[1] in RUN_STEP)))
    if n == 1:
        return parts[0] in TOP_FILES
    return n == 3 and parts[0] == "runs" and parts[1] in RUN_STEP and parts[2] in RUN_FILES


def written_by(rel: str) -> str | None:
    parts = tuple(rel.split("/"))
    if len(parts) == 1:
        return WRITTEN_BY_TOP.get(parts[0])
    if len(parts) == 3 and parts[0] == "runs":
        return RUN_STEP.get(parts[1])
    return None


def later_files_problems(root: Path, failed_at, steps: tuple[str, ...] = FAILABLE_STEPS, by_step=None) -> list[str]:
    """Files a step after the failed one writes (and the failed training step's own run files). N4.1 passes its
    steps and its `written_by`."""
    by_step = written_by if by_step is None else by_step
    if failed_at not in steps:
        return []  # reported by the session check
    stop = steps.index(failed_at)
    out = []
    for f in sorted(p for p in Path(root).rglob("*") if p.is_file()):
        rel = f.relative_to(root).as_posix()
        by = by_step(rel)
        if by is None:
            continue
        at = steps.index(by)
        if at > stop:
            out.append(f"{rel}: written by {by}, a step after the failed step {failed_at}: this zip mixes sessions "
                       "or steps")
        elif at == stop and rel.startswith("runs/"):
            out.append(f"{rel}: a run's files are written only when its training finishes, but the session failed "
                       f"at {failed_at}: this zip mixes sessions or steps")
    return out


# ---------- what the run must be ----------


def _at_tag(repo: Path, tag: str, rel: str) -> bytes:
    try:
        return _git(repo, "show", f"{tag}:{rel}")
    except Exception as exc:
        raise Refused(f"no {rel} at tag {tag} ({type(exc).__name__})") from exc


def _config_at(repo: Path, tag: str, rel: str, load=None) -> dict:
    """A train config as the tag has it, with every `base:` and `task:` file it points to (also from the tag), read
    by `load` (t2s.train.load_config; N4.1's probe config: t2s.fullfit.load_config)."""
    with tempfile.TemporaryDirectory(prefix="t2s-land31-config-") as d:
        todo, seen = [rel], set()
        while todo:
            cur = todo.pop()
            if cur in seen:
                continue
            seen.add(cur)
            text = _at_tag(repo, tag, cur)
            (Path(d) / cur).parent.mkdir(parents=True, exist_ok=True)
            (Path(d) / cur).write_bytes(text)
            doc = yaml.safe_load(text) or {}
            for key in ("base", "task"):
                ref = doc.get(key)
                if ref:
                    nxt = posixpath.normpath(posixpath.join(posixpath.dirname(cur), ref))
                    if nxt.startswith(("../", "/")) or nxt == "..":
                        raise Refused(f"{cur}: {key} {ref!r} points outside the repo")
                    todo.append(nxt)
        return (load or train.load_config)(Path(d) / rel)


def _strategy(slots: dict[str, str]) -> str:
    named = [s for s in ("ddp", "fsdp") if re.search(rf"\b{s}\d*\b", slots.get("Strategy", ""), re.IGNORECASE)]
    if len(named) != 1:
        raise Refused(f"the prereg's Strategy slot ({slots.get('Strategy')!r}) must name exactly one of DDP and "
                      "FSDP: this tool lands one 2-GPU run (runs/run-2gpu)")
    return named[0]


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
    slots = guards.amendment_slots(text)
    if slots is None:
        raise Refused(f"docs/prereg.md at {tag} has no '## {guards.N31_AMENDMENT}' section: no measured N3.1 run "
                      "can have run from this tag")
    cfg_one = _config_at(repo, tag, CONFIG_ONE)
    cfg_two = _config_at(repo, tag, CONFIG_TWO[_strategy(slots)])
    with tempfile.TemporaryDirectory(prefix="t2s-land31-prereg-") as d:
        (Path(d) / "docs").mkdir()
        (Path(d) / "docs" / "prereg.md").write_bytes(prereg)
        problems = guards.n31_prereg_problems([cfg_one, cfg_two], Path(d))
    if problems:
        raise Refused([f"prereg at {tag}: {p}" for p in problems])
    manifest = json.loads(_at_tag(repo, tag, guards.MANIFEST.as_posix()))
    now = repo / "docs" / "prereg.md"
    return Expect(tag=tag, tag_commit=commit, prereg_sha256=_sha256(prereg),
                  prereg_now_sha256=_sha256(now.read_bytes()) if now.is_file() else None, prereg_commit=prereg_commit,
                  cfg_one=cfg_one, cfg_two=cfg_two, data_hash=manifest["data_hash"],
                  threshold=scaling.threshold_from_prereg(text), target_loss=scaling.target_from_prereg(text))


# ---------- validation ----------


def _session_problems(s, expect: Expect, mode: str) -> list[str]:
    if not isinstance(s, dict):
        return ["session.json is not a JSON object"]
    p, more = session_basics(s, expect, mode, SESSION_KEYS, FAILABLE_STEPS, KERNEL_PACKAGES,
                             ("gpu_topology", "kernel_python"))
    if not more:
        return p
    if "cuda_visible_devices" in s and s["cuda_visible_devices"] != "0,1":
        p.append(f"session cuda_visible_devices is {s['cuda_visible_devices']!r}, the notebook sets '0,1'")
    if "cuda_device_order" in s and s["cuda_device_order"] != "PCI_BUS_ID":
        p.append(f"session cuda_device_order is {s['cuda_device_order']!r}, the notebook sets 'PCI_BUS_ID' (so "
                 "nvidia-smi's index is the CUDA device)")
    gpus = s.get("gpus")
    if "gpus" in s:
        if not isinstance(gpus, list) or not all(isinstance(g, str) for g in gpus):
            p.append("session gpus is not a list of nvidia-smi lines")
        elif len(gpus) != 2:
            p.append(f"session gpus lists {len(gpus)} GPU(s): this run needs two GPUs")
        elif not all(expect.gpu_name in g for g in gpus):
            p.append(f"session gpus: not two {expect.gpu_name}s ({gpus})")
        elif not all(n21.DRIVER.fullmatch(g.split(",")[1].strip()) for g in gpus if g.count(",") >= 2):
            p.append("session gpus lines carry no driver version")
    return p


def session_basics(s: dict, expect, mode: str, keys: tuple[str, ...], steps: tuple[str, ...],
                   packages: tuple[str, ...], texts: tuple[str, ...]) -> tuple[list[str], bool]:
    """The session checks N3.1 and N4.1 share (keys, provenance, the failure record, times, the kernel's packages),
    and whether the GPU checks apply (not when setup failed: it can fail before the GPUs are known)."""
    p = [f"session.json has no {k}" for k in keys if k not in s]
    for key, want in (("provider", expect.provider), ("tag", expect.tag), ("commit", expect.tag_commit),
                      ("prereg_sha256", expect.prereg_sha256)):
        if key in s and s[key] != want:
            p.append(f"session {key} is {s[key]!r}, expected {want!r}")
    failed = s.get("failed_step")
    if mode == "full" and (failed is not None or s.get("error") is not None):
        p.append("session error is set although failed_step is None")
    if mode != "full":
        if failed not in steps:
            p.append(f"session failed_step {failed!r} is not one of {', '.join(steps)}")
        if not isinstance(s.get("error"), str) or not s["error"].strip():
            p.append("session error is empty for a failed run")
    hours = s.get("session_hours")
    if "session_hours" in s and not (n21._num(hours) and 0 <= hours <= 48):
        p.append(f"session_hours {hours!r} is not a duration in hours")
    if "finished_at" in s and not (isinstance(s["finished_at"], str) and FINISHED.fullmatch(s["finished_at"])):
        p.append(f"session finished_at {s.get('finished_at')!r} is not a UTC timestamp")
    if "steps_min" in s and (not isinstance(s["steps_min"], dict) or not all(n21._num(v) for v in s["steps_min"].values())):
        p.append("session steps_min is not minutes per step")
    if mode != "full" and failed == "setup":
        return p, False  # setup can fail before the GPUs and the kernel's packages are known
    if "driver_cuda" in s and not n21._num(s["driver_cuda"], positive=True):
        p.append("session driver_cuda is not a number")
    pk = s.get("kernel_packages")
    if "kernel_packages" in s and (not isinstance(pk, dict)
                                   or not all(isinstance(pk.get(k), str) and pk[k] for k in packages)):
        p.append(f"session kernel_packages lacks one of {', '.join(packages)}")
    for key in texts:
        if key in s and (not isinstance(s[key], str) or not s[key].strip()):
            p.append(f"session {key} is empty")
    return p, True


def _run_problems(label: str, ts, cfg: dict, expect: Expect) -> list[str]:
    if not isinstance(ts, dict):
        return [f"runs/{label}/train_summary.json is not a JSON object"]
    w = f"train_summary {label}"
    world = int(cfg["gpus"])
    wrapper = cfg["dist_backend"] if world > 1 else "none"
    p = []
    for key, want in (("label", label), ("model", cfg["model"]["name"]),
                      ("model_revision", cfg["model"].get("revision")), ("data_hash", expect.data_hash),
                      ("config_hash", train.config_hash(cfg)), ("steps", int(cfg["train"]["max_steps"])),
                      ("world_size", world), ("wrapper", wrapper), ("simulated", False), ("fp16", True),
                      ("attn_implementation", "sdpa")):
        if ts.get(key) != want:
            p.append(f"{w} {key} is {ts.get(key)!r}, expected {want!r}")
    if not (isinstance(ts.get("adapter_sha256"), str) and HEX64.fullmatch(ts["adapter_sha256"])):
        p.append(f"{w} adapter_sha256 is not a sha256")
    if not (isinstance(ts.get("gpu_samples"), int) and ts["gpu_samples"] > 0):
        p.append(f"{w} gpu_samples is {ts.get('gpu_samples')!r}, expected a count above 0")
    ranks = ts.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != world:
        p.append(f"{w} ranks: {len(ranks) if isinstance(ranks, list) else ranks!r}, expected {world}")
        return p
    for i, r in enumerate(ranks):
        if not isinstance(r, dict) or r.get("rank") != i:
            p.append(f"{w} rank {i}: not a rank record")
            continue
        if not isinstance(r.get("gpu_name"), str) or expect.gpu_name not in r["gpu_name"]:
            p.append(f"{w} rank {i} gpu_name is {r.get('gpu_name')!r}, expected a {expect.gpu_name}")
        for key in ("peak_mem_alloc_mb", "peak_mem_reserved_mb"):
            if not n21._num(r.get(key), positive=True):
                p.append(f"{w} rank {i} {key} is {r.get(key)!r}, expected a positive number")
        if r.get("omp_num_threads") != "1":  # the notebook sets it for both runs (pre-run review minor 2)
            p.append(f"{w} rank {i} omp_num_threads is {r.get('omp_num_threads')!r}, expected '1'")
    return p


def _samples_problems(label: str, rows, world: int) -> list[str]:
    rel = f"runs/{label}/gpu_samples.jsonl"
    if not isinstance(rows, list) or not rows:
        return [f"{rel} has no GPU samples"]
    from t2s import gpu

    if any(not isinstance(r, dict) or tuple(r) != gpu.COLUMNS for r in rows):
        return [f"{rel} rows are not in ibench's GPU_SAMPLES columns"]
    have = sorted({r["gpu_idx"] for r in rows})
    if have != list(range(world)):
        return [f"{rel}: samples for gpu_idx {have}, expected {list(range(world))} (one sampler per rank)"]
    p = []
    for g in have:
        p += n21._cadence_problems([r for r in rows if r["gpu_idx"] == g], f"{rel} gpu_idx {g}")
    return p


def _dist_check_problems(d, expect: Expect) -> list[str]:
    if not isinstance(d, dict):
        return ["dist_check.json is not a JSON object"]
    p = []
    for key, want in (("ok", True), ("problems", []), ("world_size", 2), ("backend", "nccl"), ("simulated", False)):
        if d.get(key) != want:
            p.append(f"dist_check.json {key} is {d.get(key)!r}, expected {want!r}")
    t = d.get("train") if isinstance(d.get("train"), dict) else {}
    if t.get("wrapper") != expect.cfg_two["dist_backend"] or t.get("lora_in_sync") is not True:
        p.append(f"dist_check.json train: wrapper {t.get('wrapper')!r} and lora_in_sync {t.get('lora_in_sync')!r}, "
                 f"expected {expect.cfg_two['dist_backend']!r} and true")
    a = d.get("allreduce") if isinstance(d.get("allreduce"), dict) else {}
    if a.get("sum_ok") is not True or not n21._num(a.get("median_s"), positive=True):
        p.append("dist_check.json allreduce: no exact sum with a timing")
    return p


def _registry_problems(root: Path, summaries: dict, expect, cfgs: dict | None = None) -> list[str]:
    """Each summary's run in the registry at the tag's commit, its config's run (N4.1 passes its labels' configs)."""
    p = []
    cfgs = {ONE: expect.cfg_one, TWO: expect.cfg_two} if cfgs is None else cfgs
    with baseline._ReadOnlyRegistry(root / "registry.sqlite") as reg:
        for label, ts in summaries.items():
            rid = ts.get("run_id") if isinstance(ts, dict) else None
            rows = reg._all("SELECT * FROM train_runs WHERE run_id = ?", rid)
            if len(rows) != 1:
                p.append(f"registry.sqlite has no run {rid!r} for {label}")
                continue
            r, cfg = rows[0], cfgs[label]
            if r["git_sha"] != expect.tag_commit:
                p.append(f"registry git_sha for {label} is {r['git_sha']!r}, not the tag's commit")
            if (r["gpus"], r["dist_backend"], r["config_hash"]) != (int(cfg["gpus"]), cfg["dist_backend"],
                                                                    train.config_hash(cfg)):
                p.append(f"registry row for {label} is not its config's run (gpus, dist_backend, config_hash)")
    return p


def validate(root: Path, expect: Expect) -> Report:
    root = Path(root)
    rep = Report()
    docs = n21._Docs(root, rep.problems)
    session = docs.get("session.json")
    if not (root / "session.json").is_file():
        rep.problems.append("missing session.json: this zip was not written by the N3.1 Kaggle notebook")
        session = None
    elif isinstance(session, dict) and session.get("failed_step") is not None:
        rep.mode = "partial"
    full = rep.mode == "full"
    failed_at = session.get("failed_step") if isinstance(session, dict) else None
    if session is not None:
        _guard(rep.problems, "session.json", lambda: _session_problems(session, expect, rep.mode))

    have = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if full:
        rep.problems += [f"missing {f}: a full run writes it" for f in REQUIRED_FILES if f not in have]
        if "pip-freeze.txt" in have and not (root / "pip-freeze.txt").read_text().strip():
            rep.problems.append("pip-freeze.txt is empty")
    else:
        rep.problems += later_files_problems(root, failed_at)
        absent = [f for f in REQUIRED_FILES if f not in have]
        if absent:
            rep.notes.append(f"the run stopped at {failed_at}; {len(absent)} files a full run has were not produced: "
                             f"{', '.join(absent)}")

    summaries = {lab: docs.get(f"runs/{lab}/train_summary.json") for lab in (TWO, ONE)
                 if f"runs/{lab}/train_summary.json" in have}
    cfgs = {ONE: expect.cfg_one, TWO: expect.cfg_two}
    for lab, ts in summaries.items():
        _guard(rep.problems, f"runs/{lab}/train_summary.json",
               lambda lab=lab, ts=ts: _run_problems(lab, ts, cfgs[lab], expect))
        if f"runs/{lab}/gpu_samples.jsonl" in have:
            _guard(rep.problems, f"runs/{lab}/gpu_samples.jsonl", lambda lab=lab: _samples_problems(
                lab, docs.get(f"runs/{lab}/gpu_samples.jsonl"), int(cfgs[lab]["gpus"])))
    if summaries and "registry.sqlite" in have:
        _guard(rep.problems, "registry.sqlite", lambda: _registry_problems(root, summaries, expect))

    passed_dist_check = full or (failed_at in FAILABLE_STEPS
                                 and FAILABLE_STEPS.index(failed_at) > FAILABLE_STEPS.index("dist-check"))
    if "dist_check.json" in have:
        if passed_dist_check:
            _guard(rep.problems, "dist_check.json", lambda: _dist_check_problems(docs.get("dist_check.json"), expect))
        elif failed_at == "dist-check" and isinstance(docs.get("dist_check.json"), dict):
            rep.notes += [f"the dist-check report records why the run stopped: {x}"
                          for x in docs.get("dist_check.json").get("problems") or []]
    elif not full and passed_dist_check:
        rep.problems.append(f"missing dist_check.json: the run passed its dist-check before it failed at {failed_at}")

    scaling_report = None
    if "scaling.json" in have and len(summaries) == 2:
        def _scaling() -> list[str]:
            nonlocal scaling_report
            scaling_report = docs.get("scaling.json")
            found = scaling.check(root, expect.cfg_one, expect.cfg_two, threshold=expect.threshold,
                                  target_loss=expect.target_loss)
            if isinstance(scaling_report, dict) and scaling_report.get("comparable") is not True:
                rep.warnings.append(f"scaling.json: the runs are not comparable ({scaling_report.get('problems')}): "
                                    "published as such, with no verdict; the contract test fails on this")
            return found
        _guard(rep.problems, "scaling.json", _scaling)

    if expect.prereg_now_sha256 != expect.prereg_sha256:
        rep.problems.append("prereg: docs/prereg.md is missing or differs from the one at the tag the run cloned "
                            f"(tag {expect.prereg_sha256[:12]}, now {(expect.prereg_now_sha256 or 'none')[:12]})")
    rep.facts = _facts(rep.mode, session, summaries, scaling_report, expect)
    return rep


def _facts(mode: str, session, summaries: dict, rep, expect: Expect) -> dict:
    s = session if isinstance(session, dict) else {}
    gpus = [g for g in s.get("gpus", []) if isinstance(g, str)] if isinstance(s.get("gpus"), list) else []
    first = [x.strip() for x in gpus[0].split(",")] if gpus else []
    rep = rep if isinstance(rep, dict) else {}
    runs = rep.get("runs") if isinstance(rep.get("runs"), dict) else {}
    return {"status": mode, "failed_step": s.get("failed_step"), "tag": expect.tag, "tag_commit": expect.tag_commit,
            "prereg_sha256": expect.prereg_sha256, "prereg_commit": expect.prereg_commit,
            "model": expect.cfg_one["model"]["name"], "model_revision": expect.cfg_one["model"].get("revision"),
            "strategy": expect.cfg_two["dist_backend"],
            "run_ids": {lab: ts.get("run_id") for lab, ts in summaries.items() if isinstance(ts, dict)},
            "adapter_sha256": {lab: ts.get("adapter_sha256") for lab, ts in summaries.items() if isinstance(ts, dict)},
            "efficiency": rep.get("efficiency"), "verdict": rep.get("verdict"),
            "device_hours": {lab: r.get("device_hours") for lab, r in runs.items() if isinstance(r, dict)},
            "gpus": gpus, "gpu_name": first[0] if first else None, "driver": first[1] if len(first) > 1 else None,
            "session_hours": s.get("session_hours"), "finished_at": s.get("finished_at")}


# ---------- the compute-log row, the next commands, landing ----------


def compute_log_row(facts: dict) -> str:
    gpu_cell = (f"2 x T4 ({facts['gpu_name']}, both used)" if len(facts["gpus"]) == 2
                else "no GPU recorded (setup failed)")
    ids = [i for i in facts["run_ids"].values() if i]
    dh = ", ".join(f"{lab} {h:.2f}" for lab, h in facts["device_hours"].items() if isinstance(h, int | float))
    if facts["status"] == "partial":
        what = f"{NODE} 2-GPU LoRA scaling, PARTIAL: failed at {facts['failed_step']} (tag {facts['tag']})"
    else:
        e = facts["efficiency"]
        what = (f"{NODE} 2-GPU LoRA scaling ({facts['strategy']}): run-2gpu and run-1gpu, efficiency "
                f"{e:.3f} ({facts['verdict']}) (tag {facts['tag']})" if isinstance(e, int | float) else
                f"{NODE} 2-GPU LoRA scaling ({facts['strategy']}): not comparable (tag {facts['tag']})")
    what += f"; device-hours: {dh or 'none'}"
    cells = [(facts["finished_at"] or "")[:10], "Kaggle", gpu_cell, f"{round(facts['session_hours'] or 0, 2)}", "0",
             what, ", ".join(ids) if ids else "none (no run finished)"]
    return "| " + " | ".join(cells) + " |"


def next_commands(repo: Path, facts: dict) -> list[str]:
    if facts["status"] == "partial":
        msg = f"{NODE}: Kaggle run failed at {facts['failed_step']}, partial results published"
    else:
        msg = f"{NODE}: Kaggle 2-GPU scaling results (run-2gpu, run-1gpu)"
    return [f"{n21.tests_command(repo)} tests/test_n31_scaling_run.py", f"python3 harness/node_converge.py {NODE}",
            "git add results/n31 docs/compute-log.md", f'git commit -m "{msg}"']


def _existing_run(results: Path, top: str = TOP) -> str | None:
    if results.is_symlink():
        return f"results/{top} already exists as a symlink: refusing to write through it"
    if results.exists() and (not results.is_dir() or any(results.iterdir())):
        return (f"results/{top} already holds a run: it is never overwritten. Move it aside first if it is to be "
                "replaced")
    return None


# The LANDING.json fields from the facts (N4.1 has its own list).
LANDING_KEYS = ("status", "failed_step", "tag", "tag_commit", "prereg_sha256", "prereg_commit", "model",
                "model_revision", "strategy", "run_ids", "adapter_sha256", "efficiency", "verdict", "device_hours",
                "gpus", "driver")


def land(zip_path: Path, repo: Path, *, expect: Expect | None = None, tag: str = TAG,
         limits: Limits = DEFAULT_LIMITS, now: dt.datetime | None = None) -> Outcome:
    return land_node(sys.modules[__name__], zip_path, repo, expect=expect, tag=tag, limits=limits, now=now)


def land_node(mod, zip_path: Path, repo: Path, *, expect, tag: str, limits: Limits = DEFAULT_LIMITS,
              now: dt.datetime | None = None) -> Outcome:
    """The landing flow N3.1 and N4.1 share. `mod` is the node's module: its TOP, NODE, LANDING_KEYS, is_allowed,
    expectations, validate, compute_log_row and next_commands."""
    zip_path, repo = Path(zip_path), Path(repo)
    top = mod.TOP
    results = repo / "results" / top
    if blocked := _existing_run(results, top):
        return Outcome(problems=[blocked])
    try:
        expect = expect or mod.expectations(repo, tag)
        n21.tests_command(repo)
    except Refused as exc:
        return Outcome(problems=exc.problems)
    if not zip_path.is_file():
        return Outcome(problems=[f"{zip_path.name!r} is not a file"])
    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as exc:
        return Outcome(problems=[f"{zip_path.name!r} is not a readable zip file ({type(exc).__name__})"])
    with zf:
        problems = n21.inspect_zip(zf, zip_path.stat().st_size, limits, top=top, allowed=mod.is_allowed)
        if problems:
            return Outcome(problems=problems)
        tmp = Path(tempfile.mkdtemp(prefix=f"t2s-land-{top}-"))
        try:
            try:
                root = n21.extract(zf, tmp, top=top)
            except Exception as exc:  # noqa: BLE001 - a corrupt or hostile zip can fail in zlib or zipfile
                return Outcome(problems=[f"extracting the zip failed ({type(exc).__name__}: {exc})"])
            rep = mod.validate(root, expect)
            out = Outcome(status=rep.mode, problems=rep.problems, warnings=rep.warnings, notes=rep.notes,
                          facts=rep.facts)
            if out.problems:
                return out
            out.log_row = mod.compute_log_row(out.facts)
            out.next_commands = mod.next_commands(repo, out.facts)
            _copy_in(root, results, out, zip_path, now, top, mod.NODE, mod.LANDING_KEYS)
            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def _copy_in(root: Path, results: Path, out: Outcome, zip_path: Path, now: dt.datetime | None, top: str = TOP,
             node: str = NODE, keys: tuple[str, ...] = LANDING_KEYS) -> None:
    stage = results.parent / f".{top}-landing-{uuid.uuid4().hex[:8]}"
    try:
        results.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root, stage, symlinks=True)
        f = out.facts
        info = {**{k: f[k] for k in keys},
                "zip_name": zip_path.name, "zip_sha256": _sha256(zip_path.read_bytes()),
                "landed_at": (now or dt.datetime.now(dt.UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "tool": f"t2s land --node {node}"}
        (stage / "LANDING.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
        os.rename(stage, results)
        out.landed = True
    except OSError as exc:
        out.problems.append(f"copying into results/{top} failed ({type(exc).__name__}: {exc}); nothing was landed")
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def format_outcome(out: Outcome, top: str = TOP, result: str | None = None, ts: str = "TS-03") -> str:
    """The landing's report. N4.1 passes its folder, its result line and its catalog row."""
    lines: list[str] = []
    f = out.facts
    if result is None and out.landed:
        result = f"efficiency {f['efficiency']}, verdict {f['verdict']}"
    if not out.landed:
        n = len(out.problems)
        lines.append(f"REFUSED: {n} problem{'s' if n != 1 else ''}, nothing landed")
        lines += [f"  - {p}" for p in out.problems]
    elif out.status == "partial":
        lines.append(f"PARTIAL: the run failed at {f['failed_step']}; landed in results/{top} labelled partial "
                     "(results are published pass or fail)")
    else:
        lines.append(f"PASS: landed in results/{top} (full run, tag {f['tag']}, commit {f['tag_commit'][:12]}); "
                     f"{result}")
    lines += [f"WARNING: {w}" for w in out.warnings]
    lines += [f"note: {n}" for n in out.notes]
    if out.landed:
        lines.append(f"provenance: prereg sha256 {f['prereg_sha256'][:12]}, model {f['model']}@"
                     f"{(f['model_revision'] or 'none')[:12]}, GPUs {f['gpus']}, runs {f['run_ids']}")
        lines.append(f"adapter sha256 (weights stay out of git): {f['adapter_sha256']}")
        lines += ["", "1. Append this row to docs/compute-log.md (the contract test needs the run ids in it):",
                  f"   {out.log_row}", "", "2. Then run, in order:"]
        lines += [f"   {c}" for c in out.next_commands]
        lines += ["", (f"This tool made no commit, left the catalog alone and sent nothing upstream; {ts} stays "
                       "`building` until the verifier pass.")]
    return "\n".join(lines)
