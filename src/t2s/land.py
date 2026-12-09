"""`t2s land ZIP`: bring the owner's Kaggle results zip into results/n21, treating the zip as untrusted (N2.1).

1. The zip is inspected before anything is written: no absolute or `..` paths, no symlinks or special files, no
   encrypted entries, no oversize content, one top-level folder `n21/` (what `t2s bundle` writes), only the files a
   run produces, and no model or adapter weights (the repo never carries them; hashes come from the train summaries).
2. It is extracted by hand (never `extractall`) into a fresh temp folder. Nothing in it is imported, executed or
   followed; it is only read as JSON, JSONL, text and a read-only SQLite file.
3. It is validated against the contract: what `tests/test_n21_baseline_run.py`, `baseline.check_results`, the README and
   the report read, plus provenance (tag commit, the prereg's sha256 in session.json and summary.json against the
   prereg at the tag, model revision, adapter hashes, GPU, driver). The config and the held-out manifest are read
   from the tag too, never the working tree (review 3). The vLLM smoke report is `n21/smoke.json` inside the zip
   (review 2: there is no separate smoke file any more).
4. On PASS it is copied to results/n21 (never over an existing run). A run that failed (`failed_step` set, setup and
   the smoke included, and `package` when only the bundle failed) still lands, labelled partial, because results are
   published pass or fail; it may hold nothing a step after the failed one writes. LANDING.json
   records the prereg's last commit, read from the full history at the tag (the notebook's depth-1 clone cannot).
The tool drafts the compute-log row and prints the next commands. It makes no commits, leaves catalog status alone
and sends nothing upstream.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import math
import os
import posixpath
import re
import shutil
import stat
import subprocess
import tempfile
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import yaml

from t2s import baseline, generate, gpu, guards, train

TAG = "t2s-n21-v3"
NODE = "N2.1"
TOP = "n21"  # the single top-level folder of the zip (t2s bundle's prefix)
HELD_OUT_ROWS = 3579
# The notebook steps a partial run may have failed at, in the order they run. `package` is a failure of `t2s bundle`
# after every other step passed: the notebook then zips the session record itself (review 3).
FAILABLE_STEPS = ("setup", "vllm-smoke", "prep", "train-run-a", "train-run-b", "generate", "score", "package")
BEFORE_SMOKE_PASSED = ("setup", "vllm-smoke")  # a run that failed here has no passing smoke report
CONFIG = Path("configs") / "train" / "lora_1gpu.yaml"
HEX64 = re.compile(r"[0-9a-f]{64}")
DRIVER = re.compile(r"\d+(\.\d+)+")
FINISHED = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


class Refused(Exception):
    """Something that stops a landing before it starts (for example no tag to compare with)."""

    def __init__(self, problems: list[str] | str):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class Limits:
    max_zip_bytes: int = 256 * 2**20
    max_total_bytes: int = 512 * 2**20  # a real run is a few MB; vLLM generations and a 1,000-step registry are small
    max_file_bytes: int = 128 * 2**20
    max_entries: int = 400  # a real run has about 40 files


DEFAULT_LIMITS = Limits()


@dataclass(frozen=True)
class Expect:
    """What the run must be, from the repo at the tag (never from the zip)."""

    tag: str
    tag_commit: str
    prereg_sha256: str  # docs/prereg.md at the tag: the one the notebook cloned
    prereg_now_sha256: str | None  # docs/prereg.md in the working tree; must be the same bytes
    prereg_commit: str | None  # the last commit that changed docs/prereg.md, at the tag (full history)
    model: str
    model_revision: str | None
    data_hash: str
    n_eval: int
    max_steps: int
    config_hash: str | None
    engine: str = "vllm"
    provider: str = "kaggle"
    gpu_name: str = "T4"


@dataclass
class Report:
    mode: str = "full"
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    facts: dict = field(default_factory=dict)


@dataclass
class Outcome:
    status: str = "unknown"  # full | partial | unknown (refused before the zip was understood)
    landed: bool = False
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    log_row: str = ""
    next_commands: list[str] = field(default_factory=list)


# ---------- what the zip may contain ----------

TOP_FILES = ("summary.json", "gold.json", "promotion.json", "repeatability.json", "quality.jsonl", "registry.sqlite",
             "session.json", "pip-freeze.txt", "pip-freeze-vllm.txt", "smoke.json")
RUN_FILES = ("train_summary.json", "train_metrics.jsonl", "gpu_samples.jsonl")
OPTIONAL_RUN_FILES = ("step_tokens.jsonl",)  # `t2s train` writes it since N3.1; N2.1's own run did not
EVAL_FILES = ("generations.jsonl", "meta.json", "predictions.jsonl", "scores.json")
LABEL_DIRS = {"runs": baseline.RUN_LABELS, "eval": baseline.LABELS}


def is_allowed(parts: tuple[str, ...], is_dir: bool = False) -> bool:
    """Is this path (below n21/) one a run produces, as a file, or as a directory when `is_dir`?"""
    n = len(parts)
    if is_dir:
        return n == 0 or (parts[0] in ("runs", "eval") and (n == 1 or (n == 2 and parts[1] in LABEL_DIRS[parts[0]])))
    if n == 1:
        return parts[0] in TOP_FILES
    if n == 2:
        return parts == ("eval", "gpu_samples.jsonl")
    if n == 3 and parts[0] in LABEL_DIRS and parts[1] in LABEL_DIRS[parts[0]]:
        return parts[2] in (RUN_FILES + OPTIONAL_RUN_FILES if parts[0] == "runs" else EVAL_FILES)
    return False


# Which notebook step writes each file of results/n21. The session cell writes session.json and the two freezes
# whatever happened; `t2s train` opens the registry at run-a's start; `t2s generate` writes the eval GPU samples even
# when it fails; `t2s score` writes the rest.
WRITTEN_BY_TOP = {"smoke.json": "vllm-smoke", "registry.sqlite": "train-run-a", "summary.json": "score",
                  "gold.json": "score", "promotion.json": "score", "repeatability.json": "score",
                  "quality.jsonl": "score"}
WRITTEN_BY_EVAL = {"generations.jsonl": "generate", "meta.json": "generate", "predictions.jsonl": "score",
                   "scores.json": "score"}


def written_by(rel: str) -> str | None:
    """The notebook step that writes this results file (a path below n21/), or None for the session record."""
    parts = tuple(rel.split("/"))
    if len(parts) == 1:
        return WRITTEN_BY_TOP.get(parts[0])
    if parts[0] == "runs" and len(parts) == 3:
        return f"train-{parts[1]}"
    if parts == ("eval", "gpu_samples.jsonl"):
        return "generate"
    if parts[0] == "eval" and len(parts) == 3:
        return WRITTEN_BY_EVAL.get(parts[2])
    return None


def later_files_problems(root: Path, failed_at) -> list[str]:
    """A partial run holds nothing a step after its failed step writes: such a file means two sessions or steps were
    mixed in one folder (review 3)."""
    if failed_at not in FAILABLE_STEPS:
        return []  # reported by the session check
    stop = FAILABLE_STEPS.index(failed_at)
    out = []
    for f in sorted(p for p in Path(root).rglob("*") if p.is_file()):
        rel = f.relative_to(root).as_posix()
        by = written_by(rel)
        if by is not None and FAILABLE_STEPS.index(by) > stop:
            out.append(f"{rel}: written by {by}, a step after the failed step {failed_at}: this zip mixes sessions "
                       "or steps")
    return out


def _name_problem(name: str) -> str | None:
    if name.startswith("/") or re.match(r"[A-Za-z]:", name):
        return "an absolute path"
    if "\\" in name:
        return "a backslash in the path"
    if any(p in ("..", ".", "") for p in name.rstrip("/").split("/")):
        return "a `..`, `.` or empty path part"
    return None


def inspect_zip(zf: zipfile.ZipFile, zip_size: int, limits: Limits, *, top: str = TOP, allowed=None) -> list[str]:
    """Every structural problem with the entries, without reading any content. `top` and `allowed` (a function of
    the path parts below `top/` and is_dir) give another node's layout (N3.1)."""
    allowed = allowed or is_allowed
    problems: list[str] = []
    infos = zf.infolist()
    if zip_size > limits.max_zip_bytes:
        problems.append(f"the zip file is {zip_size} bytes, larger than the {limits.max_zip_bytes}-byte limit")
    if len(infos) > limits.max_entries:
        problems.append(f"{len(infos)} entries, more than the {limits.max_entries} allowed")
    total = sum(i.file_size for i in infos)
    if total > limits.max_total_bytes:
        problems.append(f"total uncompressed size {total} bytes is over the {limits.max_total_bytes}-byte limit")
    seen: dict[str, str] = {}
    n_files = 0
    for info in infos:
        name = info.filename
        key = name.rstrip("/").casefold()
        if key in seen:
            problems.append(f"{name!r}: duplicate entry (same name as {seen[key]!r}, ignoring case)")
        seen[key] = name
        if bad := _name_problem(name):
            problems.append(f"{name!r}: {bad}")
            continue
        if info.file_size > limits.max_file_bytes:
            problems.append(f"{name!r}: {info.file_size} bytes, larger than the {limits.max_file_bytes}-byte limit")
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            problems.append(f"{name!r}: is a symlink")
            continue
        if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):
            problems.append(f"{name!r}: is not a regular file")
            continue
        if info.flag_bits & 0x1:
            problems.append(f"{name!r}: is encrypted")
            continue
        if name.rstrip("/").lower().endswith(guards.WEIGHT_SUFFIXES):
            problems.append(f"{name!r}: model or adapter weights are never landed (the hashes are in the train summaries)")
            continue
        parts = tuple(name.rstrip("/").split("/"))
        if parts[0] != top:
            problems.append(f"{name!r}: not under the single top-level folder {top}/")
            continue
        if not allowed(parts[1:], info.is_dir()):
            problems.append(f"{name!r}: unexpected file, a run does not produce it")
            continue
        if not info.is_dir():
            n_files += 1
    if n_files == 0 and not problems:
        problems.append("the zip holds no files")
    return problems


def extract(zf: zipfile.ZipFile, dest: Path, top: str = TOP) -> Path:
    """Write every file entry under dest/<top> by hand (entries were vetted by inspect_zip); nothing is executable."""
    root = Path(dest) / top
    root.mkdir()
    for info in zf.infolist():
        if info.is_dir():
            continue
        target = root.joinpath(*PurePosixPath(info.filename).parts[1:])
        if root.resolve() not in target.resolve().parents:
            raise ValueError(f"{info.filename!r} would land outside the extraction folder")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "xb") as out:
            shutil.copyfileobj(src, out)
        target.chmod(0o600)
    return root


# ---------- what the run must be ----------


def _git(repo: Path, *args: str) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-C", str(repo), *args], env=env, check=True, capture_output=True).stdout


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _at_tag(repo: Path, tag: str, rel: str) -> bytes:
    try:
        return _git(repo, "show", f"{tag}:{rel}")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise Refused(f"no {rel} at tag {tag} ({type(exc).__name__})") from exc


def _config_at(repo: Path, tag: str) -> dict:
    """The train config merged over its task config, both as the tag has them (the notebook cloned the tag)."""
    text = _at_tag(repo, tag, CONFIG.as_posix())
    with tempfile.TemporaryDirectory(prefix="t2s-land-config-") as d:
        path = Path(d) / CONFIG
        path.parent.mkdir(parents=True)
        path.write_bytes(text)
        ref = yaml.safe_load(text).get("task")
        if ref:
            rel = posixpath.normpath(posixpath.join(CONFIG.parent.as_posix(), ref))
            if rel.startswith(("../", "/")) or rel == "..":
                raise Refused(f"{CONFIG}: task {ref!r} points outside the repo")
            (Path(d) / rel).parent.mkdir(parents=True, exist_ok=True)
            (Path(d) / rel).write_bytes(_at_tag(repo, tag, rel))
        return train.load_config(path)


def expectations(repo: Path, tag: str = TAG) -> Expect:
    """Everything from the tag the notebook cloned: its commit, prereg, held-out manifest and config (review 3: not
    the working tree, which may have moved on). Only the working tree's prereg is read, to compare."""
    repo = Path(repo)
    try:
        commit = _git(repo, "rev-list", "-n", "1", tag).decode().strip()
        prereg = _git(repo, "show", f"{tag}:docs/prereg.md")
        prereg_commit = _git(repo, "rev-list", "-n", "1", tag, "--", "docs/prereg.md").decode().strip() or None
    except (OSError, subprocess.CalledProcessError) as exc:
        raise Refused(f"cannot resolve tag {tag} and its docs/prereg.md with git ({type(exc).__name__}): "
                      "run this from the train-to-serve checkout that has the tag") from exc
    prereg_now = repo / "docs" / "prereg.md"
    try:
        manifest = json.loads(_at_tag(repo, tag, guards.MANIFEST.as_posix()))
    except Refused as exc:
        raise Refused(f"no committed manifest at {guards.MANIFEST} at tag {tag}") from exc
    if manifest["counts"]["eval"] != HELD_OUT_ROWS:
        raise Refused(f"the committed held-out set has {manifest['counts']['eval']} rows, expected {HELD_OUT_ROWS:,}")
    cfg = _config_at(repo, tag)
    return Expect(tag=tag, tag_commit=commit, prereg_sha256=_sha256(prereg),
                  prereg_now_sha256=_sha256(prereg_now.read_bytes()) if prereg_now.is_file() else None,
                  prereg_commit=prereg_commit,
                  model=cfg["model"]["name"], model_revision=cfg["model"].get("revision"),
                  data_hash=manifest["data_hash"], n_eval=HELD_OUT_ROWS, max_steps=int(cfg["train"]["max_steps"]),
                  config_hash=train.config_hash(cfg))


# ---------- validation ----------


def _reject_constant(name: str):
    raise ValueError(f"{name} is not valid JSON")


def strict_json(text: str):
    return json.loads(text, parse_constant=_reject_constant)


def _num(x, *, positive: bool = False) -> bool:
    ok = isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)
    return ok and (x > 0 if positive else True)


def excluded_warnings(summary: dict) -> list[str]:
    n, ex = summary.get("n_eval"), summary.get("n_excluded")
    if _num(n) and _num(ex) and ex >= 0.01 * n:
        return [f"{ex} of {n} gold rows were excluded (1% or more): review before publishing; the contract test fails on this"]
    return []


def smoke_problems(smoke) -> list[str]:
    """The vLLM smoke report, re-checked from its outputs (its own `problems` field is not trusted)."""
    return [f"smoke: {p}" for p in generate.smoke_report_problems(smoke)]


def _session_problems(s, expect: Expect, mode: str) -> list[str]:
    if not isinstance(s, dict):
        return ["session.json is not a JSON object"]
    p: list[str] = []
    if s.get("provider") != expect.provider:
        p.append(f"session provider is {s.get('provider')!r}, expected {expect.provider!r}")
    if s.get("tag") != expect.tag:
        p.append(f"session tag is {s.get('tag')!r}, expected {expect.tag!r}")
    if s.get("commit") != expect.tag_commit:
        p.append(f"session commit {s.get('commit')!r} is not the tag's commit {expect.tag_commit}")
    if s.get("engine") != expect.engine:
        p.append(f"session engine is {s.get('engine')!r}, expected {expect.engine!r}")
    if "failed_step" not in s:
        p.append("session failed_step is missing")
    if s.get("prereg_sha256") != expect.prereg_sha256:
        p.append(f"session prereg_sha256 {s.get('prereg_sha256')!r} is not the sha256 of docs/prereg.md at the tag "
                 f"({expect.prereg_sha256[:12]})")
    if mode != "full" and s.get("failed_step") == "setup":
        # Setup can fail before the GPU, the kernel's packages or the vLLM venv are known; the rest still counts.
        return p + _session_common(s, mode)
    gpus = s.get("gpus")
    if not isinstance(gpus, list) or not gpus or not all(isinstance(g, str) for g in gpus):
        p.append("session gpus is missing or not a list of nvidia-smi lines")
    else:
        for g in gpus:
            parts = [x.strip() for x in g.split(",")]
            if len(parts) < 3 or not parts[0] or not DRIVER.fullmatch(parts[1]):
                p.append(f"session gpus line {g!r} has no name and driver version")
        if not any(expect.gpu_name in g for g in gpus):
            p.append(f"session gpus: no {expect.gpu_name} listed ({gpus})")
    if not _num(s.get("driver_cuda"), positive=True):
        p.append("session driver_cuda is missing or not a number")
    for key in ("vllm", "sqlite"):
        if not isinstance(s.get(key), str) or not s[key].strip():
            p.append(f"session {key} version is missing")
    pk = s.get("kernel_packages")
    if not isinstance(pk, dict) or not all(isinstance(pk.get(k), str) and pk[k] for k in ("torch", "transformers", "peft")):
        p.append("session kernel_packages lacks torch, transformers or peft versions")
    return p + _session_common(s, mode)


def _session_common(s: dict, mode: str) -> list[str]:
    p: list[str] = []
    hours = s.get("session_hours")
    if not (_num(hours) and 0 <= hours <= 48):  # a setup that fails in seconds rounds to 0.0
        p.append(f"session_hours {hours!r} is not a duration in hours")
    if not (isinstance(s.get("finished_at"), str) and FINISHED.fullmatch(s["finished_at"])):
        p.append(f"session finished_at {s.get('finished_at')!r} is not a UTC timestamp")
    steps = s.get("steps_min")
    if not isinstance(steps, dict) or not all(_num(v) for v in steps.values()) or (mode == "full" and not steps):
        p.append("session steps_min is missing or not minutes per step")
    if mode == "full":
        if s.get("failed_step") is not None or s.get("error") is not None:
            p.append("session error is set although failed_step is None")
    else:
        if s.get("failed_step") not in FAILABLE_STEPS:
            p.append(f"session failed_step {s.get('failed_step')!r} is not one of {', '.join(FAILABLE_STEPS)}")
        if not isinstance(s.get("error"), str) or not s["error"].strip():
            p.append("session error is empty for a failed run")
    return p


def _train_summary_problems(label: str, ts, expect: Expect, summary: dict | None) -> list[str]:
    if not isinstance(ts, dict):
        return [f"runs/{label}/train_summary.json is not a JSON object"]
    p: list[str] = []
    w = f"train_summary {label}"
    for key, want in (("label", label), ("model", expect.model), ("model_revision", expect.model_revision),
                      ("data_hash", expect.data_hash), ("attn_implementation", "sdpa"), ("steps", expect.max_steps)):
        if ts.get(key) != want:
            p.append(f"{w} {key} is {ts.get(key)!r}, expected {want!r}")
    if ts.get("simulated") is not False:
        p.append(f"{w} simulated is {ts.get('simulated')!r}, a measured run has false")
    if ts.get("fp16") is not True:
        p.append(f"{w} fp16 is {ts.get('fp16')!r}, expected true")
    if not isinstance(ts.get("gpu_name"), str) or expect.gpu_name not in ts["gpu_name"]:
        p.append(f"{w} gpu_name is {ts.get('gpu_name')!r}, expected a {expect.gpu_name}")
    if not (isinstance(ts.get("adapter_sha256"), str) and HEX64.fullmatch(ts["adapter_sha256"])):
        p.append(f"{w} adapter_sha256 is not a sha256")
    for key in ("peak_mem_alloc_mb", "peak_mem_reserved_mb", "wall_s", "tokens_per_s", "label_tokens_per_s",
                "samples_per_s", "steady_tokens_per_s", "adapter_size_mb", "projected_s_at_probe",
                "projected_s_at_recheck"):
        if not _num(ts.get(key), positive=True):
            p.append(f"{w} {key} is {ts.get(key)!r}, expected a positive number")
    if ts.get("tokens_per_s_counts") != "non-pad input tokens":
        p.append(f"{w} tokens_per_s_counts is {ts.get('tokens_per_s_counts')!r}, expected 'non-pad input tokens' (D-9)")
    if not (isinstance(ts.get("gpu_samples"), int) and ts["gpu_samples"] > 0):
        p.append(f"{w} gpu_samples is {ts.get('gpu_samples')!r}, expected a count above 0")
    if not isinstance(ts.get("versions"), dict) or not ts["versions"]:
        p.append(f"{w} versions are missing")
    if summary is not None and expect.config_hash is not None and ts.get("config_hash") != expect.config_hash:
        p.append(f"{w} config_hash is not the committed config's")
    return p


def _eval_meta_problems(label: str, meta, expect: Expect, adapters: dict[str, str | None]) -> list[str]:
    if not isinstance(meta, dict):
        return [f"eval/{label}/meta.json is not a JSON object"]
    p: list[str] = []
    w = f"eval/{label}/meta.json"
    for key, want in (("label", label), ("model", expect.model), ("model_revision", expect.model_revision),
                      ("n", expect.n_eval), ("engine", expect.engine), ("simulated", False)):
        if meta.get(key) != want:
            p.append(f"{w} {key} is {meta.get(key)!r}, expected {want!r}")
    if not isinstance(meta.get("engine_version"), str) or not meta["engine_version"]:
        p.append(f"{w} engine_version is missing")
    if meta.get("adapter_sha256") != adapters.get(label):
        p.append(f"{w} adapter_sha256 {meta.get('adapter_sha256')!r} differs from the train summary's "
                 f"{adapters.get(label)!r}")
    return p


def _eval_samples_problems(rows) -> list[str]:
    if not isinstance(rows, list) or not rows:
        return ["eval/gpu_samples.jsonl has no GPU samples: a measured eval has some"]
    if any(not isinstance(r, dict) or tuple(r) != gpu.COLUMNS or r["run_id"] != "n21-eval" for r in rows):
        return ["eval/gpu_samples.jsonl rows are not in ibench's GPU_SAMPLES columns for run n21-eval"]
    return []


def _cadence_problems(rows, rel: str) -> list[str]:
    """The spec says GPU samples come at about 1 Hz: the median gap between samples is between 0.5 and 2 s."""
    if not isinstance(rows, list) or len(rows) < 2:
        return [f"{rel} has too few samples to be about 1 Hz"]
    times = [r["t_s"] for r in rows]
    gaps = sorted(b - a for a, b in itertools.pairwise(times))
    if not 0.5 <= gaps[len(gaps) // 2] <= 2.0:
        return [f"{rel}: the median gap between samples is {gaps[len(gaps) // 2]:.2f} s, not about 1 Hz"]
    return []


def _gold_problems(gold, expect: Expect) -> list[str]:
    if not isinstance(gold, dict):
        return ["gold.json is not a JSON object"]
    p = []
    if gold.get("n") != expect.n_eval:
        p.append(f"gold.json n is {gold.get('n')!r}, expected {expect.n_eval}")
    if not isinstance(gold.get("excluded"), dict) or gold.get("n_excluded") != len(gold["excluded"]):
        p.append("gold.json excluded does not match n_excluded")
    t = gold.get("timing_ms")
    if not isinstance(t, dict) or not all(_num(t.get(k)) for k in ("mean", "p50", "p90", "p99", "max")):
        p.append("gold.json timing_ms lacks mean, p50, p90, p99 and max")
    if not isinstance(gold.get("over_1s"), int) or isinstance(gold.get("over_1s"), bool):
        p.append("gold.json over_1s is missing")
    if not isinstance(gold.get("sqlite_version"), str) or not gold["sqlite_version"]:
        p.append("gold.json sqlite_version is missing")
    return p


def _summary_problems(s, expect: Expect) -> list[str]:
    if not isinstance(s, dict):
        return ["summary.json is not a JSON object"]
    p = []
    for key, want in (("model", expect.model), ("model_revision", expect.model_revision),
                      ("data_hash", expect.data_hash), ("n_eval", expect.n_eval), ("git_sha", expect.tag_commit),
                      ("simulated", False), ("labels", list(baseline.LABELS)),
                      ("prereg_sha256", expect.prereg_sha256)):
        if s.get(key) != want:
            p.append(f"summary {key} is {s.get(key)!r}, expected {want!r}")
    if expect.config_hash is not None and s.get("config_hash") != expect.config_hash:
        p.append("summary config_hash is not the committed config's")
    if not isinstance(s.get("runs"), dict) or set(s["runs"]) != set(baseline.RUN_LABELS):
        p.append("summary runs is not {run-a, run-b}")
    if not isinstance(s.get("scores"), dict) or set(s["scores"]) != set(baseline.LABELS):
        p.append("summary scores is not base, base-chat, run-a and run-b")
    return p


def _registry_git_problems(root: Path, summary: dict, expect: Expect) -> list[str]:
    p = []
    with baseline._ReadOnlyRegistry(root / "registry.sqlite") as reg:
        for label, rid in summary["runs"].items():
            sha = reg.get_run(rid)["git_sha"]
            if sha != expect.tag_commit:
                p.append(f"registry git_sha for {label} is {sha!r}, not the tag's commit")
    return p


class _Docs:
    """Every .json and .jsonl under the root, parsed strictly (no NaN, no Infinity), keyed by relative path."""

    def __init__(self, root: Path, problems: list[str]):
        self.root, self.data = Path(root), {}
        for f in sorted(self.root.rglob("*")):
            rel = f.relative_to(self.root).as_posix()
            if not f.is_file() or not rel.endswith((".json", ".jsonl")):
                continue
            try:
                text = f.read_text()
                self.data[rel] = ([strict_json(ln) for ln in text.splitlines() if ln.strip()] if rel.endswith("l")
                                  else strict_json(text))
            except (ValueError, UnicodeDecodeError, RecursionError) as exc:
                problems.append(f"{rel}: not valid JSON ({exc})")

    def get(self, rel: str):
        return self.data.get(rel)


def _guard(problems: list[str], what: str, fn):
    """Run one check section; a hostile or malformed file becomes a problem, never a crash."""
    try:
        problems.extend(fn() or [])
    except Exception as exc:  # noqa: BLE001 - untrusted input: report, keep checking the rest
        problems.append(f"{what}: could not be checked ({type(exc).__name__}: {exc})")


def validate(root: Path, expect: Expect) -> Report:
    """Every problem with an extracted results folder (nothing stops at the first)."""
    root = Path(root)
    rep = Report()
    docs = _Docs(root, rep.problems)
    session = docs.get("session.json")
    if not (root / "session.json").is_file():
        rep.problems.append("missing session.json: this zip was not written by the Kaggle notebook")
        session = None
    elif isinstance(session, dict) and session.get("failed_step") is not None:
        rep.mode = "partial"
    full = rep.mode == "full"
    if (root / "session.json").is_file():
        _guard(rep.problems, "session.json", lambda: _session_problems(session, expect, rep.mode))

    summary = docs.get("summary.json") if isinstance(docs.get("summary.json"), dict) else None
    train_summaries = {lab: docs.get(f"runs/{lab}/train_summary.json") for lab in baseline.RUN_LABELS
                       if (root / "runs" / lab / "train_summary.json").is_file()}
    for lab, ts in train_summaries.items():
        _guard(rep.problems, f"runs/{lab}/train_summary.json",
               lambda lab=lab, ts=ts: _train_summary_problems(lab, ts, expect, summary))
    adapters = {lab: ts.get("adapter_sha256") if isinstance(ts, dict) else None for lab, ts in train_summaries.items()}

    if full:
        if (root / "pip-freeze.txt").is_file() and not (root / "pip-freeze.txt").read_text().strip():
            rep.problems.append("pip-freeze.txt is empty")
        elif not (root / "pip-freeze.txt").is_file():
            rep.problems.append("missing pip-freeze.txt")
        if not (root / "pip-freeze-vllm.txt").is_file():
            rep.warnings.append("pip-freeze-vllm.txt is missing: the vLLM build is not recorded beyond session.json")
        _guard(rep.problems, "check_results", lambda: [f"check_results: {x}" for x in baseline.check_results(root)])
        if (root / "summary.json").is_file():
            _guard(rep.problems, "summary.json", lambda: _summary_problems(docs.get("summary.json"), expect))
            if summary is not None:
                rep.warnings += excluded_warnings(summary)
                if isinstance(summary.get("runs"), dict) and (root / "registry.sqlite").is_file():
                    _guard(rep.problems, "registry.sqlite", lambda: _registry_git_problems(root, summary, expect))
        for lab in baseline.LABELS:
            if (root / "eval" / lab / "meta.json").is_file():
                _guard(rep.problems, f"eval/{lab}/meta.json", lambda lab=lab: _eval_meta_problems(
                    lab, docs.get(f"eval/{lab}/meta.json"), expect, adapters))
        for lab in baseline.RUN_LABELS:
            if (root / "runs" / lab / "gpu_samples.jsonl").is_file():
                _guard(rep.problems, f"runs/{lab}/gpu_samples.jsonl", lambda lab=lab: _cadence_problems(
                    docs.get(f"runs/{lab}/gpu_samples.jsonl"), f"runs/{lab}/gpu_samples.jsonl"))
        if not (root / "eval" / "gpu_samples.jsonl").is_file():
            rep.problems.append("missing eval/gpu_samples.jsonl")
        else:
            _guard(rep.problems, "eval/gpu_samples.jsonl", lambda: _eval_samples_problems(docs.get("eval/gpu_samples.jsonl")))
            _guard(rep.problems, "eval/gpu_samples.jsonl", lambda: _cadence_problems(
                docs.get("eval/gpu_samples.jsonl"), "eval/gpu_samples.jsonl"))
        if (root / "gold.json").is_file():
            _guard(rep.problems, "gold.json", lambda: _gold_problems(docs.get("gold.json"), expect))
    else:
        have = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        want = ["summary.json", "gold.json", "promotion.json", "repeatability.json", "quality.jsonl", "registry.sqlite",
                "pip-freeze.txt", "smoke.json"]
        want += [f"runs/{lab}/{f}" for lab in baseline.RUN_LABELS for f in RUN_FILES]
        want += [f"eval/{lab}/{f}" for lab in baseline.LABELS for f in EVAL_FILES]
        absent = [f for f in want if f not in have]
        rep.problems += later_files_problems(root, session.get("failed_step") if isinstance(session, dict) else None)
        if absent:
            rep.notes.append(f"the run stopped at {session.get('failed_step') if isinstance(session, dict) else '?'}; "
                             f"{len(absent)} files a full run has were not produced: {', '.join(absent)}")

    if expect.prereg_now_sha256 != expect.prereg_sha256:
        rep.problems.append("prereg: docs/prereg.md is missing or differs from the one at the tag the run cloned "
                            f"(tag {expect.prereg_sha256[:12]}, now {(expect.prereg_now_sha256 or 'none')[:12]})")
    failed_at = session.get("failed_step") if isinstance(session, dict) else None
    smoke_state = "absent"
    if (root / "smoke.json").is_file():
        found = smoke_problems(docs.get("smoke.json"))
        smoke_state = "failed" if found else "checked"
        if full:
            pass  # check_results requires smoke.json and re-checks it (its problems are listed above)
        elif failed_at in BEFORE_SMOKE_PASSED:
            rep.notes += [f"the smoke report records why the run stopped: {x}" for x in found]
        else:
            rep.problems += found
    elif not full and failed_at not in BEFORE_SMOKE_PASSED:
        rep.problems.append(f"missing smoke.json: the run passed its smoke before it failed at {failed_at}, so the "
                            "smoke report must be in the zip")
    rep.facts = _facts(rep.mode, session, summary, train_summaries, expect, smoke_state)
    return rep


def _facts(mode: str, session, summary, train_summaries: dict, expect: Expect, smoke_state: str) -> dict:
    s = session if isinstance(session, dict) else {}
    gpus = [g for g in s.get("gpus", []) if isinstance(g, str)] if isinstance(s.get("gpus"), list) else []
    first = [x.strip() for x in gpus[0].split(",")] if gpus else []
    run_ids = {lab: ts.get("run_id") for lab, ts in train_summaries.items() if isinstance(ts, dict)}
    if summary and isinstance(summary.get("runs"), dict):
        run_ids = dict(summary["runs"])
    return {"status": mode, "failed_step": s.get("failed_step"), "tag": expect.tag, "tag_commit": expect.tag_commit,
            "prereg_sha256": expect.prereg_sha256, "prereg_commit": expect.prereg_commit, "model": expect.model,
            "model_revision": expect.model_revision,
            "run_ids": run_ids,
            "adapter_sha256": {lab: ts.get("adapter_sha256") for lab, ts in train_summaries.items()
                               if isinstance(ts, dict)},
            "gpus": gpus, "gpu_name": first[0] if first else None, "driver": first[1] if len(first) > 1 else None,
            "session_hours": s.get("session_hours"), "finished_at": s.get("finished_at"), "smoke": smoke_state}


# ---------- the compute-log row and the next commands ----------


def compute_log_row(facts: dict) -> str:
    gpus = facts["gpus"]
    gpu_cell = f"{facts['gpu_name']} (1 of {len(gpus)} GPUs used)" if gpus else "no GPU recorded (setup failed)"
    ids = [i for i in facts["run_ids"].values() if i]
    if facts["status"] == "partial":
        what = f"{NODE} LoRA baseline, PARTIAL: failed at {facts['failed_step']} (tag {facts['tag']})"
    else:
        what = f"{NODE} 1-GPU LoRA baseline: run-a, run-b and a vLLM eval of 4 passes (tag {facts['tag']})"
    cells = [facts["finished_at"][:10], "Kaggle", gpu_cell, f"{round(facts['session_hours'], 2)}", "0", what,
             ", ".join(ids) if ids else "none (no run finished)"]
    return "| " + " | ".join(cells) + " |"


def tests_command(repo: Path) -> str:
    """The test command exactly as harness/gates.tsv writes it."""
    try:
        lines = (Path(repo) / "harness" / "gates.tsv").read_text().splitlines()
    except OSError as exc:
        raise Refused(f"cannot read harness/gates.tsv for the tests command ({type(exc).__name__})") from exc
    for line in lines:
        cols = line.split("\t")
        if len(cols) >= 3 and cols[0] == "tests":
            return cols[2]
    raise Refused("harness/gates.tsv has no `tests` gate")


def next_commands(repo: Path, facts: dict) -> list[str]:
    if facts["status"] == "partial":
        msg = f"{NODE}: Kaggle run failed at {facts['failed_step']}, partial results published"
    else:
        msg = f"{NODE}: Kaggle 1-GPU LoRA baseline results (run-a, run-b)"
    return [f"{tests_command(repo)} tests/test_n21_baseline_run.py", f"python3 harness/node_converge.py {NODE}",
            "git add results/n21 docs/compute-log.md", f'git commit -m "{msg}"']


# ---------- landing ----------


def _existing_run(results: Path) -> str | None:
    if results.is_symlink():
        return "results/n21 already exists as a symlink: refusing to write through it"
    if results.exists() and (not results.is_dir() or any(results.iterdir())):
        return ("results/n21 already holds a run: it is never overwritten. Move it aside "
                "(git mv results/n21 results/n21-<label>) if it is to be replaced")
    return None


def land(zip_path: Path, repo: Path, *, expect: Expect | None = None, tag: str = TAG,
         limits: Limits = DEFAULT_LIMITS, now: dt.datetime | None = None) -> Outcome:
    zip_path, repo = Path(zip_path), Path(repo)
    results = repo / "results" / "n21"
    if blocked := _existing_run(results):
        return Outcome(problems=[blocked])
    try:
        expect = expect or expectations(repo, tag)
        tests_command(repo)
    except Refused as exc:
        return Outcome(problems=exc.problems)

    problems: list[str] = []
    if not zip_path.is_file():
        return Outcome(problems=problems + [f"{zip_path.name!r} is not a file"])
    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as exc:
        return Outcome(problems=problems + [f"{zip_path.name!r} is not a readable zip file ({type(exc).__name__})"])
    with zf:
        problems += inspect_zip(zf, zip_path.stat().st_size, limits)
        if problems:
            return Outcome(problems=problems)
        tmp = Path(tempfile.mkdtemp(prefix="t2s-land-"))
        try:
            try:
                root = extract(zf, tmp)
            except Exception as exc:  # noqa: BLE001 - a corrupt or hostile zip can fail in zlib, lzma, bz2 or zipfile
                return Outcome(problems=[f"extracting the zip failed ({type(exc).__name__}: {exc})"])
            rep = validate(root, expect)
            out = Outcome(status=rep.mode, problems=rep.problems, warnings=rep.warnings, notes=rep.notes,
                          facts=rep.facts)
            if out.problems:
                return out
            out.log_row = compute_log_row(out.facts)
            out.next_commands = next_commands(repo, out.facts)
            _copy_in(root, results, out, zip_path, now)
            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def _copy_in(root: Path, results: Path, out: Outcome, zip_path: Path, now: dt.datetime | None) -> None:
    stage = results.parent / f".n21-landing-{uuid.uuid4().hex[:8]}"
    try:
        results.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root, stage, symlinks=True)
        f = out.facts
        info = {**{k: f[k] for k in ("status", "failed_step", "tag", "tag_commit", "prereg_sha256", "prereg_commit",
                                     "model", "model_revision", "run_ids", "adapter_sha256", "gpus", "driver",
                                     "smoke")},
                "zip_name": zip_path.name, "zip_sha256": _sha256(zip_path.read_bytes()),
                "landed_at": (now or dt.datetime.now(dt.UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"), "tool": "t2s land"}
        (stage / "LANDING.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
        os.rename(stage, results)
        out.landed = True
    except OSError as exc:
        out.problems.append(f"copying into results/n21 failed ({type(exc).__name__}: {exc}); nothing was landed")
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def format_outcome(out: Outcome) -> str:
    lines: list[str] = []
    f = out.facts
    if not out.landed:
        n = len(out.problems)
        lines.append(f"REFUSED: {n} problem{'s' if n != 1 else ''}, nothing landed")
        lines += [f"  - {p}" for p in out.problems]
    elif out.status == "partial":
        lines.append(f"PARTIAL: the run failed at {f['failed_step']}; landed in results/n21 labelled partial "
                     "(results are published pass or fail)")
    else:
        lines.append(f"PASS: landed in results/n21 (full run, tag {f['tag']}, commit {f['tag_commit'][:12]})")
    lines += [f"WARNING: {w}" for w in out.warnings]
    lines += [f"note: {n}" for n in out.notes]
    if out.landed:
        lines.append(f"provenance: prereg sha256 {f['prereg_sha256'][:12]} (last changed in "
                     f"{(f.get('prereg_commit') or 'unknown')[:12]}), model {f['model']}@{(f['model_revision'] or 'none')[:12]}, "
                     f"GPU {f['gpu_name']}, driver {f['driver']}, runs {f['run_ids']}")
        lines.append(f"adapter sha256 (weights stay out of git): {f['adapter_sha256']}")
        lines += ["", "1. Append this row to docs/compute-log.md (the contract test needs the run ids in it):",
                  f"   {out.log_row}", "", "2. Then run, in order:"]
        lines += [f"   {c}" for c in out.next_commands]
        lines += ["", ("This tool made no commit, left the catalog alone and sent nothing upstream; TS-02 stays "
                       "`building` until the verifier pass.")]
    return "\n".join(lines)

