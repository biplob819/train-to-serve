"""N2.1 results-landing tool (`t2s land`): the owner's Kaggle zip is untrusted input. It is checked as a zip first
(no absolute or `..` paths, no symlinks, no oversize content, one expected layout, no weights), extracted into a fresh
temp folder (nothing from it is ever run), validated against what the TS-02 contract test and the report read, and only
then copied to results/n21, never over an existing run. A failed run lands labelled partial. The tool never commits,
changes the catalog or pushes. The fixtures are made up: a tiny CPU pipeline run dressed as a measured Kaggle run.
Review 2: the smoke report is inside the zip (no separate --smoke file), setup and the smoke are failable steps, and
the prereg's sha256 (session, summary) and last commit (LANDING.json) are checked and recorded."""
import copy
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import warnings
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest
from n21_helpers import SMOKE, run_cpu_pipeline

from t2s import baseline, cli, gpu, guards, land

ROOT = Path(__file__).resolve().parents[1]
TAG = "t2s-n21-v3"
GPUS = ["Tesla T4, 535.129.03, 15360 MiB", "Tesla T4, 535.129.03, 15360 MiB"]


# ---------- fixtures: a git repo with the tag, and a CPU pipeline run dressed as a measured Kaggle run ----------


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    cmd = ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=repo, env=env, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """A small repo with the files the tool reads, committed and tagged t2s-n21-v3."""
    r = tmp_path_factory.mktemp("repo")
    for rel in ("configs/train/lora_1gpu.yaml", "configs/task.yaml", "docs/prereg.md",
                "docs/graph/catalog.tsv", "docs/compute-log.md", "harness/gates.tsv",
                "results/data/gretel_manifest.json"):
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, r / rel)
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "fixture")
    _git(r, "tag", TAG)
    return r


@pytest.fixture(scope="module")
def built(tmp_path_factory, repo):
    """(results folder, Expect, session, run ids): the tiny CPU pipeline, made to look like the measured run."""
    results = run_cpu_pipeline(tmp_path_factory.mktemp("n21land"))["results"]
    expect = land.expectations(repo, TAG)
    commit = expect.tag_commit
    # Dress it as the Kaggle run: measured, T4, the tag's commit.
    summary = json.loads((results / "summary.json").read_text())
    summary.update({"simulated": False, "git_sha": commit})
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    for label, rid in summary["runs"].items():
        d = results / "runs" / label
        ts = json.loads((d / "train_summary.json").read_text())
        ts.update({"simulated": False, "gpu_name": "Tesla T4", "fp16": True, "attn_implementation": "sdpa",
                   "peak_mem_alloc_mb": 9000.5, "peak_mem_reserved_mb": 9500.0, "gpu_samples": 3})
        (d / "train_summary.json").write_text(json.dumps(ts, indent=2))
        (d / "gpu_samples.jsonl").write_text("".join(json.dumps(
            dict(zip(gpu.COLUMNS, (rid, float(t), 0, 90.0, 9000.0, 60.0), strict=True))) + "\n" for t in range(3)))
        meta = json.loads((results / "eval" / label / "meta.json").read_text())
        meta["simulated"] = False
        (results / "eval" / label / "meta.json").write_text(json.dumps(meta, indent=2))
    for label in ("base", "base-chat"):
        meta = json.loads((results / "eval" / label / "meta.json").read_text())
        meta["simulated"] = False
        (results / "eval" / label / "meta.json").write_text(json.dumps(meta, indent=2))
    (results / "eval" / "gpu_samples.jsonl").write_text("".join(json.dumps(
        dict(zip(gpu.COLUMNS, ("n21-eval", float(t), 0, 80.0, 8000.0, 55.0), strict=True))) + "\n" for t in range(3)))
    con = sqlite3.connect(results / "registry.sqlite")
    with con:  # the registry is append-only by trigger; the fixture dresses it up, so it lifts the trigger
        con.execute("DROP TRIGGER train_runs_no_update")
        con.execute("UPDATE train_runs SET simulated = 0, git_sha = ?", (commit,))
    con.close()
    session = {"provider": "kaggle", "tag": TAG, "commit": commit, "engine": "hf", "vllm_spec": "vllm==0.32.0",
               "driver_cuda": 12.2, "gpus": GPUS, "cuda_visible_devices": "0", "kernel_python": "3.12.12",
               "kernel_packages": {"torch": "2.8.0", "transformers": "4.57.1", "peft": "0.17.1", "accelerate": "1.10.1",
                                   "datasets": "4.0.0"}, "sqlite": "3.45.1", "vllm": "0.32.0 2.9.0 12.9",
               "cpu": "4 vCPU, x86_64", "steps_min": {"setup": 9.5, "vllm-smoke": 4.0, "prep": 4.0, "train-run-a": 52.0,
                                                      "train-run-b": 51.5, "generate": 14.0, "score": 5.0},
               "prereg_sha256": expect.prereg_sha256,
               "failed_step": None, "error": None, "error_tail": None, "session_hours": 2.91,
               "finished_at": "2026-12-08T03:41:07Z"}
    (results / "session.json").write_text(json.dumps(session, indent=2))
    (results / "pip-freeze.txt").write_text("torch==2.8.0\ntransformers==4.57.1\n")
    (results / "pip-freeze-vllm.txt").write_text("vllm==0.32.0\n")
    expect = replace(expect, n_eval=7, data_hash=summary["data_hash"], model=summary["model"], model_revision=None,
                     max_steps=3, config_hash=summary["config_hash"], engine="hf")
    assert baseline.check_results(results) == []
    return results, expect, session, summary["runs"]


def zip_tree(root: Path, out: Path, prefix: str = "n21", drop=(), extra=()) -> Path:
    """Zip a results folder as <prefix>/..., minus `drop` (relative paths), plus `extra` (name or ZipInfo, bytes)."""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and rel not in drop:
                z.writestr(f"{prefix}/{rel}", p.read_bytes())
        for name, data in extra:
            z.writestr(name, data)
    return out


def zip_of(entries, out: Path) -> Path:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in entries:
            z.writestr(name, data)
    return out


def symlink_entry(name: str, target: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name)
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    return info


def tree_copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def edit_json(path: Path, **changes):
    obj = json.loads(path.read_text())
    for k, v in changes.items():
        if v is KeyError:
            obj.pop(k, None)
        else:
            obj[k] = v
    path.write_text(json.dumps(obj, indent=2))


def land_into(zip_path: Path, repo_dir: Path, expect, **kw):
    return land.land(zip_path, repo_dir, expect=expect, **kw)


@pytest.fixture
def fresh_repo(repo, tmp_path):
    """A throwaway copy of the fixture repo (with its .git), so one test's landing never leaks into another's."""
    dst = tmp_path / "repo"
    shutil.copytree(repo, dst)
    return dst


# ---------- the happy path ----------


def test_a_valid_zip_passes_and_lands_in_results_n21(built, fresh_repo, tmp_path):
    results, expect, _session, runs = built
    zp = zip_tree(results, tmp_path / "n21_results.zip")
    out = land_into(zp, fresh_repo, expect)
    assert out.status == "full" and out.problems == [] and out.landed
    landed = fresh_repo / "results" / "n21"
    for p in results.rglob("*"):
        if p.is_file():
            assert (landed / p.relative_to(results)).read_bytes() == p.read_bytes()
    assert "PASS" in land.format_outcome(out).splitlines()[0]
    info = json.loads((landed / "LANDING.json").read_text())
    assert info["status"] == "full" and info["failed_step"] is None
    assert info["zip_sha256"] == hashlib.sha256(zp.read_bytes()).hexdigest() and info["zip_name"] == "n21_results.zip"
    assert info["tag"] == TAG and info["tag_commit"] == expect.tag_commit and info["prereg_sha256"] == expect.prereg_sha256
    assert info["prereg_commit"] == expect.prereg_commit and len(info["prereg_commit"]) == 40
    assert info["smoke"] == "checked" and (landed / "smoke.json").read_bytes() == (results / "smoke.json").read_bytes()
    assert info["run_ids"] == runs and info["gpus"] == GPUS and info["driver"] == "535.129.03"
    assert set(info["adapter_sha256"]) == {"run-a", "run-b"} and all(len(v) == 64 for v in info["adapter_sha256"].values())
    assert str(tmp_path) not in json.dumps(info), "no local path goes into the committed landing record"
    # What was landed passes the same check the contract test applies.
    assert baseline.check_results(landed) == []


def test_landing_never_commits_changes_the_catalog_or_pushes(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    head, catalog = _git(fresh_repo, "rev-parse", "HEAD"), (fresh_repo / "docs/graph/catalog.tsv").read_bytes()
    log = (fresh_repo / "docs/compute-log.md").read_bytes()
    land_into(zip_tree(results, tmp_path / "z.zip"), fresh_repo, expect)
    assert _git(fresh_repo, "rev-parse", "HEAD") == head and _git(fresh_repo, "log", "--oneline").count("\n") == 0
    assert _git(fresh_repo, "status", "--porcelain") == "?? results/n21/"
    assert (fresh_repo / "docs/graph/catalog.tsv").read_bytes() == catalog, "the catalog status is the verifier's"
    assert (fresh_repo / "docs/compute-log.md").read_bytes() == log, "the compute-log row is drafted, not written"
    assert _git(fresh_repo, "remote") == "" and _git(fresh_repo, "tag") == TAG
    src = (ROOT / "src" / "t2s" / "land.py").read_text()
    git_verbs = set(re.findall(r'_git\(\w+, "([a-z-]+)"', src))
    assert git_verbs == {"rev-list", "show"}, "the tool only reads git: " + str(git_verbs)
    assert "subprocess.run" in src and src.count("subprocess.run") == 1, "git is the only thing it ever runs"
    for forbidden in ("push", "catalog.tsv", "update-ref", "git add"):
        assert forbidden not in src.replace("git add results/n21 docs/compute-log.md", ""), forbidden


def test_the_compute_log_row_and_next_commands_are_drafted(built, fresh_repo, tmp_path):
    results, expect, _session, runs = built
    out = land_into(zip_tree(results, tmp_path / "z.zip"), fresh_repo, expect)
    header = (fresh_repo / "docs/compute-log.md").read_text().splitlines()
    cols = next(ln for ln in header if ln.startswith("| Date"))
    cells = [c.strip() for c in out.log_row.strip("|").split("|")]
    assert len(cells) == cols.count("|") - 1 == 7
    date, provider, gpu_cell, hours, cost, what, rids = cells
    assert (date, provider, hours, cost) == ("2026-12-08", "Kaggle", "2.91", "0")
    assert "Tesla T4" in gpu_cell and "1 of 2" in gpu_cell
    assert "N2.1" in what and TAG in what and "partial" not in what.lower()
    assert rids == f"{runs['run-a']}, {runs['run-b']}"
    # The contract test's last assertion holds once the owner pastes the row in.
    log = "\n".join([*header, out.log_row])
    assert all(rid in log for rid in runs.values())
    # The exact next commands, with the test command exactly as gates.tsv writes it.
    gates = dict(ln.split("\t")[0::2] for ln in (fresh_repo / "harness/gates.tsv").read_text().splitlines()
                 if ln and not ln.startswith(("#", "name")))
    cmds = out.next_commands
    assert f"{gates['tests']} tests/test_n21_baseline_run.py" in cmds
    assert "python3 harness/node_converge.py N2.1" in cmds
    assert any(c.startswith("git add") and "results/n21" in c and "docs/compute-log.md" in c for c in cmds)
    assert any(c.startswith("git commit") for c in cmds) and not any("push" in c for c in cmds)
    tests = f"{gates['tests']} tests/test_n21_baseline_run.py"
    add = next(c for c in cmds if c.startswith("git add"))
    commit = next(c for c in cmds if c.startswith("git commit"))
    assert cmds.index(tests) < cmds.index("python3 harness/node_converge.py N2.1") < cmds.index(add) < cmds.index(commit)
    assert "run-a, run-b" in commit and "partial" not in commit
    text = land.format_outcome(out)
    assert out.log_row in text and all(c in text for c in cmds)


# ---------- a failed run still lands, labelled partial ----------


def _partial_zip(results: Path, tmp: Path, failed="train-run-b", **session_over) -> Path:
    work = tree_copy(results, tmp / "partial")
    for rel in ("summary.json", "promotion.json", "repeatability.json", "quality.jsonl", "gold.json"):
        (work / rel).unlink()
    shutil.rmtree(work / "eval")
    shutil.rmtree(work / "runs" / "run-b")
    if failed == "prep":  # review 3: a partial zip holds nothing a later step writes
        shutil.rmtree(work / "runs")
        (work / "registry.sqlite").unlink()
    changes = {"failed_step": failed, "error": f"step {failed} failed (exit 1) after 3.0 min",
               "error_tail": ["Traceback", "CUDA out of memory"], **session_over}
    edit_json(work / "session.json", **changes)
    return zip_tree(work, tmp / "partial.zip")


@pytest.mark.parametrize("step", ["prep", "train-run-a", "train-run-b", "generate", "score"])
def test_a_failed_run_still_lands_labelled_partial(built, fresh_repo, tmp_path, step):
    results, expect, *_ = built
    out = land_into(_partial_zip(results, tmp_path, failed=step), fresh_repo, expect)
    assert out.status == "partial" and out.problems == [] and out.landed
    assert out.notes, "missing files are listed as notes, not hidden"
    info = json.loads((fresh_repo / "results/n21/LANDING.json").read_text())
    assert info["status"] == "partial" and info["failed_step"] == step
    assert (fresh_repo / "results/n21/session.json").is_file()
    assert (fresh_repo / "results/n21/runs/run-a").is_dir() == (step != "prep")
    text = land.format_outcome(out)
    assert "PARTIAL" in text.splitlines()[0] and step in text.splitlines()[0] and "PASS" not in text
    assert "partial" in out.log_row.lower() and step in out.log_row
    commit = next(c for c in out.next_commands if c.startswith("git commit"))
    assert step in commit and "partial" in commit and not any("push" in c for c in out.next_commands)


def _setup_failed_zip(results: Path, tmp: Path, **session_over) -> Path:
    """What the notebook's own fallback writes when setup fails: session.json and the freezes, nothing else."""
    work = tmp / "setup-failed"
    work.mkdir()
    session = json.loads((results / "session.json").read_text())
    session.update({"failed_step": "setup", "error": "RuntimeError: step setup failed (exit 1) after 2.0 min",
                    "error_tail": ["ERROR: No matching distribution found for vllm==0.34.0"], "gpus": [],
                    "driver_cuda": None, "kernel_packages": {}, "vllm": "", "steps_min": {"setup": 2.0},
                    **session_over})
    (work / "session.json").write_text(json.dumps(session))
    (work / "pip-freeze.txt").write_text("torch==2.8.0\n")
    return zip_tree(work, tmp / "setup.zip")


@pytest.mark.parametrize("hours", [2.5, 0.0])
def test_a_setup_failure_lands_partial_with_provenance_only(built, fresh_repo, tmp_path, hours):
    """A setup that fails in seconds rounds session_hours to 0.0; it must still land."""
    results, expect, *_ = built
    out = land_into(_setup_failed_zip(results, tmp_path, session_hours=hours), fresh_repo, expect)
    assert out.status == "partial" and out.problems == [] and out.landed, out.problems
    assert json.loads((fresh_repo / "results/n21/LANDING.json").read_text())["failed_step"] == "setup"
    assert "no GPU recorded" in out.log_row and "setup" in out.log_row


@pytest.mark.parametrize("change, needle", [({"commit": "0" * 40}, "commit"), ({"prereg_sha256": "0" * 64}, "prereg"),
                                            ({"prereg_sha256": None}, "prereg"), ({"error": ""}, "error")])
def test_a_setup_failure_still_needs_its_provenance(built, fresh_repo, tmp_path, change, needle):
    results, expect, *_ = built
    out = land_into(_setup_failed_zip(results, tmp_path, **change), fresh_repo, expect)
    assert not out.landed and any(needle in p for p in out.problems), out.problems


def test_a_smoke_failure_lands_partial_with_the_smoke_report_as_its_evidence(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    work = tmp_path / "smoke-failed"
    work.mkdir()
    for rel in ("session.json", "pip-freeze.txt", "pip-freeze-vllm.txt"):
        shutil.copy(results / rel, work / rel)
    edit_json(work / "session.json", failed_step="vllm-smoke", error="RuntimeError: step vllm-smoke failed (exit 1)")
    bad = {**SMOKE, "random": SMOKE["base"], "problems": ["the random adapter changed no output"]}
    (work / "smoke.json").write_text(json.dumps(bad))
    out = land_into(zip_tree(work, tmp_path / "s.zip"), fresh_repo, expect)
    assert out.status == "partial" and out.landed and out.problems == [], out.problems
    assert any("random adapter" in n for n in out.notes), out.notes
    assert json.loads((fresh_repo / "results/n21/smoke.json").read_text()) == bad
    assert json.loads((fresh_repo / "results/n21/LANDING.json").read_text())["smoke"] == "failed"


@pytest.mark.parametrize("step", ["prep", "train-run-a", "generate"])
def test_a_run_that_failed_after_its_smoke_must_carry_a_passing_smoke_report(built, fresh_repo, tmp_path, step):
    results, expect, *_ = built
    work = tree_copy(results, tmp_path / "p")
    edit_json(work / "session.json", failed_step=step, error="boom")
    (work / "smoke.json").unlink()
    out = land_into(zip_tree(work, tmp_path / "a.zip"), fresh_repo, expect)
    assert not out.landed and any("missing smoke.json" in p for p in out.problems), out.problems
    (work / "smoke.json").write_text(json.dumps({**SMOKE, "zero": ["x", "y", "z", "w"]}))
    out = land_into(zip_tree(work, tmp_path / "b.zip"), fresh_repo, expect)
    assert not out.landed and any("zero adapter" in p for p in out.problems), out.problems


@pytest.mark.parametrize("change, needle", [
    ({"provider": "colab"}, "provider"), ({"commit": "0" * 40}, "commit"), ({"tag": "other"}, "tag"),
    ({"failed_step": "coffee"}, "failed_step"), ({"error": ""}, "error"), ({"error": None}, "error"),
    ({"error": "  "}, "error")])
def test_a_partial_run_still_needs_honest_provenance(built, fresh_repo, tmp_path, change, needle):
    results, expect, *_ = built
    out = land_into(_partial_zip(results, tmp_path, **change), fresh_repo, expect)
    assert not out.landed and any(needle in p for p in out.problems), out.problems
    assert not (fresh_repo / "results" / "n21").exists()


def test_a_partial_run_with_a_malformed_adapter_hash_is_still_refused(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    work = tree_copy(results, tmp_path / "p2")
    shutil.rmtree(work / "eval")
    for rel in ("summary.json", "promotion.json", "repeatability.json", "quality.jsonl", "gold.json"):
        (work / rel).unlink()
    edit_json(work / "session.json", failed_step="generate", error="step generate failed")
    edit_json(work / "runs/run-a/train_summary.json", adapter_sha256="not-a-hash")
    out = land_into(zip_tree(work, tmp_path / "p2.zip"), fresh_repo, expect)
    assert not out.landed and any("adapter_sha256" in p for p in out.problems)


# ---------- never overwrite ----------


def test_an_existing_run_is_never_overwritten(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    zp = zip_tree(results, tmp_path / "z.zip")
    assert land_into(zp, fresh_repo, expect).landed
    before = {p.relative_to(fresh_repo): p.read_bytes() for p in (fresh_repo / "results/n21").rglob("*") if p.is_file()}
    again = land_into(zp, fresh_repo, expect)
    assert not again.landed and any("already" in p and "n21" in p for p in again.problems)
    assert {p.relative_to(fresh_repo): p.read_bytes() for p in (fresh_repo / "results/n21").rglob("*") if p.is_file()} == before
    # A partial never replaces a full run either, nor the other way round.
    assert not land_into(_partial_zip(results, tmp_path), fresh_repo, expect).landed
    assert not [p for p in (fresh_repo / "results").iterdir() if p.name.startswith(".n21")], "no staging folder left"


def test_any_content_in_results_n21_blocks_landing_but_an_empty_folder_does_not(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    zp = zip_tree(results, tmp_path / "z.zip")
    (fresh_repo / "results/n21").mkdir()
    (fresh_repo / "results/n21/notes.txt").write_text("hand-made")
    assert not land_into(zp, fresh_repo, expect).landed
    assert (fresh_repo / "results/n21/notes.txt").read_text() == "hand-made"
    (fresh_repo / "results/n21/notes.txt").unlink()
    assert land_into(zp, fresh_repo, expect).landed


def test_a_symlink_at_results_n21_is_refused(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    (tmp_path / "elsewhere").mkdir()
    (fresh_repo / "results/n21").symlink_to(tmp_path / "elsewhere")
    out = land_into(zip_tree(results, tmp_path / "z.zip"), fresh_repo, expect)
    assert not out.landed and any("already exists as a symlink" in p for p in out.problems) and list((tmp_path / "elsewhere").iterdir()) == []


# ---------- the zip is untrusted ----------

TRAVERSAL = [("n21/../evil.json", "`..`"), ("../evil.json", "`..`"), ("/etc/evil.json", "an absolute path"),
             ("n21/runs/../../evil.json", "`..`"), ("n21/runs/run-a/../../../evil.json", "`..`"),
             ("n21\\..\\evil.json", "backslash"), ("C:/evil.json", "an absolute path"), ("c:evil.json", "an absolute path"),
             ("n21//evil.json", "empty path part"), ("n21/./summary.json", "`.`")]


@pytest.mark.parametrize("name, reason", TRAVERSAL)
def test_absolute_and_dotdot_paths_are_refused_for_that_reason_and_nothing_is_written(built, fresh_repo, tmp_path,
                                                                                      name, reason):
    """The reason is asserted, not just a refusal: the layout check would refuse most of these names anyway, so
    only the reason shows the path guard itself works."""
    results, expect, *_ = built
    zp = zip_tree(results, tmp_path / "z.zip", extra=[(name, b"{}")])
    out = land_into(zp, fresh_repo, expect)
    assert not out.landed and any(repr(name) in p and reason in p for p in out.problems), out.problems
    assert not (fresh_repo / "results" / "n21").exists()
    assert not (tmp_path / "evil.json").exists() and not (tmp_path.parent / "evil.json").exists()
    assert not Path("/etc/evil.json").exists()


def test_a_symlink_in_the_zip_is_refused(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    with zipfile.ZipFile(tmp_path / "z.zip", "w") as z:
        for p in sorted(results.rglob("*")):
            if p.is_file() and p.name != "pip-freeze.txt":
                z.writestr(f"n21/{p.relative_to(results).as_posix()}", p.read_bytes())
        z.writestr(symlink_entry("n21/pip-freeze.txt", "/etc/passwd"), "/etc/passwd")
    out = land_into(tmp_path / "z.zip", fresh_repo, expect)
    assert not out.landed and any("symlink" in p and "pip-freeze.txt" in p for p in out.problems), out.problems
    assert not (fresh_repo / "results" / "n21").exists()


def test_special_file_types_are_refused(built, fresh_repo, tmp_path):
    _results, expect, *_ = built
    info = zipfile.ZipInfo("n21/pipe")
    info.create_system = 3
    info.external_attr = (stat.S_IFIFO | 0o644) << 16
    out = land_into(zip_of([(info, b"")], tmp_path / "z.zip"), fresh_repo, expect)
    assert not out.landed and any("not a regular file" in p for p in out.problems), out.problems


WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".onnx", ".h5")


def test_the_weight_suffix_list_matches_the_bundle_guard():
    assert set(WEIGHT_SUFFIXES) == set(guards.WEIGHT_SUFFIXES)


@pytest.mark.parametrize("suffix", WEIGHT_SUFFIXES + tuple(s.upper() for s in WEIGHT_SUFFIXES))
@pytest.mark.parametrize("where", ["runs/run-a/adapter/adapter_model", "model"])
def test_model_or_adapter_weights_in_the_zip_are_refused(built, fresh_repo, tmp_path, suffix, where):
    results, expect, *_ = built
    name = f"n21/{where}{suffix}"
    out = land_into(zip_tree(results, tmp_path / "z.zip", extra=[(name, b"\x00" * 16)]), fresh_repo, expect)
    assert not out.landed and any("weight" in p and name in p for p in out.problems), out.problems
    assert not (fresh_repo / "results" / "n21").exists(), "nothing lands from a zip with weights in it"


def test_weights_hide_neither_behind_a_directory_name_nor_a_nested_archive(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    extra = [("n21/adapters.zip", b"PK"), ("n21/model.safetensors/", b""), ("n21/x/adapter_model.safetensors.index.json", b"{}")]
    out = land_into(zip_tree(results, tmp_path / "z.zip", extra=extra), fresh_repo, expect)
    assert not out.landed
    for needle in ("adapters.zip", "model.safetensors/", "adapter_model.safetensors.index.json"):
        assert any(needle in p for p in out.problems), (needle, out.problems)
    assert any("model.safetensors/" in p and "weights" in p for p in out.problems), "a folder named like weights"


def test_oversize_content_is_refused(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    big = b"0" * 300_000
    zp = zip_tree(results, tmp_path / "z.zip", extra=[("n21/eval/base/generations.jsonl.big", big)])
    # one file over the per-file cap, with the real caps scaled down so the fixture stays small
    limits = land.Limits(max_file_bytes=200_000, max_total_bytes=10_000_000, max_entries=500, max_zip_bytes=10_000_000)
    out = land_into(zp, fresh_repo, expect, limits=limits)
    assert not out.landed and any("larger than" in p and "generations.jsonl.big" in p for p in out.problems), out.problems
    total = zip_tree(results, tmp_path / "t.zip")
    out = land_into(total, fresh_repo, expect, limits=land.Limits(max_total_bytes=1_000, max_file_bytes=10_000_000,
                                                                   max_entries=500, max_zip_bytes=10_000_000))
    assert not out.landed and any("total" in p for p in out.problems), out.problems
    out = land_into(total, fresh_repo, expect, limits=land.Limits(max_entries=5, max_file_bytes=10_000_000,
                                                                   max_total_bytes=10_000_000, max_zip_bytes=10_000_000))
    assert not out.landed and any("entries" in p for p in out.problems), out.problems
    out = land_into(total, fresh_repo, expect, limits=land.Limits(max_zip_bytes=100, max_file_bytes=10_000_000,
                                                                   max_total_bytes=10_000_000, max_entries=500))
    assert not out.landed and any("zip file" in p for p in out.problems), out.problems
    assert not (fresh_repo / "results" / "n21").exists()


def test_the_real_limits_leave_room_for_a_real_run_and_not_for_a_bomb():
    lim = land.DEFAULT_LIMITS
    assert 50 * 2**20 <= lim.max_total_bytes <= 1024 * 2**20 and lim.max_file_bytes <= lim.max_total_bytes
    assert 50 <= lim.max_entries <= 1000 and lim.max_zip_bytes <= 1024 * 2**20


def test_a_compression_bomb_is_refused_before_anything_is_extracted(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    zp = zip_tree(results, tmp_path / "z.zip", extra=[("n21/eval/base/zeros.txt", b"\x00" * 50_000_000)])
    assert zp.stat().st_size < 200_000, "the fixture itself is small"
    out = land_into(zp, fresh_repo, expect, limits=land.Limits(max_file_bytes=1_000_000))
    assert not out.landed and any("larger than" in p for p in out.problems), out.problems


@pytest.mark.parametrize("entries, needle", [
    ([("summary.json", b"{}")], "top-level"),                                    # no n21/ folder
    ([("other/summary.json", b"{}")], "top-level"),                              # another top-level folder
    ([("n21/summary.json", b"{}"), ("extra/summary.json", b"{}")], "top-level"),  # a second top-level folder
    ([("N21/summary.json", b"{}")], "top-level"),                                # not the exact name
    ([("n21/run.sh", b"#!/bin/sh\nrm -rf /")], "unexpected"),
    ([("n21/runs/run-a/hook.py", b"print(1)")], "unexpected"),
    ([("n21/runs/run-c/train_summary.json", b"{}")], "unexpected"),
    ([("n21/eval/other/scores.json", b"{}")], "unexpected"),
    ([("n21/json.py", b"raise SystemExit")], "unexpected"),
    ([("n21/sitecustomize.py", b"raise SystemExit")], "unexpected"),
    ([("n21/conftest.py", b"raise SystemExit")], "unexpected"),
    ([("n21/evil.pyc", b"\x00")], "unexpected"),
    ([("n21/eval/base/deep/er/summary.json", b"{}")], "unexpected"),
    ([("n21/runs", b"{}")], "unexpected"),                      # a file where a folder belongs
    ([("n21/eval", b"{}")], "unexpected"),
    ([("n21/runs/run-a", b"{}")], "unexpected"),
    ([("n21/eval/base", b"{}")], "unexpected"),
    ([("n21/summary.json/", b"")], "unexpected"),               # a folder where a file belongs
    ([("n21/eval/gpu_samples.jsonl/", b"")], "unexpected"),
    ([("n21/runs/run-a/train_summary.json/", b"")], "unexpected"),
    ([("n21/runs/other/", b"")], "unexpected"),
    ([("n21/eval/other/", b"")], "unexpected"),
    ([("n21/other/", b"")], "unexpected"),
    ([("n21/runs/run-a/deeper/", b"")], "unexpected"),
    ([("n21/eval/gpu_samples.jsonl", b"{}"), ("n21/runs/run-c/gpu_samples.jsonl", b"{}")], "unexpected"),
    ([("n21/summary.json", b"{}"), ("n21/Summary.json", b"{}")], "duplicate"),
    ([("n21/summary.json", b"{}"), ("n21/summary.json", b"{}")], "duplicate"),
    ([("n21/runs/", b""), ("n21/runs", b"x")], "duplicate"),                  # a folder and a file of one name
    ([("n21/other/run-a/train_summary.json", b"{}")], "unexpected"),
    ([("n21/runs/base/train_summary.json", b"{}")], "unexpected"),             # a run folder named like a pass
    ([("n21/runs/base-chat/gpu_samples.jsonl", b"{}")], "unexpected"),
    ([("n21/eval/run-c/scores.json", b"{}")], "unexpected"),
    ([], "no files"),
    ([("n21/", b""), ("n21/runs/", b"")], "no files"),
])
def test_an_unexpected_layout_is_refused(built, fresh_repo, tmp_path, entries, needle):
    _results, expect, *_ = built
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zipfile warns about the duplicate names this test builds on purpose
        zp = zip_of(entries, tmp_path / "z.zip")
    out = land_into(zp, fresh_repo, expect)
    assert not out.landed and any(needle in p for p in out.problems), out.problems
    assert not (fresh_repo / "results" / "n21").exists()


def test_a_zip_that_is_not_a_zip_or_is_encrypted_or_corrupt_is_refused(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    (tmp_path / "a.zip").write_bytes(b"this is not a zip")
    assert not land_into(tmp_path / "a.zip", fresh_repo, expect).landed
    out = land_into(tmp_path / "missing.zip", fresh_repo, expect)
    assert not out.landed and any("is not a file" in p for p in out.problems), out.problems
    out = land_into(tmp_path, fresh_repo, expect)
    assert not out.landed and any("is not a file" in p for p in out.problems), "a directory is not a zip"
    (tmp_path / "locked.zip").write_bytes(b"PK")
    (tmp_path / "locked.zip").chmod(0)
    out = land_into(tmp_path / "locked.zip", fresh_repo, expect)
    (tmp_path / "locked.zip").chmod(0o600)
    assert not out.landed and any("not a readable zip" in p for p in out.problems), out.problems
    good = zip_tree(results, tmp_path / "g.zip")
    raw = bytearray(good.read_bytes())
    i = raw.index(b"PK\x01\x02")
    raw[i + 8] |= 1  # general purpose flag bit 0: encrypted
    (tmp_path / "enc.zip").write_bytes(raw)
    out = land_into(tmp_path / "enc.zip", fresh_repo, expect)
    assert not out.landed and any(p.startswith("'n21/") and "is encrypted" in p for p in out.problems), out.problems
    raw = bytearray(good.read_bytes())
    j = raw.index(b"n21/summary.json") + 40
    raw[j:j + 4] = b"XXXX"  # corrupt stored bytes: the CRC no longer matches
    (tmp_path / "bad.zip").write_bytes(raw)
    out = land_into(tmp_path / "bad.zip", fresh_repo, expect)
    assert not out.landed and out.problems
    assert not (fresh_repo / "results" / "n21").exists()


def test_every_structural_problem_is_listed_not_just_the_first(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    extra = [("n21/../evil.json", b"{}"), ("n21/model.safetensors", b"x"), ("n21/run.sh", b"x"),
             (symlink_entry("n21/link.json", "/etc/passwd"), b"/etc/passwd")]
    out = land_into(zip_tree(results, tmp_path / "z.zip", extra=extra), fresh_repo, expect)
    kinds = [k for k in ("evil.json", "model.safetensors", "run.sh", "link.json") if any(k in p for p in out.problems)]
    assert kinds == ["evil.json", "model.safetensors", "run.sh", "link.json"], out.problems


def test_extraction_goes_to_a_fresh_temp_folder_and_nothing_from_it_is_run(built, fresh_repo, tmp_path, monkeypatch):
    results, expect, *_ = built
    scratch = tmp_path / "tmproot"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    seen = {}
    real = land.validate

    def spy(root, *a, **kw):
        seen["root"] = Path(root)
        seen["files"] = sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file())
        seen["modes"] = {stat.S_IMODE(p.stat().st_mode) for p in Path(root).rglob("*") if p.is_file()}
        seen["symlinks"] = [p for p in Path(root).rglob("*") if p.is_symlink()]
        return real(root, *a, **kw)

    monkeypatch.setattr(land, "validate", spy)
    cwd, path = os.getcwd(), list(sys.path)
    before = set(sys.modules)
    out = land_into(zip_tree(results, tmp_path / "z.zip"), fresh_repo, expect)
    assert out.landed
    assert seen["root"].name == "n21" and seen["root"].parent.parent == scratch, "a fresh folder under the temp dir"
    assert seen["root"].parent.name.startswith("t2s-land-")
    assert seen["files"] == sorted(p.relative_to(results).as_posix() for p in results.rglob("*") if p.is_file())
    assert all(not m & 0o111 for m in seen["modes"]), "nothing extracted is executable"
    assert not seen["symlinks"]
    assert list(scratch.iterdir()) == [], "the temp folder is removed afterwards"
    assert os.getcwd() == cwd and sys.path == path and not {m for m in set(sys.modules) - before if m.startswith("n21")}


def test_the_temp_folder_is_removed_when_a_zip_is_refused_too(built, fresh_repo, tmp_path, monkeypatch):
    results, expect, *_ = built
    scratch = tmp_path / "tmproot"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    land_into(zip_tree(results, tmp_path / "z.zip", extra=[("n21/model.bin", b"x")]), fresh_repo, expect)
    land_into(zip_tree(results, tmp_path / "y.zip", drop=("summary.json",)), fresh_repo, expect)
    assert list(scratch.iterdir()) == []


# ---------- validation against the contract: every problem is listed ----------


def _session(**c):
    return lambda w: edit_json(w / "session.json", **c)


def _ts(which="run-a", **c):
    return lambda w: edit_json(w / "runs" / which / "train_summary.json", **c)


def _summary(**c):
    return lambda w: edit_json(w / "summary.json", **c)


def _registry(sql, *args):
    def f(w):
        con = sqlite3.connect(w / "registry.sqlite")
        with con:
            con.execute("DROP TRIGGER IF EXISTS train_runs_no_update")
            con.execute(sql, args)
        con.close()
    return f


def _unlink(rel):
    return lambda w: (w / rel).unlink()


def _bad_gpu(line):
    return _session(gpus=[line])


def _respace(path: Path, step: float, keep: int | None = None):
    rows = [json.loads(ln) for ln in path.read_text().splitlines()][:keep]
    for i, r in enumerate(rows):
        r["t_s"] = i * step
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


MUTATIONS = {
    "provider": (_session(provider="colab"), "provider"),
    "tag": (_session(tag="t2s-n21-v0"), "session tag"),
    "commit": (_session(commit="1" * 40), "session commit"),
    "commit-missing": (_session(commit=KeyError), "session commit"),
    "session-prereg": (_session(prereg_sha256="0" * 64), "session prereg_sha256"),
    "session-prereg-missing": (_session(prereg_sha256=KeyError), "session prereg_sha256"),
    "summary-prereg": (_summary(prereg_sha256="0" * 64), "summary prereg_sha256"),
    "ts-projected-probe": (_ts(projected_s_at_probe=None), "projected_s_at_probe"),
    "ts-projected-recheck": (_ts(projected_s_at_recheck=0), "projected_s_at_recheck"),
    "hours-negative": (_session(session_hours=-0.5), "session_hours"),
    "smoke-missing": (_unlink("smoke.json"), "missing smoke.json"),
    "smoke-bad": (lambda w: (w / "smoke.json").write_text(json.dumps({**SMOKE, "random": SMOKE["base"]})),
                  "random adapter"),
    "failed-step-key": (_session(failed_step=KeyError), "failed_step"),
    "gpu-not-t4": (_bad_gpu("Tesla P100-PCIE-16GB, 535.129.03, 16384 MiB"), "T4"),
    "gpu-no-driver": (_bad_gpu("Tesla T4"), "driver"),
    "gpu-bad-driver": (_bad_gpu("Tesla T4, not-a-version, 15360 MiB"), "driver"),
    "gpu-empty": (_session(gpus=[]), "missing or not a list"),
    "gpu-not-list": (_session(gpus="Tesla T4"), "missing or not a list"),
    "gpu-not-str": (_session(gpus=[123]), "missing or not a list"),
    "gpu-no-name": (_bad_gpu(", 535.129.03, 15360 MiB"), "no name and driver"),
    "driver-cuda": (_session(driver_cuda="12.2"), "driver_cuda"),
    "hours-huge": (_session(session_hours=100), "session_hours"),
    "hours-missing": (_session(session_hours=KeyError), "session_hours"),
    "finished-at": (_session(finished_at="yesterday"), "finished_at"),
    "engine": (_session(engine="trl"), "session engine"),
    "vllm": (_session(vllm=""), "vllm"),
    "sqlite": (_session(sqlite=""), "sqlite"),
    "kernel-packages": (_session(kernel_packages={"torch": "2.8.0"}), "kernel_packages"),
    "kernel-no-torch": (_session(kernel_packages={"transformers": "4.57.1", "peft": "0.17.1"}), "kernel_packages"),
    "kernel-no-transformers": (_session(kernel_packages={"torch": "2.8.0", "peft": "0.17.1"}), "kernel_packages"),
    "kernel-no-peft": (_session(kernel_packages={"torch": "2.8.0", "transformers": "4.57.1"}), "kernel_packages"),
    "kernel-not-dict": (_session(kernel_packages="torch transformers peft"), "kernel_packages"),
    "steps-min": (_session(steps_min={}), "steps_min"),
    "steps-min-text": (_session(steps_min={"setup": "9 min"}), "steps_min"),
    "steps-min-not-dict": (_session(steps_min="setup 9"), "steps_min"),
    "error-set": (_session(error="boom"), "error"),
    "simulated": (_summary(simulated=True), "summary simulated is"),
    "data-hash": (_summary(data_hash="0" * 64), "data_hash"),
    "n-eval": (_summary(n_eval=8), "n_eval"),
    "git-sha-other": (_summary(git_sha="2" * 40), "summary git_sha"),
    "git-sha-dirty": (lambda w: edit_json(w / "summary.json", git_sha=json.loads((w / "session.json").read_text())["commit"] + "-dirty"),
                      "summary git_sha"),
    "git-sha-unknown": (_summary(git_sha="unknown"), "summary git_sha"),
    "model": (_summary(model="Qwen/Other"), "summary model"),
    "model-revision": (_summary(model_revision="b" * 40), "model_revision"),
    "config-hash": (_summary(config_hash="c" * 64), "config_hash"),
    "labels": (_summary(labels=["base"]), "labels"),
    "registry-git-sha": (_registry("UPDATE train_runs SET git_sha = ?", "3" * 40), "registry git_sha"),
    "adapter-hash-format": (_ts(adapter_sha256="XYZ"), "not a sha256"),
    "adapter-hash-short": (_ts(adapter_sha256="abc123"), "not a sha256"),
    "adapter-hash-upper": (_ts(adapter_sha256="A" * 64), "not a sha256"),
    "adapter-hash-int": (_ts(adapter_sha256=123), "not a sha256"),
    "adapter-hash-vs-meta": (_ts(adapter_sha256="d" * 64), "adapter"),
    "ts-gpu": (_ts(gpu_name="cpu"), "gpu_name"),
    "ts-fp16": (_ts(fp16=False), "fp16"),
    "ts-attn": (_ts(attn_implementation="eager"), "attn_implementation"),
    "ts-steps": (_ts(steps=2), "train_summary run-a steps"),
    "ts-peak": (_ts(peak_mem_alloc_mb=0), "peak_mem_alloc_mb"),
    "ts-peak-none": (_ts(peak_mem_alloc_mb=None), "peak_mem_alloc_mb"),
    "ts-samples": (_ts(gpu_samples=0), "gpu_samples"),
    "ts-wall": (_ts(wall_s=0), "wall_s"),
    "ts-wall-bool": (_ts(wall_s=True), "train_summary run-a wall_s"),
    "ts-wall-inf": (lambda w: (w / "runs/run-a/train_summary.json").write_text(
        re.sub(r'"wall_s": [^,\n]+', '"wall_s": 1e999', (w / "runs/run-a/train_summary.json").read_text())),
        "train_summary run-a wall_s"),
    "ts-tokens": (_ts(tokens_per_s=None), "tokens_per_s"),
    "ts-simulated": (_ts(simulated=True), "train_summary run-a simulated"),
    "ts-data-hash": (_ts(data_hash="0" * 64), "data_hash"),
    "ts-model": (_ts(model="Qwen/Other"), "model"),
    "ts-label": (_ts(label="run-b"), "label"),
    "meta-model": (lambda w: edit_json(w / "eval/base/meta.json", model="Qwen/Other"), "meta"),
    "meta-n": (lambda w: edit_json(w / "eval/run-a/meta.json", n=3), "meta"),
    "meta-engine": (lambda w: edit_json(w / "eval/run-b/meta.json", engine="vllm"), "engine"),
    "meta-base-adapter": (lambda w: edit_json(w / "eval/base/meta.json", adapter_sha256="e" * 64), "adapter"),
    "meta-simulated": (lambda w: edit_json(w / "eval/base-chat/meta.json", simulated=True), "simulated"),
    "ts-revision": (_ts(model_revision="b" * 40), "model_revision"),
    "ts-config-hash": (_ts(config_hash="c" * 64), "config_hash"),
    "ts-reserved": (_ts(peak_mem_reserved_mb=None), "peak_mem_reserved_mb"),
    "ts-label-tps": (_ts(label_tokens_per_s=0), "label_tokens_per_s"),
    "ts-samples-ps": (_ts(samples_per_s=None), "samples_per_s"),
    "ts-steady": (_ts(steady_tokens_per_s=None), "steady_tokens_per_s"),
    "ts-counts": (_ts(tokens_per_s_counts="label tokens"), "tokens_per_s_counts"),
    "gold-over-1s": (lambda w: edit_json(w / "gold.json", over_1s=None), "over_1s"),
    "samples-slow": (lambda w: _respace(w / "runs/run-a/gpu_samples.jsonl", 10.0), "about 1 Hz"),
    "samples-fast": (lambda w: _respace(w / "runs/run-b/gpu_samples.jsonl", 0.05), "about 1 Hz"),
    "eval-samples-slow": (lambda w: _respace(w / "eval/gpu_samples.jsonl", 30.0), "about 1 Hz"),
    "samples-one": (lambda w: _respace(w / "eval/gpu_samples.jsonl", 1.0, keep=1), "about 1 Hz"),
    "ts-versions": (_ts(versions={}), "versions"),
    "ts-size": (_ts(adapter_size_mb=0), "adapter_size_mb"),
    "meta-label": (lambda w: edit_json(w / "eval/run-b/meta.json", label="run-a"), "label"),
    "meta-revision": (lambda w: edit_json(w / "eval/base/meta.json", model_revision="b" * 40), "model_revision"),
    "meta-engine-version": (lambda w: edit_json(w / "eval/base/meta.json", engine_version=""), "engine_version"),
    "summary-runs": (_summary(runs={"run-a": "x"}), "summary runs"),
    "summary-scores": (_summary(scores={"base": {}}), "summary scores"),
    "gold-excluded": (lambda w: edit_json(w / "gold.json", n_excluded=2), "gold.json excluded"),
    "gold-sqlite": (lambda w: edit_json(w / "gold.json", sqlite_version=""), "sqlite_version"),
    **{f"gold-{k}": ((lambda w, k=k: edit_json(w / "gold.json", timing_ms={
        **json.loads((w / "gold.json").read_text())["timing_ms"], k: None})), "timing_ms")
       for k in ("mean", "p50", "p90", "p99", "max")},
    "eval-samples-missing": (_unlink("eval/gpu_samples.jsonl"), "missing eval/gpu_samples.jsonl"),
    "eval-samples-not-rows": (lambda w: (w / "eval/gpu_samples.jsonl").write_text("1\n2\n"), "GPU_SAMPLES"),
    "eval-samples-empty": (lambda w: (w / "eval/gpu_samples.jsonl").write_text(""), "no GPU samples"),
    "eval-samples-columns": (lambda w: (w / "eval/gpu_samples.jsonl").write_text('{"run_id": "n21-eval", "t_s": 1}\n'), "GPU_SAMPLES"),
    "eval-samples-run-id": (lambda w: (w / "eval/gpu_samples.jsonl").write_text(
        (w / "eval/gpu_samples.jsonl").read_text().replace("n21-eval", "other")), "GPU_SAMPLES"),
    "gold-n": (lambda w: edit_json(w / "gold.json", n=6), "gold.json"),
    "gold-excluded-list": (lambda w: edit_json(w / "gold.json", excluded=["x"], n_excluded=1), "gold.json excluded"),
    "gold-timing-not-dict": (lambda w: edit_json(w / "gold.json", timing_ms="fast"), "gold.json timing_ms lacks"),
    "gold-over-1s-bool": (lambda w: edit_json(w / "gold.json", over_1s=True), "over_1s"),
    "gold-timing": (lambda w: edit_json(w / "gold.json", timing_ms={"n": 7}), "gold.json"),
    "missing-scores": (_unlink("eval/run-b/scores.json"), "missing eval/run-b/scores.json"),
    "missing-session": (_unlink("session.json"), "session.json"),
    "missing-freeze": (_unlink("pip-freeze.txt"), "pip-freeze.txt"),
    "empty-freeze": (lambda w: (w / "pip-freeze.txt").write_text(""), "pip-freeze.txt"),
    "nan-loss": (lambda w: (w / "runs/run-a/train_metrics.jsonl").write_text(
        (w / "runs/run-a/train_metrics.jsonl").read_text().replace('"loss": ', '"loss": NaN, "x": ', 1)), "NaN"),
    "infinity": (lambda w: (w / "summary.json").write_text(
        (w / "summary.json").read_text().replace('"n_eval": 7', '"n_eval": Infinity')), "Infinity"),
    "not-json": (lambda w: (w / "promotion.json").write_text("{nope"), "promotion.json"),
    "tampered-flag": (lambda w: (w / "eval/run-a/predictions.jsonl").write_text(
        (w / "eval/run-a/predictions.jsonl").read_text().replace('"correct": true', '"correct": false', 1)
        .replace('"correct": false', '"correct": true', 1)), "check_results"),
    "tampered-score": (lambda w: edit_json(w / "eval/base/scores.json", exec_acc=99.0), "check_results"),
}


@pytest.mark.parametrize("key", sorted(MUTATIONS))
def test_each_broken_field_or_file_is_reported_and_refused(built, fresh_repo, tmp_path, key):
    results, expect, *_ = built
    mutate, needle = MUTATIONS[key]
    work = tree_copy(results, tmp_path / "w")
    mutate(work)
    if key == "tampered-flag":  # flip exactly one correct flag so the scores no longer follow
        preds = [json.loads(ln) for ln in (work / "eval/run-a/predictions.jsonl").read_text().splitlines()]
        preds[0]["correct"] = not preds[0]["correct"]
        (work / "eval/run-a/predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
    out = land_into(zip_tree(work, tmp_path / "z.zip"), fresh_repo, expect)
    assert out.status == "full" and not out.landed and any(needle in p for p in out.problems), (key, out.problems)
    assert not (fresh_repo / "results" / "n21").exists()


def test_all_problems_are_printed_not_only_the_first(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    work = tree_copy(results, tmp_path / "w")
    for key in ("provider", "gpu-not-t4", "n-eval", "ts-fp16", "missing-freeze", "gold-n"):
        MUTATIONS[key][0](work)
    out = land_into(zip_tree(work, tmp_path / "z.zip"), fresh_repo, expect)
    text = land.format_outcome(out)
    assert text.splitlines()[0].startswith("REFUSED") and "PASS" not in text
    for needle in ("provider", "T4", "n_eval", "fp16", "pip-freeze.txt", "gold.json"):
        assert needle in text, (needle, text)
    assert len(out.problems) >= 6


def test_the_prereg_must_be_the_one_the_tag_pinned(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    zp = zip_tree(results, tmp_path / "z.zip")
    out = land_into(zp, fresh_repo, replace(expect, prereg_now_sha256="f" * 64))
    assert not out.landed and any("prereg" in p for p in out.problems), out.problems
    out = land_into(zp, fresh_repo, replace(expect, prereg_now_sha256=None))
    assert not out.landed and any("prereg" in p for p in out.problems), out.problems


def test_excluded_gold_rows_over_one_percent_warn_without_blocking(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    work = tree_copy(results, tmp_path / "w")
    s = json.loads((work / "summary.json").read_text())
    assert s["n_excluded"] == 0
    assert not land.excluded_warnings(s)
    s["n_excluded"], s["n_eval"] = 36, 3579
    assert land.excluded_warnings(s), "36 of 3,579 is just over 1%"
    s["n_excluded"] = 35
    assert not land.excluded_warnings(s), "35 of 3,579 is under 1%"
    assert land.excluded_warnings({"n_eval": 100, "n_excluded": 1}), "exactly 1% fails the contract test too"
    assert not land.excluded_warnings({"n_eval": 100, "n_excluded": 0})
    assert not land.excluded_warnings({"n_eval": "x", "n_excluded": None})
    # inside a full validate it is a warning, never a problem on its own
    edit_json(work / "summary.json", n_excluded=1)
    out = land_into(zip_tree(work, tmp_path / "z.zip"), fresh_repo, expect)
    assert any("excluded" in w for w in out.warnings)


# ---------- the vLLM smoke results ----------


def _smoke(**c):
    s = copy.deepcopy(SMOKE)
    s.update(c)
    return s


@pytest.mark.parametrize("smoke, needle", [
    (_smoke(), None),
    (_smoke(zero=["SELECT 1;", "SELECT 2;", "SELECT 9;", "select 4;"]), "zero adapter"),
    (_smoke(random=["SELECT 1;", "SELECT 2;", "SELECT 3;", "select 4;"]), "random adapter"),
    (_smoke(problems=["base 0: empty"]), "problems"),
    (_smoke(n=3), "n"),
    (_smoke(base=["SELECT 1;", "SELECT 2;", "SELECT 3;"], zero=["SELECT 1;", "SELECT 2;", "SELECT 3;"],
            random=["x", "y", "z"]), "4 prompts"),
    (_smoke(base=["", "SELECT 2;", "SELECT 3;", "select 4;"], zero=["", "SELECT 2;", "SELECT 3;", "select 4;"]), "base 0"),
    (_smoke(base=["a", "b", "c", "d"], zero=["a", "b", "c", "d"]), "SELECT"),
    (_smoke(engine_version=""), "engine_version"),
    (_smoke(zero=KeyError), "zero"),
    (_smoke(base=[1, 2, 3, 4]), "malformed"),
    (_smoke(random=["SELECT 1;", None, "x", "y"]), "malformed"),
    (["not", "a", "dict"], "smoke"),
])
def test_smoke_results_are_rechecked_not_trusted(smoke, needle):
    if isinstance(smoke, dict):
        smoke = {k: v for k, v in smoke.items() if v is not KeyError}
    problems = land.smoke_problems(smoke)
    if needle is None:
        assert problems == []
    else:
        assert any(needle in p for p in problems), problems


def test_there_is_no_separate_smoke_file_any_more():
    """Review 2: the smoke report travels inside the zip; a second, unhashed input is not accepted."""
    with pytest.raises(TypeError):
        land.land(Path("z.zip"), ROOT, smoke_path=Path("s.json"))
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["land", "z.zip", "--require-smoke"])


# ---------- what the tool expects, from the repo at the tag ----------


def test_expectations_come_from_the_repo_and_the_tag(repo):
    e = land.expectations(repo, TAG)
    assert e.tag == TAG and e.tag_commit == _git(repo, "rev-list", "-n1", TAG) and len(e.tag_commit) == 40
    assert e.n_eval == 3579 and e.provider == "kaggle" and e.engine == "vllm"
    assert e.model == "Qwen/Qwen2.5-1.5B-Instruct" and e.model_revision == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert e.max_steps == 1000 and e.gpu_name == "T4"
    assert e.data_hash == json.loads((repo / "results/data/gretel_manifest.json").read_text())["data_hash"]
    assert e.prereg_sha256 == hashlib.sha256((repo / "docs/prereg.md").read_bytes()).hexdigest() == e.prereg_now_sha256
    assert len(e.config_hash) == 64
    assert e.prereg_commit == _git(repo, "rev-list", "-n1", TAG, "--", "docs/prereg.md") == e.tag_commit


def test_the_real_repo_matches_what_the_notebook_pins():
    nb = json.loads((ROOT / "notebooks/kaggle/n21_lora_1gpu.ipynb").read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert f'TAG = "{land.TAG}"' in src and land.TAG == TAG
    assert land.HELD_OUT_ROWS == 3579 == json.loads((ROOT / "results/data/gretel_manifest.json").read_text())["counts"]["eval"]


def test_the_tag_not_head_and_the_prereg_at_the_tag_not_the_committed_one_are_what_count(repo, tmp_path):
    other = tmp_path / "r"
    shutil.copytree(repo, other)
    before = land.expectations(other, TAG)
    (other / "docs/prereg.md").write_text((other / "docs/prereg.md").read_text() + "\nedited and committed after the tag\n")
    _git(other, "commit", "-q", "-am", "after the tag")
    after = land.expectations(other, TAG)
    assert after.tag_commit == before.tag_commit != _git(other, "rev-parse", "HEAD")
    assert after.prereg_sha256 == before.prereg_sha256 != after.prereg_now_sha256, "the tag's prereg, not HEAD's"
    head = _git(other, "rev-parse", "HEAD")
    assert after.prereg_commit == before.prereg_commit == before.tag_commit != head, "the prereg's last commit at the tag"


def test_a_missing_tag_or_a_prereg_edited_after_the_tag_is_caught(repo, tmp_path):
    other = tmp_path / "r"
    shutil.copytree(repo, other)
    with pytest.raises(land.Refused, match="tag"):
        land.expectations(other, "t2s-n21-v99")
    (other / "docs/prereg.md").write_text((other / "docs/prereg.md").read_text() + "\nedited after the run\n")
    e = land.expectations(other, TAG)
    assert e.prereg_sha256 != e.prereg_now_sha256
    (other / "docs/prereg.md").unlink()
    assert land.expectations(other, TAG).prereg_now_sha256 is None
    with pytest.raises(land.Refused, match="git"):
        land.expectations(tmp_path / "not-a-repo", TAG)


def test_a_machine_without_git_is_refused_not_crashed(repo, tmp_path, monkeypatch):
    (tmp_path / "nobin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "nobin"))
    with pytest.raises(land.Refused, match="git"):
        land.expectations(repo, TAG)


def test_a_manifest_that_is_not_3579_rows_is_refused(repo, tmp_path):
    other = tmp_path / "r"
    shutil.copytree(repo, other)
    m = json.loads((other / "results/data/gretel_manifest.json").read_text())
    m["counts"]["eval"] = 3578
    (other / "results/data/gretel_manifest.json").write_text(json.dumps(m))
    land.expectations(other, TAG)  # review 3: the working tree's manifest does not count, the tag's does
    _git(other, "commit", "-q", "-am", "a 3,578-row manifest")
    _git(other, "tag", "t2s-n21-short")
    with pytest.raises(land.Refused, match="3,?579"):
        land.expectations(other, "t2s-n21-short")


# ---------- the command ----------


def test_the_cli_prints_pass_and_the_next_commands(built, fresh_repo, tmp_path, monkeypatch, capsys):
    results, expect, *_ = built
    monkeypatch.setattr(land, "expectations", lambda repo_dir, tag: expect)
    zp = zip_tree(results, tmp_path / "n21_results.zip")
    assert cli.main(["land", str(zp), "--repo", str(fresh_repo)]) == 0
    text = capsys.readouterr().out
    assert text.splitlines()[0].startswith("PASS")
    assert "docs/compute-log.md" in text and "node_converge.py N2.1" in text and "git commit" in text
    assert "git push" not in text.replace("never pushes", "")
    assert (fresh_repo / "results/n21/summary.json").is_file()


def test_the_cli_exit_codes_and_refusal_output(built, fresh_repo, tmp_path, monkeypatch, capsys):
    results, expect, *_ = built
    monkeypatch.setattr(land, "expectations", lambda repo_dir, tag: expect)
    bad = zip_tree(results, tmp_path / "bad.zip", extra=[("n21/model.safetensors", b"x"), ("n21/../x", b"x")])
    assert cli.main(["land", str(bad), "--repo", str(fresh_repo)]) == 1
    text = capsys.readouterr().out
    assert text.splitlines()[0].startswith("REFUSED") and "model.safetensors" in text and "../x" in text
    assert cli.main(["land", str(_partial_zip(results, tmp_path)), "--repo", str(fresh_repo)]) == 2
    assert capsys.readouterr().out.splitlines()[0].startswith("PARTIAL")
    assert cli.main(["land", str(bad), "--repo", str(fresh_repo)]) == 1, "an existing run also refuses"
    assert "already" in capsys.readouterr().out


def test_the_cli_takes_the_tag_option_and_defaults_to_v3(built, fresh_repo, tmp_path, monkeypatch, capsys):
    results, expect, *_ = built
    seen = []
    monkeypatch.setattr(land, "expectations", lambda repo_dir, tag: seen.append(tag) or expect)
    zp = zip_tree(results, tmp_path / "z.zip")
    assert cli.main(["land", str(zp), "--repo", str(fresh_repo), "--tag", "t2s-n21-v4"]) == 0
    assert seen == ["t2s-n21-v4"] and (fresh_repo / "results/n21/smoke.json").is_file()
    assert "WARNING" not in capsys.readouterr().out
    shutil.rmtree(fresh_repo / "results/n21")
    assert cli.main(["land", str(zp), "--repo", str(fresh_repo)]) == 0 and seen[-1] == "t2s-n21-v3"


def test_a_refusal_inside_expectations_is_a_printed_refusal_not_a_traceback(built, fresh_repo, tmp_path, capsys):
    results, *_ = built
    _git(fresh_repo, "rm", "-q", "results/data/gretel_manifest.json")
    _git(fresh_repo, "commit", "-q", "-m", "no manifest")
    _git(fresh_repo, "tag", "t2s-n21-nomanifest")
    zp = zip_tree(results, tmp_path / "z.zip")
    assert cli.main(["land", str(zp), "--repo", str(fresh_repo), "--tag", "t2s-n21-nomanifest"]) == 1
    assert capsys.readouterr().out.startswith("REFUSED")


def test_make_land_runs_the_command_with_the_zip():
    mk = (ROOT / "Makefile").read_text()
    assert "\nland:" in mk and "python -m t2s land" in mk and "$(ZIP)" in mk and "SMOKE" not in mk
    out = subprocess.run(["make", "-n", "land", "ZIP=/x/n21_results.zip"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    assert "-m t2s land" in out and "/x/n21_results.zip" in out and "--smoke" not in out
    fail = subprocess.run(["make", "land"], cwd=ROOT, capture_output=True, text=True, check=False)  # stops before uv
    assert fail.returncode != 0 and "usage: make land ZIP=" in fail.stdout + fail.stderr


def test_landing_the_committed_notebook_layout_matches_what_bundle_writes(built):
    """The zip layout the tool accepts is the one `t2s bundle` writes (prefix n21/), and every file of a CPU run is
    inside the tool's allowed layout."""
    results, *_ = built
    names = guards.bundle(results, Path(tempfile.mkdtemp()) / "b.zip")
    assert names and all(n.startswith("n21/") for n in names)
    assert all(land.is_allowed(tuple(n.split("/")[1:])) for n in names), [n for n in names if not land.is_allowed(tuple(n.split("/")[1:]))]


# ---------- more guards: real zip flavours, hostile shapes, direct extraction ----------


def test_a_zip_written_by_t2s_bundle_lands_and_so_does_one_with_directory_entries(built, fresh_repo, tmp_path):
    """`t2s bundle` uses ZipFile.write, so its entries carry the regular-file type bits; a re-zipped folder also has
    directory entries. Both are the owner's real-world flavours."""
    results, expect, *_ = built
    guards.bundle(results, tmp_path / "bundle.zip")
    with zipfile.ZipFile(tmp_path / "bundle.zip") as z:
        assert all(stat.S_ISREG(i.external_attr >> 16) for i in z.infolist())
    out = land_into(tmp_path / "bundle.zip", fresh_repo, expect)
    assert out.landed and out.problems == [], out.problems
    other = tmp_path / "r2"
    shutil.copytree(fresh_repo, other)
    shutil.rmtree(other / "results" / "n21")
    base = tmp_path / "base"
    shutil.copytree(results.parent, base)  # base/n21/...
    subprocess.run(["zip", "-qr", str(tmp_path / "cli.zip"), "n21"], cwd=base, check=True)  # dirs + S_IFDIR + S_IFREG
    with zipfile.ZipFile(tmp_path / "cli.zip") as z:
        assert any(i.is_dir() for i in z.infolist()) and any(stat.S_ISDIR(i.external_attr >> 16) for i in z.infolist())
    out = land_into(tmp_path / "cli.zip", other, expect)
    assert out.landed and out.problems == [], out.problems


def test_extract_itself_refuses_paths_outside_and_duplicates(tmp_path):
    zp = tmp_path / "z.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zip_of([("n21/ok.json", b"{}"), ("n21/../escape.json", b"{}")], zp)
    dest = tmp_path / "d"
    dest.mkdir()
    with zipfile.ZipFile(zp) as z, pytest.raises(ValueError, match="outside"):
        land.extract(z, dest)
    assert not (tmp_path / "escape.json").exists()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zip_of([("n21/ok.json", b"{}"), ("n21/ok.json", b"{}")], zp)
    dest2 = tmp_path / "d2"
    dest2.mkdir()
    with zipfile.ZipFile(zp) as z, pytest.raises(FileExistsError):
        land.extract(z, dest2)


def test_a_regular_file_at_results_n21_is_refused(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    (fresh_repo / "results" / "n21").write_text("not a folder")
    out = land_into(zip_tree(results, tmp_path / "z.zip"), fresh_repo, expect)
    assert not out.landed and (fresh_repo / "results" / "n21").read_text() == "not a folder"


SHAPES = ["[]", "null", '"x"', "{}", "123", "[" * 200_000, '{"a": NaN}']
JSON_FILES = ["summary.json", "gold.json", "promotion.json", "repeatability.json", "quality.jsonl", "session.json",
              "runs/run-a/train_summary.json", "runs/run-b/train_metrics.jsonl", "runs/run-a/gpu_samples.jsonl",
              "eval/base/meta.json", "eval/run-a/generations.jsonl", "eval/run-b/predictions.jsonl", "eval/base-chat/scores.json",
              "eval/gpu_samples.jsonl", "smoke.json"]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rel", JSON_FILES)
def test_a_hostile_file_shape_is_a_problem_never_a_crash_or_a_landing(built, fresh_repo, tmp_path, rel, shape):
    results, expect, *_ = built
    work = tree_copy(results, tmp_path / "w")
    (work / rel).write_text(shape + "\n")
    out = land_into(zip_tree(work, tmp_path / "z.zip"), fresh_repo, expect)
    assert not out.landed and out.problems, (rel, shape)
    text = land.format_outcome(out)
    assert text.startswith("REFUSED") and not (fresh_repo / "results" / "n21").exists()


OBJECT_FILES = ["summary.json", "gold.json", "session.json", "runs/run-a/train_summary.json", "eval/base/meta.json"]


@pytest.mark.parametrize("shape", ["[]", "null", '"x"', "123"])
@pytest.mark.parametrize("rel", OBJECT_FILES)
def test_a_file_that_should_be_an_object_says_so(built, fresh_repo, tmp_path, rel, shape):
    results, expect, *_ = built
    work = tree_copy(results, tmp_path / "w")
    (work / rel).write_text(shape + "\n")
    out = land_into(zip_tree(work, tmp_path / "z.zip"), fresh_repo, expect)
    assert any(rel in p and "is not a JSON object" in p for p in out.problems), out.problems


def test_a_registry_that_is_not_a_database_is_a_problem(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    work = tree_copy(results, tmp_path / "w")
    (work / "registry.sqlite").write_bytes(b"this is not sqlite" * 100)
    out = land_into(zip_tree(work, tmp_path / "z.zip"), fresh_repo, expect)
    assert not out.landed and any("registry" in p or "check_results" in p for p in out.problems)


def test_a_missing_vllm_freeze_is_a_warning_and_a_failing_copy_leaves_nothing_behind(built, fresh_repo, tmp_path, monkeypatch):
    results, expect, *_ = built
    out = land_into(zip_tree(results, tmp_path / "a.zip", drop=("pip-freeze-vllm.txt",)), fresh_repo, expect)
    assert out.landed and any("pip-freeze-vllm.txt" in w for w in out.warnings)
    shutil.rmtree(fresh_repo / "results" / "n21")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(land.os, "rename", boom)
    out = land_into(zip_tree(results, tmp_path / "b.zip"), fresh_repo, expect)
    assert not out.landed and any("disk full" in p and "nothing was landed" in p for p in out.problems)
    assert not (fresh_repo / "results" / "n21").exists()
    assert not [p for p in (fresh_repo / "results").iterdir() if p.name.startswith(".n21")], "the staging folder is removed"


def test_a_repo_without_the_tests_gate_is_refused_before_anything_is_read(built, fresh_repo, tmp_path):
    results, expect, *_ = built
    (fresh_repo / "harness/gates.tsv").write_text("name\twhen\tcommand\nlint\tboth\tuv run ruff check .\n")
    out = land_into(zip_tree(results, tmp_path / "z.zip"), fresh_repo, expect)
    assert not out.landed and any("tests" in p and "gates.tsv" in p for p in out.problems)
    (fresh_repo / "harness/gates.tsv").unlink()
    assert not land_into(zip_tree(results, tmp_path / "y.zip"), fresh_repo, expect).landed


# ---------- Kaggle attempt 1 and pre-run review 3 (tag t2s-n21-v3) ----------

ORDER = ("setup", "vllm-smoke", "prep", "train-run-a", "train-run-b", "generate", "score", "package")
# Which notebook step writes each file of results/n21 (the session cell writes session.json and the freezes always).
WRITTEN_BY = {
    "smoke.json": "vllm-smoke",
    "registry.sqlite": "train-run-a",
    "runs/run-a/train_summary.json": "train-run-a", "runs/run-a/train_metrics.jsonl": "train-run-a",
    "runs/run-a/gpu_samples.jsonl": "train-run-a",
    "runs/run-b/train_summary.json": "train-run-b", "runs/run-b/train_metrics.jsonl": "train-run-b",
    "runs/run-b/gpu_samples.jsonl": "train-run-b",
    # N3.1: `t2s train` also writes the tokens each step consumed (land.OPTIONAL_RUN_FILES; N2.1's own run did not)
    "runs/run-a/step_tokens.jsonl": "train-run-a", "runs/run-b/step_tokens.jsonl": "train-run-b",
    "eval/gpu_samples.jsonl": "generate",
    **{f"eval/{lab}/{f}": "generate" for lab in baseline.LABELS for f in ("generations.jsonl", "meta.json")},
    **{f"eval/{lab}/{f}": "score" for lab in baseline.LABELS for f in ("predictions.jsonl", "scores.json")},
    **{f: "score" for f in ("summary.json", "gold.json", "promotion.json", "repeatability.json", "quality.jsonl")},
}
ALWAYS = ("session.json", "pip-freeze.txt", "pip-freeze-vllm.txt")


def _stopped_at(results: Path, tmp: Path, step: str, keep_later: str | None = None) -> Path:
    """The full run's files as a run that stopped at `step` leaves them: nothing a later step writes (except
    `keep_later`), session.json saying so."""
    work = tree_copy(results, tmp / f"stopped-{step}")
    for rel, by in WRITTEN_BY.items():
        if ORDER.index(by) > ORDER.index(step) and rel != keep_later:
            (work / rel).unlink()
    session = {"failed_step": step, "error": f"RuntimeError: step {step} failed (exit 1) after 0.26 min",
               "error_tail": ["ImportError: Found an incompatible version of torchao."]}
    if step == "setup":
        session.update(gpus=[], driver_cuda=None, kernel_packages={}, vllm="")
    edit_json(work / "session.json", **session)
    return zip_tree(work, tmp / f"stopped-{step}.zip")


def test_every_file_a_run_writes_has_a_writing_step():
    every = set(WRITTEN_BY) | set(ALWAYS)
    assert every == {"/".join(p) for p in _allowed_files()}, "the table above covers exactly the allowed layout"


def _allowed_files():
    out = [(f,) for f in land.TOP_FILES]
    out += [("runs", lab, f) for lab in baseline.RUN_LABELS for f in land.RUN_FILES + land.OPTIONAL_RUN_FILES]
    out += [("eval", lab, f) for lab in baseline.LABELS for f in land.EVAL_FILES]
    out += [("eval", "gpu_samples.jsonl")]
    assert all(land.is_allowed(p) for p in out)
    return out


@pytest.mark.parametrize("step", [s for s in ORDER if s != "package"])
def test_a_run_stopped_at_each_step_lands_partial_with_what_it_wrote(built, fresh_repo, tmp_path, step):
    results, expect, *_ = built
    out = land_into(_stopped_at(results, tmp_path, step), fresh_repo, expect)
    assert out.landed and out.status == "partial" and out.problems == [], out.problems


LATER = [(step, rel) for step in ORDER for rel, by in WRITTEN_BY.items() if ORDER.index(by) > ORDER.index(step)]


@pytest.mark.parametrize("step, rel", LATER, ids=[f"{s}:{r}" for s, r in LATER])
def test_a_partial_zip_with_a_file_a_later_step_writes_is_refused(built, fresh_repo, tmp_path, step, rel):
    """Review 3: a file from after the failed step means two sessions or steps were mixed in one folder."""
    results, expect, *_ = built
    out = land_into(_stopped_at(results, tmp_path, step, keep_later=rel), fresh_repo, expect)
    assert not out.landed and not (fresh_repo / "results" / "n21").exists()
    assert any(rel in p and "after the failed step" in p and WRITTEN_BY[rel] in p for p in out.problems), out.problems


def test_a_bundle_failure_after_a_full_run_lands_partial(built, fresh_repo, tmp_path):
    """The notebook records a failed `t2s bundle` as failed_step package and zips the session record itself."""
    results, expect, *_ = built
    work = tmp_path / "package-failed"
    work.mkdir()
    for rel in (*ALWAYS, "smoke.json"):
        shutil.copy(results / rel, work / rel)
    edit_json(work / "session.json", failed_step="package",
              error="RuntimeError: step package failed (exit 1) after 0.1 min", error_tail=["t2s bundle refused"])
    out = land_into(zip_tree(work, tmp_path / "pk.zip"), fresh_repo, expect)
    assert out.landed and out.status == "partial" and out.problems == [], out.problems
    assert "package" in out.log_row and json.loads((fresh_repo / "results/n21/LANDING.json").read_text())[
        "failed_step"] == "package"
    (work / "smoke.json").unlink()
    shutil.rmtree(fresh_repo / "results" / "n21")
    out = land_into(zip_tree(work, tmp_path / "pk2.zip"), fresh_repo, expect)
    assert not out.landed and any("missing smoke.json" in p for p in out.problems), out.problems


def test_the_config_and_manifest_expectations_come_from_the_tag_not_the_working_tree(repo, tmp_path):
    other = tmp_path / "r"
    shutil.copytree(repo, other)
    at_tag = land.expectations(other, TAG)
    cfg = other / "configs/train/lora_1gpu.yaml"
    cfg.write_text(cfg.read_text().replace("max_steps: 1000", "max_steps: 999").replace(
        "revision: 989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "revision: 0123456789abcdef0123456789abcdef01234567"))
    task = other / "configs/task.yaml"
    task.write_text(task.read_text() + "\n# edited after the tag\n")
    man = other / "results/data/gretel_manifest.json"
    m = json.loads(man.read_text())
    m["data_hash"] = "f" * 64
    man.write_text(json.dumps(m))
    assert land.expectations(other, TAG) == at_tag, "uncommitted edits change nothing"
    _git(other, "commit", "-q", "-am", "after the tag")
    assert land.expectations(other, TAG) == at_tag, "commits after the tag change nothing"
    _git(other, "tag", "t2s-n21-later")
    later = land.expectations(other, "t2s-n21-later")
    assert later.max_steps == 999 and later.model_revision == "0123456789abcdef0123456789abcdef01234567" and later.data_hash == "f" * 64
    assert later.config_hash != at_tag.config_hash


def test_a_tag_without_the_config_is_refused(repo, tmp_path):
    other = tmp_path / "r"
    shutil.copytree(repo, other)
    _git(other, "rm", "-q", "configs/task.yaml")
    _git(other, "commit", "-q", "-m", "no task config")
    _git(other, "tag", "t2s-n21-notask")
    with pytest.raises(land.Refused, match="configs/task.yaml"):
        land.expectations(other, "t2s-n21-notask")
