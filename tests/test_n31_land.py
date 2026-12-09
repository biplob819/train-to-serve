"""`t2s land --node N3.1`: the owner's n31 zip is untrusted input, under D-10's rules. The zip checks are land.py's
(paths, symlinks, sizes, weights), with N3.1's layout. Then the contract: the session, the dist-check, each run's
summary against the configs at the tag, a T4 and GPU samples on every rank, and scaling.json recomputed from the
landed files. A failed step lands partial and may hold nothing a later step writes. Fixtures are hand-made (no
training): tests/n31_helpers.fake_run."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import replace
from pathlib import Path

import n31_helpers as h
import pytest

from t2s import cli, guards, land_n31, registry, scaling, train

ROOT = Path(__file__).resolve().parents[1]
TAG = "t2s-n31-v1"
GPUS = ["Tesla T4, 580.178.04, 15360 MiB", "Tesla T4, 580.178.04, 15360 MiB"]
FILLED = {"Strategy": "DDP", "Model": "Qwen/Qwen2.5-1.5B-Instruct", "Global batch": "16", "Steps": "1,000",
          "Baseline": "same session", "Repeats": "one each", "Threshold applies to": "steady-state E of the DDP run",
          "Quality check": "none", "Target loss": "trailing 50-step mean at or below 0.2125",
          "Kaggle hours": "one session"}


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    cmd = ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=repo, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _prereg(filled: bool = True) -> str:
    """The committed prereg without its N3.1 amendment, plus this fixture's (none when not filled)."""
    base = re.split(r"^## Amendment 1: N3\.1 2-GPU scaling[ \t]*$", (ROOT / "docs" / "prereg.md").read_text(),
                    flags=re.MULTILINE)[0].rstrip() + "\n"
    if not filled:
        return base
    return base + "\n## Amendment 1: N3.1 2-GPU scaling\n\n" + "".join(f"- **{k}**: {v}\n" for k, v in FILLED.items())


def _repo(r: Path, filled: bool = True) -> Path:
    for rel in ("configs/train/lora_1gpu.yaml", "configs/train/lora_2gpu_ddp.yaml", "configs/task.yaml",
                "docs/graph/catalog.tsv", "docs/compute-log.md", "harness/gates.tsv",
                "results/data/gretel_manifest.json"):
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, r / rel)
    (r / "docs" / "prereg.md").write_text(_prereg(filled))
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "fixture")
    _git(r, "tag", TAG)
    return r


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    return _repo(tmp_path_factory.mktemp("repo31"))


def _results(tmp: Path, expect) -> Path:
    """A full N3.1 results folder, as the notebook writes it, with the tag's commit and prereg."""
    res = tmp / "n31"
    c1, c2 = expect.cfg_one, expect.cfg_two
    steps = int(c1["train"]["max_steps"])  # the planned 1,000 steps: the landing checks the run is the config's
    h.fake_run(res, "run-2gpu", c2, world=2, s_per_step=2.0, run_id="20261210T080000-aaaaaaaa", steps=steps)
    h.fake_run(res, "run-1gpu", c1, world=1, s_per_step=3.65, run_id="20261210T090000-bbbbbbbb", steps=steps)
    for label in ("run-2gpu", "run-1gpu"):
        f = res / "runs" / label / "train_summary.json"
        s = json.loads(f.read_text())
        s.update({"simulated": False, "data_hash": expect.data_hash, "git_sha": expect.tag_commit})
        f.write_text(json.dumps(s, indent=2))
    with registry.Registry(res / "registry.sqlite") as reg:
        for label, cfg in (("run-2gpu", c2), ("run-1gpu", c1)):
            rid = reg.start_run(registry.RunRecord(
                method="lora", model=cfg["model"]["name"], gpus=int(cfg["gpus"]), dist_backend=cfg["dist_backend"],
                seq_len=512, micro_batch=8, grad_accum=int(cfg["train"]["grad_accum"]), lr=0.0002, seed=0,
                data_hash=expect.data_hash, config_hash=train.config_hash(cfg), git_sha=expect.tag_commit,
                simulated=False, config_json="{}"))
            _edit(res / "runs" / label / "train_summary.json", lambda s, rid=rid: s.__setitem__("run_id", rid))
    (res / "dist_check.json").write_text(json.dumps({
        "ok": True, "problems": [], "world_size": 2, "backend": "nccl", "lora_params": 18_464_768,
        "allreduce": {"sum_ok": True, "elems": 18_464_768, "bytes": 73_859_072, "median_s": 0.03},
        "train": {"wrapper": "ddp", "lora_in_sync": True, "steps": 2}, "simulated": False,
        "ranks": [{"rank": 0, "device": "cuda:0", "gpu_name": "Tesla T4"},
                  {"rank": 1, "device": "cuda:1", "gpu_name": "Tesla T4"}],
        "nccl_version": "2.27.7", "p2p": False, "nccl_env": {}}))
    rep = scaling.report(res, "run-1gpu", "run-2gpu", c1, c2, threshold=expect.threshold,
                         target_loss=expect.target_loss)
    scaling.write(res / "scaling.json", rep)
    session = {"provider": "kaggle", "tag": TAG, "commit": expect.tag_commit, "driver_cuda": 13.0, "gpus": GPUS,
               "gpu_topology": "GPU0 GPU1\nGPU0 X PHB", "cuda_visible_devices": "0,1",
               "cuda_device_order": "PCI_BUS_ID", "kernel_python": "3.13.16",
               "kernel_packages": {"torch": "2.11.0+cu130", "transformers": "5.20.2", "peft": "0.21.2",
                                   "accelerate": "1.15.0", "datasets": "4.8.5", "torchao_removed": "0.10.0"},
               "sqlite": "3.45.1", "cpu": "4 vCPU, x86_64",
               "steps_min": {"setup": 2.4, "dist-check": 1.2, "prep": 0.7, "train-2gpu": 34.0, "train-1gpu": 62.0,
                             "scaling": 0.1},
               "prereg_sha256": expect.prereg_sha256, "failed_step": None, "error": None, "error_tail": None,
               "session_hours": 1.71, "finished_at": "2026-12-10T10:00:00Z"}
    (res / "session.json").write_text(json.dumps(session, indent=2))
    (res / "pip-freeze.txt").write_text("torch==2.11.0+cu130\n")
    return res


@pytest.fixture(scope="module")
def template(tmp_path_factory, repo):
    """Built once (git, 2 x 1,000-step runs, a registry); each test edits its own copy."""
    expect = replace(land_n31.expectations(repo, TAG), data_hash="d" * 64)
    return _results(tmp_path_factory.mktemp("n31-template"), expect), expect


@pytest.fixture()
def built(tmp_path, template):
    root, expect = template
    copy = tmp_path / "built" / "n31"
    shutil.copytree(root, copy)
    return copy, expect


def _zip(root: Path, out: Path, prefix: str = "n31", drop=(), extra=()) -> Path:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and rel not in drop:
                z.writestr(f"{prefix}/{rel}", p.read_bytes())
        for name, data in extra:
            z.writestr(name, data)
    return out


def _land(tmp_path, root, expect, repo=None, **zkw):
    target = tmp_path / "landing-repo"
    if repo is None:
        target.mkdir(exist_ok=True)
        (target / "harness").mkdir(exist_ok=True)
        shutil.copy(ROOT / "harness" / "gates.tsv", target / "harness" / "gates.tsv")
    z = _zip(root, tmp_path / "n31_results.zip", **zkw)
    return land_n31.land(z, repo or target, expect=expect), target


def _edit(path: Path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj, indent=2))


def test_a_valid_zip_lands_in_results_n31(tmp_path, built):
    root, expect = built
    out, target = _land(tmp_path, root, expect)
    assert out.problems == [] and out.landed and out.status == "full", out.problems
    landed = target / "results" / "n31"
    assert (landed / "scaling.json").is_file() and (landed / "runs" / "run-2gpu" / "step_tokens.jsonl").is_file()
    info = json.loads((landed / "LANDING.json").read_text())
    assert info["status"] == "full" and info["tag"] == TAG and info["tool"] == "t2s land --node N3.1"
    assert set(info["run_ids"]) == {"run-2gpu", "run-1gpu"} and info["efficiency"] == pytest.approx(3.65 / 4.0)
    assert "N3.1" in out.log_row and "2 x T4" in out.log_row and "device-hours" in out.log_row
    assert any("tests/test_n31_scaling_run.py" in c for c in out.next_commands)
    assert any("node_converge.py N3.1" in c for c in out.next_commands)
    text = land_n31.format_outcome(out)
    assert text.startswith("PASS") and "made no commit" in text


def test_an_existing_run_is_never_overwritten(tmp_path, built):
    root, expect = built
    target = tmp_path / "landing-repo"
    (target / "results" / "n31").mkdir(parents=True)
    (target / "results" / "n31" / "x").write_text("old")
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and "already holds a run" in out.problems[0]


@pytest.mark.parametrize("suffix", guards.WEIGHT_SUFFIXES)
def test_weights_are_refused(tmp_path, built, suffix):
    root, expect = built
    out, _ = _land(tmp_path, root, expect, extra=[(f"n31/runs/run-2gpu/adapter_model{suffix}", b"w")])
    assert not out.landed and any("weights" in p for p in out.problems)


@pytest.mark.parametrize("name, needle", [("/abs/x.json", "absolute"), ("n31/../x.json", ".."),
                                          ("n21/session.json", "top-level folder n31/"),
                                          ("n31/runs/run-3gpu/train_summary.json", "unexpected file"),
                                          ("n31/notes.txt", "unexpected file")])
def test_bad_names_are_refused(tmp_path, built, name, needle):
    root, expect = built
    out, _ = _land(tmp_path, root, expect, extra=[(name, b"{}")])
    assert not out.landed and any(needle in p for p in out.problems), out.problems


@pytest.mark.parametrize("rel", land_n31.REQUIRED_FILES)
def test_each_required_file_is_required_in_a_full_run(tmp_path, built, rel):
    root, expect = built
    out, _ = _land(tmp_path, root, expect, drop={rel})
    assert not out.landed and any(rel in p for p in out.problems), (rel, out.problems)


# What the landing, the compute-log row and the contract read from session.json (a list of its own, so dropping a
# key from land_n31.SESSION_KEYS cannot drop its test too).
SESSION_REQUIRED = ["provider", "tag", "commit", "prereg_sha256", "failed_step", "error", "gpus", "driver_cuda",
                    "gpu_topology", "cuda_visible_devices", "cuda_device_order", "kernel_python", "kernel_packages",
                    "steps_min", "session_hours", "finished_at"]


@pytest.mark.parametrize("key", SESSION_REQUIRED)
def test_each_session_key_is_required(tmp_path, built, key):
    root, expect = built
    _edit(root / "session.json", lambda s: s.pop(key))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and f"session.json has no {key}" in out.problems, (key, out.problems)


@pytest.mark.parametrize("package", ["torch", "transformers", "peft", "accelerate", "torchao_removed"])
def test_each_kernel_package_version_is_required(tmp_path, built, package):
    root, expect = built
    _edit(root / "session.json", lambda s: s["kernel_packages"].pop(package))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any("kernel_packages lacks" in p for p in out.problems), (package, out.problems)


@pytest.mark.parametrize("key, value, needle", [
    ("commit", "0" * 40, "commit"), ("tag", "t2s-n31-v0", "tag"), ("prereg_sha256", "0" * 64, "prereg_sha256"),
    ("cuda_visible_devices", "0", "cuda_visible_devices"), ("cuda_device_order", "FASTEST_FIRST", "cuda_device_order"),
    ("gpus", ["Tesla T4, 580.178.04, 15360 MiB"], "two GPUs"), ("gpus", ["Tesla P100, 1, 16280 MiB"] * 2, "T4"),
    ("provider", "colab", "provider"), ("session_hours", -1, "session_hours"), ("finished_at", "yesterday", "finished_at"),
    ("kernel_packages", {"torch": "2.11.0"}, "torchao_removed"),
])
def test_a_session_that_is_not_this_run_is_refused(tmp_path, built, key, value, needle):
    root, expect = built
    _edit(root / "session.json", lambda s: s.__setitem__(key, value))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(needle in p for p in out.problems), (key, out.problems)


@pytest.mark.parametrize("label, key, value, needle", [
    ("run-2gpu", "simulated", True, "simulated"), ("run-1gpu", "config_hash", "0" * 64, "config_hash"),
    ("run-2gpu", "data_hash", "e" * 64, "data_hash"), ("run-2gpu", "model_revision", "f" * 40, "model_revision"),
    ("run-2gpu", "world_size", 1, "world_size"), ("run-2gpu", "wrapper", "none", "wrapper"),
    ("run-1gpu", "wrapper", "ddp", "wrapper"), ("run-2gpu", "gpu_samples", 0, "gpu_samples"),
    ("run-2gpu", "label", "run-x", "label"), ("run-1gpu", "model", "Qwen/Qwen2.5-0.5B-Instruct", "model"),
    ("run-2gpu", "steps", 999, "steps"), ("run-1gpu", "fp16", False, "fp16"),
])
def test_a_run_summary_that_is_not_this_run_is_refused(tmp_path, built, label, key, value, needle):
    """Refused by the summary check itself (scaling.json's recomputation may refuse it too)."""
    root, expect = built
    _edit(root / "runs" / label / "train_summary.json", lambda s: s.__setitem__(key, value))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(f"train_summary {label} {needle} ") for p in out.problems), \
        (label, key, out.problems)


def test_every_rank_must_be_a_t4_with_memory_recorded(tmp_path, built):
    root, expect = built
    _edit(root / "runs" / "run-2gpu" / "train_summary.json", lambda s: s["ranks"][1].update(gpu_name="Tesla P100"))
    out, _ = _land(tmp_path, root, expect)
    assert any("rank 1" in p and "T4" in p for p in out.problems)
    _edit(root / "runs" / "run-2gpu" / "train_summary.json", lambda s: s["ranks"][1].update(
        gpu_name="Tesla T4", peak_mem_alloc_mb=0))
    out, _ = _land(tmp_path, root, expect)
    assert any("rank 1" in p and "peak_mem_alloc_mb" in p for p in out.problems)


@pytest.mark.parametrize("label", ["run-2gpu", "run-1gpu"])
@pytest.mark.parametrize("value", ["4", None])
def test_every_rank_must_record_omp_num_threads_1(tmp_path, built, label, value):
    """Review minor 2: the notebook sets OMP_NUM_THREADS=1 for both runs; a rank that ran with another value (or
    recorded none) is not this plan's run."""
    root, expect = built
    _edit(root / "runs" / label / "train_summary.json", lambda s: s["ranks"][0].update(omp_num_threads=value))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(f"train_summary {label} rank 0 omp_num_threads ") for p in out.problems), \
        out.problems


def test_samples_from_every_device_are_required(tmp_path, built):
    root, expect = built
    f = root / "runs" / "run-2gpu" / "gpu_samples.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows if r["gpu_idx"] == 0))
    out, _ = _land(tmp_path, root, expect)
    assert any("gpu_idx" in p and "1" in p for p in out.problems), out.problems


def test_an_edited_scaling_report_is_refused(tmp_path, built):
    root, expect = built
    _edit(root / "scaling.json", lambda s: s.__setitem__("efficiency", 0.99))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any("scaling.json" in p and "efficiency" in p for p in out.problems)


@pytest.mark.parametrize("key, value", [("ok", False), ("problems", ["nccl hung"]), ("world_size", 1),
                                        ("backend", "gloo"), ("simulated", True)])
def test_a_failed_dist_check_is_refused_in_a_full_run(tmp_path, built, key, value):
    root, expect = built
    _edit(root / "dist_check.json", lambda d: d.update({key: value}))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(f"dist_check.json {key} ") for p in out.problems), out.problems


def test_registry_run_ids_must_be_the_summaries(tmp_path, built):
    root, expect = built
    _edit(root / "runs" / "run-1gpu" / "train_summary.json", lambda s: s.__setitem__("run_id", "someone-else"))
    out, _ = _land(tmp_path, root, expect)
    assert any("registry.sqlite has no run 'someone-else'" in p for p in out.problems), out.problems


def test_a_failed_step_lands_partial_with_only_earlier_files(tmp_path, built):
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(failed_step="train-1gpu", error="RuntimeError: boom",
                                                    error_tail=["boom"]))
    drop = {f"runs/run-1gpu/{f}" for f in land_n31.RUN_FILES} | {"scaling.json"}
    out, target = _land(tmp_path, root, expect, drop=drop)
    assert out.landed and out.status == "partial", out.problems
    assert json.loads((target / "results" / "n31" / "LANDING.json").read_text())["status"] == "partial"
    assert "PARTIAL" in out.log_row and any("not produced" in n for n in out.notes)


@pytest.mark.parametrize("failed, later", [("train-2gpu", "runs/run-2gpu/train_summary.json"),
                                           ("train-1gpu", "runs/run-1gpu/step_tokens.jsonl"),
                                           ("dist-check", "registry.sqlite"),
                                           ("dist-check", "runs/run-2gpu/train_summary.json"),
                                           ("train-1gpu", "scaling.json"), ("setup", "dist_check.json")])
def test_a_partial_zip_with_a_later_step_s_file_is_refused_by_name(tmp_path, built, failed, later):
    """A file a later step writes, or the run files of the training step that failed (written only when it
    finishes). dist-check and scaling-report write their report pass or fail, so the failed step's report stays."""
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(failed_step=failed, error="x", error_tail=["x"]))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(later in p for p in out.problems), (failed, later, out.problems)


def test_a_failed_dist_check_lands_partial_with_its_report(tmp_path, built):
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(failed_step="dist-check", error="dist-check failed",
                                                    error_tail=["x"]))
    _edit(root / "dist_check.json", lambda d: d.update(ok=False, problems=["all-reduce (sum) gave a wrong result"]))
    keep = {"session.json", "pip-freeze.txt", "dist_check.json"}
    drop = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - keep
    out, _ = _land(tmp_path, root, expect, drop=drop)
    assert out.landed and out.status == "partial", out.problems
    assert any("all-reduce" in n for n in out.notes)


def test_the_steps_a_partial_run_may_have_failed_at_are_the_notebook_s():
    nb = json.loads((ROOT / "notebooks" / "kaggle" / "n31_lora_2gpu.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for step in land_n31.FAILABLE_STEPS:
        assert f'"{step}"' in code, step
    assert land_n31.FAILABLE_STEPS == ("setup", "dist-check", "prep", "train-2gpu", "train-1gpu", "scaling", "package")


def test_a_prereg_edited_after_the_tag_is_refused(tmp_path, built, repo):
    root, expect = built
    out, _ = _land(tmp_path, root, replace(expect, prereg_now_sha256="0" * 64))
    assert any("prereg" in p and "differs" in p for p in out.problems)


def test_a_tag_whose_prereg_has_no_filled_amendment_is_refused(tmp_path_factory):
    r = _repo(tmp_path_factory.mktemp("unfilled"), filled=False)
    with pytest.raises(land_n31.Refused, match="Amendment 1"):
        land_n31.expectations(r, TAG)


def test_a_tag_whose_amendment_has_an_unfilled_slot_is_refused(tmp_path_factory):
    r = tmp_path_factory.mktemp("half")
    _repo(r)
    (r / "docs" / "prereg.md").write_text(_prereg().replace("- **Repeats**: one each", "- **Repeats**: OWNER TO SET"))
    _git(r, "commit", "-q", "-am", "unfilled")
    _git(r, "tag", "-f", TAG)
    with pytest.raises(land_n31.Refused, match="prereg at t2s-n31-v1.*Repeats"):
        land_n31.expectations(r, TAG)


def test_expectations_come_from_the_tag(repo):
    e = land_n31.expectations(repo, TAG)
    assert e.threshold == 0.70 and e.target_loss == 0.2125
    assert train.config_hash(e.cfg_one) == train.config_hash(train.load_config(h.CFG_1GPU))
    assert e.cfg_two["dist_backend"] == "ddp" and e.tag_commit == _git(repo, "rev-parse", TAG)


def test_the_cli_dispatches_by_node(tmp_path, built, repo, capsys):
    root, _ = built
    z = _zip(root, tmp_path / "n31_results.zip")
    code = cli.main(["land", str(z), "--node", "N3.1", "--repo", str(repo), "--tag", TAG])
    out = capsys.readouterr().out
    assert code == 1 and "REFUSED" in out and "data_hash" in out, "the fixture's made-up data hash is not the tag's"
