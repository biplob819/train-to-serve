"""`t2s land --node N4.1`: the owner's n41 zip is untrusted input, under D-10's rules (land.py's zip checks, N4.1's
layout). Then the contract, from the tag: the session (one T4, bitsandbytes recorded), the smoke report,
quant_check.json passed, each run's summary against its config at the tag (a 4-bit base for QLoRA), the three eval
passes, and methods.json recomputed from the landed files. A failed step lands partial and may hold nothing a later
step writes. Fixtures are hand-made (no training): tests/n41_helpers."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import replace
from pathlib import Path

import n41_helpers as h
import pytest

from t2s import cli, guards, land_n41, methods, registry, train

ROOT = Path(__file__).resolve().parents[1]
TAG = "t2s-n41-v1"
GPUS = ["Tesla T4, 580.178.04, 15360 MiB", "Tesla T4, 580.178.04, 15360 MiB"]
SMOKE = {"n": 4, "problems": [], "engine_version": "0.34.0",
         "base": ["SELECT 1", "SELECT 2", "DELETE FROM t", "SELECT 4"],
         "zero": ["SELECT 1", "SELECT 2", "DELETE FROM t", "SELECT 4"],
         "random": ["SELECT 1", "x", "DELETE FROM t", "SELECT 4"]}


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    cmd = ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=repo, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _prereg(slots: dict | None) -> str:
    base = h.prereg_without_n41()
    return base if slots is None else base + "\n" + h.amendment(slots)


def _repo(r: Path, slots: dict | None = h.FILLED) -> Path:
    for rel in ("configs/train/lora_1gpu.yaml", "configs/train/qlora_1gpu.yaml", "configs/train/fullfit_0p5b.yaml",
                "configs/task.yaml",
                "docs/graph/catalog.tsv", "docs/compute-log.md", "harness/gates.tsv",
                "results/data/gretel_manifest.json"):
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, r / rel)
    (r / "docs" / "prereg.md").write_text(_prereg(slots))
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "fixture")
    _git(r, "tag", TAG)
    return r


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    return _repo(tmp_path_factory.mktemp("repo41"))


def _edit(path: Path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj, indent=2))


def _results(tmp: Path, expect) -> Path:
    res = tmp / "n41"
    cl, cq = expect.cfg_lora, expect.cfg_qlora
    steps = int(cl["train"]["max_steps"])
    summaries = h.fake_runs(res, cl, cq, steps=steps)
    with registry.Registry(res / "registry.sqlite") as reg:
        for label, cfg in ((h.LORA, cl), (h.QLORA, cq)):
            rid = reg.start_run(registry.RunRecord(
                method=cfg["method"], model=cfg["model"]["name"], gpus=1, dist_backend="none", seq_len=512,
                micro_batch=8, grad_accum=2, lr=0.0002, seed=0, data_hash=expect.data_hash,
                config_hash=train.config_hash(cfg), git_sha=expect.tag_commit, simulated=False, config_json="{}"))
            summaries[label].update(run_id=rid, data_hash=expect.data_hash, simulated=False)
            (res / "runs" / label / "train_summary.json").write_text(json.dumps(summaries[label], indent=2))
    h.fake_eval(res, summaries)
    (res / "gold.json").write_text(json.dumps({"n": h.N_ROWS, "excluded": {}}))
    (res / "smoke.json").write_text(json.dumps(SMOKE))
    (res / "quant_check.json").write_text(json.dumps({
        "ok": True, "problems": [], "cuda": True, "quantized": True, "linear4bit_modules": 14,
        "quant": train.quantization_kwargs(cq), "versions": {"bitsandbytes": "0.50.2"}}))
    rep = methods.report(res, cl, cq, criteria=expect.criteria, target_loss=expect.target_loss)
    methods.write(res / "methods.json", rep)
    (res / "full_fit.json").write_text(json.dumps(full_fit(expect)))
    session = {"provider": "kaggle", "tag": TAG, "commit": expect.tag_commit, "driver_cuda": 13.0, "gpus": GPUS,
               "cuda_visible_devices": "0", "cuda_device_order": "PCI_BUS_ID", "kernel_python": "3.13.16",
               "kernel_packages": {"torch": "2.11.0+cu130", "transformers": "5.20.2", "peft": "0.21.2",
                                   "accelerate": "1.15.0", "datasets": "4.8.5", "bitsandbytes": "0.50.2",
                                   "torchao_removed": "0.10.0"},
               "vllm": "vllm==0.34.0", "cpu_count": 4, "cpu_affinity": [0, 1, 2, 3],
               "steps_min": {"setup": 4.0, "vllm-smoke": 3.4, "prep": 0.7, "train-lora": 62.0, "train-qlora": 80.0,
                             "generate": 12.0, "report": 1.0, "full-fit": 4.0},
               "prereg_sha256": expect.prereg_sha256, "failed_step": None, "error": None, "error_tail": None,
               "full_fit_error": None, "session_hours": 2.73, "finished_at": "2026-12-12T10:00:00Z"}
    (res / "session.json").write_text(json.dumps(session, indent=2))
    (res / "pip-freeze.txt").write_text("torch==2.11.0+cu130\nbitsandbytes==0.50.2\n")
    (res / "pip-freeze-vllm.txt").write_text("vllm==0.34.0\n")
    return res


def full_fit(expect) -> dict:
    """results/n41/full_fit.json as `t2s full-fit` writes it on a T4 (the probe config at the tag), fits."""
    f = expect.cfg_fullfit
    return {"ok": True, "problems": [], "fits": True, "fwd_bwd_fits": True, "step_fits": True, "oom_stage": None, "error": None, "simulated": False,
            "cuda": True, "gpu_name": "Tesla T4", "device_total_mb": 14930.6, "model": f["model"]["name"],
            "model_revision": f["model"]["revision"], "dtype": "float32", "params": 494_032_768,
            "trainable_params": 494_032_768, "trainable_tensors": 290, "batch": 8, "seq_len_max": 512,
            "batch_tokens": 4096, "peak_mem_alloc_mb_fwd_bwd": 6400.0, "peak_mem_alloc_mb_step": 10200.0,
            "peak_mem_alloc_mb_at_oom": None, "peak_mem_reserved_mb": 11000.0, "optimizer": "adamw", "fused": True,
            "lr": 0.0002, "optimizer_states": 290, "gradient_checkpointing": True, "fp16": True, "loss": 1.93,
            "judged": False, "wall_s": 140.0, "versions": {"torch": "2.11.0+cu130"}}


@pytest.fixture(scope="module")
def template(tmp_path_factory, repo):
    expect = replace(land_n41.expectations(repo, TAG), data_hash="d" * 64, n_eval=h.N_ROWS)
    return _results(tmp_path_factory.mktemp("n41-template"), expect), expect


@pytest.fixture()
def built(tmp_path, template):
    root, expect = template
    copy = tmp_path / "built" / "n41"
    shutil.copytree(root, copy)
    return copy, expect


def _zip(root: Path, out: Path, prefix: str = "n41", drop=(), extra=()) -> Path:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and rel not in drop:
                z.writestr(f"{prefix}/{rel}", p.read_bytes())
        for name, data in extra:
            z.writestr(name, data)
    return out


def _land(tmp_path, root, expect, **zkw):
    target = tmp_path / "landing-repo"
    target.mkdir(exist_ok=True)
    (target / "harness").mkdir(exist_ok=True)
    shutil.copy(ROOT / "harness" / "gates.tsv", target / "harness" / "gates.tsv")
    z = _zip(root, tmp_path / "n41_results.zip", **zkw)
    return land_n41.land(z, target, expect=expect), target


def test_a_valid_zip_lands_in_results_n41(tmp_path, built):
    root, expect = built
    out, target = _land(tmp_path, root, expect)
    assert out.problems == [] and out.landed and out.status == "full", out.problems
    landed = target / "results" / "n41"
    assert (landed / "methods.json").is_file() and (landed / "eval" / "run-qlora" / "predictions.jsonl").is_file()
    info = json.loads((landed / "LANDING.json").read_text())
    assert info["status"] == "full" and info["tag"] == TAG and info["tool"] == "t2s land --node N4.1"
    assert set(info["run_ids"]) == {"run-lora", "run-qlora"}
    assert "N4.1" in out.log_row and "T4" in out.log_row
    assert ("full fine-tune probe (Qwen/Qwen2.5-0.5B-Instruct, fused AdamW, not judged): forward+backward fits: yes "
            "(peak 6400 MiB); first optimizer step fits: yes (peak through the step 10200 MiB)") in out.log_row
    assert info["full_fit"] == {"fits": True, "fwd_bwd_fits": True, "step_fits": True, "oom_stage": None,
                                "peak_mem_alloc_mb_step": 10200.0, "peak_mem_alloc_mb_fwd_bwd": 6400.0}
    assert any("tests/test_n41_methods_run.py" in c for c in out.next_commands)
    assert land_n41.format_outcome(out).startswith("PASS")


def test_an_existing_run_is_never_overwritten(tmp_path, built):
    root, expect = built
    target = tmp_path / "landing-repo"
    (target / "results" / "n41").mkdir(parents=True)
    (target / "results" / "n41" / "x").write_text("old")
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and "already holds a run" in out.problems[0]


@pytest.mark.parametrize("suffix", guards.WEIGHT_SUFFIXES)
def test_weights_are_refused(tmp_path, built, suffix):
    root, expect = built
    out, _ = _land(tmp_path, root, expect, extra=[(f"n41/runs/run-qlora/adapter_model{suffix}", b"w")])
    assert not out.landed and any("weights" in p for p in out.problems)


@pytest.mark.parametrize("name, needle", [("n31/session.json", "top-level folder n41/"),
                                          ("n41/runs/run-full/train_summary.json", "unexpected file"),
                                          ("n41/eval/base-chat/meta.json", "unexpected file"),
                                          ("n41/notes.txt", "unexpected file")])
def test_bad_names_are_refused(tmp_path, built, name, needle):
    root, expect = built
    out, _ = _land(tmp_path, root, expect, extra=[(name, b"{}")])
    assert not out.landed and any(needle in p for p in out.problems), out.problems


# Its own list (L-18): dropping a file from land_n41.REQUIRED_FILES cannot drop its test too.
REQUIRED = ["session.json", "pip-freeze.txt", "pip-freeze-vllm.txt", "smoke.json", "quant_check.json", "gold.json",
            "methods.json", "full_fit.json", "registry.sqlite", "eval/gpu_samples.jsonl",
            *(f"runs/{lab}/{f}" for lab in ("run-lora", "run-qlora")
              for f in ("train_summary.json", "train_metrics.jsonl", "gpu_samples.jsonl", "step_tokens.jsonl")),
            *(f"eval/{lab}/{f}" for lab in ("base", "run-lora", "run-qlora")
              for f in ("generations.jsonl", "meta.json", "predictions.jsonl", "scores.json"))]


def test_the_required_list_is_the_tool_s():
    assert sorted(land_n41.REQUIRED_FILES) == sorted(REQUIRED)


@pytest.mark.parametrize("rel", REQUIRED)
def test_each_required_file_is_required_in_a_full_run(tmp_path, built, rel):
    root, expect = built
    out, _ = _land(tmp_path, root, expect, drop={rel})
    assert not out.landed and any(rel in p for p in out.problems), (rel, out.problems)


# Its own list (L-18): dropping a key from land_n41.SESSION_KEYS cannot drop its test too.
SESSION_REQUIRED = ["provider", "tag", "commit", "prereg_sha256", "failed_step", "error", "gpus", "driver_cuda",
                    "cuda_visible_devices", "cuda_device_order", "kernel_python", "kernel_packages", "vllm",
                    "cpu_count", "steps_min", "full_fit_error", "session_hours", "finished_at"]


@pytest.mark.parametrize("key", SESSION_REQUIRED)
def test_each_session_key_is_required(tmp_path, built, key):
    root, expect = built
    _edit(root / "session.json", lambda s: s.pop(key))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and f"session.json has no {key}" in out.problems, (key, out.problems)


@pytest.mark.parametrize("package", ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "torchao_removed"])
def test_each_kernel_package_version_is_required(tmp_path, built, package):
    root, expect = built
    _edit(root / "session.json", lambda s: s["kernel_packages"].pop(package))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any("kernel_packages lacks" in p for p in out.problems), (package, out.problems)


@pytest.mark.parametrize("key, value, needle", [
    ("commit", "0" * 40, "session commit"), ("tag", "t2s-n41-v0", "session tag"),
    ("prereg_sha256", "0" * 64, "session prereg_sha256"), ("provider", "colab", "session provider"),
    ("cuda_visible_devices", "0,1", "session cuda_visible_devices"),
    ("cuda_device_order", "FASTEST_FIRST", "session cuda_device_order"),
    ("gpus", ["Tesla P100-PCIE-16GB, 580.178.04, 16280 MiB"], "session gpus: not all T4s"),
    ("gpus", [], "session gpus"),
    ("cpu_count", "1 vCPU", "session cpu_count"), ("session_hours", -1, "session_hours"),
])
def test_a_session_that_is_not_this_run_is_refused(tmp_path, built, key, value, needle):
    root, expect = built
    _edit(root / "session.json", lambda s: s.__setitem__(key, value))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(needle) for p in out.problems), (key, out.problems)


@pytest.mark.parametrize("label, key, value, needle", [
    ("run-qlora", "simulated", True, "simulated"), ("run-lora", "config_hash", "0" * 64, "config_hash"),
    ("run-qlora", "data_hash", "e" * 64, "data_hash"), ("run-qlora", "model_revision", "f" * 40, "model_revision"),
    ("run-qlora", "world_size", 2, "world_size"), ("run-lora", "fp16", False, "fp16"),
    ("run-qlora", "method", "lora", "method"), ("run-lora", "method", "qlora", "method"),
    ("run-qlora", "quantized", False, "quantized"), ("run-qlora", "linear4bit_modules", 0, "linear4bit_modules"),
    ("run-lora", "quantized", True, "quantized"), ("run-qlora", "quant", None, "quant"),
    ("run-qlora", "gpu_samples", 0, "gpu_samples"),
])
def test_a_run_summary_that_is_not_this_run_is_refused(tmp_path, built, label, key, value, needle):
    root, expect = built
    _edit(root / "runs" / label / "train_summary.json", lambda s: s.__setitem__(key, value))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(f"train_summary {label} {needle} ") for p in out.problems), \
        (label, key, out.problems)


@pytest.mark.parametrize("key, value", [("ok", False), ("problems", ["no Linear4bit"]), ("cuda", False),
                                        ("quantized", False), ("linear4bit_modules", 0)])
def test_a_failed_quant_check_is_refused_in_a_full_run(tmp_path, built, key, value):
    root, expect = built
    _edit(root / "quant_check.json", lambda d: d.update({key: value}))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(f"quant_check.json {key} ") for p in out.problems), out.problems


def test_a_quant_check_of_another_recipe_is_refused(tmp_path, built):
    root, expect = built
    _edit(root / "quant_check.json", lambda d: d["quant"].update(bnb_4bit_quant_type="fp4"))
    out, _ = _land(tmp_path, root, expect)
    assert any(p.startswith("quant_check.json quant ") for p in out.problems), out.problems


def test_a_failed_smoke_is_refused_in_a_full_run(tmp_path, built):
    root, expect = built
    _edit(root / "smoke.json", lambda d: d.update(zero=["x", "y", "z", "w"]))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith("smoke: ") for p in out.problems), out.problems


def test_the_eval_set_size_is_the_tag_s(tmp_path, built):
    root, expect = built
    out, _ = _land(tmp_path, root, replace(expect, n_eval=3579))
    assert any(p.startswith("eval base: 200 rows") for p in out.problems), out.problems


def test_an_edited_method_report_is_refused(tmp_path, built):
    root, expect = built
    _edit(root / "methods.json", lambda d: d["qlora_vs_lora"].__setitem__("speed_ratio", 2.0))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith("methods.json qlora_vs_lora.speed_ratio") for p in out.problems)


def test_registry_run_ids_must_be_the_summaries(tmp_path, built):
    root, expect = built
    _edit(root / "runs" / "run-qlora" / "train_summary.json", lambda s: s.__setitem__("run_id", "someone-else"))
    out, _ = _land(tmp_path, root, expect)
    assert any("registry.sqlite has no run 'someone-else'" in p for p in out.problems), out.problems


def test_a_failed_step_lands_partial_with_only_earlier_files(tmp_path, built):
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(failed_step="train-lora", error="BudgetExceeded: slow",
                                                    error_tail=["slow"]))
    drop = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
            if p.relative_to(root).as_posix().startswith(("runs/run-lora/", "eval/"))} | {"methods.json", "gold.json"}
    # full_fit.json stays: the probe runs after a failure at train-lora (review minor 4)
    out, target = _land(tmp_path, root, expect, drop=drop)
    assert out.landed and out.status == "partial", out.problems
    assert json.loads((target / "results" / "n41" / "LANDING.json").read_text())["status"] == "partial"
    assert "PARTIAL" in out.log_row and any("not produced" in n for n in out.notes)


@pytest.mark.parametrize("failed, later", [("train-lora", "runs/run-lora/train_summary.json"),
                                           ("train-qlora", "runs/run-lora/step_tokens.jsonl"),
                                           ("prep", "registry.sqlite"),
                                           ("generate", "eval/base/predictions.jsonl"),
                                           ("generate", "methods.json"),
                                           ("prep", "runs/run-lora/step_tokens.jsonl"),
                                           ("setup", "smoke.json")])
def test_a_partial_zip_with_a_later_step_s_file_is_refused_by_name(tmp_path, built, failed, later):
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(failed_step=failed, error="x", error_tail=["x"]))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(later) for p in out.problems), (failed, later, out.problems)


@pytest.mark.parametrize("rel, step", [("quant_check.json", "setup"), ("smoke.json", "vllm-smoke")])
def test_a_partial_run_past_a_check_must_carry_its_report(tmp_path, built, rel, step):
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(failed_step="train-qlora", error="x", error_tail=["x"]))
    later = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
             if p.relative_to(root).as_posix().startswith(("runs/", "eval/"))} | {"methods.json", "gold.json",
                                                                                  "full_fit.json"}
    out, _ = _land(tmp_path, root, expect, drop=later | {rel})
    assert not out.landed and any(p.startswith(f"missing {rel}: the run passed {step}") for p in out.problems), \
        out.problems


def test_the_steps_a_partial_run_may_have_failed_at_are_the_notebook_s():
    nb = json.loads((ROOT / "notebooks" / "kaggle" / "n41_lora_vs_qlora.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for step in land_n41.FAILABLE_STEPS:
        assert f'"{step}"' in code, step
    assert land_n41.FAILABLE_STEPS == ("setup", "vllm-smoke", "prep", "train-qlora", "train-lora", "generate",
                                       "report", "full-fit", "package"), "QLoRA trains first (review minor 3)"


def test_a_prereg_edited_after_the_tag_is_refused(tmp_path, built):
    root, expect = built
    out, _ = _land(tmp_path, root, replace(expect, prereg_now_sha256="0" * 64))
    assert any("prereg" in p and "differs" in p for p in out.problems)


def test_a_tag_whose_prereg_has_no_amendment_2_is_refused(tmp_path_factory):
    r = _repo(tmp_path_factory.mktemp("none"), slots=None)
    with pytest.raises(land_n41.Refused, match="Amendment 2: N4.1 LoRA vs QLoRA' section: no measured N4.1 run"):
        land_n41.expectations(r, TAG)


def test_a_tag_whose_amendment_has_an_unfilled_slot_is_refused(tmp_path_factory):
    r = _repo(tmp_path_factory.mktemp("half"), slots={**h.FILLED, "Repeats": "OWNER TO SET"})
    with pytest.raises(land_n41.Refused, match=re.escape("prereg at t2s-n41-v1") + ".*Repeats"):
        land_n41.expectations(r, TAG)


def test_expectations_come_from_the_tag(repo):
    e = land_n41.expectations(repo, TAG)
    assert e.criteria == methods.parse_criteria(h.FILLED) and e.target_loss == 0.2125
    assert train.config_hash(e.cfg_qlora) == train.config_hash(train.load_config(h.CFG_QLORA))
    assert e.cfg_lora["method"] == "lora" and e.tag_commit == _git(repo, "rev-parse", TAG)
    assert e.cfg_fullfit["method"] == "full" and e.cfg_fullfit["model"]["name"] == h.FULLFIT_MODEL
    assert e.n_eval == json.loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())["counts"]["eval"]


def test_the_cli_dispatches_by_node(tmp_path, built, repo, capsys):
    root, _ = built
    z = _zip(root, tmp_path / "n41_results.zip")
    code = cli.main(["land", str(z), "--node", "N4.1", "--repo", str(repo)])
    out = capsys.readouterr().out
    assert code == 1 and "REFUSED" in out and "data_hash" in out, "the fixture's made-up data hash is not the tag's"


# ---------- the full fine-tune memory-fit probe (D-18 OD-1 b, D-19) ----------

@pytest.mark.parametrize("key, value, needle", [
    ("ok", False, "full_fit.json ok"), ("problems", ["x"], "full_fit.json problems"),
    ("simulated", True, "full_fit.json simulated"), ("cuda", False, "full_fit.json cuda"),
    ("judged", True, "full_fit.json judged"), ("gpu_name", "Tesla P100-PCIE-16GB", "full_fit.json gpu_name"),
    ("model", "Qwen/Qwen2.5-1.5B-Instruct", "full_fit.json model"),
    ("model_revision", "0" * 40, "full_fit.json model_revision"), ("dtype", "float16", "full_fit.json dtype"),
    ("batch", 4, "full_fit.json batch"), ("optimizer", "sgd", "full_fit.json optimizer"),
    ("fused", False, "full_fit.json fused"), ("lr", 0.001, "full_fit.json lr"),
    ("fits", None, "full_fit.json fits"), ("fits", "yes", "full_fit.json fits"),
    ("peak_mem_alloc_mb_step", None, "full_fit.json peak_mem_alloc_mb_step"),
    ("peak_mem_alloc_mb_fwd_bwd", 0.0, "full_fit.json peak_mem_alloc_mb_fwd_bwd"),
    ("peak_mem_alloc_mb_fwd_bwd", 20000.0, "full_fit.json peak_mem_alloc_mb_fwd_bwd"),
    ("optimizer_states", 12, "full_fit.json optimizer_states"),
    ("trainable_params", 1000, "full_fit.json trainable_params"),
    ("oom_stage", "forward", "full_fit.json oom_stage"),
    ("fwd_bwd_fits", False, "full_fit.json fwd_bwd_fits"), ("step_fits", False, "full_fit.json step_fits"),
    ("fwd_bwd_fits", None, "full_fit.json fwd_bwd_fits"),
])
def test_a_probe_report_that_is_not_this_probe_is_refused(tmp_path, built, key, value, needle):
    root, expect = built
    _edit(root / "full_fit.json", lambda d: d.update({key: value}))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(needle) for p in out.problems), (key, out.problems)


@pytest.mark.parametrize("key", ["fits", "fwd_bwd_fits", "step_fits", "oom_stage", "peak_mem_alloc_mb_step", "versions"])
def test_each_probe_report_key_is_required(tmp_path, built, key):
    root, expect = built
    _edit(root / "full_fit.json", lambda d: d.pop(key))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(f"full_fit.json has no {key}") for p in out.problems), out.problems


def test_a_probe_that_ran_out_of_memory_lands_as_does_not_fit(tmp_path, built):
    root, expect = built
    _edit(root / "full_fit.json", lambda d: d.update(fits=False, step_fits=False, oom_stage="optimizer step",
                                                    error="CUDA out of memory", peak_mem_alloc_mb_step=None,
                                                    peak_mem_alloc_mb_at_oom=14100.0, optimizer_states=0))
    out, _ = _land(tmp_path, root, expect)
    assert out.landed and out.problems == [], out.problems
    assert ("forward+backward fits: yes (peak 6400 MiB); first optimizer step fits: no (out of memory at optimizer "
            "step)") in out.log_row


def test_a_probe_that_ran_out_of_memory_in_backward_says_both_do_not_fit(tmp_path, built):
    root, expect = built
    _edit(root / "full_fit.json", lambda d: d.update(fits=False, fwd_bwd_fits=False, step_fits=False,
                                                    oom_stage="backward", error="CUDA out of memory",
                                                    peak_mem_alloc_mb_fwd_bwd=None, peak_mem_alloc_mb_step=None,
                                                    peak_mem_alloc_mb_at_oom=14600.0, optimizer_states=None))
    out, _ = _land(tmp_path, root, expect)
    assert out.landed and out.problems == [], out.problems
    assert ("forward+backward fits: no (out of memory at backward); first optimizer step fits: no (not reached)"
            in out.log_row)


@pytest.mark.parametrize("edit, needle", [
    ({"fits": False, "step_fits": False, "oom_stage": "backward", "error": "CUDA out of memory"},
     "full_fit.json fwd_bwd_fits"),
    ({"fits": False, "step_fits": False, "fwd_bwd_fits": False, "oom_stage": "optimizer step",
      "error": "CUDA out of memory"}, "full_fit.json fwd_bwd_fits"),
    ({"fits": False, "step_fits": True, "oom_stage": "optimizer step", "error": "CUDA out of memory"},
     "full_fit.json step_fits"),
    ({"fits": False, "oom_stage": None, "error": "CUDA out of memory"}, "full_fit.json oom_stage"),
    ({"fits": False, "oom_stage": "unpacking", "error": "CUDA out of memory"}, "full_fit.json oom_stage"),
    ({"fits": False, "oom_stage": "backward", "error": ""}, "full_fit.json error"),
])
def test_a_does_not_fit_report_must_say_where(tmp_path, built, edit, needle):
    root, expect = built
    _edit(root / "full_fit.json", lambda d: d.update(edit))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith(needle) for p in out.problems), out.problems


def test_a_run_that_failed_at_the_probe_lands_partial_with_the_method_report(tmp_path, built):
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(failed_step="full-fit", error="RuntimeError: cuDNN",
                                                    error_tail=["cuDNN"]))
    out, target = _land(tmp_path, root, expect, drop={"full_fit.json"})
    assert out.landed and out.status == "partial", out.problems
    assert (target / "results" / "n41" / "methods.json").is_file()


def test_a_probe_report_from_a_run_that_failed_before_it_is_refused(tmp_path, built):
    """vllm-smoke failed, so prep was skipped and the probe (which needs prep's data) cannot have run."""
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(failed_step="vllm-smoke", error="x", error_tail=["x"]))
    out, _ = _land(tmp_path, root, expect, drop={"methods.json", "gold.json"})
    assert not out.landed and any(p.startswith("full_fit.json") for p in out.problems), out.problems


# ---------- the probe runs after a later failure (review minor 4): only setup, vllm-smoke or prep skip it ----------

def _failed_at(root: Path, step: str, full_fit_error=None) -> set[str]:
    """session.json failed at `step`; the files that step and the later ones (but the probe) write, to drop."""
    _edit(root / "session.json", lambda s: s.update(failed_step=step, error="RuntimeError: x", error_tail=["x"],
                                                    full_fit_error=full_fit_error))
    later = {"train-qlora": ("runs/", "eval/"), "train-lora": ("runs/run-lora/", "eval/"), "generate": ("eval/",),
             "report": ("eval/",)}[step]
    drop = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
            if p.relative_to(root).as_posix().startswith(later)}
    return drop | {"methods.json", "gold.json"}


@pytest.mark.parametrize("step", ["train-qlora", "train-lora", "generate", "report"])
def test_a_run_that_failed_after_prep_still_carries_the_probe(tmp_path, built, step):
    root, expect = built
    drop = _failed_at(root, step)
    if step == "report":
        drop -= {p for p in drop if p.endswith(("generations.jsonl", "meta.json"))}
    out, target = _land(tmp_path, root, expect, drop=drop)
    assert out.landed and out.status == "partial", out.problems
    assert (target / "results" / "n41" / "full_fit.json").is_file()
    assert json.loads((target / "results" / "n41" / "LANDING.json").read_text())["full_fit"]["fits"] is True


def test_the_probe_after_a_later_failure_is_still_checked(tmp_path, built):
    root, expect = built
    drop = _failed_at(root, "generate")
    _edit(root / "full_fit.json", lambda d: d.update(gpu_name="Tesla P100-PCIE-16GB"))
    out, _ = _land(tmp_path, root, expect, drop=drop)
    assert not out.landed and any(p.startswith("full_fit.json gpu_name") for p in out.problems), out.problems


def test_a_run_that_failed_after_prep_without_the_probe_must_say_why(tmp_path, built):
    root, expect = built
    drop = _failed_at(root, "generate")
    out, _ = _land(tmp_path, root, expect, drop=drop | {"full_fit.json"})
    assert not out.landed and any(p.startswith("missing full_fit.json: the probe runs after a failure at generate")
                                  for p in out.problems), out.problems


def test_a_probe_that_failed_after_a_later_failure_is_a_note(tmp_path, built):
    root, expect = built
    drop = _failed_at(root, "generate", full_fit_error="RuntimeError: cuDNN")
    out, _ = _land(tmp_path, root, expect, drop=drop | {"full_fit.json"})
    assert out.landed and out.status == "partial", out.problems
    assert any("full-fit also failed: RuntimeError: cuDNN" in n for n in out.notes), out.notes


@pytest.mark.parametrize("failed", [None, "prep", "full-fit"])
def test_a_probe_error_is_only_recorded_after_a_later_failure(tmp_path, built, failed):
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(full_fit_error="RuntimeError: x"))
    if failed:
        _edit(root / "session.json", lambda s: s.update(failed_step=failed, error="x", error_tail=["x"]))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith("session full_fit_error") for p in out.problems), out.problems


def test_a_probe_report_after_a_prep_failure_is_refused(tmp_path, built):
    root, expect = built
    _edit(root / "session.json", lambda s: s.update(failed_step="prep", error="x", error_tail=["x"]))
    out, _ = _land(tmp_path, root, expect)
    assert not out.landed and any(p.startswith("full_fit.json") for p in out.problems), out.problems
