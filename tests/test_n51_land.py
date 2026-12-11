"""`t2s land --node N5.1`: the owner's n51 zip is untrusted input under D-10's rules (land.py's zip checks, N5.1's
layout). Then the contract, from the tag: the session (one T4), the smoke report, adapters.json against the train
summaries at the tag, bad_adapter.json against the config at the tag, the eval passes, gate.json and serving.json
recomputed from the landed files, every raw run valid against ibench's schemas and measured. A failed step lands
partial and holds nothing a later step writes. The fixture's eval passes are the committed N4.1 ones relabelled; its
raw runs come from a mock bench rewritten as a measured run."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import zipfile
from dataclasses import replace
from pathlib import Path

import n51_helpers as h
import pytest
import yaml

from t2s import cli, gate, land_n51, serve, train

ROOT = h.ROOT
TAG = "t2s-n51-v1"
GPUS = ["Tesla T4, 580.178.04, 15360 MiB", "Tesla T4, 580.178.04, 15360 MiB"]
SMOKE = {"n": 4, "problems": [], "engine_version": "0.34.0",
         "base": ["SELECT 1", "SELECT 2", "DELETE FROM t", "SELECT 4"],
         "zero": ["SELECT 1", "SELECT 2", "DELETE FROM t", "SELECT 4"],
         "random": ["SELECT 1", "x", "DELETE FROM t", "SELECT 4"]}
SMALL = {"Concurrency levels": "1, 2", "Requests and repeats": "4 measured requests and 1 warm-up per level, 2 repeats",
         "Workload": "held-out prompts in committed order, 4 output tokens, greedy, ignore_eos"}
SESSION_REQUIRED = ("provider", "tag", "commit", "prereg_sha256", "failed_step", "error", "gpus", "driver_cuda",
                    "cuda_visible_devices", "cuda_device_order", "kernel_python", "kernel_packages", "vllm", "ibench",
                    "cpu_count", "steps_min", "session_hours", "finished_at")
SUMMARIES = {"run-a": "results/n21/runs/run-a/train_summary.json",
             "run-2gpu": "results/n31/runs/run-2gpu/train_summary.json",
             "run-qlora": "results/n41/runs/run-qlora/train_summary.json"}


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    cmd = ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=repo, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _small_serve_config() -> str:
    data = yaml.safe_load(h.SERVE_CONFIG.read_text())
    data["serve"].update(levels=[1, 2], requests=4, warmup=1, repeats=2, timeout_s=30)
    data["serve"]["workload"]["max_tokens"] = 4
    return yaml.safe_dump(data, sort_keys=False)


def _repo(r: Path, prereg: str | None = None) -> Path:
    for rel in ("configs/train/lora_1gpu.yaml", "configs/task.yaml", "docs/graph/catalog.tsv", "docs/compute-log.md",
                "harness/gates.tsv", "results/data/gretel_manifest.json", *SUMMARIES.values()):
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, r / rel)
    (r / "configs" / "serve").mkdir(parents=True)
    (r / "configs" / "serve" / "multilora.yaml").write_text(_small_serve_config())
    (r / "docs" / "prereg.md").write_text(h.prereg_with_n51(SMALL) if prereg is None else prereg)
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "fixture")
    _git(r, "tag", TAG)
    return r


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    return _repo(tmp_path_factory.mktemp("repo51"))


def _sha(rel: str) -> str:
    return json.loads((ROOT / rel).read_text())["adapter_sha256"]


EXPECTED = {lab: _sha(rel) for lab, rel in SUMMARIES.items()}
BAD_SHA = "f" * 64


def _edit(path: Path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj, indent=2))


def _eval(res: Path) -> None:
    n41 = ROOT / "results" / "n41" / "eval"
    for lab, src in (("base", "base"), ("run-a", "run-lora"), ("run-2gpu", "run-qlora"), ("run-qlora", "run-qlora"),
                     ("bad", "base")):
        h.copy_pass(n41 / src, res / "eval" / lab)
        h.set_meta(res / "eval" / lab, label=lab, adapter_sha256=None if lab == "base" else
                   EXPECTED.get(lab, BAD_SHA))
    shutil.copy(n41 / "gpu_samples.jsonl", res / "eval" / "gpu_samples.jsonl")
    shutil.copy(ROOT / "results" / "n41" / "gold.json", res / "gold.json")


def _bench(res: Path, expect, cfg: dict) -> None:
    from ibench.mock_server import MockConfig

    tc = expect.train_cfg
    dirs = {lab: res.parent / "adapters" / lab for lab in cfg["gate"]["candidates"]}
    prompts = [f"prompt {i}" for i in range(8)]
    for setup in cfg["serve"]["setups"]:
        serve.bench_setup({**cfg, "simulated": True}, tc, setup, prompts, res, adapter_dirs=dirs, adapter_sha=EXPECTED,
                          engine="mock", mock=MockConfig(ttft_ms=2, itl_ms=1), workload_id="t2s-held-out@x")
    rows = h.read_jsonl(res / "serve_runs.jsonl")
    for r in rows:  # rewritten as the measured vLLM run on a T4 would record it
        r["simulated"] = False
        def measured(run):
            run.update(engine="vllm", engine_version="0.34.0", simulated=False, gpu_name="Tesla T4", gpu_count=1,
                       driver="580.178.04", cuda="13.0", provider="kaggle", git_sha=expect.tag_commit)
            run["config_hash"] = serve.run_config_hash(run)  # a measured run hashes its own fields (ibench)
        _edit(res / "raw" / r["run_id"] / "run.json", measured)
    h.write_jsonl(res / "serve_runs.jsonl", rows)


def _results(tmp: Path, expect) -> Path:
    res = tmp / "n51"
    cfg = expect.serve_cfg
    _eval(res)
    (res / "smoke.json").write_text(json.dumps(SMOKE))
    # As `t2s adapters-fetch` writes it (cli._write_report: sort_keys=True), so the labels are in sorted order, not
    # the config's (the first landing of the real run was refused on exactly this).
    (res / "adapters.json").write_text(json.dumps({"ok": True, "problems": [], "adapters": {
        lab: {"sha256": s, "expected_sha256": s, "source": f"/kaggle/input/k/{lab}.zip", "bytes": 73911112}
        for lab, s in EXPECTED.items()}}, indent=2, sort_keys=True))
    (res / "bad_adapter.json").write_text(json.dumps({
        "label": "bad", "source": "run-a", "source_sha256": EXPECTED["run-a"], "corruption": "noise", "seed": 0,
        "scale": None, "sha256": BAD_SHA, "b_tensors": 196, "simulated": False}, indent=2, sort_keys=True))
    rep = gate.decide(res / "eval", base="base", candidates=list(cfg["gate"]["candidates"]),
                      expected={**EXPECTED, "bad": BAD_SHA}, bad="bad", rule="highest_exec_acc", named=None, seed=0,
                      model=expect.train_cfg["model"]["name"], revision=expect.train_cfg["model"]["revision"])
    gate.write(res, rep)
    _bench(res, expect, cfg)
    serve.write(res, serve.report(res, cfg, expect.criteria))
    session = {"provider": "kaggle", "tag": TAG, "commit": expect.tag_commit, "driver_cuda": 13.0, "gpus": GPUS,
               "cuda_visible_devices": "0", "cuda_device_order": "PCI_BUS_ID", "kernel_python": "3.13.16",
               "kernel_packages": {"torch": "2.11.0+cu130", "transformers": "5.20.2", "peft": "0.21.2",
                                   "safetensors": "0.6.2"},
               "vllm": "0.34.0 2.14.0+cu130 13.0", "ibench": "0.4.1", "cpu_count": 4, "cpu_affinity": [0, 1, 2, 3],
               "steps_min": {"setup": 4.0, "generate": 20.0}, "prereg_sha256": expect.prereg_sha256,
               "failed_step": None, "error": None, "error_tail": None, "session_hours": 1.4,
               "finished_at": "2026-12-14T10:00:00Z"}
    (res / "session.json").write_text(json.dumps(session, indent=2))
    (res / "pip-freeze.txt").write_text("torch==2.11.0+cu130\n")
    (res / "pip-freeze-vllm.txt").write_text("vllm==0.34.0\nibench==0.4.1\n")
    return res


@pytest.fixture(scope="module")
def template(tmp_path_factory, repo):
    expect = land_n51.expectations(repo, TAG)
    return _results(tmp_path_factory.mktemp("n51-template"), expect), expect


@pytest.fixture()
def built(tmp_path, template):
    root, expect = template
    copy = tmp_path / "built" / "n51"
    shutil.copytree(root, copy)
    return copy, expect


def _zip(root: Path, out: Path, prefix: str = "n51", drop=(), extra=()) -> Path:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and rel not in drop and not any(rel.startswith(d + "/") for d in drop):
                z.writestr(f"{prefix}/{rel}", p.read_bytes())
        for name, data in extra:
            z.writestr(name, data)
    return out


def _land(tmp_path, root, expect, repo, **kw):
    target = tmp_path / "target"
    if not target.exists():
        shutil.copytree(repo, target, ignore=shutil.ignore_patterns(".git"))
        shutil.copytree(repo / ".git", target / ".git")
    return land_n51.land(_zip(root, tmp_path / "n51_results.zip", **kw), target, expect=expect)


# ---------- a full run lands ----------


def test_a_valid_zip_lands_in_results_n51(tmp_path, built, repo):
    root, expect = built
    out = _land(tmp_path, root, expect, repo)
    assert out.landed and out.status == "full" and out.problems == [], out.problems
    landed = tmp_path / "target" / "results" / "n51"
    info = json.loads((landed / "LANDING.json").read_text())
    assert set(info) >= set(land_n51.LANDING_KEYS) and info["tool"] == "t2s land --node N5.1"
    assert info["gate_verdict"] == "PASS" and info["default"] == "run-a" and info["blocked_bad"] is True
    assert info["adapter_sha256"] == {**EXPECTED, "bad": BAD_SHA}
    assert "N5.1" in out.log_row and "gate PASS" in out.log_row and "multi-LoRA" in out.log_row
    assert any("test_n51_serve_run.py" in c for c in out.next_commands)


def test_the_session_keys_are_exactly_these():
    assert land_n51.SESSION_KEYS == SESSION_REQUIRED


@pytest.mark.parametrize("key", SESSION_REQUIRED)
def test_a_session_missing_a_key_is_refused(tmp_path, built, repo, key):
    root, expect = built
    _edit(root / "session.json", lambda s: s.pop(key))
    out = _land(tmp_path, root, expect, repo)
    assert not out.landed and any(f"session.json has no {key}" in p for p in out.problems), out.problems


# ---------- untrusted zip ----------


def test_weights_in_the_zip_are_refused(tmp_path, built, repo):
    root, expect = built
    out = _land(tmp_path, root, expect, repo, extra=[("n51/eval/bad/adapter_model.safetensors", b"w")])
    assert not out.landed and any("weights" in p for p in out.problems)


def test_an_unexpected_file_is_refused(tmp_path, built, repo):
    root, expect = built
    out = _land(tmp_path, root, expect, repo, extra=[("n51/raw/n51-base-c1-r0/notes.txt", b"x")])
    assert not out.landed and any("unexpected file" in p for p in out.problems)


def test_an_unknown_raw_run_id_is_refused(tmp_path, built, repo):
    root, expect = built
    out = _land(tmp_path, root, expect, repo, extra=[("n51/raw/n51-turbo-c1-r0/run.json", b"{}")])
    assert not out.landed and any("unexpected file" in p for p in out.problems)


def test_an_existing_results_n51_is_never_overwritten(tmp_path, built, repo):
    root, expect = built
    target = tmp_path / "target"
    shutil.copytree(repo, target)
    (target / "results" / "n51").mkdir(parents=True)
    (target / "results" / "n51" / "x").write_text("x")
    out = land_n51.land(_zip(root, tmp_path / "z.zip"), target, expect=expect)
    assert not out.landed and "never overwritten" in out.problems[0]


# ---------- the contract (one tamper at a time) ----------


def _refused(tmp_path, root, expect, repo, prefix: str):
    out = _land(tmp_path, root, expect, repo)
    assert not out.landed and any(prefix in p for p in out.problems), out.problems


def test_a_tampered_gate_json_is_refused(tmp_path, built, repo):
    root, expect = built
    _edit(root / "gate.json", lambda g: g.update(default="run-qlora"))
    _refused(tmp_path, root, expect, repo, "gate.json")


def test_a_tampered_serving_default_is_refused(tmp_path, built, repo):
    root, expect = built
    _edit(root / "serve_default.json", lambda g: g.update(default="bad"))
    _refused(tmp_path, root, expect, repo, "serve_default.json")


def test_a_tampered_serving_json_is_refused(tmp_path, built, repo):
    root, expect = built
    _edit(root / "serving.json", lambda s: s["overhead"]["multi"]["1"]["p50"].update(e2e=-0.5))
    _refused(tmp_path, root, expect, repo, "serving.json")


def test_a_simulated_raw_run_is_refused(tmp_path, built, repo):
    root, expect = built
    rid = h.read_jsonl(root / "serve_runs.jsonl")[0]["run_id"]
    _edit(root / "raw" / rid / "run.json", lambda r: r.update(simulated=True))
    _refused(tmp_path, root, expect, repo, f"raw/{rid}")


@pytest.mark.parametrize(("key", "value"), [("engine", "sglang"), ("gpu_name", "Tesla P100"),
                                            ("git_sha", "0" * 40), ("model_revision", "0" * 40),
                                            ("provider", "colab")])
def test_a_raw_run_from_elsewhere_is_refused(tmp_path, built, repo, key, value):
    root, expect = built
    rid = h.read_jsonl(root / "serve_runs.jsonl")[0]["run_id"]
    _edit(root / "raw" / rid / "run.json", lambda r: r.update({key: value}))
    _refused(tmp_path, root, expect, repo, f"raw/{rid}/run.json {key}")


def test_a_raw_run_that_breaks_ibenchs_schema_is_refused(tmp_path, built, repo):
    root, expect = built
    rid = h.read_jsonl(root / "serve_runs.jsonl")[0]["run_id"]
    rows = h.read_jsonl(root / "raw" / rid / "requests.jsonl")
    rows[0]["e2e_ms"] = -1.0
    h.write_jsonl(root / "raw" / rid / "requests.jsonl", rows)
    _refused(tmp_path, root, expect, repo, "ibench")


def test_an_adapter_report_with_another_sha256_is_refused(tmp_path, built, repo):
    root, expect = built
    _edit(root / "adapters.json", lambda a: a["adapters"]["run-2gpu"].update(sha256="0" * 64))
    _refused(tmp_path, root, expect, repo, "adapters.json run-2gpu")


def test_an_adapter_report_with_an_extra_adapter_is_refused(tmp_path, built, repo):
    root, expect = built
    _edit(root / "adapters.json", lambda a: a["adapters"].update({"run-b": {"sha256": "1" * 64}}))
    _refused(tmp_path, root, expect, repo, "adapters.json holds")


def test_an_adapter_report_that_failed_is_refused(tmp_path, built, repo):
    root, expect = built
    _edit(root / "adapters.json", lambda a: a.update(ok=False))
    _refused(tmp_path, root, expect, repo, "adapters.json ok")


@pytest.mark.parametrize(("key", "value"), [("source_sha256", "0" * 64), ("corruption", "negated"), ("seed", 1),
                                            ("source", "run-qlora"), ("sha256", EXPECTED["run-a"]), ("label", "x"),
                                            ("scale", 2.0), ("simulated", True)])
def test_a_bad_adapter_record_that_is_not_the_configs_recipe_is_refused(tmp_path, built, repo, key, value):
    root, expect = built
    _edit(root / "bad_adapter.json", lambda b: b.update({key: value}))
    _refused(tmp_path, root, expect, repo, "bad_adapter.json")


def test_an_eval_pass_with_another_row_count_is_refused(tmp_path, built, repo):
    root, expect = built
    for f in ("predictions.jsonl", "generations.jsonl"):
        rows = h.read_jsonl(root / "eval" / "run-qlora" / f)
        h.write_jsonl(root / "eval" / "run-qlora" / f, rows[:-1])
    _refused(tmp_path, root, expect, repo, "eval run-qlora")


@pytest.mark.parametrize(("key", "value"), [("cuda_visible_devices", "0,1"), ("cuda_device_order", "FASTEST_FIRST"),
                                            ("tag", "t2s-n51-v0"), ("commit", "0" * 40), ("prereg_sha256", "0" * 64),
                                            ("cpu_count", 0), ("gpus", ["Tesla P100, 580.178.04, 16280 MiB"])])
def test_a_session_from_elsewhere_is_refused(tmp_path, built, repo, key, value):
    root, expect = built
    _edit(root / "session.json", lambda s: s.update({key: value}))
    _refused(tmp_path, root, expect, repo, "session")


def test_a_prereg_edited_after_the_tag_is_refused(tmp_path, built, repo):
    root, expect = built
    _refused(tmp_path, root, replace(expect, prereg_now_sha256="0" * 64), repo, "prereg")


def test_a_full_run_missing_a_file_is_refused(tmp_path, built, repo):
    root, expect = built
    (root / "gate.json").unlink()
    _refused(tmp_path, root, expect, repo, "missing gate.json")


def test_a_full_run_missing_a_setup_is_refused(tmp_path, built, repo):
    root, expect = built
    rows = h.read_jsonl(root / "serve_runs.jsonl")
    for r in rows:
        if r["setup"] == "base-again":
            shutil.rmtree(root / "raw" / r["run_id"])
    h.write_jsonl(root / "serve_runs.jsonl", [r for r in rows if r["setup"] != "base-again"])
    _refused(tmp_path, root, expect, repo, "base-again")


def test_a_serving_report_that_says_the_bench_is_not_the_plan_is_refused_even_when_it_recomputes(tmp_path, built,
                                                                                                   repo):
    root, expect = built
    rows = h.read_jsonl(root / "serve_runs.jsonl")
    for r in rows:
        if r["setup"] == "base-again":
            shutil.rmtree(root / "raw" / r["run_id"])
    h.write_jsonl(root / "serve_runs.jsonl", [r for r in rows if r["setup"] != "base-again"])
    serve.write(root, serve.report(root, expect.serve_cfg, expect.criteria, expect.train_cfg))
    _refused(tmp_path, root, expect, repo, "serving.json: the bench is not the plan")


# ---------- a failed step lands partial ----------


def _fail(root: Path, step: str) -> None:
    _edit(root / "session.json", lambda s: s.update(failed_step=step, error=f"RuntimeError: step {step} failed"))


def test_a_run_that_failed_at_bench_multi_lands_partial_without_the_later_files(tmp_path, built, repo):
    root, expect = built
    _fail(root, "bench-multi")
    rows = h.read_jsonl(root / "serve_runs.jsonl")
    keep = [r for r in rows if r["setup"] in ("base", "single")]
    for r in rows:
        if r not in keep:
            shutil.rmtree(root / "raw" / r["run_id"])
    h.write_jsonl(root / "serve_runs.jsonl", keep)
    (root / "serving.json").unlink()
    out = _land(tmp_path, root, expect, repo)
    assert out.landed and out.status == "partial", out.problems
    assert "PARTIAL" in out.log_row and "bench-multi" in out.log_row


def test_a_partial_run_holding_a_later_steps_file_is_refused(tmp_path, built, repo):
    root, expect = built
    _fail(root, "generate")  # gate.json is the gate step's (written pass or refused): after generate it is later
    for d in ("raw",):
        shutil.rmtree(root / d)
    for f in ("serve_runs.jsonl", "serving.json"):
        (root / f).unlink()
    out = _land(tmp_path, root, expect, repo)
    assert not out.landed and any("gate.json" in p for p in out.problems), out.problems


def test_a_partial_run_holding_a_later_benchs_raw_run_is_refused(tmp_path, built, repo):
    root, expect = built
    _fail(root, "bench-single")
    rows = h.read_jsonl(root / "serve_runs.jsonl")
    for r in rows:
        if r["setup"] == "base-again":
            shutil.rmtree(root / "raw" / r["run_id"])
    h.write_jsonl(root / "serve_runs.jsonl", [r for r in rows if r["setup"] in ("base", "single")])
    (root / "serving.json").unlink()
    out = _land(tmp_path, root, expect, repo)
    assert not out.landed and any(p.startswith("raw/n51-multi-") and "bench-multi" in p for p in out.problems), \
        out.problems


def test_a_serving_report_after_a_failed_bench_is_refused(tmp_path, built, repo):
    """The last bench failed after writing all its runs: the raw runs are its own, serving.json is a later step's."""
    root, expect = built
    _fail(root, "bench-base-again")
    out = _land(tmp_path, root, expect, repo)
    assert not out.landed and any(p.startswith("serving.json") and "serve-report" in p for p in out.problems), \
        out.problems


def test_a_run_that_failed_at_setup_lands_partial_with_its_session_only(tmp_path, built, repo):
    root, expect = built
    keep = {"session.json", "pip-freeze.txt", "pip-freeze-vllm.txt"}
    for p in sorted(root.iterdir()):
        if p.name not in keep:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    _fail(root, "setup")
    out = _land(tmp_path, root, expect, repo)
    assert out.landed and out.status == "partial", out.problems


@pytest.mark.parametrize("step", list(land_n51.FAILABLE_STEPS))
def test_every_failable_step_is_known(step):
    assert step in ("setup", "vllm-smoke", "prep", "adapters", "corrupt", "generate", "gate", "bench-base",
                    "bench-single", "bench-multi", "bench-base-again", "serve-report", "package")


# ---------- from the tag ----------


def test_expectations_come_from_the_tag(repo):
    e = land_n51.expectations(repo, TAG)
    assert e.tag_commit == _git(repo, "rev-parse", TAG) and e.expected == EXPECTED
    assert e.serve_cfg["serve"]["levels"] == [1, 2] and e.criteria["threshold"] == 0.2
    assert e.n_eval == 3579


def test_a_tag_whose_prereg_has_no_amendment_3_is_refused(tmp_path):
    r = _repo(tmp_path / "r", prereg=h.prereg_without_n51())
    with pytest.raises(land_n51.Refused, match="no measured N5.1 run can have run from this tag"):
        land_n51.expectations(r, TAG)


def test_a_tag_whose_amendment_has_an_unfilled_slot_is_refused(tmp_path):
    r = _repo(tmp_path / "r", prereg=h.prereg_with_n51({**SMALL, "Overhead threshold": "OWNER TO SET"}))
    with pytest.raises(land_n51.Refused, match="Overhead threshold"):
        land_n51.expectations(r, TAG)


def test_the_cli_dispatches_by_node(tmp_path, built, repo, capsys):
    root, _expect = built
    target = tmp_path / "t"
    shutil.copytree(repo, target)
    z = _zip(root, tmp_path / "n51_results.zip")
    code = cli.main(["land", str(z), "--node", "N5.1", "--repo", str(target)])
    assert code == 0, capsys.readouterr().out
    assert (target / "results" / "n51" / "LANDING.json").is_file()


def test_train_config_is_read_at_the_tag(repo):
    assert land_n51.expectations(repo, TAG).train_cfg == train.load_config(ROOT / "configs" / "train" /
                                                                            "lora_1gpu.yaml")


def test_the_compute_log_row_lists_the_levels_in_numeric_order():
    """The real run's row read "c1 ..., c16 ..., c4 ...": serving.json's keys are strings, sorted as text."""
    facts = {"status": "full", "failed_step": None, "tag": TAG, "gate_verdict": "PASS", "default": "run-a",
             "blocked_bad": True, "metric": "e2e", "serving_verdict": "FAIL", "gpus": GPUS, "gpu_name": "Tesla T4",
             "session_hours": 1.228, "finished_at": "2026-12-10T22:51:10Z",
             "multi_overhead_p50": {"1": 1.384, "16": 2.595, "4": 3.313}}
    row = land_n51.compute_log_row(facts)
    assert "c1 +138.4%, c4 +331.3%, c16 +259.5%" in row, row
