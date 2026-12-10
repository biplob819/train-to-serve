"""N4.1 Kaggle notebook: N3.1's step runner reused word for word (its kill path is tested on a real torchrun launch in
tests/test_n31_notebook.py, so the functions here must be the same source), the clone outside the saved folder
(L-20), the CPU count from os.cpu_count() (L-21), one T4 for every step, bitsandbytes pinned and installed without
dependencies, quant-check and both peft-checks in setup, the steps in order with their budgets (the full fine-tune
memory-fit probe after the report, D-19), and the prereg sha256 pinned to the committed prereg with the owner's
Amendment 2 (D-18)."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from t2s import cli, train

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n41_lora_vs_qlora.ipynb"
NB31 = ROOT / "notebooks" / "kaggle" / "n31_lora_2gpu.ipynb"
STEPS = ("setup", "vllm-smoke", "prep", "train-qlora", "train-lora", "generate", "report", "full-fit", "package")
SHARED = ("_process_table", "_descendants", "_live", "_signal_tree", "_stop", "run", "StaleWorkingDir", "measured",
          "hf_token_from_kaggle", "_out", "_pid_max", "_sha256_file")
SHARED_CONSTANTS = ("OUT_TIMEOUT_S", "TAIL_CHARS", "KILL_GRACE_S", "PIPE_JOIN_S", "PID_MAX_PATH", "PY")


def prereg_n41_era() -> str:
    """docs/prereg.md as tag t2s-n41-v1 has it: the committed file with N5.1's Amendment 3 (D-23) cut off. Its sha256 is
    still the notebook's pinned 4a0f6a76..., checked against `git show t2s-n41-v1:docs/prereg.md`."""
    return (ROOT / "docs" / "prereg.md").read_text().split("\n## Amendment 3: N5.1", 1)[0]


def _cells(nb: Path = NB):
    doc = json.loads(nb.read_text())
    assert doc["metadata"]["kaggle"] == {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}
    return [("".join(c["source"]), c["cell_type"]) for c in doc["cells"]]


def _code(nb: Path = NB) -> str:
    lines = "\n".join(src for src, kind in _cells(nb) if kind == "code").splitlines()
    return "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))


def _helper_src(nb: Path) -> str:
    return next(src for src, kind in _cells(nb) if kind == "code" and "def measured(" in src)


def _defs(src: str) -> dict[str, str]:
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            out[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.dump(node.value)
    return out


def _budget() -> dict:
    m = re.search(r"^BUDGET_MIN = (\{.*?\})", _code(), re.MULTILINE | re.DOTALL)
    return eval(m.group(1))  # a literal dict in our own notebook


def _cell_index(needle: str) -> int:
    return next(i for i, (src, kind) in enumerate(_cells()) if kind == "code" and needle in src)


def _helpers(tmp_path):
    path = tmp_path / "nb_helpers_n41.py"
    path.write_text(_helper_src(NB))
    spec = importlib.util.spec_from_file_location("nb_helpers_n41", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CLONE_DIR, mod.REPO = str(tmp_path / "clone"), str(tmp_path / "clone" / "train-to-serve")
    mod.OUTDIR, mod.WORK = str(tmp_path / "out"), str(tmp_path / "out" / "n41")
    (tmp_path / "out").mkdir()
    return mod


def test_notebook_cells_compile():
    for src, kind in _cells():
        if kind == "code":
            compile("\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))), str(NB), "exec")


def test_the_step_runner_is_n31_s_word_for_word():
    mine, theirs = _defs(_helper_src(NB)), _defs(_helper_src(NB31))
    for name in SHARED + SHARED_CONSTANTS:
        assert name in mine, f"{name} is missing"
        assert mine[name] == theirs[name], f"{name} differs from the N3.1 notebook's: change both, or neither"


def test_the_tag_is_pinned_and_the_prereg_sha_is_the_committed_amendment_s():
    code = _code()
    assert re.search(r'^TAG = "t2s-n41-v1"', code, re.MULTILINE) and "--branch {TAG}" in code
    m = re.search(r'^PREREG_SHA256 = "([0-9a-f]{64})"', code, re.MULTILINE)
    assert m, "pinned once the owner's Amendment 2 is committed (D-18)"
    assert m.group(1) == hashlib.sha256(prereg_n41_era().encode()).hexdigest(), \
        "the notebook pins the committed prereg: a prereg edit needs a new sha and a new review"
    assert "Not runnable yet" not in _cells()[0][0]
    setup = _cells()[_cell_index("def setup(")][0]
    assert setup.index("assert got == PREREG_SHA256") < setup.index("pip install"), "the prereg check comes first"


def test_the_clone_is_made_outside_the_saved_working_dir():
    code = _code()
    assert 'CLONE_DIR = "/tmp/t2s-clone"' in code and 'REPO = f"{CLONE_DIR}/train-to-serve"' in code
    assert 'OUTDIR = "/kaggle/working"' in code and 'WORK = "/kaggle/working/n41"' in code
    clone = next(ln for ln in code.splitlines() if "git clone" in ln)
    assert "cwd=CLONE_DIR" in clone and "/kaggle/working" not in clone


def test_the_cpu_count_is_os_cpu_count_never_nproc():
    code = _code()
    assert not re.search(r"\bnproc\b(?! --all)", code), "GNU nproc honours OMP_NUM_THREADS (L-21)"
    session = _cells()[_cell_index("def write_session(")][0]
    assert "os.cpu_count()" in session and "sched_getaffinity" in session


def test_one_t4_for_every_step_and_one_thread_per_process():
    code = _code()
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in code and "0,1" not in code
    assert 'os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"' in code
    assert 'os.environ["OMP_NUM_THREADS"] = "1"' in code
    assert "t2s launch" not in code, "no multi-process step in N4.1"


def test_setup_installs_pinned_bitsandbytes_and_checks_both_paths_on_the_kernel():
    setup = _cells()[_cell_index("def setup(")][0].split("def setup(")[1]
    assert re.search(r'^BNB_SPEC = "bitsandbytes==0\.50\.2"', _code(), re.MULTILINE)
    i_bnb = setup.index('{PY} -m pip install -q --no-deps "{BNB_SPEC}"')
    i_un = setup.index("pip uninstall -y -q torchao")
    i_q = setup.index("-m t2s peft-check --config configs/train/qlora_1gpu.yaml")
    i_l = setup.index("-m t2s peft-check --config configs/train/lora_1gpu.yaml")
    i_qc = setup.index("-m t2s quant-check --config configs/train/qlora_1gpu.yaml --out results/n41/quant_check.json")
    i_venv = setup.index("uv venv")
    assert i_bnb < i_qc and i_un < i_q < i_qc and i_un < i_l and i_qc < i_venv
    assert 'KERNEL["torchao_removed"]' in setup and '"bitsandbytes"' in setup
    assert "assert torch.cuda.is_available()" in setup and "4, 56" in setup
    assert "{VENV}/bin/python -m t2s peft-check --config configs/train/lora_1gpu.yaml" in setup


def test_every_measured_train_needs_the_n41_amendment():
    lines = [ln for ln in _code().splitlines() if " train --config " in ln]
    assert len(lines) == 2
    for ln in lines:
        cfg = re.search(r"--config (\S+)", ln).group(1)
        assert train.load_config(ROOT / cfg).get("prereg_amendment") == "n41" or "--prereg n41" in ln, ln


def test_the_steps_run_in_order():
    order = [_cell_index('measured("setup", setup)'), _cell_index('measured("vllm-smoke"'),
             _cell_index('measured("prep"'), _cell_index('measured("train-qlora"'),
             _cell_index('measured("train-lora"'), _cell_index('measured("generate"'),
             _cell_index('measured("report"'), _cell_index('measured_after_failure("full-fit"'),
             _cell_index("session = write_session()"),
             _cell_index("package()\nbanner()")]
    assert order == sorted(order) and len(set(order)) == len(order)


def test_every_step_has_a_budget_and_the_training_steps_room_over_their_guard():
    b = _budget()
    assert tuple(b) == STEPS
    assert sum(b.values()) == 515, "8.58 h at most (spec.md, Run plan)"
    assert b["full-fit"] == 15
    for step, cfg in (("train-lora", "configs/train/lora_1gpu.yaml"), ("train-qlora", "configs/train/qlora_1gpu.yaml")):
        assert b[step] * 60 - train.load_config(ROOT / cfg)["train"]["time_budget_s"] >= 40 * 60, step


def test_the_eval_runs_three_passes_on_one_vllm_engine_and_the_report_scores_them():
    gen = next(ln for ln in _code().splitlines() if 'measured("generate"' in ln)
    assert "{VENV}/bin/python -m t2s generate" in gen and "--engine vllm" in gen
    assert re.findall(r"--pass (\S+?)(?:=|\s|\")", gen) == ["base", "run-lora", "run-qlora"]
    rep = next(ln for ln in _code().splitlines() if 'measured("report"' in ln)
    assert "-m t2s method-report" in rep and "--config-qlora configs/train/qlora_1gpu.yaml" in rep


def test_the_full_fine_tune_probe_runs_after_the_report_on_the_kernel():
    """D-19: after the report, so a probe failure cannot cost the LoRA-vs-QLoRA results; Kaggle's own Python."""
    ln = next(ln for ln in _code().splitlines() if 'measured_after_failure("full-fit"' in ln)
    assert "{PY} -m t2s full-fit --config configs/train/fullfit_0p5b.yaml --data data/processed" in ln
    assert "--out results/n41/full_fit.json" in ln and "VENV" not in ln


def test_every_t2s_command_in_the_notebook_parses():
    parser = cli.build_parser()
    commands = re.findall(r"-m t2s ([^\"\n]+)", _code())
    for cmd in commands:
        parser.parse_args(shlex.split(re.sub(r"\{([^}]*)\}", "X", cmd)))
    subs = {shlex.split(c)[0] for c in commands}
    assert {"prep", "train", "generate", "method-report", "bundle", "peft-check", "quant-check",
            "vllm-smoke", "full-fit"} <= subs, subs


def test_the_results_zip_is_n41_and_the_adapters_stay_out_of_it():
    code = _code()
    assert "n41_results.zip" in code and "--prefix n41" in code and "n31_results.zip" not in code
    assert "n41_adapters.zip" in code and "run-*/adapter" in code


def test_a_failed_step_still_writes_the_session_record_and_the_zip(tmp_path):
    mod = _helpers(tmp_path)
    results = Path(mod.REPO) / "results" / "n41"
    results.mkdir(parents=True)
    (results / "smoke.json").write_text("{}")
    (results / "weights.safetensors").write_text("x")
    mod.FAILED = {"step": "train-qlora", "error": "RuntimeError: boom", "tail": ["x"]}
    s = mod.write_session()
    import os

    assert s["failed_step"] == "train-qlora" and s["cpu_count"] == os.cpu_count()
    assert s["cuda_visible_devices"] == "0" and "cpu_affinity" in s
    saved = json.loads((results / "session.json").read_text())
    assert saved["failed_step"] == "train-qlora" and saved["prereg_sha256"] is None
    mod.package()  # t2s is not installed in the stand-in repo: the notebook zips results/n41 by hand
    with zipfile.ZipFile(Path(mod.OUTDIR) / "n41_results.zip") as z:
        names = z.namelist()
    assert "n41/session.json" in names and "n41/smoke.json" in names
    assert not any(n.endswith(".safetensors") for n in names)
    mod.banner()


def test_setup_refuses_an_earlier_session_s_files(tmp_path):
    mod = _helpers(tmp_path)
    assert mod.stale_outputs() == []
    Path(mod.WORK).mkdir(parents=True)
    (Path(mod.WORK) / "x").write_text("x")
    (Path(mod.OUTDIR) / "n41_results.zip").write_text("x")
    found = mod.stale_outputs()
    assert mod.WORK in found and f"{mod.OUTDIR}/n41_results.zip" in found


@pytest.mark.parametrize("step", STEPS[:-1])
def test_every_step_goes_through_measured(step):
    code = _code()
    if step == "setup":
        assert 'measured("setup", setup)' in code
    elif step == "full-fit":  # review minor 4: measured() unless an earlier step it does not need failed
        assert re.search(r'measured_after_failure\("full-fit", f"', code)
        assert "    if FAILED is None:\n        return measured(step, what, cwd)" in _helper_src(NB)
    else:
        assert re.search(rf'measured\("{step}", f"', code), step


@pytest.mark.parametrize("stale", ["repo", "work", "results-zip", "adapters-zip"])
def test_setup_refuses_an_earlier_session_s_files_and_writes_over_none_of_them(tmp_path, stale, capsys):
    mod = _helpers(tmp_path)
    if stale == "repo":
        (Path(mod.REPO) / "results" / "n41").mkdir(parents=True)
        (Path(mod.REPO) / "results" / "n41" / "session.json").write_text('{"old": true}')
    elif stale == "work":
        (Path(mod.WORK) / "run-lora").mkdir(parents=True)
    else:
        (Path(mod.OUTDIR) / f"n41_{stale.split('-')[0]}.zip").write_bytes(b"old")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and not p.name.startswith("nb_helpers")}
    cell = next(src for src, kind in _cells() if kind == "code" and "def setup(" in src)
    exec(compile(cell, "setup-cell", "exec"), vars(mod))  # noqa: S102 - our own cell; it refuses before any command
    assert mod.FAILED["step"] == "setup" and mod.FAILED.get("stale") is True
    for src in [src for src, kind in _cells() if kind == "code"][-2:]:
        exec(compile(src, "tail-cell", "exec"), vars(mod))  # noqa: S102 - the session and package cells, then banner
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and not p.name.startswith("nb_helpers")}
    assert after == before
    assert "earlier session" in capsys.readouterr().out


# ---------- review minors 4 and 6: Save & Run All end to end with stand-in tools (N3.1's test, ported) ----------

SAVED_OK = {"n41_results.zip", "n41_adapters.zip", "n41"}  # what a run may leave in /kaggle/working


def _fake_tools(tmp: Path, remote: Path, venv: Path) -> dict[str, str]:
    """nvidia-smi and a kernel Python (also the vLLM venv's) that record each call and stand in for every t2s step,
    failing the one FAKE_FAIL names; `t2s bundle` and pip run as no-ops or for real as in N3.1's test."""
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'NVIDIA-SMI 580.0  Driver Version: 580.178.04  CUDA Version: 13.0'\n"
                   "echo 'Tesla T4, 580.178.04, 15360 MiB'\n")
    impl = tmp / "kernel_python_impl.py"
    py = bin_dir / "kernel-python"
    py.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(impl))} "$@"\n')
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text(py.read_text())
    impl.write_text(f"""import json, os, subprocess, sys
args = sys.argv[1:]
line = " ".join(args)
with open(os.environ["FAKE_CALLS"], "a") as f:
    f.write(json.dumps(args) + "\\n")
fail = os.environ.get("FAKE_FAIL")
if fail and fail in line:
    print("fake failure in", fail, flush=True)
    sys.exit(1)
if args[:3] == ["-m", "t2s", "bundle"]:
    sys.exit(subprocess.call([{sys.executable!r}, *args]))
if args[:2] in (["-m", "pip"], ["-m", "uv"]) or args[:1] == ["-c"]:
    sys.exit(0)
def opt(name):
    return args[args.index(name) + 1] if name in args else None
def put(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(obj, open(path, "w"))
if "quant-check" in args:
    put(opt("--out"), {{"ok": True}})
elif "vllm-smoke" in args:
    put(opt("--publish"), {{"problems": []}})
elif "train" in args:
    put(f"results/n41/runs/{{opt('--label')}}/train_summary.json", {{"label": opt("--label")}})
    os.makedirs(f"{{opt('--out')}}/adapter", exist_ok=True)
    open(f"{{opt('--out')}}/adapter/adapter_model.safetensors", "wb").write(b"w")
    os.makedirs(opt("--checkpoints"), exist_ok=True)
elif "generate" in args:
    put("results/n41/eval/base/meta.json", {{"label": "base"}})
elif "method-report" in args:
    put("results/n41/methods.json", {{"verdict": "PASS", "qlora_vs_lora": {{}}, "runs": {{}}}})
elif "full-fit" in args:
    put(opt("--out"), {{"fits": True}})
""")
    for f in (smi, py, venv / "bin" / "python"):
        f.chmod(0o755)
    return {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_CALLS": str(tmp / "calls.jsonl"),
            "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"url.{remote.as_uri()}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/biplob819/train-to-serve", "PY": str(py)}


def _remote(tmp: Path, prereg: str) -> Path:
    remote = tmp / "remote"
    (remote / "docs").mkdir(parents=True)
    (remote / "docs" / "prereg.md").write_text(prereg)
    (remote / "results" / "n21").mkdir(parents=True)
    (remote / "results" / "n21" / "README").write_text("committed results live in the clone\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
           "-c", "tag.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "fixture"], ["tag", "t2s-n41-v1"]):
        subprocess.run([*git, *args], cwd=remote, env=env, check=True, capture_output=True)
    return remote


def run_notebook(tmp: Path, monkeypatch, fail: str = "", prereg: str | None = None):
    """Every code cell after the helpers, in order, as Save & Run All would, with /kaggle/working, the clone folder,
    the vLLM venv and the GPU tools swapped for local stand-ins. No cell may raise."""
    import importlib.metadata as md

    import torch

    prereg = prereg_n41_era() if prereg is None else prereg
    venv = tmp / "vllmvenv"
    env = _fake_tools(tmp, _remote(tmp, prereg), venv)
    py = env.pop("PY")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("FAKE_FAIL", fail)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    for k in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS"):
        monkeypatch.setenv(k, os.environ.get(k, ""))  # the helpers cell sets them; restored after the test
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    real = md.version
    monkeypatch.setattr(md, "version", lambda name: "0.50.2" if name == "bitsandbytes" else real(name))
    out, clone = tmp / "kaggle-working", tmp / "clone"
    out.mkdir()
    cells = [src.replace("/kaggle/working", str(out)).replace("/tmp/t2s-clone", str(clone))
             .replace("/tmp/vllmvenv", str(venv)) for src, kind in _cells() if kind == "code"]
    ns: dict = {}
    exec(compile(cells[0], "cell helpers", "exec"), ns)  # noqa: S102 - our own notebook
    ns["PY"] = py
    for n, src in enumerate(cells[1:], start=2):
        src = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
        exec(compile(src, f"cell {n}", "exec"), ns)  # noqa: S102 - our own notebook; no cell may raise
    return ns, out


def _calls(tmp: Path) -> list[list[str]]:
    f = tmp / "calls.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


# failed step -> does the probe still run?
CASES = {"": (None, True), "prereg": ("setup", False), "vllm-smoke": ("vllm-smoke", False), "prep --source": ("prep", False),
         "qlora_1gpu.yaml --data": ("train-qlora", True), "generate --config": ("generate", True),
         "method-report": ("report", True), "full-fit": ("full-fit", True)}


@pytest.mark.parametrize("fail", list(CASES))
def test_a_run_leaves_no_clone_and_no_git_in_the_saved_working_dir(tmp_path, monkeypatch, fail):
    prereg = prereg_n41_era().replace("-2 points", "-3 points") if fail == "prereg" else None
    ns, out = run_notebook(tmp_path, monkeypatch, fail="" if fail == "prereg" else fail, prereg=prereg)
    saved = sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))
    assert not [p for p in saved if ".git" in p.split("/") or "results" in p.split("/")], saved
    assert {p.split("/")[0] for p in saved} <= SAVED_OK and "n41_results.zip" in saved, saved
    assert (Path(ns["REPO"]) / ".git").is_dir(), "the clone itself is still made, outside the saved folder"
    with zipfile.ZipFile(out / "n41_results.zip") as z:
        session = json.loads(z.read("n41/session.json"))
        names = z.namelist()
        assert all(n.startswith("n41/") for n in names)
    want, probe_runs = CASES[fail]
    assert session["failed_step"] == want, session["error"]
    ran = any(c[:3] == ["-m", "t2s", "full-fit"] for c in _calls(tmp_path))
    assert ran is probe_runs, f"the probe {'should' if probe_runs else 'should not'} run after a failure at {want}"
    assert ("n41/full_fit.json" in names) is (probe_runs and fail != "full-fit")
    assert session["full_fit_error"] is None, "the stand-in probe never fails after another failure"
    if fail == "prereg":
        assert "sha256" in session["error"] and ns["PREREG_SHA256"] in session["error"]
        steps = [c for c in _calls(tmp_path) if c[:2] == ["-m", "t2s"] and c[2] != "bundle"]
        assert steps == [], "nothing is run on an unreviewed prereg"
    else:
        assert session["prereg_sha256"] == ns["PREREG_SHA256"]


def test_a_probe_failure_after_an_earlier_failure_is_recorded_apart(tmp_path, monkeypatch):
    """The session's failed_step stays the first failure; the probe's own error goes to full_fit_error."""
    ns, out = run_notebook(tmp_path, monkeypatch, fail="method-report")
    with zipfile.ZipFile(out / "n41_results.zip") as z:
        assert json.loads(z.read("n41/session.json"))["full_fit_error"] is None
    ns["FAILED"] = {"step": "report", "error": "x", "tail": [], "stale": False}
    ns["FULL_FIT_ERROR"] = None
    ns["BUDGET_MIN"]["full-fit"] = 1
    os.environ["FAKE_FAIL"] = "full-fit"
    assert ns["measured_after_failure"]("full-fit", f"{ns['PY']} -m t2s full-fit --out x") is False
    assert ns["FAILED"]["step"] == "report" and "full-fit" in ns["FULL_FIT_ERROR"]
    assert ns["write_session"]()["full_fit_error"] == ns["FULL_FIT_ERROR"]
