"""N5.1 Kaggle notebook: N3.1's step runner reused word for word (its kill path is tested on a real torchrun launch in
tests/test_n31_notebook.py), the clone outside the saved folder (L-20), the CPU count from os.cpu_count() (L-21), one
T4 for every step, ibench installed in the vLLM venv at the pinned tag, the adapters taken from /kaggle/input and
checked, the steps in order with their budgets, and TAG and PREREG_SHA256 left for the owner's answers and the
pre-run review. The last part runs every cell end to end with stand-in tools."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n51_promote_serve.ipynb"
NB31 = ROOT / "notebooks" / "kaggle" / "n31_lora_2gpu.ipynb"
STEPS = ("setup", "vllm-smoke", "prep", "adapters", "corrupt", "generate", "gate", "bench-base", "bench-single",
         "bench-multi", "bench-base-again", "serve-report", "package")
BUDGET = {"setup": 25, "vllm-smoke": 25, "prep": 15, "adapters": 10, "corrupt": 10, "generate": 75, "gate": 20,
          "bench-base": 40, "bench-single": 40, "bench-multi": 40, "bench-base-again": 40, "serve-report": 10,
          "package": 5}
SHARED = ("_process_table", "_descendants", "_live", "_signal_tree", "_stop", "run", "StaleWorkingDir", "measured",
          "hf_token_from_kaggle", "_out", "_pid_max", "_sha256_file")
SHARED_CONSTANTS = ("OUT_TIMEOUT_S", "TAIL_CHARS", "KILL_GRACE_S", "PIPE_JOIN_S", "PID_MAX_PATH", "PY")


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
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            out[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.dump(node.value)
    return out


def _cell(needle: str) -> str:
    return next(src for src, kind in _cells() if kind == "code" and needle in src)


def test_notebook_cells_compile():
    for src, kind in _cells():
        if kind == "code":
            compile("\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))), str(NB), "exec")


def test_the_step_runner_is_n31_s_word_for_word():
    mine, theirs = _defs(_helper_src(NB)), _defs(_helper_src(NB31))
    for name in SHARED + SHARED_CONSTANTS:
        assert name in mine, f"{name} is missing"
        assert mine[name] == theirs[name], f"{name} differs from the N3.1 notebook's: change both, or neither"


def test_the_tag_is_named_and_the_prereg_sha_is_the_committed_amendment_s():
    code = _code()
    assert re.search(r'^TAG = "t2s-n51-v1"', code, re.MULTILINE) and "--branch {TAG}" in code
    m = re.search(r'^PREREG_SHA256 = "([0-9a-f]{64})"', code, re.MULTILINE)
    assert m, "pinned once the owner's Amendment 3 is committed (D-23)"
    assert m.group(1) == hashlib.sha256((ROOT / "docs" / "prereg.md").read_bytes()).hexdigest(), \
        "the notebook pins the committed prereg: a prereg edit needs a new sha and a new review"
    assert "Not runnable yet" not in _cells()[0][0]
    setup = _cell("def setup(")
    assert setup.index("assert got == PREREG_SHA256") < setup.index("pip install"), "the prereg check comes first"


def test_setup_accepts_the_committed_prereg_and_refuses_any_other(tmp_path, monkeypatch):
    """Save & Run All against a stand-in remote whose prereg is the committed file: setup passes the pin. The same
    run with the notebook's pin against another prereg stops at setup before any install."""
    remote_prereg = (ROOT / "docs" / "prereg.md").read_text()
    _ns, out = run_notebook(tmp_path / "ok", monkeypatch, pin=False, prereg=remote_prereg)
    with zipfile.ZipFile(out / "n51_results.zip") as z:
        session = json.loads(z.read("n51/session.json"))
    assert session["failed_step"] is None, session["error"]
    assert session["prereg_sha256"] == hashlib.sha256(remote_prereg.encode()).hexdigest()


def test_ibench_is_installed_in_the_vllm_venv_at_the_pinned_tag():
    pin = re.search(r'"(ibench @ git\+https://github\.com/biplob819/inference-bench@v[\d.]+)"',
                    (ROOT / "pyproject.toml").read_text()).group(1)
    code = _code()
    assert f'IBENCH_SPEC = "{pin}"' in code, "the notebook installs exactly the tag pyproject.toml pins"
    setup = _cell("def setup(")
    line = next(ln for ln in setup.splitlines() if "IBENCH_SPEC" in ln and "install" in ln)
    assert "--python {VENV}/bin/python" in line and "--no-deps" not in line, "ibench brings its own dependencies"
    t2s = next(ln for ln in setup.splitlines() if "--no-deps -e {REPO}" in ln)
    assert "{VENV}" in t2s, "t2s goes into the venv without dependencies (D-3)"
    assert "import ibench, t2s.serve" in setup


def test_the_clone_is_made_outside_the_saved_working_dir():
    code = _code()
    assert 'CLONE_DIR = "/tmp/t2s-clone"' in code and 'REPO = f"{CLONE_DIR}/train-to-serve"' in code
    assert 'OUTDIR = "/kaggle/working"' in code and 'WORK = "/kaggle/working/n51"' in code
    clone = next(ln for ln in code.splitlines() if "git clone" in ln)
    assert "cwd=CLONE_DIR" in clone and "/kaggle/working" not in clone


def test_the_cpu_count_is_os_cpu_count_never_nproc():
    code = _code()
    assert not re.search(r"\bnproc\b(?! --all)", code), "GNU nproc honours OMP_NUM_THREADS (L-21)"
    session = _cell("def write_session(")
    assert "os.cpu_count()" in session and "sched_getaffinity" in session and '"ibench"' in session


def test_one_t4_for_every_step():
    code = _code()
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in code and 'os.environ["OMP_NUM_THREADS"] = "1"' in code
    assert "t2s launch" not in code


def test_the_steps_run_in_order_with_their_budgets():
    m = re.search(r"^BUDGET_MIN = (\{.*?\})", _code(), re.MULTILINE | re.DOTALL)
    budget = ast.literal_eval(m.group(1))
    assert budget == BUDGET and list(budget) == list(STEPS) and sum(budget.values()) == 355
    code = _code()
    pos = [code.index(f'measured("{s}"') for s in STEPS if s not in ("setup", "package")]
    assert pos == sorted(pos)
    assert 'measured("setup", setup)' in code


def test_the_adapters_come_from_kaggle_input_and_are_checked_before_use():
    line = next(ln for ln in _code().splitlines() if 'measured("adapters"' in ln)
    assert "adapters-fetch" in line and "--search /kaggle/input" in line and "--report results/n51/adapters.json" in line
    corrupt = next(ln for ln in _code().splitlines() if 'measured("corrupt"' in ln)
    assert "corrupt-adapter" in corrupt and "--report results/n51/bad_adapter.json" in corrupt


def test_generate_runs_base_every_candidate_and_the_bad_adapter_in_one_engine_under_amendment_3():
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "serve" / "multilora.yaml").read_text())
    line = next(ln for ln in _code().splitlines() if 'measured("generate"' in ln)
    assert "{VENV}/bin/python -m t2s generate" in line and "--prereg n51" in line and "--engine vllm" in line
    assert "--pass base " in line
    for lab in cfg["gate"]["candidates"]:
        assert f"--pass {lab}={{WORK}}/adapters/{lab}" in line
    assert "--pass bad={WORK}/adapters/bad" in line


@pytest.mark.parametrize("setup", ["base", "single", "multi", "base-again"])
def test_each_bench_step_starts_its_own_engine_with_a_deadline_under_its_budget(setup):
    line = next(ln for ln in _code().splitlines() if f'measured("bench-{setup}"' in ln)
    assert f"--setup {setup}" in line and "{VENV}/bin/python -m t2s serve-bench" in line
    assert f"--deadline-s {(BUDGET[f'bench-{setup}'] - 3) * 60}" in line, "ibench stops sending 3 min before the kill"
    assert "--adapters {WORK}/adapters" in line and "--engine vllm" in line


def test_the_report_and_gate_steps():
    code = _code()
    assert re.search(r'measured\("gate", f"\{PY\} -m t2s gate .*--results results/n51', code)
    assert re.search(r'measured\("serve-report", f"\{VENV\}/bin/python -m t2s serve-report .*--results results/n51', code)


def test_no_weights_are_zipped_by_default():
    pkg = _cell("def package(")
    assert "--prefix n51" in pkg and "n51_results.zip" in pkg and "adapters.zip" not in pkg


@pytest.mark.parametrize("stale", ["repo", "work", "results-zip"])
def test_setup_refuses_an_earlier_session_s_files(tmp_path, stale, capsys):
    import importlib.util

    path = tmp_path / "nb_helpers_n51.py"
    path.write_text(_helper_src(NB))
    spec = importlib.util.spec_from_file_location("nb_helpers_n51", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CLONE_DIR, mod.REPO = str(tmp_path / "clone"), str(tmp_path / "clone" / "train-to-serve")
    mod.OUTDIR, mod.WORK = str(tmp_path / "out"), str(tmp_path / "out" / "n51")
    (tmp_path / "out").mkdir()
    if stale == "repo":
        (Path(mod.REPO) / "results" / "n51").mkdir(parents=True)
        (Path(mod.REPO) / "results" / "n51" / "session.json").write_text("{}")
    elif stale == "work":
        (Path(mod.WORK) / "adapters").mkdir(parents=True)
    else:
        (Path(mod.OUTDIR) / "n51_results.zip").write_bytes(b"old")
    exec(compile(_cell("def setup("), "setup-cell", "exec"), vars(mod))  # noqa: S102 - our own cell
    assert mod.FAILED["step"] == "setup" and mod.FAILED.get("stale") is True
    assert "earlier session" in capsys.readouterr().out


# ---------- Save & Run All end to end with stand-in tools ----------

SAVED_OK = {"n51_results.zip", "n51"}


def _fake_tools(tmp: Path, remote: Path, venv: Path) -> dict[str, str]:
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
if "vllm-smoke" in args:
    put(opt("--publish"), {{"problems": []}})
elif "adapters-fetch" in args:
    os.makedirs(opt("--out"), exist_ok=True)
    put(opt("--report"), {{"ok": True}})
elif "corrupt-adapter" in args:
    put(opt("--report"), {{"sha256": "f" * 64}})
elif "generate" in args:
    put("results/n51/eval/base/meta.json", {{"label": "base"}})
elif "gate" in args:
    put("results/n51/gate.json", {{"verdict": "PASS", "default": "run-a", "blocked_bad": True}})
elif "serve-bench" in args:
    with open("results/n51/serve_runs.jsonl", "a") as f:
        f.write(json.dumps({{"setup": opt("--setup")}}) + "\\n")
elif "serve-report" in args:
    put("results/n51/serving.json", {{"verdict": "PASS", "overhead": {{}}}})
""")
    for f in (smi, py, venv / "bin" / "python"):
        f.chmod(0o755)
    return {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_CALLS": str(tmp / "calls.jsonl"),
            "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"url.{remote.as_uri()}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/biplob819/train-to-serve", "PY": str(py)}


def _remote(tmp: Path, prereg: str = "reviewed prereg\n") -> Path:
    remote = tmp / "remote"
    (remote / "docs").mkdir(parents=True)
    (remote / "docs" / "prereg.md").write_text(prereg)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
           "-c", "tag.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "fixture"], ["tag", "t2s-n51-v1"]):
        subprocess.run([*git, *args], cwd=remote, env=env, check=True, capture_output=True)
    return remote


def run_notebook(tmp: Path, monkeypatch, fail: str = "", pin: bool = True, prereg: str = "reviewed prereg\n"):
    import importlib.metadata as md

    import torch

    tmp.mkdir(parents=True, exist_ok=True)
    venv = tmp / "vllmvenv"
    remote = _remote(tmp, prereg)
    env = _fake_tools(tmp, remote, venv)
    py = env.pop("PY")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("FAKE_FAIL", fail)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    for k in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS"):
        monkeypatch.setenv(k, os.environ.get(k, ""))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    real = md.version
    monkeypatch.setattr(md, "version", lambda name: "0.0" if name == "safetensors" else real(name))
    out, clone = tmp / "kaggle-working", tmp / "clone"
    out.mkdir()
    cells = [src.replace("/kaggle/working", str(out)).replace("/tmp/t2s-clone", str(clone))
             .replace("/tmp/vllmvenv", str(venv)) for src, kind in _cells() if kind == "code"]
    ns: dict = {}
    exec(compile(cells[0], "cell helpers", "exec"), ns)  # noqa: S102 - our own notebook
    ns["PY"] = py
    if pin:
        ns["PREREG_SHA256"] = hashlib.sha256((remote / "docs" / "prereg.md").read_bytes()).hexdigest()
    for n, src in enumerate(cells[1:], start=2):
        src = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
        exec(compile(src, f"cell {n}", "exec"), ns)  # noqa: S102 - our own notebook; no cell may raise
    return ns, out


def _calls(tmp: Path) -> list[list[str]]:
    f = tmp / "calls.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


CASES = {"": None, "unpinned": "setup", "adapters-fetch": "adapters", "generate --config": "generate",
         "--setup multi": "bench-multi", "serve-report": "serve-report"}


@pytest.mark.parametrize("fail", list(CASES))
def test_a_run_records_its_failure_zips_the_results_and_leaves_no_clone_in_the_saved_dir(tmp_path, monkeypatch, fail):
    _ns, out = run_notebook(tmp_path, monkeypatch, fail="" if fail == "unpinned" else fail, pin=fail != "unpinned")
    saved = sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))
    assert not [p for p in saved if ".git" in p.split("/") or "results" in p.split("/")], saved
    assert {p.split("/")[0] for p in saved} <= SAVED_OK and "n51_results.zip" in saved, saved
    with zipfile.ZipFile(out / "n51_results.zip") as z:
        session = json.loads(z.read("n51/session.json"))
        names = z.namelist()
    assert all(n.startswith("n51/") for n in names)
    assert session["failed_step"] == CASES[fail], session["error"]
    benches = [c[c.index("--setup") + 1] for c in _calls(tmp_path) if "serve-bench" in c]
    if fail == "":
        assert benches == ["base", "single", "multi", "base-again"]
        assert "n51/serving.json" in names and "n51/gate.json" in names
    if fail == "--setup multi":
        assert benches == ["base", "single", "multi"], "a failed bench skips the later ones"
    if fail == "unpinned":
        assert "PREREG_SHA256" in session["error"] or "sha256" in session["error"]
        assert [c for c in _calls(tmp_path) if c[:2] == ["-m", "t2s"] and c[2] != "bundle"] == []
