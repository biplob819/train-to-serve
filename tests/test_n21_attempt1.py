"""N2.1 Kaggle attempt 1 (kernel version 1, tag t2s-n21-v2) and pre-run review 3: the fixes for tag t2s-n21-v3.

Attempt 1 failed at train-run-a after 0.26 min: `get_peft_model` raised in the kernel's python3.13 environment,
"Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported"
(peft 0.21.2's is_torchao_available, called by dispatch_torchao for every nn.Linear it wraps). torchao 0.10.0 is
preinstalled on Kaggle's image (pip-freeze.txt); setup installed none of it. The fix: setup removes torchao from the
kernel (nothing here uses it; peft treats an absent torchao as optional), then runs the real LoRA path
(`t2s peft-check`: prepare_model with the run's config on a tiny CPU model) in the kernel and in the vLLM venv, so a
broken peft or optional-dependency stack fails setup within a minute instead of training after the smoke.

Review 3's minors: CUDA_DEVICE_ORDER, a timeout on _out(), a bundle failure after a full run recorded as failed_step
package, installs with `{PY} -m pip`, Save & Run All in the first cell, setup refusing an earlier session's files."""
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest
from n21_helpers import SMOKE

from t2s import cli, train

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n21_lora_1gpu.ipynb"
REAL = ROOT / "configs" / "train" / "lora_1gpu.yaml"
SPEC = (ROOT / "specs" / "N2.1-lora-1gpu-baseline" / "spec.md").read_text()
KAGGLE_ERROR = ("Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are "
                "supported")


def _cells():
    return [("".join(c["source"]), c["cell_type"]) for c in json.loads(NB.read_text())["cells"]]


def _code() -> str:
    lines = "\n".join(src for src, kind in _cells() if kind == "code").splitlines()
    return "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))


def _setup_src() -> str:
    cell = next(src for src, kind in _cells() if kind == "code" and "def setup(" in src)
    return cell.split("def setup(")[1].split('\nmeasured("setup", setup)')[0]


def _helpers(tmp_path):
    """The notebook's first code cell as a module, pointed at tmp_path instead of /kaggle/working."""
    src = next(src for src, kind in _cells() if kind == "code" and "def measured(" in src)
    path = tmp_path / "nb_helpers.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("nb_helpers_a1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REPO, mod.OUTDIR, mod.WORK = str(tmp_path / "repo"), str(tmp_path / "out"), str(tmp_path / "work")
    (tmp_path / "out").mkdir()
    return mod


def _fake_torchao(tmp_path: Path) -> Path:
    """A torchao that looks installed and new enough, and breaks when imported from. With this suite's transformers
    (5.26) it breaks at import, earlier than Kaggle's failure did; the exact Kaggle path is the `kaggle-error` case."""
    site = tmp_path / "fake-site"
    pkg = site / "torchao"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("__version__ = '0.17.0'\n")
    (pkg / "utils.py").write_text("raise ImportError('broken torchao: stand-in for Kaggle torchao 0.10.0')\n")
    info = site / "torchao-0.17.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: torchao\nVersion: 0.17.0\n")
    return site


# ---------- the root cause: the real LoRA path, checked in setup ----------


def test_peft_check_runs_the_real_lora_path_with_the_run_config_on_the_cpu_within_a_minute(capsys, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    start = time.monotonic()
    assert cli.main(["peft-check", "--config", str(REAL)]) == 0
    assert time.monotonic() - start < 60
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    cfg = train.load_config(REAL)
    assert report["ok"] is True and report["problems"] == []
    assert report["lora_modules"] == train.PEFT_CHECK_MODEL["num_hidden_layers"] * len(cfg["lora"]["target_modules"])
    assert report["r"] == cfg["lora"]["r"] == 16 and report["alpha"] == cfg["lora"]["alpha"] == 32
    assert set(report["target_modules"]) == set(cfg["lora"]["target_modules"])
    for name in ("torch", "transformers", "peft", "torchao"):
        assert name in report["versions"]
    assert report["wall_s"] < 60


def test_peft_check_calls_prepare_model_with_the_run_config(monkeypatch, capsys):
    seen = []
    real = train.prepare_model

    def spy(base, cfg):
        seen.append(cfg)
        return real(base, cfg)

    monkeypatch.setattr(train, "prepare_model", spy)
    assert cli.main(["peft-check", "--config", str(REAL)]) == 0
    assert seen == [train.load_config(REAL)], "the run's own config, unchanged"


def test_peft_check_fails_on_the_exact_kaggle_error(monkeypatch):
    """peft 0.21.2 raised in is_torchao_available, called by dispatch_torchao; peft 0.22 only warns, so the suite's
    peft is made to raise the same way."""
    import peft.tuners.lora.torchao as lora_torchao

    def kaggle(*a, **k):
        raise ImportError(KAGGLE_ERROR)

    monkeypatch.setattr(lora_torchao, "is_torchao_available", kaggle)
    with pytest.raises(ImportError, match="incompatible version of torchao"):
        cli.main(["peft-check", "--config", str(REAL)])


def test_peft_check_reports_a_target_module_that_got_no_lora_layer():
    """peft accepts a target list where only some names match; the check counts LoRA layers per target."""
    cfg = train.load_config(REAL)
    cfg["lora"]["target_modules"] = ["q_proj", "not_a_module_name"]
    report = train.peft_check(cfg)
    assert report["ok"] is False and any(p.startswith("not_a_module_name: 0 LoRA layers") for p in report["problems"])
    assert not any(p.startswith("q_proj") for p in report["problems"])


def test_peft_check_reports_a_wrong_rank():
    cfg = train.load_config(REAL)
    real = train.lora_config

    def rank_8(c):
        lc = real(c)
        lc.r = 8
        return lc

    import unittest.mock

    with unittest.mock.patch.object(train, "lora_config", rank_8):
        report = train.peft_check(cfg)
    assert report["ok"] is False and any("rank 8" in p for p in report["problems"]), report["problems"]


def test_peft_check_names_each_problem(monkeypatch):
    cfg = train.load_config(REAL)
    real = train.prepare_model

    def frozen(base, c):
        model = real(base, c)
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    monkeypatch.setattr(train, "prepare_model", frozen)
    report = train.peft_check(cfg)
    assert report["ok"] is False and any("no trainable" in p for p in report["problems"]), report["problems"]


# The Kaggle error, raised where peft 0.21.2 raised it (dispatch_torchao -> is_torchao_available), in a subprocess.
KAGGLE_PATCH = ("import peft.tuners.lora.torchao as t\n"
                "def kaggle(*a, **k):\n"
                f"    raise ImportError({KAGGLE_ERROR!r})\n"
                "t.is_torchao_available = kaggle\n"
                "import sys\nfrom t2s import cli\nsys.exit(cli.main(sys.argv[1:]))\n")


@pytest.mark.parametrize("kind", ["kaggle-error", "broken-package"])
def test_a_broken_torchao_fails_setup_through_the_notebook_wrapper(tmp_path, monkeypatch, kind):
    """The whole chain as setup runs it: a subprocess in its own process group, recorded as failed_step setup, and
    the later steps skipped."""
    ns = _helpers(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    py, cfg = shlex.quote(sys.executable), shlex.quote(str(REAL))
    if kind == "kaggle-error":
        cmd = f"{py} -c {shlex.quote(KAGGLE_PATCH)} peft-check --config {cfg}"
    else:
        cmd = f"PYTHONPATH={shlex.quote(str(_fake_torchao(tmp_path)))} {py} -m t2s peft-check --config {cfg}"
    start = time.monotonic()
    assert ns.measured("setup", lambda: ns.run("setup", cmd, cwd=str(ROOT))) is False
    assert time.monotonic() - start < 60
    tail = "\n".join(ns.FAILED["tail"])
    assert ns.FAILED["step"] == "setup" and "torchao" in tail
    if kind == "kaggle-error":
        assert KAGGLE_ERROR in tail and "dispatch_torchao" in tail and "get_peft_model" in tail
    assert ns.measured("vllm-smoke", "touch ran", cwd=str(tmp_path)) is False and not (tmp_path / "ran").exists()


def test_without_the_broken_torchao_the_same_command_passes(tmp_path, monkeypatch):
    ns = _helpers(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert ns.measured("setup", lambda: ns.run("setup", f"{shlex.quote(sys.executable)} -m t2s peft-check --config {shlex.quote(str(REAL))}",
                                               cwd=str(ROOT))) is True


def test_setup_removes_torchao_then_runs_the_peft_check_in_the_kernel_and_in_the_vllm_venv():
    setup = _setup_src()
    uninstall = setup.index('run("setup", f"{PY} -m pip uninstall -y -q torchao")')
    gone = setup.index("find_spec('torchao') is None")
    kernel = setup.index('run("setup", f"{PY} -m t2s peft-check --config configs/train/lora_1gpu.yaml")')
    venv = setup.index('run("setup", f"{VENV}/bin/python -m t2s peft-check --config configs/train/lora_1gpu.yaml")')
    first_venv_step = setup.index("uv venv")
    t2s_in_venv = setup.index("--no-deps -e {REPO}")
    assert uninstall < gone < kernel < first_venv_step < t2s_in_venv < venv
    assert setup.index("pip install -q --no-deps -e .") < uninstall, "after the installs"
    assert '"torchao_removed"' in setup, "the version that was removed is recorded in session.json"


def test_the_torchao_removal_is_recorded_with_the_kernel_packages(tmp_path):
    ns = _helpers(tmp_path)
    ns.KERNEL = {"torch": "2.11.0+cu130", "transformers": "5.20.2", "peft": "0.21.2", "torchao_removed": "0.10.0"}
    session = ns.write_session()
    saved = json.loads((tmp_path / "repo" / "results" / "n21" / "session.json").read_text())
    assert session["kernel_packages"]["torchao_removed"] == saved["kernel_packages"]["torchao_removed"] == "0.10.0"


# ---------- review 3 minors ----------


def test_cuda_devices_are_numbered_in_pci_order_like_nvidia_smi():
    code = _code()
    order = code.index('os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"')
    assert order < code.index('os.environ["CUDA_VISIBLE_DEVICES"] = "0"')


def test_out_has_a_timeout_and_kills_the_whole_process_group(tmp_path):
    ns = _helpers(tmp_path)
    assert ns._out("echo hi") == "hi"
    start = time.monotonic()
    assert ns._out(f"sleep 30 & echo $! > {tmp_path}/child.pid; wait", timeout=1) == ""
    assert time.monotonic() - start < 15
    pid = int((tmp_path / "child.pid").read_text())
    deadline = time.time() + 10
    alive = True
    while alive and time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
            break
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                               check=False).stdout.strip()
        alive = state != "" and not state.startswith("Z")
        time.sleep(0.05)
    assert not alive, "the grandchild outlived the timeout"
    assert 10 <= ns.OUT_TIMEOUT_S <= 300


def test_a_bundle_failure_after_every_step_passed_is_recorded_as_failed_step_package(tmp_path, capsys):
    ns = _helpers(tmp_path)
    results = tmp_path / "repo" / "results" / "n21"
    results.mkdir(parents=True)
    (results / "smoke.json").write_text(json.dumps(SMOKE))
    for step in ("setup", "vllm-smoke", "prep", "train-run-a", "train-run-b", "generate", "score"):
        assert ns.measured(step, "true", cwd=str(tmp_path))
    assert ns.write_session()["failed_step"] is None
    ns.PY = str(tmp_path / "no-python")  # t2s bundle cannot run
    ns.package()
    ns.banner()
    with zipfile.ZipFile(tmp_path / "out" / "n21_results.zip") as z:
        rec = json.loads(z.read("n21/session.json"))
        assert "n21/smoke.json" in z.namelist()
    assert rec["failed_step"] == "package" and "package" in rec["error"] and rec["error_tail"] is not None
    assert "FAILED at step package" in capsys.readouterr().out


def test_an_earlier_failure_is_kept_when_the_bundle_also_fails(tmp_path):
    ns = _helpers(tmp_path)
    (tmp_path / "repo" / "results" / "n21").mkdir(parents=True)
    assert not ns.measured("prep", "exit 4", cwd=str(tmp_path))
    ns.write_session()
    ns.PY = str(tmp_path / "no-python")
    ns.package()
    with zipfile.ZipFile(tmp_path / "out" / "n21_results.zip") as z:
        assert json.loads(z.read("n21/session.json"))["failed_step"] == "prep"


def test_every_install_uses_the_kernel_python_s_own_pip_and_uv():
    code = _code()
    assert not re.findall(r"(?<!-m )(?<!uv )\bpip (install|uninstall|freeze)\b", code), "a bare pip is whatever PATH finds"
    assert not re.findall(r"(?<!-m )\buv (venv|pip)\b", code), "a bare uv is whatever PATH finds"
    assert "{PY} -m pip install -q --no-deps -e ." in code and "{PY} -m pip install -q uv" in code
    assert "{PY} -m uv venv" in code and "{PY} -m uv pip install" in code and "{PY} -m uv pip freeze" in code


def test_the_first_cell_says_save_version_then_save_and_run_all():
    md = _cells()[0][0]
    assert "Save Version → Save & Run All" in md and "Press **Run All**" not in md
    assert "interactive" in md, "it says why an interactive Run All is not enough"


@pytest.mark.parametrize("stale", ["repo", "work", "results-zip", "adapters-zip"])
def test_setup_refuses_an_earlier_session_s_files_and_writes_over_none_of_them(tmp_path, stale, capsys):
    ns = _helpers(tmp_path)
    old_zip = b"an earlier session's zip"
    if stale == "repo":
        (tmp_path / "repo" / "results" / "n21").mkdir(parents=True)
        (tmp_path / "repo" / "results" / "n21" / "session.json").write_text('{"old": true}')
    elif stale == "work":
        (tmp_path / "work" / "run-a").mkdir(parents=True)
    elif stale == "results-zip":
        (tmp_path / "out" / "n21_results.zip").write_bytes(old_zip)
    else:
        (tmp_path / "out" / "n21_adapters.zip").write_bytes(old_zip)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and p.name != "nb_helpers.py"}
    cell = next(src for src, kind in _cells() if kind == "code" and "def setup(" in src)
    exec(compile(cell, "setup-cell", "exec"), vars(ns))  # noqa: S102 - our own cell; it refuses before any command
    assert ns.FAILED["step"] == "setup" and ns.FAILED.get("stale") is True
    assert "Save & Run All" in ns.FAILED["error"]
    tail_cells = [src for src, kind in _cells() if kind == "code"][-2:]
    for src in tail_cells:
        exec(compile(src, "tail-cell", "exec"), vars(ns))  # noqa: S102 - the session and package cells, then banner
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and p.name != "nb_helpers.py"}
    assert after == before, "an earlier session's files are never written over"
    out = capsys.readouterr().out
    assert "FAILED at step setup" in out and "earlier session" in out


def test_an_empty_working_folder_passes_the_stale_check(tmp_path):
    ns = _helpers(tmp_path)
    (tmp_path / "work").mkdir()  # an empty folder is not an earlier session
    assert ns.stale_outputs() == []


# ---------- the doc-number nits ----------


def test_the_spec_s_real_token_minutes_follow_from_the_committed_token_count():
    m = json.loads((ROOT / "results" / "data" / "train_padding_laptop.json").read_text())
    fast, slow = m["real_tokens"] / 1200 / 60, m["real_tokens"] / 800 / 60
    assert f"{fast:.1f}-{slow:.0f} min if the rate counts real tokens" in SPEC  # 33.5-50
    assert "35-50 min" not in SPEC
    run_state = (ROOT / "specs" / "N2.1-lora-1gpu-baseline" / "RUN-STATE.md").read_text()
    live = run_state.split("## For the pre-run review")[1].split("\n## ")[0]  # history entries may quote the old figure
    assert "35-50 min" not in live and f"{fast:.1f}-{slow:.0f} min" in live


def test_the_budget_table_has_no_empty_range():
    assert not re.search(r"\b(\d+)-\1 min\b", SPEC), "a range like 1-1 min"


def test_the_notebook_and_the_spec_say_save_and_run_all():
    assert "presses Run All" not in SPEC and "Save & Run All" in SPEC
