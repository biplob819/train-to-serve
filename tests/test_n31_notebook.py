"""N3.1 Kaggle notebook: built from N2.1's with every fix kept (the torchao removal, peft-check, CUDA_DEVICE_ORDER, a
clean /kaggle/working, Save & Run All, one wrapper for every step, the FAILED banner, the zip always written), plus
two GPUs for the 2-GPU steps and one for the baseline, dist-check before any training, and the order of the steps."""
from __future__ import annotations

import importlib.util
import json
import re
import shlex
import zipfile
from pathlib import Path

import pytest

from t2s import cli, train

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n31_lora_2gpu.ipynb"
STEPS = ("setup", "dist-check", "prep", "train-2gpu", "train-1gpu", "scaling", "package")


def _cells():
    nb = json.loads(NB.read_text())
    assert nb["metadata"]["kaggle"] == {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}
    return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]


def _code() -> str:
    lines = "\n".join(src for src, kind in _cells() if kind == "code").splitlines()
    return "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))


def _budget() -> dict:
    m = re.search(r"^BUDGET_MIN = (\{.*?\})", _code(), re.MULTILINE | re.DOTALL)
    return eval(m.group(1))  # a literal dict in our own notebook


def _helpers(tmp_path):
    src = next(src for src, kind in _cells() if kind == "code" and "def measured(" in src)
    path = tmp_path / "nb_helpers_n31.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("nb_helpers_n31", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REPO, mod.OUTDIR, mod.WORK = str(tmp_path / "repo"), str(tmp_path / "out"), str(tmp_path / "work")
    (tmp_path / "out").mkdir()
    return mod


def _cell_index(needle: str) -> int:
    return next(i for i, (src, kind) in enumerate(_cells()) if kind == "code" and needle in src)


def test_notebook_cells_compile():
    for src, kind in _cells():
        if kind == "code":
            compile("\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))), str(NB), "exec")


def test_the_notebook_pins_its_tag_and_installs_per_d3():
    code = _code()
    assert re.search(r'^TAG = "t2s-n31-v1"', code, re.MULTILINE) and "--branch {TAG}" in code
    assert "{PY} -m pip install -q --no-deps -e ." in code
    assert "uv sync" not in code and "pip install -e ." not in code.replace("--no-deps -e .", "")
    assert "n31_results.zip" in code and "--prefix n31" in code and "n21_results.zip" not in code
    assert "vllm" not in code.lower(), "OD-7 (a): no eval in N3.1, so no vLLM venv"


def test_two_gpus_for_the_2gpu_steps_and_one_for_the_baseline():
    code = _code()
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"' in code
    assert 'os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"' in code
    assert "torch.cuda.device_count() >= 2" in code, "setup refuses a session with one GPU"
    one = [ln for ln in code.splitlines() if 'measured("train-1gpu"' in ln]
    assert len(one) == 1 and "CUDA_VISIBLE_DEVICES=0 " in one[0], "the Trainer would wrap DataParallel over both"
    two = [ln for ln in code.splitlines() if 'measured("train-2gpu"' in ln or 'measured("dist-check"' in ln]
    assert len(two) == 2 and all("-m t2s launch --nproc 2 -- " in ln for ln in two)
    assert all("CUDA_VISIBLE_DEVICES=0 " not in ln for ln in two)


def test_every_measured_train_needs_the_n31_amendment():
    for ln in _code().splitlines():
        if " train --config " in ln:
            cfg = re.search(r"--config (\S+)", ln).group(1)
            needs = train.load_config(ROOT / cfg).get("prereg_amendment") == "n31" or "--prereg n31" in ln
            assert needs, ln


def test_the_steps_run_in_order_dist_check_first_2gpu_before_1gpu():
    order = [_cell_index('measured("setup", setup)'), _cell_index('measured("dist-check"'),
             _cell_index('measured("prep"'), _cell_index('measured("train-2gpu"'), _cell_index('measured("train-1gpu"'),
             _cell_index('measured("scaling"'), _cell_index("session = write_session()"),
             _cell_index("package()\nbanner()")]
    assert order == sorted(order) and len(set(order)) == len(order)


def test_every_step_has_a_budget_and_the_training_steps_room_over_their_guard():
    b = _budget()
    assert tuple(b) == STEPS
    assert sum(b.values()) <= 375, "6.25 h at most, inside Kaggle's 12 h session"
    for step in ("train-2gpu", "train-1gpu"):
        assert b[step] == 160
    for cfg in ("configs/train/lora_2gpu_ddp.yaml", "configs/train/lora_1gpu.yaml"):
        assert b["train-2gpu"] * 60 - train.load_config(ROOT / cfg)["train"]["time_budget_s"] >= 40 * 60


def test_every_t2s_command_in_the_notebook_parses():
    parser = cli.build_parser()
    commands = re.findall(r"-m t2s ([^\"\n]+)", _code())
    for cmd in commands:
        filled = re.sub(r"\{([^}]*)\}", "X", cmd)
        a = parser.parse_args(shlex.split(filled))
        if a.command == "launch":
            parser.parse_args(a.rest[1:] if a.rest and a.rest[0] == "--" else a.rest)
    subs = {shlex.split(c)[0] for c in commands}
    assert {"prep", "train", "launch", "scaling-report", "bundle", "peft-check"} <= subs, subs


def test_setup_removes_torchao_and_runs_the_peft_check_with_the_run_config():
    setup = _cells()[_cell_index("def setup(")][0]
    code = setup.split("def setup(")[1]
    i_un, i_assert, i_check = (code.index("pip uninstall -y -q torchao"), code.index("find_spec('torchao') is None"),
                               code.index("-m t2s peft-check --config configs/train/lora_2gpu_ddp.yaml"))
    assert i_un < i_assert < i_check
    assert 'KERNEL["torchao_removed"]' in code and '"accelerate"' in code
    assert "assert torch.cuda.is_available()" in code and "4, 56" in code


def test_the_first_cell_says_save_version_then_save_and_run_all_and_the_budget():
    md = _cells()[0][0]
    assert "Save Version → Save & Run All" in md and "interactive" in md and "GPU T4 x2" in md
    for step in STEPS:
        assert f"| {step} |" in md, step


def test_a_setup_failure_still_writes_session_json_and_the_zip_and_raises_nothing(tmp_path, capsys):
    ns = _helpers(tmp_path)

    def setup():
        raise RuntimeError("git clone failed: no such tag")

    assert ns.measured("setup", setup) is False and ns.FAILED["step"] == "setup"
    assert ns.measured("dist-check", "touch ran", cwd=str(tmp_path)) is False and not (tmp_path / "ran").exists()
    session = ns.write_session()
    assert session["failed_step"] == "setup" and "no such tag" in session["error"]
    ns.PY = str(tmp_path / "no-python")  # t2s never installed: the notebook zips the record itself
    ns.package()
    ns.banner()
    with zipfile.ZipFile(tmp_path / "out" / "n31_results.zip") as z:
        rec = json.loads(z.read("n31/session.json"))
        assert all(n.startswith("n31/") for n in z.namelist())
    assert rec["failed_step"] == "setup"
    out = capsys.readouterr().out
    assert "N3.1 FAILED at step setup" in out and "n31_results.zip" in out


def test_a_bundle_failure_after_every_step_passed_is_recorded_as_failed_step_package(tmp_path, capsys):
    ns = _helpers(tmp_path)
    results = tmp_path / "repo" / "results" / "n31"
    results.mkdir(parents=True)
    (results / "dist_check.json").write_text('{"ok": true}')
    for step in STEPS[:-1]:
        assert ns.measured(step, "true", cwd=str(tmp_path))
    assert ns.write_session()["failed_step"] is None
    ns.PY = str(tmp_path / "no-python")
    ns.package()
    with zipfile.ZipFile(tmp_path / "out" / "n31_results.zip") as z:
        rec = json.loads(z.read("n31/session.json"))
        assert "n31/dist_check.json" in z.namelist()
    assert rec["failed_step"] == "package"
    assert "FAILED at step package" in (ns.banner() or capsys.readouterr().out)


def test_a_full_run_is_zipped_by_t2s_bundle_under_n31(tmp_path):
    ns = _helpers(tmp_path)
    results = tmp_path / "repo" / "results" / "n31"
    results.mkdir(parents=True)
    (results / "scaling.json").write_text("{}")
    ns.write_session()
    import sys

    ns.PY = sys.executable
    ns.package()
    with zipfile.ZipFile(tmp_path / "out" / "n31_results.zip") as z:
        assert set(z.namelist()) >= {"n31/session.json", "n31/scaling.json"}


@pytest.mark.parametrize("stale", ["repo", "work", "results-zip", "adapters-zip"])
def test_setup_refuses_an_earlier_session_s_files_and_writes_over_none_of_them(tmp_path, stale, capsys):
    ns = _helpers(tmp_path)
    if stale == "repo":
        (tmp_path / "repo" / "results" / "n31").mkdir(parents=True)
        (tmp_path / "repo" / "results" / "n31" / "session.json").write_text('{"old": true}')
    elif stale == "work":
        (tmp_path / "work" / "run-2gpu").mkdir(parents=True)
    elif stale == "results-zip":
        (tmp_path / "out" / "n31_results.zip").write_bytes(b"old")
    else:
        (tmp_path / "out" / "n31_adapters.zip").write_bytes(b"old")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and not p.name.startswith("nb_helpers")}
    cell = next(src for src, kind in _cells() if kind == "code" and "def setup(" in src)
    exec(compile(cell, "setup-cell", "exec"), vars(ns))  # noqa: S102 - our own cell; it refuses before any command
    assert ns.FAILED["step"] == "setup" and ns.FAILED.get("stale") is True
    for src in [src for src, kind in _cells() if kind == "code"][-2:]:
        exec(compile(src, "tail-cell", "exec"), vars(ns))  # noqa: S102 - the session and package cells, then banner
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and not p.name.startswith("nb_helpers")}
    assert after == before
    assert "earlier session" in capsys.readouterr().out


def test_the_session_record_has_what_the_landing_reads(tmp_path):
    ns = _helpers(tmp_path)
    s = ns.write_session()
    assert set(s) >= {"provider", "tag", "commit", "driver_cuda", "gpus", "gpu_topology", "cuda_visible_devices",
                      "cuda_device_order", "kernel_python", "kernel_packages", "sqlite", "cpu", "steps_min",
                      "prereg_sha256", "failed_step", "error", "error_tail", "session_hours", "finished_at"}
    assert s["cuda_visible_devices"] == "0,1" and s["cuda_device_order"] == "PCI_BUS_ID"


def test_every_install_uses_the_kernel_python():
    code = _code()
    assert not re.findall(r"(?<!-m )(?<!uv )\bpip (install|uninstall|freeze)\b", code)


def test_the_last_cells_raise_nothing():
    tail = "\n".join(src for src, kind in _cells()[-3:] if kind == "code")
    assert not re.search(r"^\s*raise\b", tail, re.MULTILINE) and "banner()" in tail and "package()" in tail
    banner = _cells()[1][0].split("def banner(")[1].split("\ndef ")[0]
    assert not re.search(r"^\s*raise\b", banner, re.MULTILINE) and "FAILED at step" in banner


def test_an_hf_token_is_optional_and_never_printed():
    code = _code()
    assert "UserSecretsClient().get_secret(\"HF_TOKEN\")" in code
    assert "print(token" not in code and "print(os.environ[\"HF_TOKEN\"]" not in code
