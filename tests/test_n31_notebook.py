"""N3.1 Kaggle notebook: built from N2.1's with every fix kept (the torchao removal, peft-check, CUDA_DEVICE_ORDER, a
clean /kaggle/working, Save & Run All, one wrapper for every step, the FAILED banner, the zip always written), plus
two GPUs for the 2-GPU steps and one for the baseline, dist-check before any training, and the order of the steps."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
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
    mod.CLONE_DIR = str(tmp_path)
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
                      "prereg_sha256", "failed_step", "error", "error_tail", "session_hours", "finished_at",
                      "pid_max"}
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



# ---------- B1 (pre-run review of t2s-n31-v1): a hung step is stopped with every torchrun worker ----------
# torch 2.11 starts torchrun's workers with start_new_session=True, so killing the step's process group leaves them
# running with the stdout pipe open: the notebook then blocks until Kaggle's 12-hour limit, with no zip.

WORKER = """
import os, signal, sys, time
if sys.argv[2] == "ignore-term":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(f"worker rank {os.environ.get('RANK')} up {sys.argv[1]}", flush=True)
time.sleep(45)
"""


def _survivors(marker: str) -> list[str]:
    out = subprocess.run(["ps", "-A", "-o", "pid=,stat=,command="], capture_output=True, text=True, check=False).stdout
    return [ln for ln in out.splitlines() if marker in ln and "ps -A" not in ln and " Z" not in f" {ln.split()[1]}"]


def _wait_gone(marker: str, within: float = 5.0) -> list[str]:
    end = time.time() + within
    while (left := _survivors(marker)) and time.time() < end:
        time.sleep(0.2)
    return left


def _cleanup(marker: str) -> None:
    subprocess.run(["pkill", "-9", "-f", marker], capture_output=True, check=False)


@pytest.mark.parametrize(("finder", "workers"), [("psutil", "exit-on-term"), ("psutil", "ignore-term"),
                                                  ("ps", "ignore-term")])
def test_a_hung_torchrun_step_is_stopped_with_every_worker_within_budget_and_grace(tmp_path, monkeypatch, workers,
                                                                                    finder):
    if finder == "ps":
        monkeypatch.setitem(sys.modules, "psutil", None)  # the fallback when psutil is not installed
    ns = _helpers(tmp_path)
    ns.BUDGET_MIN["dist-check"] = 0.12  # 7.2 s: torchrun and both workers are up by then
    ns.KILL_GRACE_S = 2
    marker = f"t2s-hung-{uuid.uuid4().hex[:12]}"
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    cmd = (f"{shlex.quote(sys.executable)} -m torch.distributed.run --standalone --nproc_per_node 2 --max-restarts 0 "
           f"--local-addr 127.0.0.1 {shlex.quote(str(script))} {marker} {workers}")
    start = time.time()
    try:
        with pytest.raises(RuntimeError, match="over its budget"):
            ns.run("dist-check", cmd, cwd=str(tmp_path))
        took = time.time() - start
        tail = "\n".join(ns.TAIL)
        assert f"worker rank 0 up {marker}" in tail and f"worker rank 1 up {marker}" in tail, tail
        assert took < 7.2 + 2 + 15, f"run() took {took:.1f} s: it waited on the workers"
        assert _wait_gone(marker) == [], "a torchrun worker survived the step"
        assert ns.STEPS["dist-check"] > 0
    finally:
        _cleanup(marker)


ORPHAN = """
import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", "import time; print('orphan up', flush=True); time.sleep(45)", sys.argv[1]],
                 start_new_session=True)
time.sleep(float(sys.argv[2]))
print("parent done", flush=True)
"""


@pytest.mark.parametrize("linger", [0.0, 3.0])
def test_a_step_that_exits_while_an_orphan_holds_its_pipe_returns_without_waiting(tmp_path, linger):
    """The step's own process exits 0, but a child in its own session keeps the stdout pipe open. run() must come
    back within its bounded pipe wait; an orphan it saw while the step ran is killed."""
    ns = _helpers(tmp_path)
    ns.PIPE_JOIN_S = 2
    marker = f"t2s-orphan-{uuid.uuid4().hex[:12]}"
    script = tmp_path / "orphan.py"
    script.write_text(ORPHAN)
    start = time.time()
    try:
        ns.run("prep", f"{shlex.quote(sys.executable)} {shlex.quote(str(script))} {marker} {linger}", cwd=str(tmp_path))
        took = time.time() - start
        assert took < linger + 2 + 8, f"run() took {took:.1f} s: it blocked on the orphan's pipe"
        if linger:
            assert _wait_gone(marker) == [], "an orphan seen during the step survived it"
    finally:
        _cleanup(marker)


def test_a_step_that_finishes_in_budget_is_unchanged(tmp_path):
    ns = _helpers(tmp_path)
    ns.run("prep", "echo one; echo two", cwd=str(tmp_path))
    assert list(ns.TAIL)[-2:] == ["one", "two"]
    with pytest.raises(RuntimeError, match="exit 3"):
        ns.run("prep", "exit 3", cwd=str(tmp_path))


def test_the_kill_settings_are_bounded_and_documented():
    ns_src = _cells()[1][0]
    assert re.search(r"^KILL_GRACE_S = 30\b", ns_src, re.MULTILINE)
    assert re.search(r"^PIPE_JOIN_S = \d+\b", ns_src, re.MULTILINE)
    assert "start_new_session=True" in ns_src
    assert '"create_time"' in ns_src and '"lstart="' in ns_src, "processes are known by PID and start time"
    assert "L-19" in ns_src


# ---------- re-check minor: a reused PID is never signalled, nor the kernel ----------
# run() keeps every process it saw under the step (hundreds, with each rank's nvidia-smi calls). If PIDs wrap during
# the session, a recorded PID may belong to another process by the cleanup; signalling it could hit the kernel or an
# unrelated group, and then no zip is written. A process is known by its PID and its start time.

@pytest.mark.parametrize("finder", ["psutil", "ps"])
def test_a_stale_pid_reused_by_a_new_process_is_never_signalled(tmp_path, monkeypatch, finder):
    if finder == "ps":
        monkeypatch.setitem(sys.modules, "psutil", None)
    ns = _helpers(tmp_path)
    first = subprocess.Popen(["sleep", "30"])
    stale = ns._process_table()[first.pid][1]
    first.kill()
    first.wait()
    time.sleep(1.2)  # ps start times have 1 s resolution
    later = subprocess.Popen(["sleep", "30"])
    done = subprocess.Popen(["true"])
    done.wait()  # the step's own process, already reaped: its PID is no longer ours either
    try:
        # `later` stands where a reused PID would: its PID, with the start time recorded for the earlier process
        ns._signal_tree(done, {(later.pid, stale)}, signal.SIGKILL)
        time.sleep(0.3)
        assert later.poll() is None, "a process that only shares a recorded PID was signalled"
        ns._signal_tree(done, {(later.pid, ns._process_table()[later.pid][1])}, signal.SIGKILL)
        later.wait(timeout=5)
        assert later.returncode == -signal.SIGKILL, "the same process (PID and start time) is signalled"
    finally:
        if later.poll() is None:
            later.kill()


@pytest.mark.parametrize("finder", ["psutil", "ps"])
def test_the_kernel_and_its_group_are_never_signalled(tmp_path, monkeypatch, finder):
    if finder == "ps":
        monkeypatch.setitem(sys.modules, "psutil", None)
    ns = _helpers(tmp_path)
    got = []
    old = signal.signal(signal.SIGUSR1, lambda *_: got.append(1))
    child = subprocess.Popen(["sleep", "30"])  # in this process's own group
    try:
        table = ns._process_table()
        me, kid = (os.getpid(), table[os.getpid()][1]), (child.pid, table[child.pid][1])
        ns._signal_tree(child, {me, kid}, signal.SIGUSR1)
        child.wait(timeout=5)  # the child itself is signalled (SIGUSR1 ends a sleep)
        time.sleep(0.2)
        assert got == [], "the kernel's own PID or process group was signalled"
    finally:
        signal.signal(signal.SIGUSR1, old)
        if child.poll() is None:
            child.kill()


def test_the_session_records_pid_max(tmp_path):
    ns = _helpers(tmp_path)
    assert ns.PID_MAX_PATH == "/proc/sys/kernel/pid_max"
    f = tmp_path / "pid_max"
    f.write_text("32768\n")
    ns.PID_MAX_PATH = str(f)
    assert ns.write_session()["pid_max"] == 32768
    ns.PID_MAX_PATH = str(tmp_path / "absent")
    assert ns.write_session()["pid_max"] is None


# ---------- M1: the clone is never saved as the kernel's output (voice-rag-reference L-18; here L-20) ----------

SAVED_OK = {"n31_results.zip", "n31_adapters.zip"}  # what a run may leave in /kaggle/working, besides WORK


def test_the_clone_is_made_outside_the_saved_working_dir():
    """Kaggle saves everything in /kaggle/working as the version's output. A clone there would publish a second,
    unchecked copy of results/ and the repo's .git beside the zip (voice-rag-reference L-18)."""
    src = _cells()[1][0]
    ns: dict = {}
    for name in ("CLONE_DIR", "REPO", "OUTDIR", "WORK"):
        m = re.search(rf"^{name} = (.+?)(\s+#.*)?$", src, re.MULTILINE)
        assert m, name
        ns[name] = eval(m.group(1), {}, dict(ns))  # literal strings and f-strings of the names above
    assert ns["OUTDIR"] == "/kaggle/working" and ns["CLONE_DIR"] == "/tmp/t2s-clone"
    assert ns["REPO"] == "/tmp/t2s-clone/train-to-serve" and ns["WORK"] == "/kaggle/working/n31"
    assert os.path.commonpath([ns["OUTDIR"], ns["REPO"]]) != ns["OUTDIR"], "the clone must not be under /kaggle/working"
    assert "L-20" in src


def _fake_tools(tmp: Path, remote: Path) -> dict[str, str]:
    """nvidia-smi and a kernel Python that records each call and stands in for every t2s step (failing the one
    FAKE_FAIL names); `t2s bundle` and short `-c` checks run for real."""
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'NVIDIA-SMI 550.0  Driver Version: 550.0  CUDA Version: 12.4'\n")
    py = bin_dir / "kernel-python"
    impl = tmp / "kernel_python_impl.py"
    py.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(impl))} "$@"\n')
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
if args[:2] == ["-m", "pip"] or args[:1] == ["-c"]:
    sys.exit(0)
def opt(name):
    return args[args.index(name) + 1] if name in args else None
os.makedirs("results/n31", exist_ok=True)
if "dist-check" in args:
    os.makedirs(opt("--work"), exist_ok=True)
    json.dump({{"ok": True}}, open("results/n31/dist_check.json", "w"))
elif "train" in args:
    os.makedirs(f"results/n31/runs/{{opt('--label')}}", exist_ok=True)
    json.dump({{"label": opt("--label")}}, open(f"results/n31/runs/{{opt('--label')}}/train_summary.json", "w"))
    os.makedirs(f"{{opt('--out')}}/adapter", exist_ok=True)
    open(f"{{opt('--out')}}/adapter/adapter_model.safetensors", "wb").write(b"w")
    os.makedirs(opt("--checkpoints"), exist_ok=True)
elif "scaling-report" in args:
    json.dump({{"efficiency": 0.9, "verdict": "PASS", "runs": {{}}}}, open("results/n31/scaling.json", "w"))
""")
    for f in (smi, py):
        f.chmod(0o755)
    return {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_CALLS": str(tmp / "calls.jsonl"),
            "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"url.{remote.as_uri()}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/biplob819/train-to-serve", "PY": str(py)}


def n31_prereg() -> str:
    """docs/prereg.md as it was at N3.1's tag t2s-n31-v1: the committed file with N4.1's Amendment 2 (added after
    the N3.1 run, D-18) cut off. Its sha256 is the one the N3.1 notebook pins."""
    text = (ROOT / "docs" / "prereg.md").read_text()
    return text.split("\n## Amendment 2: N4.1 LoRA vs QLoRA", 1)[0]


def _remote(tmp: Path, prereg: str) -> Path:
    remote = tmp / "remote"
    (remote / "docs").mkdir(parents=True)
    (remote / "docs" / "prereg.md").write_text(prereg)
    (remote / "results" / "n21").mkdir(parents=True)
    (remote / "results" / "n21" / "README").write_text("committed results live in the clone\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
           "-c", "tag.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "fixture"], ["tag", "t2s-n31-v1"]):
        subprocess.run([*git, *args], cwd=remote, env=env, check=True, capture_output=True)
    return remote


def run_notebook(tmp: Path, monkeypatch, fail: str = "", prereg: str | None = None):
    """Every code cell after the helpers, in order, as Save & Run All would, with /kaggle/working, the clone folder
    and the GPU tools swapped for local stand-ins. No cell may raise."""
    import torch

    prereg = n31_prereg() if prereg is None else prereg
    remote = _remote(tmp, prereg)
    env = _fake_tools(tmp, remote)
    py = env.pop("PY")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("FAKE_FAIL", fail)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    for k in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS"):
        monkeypatch.setenv(k, os.environ.get(k, ""))  # the helpers cell sets them; restored after the test
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    out, clone = tmp / "kaggle-working", tmp / "clone"
    out.mkdir()
    # The notebook's own folders, moved under tmp: a clone the notebook puts in /kaggle/working lands in `out`.
    cells = [src.replace("/kaggle/working", str(out)).replace("/tmp/t2s-clone", str(clone))
             for src, kind in _cells() if kind == "code"]
    ns: dict = {}
    exec(compile(cells[0], "cell helpers", "exec"), ns)  # noqa: S102 - our own notebook
    ns["PY"] = py
    for n, src in enumerate(cells[1:], start=2):
        src = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
        exec(compile(src, f"cell {n}", "exec"), ns)  # noqa: S102 - our own notebook; no cell may raise
    return ns, out


@pytest.mark.parametrize("fail", ["", "lora_2gpu_ddp.yaml --data", "prereg"])
def test_a_run_leaves_no_clone_and_no_git_in_the_saved_working_dir(tmp_path, monkeypatch, fail):
    prereg = None
    if fail == "prereg":
        prereg = n31_prereg().replace("70%", "60%")
    ns, out = run_notebook(tmp_path, monkeypatch, fail="" if fail == "prereg" else fail, prereg=prereg)
    saved = sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))
    assert not [p for p in saved if ".git" in p.split("/") or "results" in p.split("/")], saved
    assert {p.split("/")[0] for p in saved} <= SAVED_OK | {"n31"} and "n31_results.zip" in saved, saved
    assert (Path(ns["REPO"]) / ".git").is_dir(), "the clone itself is still made, outside the saved folder"
    with zipfile.ZipFile(out / "n31_results.zip") as z:
        session = json.loads(z.read("n31/session.json"))
        assert all(n.startswith("n31/") for n in z.namelist())
    want = {"": None, "lora_2gpu_ddp.yaml --data": "train-2gpu", "prereg": "setup"}[fail]
    assert session["failed_step"] == want, session["error"]
    if fail == "prereg":
        assert "sha256" in session["error"] and ns["PREREG_SHA256"] in session["error"]
        f = tmp_path / "calls.jsonl"
        calls = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
        installs = [c for c in calls if c[:3] in (["-m", "pip", "install"], ["-m", "pip", "uninstall"])]
        steps = [c for c in calls if c[:2] == ["-m", "t2s"] and c[2] != "bundle"]
        assert installs == [] and steps == [], "nothing is installed or run on an unreviewed prereg"
        assert any(c[:3] == ["-m", "t2s", "bundle"] for c in calls), "the record is still zipped"
    else:
        assert session["prereg_sha256"] == ns["PREREG_SHA256"]


# ---------- minors 2 and 3 of the review ----------

def test_the_notebook_pins_the_reviewed_prereg_sha256():
    m = re.search(r'^PREREG_SHA256 = "([0-9a-f]{64})"', _cells()[1][0], re.MULTILINE)
    assert m, "the helpers cell pins the prereg's sha256"
    committed = hashlib.sha256(n31_prereg().encode()).hexdigest()
    assert m.group(1) == committed == "cbdf5388b93d508d9f7132915b8cf2bebcf851880a9fef2d177477a631da50fc"
    setup = next(src for src, kind in _cells() if kind == "code" and "def setup(" in src)
    clone_at, check_at = setup.index("git clone"), setup.index("PREREG_SHA256")
    assert clone_at < check_at < setup.index("pip install"), "checked right after the clone, before any install"


def test_omp_num_threads_is_one_for_every_step():
    """torchrun sets OMP_NUM_THREADS=1 for its workers when it is unset; the 1-GPU run would get the default. Both
    runs get 1, set once for the whole session."""
    assert re.search(r'^os\.environ\["OMP_NUM_THREADS"\] = "1"', _cells()[1][0], re.MULTILINE)
    assert "OMP_NUM_THREADS=" not in _code().replace('os.environ["OMP_NUM_THREADS"] = "1"', "")
