"""N2.1 Kaggle notebook: pinned tag, the D-3 install, one GPU, per-step budgets, every t2s command it runs exists."""
import json
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from t2s import cli

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n21_lora_1gpu.ipynb"


def _cells():
    nb = json.loads(NB.read_text())
    assert nb["metadata"]["kaggle"] == {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}
    return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]


def _code() -> str:
    """Every code line that is not a comment."""
    lines = "\n".join(src for src, kind in _cells() if kind == "code").splitlines()
    return "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))


def test_notebook_cells_compile():
    for src, kind in _cells():
        if kind == "code":
            py = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
            compile(py, str(NB), "exec")


def test_notebook_pins_the_tag_installs_per_d3_and_uses_one_gpu():
    code = _code()
    assert re.search(r'^TAG = "t2s-n21-v3"', code, re.MULTILINE)
    assert "--branch {TAG}" in code
    assert "pip install -q --no-deps -e ." in code, "D-3: keep Kaggle's CUDA torch"
    assert "uv sync" not in code and "pip install -e ." not in code.replace("--no-deps -e .", "")
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in code, "one T4; the Trainer must not wrap DataParallel"
    assert "--eval-ids-from results/data/gretel_manifest.json" in code
    assert "session.json" in code and "pip-freeze.txt" in code and "pip-freeze-vllm.txt" in code
    assert "n21_results.zip" in code and "-m t2s bundle" in code
    assert "transformers" in code and "4.56" in code, "the dtype= floor is checked before any GPU time"
    assert "assert torch.cuda.is_available()" in code, "no silent CPU run"
    assert 'ENGINE = "hf"' not in code and "--engine hf" not in code, "no HF fallback: it cannot fit the eval budget"
    assert "--engine vllm" in code


def test_notebook_fixes_a_time_budget_for_every_step():
    code = _code()
    m = re.search(r"^BUDGET_MIN = (\{.*?\})", code, re.MULTILINE | re.DOTALL)
    assert m, "BUDGET_MIN dict"
    budget = eval(m.group(1))  # a literal dict in our own notebook
    assert set(budget) == {"setup", "vllm-smoke", "prep", "train-run-a", "train-run-b", "generate", "score",
                           "package"}
    assert sum(budget.values()) <= 8 * 60, "about 8 h, well inside Kaggle's 12 h session"
    assert budget["train-run-a"] * 60 - 7200 >= 40 * 60, "the step timeout sits 40 min above the in-run 120 min guard"
    for step in budget:
        assert f'"{step}"' in code.split("BUDGET_MIN", 1)[1].split("\n", 2)[2], f"step {step} is never run"


def test_every_t2s_command_in_the_notebook_parses():
    parser = cli.build_parser()
    commands = re.findall(r"-m t2s ([^\"\n]+)", _code())
    for cmd in commands:
        filled = re.sub(r"\{([^}]*)\}", lambda m: "vllm" if m.group(1) == "ENGINE" else "X", cmd)
        parser.parse_args(shlex.split(filled))
    subs = {shlex.split(c)[0] for c in commands}
    assert {"prep", "train", "generate", "score", "bundle"} <= subs, subs


def _cell_index(needle: str) -> int:
    return next(i for i, (src, kind) in enumerate(_cells()) if kind == "code" and needle in src)


def test_vllm_smoke_runs_before_any_measured_step_and_no_step_can_stop_packaging():
    order = [_cell_index('measured("setup", setup)'), _cell_index('measured("vllm-smoke"'), _cell_index('measured("prep"'),
             _cell_index('measured("train-run-a"'), _cell_index('measured("train-run-b"'),
             _cell_index('measured("generate"'), _cell_index('measured("score"'), _cell_index("session = write_session()"),
             _cell_index("package()\nbanner()")]
    assert order == sorted(order) and len(set(order)) == len(order)
    code = _code()
    for step in ("vllm-smoke", "prep", "train-run-a", "train-run-b", "generate", "score"):
        assert f'measured("{step}"' in code and f'run("{step}"' not in code, step
    helpers = _cells()[_cell_index("def package(")][0]
    package = helpers.split("def package(")[1].split("\ndef ")[0]
    assert "-m t2s bundle" in package and "RECORD_FILES" in package, "the zip is written whatever failed"
    session = helpers.split("def write_session(")[1].split("\ndef ")[0]
    assert '"error_tail"' in session and '"failed_step"' in session


def _helpers(tmp_path):
    """The notebook's own run() and measured(), loaded as a module from its first code cell."""
    import importlib.util

    src = next(src for src, kind in _cells() if kind == "code" and "def measured(" in src)
    path = tmp_path / "nb_helpers.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("nb_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REPO = str(tmp_path)
    return mod


def test_a_step_over_budget_is_killed_with_its_whole_process_group(tmp_path):
    """vLLM's EngineCore is a grandchild: killing only the shell would orphan it with the GPU and the pipe."""
    import os
    import time

    ns = _helpers(tmp_path)
    ns.BUDGET_MIN["setup"] = 1 / 60  # the floor is 1 s
    start = time.time()
    with pytest.raises(RuntimeError, match="setup failed"):
        ns.run("setup", "sleep 30 & echo $! > child.pid; wait", cwd=str(tmp_path))
    assert time.time() - start < 15
    pid = int((tmp_path / "child.pid").read_text())
    deadline = time.time() + 10  # a killed orphan is a zombie until init reaps it (slowly, on a busy machine)
    alive = True
    while alive and time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
            break
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout
        alive = not state.strip().startswith("Z") and state.strip() != ""  # a zombie is dead, only not yet reaped
        time.sleep(0.05)
    assert not alive, "the grandchild outlived its step (the sleep would have run 30 s)"


def test_a_failed_measured_step_is_recorded_and_later_ones_are_skipped(tmp_path):
    ns = _helpers(tmp_path)
    assert ns.measured("prep", "echo ok", cwd=str(tmp_path)) is True and ns.FAILED is None
    assert ns.measured("train-run-a", "echo boom; exit 3", cwd=str(tmp_path)) is False
    failed = ns.FAILED
    assert failed["step"] == "train-run-a" and "exit 3" in failed["error"] and "boom" in failed["tail"]
    assert ns.measured("train-run-b", "touch ran", cwd=str(tmp_path)) is False
    assert not (tmp_path / "ran").exists() and ns.FAILED["step"] == "train-run-a"
