"""N2.1 Kaggle notebook: pinned tag, the D-3 install, one GPU, per-step budgets, every t2s command it runs exists."""
import json
import re
import shlex
from pathlib import Path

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
    assert re.search(r'^TAG = "t2s-n21-v1"', code, re.MULTILINE)
    assert "--branch {TAG}" in code
    assert "pip install -q --no-deps -e ." in code, "D-3: keep Kaggle's CUDA torch"
    assert "uv sync" not in code and "pip install -e ." not in code.replace("--no-deps -e .", "")
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in code, "one T4; the Trainer must not wrap DataParallel"
    assert "--eval-ids-from results/data/gretel_manifest.json" in code
    assert "session.json" in code and "pip-freeze.txt" in code and "pip-freeze-vllm.txt" in code
    assert "n21_results.zip" in code and "-m t2s bundle" in code
    assert "transformers" in code and "4.56" in code, "the dtype= floor is checked before any GPU time"


def test_notebook_fixes_a_time_budget_for_every_step():
    code = _code()
    m = re.search(r"^BUDGET_MIN = (\{.*?\})", code, re.MULTILINE | re.DOTALL)
    assert m, "BUDGET_MIN dict"
    budget = eval(m.group(1))  # a literal dict in our own notebook
    assert set(budget) == {"setup", "prep", "train-run-a", "train-run-b", "generate", "score", "package"}
    assert sum(budget.values()) <= 6 * 60, "well inside Kaggle's 12 h session"
    assert budget["train-run-a"] * 60 > 5400, "the step timeout sits above the in-run 90 min guard"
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
