"""D-3: installing the package on Kaggle must never replace Kaggle's CUDA torch.

The training stack lives in the `train` dependency group, which `uv sync` installs locally and in CI (CPU torch on
Linux) but which is not package metadata, so `pip install -e .` and `uv pip install -e .` on Kaggle leave torch,
transformers and peft alone.
"""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAVY = {"torch", "transformers", "peft", "accelerate", "datasets"}


def _name(req: str) -> str:
    for sep in "<>=!~;[ ":
        req = req.split(sep, 1)[0]
    return req.strip().lower()


def test_training_stack_is_not_package_metadata():
    py = tomllib.loads((ROOT / "pyproject.toml").read_text())
    core = {_name(r) for r in py["project"]["dependencies"]}
    assert not core & HEAVY, f"pip install on Kaggle would resolve these: {sorted(core & HEAVY)}"
    assert not py["project"].get("optional-dependencies"), "an extra would let `pip install .[x]` pull PyPI torch"
    train = {_name(r) for r in py["dependency-groups"]["train"]}
    assert HEAVY <= train
    assert set(py["tool"]["uv"]["default-groups"]) == {"dev", "train"}, "uv sync (local, CI) must install the group"
    # The CPU index applies to uv only, and only on Linux.
    (src,) = py["tool"]["uv"]["sources"]["torch"]
    assert src == {"index": "pytorch-cpu", "marker": "sys_platform == 'linux'"}


def test_kaggle_install_is_documented():
    text = (ROOT / "docs" / "kaggle.md").read_text()
    for needle in ("pip install --no-deps -e .", "never `uv sync`", "torch.__version__"):
        assert needle in text, needle
