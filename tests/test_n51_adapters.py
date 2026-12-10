"""N5.1: adapters reach Kaggle from the earlier kernels' saved outputs (or a private dataset) and are used only after
`t2s.adapters.fetch` checks each adapter_model.safetensors against its committed train summary."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import zipfile
from pathlib import Path

import n51_helpers as h
import pytest

from t2s import adapters, serve, train

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _files(label: str, weights: bytes, r: int = 16, model: str = MODEL, targets=None) -> dict[str, bytes]:
    cfg = {"r": r, "lora_alpha": 32, "base_model_name_or_path": model, "target_modules": targets or TARGETS[::-1]}
    return {f"{label}/adapter/adapter_model.safetensors": weights,
            f"{label}/adapter/adapter_config.json": json.dumps(cfg).encode(),
            f"{label}/adapter/README.md": b"adapter\n"}


def _zip(path: Path, files: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def _spec(label: str, zip_name: str, weights: bytes) -> dict:
    return {"zip": zip_name, "inner": f"{label}/adapter", "sha256": hashlib.sha256(weights).hexdigest(),
            "model": MODEL, "r": 16, "targets": TARGETS}


W = {"run-a": b"A" * 1000, "run-2gpu": b"B" * 1000, "run-qlora": b"C" * 1000}
SPECS = {"run-a": _spec("run-a", "n21_adapters.zip", W["run-a"]),
         "run-2gpu": _spec("run-2gpu", "n31_adapters.zip", W["run-2gpu"]),
         "run-qlora": _spec("run-qlora", "n41_adapters.zip", W["run-qlora"])}


def _kaggle_input(tmp: Path) -> Path:
    """/kaggle/input as the three kernels' outputs mount it: each kernel's folder holds its zip (and its clone and
    checkpoints, which are never taken)."""
    inp = tmp / "input"
    _zip(inp / "train-to-serve-n21-lora-1gpu" / "n21_adapters.zip", {**_files("run-a", W["run-a"]),
                                                                      **_files("run-b", b"x")})
    _zip(inp / "train-to-serve-n31-lora-2gpu" / "n31_adapters.zip", _files("run-2gpu", W["run-2gpu"]))
    _zip(inp / "train-to-serve-n41-lora-vs-qlora" / "n41_adapters.zip", _files("run-qlora", W["run-qlora"]))
    ck = inp / "train-to-serve-n21-lora-1gpu" / "n21" / "checkpoints" / "run-a" / "checkpoint-1000"
    ck.mkdir(parents=True)
    (ck / "adapter_model.safetensors").write_bytes(b"checkpoint")
    return inp


def test_every_adapter_is_found_in_its_zip_extracted_and_checked(tmp_path):
    rep = adapters.fetch(SPECS, _kaggle_input(tmp_path), tmp_path / "out")
    assert rep["ok"] is True and rep["problems"] == []
    for lab, w in W.items():
        d = tmp_path / "out" / lab
        assert (d / "adapter_model.safetensors").read_bytes() == w
        assert sorted(p.name for p in d.iterdir()) == ["README.md", "adapter_config.json", "adapter_model.safetensors"]
        a = rep["adapters"][lab]
        assert a["sha256"] == a["expected_sha256"] == SPECS[lab]["sha256"] and a["source"].endswith(SPECS[lab]["zip"])
    assert not (tmp_path / "out" / "run-b").exists(), "only the candidates are taken"


def test_an_adapter_already_unpacked_under_the_input_is_taken_too(tmp_path):
    inp = tmp_path / "input" / "dataset"
    for name, data in _files("run-a", W["run-a"]).items():
        (inp / name).parent.mkdir(parents=True, exist_ok=True)
        (inp / name).write_bytes(data)
    rep = adapters.fetch({"run-a": SPECS["run-a"]}, tmp_path / "input", tmp_path / "out")
    assert rep["ok"] is True and (tmp_path / "out" / "run-a" / "adapter_model.safetensors").read_bytes() == W["run-a"]


def test_an_adapter_whose_sha256_is_not_the_committed_one_is_refused_and_removed(tmp_path):
    inp = _kaggle_input(tmp_path)
    specs = {**SPECS, "run-2gpu": {**SPECS["run-2gpu"], "sha256": "0" * 64}}
    rep = adapters.fetch(specs, inp, tmp_path / "out")
    assert rep["ok"] is False and any(p.startswith("run-2gpu: adapter_model.safetensors sha256") for p in rep["problems"])
    assert not (tmp_path / "out" / "run-2gpu").exists()


def test_a_missing_adapter_is_refused(tmp_path):
    inp = _kaggle_input(tmp_path)
    (inp / "train-to-serve-n31-lora-2gpu" / "n31_adapters.zip").unlink()
    rep = adapters.fetch(SPECS, inp, tmp_path / "out")
    assert rep["ok"] is False and any(p.startswith("run-2gpu: not found") for p in rep["problems"])


def _unpacked(base: Path, label: str, weights: bytes) -> None:
    for name, data in _files(label, weights).items():
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_bytes(data)


def test_a_kernel_output_with_the_zip_and_the_unpacked_adapter_is_taken_once(tmp_path):
    """The N2.1 and N3.1 kernels saved their adapter folders (WORK) next to the zip: two copies of the same bytes."""
    inp = _kaggle_input(tmp_path)
    _unpacked(inp / "train-to-serve-n31-lora-2gpu" / "n31", "run-2gpu", W["run-2gpu"])
    rep = adapters.fetch(SPECS, inp, tmp_path / "out")
    assert rep["ok"] is True, rep["problems"]
    a = rep["adapters"]["run-2gpu"]
    assert a["kind"] == "zip" and len(a["also_found"]) == 1 and a["also_found"][0].endswith("run-2gpu/adapter")


def test_of_two_copies_only_the_one_with_the_committed_sha256_is_taken(tmp_path):
    inp = _kaggle_input(tmp_path)
    (inp / "train-to-serve-n41-lora-vs-qlora" / "n41_adapters.zip").unlink()
    _zip(inp / "a" / "n41_adapters.zip", _files("run-qlora", b"not the committed adapter"))
    _unpacked(inp / "b", "run-qlora", W["run-qlora"])
    rep = adapters.fetch(SPECS, inp, tmp_path / "out")
    assert rep["ok"] is True, rep["problems"]
    assert rep["adapters"]["run-qlora"]["kind"] == "dir"
    assert (tmp_path / "out" / "run-qlora" / "adapter_model.safetensors").read_bytes() == W["run-qlora"]


def test_when_no_copy_has_the_committed_sha256_every_copy_is_reported(tmp_path):
    inp = _kaggle_input(tmp_path)
    _unpacked(inp / "b", "run-qlora", b"also wrong")
    specs = {"run-qlora": {**SPECS["run-qlora"], "sha256": "0" * 64}}
    rep = adapters.fetch(specs, inp, tmp_path / "out")
    assert rep["ok"] is False and sum(p.startswith("run-qlora:") and "sha256" in p for p in rep["problems"]) == 2
    assert not (tmp_path / "out" / "run-qlora").exists()


@pytest.mark.parametrize(("change", "match"), [({"r": 8}, "rank"), ({"model": "Qwen/Other"}, "base model"),
                                               ({"targets": ["q_proj"]}, "target modules")])
def test_an_adapter_config_that_is_not_the_runs_is_refused(tmp_path, change, match):
    inp = tmp_path / "input"
    kw = {"r": change.get("r", 16), "model": change.get("model", MODEL), "targets": change.get("targets")}
    _zip(inp / "k" / "n21_adapters.zip", _files("run-a", W["run-a"], **kw))
    rep = adapters.fetch({"run-a": SPECS["run-a"]}, inp, tmp_path / "out")
    assert rep["ok"] is False and any(match in p for p in rep["problems"]), rep["problems"]


@pytest.mark.parametrize("member", ["adapter_model.safetensors", "adapter_config.json"])
def test_an_adapter_missing_a_file_is_refused(tmp_path, member):
    inp = tmp_path / "input"
    files = {k: v for k, v in _files("run-a", W["run-a"]).items() if not k.endswith(member)}
    _zip(inp / "k" / "n21_adapters.zip", files)
    rep = adapters.fetch({"run-a": SPECS["run-a"]}, inp, tmp_path / "out")
    assert rep["ok"] is False and any(member in p for p in rep["problems"])


def test_a_symlinked_member_is_refused(tmp_path):
    inp = tmp_path / "input"
    z = _zip(inp / "k" / "n21_adapters.zip", {})
    with zipfile.ZipFile(z, "w") as zf:
        for name, data in _files("run-a", W["run-a"]).items():
            info = zipfile.ZipInfo(name)
            if name.endswith(".json"):
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, data)
    rep = adapters.fetch({"run-a": SPECS["run-a"]}, inp, tmp_path / "out")
    assert rep["ok"] is False and any("symlink" in p for p in rep["problems"])


def test_a_duplicate_member_is_refused(tmp_path):
    inp = tmp_path / "input"
    z = inp / "k" / "n21_adapters.zip"
    z.parent.mkdir(parents=True)
    with zipfile.ZipFile(z, "w") as zf:
        for name, data in _files("run-a", W["run-a"]).items():
            zf.writestr(name, data)
        with pytest.warns(UserWarning):
            zf.writestr("run-a/adapter/adapter_model.safetensors", b"other")
    rep = adapters.fetch({"run-a": SPECS["run-a"]}, inp, tmp_path / "out")
    assert rep["ok"] is False and any("duplicate" in p for p in rep["problems"])


def test_an_oversize_member_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(adapters, "MAX_FILE_BYTES", 500)
    rep = adapters.fetch({"run-a": SPECS["run-a"]}, _kaggle_input(tmp_path), tmp_path / "out")
    assert rep["ok"] is False and any("bytes" in p for p in rep["problems"])


def test_an_existing_output_folder_is_never_written_over(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "x").write_text("x")
    with pytest.raises(adapters.AdapterError, match="exists"):
        adapters.fetch(SPECS, _kaggle_input(tmp_path), out)


def test_a_symlinked_search_folder_is_not_followed(tmp_path):
    inp = _kaggle_input(tmp_path)
    (tmp_path / "input2").mkdir()
    os.symlink(inp, tmp_path / "input2" / "link")
    rep = adapters.fetch(SPECS, tmp_path / "input2", tmp_path / "out")
    assert rep["ok"] is False and all(p.split(":")[1].strip().startswith("not found") for p in rep["problems"])


def test_the_specs_come_from_the_config_and_the_committed_train_summaries():
    cfg = serve.load_config(h.SERVE_CONFIG)
    tc = train.load_config(h.ROOT / "configs" / "train" / "lora_1gpu.yaml")
    specs = adapters.specs(cfg, tc, h.ROOT)
    assert list(specs) == ["run-a", "run-2gpu", "run-qlora"]
    assert specs["run-a"]["sha256"] == "e5cd45d5f50083728e775e8002f6452d5fcaaa9a392c6b7d4716a42f744e528b"
    assert specs["run-2gpu"]["sha256"] == "f5e2d0ef9d3d44ecd4ed2367374224f2bd576c09c5e48db56d2711e3dbe22d8e"
    assert specs["run-qlora"]["sha256"] == "b8a764f6fabb5438777f33731b52fc24dfd9e0e60ba9cb57b0bbe00608d9a5d0"
    assert {s["zip"] for s in specs.values()} == {"n21_adapters.zip", "n31_adapters.zip", "n41_adapters.zip"}
    assert all(s["r"] == 16 and s["model"] == MODEL and sorted(s["targets"]) == sorted(TARGETS) for s in specs.values())


def test_a_summary_for_another_model_is_refused(tmp_path):
    root = h.make_root(tmp_path)
    p = root / "results" / "n31" / "runs" / "run-2gpu" / "train_summary.json"
    s = json.loads(p.read_text())
    s["model"] = "Qwen/Other"
    p.write_text(json.dumps(s))
    cfg = serve.load_config(root / "configs" / "serve" / "multilora.yaml")
    with pytest.raises(adapters.AdapterError, match="run-2gpu"):
        adapters.specs(cfg, train.load_config(root / "configs" / "train" / "lora_1gpu.yaml"), root)
