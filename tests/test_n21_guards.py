"""N2.1 safety: a measured run cannot start on an unfilled prereg or on data other than the committed held-out set,
and the results bundle never carries weights."""
import json
import shutil
import zipfile
from pathlib import Path

import pytest
from n21_helpers import FIXTURE, REAL_CONFIG

from t2s import cli, data, guards, train
from t2s.data import Prepared

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results" / "data" / "gretel_manifest.json"


def _root(tmp: Path, prereg: str | None = None, manifest: dict | None = None) -> Path:
    (tmp / "docs").mkdir(parents=True, exist_ok=True)
    (tmp / "results" / "data").mkdir(parents=True, exist_ok=True)
    (tmp / "docs" / "prereg.md").write_text((ROOT / "docs" / "prereg.md").read_text() if prereg is None else prereg)
    m = json.loads(MANIFEST.read_text()) if manifest is None else manifest
    (tmp / "results" / "data" / "gretel_manifest.json").write_text(json.dumps(m))
    return tmp


def _prepared(data_hash: str, n_eval: int) -> Prepared:
    return Prepared(splits={"train": [], "val": [], "eval": [{}] * n_eval}, data_hash=data_hash)


def _no_model_loading(*args, **kwargs):
    raise AssertionError("a measured run reached model loading: the guard did not refuse it first")


def test_measured_run_refuses_unfilled_prereg_or_unpinned_data_and_never_bundles_weights(tmp_path, monkeypatch):
    # L-11: with the guard broken, the CLI calls below would load Qwen2.5-1.5B from the Hub (a 3 GB download and a
    # hang). Model and tokenizer loading are stubbed so a broken guard fails here at once, with no network.
    for name in ("build_base", "load_adapter", "HFTokenizer"):
        monkeypatch.setattr(train, name, _no_model_loading)
    cfg = train.load_config(REAL_CONFIG)
    committed = json.loads(MANIFEST.read_text())
    good = _prepared(committed["data_hash"], committed["counts"]["eval"])

    # The repository as committed: the real config may run on the committed held-out set.
    assert guards.measured_run_problems(cfg, good, root=ROOT) == []
    guards.check_measured_run(cfg, good, root=ROOT)

    # Each broken input is refused on its own.
    for prereg in ["", "Tuned adapter beats base by [X] points.", "spread within XX%", "TBD"]:
        root = _root(tmp_path / f"p{len(prereg)}", prereg=prereg)
        assert guards.measured_run_problems(cfg, good, root=root), prereg
        with pytest.raises(guards.RefusedRun):
            guards.check_measured_run(cfg, good, root=root)
    root = _root(tmp_path / "ok")
    assert guards.measured_run_problems(cfg, good, root=root) == []
    with pytest.raises(guards.RefusedRun, match="data hash"):
        guards.check_measured_run(cfg, _prepared("0" * 64, committed["counts"]["eval"]), root=root)
    with pytest.raises(guards.RefusedRun, match="eval rows"):
        guards.check_measured_run(cfg, _prepared(committed["data_hash"], 3578), root=root)
    (root / "results" / "data" / "gretel_manifest.json").unlink()
    with pytest.raises(guards.RefusedRun, match="manifest"):
        guards.check_measured_run(cfg, good, root=root)

    # Every CLI step that touches a model or writes results calls the guard before loading anything.
    fixture_data = tmp_path / "fixture_data"
    data.write_prepared(data.prepare(data.load_local(FIXTURE), seed=0, val_size=3), fixture_data)
    common = ["--config", str(REAL_CONFIG), "--data", str(fixture_data)]
    for argv in (["train", *common, "--out", str(tmp_path / "w")],
                 ["generate", *common, "--results", str(tmp_path / "r"), "--pass", "base"],
                 ["score", *common, "--results", str(tmp_path / "r"), "--registry", str(tmp_path / "r.sqlite")]):
        with pytest.raises(guards.RefusedRun, match="data hash"):
            cli.main(argv)
    assert not (tmp_path / "w").exists() and not (tmp_path / "r").exists()

    # A simulated config (CPU tests) is not a measured run.
    guards.check_measured_run({**cfg, "simulated": True}, _prepared("0" * 64, 1), root=root)

    # The bundle zips results and refuses any weight file inside them.
    results = tmp_path / "results_n21"
    (results / "eval" / "base").mkdir(parents=True)
    (results / "summary.json").write_text("{}")
    (results / "eval" / "base" / "scores.json").write_text("{}")
    files = guards.bundle(results, tmp_path / "out.zip")
    assert sorted(files) == ["n21/eval/base/scores.json", "n21/summary.json"]
    assert sorted(zipfile.ZipFile(tmp_path / "out.zip").namelist()) == sorted(files)
    for name in ["adapter_model.safetensors", "pytorch_model.bin", "optimizer.pt", "x.gguf", "m.pth", "c.ckpt"]:
        bad = results / "runs" / "run-a" / name
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b"\0" * 8)
        with pytest.raises(guards.RefusedRun, match="weight"):
            guards.bundle(results, tmp_path / "out2.zip")
        shutil.rmtree(results / "runs")
    assert not (tmp_path / "out2.zip").exists(), "a refused bundle leaves no zip behind"


def test_prep_pins_the_eval_rows_to_a_committed_manifest(tmp_path):
    """On Kaggle the held-out set is the committed manifest's kept ids, so another SQLite build cannot change it;
    prep fails when the result's hash differs from the manifest's."""
    assert cli.main(["prep", "--source", str(FIXTURE), "--out", str(tmp_path / "a"), "--val-size", "3"]) == 0
    manifest = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert cli.main(["prep", "--source", str(FIXTURE), "--out", str(tmp_path / "b"), "--val-size", "3",
                     "--eval-ids-from", str(tmp_path / "a" / "manifest.json")]) == 0
    pinned = json.loads((tmp_path / "b" / "manifest.json").read_text())
    assert pinned["data_hash"] == manifest["data_hash"] and pinned["eval_pinned_to"] == manifest["data_hash"]
    assert pinned["counts"] == manifest["counts"]
    assert pinned["eval_dropped_by_reason"] == manifest["eval_dropped_by_reason"]
    # One more id marked dropped: a different held-out set, so prep refuses and writes nothing.
    other = {**manifest, "eval_dropped_ids": [*manifest["eval_dropped_ids"],
                                             json.loads((tmp_path / "a" / "eval.jsonl").read_text().splitlines()[0])["id"]]}
    (tmp_path / "other.json").write_text(json.dumps(other))
    assert cli.main(["prep", "--source", str(FIXTURE), "--out", str(tmp_path / "c"), "--val-size", "3",
                     "--eval-ids-from", str(tmp_path / "other.json")]) == 1
    assert not (tmp_path / "c").exists()
