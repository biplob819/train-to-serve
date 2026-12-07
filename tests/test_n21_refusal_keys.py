"""L-13 (gpu-cluster-scheduler L-14) applied to N2.1: every refusal set has one test case per key, so a mutation that
drops a single key is caught. The sets: the weight suffixes, the prereg unfilled-slot alternatives, the files a results
folder must hold, the four generation passes, and the smoke check's three kinds of broken output."""
import json
import shutil
from pathlib import Path

import pytest
from n21_helpers import run_cpu_pipeline

from t2s import baseline, cli, generate, guards, train
from t2s.data import Prepared

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())
CFG = train.load_config(ROOT / "configs" / "train" / "lora_1gpu.yaml")
SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".onnx", ".h5")


def test_the_weight_suffixes_are_exactly_these_eight():
    assert guards.WEIGHT_SUFFIXES == SUFFIXES


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_the_bundle_refuses_each_weight_suffix_in_any_case(tmp_path, suffix):
    for name in (f"adapter{suffix}", f"Model{suffix.upper()}", f"deep/er/model{suffix}"):
        results = tmp_path / name.replace("/", "_")
        results.mkdir(parents=True, exist_ok=True)
        (results / "summary.json").write_text("{}")
        target = results / "runs" / "run-a" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\0")
        with pytest.raises(guards.RefusedRun, match="weight"):
            guards.bundle(results, tmp_path / f"{name.replace('/', '_')}.zip")
        assert not (tmp_path / f"{name.replace('/', '_')}.zip").exists()


SLOTS = {"bracket": "gain of [X] points", "angle": "gain of <N> points", "brace": "gain of {N} points",
         "percent": "within XX%", "decimal percent": "within X.X%", "underscores": "gain of ___ points",
         "date": "frozen on (date)", "tbd": "threshold TBD", "todo": "TODO fill this in", "empty brackets": "gain of [] points"}


@pytest.mark.parametrize("name", sorted(SLOTS))
def test_each_kind_of_unfilled_prereg_slot_refuses_a_measured_run(tmp_path, name):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results" / "data").mkdir(parents=True)
    (tmp_path / "docs" / "prereg.md").write_text(f"Filled thresholds.\n\n{SLOTS[name]}\n")
    shutil.copy(ROOT / "results" / "data" / "gretel_manifest.json", tmp_path / "results" / "data")
    prepared = Prepared(splits={"train": [], "val": [], "eval": [{}] * MANIFEST["counts"]["eval"]},
                        data_hash=MANIFEST["data_hash"])
    problems = guards.measured_run_problems(CFG, prepared, root=tmp_path)
    assert any("unfilled slot" in p for p in problems), problems
    (tmp_path / "docs" / "prereg.md").write_text("A markdown [link](https://example.com) and a [citation](docs/x.md).\n")
    assert guards.measured_run_problems(CFG, prepared, root=tmp_path) == [], "a link is not a slot"


# ---------- the files a results folder must hold, one at a time ----------


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    run = run_cpu_pipeline(tmp_path_factory.mktemp("keys"))
    return run["results"], run["config"], run["data"], run["reg"]


REQUIRED = (["summary.json", "gold.json", "promotion.json", "repeatability.json", "quality.jsonl", "registry.sqlite",
             "smoke.json"]
            + [f"eval/{lab}/{f}" for lab in ("base", "base-chat", "run-a", "run-b")
               for f in ("generations.jsonl", "meta.json", "predictions.jsonl", "scores.json")]
            + [f"runs/{lab}/{f}" for lab in ("run-a", "run-b")
               for f in ("train_summary.json", "train_metrics.jsonl", "gpu_samples.jsonl")])


@pytest.mark.parametrize("rel", REQUIRED)
def test_check_results_names_each_missing_required_file(results, tmp_path, rel):
    out = results[0]
    work = tmp_path / "n21"
    shutil.copytree(out, work)
    assert baseline.check_results(work) == []
    (work / rel).unlink()
    assert baseline.check_results(work) == [f"missing {rel}"]


@pytest.mark.parametrize("label", ["base", "base-chat", "run-a", "run-b"])
def test_scoring_refuses_a_missing_generation_pass(results, tmp_path, label):
    out, config, data_dir, _reg = results
    work = tmp_path / "n21"
    shutil.copytree(out, work)
    (work / "eval" / label / "generations.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match=label):
        cli.main(["score", "--config", config, "--data", str(data_dir), "--results", str(work),
                  "--registry", str(tmp_path / "scratch.sqlite")])


# ---------- the smoke check's kinds of broken output ----------

GOOD = ["SELECT 1;", "SELECT 2;", "SELECT 3;", "SELECT 4;"]


@pytest.mark.parametrize("bad, why", [("", "empty output"), ("   \n", "empty output"), ("aaaaaaa", "one character repeated"),
                                      ("���ab", "undecodable")])
def test_smoke_check_flags_each_kind_of_broken_base_output(bad, why):
    base = [bad, *GOOD[1:]]
    problems = generate.smoke_check(base, list(base), [*GOOD[1:], "x"])
    assert any(why in p and p.startswith("base 0") for p in problems), problems
    assert generate.smoke_check(GOOD, list(GOOD), ["a", *GOOD[1:]]) == []
