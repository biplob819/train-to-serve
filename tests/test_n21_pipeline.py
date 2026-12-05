"""N2.1 on CPU: the whole Kaggle pipeline (prep, two seeded training runs, four generation passes, scoring, promotion,
repeatability, bundle) on a tiny local HF-format model, checked by the same `check_results` the contract proof
applies to the real run. Tampering with any committed number must make the check fail."""
import json
import shutil
import zipfile
from pathlib import Path

import pytest
from n21_helpers import FIXTURE, build_tiny_hf_model, tiny_config

from t2s import baseline, cli
from t2s.registry import Registry


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("n21")
    model_dir = build_tiny_hf_model(tmp / "model")
    config = str(tiny_config(tmp, model_dir))
    data_dir, results, work = tmp / "data", tmp / "results" / "n21", tmp / "work"
    reg = str(results / "registry.sqlite")
    assert cli.main(["prep", "--source", str(FIXTURE), "--out", str(data_dir), "--val-size", "3"]) == 0
    for label in ("run-a", "run-b"):
        assert cli.main(["train", "--config", config, "--data", str(data_dir), "--label", label,
                         "--out", str(work / label), "--checkpoints", str(work / f"{label}-ckpt"),
                         "--results", str(results), "--registry", reg]) == 0
    assert cli.main(["generate", "--config", config, "--data", str(data_dir), "--results", str(results),
                     "--engine", "hf", "--pass", "base", "--pass", "base-chat:chat",
                     "--pass", f"run-a={work / 'run-a' / 'adapter'}",
                     "--pass", f"run-b={work / 'run-b' / 'adapter'}"]) == 0
    assert cli.main(["score", "--config", config, "--data", str(data_dir), "--results", str(results),
                     "--registry", reg]) == 0
    assert cli.main(["bundle", "--results", str(results), "--out", str(tmp / "n21_results.zip")]) == 0
    return tmp, results


def test_n21_pipeline_end_to_end_on_cpu(pipeline):
    tmp, results = pipeline
    assert baseline.check_results(results) == []

    summary = json.loads((results / "summary.json").read_text())
    assert summary["simulated"] is True and summary["n_eval"] == 7
    assert set(summary["scores"]) == {"base", "base-chat", "run-a", "run-b"}
    assert set(summary["runs"]) == {"run-a", "run-b"}
    with Registry(results / "registry.sqlite") as reg:
        runs = {r["run_id"]: r for r in reg.runs()}
        assert set(runs) == set(summary["runs"].values())
        a, b = (runs[summary["runs"][k]] for k in ("run-a", "run-b"))
        assert a["config_hash"] == b["config_hash"] and a["seed"] == b["seed"] == 0
        assert [m["step"] for m in reg.metrics(a["run_id"])] == [1, 2, 3]
        q = reg.quality(f"base:{summary['model']}")
        assert sorted(x["metric"] for x in q) == ["exec_acc", "valid_sql_rate"] and all(x["simulated"] for x in q)

    # Independent of check_results: each committed rate is the plain mean of its per-row flags.
    for label in summary["scores"]:
        rows = [json.loads(ln) for ln in (results / "eval" / label / "predictions.jsonl").read_text().splitlines()]
        scored = [r for r in rows if r["correct"] is not None]
        n = len(scored)
        assert summary["scores"][label]["exec_acc"] == pytest.approx(100 * sum(r["correct"] for r in scored) / n)
        assert summary["scores"][label]["valid_sql_rate"] == pytest.approx(100 * sum(r["valid"] for r in scored) / n)
    promo = json.loads((results / "promotion.json").read_text())
    assert promo["detail"]["seed"] == 0 and promo["detail"]["n_boot"] == 10_000, "the config's eval seed, prereg n"
    assert promo["base"] == "base" and promo["adapter"] == "run-a" and isinstance(promo["promote"], bool)
    assert promo["rule"]["min_gain"] == 5.0 and promo["rule"]["max_valid_drop"] == 2.0
    rep = json.loads((results / "repeatability.json").read_text())
    assert rep["tolerance"] == 1.0 and rep["labels"] == ["run-a", "run-b"]
    # Same seed on CPU in fp32: the two adapters are identical, so their scores are too.
    assert rep["abs_diff"] == 0.0 and rep["within_tolerance"] is True
    gold = json.loads((results / "gold.json").read_text())
    assert gold["n"] == 7 and gold["excluded"] == {}
    scores = json.loads((results / "eval" / "base" / "scores.json").read_text())
    assert set(scores["by_type"]) and scores["n"] == 7
    meta = json.loads((results / "eval" / "base" / "meta.json").read_text())
    assert meta["engine"] == "hf" and meta["generation"]["do_sample"] is False
    assert meta["generation"]["repetition_penalty"] == 1.0

    names = zipfile.ZipFile(tmp / "n21_results.zip").namelist()
    assert "n21/summary.json" in names and "n21/registry.sqlite" in names
    assert not [n for n in names if n.endswith((".safetensors", ".bin", ".pt"))]


def _rewrite_json(path: Path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj))


def _rewrite_lines(path: Path, fn):
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(r) + "\n" for r in fn(rows)))


def _flip_first_scored(rows):
    for r in rows:
        if r["correct"] is not None:
            r["correct"] = 1 - r["correct"]
            break
    return rows


def _gpu_row(d: Path, **extra):
    """One GPU sample with the count kept consistent, so only the column check can catch it."""
    rid = json.loads((d / "runs" / "run-a" / "train_summary.json").read_text())["run_id"]
    (d / "runs" / "run-a" / "gpu_samples.jsonl").write_text(json.dumps(
        {"run_id": rid, "t_s": 0.0, "gpu_idx": 0, "util_pct": 1.0, "mem_used_mb": 1.0, "power_w": None, **extra})
        + "\n")
    _rewrite_json(d / "runs" / "run-a" / "train_summary.json", lambda o: o.update(gpu_samples=1))


TAMPER = {
    "promotion gain": lambda d: _rewrite_json(d / "promotion.json", lambda o: o.update(gain=o["gain"] + 6)),
    "promotion verdict": lambda d: _rewrite_json(d / "promotion.json", lambda o: o.update(promote=not o["promote"])),
    "score": lambda d: _rewrite_json(d / "eval" / "run-a" / "scores.json",
                                     lambda o: o.update(exec_acc=o["exec_acc"] + 1)),
    "by-type score": lambda d: _rewrite_json(d / "eval" / "base" / "scores.json",
                                             lambda o: next(iter(o["by_type"].values())).update(n=99)),
    "per-row flag": lambda d: _rewrite_lines(d / "eval" / "run-b" / "predictions.jsonl", _flip_first_scored),
    "dropped prediction row": lambda d: _rewrite_lines(d / "eval" / "base" / "predictions.jsonl", lambda r: r[1:]),
    "repeatability verdict": lambda d: _rewrite_json(d / "repeatability.json",
                                                     lambda o: o.update(within_tolerance=not o["within_tolerance"])),
    "loss curve": lambda d: _rewrite_lines(d / "runs" / "run-a" / "train_metrics.jsonl", lambda r: r[:-1]),
    "loss value": lambda d: _rewrite_lines(d / "runs" / "run-b" / "train_metrics.jsonl",
                                           lambda r: [{**r[0], "loss": r[0]["loss"] + 1}, *r[1:]]),
    "gold exclusion": lambda d: _rewrite_json(d / "gold.json", lambda o: o.update(excluded={"1": "timeout"})),
    "gpu sample columns": lambda d: _gpu_row(d, extra=1),
    "train summary simulated flag": lambda d: _rewrite_json(d / "runs" / "run-a" / "train_summary.json",
                                                            lambda o: o.update(simulated=not o["simulated"])),
    "simulated flag": lambda d: _rewrite_json(d / "summary.json", lambda o: o.update(simulated=False)),
    "quality export": lambda d: _rewrite_lines(d / "quality.jsonl",
                                               lambda r: [{**r[0], "score": r[0]["score"] + 1}, *r[1:]]),
    "adapter hash": lambda d: _rewrite_json(d / "runs" / "run-a" / "train_summary.json",
                                            lambda o: o.update(adapter_sha256="0" * 64)),
    "weights in results": lambda d: (d / "runs" / "run-a" / "adapter_model.safetensors").write_bytes(b"\0"),
    "missing file": lambda d: (d / "eval" / "base-chat" / "scores.json").unlink(),
}


def test_a_consistent_gpu_sample_passes(pipeline, tmp_path):
    """The control for the GPU tamper case: a well-formed sample with a matching count is accepted."""
    _, results = pipeline
    copy = tmp_path / "n21"
    shutil.copytree(results, copy)
    _gpu_row(copy)
    assert baseline.check_results(copy) == []


@pytest.mark.parametrize("name", sorted(TAMPER))
def test_check_results_catches_tampering(pipeline, tmp_path, name):
    _, results = pipeline
    copy = tmp_path / "n21"
    shutil.copytree(results, copy)
    assert baseline.check_results(copy) == []
    TAMPER[name](copy)
    assert baseline.check_results(copy), f"{name} went unnoticed"
