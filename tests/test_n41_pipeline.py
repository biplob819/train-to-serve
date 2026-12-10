"""N4.1 on the CPU: a LoRA and a QLoRA run of the tiny model from the real configs (the QLoRA one cannot be 4-bit
here, so it is simulated and records `quantized: false`), three eval passes on HF generate, and `t2s method-report`.
One module fixture runs the whole path once; every test reads its outputs."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import n31_helpers as h31
import n41_helpers as h
import pytest

from t2s import cli, methods, train

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("n41")
    data = h31.prepared(tmp)
    cl = h31.tiny_config(tmp, h.CFG_LORA, "tiny_lora.yaml")
    cq = h31.tiny_config(tmp, h.CFG_QLORA, "tiny_qlora.yaml")
    results = tmp / "results"
    env = h31.env(tmp, CUDA_VISIBLE_DEVICES="0")
    common = ["--data", str(data), "--results", str(results), "--registry", str(results / "registry.sqlite")]
    out = {}
    out["lora"] = h31.run_t2s(["train", "--config", str(cl), "--label", "run-lora", "--out", str(tmp / "wl"),
                               *common], tmp, env)
    out["qlora"] = h31.run_t2s(["train", "--config", str(cq), "--label", "run-qlora", "--out", str(tmp / "wq"),
                                *common], tmp, env)
    out["gen"] = h31.run_t2s(["generate", "--config", str(cl), "--data", str(data), "--results", str(results),
                              "--engine", "hf", "--pass", "base", "--pass", f"run-lora={tmp / 'wl' / 'adapter'}",
                              "--pass", f"run-qlora={tmp / 'wq' / 'adapter'}"], tmp, env)
    out["rep"] = h31.run_t2s(["method-report", "--results", str(results), "--config-lora", str(cl),
                              "--config-qlora", str(cq), *common], tmp, env)
    return {"tmp": tmp, "results": results, "cl": cl, "cq": cq, "data": data, **out}


def _summary(run, label):
    return json.loads((run["results"] / "runs" / label / "train_summary.json").read_text())


def test_n41_pipeline_end_to_end_on_cpu(run):
    """TS-04's logical proof: a LoRA and a QLoRA train, three eval passes and the method report on the CPU, and every
    number in methods.json follows from the run and eval files."""
    for k in ("lora", "qlora", "gen", "rep"):
        assert run[k].returncode == 0, f"{k} failed:\n{run[k].stdout[-3000:]}"
    rep = json.loads((run["results"] / "methods.json").read_text())
    assert rep["comparable"] is True, rep["problems"]
    assert rep["simulated"] is True and rep["verdict"] in ("PASS", "FAIL"), "the committed Amendment 2 judges quality"
    assert rep["verdicts"]["memory"]["judged"] is False and rep["verdicts"]["speed"]["judged"] is False
    assert set(rep["verdicts"]["quality"]["checks"]) == {"ci_lower_bound", "promotion_vs_base"}, "D-18: (c) and (d)"
    cl, cq = train.load_config(run["cl"]), train.load_config(run["cq"])
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    criteria, target = methods.criteria_from_prereg(prereg), methods.target_from_prereg(prereg)
    assert methods.check(run["results"], cl, cq, criteria=criteria, target_loss=target) == []
    assert set(rep["runs"]) == {"run-lora", "run-qlora"} and set(rep["quality"]) == {"base", "run-lora", "run-qlora"}
    for k in ("speed_ratio", "whole_run_speed_ratio", "wall_ratio", "exec_acc_diff", "exec_acc_diff_ci"):
        assert rep["qlora_vs_lora"][k] is not None, k
    assert rep["qlora_vs_lora"]["memory_ratio"] is None, "no CUDA memory on the CPU: no ratio is made up"


def test_the_qlora_run_records_its_method_and_that_its_cpu_base_is_not_4bit(run):
    s = _summary(run, "run-qlora")
    assert s["method"] == "qlora" and s["simulated"] is True
    assert s["quant"] == train.quantization_kwargs(train.load_config(run["cq"]))
    assert s["quantized"] is False and s["linear4bit_modules"] == 0, "a tiny CPU model cannot be 4-bit"
    lo = _summary(run, "run-lora")
    assert lo["method"] == "lora" and lo["quant"] is None and lo["quantized"] is False
    assert s["trainable_params"] == lo["trainable_params"] > 0


def test_both_runs_trained_on_the_same_micro_batches_step_for_step(run):
    a = h.rows(run["results"] / "runs" / "run-lora" / "step_tokens.jsonl")
    b = h.rows(run["results"] / "runs" / "run-qlora" / "step_tokens.jsonl")
    assert len(a) == h31.TINY_TRAIN["max_steps"] and a == b


def test_the_three_passes_are_scored_and_recorded(run):
    for lab in ("base", "run-lora", "run-qlora"):
        d = run["results"] / "eval" / lab
        assert (d / "predictions.jsonl").is_file() and (d / "scores.json").is_file()
    assert (run["results"] / "gold.json").is_file()
    import sqlite3

    con = sqlite3.connect(f"file:{run['results'] / 'registry.sqlite'}?mode=ro", uri=True)
    rows = con.execute("select adapter_id, metric from quality").fetchall()
    con.close()
    ids = {_summary(run, "run-lora")["adapter_id"], _summary(run, "run-qlora")["adapter_id"]}
    assert {a for a, _ in rows} >= ids and {m for _, m in rows} == {"exec_acc", "valid_sql_rate"}


def test_the_method_report_cli_publishes_tampered_results_as_not_comparable(run, tmp_path):
    copy = tmp_path / "r"
    shutil.copytree(run["results"], copy)
    f = copy / "runs" / "run-qlora" / "step_tokens.jsonl"
    rows = h.rows(f)
    rows[0]["tokens"] += 1
    h.write_rows(f, rows)
    code = cli.main(["method-report", "--results", str(copy), "--config-lora", str(run["cl"]), "--config-qlora",
                     str(run["cq"]), "--data", str(run["data"]), "--registry", str(copy / "registry.sqlite")])
    rep = json.loads((copy / "methods.json").read_text())
    assert code == 1 and rep["comparable"] is False
