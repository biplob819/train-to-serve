"""TS-04's contract proof: the measured Kaggle results in results/n41, landed by `t2s land --node N4.1`. It skips until
they are committed. Then methods.json must follow from the committed run and eval files, under the configs and the
prereg's Amendment 2, with a 4-bit base for QLoRA on a T4, and the probe's full_fit.json. A committed failed or partial run fails this test, naming
the step (results are published either way, but TS-04 cannot go green on one)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2s import guards, methods, train

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "n41"


def test_measured_method_comparison_is_committed_with_memory_speed_and_quality_per_method():
    if not RESULTS.exists():
        pytest.skip("no measured N4.1 run is committed yet (the owner's answers and the Kaggle run come first)")
    landing = json.loads((RESULTS / "LANDING.json").read_text())
    assert landing["status"] == "full", f"a {landing['status']} run is committed (failed at {landing['failed_step']})"
    session = json.loads((RESULTS / "session.json").read_text())
    assert session["failed_step"] is None
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    cl = train.load_config(ROOT / "configs" / "train" / "lora_1gpu.yaml")
    cq = train.load_config(ROOT / "configs" / "train" / "qlora_1gpu.yaml")
    assert guards.n41_prereg_problems([cl, cq]) == []
    criteria, target = methods.criteria_from_prereg(prereg), methods.target_from_prereg(prereg)
    assert methods.check(RESULTS, cl, cq, criteria=criteria, target_loss=target) == []
    rep = json.loads((RESULTS / "methods.json").read_text())
    assert rep["comparable"] is True and rep["simulated"] is False and rep["problems"] == []
    assert rep["verdict"] in ("PASS", "FAIL", "reported, not judged")
    runs = rep["runs"]
    assert runs["run-qlora"]["quantized"] is True and runs["run-qlora"]["linear4bit_modules"] > 0
    assert runs["run-lora"]["quantized"] is False
    for label in methods.RUN_LABELS:
        assert all("T4" in g for g in runs[label]["gpu_names"])
        assert runs[label]["steady_tokens_per_s"] > 0 and runs[label]["peak_mem_alloc_mb_per_gpu"][0] > 0
    assert set(rep["quality"]) == set(methods.EVAL_LABELS)
    log = (ROOT / "docs" / "compute-log.md").read_text()
    for label in methods.RUN_LABELS:
        assert runs[label]["run_id"] in log, "the compute-log row names the run ids"
    # D-18 OD-1 (b), D-19: the full fine-tune memory-fit probe, a measured fits or does not fit, not judged.
    fit = json.loads((RESULTS / "full_fit.json").read_text())
    assert fit["ok"] is True and fit["simulated"] is False and fit["judged"] is False and "T4" in fit["gpu_name"]
    assert fit["model"] == "Qwen/Qwen2.5-0.5B-Instruct" and isinstance(fit["fits"], bool)
    if fit["fits"]:
        assert fit["peak_mem_alloc_mb_step"] >= fit["peak_mem_alloc_mb_fwd_bwd"] > 0
    else:
        assert fit["oom_stage"] in ("load", "forward", "backward", "optimizer step")
    assert landing["full_fit"]["fits"] is fit["fits"]
