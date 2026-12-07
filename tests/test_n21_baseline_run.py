"""N2.1: the measured Kaggle run is committed with its loss curve and held-out score (skips until the owner's run
lands; proofs-run fails a skipped proof, so TS-02 cannot go green before then). A committed run that failed, or that
landed labelled partial, fails here and names the step: it never looks like a run that has not happened yet."""
import json
from pathlib import Path

import pytest
import yaml

from t2s import baseline

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "n21"
CONFIG = ROOT / "configs" / "train" / "lora_1gpu.yaml"


def test_measured_baseline_is_committed_with_loss_curve_and_held_out_score():
    """TS-02's contract proof. Everything is recomputed from the committed per-row flags by check_results; the rest
    are the facts that make it the measured run the prereg asks for."""
    summary_file, session_file, landing_file = (RESULTS / f for f in ("summary.json", "session.json", "LANDING.json"))
    if session_file.is_file():
        session = json.loads(session_file.read_text())
        assert session.get("failed_step") is None, (
            f"results/n21 holds a failed run: failed_step {session.get('failed_step')!r} ({session.get('error')})")
    if landing_file.is_file():
        landing = json.loads(landing_file.read_text())
        assert landing.get("status") == "full", f"results/n21 landed labelled {landing.get('status')!r}, not a full run"
    if not session_file.is_file() and (not summary_file.is_file()
                                       or json.loads(summary_file.read_text()).get("simulated", True)):
        pytest.skip("waiting for the owner's Kaggle run: no measured results/n21 committed yet")
    assert baseline.check_results(RESULTS) == []
    s = json.loads(summary_file.read_text())
    cfg = yaml.safe_load(CONFIG.read_text())
    manifest = json.loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())
    assert s["simulated"] is False
    assert s["model"] == "Qwen/Qwen2.5-1.5B-Instruct" and s["model_revision"] == cfg["model"]["revision"]  # D-2
    assert s["data_hash"] == manifest["data_hash"]
    assert s["n_eval"] == manifest["counts"]["eval"] == 3579
    assert s["n_excluded"] < 0.01 * s["n_eval"], "more than 1% of gold rows excluded: review before publishing"
    assert set(s["scores"]) == {"base", "base-chat", "run-a", "run-b"}
    for label in ("run-a", "run-b"):
        ts = json.loads((RESULTS / "runs" / label / "train_summary.json").read_text())
        assert "T4" in ts["gpu_name"] and ts["fp16"] is True and ts["attn_implementation"] == "sdpa"
        assert ts["steps"] == cfg["train"]["max_steps"] and ts["peak_mem_alloc_mb"] > 0
        assert ts["gpu_samples"] > 0
    session = json.loads((RESULTS / "session.json").read_text())
    assert session["tag"] and session["provider"] == "kaggle"
    assert session["failed_step"] is None, f"the run failed at {session['failed_step']}: {session.get('error')}"
    assert (RESULTS / "pip-freeze.txt").is_file()
    log = (ROOT / "docs" / "compute-log.md").read_text()
    assert all(rid in log for rid in s["runs"].values()), "compute-log.md does not name both run ids"
