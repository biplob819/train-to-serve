"""TS-05 contract: the measured N5.1 run, once landed in results/n51 by `t2s land --node N5.1`. It skips until then,
so the row cannot go green before the run; a committed failed or partial run fails it and names the step."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2s import gate, land_n51, serve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "n51"


def test_measured_gate_and_multilora_run_is_committed_with_overhead_per_concurrency():
    if not (RESULTS / "LANDING.json").is_file():
        pytest.skip("results/n51 is not landed yet: the measured N5.1 run comes after the owner's Amendment 3")
    landing = json.loads((RESULTS / "LANDING.json").read_text())
    session = json.loads((RESULTS / "session.json").read_text())
    assert landing["status"] == "full" and session["failed_step"] is None, \
        f"a partial run is published, but it cannot make TS-05 green (failed at {session['failed_step']})"
    expect = land_n51.expectations(ROOT, landing["tag"])
    assert landing["prereg_sha256"] == expect.prereg_sha256 == session["prereg_sha256"]
    # The gate: recomputed from the landed passes, every adapter the committed one, the bad adapter blocked.
    problems = gate.check(RESULTS, RESULTS / "eval", **land_n51.gate_kwargs(expect, RESULTS))
    assert problems == [], problems
    g = json.loads((RESULTS / "gate.json").read_text())
    assert g["refused"] is False and g["blocked_bad"] is True, "TS-05: the promotion rule blocks a bad adapter"
    for lab, sha in expect.expected.items():
        assert g["decisions"][lab]["adapter_sha256"] == sha
    # Serving: every raw run a measured ibench run on a T4, serving.json recomputed, overhead at every level.
    assert serve.raw_schema_problems(RESULTS) == []
    for r in [json.loads(x) for x in (RESULTS / "serve_runs.jsonl").read_text().splitlines() if x.strip()]:
        run = json.loads((RESULTS / "raw" / r["run_id"] / "run.json").read_text())
        assert run["simulated"] is False and run["engine"] == "vllm" and "T4" in run["gpu_name"]
    assert serve.check(RESULTS, expect.serve_cfg, expect.criteria) == []
    rep = json.loads((RESULTS / "serving.json").read_text())
    for c in expect.serve_cfg["serve"]["levels"]:
        assert rep["overhead"]["multi"][str(c)]["p50"][expect.criteria["metric"]] is not None
    assert rep["verdict"] in ("PASS", "FAIL", "invalid"), "published pass or fail"
