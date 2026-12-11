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


def test_the_overhead_analysis_in_run_state_reproduces_from_the_raw_runs():
    """L-12/L-14: the decomposition RUN-STATE states (per-step decode time, the gap after the last text chunk, the
    eval pass times, the noise adapter's distance from base) recomputed from the committed files."""
    import statistics as st

    if not (RESULTS / "LANDING.json").is_file():
        pytest.skip("results/n51 is not landed yet")
    rows = [json.loads(x) for x in (RESULTS / "serve_runs.jsonl").read_text().splitlines() if x.strip()]
    dec, gap = {}, {}
    for r in rows:
        for x in (RESULTS / "raw" / r["run_id"] / "requests.jsonl").read_text().splitlines():
            q = json.loads(x)
            assert q["ok"] and q["output_tokens"] == 64
            key = (r["setup"], r["concurrency"])
            dec.setdefault(key, []).append((q["e2e_ms"] - q["ttft_ms"]) / 63)
            gap.setdefault(key, []).append(q["e2e_ms"] - q["ttft_ms"] - 63 * q["tpot_ms"])
    p50 = {k: round(st.median(v), 1) for k, v in dec.items()}
    assert (p50[("base", 1)], p50[("base", 4)], p50[("base", 16)]) == (15.6, 15.9, 19.0)
    assert (p50[("single", 1)], p50[("single", 4)], p50[("single", 16)]) == (37.2, 37.5, 40.6)
    assert (p50[("multi", 1)], p50[("multi", 4)], p50[("multi", 16)]) == (37.3, 71.8, 75.0)
    for s in ("single", "multi"):
        for c in (1, 4, 16):
            share = sum(g > 100 for g in gap[(s, c)]) / len(gap[(s, c)])
            assert round(share, 2) == 0.97, (s, c, share)
    assert all(st.median(gap[("base", c)]) < 5 for c in (1, 4, 16))
    walls = {lab: json.loads((RESULTS / "eval" / lab / "meta.json").read_text())["wall_s"]
             for lab in ("base", "run-a", "run-2gpu", "run-qlora", "bad")}
    assert round(walls["base"], 1) == 109.7 and all(234 < walls[x] < 245 for x in ("run-a", "run-2gpu", "run-qlora", "bad"))
    base = [json.loads(x) for x in (RESULTS / "eval" / "base" / "predictions.jsonl").read_text().splitlines()]
    bad = [json.loads(x) for x in (RESULTS / "eval" / "bad" / "predictions.jsonl").read_text().splitlines()]
    assert sum(a["prediction"] != b["prediction"] for a, b in zip(base, bad, strict=True)) == 493
    assert sum(a["correct"] != b["correct"] for a, b in zip(base, bad, strict=True)) == 82
