"""N3.1: the measured 2-GPU scaling run is committed (skips until the owner's Kaggle run lands; proofs-run fails a
skipped proof, so TS-03 cannot go green before then). A committed run that failed, or that landed labelled partial,
fails here and names the step: it never looks like a run that has not happened yet."""
import json
from pathlib import Path

import pytest

from t2s import scaling, train

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "n31"
CFG_ONE = ROOT / "configs" / "train" / "lora_1gpu.yaml"
CFG_TWO = ROOT / "configs" / "train" / "lora_2gpu_ddp.yaml"


def contract_problems(results: Path) -> list[str] | None:
    """None while nothing measured is committed; otherwise every way the committed run falls short of TS-03."""
    session_file, landing_file = results / "session.json", results / "LANDING.json"
    problems: list[str] = []
    if session_file.is_file():
        session = json.loads(session_file.read_text())
        if session.get("failed_step") is not None:
            return [f"results/n31 holds a failed run: failed_step {session['failed_step']!r} ({session.get('error')})"]
    if landing_file.is_file() and json.loads(landing_file.read_text()).get("status") != "full":
        return [f"results/n31 landed labelled {json.loads(landing_file.read_text()).get('status')!r}, not a full run"]
    if not session_file.is_file():
        return None
    c1, c2 = train.load_config(CFG_ONE), train.load_config(CFG_TWO)
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    threshold = scaling.threshold_from_prereg(prereg)
    problems += scaling.check(results, c1, c2, threshold=threshold, target_loss=scaling.target_from_prereg(prereg))
    rep = json.loads((results / "scaling.json").read_text())
    if rep.get("simulated") is not False:
        problems.append("scaling.json is not a measured run")
    if rep.get("comparable") is not True or rep.get("verdict") not in ("PASS", "FAIL"):
        problems.append(f"the runs are not comparable: {rep.get('problems')}")
    manifest = json.loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())
    for label, world in ((rep.get("two"), 2), (rep.get("one"), 1)):
        ts = json.loads((results / "runs" / str(label) / "train_summary.json").read_text())
        if ts["data_hash"] != manifest["data_hash"] or ts["world_size"] != world or ts["steps"] != c1["train"]["max_steps"]:
            problems.append(f"{label}: data hash, world size or steps is not the plan's")
        if len(ts["ranks"]) != world or not all("T4" in r["gpu_name"] and r["peak_mem_alloc_mb"] > 0 for r in ts["ranks"]):
            problems.append(f"{label}: every rank must be a T4 with its peak memory")
        rows = [json.loads(x) for x in (results / "runs" / str(label) / "gpu_samples.jsonl").read_text().splitlines()]
        if {r["gpu_idx"] for r in rows} != set(range(world)):
            problems.append(f"{label}: GPU samples do not cover every device")
    log = (ROOT / "docs" / "compute-log.md").read_text()
    if not all(json.loads((results / "runs" / lab / "train_summary.json").read_text())["run_id"] in log
               for lab in (rep.get("one"), rep.get("two"))):
        problems.append("docs/compute-log.md does not name both run ids")
    return problems


def test_measured_scaling_run_is_committed_with_efficiency_and_memory_per_gpu():
    """TS-03's contract proof."""
    problems = contract_problems(RESULTS)
    if problems is None:
        pytest.skip("waiting for the owner's Kaggle run: no measured results/n31 committed yet")
    assert problems == []


def test_a_committed_failed_or_partial_run_fails_the_contract_and_names_the_step(tmp_path):
    (tmp_path / "session.json").write_text(json.dumps({"failed_step": "train-1gpu", "error": "boom"}))
    assert "train-1gpu" in contract_problems(tmp_path)[0]
    (tmp_path / "session.json").write_text(json.dumps({"failed_step": None}))
    (tmp_path / "LANDING.json").write_text(json.dumps({"status": "partial"}))
    assert "partial" in contract_problems(tmp_path)[0]
    assert contract_problems(tmp_path / "nothing") is None
