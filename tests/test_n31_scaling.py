"""N3.1 scaling report on hand-made run folders: the metric exactly as the spec defines it, the comparability rule
(same global batch, same steps, identical per-step tokens), PASS/FAIL against the prereg's 70%, the target loss, the
N2.1 cross-check, every committed number recomputable, and what a missing or failed run does (L-15)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import n31_helpers as h
import pytest

from t2s import scaling, train

ROOT = Path(__file__).resolve().parents[1]
ONE, TWO = "run-1gpu", "run-2gpu"


def _results(tmp: Path, s1: float = 3.65, s2: float = 2.0, two_cfg: Path = h.CFG_DDP) -> tuple[Path, dict, dict]:
    c1, c2 = train.load_config(h.CFG_1GPU), train.load_config(two_cfg)
    h.fake_run(tmp, ONE, c1, world=1, s_per_step=s1, run_id="r1")
    h.fake_run(tmp, TWO, c2, world=2, s_per_step=s2, run_id="r2")
    return tmp, c1, c2


def _rep(tmp, c1, c2, **kw):
    return scaling.report(tmp, ONE, TWO, c1, c2, threshold=kw.pop("threshold", 0.70), **kw)


def test_efficiency_is_the_steady_rate_on_2_gpus_over_twice_the_1_gpu_rate(tmp_path):
    root, c1, c2 = _results(tmp_path, s1=3.65, s2=2.0)
    r = _rep(root, c1, c2)
    assert r["comparable"] is True and r["problems"] == []
    # same tokens in the same steps: the ratio of the rates is the ratio of the step times
    assert r["efficiency"] == pytest.approx(3.65 / (2 * 2.0))
    one = json.loads((root / "runs" / ONE / "train_summary.json").read_text())
    two = json.loads((root / "runs" / TWO / "train_summary.json").read_text())
    r1 = (one["consumed_tokens"] - one["consumed_tokens_at_probe"]) / (one["wall_s"] - one["t_probe_s"])
    r2 = (two["consumed_tokens"] - two["consumed_tokens_at_probe"]) / (two["wall_s"] - two["t_probe_s"])
    assert r["runs"][ONE]["steady_tokens_per_s"] == pytest.approx(r1)
    assert r["runs"][TWO]["steady_tokens_per_s"] == pytest.approx(r2)
    assert r["efficiency"] == pytest.approx(r2 / (2 * r1))
    assert r["efficiency_whole_run"] == pytest.approx(r["runs"][TWO]["tokens_per_s"] / (2 * r["runs"][ONE]["tokens_per_s"]))
    assert r["verdict"] == "PASS" and r["threshold"] == 0.70


def test_below_the_threshold_is_published_as_fail(tmp_path):
    root, c1, c2 = _results(tmp_path, s1=3.65, s2=3.0)
    r = _rep(root, c1, c2)
    assert r["efficiency"] == pytest.approx(3.65 / 6.0) and r["verdict"] == "FAIL"


def test_memory_device_hours_and_per_gpu_names_are_reported(tmp_path):
    root, c1, c2 = _results(tmp_path)
    r = _rep(root, c1, c2)["runs"]
    assert r[TWO]["peak_mem_alloc_mb_per_gpu"] == [10730.0, 10731.0]
    assert r[TWO]["peak_mem_reserved_mb_per_gpu"] == [13946.0, 13946.0]
    assert r[TWO]["gpu_names"] == ["Tesla T4", "Tesla T4"] and r[ONE]["gpu_names"] == ["Tesla T4"]
    assert r[TWO]["device_hours"] == pytest.approx(2 * 2.0 * h.STEPS / 3600)
    assert r[ONE]["device_hours"] == pytest.approx(3.65 * h.STEPS / 3600)
    assert r[TWO]["world_size"] == 2 and r[TWO]["global_batch"] == r[ONE]["global_batch"] == 16


def test_different_step_tokens_mean_not_comparable_and_no_verdict(tmp_path):
    root, c1, c2 = _results(tmp_path)
    f = root / "runs" / TWO / "step_tokens.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[3]["tokens"] += 1
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    r = _rep(root, c1, c2)
    assert r["comparable"] is False and r["verdict"] == "not comparable"
    assert any("step 4" in p for p in r["problems"])


@pytest.mark.parametrize("key", ["tokens", "padded_tokens"])
def test_either_token_count_differing_is_caught(tmp_path, key):
    root, c1, c2 = _results(tmp_path)
    f = root / "runs" / ONE / "step_tokens.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[0][key] += 5
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _rep(root, c1, c2)["comparable"] is False


def test_a_different_global_batch_or_step_count_is_not_comparable(tmp_path):
    root, c1, c2 = _results(tmp_path)
    bad = copy.deepcopy(c2)
    bad["train"]["grad_accum"] = 2
    assert _rep(root, c1, bad)["comparable"] is False
    root2, c1, c2 = _results(tmp_path / "b")
    h.fake_run(root2, TWO, c2, world=2, s_per_step=2.0, run_id="r2", steps=h.STEPS - 1)
    r = _rep(root2, c1, c2)
    assert r["comparable"] is False and any("steps" in p for p in r["problems"])


def test_a_summary_that_is_not_the_config_s_run_is_not_comparable(tmp_path):
    root, c1, c2 = _results(tmp_path)
    f = root / "runs" / TWO / "train_summary.json"
    s = json.loads(f.read_text())
    s["config_hash"] = "0" * 64
    f.write_text(json.dumps(s))
    assert any("config_hash" in p for p in _rep(root, c1, c2)["problems"])


@pytest.mark.parametrize("label, wrapper, world", [(TWO, "none", 2), (TWO, "ddp", 1), (ONE, "ddp", 1)])
def test_a_run_with_the_wrong_world_size_or_wrapper_is_not_comparable(tmp_path, label, wrapper, world):
    root, c1, c2 = _results(tmp_path)
    f = root / "runs" / label / "train_summary.json"
    s = json.loads(f.read_text())
    s["wrapper"], s["world_size"] = wrapper, world
    s["ranks"] = s["ranks"][:world]
    f.write_text(json.dumps(s))
    assert _rep(root, c1, c2)["comparable"] is False


@pytest.mark.parametrize("label", [ONE, TWO])
def test_a_missing_run_is_refused_not_extrapolated(tmp_path, label):
    root, c1, c2 = _results(tmp_path)
    (root / "runs" / label / "train_summary.json").unlink()
    with pytest.raises(scaling.MissingRun, match=label):
        _rep(root, c1, c2)


def test_the_step_tokens_must_add_up_to_the_summary_s_consumed_tokens(tmp_path):
    root, c1, c2 = _results(tmp_path)
    f = root / "runs" / TWO / "train_summary.json"
    s = json.loads(f.read_text())
    s["consumed_tokens"] += 100
    f.write_text(json.dumps(s))
    r = _rep(root, c1, c2)
    assert r["comparable"] is False and any("step tokens add up" in p for p in r["problems"])


def test_the_ranks_must_add_up_to_the_totals(tmp_path):
    root, c1, c2 = _results(tmp_path)
    f = root / "runs" / TWO / "train_summary.json"
    s = json.loads(f.read_text())
    s["ranks"][1]["consumed_tokens"] -= 7
    f.write_text(json.dumps(s))
    assert any("ranks" in p for p in _rep(root, c1, c2)["problems"])


def test_time_to_target_loss_is_the_first_step_the_trailing_mean_reaches_it():
    metrics = [{"step": s, "loss": 1.0 if s < 60 else 0.1, "wall_s": 2.0 * s} for s in range(1, 101)]
    # trailing 50-step mean <= 0.5 first at step 85 (25 x 1.0 + 25 x 0.1) / 50 = 0.55; at 86: 0.532 ... at 88: 0.478
    hit = scaling.time_to_target(metrics, 0.5, window=50)
    k = next(k for k in range(50, 101) if sum(m["loss"] for m in metrics[k - 50:k]) / 50 <= 0.5)
    assert hit == {"step": k, "wall_s": 2.0 * k}
    assert scaling.time_to_target(metrics, 0.01, window=50) is None
    assert scaling.time_to_target(metrics[:40], 2.0, window=50) is None, "no full window: never reached"


def test_n21_reaches_the_recommended_target_at_step_623_in_both_runs():
    """The spec's OD-9 numbers, reproduced from the committed loss curves (L-14)."""
    for label in ("run-a", "run-b"):
        m = [json.loads(x) for x in (ROOT / "results" / "n21" / "runs" / label / "train_metrics.jsonl").read_text().splitlines()]
        final = sum(x["loss"] for x in m[-50:]) / 50
        assert round(final, 4) in (0.2024, 0.2023)
        assert scaling.time_to_target(m, 0.2125, window=50)["step"] == 623
        assert scaling.time_to_target(m, 0.2024, window=50)["step"] == 646


def test_the_report_carries_the_target_and_the_n21_cross_check(tmp_path):
    root, c1, c2 = _results(tmp_path)
    ref = ROOT / "results" / "n21" / "runs" / "run-a"
    r = _rep(root, c1, c2, target_loss=0.25, reference=ref)
    assert r["target_loss"] == 0.25
    # hand-made losses 1/s + 0.2: the trailing mean falls to 0.25 at the run's end or never; either is recorded
    assert "time_to_target" in r["runs"][ONE] and "time_to_target" in r["runs"][TWO]
    n21 = json.loads((ref / "train_summary.json").read_text())
    assert r["reference"]["steady_tokens_per_s"] == n21["steady_tokens_per_s"]
    assert r["reference"]["ratio"] == pytest.approx(r["runs"][ONE]["steady_tokens_per_s"] / n21["steady_tokens_per_s"])
    assert r["reference"]["counts"] == "N2.1 collator count (one prefetched micro-batch at each end of the window)"


def test_the_dist_check_all_reduce_gives_an_upper_bound(tmp_path):
    root, c1, c2 = _results(tmp_path)
    (root / "dist_check.json").write_text(json.dumps({"ok": True, "allreduce": {"median_s": 0.05, "bytes": 73_859_072}}))
    r = _rep(root, c1, c2)
    s1 = 3.65  # one GPU's step time; 2 GPUs do half the work each, plus the all-reduce if nothing overlaps
    assert r["allreduce_bound"]["efficiency_upper_bound"] == pytest.approx((s1 / 2) / (s1 / 2 + 0.05), rel=1e-6)
    assert r["allreduce_bound"]["label"].startswith("estimate")


def test_threshold_and_target_come_from_the_prereg_text():
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    assert scaling.threshold_from_prereg(prereg) == 0.70
    assert scaling.threshold_from_prereg("nothing here") is None
    assert scaling.target_from_prereg("- **Target loss**: trailing 50-step mean at or below 0.2125\n") == 0.2125
    assert scaling.target_from_prereg("- **Target loss**: none, time to 1,000 steps only\n") is None


def test_check_recomputes_the_committed_report_and_catches_any_edit(tmp_path):
    root, c1, c2 = _results(tmp_path)
    r = _rep(root, c1, c2)
    scaling.write(root / "scaling.json", r)
    assert scaling.check(root, c1, c2, threshold=0.70) == []
    for key, value in [("efficiency", 0.99), ("verdict", "PASS!"), ("comparable", False), ("threshold", 0.5)]:
        bad = {**r, key: value}
        scaling.write(root / "scaling.json", bad)
        assert any(key in p for p in scaling.check(root, c1, c2, threshold=0.70)), key
    scaling.write(root / "scaling.json", r)
    f = root / "runs" / TWO / "train_summary.json"
    s = json.loads(f.read_text())
    s["wall_s"] *= 0.9
    f.write_text(json.dumps(s))
    assert scaling.check(root, c1, c2, threshold=0.70), "a changed wall time changes the recomputed rate"


def test_the_metric_definition_is_published_with_the_numbers(tmp_path):
    root, c1, c2 = _results(tmp_path)
    r = _rep(root, c1, c2)
    assert "steps 26 to 30" in r["metric"] and "2 x R_1" in r["metric"]
    assert r["simulated"] is False and r["runs"][TWO]["run_id"] == "r2"


def _rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def _write_rows(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("key", ["tokens", "padded_tokens"])
def test_tokens_moved_between_steps_keep_the_sums_but_are_not_the_same_work(tmp_path, key):
    """Every total still adds up; only the step-for-step comparison sees it."""
    root, c1, c2 = _results(tmp_path)
    f = root / "runs" / ONE / "step_tokens.jsonl"
    rows = _rows(f)
    rows[0][key] += 5
    rows[1][key] -= 5
    _write_rows(f, rows)
    r = _rep(root, c1, c2)
    assert r["comparable"] is False and any(p.startswith("step 1:") for p in r["problems"]), r["problems"]


def test_padded_step_tokens_must_add_up_even_when_both_runs_agree(tmp_path):
    root, c1, c2 = _results(tmp_path)
    for label in (ONE, TWO):
        f = root / "runs" / label / "step_tokens.jsonl"
        rows = _rows(f)
        rows[0]["padded_tokens"] += 5
        _write_rows(f, rows)
    r = _rep(root, c1, c2)
    assert any("padded step tokens do not add up" in p for p in r["problems"]), r["problems"]


def test_a_summary_s_world_size_or_global_batch_alone_is_checked(tmp_path):
    root, c1, c2 = _results(tmp_path)
    f = root / "runs" / TWO / "train_summary.json"
    s = json.loads(f.read_text())
    s["world_size"] = 1
    f.write_text(json.dumps(s))
    assert any("world_size 1 with 2 ranks" in p for p in _rep(root, c1, c2)["problems"])
    s["world_size"], s["global_batch"] = 2, 32
    f.write_text(json.dumps(s))
    assert any("global batch 32" in p for p in _rep(root, c1, c2)["problems"])


def test_configs_that_differ_outside_the_distribution_keys_are_not_comparable(tmp_path):
    """Each summary is its own config's run, but the two configs are not the same training (another lr)."""
    c1, c2 = train.load_config(h.CFG_1GPU), train.load_config(h.CFG_DDP)
    c2["train"]["lr"] = 1e-4
    h.fake_run(tmp_path, ONE, c1, world=1, s_per_step=3.65, run_id="r1")
    h.fake_run(tmp_path, TWO, c2, world=2, s_per_step=2.0, run_id="r2")
    r = _rep(tmp_path, c1, c2)
    assert r["comparable"] is False and any(p.startswith("configs: train.lr") for p in r["problems"]), r["problems"]


def test_step_token_lists_of_different_lengths_are_not_the_same_training():
    """N4.1 verifier minor M-e: pair_problems compared the per-step tokens with zip(strict=False), so a run whose
    step_tokens.jsonl stopped early (or ran on) matched on the steps both had."""
    steps = [{"step": s, "tokens": 100 + s, "padded_tokens": 200 + s} for s in range(1, 6)]
    summary = {"steps": 5, "probe_steps": 2, "data_hash": "d"}
    one = {"summary": summary, "step_tokens": steps}
    short = {"summary": summary, "step_tokens": steps[:4]}
    problems = scaling.pair_problems(one, short, "on 1 GPU", "on 2")
    assert problems == ["step_tokens: 5 steps on 1 GPU, 4 on 2: not the same micro-batches"], problems
    assert scaling.pair_problems(one, {"summary": summary, "step_tokens": list(steps)}, "a", "b") == []


def test_summaries_that_disagree_on_steps_are_not_the_same_training_even_with_equal_step_lists():
    """The steps check on its own: since M-e, step lists of different lengths are refused first, so this case keeps
    the lists equal and changes only a summary's step count."""
    steps = [{"step": s, "tokens": 100 + s, "padded_tokens": 200 + s} for s in range(1, 6)]
    one = {"summary": {"steps": 5, "probe_steps": 2, "data_hash": "d"}, "step_tokens": steps}
    two = {"summary": {"steps": 6, "probe_steps": 2, "data_hash": "d"}, "step_tokens": list(steps)}
    assert scaling.pair_problems(one, two, "on 1 GPU", "on 2") == ["steps: 5 on 1 GPU, 6 on 2"]
