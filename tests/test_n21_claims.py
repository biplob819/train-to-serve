"""Lessons L-12 and L-15 applied to N2.1 (carried over from gpu-cluster-scheduler L-13 and L-16).

L-12: a spec or decision that says a number or field "is published", "shows" or "is recorded" has a test that finds it
in the outputs. Real-run outputs do not exist before the owner's Kaggle run; for those, `t2s land` checks the claim
on landing (tests/test_n21_land.py), and the cross-checks below keep that check in step with the contract test and the
notebook. L-15: every per-row metric says, in the spec and in a test, what it does for a prediction that times out,
errors, is empty or is cut off, and for a retry."""
import json
import re
from pathlib import Path

import pytest
from n21_helpers import FIXTURE, build_tiny_hf_model, tiny_config

from t2s import data, evaluate, generate, sqlrun, train
from t2s.registry import Registry

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())
SPEC = (ROOT / "specs" / "N2.1-lora-1gpu-baseline" / "spec.md").read_text()
DECISIONS = (ROOT / "docs" / "decisions.md").read_text()


# ---------- L-12: the claims in decisions D-4 and D-8 are the committed manifest ----------


def test_the_held_out_numbers_in_decisions_are_the_committed_manifests():
    d8 = DECISIONS.split("## D-8")[1].split("## D-9")[0]
    c, why = MANIFEST["counts"], MANIFEST["eval_dropped_by_reason"]
    assert f"{c['eval']:,} of {c['eval'] + c['eval_dropped']:,} test rows kept" in d8
    for reason, label in (("context_fails", "whose context fails"), ("gold_fails", "whose gold SQL fails"),
                          ("empty_or_null_result", "with an empty or all-NULL gold result"),
                          ("noop_change", "no-op changes")):
        assert f"{why[reason]:,} {label}" in d8, (reason, d8)
    assert sum(why.values()) == c["eval_dropped"]
    d4 = DECISIONS.split("## D-4")[1].split("## D-5")[0]
    base = MANIFEST["trivial_baselines"]
    assert f"`SELECT 1 WHERE 0` scores {base['SELECT 1 WHERE 0']:.1f}" in d4
    assert f"`SELECT 1` scores {base['SELECT 1']:.2f}" in d4
    assert f"{round(base['SELECT 1'] * c['eval'] / 100)} rows ({base['SELECT 1']:.2f}%)" in d4


def test_the_laptop_gold_timing_quoted_in_the_run_state_and_changelog_is_committed():
    """The spec says gold timing is recorded 'once on the laptop now'; the numbers quoted were only in an ignored tmp
    file. Now the file is committed next to the manifest and the quoted numbers are found in it."""
    t = json.loads((ROOT / "results" / "data" / "gold_timing_laptop.json").read_text())
    assert t["n"] == MANIFEST["counts"]["eval"] and t["n_excluded"] == 0 and t["over_1s"] == 0
    assert t["sqlite_version"] == MANIFEST["sqlite_version"]
    m = t["timing_ms"]
    run_state = (ROOT / "specs" / "N2.1-lora-1gpu-baseline" / "RUN-STATE.md").read_text()
    for key in ("mean", "p50", "p90", "p99"):
        assert f"{key} {m[key]:.2f}" in run_state, key
    assert f"max {round(m['max'])}" in run_state
    changelog = (ROOT / "changelog.md").read_text()
    assert f"p50 {m['p50']:.2f} ms, p99 {m['p99']:.2f} ms, max {round(m['max'])} ms" in changelog


def test_the_gold_timing_the_spec_promises_is_what_gold_report_writes():
    section = SPEC.split("Gold timing distribution")[1].split("\n  - End state")[0]
    for phrase in ("`timing_ms`", "`over_1s`", "`timeout`", "`over_half_limit`", "results/data/gold_timing_laptop.json"):
        assert phrase in section, phrase
    rows = [{"id": 1, "sql_context": "CREATE TABLE t (a INT); INSERT INTO t VALUES (1);", "sql": "SELECT a FROM t"}]
    report = evaluate.gold_report(rows, evaluate.gold_outcomes(rows))
    assert {"timing_ms", "over_1s", "over_half_limit", "excluded"} <= set(report)
    assert {"mean", "p50", "p90", "p99", "max"} <= set(report["timing_ms"])
    assert sqlrun.WALL_SECONDS == 2.0, "over_half_limit equals over_1s only while the limit is 2 s: reword the spec"


def test_the_scorer_version_decisions_quote_is_the_code_constant():
    assert evaluate.EVALKIT_VERSION == "t2s-eval-2"
    assert "`t2s-eval-2`" in DECISIONS.split("## D-9")[1]


# ---------- L-12: the per-run outputs the spec lists are written ----------

SPEC_RUN_FIELDS = ("wall_s", "tokens_per_s", "label_tokens_per_s", "samples_per_s", "steady_tokens_per_s",
                   "peak_mem_alloc_mb", "peak_mem_reserved_mb", "gpu_name", "versions", "adapter_sha256",
                   "adapter_size_mb")


def test_the_train_summary_has_every_field_the_spec_says_it_publishes(tmp_path):
    section = SPEC.split("- Per run:")[1].split("- Checkpoints")[0]
    for phrase in ("wall time", "tokens/s", "label tokens/s", "samples/s", "peak allocated and reserved GPU memory",
                   "GPU name and library versions"):
        assert phrase in section, phrase
    model_dir = build_tiny_hf_model(tmp_path / "model")
    cfg = train.load_config(tiny_config(tmp_path, model_dir))
    prepared = data.prepare(data.load_local(FIXTURE), seed=0, val_size=3)
    with Registry(tmp_path / "r.sqlite") as reg:
        res = train.train(cfg, prepared, tmp_path / "run", reg, checkpoints=tmp_path / "ck")
    assert set(SPEC_RUN_FIELDS) <= set(res.summary), set(SPEC_RUN_FIELDS) - set(res.summary)


# ---------- L-12: the landing check stays in step with the contract test and the notebook ----------


def test_every_field_the_contract_test_reads_is_checked_when_the_results_land():
    contract = (ROOT / "tests" / "test_n21_baseline_run.py").read_text()
    keys = set(re.findall(r'\b(?:ts|s|session)\["(\w+)"\]', contract)) | set(re.findall(r'\.get\("(\w+)"', contract))
    assert {"gpu_name", "fp16", "attn_implementation", "steps", "peak_mem_alloc_mb", "gpu_samples", "simulated",
            "model", "model_revision", "data_hash", "n_eval", "n_excluded", "scores", "runs", "tag", "provider",
            "failed_step"} <= keys, keys
    land_src = (ROOT / "src" / "t2s" / "land.py").read_text()
    missing = sorted(k for k in keys if f'"{k}"' not in land_src and f"{k}=" not in land_src)
    assert not missing, f"the contract test reads {missing} but `t2s land` does not check them"


def test_every_session_field_the_landing_check_reads_is_written_by_the_notebook():
    nb = json.loads((ROOT / "notebooks" / "kaggle" / "n21_lora_1gpu.ipynb").read_text())
    cell = next("".join(c["source"]) for c in nb["cells"] if "session = {" in "".join(c["source"]))
    written = set(re.findall(r'"(\w+)":', cell.split("session = {")[1].split("os.makedirs")[0]))
    read = {"provider", "tag", "commit", "engine", "failed_step", "error", "error_tail", "gpus", "driver_cuda",
            "session_hours", "finished_at", "vllm", "sqlite", "kernel_packages", "steps_min"}
    assert read <= written, sorted(read - written)
    land_src = (ROOT / "src" / "t2s" / "land.py").read_text()
    assert all(f'"{k}"' in land_src for k in read - {"error_tail"}), "the check reads each of these fields"


# ---------- L-15: per-row metrics for a prediction that times out, errors, is empty or is cut off ----------

CTX = ("CREATE TABLE plots (plot_id INT PRIMARY KEY, crop TEXT); INSERT INTO plots VALUES (1, 'kale'), (2, 'leek');")
SLOW = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 100000000) SELECT COUNT(*) FROM c"
ROWS = [{"id": i, "sql_context": CTX, "sql": "SELECT crop FROM plots", "sql_task_type": "read"} for i in range(1, 7)]
PREDICTIONS = {
    1: ("SELECT crop FROM plots", 1, 1),                  # right
    2: (SLOW, 0, 1),                                      # times out in the sandbox: wrong, compiles, NOT excluded
    3: ("SELECT nope FROM plots", 0, 0),                  # errors: wrong and invalid, NOT excluded
    4: ("", 0, 0),                                        # empty output: wrong and invalid, NOT excluded
    5: ("SELECT crop FROM plo", 0, 0),                    # cut off at max_new_tokens: scored as written
    6: ("SELECT crop FROM plots WHERE crop = 'kale'", 0, 1),  # runs, wrong rows
}


def test_a_prediction_that_times_out_errors_is_empty_or_is_cut_off_is_scored_wrong_never_excluded(monkeypatch):
    monkeypatch.setattr(sqlrun, "MAX_VM_STEPS", 20_000)  # the step budget ends the slow prediction at once
    gold = evaluate.gold_outcomes(ROWS)
    assert all(g.reason is None for g in gold)
    s = evaluate.score(ROWS, [PREDICTIONS[r["id"]][0] for r in ROWS], gold=gold)
    assert s.excluded == {} and s.n == 6 == s.n_total, "only a gold failure excludes a row"
    assert s.correct == [PREDICTIONS[i][1] for i in range(1, 7)]
    assert s.valid == [PREDICTIONS[i][2] for i in range(1, 7)]
    assert s.exec_acc == pytest.approx(100 / 6) and s.valid_sql_rate == pytest.approx(100 * 3 / 6)


def test_a_truncated_generation_is_extracted_and_scored_like_any_other():
    """A completion that ran into max_new_tokens has finish_reason 'length' in generations.jsonl. Its text goes through
    the same extraction and scoring; there is no retry and no exclusion."""
    assert generate.extract_sql("SELECT crop FROM plo") == "SELECT crop FROM plo"
    assert generate.extract_sql("```sql\nSELECT crop FROM plots WHERE") == "SELECT crop FROM plots WHERE"
    s = evaluate.score(ROWS[:1], [generate.extract_sql("SELECT crop FROM plo")])
    assert (s.correct, s.valid, s.excluded) == ([0], [0], {})


def test_the_spec_says_what_each_per_row_metric_does_on_timeout_error_and_retry():
    section = SPEC.split("## Per-row metrics")[1].split("\n## ")[0]
    for phrase in ("correct", "valid", "gold", "excluded", "prediction", "times out", "errors", "empty", "cut off",
                   "finish_reason", "Retries", "run-b", "loss", "GPU samples"):
        assert phrase in section, phrase
