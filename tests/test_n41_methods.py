"""N4.1's method report on hand-made results (no training): every figure follows from the run and eval files, the
comparison is refused (no verdict) when the runs or the eval passes are not the same work, a missing run raises, each
criterion the owner may set gives its verdict, and `check` catches a tampered methods.json (L-18: each tamper case
asserts the message of the check it targets)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import n41_helpers as h
import pytest

from t2s import baseline, promote, scaling, train
from t2s import methods as m

NO = {"memory": None, "speed": None, "quality": None}


@pytest.fixture(scope="module")
def cfgs():
    return train.load_config(h.CFG_LORA), train.load_config(h.CFG_QLORA)


@pytest.fixture(scope="module")
def template(tmp_path_factory, cfgs):
    res = tmp_path_factory.mktemp("n41") / "n41"
    summaries = h.fake_runs(res, *cfgs)
    h.fake_eval(res, summaries)
    return res


@pytest.fixture()
def res(tmp_path, template):
    copy = tmp_path / "n41"
    shutil.copytree(template, copy)
    return copy


def _report(res, cfgs, criteria=NO, **kw):
    return m.report(res, *cfgs, criteria=criteria, **kw)


def _edit(path: Path, fn) -> None:
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d, indent=2))


def test_the_labels_and_method_keys():
    assert (m.LORA, m.QLORA, m.BASE) == ("run-lora", "run-qlora", "base")
    assert m.RUN_LABELS == ("run-lora", "run-qlora") and m.EVAL_LABELS == ("base", "run-lora", "run-qlora")
    assert m.METHOD_KEYS == ("method", "quant", "prereg_amendment", "train.time_budget_s")
    assert m.FINAL_WINDOW == 50, "N2.1's final-loss window"


def test_the_figures_follow_from_the_run_files(res, cfgs):
    rep = _report(res, cfgs)
    assert rep["comparable"] is True, rep["problems"]
    for label in m.RUN_LABELS:
        run = scaling._load(res, label)
        want = scaling._figures(run, None)
        got = rep["runs"][label]
        for k, v in want.items():
            assert got[k] == v, (label, k)
        s = run["summary"]
        assert got["method"] == s["method"] and got["quantized"] == s["quantized"]
        assert got["memory_probe_peak_mb"] == s["ranks"][0]["memory_probe_peak_mb"]
        assert got["trainable_params"] == s["trainable_params"] and got["adapter_size_mb"] == s["adapter_size_mb"]
        tail = [x["loss"] for x in run["train_metrics"][-m.FINAL_WINDOW:]]
        assert got["final_loss"] == pytest.approx(sum(tail) / len(tail))
    lo, qo = rep["runs"]["run-lora"], rep["runs"]["run-qlora"]
    v = rep["qlora_vs_lora"]
    assert v["memory_ratio"] == pytest.approx(9300.0 / lo["peak_mem_alloc_mb_per_gpu"][0])
    assert v["memory_saving_mb"] == pytest.approx(lo["peak_mem_alloc_mb_per_gpu"][0] - 9300.0)
    assert v["reserved_ratio"] == pytest.approx(12100.0 / 13946.0)
    assert v["probe_ratio"] == pytest.approx(9100.0 / 10507.0)
    assert v["speed_ratio"] == pytest.approx(qo["steady_tokens_per_s"] / lo["steady_tokens_per_s"])
    assert v["whole_run_speed_ratio"] == pytest.approx(qo["tokens_per_s"] / lo["tokens_per_s"])
    assert v["wall_ratio"] == pytest.approx(qo["wall_s"] / lo["wall_s"])
    assert v["speed_ratio"] < 1, "the fixture's QLoRA is slower (4.4 s a step against 3.65)"


def test_the_speed_ratio_is_the_steady_rate_s_not_the_whole_run_s(res, cfgs):
    _edit(res / "runs" / "run-qlora" / "train_summary.json", lambda s: s.__setitem__("t_probe_s", s["t_probe_s"] * 1.1))
    rep = _report(res, cfgs)
    lo, qo, v = rep["runs"]["run-lora"], rep["runs"]["run-qlora"], rep["qlora_vs_lora"]
    assert v["speed_ratio"] == pytest.approx(qo["steady_tokens_per_s"] / lo["steady_tokens_per_s"])
    assert v["speed_ratio"] != pytest.approx(v["whole_run_speed_ratio"], rel=1e-3)


def test_the_quality_figures_follow_from_the_predictions(res, cfgs):
    rep = _report(res, cfgs)
    preds = {lab: h.rows(res / "eval" / lab / "predictions.jsonl") for lab in m.EVAL_LABELS}
    for lab in m.EVAL_LABELS:
        s = baseline.scores_from_predictions(preds[lab], 0)
        assert rep["quality"][lab]["exec_acc"] == s["exec_acc"] and rep["quality"][lab]["n"] == s["n"]
        assert rep["quality"][lab]["exec_acc_ci"] == s["exec_acc_ci"]
    lc = [p["correct"] for p in preds["run-lora"]]
    qc = [p["correct"] for p in preds["run-qlora"]]
    v = rep["qlora_vs_lora"]
    assert v["exec_acc_diff"] == pytest.approx(100.0 * (sum(qc) - sum(lc)) / len(lc))
    assert v["exec_acc_diff_ci"] == list(promote.paired_bootstrap_ci(lc, qc, seed=0))
    assert v["n_paired"] == h.N_ROWS
    for lab in ("run-lora", "run-qlora"):
        b = preds["base"]
        d = promote.evaluate_promotion([x["correct"] for x in b], [x["correct"] for x in preds[lab]],
                                       [x["valid"] for x in b], [x["valid"] for x in preds[lab]], seed=0)
        got = rep["vs_base"][lab]
        assert (got["promote"], got["failed"], got["gain"], got["ci_low"], got["ci_high"], got["valid_drop"]) == \
            (d.promote, d.failed, d.gain, d.ci_low, d.ci_high, d.valid_drop)


def test_no_criteria_and_reported_criteria_give_no_pass_or_fail(res, cfgs):
    assert _report(res, cfgs, criteria=None)["verdict"] == "no criteria"
    rep = _report(res, cfgs)
    assert rep["verdict"] == "reported, not judged"
    assert all(v["judged"] is False and v["pass"] is None for v in rep["verdicts"].values())


@pytest.mark.parametrize("criteria, verdict, which", [
    ({**NO, "memory": {"max_ratio": 0.9}}, "PASS", "memory"),
    ({**NO, "memory": {"max_ratio": 0.8}}, "FAIL", "memory"),
    ({**NO, "speed": {"min_ratio": 0.5}}, "PASS", "speed"),
    ({**NO, "speed": {"min_ratio": 0.95}}, "FAIL", "speed"),
    ({**NO, "quality": {"point_margin": 50.0, "ci_margin": None, "promotion": False}}, "PASS", "quality"),
    ({**NO, "quality": {"point_margin": None, "ci_margin": 50.0, "promotion": False}}, "PASS", "quality"),
    ({**NO, "quality": {"point_margin": None, "ci_margin": 0.0, "promotion": False}}, "FAIL", "quality"),
    ({**NO, "quality": {"point_margin": None, "ci_margin": None, "promotion": True}}, None, "quality"),
])
def test_each_criterion_gives_its_own_verdict(res, cfgs, criteria, verdict, which):
    rep = _report(res, cfgs, criteria=criteria)
    v = rep["verdicts"][which]
    assert v["judged"] is True
    if which == "quality" and criteria["quality"]["promotion"]:
        verdict = "PASS" if rep["vs_base"]["run-qlora"]["promote"] else "FAIL"
    assert rep["verdict"] == verdict and v["pass"] is (verdict == "PASS")
    assert [k for k, x in rep["verdicts"].items() if x["judged"]] == [which]


def test_the_ci_margin_reads_the_lower_bound_and_the_point_margin_the_estimate(res, cfgs):
    rep = _report(res, cfgs)
    d, (lo, _hi) = rep["qlora_vs_lora"]["exec_acc_diff"], rep["qlora_vs_lora"]["exec_acc_diff_ci"]
    assert lo < d
    between = -(lo + d) / 2  # a margin the estimate meets and the lower bound does not
    ci = _report(res, cfgs, criteria={**NO, "quality": {"point_margin": None, "ci_margin": between, "promotion": False}})
    pt = _report(res, cfgs, criteria={**NO, "quality": {"point_margin": between, "ci_margin": None, "promotion": False}})
    assert ci["verdict"] == "FAIL" and pt["verdict"] == "PASS"


def test_a_missing_run_raises_nothing_is_extrapolated(res, cfgs):
    shutil.rmtree(res / "runs" / "run-qlora")
    with pytest.raises(scaling.MissingRun):
        _report(res, cfgs)


def _problems(res, cfgs):
    rep = _report(res, cfgs)
    assert rep["comparable"] is False and rep["verdict"] == "not comparable"
    assert rep["qlora_vs_lora"] is None and all(v["pass"] is None for v in rep["verdicts"].values())
    return rep["problems"]


def test_configs_that_differ_outside_the_method_keys_are_not_comparable(res, cfgs):
    lora, qlora = cfgs
    other = {**qlora, "train": {**qlora["train"], "lr": 0.0001}}
    rep = _report(res, (lora, other))
    assert rep["comparable"] is False and rep["verdict"] == "not comparable"
    assert any(p.startswith("configs: train.lr") for p in rep["problems"])


def test_the_wrong_methods_are_not_comparable(res, cfgs):
    lora, qlora = cfgs
    rep = _report(res, (qlora, lora))
    assert any(p.startswith("configs: the LoRA side is method") for p in rep["problems"])


def test_step_tokens_that_differ_are_not_the_same_work(res, cfgs):
    """Tokens moved between two steps keep every sum: only the step-for-step check sees it (L-18)."""
    f = res / "runs" / "run-qlora" / "step_tokens.jsonl"
    rows = h.rows(f)
    rows[3]["tokens"] += 5
    rows[4]["tokens"] -= 5
    h.write_rows(f, rows)
    assert any(p.startswith("step 4:") and "not the same micro-batches" in p for p in _problems(res, cfgs))


@pytest.mark.parametrize("key, value, needle", [
    ("data_hash", "e" * 64, "data_hash differs"),
    ("steps", 29, "steps:"),
    ("probe_steps", 24, "probe_steps differ"),
    ("config_hash", "0" * 64, "run-qlora: config_hash"),
    ("world_size", 2, "run-qlora: world_size"),
    ("method", "lora", "run-qlora: the summary's method"),
    ("quant", None, "run-qlora: the summary's quant"),
])
def test_a_summary_that_is_not_its_config_s_run_is_refused(res, cfgs, key, value, needle):
    _edit(res / "runs" / "run-qlora" / "train_summary.json", lambda s: s.__setitem__(key, value))
    assert any(needle in p for p in _problems(res, cfgs)), needle


def test_a_measured_qlora_run_on_an_unquantized_base_is_refused(res, cfgs):
    _edit(res / "runs" / "run-qlora" / "train_summary.json", lambda s: s.update(quantized=False, linear4bit_modules=0))
    assert any(p.startswith("run-qlora: ") and "4-bit" in p for p in _problems(res, cfgs))


@pytest.mark.parametrize("key", ["peak_mem_alloc_mb", "peak_mem_reserved_mb", "memory_probe_peak_mb"])
def test_a_measured_run_without_its_memory_figures_is_refused(res, cfgs, key):
    _edit(res / "runs" / "run-lora" / "train_summary.json", lambda s: s["ranks"][0].__setitem__(key, None))
    assert any(p.startswith(f"run-lora: {key} is None") for p in _problems(res, cfgs))


def test_a_measured_lora_run_on_a_quantized_base_is_refused(res, cfgs):
    _edit(res / "runs" / "run-lora" / "train_summary.json", lambda s: s.update(quantized=True, linear4bit_modules=9))
    assert any(p.startswith("run-lora: ") and "4-bit" in p for p in _problems(res, cfgs))


@pytest.mark.parametrize("label, key, value, needle", [
    ("run-qlora", "adapter_sha256", "c3" * 32, "run-qlora: meta adapter_sha256"),
    ("base", "adapter_sha256", "c3" * 32, "base: meta adapter_sha256"),
    ("run-qlora", "engine_version", "0.33.0", "run-qlora: eval engine"),
    ("run-lora", "engine_args", {"dtype": "float32"}, "run-lora: eval engine"),
    ("run-qlora", "sampling", {"temperature": 0.7}, "run-qlora: eval engine"),
    ("run-qlora", "model_revision", "main", "run-qlora: meta model_revision"),
    ("run-lora", "style", "chat", "run-lora: meta style"),
])
def test_eval_passes_that_are_not_one_engine_and_their_adapters_are_refused(res, cfgs, label, key, value, needle):
    _edit(res / "eval" / label / "meta.json", lambda d: d.__setitem__(key, value))
    assert any(p.startswith(needle) for p in _problems(res, cfgs)), needle


def test_eval_rows_and_exclusions_must_match_across_passes(res, cfgs):
    f = res / "eval" / "run-qlora" / "predictions.jsonl"
    rows = h.rows(f)
    rows[0]["id"] = 99
    h.write_rows(f, rows)
    assert any(p.startswith("run-qlora: prediction rows differ") for p in _problems(res, cfgs))


def test_exclusions_must_match_base_s(res, cfgs):
    f = res / "eval" / "run-qlora" / "predictions.jsonl"
    rows = h.rows(f)
    rows[0].update(excluded="gold_error", correct=None, valid=None, pred_error=None)
    h.write_rows(f, rows)
    assert any(p.startswith("run-qlora: exclusions differ from base's") for p in _problems(res, cfgs))


def test_a_scored_row_without_its_pred_error_is_refused(res, cfgs):
    f = res / "eval" / "run-lora" / "predictions.jsonl"
    rows = h.rows(f)
    rows[1]["pred_error"] = None
    h.write_rows(f, rows)
    assert any(p.startswith("run-lora: row 1001 pred_error") for p in _problems(res, cfgs))


@pytest.mark.parametrize("promote_q", [True, False])
def test_the_promotion_criterion_reads_the_qlora_adapter_s_decision(promote_q):
    vs = {"memory_ratio": 0.9, "speed_ratio": 0.8, "exec_acc_diff": 0.0, "exec_acc_diff_ci": [-1.0, 1.0]}
    vs_base = {"run-lora": {"promote": not promote_q}, "run-qlora": {"promote": promote_q}}
    crit = {**NO, "quality": {"point_margin": None, "ci_margin": None, "promotion": True}}
    v = m._verdicts(crit, True, vs, vs_base)["quality"]
    assert v["pass"] is promote_q and v["checks"] == {"promotion_vs_base": promote_q}


def test_scores_that_do_not_follow_from_the_predictions_are_refused(res, cfgs):
    _edit(res / "eval" / "run-qlora" / "scores.json", lambda d: d.__setitem__("exec_acc", 99.0))
    assert any(p.startswith("run-qlora: scores.json does not follow") for p in _problems(res, cfgs))


def test_predictions_that_are_not_the_extracted_generations_are_refused(res, cfgs):
    f = res / "eval" / "run-lora" / "generations.jsonl"
    rows = h.rows(f)
    rows[2]["text"] = "SELECT 'something else'"
    h.write_rows(f, rows)
    assert any(p.startswith("run-lora: predictions are not the extracted generations") for p in _problems(res, cfgs))


def test_check_recomputes_methods_json_and_catches_a_tampered_number(res, cfgs):
    crit = {**NO, "memory": {"max_ratio": 0.9}}
    m.write(res / "methods.json", _report(res, cfgs, criteria=crit, target_loss=0.5))
    assert m.check(res, *cfgs, criteria=crit, target_loss=0.5) == []
    _edit(res / "methods.json", lambda d: d["qlora_vs_lora"].__setitem__("memory_ratio", 0.5))
    assert any(p.startswith("methods.json qlora_vs_lora.memory_ratio") for p in
               m.check(res, *cfgs, criteria=crit, target_loss=0.5))
    m.write(res / "methods.json", _report(res, cfgs, criteria=crit, target_loss=0.5))
    _edit(res / "runs" / "run-qlora" / "train_summary.json", lambda s: s["ranks"][0].__setitem__(
        "peak_mem_alloc_mb", 9999.0))
    assert m.check(res, *cfgs, criteria=crit, target_loss=0.5), "a run file edited after the report"
    assert m.check(res, *cfgs, criteria=NO, target_loss=0.5), "other criteria than the report's"


def test_check_without_methods_json(res, cfgs):
    assert m.check(res, *cfgs, criteria=NO) == ["no methods.json"]


def test_the_target_loss_comes_from_amendment_2_not_amendment_1():
    text = "## Amendment 1: N3.1 2-GPU scaling\n\n- **Target loss**: at or below 0.2125\n\n" + \
        h.amendment({**h.FILLED, "Target loss": "at or below 0.3"})
    assert m.target_from_prereg(text) == 0.3
    assert m.target_from_prereg(h.amendment({**h.FILLED, "Target loss": "none"})) is None
    assert m.target_from_prereg("## Amendment 1: N3.1 2-GPU scaling\n\n- **Target loss**: 0.2125\n") is None
    assert m.criteria_from_prereg("no amendment here") is None
    assert m.criteria_from_prereg(h.amendment(h.FILLED)) == m.parse_criteria(h.FILLED)
