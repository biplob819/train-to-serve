"""N5.1 safety: no measured N5.1 step while the prereg's Amendment 3 is missing, has an unfilled slot (`OWNER TO SET`
included), disagrees with configs/serve/multilora.yaml, or has a threshold the report cannot apply; and the gate never
promotes, or names as default, an adapter whose evaluated sha256 is not the expected one, nor the bad adapter. Every
slot is refused on its own (L-13). The CLI refusals happen before any data, model or engine is touched (L-11)."""
from __future__ import annotations

import json
import shutil
import types
from pathlib import Path

import n51_helpers as h
import pytest

from t2s import cli, gate, guards, serve, train

ROOT = h.ROOT
SLOTS = ["Candidates", "Bad adapter", "Bad adapter kept", "Promotion rule", "Default rule", "Adapters on Kaggle",
         "Setups", "Served adapters", "Workload", "Concurrency levels", "Requests and repeats", "Latency metric",
         "Overhead threshold", "Threshold applies to", "Failed requests", "Kaggle hours"]
MANIFEST = json.loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())
GOOD = types.SimpleNamespace(data_hash=MANIFEST["data_hash"], splits={"eval": [None] * MANIFEST["counts"]["eval"]})


def _cfg(root: Path | None = None) -> dict:
    return serve.load_config((root or ROOT) / "configs" / "serve" / "multilora.yaml")


def test_the_slot_list_is_exactly_these_sixteen_and_the_draft_has_each_unfilled():
    assert list(guards.N51_SLOTS) == SLOTS and list(h.recommended_slots()) == SLOTS
    assert guards.N51_AMENDMENT == "Amendment 3: N5.1 promotion gate and multi-LoRA serving"
    assert guards.AMENDMENTS["n51"] == (guards.N51_AMENDMENT, guards.N51_SLOTS)
    draft = guards.amendment_slots(h.DRAFT.read_text(), guards.N51_AMENDMENT)
    assert list(draft) == SLOTS and all(v.startswith("OWNER TO SET") for v in draft.values())


def test_the_committed_prereg_has_no_amendment_3_and_stays_filled_for_every_other_node():
    text = (ROOT / "docs" / "prereg.md").read_text()
    assert guards.amendment_slots(text, guards.N51_AMENDMENT) is None
    assert guards.prereg_problems(text) == []


def test_measured_n51_steps_refuse_without_the_amendment_and_the_gate_never_promotes_an_unverified_adapter(tmp_path):
    """TS-05 safety proof."""
    cfg = _cfg()
    # 1. The committed prereg (no Amendment 3): every measured N5.1 step refuses.
    problems = guards.n51_prereg_problems(cfg)
    assert any("Amendment 3" in p for p in problems)
    with pytest.raises(guards.RefusedRun, match="Amendment 3"):
        guards.check_n51(cfg)
    with pytest.raises(guards.RefusedRun, match="Amendment 3"):
        guards.check_measured_run(train.load_config(ROOT / "configs" / "train" / "lora_1gpu.yaml"), GOOD,
                                  amendment="n51")
    for argv in (["gate", "--data", str(tmp_path / "none"), "--results", str(tmp_path / "r")],
                 ["serve-bench", "--setup", "base", "--data", str(tmp_path / "none"), "--results", str(tmp_path / "r"),
                  "--adapters", str(tmp_path / "a")],
                 ["serve-report", "--results", str(tmp_path / "r")],
                 ["adapters-fetch", "--search", str(tmp_path), "--out", str(tmp_path / "a"),
                  "--report", str(tmp_path / "a.json")],
                 ["corrupt-adapter", "--adapters", str(tmp_path / "a"), "--report", str(tmp_path / "b.json")]):
        with pytest.raises(guards.RefusedRun, match="Amendment 3"):
            cli.main(argv)
    assert not (tmp_path / "r").exists() and not (tmp_path / "a").exists(), "nothing written before the guard"
    # 2. One unfilled slot is enough.
    root = h.make_root(tmp_path, h.prereg_with_n51({"Overhead threshold": "OWNER TO SET"}))
    assert any("Overhead threshold" in p for p in guards.n51_prereg_problems(_cfg(root), root))
    # 3. The gate refuses an adapter whose evaluated sha256 is not the expected one: no decision, no default.
    n41 = ROOT / "results" / "n41" / "eval"
    rep = gate.decide(n41, base="base", candidates=["run-lora", "run-qlora"],
                      expected={"run-lora": "0" * 64, "run-qlora": "0" * 64}, seed=0, rule="highest_exec_acc",
                      model="Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    assert rep["refused"] is True and rep["decisions"] == {} and rep["default"] is None
    # 4. The bad adapter is never the default, even when the rule promotes it.
    d = tmp_path / "eval"
    for lab in ("base", "run-lora"):
        h.copy_pass(n41 / lab, d / lab)
    h.copy_pass(n41 / "run-lora", d / "bad")
    h.set_meta(d / "bad", adapter_sha256="f" * 64)
    rep = gate.decide(d, base="base", candidates=["run-lora"], expected={"run-lora": json.loads(
        (ROOT / "results/n41/runs/run-lora/train_summary.json").read_text())["adapter_sha256"], "bad": "f" * 64},
        bad="bad", seed=0, rule="highest_exec_acc", model="Qwen/Qwen2.5-1.5B-Instruct",
        revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    assert rep["default"] == "run-lora" and rep["blocked_bad"] is False and rep["verdict"] == "FAIL"


def test_a_filled_amendment_that_agrees_with_the_config_allows_every_step(tmp_path):
    root = h.make_root(tmp_path)
    assert guards.n51_prereg_problems(_cfg(root), root) == []
    guards.check_n51(_cfg(root), root)
    guards.check_measured_run(train.load_config(root / "configs" / "train" / "lora_1gpu.yaml"), GOOD, root,
                              amendment="n51")


@pytest.mark.parametrize("label", SLOTS)
def test_each_unfilled_slot_is_refused_on_its_own(tmp_path, label):
    root = h.make_root(tmp_path, h.prereg_with_n51({label: "OWNER TO SET"}))
    problems = guards.n51_prereg_problems(_cfg(root), root)
    assert any(f"'{label}'" in p and "unfilled" in p for p in problems), problems


@pytest.mark.parametrize("label", SLOTS)
def test_each_missing_slot_is_refused_on_its_own(tmp_path, label):
    root = h.make_root(tmp_path, h.prereg_with_n51({label: None}))
    problems = guards.n51_prereg_problems(_cfg(root), root)
    assert any(f"'{label}'" in p for p in problems), problems


@pytest.mark.parametrize("label", SLOTS)
def test_each_empty_slot_is_refused_on_its_own(tmp_path, label):
    root = h.make_root(tmp_path, h.prereg_with_n51({label: ""}))
    problems = guards.n51_prereg_problems(_cfg(root), root)
    assert any(f"'{label}'" in p for p in problems), problems


@pytest.mark.parametrize(("label", "value"), [
    ("Candidates", "run-a (N2.1 run-a)"), ("Bad adapter", "negated from run-a"), ("Setups", "base, multi"),
    ("Served adapters", "single: run-qlora; multi: run-a, run-2gpu, run-qlora"),
    ("Workload", "held-out prompts, 32 output tokens"), ("Concurrency levels", "1, 2, 4"),
    ("Requests and repeats", "64 measured requests and 8 warm-up per level, 5 repeats"),
    ("Threshold applies to", "levels 2"), ("Default rule", "named: run-lora"),
])
def test_a_slot_that_disagrees_with_the_serving_config_is_refused(tmp_path, label, value):
    root = h.make_root(tmp_path, h.prereg_with_n51({label: value}))
    problems = guards.n51_prereg_problems(_cfg(root), root)
    assert any(label in p for p in problems), problems


@pytest.mark.parametrize(("label", "value"), [("Latency metric", "p99 of everything"),
                                              ("Overhead threshold", "small"), ("Failed requests", "who knows")])
def test_a_threshold_the_report_cannot_apply_is_refused(tmp_path, label, value):
    root = h.make_root(tmp_path, h.prereg_with_n51({label: value}))
    assert any(label in p for p in guards.n51_prereg_problems(_cfg(root), root))


def test_a_simulated_config_is_not_checked(tmp_path):
    cfg = _cfg()
    cfg["simulated"] = True
    guards.check_n51(cfg)  # the CPU pipeline runs with the committed prereg


def test_the_generate_guard_reads_the_committed_serving_config(tmp_path):
    root = h.make_root(tmp_path)
    p = root / "configs" / "serve" / "multilora.yaml"
    p.write_text(p.read_text().replace("repeats: 3", "repeats: 5"))
    with pytest.raises(guards.RefusedRun, match="Requests and repeats"):
        guards.check_measured_run(train.load_config(root / "configs" / "train" / "lora_1gpu.yaml"), GOOD, root,
                                  amendment="n51")


def test_the_generate_guard_still_needs_the_committed_held_out_set(tmp_path):
    root = h.make_root(tmp_path)
    bad = types.SimpleNamespace(data_hash="0" * 64, splits={"eval": [None] * 3})
    with pytest.raises(guards.RefusedRun, match="data hash"):
        guards.check_measured_run(train.load_config(root / "configs" / "train" / "lora_1gpu.yaml"), bad, root,
                                  amendment="n51")


def test_the_cli_reads_the_committed_serving_config_by_default():
    assert cli.build_parser().parse_args(["serve-report"]).serve_config == "configs/serve/multilora.yaml"


def test_an_unknown_amendment_name_is_refused():
    with pytest.raises(guards.RefusedRun, match="unknown"):
        guards.check_measured_run({"simulated": False}, GOOD, amendment="n52")


def test_amendment_3_must_not_be_cut_short_by_a_later_section(tmp_path):
    text = h.prereg_with_n51().replace("- **Kaggle hours**", "## Notes\n\n- **Kaggle hours**")
    root = h.make_root(tmp_path, text)
    assert any("'Kaggle hours'" in p for p in guards.n51_prereg_problems(_cfg(root), root))
    shutil.rmtree(root)
