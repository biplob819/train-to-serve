"""N4.1 safety: no measured N4.1 step (train, quant-check, method report) while the prereg's Amendment 2 is missing,
has an unfilled slot (`OWNER TO SET` included), disagrees with a config, or has a criterion the report could not
apply. Every slot is refused on its own (L-13). The committed prereg holds the owner's Amendment 2 (D-18); each case
here cuts it off and adds its own. CLI refusals stub out model loading, so a broken guard fails in seconds with no network (L-11)."""
from __future__ import annotations

import json
import re
import types
from pathlib import Path

import n31_helpers as h31
import n41_helpers as h
import pytest

from t2s import cli, guards, methods, train

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs" / "prereg.md"
SLOTS = ["Methods", "Model", "QLoRA recipe", "Global batch", "Steps", "LoRA baseline", "Repeats", "Eval",
         "Memory criterion", "Speed criterion", "Quality criterion", "Target loss", "Kaggle hours"]
UNFILLED = h.amendment(dict.fromkeys(SLOTS, "OWNER TO SET"))
MANIFEST = json.loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())
GOOD = types.SimpleNamespace(data_hash=MANIFEST["data_hash"], splits={"eval": [None] * MANIFEST["counts"]["eval"]})


def _root(tmp: Path, amendment: str | None) -> Path:
    """The committed prereg (Amendment 1 included) plus this case's Amendment 2, and the committed manifest."""
    (tmp / "docs").mkdir(parents=True, exist_ok=True)
    (tmp / "results" / "data").mkdir(parents=True, exist_ok=True)
    (tmp / "docs" / "prereg.md").write_text(h.prereg_without_n41() +
                                            ("\n" + amendment if amendment is not None else ""))
    (tmp / "results" / "data" / "gretel_manifest.json").write_text(json.dumps(MANIFEST))
    return tmp


def _cfgs():
    return [train.load_config(h.CFG_QLORA), train.load_config(h.CFG_LORA)]


def test_the_slot_list_is_exactly_these_thirteen():
    assert list(guards.N41_SLOTS) == SLOTS and list(h.FILLED) == SLOTS
    assert guards.N41_AMENDMENT == "Amendment 2: N4.1 LoRA vs QLoRA"
    assert guards.AMENDMENTS["n41"] == (guards.N41_AMENDMENT, guards.N41_SLOTS)


def test_the_committed_amendment_2_is_the_owner_s_answers_and_allows_the_n41_configs():
    """D-18, word for word in the slots the guard reads; the literal values are kept here (L-18)."""
    text = PREREG.read_text()
    slots = guards.amendment_slots(text, guards.N41_AMENDMENT)
    assert [s for s in slots if s != "Full fine-tune"] == SLOTS, "the probe's slot is read by t2s full-fit (D-19)"
    assert guards.slot_problems(slots, guards.N41_SLOTS, "N4.1") == []
    assert guards.n41_prereg_problems(_cfgs()) == []
    assert methods.parse_criteria(slots) == {"memory": None, "speed": None,
                                             "quality": {"point_margin": None, "ci_margin": 2.0, "promotion": True}}
    assert methods.parse_target(slots["Target loss"]) == 0.2125
    assert "Qwen/Qwen2.5-1.5B-Instruct at 989aa7980e4cf806f80c7fef2b1adb7bc71aa306" in slots["Model"]
    assert not (ROOT / "docs" / "prereg-n41-draft.md").exists(), "the draft is removed once the amendment is in"


def test_a_prereg_without_amendment_2_refuses_every_n41_run(tmp_path):
    problems = guards.n41_prereg_problems(_cfgs(), _root(tmp_path, None))
    assert problems and "Amendment 2: N4.1 LoRA vs QLoRA" in problems[0]


def test_an_amendment_pasted_unfilled_is_refused(tmp_path):
    problems = guards.n41_prereg_problems(_cfgs(), _root(tmp_path, UNFILLED))
    assert len([p for p in problems if "N4.1 amendment slot" in p and "OWNER TO SET" in p]) == len(SLOTS)


def test_a_filled_amendment_that_agrees_with_the_configs_passes(tmp_path):
    assert guards.n41_prereg_problems(_cfgs(), _root(tmp_path, h.amendment(h.FILLED))) == []


@pytest.mark.parametrize("label", SLOTS)
def test_each_slot_missing_is_refused(tmp_path, label):
    root = _root(tmp_path, h.amendment({k: v for k, v in h.FILLED.items() if k != label}))
    assert any(f"N4.1 amendment has no slot '{label}'" in p for p in guards.n41_prereg_problems(_cfgs(), root))


@pytest.mark.parametrize("label", SLOTS)
def test_each_slot_empty_is_refused(tmp_path, label):
    root = _root(tmp_path, h.amendment({**h.FILLED, label: ""}))
    assert any(f"N4.1 amendment slot '{label}' is empty" in p for p in guards.n41_prereg_problems(_cfgs(), root))


@pytest.mark.parametrize("label", SLOTS)
def test_each_slot_left_owner_to_set_is_refused(tmp_path, label):
    root = _root(tmp_path, h.amendment({**h.FILLED, label: "OWNER TO SET"}))
    problems = guards.n41_prereg_problems(_cfgs(), root)
    assert any(f"N4.1 amendment slot '{label}' is unfilled" in p and "OWNER TO SET" in p for p in problems), problems


@pytest.mark.parametrize("label, value, cfg, needle", [
    ("Model", "Qwen/Qwen2.5-0.5B-Instruct", h.CFG_QLORA, "slot 'Model'"),
    ("Model", "Qwen/Qwen2.5-0.5B-Instruct", h.CFG_LORA, "slot 'Model'"),
    ("Global batch", "32", h.CFG_QLORA, "slot 'Global batch'"),
    ("Global batch", "no number", h.CFG_LORA, "slot 'Global batch'"),
    ("Steps", "300", h.CFG_QLORA, "slot 'Steps'"),
    ("Steps", "300", h.CFG_LORA, "slot 'Steps'"),
    ("Methods", "LoRA only", h.CFG_QLORA, "slot 'Methods'"),
    ("Methods", "QLoRA only", h.CFG_LORA, "slot 'Methods'"),
    ("QLoRA recipe", "FP4, double quantization, fp16 compute", h.CFG_QLORA, "quant type nf4"),
    ("QLoRA recipe", "NF4, double quantization, fp32 compute", h.CFG_QLORA, "compute dtype float16"),
    ("QLoRA recipe", "NF4, fp16 compute", h.CFG_QLORA, "does not say 'double quantization'"),
    ("QLoRA recipe", "NF4, no double quantization, fp16 compute", h.CFG_QLORA, "does not say 'double quantization'"),
    ("QLoRA recipe", "NF4, double quantization, fp16 compute, no prepare_model_for_kbit_training", h.CFG_QLORA,
     "does not say 'prepare_model_for_kbit_training'"),
])
def test_a_slot_that_disagrees_with_a_config_is_refused(tmp_path, label, value, cfg, needle):
    root = _root(tmp_path, h.amendment({**h.FILLED, label: value}))
    problems = guards.n41_prereg_problems([train.load_config(cfg)], root)
    assert any(needle in p for p in problems), (label, value, problems)


def test_the_recipe_slot_is_not_checked_against_the_lora_config(tmp_path):
    root = _root(tmp_path, h.amendment({**h.FILLED, "QLoRA recipe": "FP4, fp32 compute"}))
    assert guards.n41_prereg_problems([train.load_config(h.CFG_LORA)], root) == []


@pytest.mark.parametrize("label, value", [
    ("Memory criterion", "small"), ("Memory criterion", "QLoRA peak allocated memory at most lots of LoRA's"),
    ("Speed criterion", "fast enough"), ("Quality criterion", "about the same"),
    ("Quality criterion", "QLoRA passes the promotion rule against base; also nice"),
    ("Quality criterion", "QLoRA passes the promotion rule against base; QLoRA passes the promotion rule against base"),
    ("Quality criterion", "QLoRA minus LoRA execution accuracy: point estimate at least 1 points"),
    ("Target loss", "low"),
])
def test_a_criterion_the_report_cannot_apply_is_refused(tmp_path, label, value):
    root = _root(tmp_path, h.amendment({**h.FILLED, label: value}))
    assert any(f"slot '{label}'" in p for p in guards.n41_prereg_problems(_cfgs(), root)), value


def test_the_amendment_ends_at_the_next_section(tmp_path):
    later = "\n## Amendment 3: something else\n\n- **Methods**: LoRA and QLoRA\n"
    root = _root(tmp_path, h.amendment({k: v for k, v in h.FILLED.items() if k != "Methods"}) + later)
    assert any("no slot 'Methods'" in p for p in guards.n41_prereg_problems(_cfgs(), root))


def test_amendment_1_slots_never_stand_in_for_amendment_2(tmp_path):
    """Amendment 1 has Model, Global batch, Steps and Target loss slots too: they are not N4.1's."""
    root = _root(tmp_path, h.amendment({k: v for k, v in h.FILLED.items() if k not in ("Model", "Target loss")}))
    problems = guards.n41_prereg_problems(_cfgs(), root)
    assert any("no slot 'Model'" in p for p in problems) and any("no slot 'Target loss'" in p for p in problems)


def test_a_base_prereg_slot_is_refused_first(tmp_path):
    root = _root(tmp_path, h.amendment(h.FILLED))
    p = root / "docs" / "prereg.md"
    p.write_text(p.read_text() + "\n- extra within [X]%\n")
    assert any("unfilled slot" in x for x in guards.n41_prereg_problems(_cfgs(), root))


def test_check_measured_run_applies_amendment_2_to_the_qlora_config_and_to_the_flag(tmp_path):
    root = _root(tmp_path, None)
    lora, qlora = train.load_config(h.CFG_LORA), train.load_config(h.CFG_QLORA)
    guards.check_measured_run(lora, GOOD, root)  # N2.1's run is not affected
    guards.check_measured_run(lora, GOOD, root, amendment="n31")  # nor N3.1's baseline
    with pytest.raises(guards.RefusedRun, match="Amendment 2"):
        guards.check_measured_run(qlora, GOOD, root)
    with pytest.raises(guards.RefusedRun, match="Amendment 2"):
        guards.check_measured_run(lora, GOOD, root, amendment="n41")
    root2 = _root(tmp_path / "filled", h.amendment(h.FILLED))
    guards.check_measured_run(qlora, GOOD, root2)
    guards.check_measured_run(lora, GOOD, root2, amendment="n41")
    guards.check_measured_run({**qlora, "simulated": True}, GOOD, root)  # simulated runs are never refused


def test_check_amendment_refuses_measured_configs_only(tmp_path):
    with pytest.raises(guards.RefusedRun, match="measured N4.1 step refused"):
        guards.check_amendment("n41", _cfgs(), _root(tmp_path, None))
    guards.check_amendment("n41", [{**c, "simulated": True} for c in _cfgs()], _root(tmp_path, None))
    guards.check_amendment("n41", _cfgs(), _root(tmp_path / "ok", h.amendment(h.FILLED)))
    with pytest.raises(guards.RefusedRun, match="unknown prereg amendment"):
        guards.check_amendment("n99", _cfgs(), _root(tmp_path, None))


def test_the_criteria_parse_into_what_the_report_applies():
    c = methods.parse_criteria(h.FILLED)
    assert c == {"memory": None, "speed": None,
                 "quality": {"point_margin": None, "ci_margin": 3.0, "promotion": True}}
    c = methods.parse_criteria({**h.FILLED, "Memory criterion": "QLoRA peak allocated memory at most 90% of LoRA's",
                                "Speed criterion": "QLoRA steady tokens/s at least 60.5% of LoRA's",
                                "Quality criterion": "QLoRA minus LoRA execution accuracy: point estimate at least -1 "
                                                     "points"})
    assert c == {"memory": {"max_ratio": 0.9}, "speed": {"min_ratio": 0.605},
                 "quality": {"point_margin": 1.0, "ci_margin": None, "promotion": False}}
    c = methods.parse_criteria({**h.FILLED, "Quality criterion": "reported, not judged."})
    assert c["quality"] is None


def _no_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a model or its config was loaded before the guard")

    monkeypatch.setattr(train, "build_base", boom)
    import transformers

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", boom)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", boom)


def test_t2s_train_generate_quant_check_and_method_report_refuse_without_loading_anything(monkeypatch, tmp_path):
    _no_model(monkeypatch)
    monkeypatch.setattr(guards, "ROOT", _root(tmp_path / "prereg", None))
    monkeypatch.setattr(cli.data, "read_prepared", lambda path: GOOD)
    out = tmp_path / "o"
    for argv in (["train", "--config", str(h.CFG_QLORA), "--data", "d", "--out", str(out)],
                 ["train", "--config", str(h.CFG_LORA), "--prereg", "n41", "--data", "d", "--out", str(out)],
                 ["quant-check", "--config", str(h.CFG_QLORA), "--out", str(tmp_path / "q.json")],
                 ["generate", "--config", str(h.CFG_LORA), "--prereg", "n41", "--data", "d", "--results",
                  str(tmp_path / "r"), "--engine", "vllm", "--pass", "base"],
                 ["method-report", "--results", str(tmp_path / "r"), "--config-lora", str(h.CFG_LORA),
                  "--config-qlora", str(h.CFG_QLORA), "--data", "d", "--registry", str(tmp_path / "reg.sqlite")]):
        with pytest.raises(guards.RefusedRun, match="Amendment 2"):
            cli.main(argv)
    assert not (tmp_path / "q.json").exists() and not (tmp_path / "r").exists()


def test_the_tiny_cpu_configs_are_simulated_and_never_refused(tmp_path):
    q = train.load_config(h31.tiny_config(tmp_path, h.CFG_QLORA, "q.yaml"))
    assert q["simulated"] is True and q["method"] == "qlora" and "prereg_amendment" not in q
    guards.check_measured_run(q, GOOD, _root(tmp_path, None))


def test_measured_n41_runs_refuse_without_the_amendment_or_on_an_unquantized_base(tmp_path):
    """TS-04's safety proof: no measured N4.1 step runs on a missing, unfilled, disagreeing or unparseable
    amendment, and a QLoRA run whose base is not 4-bit (or a LoRA run whose base is) refuses before training."""
    cfgs = _cfgs()
    for i, amendment in enumerate((None, UNFILLED, h.amendment({**h.FILLED, "Steps": "300"}),
                                   h.amendment({**h.FILLED, "Quality criterion": "about the same"}))):
        root = _root(tmp_path / f"case{i}", amendment)
        with pytest.raises(guards.RefusedRun):
            guards.check_amendment("n41", cfgs, root)
        with pytest.raises(guards.RefusedRun):
            guards.check_measured_run(cfgs[0], GOOD, root)
        with pytest.raises(guards.RefusedRun):
            guards.check_measured_run(cfgs[1], GOOD, root, amendment="n41")
    guards.check_amendment("n41", cfgs, _root(tmp_path / "ok", h.amendment(h.FILLED)))
    qlora, lora = cfgs
    assert train.quant_problem(qlora, {"quantized": False, "linear4bit_modules": 0})
    assert train.quant_problem(qlora, {"quantized": True, "linear4bit_modules": 196}) is None
    assert train.quant_problem(lora, {"quantized": True, "linear4bit_modules": 196})
    assert re.search(r"\bOWNER TO SET\b", UNFILLED)
