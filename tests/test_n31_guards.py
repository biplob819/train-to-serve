"""N3.1 safety: no measured N3.1 run (train, dist-check, scaling report) while the prereg amendment is missing, has
an unfilled slot (`OWNER TO SET` included) or disagrees with the config. Every slot is refused on its own (L-13).
The CLI refusals stub out model and config loading, so a broken guard fails in seconds with no network (L-11)."""
from __future__ import annotations

import re
import types
from pathlib import Path

import n31_helpers
import pytest

from t2s import cli, guards, train

ROOT = Path(__file__).resolve().parents[1]
CFG_1GPU = ROOT / "configs" / "train" / "lora_1gpu.yaml"
CFG_DDP = ROOT / "configs" / "train" / "lora_2gpu_ddp.yaml"
CFG_FSDP = ROOT / "configs" / "train" / "lora_2gpu_fsdp.yaml"
PREREG = ROOT / "docs" / "prereg.md"
FILLED = {"Strategy": "DDP (PyTorch DistributedDataParallel), 2 processes", "Model": "Qwen/Qwen2.5-1.5B-Instruct",
          "Global batch": "16 (8 x 1 x 2 GPUs; 8 x 2 x 1 on one GPU)", "Steps": "1,000",
          "Baseline": "re-measured in the same session; N2.1 run-a is a cross-session check",
          "Repeats": "one run each", "Threshold applies to": "steady-state efficiency of the DDP run",
          "Quality check": "none in N3.1", "Target loss": "trailing 50-step mean at or below 0.2125",
          "Kaggle hours": "one session, before 2026-12-12"}


def _amendment(slots: dict[str, str]) -> str:
    return "## Amendment 1: N3.1 2-GPU scaling\n\n" + "".join(f"- **{k}**: {v}\n" for k, v in slots.items())


UNFILLED = _amendment(dict.fromkeys(guards.N31_SLOTS, "OWNER TO SET"))


def _base_prereg() -> str:
    """The committed prereg without its N3.1 amendment (the amendment is its last section)."""
    text = PREREG.read_text()
    base = re.split(r"^## Amendment 1: N3\.1 2-GPU scaling[ \t]*$", text, flags=re.MULTILINE)
    assert len(base) == 2, "the committed prereg has exactly one N3.1 amendment"
    return base[0].rstrip() + "\n"


def _root(tmp: Path, amendment: str | None) -> Path:
    (tmp / "docs").mkdir(parents=True, exist_ok=True)
    (tmp / "results" / "data").mkdir(parents=True, exist_ok=True)
    (tmp / "docs" / "prereg.md").write_text(_base_prereg() + ("\n" + amendment if amendment is not None else ""))
    (tmp / "results" / "data" / "gretel_manifest.json").write_text(
        (ROOT / "results" / "data" / "gretel_manifest.json").read_text())
    return tmp


def _cfgs():
    return [train.load_config(CFG_DDP), train.load_config(CFG_1GPU)]


def test_the_committed_prereg_holds_the_owner_s_n31_amendment_and_the_draft_is_gone():
    slots = guards.amendment_slots(PREREG.read_text())
    assert slots is not None and list(slots) == list(guards.N31_SLOTS)
    assert list(FILLED) == list(guards.N31_SLOTS)
    assert guards.n31_prereg_problems(_cfgs()) == []
    assert re.search(r"\bDDP only\b", slots["Strategy"])
    assert not re.search(r"fsdp|zero", slots["Strategy"], re.IGNORECASE)
    assert "Qwen/Qwen2.5-1.5B-Instruct" in slots["Model"]
    assert guards._first_int(slots["Global batch"]) == 16 and guards._first_int(slots["Steps"]) == 1000
    assert "0.2125" in slots["Target loss"] and "not judged" in slots["Target loss"]
    assert "steps 26 to 1,000" in slots["Threshold applies to"]
    assert not (ROOT / "docs" / "prereg-n31-draft.md").exists()


def test_the_committed_amendment_refuses_the_fsdp_config_the_owner_did_not_pick():
    problems = guards.n31_prereg_problems([train.load_config(CFG_FSDP)])
    assert problems and "strategy fsdp" in problems[0]


def test_a_prereg_without_the_amendment_refuses_every_n31_run(tmp_path):
    problems = guards.n31_prereg_problems(_cfgs(), _root(tmp_path, None))
    assert problems and "Amendment 1: N3.1 2-GPU scaling" in problems[0]


def test_an_unfilled_amendment_is_refused_by_the_slot_pattern(tmp_path):
    root = _root(tmp_path, UNFILLED)
    problems = guards.n31_prereg_problems(_cfgs(), root)
    assert any("OWNER TO SET" in p for p in problems)
    assert guards.PLACEHOLDER.search("- **Model**: OWNER TO SET")


def test_a_filled_amendment_that_agrees_with_the_configs_passes(tmp_path):
    root = _root(tmp_path, _amendment(FILLED))
    assert guards.n31_prereg_problems(_cfgs(), root) == []


@pytest.mark.parametrize("label", list(guards.N31_SLOTS))
def test_each_slot_missing_is_refused(tmp_path, label):
    root = _root(tmp_path, _amendment({k: v for k, v in FILLED.items() if k != label}))
    assert any(f"'{label}'" in p and "no" in p for p in guards.n31_prereg_problems(_cfgs(), root)), label


@pytest.mark.parametrize("label", list(guards.N31_SLOTS))
def test_each_slot_empty_is_refused(tmp_path, label):
    root = _root(tmp_path, _amendment({**FILLED, label: ""}))
    assert any(f"'{label}'" in p and "empty" in p for p in guards.n31_prereg_problems(_cfgs(), root)), label


@pytest.mark.parametrize("label", list(guards.N31_SLOTS))
def test_each_slot_left_owner_to_set_is_refused(tmp_path, label):
    root = _root(tmp_path, _amendment({**FILLED, label: "OWNER TO SET"}))
    problems = guards.n31_prereg_problems(_cfgs(), root)
    assert any(f"'{label}'" in p and "OWNER TO SET" in p for p in problems), (label, problems)  # names the slot


@pytest.mark.parametrize("label, value, cfg", [
    ("Strategy", "FSDP2 full shard", CFG_DDP), ("Strategy", "DDP", CFG_FSDP),
    ("Model", "Qwen/Qwen2.5-0.5B-Instruct", CFG_DDP), ("Global batch", "32", CFG_DDP),
    ("Global batch", "32", CFG_1GPU), ("Steps", "300", CFG_DDP), ("Steps", "300", CFG_1GPU),
    ("Global batch", "no number", CFG_DDP), ("Steps", "all of them", CFG_1GPU),
])
def test_a_slot_that_disagrees_with_a_config_is_refused(tmp_path, label, value, cfg):
    root = _root(tmp_path, _amendment({**FILLED, label: value}))
    problems = guards.n31_prereg_problems([train.load_config(cfg)], root)
    assert any(f"'{label}'" in p for p in problems), (label, value, cfg.name)


def test_both_strategies_pass_a_slot_that_names_both(tmp_path):
    root = _root(tmp_path, _amendment({**FILLED, "Strategy": "DDP and FSDP, two 2-GPU runs"}))
    cfgs = [train.load_config(CFG_DDP), train.load_config(CFG_FSDP), train.load_config(CFG_1GPU)]
    assert guards.n31_prereg_problems(cfgs, root) == []


def test_the_amendment_ends_at_the_next_section(tmp_path):
    later = "\n## Amendment 2: something else\n\n- **Strategy**: later text\n"
    root = _root(tmp_path, _amendment({k: v for k, v in FILLED.items() if k != "Strategy"}) + later)
    assert any("no slot 'Strategy'" in p for p in guards.n31_prereg_problems(_cfgs(), root)), \
        "Amendment 2's Strategy line is not the N3.1 slot"


def test_a_base_prereg_slot_is_refused_first(tmp_path):
    root = _root(tmp_path, _amendment(FILLED))
    p = root / "docs" / "prereg.md"
    p.write_text(p.read_text() + "\n- extra within [X]%\n")
    assert any("unfilled slot" in x for x in guards.n31_prereg_problems(_cfgs(), root))


def test_check_measured_run_applies_the_amendment_to_n31_configs_and_to_the_flag(tmp_path):
    good = types.SimpleNamespace(data_hash=__import__("json").loads(
        (ROOT / "results" / "data" / "gretel_manifest.json").read_text())["data_hash"],
        splits={"eval": [None] * 3579})
    root = _root(tmp_path, None)
    one, ddp = train.load_config(CFG_1GPU), train.load_config(CFG_DDP)
    guards.check_measured_run(one, good, root)  # N2.1's run is not affected
    with pytest.raises(guards.RefusedRun, match="Amendment 1"):
        guards.check_measured_run(ddp, good, root)
    with pytest.raises(guards.RefusedRun, match="Amendment 1"):
        guards.check_measured_run(one, good, root, amendment="n31")
    with pytest.raises(guards.RefusedRun, match="unknown prereg amendment"):
        guards.check_measured_run(one, good, root, amendment="n99")
    root2 = _root(tmp_path / "filled", _amendment(FILLED))
    guards.check_measured_run(ddp, good, root2)
    guards.check_measured_run(one, good, root2, amendment="n31")
    simulated = {**ddp, "simulated": True}
    guards.check_measured_run(simulated, good, root)  # a simulated run is never refused for the prereg
    with pytest.raises(guards.RefusedRun, match="unknown prereg amendment"):
        guards.check_measured_run(simulated, good, root, amendment="n99")  # a typo is refused even when simulated


def _no_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a model or its config was loaded before the guard")

    monkeypatch.setattr(train, "build_base", boom)
    import transformers

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", boom)


def test_t2s_train_refuses_an_n31_config_and_the_prereg_flag_without_loading_anything(monkeypatch, tmp_path):
    _no_model(monkeypatch)
    # The committed prereg holds the amendment; the CLI must still refuse a prereg without it.
    monkeypatch.setattr(guards, "ROOT", _root(tmp_path / "prereg", None))
    data = n31_helpers.prepared(tmp_path)
    for argv in (["train", "--config", str(CFG_DDP), "--data", str(data), "--out", str(tmp_path / "o")],
                 ["train", "--config", str(CFG_1GPU), "--prereg", "n31", "--data", str(data), "--out",
                  str(tmp_path / "o")]):
        with pytest.raises(guards.RefusedRun):
            cli.main(argv)
    # With the committed held-out data, the amendment alone is what refuses: the flag must reach the guard.
    manifest = __import__("json").loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())
    good = types.SimpleNamespace(data_hash=manifest["data_hash"], splits={"eval": [None] * manifest["counts"]["eval"]})
    monkeypatch.setattr(cli.data, "read_prepared", lambda path: good)
    for argv in (["train", "--config", str(CFG_DDP), "--data", "d", "--out", str(tmp_path / "o")],
                 ["train", "--config", str(CFG_1GPU), "--prereg", "n31", "--data", "d", "--out", str(tmp_path / "o")]):
        with pytest.raises(guards.RefusedRun, match="Amendment 1"):
            cli.main(argv)


def test_t2s_dist_check_and_scaling_report_refuse_without_loading_anything(monkeypatch, tmp_path):
    _no_model(monkeypatch)
    # The committed prereg holds the amendment; the CLI must still refuse a prereg without it.
    monkeypatch.setattr(guards, "ROOT", _root(tmp_path / "prereg", None))
    with pytest.raises(guards.RefusedRun, match="Amendment 1"):
        cli.main(["dist-check", "--config", str(CFG_DDP), "--out", str(tmp_path / "d.json")])
    assert not (tmp_path / "d.json").exists()
    with pytest.raises(guards.RefusedRun, match="Amendment 1"):
        cli.main(["scaling-report", "--results", str(tmp_path), "--config-one", str(CFG_1GPU),
                  "--config-two", str(CFG_DDP)])
    assert not (tmp_path / "scaling.json").exists()


def test_owner_to_set_is_an_unfilled_slot_in_the_w01_check_too():
    import test_w01_scaffold as w01

    assert w01.PLACEHOLDER.pattern == guards.PLACEHOLDER.pattern, "one unfilled-slot pattern for prereg everywhere"
    assert re.search(guards.PLACEHOLDER, "x OWNER TO SET y")


def test_measured_n31_runs_refuse_without_the_amendment_or_on_the_wrong_world_or_wrapper(tmp_path):
    """TS-03's safety proof: no measured N3.1 step runs on a missing, unfilled or disagreeing amendment, on a launch
    that is not the config's world, with two GPUs visible to a 1-GPU run, or under another wrapper than the config's
    strategy."""
    from t2s import dist

    ddp, one = train.load_config(CFG_DDP), train.load_config(CFG_1GPU)
    for i, amendment in enumerate((None, UNFILLED,
                                   _amendment({**FILLED, "Steps": "300"}))):
        root = _root(tmp_path / f"case{i}", amendment)
        with pytest.raises(guards.RefusedRun):
            guards.check_n31_configs([ddp, one], root)
    guards.check_n31_configs([ddp, one], _root(tmp_path / "ok", _amendment(FILLED)))
    with pytest.raises(dist.WorldMismatch, match="world size 1"):
        dist.check_world(ddp, 1, 2)
    with pytest.raises(dist.WorldMismatch, match="DataParallel"):
        dist.check_world(one, 1, 2)
    dist.check_world(one, 1, 1)
    dist.check_world(ddp, 2, 2)

    class FullyShardedDataParallel:  # a stand-in: the class name is what the check reads
        pass

    assert dist.wrapper_problem("ddp", FullyShardedDataParallel()) is not None
    assert dist.wrapper_problem("ddp", object()) is not None and dist.wrapper_problem("none", object()) is None
