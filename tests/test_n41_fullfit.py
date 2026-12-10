"""N4.1 full fine-tune memory-fit probe (the owner's OD-1 b, D-18; its design D-19): Qwen2.5-0.5B-Instruct loaded for
full training, one forward and backward pass on the longest training micro-batch and one AdamW step, reported as
fits or does not fit with its peak memory, not judged, nothing saved. A CUDA out-of-memory error at any stage is a
result; any other error is a failure. The probe's own loader keeps `method: full` out of `t2s train`, and its guard
refuses a measured probe unless Amendment 2's Full fine-tune slot names it.

On the CPU the tiny model stands in (simulated); out-of-memory errors are injected at each stage. No download, no GPU
(L-11)."""
from __future__ import annotations

import json
import types
from pathlib import Path

import n31_helpers as h31
import n41_helpers as h
import pytest
import torch
import yaml

from t2s import cli, data, fullfit, guards, train

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs" / "prereg.md"
MANIFEST = json.loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())
GOOD = types.SimpleNamespace(data_hash=MANIFEST["data_hash"], splits={"eval": [None] * MANIFEST["counts"]["eval"]})
# Its own lists (L-18): the tool's cannot shrink with its tests.
STAGES = ["load", "forward", "backward", "optimizer step"]
REPORT_KEYS = ["ok", "problems", "fits", "fwd_bwd_fits", "step_fits", "oom_stage", "error", "simulated", "cuda", "gpu_name", "device_total_mb",
               "model", "model_revision", "dtype", "params", "trainable_params", "trainable_tensors", "batch",
               "seq_len_max", "batch_tokens", "peak_mem_alloc_mb_fwd_bwd", "peak_mem_alloc_mb_step",
               "peak_mem_alloc_mb_at_oom", "peak_mem_reserved_mb", "optimizer", "fused", "lr", "optimizer_states",
               "gradient_checkpointing", "fp16", "loss", "judged", "wall_s", "versions"]
OOM = "CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 14.74 GiB"


def _write(tmp: Path, over: dict, name: str = "c.yaml") -> Path:
    """The real probe config as `base:`, with `over` on top."""
    p = tmp / name
    p.write_text(yaml.safe_dump({"base": str(h.CFG_FULLFIT), **over}))
    return p


# ---------- the config ----------

def test_the_probe_config_is_n2_1_s_training_settings_on_the_0_5b_model_in_fp32():
    cfg = fullfit.load_config(h.CFG_FULLFIT)
    lora = train.load_config(h31.CFG_1GPU)
    assert cfg["method"] == "full" and cfg["lora"] is None and "quant" not in cfg
    assert cfg["simulated"] is False and cfg["prereg_amendment"] == "n41"
    assert cfg["gpus"] == 1 and cfg["dist_backend"] == "none"
    assert cfg["model"]["name"] == h.FULLFIT_MODEL and cfg["model"]["revision"] == h.FULLFIT_REVISION
    assert cfg["model"]["dtype"] == "float32" and cfg["model"]["attn_implementation"] == "sdpa"
    assert cfg["full"] == {"optimizer": "adamw", "fused": True}
    assert cfg["train"] == lora["train"], "micro-batch, sequence length, fp16, checkpointing and lr are N2.1's"
    assert cfg["train"]["micro_batch"] == 8 and cfg["train"]["seq_len"] == 512 and cfg["train"]["fp16"] is True
    assert cfg["train"]["gradient_checkpointing"] is True
    assert cfg["prompt_template"] == lora["prompt_template"] and cfg["data"] == lora["data"]


def test_t2s_train_still_refuses_a_full_fine_tune():
    with pytest.raises(ValueError, match="a full fine-tune is not built"):
        train.load_config(h.CFG_FULLFIT)


@pytest.mark.parametrize("over, exc, needle", [
    ({"method": "lora"}, ValueError, "method full"),
    ({"lora": {"r": 16}}, ValueError, "no `lora` block"),
    ({"quant": {"load_in_4bit": True}}, ValueError, "no `quant` block"),
    ({"gpus": 2, "dist_backend": "ddp"}, ValueError, "1 GPU"),
    ({"dist_backend": "ddp"}, ValueError, "dist_backend"),
    ({"model": {"dtype": "float16"}}, ValueError, "float32"),
    ({"full": None}, TypeError, "`full` block"),
    ({"full": {"fused": True, "optimizer": "adamw", "betas": [0.9, 0.99]}}, ValueError, "unknown `full` keys"),
    ({"full": {"optimizer": "sgd"}}, ValueError, "full.optimizer"),
    ({"full": {"fused": "yes"}}, TypeError, "full.fused"),
    ({"simulated": None}, TypeError, "simulated"),
])
def test_each_probe_config_key_is_checked_on_its_own(tmp_path, over, exc, needle):
    with pytest.raises(exc, match=needle):
        fullfit.load_config(_write(tmp_path, over))


def test_a_probe_config_missing_a_full_key_is_refused(tmp_path):
    p = tmp_path / "c.yaml"
    cfg = yaml.safe_load(h.CFG_FULLFIT.read_text())
    cfg["base"] = str(h.CFG_FULLFIT.parent / cfg["base"])
    cfg["full"] = {"optimizer": "adamw"}
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=r"must set \['fused'\]"):
        fullfit.load_config(p)


def test_the_optimizer_is_the_config_s_adamw():
    cfg = fullfit.load_config(h.CFG_FULLFIT)
    w = torch.nn.Parameter(torch.zeros(3))
    opt = fullfit._optimizer([w], cfg)
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.defaults["lr"] == 0.0002 and opt.defaults["fused"] is True


# ---------- the probe on the CPU ----------

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fullfit")
    prepared = data.read_prepared(h31.prepared(tmp))
    return fullfit.load_config(h.tiny_fullfit_config(tmp)), prepared, tmp


def test_the_report_keys_are_these():
    assert sorted(fullfit.REPORT_KEYS) == sorted(REPORT_KEYS)
    assert list(fullfit.STAGES) == STAGES


def test_the_probe_runs_forward_backward_and_one_adamw_step_on_the_longest_micro_batch(tiny):
    cfg, prepared, _ = tiny
    rep = fullfit.probe(cfg, prepared)
    assert sorted(rep) == sorted(REPORT_KEYS)
    assert rep["ok"] is True and rep["problems"] == [] and rep["fits"] is True and rep["oom_stage"] is None
    assert rep["fwd_bwd_fits"] is True and rep["step_fits"] is True, "D-20: two answers"
    assert rep["simulated"] is True and rep["judged"] is False and rep["cuda"] is False
    assert rep["trainable_params"] == rep["params"] > 0, "every weight is trainable"
    assert rep["optimizer_states"] == rep["trainable_tensors"] > 0, "AdamW's state is allocated for every weight"
    assert rep["optimizer"] == "adamw" and rep["lr"] == cfg["train"]["lr"] and rep["dtype"] == "float32"
    assert rep["batch"] == cfg["train"]["micro_batch"]
    tok = train.ByteTokenizer()
    examples = train.build_examples(prepared.splits["train"], tok, cfg["prompt_template"], int(cfg["train"]["seq_len"]))
    assert rep["seq_len_max"] == max(len(e["input_ids"]) for e in examples), "the longest micro-batch"
    assert rep["batch_tokens"] == rep["batch"] * rep["seq_len_max"]
    assert rep["peak_mem_alloc_mb_step"] is None and rep["peak_mem_alloc_mb_fwd_bwd"] is None, "no CUDA, no number"
    assert isinstance(rep["loss"], float) and rep["gradient_checkpointing"] is True


def test_the_longest_micro_batch_is_the_memory_probe_s_choice():
    ex = [{"input_ids": [1] * n, "labels": [1] * n} for n in (5, 9, 2, 7, 9, 3)]
    assert [len(e["input_ids"]) for e in train.longest_micro_batch(ex, 3)] == [7, 9, 9]


@pytest.mark.parametrize("stage", STAGES)
def test_an_out_of_memory_error_at_any_stage_is_a_result_not_a_failure(tiny, monkeypatch, stage):
    cfg, prepared, _ = tiny

    def boom(*a, **k):
        raise torch.cuda.OutOfMemoryError(OOM)

    target = {"load": (train, "build_base"), "forward": (fullfit, "_forward"), "backward": (fullfit, "_backward"),
              "optimizer step": (fullfit, "_step")}[stage]
    monkeypatch.setattr(*target, boom)
    rep = fullfit.probe(cfg, prepared)
    assert rep["fits"] is False and rep["oom_stage"] == stage and OOM in rep["error"]
    assert rep["fwd_bwd_fits"] is (stage == "optimizer step"), "forward+backward fits only if the step ran out"
    assert rep["step_fits"] is False, "the first optimizer step does not fit (or is not reached)"
    assert rep["ok"] is True and rep["problems"] == [], "a measured no is a result"
    assert sorted(rep) == sorted(REPORT_KEYS)


def test_any_other_error_fails_the_probe(tiny, monkeypatch):
    cfg, prepared, _ = tiny

    def boom(*a, **k):
        raise RuntimeError("cuDNN error: CUDNN_STATUS_INTERNAL_ERROR")

    monkeypatch.setattr(fullfit, "_backward", boom)
    with pytest.raises(RuntimeError, match="CUDNN"):
        fullfit.probe(cfg, prepared)


def test_an_optimizer_step_that_allocates_no_state_is_a_problem(tiny, monkeypatch):
    cfg, prepared, _ = tiny
    monkeypatch.setattr(fullfit, "_optimizer", lambda params, cfg: types.SimpleNamespace(state={}, step=lambda: None))
    rep = fullfit.probe(cfg, prepared)
    assert rep["ok"] is False and any("optimizer state" in p for p in rep["problems"])
    assert rep["fits"] is None, "no answer when the step did not do what a real first step does"


def test_a_non_finite_loss_is_a_problem(tiny, monkeypatch):
    cfg, prepared, _ = tiny
    real = fullfit._forward
    monkeypatch.setattr(fullfit, "_forward", lambda *a, **k: real(*a, **k) * float("nan"))
    rep = fullfit.probe(cfg, prepared)
    assert rep["ok"] is False and any("not finite" in p for p in rep["problems"])


def test_a_measured_probe_without_cuda_loads_nothing(tiny, monkeypatch):
    cfg, prepared, _ = tiny

    def no(*a, **k):
        raise AssertionError("nothing is loaded without CUDA")

    monkeypatch.setattr(train, "build_base", no)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rep = fullfit.probe({**cfg, "simulated": False}, prepared)
    assert rep["ok"] is False and rep["fits"] is None and any("CUDA" in p for p in rep["problems"])


# ---------- the guard ----------

def _root(tmp: Path, slots: dict | None) -> Path:
    (tmp / "docs").mkdir(parents=True, exist_ok=True)
    (tmp / "results" / "data").mkdir(parents=True, exist_ok=True)
    (tmp / "docs" / "prereg.md").write_text(h.prereg_without_n41() + ("" if slots is None else
                                                                      "\n" + h.amendment(slots)))
    (tmp / "results" / "data" / "gretel_manifest.json").write_text(json.dumps(MANIFEST))
    return tmp


def test_the_committed_amendment_allows_the_probe_config():
    cfg = fullfit.load_config(h.CFG_FULLFIT)
    assert guards.fullfit_problems(cfg, GOOD) == []
    slot = guards.amendment_slots(PREREG.read_text(), guards.N41_AMENDMENT)["Full fine-tune"]
    assert slot.startswith("memory-fit probe only") and h.FULLFIT_MODEL in slot and h.FULLFIT_REVISION in slot


@pytest.mark.parametrize("slots, needle", [
    (None, "no '## Amendment 2: N4.1 LoRA vs QLoRA' section"),
    ({**h.FILLED, "Full fine-tune": "OWNER TO SET"}, "slot 'Full fine-tune' is unfilled"),
    ({k: v for k, v in h.FILLED.items() if k != "Full fine-tune"}, "has no slot 'Full fine-tune'"),
    ({**h.FILLED, "Full fine-tune": f"none: no memory-fit probe of {h.FULLFIT_MODEL} at {h.FULLFIT_REVISION}"},
     "does not say 'memory-fit probe'"),
    ({**h.FILLED, "Full fine-tune": f"a full fine-tune of {h.FULLFIT_MODEL} at {h.FULLFIT_REVISION}"},
     "does not say 'memory-fit probe'"),
    ({**h.FILLED, "Full fine-tune": f"memory-fit probe only: Qwen/Qwen2.5-1.5B-Instruct at {h.FULLFIT_REVISION}"},
     "does not name the probe config's model Qwen/Qwen2.5-0.5B-Instruct"),
    ({**h.FILLED, "Full fine-tune": f"memory-fit probe only: {h.FULLFIT_MODEL} at main"},
     "does not name the probe config's revision"),
    ({**h.FILLED, "Steps": "OWNER TO SET"}, "slot 'Steps' is unfilled"),
    ({**h.FILLED, "Quality criterion": "about the same"}, "Quality criterion"),
])
def test_a_measured_probe_refuses_on_an_amendment_that_does_not_allow_it(tmp_path, slots, needle):
    cfg = fullfit.load_config(h.CFG_FULLFIT)
    root = _root(tmp_path, slots)
    problems = guards.fullfit_problems(cfg, GOOD, root)
    assert any(needle in p for p in problems), problems
    with pytest.raises(guards.RefusedRun, match="full-fit probe refused"):
        guards.check_fullfit(cfg, GOOD, root)


def test_a_filled_amendment_allows_the_probe(tmp_path):
    cfg = fullfit.load_config(h.CFG_FULLFIT)
    root = _root(tmp_path, h.FILLED)
    assert guards.fullfit_problems(cfg, GOOD, root) == []
    guards.check_fullfit(cfg, GOOD, root)


def test_a_measured_probe_refuses_on_uncommitted_data(tmp_path):
    cfg = fullfit.load_config(h.CFG_FULLFIT)
    root = _root(tmp_path, h.FILLED)
    bad = types.SimpleNamespace(data_hash="0" * 64, splits=GOOD.splits)
    assert any("data hash" in p for p in guards.fullfit_problems(cfg, bad, root))
    short = types.SimpleNamespace(data_hash=GOOD.data_hash, splits={"eval": [None] * 3})
    assert any("eval rows" in p for p in guards.fullfit_problems(cfg, short, root))


def test_a_simulated_probe_is_not_checked(tmp_path, tiny):
    cfg, _, _ = tiny
    guards.check_fullfit(cfg, types.SimpleNamespace(data_hash="0" * 64, splits={"eval": []}), _root(tmp_path, None))


# ---------- the command ----------

def test_t2s_full_fit_refuses_a_measured_probe_without_loading_anything(tmp_path, monkeypatch):
    def no(*a, **k):
        raise AssertionError("nothing is loaded on a refused probe")

    monkeypatch.setattr(train, "build_base", no)
    monkeypatch.setattr(fullfit, "probe", no)
    monkeypatch.setattr(guards, "ROOT", _root(tmp_path / "prereg", None))
    monkeypatch.setattr(data, "read_prepared", lambda p: GOOD)
    out = tmp_path / "full_fit.json"
    with pytest.raises(guards.RefusedRun, match="full-fit probe refused"):
        cli.main(["full-fit", "--config", str(h.CFG_FULLFIT), "--data", str(tmp_path), "--out", str(out)])
    assert not out.exists()


def test_t2s_full_fit_writes_its_report_and_nothing_else(tiny, tmp_path):
    _, _, tmp = tiny
    cfg_path = h.tiny_fullfit_config(tmp_path)
    out = tmp_path / "res" / "full_fit.json"
    before = {p for p in tmp_path.rglob("*")}
    assert cli.main(["full-fit", "--config", str(cfg_path), "--data", str(tmp / "data"), "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["fits"] is True and rep["ok"] is True
    new = {p for p in tmp_path.rglob("*")} - before
    assert {p.relative_to(tmp_path).as_posix() for p in new if p.is_file()} == {"res/full_fit.json"}, "nothing saved"


def test_t2s_full_fit_exits_0_on_does_not_fit_and_1_on_a_problem(tiny, tmp_path, monkeypatch):
    _, _, tmp = tiny
    cfg_path = h.tiny_fullfit_config(tmp_path)
    out = tmp_path / "full_fit.json"

    def boom(*a, **k):
        raise torch.cuda.OutOfMemoryError(OOM)

    monkeypatch.setattr(fullfit, "_step", boom)
    assert cli.main(["full-fit", "--config", str(cfg_path), "--data", str(tmp / "data"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["fits"] is False
    monkeypatch.undo()
    monkeypatch.setattr(fullfit, "_optimizer", lambda params, cfg: types.SimpleNamespace(state={}, step=lambda: None))
    assert cli.main(["full-fit", "--config", str(cfg_path), "--data", str(tmp / "data"), "--out", str(out)]) == 1
    assert json.loads(out.read_text())["ok"] is False, "written pass or fail"
