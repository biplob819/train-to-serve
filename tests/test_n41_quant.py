"""N4.1's QLoRA path in t2s.train, on the CPU with no bitsandbytes: the config and its explicit quant block (L-9), the
BitsAndBytesConfig arguments passed to the Hub loader, no `.to()` on a 4-bit model, peft's k-bit preparation before
the seeded LoRA init, and the quantization check both ways (N3.1's wrapper check's twin: a silent fallback to an fp16
base must refuse, not measure). Model loading is stubbed, so nothing is downloaded (L-11)."""
from __future__ import annotations

import copy
import re
from pathlib import Path

import n31_helpers as h31
import n41_helpers as h
import pytest
import torch
import yaml

from t2s import cli, dist, guards, train

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

QUANT = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
         "bnb_4bit_compute_dtype": "float16"}


def _message(excinfo, tmp: Path) -> str:
    """The refusal without the config's path: tmp_path holds the test's own name ("..._quant_...", "..._method_...")."""
    return str(excinfo.value).replace(str(tmp), "<tmp>")


def _cfg_file(tmp: Path, over: dict, name: str = "c.yaml") -> Path:
    doc = {"base": str(h.CFG_LORA), **over}
    p = tmp / name
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


def test_the_qlora_config_is_n21_s_config_plus_the_method_keys_only():
    lora, qlora = train.load_config(h.CFG_LORA), train.load_config(h.CFG_QLORA)
    assert qlora["method"] == "qlora" and lora["method"] == "lora"
    assert qlora["prereg_amendment"] == "n41" and qlora["simulated"] is False
    assert qlora["gpus"] == 1 and qlora["dist_backend"] == "none"
    assert set(qlora["quant"]) == set(train.QUANT_KEYS)
    assert qlora["quant"]["prepare_kbit_training"] is True
    from t2s import methods

    assert dist.comparable_problems(lora, qlora, allowed=methods.METHOD_KEYS) == []
    assert qlora["train"]["time_budget_s"] == 9000 and lora["train"]["time_budget_s"] == 7200
    for key in ("model", "lora", "data", "eval"):
        assert qlora[key] == lora[key], key
    assert {k: v for k, v in qlora["train"].items() if k != "time_budget_s"} == \
        {k: v for k, v in lora["train"].items() if k != "time_budget_s"}


def test_quantization_kwargs_are_explicit_and_none_for_lora():
    assert train.quantization_kwargs(train.load_config(h.CFG_QLORA)) == QUANT
    assert train.quantization_kwargs(train.load_config(h.CFG_LORA)) is None
    assert train.QUANT_BNB_KEYS == tuple(QUANT) and train.QUANT_KEYS == (*QUANT, "prepare_kbit_training")


@pytest.mark.parametrize("key", list(QUANT) + ["prepare_kbit_training"])
def test_a_qlora_config_missing_any_quant_key_is_refused(tmp_path, key):
    quant = {**QUANT, "prepare_kbit_training": True}
    quant.pop(key)
    p = _cfg_file(tmp_path, {"method": "qlora", "quant": quant})
    with pytest.raises(ValueError) as e:
        train.load_config(p)
    assert key in _message(e, tmp_path)


@pytest.mark.parametrize("over, match", [
    ({"method": "qlora", "quant": {**QUANT, "prepare_kbit_training": True, "bnb_4bit_quant_storage": "uint8"}},
     "unknown"),
    ({"method": "qlora"}, "quant"),
    ({"method": "lora", "quant": {**QUANT, "prepare_kbit_training": True}}, "quant"),
    ({"method": "qlora", "quant": {**QUANT, "load_in_4bit": False, "prepare_kbit_training": True}}, "load_in_4bit"),
    ({"method": "qlora", "quant": {**QUANT, "bnb_4bit_quant_type": "int4", "prepare_kbit_training": True}}, "nf4"),
    ({"method": "qlora", "quant": {**QUANT, "bnb_4bit_compute_dtype": "half", "prepare_kbit_training": True}},
     "compute_dtype"),
    ({"method": "qlora", "quant": {**QUANT, "bnb_4bit_use_double_quant": "yes", "prepare_kbit_training": True}},
     "double_quant"),
    ({"method": "qlora", "quant": {**QUANT, "prepare_kbit_training": "yes"}}, "prepare_kbit_training"),
    ({"method": "full"}, "a full fine-tune is not built"),
])
def test_bad_method_or_quant_blocks_are_refused(tmp_path, over, match):
    with pytest.raises((ValueError, TypeError)) as e:
        train.load_config(_cfg_file(tmp_path, over))
    assert re.search(match, _message(e, tmp_path)), e.value


def test_qlora_is_one_gpu_only(tmp_path):
    p = _cfg_file(tmp_path, {"method": "qlora", "quant": {**QUANT, "prepare_kbit_training": True}, "gpus": 2,
                             "dist_backend": "ddp", "dist": {"backend": "nccl", "find_unused_parameters": False,
                                                             "timeout_s": 600}, "train": {"grad_accum": 1}})
    with pytest.raises(ValueError) as e:
        train.load_config(p)
    assert "1 GPU" in _message(e, tmp_path)


def test_build_base_loads_a_hub_model_in_4bit_with_the_config_s_arguments(monkeypatch):
    import transformers

    seen = {}

    def fake_load(name, **kw):
        seen.update(kw, name=name)
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_load)
    monkeypatch.setattr(train, "HFTokenizer", lambda name, revision=None: ("tok", name, revision))
    monkeypatch.setattr(train, "_quant_device", lambda: 0)
    cfg = train.load_config(h.CFG_QLORA)
    _model, _tok = train.build_base(cfg)
    q = seen["quantization_config"]
    assert isinstance(q, transformers.BitsAndBytesConfig)
    assert (q.load_in_4bit, q.load_in_8bit, q.bnb_4bit_quant_type, q.bnb_4bit_use_double_quant) == (True, False, "nf4",
                                                                                                    True)
    assert q.bnb_4bit_compute_dtype == torch.float16
    assert seen["device_map"] == {"": 0}, "bitsandbytes places a 4-bit model at load time, on this rank's GPU"
    assert seen["dtype"] == torch.float16 and seen["attn_implementation"] == "sdpa"
    assert seen["revision"] == cfg["model"]["revision"] and seen["name"] == cfg["model"]["name"]
    seen.clear()
    train.build_base(train.load_config(h.CFG_LORA))
    assert "quantization_config" not in seen and "device_map" not in seen, "LoRA's load is N2.1's, unchanged"


def test_a_4bit_base_needs_cuda():
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    with pytest.raises(RuntimeError, match="CUDA"):
        train._quant_device()


def test_a_4bit_model_is_never_moved_with_to():
    class Quantized(torch.nn.Linear):
        is_loaded_in_4bit = True

        def to(self, *a, **k):
            raise AssertionError(".to() on a 4-bit model")

    m = Quantized(2, 2)
    assert train._place(m, "cuda:0") is m
    plain = torch.nn.Linear(2, 2)
    assert train._place(plain, "cpu") is plain


def _tiny(tmp: Path, real: Path, name: str) -> dict:
    return train.load_config(h31.tiny_config(tmp, real, name))


def test_prepare_model_runs_the_kbit_preparation_before_the_seeded_lora_init(monkeypatch, tmp_path):
    import peft

    calls = []
    real = peft.prepare_model_for_kbit_training

    def spy(model, **kw):
        calls.append(kw)
        assert not any("lora_" in n for n, _ in model.named_parameters()), "before get_peft_model"
        return real(model, **kw)

    monkeypatch.setattr(peft, "prepare_model_for_kbit_training", spy)
    cq, cl = _tiny(tmp_path, h.CFG_QLORA, "q.yaml"), _tiny(tmp_path, h.CFG_LORA, "l.yaml")
    mq = train.prepare_model(train.build_base(cq)[0], cq)
    assert calls == [{"use_gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": False}}]
    ml = train.prepare_model(train.build_base(cl)[0], cl)
    assert len(calls) == 1, "LoRA does not run the k-bit preparation"
    lq = {n: p for n, p in mq.named_parameters() if p.requires_grad}
    ll = {n: p for n, p in ml.named_parameters() if p.requires_grad}
    assert lq.keys() == ll.keys() and all(p.dtype == torch.float32 for p in lq.values())
    assert all(torch.equal(lq[n], ll[n]) for n in lq), "the same seeded LoRA init in both methods"
    off = copy.deepcopy(cq)
    off["quant"]["prepare_kbit_training"] = False
    train.prepare_model(train.build_base(off)[0], off)
    assert len(calls) == 1, "prepare_kbit_training: false skips it"


class _Container(torch.nn.Module):
    def __init__(self, n4: int, flag: bool):
        super().__init__()
        Linear4bit = type("Linear4bit", (torch.nn.Linear,), {"__module__": "bitsandbytes.nn.modules"})
        self.layers = torch.nn.ModuleList([Linear4bit(2, 2) for _ in range(n4)] + [torch.nn.Linear(2, 2)])
        self.is_loaded_in_4bit = flag


def test_quant_facts_count_bitsandbytes_linear4bit_layers():
    assert train.quant_facts(_Container(3, True)) == {"quantized": True, "linear4bit_modules": 3}
    assert train.quant_facts(torch.nn.Linear(2, 2)) == {"quantized": False, "linear4bit_modules": 0}
    Fake = type("Linear4bit", (torch.nn.Linear,), {"__module__": "somewhere.else"})
    assert train.quant_facts(torch.nn.Sequential(Fake(2, 2)))["linear4bit_modules"] == 0, "bitsandbytes' class only"


@pytest.mark.parametrize("method, simulated, facts, refused", [
    ("qlora", False, {"quantized": False, "linear4bit_modules": 0}, True),
    ("qlora", False, {"quantized": True, "linear4bit_modules": 0}, True),
    ("qlora", False, {"quantized": False, "linear4bit_modules": 5}, True),
    ("qlora", False, {"quantized": True, "linear4bit_modules": 196}, False),
    ("qlora", True, {"quantized": False, "linear4bit_modules": 0}, False),
    ("lora", False, {"quantized": True, "linear4bit_modules": 196}, True),
    ("lora", True, {"quantized": False, "linear4bit_modules": 3}, True),
    ("lora", False, {"quantized": False, "linear4bit_modules": 0}, False),
])
def test_the_quantization_check_both_ways(method, simulated, facts, refused):
    cfg = train.load_config(h.CFG_QLORA if method == "qlora" else h.CFG_LORA)
    cfg["simulated"] = simulated
    problem = train.quant_problem(cfg, facts)
    assert (problem is not None) == refused, (method, simulated, facts, problem)
    if refused:
        assert "4-bit" in problem


def test_train_refuses_an_unquantized_measured_qlora_run_before_the_registry_or_the_trainer(monkeypatch, tmp_path):
    import transformers

    from t2s import data, registry

    def boom(*a, **k):
        raise AssertionError("the Trainer started")

    monkeypatch.setattr(transformers.Trainer, "train", boom)
    cfg = _tiny(tmp_path, h.CFG_QLORA, "q.yaml")
    cfg["simulated"] = False  # a measured QLoRA run whose base came back fp16 (as a tiny CPU model does)
    prepared = data.read_prepared(h31.prepared(tmp_path))
    with registry.Registry(tmp_path / "r.sqlite") as reg:
        with pytest.raises(train.QuantMismatch, match="4-bit"):
            train.train(cfg, prepared, tmp_path / "out", reg)
        assert reg._all("SELECT * FROM train_runs") == [], "refused before the run was registered"


def test_quant_check_on_a_machine_without_cuda_fails_and_loads_nothing(monkeypatch):
    import transformers

    def boom(*a, **k):
        raise AssertionError("a model was loaded")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", boom)
    rep = train.quant_check(train.load_config(h.CFG_QLORA))
    assert rep["ok"] is False and any("CUDA" in p for p in rep["problems"])
    assert rep["quant"] == QUANT


def test_quant_check_refuses_a_lora_config():
    rep = train.quant_check(train.load_config(h.CFG_LORA))
    assert rep["ok"] is False and any("qlora" in p for p in rep["problems"])


def test_peft_check_runs_the_qlora_path_on_the_cpu():
    rep = train.peft_check(train.load_config(h.CFG_QLORA))
    assert rep["ok"] is True, rep["problems"]


def test_t2s_quant_check_writes_its_report_pass_or_fail(monkeypatch, tmp_path):
    root = tmp_path / "prereg"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "prereg.md").write_text(guards._prereg_text(guards.ROOT) + "\n" + h.amendment(h.FILLED))
    monkeypatch.setattr(guards, "ROOT", root)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = tmp_path / "q.json"
    assert cli.main(["quant-check", "--config", str(h.CFG_QLORA), "--out", str(out)]) == 1
    import json

    assert json.loads(out.read_text())["ok"] is False
