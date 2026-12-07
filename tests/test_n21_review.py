"""N2.1 pre-run review fixes: vLLM smoke before training (with a zero LoRA adapter), no silent CPU fallback,
the device-0 GPU query, a git sha that ignores untracked files, and promotion_from on hand-made flags."""
import json
import subprocess
import sys

import pytest
import torch
from n21_helpers import FIXTURE, build_tiny_hf_model, tiny_config

from t2s import baseline, cli, data, generate, gpu, train


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return build_tiny_hf_model(tmp_path_factory.mktemp("tiny_hf") / "model")


def test_zero_adapter_has_the_model_shapes_and_leaves_outputs_unchanged(tmp_path, model_dir):
    """The vLLM smoke runs one LoRA request with an all-zero adapter, so the LoRA kernels run before any training.
    The adapter must load in PEFT on the same architecture and change nothing."""
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoConfig

    cfg = train.load_config(tiny_config(tmp_path, model_dir))
    mc = AutoConfig.from_pretrained(model_dir).to_dict()
    out = generate.write_zero_adapter(cfg, tmp_path / "zero", mc)
    conf = json.loads((out / "adapter_config.json").read_text())
    assert conf["peft_type"] == "LORA" and conf["r"] == cfg["lora"]["r"]
    assert sorted(conf["target_modules"]) == sorted(cfg["lora"]["target_modules"]), "peft stores them as a set"
    tensors = load_file(str(out / "adapter_model.safetensors"))
    assert len(tensors) == 2 * len(cfg["lora"]["target_modules"]) * mc["num_hidden_layers"]
    assert all(float(t.abs().sum()) == 0.0 for t in tensors.values())
    base, tok = train.build_base(cfg)
    ids = torch.tensor([tok.encode("### Schema\nCREATE TABLE t (a INT);")])
    with torch.no_grad():
        want = base(ids).logits
        peft_model = PeftModel.from_pretrained(base, str(out))
        assert set(peft_model.peft_config["default"].target_modules) == set(cfg["lora"]["target_modules"])
        got = peft_model(ids).logits
    assert torch.equal(want, got)


def test_random_adapter_is_seeded_has_the_run_rank_and_changes_outputs(tmp_path, model_dir):
    """The smoke's second LoRA request: small random weights with the run's shapes and rank, so a LoRA path that
    silently does nothing (which the zero adapter cannot show) changes no output and fails the smoke."""
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoConfig

    real = train.load_config(train.ROOT / "configs" / "train" / "lora_1gpu.yaml")
    assert real["lora"]["r"] == 16
    cfg = train.load_config(tiny_config(tmp_path, model_dir))
    mc = AutoConfig.from_pretrained(model_dir).to_dict()
    a = generate.write_random_adapter(cfg, tmp_path / "a", mc, seed=0)
    b = generate.write_random_adapter(cfg, tmp_path / "b", mc, seed=0)
    c = generate.write_random_adapter(cfg, tmp_path / "c", mc, seed=1)
    zero = load_file(str(generate.write_zero_adapter(cfg, tmp_path / "z", mc) / "adapter_model.safetensors"))
    ta, tb, tc = (load_file(str(d / "adapter_model.safetensors")) for d in (a, b, c))
    assert json.loads((a / "adapter_config.json").read_text())["r"] == cfg["lora"]["r"]
    assert {k: v.shape for k, v in ta.items()} == {k: v.shape for k, v in zero.items()}
    assert all(torch.equal(ta[k], tb[k]) for k in ta), "seeded: the same seed gives the same weights"
    assert any(not torch.equal(ta[k], tc[k]) for k in ta)
    assert all(float(t.abs().sum()) > 0 for t in ta.values())
    base, tok = train.build_base(cfg)
    ids = torch.tensor([tok.encode("### Schema\nCREATE TABLE t (a INT);")])
    with torch.no_grad():
        want = base(ids).logits
        got = PeftModel.from_pretrained(base, str(a))(ids).logits
    assert not torch.allclose(want, got, atol=1e-3)


GOOD = ["SELECT a FROM t;", "SELECT COUNT(*) FROM t;", "SELECT b FROM t WHERE a = 1;", "SELECT 1;"]


RAND = GOOD[:3] + ["SELECT 2;"]


@pytest.mark.parametrize("base,zero,rand,ok", [
    (GOOD, GOOD, RAND, True),
    (GOOD, GOOD, ["x y"] * 4, True),  # a random adapter may break the SQL; it only has to change something
    (GOOD, GOOD[:3] + ["SELECT 2;"], RAND, False),  # the zero adapter must change nothing, not even one tie
    (GOOD, GOOD, GOOD, False),  # the random adapter changed nothing: the LoRA path does nothing
    (GOOD[:3] + [""], GOOD[:3] + [""], RAND, False),  # an empty output
    (GOOD, GOOD[:3] + ["!!!!!!!!!!!!"], RAND, False),  # NaN logits come out as one token repeated
    (["the answer", "is", "SELECT 1", "x"], ["the answer", "is", "SELECT 1", "x"], RAND, False),  # no SQL
])
def test_smoke_check(base, zero, rand, ok):
    problems = generate.smoke_check(base, zero, rand)
    assert (problems == []) is ok, problems


def test_vllm_smoke_starts_the_engine_as_the_eval_does(monkeypatch, tmp_path, model_dir):
    from test_n21_generate import _FakeVllm

    def answer(prompt, req):  # a working LoRA path: the random adapter changes the output
        return "SELECT 2;" if req is not None and req.args[2].endswith("random_adapter") else "SELECT 1;"

    fake = _FakeVllm(answer)
    for name, mod in (("vllm", fake.vllm), ("vllm.lora", fake.lora), ("vllm.lora.request", fake.request)):
        monkeypatch.setitem(sys.modules, name, mod)
    cfg = train.load_config(tiny_config(tmp_path, model_dir))
    cfg["eval"].update(max_model_len=1024, gpu_memory_utilization=0.85)
    _, tok = train.build_base(cfg)
    rows = data.load_local(FIXTURE)["test"]
    from transformers import AutoConfig

    report = generate.vllm_smoke(cfg, rows, tok, tmp_path / "smoke", AutoConfig.from_pretrained(model_dir).to_dict())
    assert report["problems"] == [] and report["n"] == 4
    assert fake.engine_kwargs["enable_lora"] is True and fake.engine_kwargs["enable_prefix_caching"] is False
    assert fake.engine_kwargs["dtype"] == "float16"
    (base_call, zero_call, rand_call) = fake.calls
    assert len(base_call[0]) == 4 and base_call[2] is None
    assert zero_call[0] == base_call[0] == rand_call[0], "the same prompt batch on the same engine"
    assert zero_call[2].args[2] == str(tmp_path / "smoke" / "zero_adapter")
    assert rand_call[2].args[2] == str(tmp_path / "smoke" / "random_adapter")
    assert report["random"] == ["SELECT 2;"] * 4


def test_vllm_smoke_fails_when_the_lora_path_does_nothing(monkeypatch, tmp_path, model_dir):
    from test_n21_generate import _FakeVllm

    fake = _FakeVllm(lambda prompt, req: "SELECT 1;")  # every adapter ignored
    for name, mod in (("vllm", fake.vllm), ("vllm.lora", fake.lora), ("vllm.lora.request", fake.request)):
        monkeypatch.setitem(sys.modules, name, mod)
    cfg = train.load_config(tiny_config(tmp_path, model_dir))
    _, tok = train.build_base(cfg)
    from transformers import AutoConfig

    report = generate.vllm_smoke(cfg, data.load_local(FIXTURE)["test"], tok, tmp_path / "smoke",
                                 AutoConfig.from_pretrained(model_dir).to_dict())
    assert any("random adapter" in p for p in report["problems"])


def test_a_cuda_config_without_cuda_refuses_instead_of_running_on_cpu(tmp_path, model_dir):
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    cfg_path = tiny_config(tmp_path, model_dir, device="cuda")
    data_dir = tmp_path / "data"
    data.write_prepared(data.prepare(data.load_local(FIXTURE), seed=0, val_size=3), data_dir)
    with pytest.raises(RuntimeError, match="CUDA"):
        cli.main(["train", "--config", str(cfg_path), "--data", str(data_dir), "--out", str(tmp_path / "w")])
    with pytest.raises(RuntimeError, match="CUDA"):
        cli.main(["generate", "--config", str(cfg_path), "--data", str(data_dir), "--results", str(tmp_path / "r"),
                  "--engine", "hf", "--pass", "base"])
    assert not (tmp_path / "w" / "adapter").exists()


def test_git_sha_ignores_untracked_files(tmp_path):
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "f.txt").write_text("a")
    git("add", "f.txt")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x")
    sha = train.git_sha(tmp_path)
    (tmp_path / "results.zip").write_text("untracked")  # e.g. Kaggle outputs next to the clone
    assert train.git_sha(tmp_path) == sha
    (tmp_path / "f.txt").write_text("b")
    assert train.git_sha(tmp_path) == f"{sha}-dirty"


@pytest.mark.parametrize("env,want", [(None, "0"), ("0", "0"), ("1", "1"), ("1,0", "1")])
def test_gpu_samples_query_the_device_in_use(monkeypatch, env, want):
    if env is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", env)
    assert f"--id={want}" in gpu.smi_args()


def _flags(correct, valid):
    return [{"id": i, "sql_task_type": "a", "prediction": "x", "correct": c, "valid": v,
             "excluded": None if c is not None else "timeout"} for i, (c, v) in enumerate(zip(correct, valid, strict=True))]


def test_promotion_from_on_hand_made_flags():
    """Base 2/10 correct, adapter 9/10; one row excluded from both; adapter valid drop 10 points."""
    base = _flags([0, 0, 1, 1, 0, 0, 0, 0, 0, 0, None], [1] * 10 + [None])
    adapter = _flags([1, 1, 1, 1, 1, 1, 1, 1, 1, 0, None], [1] * 9 + [0, None])
    p = baseline.promotion_from(base, adapter, seed=0)
    assert p["gain"] == pytest.approx(70.0) and p["valid_drop"] == pytest.approx(10.0)
    assert p["detail"]["n"] == 10 and p["detail"]["base_exec_acc"] == pytest.approx(20.0)
    assert p["detail"]["adapter_exec_acc"] == pytest.approx(90.0)
    assert p["promote"] is False and p["failed"] == ["valid"], "big gain, CI above zero, but the valid guard fails"
    assert p["ci_low"] > 0
    swapped = baseline.promotion_from(adapter, base, seed=0)
    assert swapped["gain"] == pytest.approx(-70.0) and "gain" in swapped["failed"]
