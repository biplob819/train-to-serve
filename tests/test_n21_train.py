"""N2.1 training path: the T4 settings (FP16, sdpa, gradient checkpointing, seed), the guards, the GPU sampler."""
import hashlib
import math
import types
from pathlib import Path

import pytest
import torch
import yaml
from n21_helpers import REAL_CONFIG, build_tiny_hf_model, tiny_config

from t2s import data, gpu, train
from t2s.registry import Registry

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "gretel_sample"


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return build_tiny_hf_model(tmp_path_factory.mktemp("tiny_hf") / "model")


def test_real_config_is_the_owner_model_in_fp16_with_sdpa_on_one_t4():
    cfg = train.load_config(REAL_CONFIG)
    assert cfg["simulated"] is False and cfg["gpus"] == 1 and cfg["method"] == "lora"
    m = cfg["model"]
    assert m["kind"] == "hf" and m["name"] == "Qwen/Qwen2.5-1.5B-Instruct", "D-2: the Instruct model"
    assert len(m["revision"]) == 40, "the Hub revision is pinned"
    assert m["dtype"] == "float16" and m["attn_implementation"] == "sdpa", "T4: no bf16, no FlashAttention-2"
    t = cfg["train"]
    assert t["fp16"] is True and t["gradient_checkpointing"] is True and t["seed"] == 0
    assert t["max_steps"] * t["micro_batch"] * t["grad_accum"] == 16_000
    assert t["seq_len"] == 512 and t["time_budget_s"] == 7200
    assert cfg["prompt_template"] == yaml.safe_load((REAL_CONFIG.parent.parent / "task.yaml").read_text())[
        "prompt_template"], "the fixed template from configs/task.yaml"


def test_training_arguments_for_the_t4():
    cfg = train.load_config(REAL_CONFIG)
    kw = train.training_kwargs(cfg, Path("/k/ckpt"))
    assert kw["fp16"] is True and kw["bf16"] is False
    assert kw["gradient_checkpointing"] is True
    assert kw["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert kw["seed"] == 0 and kw["data_seed"] == 0
    assert (kw["max_steps"], kw["per_device_train_batch_size"], kw["gradient_accumulation_steps"]) == (1000, 8, 2)
    assert kw["lr_scheduler_type"] == "cosine" and kw["warmup_steps"] == 30 and kw["learning_rate"] == 2e-4
    assert kw["save_strategy"] == "steps" and kw["save_steps"] == 250 and kw["output_dir"] == "/k/ckpt"
    assert kw["logging_steps"] == 1 and kw["report_to"] == "none" and kw["use_cpu"] is False


def test_smoke_config_keeps_its_n11_settings():
    smoke = train.load_config(REAL_CONFIG.parent / "smoke.yaml")
    kw = train.training_kwargs(smoke, Path("/x"))
    assert kw["fp16"] is False and kw["gradient_checkpointing"] is False and kw["use_cpu"] is True
    assert kw["lr_scheduler_type"] == "constant" and kw["save_strategy"] == "no"


def test_hf_model_loads_in_fp16_with_sdpa_and_fp32_lora_weights(tmp_path, model_dir):
    """The base is frozen float16; the LoRA weights are float32 so fp16 mixed precision's grad scaler can unscale
    them (it refuses float16 gradients)."""
    cfg = train.load_config(tiny_config(tmp_path, model_dir))
    cfg["model"]["dtype"] = "float16"
    eager = {**cfg, "model": {**cfg["model"], "attn_implementation": "eager"}}
    assert train.build_base(eager)[0].config._attn_implementation == "eager", "the configured attention is used"
    base, _tok = train.build_base(cfg)
    assert base.config._attn_implementation == "sdpa"
    model = train.prepare_model(base, cfg)
    trainable = {n: p.dtype for n, p in model.named_parameters() if p.requires_grad}
    frozen = {p.dtype for p in model.parameters() if not p.requires_grad}
    assert trainable and set(trainable.values()) == {torch.float32}
    assert all("lora_" in n for n in trainable)
    assert frozen == {torch.float16}


def test_hf_model_needs_explicit_dtype_and_attention(tmp_path, model_dir):
    cfg = train.load_config(tiny_config(tmp_path, model_dir))
    for key in ("dtype", "attn_implementation"):
        broken = {**cfg, "model": {k: v for k, v in cfg["model"].items() if k != key}}
        with pytest.raises(ValueError, match=key):
            train.build_base(broken)


def _run(tmp, model_dir, name, **over):
    cfg = train.load_config(tiny_config(tmp, model_dir, **over))
    prepared = data.prepare(data.load_local(FIXTURE), seed=0, val_size=3)
    with Registry(tmp / f"{name}.sqlite") as reg:
        res = train.train(cfg, prepared, tmp / name, reg, checkpoints=tmp / f"{name}-ckpt")
        return cfg, res, reg.metrics(res.run_id)


def test_seeded_runs_are_identical_on_cpu_and_record_throughput(tmp_path, model_dir):
    """The CPU twin of the prereg's seeded rerun: the same config and seed give the same adapter bytes (LoRA init
    included). Each run records the numbers N3.1 divides by."""
    _cfg, a, metrics = _run(tmp_path, model_dir, "a")
    _, b, _ = _run(tmp_path, model_dir, "b")
    sha = [hashlib.sha256((r.adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest() for r in (a, b)]
    assert sha[0] == sha[1]
    _, c, _ = _run(tmp_path, model_dir, "c", seed=1)
    assert hashlib.sha256((c.adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest() != sha[0]

    assert [m["step"] for m in metrics] == [1, 2, 3] and all(math.isfinite(m["loss"]) for m in metrics)
    s = a.summary
    assert s["steps"] == 3 and s["run_id"] == a.run_id and s["adapter_sha256"] == sha[0]
    assert s["wall_s"] > 0 and s["tokens_per_s"] > 0 and s["label_tokens_per_s"] > 0 and s["samples_per_s"] > 0
    assert s["train_tokens"] > s["label_tokens"] > 0
    assert s["tokens_per_s_counts"] == "non-pad input tokens"
    assert s["steady_tokens_per_s"] is not None and s["steady_tokens_per_s"] > 0
    assert s["gpu_name"] == "cpu" and s["peak_mem_alloc_mb"] is None, "no GPU: no memory number, never a guess"
    assert s["fp16"] is False and s["attn_implementation"] == "sdpa" and s["gradient_checkpointing"] is True
    assert {"torch", "transformers", "peft"} <= set(s["versions"])
    assert s["examples"] > 0 and s["examples_dropped"] == 0
    ckpts = sorted(p.name for p in (tmp_path / "a-ckpt").iterdir() if p.name.startswith("checkpoint-"))
    assert ckpts == ["checkpoint-2", "checkpoint-3"], "checkpoints every save_steps, outside results"


def test_a_run_that_would_overrun_its_budget_stops_after_the_probe_steps(tmp_path, model_dir):
    with pytest.raises(train.BudgetExceeded, match="projected"):
        _run(tmp_path, model_dir, "slow", time_budget_s=1e-6)


def test_loss_guard_stops_on_a_non_finite_loss():
    guard = train.LossGuard()
    state = types.SimpleNamespace(global_step=7)
    guard.on_log(None, state, None, logs={"loss": 1.25})
    for bad in (float("nan"), float("inf")):
        with pytest.raises(train.NonFiniteLoss, match="step 7"):
            guard.on_log(None, state, None, logs={"loss": bad})


def test_budget_guard_projects_from_the_probe_steps():
    clock = iter([100.0, 110.0])
    guard = train.BudgetGuard(max_steps=1000, probe_steps=20, budget_s=400, clock=lambda: next(clock))
    guard.on_train_begin(None, None, None)
    with pytest.raises(train.BudgetExceeded, match="projected 500 s"):
        guard.on_step_end(None, types.SimpleNamespace(global_step=20), None)
    ok = train.BudgetGuard(max_steps=1000, probe_steps=20, budget_s=600, clock=iter([0.0, 5.0]).__next__)
    ok.on_train_begin(None, None, None)
    ok.on_step_end(None, types.SimpleNamespace(global_step=20), None)  # projected 250 s: fine
    assert ok.projected_s == 250.0


SMI = "0, 87, 10240, 61.5\n1, 0, 3, [N/A]\n"


def test_gpu_samples_use_ibench_columns_and_keep_unreadable_values_null(tmp_path):
    rows = gpu.parse_smi(SMI, t_s=1.5)
    assert rows == [{"t_s": 1.5, "gpu_idx": 0, "util_pct": 87.0, "mem_used_mb": 10240.0, "power_w": 61.5},
                    {"t_s": 1.5, "gpu_idx": 1, "util_pct": 0.0, "mem_used_mb": 3.0, "power_w": None}]
    ticks = iter(range(100))
    s = gpu.Sampler(lambda t: gpu.parse_smi(SMI, t), interval_s=0.01, clock=lambda: float(next(ticks)))
    s.start()
    import time

    time.sleep(0.1)
    s.stop()
    out = tmp_path / "gpu_samples.jsonl"
    n = s.write(out, run_id="r1")
    import json

    lines = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert n == len(lines) >= 2
    assert all(tuple(r) == gpu.COLUMNS for r in lines)
    assert gpu.COLUMNS == ("run_id", "t_s", "gpu_idx", "util_pct", "mem_used_mb", "power_w"), "ibench GPU_SAMPLES"
    assert {r["run_id"] for r in lines} == {"r1"}


def test_memory_probe_runs_the_longest_batch_first_and_leaves_the_model_untouched(tmp_path, model_dir):
    """An out-of-memory error on a rare long batch at step 700 would cost the session; the probe meets the longest
    micro-batch before step 1. It must not move the weights or leave gradients behind."""
    cfg = train.load_config(tiny_config(tmp_path, model_dir))
    assert train.load_config(REAL_CONFIG)["train"]["memory_probe"] is True
    model = train.prepare_model(train.build_base(cfg)[0], cfg)
    _, tok = train.build_base(cfg)
    prepared = data.prepare(data.load_local(FIXTURE), seed=0, val_size=3)
    examples = train.build_examples(prepared.splits["train"], tok, cfg["prompt_template"], 512)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    probe = train.memory_probe(model, examples, tok.pad_token_id, micro_batch=2, fp16=False)
    longest = sorted(len(e["input_ids"]) for e in examples)[-2:]
    assert probe["tokens"] == 2 * max(longest) and probe["batch"] == 2
    assert probe["peak_mem_alloc_mb"] is None, "CPU: no memory number"
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters() if p.requires_grad)
    assert model.training
