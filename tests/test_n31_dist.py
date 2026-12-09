"""N3.1 launch plumbing and the runtime checks of a multi-process run, without training: configs and their `base:`,
the comparability rule, the torchrun command, world size, visible GPUs, the device each rank binds, the Trainer
wrapper, the DDP and FSDP arguments (every setting the run records is explicit, L-9), and the LoRA size that
dist-check all-reduces."""
from __future__ import annotations

import copy
import json
import re
import sys
import types
from pathlib import Path

import pytest

from t2s import dist, gpu, train

ROOT = Path(__file__).resolve().parents[1]
CFG_1GPU = ROOT / "configs" / "train" / "lora_1gpu.yaml"
CFG_DDP = ROOT / "configs" / "train" / "lora_2gpu_ddp.yaml"
CFG_FSDP = ROOT / "configs" / "train" / "lora_2gpu_fsdp.yaml"


def _cfgs():
    return train.load_config(CFG_1GPU), train.load_config(CFG_DDP), train.load_config(CFG_FSDP)


# ---------- configs ----------


def test_the_2gpu_configs_are_the_1gpu_config_plus_only_the_keys_that_must_differ():
    one, ddp, fsdp = _cfgs()
    assert dist.comparable_problems(one, ddp) == []
    assert dist.comparable_problems(one, fsdp) == []
    assert (ddp["gpus"], ddp["dist_backend"], fsdp["gpus"], fsdp["dist_backend"]) == (2, "ddp", 2, "fsdp")
    assert dist.global_batch(one) == dist.global_batch(ddp) == dist.global_batch(fsdp) == 16
    assert (ddp["train"]["micro_batch"], ddp["train"]["grad_accum"]) == (8, 1)
    assert ddp["prereg_amendment"] == fsdp["prereg_amendment"] == "n31"
    assert one["model"] == ddp["model"] == fsdp["model"] and one["lora"] == ddp["lora"]
    # the 1-GPU baseline is N2.1's config exactly: the same config hash as N2.1's committed runs
    ts = json.loads((ROOT / "results" / "n21" / "runs" / "run-a" / "train_summary.json").read_text())
    assert train.config_hash(one) == ts["config_hash"]


def test_the_dist_check_times_out_a_hung_collective_well_inside_its_notebook_budget():
    from t2s import distcheck

    _, ddp, _ = _cfgs()
    tiny = distcheck.tiny_config(ddp)
    assert tiny["dist"]["timeout_s"] == distcheck.CHECK_TIMEOUT_S == 120
    assert dist.dist_training_kwargs(tiny)["ddp_timeout"] == 120
    assert ddp["dist"]["timeout_s"] == 600, "the training run keeps its own timeout"
    nb = json.loads((ROOT / "notebooks" / "kaggle" / "n31_lora_2gpu.ipynb").read_text())
    budget = re.search(r'"dist-check": (\d+)', "".join("".join(c["source"]) for c in nb["cells"]))
    assert budget and distcheck.CHECK_TIMEOUT_S * 2 <= int(budget.group(1)) * 60


def test_the_dist_check_sizes_the_lora_before_the_process_group_starts(monkeypatch, tmp_path):
    """Review minor 5: the LoRA size needs the model's config from the Hub. Fetched between collectives, a slow fetch
    on one rank would hold the other in NCCL; it is fetched first, before train.train starts the process group."""
    from t2s import distcheck

    _, ddp, _ = _cfgs()
    calls = []

    class Stop(Exception):
        pass

    def fake_model_config(cfg):
        calls.append(("model_config", __import__("torch").distributed.is_initialized()))
        return {"hidden_size": 8}

    def fake_train(*a, **k):
        calls.append(("train", None))
        raise Stop

    monkeypatch.setattr(distcheck, "model_config", fake_model_config)
    monkeypatch.setattr(distcheck.dist, "lora_param_count", lambda mc, lora: 123)
    monkeypatch.setattr(distcheck.dist, "check_world", lambda *a: None)
    monkeypatch.setattr(distcheck.train, "train", fake_train)
    with pytest.raises(Stop):
        distcheck.run(ddp, tmp_path)
    assert calls == [("model_config", False), ("train", None)]


def test_ddp_settings_are_explicit_and_fsdp_uses_activation_checkpointing_in_its_config():
    _, ddp, fsdp = _cfgs()
    assert ddp["dist"] == {"backend": "nccl", "find_unused_parameters": False, "timeout_s": 600}
    k = dist.dist_training_kwargs(ddp)
    assert k == {"ddp_backend": "nccl", "ddp_find_unused_parameters": False, "ddp_timeout": 600}
    f = dist.dist_training_kwargs(fsdp)
    assert f["fsdp"] == "full_shard auto_wrap" and f["ddp_backend"] == "nccl" and f["ddp_timeout"] == 600
    assert f["fsdp_config"] == {"version": 2, "reshard_after_forward": True,
                                "transformer_layer_cls_to_wrap": ["Qwen2DecoderLayer"], "activation_checkpointing": True}
    assert f["gradient_checkpointing"] is False, "FSDP: activation checkpointing in fsdp_config, not the Trainer's"
    full = train.training_kwargs(fsdp, Path("/tmp/x"))
    assert full["gradient_checkpointing"] is False and "gradient_checkpointing_kwargs" not in full
    assert full["fsdp"] == "full_shard auto_wrap"
    full = train.training_kwargs(ddp, Path("/tmp/x"))
    assert full["ddp_find_unused_parameters"] is False and full["gradient_checkpointing"] is True
    assert dist.dist_training_kwargs(train.load_config(CFG_1GPU)) == {}


@pytest.mark.parametrize("path, value", [
    (("model", "name"), "Qwen/Qwen2.5-0.5B-Instruct"), (("model", "revision"), "0" * 40),
    (("model", "dtype"), "float32"), (("lora", "r"), 8), (("lora", "target_modules"), ["q_proj"]),
    (("train", "seq_len"), 256), (("train", "lr"), 0.0001), (("train", "lr_scheduler"), "constant"),
    (("train", "warmup_steps"), 0), (("train", "seed"), 1), (("train", "max_steps"), 300),
    (("train", "fp16"), False), (("train", "time_budget_s"), 3600), (("train", "probe_steps"), 20),
    (("train", "micro_batch"), 4), (("prompt_template",), "x"), (("data", "revision"), "f" * 40),
])
def test_comparability_refuses_any_difference_but_the_distribution_keys(path, value):
    one, ddp, _ = _cfgs()
    bad = copy.deepcopy(ddp)
    node = bad
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    assert dist.comparable_problems(one, bad), path


def test_comparability_refuses_another_global_batch_or_more_than_one_epoch():
    one, ddp, _ = _cfgs()
    bad = copy.deepcopy(ddp)
    bad["train"]["grad_accum"] = 2
    assert any("global batch" in p for p in dist.comparable_problems(one, bad))
    assert dist.epoch_problem(one, n_examples=99_485) is None
    assert "epoch" in dist.epoch_problem(one, n_examples=15_999)


def test_load_config_follows_base_and_refuses_bad_distribution_settings(tmp_path):
    (tmp_path / "b.yaml").write_text(f"base: {CFG_1GPU}\ngpus: 2\ndist_backend: ddp\n"
                                     "dist: {backend: nccl, find_unused_parameters: false, timeout_s: 600}\n")
    assert train.load_config(tmp_path / "b.yaml")["train"]["micro_batch"] == 8
    for text, msg in [("gpus: 3\ndist_backend: ddp", "gpus"), ("gpus: 2\ndist_backend: none", "dist_backend"),
                      ("gpus: 1\ndist_backend: ddp", "dist_backend"), ("gpus: 2\ndist_backend: zero2", "dist_backend")]:
        (tmp_path / "c.yaml").write_text(f"base: {CFG_1GPU}\n{text}\n")
        with pytest.raises(ValueError, match=msg):
            train.load_config(tmp_path / "c.yaml")


# ---------- launch and runtime ----------


def test_the_launch_command_is_torchrun_standalone_with_no_restarts():
    argv = dist.torchrun_argv(2, ["train", "--config", "x.yaml"], python="/py")
    assert argv == ["/py", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
                    "--max-restarts", "0", "--local-addr", "127.0.0.1", "-m", "t2s", "train", "--config", "x.yaml"]
    with pytest.raises(ValueError):
        dist.torchrun_argv(0, ["train"])


def test_world_reads_the_torchrun_environment(monkeypatch):
    for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(k, raising=False)
    assert dist.world() == dist.World(rank=0, local_rank=0, world_size=1)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert dist.world() == dist.World(rank=1, local_rank=1, world_size=2) and not dist.world().main


@pytest.mark.parametrize("gpus, world, visible, problem", [
    (2, 1, 2, "world size 1"), (1, 2, 2, "world size 2"), (1, 1, 2, "DataParallel"), (2, 2, 1, "visible"),
])
def test_world_problems_refuse_a_wrong_launch(gpus, world, visible, problem):
    cfg = {"gpus": gpus, "train": {"device": "cuda"}}
    assert any(problem in p for p in dist.world_problems(cfg, world, visible)), (gpus, world, visible)


def test_world_problems_allow_the_right_launch_and_the_cpu():
    assert dist.world_problems({"gpus": 2, "train": {"device": "cuda"}}, 2, 2) == []
    assert dist.world_problems({"gpus": 1, "train": {"device": "cuda"}}, 1, 1) == []
    assert dist.world_problems({"gpus": 2, "train": {"device": "cpu"}}, 2, 0) == []


def test_each_rank_binds_its_own_device():
    assert dist.device_for(0, cuda=True) == "cuda:0" and dist.device_for(1, cuda=True) == "cuda:1"
    assert dist.device_for(1, cuda=False) == "cpu"


def test_train_refuses_a_1gpu_config_with_two_visible_gpus_before_loading_a_model(monkeypatch, tmp_path):
    import torch

    cfg = train.load_config(CFG_1GPU)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(train, "build_base", lambda c: (_ for _ in ()).throw(AssertionError("model loaded")))
    with pytest.raises(dist.WorldMismatch, match="DataParallel"):
        train.train(cfg, types.SimpleNamespace(splits={"train": []}, data_hash="x"), tmp_path, None)


class DistributedDataParallel:  # stand-ins named like the real wrappers
    pass


class FSDPModule:
    pass


class FSDPPeftModelForCausalLM(FSDPModule):
    pass


class FullyShardedDataParallel:
    pass


class PeftModelForCausalLM:
    pass


@pytest.mark.parametrize("backend, wrapped, ok", [
    ("ddp", DistributedDataParallel(), True), ("ddp", PeftModelForCausalLM(), False),
    ("ddp", FSDPPeftModelForCausalLM(), False), ("fsdp", FSDPPeftModelForCausalLM(), True),
    ("fsdp", FullyShardedDataParallel(), True), ("fsdp", DistributedDataParallel(), False),
    ("none", PeftModelForCausalLM(), True), ("none", DistributedDataParallel(), False),
])
def test_the_wrapper_must_be_the_strategy_s(backend, wrapped, ok):
    """On this CPU the Trainer ran DDP for an FSDP config without a word (2026-12-09): only this check catches it."""
    assert (dist.wrapper_problem(backend, wrapped) is None) is ok
    assert dist.wrapper_kind(wrapped) in ("ddp", "fsdp", "none")


# ---------- GPU sampling per rank ----------


def test_each_rank_queries_its_own_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert gpu.smi_args(0)[0] == "--id=0" and gpu.smi_args(1)[0] == "--id=1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,2")
    assert gpu.smi_args(1)[0] == "--id=2"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert gpu.smi_args(1)[0] == "--id=1"
    assert gpu.smi_args()[0] == "--id=0", "N2.1's call keeps its meaning"


def test_rows_from_every_rank_are_written_in_ibench_columns(tmp_path):
    rows = [{"t_s": 0.0, "gpu_idx": 0, "util_pct": 1.0, "mem_used_mb": 2.0, "power_w": 3.0},
            {"t_s": 0.0, "gpu_idx": 1, "util_pct": None, "mem_used_mb": 2.0, "power_w": 3.0}]
    assert gpu.write_rows(tmp_path / "g.jsonl", rows, run_id="r") == 2
    got = [json.loads(ln) for ln in (tmp_path / "g.jsonl").read_text().splitlines()]
    assert [list(r) for r in got] == [list(gpu.COLUMNS)] * 2 and {r["gpu_idx"] for r in got} == {0, 1}


# ---------- dist-check sizes ----------

QWEN_15B = {"hidden_size": 1536, "intermediate_size": 8960, "num_hidden_layers": 28, "num_attention_heads": 12,
            "num_key_value_heads": 2}


def test_the_lora_size_dist_check_all_reduces_is_the_trained_adapter_s():
    lora = train.load_config(CFG_1GPU)["lora"]
    n = dist.lora_param_count(QWEN_15B, lora)
    assert n == 18_464_768
    size_mb = json.loads((ROOT / "results" / "n21" / "runs" / "run-a" / "train_summary.json").read_text())[
        "adapter_size_mb"]
    file_bytes = size_mb * 2**20
    assert n * 4 <= file_bytes <= n * 4 + 2**20, "fp32 LoRA weights plus a safetensors header"


def test_the_tiny_lora_size_matches_peft(tmp_path):
    import torch
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, Qwen2Config

    lora = {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                                                                    "gate_proj", "up_proj", "down_proj"]}
    m = train.PEFT_CHECK_MODEL
    model = AutoModelForCausalLM.from_config(Qwen2Config(**m), dtype=torch.float32)
    model = get_peft_model(model, train.lora_config({"lora": lora}))
    real = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert dist.lora_param_count(m, lora) == real


def test_the_launch_needs_no_shell_and_uses_this_python():
    argv = dist.torchrun_argv(2, ["dist-check"])
    assert argv[0] == sys.executable


def test_an_unknown_fsdp_setting_is_refused_not_dropped():
    _, _, fsdp = _cfgs()
    fsdp["dist"]["fsdp"]["cpu_offload"] = True
    with pytest.raises(ValueError, match="cpu_offload"):
        dist.dist_training_kwargs(fsdp)


def _tiny(tmp_path, real, **over):
    import n31_helpers

    tmp_path.mkdir(parents=True, exist_ok=True)
    return train.load_config(n31_helpers.tiny_config(tmp_path, real, "tiny.yaml", **over)), \
        __import__("t2s.data", fromlist=["read_prepared"]).read_prepared(n31_helpers.prepared(tmp_path))


def test_only_rank_0_writes_the_registry(monkeypatch, tmp_path):
    from t2s.registry import Registry

    cfg, prepared = _tiny(tmp_path, CFG_1GPU)
    monkeypatch.setattr(train, "build_base", lambda c: (_ for _ in ()).throw(AssertionError("model loaded")))
    with pytest.raises(ValueError, match="only rank 0"):
        train.train(cfg, prepared, tmp_path / "o", None)  # rank 0 without the registry
    ddp, _ = _tiny(tmp_path / "b", CFG_DDP)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    with Registry(tmp_path / "r.sqlite") as reg, pytest.raises(ValueError, match="only rank 0"):
        train.train(ddp, prepared, tmp_path / "o", reg)  # rank 1 with one


def test_train_refuses_more_than_one_epoch_on_two_ranks_before_training(monkeypatch, tmp_path):
    from t2s.registry import Registry

    ddp, prepared = _tiny(tmp_path, CFG_DDP, max_steps=1000)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    import transformers

    monkeypatch.setattr(transformers, "Trainer", None)  # never reached
    with Registry(tmp_path / "r.sqlite") as reg, pytest.raises(dist.WorldMismatch, match="one epoch"):
        train.train(ddp, prepared, tmp_path / "o", reg)


def test_train_stops_when_the_trainer_wrapped_another_strategy(monkeypatch, tmp_path):
    """The check runs on the model the Trainer really wrapped, at the start of training."""
    from t2s.registry import Registry

    cfg, prepared = _tiny(tmp_path, CFG_1GPU)
    seen = []

    def wrong(backend, model):
        seen.append((backend, type(model).__name__))
        return "wrapped as something else"

    monkeypatch.setattr(dist, "wrapper_problem", wrong)
    with Registry(tmp_path / "r.sqlite") as reg, pytest.raises(dist.WorldMismatch, match="something else"):
        train.train(cfg, prepared, tmp_path / "o", reg)
    assert seen and seen[0][0] == "none" and "Peft" in seen[0][1]
