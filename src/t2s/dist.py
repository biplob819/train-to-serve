"""Multi-process training plumbing (N3.1): the launch, the world, the checks a 2-GPU run makes before and after the
Trainer wraps the model, the DDP and FSDP arguments, the comparability rule for a 1-GPU and a 2-GPU config, and
gathering per-rank records to rank 0.

- Launch: `t2s launch --nproc N -- <t2s command>` runs torchrun standalone with no restarts, so a guard that raises
  on one rank ends the run on every rank (torchrun stops the other workers). On the CPU it runs gloo processes.
- Every DDP setting the run records is set explicitly (L-9): `find_unused_parameters` (the Trainer turns it on for a
  PeftModel), the backend and the process-group timeout.
- FSDP is FSDP2 FULL_SHARD with activation checkpointing in `fsdp_config` (transformers warns that the Trainer's own
  gradient checkpointing adds an all-gather under FSDP). Only the GPU can run it: on this CPU the Trainer silently ran
  DDP for an FSDP config, which is why `wrapper_problem` checks what the Trainer really built.
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from dataclasses import dataclass

STRATEGIES = ("ddp", "fsdp")
# The only keys a 2-GPU config may change from its 1-GPU baseline (dotted paths). grad_accum changes so that the
# global batch stays the same; everything else is the baseline's.
DIST_KEYS = ("gpus", "dist_backend", "dist", "prereg_amendment", "train.grad_accum")
FSDP_CONFIG_KEYS = ("version", "reshard_after_forward", "transformer_layer_cls_to_wrap", "activation_checkpointing")
LAUNCH_ADDR = "127.0.0.1"  # single node: the rendezvous stays on loopback (also what makes gloo work on macOS)


class WorldMismatch(RuntimeError):
    """The process world, or the visible GPUs, are not what the config asks for."""


@dataclass(frozen=True)
class World:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def main(self) -> bool:
        return self.rank == 0


def world() -> World:
    """This process's place in a torchrun launch (one process when not launched)."""
    return World(rank=int(os.environ.get("RANK", "0")), local_rank=int(os.environ.get("LOCAL_RANK", "0")),
                 world_size=int(os.environ.get("WORLD_SIZE", "1")))


def torchrun_argv(nproc: int, t2s_args: list[str], python: str | None = None) -> list[str]:
    if int(nproc) < 1:
        raise ValueError(f"--nproc must be at least 1, got {nproc}")
    return [python or sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(int(nproc)),
            "--max-restarts", "0", "--local-addr", LAUNCH_ADDR, "-m", "t2s", *t2s_args]


def launch(nproc: int, t2s_args: list[str]) -> int:
    """Run a t2s command in `nproc` processes and return torchrun's exit code (non-zero if any worker failed)."""
    if t2s_args and t2s_args[0] == "--":
        t2s_args = t2s_args[1:]
    if not t2s_args:
        raise ValueError("t2s launch needs a t2s command after --")
    if t2s_args[0] == "launch":
        raise ValueError("t2s launch cannot launch itself")
    env = {**os.environ}
    env.setdefault("MASTER_ADDR", LAUNCH_ADDR)
    return subprocess.run(torchrun_argv(nproc, t2s_args), env=env, check=False).returncode


def device_for(local_rank: int, cuda: bool) -> str:
    """Each rank binds its own GPU before the model moves, so two ranks never share device 0."""
    return f"cuda:{int(local_rank)}" if cuda else "cpu"


def world_problems(cfg: dict, world_size: int, visible_cuda: int) -> list[str]:
    """Why this launch is not the run the config describes. `visible_cuda` is torch.cuda.device_count() (0 on the
    CPU)."""
    gpus = int(cfg["gpus"])
    problems = []
    if world_size != gpus:
        problems.append(f"the config asks for {gpus} GPU(s) but this is a world size {world_size} launch "
                        f"(2 GPUs: t2s launch --nproc 2 -- train ...; 1 GPU: t2s train)")
    on_cuda = cfg["train"].get("device") != "cpu" and visible_cuda > 0
    if on_cuda and world_size == 1 and visible_cuda > 1:
        problems.append(f"{visible_cuda} GPUs are visible to a 1-process run: the HF Trainer would wrap DataParallel "
                        "over them (set CUDA_VISIBLE_DEVICES=0)")
    if cfg["train"].get("device") == "cuda" and world_size > 1 and visible_cuda < world_size:
        problems.append(f"{world_size} processes but only {visible_cuda} visible GPU(s)")
    return problems


def check_world(cfg: dict, world_size: int, visible_cuda: int) -> None:
    problems = world_problems(cfg, world_size, visible_cuda)
    if problems:
        raise WorldMismatch("; ".join(problems))


def wrapper_kind(model) -> str:
    """What the Trainer wrapped the model in, by class (no import of FSDP needed on a CPU)."""
    names = {c.__name__ for c in type(model).__mro__}
    if "DistributedDataParallel" in names:
        return "ddp"
    if "FSDPModule" in names or "FullyShardedDataParallel" in names:
        return "fsdp"
    return "none"


def wrapper_problem(dist_backend: str, model) -> str | None:
    got = wrapper_kind(model)
    want = dist_backend if dist_backend in STRATEGIES else "none"
    if got != want:
        return (f"the Trainer wrapped the model as {type(model).__name__} ({got}), but the config asks for {want}: "
                "refusing to measure another strategy than the one recorded")
    return None


def global_batch(cfg: dict, world_size: int | None = None) -> int:
    t = cfg["train"]
    return int(t["micro_batch"]) * int(t["grad_accum"]) * int(world_size if world_size is not None else cfg["gpus"])


def epoch_problem(cfg: dict, n_examples: int) -> str | None:
    """Past one epoch, accelerate pads the last shard (even_batches) and the ranks see other examples than one GPU
    would: the comparison is only like for like inside an epoch."""
    need = int(cfg["train"]["max_steps"]) * global_batch(cfg)
    if need > n_examples:
        return (f"{cfg['train']['max_steps']} steps x global batch {global_batch(cfg)} = {need} examples is more than "
                f"one epoch ({n_examples}): past an epoch the ranks' shards are padded and the runs differ")
    return None


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def comparable_problems(one: dict, two: dict, allowed: tuple[str, ...] = DIST_KEYS,
                        names: tuple[str, str] | None = None) -> list[str]:
    """Two configs describe the same training only if they differ in `allowed` alone (dotted paths) and keep the same
    global batch. N3.1: a 1-GPU and a multi-GPU config, DIST_KEYS. N4.1: LoRA and QLoRA, `methods.METHOD_KEYS`,
    with `names` for the two sides in the messages."""
    a, b = _flat(one), _flat(two)
    allowed = tuple(allowed)
    first, second = names if names else ("on 1 GPU", f"on {two.get('gpus')}")
    problems = []
    for key in sorted(set(a) | set(b)):
        if any(key == k or key.startswith(k + ".") for k in allowed):
            continue
        if a.get(key, "<absent>") != b.get(key, "<absent>"):
            problems.append(f"{key}: {a.get(key, '<absent>')!r} {first}, {b.get(key, '<absent>')!r} "
                            f"{second} (only {', '.join(allowed)} may differ)")
    if global_batch(one) != global_batch(two):
        problems.append(f"global batch {global_batch(one)} on {one['gpus']} GPU(s), {global_batch(two)} on "
                        f"{two['gpus']}: micro-batch x accumulation x GPUs must be the same")
    return problems


def dist_training_kwargs(cfg: dict) -> dict:
    """TrainingArguments for the distribution strategy (empty on one GPU)."""
    backend = cfg.get("dist_backend", "none")
    if backend not in STRATEGIES:
        return {}
    d = cfg["dist"]
    out = {"ddp_backend": d["backend"], "ddp_timeout": int(d["timeout_s"])}
    if backend == "ddp":
        out["ddp_find_unused_parameters"] = bool(d["find_unused_parameters"])
        return out
    f = d["fsdp"]
    unknown = set(f) - set(FSDP_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"dist.fsdp: unknown keys {sorted(unknown)}")
    out["fsdp"] = "full_shard auto_wrap"
    out["fsdp_config"] = {k: copy.deepcopy(f[k]) for k in FSDP_CONFIG_KEYS}
    out["gradient_checkpointing"] = False  # activation checkpointing in fsdp_config instead
    return out


def lora_param_count(model_config: dict, lora: dict) -> int:
    """The LoRA weights of a Qwen2 model: r x (in + out) per targeted projection per layer."""
    hidden, inter = int(model_config["hidden_size"]), int(model_config["intermediate_size"])
    heads, kv = int(model_config["num_attention_heads"]), int(model_config["num_key_value_heads"])
    head_dim = int(model_config.get("head_dim") or hidden // heads)
    shapes = {"q_proj": (hidden, heads * head_dim), "k_proj": (hidden, kv * head_dim), "v_proj": (hidden, kv * head_dim),
              "o_proj": (heads * head_dim, hidden), "gate_proj": (hidden, inter), "up_proj": (hidden, inter),
              "down_proj": (inter, hidden)}
    r = int(lora["r"])
    per_layer = sum(r * (shapes[t][0] + shapes[t][1]) for t in lora["target_modules"])
    return per_layer * int(model_config["num_hidden_layers"])


def initialized() -> bool:
    try:
        import torch.distributed as td
    except ImportError:  # pragma: no cover
        return False
    return td.is_available() and td.is_initialized()


def gather(obj) -> list:
    """Every rank's `obj`, in rank order (all ranks must call it). One process: [obj]."""
    if not initialized():
        return [obj]
    import torch.distributed as td

    out = [None] * td.get_world_size()
    td.all_gather_object(out, obj)
    return out


def finish() -> None:
    """Tear the process group down at the end of a launched command (no warning, no hang at exit)."""
    if initialized():
        import torch.distributed as td

        td.barrier()
        td.destroy_process_group()
