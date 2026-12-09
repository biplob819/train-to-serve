"""`t2s launch --nproc 2 -- dist-check` (N3.1): a few minutes before any 2-GPU training, on the run's own path.

1. The run's strategy through `t2s.train.train` on a tiny local model for 2 steps: the world check, each rank on its
   own device, the Trainer's wrapper (it must be the config's strategy), the gather to rank 0 and the adapter save.
   Afterwards every rank's LoRA weights must be bit-identical (DDP keeps the replicas in step).
2. An all-reduce (sum) of a float32 tensor with the run's LoRA size, on the run's process group: the result must be
   exact, and its median time over 10 calls (after 3 warm-up calls) bounds the efficiency the gradient sync allows.
3. What NCCL reports: its version, peer-to-peer access between the two GPUs, and every NCCL_* variable set.

Nothing is downloaded but the run's config.json (for the LoRA size of a Hub model). The tiny run's adapter and
registry go to a temp folder, never into results (weights are never bundled).
"""

from __future__ import annotations

import copy
import hashlib
import os
import statistics
import tempfile
import time
from pathlib import Path

from t2s import data, dist, train
from t2s.registry import Registry

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "gretel_sample"
TINY = {"kind": "tiny", "name": "tiny-qwen2-dist-check", "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "dtype": "float32",
        "revision": None, "attn_implementation": "sdpa"}
CHECK_STEPS = 2
# The dist-check's own process-group timeout: a hung NCCL collective fails with NCCL's message in 2 minutes, well
# inside the notebook's 10-minute dist-check budget (the run's 600 s would equal the budget, and the budget kill
# would hide the message).
CHECK_TIMEOUT_S = 120
WARMUP, TIMED = 3, 10


def tiny_config(cfg: dict) -> dict:
    """The run's config with the tiny model and 2 short steps; strategy, backend, fp16 and LoRA targets kept."""
    c = copy.deepcopy(cfg)
    c["simulated"] = True
    c["model"] = dict(TINY)
    c["train"].update({"max_steps": CHECK_STEPS, "micro_batch": 2, "grad_accum": 1,
                       "memory_probe": False, "save_steps": None, "probe_from": 0, "probe_steps": 1,
                       "recheck_step": None, "time_budget_s": None, "warmup_steps": 0})
    c["lora"]["dropout"] = 0.0
    c.setdefault("eval", {})["max_new_tokens"] = 8
    if "dist" in c:
        c["dist"]["timeout_s"] = CHECK_TIMEOUT_S
    return c


def _rows() -> data.Prepared:
    """The repo's fixture rows, twice (new ids): enough for 2 steps of a global batch of 4 in one epoch."""
    raw = data.load_local(FIXTURE)
    train_rows = [*raw["train"], *({**r, "id": int(r["id"]) + 1000} for r in raw["train"])]
    return data.prepare({**raw, "train": train_rows}, seed=0, val_size=3, source="local:dist-check")


def model_config(cfg: dict) -> dict:
    m = cfg["model"]
    if m["kind"] == "tiny":
        return m
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(m["name"], revision=m.get("revision")).to_dict()


def _lora_digest(model) -> str:
    """sha256 over every trainable weight, in name order (a sharded FSDP weight is gathered first)."""
    import torch

    h = hashlib.sha256()
    for name, p in sorted((n, p) for n, p in model.named_parameters() if p.requires_grad):
        t = p.full_tensor() if hasattr(p, "full_tensor") else p
        h.update(name.encode())
        h.update(t.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def _allreduce(elems: int, device: str, cuda: bool) -> dict:
    import torch
    import torch.distributed as td

    n = td.get_world_size()
    x = torch.empty(elems, dtype=torch.float32, device=device)
    times = []
    sum_ok = True
    want = n * (n + 1) / 2
    for i in range(WARMUP + TIMED):
        x.fill_(float(td.get_rank() + 1))
        td.barrier()
        if cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        td.all_reduce(x)
        if cuda:
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        if i >= WARMUP:
            times.append(dt)
        sum_ok = sum_ok and bool(torch.all(x == want))
    # every rank must agree on the result; rank 0's clock is the one reported
    ok = dist.gather(sum_ok)
    nbytes = elems * 4
    med = statistics.median(times)
    return {"elems": elems, "bytes": nbytes, "dtype": "float32", "warmup": WARMUP, "timed": TIMED,
            "median_s": med, "min_s": min(times), "max_s": max(times), "sum_ok": all(ok),
            "bus_bandwidth_gb_s": nbytes * 2 * (n - 1) / n / med / 1e9 if med > 0 else None}


def run(cfg: dict, work: Path | None = None) -> dict:
    """The report every rank computes; rank 0 writes it."""
    import torch
    import torch.distributed as td

    w = dist.world()
    cuda = torch.cuda.is_available() and cfg["train"].get("device", "auto") != "cpu"
    dist.check_world(cfg, w.world_size, torch.cuda.device_count() if cuda else 0)
    device = dist.device_for(w.local_rank, cuda)
    work = Path(work) if work else Path(tempfile.gettempdir()) / f"t2s-dist-check-{os.getppid()}"
    tiny = tiny_config(cfg)
    problems: list[str] = []
    # The model's config may come from the Hub: fetched here, before train.train starts the process group, a slow
    # fetch on one rank never holds the other inside a collective (pre-run review minor 5).
    lora_params = dist.lora_param_count(model_config(cfg), cfg["lora"])

    reg = Registry(work / "registry.sqlite") if w.main else None
    try:
        res = train.train(tiny, _rows(), work / "run", reg)
    finally:
        if reg is not None:
            reg.close()
    digests = dist.gather(_lora_digest(res.model))
    in_sync = len(set(digests)) == 1
    if not in_sync:
        problems.append("the ranks' LoRA weights differ after 2 steps: the gradients were not synchronised")
    steps = res.summary["steps"] if w.main else None
    wrapper = res.summary["wrapper"] if w.main else None
    if w.main and steps != CHECK_STEPS:
        problems.append(f"the tiny run trained {steps} steps, expected {CHECK_STEPS}")

    allreduce = _allreduce(lora_params, device, cuda)
    if not allreduce["sum_ok"]:
        problems.append("all-reduce (sum) gave a wrong result on at least one rank")

    me = {"rank": w.rank, "local_rank": w.local_rank, "device": device,
          "gpu_name": torch.cuda.get_device_name(w.local_rank) if cuda else "cpu",
          "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    ranks = dist.gather(me)
    p2p = None
    if cuda and torch.cuda.device_count() > 1:
        p2p = bool(torch.cuda.can_device_access_peer(0, 1))
    nccl_version = None
    if cuda:
        try:
            v = torch.cuda.nccl.version()
            nccl_version = ".".join(str(x) for x in v) if isinstance(v, tuple) else str(v)
        except (AttributeError, RuntimeError):
            nccl_version = None
    return {
        "ok": not problems, "problems": problems, "world_size": w.world_size, "backend": td.get_backend(),
        "strategy": cfg["dist_backend"], "lora_params": lora_params, "allreduce": allreduce,
        "train": {"wrapper": wrapper, "lora_in_sync": in_sync, "steps": steps, "lora_sha256": digests},
        "ranks": ranks, "nccl_version": nccl_version, "p2p": p2p,
        "nccl_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")},
        "simulated": cfg["simulated"], "model": cfg["model"]["name"], "versions": train._versions(),
    }
