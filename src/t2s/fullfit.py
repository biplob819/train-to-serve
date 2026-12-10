"""N4.1, the owner's OD-1 (b) (D-18): does a full fine-tune of Qwen2.5-0.5B-Instruct fit on one T4? (design: D-19)

`t2s full-fit` loads the probe config's model for full training (fp32 weights, every weight trainable, the train
block's gradient checkpointing), takes the longest training micro-batch (the memory probe's choice), and runs one
forward pass in fp16 autocast, one backward pass and one AdamW step, so the optimizer's two states per weight are
allocated as at a real first step. Two answers (the owner's D-20): `fwd_bwd_fits`, forward and backward finished
without a CUDA out-of-memory error, and `step_fits`, the first optimizer step did too (false when it was never
reached); `fits` is `step_fits`. An
out-of-memory error at any stage is a result (`fits: false`, with the stage), not a failure; any other error raises.
Reported, not judged. Nothing is saved; the model is discarded.

There is no grad scaler: a scaler skips the optimizer step on an fp16 overflow, and then the state would never be
allocated. The weights the step changes are thrown away.

`load_config` is the probe's own loader: `t2s.train.load_config` refuses `method: full`, so no full fine-tune can be
trained by mistake.
"""

from __future__ import annotations

import time
from pathlib import Path

from t2s import train

STAGES = ("load", "forward", "backward", "optimizer step")
FULL_KEYS = ("optimizer", "fused")
OPTIMIZERS = ("adamw",)
REPORT_KEYS = ("ok", "problems", "fits", "fwd_bwd_fits", "step_fits", "oom_stage", "error", "simulated", "cuda", "gpu_name", "device_total_mb",
               "model", "model_revision", "dtype", "params", "trainable_params", "trainable_tensors", "batch",
               "seq_len_max", "batch_tokens", "peak_mem_alloc_mb_fwd_bwd", "peak_mem_alloc_mb_step",
               "peak_mem_alloc_mb_at_oom", "peak_mem_reserved_mb", "optimizer", "fused", "lr", "optimizer_states",
               "gradient_checkpointing", "fp16", "loss", "judged", "wall_s", "versions")
ERROR_CHARS = 500


def load_config(path: Path) -> dict:
    """The probe config merged over its `base:` (N2.1's train config), with every probe key checked."""
    path = Path(path)
    cfg = train._read_config(path)
    if not isinstance(cfg.get("simulated"), bool):
        raise TypeError(f"{path}: `simulated` must be set to true or false explicitly")
    if cfg.get("method") != "full":
        raise ValueError(f"{path}: the probe config is method full, got {cfg.get('method')!r}")
    if cfg.get("lora") is not None:
        raise ValueError(f"{path}: a full fine-tune has no `lora` block (set `lora: null` over the base)")
    if "quant" in cfg:
        raise ValueError(f"{path}: a full fine-tune has no `quant` block")
    if int(cfg.get("gpus", 0)) != 1:
        raise ValueError(f"{path}: the probe runs on 1 GPU, got gpus {cfg.get('gpus')!r}")
    if cfg.get("dist_backend") != "none":
        raise ValueError(f"{path}: dist_backend must be none, got {cfg.get('dist_backend')!r}")
    if cfg["model"].get("dtype") != "float32":
        raise ValueError(f"{path}: model.dtype must be float32 (fp32 master weights under fp16 mixed precision), "
                         f"got {cfg['model'].get('dtype')!r}")
    full = cfg.get("full")
    if not isinstance(full, dict):
        raise TypeError(f"{path}: the probe needs a `full` block with {list(FULL_KEYS)}")
    missing = [k for k in FULL_KEYS if k not in full]
    if missing:
        raise ValueError(f"{path}: the `full` block must set {missing} explicitly")
    unknown = sorted(set(full) - set(FULL_KEYS))
    if unknown:
        raise ValueError(f"{path}: unknown `full` keys {unknown}")
    if full["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"{path}: full.optimizer must be one of {OPTIMIZERS}, got {full['optimizer']!r}")
    if not isinstance(full["fused"], bool):
        raise TypeError(f"{path}: full.fused must be true or false, got {full['fused']!r}")
    return cfg


def _optimizer(params: list, cfg: dict):
    import torch

    return torch.optim.AdamW(params, lr=float(cfg["train"]["lr"]), fused=bool(cfg["full"]["fused"]))


def _forward(model, batch: dict, fp16: bool, device):
    import torch

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
        return model(**batch).loss


def _backward(loss) -> None:
    loss.backward()


def _step(opt) -> None:
    opt.step()


def _mb(n: int) -> float:
    return n / 2**20


def probe(cfg: dict, prepared) -> dict:
    """The report (REPORT_KEYS). A measured probe without CUDA loads nothing."""
    import torch

    start = time.monotonic()
    t = cfg["train"]
    cuda = torch.cuda.is_available() and t.get("device", "auto") != "cpu"
    rep: dict = dict.fromkeys(REPORT_KEYS)
    rep.update({"ok": False, "problems": [], "simulated": cfg["simulated"], "cuda": cuda, "judged": False,
                "model": cfg["model"]["name"], "model_revision": cfg["model"].get("revision"),
                "dtype": cfg["model"]["dtype"], "optimizer": cfg["full"]["optimizer"],
                "fused": cfg["full"]["fused"], "lr": float(t["lr"]), "fp16": bool(t.get("fp16")),
                "versions": {k: train._version(k) for k in ("torch", "transformers")}})
    if not cuda and cfg["simulated"] is False:
        rep["problems"].append("CUDA is not available: a measured probe runs on the T4")
        rep["wall_s"] = round(time.monotonic() - start, 2)
        return rep
    if cuda:
        rep["gpu_name"] = torch.cuda.get_device_name()
        rep["device_total_mb"] = _mb(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    peak = (lambda: _mb(torch.cuda.max_memory_allocated())) if cuda else (lambda: None)
    model = opt = loss = None
    stage = "load"
    try:
        base, tok = train.build_base(cfg)
        for p in base.parameters():
            p.requires_grad_(True)
        if t.get("gradient_checkpointing"):
            base.config.use_cache = False
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        rep["gradient_checkpointing"] = bool(getattr(base, "is_gradient_checkpointing", False))  # what the model has
        model = base.to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        rep["params"] = sum(p.numel() for p in model.parameters())
        rep["trainable_params"] = sum(p.numel() for p in params)
        rep["trainable_tensors"] = len(params)
        examples = train.build_examples(prepared.splits["train"], tok, cfg["prompt_template"], int(t["seq_len"]))
        batch = train.Collator(tok.pad_token_id)(train.longest_micro_batch(examples, int(t["micro_batch"])))
        batch = {k: v.to(device) for k, v in batch.items()}
        rep["batch"], rep["seq_len_max"] = (int(n) for n in batch["input_ids"].shape)
        rep["batch_tokens"] = rep["batch"] * rep["seq_len_max"]
        model.train()
        stage = "forward"
        loss = _forward(model, batch, rep["fp16"], device)
        rep["loss"] = float(loss.detach())
        if not bool(torch.isfinite(loss.detach()).all()):
            rep["problems"].append(f"the loss is {rep['loss']}, not finite")
        stage = "backward"
        _backward(loss)
        rep["peak_mem_alloc_mb_fwd_bwd"] = peak()
        rep["fwd_bwd_fits"] = True
        stage = "optimizer step"
        opt = _optimizer(params, cfg)
        _step(opt)
        rep["peak_mem_alloc_mb_step"] = peak()
        rep["optimizer_states"] = sum(1 for p in params if opt.state.get(p))
        if rep["optimizer_states"] != rep["trainable_tensors"]:
            rep["problems"].append(f"the optimizer state is allocated for {rep['optimizer_states']} of "
                                   f"{rep['trainable_tensors']} weights after the step")
        rep["step_fits"] = rep["fits"] = None if rep["problems"] else True
    except torch.cuda.OutOfMemoryError as exc:
        rep.update({"fits": False, "step_fits": False, "fwd_bwd_fits": stage == "optimizer step", "oom_stage": stage,
                    "error": str(exc)[:ERROR_CHARS], "peak_mem_alloc_mb_at_oom": peak()})
    finally:
        if cuda:
            rep["peak_mem_reserved_mb"] = _mb(torch.cuda.max_memory_reserved())
        del model, opt, loss
        if cuda:
            torch.cuda.empty_cache()
    rep["ok"] = not rep["problems"]
    rep["wall_s"] = round(time.monotonic() - start, 2)
    return rep
