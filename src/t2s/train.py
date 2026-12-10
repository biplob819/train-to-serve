"""LoRA training with the HF Trainer; metrics stream into the run registry.

Methods `lora` and, N4.1, `qlora` (the same LoRA on a base loaded in 4-bit by bitsandbytes, 1 GPU only), 1 device. The smoke config (`model.kind: tiny`) builds a tiny, randomly initialised Qwen2-architecture
causal LM and a byte tokenizer locally, so the CPU smoke needs no download. `model.kind: hf` loads a Hub model at a
pinned revision (N2.1: Qwen2.5-1.5B-Instruct on a T4) with its dtype and attention implementation set explicitly.

N2.1 on a T4: frozen float16 base, LoRA weights in float32 (fp16 mixed precision's grad scaler refuses float16
gradients), sdpa attention (no FlashAttention-2 on sm75), non-reentrant gradient checkpointing, seeded before the
LoRA init. Guards stop a run on a non-finite loss (the memory probe's included, before step 1), or when the run,
projected from the probe steps (warm-up left out) and again at a later step, would overrun its time budget.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from t2s.data import Prepared
from t2s.registry import AdapterRecord, Registry, RunRecord

ROOT = Path(__file__).resolve().parents[2]
IGNORE = -100
METHODS = ("lora", "qlora")  # N4.1: a full fine-tune is not built (spec.md, OD-1)
# N4.1: the BitsAndBytesConfig arguments, every one explicit in the config (L-9), and peft's k-bit preparation.
QUANT_BNB_KEYS = ("load_in_4bit", "bnb_4bit_quant_type", "bnb_4bit_use_double_quant", "bnb_4bit_compute_dtype")
QUANT_KEYS = (*QUANT_BNB_KEYS, "prepare_kbit_training")
QUANT_TYPES = ("nf4", "fp4")
COMPUTE_DTYPES = ("float16", "float32", "bfloat16")


# ---------- config ----------


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _read_config(path: Path, depth: int = 0) -> dict:
    """A train config with its `base:` (another train config, N3.1) or its `task:` merged under it."""
    if depth > 3:
        raise ValueError(f"{path}: `base:` nests too deep")
    cfg = yaml.safe_load(Path(path).read_text())
    base_ref = cfg.pop("base", None)
    task_ref = cfg.pop("task", None)
    if base_ref and task_ref:
        raise ValueError(f"{path}: set `base:` or `task:`, not both (the base names its task)")
    if base_ref:
        return _merge(_read_config(Path(path).parent / base_ref, depth + 1), cfg)
    if task_ref:
        return _merge(yaml.safe_load((Path(path).parent / task_ref).read_text()), cfg)
    return cfg


def load_config(path: Path) -> dict:
    """A train config merged over the task config it names (`task:`, relative to the train config), or over the
    train config it names as `base:` (N3.1: a 2-GPU config is its 1-GPU baseline plus the keys that must differ)."""
    from t2s.dist import STRATEGIES

    path = Path(path)
    cfg = _read_config(path)
    if not isinstance(cfg.get("simulated"), bool):
        raise TypeError(f"{path}: `simulated` must be set to true or false explicitly")
    if cfg.get("method") not in METHODS:
        raise ValueError(f"{path}: method must be one of {METHODS}, got {cfg.get('method')!r} (a full fine-tune is "
                         "not built)")
    _check_quant(path, cfg)
    gpus = int(cfg.get("gpus", 0))
    if gpus not in (1, 2):
        raise ValueError(f"{path}: gpus must be 1 or 2 (single node, Kaggle's 2x T4), got {cfg.get('gpus')!r}")
    backend = cfg.get("dist_backend")
    if gpus == 1 and backend != "none":
        raise ValueError(f"{path}: dist_backend must be none on 1 GPU, got {backend!r}")
    if gpus == 2 and backend not in STRATEGIES:
        raise ValueError(f"{path}: dist_backend must be one of {STRATEGIES} on 2 GPUs, got {backend!r}")
    return cfg


def _check_quant(path: Path, cfg: dict) -> None:
    """A qlora config carries a `quant` block with every key set explicitly; a lora config carries none."""
    quant = cfg.get("quant")
    if cfg["method"] == "lora":
        if quant is not None:
            raise ValueError(f"{path}: a lora config has no `quant` block (that is method qlora)")
        return
    if not isinstance(quant, dict):
        raise TypeError(f"{path}: method qlora needs a `quant` block with {list(QUANT_KEYS)}")
    missing = [k for k in QUANT_KEYS if k not in quant]
    if missing:
        raise ValueError(f"{path}: the `quant` block must set {missing} explicitly")
    unknown = sorted(set(quant) - set(QUANT_KEYS))
    if unknown:
        raise ValueError(f"{path}: unknown `quant` keys {unknown}")
    if quant["load_in_4bit"] is not True:
        raise ValueError(f"{path}: quant.load_in_4bit must be true for method qlora, got {quant['load_in_4bit']!r}")
    if quant["bnb_4bit_quant_type"] not in QUANT_TYPES:
        raise ValueError(f"{path}: quant.bnb_4bit_quant_type must be one of {QUANT_TYPES}, got "
                         f"{quant['bnb_4bit_quant_type']!r}")
    if quant["bnb_4bit_compute_dtype"] not in COMPUTE_DTYPES:
        raise ValueError(f"{path}: quant.bnb_4bit_compute_dtype must be one of {COMPUTE_DTYPES}, got "
                         f"{quant['bnb_4bit_compute_dtype']!r}")
    for key in ("bnb_4bit_use_double_quant", "prepare_kbit_training"):
        if not isinstance(quant[key], bool):
            raise TypeError(f"{path}: quant.{key} must be true or false, got {quant[key]!r}")
    if int(cfg.get("gpus", 0)) != 1:
        raise ValueError(f"{path}: method qlora runs on 1 GPU only in N4.1, got gpus {cfg.get('gpus')!r}")


def quantization_kwargs(cfg: dict) -> dict | None:
    """The BitsAndBytesConfig arguments of a qlora config, as the config writes them (None for lora)."""
    if cfg.get("method") != "qlora":
        return None
    return {k: cfg["quant"][k] for k in QUANT_BNB_KEYS}


def bnb_config(cfg: dict):
    import torch
    from transformers import BitsAndBytesConfig

    kw = quantization_kwargs(cfg)
    return BitsAndBytesConfig(**{**kw, "bnb_4bit_compute_dtype": getattr(torch, kw["bnb_4bit_compute_dtype"])})


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def git_sha(root: Path = ROOT) -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True, text=True,
                               check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


# ---------- tokenizer and model ----------


class ByteTokenizer:
    """UTF-8 bytes as ids 0-255, then pad and eos. Needs no vocabulary file and no download."""

    pad_token_id = 256
    eos_token_id = 257
    vocab_size = 258

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            if i == self.eos_token_id:
                break
            if i < 256:
                out.append(i)
        return bytes(out).decode("utf-8", errors="replace")


    @property
    def stop_ids(self) -> list[int]:
        return [self.eos_token_id]

    def chat(self, text: str) -> str:
        raise ValueError("the byte tokenizer has no chat template")


class HFTokenizer:
    """The same small interface over a Hub tokenizer (GPU nodes). `stop_ids` are the tokenizer's eos plus every
    eos id in the model's generation_config.json (Qwen2.5-Instruct: <|im_end|> and <|endoftext|>)."""

    def __init__(self, name: str, revision: str | None = None):
        from transformers import AutoTokenizer, GenerationConfig

        self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        self.eos_token_id = self.tok.eos_token_id
        self.pad_token_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        try:
            eos = GenerationConfig.from_pretrained(name, revision=revision).eos_token_id
        except OSError:  # no generation_config.json
            eos = None
        eos = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
        self._stop = sorted({self.eos_token_id, *eos})

    @property
    def stop_ids(self) -> list[int]:
        return list(self._stop)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def chat(self, text: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True)


def build_base(cfg: dict):
    """(base model, tokenizer). The tiny model is seeded, so the same config always gives the same weights."""
    import torch
    from transformers import AutoModelForCausalLM, Qwen2Config

    m = cfg["model"]
    if m["kind"] == "tiny":
        tok = ByteTokenizer()
        torch.manual_seed(int(cfg["train"]["seed"]))
        conf = Qwen2Config(vocab_size=tok.vocab_size, hidden_size=m["hidden_size"],
                           intermediate_size=m["intermediate_size"], num_hidden_layers=m["num_hidden_layers"],
                           num_attention_heads=m["num_attention_heads"],
                           num_key_value_heads=m["num_key_value_heads"],
                           max_position_embeddings=int(cfg["train"]["seq_len"]) + int(cfg["eval"]["max_new_tokens"]),
                           tie_word_embeddings=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        extra = {"attn_implementation": m["attn_implementation"]} if m.get("attn_implementation") else {}
        model = AutoModelForCausalLM.from_config(conf, dtype=getattr(torch, m.get("dtype", "float32")), **extra)
        return model, tok
    if m["kind"] == "hf":
        for key in ("dtype", "attn_implementation"):
            if not m.get(key):
                raise ValueError(f"model.{key} must be set explicitly for a Hub model (T4: float16, sdpa)")
        # N4.1: bitsandbytes quantizes the weights as they load, onto this process's GPU (no `.to()` afterwards).
        quant = {"quantization_config": bnb_config(cfg), "device_map": {"": _quant_device()}} \
            if cfg.get("method") == "qlora" else {}
        model = AutoModelForCausalLM.from_pretrained(m["name"], revision=m.get("revision"),
                                                     dtype=getattr(torch, m["dtype"]),
                                                     attn_implementation=m["attn_implementation"], **quant)
        return model, HFTokenizer(m["name"], m.get("revision"))
    raise ValueError(f"unknown model kind {m['kind']!r}")


def _quant_device() -> int:
    """The GPU a 4-bit base loads onto (bitsandbytes' 4-bit layers need CUDA; there is no CPU fallback)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("a 4-bit bitsandbytes base needs CUDA, and CUDA is not available")
    return torch.cuda.current_device()


def _place(model, device):
    """`model.to(device)`, except for a quantized model: bitsandbytes placed it at load time, and `.to()` on it
    raises or dequantizes."""
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        return model
    return model.to(device)


def quant_facts(model) -> dict:
    """What was really loaded: the model's 4-bit flag and the number of bitsandbytes Linear4bit layers in it."""
    n = sum(1 for mod in model.modules()
            if type(mod).__name__ == "Linear4bit" and type(mod).__module__.startswith("bitsandbytes"))
    return {"quantized": bool(getattr(model, "is_loaded_in_4bit", False)), "linear4bit_modules": n}


def quant_problem(cfg: dict, facts: dict) -> str | None:
    """Why the loaded base does not match the method (None when it does). A measured qlora run needs a 4-bit base
    (a silent fallback to fp16 would measure LoRA under QLoRA's name); a lora run never has one. A simulated qlora
    run (the tiny CPU model) cannot be 4-bit and is not refused."""
    four = facts["quantized"] or facts["linear4bit_modules"] > 0
    if cfg["method"] == "qlora":
        if cfg["simulated"] or (facts["quantized"] and facts["linear4bit_modules"] > 0):
            return None
        return (f"a measured qlora run needs a 4-bit base: is_loaded_in_4bit {facts['quantized']}, "
                f"{facts['linear4bit_modules']} bitsandbytes Linear4bit layers")
    if four:
        return (f"a lora run must not have a 4-bit base: is_loaded_in_4bit {facts['quantized']}, "
                f"{facts['linear4bit_modules']} bitsandbytes Linear4bit layers")
    return None


class QuantMismatch(RuntimeError):
    """The loaded base's quantization is not the method's."""


def lora_config(cfg: dict):
    from peft import LoraConfig

    lc = cfg["lora"]
    return LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                      target_modules=list(lc["target_modules"]), task_type="CAUSAL_LM")


def prepare_model(base, cfg: dict):
    """LoRA on the base, seeded first (the LoRA A matrices are drawn at random). Trainable weights are float32 even
    on a float16 base: fp16 mixed precision's grad scaler cannot unscale float16 gradients.

    N4.1, method qlora with `quant.prepare_kbit_training`: peft's k-bit preparation first (it freezes the base, casts
    the weights that are not 4-bit to float32 and enables non-reentrant gradient checkpointing), then the same seeded
    LoRA init as method lora."""
    import peft
    import torch
    from peft import get_peft_model
    from transformers import set_seed

    if cfg.get("method") == "qlora" and cfg["quant"]["prepare_kbit_training"]:
        base = peft.prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                                    gradient_checkpointing_kwargs={"use_reentrant": False})
    set_seed(int(cfg["train"]["seed"]))
    model = get_peft_model(base, lora_config(cfg))
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    if cfg["train"].get("gradient_checkpointing") and cfg.get("dist_backend") != "fsdp":
        model.config.use_cache = False
        # Enabled here too (the Trainer enables it again), so the memory probe sees the same memory as training.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


# A tiny Qwen2-architecture model for peft_check: the module names the LoRA config targets, no download.
PEFT_CHECK_MODEL = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                    "num_attention_heads": 4, "num_key_value_heads": 2}


def _version(name: str) -> str | None:
    import importlib.metadata as md

    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def peft_check(cfg: dict) -> dict:
    """The run's own LoRA path in this environment, before any GPU time (N2.1, after Kaggle attempt 1 failed at
    train-run-a: Kaggle's torchao 0.10.0 made peft 0.21.2's get_peft_model raise for every nn.Linear it wraps).

    `prepare_model` with the run's config (LoRA rank, alpha, dropout, targets, seed, gradient checkpointing) on a tiny,
    randomly initialised Qwen2 model on the CPU, one forward and backward pass, and an adapter save. A broken peft or
    optional-dependency stack raises here (the traceback is the evidence); anything wrong with the result is listed in
    `problems`."""
    import tempfile

    import torch
    from peft.tuners.lora import LoraLayer
    from transformers import AutoModelForCausalLM, Qwen2Config

    start = time.monotonic()
    m, lc = PEFT_CHECK_MODEL, cfg["lora"]
    torch.manual_seed(int(cfg["train"]["seed"]))
    conf = Qwen2Config(**m, max_position_embeddings=64, tie_word_embeddings=True, pad_token_id=0, eos_token_id=1)
    extra = {"attn_implementation": cfg["model"]["attn_implementation"]} if cfg["model"].get("attn_implementation") else {}
    model = prepare_model(AutoModelForCausalLM.from_config(conf, dtype=torch.float32, **extra), cfg)
    problems: list[str] = []
    layers = {name: mod for name, mod in model.named_modules() if isinstance(mod, LoraLayer)}
    for target in lc["target_modules"]:
        n = sum(1 for name in layers if name.rsplit(".", 1)[-1] == target)
        if n != m["num_hidden_layers"]:
            problems.append(f"{target}: {n} LoRA layers, expected one per decoder layer ({m['num_hidden_layers']})")
    for name, mod in layers.items():
        if mod.r.get("default") != lc["r"] or not math.isclose(mod.scaling.get("default", 0.0), lc["alpha"] / lc["r"]):
            problems.append(f"{name}: rank {mod.r.get('default')} and scaling {mod.scaling.get('default')}, expected "
                            f"rank {lc['r']} and scaling {lc['alpha'] / lc['r']}")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        problems.append("no trainable parameters after get_peft_model")
    if any("lora_" not in n for n, _ in trainable):
        problems.append("weights other than LoRA's are trainable")
    if any(p.dtype != torch.float32 for _, p in trainable):
        problems.append("a trainable LoRA weight is not float32")
    model.train()
    ids = torch.randint(2, m["vocab_size"], (2, 16))
    loss = model(input_ids=ids, labels=ids, attention_mask=torch.ones_like(ids)).loss
    if not bool(torch.isfinite(loss.detach()).all()):
        problems.append(f"the loss is {float(loss.detach())}, not finite")
    elif trainable:
        loss.backward()
        if not any(p.grad is not None and bool(p.grad.abs().sum() > 0) for n, p in trainable if "lora_B" in n):
            problems.append("no gradient reached a LoRA B matrix")
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        saved = json.loads((Path(d) / "adapter_config.json").read_text())
        if (saved.get("r"), saved.get("lora_alpha"), set(saved.get("target_modules") or ())) != (
                lc["r"], lc["alpha"], set(lc["target_modules"])):
            problems.append("the saved adapter_config.json does not carry the run's rank, alpha and targets")
        if not (Path(d) / "adapter_model.safetensors").is_file():
            problems.append("save_pretrained wrote no adapter_model.safetensors")
    return {"ok": not problems, "problems": problems, "lora_modules": len(layers), "r": lc["r"], "alpha": lc["alpha"],
            "target_modules": list(lc["target_modules"]), "wall_s": round(time.monotonic() - start, 2),
            "versions": {k: _version(k) for k in ("torch", "transformers", "peft", "torchao")}}


def quant_check(cfg: dict) -> dict:
    """N4.1, the run's own 4-bit path in the target environment before any measured step (L-17): the configured Hub
    model loaded through `build_base` with its BitsAndBytesConfig, the quantization check (a measured run's), the
    k-bit preparation and LoRA of `prepare_model`, then one fp16-autocast forward and backward pass on a short batch.
    No CUDA, or a lora config, fails at once and loads nothing."""
    import torch

    start = time.monotonic()
    cuda = torch.cuda.is_available()
    rep = {"ok": False, "problems": [], "cuda": cuda, "quantized": None, "linear4bit_modules": None,
           "quant": quantization_kwargs(cfg), "model": cfg["model"]["name"], "model_revision": cfg["model"].get("revision"),
           "peak_mem_alloc_mb": None, "trainable_params": None,
           "versions": {k: _version(k) for k in ("torch", "transformers", "peft", "bitsandbytes", "torchao")}}
    if cfg.get("method") != "qlora":
        rep["problems"].append(f"quant-check is for a qlora config, not method {cfg.get('method')!r}")
    elif not cuda:
        rep["problems"].append("CUDA is not available: a 4-bit bitsandbytes base needs a GPU")
    if rep["problems"]:
        rep["wall_s"] = round(time.monotonic() - start, 2)
        return rep
    torch.cuda.reset_peak_memory_stats()
    base, _tok = build_base(cfg)
    facts = quant_facts(base)
    rep.update(facts)
    if problem := quant_problem({**cfg, "simulated": False}, facts):
        rep["problems"].append(problem)
    model = prepare_model(base, cfg)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    rep["trainable_params"] = sum(p.numel() for _, p in trainable)
    if any("lora_" not in n for n, _ in trainable):
        rep["problems"].append("weights other than LoRA's are trainable")
    if any(p.dtype != torch.float32 for _, p in trainable):
        rep["problems"].append("a trainable LoRA weight is not float32")
    model.train()
    device = next(model.parameters()).device
    ids = torch.randint(10, 1000, (2, 64), device=device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=bool(cfg["train"].get("fp16"))):
        loss = model(input_ids=ids, labels=ids, attention_mask=torch.ones_like(ids)).loss
    if not bool(torch.isfinite(loss.detach()).all()):
        rep["problems"].append(f"the loss is {float(loss.detach())}, not finite")
    else:
        loss.backward()
        if not any(p.grad is not None and bool(p.grad.abs().sum() > 0) for n, p in trainable if "lora_B" in n):
            rep["problems"].append("no gradient reached a LoRA B matrix")
    model.zero_grad(set_to_none=True)
    rep["peak_mem_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
    rep["ok"] = not rep["problems"]
    rep["wall_s"] = round(time.monotonic() - start, 2)
    del model, base
    torch.cuda.empty_cache()
    return rep


def longest_micro_batch(examples: list[dict], micro_batch: int) -> list[dict]:
    """The `micro_batch` longest examples (the memory probe's batch; N4.1's full fine-tune probe uses it too)."""
    return sorted(examples, key=lambda e: len(e["input_ids"]))[-micro_batch:]


def memory_probe(model, examples: list[dict], pad_id: int, micro_batch: int, fp16: bool) -> dict:
    """One forward and backward pass on the longest micro-batch, before step 1, so an out-of-memory error shows in
    the first minute rather than at a late step. Gradients are cleared and no weight moves."""
    import torch

    device = next(model.parameters()).device
    longest = longest_micro_batch(examples, micro_batch)
    batch = {k: v.to(device) for k, v in Collator(pad_id)(longest).items()}
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16 and cuda):
        loss = model(**batch).loss
    if not bool(torch.isfinite(loss.detach()).all()):
        model.zero_grad(set_to_none=True)
        raise NonFiniteLoss(f"memory probe: loss {float(loss.detach())} on the longest micro-batch before step 1 "
                            "(fp16 overflow?)")
    loss.backward()
    model.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
    if cuda:
        torch.cuda.empty_cache()
    return {"batch": len(longest), "tokens": int(batch["input_ids"].numel()), "peak_mem_alloc_mb": peak}


def load_adapter(cfg: dict, adapter_dir: Path):
    """The base model rebuilt from the config, with a saved adapter loaded on top."""
    from peft import PeftModel

    base, tok = build_base(cfg)
    return PeftModel.from_pretrained(base, str(adapter_dir)), tok


# ---------- examples ----------


def format_prompt(row: dict, template: str) -> str:
    return template.format(sql_context=row["sql_context"], sql_prompt=row["sql_prompt"])


def build_examples(rows: list[dict], tok, template: str, seq_len: int) -> list[dict]:
    """input_ids = prompt + gold SQL + eos, cut to seq_len; the loss is on the SQL and eos only.
    Rows whose SQL is cut away entirely are dropped (they would carry no label)."""
    out = []
    for r in rows:
        prompt = tok.encode(format_prompt(r, template))
        ids = (prompt + tok.encode(r["sql"]) + [tok.eos_token_id])[:seq_len]
        labels = [IGNORE] * min(len(prompt), len(ids)) + ids[len(prompt):]
        if any(lab != IGNORE for lab in labels):
            out.append({"input_ids": ids, "labels": labels})
    if not out:
        raise ValueError("no training example keeps any label token; raise seq_len")
    return out


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id
        self.tokens = 0  # non-pad input tokens seen, for tokens_per_s (D-9)
        self.label_tokens = 0  # tokens that carry the loss (the SQL and eos)

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        width = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (width - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [IGNORE] * (width - len(b["labels"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (width - len(b["input_ids"])) for b in batch]
        self.tokens += sum(len(b["input_ids"]) for b in batch)
        self.label_tokens += sum(sum(1 for x in b["labels"] if x != IGNORE) for b in batch)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}


# ---------- training ----------


class NonFiniteLoss(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def _callback_base():
    try:
        from transformers import TrainerCallback

        return TrainerCallback
    except ImportError:  # pragma: no cover - transformers is in the train group
        return object


class LossGuard(_callback_base()):
    """Stop at once on a NaN or infinite loss instead of spending the session on a dead run."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs and not math.isfinite(float(logs["loss"])):
            raise NonFiniteLoss(f"loss {logs['loss']} at step {state.global_step}")


class BudgetGuard(_callback_base()):
    """Stop a run that would overrun `budget_s`. At `probe_steps` the run is projected as the time so far plus the
    remaining steps at the rate measured from `probe_from` to `probe_steps`, so warm-up (the first steps' compile and
    allocator work) does not inflate it. At `recheck_step` it is projected again at the rate from `probe_from`."""

    def __init__(self, max_steps: int, probe_steps: int, budget_s: float | None,
                 clock: Callable[[], float] = time.monotonic, probe_from: int = 0, recheck_step: int | None = None):
        if not 0 <= probe_from < probe_steps:
            raise ValueError(f"probe_from {probe_from} must be below probe_steps {probe_steps}")
        self.max_steps, self.probe_steps, self.budget_s, self.clock = max_steps, probe_steps, budget_s, clock
        self.probe_from, self.recheck_step = probe_from, recheck_step
        self.start = 0.0
        self.t_from: float | None = None
        self.projected_s: float | None = None
        self.projected_s_recheck: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = self.clock()
        if self.probe_from == 0:
            self.t_from = self.start

    def _project(self, step: int) -> float:
        now = self.clock()
        rate = (now - self.t_from) / (step - self.probe_from)
        return (now - self.start) + rate * (self.max_steps - step)

    def _check(self, projected: float, step: int) -> None:
        if self.budget_s is not None and projected > self.budget_s:
            raise BudgetExceeded(f"projected {projected:.0f} s for {self.max_steps} steps at step {step} (rate from "
                                 f"step {self.probe_from}); the budget is {self.budget_s:.0f} s")

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step == self.probe_from and self.probe_from > 0:
            self.t_from = self.clock()
        elif step == self.probe_steps and self.t_from is not None:
            self.projected_s = self._project(step)
            self._check(self.projected_s, step)
        elif step == self.recheck_step and self.t_from is not None and step > self.probe_steps:
            self.projected_s_recheck = self._project(step)
            self._check(self.projected_s_recheck, step)


def require_device(cfg: dict) -> None:
    """A config that asks for CUDA must get it: never fall back to the CPU without saying so."""
    import torch

    if cfg["train"].get("device") == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("the config asks for device cuda, but CUDA is not available")


def training_kwargs(cfg: dict, output_dir: Path) -> dict:
    """TrainingArguments for the config (a plain dict, so it can be checked without a GPU)."""
    t = cfg["train"]
    save_steps = t.get("save_steps")
    kwargs = {
        "output_dir": str(output_dir), "max_steps": int(t["max_steps"]),
        "per_device_train_batch_size": int(t["micro_batch"]), "gradient_accumulation_steps": int(t["grad_accum"]),
        "learning_rate": float(t["lr"]), "lr_scheduler_type": t.get("lr_scheduler", "constant"),
        "warmup_steps": int(t.get("warmup_steps", 0)), "seed": int(t["seed"]), "data_seed": int(t["seed"]),
        "logging_steps": 1, "save_strategy": "steps" if save_steps else "no",
        **({"save_steps": int(save_steps)} if save_steps else {}),
        "report_to": "none", "disable_tqdm": True, "dataloader_pin_memory": False,
        "use_cpu": t.get("device", "auto") == "cpu", "optim": "adamw_torch",
        "fp16": bool(t.get("fp16", False)), "bf16": False,
        "gradient_checkpointing": bool(t.get("gradient_checkpointing", False)),
        **({"gradient_checkpointing_kwargs": {"use_reentrant": False}} if t.get("gradient_checkpointing") else {}),
    }
    from t2s import dist

    extra = dist.dist_training_kwargs(cfg)
    if extra.get("gradient_checkpointing") is False:
        kwargs.pop("gradient_checkpointing_kwargs", None)
    return {**kwargs, **extra}


def _versions() -> dict:
    import peft
    import torch
    import transformers

    return {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "transformers": transformers.__version__,
            "peft": peft.__version__, "bitsandbytes": _version("bitsandbytes")}


@dataclass
class TrainResult:
    run_id: str | None  # None on every rank but 0: only rank 0 writes the registry, the adapter and the results
    adapter_id: str | None
    adapter_dir: Path
    model: object
    tok: object
    summary: dict | None
    step_tokens: list[dict] | None = None  # per optimizer step, summed over ranks and micro-batches (rank 0)


def _merge_step_tokens(per_rank: list[dict]) -> list[dict]:
    steps: dict[int, list[int]] = {}
    for rec in per_rank:
        for step, (n, p) in rec["step_tokens"].items():
            s = steps.setdefault(int(step), [0, 0])
            s[0] += n
            s[1] += p
    return [{"step": k, "tokens": v[0], "padded_tokens": v[1]} for k, v in sorted(steps.items())]


def train(cfg: dict, prepared: Prepared, out_dir: Path, registry: Registry | None,
          checkpoints: Path | None = None) -> TrainResult:
    """One run on 1 GPU or, under `t2s launch`, on every rank of a multi-process world (N3.1). Rank 0 alone writes
    the registry (pass `registry=None` on the others), the adapter and the summary; every rank's facts are gathered
    to it."""
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments

    from t2s import dist

    t = cfg["train"]
    require_device(cfg)
    w = dist.world()
    cuda = torch.cuda.is_available() and t.get("device", "auto") != "cpu"
    dist.check_world(cfg, w.world_size, torch.cuda.device_count() if cuda else 0)
    if w.main != (registry is not None):
        raise ValueError("rank 0, and only rank 0, writes the registry")
    if cuda:
        torch.cuda.set_device(w.local_rank)  # before the model moves: each rank binds its own GPU
    device = dist.device_for(w.local_rank, cuda)
    out_dir = Path(out_dir)
    base, tok = build_base(cfg)
    facts = quant_facts(base)
    if problem := quant_problem(cfg, facts):  # before the registry and the Trainer: nothing is measured
        raise QuantMismatch(problem)
    model = prepare_model(base, cfg)
    seq_len = int(t["seq_len"])
    examples = build_examples(prepared.splits["train"], tok, cfg["prompt_template"], seq_len)
    if w.world_size > 1 and (problem := dist.epoch_problem(cfg, len(examples))):
        raise dist.WorldMismatch(problem)
    collator = Collator(tok.pad_token_id)
    probe = None
    if t.get("memory_probe") and cfg.get("dist_backend") != "fsdp":  # FSDP shards the model inside the Trainer
        if cuda:
            model = _place(model, device)
        probe = memory_probe(model, examples, tok.pad_token_id, int(t["micro_batch"]), bool(t.get("fp16")))
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    run_id = None
    if registry is not None:
        run_id = registry.start_run(RunRecord(
            method=cfg["method"], model=cfg["model"]["name"], gpus=int(cfg["gpus"]), dist_backend=cfg["dist_backend"],
            seq_len=seq_len, micro_batch=int(t["micro_batch"]), grad_accum=int(t["grad_accum"]),
            lr=float(t["lr"]), seed=int(t["seed"]), data_hash=prepared.data_hash, config_hash=config_hash(cfg),
            git_sha=git_sha(), simulated=cfg["simulated"], config_json=json.dumps(cfg, sort_keys=True)))

    clock = {"start": time.monotonic(), "probe": None}
    probe_steps = int(t.get("probe_steps", 0))
    per_step = dist.global_batch(cfg, w.world_size)
    # Tokens each training_step really consumes (N3.1). The collator's count also holds the micro-batch the
    # dataloader prefetches past the last step (one per rank), so it cannot be compared across world sizes.
    counts: dict = {"steps": {}, "tokens": 0, "padded": 0}
    holder: dict = {}

    class CountingTrainer(Trainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            step = self.state.global_step + 1
            n, p = int(inputs["attention_mask"].sum()), int(inputs["input_ids"].numel())
            s = counts["steps"].setdefault(step, [0, 0])
            s[0] += n
            s[1] += p
            counts["tokens"] += n
            counts["padded"] += p
            return super().training_step(model, inputs, num_items_in_batch)

    class CheckWrapper(TrainerCallback):
        """After the Trainer has wrapped the model: it must be the strategy the config records (the CPU Trainer ran
        DDP for an FSDP config without a word)."""

        def on_train_begin(self, args, state, control, **kwargs):
            problem = dist.wrapper_problem(cfg["dist_backend"], holder["trainer"].model_wrapped)
            if problem:
                raise dist.WorldMismatch(problem)
            holder["wrapper"] = dist.wrapper_kind(holder["trainer"].model_wrapped)

    class ToRegistry(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            clock["start"] = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == probe_steps:
                clock["probe"] = (time.monotonic(), collator.tokens, counts["tokens"], counts["padded"])

        def on_log(self, args, state, control, logs=None, **kwargs):
            if registry is not None and logs and "loss" in logs and math.isfinite(float(logs["loss"])):
                wall = time.monotonic() - clock["start"]
                mem = torch.cuda.memory_allocated(device) / 2**20 if cuda else None
                registry.log_metric(run_id, step=state.global_step, loss=float(logs["loss"]), wall_s=wall,
                                    tokens_per_s=collator.tokens / wall if wall > 0 else None,
                                    samples_per_s=state.global_step * per_step / wall if wall > 0 else None,
                                    mem_alloc_mb_per_gpu=mem)

    budget = BudgetGuard(int(t["max_steps"]), probe_steps or 1, t.get("time_budget_s"),
                         probe_from=int(t.get("probe_from", 0)), recheck_step=t.get("recheck_step"))
    args = TrainingArguments(**training_kwargs(cfg, Path(checkpoints) if checkpoints else out_dir / "checkpoints"))
    trainer = CountingTrainer(model=model, args=args, train_dataset=examples, data_collator=collator,
                              callbacks=[CheckWrapper(), LossGuard(), ToRegistry(), budget])
    holder["trainer"] = trainer
    trainer.train()
    end = time.monotonic()
    wall = end - clock["start"]
    steps = trainer.state.global_step

    pr = clock["probe"]
    mine = {
        "rank": w.rank, "local_rank": w.local_rank, "device": device,
        "gpu_name": torch.cuda.get_device_name(w.local_rank) if cuda else "cpu",
        "peak_mem_alloc_mb": torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None,
        "peak_mem_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20 if cuda else None,
        "memory_probe_peak_mb": probe["peak_mem_alloc_mb"] if probe else None,
        "consumed_tokens": counts["tokens"], "consumed_padded_tokens": counts["padded"],
        "label_tokens": collator.label_tokens, "collator_tokens": collator.tokens,
        "collator_tokens_at_probe": pr[1] if pr else None, "consumed_tokens_at_probe": pr[2] if pr else None,
        "consumed_padded_tokens_at_probe": pr[3] if pr else None,
        "step_tokens": {str(k): v for k, v in counts["steps"].items()},
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "torch_num_threads": torch.get_num_threads(),
    }
    ranks = dist.gather(mine)

    adapter_dir = out_dir / "adapter"
    if cfg["dist_backend"] == "fsdp":
        trainer.save_model(str(adapter_dir))  # every rank: the sharded weights are gathered for the save
    elif w.main:
        model.save_pretrained(str(adapter_dir))
    if not w.main:
        return TrainResult(run_id=None, adapter_id=None, adapter_dir=adapter_dir, model=model, tok=tok, summary=None)

    weights = adapter_dir / "adapter_model.safetensors"
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    adapter_id = registry.add_adapter(AdapterRecord(
        run_id=run_id, step=steps, sha256=sha, size_mb=weights.stat().st_size / 2**20, path=str(adapter_dir)))
    total = sum(r["collator_tokens"] for r in ranks)
    consumed = sum(r["consumed_tokens"] for r in ranks)
    padded = sum(r["consumed_padded_tokens"] for r in ranks)
    label_tokens = sum(r["label_tokens"] for r in ranks)
    have_probe = pr is not None and steps > probe_steps and end > pr[0]
    t_probe = pr[0] - clock["start"] if pr else None
    at = {k: sum(r[k] for r in ranks) if have_probe else None
          for k in ("collator_tokens_at_probe", "consumed_tokens_at_probe", "consumed_padded_tokens_at_probe")}
    steady = (total - at["collator_tokens_at_probe"]) / (end - pr[0]) if have_probe else None
    steady_consumed = (consumed - at["consumed_tokens_at_probe"]) / (end - pr[0]) if have_probe else None
    peaks = [r["peak_mem_alloc_mb"] for r in ranks if r["peak_mem_alloc_mb"] is not None]
    reserved = [r["peak_mem_reserved_mb"] for r in ranks if r["peak_mem_reserved_mb"] is not None]
    summary = {
        "run_id": run_id, "adapter_id": adapter_id, "adapter_sha256": sha, "adapter_size_mb": weights.stat().st_size / 2**20,
        "model": cfg["model"]["name"], "model_revision": cfg["model"].get("revision"), "simulated": cfg["simulated"],
        "config_hash": config_hash(cfg), "data_hash": prepared.data_hash, "seed": int(t["seed"]), "steps": steps,
        "examples": len(examples), "examples_dropped": len(prepared.splits["train"]) - len(examples),
        "wall_s": wall, "train_tokens": total, "label_tokens": label_tokens,
        "tokens_per_s": total / wall, "tokens_per_s_counts": "non-pad input tokens",
        "label_tokens_per_s": label_tokens / wall,
        "samples_per_s": steps * per_step / wall, "steady_tokens_per_s": steady, "probe_steps": probe_steps,
        "projected_s_at_probe": budget.projected_s, "projected_s_at_recheck": budget.projected_s_recheck,
        "probe_from": budget.probe_from, "recheck_step": budget.recheck_step, "memory_probe": probe,
        "peak_mem_alloc_mb": max(peaks) if peaks else None,
        "peak_mem_reserved_mb": max(reserved) if reserved else None,
        "gpu_name": ranks[0]["gpu_name"],
        "fp16": bool(t.get("fp16", False)), "dtype": cfg["model"].get("dtype", "float32"),
        "attn_implementation": getattr(base.config, "_attn_implementation", None),
        "gradient_checkpointing": bool(t.get("gradient_checkpointing", False)), "versions": _versions(),
        # N3.1: the world, and the tokens each training step consumed (summed over ranks)
        "world_size": w.world_size, "dist_backend": cfg["dist_backend"], "wrapper": holder.get("wrapper"),
        "global_batch": per_step, "t_probe_s": t_probe,
        "consumed_tokens": consumed, "consumed_padded_tokens": padded,
        "consumed_tokens_at_probe": at["consumed_tokens_at_probe"],
        "consumed_padded_tokens_at_probe": at["consumed_padded_tokens_at_probe"],
        "consumed_tokens_per_s": consumed / wall, "consumed_padded_tokens_per_s": padded / wall,
        "steady_consumed_tokens_per_s": steady_consumed,
        "ranks": [{k: v for k, v in r.items() if k != "step_tokens"} for r in ranks],
        # N4.1: the method, its 4-bit settings, and what was really loaded
        "method": cfg["method"], "quant": quantization_kwargs(cfg), **facts,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return TrainResult(run_id=run_id, adapter_id=adapter_id, adapter_dir=adapter_dir, model=model, tok=tok,
                       summary=summary, step_tokens=_merge_step_tokens(ranks))
