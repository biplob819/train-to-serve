"""LoRA training with the HF Trainer; metrics stream into the run registry.

N1.1 scope: method `lora`, 1 device. The smoke config (`model.kind: tiny`) builds a tiny, randomly initialised
Qwen2-architecture causal LM and a byte tokenizer locally, so the CPU smoke needs no download. The same code
path takes `model.kind: hf` (a Hub model and its tokenizer) for the GPU nodes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from t2s.data import Prepared
from t2s.registry import AdapterRecord, Registry, RunRecord

ROOT = Path(__file__).resolve().parents[2]
IGNORE = -100


# ---------- config ----------


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path: Path) -> dict:
    """A train config merged over the task config it names (`task:`, relative to the train config)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    task_ref = cfg.pop("task", None)
    if task_ref:
        cfg = _merge(yaml.safe_load((path.parent / task_ref).read_text()), cfg)
    if not isinstance(cfg.get("simulated"), bool):
        raise TypeError(f"{path}: `simulated` must be set to true or false explicitly")
    if cfg.get("method") != "lora" or int(cfg.get("gpus", 0)) != 1:
        raise ValueError(f"{path}: N1.1 supports method lora on 1 device only")
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def git_sha(root: Path = ROOT) -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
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


class HFTokenizer:
    """The same small interface over a Hub tokenizer (GPU nodes)."""

    def __init__(self, name: str):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.eos_token_id = self.tok.eos_token_id
        self.pad_token_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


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
        model = AutoModelForCausalLM.from_config(conf, dtype=torch.float32)
        return model, tok
    if m["kind"] == "hf":
        return AutoModelForCausalLM.from_pretrained(m["name"]), HFTokenizer(m["name"])
    raise ValueError(f"unknown model kind {m['kind']!r}")


def lora_config(cfg: dict):
    from peft import LoraConfig

    lc = cfg["lora"]
    return LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                      target_modules=list(lc["target_modules"]), task_type="CAUSAL_LM")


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
        self.tokens = 0  # label tokens seen, for tokens_per_s

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        width = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (width - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [IGNORE] * (width - len(b["labels"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (width - len(b["input_ids"])) for b in batch]
        self.tokens += sum(sum(1 for x in b["labels"] if x != IGNORE) for b in batch)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}


# ---------- training ----------


@dataclass
class TrainResult:
    run_id: str
    adapter_id: str
    adapter_dir: Path
    model: object
    tok: object


def train(cfg: dict, prepared: Prepared, out_dir: Path, registry: Registry) -> TrainResult:
    import torch
    from peft import get_peft_model
    from transformers import Trainer, TrainerCallback, TrainingArguments

    t = cfg["train"]
    out_dir = Path(out_dir)
    base, tok = build_base(cfg)
    model = get_peft_model(base, lora_config(cfg))
    examples = build_examples(prepared.splits["train"], tok, cfg["prompt_template"], int(t["seq_len"]))
    collator = Collator(tok.pad_token_id)

    run_id = registry.start_run(RunRecord(
        method=cfg["method"], model=cfg["model"]["name"], gpus=int(cfg["gpus"]), dist_backend=cfg["dist_backend"],
        seq_len=int(t["seq_len"]), micro_batch=int(t["micro_batch"]), grad_accum=int(t["grad_accum"]),
        lr=float(t["lr"]), seed=int(t["seed"]), data_hash=prepared.data_hash, config_hash=config_hash(cfg),
        git_sha=git_sha(), simulated=cfg["simulated"], config_json=json.dumps(cfg, sort_keys=True)))

    started = time.monotonic()

    class ToRegistry(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                wall = time.monotonic() - started
                mem = torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else None
                registry.log_metric(run_id, step=state.global_step, loss=float(logs["loss"]), wall_s=wall,
                                    tokens_per_s=collator.tokens / wall if wall > 0 else None,
                                    samples_per_s=state.global_step * int(t["micro_batch"]) * int(t["grad_accum"])
                                    / wall if wall > 0 else None,
                                    mem_alloc_mb_per_gpu=mem)

    args = TrainingArguments(
        output_dir=str(out_dir / "trainer"), max_steps=int(t["max_steps"]),
        per_device_train_batch_size=int(t["micro_batch"]), gradient_accumulation_steps=int(t["grad_accum"]),
        learning_rate=float(t["lr"]), seed=int(t["seed"]), data_seed=int(t["seed"]), logging_steps=1,
        save_strategy="no", report_to="none", disable_tqdm=True, dataloader_pin_memory=False,
        use_cpu=t.get("device", "auto") == "cpu", optim="adamw_torch", lr_scheduler_type="constant",
        fp16=bool(t.get("fp16", False)), bf16=False)
    trainer = Trainer(model=model, args=args, train_dataset=examples, data_collator=collator,
                      callbacks=[ToRegistry()])
    trainer.train()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    weights = adapter_dir / "adapter_model.safetensors"
    adapter_id = registry.add_adapter(AdapterRecord(
        run_id=run_id, step=trainer.state.global_step, sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        size_mb=weights.stat().st_size / 2**20, path=str(adapter_dir)))
    return TrainResult(run_id=run_id, adapter_id=adapter_id, adapter_dir=adapter_dir, model=model, tok=tok)
