"""N2.1 test helpers: a tiny Qwen2-architecture model and tokenizer saved in Hugging Face format, built locally.

The real run loads Qwen2.5-1.5B-Instruct from the Hub (`model.kind: hf`). These helpers save a randomly
initialised model of the same architecture, a byte-level BPE tokenizer trained on the test fixture, a chat template
and a generation_config.json with Qwen's sampling defaults made extreme, so the real `kind: hf` code path runs on
CPU with no network, and any leak of the model's sampling defaults into greedy decoding shows.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "gretel_sample"
TASK = ROOT / "configs" / "task.yaml"
REAL_CONFIG = ROOT / "configs" / "train" / "lora_1gpu.yaml"
CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def build_tiny_hf_model(out: Path, seed: int = 0) -> Path:
    """Save a tiny Qwen2 model, tokenizer and generation config under `out` (idempotent)."""
    out = Path(out)
    if (out / "config.json").is_file():
        return out
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config

    texts = []
    for name in ("train", "test"):
        for line in (FIXTURE / f"{name}.jsonl").read_text().splitlines():
            r = json.loads(line)
            texts += [r["sql_context"], r["sql_prompt"], r["sql"]]
    texts.append(yaml.safe_load(TASK.read_text())["prompt_template"])
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=400, special_tokens=specials,
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                      show_progress=False))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = CHAT_TEMPLATE
    out.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out)

    torch.manual_seed(seed)
    conf = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                       tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                       bos_token_id=tok.pad_token_id, initializer_range=1.0)  # wide init: outputs depend on the prompt
    model = AutoModelForCausalLM.from_config(conf, dtype=torch.float32)
    model.save_pretrained(out)
    # Qwen2.5-Instruct ships sampling defaults (do_sample, temperature 0.7, repetition_penalty 1.1). Exaggerated here:
    # greedy decoding must ignore every one of them.
    (out / "generation_config.json").write_text(json.dumps({
        "bos_token_id": tok.pad_token_id, "pad_token_id": tok.pad_token_id, "do_sample": True,
        "eos_token_id": [tok.eos_token_id, tok.pad_token_id], "repetition_penalty": 5.0, "temperature": 3.0,
        "top_p": 0.5, "top_k": 3, "no_repeat_ngram_size": 1}))
    return out


def tiny_config(tmp: Path, model_dir: Path, **train_over) -> Path:
    """The real N2.1 config with the model swapped for the tiny local one and CPU-sized training settings."""
    cfg = yaml.safe_load(REAL_CONFIG.read_text())
    cfg["task"] = str(TASK)
    cfg["simulated"] = True  # a random tiny model measures nothing
    cfg["model"].update({"name": str(model_dir), "revision": None, "dtype": "float32"})
    cfg["train"].update({"max_steps": 3, "micro_batch": 2, "grad_accum": 2, "device": "cpu", "fp16": False,
                         "save_steps": 2, "probe_steps": 1, "warmup_steps": 1, "time_budget_s": 600,
                         "lr": 0.01, **train_over})
    cfg["data"] = {"val_size": 3}
    cfg["eval"] = {**cfg.get("eval", {}), "engine": "hf", "max_new_tokens": 12, "batch_size": 3}
    path = Path(tmp) / "tiny_n21.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path
