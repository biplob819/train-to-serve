"""Greedy SQL generation for the held-out set (N2.1): HF `generate` (batched) or vLLM (D-9).

Both engines are set explicitly so neither the engine's nor the model's defaults leak in (L-9). Qwen2.5-Instruct's
generation_config.json turns on sampling (temperature 0.7, top_p 0.8, top_k 20) and repetition_penalty 1.1:
- HF: the model's generation config is replaced by an explicit greedy one (repetition_penalty 1.0), and the same
  object is passed to generate(), so newer transformers cannot merge model defaults back in.
- vLLM: `generation_config="vllm"` (the model file's defaults are not loaded), temperature 0, repetition_penalty
  1.0, explicit stop ids, `dtype=float16`, prefix caching off, prompts passed as token ids.
Every pass's text goes through the same `extract_sql`.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from t2s import sqlrun

STOP_TEXT = "###"  # the prompt template's section marker; no gold or training SQL contains it
STYLES = ("raw", "chat")
_LABEL = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_FENCED = re.compile(r"```[A-Za-z]*[ \t]*\n?(.*?)(?:```|$)", re.DOTALL)


def extract_sql(text: str) -> str:
    """The SQL in a model completion: cut at the template's `###`, then take a fenced block's content if there is
    one, then strip whitespace (and a stray fence). The same rule for every pass and both engines."""
    text = (text or "").split(STOP_TEXT, 1)[0]
    m = _FENCED.search(text)
    if m:
        text = m.group(1)
    return sqlrun.clean(text)


@dataclass(frozen=True)
class Pass:
    label: str
    style: str = "raw"
    adapter: Path | None = None


def parse_pass(spec: str) -> Pass:
    """`label[:style][=adapter_dir]`, e.g. `base`, `base-chat:chat`, `run-a=/kaggle/working/runs/run-a/adapter`."""
    head, _, adapter = spec.partition("=")
    label, _, style = head.partition(":")
    style = style or "raw"
    if not _LABEL.match(label) or style not in STYLES or ("=" in spec and not adapter):
        raise ValueError(f"bad pass {spec!r}: want label[:raw|chat][=adapter_dir]")
    return Pass(label=label, style=style, adapter=Path(adapter) if adapter else None)


def build_prompts(rows: list[dict], cfg: dict, tok, style: str) -> list[list[int]]:
    """Token ids of each row's prompt. `raw` is the fixed template (configs/task.yaml), the same text the adapter was
    trained on; `chat` wraps that text in the tokenizer's chat template (a secondary base-model number)."""
    from t2s.train import format_prompt

    if style not in STYLES:
        raise ValueError(f"unknown prompt style {style!r}")
    texts = [format_prompt(r, cfg["prompt_template"]) for r in rows]
    if style == "chat":
        texts = [tok.chat(t) for t in texts]
    return [tok.encode(t) for t in texts]


def greedy_config(tok, max_new_tokens: int):
    from transformers import GenerationConfig

    return GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, repetition_penalty=1.0,
                            temperature=None, top_p=None, top_k=None, eos_token_id=list(tok.stop_ids),
                            pad_token_id=tok.pad_token_id)


def hf_generate(model, tok, prompts: list[list[int]], max_new_tokens: int, batch_size: int) -> list[str]:
    """Greedy completions, batched with left padding (prompts sorted by length to cut padding, order restored)."""
    import torch

    gen = greedy_config(tok, max_new_tokens)
    model.generation_config = gen
    model.eval()
    device = next(model.parameters()).device
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[str] = [""] * len(prompts)
    stop = set(tok.stop_ids)
    with torch.no_grad():
        for start in range(0, len(order), max(1, batch_size)):
            idx = order[start:start + max(1, batch_size)]
            width = max(len(prompts[i]) for i in idx)
            ids = [[tok.pad_token_id] * (width - len(prompts[i])) + prompts[i] for i in idx]
            mask = [[0] * (width - len(prompts[i])) + [1] * len(prompts[i]) for i in idx]
            res = model.generate(input_ids=torch.tensor(ids, device=device),
                                 attention_mask=torch.tensor(mask, device=device), generation_config=gen)
            for row, i in zip(res[:, width:].tolist(), idx, strict=True):
                kept = []
                for t in row:
                    if t in stop:
                        break
                    kept.append(t)
                out[i] = tok.decode(kept)
    return out


def hf_settings(tok, max_new_tokens: int, batch_size: int) -> dict:
    return {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "max_new_tokens": max_new_tokens,
            "stop_ids": list(tok.stop_ids), "batch_size": batch_size, "padding": "left"}


def vllm_generate(cfg: dict, passes: list[Pass], prompts: dict[str, list[list[int]]],
                  stop_ids: list[int]) -> tuple[dict[str, list[dict]], dict]:
    """All passes on one vLLM engine; adapter passes go in as LoRA requests. Returns completions per label and the
    settings to record."""
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    m, e = cfg["model"], cfg["eval"]
    seed = int(e.get("seed", 0))
    engine_args = {
        "model": m["name"], "revision": m.get("revision"), "tokenizer_revision": m.get("revision"),
        "dtype": "float16",  # the T4 has no bf16 (Qwen's config says bfloat16)
        "seed": seed, "max_model_len": int(e["max_model_len"]),
        "gpu_memory_utilization": float(e["gpu_memory_utilization"]), "tensor_parallel_size": 1,
        "enable_prefix_caching": False,  # L-9: set explicitly, never the engine default
        "generation_config": "vllm",  # do not load the model's sampling defaults
        "enforce_eager": False,
    }
    if any(p.adapter for p in passes):
        engine_args.update(enable_lora=True, max_lora_rank=int(cfg["lora"]["r"]), max_loras=1)
    sampling = {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0,
                "max_tokens": int(e["max_new_tokens"]), "stop": [STOP_TEXT], "stop_token_ids": list(stop_ids),
                "seed": seed}
    llm = LLM(**engine_args)
    sp = SamplingParams(**sampling)
    out: dict[str, list[dict]] = {}
    walls: dict[str, float] = {}
    lora_id = 0
    for p in passes:
        req = None
        if p.adapter:
            lora_id += 1
            req = LoRARequest(p.label, lora_id, str(p.adapter))
        start = time.monotonic()
        res = llm.generate([{"prompt_token_ids": ids} for ids in prompts[p.label]], sp, lora_request=req)
        walls[p.label] = time.monotonic() - start
        out[p.label] = [{"text": r.outputs[0].text, "n_tokens": len(r.outputs[0].token_ids),
                         "finish_reason": r.outputs[0].finish_reason} for r in res]
    return out, {"engine": "vllm", "engine_version": getattr(vllm, "__version__", "unknown"),
                 "engine_args": engine_args, "sampling": sampling, "wall_s": walls}
