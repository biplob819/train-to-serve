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
                  stop_ids: list[int], on_pass=None) -> tuple[dict[str, list[dict]], dict]:
    """All passes on one vLLM engine; adapter passes go in as LoRA requests. Returns completions per label and the
    settings to record. `on_pass(label, completions, wall_s, meta)` runs as soon as each pass finishes, so a later
    pass that fails or is killed leaves the earlier ones written (N2.1 review 2)."""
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
    meta = {"engine": "vllm", "engine_version": getattr(vllm, "__version__", "unknown"), "engine_args": engine_args,
            "sampling": sampling}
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
        # use_tqdm=False: a progress bar rewrites one line thousands of times in the notebook log and its tail.
        res = llm.generate([{"prompt_token_ids": ids} for ids in prompts[p.label]], sp, lora_request=req,
                           use_tqdm=False)
        walls[p.label] = time.monotonic() - start
        out[p.label] = [{"text": r.outputs[0].text, "n_tokens": len(r.outputs[0].token_ids),
                         "finish_reason": r.outputs[0].finish_reason} for r in res]
        if on_pass is not None:
            on_pass(p.label, out[p.label], walls[p.label], meta)
    return out, {**meta, "wall_s": walls}


# ---------- vLLM smoke before training (pre-run review) ----------

SMOKE_ROWS = 4
_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")


def _shape(module: str, mc: dict) -> tuple[int, int]:
    """(in_features, out_features) of one Qwen2 projection, from the model's config.json."""
    h, inter = mc["hidden_size"], mc["intermediate_size"]
    head = mc.get("head_dim") or h // mc["num_attention_heads"]
    kv = mc.get("num_key_value_heads") or mc["num_attention_heads"]
    return {"q_proj": (h, mc["num_attention_heads"] * head), "k_proj": (h, kv * head), "v_proj": (h, kv * head),
            "o_proj": (mc["num_attention_heads"] * head, h), "gate_proj": (h, inter), "up_proj": (h, inter),
            "down_proj": (inter, h)}[module]


RANDOM_SEED = 0
RANDOM_B_STD = 0.02  # small next to the base weights, but enough to move greedy outputs through 28 layers


def _write_adapter(cfg: dict, out: Path, model_config: dict, make) -> Path:
    """A PEFT LoRA adapter with the run's rank and target modules; make(kind, shape, fan_in) gives each weight.
    The weights are written with numpy; adapter_config.json is written by peft's own LoraConfig.save_pretrained,
    from the training config's LoRA settings, so vLLM loads in the smoke the same config format it loads after
    training (the notebook installs the kernel's peft version into the vLLM venv)."""
    from safetensors.numpy import save_file

    from t2s.train import lora_config

    lc = cfg["lora"]
    r = int(lc["r"])
    tensors = {}
    for layer in range(model_config["num_hidden_layers"]):
        for mod in lc["target_modules"]:
            part = "self_attn" if mod in _ATTN else "mlp"
            fan_in, fan_out = _shape(mod, model_config)
            key = f"base_model.model.model.layers.{layer}.{part}.{mod}"
            tensors[f"{key}.lora_A.weight"] = make("A", (r, fan_in), fan_in)
            tensors[f"{key}.lora_B.weight"] = make("B", (fan_out, r), fan_in)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "adapter_model.safetensors"))
    conf = lora_config(cfg)
    conf.base_model_name_or_path = cfg["model"]["name"]  # as get_peft_model records it (no revision: training passes none)
    conf.inference_mode = True  # what PeftModel.save_pretrained records for a trained adapter
    conf.save_pretrained(str(out))
    return out


def write_zero_adapter(cfg: dict, out: Path, model_config: dict) -> Path:
    """Every weight zero: it must change no output, but a request with it runs vLLM's LoRA kernels."""
    import numpy as np

    return _write_adapter(cfg, out, model_config, lambda kind, shape, fan_in: np.zeros(shape, dtype=np.float32))


def write_random_adapter(cfg: dict, out: Path, model_config: dict, seed: int = RANDOM_SEED) -> Path:
    """Small seeded random weights: it must change some output, or the LoRA path does nothing."""
    import numpy as np

    rng = np.random.default_rng(seed)

    def make(kind, shape, fan_in):
        std = fan_in ** -0.5 if kind == "A" else RANDOM_B_STD
        return rng.normal(0.0, std, size=shape).astype(np.float32)

    return _write_adapter(cfg, out, model_config, make)


# Any SQL statement counts as SQL in a base output: fixture row 203, one of the smoke prompts, is a DELETE.
SQL_KEYWORDS = ("SELECT", "INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP", "WITH", "REPLACE")
_SQL = re.compile(r"\b(?:" + "|".join(SQL_KEYWORDS) + r")\b", re.IGNORECASE)


def _broken(text: str) -> str | None:
    t = (text or "").strip()
    if not t:
        return "empty output"
    if len(t) > 3 and len(set(t)) == 1:
        return f"one character repeated ({t[:8]!r}): NaN logits?"
    if t.count("\ufffd") > len(t) / 2:
        return "mostly undecodable output"
    return None


def smoke_check(base: list[str], zero: list[str], random: list[str]) -> list[str]:
    """Problems with the smoke outputs: base outputs neither empty nor degenerate; SQL (any statement keyword in
    SQL_KEYWORDS) in at least 3 of 4 base outputs; the zero adapter leaves every output identical (same engine, same
    batch), so its outputs pass the same checks; the random adapter changes at least one (its outputs may be any
    text)."""
    problems = [f"base {i}: {why}" for i, t in enumerate(base) if (why := _broken(t))]
    n = len(base)
    if sum(bool(_SQL.search(t or "")) for t in base) < n - 1:
        problems.append(f"fewer than {n - 1} of {n} base outputs contain SQL ({', '.join(SQL_KEYWORDS)})")
    if any(a != b for a, b in zip(base, zero, strict=True)):
        problems.append("the zero adapter changed an output: LoRA kernels suspect")
    if all(a == b for a, b in zip(base, random, strict=True)):
        problems.append("the random adapter changed no output: the LoRA path does nothing")
    return problems


def smoke_report_problems(smoke) -> list[str]:
    """A smoke report, re-checked from its outputs (its own `problems` field is not trusted). Used by check_results
    and by `t2s land`."""
    if not isinstance(smoke, dict):
        return ["the report is not a JSON object"]
    out = []
    if smoke.get("problems") != []:
        out.append(f"the report lists problems: {smoke.get('problems')!r}")
    if smoke.get("n") != SMOKE_ROWS:
        out.append(f"n is {smoke.get('n')!r}, expected {SMOKE_ROWS}")
    if not isinstance(smoke.get("engine_version"), str) or not smoke["engine_version"]:
        out.append("engine_version is missing")
    lists = {k: smoke.get(k) for k in ("base", "zero", "random")}
    bad = [k for k, v in lists.items() if not isinstance(v, list) or not all(isinstance(t, str) for t in v)]
    if bad:
        return out + [f"missing or malformed {', '.join(bad)} outputs"]
    if any(len(v) != SMOKE_ROWS for v in lists.values()):
        return out + [f"base, zero and random must each hold outputs for {SMOKE_ROWS} prompts"]
    return out + smoke_check(lists["base"], lists["zero"], lists["random"])


def vllm_smoke(cfg: dict, rows: list[dict], tok, out: Path, model_config: dict, publish: Path | None = None) -> dict:
    """Start vLLM exactly as the eval does (LoRA on), generate for SMOKE_ROWS base prompts, then the same prompts
    through a zero adapter and a small seeded random adapter, and check the outputs. The report goes to
    <out>/smoke.json and, when `publish` is given, to that file too (results/n21/smoke.json: the JSON only, never the
    adapter folders), pass or fail."""
    import json

    out = Path(out)
    zero = write_zero_adapter(cfg, out / "zero_adapter", model_config)
    rand = write_random_adapter(cfg, out / "random_adapter", model_config)
    prompts = build_prompts(rows[:SMOKE_ROWS], cfg, tok, "raw")
    passes = [Pass("base"), Pass("smoke-zero", adapter=zero), Pass("smoke-random", adapter=rand)]
    start = time.monotonic()
    outs, meta = vllm_generate(cfg, passes, {p.label: prompts for p in passes}, tok.stop_ids)
    texts = {p.label: [o["text"] for o in outs[p.label]] for p in passes}
    report = {"n": len(prompts), "problems": smoke_check(texts["base"], texts["smoke-zero"], texts["smoke-random"]),
              "base": texts["base"], "zero": texts["smoke-zero"], "random": texts["smoke-random"],
              "random_seed": RANDOM_SEED, "random_b_std": RANDOM_B_STD, "wall_s": time.monotonic() - start,
              "engine_version": meta["engine_version"], "engine_args": meta["engine_args"]}
    text = json.dumps(report, indent=2) + "\n"
    (out / "smoke.json").write_text(text)
    if publish is not None:
        Path(publish).parent.mkdir(parents=True, exist_ok=True)
        Path(publish).write_text(text)
    return report
