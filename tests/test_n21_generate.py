"""N2.1 generation: greedy and explicit on both engines (L-9), batched HF generation equals one row at a time."""
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from n21_helpers import build_tiny_hf_model, tiny_config

from t2s import data, generate, train

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "gretel_sample"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tiny_hf")
    model_dir = build_tiny_hf_model(tmp / "model")
    cfg = train.load_config(tiny_config(tmp, model_dir))
    rows = data.prepare(data.load_local(FIXTURE), seed=0, val_size=3).splits["eval"]
    return cfg, rows


def _manual_greedy(model, ids, max_new, stop):
    out = list(ids)
    with torch.no_grad():
        for _ in range(max_new):
            nxt = int(model(torch.tensor([out])).logits[0, -1].argmax())
            if nxt in stop:
                break
            out.append(nxt)
    return out[len(ids):]


def test_hf_generation_is_plain_greedy_whatever_the_model_generation_config_says(tiny):
    """Qwen2.5-Instruct's generation_config.json turns on sampling and repetition_penalty 1.1; the tiny model's makes
    them extreme. Greedy decoding must equal a hand-written argmax loop."""
    cfg, rows = tiny
    model, tok = train.build_base(cfg)
    model.eval()
    assert sorted(tok.stop_ids) == sorted({tok.eos_token_id, tok.pad_token_id}), "stop on both eos ids"
    prompts = generate.build_prompts(rows[:3], cfg, tok, "raw")
    texts = generate.hf_generate(model, tok, prompts, max_new_tokens=10, batch_size=1)
    assert len(set(texts)) == len(texts), "outputs depend on the prompt, so the comparison means something"
    for ids, text in zip(prompts, texts, strict=True):
        assert text == tok.decode(_manual_greedy(model, ids, 10, set(tok.stop_ids)))


def test_batched_left_padded_generation_equals_one_row_at_a_time(tiny):
    cfg, rows = tiny
    model, tok = train.build_base(cfg)
    prompts = generate.build_prompts(rows, cfg, tok, "raw")
    assert len({len(p) for p in prompts}) > 1, "prompts of different lengths, so padding happens"
    one = generate.hf_generate(model, tok, prompts, max_new_tokens=10, batch_size=1)
    batched = generate.hf_generate(model, tok, prompts, max_new_tokens=10, batch_size=4)
    assert len(set(one)) > 1, "a model that ignores its prompt would hide padding mistakes"
    assert batched == one
    # transformers 5 masks left padding in batched generate by itself, which hides a wrong mask here; Kaggle's
    # version may not, so check the mask that is passed: zeros exactly on the left padding.
    seen = []
    real = model.generate

    def spy(**kw):
        seen.append((kw["input_ids"].tolist(), kw["attention_mask"].tolist()))
        return real(**kw)

    model.generate = spy
    generate.hf_generate(model, tok, prompts, max_new_tokens=2, batch_size=4)
    assert any(0 in m for _, masks in seen for m in masks), "some rows were padded"
    for ids, masks in seen:
        for row, m in zip(ids, masks, strict=True):
            n_pad = len(m) - sum(m)
            assert m == [0] * n_pad + [1] * (len(m) - n_pad) and set(row[:n_pad]) <= {tok.pad_token_id}


def test_prompt_styles(tiny):
    cfg, rows = tiny
    _, tok = train.build_base(cfg)
    raw = generate.build_prompts(rows[:1], cfg, tok, "raw")[0]
    assert tok.decode(raw) == train.format_prompt(rows[0], cfg["prompt_template"])
    chat = tok.decode(generate.build_prompts(rows[:1], cfg, tok, "chat")[0])
    assert chat.startswith("<|im_start|>user\n") or "user" in chat
    assert chat.rstrip().endswith("assistant")
    with pytest.raises(ValueError):
        generate.build_prompts(rows[:1], cfg, tok, "fancy")


@pytest.mark.parametrize("spec,label,style,adapter", [
    ("base", "base", "raw", None), ("base-chat:chat", "base-chat", "chat", None),
    ("run-a=/k/runs/run-a/adapter", "run-a", "raw", Path("/k/runs/run-a/adapter")),
])
def test_pass_specs(spec, label, style, adapter):
    p = generate.parse_pass(spec)
    assert (p.label, p.style, p.adapter) == (label, style, adapter)


@pytest.mark.parametrize("bad", ["", "a:poem", "has space", "x=", "../up"])
def test_bad_pass_specs_are_refused(bad):
    with pytest.raises(ValueError):
        generate.parse_pass(bad)


class _FakeVllm:
    """Stands in for vllm: records the engine and sampling arguments and answers with a fixed completion."""

    def __init__(self, answer=None):
        """answer(prompt, lora_request) -> text; default a fixed completion."""
        self.engine_kwargs = None
        self.calls = []
        fake = self

        class LLM:
            def __init__(self, **kwargs):
                fake.engine_kwargs = kwargs

            def generate(self, prompts, sampling_params, lora_request=None, use_tqdm=True):
                fake.calls.append((prompts, sampling_params, lora_request))
                def one(prompt):
                    text = answer(prompt, lora_request) if answer else "SELECT 1;\n"
                    return types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text, token_ids=[1, 2, 3],
                                                                                finish_reason="stop")])
                return [one(pr) for pr in prompts]

        class SamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class LoRARequest:
            def __init__(self, name, int_id, path):
                self.args = (name, int_id, path)

        self.vllm = types.ModuleType("vllm")
        self.vllm.LLM, self.vllm.SamplingParams, self.vllm.__version__ = LLM, SamplingParams, "0.0-fake"
        self.lora = types.ModuleType("vllm.lora")
        self.request = types.ModuleType("vllm.lora.request")
        self.request.LoRARequest = LoRARequest


def test_vllm_engine_and_sampling_settings_are_explicit(monkeypatch, tmp_path):
    """L-9: every engine feature the run records is set explicitly, never left to vLLM's or the model's defaults."""
    fake = _FakeVllm()
    monkeypatch.setitem(sys.modules, "vllm", fake.vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", fake.lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake.request)
    cfg = train.load_config(Path(__file__).resolve().parents[1] / "configs" / "train" / "lora_1gpu.yaml")
    passes = [generate.parse_pass("base"), generate.parse_pass(f"run-a={tmp_path / 'a'}")]
    prompts = {"base": [[5, 6], [7]], "run-a": [[5, 6], [7]]}
    out, meta = generate.vllm_generate(cfg, passes, prompts, stop_ids=[151645, 151643])

    kw = fake.engine_kwargs
    assert kw["model"] == "Qwen/Qwen2.5-1.5B-Instruct" and kw["revision"] == cfg["model"]["revision"]
    assert kw["tokenizer_revision"] == cfg["model"]["revision"]
    assert kw["dtype"] == "float16", "the T4 has no bf16; Qwen's config says bfloat16"
    assert kw["enable_prefix_caching"] is False, "prefix caching set explicitly (L-9)"
    assert kw["generation_config"] == "vllm", "the model's sampling defaults must not apply"
    assert kw["enable_lora"] is True and kw["max_lora_rank"] == cfg["lora"]["r"] and kw["max_loras"] == 1
    assert kw["seed"] == 0 and kw["tensor_parallel_size"] == 1 and kw["enforce_eager"] is False
    assert kw["max_model_len"] == 1024 and kw["gpu_memory_utilization"] == 0.85

    (base_call, lora_call) = fake.calls
    assert base_call[0] == [{"prompt_token_ids": [5, 6]}, {"prompt_token_ids": [7]}], "token ids, not text"
    assert base_call[2] is None, "the base pass runs without an adapter"
    assert lora_call[2].args == ("run-a", 1, str(tmp_path / "a"))
    sp = base_call[1].kwargs
    assert sp["temperature"] == 0.0 and sp["repetition_penalty"] == 1.0 and sp["top_p"] == 1.0
    assert sp["max_tokens"] == 256 and sp["stop"] == ["###"] and sp["stop_token_ids"] == [151645, 151643]
    assert sp["seed"] == 0

    assert out["base"][0] == {"text": "SELECT 1;\n", "n_tokens": 3, "finish_reason": "stop"}
    assert meta["engine"] == "vllm" and meta["engine_version"] == "0.0-fake"
    assert meta["engine_args"]["enable_prefix_caching"] is False
    json.dumps(meta)  # recordable as JSON
