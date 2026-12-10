"""N4.1 test helpers: the real LoRA and QLoRA configs, and hand-made Kaggle-shaped N4.1 results (two run folders and
three eval passes) for the method report and the landing tool. N3.1's helpers (tiny configs, the prepared dataset,
the stand-in nvidia-smi, fake_run) are reused, not copied.

Nothing here downloads anything or needs bitsandbytes or a GPU.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import n31_helpers as h31

from t2s import baseline, evaluate

ROOT = Path(__file__).resolve().parents[1]
CFG_LORA = ROOT / "configs" / "train" / "lora_1gpu.yaml"
CFG_QLORA = ROOT / "configs" / "train" / "qlora_1gpu.yaml"
CFG_FULLFIT = ROOT / "configs" / "train" / "fullfit_0p5b.yaml"
FULLFIT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FULLFIT_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PREREG = ROOT / "docs" / "prereg.md"
N41_HEADING = "## Amendment 2: N4.1 LoRA vs QLoRA"
LORA, QLORA, BASE = "run-lora", "run-qlora", "base"
N_ROWS = 200
ENGINE = {"engine": "vllm", "engine_version": "0.34.0",
          "engine_args": {"dtype": "float16", "enable_prefix_caching": False, "enable_lora": True, "max_lora_rank": 16,
                          "seed": 0},
          "sampling": {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0, "max_tokens": 256, "seed": 0}}
RATES = {BASE: 0.62, LORA: 0.71, QLORA: 0.70}
SHA = {LORA: "a1" * 32, QLORA: "b2" * 32}


def fake_runs(results: Path, cfg_lora: dict, cfg_qlora: dict, *, steps: int = h31.STEPS,
              lora_s: float = 3.65, qlora_s: float = 4.4, ids=("20261212T080000-aaaaaaaa", "20261212T090000-bbbbbbbb"),
              quantized: bool = True) -> dict:
    """runs/run-lora and runs/run-qlora as `t2s train` writes them (N3.1's fake_run plus N4.1's method fields)."""
    from t2s import train

    out = {}
    for label, cfg, s, rid in ((LORA, cfg_lora, lora_s, ids[0]), (QLORA, cfg_qlora, qlora_s, ids[1])):
        d = h31.fake_run(results, label, cfg, world=1, s_per_step=s, run_id=rid, steps=steps)
        f = d / "train_summary.json"
        summ = json.loads(f.read_text())
        q = label == QLORA
        summ.update({"method": cfg["method"], "quant": train.quantization_kwargs(cfg), "quantized": q and quantized,
                     "linear4bit_modules": 196 if q and quantized else 0, "trainable_params": 18_464_768,
                     "adapter_sha256": SHA[label]})
        if q:
            summ["ranks"][0].update({"peak_mem_alloc_mb": 9300.0, "peak_mem_reserved_mb": 12100.0,
                                     "memory_probe_peak_mb": 9100.0})
            summ.update({"peak_mem_alloc_mb": 9300.0, "peak_mem_reserved_mb": 12100.0})
        f.write_text(json.dumps(summ, indent=2) + "\n")
        out[label] = summ
    return out


def _preds(label: str, seed: int = 0) -> list[dict]:
    rng = random.Random(f"{label}-{seed}")
    rows = []
    for i in range(N_ROWS):
        correct = 1 if rng.random() < RATES[label] else 0
        valid = 1 if correct or rng.random() < 0.8 else 0
        err = {"exec": "none" if correct else ("error" if not valid else "none"), "valid": "none" if valid else "error"}
        rows.append({"id": 1000 + i, "sql_task_type": "basic SQL" if i % 2 else "aggregation",
                     "prediction": f"SELECT {i} -- {label} {correct}", "correct": correct, "valid": valid,
                     "excluded": None, "pred_error": err})
    return rows


def fake_eval(results: Path, summaries: dict, model: str = "Qwen/Qwen2.5-1.5B-Instruct",
              revision: str | None = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306") -> None:
    """eval/<label>/ for base, run-lora and run-qlora: generations, meta (one engine), predictions, scores."""
    for label in (BASE, LORA, QLORA):
        d = Path(results) / "eval" / label
        d.mkdir(parents=True, exist_ok=True)
        preds = _preds(label)
        (d / "generations.jsonl").write_text("".join(json.dumps(
            {"id": p["id"], "text": p["prediction"] + "\n### next", "prediction": p["prediction"], "n_tokens": 12,
             "finish_reason": "stop"}) + "\n" for p in preds))
        baseline.write_jsonl(d / "predictions.jsonl", preds)
        baseline.write_json(d / "scores.json", {"label": label, **baseline.scores_from_predictions(preds, 0),
                                                "evalkit_version": evaluate.EVALKIT_VERSION})
        meta = {"label": label, "style": "raw", "adapter": None if label == BASE else f"/w/{label}/adapter",
                "adapter_sha256": None if label == BASE else summaries[label]["adapter_sha256"], "model": model,
                "model_revision": revision, "n": N_ROWS, "prompt_template": "t", "simulated": False, **ENGINE,
                "wall_s": 120.0}
        baseline.write_json(d / "meta.json", meta)
    (Path(results) / "eval" / "gpu_samples.jsonl").write_text("".join(json.dumps(
        {"run_id": "n41-eval", "t_s": float(t), "gpu_idx": 0, "util_pct": 90.0, "mem_used_mb": 12000.0,
         "power_w": 60.0}) + "\n" for t in range(3)))


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def write_rows(path: Path, items: list[dict]) -> None:
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in items))


def prereg_without_n41() -> str:
    """The committed prereg with its Amendment 2 cut off (Amendment 1 kept), so a test can add its own Amendment 2."""
    text = PREREG.read_text()
    assert text.count(N41_HEADING) == 1, "the committed prereg holds the owner's Amendment 2 once (D-18)"
    return text.split("\n" + N41_HEADING, 1)[0].rstrip() + "\n"


# Fixture values for the guard and landing tests only, not the owner's answers (those are in docs/prereg.md, D-18):
# the quality margin here (-3) differs from the owner's (-2) on purpose, so a test cannot pass by reading the wrong one.
FILLED = {
    "Methods": "LoRA and QLoRA on one T4; no full fine-tune",
    "Model": "Qwen/Qwen2.5-1.5B-Instruct at 989aa798",
    "QLoRA recipe": "NF4, double quantization, fp16 compute dtype, prepare_model_for_kbit_training",
    "Global batch": "16 (8 x 2 x 1 GPU)",
    "Steps": "1,000",
    "LoRA baseline": "re-measured in the same session",
    "Repeats": "one run of each",
    "Eval": "vLLM on the fp16 base, both adapters in one engine",
    "Memory criterion": "reported, not judged",
    "Speed criterion": "reported, not judged",
    "Quality criterion": "QLoRA minus LoRA execution accuracy: 95% paired CI lower bound at least -3 points; "
                         "QLoRA passes the promotion rule against base",
    "Target loss": "trailing 50-step mean at or below 0.2125, reported, not judged",
    "Full fine-tune": f"memory-fit probe only: {FULLFIT_MODEL} at {FULLFIT_REVISION}, reported, not judged",
    "Kaggle hours": "one session, capped at 8.33 h",
}


def amendment(slots: dict[str, str]) -> str:
    return "## Amendment 2: N4.1 LoRA vs QLoRA\n\n" + "".join(f"- **{k}**: {v}\n" for k, v in slots.items())


def tiny_fullfit_config(tmp: Path, name: str = "fullfit_tiny.yaml", **train_over) -> Path:
    """The real probe config with the tiny local model (fp32) and CPU settings, simulated, written standalone."""
    import yaml

    from t2s import fullfit

    cfg = fullfit.load_config(CFG_FULLFIT)
    cfg["simulated"] = True
    cfg["model"] = {**h31.TINY_MODEL, "dtype": "float32"}
    cfg["train"].update({**h31.TINY_TRAIN, **train_over})
    cfg["data"] = {"val_size": 3, "seed": 0, "revision": None}
    cfg["eval"] = {**cfg.get("eval", {}), "max_new_tokens": 8}
    cfg.pop("prereg_amendment", None)
    path = Path(tmp) / name
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path
