"""N1.1 CPU smoke: prep (fixture) -> 2-step LoRA on a tiny random model -> registry rows -> eval stub."""
import hashlib
import json
import math
from pathlib import Path

from t2s import cli, train
from t2s.registry import Registry

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "gretel_sample"
SMOKE_CONFIG = ROOT / "configs" / "train" / "smoke.yaml"


def test_cpu_smoke_pipeline_end_to_end(tmp_path):
    out = tmp_path / "smoke"
    assert cli.main(["smoke", "--source", str(FIXTURE), "--out", str(out), "--config", str(SMOKE_CONFIG)]) == 0

    manifest = json.loads((out / "data" / "manifest.json").read_text())
    assert manifest["counts"] == {"train": 9, "val": 3, "eval": 8, "eval_dropped": 5}

    cfg = train.load_config(SMOKE_CONFIG)
    assert cfg["train"]["max_steps"] == 2 and cfg["model"]["kind"] == "tiny"
    with Registry(out / "registry.sqlite") as reg:
        (run,) = reg.runs()
        assert run["data_hash"] == manifest["data_hash"]
        assert run["config_hash"] == train.config_hash(cfg)
        assert run["git_sha"] and run["simulated"] == 1
        assert (run["method"], run["model"], run["gpus"]) == ("lora", "tiny-qwen2-random", 1)

        metrics = reg.metrics(run["run_id"])
        assert [m["step"] for m in metrics] == [1, 2], "exactly two optimiser steps, each logged"
        assert all(math.isfinite(m["loss"]) and m["loss"] > 0 for m in metrics)

        (adapter,) = reg.adapters(run["run_id"])
        weights = Path(adapter["path"]) / "adapter_model.safetensors"
        assert weights.is_file() and (Path(adapter["path"]) / "adapter_config.json").is_file()
        assert adapter["sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
        assert adapter["step"] == 2

        quality = reg.quality(adapter["adapter_id"])
        assert sorted(q["metric"] for q in quality) == ["exec_acc", "valid_sql_rate"]  # one row per metric
        for q in quality:
            assert q["n"] == 8 and q["data_hash"] == manifest["data_hash"] and q["simulated"] == 1
            assert 0.0 <= q["score"] <= 100.0 and q["model"] == "tiny-qwen2-random" and q["precision"] == "fp32"
            assert q["eval_set"] == f"gretel-test-filtered@{manifest['data_hash'][:12]}"

    # Training moved the adapter: LoRA B starts at zero, so a non-zero B means the optimiser stepped.
    from safetensors.torch import load_file

    tensors = load_file(str(weights))
    lora_b = [t for k, t in tensors.items() if "lora_B" in k]
    assert lora_b and any(t.abs().sum() > 0 for t in lora_b)

    # The saved adapter is the trained model: reloading it reproduces the eval predictions exactly.
    preds = [json.loads(ln)["prediction"] for ln in (out / "eval" / "predictions.jsonl").read_text().splitlines()]
    assert len(preds) == 8
    model, tok = train.load_adapter(cfg, Path(adapter["path"]))
    eval_rows = [json.loads(ln) for ln in (out / "data" / "eval.jsonl").read_text().splitlines()]
    from t2s import evaluate

    assert evaluate.generate_predictions(model, tok, eval_rows, cfg) == preds
