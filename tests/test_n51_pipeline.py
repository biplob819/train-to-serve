"""N5.1 on the CPU, end to end: two tiny LoRA adapters zipped as a Kaggle kernel's output, `adapters-fetch` from a
stand-in /kaggle/input, `corrupt-adapter`, three eval passes plus the bad one on HF generate, `t2s gate`, the four
serving setups against ibench's mock through `serve-bench`, and `serve-report`. The gate's promote-and-block
behaviour on real numbers comes from the committed N2.1 and N4.1 eval passes (a random tiny model scores nothing).
One module fixture runs the CLI path once; every test reads its outputs."""
from __future__ import annotations

import json
import random
import shutil
import zipfile
from pathlib import Path

import n31_helpers as h31
import n51_helpers as h
import pytest
import yaml

from t2s import gate, serve

ROOT = h.ROOT
pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
CANDIDATES = ("run-a", "run-b")


def _serve_config(tmp: Path, tiny: Path, train_results: Path) -> Path:
    data = yaml.safe_load(h.SERVE_CONFIG.read_text())
    data["simulated"] = True
    data["train_config"] = str(tiny)
    data["gate"]["candidates"] = {lab: {"node": "N2.1", "summary": str(train_results / "runs" / lab /
                                                                       "train_summary.json"),
                                        "zip": "n21_adapters.zip"} for lab in CANDIDATES}
    data["gate"]["bad"]["source"] = "run-a"
    data["serve"]["setups"] = {"base": {"adapters": []}, "single": {"adapters": ["run-a"]},
                               "multi": {"adapters": list(CANDIDATES)}, "base-again": {"adapters": []}}
    data["serve"].update(levels=[1, 2], requests=4, warmup=1, repeats=2, timeout_s=30)
    data["serve"]["workload"]["max_tokens"] = 6
    from t2s import train

    data["serve"]["engine"]["max_lora_rank"] = int(train.load_config(tiny)["lora"]["r"])  # the tiny run's rank
    p = tmp / "serve_tiny.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return p


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("n51")
    data = h31.prepared(tmp)
    tiny = h31.tiny_config(tmp, ROOT / "configs" / "train" / "lora_1gpu.yaml", "tiny.yaml")
    env = h31.env(tmp, CUDA_VISIBLE_DEVICES="")
    tr = tmp / "train"
    out = {}
    for lab in CANDIDATES:
        out[f"train-{lab}"] = h31.run_t2s(["train", "--config", str(tiny), "--label", lab, "--out", str(tmp / lab),
                                           "--data", str(data), "--results", str(tr), "--registry",
                                           str(tr / "registry.sqlite")], tmp, env)
    kernel = tmp / "input" / "train-to-serve-n21-lora-1gpu"
    kernel.mkdir(parents=True)
    with zipfile.ZipFile(kernel / "n21_adapters.zip", "w") as z:
        for lab in CANDIDATES:
            for f in sorted((tmp / lab / "adapter").iterdir()):
                if f.name == "adapter_config.json":  # the tiny model is built from a config, so peft records no
                    c = json.loads(f.read_text())    # base model name; a Hub run's adapter names its model
                    c["base_model_name_or_path"] = "tiny-qwen2-random"
                    z.writestr(f"{lab}/adapter/{f.name}", json.dumps(c))
                else:
                    z.write(f, f"{lab}/adapter/{f.name}")
    scfg = _serve_config(tmp, tiny, tr)
    res, ad = tmp / "results", tmp / "adapters"
    common = ["--serve-config", str(scfg)]
    out["fetch"] = h31.run_t2s(["adapters-fetch", *common, "--search", str(tmp / "input"), "--out", str(ad),
                                "--report", str(res / "adapters.json")], tmp, env)
    out["corrupt"] = h31.run_t2s(["corrupt-adapter", *common, "--adapters", str(ad), "--report",
                                  str(res / "bad_adapter.json")], tmp, env)
    out["gen"] = h31.run_t2s(["generate", "--config", str(tiny), "--data", str(data), "--results", str(res),
                              "--engine", "hf", "--pass", "base", *[f"--pass={lab}={ad / lab}" for lab in CANDIDATES],
                              f"--pass=bad={ad / 'bad'}"], tmp, env)
    out["gate"] = h31.run_t2s(["gate", *common, "--data", str(data), "--results", str(res), "--rule",
                               "highest_exec_acc"], tmp, env)
    for setup in ("base", "single", "multi", "base-again"):
        out[f"bench-{setup}"] = h31.run_t2s(["serve-bench", *common, "--setup", setup, "--engine", "mock",
                                             "--data", str(data), "--adapters", str(ad), "--results", str(res)],
                                            tmp, env)
    out["report"] = h31.run_t2s(["serve-report", *common, "--results", str(res)], tmp, env)
    return {"tmp": tmp, "res": res, "ad": ad, "scfg": scfg, "tiny": tiny, **out}


def _committed_gate(tmp: Path) -> tuple[dict, dict]:
    """The gate on the committed N4.1 passes, with deliberately bad candidates built from them."""
    n41 = ROOT / "results" / "n41" / "eval"
    d = tmp / "committed-eval"
    for lab in ("base", "run-lora", "run-qlora"):
        h.copy_pass(n41 / lab, d / lab)
    h.copy_pass(n41 / "base", d / "bad")  # an adapter that changes nothing: gain 0
    h.set_meta(d / "bad", adapter_sha256="f" * 64)
    h.copy_pass(n41 / "run-lora", d / "regressed")  # seeded: a quarter of the right rows turned wrong
    rows = h.read_jsonl(d / "regressed" / "predictions.jsonl")
    rng = random.Random(0)
    for x in rows:
        if x["correct"] == 1 and rng.random() < 0.25:
            x["correct"] = 0
    h.write_jsonl(d / "regressed" / "predictions.jsonl", rows)
    h.rescore(d / "regressed")
    h.set_meta(d / "regressed", adapter_sha256="e" * 64)
    sha = {lab: json.loads((ROOT / "results/n41/runs" / lab / "train_summary.json").read_text())["adapter_sha256"]
           for lab in ("run-lora", "run-qlora")}
    kw = {"base": "base", "seed": 0, "rule": "highest_exec_acc", "model": "Qwen/Qwen2.5-1.5B-Instruct",
          "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"}
    noop = gate.decide(d, candidates=["run-lora", "run-qlora"], expected={**sha, "bad": "f" * 64}, bad="bad", **kw)
    shutil.rmtree(d / "bad")
    shutil.move(d / "regressed", d / "bad")
    reg = gate.decide(d, candidates=["run-lora", "run-qlora"], expected={**sha, "bad": "e" * 64}, bad="bad", **kw)
    return noop, reg


def test_n51_pipeline_end_to_end_on_cpu(run, tmp_path):
    """TS-05's logical proof."""
    for k, p in run.items():
        if hasattr(p, "returncode"):
            assert p.returncode == 0, f"{k} failed:\n{p.stdout[-3000:]}"
    # The gate promotes the committed good adapters and blocks the deliberately bad ones.
    noop, reg = _committed_gate(tmp_path)
    for rep in (noop, reg):
        assert rep["refused"] is False and rep["verdict"] == "PASS" and rep["blocked_bad"] is True
        assert rep["decisions"]["run-lora"]["promote"] and rep["decisions"]["run-qlora"]["promote"]
        assert rep["default"] == "run-lora"
    assert "gain" in noop["decisions"]["bad"]["failed"] and reg["decisions"]["bad"]["gain"] < 0
    # The CLI chain: fetched and checked adapters, the corrupted one, the gate on the tiny model's passes.
    fetched = json.loads((run["res"] / "adapters.json").read_text())
    assert fetched["ok"] is True and set(fetched["adapters"]) == set(CANDIDATES)
    bad = json.loads((run["res"] / "bad_adapter.json").read_text())
    assert bad["source"] == "run-a" and bad["source_sha256"] == fetched["adapters"]["run-a"]["sha256"]
    assert bad["sha256"] == gate.adapter_sha256(run["ad"] / "bad") != bad["source_sha256"]
    g = json.loads((run["res"] / "gate.json").read_text())
    assert g["refused"] is False and set(g["decisions"]) == {*CANDIDATES, "bad"}
    assert g["decisions"]["bad"]["promote"] is False and g["blocked_bad"] is True
    assert (run["res"] / "serve_default.json").is_file()
    # Serving: every setup's raw runs pass ibench's schemas and serving.json follows from them.
    cfg = serve.load_config(run["scfg"])
    assert serve.raw_schema_problems(run["res"]) == []
    rep = json.loads((run["res"] / "serving.json").read_text())
    criteria = serve.criteria_from_prereg((ROOT / "docs" / "prereg.md").read_text())  # the owner's (D-23)
    assert rep["problems"] == [] and rep["simulated"] is True and rep["criteria"] == criteria
    assert rep["verdict"] in ("PASS", "FAIL") and set(rep["verdict_levels"]) == {"1", "2"}, "every level"
    assert set(rep["setups"]) == {"base", "single", "multi", "base-again"}
    assert set(rep["overhead"]["multi"]) == {"1", "2"}
    assert serve.check(run["res"], cfg, criteria) == []


def test_the_corrupted_adapter_is_a_real_peft_adapter_with_the_same_tensors(run):
    from safetensors.torch import load_file

    a = load_file(str(run["ad"] / "run-a" / "adapter_model.safetensors"))
    b = load_file(str(run["ad"] / "bad" / "adapter_model.safetensors"))
    assert set(a) == set(b) and any(".lora_B." in k for k in a)
    for k in a:
        assert a[k].shape == b[k].shape and a[k].dtype == b[k].dtype
        if ".lora_B." in k:
            assert float(b[k].norm()) == pytest.approx(float(a[k].norm()), rel=1e-4, abs=1e-6)


def test_the_bad_adapters_eval_pass_carries_its_new_sha256(run):
    meta = json.loads((run["res"] / "eval" / "bad" / "meta.json").read_text())
    assert meta["adapter_sha256"] == json.loads((run["res"] / "bad_adapter.json").read_text())["sha256"]


def test_the_multi_setup_spread_its_requests_over_both_adapters(run):
    rows = [r for r in h.read_jsonl(run["res"] / "serve_runs.jsonl") if r["setup"] == "multi"]
    assert rows and all(r["routes"] == ["run-a", "run-b", "run-a", "run-b"] for r in rows)


def test_a_second_bench_of_the_same_setup_is_refused(run):
    env = h31.env(run["tmp"], CUDA_VISIBLE_DEVICES="")
    p = h31.run_t2s(["serve-bench", "--serve-config", str(run["scfg"]), "--setup", "base", "--engine", "mock",
                     "--data", str(run["tmp"] / "data"), "--adapters", str(run["ad"]), "--results", str(run["res"])],
                    run["tmp"], env)
    assert p.returncode != 0 and "already" in p.stdout
