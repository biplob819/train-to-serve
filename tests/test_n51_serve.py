"""N5.1 multi-LoRA serving bench (t2s.serve) on ibench's pinned parts: the config, the vLLM engine command, the
mixed-adapter pool, the bench against ibench's mock, the report, its tamper cases and the slot forms."""

from __future__ import annotations

import asyncio
import copy
import json
import shutil
from pathlib import Path

import pytest
from n51_helpers import ROOT, SERVE_CONFIG, read_jsonl, recommended_slots, write_jsonl

from t2s import serve

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def small_cfg(**over) -> dict:
    cfg = serve.load_config(SERVE_CONFIG)
    cfg = copy.deepcopy(cfg)
    cfg["simulated"] = True
    cfg["serve"].update(levels=[1, 3], requests=6, warmup=2, repeats=2, timeout_s=30)
    cfg["serve"]["workload"]["max_tokens"] = 8
    for k, v in over.items():
        cfg["serve"][k] = v
    return cfg


def prompts(n: int = 8) -> list[str]:
    return [f"### Schema\nCREATE TABLE t{i} (x INT);\n### Question\nhow many {i}?\n### SQLite\n" for i in range(n)]


CRIT = {"metric": "e2e", "threshold": 0.20, "applies": None, "failed": "invalid"}


# ---------- the config ----------


def test_the_committed_serving_config_is_the_recommended_plan():
    cfg = serve.load_config(SERVE_CONFIG)
    assert cfg["simulated"] is False and cfg["train_config"] == "configs/train/lora_1gpu.yaml"
    assert list(cfg["gate"]["candidates"]) == ["run-a", "run-2gpu", "run-qlora"]
    assert cfg["gate"]["bad"] == {"label": "bad", "source": "run-a", "corruption": "noise", "scale": None, "seed": 0}
    assert {s: v["adapters"] for s, v in cfg["serve"]["setups"].items()} == {
        "base": [], "single": ["run-a"], "multi": ["run-a", "run-2gpu", "run-qlora"], "base-again": []}
    s = cfg["serve"]
    assert (s["levels"], s["requests"], s["warmup"], s["repeats"], s["workload"]["max_tokens"]) == ([1, 4, 16], 64, 8, 3, 64)
    assert "threshold" not in json.dumps(cfg), "thresholds live in the prereg's Amendment 3, never in the config"


def test_the_committed_config_agrees_with_the_drafts_recommended_slots():
    parsed = serve.parse_amendment(recommended_slots())
    assert serve.config_problems(parsed, serve.load_config(SERVE_CONFIG)) == []


@pytest.mark.parametrize("path", ["simulated", "train_config", "gate", "serve", "gate.base", "gate.candidates",
                                  "gate.bad", "gate.bad.source", "gate.bad.corruption", "gate.bad.seed",
                                  "gate.bad.scale", "gate.bad.label", "serve.engine", "serve.setups", "serve.workload",
                                  "serve.levels", "serve.requests", "serve.warmup", "serve.repeats", "serve.timeout_s",
                                  "serve.engine.gpu_memory_utilization", "serve.engine.max_model_len",
                                  "serve.engine.max_lora_rank", "serve.engine.health_timeout_s",
                                  "serve.workload.max_tokens", "serve.workload.source"])
def test_a_config_missing_a_key_is_refused(tmp_path, path):
    import yaml

    data = yaml.safe_load(SERVE_CONFIG.read_text())
    *head, last = path.split(".")
    node = data
    for k in head:
        node = node[k]
    del node[last]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(serve.ConfigError, match=last):
        serve.load_config(p)


@pytest.mark.parametrize(("path", "value", "match"), [
    ("serve.extra", 1, "extra"), ("gate.candidates.run-a.extra", 1, "extra"),
    ("serve.setups.turbo", {"adapters": []}, "turbo"), ("serve.setups.multi.adapters", ["run-x"], "run-x"),
    ("serve.setups.single.adapters", ["run-a", "run-qlora"], "single"), ("serve.setups.base.adapters", ["run-a"], "base"),
    ("serve.levels", [4, 1], "levels"), ("serve.levels", [0, 4], "levels"), ("serve.requests", 0, "requests"),
    ("serve.repeats", 0, "repeats"), ("serve.workload.max_tokens", 1, "max_tokens"),
    ("serve.workload.source", "synthetic", "source"), ("gate.bad.corruption", "zeroed", "corruption"),
    ("gate.bad.source", "run-x", "source"), ("gate.bad.label", "run-a", "label"), ("gate.base", "run-a", "base"),
])
def test_a_config_with_a_bad_value_is_refused(tmp_path, path, value, match):
    import yaml

    data = yaml.safe_load(SERVE_CONFIG.read_text())
    *head, last = path.split(".")
    node = data
    for k in head:
        node = node[k]
    node[last] = value
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(serve.ConfigError, match=match):
        serve.load_config(p)


def test_base_and_multi_setups_are_required(tmp_path):
    import yaml

    for setup in ("base", "multi"):
        data = yaml.safe_load(SERVE_CONFIG.read_text())
        del data["serve"]["setups"][setup]
        p = tmp_path / f"{setup}.yaml"
        p.write_text(yaml.safe_dump(data))
        with pytest.raises(serve.ConfigError, match=setup):
            serve.load_config(p)


# ---------- the engine command (ibench's EngineSpec) ----------


def _train_cfg():
    from t2s import train

    return train.load_config(ROOT / "configs" / "train" / "lora_1gpu.yaml")


def test_the_base_setup_starts_vllm_without_lora():
    from ibench.server import engine_command

    cfg = serve.load_config(SERVE_CONFIG)
    spec = serve.engine_spec(cfg, _train_cfg(), "base", {})
    cmd = engine_command(spec)
    assert "--enable-lora" not in cmd and "--lora-modules" not in cmd
    assert spec.model == MODEL and spec.revision == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert spec.prefix_cache is False and "--no-enable-prefix-caching" in cmd
    assert spec.max_model_len == 1024 and spec.gpu_memory_utilization == 0.85 and spec.precision == "fp16"
    assert cmd[cmd.index("--generation-config") + 1] == "vllm"


def test_the_multi_setup_loads_every_adapter_by_label(tmp_path):
    from ibench.server import engine_command

    cfg = serve.load_config(SERVE_CONFIG)
    dirs = {lab: tmp_path / lab for lab in ("run-a", "run-2gpu", "run-qlora")}
    cmd = engine_command(serve.engine_spec(cfg, _train_cfg(), "multi", dirs))
    i = cmd.index("--enable-lora")
    assert cmd[cmd.index("--max-loras") + 1] == "3" and cmd[cmd.index("--max-lora-rank") + 1] == "16"
    mods = cmd[cmd.index("--lora-modules") + 1:cmd.index("--lora-modules") + 4]
    assert mods == [f"{lab}={dirs[lab]}" for lab in ("run-a", "run-2gpu", "run-qlora")] and i > 0
    single = engine_command(serve.engine_spec(cfg, _train_cfg(), "single", dirs))
    assert single[single.index("--max-loras") + 1] == "1"
    assert single[single.index("--lora-modules") + 1:] == [f"run-a={dirs['run-a']}"]


def test_a_lora_setup_without_its_adapter_folder_is_refused(tmp_path):
    cfg = serve.load_config(SERVE_CONFIG)
    with pytest.raises(serve.ConfigError, match="run-2gpu"):
        serve.engine_spec(cfg, _train_cfg(), "multi", {"run-a": tmp_path, "run-qlora": tmp_path})


def test_the_rank_must_be_the_adapters_rank():
    cfg = serve.load_config(SERVE_CONFIG)
    cfg["serve"]["engine"]["max_lora_rank"] = 8
    with pytest.raises(serve.ConfigError, match="rank"):
        serve.engine_spec(cfg, _train_cfg(), "single", {"run-a": Path("/x")})


def test_requests_go_to_the_base_model_or_the_adapters_by_label():
    cfg = serve.load_config(SERVE_CONFIG)
    assert serve.setup_models(cfg, "base", MODEL) == [MODEL]
    assert serve.setup_models(cfg, "base-again", MODEL) == [MODEL]
    assert serve.setup_models(cfg, "single", MODEL) == ["run-a"]
    assert serve.setup_models(cfg, "multi", MODEL) == ["run-a", "run-2gpu", "run-qlora"]


# ---------- the mixed-adapter pool (ibench's send_one) ----------


def test_the_pool_keeps_the_concurrency_and_routes_round_robin(monkeypatch):
    import ibench.loadgen as lg

    seen, live, peak = [], [0], [0]

    async def fake(client, base_url, model, prompt, max_tokens, run_id, req_id, t0, api="completions", secret=None):
        live[0] += 1
        peak[0] = max(peak[0], live[0])
        seen.append((req_id, model, prompt))
        await asyncio.sleep(0.01)
        live[0] -= 1
        return lg.RequestRecord(run_id, req_id, 0.0, 3, max_tokens, 1.0, 1.0, 1.0, 1.0, 2.0, True)

    monkeypatch.setattr(serve, "send_one", fake)
    res, routes = asyncio.run(serve.mixed_closed_loop("http://x", ["a", "b", "c"], prompts(7), 3, 8, "r1",
                                                      warmup=prompts(2)))
    measured = [s for s in seen if s[2] in prompts(7)][-7:]
    assert sorted((i, m) for i, m, _ in measured) == [(i, "abc"[i % 3]) for i in range(7)]
    assert routes == ["a", "b", "c", "a", "b", "c", "a"] and peak[0] == 3
    assert [r.req_id for r in res.records] == list(range(7)) and res.warmup_sent == 2


def test_with_one_model_the_pool_sends_what_ibenchs_closed_loop_sends():
    from ibench.loadgen import closed_loop
    from ibench.mock_server import MockConfig, ProcessMockServer

    with ProcessMockServer(MockConfig(ttft_ms=2, itl_ms=1)) as srv:
        ours, routes = asyncio.run(serve.mixed_closed_loop(srv.base_url, [MODEL], prompts(5), 2, 4, "r"))
        theirs = asyncio.run(closed_loop(srv.base_url, MODEL, prompts(5), 2, 4, "r"))
    assert routes == [MODEL] * 5
    key = [(r.req_id, r.prompt_tokens, r.output_tokens, r.ok) for r in ours.records]
    assert key == [(r.req_id, r.prompt_tokens, r.output_tokens, r.ok) for r in theirs.records]


def test_the_pool_refuses_no_models_or_no_concurrency():
    with pytest.raises(ValueError):
        asyncio.run(serve.mixed_closed_loop("http://x", [], prompts(2), 1, 4, "r"))
    with pytest.raises(ValueError):
        asyncio.run(serve.mixed_closed_loop("http://x", ["a"], prompts(2), 0, 4, "r"))


# ---------- the bench against ibench's mock, the raw files and the report ----------


@pytest.fixture(scope="module")
def benched(tmp_path_factory) -> tuple[Path, dict]:
    from ibench.mock_server import MockConfig

    results = tmp_path_factory.mktemp("n51bench")
    cfg = small_cfg()
    dirs = {lab: results / "adapters" / lab for lab in cfg["gate"]["candidates"]}
    sha = {lab: f"{i}" * 64 for i, lab in enumerate(cfg["gate"]["candidates"], start=1)}
    for setup in cfg["serve"]["setups"]:
        serve.bench_setup(cfg, _train_cfg(), setup, prompts(), results, adapter_dirs=dirs, adapter_sha=sha,
                          engine="mock", mock=MockConfig(ttft_ms=3, itl_ms=1), workload_id="test-prompts")
    return results, cfg


def test_every_setup_level_and_repeat_is_an_ibench_raw_run_that_passes_ibenchs_schemas(benched):
    results, cfg = benched
    runs = read_jsonl(results / "serve_runs.jsonl")
    assert len(runs) == 4 * 2 * 2
    assert {(r["setup"], r["concurrency"], r["repeat"]) for r in runs} == {
        (s, c, k) for s in cfg["serve"]["setups"] for c in (1, 3) for k in range(2)}
    for r in runs:
        run = json.loads((results / "raw" / r["run_id"] / "run.json").read_text())
        assert run["cell"] == r["setup"] and run["concurrency"] == r["concurrency"] and run["simulated"] is True
        assert run["engine"] == "mock" and run["model"] == MODEL and run["mode"] == "closed"
        assert len(read_jsonl(results / "raw" / r["run_id"] / "requests.jsonl")) == 6
    multi = next(r for r in runs if r["setup"] == "multi")
    assert multi["routes"] == ["run-a", "run-2gpu", "run-qlora"] * 2
    assert multi["adapters"] == {lab: f"{i}" * 64 for i, lab in enumerate(["run-a", "run-2gpu", "run-qlora"], 1)}
    assert "--lora-modules" in json.loads(json.loads((results / "raw" / multi["run_id"] / "run.json").read_text())
                                          ["engine_extra_args"])
    assert serve.raw_schema_problems(results) == []


def test_the_report_gives_p50_p95_and_overhead_per_setup_and_level(benched):
    results, cfg = benched
    rep = serve.report(results, cfg, CRIT)
    assert rep["problems"] == [] and rep["simulated"] is True
    cell = rep["setups"]["multi"]["1"]
    assert cell["n_ok"] == 12 and cell["n_failed"] == 0 and cell["invalid"] == []
    for m in serve.METRICS:
        assert cell["p50"][m] > 0 and cell["p95"][m] >= cell["p50"][m]
    base = rep["setups"]["base"]["3"]["p50"]["e2e"]
    assert rep["overhead"]["multi"]["3"]["p50"]["e2e"] == pytest.approx(rep["setups"]["multi"]["3"]["p50"]["e2e"]
                                                                        / base - 1)
    assert set(rep["overhead"]) == {"single", "multi", "base-again"}
    assert rep["verdict"] in ("PASS", "FAIL") and set(rep["verdict_levels"]) == {"1", "3"}


def test_the_report_recomputes_from_the_raw_files_and_tampering_fails_the_check(benched, tmp_path):
    results, cfg = benched
    d = tmp_path / "r"
    shutil.copytree(results, d)
    serve.write(d, serve.report(d, cfg, CRIT))
    assert serve.check(d, cfg, CRIT) == []
    rid = next(r["run_id"] for r in read_jsonl(d / "serve_runs.jsonl") if r["setup"] == "multi")
    rows = read_jsonl(d / "raw" / rid / "requests.jsonl")
    rows[0]["e2e_ms"] = rows[0]["e2e_ms"] * 50
    write_jsonl(d / "raw" / rid / "requests.jsonl", rows)
    assert any("serving.json" in p for p in serve.check(d, cfg, CRIT))


def _copy(results: Path, tmp_path: Path) -> Path:
    d = tmp_path / "r"
    shutil.copytree(results, d)
    return d


def _edit_run(d: Path, setup: str, fn, level: int = 1) -> str:
    rid = next(r["run_id"] for r in read_jsonl(d / "serve_runs.jsonl") if r["setup"] == setup
               and r["concurrency"] == level)
    rows = read_jsonl(d / "raw" / rid / "requests.jsonl")
    fn(rows)
    write_jsonl(d / "raw" / rid / "requests.jsonl", rows)
    return rid


def test_a_failed_request_makes_its_level_invalid_and_the_verdict_not_pass(benched, tmp_path):
    results, cfg = benched
    d = _copy(results, tmp_path)

    def fail(rows):
        rows[1].update(ok=False, error="http 500", ttft_ms=None, itl_ms_mean=None, itl_ms_p95=None, tpot_ms=None,
                       e2e_ms=None, output_tokens=0)
    _edit_run(d, "multi", fail)
    rep = serve.report(d, cfg, CRIT)
    assert rep["setups"]["multi"]["1"]["n_failed"] == 1 and rep["setups"]["multi"]["1"]["invalid"]
    assert rep["verdict_levels"]["1"]["pass"] is None and rep["verdict"] == "invalid"
    rep2 = serve.report(d, cfg, {**CRIT, "failed": "excluded"})
    assert rep2["setups"]["multi"]["1"]["invalid"] == [] and rep2["setups"]["multi"]["1"]["n_ok"] == 11


def test_a_request_that_decoded_another_number_of_tokens_makes_its_level_invalid(benched, tmp_path):
    results, cfg = benched
    d = _copy(results, tmp_path)
    _edit_run(d, "base", lambda rows: rows[0].update(output_tokens=3))
    rep = serve.report(d, cfg, CRIT)
    assert any("output tokens" in x for x in rep["setups"]["base"]["1"]["invalid"]) and rep["verdict"] == "invalid"


def test_a_run_stopped_early_makes_its_level_invalid(benched, tmp_path):
    results, cfg = benched
    d = _copy(results, tmp_path)
    rid = next(r["run_id"] for r in read_jsonl(d / "serve_runs.jsonl") if r["setup"] == "single")
    p = d / "raw" / rid / "run.json"
    run = json.loads(p.read_text())
    run["stop_reason"] = "deadline reached"
    p.write_text(json.dumps(run))
    rep = serve.report(d, cfg, CRIT)
    level = str(run["concurrency"])
    assert any("stopped" in x for x in rep["setups"]["single"][level]["invalid"])


# Each case breaks one thing; the message of the check that must see it is asserted (L-18).
NOT_PLAN = {"missing run": "of 2 repeats (missing runs)", "twice": "listed twice", "plan": "not in the plan",
            "run id": "the run id is not", "no run.json": "no raw/", "routes": "routes are not round robin",
            "cell": "run.json cell is", "concurrency": "run.json concurrency is 99", "repeat": "run.json repeat is",
            "model": "run.json model is", "revision": "run.json model_revision is",
            "simulated": "run.json simulated is", "row simulated": "serve_runs simulated is",
            "workload": "differs from the first run's", "max_tokens": "max_tokens 9", "models": "models ['x']",
            "adapters": "adapters {'run-a'", "adapter sha": "is not a sha256", "adapter sha differs": "another run had",
            "req ids": "request ids are not", "requests": "requests, the plan sends 6",
            "config hash": "config_hash is not ibench's"}


@pytest.mark.parametrize("what", list(NOT_PLAN))
def test_a_bench_that_is_not_the_plan_is_not_comparable(benched, tmp_path, what):
    results, cfg = benched
    d = _copy(results, tmp_path)
    runs = read_jsonl(d / "serve_runs.jsonl")
    multi = [x for x in runs if x["setup"] == "multi"]
    r = multi[0]
    p = d / "raw" / r["run_id"] / "run.json"
    run = json.loads(p.read_text())
    req = d / "raw" / r["run_id"] / "requests.jsonl"
    if what == "missing run":
        runs.remove(r)
    elif what == "twice":
        runs.append(dict(r))
    elif what == "plan":
        r["setup"] = "turbo"
    elif what == "run id":
        shutil.copytree(d / "raw" / r["run_id"], d / "raw" / "n51-multi-other")
        r["run_id"] = "n51-multi-other"
    elif what == "no run.json":
        p.unlink()
    elif what == "routes":
        r["routes"] = ["run-a"] * len(r["routes"])
    elif what == "row simulated":
        r["simulated"] = False
    elif what == "max_tokens":
        r["max_tokens"] = 9
    elif what == "models":
        r["models"] = ["x"]
    elif what == "adapters":
        r["adapters"] = {"run-a": "1" * 64}
    elif what == "adapter sha":
        r["adapters"] = {**r["adapters"], "run-a": "not-a-sha"}
    elif what == "adapter sha differs":
        r["adapters"] = {**r["adapters"], "run-a": "9" * 64}
    elif what == "workload":
        run["workload_id"] = "other"
    elif what == "config hash":
        run["config_hash"] = "0" * 64
    elif what == "req ids":
        rows = read_jsonl(req)
        rows[0]["req_id"], rows[1]["req_id"] = 1, 0
        write_jsonl(req, rows)
    elif what == "requests":
        rows = read_jsonl(req)
        write_jsonl(req, rows[:-1])
    else:
        key = {"cell": "cell", "concurrency": "concurrency", "repeat": "repeat", "model": "model",
               "revision": "model_revision", "simulated": "simulated"}[what]
        run[key] = {"cell": "single", "concurrency": 99, "repeat": 1, "model": "other", "model_revision": "0" * 40,
                    "simulated": False}[key]
    if p.exists():
        p.write_text(json.dumps(run))
    write_jsonl(d / "serve_runs.jsonl", runs)
    rep = serve.report(d, cfg, CRIT)
    assert rep["verdict"] == "not comparable", rep["problems"]
    assert any(NOT_PLAN[what] in x for x in rep["problems"]), rep["problems"]


def test_a_missing_setup_raises():
    with pytest.raises(serve.MissingRun):
        serve.report(Path("/nonexistent-n51"), small_cfg(), CRIT)


def test_no_criteria_gives_no_verdict(benched):
    results, cfg = benched
    rep = serve.report(results, cfg, None)
    assert rep["verdict"] == "no criteria" and rep["verdict_levels"] == {}


def test_the_threshold_applies_to_the_listed_levels_only(benched):
    results, cfg = benched
    rep = serve.report(results, cfg, {**CRIT, "applies": [3]})
    assert set(rep["verdict_levels"]) == {"3"}


def test_the_verdict_follows_the_threshold(benched):
    results, cfg = benched
    huge = serve.report(results, cfg, {**CRIT, "threshold": 100.0})
    assert huge["verdict"] == "PASS"
    neg = serve.report(results, cfg, {**CRIT, "threshold": -0.99})
    assert neg["verdict"] == "FAIL"


@pytest.mark.parametrize("metric", serve.METRICS)
def test_the_judged_metric_is_the_slots(benched, metric):
    results, cfg = benched
    rep = serve.report(results, cfg, {**CRIT, "metric": metric})
    for c, v in rep["verdict_levels"].items():
        assert v["value"] == rep["overhead"]["multi"][c]["p50"][metric]


# ---------- slot forms ----------


def test_the_recommended_slots_parse():
    p = serve.parse_amendment(recommended_slots())
    assert p["candidates"] == ["run-a", "run-2gpu", "run-qlora"]
    assert p["bad"] == {"corruption": "noise", "source": "run-a", "scale": None}
    assert p["default_rule"] == ("highest_exec_acc", None)
    assert p["setups"] == ["base", "single", "multi", "base-again"]
    assert p["served"] == {"single": ["run-a"], "multi": ["run-a", "run-2gpu", "run-qlora"]}
    assert (p["max_tokens"], p["levels"], p["requests"], p["warmup"], p["repeats"]) == (64, [1, 4, 16], 64, 8, 3)
    assert p["criteria"] == {"metric": "e2e", "threshold": 0.2, "applies": None, "failed": "invalid"}


@pytest.mark.parametrize(("label", "value"), [
    ("Candidates", "the good ones"), ("Bad adapter", "a broken one"), ("Bad adapter", "scaled from run-a"),
    ("Setups", "base, turbo"), ("Setups", "single, multi"), ("Served adapters", "multi: run-a"),
    ("Workload", "held-out prompts, many tokens"), ("Workload", "synthetic prompts, 64 output tokens"),
    ("Concurrency levels", "low, high"), ("Requests and repeats", "lots"), ("Latency metric", "p99"),
    ("Overhead threshold", "small"), ("Overhead threshold", "at least 20%"), ("Threshold applies to", "some levels"),
    ("Failed requests", "ignored"), ("Default rule", "best"),
])
def test_a_slot_the_report_cannot_apply_is_refused_naming_it(label, value):
    slots = {**recommended_slots(), label: value}
    with pytest.raises(ValueError, match=label):
        serve.parse_amendment(slots)


@pytest.mark.parametrize(("label", "value", "match"), [
    ("Candidates", "run-a (N2.1 run-a), run-qlora (N4.1 run-qlora)", "Candidates"),
    ("Bad adapter", "negated from run-a", "Bad adapter"), ("Bad adapter", "noise from run-qlora", "Bad adapter"),
    ("Setups", "base, single, multi", "Setups"), ("Served adapters", "single: run-qlora; multi: run-a, run-2gpu, run-qlora",
                                                  "Served adapters"),
    ("Workload", "held-out prompts in committed order, 128 output tokens", "Workload"),
    ("Concurrency levels", "1, 4", "Concurrency levels"),
    ("Requests and repeats", "64 measured requests and 8 warm-up per level, 2 repeats", "Requests and repeats"),
    ("Requests and repeats", "32 measured requests and 8 warm-up per level, 3 repeats", "Requests and repeats"),
    ("Requests and repeats", "64 measured requests and 4 warm-up per level, 3 repeats", "Requests and repeats"),
    ("Threshold applies to", "levels 1, 8", "Threshold applies to"), ("Default rule", "named: run-b", "Default rule"),
])
def test_a_slot_that_disagrees_with_the_config_is_a_problem(label, value, match):
    parsed = serve.parse_amendment({**recommended_slots(), label: value})
    problems = serve.config_problems(parsed, serve.load_config(SERVE_CONFIG))
    assert any(match in p for p in problems), problems


@pytest.mark.parametrize(("value", "want"), [("every level", None), ("levels 1, 16", [1, 16]), ("levels 4", [4])])
def test_threshold_applies_forms(value, want):
    assert serve.parse_amendment({**recommended_slots(), "Threshold applies to": value})["criteria"]["applies"] == want


def test_the_criteria_come_from_the_prereg_only():
    from n51_helpers import prereg_with_n51, prereg_without_n51

    assert serve.criteria_from_prereg(prereg_without_n51()) is None
    assert serve.criteria_from_prereg((ROOT / "docs" / "prereg.md").read_text()) == CRIT, "the owner's (D-23)"
    assert serve.criteria_from_prereg(prereg_with_n51({"Overhead threshold": "at most 15%"}))["threshold"] == 0.15


# ---------- added after the first break pass (harness/mutate_n51.py): checks no test held ----------


@pytest.mark.parametrize(("path", "value", "match"), [
    ("simulated", "yes", "simulated"), ("gate.candidates", {}, "candidates"),
    ("gate.bad.scale", 2.0, "scale"), ("gate.bad.corruption", "scaled", "scale"),
])
def test_more_config_values_are_refused(tmp_path, path, value, match):
    import yaml

    data = yaml.safe_load(SERVE_CONFIG.read_text())
    *head, last = path.split(".")
    node = data
    for k in head:
        node = node[k]
    node[last] = value
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(serve.ConfigError, match=match):
        serve.load_config(p)


def test_a_bench_never_writes_over_an_earlier_one(tmp_path):
    (tmp_path / "raw" / serve.run_id("base", 1, 0)).mkdir(parents=True)
    with pytest.raises(serve.BenchError, match="already"):
        serve.bench_setup(small_cfg(), _train_cfg(), "base", prompts(), tmp_path, adapter_dirs={}, adapter_sha={},
                          engine="mock", workload_id="w")


def test_a_bench_with_too_few_prompts_is_refused(tmp_path):
    with pytest.raises(serve.ConfigError, match="prompts"):
        serve.bench_setup(small_cfg(), _train_cfg(), "base", prompts(7), tmp_path, adapter_dirs={}, adapter_sha={},
                          engine="mock", workload_id="w")
    assert not (tmp_path / "raw").exists()


# ---------- pre-run review minor 1: config_hash is ibench's, from run.json alone ----------


def _hash(run: dict) -> str:
    from ibench.cli import hashed_config
    from ibench.results import config_hash

    return config_hash(hashed_config(run))


def test_config_hash_is_ibenchs_from_run_json_per_setup_and_level_and_shared_by_repeats(benched):
    results, _cfg = benched
    by = {}
    for r in read_jsonl(results / "serve_runs.jsonl"):
        run = json.loads((results / "raw" / r["run_id"] / "run.json").read_text())
        assert run["config_hash"] == _hash(run), "ibench's convention: config_hash(hashed_config(run.json))"
        by.setdefault((r["setup"], r["concurrency"]), set()).add(run["config_hash"])
    assert all(len(v) == 1 for v in by.values()), "the repeats of one setup and level share one hash (ibench)"
    hashes = [next(iter(v)) for v in by.values()]
    assert len(set(hashes)) == len(hashes), "every setup and level has its own hash"


def test_the_same_setup_on_another_port_has_the_same_hash(tmp_path):
    from ibench.mock_server import MockConfig

    cfg = small_cfg()
    out = []
    for name in ("one", "two"):
        serve.bench_setup(cfg, _train_cfg(), "base", prompts(), tmp_path / name, adapter_dirs={}, adapter_sha={},
                          engine="mock", mock=MockConfig(ttft_ms=1, itl_ms=1), workload_id="w")
        run = json.loads((tmp_path / name / "raw" / serve.run_id("base", 1, 0) / "run.json").read_text())
        out.append(run)
    ports = [json.loads(r["engine_extra_args"]) for r in out]
    assert out[0]["config_hash"] == out[1]["config_hash"] and ports[0] == ports[1]
    c3 = json.loads((tmp_path / "one" / "raw" / serve.run_id("base", 3, 0) / "run.json").read_text())
    assert c3["config_hash"] != out[0]["config_hash"], "concurrency is in the hash"
