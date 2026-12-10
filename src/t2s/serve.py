"""N5.1 multi-LoRA serving: the serving config, one vLLM server per setup through ibench, the closed-loop bench, and
the latency report (specs/N5.1-promotion-multilora/spec.md).

Everything that talks to an engine or writes benchmark files is ibench's, at the tag pyproject.toml pins (never
copied in): `ibench.server.EngineSpec`, `engine_command` and `EngineServer`; `ibench.loadgen.send_one`, `SAMPLING`
and `StopRule`; `ibench.gpu`'s sampler; `ibench.results.write_raw` and `RUN_FIELDS`; and `ibench.results.build` with
`ibench.schema` to validate the raw runs. t2s adds the one thing ibench does not do: a closed loop that spreads its
requests over several model names (the adapters) at a fixed concurrency, round robin (`mixed_closed_loop`).

The report pools every ok request of a setup's repeats at each level and gives p50 and p95 of end-to-end latency, time
to first token and time per output token, and each setup's overhead against base: p50(setup) / p50(base) - 1. The
verdict applies the owner's Amendment 3 (metric, threshold, levels, failed-request rule) to multi against base; no
threshold is ever read from the config. ibench is imported only inside the functions that use it, so the kernel's t2s
(installed without ibench) can still load configs and run the gate.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path

import yaml

CONFIG = "configs/serve/multilora.yaml"
SETUPS = ("base", "single", "multi", "base-again")
BASE_SETUPS = ("base", "base-again")
METRICS = ("e2e", "ttft", "tpot")
FIELD = {"e2e": "e2e_ms", "ttft": "ttft_ms", "tpot": "tpot_ms"}
LABELS = ("run-a", "run-b", "run-2gpu", "run-1gpu", "run-lora", "run-qlora")
CORRUPTIONS = ("noise", "negated", "scaled")
TOP_KEYS = ("simulated", "train_config", "gate", "serve")
GATE_KEYS = ("base", "candidates", "bad")
CANDIDATE_KEYS = ("node", "summary", "zip")
BAD_KEYS = ("label", "source", "corruption", "scale", "seed")
SERVE_KEYS = ("engine", "setups", "workload", "levels", "requests", "warmup", "repeats", "timeout_s")
ENGINE_KEYS = ("gpu_memory_utilization", "max_model_len", "max_lora_rank", "health_timeout_s")
WORKLOAD_KEYS = ("source", "max_tokens")
SETUP_KEYS = ("adapters",)
PROJECT = "train-to-serve"
_EPS = 1e-12


class ConfigError(ValueError):
    """The serving config cannot be run as written."""


class MissingRun(RuntimeError):
    """No bench has been run into this results folder."""


class BenchError(RuntimeError):
    """A bench that must not run (it would write over an earlier one)."""


# ---------- the config ----------


def _keys(d, want: tuple[str, ...], where: str) -> None:
    if not isinstance(d, dict):
        raise ConfigError(f"{where} is not a mapping")
    missing = [k for k in want if k not in d]
    extra = [k for k in d if k not in want]
    if missing or extra:
        raise ConfigError(f"{where}: missing keys {missing}, unknown keys {extra}")


def _int(v, where: str, low: int) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v < low:
        raise ConfigError(f"{where} is {v!r}, expected an integer of at least {low}")
    return v


def validate(data: dict) -> dict:
    _keys(data, TOP_KEYS, "the serving config")
    if not isinstance(data["simulated"], bool):
        raise ConfigError(f"simulated is {data['simulated']!r}, expected true or false")
    g = data["gate"]
    _keys(g, GATE_KEYS, "gate")
    cands = g["candidates"]
    if not isinstance(cands, dict) or not cands:
        raise ConfigError("gate.candidates must name at least one adapter")
    for lab, c in cands.items():
        _keys(c, CANDIDATE_KEYS, f"gate.candidates.{lab}")
    if g["base"] in cands or not isinstance(g["base"], str):
        raise ConfigError(f"gate.base {g['base']!r} must be the base pass's label, not a candidate")
    b = g["bad"]
    _keys(b, BAD_KEYS, "gate.bad")
    if b["label"] in cands or b["label"] == g["base"]:
        raise ConfigError(f"gate.bad.label {b['label']!r} must differ from the base and every candidate")
    if b["source"] not in cands:
        raise ConfigError(f"gate.bad.source {b['source']!r} is not a candidate")
    if b["corruption"] not in CORRUPTIONS:
        raise ConfigError(f"gate.bad.corruption {b['corruption']!r} is not one of {CORRUPTIONS}")
    if (b["corruption"] == "scaled") != (b["scale"] is not None):
        raise ConfigError(f"gate.bad.scale {b['scale']!r}: a number for a scaled corruption, null otherwise")
    _int(b["seed"], "gate.bad.seed", 0)
    s = data["serve"]
    _keys(s, SERVE_KEYS, "serve")
    _keys(s["engine"], ENGINE_KEYS, "serve.engine")
    _keys(s["workload"], WORKLOAD_KEYS, "serve.workload")
    if s["workload"]["source"] != "held-out":
        raise ConfigError(f"serve.workload.source {s['workload']['source']!r}: only 'held-out' is built")
    _int(s["workload"]["max_tokens"], "serve.workload.max_tokens", 2)  # time per token needs two tokens
    setups = s["setups"]
    if not isinstance(setups, dict):
        raise ConfigError("serve.setups is not a mapping")
    for name, v in setups.items():
        if name not in SETUPS:
            raise ConfigError(f"serve.setups.{name}: unknown setup (known: {SETUPS})")
        _keys(v, SETUP_KEYS, f"serve.setups.{name}")
        ads = v["adapters"]
        if not isinstance(ads, list) or len(set(ads)) != len(ads):
            raise ConfigError(f"serve.setups.{name}.adapters must be a list of distinct labels")
        unknown = [a for a in ads if a not in cands]
        if unknown:
            raise ConfigError(f"serve.setups.{name}.adapters {unknown} are not candidates")
        want = {"single": "exactly 1", "multi": "at least 2"}.get(name, "none")
        n = len(ads)
        if (name in BASE_SETUPS and n) or (name == "single" and n != 1) or (name == "multi" and n < 2):
            raise ConfigError(f"serve.setups.{name} loads {n} adapters, expected {want}")
    for req in ("base", "multi"):
        if req not in setups:
            raise ConfigError(f"serve.setups must have {req}")
    levels = s["levels"]
    if (not isinstance(levels, list) or not levels or any(not isinstance(c, int) or isinstance(c, bool) or c < 1
                                                          for c in levels) or levels != sorted(set(levels))):
        raise ConfigError(f"serve.levels {levels!r} must be distinct positive integers, increasing")
    _int(s["requests"], "serve.requests", 1)
    _int(s["warmup"], "serve.warmup", 0)
    _int(s["repeats"], "serve.repeats", 1)
    if not isinstance(s["timeout_s"], int | float) or s["timeout_s"] <= 0:
        raise ConfigError(f"serve.timeout_s {s['timeout_s']!r} must be a positive number")
    return data


def load_config(path: Path | str) -> dict:
    return validate(yaml.safe_load(Path(path).read_text()))


def load_train_config(cfg: dict, root: Path | None = None) -> dict:
    """The train config the serving config names (relative to the repo root unless absolute): model, revision, LoRA
    rank, prompt template and eval settings."""
    from t2s import train

    p = Path(cfg["train_config"])
    return train.load_config(p if p.is_absolute() else Path(root or train.ROOT) / p)


def setup_models(cfg: dict, setup: str, model: str) -> list[str]:
    """The model names a setup's requests go to: the base model, or the adapters' labels (vLLM's --lora-modules)."""
    return [model] if setup in BASE_SETUPS else list(cfg["serve"]["setups"][setup]["adapters"])


def engine_spec(cfg: dict, train_cfg: dict, setup: str, adapter_dirs: dict, engine: str = "vllm"):
    """ibench's EngineSpec for one setup: fp16, prefix caching off, vLLM's neutral sampling defaults, the model's
    revision, the eval's context length and memory share, and for a LoRA setup its adapters by label."""
    from ibench.server import EngineSpec

    e = cfg["serve"]["engine"]
    rank = int(train_cfg["lora"]["r"])
    if int(e["max_lora_rank"]) != rank:
        raise ConfigError(f"serve.engine.max_lora_rank {e['max_lora_rank']} is not the adapters' rank {rank}")
    extra = ["--seed", str(int(train_cfg["eval"].get("seed", 0)))]
    if setup not in BASE_SETUPS:
        ads = cfg["serve"]["setups"][setup]["adapters"]
        missing = [a for a in ads if a not in adapter_dirs]
        if missing:
            raise ConfigError(f"setup {setup}: no adapter folder for {missing}")
        extra += ["--enable-lora", "--max-loras", str(len(ads)), "--max-lora-rank", str(rank), "--lora-modules",
                  *[f"{a}={adapter_dirs[a]}" for a in ads]]
    m = train_cfg["model"]
    return EngineSpec(engine=engine, model=m["name"], precision="fp16", tp_size=1, port=0, prefix_cache=False,
                      extra_args=extra, revision=m.get("revision"), max_model_len=int(e["max_model_len"]),
                      gpu_memory_utilization=float(e["gpu_memory_utilization"]), generation_config="vllm")


def held_out_prompts(train_cfg: dict, rows: list[dict], n: int) -> list[str]:
    """The raw-template prompts of the first n held-out rows, in the committed order."""
    from t2s.train import format_prompt

    if len(rows) < n:
        raise ConfigError(f"{n} prompts needed, the prepared held-out set has {len(rows)} rows")
    return [format_prompt(r, train_cfg["prompt_template"]) for r in rows[:n]]


# ---------- the mixed-adapter closed loop ----------


def send_one(*args, **kwargs):
    """ibench.loadgen.send_one (one streamed request, timed, never raising)."""
    from ibench.loadgen import send_one as _send_one

    return _send_one(*args, **kwargs)


async def _pool(client, base_url: str, models: list[str], prompts: list[str], concurrency: int, max_tokens: int,
                run_id: str, stop) -> tuple[list, float, float, list[str]]:
    queue: asyncio.Queue = asyncio.Queue()
    for item in enumerate(prompts):
        queue.put_nowait(item)
    records, routes = [], {}
    t0, t0_unix = time.perf_counter(), time.time()

    async def worker() -> None:
        while True:
            try:
                i, prompt = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            if stop is not None and stop.check():
                return
            model = models[i % len(models)]
            routes[i] = model
            rec = await send_one(client, base_url, model, prompt, max_tokens, run_id, i, t0, "completions", None)
            records.append(rec)
            if stop is not None:
                stop.record(rec.ok)

    await asyncio.gather(*(worker() for _ in range(min(concurrency, len(prompts)))))
    records.sort(key=lambda r: r.req_id)
    return records, t0, t0_unix, [routes[r.req_id] for r in records]


async def mixed_closed_loop(base_url: str, models: list[str], prompts: list[str], concurrency: int, max_tokens: int,
                            run_id: str, *, timeout_s: float = 300.0, warmup=(), stop=None):
    """ibench's closed loop (exactly `concurrency` requests in flight until every prompt is sent; warm-up prompts
    discarded), with request i sent to models[i % len(models)]. Returns ibench's ClosedLoopResult and the model of
    each measured request, in request order."""
    import httpx
    from ibench.loadgen import ClosedLoopResult

    if not models:
        raise ValueError("at least one model name is needed")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), limits=limits) as client:
        warm = []
        if warmup:
            warm, _, _, _ = await _pool(client, base_url, models, list(warmup), concurrency, max_tokens,
                                        f"{run_id}-warmup", stop)
        records, t0, t0_unix, routes = await _pool(client, base_url, models, list(prompts), concurrency, max_tokens,
                                                   run_id, stop)
    res = ClosedLoopResult(records, warmup_sent=len(warm), warmup_failed=sum(not r.ok for r in warm), t0_perf=t0,
                           t0_unix=t0_unix, stop_reason=stop.reason if stop else None)
    return res, routes


# ---------- the bench ----------


def run_id(setup: str, concurrency: int, repeat: int) -> str:
    return f"n51-{setup}-c{concurrency}-r{repeat}"


RUN_ID = re.compile(r"n51-(?P<setup>base-again|base|single|multi)-c(?P<c>[1-9]\d*)-r(?P<r>\d+)")


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _sha_text(items) -> str:
    return hashlib.sha256(json.dumps(list(items)).encode()).hexdigest()


def run_config_hash(run: dict) -> str:
    """config_hash as `ibench bench` computes it: ibench.results.config_hash over ibench.cli.hashed_config(run.json),
    so ibench's tools that group runs by it (spread, land) see one configuration per setup and level."""
    from ibench.cli import hashed_config
    from ibench.results import config_hash

    return config_hash(hashed_config(run))


def bench_setup(cfg: dict, train_cfg: dict, setup: str, prompts: list[str], results: Path, *, adapter_dirs: dict,
                adapter_sha: dict, engine: str = "vllm", mock=None, deadline_s: float | None = None,
                provider: str = "local", workload_id: str, git_sha: str | None = None,
                log_dir: Path | None = None) -> tuple[list[str], str | None]:
    """One engine start for `setup`, then every level and repeat as an ibench raw run, each written as it finishes.
    Returns the run ids and the stop reason (None when every run finished). The engine's log goes to `log_dir`
    (default: a folder next to the results, never inside them: on Kaggle the notebook passes WORK)."""
    from ibench import results as ibr
    from ibench.gpu import GpuSampler, default_reader, detect_gpu
    from ibench.loadgen import MAX_CONSECUTIVE_FAILURES, StopRule, sampling_json
    from ibench.server import EngineServer, prefix_cache_flag

    from t2s import train

    if setup not in cfg["serve"]["setups"]:
        raise ConfigError(f"setup {setup!r} is not in the serving config ({list(cfg['serve']['setups'])})")
    results = Path(results)
    s = cfg["serve"]
    n, w, max_tokens = int(s["requests"]), int(s["warmup"]), int(s["workload"]["max_tokens"])
    ids = [run_id(setup, c, k) for c in s["levels"] for k in range(int(s["repeats"]))]
    done = [i for i in ids if (results / "raw" / i).exists()]
    if done:
        raise BenchError(f"setup {setup} was already benched into {results} ({done[0]} exists): never written over")
    if len(prompts) < n + w:
        raise ConfigError(f"{n + w} prompts needed ({n} measured, {w} warm-up), got {len(prompts)}")
    measured, warm = list(prompts[:n]), list(prompts[n:n + w])
    spec = engine_spec(cfg, train_cfg, setup, adapter_dirs, engine)
    model = train_cfg["model"]["name"]
    models = setup_models(cfg, setup, model)
    adapters = {a: adapter_sha[a] for a in cfg["serve"]["setups"][setup]["adapters"]}
    simulated = engine == "mock" or cfg["simulated"] is not False
    info = detect_gpu(use=1) if engine != "mock" else None
    reader = default_reader(list(info.indices)) if info else None
    logs = Path(log_dir) if log_dir else results.parent / f"{results.name}-engine-logs"
    server = EngineServer(spec, logs / f"{setup}.log", mock_config=mock,
                          health_timeout_s=float(s["engine"]["health_timeout_s"]))
    stop = StopRule(max_consecutive_failures=MAX_CONSECUTIVE_FAILURES,
                    deadline=time.monotonic() + deadline_s if deadline_s else None, alive=server.alive)
    written: list[str] = []
    with server:
        for c in s["levels"]:
            for k in range(int(s["repeats"])):
                rid = run_id(setup, c, k)
                sampler = GpuSampler(reader, 1.0) if reader else None
                if sampler:
                    sampler.start()
                started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                res, routes = asyncio.run(mixed_closed_loop(server.base_url, models, measured, c, max_tokens, rid,
                                                            timeout_s=float(s["timeout_s"]), warmup=warm, stop=stop))
                samples = sampler.stop() if sampler else []
                run = {
                    "run_id": rid, "project": PROJECT, "started_at": started, "git_sha": git_sha or train.git_sha(),
                    "provider": provider, "gpu_name": info.name if info else "none",
                    "gpu_count": info.count if info else 0, "driver": info.driver if info else "n/a",
                    "cuda": info.cuda if info else "n/a", "engine": spec.engine, "engine_version": server.version,
                    "model": model, "precision": spec.precision, "tp_size": spec.tp_size,
                    "prefix_cache": spec.prefix_cache, "spec_decode": "off", "workload_id": workload_id,
                    "cell": setup, "mode": "closed", "concurrency": c, "arrival_rate_rps": None, "repeat": k,
                    "seed": int(train_cfg["eval"].get("seed", 0)), "config_hash": None,
                    "simulated": simulated, "model_revision": spec.revision, "max_model_len": spec.max_model_len,
                    "gpu_memory_utilization": spec.gpu_memory_utilization,
                    "generation_config": spec.recorded_generation_config(),
                    "prefix_cache_flag": prefix_cache_flag(server.command),
                    "engine_extra_args": json.dumps(spec.extra_args), "api": "completions",
                    "sampling": sampling_json(), "warmup_requests": w, "requests": n, "workload_version": 1,
                    "gpu_index": ",".join(str(i) for i in info.indices) if info else None,
                    "host_gpu_count": info.host_count if info else None, "warmup_failed": res.warmup_failed,
                    "stop_reason": res.stop_reason, "measured_t0_unix": res.t0_unix,
                    "sampler_t0_unix": sampler.t0_unix if sampler else None,
                    "measured_offset_s": res.t0_perf - sampler.t0_perf if sampler else None,
                    "gpu_sampler_error": (sampler.last_error or None) if sampler else None,
                    "gpu_sampler_failures": sampler.failures if sampler else None, "speculative_config": None,
                }
                # ibench's convention (ibench.cli.hashed_config): the hash covers the run.json fields that shape the
                # result (cell, concurrency, engine args, workload, ...), never the repeat, the port or the session.
                run["config_hash"] = run_config_hash(run)
                ibr.check_raw_row({"schema_version": ibr.SCHEMA_VERSION, **run}, ibr.RUN_FIELDS, f"{rid}/run.json",
                                  ibr.RUN_OPTIONAL)
                ibr.write_raw(results, run, res.records, [{"run_id": rid, **x} for x in samples])
                row = {"run_id": rid, "setup": setup, "concurrency": c, "repeat": k, "max_tokens": max_tokens,
                       "models": models, "adapters": adapters, "routes": routes,
                       "prompts_sha256": _sha_text(measured), "simulated": simulated}
                with (results / "serve_runs.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                written.append(rid)
                print(json.dumps({"run": rid, "ok": sum(r.ok for r in res.records), "n": len(res.records),
                                  "stop_reason": res.stop_reason}), flush=True)
                if res.stop_reason:
                    return written, res.stop_reason
    return written, None


# ---------- the report ----------


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]  # the formula ibench.loadgen uses


def _num(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def _cell(runs: list[tuple[dict, dict, list[dict]]], max_tokens: int, failed_rule: str) -> dict:
    ok = [q for _, _, reqs in runs for q in reqs if q.get("ok") is True]
    failed = sum(1 for _, _, reqs in runs for q in reqs if q.get("ok") is not True)
    invalid = []
    for row, run, _reqs in runs:
        if run.get("stop_reason"):
            invalid.append(f"run {row['run_id']} stopped early: {run['stop_reason']}")
    if failed and failed_rule == "invalid":
        invalid.append(f"{failed} failed requests")
    off = sum(1 for q in ok if q.get("output_tokens") != max_tokens)
    if off:
        invalid.append(f"{off} ok requests decoded other than {max_tokens} output tokens")
    p50, p95 = {}, {}
    for m in METRICS:
        vals = [q[FIELD[m]] for q in ok if _num(q.get(FIELD[m]))]
        p50[m] = statistics.median(vals) if vals else None
        p95[m] = _p95(vals)
    tps = []
    for _, _, reqs in runs:
        good = [q for q in reqs if q.get("ok") is True and _num(q.get("e2e_ms"))]
        if good:
            span = max(q["start_s"] + q["e2e_ms"] / 1000 for q in good) - min(q["start_s"] for q in good)
            if span > 0:
                tps.append(sum(q["output_tokens"] for q in good) / span)
    return {"n_ok": len(ok), "n_failed": failed, "runs": [row["run_id"] for row, _, _ in runs], "p50": p50,
            "p95": p95, "output_tokens_per_s": statistics.fmean(tps) if tps else None, "invalid": invalid}


def _ratio(a, b):
    return a / b - 1 if _num(a) and _num(b) and b > 0 else None


def report(results: Path, cfg: dict, criteria: dict | None, train_cfg: dict | None = None) -> dict:
    """serving.json from the raw runs. `train_cfg` gives the model and revision every run must carry; by default it is
    read from the config's train_config (the landing passes the one at the tag)."""
    results = Path(results)
    f = results / "serve_runs.jsonl"
    if not f.is_file():
        raise MissingRun(f"no serve_runs.jsonl in {results}: no setup has been benched")
    rows = _read_jsonl(f)
    s = cfg["serve"]
    levels, repeats, n = list(s["levels"]), int(s["repeats"]), int(s["requests"])
    max_tokens = int(s["workload"]["max_tokens"])
    want_sim = cfg["simulated"] is not False
    problems: list[str] = []
    loaded: dict[tuple[str, int], list] = {}
    seen: set[str] = set()
    first_workload = None
    labels_sha: dict[str, str] = {}
    model = revision = None
    try:
        tc = train_cfg if train_cfg is not None else load_train_config(cfg)
        model, revision = tc["model"]["name"], tc["model"].get("revision")
    except Exception as exc:  # noqa: BLE001 - reported, never a crash
        problems.append(f"the train config {cfg['train_config']!r} cannot be read ({type(exc).__name__})")
    for row in rows:
        rid = row.get("run_id")
        if rid in seen:
            problems.append(f"{rid}: listed twice in serve_runs.jsonl")
            continue
        seen.add(rid)
        setup, c, k = row.get("setup"), row.get("concurrency"), row.get("repeat")
        if setup not in s["setups"] or c not in levels or not isinstance(k, int) or not 0 <= k < repeats:
            problems.append(f"{rid}: setup {setup!r}, level {c!r}, repeat {k!r} are not in the plan")
            continue
        if rid != run_id(setup, c, k):
            problems.append(f"{rid}: the run id is not {run_id(setup, c, k)}")
        d = results / "raw" / str(rid)
        if not (d / "run.json").is_file():
            problems.append(f"{rid}: no raw/{rid}/run.json")
            continue
        run = json.loads((d / "run.json").read_text())
        reqs = _read_jsonl(d / "requests.jsonl") if (d / "requests.jsonl").is_file() else []
        for key, want in (("cell", setup), ("concurrency", c), ("repeat", k), ("model", model),
                          ("model_revision", revision), ("simulated", want_sim)):
            if run.get(key) != want:
                problems.append(f"{rid}: run.json {key} is {run.get(key)!r}, expected {want!r}")
        if row.get("simulated") is not want_sim:
            problems.append(f"{rid}: serve_runs simulated is {row.get('simulated')!r}, expected {want_sim!r}")
        workload = (run.get("workload_id"), row.get("prompts_sha256"))
        first_workload = first_workload or workload
        if workload != first_workload:
            problems.append(f"{rid}: workload {workload} differs from the first run's {first_workload}")
        if row.get("max_tokens") != max_tokens:
            problems.append(f"{rid}: max_tokens {row.get('max_tokens')!r}, the config says {max_tokens}")
        models = setup_models(cfg, setup, model)
        if row.get("models") != models:
            problems.append(f"{rid}: models {row.get('models')!r}, the setup serves {models}")
        ads = row.get("adapters")
        if not isinstance(ads, dict) or list(ads) != list(s["setups"][setup]["adapters"]):
            problems.append(f"{rid}: adapters {ads!r}, the setup loads {s['setups'][setup]['adapters']}")
        else:
            for a, sha in ads.items():
                if not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
                    problems.append(f"{rid}: adapter {a} sha256 {sha!r} is not a sha256")
                elif labels_sha.setdefault(a, sha) != sha:
                    problems.append(f"{rid}: adapter {a} has sha256 {sha}, another run had {labels_sha[a]}")
        if [q.get("req_id") for q in reqs] != list(range(len(reqs))):
            problems.append(f"{rid}: request ids are not 0..{len(reqs) - 1}")
        try:
            if run.get("config_hash") != run_config_hash(run):
                problems.append(f"{rid}: run.json config_hash is not ibench's hash of its fields")
        except KeyError as exc:
            problems.append(f"{rid}: run.json lacks {exc} (config_hash cannot be checked)")
        if not run.get("stop_reason") and len(reqs) != n:
            problems.append(f"{rid}: {len(reqs)} requests, the plan sends {n}")
        if row.get("routes") != [models[q.get("req_id", -1) % len(models)] for q in reqs]:
            problems.append(f"{rid}: routes are not round robin over {models}")
        loaded.setdefault((setup, c), []).append((row, run, reqs))
    failed_rule = (criteria or {}).get("failed", "invalid")
    setups_out: dict = {}
    for setup in s["setups"]:
        setups_out[setup] = {}
        for c in levels:
            runs = sorted(loaded.get((setup, c), []), key=lambda t: t[0]["repeat"])
            if len(runs) != repeats:
                problems.append(f"{setup} at concurrency {c}: {len(runs)} of {repeats} repeats (missing runs)")
            if runs:
                setups_out[setup][str(c)] = _cell(runs, max_tokens, failed_rule)
    overhead: dict = {}
    for setup in s["setups"]:
        if setup == "base":
            continue
        overhead[setup] = {}
        for c in levels:
            a, b = setups_out.get(setup, {}).get(str(c)), setups_out.get("base", {}).get(str(c))
            if a and b:
                overhead[setup][str(c)] = {q: {m: _ratio(a[q][m], b[q][m]) for m in METRICS} for q in ("p50", "p95")}
    verdict_levels: dict = {}
    if problems:
        verdict = "not comparable"
    elif criteria is None:
        verdict = "no criteria"
    else:
        apply = criteria.get("applies") or levels
        for c in apply:
            m, b = setups_out["multi"].get(str(c)), setups_out["base"].get(str(c))
            invalid = (b or {}).get("invalid", []) + (m or {}).get("invalid", [])
            value = overhead["multi"].get(str(c), {}).get("p50", {}).get(criteria["metric"])
            ok = None if invalid or value is None else value <= criteria["threshold"] + _EPS
            verdict_levels[str(c)] = {"value": value, "pass": ok, "invalid": invalid}
        if any(v["pass"] is None for v in verdict_levels.values()):
            verdict = "invalid"
        else:
            verdict = "PASS" if all(v["pass"] for v in verdict_levels.values()) else "FAIL"
    simulated = want_sim or any(r[1].get("simulated") is not False for v in loaded.values() for r in v)
    return {"problems": problems, "verdict": verdict, "verdict_levels": verdict_levels, "criteria": criteria,
            "setups": setups_out, "overhead": overhead, "levels": levels, "repeats": repeats, "requests": n,
            "max_tokens": max_tokens, "simulated": simulated, "judged_setup": "multi",
            "metric": ("p50 and p95 over every ok request of a setup's repeats at a level (pooled); overhead = "
                       "p50(setup) / p50(base) - 1; e2e = send to end of stream, ttft = to the first text chunk, "
                       "tpot = (last chunk - first chunk) / (output tokens - 1), client side (ibench)")}


def write(results: Path, rep: dict) -> None:
    from t2s import baseline

    baseline.write_json(Path(results) / "serving.json", rep)


def check(results: Path, cfg: dict, criteria: dict | None, train_cfg: dict | None = None) -> list[str]:
    """The committed serving.json against a report recomputed from the raw runs ([] when they agree)."""
    from t2s import scaling

    f = Path(results) / "serving.json"
    if not f.is_file():
        return ["no serving.json"]
    try:
        fresh = json.loads(json.dumps(report(results, cfg, criteria, train_cfg)))
    except MissingRun as exc:
        return [str(exc)]
    out: list[str] = []
    scaling._diff(json.loads(f.read_text()), fresh, "", out, "serving.json")
    return out


def raw_schema_problems(results: Path) -> list[str]:
    """Every raw run through ibench.results.build (raw types, then the pinned pandera schemas), in a scratch copy so
    nothing is written into the results folder."""
    import shutil
    import tempfile

    from ibench import results as ibr

    raw = Path(results) / "raw"
    if not raw.is_dir():
        return ["no raw runs"]
    with tempfile.TemporaryDirectory(prefix="t2s-n51-ibench-") as d:
        shutil.copytree(raw, Path(d) / "raw")
        try:
            ibr.build(Path(d))
        except Exception as exc:  # noqa: BLE001 - any refusal is the finding
            return [f"ibench: {type(exc).__name__}: {str(exc)[:2000]}"]
    return []


# ---------- Amendment 3's slots ----------


def _clean(v: str) -> str:
    return v.strip().rstrip(".").strip()


def _ints(v: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", v)]


def parse_amendment(slots: dict[str, str]) -> dict:
    """Amendment 3's slots as the guard and the report apply them; ValueError naming the slot for any other form
    (specs/N5.1-promotion-multilora/spec.md, "Slot forms")."""
    from t2s import gate

    def bad(label: str, form: str):
        return ValueError(f"slot '{label}' ({slots[label]!r}) is not {form} (spec.md, Slot forms)")

    out: dict = {}
    cands = re.findall(r"([\w-]+) \(N\d\.\d [\w-]+\)", slots["Candidates"])
    if not cands or any(c not in LABELS for c in cands):
        raise bad("Candidates", "'<label> (N<x>.1 <run>)', comma separated")
    out["candidates"] = cands
    v = _clean(slots["Bad adapter"])
    if m := re.match(r"(noise|negated) from ([\w-]+)\b", v):
        out["bad"] = {"corruption": m.group(1), "source": m.group(2), "scale": None}
    elif m := re.match(r"scaled (\d+(?:\.\d+)?)x from ([\w-]+)\b", v):
        out["bad"] = {"corruption": "scaled", "source": m.group(2), "scale": float(m.group(1))}
    else:
        raise bad("Bad adapter", "'noise from <label>', 'negated from <label>' or 'scaled <k>x from <label>'")
    try:
        out["default_rule"] = gate.parse_default_rule(slots["Default rule"].split("(")[0])
    except ValueError as exc:
        raise ValueError(str(exc)) from None
    setups = [x.strip() for x in _clean(slots["Setups"]).split(",")]
    if any(x not in SETUPS for x in setups) or "base" not in setups or "multi" not in setups:
        raise bad("Setups", f"setup names from {SETUPS} with base and multi")
    out["setups"] = setups
    served = {}
    for part in _clean(slots["Served adapters"]).split(";"):
        m = re.fullmatch(r"\s*(single|multi):\s*([\w\s,-]+)", part)
        if not m:
            raise bad("Served adapters", "'single: <label>; multi: <label>, <label>, ...'")
        served[m.group(1)] = [x.strip() for x in m.group(2).split(",") if x.strip()]
    if "multi" not in served or len(served["multi"]) < 2 or len(served.get("single", ["x"])) != 1:
        raise bad("Served adapters", "'single: <label>; multi: <label>, <label>, ...'")
    out["served"] = served
    w = slots["Workload"]
    m = re.search(r"(\d+) output tokens", w)
    if "held-out prompts" not in w or not m:
        raise bad("Workload", "'held-out prompts ..., <n> output tokens'")
    out["max_tokens"] = int(m.group(1))
    levels = _ints(slots["Concurrency levels"])
    if not levels or re.search(r"[A-Za-z]", slots["Concurrency levels"]):
        raise bad("Concurrency levels", "integers, comma separated")
    out["levels"] = levels
    m = re.fullmatch(r"(\d+) measured requests and (\d+) warm-up per level, (\d+) repeats",
                     _clean(slots["Requests and repeats"]))
    if not m:
        raise bad("Requests and repeats", "'<n> measured requests and <w> warm-up per level, <r> repeats'")
    out["requests"], out["warmup"], out["repeats"] = (int(x) for x in m.groups())
    metric = re.match(r"\s*(e2e|ttft|tpot)\b", slots["Latency metric"])
    if not metric:
        raise bad("Latency metric", "e2e, ttft or tpot")
    th = re.fullmatch(r"at most (\d+(?:\.\d+)?)\s*%", _clean(slots["Overhead threshold"]))
    if not th:
        raise bad("Overhead threshold", "'at most N%'")
    ap = _clean(slots["Threshold applies to"])
    if ap == "every level":
        applies = None
    elif m := re.fullmatch(r"levels ([\d,\s]+)", ap):
        applies = _ints(m.group(1))
    else:
        raise bad("Threshold applies to", "'every level' or 'levels <list>'")
    fr = _clean(slots["Failed requests"])
    if fr == "a level with any failed request is invalid":
        failed = "invalid"
    elif fr == "failed requests are reported and excluded":
        failed = "excluded"
    else:
        raise bad("Failed requests", "'a level with any failed request is invalid' or 'failed requests are reported "
                                     "and excluded'")
    out["criteria"] = {"metric": metric.group(1), "threshold": round(float(th.group(1)) / 100, 9),
                       "applies": applies, "failed": failed}
    return out


def config_problems(parsed: dict, cfg: dict) -> list[str]:
    """Where the parsed Amendment 3 and the serving config disagree ([] when they agree)."""
    p = []
    g, s = cfg["gate"], cfg["serve"]
    if parsed["candidates"] != list(g["candidates"]):
        p.append(f"slot 'Candidates' {parsed['candidates']} is not the config's {list(g['candidates'])}")
    want_bad = {"corruption": g["bad"]["corruption"], "source": g["bad"]["source"],
                "scale": None if g["bad"]["scale"] is None else float(g["bad"]["scale"])}
    if parsed["bad"] != want_bad:
        p.append(f"slot 'Bad adapter' {parsed['bad']} is not the config's {want_bad}")
    rule, named = parsed["default_rule"]
    if rule == "named" and named not in g["candidates"]:
        p.append(f"slot 'Default rule' names {named!r}, which is not a candidate")
    if parsed["setups"] != list(s["setups"]):
        p.append(f"slot 'Setups' {parsed['setups']} is not the config's {list(s['setups'])}")
    want_served = {k: s["setups"][k]["adapters"] for k in ("single", "multi") if k in s["setups"]}
    if parsed["served"] != want_served:
        p.append(f"slot 'Served adapters' {parsed['served']} is not the config's {want_served}")
    if parsed["max_tokens"] != s["workload"]["max_tokens"]:
        p.append(f"slot 'Workload' says {parsed['max_tokens']} output tokens, the config "
                 f"{s['workload']['max_tokens']}")
    if parsed["levels"] != s["levels"]:
        p.append(f"slot 'Concurrency levels' {parsed['levels']} is not the config's {s['levels']}")
    if (parsed["requests"], parsed["warmup"], parsed["repeats"]) != (s["requests"], s["warmup"], s["repeats"]):
        p.append(f"slot 'Requests and repeats' ({parsed['requests']}, {parsed['warmup']}, {parsed['repeats']}) is not "
                 f"the config's ({s['requests']}, {s['warmup']}, {s['repeats']})")
    ap = parsed["criteria"]["applies"]
    if ap is not None and (not ap or any(c not in s["levels"] for c in ap)):
        p.append(f"slot 'Threshold applies to' {ap} names levels the config does not run ({s['levels']})")
    return p


def criteria_from_prereg(text: str) -> dict | None:
    """Amendment 3's criteria (metric, threshold as a fraction, levels, failed-request rule), or None without it."""
    from t2s import guards

    slots = guards.amendment_slots(text, guards.N51_AMENDMENT)
    return None if slots is None else parse_amendment(slots)["criteria"]
