"""The N4.1 method report: LoRA against QLoRA on one T4, memory, speed and held-out quality per method.

Runs (results/n41/runs/<run-lora|run-qlora>, as `t2s train` writes them) and three eval passes on one engine
(eval/<base|run-lora|run-qlora>). The figures (specs/N4.1-lora-vs-qlora/spec.md, "Metrics"):

- memory: each run's peak allocated and reserved CUDA memory and its memory-probe peak; QLoRA over LoRA and the
  saving in MiB
- speed: steady tokens/s (N3.1's metric: non-pad input tokens consumed after the probe step, over the seconds after
  it), whole-run tokens/s, wall time and device-hours; QLoRA over LoRA
- quality: execution accuracy and valid-SQL rate per pass with bootstrap CIs, QLoRA minus LoRA with its 95% paired
  bootstrap CI, and the prereg's promotion rule of each adapter against base
- the final loss (mean of the last FINAL_WINDOW logged losses) and the time to the target loss, if the prereg sets one

The comparison is reported only when the two runs are the same training: configs that differ in METHOD_KEYS alone,
the same steps, data and tokens at every step, each run its config's (method and 4-bit base included), and three eval
passes of the same rows on the same engine and settings, each adapter's sha256 its run's. Otherwise `comparable` is
false, the problems say why, and there is no verdict. A missing run raises scaling.MissingRun (L-15).

Each criterion is the prereg's Amendment 2 (parse_criteria); "reported, not judged" gives no pass or fail.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from t2s import baseline, dist, evaluate, generate, guards, promote, scaling, train

LORA, QLORA, BASE = "run-lora", "run-qlora", "base"
RUN_LABELS = (LORA, QLORA)
EVAL_LABELS = (BASE, LORA, QLORA)
# The only keys the QLoRA config may change from N2.1's LoRA config (dotted paths, as dist.comparable_problems reads
# them): the method, its 4-bit settings, the amendment it runs under and its training-loop guard.
METHOD_KEYS = ("method", "quant", "prereg_amendment", "train.time_budget_s")
FINAL_WINDOW = 50  # the final loss: mean of the last 50 logged losses (N2.1's window)
ENGINE_KEYS = ("engine", "engine_version", "engine_args", "sampling", "generation")
STYLE = "raw"  # every pass uses the raw template (N2.1's base and run-a)
REPORTED = "reported, not judged"

_MEMORY = re.compile(r"QLoRA peak allocated memory at most (\d+(?:\.\d+)?)\s*% of LoRA's", re.IGNORECASE)
_SPEED = re.compile(r"QLoRA steady tokens/s at least (\d+(?:\.\d+)?)\s*% of LoRA's", re.IGNORECASE)
_MARGIN = r"at least (-\d+(?:\.\d+)?|0(?:\.0+)?) points?"
_POINT = re.compile(rf"QLoRA minus LoRA execution accuracy: point estimate {_MARGIN}", re.IGNORECASE)
_CI = re.compile(rf"QLoRA minus LoRA execution accuracy: 95% paired CI lower bound {_MARGIN}", re.IGNORECASE)
_PROMOTION = re.compile(r"QLoRA passes the promotion rule against base", re.IGNORECASE)


# ---------- the prereg's criteria ----------


def _clean(value: str) -> str:
    return value.strip().rstrip(".").strip()


def _reported(value: str) -> bool:
    return _clean(value).lower() == REPORTED


def parse_criteria(slots: dict[str, str]) -> dict:
    """The Memory, Speed and Quality criterion slots as the report applies them; ValueError (naming the slot) for a
    form the report cannot apply. Ratios are fractions (90% -> 0.9); margins are points (-3 points -> 3.0)."""
    out: dict = {}
    for key, label, pattern, name in (("memory", "Memory criterion", _MEMORY, "max_ratio"),
                                      ("speed", "Speed criterion", _SPEED, "min_ratio")):
        value = slots[label]
        if _reported(value):
            out[key] = None
            continue
        m = pattern.fullmatch(_clean(value))
        if not m:
            raise ValueError(f"slot '{label}' ({value!r}) is not '{REPORTED}' or the form in "
                             "specs/N4.1-lora-vs-qlora/spec.md, Slot forms")
        out[key] = {name: round(float(m.group(1)) / 100, 6)}
    value = slots["Quality criterion"]
    if _reported(value):
        out["quality"] = None
        return out
    q = {"point_margin": None, "ci_margin": None, "promotion": False}
    for part in _clean(value).split(";"):
        part = _clean(part)
        if m := _POINT.fullmatch(part):
            key, v = "point_margin", -float(m.group(1)) + 0.0
        elif m := _CI.fullmatch(part):
            key, v = "ci_margin", -float(m.group(1)) + 0.0
        elif _PROMOTION.fullmatch(part):
            key, v = "promotion", True
        else:
            raise ValueError(f"slot 'Quality criterion' part {part!r} is not one of the forms in "
                             "specs/N4.1-lora-vs-qlora/spec.md, Slot forms")
        if q[key] not in (None, False):
            raise ValueError(f"slot 'Quality criterion' names {key} twice")
        q[key] = v
    out["quality"] = q
    return out


def parse_target(value: str) -> float | None:
    """The Target loss slot: None for `none`, else its loss value (the first decimal number)."""
    if re.match(r"\s*none\b", value, re.IGNORECASE):
        return None
    n = re.search(r"\d*\.\d+", value)
    if not n:
        raise ValueError(f"slot 'Target loss' ({value!r}) is neither none nor a loss value")
    return float(n.group())


def _slots(text: str) -> dict[str, str] | None:
    return guards.amendment_slots(text, guards.N41_AMENDMENT)


def criteria_from_prereg(text: str) -> dict | None:
    """Amendment 2's criteria, or None when the prereg has no Amendment 2 (the report then says "no criteria")."""
    slots = _slots(text)
    return None if slots is None else parse_criteria(slots)


def target_from_prereg(text: str) -> float | None:
    """Amendment 2's target loss (never Amendment 1's), or None."""
    slots = _slots(text)
    if slots is None or "Target loss" not in slots:
        return None
    return parse_target(slots["Target loss"])


# ---------- scoring the three passes (t2s method-report) ----------


def score_passes(cfg: dict, prepared, results: Path, registry) -> dict[str, dict]:
    """Score base, run-lora and run-qlora against one set of gold outcomes (gold.json), write each pass's
    predictions and scores, and add the quality rows to the registry (ibench QUALITY; run_id holds the adapter id)."""
    from t2s.registry import QualityRecord

    results = Path(results)
    rows = prepared.splits["eval"]
    seed = int(cfg["eval"].get("seed", 0))
    gold = evaluate.gold_outcomes(rows)
    baseline.write_json(results / "gold.json", evaluate.gold_report(rows, gold))
    missing = [lab for lab in EVAL_LABELS if not (results / "eval" / lab / "generations.jsonl").is_file()]
    if missing:
        raise FileNotFoundError(f"generations missing for {missing}")
    scores = {lab: baseline.score_label(results, lab, rows, gold, seed)[1] for lab in EVAL_LABELS}
    model = cfg["model"]["name"]
    runs = {lab: json.loads((results / "runs" / lab / "train_summary.json").read_text()) for lab in RUN_LABELS}
    summary = {"model": model, "precision": baseline.PRECISION.get(cfg["model"].get("dtype", "float32"),
                                                                   cfg["model"].get("dtype")),
               "eval_set": f"gretel-test-filtered@{prepared.data_hash[:12]}",
               "adapters": {BASE: f"base:{model}", **{lab: runs[lab]["adapter_id"] for lab in RUN_LABELS}}}
    run_of = {summary["adapters"][lab]: runs[lab]["run_id"] if lab in runs else None for lab in EVAL_LABELS}
    git_sha = train.git_sha()
    for r in baseline.quality_rows(summary, scores):
        registry.add_quality(QualityRecord(
            adapter_id=r["run_id"], run_id=run_of[r["run_id"]], model=model, precision=r["precision"],
            eval_set=r["eval_set"], metric=r["metric"], score=r["score"], ci_low=r["ci_low"], ci_high=r["ci_high"],
            evalkit_version=r["evalkit_version"], data_hash=prepared.data_hash, n=scores[BASE]["n"],
            git_sha=git_sha, simulated=cfg["simulated"]))
    return scores


# ---------- the report ----------


def _final_loss(run: dict) -> float | None:
    tail = [m["loss"] for m in (run["train_metrics"] or [])[-FINAL_WINDOW:]]
    return sum(tail) / len(tail) if tail else None


def _num(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and x > 0


def _method_problems(label: str, run: dict, cfg: dict) -> list[str]:
    s, p = run["summary"], []
    if s.get("method") != cfg["method"]:
        p.append(f"{label}: the summary's method {s.get('method')!r} is not the config's {cfg['method']!r}")
    if s.get("quant") != train.quantization_kwargs(cfg):
        p.append(f"{label}: the summary's quant {s.get('quant')!r} is not the config's")
    facts = {"quantized": s.get("quantized"), "linear4bit_modules": s.get("linear4bit_modules")}
    if not isinstance(facts["quantized"], bool) or not isinstance(facts["linear4bit_modules"], int):
        p.append(f"{label}: the summary does not record whether its base was 4-bit ({facts})")
    elif problem := train.quant_problem({**cfg, "simulated": s.get("simulated") is not False}, facts):
        p.append(f"{label}: {problem}")
    if s.get("simulated") is False:
        rank = (s.get("ranks") or [{}])[0]
        for key in ("peak_mem_alloc_mb", "peak_mem_reserved_mb", "memory_probe_peak_mb"):
            if not _num(rank.get(key)):
                p.append(f"{label}: {key} is {rank.get(key)!r} on a measured run")
    return p


def _eval_problems(results: Path, runs: dict, cfg: dict, seed: int) -> tuple[list[str], dict, dict]:
    """The three passes: files present, the same rows and exclusions as base, the predictions the extracted
    generations, the scores following from the predictions, one engine, each adapter its run's."""
    problems: list[str] = []
    preds: dict[str, list[dict]] = {}
    scores: dict[str, dict] = {}
    metas: dict[str, dict] = {}
    for lab in EVAL_LABELS:
        d = results / "eval" / lab
        missing = [f for f in ("generations.jsonl", "meta.json", "predictions.jsonl", "scores.json")
                   if not (d / f).is_file()]
        if missing:
            problems.append(f"{lab}: missing eval/{lab}/{', '.join(missing)}")
            continue
        preds[lab] = baseline.read_jsonl(d / "predictions.jsonl")
        metas[lab] = json.loads((d / "meta.json").read_text())
    if BASE not in preds:
        return problems, {}, {}
    ids = [x["id"] for x in preds[BASE]]
    excluded = {str(x["id"]): x["excluded"] for x in preds[BASE] if x["excluded"]}
    for lab in list(preds):
        p = preds[lab]
        if [x["id"] for x in p] != ids:
            problems.append(f"{lab}: prediction rows differ from base's")
            del preds[lab]
            continue
        if {str(x["id"]): x["excluded"] for x in p if x["excluded"]} != excluded:
            problems.append(f"{lab}: exclusions differ from base's")
        problems += baseline.pred_error_problems(lab, p)
        gens = baseline.read_jsonl(results / "eval" / lab / "generations.jsonl")
        if [g["id"] for g in gens] != ids or any(generate.extract_sql(g["text"]) != x["prediction"]
                                                  for g, x in zip(gens, p, strict=True)):
            problems.append(f"{lab}: predictions are not the extracted generations")
        scores[lab] = baseline.scores_from_predictions(p, seed)
        committed = json.loads((results / "eval" / lab / "scores.json").read_text())
        if not baseline._close({k: committed.get(k) for k in scores[lab]}, scores[lab]):
            problems.append(f"{lab}: scores.json does not follow from predictions.jsonl")
    for lab, meta in metas.items():
        want = runs[lab]["summary"].get("adapter_sha256") if lab in runs else None
        if meta.get("adapter_sha256") != want:
            problems.append(f"{lab}: meta adapter_sha256 {meta.get('adapter_sha256')!r} is not its run's {want!r}")
        if meta.get("style") != STYLE:
            problems.append(f"{lab}: meta style {meta.get('style')!r}, expected {STYLE!r}")
        for key, value in (("model", cfg["model"]["name"]), ("model_revision", cfg["model"].get("revision"))):
            if meta.get(key) != value:
                problems.append(f"{lab}: meta {key} {meta.get(key)!r} is not the config's {value!r}")
        if lab != BASE and BASE in metas:
            for key in ENGINE_KEYS:
                if meta.get(key) != metas[BASE].get(key):
                    problems.append(f"{lab}: eval engine {key} {meta.get(key)!r} differs from base's "
                                    f"{metas[BASE].get(key)!r}: not one engine")
    return problems, preds, scores


def _ratio(a, b):
    return a / b if _num(a) and _num(b) else None


def _verdicts(criteria: dict | None, comparable: bool, vs: dict | None, vs_base: dict) -> dict:
    out = {}
    for key, field in (("memory", "memory_ratio"), ("speed", "speed_ratio")):
        c = (criteria or {}).get(key)
        v = {"judged": c is not None, "pass": None, "criterion": c, "value": vs.get(field) if vs else None}
        if c is not None and comparable and v["value"] is not None:
            v["pass"] = v["value"] <= c["max_ratio"] if key == "memory" else v["value"] >= c["min_ratio"]
        out[key] = v
    c = (criteria or {}).get("quality")
    v = {"judged": c is not None, "pass": None, "criterion": c, "checks": None}
    if c is not None and comparable and vs is not None:
        checks = {}
        if c["point_margin"] is not None:
            checks["point_estimate"] = vs["exec_acc_diff"] >= -c["point_margin"] - promote._EPS
        if c["ci_margin"] is not None:
            checks["ci_lower_bound"] = vs["exec_acc_diff_ci"][0] >= -c["ci_margin"] - promote._EPS
        if c["promotion"]:
            checks["promotion_vs_base"] = bool(vs_base[QLORA]["promote"])
        v["checks"], v["pass"] = checks, all(checks.values())
    out["quality"] = v
    return out


def report(results: Path, cfg_lora: dict, cfg_qlora: dict, *, criteria: dict | None,
           target_loss: float | None = None) -> dict:
    results = Path(results)
    runs = {label: scaling._load(results, label) for label in RUN_LABELS}
    problems = [f"configs: {p}" for p in dist.comparable_problems(cfg_lora, cfg_qlora, allowed=METHOD_KEYS,
                                                                  names=("for LoRA", "for QLoRA"))]
    if cfg_lora.get("method") != "lora" or cfg_qlora.get("method") != "qlora":
        problems.append(f"configs: the LoRA side is method {cfg_lora.get('method')!r} and the QLoRA side "
                        f"{cfg_qlora.get('method')!r}")
    for label, cfg in ((LORA, cfg_lora), (QLORA, cfg_qlora)):
        problems += scaling._run_problems(label, runs[label], cfg) + _method_problems(label, runs[label], cfg)
    problems += scaling.pair_problems(runs[LORA], runs[QLORA], "for LoRA", "for QLoRA")
    figures = {}
    for label in RUN_LABELS:
        s = runs[label]["summary"]
        try:
            figures[label] = {**scaling._figures(runs[label], target_loss), "method": s.get("method"),
                              "quant": s.get("quant"), "quantized": s.get("quantized"),
                              "linear4bit_modules": s.get("linear4bit_modules"),
                              "memory_probe_peak_mb": ((s.get("ranks") or [{}])[0]).get("memory_probe_peak_mb"),
                              "trainable_params": s.get("trainable_params"),
                              "adapter_size_mb": s.get("adapter_size_mb"), "final_loss": _final_loss(runs[label])}
        except (KeyError, TypeError, ZeroDivisionError) as exc:
            problems.append(f"{label}: its figures cannot be computed ({type(exc).__name__}: {exc})")
    seed = int(cfg_lora["eval"].get("seed", 0))
    eval_problems, preds, scores = _eval_problems(results, runs, cfg_lora, seed)
    problems += eval_problems
    quality = {lab: {k: scores[lab].get(k) for k in ("exec_acc", "exec_acc_ci", "valid_sql_rate",
                                                     "valid_sql_rate_ci", "n", "n_excluded")}
               for lab in EVAL_LABELS if lab in scores}
    vs_base = {}
    for lab in RUN_LABELS:
        if BASE in preds and lab in preds:
            b, a = baseline._paired(preds[BASE], preds[lab])
            d = promote.evaluate_promotion([x["correct"] for x in b], [x["correct"] for x in a],
                                           [x["valid"] for x in b], [x["valid"] for x in a], seed=seed)
            vs_base[lab] = {"promote": d.promote, "failed": d.failed, "gain": d.gain, "ci_low": d.ci_low,
                            "ci_high": d.ci_high, "valid_drop": d.valid_drop}
    comparable = not problems and len(figures) == 2 and set(vs_base) == set(RUN_LABELS)
    vs = None
    if comparable:
        lo, qo = figures[LORA], figures[QLORA]
        lp, qp = baseline._paired(preds[LORA], preds[QLORA])
        lc, qc = [x["correct"] for x in lp], [x["correct"] for x in qp]
        lv, qv = [x["valid"] for x in lp], [x["valid"] for x in qp]
        la, qa = lo["peak_mem_alloc_mb_per_gpu"][0], qo["peak_mem_alloc_mb_per_gpu"][0]
        vs = {
            "memory_ratio": _ratio(qa, la), "memory_saving_mb": la - qa if _num(la) and _num(qa) else None,
            "reserved_ratio": _ratio(qo["peak_mem_reserved_mb_per_gpu"][0], lo["peak_mem_reserved_mb_per_gpu"][0]),
            "probe_ratio": _ratio(qo["memory_probe_peak_mb"], lo["memory_probe_peak_mb"]),
            "speed_ratio": _ratio(qo["steady_tokens_per_s"], lo["steady_tokens_per_s"]),
            "whole_run_speed_ratio": _ratio(qo["tokens_per_s"], lo["tokens_per_s"]),
            "wall_ratio": _ratio(qo["wall_s"], lo["wall_s"]),
            "exec_acc_diff": round(100.0 * (sum(qc) - sum(lc)) / len(lc), 9),
            "exec_acc_diff_ci": list(promote.paired_bootstrap_ci(lc, qc, seed=seed)),
            "valid_sql_diff": round(100.0 * (sum(qv) - sum(lv)) / len(lv), 9), "n_paired": len(lc),
        }
    verdicts = _verdicts(criteria, comparable, vs, vs_base)
    if not comparable:
        verdict = "not comparable"
    elif criteria is None:
        verdict = "no criteria"
    elif not any(v["judged"] for v in verdicts.values()):
        verdict = REPORTED
    else:
        verdict = "PASS" if all(v["pass"] for v in verdicts.values() if v["judged"]) else "FAIL"
    s1, s2 = runs[LORA]["summary"], runs[QLORA]["summary"]
    return {
        "comparable": comparable, "problems": problems, "verdict": verdict, "verdicts": verdicts,
        "criteria": criteria, "target_loss": target_loss, "runs": figures, "qlora_vs_lora": vs,
        "quality": quality, "vs_base": vs_base, "eval_seed": seed,
        "simulated": not (s1.get("simulated") is False and s2.get("simulated") is False),
        "metric": ("speed: steady tokens/s = non-pad input tokens consumed after the probe step / seconds after it "
                   "(N3.1's R_1); memory: peak allocated CUDA memory over the run; quality: execution accuracy on "
                   "the held-out set, QLoRA minus LoRA with a 95% paired bootstrap CI"),
    }


def write(path: Path, rep: dict) -> None:
    scaling.write(path, rep)


def check(results: Path, cfg_lora: dict, cfg_qlora: dict, *, criteria: dict | None,
          target_loss: float | None = None) -> list[str]:
    """The committed methods.json against a report recomputed from the run and eval files ([] when they agree)."""
    f = Path(results) / "methods.json"
    if not f.is_file():
        return ["no methods.json"]
    committed = json.loads(f.read_text())
    try:
        fresh = report(results, cfg_lora, cfg_qlora, criteria=criteria, target_loss=target_loss)
    except scaling.MissingRun as exc:
        return [str(exc)]
    out: list[str] = []
    scaling._diff(committed, json.loads(json.dumps(fresh)), "", out, "methods.json")
    return out
