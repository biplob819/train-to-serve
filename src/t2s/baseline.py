"""N2.1 results: score every generation pass, apply the promotion rule and the repeatability check, and verify a
results folder from its own per-row flags (`check_results`, the contract proof's check).

Layout of results/n21 (written by `t2s train`, `t2s generate`, `t2s score`):
  registry.sqlite                         train runs, per-step metrics, adapters, quality (append-only)
  runs/<run-a|run-b>/train_summary.json   wall time, tokens/s, peak memory, GPU, versions, adapter sha256
  runs/<label>/train_metrics.jsonl        the loss curve (every step)
  runs/<label>/gpu_samples.jsonl          ibench GPU_SAMPLES columns, about 1 Hz
  eval/<label>/generations.jsonl, meta.json   raw completions and the engine settings
  eval/<label>/predictions.jsonl          id, query type, extracted SQL, correct, valid, excluded, pred_error
  eval/<label>/scores.json                exec accuracy, valid-SQL rate, by query type, bootstrap CIs, pred_errors
  gold.json                               gold exclusions and timing on the scoring machine
  smoke.json                              the vLLM smoke report (written by `t2s vllm-smoke --publish`)
  promotion.json, repeatability.json, quality.jsonl (ibench QUALITY columns), summary.json

The promotion rule compares base (the raw template) with run-a, fixed before the run (the owner's D-11). base-chat is
a secondary number, labelled post hoc in the summary, and never enters the rule.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path

from t2s import evaluate, generate, gpu, guards, promote, sqlrun, train
from t2s.registry import QualityRecord, Registry

BASE, ADAPTER, RERUN, BASE_CHAT = "base", "run-a", "run-b", "base-chat"
LABELS = (BASE, BASE_CHAT, ADAPTER, RERUN)
RUN_LABELS = (ADAPTER, RERUN)
REPEAT_TOLERANCE = 1.0  # points (prereg: a seeded rerun reproduces the final held-out metric within 1 point)
QUALITY_BOOT = 2_000  # resamples for the per-model CIs in the quality rows (the promotion rule uses promote.N_BOOT)
QUALITY_COLUMNS = ("run_id", "model", "precision", "eval_set", "metric", "score", "ci_low", "ci_high",
                   "evalkit_version")  # ibench QUALITY; run_id holds the adapter id (Tech Spec §3)
PRECISION = {"float16": "fp16", "float32": "fp32", "bfloat16": "bf16"}
STYLE = {BASE: "raw", BASE_CHAT: "chat", ADAPTER: "raw", RERUN: "raw"}  # the prompt each pass must use
COMPARISON = "base (raw template) vs run-a, fixed before the run whatever the scores (D-11)"
POST_HOC = ("base model with its chat template: a secondary number, reported alongside and post hoc; it is not part "
            "of the promotion rule and cannot change the decision (D-11)")
ROOT = Path(__file__).resolve().parents[2]


def prereg_sha256(root: Path = ROOT) -> str | None:
    f = Path(root) / "docs" / "prereg.md"
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_json(path: Path, obj: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


# ---------- pure computations (check_results recomputes each from the committed rows) ----------


def scores_from_predictions(preds: list[dict], seed: int) -> dict:
    scored = [p for p in preds if p["correct"] is not None]
    n = len(scored)
    c = [p["correct"] for p in scored]
    v = [p["valid"] for p in scored]
    groups: dict[str, list[dict]] = {}
    for p in scored:
        groups.setdefault(p["sql_task_type"], []).append(p)
    pred_errors = {check: {k: 0 for k in sqlrun.PRED_ERRORS} for check in ("exec", "valid")}
    for p in scored:
        for check, counts in pred_errors.items():
            kind = (p.get("pred_error") or {}).get(check)
            if kind in counts:
                counts[kind] += 1
    out = {
        "n": n, "n_total": len(preds), "n_excluded": len(preds) - n,
        "exec_acc": 100.0 * sum(c) / n if n else 0.0, "valid_sql_rate": 100.0 * sum(v) / n if n else 0.0,
        "by_type": {t: {"n": len(g), "exec_acc": 100.0 * sum(p["correct"] for p in g) / len(g),
                        "valid_sql_rate": 100.0 * sum(p["valid"] for p in g) / len(g)}
                    for t, g in sorted(groups.items())},
        "pred_errors": pred_errors,
    }
    if n:
        out["exec_acc_ci"] = list(promote.bootstrap_ci(c, seed=seed, n_boot=QUALITY_BOOT))
        out["valid_sql_rate_ci"] = list(promote.bootstrap_ci(v, seed=seed, n_boot=QUALITY_BOOT))
    return out


def _paired(a: list[dict], b: list[dict]) -> tuple[list[dict], list[dict]]:
    if [p["id"] for p in a] != [p["id"] for p in b]:
        raise ValueError("passes cover different rows")
    keep = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x["correct"] is not None and y["correct"] is not None]
    return [a[i] for i in keep], [b[i] for i in keep]


def promotion_from(base: list[dict], adapter: list[dict], seed: int) -> dict:
    b, a = _paired(base, adapter)
    d = promote.evaluate_promotion([p["correct"] for p in b], [p["correct"] for p in a],
                                   [p["valid"] for p in b], [p["valid"] for p in a], seed=seed)
    return {"base": BASE, "adapter": ADAPTER, "comparison": COMPARISON, "promote": d.promote, "failed": d.failed, "gain": d.gain,
            "ci_low": d.ci_low, "ci_high": d.ci_high, "valid_drop": d.valid_drop, "detail": d.detail,
            "rule": {"min_gain": promote.MIN_GAIN, "ci_level": promote.CI_LEVEL,
                     "max_valid_drop": promote.MAX_VALID_DROP, "n_boot": promote.N_BOOT}}


def repeatability_from(a: list[dict], b: list[dict]) -> dict:
    pa, pb = _paired(a, b)
    acc = [100.0 * sum(p["correct"] for p in x) / len(x) if x else 0.0 for x in (pa, pb)]
    diff = round(abs(acc[0] - acc[1]), 9)
    same = sum(1 for x, y in zip(pa, pb, strict=True) if x["prediction"] == y["prediction"])
    return {"labels": [ADAPTER, RERUN], "exec_acc": acc, "abs_diff": diff, "tolerance": REPEAT_TOLERANCE,
            "within_tolerance": diff <= REPEAT_TOLERANCE, "n": len(pa),
            "identical_predictions": same / len(pa) if pa else 0.0}


def quality_rows(summary: dict, scores: dict[str, dict]) -> list[dict]:
    rows = []
    for label in sorted(scores):
        s = scores[label]
        for metric in ("exec_acc", "valid_sql_rate"):
            lo, hi = s.get(f"{metric}_ci", (None, None))
            rows.append({"run_id": summary["adapters"][label], "model": summary["model"],
                         "precision": summary["precision"], "eval_set": summary["eval_set"], "metric": metric,
                         "score": s[metric], "ci_low": None if lo is None else min(lo, s[metric]),
                         "ci_high": None if hi is None else max(hi, s[metric]),
                         "evalkit_version": evaluate.EVALKIT_VERSION})
    return rows


# ---------- writers ----------


def write_train_outputs(results: Path, label: str, res: train.TrainResult, registry: Registry,
                        sampler: gpu.Sampler, rows: list[dict] | None = None, errors: int | None = None) -> None:
    """runs/<label>/: the summary, the loss curve, the GPU samples and (N3.1) the tokens each step consumed. `rows`
    and `errors` are every rank's samples gathered to rank 0 (default: this process's sampler)."""
    d = Path(results) / "runs" / label
    d.mkdir(parents=True, exist_ok=True)
    write_jsonl(d / "train_metrics.jsonl", [{"step": m["step"], "loss": m["loss"], "wall_s": m["wall_s"],
                                             "tokens_per_s": m["tokens_per_s"], "samples_per_s": m["samples_per_s"],
                                             "mem_alloc_mb_per_gpu": m["mem_alloc_mb_per_gpu"]}
                                            for m in registry.metrics(res.run_id)])
    if res.step_tokens is not None:
        write_jsonl(d / "step_tokens.jsonl", res.step_tokens)
    (d / "gpu_samples.jsonl").write_text("")
    rows = sampler.rows if rows is None else rows
    n = gpu.write_rows(d / "gpu_samples.jsonl", rows, run_id=res.run_id)
    write_json(d / "train_summary.json", {**res.summary, "label": label, "gpu_samples": n,
                                          "gpu_sampler_errors": sampler.errors if errors is None else errors})


def score_label(results: Path, label: str, rows: list[dict], gold, seed: int) -> tuple[list[dict], dict]:
    """Score one pass (eval/<label>/generations.jsonl) against the shared gold outcomes; write its predictions.jsonl
    and scores.json and return both (N2.1's score_all and N4.1's method report)."""
    results = Path(results)
    gens = read_jsonl(results / "eval" / label / "generations.jsonl")
    if [g["id"] for g in gens] != [r["id"] for r in rows]:
        raise ValueError(f"{label}: generations do not cover the eval rows in order")
    s = evaluate.score(rows, [g["prediction"] for g in gens], gold)
    preds = [{"id": r["id"], "sql_task_type": r.get("sql_task_type", "unknown"),
              "prediction": g["prediction"], "correct": c, "valid": v,
              "excluded": s.excluded.get(r["id"]), "pred_error": e}
             for r, g, c, v, e in zip(rows, gens, s.correct, s.valid, s.pred_error, strict=True)]
    write_jsonl(results / "eval" / label / "predictions.jsonl", preds)
    scores = scores_from_predictions(preds, seed)
    write_json(results / "eval" / label / "scores.json", {"label": label, **scores,
                                                         "evalkit_version": evaluate.EVALKIT_VERSION})
    return preds, scores


def score_all(cfg: dict, prepared, results: Path, registry: Registry) -> dict:
    """Score every pass under results/eval against one shared set of gold outcomes, then write the promotion
    decision, the repeatability check, the quality rows and the summary."""
    results = Path(results)
    rows = prepared.splits["eval"]
    seed = int(cfg["eval"].get("seed", 0))
    gold = evaluate.gold_outcomes(rows)
    write_json(results / "gold.json", evaluate.gold_report(rows, gold))
    labels = [lab for lab in LABELS if (results / "eval" / lab / "generations.jsonl").is_file()]
    if set(labels) != set(LABELS):
        raise FileNotFoundError(f"generations missing for {sorted(set(LABELS) - set(labels))}")
    preds: dict[str, list[dict]] = {}
    scores: dict[str, dict] = {}
    for label in labels:
        preds[label], scores[label] = score_label(results, label, rows, gold, seed)
    promotion = promotion_from(preds[BASE], preds[ADAPTER], seed)
    write_json(results / "promotion.json", promotion)
    repeat = repeatability_from(preds[ADAPTER], preds[RERUN])
    write_json(results / "repeatability.json", repeat)

    runs = {lab: json.loads((results / "runs" / lab / "train_summary.json").read_text()) for lab in RUN_LABELS}
    model = cfg["model"]["name"]
    summary = {
        "simulated": cfg["simulated"], "model": model, "model_revision": cfg["model"].get("revision"),
        "precision": PRECISION.get(cfg["model"].get("dtype", "float32"), cfg["model"].get("dtype")),
        "eval_set": f"gretel-test-filtered@{prepared.data_hash[:12]}", "data_hash": prepared.data_hash,
        "config_hash": train.config_hash(cfg), "n_eval": len(rows), "n_excluded": scores[BASE]["n_excluded"], "eval_seed": seed, "labels": list(LABELS),
        "runs": {lab: runs[lab]["run_id"] for lab in RUN_LABELS},
        "adapters": {BASE: f"base:{model}", BASE_CHAT: f"base-chat:{model}",
                     **{lab: runs[lab]["adapter_id"] for lab in RUN_LABELS}},
        "scores": {lab: {k: scores[lab][k] for k in ("exec_acc", "valid_sql_rate", "n")} for lab in labels},
        "promotion": {k: promotion[k] for k in ("promote", "failed", "gain", "ci_low", "ci_high", "valid_drop")},
        "repeatability": {k: repeat[k] for k in ("abs_diff", "within_tolerance", "tolerance")},
        "secondary": {BASE_CHAT: {"exec_acc": scores[BASE_CHAT]["exec_acc"],
                                   "valid_sql_rate": scores[BASE_CHAT]["valid_sql_rate"], "post_hoc": True,
                                   "note": POST_HOC}},
        "evalkit_version": evaluate.EVALKIT_VERSION, "sqlite_version": sqlrun.sqlite3.sqlite_version,
        "git_sha": train.git_sha(), "prereg_sha256": prereg_sha256(),
    }
    q = quality_rows(summary, scores)
    write_jsonl(results / "quality.jsonl", q)
    run_of = {summary["adapters"][lab]: summary["runs"].get(lab) for lab in labels}
    for r in q:
        registry.add_quality(QualityRecord(
            adapter_id=r["run_id"], run_id=run_of[r["run_id"]], model=model, precision=r["precision"],
            eval_set=r["eval_set"], metric=r["metric"], score=r["score"], ci_low=r["ci_low"], ci_high=r["ci_high"],
            evalkit_version=r["evalkit_version"], data_hash=prepared.data_hash, n=scores[BASE]["n"],
            git_sha=summary["git_sha"], simulated=cfg["simulated"]))
    write_json(results / "summary.json", summary)
    return summary


# ---------- the check ----------


def _close(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, int | float) and isinstance(b, int | float) and math.isclose(a, b, abs_tol=1e-9)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def check_results(results: Path) -> list[str]:
    """Problems with an N2.1 results folder; [] when every number in it follows from its own per-row flags, the
    registry and the training logs. Used by the contract proof on the real run and by the CPU pipeline test."""
    results = Path(results)
    problems: list[str] = []
    need = ["summary.json", "gold.json", "promotion.json", "repeatability.json", "quality.jsonl", "registry.sqlite",
            "smoke.json"]
    need += [f"eval/{lab}/{f}" for lab in LABELS for f in ("generations.jsonl", "meta.json", "predictions.jsonl",
                                                           "scores.json")]
    need += [f"runs/{lab}/{f}" for lab in RUN_LABELS for f in ("train_summary.json", "train_metrics.jsonl",
                                                               "gpu_samples.jsonl")]
    missing = [f for f in need if not (results / f).is_file()]
    if missing:
        return [f"missing {f}" for f in missing]
    weights = [str(p.relative_to(results)) for p in results.rglob("*") if p.suffix.lower() in guards.WEIGHT_SUFFIXES]
    if weights:
        problems.append(f"weight files in results: {weights}")

    summary = json.loads((results / "summary.json").read_text())
    seed = int(summary.get("eval_seed", 0))
    preds = {lab: read_jsonl(results / "eval" / lab / "predictions.jsonl") for lab in LABELS}
    ids = [p["id"] for p in preds[BASE]]
    if len(ids) != summary["n_eval"]:
        problems.append(f"{len(ids)} prediction rows, summary says {summary['n_eval']}")
    gold = json.loads((results / "gold.json").read_text())
    excluded = {str(p["id"]): p["excluded"] for p in preds[BASE] if p["excluded"]}
    if gold["excluded"] != excluded:
        problems.append("gold.json exclusions differ from the excluded prediction rows")
    scores = {}
    for lab in LABELS:
        p = preds[lab]
        if [x["id"] for x in p] != ids:
            problems.append(f"{lab}: prediction rows differ from base's")
            continue
        if {str(x["id"]): x["excluded"] for x in p if x["excluded"]} != excluded:
            problems.append(f"{lab}: exclusions differ from base's")
        if any((x["excluded"] is None) != (x["correct"] is not None) for x in p):
            problems.append(f"{lab}: a row is both excluded and scored, or neither")
        problems += pred_error_problems(lab, p)
        gens = read_jsonl(results / "eval" / lab / "generations.jsonl")
        if [g["id"] for g in gens] != ids or any(generate.extract_sql(g["text"]) != x["prediction"]
                                                  for g, x in zip(gens, p, strict=True)):
            problems.append(f"{lab}: predictions are not the extracted generations")
        scores[lab] = scores_from_predictions(p, seed)
        committed = json.loads((results / "eval" / lab / "scores.json").read_text())
        if not _close({k: committed.get(k) for k in scores[lab]}, scores[lab]):
            problems.append(f"{lab}: scores.json does not follow from predictions.jsonl")
        if not _close(summary["scores"].get(lab), {k: scores[lab][k] for k in ("exec_acc", "valid_sql_rate", "n")}):
            problems.append(f"{lab}: summary score differs")
    sec = (summary.get("secondary") or {}).get(BASE_CHAT)
    if BASE_CHAT in scores and not (isinstance(sec, dict) and sec.get("post_hoc") is True and sec.get("note") == POST_HOC
                                    and _close([sec.get("exec_acc"), sec.get("valid_sql_rate")],
                                               [scores[BASE_CHAT]["exec_acc"], scores[BASE_CHAT]["valid_sql_rate"]])):
        problems.append("summary secondary base-chat is not the post hoc base-chat score (D-11)")
    problems += [f"smoke: {x}" for x in generate.smoke_report_problems(
        json.loads((results / "smoke.json").read_text()))]
    problems += _meta_problems(results, summary)
    if problems:
        return problems

    promotion = promotion_from(preds[BASE], preds[ADAPTER], seed)
    committed = json.loads((results / "promotion.json").read_text())
    if not _close(committed, promotion):
        problems.append("promotion.json does not follow from the base and run-a flags")
    if not _close(summary["promotion"], {k: promotion[k] for k in summary["promotion"]}):
        problems.append("summary promotion differs")
    repeat = repeatability_from(preds[ADAPTER], preds[RERUN])
    if not _close(json.loads((results / "repeatability.json").read_text()), repeat):
        problems.append("repeatability.json does not follow from the run-a and run-b flags")
    if not _close(summary["repeatability"], {k: repeat[k] for k in summary["repeatability"]}):
        problems.append("summary repeatability differs")
    if not _close(read_jsonl(results / "quality.jsonl"), quality_rows(summary, scores)):
        problems.append("quality.jsonl does not follow from the scores")
    problems += _check_runs(results, summary)
    return problems


def pred_error_problems(label: str, preds: list[dict]) -> list[str]:
    """`pred_error` is None on an excluded row; on a scored row it holds `exec` and `valid`, each one of
    sqlrun.PRED_ERRORS, and agrees with the flags: a correct row ran to the end, and valid is 1 exactly when the
    validity check ended `none`."""
    for x in preds:
        e = x.get("pred_error")
        if x.get("correct") is None:
            if e is not None:
                return [f"{label}: row {x.get('id')} is excluded but has a pred_error"]
            continue
        if not isinstance(e, dict) or set(e) != {"exec", "valid"} or not all(e[k] in sqlrun.PRED_ERRORS for k in e):
            return [f"{label}: row {x.get('id')} pred_error {e!r} is not exec and valid of {sqlrun.PRED_ERRORS}"]
        if x["correct"] == 1 and e["exec"] != "none":
            return [f"{label}: row {x.get('id')} is correct but its execution ended {e['exec']!r}"]
        if (x["valid"] == 1) != (e["valid"] == "none"):
            return [f"{label}: row {x.get('id')} valid {x['valid']} disagrees with its validity check {e['valid']!r}"]
    return []


def _meta_problems(results: Path, summary: dict) -> list[str]:
    """Each eval pass is tied to what it claims to be: the model and revision of the summary, its prompt style, and
    for run-a and run-b the adapter whose sha256 the train summary records (none for the base passes)."""
    problems = []
    for lab in LABELS:
        meta = json.loads((results / "eval" / lab / "meta.json").read_text())
        if lab in RUN_LABELS:
            want = json.loads((results / "runs" / lab / "train_summary.json").read_text()).get("adapter_sha256")
        else:
            want = None
        if meta.get("adapter_sha256") != want:
            problems.append(f"{lab}: meta adapter_sha256 {meta.get('adapter_sha256')!r} is not the train summary's {want!r}")
        if meta.get("style") != STYLE[lab]:
            problems.append(f"{lab}: meta style {meta.get('style')!r}, expected {STYLE[lab]!r}")
        for key in ("model", "model_revision"):
            if meta.get(key) != summary.get(key):
                problems.append(f"{lab}: meta {key} {meta.get(key)!r} differs from the summary's {summary.get(key)!r}")
    return problems


class _ReadOnlyRegistry:
    """The few registry reads the check needs, without opening the committed file for writing."""

    def __init__(self, path: Path):
        self.con = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
        self.con.row_factory = sqlite3.Row

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.con.close()

    def _all(self, sql: str, *args) -> list[dict]:
        return [dict(r) for r in self.con.execute(sql, args)]

    def get_run(self, run_id: str) -> dict:
        (row,) = self._all("SELECT * FROM train_runs WHERE run_id = ?", run_id)
        return row

    def metrics(self, run_id: str) -> list[dict]:
        return self._all("SELECT * FROM train_metrics WHERE run_id = ? ORDER BY step", run_id)

    def adapters(self, run_id: str) -> list[dict]:
        return self._all("SELECT * FROM adapters WHERE run_id = ? ORDER BY step", run_id)


def _check_runs(results: Path, summary: dict) -> list[str]:
    problems = []
    with _ReadOnlyRegistry(results / "registry.sqlite") as reg:
        runs = {}
        for lab in RUN_LABELS:
            ts = json.loads((results / "runs" / lab / "train_summary.json").read_text())
            rid = summary["runs"].get(lab)
            if ts["run_id"] != rid:
                problems.append(f"{lab}: train summary run id differs from the summary")
                continue
            try:
                run = reg.get_run(rid)
            except ValueError:
                problems.append(f"{lab}: run {rid} not in the registry")
                continue
            runs[lab] = run
            if bool(run["simulated"]) is not summary["simulated"] or ts["simulated"] is not summary["simulated"]:
                problems.append(f"{lab}: simulated flag differs between registry, train summary and summary")
            if run["data_hash"] != summary["data_hash"] or run["config_hash"] != summary["config_hash"]:
                problems.append(f"{lab}: data or config hash differs from the summary")
            max_steps = json.loads(run["config_json"])["train"]["max_steps"]
            metrics = [(m["step"], m["loss"]) for m in reg.metrics(rid)]
            logged = [(m["step"], m["loss"]) for m in read_jsonl(results / "runs" / lab / "train_metrics.jsonl")]
            if metrics != logged:
                problems.append(f"{lab}: train_metrics.jsonl differs from the registry")
            if [s for s, _ in metrics] != list(range(1, max_steps + 1)) or ts["steps"] != max_steps:
                problems.append(f"{lab}: loss curve does not cover steps 1..{max_steps}")
            adapters = reg.adapters(rid)
            if len(adapters) != 1 or adapters[0]["sha256"] != ts["adapter_sha256"] or \
                    adapters[0]["adapter_id"] != summary["adapters"][lab]:
                problems.append(f"{lab}: adapter hash or id differs from the registry")
            samples = read_jsonl(results / "runs" / lab / "gpu_samples.jsonl")
            if any(tuple(s) != gpu.COLUMNS for s in samples) or any(s["run_id"] != rid for s in samples):
                problems.append(f"{lab}: gpu_samples.jsonl is not in ibench's GPU_SAMPLES columns for this run")
            if len(samples) != ts.get("gpu_samples"):
                problems.append(f"{lab}: gpu sample count differs from the train summary")
            if not summary["simulated"] and not samples:
                problems.append(f"{lab}: a measured run without GPU samples")
        if len(runs) == 2:
            a, b = runs[ADAPTER], runs[RERUN]
            if (a["config_hash"], a["seed"]) != (b["config_hash"], b["seed"]) or a["run_id"] == b["run_id"]:
                problems.append("run-b is not a seeded rerun of run-a (config or seed differs)")
    return problems
