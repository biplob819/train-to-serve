"""`python -m t2s <command>`: prep, train, launch, dist-check, scaling-report, generate, score, quant-check,
method-report, full-fit, bundle, land, gold-timing, smoke. The Makefile and the Kaggle
notebook wrap these; every GPU step runs as its own process so its GPU memory is released when it ends."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from t2s import data, evaluate, generate, gpu, guards, train
from t2s.registry import QualityRecord, Registry

ROOT = Path(__file__).resolve().parents[2]
TASK_CONFIG = ROOT / "configs" / "task.yaml"
SMOKE_CONFIG = ROOT / "configs" / "train" / "smoke.yaml"


def _prep(source: str, seed: int, val_size: int, revision: str | None = None,
          pinned: dict | None = None) -> data.Prepared:
    if source == "hf":
        raw, resolved = data.load_hf(revision)
        return data.prepare(raw, seed=seed, val_size=val_size, source=f"hf:{data.DATASET}", revision=resolved,
                            pinned=pinned)
    return data.prepare(data.load_local(Path(source)), seed=seed, val_size=val_size, source=f"local:{source}",
                        pinned=pinned)


def cmd_prep(a: argparse.Namespace) -> int:
    import yaml

    d = yaml.safe_load(TASK_CONFIG.read_text())["data"]
    pinned = json.loads(Path(a.eval_ids_from).read_text()) if a.eval_ids_from else None
    prepared = _prep(a.source, seed=d["seed"] if a.seed is None else a.seed,
                     val_size=d["val_size"] if a.val_size is None else a.val_size,
                     revision=a.revision or d["revision"], pinned=pinned)
    if pinned is not None and prepared.data_hash != pinned["data_hash"]:
        print(f"prep: data hash {prepared.data_hash} differs from the pinned manifest's {pinned['data_hash']}",
              file=sys.stderr)
        return 1
    data.write_prepared(prepared, Path(a.out))
    print(json.dumps({"counts": prepared.manifest["counts"], "data_hash": prepared.data_hash}, indent=2))
    return 0


def evaluate_adapter(cfg: dict, result: train.TrainResult, prepared: data.Prepared, out: Path,
                     registry: Registry) -> evaluate.Score:
    rows = prepared.splits["eval"]
    preds = evaluate.generate_predictions(result.model, result.tok, rows, cfg)
    s = evaluate.score(rows, preds)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.jsonl").write_text("".join(
        json.dumps({"id": r["id"], "prediction": p, "correct": c, "valid": v}) + "\n"
        for r, p, c, v in zip(rows, preds, s.correct, s.valid, strict=True)))
    (out / "scores.json").write_text(json.dumps({"adapter_id": result.adapter_id, "n": s.n, "exec_acc": s.exec_acc,
                                                 "valid_sql_rate": s.valid_sql_rate,
                                                 "simulated": cfg["simulated"]}, indent=2) + "\n")
    sha = train.git_sha()
    for metric, value in (("exec_acc", s.exec_acc), ("valid_sql_rate", s.valid_sql_rate)):
        registry.add_quality(QualityRecord(
            adapter_id=result.adapter_id, run_id=result.run_id, model=cfg["model"]["name"],
            precision="fp16" if cfg["train"].get("fp16") else "fp32", eval_set=eval_set_name(prepared),
            metric=metric, score=value, ci_low=None, ci_high=None, evalkit_version=evaluate.EVALKIT_VERSION,
            data_hash=prepared.data_hash, n=s.n, git_sha=sha, simulated=cfg["simulated"]))
    return s


def eval_set_name(prepared: data.Prepared) -> str:
    return f"gretel-test-filtered@{prepared.data_hash[:12]}"


def cmd_train(a: argparse.Namespace) -> int:
    """One run, on 1 GPU or on every rank of `t2s launch --nproc 2 -- train ...` (N3.1). Rank 0 alone opens the
    registry and writes the results; every rank samples its own GPU and its rows are gathered to rank 0."""
    from t2s import baseline, dist

    cfg = train.load_config(Path(a.config))
    prepared = data.read_prepared(Path(a.data))
    guards.check_measured_run(cfg, prepared, amendment=a.prereg)
    w = dist.world()
    out = Path(a.out)
    reg = Registry(Path(a.registry) if a.registry else out / "registry.sqlite") if w.main else None
    try:
        sampler = gpu.Sampler(gpu.smi_reader(w.local_rank)).start()
        try:
            result = train.train(cfg, prepared, out, reg, checkpoints=Path(a.checkpoints) if a.checkpoints else None)
        finally:
            sampler.stop()
        gathered = dist.gather({"rows": sampler.rows, "errors": sampler.errors})
        if w.main:
            if a.results:
                rows = [r for g in gathered for r in g["rows"]]
                baseline.write_train_outputs(Path(a.results), a.label, result, reg, sampler, rows=rows,
                                             errors=sum(g["errors"] for g in gathered))
            if a.eval:
                evaluate_adapter(cfg, result, prepared, out / "eval", reg)
    finally:
        if reg is not None:
            reg.close()
    dist.finish()
    if w.main:
        print(json.dumps({"run_id": result.run_id, "adapter": str(result.adapter_dir), "world_size": w.world_size,
                          "tokens_per_s": result.summary["tokens_per_s"], "wall_s": result.summary["wall_s"]}))
    return 0


def cmd_launch(a: argparse.Namespace) -> int:
    from t2s import dist

    return dist.launch(a.nproc, list(a.rest))


def cmd_dist_check(a: argparse.Namespace) -> int:
    """Before any 2-GPU training (N3.1): the run's strategy on a tiny model for 2 steps, then an all-reduce of the
    run's LoRA size, under `t2s launch --nproc 2`. Rank 0 writes the report, pass or fail."""
    from t2s import dist, distcheck

    cfg = train.load_config(Path(a.config))
    guards.check_n31_configs([cfg])
    report = distcheck.run(cfg, Path(a.work) if a.work else None)
    if dist.world().main:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps({k: report[k] for k in ("ok", "problems", "world_size", "backend")}))
    dist.finish()
    return 0 if report["ok"] else 1


def cmd_scaling_report(a: argparse.Namespace) -> int:
    from t2s import scaling

    c1, c2 = train.load_config(Path(a.config_one)), train.load_config(Path(a.config_two))
    guards.check_n31_configs([c1, c2])
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    results = Path(a.results)
    rep = scaling.report(results, a.one, a.two, c1, c2, threshold=scaling.threshold_from_prereg(prereg),
                         target_loss=scaling.target_from_prereg(prereg),
                         reference=Path(a.reference) if a.reference else None)
    scaling.write(results / "scaling.json", rep)
    print(json.dumps({k: rep[k] for k in ("comparable", "efficiency", "efficiency_whole_run", "verdict",
                                          "threshold", "problems")}, indent=2))
    return 0 if rep["comparable"] else 1


def _sha(adapter: Path | None) -> str | None:
    f = adapter / "adapter_model.safetensors" if adapter else None
    return hashlib.sha256(f.read_bytes()).hexdigest() if f and f.is_file() else None


def cmd_generate(a: argparse.Namespace) -> int:
    cfg = train.load_config(Path(a.config))
    prepared = data.read_prepared(Path(a.data))
    guards.check_measured_run(cfg, prepared, amendment=a.prereg)
    rows = prepared.splits["eval"]
    passes = [generate.parse_pass(s) for s in a.passes]
    if len({p.label for p in passes}) != len(passes):
        raise ValueError("pass labels must be unique")
    engine = a.engine or cfg["eval"].get("engine", "hf")
    max_new = int(cfg["eval"]["max_new_tokens"])
    results = Path(a.results)
    by_label = {p.label: p for p in passes}
    walls: dict[str, float] = {}

    def write_pass(label: str, outs: list[dict], wall_s: float, meta: dict) -> None:
        """Each pass is written as soon as it finishes, so a later failure or kill keeps the earlier passes."""
        p = by_label[label]
        d = results / "eval" / label
        d.mkdir(parents=True, exist_ok=True)
        (d / "generations.jsonl").write_text("".join(
            json.dumps({"id": r["id"], "text": o["text"], "prediction": generate.extract_sql(o["text"]),
                        "n_tokens": o["n_tokens"], "finish_reason": o["finish_reason"]}) + "\n"
            for r, o in zip(rows, outs, strict=True)))
        (d / "meta.json").write_text(json.dumps({
            "label": label, "style": p.style, "adapter": str(p.adapter) if p.adapter else None,
            "adapter_sha256": _sha(p.adapter), "model": cfg["model"]["name"],
            "model_revision": cfg["model"].get("revision"), "n": len(rows), "prompt_template": cfg["prompt_template"],
            "simulated": cfg["simulated"], **meta, "wall_s": wall_s}, indent=2, sort_keys=True) + "\n")
        walls[label] = wall_s
        print(json.dumps({"pass": label, "written": str(d), "wall_s": wall_s}), flush=True)

    sampler = gpu.Sampler(gpu.smi_reader()).start()
    try:
        if engine == "vllm":
            tok = train.HFTokenizer(cfg["model"]["name"], cfg["model"].get("revision"))
            prompts = {p.label: generate.build_prompts(rows, cfg, tok, p.style) for p in passes}
            generate.vllm_generate(cfg, passes, prompts, tok.stop_ids, on_pass=write_pass)
        elif engine == "hf":
            import torch

            batch = int(cfg["eval"].get("batch_size", 16))
            train.require_device(cfg)
            on_gpu = torch.cuda.is_available() and cfg["train"].get("device", "auto") != "cpu"
            for p in passes:
                model, tok = train.load_adapter(cfg, p.adapter) if p.adapter else train.build_base(cfg)
                if on_gpu:
                    model = model.to("cuda")
                start = time.monotonic()
                texts = generate.hf_generate(model, tok, generate.build_prompts(rows, cfg, tok, p.style), max_new,
                                             batch)
                meta = {"engine": "hf", "engine_version": train._versions()["transformers"],
                        "generation": generate.hf_settings(tok, max_new, batch)}
                write_pass(p.label, [{"text": t, "n_tokens": None, "finish_reason": None} for t in texts],
                           time.monotonic() - start, meta)
                del model
        else:
            raise ValueError(f"unknown engine {engine!r}")
    finally:
        sampler.stop()
        sampler.write(results / "eval" / "gpu_samples.jsonl", run_id="n21-eval")
    print(json.dumps({"engine": engine, "passes": [p.label for p in passes], "wall_s": walls}))
    return 0


def cmd_score(a: argparse.Namespace) -> int:
    from t2s import baseline

    cfg = train.load_config(Path(a.config))
    prepared = data.read_prepared(Path(a.data))
    guards.check_measured_run(cfg, prepared)
    with Registry(Path(a.registry)) as reg:
        summary = baseline.score_all(cfg, prepared, Path(a.results), reg)
    problems = baseline.check_results(Path(a.results))
    print(json.dumps({"scores": summary["scores"], "promotion": summary["promotion"],
                      "repeatability": summary["repeatability"], "check_results": problems}, indent=2))
    return 1 if problems else 0


def cmd_quant_check(a: argparse.Namespace) -> int:
    """Setup's check (N4.1, L-17): the QLoRA config's 4-bit load, k-bit preparation, LoRA and one forward and
    backward pass on this machine's GPU. The report is written pass or fail."""
    cfg = train.load_config(Path(a.config))
    guards.check_amendment("n41", [cfg])
    report = train.quant_check(cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("ok", "problems", "quantized", "linear4bit_modules")}))
    return 0 if report["ok"] else 1


def cmd_full_fit(a: argparse.Namespace) -> int:
    """N4.1 (OD-1 b, D-19): the full fine-tune memory-fit probe on this machine's GPU. The report is written pass or
    fail; "does not fit" is a result (exit 0), a problem exits 1."""
    from t2s import fullfit

    cfg = fullfit.load_config(Path(a.config))
    prepared = data.read_prepared(Path(a.data))
    guards.check_fullfit(cfg, prepared)
    report = fullfit.probe(cfg, prepared)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("ok", "problems", "fits", "oom_stage", "peak_mem_alloc_mb_step")}))
    return 0 if report["ok"] else 1


def cmd_method_report(a: argparse.Namespace) -> int:
    """N4.1: score the base, run-lora and run-qlora passes, then compare the methods (results/<n41>/methods.json),
    under the prereg's Amendment 2. Exits 1 when the runs are not comparable."""
    from t2s import methods

    cl, cq = train.load_config(Path(a.config_lora)), train.load_config(Path(a.config_qlora))
    guards.check_amendment("n41", [cl, cq])
    prepared = data.read_prepared(Path(a.data))
    guards.check_measured_run(cl, prepared, amendment="n41")
    guards.check_measured_run(cq, prepared, amendment="n41")
    results = Path(a.results)
    with Registry(Path(a.registry)) as reg:
        methods.score_passes(cl, prepared, results, reg)
    prereg = (guards.ROOT / "docs" / "prereg.md").read_text()
    rep = methods.report(results, cl, cq, criteria=methods.criteria_from_prereg(prereg),
                         target_loss=methods.target_from_prereg(prereg))
    methods.write(results / "methods.json", rep)
    print(json.dumps({k: rep[k] for k in ("comparable", "verdict", "qlora_vs_lora", "problems")}, indent=2))
    return 1 if not rep["comparable"] else 0


def cmd_vllm_smoke(a: argparse.Namespace) -> int:
    """Before any training: start vLLM exactly as the eval will (LoRA on), run 4 base prompts, then a zero-adapter and
    a random-adapter LoRA request, and check the outputs (pre-run review, N2.1). With --publish the report also goes
    into the results folder, pass or fail (review 2)."""
    from transformers import AutoConfig

    cfg = train.load_config(Path(a.config))
    m = cfg["model"]
    tok = train.HFTokenizer(m["name"], m.get("revision"))
    model_config = AutoConfig.from_pretrained(m["name"], revision=m.get("revision")).to_dict()
    rows = data.load_local(Path(a.source))["test"]
    report = generate.vllm_smoke(cfg, rows, tok, Path(a.out), model_config,
                                 publish=Path(a.publish) if a.publish else None)
    print(json.dumps(report, indent=2))
    return 1 if report["problems"] else 0


def cmd_peft_check(a: argparse.Namespace) -> int:
    """Setup's check (N2.1, after Kaggle attempt 1): the run's LoRA path on a tiny CPU model in this environment. A
    broken peft or optional dependency raises with its traceback; a wrong result prints its problems and exits 1."""
    report = train.peft_check(train.load_config(Path(a.config)))
    print(json.dumps(report))
    return 0 if report["ok"] else 1


def cmd_bundle(a: argparse.Namespace) -> int:
    names = guards.bundle(Path(a.results), Path(a.out), prefix=a.prefix)
    print(f"{len(names)} files -> {a.out}")
    return 0


def cmd_land(a: argparse.Namespace) -> int:
    from t2s import land

    mod = land
    if a.node == "N3.1":
        from t2s import land_n31 as mod  # the same interface; N3.1's layout and contract
    elif a.node == "N4.1":
        from t2s import land_n41 as mod  # N4.1's layout and contract
    tag = mod.TAG if a.node != "N2.1" and a.tag == land.TAG else a.tag  # --tag's default is N2.1's
    out = mod.land(Path(a.zip), Path(a.repo), tag=tag)
    print(mod.format_outcome(out))
    if not out.landed:
        return 1
    return 2 if out.status == "partial" else 0


def cmd_gold_timing(a: argparse.Namespace) -> int:
    rows = data.read_prepared(Path(a.data)).splits["eval"]
    report = evaluate.gold_report(rows, evaluate.gold_outcomes(rows))
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text if not a.out else json.dumps({k: report[k] for k in ("n", "n_excluded", "timing_ms", "over_1s")}))
    return 0


def cmd_smoke(a: argparse.Namespace) -> int:
    """prep (local rows) -> train -> registry -> eval stub, all under --out."""
    cfg = train.load_config(Path(a.config))
    out = Path(a.out)
    prepared = _prep(a.source, seed=int(cfg["data"]["seed"]), val_size=int(cfg["data"]["val_size"]))
    data.write_prepared(prepared, out / "data")
    with Registry(out / "registry.sqlite") as reg:
        result = train.train(cfg, prepared, out / "run", reg)
        s = evaluate_adapter(cfg, result, prepared, out / "eval", reg)
    print(json.dumps({"run_id": result.run_id, "data_hash": prepared.data_hash, "exec_acc": s.exec_acc,
                      "valid_sql_rate": s.valid_sql_rate, "simulated": cfg["simulated"]}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="t2s")
    sub = p.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("prep", help="load, filter, split and hash the dataset")
    pr.add_argument("--source", default="hf", help="'hf' (download) or a directory with train.jsonl and test.jsonl")
    pr.add_argument("--out", default="data/processed")
    pr.add_argument("--seed", type=int)
    pr.add_argument("--val-size", type=int)
    pr.add_argument("--revision", help="dataset revision (default: the one pinned in configs/task.yaml)")
    pr.add_argument("--eval-ids-from", help="a committed manifest: keep exactly its eval rows, and fail unless the "
                                            "data hash matches it")
    pr.set_defaults(fn=cmd_prep)
    tr = sub.add_parser("train", help="LoRA training on prepared data")
    tr.add_argument("--config", required=True)
    tr.add_argument("--data", default="data/processed")
    tr.add_argument("--out", required=True, help="adapter goes to <out>/adapter (outside git on Kaggle)")
    tr.add_argument("--checkpoints", help="Trainer checkpoints (default <out>/checkpoints)")
    tr.add_argument("--registry")
    tr.add_argument("--results", help="write runs/<label>/ (summary, loss curve, GPU samples) here")
    tr.add_argument("--label", default="run-a")
    tr.add_argument("--eval", action="store_true", help="score the adapter on the eval split afterwards (smoke)")
    tr.add_argument("--prereg", help="apply a prereg amendment to this run too (n31: the 1-GPU baseline re-measured "
                                     "in the N3.1 session; n41: the LoRA side of N4.1)")
    tr.set_defaults(fn=cmd_train)
    lc = sub.add_parser("launch", help="run a t2s command in N processes (torchrun standalone, no restarts)")
    lc.add_argument("--nproc", type=int, required=True)
    lc.add_argument("rest", nargs=argparse.REMAINDER, help="-- <t2s command and its arguments>")
    lc.set_defaults(fn=cmd_launch)
    dc = sub.add_parser("dist-check", help="N3.1: the strategy on a tiny model for 2 steps and an all-reduce "
                                           "(under t2s launch)")
    dc.add_argument("--config", required=True)
    dc.add_argument("--out", required=True)
    dc.add_argument("--work", help="the tiny run's adapter and registry (default: a temp folder, never results)")
    dc.set_defaults(fn=cmd_dist_check)
    sr = sub.add_parser("scaling-report", help="N3.1: scaling efficiency of a 2-GPU run over its 1-GPU baseline")
    sr.add_argument("--results", required=True)
    sr.add_argument("--config-one", required=True)
    sr.add_argument("--config-two", required=True)
    sr.add_argument("--one", default="run-1gpu")
    sr.add_argument("--two", default="run-2gpu")
    sr.add_argument("--reference", help="N2.1's run folder (results/n21/runs/run-a): a cross-session check")
    sr.set_defaults(fn=cmd_scaling_report)
    ge = sub.add_parser("generate", help="greedy SQL for the eval split, one or more passes")
    ge.add_argument("--config", required=True)
    ge.add_argument("--data", default="data/processed")
    ge.add_argument("--results", required=True)
    ge.add_argument("--engine", choices=("vllm", "hf"))
    ge.add_argument("--pass", dest="passes", action="append", required=True,
                    help="label[:raw|chat][=adapter_dir], repeatable")
    ge.add_argument("--prereg", help="apply a prereg amendment to this step too (n41: the N4.1 eval passes)")
    ge.set_defaults(fn=cmd_generate)
    sc = sub.add_parser("score", help="score every pass, promotion rule, repeatability, summary")
    sc.add_argument("--config", required=True)
    sc.add_argument("--data", default="data/processed")
    sc.add_argument("--results", required=True)
    sc.add_argument("--registry", required=True)
    sc.set_defaults(fn=cmd_score)
    vs = sub.add_parser("vllm-smoke", help="start vLLM as the eval does; 4 base prompts and a zero-adapter LoRA")
    vs.add_argument("--config", required=True)
    vs.add_argument("--source", default=str(ROOT / "tests" / "fixtures" / "gretel_sample"))
    vs.add_argument("--out", required=True, help="the zero and random adapters and smoke.json go here (outside results)")
    vs.add_argument("--publish", help="also write the report here (results/n21/smoke.json: the JSON only)")
    vs.set_defaults(fn=cmd_vllm_smoke)
    qc = sub.add_parser("quant-check", help="N4.1: the QLoRA config's 4-bit load and one training pass on the GPU")
    qc.add_argument("--config", required=True)
    qc.add_argument("--out", required=True, help="the report (results/n41/quant_check.json), pass or fail")
    qc.set_defaults(fn=cmd_quant_check)
    ff = sub.add_parser("full-fit", help="N4.1: does a full fine-tune of the probe config's model fit on this GPU?")
    ff.add_argument("--config", required=True)
    ff.add_argument("--data", default="data/processed")
    ff.add_argument("--out", required=True, help="the report (results/n41/full_fit.json), pass or fail")
    ff.set_defaults(fn=cmd_full_fit)
    mr = sub.add_parser("method-report", help="N4.1: score the three passes and compare LoRA with QLoRA")
    mr.add_argument("--results", required=True)
    mr.add_argument("--config-lora", required=True)
    mr.add_argument("--config-qlora", required=True)
    mr.add_argument("--data", default="data/processed")
    mr.add_argument("--registry", required=True)
    mr.set_defaults(fn=cmd_method_report)
    pc = sub.add_parser("peft-check", help="the run's LoRA path (get_peft_model) on a tiny CPU model, no download")
    pc.add_argument("--config", required=True)
    pc.set_defaults(fn=cmd_peft_check)
    bu = sub.add_parser("bundle", help="zip a results folder (refuses weight files)")
    bu.add_argument("--results", required=True)
    bu.add_argument("--out", required=True)
    bu.add_argument("--prefix", default="n21", help="the zip's single top-level folder (n31 for N3.1)")
    bu.set_defaults(fn=cmd_bundle)
    la = sub.add_parser("land", help="validate a Kaggle results zip (untrusted) and land it in results/n21, n31 or "
                                     "n41")
    la.add_argument("zip", help="n21_results.zip, n31_results.zip or n41_results.zip from the Kaggle Output panel")
    la.add_argument("--node", choices=("N2.1", "N3.1", "N4.1"), default="N2.1")
    la.add_argument("--repo", default=str(ROOT), help="the train-to-serve checkout (default: this one)")
    la.add_argument("--tag", default="t2s-n21-v3", help="the tag the notebook ran (its commit and prereg are the "
                                                         "truth; with --node N3.1 the default is t2s-n31-v1, "
                                                         "with N4.1 t2s-n41-v1)")
    la.set_defaults(fn=cmd_land)
    gt = sub.add_parser("gold-timing", help="gold exclusions and timing on this machine")
    gt.add_argument("--data", default="data/processed")
    gt.add_argument("--out")
    gt.set_defaults(fn=cmd_gold_timing)
    sm = sub.add_parser("smoke", help="CPU smoke: prep -> 2-step train -> registry -> eval stub")
    sm.add_argument("--source", default=str(ROOT / "tests" / "fixtures" / "gretel_sample"))
    sm.add_argument("--out", default="tmp/smoke")
    sm.add_argument("--config", default=str(SMOKE_CONFIG))
    sm.set_defaults(fn=cmd_smoke)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)
