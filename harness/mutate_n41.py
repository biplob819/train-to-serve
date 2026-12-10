#!/usr/bin/env python3
"""Single-key break check (L-10, L-11, L-13, L-18) of N4.1's new guards, checks and refusals.

The runner is harness/mutate_n31.py's (a scratch copy of the committed tree, this checkout's .venv, no bytecode, no
pytest cache, HF_HUB_OFFLINE=1, a lock, one log per break); only the break list is N4.1's. Each break changes one
thing and runs the tests that should notice: CAUGHT when a test fails, SURVIVED when they all pass, ERROR when pytest
cannot collect, TIMEOUT when the run outlives --timeout.

    python3 harness/mutate_n41.py --work <scratch dir>             # green baseline, then every break
    python3 harness/mutate_n41.py --work <dir> --only T-quant-type
    python3 harness/mutate_n41.py --check                          # every break applies exactly once; nothing runs
    python3 harness/mutate_n41.py --list
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mutate_n31 import Break, _b, _off, _span, _without, main  # noqa: E402

QUANT_T, G_T, M_T, P_T, NB_T, L_T, FF_T = (
    "tests/test_n41_quant.py", "tests/test_n41_guards.py", "tests/test_n41_methods.py", "tests/test_n41_pipeline.py",
    "tests/test_n41_notebook.py", "tests/test_n41_land.py", "tests/test_n41_fullfit.py")
TR, G, M, CLI, L, D = ("src/t2s/train.py", "src/t2s/guards.py", "src/t2s/methods.py", "src/t2s/cli.py",
                       "src/t2s/land_n41.py", "src/t2s/dist.py")
NB = "notebooks/kaggle/n41_lora_vs_qlora.ipynb"
FF = "src/t2s/fullfit.py"

# The tests' own lists (L-18), repeated here so a key dropped from the code's list is still broken one at a time.
QUANT_BNB_KEYS = ["load_in_4bit", "bnb_4bit_quant_type", "bnb_4bit_use_double_quant", "bnb_4bit_compute_dtype"]
N41_SLOTS = ["Methods", "Model", "QLoRA recipe", "Global batch", "Steps", "LoRA baseline", "Repeats", "Eval",
             "Memory criterion", "Speed criterion", "Quality criterion", "Target loss", "Full fine-tune", "Kaggle hours"]
FULL_KEYS = ["optimizer", "fused"]
FIT_TOP_FILE = "full_fit.json"
METHOD_KEYS = ["method", "quant", "prereg_amendment", "train.time_budget_s"]
ENGINE_KEYS = ["engine_version", "engine_args", "sampling"]
SESSION_KEYS = ["provider", "tag", "commit", "prereg_sha256", "failed_step", "error", "gpus", "driver_cuda",
                "cuda_visible_devices", "cuda_device_order", "kernel_python", "kernel_packages", "vllm", "cpu_count",
                "steps_min", "full_fit_error", "session_hours", "finished_at"]
KERNEL_PACKAGES = ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "torchao_removed"]


def _offs(file: str, tests: tuple[str, ...], prefix: str, lines: dict[str, str]) -> list[Break]:
    """`if` lines turned to `if False:` (a second line, after a newline, is kept as it is)."""
    out = []
    for key, line in lines.items():
        first, *rest = line.split("\n", 1)
        out.append(_b(f"{prefix}-{key}", file, line, _off(first) + ("\n" + rest[0] if rest else ""), *tests))
    return out


def breaks() -> list[Break]:
    out: list[Break] = []
    add = out.append
    # ---- the QLoRA config, the 4-bit load and the quantization check (t2s.train)
    bnb = _span(TR, "QUANT_BNB_KEYS = (", ")")
    for k in QUANT_BNB_KEYS:
        add(_b(f"T-bnb-key-{k}", TR, bnb, _without(bnb, k), QUANT_T))
    add(_b("T-kbit-key", TR, 'QUANT_KEYS = (*QUANT_BNB_KEYS, "prepare_kbit_training")', "QUANT_KEYS = QUANT_BNB_KEYS",
           QUANT_T))
    add(_b("T-methods-full", TR, 'METHODS = ("lora", "qlora")', 'METHODS = ("lora", "qlora", "full")', QUANT_T))
    out += _offs(TR, (QUANT_T,), "T", {
        "method-known": '    if cfg.get("method") not in METHODS:',
        "quant-on-lora": "        if quant is not None:",
        "quant-block": "    if not isinstance(quant, dict):",
        "load-in-4bit": '    if quant["load_in_4bit"] is not True:',
        "quant-type": '    if quant["bnb_4bit_quant_type"] not in QUANT_TYPES:',
        "compute-dtype": '    if quant["bnb_4bit_compute_dtype"] not in COMPUTE_DTYPES:',
        "bools": "        if not isinstance(quant[key], bool):",
        "qlora-one-gpu": '    if int(cfg.get("gpus", 0)) != 1:',
        "quant-device-cuda": "    if not torch.cuda.is_available():\n        raise RuntimeError(\"a 4-bit",
        "place-skip": ('    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", '
                       'False):'),
        "kbit-prep": '    if cfg.get("method") == "qlora" and cfg["quant"]["prepare_kbit_training"]:',
        "quant-problem-lora": "    if four:",
        "quant-check-method": '    if cfg.get("method") != "qlora":\n        rep["problems"].append(f"quant-check',
        "quant-check-cuda": "    elif not cuda:",
    })
    # Lines whose `if` is not the first line, or that end in a comment: written out
    add(_b("T-quant-missing", TR, "    missing = [k for k in QUANT_KEYS if k not in quant]\n    if missing:",
           "    missing = [k for k in QUANT_KEYS if k not in quant]\n    if False:", QUANT_T))
    add(_b("T-quant-mismatch-raised", TR, "    if problem := quant_problem(cfg, facts):  # before the registry",
           "    if False:  # before the registry", QUANT_T, G_T))
    add(_b("T-quant-unknown", TR, '    unknown = sorted(set(quant) - set(QUANT_KEYS))\n    if unknown:',
           '    unknown = sorted(set(quant) - set(QUANT_KEYS))\n    if False:', QUANT_T))
    add(_b("T-kbit-flag", TR, ' and cfg["quant"]["prepare_kbit_training"]:', ":", QUANT_T))
    add(_b("T-bnb-config-passed", TR, '{"quantization_config": bnb_config(cfg), ', "{", QUANT_T))
    add(_b("T-device-map", TR, '"device_map": {"": _quant_device()}', '"device_map": "auto"', QUANT_T))
    add(_b("T-linear4bit-module", TR, 'type(mod).__module__.startswith("bitsandbytes")', "True", QUANT_T))
    add(_b("T-quant-problem-qlora", TR, '        if cfg["simulated"] or (facts["quantized"] and '
                                        'facts["linear4bit_modules"] > 0):', "        if True:", QUANT_T, G_T))
    add(_b("T-quant-problem-both", TR, '(facts["quantized"] and facts["linear4bit_modules"] > 0)',
           '(facts["quantized"] or facts["linear4bit_modules"] > 0)', QUANT_T))
    add(_b("T-summary-method", TR, '"method": cfg["method"], "quant": quantization_kwargs(cfg), **facts,',
           '"method": "lora", "quant": quantization_kwargs(cfg), **facts,', P_T))
    # ---- the N4.1 amendment guard (t2s.guards)
    slots = _span(G, "N41_SLOTS = (", ")")
    for label in N41_SLOTS:
        add(_b(f"G-slot-key-{label.lower().replace(' ', '-')}", G, slots, _without(slots, label), G_T))
    add(_b("G-registered", G, ', "n41": (N41_AMENDMENT, N41_SLOTS),', ",", G_T))
    add(_b("G-base-prereg-first", G, "    problems = prereg_problems(text)\n    section = amendment_slots(text, "
                                     "N41_AMENDMENT)",
           "    problems = []\n    section = amendment_slots(text, N41_AMENDMENT)", G_T))
    add(_b("G-slots-checked", G, '    problems += slot_problems(section, N41_SLOTS, "N4.1")', "    pass", G_T))
    add(_b("G-configs-checked", G, "        problems += [p for p in _n41_config_problems(section, cfg) if p not in "
                                   "problems]", "        pass", G_T))
    add(_b("G-lora-pattern", G, r'r"(?<!Q)LoRA\b"', r'r"LoRA\b"', G_T))
    add(_b("G-negation-read", G, "    return m.group(1) is None", "    return True", G_T))
    add(_b("G-criteria-parsed", G, "        methods.parse_criteria(section)\n", "", G_T))
    add(_b("G-target-parsed", G, '        methods.parse_target(section["Target loss"])', "        pass", G_T))
    add(_b("G-dispatch", G, '(n41_prereg_problems if amendment == "n41" else n31_prereg_problems)([cfg], root)',
           "n31_prereg_problems([cfg], root)", G_T))
    out += _offs(G, (G_T,), "G", {
        "amendment-absent": "    if section is None:\n        return [*problems, (f\"docs/prereg.md has no '## {N41_AMENDMENT}'",
        "methods": '    if not re.search(pattern, slots["Methods"]):',
        "recipe-lora-skip": '    if method != "qlora":\n        return problems',
        "quant-type": '    if not re.search(rf"\\b{qtype}\\b", recipe, re.IGNORECASE):',
        "compute-dtype": '    if not re.search(rf"\\b(?:{dtype}|{short})\\b", recipe, re.IGNORECASE):',
        "recipe-flags": "        if _names(recipe, phrase) is not q[key]:",
        "unknown-amendment": "    if amendment not in AMENDMENTS:\n        raise RefusedRun(f\"unknown prereg amendment",
    })
    add(_b("G-measured-n41", G, '    problems = n41_prereg_problems(cfgs, root)\n    if problems:\n        raise '
                                'RefusedRun("measured N4.1', '    problems = n41_prereg_problems(cfgs, root)\n    if '
                                'False:\n        raise RefusedRun("measured N4.1', G_T))
    # ---- the method report (t2s.methods)
    mk = _span(M, "METHOD_KEYS = (", ")")
    for k in METHOD_KEYS:
        add(_b(f"M-method-key-{k}", M, mk, _without(mk, k), M_T, QUANT_T))
    ek = _span(M, "ENGINE_KEYS = (", ")")
    for k in ENGINE_KEYS:
        add(_b(f"M-engine-key-{k}", M, ek, _without(ek, k), M_T))
    add(_b("D-allowed", D, "    allowed = tuple(allowed)", "    allowed = tuple(DIST_KEYS)", M_T, QUANT_T))
    add(_b("M-configs-compared", M, "dist.comparable_problems(cfg_lora, cfg_qlora,",
           "dist.comparable_problems(cfg_lora, cfg_lora,", M_T))
    add(_b("M-run-problems", M, "        problems += scaling._run_problems(label, runs[label], cfg) + "
                                "_method_problems(label, runs[label], cfg)",
           "        problems += _method_problems(label, runs[label], cfg)", M_T))
    add(_b("M-method-problems", M, "        problems += scaling._run_problems(label, runs[label], cfg) + "
                                   "_method_problems(label, runs[label], cfg)",
           "        problems += scaling._run_problems(label, runs[label], cfg)", M_T))
    add(_b("M-pair", M, '    problems += scaling.pair_problems(runs[LORA], runs[QLORA], "for LoRA", "for QLoRA")',
           "    pass", M_T))
    add(_b("M-quant-problem", M, "    elif problem := train.quant_problem(", "    elif problem := None and "
                                                                           "train.quant_problem(", M_T))
    add(_b("M-pred-errors", M, "        problems += baseline.pred_error_problems(lab, p)", "        pass", M_T))
    add(_b("M-extracted", M, 'generate.extract_sql(g["text"]) != x["prediction"]', "False", M_T))
    add(_b("M-memory-ratio", M, '"memory_ratio": _ratio(qa, la)', '"memory_ratio": _ratio(la, qa)', M_T))
    add(_b("M-speed-steady", M, '"speed_ratio": _ratio(qo["steady_tokens_per_s"], lo["steady_tokens_per_s"])',
           '"speed_ratio": _ratio(qo["tokens_per_s"], lo["tokens_per_s"])', M_T))
    add(_b("M-diff-ci-order", M, "promote.paired_bootstrap_ci(lc, qc, seed=seed)",
           "promote.paired_bootstrap_ci(qc, lc, seed=seed)", M_T))
    add(_b("M-verdict-memory", M, 'v["value"] <= c["max_ratio"]', 'v["value"] >= c["max_ratio"]', M_T))
    add(_b("M-verdict-speed", M, 'v["value"] >= c["min_ratio"]', 'v["value"] <= c["min_ratio"]', M_T))
    add(_b("M-verdict-ci-lower", M, 'vs["exec_acc_diff_ci"][0] >= -c["ci_margin"]',
           'vs["exec_acc_diff"] >= -c["ci_margin"]', M_T))
    add(_b("M-verdict-point", M, 'vs["exec_acc_diff"] >= -c["point_margin"]',
           'vs["exec_acc_diff_ci"][0] >= -c["point_margin"]', M_T))
    add(_b("M-verdict-promotion", M, 'checks["promotion_vs_base"] = bool(vs_base[QLORA]["promote"])',
           'checks["promotion_vs_base"] = bool(vs_base[LORA]["promote"])', M_T))
    add(_b("M-verdict-all", M, '        verdict = "PASS" if all(v["pass"] for v in verdicts.values() if v["judged"]) '
                               'else "FAIL"', '        verdict = "PASS"', M_T))
    add(_b("M-final-window", M, "FINAL_WINDOW = 50", "FINAL_WINDOW = 5", M_T))
    add(_b("M-parse-reported", M, "    return _clean(value).lower() == REPORTED", "    return False", M_T, G_T))
    add(_b("M-parse-ratio", M, "        out[key] = {name: round(float(m.group(1)) / 100, 6)}",
           "        out[key] = {name: float(m.group(1))}", G_T))
    add(_b("M-parse-margin-sign", M, '            key, v = "point_margin", -float(m.group(1)) + 0.0',
           '            key, v = "point_margin", float(m.group(1))', G_T))
    add(_b("M-parse-unknown-part", M, "            raise ValueError(f\"slot 'Quality criterion' part {part!r}",
           "            continue\n            raise ValueError(f\"slot 'Quality criterion' part {part!r}", G_T))
    add(_b("M-margin-negative-only", M, '_MARGIN = r"at least (-\\d+(?:\\.\\d+)?|0(?:\\.0+)?) points?"',
           '_MARGIN = r"at least -?(\\d+(?:\\.\\d+)?) points?"', G_T))
    add(_b("M-target-amendment-2", M, "    return guards.amendment_slots(text, guards.N41_AMENDMENT)",
           "    return guards.amendment_slots(text)", M_T))
    add(_b("M-check-recomputes", M, '    scaling._diff(committed, json.loads(json.dumps(fresh)), "", out, '
                                    '"methods.json")', "    pass", M_T))
    add(_b("M-quality-rows", M, "    for r in baseline.quality_rows(summary, scores):", "    for r in []:", P_T))
    out += _offs(M, (M_T,), "M", {
        "methods-sides": '    if cfg_lora.get("method") != "lora" or cfg_qlora.get("method") != "qlora":',
        "summary-method": '    if s.get("method") != cfg["method"]:',
        "summary-quant": '    if s.get("quant") != train.quantization_kwargs(cfg):',
        "measured-memory": "            if not _num(rank.get(key)):",
        "eval-rows": '        if [x["id"] for x in p] != ids:',
        "eval-exclusions": '        if {str(x["id"]): x["excluded"] for x in p if x["excluded"]} != excluded:',
        "scores-follow": "        if not baseline._close({k: committed.get(k) for k in scores[lab]}, scores[lab]):",
        "meta-adapter": '        if meta.get("adapter_sha256") != want:',
        "meta-style": '        if meta.get("style") != STYLE:',
        "meta-model": "            if meta.get(key) != value:",
        "engine-compared": "                if meta.get(key) != metas[BASE].get(key):",
        "not-comparable": '    if not comparable:\n        verdict = "not comparable"',
        "no-criteria": '    elif criteria is None:\n        verdict = "no criteria"',
        "target-none": '    if re.match(r"\\s*none\\b", value, re.IGNORECASE):\n        return None',
    })
    out += _offs(M, (G_T,), "M", {"parse-duplicate": "        if q[key] not in (None, False):"})
    # ---- the CLI calls the guards before anything loads (t2s.cli)
    add(_b("C-quant-check-guard", CLI, '    guards.check_amendment("n41", [cfg])\n', "", G_T))
    add(_b("C-method-report-guards", CLI, '    guards.check_amendment("n41", [cl, cq])\n    prepared = data.read_prepared('
                                          'Path(a.data))\n    guards.check_measured_run(cl, prepared, amendment="n41")\n'
                                          '    guards.check_measured_run(cq, prepared, amendment="n41")\n',
           "    prepared = data.read_prepared(Path(a.data))\n", G_T))
    add(_b("C-generate-prereg", CLI, "    guards.check_measured_run(cfg, prepared, amendment=a.prereg)\n    rows = "
                                     "prepared", "    guards.check_measured_run(cfg, prepared)\n    rows = prepared",
           G_T))
    add(_b("C-method-report-exit", CLI, '    return 1 if not rep["comparable"] else 0', "    return 0", P_T))
    add(_b("C-land-tag", CLI, '    tag = mod.TAG if a.node != "N2.1" and a.tag == land.TAG else a.tag',
           "    tag = a.tag", L_T))
    # ---- the landing (t2s.land_n41)
    keys = _span(L, "SESSION_KEYS = (", ")")
    for k in SESSION_KEYS:
        add(_b(f"L-session-key-{k}", L, keys, _without(keys, k), L_T))
    pk = _span(L, "KERNEL_PACKAGES = (", ")")
    for k in KERNEL_PACKAGES:
        add(_b(f"L-kernel-{k}", L, pk, _without(pk, k), L_T))
    for k, text in (("method", '("method", cfg["method"]), '), ("quant", '("quant", train.quantization_kwargs(cfg)), '),
                    ("quantized", ', ("quantized", q)'),
                    ("qc-quantized", '("quantized", True),'),
                    ("qc-quant", ',\n                      ("quant", train.quantization_kwargs(expect.cfg_qlora))')):
        add(_b(f"L-key-{k}", L, text, "", L_T))
    qc = '    for key, want in (("ok", True), ("problems", []), ("cuda", True), ("quantized", True),'
    for k, text in (("qc-ok", '("ok", True), '), ("qc-problems", '("problems", []), '), ("qc-cuda", '("cuda", True), ')):
        add(_b(f"L-key-{k}", L, qc, qc.replace(text, "", 1), L_T))
    add(_b("L-method-run-called", L, "               + _method_run_problems(lab, ts, cfgs[lab]))", "               )",
           L_T))
    add(_b("L-n31-run-called", L, "lambda lab=lab, ts=ts: n31._run_problems(lab, ts, cfgs[lab], expect)",
           "lambda lab=lab, ts=ts: []", L_T))
    add(_b("L-later-step", L, "        rep.problems += n31.later_files_problems(\n", "        rep.problems += [] or (\n",
           L_T))
    add(_b("L-by-smoke", L, '"smoke.json": "vllm-smoke", ', "", L_T))
    add(_b("L-by-registry", L, '"registry.sqlite": "train-qlora",', "", L_T))
    add(_b("L-by-methods", L, ', "methods.json": "report",', ",", L_T))
    add(_b("L-by-predictions", L, '"predictions.jsonl": "report"', '"predictions.jsonl": "generate"', L_T))
    add(_b("L-run-step", L, 'RUN_STEP = {LORA: "train-lora", QLORA: "train-qlora"}',
           'RUN_STEP = {LORA: "train-lora", QLORA: "train-lora"}', L_T))
    add(_b("L-required", L, '        rep.problems += [f"missing {f}: a full run writes it" for f in REQUIRED_FILES if f '
                            'not in have]', "        pass", L_T))
    add(_b("L-required-eval-samples", L, "for f in EVAL_FILES), EVAL_SAMPLES)", "for f in EVAL_FILES))", L_T))
    add(_b("L-smoke-checked", L, 'lambda d, e: [f"smoke: {x}" for x in generate.smoke_report_problems(d)]',
           "lambda d, e: []", L_T))
    add(_b("L-methods-checked", L, '            return found\n        _guard(rep.problems, "methods.json", _methods)',
           '            return []\n        _guard(rep.problems, "methods.json", _methods)', L_T))
    add(_b("L-registry", L, '        _guard(rep.problems, "registry.sqlite", lambda: n31._registry_problems(root, '
                            'summaries, expect, cfgs))', "        pass", L_T))
    add(_b("L-gpus-empty", L, "        if not isinstance(gpus, list) or not gpus or not all(",
           "        if not isinstance(gpus, list) or not all(", L_T))
    out += _offs(L, (L_T,), "L", {
        "visible": '    if s.get("cuda_visible_devices", "0") != "0":',
        "order": '    if s.get("cuda_device_order", "PCI_BUS_ID") != "PCI_BUS_ID":',
        "t4": "        elif any(expect.gpu_name not in g for g in gpus):",
        "linear4bit": "    if not isinstance(n, int) or isinstance(n, bool) or (n <= 0 if q else n != 0):",
        "qc-linear4bit": "    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:",
        "report-checked": "            if passed(step):",
        "missing-after-pass": "        elif not full and passed(step):",
        "eval-rows": "                if n != expect.n_eval:",
        "prereg-now": "    if expect.prereg_now_sha256 != expect.prereg_sha256:",
        "tag-amendment": "    if slots is None:\n        raise Refused(",
        "tag-prereg": "    if problems:\n        raise Refused([f\"prereg at {tag}",
    })
    add(_b("L-cpu-count", L, '    if "cpu_count" in s and not (isinstance(s["cpu_count"], int)',
           '    if False and not (isinstance(s["cpu_count"], int)', L_T))
    # ---- the notebook (the committed .ipynb, JSON-escaped; its tests read it)
    for key, old, new in (("one-gpu", r'CUDA_VISIBLE_DEVICES\"] = \"0\"', r'CUDA_VISIBLE_DEVICES\"] = \"0,1\"'),
                          ("clone-outside", r'CLONE_DIR = \"/tmp/t2s-clone\"', r'CLONE_DIR = \"/kaggle/working\"'),
                          ("prereg-sha", "assert got == PREREG_SHA256", "assert got or PREREG_SHA256"),
                          ("prereg-pinned", "PREREG_SHA256 = \\\"4a0f6a76", "PREREG_SHA256 = \\\"0a0f6a76"),
                          ("full-fit-config", "-m t2s full-fit --config configs/train/fullfit_0p5b.yaml",
                           "-m t2s full-fit --config configs/train/lora_1gpu.yaml"),
                          ("budget-full-fit", r'\"full-fit\": 15', r'\"full-fit\": 30'),
                          ("qlora-first", r'\"prep\": 15, \"train-qlora\": 190, \"train-lora\": 160,',
                           r'\"prep\": 15, \"train-lora\": 160, \"train-qlora\": 190,'),
                          ("after-failure-used", 'measured_after_failure(\\"full-fit\\",', 'measured(\\"full-fit\\",'),
                          ("after-failure-needs", r'NEEDS_DATA = (\"setup\", \"vllm-smoke\", \"prep\")',
                           r'NEEDS_DATA = (\"setup\", \"vllm-smoke\", \"prep\", \"generate\")'),
                          ("after-failure-skip", r'FAILED[\"step\"] in NEEDS_DATA:', r'FAILED[\"step\"] is not None:'),
                          ("after-failure-error", 'FULL_FIT_ERROR = f\\"{type(exc).__name__}: {exc}\\"[:2000]',
                           'FULL_FIT_ERROR = None'),
                          ("session-full-fit-error", r'\"full_fit_error\": FULL_FIT_ERROR,', r'\"full_fit_error\": None,'),
                          ("omp-one", r'OMP_NUM_THREADS\"] = \"1\"', r'OMP_NUM_THREADS\"] = \"4\"'),
                          ("bnb-no-deps", r'-m pip install -q --no-deps \"{BNB_SPEC}\"', r'-m pip install -q \"{BNB_SPEC}\"'),
                          ("quant-check", "-m t2s quant-check --config configs/train/qlora_1gpu.yaml --out "
                                          "results/n41/quant_check.json", "-m t2s peft-check --config "
                                                                          "configs/train/qlora_1gpu.yaml"),
                          ("torchao-removed", "{PY} -m pip uninstall -y -q torchao", "true"),
                          ("lora-prereg", "--config configs/train/lora_1gpu.yaml --prereg n41 --data data/processed "
                                          "--label run-lora", "--config configs/train/lora_1gpu.yaml --data "
                                                              "data/processed --label run-lora"),
                          ("generate-engine", "--engine vllm --pass base", "--engine hf --pass base"),
                          ("prefix", "--out {out} --prefix n41", "--out {out}"),
                          ("stale", "    if stale := stale_outputs():", "    if False:"),
                          ("stale-prefix", r'n.startswith(\"n41\")', r'n.startswith(\"n31\")'),
                          ("cpu-count", r'\"cpu_count\": os.cpu_count(),', r'\"cpu_count\": 1,'),
                          ("budget-qlora", r'\"train-qlora\": 190', r'\"train-qlora\": 160'),
                          ("shared-runner", "seen |= _descendants(p.pid)", "seen |= set()")):
        add(_b(f"N-{key}", NB, old, new, NB_T))
    out += _fullfit_breaks()
    return out


def _fullfit_breaks() -> list[Break]:
    """The full fine-tune memory-fit probe (D-19): its loader, the probe, its guard, its command and its landing."""
    out: list[Break] = []
    add = out.append
    out += _offs(FF, (FF_T,), "FF", {
        "simulated": '    if not isinstance(cfg.get("simulated"), bool):',
        "method": '    if cfg.get("method") != "full":',
        "lora": '    if cfg.get("lora") is not None:',
        "quant": '    if "quant" in cfg:',
        "gpus": '    if int(cfg.get("gpus", 0)) != 1:',
        "backend": '    if cfg.get("dist_backend") != "none":',
        "dtype": '    if cfg["model"].get("dtype") != "float32":',
        "full-block": "    if not isinstance(full, dict):",
        "full-missing": "    if missing:\n        raise ValueError(f\"{path}: the `full` block",
        "full-unknown": "    if unknown:\n        raise ValueError(f\"{path}: unknown `full` keys",
        "optimizer": '    if full["optimizer"] not in OPTIMIZERS:',
        "fused-bool": '    if not isinstance(full["fused"], bool):',
        "no-cuda": '    if not cuda and cfg["simulated"] is False:',
        "checkpointing": '        if t.get("gradient_checkpointing"):',
        "finite": "        if not bool(torch.isfinite(loss.detach()).all()):",
        "states": '        if rep["optimizer_states"] != rep["trainable_tensors"]:',
    })
    fk = _span(FF, "FULL_KEYS = (", ")")
    for k in FULL_KEYS:
        add(_b(f"FF-full-key-{k}", FF, fk, _without(fk, k), FF_T))
    for key, old, new in (
            ("opt-lr", 'lr=float(cfg["train"]["lr"])', "lr=1e-3"),
            ("opt-fused", 'fused=bool(cfg["full"]["fused"])', "fused=False"),
            ("trainable", "            p.requires_grad_(True)", "            p.requires_grad_(p.ndim > 1)"),
            ("longest", 'train.longest_micro_batch(examples, int(t["micro_batch"]))', 'examples[: int(t["micro_batch"])]'),
            ("oom-caught", "    except torch.cuda.OutOfMemoryError as exc:", "    except MemoryError as exc:"),
            ("oom-stage", '"oom_stage": stage,', '"oom_stage": "load",'),
            ("stage-forward", '        stage = "forward"\n', ""),
            ("stage-backward", '        stage = "backward"\n', ""),
            ("stage-step", '        stage = "optimizer step"\n', ""),
            ("step-runs", "        _step(opt)\n", ""),
            ("fits-problems", '        rep["step_fits"] = rep["fits"] = None if rep["problems"] else True',
             '        rep["step_fits"] = rep["fits"] = True'),
            ("fwd-bwd-fits", '        rep["fwd_bwd_fits"] = True\n', ""),
            ("oom-fwd-bwd", '"fwd_bwd_fits": stage == "optimizer step"', '"fwd_bwd_fits": False'),
            ("oom-step-fits", '"fits": False, "step_fits": False,', '"fits": False, "step_fits": None,'),
            ("ok", '    rep["ok"] = not rep["problems"]\n    rep["wall_s"]', '    rep["ok"] = True\n    rep["wall_s"]'),
            ("judged", '"judged": False,', '"judged": None,')):
        add(_b(f"FF-{key}", FF, old, new, FF_T))
    # the guard and the command
    out += _offs(G, (FF_T,), "G-ff", {
        "probe-word": '        if _names(value, "memory-fit probe") is not True:',
        "model": '        if not re.search(rf"{re.escape(name)}(?![\\w.-])", value):',
        "revision": "        if not rev or rev not in value:",
        "refuse": '    if problems:\n        raise RefusedRun("measured full-fit probe refused: "',
    })
    add(_b("G-ff-amendment", G, "    problems = n41_prereg_problems([], root)", "    problems = []", FF_T))
    add(_b("G-ff-data", G, "    return problems + [p for p in data if p not in problems]", "    return problems", FF_T))
    add(_b("G-ff-simulated", G, '    if cfg.get("simulated") is not False:\n        return\n    problems = fullfit_problems',
           '    if True:\n        return\n    problems = fullfit_problems', FF_T))
    add(_b("C-ff-guard", CLI, "    guards.check_fullfit(cfg, prepared)\n", "", FF_T))
    add(_b("C-ff-exit", CLI, '"peak_mem_alloc_mb_step")}))\n    return 0 if report["ok"] else 1',
           '"peak_mem_alloc_mb_step")}))\n    return 0', FF_T))
    # the landing
    tf = _span(L, "TOP_FILES = (", ")")
    add(_b("L-ff-top-file", L, tf, _without(tf, FIT_TOP_FILE), L_T))
    fs = _span(L, "FAILABLE_STEPS = (", ")")
    add(_b("L-ff-failable", L, fs, _without(fs, "full-fit"), L_T))
    add(_b("L-ff-written-by", L, ', "full_fit.json": "full-fit"}', "}", L_T))
    add(_b("L-ff-checked", L, "            _guard(rep.problems, rel, lambda: _full_fit_problems(docs.get(rel), expect))",
           "            pass", L_T))
    add(_b("L-ff-called", L, '    _full_fit_landing(rep, docs, have, full, failed_at, passed("full-fit"),',
           '    (lambda *a: None)(rep, docs, have, full, failed_at, passed("full-fit"),', L_T))
    # review minor 4: the probe after a later failure
    fa = _span(L, "FULL_FIT_AFTER = (", ")")
    for k in ("train-qlora", "train-lora", "generate", "report"):
        add(_b(f"L-ff-after-{k}", L, fa, _without(fa, k), L_T))
    add(_b("L-ff-after-later", L, 'lambda rel: None if rel == "full_fit.json" and failed_at in FULL_FIT_AFTER else written_by(rel))',
           "written_by)", L_T))
    add(_b("L-ff-after-error-note", L, "    if after and error is not None:\n        rep.notes.append(",
           "    if False:\n        rep.notes.append(", L_T))
    add(_b("L-ff-after-checked", L, "        if (passed or after) and error is None:", "        if passed and error is None:", L_T))
    add(_b("L-ff-after-missing", L, "    elif after and error is None:\n        rep.problems.append(f\"missing {rel}: the probe runs",
           "    elif False:\n        rep.problems.append(f\"missing {rel}: the probe runs", L_T))
    add(_b("L-ff-session-error", L, '    if ffe is not None and (not isinstance(ffe, str) or s.get("failed_step") not in FULL_FIT_AFTER):',
           "    if False:", L_T))
    # D-20: the two answers
    out += _offs(L, (L_T,), "L-ff-two", {
        "fwd-bool": "    if not isinstance(fb_fits, bool):",
        "step-is-fits": "    if st_fits is not fits:",
        "fwd-consistent": "        if fb_fits is not want_fb:",
    })
    add(_b("L-ff-two-want", L, 'want_fb = True if fits else d.get("oom_stage") == "optimizer step"', "want_fb = True", L_T))
    add(_b("L-ff-two-facts", L, '("fits", "fwd_bwd_fits", "step_fits", "oom_stage",', '("fits", "oom_stage",', L_T))
    add(_b("L-ff-two-reached", L, 'fit.get("fwd_bwd_fits") is True,\n', "True,\n", L_T))
    add(_b("L-ff-keys", L, '    p = [f"{w} has no {k}" for k in fullfit.REPORT_KEYS if k not in d]', "    p = []", L_T))
    lines = {
        "a": '    for key, want in (("ok", True), ("problems", []), ("simulated", False), ("cuda", True), ("judged", False),',
        "b": '                      ("model", f["model"]["name"]), ("model_revision", f["model"].get("revision")),',
        "c": '                      ("dtype", f["model"]["dtype"]), ("batch", int(f["train"]["micro_batch"])),',
        "d": '                      ("optimizer", f["full"]["optimizer"]), ("fused", f["full"]["fused"]),',
    }
    import re as _re
    for line in lines.values():
        for m in _re.finditer(r'\("(\w+)", [^()]*(?:\([^()]*\)[^()]*)*\), ?', line):
            add(_b(f"L-ff-want-{m.group(1)}", L, line, line.replace(m.group(0), "", 1), L_T))
    add(_b("L-ff-want-lr", L, '                      ("lr", float(f["train"]["lr"]))):', "                      ):", L_T))
    out += _offs(L, (L_T,), "L-ff", {
        "fits-bool": "    if not isinstance(fits, bool):\n        return [*p, f\"{w} fits is",
        "oom-none": '        if d.get("oom_stage") is not None:',
        "fwd-bwd": "        if not (_num(fb) and fb > 0):",
        "step": "        if not (_num(st) and st > 0):",
        "order": "        elif _num(fb) and fb > st:",
        "states": '        if not (_num(n) and n > 0 and n == d.get("trainable_tensors")):',
        "stage": '        if d.get("oom_stage") not in fullfit.STAGES:',
        "error": '        if not (isinstance(d.get("error"), str) and d["error"].strip()):',
    })
    add(_b("L-ff-gpu", L, '    if "gpu_name" in d and not (', "    if False and not (", L_T))
    add(_b("L-ff-trainable", L, '    if "trainable_params" in d and not (', "    if False and not (", L_T))
    add(_b("L-ff-row", L, "        what += f\"; {full_fit_lines(facts['full_fit'], facts['full_fit_model'])}\"",
           "        pass", L_T))
    return out


if __name__ == "__main__":
    sys.exit(main(make=breaks, doc=__doc__))
