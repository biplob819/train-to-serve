#!/usr/bin/env python3
"""Single-key break check (L-10, L-11, L-13, L-18) of N5.1's new guards, checks and refusals.

The runner is harness/mutate_n31.py's (a scratch copy of the committed tree, this checkout's .venv, no bytecode, no
pytest cache, HF_HUB_OFFLINE=1, a lock, one log per break); only the break list is N5.1's. Each break changes one
thing and runs the tests that should notice: CAUGHT when a test fails, SURVIVED when they all pass, ERROR when pytest
cannot collect, TIMEOUT when the run outlives --timeout. The CPU pipeline test (minutes per run) is not in any break's
test list: every refusal has a unit test.

    python3 harness/mutate_n51.py --work <scratch dir>             # green baseline, then every break
    python3 harness/mutate_n51.py --work <dir> --only S-rank
    python3 harness/mutate_n51.py --check                          # every break applies exactly once; nothing runs
    python3 harness/mutate_n51.py --list
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mutate_n31 import Break, _b, _off, _span, _without, main  # noqa: E402

GT_T, S_T, GU_T, A_T, L_T, NB_T, SC_T = (
    "tests/test_n51_gate.py", "tests/test_n51_serve.py", "tests/test_n51_guards.py", "tests/test_n51_adapters.py",
    "tests/test_n51_land.py", "tests/test_n51_notebook.py", "tests/test_n31_scaling.py")
GA, S, G, A, L, CLI, SC = ("src/t2s/gate.py", "src/t2s/serve.py", "src/t2s/guards.py", "src/t2s/adapters.py",
                           "src/t2s/land_n51.py", "src/t2s/cli.py", "src/t2s/scaling.py")

# The tests' own lists (L-18), repeated here so a key dropped from the code's list is still broken one at a time.
ENGINE_KEYS = ["engine", "engine_version", "engine_args", "sampling", "generation"]
N51_SLOTS = ["Candidates", "Bad adapter", "Bad adapter kept", "Promotion rule", "Default rule", "Adapters on Kaggle",
             "Setups", "Served adapters", "Workload", "Concurrency levels", "Requests and repeats", "Latency metric",
             "Overhead threshold", "Threshold applies to", "Failed requests", "Kaggle hours"]
CONFIG_KEYS = {"TOP_KEYS": ["simulated", "train_config", "gate", "serve"], "GATE_KEYS": ["base", "candidates", "bad"],
               "CANDIDATE_KEYS": ["node", "summary", "zip"],
               "BAD_KEYS": ["label", "source", "corruption", "scale", "seed"],
               "SERVE_KEYS": ["engine", "setups", "workload", "levels", "requests", "warmup", "repeats", "timeout_s"],
               "ENGINE_KEYS": ["gpu_memory_utilization", "max_model_len", "max_lora_rank", "health_timeout_s"],
               "WORKLOAD_KEYS": ["source", "max_tokens"]}
SESSION_KEYS = ["provider", "tag", "commit", "prereg_sha256", "failed_step", "error", "gpus", "driver_cuda",
                "cuda_visible_devices", "cuda_device_order", "kernel_python", "kernel_packages", "vllm", "ibench",
                "cpu_count", "steps_min", "session_hours", "finished_at"]
TOP_FILES = ["session.json", "pip-freeze.txt", "pip-freeze-vllm.txt", "smoke.json", "adapters.json",
             "bad_adapter.json", "gold.json", "gate.json", "serve_default.json", "serve_runs.jsonl", "serving.json"]


def _offs(file: str, tests: tuple[str, ...], prefix: str, lines: dict[str, str]) -> list[Break]:
    """`if` lines turned to `if False:` (a second line, after a newline, is kept as it is)."""
    out = []
    for key, line in lines.items():
        first, *rest = line.split("\n", 1)
        out.append(_b(f"{prefix}-{key}", file, line, _off(first) + ("\n" + rest[0] if rest else ""), *tests))
    return out


def _gate() -> list[Break]:
    out: list[Break] = []
    add = out.append
    ek = _span(GA, "ENGINE_KEYS = (", ")")
    for k in ENGINE_KEYS:
        add(_b(f"GA-engine-key-{k}", GA, ek, _without(ek, k), GT_T))
    out += _offs(GA, (GT_T,), "GA", {
        "rule-text": "    if t.lower() in _RULE_TEXT:",
        "missing-file": "        if missing:\n            problems.append(f\"{lab}: missing eval/",
        "rows": '        if [x["id"] for x in p] != ids:',
        "exclusions": '        if {str(x["id"]): x["excluded"] for x in p if x["excluded"]} != excluded:',
        "scores": "        if not baseline._close({k: committed.get(k) for k in fresh}, fresh):",
        "no-expected": "        if lab != base and lab not in expected:",
        "sha": '        if (lab == base or lab in expected) and meta.get("adapter_sha256") != want:',
        "style": '        if meta.get("style") != STYLE:',
        "model-revision": "            if meta.get(key) != value:",
        "engine": "                if meta.get(key) != metas[base].get(key):",
        "rule-known": "    if rule not in RULES:",
        "base-candidate": "    if base in candidates or base == bad:",
        "bad-candidate": "    if bad is not None and bad in candidates:",
        "distinct": "    if len(set(candidates)) != len(candidates) or not candidates:",
        "named-candidate": '    if rule == "named" and named not in candidates:',
        "refused": '    if problems:\n        out["verdict"] = "refused"',
        "check-files": "    if out:\n        return out\n    fresh",
        "corrupt-kind": "    if kind not in CORRUPTIONS:",
        "corrupt-scale": '    if kind == "scaled" and (scale is None or float(scale) in (0.0, 1.0)):',
        "corrupt-exists": "    if out.exists() and (not out.is_dir() or any(out.iterdir())):",
        "corrupt-sha": "    if got != expected_sha256:",
        "corrupt-no-b": "    if not b_keys:",
    })
    for key, old, new in (
            ("pred-error", "        problems += baseline.pred_error_problems(lab, p)\n", ""),
            ("extracted", 'if [g["id"] for g in gens] != ids or any(', 'if False and [g["id"] for g in gens] != ids or False and any('),
            ("model-key", '(("model", model), ("model_revision", revision))', '(("model_revision", revision),)'),
            ("revision-key", '(("model", model), ("model_revision", revision))', '(("model", model),)'),
            ("named-promoted", "        default = named if named in promoted else None", "        default = named"),
            ("rule-key", 'key = "exec_acc" if rule == "highest_exec_acc" else "ci_low"', 'key = "exec_acc"'),
            ("bad-never-default", "    promoted = [lab for lab in candidates if decisions[lab][\"promote\"]]",
             "    promoted = [lab for lab in labels[1:] if decisions[lab][\"promote\"]]"),
            ("tie-order", "-candidates.index(lab)))", "candidates.index(lab)))"),
            ("blocked", '        out["blocked_bad"] = not decisions[bad]["promote"]', '        out["blocked_bad"] = True'),
            ("verdict-promoted", '"PASS" if out["blocked_bad"] and promoted else "FAIL"',
             '"PASS" if out["blocked_bad"] else "FAIL"'),
            ("default-sha", 'sha = rep["decisions"][d]["adapter_sha256"] if d else None', "sha = None"),
            ("check-gate", '    scaling._diff(json.loads((results / "gate.json").read_text()), fresh, "", out, "gate.json")\n',
             ""),
            ("check-default", '    scaling._diff(json.loads((results / "serve_default.json").read_text()), serve_default(fresh), "", out,\n'
                              '                  "serve_default.json")\n', ""),
            ("noise-norm", "            noise = noise * (norm / float(noise.norm())) if norm > 0 else noise * 0\n", ""),
            ("only-b", '    b_keys = sorted(k for k in tensors if ".lora_B." in k)', "    b_keys = sorted(tensors)"),
            ("negated", "            new[k] = -t", "            new[k] = t"),
            ("copy-config", '    for name in ("adapter_config.json", "README.md"):', "    for name in ():")):
        add(_b(f"GA-{key}", GA, old, new, GT_T))
    return out


def _serve() -> list[Break]:
    out: list[Break] = []
    add = out.append
    for name, keys in CONFIG_KEYS.items():
        span = _span(S, f"\n{name} = (", ")")
        for k in keys:
            add(_b(f"S-{name.lower()}-{k}", S, span, _without(span, k), S_T))
    out += _offs(S, (S_T,), "S", {
        "missing-extra": "    if missing or extra:",
        "simulated-bool": '    if not isinstance(data["simulated"], bool):',
        "candidates": "    if not isinstance(cands, dict) or not cands:",
        "base": '    if g["base"] in cands or not isinstance(g["base"], str):',
        "bad-label": '    if b["label"] in cands or b["label"] == g["base"]:',
        "bad-source": '    if b["source"] not in cands:',
        "corruption": '    if b["corruption"] not in CORRUPTIONS:',
        "scale": '    if (b["corruption"] == "scaled") != (b["scale"] is not None):',
        "workload-source": '    if s["workload"]["source"] != "held-out":',
        "setup-known": "        if name not in SETUPS:",
        "adapters-candidates": "        if unknown:\n            raise ConfigError(f\"serve.setups.{name}.adapters",
        "adapter-count": '        if (name in BASE_SETUPS and n) or (name == "single" and n != 1) or (name == "multi" and n < 2):',
        "required": "        if req not in setups:",
        "rank": '    if int(e["max_lora_rank"]) != rank:',
        "adapter-dirs": "        if missing:\n            raise ConfigError(f\"setup {setup}: no adapter folder",
        "already": "    if done:",
        "prompts": "    if len(prompts) < n + w:",
        "no-models": "    if not models:",
        "concurrency": "    if concurrency < 1:\n        raise ValueError(\"concurrency must be >= 1\")\n    limits",
        "r-twice": "        if rid in seen:",
        "r-plan": "        if setup not in s[\"setups\"] or c not in levels or not isinstance(k, int) or not 0 <= k < repeats:",
        "r-run-id": "        if rid != run_id(setup, c, k):",
        "r-run-json": '        if not (d / "run.json").is_file():',
        "r-field": "            if run.get(key) != want:",
        "r-sim-row": '        if row.get("simulated") is not want_sim:',
        "r-workload": "        if workload != first_workload:",
        "r-max-tokens": '        if row.get("max_tokens") != max_tokens:',
        "r-models": '        if row.get("models") != models:',
        "r-adapters": "        if not isinstance(ads, dict) or list(ads) != list(s[\"setups\"][setup][\"adapters\"]):",
        "r-req-ids": '        if [q.get("req_id") for q in reqs] != list(range(len(reqs))):',
        "r-count": '        if not run.get("stop_reason") and len(reqs) != n:',
        "r-routes": '        if row.get("routes") != [models[q.get("req_id", -1) % len(models)] for q in reqs]:',
        "r-repeats": "            if len(runs) != repeats:",
        "c-stopped": '        if run.get("stop_reason"):',
        "c-failed": '    if failed and failed_rule == "invalid":',
        "c-tokens": "    if off:",
        "v-problems": '    if problems:\n        verdict = "not comparable"',
        "v-invalid": '        if any(v["pass"] is None for v in verdict_levels.values()):',
    })
    for key, old, new in (
            ("levels", "    if (not isinstance(levels, list) or not levels or any(",
             "    if False and (not isinstance(levels, list) or not levels or any("),
            ("max-tokens-min", '_int(s["workload"]["max_tokens"], "serve.workload.max_tokens", 2)',
             '_int(s["workload"]["max_tokens"], "serve.workload.max_tokens", 1)'),
            ("requests-min", '_int(s["requests"], "serve.requests", 1)', '_int(s["requests"], "serve.requests", 0)'),
            ("repeats-min", '_int(s["repeats"], "serve.repeats", 1)', '_int(s["repeats"], "serve.repeats", 0)'),
            ("route", "            model = models[i % len(models)]", "            model = models[0]"),
            ("threshold", 'value <= criteria["threshold"] + _EPS', "True"),
            ("metric", 'get("p50", {}).get(criteria["metric"])', 'get("p50", {}).get("e2e")'),
            ("applies", 'apply = criteria.get("applies") or levels', "apply = levels"),
            ("overhead", "    return a / b - 1 if _num(a) and _num(b) and b > 0 else None",
             "    return a / b if _num(a) and _num(b) and b > 0 else None"),
            ("lora-flag", '        extra += ["--enable-lora", "--max-loras",', '        extra += ["--max-loras",'),
            ("p-candidates", "    if not cands or any(c not in LABELS for c in cands):", "    if False:"),
            ("p-served-count", '    if "multi" not in served or len(served["multi"]) < 2 or len(served.get("single", ["x"])) != 1:',
             '    if "multi" not in served:'),
            ("cp-candidates", '    if parsed["candidates"] != list(g["candidates"]):', "    if False:"),
            ("cp-bad", '    if parsed["bad"] != want_bad:', "    if False:"),
            ("cp-named", '    if rule == "named" and named not in g["candidates"]:', "    if False:"),
            ("cp-setups", '    if parsed["setups"] != list(s["setups"]):', "    if False:"),
            ("cp-served", '    if parsed["served"] != want_served:', "    if False:"),
            ("cp-max-tokens", '    if parsed["max_tokens"] != s["workload"]["max_tokens"]:', "    if False:"),
            ("cp-levels", '    if parsed["levels"] != s["levels"]:', "    if False:"),
            ("cp-requests", '    if (parsed["requests"], parsed["warmup"], parsed["repeats"]) != (s["requests"], s["warmup"], s["repeats"]):',
             "    if False:"),
            ("cp-applies", '    if ap is not None and (not ap or any(c not in s["levels"] for c in ap)):', "    if False:"),
            ("threshold-scale", 'round(float(th.group(1)) / 100, 9)', 'round(float(th.group(1)), 9)'),
            ("hash-check", '            if run.get("config_hash") != run_config_hash(run):', "            if False:"),
            ("hash-set", '                run["config_hash"] = run_config_hash(run)',
             '                run["config_hash"] = run_config_hash({**run, "concurrency": 1})')):
        add(_b(f"S-{key}", S, old, new, S_T))
    return out


def _guards() -> list[Break]:
    out: list[Break] = []
    add = out.append
    slots = _span(G, "N51_SLOTS = (", ")")
    for label in N51_SLOTS:
        add(_b(f"G-slot-key-{label.lower().replace(' ', '-')}", G, slots, _without(slots, label), GU_T))
    add(_b("G-registered", G, ', "n51": (N51_AMENDMENT, N51_SLOTS)}', "}", GU_T))
    add(_b("G-slots-checked", G, '    problems += slot_problems(section, N51_SLOTS, "N5.1")', "    pass", GU_T))
    add(_b("G-parse", G, "        parsed = serve.parse_amendment(section)\n    except ValueError as exc:\n        return [str(exc)]",
           "        parsed = serve.parse_amendment(section)\n    except ValueError:\n        return []", GU_T))
    add(_b("G-config", G, "    return serve.config_problems(parsed, serve_cfg)", "    return []", GU_T))
    out += _offs(G, (GU_T,), "G", {
        "simulated": '    if serve_cfg.get("simulated") is not False:\n        return\n    problems = n51_prereg_problems',
        "refuse": '    if problems:\n        raise RefusedRun("measured N5.1 step refused (Amendment 3): "',
    })
    add(_b("G-generate-n51", G, '        if amendment == "n51":  # the eval passes', '        if False:  # the eval passes', GU_T))
    add(_b("G-generate-serve-config", G, "    return n51_prereg_problems(cfg, root)\n", "    return []\n", GU_T))
    add(_b("C-serve-cfg-guard", CLI, "    guards.check_n51(cfg)\n    return cfg", "    return cfg", GU_T))
    return out


def _adapters() -> list[Break]:
    out: list[Break] = []
    add = out.append
    out += _offs(A, (A_T,), "A", {
        "summary": '        if s.get("model") not in (None, model) or not (isinstance(sha, str) and len(sha) == 64):',
        "zip-link": '        if spec["zip"] in files and not os.path.islink(d / spec["zip"]):',
        "symlink": "        if stat.S_ISLNK(mode):",
        "duplicate": '            if info.filename.startswith(inner + "/"):',
        "oversize": "        elif info.file_size > MAX_FILE_BYTES:",
        "base-model": '    if c.get("base_model_name_or_path") != spec["model"]:',
        "rank": '    if c.get("r") != spec["r"]:',
        "targets": '    if sorted(c.get("target_modules") or []) != sorted(spec["targets"]):',
        "exists": "    if out.exists() and (not out.is_dir() or any(out.iterdir())):",
        "not-found": "        if not found:",
        "sha": '            if got != spec["sha256"]:',
    })
    for key, old, new in (
            ("follow-links", "os.walk(search, followlinks=False)", "os.walk(search, followlinks=True)"),
            ("removed", "            tried += [f\"{lab}: {x} ({src})\" for x in p]\n            shutil.rmtree(dest, ignore_errors=True)\n",
             "            tried += [f\"{lab}: {x} ({src})\" for x in p]\n"),
            ("zip-first", 'key=lambda kp: (kp[0] != "zip", str(kp[1])))', 'key=lambda kp: (kp[0] == "zip", str(kp[1])))'),
            ("first-passing", "                kept = (kind, src, got)\n                break\n", "                kept = (kind, src, got)\n"),
            ("none-kept", "        if kept is None:\n            problems += tried", "        if kept is None:\n            pass"),
            ("ok", '"ok": not problems and len(adapters) == len(spec_by_label)', '"ok": True'),
            ("required", "                if f not in members:", "                if False:")):
        add(_b(f"A-{key}", A, old, new, A_T))
    return out


def _land() -> list[Break]:
    out: list[Break] = []
    add = out.append
    keys = _span(L, "SESSION_KEYS = (", ")")
    for k in SESSION_KEYS:
        add(_b(f"L-session-key-{k}", L, keys, _without(keys, k), L_T))
    tf = _span(L, "TOP_FILES = (", ")")
    for k in ("gate.json", "serving.json", "adapters.json", "bad_adapter.json", "serve_default.json"):
        add(_b(f"L-top-{k}", L, tf, _without(tf, k), L_T))
    out += _offs(L, (L_T,), "L", {
        "no-amendment": "    if slots is None:\n        raise Refused(f\"docs/prereg.md at {tag} has no",
        "prereg-problems": "        if problems:\n            raise Refused([f\"prereg at {tag}: {p}\"",
        "cvd": '    if s.get("cuda_visible_devices", "0") != "0":',
        "order": '    if s.get("cuda_device_order", "PCI_BUS_ID") != "PCI_BUS_ID":',
        "gpus-t4": "        elif any(expect.gpu_name not in g for g in gpus):",
        "adapters-ok": '    if d.get("ok") is not True or d.get("problems") != []:',
        "adapters-sha": "            if a.get(key) != want:",
        "bad-field": "        if d.get(key) != want:\n            p.append(f\"bad_adapter.json {key}",
        "bad-sha": "    if not (isinstance(sha, str) and n21.HEX64.fullmatch(sha)) or sha in expect.expected.values():",
        "eval-rows": "                if n != expect.n_eval:",
        "raw-field": "            if run.get(key) != want:\n                p.append(f\"{w} {key}",
        "raw-gpu": '        if not (isinstance(run.get("gpu_name"), str) and expect.gpu_name in run["gpu_name"]):',
        "full-missing": "    if full:\n        rep.problems += [f\"missing {f}: a full run writes it\"",
        "prereg-now": "    if expect.prereg_now_sha256 != expect.prereg_sha256:",
        "serving-plan": '            if isinstance(serving, dict) and serving.get("problems"):',
    })
    for key, old, new in (
            ("raw-schema", "    p = list(serve.raw_schema_problems(root))", "    p = []"),
            ("adapters-list", "    if sorted(got) != sorted(expect.expected):", "    if False:"),
            ("cpu", '    if "cpu_count" in s and not (', '    if False and "cpu_count" in s and not ('),
            ("gate-check", "            return gate.check(root, root / \"eval\", **gate_kwargs(expect, root))", "            return []"),
            ("serving-check", "            out = serve.check(root, expect.serve_cfg, expect.criteria, expect.train_cfg)",
             "            out = []"),
            ("raw-simulated", '("simulated", False), ("provider", expect.provider),', '("provider", expect.provider),'),
            ("raw-engine", '(("engine", "vllm"), ("simulated", False),', '(("simulated", False),'),
            ("raw-git", '("git_sha", expect.tag_commit), ("model", m["name"]),', '("model", m["name"]),'),
            ("raw-revision", '("model_revision", m.get("revision")),\n', "\n"),
            ("raw-ids", "or (parts[0] == \"raw\" and bool(serve.RUN_ID.fullmatch(parts[1])) and parts[2] in RAW_FILES))",
             "or (parts[0] == \"raw\" and parts[2] in RAW_FILES))"),
            ("written-raw", '        return BENCH_STEP[m.group("setup")]', "        return None"),
            ("written-gate", '"gold.json": "gate", "gate.json": "gate",', '"gold.json": "gate",'),
            ("written-serving", ', "serving.json": "serve-report"}', "}"),
            ("bad-source-sha", '("source_sha256", expect.expected[b["source"]]),', ""),
            ("bad-simulated", ',\n                      ("simulated", False)):', "):"),
            ("default-rule", "    rule, named = expect.default_rule\n", '    rule, named = "highest_ci_low", None\n')):
        add(_b(f"L-{key}", L, old, new, L_T))
    return out


def _notebook_and_minors() -> list[Break]:
    out: list[Break] = []
    add = out.append
    nb = "notebooks/kaggle/n51_promote_serve.ipynb"
    for key, old, new in (
            ("prereg-pin", 'PREREG_SHA256 = \\"915d990341a175a14c85e5eef82d84c3e1b83662efc8a5003d36172df021fb5b\\"',
             'PREREG_SHA256 = \\"4a0f6a768176c42dcf8b439b00353ce23e99222ec7de8d2d06d8d433ccf20246\\"'),
            ("ibench-tag", "inference-bench@v0.4.1\\\"\\n", "inference-bench@v0.4.0\\\"\\n"),
            ("deadline", "--deadline-s 2220\\\")\"\n   ]\n  },\n  {\n   \"cell_type\": \"code\",\n   \"execution_count\": null,\n   \"metadata\": {},\n   \"outputs\": [],\n   \"source\": [\n    \"# One vLLM server for the single",
             "--deadline-s 2400\\\")\"\n   ]\n  },\n  {\n   \"cell_type\": \"code\",\n   \"execution_count\": null,\n   \"metadata\": {},\n   \"outputs\": [],\n   \"source\": [\n    \"# One vLLM server for the single"),
            ("bad-pass", " --pass bad={WORK}/adapters/bad", ""),
            ("cvd", 'os.environ[\\"CUDA_VISIBLE_DEVICES\\"] = \\"0\\"', 'os.environ[\\"CUDA_VISIBLE_DEVICES\\"] = \\"0,1\\"')):
        add(_b(f"N-{key}", nb, old, new, NB_T))
    add(_b("M-e-length", SC, "    if len(a) != len(b):  # N4.1 verifier minor M-e", "    if False:  # N4.1 verifier minor M-e", SC_T))
    add(_b("M-b-wording", "src/t2s/land_n41.py", '                "peak through the step")', '                "peak")',
           "tests/test_n41_land.py"))
    return out


def breaks() -> list[Break]:
    return [*_gate(), *_serve(), *_guards(), *_adapters(), *_land(), *_notebook_and_minors()]


if __name__ == "__main__":
    sys.exit(main(make=breaks, doc=__doc__))
