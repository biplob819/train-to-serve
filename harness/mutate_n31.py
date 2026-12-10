#!/usr/bin/env python3
"""Single-key break check (L-10, L-11, L-13) of N3.1's new guards and refusals.

Each break changes one thing (one key of a set a guard loops over, or one guard) in a scratch copy of this checkout,
runs the tests that should notice, and restores the file. A break is CAUGHT when a test fails, SURVIVED when they all
pass, ERROR when pytest cannot even collect (an import or syntax error is not a catch), TIMEOUT when the run outlives
--timeout (its whole process group is killed).

    python3 harness/mutate_n31.py --work <scratch dir>             # green baseline, then every break
    python3 harness/mutate_n31.py --work <dir> --only G-owner-to-set
    python3 harness/mutate_n31.py --check                          # every break applies exactly once; nothing runs
    python3 harness/mutate_n31.py --list

The copy is the committed tree (git ls-files) and runs on this checkout's .venv with PYTHONPATH pointing at the
copy's src/ (subprocesses inherit it), PYTHONDONTWRITEBYTECODE=1, no pytest cache and HF_HUB_OFFLINE=1, so a
stale .pyc or a network call can neither hide nor fake a catch (L-10, L-11). A lock keeps two runs from sharing a work
folder. Results: <work>/mutations.tsv and one log per break in <work>/logs.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUARDS_T, DIST_T, PIPE_T, SCAL_T, LAND_T, NB_T = (
    "tests/test_n31_guards.py", "tests/test_n31_dist.py", "tests/test_n31_pipeline.py", "tests/test_n31_scaling.py",
    "tests/test_n31_land.py", "tests/test_n31_notebook.py")
W01_T = "tests/test_w01_scaffold.py"
G, D, TR, CLI, S, L = ("src/t2s/guards.py", "src/t2s/dist.py", "src/t2s/train.py", "src/t2s/cli.py",
                       "src/t2s/scaling.py", "src/t2s/land_n31.py")
GPU, NB = "src/t2s/gpu.py", "notebooks/kaggle/n31_lora_2gpu.ipynb"


@dataclass(frozen=True)
class Break:
    id: str
    file: str
    old: str
    new: str
    tests: tuple[str, ...]


def _b(id_, file, old, new, *tests):
    return Break(id_, file, old, new, tuple(tests))


def _span(file: str, start: str, end: str) -> str:
    text = (ROOT / file).read_text(encoding="utf-8")
    i = text.index(start)
    return text[i:text.index(end, i) + len(end)]


def _without(text: str, item: str) -> str:
    """`text` (a tuple literal) with one quoted item dropped."""
    out, n = re.subn(rf'"{re.escape(item)}",\s*', "", text, count=1)
    if not n:
        out, n = re.subn(rf',\s*"{re.escape(item)}"', "", text, count=1)
    if not n:
        raise SystemExit(f"cannot drop {item!r} from {text!r}")
    return out


def _off(cond: str) -> str:
    """`if <cond>:` (leading spaces kept) -> `if False:`."""
    return re.sub(r"(\s*)(el)?if .*:$", lambda m: f"{m.group(1)}{m.group(2) or ''}if False:", cond, count=1, flags=re.DOTALL)


N31_SLOTS = ["Strategy", "Model", "Global batch", "Steps", "Baseline", "Repeats", "Threshold applies to",
             "Quality check", "Target loss", "Kaggle hours"]
SESSION_KEYS = ["provider", "tag", "commit", "prereg_sha256", "failed_step", "error", "gpus", "driver_cuda",
                "gpu_topology", "cuda_visible_devices", "cuda_device_order", "kernel_python", "kernel_packages",
                "steps_min", "session_hours", "finished_at"]
KERNEL_PACKAGES = ["torch", "transformers", "peft", "accelerate", "torchao_removed"]
RUN_KEYS = {"label": '("label", label), ', "model": '("model", cfg["model"]["name"]),',
            "model_revision": '("model_revision", cfg["model"].get("revision")), ',
            "data_hash": '("data_hash", expect.data_hash),', "config_hash": '("config_hash", train.config_hash(cfg)), ',
            "steps": '("steps", int(cfg["train"]["max_steps"])),', "world_size": '("world_size", world), ',
            "wrapper": '("wrapper", wrapper), ', "simulated": '("simulated", False), ', "fp16": '("fp16", True),'}
DIST_CHECK_KEYS = {"ok": '("ok", True), ', "problems": '("problems", []), ', "world_size": '("world_size", 2), ',
                   "backend": '("backend", "nccl"), '}
SESSION_EQ = {"provider": '("provider", expect.provider), ', "tag": '("tag", expect.tag), ',
              "commit": '("commit", expect.tag_commit),', "prereg": '("prereg_sha256", expect.prereg_sha256)'}


def breaks() -> list[Break]:
    out: list[Break] = []
    add = out.append
    # ---- the N3.1 prereg amendment guard (t2s.guards)
    add(_b("G-owner-to-set", G, r'r"|\bOWNER TO SET\b")', r'r"|\bNEVER-MATCHES\b")', GUARDS_T, W01_T))
    add(_b("G-amendment-absent", G, "    if slots is None:\n        return [*problems,",
           "    if False:\n        return [*problems,", GUARDS_T))
    for kind, line in (("missing", "        if value is None:"), ("empty", "        elif not value.strip():"),
                       ("unfilled", "        elif m := PLACEHOLDER.search(value):")):
        add(_b(f"G-slot-{kind}", G, line, _off(line), GUARDS_T))
    add(_b("G-section-ends", G, "    return rest[: nxt.start()] if nxt else rest", "    return rest", GUARDS_T))
    add(_b("G-base-prereg-first", G, "    problems = prereg_problems(text)\n    slots = amendment_slots(text)",
           "    problems = []\n    slots = amendment_slots(text)", GUARDS_T))
    for slot, line in (("model", '    if name not in slots["Model"]:'),
                       ("strategy", ('    if backend in dist.STRATEGIES and not re.search(rf"\\b{backend}\\d*\\b", '
                                    'slots["Strategy"], re.IGNORECASE):')),
                       ("global-batch", '    if _first_int(slots["Global batch"]) != gb:'),
                       ("steps", '    if _first_int(slots["Steps"]) != steps:')):
        add(_b(f"G-agrees-{slot}", G, line, _off(line), GUARDS_T))
    slots = _span(G, "N31_SLOTS = (", ")")
    for label in N31_SLOTS:
        add(_b(f"G-slot-key-{label.lower().replace(' ', '-')}", G, slots, _without(slots, label), GUARDS_T))
    add(_b("G-config-names-amendment", G, '        amendment = cfg.get("prereg_amendment")', "        pass", GUARDS_T))
    add(_b("G-unknown-amendment", G, "    if amendment is not None and amendment not in AMENDMENTS:",
           "    if False:", GUARDS_T))
    add(_b("G-n31-configs", G, "    problems = n31_prereg_problems(cfgs, root)\n    if problems:",
           "    problems = n31_prereg_problems(cfgs, root)\n    if False:", GUARDS_T))
    # ---- the CLI calls the guards before anything loads (t2s.cli)
    add(_b("C-train-prereg-flag", CLI, "    guards.check_measured_run(cfg, prepared, amendment=a.prereg)\n    w = dist",
           "    guards.check_measured_run(cfg, prepared)\n    w = dist", GUARDS_T))
    add(_b("C-dist-check-guard", CLI, "    guards.check_n31_configs([cfg])\n", "", GUARDS_T))
    add(_b("C-scaling-guard", CLI, "    guards.check_n31_configs([c1, c2])\n", "", GUARDS_T))
    add(_b("C-registry-rank-0", CLI, ' if w.main else None\n    try:', ' if True else None\n    try:', PIPE_T))
    add(_b("C-samples-gathered", CLI, '                rows = [r for g in gathered for r in g["rows"]]',
           "                rows = sampler.rows", PIPE_T))
    add(_b("C-sampler-own-gpu", CLI, "gpu.Sampler(gpu.smi_reader(w.local_rank))", "gpu.Sampler(gpu.smi_reader())",
           PIPE_T))
    add(_b("C-scaling-exit", CLI, '    return 0 if rep["comparable"] else 1', "    return 0", PIPE_T))
    # ---- world, device, wrapper and comparability checks (t2s.dist, t2s.train)
    for key, line in (("world-size", "    if world_size != gpus:"),
                      ("dataparallel", "    if on_cuda and world_size == 1 and visible_cuda > 1:"),
                      ("visible", ('    if cfg["train"].get("device") == "cuda" and world_size > 1 and '
                                  'visible_cuda < world_size:')),
                      ("wrapper", "    if got != want:"), ("epoch", "    if need > n_examples:"),
                      ("config-differs", '        if a.get(key, "<absent>") != b.get(key, "<absent>"):'),
                      ("global-batch", "    if global_batch(one) != global_batch(two):"),
                      ("fsdp-unknown-keys", "    if unknown:")):
        add(_b(f"D-{key}", D, line, _off(line), DIST_T))
    add(_b("D-find-unused-explicit", D, '        out["ddp_find_unused_parameters"] = bool(d["find_unused_parameters"])\n',
           "", DIST_T))
    add(_b("D-launch-no-restarts", D, '"--max-restarts", "0", ', "", DIST_T))
    add(_b("D-dist-check-timeout", "src/t2s/distcheck.py", '        c["dist"]["timeout_s"] = CHECK_TIMEOUT_S\n',
           "        pass\n", DIST_T))
    add(_b("T-check-world", TR, "    dist.check_world(cfg, w.world_size, torch.cuda.device_count() if cuda else 0)\n",
           "", DIST_T))
    add(_b("T-registry-on-rank-0", TR, "    if w.main != (registry is not None):", "    if False:", DIST_T))
    add(_b("T-epoch", TR, "        raise dist.WorldMismatch(problem)\n    collator", "        pass\n    collator",
           DIST_T))
    add(_b("T-wrapper-checked", TR, "            if problem:\n                raise dist.WorldMismatch(problem)",
           "            if False:\n                raise dist.WorldMismatch(problem)", DIST_T))
    add(_b("T-consumed-not-collator", TR, '            n, p = int(inputs["attention_mask"].sum()), '
                                          'int(inputs["input_ids"].numel())',
           '            n, p = collator.tokens - counts["tokens"], int(inputs["input_ids"].numel())', PIPE_T))
    add(_b("GPU-rank-device", GPU, "    dev = visible[int(local_rank)] if int(local_rank) < len(visible) else "
                                   "str(int(local_rank))",
           '    dev = visible[0] if visible else "0"', DIST_T))
    # ---- the scaling report refuses what is not the same training (t2s.scaling)
    for key, line in (("config-hash", '    if s.get("config_hash") != train.config_hash(cfg):'),
                      ("world", '    if s.get("world_size") != world or len(s.get("ranks") or []) != world:'),
                      ("wrapper", '    if s.get("wrapper") != want_wrapper:'),
                      ("run-global-batch", '    if s.get("global_batch") != dist.global_batch(cfg):'),
                      ("token-sum", '        if sum(r["tokens"] for r in st) != s.get("consumed_tokens"):'),
                      ("padded-sum", ('        if sum(r["padded_tokens"] for r in st) != '
                                     's.get("consumed_padded_tokens"):')),
                      ("ranks-sum", "        if sum(r.get(key, 0) for r in s.get(\"ranks\") or []) != s.get(key):"),
                      ("steps", '    if s1.get("steps") != s2.get("steps"):'),
                      ("missing-run", "    if not f.is_file():\n        raise MissingRun"),
                      ("numbers-recomputed", "        if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):"),
                      ("values-recomputed", "    elif a != b:")):
        add(_b(f"S-{key}", S, line, _off(line.split("\n")[0]) + ("\n" + line.split("\n", 1)[1] if "\n" in line
                                                                   else ""), SCAL_T))
    step_eq = '(x["tokens"], x["padded_tokens"]) != (y["tokens"], y["padded_tokens"])'
    add(_b("S-step-tokens-nonpad", S, step_eq, 'x["padded_tokens"] != y["padded_tokens"]', SCAL_T))
    add(_b("S-step-tokens-padded", S, step_eq, 'x["tokens"] != y["tokens"]', SCAL_T))
    add(_b("S-configs-compared", S, '    problems = [f"configs: {p}" for p in dist.comparable_problems(cfg_one, '
                                    'cfg_two)]', "    problems = []", SCAL_T))
    add(_b("S-verdict", S, '        verdict = "PASS" if efficiency >= threshold else "FAIL"',
           '        verdict = "PASS"', SCAL_T))
    # ---- the landing (t2s.land_n31)
    keys = _span(L, "SESSION_KEYS = (", ")")
    for k in SESSION_KEYS:
        add(_b(f"L-session-key-{k}", L, keys, _without(keys, k), LAND_T))
    pk = _span(L, "KERNEL_PACKAGES = (", ")")
    for k in KERNEL_PACKAGES:
        add(_b(f"L-kernel-{k}", L, pk, _without(pk, k), LAND_T))
    for k, text in SESSION_EQ.items():
        add(_b(f"L-session-eq-{k}", L, text, "", LAND_T))
    for k, text in RUN_KEYS.items():
        add(_b(f"L-run-key-{k}", L, text, "", LAND_T))
    for k, text in DIST_CHECK_KEYS.items():
        add(_b(f"L-dist-check-{k}", L, text, "", LAND_T))
    add(_b("L-dist-check-simulated", L, '("backend", "nccl"), ("simulated", False)', '("backend", "nccl")', LAND_T))
    for key, line in (("later-step", "        if at > stop:"),
                      ("failed-step-run-files", '        elif at == stop and rel.startswith("runs/"):'),
                      ("visible-devices", '    if "cuda_visible_devices" in s and s["cuda_visible_devices"] != "0,1":'),
                      ("device-order", '    if "cuda_device_order" in s and s["cuda_device_order"] != "PCI_BUS_ID":'),
                      ("two-gpus", "        elif len(gpus) != 2:"),
                      ("t4s", "        elif not all(expect.gpu_name in g for g in gpus):"),
                      ("rank-t4", ('        if not isinstance(r.get("gpu_name"), str) or expect.gpu_name not in '
                                  'r["gpu_name"]:')),
                      ("rank-memory", "            if not n21._num(r.get(key), positive=True):"),
                      ("every-gpu-sampled", "    if have != list(range(world)):"),
                      ("registry-run", "            if len(rows) != 1:"),
                      ("prereg-now", "    if expect.prereg_now_sha256 != expect.prereg_sha256:"),
                      ("never-overwrite", "    if blocked := _existing_run(results, top):"),
                      ("tag-amendment", "    if slots is None:\n        raise Refused("),
                      ("tag-prereg", "    if problems:\n        raise Refused([f\"prereg at {tag}")):
        first, *rest = line.split("\n", 1)
        add(_b(f"L-{key}", L, line, _off(first) + ("\n" + rest[0] if rest else ""), LAND_T))
    add(_b("L-required-files", L, '        rep.problems += [f"missing {f}: a full run writes it" for f in REQUIRED_FILES '
                                  'if f not in have]', "        pass", LAND_T))
    add(_b("L-scaling-recomputed", L, "            found = scaling.check(root, expect.cfg_one, expect.cfg_two, "
                                      "threshold=expect.threshold,", "            found = [] or scaling.check(root, "
                                      "expect.cfg_one, expect.cfg_two, threshold=0.0,", LAND_T))
    # ---- the notebook (the committed .ipynb; its tests read it)
    for key, old, new in (("two-gpus", "device_count() >= 2", "device_count() >= 1"),
                          ("baseline-one-gpu", "CUDA_VISIBLE_DEVICES=0 {PY} -m t2s train", "{PY} -m t2s train"),
                          ("torchao-removed", "{PY} -m pip uninstall -y -q torchao", "true"),
                          ("prefix", "--out {out} --prefix n31", "--out {out}"),
                          ("stale", "    if stale := stale_outputs():", "    if False:"),
                          # pre-run review of t2s-n31-v1: B1 (stop every worker, bounded pipe wait), M1, minors 2, 3
                          ("scan-tree", "seen |= _descendants(p.pid)", "seen |= set()"),
                          # the reviewed bug: only the step's own process group is signalled (the SIGKILL in
                          # _stop is doubled by run()'s final kill on purpose, so a break of either alone survives)
                          ("signal-every-process", "own = os.getpgid(0)", "own = os.getpgid(0); handles = set()"),
                          # re-check minor: a recorded PID reused by another process, and the kernel itself
                          ("same-process", "table[pid][1] == start and ", ""),
                          ("never-the-kernel", "if pid != me and pid in table", "if pid in table"),
                          ("pid-max", "_pid_max(),", "None,"),
                          ("pipe-wait-bounded", "end = time.time() + PIPE_JOIN_S", "end = time.time() + 3600"),
                          ("overrun-raises", "    if over:", "    if False:"),
                          ("clone-outside", r'CLONE_DIR = \"/tmp/t2s-clone\"', r'CLONE_DIR = \"/kaggle/working\"'),
                          ("prereg-sha", "assert got == PREREG_SHA256", "assert got or PREREG_SHA256"),
                          ("omp-one", r'OMP_NUM_THREADS\"] = \"1\"', r'OMP_NUM_THREADS\"] = \"4\"')):
        add(_b(f"N-{key}", NB, old, new, NB_T))
    add(_b("L-omp-num-threads", L, '        if r.get("omp_num_threads") != "1":', '        if False:', LAND_T))
    add(_b("T-omp-recorded", TR, '"omp_num_threads": os.environ.get("OMP_NUM_THREADS")', '"omp_num_threads": "1"',
           PIPE_T))
    add(_b("DC-lora-before-pg", "src/t2s/distcheck.py",
           '    lora_params = dist.lora_param_count(model_config(cfg), cfg["lora"])\n', "    lora_params = None\n", DIST_T))
    return out


# ---------------------------------------------------------------- running

def _copy_tree(work: Path) -> Path:
    tree = work / "tree"
    if tree.exists():
        shutil.rmtree(tree)
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], check=True, capture_output=True).stdout
    for rel in filter(None, files.decode().split("\0")):
        src = ROOT / rel
        if src.is_file():
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, tree / rel)
    return tree


def _env(tree: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_ADDOPTS", "GIT_"))}
    env.update(PYTHONPATH=str(tree / "src"), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    return env


def _clear_caches(tree: Path) -> None:
    for d in tree.rglob("__pycache__"):
        shutil.rmtree(d, ignore_errors=True)


def _pytest(tree: Path, tests: tuple[str, ...], timeout: int) -> tuple[str, float, str]:
    _clear_caches(tree)
    cmd = [str(ROOT / ".venv" / "bin" / "python"), "-m", "pytest", "-q", "-x", "-c", "pyproject.toml", "-o",
           "addopts=", "-p", "no:cacheprovider", *tests]
    start = time.monotonic()
    p = subprocess.Popen(cmd, cwd=tree, env=_env(tree), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return "TIMEOUT", time.monotonic() - start, out.decode(errors="replace")
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)  # anything the tests left in the group (torchrun workers)
        except (ProcessLookupError, PermissionError):
            pass
    text = out.decode(errors="replace")
    return {0: "SURVIVED", 1: "CAUGHT"}.get(p.returncode, "ERROR"), time.monotonic() - start, text


def check(items: list[Break]) -> list[str]:
    problems, seen = [], set()
    for b in items:
        if b.id in seen:
            problems.append(f"{b.id}: duplicate id")
        seen.add(b.id)
        n = (ROOT / b.file).read_text(encoding="utf-8").count(b.old)
        if n != 1:
            problems.append(f"{b.id}: {b.file} holds the text {n} times, want 1: {b.old!r}")
        if b.old == b.new:
            problems.append(f"{b.id}: the break changes nothing")
    return problems


def main(argv: list[str] | None = None, make=None, doc: str | None = None) -> int:
    """`make` builds the break list (default: N3.1's); harness/mutate_n41.py passes its own."""
    ap = argparse.ArgumentParser(description=(doc or __doc__).split("\n\n")[0])
    ap.add_argument("--work", type=Path, help="scratch folder (outside the repo)")
    ap.add_argument("--only", nargs="*", help="break ids to run")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true", help="each break applies exactly once; run nothing")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per pytest run")
    ap.add_argument("--no-baseline", action="store_true", help="skip the green baseline (not for a counted pass)")
    args = ap.parse_args(argv)
    items = (make or breaks)()
    if args.list:
        for b in items:
            print(f"{b.id}\t{b.file}\t{' '.join(b.tests)}")
        return 0
    problems = check(items)
    if args.check or problems:
        print("\n".join(problems) or f"{len(items)} breaks, each applies exactly once")
        return 1 if problems else 0
    if args.work is None:
        ap.error("--work is required to run")
    work = args.work.resolve()
    if work == ROOT or ROOT in work.parents:
        ap.error("--work must be outside the repo")
    work.mkdir(parents=True, exist_ok=True)
    lock = (work / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"another run holds {work / '.lock'}", file=sys.stderr)
        return 2
    if args.only:
        unknown = set(args.only) - {b.id for b in items}
        if unknown:
            ap.error(f"unknown break ids: {sorted(unknown)}")
        items = [b for b in items if b.id in args.only]
    tree = _copy_tree(work)
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    if not args.no_baseline:
        tests = tuple(sorted({t for b in items for t in b.tests}))
        outcome, secs, text = _pytest(tree, tests, timeout=args.timeout * 3)
        (logs / "baseline.log").write_text(text)
        print(f"baseline ({len(tests)} files): {'green' if outcome == 'SURVIVED' else outcome} in {secs:.0f} s",
              flush=True)
        if outcome != "SURVIVED":
            print(text[-3000:])
            return 1
    rows = []
    for b in items:
        path = tree / b.file
        original = path.read_text(encoding="utf-8")
        try:
            path.write_text(original.replace(b.old, b.new, 1), encoding="utf-8")
            outcome, secs, text = _pytest(tree, b.tests, args.timeout)
        finally:
            path.write_text(original, encoding="utf-8")
        (logs / f"{b.id}.log").write_text(text)
        failed = next((ln for ln in text.splitlines() if ln.startswith(("FAILED", "ERROR"))), "")
        rows.append((b.id, outcome, f"{secs:.0f}", failed[:200]))
        print(f"{outcome:8} {secs:5.0f} s  {b.id}  {failed[:120]}", flush=True)
    with (work / "mutations.tsv").open("w") as f:
        f.write("id\toutcome\tseconds\tfirst_failure\n")
        f.writelines("\t".join(r) + "\n" for r in rows)
    counts = {k: sum(r[1] == k for r in rows) for k in ("CAUGHT", "SURVIVED", "ERROR", "TIMEOUT")}
    print(f"{len(rows)} breaks: " + ", ".join(f"{k.lower()} {v}" for k, v in counts.items()))
    return 0 if counts["CAUGHT"] == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
