"""Guards for measured runs (N2.1): prereg first, the committed held-out set only, and no weights in results.

- A config with `simulated: false` may train, generate or score only when docs/prereg.md is non-empty with no
  unfilled slot, and the prepared data's hash and eval count equal the committed manifest
  (results/data/gretel_manifest.json, D-7, D-8).
- `bundle` zips a results folder and refuses if any weight file is inside it (never commit weights).
- N3.1: a measured 2-GPU run (a config with `prereg_amendment: n31`, or `--prereg n31`) also needs docs/prereg.md to
  hold "## Amendment 1: N3.1 2-GPU scaling" with every slot in N31_SLOTS filled (`OWNER TO SET` is unfilled) and the
  Strategy, Model, Global batch and Steps slots agreeing with every config of the run.
- N4.1: a measured LoRA-vs-QLoRA step (a config with `prereg_amendment: n41`, or `--prereg n41`) needs
  "## Amendment 2: N4.1 LoRA vs QLoRA" with every slot in N41_SLOTS filled, the Methods, Model, QLoRA recipe, Global
  batch and Steps slots agreeing with every config, and criteria and a target loss that t2s.methods can apply.
  The full fine-tune memory-fit probe (`t2s full-fit`, D-19) also needs the Full fine-tune slot to say "memory-fit
  probe" and name the probe config's model and revision, and the committed held-out set.
- N5.1: a measured promotion-gate or serving step (configs/serve/multilora.yaml with `simulated: false`, or
  `generate --prereg n51`) needs "## Amendment 3: N5.1 promotion gate and multi-LoRA serving" with every slot in
  N51_SLOTS filled, every slot in a form t2s.serve.parse_amendment applies, and the slots that set the plan agreeing
  with the serving config. Until the owner answers, the amendment is docs/prereg-n51-draft.md, outside docs/prereg.md.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path("results") / "data" / "gretel_manifest.json"
# The same unfilled-slot pattern as the W0.1 prereg test.
PLACEHOLDER = re.compile(r"\[[^\]\n]{0,15}\](?!\()|<[A-Za-z?]+>|\{[A-Za-z?]+\}|\bX+(?:\.X+)?%|_{3,}|\(date\)|\bTBD\b|\bTODO\b"
                         r"|\bOWNER TO SET\b")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".onnx", ".h5")


N31_AMENDMENT = "Amendment 1: N3.1 2-GPU scaling"
N31_SLOTS = ("Strategy", "Model", "Global batch", "Steps", "Baseline", "Repeats", "Threshold applies to",
             "Quality check", "Target loss", "Kaggle hours")
N41_AMENDMENT = "Amendment 2: N4.1 LoRA vs QLoRA"
N41_SLOTS = ("Methods", "Model", "QLoRA recipe", "Global batch", "Steps", "LoRA baseline", "Repeats", "Eval",
             "Memory criterion", "Speed criterion", "Quality criterion", "Target loss", "Full fine-tune",
             "Kaggle hours")
N41_FULL_SLOT = "Full fine-tune"
N51_AMENDMENT = "Amendment 3: N5.1 promotion gate and multi-LoRA serving"
N51_SLOTS = ("Candidates", "Bad adapter", "Bad adapter kept", "Promotion rule", "Default rule", "Adapters on Kaggle",
             "Setups", "Served adapters", "Workload", "Concurrency levels", "Requests and repeats", "Latency metric",
             "Overhead threshold", "Threshold applies to", "Failed requests", "Kaggle hours")
SERVE_CONFIG = Path("configs") / "serve" / "multilora.yaml"
AMENDMENTS = {"n31": (N31_AMENDMENT, N31_SLOTS), "n41": (N41_AMENDMENT, N41_SLOTS), "n51": (N51_AMENDMENT, N51_SLOTS)}
_SLOT = re.compile(r"^- \*\*(?P<label>[^*]+)\*\*:[ \t]*(?P<value>.*?)[ \t]*$", re.MULTILINE)


class RefusedRun(RuntimeError):
    """A measured run, or a results bundle, that must not go ahead."""


def _prereg_text(root: Path) -> str:
    prereg = Path(root) / "docs" / "prereg.md"
    return prereg.read_text() if prereg.is_file() else ""


def prereg_problems(text: str) -> list[str]:
    if not text.strip():
        return ["docs/prereg.md is missing or empty"]
    if m := PLACEHOLDER.search(text):
        return [f"docs/prereg.md has an unfilled slot {m.group()!r}"]
    return []


def amendment_section(text: str, title: str = N31_AMENDMENT) -> str | None:
    """The body of "## <title>" up to the next "## " heading, or None when there is no such section."""
    m = re.search(rf"^## {re.escape(title)}[ \t]*$", text, re.MULTILINE)
    if not m:
        return None
    rest = text[m.end():]
    nxt = re.search(r"^## ", rest, re.MULTILINE)
    return rest[: nxt.start()] if nxt else rest


def amendment_slots(text: str, title: str = N31_AMENDMENT) -> dict[str, str] | None:
    """`- **Label**: value` lines of the amendment, in order (None when the section is missing)."""
    body = amendment_section(text, title)
    if body is None:
        return None
    return {m["label"].strip(): m["value"] for m in _SLOT.finditer(body)}


def _first_int(value: str) -> int | None:
    m = re.search(r"\d[\d,]*", value)
    return int(m.group().replace(",", "")) if m else None


def slot_problems(slots: dict[str, str], labels: tuple[str, ...], node: str) -> list[str]:
    """Each slot of `labels` that is missing, empty or unfilled (N3.1's and N4.1's amendments)."""
    problems = []
    for label in labels:
        value = slots.get(label)
        if value is None:
            problems.append(f"the {node} amendment has no slot '{label}'")
        elif not value.strip():
            problems.append(f"the {node} amendment slot '{label}' is empty")
        elif m := PLACEHOLDER.search(value):
            problems.append(f"the {node} amendment slot '{label}' is unfilled ({m.group()!r})")
    return problems


def _slot_config_problems(slots: dict[str, str], cfg: dict) -> list[str]:
    from t2s import dist

    problems = _shared_config_problems(slots, cfg)
    backend = cfg.get("dist_backend", "none")
    if backend in dist.STRATEGIES and not re.search(rf"\b{backend}\d*\b", slots["Strategy"], re.IGNORECASE):
        problems.append(f"slot 'Strategy' ({slots['Strategy']!r}) does not name the config's strategy {backend}")
    return problems


def _shared_config_problems(slots: dict[str, str], cfg: dict) -> list[str]:
    """The Model, Global batch and Steps slots against a config (both amendments have them)."""
    from t2s import dist

    problems = []
    name = cfg["model"]["name"]
    if name not in slots["Model"]:
        problems.append(f"slot 'Model' ({slots['Model']!r}) does not name the config's model {name}")
    gb = dist.global_batch(cfg)
    if _first_int(slots["Global batch"]) != gb:
        problems.append(f"slot 'Global batch' ({slots['Global batch']!r}) is not the config's global batch {gb}")
    steps = int(cfg["train"]["max_steps"])
    if _first_int(slots["Steps"]) != steps:
        problems.append(f"slot 'Steps' ({slots['Steps']!r}) is not the config's {steps} steps")
    return problems


def n31_prereg_problems(cfgs: list[dict], root: Path | None = None) -> list[str]:
    """Why the N3.1 amendment does not allow a measured run of these configs ([] when it does)."""
    text = _prereg_text(ROOT if root is None else root)
    problems = prereg_problems(text)
    slots = amendment_slots(text)
    if slots is None:
        return [*problems, f"docs/prereg.md has no '## {N31_AMENDMENT}' section: the owner's N3.1 slots are not committed"]
    problems += slot_problems(slots, N31_SLOTS, "N3.1")
    if problems:
        return problems
    for cfg in cfgs:
        problems += _slot_config_problems(slots, cfg)
    return problems


def _names(value: str, phrase: str) -> bool | None:
    """True when the slot names `phrase`, False when it names it negated ("no ...", "without ..."), None when it
    does not name it at all (case ignored)."""
    m = re.search(rf"(\b(?:no|without)\s+)?{re.escape(phrase)}", value, re.IGNORECASE)
    if not m:
        return None
    return m.group(1) is None


def _n41_config_problems(slots: dict[str, str], cfg: dict) -> list[str]:
    problems = _shared_config_problems(slots, cfg)
    method = cfg["method"]
    pattern = r"\bQLoRA\b" if method == "qlora" else r"(?<!Q)LoRA\b"
    if not re.search(pattern, slots["Methods"]):
        problems.append(f"slot 'Methods' ({slots['Methods']!r}) does not name the config's method {method}")
    if method != "qlora":
        return problems
    q, recipe = cfg["quant"], slots["QLoRA recipe"]
    qtype = q["bnb_4bit_quant_type"]
    if not re.search(rf"\b{qtype}\b", recipe, re.IGNORECASE):
        problems.append(f"slot 'QLoRA recipe' ({recipe!r}) does not name the config's quant type {qtype}")
    dtype = q["bnb_4bit_compute_dtype"]
    short = {"float16": "fp16", "float32": "fp32", "bfloat16": "bf16"}[dtype]
    if not re.search(rf"\b(?:{dtype}|{short})\b", recipe, re.IGNORECASE):
        problems.append(f"slot 'QLoRA recipe' ({recipe!r}) does not name the config's compute dtype {dtype}")
    for key, phrase in (("bnb_4bit_use_double_quant", "double quantization"),
                        ("prepare_kbit_training", "prepare_model_for_kbit_training")):
        if _names(recipe, phrase) is not q[key]:
            want = phrase if q[key] else f"no {phrase}"
            problems.append(f"slot 'QLoRA recipe' ({recipe!r}) does not say {want!r}, as the config does")
    return problems


def n41_prereg_problems(cfgs: list[dict], root: Path | None = None) -> list[str]:
    """Why the N4.1 amendment does not allow a measured LoRA-vs-QLoRA step of these configs ([] when it does)."""
    from t2s import methods

    text = _prereg_text(ROOT if root is None else root)
    problems = prereg_problems(text)
    section = amendment_slots(text, N41_AMENDMENT)
    if section is None:
        return [*problems, (f"docs/prereg.md has no '## {N41_AMENDMENT}' section: the owner's N4.1 slots are not "
                            "committed")]
    problems += slot_problems(section, N41_SLOTS, "N4.1")
    if problems:
        return problems
    for cfg in cfgs:
        problems += [p for p in _n41_config_problems(section, cfg) if p not in problems]
    try:
        methods.parse_criteria(section)
        methods.parse_target(section["Target loss"])
    except ValueError as exc:
        problems.append(str(exc))
    return problems


def n51_prereg_problems(serve_cfg: dict, root: Path | None = None) -> list[str]:
    """Why Amendment 3 does not allow a measured N5.1 step of this serving config ([] when it does)."""
    from t2s import serve

    text = _prereg_text(ROOT if root is None else root)
    problems = prereg_problems(text)
    section = amendment_slots(text, N51_AMENDMENT)
    if section is None:
        return [*problems, (f"docs/prereg.md has no '## {N51_AMENDMENT}' section: the owner's N5.1 slots are not "
                            "committed (the draft is docs/prereg-n51-draft.md)")]
    problems += slot_problems(section, N51_SLOTS, "N5.1")
    if problems:
        return problems
    try:
        parsed = serve.parse_amendment(section)
    except ValueError as exc:
        return [str(exc)]
    return serve.config_problems(parsed, serve_cfg)


def check_n51(serve_cfg: dict, root: Path | None = None) -> None:
    """Raise RefusedRun when a measured serving config would run on a prereg whose Amendment 3 does not allow it
    (a simulated config is not checked: the CPU pipeline runs with the committed prereg)."""
    if serve_cfg.get("simulated") is not False:
        return
    problems = n51_prereg_problems(serve_cfg, root)
    if problems:
        raise RefusedRun("measured N5.1 step refused (Amendment 3): " + "; ".join(problems))


def _n51_from_root(root: Path) -> list[str]:
    from t2s import serve

    path = Path(root) / SERVE_CONFIG
    try:
        cfg = serve.load_config(path)
    except (OSError, serve.ConfigError) as exc:
        return [f"{SERVE_CONFIG} cannot be read ({type(exc).__name__}: {exc})"]
    return n51_prereg_problems(cfg, root)


def fullfit_problems(cfg: dict, prepared, root: Path | None = None) -> list[str]:
    """Why Amendment 2 does not allow a measured full fine-tune memory-fit probe of `cfg` ([] when it does): N4.1's
    checks of the amendment, its Full fine-tune slot against the probe config, and the committed data."""
    root = ROOT if root is None else root
    problems = n41_prereg_problems([], root)
    slots = amendment_slots(_prereg_text(root), N41_AMENDMENT) or {}
    value = slots.get(N41_FULL_SLOT)
    if value and not PLACEHOLDER.search(value):
        if _names(value, "memory-fit probe") is not True:
            problems.append(f"slot '{N41_FULL_SLOT}' ({value!r}) does not say 'memory-fit probe'")
        name, rev = cfg["model"]["name"], cfg["model"].get("revision")
        if not re.search(rf"{re.escape(name)}(?![\w.-])", value):
            problems.append(f"slot '{N41_FULL_SLOT}' ({value!r}) does not name the probe config's model {name}")
        if not rev or rev not in value:
            problems.append(f"slot '{N41_FULL_SLOT}' ({value!r}) does not name the probe config's revision {rev}")
    data = measured_run_problems({**cfg, "prereg_amendment": None}, prepared, root)
    return problems + [p for p in data if p not in problems]


def check_fullfit(cfg: dict, prepared, root: Path | None = None) -> None:
    """Raise RefusedRun when a measured probe would run on an amendment that does not allow it (simulated: no check)."""
    if cfg.get("simulated") is not False:
        return
    problems = fullfit_problems(cfg, prepared, root)
    if problems:
        raise RefusedRun("measured full-fit probe refused: " + "; ".join(problems))


def measured_run_problems(cfg: dict, prepared, root: Path | None = None, amendment: str | None = None) -> list[str]:
    root = ROOT if root is None else root
    problems = prereg_problems(_prereg_text(root))
    if amendment is None:
        amendment = cfg.get("prereg_amendment")
    if amendment is not None:  # check_measured_run has refused an unknown one, simulated or not
        if amendment == "n51":  # the eval passes of the gate: Amendment 3 against the committed serving config
            found = _n51_from_root(root)
        else:
            found = (n41_prereg_problems if amendment == "n41" else n31_prereg_problems)([cfg], root)
        problems += [p for p in found if p not in problems]
    manifest = root / MANIFEST
    if not manifest.is_file():
        problems.append(f"no committed manifest at {MANIFEST}")
        return problems
    committed = json.loads(manifest.read_text())
    if prepared.data_hash != committed["data_hash"]:
        problems.append(f"data hash {prepared.data_hash[:12]} is not the committed {committed['data_hash'][:12]}")
    n_eval = len(prepared.splits["eval"])
    if n_eval != committed["counts"]["eval"]:
        problems.append(f"{n_eval} eval rows, the committed held-out set has {committed['counts']['eval']}")
    return problems


def check_measured_run(cfg: dict, prepared, root: Path | None = None, amendment: str | None = None) -> None:
    """Raise RefusedRun when a non-simulated config would run on an unfilled prereg (or N3.1 amendment) or on
    uncommitted data. `amendment` ("n31") applies an amendment to a config that does not name one (the 1-GPU
    baseline re-measured in the N3.1 session)."""
    if amendment is not None and amendment not in AMENDMENTS:
        raise RefusedRun(f"unknown prereg amendment {amendment!r} (known: {sorted(AMENDMENTS)})")
    if cfg.get("simulated") is not False:
        return
    problems = measured_run_problems(cfg, prepared, root, amendment)
    if problems:
        raise RefusedRun("measured run refused: " + "; ".join(problems))


def check_n31_configs(cfgs: list[dict], root: Path | None = None) -> None:
    """For N3.1 commands that read no data (dist-check, scaling-report): refuse a measured config on the prereg."""
    if all(c.get("simulated") is not False for c in cfgs):
        return
    problems = n31_prereg_problems(cfgs, root)
    if problems:
        raise RefusedRun("measured N3.1 step refused: " + "; ".join(problems))


def check_amendment(amendment: str, cfgs: list[dict], root: Path | None = None) -> None:
    """For commands that read no prepared data (quant-check, method-report; N3.1's dist-check and scaling-report):
    refuse a measured config on a prereg whose amendment does not allow it."""
    if amendment not in AMENDMENTS:
        raise RefusedRun(f"unknown prereg amendment {amendment!r} (known: {sorted(AMENDMENTS)})")
    if amendment == "n31":
        check_n31_configs(cfgs, root)
        return
    if amendment == "n51":  # N5.1's steps are checked on the serving config (check_n51), never on train configs
        raise RefusedRun("Amendment 3 (n51) is checked with check_n51 on configs/serve/multilora.yaml")
    if all(c.get("simulated") is not False for c in cfgs):
        return
    problems = n41_prereg_problems(cfgs, root)
    if problems:
        raise RefusedRun("measured N4.1 step refused: " + "; ".join(problems))


def bundle(results: Path, out_zip: Path, prefix: str = "n21") -> list[str]:
    """Zip `results` as <prefix>/...; refuse (and write nothing) if a weight file is inside."""
    results, out_zip = Path(results), Path(out_zip)
    files = sorted(p for p in results.rglob("*") if p.is_file())
    weights = [str(p.relative_to(results)) for p in files if p.suffix.lower() in WEIGHT_SUFFIXES]
    if weights:
        raise RefusedRun(f"weight files inside {results}: {weights[:5]}")
    names = []
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            name = f"{prefix}/{p.relative_to(results).as_posix()}"
            z.write(p, name)
            names.append(name)
    return names
