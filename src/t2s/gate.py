"""The N5.1 promotion gate: which adapter becomes the serving default, and the deliberately bad adapter it must block.

Built on t2s.promote (the prereg's rule and its paired bootstrap, unchanged). The gate reads one eval folder with a
pass per label (N2.1's layout: generations.jsonl, meta.json, predictions.jsonl, scores.json) and:

1. refuses, with no decision and no default, unless every pass is present; has the base's rows, order and exclusions;
   has predictions that are its extracted generations and scores that follow from them; comes from one engine with one
   set of settings (methods.ENGINE_KEYS) and the raw template on the configured model and revision; and each
   adapter's evaluated sha256 is the expected one (base: none);
2. decides each candidate and the bad adapter against the same session's base with promote.evaluate_promotion;
3. picks the default by the owner's rule among the promoted candidates. The bad adapter is never a candidate and never
   the default; `blocked_bad` says whether the rule blocked it.

The verdict is PASS when the bad adapter is blocked and at least one candidate is promoted, FAIL otherwise, "refused"
when the inputs fail step 1, and "no bad adapter" when none was evaluated. `corrupt_adapter` builds the deliberately
bad adapter from a good one's files (specs/N5.1-promotion-multilora/spec.md, OD-2).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from t2s import baseline, generate, promote

ENGINE_KEYS = ("engine", "engine_version", "engine_args", "sampling", "generation")  # methods.ENGINE_KEYS
EVAL_FILES = ("generations.jsonl", "meta.json", "predictions.jsonl", "scores.json")
STYLE = "raw"
RULES = ("highest_exec_acc", "highest_ci_low", "named")
CORRUPTIONS = ("noise", "negated", "scaled")
WEIGHTS = "adapter_model.safetensors"
_RULE_TEXT = {"highest execution accuracy among promoted": "highest_exec_acc",
              "highest ci lower bound among promoted": "highest_ci_low"}


class GateError(RuntimeError):
    """The deliberately bad adapter cannot be built as asked."""


def parse_default_rule(text: str) -> tuple[str, str | None]:
    """The Default rule slot: (rule, named label or None); ValueError naming the slot for any other form."""
    t = text.strip().rstrip(".").strip()
    if t.lower() in _RULE_TEXT:
        return _RULE_TEXT[t.lower()], None
    if m := re.fullmatch(r"named:\s*([\w.-]+)", t, re.IGNORECASE):
        return "named", m.group(1)
    raise ValueError(f"slot 'Default rule' ({text!r}) is not 'highest execution accuracy among promoted', "
                     "'highest CI lower bound among promoted' or 'named: <label>'")


def adapter_sha256(adapter_dir: Path) -> str:
    return hashlib.sha256((Path(adapter_dir) / WEIGHTS).read_bytes()).hexdigest()


# ---------- integrity of the passes ----------


def pass_problems(eval_dir: Path, labels: list[str], base: str, expected: dict[str, str | None], model: str,
                  revision: str | None, seed: int) -> tuple[list[str], dict[str, list[dict]]]:
    eval_dir = Path(eval_dir)
    problems: list[str] = []
    preds: dict[str, list[dict]] = {}
    metas: dict[str, dict] = {}
    for lab in labels:
        d = eval_dir / lab
        missing = [f for f in EVAL_FILES if not (d / f).is_file()]
        if missing:
            problems.append(f"{lab}: missing eval/{lab}/{', '.join(missing)}")
            continue
        preds[lab] = baseline.read_jsonl(d / "predictions.jsonl")
        metas[lab] = json.loads((d / "meta.json").read_text())
    if base not in preds:
        return problems, {}
    ids = [x["id"] for x in preds[base]]
    excluded = {str(x["id"]): x["excluded"] for x in preds[base] if x["excluded"]}
    for lab in list(preds):
        p = preds[lab]
        if [x["id"] for x in p] != ids:
            problems.append(f"{lab}: prediction rows differ from base's")
            del preds[lab]
            continue
        if {str(x["id"]): x["excluded"] for x in p if x["excluded"]} != excluded:
            problems.append(f"{lab}: exclusions differ from base's")
        problems += baseline.pred_error_problems(lab, p)
        gens = baseline.read_jsonl(eval_dir / lab / "generations.jsonl")
        if [g["id"] for g in gens] != ids or any(generate.extract_sql(g["text"]) != x["prediction"]
                                                  for g, x in zip(gens, p, strict=True)):
            problems.append(f"{lab}: predictions are not the extracted generations")
        fresh = baseline.scores_from_predictions(p, seed)
        committed = json.loads((eval_dir / lab / "scores.json").read_text())
        if not baseline._close({k: committed.get(k) for k in fresh}, fresh):
            problems.append(f"{lab}: scores.json does not follow from predictions.jsonl")
    for lab, meta in metas.items():
        if lab != base and lab not in expected:
            problems.append(f"{lab}: no expected adapter sha256 to check its pass against")
        want = None if lab == base else expected.get(lab)
        if (lab == base or lab in expected) and meta.get("adapter_sha256") != want:
            problems.append(f"{lab}: meta adapter_sha256 {meta.get('adapter_sha256')!r} is not the expected {want!r}")
        if meta.get("style") != STYLE:
            problems.append(f"{lab}: meta style {meta.get('style')!r}, expected {STYLE!r}")
        for key, value in (("model", model), ("model_revision", revision)):
            if meta.get(key) != value:
                problems.append(f"{lab}: meta {key} {meta.get(key)!r} is not the config's {value!r}")
        if lab != base and base in metas:
            for key in ENGINE_KEYS:
                if meta.get(key) != metas[base].get(key):
                    problems.append(f"{lab}: eval engine {key} {meta.get(key)!r} differs from base's "
                                    f"{metas[base].get(key)!r}: not one engine")
    return problems, preds


# ---------- the decisions ----------


def _rule_constants() -> dict:
    return {"min_gain": promote.MIN_GAIN, "max_valid_drop": promote.MAX_VALID_DROP, "ci_level": promote.CI_LEVEL,
            "n_boot": promote.N_BOOT}


def decide(eval_dir: Path, *, base: str, candidates: list[str], expected: dict[str, str], seed: int, rule: str,
           model: str, revision: str | None, bad: str | None = None, named: str | None = None) -> dict:
    """gate.json's content (see the module docstring). ValueError for arguments that make no gate."""
    candidates = list(candidates)
    if rule not in RULES:
        raise ValueError(f"default rule {rule!r} is not one of {RULES}")
    if base in candidates or base == bad:
        raise ValueError(f"the base pass {base!r} cannot be a candidate or the bad adapter")
    if bad is not None and bad in candidates:
        raise ValueError(f"the bad adapter {bad!r} cannot be a candidate")
    if len(set(candidates)) != len(candidates) or not candidates:
        raise ValueError(f"candidates must be distinct and not empty: {candidates}")
    if rule == "named" and named not in candidates:
        raise ValueError(f"the named default {named!r} is not one of the candidates {candidates}")
    labels = [base, *candidates, *([bad] if bad else [])]
    problems, preds = pass_problems(eval_dir, labels, base, expected, model, revision, seed)
    out = {"refused": bool(problems), "problems": problems, "base": base, "candidates": candidates, "bad": bad,
           "default_rule": rule, "named": named, "rule": _rule_constants(), "seed": seed, "decisions": {},
           "default": None, "promoted_any": None, "blocked_bad": None, "model": model, "model_revision": revision}
    if problems:
        out["verdict"] = "refused"
        return out
    decisions = {}
    for lab in labels[1:]:
        b, a = baseline._paired(preds[base], preds[lab])
        d = promote.evaluate_promotion([x["correct"] for x in b], [x["correct"] for x in a],
                                       [x["valid"] for x in b], [x["valid"] for x in a], seed=seed)
        decisions[lab] = {"promote": d.promote, "failed": d.failed, "gain": d.gain, "ci_low": d.ci_low,
                          "ci_high": d.ci_high, "valid_drop": d.valid_drop,
                          "exec_acc": d.detail["adapter_exec_acc"], "valid_sql_rate": d.detail["adapter_valid_sql_rate"],
                          "n": d.detail["n"], "adapter_sha256": expected[lab], "expected_sha256": expected[lab]}
    base_scores = baseline.scores_from_predictions(preds[base], seed)
    promoted = [lab for lab in candidates if decisions[lab]["promote"]]
    default = None
    if rule == "named":
        default = named if named in promoted else None
    elif promoted:
        key = "exec_acc" if rule == "highest_exec_acc" else "ci_low"
        # Ties go to the earlier candidate (the order the owner listed them in).
        default = max(promoted, key=lambda lab: (decisions[lab][key], -candidates.index(lab)))
    out.update(decisions=decisions, default=default, promoted_any=bool(promoted),
               base_exec_acc=base_scores["exec_acc"], base_valid_sql_rate=base_scores["valid_sql_rate"])
    if bad is None:
        out["verdict"] = "no bad adapter"
    else:
        out["blocked_bad"] = not decisions[bad]["promote"]
        out["verdict"] = "PASS" if out["blocked_bad"] and promoted else "FAIL"
    return out


def serve_default(rep: dict) -> dict:
    d = rep.get("default")
    sha = rep["decisions"][d]["adapter_sha256"] if d else None
    return {"default": d, "adapter_sha256": sha, "source": "gate.json"}


def write(results: Path, rep: dict) -> None:
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    baseline.write_json(results / "gate.json", rep)
    baseline.write_json(results / "serve_default.json", serve_default(rep))


def check(results: Path, eval_dir: Path, **kw) -> list[str]:
    """The committed gate.json and serve_default.json against a gate recomputed from the passes ([] when they agree)."""
    from t2s import scaling

    results = Path(results)
    out: list[str] = []
    for f in ("gate.json", "serve_default.json"):
        if not (results / f).is_file():
            out.append(f"no {f}")
    if out:
        return out
    fresh = json.loads(json.dumps(decide(Path(eval_dir), **kw)))
    scaling._diff(json.loads((results / "gate.json").read_text()), fresh, "", out, "gate.json")
    scaling._diff(json.loads((results / "serve_default.json").read_text()), serve_default(fresh), "", out,
                  "serve_default.json")
    return out


# ---------- the deliberately bad adapter ----------


def corrupt_adapter(src: Path, out: Path, *, kind: str, seed: int, scale: float | None,
                    expected_sha256: str) -> dict:
    """Write the bad adapter to `out` from the adapter in `src` and return its record (bad_adapter.json).

    noise: every LoRA B matrix replaced by seeded Gaussian noise with the same Frobenius norm (A unchanged);
    negated: every B times -1; scaled: every B times `scale`. Tensor names, shapes and dtypes are kept and
    adapter_config.json is copied unchanged, so the adapter loads and passes every structural check."""
    import torch
    from safetensors.torch import load_file, save_file

    src, out = Path(src), Path(out)
    if kind not in CORRUPTIONS:
        raise GateError(f"corruption {kind!r} is not one of {CORRUPTIONS}")
    if kind == "scaled" and (scale is None or float(scale) in (0.0, 1.0)):
        raise GateError(f"a scaled corruption needs a scale other than 0 and 1 (got {scale!r})")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise GateError(f"{out} exists and is not empty: the bad adapter is never written over anything")
    got = adapter_sha256(src)
    if got != expected_sha256:
        raise GateError(f"{src / WEIGHTS} has sha256 {got}, not the expected {expected_sha256}: not the source "
                        "adapter the recipe names")
    tensors = load_file(str(src / WEIGHTS))
    b_keys = sorted(k for k in tensors if ".lora_B." in k)
    if not b_keys:
        raise GateError(f"{src / WEIGHTS} has no lora_B tensor: nothing to corrupt")
    g = torch.Generator().manual_seed(int(seed))
    new = dict(tensors)
    for k in b_keys:
        t = tensors[k]
        if kind == "noise":
            noise = torch.randn(t.shape, generator=g, dtype=torch.float32)
            norm = float(t.float().norm())
            noise = noise * (norm / float(noise.norm())) if norm > 0 else noise * 0
            new[k] = noise.to(t.dtype)
        elif kind == "negated":
            new[k] = -t
        else:
            new[k] = t * float(scale)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in new.items()}, str(out / WEIGHTS), metadata={"format": "pt"})
    for name in ("adapter_config.json", "README.md"):
        if (src / name).is_file():
            shutil.copy(src / name, out / name)
    return {"source_sha256": got, "corruption": kind, "seed": int(seed), "scale": scale,
            "sha256": adapter_sha256(out), "b_tensors": len(b_keys), "tensors": len(tensors)}
