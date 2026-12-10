"""N5.1 promotion gate (t2s.gate) on the committed N2.1 and N4.1 eval passes, deliberately bad candidates, the
default rule, every integrity refusal one key at a time, and the deliberately corrupted adapter."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import pytest
from n51_helpers import ROOT, copy_pass, read_jsonl, rescore, set_meta, write_jsonl

from t2s import gate

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
N21, N41 = ROOT / "results" / "n21", ROOT / "results" / "n41"
BAD_SHA = "f" * 64


def _sha(node: Path, run: str) -> str:
    return json.loads((node / "runs" / run / "train_summary.json").read_text())["adapter_sha256"]


def _decide(eval_dir, candidates, expected, **kw):
    kw.setdefault("rule", "highest_exec_acc")
    return gate.decide(Path(eval_dir), base="base", candidates=candidates, expected=expected, seed=0, model=MODEL,
                       revision=REV, **kw)


@pytest.fixture(scope="module")
def n41_passes(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("n41eval")
    for lab in ("base", "run-lora", "run-qlora"):
        copy_pass(N41 / "eval" / lab, d / lab)
    return d


def _with(n41_passes: Path, tmp_path: Path) -> Path:
    d = tmp_path / "eval"
    shutil.copytree(n41_passes, d)
    return d


EXP41 = {"run-lora": _sha(N41, "run-lora"), "run-qlora": _sha(N41, "run-qlora")}


# ---------- good adapters are promoted ----------


def test_the_committed_n21_adapter_is_promoted_against_its_sessions_base():
    rep = _decide(N21 / "eval", ["run-a"], {"run-a": _sha(N21, "run-a")})
    assert rep["refused"] is False and rep["problems"] == []
    d = rep["decisions"]["run-a"]
    assert d["promote"] is True and d["failed"] == []
    assert d["gain"] == pytest.approx(8.018999721) and d["ci_low"] == pytest.approx(6.705783738)
    assert rep["default"] == "run-a"


def test_the_committed_n41_adapters_are_promoted_and_the_default_is_the_rules(n41_passes):
    rep = _decide(n41_passes, ["run-lora", "run-qlora"], EXP41)
    assert {lab: d["promote"] for lab, d in rep["decisions"].items()} == {"run-lora": True, "run-qlora": True}
    assert rep["decisions"]["run-qlora"]["gain"] == pytest.approx(7.264599, abs=1e-5)
    assert rep["default"] == "run-lora", "70.72 against 70.02 execution accuracy"
    assert rep["blocked_bad"] is None and rep["verdict"] == "no bad adapter"


# ---------- deliberately bad candidates are blocked ----------


def _bad_from(src: Path, dst: Path, sha: str = BAD_SHA) -> Path:
    copy_pass(src, dst)
    set_meta(dst, label="bad", adapter_sha256=sha, adapter="/kaggle/working/n51/adapters/bad")
    return dst


def test_a_bad_adapter_with_no_gain_is_blocked_and_never_the_default(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    _bad_from(d / "base", d / "bad")
    rep = _decide(d, ["run-lora", "run-qlora"], {**EXP41, "bad": BAD_SHA}, bad="bad")
    b = rep["decisions"]["bad"]
    assert b["promote"] is False and "gain" in b["failed"] and "ci" in b["failed"]
    assert rep["blocked_bad"] is True and rep["promoted_any"] is True and rep["verdict"] == "PASS"
    assert rep["default"] == "run-lora"


def test_a_regressed_bad_adapter_is_blocked_on_gain(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    _bad_from(d / "run-lora", d / "bad")
    rows = read_jsonl(d / "bad" / "predictions.jsonl")
    rng = random.Random(0)
    for x in rows:  # a documented, seeded regression: a quarter of the right rows turned wrong
        if x["correct"] == 1 and rng.random() < 0.25:
            x["correct"] = 0
    write_jsonl(d / "bad" / "predictions.jsonl", rows)
    rescore(d / "bad")
    rep = _decide(d, ["run-lora", "run-qlora"], {**EXP41, "bad": BAD_SHA}, bad="bad")
    b = rep["decisions"]["bad"]
    assert b["promote"] is False and b["gain"] < 0 and "gain" in b["failed"]
    assert rep["blocked_bad"] is True and rep["verdict"] == "PASS"


def test_a_bad_adapter_that_breaks_valid_sql_is_blocked_by_the_guard_alone(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    _bad_from(d / "run-lora", d / "bad")
    rows = read_jsonl(d / "bad" / "predictions.jsonl")
    flipped = 0
    for x in rows:  # wrong-but-valid rows made invalid: no change to execution accuracy
        if flipped < 120 and x["correct"] == 0 and x["valid"] == 1:
            x["valid"], x["pred_error"] = 0, {"exec": "error", "valid": "error"}
            flipped += 1
    write_jsonl(d / "bad" / "predictions.jsonl", rows)
    rescore(d / "bad")
    rep = _decide(d, ["run-lora", "run-qlora"], {**EXP41, "bad": BAD_SHA}, bad="bad")
    b = rep["decisions"]["bad"]
    assert b["failed"] == ["valid"] and b["valid_drop"] > 2.0 and b["gain"] > 5.0
    assert rep["blocked_bad"] is True


def test_a_bad_adapter_the_rule_promotes_fails_the_gate_and_is_still_never_the_default(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    _bad_from(d / "run-lora", d / "bad")
    rep = _decide(d, ["run-lora", "run-qlora"], {**EXP41, "bad": BAD_SHA}, bad="bad")
    assert rep["decisions"]["bad"]["promote"] is True
    assert rep["blocked_bad"] is False and rep["verdict"] == "FAIL"
    assert rep["default"] == "run-lora", "the bad adapter ties run-lora and is never the default"


def test_no_promoted_candidate_means_no_default_and_a_failed_gate(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    _bad_from(d / "base", d / "bad")
    _bad_from(d / "base", d / "flat", sha="e" * 64)
    set_meta(d / "flat", label="flat")
    rep = _decide(d, ["flat"], {"flat": "e" * 64, "bad": BAD_SHA}, bad="bad")
    assert rep["default"] is None and rep["promoted_any"] is False and rep["blocked_bad"] is True
    assert rep["verdict"] == "FAIL"


# ---------- the default rule ----------


def test_default_rules(n41_passes):
    hi = _decide(n41_passes, ["run-lora", "run-qlora"], EXP41, rule="highest_ci_low")
    assert hi["default"] == "run-lora"
    named = _decide(n41_passes, ["run-lora", "run-qlora"], EXP41, rule="named", named="run-qlora")
    assert named["default"] == "run-qlora"
    with pytest.raises(ValueError, match="named"):
        _decide(n41_passes, ["run-lora", "run-qlora"], EXP41, rule="named", named="run-x")
    with pytest.raises(ValueError, match="rule"):
        _decide(n41_passes, ["run-lora", "run-qlora"], EXP41, rule="best")


def test_a_named_default_that_is_not_promoted_gives_no_default(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    _bad_from(d / "base", d / "flat", sha="e" * 64)
    set_meta(d / "flat", label="flat")
    rep = _decide(d, ["run-lora", "flat"], {"run-lora": EXP41["run-lora"], "flat": "e" * 64}, rule="named",
                  named="flat")
    assert rep["default"] is None


@pytest.mark.parametrize(("text", "want"), [
    ("highest execution accuracy among promoted", ("highest_exec_acc", None)),
    ("highest CI lower bound among promoted", ("highest_ci_low", None)),
    ("named: run-qlora", ("named", "run-qlora")),
])
def test_the_default_rule_slot_parses(text, want):
    assert gate.parse_default_rule(text) == want


@pytest.mark.parametrize("text", ["the best one", "named:", "highest execution accuracy"])
def test_an_unknown_default_rule_slot_is_refused(text):
    with pytest.raises(ValueError, match="Default rule"):
        gate.parse_default_rule(text)


# ---------- integrity: refused, no decision, no default (one key at a time) ----------


def _refused(rep, prefix: str):
    assert rep["refused"] is True and rep["decisions"] == {} and rep["default"] is None, rep
    assert rep["verdict"] == "refused"
    assert any(p.startswith(prefix) for p in rep["problems"]), rep["problems"]


@pytest.mark.parametrize("f", ["generations.jsonl", "meta.json", "predictions.jsonl", "scores.json"])
def test_a_pass_missing_a_file_is_refused(n41_passes, tmp_path, f):
    d = _with(n41_passes, tmp_path)
    (d / "run-qlora" / f).unlink()
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), f"run-qlora: missing eval/run-qlora/{f}")


def test_a_missing_base_pass_is_refused(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    shutil.rmtree(d / "base")
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), "base: missing")


def test_a_pass_with_other_rows_is_refused(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    for f in ("predictions.jsonl", "generations.jsonl"):
        rows = read_jsonl(d / "run-qlora" / f)
        write_jsonl(d / "run-qlora" / f, rows[:-1])
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), "run-qlora: prediction rows differ from base's")


def test_a_pass_with_other_exclusions_is_refused(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    rows = read_jsonl(d / "run-qlora" / "predictions.jsonl")
    rows[0].update(correct=None, valid=None, excluded="timeout", pred_error=None)
    write_jsonl(d / "run-qlora" / "predictions.jsonl", rows)
    rescore(d / "run-qlora")
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), "run-qlora: exclusions differ from base's")


def test_predictions_that_are_not_the_extracted_generations_are_refused(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    rows = read_jsonl(d / "run-qlora" / "predictions.jsonl")
    rows[3]["prediction"] = "SELECT 1"
    write_jsonl(d / "run-qlora" / "predictions.jsonl", rows)
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), "run-qlora: predictions are not the extracted generations")


def test_scores_that_do_not_follow_from_the_predictions_are_refused(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    s = json.loads((d / "run-qlora" / "scores.json").read_text())
    s["exec_acc"] += 1.0
    (d / "run-qlora" / "scores.json").write_text(json.dumps(s))
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), "run-qlora: scores.json does not follow")


def test_an_inconsistent_pred_error_is_refused(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    rows = read_jsonl(d / "run-qlora" / "predictions.jsonl")
    x = next(r for r in rows if r["correct"] == 1)
    x["pred_error"] = {"exec": "error", "valid": "none"}
    write_jsonl(d / "run-qlora" / "predictions.jsonl", rows)
    rescore(d / "run-qlora")
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), "run-qlora: row")


ENGINE_KEYS = ["engine", "engine_version", "engine_args", "sampling", "generation"]  # the test's own list (L-18)


def test_the_engine_keys_are_exactly_these():
    assert list(gate.ENGINE_KEYS) == ENGINE_KEYS


@pytest.mark.parametrize("key", ENGINE_KEYS)
def test_a_pass_from_another_engine_or_settings_is_refused(n41_passes, tmp_path, key):
    d = _with(n41_passes, tmp_path)
    meta = json.loads((d / "run-qlora" / "meta.json").read_text())
    meta[key] = {"changed": True}
    (d / "run-qlora" / "meta.json").write_text(json.dumps(meta))
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), f"run-qlora: eval engine {key}")


def test_a_candidate_whose_evaluated_adapter_is_not_the_expected_one_is_refused(n41_passes):
    _refused(_decide(n41_passes, ["run-lora", "run-qlora"], {**EXP41, "run-qlora": "0" * 64}),
             "run-qlora: meta adapter_sha256")


def test_a_candidate_with_no_expected_sha256_is_refused(n41_passes):
    _refused(_decide(n41_passes, ["run-lora", "run-qlora"], {"run-lora": EXP41["run-lora"]}),
             "run-qlora: no expected adapter sha256")


def test_a_base_pass_with_an_adapter_is_refused(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    set_meta(d / "base", adapter_sha256="a" * 64)
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), "base: meta adapter_sha256")


@pytest.mark.parametrize(("key", "value"), [("style", "chat"), ("model", "Qwen/Other"), ("model_revision", "0" * 40)])
def test_a_pass_with_another_style_model_or_revision_is_refused(n41_passes, tmp_path, key, value):
    d = _with(n41_passes, tmp_path)
    set_meta(d / "run-lora", **{key: value})
    _refused(_decide(d, ["run-lora", "run-qlora"], EXP41), f"run-lora: meta {key}")


def test_the_bad_adapter_must_not_be_a_candidate_or_the_base(n41_passes):
    with pytest.raises(ValueError, match="bad"):
        _decide(n41_passes, ["run-lora", "run-qlora"], EXP41, bad="run-qlora")
    with pytest.raises(ValueError, match="base"):
        _decide(n41_passes, ["base", "run-qlora"], EXP41)


# ---------- written and checked ----------


def test_the_gate_writes_gate_json_and_the_serving_default_and_check_recomputes_them(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    _bad_from(d / "base", d / "bad")
    kw = {"base": "base", "candidates": ["run-lora", "run-qlora"], "expected": {**EXP41, "bad": BAD_SHA},
          "bad": "bad", "rule": "highest_exec_acc", "named": None, "seed": 0, "model": MODEL, "revision": REV}
    rep = gate.decide(d, **kw)
    results = tmp_path
    gate.write(results, rep)
    assert json.loads((results / "gate.json").read_text())["default"] == "run-lora"
    sd = json.loads((results / "serve_default.json").read_text())
    assert sd == {"default": "run-lora", "adapter_sha256": EXP41["run-lora"], "source": "gate.json"}
    assert gate.check(results, d, **kw) == []
    g = json.loads((results / "gate.json").read_text())
    g["decisions"]["bad"]["promote"] = True
    (results / "gate.json").write_text(json.dumps(g))
    assert any("gate.json" in p for p in gate.check(results, d, **kw))
    gate.write(results, rep)
    (results / "serve_default.json").write_text(json.dumps({**sd, "default": "bad"}))
    assert any("serve_default.json" in p for p in gate.check(results, d, **kw))


def test_a_refused_gate_writes_no_default(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    (d / "run-qlora" / "scores.json").unlink()
    rep = _decide(d, ["run-lora", "run-qlora"], EXP41)
    gate.write(tmp_path, rep)
    assert json.loads((tmp_path / "serve_default.json").read_text())["default"] is None


# ---------- the deliberately corrupted adapter ----------


def _tiny_adapter(d: Path, seed: int = 1) -> Path:
    import torch
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    t = {}
    for layer in range(2):
        for mod in ("q_proj", "v_proj"):
            p = f"base_model.model.model.layers.{layer}.self_attn.{mod}"
            t[f"{p}.lora_A.weight"] = torch.randn(4, 16, generator=g)
            t[f"{p}.lora_B.weight"] = torch.randn(16, 4, generator=g) * 0.01
    d.mkdir(parents=True)
    save_file(t, str(d / "adapter_model.safetensors"), metadata={"format": "pt"})
    (d / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "v_proj"],
                                                       "base_model_name_or_path": MODEL}))
    (d / "README.md").write_text("tiny\n")
    return d


def _load(d: Path):
    from safetensors.torch import load_file

    return load_file(str(d / "adapter_model.safetensors"))


@pytest.mark.parametrize("kind", ["noise", "negated", "scaled"])
def test_the_corrupted_adapter_keeps_names_shapes_and_dtypes_and_changes_only_b(tmp_path, kind):
    src = _tiny_adapter(tmp_path / "src")
    sha = gate.adapter_sha256(src)
    rec = gate.corrupt_adapter(src, tmp_path / "bad", kind=kind, seed=0, scale=8.0 if kind == "scaled" else None,
                               expected_sha256=sha)
    a, b = _load(src), _load(tmp_path / "bad")
    assert set(a) == set(b) and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype for k in a)
    for k in a:
        if ".lora_A." in k:
            assert (a[k] == b[k]).all(), "A matrices are unchanged"
        else:
            assert not (a[k] == b[k]).all(), "every B matrix changes"
            if kind == "noise":
                assert float(b[k].norm()) == pytest.approx(float(a[k].norm()), rel=1e-5)
            if kind == "negated":
                assert (b[k] == -a[k]).all()
            if kind == "scaled":
                assert (b[k] == a[k] * 8.0).all()
    assert (tmp_path / "bad" / "adapter_config.json").read_text() == (src / "adapter_config.json").read_text()
    assert rec["source_sha256"] == sha and rec["sha256"] == gate.adapter_sha256(tmp_path / "bad") != sha
    assert rec["corruption"] == kind and rec["seed"] == 0 and rec["b_tensors"] == 4


def test_the_noise_corruption_is_deterministic(tmp_path):
    src = _tiny_adapter(tmp_path / "src")
    sha = gate.adapter_sha256(src)
    r1 = gate.corrupt_adapter(src, tmp_path / "b1", kind="noise", seed=0, scale=None, expected_sha256=sha)
    r2 = gate.corrupt_adapter(src, tmp_path / "b2", kind="noise", seed=0, scale=None, expected_sha256=sha)
    r3 = gate.corrupt_adapter(src, tmp_path / "b3", kind="noise", seed=1, scale=None, expected_sha256=sha)
    assert r1["sha256"] == r2["sha256"] != r3["sha256"]


def test_corrupting_an_adapter_that_is_not_the_expected_one_is_refused(tmp_path):
    src = _tiny_adapter(tmp_path / "src")
    with pytest.raises(gate.GateError, match="sha256"):
        gate.corrupt_adapter(src, tmp_path / "bad", kind="noise", seed=0, scale=None, expected_sha256="0" * 64)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(("kind", "scale", "match"), [("zeroed", None, "corruption"), ("scaled", None, "scale"),
                                                      ("scaled", 1.0, "scale")])
def test_an_unknown_corruption_or_a_scale_that_changes_nothing_is_refused(tmp_path, kind, scale, match):
    src = _tiny_adapter(tmp_path / "src")
    with pytest.raises(gate.GateError, match=match):
        gate.corrupt_adapter(src, tmp_path / "bad", kind=kind, seed=0, scale=scale,
                             expected_sha256=gate.adapter_sha256(src))


def test_an_adapter_with_no_b_matrix_is_refused(tmp_path):
    import torch
    from safetensors.torch import save_file

    d = tmp_path / "src"
    d.mkdir()
    save_file({"x.lora_A.weight": torch.ones(2, 2)}, str(d / "adapter_model.safetensors"))
    (d / "adapter_config.json").write_text("{}")
    with pytest.raises(gate.GateError, match="lora_B"):
        gate.corrupt_adapter(d, tmp_path / "bad", kind="noise", seed=0, scale=None,
                             expected_sha256=gate.adapter_sha256(d))


def test_an_existing_output_folder_is_never_overwritten(tmp_path):
    src = _tiny_adapter(tmp_path / "src")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "x").write_text("x")
    with pytest.raises(gate.GateError, match="exists"):
        gate.corrupt_adapter(src, tmp_path / "bad", kind="noise", seed=0, scale=None,
                             expected_sha256=gate.adapter_sha256(src))


# ---------- added after the first break pass (harness/mutate_n51.py): checks no test held ----------


@pytest.mark.parametrize("candidates", [[], ["run-lora", "run-lora"]])
def test_empty_or_repeated_candidates_are_refused(n41_passes, candidates):
    with pytest.raises(ValueError, match="distinct"):
        _decide(n41_passes, candidates, EXP41)


@pytest.mark.parametrize("f", ["gate.json", "serve_default.json"])
def test_check_without_the_committed_files_says_so(n41_passes, tmp_path, f):
    kw = {"base": "base", "candidates": ["run-lora", "run-qlora"], "expected": EXP41, "rule": "highest_exec_acc",
          "seed": 0, "model": MODEL, "revision": REV}
    gate.write(tmp_path, gate.decide(n41_passes, **kw))
    (tmp_path / f).unlink()
    assert gate.check(tmp_path, n41_passes, **kw) == [f"no {f}"]


def _shifted(d: Path, label: str, up: int, down: int, sha: str) -> None:
    """A pass made from base: `up` wrong rows turned right and `down` right rows turned wrong (flags consistent)."""
    _bad_from(d / "base", d / label, sha=sha)
    h_meta = {"label": label}
    set_meta(d / label, **h_meta)
    rows = read_jsonl(d / label / "predictions.jsonl")
    for x in rows:
        if up and x["correct"] == 0:
            x.update(correct=1, valid=1, pred_error={"exec": "none", "valid": "none"})
            up -= 1
        elif down and x["correct"] == 1:
            x["correct"] = 0
            down -= 1
    write_jsonl(d / label / "predictions.jsonl", rows)
    rescore(d / label)


def test_the_two_rules_can_pick_different_defaults(n41_passes, tmp_path):
    """A steady gain (+300 rows) against a larger but noisier one (+900, -580 = +320): the highest execution accuracy
    is the noisy one, the highest CI lower bound the steady one."""
    d = _with(n41_passes, tmp_path)
    _shifted(d, "steady", 300, 0, "a" * 64)
    _shifted(d, "noisy", 900, 580, "b" * 64)
    exp = {"steady": "a" * 64, "noisy": "b" * 64}
    hi = _decide(d, ["steady", "noisy"], exp)
    lo = _decide(d, ["steady", "noisy"], exp, rule="highest_ci_low")
    assert hi["decisions"]["noisy"]["exec_acc"] > hi["decisions"]["steady"]["exec_acc"]
    assert lo["decisions"]["steady"]["ci_low"] > lo["decisions"]["noisy"]["ci_low"]
    assert hi["default"] == "noisy" and lo["default"] == "steady"


def test_a_tie_goes_to_the_candidate_listed_first(n41_passes, tmp_path):
    d = _with(n41_passes, tmp_path)
    _bad_from(d / "run-lora", d / "twin", sha="c" * 64)
    set_meta(d / "twin", label="twin")
    exp = {"run-lora": EXP41["run-lora"], "twin": "c" * 64}
    assert _decide(d, ["twin", "run-lora"], exp)["default"] == "twin"
    assert _decide(d, ["run-lora", "twin"], exp)["default"] == "run-lora"
