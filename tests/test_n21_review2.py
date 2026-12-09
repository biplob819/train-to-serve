"""N2.1 pre-run review 2 (L-9, second independent review of tag t2s-n21-v1): the fixes for tag t2s-n21-v2.

Budgets with room over the in-run guard and a warm-up-free projection; a record and a zip for every failed step,
setup and smoke included; generations written pass by pass; the smoke report inside the results; a committed failed
run fails the contract test; per-row `pred_error`; validity independent of left-over wall clock; end-state floats
rounded like result rows; prereg provenance; eval passes tied to their adapters; one test per key of every refusal
set (L-13); the owner's D-11 (the promotion comparison fixed before the run)."""
import hashlib
import importlib.util
import json
import re
import shutil
import sqlite3
import sys
import types
import zipfile
from pathlib import Path

import pytest
from n21_helpers import FIXTURE, SMOKE, FakeVllm, build_tiny_hf_model, install_fake_vllm, tiny_config

from t2s import baseline, cli, data, evaluate, generate, land, sqlrun, train

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n21_lora_1gpu.ipynb"
SPEC = (ROOT / "specs" / "N2.1-lora-1gpu-baseline" / "spec.md").read_text()
DECISIONS = (ROOT / "docs" / "decisions.md").read_text()
REAL_CFG = train.load_config(ROOT / "configs" / "train" / "lora_1gpu.yaml")
CTX = "CREATE TABLE plots (plot_id INT PRIMARY KEY, crop TEXT, area REAL); INSERT INTO plots VALUES (1, 'kale', 2.5);"


def _cells():
    return [("".join(c["source"]), c["cell_type"]) for c in json.loads(NB.read_text())["cells"]]


def _code() -> str:
    lines = "\n".join(src for src, kind in _cells() if kind == "code").splitlines()
    return "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))


def _budget() -> dict:
    m = re.search(r"^BUDGET_MIN = (\{.*?\})", _code(), re.MULTILINE | re.DOTALL)
    return eval(m.group(1))  # a literal dict in our own notebook


def _helpers(tmp_path):
    """The notebook's first code cell as a module, pointed at tmp_path instead of /kaggle/working."""
    src = next(src for src, kind in _cells() if kind == "code" and "def measured(" in src)
    path = tmp_path / "nb_helpers.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("nb_helpers_r2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REPO, mod.OUTDIR, mod.WORK = str(tmp_path / "repo"), str(tmp_path / "out"), str(tmp_path / "work")
    (tmp_path / "out").mkdir()
    return mod


# ---------- finding 1: training budget, projection from step 5 to 25, re-check at 200 ----------


def test_each_training_step_has_160_minutes_and_40_over_the_in_run_guard():
    b = _budget()
    guard_min = REAL_CFG["train"]["time_budget_s"] / 60
    assert guard_min == 120
    for step in ("train-run-a", "train-run-b"):
        assert b[step] == 160 and b[step] - guard_min >= 40, step
    assert 7 * 60 <= sum(b.values()) <= 8 * 60, "about 8 hours in all, inside Kaggle's 12"


def test_the_budget_guard_projects_from_step_5_to_25_so_warm_up_does_not_count():
    t = REAL_CFG["train"]
    assert (t["probe_from"], t["probe_steps"], t["recheck_step"]) == (5, 25, 200)
    # 50 s of warm-up for the first 5 steps, then 0.5 s a step: 60 + 0.5 x 975 = 547.5 s, inside a 600 s budget.
    # Projected from the start (60 s / 25 steps x 1,000) it would be 2,400 s and stop a healthy run.
    times = iter([0.0, 50.0, 60.0])
    g = train.BudgetGuard(1000, 25, 600, clock=lambda: next(times), probe_from=5, recheck_step=200)
    g.on_train_begin(None, None, None)
    for step in (1, 5, 10, 25):
        g.on_step_end(None, types.SimpleNamespace(global_step=step), None)
    assert g.projected_s == pytest.approx(547.5)


def test_the_budget_guard_checks_again_at_step_200():
    # Fine at step 25 (0.5 s a step), then 3 s a step: at step 200 the projection is far over budget.
    times = iter([0.0, 50.0, 60.0, 60.0 + 175 * 3])
    g = train.BudgetGuard(1000, 25, 600, clock=lambda: next(times), probe_from=5, recheck_step=200)
    g.on_train_begin(None, None, None)
    for step in (5, 25):
        g.on_step_end(None, types.SimpleNamespace(global_step=step), None)
    with pytest.raises(train.BudgetExceeded, match="step 200"):
        g.on_step_end(None, types.SimpleNamespace(global_step=200), None)
    rate = (585.0 - 50.0) / 195
    assert g.projected_s_recheck == pytest.approx(585.0 + rate * 800)


def test_the_padding_factor_the_spec_quotes_is_the_committed_measurement():
    """L-14: 1.68 is reproduced (scratch script, the Trainer's own dataloader order), committed, and quoted from it."""
    m = json.loads((ROOT / "results" / "data" / "train_padding_laptop.json").read_text())
    assert m["micro_batches"] == 2000 and m["micro_batch"] == 8 and m["seq_len"] == 512
    assert m["factor"] == pytest.approx(m["padded_tokens"] / m["real_tokens"])
    assert f"{m['factor']:.2f}x" in SPEC and f"{m['factor']:.2f}x" in DECISIONS.split("## D-9")[1]


# ---------- finding 18: the memory probe stops on a non-finite loss before step 1 ----------


class _NanModel:
    def __init__(self):
        import torch

        self.w = torch.nn.Parameter(torch.ones(1))

    def parameters(self):
        return iter([self.w])

    def train(self):
        pass

    def zero_grad(self, set_to_none=True):
        self.w.grad = None

    def __call__(self, **batch):
        return types.SimpleNamespace(loss=self.w.sum() * float("nan"))


def test_the_memory_probe_refuses_a_non_finite_loss():
    examples = [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}, {"input_ids": [1, 2], "labels": [1, 2]}]
    with pytest.raises(train.NonFiniteLoss, match="memory probe"):
        train.memory_probe(_NanModel(), examples, pad_id=0, micro_batch=2, fp16=False)


# ---------- finding 2, 15, 16, 20: the notebook ----------


def test_the_smoke_and_generate_budgets_are_raised():
    b = _budget()
    assert 20 <= b["vllm-smoke"] <= 25 and 60 <= b["generate"] <= 75


def test_a_setup_failure_still_writes_session_json_and_the_zip_and_raises_nothing(tmp_path, capsys):
    ns = _helpers(tmp_path)

    def setup():
        raise RuntimeError("git clone failed: no such tag")

    assert ns.measured("setup", setup) is False and ns.FAILED["step"] == "setup"
    assert ns.measured("vllm-smoke", "touch ran", cwd=str(tmp_path)) is False and not (tmp_path / "ran").exists()
    session = ns.write_session()
    assert session["failed_step"] == "setup" and "no such tag" in session["error"]
    ns.PY = str(tmp_path / "no-python")  # t2s was never installed: the record is zipped by the notebook itself
    ns.package()
    ns.banner()
    with zipfile.ZipFile(tmp_path / "out" / "n21_results.zip") as z:
        rec = json.loads(z.read("n21/session.json"))
        assert all(n.startswith("n21/") for n in z.namelist())
    assert rec["failed_step"] == "setup"
    out = capsys.readouterr().out
    assert "FAILED at step setup" in out and "n21_results.zip" in out


def test_a_smoke_failure_is_recorded_and_zipped_like_any_other_step(tmp_path):
    ns = _helpers(tmp_path)
    (tmp_path / "repo" / "results" / "n21").mkdir(parents=True)
    assert ns.measured("setup", lambda: None) is True
    assert ns.measured("vllm-smoke", "echo smoke problems; exit 1", cwd=str(tmp_path)) is False
    assert ns.measured("prep", "touch ran", cwd=str(tmp_path)) is False and not (tmp_path / "ran").exists()
    ns.write_session()
    ns.package()  # PY is this interpreter: t2s bundle writes the zip
    with zipfile.ZipFile(tmp_path / "out" / "n21_results.zip") as z:
        assert json.loads(z.read("n21/session.json"))["failed_step"] == "vllm-smoke"


def test_the_last_cells_raise_nothing_and_print_a_loud_banner():
    tail = "\n".join(src for src, kind in _cells()[-3:] if kind == "code")
    assert not re.search(r"^\s*raise\b", tail, re.MULTILINE) and "banner()" in tail and "package()" in tail
    banner = _cells()[1][0].split("def banner(")[1].split("\ndef ")[0]
    assert not re.search(r"^\s*raise\b", banner, re.MULTILINE) and "FAILED at step" in banner
    assert "raise RuntimeError(f\"measured step" not in _code()


def test_long_output_lines_are_cut_in_the_tail(tmp_path):
    ns = _helpers(tmp_path)
    ns.run("setup", "python3 -c \"print('x' * 5000)\"", cwd=str(tmp_path))
    assert ns.TAIL and all(len(line) <= ns.TAIL_CHARS for line in ns.TAIL) and ns.TAIL_CHARS <= 1000


def test_vllm_is_pinned_on_the_cuda_13_path_too():
    code = _code()
    assert 'VLLM_PYPI = "0.34.0"' in code and 'f"vllm=={VLLM_PYPI}"' in code
    assert 'VLLM_SPEC, EXTRA = "vllm", ""' not in code


def test_an_hf_token_is_used_only_when_the_kaggle_secret_exists_and_is_never_printed(tmp_path, monkeypatch, capsys):
    ns = _helpers(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delitem(sys.modules, "kaggle_secrets", raising=False)
    assert ns.hf_token_from_kaggle() is False and "HF_TOKEN" not in __import__("os").environ
    secrets = types.ModuleType("kaggle_secrets")

    class Client:
        def get_secret(self, name):
            assert name == "HF_TOKEN"
            return "hf_s3cret_value"

    secrets.UserSecretsClient = Client
    monkeypatch.setitem(sys.modules, "kaggle_secrets", secrets)
    assert ns.hf_token_from_kaggle() is True and __import__("os").environ["HF_TOKEN"] == "hf_s3cret_value"
    ns.write_session()
    assert "hf_s3cret_value" not in capsys.readouterr().out
    assert "hf_s3cret_value" not in (tmp_path / "repo" / "results" / "n21" / "session.json").read_text()


def test_the_owner_instructions_say_where_everything_goes():
    md = _cells()[-1][0]
    for phrase in ("n21_results.zip", "t2s land", "results/", "n21/", "smoke.json", "n21_adapters.zip",
                   "checkpoints", "saved output", "HF_TOKEN", "secret", "optional"):
        assert phrase in md, phrase
    run_state = (ROOT / "specs" / "N2.1-lora-1gpu-baseline" / "RUN-STATE.md").read_text().split("\n## ")[0]
    for phrase in ("t2s-n21-v3", "t2s land", "n21_adapters.zip", "HF_TOKEN", "smoke.json"):
        assert phrase in run_state, phrase
    assert "--smoke" not in run_state


# ---------- finding 3, 16: generate writes each pass as it finishes; tqdm off ----------


def _gen_setup(tmp_path):
    model_dir = build_tiny_hf_model(tmp_path / "model")
    config = tiny_config(tmp_path, model_dir)
    assert cli.main(["prep", "--source", str(FIXTURE), "--out", str(tmp_path / "data"), "--val-size", "3"]) == 0
    return str(config)


def test_vllm_generate_writes_each_pass_before_the_next_one_runs(tmp_path, monkeypatch):
    config = _gen_setup(tmp_path)
    calls = []

    def answer(prompt, req):
        calls.append(req)
        if req is not None and req.args[0] == "run-a":
            raise RuntimeError("engine died on the third pass")
        return "SELECT 1;"

    fake = install_fake_vllm(monkeypatch, FakeVllm(answer))
    results = tmp_path / "results"
    with pytest.raises(RuntimeError, match="third pass"):
        cli.main(["generate", "--config", config, "--data", str(tmp_path / "data"), "--results", str(results),
                  "--engine", "vllm", "--pass", "base", "--pass", "base-chat:chat", "--pass", f"run-a={tmp_path}/a"])
    for label in ("base", "base-chat"):
        assert len((results / "eval" / label / "generations.jsonl").read_text().splitlines()) == 7, label
        assert json.loads((results / "eval" / label / "meta.json").read_text())["label"] == label
    assert not (results / "eval" / "run-a").exists()
    assert all(c[3] is False for c in fake.calls), "use_tqdm=False: no progress bar floods the notebook"


def test_hf_generate_writes_each_pass_before_the_next_one_runs(tmp_path, monkeypatch):
    config = _gen_setup(tmp_path)
    real = generate.hf_generate
    seen = []

    def flaky(model, tok, prompts, max_new, batch):
        seen.append(1)
        if len(seen) == 2:
            raise RuntimeError("out of memory on the second pass")
        return real(model, tok, prompts, max_new, batch)

    monkeypatch.setattr(generate, "hf_generate", flaky)
    results = tmp_path / "results"
    with pytest.raises(RuntimeError, match="second pass"):
        cli.main(["generate", "--config", config, "--data", str(tmp_path / "data"), "--results", str(results),
                  "--engine", "hf", "--pass", "base", "--pass", "base-chat:chat"])
    assert (results / "eval" / "base" / "generations.jsonl").is_file()
    assert (results / "eval" / "base" / "meta.json").is_file()
    assert (results / "eval" / "gpu_samples.jsonl").is_file(), "the GPU samples so far are kept too"


# ---------- finding 4: the smoke report is published inside the results ----------


def test_vllm_smoke_publishes_its_report_into_the_results_even_when_it_fails(tmp_path, monkeypatch):
    model_dir = build_tiny_hf_model(tmp_path / "model")
    config = str(tiny_config(tmp_path, model_dir))
    install_fake_vllm(monkeypatch, FakeVllm(lambda prompt, req: "SELECT 1;"))  # the LoRA path does nothing
    pub = tmp_path / "results" / "n21" / "smoke.json"
    assert cli.main(["vllm-smoke", "--config", config, "--out", str(tmp_path / "smoke"), "--publish", str(pub)]) == 1
    report = json.loads(pub.read_text())
    assert any("random adapter" in p for p in report["problems"])
    assert sorted(p.name for p in pub.parent.iterdir()) == ["smoke.json"], "the JSON only, never adapter folders"


def test_the_notebook_smoke_publishes_its_report_into_the_results():
    cmd = next(ln for ln in _code().splitlines() if 'measured("vllm-smoke"' in ln)
    args = cli.build_parser().parse_args(__import__("shlex").split(re.sub(r"\{[^}]*\}", "X", cmd.split("-m t2s ")[1].rstrip('")'))))
    assert args.publish == "results/n21/smoke.json" and args.out == "X/smoke", "the JSON into results, adapters outside"


def test_landing_takes_the_smoke_from_the_zip_only():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["land", "z.zip", "--smoke", "s.json"])
    assert "smoke_path" not in land.land.__code__.co_varnames
    mk = (ROOT / "Makefile").read_text()
    assert "SMOKE" not in mk


# ---------- finding 5: a committed failed run fails the contract test instead of skipping ----------


def _call_contract(monkeypatch, results: Path) -> str:
    import test_n21_baseline_run as contract

    monkeypatch.setattr(contract, "RESULTS", results)
    try:
        contract.test_measured_baseline_is_committed_with_loss_curve_and_held_out_score()
    except AssertionError as exc:
        return str(exc)
    except BaseException as exc:  # noqa: BLE001 - a skip must not pass for a failed run
        pytest.fail(f"the contract test did not fail but raised {type(exc).__name__}")
    pytest.fail("the contract test passed on a failed run")


@pytest.mark.parametrize("step", ["setup", "vllm-smoke", "train-run-b", "generate"])
def test_a_committed_failed_run_fails_the_contract_test_and_names_the_step(tmp_path, monkeypatch, step):
    results = tmp_path / "n21"
    results.mkdir()
    (results / "session.json").write_text(json.dumps({"failed_step": step, "error": "boom"}))
    msg = _call_contract(monkeypatch, results)
    assert step in msg and "failed" in msg


def test_a_partial_landing_marker_fails_the_contract_test(tmp_path, monkeypatch):
    results = tmp_path / "n21"
    results.mkdir()
    (results / "session.json").write_text(json.dumps({"failed_step": None}))
    (results / "LANDING.json").write_text(json.dumps({"status": "partial", "failed_step": None}))
    assert "partial" in _call_contract(monkeypatch, results)


# ---------- finding 6: pred_error per row; validity independent of left-over wall clock ----------

SLOW = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1000000000) SELECT COUNT(*) FROM c"


def test_each_prediction_records_how_its_execution_and_its_validity_check_ended(monkeypatch):
    monkeypatch.setattr(sqlrun, "MAX_VM_STEPS", 50_000)
    rows = [{"id": i, "sql_context": CTX, "sql": "SELECT crop FROM plots", "sql_task_type": "t"} for i in range(5)]
    preds = ["SELECT crop FROM plots", "SELECT nope FROM plots", SLOW, "SELECT zeroblob(200000)", ""]
    s = evaluate.score(rows, preds)
    assert s.pred_error == [{"exec": "none", "valid": "none"}, {"exec": "error", "valid": "error"},
                            {"exec": "limit", "valid": "none"}, {"exec": "limit", "valid": "none"},
                            {"exec": "error", "valid": "error"}]
    assert s.correct == [1, 0, 0, 0, 0] and s.valid == [1, 0, 1, 1, 0]


def test_a_wall_clock_stop_is_a_timeout_and_a_step_budget_stop_is_a_limit(monkeypatch):
    monkeypatch.setattr(sqlrun, "WALL_SECONDS", 0.2)
    monkeypatch.setattr(sqlrun, "MAX_VM_STEPS", 10**12)
    assert evaluate.run_prediction(CTX, SLOW, False)[1] == "timeout"
    monkeypatch.setattr(sqlrun, "MAX_VM_STEPS", 50_000)
    assert evaluate.run_prediction(CTX, SLOW, False)[1] == "limit"


LIMIT_MESSAGES = ("database or disk is full", "out of memory", "string or blob too big", "too complex",
                  "result too large")


def test_the_limit_messages_are_exactly_these():
    assert sqlrun.LIMIT_MESSAGES == LIMIT_MESSAGES


@pytest.mark.parametrize("message", LIMIT_MESSAGES)
def test_each_resource_limit_message_is_a_limit_not_an_error(message):
    con = sqlrun.connect()
    try:
        assert sqlrun.classify(con, sqlite3.OperationalError(f"xx {message} yy")) == "limit"
        assert sqlrun.classify(con, sqlite3.OperationalError("no such table: t")) == "error"
    finally:
        con.close()


@pytest.mark.parametrize("sql, kind", [
    ("SELECT zeroblob(200000)", "limit"),  # string or blob too big
    ("SELECT 'a' LIKE '" + "%" * 1200 + "'", "limit"),  # LIKE or GLOB pattern too complex
    ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c LIMIT 60000) SELECT x FROM c", "limit"),
    (("CREATE TABLE b (x); INSERT INTO b WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM c WHERE i < 200) "
      "SELECT zeroblob(90000) FROM c"), "limit"),  # database or disk is full (max_page_count)
    ("SELECT nope FROM plots", "error"),
])
def test_real_limits_are_classified(sql, kind):
    assert evaluate.run_prediction(CTX, sql, False)[1] == kind


def test_a_replaced_budget_s_timer_never_marks_the_connection():
    """A timer whose callback was already running when rearm cancelled it (the race) is called by hand here."""
    con = sqlrun.connect(10)
    try:
        old = con.generation
        con.rearm(10)
        sqlrun._interrupt(con, old)
        assert con.stop_reason is None, "a stale timer must not label a later stop"
        sqlrun._interrupt(con, con.generation)
        assert con.stop_reason == "timeout"
    finally:
        con.close()


class _StoppedCompile:
    """A connection whose compile is stopped by its budget (an interrupt landing during EXPLAIN): rare on SQLite,
    where EXPLAIN itself never runs the progress handler, but compile_check must report it, not call it an error."""

    def __init__(self, reason):
        self.stop_reason = reason

    def rearm(self, wall_seconds=None):
        pass

    def execute(self, sql):
        raise sqlite3.OperationalError("interrupted")


@pytest.mark.parametrize("reason", ["timeout", "limit"])
def test_a_compile_stopped_by_its_budget_is_reported_as_such(reason):
    assert sqlrun.compile_check(_StoppedCompile(reason), "SELECT 1") == reason


def test_a_context_that_runs_out_of_time_is_a_timeout_for_execution_and_validity(monkeypatch):
    monkeypatch.setattr(sqlrun, "WALL_SECONDS", 0.2)
    monkeypatch.setattr(sqlrun, "MAX_VM_STEPS", 10**12)
    slow_ctx = CTX + f"CREATE TABLE big AS {SLOW};"
    assert evaluate.run_prediction(slow_ctx, "SELECT 1", False) == (None, "timeout")
    assert evaluate.validity(slow_ctx, "SELECT 1") == "timeout"


def test_validity_does_not_depend_on_the_wall_clock_an_earlier_statement_used(monkeypatch):
    """The first statement runs past the deadline (to apply its effects); the second must still get its own compile,
    not an interrupt from time it never used."""
    monkeypatch.setattr(sqlrun, "WALL_SECONDS", 0.3)
    monkeypatch.setattr(sqlrun, "MAX_VM_STEPS", 10**12)
    assert evaluate.validity(CTX, f"{SLOW}; SELECT crop FROM plots") == "none"
    # The real dependence: the second statement runs (to apply its schema change) after the first used the deadline.
    # With a shared budget it is stopped at once, t2 is never created, and the third does not compile.
    many = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5000) SELECT x FROM c"
    assert evaluate.validity(CTX, f"{SLOW}; CREATE TABLE t2 AS {many}; SELECT x FROM t2") == "none"
    assert evaluate.validity(CTX, f"{SLOW}; SELECT nope FROM plots") == "error"
    assert evaluate.is_valid_sql(CTX, f"{SLOW}; SELECT crop FROM plots") is True


def test_pred_errors_are_counted_per_pass_and_checked(tmp_path):
    preds = [{"id": 1, "sql_task_type": "a", "prediction": "x", "correct": 1, "valid": 1, "excluded": None,
              "pred_error": {"exec": "none", "valid": "none"}},
             {"id": 2, "sql_task_type": "a", "prediction": "x", "correct": 0, "valid": 1, "excluded": None,
              "pred_error": {"exec": "timeout", "valid": "none"}},
             {"id": 3, "sql_task_type": "a", "prediction": "x", "correct": 0, "valid": 0, "excluded": None,
              "pred_error": {"exec": "error", "valid": "error"}},
             {"id": 4, "sql_task_type": "a", "prediction": "x", "correct": None, "valid": None, "excluded": "timeout",
              "pred_error": None}]
    s = baseline.scores_from_predictions(preds, seed=0)
    assert s["pred_errors"] == {"exec": {"none": 1, "error": 1, "timeout": 1, "limit": 0},
                                "valid": {"none": 2, "error": 1, "timeout": 0, "limit": 0}}
    assert baseline.pred_error_problems("x", preds) == []
    bad = [dict(p) for p in preds]
    bad[0]["pred_error"] = {"exec": "timeout", "valid": "none"}  # a correct row whose execution was stopped
    assert baseline.pred_error_problems("x", bad)
    bad = [dict(p) for p in preds]
    bad[2]["pred_error"] = {"exec": "error", "valid": "none"}  # invalid, but the check says it compiled
    assert baseline.pred_error_problems("x", bad)
    bad = [dict(p) for p in preds]
    bad[3]["pred_error"] = {"exec": "none", "valid": "none"}  # an excluded row was never run
    assert any("excluded" in x for x in baseline.pred_error_problems("x", bad))


@pytest.mark.parametrize("kind", ["none", "error", "timeout", "limit"])
def test_each_pred_error_kind_is_accepted_and_nothing_else(kind):
    row = {"id": 1, "sql_task_type": "a", "prediction": "x", "correct": 0, "valid": 1 if kind == "none" else 0,
           "excluded": None, "pred_error": {"exec": kind, "valid": kind}}
    assert baseline.pred_error_problems("x", [row]) == []
    assert baseline.pred_error_problems("x", [{**row, "pred_error": {"exec": "oops", "valid": kind}}])


def test_d4_and_the_spec_state_the_pred_error_and_validity_budget_rules():
    d4 = DECISIONS.split("## D-4")[1].split("## D-5")[0]
    section = SPEC.split("## Per-row metrics")[1].split("\n## ")[0]
    for text in (d4, section):
        for phrase in ("`pred_error`", "`none`", "`error`", "`timeout`", "`limit`", "own fresh", "scores.json"):
            assert phrase in text, phrase


# ---------- finding 19: end-state floats rounded like result rows ----------


def test_end_state_floats_are_rounded_to_6_places_like_result_rows():
    rows = [{"id": 1, "sql_context": CTX, "sql": "UPDATE plots SET area = 0.1 + 0.2", "sql_task_type": "dm"}]
    s = evaluate.score(rows, ["UPDATE plots SET area = 0.3"])
    assert s.correct == [1], "0.30000000000000004 and 0.3 are the same value at 6 places"
    assert evaluate.score(rows, ["UPDATE plots SET area = 0.3001"]).correct == [0]
    assert evaluate.score(rows, ["UPDATE plots SET area = 0.300004"]).correct == [0], "6 places, not 5"
    view = [{"id": 2, "sql_context": CTX, "sql": "CREATE VIEW v AS SELECT area + 0.1 + 0.2 AS x FROM plots",
             "sql_task_type": "dd"}]
    assert evaluate.score(view, ["CREATE VIEW v AS SELECT area + 0.3 AS x FROM plots"]).correct == [1], "views too"
    assert evaluate.score(view, ["CREATE VIEW v AS SELECT area + 0.31 AS x FROM plots"]).correct == [0]
    d4 = DECISIONS.split("## D-4")[1].split("## D-5")[0]
    assert "end state" in d4 and "rounded to 6 places in both" in d4


# ---------- finding 8: prereg provenance ----------


def test_the_notebook_records_the_prereg_sha256(tmp_path):
    ns = _helpers(tmp_path)
    (tmp_path / "repo" / "docs").mkdir(parents=True)
    (tmp_path / "repo" / "docs" / "prereg.md").write_bytes(b"thresholds\n")
    s = ns.write_session()
    assert s["prereg_sha256"] == hashlib.sha256(b"thresholds\n").hexdigest()


# ---------- finding 10: one test per key (L-13) ----------


DENIED = ("load_extension", "fts3_tokenizer", "readfile", "writefile", "edit")
STATE_PRAGMAS = ("table_xinfo", "index_list", "index_xinfo", "foreign_key_list")


@pytest.mark.parametrize("fn", DENIED)
def test_each_denied_function_is_refused_by_the_authorizer(fn):
    con = sqlrun.connect()
    try:
        check = sqlrun._authorizer(con)
        for name in (fn, fn.upper()):
            assert check(sqlite3.SQLITE_FUNCTION, None, name, None, None) == sqlite3.SQLITE_DENY, name
    finally:
        con.close()


def test_the_denied_functions_and_state_pragmas_are_exactly_these():
    assert sqlrun._DENIED_FUNCTIONS == set(DENIED) and sqlrun._STATE_PRAGMAS == set(STATE_PRAGMAS)


@pytest.mark.parametrize("pragma", STATE_PRAGMAS)
def test_each_state_pragma_is_refused_to_untrusted_sql_and_read_by_the_end_state(pragma):
    ctx = ("CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE t (a INT REFERENCES p(id), b TEXT);"
           "CREATE INDEX ix ON t (b); INSERT INTO p VALUES (1); INSERT INTO t VALUES (1, 'x');")
    con = sqlrun.database(ctx)
    try:
        with pytest.raises(sqlrun.SqlError):
            sqlrun.run(con, f"SELECT * FROM pragma_{pragma}('t')")
        st = sqlrun.state(con)
        assert st["table:t"] != "unreadable" and st["table:p"] != "unreadable", "the end state reads every pragma"
        cols, indexes, fks, _checks, _rows = st["table:t"]
        assert cols and indexes and indexes[0][3] and fks
    finally:
        con.close()


SQL_KEYWORDS = ("SELECT", "INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP", "WITH", "REPLACE")


def test_the_smoke_sql_keywords_are_exactly_these():
    assert generate.SQL_KEYWORDS == SQL_KEYWORDS


@pytest.mark.parametrize("keyword", SQL_KEYWORDS)
def test_the_smoke_counts_any_sql_statement_keyword(keyword):
    """Fixture row 203 is a DELETE: a correct model writes no SELECT for it, so the smoke matches any SQL keyword."""
    base = [f"{keyword.lower()} something", "SELECT 2;", "SELECT 3;", "not sql"]
    assert generate.smoke_check(base, list(base), ["x", *base[1:]]) == []
    no_sql = ["not sql", "SELECT 2;", "SELECT 3;", "nor this"]
    assert generate.smoke_check(no_sql, list(no_sql), ["x", *no_sql[1:]])


def test_the_smoke_prompts_include_the_fixture_delete_and_pass_with_it():
    rows = data.load_local(FIXTURE)["test"][:generate.SMOKE_ROWS]
    golds = [r["sql"] for r in rows]
    assert any(g.upper().startswith("DELETE") for g in golds)
    assert generate.smoke_check(golds[:3] + ["?"], golds[:3] + ["?"], ["x", *golds[1:3], "?"]) == []


FAILABLE = ("setup", "vllm-smoke", "prep", "train-run-a", "train-run-b", "generate", "score", "package")


def test_the_steps_a_partial_run_may_have_failed_at_are_exactly_these():
    assert land.FAILABLE_STEPS == FAILABLE


@pytest.mark.parametrize("step", FAILABLE)
def test_each_failable_step_is_a_known_notebook_step(step):
    assert step in _budget()
    code = _code()
    if step == "package":  # review 3: a failed bundle after a full run is recorded by package() itself
        package = code.split("def package(")[1].split("\ndef ")[0]
        assert '"step": "package"' in package and "write_session()" in package
    else:
        assert f'measured("{step}"' in code, step


# ---------- finding 9: eval passes tied to their adapters ----------


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    from n21_helpers import run_cpu_pipeline

    return run_cpu_pipeline(tmp_path_factory.mktemp("r2"))


def _edit(path: Path, **changes):
    obj = json.loads(path.read_text())
    obj.update(changes)
    path.write_text(json.dumps(obj))


@pytest.mark.parametrize("label, change, needle", [
    ("run-a", {"adapter_sha256": "0" * 64}, "adapter_sha256"),
    ("run-b", {"adapter_sha256": None}, "adapter_sha256"),
    ("base", {"adapter_sha256": "0" * 64}, "adapter_sha256"),
    ("base-chat", {"style": "raw"}, "style"),
    ("base", {"style": "chat"}, "style"),
    ("run-a", {"style": "chat"}, "style"),
    ("run-b", {"model_revision": "b" * 40}, "model_revision"),
    ("base", {"model": "Qwen/Other"}, "model"),
])
def test_check_results_ties_each_eval_pass_to_its_adapter_style_and_model(results, tmp_path, label, change, needle):
    work = tmp_path / "n21"
    shutil.copytree(results["results"], work)
    assert baseline.check_results(work) == []
    _edit(work / "eval" / label / "meta.json", **change)
    problems = baseline.check_results(work)
    assert any(label in p and needle in p for p in problems), problems


def test_check_results_catches_a_pred_error_that_disagrees_with_its_flags(results, tmp_path):
    """The per-pass counts are recomputed after the edit, so only the per-row agreement check can catch it."""
    work = tmp_path / "n21"
    shutil.copytree(results["results"], work)
    path = work / "eval" / "run-b" / "predictions.jsonl"
    preds = [json.loads(ln) for ln in path.read_text().splitlines()]
    row = next(p for p in preds if p["correct"] is not None)
    row["pred_error"] = {"exec": row["pred_error"]["exec"], "valid": "error" if row["valid"] else "none"}
    path.write_text("".join(json.dumps(p) + "\n" for p in preds))
    scores = json.loads((work / "eval" / "run-b" / "scores.json").read_text())
    scores.update(baseline.scores_from_predictions(preds, seed=0))
    (work / "eval" / "run-b" / "scores.json").write_text(json.dumps(scores))
    problems = baseline.check_results(work)
    assert any("run-b" in p and "validity check" in p for p in problems), problems


@pytest.mark.parametrize("change", [{"post_hoc": False}, {"note": "primary"}, {"exec_acc": 99.5}, "missing"])
def test_check_results_requires_the_post_hoc_base_chat_label(results, tmp_path, change):
    work = tmp_path / "n21"
    shutil.copytree(results["results"], work)
    s = json.loads((work / "summary.json").read_text())
    if change == "missing":
        del s["secondary"]
    else:
        s["secondary"]["base-chat"].update(change)
    (work / "summary.json").write_text(json.dumps(s))
    assert any("post hoc" in p for p in baseline.check_results(work))


def test_the_train_summary_records_both_projections(results):
    ts = json.loads((results["results"] / "runs" / "run-a" / "train_summary.json").read_text())
    assert (ts["probe_from"], ts["recheck_step"]) == (0, 2), "the tiny config's guard steps"
    assert ts["projected_s_at_probe"] > 0 and ts["projected_s_at_recheck"] > 0


def test_check_results_requires_and_rechecks_the_smoke_report(results, tmp_path):
    work = tmp_path / "n21"
    shutil.copytree(results["results"], work)
    (work / "smoke.json").write_text(json.dumps({**SMOKE, "random": SMOKE["base"]}))
    assert any("random adapter" in p for p in baseline.check_results(work))
    (work / "smoke.json").unlink()
    assert baseline.check_results(work) == ["missing smoke.json"]


def test_the_summary_records_the_prereg_and_labels_base_chat_post_hoc(results):
    s = json.loads((results["results"] / "summary.json").read_text())
    assert s["prereg_sha256"] == hashlib.sha256((ROOT / "docs" / "prereg.md").read_bytes()).hexdigest()
    sec = s["secondary"]["base-chat"]
    assert sec["post_hoc"] is True and "post hoc" in sec["note"] and "D-11" in sec["note"]
    assert sec["exec_acc"] == s["scores"]["base-chat"]["exec_acc"]
    p = json.loads((results["results"] / "promotion.json").read_text())
    assert (p["base"], p["adapter"]) == ("base", "run-a") and "D-11" in p["comparison"]
    scores = json.loads((results["results"] / "eval" / "base" / "scores.json").read_text())
    assert set(scores["pred_errors"]) == {"exec", "valid"}
    pred = json.loads((results["results"] / "eval" / "run-a" / "predictions.jsonl").read_text().splitlines()[0])
    assert set(pred["pred_error"]) == {"exec", "valid"}


def test_promotion_ignores_the_base_chat_pass(results, tmp_path):
    work = tmp_path / "n21"
    shutil.copytree(results["results"], work)
    lines = [json.loads(ln) for ln in (work / "eval" / "base-chat" / "predictions.jsonl").read_text().splitlines()]
    preds = {lab: [json.loads(ln) for ln in (work / "eval" / lab / "predictions.jsonl").read_text().splitlines()]
             for lab in ("base", "run-a")}
    before = baseline.promotion_from(preds["base"], preds["run-a"], seed=0)
    for r in lines:
        r["correct"] = 1
    assert baseline.promotion_from(preds["base"], preds["run-a"], seed=0) == before
    assert "base-chat" not in json.dumps(before)


# ---------- the owner's D-11; D-6 recount; stale wording ----------


def test_d11_fixes_the_promotion_comparison_and_d9_no_longer_reopens_it():
    d11 = DECISIONS.split("## D-11")[1].split("\n## ")[0]
    assert "Decided by:** the owner" in d11 and "2026-12-07" in d11
    assert "Base raw vs run-a, fixed now (Recommended)" in d11 and "post hoc" in d11
    assert "whatever the scores are" in d11 and "can't change the decision" in d11
    d9 = DECISIONS.split("## D-9")[1].split("## D-10")[0]
    reopen = d9.split("**Reopen if:**")[1].split("\n\n")[0]
    assert "base-chat" not in reopen and "owner decides" not in reopen and "D-11" in d9
    assert "post hoc" in d9


def test_the_held_out_counts_by_type_in_d4_and_d6_are_the_committed_ones():
    by_type = json.loads((ROOT / "results" / "data" / "held_out_by_type.json").read_text())
    manifest = json.loads((ROOT / "results" / "data" / "gretel_manifest.json").read_text())
    assert by_type["data_hash"] == manifest["data_hash"] and sum(by_type["counts"].values()) == manifest["counts"]["eval"]
    c = by_type["counts"]
    d4 = DECISIONS.split("## D-4")[1].split("## D-5")[0]
    d6 = DECISIONS.split("## D-6")[1].split("## D-7")[0]
    assert (f"{c['analytics and reporting']:,} analytics rows, {c['data retrieval']} retrieval rows, "
            f"{c['data manipulation']} data-changing rows and {c['data definition']} schema-changing rows") in d4
    assert f"its {c['data manipulation']} data-changing" in d6 and f"{c['data definition']} schema-changing" in d6


def test_the_held_out_counts_by_type_reproduce_from_the_local_prepared_data():
    local = ROOT / "data" / "processed"
    if not (local / "eval.jsonl").is_file():
        pytest.skip("no local data/processed (gitignored): the committed counts are checked above")
    prepared = data.read_prepared(local)
    by_type = json.loads((ROOT / "results" / "data" / "held_out_by_type.json").read_text())
    if prepared.data_hash != by_type["data_hash"]:
        pytest.skip("local data/processed is not the committed held-out set")
    counts: dict[str, int] = {}
    for r in prepared.splits["eval"]:
        counts[r["sql_task_type"]] = counts.get(r["sql_task_type"], 0) + 1
    assert counts == by_type["counts"]


def test_no_stale_hf_fallback_wording_and_one_time_estimate():
    cfg_text = (ROOT / "configs" / "train" / "lora_1gpu.yaml").read_text()
    assert "fallback" not in cfg_text and "fallback" not in SPEC.replace("no HF fallback", "")
    rows = re.findall(r"^\| [^|*]+ \| [^|]+ \| (\d+)(?:-(\d+))? min \|$", SPEC, re.MULTILINE)
    assert len(rows) == 8, rows
    lo, hi = sum(int(a) for a, _ in rows) / 60, sum(int(b or a) for a, b in rows) / 60
    quoted = f"about {lo:.1f}-{hi:.1f} GPU hours"
    assert quoted in SPEC and quoted.replace(" GPU", "") in _cells()[0][0], quoted


def test_over_half_limit_is_gone():
    rows = [{"id": 1, "sql_context": CTX, "sql": "SELECT crop FROM plots"}]
    assert "over_half_limit" not in evaluate.gold_report(rows, evaluate.gold_outcomes(rows))
    assert "over_half_limit" not in SPEC


def test_the_notebook_and_the_landing_tool_run_tag_v3():
    assert re.search(r'^TAG = "t2s-n21-v3"', _code(), re.MULTILINE) and land.TAG == "t2s-n21-v3"
    assert cli.build_parser().parse_args(["land", "z.zip"]).tag == "t2s-n21-v3"
    assert "t2s-n21-v3" in SPEC


# ---------- re-review of d5ee7ef (before tag t2s-n21-v2) ----------


def test_the_guard_has_room_over_the_slow_end_and_the_spec_quotes_the_reproduced_arithmetic():
    """L-14: from the committed padding measurement, the guard trips below padded_tokens / time_budget_s, and the
    slow end of the estimate (800 tokens/s) must sit well inside it."""
    m = json.loads((ROOT / "results" / "data" / "train_padding_laptop.json").read_text())
    budget = REAL_CFG["train"]["time_budget_s"]
    assert budget == 7200
    trip = m["padded_tokens"] / budget
    slow = m["padded_tokens"] / 800
    assert slow <= 0.75 * budget, "the slow end uses at most three quarters of the guard"
    d9 = DECISIONS.split("## D-9")[1].split("## D-10")[0]
    for text in (SPEC, d9):
        assert f"about {trip:.0f} padded tokens/s" in text and f"about {round(slow, -1):,.0f} s" in text


def test_the_smoke_adapters_carry_the_config_peft_writes_for_the_trained_adapter(results):
    trained = json.loads((results["work"] / "run-a" / "adapter" / "adapter_config.json").read_text())
    for name in ("zero_adapter", "random_adapter"):
        smoke = json.loads((results["work"] / "smoke" / name / "adapter_config.json").read_text())
        assert smoke == trained, {k: (smoke.get(k), trained.get(k)) for k in set(smoke) | set(trained)
                                  if smoke.get(k) != trained.get(k)}
    code = _code()
    assert "PEFT_SPEC = f\"peft=={KERNEL['peft']}\"" in code and '"{VLLM_SPEC}" numpy pyyaml "{PEFT_SPEC}"' in code, \
        "the vLLM venv gets the kernel's own peft, so the config format matches"


class _StoppedSchemaRead:
    trusted = False
    stop_reason = "timeout"

    def execute(self, *a):
        raise sqlite3.OperationalError("interrupted")


def test_a_budget_hit_while_reading_the_schema_keeps_its_kind():
    with pytest.raises(sqlrun.SqlError) as e:
        sqlrun.state(_StoppedSchemaRead())
    assert e.value.kind == "timeout"


def test_the_smoke_config_matches_the_real_config_s_trained_adapter_too():
    """With the real config (a pinned revision): peft records no revision for a trained adapter, so neither does the
    smoke's; the base model is the Hub name."""
    import tempfile

    mc = {"hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
          "num_hidden_layers": 1}
    out = generate.write_zero_adapter(REAL_CFG, Path(tempfile.mkdtemp()) / "z", mc)
    conf = json.loads((out / "adapter_config.json").read_text())
    assert conf["revision"] is None and conf["base_model_name_or_path"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert conf["inference_mode"] is True and conf["r"] == 16 and conf["lora_alpha"] == 32


def test_a_failed_step_keeps_200_lines_of_its_tail(tmp_path):
    ns = _helpers(tmp_path)
    assert ns.measured("prep", "python3 -c \"[print('line', i) for i in range(300)]\"; exit 2", cwd=str(tmp_path)) is False
    tail = ns.FAILED["tail"]
    assert len(tail) == 200 and tail[-1] == "line 299" and tail[0] == "line 100"


def test_the_fallback_zip_keeps_the_smoke_report(tmp_path):
    ns = _helpers(tmp_path)
    results = tmp_path / "repo" / "results" / "n21"
    results.mkdir(parents=True)
    (results / "smoke.json").write_text(json.dumps(SMOKE))
    assert ns.measured("setup", lambda: None) and not ns.measured("vllm-smoke", "exit 1", cwd=str(tmp_path))
    ns.write_session()
    ns.PY = str(tmp_path / "no-python")  # t2s bundle cannot run: the notebook zips the record itself
    ns.package()
    with zipfile.ZipFile(tmp_path / "out" / "n21_results.zip") as z:
        assert json.loads(z.read("n21/smoke.json")) == SMOKE and "n21/session.json" in z.namelist()


def test_a_truncated_summary_cannot_stop_packaging(tmp_path):
    ns = _helpers(tmp_path)
    results = tmp_path / "repo" / "results" / "n21"
    results.mkdir(parents=True)
    (results / "summary.json").write_text('{"runs": {"run-a": ')  # cut off mid-write
    cell = next(src for src, kind in _cells() if kind == "code" and "session = write_session()" in src)
    exec(compile(cell, "session-cell", "exec"), vars(ns))  # noqa: S102 - our own notebook cell; it must not raise


@pytest.mark.parametrize("sql, kind", [
    ("CREATE TABLE big AS WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c LIMIT 60000) SELECT x FROM c",
     "limit"),  # reading the end state fetches more than MAX_ROWS rows
    (f"CREATE VIEW slow AS {SLOW}", "timeout"),  # reading the view runs past the deadline
])
def test_a_budget_hit_while_reading_the_end_state_is_classified_not_unreadable(monkeypatch, sql, kind):
    monkeypatch.setattr(sqlrun, "WALL_SECONDS", 0.3)
    monkeypatch.setattr(sqlrun, "MAX_VM_STEPS", 10**12)
    got, ran = evaluate.run_prediction(CTX, sql, False)
    assert (got, ran) == (None, kind)
    con = sqlrun.database(CTX)
    try:
        sqlrun.run(con, "CREATE VIEW gone AS SELECT * FROM plots; DROP TABLE plots")
        assert sqlrun.state(con)["view:gone"] == "unreadable", "a genuine error still reads as unreadable"
    finally:
        con.close()


def test_d4_and_the_spec_say_what_a_budget_hit_in_the_end_state_read_does():
    d4 = DECISIONS.split("## D-4")[1].split("## D-5")[0]
    section = SPEC.split("## Per-row metrics")[1].split("\n## ")[0]
    for text in (d4, section):
        assert "reading the end state" in text and "unreadable" in text


def test_the_run_state_records_that_scoring_needs_all_four_passes():
    run_state = (ROOT / "specs" / "N2.1-lora-1gpu-baseline" / "RUN-STATE.md").read_text()
    known = run_state.split("## Known limits")[1].split("\n## ")[0]
    assert "run-b" in known and "promotion" in known and "all four passes" in known
