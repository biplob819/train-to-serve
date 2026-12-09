"""N3.1 on the CPU: `t2s launch --nproc 2` runs dist-check and a DDP train in 2 gloo processes on the tiny model, the
same config runs once in 1 process with accumulation 2, and `t2s scaling-report` compares them. One module fixture
runs the whole path once (about 20 s), every test reads its outputs."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import n31_helpers as h
import pytest

from t2s import cli, scaling, train

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("n31")
    data = h.prepared(tmp)
    c1 = h.tiny_config(tmp, h.CFG_1GPU, "tiny_1gpu.yaml", grad_accum=2)
    c2 = h.tiny_config(tmp, h.CFG_DDP, "tiny_ddp.yaml")
    results = tmp / "results"
    env = h.env(tmp, CUDA_VISIBLE_DEVICES="0,1")
    env.pop("OMP_NUM_THREADS", None)  # torchrun then sets 1 for its workers; the 1-process run records its own value
    common = ["--data", str(data), "--results", str(results), "--registry", str(results / "registry.sqlite")]
    dc = h.run_t2s(["launch", "--nproc", "2", "--", "dist-check", "--config", str(c2), "--out",
                    str(results / "dist_check.json")], tmp, env)
    tr2 = h.run_t2s(["launch", "--nproc", "2", "--", "train", "--config", str(c2), "--label", "run-2gpu", "--out",
                     str(tmp / "w2"), *common], tmp, env)
    tr1 = h.run_t2s(["train", "--config", str(c1), "--label", "run-1gpu", "--out", str(tmp / "w1"), *common], tmp,
                    {**env, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "2"})
    rep = h.run_t2s(["scaling-report", "--results", str(results), "--config-one", str(c1), "--config-two", str(c2)],
                    tmp, env)
    return {"tmp": tmp, "results": results, "c1": c1, "c2": c2, "dc": dc, "tr2": tr2, "tr1": tr1, "rep": rep,
            "omp": "2"}


def _summary(run, label):
    return json.loads((run["results"] / "runs" / label / "train_summary.json").read_text())


def _rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def test_n31_pipeline_end_to_end_on_cpu(run):
    """TS-03's logical proof: dist-check, a 2-process DDP train, a 1-process train and the scaling report, all on the
    CPU, and the report follows from the committed files."""
    for k in ("dc", "tr2", "tr1", "rep"):
        assert run[k].returncode == 0, f"{k} failed:\n{run[k].stdout[-3000:]}"
    s2, s1 = _summary(run, "run-2gpu"), _summary(run, "run-1gpu")
    assert (s2["world_size"], s2["wrapper"], s2["dist_backend"]) == (2, "ddp", "ddp")
    assert (s1["world_size"], s1["wrapper"], s1["dist_backend"]) == (1, "none", "none")
    rep = json.loads((run["results"] / "scaling.json").read_text())
    assert rep["comparable"] is True, rep["problems"]
    assert rep["verdict"] in ("PASS", "FAIL") and rep["simulated"] is True
    c1, c2 = train.load_config(run["c1"]), train.load_config(run["c2"])
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    assert rep["target_loss"] == scaling.target_from_prereg(prereg) == 0.2125, "the owner's OD-9 target, from the prereg"
    assert scaling.check(run["results"], c1, c2, threshold=rep["threshold"], target_loss=rep["target_loss"]) == []


def test_both_runs_trained_on_the_same_micro_batches_step_for_step(run):
    a = _rows(run["results"] / "runs" / "run-1gpu" / "step_tokens.jsonl")
    b = _rows(run["results"] / "runs" / "run-2gpu" / "step_tokens.jsonl")
    assert len(a) == len(b) == h.TINY_TRAIN["max_steps"] and a == b


def test_ddp_loss_matches_one_process_with_accumulation(run):
    """With dropout 0 and the same micro-batches, DDP's loss is normalised over the global batch, as accumulation
    is (average_tokens_across_devices): the logged losses agree."""
    a = _rows(run["results"] / "runs" / "run-1gpu" / "train_metrics.jsonl")
    b = _rows(run["results"] / "runs" / "run-2gpu" / "train_metrics.jsonl")
    assert [x["step"] for x in a] == [x["step"] for x in b]
    for x, y in zip(a, b, strict=True):
        assert y["loss"] == pytest.approx(x["loss"], rel=1e-4), (x, y)


def test_consumed_tokens_add_up_per_rank_and_differ_from_the_collator_count(run):
    s2 = _summary(run, "run-2gpu")
    steps = _rows(run["results"] / "runs" / "run-2gpu" / "step_tokens.jsonl")
    assert s2["consumed_tokens"] == sum(r["consumed_tokens"] for r in s2["ranks"]) == sum(x["tokens"] for x in steps)
    assert s2["consumed_padded_tokens"] == sum(x["padded_tokens"] for x in steps)
    assert all(r["consumed_tokens"] > 0 for r in s2["ranks"]), "both ranks trained"
    assert s2["train_tokens"] == sum(r["collator_tokens"] for r in s2["ranks"])
    assert s2["train_tokens"] >= s2["consumed_tokens"], "the collator also counts prefetched micro-batches"
    s1 = _summary(run, "run-1gpu")
    assert s1["consumed_tokens"] == s2["consumed_tokens"]


def test_per_rank_records_and_one_registry_written_by_rank_0(run):
    s2 = _summary(run, "run-2gpu")
    assert [r["rank"] for r in s2["ranks"]] == [0, 1] and [r["local_rank"] for r in s2["ranks"]] == [0, 1]
    for r in s2["ranks"]:
        assert set(r) >= {"device", "gpu_name", "peak_mem_alloc_mb", "peak_mem_reserved_mb", "memory_probe_peak_mb",
                          "consumed_tokens", "consumed_padded_tokens", "label_tokens", "collator_tokens",
                          "omp_num_threads", "torch_num_threads"}
        assert r["omp_num_threads"] == "1", "torchrun's workers run with OMP_NUM_THREADS=1"
        assert isinstance(r["torch_num_threads"], int) and r["torch_num_threads"] >= 1
    for r in _summary(run, "run-1gpu")["ranks"]:
        assert r["omp_num_threads"] == run["omp"] and isinstance(r["torch_num_threads"], int)
    con = sqlite3.connect(f"file:{run['results'] / 'registry.sqlite'}?mode=ro", uri=True)
    rows = con.execute("select run_id, gpus, dist_backend from train_runs order by run_id").fetchall()
    con.close()
    assert sorted(r[1:] for r in rows) == [(1, "none"), (2, "ddp")], "one row per run, written once"
    assert {r[0] for r in rows} == {s2["run_id"], _summary(run, "run-1gpu")["run_id"]}


def test_each_rank_samples_its_own_gpu(run):
    rows = _rows(run["results"] / "runs" / "run-2gpu" / "gpu_samples.jsonl")
    assert {r["gpu_idx"] for r in rows} == {0, 1}, "rank 1 must query --id=1"
    assert all(list(r) == ["run_id", "t_s", "gpu_idx", "util_pct", "mem_used_mb", "power_w"] for r in rows)
    one = _rows(run["results"] / "runs" / "run-1gpu" / "gpu_samples.jsonl")
    assert {r["gpu_idx"] for r in one} == {0}
    assert _summary(run, "run-2gpu")["gpu_samples"] == len(rows)


def test_dist_check_reports_the_collectives_and_the_run_s_lora_path(run):
    d = json.loads((run["results"] / "dist_check.json").read_text())
    assert d["ok"] is True and d["problems"] == []
    assert d["world_size"] == 2 and d["backend"] == "gloo"
    assert d["allreduce"]["sum_ok"] is True and d["allreduce"]["median_s"] > 0
    assert d["allreduce"]["elems"] == d["lora_params"] > 0
    assert d["train"]["wrapper"] == "ddp" and d["train"]["lora_in_sync"] is True and d["train"]["steps"] == 2
    assert len(d["ranks"]) == 2 and {r["device"] for r in d["ranks"]} == {"cpu"}
    assert "nccl_env" in d and "p2p" in d


def test_the_scaling_report_cli_refuses_tampered_results(run, tmp_path):
    import shutil

    copy = tmp_path / "r"
    shutil.copytree(run["results"], copy)
    f = copy / "runs" / "run-2gpu" / "step_tokens.jsonl"
    rows = _rows(f)
    rows[0]["tokens"] += 1
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    code = cli.main(["scaling-report", "--results", str(copy), "--config-one", str(run["c1"]), "--config-two",
                     str(run["c2"])])
    rep = json.loads((copy / "scaling.json").read_text())
    assert code == 1 and rep["comparable"] is False, "published as not comparable, and the command says so"
