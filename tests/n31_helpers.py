"""N3.1 test helpers: tiny configs made from the real N3.1 configs, a dataset big enough that 4 steps of a global batch of
4 stay inside one epoch, a stand-in nvidia-smi, the 2-process launch on the CPU (gloo), and hand-made Kaggle-shaped
results for the scaling report and the landing tool.

Nothing here downloads anything: the model is `kind: tiny` (a random Qwen2 built locally with a byte tokenizer).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "gretel_sample"
TASK = ROOT / "configs" / "task.yaml"
CFG_1GPU = ROOT / "configs" / "train" / "lora_1gpu.yaml"
CFG_DDP = ROOT / "configs" / "train" / "lora_2gpu_ddp.yaml"
CFG_FSDP = ROOT / "configs" / "train" / "lora_2gpu_fsdp.yaml"
TINY_MODEL = {"kind": "tiny", "name": "tiny-qwen2-random", "hidden_size": 32, "intermediate_size": 64,
              "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "dtype": "float32",
              "revision": None, "attn_implementation": "sdpa"}
TINY_TRAIN = {"max_steps": 4, "micro_batch": 2, "device": "cpu", "fp16": False, "save_steps": None,
              "probe_from": 0, "probe_steps": 1, "recheck_step": 2, "warmup_steps": 1, "time_budget_s": 600,
              "lr": 0.001, "seq_len": 512}
LAUNCH_TIMEOUT_S = 120


def dataset(tmp: Path, copies: int = 4) -> Path:
    """A local dataset folder: the fixture's train rows `copies` times (new ids), its test rows once."""
    d = Path(tmp) / "dataset"
    d.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in (FIXTURE / "train.jsonl").read_text().splitlines() if ln.strip()]
    out = []
    for k in range(copies):
        for r in rows:
            out.append({**r, "id": int(r["id"]) + 1000 * k})
    (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    (d / "test.jsonl").write_text((FIXTURE / "test.jsonl").read_text())
    return d


def prepared(tmp: Path) -> Path:
    """Prepare the dataset into tmp/data (the CLI's own prep)."""
    from t2s import data

    p = data.prepare(data.load_local(dataset(tmp)), seed=0, val_size=3, source="local:n31-test")
    out = Path(tmp) / "data"
    data.write_prepared(p, out)
    return out


def tiny_config(tmp: Path, real: Path, name: str, **train_over) -> Path:
    """The real config (its `base:` resolved by t2s) with the model swapped for the tiny local one, CPU settings and
    gloo, written as a standalone file."""
    from t2s import train

    cfg = train.load_config(real)
    cfg["simulated"] = True  # a random tiny model measures nothing
    cfg["model"] = dict(TINY_MODEL)
    cfg["train"].update({**TINY_TRAIN, **train_over})
    cfg["lora"].update({"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]})
    cfg["data"] = {"val_size": 3, "seed": 0, "revision": None}
    cfg["eval"] = {**cfg.get("eval", {}), "max_new_tokens": 8}
    if cfg.get("dist"):
        cfg["dist"]["backend"] = "gloo"
    cfg.pop("prereg_amendment", None)
    path = Path(tmp) / name
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def fake_smi(tmp: Path) -> Path:
    """A stand-in nvidia-smi: prints one CSV row for the GPU named by --id=N, so each rank's sampler can be seen
    asking for its own device. Returns the folder to put first on PATH."""
    b = Path(tmp) / "fake-bin"
    b.mkdir(parents=True, exist_ok=True)
    smi = b / "nvidia-smi"
    smi.write_text("#!/bin/sh\nid=0\nfor a in \"$@\"; do case \"$a\" in --id=*) id=${a#--id=};; esac; done\n"
                   "echo \"$id, 50, 1000, 70.0\"\n")
    smi.chmod(0o755)
    return b


def env(tmp: Path | None = None, **extra) -> dict:
    """The environment a launched test run gets: offline, no bytecode, the tree's src first, loopback gloo."""
    e = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1",
         "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    if sys.platform == "darwin":
        e.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    if tmp is not None:
        e["PATH"] = str(fake_smi(tmp)) + os.pathsep + e.get("PATH", "")
    e.update(extra)
    return e


def run_t2s(args: list[str], cwd: Path, environ: dict, timeout: int = LAUNCH_TIMEOUT_S) -> subprocess.CompletedProcess:
    """`python -m t2s ...` as its own process group, killed whole at the timeout (L-11)."""
    p = subprocess.Popen([sys.executable, "-m", "t2s", *args], cwd=cwd, env=environ, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        raise AssertionError(f"t2s {' '.join(args)} timed out after {timeout} s:\n{out[-3000:]}") from None
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return subprocess.CompletedProcess(p.args, p.returncode, out, "")


# ---------- hand-made Kaggle-shaped results (no training) ----------

STEPS = 30
PROBE = 25


def _step_tokens(steps: int = STEPS) -> list[dict]:
    return [{"step": s, "tokens": 2000 + (s * 37) % 400, "padded_tokens": 3300 + (s * 53) % 500}
            for s in range(1, steps + 1)]


def _metrics(rate_s_per_step: float, steps: int = STEPS) -> list[dict]:
    return [{"step": s, "loss": 1.0 / s + 0.2, "wall_s": rate_s_per_step * s, "tokens_per_s": 600.0,
             "samples_per_s": 4.0, "mem_alloc_mb_per_gpu": 3000.0} for s in range(1, steps + 1)]


def fake_run(results: Path, label: str, cfg: dict, *, world: int, s_per_step: float, run_id: str,
             gpu_name: str = "Tesla T4", steps: int = STEPS) -> Path:
    """One run folder as `t2s train` writes it: summary with ranks, step tokens, metrics and per-device samples."""
    from t2s import train

    d = Path(results) / "runs" / label
    d.mkdir(parents=True, exist_ok=True)
    st = _step_tokens(steps)
    wall = s_per_step * steps
    t_probe = s_per_step * PROBE
    total = sum(r["tokens"] for r in st)
    padded = sum(r["padded_tokens"] for r in st)
    at_probe = sum(r["tokens"] for r in st[:PROBE])
    padded_at_probe = sum(r["padded_tokens"] for r in st[:PROBE])
    ranks = [{"rank": r, "local_rank": r, "device": f"cuda:{r}", "gpu_name": gpu_name,
              "peak_mem_alloc_mb": 10730.0 + r, "peak_mem_reserved_mb": 13946.0, "memory_probe_peak_mb": 10507.0,
              "consumed_tokens": total // world + (total % world if r == 0 else 0),
              "consumed_padded_tokens": padded // world + (padded % world if r == 0 else 0),
              "label_tokens": 500, "collator_tokens": total // world + 100, "omp_num_threads": "1",
              "torch_num_threads": 1} for r in range(world)]
    summary = {
        "run_id": run_id, "adapter_id": f"{run_id}-step{steps}", "adapter_sha256": "ab" * 32,
        "adapter_size_mb": 70.49, "model": cfg["model"]["name"], "model_revision": cfg["model"].get("revision"),
        "simulated": cfg["simulated"], "config_hash": train.config_hash(cfg), "data_hash": "d" * 64,
        "seed": 0, "steps": steps, "label": label, "world_size": world, "dist_backend": cfg["dist_backend"],
        "wrapper": {"ddp": "ddp", "fsdp": "fsdp"}.get(cfg["dist_backend"], "none"),
        "global_batch": int(cfg["train"]["micro_batch"]) * int(cfg["train"]["grad_accum"]) * world,
        "wall_s": wall, "probe_steps": PROBE, "t_probe_s": t_probe,
        "consumed_tokens": total, "consumed_padded_tokens": padded,
        "consumed_tokens_at_probe": at_probe, "consumed_padded_tokens_at_probe": padded_at_probe,
        "consumed_tokens_per_s": total / wall, "consumed_padded_tokens_per_s": padded / wall,
        "steady_consumed_tokens_per_s": (total - at_probe) / (wall - t_probe),
        "samples_per_s": steps * 16 / wall, "ranks": ranks, "gpu_name": gpu_name,
        "peak_mem_alloc_mb": max(r["peak_mem_alloc_mb"] for r in ranks),
        "peak_mem_reserved_mb": max(r["peak_mem_reserved_mb"] for r in ranks),
        "fp16": True, "dtype": "float16", "attn_implementation": "sdpa", "gradient_checkpointing": True,
        "gpu_samples": 2 * world, "gpu_sampler_errors": 0,
    }
    (d / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (d / "step_tokens.jsonl").write_text("".join(json.dumps(r) + "\n" for r in st))
    (d / "train_metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _metrics(s_per_step, steps)))
    (d / "gpu_samples.jsonl").write_text("".join(
        json.dumps({"run_id": run_id, "t_s": float(t), "gpu_idx": g, "util_pct": 90.0, "mem_used_mb": 11000.0,
                    "power_w": 65.0}) + "\n" for t in range(2) for g in range(world)))
    return d
