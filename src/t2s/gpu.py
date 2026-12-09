"""GPU samples at about 1 Hz from nvidia-smi, written in ibench's GPU_SAMPLES columns (schema version 1).

ibench is pinned at N5.1 (D-5), so N2.1 polls nvidia-smi itself (D-9); N5.1 replaces this with `ibench.gpu` and
validates the exports against ibench's schemas. An unreadable value ("[N/A]") is kept as null, never guessed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

COLUMNS = ("run_id", "t_s", "gpu_idx", "util_pct", "mem_used_mb", "power_w")  # ibench GPU_SAMPLES
SMI_ARGS = ["--query-gpu=index,utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"]


def smi_args(local_rank: int = 0) -> list[str]:
    """Query only the GPU this process uses: entry `local_rank` of CUDA_VISIBLE_DEVICES, or `local_rank` itself when
    it is unset (N3.1: each rank samples its own GPU; N2.1's call, local rank 0, keeps its meaning). nvidia-smi
    numbers GPUs in PCI bus order, so the notebook sets CUDA_DEVICE_ORDER=PCI_BUS_ID to make the two agree."""
    visible = [d.strip() for d in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if d.strip()]
    dev = visible[int(local_rank)] if int(local_rank) < len(visible) else str(int(local_rank))
    return [f"--id={dev}", *SMI_ARGS]


Reader = Callable[[float], list[dict]]


def _num(text: str) -> float | None:
    try:
        return float(text.strip())
    except ValueError:
        return None


def parse_smi(text: str, t_s: float) -> list[dict]:
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        rows.append({"t_s": t_s, "gpu_idx": int(parts[0]), "util_pct": _num(parts[1]),
                     "mem_used_mb": _num(parts[2]), "power_w": _num(parts[3])})
    return rows


def smi_reader(local_rank: int = 0) -> Reader | None:
    """A reader over nvidia-smi for this rank's GPU, or None without one (CPU)."""
    if shutil.which("nvidia-smi") is None:
        return None

    def read(t_s: float) -> list[dict]:
        out = subprocess.run(["nvidia-smi", *smi_args(local_rank)], capture_output=True, text=True, check=True, timeout=10)
        return parse_smi(out.stdout, t_s)

    return read


class Sampler:
    """Calls the reader every interval_s on a daemon thread. A failing read is skipped, never fatal."""

    def __init__(self, reader: Reader | None, interval_s: float = 1.0, clock: Callable[[], float] = time.monotonic):
        self.reader, self.interval_s, self.clock = reader, interval_s, clock
        self.rows: list[dict] = []
        self.errors = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="t2s-gpu", daemon=True)

    def _loop(self) -> None:
        t0 = self.clock()
        while not self._stop.is_set():
            try:
                self.rows.extend(self.reader(self.clock() - t0))
            except Exception:  # noqa: BLE001 - a flaky sampler must not end a training run
                self.errors += 1
            self._stop.wait(self.interval_s)

    def start(self) -> Sampler:
        if self.reader is not None:
            self._thread.start()
        return self

    def stop(self) -> list[dict]:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        return self.rows

    def write(self, path: Path, run_id: str) -> int:
        """Append the rows to a JSONL file in ibench's column order; returns how many were written."""
        return write_rows(path, self.rows, run_id)


def write_rows(path: Path, rows: list[dict], run_id: str) -> int:
    """Append sample rows (one rank's, or every rank's gathered to rank 0) in ibench's column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps({"run_id": run_id, **{k: r[k] for k in COLUMNS[1:]}}) + "\n")
    return len(rows)
