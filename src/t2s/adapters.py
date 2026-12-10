"""N5.1: the earlier nodes' adapters, found under /kaggle/input and checked before anything uses them.

The adapters are weights and never go into git. On Kaggle they reach the N5.1 notebook as the earlier kernels' saved
output attached as input data (or a private dataset of the same zips; spec.md OD-5). `fetch` looks under the search
folder for each candidate's adapter, by its path inside its node's zip (`run-a/adapter/` in n21_adapters.zip, and so
on) or already unpacked (the N2.1 and N3.1 kernels saved the folders next to the zip: each copy is checked, zips
first, and the first with the committed sha256 is kept), takes only adapter_model.safetensors, adapter_config.json and README.md, and keeps an
adapter only when the sha256 of its adapter_model.safetensors is its committed train summary's and adapter_config.json
names the base model, the rank and the target modules of the run's config. Zips are read under land.py's member
rules (no links, no encrypted or oversize members, no duplicates); only the three exact member names are read, and
their destination names are t2s's own, so nothing in a zip chooses where a file is written. Links in the search
folder are not followed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import zipfile
from pathlib import Path

FILES = ("adapter_model.safetensors", "adapter_config.json", "README.md")
REQUIRED = ("adapter_model.safetensors", "adapter_config.json")
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_DEPTH = 8


class AdapterError(RuntimeError):
    """The adapters cannot be fetched as asked (an earlier session's folder is in the way, or a summary is wrong)."""


def specs(cfg: dict, train_cfg: dict, root: Path) -> dict[str, dict]:
    """What each candidate's adapter must be: its zip, its folder inside the zip, the sha256 from its committed train
    summary, and the model, rank and targets of the run's config."""
    out = {}
    model = train_cfg["model"]["name"]
    for lab, c in cfg["gate"]["candidates"].items():
        p = Path(c["summary"])
        s = json.loads((p if p.is_absolute() else Path(root) / p).read_text())
        sha = s.get("adapter_sha256")
        if s.get("model") not in (None, model) or not (isinstance(sha, str) and len(sha) == 64):
            raise AdapterError(f"{lab}: the summary {c['summary']} is not a {model} run with an adapter sha256 "
                               f"(model {s.get('model')!r}, sha256 {sha!r})")
        out[lab] = {"zip": c["zip"], "inner": f"{lab}/adapter", "sha256": sha, "model": model,
                    "r": int(train_cfg["lora"]["r"]), "targets": list(train_cfg["lora"]["target_modules"]),
                    "node": c["node"], "summary": c["summary"]}
    return out


def _walk(search: Path):
    """(dirpath, dirnames, filenames) under search, links never followed, at most MAX_DEPTH deep."""
    base = len(Path(search).parts)
    for dirpath, dirnames, filenames in os.walk(search, followlinks=False):
        if len(Path(dirpath).parts) - base >= MAX_DEPTH:
            dirnames[:] = []
        dirnames.sort()  # os.walk does not descend into a linked folder when followlinks is False
        yield dirpath, dirnames, sorted(filenames)


def _sources(search: Path, spec: dict) -> list[tuple[str, Path]]:
    found = []
    for dirpath, _dirs, files in _walk(search):
        d = Path(dirpath)
        if spec["zip"] in files and not os.path.islink(d / spec["zip"]):
            found.append(("zip", d / spec["zip"]))
        if d.as_posix().endswith("/" + spec["inner"]) and "adapter_model.safetensors" in files:
            found.append(("dir", d))
    return found


def _member_problems(zf: zipfile.ZipFile, inner: str) -> tuple[list[str], dict[str, zipfile.ZipInfo]]:
    problems, members, seen = [], {}, {}
    for info in zf.infolist():
        key = info.filename.casefold()
        if key in seen:
            if info.filename.startswith(inner + "/"):
                problems.append(f"{info.filename!r}: duplicate member")
            continue
        seen[key] = info
        name = info.filename
        if not name.startswith(inner + "/") or name.rstrip("/").split("/")[-1] not in FILES:
            continue
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            problems.append(f"{name!r}: is a symlink")
        elif stat.S_IFMT(mode) not in (0, stat.S_IFREG):
            problems.append(f"{name!r}: is not a regular file")
        elif info.flag_bits & 0x1:
            problems.append(f"{name!r}: is encrypted")
        elif info.file_size > MAX_FILE_BYTES:
            problems.append(f"{name!r}: {info.file_size} bytes, larger than the {MAX_FILE_BYTES}-byte limit")
        elif name == f"{inner}/{name.split('/')[-1]}":
            members[name.split("/")[-1]] = info
    return problems, members


def _copy_out(kind: str, src: Path, spec: dict, dest: Path) -> list[str]:
    """Write the adapter's files into dest; the problems if it cannot."""
    dest.mkdir(parents=True)
    if kind == "dir":
        for f in FILES:
            p = src / f
            if p.is_file() and not p.is_symlink():
                if p.stat().st_size > MAX_FILE_BYTES:
                    return [f"{p}: {p.stat().st_size} bytes, larger than the {MAX_FILE_BYTES}-byte limit"]
                shutil.copyfile(p, dest / f)
        return [f"missing {f} in {src}" for f in REQUIRED if not (dest / f).is_file()]
    try:
        with zipfile.ZipFile(src) as zf:
            problems, members = _member_problems(zf, spec["inner"])
            if problems:
                return problems
            for f in REQUIRED:
                if f not in members:
                    problems.append(f"missing {spec['inner']}/{f} in {src.name}")
            if problems:
                return problems
            for f, info in members.items():
                with zf.open(info) as r, open(dest / f, "xb") as w:
                    shutil.copyfileobj(r, w)
    except (zipfile.BadZipFile, OSError) as exc:
        return [f"{src.name} is not a readable zip ({type(exc).__name__}: {exc})"]
    return []


def _config_problems(d: Path, spec: dict) -> list[str]:
    try:
        c = json.loads((d / "adapter_config.json").read_text())
    except (OSError, ValueError) as exc:
        return [f"adapter_config.json is not readable JSON ({type(exc).__name__})"]
    p = []
    if c.get("base_model_name_or_path") != spec["model"]:
        p.append(f"adapter_config.json base model {c.get('base_model_name_or_path')!r} is not {spec['model']!r}")
    if c.get("r") != spec["r"]:
        p.append(f"adapter_config.json rank {c.get('r')!r} is not the run's {spec['r']}")
    if sorted(c.get("target_modules") or []) != sorted(spec["targets"]):
        p.append(f"adapter_config.json target modules {c.get('target_modules')!r} are not the run's {spec['targets']}")
    return p


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(spec_by_label: dict[str, dict], search: Path, out: Path) -> dict:
    """Find, copy and check every adapter; the report (adapters.json). Only adapters that pass every check stay in
    `out`; `ok` is true only when all of them did."""
    search, out = Path(search), Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise AdapterError(f"{out} exists and is not empty: an earlier session's adapters are never written over")
    out.mkdir(parents=True, exist_ok=True)
    problems, adapters = [], {}
    for lab, spec in spec_by_label.items():
        # The earlier kernels saved their adapter folders next to the zip, so one adapter can be found more than
        # once: each copy is checked, zips first, and the first with the committed sha256 is kept.
        found = sorted(_sources(search, spec), key=lambda kp: (kp[0] != "zip", str(kp[1])))
        if not found:
            problems.append(f"{lab}: not found under {search} (neither {spec['zip']} nor {spec['inner']}/)")
            continue
        dest = out / lab
        kept, tried = None, []
        for kind, src in found:
            p = _copy_out(kind, src, spec, dest)
            if not p:
                got = _sha256(dest / "adapter_model.safetensors")
                if got != spec["sha256"]:
                    p.append(f"adapter_model.safetensors sha256 {got} is not the committed {spec['sha256']}")
                p += _config_problems(dest, spec)
            if not p:
                kept = (kind, src, got)
                break
            tried += [f"{lab}: {x} ({src})" for x in p]
            shutil.rmtree(dest, ignore_errors=True)
        if kept is None:
            problems += tried
            continue
        kind, src, got = kept
        adapters[lab] = {"sha256": got, "expected_sha256": spec["sha256"], "source": str(src), "kind": kind,
                         "bytes": (dest / "adapter_model.safetensors").stat().st_size, "node": spec.get("node"),
                         "also_found": [str(p) for _, p in found if p != src]}
    return {"ok": not problems and len(adapters) == len(spec_by_label), "problems": problems, "adapters": adapters,
            "search": str(search)}
