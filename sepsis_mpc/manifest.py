"""Provenance manifests: what a build was made from, so any result traces back to it.

Three levels, each pointing at the one before:

* ``processed/manifest.json``, written when the shared layer is built
  (``03_build_hourly.py``): every raw file's SHA-256, checked against PhysioNet's
  ``SHA256SUMS.txt`` when the download has one; the mimic-code commit; the shared-layer
  config hash; and the rows and SHA-256 of every output file.
* ``processed/variants/<name>/manifest.json``, written with a variant
  (``04_build_variant.py``): the variant hash, the ``data_hash`` of the shared layer it
  was built from, and the rows and SHA-256 of its output files.
* ``outputs/<mode>/runs/<date>-<name>-<id>/manifest.json``, written by ``start_run``
  when a model is trained or evaluated: repo commit, ``uv.lock`` hash, seed, the
  variant and ``data_hash`` it used, and its config hash. ``finish_run`` adds
  ``metrics.json``; ``collect_results`` turns every run into one table.

``data_hash`` identifies a shared layer by content: raw checksums, mimic-code commit,
config hash and output hashes. The build time and the repo commit are recorded beside
it but left out of it, so rebuilding identical data from a later commit keeps the hash.
Manifests hold file names, sizes, hashes and row counts only, never patient data.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml

from sepsis_mpc import config, paths

MANIFEST_FILE = "manifest.json"
SHA256SUMS_FILE = "SHA256SUMS.txt"  # shipped with PhysioNet downloads
MIMIC_CODE_DIR = paths.REPO_ROOT / "third_party" / "mimic-code"
# Not hashed: the database is large and its bytes change from build to build; it is
# fully determined by the raw files and the mimic-code commit, both recorded.
SKIP_OUTPUTS = {"mimic.duckdb", "mimic.duckdb.wal", MANIFEST_FILE}
RUN_CONFIG_FILE = "config.yaml"
METRICS_FILE = "metrics.json"
RESULTS_FILE = "results.csv"
_RUN_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")


def short_hash(obj: Any) -> str:
    """12-character SHA-256 of a JSON-serialisable object, key order ignored."""
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_state(repo: Path = paths.REPO_ROOT) -> dict[str, Any] | None:
    """Commit and whether tracked files differ from it; ``None`` outside a git checkout."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "dirty": bool(status.strip())}


def inventory(
    folder: Path, skip: set[str] | frozenset[str] = frozenset()
) -> list[dict[str, Any]]:
    """Every file under ``folder`` (recursively, sorted): relative path, bytes, SHA-256,
    and rows for Parquet files. Subfolders listed in ``skip`` by name are left out."""
    out = []
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        rel = f.relative_to(folder)
        if f.name in skip or any(part in skip for part in rel.parts[:-1]):
            continue
        entry: dict[str, Any] = {
            "path": rel.as_posix(),
            "bytes": f.stat().st_size,
            "sha256": sha256_file(f),
        }
        if f.suffix == ".parquet":
            entry["rows"] = pq.ParquetFile(f).metadata.num_rows
        out.append(entry)
    return out


def check_sha256sums(
    folder: Path, files: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Compare ``files`` (from ``inventory``) with PhysioNet's ``SHA256SUMS.txt`` in
    ``folder``. ``None`` when the download has no such file."""
    sums_file = folder / SHA256SUMS_FILE
    if not sums_file.is_file():
        return None
    expected = {}
    for line in sums_file.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.strip().lstrip("*").removeprefix("./")] = digest.lower()
    have = {f["path"]: f["sha256"] for f in files}
    listed = [n for n in expected if n != SHA256SUMS_FILE]
    return {
        "listed": len(listed),
        "matched": sum(have.get(n) == expected[n] for n in listed),
        "mismatched": sorted(n for n in listed if n in have and have[n] != expected[n]),
        "not_downloaded": sum(n not in have for n in listed),
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: UP017 (3.10 support)


def data_manifest(mode: paths.Mode, cfg: dict[str, Any]) -> dict[str, Any]:
    """Manifest of the shared layer for ``mode`` as it is on disk now."""
    raw = paths.raw_dir(mode)
    raw_files = inventory(raw)
    outputs = inventory(paths.processed_dir(mode), skip=SKIP_OUTPUTS | {"variants"})
    mimic_code = git_state(MIMIC_CODE_DIR)
    identity = {
        "raw_files": [(f["path"], f["sha256"]) for f in raw_files],
        "mimic_code_commit": mimic_code and mimic_code["commit"],
        "data_config_hash": short_hash(cfg),
        "outputs": [(f["path"], f["sha256"]) for f in outputs],
    }
    return {
        "level": "data",
        "mode": mode,
        "data_hash": short_hash(identity),
        "built_at": _now(),
        "repo": git_state(),
        "mimic_code": mimic_code,
        "data_config_hash": identity["data_config_hash"],
        "source": cfg.get("source"),
        "raw": {
            "files": raw_files,
            "sha256sums_check": check_sha256sums(raw, raw_files),
        },
        "outputs": outputs,
    }


def write_data_manifest(mode: paths.Mode, cfg: dict[str, Any]) -> tuple[Path, str]:
    """Write the shared layer's manifest; returns its path and the ``data_hash``."""
    m = data_manifest(mode, cfg)
    out = paths.processed_dir(mode) / MANIFEST_FILE
    out.write_text(json.dumps(m, indent=2) + "\n")
    return out, m["data_hash"]


def read_data_manifest(mode: paths.Mode) -> dict[str, Any] | None:
    f = paths.processed_dir(mode) / MANIFEST_FILE
    return json.loads(f.read_text()) if f.is_file() else None


def write_variant_manifest(mode: paths.Mode, vcfg: dict[str, Any]) -> Path:
    """Manifest of a built variant folder, pointing at the shared layer's manifest."""
    folder = paths.variant_dir(mode, vcfg["name"])
    data = read_data_manifest(mode)
    manifest = {
        "level": "variant",
        "mode": mode,
        "variant": vcfg["name"],
        "variant_hash": config.variant_hash(vcfg),
        "data_hash": data
        and data["data_hash"],  # None: shared layer built before manifests
        "built_at": _now(),
        "repo": git_state(),
        "outputs": inventory(folder, skip={MANIFEST_FILE}),
    }
    out = folder / MANIFEST_FILE
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    return out


# --- runs -----------------------------------------------------------------------------


def start_run(
    mode: paths.Mode,
    name: str,
    cfg: dict[str, Any],
    variant: str | None = None,
    seed: int | None = None,
) -> Path:
    """Create ``outputs/<mode>/runs/<date>-<name>-<id>/`` with the run's config and
    manifest, and return the folder. Save checkpoints and figures inside it, then call
    ``finish_run``. ``variant`` names the dataset the run trains or evaluates on."""
    if not _RUN_NAME.fullmatch(name):
        raise ValueError(
            f"run name must be lowercase letters, digits and dashes: {name!r}"
        )
    now = datetime.now(timezone.utc)  # noqa: UP017 (3.10 support)
    run_id = f"{now:%Y-%m-%d}-{name}-{uuid.uuid4().hex[:6]}"
    folder = paths.outputs_dir(mode, "runs", run_id)
    folder.mkdir(parents=True)
    vm = None
    if variant is not None:
        f = paths.variant_dir(mode, variant) / MANIFEST_FILE
        if not f.is_file():
            raise FileNotFoundError(
                f"variant {variant!r} has no manifest; build it with 04_build_variant.py"
            )
        vm = json.loads(f.read_text())
    lock = paths.REPO_ROOT / "uv.lock"
    manifest = {
        "level": "run",
        "mode": mode,
        "run": run_id,
        "name": name,
        "seed": seed,
        "started_at": now.isoformat(timespec="seconds"),
        "repo": git_state(),
        "uv_lock_sha256": sha256_file(lock) if lock.is_file() else None,
        "variant": variant,
        "variant_hash": vm and vm["variant_hash"],
        "data_hash": vm and vm["data_hash"],
        "config_hash": short_hash(cfg),
    }
    (folder / RUN_CONFIG_FILE).write_text(yaml.safe_dump(cfg, sort_keys=False))
    (folder / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def finish_run(folder: Path, metrics: dict[str, float]) -> Path:
    """Write the run's final metrics (aggregates only, never per-patient values)."""
    out = folder / METRICS_FILE
    out.write_text(json.dumps(metrics, indent=2) + "\n")
    return out


def collect_results(mode: paths.Mode) -> pd.DataFrame:
    """One row per run: its manifest fields and its metrics (NaN when unfinished)."""
    rows = []
    for f in sorted(paths.outputs_dir(mode, "runs").glob(f"*/{MANIFEST_FILE}")):
        m = json.loads(f.read_text())
        repo = m.pop("repo") or {}
        row = {**m, "commit": repo.get("commit"), "dirty": repo.get("dirty")}
        metrics = f.parent / METRICS_FILE
        if metrics.is_file():
            row.update(json.loads(metrics.read_text()))
        rows.append(row)
    return pd.DataFrame(rows)
