"""Load the per-mode data config (``configs/data/``) and variant configs
(``configs/variants/``). Scripts never read YAML directly."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import yaml

from sepsis_mpc import paths

CONFIG_DIR = paths.REPO_ROOT / "configs" / "data"
VARIANT_DIR = paths.REPO_ROOT / "configs" / "variants"


def load_data_config(mode: paths.Mode) -> dict[str, Any]:
    """The shared layer for ``mode``: cohort, hourly observations, dose signals, split."""
    paths.assert_mode_allowed(mode)
    with (CONFIG_DIR / f"{mode}.yaml").open() as f:
        cfg = yaml.safe_load(f)
    if cfg.get("mode") != mode:
        raise ValueError(f"{mode}.yaml declares mode={cfg.get('mode')!r}")
    return cfg


def load_variant(name: str) -> dict[str, Any]:
    """A variant: how the shared hourly files become one learning problem. ``name`` is
    the file stem under ``configs/variants/`` and must match the ``name`` key inside."""
    path = VARIANT_DIR / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no variant {name!r}; expected {path}")
    with path.open() as f:
        vcfg = yaml.safe_load(f)
    if vcfg.get("name") != name:
        raise ValueError(f"{path.name} declares name={vcfg.get('name')!r}")
    return vcfg


def variant_hash(vcfg: dict[str, Any]) -> str:
    """Short stable hash of a variant config, written next to its outputs so a result
    can always be traced to the exact dataset it was computed on."""
    blob = json.dumps(vcfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
