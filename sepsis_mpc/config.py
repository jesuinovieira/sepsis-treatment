"""Load the per-mode YAML config in configs/data/. Scripts never read YAML directly."""
from __future__ import annotations

from typing import Any

import yaml

from sepsis_mpc import paths

CONFIG_DIR = paths.REPO_ROOT / "configs" / "data"


def load_data_config(mode: paths.Mode) -> dict[str, Any]:
    paths.assert_mode_allowed(mode)
    with (CONFIG_DIR / f"{mode}.yaml").open() as f:
        cfg = yaml.safe_load(f)
    if cfg.get("mode") != mode:
        raise ValueError(f"{mode}.yaml declares mode={cfg.get('mode')!r}")
    return cfg
