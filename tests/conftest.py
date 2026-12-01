"""Shared test setup: JAX on the CPU, a fresh simulator cache per test, and the demo
pipeline built once per test session, in memory.

The folders mirror `sepsis/` (`tests/sim/test_binning.py` tests `sepsis/sim/binning.py`);
`tests/scripts/` smoke-tests the entry points."""

import os
from types import SimpleNamespace

import jax
import pytest

from sepsis import config
from sepsis.data import build_db, cohort, facts

# Tests need no GPU. With the `gpu` extra installed, JAX crashes on a node without one
# unless told to use the CPU; set JAX_PLATFORMS yourself to override.
if "JAX_PLATFORMS" not in os.environ:
    os.environ["JAX_PLATFORMS"] = "cpu"  # subprocesses, e.g. the 01_run.py smoke test
    jax.config.update("jax_platforms", "cpu")  # this process: jax is already imported


@pytest.fixture(autouse=True)
def tmp_sim_cache(tmp_path, monkeypatch):
    """Simulated data goes to a fresh cache per test, never to the shared one."""
    monkeypatch.setenv("SEPSIS_SIM_CACHE", str(tmp_path / "cache"))


@pytest.fixture(scope="session")
def demo():
    """Everything the shared layer produces on the demo, plus the default variant config."""
    if not build_db.db_path("demo").is_file():
        pytest.skip(
            "demo database not built; run scripts/mimic/01_build_db.py --data demo"
        )
    cfg = config.load_data_config("demo")
    vcfg = config.load_variant("default")
    coh, cohort_summary = cohort.build_cohort("demo", cfg)
    readings = facts.build_readings("demo", coh, cfg)
    intervals = facts.build_intervals("demo", coh, cfg)
    return SimpleNamespace(
        cfg=cfg,
        vcfg=vcfg,
        cohort=coh,
        cohort_summary=cohort_summary,
        readings=readings,
        intervals=intervals,
    )
