"""Shared fixtures: the demo pipeline built once per test session, in memory."""

from types import SimpleNamespace

import pytest

from sepsis_mpc import config
from sepsis_mpc.data import build_db, cohort, doses, facts, observations


@pytest.fixture(scope="session")
def demo():
    """Everything the shared layer produces on the demo, plus the default variant config."""
    if not build_db.db_path("demo").is_file():
        pytest.skip("demo database not built; run scripts/01_build_db.py --data demo")
    cfg = config.load_data_config("demo")
    vcfg = config.load_variant("default")
    coh, cohort_summary = cohort.build_cohort("demo", cfg)
    readings = facts.build_readings("demo", coh, cfg)
    intervals = facts.build_intervals("demo", coh, cfg)
    obs = observations.build_observations(coh, readings, intervals, cfg)
    dos = doses.build_doses(obs, intervals, cfg)
    return SimpleNamespace(
        cfg=cfg,
        vcfg=vcfg,
        cohort=coh,
        cohort_summary=cohort_summary,
        readings=readings,
        intervals=intervals,
        obs=obs,
        doses=dos,
    )
