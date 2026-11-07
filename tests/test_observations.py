"""Observations stage runs on the demo and produces a contiguous hourly grid of raw readings."""
import numpy as np
import pandas as pd
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import build_db, cohort, observations


@pytest.fixture(scope="module")
def demo_observations():
    if not build_db.db_path("demo").is_file():
        pytest.skip("demo database not built; run scripts/01_build_db.py --data demo")
    cfg = config.load_data_config("demo")
    coh, _ = cohort.build_cohort("demo", cfg)
    return observations.build_observations("demo", coh, cfg), coh, cfg


def test_one_row_per_stay_hour(demo_observations):
    df, coh, _ = demo_observations
    assert not df.duplicated(["stay_id", "hour"]).any()
    assert set(df["stay_id"]) <= set(coh["stay_id"])
    assert df.loc[df[observations.IN_TRAJECTORY], "hour"].between(0, 71).all()


def test_hours_contiguous_and_within_trajectory(demo_observations):
    df, coh, _ = demo_observations
    hour = pd.Timedelta(hours=1)
    bounds = coh.set_index("stay_id")
    for stay, g in df[df[observations.IN_TRAJECTORY]].groupby("stay_id"):
        h = g["hour"].to_numpy()
        assert (np.diff(h) == 1).all()
        assert g["hour_start"].min() >= bounds.loc[stay, "trajectory_start"] - hour
        assert g["hour_start"].max() < min(bounds.loc[stay, "window_end"], bounds.loc[stay, "icu_outtime"])


def test_lookback_rows_precede_the_trajectory(demo_observations):
    df, _, cfg = demo_observations
    lookback = cfg["observations"]["lookback_hours"]
    for _, g in df.groupby("stay_id"):
        first = g.loc[g[observations.IN_TRAJECTORY], "hour"].min()
        before = g.loc[~g[observations.IN_TRAJECTORY], "hour"]
        assert (before < first).all() and len(before) <= lookback
        assert (np.diff(g["hour"].to_numpy()) == 1).all()


def test_observations_are_raw(demo_observations):
    df, _, cfg = demo_observations
    assert not any(c.endswith(observations.MEASURED_SUFFIX) for c in df.columns)
    for group, cols in cfg["observations"]["features"].items():
        for c in cols:
            assert df[c].notna().any(), f"{c} never measured on demo"
    assert df["lactate"].isna().any()   # labs are sparse; nothing is carried forward here


def test_feature_groups_cover_every_observation_column(demo_observations):
    df, _, cfg = demo_observations
    groups = observations.feature_groups(cfg)
    listed = [c for cols in groups.values() for c in cols]
    assert len(listed) == len(set(listed))
    assert set(listed) == set(df.columns) - set(observations.KEY_COLUMNS) - {observations.IN_TRAJECTORY}


def test_static_and_ranges(demo_observations):
    df, _, _ = demo_observations
    df = df[df[observations.IN_TRAJECTORY]]
    assert (df["age"] >= 18).all()
    assert df["female"].isin([0, 1]).all()
    assert df["vent_invasive"].isin([0, 1]).all()
    assert df["heart_rate"].dropna().between(0, 300).all()
    assert df["sofa_24hours"].dropna().between(0, 24).all()
    assert df["weight"].notna().mean() > 0.9
