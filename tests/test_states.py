"""States stage runs on the demo and produces a contiguous hourly grid of raw observations."""
import numpy as np
import pandas as pd
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import build_db, cohort, states


@pytest.fixture(scope="module")
def demo_states():
    if not build_db.db_path("demo").is_file():
        pytest.skip("demo database not built; run scripts/01_build_db.py --data demo")
    cfg = config.load_data_config("demo")
    coh, _ = cohort.build_cohort("demo", cfg)
    return states.build_states("demo", coh, cfg), coh, cfg


def test_one_row_per_stay_hour(demo_states):
    df, coh, _ = demo_states
    assert not df.duplicated(["stay_id", "hour"]).any()
    assert set(df["stay_id"]) <= set(coh["stay_id"])
    assert df.loc[df[states.IN_TRAJECTORY], "hour"].between(0, 71).all()


def test_hours_contiguous_and_within_trajectory(demo_states):
    df, coh, _ = demo_states
    hour = pd.Timedelta(hours=1)
    bounds = coh.set_index("stay_id")
    for stay, g in df[df[states.IN_TRAJECTORY]].groupby("stay_id"):
        h = g["hour"].to_numpy()
        assert (np.diff(h) == 1).all()
        assert g["hour_start"].min() >= bounds.loc[stay, "trajectory_start"] - hour
        assert g["hour_start"].max() < min(bounds.loc[stay, "window_end"], bounds.loc[stay, "icu_outtime"])


def test_lookback_rows_precede_the_trajectory(demo_states):
    df, _, cfg = demo_states
    lookback = cfg["states"]["lookback_hours"]
    for _, g in df.groupby("stay_id"):
        first = g.loc[g[states.IN_TRAJECTORY], "hour"].min()
        before = g.loc[~g[states.IN_TRAJECTORY], "hour"]
        assert (before < first).all() and len(before) <= lookback
        assert (np.diff(g["hour"].to_numpy()) == 1).all()


def test_observations_are_raw(demo_states):
    df, _, cfg = demo_states
    assert not any(c.endswith(states.MEASURED_SUFFIX) for c in df.columns)
    for group, cols in cfg["states"]["features"].items():
        for c in cols:
            assert df[c].notna().any(), f"{c} never measured on demo"
    assert df["lactate"].isna().any()   # labs are sparse; nothing is carried forward here


def test_feature_groups_cover_every_observation_column(demo_states):
    df, _, cfg = demo_states
    groups = states.feature_groups(cfg)
    listed = [c for cols in groups.values() for c in cols]
    assert len(listed) == len(set(listed))
    assert set(listed) == set(df.columns) - set(states.KEY_COLUMNS) - {states.IN_TRAJECTORY}


def test_static_and_ranges(demo_states):
    df, _, _ = demo_states
    df = df[df[states.IN_TRAJECTORY]]
    assert (df["age"] >= 18).all()
    assert df["female"].isin([0, 1]).all()
    assert df["vent_invasive"].isin([0, 1]).all()
    assert df["heart_rate"].dropna().between(0, 300).all()
    assert df["sofa_24hours"].dropna().between(0, 24).all()
    assert df["weight"].notna().mean() > 0.9
