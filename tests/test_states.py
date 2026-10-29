"""States stage runs on the demo and produces a contiguous hourly grid with sane features."""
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
    assert df["hour"].between(0, 71).all()


def test_hours_contiguous_and_within_trajectory(demo_states):
    df, coh, _ = demo_states
    hour = pd.Timedelta(hours=1)
    bounds = coh.set_index("stay_id")
    for stay, g in df.groupby("stay_id"):
        h = g["hour"].to_numpy()
        assert (np.diff(h) == 1).all()
        assert g["hour_start"].min() >= bounds.loc[stay, "trajectory_start"] - hour
        assert g["hour_start"].max() < min(bounds.loc[stay, "window_end"], bounds.loc[stay, "icu_outtime"])


def test_measured_flags(demo_states):
    df, _, cfg = demo_states
    for group, cols in cfg["states"]["features"].items():
        for c in cols:
            flag = df[c + states.MEASURED_SUFFIX]
            assert flag.isin([0, 1]).all()
            assert df.loc[flag == 1, c].notna().all(), c
            assert flag.sum() > 0, f"{c} never measured on demo"


def test_carry_forward_limit(demo_states):
    df, _, cfg = demo_states
    limit = cfg["states"]["locf_hours"]["vitals"]
    # After `limit` consecutive unmeasured hours the value must be NaN again.
    for _, g in df.groupby("stay_id"):
        run = 0
        for measured, value in zip(g["heart_rate_measured"], g["heart_rate"]):
            run = 0 if measured else run + 1
            if run > limit:
                assert np.isnan(value)


def test_static_and_ranges(demo_states):
    df, _, _ = demo_states
    assert (df["age"] >= 18).all()
    assert df["female"].isin([0, 1]).all()
    assert df["vent_invasive"].isin([0, 1]).all()
    assert df["heart_rate"].dropna().between(0, 300).all()
    assert df["sofa_24hours"].dropna().between(0, 24).all()
    assert df["weight"].notna().mean() > 0.9
