"""Observations stage runs on the demo and produces a contiguous hourly grid of raw readings."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import build_db, observations


@pytest.fixture(scope="module")
def demo_observations(demo):
    return demo.obs, demo.cohort, demo.cfg


def test_one_row_per_stay_hour(demo_observations):
    df, coh, _ = demo_observations
    assert not df.duplicated(["stay_id", "hour"]).any()
    assert set(df["stay_id"]) <= set(coh["stay_id"])
    hours = df.loc[df[observations.IN_TRAJECTORY], "hour"]
    # sepsis can start after admission; stays run past the old window
    assert hours.min() < 0 and hours.max() > 48


def test_hours_contiguous_and_within_trajectory(demo_observations):
    df, coh, _ = demo_observations
    hour = pd.Timedelta(hours=1)
    bounds = coh.set_index("stay_id")
    for stay, g in df[df[observations.IN_TRAJECTORY]].groupby("stay_id"):
        h = g["hour"].to_numpy()
        assert (np.diff(h) == 1).all()
        assert g["hour_start"].min() >= bounds.loc[stay, "icu_intime"] - hour
        assert g["hour_start"].max() < bounds.loc[stay, "icu_outtime"]
        assert (
            (g["hour_start"] - bounds.loc[stay, "onset_time"]) / hour == g["hour"]
        ).all()


def test_lookback_rows_precede_the_trajectory(demo_observations):
    df, _, cfg = demo_observations
    lookback = cfg["observations"]["lookback_hours"]
    for _, g in df.groupby("stay_id"):
        first = g.loc[g[observations.IN_TRAJECTORY], "hour"].min()
        before = g.loc[~g[observations.IN_TRAJECTORY], "hour"]
        assert (before < first).all() and len(before) <= lookback
        assert (np.diff(g["hour"].to_numpy()) == 1).all()


def test_observations_are_raw_and_the_draft_features_present(demo_observations):
    df, _, _ = demo_observations
    assert not any(c.endswith(observations.MEASURED_SUFFIX) for c in df.columns)
    for c in config.load_variant("default")["state"]["features"]:
        assert df[c].notna().any(), f"{c} never measured on demo"
    # labs are sparse; nothing is carried forward here
    assert df["lactate"].isna().any()


def test_feature_groups_cover_every_observation_column(demo_observations):
    df, _, cfg = demo_observations
    groups = observations.feature_groups(cfg)
    listed = [c for cols in groups.values() for c in cols]
    assert len(listed) == len(set(listed))
    assert listed == [
        c
        for c in df.columns
        if c not in observations.KEY_COLUMNS + [observations.IN_TRAJECTORY]
    ]
    assert len(listed) > 90
    # whole stays, not the 72 h window
    assert df[observations.IN_TRAJECTORY].sum() > 2 * 2080


def test_renamed_columns_and_minima(demo_observations):
    df, _, cfg = demo_observations
    assert (
        "glucose_bedside" in df.columns
        and "fio2_set" in df.columns
        and "fio2" in df.columns
    )
    for c in cfg["observations"]["groups"]["vitals"]["minima"]:
        both = df[[c, c + observations.MIN_SUFFIX]].dropna()
        assert (
            len(both) > 0
            and (both[c + observations.MIN_SUFFIX] <= both[c] + 1e-9).all()
        ), c
        assert (both[c + observations.MIN_SUFFIX] < both[c]).any(), (
            f"{c}: minimum never below the mean"
        )


def test_plausible_ranges_hold(demo_observations):
    df, _, cfg = demo_observations
    ranges = cfg["observations"]["plausible_ranges"]
    unknown = set(ranges) - set(df.columns)
    assert not unknown, f"ranges for columns that do not exist: {sorted(unknown)}"
    for c, (lo, hi) in ranges.items():
        assert df[c].dropna().between(lo, hi).all(), c


def test_hourly_rules_last_and_min(demo_observations):
    """`last` keeps the hour's latest reading, `min` its lowest: checked against the database."""
    df, coh, cfg = demo_observations
    grid = df.merge(coh[["stay_id", "hadm_id"]], on="stay_id")[
        ["stay_id", "hadm_id", "hour", "hour_start"]
    ]
    con = duckdb.connect(str(build_db.db_path("demo")), read_only=True)
    try:
        con.register("grid", grid)
        lo, hi = cfg["observations"]["plausible_ranges"]["sodium"]
        last = con.execute(f"""
            WITH r AS (
                SELECT g.stay_id, g.hour, t.charttime, t.sodium,
                       max(t.charttime) OVER (PARTITION BY g.stay_id, g.hour) AS ct
                FROM grid g JOIN mimiciv_derived.chemistry t
                  ON t.hadm_id = g.hadm_id AND t.charttime >= g.hour_start AND t.charttime < g.hour_start + INTERVAL '1' HOUR
                WHERE t.sodium BETWEEN {lo} AND {hi})
            SELECT stay_id, hour, avg(sodium) FILTER (WHERE charttime = ct) AS v, count(sodium) AS n
            FROM r GROUP BY stay_id, hour""").df()
        gmin = con.execute("""
            SELECT g.stay_id, g.hour, min(t.gcs) AS v, count(t.gcs) AS n
            FROM grid g JOIN mimiciv_derived.gcs t
              ON t.stay_id = g.stay_id AND t.charttime >= g.hour_start AND t.charttime < g.hour_start + INTERVAL '1' HOUR
            GROUP BY g.stay_id, g.hour""").df()
    finally:
        con.close()
    for expected, col in ((last, "sodium"), (gmin, "gcs")):
        m = df.merge(expected, on=["stay_id", "hour"])
        assert len(m) > 0 and np.allclose(m[col], m["v"])
        assert (m["n"] > 1).any(), (
            f"{col}: no hour with two readings on the demo, rule not exercised"
        )


def test_static_and_ranges(demo_observations):
    df, _, _ = demo_observations
    df = df[df[observations.IN_TRAJECTORY]]
    assert (df["age"] >= 18).all()
    assert df["female"].isin([0, 1]).all()
    assert (
        df["vent_invasive"].isin([0, 1]).all()
        and df["vent_noninvasive"].isin([0, 1]).all()
    )
    assert df["heart_rate"].dropna().between(0, 300).all()
    assert df["sofa_24hours"].dropna().between(0, 24).all()
    assert df["weight"].notna().mean() > 0.9
    assert df["charlson"].notna().all() and df["height"].notna().any()
