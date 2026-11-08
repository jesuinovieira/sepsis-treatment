"""Event clock: steps at prompts, merged by a minimum gap, filled by a maximum gap; dt_hours."""

import copy

import numpy as np
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import observations, schema, tuples, variant


@pytest.fixture(scope="module")
def event(demo):
    vcfg = config.load_variant("event")
    groups = observations.feature_groups(demo.cfg)
    windows = variant.stay_windows(demo.cohort, vcfg["window"])
    steps = variant.make_steps(
        windows,
        vcfg["step"],
        demo.cfg["observations"]["lookback_hours"],
        demo.readings,
        demo.intervals,
        groups,
    )
    return vcfg, windows, steps


def test_event_steps_tile_each_window(event):
    vcfg, windows, steps = event
    inw = steps[steps["in_window"]]
    for stay, g in inw.groupby("stay_id"):
        g = g.sort_values("t_start")
        w = windows.set_index("stay_id").loc[stay]
        assert g["t_start"].iloc[0] == w["t0"] and np.isclose(
            g["t_end"].iloc[-1], w["t1"]
        )
        # contiguous
        assert np.allclose(g["t_end"].to_numpy()[:-1], g["t_start"].to_numpy()[1:])
        dt = (g["t_end"] - g["t_start"]).to_numpy()
        # only the last step may be short
        assert (dt > 0).all() and (
            dt[:-1] >= vcfg["step"]["min_gap_hours"] - 1e-9
        ).all()
        assert (
            dt <= vcfg["step"]["max_gap_hours"] + vcfg["step"]["min_gap_hours"] + 1e-9
        ).all()
    assert inw.groupby("stay_id").size().min() >= 2
    assert (
        steps.loc[~steps["in_window"], "t_end"]
        - steps.loc[~steps["in_window"], "t_start"]
        == 1
    ).all()


def test_prompts_become_steps(event, demo):
    vcfg, windows, steps = event
    inw = steps[steps["in_window"]]
    starts = inw.groupby("stay_id")["t_start"].apply(lambda s: np.sort(s.to_numpy()))
    win = windows.set_index("stay_id")
    gap = vcfg["step"]["min_gap_hours"]
    # every lactate reading inside a window is a step start, or within min_gap of the kept one before it
    lact = demo.readings[
        (demo.readings["feature"] == "lactate")
        & demo.readings["stay_id"].isin(win.index)
    ]
    checked = 0
    for row in lact.itertuples(index=False):
        t0, t1 = win.loc[row.stay_id, ["t0", "t1"]]
        if not (t0 <= row.t_hours < t1):
            continue
        s = starts[row.stay_id]
        prev = s[s <= row.t_hours + 1e-9]
        assert len(prev) and row.t_hours - prev[-1] < gap + 1e-9
        checked += 1
    assert checked > 20
    # every vasopressor segment start inside a window is a step start the same way
    vaso = demo.intervals[
        (demo.intervals["signal"] == "vaso_dose")
        & demo.intervals["stay_id"].isin(win.index)
    ]
    for row in vaso.head(200).itertuples(index=False):
        t0, t1 = win.loc[row.stay_id, ["t0", "t1"]]
        if not (t0 <= row.start_hours < t1):
            continue
        s = starts[row.stay_id]
        prev = s[s <= row.start_hours + 1e-9]
        assert len(prev) and row.start_hours - prev[-1] < gap + 1e-9


def test_bands_only_trigger_outside_them(demo):
    groups = observations.feature_groups(demo.cfg)
    windows = variant.stay_windows(
        demo.cohort, {"start_hours": -6, "end_hours": None, "comfort_care": "keep"}
    )
    base = {
        "kind": "event",
        "triggers": {"bands": {"mbp": [65, None]}},
        "min_gap_hours": 0.0,
    }
    low = variant.make_steps(windows, base, 0, demo.readings, demo.intervals, groups)
    every = variant.make_steps(
        windows,
        {"kind": "event", "triggers": {"readings": ["mbp"]}, "min_gap_hours": 0.0},
        0,
        demo.readings,
        demo.intervals,
        groups,
    )
    assert 0 < low["in_window"].sum() < every["in_window"].sum()
    with pytest.raises(ValueError):
        variant.make_steps(
            windows,
            {"kind": "event", "triggers": {"readings": ["not_a_feature"]}},
            0,
            demo.readings,
            demo.intervals,
            groups,
        )
    with pytest.raises(ValueError):
        variant.make_steps(windows, {"kind": "event"}, 0)


def test_max_gap_inserts_steps_in_quiet_stretches(demo):
    groups = observations.feature_groups(demo.cfg)
    windows = variant.stay_windows(
        demo.cohort, {"start_hours": 0, "end_hours": None, "comfort_care": "keep"}
    )
    quiet = {
        "kind": "event",
        "triggers": {"readings": ["lactate"]},
        "min_gap_hours": 0.0,
    }
    without = variant.make_steps(
        windows, quiet, 0, demo.readings, demo.intervals, groups
    )
    with_gap = variant.make_steps(
        windows, dict(quiet, max_gap_hours=4), 0, demo.readings, demo.intervals, groups
    )
    assert with_gap["in_window"].sum() > without["in_window"].sum()
    inw = with_gap[with_gap["in_window"]]
    # min_gap is 0 here, so the bound is exact
    assert ((inw["t_end"] - inw["t_start"]) <= 4 + 1e-9).all()


def test_event_variant_builds_with_dt_and_recency(demo):
    vcfg = config.load_variant("event")
    b = tuples.build_tuples(demo.cohort, demo.readings, demo.intervals, demo.cfg, vcfg)
    df = b.tuples
    assert df[schema.DT_HOURS].min() > 0 and df[schema.DT_HOURS].nunique() > 10
    assert df[schema.HOUR].dtype.kind == "f" and (df[schema.HOUR] >= -6).all()
    for _, g in df.groupby(schema.STAY_ID):
        assert np.allclose(
            g[schema.HOUR].to_numpy()[1:],
            (g[schema.HOUR] + g[schema.DT_HOURS]).to_numpy()[:-1],
        )
        assert g[schema.DONE].iloc[-1] == 1 and g[schema.DONE].sum() == 1
    ages = [c for c in df.columns if c.endswith(variant.AGE_SUFFIX)]
    assert "lactate_age_hours" in ages and len(ages) == sum(
        1 for c in df.columns if c.endswith(observations.MEASURED_SUFFIX)
    )
    measured = df["lactate_measured"] == 1
    assert (df.loc[measured, "lactate_age_hours"] == 0).all()
    assert (df.loc[~measured, "lactate_age_hours"].dropna() > 0).all()
    assert (
        b.summary["dt_hours"]["max"]
        <= vcfg["step"]["max_gap_hours"] + vcfg["step"]["min_gap_hours"] + 1e-9
    )
    # whole stays at event resolution: more rows than the 72 h hourly default
    assert len(df) > 2080


def test_fixed_clock_has_constant_dt_and_no_ages(demo):
    b = tuples.build_tuples(
        demo.cohort, demo.readings, demo.intervals, demo.cfg, demo.vcfg
    )
    assert (b.tuples[schema.DT_HOURS] == 1.0).all()
    assert not any(c.endswith(variant.AGE_SUFFIX) for c in b.tuples.columns)
    v = copy.deepcopy(demo.vcfg)
    v["state"]["recency"] = True
    with_ages = tuples.build_tuples(
        demo.cohort, demo.readings, demo.intervals, demo.cfg, v
    ).tuples
    assert "heart_rate_age_hours" in with_ages.columns
    assert (
        with_ages.loc[with_ages["heart_rate_measured"] == 1, "heart_rate_age_hours"]
        == 0
    ).all()
