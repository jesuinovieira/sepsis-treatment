"""Variant stage: window, clock, state summaries and carry-forward, actions, bins."""

import copy
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from sepsis import config
from sepsis.data import facts
from sepsis.mdp import schema, variant


@pytest.fixture(scope="module")
def demo_build(demo):
    """The default variant's pieces, built once: windows, steps, state, actions."""
    cfg, vcfg = demo.cfg, demo.vcfg
    windows = variant.stay_windows(demo.cohort, vcfg["window"])
    steps = variant.make_steps(
        windows, vcfg["step"], cfg["observations"]["lookback_hours"]
    )
    state = variant.summarise_state(demo.readings, steps, cfg, vcfg)
    actions = variant.summarise_actions(
        demo.intervals, steps[steps["in_window"]], vcfg["actions"]
    )
    return windows, steps, state, actions


# --- window ---------------------------------------------------------------------------


def test_default_window_is_the_72h_window_inside_the_stay(demo):
    coh, vcfg = demo.cohort, demo.vcfg
    win = variant.stay_windows(coh, vcfg["window"])
    assert (
        win["t0"].between(-24, 47).all()
        and (win["t1"] <= 48).all()
        and (win["t1"] > win["t0"]).all()
    )
    m = win.merge(coh, on="stay_id")
    icu_in = (m["icu_intime"] - m["onset_time"]).dt.total_seconds() / 3600
    assert (m["t0"] >= np.ceil(icu_in) - 1e-9).all()
    assert len(win) <= len(coh)  # comfort-care exclusion


def test_whole_stay_window_and_comfort_care_rules(demo):
    coh = demo.cohort
    whole = variant.stay_windows(
        coh, {"start_hours": None, "end_hours": None, "comfort_care": "keep"}
    )
    assert len(whole) == len(coh)
    m = whole.merge(coh, on="stay_id")
    icu_out = (m["icu_outtime"] - m["onset_time"]).dt.total_seconds() / 3600
    assert np.allclose(m["t1"], icu_out) and (m["t1"] - m["t0"] > 48).any()
    excl = variant.stay_windows(
        coh, {"start_hours": None, "end_hours": None, "comfort_care": "exclude"}
    )
    trunc = variant.stay_windows(
        coh, {"start_hours": None, "end_hours": None, "comfort_care": "truncate"}
    )
    n_cmo = int(coh["cmo_time"].notna().sum())
    assert n_cmo > 0 and len(excl) == len(coh) - n_cmo and len(trunc) == len(coh)
    assert (trunc.set_index("stay_id")["t1"] <= whole.set_index("stay_id")["t1"]).all()
    with pytest.raises(ValueError):
        variant.stay_windows(coh, {"comfort_care": "ignore"})


# --- clock ----------------------------------------------------------------------------


def test_fixed_hourly_steps_are_contiguous_with_lookback(demo_build, demo):
    windows, steps, _, _ = demo_build
    lookback = demo.cfg["observations"]["lookback_hours"]
    assert list(steps.columns) == variant.STEP_COLUMNS
    for stay, g in steps.groupby("stay_id"):
        g = g.sort_values("t_start")
        assert (g["t_end"] - g["t_start"] == 1).all()
        assert (np.diff(g["t_start"]) == 1).all()
        assert int((~g["in_window"]).sum()) == lookback
        assert (
            list(g.loc[g["in_window"], "k"])[0] == 0
            and (g.loc[~g["in_window"], "k"] < 0).all()
        )
        w = windows.set_index("stay_id").loc[stay]
        assert (
            g.loc[g["in_window"], "t_start"].min() == w["t0"]
            and g["t_start"].max() < w["t1"]
        )


def test_four_hour_steps_align_to_onset(demo_build):
    windows, _, _, _ = demo_build
    steps = variant.make_steps(
        windows, {"kind": "fixed", "hours": 4, "align_to_onset": True}, 48
    )
    inw = steps[steps["in_window"]]
    # every step ends on the 4 h grid
    assert (inw["t_end"] % 4 == 0).all()
    # short first steps
    assert (inw["t_end"] - inw["t_start"] <= 4).all() and (
        inw["t_end"] - inw["t_start"] < 4
    ).any()
    free = variant.make_steps(
        windows, {"kind": "fixed", "hours": 4, "align_to_onset": False}, 48
    )
    first = free[free["in_window"]].groupby("stay_id")["t_start"].min()
    assert first.equals(windows.set_index("stay_id")["t0"].reindex(first.index))
    with pytest.raises(ValueError):
        variant.make_steps(windows, {"kind": "event", "hours": 1}, 48)


# --- state ----------------------------------------------------------------------------


def test_state_flags_caps_and_seeding(demo_build, demo):
    _, steps, state, _ = demo_build
    cfg, vcfg = demo.cfg, demo.vcfg
    assert (state["t_end"] - state["t_start"] == 1).all()
    draft = set(vcfg["state"]["features"])
    for group, cols in facts.feature_groups(cfg).items():
        if group not in vcfg["state"]["carry_forward_hours"]:
            continue
        for c in [c for c in cols if not c.endswith(facts.MIN_SUFFIX)]:
            flag = state[c + facts.MEASURED_SUFFIX]
            assert flag.isin([0, 1]).all()
            assert state.loc[flag == 1, c].notna().all(), c
            assert flag.sum() > 0 or c not in draft, f"{c} never measured on demo"
    cap = vcfg["state"]["carry_forward_hours"]["vitals"]
    # after `cap` unmeasured hours the value is NaN again
    for _, g in state.groupby("stay_id"):
        run = 0
        for measured, value in zip(
            g["heart_rate_measured"], g["heart_rate"], strict=True
        ):
            run = 0 if measured else run + 1
            if run > cap:
                assert np.isnan(value)
    # lookback steps seed the first in-window rows
    unseeded = variant.summarise_state(
        demo.readings, steps[steps["in_window"]], cfg, vcfg
    )
    cols = [
        c
        for c in state.columns
        if c not in ("stay_id", "k", "t_start", "t_end")
        and not c.endswith(facts.MEASURED_SUFFIX)
    ]
    assert state[cols].notna().sum().sum() > unseeded[cols].notna().sum().sum()


def test_summary_rule_override_changes_values(demo_build, demo):
    windows, _, _, _ = demo_build
    cfg = demo.cfg
    steps = variant.make_steps(
        windows, {"kind": "fixed", "hours": 4}, cfg["observations"]["lookback_hours"]
    )
    v = copy.deepcopy(demo.vcfg)
    # the whole 4 h step, so several readings per step
    v["state"]["aggregate"] = "mean"
    base = variant.summarise_state(demo.readings, steps, cfg, v)
    # instead of the mode config worst-in-step rule
    v["state"]["summary"] = {"gcs": "mean"}
    other = variant.summarise_state(demo.readings, steps, cfg, v)
    a, b = base["gcs"].fillna(-1), other["gcs"].fillna(-1)
    # mean >= min
    assert len(a) == len(b) and not np.allclose(a, b) and (b >= a - 1e-9).all()


def test_state_aggregate_over_multi_hour_steps(demo_build, demo):
    windows, _, _, _ = demo_build
    cfg, vcfg = demo.cfg, demo.vcfg
    steps = variant.make_steps(
        windows, {"kind": "fixed", "hours": 4}, cfg["observations"]["lookback_hours"]
    )
    out = {}
    for rule in variant.STATE_AGGREGATES:
        v = copy.deepcopy(vcfg)
        v["state"]["aggregate"] = rule
        out[rule] = variant.summarise_state(demo.readings, steps, cfg, v)
    f, m, last = out["first"], out["mean"], out["last"]
    assert len(f) == len(m) == len(last)
    assert not np.allclose(f["heart_rate"].fillna(-1), m["heart_rate"].fillna(-1))
    assert not np.allclose(f["heart_rate"].fillna(-1), last["heart_rate"].fillna(-1))
    # flags cover the whole step whatever the rule
    assert f["lactate_measured"].equals(m["lactate_measured"])
    with pytest.raises(ValueError):
        v = copy.deepcopy(vcfg)
        v["state"]["aggregate"] = "median"
        variant.summarise_state(demo.readings, steps, cfg, v)


def test_four_hour_flags_mean_measured_anywhere_in_step(demo_build, demo):
    windows, _, hourly, _ = demo_build
    cfg = demo.cfg
    steps = variant.make_steps(
        windows, {"kind": "fixed", "hours": 4}, cfg["observations"]["lookback_hours"]
    )
    agg = variant.summarise_state(demo.readings, steps, cfg, demo.vcfg)
    expected = (
        hourly.assign(step=np.floor(hourly["t_start"] / 4))
        .groupby(["stay_id", "step"])["lactate_measured"]
        .max()
    )
    got = agg.assign(step=np.floor(agg["t_start"] / 4)).set_index(["stay_id", "step"])[
        "lactate_measured"
    ]
    assert (
        got.sort_index().equals(expected.sort_index().astype(got.dtype))
        and got.sum() > 0
    )


def test_select_features_subset_and_unknown(demo_build, demo):
    _, _, state, _ = demo_build
    full = variant.context_and_static(demo.intervals, demo.cohort, state)
    sub = variant.select_features(full, ["lactate", "heart_rate", "age"], flags=True)
    assert list(sub.columns) == [
        "stay_id",
        "k",
        "t_start",
        "t_end",
        "heart_rate",
        "heart_rate_measured",
        "lactate",
        "lactate_measured",
        "age",
    ]  # file order
    assert variant.select_features(full, None, True) is full
    assert full[["age", "female", "vent_invasive", "charlson"]].notna().all().all()
    with pytest.raises(ValueError):
        variant.select_features(full, ["heart_rate", "not_a_feature"], True)


# --- actions --------------------------------------------------------------------------


def test_actions_compose_sources_and_validate(demo_build, demo):
    """The values themselves are checked against the interval records in test_tuples."""
    _, steps, _, actions = demo_build
    vcfg = demo.vcfg
    assert (actions[[schema.VASO_RAW, schema.FLUID_RAW]] >= 0).all().all()
    assert (actions[schema.FLUID_RAW] > 0).any() and (
        actions[schema.VASO_RAW] > 0
    ).any()
    with_blood = copy.deepcopy(vcfg["actions"])
    with_blood["fluid"]["source"].append("fluid_blood")
    more = variant.summarise_actions(
        demo.intervals, steps[steps["in_window"]], with_blood
    )
    assert more[schema.FLUID_RAW].sum() > actions[schema.FLUID_RAW].sum()
    with pytest.raises(ValueError):
        variant.summarise_actions(
            demo.intervals,
            steps,
            {
                "vaso": {"source": ["nope"], "aggregate": "max"},
                "fluid": vcfg["actions"]["fluid"],
            },
        )
    with pytest.raises(ValueError):
        bad = copy.deepcopy(vcfg["actions"])
        bad["vaso"]["aggregate"] = "min"
        variant.summarise_actions(demo.intervals, steps, bad)
    with pytest.raises(ValueError):
        bad = copy.deepcopy(vcfg["actions"])
        bad["fluid"]["aggregate"] = "max"  # silently ignored before 2026-11-09
        variant.summarise_actions(demo.intervals, steps, bad)


def test_fluid_rate_is_volume_per_hour_of_step(demo_build, demo):
    _, steps, _, actions = demo_build
    as_rate = copy.deepcopy(demo.vcfg["actions"])
    as_rate["fluid"]["aggregate"] = "rate"
    rate = variant.summarise_actions(demo.intervals, steps[steps["in_window"]], as_rate)
    dt = (rate["t_end"] - rate["t_start"]).to_numpy()
    assert np.allclose(rate[schema.FLUID_RAW] * dt, actions[schema.FLUID_RAW])
    assert np.allclose(rate[schema.VASO_RAW], actions[schema.VASO_RAW])


def test_steady_drip_is_step_length_invariant_as_rate():
    """One 100 mL/h infusion over 10 h, cut into steps of 0.25, 1, 2.75 and 6 h."""
    iv = pd.DataFrame(
        {
            "stay_id": [1],
            "signal": ["fluid_crystalloid"],
            "kind": ["amount"],
            "start_hours": [0.0],
            "end_hours": [10.0],
            "value": [1000.0],
        }
    )
    edges = [0.0, 0.25, 1.25, 4.0, 10.0]
    steps = pd.DataFrame(
        {
            "stay_id": 1,
            "k": range(4),
            "t_start": edges[:-1],
            "t_end": edges[1:],
        }
    )
    acfg = {
        "vaso": {"source": ["vaso_dose"], "aggregate": "max"},
        "fluid": {"source": ["fluid_crystalloid"], "aggregate": "rate"},
    }
    iv = pd.concat(
        [
            iv,
            pd.DataFrame(
                {
                    "stay_id": [1],
                    "signal": ["vaso_dose"],
                    "kind": ["rate"],
                    "start_hours": [0.0],
                    "end_hours": [10.0],
                    "value": [0.1],
                }
            ),
        ]
    )
    out = variant.summarise_actions(iv, steps, acfg)
    assert np.allclose(out[schema.FLUID_RAW], 100.0)
    acfg["fluid"]["aggregate"] = "sum"
    out = variant.summarise_actions(iv, steps, acfg)
    assert np.allclose(out[schema.FLUID_RAW], [25.0, 100.0, 275.0, 600.0])


def test_four_hour_actions_sum_and_max_the_hourly_ones(demo_build, demo):
    windows, _, _, hourly = demo_build
    steps = variant.make_steps(windows, {"kind": "fixed", "hours": 4}, 0)
    four = variant.summarise_actions(demo.intervals, steps, demo.vcfg["actions"])
    expected = (
        hourly.assign(step=np.floor(hourly["t_start"] / 4))
        .groupby(["stay_id", "step"])
        .agg(fluid=(schema.FLUID_RAW, "sum"), vaso=(schema.VASO_RAW, "max"))
    )
    got = (
        four.assign(step=np.floor(four["t_start"] / 4))
        .set_index(["stay_id", "step"])
        .reindex(expected.index)
    )
    assert np.allclose(got[schema.FLUID_RAW], expected["fluid"]) and np.allclose(
        got[schema.VASO_RAW], expected["vaso"]
    )


# --- bins -----------------------------------------------------------------------------


def test_bins_and_action_index(demo_build, demo):
    _, _, _, actions = demo_build
    bins = variant.fit_bins(actions, demo.vcfg)
    ac = variant.apply_bins(actions, bins)
    n_fluid = bins["n_bins"]["fluid"]
    for col, raw, n in (
        (schema.VASO_BIN, schema.VASO_RAW, schema.N_VASO_BINS),
        (schema.FLUID_BIN, schema.FLUID_RAW, schema.N_FLUID_BINS),
    ):
        assert ac[col].between(0, n - 1).all()
        assert ((ac[raw] == 0) == (ac[col] == 0)).all(), col
        assert set(ac.loc[ac[raw] > 0, col]) == set(range(1, n)), (
            f"{col}: some non-zero level unused"
        )
        edges = bins["edges"][raw]
        assert len(edges) == n - 2 and all(a < b for a, b in pairwise(edges))
    expected = ac[schema.VASO_BIN].astype(int) * n_fluid + ac[schema.FLUID_BIN].astype(
        int
    )
    assert (ac[schema.ACTION] == expected).all() and ac[schema.ACTION].between(
        0, schema.N_ACTIONS - 1
    ).all()
    # a value sitting on an edge stays in the lower bin even if it moves by float noise
    on_edge = actions.copy()
    on_edge[schema.FLUID_RAW] = bins["edges"][schema.FLUID_RAW][1] * (1 + 1e-15)
    assert (variant.apply_bins(on_edge, bins)[schema.FLUID_BIN] == 2).all()
    again = variant.apply_bins(ac[[schema.VASO_RAW, schema.FLUID_RAW]], bins)
    assert np.array_equal(again[schema.ACTION].to_numpy(), ac[schema.ACTION].to_numpy())


def test_load_variant_and_hash():
    vcfg = config.load_variant("default")
    assert vcfg["name"] == "default" and vcfg["step"] == {
        "kind": "fixed",
        "hours": 1,
        "align_to_onset": True,
    }
    h = config.variant_hash(vcfg)
    assert len(h) == 12 and h == config.variant_hash(config.load_variant("default"))
    changed = copy.deepcopy(vcfg)
    changed["step"]["hours"] = 4
    assert config.variant_hash(changed) != h
    with pytest.raises(FileNotFoundError):
        config.load_variant("no_such_variant")
