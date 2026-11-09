"""Facts stage: every valid reading and every interval record, at native resolution."""

import numpy as np
import pandas as pd

from sepsis_mpc.data import facts


def test_readings_shape_and_coverage(demo):
    rd, cfg, coh = demo.readings, demo.cfg, demo.cohort
    assert list(rd.columns) == facts.READING_COLUMNS
    assert rd["value"].notna().all()
    expected = {
        name
        for cols in facts.feature_groups(cfg).values()
        for name in cols
        if not name.endswith(facts.MIN_SUFFIX)
    }
    expected -= set(facts.INTERVAL_FEATURES) | set(facts.STATIC_FEATURES)
    assert set(rd["feature"]) <= expected
    # d_dimer, methemoglobin, ggt never on the demo
    assert len(expected - set(rd["feature"])) <= 3
    assert set(rd["stay_id"]) <= set(coh["stay_id"])
    # many readings per ICU hour across ~100 features
    icu_hours = (
        (coh["icu_outtime"] - coh["icu_intime"]).dt.total_seconds() / 3600
    ).sum()
    assert len(rd) > 10 * icu_hours


def test_readings_span_and_time_since_onset(demo):
    rd, cfg, coh = demo.readings, demo.cfg, demo.cohort
    lookback = pd.Timedelta(hours=cfg["observations"]["lookback_hours"])
    m = rd.merge(
        coh[["stay_id", "onset_time", "icu_intime", "icu_outtime"]], on="stay_id"
    )
    assert (m["charttime"] >= m["icu_intime"] - lookback).all()
    assert (m["charttime"] <= m["icu_outtime"] + pd.Timedelta(hours=1)).all()
    expected = (m["charttime"] - m["onset_time"]).dt.total_seconds() / 3600
    assert np.allclose(m["t_hours"], expected)
    # before onset, and beyond the old window
    assert (rd["t_hours"] < 0).any() and (rd["t_hours"] > 48).any()


def test_readings_respect_plausible_ranges(demo):
    rd, ranges = demo.readings, demo.cfg["observations"]["plausible_ranges"]
    for feature, (lo, hi) in ranges.items():
        if feature in (facts.URINE_COLUMN, facts.WEIGHT_SIGNAL, "height"):
            continue  # checked on the hourly value, not per reading
        v = rd.loc[rd["feature"] == feature, "value"]
        assert v.between(lo, hi).all(), feature


def test_intervals_shape_and_signals(demo):
    iv, cfg = demo.intervals, demo.cfg
    assert list(iv.columns) == facts.INTERVAL_COLUMNS
    assert (iv["endtime"] >= iv["starttime"]).all()
    assert iv["value"].notna().all()
    assert set(iv["kind"]) == {"rate", "amount", "flag", "value"}
    expected = {
        "vaso_dose",
        *(f"vaso_{a}" for a in cfg["doses"]["vasoactive_agents"]),
        *cfg["doses"]["fluids"]["signals"],
        facts.ANTIBIOTIC_SIGNAL,
        *facts.VENT_SIGNALS,
        facts.WEIGHT_SIGNAL,
    }
    assert set(iv["signal"]) <= expected
    assert {
        "vaso_dose",
        "fluid_crystalloid",
        facts.ANTIBIOTIC_SIGNAL,
        "vent_invasive",
        "weight",
    } <= set(iv["signal"])
    assert (iv.loc[iv["kind"] == "amount", "value"] > 0).all()
    assert (iv.loc[iv["kind"] == "flag", "value"] == 1).all()
    assert np.allclose(
        iv["end_hours"] - iv["start_hours"],
        (iv["endtime"] - iv["starttime"]).dt.total_seconds() / 3600,
    )


def test_labs_drawn_before_admission_are_kept(demo):
    """Emergency-department labs carry no hadm_id; the subject_id join keeps them. On the
    demo about half the stays have such draws, all inside the 48 h lookback."""
    rd, coh, cfg = demo.readings, demo.cohort, demo.cfg
    lab_groups = {
        g
        for g, spec in cfg["observations"]["groups"].items()
        if facts.POINT_SOURCES[spec.get("source", g)][1] == "subject_id"
    }
    labs = rd[rd["group"].isin(lab_groups)].merge(
        coh[["stay_id", "icu_intime"]], on="stay_id"
    )
    before = labs[labs["charttime"] < labs["icu_intime"]]
    assert before["stay_id"].nunique() >= 10
    assert {"creatinine", "lactate", "wbc"} <= set(before["feature"])
    # the subject_id join cannot duplicate a reading only while the cohort has one stay
    # per subject
    assert coh["subject_id"].is_unique


def test_antibiotics_started_before_icu_are_kept(demo):
    """Orders begun in the ED or on the ward have no stay_id in mimic-code's table; the
    hadm_id join keeps them. On the demo several run on into the ICU stay."""
    iv, coh = demo.intervals, demo.cohort
    abx = iv[iv["signal"] == facts.ANTIBIOTIC_SIGNAL].merge(
        coh[["stay_id", "icu_intime"]], on="stay_id"
    )
    before = abx[abx["starttime"] < abx["icu_intime"]]
    assert len(before) > 0
    assert (before["endtime"] > before["icu_intime"]).any()
    # the hadm_id join cannot duplicate an order only while the cohort has one
    # ICU stay per admission (two drugs ordered at the same times are two rows)
    assert coh["hadm_id"].is_unique
