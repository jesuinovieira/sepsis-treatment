"""Cohort stage runs on the demo and its output satisfies the invariants later stages rely on."""
import pandas as pd
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import build_db, cohort


@pytest.fixture(scope="module")
def demo_cohort(demo):
    return demo.cohort, demo.cohort_summary, demo.cfg


def test_runs_and_nonempty(demo_cohort):
    df, summary, _ = demo_cohort
    assert len(df) > 0
    assert list(df.columns) == cohort.COHORT_COLUMNS
    assert summary["n_stays"] == len(df)


def test_one_stay_per_subject(demo_cohort):
    df, _, _ = demo_cohort
    assert df["stay_id"].is_unique
    assert df["subject_id"].is_unique


def test_filters_hold(demo_cohort):
    df, _, cfg = demo_cohort
    c = cfg["cohort"]
    assert (df["age"] >= 18).all()
    tol = pd.Timedelta(hours=c["onset_max_hours_before_icu"])
    assert (df["onset_time"] >= df["icu_intime"] - tol).all()
    assert (df["onset_time"] <= df["icu_outtime"]).all()
    assert df["died_in_hospital"].isin([0, 1]).all()
    assert (df["icu_outtime"] > df["icu_intime"]).all()
    assert df["charlson"].notna().all() and df["cmo_time"].notna().any()


def test_counts_monotone(demo_cohort):
    _, summary, _ = demo_cohort
    counts = list(summary["counts_after_each_filter"].values())
    assert all(a >= b for a, b in zip(counts, counts[1:]))


def test_summary_has_no_patient_rows(demo_cohort):
    _, summary, _ = demo_cohort
    for v in summary.values():
        assert not isinstance(v, list), "summary must hold aggregates only"
