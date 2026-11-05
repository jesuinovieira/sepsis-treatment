"""Cohort stage runs on the demo and its output satisfies the invariants later stages rely on."""
import pandas as pd
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import build_db, cohort


@pytest.fixture(scope="module")
def demo_cohort():
    if not build_db.db_path("demo").is_file():
        pytest.skip("demo database not built; run scripts/01_build_db.py --data demo")
    cfg = config.load_data_config("demo")
    df, summary = cohort.build_cohort("demo", cfg)
    return df, summary, cfg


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
    assert ((df["window_end"] - df["window_start"]) == pd.Timedelta(hours=c["window_hours"])).all()
    assert (df["onset_time"] - df["window_start"] == pd.Timedelta(hours=c["window_hours_before_onset"])).all()
    assert df["died_in_hospital"].isin([0, 1]).all()
    assert (df["trajectory_start"] >= df["window_start"]).all()
    if c["clip_trajectory_start_to_icu"]:
        assert (df["trajectory_start"] >= df["icu_intime"]).all()
        assert (df["trajectory_start"] == df[["window_start", "icu_intime"]].max(axis=1)).all()


def test_counts_monotone(demo_cohort):
    _, summary, _ = demo_cohort
    counts = list(summary["counts_after_each_filter"].values())
    assert all(a >= b for a, b in zip(counts, counts[1:]))


def test_summary_has_no_patient_rows(demo_cohort):
    _, summary, _ = demo_cohort
    for v in summary.values():
        assert not isinstance(v, list), "summary must hold aggregates only"
