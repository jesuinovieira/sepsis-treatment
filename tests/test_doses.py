"""Doses stage: the hourly view of the interval facts, aligned with the observations grid."""

import numpy as np
import pandas as pd

from sepsis_mpc.data import doses, facts, observations, schema


def test_rows_align_with_trajectory_hours(demo):
    dos, obs = demo.doses, demo.obs
    expected = obs.loc[
        obs[observations.IN_TRAJECTORY], observations.KEY_COLUMNS
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(dos[observations.KEY_COLUMNS], expected)


def test_signals_present_and_sane(demo):
    dos, cfg = demo.doses, demo.cfg
    cols = doses.signal_columns(cfg)
    assert list(dos.columns) == observations.KEY_COLUMNS + cols
    assert cols[0] == schema.VASO_RAW and cols[-1] == doses.ANTIBIOTIC_COLUMN
    for c in cols:
        assert dos[c].notna().all() and (dos[c] >= 0).all(), c
    assert (dos[schema.VASO_RAW] > 0).any() and (dos["fluid_crystalloid"] > 0).any()
    assert (
        dos[doses.ANTIBIOTIC_COLUMN].isin([0, 1]).all()
        and dos[doses.ANTIBIOTIC_COLUMN].mean() > 0.3
    )
    assert dos[schema.VASO_RAW].max() < 10  # mcg/kg/min; sanity bound
    # mL in one hour
    assert dos[[c for c in cols if c.startswith("fluid_")]].sum(axis=1).max() < 10_000
    # norepinephrine alone converts one-to-one, so the equivalent dose is at least its rate
    others = [c for c in doses.vasoactive_columns(cfg) if c != "vaso_norepinephrine"]
    only = dos[(dos["vaso_norepinephrine"] > 0) & (dos[others].sum(axis=1) == 0)]
    assert (
        len(only) > 0
        and (only[schema.VASO_RAW] >= only["vaso_norepinephrine"] - 1e-3).all()
    )


def test_hourly_fluid_is_the_prorated_sum_of_intervals(demo):
    """One hour's crystalloid volume equals the overlap-weighted sum of its interval records."""
    dos, iv = demo.doses, demo.intervals
    rec = iv[iv["signal"] == "fluid_crystalloid"]
    hour = pd.Timedelta(hours=1)
    sample = dos[dos["fluid_crystalloid"] > 0].head(50)
    for row in sample.itertuples(index=False):
        r = rec[
            (rec["stay_id"] == row.stay_id)
            & (rec["starttime"] < row.hour_start + hour)
            & (rec["endtime"] > row.hour_start)
        ]
        overlap = (
            np.minimum(r["endtime"], row.hour_start + hour)
            - np.maximum(r["starttime"], row.hour_start)
        ).dt.total_seconds()
        duration = np.maximum((r["endtime"] - r["starttime"]).dt.total_seconds(), 1)
        assert np.isclose(
            (r["value"] * overlap / duration).sum(), row.fluid_crystalloid
        )
    assert facts.ANTIBIOTIC_SIGNAL in set(iv["signal"])
