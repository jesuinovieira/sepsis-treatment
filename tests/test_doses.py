"""Doses stage aligns with the observations grid; the default variant composes and bins them 5 x 5."""
import numpy as np
import pandas as pd
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import build_db, cohort, doses, observations, schema, variant


@pytest.fixture(scope="module")
def demo_doses():
    if not build_db.db_path("demo").is_file():
        pytest.skip("demo database not built; run scripts/01_build_db.py --data demo")
    cfg = config.load_data_config("demo")
    vcfg = config.load_variant("default")
    coh, _ = cohort.build_cohort("demo", cfg)
    obs = observations.build_observations("demo", coh, cfg)
    dos = doses.build_doses("demo", obs, cfg)
    composed = variant.compose_actions(dos, vcfg["actions"])
    bins = variant.fit_bins(composed, vcfg)
    return variant.apply_bins(composed, bins), dos, obs, bins, cfg


def test_rows_align_with_trajectory_states(demo_doses):
    _, dos, obs, _, _ = demo_doses
    expected = obs.loc[obs[observations.IN_TRAJECTORY], observations.KEY_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(dos[observations.KEY_COLUMNS], expected)


def test_signals_nonnegative_and_present(demo_doses):
    _, dos, _, _, cfg = demo_doses
    for c in doses.signal_columns(cfg):
        assert dos[c].notna().all() and (dos[c] >= 0).all(), c
    assert (dos[schema.VASO_RAW] > 0).any() and (dos["fluid_crystalloid"] > 0).any()
    assert dos[schema.VASO_RAW].max() < 10           # mcg/kg/min; sanity bound
    assert dos[doses.signal_columns(cfg)[1:]].sum(axis=1).max() < 10_000   # mL in one hour


def test_new_signals_present_and_sane(demo_doses):
    _, dos, _, _, cfg = demo_doses
    cols = doses.signal_columns(cfg)
    assert list(dos.columns) == observations.KEY_COLUMNS + cols
    assert cols[0] == schema.VASO_RAW and cols[-1] == doses.ANTIBIOTIC_COLUMN
    assert dos[doses.ANTIBIOTIC_COLUMN].isin([0, 1]).all() and dos[doses.ANTIBIOTIC_COLUMN].mean() > 0.3
    assert (dos["vaso_norepinephrine"] > 0).any() and (dos["vaso_vasopressin"] > 0).any()
    # norepinephrine alone converts one-to-one, so the equivalent dose is at least its rate
    only = dos[(dos["vaso_norepinephrine"] > 0) & (dos[[c for c in doses.vasoactive_columns(cfg) if c != "vaso_norepinephrine"]].sum(axis=1) == 0)]
    assert len(only) > 0 and (only[schema.VASO_RAW] >= only["vaso_norepinephrine"] - 1e-3).all()   # equivalent dose is rounded to 4 decimals


def test_bins_and_action_index(demo_doses):
    ac, _, _, bins, _ = demo_doses
    n_fluid = bins["n_bins"]["fluid"]
    for col, raw, n in ((schema.VASO_BIN, schema.VASO_RAW, schema.N_VASO_BINS),
                        (schema.FLUID_BIN, schema.FLUID_RAW, schema.N_FLUID_BINS)):
        assert ac[col].between(0, n - 1).all()
        assert ((ac[raw] == 0) == (ac[col] == 0)).all(), col
        assert set(ac.loc[ac[raw] > 0, col]) == set(range(1, n)), f"{col}: some non-zero level unused"
    expected = ac[schema.VASO_BIN].astype(int) * n_fluid + ac[schema.FLUID_BIN].astype(int)
    assert (ac[schema.ACTION] == expected).all()
    assert ac[schema.ACTION].between(0, schema.N_ACTIONS - 1).all()


def test_bin_edges_are_increasing_quantiles(demo_doses):
    ac, _, _, bins, _ = demo_doses
    for raw in variant.DOSE_COLUMNS:
        edges = bins["edges"][raw]
        assert len(edges) == schema.N_VASO_BINS - 2
        assert all(a < b for a, b in zip(edges, edges[1:]))
        nonzero = ac.loc[ac[raw] > 0, raw]
        assert nonzero.min() <= edges[0] <= nonzero.max()


def test_apply_bins_is_pure_and_reusable(demo_doses):
    ac, _, _, bins, _ = demo_doses
    again = variant.apply_bins(ac[observations.KEY_COLUMNS + variant.DOSE_COLUMNS], bins)
    assert np.array_equal(again[schema.ACTION].to_numpy(), ac[schema.ACTION].to_numpy())
