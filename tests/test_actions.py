"""Actions stage aligns with the states grid; the default variant composes and bins doses 5 x 5."""
import numpy as np
import pandas as pd
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import actions, build_db, cohort, schema, states, variant


@pytest.fixture(scope="module")
def demo_actions():
    if not build_db.db_path("demo").is_file():
        pytest.skip("demo database not built; run scripts/01_build_db.py --data demo")
    cfg = config.load_data_config("demo")
    vcfg = config.load_variant("default")
    coh, _ = cohort.build_cohort("demo", cfg)
    st = states.build_states("demo", coh, cfg)
    ac = actions.build_actions("demo", st, cfg)
    composed = variant.compose_actions(ac, vcfg["actions"])
    bins = actions.fit_bins(composed, vcfg)
    return actions.apply_bins(composed, bins), ac, st, bins, cfg


def test_rows_align_with_trajectory_states(demo_actions):
    _, ac, st, _, _ = demo_actions
    expected = st.loc[st[states.IN_TRAJECTORY], states.KEY_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(ac[states.KEY_COLUMNS], expected)


def test_signals_nonnegative_and_present(demo_actions):
    _, ac, _, _, cfg = demo_actions
    for c in actions.signal_columns(cfg):
        assert ac[c].notna().all() and (ac[c] >= 0).all(), c
    assert (ac[schema.VASO_RAW] > 0).any() and (ac["fluid_crystalloid"] > 0).any()
    assert ac[schema.VASO_RAW].max() < 10            # mcg/kg/min; sanity bound
    assert ac[actions.signal_columns(cfg)[1:]].sum(axis=1).max() < 10_000   # mL in one hour


def test_bins_and_action_index(demo_actions):
    ac, _, _, bins, _ = demo_actions
    n_fluid = bins["n_bins"]["fluid"]
    for col, raw, n in ((schema.VASO_BIN, schema.VASO_RAW, schema.N_VASO_BINS),
                        (schema.FLUID_BIN, schema.FLUID_RAW, schema.N_FLUID_BINS)):
        assert ac[col].between(0, n - 1).all()
        assert ((ac[raw] == 0) == (ac[col] == 0)).all(), col
        assert set(ac.loc[ac[raw] > 0, col]) == set(range(1, n)), f"{col}: some non-zero level unused"
    expected = ac[schema.VASO_BIN].astype(int) * n_fluid + ac[schema.FLUID_BIN].astype(int)
    assert (ac[schema.ACTION] == expected).all()
    assert ac[schema.ACTION].between(0, schema.N_ACTIONS - 1).all()


def test_bin_edges_are_increasing_quantiles(demo_actions):
    ac, _, _, bins, _ = demo_actions
    for raw in actions.DOSE_COLUMNS:
        edges = bins["edges"][raw]
        assert len(edges) == schema.N_VASO_BINS - 2
        assert all(a < b for a, b in zip(edges, edges[1:]))
        nonzero = ac.loc[ac[raw] > 0, raw]
        assert nonzero.min() <= edges[0] <= nonzero.max()


def test_apply_bins_is_pure_and_reusable(demo_actions):
    ac, _, _, bins, _ = demo_actions
    again = actions.apply_bins(ac[states.KEY_COLUMNS + actions.DOSE_COLUMNS], bins)
    assert np.array_equal(again[schema.ACTION].to_numpy(), ac[schema.ACTION].to_numpy())
