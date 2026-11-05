"""Tuples stage: split, aggregation, rewards, bins and imputation on the demo."""
import copy

import numpy as np
import pandas as pd
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import actions, build_db, cohort, schema, states, tuples


@pytest.fixture(scope="module")
def demo_inputs():
    if not build_db.db_path("demo").is_file():
        pytest.skip("demo database not built; run scripts/01_build_db.py --data demo")
    cfg = config.load_data_config("demo")
    coh, _ = cohort.build_cohort("demo", cfg)
    st = states.build_states("demo", coh, cfg)
    ac = actions.build_actions("demo", st, cfg)
    return coh, st, ac, cfg


@pytest.fixture(scope="module")
def demo_tuples(demo_inputs):
    coh, st, ac, cfg = demo_inputs
    return tuples.build_tuples(coh, st, ac, cfg)


def test_columns_follow_schema(demo_tuples):
    df, _, _, _ = demo_tuples
    assert list(df.columns[:12]) == [
        schema.SUBJECT_ID, schema.STAY_ID, schema.HOUR, schema.ACTION, schema.VASO_BIN, schema.FLUID_BIN,
        schema.VASO_RAW, schema.FLUID_RAW, schema.REWARD, schema.DONE, schema.DIED_IN_HOSPITAL, schema.SPLIT]
    assert "hour_start" not in df.columns
    assert len(schema.state_columns(df.columns)) > 40


def test_step_one_is_identity_with_states(demo_tuples, demo_inputs):
    df, _, _, _ = demo_tuples
    _, st, ac, _ = demo_inputs
    assert len(df) == len(st)
    merged = df.merge(ac, on=[schema.STAY_ID, schema.HOUR], suffixes=("", "_h"))
    assert np.allclose(merged[schema.FLUID_RAW], merged[schema.FLUID_RAW + "_h"])


def test_split_is_per_subject_and_stable(demo_tuples, demo_inputs):
    df, _, _, summary = demo_tuples
    coh, _, _, cfg = demo_inputs
    assert df[schema.SPLIT].isin(tuples.SPLITS).all()
    assert (df.groupby(schema.SUBJECT_ID)[schema.SPLIT].nunique() == 1).all()
    assert summary["split_sources"]["fallback"] == len(coh)   # demo config has released_lists: null
    a = tuples.fallback_split(coh["subject_id"], cfg["split"]["fallback"])
    b = tuples.fallback_split(coh["subject_id"].iloc[:10], cfg["split"]["fallback"])
    assert (a.iloc[:10].values == b.values).all()


def _write_released_lists(folder, train, val, test):
    import json
    for split, ids in (("train", train), ("val", val), ("test", test)):
        names = [f"/stay_{s}_{h}.json" for s, h in ids]
        (folder / tuples.RELEASED_LIST_FILES[split]).write_text(json.dumps(names))


def test_read_released_split_from_release_lists(tmp_path):
    _write_released_lists(tmp_path, train=[(10, 100), (10, 101), (11, 110)], val=[(12, 120)],
                          test=[(13, 130), (11, 111)])   # subject 11 is in train and test
    lookup = tuples.read_released_split(tmp_path)
    assert lookup.to_dict() == {10: "train", 11: "train", 12: "val", 13: "test"}
    assert lookup.index.is_unique and lookup.index.dtype.kind == "i"


def test_read_released_split_rejects_missing_or_malformed(tmp_path):
    with pytest.raises(FileNotFoundError):
        tuples.read_released_split(tmp_path)
    _write_released_lists(tmp_path, train=[(1, 1)], val=[], test=[])
    (tmp_path / "val_paths.json").write_text('["/not_a_stay.json"]')
    with pytest.raises(ValueError):
        tuples.read_released_split(tmp_path)


def test_assign_split_uses_released_lists_then_fallback(demo_inputs, tmp_path):
    coh, _, _, cfg = demo_inputs
    ids = coh["subject_id"].drop_duplicates().tolist()
    _write_released_lists(tmp_path, train=[(ids[0], 1)], val=[(ids[1], 2)], test=[(ids[2], 3)])
    cfg2 = copy.deepcopy(cfg)
    cfg2["split"]["released_lists"] = str(tmp_path)
    split, sources = tuples.assign_split(coh, cfg2)
    by_subject = split.groupby(coh["subject_id"]).first()
    assert (by_subject[ids[0]], by_subject[ids[1]], by_subject[ids[2]]) == ("train", "val", "test")
    assert sources == {"released": 3, "fallback": len(coh) - 3}


def test_rewards_and_done_on_last_row_only(demo_tuples):
    df, _, _, _ = demo_tuples
    for _, g in df.groupby(schema.STAY_ID, sort=False):
        assert (np.diff(g[schema.HOUR].to_numpy()) > 0).all()
        assert g[schema.DONE].sum() == 1 and g[schema.DONE].iloc[-1] == 1
        assert (g[schema.REWARD].iloc[:-1] == 0).all()
        expected = -1.0 if g[schema.DIED_IN_HOSPITAL].iloc[-1] else 1.0
        assert g[schema.REWARD].iloc[-1] == expected


def test_bins_fitted_on_train_and_consistent(demo_tuples):
    df, bins, _, _ = demo_tuples
    assert bins["fitted_on"] == "train"
    assert bins["n_rows"] == (df[schema.SPLIT] == "train").sum()
    again = actions.apply_bins(df, bins)
    assert (again[schema.ACTION] == df[schema.ACTION]).all()
    assert df[schema.ACTION].between(0, schema.N_ACTIONS - 1).all()


def test_imputation_fills_state_columns(demo_tuples):
    df, _, medians, summary = demo_tuples
    assert medians and summary["nan_state_cells"] == 0
    assert not df[schema.state_columns(df.columns)].isna().any().any()
    assert set(medians) <= set(schema.state_columns(df.columns))


def test_four_hour_steps_aggregate(demo_inputs):
    coh, st, ac, cfg = demo_inputs
    cfg4 = copy.deepcopy(cfg)
    cfg4["tuples"]["decision_step_hours"] = 4
    df, bins, _, summary = tuples.build_tuples(coh, st, ac, cfg4)
    assert bins["decision_step_hours"] == 4
    expected = st.assign(step=st["hour"] // 4).groupby(["stay_id", "step"]).ngroups
    assert len(df) == expected
    hourly = ac.assign(step=ac["hour"] // 4).groupby(["stay_id", "step"]).agg(
        fluid=("fluid_volume", "sum"), vaso=("vaso_dose", "max")).reset_index()
    got = df.assign(step=df["hour"] // 4).merge(hourly, on=["stay_id", "step"])
    assert np.allclose(got[schema.FLUID_RAW], got["fluid"]) and np.allclose(got[schema.VASO_RAW], got["vaso"])
    assert (df.groupby(schema.STAY_ID)[schema.DONE].sum() == 1).all()
