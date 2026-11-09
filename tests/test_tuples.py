"""Tuples stage: split, aggregation, rewards, bins, imputation and the variant folder on the demo."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from sepsis_mpc import config, paths
from sepsis_mpc.data import schema, tuples, variant


@pytest.fixture(scope="module")
def demo_inputs(demo):
    return demo.cohort, demo.readings, demo.intervals, demo.cfg, demo.vcfg


@pytest.fixture(scope="module")
def demo_tuples(demo_inputs):
    coh, st, ac, cfg, vcfg = demo_inputs
    return tuples.build_tuples(coh, st, ac, cfg, vcfg)


def test_columns_follow_schema(demo_tuples):
    df = demo_tuples.tuples
    assert list(df.columns[:13]) == [
        schema.SUBJECT_ID,
        schema.STAY_ID,
        schema.HOUR,
        schema.DT_HOURS,
        schema.ACTION,
        schema.VASO_BIN,
        schema.FLUID_BIN,
        schema.VASO_RAW,
        schema.FLUID_RAW,
        schema.REWARD,
        schema.DONE,
        schema.DIED_IN_HOSPITAL,
        schema.SPLIT,
    ]
    assert (df[schema.DT_HOURS] == 1).all()
    assert not {
        "hour_start",
        "t_start",
        "t_end",
        "k",
        "in_trajectory",
    } & set(df.columns)
    assert len(schema.state_columns(df.columns)) > 40


def test_default_is_the_72h_window_on_an_hourly_clock(demo_tuples, demo_inputs):
    df, summary = demo_tuples.tuples, demo_tuples.summary
    _, _, iv, _, vcfg = demo_inputs
    assert df[schema.HOUR].between(-24, 47).all() and df[schema.HOUR].dtype.kind == "i"
    for _, g in df.groupby(schema.STAY_ID):
        assert (np.diff(g[schema.HOUR].to_numpy()) == 1).all()
    # 1 h steps aligned to onset, so step k covers [hour, hour + 1): the actions must be
    # the interval records prorated (fluid) or maxed (vaso) over that hour, directly
    key = [schema.STAY_ID, schema.HOUR]
    rows = pd.MultiIndex.from_frame(df[key])
    fl = iv[iv["signal"].isin(vcfg["actions"]["fluid"]["source"])]
    m = df[key].merge(fl, on=schema.STAY_ID)
    lo = np.maximum(m["start_hours"], m[schema.HOUR])
    hi = np.minimum(m["end_hours"], m[schema.HOUR] + 1)
    dur = np.maximum(m["end_hours"] - m["start_hours"], 1 / 3600)
    m["f"] = np.where(hi > lo, m["value"] * (hi - lo) / dur, 0.0)
    fluid = m.groupby(key)["f"].sum().reindex(rows).fillna(0.0)
    assert np.allclose(df[schema.FLUID_RAW].to_numpy(), fluid.to_numpy())
    va = iv[iv["signal"].isin(vcfg["actions"]["vaso"]["source"])]
    m = df[key].merge(va, on=schema.STAY_ID)
    m = m[(m["start_hours"] < m[schema.HOUR] + 1) & (m["end_hours"] > m[schema.HOUR])]
    vaso = m.groupby(key)["value"].max().reindex(rows).fillna(0.0)
    assert np.allclose(df[schema.VASO_RAW].to_numpy(), vaso.to_numpy())
    assert summary["variant"] == "default" and summary[
        "variant_hash"
    ] == config.variant_hash(vcfg)


def test_split_is_per_subject_and_stable(demo_tuples, demo_inputs):
    df, summary = demo_tuples.tuples, demo_tuples.summary
    coh, _, _, cfg, _ = demo_inputs
    assert df[schema.SPLIT].isin(tuples.SPLITS).all()
    assert (df.groupby(schema.SUBJECT_ID)[schema.SPLIT].nunique() == 1).all()
    # demo config has released_lists: null
    assert summary["split_sources"]["fallback"] == len(coh)
    a = tuples.fallback_split(coh["subject_id"], cfg["split"]["fallback"])
    b = tuples.fallback_split(coh["subject_id"].iloc[:10], cfg["split"]["fallback"])
    assert (a.iloc[:10].values == b.values).all()


def _write_released_lists(folder, train, val, test):
    for split, ids in (("train", train), ("val", val), ("test", test)):
        names = [f"/stay_{s}_{h}.json" for s, h in ids]
        (folder / tuples.RELEASED_LIST_FILES[split]).write_text(json.dumps(names))


def test_read_released_split_from_release_lists(tmp_path):
    _write_released_lists(
        tmp_path,
        train=[(10, 100), (10, 101), (11, 110)],
        val=[(12, 120)],
        # subject 11 is in train and test
        test=[(13, 130), (11, 111)],
    )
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
    coh, _, _, cfg, _ = demo_inputs
    ids = coh["subject_id"].drop_duplicates().tolist()
    _write_released_lists(
        tmp_path, train=[(ids[0], 1)], val=[(ids[1], 2)], test=[(ids[2], 3)]
    )
    cfg2 = copy.deepcopy(cfg)
    cfg2["split"]["released_lists"] = str(tmp_path)
    split, sources = tuples.assign_split(coh, cfg2)
    by_subject = split.groupby(coh["subject_id"]).first()
    assert (by_subject[ids[0]], by_subject[ids[1]], by_subject[ids[2]]) == (
        "train",
        "val",
        "test",
    )
    assert sources == {"released": 3, "fallback": len(coh) - 3}


def test_rewards_and_done_on_last_row_only(demo_tuples):
    df = demo_tuples.tuples
    for _, g in df.groupby(schema.STAY_ID, sort=False):
        assert (np.diff(g[schema.HOUR].to_numpy()) > 0).all()
        assert g[schema.DONE].sum() == 1 and g[schema.DONE].iloc[-1] == 1
        assert (g[schema.REWARD].iloc[:-1] == 0).all()
        expected = -1.0 if g[schema.DIED_IN_HOSPITAL].iloc[-1] else 1.0
        assert g[schema.REWARD].iloc[-1] == expected


def test_reward_scale_is_a_variant_key(demo_inputs):
    coh, st, ac, cfg, vcfg = demo_inputs
    v = copy.deepcopy(vcfg)
    v["reward"]["scale"] = 100
    df = tuples.build_tuples(coh, st, ac, cfg, v).tuples
    assert set(df.loc[df[schema.DONE] == 1, schema.REWARD]) <= {-100.0, 100.0}
    assert (df.loc[df[schema.DONE] == 0, schema.REWARD] == 0).all()


def test_bins_fitted_on_train_and_consistent(demo_tuples):
    df, bins = demo_tuples.tuples, demo_tuples.bins
    assert bins["fitted_on"] == "train"
    assert bins["n_rows"] == (df[schema.SPLIT] == "train").sum()
    again = variant.apply_bins(df, bins)
    assert (again[schema.ACTION] == df[schema.ACTION]).all()
    assert df[schema.ACTION].between(0, schema.N_ACTIONS - 1).all()


def test_imputation_fills_state_columns(demo_tuples):
    df, medians, summary = demo_tuples.tuples, demo_tuples.medians, demo_tuples.summary
    assert medians and summary["nan_state_cells"] == 0
    assert not df[schema.state_columns(df.columns)].isna().any().any()
    assert set(medians) <= set(schema.state_columns(df.columns))


def test_feature_subset_variant(demo_inputs):
    coh, st, ac, cfg, vcfg = demo_inputs
    v = copy.deepcopy(vcfg)
    v["state"]["features"] = ["heart_rate", "mbp", "lactate", "sofa_24hours", "age"]
    b = tuples.build_tuples(coh, st, ac, cfg, v)
    df, summary = b.tuples, b.summary
    assert set(schema.state_columns(df.columns)) == {
        "heart_rate",
        "mbp",
        "lactate",
        "sofa_24hours",
        "age",
        "heart_rate_measured",
        "mbp_measured",
        "lactate_measured",
        "sofa_24hours_measured",
    }
    assert summary["variant_hash"] != config.variant_hash(vcfg)


def test_four_hour_steps_aggregate(demo_inputs, demo_tuples):
    coh, rd, iv, cfg, vcfg = demo_inputs
    hourly = demo_tuples.tuples
    v4 = copy.deepcopy(vcfg)
    v4["step"]["hours"] = 4
    b = tuples.build_tuples(coh, rd, iv, cfg, v4)
    df, bins, summary = b.tuples, b.bins, b.summary
    assert bins["step"]["hours"] == 4 and summary["step"]["hours"] == 4
    # aligned to onset: a 4 h step groups the hourly rows by hour // 4
    groups = hourly.assign(step=hourly["hour"] // 4).groupby(["stay_id", "step"])
    assert len(df) == groups.ngroups
    agg = groups.agg(
        fluid=(schema.FLUID_RAW, "sum"),
        vaso=(schema.VASO_RAW, "max"),
        first=("hour", "min"),
    ).reset_index()
    got = df.assign(step=df["hour"] // 4).merge(agg, on=["stay_id", "step"])
    assert (got["hour"] == got["first"]).all()
    assert np.allclose(got[schema.FLUID_RAW], got["fluid"]) and np.allclose(
        got[schema.VASO_RAW], got["vaso"]
    )
    assert (df.groupby(schema.STAY_ID)[schema.DONE].sum() == 1).all()


def test_write_and_read_variant_folder(demo_tuples, demo_inputs, tmp_path, monkeypatch):
    _, _, _, _, vcfg = demo_inputs
    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path)
    out = tuples.write_tuples("demo", vcfg, demo_tuples)
    folder = paths.variant_dir("demo", "default")
    assert out == folder / tuples.TUPLES_FILE
    assert {p.name for p in folder.iterdir()} == {
        tuples.TUPLES_FILE,
        tuples.STATES_FILE,
        tuples.ACTIONS_FILE,
        tuples.SUMMARY_FILE,
        tuples.MEDIANS_FILE,
        tuples.VARIANT_FILE,
        variant.BIN_EDGES_FILE,
    }
    pd.testing.assert_frame_equal(
        tuples.read_tuples("demo", "default"), demo_tuples.tuples
    )
    pd.testing.assert_frame_equal(
        tuples.read_states("demo", "default"), demo_tuples.states
    )
    pd.testing.assert_frame_equal(
        tuples.read_actions("demo", "default"), demo_tuples.actions
    )
    assert variant.read_bins("demo", "default") == demo_tuples.bins


def test_hourly_intermediates_match_the_tuples(demo_tuples):
    """The states and actions files are the hourly inputs of the tuple file: same rows at
    step 1, raw doses equal, state values equal before imputation where measured."""
    st, ac, df = demo_tuples.states, demo_tuples.actions, demo_tuples.tuples
    assert len(st) == len(ac) == len(df)
    assert states_cols_match(st, df)
    merged = df.merge(
        ac.rename(columns={"t_start": schema.HOUR}),
        on=[schema.STAY_ID, schema.HOUR],
        suffixes=("", "_h"),
    )
    assert len(merged) == len(df) and np.allclose(
        merged[schema.VASO_RAW], merged[schema.VASO_RAW + "_h"]
    )
    measured = st["lactate_measured"] == 1
    assert np.allclose(st.loc[measured, "lactate"], df.loc[measured, "lactate"])


def states_cols_match(st, df):
    return set(schema.state_columns(df.columns)) == set(st.columns) - {
        "stay_id",
        "k",
        "t_start",
        "t_end",
    }
