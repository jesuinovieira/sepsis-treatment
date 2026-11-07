"""Variant stage: carry-forward, flags, feature selection, action composition, step aggregation."""
import copy

import numpy as np
import pytest

from sepsis_mpc import config
from sepsis_mpc.data import build_db, cohort, doses, observations, schema, variant


@pytest.fixture(scope="module")
def demo_hourly():
    if not build_db.db_path("demo").is_file():
        pytest.skip("demo database not built; run scripts/01_build_db.py --data demo")
    cfg = config.load_data_config("demo")
    vcfg = config.load_variant("default")
    coh, _ = cohort.build_cohort("demo", cfg)
    st = observations.build_observations("demo", coh, cfg)
    ac = doses.build_doses("demo", st, cfg)
    return st, ac, cfg, vcfg


def _carried(demo_hourly, flags=True):
    st, _, cfg, vcfg = demo_hourly
    return variant.carry_forward(st, observations.feature_groups(cfg), vcfg["state"]["carry_forward_hours"], flags)


def test_carry_forward_flags_and_caps(demo_hourly):
    st, _, cfg, vcfg = demo_hourly
    df = _carried(demo_hourly)
    assert not df.duplicated(["stay_id", "hour"]).any() and df["hour"].between(0, 71).all()
    assert observations.IN_TRAJECTORY not in df.columns
    agreed = set(vcfg["state"]["features"])
    for group, cols in observations.feature_groups(cfg).items():
        if group not in vcfg["state"]["carry_forward_hours"]:
            continue
        for c in cols:
            flag = df[c + observations.MEASURED_SUFFIX]
            assert flag.isin([0, 1]).all()
            assert df.loc[flag == 1, c].notna().all(), c
            assert flag.sum() > 0 or c not in agreed, f"{c} never measured on demo"
    limit = vcfg["state"]["carry_forward_hours"]["vitals"]
    for _, g in df.groupby("stay_id"):   # after `limit` unmeasured hours the value is NaN again
        run = 0
        for measured, value in zip(g["heart_rate_measured"], g["heart_rate"]):
            run = 0 if measured else run + 1
            if run > limit:
                assert np.isnan(value)
    assert df["heart_rate"].notna().sum() > st.loc[st[observations.IN_TRAJECTORY], "heart_rate"].notna().sum()


def test_lookback_rows_seed_the_first_hours(demo_hourly):
    st, _, cfg, vcfg = demo_hourly
    caps = vcfg["state"]["carry_forward_hours"]
    groups = observations.feature_groups(cfg)
    with_lookback = variant.carry_forward(st, groups, caps, True)
    without = variant.carry_forward(st[st[observations.IN_TRAJECTORY]], groups, caps, True)
    cols = [c for c in with_lookback.columns if c not in observations.KEY_COLUMNS and not c.endswith(observations.MEASURED_SUFFIX)]
    assert with_lookback[cols].notna().sum().sum() > without[cols].notna().sum().sum()
    assert with_lookback[["stay_id", "hour"]].equals(without[["stay_id", "hour"]])


def test_no_flags_option_and_static_columns_untouched(demo_hourly):
    df = _carried(demo_hourly, flags=False)
    assert not any(c.endswith(observations.MEASURED_SUFFIX) for c in df.columns)
    assert df[["age", "female", "vent_invasive"]].notna().all().all()


def test_unknown_group_in_caps_raises(demo_hourly):
    st, _, cfg, vcfg = demo_hourly
    caps = dict(vcfg["state"]["carry_forward_hours"], nope=3)
    with pytest.raises(ValueError):
        variant.carry_forward(st, observations.feature_groups(cfg), caps, True)


def test_select_features_subset_and_unknown(demo_hourly):
    df = _carried(demo_hourly)
    sub = variant.select_features(df, ["lactate", "heart_rate", "age"], flags=True)
    assert list(sub.columns) == observations.KEY_COLUMNS + ["heart_rate", "heart_rate_measured",   # file order
                                                            "lactate", "lactate_measured", "age"]
    assert variant.select_features(df, None, True) is df
    with pytest.raises(ValueError):
        variant.select_features(df, ["heart_rate", "not_a_feature"], True)


def test_compose_actions_sums_sources(demo_hourly):
    _, ac, _, vcfg = demo_hourly
    out = variant.compose_actions(ac, vcfg["actions"])
    assert list(out.columns) == observations.KEY_COLUMNS + variant.DOSE_COLUMNS
    assert np.allclose(out[schema.VASO_RAW], ac["vaso_dose"])
    assert np.allclose(out[schema.FLUID_RAW], ac[["fluid_crystalloid", "fluid_bolus", "fluid_colloid"]].sum(axis=1))
    with_blood = copy.deepcopy(vcfg["actions"])
    with_blood["fluid"]["source"].append("fluid_blood")
    assert variant.compose_actions(ac, with_blood)[schema.FLUID_RAW].sum() >= out[schema.FLUID_RAW].sum()
    with pytest.raises(ValueError):
        variant.compose_actions(ac, {"vaso": {"source": ["nope"]}, "fluid": vcfg["actions"]["fluid"]})


def test_four_hour_flags_mean_measured_anywhere_in_step(demo_hourly):
    _, ac, _, vcfg = demo_hourly
    st = _carried(demo_hourly)
    composed = variant.compose_actions(ac, vcfg["actions"])
    agg = variant.aggregate_steps(st, composed, 4, "first", {"vaso": "max", "fluid": "sum"})
    hourly = st.assign(step=st["hour"] // 4).groupby(["stay_id", "step"])["lactate_measured"].max()
    got = agg.assign(step=agg["hour"] // 4).set_index(["stay_id", "step"])["lactate_measured"]
    assert got.sort_index().equals(hourly.sort_index().astype(got.dtype))
    assert agg["lactate_measured"].sum() > 0
    first_hours = st.assign(step=st["hour"] // 4).groupby(["stay_id", "step"])["hour"].min()
    assert agg.set_index(["stay_id", agg["hour"] // 4])["hour"].sort_index().equals(first_hours.sort_index())


def test_state_aggregate_rules(demo_hourly):
    _, ac, _, vcfg = demo_hourly
    st = _carried(demo_hourly)
    composed = variant.compose_actions(ac, vcfg["actions"])
    rules = {"vaso": "max", "fluid": "sum"}
    first = variant.aggregate_steps(st, composed, 4, "first", rules)
    mean = variant.aggregate_steps(st, composed, 4, "mean", rules)
    last = variant.aggregate_steps(st, composed, 4, "last", rules)
    assert len(first) == len(mean) == len(last)
    assert not np.allclose(first["heart_rate"].fillna(-1), mean["heart_rate"].fillna(-1))
    assert not np.allclose(first["heart_rate"].fillna(-1), last["heart_rate"].fillna(-1))
    assert first["age"].equals(last["age"])
    with pytest.raises(ValueError):
        variant.aggregate_steps(st, composed, 4, "median", rules)
    with pytest.raises(ValueError):
        variant.aggregate_steps(st, composed, 4, "first", {"vaso": "min", "fluid": "sum"})


def test_load_variant_and_hash():
    vcfg = config.load_variant("default")
    assert vcfg["name"] == "default" and vcfg["step_hours"] == 1
    h = config.variant_hash(vcfg)
    assert len(h) == 12 and h == config.variant_hash(config.load_variant("default"))
    changed = copy.deepcopy(vcfg)
    changed["step_hours"] = 4
    assert config.variant_hash(changed) != h
    with pytest.raises(FileNotFoundError):
        config.load_variant("no_such_variant")
