"""The shared harness: data cached per seed and reused identically, policies plugged in
by name, results loaded into one table."""

import numpy as np
import pytest

from sepsis.evaluation import compute, harness, results

DATA = {
    "train": 30,
    "ope": 10,
    "test": 20,
    "clinician_eps": 0.2,
    "episode_hours": 6,
    "follow_up_hours": 6,
}
LEARNER_DATA = {**DATA, "train": 60}  # the learners need a little more data


def test_data_is_cached_and_reused_identically():
    first = harness.load_data(0, DATA)
    folder = harness.cache_dir(DATA) / "seed0"
    assert sorted(p.name for p in folder.iterdir()) == [
        "ope.npz",
        "test.npz",
        "train.npz",
    ]
    again = harness.load_data(0, DATA)
    np.testing.assert_array_equal(first.logs.map_obs, again.logs.map_obs)
    np.testing.assert_array_equal(first.ope_logs.act_prob, again.ope_logs.act_prob)
    np.testing.assert_array_equal(first.test["x0"], again.test["x0"])
    assert (
        first.logs.n == 30
        and first.ope_logs.n == 10
        and first.test["x0"].shape[0] == 20
    )


def test_other_settings_get_another_cache():
    assert harness.cache_dir(DATA) != harness.cache_dir(DATA | {"clinician_eps": 0.1})


def test_run_with_a_plugin_writes_one_row_per_seed_and_policy(tmp_path):
    cfg = {
        "data": DATA,
        "seeds": [0, 1],
        "plugins": ["sepsis.evaluation.example_plugin"],
        "policies": [
            {"policy": "no_treatment"},
            {"policy": "clinician", "name": "clinician"},
            {"policy": "fixed_vasopressor", "rate": 0.1},
        ],
        "estimators": [{"estimator": "logged_mean"}],
    }
    out = harness.run(cfg, "test", tmp_path / "run")
    df = results.load([out])
    assert len(df) == 6
    assert set(df["policy"]) == {
        "no treatment",
        "clinician",
        "fixed vasopressor, rate=0.1",
    }
    assert df["est_logged_mean"].notna().all()
    assert (df.loc[df["kind"] == "fixed_vasopressor", "note"] == "example plugin").all()
    diff = results.paired(df, "clinician")
    assert list(diff["seeds"]) == [2, 2]
    # compute: every row says what it ran on and how its acting time splits
    assert (df["device"] == "cpu").all() and df["cpu_model"].notna().all()
    assert (df["act_calls"] > 0).all()
    assert (df["act_first_seconds"] <= df["act_seconds"]).all()
    tab = compute.table(compute.load([out]))
    assert set(tab["policy"]) == set(df["policy"])
    assert (tab["decide_ms_per_patient_hour"] >= 0).all()


def test_an_unknown_policy_fails_before_running(tmp_path):
    cfg = {"data": DATA, "seeds": [0], "policies": [{"policy": "nope"}]}
    with pytest.raises(KeyError):
        harness.run(cfg, "test", tmp_path / "run")


def test_learners_are_cached_reused_identically_and_retrained_on_new_code(
    tmp_path, monkeypatch
):
    data = DATA | {"train": 60, "episode_hours": 12}  # enough rows for FQI's actions
    cfg = {
        "data": data,
        "seeds": [0],
        "policies": [
            {"policy": "clinician", "name": "clinician"},
            {"policy": "fqi", "hours": 2, "support": None},
            {"policy": "bc", "hours": 2, "sample": True},
        ],
    }
    first = results.load([harness.run(cfg, "a", tmp_path / "a")]).set_index("policy")
    again = results.load([harness.run(cfg, "b", tmp_path / "b")]).set_index("policy")
    assert list(first["policy_cached"]) == [False, False, False]
    assert list(again["policy_cached"]) == [False, True, True]
    np.testing.assert_array_equal(first["mortality"], again["mortality"])
    learners = first["kind"] != "clinician"
    np.testing.assert_array_equal(  # the first training's compute travels with the policy
        first.loc[learners, "train_seconds"], again.loc[learners, "train_seconds"]
    )
    timing = ["train_seconds", "train_cpu_seconds", "act_seconds", "act_cpu_seconds"]
    assert (first[timing] >= 0).all().all() and (first["act_seconds"] > 0).all()
    monkeypatch.setattr(harness, "policy_code_hash", lambda policy: "edited")
    edited = results.load([harness.run(cfg, "c", tmp_path / "c")])
    assert not edited["policy_cached"].any()


def test_policies_run_by_name_with_readable_labels(tmp_path):
    pytest.importorskip("torch")
    cfg = {
        "data": LEARNER_DATA,
        "seeds": [0],
        "policies": [
            {"policy": "cql", "hours": 1, "align": "before", "steps": 20},
            {"policy": "bc", "hours": 1},
            {"policy": "bc", "hours": 1, "sample": True},
            {"policy": "clinician_window", "hours": 2},
            {"policy": "clinician_window", "hours": None},
        ],
    }
    df = results.load([harness.run(cfg, "test", tmp_path / "run")])
    assert list(df["policy"]) == [
        "CQL 1 h bins, align=before, steps=20",
        "BC 1 h bins, align=same",
        "BC 1 h bins, align=same, sampled",
        "clinician every 2 h",
        "clinician every reading",
    ]
    assert df["mortality"].between(0, 1).all()
    assert df.loc[df["kind"] == "cql", "td_loss"].notna().all()
