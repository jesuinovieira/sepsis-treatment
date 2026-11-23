"""MPC from the chart: told the patient it does as the oracle does, and from the
chart alone it runs in the harness and beats the clinician."""

import pytest

from sepsis.evaluation import harness, results

CFG = {
    "data": {
        "train": 10,
        "ope": 5,
        "test": 8,
        "clinician_eps": 0.2,
        "episode_hours": 6,
        "follow_up_hours": 6,
    },
    "plugins": ["sepsis.policies.oracle", "sepsis.policies.replan"],
    "policies": [
        {"policy": "clinician", "eps": 0.0, "name": "clinician"},
        {"policy": "oracle_any_dose", "minutes": 60, "steps": 300, "name": "oracle"},
        {
            "policy": "mpc",
            "estimate_with": "true",
            "steps": 300,
            "later_steps": 60,
            "name": "told",
        },
        {
            "policy": "mpc",
            "estimate_with": "fit",
            "steps": 300,
            "later_steps": 60,
            "name": "fit",
        },
        {
            "policy": "mpc",
            "estimate_with": "kalman",
            "steps": 300,
            "later_steps": 60,
            "name": "kalman",
        },
    ],
}


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEPSIS_SIM_CACHE", str(tmp_path / "cache"))


def test_mpc_rows_run_and_are_in_order(tmp_path):
    out = harness.run(CFG | {"seeds": [0]}, "replan-test", tmp_path / "run")
    rows = {r["policy"]: r for r in results.load([out]).to_dict("records")}
    # Told the patient, replanning changes nothing: the oracle's result
    assert rows["told"]["damage"] == pytest.approx(rows["oracle"]["damage"], abs=5e-3)
    for name in ("fit", "kalman"):
        assert rows[name]["damage"] < rows["clinician"]["damage"]
        assert rows[name]["plan_seconds"] > 0


def test_a_window_that_does_not_divide_the_stay_is_refused():
    data = harness.load_data(0, CFG["data"])
    with pytest.raises(ValueError):
        harness.POLICIES["mpc"](data, 0, minutes=25)
