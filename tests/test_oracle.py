"""The any-dose oracle runs in the harness, is scored as it planned, beats the clinician,
and a shorter hold is never worse than a longer one it was handed."""

import pytest

from sepsis.evaluation import harness, results
from sepsis.policies import oracle

CFG = {
    "data": {
        "train": 10,
        "ope": 5,
        "test": 8,
        "clinician_eps": 0.2,
        "episode_hours": 6,
        "follow_up_hours": 6,
    },
    "plugins": ["sepsis.policies.oracle"],
    "policies": [
        {"policy": "clinician", "eps": 0.0, "name": "clinician"},
        {"policy": "oracle_any_dose", "minutes": 60, "steps": 300, "name": "hour"},
        {
            "policy": "oracle_any_dose",
            "minutes": 5,
            "within": [60],
            "steps": 300,
            "name": "tick",
        },
    ],
}


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEPSIS_SIM_CACHE", str(tmp_path / "cache"))


def test_oracle_rows_are_in_order_and_scored_as_planned(tmp_path):
    out = harness.run(CFG | {"seeds": [0]}, "oracle-test", tmp_path / "run")
    rows = {r["policy"]: r for r in results.load([out]).to_dict("records")}
    assert rows["tick"]["planned_damage"] <= rows["hour"]["planned_damage"]
    assert rows["hour"]["damage"] <= rows["clinician"]["damage"]
    for name in ("hour", "tick"):
        assert rows[name]["damage"] == pytest.approx(
            rows[name]["planned_damage"], abs=1e-4
        )


def test_a_hold_that_does_not_divide_the_longer_one_is_refused():
    data = harness.load_data(0, CFG["data"])
    with pytest.raises(ValueError):
        oracle.oracle_any_dose(data, 0, minutes=25, within=[60])
