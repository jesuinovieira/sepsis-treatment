"""The oracles run in the harness, are scored as they planned and beat the clinician.
A row is never worse than a plan it was handed: a longer window, or the learner's
actions, which any dose can reproduce exactly."""

import jax.numpy as jnp
import numpy as np
import pytest

from sepsis.evaluation import harness, results
from sepsis.policies import oracle, search
from sepsis.sim import binning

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
        {
            "policy": "oracle_any_dose",
            "minutes": 120,
            "levels": {"hours": 2},
            "steps": 300,
            "name": "any 2 h",
        },
        {"policy": "oracle_levels", "hours": 2, "name": "levels 2 h"},
        {"policy": "oracle_levels", "hours": 1, "from_hours": 2, "name": "levels 1 h"},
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
    # Any dose is handed the plan with the learner's actions, so it is never worse
    assert rows["any 2 h"]["damage"] <= rows["levels 2 h"]["damage"] + 1e-4
    # The learner's actions: three 2 h decisions fit in the tree, so they are proven;
    # the search integrates in 5-minute steps, hence the looser match
    assert rows["levels 2 h"]["proven_share"] == 1.0
    assert rows["levels 1 h"]["proven_share"] == 0.0
    for name in ("levels 2 h", "levels 1 h"):
        assert rows[name]["damage"] == pytest.approx(
            rows[name]["planned_damage"], abs=5e-3
        )


def test_a_hold_that_does_not_divide_the_longer_one_is_refused():
    data = harness.load_data(0, CFG["data"])
    with pytest.raises(ValueError):
        oracle.oracle_any_dose(data, 0, minutes=25, within=[60])


def test_any_dose_can_give_every_action_of_the_learner():
    fluid, vaso = np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.05, 0.2, 0.5])
    for window in (12, 24, 48):  # 1, 2 and 4 h
        coder = binning.ActionCoder(window, fluid, vaso, np.ones((3, 4), int))
        plans = np.arange(12).reshape(1, 12)  # each action once
        blocks = search.plan_blocks(search.level_rates(coder), plans)
        ticks = jnp.asarray(np.repeat(blocks, search.SUB, axis=1))
        again = oracle.delivered(oracle.chosen(ticks, window), window)
        np.testing.assert_allclose(again, blocks, atol=1e-6)


def test_part_of_a_bolus_is_spread_over_its_half_hour():
    choices = jnp.array([[[0.25, 0.1], [0.75, 0.0]]])  # litres, rate; 1 h windows
    rates = np.asarray(oracle.delivered(choices, 12))
    np.testing.assert_allclose(rates[0, :, 0], [0.5, 0.0, 1.0, 0.5])
    np.testing.assert_allclose(rates[0, :, 1], [0.1, 0.1, 0.0, 0.0])
