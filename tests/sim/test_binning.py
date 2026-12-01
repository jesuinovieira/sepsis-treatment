"""Binning: fluid levels count boluses where they start, the same at every bin size;
transition rewards add up to the damage that sets mortality."""

import numpy as np

from sepsis.sim import model, sim
from sepsis.sim.binning import ActionCoder, transitions
from sepsis.sim.model import BOLUS_VOLUME


def _log_with_fluid(fluid_rate: np.ndarray) -> sim.Log:
    n, ticks = fluid_rate.shape
    obs = np.zeros((n, ticks + 1), np.float32)
    return sim.Log(obs, obs, fluid_rate, np.zeros_like(fluid_rate), obs, obs, obs[:, 0])


def test_bolus_starts_match_the_clinician():
    clinician = sim.Clinician(eps=0.2)
    log = sim.simulate(model.sample_patients(30, seed=1), clinician, hours=12, seed=2)
    started, _ = ActionCoder.window_treatment(log, 1)  # litres started per tick
    expected = np.zeros_like(started)
    for i, ticks in enumerate(clinician.bolus_starts):
        expected[i, ticks] = BOLUS_VOLUME
    assert expected.sum() > 0
    assert np.array_equal(started, expected)


def test_a_bolus_has_the_same_level_at_every_bin_size():
    fluid = np.zeros((1, 96), np.float32)
    fluid[0, 45:51] = 1.0  # one bolus from 3:45 to 4:15, across the 1, 2 and 4 h marks
    log = _log_with_fluid(fluid)
    for window in (12, 24, 48):
        levels, _ = ActionCoder.levels(*ActionCoder.window_treatment(log, window))
        assert levels[0].tolist() == [
            int(j == 45 // window) for j in range(96 // window)
        ]


def test_rewards_add_up_to_the_damage_that_sets_mortality():
    log = sim.simulate(
        model.sample_patients(10, seed=1), sim.Clinician(eps=0.2), 8, 2, 24.0
    )
    coder = ActionCoder.fit(log, 24)
    data = transitions(log, 24, "before", coder, reward_scale=10.0)
    per_stay = data["R"].reshape(-1, log.n).sum(axis=0)
    assert np.allclose(per_stay, -10.0 * log.final_damage, atol=1e-4)
