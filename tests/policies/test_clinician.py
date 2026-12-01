"""The clinician on a window grid: at every reading it is the clinician; on a coarser grid
it decides once per window, in bigger steps."""

import numpy as np

from sepsis.policies.clinician import WindowClinician
from sepsis.sim import model, sim


def test_window_clinician_at_every_reading_is_the_clinician():
    patients = model.sample_patients(20, seed=0)
    a = sim.simulate(patients, sim.Clinician(eps=0.0), seed=1, hours=6, follow_up=6)
    b = sim.simulate(patients, WindowClinician(None), seed=1, hours=6, follow_up=6)
    np.testing.assert_array_equal(a.vaso_rate, b.vaso_rate)
    np.testing.assert_array_equal(a.final_damage, b.final_damage)


def test_window_clinician_decides_once_per_window_in_bigger_steps():
    patients = model.sample_patients(50, seed=0)
    hours = 2.0
    log = sim.simulate(patients, WindowClinician(hours), seed=1, hours=6, follow_up=0)
    window = int(round(hours / model.TICK))
    changes = np.diff(log.vaso_rate, axis=1) != 0
    for k in range(log.vaso_rate.shape[1] // window):  # at most one change per window
        assert changes[:, k * window : (k + 1) * window].sum(axis=1).max() <= 1
    steps = np.abs(np.diff(log.vaso_rate, axis=1))[changes]
    assert (steps >= hours * sim.VASO_STEP - 1e-6).all()
