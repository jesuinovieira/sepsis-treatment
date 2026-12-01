"""Behaviour cloning: the cloned probabilities are distributions over the allowed actions."""

import numpy as np

from sepsis.evaluation import harness
from sepsis.policies import bc
from sepsis.sim import binning, model

DATA = {
    "train": 60,
    "ope": 10,
    "test": 20,
    "clinician_eps": 0.2,
    "episode_hours": 6,
    "follow_up_hours": 6,
}


def test_cloned_probabilities_are_distributions_over_allowed_actions():
    data = harness.load_data(0, DATA)
    window = int(round(1 / model.TICK))
    coder = binning.ActionCoder.fit(data.logs, window)
    table = binning.transitions(data.logs, window, "same", coder)
    P = bc.fit(table, coder)(table["S"])
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    rare = coder.counts.ravel() < bc.MIN_COUNT
    assert (P[:, rare] == 0).all()
