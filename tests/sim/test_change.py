"""Window tables with the vasopressor action coded as a change of the rate."""

import numpy as np
import pytest

from sepsis.sim import binning, change, model, sim

VASO = binning.FEATURES.index("vaso_rate")
WINDOW = int(round(1 / model.TICK))  # 1 h


@pytest.fixture(scope="module")
def log():
    patients = model.sample_patients(60, seed=1)
    return sim.simulate(patients, sim.Clinician(eps=0.2), hours=24, seed=2)


def test_the_action_is_how_the_rate_moved_over_the_window(log):
    coder = change.ChangeCoder.fit(log, WINDOW)
    t = change.transitions(log, WINDOW, coder)
    by_level = binning.ActionCoder.fit(log, WINDOW)
    base = binning.transitions(log, WINDOW, "before", by_level)
    # the same table but for the action, and the same fluid level in it
    assert all((t[k] == base[k]).all() for k in ("S", "R", "S2", "done"))
    fl, ch = coder.decode(t["A"])
    assert (fl == by_level.decode(base["A"])[0]).all()
    assert coder.counts.sum() == t["A"].size and t["A"].max() < coder.n_actions
    # the state holds the rate running; the next state, the rate the window ended on
    steps = np.rint((t["S2"][:, VASO] - t["S"][:, VASO]) / sim.VASO_STEP)
    assert (ch == np.digitize(steps, change.STEP_EDGES)).all()
    assert ((steps < 0) == (ch == 0)).all() and ((steps == 0) == (ch == 1)).all()
    assert ((steps == 1) == (ch == 2)).all() and ((steps >= 2) == (ch == 3)).all()
    assert (np.bincount(ch, minlength=4) > 0).all()
    assert coder.step_rep[0] < 0 and coder.step_rep[3] >= 2
    assert (coder.step_rep[1:3] == (0, 1)).all()


def test_a_deployed_change_policy_writes_the_changes_it_chose(log):
    coder = change.ChangeCoder.fit(log, WINDOW)
    chosen = []

    def choose(features):  # a random action in every window
        a = np.random.default_rng(len(chosen)).integers(
            coder.n_actions, size=len(features)
        )
        chosen.append(a)
        return coder.dose(a, features[:, VASO])

    policy = sim.GridPolicy(choose, WINDOW)
    played = sim.simulate(model.sample_patients(30, seed=4), policy, hours=12, seed=5)
    t = change.transitions(played, WINDOW, coder)
    asked = np.concatenate(chosen)  # window by window, as the table's rows
    _, ch = coder.decode(asked)
    _, got = coder.decode(t["A"])
    # the rate moves by the change's steps unless it is at a limit
    now = np.rint(t["S"][:, VASO] / sim.VASO_STEP)
    top = round(sim.VASO_MAX / sim.VASO_STEP)
    moved = np.clip(now + coder.step_rep[ch], 0, top) - now
    assert (got == np.digitize(moved, change.STEP_EDGES)).all()
    assert (got == ch).mean() > 0.5 and len(set(got)) == 4
