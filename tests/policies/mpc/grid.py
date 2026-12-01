"""A short stay and a full 3 x 2 action grid, shared by the MPC planner and search tests."""

import numpy as np

from sepsis.policies.mpc import planner
from sepsis.sim import sim

HOURS, FOLLOW = 4.0, 2.0  # short stays keep the tests fast
TICKS, FOLLOW_TICKS, EVERY = 48, 24, 12
MENU = planner.Menu(
    fluid=np.array([0, 0, 0.5, 0.5, 1.0, 1.0], np.float32),
    vaso=np.array([0, 0.2, 0, 0.2, 0, 0.2], np.float32),  # a full 3 x 2 grid
)


def played(patients, actions):
    """Simulate a fixed plan with `sim.GridPolicy`, as the harness deploys it."""
    k = iter(range(actions.shape[1]))
    ctrl = sim.GridPolicy(
        lambda f: (MENU.fluid[actions[:, (i := next(k))]], MENU.vaso[actions[:, i]]),
        EVERY,
    )
    return sim.simulate(patients, ctrl, hours=HOURS, seed=0, follow_up=FOLLOW)
