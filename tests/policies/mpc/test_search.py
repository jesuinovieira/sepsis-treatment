"""MPC search: polishing never hurts, a plan beats doing nothing, and a finer plan gives
the same doses."""

import jax.numpy as jnp
import numpy as np

from sepsis.policies.mpc import planner, search
from sepsis.sim import model, sim
from tests.policies.mpc.grid import (
    EVERY,
    FOLLOW,
    FOLLOW_TICKS,
    HOURS,
    MENU,
    TICKS,
    played,
)


def test_polish_never_hurts():
    patients = model.sample_patients(4, seed=2)
    x0, theta = planner.batch(patients)
    st = planner.Setup(MENU, EVERY, TICKS, FOLLOW_TICKS)
    args = (x0, theta, jnp.zeros((4, TICKS, 2)), jnp.asarray(0), jnp.zeros(4))
    actions = jnp.zeros((4, TICKS // EVERY), int)
    before = search.evaluate(st.true, args, actions, len(MENU))
    better = search.polish(st.true, args, actions, range(4), len(MENU))
    after = search.evaluate(st.true, args, better, len(MENU))
    assert (after <= before + 1e-7).all()
    assert (after < before).any()


def test_plan_improves_on_doing_nothing():
    patients = model.sample_patients(4, seed=5)
    x0, theta = planner.batch(patients)
    st = planner.Setup(MENU, EVERY, TICKS, FOLLOW_TICKS)
    args = (x0, theta, jnp.zeros((4, TICKS, 2)), jnp.asarray(0), jnp.zeros(4))
    logits = jnp.zeros((4, TICKS // EVERY, len(MENU)))
    actions, info = search.plan(st, st.true, args, logits, 50, 0.3, range(4), 1)
    nothing = search.evaluate(st.true, args, jnp.zeros_like(actions), len(MENU))
    assert info["polished"] <= info["rounded"] + 1e-7
    assert info["polished"] < float(nothing.mean())


def test_finer_plan_gives_the_same_doses():
    patients = model.sample_patients(3, seed=6)
    rng = np.random.default_rng(1)
    coarse = rng.integers(0, len(MENU), (3, TICKS // EVERY))
    fine = search.finer(coarse, MENU, EVERY)
    a = played(patients, coarse)
    k = iter(range(fine.shape[1]))
    ctrl = sim.GridPolicy(
        lambda f: (MENU.fluid[fine[:, (i := next(k))]], MENU.vaso[fine[:, i]]), 1
    )
    b = sim.simulate(patients, ctrl, hours=HOURS, seed=0, follow_up=FOLLOW)
    np.testing.assert_array_equal(a.fluid_rate, b.fluid_rate)
    np.testing.assert_array_equal(a.vaso_rate, b.vaso_rate)
