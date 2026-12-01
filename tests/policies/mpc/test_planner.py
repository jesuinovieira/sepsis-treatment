"""MPC planner: its model is the simulator (same rates, same damage), and rates before
the plan come from the past, with the bolus queue carried over."""

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.policies.mpc import planner
from sepsis.sim import model
from tests.policies.mpc.grid import EVERY, FOLLOW_TICKS, MENU, TICKS, played


def test_plan_matches_simulation():
    patients = model.sample_patients(5, seed=1)
    rng = np.random.default_rng(0)
    actions = rng.integers(0, len(MENU), (5, TICKS // EVERY))
    log = played(patients, actions)
    probs = jax.nn.one_hot(actions, len(MENU))
    x0, theta = planner.batch(patients)
    zero = jnp.zeros(5)
    rates = jax.vmap(planner.plan_rates, in_axes=(0, None, None, None, None, 0))(
        probs, MENU, EVERY, TICKS, jnp.asarray(0), zero
    )
    np.testing.assert_allclose(rates[..., 0], log.fluid_rate, atol=1e-6)
    np.testing.assert_allclose(rates[..., 1], log.vaso_rate, atol=1e-6)
    damage = jax.vmap(planner.final_damage, in_axes=(0, 0, 0, None))(
        x0, theta, rates, FOLLOW_TICKS
    )
    np.testing.assert_allclose(damage, log.final_damage, rtol=1e-5, atol=1e-6)


def test_past_then_plan():
    """Rates before t come from the past, the queue carries over, then the plan."""
    probs = jax.nn.one_hot(jnp.array([4, 0, 3, 1]), len(MENU))  # 1 L, -, 0.5 L, -
    past = jnp.full((TICKS, 2), 9.0)
    rates = planner.plan_rates(
        probs, MENU, EVERY, TICKS, jnp.asarray(24), jnp.asarray(0.25)
    )
    mixed = jnp.where((jnp.arange(TICKS) < 24)[:, None], past, rates)
    assert (mixed[:24] == 9.0).all()
    # 0.25 L queued + 0.5 L new = 9 ticks of bolus rate from tick 24
    np.testing.assert_allclose(mixed[24:33, 0], 1.0 / (6 * model.TICK) * 0.5, rtol=1e-6)
    assert (mixed[33:, 0] == 0).all()
    np.testing.assert_allclose(mixed[24:36, 1], 0.2)
