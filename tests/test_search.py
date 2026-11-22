"""Search over a few actions per decision: an action is played as the simulator plays
it, branch and bound finds what trying every plan finds, a plan written with shorter
windows is the same treatment, and greedy descent never raises the damage."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.policies import mpc, search
from sepsis.sim import binning, model, sim

HOURS, FOLLOW_UP = 6.0, 6.0
TAIL = round(FOLLOW_UP / model.TICK)


def _coder(hours: float) -> binning.ActionCoder:
    """The 12 actions with fixed doses, as the learner has them."""
    fluid, vaso = np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.05, 0.2, 0.5])
    return binning.ActionCoder(
        round(hours / model.TICK), fluid, vaso, np.ones((3, 4), int)
    )


def _damage(patients: model.Patients, blocks: np.ndarray) -> np.ndarray:
    """Damage of plans (n, m, n_blocks, 2), integrated as the search does."""
    cost = mpc.true_damage(search.SUB, TAIL, dt=model.TICK, tail_dt=model.TICK)
    costs = jax.jit(jax.vmap(jax.vmap(cost, (0, None)), (0, 0)))
    return np.asarray(costs(jnp.asarray(blocks), mpc.true_context(patients)))


def test_an_action_is_played_as_the_simulator_plays_it():
    coder, patients = _coder(2.0), model.sample_patients(3, seed=0)
    rates = search.level_rates(coder)
    for action in (0, 5, 11):
        plans = np.full((3, 3), action)
        choose = lambda feats, a=action: coder.dose(np.full(len(feats), a))  # noqa: E731
        grid = sim.simulate(
            patients, sim.GridPolicy(choose, coder.window), HOURS, 0, FOLLOW_UP
        )
        played = mpc.OpenLoop(search.plan_blocks(rates, plans), search.SUB)
        ours = sim.simulate(patients, played, HOURS, 0, FOLLOW_UP)
        np.testing.assert_allclose(ours.fluid_rate, grid.fluid_rate)
        np.testing.assert_allclose(ours.vaso_rate, grid.vaso_rate)


def test_branch_and_bound_finds_what_trying_every_plan_finds():
    coder, patients = _coder(2.0), model.sample_patients(3, seed=1)
    rates = search.level_rates(coder)
    every = np.array(list(itertools.product(range(12), repeat=3)))  # 1,728 plans
    tried = _damage(patients, search.plan_blocks(rates, np.tile(every, (3, 1, 1))))

    damage, plans, proven = search.best_plans(patients, rates, 3, TAIL, (8, 2000))
    assert proven.all()  # the whole tree fits in the second pass
    np.testing.assert_allclose(damage, tried.min(axis=1), atol=1e-6)
    np.testing.assert_array_equal(plans, every[tried.argmin(axis=1)])

    # A cap too small to hold the tree: a valid plan, not claimed to be the best
    damage, plans, proven = search.best_plans(patients, rates, 3, TAIL, (8,))
    assert not proven.any()
    assert (damage >= tried.min(axis=1) - 1e-6).all()
    found = _damage(patients, search.plan_blocks(rates, plans[:, None]))[:, 0]
    np.testing.assert_allclose(found, damage, atol=1e-6)


def test_shorter_windows_keep_the_treatment_and_descent_never_raises_damage():
    coarse, fine = _coder(2.0), _coder(1.0)
    patients = model.sample_patients(3, seed=2)
    plans = np.random.default_rng(0).integers(0, 12, (3, 3))
    start = search.finer(plans, coarse, fine)
    blocks = search.plan_blocks(search.level_rates(coarse), plans)
    np.testing.assert_allclose(
        search.plan_blocks(search.level_rates(fine), start), blocks
    )

    before = _damage(patients, blocks[:, None])[:, 0]
    rates = search.level_rates(fine)
    damage, improved = search.descend(patients, rates, start, TAIL, sweeps=3)
    assert (damage <= before + 1e-6).all() and (damage < before).any()
    found = _damage(patients, search.plan_blocks(rates, improved[:, None]))[:, 0]
    np.testing.assert_allclose(found, damage, atol=1e-6)


def test_rounding_any_dose_keeps_the_fluid_total_and_takes_the_nearest_rate():
    coder = _coder(1.0)
    choices = np.array([[[0.3, 0.1]] * 4])  # 1.2 L in all; nearest levels give 2 L
    fluid, vaso = coder.dose(search.sum_up(choices, coder).astype(int))
    np.testing.assert_allclose(fluid[0], [0.5, 0.0, 0.5, 0.0])
    np.testing.assert_allclose(vaso[0], 0.05)
    # A plan already made of the actions is left as it is
    plans = np.arange(12).reshape(1, 12)
    exact = np.stack(coder.dose(plans), axis=-1)
    np.testing.assert_array_equal(search.sum_up(exact, coder), plans)
