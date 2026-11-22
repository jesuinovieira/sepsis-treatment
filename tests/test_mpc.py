"""The planner stays within the allowed rates, its cost is the simulator's score, and
with the true model it beats no treatment and the clinician on every patient.
Several first guesses are never worse than one."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sepsis.policies import mpc
from sepsis.sim import model, sim

HOURS, FOLLOW_UP, BLOCK_TICKS = 6.0, 6.0, 6  # a short episode, 30-minute blocks
HI = jnp.array([1.0, sim.VASO_MAX])


def _plan(patients: model.Patients) -> tuple[np.ndarray, np.ndarray]:
    n, n_blocks = patients["x0"].shape[0], int(HOURS / model.TICK) // BLOCK_TICKS
    cost = mpc.true_damage(BLOCK_TICKS, int(FOLLOW_UP / model.TICK))
    plan = mpc.planner(cost, HI, steps=600)
    blocks, costs = plan(mpc.true_context(patients), jnp.zeros((n, n_blocks, 2)))
    return np.asarray(blocks), np.asarray(costs)


def test_plan_is_within_bounds_and_scored_as_planned():
    patients = model.sample_patients(4, seed=0)
    blocks, costs = _plan(patients)
    assert (blocks >= 0).all() and (blocks <= np.asarray(HI)).all()
    log = sim.simulate(patients, mpc.OpenLoop(blocks, BLOCK_TICKS), HOURS, 0, FOLLOW_UP)
    np.testing.assert_allclose(log.final_damage, costs, atol=1e-4)


def test_plan_beats_no_treatment_and_the_clinician_on_every_patient():
    patients = model.sample_patients(4, seed=1)
    _, costs = _plan(patients)
    for other in (sim.NoTreatment(), sim.Clinician(eps=0.0)):
        log = sim.simulate(patients, other, HOURS, 0, FOLLOW_UP)
        assert (costs <= log.final_damage + 1e-4).all()


def test_steps_longer_than_a_tick_are_refused():
    with pytest.raises(ValueError):
        mpc.true_damage(BLOCK_TICKS, 12, tail_dt=0.25)


def test_a_tick_long_step_stays_close_to_the_simulator():
    patients = model.sample_patients(4, seed=3)
    blocks, _ = _plan(patients)
    tail = int(FOLLOW_UP / model.TICK)
    coarse = mpc.true_damage(BLOCK_TICKS, tail, dt=model.TICK, tail_dt=model.TICK)
    got = jax.vmap(coarse)(jnp.asarray(blocks), mpc.true_context(patients))
    log = sim.simulate(patients, mpc.OpenLoop(blocks, BLOCK_TICKS), HOURS, 0, FOLLOW_UP)
    np.testing.assert_allclose(got, log.final_damage, atol=0.02)


def test_several_first_guesses_are_never_worse_than_one():
    patients = model.sample_patients(4, seed=4)
    context = mpc.true_context(patients)
    n_blocks = int(HOURS / model.TICK) // BLOCK_TICKS
    cost = mpc.true_damage(BLOCK_TICKS, int(FOLLOW_UP / model.TICK))
    plan = mpc.planner(cost, HI, steps=300)
    log = sim.simulate(patients, sim.Clinician(eps=0.0), HOURS, 0, FOLLOW_UP)
    clinician = mpc.log_blocks(log, BLOCK_TICKS)
    assert clinician.shape == (4, n_blocks, 2)
    starts = [jnp.zeros((4, n_blocks, 2)), clinician]
    blocks, best = mpc.from_starts(plan, context, starts)
    for start in starts:
        assert (np.asarray(best) <= np.asarray(plan(context, start)[1])).all()
    np.testing.assert_allclose(jax.vmap(cost)(blocks, context), best, atol=1e-6)
