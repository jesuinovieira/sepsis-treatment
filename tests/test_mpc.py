"""The planner stays within the allowed rates, its cost is the simulator's score, and
with the true model it beats no treatment and the clinician on every patient. The
three kinds of plan (any dose, any dose at the clinician's pace, clinician doses)
keep to their rules and cost more in that order."""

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


def test_the_three_kinds_of_plan_are_valid_and_in_order():
    patients = model.sample_patients(4, seed=2)
    context = mpc.true_context(patients)
    cost = mpc.true_damage(BLOCK_TICKS, int(FOLLOW_UP / model.TICK))
    costs = jax.vmap(cost)
    blocks, any_dose = _plan(patients)

    # Any dose at the clinician's pace: slowing the plan down again changes nothing
    slow = mpc.planner(cost, HI, pace=mpc.CLINICIAN_PACE, steps=600)
    slowed, at_pace = slow(context, jnp.asarray(blocks))
    again = jax.vmap(lambda b: mpc.paced(b, mpc.CLINICIAN_PACE))(slowed)
    np.testing.assert_allclose(again, slowed, atol=1e-6)

    # Clinician doses: on the grid, within the pace, no worse than the rounded plan
    bolus, level = mpc.to_clinician_doses(slowed)
    rounded = np.asarray(costs(mpc.clinician_blocks(bolus, level), context))
    bolus, level, doses = (
        np.asarray(a) for a in mpc.improver(cost)(context, bolus, level)
    )
    assert np.isin(bolus, (0, 1)).all()
    assert (level == np.round(level)).all()
    assert (level >= 0).all() and (level <= mpc.MAX_LEVEL).all()
    before = np.concatenate([np.zeros((len(level), 1)), level[:, :-1]], axis=1)
    assert np.asarray(mpc.CLINICIAN_PACE.allows(before, level)).all()
    assert (doses <= rounded + 1e-6).all()
    played = mpc.OpenLoop(mpc.clinician_blocks(bolus, level), BLOCK_TICKS)
    log = sim.simulate(patients, played, HOURS, 0, FOLLOW_UP)
    np.testing.assert_allclose(log.final_damage, doses, atol=1e-4)

    # Each kind is a special case of the one before, so it never costs less: true of
    # what the searches found up to their slack, and exactly once `keep_best` has
    # been given the narrower plans
    assert (any_dose <= np.asarray(at_pace) + 1e-3).all()
    assert (np.asarray(at_pace) <= doses + 1e-3).all()
    narrow = (
        mpc.clinician_blocks(jnp.asarray(bolus), jnp.asarray(level)),
        jnp.asarray(doses),
    )
    middle = mpc.keep_best((slowed, at_pace), narrow)
    _, widest = mpc.keep_best((jnp.asarray(blocks), jnp.asarray(any_dose)), middle)
    assert (np.asarray(widest) <= np.asarray(middle[1])).all()
    assert (np.asarray(middle[1]) <= doses).all()
