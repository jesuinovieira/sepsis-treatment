"""MPC: the planner's model is the simulator (same rates, same damage), the patient
decoding matches `sample_patients`, polishing never hurts, and the fit moves toward
the truth."""

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.dynamics import patient
from sepsis.policies import mpc
from sepsis.sim import model, sim

HOURS, FOLLOW = 4.0, 2.0  # short stays keep the tests fast
TICKS, FOLLOW_TICKS, EVERY = 48, 24, 12
MENU = mpc.Menu(
    fluid=np.array([0, 0, 0.5, 0.5, 1.0, 1.0], np.float32),
    vaso=np.array([0, 0.2, 0, 0.2, 0, 0.2], np.float32),  # a full 3 x 2 grid
)


def _played(patients, actions):
    """Simulate a fixed plan with `sim.GridPolicy`, as the harness deploys it."""
    k = iter(range(actions.shape[1]))
    ctrl = sim.GridPolicy(
        lambda f: (MENU.fluid[actions[:, (i := next(k))]], MENU.vaso[actions[:, i]]),
        EVERY,
    )
    return sim.simulate(patients, ctrl, hours=HOURS, seed=0, follow_up=FOLLOW)


def test_plan_matches_simulation():
    patients = model.sample_patients(5, seed=1)
    rng = np.random.default_rng(0)
    actions = rng.integers(0, len(MENU), (5, TICKS // EVERY))
    log = _played(patients, actions)
    probs = jax.nn.one_hot(actions, len(MENU))
    x0, theta = mpc._batch(patients)
    zero = jnp.zeros(5)
    rates = jax.vmap(mpc.plan_rates, in_axes=(0, None, None, None, None, 0))(
        probs, MENU, EVERY, TICKS, jnp.asarray(0), zero
    )
    np.testing.assert_allclose(rates[..., 0], log.fluid_rate, atol=1e-6)
    np.testing.assert_allclose(rates[..., 1], log.vaso_rate, atol=1e-6)
    damage = jax.vmap(mpc.final_damage, in_axes=(0, 0, 0, None))(
        x0, theta, rates, FOLLOW_TICKS
    )
    np.testing.assert_allclose(damage, log.final_damage, rtol=1e-5, atol=1e-6)


def test_past_then_plan():
    """Rates before t come from the past, the queue carries over, then the plan."""
    probs = jax.nn.one_hot(jnp.array([4, 0, 3, 1]), len(MENU))  # 1 L, -, 0.5 L, -
    past = jnp.full((TICKS, 2), 9.0)
    rates = mpc.plan_rates(
        probs, MENU, EVERY, TICKS, jnp.asarray(24), jnp.asarray(0.25)
    )
    mixed = jnp.where((jnp.arange(TICKS) < 24)[:, None], past, rates)
    assert (mixed[:24] == 9.0).all()
    # 0.25 L queued + 0.5 L new = 9 ticks of bolus rate from tick 24
    np.testing.assert_allclose(mixed[24:33, 0], 1.0 / (6 * model.TICK) * 0.5, rtol=1e-6)
    assert (mixed[33:, 0] == 0).all()
    np.testing.assert_allclose(mixed[24:36, 1], 0.2)


def test_decode_matches_sample_patients():
    patients = model.sample_patients(50, seed=3)
    x0, theta = patient.decode(jnp.asarray(patient.true_z(patients)))
    np.testing.assert_allclose(x0, patients["x0"], rtol=1e-4, atol=1e-4)
    for k in model.PARAM_NAMES:
        np.testing.assert_allclose(theta[k], patients["theta"][k], rtol=1e-4)


def test_polish_never_hurts():
    patients = model.sample_patients(4, seed=2)
    x0, theta = mpc._batch(patients)
    st = mpc.Setup(MENU, EVERY, TICKS, FOLLOW_TICKS)
    args = (x0, theta, jnp.zeros((4, TICKS, 2)), jnp.asarray(0), jnp.zeros(4))
    actions = jnp.zeros((4, TICKS // EVERY), int)
    before = mpc.evaluate(st.true, args, actions, len(MENU))
    better = mpc.polish(st.true, args, actions, range(4), len(MENU))
    after = mpc.evaluate(st.true, args, better, len(MENU))
    assert (after <= before + 1e-7).all()
    assert (after < before).any()


def test_plan_improves_on_doing_nothing():
    patients = model.sample_patients(4, seed=5)
    x0, theta = mpc._batch(patients)
    st = mpc.Setup(MENU, EVERY, TICKS, FOLLOW_TICKS)
    args = (x0, theta, jnp.zeros((4, TICKS, 2)), jnp.asarray(0), jnp.zeros(4))
    logits = jnp.zeros((4, TICKS // EVERY, len(MENU)))
    actions, info = mpc.plan(st, st.true, args, logits, 50, 0.3, range(4), 1)
    nothing = mpc.evaluate(st.true, args, jnp.zeros_like(actions), len(MENU))
    assert info["polished"] <= info["rounded"] + 1e-7
    assert info["polished"] < float(nothing.mean())


def test_fit_moves_toward_truth():
    patients = model.sample_patients(8, seed=4)
    log = sim.simulate(patients, sim.Clinician(), hours=12.0, seed=0, follow_up=0.0)
    past = jnp.stack([log.fluid_rate, log.vaso_rate], axis=-1)
    chart = patient.Chart.of(log)
    z0 = jnp.zeros((8, patient.N_Z))
    z = patient.fit(z0, past, chart, log.ticks, 150, 0.05)
    assert (
        patient.nll(z, past, chart, log.ticks).mean()
        < patient.nll(z0, past, chart, log.ticks).mean()
    )
    truth = patient.percentiles(patient.true_z(patients))
    err0 = np.abs(patient.percentiles(np.asarray(z0)) - truth).mean()
    err = np.abs(patient.percentiles(np.asarray(z)) - truth).mean()
    assert err < err0


def test_finer_plan_gives_the_same_doses():
    patients = model.sample_patients(3, seed=6)
    rng = np.random.default_rng(1)
    coarse = rng.integers(0, len(MENU), (3, TICKS // EVERY))
    fine = mpc.finer(coarse, MENU, EVERY)
    a = _played(patients, coarse)
    k = iter(range(fine.shape[1]))
    ctrl = sim.GridPolicy(
        lambda f: (MENU.fluid[fine[:, (i := next(k))]], MENU.vaso[fine[:, i]]), 1
    )
    b = sim.simulate(patients, ctrl, hours=HOURS, seed=0, follow_up=FOLLOW)
    np.testing.assert_array_equal(a.fluid_rate, b.fluid_rate)
    np.testing.assert_array_equal(a.vaso_rate, b.vaso_rate)
