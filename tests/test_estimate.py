"""Estimators: the assumed ranges are the simulator's, the chart holds nothing from
the future, and a patient estimated from the chart is closer to the truth than the
average patient."""

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.policies import estimate
from sepsis.sim import model, sim

HOURS = 12.0


def _run(n: int, seed: int) -> tuple[model.Patients, sim.Log]:
    patients = model.sample_patients(n, seed=seed)
    return patients, sim.simulate(patients, sim.Clinician(eps=0.0), HOURS, 0, 0.0)


def test_the_ranges_are_those_the_simulator_draws_from():
    patients = model.sample_patients(20_000, seed=0)
    z = estimate.z_of(patients)
    np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=0.03)
    np.testing.assert_allclose(z.std(axis=0), 1.0, atol=0.03)
    assert (np.abs(z) <= np.asarray(estimate.bounds()) + 1e-3).mean() > 0.99
    again = jax.vmap(estimate.start_of)(jnp.asarray(z[:100]))
    np.testing.assert_allclose(again, patients["x0"][:100], atol=1e-4)


def test_the_chart_holds_nothing_from_the_future():
    _, log = _run(8, seed=1)
    tick = 60
    seen = estimate.chart(log, tick)
    assert not np.asarray(seen["map_ok"])[:, tick + 1 :].any()
    # A lactate drawn at tick j is back LACT_DELAY ticks later, except on admission
    drawn = np.asarray(seen["lactate_ok"])
    assert drawn[:, 0].all()
    assert not drawn[:, tick - sim.LACT_DELAY + 1 :].any()
    j = np.flatnonzero(drawn[0, 1:]) + 1
    np.testing.assert_allclose(
        np.asarray(seen["lactate"])[0, j], log.lact_obs[0, j + sim.LACT_DELAY]
    )


def test_estimates_from_the_chart_beat_the_average_patient():
    patients, log = _run(8, seed=2)
    tick = log.ticks
    rates = jnp.asarray(np.stack([log.fluid_rate, log.vaso_rate], axis=-1))
    paths = jax.vmap(estimate.states)
    truth = np.asarray(paths(jnp.asarray(estimate.z_of(patients)), rates))[:, tick]
    average = np.asarray(paths(jnp.zeros((8, estimate.N_Z)), rates))[:, tick]

    def error(x: np.ndarray) -> float:  # of the severity now
        return float(np.sqrt(((np.asarray(x)[:, 3] - truth[:, 3]) ** 2).mean()))

    for estimator in (estimate.Fit(steps=150), estimate.Kalman()):
        estimator.reset(8)
        x, theta = estimator(log, tick)
        assert error(x) < 0.5 * error(average)
        assert set(theta) == set(model.PARAM_NAMES)

    only_state = estimate.Fit(params=False, steps=150)
    only_state.reset(8)
    _, theta = only_state(log, tick)
    np.testing.assert_allclose(theta["a_v"], 13.0, atol=1e-5)

    known = estimate.Known(patients)
    known.reset(8)
    x, theta = known(log, tick)
    np.testing.assert_allclose(x, truth, atol=0.02)  # 1-minute against 5-minute steps
    np.testing.assert_allclose(theta["ec50"], patients["theta"]["ec50"])
