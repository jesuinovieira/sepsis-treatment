"""Fitting the patient to the chart: decoding matches `sample_patients`, and the fit
moves toward the truth."""

import jax.numpy as jnp
import numpy as np

from sepsis.dynamics import patient
from sepsis.sim import model, sim


def test_decode_matches_sample_patients():
    patients = model.sample_patients(50, seed=3)
    x0, theta = patient.decode(jnp.asarray(patient.true_z(patients)))
    np.testing.assert_allclose(x0, patients["x0"], rtol=1e-4, atol=1e-4)
    for k in model.PARAM_NAMES:
        np.testing.assert_allclose(theta[k], patients["theta"][k], rtol=1e-4)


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
