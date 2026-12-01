"""Fit the hidden patient to the chart, with the simulator's own equations (Q3, MPC on
the chart).

The unknowns are what `model.sample_patients` draws: the 6 parameters, the admission
severity and the admission volume deficit (8 numbers). The rest of the admission state
follows from them (no edema, no vasopressor, no damage, lactate at its steady state),
so the fit uses the simulator's admission model as well as its dynamics.

Each number is written as an unconstrained z, with the prior of `sample_patients`:
uniform ranges through a sigmoid (z is then logistic), the vasopressor sensitivity
through its log-normal (z is then standard normal). The fit is the most probable z
given the readings so far (maximum a posteriori): the prior plus the squared reading
errors, scaled by the charting noise. It ignores when readings were taken, which also
carries information (rechecks follow low readings).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.sim import model, sim

# z's coordinates: (name, low, high) for uniform priors, or (name, None, None) for ec50
Z_SPEC = (
    ("a_v", 8.0, 18.0),
    ("leak", 0.5, 3.0),
    ("ec50", None, None),  # 0.15 * exp(0.4 z)
    ("growth", 0.1, 0.5),
    ("recov", 0.03, 0.10),
    ("t_abx", 2.0, 10.0),
    ("s0", 0.25, 0.60),  # admission severity
    ("v_deficit", 0.0, 0.8),  # admission volume below -1.5 * s0
)
Z_NAMES = tuple(name for name, _, _ in Z_SPEC)
N_Z = len(Z_SPEC)
EC50_MEDIAN, EC50_SPREAD = 0.15, 0.4


def _values(z: jax.Array) -> dict[str, jax.Array]:
    out = {}
    for i, (name, lo, hi) in enumerate(Z_SPEC):
        if lo is None:
            out[name] = EC50_MEDIAN * jnp.exp(EC50_SPREAD * z[..., i])
        else:
            out[name] = lo + (hi - lo) * jax.nn.sigmoid(z[..., i])
    return out


def decode(z: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
    """z (..., 8) -> admission state x0 (..., 6) and parameters theta, as
    `model.sample_patients` builds them."""
    v = _values(z)
    theta = {k: v[k] for k in model.PARAM_NAMES}
    s0 = v["s0"]
    v0 = -1.5 * s0 - v["v_deficit"]
    zero = jnp.zeros_like(s0)
    x = jnp.stack([v0, zero, zero, s0, zero, zero], axis=-1)
    map0 = model.mean_arterial_pressure(jnp.moveaxis(x, -1, 0), theta)  # c = 0
    l0 = (
        1.0
        + (model.K_LAC_HYPO * model.hypoperfusion(map0) + model.K_LAC_SEV * s0)
        / model.K_LAC_CLEAR
    )
    return x.at[..., 4].set(l0), theta


def true_z(patients: model.Patients) -> np.ndarray:
    """The z (n, 8) of simulated patients: the answer a perfect fit would give."""
    th, x0 = patients["theta"], patients["x0"].astype(np.float64)
    vals = {k: np.asarray(th[k], np.float64) for k in model.PARAM_NAMES}
    vals["s0"] = x0[:, 3]
    vals["v_deficit"] = -1.5 * x0[:, 3] - x0[:, 0]
    cols = []
    for name, lo, hi in Z_SPEC:
        if lo is None:
            cols.append(np.log(vals[name] / EC50_MEDIAN) / EC50_SPREAD)
        else:
            u = np.clip((vals[name] - lo) / (hi - lo), 1e-6, 1 - 1e-6)
            cols.append(np.log(u / (1 - u)))
    return np.stack(cols, axis=1).astype(np.float32)


def percentiles(z: np.ndarray) -> np.ndarray:
    """Where each number sits in its prior, in [0, 1]: errors in these units compare
    across parameters (a guess at the prior median is off by 0.25 on average)."""
    from math import erf, sqrt

    z = np.asarray(z, np.float64)
    out = 1.0 / (1.0 + np.exp(-z))
    i = Z_NAMES.index("ec50")
    out[..., i] = 0.5 * (1.0 + np.vectorize(erf)(z[..., i] / sqrt(2.0)))
    return out


def prior_nll(z: jax.Array) -> jax.Array:
    """Minus the log prior density of one z (8,), up to a constant."""
    logistic = z + 2.0 * jax.nn.softplus(-z)
    normal = 0.5 * z * z
    is_normal = jnp.array([lo is None for _, lo, _ in Z_SPEC])
    return jnp.where(is_normal, normal, logistic).sum()


class Chart(NamedTuple):
    """The readings of a batch of patients, NaN-free: values and masks (n, ticks + 1)."""

    map_obs: jax.Array
    map_seen: jax.Array
    lact_obs: jax.Array
    lact_seen: jax.Array

    @classmethod
    def of(cls, log: sim.Log) -> Chart:
        m, la = log.map_obs, log.lact_obs
        return cls(
            jnp.asarray(np.nan_to_num(m)),
            jnp.asarray(~np.isnan(m)),
            jnp.asarray(np.nan_to_num(la)),
            jnp.asarray(~np.isnan(la)),
        )


def chart_nll(
    z: jax.Array,
    past: jax.Array,
    map_obs: jax.Array,
    map_seen: jax.Array,
    lact_obs: jax.Array,
    lact_seen: jax.Array,
    upto: jax.Array,
) -> jax.Array:
    """Minus the log posterior of one patient's z given its readings up to tick `upto`.

    `past` (ticks, 2) holds the rates given; only those before `upto` matter. A
    pressure charted at tick j reads the state at j; a lactate result at j > 0 was
    drawn at its order, `sim.LACT_DELAY` ticks earlier (at admission, at once).
    """
    x0, theta = decode(z)
    ticks = past.shape[0]

    @jax.checkpoint
    def step(
        x: jax.Array, inp: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        i, u = inp
        x = model.tick_step(x, u, i * model.TICK, theta)
        return x, x

    _, xs = jax.lax.scan(step, x0, (jnp.arange(ticks), past))
    states = jnp.concatenate([x0[None], xs], axis=0)  # (ticks + 1, 6), state at tick j
    map_pred = jax.vmap(model.mean_arterial_pressure, in_axes=(0, None))(states, theta)
    j = jnp.arange(ticks + 1)
    drawn = jnp.maximum(j - sim.LACT_DELAY, 0)
    lact_pred = states[drawn, 4]
    known = j <= upto
    r_map = jnp.where(map_seen & known, (map_obs - map_pred) / sim.MAP_NOISE, 0.0)
    r_lact = jnp.where(lact_seen & known, (lact_obs - lact_pred) / sim.LACT_NOISE, 0.0)
    return 0.5 * (r_map**2).sum() + 0.5 * (r_lact**2).sum() + prior_nll(z)


_batched_nll = jax.vmap(chart_nll, in_axes=(0, 0, 0, 0, 0, 0, None))


@jax.jit
def _fit_step(z, m, v, i, past, chart, upto, lr):
    def total(z):
        return _batched_nll(z, past, *chart, upto).sum()

    g = jax.grad(total)(z)
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g * g
    mh, vh = m / (1 - 0.9**i), v / (1 - 0.999**i)
    return z - lr * mh / (jnp.sqrt(vh) + 1e-8), m, v


def fit(
    z: jax.Array, past: jax.Array, chart: Chart, upto: int, steps: int, lr: float
) -> jax.Array:
    """Most probable z (n, 8) given the readings up to tick `upto`, by Adam from `z`
    (warm-started from the last fit). Patients are independent."""
    m = v = jnp.zeros_like(z)
    t = jnp.asarray(upto)
    for i in range(1, steps + 1):
        z, m, v = _fit_step(z, m, v, i, past, chart, t, lr)
    return z


def nll(z: jax.Array, past: jax.Array, chart: Chart, upto: int) -> jax.Array:
    """Minus the log posterior of each patient's z (n,), for checks."""
    return jax.jit(_batched_nll)(z, past, *chart, jnp.asarray(upto))
