"""Estimating a patient from the chart: the hidden state now, and the parameters.

A controller that plans with the true equations (`sepsis/policies/replan.py`) needs
the patient's state and parameters, and the chart shows neither: only noisy pressure
and lactate readings. An estimator fills that gap. All of them have one form, so the
controller does not know which one it holds:

    estimator.reset(n)                       before a run of n patients
    estimator(log, tick) -> (x, theta)       state (n, 6) and parameters at `tick`

Each patient is estimated from that patient's own chart; nothing is learned from
other patients. What is assumed known is the model's equations and how patients are
drawn (`model.sample_patients`): the ranges of the parameters and of the state on
admission, whose middle is "the average patient".

The unknowns are written in standard units, a vector z of 8 numbers that is zero for
the average patient: the severity and the extra volume lost on admission, then the
six parameters. `start_of` and `theta_of` turn z into a patient.

* `Fit`: the z whose simulated chart is closest to the readings so far, each weighted
  by its noise, plus a penalty on z itself. Least squares on the whole chart with the
  parameters as unknowns of their own and no noise in the model: "output noise"
  moving horizon estimation (Kuhl et al. 2011) with a window that never fills. The
  penalty stands for a Gaussian prior; ours are uniform or log-normal, so its shape
  is our choice. Gradient descent finds a z near its start, not surely the best.
* `Kalman`: an extended Kalman filter on the state joined with the parameters (joint
  estimation, Wan and van der Merwe 2000). The parameters get a little noise per
  tick, as that scheme needs; its size (`PARAM_NOISE`) is ours.
* `Known`: the true state, with the true or the average parameters. No real
  controller has it: these are reference rows.

A lactate result comes back 30 minutes after the sample was drawn. Both estimators
use it at the time it was drawn, once it is back (Kramer and Gesthuisen 2005); the
filter is rerun from admission at each call for that.

The sources were read by helper agents, not by the authors: see docs/decisions.md.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.evaluation.harness import SeedData
from sepsis.policies import mpc
from sepsis.sim import model, sim

# How `model.sample_patients` draws a patient. Uniform ranges, except `ec50`:
# (median, sd of its logarithm). A test checks these against the simulator.
RANGES = {
    "a_v": (8.0, 18.0),
    "leak": (0.5, 3.0),
    "growth": (0.1, 0.5),
    "recov": (0.03, 0.10),
    "t_abx": (2.0, 10.0),
}
EC50 = (0.15, 0.4)
SEVERITY, VOLUME_LOST = (0.25, 0.60), (0.0, 0.8)  # on admission
N_Z = 2 + len(model.PARAM_NAMES)
PARAM_NOISE = 1e-5  # variance per tick added to each parameter by the filter

type Patient = tuple[jax.Array, dict[str, jax.Array]]  # state (n, 6), parameters


class Estimator(Protocol):
    """What the replanning controller needs from an estimator."""

    def reset(self, n: int) -> None: ...

    def __call__(self, log: sim.Log, tick: int) -> Patient: ...


def bounds(params: bool = True) -> jax.Array:
    """The largest |z| of each unknown: the edge of a uniform range, three standard
    deviations for `ec50`. Without `params` the parameters stay at zero."""
    edge = [np.sqrt(3.0)] * 2 + [
        3.0 if k == "ec50" else np.sqrt(3.0) for k in model.PARAM_NAMES
    ]
    keep = [1.0, 1.0] + [float(params)] * len(model.PARAM_NAMES)
    return jnp.array(edge) * jnp.array(keep)


def _uniform(z: jax.Array, lo: float, hi: float) -> jax.Array:
    return (lo + hi) / 2 + (hi - lo) / np.sqrt(12.0) * z


def theta_of(z_params: jax.Array) -> dict[str, jax.Array]:
    """The parameters of one patient from their standard units, (6,)."""
    return {
        k: EC50[0] * jnp.exp(EC50[1] * z_params[i])
        if k == "ec50"
        else _uniform(z_params[i], *RANGES[k])
        for i, k in enumerate(model.PARAM_NAMES)
    }


def start_of(z: jax.Array) -> jax.Array:
    """The state on admission (6,) of the patient z, as `model.sample_patients`
    builds it: no edema or damage yet, lactate at its steady state."""
    theta = theta_of(z[2:])
    s0 = _uniform(z[0], *SEVERITY)
    v0 = -1.5 * s0 - _uniform(z[1], *VOLUME_LOST)
    preload = theta["a_v"] * (1.0 - jnp.exp(-v0 / 1.5))
    hypo = model.hypoperfusion(model.MAP_BASE + preload - model.VASODIL * s0)
    made = model.K_LAC_HYPO * hypo + model.K_LAC_SEV * s0
    return jnp.stack([v0, 0.0, 0.0, s0, 1.0 + made / model.K_LAC_CLEAR, 0.0])


def z_of(patients: model.Patients) -> np.ndarray:
    """The standard units (n, 8) of true patients: the inverse of the two above."""

    def standard(value: np.ndarray, lo: float, hi: float) -> np.ndarray:
        return (value - (lo + hi) / 2) / ((hi - lo) / np.sqrt(12.0))

    x0, theta = np.asarray(patients["x0"]), patients["theta"]
    z = [standard(x0[:, 3], *SEVERITY)]
    z.append(standard(-1.5 * x0[:, 3] - x0[:, 0], *VOLUME_LOST))
    for k in model.PARAM_NAMES:
        value = np.asarray(theta[k])
        if k == "ec50":
            z.append(np.log(value / EC50[0]) / EC50[1])
        else:
            z.append(standard(value, *RANGES[k]))
    return np.stack(z, axis=1)


def states(z: jax.Array, rates: jax.Array) -> jax.Array:
    """The states of the patient z at every tick, (ticks + 1, 6), under the rates
    given (ticks, 2). Integrated in 5-minute steps."""
    theta = theta_of(z[2:])

    def tick(x: jax.Array, inp: tuple[jax.Array, jax.Array]) -> tuple:
        j, u = inp
        x = mpc.hold(x, u, j * model.TICK, 1, model.TICK, theta)
        return x, x

    x0 = start_of(z)
    _, xs = jax.lax.scan(tick, x0, (jnp.arange(rates.shape[0]), rates))
    return jnp.concatenate([x0[None], xs])


def chart(log: sim.Log, tick: int) -> dict[str, jax.Array]:
    """What is on the chart at `tick`, as arrays over all ticks so one compiled
    function serves every call: the rates given, the pressure readings up to `tick`,
    and the lactate results back by then, each placed at the tick its sample was
    drawn. `*_ok` is 1 where there is a reading."""
    n, ticks = log.n, log.ticks
    drawn = np.full((n, ticks + 1), np.nan, np.float32)
    drawn[:, 0] = log.lact_obs[:, 0]  # the admission lactate is charted at once
    drawn[:, 1 : ticks + 1 - sim.LACT_DELAY] = log.lact_obs[:, 1 + sim.LACT_DELAY :]
    j = np.arange(ticks + 1)
    back = (j + sim.LACT_DELAY <= tick) | (j == 0)
    return {
        "rates": jnp.asarray(np.stack([log.fluid_rate, log.vaso_rate], axis=-1)),
        "map": jnp.asarray(np.nan_to_num(log.map_obs)),
        "map_ok": jnp.asarray(np.isfinite(log.map_obs) & (j <= tick), jnp.float32),
        "lactate": jnp.asarray(np.nan_to_num(drawn)),
        "lactate_ok": jnp.asarray(np.isfinite(drawn) & back, jnp.float32),
    }


def misfit(z: jax.Array, seen: dict[str, jax.Array]) -> jax.Array:
    """How far the patient z is from one patient's chart: squared errors of the
    readings over their noise variance, plus the squared distance of z from the
    average patient. Half of it, as a negative log posterior would be."""
    xs, theta = states(z, seen["rates"]), theta_of(z[2:])
    pressure = jax.vmap(lambda x: model.mean_arterial_pressure(x, theta))(xs)
    error = (seen["map_ok"] * (seen["map"] - pressure) ** 2).sum() / sim.MAP_NOISE**2
    lactate = seen["lactate_ok"] * (seen["lactate"] - xs[:, 4]) ** 2
    return 0.5 * (error + lactate.sum() / sim.LACT_NOISE**2 + (z**2).sum())


_states = jax.jit(jax.vmap(states))
_thetas = jax.jit(jax.vmap(theta_of))


class Fit:
    """The patient whose simulated chart is closest to the readings (`misfit`).

    Searched with `mpc.planner` from the average patient and from the last call's
    answer; the better of the two is kept. Without `params` only the state on
    admission is fitted and the parameters are the average patient's.
    """

    def __init__(self, params: bool = True, steps: int = 300) -> None:
        self.bound = bounds(params)
        # The planner searches in [0, hi]: shift z by its bound
        shifted = lambda v, seen: misfit(v - self.bound, seen)  # noqa: E731
        self.search = mpc.planner(shifted, 2 * self.bound, steps=steps, lr=0.05)

    def reset(self, n: int) -> None:
        self.z = jnp.zeros((n, N_Z))

    def __call__(self, log: sim.Log, tick: int) -> Patient:
        seen = chart(log, tick)
        starts = [self.z + self.bound, jnp.zeros_like(self.z) + self.bound]
        found, _ = mpc.from_starts(self.search, seen, starts)
        self.z = found - self.bound
        return _states(self.z, seen["rates"])[:, tick], _thetas(self.z[:, 2:])


def _filter(seen: dict[str, jax.Array], bound: jax.Array) -> jax.Array:
    """One patient: the filter's mean of [state (6), parameters (6, standard units)]
    after the readings of each tick, (ticks + 1, 12)."""

    def flow(a: jax.Array, u: jax.Array, t: jax.Array) -> jax.Array:
        x = mpc.hold(a[:6], u, t, 1, model.TICK, theta_of(a[6:]))
        return jnp.concatenate([x, a[6:]])

    def pressure(a: jax.Array) -> jax.Array:
        return model.mean_arterial_pressure(a[:6], theta_of(a[6:]))

    def reading(a: jax.Array, P: jax.Array, y: Any, ok: Any, h: Any, r: float) -> tuple:
        H = jax.grad(h)(a)
        S = H @ P @ H + r
        K = P @ H / S
        return (
            jnp.where(ok, a + K * (y - h(a)), a),
            jnp.where(ok, P - jnp.outer(K, K) * S, P),
        )

    noise = jnp.diag(jnp.concatenate([jnp.zeros(6), jnp.full(6, PARAM_NOISE)]))

    def tick(carry: tuple, inp: tuple) -> tuple:
        a, P = carry
        j, u, y_map, ok_map, y_lac, ok_lac = inp
        a, P = reading(a, P, y_map, ok_map, pressure, sim.MAP_NOISE**2)
        a, P = reading(a, P, y_lac, ok_lac, lambda a: a[4], sim.LACT_NOISE**2)
        a = a.at[6:].set(jnp.clip(a[6:], -bound[2:], bound[2:]))
        F = jax.jacfwd(flow)(a, u, j * model.TICK)
        return (flow(a, u, j * model.TICK), F @ P @ F.T + noise), a

    def first(z: jax.Array) -> jax.Array:
        return jnp.concatenate([start_of(z), z[2:]])

    # Before any reading: the average patient, uncertain as the ranges say
    J = jax.jacfwd(first)(jnp.zeros(N_Z))
    P0 = J @ J.T + 1e-9 * jnp.eye(12)
    ticks = seen["rates"].shape[0]
    rates = jnp.concatenate([seen["rates"], jnp.zeros((1, 2))])
    inputs = (jnp.arange(ticks + 1), rates) + tuple(
        seen[k] for k in ("map", "map_ok", "lactate", "lactate_ok")
    )
    return jax.lax.scan(tick, (first(jnp.zeros(N_Z)), P0), inputs)[1]


_filters = jax.jit(jax.vmap(_filter, (0, None)))


class Kalman:
    """Extended Kalman filter on the state joined with the parameters."""

    def __init__(self) -> None:
        self.bound = bounds()

    def reset(self, n: int) -> None:
        pass

    def __call__(self, log: sim.Log, tick: int) -> Patient:
        mean = _filters(chart(log, tick), self.bound)[:, tick]
        return mean[:, :6], _thetas(mean[:, 6:])


class Known:
    """The true state, with the true parameters or (`params=False`) the average
    patient's. A reference: the chart is not used."""

    def __init__(self, patients: model.Patients, params: bool = True) -> None:
        self.patients, self.params = patients, params

    def reset(self, n: int) -> None:
        self.x, self.tick = jnp.asarray(self.patients["x0"]), 0
        self.theta = {k: jnp.asarray(v) for k, v in self.patients["theta"].items()}

    def __call__(self, log: sim.Log, tick: int) -> Patient:
        for j in range(self.tick, tick):  # as the simulator integrates
            u = jnp.stack([log.fluid_rate[:, j], log.vaso_rate[:, j]], axis=1)
            self.x = model.batched_step(self.x, u, j * model.TICK, self.theta)
        self.tick = tick
        if self.params:
            return self.x, self.theta
        return self.x, _thetas(jnp.zeros((len(self.x), len(model.PARAM_NAMES))))


# The estimators a config can name (`estimate:` of the policy `mpc`)
ESTIMATORS: dict[str, Callable[[SeedData], Estimator]] = {
    "fit": lambda data: Fit(),
    "fit_state": lambda data: Fit(params=False),
    "kalman": lambda data: Kalman(),
    "true_state": lambda data: Known(data.test, params=False),
    "true": lambda data: Known(data.test),
}
