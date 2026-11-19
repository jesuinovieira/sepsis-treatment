"""Continuous-time patient model (JAX).

Time is in hours, volumes in litres, pressures in mmHg, the vasopressor in
micrograms/kg/min. This is a teaching model with invented parameters. It has the
qualitative features that matter for the project and has not been fitted to patients.

State x = [V, E, c, s, L, D]
  V  effective circulating volume, relative to normal (L)
  E  fluid leaked to the tissues, i.e. edema (L)
  c  vasopressor effect (follows the infusion rate with a ~6 minute lag)
  s  severity of vasodilation, in [0, 1]; hidden from the controller
  L  blood lactate (mmol/L)
  D  accumulated organ damage; the cost of an episode is D at the final time

Controls u = [u_f, u_v]: fluid infusion rate (L/h), vasopressor rate.

Fluid leaves only as urine: the kidneys remove volume above normal, less when the
pressure is low. So V + E changes by the fluid given minus the urine.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

# Time grid
TICK = 1.0 / 12.0  # 5 minutes, the resolution of charting and of control changes
SUBSTEPS = 5  # RK4 substeps per tick (1 minute each)

MAP_TARGET = 65.0  # mmHg; hypoperfusion grows as the pressure falls below it

# Treatment unit, shared by the clinician, the table and deployed policies
BOLUS_VOLUME = 0.5  # L
BOLUS_TICKS = 6  # given over 30 minutes

# Fixed constants of the model
K_LEAK = 0.5  # 1/h, leak of volume above the equilibrium the vessels can hold
K_RESORB = 0.05  # 1/h, return of edema fluid to the circulation
TAU_C = 0.1  # h, vasopressor lag
MAP_BASE = 85.0
VASODIL = 40.0  # mmHg lost at s = 1
EMAX = 35.0  # mmHg, largest vasopressor effect
K_HYPO_S = 0.05  # hypotension makes the vasodilation worse
K_URINE = 0.2  # 1/h, removal of volume above normal when the kidneys are perfused
W_HYPO, W_EDEMA, W_VASO = 0.02, 0.006, 0.05  # damage weights
# Lactate: made by hypoperfusion and severity, cleared towards 1 mmol/L at about 14%/h
K_LAC_HYPO, K_LAC_SEV, K_LAC_CLEAR = 0.34, 0.26, 0.15

# Per-patient parameters, the keys of `theta` (drawn in `sample_patients`)
PARAM_NAMES = ("a_v", "leak", "ec50", "growth", "recov", "t_abx")


class Patients(TypedDict):
    """A batch of patients, from `sample_patients`."""

    theta: dict[str, np.ndarray]  # PARAM_NAMES -> (n,) float32
    x0: np.ndarray  # (n, 6) float32 initial states


def sample_patients(n: int, seed: int) -> Patients:
    """Draw `n` patients: parameters `theta` (dict of arrays) and initial states `x0`.

    Returns float32 numpy arrays: each `theta[k]` has shape (n,), `x0` shape (n, 6).
    """
    rng = np.random.default_rng(seed)
    theta = dict(
        a_v=rng.uniform(8.0, 18.0, n),  # how much pressure volume buys
        leak=rng.uniform(0.5, 3.0, n),  # extra capillary leak per unit severity
        ec50=0.15 * np.exp(0.4 * rng.standard_normal(n)),  # vasopressor sensitivity
        growth=rng.uniform(0.1, 0.5, n),  # 1/h, worsening before antibiotics act
        recov=rng.uniform(0.03, 0.10, n),  # 1/h, recovery once they act
        t_abx=rng.uniform(2.0, 10.0, n),  # h, when antibiotics take effect
    )

    # Admission: vasodilated, volume depleted, no damage yet. The shock began before
    # admission, so lactate starts at its steady state for this pressure and severity.
    s0 = rng.uniform(0.25, 0.60, n)
    v0 = -1.5 * s0 - rng.uniform(0.0, 0.8, n)  # already volume depleted
    map0 = MAP_BASE + theta["a_v"] * (1.0 - np.exp(-v0 / 1.5)) - VASODIL * s0
    h0 = 0.4 * np.logaddexp(0.0, (MAP_TARGET - map0) / 4.0)  # hypoperfusion, numpy
    l0 = 1.0 + (K_LAC_HYPO * h0 + K_LAC_SEV * s0) / K_LAC_CLEAR
    x0 = np.stack([v0, np.zeros(n), np.zeros(n), s0, l0, np.zeros(n)], axis=1)

    return dict(
        theta={k: v.astype(np.float32) for k, v in theta.items()},
        x0=x0.astype(np.float32),
    )


def mean_arterial_pressure(x: jax.Array, theta: Mapping[str, jax.Array]) -> jax.Array:
    """MAP (mmHg) of one patient: baseline, plus preload and vasopressor, minus vasodilation."""
    V, E, c, s, L, D = x
    # saturates: fluid helps less and less
    preload = theta["a_v"] * (1.0 - jnp.exp(-V / 1.5))
    # acidosis blunts the vasopressor
    ec50 = theta["ec50"] * (1.0 + 0.25 * jax.nn.relu(L - 2.0))
    pressor = EMAX * c / (ec50 + c + 1e-6)
    return MAP_BASE + preload - VASODIL * s + pressor


def hypoperfusion(map_: jax.Array) -> jax.Array:
    """Smooth measure of how far the pressure is below 65 mmHg."""
    return 0.4 * jax.nn.softplus((MAP_TARGET - map_) / 4.0)


def dynamics(
    x: jax.Array, u: jax.Array, t: float | jax.Array, theta: Mapping[str, jax.Array]
) -> jax.Array:
    """dx/dt of one patient. `x` has shape (6,), `u` shape (2,), `theta` is a dict of scalars."""
    V, E, c, s, L, D = x
    u_f, u_v = u

    map_ = mean_arterial_pressure(x, theta)
    h = hypoperfusion(map_)
    v_eq = -1.5 * s  # volume the leaky vessels can hold
    leak = K_LEAK * (1.0 + theta["leak"] * s) * _relu_smooth(V - v_eq)
    # Antibiotics switch on around t_abx, from 0 to 1 over about an hour
    abx = jax.nn.sigmoid((t - theta["t_abx"]) / 0.5)

    # Fluid enters the circulation, leaks into the tissues, slowly returns, and the
    # kidneys remove any excess
    dV = u_f - leak + K_RESORB * E - urine_output(V, map_)
    dE = leak - K_RESORB * E
    dc = (u_v - c) / TAU_C
    # Severity grows until antibiotics act, then recovers; hypotension worsens it
    ds = (
        theta["growth"] * s * (1.0 - s) * (1.0 - abx)
        - theta["recov"] * s * abx
        + K_HYPO_S * h * (1.0 - s)
    )
    # Lactate rises with hypoperfusion and severity, and is cleared towards 1 mmol/L
    dL = K_LAC_HYPO * h + K_LAC_SEV * s - K_LAC_CLEAR * (L - 1.0)
    # Damage from low pressure, edema above 1 L, and the vasopressor itself
    dD = W_HYPO * h**2 + W_EDEMA * jax.nn.relu(E - 1.0) + W_VASO * c**2
    return jnp.stack([dV, dE, dc, ds, dL, dD])


def urine_output(V: jax.Array, map_: jax.Array) -> jax.Array:
    """Urine (L/h): volume above normal, removed less when the pressure is low."""
    return K_URINE * jax.nn.sigmoid((map_ - MAP_TARGET) / 5.0) * _relu_smooth(V)


def tick_step(
    x: jax.Array, u: jax.Array, t: float | jax.Array, theta: Mapping[str, jax.Array]
) -> jax.Array:
    """Advance one patient by one 5-minute tick with the control held constant."""
    dt = TICK / SUBSTEPS

    # One classic Runge-Kutta (RK4) substep, from ti to ti + dt
    def rk4(x: jax.Array, i: jax.Array) -> tuple[jax.Array, None]:
        ti = t + i * dt
        k1 = dynamics(x, u, ti, theta)
        k2 = dynamics(x + 0.5 * dt * k1, u, ti + 0.5 * dt, theta)
        k3 = dynamics(x + 0.5 * dt * k2, u, ti + 0.5 * dt, theta)
        k4 = dynamics(x + dt * k3, u, ti + dt, theta)
        return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), None

    x, _ = jax.lax.scan(rk4, x, jnp.arange(SUBSTEPS))
    return x


def rollout(
    x0: jax.Array, u_seq: jax.Array, theta: Mapping[str, jax.Array], t0: float = 0.0
) -> jax.Array:
    """Differentiable rollout for one patient. Use this for MPC.

    `u_seq` has shape (n_ticks, 2), one control per tick. Returns the states after
    each tick, shape (n_ticks, 6).
    """

    def step(
        x: jax.Array, inp: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        i, u = inp
        x = tick_step(x, u, t0 + i * TICK, theta)
        return x, x

    _, xs = jax.lax.scan(step, x0, (jnp.arange(u_seq.shape[0]), u_seq))
    return xs


# Compiled versions over a batch of patients (time `t` shared), for the simulation loop
batched_step = jax.jit(jax.vmap(tick_step, in_axes=(0, 0, None, 0)))
batched_map = jax.jit(jax.vmap(mean_arterial_pressure, in_axes=(0, 0)))


def mortality(d_final: ArrayLike) -> np.ndarray:
    """Map final damage to a probability of death."""
    return 1.0 - np.exp(-np.asarray(d_final))


def _relu_smooth(z: jax.Array, beta: float = 10.0) -> jax.Array:
    """Smooth ReLU (softplus, sharper as `beta` grows), so the dynamics stay differentiable."""
    return jax.nn.softplus(beta * z) / beta
