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
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

TICK = 1.0 / 12.0  # 5 minutes, the resolution of charting and of control changes
SUBSTEPS = 5  # RK4 substeps per tick (1 minute each)
MAP_TARGET = 65.0

# Fixed constants of the model.
K_LEAK = 0.5  # 1/h, leak of volume above the equilibrium the vessels can hold
K_RESORB = 0.05  # 1/h, return of edema fluid to the circulation
TAU_C = 0.1  # h, vasopressor lag
MAP_BASE = 85.0
VASODIL = 40.0  # mmHg lost at s = 1
EMAX = 35.0  # mmHg, largest vasopressor effect
K_HYPO_S = 0.05  # hypotension makes the vasodilation worse
W_HYPO, W_EDEMA, W_VASO = 0.02, 0.006, 0.05  # damage weights

PARAM_NAMES = ("a_v", "leak", "ec50", "growth", "recov", "t_abx")


def sample_patients(n: int, seed: int) -> dict:
    """Draw patient parameters and initial states. Returns numpy arrays of length n."""
    rng = np.random.default_rng(seed)
    theta = dict(
        a_v=rng.uniform(8.0, 18.0, n),  # how much pressure volume buys
        leak=rng.uniform(0.5, 3.0, n),  # extra capillary leak per unit severity
        ec50=0.15 * np.exp(0.4 * rng.standard_normal(n)),  # vasopressor sensitivity
        growth=rng.uniform(0.1, 0.5, n),  # 1/h, worsening before antibiotics act
        recov=rng.uniform(0.03, 0.10, n),  # 1/h, recovery once they act
        t_abx=rng.uniform(2.0, 10.0, n),  # h, when antibiotics take effect
    )
    s0 = rng.uniform(0.25, 0.60, n)
    v0 = -1.5 * s0 - rng.uniform(0.0, 0.8, n)  # already volume depleted
    x0 = np.stack(
        [v0, np.zeros(n), np.zeros(n), s0, 1.0 + 2.0 * s0, np.zeros(n)], axis=1
    )
    return dict(
        theta={k: v.astype(np.float32) for k, v in theta.items()},
        x0=x0.astype(np.float32),
    )


def _relu_smooth(z, beta=10.0):
    return jax.nn.softplus(beta * z) / beta


def hypoperfusion(map_):
    """Smooth measure of how far the pressure is below 65 mmHg."""
    return 0.4 * jax.nn.softplus((MAP_TARGET - map_) / 4.0)


def mean_arterial_pressure(x, theta):
    V, E, c, s, L, D = x
    preload = theta["a_v"] * (
        1.0 - jnp.exp(-V / 1.5)
    )  # saturates: fluid helps less and less
    ec50 = theta["ec50"] * (
        1.0 + 0.25 * jax.nn.relu(L - 2.0)
    )  # acidosis blunts the vasopressor
    pressor = EMAX * c / (ec50 + c + 1e-6)
    return MAP_BASE + preload - VASODIL * s + pressor


def dynamics(x, u, t, theta):
    """dx/dt. `x` has shape (6,), `u` shape (2,), `theta` is a dict of scalars."""
    V, E, c, s, L, D = x
    u_f, u_v = u
    map_ = mean_arterial_pressure(x, theta)
    h = hypoperfusion(map_)
    v_eq = -1.5 * s  # volume the leaky vessels can hold
    leak = K_LEAK * (1.0 + theta["leak"] * s) * _relu_smooth(V - v_eq)
    abx = jax.nn.sigmoid((t - theta["t_abx"]) / 0.5)
    dV = u_f - leak + K_RESORB * E
    dE = leak - K_RESORB * E
    dc = (u_v - c) / TAU_C
    ds = (
        theta["growth"] * s * (1.0 - s) * (1.0 - abx)
        - theta["recov"] * s * abx
        + K_HYPO_S * h * (1.0 - s)
    )
    dL = 0.8 * h + 0.6 * s - 0.35 * (L - 1.0)
    dD = W_HYPO * h**2 + W_EDEMA * jax.nn.relu(E - 1.0) + W_VASO * c**2
    return jnp.stack([dV, dE, dc, ds, dL, dD])


def tick_step(x, u, t, theta):
    """Advance one patient by one 5-minute tick with the control held constant."""
    dt = TICK / SUBSTEPS

    def rk4(x, i):
        ti = t + i * dt
        k1 = dynamics(x, u, ti, theta)
        k2 = dynamics(x + 0.5 * dt * k1, u, ti + 0.5 * dt, theta)
        k3 = dynamics(x + 0.5 * dt * k2, u, ti + 0.5 * dt, theta)
        k4 = dynamics(x + dt * k3, u, ti + dt, theta)
        return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), None

    x, _ = jax.lax.scan(rk4, x, jnp.arange(SUBSTEPS))
    return x


def rollout(x0, u_seq, theta, t0=0.0):
    """Differentiable rollout for one patient. `u_seq` has shape (n_ticks, 2).
    Returns the states after each tick, shape (n_ticks, 6). Use this for MPC."""

    def step(x, inp):
        i, u = inp
        x = tick_step(x, u, t0 + i * TICK, theta)
        return x, x

    _, xs = jax.lax.scan(step, x0, (jnp.arange(u_seq.shape[0]), u_seq))
    return xs


batched_step = jax.jit(jax.vmap(tick_step, in_axes=(0, 0, None, 0)))
batched_map = jax.jit(jax.vmap(mean_arterial_pressure, in_axes=(0, 0)))


def mortality(d_final):
    """Map final damage to a probability of death."""
    return 1.0 - np.exp(-np.asarray(d_final))
