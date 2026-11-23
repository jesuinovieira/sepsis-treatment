"""Planning with a patient model: search for the treatment with the lowest cost.

A plan is a table of `blocks`, shape (n_blocks, 2): the fluid rate (L/h) and the
vasopressor rate held over each block of time. A cost function scores one patient's
plan with a model. `planner` turns a cost into a search: gradient descent on the
blocks (Adam), clipped to the allowed rates after every step.

The search knows nothing about the model: anything differentiable in JAX with the
signature of `Cost` can be planned with. `true_damage` is the cost under the true
simulator (Q3); a learned model brings its own (Q4).

With the true model and the true state the dynamics hold no surprise, so one plan
over the whole episode is already the best any controller can do. `OpenLoop` plays
such a plan in the simulator.

The search is gradient descent, so it can stop short of the best plan, and nothing
here proves it did not. Two guards: `from_starts` runs it from several first guesses,
and `keep_best` hands a wider kind of plan every narrower plan found.

Plans over a few fixed actions cannot be nudged by a gradient: those are searched
in `sepsis/policies/search.py`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.sim import model, sim

# (one patient's blocks (n_blocks, 2), that patient's context) -> cost, a scalar
type Cost = Callable[[jax.Array, Any], jax.Array]
# (context of n patients, first guess (n, n_blocks, 2)) -> (blocks, costs (n,))
type Planner = Callable[[Any, jax.Array], tuple[jax.Array, jax.Array]]

ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.999, 1e-8

BOLUS_RATE = model.BOLUS_VOLUME / (model.BOLUS_TICKS * model.TICK)  # L/h while it runs


def planner(
    cost: Cost,
    hi: jax.Array,
    steps: int = 1000,
    lr: float = 0.02,
) -> Planner:
    """Build the search for `cost`, compiled once and reused for every batch.

    `hi` holds the largest fluid and vasopressor rates; the smallest are zero. The
    step size `lr` shrinks linearly to zero over `steps`, so the plan settles.
    Patients are independent: each one's blocks only move its own cost.
    """
    costs = jax.vmap(cost)

    @jax.jit
    def plan(context: Any, blocks0: jax.Array) -> tuple[jax.Array, jax.Array]:
        grad = jax.grad(lambda blocks: costs(blocks, context).sum())

        def step(carry: tuple[jax.Array, ...], i: jax.Array) -> tuple[tuple, None]:
            blocks, m, v = carry
            g = grad(blocks)
            m = ADAM_B1 * m + (1 - ADAM_B1) * g
            v = ADAM_B2 * v + (1 - ADAM_B2) * g**2
            m_hat = m / (1 - ADAM_B1 ** (i + 1))
            v_hat = v / (1 - ADAM_B2 ** (i + 1))
            move = lr * (1 - i / steps) * m_hat / (jnp.sqrt(v_hat) + ADAM_EPS)
            return (jnp.clip(blocks - move, 0.0, hi), m, v), None

        start, zeros = jnp.clip(blocks0, 0.0, hi), jnp.zeros_like(blocks0)
        (blocks, _, _), _ = jax.lax.scan(step, (start, zeros, zeros), jnp.arange(steps))
        return blocks, costs(blocks, context)

    return plan


def keep_best(*plans: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """Each patient's cheapest plan among several (blocks, costs) of the same patients.

    The search can stop short of the best plan. Running it again from another first
    guess and keeping the better result guards against that. A plan of a narrower
    kind can be passed as it is, since it is also a plan of the wider kind: the
    wider kind is then never the more costly of the two.
    """
    blocks, costs = plans[0]
    for other_blocks, other_costs in plans[1:]:
        better = other_costs < costs
        mine = better.reshape(-1, *[1] * (blocks.ndim - 1))  # one flag per patient
        blocks = jnp.where(mine, other_blocks, blocks)
        costs = jnp.where(better, other_costs, costs)
    return blocks, costs


def from_starts(
    plan: Planner, context: Any, starts: Sequence[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Run the search `plan` from each first guess and keep each patient's best.

    One first guess is not enough: from all zeros the search stopped well short on
    some patients (docs/decisions.md, 2026-11-21). `log_blocks` of the clinician's
    own treatment and a small constant dose are good guesses to include.
    """
    return keep_best(*(plan(context, start) for start in starts))


def log_blocks(log: sim.Log, block_ticks: int) -> jax.Array:
    """The treatment in a log as a plan (n, n_blocks, 2): mean rates over each block."""
    n = log.fluid_rate.shape[0]
    rates = np.stack([log.fluid_rate, log.vaso_rate], axis=-1)
    return jnp.asarray(rates.reshape(n, -1, block_ticks, 2).mean(axis=2), jnp.float32)


def hold(
    x: jax.Array, u: jax.Array, t: jax.Array, n: int, h: float, theta: Any
) -> jax.Array:
    """The true state after holding the rates `u` from time `t` over `n`
    Runge-Kutta (RK4) steps of `h` hours."""

    def rk4(x: jax.Array, i: jax.Array) -> tuple[jax.Array, None]:
        ti = t + i * h
        k1 = model.dynamics(x, u, ti, theta)
        k2 = model.dynamics(x + 0.5 * h * k1, u, ti + 0.5 * h, theta)
        k3 = model.dynamics(x + 0.5 * h * k2, u, ti + 0.5 * h, theta)
        k4 = model.dynamics(x + h * k3, u, ti + h, theta)
        return x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), None

    return jax.lax.scan(rk4, x, jnp.arange(n))[0]


def true_damage(
    block_ticks: int,
    tail_ticks: int,
    dt: float = model.TICK / model.SUBSTEPS,
    tail_dt: float = model.TICK / model.SUBSTEPS,
) -> Cost:
    """Cost under the true model: the damage after the plan and an untreated tail.

    Each block lasts `block_ticks` ticks; the tail of `tail_ticks` ticks counts the
    harm a plan leaves behind (edema), as the follow-up does in the score. The
    context is one patient of `true_context`.

    `dt` and `tail_dt` are the time steps (hours) of the integration during the plan
    and during the tail. The defaults are the simulator's own, one minute. Larger
    steps make a search much faster at the price of a slightly different cost: score
    the plan it finds with the defaults, or in the simulator. Neither step may
    exceed a tick (5 minutes): beyond that the vasopressor lag (`model.TAU_C`,
    6 minutes) makes the integration unstable, and a 15-minute tail gave NaN.
    """
    if max(dt, tail_dt) > model.TICK + 1e-9:
        raise ValueError("dt and tail_dt must be at most one tick (model.TICK)")

    per_tick = round(model.TICK / dt)
    tail_steps = round(tail_ticks * model.TICK / tail_dt)

    def cost(blocks: jax.Array, context: dict[str, Any]) -> jax.Array:
        theta, t0 = context["theta"], context["t0"]
        rates = jnp.repeat(blocks, block_ticks, axis=0)  # one row per tick

        def tick(x: jax.Array, inp: tuple[jax.Array, jax.Array]) -> tuple:
            i, u = inp
            return hold(x, u, t0 + i * model.TICK, per_tick, dt, theta), None

        ticks = rates.shape[0]
        x, _ = jax.lax.scan(tick, context["x0"], (jnp.arange(ticks), rates))
        end = t0 + ticks * model.TICK
        return hold(x, jnp.zeros(2), end, tail_steps, tail_dt, theta)[5]

    return cost


def true_context(patients: model.Patients, t0: float = 0.0) -> dict[str, Any]:
    """What `true_damage` needs to know: the true state at `t0` and the parameters."""
    n = patients["x0"].shape[0]
    return {
        "x0": jnp.asarray(patients["x0"]),
        "theta": {k: jnp.asarray(v) for k, v in patients["theta"].items()},
        "t0": jnp.full(n, t0),
    }


class OpenLoop:
    """Plays plans decided in advance: `blocks` (n, n_blocks, 2), `block_ticks` each."""

    def __init__(self, blocks: np.ndarray, block_ticks: int) -> None:
        self.rates = np.repeat(np.asarray(blocks, np.float32), block_ticks, axis=1)

    def reset(self, n: int, rng: np.random.Generator) -> None:
        assert n == self.rates.shape[0], "one plan per patient"

    def act(self, tick: int, log: sim.Log, charted: np.ndarray) -> sim.Rates:
        return self.rates[:, tick, 0], self.rates[:, tick, 1]
