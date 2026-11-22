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

Three kinds of plan, each a special case of the one before, so its best cost can
never be the lower of the two:

1. any dose: any rates within the limits;
2. any dose at the clinician's pace: the vasopressor changes no faster from one block
   to the next than a `Pace` allows. Still a smooth problem: `planner` with `pace`;
3. clinician doses at the clinician's pace: also per block a 0.5 L bolus or none, and
   a vasopressor rate in steps of 0.05. Such choices cannot be nudged, so this last
   step is a heuristic: `to_clinician_doses` rounds a plan of kind 2, and `improver`
   then changes one block at a time and keeps what lowers the cost. Only the bolus
   rounding has a source (sum-up rounding: Sager, Bock, Diehl 2012); the rest is
   ours, and no bound on its distance from the best plan is known.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.sim import model, sim

# (one patient's blocks (n_blocks, 2), that patient's context) -> cost, a scalar
type Cost = Callable[[jax.Array, Any], jax.Array]
# (context of n patients, first guess (n, n_blocks, 2)) -> (blocks, costs (n,))
type Planner = Callable[[Any, jax.Array], tuple[jax.Array, jax.Array]]

ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.999, 1e-8

# Clinician doses: a block is one bolus long, the vasopressor moves in VASO_STEPs
BOLUS_RATE = model.BOLUS_VOLUME / (model.BOLUS_TICKS * model.TICK)  # L/h while it runs
MAX_LEVEL = round(sim.VASO_MAX / sim.VASO_STEP)


class Pace(NamedTuple):
    """The most the vasopressor may change from one block to the next, in VASO_STEPs.

    The defaults are the scripted clinician's moves at one reading (`sim.Clinician`):
    it raises the rate by one step, and by one more when the pressure is far below
    its target; it starts at 0.1, also one step more when far below; it weans one
    step at a time.
    """

    up: int = 2
    down: int = 1
    start: int = 3  # the largest first rate, from zero

    def nearest(self, before: jax.Array, want: jax.Array) -> jax.Array:
        """The level closest to `want` that may follow `before`."""
        most = jnp.where(before == 0, self.start, self.up)
        return jnp.clip(want, before - self.down, before + most)

    def allows(self, before: jax.Array, after: jax.Array) -> jax.Array:
        """Whether the level may go from `before` to `after` in one block."""
        return self.nearest(before, after) == after


CLINICIAN_PACE = Pace()
NO_PACE = Pace(MAX_LEVEL, MAX_LEVEL, MAX_LEVEL)  # the dose grid alone

# How a block can change: (switch the bolus or not, change of the vasopressor level);
# all but "leave it as it is"
CHOICES = jnp.array([(f, d) for d in (0.0, -1.0, 1.0) for f in (0.0, 1.0)][1:])


def paced(blocks: jax.Array, pace: Pace) -> jax.Array:
    """One patient's plan (n_blocks, 2) with the vasopressor slowed down to `pace`:
    block by block from zero, the rate closest to the plan's that the pace allows."""

    def step(before: jax.Array, want: jax.Array) -> tuple[jax.Array, jax.Array]:
        level = pace.nearest(before, want)
        return level, level

    _, level = jax.lax.scan(step, 0.0, blocks[:, 1] / sim.VASO_STEP)
    return blocks.at[:, 1].set(level * sim.VASO_STEP)


def planner(
    cost: Cost,
    hi: jax.Array,
    pace: Pace | None = None,
    steps: int = 1000,
    lr: float = 0.02,
) -> Planner:
    """Build the search for `cost`, compiled once and reused for every batch.

    `hi` holds the largest fluid and vasopressor rates; the smallest are zero. With
    `pace`, the vasopressor also changes no faster than it allows: after every step
    the plan is slowed down (`paced`), and the gradient knows it, so a block held
    back by the one before pushes on that one. The step size `lr` shrinks linearly
    to zero over `steps`, so the plan settles. Patients are independent: each one's
    blocks only move its own cost.
    """
    costs = jax.vmap(cost)

    def slow(blocks: jax.Array) -> jax.Array:
        return blocks if pace is None else jax.vmap(lambda b: paced(b, pace))(blocks)

    @jax.jit
    def plan(context: Any, blocks0: jax.Array) -> tuple[jax.Array, jax.Array]:
        grad = jax.grad(lambda blocks: costs(slow(blocks), context).sum())

        def step(carry: tuple[jax.Array, ...], i: jax.Array) -> tuple[tuple, None]:
            blocks, m, v = carry
            g = grad(blocks)
            m = ADAM_B1 * m + (1 - ADAM_B1) * g
            v = ADAM_B2 * v + (1 - ADAM_B2) * g**2
            m_hat = m / (1 - ADAM_B1 ** (i + 1))
            v_hat = v / (1 - ADAM_B2 ** (i + 1))
            move = lr * (1 - i / steps) * m_hat / (jnp.sqrt(v_hat) + ADAM_EPS)
            return (slow(jnp.clip(blocks - move, 0.0, hi)), m, v), None

        start, zeros = slow(jnp.clip(blocks0, 0.0, hi)), jnp.zeros_like(blocks0)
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
        blocks = jnp.where(better[:, None, None], other_blocks, blocks)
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

    def hold(x: jax.Array, u: jax.Array, t: jax.Array, n: int, h: float, theta: Any):
        """Hold the rates `u` from time `t` over `n` Runge-Kutta (RK4) steps of `h`."""

        def rk4(x: jax.Array, i: jax.Array) -> tuple[jax.Array, None]:
            ti = t + i * h
            k1 = model.dynamics(x, u, ti, theta)
            k2 = model.dynamics(x + 0.5 * h * k1, u, ti + 0.5 * h, theta)
            k3 = model.dynamics(x + 0.5 * h * k2, u, ti + 0.5 * h, theta)
            k4 = model.dynamics(x + h * k3, u, ti + h, theta)
            return x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), None

        return jax.lax.scan(rk4, x, jnp.arange(n))[0]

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


def clinician_blocks(bolus: jax.Array, level: jax.Array) -> jax.Array:
    """The rates of a clinician-dose plan, as blocks of `model.BOLUS_TICKS` ticks.

    `bolus` is 1 where a bolus runs and 0 elsewhere, `level` the vasopressor rate in
    VASO_STEPs; both (..., n_blocks). Returns (..., n_blocks, 2).
    """
    return jnp.stack([bolus * BOLUS_RATE, level * sim.VASO_STEP], axis=-1)


def to_clinician_doses(
    blocks: jax.Array, pace: Pace = CLINICIAN_PACE
) -> tuple[jax.Array, jax.Array]:
    """Round any-dose plans (n, n_blocks, 2) to clinician doses: `bolus` and `level`.

    Fluid: a bolus starts once the plan has given half a bolus more than the boluses
    so far, so the total volume is kept. Vasopressor: the nearest level, as close as
    `pace` allows from the previous level, starting from zero.
    """

    def step(carry: tuple[jax.Array, jax.Array], rates: jax.Array) -> tuple:
        owed, level = carry
        owed = owed + rates[:, 0] / BOLUS_RATE  # in boluses; a block is one bolus long
        bolus = (owed >= 0.5).astype(rates.dtype)
        want = jnp.round(rates[:, 1] / sim.VASO_STEP)
        level = pace.nearest(level, want)
        return (owed - bolus, level), (bolus, level)

    zeros = jnp.zeros(blocks.shape[0])
    _, (bolus, level) = jax.lax.scan(step, (zeros, zeros), jnp.swapaxes(blocks, 0, 1))
    return bolus.T, level.T


def improver(
    cost: Cost, pace: Pace = CLINICIAN_PACE, sweeps: int = 2
) -> Callable[..., tuple]:
    """Build the search over clinician doses for `cost`, compiled once.

    The search takes the context of n patients and their plans (`bolus`, `level`, as
    in `clinician_blocks`) and returns the improved plans and their costs (n,). It
    visits the blocks in order, `sweeps` times. At each block it tries every change
    of CHOICES that keeps the vasopressor within its limits and within `pace` of
    the blocks before and after, and takes the cheapest if it beats the plan as
    it stands. So the cost never rises.
    """

    def improve(context: Any, bolus: jax.Array, level: jax.Array) -> tuple:
        n_blocks = bolus.shape[0]

        def try_block(plan: tuple[jax.Array, ...], k: jax.Array) -> tuple:
            bolus, level, current = plan
            before = jnp.where(k > 0, level[k - 1], 0.0)

            def candidate(choice: jax.Array) -> tuple:
                new = level[k] + choice[1]
                after = jnp.where(k < n_blocks - 1, level[(k + 1) % n_blocks], new)
                allowed = (
                    (new >= 0)
                    & (new <= MAX_LEVEL)
                    & pace.allows(before, new)
                    & pace.allows(new, after)
                )
                b = bolus.at[k].set(jnp.abs(bolus[k] - choice[0]))
                lv = level.at[k].set(new)
                c = cost(clinician_blocks(b, lv), context)
                return b, lv, jnp.where(allowed, c, jnp.inf)

            b, lv, c = jax.vmap(candidate)(CHOICES)
            best = jnp.argmin(c)
            better = c[best] < current
            return (
                jnp.where(better, b[best], bolus),
                jnp.where(better, lv[best], level),
                jnp.where(better, c[best], current),
            ), None

        start = (bolus, level, cost(clinician_blocks(bolus, level), context))
        order = jnp.tile(jnp.arange(n_blocks), sweeps)
        return jax.lax.scan(try_block, start, order)[0]

    return jax.jit(jax.vmap(improve))


class OpenLoop:
    """Plays plans decided in advance: `blocks` (n, n_blocks, 2), `block_ticks` each."""

    def __init__(self, blocks: np.ndarray, block_ticks: int) -> None:
        self.rates = np.repeat(np.asarray(blocks, np.float32), block_ticks, axis=1)

    def reset(self, n: int, rng: np.random.Generator) -> None:
        assert n == self.rates.shape[0], "one plan per patient"

    def act(self, tick: int, log: sim.Log, charted: np.ndarray) -> sim.Rates:
        return self.rates[:, tick, 0], self.rates[:, tick, 1]
