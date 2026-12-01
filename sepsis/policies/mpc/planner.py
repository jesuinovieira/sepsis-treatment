"""What every MPC shares: the 12 actions, the clock and horizon, the cost of a plan
under the true model, and gradient search on relaxed plans.

A plan picks one of the learners' 12 actions (3 fluid x 4 vasopressor levels, with the
doses `binning.ActionCoder` gives them at 1 h) at each decision. The search relaxes each
decision to probabilities over the 12 actions and follows the gradient of the predicted
damage at the end of the follow-up (`optimize`); `search` turns the result into actions.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.evaluation.harness import SeedData
from sepsis.sim import binning, model, sim
from sepsis.sim.model import BOLUS_TICKS, BOLUS_VOLUME, TICK

PER_TICK = BOLUS_VOLUME / BOLUS_TICKS  # litres a running bolus gives in one tick
MENU_HOURS = 1.0  # the action levels and their doses: the learners' at 1 h

# A cost maps plans to predicted damage: cost(probs (n, K, 12), args) -> (n,), where
# `args` holds the arrays that change between decisions (patients, past, tick). Each
# cost function is compiled once, then reused at every decision.
type Cost = Callable[[jax.Array, Any], jax.Array]


@dataclass(frozen=True)
class Menu:
    """The 12 actions: litres of fluid given at the decision, vasopressor rate held."""

    fluid: np.ndarray  # (12,) whole boluses
    vaso: np.ndarray  # (12,)

    @classmethod
    def from_logs(cls, log: sim.Log, hours: float = MENU_HOURS) -> Menu:
        coder = binning.ActionCoder.fit(log, int(round(hours / TICK)))
        fl, va = coder.decode(np.arange(coder.n_actions))
        fluid = np.round(coder.fluid_rep[fl] / BOLUS_VOLUME) * BOLUS_VOLUME
        return cls(fluid.astype(np.float32), coder.vaso_rep[va].astype(np.float32))

    def __len__(self) -> int:
        return len(self.fluid)


# ---------------------------------------------------------------- the true model
def plan_rates(
    probs: jax.Array, menu: Menu, every: int, ticks: int, t: jax.Array, queue: jax.Array
) -> jax.Array:
    """Per-tick rates (ticks, 2) of one patient's plan from tick `t` on.

    `probs` (K, 12) holds each decision's action probabilities (one-hot for a plain
    plan); decision k is at tick k * every, and those before `t` are ignored. `queue`
    is the fluid (L) still queued at `t`. Fluid is the expected litres, given at the
    bolus rate after any fluid already queued, as `sim.GridPolicy` does.
    """
    k = probs.shape[0]
    at = jnp.arange(k) * every
    litres = jnp.where(at >= t, probs @ jnp.asarray(menu.fluid), 0.0)
    # the queue is counted in bolus ticks, so whole boluses stay exact in float32
    add = jnp.zeros(ticks).at[at].add(litres / PER_TICK).at[t].add(queue / PER_TICK)
    vaso = jnp.repeat(probs @ jnp.asarray(menu.vaso), every, total_repeat_length=ticks)

    def give(q: jax.Array, a: jax.Array) -> tuple[jax.Array, jax.Array]:
        q = q + a
        d = jnp.minimum(q, 1.0)
        return q - d, d * PER_TICK / TICK

    _, fluid = jax.lax.scan(give, jnp.zeros(()), add)
    return jnp.stack([fluid, vaso], axis=1)


def final_damage(
    x0: jax.Array, theta: dict[str, jax.Array], rates: jax.Array, follow: int
) -> jax.Array:
    """One patient's damage at the end of the follow-up, from admission under per-tick
    `rates` (ticks, 2), then `follow` ticks untreated, as `sim.simulate` runs it."""
    ticks = rates.shape[0]

    @jax.checkpoint  # recompute each tick in the backward pass: memory, not time
    def step(x: jax.Array, inp: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, None]:
        i, u = inp
        return model.tick_step(x, u, i * TICK, theta), None

    x, _ = jax.lax.scan(step, x0, (jnp.arange(ticks), rates))
    zero = jnp.zeros((follow, 2))
    x, _ = jax.lax.scan(step, x, (ticks + jnp.arange(follow), zero))
    return x[5]


def true_cost(
    probs: jax.Array,
    x0: jax.Array,
    theta: dict[str, jax.Array],
    past: jax.Array,
    t: jax.Array,
    queue: jax.Array,
    menu: Menu,
    every: int,
    follow: int,
) -> jax.Array:
    """Final damage of one patient: the rates given before tick `t` (`past`, shape
    (ticks, 2)), then the plan. The true model when x0 and theta are the patient's."""
    ticks = past.shape[0]
    planned = plan_rates(probs, menu, every, ticks, t, queue)
    rates = jnp.where((jnp.arange(ticks) < t)[:, None], past, planned)
    return final_damage(x0, theta, rates, follow)


def batch(patients: model.Patients) -> tuple[jax.Array, dict[str, jax.Array]]:
    """True patients as arrays: admission states (n, 6) and parameters."""
    return jnp.asarray(patients["x0"]), {
        k: jnp.asarray(v) for k, v in patients["theta"].items()
    }


@dataclass
class Setup:
    """What every planner shares: the menu, the clock, the horizon, and the cost of a
    plan under the true model, `true(probs, (x0, theta, past, t, queue))`."""

    menu: Menu
    every: int  # ticks between decisions
    ticks: int  # ticks in the stay
    follow: int  # ticks of untreated follow-up

    def __post_init__(self) -> None:
        f = jax.vmap(true_cost, in_axes=(0, 0, 0, 0, None, 0, None, None, None))
        menu, every, follow = self.menu, self.every, self.follow
        self.true: Cost = lambda p, args: f(p, *args, menu, every, follow)

    @classmethod
    def of(cls, data: SeedData, hours: float) -> Setup:
        """Clocks finer than the hour keep the hourly actions; coarser ones get the
        learners' actions at that window (doses per window are larger)."""
        return cls(
            Menu.from_logs(data.logs, max(hours, MENU_HOURS)),
            int(round(hours / TICK)),
            int(round(data.cfg["episode_hours"] / TICK)),
            int(round(data.cfg["follow_up_hours"] / TICK)),
        )

    @property
    def decisions(self) -> int:
        return -(-self.ticks // self.every)

    def dose(self, actions: np.ndarray) -> sim.Dose:
        return self.menu.fluid[actions], self.menu.vaso[actions]


# ---------------------------------------------------------------- gradient search
@functools.cache
def _adam(cost: Cost) -> Callable:
    """Jitted Adam step on the logits of relaxed plans under `cost`."""

    def total(z, args):
        c = cost(jax.nn.softmax(z, axis=-1), args)
        return c.sum(), c  # patients are independent: each gets its own gradient

    grad = jax.value_and_grad(total, has_aux=True)

    @jax.jit
    def adam(z, m, v, i, lr, args):
        (_, c), g = grad(z, args)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mh, vh = m / (1 - 0.9**i), v / (1 - 0.999**i)
        return z - lr * mh / (jnp.sqrt(vh) + 1e-8), m, v, c

    return adam


def optimize(
    cost: Cost, args: Any, logits: jax.Array, steps: int, lr: float
) -> tuple[jax.Array, jax.Array]:
    """Adam on the action logits (n, K, 12) of every patient at once; returns the
    logits and the relaxed cost (n,) at the last step."""
    adam = _adam(cost)
    m = v = jnp.zeros_like(logits)
    c = jnp.full(logits.shape[0], jnp.nan)
    for i in range(1, steps + 1):
        logits, m, v, c = adam(logits, m, v, jnp.asarray(i, float), lr, args)
    return logits, c
