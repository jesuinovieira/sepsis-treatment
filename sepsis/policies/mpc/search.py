"""From a relaxed plan to the 12 actions: round to the nearest doses, then polish.

`plan` is the whole search: gradient descent on the relaxed plan (`planner.optimize`),
rounding (`nearest`), then polish (`polish`): try all 12 actions at one decision, the
others fixed, keep the best, decision after decision. Polishing is greedy descent: it
stops at a plan no single change improves, which need not be the best plan.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.policies.mpc.planner import Cost, Menu, Setup, optimize
from sepsis.sim.model import BOLUS_VOLUME


def nearest(menu: Menu, logits: jax.Array) -> jax.Array:
    """Round a relaxed plan to the action nearest its expected doses (fluid in
    boluses, vasopressor in steps of 0.2): the relaxed plan means those doses, while
    its most likely action can be far from them."""
    p = jax.nn.softmax(logits, axis=-1)
    fl, va = jnp.asarray(menu.fluid), jnp.asarray(menu.vaso)
    f, v = p @ fl, p @ va
    d = ((f[..., None] - fl) / BOLUS_VOLUME) ** 2 + ((v[..., None] - va) / 0.2) ** 2
    return d.argmin(-1)


@functools.cache
def _discrete(cost: Cost, n_actions: int) -> tuple[Callable, Callable]:
    """Jitted: one polish step at a decision, and the cost of discrete plans."""

    @jax.jit
    def best_at(actions, k, args):
        def with_action(a):
            return cost(jax.nn.one_hot(actions.at[:, k].set(a), n_actions), args)

        costs = jax.vmap(with_action)(jnp.arange(n_actions))  # (12, n)
        current = jnp.take_along_axis(costs, actions[None, :, k], axis=0)[0]
        # keep the current action unless another is strictly better
        keep = costs.min(axis=0) >= current
        return actions.at[:, k].set(jnp.where(keep, actions[:, k], costs.argmin(0)))

    @jax.jit
    def evaluate(actions, args):
        return cost(jax.nn.one_hot(actions, n_actions), args)

    return best_at, evaluate


def polish(
    cost: Cost, args: Any, actions: jax.Array, decisions: range, n_actions: int
) -> jax.Array:
    """Improve a discrete plan (n, K) one decision at a time: try all actions at each
    of `decisions`, the others fixed, and keep the best. Never makes the plan worse."""
    best_at, _ = _discrete(cost, n_actions)
    for k in decisions:
        actions = best_at(actions, jnp.asarray(k), args)
    return actions


def evaluate(cost: Cost, args: Any, actions: jax.Array, n_actions: int) -> jax.Array:
    """Cost (n,) of discrete plans (n, K)."""
    return _discrete(cost, n_actions)[1](actions, args)


def plan(
    st: Setup,
    cost: Cost,
    args: Any,
    logits: jax.Array,
    steps: int,
    lr: float,
    decisions: range,
    sweeps: int,
) -> tuple[jax.Array, dict[str, float]]:
    """A plan from scratch: relax, round to the nearest doses, polish `decisions`
    `sweeps` times. Returns the actions (n, K) and the mean cost after each stage.

    Polishing is what makes the plan good: the relaxed plan mixes actions, and even
    rounded to the nearest doses it can be far worse than either (a little fluid every
    hour becomes a bolus every hour)."""
    a = len(st.menu)
    logits, relaxed = optimize(cost, args, logits, steps, lr)
    actions = nearest(st.menu, logits)
    rounded = evaluate(cost, args, actions, a)
    for _ in range(sweeps):
        actions = polish(cost, args, actions, decisions, a)
    final = evaluate(cost, args, actions, a)
    info = {
        "relaxed": float(relaxed.mean()),
        "rounded": float(rounded.mean()),
        "polished": float(final.mean()),
    }
    return actions, info


def finer(coarse: np.ndarray, menu: Menu, ratio: int) -> np.ndarray:
    """A plan (n, K) on a clock `ratio` times finer that gives the same doses: each
    action at the first fine decision, then the same vasopressor and no new fluid."""
    no_fluid = np.array(
        [np.flatnonzero((menu.fluid == 0) & (menu.vaso == v))[0] for v in menu.vaso]
    )
    fine = np.repeat(coarse, ratio, axis=1)
    later = np.arange(fine.shape[1]) % ratio != 0
    fine[:, later] = no_fluid[fine[:, later]]
    return fine
