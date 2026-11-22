"""Search over plans made of a few actions per decision, with the true model.

A plan is one action index per decision window; an action is a row of `rates`
(`level_rates`): what is given over the half-hour blocks of a window. Gradient
descent cannot be used: the choices are discrete.

`best_plans` is branch and bound (Poole and Mackworth, Artificial Intelligence, 3rd
ed., section 3.6.2). Damage never decreases (`model.dynamics`), so the damage of a
partial plan is a lower bound on the damage of every plan that starts with it; a
partial plan whose damage already reaches the bound, the damage of a plan in hand, is
dropped. The book searches depth first; here all partial plans of the same length
are handled together, which suits arrays and changes nothing in the rule. A search
that drops nothing else has found the best plan.

The tree can be too large. `cap` limits the partial plans kept per patient and
length to those with the least damage so far; a patient whose tree was cut that way
is not `proven`. The first, narrow pass is only a way to get a bound: ours, with no
source and no guarantee. A later pass that fits within its cap proves the result
whatever the bound came from.

`descend` is greedy descent (same book, section 4.6.1): change one decision at a
time and keep what lowers the damage. It stops at a plan no single change improves,
which need not be the best plan.

Damage here is integrated in 5-minute steps, within about 0.001 of the simulator's.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.policies import mpc
from sepsis.sim import binning, model

SUB = model.BOLUS_TICKS  # ticks per block of a plan: one bolus
CHUNK = 4096  # partial plans expanded per call, so arrays keep one shape


def level_rates(coder: binning.ActionCoder) -> np.ndarray:
    """The rates of each action of `coder` over the blocks of its window, (A, S, 2).

    As `sim.GridPolicy` plays an action: the fluid as back-to-back boluses from the
    start of the window, the vasopressor held throughout.
    """
    blocks = coder.window // SUB
    rates = np.zeros((coder.n_actions, blocks, 2), np.float32)
    fluid, vaso = coder.dose(np.arange(coder.n_actions))
    boluses = np.round(fluid / model.BOLUS_VOLUME).astype(int)
    if boluses.max() > blocks:
        raise ValueError("a fluid level does not fit in its window")
    for a in range(coder.n_actions):
        rates[a, : boluses[a], 0] = mpc.BOLUS_RATE
        rates[a, :, 1] = vaso[a]
    return rates


def plan_blocks(rates: np.ndarray, plans: np.ndarray) -> np.ndarray:
    """Plans (..., n_windows) of action indices as blocks (..., n_blocks, 2) of SUB ticks."""
    return rates[plans].reshape(*plans.shape[:-1], -1, 2)


def _window(x: jax.Array, rates: jax.Array, t: jax.Array, theta: Any) -> jax.Array:
    """The true state after one window of `rates` (S, 2) from time `t`."""

    def block(x: jax.Array, inp: tuple[jax.Array, jax.Array]) -> tuple:
        i, u = inp
        start = t + i * SUB * model.TICK
        return mpc.hold(x, u, start, SUB, model.TICK, theta), None

    return jax.lax.scan(block, x, (jnp.arange(rates.shape[0]), rates))[0]


# (nodes, 6), (A, S, 2), time, theta per node -> (nodes, A, 6)
_expand = jax.jit(
    jax.vmap(jax.vmap(_window, (None, 0, None, None)), (0, None, None, 0))
)


@cache
def _tail(tail_ticks: int) -> Any:
    """(nodes, 6), time, theta per node -> damage after an untreated tail, (nodes,)."""
    zero = jnp.zeros(2)
    return jax.jit(
        jax.vmap(
            lambda x, t, th: mpc.hold(x, zero, t, tail_ticks, model.TICK, th)[5],
            (0, None, 0),
        )
    )


def _chunks(
    f: Any, x: np.ndarray, pid: np.ndarray, theta: dict, *mid: Any
) -> np.ndarray:
    """`f` over the nodes `x` of patients `pid`, CHUNK at a time."""
    out = []
    for i in range(0, len(x), CHUNK):
        xs, ps = x[i : i + CHUNK], pid[i : i + CHUNK]
        pad = CHUNK - len(xs)
        if pad:
            xs = np.concatenate([xs, np.repeat(xs[-1:], pad, axis=0)])
            ps = np.concatenate([ps, np.repeat(ps[-1:], pad)])
        th = {k: jnp.asarray(v[ps]) for k, v in theta.items()}
        out.append(np.asarray(f(jnp.asarray(xs), *mid, th))[: CHUNK - pad])
    return np.concatenate(out)


def branch_and_bound(
    patients: model.Patients,
    rates: np.ndarray,
    n_windows: int,
    tail_ticks: int,
    bound: np.ndarray,
    cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each patient's best plan with damage below `bound` (n,), if the tree fits.

    Returns (damage (n,), plans (n, n_windows), complete (n,)). Where no plan beats
    the bound, the damage is the bound and the plan is -1. `complete` is False where
    more than `cap` partial plans were alive at some length and the rest were cut:
    there a better plan may exist. Where it is True, none does.
    """
    n, window_hours = patients["x0"].shape[0], rates.shape[1] * SUB * model.TICK
    theta = {k: np.asarray(v) for k, v in patients["theta"].items()}
    x, pid = np.asarray(patients["x0"]), np.arange(n)
    plans = np.zeros((n, 0), np.int16)
    complete = np.ones(n, bool)
    for d in range(n_windows):
        if not len(x):
            break
        xs = _chunks(_expand, x, pid, theta, jnp.asarray(rates), d * window_hours)
        damage = xs[:, :, 5]
        node, action = np.nonzero(damage < bound[pid][:, None])
        p = pid[node]
        order = np.lexsort((damage[node, action], p))  # by patient, then damage
        node, action, p = node[order], action[order], p[order]
        rank = np.arange(len(p)) - np.searchsorted(p, p)  # place within the patient
        complete[np.unique(p[rank >= cap])] = False
        node, action, p = node[rank < cap], action[rank < cap], p[rank < cap]
        x, pid = xs[node, action], p
        plans = np.concatenate([plans[node], action[:, None].astype(np.int16)], 1)

    best, best_plan = bound.copy(), np.full((n, n_windows), -1, np.int16)
    if len(x):
        final = _chunks(_tail(tail_ticks), x, pid, theta, n_windows * window_hours)
        order = np.lexsort((final, pid))
        first = order[np.unique(pid[order], return_index=True)[1]]  # best leaf each
        better = final[first] < bound[pid[first]]
        best[pid[first][better]] = final[first][better]
        best_plan[pid[first][better]] = plans[first][better]
    return best, best_plan, complete


def best_plans(
    patients: model.Patients,
    rates: np.ndarray,
    n_windows: int,
    tail_ticks: int,
    caps: Sequence[int] = (64, 2000),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Branch and bound in passes of growing `caps`, each bounded by the plan in hand.

    Returns (damage (n,), plans (n, n_windows), proven (n,)): `proven` where a pass
    fitted within its cap, so the plan is the best there is. Elsewhere it is the
    best found.
    """
    n = patients["x0"].shape[0]
    damage = np.full(n, np.inf, np.float32)
    plans = np.zeros((n, n_windows), np.int16)
    proven = np.zeros(n, bool)
    for cap in caps:
        todo = np.flatnonzero(~proven)
        if not len(todo):
            break
        some = {
            "x0": np.asarray(patients["x0"])[todo],
            "theta": {k: np.asarray(v)[todo] for k, v in patients["theta"].items()},
        }
        found, plan, complete = branch_and_bound(
            some, rates, n_windows, tail_ticks, damage[todo], cap
        )
        better = found < damage[todo]
        damage[todo[better]], plans[todo[better]] = found[better], plan[better]
        proven[todo] = complete
    return damage, plans, proven


def finer(
    plans: np.ndarray, coarse: binning.ActionCoder, fine: binning.ActionCoder
) -> np.ndarray:
    """Plans of `coarse` windows written with the shorter windows of `fine`.

    The fluid goes in the first short window, the vasopressor in all of them, each at
    the level of `fine` whose dose is nearest. The same treatment when both coders
    give their levels the same doses; a close one otherwise.
    """
    k = coarse.window // fine.window
    fluid, vaso = coarse.dose(plans.astype(int))
    fl = np.abs(fluid[..., None] - fine.fluid_rep).argmin(-1)
    va = np.abs(vaso[..., None] - fine.vaso_rep).argmin(-1)
    out = np.repeat(fine.encode(np.zeros_like(fl), va), k, axis=-1)
    out[..., ::k] = fine.encode(fl, va)
    return out.astype(np.int16)


def sum_up(choices: np.ndarray, coder: binning.ActionCoder) -> np.ndarray:
    """Any-dose choices (n, n_windows, 2), litres and a vasopressor rate per window,
    as plans (n, n_windows) with the actions of `coder`.

    The fluid is rounded to the level nearest to the volume still owed, the window's
    own plus what earlier rounding left over, so the total given stays within half a
    level of the total chosen: the idea of sum-up rounding (Sager, Bock and Diehl,
    2012). The vasopressor goes to the nearest level: ours, with no source. Nothing
    says the rounded plan is good; it is a start for `descend`.
    """
    choices = np.asarray(choices)
    owed = np.zeros(len(choices))
    plans = np.zeros(choices.shape[:2], np.int16)
    for w in range(choices.shape[1]):
        want = choices[:, w, 0] + owed
        fl = np.abs(want[:, None] - coder.fluid_rep).argmin(1)
        owed = want - coder.fluid_rep[fl]
        va = np.abs(choices[:, w, 1, None] - coder.vaso_rep).argmin(1)
        plans[:, w] = coder.encode(fl, va)
    return plans


def descend(
    patients: model.Patients,
    rates: np.ndarray,
    plans: np.ndarray,
    tail_ticks: int,
    sweeps: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy descent from `plans` (n, n_windows): returns (damage (n,), plans).

    Window by window, each patient's action is replaced by the one that lowers the
    damage of the whole plan most, if any does; up to `sweeps` times over the
    windows, stopping when nothing changes. The damage never rises.
    """
    context = mpc.true_context(patients)
    cost = mpc.true_damage(SUB, tail_ticks, dt=model.TICK, tail_dt=model.TICK)
    costs = jax.jit(jax.vmap(jax.vmap(cost, (0, None)), (0, 0)))  # (n, m plans)

    def score(some: np.ndarray) -> np.ndarray:
        return np.asarray(costs(jnp.asarray(plan_blocks(rates, some)), context))

    plans, rows = plans.copy(), np.arange(len(plans))
    damage = score(plans[:, None])[:, 0]
    for _ in range(sweeps):
        before = damage.copy()
        for w in range(plans.shape[1]):
            tries = np.repeat(plans[:, None], len(rates), axis=1)
            tries[:, :, w] = np.arange(len(rates))
            found = score(tries)
            action = found.argmin(axis=1)
            better = found[rows, action] < damage
            plans[better, w] = action[better]
            damage = np.where(better, found[rows, action], damage)
        if not (damage < before).any():
            break
    return damage, plans
