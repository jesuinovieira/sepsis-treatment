"""Model predictive control (Q3, Q4): plan the doses against a model of the patient.

A plan picks one of the learners' 12 actions (3 fluid x 4 vasopressor levels, with the
doses `binning.ActionCoder` gives them at 1 h) at each decision, every `hours`. The
planner relaxes each decision to probabilities over the 12 actions, follows the
gradient of the predicted damage at the end of the follow-up (the outcome, so it plans
to the end of the stay), keeps the most likely action, then tries all 12 at the
decisions it will apply ("polish"). Damage is minimized, which also minimizes
mortality, 1 - exp(-damage), for a predicted patient.

Policies, registered in the harness when this module is listed under `plugins:`:

* `mpc_oracle`: the simulator's equations and the true patient. Nothing can know more,
  and the patient follows the plan exactly, so it plans once at admission.
* `mpc_fit`: the simulator's equations, but only the chart. At each decision it fits the
  hidden patient to the readings so far (`sepsis.dynamics.patient`), then plans.
* `mpc_tfm`: a model learned from the logs (`sepsis.policies.mpc_tfm`).

Doses are played back as for FQI (`sim.GridPolicy`): fluid queued as whole boluses, the
vasopressor rate held until the next decision.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.dynamics import patient
from sepsis.evaluation.harness import SeedData, register
from sepsis.sim import binning, model, sim
from sepsis.sim.model import BOLUS_TICKS, BOLUS_VOLUME, TICK

PER_TICK = BOLUS_VOLUME / BOLUS_TICKS  # litres a running bolus gives in one tick
MENU_HOURS = 1.0  # the action levels and their doses: the learners' at 1 h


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


# ---------------------------------------------------------------- the planner
# A cost maps plans to predicted damage: cost(probs (n, K, 12), args) -> (n,), where
# `args` holds the arrays that change between decisions (patients, past, tick). Each
# cost function is compiled once, then reused at every decision.
type Cost = Callable[[jax.Array, Any], jax.Array]


@functools.cache
def _compiled(cost: Cost, n_actions: int) -> tuple[Callable, Callable, Callable]:
    """Jitted Adam step on the logits, one polish step, and the cost of a plan."""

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

    return adam, best_at, evaluate


def optimize(
    cost: Cost, args: Any, logits: jax.Array, steps: int, lr: float
) -> tuple[jax.Array, jax.Array]:
    """Adam on the action logits (n, K, 12) of every patient at once; returns the
    logits and the relaxed cost (n,) at the last step."""
    adam, _, _ = _compiled(cost, logits.shape[-1])
    m = v = jnp.zeros_like(logits)
    c = jnp.full(logits.shape[0], jnp.nan)
    for i in range(1, steps + 1):
        logits, m, v, c = adam(logits, m, v, jnp.asarray(i, float), lr, args)
    return logits, c


def polish(
    cost: Cost, args: Any, actions: jax.Array, decisions: range, n_actions: int
) -> jax.Array:
    """Improve a discrete plan (n, K) one decision at a time: try all actions at each
    of `decisions`, the others fixed, and keep the best. Never makes the plan worse."""
    _, best_at, _ = _compiled(cost, n_actions)
    for k in decisions:
        actions = best_at(actions, jnp.asarray(k), args)
    return actions


def evaluate(cost: Cost, args: Any, actions: jax.Array, n_actions: int) -> jax.Array:
    """Cost (n,) of discrete plans (n, K)."""
    return _compiled(cost, n_actions)[2](actions, args)


# ---------------------------------------------------------------- controllers
class Replanner(sim.GridPolicy):
    """A `sim.GridPolicy` whose decision comes from `decide(tick, log, queue)`, with
    `queue` the litres of fluid still queued per patient."""

    def __init__(self, decide: Callable[..., sim.Dose], window: int) -> None:
        super().__init__(self._choose, window)
        self.decide = decide
        self.info: dict[str, Any] = {}

    def act(self, tick: int, log: sim.Log, charted: np.ndarray) -> sim.Rates:
        self._now = (tick, log)
        return super().act(tick, log, charted)

    def _choose(self, features: np.ndarray) -> sim.Dose:
        tick, log = self._now
        return self.decide(tick, log, self.bolus_left * PER_TICK)


def _batch(patients: model.Patients) -> tuple[jax.Array, dict[str, jax.Array]]:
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

    def nearest(self, logits: jax.Array) -> jax.Array:
        """Round a relaxed plan to the action nearest its expected doses (fluid in
        boluses, vasopressor in steps of 0.2): the relaxed plan means those doses,
        while its most likely action can be far from them."""
        p = jax.nn.softmax(logits, axis=-1)
        fl, va = jnp.asarray(self.menu.fluid), jnp.asarray(self.menu.vaso)
        f, v = p @ fl, p @ va
        d = ((f[..., None] - fl) / BOLUS_VOLUME) ** 2 + ((v[..., None] - va) / 0.2) ** 2
        return d.argmin(-1)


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
    actions = st.nearest(logits)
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


_HOURLY: dict[tuple, tuple[jax.Array, dict[str, float]]] = {}


@register("mpc_oracle")
def _oracle(
    data: SeedData,
    seed: int,
    hours: float = 1.0,
    steps: int = 300,
    lr: float = 0.3,
    sweeps: int = 3,
) -> sim.Controller:
    """MPC on the true model with the true patient: one plan at admission, played back.

    Below 1 h, the 1-h plan is moved to the finer clock and polished there, so the
    finer oracle is never worse than the 1-h one. Above 1 h, it plans from scratch on
    that window's actions, the ones the learners at that window choose from."""
    t0 = time.time()
    hourly = Setup.of(data, 1.0)
    st = Setup.of(data, hours)
    x0, theta = _batch(data.test)
    n = x0.shape[0]
    args = (x0, theta, jnp.zeros((n, st.ticks, 2)), jnp.asarray(0), jnp.zeros(n))
    if st.every > hourly.every:
        logits = jnp.zeros((n, st.decisions, len(st.menu)))
        actions, info = plan(
            st, st.true, args, logits, steps, lr, range(st.decisions), sweeps
        )
    else:
        key = (id(data.test), steps, lr, sweeps)
        if key not in _HOURLY:  # the finer oracle starts from the same hourly plan
            logits = jnp.zeros((n, hourly.decisions, len(hourly.menu)))
            _HOURLY[key] = plan(
                hourly,
                hourly.true,
                args,
                logits,
                steps,
                lr,
                range(hourly.decisions),
                sweeps,
            )
        actions, info = _HOURLY[key][0], dict(_HOURLY[key][1])
    if st.every < hourly.every:
        assert hourly.every % st.every == 0, "the clock must divide the hour"
        actions = jnp.asarray(
            finer(np.asarray(actions), st.menu, hourly.every // st.every)
        )
        for _ in range(sweeps):
            actions = polish(st.true, args, actions, range(st.decisions), len(st.menu))
        info["hourly"] = info["polished"]
        info["polished"] = float(evaluate(st.true, args, actions, len(st.menu)).mean())
    plan_np = np.asarray(actions)
    k = iter(range(st.decisions))
    controller = sim.GridPolicy(lambda f: st.dose(plan_np[:, next(k)]), st.every)
    controller.info = {  # ty: ignore[unresolved-attribute]
        "plan_relaxed": info["relaxed"],
        "plan_rounded": info["rounded"],
        "plan_hourly": info.get("hourly", info["polished"]),
        "plan_damage": info["polished"],  # should equal the simulated damage
        "fit_seconds": time.time() - t0,
    }
    return controller


@register("mpc_fit")
def _fit(
    data: SeedData,
    seed: int,
    hours: float = 1.0,
    steps: int = 300,
    lr: float = 0.3,
    sweeps: int = 3,
    fit_steps: int = 60,
    fit_lr: float = 0.05,
) -> sim.Controller:
    """MPC on the true equations from the chart only: at each decision, fit the hidden
    patient to the readings so far, re-plan the rest of the stay for that fit (the
    first plan as the oracle's, later ones by polishing the last), apply the first
    action."""
    st = Setup.of(data, hours)
    n = data.test["x0"].shape[0]
    z_true = patient.percentiles(patient.true_z(data.test))
    state = {"z": jnp.zeros((n, patient.N_Z)), "actions": None}

    def decide(tick: int, log: sim.Log, queue: np.ndarray) -> sim.Dose:
        t0 = time.time()
        past = jnp.stack([log.fluid_rate, log.vaso_rate], axis=-1)
        chart = patient.Chart.of(log)
        first = 3 * fit_steps if tick == 0 else fit_steps  # later fits start warm
        state["z"] = patient.fit(state["z"], past, chart, tick, first, fit_lr)
        x0, theta = patient.decode(state["z"])
        args = (x0, theta, past, jnp.asarray(tick), jnp.asarray(queue, jnp.float32))
        k = tick // st.every
        if state["actions"] is None:  # the first plan, from scratch
            logits = jnp.zeros((n, st.decisions, len(st.menu)))
            rest = range(k, st.decisions)
            state["actions"], _ = plan(
                st, st.true, args, logits, steps, lr, rest, sweeps
            )
        else:  # later: the last plan, polished for what the new fit says
            state["actions"] = polish(
                st.true, args, state["actions"], range(k, st.decisions), len(st.menu)
            )
        actions = state["actions"]
        # how far the fit is from the hidden truth, as a fraction of each prior range
        err = np.abs(patient.percentiles(np.asarray(state["z"])) - z_true).mean(0)
        controller.info["fit_seconds"] += time.time() - t0
        for name, e in zip(patient.Z_NAMES, err, strict=True):
            controller.info[f"fit_error_{name}"] = float(e)  # the last fit's
        return st.dose(np.asarray(actions[:, k]))

    controller = Replanner(decide, st.every)
    controller.info = {"fit_seconds": 0.0}
    return controller
