"""Model predictive control from the chart alone, as a harness policy (`mpc`).

The oracles (`sepsis/policies/oracle.py`) are told the patient, so they plan once.
This controller is not. At every decision it

1. asks an estimator what the patient is now (`sepsis/policies/estimate.py`);
2. plans the rest of the stay for that patient, minimising the damage predicted at
   the end of the follow-up: the oracle's own objective, on a guess;
3. gives the first window of the plan, and starts again at the next decision.

It plans on the one estimated patient as if it were the truth (certainty
equivalence): a suboptimal procedure in general (Rawlings, Mayne and Diehl, MPC,
2nd ed., 3.1.1), and we know of no guarantee for it here.

`Replan` knows neither the model nor the estimator. It is handed an estimator and a
cost that reads what the estimator returns; `stay_cost` is the cost under the true
equations. A learned model would bring its own pair and reuse the loop.

The doses are those of `oracle_any_dose` on the same clock (`oracle.delivered`), so
the row sits under that oracle: same choices, less knowledge.
"""

from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.evaluation.harness import SeedData, register
from sepsis.policies import estimate, mpc, oracle
from sepsis.sim import model, sim

# First guesses of the first plan: a little of both treatments, and three times that
FIRST_GUESSES = (1.0, 3.0)


def stay_cost(hours: float, follow_up: float, window: int) -> mpc.Cost:
    """Cost of the choices of a whole stay (n_windows, 2), see `oracle.delivered`,
    for a patient met part of the way through: the predicted damage at the end of
    the follow-up.

    The context holds `patient`, the state now and the parameters (one patient of an
    estimator's answer), and `done`, the windows already played. Their choices are
    skipped, so one compiled function serves every decision of a stay. Integrated in
    5-minute steps.
    """
    block = oracle.block_ticks(window)
    per_window, tail = window // block, round(follow_up / model.TICK)

    def cost(choices: jax.Array, context: dict[str, Any]) -> jax.Array:
        (x, theta), done = context["patient"], context["done"]
        blocks = oracle.delivered(choices, window)

        def play(x: jax.Array, inp: tuple[jax.Array, jax.Array]) -> tuple:
            j, u = inp
            after = mpc.hold(x, u, j * block * model.TICK, block, model.TICK, theta)
            return jnp.where(j >= done * per_window, after, x), None

        x, _ = jax.lax.scan(play, x, (jnp.arange(blocks.shape[0]), blocks))
        return mpc.hold(x, jnp.zeros(2), hours, tail, model.TICK, theta)[5]

    return cost


class Replan:
    """Estimate, plan the rest of the stay, give one window; every `window` ticks.

    `cost` scores the choices of a stay (n_windows, 2) given a context with the
    estimator's answer for one patient (`patient`) and the windows already played
    (`done`). The first plan is searched in `steps` steps from each of
    `FIRST_GUESSES`; later ones in `later_steps` from the plan before.
    """

    def __init__(
        self,
        estimator: estimate.Estimator,
        cost: mpc.Cost,
        n_windows: int,
        window: int,
        steps: int = 600,
        later_steps: int = 200,
    ) -> None:
        self.estimator, self.n_windows, self.window = estimator, n_windows, window
        self.most = jnp.array([mpc.BOLUS_RATE * window * model.TICK, sim.VASO_MAX])
        self.first = mpc.planner(cost, self.most, steps=steps)
        self.later = mpc.planner(cost, self.most, steps=later_steps)
        self.info = {"plan_seconds": 0.0}

    def reset(self, n: int, rng: np.random.Generator) -> None:
        self.estimator.reset(n)
        self.plan: jax.Array | None = None

    def act(self, tick: int, log: sim.Log, charted: np.ndarray) -> sim.Rates:
        if tick % self.window == 0:
            t0, done = time.time(), tick // self.window
            context = {
                "patient": self.estimator(log, tick),
                "done": jnp.full(log.n, done),
            }
            if self.plan is None:
                low = jnp.array(
                    [oracle.LOW_FLUID * self.window * model.TICK, oracle.LOW_VASO]
                )
                shape = (log.n, self.n_windows, 2)
                starts = [jnp.broadcast_to(k * low, shape) for k in FIRST_GUESSES]
                self.plan, _ = mpc.from_starts(self.first, context, starts)
            else:
                self.plan, _ = self.later(context, self.plan)
            now = oracle.delivered(self.plan[:, done : done + 1], self.window)
            block = oracle.block_ticks(self.window)
            self.rates = np.repeat(np.asarray(now), block, axis=1)  # this window
            self.info["plan_seconds"] += time.time() - t0
        rates = self.rates[:, tick % self.window]
        return rates[:, 0], rates[:, 1]


@register("mpc")
def chart_mpc(
    data: SeedData,
    seed: int,
    estimate_with: str = "fit",
    minutes: float = 60.0,
    steps: int = 600,
    later_steps: int = 200,
) -> sim.Controller:
    """MPC with the true equations, deciding every `minutes`. `estimate_with` names
    how it learns the patient (`estimate.ESTIMATORS`): `fit` or `kalman` from the
    chart; `true` and `true_state` are told, and are reference rows."""
    window = round(minutes / 60.0 / model.TICK)
    hours, follow_up = data.cfg["episode_hours"], data.cfg["follow_up_hours"]
    ticks = round(hours / model.TICK)
    if ticks % window:
        raise ValueError("the stay must be a whole number of windows")
    cost = stay_cost(hours, follow_up, window)
    estimator = estimate.ESTIMATORS[estimate_with](data)
    return Replan(estimator, cost, ticks // window, window, steps, later_steps)
