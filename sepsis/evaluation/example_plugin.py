"""A template for adding a policy and an estimator to the harness. Copy it into your
own module, change the bodies, and list the module under `plugins:` in a config.

A policy factory receives a seed's data (`harness.SeedData`: training logs, held-out
logs with the clinician's action probabilities, test patients) and returns a
controller: an object with `reset(n, rng)` and `act(tick, log, charted)` returning the
fluid and vasopressor rates for each patient over the next 5 minutes (see
`sepsis.sim.sim.Controller`). Anything in `controller.info` becomes extra columns.
An estimator returns a dict of columns, typically an estimate of the policy's value.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sepsis.evaluation.harness import SeedData, register, register_estimator
from sepsis.sim import model, sim


class FixedVasopressor:
    """No fluid, a constant vasopressor rate: a policy that ignores the chart."""

    def __init__(self, rate: float) -> None:
        self.rate = rate
        self.info = {"note": "example plugin"}

    def reset(self, n: int, rng: np.random.Generator) -> None:
        self.n = n

    def act(self, tick: int, log: sim.Log, charted: np.ndarray) -> sim.Rates:
        return np.zeros(self.n, np.float32), np.full(self.n, self.rate, np.float32)


@register("fixed_vasopressor")
def fixed_vasopressor(data: SeedData, seed: int, rate: float = 0.1) -> sim.Controller:
    return FixedVasopressor(rate)


@register_estimator("logged_mean")
def logged_mean(
    controller: sim.Controller, data: SeedData, seed: int
) -> dict[str, Any]:
    """Not an off-policy estimate: the clinician's own mortality in the held-out logs,
    the same for every policy. A real estimator reweights these logs by the policy."""
    return {
        "est_logged_mean": float(model.mortality(data.ope_logs.final_damage).mean())
    }
