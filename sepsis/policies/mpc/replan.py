"""The decision loop of every MPC that sees only the chart, and `mpc_fit` (Q3).

At each decision a controller works out the patient from the chart, plans the rest of
the stay with its model, and gives the first action (`Replanner`). The model and the
estimate are the controller's own: `mpc_fit` here (true equations, patient fitted to
the chart by `sepsis.dynamics.patient`), `mpc_tfm` in `tfm` (a model learned from the
logs).

Doses are played back as for FQI (`sim.GridPolicy`): fluid queued as whole boluses, the
vasopressor rate held until the next decision.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np

from sepsis.dynamics import patient
from sepsis.evaluation.harness import SeedData, register
from sepsis.policies.mpc import search
from sepsis.policies.mpc.planner import PER_TICK, Setup
from sepsis.sim import sim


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
            state["actions"], _ = search.plan(
                st, st.true, args, logits, steps, lr, rest, sweeps
            )
        else:  # later: the last plan, polished for what the new fit says
            state["actions"] = search.polish(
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
