"""True value of a policy: run it on new simulated patients and read the outcome. Only
possible in the simulator, where the damage that decides mortality is known."""

from __future__ import annotations

import numpy as np

from sepsis.sim import model, sim


def score(
    controller: sim.Controller,
    patients: model.Patients,
    seed: int,
    hours: float = 48.0,
    follow_up: float = 120.0,
) -> dict[str, float]:
    """Simulate `patients` under `controller` and summarise the outcome.

    Means over patients: damage after the follow-up (with its standard error),
    mortality from it, mortality had it been read at the end of the window, total
    fluid (L), the vasopressor rate averaged over time and its peak, and the hours
    the true pressure spent below 65 mmHg.
    """
    return summarise(
        sim.simulate(patients, controller, hours=hours, seed=seed, follow_up=follow_up)
    )


def summarise(log: sim.Log) -> dict[str, float]:
    """The metrics of `score`, from a chart already simulated."""
    d = log.final_damage
    return {
        "damage": float(d.mean()),
        "damage_se": float(d.std() / np.sqrt(d.size)),
        "mortality": float(model.mortality(d).mean()),
        "mortality_window": float(model.mortality(log.damage[:, -1]).mean()),
        "fluid_l": float(log.fluid_rate.sum(axis=1).mean() * model.TICK),
        "vaso_mean": float(log.vaso_rate.mean()),
        "vaso_peak": float(log.vaso_rate.max(axis=1).mean()),
        "hypo_hours": float(
            (log.map_true[:, 1:] < 65.0).sum(axis=1).mean() * model.TICK
        ),
    }
