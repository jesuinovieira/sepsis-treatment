"""True value of a policy: run it on new simulated patients and read the outcome. Only
possible in the simulator, where the damage that decides mortality is known."""

from __future__ import annotations

import numpy as np

from sepsis.sim import model, sim


def score(
    controller: sim.Controller, patients: model.Patients, seed: int
) -> dict[str, float]:
    """Simulate `patients` under `controller` for 48 h and summarise the outcome.

    Means over patients: final damage (with its standard error), mortality, total
    fluid (L), and the vasopressor rate averaged over time.
    """
    log = sim.simulate(patients, controller, seed=seed)
    d = log.damage[:, -1]
    return {
        "damage": float(d.mean()),
        "damage_se": float(d.std() / np.sqrt(d.size)),
        "mortality": float(model.mortality(d).mean()),
        "fluid_l": float(log.fluid_rate.sum(axis=1).mean() * model.TICK),
        "vaso_mean": float(log.vaso_rate.mean()),
    }
