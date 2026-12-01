"""A window learner whose vasopressor action is a change of the rate, not a level
(`sepsis.sim.change`). For the harness: listing `sepsis.policies.change` under
`plugins:` registers `fqi_change`.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from sepsis.evaluation.harness import SeedData, register
from sepsis.policies import fqi
from sepsis.policies.event import IndexCoder
from sepsis.sim import binning, change, model, sim

if TYPE_CHECKING:
    import numpy as np

VASO_NOW = binning.FEATURES.index("vaso_rate")  # the rate running at the decision


def fit_fqi(
    table: dict[str, np.ndarray],
    coder: change.ChangeCoder,
    support: float | None = 0.3,
    seed: int = 0,
) -> sim.Policy:
    """Fitted Q iteration (`fqi.fit`) on a table of `change.transitions`: the same
    learner, support constraint and rare-action rule, choosing a change of the rate.

    Returns `choose(features) -> (fluid_l, vaso_rate)` for `sim.GridPolicy`: the rate
    is the one running, which the features hold, moved by the chosen change.
    """
    fitted = fqi.fit(
        table,
        IndexCoder(coder, coder.window),  # ty: ignore[invalid-argument-type]
        support=support,
        seed=seed,
    )

    def choose(features: np.ndarray) -> sim.Dose:
        return coder.dose(fitted(features), features[:, VASO_NOW])  # ty: ignore[invalid-argument-type]

    return choose


@register("fqi_change")
def _fqi_change(
    data: SeedData, seed: int, hours: float = 1.0, support: float | None = 0.3
) -> sim.Controller:
    """Fitted Q iteration on the training logs binned into `hours` windows, on
    previous states, the vasopressor action coded as a change."""
    window = int(round(hours / model.TICK))
    coder = change.ChangeCoder.fit(data.logs, window)
    table = change.transitions(data.logs, window, coder)
    t0 = time.time()
    choose = fit_fqi(table, coder, support=support, seed=seed)
    controller = sim.GridPolicy(choose, window)
    controller.info = {"fit_seconds": time.time() - t0}  # ty: ignore[unresolved-attribute]
    controller.align = "before"  # ty: ignore[unresolved-attribute]  # for estimators
    return controller
