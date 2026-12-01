"""Policies on the event clock: asked at every pressure reading, as the scripted
clinician is, and answering in its vocabulary (`sepsis.sim.events`): a bolus or not,
and the vasopressor rate one step down, held, or up by one to three steps (or, with
`events.EventLevelCoder`, a level of the rate, as the window policies answer)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from sepsis.policies import bc, fqi
from sepsis.sim import events, sim
from sepsis.sim.model import BOLUS_TICKS, BOLUS_VOLUME, TICK

# features (rows, d) -> action index (rows,), in the coding of `events.EventCoder`
type Choose = Callable[[np.ndarray], np.ndarray]


class EventPolicy:
    """Deploys a policy that decides whenever a pressure is charted.

    `choose(features) -> action` receives the event-clock state of the patients just
    charted (`events.features_at`). A bolus starts at once unless one is running,
    which is never stopped and has none queued behind it, as at the bedside; the
    vasopressor rate becomes what the coder makes of the action (`coder.apply`: moved
    by the chosen steps within its limits, or set to the chosen level) and is held
    until the next reading.
    """

    def __init__(self, choose: Choose, coder: events.Coder) -> None:
        self.choose, self.coder = choose, coder

    def reset(self, n: int, rng: np.random.Generator) -> None:
        self.rng = rng
        self.tracker = events.ChartTracker(n)
        self.bolus_left = np.zeros(n, int)  # ticks left of the running bolus
        self.steps = np.zeros(n, int)  # vasopressor rate in VASO_STEPs

    def act(self, tick: int, log: sim.Log, charted: np.ndarray) -> sim.Rates:
        features = events.features_at(log, tick, self.tracker)  # every tick: it tracks
        who = np.flatnonzero(charted)
        if who.size:
            chosen = self.choose(features[who])
            bolus, self.steps[who] = self.coder.apply(chosen, self.steps[who])
            start = who[bolus & (self.bolus_left[who] == 0)]
            self.bolus_left[start] = BOLUS_TICKS
        fluid = np.where(self.bolus_left > 0, BOLUS_VOLUME / (BOLUS_TICKS * TICK), 0.0)
        self.bolus_left = np.maximum(self.bolus_left - 1, 0)
        return fluid.astype(np.float32), (self.steps * sim.VASO_STEP).astype(np.float32)


class Sampled(EventPolicy):
    """Draws each decision from action probabilities, e.g. the cloned clinician's
    (`bc.fit` on the event-clock table): the clinician copy in the clinician's own
    vocabulary. `action_probs` is what off-policy estimators read."""

    def __init__(self, probs: bc.ActionProbs, coder: events.Coder) -> None:
        super().__init__(self._sample, coder)
        self.action_probs = probs

    def _sample(self, features: np.ndarray) -> np.ndarray:
        cum = self.action_probs(features).cumsum(axis=1)
        u = self.rng.random(len(features)) * cum[:, -1]
        return (cum < u[:, None]).sum(axis=1)


def greedy(probs: bc.ActionProbs, coder: events.Coder) -> EventPolicy:
    """The most likely action at each reading."""
    return EventPolicy(lambda s: probs(s).argmax(axis=1), coder)


@dataclass
class IndexCoder:
    """What the window learners ask of an action coder (`fqi.fit`), answered for a
    coder whose action is not a dose by itself, so the same learner code runs on its
    table. `dose` hands back the action index; the caller turns it into a treatment
    (`EventPolicy`, or `sepsis.policies.change`).

    On the event clock `window` is 0: a step has no fixed length, so only the
    undiscounted learner is offered (a discount per hour to the power 0 is 1).
    """

    coder: Any  # counts, n_actions and decode, as `binning.ActionCoder`
    window: int = 0

    @property
    def counts(self) -> np.ndarray:
        return self.coder.counts

    @property
    def n_actions(self) -> int:
        return self.coder.n_actions

    def decode(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.coder.decode(a)

    def dose(self, a: np.ndarray) -> np.ndarray:
        return a


def fit_fqi(
    table: dict[str, np.ndarray],
    coder: events.Coder,
    support: float | None = 0.3,
    seed: int = 0,
) -> Choose:
    """Fitted Q iteration (`fqi.fit`) on an event-clock table: the same learner,
    support constraint and rare-action rule as on the window tables, undiscounted.

    One sweep per decision of the longest stay, so the outcome reaches every stay's
    admission: on a window table every stay has as many rows as there are sweeps; here
    stays differ in length.
    """
    sweeps = int(np.bincount(table["patient"]).max())
    return fqi.fit(
        table,
        IndexCoder(coder),  # ty: ignore[invalid-argument-type]
        support=support,
        iterations=sweeps,
        seed=seed,
    )  # ty: ignore[invalid-return-type]
