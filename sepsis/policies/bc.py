"""Behaviour cloning: copy the clinician from a table of `binning.transitions`, with no
Bellman backups. A baseline for the learners, and (sampled) a control for off-policy
estimates: its actions follow the clinician's, so importance weights stay near 1."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from sepsis.policies.fqi import MIN_COUNT
from sepsis.sim import sim
from sepsis.sim.binning import ActionCoder

# features (rows, d) -> probability of each action (rows, n_actions)
type ActionProbs = Callable[[np.ndarray], np.ndarray]


def fit(data: dict[str, np.ndarray], coder: ActionCoder, seed: int = 0) -> ActionProbs:
    """The clinician's action probabilities per state, as FQI's behaviour classifier
    estimates them, over the actions seen at least MIN_COUNT times (renormalised)."""
    clf = ExtraTreesClassifier(
        n_estimators=100, min_samples_leaf=20, n_jobs=-1, random_state=seed
    ).fit(data["S"], data["A"])
    allowed = np.flatnonzero(coder.counts.ravel() >= MIN_COUNT)

    def action_probs(features: np.ndarray) -> np.ndarray:
        prob = np.zeros((len(features), coder.n_actions))
        prob[:, clf.classes_] = clf.predict_proba(features)
        keep = np.zeros_like(prob)
        keep[:, allowed] = prob[:, allowed]
        total = keep.sum(axis=1, keepdims=True)
        # A state where the classifier gives no allowed action any weight: the most
        # common allowed action in the logs
        empty = total[:, 0] == 0
        keep[empty, allowed[coder.counts.ravel()[allowed].argmax()]] = 1.0
        return keep / keep.sum(axis=1, keepdims=True)

    return action_probs


def greedy(probs: ActionProbs, coder: ActionCoder, window: int) -> sim.GridPolicy:
    """The clinician's most likely action in each state."""
    return sim.GridPolicy(lambda s: coder.dose(probs(s).argmax(axis=1)), window)


class Sampled(sim.GridPolicy):
    """Draws each window's action from the cloned probabilities.

    `action_probs` is what off-policy estimators read for a stochastic policy. Draws
    use the controller's own random stream, so the charting noise is unchanged.
    """

    def __init__(self, probs: ActionProbs, coder: ActionCoder, window: int) -> None:
        super().__init__(self._sample, window)
        self.action_probs, self.coder = probs, coder

    def reset(self, n: int, rng: np.random.Generator) -> None:
        super().reset(n, rng)
        self.rng = rng

    def _sample(self, features: np.ndarray) -> sim.Dose:
        cum = self.action_probs(features).cumsum(axis=1)
        u = self.rng.random(len(features)) * cum[:, -1]
        return self.coder.dose((cum < u[:, None]).sum(axis=1))
