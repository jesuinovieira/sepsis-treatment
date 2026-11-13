"""Fitted Q iteration with extremely randomized trees (Ernst, Geurts and Wehenkel, 2005)."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from sepsis.sim.binning import ActionCoder
from sepsis.sim.model import TICK

GAMMA_PER_HOUR = 0.99
MIN_COUNT = 50  # actions seen fewer times than this are never chosen


def _inputs(S, a, coder):
    fl, va = coder.decode(np.asarray(a))
    return np.column_stack([S, fl, va])


def _q_all(reg, S, coder, allowed, behaviour=None, support=None):
    """Q values of every action, with -inf for the actions the policy may not take."""
    q = np.full((S.shape[0], coder.n_actions), -np.inf, np.float32)
    for a in allowed:
        q[:, a] = reg.predict(_inputs(S, np.full(S.shape[0], a), coder))
    if behaviour is not None:
        prob = np.zeros_like(q)
        prob[:, behaviour.classes_] = behaviour.predict_proba(S)
        q[prob < support * prob.max(axis=1, keepdims=True)] = -np.inf
    return q


def fit(
    data: dict,
    coder: ActionCoder,
    support: float | None = 0.3,
    iterations: int | None = None,
    seed: int = 0,
    verbose: bool = False,
):
    """Run fitted Q iteration on a table from `binning.transitions`.

    With `support` set, the maximum in the Bellman target and the greedy choice only
    range over the actions that clinicians plausibly take in that state: those whose
    estimated probability is at least `support` times that of the most likely action
    (the discrete form of batch-constrained Q-learning, Fujimoto et al. 2019). With
    `support=None` this is plain fitted Q iteration, which is free to pick treatments
    the logs say nothing about.

    Returns `choose(features) -> (fluid_rate, vaso_rate)`, the greedy policy in the
    form `sim.GridPolicy` expects.
    """
    gamma = GAMMA_PER_HOUR ** (coder.window * TICK)
    allowed = np.flatnonzero(coder.counts.ravel() >= MIN_COUNT)
    if iterations is None:  # one sweep per decision in an episode
        iterations = int(data["done"].size / max(data["done"].sum(), 1))
    X = _inputs(data["S"], data["A"], coder)
    behaviour = None
    if support is not None:
        behaviour = ExtraTreesClassifier(
            n_estimators=100, min_samples_leaf=20, n_jobs=-1, random_state=seed
        ).fit(data["S"], data["A"])
    target, reg = data["R"].copy(), None
    for it in range(iterations):
        reg = ExtraTreesRegressor(
            n_estimators=40, min_samples_leaf=10, n_jobs=-1, random_state=seed + it
        ).fit(X, target)
        q_next = _q_all(reg, data["S2"], coder, allowed, behaviour, support).max(axis=1)
        target = data["R"] + gamma * np.where(data["done"], 0.0, q_next)
        if verbose:
            print(f"  fqi sweep {it + 1}/{iterations}: mean target {target.mean():.3f}")

    def choose(features):
        return coder.rates(
            _q_all(reg, features, coder, allowed, behaviour, support).argmax(axis=1)
        )

    choose.q_values = lambda features: _q_all(
        reg, features, coder, allowed, behaviour, support
    )
    return choose
