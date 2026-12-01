"""Fitted Q iteration with extremely randomized trees (Ernst, Geurts and Wehenkel, 2005)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from sepsis.sim.binning import ActionCoder
from sepsis.sim.model import TICK

if TYPE_CHECKING:
    from sepsis.sim.sim import Dose, Policy

MIN_COUNT = 50  # actions seen fewer times than this are never chosen


def fit(
    data: dict[str, np.ndarray],
    coder: ActionCoder,
    support: float | None = 0.3,
    gamma_per_hour: float = 1.0,
    iterations: int | None = None,
    seed: int = 0,
    verbose: bool = False,
    trees: int = 40,
    leaf: int = 10,
) -> Policy:
    """Run fitted Q iteration on a table from `binning.transitions`.

    With `support` set, the maximum in the Bellman target and the greedy choice only
    range over the actions that clinicians plausibly take in that state: those whose
    estimated probability is at least `support` times that of the most likely action
    (the discrete form of batch-constrained Q-learning, Fujimoto et al. 2019). With
    `support=None` this is plain fitted Q iteration, which is free to pick treatments
    the logs say nothing about.

    `gamma_per_hour = 1` matches the score: mortality weighs damage at every hour
    alike. The horizon is finite and the state holds the time, so it is well posed.

    Returns `choose(features) -> (fluid_l, vaso_rate)`, the greedy policy in the
    form `sim.GridPolicy` expects.
    """
    gamma = gamma_per_hour ** (coder.window * TICK)  # discount per window
    allowed = np.flatnonzero(coder.counts.ravel() >= MIN_COUNT)
    if iterations is None:  # one sweep per decision in an episode
        iterations = int(data["done"].size / max(data["done"].sum(), 1))
    X = _inputs(data["S"], data["A"], coder)

    # The clinicians' policy, to tell which actions they take in a state
    behaviour = None
    if support is not None:
        behaviour = ExtraTreesClassifier(
            n_estimators=100, min_samples_leaf=20, n_jobs=-1, random_state=seed
        ).fit(data["S"], data["A"])

    # Each sweep fits Q to the targets, then recomputes the targets with that Q
    target, reg = data["R"].copy(), None
    for it in range(iterations):
        reg = ExtraTreesRegressor(
            n_estimators=trees, min_samples_leaf=leaf, n_jobs=-1, random_state=seed + it
        ).fit(X, target)
        q_next = _q_all(reg, data["S2"], coder, allowed, behaviour, support).max(axis=1)
        target = data["R"] + gamma * np.where(data["done"], 0.0, q_next)
        if verbose:
            print(f"  fqi sweep {it + 1}/{iterations}: mean target {target.mean():.3f}")
    assert reg is not None, "needs at least one sweep"

    def choose(features: np.ndarray) -> Dose:
        return coder.dose(
            _q_all(reg, features, coder, allowed, behaviour, support).argmax(axis=1)
        )

    # Q values of every action, to inspect the learned policy
    choose.q_values = lambda features: _q_all(  # ty: ignore[unresolved-attribute]
        reg, features, coder, allowed, behaviour, support
    )
    return choose


def _q_all(
    reg: ExtraTreesRegressor,
    S: np.ndarray,
    coder: ActionCoder,
    allowed: np.ndarray,
    behaviour: ExtraTreesClassifier | None = None,
    support: float | None = None,
) -> np.ndarray:
    """Q values of every action, with -inf for the actions the policy may not take."""
    q = np.full((S.shape[0], coder.n_actions), -np.inf, np.float32)
    for a in allowed:
        q[:, a] = reg.predict(_inputs(S, np.full(S.shape[0], a), coder))

    # Support constraint: drop actions much less likely than the clinicians' favourite
    if behaviour is not None:
        assert support is not None  # `fit` fits `behaviour` only when it is set
        prob = np.zeros_like(q)
        prob[:, behaviour.classes_] = behaviour.predict_proba(S)
        supported = prob >= support * prob.max(axis=1, keepdims=True)
        # If no allowed action is supported, keep the allowed one clinicians favour most
        none = ~supported[:, allowed].any(axis=1)
        if none.any():
            supported[none, allowed[prob[np.ix_(none, allowed)].argmax(axis=1)]] = True
        q[~supported] = -np.inf
    return q


def _inputs(S: np.ndarray, a: ArrayLike, coder: ActionCoder) -> np.ndarray:
    """Regressor input: the state, then the fluid and vasopressor levels of `a`."""
    fl, va = coder.decode(np.asarray(a))
    return np.column_stack([S, fl, va])
