"""Off-policy estimates on the event clock: one row per clinician decision
(`sepsis.sim.events`), where a policy and the clinician share a clock and a
vocabulary. For the harness: list `sepsis.evaluation.ope_event` under `plugins:`.

Policies
* `bc_event`: the clinician cloned on the event-clock table of the training logs.
  With `sample: true` it draws each decision from the cloned probabilities: the
  clinician copy, deciding at every reading as the clinician does. `extra: false`
  shows it the window tables' seven features only.
* `fqi_event`: fitted Q iteration on the same table, with the window learners'
  support constraint (`support`, null for none): a learner that decides at every
  reading, the event-clock counterpart of `fqi`. `action: level` codes the
  vasopressor as the window tables do (`events.EventLevelCoder`), for the ablation of
  the action coding; such a policy is scored on a table in its own coding.

Estimators, for event-clock policies (NaN for any other, as `wis` and `fqe` are NaN
for these)
* `wis_event`: weighted importance sampling over a stay's decisions (`ope.wis`). The
  clinician's probabilities are estimated as on the window tables (`behaviour:
  estimated`, the cross-fitted classifier, with its `recipe`, `cross_fit` and
  `floor`), or read from the simulator (`behaviour: exact`, column `wis_event_exact`).
  The exact ones exist only here: `Log.act_prob` is the probability of one decision,
  and a row is one decision (NaN for a policy on levels, where several decisions
  share an action). `soften` as `wis`.
* `fqe_event`: fitted Q evaluation (`ope.fqe`) on the same table.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sepsis.evaluation import ope
from sepsis.evaluation.harness import SeedData, _slug, register, register_estimator
from sepsis.policies import bc, event
from sepsis.sim import binning, events, model, sim


@dataclass
class EventTable(ope.Table):
    """`ope.Table` on the event clock, with the clinician's exact probability of the
    action it took in each row."""

    act_prob: np.ndarray | None = None


CODERS = {"change": events.EventCoder, "level": events.EventLevelCoder}


def bin_logs(
    log: sim.Log, action: str = "change"
) -> tuple[ope.Binned, np.ndarray | None]:
    """The event-clock table of `log`, the clinician's side, and its exact
    probabilities (None when the vasopressor is coded as a level)."""
    coder = CODERS[action].fit(log)
    t = events.transitions(log, coder)
    binned = ope.Binned(
        S=t["S"],
        A=t["A"],
        S2=t["S2"],
        done=t["done"],
        patient=t["patient"],
        mortality=model.mortality(log.final_damage),
        coder=coder,  # ty: ignore[invalid-argument-type]  # an event coder: same use
    )
    return binned, t.get("act_prob")


def _action(controller: event.EventPolicy) -> str:
    """The action coding of an event-clock policy: a key of `CODERS`."""
    return next(k for k, cls in CODERS.items() if type(controller.coder) is cls)


def ask_policy(
    controller: sim.Controller, b: ope.Binned, act_prob: np.ndarray | None
) -> EventTable | None:
    """What an event-clock policy would do in each row of `b`; None for any other."""
    if not isinstance(controller, event.EventPolicy):
        return None
    fields = {k: getattr(b, k) for k in ope.Binned.__dataclass_fields__}
    probs = getattr(controller, "action_probs", None)
    if probs is None:
        pi, pi2 = controller.choose(b.S), controller.choose(b.S2)
        return EventTable(**fields, pi=pi, pi2=pi2, act_prob=act_prob)
    P, P2 = probs(b.S), probs(b.S2)
    return EventTable(
        **fields, pi=P.argmax(axis=1), pi2=P2.argmax(axis=1), P=P, P2=P2,
        act_prob=act_prob,
    )  # fmt: skip


def _table(controller: sim.Controller, data: SeedData) -> EventTable | None:
    """The held-out event-clock table with this controller's answers, built once per
    seed and action coding and asked once per policy; the answers are saved next to
    the run's results (`answers/seed<k>-<policy>-event.npz`)."""
    if not isinstance(controller, event.EventPolicy):
        return None
    if not hasattr(controller, "_event_table"):
        action = _action(controller)
        binned, act_prob = ope._cached(
            data, ("event_table", action), lambda: bin_logs(data.ope_logs, action)
        )
        t = ask_policy(controller, binned, act_prob)
        controller._event_table = t  # ty: ignore[invalid-assignment]
        run_dir, name = (
            getattr(controller, "run_dir", None),
            getattr(controller, "name", None),
        )
        if t is not None and run_dir is not None and name is not None:
            folder = Path(run_dir) / "answers"
            folder.mkdir(parents=True, exist_ok=True)
            arrays: dict[str, Any] = {"pi": t.pi, "pi2": t.pi2}
            if t.P is not None:
                arrays |= {"P": t.P, "P2": t.P2}
            np.savez_compressed(
                folder / f"seed{data.seed}-{_slug(name)}-event.npz",
                **arrays,
            )
    return controller._event_table  # ty: ignore[unresolved-attribute]


def wis_columns(
    behaviour: str, recipe: str, cross_fit: bool, soften: float | None, floor: float
) -> tuple[str, ...]:
    """`wis_event` (`wis_event_exact`) plus the settings that differ from the default,
    and its diagnostics, named as `wis`'s."""
    base = "wis_event" + ("_exact" if behaviour == "exact" else "")
    if behaviour == "exact":  # the classifier's settings do not apply
        recipe, cross_fit, floor = "sharp", True, ope.MIN_PROB
    names = ope._wis_columns("policy", recipe, cross_fit, soften, floor)
    return tuple(base + n.removeprefix("wis") for n in names)


@register_estimator("wis_event")
def wis_estimator(
    controller: sim.Controller,
    data: SeedData,
    seed: int,
    behaviour: str = "estimated",
    recipe: str = "sharp",
    cross_fit: bool = True,
    soften: float | None = None,
    floor: float = ope.MIN_PROB,
) -> dict[str, Any]:
    """Columns `<name>`, `<name>_ess`, `<name>_matched`, `<name>_agree` (`ope.wis`)."""
    assert behaviour in ("estimated", "exact"), behaviour
    cols = wis_columns(behaviour, recipe, cross_fit, soften, floor)
    t = _table(controller, data)
    if t is None:
        return dict.fromkeys(cols, np.nan)
    if behaviour == "exact":
        if t.act_prob is None:  # coded as levels: no exact probability of an action
            return dict.fromkeys(cols, np.nan)
        prob = t.act_prob
    else:
        P_b = ope._cached(
            data,
            ("event_prob", _action(controller), recipe, cross_fit, floor),  # ty: ignore[invalid-argument-type]
            lambda: ope.behaviour_prob(
                t.S, t.A, t.patient, t.coder.n_actions, seed, recipe, cross_fit, floor
            ),
        )
        prob = P_b[np.arange(t.A.size), t.A]
    agree = t.pi == t.A
    pi_prob = t.prob_of(t.A)
    if soften is not None and t.P is None:
        pi_prob = np.where(agree, soften, (1.0 - soften) / (t.coder.n_actions - 1))
    out = ope.wis(pi_prob, prob, t.patient, t.mortality)
    values = (out["estimate"], out["ess"], out["matched"], float(agree.mean()))
    return dict(zip(cols, values, strict=True))


@register_estimator("fqe_event")
def fqe_estimator(
    controller: sim.Controller, data: SeedData, seed: int, model: str = "trees"
) -> dict[str, Any]:
    """Columns `fqe_event` and `fqe_event_sweeps` (`_knn` for that regression family)."""
    name = "fqe_event" + ("" if model == "trees" else f"_{model}")
    t = _table(controller, data)
    if t is None:
        return {name: np.nan, f"{name}_sweeps": np.nan}
    value, sweeps = ope.fqe(t, seed, model=model)
    return {name: value, f"{name}_sweeps": sweeps}


@register("bc_event")
def _bc_event(
    data: SeedData, seed: int, sample: bool = False, extra: bool = True
) -> sim.Controller:
    """Behaviour cloning on the event-clock table of the training logs (`bc.fit`):
    the clinician's most likely action at each reading, or with `sample` one drawn
    from its estimated probabilities."""
    coder, table = _train_table(data, "change")
    width = len(events.FEATURES) if extra else len(binning.FEATURES)
    t0 = time.time()
    cut = dict(table, S=table["S"][:, :width])
    fitted = bc.fit(cut, coder, seed=seed)  # ty: ignore[invalid-argument-type]

    def probs(features: np.ndarray) -> np.ndarray:
        return fitted(features[:, :width])

    controller = event.Sampled(probs, coder) if sample else event.greedy(probs, coder)
    controller.info = {"fit_seconds": time.time() - t0}  # ty: ignore[unresolved-attribute]
    return controller


@register("fqi_event")
def _fqi_event(
    data: SeedData,
    seed: int,
    support: float | None = 0.3,
    extra: bool = True,
    action: str = "change",
) -> sim.Controller:
    """Fitted Q iteration on the event-clock table of the training logs
    (`event.fit_fqi`): a learner that decides at every reading. `action` is how the
    vasopressor is coded: its `change` in steps, or its `level` as on the window
    tables."""
    coder, table = _train_table(data, action)
    width = len(events.FEATURES) if extra else len(binning.FEATURES)
    cut = dict(table, S=table["S"][:, :width], S2=table["S2"][:, :width])
    t0 = time.time()
    fitted = event.fit_fqi(cut, coder, support=support, seed=seed)
    controller = event.EventPolicy(lambda s: fitted(s[:, :width]), coder)
    controller.info = {"fit_seconds": time.time() - t0}  # ty: ignore[unresolved-attribute]
    return controller


def _train_table(
    data: SeedData, action: str
) -> tuple[events.Coder, dict[str, np.ndarray]]:
    """The event-clock table of the training logs and its coder, built once per seed
    and action coding."""

    def build() -> tuple[events.Coder, dict[str, np.ndarray]]:
        coder = CODERS[action].fit(data.logs)
        return coder, events.transitions(data.logs, coder)

    return ope._cached(data, ("event_train", action), build)
