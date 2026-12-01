"""Off-policy estimates of a policy's mortality from the clinician's held-out logs.

Three estimators, registered for the harness (list `sepsis.evaluation.ope` under
`plugins:` in a config):

* `wis`: weighted importance sampling. Each held-out stay is weighted by how likely
  the policy was to take every action the clinician took, relative to the clinician;
  the estimate is the weighted mean of the stays' mortality. A deterministic policy
  gives weight only to the stays where the clinician did exactly what it would do at
  every decision, so the weight falls on a few stays (see the `_ess` and `_matched`
  columns).
* `fqe`: fitted Q evaluation. A regression of the outcome on (state, action), fitted
  backwards through the stay with the policy's own action plugged in at the next
  state, then read off at admission. Needs no overlap, but trusts the regression
  where the logs say little, and says nothing when it does.
* `logged`: the clinician's own mortality in the held-out logs. Ignores the policy;
  the reference a useful estimator must beat.

Both estimators work on the held-out logs binned into the same kind of table the
policy was trained on (`binning.transitions`): one row per patient and window, the
state at `align`, the window's treatment as a (fluid, vasopressor) level. Only grid
policies can be asked what they would do in a state (`sim.GridPolicy`, e.g. FQI);
a policy that reads the whole chart answers through `register_answers` (MPC, see
`ope_replay`); other controllers get NaN. Estimates are mortalities, like the truth
(`true_value`): WIS reweights each stay's death probability, FQE fits a terminal
reward equal to it.

Why the behaviour probabilities are estimated rather than read from the logs. The
scripted clinician logs the exact probability of each of its decisions
(`Log.act_prob`), but those decisions are per charted tick (a bolus or not, a
vasopressor step) while the table's action summarises a whole window (litres
started, largest rate). The probability of a window's summary is a sum over every
tick sequence that produces it and has no closed form. So, as the AI Clinician does
with counts per state cluster, the behaviour policy is estimated from the binned
logs themselves, with a classifier on the same features the policy sees. That
estimate is part of the instrument under test, and two of its choices are settings
so their effect can be measured: the classifier's sharpness (`recipe`) and whether
each patient is scored by trees that never saw it (`cross_fit`).

Settings of an estimator entry, each written into the column name when it differs
from the default: `align` (`policy`, the alignment the policy was trained on;
`same`; `before`), `recipe` (`sharp`, `smooth`), `cross_fit` (true, false),
`soften` (none, or the probability the policy is scored as giving its own action),
`floor` (the least behaviour probability a row is scored with; default `MIN_PROB`, a
value other than the default is written into the name, `wis_floor1e-06`).
So `{estimator: wis, align: same}` writes `wis_same`, and `{estimator: wis,
soften: 0.99}` writes `wis_soft` (another level writes its percentage, `wis_soft90`).
`{estimator: fqe, model: knn}` writes `fqe_knn`. Tables and behaviour probabilities depend on
the window and these settings, not on the policy, and are cached per seed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sepsis.evaluation.harness import SeedData, _slug, register_estimator
from sepsis.policies.fqi import _inputs
from sepsis.sim import binning, model, sim

# Floor on an estimated behaviour probability. The scripted clinician takes a random action
# a fifth of the time, so no action's true probability is below about 0.2 / 12 at tick level;
# a classifier's zero is an estimation error, and dividing by it (a floor of 1e-6 was the
# first version) let a handful of rows carry all the weight. Decision 2026-11-22.
MIN_PROB = 0.02
FOLDS = 5  # cross-fitting folds for the behaviour classifier
# How the behaviour classifier is grown. `sharp` can commit to an action (every
# feature considered at each split, small leaves); `smooth` is the recipe FQI uses for
# its support constraint, which pulls probabilities toward uniform.
RECIPES = {
    "sharp": {"n_estimators": 100, "min_samples_leaf": 5, "max_features": None},
    "smooth": {"n_estimators": 100, "min_samples_leaf": 20, "max_features": "sqrt"},
}
ALIGNS = ("policy", "same", "before")
# Regression families for FQE, by name; each takes a seed
FQE_MODELS = {
    "trees": lambda seed: ExtraTreesRegressor(
        n_estimators=40, min_samples_leaf=10, n_jobs=-1, random_state=seed
    ),
    "knn": lambda seed: make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=20),  # uniform: distance
    ),  # weights memorise the training rows and the sweep returns the logged outcomes
}
FQE_TOL = 0.002  # sweeps stop once the admission estimate moves less than this
FQE_MAX_SWEEPS = 4  # ... or after this many sweeps per window


def _soft_flag(soften: float) -> str:
    """`soft` for the AI Clinician's 0.99, else the level as a percentage (`soft90`)."""
    return "soft" if soften == 0.99 else f"soft{int(round(soften * 100))}"


# ---------------------------------------------------------------- the held-out table
@dataclass
class Binned:
    """The held-out logs binned at one window and alignment: the clinician's side."""

    S: np.ndarray  # (rows, features) state the policy is asked in
    A: np.ndarray  # (rows,) action the clinician took, as an index
    S2: np.ndarray  # (rows, features) next state
    done: np.ndarray  # (rows,) last window of the stay
    patient: np.ndarray  # (rows,) which held-out patient the row belongs to
    mortality: np.ndarray  # (patients,) the stay's outcome
    coder: binning.ActionCoder

    @property
    def n(self) -> int:
        return self.mortality.size


@dataclass
class Table(Binned):
    """A `Binned` table with what the policy would do in each row.

    A deterministic policy has one action per row (`pi`, `pi2`). A stochastic one
    also has its probability of every action (`P`, `P2`); `pi` is then its most
    likely action.
    """

    pi: np.ndarray  # (rows,) action the policy takes in S
    pi2: np.ndarray  # (rows,) action the policy takes in S2
    P: np.ndarray | None = None  # (rows, actions) its probabilities in S, if stochastic
    P2: np.ndarray | None = None  # (rows, actions) the same in S2

    def prob_of(self, a: np.ndarray) -> np.ndarray:
        """The policy's probability of action `a` in each row of S (1 or 0 if it is
        deterministic)."""
        if self.P is None:
            return (self.pi == a).astype(float)
        return self.P[np.arange(a.size), a]


def bin_logs(log: sim.Log, window: int, align: str) -> Binned:
    """Bin `log` into windows of `window` ticks, states at `align`."""
    # The coder's levels are fixed edges, so which logs it is fitted on does not
    # matter; it only supplies the action indexing
    coder = binning.ActionCoder.fit(log, window)
    t = binning.transitions(log, window, align, coder)
    rows, k = t["A"].size, log.ticks // window
    assert rows == log.n * k, (
        "transitions is expected to stack windows, patients within"
    )
    return Binned(
        S=t["S"],
        A=t["A"],
        S2=t["S2"],
        done=t["done"],
        patient=np.arange(rows) % log.n,
        mortality=model.mortality(log.final_damage),
        coder=coder,
    )


def ask_policy(controller: sim.Controller, b: Binned) -> Table | None:
    """What the controller would do in each row of `b`; None if it cannot be asked.

    A grid policy answers through `choose` (a dose per state). One that also has
    `action_probs(features) -> (rows, actions)` is stochastic, and its
    probabilities are kept.
    """
    choose = getattr(controller, "choose", None)
    if choose is None:
        return None
    fields = {k: getattr(b, k) for k in Binned.__dataclass_fields__}
    probs = getattr(controller, "action_probs", None)
    if probs is None:
        pi = _policy_actions(choose, b.S, b.coder)
        assert pi.shape == b.A.shape, (
            "this policy does not give one action per state: it reads the whole chart "
            "and needs `register_answers` (load sepsis.evaluation.ope_replay)"
        )
        return Table(**fields, pi=pi, pi2=_policy_actions(choose, b.S2, b.coder))
    P, P2 = probs(b.S), probs(b.S2)
    assert P.shape == (b.A.size, b.coder.n_actions), P.shape
    return Table(**fields, pi=P.argmax(axis=1), pi2=P2.argmax(axis=1), P=P, P2=P2)


def _policy_actions(
    choose: sim.Policy, S: np.ndarray, coder: binning.ActionCoder
) -> np.ndarray:
    """The policy's dose in each state, as the action index the table would give it."""
    fluid_l, vaso = choose(S)
    return coder.encode(*binning.ActionCoder.levels(fluid_l, vaso))


def resolve_align(controller: sim.Controller, align: str) -> str:
    """`"policy"` means the alignment the policy was trained on (`"same"` if unknown).
    A policy that answers for itself decides from the chart before the window:
    `"before"`."""
    assert align in ALIGNS, align
    if align == "policy":
        own = getattr(controller, "entry", {}).get("policy") in OWN_ANSWERS
        return "before" if own else getattr(controller, "align", "same")
    return align


# ---------------------------------------------------------------- the estimators
def behaviour_prob(
    S: np.ndarray,
    A: np.ndarray,
    patient: np.ndarray,
    n_actions: int,
    seed: int,
    recipe: str = "sharp",
    cross_fit: bool = True,
    floor: float = MIN_PROB,
) -> np.ndarray:
    """Estimated probability that the clinician takes each action in each row,
    (rows, n_actions); the logged action's is `P[np.arange(rows), A]`.

    With `cross_fit`, each row's probabilities come from trees that never saw that
    patient, so a rare action does not look likely just because it happened.
    Without it, one fit on every row scores those same rows (the AI Clinician's
    counts per cluster have the same flaw).
    """
    settings = RECIPES[recipe]
    if cross_fit:
        folds = GroupKFold(min(FOLDS, np.unique(patient).size)).split(S, A, patient)
    else:
        folds = [(np.arange(A.size), np.arange(A.size))]
    P = np.zeros((A.size, n_actions))
    for fit, held in folds:
        clf = ExtraTreesClassifier(**settings, n_jobs=-1, random_state=seed).fit(
            S[fit], A[fit]
        )
        P[np.ix_(held, clf.classes_)] = clf.predict_proba(S[held])
    P = np.maximum(P, floor)  # actions unseen in a fit get the floor, not 0
    return P / P.sum(axis=1, keepdims=True)


def wis(
    pi_prob: np.ndarray,
    prob: np.ndarray,
    patient: np.ndarray,
    outcome: np.ndarray,
) -> dict[str, float]:
    """Weighted importance sampling of `outcome`.

    A row's ratio is the policy's probability of the logged action (`pi_prob`: 1 or
    0 for a deterministic policy, see `soften`) over the clinician's (`prob`); a
    stay's weight is the product over its rows. Returns the weighted mean, the
    effective sample size (sum w)^2 / sum w^2, and how many stays carry any weight.
    """
    with np.errstate(divide="ignore"):
        log_ratio = np.log(pi_prob) - np.log(prob)
    log_w = np.zeros(outcome.size)
    np.add.at(log_w, patient, log_ratio)
    matched = int(np.isfinite(log_w).sum())
    if matched == 0:
        return {"estimate": np.nan, "ess": 0.0, "matched": 0}
    w = np.exp(log_w - log_w[np.isfinite(log_w)].max())  # scale-free: WIS normalises
    return {
        "estimate": float((w * outcome).sum() / w.sum()),
        "ess": float(w.sum() ** 2 / (w**2).sum()),
        "matched": matched,
    }


def fqe(
    t: Table, seed: int, iterations: int | None = None, model: str = "trees"
) -> tuple[float, int]:
    """Fitted Q evaluation of the policy's mortality, and the sweeps it took.

    The reward is the stay's mortality at its last window and zero before, so the
    value at admission is the probability of death. Sweeps run until the admission
    estimate moves by less than `FQE_TOL` between two sweeps, after at least one
    sweep per window and at most `FQE_MAX_SWEEPS` per window, unless `iterations`
    fixes the count (on the event clock, where stays differ in length: per decision
    of the longest stay). One sweep per window is enough only if every regression step
    passed the value on unchanged; smoothing attenuates it, and with exactly one
    sweep per window the value reaching admission was a third short on the
    clinician's own actions (decision 2026-11-23). A stochastic policy's value is
    the average of Q over its actions. Not clipped to [0, 1]: a value outside it is
    regression drift worth seeing.

    `model`: `trees` (extremely randomised trees, FQI's own family) or `knn` (20
    nearest neighbours on standardised inputs), a different family to test whether
    FQE's optimism comes from evaluating FQI with the kind of model that chose its
    actions.
    """
    value, sweeps, _ = fqe_fit(t, seed, iterations, model)
    return value, sweeps


def fqe_fit(
    t: Table, seed: int, iterations: int | None = None, model: str = "trees"
) -> tuple[float, int, Any]:
    """`fqe`, returning its last regression as well: Q(state, action), for the checks
    that look inside the estimate (`scripts/sim/q2_checks/`)."""
    assert model in FQE_MODELS, model
    r = np.where(t.done, t.mortality[t.patient], 0.0)
    horizon = int(np.bincount(t.patient).max())  # decisions in the longest stay
    least, most = (
        (iterations, iterations) if iterations else (horizon, FQE_MAX_SWEEPS * horizon)
    )
    X = _inputs(t.S, t.A, t.coder)
    first = np.zeros(t.patient.size, bool)  # each stay's first row: admission
    first[np.unique(t.patient, return_index=True)[1]] = True
    P = None if t.P is None else t.P[first]
    target, value, sweeps, reg = r.copy(), np.nan, 0, None
    while sweeps < most:
        reg = FQE_MODELS[model](seed + sweeps).fit(X, target)
        target = r + np.where(t.done, 0.0, _q_policy(reg, t.S2, t.pi2, t.P2, t.coder))
        before, value = (
            value,
            float(_q_policy(reg, t.S[first], t.pi[first], P, t.coder).mean()),
        )
        sweeps += 1
        if sweeps >= least and abs(value - before) < FQE_TOL:
            break
    return value, sweeps, reg


def _q_policy(
    reg: Any,
    S: np.ndarray,
    pi: np.ndarray,
    P: np.ndarray | None,
    coder: binning.ActionCoder,
) -> np.ndarray:
    """Q under the policy in each state: at its action, or averaged over its
    probabilities when it is stochastic."""
    if P is None:
        return reg.predict(_inputs(S, pi, coder))
    q = np.zeros(S.shape[0])
    for a in np.flatnonzero(P.any(axis=0)):
        q += P[:, a] * reg.predict(_inputs(S, np.full(S.shape[0], a), coder))
    return q


# ---------------------------------------------------------------- harness entries
# Per seed: binned tables and behaviour probabilities, shared by every policy and
# estimator entry. The harness runs seeds one after another in one process; two
# seeds at once in one process would evict each other's entries (never mixed: the
# key holds the seed).
# A policy that reads the whole chart (MPC) cannot be asked state by state. Its kind
# (the `policy:` of its config entry) registers how it answers instead:
# answers(controller, data, binned) -> (pi, pi2), an action index per row of `binned`.
# See `sepsis.evaluation.ope_replay`.
type Answers = Callable[
    [sim.Controller, SeedData, Binned], tuple[np.ndarray, np.ndarray]
]
OWN_ANSWERS: dict[str, Answers] = {}


def register_answers(*kinds: str) -> Callable[[Answers], Answers]:
    """Register how the policies of `kinds` answer on the held-out table."""

    def wrap(answers: Answers) -> Answers:
        OWN_ANSWERS.update(dict.fromkeys(kinds, answers))
        return answers

    return wrap


_cache: dict[tuple[Any, ...], Any] = {}


def _cached(data: SeedData, key: tuple[Any, ...], make: Any) -> Any:
    """`make()` once per seed and key; the cache is emptied when the seed changes."""
    seed_key = (data.seed, tuple(sorted(data.cfg.items())))
    if any(k[0] != seed_key for k in _cache):
        _cache.clear()
    full = (seed_key, *key)
    if full not in _cache:
        _cache[full] = make()
    return _cache[full]


def _table(controller: sim.Controller, data: SeedData, align: str) -> Table | None:
    """The held-out table for this controller at `align`, binned once per window."""
    window = getattr(controller, "window", None)
    if window is None:
        return None
    align = resolve_align(controller, align)
    binned = _cached(
        data, ("table", window, align), lambda: bin_logs(data.ope_logs, window, align)
    )
    asked = getattr(controller, "_ope_tables", None)  # the policy's answers, per align
    if asked is None:
        asked = controller._ope_tables = {}  # ty: ignore[unresolved-attribute]
    if align not in asked:
        own = OWN_ANSWERS.get(getattr(controller, "entry", {}).get("policy"))
        if own is None:
            asked[align] = ask_policy(controller, binned)
        else:  # its answers depend on the chart, not on S: the same at either alignment
            pi, pi2 = _cached(
                data,
                ("own", window, id(controller)),
                lambda: own(controller, data, binned),
            )
            assert pi.shape == pi2.shape == binned.A.shape, (pi.shape, pi2.shape)
            fields = {k: getattr(binned, k) for k in Binned.__dataclass_fields__}
            asked[align] = Table(**fields, pi=pi, pi2=pi2)
        _save_answers(controller, data, align, asked[align])
    return asked[align]


# ---------------------------------------------------------------- saved answers
# Everything an estimator needs from a policy is its answers on the held-out table:
# its action in each state and next state, and its probabilities when stochastic.
# Saved per run, seed, policy and alignment (`answers/seed<k>-<policy>-<align>.npz`),
# they let a new estimator run on an old batch without retraining the policies.
def _save_answers(
    controller: sim.Controller, data: SeedData, align: str, t: Table | None
) -> None:
    run_dir, name = (
        getattr(controller, "run_dir", None),
        getattr(controller, "name", None),
    )
    if t is None or run_dir is None or name is None:
        return
    folder = Path(run_dir) / "answers"
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"window": np.array(t.coder.window), "pi": t.pi, "pi2": t.pi2}
    if t.P is not None:
        arrays |= {"P": t.P, "P2": t.P2}
    np.savez_compressed(folder / f"seed{data.seed}-{_slug(name)}-{align}.npz", **arrays)


def load_answers(run_dir: Path, data: SeedData, policy: str, align: str) -> Table:
    """The held-out table of `data` with the saved answers of `policy` at `align`,
    from a run folder: what `_table` would build with the policy at hand."""
    with np.load(
        Path(run_dir) / "answers" / f"seed{data.seed}-{_slug(policy)}-{align}.npz"
    ) as f:
        saved = {k: f[k] for k in f.files}
    b = bin_logs(data.ope_logs, int(saved["window"]), align)
    fields = {k: getattr(b, k) for k in Binned.__dataclass_fields__}
    return Table(
        **fields,
        pi=saved["pi"],
        pi2=saved["pi2"],
        P=saved.get("P"),
        P2=saved.get("P2"),
    )


def _column(base: str, align: str, **flags: bool) -> str:
    """`base`, then each setting that differs from the default."""
    return "_".join([base, *([] if align == "policy" else [align]), *flags])


@register_estimator("logged")
def logged_estimator(
    controller: sim.Controller, data: SeedData, seed: int
) -> dict[str, Any]:
    return {"logged": float(model.mortality(data.ope_logs.final_damage).mean())}


def _wis_columns(
    align: str, recipe: str, cross_fit: bool, soften: float | None, floor: float
) -> tuple[str, str, str, str]:
    """`wis` plus the settings that differ from the default, and its diagnostics."""
    flags = {
        **({recipe: True} if recipe != "sharp" else {}),
        "nocf": not cross_fit,
        **({_soft_flag(soften): True} if soften is not None else {}),
        **({f"floor{floor:g}": True} if floor != MIN_PROB else {}),
    }
    name = _column("wis", align, **{k: v for k, v in flags.items() if v})
    return name, f"{name}_ess", f"{name}_matched", f"{name}_agree"


@register_estimator("wis")
def wis_estimator(
    controller: sim.Controller,
    data: SeedData,
    seed: int,
    align: str = "policy",
    recipe: str = "sharp",
    cross_fit: bool = True,
    soften: float | None = None,
    floor: float = MIN_PROB,
) -> dict[str, Any]:
    """Columns `<name>`, `<name>_ess`, `<name>_matched`, `<name>_agree`, with
    `<name>` = `wis` plus the settings that differ from the default (e.g.
    `wis_same`, `wis_smooth`, `wis_nocf`, `wis_soft`).

    A deterministic policy is strict by default: a stay has weight only where the
    policy agrees with the clinician at every decision, so over many windows it
    matches few or no stays. With `soften` (the AI Clinician uses 0.99), the policy
    is scored as taking its action with that probability and spreading the rest
    over the others. Every stay then has some weight, but a disagreeing row costs a
    factor of about (1 - soften) / 11 over the behaviour probability, so the
    estimate is in effect the outcome of the stay with the fewest disagreements
    (watch `_ess`). A stochastic policy uses its own probabilities and ignores
    `soften`. `_agree` is the share of rows where the policy's (most likely) action
    is the clinician's.
    """
    cols = _wis_columns(align, recipe, cross_fit, soften, floor)
    t = _table(controller, data, align)
    if t is None:
        return dict.fromkeys(cols, np.nan)
    P_b = _behaviour(controller, data, t, align, seed, recipe, cross_fit, floor)
    return dict(zip(cols, wis_on_table(t, P_b, soften), strict=True))


def wis_on_table(
    t: Table, P_b: np.ndarray, soften: float | None = None
) -> tuple[float, float, int, float]:
    """WIS of the policy in `t` given the behaviour probabilities `P_b`: estimate,
    ESS, stays with weight, and the share of rows where it agrees with the clinician.
    """
    agree = t.pi == t.A
    pi_prob = t.prob_of(t.A)
    if soften is not None and t.P is None:
        pi_prob = np.where(agree, soften, (1.0 - soften) / (t.coder.n_actions - 1))
    out = wis(pi_prob, P_b[np.arange(t.A.size), t.A], t.patient, t.mortality)
    return out["estimate"], out["ess"], out["matched"], float(agree.mean())


def wis_from_answers(
    run_dir: Path,
    data: SeedData,
    policy: str,
    align: str,
    soften: float | None = None,
    recipe: str = "sharp",
    cross_fit: bool = True,
    floor: float = MIN_PROB,
    cache: dict | None = None,
) -> dict[str, Any]:
    """WIS of a policy from its saved answers at `align` (`load_answers`), with the
    behaviour classifier refitted as the run fitted it: a WIS setting the run did
    not record can be computed without the policy. Same columns as `wis_estimator`.
    `cache` (one dict per seed) shares the classifier across policies, as the run did.
    """
    t = load_answers(run_dir, data, policy, align)
    key = (t.coder.window, align, recipe, cross_fit, floor)
    if cache is None or key not in cache:
        P_b = behaviour_prob(
            t.S, t.A, t.patient, t.coder.n_actions, data.seed, recipe, cross_fit, floor
        )
        if cache is not None:
            cache[key] = P_b
    else:
        P_b = cache[key]
    cols = _wis_columns(align, recipe, cross_fit, soften, floor)
    return dict(zip(cols, wis_on_table(t, P_b, soften), strict=True))


def lag_agreement(t: Table) -> dict[str, float]:
    """How often the policy's action matches the clinician's in the same window
    (`agree`) and in the previous one (`agree_prev`), and the `echo`: previous minus
    same. Needs no truth. A policy trained on states that already hold the window's
    treatment learns to repeat what was running, so on previous states it echoes the
    clinician's previous action: echo > 0 (Q2 figure 9: on all 20 seeds, for every
    policy trained on overlapping states and no other)."""
    k = t.A.size // t.n
    pi, A = t.pi.reshape(k, t.n), t.A.reshape(k, t.n)  # rows are window-major
    same, prev = float((pi == A).mean()), float((pi[1:] == A[:-1]).mean())
    return {"agree": same, "agree_prev": prev, "echo": prev - same}


def echo_from_answers(
    run_dir: Path, data: SeedData, policy: str, align: str
) -> dict[str, float]:
    """`lag_agreement` from a policy's saved answers at `align`, as columns
    `echo_<align>`, `agree_prev_<align>`."""
    t = load_answers(run_dir, data, policy, align)
    lag = lag_agreement(t)
    return {f"echo_{align}": lag["echo"], f"agree_prev_{align}": lag["agree_prev"]}


@register_estimator("fqe")
def fqe_estimator(
    controller: sim.Controller,
    data: SeedData,
    seed: int,
    align: str = "policy",
    model: str = "trees",
) -> dict[str, Any]:
    """Columns `fqe`, `fqe_support` and `fqe_sweeps` (suffixed `_same`/`_before`
    when the alignment is fixed, `_knn` for that regression family).

    `_support` is the clinician's estimated probability (default classifier) of the
    action the policy takes, averaged over the held-out states: how much of what FQE
    evaluates the logs can speak for. Low means FQE is extrapolating.
    """
    name = _column("fqe", align, **({model: True} if model != "trees" else {}))
    t = _table(controller, data, align)
    if t is None:
        return {name: np.nan, f"{name}_support": np.nan}
    P_b = _behaviour(controller, data, t, align, seed, "sharp", True)
    if t.P is None:
        support = P_b[np.arange(t.pi.size), t.pi]
    else:
        support = (P_b * t.P).sum(axis=1)
    value, sweeps = fqe(t, seed, model=model)
    return {
        name: value,
        f"{name}_support": float(support.mean()),
        f"{name}_sweeps": sweeps,
    }


def _behaviour(
    controller: sim.Controller,
    data: SeedData,
    t: Table,
    align: str,
    seed: int,
    recipe: str,
    cross_fit: bool,
    floor: float = MIN_PROB,
) -> np.ndarray:
    """The behaviour probabilities of `t`'s table, computed once per seed and setting."""
    return _cached(
        data,
        (
            "prob",
            t.coder.window,
            resolve_align(controller, align),
            recipe,
            cross_fit,
            floor,
        ),
        lambda: behaviour_prob(
            t.S, t.A, t.patient, t.coder.n_actions, seed, recipe, cross_fit, floor
        ),
    )
