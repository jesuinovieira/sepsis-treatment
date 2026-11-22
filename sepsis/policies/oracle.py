"""Q3 oracles as harness policies: plans made with the true model and the true state.

No real controller has either, so these rows are ceilings, not methods. The oracle
plans each test patient's whole stay in advance (`mpc.OpenLoop`): with nothing hidden
there is nothing to react to, so deciding more often only means committing to a dose
for less time.

Two oracles, deciding on the same clock and giving fluid the same way, as the
learner's actions are played (`sim.GridPolicy`): a volume per window, given from the
start of the window at the rate of a bolus, and a vasopressor rate held throughout.

* `oracle_any_dose`: any volume and any rate;
* `oracle_levels`: only the learner's 12 actions.

So every plan of the second is a plan of the first, and the difference between the
two rows is the cost of the dose levels alone.

List this module under `plugins:` in a config (`configs/sim/oracle.yaml`).
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.evaluation.harness import SeedData, register
from sepsis.policies import mpc, search
from sepsis.sim import binning, model, sim

# A first guess besides the clinician's own treatment: a little of both, all along
LOW_FLUID, LOW_VASO = 0.1, 0.05  # L/h, vasopressor rate
# `oracle_levels` search settings, also used when its plans are handed to another row
CAPS, SWEEPS = (64, 2000), 10


def block_ticks(window: int) -> int:
    """Ticks per block of an any-dose plan: a bolus long, or the window if shorter."""
    return min(window, search.SUB)


def delivered(choices: jax.Array, window: int) -> jax.Array:
    """Choices (..., n_windows, 2), litres of fluid and a vasopressor rate per window
    of `window` ticks, as rates over blocks of `block_ticks(window)` ticks.

    The fluid fills the window's blocks in order at the rate of a bolus; what is left
    for the last block it reaches is spread over that block.
    """
    block = block_ticks(window)
    per_window, hours = window // block, block * model.TICK
    most = mpc.BOLUS_RATE * hours  # litres a block can take
    before = jnp.arange(per_window) * most
    fluid = jnp.clip(choices[..., :1] - before, 0.0, most) / hours
    vaso = jnp.repeat(choices[..., 1:], per_window, axis=-1)
    rates = jnp.stack([fluid, vaso], axis=-1)
    return rates.reshape(*choices.shape[:-2], -1, 2)


def chosen(rates: jax.Array, window: int) -> jax.Array:
    """Rates per tick (n, ticks, 2) as choices (n, n_windows, 2): the litres given
    in each window and its mean vasopressor rate."""
    per = rates.reshape(rates.shape[0], -1, window, 2)
    litres = per[..., 0].sum(axis=2) * model.TICK
    return jnp.stack([litres, per[..., 1].mean(axis=2)], axis=-1)


def any_dose(
    patients: model.Patients,
    hours: float,
    follow_up: float,
    window: int,
    steps: int = 600,
    others: Sequence[np.ndarray] = (),
) -> tuple[jax.Array, jax.Array]:
    """The best any-dose plan found for each patient, and its damage.

    One choice per `window` ticks (see `delivered`). The search (`mpc.planner`)
    integrates in 5-minute steps and starts from the clinician's treatment of these
    patients, from a low constant dose, and from each plan of `others` (rates per
    tick, (n, ticks, 2)): plans that are also plans of this kind, such as one with
    longer windows or with the learner's actions. The result is never worse than any
    of them. Returns (blocks of `block_ticks(window)` ticks, damage), the damage with
    the simulator's own 1-minute steps.

    Gradient descent proves nothing: this is the best plan found, not the best plan.
    """
    ticks, tail = round(hours / model.TICK), round(follow_up / model.TICK)
    if ticks % window:
        raise ValueError("the stay must be a whole number of windows")
    block = block_ticks(window)
    context = mpc.true_context(patients)
    blocks_cost = mpc.true_damage(block, tail, dt=model.TICK, tail_dt=model.TICK)
    exact = jax.jit(jax.vmap(mpc.true_damage(block, tail)))

    def fast(choices: jax.Array, context: dict) -> jax.Array:
        return blocks_cost(delivered(choices, window), context)

    window_hours = window * model.TICK
    hi = jnp.array([mpc.BOLUS_RATE * window_hours, sim.VASO_MAX])
    clinician = sim.simulate(patients, sim.Clinician(eps=0.0), hours, 0, follow_up)
    like_clinician = chosen(mpc.log_blocks(clinician, 1), window)
    low = jnp.array([LOW_FLUID * window_hours, LOW_VASO])
    starts = [like_clinician, jnp.broadcast_to(low, like_clinician.shape)]
    starts += [chosen(jnp.asarray(o), window) for o in others]
    found, _ = mpc.from_starts(mpc.planner(fast, hi, steps=steps), context, starts)

    n = like_clinician.shape[0]
    kept = [jnp.asarray(o).reshape(n, -1, block, 2).mean(axis=2) for o in others]
    plans = (delivered(found, window), *kept)
    return mpc.keep_best(*((b, exact(b, context)) for b in plans))


# Plans already searched in this run: a seed's 1 h plan serves its own row and the
# rows that must not lose to it. A search takes minutes per 1,000 patients.
_PLANS: dict[tuple, tuple] = {}


@register("oracle_any_dose")
def oracle_any_dose(
    data: SeedData,
    seed: int,
    minutes: float = 60.0,
    within: Sequence[float] = (),
    levels: dict | None = None,
    steps: int = 600,
) -> sim.Controller:
    """Any dose, chosen every `minutes`, planned on the test patients themselves.

    This row must not lose to the plans it contains, so they are searched first and
    handed to its search: those of the longer windows in `within` (minutes, multiples
    of `minutes`), and those of `oracle_levels` with the settings `levels` (`hours`,
    which must equal this window, and `from_hours` if any). A window in `within` is
    taken from the latest row of the run with that window, so list longer windows
    first in the config.
    """
    window = round(minutes / 60.0 / model.TICK)
    settings = tuple(sorted(data.cfg.items()))
    with_levels = tuple(sorted((levels or {}).items()))
    key = (data.seed, settings, "any", window, steps, tuple(within), with_levels)
    t0 = time.time()
    if key not in _PLANS:
        others = []
        for longer in within:
            if round(longer / 60.0 / model.TICK) % window:
                raise ValueError(f"{longer} is not a multiple of {minutes} minutes")
            row = (data.seed, settings, "row", round(longer / 60.0 / model.TICK))
            if row not in _PLANS:  # not a row of this run yet: search it plainly
                oracle_any_dose(data, seed, longer, steps=steps)
            others.append(_PLANS[row])
        if levels is not None:
            if round(levels["hours"] / model.TICK) != window:
                raise ValueError("the levels plan must decide on this row's clock")
            _, plans, _, coder = _levels(
                data, levels["hours"], levels.get("from_hours"), CAPS, SWEEPS
            )
            blocks = search.plan_blocks(search.level_rates(coder), plans)
            others.append(np.repeat(blocks, search.SUB, axis=1))
        horizon = (data.cfg["episode_hours"], data.cfg["follow_up_hours"])
        _PLANS[key] = any_dose(data.test, *horizon, window, steps, others)
    blocks, damage = _PLANS[key]
    controller = mpc.OpenLoop(np.asarray(blocks), block_ticks(window))
    _PLANS[(data.seed, settings, "row", window)] = controller.rates  # for `within`
    controller.info = {  # ty: ignore[unresolved-attribute]
        "planned_damage": float(damage.mean()),
        "plan_seconds": time.time() - t0,
    }
    return controller


def _levels(
    data: SeedData,
    hours: float,
    from_hours: float | None,
    caps: tuple[int, ...],
    sweeps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, binning.ActionCoder]:
    """Plans with the learner's actions every `hours`, searched once per run:
    (damage, plans, proven, the action coder)."""
    key = (data.seed, tuple(sorted(data.cfg.items())), hours, from_hours, caps, sweeps)
    if key in _PLANS:
        return _PLANS[key]
    coder = binning.ActionCoder.fit(data.logs, round(hours / model.TICK))
    rates = search.level_rates(coder)
    tail = round(data.cfg["follow_up_hours"] / model.TICK)
    n_windows = round(data.cfg["episode_hours"] / hours)
    if from_hours is None:
        damage, plans, proven = search.best_plans(
            data.test, rates, n_windows, tail, caps
        )
    else:
        _, longer, _, long_coder = _levels(data, from_hours, None, caps, sweeps)
        # Two starts for the descent, the better result kept for each patient: the
        # longer plan written with this window, and the any-dose plan of this window
        # (searched without this plan, which it is otherwise handed) rounded.
        any_dose_plan = oracle_any_dose(
            data, data.seed, hours * 60.0, within=[from_hours * 60.0]
        ).rates
        starts = (
            search.finer(longer, long_coder, coder),
            search.sum_up(chosen(jnp.asarray(any_dose_plan), coder.window), coder),
        )
        found = [search.descend(data.test, rates, s, tail, sweeps) for s in starts]
        second = found[1][0] < found[0][0]
        damage = np.where(second, found[1][0], found[0][0])
        plans = np.where(second[:, None], found[1][1], found[0][1])
        proven = np.zeros(len(plans), bool)
    _PLANS[key] = damage, plans, proven, coder
    return _PLANS[key]


@register("oracle_levels")
def oracle_levels(
    data: SeedData,
    seed: int,
    hours: float = 4.0,
    from_hours: float | None = None,
    caps: Sequence[int] = CAPS,
    sweeps: int = SWEEPS,
) -> sim.Controller:
    """The learner's own actions every `hours`, chosen with the true model and state.

    The actions are those FQI gets on this seed (`binning.ActionCoder` fitted on the
    training logs), all of them, with no support constraint. Without `from_hours`,
    branch and bound in passes of `caps`: the best plan there is on the patients it
    could prove (column `proven_share`), the best found on the others. With
    `from_hours`, a longer window that `hours` divides: greedy descent from two
    starts, that window's plans written with this one and the any-dose plan of this
    window rounded to the actions (`search.sum_up`). The better result is kept for
    each patient: best found, never proven.
    """
    t0 = time.time()
    damage, plans, proven, coder = _levels(data, hours, from_hours, tuple(caps), sweeps)
    blocks = search.plan_blocks(search.level_rates(coder), plans)
    controller = mpc.OpenLoop(blocks, search.SUB)
    controller.info = {  # ty: ignore[unresolved-attribute]
        "planned_damage": float(damage.mean()),
        "proven_share": float(proven.mean()),
        "plan_seconds": time.time() - t0,
    }
    return controller
