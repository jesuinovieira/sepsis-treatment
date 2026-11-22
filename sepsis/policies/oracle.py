"""Q3 oracles as harness policies: plans made with the true model and the true state.

No real controller has either, so these rows are ceilings, not methods. The oracle
plans each test patient's whole stay in advance (`mpc.OpenLoop`): with nothing hidden
there is nothing to react to, so deciding more often only means holding a dose for
less time.

List this module under `plugins:` in a config (`configs/sim/oracle.yaml`).
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.evaluation.harness import SeedData, register
from sepsis.policies import mpc
from sepsis.sim import model, sim

# Any dose: up to the rate of a bolus, and the simulator's largest vasopressor rate
HI = jnp.array([mpc.BOLUS_RATE, sim.VASO_MAX])
# A first guess besides the clinician's own treatment: a little of both, all along
LOW_DOSE = jnp.array([0.1, 0.05])


def any_dose(
    patients: model.Patients,
    hours: float,
    follow_up: float,
    block_ticks: int,
    steps: int = 600,
    coarser: Sequence[jax.Array] = (),
) -> tuple[jax.Array, jax.Array]:
    """The best any-dose plan found for each patient, and its damage.

    Doses are held over blocks of `block_ticks` ticks. The search (`mpc.planner`)
    integrates in 5-minute steps and starts from the clinician's treatment of these
    patients, from a low constant dose, and from each plan of `coarser`: plans with
    longer blocks, already on this block grid. Those are also plans of this kind, so
    the result is never worse than any of them. Returns (blocks, damage), the damage
    with the simulator's own 1-minute steps.

    Gradient descent proves nothing: this is the best plan found, not the best plan.
    """
    ticks, tail = round(hours / model.TICK), round(follow_up / model.TICK)
    if ticks % block_ticks:
        raise ValueError("the stay must be a whole number of blocks")
    context = mpc.true_context(patients)
    fast = mpc.true_damage(block_ticks, tail, dt=model.TICK, tail_dt=model.TICK)
    exact = jax.jit(jax.vmap(mpc.true_damage(block_ticks, tail)))

    clinician = sim.simulate(patients, sim.Clinician(eps=0.0), hours, 0, follow_up)
    like_clinician = mpc.log_blocks(clinician, block_ticks)
    starts = [like_clinician, jnp.broadcast_to(LOW_DOSE, like_clinician.shape)]
    plan = mpc.planner(fast, HI, steps=steps)
    found, _ = mpc.from_starts(plan, context, [*starts, *coarser])
    return mpc.keep_best(*((b, exact(b, context)) for b in (found, *coarser)))


# Plans already searched in this run: a seed's 1 h plan serves its own row and the
# 5 min row that must not lose to it. A search takes minutes per 1,000 patients.
_PLANS: dict[tuple, tuple[jax.Array, jax.Array]] = {}


def _planned(
    data: SeedData, block_ticks: int, steps: int, coarser: Sequence[jax.Array] = ()
) -> tuple[jax.Array, jax.Array]:
    """`any_dose` on a seed's test patients, searched once per run."""
    settings = tuple(sorted(data.cfg.items()))
    key = (data.seed, settings, block_ticks, steps, len(coarser))
    if key not in _PLANS:
        horizon = (data.cfg["episode_hours"], data.cfg["follow_up_hours"])
        _PLANS[key] = any_dose(data.test, *horizon, block_ticks, steps, coarser)
    return _PLANS[key]


@register("oracle_any_dose")
def oracle_any_dose(
    data: SeedData,
    seed: int,
    minutes: float = 60.0,
    within: Sequence[float] = (),
    steps: int = 600,
) -> sim.Controller:
    """Any dose, held `minutes` at a time, planned on the test patients themselves.

    `within` lists longer holds (minutes, multiples of `minutes`) whose plans this
    one must not lose to: each is searched first and handed to this search.
    """
    block = round(minutes / 60.0 / model.TICK)
    t0 = time.time()
    coarser = []
    for longer in within:
        long_block = round(longer / 60.0 / model.TICK)
        if long_block % block:
            raise ValueError(f"{longer} is not a multiple of {minutes} minutes")
        blocks, _ = _planned(data, long_block, steps)
        coarser.append(jnp.repeat(blocks, long_block // block, axis=1))
    blocks, damage = _planned(data, block, steps, coarser)
    controller = mpc.OpenLoop(np.asarray(blocks), block)
    controller.info = {  # ty: ignore[unresolved-attribute]
        "planned_damage": float(damage.mean()),
        "plan_seconds": time.time() - t0,
    }
    return controller
