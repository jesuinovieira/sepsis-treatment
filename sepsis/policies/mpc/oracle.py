"""`mpc_oracle`: the simulator's equations and the true patient (Q3).

Nothing can know more, and the patient follows the plan exactly, so it plans once at
admission and plays the plan back. A ceiling, not a method: no real controller has
either.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from sepsis.evaluation.harness import SeedData, register
from sepsis.policies.mpc import search
from sepsis.policies.mpc.planner import Setup, batch
from sepsis.sim import sim

_HOURLY: dict[tuple, tuple[jax.Array, dict[str, float]]] = {}


@register("mpc_oracle")
def _oracle(
    data: SeedData,
    seed: int,
    hours: float = 1.0,
    steps: int = 300,
    lr: float = 0.3,
    sweeps: int = 3,
) -> sim.Controller:
    """MPC on the true model with the true patient: one plan at admission, played back.

    Below 1 h, the 1-h plan is moved to the finer clock and polished there, so the
    finer oracle is never worse than the 1-h one. Above 1 h, it plans from scratch on
    that window's actions, the ones the learners at that window choose from."""
    t0 = time.time()
    hourly = Setup.of(data, 1.0)
    st = Setup.of(data, hours)
    x0, theta = batch(data.test)
    n = x0.shape[0]
    args = (x0, theta, jnp.zeros((n, st.ticks, 2)), jnp.asarray(0), jnp.zeros(n))
    if st.every > hourly.every:
        logits = jnp.zeros((n, st.decisions, len(st.menu)))
        actions, info = search.plan(
            st, st.true, args, logits, steps, lr, range(st.decisions), sweeps
        )
    else:
        key = (id(data.test), steps, lr, sweeps)
        reused = key in _HOURLY
        if not reused:  # the finer oracle starts from the same hourly plan
            logits = jnp.zeros((n, hourly.decisions, len(hourly.menu)))
            _HOURLY[key] = search.plan(
                hourly,
                hourly.true,
                args,
                logits,
                steps,
                lr,
                range(hourly.decisions),
                sweeps,
            )
            _HOURLY[key][1]["plan_seconds"] = time.time() - t0
        actions, info = _HOURLY[key][0], dict(_HOURLY[key][1])
        if not reused:
            info.pop("plan_seconds")  # already in this call's own time
    if st.every < hourly.every:
        assert hourly.every % st.every == 0, "the clock must divide the hour"
        actions = jnp.asarray(
            search.finer(np.asarray(actions), st.menu, hourly.every // st.every)
        )
        for _ in range(sweeps):
            actions = search.polish(
                st.true, args, actions, range(st.decisions), len(st.menu)
            )
        info["hourly"] = info["polished"]
        info["polished"] = float(
            search.evaluate(st.true, args, actions, len(st.menu)).mean()
        )
    plan_np = np.asarray(actions)
    k = iter(range(st.decisions))
    controller = sim.GridPolicy(lambda f: st.dose(plan_np[:, next(k)]), st.every)
    controller.info = {  # ty: ignore[unresolved-attribute]
        "plan_relaxed": info["relaxed"],
        "plan_rounded": info["rounded"],
        "plan_hourly": info.get("hourly", info["polished"]),
        "plan_damage": info["polished"],  # should equal the simulated damage
        "fit_seconds": time.time() - t0,
        # All planning this policy needed, the reused hourly plan included
        "plan_seconds": time.time() - t0 + info.get("plan_seconds", 0.0),
    }
    return controller
