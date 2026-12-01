"""Off-policy answers of a policy that reads the whole chart (MPC): a replay.

A grid learner is asked what it would do in each row of the held-out table
(`ope.ask_policy`). An MPC controller decides from the chart so far, not from a row,
so it is replayed instead: a second controller of the same config entry is built for
the held-out patients and shown the clinician's logs up to each decision. Its answer
is what it would do after the clinician's history; it is never applied, the stay goes
on along the clinician's record.

That is the policy itself, not an approximation: a controller that keeps its last plan
between decisions (`mpc_fit`, `mpc_tfm`) re-scores it against the doses in the log, so
what it answers depends only on the history it is shown.

List this module under `plugins:` (with `sepsis.evaluation.ope`) in a config that has
both MPC policies and estimators. No change to the policies: the kinds below are
registered with `ope.register_answers`, and built again through `harness.POLICIES`.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from sepsis.evaluation import harness, ope
from sepsis.evaluation.harness import SeedData
from sepsis.sim import binning, sim
from sepsis.sim.model import BOLUS_TICKS, BOLUS_VOLUME

KINDS = ("mpc_oracle", "mpc_fit", "mpc_tfm")
PER_TICK = BOLUS_VOLUME / BOLUS_TICKS  # litres a running bolus gives in one tick


def running_bolus(fluid_rate: np.ndarray, tick: int) -> np.ndarray:
    """Litres still to come at `tick` from a bolus already running, per patient: what
    `sim.GridPolicy` has queued when it decides. Read from the rates before `tick`
    only. Assumes one bolus at a time, as the clinician gives them (back-to-back
    boluses are a run of whole multiples of BOLUS_TICKS)."""
    on = fluid_rate[:, :tick] > 0
    last_off = np.where(~on, np.arange(tick), -1).max(axis=1, initial=-1)
    run = tick - 1 - last_off  # ticks of fluid just before `tick`
    return ((-run) % BOLUS_TICKS * PER_TICK).astype(np.float32)


def replay(
    controller: sim.Controller, data: SeedData, coder: binning.ActionCoder
) -> np.ndarray:
    """What the policy of `controller` would do at each of its decisions on the
    held-out logs: action indices of `coder`, (decisions, patients)."""
    entry = controller.entry  # ty: ignore[unresolved-attribute]  # set by the harness
    params = {k: v for k, v in entry.items() if k not in ("policy", "name")}
    # The factories take the patients to treat from `data.test`
    held = dataclasses.replace(data, test=data.ope_patients)
    twin = harness.POLICIES[entry["policy"]](held, data.seed, **params)
    log, window = data.ope_logs, twin.window  # ty: ignore[unresolved-attribute]
    assert window == coder.window, (window, coder.window)
    decide = getattr(twin, "decide", None)  # a `Replanner`; else a plain grid policy
    actions = []
    for tick in range(0, log.ticks // window * window, window):
        if decide is None:
            dose = twin.choose(binning.features_at(log, tick, window))  # ty: ignore[unresolved-attribute]
        else:
            dose = decide(tick, log, running_bolus(log.fluid_rate, tick))
        actions.append(coder.encode(*binning.ActionCoder.levels(*dose)))
    return np.stack(actions)


@ope.register_answers(*KINDS)
def answers(
    controller: sim.Controller, data: SeedData, binned: ope.Binned
) -> tuple[np.ndarray, np.ndarray]:
    """The replayed actions as the table's rows (windows stacked, patients within):
    in each row's state, and in its next state (the next decision's answer)."""
    t0 = time.time()
    a = replay(controller, data, binned.coder)
    nxt = np.concatenate([a[1:], a[-1:]])  # the last window has no next decision
    name = getattr(controller, "name", controller.entry["policy"])  # ty: ignore[unresolved-attribute]
    print(
        f"replayed {name} on {a.shape[1]} held-out stays in {time.time() - t0:.0f} s",
        flush=True,
    )
    return a.reshape(-1), nxt.reshape(-1)
