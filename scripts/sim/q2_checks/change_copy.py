"""Q2 check: is the vasopressor coded as a change sound on windows?

The window FQI that chooses a change of the rate (`sepsis.policies.change`) gives less
than half the clinician's vasopressor. Two checks that involve no value learning say
whether the coding or its deployment loses dose:

1. Round trip. The clinician's logged windows are coded as changes, then decoded as
   deployment decodes them (each change as the median number of steps it had in the
   logs, from the rate running): after one window, and chained over the stay.
2. A clinician copy. The clinician's change in each state, cloned and sampled, treats
   the test patients, next to the level-coded copy (`bc.Sampled`) and the clinician.
   A sound coding gives the copy about the clinician's dose.

Run: uv run python scripts/sim/q2_checks/change_copy.py [seed]
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from sepsis.evaluation import harness, true_value
from sepsis.policies import bc
from sepsis.policies.change import VASO_NOW
from sepsis.sim import binning, change, model, sim

HOURS = (4.0, 1.0)


def round_trip(log: sim.Log, window: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Per change: its share of the logged windows, the steps it is decoded as and the
    steps it had. And the mean rate at the end of a window: logged, decoded from the
    logged rate one window earlier, and decoded window after window from zero."""
    coder = change.ChangeCoder.fit(log, window)
    f, steps = coder.window_treatment(log, window)
    _, ch = coder.levels(f, steps)
    k = steps.shape[1]
    end = log.vaso_rate[:, window - 1 : k * window : window]
    start = np.concatenate([np.zeros((log.n, 1), end.dtype), end[:, :-1]], axis=1)
    move = coder.step_rep[ch] * sim.VASO_STEP
    one = np.clip(start + move, 0.0, sim.VASO_MAX)
    chained, rate = np.zeros_like(end), np.zeros(log.n)
    for j in range(k):
        rate = np.clip(rate + move[:, j], 0.0, sim.VASO_MAX)
        chained[:, j] = rate
    per_change = pd.DataFrame(
        {
            "share": [(ch == i).mean() for i in range(len(change.CHANGES))],
            "decoded_steps": coder.step_rep,
            "logged_mean": [steps[ch == i].mean() for i in range(len(change.CHANGES))],
            "logged_p10": [
                np.quantile(steps[ch == i], 0.1) for i in range(len(change.CHANGES))
            ],
            "logged_p90": [
                np.quantile(steps[ch == i], 0.9) for i in range(len(change.CHANGES))
            ],
        },
        index=list(change.CHANGES),
    )
    rates = {
        "logged": float(end.mean()),
        "decoded, one window": float(one.mean()),
        "decoded, chained": float(chained.mean()),
        "chained, mean abs error": float(np.abs(chained - end).mean()),
        "chained, last window": float(chained[:, -1].mean()),
        "logged, last window": float(end[:, -1].mean()),
    }
    return per_change, rates


class SampledChange(sim.GridPolicy):
    """Draws each window's (fluid level, vasopressor change) from the cloned
    probabilities, as `bc.Sampled` draws a level, and counts the changes drawn."""

    def __init__(
        self, probs: bc.ActionProbs, coder: change.ChangeCoder, window: int
    ) -> None:
        super().__init__(self._sample, window)
        self.action_probs, self.coder = probs, coder

    def reset(self, n: int, rng: np.random.Generator) -> None:
        super().reset(n, rng)
        self.rng = rng
        self.drawn = np.zeros(len(change.CHANGES), int)

    def _sample(self, features: np.ndarray) -> sim.Dose:
        cum = self.action_probs(features).cumsum(axis=1)
        u = self.rng.random(len(features)) * cum[:, -1]
        a = (cum < u[:, None]).sum(axis=1)
        self.drawn += np.bincount(self.coder.decode(a)[1], minlength=len(self.drawn))
        return self.coder.dose(a, features[:, VASO_NOW])


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cfg = harness.load_config("configs/sim/last/event_ablation.yaml")
    data = harness.load_data(seed, cfg["data"])
    pd.set_option("display.width", 200)

    def score(controller: sim.Controller) -> dict[str, float]:
        out = true_value.score(
            controller, data.test, seed=harness.STREAMS["score"] + seed, **data.horizon
        )
        keys = ("mortality", "vaso_mean", "vaso_peak", "fluid_l", "hypo_hours")
        return {k: out[k] for k in keys}

    rows = {
        "clinician (as logged)": score(sim.Clinician(eps=data.cfg["clinician_eps"]))
    }
    for hours in HOURS:
        window = int(round(hours / model.TICK))
        per_change, rates = round_trip(data.logs, window)
        print(f"\n== 1. round trip, {hours:g} h windows (training logs, seed {seed})")
        print(per_change.round(3).to_string())
        for name, value in rates.items():
            print(f"   mean rate, {name:26s} {value:.3f}")

        level = binning.ActionCoder.fit(data.logs, window)
        table = binning.transitions(data.logs, window, "before", level)
        copy = bc.Sampled(bc.fit(table, level, seed=seed), level, window)
        rows[f"copy, level, {hours:g} h"] = score(copy)

        coder = change.ChangeCoder.fit(data.logs, window)
        table = change.transitions(data.logs, window, coder)
        twin = SampledChange(bc.fit(table, coder, seed=seed), coder, window)  # ty: ignore[invalid-argument-type]
        rows[f"copy, change, {hours:g} h"] = score(twin)
        drawn = twin.drawn / twin.drawn.sum()
        print(
            "   changes the copy drew on the test patients: "
            + ", ".join(
                f"{c} {s:.3f}" for c, s in zip(change.CHANGES, drawn, strict=True)
            )
        )
    print(f"\n== 2. clinician copies on the test patients (seed {seed})")
    print(pd.DataFrame.from_dict(rows, orient="index").round(3).to_string())


if __name__ == "__main__":
    main()
