"""The scripted clinician deciding on a window grid: does deciding less often cost
anything, with no learning involved?"""

from __future__ import annotations

import numpy as np

from sepsis.sim import model, sim
from sepsis.sim.sim import VASO_START, VASO_STEP


class WindowClinician(sim.Clinician):
    """`sim.Clinician` (no random actions by default) that acts only at the first
    charted reading of each `hours` window.

    Its vasopressor steps are multiplied by `hours`, so the fastest titration per hour
    is the same as at every reading; only how soon it can react changes. `hours=None`
    decides at every reading, like `sim.Clinician`.
    """

    def __init__(self, hours: float | None, eps: float = 0.0) -> None:
        super().__init__(eps=eps)
        self.window = None if hours is None else int(round(hours / model.TICK))
        self.mult = 1.0 if hours is None else hours

    def reset(self, n: int, rng: np.random.Generator) -> None:
        super().reset(n, rng)
        self.decided = np.full(n, -1)  # last window in which it decided

    def act(self, tick: int, log: sim.Log, charted: np.ndarray) -> sim.Rates:
        if self.window is not None:
            k = tick // self.window
            charted = charted & (self.decided != k)
            self.decided[charted] = k
        return super().act(tick, log, charted)

    def _vaso_steps(self, vaso: float, dv: float) -> int:
        """Scale the change before snapping it to the grid. A start from zero keeps
        its VASO_START offset unscaled; only the steps on top of it scale."""
        offset = VASO_START - VASO_STEP if vaso == 0 and dv > 0 else 0.0
        return super()._vaso_steps(vaso, self.mult * (dv - offset) + offset)
