"""Window tables with the vasopressor action coded as a change, not a level.

`binning.ActionCoder` codes a window's vasopressor as the level of its largest rate.
Here it is how the rate moved over the window, in the clinician's steps: down, held,
up one step, up more. The state holds the rate running at the decision
(`vaso_rate`, on previous states), so the action says what to do from there, as the
event clock's does (`events.EventCoder`). Fluid is coded as in `binning`.

One cell of the ablation that separates the action coding from the clock
(`configs/sim/event_ablation.yaml`); the open learning-problem decision M3.
Previous states only: on overlapping states the state's rate is the window's last,
and a change from it means nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import numpy as np

from . import binning
from .sim import VASO_MAX, VASO_STEP

if TYPE_CHECKING:
    from .sim import Dose, Log

CHANGES = ("down", "hold", "up one step", "up more")
STEP_EDGES = (-0.5, 0.5, 1.5)  # steps over the window: below 0, 0, 1, 2 or more
DEFAULT_STEPS = (-1, 0, 1, 2)  # for a change the logs never show


@dataclass
class ChangeCoder:
    """Discretizes the treatment of a window into (fluid level, vasopressor change),
    and maps a change back to the median number of steps it had in the logs."""

    window: int
    fluid_rep: np.ndarray  # litres given for each fluid level
    step_rep: np.ndarray  # steps the rate moves by for each change
    counts: np.ndarray  # (n_fluid, len(CHANGES)) how often each pair occurs

    @classmethod
    def fit(cls, log: Log, window: int) -> Self:
        """Learn each level's dose and each change's steps, and how often each pair
        occurs, from the logs."""
        f, steps = cls.window_treatment(log, window)
        fl, ch = cls.levels(f, steps)
        nf = len(binning.FLUID_EDGES) + 1
        f_rep = [np.median(f[fl == i]) if (fl == i).any() else 0.0 for i in range(nf)]
        s_rep = [
            np.median(steps[ch == i]) if (ch == i).any() else DEFAULT_STEPS[i]
            for i in range(len(CHANGES))
        ]
        counts = np.zeros((nf, len(CHANGES)), int)
        np.add.at(counts, (fl.ravel(), ch.ravel()), 1)
        return cls(window, np.array(f_rep), np.rint(s_rep).astype(int), counts)

    @staticmethod
    def window_treatment(log: Log, window: int) -> tuple[np.ndarray, np.ndarray]:
        """Treatment per patient and whole window, each (n, k): litres of fluid
        started, and the steps between the rate running when the window starts and
        the rate at its end."""
        f, _ = binning.ActionCoder.window_treatment(log, window)
        k = log.ticks // window
        end = log.vaso_rate[:, window - 1 : k * window : window]
        start = np.concatenate([np.zeros((log.n, 1), end.dtype), end[:, :-1]], axis=1)
        return f, np.rint((end - start) / VASO_STEP).astype(int)

    @staticmethod
    def levels(fluid_l: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(fluid level, index in CHANGES) of a window's treatment."""
        fl, _ = binning.ActionCoder.levels(fluid_l, np.zeros_like(fluid_l))
        return fl, np.digitize(steps, STEP_EDGES)

    @property
    def n_actions(self) -> int:
        """Number of (fluid level, vasopressor change) pairs."""
        return self.counts.size

    def encode(self, fl: np.ndarray, ch: np.ndarray) -> np.ndarray:
        """(fluid level, index in CHANGES) -> action index."""
        return fl * self.counts.shape[1] + ch

    def decode(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Action index -> (fluid level, index in CHANGES)."""
        return a // self.counts.shape[1], a % self.counts.shape[1]

    def dose(self, a: np.ndarray, vaso_now: np.ndarray) -> Dose:
        """Action index, and the rate running -> (litres of fluid to give now, the
        vasopressor rate to hold): the rate moved by the change, within its limits."""
        fl, ch = self.decode(np.asarray(a))
        rate = np.clip(vaso_now + self.step_rep[ch] * VASO_STEP, 0.0, VASO_MAX)
        return self.fluid_rep[fl].astype(np.float32), rate.astype(np.float32)


def transitions(
    log: Log, window: int, coder: ChangeCoder, reward_scale: float = 10.0
) -> dict[str, np.ndarray]:
    """`binning.transitions` on previous states, with the action coded by `coder`."""
    table = binning.transitions(
        log, window, "before", binning.ActionCoder.fit(log, window), reward_scale
    )
    f, steps = ChangeCoder.window_treatment(log, window)
    # rows are window by window, each window's patients together
    table["A"] = coder.encode(*ChangeCoder.levels(f, steps)).T.ravel()
    return table
